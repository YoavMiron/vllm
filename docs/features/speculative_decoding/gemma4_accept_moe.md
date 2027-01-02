# Serve Gemma 4 26B-A4B IT with DFlash and AcceptMoE

Use this fork to compare two AcceptMoE voting rules with native Gemma
routing. All three runs use the same z-lab DFlash drafter, seven proposed
tokens, one GPU, BF16 weights and CUDA graphs. The launcher serves text.

| Launcher option | Expert selection during target verification |
| --- | --- |
| Default | AcceptMoE uses commitment-weighted softmax votes. |
| `--scaled` | AcceptMoE multiplies each expert's demand by its learned scale before computing entropy and ranking. |
| `--native` | Gemma selects its usual top eight experts per token. DFlash stays enabled. |

Both AcceptMoE modes apply Gemma's learned output scale exactly once
after normalizing the selected weights. The scale switch only changes
voting. See [routing details](mtp.md#gemma-4-26b-a4b-with-dflash).

The optimized kernels target GB300 (SM 10.3). Use a Linux GPU environment
with a compatible NVIDIA driver, CUDA development toolkit, C++17 compiler
and `uv`. The build was tested with CUDA 13.2. For Triton AcceptMoE, skip
the custom kernel build and export `ACCEPT_MOE_FUSED=0` before startup.

## Install the fork

Run in a clean shell without another vLLM checkout or overlay on
`PYTHONPATH`. From the destination cluster, use the same environment for
installation, building and serving.

```bash
git clone --single-branch -b codex/moe-spec-per-sequence https://github.com/YoavMiron/vllm.git
cd vllm
uv venv --python 3.12
source .venv/bin/activate
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=5225a1f17f9cf721efd5ad793e6b63798ca30306 \
    uv pip install --editable . --torch-backend=auto
```

This uses upstream binaries for the base vLLM extensions and the fork's
Python code. If the matching wheel is unavailable for your CPU or CUDA
version, build from source with `uv pip install --editable . --torch-backend=auto`
in a fresh environment. See the [GPU installation guide](../../getting_started/installation/gpu.md).
The custom router is built separately in either case.

## Build the optimized router on GB300

Run at the repository root. The native translation unit includes the
Qwen AcceptMoE source. The same library supports Gemma 4 and Nemotron.
Keep the default CUDA math settings.

```bash
router_dir=vllm/model_executor/layers/fused_moe/router
nvcc -std=c++17 -O3 -arch=sm_103 --shared -Xcompiler=-fPIC \
    csrc/moe/gb300_router/native-control/native.cu \
    csrc/moe/gb300_router/gemma4.cu \
    csrc/moe/gb300_router/nemotron.cu -o "$router_dir/libgb300_router.so"
.venv/bin/python - <<'PY'
import ctypes
from pathlib import Path
import torch
from vllm.model_executor.layers.fused_moe.router import gb300_router
lib = Path(gb300_router.__file__).with_name("libgb300_router.so").resolve()
print(torch.cuda.get_device_name(), lib)
assert torch.cuda.get_device_capability() == (10, 3)
assert lib == Path("vllm/model_executor/layers/fused_moe/router/libgb300_router.so").resolve()
router = ctypes.CDLL(str(lib))
assert router.gemma4_route_bf16 and router.gemma4_route_fp32
PY
```

Rebuild the shared library if your checkout has an older Qwen or Nemotron
build. This command retains both models' entry points. Do not enable fast
math or flush subnormal values to zero. The kernel uses outward-rounded
bounds to certify the FP64 shortlist and falls back to FP64 when a decision
is ambiguous.

## Checkpoints

The launcher accepts Hugging Face IDs or local snapshot directories.
These are the revisions used for the GB300 checks.

| Role | Repository | Revision |
| --- | --- | --- |
| Target | `google/gemma-4-26B-A4B-it` | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| Drafter | `z-lab/gemma-4-26B-A4B-it-DFlash` | `77d4202772dfe50b2396ec7bac9cfffc7b9e7057` |

For pinned snapshots, run these commands on a machine with download access.

```bash
hf download google/gemma-4-26B-A4B-it --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --local-dir /models/gemma
hf download z-lab/gemma-4-26B-A4B-it-DFlash --revision 77d4202772dfe50b2396ec7bac9cfffc7b9e7057 --local-dir /models/dflash
```

On an offline cluster, stage both snapshots, the Python packages, base
vLLM binaries or build dependencies and any required FlashInfer kernels.
The fork contains all custom routing code and the calibration vector.
You can compile the library locally without copying a cluster runtime.

## Serve one configuration at a time

Run from the checkout on the allocated GPU node. Choose one command
after setting `launcher`. Stop the server before switching modes on the
same GPU.

```bash
launcher=examples/features/speculative_decoding/serve_gemma4_accept_moe.py

# AcceptMoE with unscaled votes
.venv/bin/python "$launcher"

# AcceptMoE with scale-aware votes
.venv/bin/python "$launcher" --scaled

# Native routing with the same DFlash drafter
.venv/bin/python "$launcher" --native
```

The default model IDs resolve through Hugging Face. For local snapshots,
append `--target /models/gemma --draft /models/dflash` to any of the
commands. To print the full command for your benchmark harness, use
`--dry-run`. For example, to inspect an offline scaled run with a
different beta, use

```bash
HF_HUB_OFFLINE=1 .venv/bin/python "$launcher" --scaled --beta 2.5 \
    --target /models/gemma --draft /models/dflash --dry-run
```

The default `accept_moe_beta` is 0.5. The seven marginal commitment
probabilities are `[0.6260, 0.3976, 0.2664, 0.1890, 0.1407, 0.1054, 0.0786]`.
The root is implicit and vLLM applies the exponent internally. Recalibrate
for a different drafter, draft length or workload.

Keep `VLLM_USE_V2_MODEL_RUNNER=1`, expert parallelism disabled,
`TRITON_ATTN` for the target and `FLASH_ATTN` for DFlash. The launcher
defaults to `ACCEPT_MOE_FUSED=1` and probabilistic proposals. Use identical
sampling, context length, concurrency and graph settings for comparisons.

## Verify the server and routing kernel

After startup, run on the same node in another shell.

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"gemma","messages":[{"role":"user","content":"Explain gravity in three sentences."}],"temperature":0,"max_tokens":128}'
curl -fsS http://127.0.0.1:8000/metrics | grep '^vllm:spec_decode_num_'
```

Confirm nonzero draft-token counts. For either fused AcceptMoE mode,
look for `GB300 router enabled: gemma4_route_bf16` or
`GB300 router enabled: gemma4_route_fp32` in the worker log. The symbol
reflects the scale tensor dtype. Check `accept_moe_use_expert_scale` in
the printed configuration to distinguish the two voting rules. The
native control omits the policy fields.

To verify the fused IDs and weights against Triton on synthetic logits,
stop the server and run the kernel benchmark on GB300.

```bash
ACCEPT_MOE_FUSED=1 MOE_SPEC_FUSED=1 .venv/bin/python benchmarks/kernels/benchmark_gemma4_routing.py
```
