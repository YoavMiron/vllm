# Serve Nemotron 3.5 Super NVFP4 with AcceptMoE and LiLiCorr

The fork contains the verification policy, the Triton implementation, and
the optimized GB300 CUDA source. Use a Linux GPU environment with a
compatible NVIDIA driver, CUDA development toolkit, C++17 compiler and
`uv`. The optimized kernel targets **SM 10.3** and was built with CUDA 13.2.
The example serves text on one GPU with CUDA graphs and seven drafts.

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
assert ctypes.CDLL(str(lib)).nemotron_route
PY
```

For the Triton path, skip the router build and set `ACCEPT_MOE_FUSED=0`.
The target's NVFP4 execution and the rest of vLLM still need compatible
GPU support. An offline cluster needs the Python packages, base vLLM
binaries or build dependencies, any required FlashInfer kernels and the two
checkpoint snapshots staged in advance. No separate trained router,
calibration file or copy of the original cluster's runtime is required.

## Serve and check dispatch

The launcher uses the following Hugging Face repositories. For reproducibility,
the revisions used in the original setup are listed below. The launcher uses
repository IDs by default. To pin the exact weights, download these revisions
and pass their snapshot directories with `--target` and `--draft`.

| Role | Repository | Revision |
| --- | --- | --- |
| Target | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` | `ae1368329b1fc76b71534c5d04b87b35d9cc6e15` |
| LiLiCorr | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4-LiLiCorr` | `292bf1efc06ba39567da7351f2ad7a522afa3959` |

The target uses `--trust-remote-code`. Review the checkpoint code and use
trusted snapshots. Start the server on the allocated GPU node.

```bash
launcher=examples/features/speculative_decoding/serve_nemotron_accept_moe.py
.venv/bin/python "$launcher" --dry-run
.venv/bin/python "$launcher" --beta 0.5
```

The script sets `VLLM_USE_V2_MODEL_RUNNER=1` and defaults to
`ACCEPT_MOE_FUSED=1`. Leave expert parallelism disabled and MoE backend
selection on auto. The seven marginal commitment probabilities are
`[0.8159, 0.6362, 0.4915, 0.3806, 0.2978, 0.2362, 0.1899]`.
vLLM applies beta internally. Recalibrate for other workloads, draft lengths
or native MTP. See [routing details](mtp.md#nemotron-35-super-vl-with-mtp-or-lilicorr).

Run on the same node in another shell after startup.

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"nemotron","messages":[{"role":"user","content":"Explain gravity in three sentences."}],"temperature":0,"max_tokens":128}'
curl -fsS http://127.0.0.1:8000/metrics | grep '^vllm:spec_decode_num_'
```

Confirm nonzero draft-token counts and look for
`GB300 router enabled: nemotron_route` in the worker log during warmup or
verification. A successful response alone does not confirm fused dispatch.
Restart with `--native` for a matched LiLiCorr baseline, or with
`ACCEPT_MOE_FUSED=0` and no `--native` for Triton AcceptMoE. Hold the
checkpoint paths, sampling, batch and graph settings fixed.
