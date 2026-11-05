# Serve with MoE-Spec expert budgets on Slurm

Use this guide to adapt the [expert-budget handoff](expert_budget_handoff.md)
to another NVIDIA CUDA cluster. It provides a single-node Pyxis/Enroot serving
recipe with configurable GPU count and CPU architecture. The completed hardware
validation is **Qwen3.5-35B-A3B BF16 on H100, TP=1/2, eager and CUDA graphs**.
These instructions do not establish support on another GPU or for another model;
run the functional checks on the destination hardware and record its results
separately. Accuracy, throughput, and acceptance-length measurements remain deferred.

## Choose the environment and resources

The feature requires Model Runner V2, native MTP, ordinary CUDA softmax MoE
routing, and a decomposed MoE backend (`triton` below). Expert, data, pipeline,
and context parallelism, microbatch splitting, and incompatible routers are
rejected. See the [supported execution constraints](expert_budget_handoff.md#supported-execution-and-code-map).
Keep these constraints when adapting an existing cluster launch script.

Before allocating, establish the following:

| Choice | How to decide |
| --- | --- |
| Account, partition, time, GPU type | Use the site's allowed account and GPU resource syntax. In the original cluster, the account was `coreai_nvfm_llm`; prefer `interactive`, then `batch_short`, then `batch` (four hours). Keep at most two nodes allocated concurrently. |
| CPU architecture | Check the allocated compute node, since the login node may differ. Use the corresponding amd64 or arm64 image and native wheels. |
| GPU and driver | BF16 requires compute capability at least 8.0; this alone does not establish compatibility with every Qwen attention or MoE kernel. Verify the CUDA stack and run the tests below. |
| GPU count and memory | Start with TP=1 or TP=2 when memory permits. Target plus MTP weights occupied roughly 66 GiB in the H100 run, before KV cache, activations, and graph allocations. Smaller expert budgets do not reduce resident weight memory. TP requires enough memory on each GPU; aggregate VRAM alone is insufficient. Other TP sizes need model-divisibility and functional checks. |
| Container runtime | The commands require [Pyxis/Enroot](https://github.com/NVIDIA/pyxis), writable containers, and shared storage. If the site uses Apptainer or another runtime, translate GPU access, mounts, environment, and image persistence to that runtime before proceeding. Docker on compute nodes is not required. |
| Storage and network | Allow space for approximately 67 GiB of weights, container images, and build caches. If compute nodes cannot download, stage the pinned checkpoint and dependencies through an approved networked host. Reuse raw weights, but start fresh compiled caches for each architecture/GPU/runtime combination. |

The pinned images below use CUDA 13.0 and Torch `2.14.0+cu130`. Check the node's
driver against NVIDIA's [CUDA compatibility requirements](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).
Do not change the host driver from the container. A different CUDA stack needs
a compatible build of this checkout and a separate validation run; installing
an arbitrary released vLLM wheel would omit this feature.

## Allocate one node and select its image

Run on the login host in a persistent shell, with the checkout and cache on
storage visible to compute nodes. Replace the site placeholders and adjust
host RAM, CPU count, time, and GPU-type constraints to the cluster. One Slurm
task owns all TP GPUs; vLLM starts its workers within that task.

```bash
git clone --branch codex/moe-spec-per-sequence \
    https://github.com/YoavMiron/vllm.git
cd vllm
set -euo pipefail
moe_checkout="$(pwd -P)"
moe_account=YOUR_ACCOUNT
moe_partition=YOUR_GPU_PARTITION
moe_tp=2

salloc --account="$moe_account" --partition="$moe_partition" \
    --job-name=moe-spec-serve --nodes=1 --ntasks=1 \
    --gpus-per-node="$moe_tp" --cpus-per-task=24 --mem=128G \
    --time=04:00:00 --no-shell

moe_job_id=YOUR_GRANTED_JOB_ID
moe_step=(srun --jobid="$moe_job_id" --overlap --nodes=1 --ntasks=1
    --gpus-per-task="$moe_tp")
moe_node="$(squeue --noheader --jobs="$moe_job_id" --format='%N')"
moe_arch="$("${moe_step[@]}" uname -m)"
moe_artifacts="$moe_checkout/.cache/moe-spec-slurm-$moe_job_id"
mkdir -p "$moe_artifacts"
"${moe_step[@]}" nvidia-smi | tee "$moe_artifacts/nvidia-smi.txt"
git rev-parse HEAD > "$moe_artifacts/source-commit.txt"
git diff --binary > "$moe_artifacts/source.patch"

case "$moe_arch" in
    x86_64)
        moe_oci_arch=amd64
        moe_digest=sha256:5f065d63d8d98471f7e89db4c7745a3a3946273d0a4f0807a93bfc1f4a20d786
        ;;
    aarch64)
        moe_oci_arch=arm64
        moe_digest=sha256:bf8bb00e7b47ddd273b59199337ef0d39c54cf5d049f5d2bce030101b42fe465
        ;;
    *) echo "No pinned image for compute architecture $moe_arch" >&2; exit 1 ;;
esac
printf '%s\n' "$moe_digest" > "$moe_artifacts/image-digest.txt"
enroot import --arch "$moe_oci_arch" \
    --output "$moe_artifacts/base.sqsh" \
    "docker://registry-1.docker.io#vllm/vllm-openai@$moe_digest"

moe_container="moe-spec-$moe_job_id"
moe_run=("${moe_step[@]}"
    --container-name="$moe_container"
    --container-mounts="$moe_checkout:/workspace/vllm,$moe_artifacts:/cache"
    --container-workdir=/workspace/vllm --container-writable
    --container-remap-root --no-container-entrypoint)
```

Both manifests belong to official image index
`sha256:0a3b4cbb676d270c1e8c433ba21749d6447bd5527f1935b3f921ea94a79dee2d`.
Enroot's [`--arch`](https://github.com/NVIDIA/enroot/blob/main/doc/cmd/import.md)
selects the compute architecture even when importing on a different login host.
The GPU allocation flags may need the site's typed GPU/GRES equivalent; preserve
one task with access to all allocated GPUs and leave `CUDA_VISIBLE_DEVICES`
under Slurm's control. This recipe uses one node and the multiprocessing
executor; multi-node serving is outside the recipe.

## Install and verify the modified checkout

Create a common environment wrapper and a setup script on shared storage:

```bash
cat > "$moe_artifacts/run.sh" <<'BASH'
#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/moe-spec/.venv/bin:$PATH"
export PYTHONPATH=/workspace/vllm
export HF_HOME=/cache/huggingface
export VLLM_CACHE_ROOT=/cache/vllm
export TRITON_CACHE_DIR=/cache/triton
export FLASHINFER_WORKSPACE_BASE=/cache/flashinfer
export XDG_CACHE_HOME=/cache/xdg
export UV_CACHE_DIR=/cache/uv
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
exec "$@"
BASH

cat > "$moe_artifacts/setup.sh" <<'BASH'
#!/usr/bin/env bash
set -euo pipefail
if ! command -v git >/dev/null 2>&1; then
    apt-get update
    apt-get install -y --no-install-recommends git
fi
mkdir -p /opt/moe-spec
uv pip freeze --system --exclude vllm > /opt/moe-spec/base-constraints.txt
uv venv --python 3.12 --system-site-packages /opt/moe-spec/.venv
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0=safe.directory
export GIT_CONFIG_VALUE_0=/workspace/vllm
moe_python=/opt/moe-spec/.venv/bin/python
"$moe_python" - <<'PY'
import torch
assert torch.__version__ == "2.14.0+cu130", torch.__version__
assert torch.version.cuda == "13.0", torch.version.cuda
assert torch.cuda.is_available()
PY
moe_base=5225a1f17f9cf721efd5ad793e6b63798ca30306
git diff --exit-code "$moe_base" -- \
    csrc cmake CMakeLists.txt pyproject.toml setup.py rust vllm/_custom_ops.py
uv pip install --python "$moe_python" --torch-backend=cu130 \
    -c /opt/moe-spec/base-constraints.txt \
    -r requirements/build/cuda.txt -r requirements/test/cuda.in \
    -r requirements/lint.txt
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT="$moe_base" \
VLLM_PRECOMPILED_WHEEL_VARIANT=cu130 \
uv pip install --python "$moe_python" --no-build-isolation \
    --torch-backend=cu130 -c /opt/moe-spec/base-constraints.txt --editable .
/opt/moe-spec/.venv/bin/pre-commit install
bash /cache/run.sh vllm download-kernels
uv pip check --python "$moe_python"
uv pip freeze --python "$moe_python" > /cache/dependencies.txt
BASH

"${moe_run[@]}" --container-image="$moe_artifacts/base.sqsh" \
    bash /cache/setup.sh 2>&1 | tee "$moe_artifacts/setup.log"
```

The exact-base wheel is suitable only while the compiled-source comparison is
empty and the image's Torch/CUDA stack matches. On an incompatible GPU, missing
wheel, dependency conflict, or extension error, use the
[CUDA source-build instructions](../getting_started/installation/gpu.md) and
[incremental compilation workflow](incremental_build.md) to build this checkout
for the target architecture. Use the same Torch/CUDA versions for build and
runtime; select the actual GPU targets rather than copying Spark's SM12 or
H100's SM90 setting. A locally built matching wheel can be supplied with
`VLLM_PRECOMPILED_WHEEL_LOCATION=/cache/wheels/<wheel.whl>` in place of the
commit/variant overrides. If the site forbids writable/root-remapped setup,
prepare this environment on its approved build host and import the saved image.

Verify source imports outside the checkout, both native extensions, GPU count,
and BF16 execution on every visible GPU. The argument is the configured TP:

```bash
cat > "$moe_artifacts/check-runtime.py" <<'PY'
import json
import os
import platform
import sys
from pathlib import Path

os.chdir("/tmp")
import torch
import vllm
import vllm._C_stable_libtorch
import vllm._moe_C_stable_libtorch

assert Path(vllm.__file__).resolve().parent == Path("/workspace/vllm/vllm")
assert torch.cuda.device_count() == int(sys.argv[1])
devices = []
for i in range(torch.cuda.device_count()):
    with torch.cuda.device(i):
        assert torch.cuda.get_device_capability(i) >= (8, 0)
        x = torch.ones((32, 32), device=f"cuda:{i}", dtype=torch.bfloat16)
        assert (x @ x)[0, 0].item() == 32
        torch.cuda.synchronize()
        devices.append({"name": torch.cuda.get_device_name(i),
                        "capability": torch.cuda.get_device_capability(i),
                        "memory_free_total": torch.cuda.mem_get_info()})
print(json.dumps({"architecture": platform.machine(), "source": vllm.__file__,
                  "torch": torch.__version__, "cuda": torch.version.cuda,
                  "devices": devices}, indent=2))
PY
"${moe_run[@]}" bash /cache/run.sh /opt/moe-spec/.venv/bin/python \
    /cache/check-runtime.py "$moe_tp" | tee "$moe_artifacts/runtime.json"
"${moe_run[@]}" --container-save="$moe_artifacts/ready.sqsh" \
    bash /cache/run.sh /opt/moe-spec/.venv/bin/python -c 'import vllm'
```

Named containers persist on their node. On another allocation, create a new
named container from `ready.sqsh` with the same `/workspace/vllm` and `/cache`
mounts. Reinstall after changing source dependencies. Images and these local
artifacts are not included in a Git clone.

## Validate before serving

Use the same wrapper for the focused GPU suites:

```bash
"${moe_run[@]}" bash /cache/run.sh /opt/moe-spec/.venv/bin/python -m pytest -v \
    tests/test_config.py tests/kernels/moe/test_fused_topk.py \
    tests/v1/worker/test_gpu_input_batch_v2.py -k expert_budget \
    --junitxml=/cache/functional-unit.xml
"${moe_run[@]}" bash /cache/run.sh /opt/moe-spec/.venv/bin/python -m pytest -v \
    tests/v1/spec_decode/test_draft_attention_backend_override.py \
    tests/v1/spec_decode/test_draft_moe_backend_override.py \
    --junitxml=/cache/draft-overrides.xml

"${moe_run[@]}" bash /cache/run.sh /opt/moe-spec/.venv/bin/python -m pytest -v -s \
    "tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py::test_mtp_expert_budget_preserves_prefill[eager-$moe_tp]" \
    --junitxml=/cache/qwen3_5-eager.xml
```

The real-model test has TP=1/2 cases and H100 memory settings
(`gpu_memory_utilization=0.95`). Adapt only memory limits to the available
hardware before running it, saving the patch. If one GPU cannot hold the model,
run TP=2 when suitable; do not run the TP=1 case just because two GPUs are
allocated. Keep route/logprob assertions and atomic batch admission intact.
The six configurations check disabled/full-budget equivalence, scalar/uniform
override equivalence, heterogeneous and override-only budgets, unchanged
prefill, unbudgeted drafting, and changed verification routing for batches one
and three. Do not enable `VLLM_BATCH_INVARIANT` with Qwen3.5's GDN backend.

After eager checks pass, repeat the real-model command with `graphs-$moe_tp`
and a separate JUnit filename. If using a different TP size, extend the test
parameterization and preserve its assertions. Stop any server before running
these model tests so they can use the allocated GPU memory.

## Start the server and check readiness

This starting configuration uses BF16, three draft tokens, a default budget
of 32, and layer overrides. Qwen3.5 has target layers 0–39 and budgets 8–256.
Unspecified layers use the default, or native routing when the default is
omitted. Full budget 256 uses native routing. Budgets remain independent per
sequence, apply only to verification, and are fixed until engine restart.
Budgeted verification is approximate; the rejection sampler is unchanged.

Set memory limits based on the destination GPUs. Explicit KV-cache bytes are
per GPU and override automatic KV-cache sizing; they do not cap weights or
total process memory. The values below are initial settings, not a guarantee
that the model fits. Leave room for MTP, loading buffers, and CUDA graphs.

```bash
cat > "$moe_artifacts/serve.sh" <<'BASH'
#!/usr/bin/env bash
set -euo pipefail
moe_tp="${1:?TP size required}"
moe_port="${2:?Port required}"
moe_memory_fraction="${3:?Memory fraction required}"
moe_kv_bytes="${4:?KV cache bytes required}"
shift 4
exec bash /cache/run.sh vllm serve Qwen/Qwen3.5-35B-A3B \
    --revision 59d61f3ce65a6d9863b86d2e96597125219dc754 \
    --dtype bfloat16 --tensor-parallel-size "$moe_tp" \
    --distributed-executor-backend mp --moe-backend triton \
    --max-model-len 1024 --max-num-seqs 3 --max-num-batched-tokens 512 \
    --enable-chunked-prefill --gpu-memory-utilization "$moe_memory_fraction" \
    --kv-cache-memory-bytes "$moe_kv_bytes" \
    --host 127.0.0.1 --port "$moe_port" \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,"expert_budget":32,"expert_budget_by_layer":{"0":8,"12":64,"39":256}}' \
    "$@"
BASH
moe_port=8000
timeout 30 "${moe_run[@]}" bash /cache/run.sh /opt/moe-spec/.venv/bin/python \
    - "$moe_port" <<'PY'
import socket
import sys
with socket.socket() as sock:
    sock.bind(("127.0.0.1", int(sys.argv[1])))
PY
"${moe_run[@]}" --quit-on-interrupt \
    bash /cache/serve.sh "$moe_tp" "$moe_port" 0.90 2147483648 \
    --enforce-eager > "$moe_artifacts/server.log" 2>&1 &
moe_server_pid=$!
printf 'Job %s, node %s, port %s, srun PID %s\n' \
    "$moe_job_id" "$moe_node" "$moe_port" "$moe_server_pid"

moe_deadline=$((SECONDS + 1800))
moe_ready=0
while (( SECONDS < moe_deadline )) && kill -0 "$moe_server_pid" 2>/dev/null; do
    if timeout 20 "${moe_step[@]}" curl --fail --silent --max-time 2 \
        "http://127.0.0.1:$moe_port/health" >/dev/null; then
        moe_ready=1
        break
    fi
    sleep 5
done
if (( moe_ready == 0 )); then
    tail -n 100 "$moe_artifacts/server.log"
    echo "Server exited or readiness timed out; inspect job status and log." >&2
    exit 1
fi
echo "Server is healthy on $moe_node:$moe_port"
```

Check `squeue --jobs="$moe_job_id"` and `sacct -j "$moe_job_id"` if the job
ends or a step cannot launch. Logs are at `$moe_artifacts/server.log`; cold model
downloads and compilation may require a longer readiness deadline. Run this
in a persistent login shell. If the port check fails, choose a free port before
launching, so another service cannot be mistaken for this server. For unattended
batch operation, put the serving
step in a site `sbatch` script with the same single-node/task/GPU resource
requests, use `SLURM_JOB_ID` for the container name, import `ready.sqsh`, and run
`srun` in the foreground so the batch job remains alive with the server.

## Access the endpoint and exercise generation

The server binds to compute-node loopback. If compute-node SSH is allowed,
run this from the client workstation in a separate terminal, replacing the
login host, node, user, and port as needed:

```bash
ssh -N -J USER@LOGIN_HOST -L 8000:127.0.0.1:8000 USER@COMPUTE_NODE
```

Then send requests to `http://127.0.0.1:8000` on the workstation. If the site
disallows compute-node SSH, use its supported forwarding service, or run the
client with an overlapping `srun` step on the allocated node as below. Binding
loopback requires the tunnel to terminate on the compute node. For access over
the cluster network, use the site's authenticated gateway and network policy
before changing the binding; Pyxis does not use Docker's `-p` port publication.

In the original login shell, exercise one prompt and then a batch of three:

```bash
"${moe_step[@]}" curl --fail-with-body --show-error --max-time 300 \
    "http://127.0.0.1:$moe_port/v1/completions" \
    -H 'Content-Type: application/json' \
    --data '{"model":"Qwen/Qwen3.5-35B-A3B","prompt":"The capital of France is","max_tokens":16,"temperature":0}' \
    | tee "$moe_artifacts/smoke-one.json"
"${moe_step[@]}" curl --fail-with-body --show-error --max-time 300 \
    "http://127.0.0.1:$moe_port/v1/completions" \
    -H 'Content-Type: application/json' \
    --data '{"model":"Qwen/Qwen3.5-35B-A3B","prompt":["The capital of France is","Two plus two equals","A short definition of gravity is"],"max_tokens":16,"temperature":0}' \
    | tee "$moe_artifacts/smoke-three.json"
```

Check for one and three response choices, respectively, and generation without
worker errors. HTTP success establishes serving, while the routing regressions
above establish feature behavior. Once the graph regression passes, stop the
eager serving step and relaunch without `--enforce-eager`; repeat readiness and
generation checks. Keep the source commit/patch, model revision, GPU/driver,
image digest, dependencies, exact launch arguments, logs, and JUnit reports
together. Report failed or skipped cases explicitly and keep new hardware
results separate from the completed H100 matrix.

Stop the serving step before restarting:

```bash
kill -INT "$moe_server_pid"
wait "$moe_server_pid" || true
```

The launch uses Slurm's [`--quit-on-interrupt`](https://slurm.schedmd.com/srun.html#OPT_quit-on-interrupt)
so the first interrupt terminates the step. A readiness timeout leaves the
allocation available for diagnosis; it does not release the GPUs. When finished
with this allocation, release it:

```bash
scancel "$moe_job_id"
```
