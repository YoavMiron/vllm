# Build the MoE-Spec environment on DGX Spark

This is the setup for the [agent handoff](expert_budget_handoff.md) on **one
DGX Spark, without Slurm or Enroot**. The feature passed functional tests on
H100; this Spark setup has been checked against the source and artifact
metadata but has **not been built or tested on Spark yet**. Keep accuracy,
throughput, and acceptance-length measurements deferred.

## Check the host

Run on the Spark itself, locally or over SSH. Use its native ARM64 Linux OS,
updated NVIDIA driver, Docker, and NVIDIA Container Toolkit. NVIDIA documents
[Docker GPU access](https://docs.nvidia.com/dgx/dgx-spark/nvidia-container-runtime-for-docker.html)
and lists [CUDA 13.0 as the minimum supported toolkit](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/1.0.0/porting/dependencies.html).
The container supplies CUDA and Python; do not replace the host driver from
inside it.

```bash
uname -m  # Expect aarch64.
nvidia-smi
docker version
nvidia-ctk --version
free -h
df -h .
```

The BF16 checkpoint needs the **128 GB configuration**, with room left for the
OS, loading buffers, activations, and caches. Target plus MTP weights consumed
about 66.18 GiB in the H100 run; the model's 3B active parameters do not reduce
the resident 35B weights to 3B. Reserve additional disk space for the roughly
67 GiB checkpoint, container layers, and build caches. Do not assume a 64 GB
machine can run this BF16 setup; quantized variants need separate validation.

Memory is shared with the CPU. NVIDIA explains why
[`nvidia-smi` memory usage can be unsupported and CUDA free-memory reporting differs](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html#guidance-for-reporting-memory-resources-with-unified-memory-architecture).
Use `free -h` and the runtime checks below as well. Stop other model servers
before loading this checkpoint.

## Create a native ARM64 container

Clone a fresh checkout on Spark. Do not transfer the H100 `.venv`, `.so` files,
Enroot image, or compiled Triton/FlashInfer caches. Model weight files can be
reused separately.

```bash
git clone --branch codex/moe-spec-per-sequence \
    https://github.com/YoavMiron/vllm.git
cd vllm
moe_checkout="$(pwd -P)"
mkdir -p .cache/moe-spec-spark
git rev-parse HEAD > .cache/moe-spec-spark/source-commit.txt
```

The image below is the **linux/arm64** manifest from official image index
`sha256:0a3b4cbb676d270c1e8c433ba21749d6447bd5527f1935b3f921ea94a79dee2d`.
The old H100 manifest beginning `5f065d63` is amd64 and cannot be reused.

```bash
cat > .cache/moe-spec-spark/Dockerfile <<'DOCKER'
FROM vllm/vllm-openai@sha256:bf8bb00e7b47ddd273b59199337ef0d39c54cf5d049f5d2bce030101b42fe465
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /opt/moe-spec \
    && uv pip freeze --system --exclude vllm > /opt/moe-spec/base-constraints.txt \
    && uv venv --python 3.12 --system-site-packages /opt/moe-spec/.venv
RUN git config --system --add safe.directory /workspace/vllm
ENV PATH="/opt/moe-spec/.venv/bin:${PATH}"
ENV PYTHONPATH=/workspace/vllm
ENV HF_HOME=/cache/huggingface
ENV VLLM_CACHE_ROOT=/cache/vllm
ENV TRITON_CACHE_DIR=/cache/triton
ENV FLASHINFER_WORKSPACE_BASE=/cache/flashinfer
ENV XDG_CACHE_HOME=/cache/xdg
ENV UV_CACHE_DIR=/cache/uv
ENV VLLM_USE_V2_MODEL_RUNNER=1
ENV VLLM_WORKER_MULTIPROC_METHOD=spawn
WORKDIR /workspace/vllm
ENTRYPOINT ["/bin/bash"]
CMD []
DOCKER

docker build --platform linux/arm64 \
    -t local/vllm-moe-spec-spark:env - < .cache/moe-spec-spark/Dockerfile
docker image inspect local/vllm-moe-spec-spark:env \
    --format '{{.Architecture}} {{.Id}}'

docker run --name moe-spec-spark --platform linux/arm64 \
    --gpus all --ipc=host -it \
    -p 127.0.0.1:8000:8000 \
    --mount "type=bind,src=$moe_checkout,dst=/workspace/vllm" \
    --mount "type=bind,src=$moe_checkout/.cache/moe-spec-spark,dst=/cache" \
    local/vllm-moe-spec-spark:env
```

Continue **inside this container**. It is named and has no `--rm`, so its
installed environment survives exit. Use `docker start -ai moe-spec-spark`
from the host to reopen it. The checkout must remain mounted at
`/workspace/vllm`; `PYTHONPATH` also makes console commands and workers import
this fork instead of the image's stock Python package.

## Install the checkout while preserving the CUDA stack

First verify the base stack. [GB10 has compute capability 12.1](https://developer.nvidia.com/cuda/gpus).

```bash
set -euo pipefail
/opt/moe-spec/.venv/bin/python - <<'PY'
import platform
import torch

assert platform.machine() == "aarch64"
assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1
assert torch.cuda.get_device_capability(0) == (12, 1)
assert torch.__version__ == "2.14.0+cu130", torch.__version__
assert torch.version.cuda == "13.0", torch.version.cuda
print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
x = torch.ones((32, 32), device="cuda", dtype=torch.bfloat16)
assert (x @ x)[0, 0].item() == 32
torch.cuda.synchronize()
PY

moe_base=5225a1f17f9cf721efd5ad793e6b63798ca30306
git diff --exit-code "$moe_base" -- \
    csrc cmake CMakeLists.txt pyproject.toml setup.py rust vllm/_custom_ops.py

uv pip install --python /opt/moe-spec/.venv/bin/python \
    -c /opt/moe-spec/base-constraints.txt --torch-backend=cu130 \
    -r requirements/build/cuda.txt -r requirements/lint.txt

VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT="$moe_base" \
VLLM_PRECOMPILED_WHEEL_VARIANT=cu130 \
uv pip install --python /opt/moe-spec/.venv/bin/python \
    --no-build-isolation --torch-backend=cu130 \
    -c /opt/moe-spec/base-constraints.txt --editable .

pre-commit install
vllm download-kernels
uv pip check --python /opt/moe-spec/.venv/bin/python
uv pip freeze --python /opt/moe-spec/.venv/bin/python > /cache/dependencies.txt
```

The [official wheel metadata](https://wheels.vllm.ai/5225a1f17f9cf721efd5ad793e6b63798ca30306/cu130/vllm/metadata.json)
contains an `aarch64` wheel for this exact base commit. The full-SHA override
skips the installer's compatibility search, which is why the compiled-source
diff must be empty. Python/Triton changes in this feature remain editable.
If the base-stack check, constrained dependency resolution, or extension
loading fails, diagnose it before proceeding. Do not substitute an unrelated
PyTorch build, an amd64 wheel, or a moving vLLM release. Refresh downloaded
kernels if FlashInfer changes.

Verify both source imports and the native extensions:

```bash
cd /tmp
/opt/moe-spec/.venv/bin/python - <<'PY'
from pathlib import Path
import torch
import vllm
import vllm._C_stable_libtorch
import vllm._moe_C_stable_libtorch

assert Path(vllm.__file__).resolve().parent == Path("/workspace/vllm/vllm")
assert torch.__version__ == "2.14.0+cu130"
print(vllm.__file__, torch.cuda.get_device_name(0))
PY
cd /workspace/vllm
```

### Source-build fallback

If the matching wheel cannot be used, build a wheel natively on Spark from
this checkout using its [official Dockerfile](../../docker/Dockerfile).
Run these commands on the **host**, from the repository root. The separate
ignore file preserves the repository rules and keeps model downloads and
local environments out of the build context:

```bash
cp docker/Dockerfile .cache/moe-spec-spark/Dockerfile.source
cp .dockerignore .cache/moe-spec-spark/Dockerfile.source.dockerignore
printf '\n.cache/\n.venv/\n' >> .cache/moe-spec-spark/Dockerfile.source.dockerignore
docker build --platform linux/arm64 --target build \
    --file .cache/moe-spec-spark/Dockerfile.source \
    --tag local/vllm-moe-spec-spark:wheel-builder \
    --build-arg VLLM_USE_PRECOMPILED= \
    --build-arg torch_cuda_arch_list=12.0 \
    --build-arg max_jobs=2 --build-arg nvcc_threads=1 .
docker create --name moe-spec-wheel-copy \
    local/vllm-moe-spec-spark:wheel-builder /bin/true
mkdir -p .cache/moe-spec-spark/wheels
docker cp moe-spec-wheel-copy:/workspace/dist/. .cache/moe-spec-spark/wheels/
docker rm moe-spec-wheel-copy
```

This checkout defaults to CUDA 13.0.3/Python 3.12. Its
[CMake architecture handling](../../CMakeLists.txt) uses compatible SM120 and
SM120-family targets on CUDA 13, covering GB10's SM121; the build argument
above is intentional. Do not use the H100's SM90 build or infer GPU visibility
during an ordinary Docker build.

Back in the runtime container, select the newly built **aarch64** wheel in
`/cache/wheels/` and repeat the editable install with
`VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION=/cache/wheels/<wheel.whl>`
instead of the commit/variant variables. Keep the base constraints, verify
the build and runtime Torch/CUDA versions agree, and repeat all smoke checks.
Here precompiled means the local wheel just built from this fork, not a
downloaded upstream substitute. Save the image ID, wheel filename, build log,
and installed dependency versions with the Spark results.

## Functional validation on Spark

Install test requirements from `cuda.in`, which resolves for ARM64; do not use
the x86-oriented frozen `cuda.txt` file:

```bash
uv pip install --python /opt/moe-spec/.venv/bin/python \
    -c /opt/moe-spec/base-constraints.txt --torch-backend=cu130 \
    -r requirements/test/cuda.in
/opt/moe-spec/.venv/bin/python -m pytest -v \
    tests/test_config.py tests/kernels/moe/test_fused_topk.py \
    tests/v1/worker/test_gpu_input_batch_v2.py -k expert_budget \
    --junitxml=/cache/functional-unit.xml
/opt/moe-spec/.venv/bin/python -m pytest -v \
    tests/v1/spec_decode/test_draft_attention_backend_override.py \
    tests/v1/spec_decode/test_draft_moe_backend_override.py \
    --junitxml=/cache/draft-overrides.xml
```

These GPU tests exercise compiled extensions and the new Triton kernels on
SM121. Import success alone is insufficient. Then use the
[handoff's TP=1 server configuration](expert_budget_handoff.md#run-the-feature)
for a short real-model smoke run, with batches of one and three requests.
Start eager; validate CUDA graphs afterward.

The same environment supports `expert_budget_by_layer`; no additional compiled
extension is needed. The [handoff](expert_budget_handoff.md#run-the-feature)
includes a default-plus-overrides example. The extended real-model regression
checks scalar budgets, equivalent uniform overrides, heterogeneous overrides,
and overrides without a default. It also inspects target and draft routers.
The extra engine configurations make it longer than the original scalar-only
regression; they do not measure accuracy, throughput, or acceptance length.

The existing real-model test uses H100-specific `gpu_memory_utilization=0.95`.
Before running it on Spark, adapt only its memory settings to
`gpu_memory_utilization=0.80` and `kv_cache_memory_bytes=2147483648`, matching
the handoff. Keep the prompts, batches, route/logprob assertions, and atomic
batch admission intact; record the local patch with the result. This is an
initial memory allocation, not a measured optimum or a guarantee of fitting.
Run only the two TP=1 cases on one Spark:

```bash
/opt/moe-spec/.venv/bin/python -m pytest -v -s \
    'tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py::test_mtp_expert_budget_preserves_prefill[eager-1]' \
    --junitxml=/cache/qwen3_5-eager.xml
/opt/moe-spec/.venv/bin/python -m pytest -v -s \
    'tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py::test_mtp_expert_budget_preserves_prefill[graphs-1]' \
    --junitxml=/cache/qwen3_5-graphs.xml
```

Do not enable `VLLM_BATCH_INVARIANT` for Qwen3.5's GDN backend. Investigate any
baseline/full-budget mismatch before changing tolerances. Record the source
commit, image ID, driver, package versions, model revision, exact arguments,
and logs under `.cache/moe-spec-spark/`. These will be the first Spark results;
keep them separate from the H100 reports recorded in the handoff.
