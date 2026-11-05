# MoE-Spec functional validation on Slurm

This recipe runs the functional tests for [MTP expert budgeting](../features/speculative_decoding/mtp.md#moe-spec-expert-budgeting)
using an Enroot container and a mounted vLLM checkout. It covers router and
metadata correctness, prefill preservation, batch sizes one and larger,
tensor parallelism of one and two, and eager execution and CUDA graphs.
Accuracy evaluation, throughput benchmarking, and acceptance-length measurements
are separate follow-up work.

For usage, the completed validation matrix, implementation entry points, and
saved local artifacts, see the [implementation handoff](expert_budget_handoff.md).
For serving on another cluster or GPU, use the
[Slurm serving guide](expert_budget_slurm.md), which includes architecture
selection, environment checks, resource sizing, and endpoint access.

The commands assume Slurm with Pyxis/Enroot, shared storage for the checkout,
and H100 GPUs. The example account is `coreai_nvfm_llm`. Prefer the `interactive`
partition when available, then `batch_short`, then `batch`; the allocation below
uses `batch`, with its four-hour limit. Use one node with two GPUs and keep at
most two nodes allocated concurrently.

## Import the base image and allocate GPUs

Run these commands from the repository root. The official
`vllm/vllm-openai` image is pinned to its Linux amd64 manifest digest, rather
than a moving tag:

```bash
set -euo pipefail
moe_checkout="$(pwd -P)"
moe_artifacts="$moe_checkout/.cache/moe-spec-validation"
mkdir -p "$moe_artifacts"

enroot import --output "$moe_artifacts/vllm-base.sqsh" \
    'docker://registry-1.docker.io#vllm/vllm-openai@sha256:5f065d63d8d98471f7e89db4c7745a3a3946273d0a4f0807a93bfc1f4a20d786' \
    2>&1 | tee "$moe_artifacts/image-import.log"

salloc --account=coreai_nvfm_llm --partition=batch \
    --nodes=1 --gpus-per-node=2 --cpus-per-task=24 \
    --time=04:00:00 --no-shell
```

Set `moe_job_id` to the granted allocation ID. Subsequent commands reuse one
named container on that node:

```bash
moe_job_id=YOUR_JOB_ID
moe_container="moe-spec-$moe_job_id"
moe_srun=(
    srun --jobid="$moe_job_id" --account=coreai_nvfm_llm
    --overlap --nodes=1 --ntasks=1
    --container-name="$moe_container"
    --container-mounts="$moe_checkout:$moe_checkout"
    --container-workdir="$moe_checkout"
    --container-writable
)
git rev-parse HEAD > "$moe_artifacts/source-commit.txt"
git diff --binary > "$moe_artifacts/source.patch"
git ls-files -co --exclude-standard -z | \
    tar --null -T - -czf "$moe_artifacts/source.tar.gz"
```

The corresponding image index digest is
`sha256:0a3b4cbb676d270c1e8c433ba21749d6447bd5527f1935b3f921ea94a79dee2d`.
Preserve the imported image alongside the source revision, patch, and archive;
the archive also includes new source files that are not yet tracked by Git.

## Install the mounted checkout

Create a container-local virtual environment at `/opt/moe-spec/.venv`. Its
interpreter is Python 3.12, supplied by the base image; the checkout's host
`.venv` may reference an interpreter that does not exist inside the container.

```bash
cat > "$moe_artifacts/setup-container.sh" <<'BASH'
#!/usr/bin/env bash
set -euo pipefail
if ! command -v git >/dev/null 2>&1; then
    apt-get update
    apt-get install -y --no-install-recommends git
fi
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0=safe.directory
export GIT_CONFIG_VALUE_0="$PWD"
mkdir -p /opt/moe-spec
if [[ ! -x /opt/moe-spec/.venv/bin/python ]]; then
    uv venv --python 3.12 --system-site-packages /opt/moe-spec/.venv
fi
moe_python=/opt/moe-spec/.venv/bin/python
export UV_CACHE_DIR="$PWD/.cache/moe-spec-validation/uv"
uv pip install --python "$moe_python" \
    -r requirements/build/cuda.txt \
    -r requirements/test/cuda.in \
    -r requirements/lint.txt
VLLM_USE_PRECOMPILED=1 uv pip install --python "$moe_python" \
    --no-build-isolation --editable . --torch-backend=auto
uv pip freeze --python "$moe_python" \
    > .cache/moe-spec-validation/dependencies.txt
"$moe_python" - <<'PY'
import json
from pathlib import Path

import torch
import transformers
import triton
import vllm

assert Path(vllm.__file__).resolve().parent == Path.cwd() / "vllm"
assert torch.cuda.device_count() >= 2
print(json.dumps({
    "vllm": vllm.__version__,
    "source": vllm.__file__,
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "transformers": transformers.__version__,
    "triton": triton.__version__,
    "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
}, indent=2))
PY
BASH

"${moe_srun[@]}" --container-image="$moe_artifacts/vllm-base.sqsh" \
    bash .cache/moe-spec-validation/setup-container.sh \
    2>&1 | tee "$moe_artifacts/container-setup.log"
```

The editable install selects precompiled extensions for the checkout. Source
import verification alone does not establish extension compatibility: run the
tests below before treating the environment as validated. If compatible
precompiled extensions are unavailable, follow the
[incremental compilation workflow](incremental_build.md).

After setup succeeds, save the modified container, including its virtual
environment. Saving the imported base image alone does not preserve the
installed dependencies:

```bash
"${moe_srun[@]}" --container-save="$moe_artifacts/vllm-functional.sqsh" \
    /opt/moe-spec/.venv/bin/python -c 'import vllm; print(vllm.__file__)'
```

For a later allocation, use `vllm-functional.sqsh` as `--container-image` when
creating its named container. Mount the checkout at the same absolute path,
because the editable installation records that path. Reinstall if the path or
source dependency requirements change.

## Run the functional tests

Keep model downloads and compiled kernels in the mounted checkout so they
survive container and allocation changes:

```bash
cat > "$moe_artifacts/run-functional.sh" <<'BASH'
#!/usr/bin/env bash
set -euo pipefail
export HF_HOME="$PWD/.cache/moe-spec-validation/huggingface"
export VLLM_CACHE_ROOT="$PWD/.cache/moe-spec-validation/vllm-cache"
export TRITON_CACHE_DIR="$PWD/.cache/moe-spec-validation/triton-cache"
export FLASHINFER_WORKSPACE_BASE="$PWD/.cache/moe-spec-validation/flashinfer"
export XDG_CACHE_HOME="$PWD/.cache/moe-spec-validation/xdg"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
exec /opt/moe-spec/.venv/bin/python -m pytest -v -s "$@"
BASH

"${moe_srun[@]}" bash .cache/moe-spec-validation/run-functional.sh \
    tests/test_config.py \
    tests/kernels/moe/test_fused_topk.py \
    tests/v1/worker/test_gpu_input_batch_v2.py \
    -k expert_budget \
    --junitxml=.cache/moe-spec-validation/functional-unit.xml \
    2>&1 | tee "$moe_artifacts/functional-unit.log"

"${moe_srun[@]}" bash .cache/moe-spec-validation/run-functional.sh \
    tests/v1/spec_decode/test_draft_attention_backend_override.py \
    tests/v1/spec_decode/test_draft_moe_backend_override.py \
    --junitxml=.cache/moe-spec-validation/draft-overrides.xml \
    2>&1 | tee "$moe_artifacts/draft-overrides.log"

"${moe_srun[@]}" bash .cache/moe-spec-validation/run-functional.sh \
    tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py \
    -k expert_budget \
    --junitxml=.cache/moe-spec-validation/qwen3_5-functional.xml \
    2>&1 | tee "$moe_artifacts/qwen3_5-functional.log"
```

The model test uses real `Qwen/Qwen3.5-35B-A3B` weights in BF16 and compares
six configurations on the same Triton MoE backend: disabled, scalar 256,
scalar 8, uniform layer overrides of 8, default 32 with
`{0: 8, 12: 64, 39: 256}`, and those overrides without a default. It checks
full-budget and scalar/uniform equivalence, unchanged prompt routes,
unbudgeted drafting, and changed verification routes, while reusing request
slots across batches of one and three sequences.
The four parameter combinations cover TP=1/2 and eager/CUDA graph execution.
The test queues each complete batch before resuming scheduling to avoid
timing-dependent prefill sub-batches. Qwen3.5's GDN attention backend does not
support `VLLM_BATCH_INVARIANT`.

Retain the pytest logs and JUnit reports, the dependency listing, source
revision and patch, image digest, and resolved model revision with the result.
The test pins model revision `59d61f3ce65a6d9863b86d2e96597125219dc754`.
Record any local revision or memory-setting changes. Report an incomplete or failed
test explicitly. These commands describe validation and do not claim a
passing runtime result.

Release the allocation when the runs finish:

```bash
scancel "$moe_job_id"
```
