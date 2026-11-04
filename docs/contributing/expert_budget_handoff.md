# MoE-Spec expert budgeting handoff

The implementation is complete and functionally validated on
`Qwen/Qwen3.5-35B-A3B`. Accuracy evaluation, throughput benchmarking, and
acceptance-length (AL) measurements remain deferred. Start with the
[feature guide](../features/speculative_decoding/mtp.md#moe-spec-expert-budgeting)
and use the [Enroot/Slurm recipe](expert_budget_validation.md) to reproduce the
environment and tests.

Feature branch: `codex/moe-spec-per-sequence` in the
[YoavMiron/vllm fork](https://github.com/YoavMiron/vllm/tree/codex/moe-spec-per-sequence).
Code, tests, and these instructions are tracked; the local container images,
model downloads, and validation artifacts below are gitignored and are not pushed.

## Run the feature

From the checkout root inside the prepared container, this uses the validated
TP=2 configuration:

```bash
source /opt/moe-spec/.venv/bin/activate
export HF_HOME="$PWD/.cache/moe-spec-validation/huggingface"
export VLLM_CACHE_ROOT="$PWD/.cache/moe-spec-validation/vllm-cache"
export TRITON_CACHE_DIR="$PWD/.cache/moe-spec-validation/triton-cache"
export FLASHINFER_WORKSPACE_BASE="$PWD/.cache/moe-spec-validation/flashinfer"
export XDG_CACHE_HOME="$PWD/.cache/moe-spec-validation/xdg"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve Qwen/Qwen3.5-35B-A3B \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --moe-backend triton \
    --max-model-len 1024 \
    --max-num-seqs 3 \
    --max-num-batched-tokens 512 \
    --enable-chunked-prefill \
    --gpu-memory-utilization 0.95 \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,"expert_budget":8}'
```

The same `speculative_config` dictionary works with `LLM(...)`. Submit multiple
prompts normally: each sequence receives its own shortlist at every MoE layer.
`expert_budget` defaults to `None` (disabled), requires a strict integer, and
must lie between the model's per-token top-k and routed expert count. For this
checkpoint, the range is 8–256. Budget 256 follows normal routing; other valid
settings such as budget 32 with seven draft tokens are configurable but were
not part of the real-model validation matrix below.

For target verification, the router sums FP32 softmax probabilities over each
sequence's root and valid draft prefix, selects its top-budget experts, and
restricts each token's usual top-k selection to that shortlist. Original
probabilities retain the model's normalization; ties prefer lower expert IDs.
Shared experts are excluded from the budget. The batch-wide union may exceed
the budget. Prefill, resumed prefill, ordinary decode, drafting, invalid draft
slots, and padding do not participate. There is no truncation or root protection.

Smaller budgets approximate target outputs. The rejection sampler is unchanged,
but the original model's lossless-generation guarantee no longer applies.

## Supported execution and code map

Use CUDA, Model Runner V2, native MTP, and ordinary tensor parallelism with a
decomposed MoE backend; `triton` was validated. Automatic backend selection
also respects this requirement. Startup rejects legacy runners, other draft
methods, dense targets, expert/data/pipeline/context parallelism, microbatch
splitting, sequence-parallel MoE, and incompatible routers or monolithic
backends. Unsupported routing includes grouped/sigmoid/custom routing, score
bias, hash/zero experts, fused shared experts, routed scaling, EPLB, routing
simulation, and static checkpoint expert substitution. Quantized models and
other model families have not been functionally validated.

| Area | Entry points |
| --- | --- |
| Configuration, validation, hashing, draft isolation | [SpeculativeConfig](../../vllm/config/speculative.py), [VllmConfig](../../vllm/config/vllm.py) |
| Shortlist and token routing kernels | [expert_budget_router.py](../../vllm/model_executor/layers/fused_moe/router/expert_budget_router.py), [router factory](../../vllm/model_executor/layers/fused_moe/router/router_factory.py) |
| GPU sequence boundaries and eligibility | [expert_budget.py](../../vllm/v1/worker/gpu/expert_budget.py), [ForwardContext](../../vllm/forward_context.py) |
| Target execution and graph buffer binding | [model runner](../../vllm/v1/worker/gpu/model_runner.py), [CUDA graph manager](../../vllm/v1/worker/gpu/cudagraph_utils.py) |
| Real-model regression | [Qwen3.5 MTP tests](../../tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py), `test_mtp_expert_budget_preserves_prefill` |

Draft model construction clears the budget only in copied configuration.
Verification metadata uses persistent GPU buffers refreshed before each target
pass and graph replay; do not replace them with batch-wide expert counts or
CPU-derived speculative lengths.

## Completed validation

On November 4, 2026, **82 tests passed with no failures or skips**: 71 targeted
configuration/router/metadata tests, seven draft-override regressions, and
four real-model cases. The real-model matrix was:

| Setting | Validated values |
| --- | --- |
| Checkpoint | `Qwen/Qwen3.5-35B-A3B`, revision `59d61f3ce65a6d9863b86d2e96597125219dc754` |
| Hardware and dtype | H100 80GB, unquantized BF16 |
| Execution | TP=1 and TP=2; eager and CUDA graphs |
| Requests | Waves of one and three sequences, reusing request slots |
| Budget and drafting | `None`, 256, and 8; native MTP with three draft tokens |
| Generation and kernels | Eight generated tokens per request; Triton MoE backend |

Assertions cover unchanged prefill routes, disabled/full-budget route equality,
full-budget logprob equivalence, and changed budgeted verification routes.
Kernel and metadata tests additionally cover independent sequence shortlists,
invalid/padded rows, mixed prefill/verification, and changing graph replay inputs.

Keep the test's atomic batch admission: pause scheduling with `sleep(level=0,
mode="keep")`, enqueue the complete wave, then resume scheduling and wait.
Otherwise timing-dependent sub-batches can change numerical routes across
engine instances. Two separate unbudgeted TP=2 control engines with fixed
admission produced identical token IDs and routes. Qwen3.5's GDN attention
backend rejects `VLLM_BATCH_INVARIANT`; do not enable it for these tests or
relax assertions to work around that constraint.

## Resume from the saved environment

Local artifacts are under `.cache/moe-spec-validation/` and are not committed:

- `vllm-functional.sqsh`: the saved official-image-derived container, including
  `/opt/moe-spec/.venv`; `dependencies.txt` records installed versions.
- `validation.json` and `functional-all.xml`: final summary and all 82 results.
  `functional-unit`, `draft-overrides`, `qwen3_5-eager`, and `qwen3_5-graphs`
  have individual `.log`/`.xml` reports; `qwen3_5-functional.xml` combines the
  four model cases.
- `model.json`, `source-commit.txt`, `source.patch`, and `source.tar.gz`: model
  revision and the tested source snapshot. Later documentation/commit changes
  are not evidence of another runtime validation.
- `control-comparison.json`: fixed-admission baseline control. Earlier failed
  admission and unsupported batch-invariant experiments are preserved under
  separate diagnostic names and are not the final results.
- `run-functional.sh`, `setup-container.sh`, and the model/compiler caches:
  reusable scripts and downloads.

There are no active validation allocations. Request a fresh allocation with
account `coreai_nvfm_llm`; prefer `interactive`, then `batch_short`, then
`batch` (used here, four-hour limit). Use H100s and at most two simultaneous
nodes. Follow the [reuse instructions](expert_budget_validation.md#install-the-mounted-checkout):
load `vllm-functional.sqsh`, mount the checkout at its original absolute path,
and use `/opt/moe-spec/.venv/bin/python`. Every `srun` needs the account and
`--container-writable`. A supervised `salloc ... srun ...` can run and release
one complete test job; otherwise explicitly release your allocation afterward.

The [test commands](expert_budget_validation.md#run-the-functional-tests) select
only functional coverage. For separate real-model runs, add
`-k 'expert_budget and eager'` or `-k 'expert_budget and graphs'`. Next work is
the deferred accuracy, throughput, and AL evaluation, with its own explicit
experimental design; current results establish functional behavior only.
