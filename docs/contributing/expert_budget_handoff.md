# MoE-Spec expert budgeting handoff

The deployment target is **one DGX Spark without Slurm**, using native ARM64
Linux, its GB10 GPU, and Docker. Build the environment with the
[Spark setup guide](expert_budget_spark.md), including the pinned ARM64 image,
editable checkout, source-build fallback, and GPU smoke checks. The saved
amd64 Enroot image from H100 validation is incompatible with Spark.

The implementation is complete and functionally validated on H100 with
`Qwen/Qwen3.5-35B-A3B`; it has **not yet been validated on Spark**. Accuracy
evaluation, throughput benchmarking, and acceptance-length (AL) measurements
remain deferred. See the
[feature guide](../features/speculative_decoding/mtp.md#moe-spec-expert-budgeting)
for semantics. The [Enroot/Slurm recipe](expert_budget_validation.md) records
the earlier H100 environment; it is not the Spark setup.

Feature branch: `codex/moe-spec-per-sequence` in the
[YoavMiron/vllm fork](https://github.com/YoavMiron/vllm/tree/codex/moe-spec-per-sequence).
Code, tests, and these instructions are tracked; the local container images,
model downloads, and validation artifacts below are gitignored and are not pushed.

## Run the feature

After completing the Spark environment checks, run this inside its container
from `/workspace/vllm`. Start with **TP=1**, BF16, and eager execution. These
are proposed Spark settings, not a completed Spark validation result:

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve Qwen/Qwen3.5-35B-A3B \
    --revision 59d61f3ce65a6d9863b86d2e96597125219dc754 \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
    --moe-backend triton \
    --max-model-len 1024 \
    --max-num-seqs 3 \
    --max-num-batched-tokens 512 \
    --enable-chunked-prefill \
    --gpu-memory-utilization 0.80 \
    --kv-cache-memory-bytes 2147483648 \
    --enforce-eager \
    --host 0.0.0.0 --port 8000 \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,"expert_budget":8}'
```

The Spark container publishes port 8000 on host loopback. The 2 GiB KV-cache
allocation replaces automatic KV-cache sizing; it is not a cap on total
process memory. Leave room for the roughly 66 GiB target/MTP weights, CPU,
OS, and loading buffers in Spark's shared memory. A 128 GB machine is the
starting requirement for this BF16 checkpoint. Do not enable TP=2 on a single
Spark. Once eager functional checks pass, remove `--enforce-eager` and validate
CUDA graphs separately. The environment guide explains how to adapt and run
the existing TP=1 regression cases without weakening their assertions.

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

## Completed H100 validation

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

## Historical H100 artifacts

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

There are no active validation allocations. These artifacts belong to the
original cluster checkout and are not downloaded by cloning the fork. Do not
reuse their executable environment or compiled caches on Spark. Use a fresh
`.cache/moe-spec-spark/` and the [standalone setup](expert_budget_spark.md).

The next step on Spark is environment and functional validation. Record its
results independently from H100. Accuracy, throughput, and AL evaluation remain
deferred to a later task with an explicit experimental design.
