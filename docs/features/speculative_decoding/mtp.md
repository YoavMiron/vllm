# MTP (Multi-Token Prediction)

MTP is a speculative decoding method where the target model includes native
multi-token prediction capability. Unlike draft-model-based methods, you do not
need to provide a separate draft model.

MTP is useful when:

- Your model natively supports MTP.
- You want model-based speculative decoding with minimal extra configuration.

## Gemma 4 Assistant Models

Gemma 4 assistant checkpoints use vLLM's Gemma 4 MTP path. They are not generic
draft models, even though they are passed through the `model` field in
`--speculative-config`.

Use `"method": "mtp"` when serving Gemma 4 with an assistant checkpoint:

```bash
vllm serve google/gemma-4-E2B-it \
    --tensor-parallel-size 1 \
    --max-model-len 8192 \
    --speculative-config '{"method":"mtp","model":"gg-hf-am/gemma-4-E2B-it-assistant","num_speculative_tokens":1}'
```

The E2B, E4B, 12B, 26B-A4B, and 31B Gemma 4 IT assistant checkpoints are supported.
Tower-based variants use `model_type: gemma4_assistant` and the encoder-free
Gemma 4 Unified variant (12B) uses `model_type: gemma4_unified_assistant`.
vLLM maps both to `Gemma4MTPModel` internally and wires the assistant layers
to share KV cache with the target model.

If an older vLLM release logs `SpeculativeConfig(method='draft_model', ...)`
for a Gemma 4 assistant checkpoint, that release is treating the assistant as a
generic draft model and may fail during initialization for multimodal Gemma 4
targets. Upgrade to a version with Gemma 4 MTP support instead.

## Offline Example

```python
from vllm import LLM, SamplingParams

prompts = ["The future of AI is"]
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

llm = LLM(
    model="XiaomiMiMo/MiMo-7B-Base",
    tensor_parallel_size=1,
    speculative_config={
        "method": "mtp",
        "num_speculative_tokens": 1,
    },
)
outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
```

## Online Example

```bash
vllm serve XiaomiMiMo/MiMo-7B-Base \
    --tensor-parallel-size 1 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

## Notes

- MTP only works for model families that support MTP in vLLM.
- `num_speculative_tokens` controls speculative depth. A small value like `1`
  is a good default to start with.
- If your model does not support MTP, use another method such as EAGLE or draft
  model speculation.
- When the MTP head shares the target's unquantized lm_head (most MTP models),
  `"draft_lm_head_quantization": "fp8"` or `"nvfp4"` in `--speculative-config`
  gives the drafter a quantized copy of that head (Model Runner V2). The target
  still verifies with its own head, so outputs are unchanged; only the
  acceptance length can move. It helps most on bandwidth-bound GPUs with a
  large vocabulary. The copy costs about one byte (FP8) or 0.56 bytes (NVFP4)
  per lm_head weight, e.g. 0.6 or 0.35 GiB for a 248k x 2560 head; it is
  counted in the model weights, so with `--kv-cache-memory-bytes` leave room
  for it.

## MoE-Spec expert budgeting

The optional `expert_budget` and `expert_budget_by_layer` settings implement the substitution method from
[MoE-Spec](https://arxiv.org/abs/2602.16052) during **target verification only**.
It supports native MTP on CUDA with Model Runner V2 and ordinary tensor
parallelism. Initial functional validation targets the unquantized BF16
`Qwen/Qwen3.5-35B-A3B` checkpoint.

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve Qwen/Qwen3.5-35B-A3B \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":7,"expert_budget":32}'
```

For each sequence at each routed MoE layer, vLLM sums FP32 softmax router
probabilities across the verification root and valid draft tokens. The
highest-scoring experts up to the layer's budget form that sequence's shortlist. Each
token then selects its usual number of experts within its shortlist, using
their original probabilities and the model's selected-weight normalization.
Ties prefer the lower expert ID. Shared experts do not count toward the budget.

Shortlists are recomputed independently for every sequence and layer, including
when the batch contains multiple sequences. The union of experts used by the
whole batch may therefore exceed the configured budget. This implements
substitution only, without truncation, static rankings, depth weighting, or
root protection.

Prefill, resumed prefill, ordinary decode, and MTP draft execution retain their
normal routing. Invalid draft slots and CUDA graph padding do not contribute
to shortlists. `expert_budget` defaults to `None` (disabled) and must be an
integer between the model's per-token top-k and its routed expert count.
For Qwen3.5-35B-A3B this is 8 through 256; 256 uses the normal routing path.

### Different budgets per layer

Use `expert_budget_by_layer` to override the default at selected target layers:

```json
{
  "method": "mtp",
  "num_speculative_tokens": 7,
  "expert_budget": 32,
  "expert_budget_by_layer": {"0": 8, "12": 64, "39": 256}
}
```

This gives layer 0 a budget of 8, layer 12 a budget of 64, and layer 39 normal
routing. Other MoE layers use 32. If `expert_budget` is omitted, unspecified
layers use normal routing. Both options work in `--speculative-config` and
the `LLM(..., speculative_config=...)` dictionary.

Keys identify **zero-based target transformer layers**, matching the layer
indices in the checkpoint, rather than numbering only the MoE layers.
Qwen3.5-35B-A3B has 40 target layers, all MoE, with IDs 0 through 39.
Python dictionaries accept integer keys; JSON uses decimal-string keys.
Values must be strict integers within the addressed layer's routing bounds.
Invalid indices, duplicate indices after normalization, and overrides for
layers without routed experts are rejected. An empty map is equivalent to
omitting the option. A full-expert-count override restores normal routing for
that layer even when a smaller default is configured.

Budgets are fixed when the engine starts. Each layer still computes a separate
shortlist for each sequence at each eligible verification pass. MTP draft
layers never inherit either budget setting.

!!! warning
    A smaller expert budget changes the target model's verification outputs.
    The rejection sampler is unchanged, but generation no longer has the
    lossless guarantee of ordinary speculative decoding. Accuracy, throughput,
    and acceptance-length measurements for this option are deferred; no
    performance or quality improvement is assumed.

Expert budgeting requires MoE kernels that accept externally computed routes;
automatic backend selection uses a compatible decomposed backend. Explicitly
selected incompatible backends are rejected. Expert, data, pipeline, and
context parallelism, microbatch splitting, and incompatible routing schemes
(such as grouped or sigmoid routing) are unsupported.

For development on DGX Spark, see the [standalone Docker setup](../../contributing/expert_budget_spark.md)
and [agent handoff](../../contributing/expert_budget_handoff.md). For other NVIDIA
CUDA clusters, use the [Slurm serving guide](../../contributing/expert_budget_slurm.md).
The [H100 validation recipe](../../contributing/expert_budget_validation.md)
records the original test environment.
