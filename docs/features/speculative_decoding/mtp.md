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
Use CUDA with Model Runner V2. Supported combinations include native MTP,
Nemotron Super with LiLiCorr, and Gemma 4 26B-A4B with DFlash.

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve Qwen/Qwen3.5-35B-A3B \
    --dtype bfloat16 \
    --tensor-parallel-size 2 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":7,"expert_budget":32}'
```

On softmax models, each routed layer sums FP32 router probabilities over
the verification root and valid draft tokens for each sequence. The
highest-scoring experts up to the layer's budget form that sequence's shortlist. Each
token then selects its usual number of experts within its shortlist, using
their original probabilities and the model's selected-weight normalization.
Ties prefer the lower expert ID. Shared experts do not count toward the budget.

Shortlists are recomputed independently for every sequence and layer, including
when the batch contains multiple sequences. The union of experts used by the
whole batch may therefore exceed the configured budget. This implements
substitution only, without truncation, static rankings, depth weighting, or
root protection.

Prefill, resumed prefill, ordinary decode, and draft execution retain their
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
shortlist for each sequence at each eligible verification pass. Draft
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
such as multi-group top-k are unsupported.

For development on DGX Spark, see the [standalone Docker setup](../../contributing/expert_budget_spark.md)
and [agent handoff](../../contributing/expert_budget_handoff.md). For other NVIDIA
CUDA clusters, use the [Slurm serving guide](../../contributing/expert_budget_slurm.md).
The [H100 validation recipe](../../contributing/expert_budget_validation.md)
records the original test environment.

### Reuse-aware expert gating

To favor expert reuse during MTP verification, set `reuse_expert_cap` in the
speculative configuration. For example, this Qwen3.5-35B-A3B configuration
prefers 32 experts by default, prefers eight on layer 0, and uses native
routing on layer 39.

```json
{
  "method": "mtp",
  "num_speculative_tokens": 7,
  "reuse_expert_cap": 32,
  "reuse_expert_cap_by_layer": {"0": 8, "39": 256},
  "reuse_gate_strength": 1.0
}
```

For each sequence and target MoE layer, the gate sums the original router
logits over the verification root and its valid draft prefix in FP32. The
root has weight one. Each draft token contributes its own proposal probability
under the untempered MTP vocabulary softmax, including during greedy drafting.
The experts with the largest sums form the preferred set.

For a token with per-token top-k of `k`, each preferred expert gets a selection
bonus equal to `reuse_gate_strength` times the gap between the largest and
(k+1)th largest original logits. Every routed expert remains eligible, so the
sequence can use more distinct experts than the cap. Lower expert IDs win ties.
The MoE combines the selected outputs using the **original, unbiased logits**
and the model's usual normalization. This implements the confidence-weighted
gate in [S²-MoE, §4.2](https://arxiv.org/abs/2608.15018).

The strength defaults to one and must be finite and nonnegative. Strength zero
or a cap equal to the layer's expert count gives native routing. Omitting the
default cap enables gating only on explicitly configured layers. The cap has
the same per-layer bounds, target verification scope, and parallelism and router
requirements as hard expert budgeting. Configure one mode per engine.
An active gate needs full-vocabulary draft logits, including when local argmax
reduction is requested. It can change verification outputs, generated tokens,
and the KV state later reused through prefix caching.

The functional tests cover BF16 Qwen3.5-35B-A3B on NVIDIA GB300 at tensor
parallel sizes one and two, with eager execution and CUDA graphs. They check
prefill routing, isolation of MTP draft layers, native routing at zero strength
or full cap, and changes to verification routes when the gate is active.

### AcceptMoE

AcceptMoE automatically sizes the set of eligible experts at each routed target
layer for each sequence's verification block. Enable it by supplying a
commitment probability for every configured draft position. For example, a
three-token chain with illustrative calibration values can use:

```json
{
  "method": "mtp",
  "num_speculative_tokens": 3,
  "accept_moe_commitment_probs": [0.81, 0.49, 0.25],
  "accept_moe_beta": 0.5
}
```

Estimate each value on separate, representative prompts using native routing
and the same target, drafter, and sampling settings. Divide the number of
draft tokens committed at that position by the number actually proposed at
that position. With variable-length proposals, count only chains that reached
the position in the denominator. Entry zero describes the **first draft
token**. The verified root has an implicit probability of one. The vector is
fixed at engine startup. All probabilities must be finite and in [0, 1].

On softmax models each token contributes its full-softmax probability for its
natural top-k experts, multiplied by its commitment probability raised to
`accept_moe_beta`. The exponent defaults to 0.5. Zero weights every position
equally. The root's natural experts are always eligible. Normalize the
remaining experts' positive demand into a distribution, then keep the
highest-demand experts up to the ceiling of its exponentiated entropy.
Zero residual demand gives the root set alone. An eligible native route keeps
its original IDs and weights. Other tokens use top-k within the eligible set
and the model's usual weight normalization. [AcceptMoE, equations 2–6](https://arxiv.org/pdf/2608.02989v1)

This option uses the same CUDA V2 verification path as expert budgeting.
Prefill, ordinary decode, draft layers, and shared experts use their usual paths.
Choose one of AcceptMoE, S²-MoE, and MoE-Spec per engine. Constraining verification can
change generated output. This implementation covers full residency.

### Gemma 4 26B-A4B with DFlash

See [Serve Gemma with AcceptMoE](gemma4_accept_moe.md) for the portable
launcher, checkpoint revisions and optimized kernel build.

Use `google/gemma-4-26B-A4B-it` with `z-lab/gemma-4-26B-A4B-it-DFlash`.
The draft model proposes up to 15 tokens. Only the 30 target MoE layers use
the policy. Each selects eight of 128 experts per token. Gemma applies each
expert's learned scale **after** normalizing the selected eight weights.
Neither mode renormalizes the scaled outputs. The parallel dense MLP is unchanged.

- **MoE-Spec** ranks experts by summed full-softmax probabilities. Set
  `expert_budget` from 8 to 128. A budget of 128 restores native routing.
  Per-layer overrides use indices 0 through 29.
- **AcceptMoE** always anchors the root's eight experts. By default
  (`accept_moe_use_expert_scale=false`), only the full-softmax probabilities
  and commitment weights determine the remaining demand. Setting the flag to
  `true` multiplies each expert's demand by its learned scale before computing
  both entropy and rank. Both variants rank the eligible experts for each
  token using the original logits and apply the native output scales once.

Choose one of these configurations. The seven-position profile matches the
portable launcher. Recalibrate for different workloads or draft lengths.

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
target=google/gemma-4-26B-A4B-it
draft=z-lab/gemma-4-26B-A4B-it-DFlash
common='{"method":"dflash","model":"'"$draft"'","num_speculative_tokens":7,"attention_backend":"FLASH_ATTN","draft_sample_method":"probabilistic"'
moespec="$common"',"expert_budget":20,"expert_budget_by_layer":{"1":12,"2":128}}'
votes="$common"',"accept_moe_commitment_probs":[0.6260,0.3976,0.2664,0.1890,0.1407,0.1054,0.0786]'
accept="$votes"',"accept_moe_use_expert_scale":false}'
accept_scaled="$votes"',"accept_moe_use_expert_scale":true}'

vllm serve "$target" --language-model-only --dtype bfloat16 \
    --attention-backend TRITON_ATTN --tensor-parallel-size 1 \
    --speculative-config "$accept_scaled"
```

Use `"$accept"` or `"$moespec"` in the last argument to switch policies.
For a native comparison use `"$common}"`. Keep expert parallelism disabled.

### Nemotron 3.5 Super VL with MTP or LiLiCorr

See [Serve Nemotron with AcceptMoE](nemotron_accept_moe.md) for installation,
checkpoint revisions, the GB300 build and a runnable LiLiCorr example.

The NVFP4 target uses 512 routed experts in a single group. Its gate selects
22 experts per token by ranking `sigmoid(logit) + e_score_correction_bias`.
The mixture weights are the **unbiased sigmoid values** normalized over the
selected 22. The model applies its routed output scale of 5 once downstream.
The following adaptations preserve those rules after substitution.

- **AcceptMoE** uses the normalized natural top-22 weights as votes, weighted
  by commitment as above. It anchors the root's 22 experts and applies the
  entropy rule to the remaining demand. Reranking uses the corrected scores.
- **MoE-Spec** sums the corrected selection scores across the valid sequence
  span and shortlists the highest totals. The budget range is 22 through 512.
  A budget of 512 leaves routing unchanged. Per-layer overrides use the
  checkpoint's layer indices, including gaps between routed layers.

Choose one of the following configurations. The commitment vectors are
**illustrative**. Calibrate MTP and LiLiCorr separately before evaluating
quality. LiLiCorr uses this branch's `dflash` method with its own checkpoint.

```bash
target=nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4
mtp_accept='{"method":"mtp","num_speculative_tokens":7,"accept_moe_commitment_probs":[0.8,0.65,0.5,0.4,0.3,0.2,0.1]}'
mtp_budget='{"method":"mtp","num_speculative_tokens":7,"expert_budget":48,"expert_budget_by_layer":{"1":32}}'
lilicorr_accept='{"method":"dflash","model":"nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4-LiLiCorr","num_speculative_tokens":7,"accept_moe_commitment_probs":[0.8,0.65,0.5,0.4,0.3,0.2,0.1]}'
lilicorr_budget='{"method":"dflash","model":"nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4-LiLiCorr","num_speculative_tokens":7,"expert_budget":48,"expert_budget_by_layer":{"1":32}}'

VLLM_USE_V2_MODEL_RUNNER=1 vllm serve "$target" --dtype bfloat16 \
    --language-model-only --trust-remote-code --tensor-parallel-size 1 \
    --speculative-config "$lilicorr_accept"
```

The example runs text generation. To measure the native baseline, keep the
same drafter and remove the policy fields. For policy runs, leave the MoE
backend on auto so vLLM can select a backend that accepts external routes.
S²-MoE is unsupported on this gate.

### Optional GB300 routing kernels

One CUDA library provides Qwen, Gemma 4 and Nemotron kernels on SM 10.3. Build it
from the repository root with CUDA 13.2 and a C++17 host compiler. This command installs it into an editable
checkout. For a wheel overlay, point `router_dir` at the same package
directory in the patched runtime.

```bash
router_dir=vllm/model_executor/layers/fused_moe/router
nvcc -std=c++17 -O3 -arch=sm_103 --shared -Xcompiler=-fPIC \
    csrc/moe/gb300_router/native-control/native.cu \
    csrc/moe/gb300_router/gemma4.cu \
    csrc/moe/gb300_router/nemotron.cu -o "$router_dir/libgb300_router.so"
```

For **Gemma 4**, a single launch handles mixed native and verification
rows for chains of up to 15 drafts, with FP32 logits and BF16 or FP32
expert scales. Look for `GB300 router enabled: gemma4_route_bf16` or
`gemma4_route_fp32` in the worker log. Set `ACCEPT_MOE_FUSED=0` or
`MOE_SPEC_FUSED=0` before startup to use the corresponding Triton path.
The fallback masks ineligible logits and then runs Gemma's native router.

Both Gemma AcceptMoE variants use one CUDA block per request. Each warp
selects one token's eight experts. A packed-key comparison uses the
original logit bits to resolve any collision that could affect the top
eight. The kernel bounds the FP64 voting and entropy calculation with
outward-rounded intervals, computing possible ranks in parallel with
entropy. It accepts a shortlist only when the bounds determine the entire
set. Otherwise it evaluates that request in FP64 within the same launch.
Close cutoff votes can therefore take longer. Keep the default CUDA math
flags when building the library. Both paths apply the original Gemma
weight normalization and learned output scales.

Run `benchmarks/kernels/benchmark_gemma4_routing.py` with the patched
Python environment on GB300 to compare native routing, MoE-Spec and both
AcceptMoE variants. It checks IDs and weights against the Triton path
and reports median microseconds per layer under CUDA graph replay on
synthetic logits. It excludes the gate projection and expert execution.

For **Nemotron**, the fused kernel handles both policies with contiguous
FP32 logits and bias, int32 IDs, and up to seven draft tokens. It uses
an eight-block CUDA cluster per verification span. Each block ranks a
token's 512 experts in parallel. Histograms narrow the search, then full
scores and expert IDs determine the exact order within each relevant bin.
AcceptMoE distributes the FP64 demand and entropy reductions across the
blocks. Keep the default floating-point compiler settings to preserve the
native FP32 weight normalization and the entropy cutoff.

The same launch routes uncovered rows natively. The worker logs
`GB300 router enabled: nemotron_route` on first use. Set `ACCEPT_MOE_FUSED=0`
or `MOE_SPEC_FUSED=0` to compare against native selection followed by the
Triton policy kernel. The same fallback runs if the library is missing,
predates the Nemotron entry point, or the shape or GPU is unsupported.

To compare native, AcceptMoE and MoE-Spec routing, run
`python benchmarks/kernels/benchmark_nemotron_routing.py` in the patched
environment. It reports median microseconds per layer for synthetic
seven-token drafts under CUDA graph replay. This excludes the gate GEMM,
expert execution, drafting and sampling. Repeat with both fused flags set
to zero to measure the fallback.

For **Qwen**, the optimized path supports contiguous, aligned BF16 logits, 256 experts,
renormalized softmax top-8, and int32 output IDs. Fused AcceptMoE uses the
root plus up to seven draft tokens with a seven-entry commitment profile.
Other shapes use the existing vLLM routing implementation. On Qwen3.5-35B-A3B,
use the V2 runner, BF16 weights and the Triton MoE backend. For example:

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve Qwen/Qwen3.5-35B-A3B \
    --dtype bfloat16 --tensor-parallel-size 1 --moe-backend triton \
    --speculative-config '{"method":"mtp","num_speculative_tokens":7,"accept_moe_commitment_probs":[0.846211,0.668018,0.525166,0.424434,0.348305,0.284841,0.231941],"accept_moe_beta":0.5}'
```

For regular routing with the same drafter, use
`{"method":"mtp","num_speculative_tokens":7}`. For ordinary decoding, omit
`--speculative-config`. The worker logs `GB300 router enabled: native_route`
or `GB300 router enabled: accept_route` when it first selects each kernel.
Set `GB300_NATIVE_TOPK=0` to use stock regular routing, or
`ACCEPT_MOE_FUSED=0` to use the Triton AcceptMoE selector, before starting
the engine. Both kernels support CUDA graph replay.
