# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tests.models.utils import check_logprobs_close
from tests.utils import single_gpu_only
from vllm import SamplingParams, TokensPrompt
from vllm.model_executor.model_loader.weight_utils import download_weights_from_hf
from vllm.outputs import RequestOutput
from vllm.platforms import current_platform
from vllm.v1.metrics.reader import Vector

from ...utils import (
    assert_request_outputs_match,
    compute_acceptance_len,
    get_spec_decode_metric_value,
    get_test_prompts,
)
from .._correctness import check_mtp_correctness


class _ExpertBudgetTestConfig(TypedDict, total=False):
    accept_moe_commitment_probs: list[float]
    reuse_expert_cap: int
    reuse_expert_cap_by_layer: dict[int | str, int]
    reuse_gate_strength: float
    expert_budget: int
    expert_budget_by_layer: dict[int | str, int]


def _expert_budget_router_state(worker):
    from vllm.model_executor.layers.fused_moe.router.accept_moe_router import (
        AcceptMoERouter,
    )
    from vllm.model_executor.layers.fused_moe.router.expert_budget_router import (
        ExpertBudgetRouter,
    )
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    def budgets(model):
        return {
            module.layer_id: (
                module.router.expert_budget
                if isinstance(module.router, ExpertBudgetRouter)
                else "accept_moe"
                if isinstance(module.router, AcceptMoERouter)
                else None
            )
            for module in model.modules()
            if isinstance(module, MoERunner)
        }

    return budgets(worker.get_model()), budgets(worker.get_draft_model())


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("enforce_eager", [True, False], ids=["eager", "graphs"])
def test_mtp_expert_budget_preserves_prefill(
    monkeypatch: pytest.MonkeyPatch, vllm_runner, tp_size: int, enforce_eager: bool
):
    """Layer overrides preserve prefill and drafting, and affect verification."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    prompts = [
        "The capital of France is",
        "Write a Python function that adds two integers:\n",
        "Explain why the sky looks blue in one sentence:",
    ]
    sampling = SamplingParams(
        temperature=0, max_tokens=8, ignore_eos=True, logprobs=5, seed=0
    )
    layer_overrides: dict[int | str, int] = {"0": 8, "12": 64, "39": 256}
    configurations: dict[str, _ExpertBudgetTestConfig] = {
        "disabled": {},
        "accept_moe": {"accept_moe_commitment_probs": [0.81, 0.16, 0.01]},
        "full": {"expert_budget": 256},
        "reuse_zero": {"reuse_expert_cap": 8, "reuse_gate_strength": 0.0},
        "reuse_full": {"reuse_expert_cap": 256},
        "reuse": {"reuse_expert_cap": 16, "reuse_expert_cap_by_layer": layer_overrides},
        "scalar": {"expert_budget": 8},
        "uniform": {"expert_budget_by_layer": dict.fromkeys(range(40), 8)},
        "heterogeneous": {
            "expert_budget": 32,
            "expert_budget_by_layer": layer_overrides,
        },
        "overrides_only": {"expert_budget_by_layer": layer_overrides},
    }
    results = {}
    for name, budget_config in configurations.items():
        with vllm_runner(
            "Qwen/Qwen3.5-35B-A3B",
            revision="59d61f3ce65a6d9863b86d2e96597125219dc754",
            dtype="bfloat16",
            tensor_parallel_size=tp_size,
            enforce_eager=enforce_eager,
            compilation_config={
                "cudagraph_capture_sizes": [1, 2, 3, 4, 8, 12],
            },
            max_model_len=1024,
            max_num_batched_tokens=512,
            max_num_seqs=3,
            block_size=None,
            enable_chunked_prefill=True,
            gpu_memory_utilization=0.95,
            limit_mm_per_prompt={"image": 0, "video": 0},
            enable_prefix_caching=True,
            enable_return_routed_experts=True,
            enable_flashinfer_autotune=False,
            moe_backend="triton",
            speculative_config={
                "method": "mtp",
                "num_speculative_tokens": 3,
                **budget_config,
            },
        ) as runner:
            overrides = {
                int(layer): budget
                for layer, budget in (
                    budget_config.get("expert_budget_by_layer")
                    or budget_config.get("reuse_expert_cap_by_layer", {})
                ).items()
            }
            expected = {
                layer: overrides.get(
                    layer,
                    budget_config.get(
                        "expert_budget", budget_config.get("reuse_expert_cap")
                    ),
                )
                for layer in range(40)
            }
            expected = {
                layer: None
                if budget == 256 or budget_config.get("reuse_gate_strength") == 0
                else budget
                for layer, budget in expected.items()
            }
            states = runner.llm.collective_rpc(_expert_budget_router_state)
            assert len(states) == tp_size
            for target_budgets, draft_budgets in states:
                if name == "accept_moe":
                    assert target_budgets == dict.fromkeys(range(40), "accept_moe")
                else:
                    assert target_budgets == expected, name
                assert draft_budgets, "The real MTP model must contain routed experts"
                assert all(budget is None for budget in draft_budgets.values())
            outputs = []
            for wave in (prompts[:1], prompts[::-1]):
                # Admit each batch together so comparisons use the same shapes.
                runner.llm.sleep(level=0, mode="keep")
                try:
                    runner.llm.enqueue(wave, sampling, use_tqdm=False)
                finally:
                    runner.llm.wake_up(tags=["scheduling"])
                outputs += runner.llm.wait_for_completion(
                    output_type=RequestOutput, use_tqdm=False
                )
            results[name] = outputs

    for name, outputs in results.items():
        changed_verification_route = False
        assert len(outputs) == len(results["disabled"]) == 4
        for baseline, budgeted in zip(results["disabled"], outputs):
            ref = baseline.outputs[0]
            limited = budgeted.outputs[0]
            prompt_len = len(baseline.prompt_token_ids)
            assert len(ref.token_ids) == len(limited.token_ids) == sampling.max_tokens
            assert ref.routed_experts is not None
            assert limited.routed_experts is not None
            np.testing.assert_array_equal(
                ref.routed_experts[:prompt_len], limited.routed_experts[:prompt_len]
            )
            assert ref.token_ids[0] == limited.token_ids[0]
            if name == "accept_moe":
                # The first verification root has the same causal history.
                np.testing.assert_array_equal(
                    ref.routed_experts[prompt_len], limited.routed_experts[prompt_len]
                )
                assert ref.token_ids[:2] == limited.token_ids[:2]
                # The next row also has identical input tokens in both runs.
                changed_verification_route |= not np.array_equal(
                    ref.routed_experts[prompt_len + 1],
                    limited.routed_experts[prompt_len + 1],
                )
                continue
            changed_verification_route |= not np.array_equal(
                ref.routed_experts[prompt_len], limited.routed_experts[prompt_len]
            )
        if name not in ("disabled", "full", "reuse_full", "reuse_zero"):
            assert changed_verification_route, name

    for reference, equivalent in (
        ("disabled", "full"),
        ("disabled", "reuse_full"),
        ("disabled", "reuse_zero"),
        ("scalar", "uniform"),
    ):
        for baseline, actual in zip(results[reference], results[equivalent]):
            ref = baseline.outputs[0]
            output = actual.outputs[0]
            np.testing.assert_array_equal(ref.routed_experts, output.routed_experts)
            check_logprobs_close(
                outputs_0_lst=[(ref.token_ids, ref.text, ref.logprobs)],
                outputs_1_lst=[(output.token_ids, output.text, output.logprobs)],
                name_0=reference,
                name_1=equivalent,
                always_check_logprobs=True,
            )


def _add_random_mtp_module(model_name: str, path: Path) -> Path:
    """Copy of `model_name` with a second MTP module of random weights."""
    src = Path(download_weights_from_hf(model_name, None, allow_patterns=["*"]))
    for file in src.iterdir():
        if file.name not in ("config.json", "model.safetensors.index.json"):
            (path / file.name).symlink_to(file)
    config = json.loads((src / "config.json").read_text())
    config["text_config"]["mtp_num_hidden_layers"] = 2
    (path / "config.json").write_text(json.dumps(config))

    index = json.loads((src / "model.safetensors.index.json").read_text())
    generator = torch.Generator().manual_seed(0)
    module_1 = {}
    for name, shard in index["weight_map"].items():
        if name.startswith("mtp.layers.0."):
            with safe_open(src / shard, framework="pt") as f:
                weight = f.get_tensor(name)
            module_1[name.replace("layers.0.", "layers.1.")] = torch.randn(
                weight.shape, generator=generator
            ).to(weight.dtype)
    save_file(module_1, path / "mtp_module_1.safetensors")
    index["weight_map"].update(dict.fromkeys(module_1, "mtp_module_1.safetensors"))
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    return path


@single_gpu_only
def test_mtp_draft_steps_use_their_own_module(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    tmp_path: Path,
    vllm_runner,
):
    """With two MTP modules, draft step 2 must run module 1, also with the
    default drafter CUDA graphs. Module 1 has random weights, so its drafts are
    rejected while module 0's are still accepted."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    model = _add_random_mtp_module("Qwen/Qwen3.5-0.8B-Base", tmp_path)
    with vllm_runner(
        str(model),
        block_size=None,
        enable_chunked_prefill=None,
        max_model_len=2048,
        limit_mm_per_prompt={"image": 0, "video": 0},
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 2,
            # Also covers get_top_tokens(..., spec_step_idx) on this path.
            "use_local_argmax_reduction": True,
        },
        disable_log_stats=False,
    ) as runner:
        runner.llm.chat(get_test_prompts(mm_enabled=False), sampling_config)
        metrics = runner.llm.get_metrics()

    num_drafts = get_spec_decode_metric_value(metrics, "vllm:spec_decode_num_drafts")
    accepted_per_pos = next(
        m.values
        for m in metrics
        if isinstance(m, Vector)
        and m.name == "vllm:spec_decode_num_accepted_tokens_per_pos"
    )
    step_1, step_2 = (accepted / num_drafts for accepted in accepted_per_pos)
    assert step_1 > 0.3, f"module 0 acceptance {step_1:.3f}"
    assert step_2 < 0.05, f"module 1 acceptance {step_2:.3f}: module 0 was reused"


@pytest.mark.parametrize(
    ["model_setup", "mm_enabled", "expected_accuracy_threshold"],
    [
        (
            ("mtp", "Qwen/Qwen3.5-0.8B-Base", 1, None),
            False,
            0.20,
        ),  # hybrid + MTP, ref: ~34%-35%
    ],
    ids=["qwen3_5-hybrid"],
)
@single_gpu_only
def test_mtp_correctness(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    model_setup: tuple[str, str, int, str | None],
    mm_enabled: bool,
    expected_accuracy_threshold: float,
    vllm_runner,
):
    check_mtp_correctness(
        monkeypatch,
        sampling_config,
        model_setup,
        mm_enabled,
        expected_accuracy_threshold,
        vllm_runner,
    )


@pytest.mark.parametrize(
    "connector", ["OffloadingConnector", "SimpleCPUOffloadConnector"]
)
@single_gpu_only
def test_qwen3_5_mtp_prefix_cache_reuses_last_safe_block(
    monkeypatch: pytest.MonkeyPatch,
    vllm_runner,
    connector,
):
    """Enabling a connector preserves MTP local-cache hits and model outputs."""
    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=32,
        logprobs=5,
    )

    monkeypatch.setenv("VLLM_MLA_DISABLE", "1")
    with vllm_runner(
        model_name="Qwen/Qwen3.5-0.8B-Base",
        trust_remote_code=True,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_model_len=2048,
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 1,
            "max_model_len": 2048,
        },
        kv_transfer_config={
            "kv_connector": connector,
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "cpu_bytes_to_use": 512 << 20,
            },
        },
        limit_mm_per_prompt={"image": 0, "video": 0},
    ) as runner:
        llm = runner.get_llm()
        assert llm.llm_engine.vllm_config.cache_config.prefix_match_unit is None
        block_size = (
            llm.llm_engine.vllm_config.cache_config.effective_attention_block_size
        )
        assert block_size is not None
        prompt_len = 2 * block_size + 1

        tokenizer = llm.get_tokenizer()
        source = (
            "The following context is intentionally repeated to exercise prefix "
            "caching. " * 300
        ) + "Explain why deterministic inference should be reproducible."
        prompt_token_ids = tokenizer.encode(source)[-prompt_len:]
        assert len(prompt_token_ids) == prompt_len
        prompt = TokensPrompt(prompt_token_ids=prompt_token_ids)

        cold_output = llm.generate([prompt], sampling_params)[0]
        warm_output = llm.generate([prompt], sampling_params)[0]

        assert cold_output.num_cached_tokens == 0
        max_safe_hit = 2 * block_size
        # An unconditional EAGLE drop would report only one block.
        assert warm_output.num_cached_tokens == max_safe_hit

        cold_completion = cold_output.outputs[0]
        warm_completion = warm_output.outputs[0]
        assert cold_completion.token_ids == warm_completion.token_ids
        check_logprobs_close(
            outputs_0_lst=[
                (
                    list(cold_completion.token_ids),
                    cold_completion.text,
                    cold_completion.logprobs,
                )
            ],
            outputs_1_lst=[
                (
                    list(warm_completion.token_ids),
                    warm_completion.text,
                    warm_completion.logprobs,
                )
            ],
            name_0="cold_mtp",
            name_1="warm_mtp",
            always_check_logprobs=True,
        )


@single_gpu_only
def test_mtp_draft_lm_head_quantization(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    vllm_runner,
):
    """A quantized draft copy of the shared lm_head only changes drafting:
    greedy outputs match stock MTP and acceptance stays within 10%."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    prompts = get_test_prompts(mm_enabled=False)
    results = {}
    # NVFP4 needs a CUDA W4A16 kernel.
    quants = (None, "fp8", "nvfp4") if current_platform.is_cuda() else (None, "fp8")
    for quant in quants:
        with vllm_runner(
            "Qwen/Qwen3.5-0.8B-Base",
            block_size=None,
            enable_chunked_prefill=None,
            max_model_len=2048,
            limit_mm_per_prompt={"image": 0, "video": 0},
            speculative_config={
                "method": "mtp",
                "num_speculative_tokens": 3,
                "draft_lm_head_quantization": quant,
            },
            disable_log_stats=False,
        ) as runner:
            outputs = runner.llm.chat(prompts, sampling_config)
            results[quant] = (outputs, compute_acceptance_len(runner.llm.get_metrics()))

    ref_outputs, ref_al = results.pop(None)
    for quant, (outputs, al) in results.items():
        assert_request_outputs_match(
            ref_outputs,
            outputs,
            # Not bit-exact: a different acceptance length changes the target's
            # verify batch shapes, which can flip a near-tied greedy token.
            required_matches=int(0.8 * len(ref_outputs)) + 1,
            context=f"draft_lm_head_quantization={quant}",
        )
        assert al >= 0.9 * ref_al, (
            f"{quant}: acceptance length {al:.3f} vs {ref_al:.3f}"
        )


@single_gpu_only
@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="nvfp4 needs a CUDA W4A16 kernel"
)
def test_mtp_draft_lm_head_quantization_survives_sleep_and_reload(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    vllm_runner,
):
    """The quantized draft head is derived from the target head: it must come
    back intact after a level 1 sleep and be re-derived after a target weight
    reload, so outputs and acceptance match the run before."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    prompts = get_test_prompts(mm_enabled=False)
    with vllm_runner(
        "Qwen/Qwen3.5-0.8B-Base",
        block_size=None,
        enable_chunked_prefill=None,
        max_model_len=2048,
        limit_mm_per_prompt={"image": 0, "video": 0},
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 3,
            "draft_lm_head_quantization": "nvfp4",
        },
        enable_sleep_mode=True,
        disable_log_stats=False,
    ) as runner:
        llm = runner.llm

        def run():
            before = llm.get_metrics()
            outputs = llm.chat(prompts, sampling_config)
            return outputs, compute_acceptance_len(llm.get_metrics(), before)

        ref_outputs, ref_al = run()

        llm.sleep(level=1)
        llm.wake_up()
        outputs, al = run()
        assert_request_outputs_match(
            ref_outputs,
            outputs,
            required_matches=int(0.8 * len(ref_outputs)) + 1,
            context="after level 1 sleep",
        )
        assert al == pytest.approx(ref_al, rel=0.03)

        llm.collective_rpc("reload_weights")
        outputs, al = run()
        assert_request_outputs_match(
            ref_outputs,
            outputs,
            required_matches=int(0.8 * len(ref_outputs)) + 1,
            context="after weight reload",
        )
        assert al == pytest.approx(ref_al, rel=0.03)
