# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.config import VllmConfig
from vllm.forward_context import ExpertBudgetMetadata
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import InputBatch


def validate_expert_budget_layers(
    vllm_config: VllmConfig, model: torch.nn.Module
) -> None:
    """Reject overrides that do not identify a constructed target MoE layer."""
    spec_config = vllm_config.speculative_config
    if spec_config is None:
        return
    overrides = (
        spec_config.expert_budget_by_layer or spec_config.reuse_expert_cap_by_layer
    )
    if not overrides:
        return

    from vllm.model_executor.layers.fused_moe.runner.moe_runner_interface import (
        MoERunnerInterface,
    )

    layer_indices = {
        layer.layer_id
        for layer in model.modules()
        if isinstance(layer, MoERunnerInterface)
    }
    missing = overrides.keys() - layer_indices
    if missing:
        raise ValueError(
            "Per-layer expert overrides must identify routed target MoE "
            f"layers; no routed MoE layer was found for indices {sorted(missing)}."
        )


def make_expert_budget_metadata(
    vllm_config: VllmConfig, device: torch.device
) -> ExpertBudgetMetadata | None:
    spec_config = vllm_config.speculative_config
    if spec_config is None or not spec_config.has_expert_budget:
        return None
    max_num_reqs = vllm_config.scheduler_config.max_num_seqs
    token_confidence = None
    draft_confidence_by_slot = None
    if spec_config.has_reuse_gate:
        if not spec_config.needs_reuse_confidence:
            return None
        token_confidence = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.float32,
            device=device,
        )
        assert spec_config.num_speculative_tokens is not None
        draft_confidence_by_slot = torch.empty(
            (max_num_reqs, spec_config.num_speculative_tokens),
            dtype=torch.float32,
            device=device,
        )
    commitment_weights = None
    if (probs := spec_config.accept_moe_commitment_probs) is not None:
        commitment_weights = torch.tensor(
            [1.0, *(p**spec_config.accept_moe_beta for p in probs)],
            dtype=torch.float64,
            device=device,
        )
    return ExpertBudgetMetadata(
        commitment_weights=commitment_weights,
        token_confidence=token_confidence,
        draft_confidence_by_slot=draft_confidence_by_slot,
        starts=torch.zeros(max_num_reqs, dtype=torch.int32, device=device),
        lengths=torch.zeros(max_num_reqs, dtype=torch.int32, device=device),
    )


@triton.jit(do_not_specialize=["num_reqs", "num_tokens"])
def _prepare_expert_budget_metadata(
    starts_ptr,
    lengths_ptr,
    query_start_loc_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
    input_ids_ptr,
    positions_ptr,
    num_reqs,
    num_tokens,
    BLOCK_SIZE: tl.constexpr,
    slot_confidence_ptr=None,
    token_confidence_ptr=None,
    NUM_DRAFTS: tl.constexpr = 0,
):
    req = tl.program_id(0)
    start = 0
    length = 0
    if req < num_reqs:
        query_start = tl.load(query_start_loc_ptr + req)
        query_end = tl.load(query_start_loc_ptr + req + 1)
        num_logits = tl.load(cu_num_logits_ptr + req + 1) - tl.load(
            cu_num_logits_ptr + req
        )
        root = query_end - num_logits
        valid_span = (
            (num_logits > 1)
            & (num_logits <= BLOCK_SIZE)
            & (root >= query_start)
            & (query_end <= num_tokens)
        )
        if token_confidence_ptr is not None:
            valid_span &= num_logits <= NUM_DRAFTS + 1
        if valid_span:
            state_idx = tl.load(idx_mapping_ptr + req)
            prefill_len = tl.load(prefill_len_ptr + state_idx)
            root_pos = tl.load(positions_ptr + root)
            # The sampler also rejects drafts when their root is still in prefill.
            if root_pos >= prefill_len:
                offsets = tl.arange(0, BLOCK_SIZE)
                ids = tl.load(
                    input_ids_ptr + root + offsets,
                    mask=offsets < num_logits,
                    other=-1,
                )
                prefix_len = tl.min(tl.where(ids < 0, offsets, num_logits), axis=0)
                length = tl.where(prefix_len > 1, prefix_len, 0)
                start = tl.where(length > 0, root, 0)
                if token_confidence_ptr is not None:
                    confidence = tl.load(
                        slot_confidence_ptr + state_idx * NUM_DRAFTS + offsets - 1,
                        mask=(offsets > 0) & (offsets < length),
                        other=1.0,
                    )
                    tl.store(
                        token_confidence_ptr + root + offsets,
                        confidence,
                        mask=offsets < length,
                    )
    tl.store(starts_ptr + req, start)
    tl.store(lengths_ptr + req, length)


def prepare_expert_budget_metadata(
    metadata: ExpertBudgetMetadata | None,
    input_batch: InputBatch,
    prefill_len: torch.Tensor,
    num_speculative_tokens: int,
    dummy_run: bool = False,
) -> None:
    """Refresh all spans from finalized GPU inputs, including padded requests."""
    if metadata is None:
        return
    if dummy_run:
        metadata.starts.zero_()
        metadata.lengths.zero_()
        return
    _prepare_expert_budget_metadata[(metadata.starts.numel(),)](
        metadata.starts,
        metadata.lengths,
        input_batch.query_start_loc,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        prefill_len,
        input_batch.input_ids,
        input_batch.positions,
        input_batch.num_reqs,
        input_batch.input_ids.numel(),
        BLOCK_SIZE=triton.next_power_of_2(num_speculative_tokens + 1),
        slot_confidence_ptr=metadata.draft_confidence_by_slot,
        token_confidence_ptr=metadata.token_confidence,
        NUM_DRAFTS=num_speculative_tokens,
    )
