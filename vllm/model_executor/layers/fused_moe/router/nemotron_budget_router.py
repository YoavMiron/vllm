# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verification routing for Nemotron Super's single-group, biased sigmoid gate."""

import torch

from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe.router.accept_moe_router import (
    _eligible_routes,
)
from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    FusedTopKBiasRouter,
)
from vllm.model_executor.layers.fused_moe.router.gb300_router import try_nemotron
from vllm.triton_utils import tl, triton


@triton.jit
def _sigmoid_scores(logits):
    # Match the native topk_sigmoid handling of invalid logits.
    one = tl.full(logits.shape, 1.0, tl.float32)
    raw = tl.div_rn(one, 1.0 + tl.exp(-logits.to(tl.float32)))
    return tl.where(logits != logits, 0.0, raw)


@triton.jit
def _nemotron_verify(
    logits_ptr,
    bias_ptr,
    starts_ptr,
    lengths_ptr,
    weights_ptr,
    ids_ptr,
    alpha_ptr,
    STRIDE: tl.constexpr,
    BUDGET: tl.constexpr,
    POSITIONS: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    # One CTA per sequence. Reuse native IDs and normalized weights for votes.
    req = tl.program_id(0)
    start = tl.load(starts_ptr + req).to(tl.int64)
    length = tl.load(lengths_ptr + req)
    if length <= 1 or length > POSITIONS:
        return

    E: tl.constexpr = 512
    K: tl.constexpr = 22
    k = tl.arange(0, 32)
    e = tl.arange(0, E)
    bias = tl.load(bias_ptr + e).to(tl.float32)
    if BUDGET is None:
        p = tl.arange(0, BLOCK_P)
        active = p < length
        offset = (start + p[:, None]) * K + k[None, :]
        valid = active[:, None] & (k[None, :] < K)
        ids = tl.load(ids_ptr + offset, valid, other=0).to(tl.int32)
        if tl.sum(((ids < 0) | (ids >= E)).to(tl.int32)) != 0:
            return
        w = tl.load(weights_ptr + offset, valid, other=0.0)
        alpha = tl.load(alpha_ptr + p, active, other=0.0)
        votes = tl.where(p[:, None] == 0, -float("inf"), w * alpha[:, None])
        candidates, eligible = _eligible_routes(
            ids, votes, active, k, K, E, BLOCK_P * 32
        )
        allowed = tl.histogram(tl.where(eligible, candidates, E), E) > 0
    else:
        # MoE-Spec ranks the aggregate of native selection scores. A single
        # cutoff plus a prefix sum handles ties even for non-power-of-two caps.
        total = tl.full((E,), 0.0, tl.float32)
        for i in range(length):
            x = tl.load(logits_ptr + (start + i) * STRIDE + e)
            total += _sigmoid_scores(x) + bias
        ordered = tl.sort(total, descending=True)
        cutoff = tl.sum(tl.where(e == BUDGET - 1, ordered, 0.0), 0)
        above = total > cutoff
        tied = total == cutoff
        remaining = BUDGET - tl.sum(above.to(tl.int32), 0)
        allowed = above | (tied & (tl.cumsum(tied.to(tl.int32), 0) <= remaining))

    # Rank eight rows at once. The low bits encode the secondary key so
    # equal corrected scores choose the lower expert ID, including at zero.
    for first in range(0, length, 8):
        pos = first + tl.arange(0, 8)
        row = start + pos
        offsets = row[:, None] * K + k[None, :]
        valid_slot = (pos[:, None] < length) & (k[None, :] < K)
        native = tl.load(ids_ptr + offsets, valid_slot, other=0).to(tl.int32)
        keep = tl.gather(allowed.to(tl.int32), (native & 511).reshape((256,)), 0)
        change = tl.max(tl.where(valid_slot, 1 - keep.reshape((8, 32)), 0), 1) != 0
        change &= (pos < length) & (tl.min(native, 1) >= 0)
        if BUDGET is None:
            change &= pos > 0
        if tl.sum(change.to(tl.int32), 0) != 0:
            x = tl.load(
                logits_ptr + row[:, None] * STRIDE + e[None, :],
                change[:, None],
                other=0.0,
            )
            scores = _sigmoid_scores(x) + bias[None, :]
            bits = scores.to(tl.uint32, bitcast=True)
            bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
            sortable = bits ^ tl.where((bits >> 31) != 0, 0xFFFFFFFF, 0x80000000).to(
                tl.uint32
            )
            keys = (sortable.to(tl.uint64) << 9) | (511 - e[None, :]).to(tl.uint64)
            winners = tl.topk(tl.where(allowed[None, :], keys, 0), 32)
            chosen = 511 - (winners & 511).to(tl.int32)
            write = change[:, None] & valid_slot
            selected = tl.load(
                logits_ptr + row[:, None] * STRIDE + chosen, write, other=0.0
            )
            raw = tl.where(write, _sigmoid_scores(selected), 0.0)
            # Match topk_sigmoid's FP32 sum in winner order and multiply
            # by its rounded reciprocal. A tree reduction changes low bits.
            denom = tl.full((8,), 0.0, tl.float32)
            for j in tl.static_range(K):
                denom += tl.sum(tl.where(k[None, :] == j, raw, 0.0), 1)
            scale = tl.div_rn(
                tl.full((8,), 1.0, tl.float32), tl.where(denom > 0, denom, 1.0)
            )
            weights = raw * scale[:, None]
            tl.store(ids_ptr + offsets, chosen, write)
            tl.store(weights_ptr + offsets, weights, write)


class NemotronBudgetRouter(FusedTopKBiasRouter):
    """Keep the shared expert and routed output scaling in the model runner."""

    def __init__(self, bias: torch.Tensor, expert_budget: int | None, positions: int):
        super().__init__(22, 512, e_score_correction_bias=bias)
        self.expert_budget = expert_budget
        self.positions = positions

    @property
    def supports_monolithic_kernels(self) -> bool:
        return False

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        metadata = None
        if router_logits.shape[0] > 1 and is_forward_context_available():
            metadata = get_forward_context().expert_budget_metadata
        if metadata is not None:
            assert (metadata.commitment_weights is None) == (
                self.expert_budget is not None
            )
        bias = self.e_score_correction_bias
        assert bias is not None
        if (
            metadata is not None
            and self.positions <= 8
            and indices_type in (None, torch.int32)
            and not torch.compiler.is_compiling()
        ):
            result = try_nemotron(
                router_logits,
                bias,
                metadata.starts,
                metadata.lengths,
                metadata.commitment_weights,
                self.expert_budget,
                self.positions,
                get_moe_padding_mask(router_logits.shape[0]),
            )
            if result is not None:
                return result
        weights, ids = super()._compute_routing(
            hidden_states, router_logits, indices_type, input_ids=input_ids
        )
        if metadata is not None:
            _nemotron_verify[(metadata.starts.numel(),)](
                router_logits,
                bias,
                metadata.starts,
                metadata.lengths,
                weights,
                ids,
                metadata.commitment_weights,
                router_logits.stride(0),
                self.expert_budget,
                self.positions,
                triton.next_power_of_2(self.positions),
                num_warps=8,
            )
        return weights, ids
