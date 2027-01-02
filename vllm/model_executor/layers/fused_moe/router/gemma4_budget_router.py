# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verification-only expert selection for the Gemma 4 128-expert gate."""

from typing import TYPE_CHECKING

import torch

from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe.router.accept_moe_router import (
    _accept_moe_eligible,
)
from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import (
    CustomRoutingRouter,
)
from vllm.model_executor.layers.fused_moe.router.gb300_router import try_gemma4
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.model_executor.models.gemma4 import Gemma4Router


@triton.jit
def _mask_gemma4_logits(
    logits_ptr,
    starts_ptr,
    lengths_ptr,
    alpha_ptr,
    vote_scale_ptr,
    rows,
    BUDGET: tl.constexpr,
    POSITIONS: tl.constexpr,
    P: tl.constexpr,
):
    # Reference path. Only alter the private copy within real verification
    # spans. The native Gemma callback handles renormalization and scaling.
    req = tl.program_id(0)
    start = tl.load(starts_ptr + req).to(tl.int64)
    length = tl.load(lengths_ptr + req)
    if (length < 2) | (length > POSITIONS) | (start < 0) | (start + length > rows):
        return
    p = tl.arange(0, P)
    e = tl.arange(0, 128)
    active = p < length
    offsets = (start + p[:, None]) * 128 + e[None, :]
    logits = tl.load(logits_ptr + offsets, active[:, None], other=0.0).to(tl.float32)
    if tl.sum((~(tl.abs(logits) < float("inf"))).to(tl.int32)) != 0:
        return
    peak = tl.max(logits, 1)
    if BUDGET is None:
        # Use unscaled full-softmax probabilities on the natural top eight.
        # Rank by the native logit bits with lower expert ID breaking ties.
        bits = logits.to(tl.uint32, bitcast=True)
        ordered = bits ^ tl.where((bits >> 31) != 0, 0xFFFFFFFF, 0x80000000).to(
            tl.uint32
        )
        keys = (ordered.to(tl.int64) << 7) | (127 - e[None, :])
        cutoff = tl.min(tl.topk(keys, 8), 1)
        selected = keys >= cutoff[:, None]
        anchors = tl.sum((selected & (p[:, None] == 0)).to(tl.int32), 0) != 0
        numer = tl.exp(logits.to(tl.float64) - peak[:, None].to(tl.float64))
        probs = numer / tl.sum(numer, 1)[:, None]
        alpha = tl.load(alpha_ptr + p, active, other=0.0)
        demand = tl.sum(tl.where(selected, probs * alpha[:, None], 0.0), 0)
        if vote_scale_ptr is not None:
            demand *= tl.load(vote_scale_ptr + e).to(tl.float64)
        allowed = _accept_moe_eligible(demand, anchors, e)
    else:
        numer = tl.exp(logits - peak[:, None])
        probs = tl.div_rn(numer, tl.sum(numer, 1)[:, None])
        total = tl.full((128,), 0.0, tl.float32)
        for i in tl.static_range(P):
            total += tl.sum(
                tl.where((p == i)[:, None] & active[:, None], probs, 0.0), 0
            )
        ordered = tl.sort(total, descending=True)
        cutoff = tl.sum(tl.where(e == BUDGET - 1, ordered, 0.0), 0)
        higher = total > cutoff
        tied = total == cutoff
        remaining = BUDGET - tl.sum(higher.to(tl.int32), 0)
        allowed = higher | (tied & (tl.cumsum(tied.to(tl.int32), 0) <= remaining))
    tl.store(logits_ptr + offsets, -float("inf"), active[:, None] & ~allowed[None, :])


class Gemma4BudgetRouter(CustomRoutingRouter):
    def __init__(
        self,
        gate: "Gemma4Router",
        budget: int | None,
        positions: int,
        use_expert_scale: bool = False,
    ):
        super().__init__(8, 128, gate.routing_function)
        self.gate = gate
        self.expert_budget = budget
        self.positions = positions
        self.use_expert_scale = use_expert_scale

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
        if metadata is not None and metadata.starts.numel():
            alpha = metadata.commitment_weights
            assert (alpha is None) == (self.expert_budget is not None)
            if not torch.compiler.is_compiling() and indices_type in (
                None,
                torch.int32,
            ):
                result = try_gemma4(
                    router_logits,
                    self.gate.per_expert_scale,
                    metadata.starts,
                    metadata.lengths,
                    alpha,
                    self.expert_budget,
                    self.positions,
                    get_moe_padding_mask(router_logits.shape[0]),
                    self.use_expert_scale,
                )
                if result is not None:
                    return result
            router_logits = router_logits.clone(memory_format=torch.contiguous_format)
            _mask_gemma4_logits[(metadata.starts.numel(),)](
                router_logits,
                metadata.starts,
                metadata.lengths,
                alpha,
                self.gate.per_expert_scale if self.use_expert_scale else None,
                router_logits.shape[0],
                self.expert_budget,
                self.positions,
                triton.next_power_of_2(self.positions),
            )
        return super()._compute_routing(
            hidden_states, router_logits, indices_type, input_ids=input_ids
        )
