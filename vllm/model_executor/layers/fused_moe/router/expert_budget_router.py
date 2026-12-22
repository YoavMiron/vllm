# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter,
)
from vllm.triton_utils import tl, triton


@triton.jit
def _expert_probabilities(logits, valid):
    scores = tl.exp(logits - tl.max(logits, axis=0))
    probabilities = scores / tl.sum(scores, axis=0)
    # Match the native router's handling of non-finite softmax outputs.
    return tl.where(valid & (tl.abs(probabilities) < float("inf")), probabilities, 0.0)


@triton.jit
def _budgeted_routing_kernel(
    logits_ptr,
    starts_ptr,
    lengths_ptr,
    weights_ptr,
    ids_ptr,
    LOGITS_STRIDE: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    BUDGET: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    confidence_ptr=None,
    REUSE_STRENGTH: tl.constexpr = None,
):
    request = tl.program_id(0)
    start = tl.load(starts_ptr + request).to(tl.int64)
    length = tl.load(lengths_ptr + request)
    if length > 0:
        experts = tl.arange(0, BLOCK_E)
        valid = experts < NUM_EXPERTS
        aggregate = tl.full((BLOCK_E,), 0, tl.float32)
        for token in range(start, start + length):
            logits = tl.load(
                logits_ptr + token * LOGITS_STRIDE + experts,
                mask=valid,
                other=-float("inf"),
            ).to(tl.float32)
            if REUSE_STRENGTH is None:
                aggregate += _expert_probabilities(logits, valid)
            else:
                confidence = tl.load(confidence_ptr + token)
                aggregate += confidence * tl.where(valid, logits, 0.0)

        scores = tl.where(valid, aggregate, -float("inf"))
        if REUSE_STRENGTH is None:
            shortlist = tl.full((BLOCK_E,), False, tl.int1)
            for _ in range(BUDGET):
                expert = tl.argmax(scores, axis=0, tie_break_left=True)
                shortlist |= experts == expert
                scores = tl.where(experts == expert, -float("inf"), scores)
        else:
            # Native routing was already computed. Keep it for an undefined span.
            if tl.sum((valid & ~(tl.abs(aggregate) < float("inf"))).to(tl.int32), 0):
                return
            ranked = tl.sort(scores, descending=True)
            cutoff = tl.sum(tl.where(experts == BUDGET - 1, ranked, 0.0), 0)
            above = scores > cutoff
            tied = scores == cutoff
            remaining = BUDGET - tl.sum(above.to(tl.int32), 0)
            shortlist = above | (tied & (tl.cumsum(tied.to(tl.int32), 0) <= remaining))

        slots = tl.arange(0, BLOCK_K)
        for token in range(start, start + length):
            logits = tl.load(
                logits_ptr + token * LOGITS_STRIDE + experts,
                mask=valid,
                other=-float("inf"),
            ).to(tl.float32)
            write_row = True
            if REUSE_STRENGTH is None:
                probabilities = _expert_probabilities(logits, valid)
                scores = tl.where(shortlist, probabilities, -float("inf"))
            else:
                ranked = tl.sort(logits, descending=True)
                next_logit = tl.sum(tl.where(experts == TOP_K, ranked, 0.0), 0)
                bias = REUSE_STRENGTH * (tl.max(logits, 0) - next_logit)
                scores = logits + tl.where(shortlist, bias, 0.0)
                write_row = (
                    tl.sum((valid & ~(tl.abs(scores) < float("inf"))).to(tl.int32), 0)
                    == 0
                )
                if not RENORMALIZE:
                    probabilities = _expert_probabilities(logits, valid)
            selected_weights = tl.full((BLOCK_K,), 0, tl.float32)
            selected_ids = tl.full((BLOCK_K,), 0, tl.int32)
            for k in range(TOP_K):
                expert = tl.argmax(scores, axis=0, tie_break_left=True)
                if REUSE_STRENGTH is None:
                    weight = tl.max(scores, axis=0)
                elif RENORMALIZE:
                    weight = tl.sum(tl.where(experts == expert, logits, 0.0), 0)
                else:
                    weight = tl.sum(tl.where(experts == expert, probabilities, 0.0), 0)
                selected_weights = tl.where(slots == k, weight, selected_weights)
                selected_ids = tl.where(slots == k, expert, selected_ids)
                scores = tl.where(experts == expert, -float("inf"), scores)

            if RENORMALIZE:
                if REUSE_STRENGTH is not None:
                    # A preferred expert can have an underflowed full-softmax
                    # probability. Normalize directly over its original logits.
                    selected_weights = tl.where(
                        slots < TOP_K, selected_weights, -float("inf")
                    )
                    selected_weights = tl.exp(
                        selected_weights - tl.max(selected_weights, 0)
                    )
                denominator = tl.sum(selected_weights, axis=0)
                selected_weights /= tl.where(denominator > 0, denominator, 1.0)
            tl.store(
                weights_ptr + token * TOP_K + slots,
                selected_weights,
                mask=(slots < TOP_K) & write_row,
            )
            tl.store(
                ids_ptr + token * TOP_K + slots,
                selected_ids,
                mask=(slots < TOP_K) & write_row,
            )


class ExpertBudgetRouter(FusedTopKRouter):
    """Hard expert budgeting or soft reuse gating during target verification."""

    def __init__(
        self,
        top_k: int,
        global_num_experts: int,
        expert_budget: int,
        renormalize: bool = True,
        reuse_gate_strength: float | None = None,
    ):
        super().__init__(top_k, global_num_experts, renormalize=renormalize)
        if not top_k <= expert_budget <= global_num_experts:
            raise ValueError(
                "expert_budget must be between the layer's top_k "
                f"({top_k}) and number of experts ({global_num_experts})"
            )
        self.reuse_gate_strength = reuse_gate_strength
        self.expert_budget = expert_budget

    @property
    def supports_monolithic_kernels(self) -> bool:
        return (
            self.expert_budget == self.global_num_experts
            or self.reuse_gate_strength == 0
        )

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights, ids = super()._compute_routing(
            hidden_states, router_logits, indices_type, input_ids=input_ids
        )
        if self.supports_monolithic_kernels or not is_forward_context_available():
            return weights, ids
        metadata = get_forward_context().expert_budget_metadata
        if metadata is not None:
            assert (
                self.reuse_gate_strength is None
                or metadata.token_confidence is not None
            )
            _budgeted_routing_kernel[(metadata.starts.numel(),)](
                router_logits,
                metadata.starts,
                metadata.lengths,
                weights,
                ids,
                LOGITS_STRIDE=router_logits.stride(0),
                NUM_EXPERTS=self.global_num_experts,
                TOP_K=self.top_k,
                BUDGET=self.expert_budget,
                confidence_ptr=metadata.token_confidence,
                REUSE_STRENGTH=self.reuse_gate_strength,
                RENORMALIZE=self.renormalize,
                BLOCK_E=triton.next_power_of_2(self.global_num_experts),
                BLOCK_K=triton.next_power_of_2(self.top_k),
            )
        return weights, ids
