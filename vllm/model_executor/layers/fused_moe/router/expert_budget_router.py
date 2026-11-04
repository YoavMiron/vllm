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
            aggregate += _expert_probabilities(logits, valid)

        scores = tl.where(valid, aggregate, -float("inf"))
        shortlist = tl.full((BLOCK_E,), False, tl.int1)
        for _ in range(BUDGET):
            expert = tl.argmax(scores, axis=0, tie_break_left=True)
            shortlist |= experts == expert
            scores = tl.where(experts == expert, -float("inf"), scores)

        slots = tl.arange(0, BLOCK_K)
        for token in range(start, start + length):
            logits = tl.load(
                logits_ptr + token * LOGITS_STRIDE + experts,
                mask=valid,
                other=-float("inf"),
            ).to(tl.float32)
            probabilities = _expert_probabilities(logits, valid)
            scores = tl.where(shortlist, probabilities, -float("inf"))
            selected_weights = tl.full((BLOCK_K,), 0, tl.float32)
            selected_ids = tl.full((BLOCK_K,), 0, tl.int32)
            for k in range(TOP_K):
                expert = tl.argmax(scores, axis=0, tie_break_left=True)
                weight = tl.max(scores, axis=0)
                selected_weights = tl.where(slots == k, weight, selected_weights)
                selected_ids = tl.where(slots == k, expert, selected_ids)
                scores = tl.where(experts == expert, -float("inf"), scores)

            if RENORMALIZE:
                denominator = tl.sum(selected_weights, axis=0)
                selected_weights /= tl.where(denominator > 0, denominator, 1.0)
            tl.store(
                weights_ptr + token * TOP_K + slots,
                selected_weights,
                mask=slots < TOP_K,
            )
            tl.store(
                ids_ptr + token * TOP_K + slots,
                selected_ids,
                mask=slots < TOP_K,
            )


class ExpertBudgetRouter(FusedTopKRouter):
    """MoE-Spec substitution over each sequence's target verification tokens."""

    def __init__(
        self,
        top_k: int,
        global_num_experts: int,
        expert_budget: int,
        renormalize: bool = True,
    ):
        super().__init__(top_k, global_num_experts, renormalize=renormalize)
        if not top_k <= expert_budget <= global_num_experts:
            raise ValueError(
                "expert_budget must be between the layer's top_k "
                f"({top_k}) and number of experts ({global_num_experts})"
            )
        self.expert_budget = expert_budget

    @property
    def supports_monolithic_kernels(self) -> bool:
        return self.expert_budget == self.global_num_experts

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
        if (
            self.expert_budget == self.global_num_experts
            or not is_forward_context_available()
        ):
            return weights, ids
        metadata = get_forward_context().expert_budget_metadata
        if metadata is not None:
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
                RENORMALIZE=self.renormalize,
                BLOCK_E=triton.next_power_of_2(self.global_num_experts),
                BLOCK_K=triton.next_power_of_2(self.top_k),
            )
        return weights, ids
