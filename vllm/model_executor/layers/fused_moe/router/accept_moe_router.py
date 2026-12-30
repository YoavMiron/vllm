# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter,
)
from vllm.model_executor.layers.fused_moe.router.gb300_router import try_fused
from vllm.triton_utils import tl, triton


@triton.jit
def _accept_moe_eligible(utility, anchor, experts):
    residual = tl.where(anchor, 0.0, utility)
    mass = tl.sum(residual, 0)
    q = residual / tl.where(mass > 0, mass, 1.0)
    entropy = -tl.sum(q * tl.log(tl.where(q > 0, q, 1.0)), 0)
    support = tl.sum((residual > 0).to(tl.int32), 0)
    # With multiple positive entries the true rank exceeds one, even when
    # exp(entropy) rounds down to exactly one for a very concentrated profile.
    count = tl.minimum(tl.maximum(2, tl.ceil(tl.exp(entropy)).to(tl.int32)), support)

    ordered = tl.sort(residual, descending=True)
    cutoff = tl.sum(tl.where(experts == count - 1, ordered, 0.0), 0)
    above = residual > cutoff
    tied = (residual == cutoff) & (residual > 0)
    remaining = count - tl.sum(above.to(tl.int32), 0)
    return anchor | above | (tied & (tl.cumsum(tied.to(tl.int32), 0) <= remaining))


@triton.jit
def _sum_expert_votes(left_id, left_sum, right_id, right_sum):
    # Inputs are sorted by expert ID. Sum each contiguous run independently.
    return right_id, tl.where(left_id == right_id, left_sum + right_sum, right_sum)


@triton.jit
def _eligible_routes(
    ids, votes, active, k, K: tl.constexpr, E: tl.constexpr, C: tl.constexpr
):
    # Sort by expert then position so equal utility is resolved by expert ID.
    offsets = tl.arange(0, C)
    candidate_ids = tl.where(active[:, None] & (k[None, :] < K), ids, E)
    order = tl.sort(candidate_ids.reshape((C,)) * C + offsets)
    expert = order // C
    vote = tl.gather(votes.reshape((C,)), order % C, 0)
    _, total = tl.associative_scan((expert, vote), 0, _sum_expert_votes)
    last = (offsets == C - 1) | (expert != tl.gather(expert, (offsets + 1) % C, 0))
    total = tl.where(last & (expert < E), total, 0.0)
    eligible = _accept_moe_eligible(total, total == -float("inf"), offsets)

    return expert, eligible


@triton.jit
def _accept_moe_block(
    logits_ptr,
    commitment_ptr,
    weights_ptr,
    ids_ptr,
    start,
    length,
    LOGITS_STRIDE: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    # One tile holds every token of a short verification block. Native IDs
    # identify the voting experts even when FP32 softmax ties or underflows.
    p = tl.arange(0, BLOCK_P)
    e = tl.arange(0, BLOCK_E)
    k = tl.arange(0, BLOCK_K)
    rows = start + p
    active = p < length
    logits = tl.load(
        logits_ptr + rows[:, None] * LOGITS_STRIDE + e[None, :],
        active[:, None] & (e[None, :] < E),
        other=-float("inf"),
    ).to(tl.float32)
    peak = tl.max(logits, 1)
    bad = active & (
        (tl.abs(peak) == float("inf"))
        | (tl.max((logits != logits).to(tl.int32), 1) != 0)
    )
    ids = tl.load(
        ids_ptr + rows[:, None] * K + k[None, :],
        active[:, None] & (k[None, :] < K),
        other=0,
    ).to(tl.int32)
    invalid_id = tl.max(((ids < 0) | (ids >= E)).to(tl.int32), 1) != 0
    if tl.sum((bad | invalid_id).to(tl.int32), 0) != 0:
        return
    # Compute full-softmax mass but accumulate votes only on the P*K natural
    # routes. No other expert can enter the eligible set.
    peak = tl.where(active, peak, 0.0)
    exp_logits = tl.exp(logits.to(tl.float64) - peak[:, None].to(tl.float64))
    denom = tl.where(active, tl.sum(exp_logits, 1), 1.0)
    alpha = tl.load(commitment_ptr + p, active, other=0.0)
    # Indexed global reads hit the same logit tile without staging the full
    # FP64 exponent matrix in shared memory for a cross-warp gather.
    natural_logits = tl.load(
        logits_ptr + rows[:, None] * LOGITS_STRIDE + ids, active[:, None], other=0.0
    ).to(tl.float64)
    probs = tl.exp(natural_logits - peak[:, None].to(tl.float64)) / denom[:, None]
    # A root vote marks the expert as an anchor throughout the segmented sum.
    votes = tl.where(p[:, None] == 0, -float("inf"), probs * alpha[:, None])
    C: tl.constexpr = BLOCK_P * BLOCK_K
    expert, eligible = _eligible_routes(ids, votes, active, k, K, E, C)
    membership = tl.histogram(tl.where(eligible, expert, BLOCK_E), BLOCK_E)
    allowed = tl.gather(membership, ids.reshape((C,)), 0).reshape((BLOCK_P, BLOCK_K))
    reroute = (
        (p > 0)
        & active
        & (tl.max(((allowed == 0) & (k[None, :] < K)).to(tl.int32), 1) != 0)
    )
    if tl.sum(reroute.to(tl.int32), 0) == 0:
        return
    candidates = tl.load(
        logits_ptr + rows[:, None] * LOGITS_STRIDE + expert[None, :],
        active[:, None] & eligible[None, :],
        other=-float("inf"),
    ).to(tl.float32)
    if RENORMALIZE:
        best = tl.max(candidates, 1)
        if tl.sum((active & (best == -float("inf"))).to(tl.int32), 0) != 0:
            return

    # Lexicographic keys let one parallel top-k resolve all rows, including
    # ties at -inf. Zero is reserved for ineligible experts.
    bits = candidates.to(tl.uint32, bitcast=True)
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    ordered = bits ^ tl.where((bits >> 31) != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
    tie = (BLOCK_E - expert).to(tl.uint32)
    if logits_ptr.dtype.element_ty.primitive_bitwidth == 16:
        # A 16-bit logit widened to FP32 has at least 13 unused mantissa
        # bits. Both the score and the secondary ID fit in a 32-bit key.
        keys = (ordered & 0xFFFFE000) | tie[None, :]
        winners = tl.topk(tl.where(eligible[None, :], keys, 0), BLOCK_K)
        chosen = BLOCK_E - (winners & 0x1FFF).to(tl.int32)
    else:
        keys = (ordered.to(tl.uint64) << 32) | tie[None, :].to(tl.uint64)
        winners = tl.topk(tl.where(eligible[None, :], keys, 0), BLOCK_K)
        chosen = BLOCK_E - winners.to(tl.uint32).to(tl.int32)
    # Non-power-of-two K can leave unused result slots without a winner.
    chosen = tl.where(k[None, :] < K, chosen, 0)
    selected = tl.load(
        logits_ptr + rows[:, None] * LOGITS_STRIDE + chosen, active[:, None], other=0.0
    ).to(tl.float32)
    if RENORMALIZE:
        selected = tl.where(k[None, :] < K, selected, -float("inf"))
        numer = tl.exp(selected - tl.max(selected, 1)[:, None])
        weights = numer / tl.sum(numer, 1)[:, None]
    else:
        weights = (
            tl.exp(selected.to(tl.float64) - peak[:, None].to(tl.float64))
            / denom[:, None]
        )
    write = reroute[:, None] & (k[None, :] < K)
    tl.store(ids_ptr + rows[:, None] * K + k[None, :], chosen, write)
    tl.store(weights_ptr + rows[:, None] * K + k[None, :], weights, write)


@triton.jit
def _accept_moe_kernel(
    logits_ptr,
    starts_ptr,
    lengths_ptr,
    commitment_ptr,
    weights_ptr,
    ids_ptr,
    LOGITS_STRIDE: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    POSITIONS: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    req = tl.program_id(0)
    start = tl.load(starts_ptr + req).to(tl.int64)
    length = tl.load(lengths_ptr + req)
    if length <= 1 or length > POSITIONS:
        return
    # Bound the register footprint. Longer chains and larger expert tables
    # retain the streaming implementation.
    if (
        triton.next_power_of_2(POSITIONS) * BLOCK_E <= 2048
        and BLOCK_K <= 16
        and triton.next_power_of_2(POSITIONS) * BLOCK_K <= 128
    ):
        _accept_moe_block(
            logits_ptr,
            commitment_ptr,
            weights_ptr,
            ids_ptr,
            start,
            length,
            LOGITS_STRIDE,
            E,
            K,
            RENORMALIZE,
            BLOCK_E,
            BLOCK_K,
            triton.next_power_of_2(POSITIONS),
        )
        return
    experts = tl.arange(0, BLOCK_E)
    slots = tl.arange(0, BLOCK_K)
    valid = experts < E
    root_ids = tl.load(ids_ptr + start * K + slots, slots < K, other=BLOCK_E)
    anchor = tl.histogram(root_ids.to(tl.int32), BLOCK_E) > 0
    utility = tl.full((BLOCK_E,), 0.0, tl.float64)
    defined = True
    has_masked_logits = False
    for offset in range(length):
        row = start + offset
        logits = tl.load(
            logits_ptr + row * LOGITS_STRIDE + experts, valid, other=-float("inf")
        ).to(tl.float64)
        maximum = tl.max(logits, 0)
        defined &= (tl.abs(maximum) < float("inf")) & (
            tl.sum((logits != logits).to(tl.int32), 0) == 0
        )
        has_masked_logits |= (
            tl.sum((valid & (logits == -float("inf"))).to(tl.int32), 0) > 0
        )
        if offset > 0:
            # The root contributes exclusively to anchors, which Eq. 6 excludes.
            ids = tl.load(ids_ptr + row * K + slots, slots < K, other=BLOCK_E)
            natural = tl.histogram(ids.to(tl.int32), BLOCK_E) > 0
            exp_logits = tl.exp(logits - maximum)
            probability = exp_logits / tl.sum(exp_logits, 0)
            alpha = tl.load(commitment_ptr + offset)
            utility += tl.where(natural, alpha * probability, 0.0)

    if not defined:
        return
    eligible = _accept_moe_eligible(utility, anchor, experts)
    if RENORMALIZE and has_masked_logits:
        # Every rerouted row needs some finite eligible mass. Check before
        # overwriting any native outputs so fallback covers the whole block.
        for offset in range(1, length):
            logits = tl.load(
                logits_ptr + (start + offset) * LOGITS_STRIDE + experts,
                eligible,
                other=-float("inf"),
            )
            defined &= tl.max(logits, 0) > -float("inf")
        if not defined:
            return
    for offset in range(1, length):
        row = start + offset
        ids = tl.load(ids_ptr + row * K + slots, slots < K, other=0).to(tl.int32)
        allowed = tl.gather(eligible.to(tl.int32), ids, 0)
        if tl.sum(((slots < K) & (allowed == 0)).to(tl.int32), 0):
            logits = tl.load(
                logits_ptr + row * LOGITS_STRIDE + experts, valid, other=-float("inf")
            ).to(tl.float32)
            available = eligible
            selected = tl.full((BLOCK_K,), -float("inf"), tl.float32)
            chosen = tl.full((BLOCK_K,), 0, tl.int32)
            for k in range(K):
                best = tl.max(tl.where(available, logits, -float("inf")), 0)
                expert = tl.min(
                    tl.where(available & (logits == best), experts, BLOCK_E), 0
                )
                chosen = tl.where(slots == k, expert, chosen)
                selected = tl.where(slots == k, best, selected)
                available &= experts != expert
            if RENORMALIZE:
                exp_selected = tl.exp(selected - tl.max(selected, 0))
                weights = exp_selected / tl.sum(exp_selected, 0)
            else:
                maximum = tl.max(logits, 0)
                weights = tl.exp(selected - maximum) / tl.sum(
                    tl.exp(logits - maximum), 0
                )
            tl.store(ids_ptr + row * K + slots, chosen, slots < K)
            tl.store(weights_ptr + row * K + slots, weights, slots < K)


class AcceptMoERouter(FusedTopKRouter):
    """Root-anchored, commitment-weighted expert selection for MTP verification."""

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
        if (
            metadata is not None
            and self.global_num_experts == 256
            and self.top_k == 8
            and self.renormalize
            and self.scoring_func == "softmax"
            and indices_type in (None, torch.int32)
            and not torch.compiler.is_compiling()
        ):
            alpha = metadata.commitment_weights
            assert alpha is not None
            result = try_fused(
                router_logits,
                metadata.starts,
                metadata.lengths,
                alpha,
                get_moe_padding_mask(router_logits.shape[0]),
            )
            if result is not None:
                return result

        weights, ids = super()._compute_routing(
            hidden_states, router_logits, indices_type, input_ids=input_ids
        )
        if metadata is not None:
            alpha = metadata.commitment_weights
            assert alpha is not None
            _accept_moe_kernel[(metadata.starts.numel(),)](
                router_logits,
                metadata.starts,
                metadata.lengths,
                alpha,
                weights,
                ids,
                LOGITS_STRIDE=router_logits.stride(0),
                E=self.global_num_experts,
                K=self.top_k,
                POSITIONS=alpha.numel(),
                RENORMALIZE=self.renormalize,
                BLOCK_E=triton.next_power_of_2(self.global_num_experts),
                BLOCK_K=triton.next_power_of_2(self.top_k),
            )
        return weights, ids
