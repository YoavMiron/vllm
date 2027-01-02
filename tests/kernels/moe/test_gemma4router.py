# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.model_executor.models.gemma4 import (
    gemma4_fused_routing_kernel_triton,
    gemma4_routing_function_torch,
)


def sort_by_id(w, ids):
    order = ids.argsort(dim=-1)
    return w.gather(1, order), ids.gather(1, order)


# Gemma4 MoE Model has context length of 250K
# the minus 1 is to ensure that edge cases are tested
@pytest.mark.parametrize("num_tokens", [1, 2, 2048, 250000])
@pytest.mark.parametrize("num_experts", [128])  # gemma4 moe experts
@pytest.mark.parametrize("topk", [8])  # gemma4 topk
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half, torch.float32])
def test_gemma4_routing_kernel_triton(
    num_tokens: int,
    num_experts: int,
    topk: int,
    dtype: torch.dtype,
):
    torch.manual_seed(0)

    gating = torch.randn(num_tokens, num_experts, dtype=dtype, device="cuda")
    scales = torch.rand(num_experts, dtype=torch.float32, device="cuda")

    ref_w, ref_ids = gemma4_routing_function_torch(gating, topk, scales)
    tri_w, tri_ids = gemma4_fused_routing_kernel_triton(gating, topk, scales)

    # Sort by expert id — to remove tie-breaking differences
    ref_ws, ref_is = sort_by_id(ref_w, ref_ids)
    tri_ws, tri_is = sort_by_id(tri_w, tri_ids)

    ids_match = (ref_is == tri_is).all().item()
    weights_match = torch.allclose(ref_ws, tri_ws, atol=1e-2, rtol=1e-2)
    all_match = ids_match and weights_match
    max_err = (ref_ws - tri_ws).abs().max().item()
    print(
        f"T={num_tokens:5d} E={num_experts:4d} K={topk} "
        f"{str(dtype).split('.')[-1]:7s} ids={ids_match} max_Δweight={max_err:.2e}"
    )
    if not all_match:
        bad = (ref_is != tri_is).any(dim=-1).nonzero(as_tuple=True)[0]
        if len(bad):
            r = bad[0].item()
            print(
                f"  first bad row {r}: ref_ids={ref_ids[r].tolist()} "
                f"tri_ids={tri_ids[r].tolist()}"
            )
        assert all_match


@pytest.mark.parametrize(
    ("num_tokens", "num_real"), [(1, 0), (16, 9), (24, 17), (512, 500)]
)
def test_gemma4_routing_kernel_triton_skips_padding(num_tokens: int, num_real: int):
    torch.manual_seed(0)
    num_experts, topk = 128, 8
    gating = torch.randn(num_tokens, num_experts, dtype=torch.bfloat16, device="cuda")
    scales = torch.rand(num_experts, dtype=torch.float32, device="cuda")
    # CUDA-graph padding fills the tail of the batch.
    is_padding = torch.arange(num_tokens, device="cuda") >= num_real

    ref_w, ref_ids = gemma4_fused_routing_kernel_triton(gating, topk, scales)
    w, ids = gemma4_fused_routing_kernel_triton(
        gating, topk, scales, is_padding=is_padding
    )

    # Real rows are bit-identical to the unmasked call; padding rows select nothing.
    assert torch.equal(ids[:num_real], ref_ids[:num_real])
    assert torch.equal(w[:num_real], ref_w[:num_real])
    assert (ids[num_real:] == -1).all()
    assert (w[num_real:] == 0).all()


@pytest.mark.usefixtures("dist_init")
@pytest.mark.parametrize("budget,scaled", [(None, False), (None, True), (17, False)])
@pytest.mark.parametrize("positions", [8, 16])
def test_gemma4_verification_replay(budget, scaled, positions):
    """Budget only live spans. Learned scales always apply to final weights."""
    from transformers import Gemma4TextConfig

    from vllm.forward_context import (
        ExpertBudgetMetadata,
        ForwardContext,
        override_forward_context,
    )
    from vllm.model_executor.layers.fused_moe.router.gemma4_budget_router import (
        Gemma4BudgetRouter,
    )
    from vllm.model_executor.models.gemma4 import Gemma4Router

    torch.manual_seed(17)
    gate = Gemma4Router(Gemma4TextConfig(hidden_size=64, num_experts=128)).cuda()
    scale = gate.per_expert_scale.detach()
    scale.uniform_(0.25, 1.75)
    router = Gemma4BudgetRouter(gate, budget, positions, scaled)
    logits = torch.randn(positions + 10, 128, device="cuda")
    hidden = torch.empty(len(logits), 64, device="cuda")
    alpha = 0.8 ** torch.arange(positions, device="cuda", dtype=torch.float64)
    starts = torch.tensor([1, positions + 3], device="cuda", dtype=torch.int32)
    lengths = torch.zeros_like(starts)
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        expert_budget_metadata=ExpertBudgetMetadata(
            starts=starts,
            lengths=lengths,
            commitment_weights=alpha if budget is None else None,
        ),
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), override_forward_context(ctx):
        router.select_experts(hidden, logits)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), override_forward_context(ctx):
        actual = router.select_experts(hidden, logits)

    for sizes in [(positions, 5), (3, 0), (0, 0)]:
        logits.normal_()
        lengths.copy_(torch.tensor(sizes, device="cuda", dtype=torch.int32))
        original = logits.clone()
        graph.replay()
        assert torch.equal(original, logits)
        masked = logits.clone()
        for start, length in zip([1, positions + 3], sizes):
            if not length:
                continue
            rows = masked[start : start + length]
            if budget is None:
                ids = rows.argsort(dim=1, descending=True, stable=True)[:, :8]
                prob = rows.double().softmax(1)
                votes = torch.zeros_like(prob).scatter_(1, ids, prob.gather(1, ids))
                demand = (votes * alpha[:length, None]).sum(0)
                demand[ids[0]] = 0
                if scaled:
                    demand *= scale
                q = demand[demand > 0]
                q /= q.sum()
                count = min(len(q), max(2, int((-(q * q.log()).sum()).exp().ceil())))
                extra = demand.argsort(descending=True, stable=True)[:count]
                eligible = torch.cat([ids[0], extra])
            else:
                total = rows.softmax(1).sum(0)
                eligible = total.argsort(descending=True, stable=True)[:budget]
            allowed = torch.zeros(128, device="cuda", dtype=torch.bool)
            allowed[eligible] = True
            rows[:, ~allowed] = -torch.inf
        expected = gemma4_fused_routing_kernel_triton(masked, 8, scale)
        assert torch.equal(actual[1], expected[1])
        assert torch.equal(actual[0], expected[0])

    if budget is not None:
        # The eighth expert's FP32 vote is subnormal. Flushing it to zero
        # during shortlisting would let smaller IDs displace expert 127.
        logits.fill_(-120.0)
        logits[:, :7] = 0.0
        logits[:, 127] = -90.0
        lengths[0] = positions
        graph.replay()
        assert (actual[1][1 : positions + 1, -1] == 127).all()


@pytest.mark.usefixtures("dist_init")
def test_gemma4_accept_moe_scale_switch():
    """A small learned scale difference reverses a close vote at the cutoff."""
    from transformers import Gemma4TextConfig

    from vllm.forward_context import (
        ExpertBudgetMetadata,
        ForwardContext,
        override_forward_context,
    )
    from vllm.model_executor.layers.fused_moe.router.gemma4_budget_router import (
        Gemma4BudgetRouter,
    )
    from vllm.model_executor.models.gemma4 import Gemma4Router

    gate = Gemma4Router(Gemma4TextConfig(hidden_size=64, num_experts=128)).cuda()
    scale = gate.per_expert_scale.detach()
    scale[9], scale[10] = 0.98046875, 1.0234375
    logits = torch.full((4, 128), -4.0, device="cuda")
    logits[:, :7] = 1
    logits[range(4), [7, 8, 9, 10]] = 1
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        expert_budget_metadata=ExpertBudgetMetadata(
            starts=torch.tensor([0], device="cuda", dtype=torch.int32),
            lengths=torch.tensor([4], device="cuda", dtype=torch.int32),
            commitment_weights=torch.tensor(
                [1, 1, 0.01, 0.0099], device="cuda", dtype=torch.float64
            ),
        ),
    )
    hidden = torch.empty(4, 64, device="cuda")
    with override_forward_context(ctx):
        for scaled, excluded in [(False, 10), (True, 9)]:
            router = Gemma4BudgetRouter(gate, None, 4, scaled)
            weights, ids = router.select_experts(hidden, logits)
            # Protect the root and admit exactly two extra experts. Dropping
            # 9 or 10 brings the lower-ID root expert 7 back on that row.
            expected = logits.clone()
            expected[:, excluded] = -torch.inf
            ref_w, ref_ids = gemma4_fused_routing_kernel_triton(expected, 8, scale)
            assert torch.equal(ids, ref_ids)
            assert torch.equal(weights, ref_w)

        # With the seven common anchors removed, demand is proportional to
        # (1, a, b). Each pair below is indistinguishable in FP32. In the
        # first pair the cutoff rank changes. In the second, exp(H) crosses
        # two at a = b = 0.14690768667020775.
        scale[9:11] = 0.5
        for scaled in (False, True):
            router = Gemma4BudgetRouter(gate, None, 4, scaled)
            factor = 2.0 if scaled else 1.0
            for a, b, excluded in [
                (0.01, 0.01, 10),
                (0.01, 0.01000000001, 9),
                (0.1469076865, 0.1469076865, 10),
                (0.1469076868, 0.1469076868, None),
            ]:
                ctx.expert_budget_metadata.commitment_weights.copy_(
                    torch.tensor(
                        [1, 1, a * factor, b * factor],
                        device="cuda",
                        dtype=torch.float64,
                    )
                )
                expected = logits.clone()
                if excluded is not None:
                    expected[:, excluded] = -torch.inf
                ref_w, ref_ids = gemma4_fused_routing_kernel_triton(expected, 8, scale)
                weights, ids = router.select_experts(hidden, logits)
                assert torch.equal(ids, ref_ids)
                assert torch.equal(weights, ref_w)

            # The ninth candidate shares its prefix with the other eight,
            # but its last mantissa bit makes it the strongest root expert.
            logits[0, 11] = 1.0 + 2**-23
            weights, ids = router.select_experts(hidden, logits)
            ref_w, ref_ids = gemma4_fused_routing_kernel_triton(logits, 8, scale)
            assert torch.equal(ids[0], ref_ids[0])
            assert torch.equal(weights[0], ref_w[0])
            logits[0, 11] = -4.0
