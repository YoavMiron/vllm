# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the MoE fused topk kernel.

Run `pytest tests/kernels/moe/test_fused_topk.py`.
"""

import pytest
import torch

from vllm.config import (
    CacheConfig,
    KernelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.forward_context import (
    ExpertBudgetMetadata,
    ForwardContext,
    override_forward_context,
)
from vllm.model_executor.layers.fused_moe.router.accept_moe_router import (
    AcceptMoERouter,
)
from vllm.model_executor.layers.fused_moe.router.expert_budget_router import (
    ExpertBudgetRouter,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    FusedTopKBiasRouter,
    fused_topk_bias,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter,
    fused_topk,
)
from vllm.model_executor.layers.fused_moe.router.nemotron_budget_router import (
    NemotronBudgetRouter,
)
from vllm.model_executor.layers.fused_moe.router.router_factory import (
    create_fused_moe_router,
)
from vllm.platforms import current_platform


def torch_topk(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    e_score_correction_bias: torch.Tensor = None,
    scoring_func: str = "softmax",
):
    if scoring_func == "softmax":
        scores = torch.softmax(gating_output.float(), dim=-1)
    else:
        assert scoring_func == "sigmoid"
        scores = torch.sigmoid(gating_output.float())

    if e_score_correction_bias is not None:
        num_experts = gating_output.shape[-1]
        scores_for_choice = scores.view(
            -1, num_experts
        ) + e_score_correction_bias.unsqueeze(0)
        _, topk_ids = torch.topk(scores_for_choice, k=topk, dim=-1)
        topk_weights = scores.gather(1, topk_ids)
    else:
        topk_weights, topk_ids = torch.topk(scores, k=topk, dim=-1)

    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

    return topk_weights, topk_ids


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="This test is skipped on non-CUDA platform.",
)
@pytest.mark.parametrize("num_tokens", [1, 33, 56])
@pytest.mark.parametrize("hidden_size", [1024, 2048])
@pytest.mark.parametrize("num_experts", [6, 16])
@pytest.mark.parametrize("topk", [3, 4])
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("scoring_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half, torch.float32])
def test_fused_topk(
    num_tokens: int,
    hidden_size: int,
    num_experts: int,
    topk: int,
    renormalize: bool,
    scoring_func: str,
    dtype: torch.dtype,
):
    torch.manual_seed(0)
    hidden_states = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")
    gating_output = torch.randn((num_tokens, num_experts), dtype=dtype, device="cuda")

    topk_weights_ref, topk_ids_ref = torch_topk(
        gating_output=gating_output,
        topk=topk,
        renormalize=renormalize,
        scoring_func=scoring_func,
    )

    topk_weights, topk_ids, _ = fused_topk(
        hidden_states=hidden_states,
        gating_output=gating_output,
        topk=topk,
        renormalize=renormalize,
        scoring_func=scoring_func,
    )

    torch.testing.assert_close(
        topk_weights_ref.to(torch.float32), topk_weights, atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(topk_ids_ref.to(torch.int32), topk_ids, atol=0, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="This test is skipped on non-CUDA platform.",
)
@pytest.mark.parametrize("num_tokens", [1, 33, 56])
@pytest.mark.parametrize("hidden_size", [1024, 2048])
@pytest.mark.parametrize("num_experts", [6, 16, 352])
@pytest.mark.parametrize("topk", [3, 4])
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("scoring_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half, torch.float32])
def test_fused_topk_bias(
    num_tokens: int,
    hidden_size: int,
    num_experts: int,
    topk: int,
    renormalize: bool,
    scoring_func: str,
    dtype: torch.dtype,
):
    torch.manual_seed(0)
    hidden_states = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")
    gating_output = torch.randn((num_tokens, num_experts), dtype=dtype, device="cuda")
    e_score_correction_bias = torch.randn(
        (num_experts,), dtype=torch.float32, device="cuda"
    )

    topk_weights_ref, topk_ids_ref = torch_topk(
        gating_output=gating_output,
        topk=topk,
        renormalize=renormalize,
        e_score_correction_bias=e_score_correction_bias,
        scoring_func=scoring_func,
    )

    topk_weights, topk_ids = fused_topk_bias(
        hidden_states=hidden_states,
        gating_output=gating_output,
        e_score_correction_bias=e_score_correction_bias,
        topk=topk,
        renormalize=renormalize,
        scoring_func=scoring_func,
    )

    torch.testing.assert_close(
        topk_weights_ref.to(torch.float32), topk_weights, atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(topk_ids_ref.to(torch.int32), topk_ids, atol=0, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="This test is skipped on non-CUDA platform.",
)
@pytest.mark.parametrize("num_experts", [6, 8, 16])
@pytest.mark.parametrize("topk", [3, 4])
@pytest.mark.parametrize("scoring_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half, torch.float32])
def test_fused_topk_nan_inf_clamp(
    num_experts: int,
    topk: int,
    scoring_func: str,
    bad_value: float,
    dtype: torch.dtype,
):
    """Regression test for the NaN/Inf clamp in topk_softmax_kernels.cu.

    Degenerate hidden states (e.g., from CUDA graph padding) can produce
    NaN/Inf gating logits. Without the clamp, softmax/sigmoid outputs are
    NaN and the argmax loop picks expert 0 for every top-k slot (since
    "NaN > NaN" is false per IEEE 754), yielding duplicate expert IDs that
    crash downstream MoE sort kernels. The fix clamps NaN/Inf to 0 before
    argmax so index tie-breaking selects unique experts [0, 1, ..., k-1].
    """
    torch.manual_seed(0)
    num_tokens = 4
    hidden_size = 1024
    hidden_states = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")

    # Row 0: all normal. Rows 1-3: fully poisoned with NaN or Inf.
    gating_output = torch.randn((num_tokens, num_experts), dtype=dtype, device="cuda")
    gating_output[1:, :] = bad_value

    topk_weights, topk_ids, _ = fused_topk(
        hidden_states=hidden_states,
        gating_output=gating_output,
        topk=topk,
        renormalize=False,
        scoring_func=scoring_func,
    )

    # Normal row must still match the torch reference.
    ref_weights, ref_ids = torch_topk(
        gating_output=gating_output[:1],
        topk=topk,
        renormalize=False,
        scoring_func=scoring_func,
    )
    torch.testing.assert_close(
        ref_weights.to(torch.float32), topk_weights[:1], atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(ref_ids.to(torch.int32), topk_ids[:1], atol=0, rtol=0)

    # Poisoned rows: IDs must be unique (no duplicates) and weights must be
    # finite (no NaN/Inf propagation into downstream MoE kernels).
    for row in range(1, num_tokens):
        row_ids = topk_ids[row]
        assert row_ids.unique().numel() == topk, (
            f"Row {row} has duplicate expert IDs {row_ids.tolist()} "
            f"(bad_value={bad_value}, scoring_func={scoring_func})"
        )
        assert torch.isfinite(topk_weights[row]).all(), (
            f"Row {row} has non-finite weights {topk_weights[row].tolist()} "
            f"(bad_value={bad_value}, scoring_func={scoring_func})"
        )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="This test is skipped on non-CUDA platform.",
)
@pytest.mark.parametrize("num_experts", [6, 8, 16])
@pytest.mark.parametrize("topk", [3, 4])
@pytest.mark.parametrize("scoring_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half, torch.float32])
def test_fused_topk_bias_nan_inf_clamp(
    num_experts: int,
    topk: int,
    scoring_func: str,
    bad_value: float,
    dtype: torch.dtype,
):
    """Regression test: NaN/Inf in gating logits must not produce duplicate
    expert IDs or non-finite weights when e_score_correction_bias is present.

    Same scenario as test_fused_topk_nan_inf_clamp but exercising the bias
    path (fused_topk_bias) so the fix in topk_softmax_kernels.cu is covered
    for that entry point as well.
    """
    torch.manual_seed(0)
    num_tokens = 4
    hidden_size = 1024
    hidden_states = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")
    e_score_correction_bias = torch.randn(
        (num_experts,), dtype=torch.float32, device="cuda"
    )

    gating_output = torch.randn((num_tokens, num_experts), dtype=dtype, device="cuda")
    gating_output[1:, :] = bad_value

    topk_weights, topk_ids = fused_topk_bias(
        hidden_states=hidden_states,
        gating_output=gating_output,
        e_score_correction_bias=e_score_correction_bias,
        topk=topk,
        renormalize=False,
        scoring_func=scoring_func,
    )

    # Normal row must still match the torch reference.
    ref_weights, ref_ids = torch_topk(
        gating_output=gating_output[:1],
        topk=topk,
        renormalize=False,
        e_score_correction_bias=e_score_correction_bias,
        scoring_func=scoring_func,
    )
    torch.testing.assert_close(
        ref_weights.to(torch.float32), topk_weights[:1], atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(ref_ids.to(torch.int32), topk_ids[:1], atol=0, rtol=0)

    # Poisoned rows: IDs must be unique (no duplicates) and weights must be
    # finite (no NaN/Inf propagation into downstream MoE kernels).
    for row in range(1, num_tokens):
        row_ids = topk_ids[row]
        assert row_ids.unique().numel() == topk, (
            f"Row {row} has duplicate expert IDs {row_ids.tolist()} "
            f"(bad_value={bad_value}, scoring_func={scoring_func})"
        )
        assert torch.isfinite(topk_weights[row]).all(), (
            f"Row {row} has non-finite weights {topk_weights[row].tolist()} "
            f"(bad_value={bad_value}, scoring_func={scoring_func})"
        )


def _budget_context(starts: list[int], lengths: list[int]) -> ForwardContext:
    return ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        expert_budget_metadata=ExpertBudgetMetadata(
            starts=torch.tensor(starts, dtype=torch.int32, device="cuda"),
            lengths=torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        ),
    )


def _budget_reference(logits, weights, ids, ranges, budget, renormalize):
    weights, ids = weights.clone(), ids.clone()
    if budget == logits.shape[-1]:
        return weights, ids
    for start, length in ranges:
        if length == 0:
            continue
        probabilities = logits[start : start + length].float().softmax(-1)
        probabilities = probabilities.nan_to_num(0.0, 0.0, 0.0)
        shortlist = probabilities.sum(0).argsort(descending=True, stable=True)[:budget]
        scores = torch.full_like(probabilities, -float("inf"))
        scores[:, shortlist] = probabilities[:, shortlist]
        selected = scores.argsort(descending=True, stable=True)[:, : ids.shape[-1]]
        selected_weights = probabilities.gather(1, selected)
        if renormalize:
            denominator = selected_weights.sum(-1, keepdim=True)
            selected_weights /= torch.where(denominator > 0, denominator, 1.0)
        weights[start : start + length] = selected_weights
        ids[start : start + length] = selected
    return weights, ids


def _accept_reference(logits, alpha, native, ranges, normalize):
    weights, ids = (t.clone() for t in native)
    for start, length in ranges:
        if length <= 1:
            continue
        rows = logits[start : start + length].double()
        if rows.isnan().any() or not torch.isfinite(rows.amax(1)).all():
            continue
        natural = ids[start : start + length].long()
        probs = rows.softmax(-1)
        votes = torch.zeros_like(probs).scatter_(1, natural, probs.gather(1, natural))
        utility = (alpha[:length, None] * votes).sum(0)
        root = natural[0]
        utility[root] = 0
        positive = utility[utility > 0]
        eligible = torch.zeros_like(utility, dtype=torch.bool)
        eligible[root] = True
        if positive.numel():
            q = positive / positive.sum()
            n = min(max(2, int((-(q * q.log()).sum()).exp().ceil())), positive.numel())
            eligible[utility.argsort(descending=True, stable=True)[:n]] = True
        if normalize and not torch.isfinite(rows[:, eligible].amax(1)).all():
            continue
        for t in range(1, length):
            if eligible[natural[t]].all():
                continue
            candidates = eligible.nonzero().flatten()
            order = rows[t, candidates].argsort(descending=True, stable=True)
            choice = candidates[order[: ids.shape[-1]]]
            ids[start + t] = choice
            weights[start + t] = (
                rows[t, choice].softmax(0) if normalize else probs[t, choice]
            )
    return weights, ids


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize(
    "probs,expected_extra",
    [
        ([0.0, 0.0, 0.0], []),
        ([0.75, 0.75, 0.75], [2, 3, 4]),
        ([0.98, 0.01, 0.01], [2, 3]),
        ([1.0, 0.0, 0.0], [2]),
        ([1.0, 1e-30, 0.0], [2, 3]),
    ],
)
@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_expert_budget_accept_moe_cardinality(probs, expected_extra, normalize):
    logits = torch.tensor(
        [
            [4, 3, -8, -8, -8],
            [2, -3, 4, -8, -8],
            [2, -3, -8, 4, -8],
            [2, -3, -8, -8, 4],
        ],
        device="cuda",
        dtype=torch.float,
    )
    hidden = torch.empty((4, 32), device="cuda")
    alpha = torch.tensor([1.0, *probs], device="cuda", dtype=torch.float64)
    context = _budget_context([0], [4])
    assert context.expert_budget_metadata is not None
    context.expert_budget_metadata.commitment_weights = alpha
    native = FusedTopKRouter(2, 5, renormalize=normalize).select_experts(hidden, logits)
    with override_forward_context(context):
        actual = AcceptMoERouter(2, 5, renormalize=normalize).select_experts(
            hidden, logits
        )
    expected = _accept_reference(logits, alpha, native, [(0, 4)], normalize)
    assert sorted(actual[1].unique().tolist()) == [0, 1, *expected_extra]
    torch.testing.assert_close(actual[0], expected[0], rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)
    kept = (native[1] == expected[1]).all(1)
    assert torch.equal(actual[0][kept], native[0][kept])


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_expert_budget_accept_moe_underflow():
    # Only the root experts are eligible; both have zero full-softmax mass in
    # FP32 on the second row, but their conditional probabilities are distinct.
    logits = torch.tensor(
        [[4.0, 3.0, -9.0, -9.0], [-130.0, -125.0, 4.0, 3.0]], device="cuda"
    )
    hidden = torch.empty((2, 32), device="cuda")
    context = _budget_context([0], [2])
    assert context.expert_budget_metadata is not None
    context.expert_budget_metadata.commitment_weights = torch.tensor(
        [1.0, 0.0], device="cuda"
    )
    with override_forward_context(context):
        weights, ids = AcceptMoERouter(2, 4).select_experts(hidden, logits)
    assert ids[1].tolist() == [1, 0]
    torch.testing.assert_close(
        weights[1], torch.tensor([-125.0, -130.0], device="cuda").softmax(0)
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize(
    "experts,k,positions,dtype",
    [
        (13, 3, 5, torch.float32),
        (256, 8, 8, torch.bfloat16),
        (256, 8, 8, torch.float16),
        (256, 8, 8, torch.float32),
    ],
)
def test_expert_budget_accept_moe_graph_replay(normalize, experts, k, positions, dtype):
    torch.manual_seed(42)
    logits = torch.randn(16, experts, device="cuda", dtype=dtype)
    hidden = torch.empty((16, 32), device="cuda")
    alpha = torch.tensor(
        [0.65**i for i in range(positions)], device="cuda", dtype=torch.float64
    )
    router = AcceptMoERouter(k, experts, renormalize=normalize)
    context = _budget_context([0, 0, 0], [0, 0, 0])
    meta = context.expert_budget_metadata
    assert meta is not None
    meta.commitment_weights = alpha
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), override_forward_context(context):
        router.select_experts(hidden, logits)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), override_forward_context(context):
        actual = router.select_experts(hidden, logits)
    for ranges in [
        [(0, 0), (8, positions), (1, 2)],
        [(2, 5), (9, 3), (0, 0)],
        [(11, 4), (1, 2), (4, 5)],
        [(0, 0)] * 3,
    ]:
        logits.normal_()
        logits[3, 0] = float("nan")
        logits[8, 1] = -float("inf")
        logits[11, :] = -200
        logits[11, :3] = 4
        logits[12, :] = 5
        logits[12, :3] = torch.tensor([-120.0, -125.0, -130.0], device="cuda")
        fresh = _budget_context(*zip(*ranges)).expert_budget_metadata
        assert fresh is not None
        meta.starts.copy_(fresh.starts)
        meta.lengths.copy_(fresh.lengths)
        graph.replay()
        # The three-output helper always uses the stock routing operator.
        original = fused_topk(hidden, logits, k, normalize)[:2]
        expected = _accept_reference(logits, alpha, original, ranges, normalize)
        kept = (original[1] == expected[1]).all(1)
        assert torch.equal(
            actual[0][kept].view(torch.int32), original[0][kept].view(torch.int32)
        )
        torch.testing.assert_close(
            actual[0], expected[0], rtol=2e-6, atol=1e-7, equal_nan=True
        )
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("budget", [None, 22, 47, 128])
@pytest.mark.parametrize("saturate_bins", [False, True])
def test_nemotron_verification_graph_replay(budget, saturate_bins):
    """Score bias controls eligibility and IDs, never mixture weights."""
    torch.manual_seed(17)
    logits = torch.randn(20, 512, device="cuda")
    bias = torch.randn(512, device="cuda") * 0.12
    if saturate_bins:
        # The GB300 histograms use bias[0] as their origin. Force the other
        # 511 distinct scores into a single bin spanning the entire cutoff.
        # The exact reference below must still match on every replay.
        bias[0] = -1000
    hidden = torch.empty((20, 32), device="cuda")
    router = NemotronBudgetRouter(bias, budget, 8)
    native = FusedTopKBiasRouter(22, 512, e_score_correction_bias=bias)
    context = _budget_context([0, 0, 0], [0, 0, 0])
    meta = context.expert_budget_metadata
    assert meta is not None
    alpha = torch.tensor(
        [1, 0.83, 0.61, 0.4, 0.18, 0.08, 0.01, 0], dtype=torch.float64, device="cuda"
    )
    if budget is None:
        meta.commitment_weights = alpha

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), override_forward_context(context):
        router.select_experts(hidden, logits)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), override_forward_context(context):
        actual = router.select_experts(hidden, logits)
    for spans in [[(2, 8), (12, 5), (0, 0)], [(14, 3), (1, 7), (9, 2)], [(0, 0)] * 3]:
        logits.normal_()
        fresh = _budget_context(*zip(*spans)).expert_budget_metadata
        assert fresh is not None
        meta.starts.copy_(fresh.starts)
        meta.lengths.copy_(fresh.lengths)
        graph.replay()
        original = native.select_experts(hidden, logits)
        weights, ids = (x.clone() for x in original)
        for start, length in spans:
            if not length:
                continue
            rows = slice(start, start + length)
            gate = logits[rows].sigmoid()
            scores = gate + bias
            if budget is None:
                votes = torch.zeros_like(gate, dtype=torch.float64)
                votes.scatter_(1, ids[rows].long(), weights[rows].double())
                utility = (votes * alpha[:length, None]).sum(0)
                anchors = ids[start].long()
                utility[anchors] = 0
                q = utility[utility > 0]
                q = q / q.sum()
                count = min(q.numel(), max(2, int((-(q * q.log()).sum()).exp().ceil())))
                eligible = utility.argsort(descending=True, stable=True)[:count]
                eligible = torch.cat([anchors, eligible])
            else:
                eligible = scores.sum(0).argsort(descending=True, stable=True)[:budget]
            allowed = torch.zeros(512, dtype=torch.bool, device="cuda")
            allowed[eligible] = True
            changed = ~allowed[ids[rows].long()].all(1)
            scores[:, ~allowed] = -torch.inf
            chosen = scores.argsort(dim=1, descending=True, stable=True)[:, :22]
            selected = gate.gather(1, chosen)
            ids[rows][changed] = chosen[changed].int()
            weights[rows][changed] = (selected / selected.sum(1, keepdim=True))[changed]
            # Rerouted rows must also match native FP32 rounding bit for bit.
            masked = FusedTopKBiasRouter(
                22, 512, e_score_correction_bias=bias.masked_fill(~allowed, -torch.inf)
            )
            reference, _ = masked.select_experts(hidden[rows], logits[rows])
            assert torch.equal(actual[0][rows], reference)
        torch.testing.assert_close(actual[1], ids, rtol=0, atol=0)
        torch.testing.assert_close(actual[0], weights, rtol=2e-6, atol=1e-7)
        kept = (ids == original[1]).all(1)
        assert torch.equal(actual[0][kept], original[0][kept])
        if spans[0][1]:
            assert not kept.all()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("budget", [None, 22])
def test_nemotron_short_chain_ties_and_padding(budget):
    # Opposite token preferences give every expert the same aggregate score.
    # Zero commitment also forces AcceptMoE to keep just the root experts.
    logits = torch.zeros(3, 512, device="cuda")
    logits[0, :256] = 1
    logits[1, 256:] = 1
    bias = torch.full((512,), -1.0, device="cuda")
    hidden = torch.empty((3, 4), device="cuda")
    router = NemotronBudgetRouter(bias, budget, 2)
    context = _budget_context([0], [2])
    context.is_padding = torch.tensor([False, False, True], device="cuda")
    if budget is None:
        assert context.expert_budget_metadata is not None
        context.expert_budget_metadata.commitment_weights = torch.tensor(
            [1.0, 0.0], dtype=torch.float64, device="cuda"
        )
    with override_forward_context(context):
        weights, ids = router.select_experts(hidden, logits)
    expected = torch.arange(22, device="cuda", dtype=ids.dtype)
    assert torch.equal(ids[:2], expected.expand(2, -1))
    assert (ids[2] == -1).all()
    torch.testing.assert_close(weights[:2], torch.full_like(weights[:2], 1 / 22))


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_nemotron_accept_moe_close_demand():
    # The root anchors 0..21. Each draft swaps out 21 for one new expert in
    # another block. The entropy budget is two and the two smaller demands
    # are equal in FP32. Ranking in FP64 must favor 257 over the lower ID 128.
    logits = torch.full((4, 512), -20.0, device="cuda")
    logits[:, :21] = 1
    logits[range(4), [21, 511, 257, 128]] = 1
    bias = torch.zeros(512, device="cuda")
    hidden = torch.empty((4, 4), device="cuda")
    router = NemotronBudgetRouter(bias, None, 4)
    context = _budget_context([0], [4])
    assert context.expert_budget_metadata is not None
    context.expert_budget_metadata.commitment_weights = torch.tensor(
        [1.0, 1.0, 0.01, 0.01 - 1e-12], device="cuda", dtype=torch.float64
    )
    with override_forward_context(context):
        _, ids = router.select_experts(hidden, logits)
    expected = torch.arange(22, device="cuda", dtype=ids.dtype).repeat(4, 1)
    expected[1, -1] = 511
    expected[2, -1] = 257
    assert torch.equal(ids, expected)


def _reuse_reference(
    logits, confidence, weights, ids, ranges, cap, strength, normalize
):
    weights, ids = weights.clone(), ids.clone()
    k = ids.shape[-1]
    for start, length in ranges:
        if not length:
            continue
        rows = logits[start : start + length].double()
        aggregate = (confidence[start : start + length, None].double() * rows).sum(0)
        if not torch.isfinite(aggregate).all():
            continue
        preferred = aggregate.argsort(descending=True, stable=True)[:cap]
        ordered = rows.sort(descending=True).values
        biased = rows.clone()
        biased[:, preferred] += strength * (ordered[:, :1] - ordered[:, k : k + 1])
        chosen = biased.argsort(descending=True, stable=True)[:, :k]
        ids[start : start + length] = chosen
        weights[start : start + length] = (
            rows.gather(1, chosen).softmax(1)
            if normalize
            else rows.softmax(1).gather(1, chosen)
        )
    return weights, ids


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("normalize", [True, False])
def test_expert_budget_reuse_scores_and_weights(normalize):
    # Row 1 retains an outside expert. Rows 3-4 force both chosen original
    # probabilities to underflow. Rows 5-6 exercise deterministic ties.
    logits = torch.tensor(
        [
            [5, 4, 3, 2, 1],
            [0, -6, 6, 5, 2],
            [0, 0, 0, 0, 0],
            [0, -130, -125, -150, -160],
            [-200, 5, 6, -200, -200],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [float("nan"), 0, 1, 2, 3],
            [0, 1, 2, 3, 4],
        ],
        device="cuda",
        dtype=torch.float32,
    )
    confidence = torch.tensor([1, 0.01, 0, 1, 1, 1, 0.5, 1, 0.5], device="cuda")
    ranges = [(0, 2), (3, 2), (5, 2), (7, 2), (0, 0)]
    hidden = torch.empty((len(logits), 32), device="cuda")
    router = ExpertBudgetRouter(2, 5, 2, normalize, reuse_gate_strength=2)
    native = FusedTopKRouter(2, 5, renormalize=normalize).select_experts(hidden, logits)
    context = _budget_context(*zip(*ranges))
    assert context.expert_budget_metadata is not None
    context.expert_budget_metadata.token_confidence = confidence
    with override_forward_context(context):
        weights, ids = router.select_experts(hidden, logits)
    expected = _reuse_reference(logits, confidence, *native, ranges, 2, 2, normalize)
    torch.testing.assert_close(ids, expected[1])
    torch.testing.assert_close(weights, expected[0], rtol=2e-6, atol=1e-7)
    assert ids[1].tolist() == [0, 2]
    assert ids[3].tolist() == [2, 1]
    assert ids[5].tolist() == [0, 1]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("ranges", [[(0, 7)], [(3, 3), (8, 5), (15, 2), (0, 0)]])
@pytest.mark.parametrize(
    "num_experts,topk,budget", [(16, 4, 4), (16, 4, 7), (16, 4, 16), (256, 8, 32)]
)
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_expert_budget_per_sequence(
    ranges, num_experts, topk, budget, renormalize, dtype
):
    """Verification shares a per-sequence shortlist; other rows keep native routes."""
    torch.manual_seed(42)
    num_tokens = max(start + length for start, length in ranges) + 2
    hidden = torch.empty((num_tokens, 32), device="cuda", dtype=dtype)
    # Offset views exercise kernel pointer alignment and non-power-of-two lengths.
    logits = torch.randn((num_tokens + 1, num_experts), device="cuda", dtype=dtype)[1:]
    native = FusedTopKRouter(topk, num_experts, renormalize=renormalize)
    router = ExpertBudgetRouter(topk, num_experts, budget, renormalize)
    captured: list[torch.Tensor] = []
    router.set_capture_fn(captured.append)
    native_weights, native_ids = native.select_experts(hidden, logits)
    context = _budget_context(*zip(*ranges))
    with override_forward_context(context):
        weights, ids = router.select_experts(hidden, logits)
    ref_weights, ref_ids = _budget_reference(
        logits, native_weights, native_ids, ranges, budget, renormalize
    )
    torch.testing.assert_close(ids, ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(weights, ref_weights, atol=1e-7, rtol=2e-6)
    torch.testing.assert_close(captured[0], ids, atol=0, rtol=0)

    untouched = torch.ones(num_tokens, dtype=torch.bool, device="cuda")
    for start, length in ranges:
        untouched[start : start + length] = False
        if length == 0:
            continue
        assert ids[start : start + length].unique().numel() <= budget
        with override_forward_context(_budget_context([0], [length])):
            independent = router.select_experts(
                hidden[start : start + length], logits[start : start + length]
            )
        torch.testing.assert_close(
            weights[start : start + length], independent[0], atol=0, rtol=0
        )
        torch.testing.assert_close(
            ids[start : start + length], independent[1], atol=0, rtol=0
        )
    torch.testing.assert_close(
        weights[untouched], native_weights[untouched], atol=0, rtol=0
    )
    torch.testing.assert_close(ids[untouched], native_ids[untouched], atol=0, rtol=0)
    assert router.supports_monolithic_kernels == (budget == num_experts)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_expert_budget_disjoint_sequences_and_ties():
    """A batch can use more than B experts while each sequence still uses at most B."""
    logits = torch.zeros((8, 16), device="cuda")
    logits[:4, :8] = 2
    logits[4:, 8:] = 2
    hidden = torch.empty((8, 32), device="cuda")
    router = ExpertBudgetRouter(4, 16, 4)
    with override_forward_context(_budget_context([0, 4], [4, 4])):
        weights, ids = router.select_experts(hidden, logits)
    expected_ids = torch.tensor(
        [[0, 1, 2, 3]] * 4 + [[8, 9, 10, 11]] * 4, device="cuda"
    )
    torch.testing.assert_close(ids, expected_ids.to(ids.dtype), atol=0, rtol=0)
    torch.testing.assert_close(weights, torch.full_like(weights, 0.25), atol=0, rtol=0)
    permutation = torch.tensor([4, 5, 6, 7, 0, 1, 2, 3], device="cuda")
    with override_forward_context(_budget_context([4, 0], [4, 4])):
        reordered = router.select_experts(hidden, logits[permutation])
    torch.testing.assert_close(reordered[0], weights[permutation], atol=0, rtol=0)
    torch.testing.assert_close(reordered[1], ids[permutation], atol=0, rtol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("renormalize", [True, False])
def test_expert_budget_extreme_logits(renormalize):
    """Underflow and poisoned rows must not create duplicate experts or NaN weights."""
    logits = torch.tensor(
        [[-1000, 1000, 0, 0, 0, 0]] * 2 + [[float("nan")] * 6, [float("inf")] * 6],
        device="cuda",
    )
    hidden = torch.empty((4, 32), device="cuda")
    router = ExpertBudgetRouter(3, 6, 4, renormalize)
    native = FusedTopKRouter(3, 6, renormalize=renormalize)
    native_weights, native_ids = native.select_experts(hidden, logits)
    ranges = [(0, 2), (2, 2)]
    with override_forward_context(_budget_context(*zip(*ranges))):
        weights, ids = router.select_experts(hidden, logits)
    expected = _budget_reference(
        logits, native_weights, native_ids, ranges, 4, renormalize
    )
    torch.testing.assert_close(weights, expected[0], atol=0, rtol=0)
    torch.testing.assert_close(ids, expected[1], atol=0, rtol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("strength", [None, 0.75], ids=["hard", "reuse"])
def test_expert_budget_graph_replay_updates_eligibility(strength):
    """Capture without verification must still budget fresh ranges on replay."""
    torch.manual_seed(7)
    logits = torch.randn((13, 16), device="cuda")
    hidden = torch.empty((13, 32), device="cuda")
    router = ExpertBudgetRouter(4, 16, 5, reuse_gate_strength=strength)
    native = FusedTopKRouter(4, 16)
    context = _budget_context([0, 0, 0], [0, 0, 0])
    metadata = context.expert_budget_metadata
    assert metadata is not None
    if strength is not None:
        metadata.token_confidence = torch.zeros(len(logits), device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), override_forward_context(context):
        router.select_experts(hidden, logits)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), override_forward_context(context):
        weights, ids = router.select_experts(hidden, logits)

    for ranges in [[(2, 3), (7, 4), (0, 0)], [(9, 2), (0, 0), (1, 5)], [(0, 0)] * 3]:
        fresh = _budget_context(*zip(*ranges)).expert_budget_metadata
        assert fresh is not None
        metadata.starts.copy_(fresh.starts)
        metadata.lengths.copy_(fresh.lengths)
        logits.copy_(torch.randn_like(logits))
        if metadata.token_confidence is not None:
            metadata.token_confidence.uniform_()
        graph.replay()
        native_weights, native_ids = native.select_experts(hidden, logits)
        if metadata.token_confidence is None:
            expected = _budget_reference(
                logits, native_weights, native_ids, ranges, 5, True
            )
        else:
            expected = _reuse_reference(
                logits,
                metadata.token_confidence,
                native_weights,
                native_ids,
                ranges,
                5,
                strength,
                True,
            )
        torch.testing.assert_close(weights, expected[0], atol=1e-7, rtol=2e-6)
        torch.testing.assert_close(ids, expected[1], atol=0, rtol=0)


def _layer_budget_config(model_config, default_budget=None, overrides=None):
    parallel = ParallelConfig()
    spec = SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=7,
        expert_budget=default_budget,
        expert_budget_by_layer=overrides or {0: 8, 1: 32, 2: 256},
        target_model_config=model_config,
        target_parallel_config=parallel,
    )
    return VllmConfig(
        model_config=model_config,
        parallel_config=parallel,
        speculative_config=spec,
        cache_config=CacheConfig(enable_prefix_caching=False),
        kernel_config=KernelConfig(moe_backend="triton"),
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("ranges", [[(0, 7)], [(2, 3), (7, 5), (0, 0)]])
@pytest.mark.parametrize("default_budget", [None, 64])
@pytest.mark.parametrize("renormalize", [True, False])
def test_expert_budget_by_layer_factory_routes_independent_sequences(
    expert_budget_model_config, monkeypatch, ranges, default_budget, renormalize
):
    """Layer overrides and defaults retain independent per-sequence shortlists."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    config = _layer_budget_config(expert_budget_model_config, default_budget)
    torch.manual_seed(29)
    num_tokens = max(start + length for start, length in ranges) + 2
    logits = torch.randn((num_tokens, 256), device="cuda", dtype=torch.bfloat16)
    hidden = torch.empty((num_tokens, 32), device="cuda", dtype=torch.bfloat16)
    native = FusedTopKRouter(8, 256, renormalize=renormalize)
    native_weights, native_ids = native.select_experts(hidden, logits)
    with set_current_vllm_config(config):
        routers = [
            create_fused_moe_router(8, 256, renormalize, layer_index=index)
            for index in range(4)
        ]

    for router, budget in zip(routers, [8, 32, 256, default_budget or 256]):
        assert isinstance(router, ExpertBudgetRouter) == (budget < 256)
        assert router.supports_monolithic_kernels == (budget == 256)
        with override_forward_context(_budget_context(*zip(*ranges))):
            weights, ids = router.select_experts(hidden, logits)
        expected = _budget_reference(
            logits, native_weights, native_ids, ranges, budget, renormalize
        )
        torch.testing.assert_close(
            weights,
            expected[0],
            atol=0 if budget == 256 else 1e-7,
            rtol=0 if budget == 256 else 2e-6,
        )
        torch.testing.assert_close(ids, expected[1], atol=0, rtol=0)
        for start, length in ranges:
            if length == 0:
                continue
            assert ids[start : start + length].unique().numel() <= budget
            with override_forward_context(_budget_context([0], [length])):
                independent = router.select_experts(
                    hidden[start : start + length], logits[start : start + length]
                )
            torch.testing.assert_close(
                weights[start : start + length], independent[0], atol=0, rtol=0
            )
            torch.testing.assert_close(
                ids[start : start + length], independent[1], atol=0, rtol=0
            )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_expert_budget_by_layer_graph_replay(expert_budget_model_config, monkeypatch):
    """Every layer reads refreshed shared boundaries, including native layers."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    config = _layer_budget_config(expert_budget_model_config)
    with set_current_vllm_config(config):
        routers = [
            create_fused_moe_router(8, 256, layer_index=index) for index in range(4)
        ]
    torch.manual_seed(31)
    logits = torch.randn((13, 256), device="cuda")
    hidden = torch.empty((13, 32), device="cuda")
    native = FusedTopKRouter(8, 256)
    context = _budget_context([0, 0, 0], [0, 0, 0])
    metadata = context.expert_budget_metadata
    assert metadata is not None
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), override_forward_context(context):
        for router in routers:
            router.select_experts(hidden, logits)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), override_forward_context(context):
        outputs = [router.select_experts(hidden, logits) for router in routers]

    for ranges in [[(2, 3), (7, 4), (0, 0)], [(9, 2), (0, 0), (1, 5)], [(0, 0)] * 3]:
        fresh = _budget_context(*zip(*ranges)).expert_budget_metadata
        assert fresh is not None
        metadata.starts.copy_(fresh.starts)
        metadata.lengths.copy_(fresh.lengths)
        logits.copy_(torch.randn_like(logits))
        graph.replay()
        native_weights, native_ids = native.select_experts(hidden, logits)
        for (weights, ids), budget in zip(outputs, [8, 32, 256, 256]):
            expected = _budget_reference(
                logits, native_weights, native_ids, ranges, budget, True
            )
            torch.testing.assert_close(weights, expected[0], atol=1e-7, rtol=2e-6)
            torch.testing.assert_close(ids, expected[1], atol=0, rtol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_expert_budget_by_layer_factory_rejects_incompatible_layers(
    expert_budget_model_config, monkeypatch
):
    """Missing identity, layer-specific bounds, and unsupported routing fail early."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    config = _layer_budget_config(expert_budget_model_config)
    with set_current_vllm_config(config):
        with pytest.raises(ValueError, match="layer"):
            create_fused_moe_router(8, 256)
        with pytest.raises(ValueError, match="top_k"):
            create_fused_moe_router(16, 256, layer_index=0)
        with pytest.raises(ValueError, match="number of experts"):
            create_fused_moe_router(8, 16, layer_index=1)
        with pytest.raises(ValueError, match="ordinary CUDA softmax"):
            create_fused_moe_router(8, 256, scoring_func="sigmoid", layer_index=3)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("prefix", ["experts", "model.layers.1.mlp.0.experts"])
def test_expert_budget_by_layer_rejects_unresolved_prefix(
    expert_budget_model_config, monkeypatch, prefix
):
    """Neither absent nor ambiguous decoder identity may silently ignore a budget."""
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    config = _layer_budget_config(expert_budget_model_config)
    with set_current_vllm_config(config), pytest.raises(ValueError, match="layer"):
        FusedMoEFactory(
            num_experts=256,
            top_k=8,
            hidden_size=64,
            intermediate_size=32,
            params_dtype=torch.bfloat16,
            tp_size=1,
            dp_size=1,
            pcp_size=1,
            prefix=prefix,
        )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_expert_budget_by_layer_requires_constructed_routed_layer(
    expert_budget_model_config, monkeypatch, dist_init
):
    """A full-budget MoE counts as routed, while a dense layer cannot consume a key."""
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    from vllm.v1.worker.gpu.expert_budget import validate_expert_budget_layers

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    config = _layer_budget_config(
        expert_budget_model_config, overrides={0: 8, 1: 32, 2: 256, 3: 64}
    )
    with set_current_vllm_config(config), torch.device("cuda"):
        layers = torch.nn.ModuleList(
            [
                FusedMoEFactory(
                    num_experts=256,
                    top_k=8,
                    hidden_size=64,
                    intermediate_size=32,
                    params_dtype=torch.bfloat16,
                    tp_size=1,
                    dp_size=1,
                    pcp_size=1,
                    prefix=f"model.layers.{index}.mlp.experts",
                )
                for index in range(4)
            ]
        )
    assert isinstance(layers[0].router, ExpertBudgetRouter)
    assert type(layers[2].router) is FusedTopKRouter
    validate_expert_budget_layers(config, layers)
    layers[3] = torch.nn.Linear(64, 64)
    with pytest.raises(ValueError, match="3"):
        validate_expert_budget_layers(config, layers)
