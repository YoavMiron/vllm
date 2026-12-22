# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the V2 model runner's InputBatch (vllm.v1.worker.gpu.input_batch)."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.config import VllmConfig
from vllm.forward_context import ExpertBudgetMetadata, set_forward_context
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.platforms import current_platform
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens
from vllm.v1.worker.gpu import cp_utils
from vllm.v1.worker.gpu.expert_budget import prepare_expert_budget_metadata
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

DEVICE = current_platform.device_type


@pytest.mark.parametrize(
    "num_reqs,num_tokens",
    [
        (256, 496),  # remainder 240: previously gave the last request 241 tokens
        (128, 512),  # no remainder
        (3, 8),
        (1, 7),
    ],
)
def test_make_dummy_distributes_remainder(num_reqs: int, num_tokens: int):
    """No dummy request may exceed ceil(num_tokens / num_reqs) tokens.

    Dumping the remainder on a single request can produce a dummy request with
    seq_len > max_model_len, which the block tables cannot back; attention
    kernels running on the dummy batch during cudagraph capture then read
    block-table entries out of bounds (https://github.com/vllm-project/vllm/pull/49364
    CI failure).
    """
    buffers = InputBuffers(
        max_num_reqs=num_reqs, max_num_tokens=num_tokens, device=torch.device(DEVICE)
    )
    batch = InputBatch.make_dummy(num_reqs, num_tokens, buffers)

    max_per_req = -(-num_tokens // num_reqs)
    assert batch.num_scheduled_tokens.sum() == num_tokens
    assert batch.num_scheduled_tokens.max() == max_per_req
    assert batch.num_scheduled_tokens.min() >= num_tokens // num_reqs
    # Requests with an extra token are placed at the end of the batch.
    assert (batch.num_scheduled_tokens[:-1] <= batch.num_scheduled_tokens[1:]).all()

    # seq_len == query_len for the dummy prefill-shaped batch, on GPU and CPU.
    query_lens = batch.query_start_loc_np[1:] - batch.query_start_loc_np[:-1]
    assert (query_lens == batch.num_scheduled_tokens).all()
    assert torch.equal(
        batch.seq_lens, torch.from_numpy(batch.num_scheduled_tokens).to(DEVICE)
    )
    assert batch.query_start_loc_np[-1] == num_tokens
    assert torch.equal(
        batch.query_start_loc.cpu(), torch.from_numpy(batch.query_start_loc_np)
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA top-k.")
@pytest.mark.parametrize("is_padding", [True, False])
def test_make_dummy_padding_controls_moe_routing(monkeypatch, is_padding: bool):
    """Dummy tokens marked as padding are dropped by the MoE router (top-k id
    -1), which is wanted for idle DP ranks. Profile runs must not mark them, or
    no token reaches the experts and MoE memory is never profiled."""
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    num_tokens = 16
    buffers = InputBuffers(
        max_num_reqs=4, max_num_tokens=num_tokens, device=torch.device(DEVICE)
    )
    batch = InputBatch.make_dummy(4, num_tokens, buffers, is_padding=is_padding)
    hidden_states = torch.randn(num_tokens, 4, device=DEVICE)
    router_logits = torch.randn(num_tokens, 8, device=DEVICE)

    with set_forward_context(None, VllmConfig(), is_padding=batch.is_padding):
        _, topk_ids, _ = fused_topk(hidden_states, router_logits, 2, False)

    assert bool((topk_ids == -1).all()) is is_padding
    assert bool((topk_ids >= 0).all()) is not is_padding


def test_prepare_dcp_local_seq_lens_uses_shared_buffer(monkeypatch):
    """The batch must view the caller-owned buffer, sliced to padded length.

    Runtime (and capture) paths all funnel through this helper; attention
    metadata indexes padded rows, so the view must reach
    num_reqs_after_padding, and it must alias the persistent buffer so CUDA
    graph replay sees the recomputed values.
    """
    buffers = InputBuffers(max_num_reqs=4, max_num_tokens=4, device=torch.device("cpu"))
    batch = InputBatch.make_dummy(2, 4, buffers)
    batch.num_reqs_after_padding = 4

    def fake_kernel(
        output,
        seq_lens,
        dcp_size,
        dcp_rank,
        cp_interleave,
        num_reqs,
        max_num_reqs,
        block_size,
    ):
        assert output is buffers.dcp_local_seq_lens
        assert seq_lens is batch.seq_lens
        assert (num_reqs, dcp_size, dcp_rank, cp_interleave) == (2, 4, 1, 16)
        assert (max_num_reqs, block_size) == (4, 128)
        output[:] = torch.tensor([1, 2, 0, 0], dtype=output.dtype)

    class FakeKernel:
        def __getitem__(self, grid):
            assert grid == (1,)
            return fake_kernel

    monkeypatch.setattr(cp_utils, "_dcp_local_seq_lens_kernel", FakeKernel())
    batch.dcp_local_seq_lens = cp_utils.prepare_dcp_local_seq_lens(
        buffers.dcp_local_seq_lens,
        batch.seq_lens,
        batch.num_reqs,
        4,
        1,
        16,
        num_reqs_padded=batch.num_reqs_after_padding,
    )

    assert batch.dcp_local_seq_lens is not None
    assert batch.dcp_local_seq_lens.data_ptr() == buffers.dcp_local_seq_lens.data_ptr()
    assert batch.dcp_local_seq_lens.tolist() == [1, 2, 0, 0]


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="triton kernel needs CUDA or XPU",
)
@pytest.mark.parametrize("dcp_size", [2, 4])
@pytest.mark.parametrize("cp_interleave", [1, 16])
def test_prepare_dcp_local_seq_lens_matches_reference(
    dcp_size: int, cp_interleave: int
):
    """Every rank's local lengths must equal the reference torch formula."""
    device = torch.device(DEVICE)
    seq_lens_np = np.array([7, 16, 33, 64, 512, 1023], dtype=np.int32)
    buffers = InputBuffers(max_num_reqs=8, max_num_tokens=32, device=device)
    batch = InputBatch.make_dummy(6, 12, buffers)
    buffers.seq_lens[: len(seq_lens_np)] = torch.from_numpy(seq_lens_np).to(device)

    for dcp_rank in range(dcp_size):
        buffers.dcp_local_seq_lens.fill_(-1)
        batch.dcp_local_seq_lens = cp_utils.prepare_dcp_local_seq_lens(
            buffers.dcp_local_seq_lens,
            batch.seq_lens,
            batch.num_reqs,
            dcp_size,
            dcp_rank,
            cp_interleave,
            num_reqs_padded=batch.num_reqs_after_padding,
        )
        expected = get_dcp_local_seq_lens(
            torch.from_numpy(seq_lens_np), dcp_size, dcp_rank, cp_interleave
        )
        assert batch.dcp_local_seq_lens is not None
        assert torch.equal(batch.dcp_local_seq_lens.cpu(), expected.to(torch.int32))


def _expert_budget_batch(query_lens, logits_counts, start_positions, idx_mapping=None):
    num_reqs, num_tokens = len(query_lens), sum(query_lens)
    buffers = InputBuffers(num_reqs, num_tokens, torch.device(DEVICE))
    batch = InputBatch.make_dummy(num_reqs, num_tokens, buffers, is_padding=False)
    query_start_loc = torch.tensor(
        [0, *np.cumsum(query_lens)], dtype=torch.int32, device=DEVICE
    )
    buffers.query_start_loc.copy_(query_start_loc)
    for i, (length, start_pos) in enumerate(zip(query_lens, start_positions)):
        start = sum(query_lens[:i])
        buffers.positions[start : start + length] = torch.arange(
            start_pos, start_pos + length, device=DEVICE
        )
    return replace(
        batch,
        cu_num_logits=torch.tensor(
            [0, *np.cumsum(logits_counts)], dtype=torch.int32, device=DEVICE
        ),
        idx_mapping=torch.tensor(
            idx_mapping if idx_mapping is not None else list(range(num_reqs)),
            dtype=torch.int64,
            device=DEVICE,
        ),
    )


def _expert_budget_metadata(num_reqs):
    return ExpertBudgetMetadata(
        starts=torch.full((num_reqs,), -1, dtype=torch.int32, device=DEVICE),
        lengths=torch.full((num_reqs,), -1, dtype=torch.int32, device=DEVICE),
    )


def test_expert_budget_spans_exclude_prefill_and_placeholder_drafts():
    """Prefill, resumed prefill, and ordinary decode retain normal routing."""
    batch = _expert_budget_batch(
        query_lens=[5, 4, 4, 1, 4, 3],
        logits_counts=[1, 4, 4, 1, 4, 3],
        start_positions=[0, 20, 99, 30, 48, 40],
        idx_mapping=[3, 1, 0, 4, 2, 5],
    )
    batch.input_ids[-1] = -1
    prefill_len = torch.tensor([100, 20, 50, 5, 30, 40], device=DEVICE)
    metadata = _expert_budget_metadata(8)
    prepare_expert_budget_metadata(metadata, batch, prefill_len, 3)

    assert metadata.starts.tolist() == [0, 5, 0, 0, 0, 18, 0, 0]
    assert metadata.lengths.tolist() == [0, 4, 0, 0, 0, 2, 0, 0]


@pytest.mark.parametrize("invalid_slot", [0, 1, 2, 3, None])
def test_expert_budget_requires_root_and_contiguous_valid_drafts(invalid_slot):
    """A valid token after an invalid slot must not rejoin the expert budget."""
    batch = _expert_budget_batch([4], [4], [8])
    if invalid_slot is not None:
        batch.input_ids[invalid_slot] = -1
    metadata = _expert_budget_metadata(2)
    prepare_expert_budget_metadata(metadata, batch, torch.tensor([8], device=DEVICE), 3)
    prefix = 4 if invalid_slot is None else invalid_slot
    assert metadata.starts.tolist() == [0, 0]
    assert metadata.lengths.tolist() == [prefix if prefix > 1 else 0, 0]


def test_expert_budget_uses_gpu_admitted_counts_and_clears_previous_batch():
    """GPU counts determine roots after draft reallocation and batch reordering."""
    metadata = _expert_budget_metadata(4)
    prefill_len = torch.tensor([10, 20], device=DEVICE)
    batch = _expert_budget_batch([6, 4], [3, 2], [7, 20])
    # With VLLM_MOE_SKIP_PADDING=0 this mask can retain capture's all-True state.
    batch.is_padding.fill_(True)
    prepare_expert_budget_metadata(metadata, batch, prefill_len, 3)
    assert metadata.starts.tolist() == [3, 8, 0, 0]
    assert metadata.lengths.tolist() == [3, 2, 0, 0]

    # The same request moves to batch slot zero; stale CPU counts are ignored.
    batch = _expert_budget_batch([3], [3], [24], idx_mapping=[1])
    batch.cu_num_logits_np = np.array([0, 4], dtype=np.int32)
    prepare_expert_budget_metadata(metadata, batch, prefill_len, 3)
    assert metadata.starts.tolist() == [0, 0, 0, 0]
    assert metadata.lengths.tolist() == [3, 0, 0, 0]

    prepare_expert_budget_metadata(metadata, batch, prefill_len, 3, dummy_run=True)
    assert metadata.starts.tolist() == [0, 0, 0, 0]
    assert metadata.lengths.tolist() == [0, 0, 0, 0]


@pytest.mark.parametrize("probabilistic", [False, True])
def test_expert_budget_reuse_records_actual_proposal_probability(probabilistic):
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import (
        MTPSpeculator,
    )

    # Exercise the production sampler and vocabulary reduction with known logits.
    drafter = object.__new__(MTPSpeculator)
    drafter.model = SimpleNamespace(compute_logits=torch.nn.Identity())
    drafter.acceptance_estimator = None
    drafter.draft_watermarker = None
    drafter.use_fp64_gumbel = False
    drafter.use_local_argmax_reduction = False
    rows = 32
    logits = torch.arange(4, device=DEVICE, dtype=torch.float32).repeat(rows, 1)
    drafter.reuse_proposal_probs = torch.full((rows, 2), -1.0, device=DEVICE)
    cache = (
        DraftLogitsCache(rows, 2, 4, dtype=torch.float32, fill=0.0, device=DEVICE)
        if probabilistic
        else None
    )
    indices = torch.arange(rows, device=DEVICE)
    sampled = drafter.sample_draft(
        logits,
        indices,
        indices.flip(0),
        logits.new_full((rows,), 10.0),
        indices,
        torch.tensor(1, device=DEVICE),
        cache,
    )
    if probabilistic:
        assert (sampled != 3).any()
    else:
        assert (sampled == 3).all()
    expected = logits.double().softmax(1).gather(1, sampled[:, None]).float()
    torch.testing.assert_close(drafter.reuse_proposal_probs[:, 1:], expected)
    assert (drafter.reuse_proposal_probs[:, 0] == -1).all()


def test_expert_budget_reuse_confidence_follows_request_slots():
    batch = _expert_budget_batch(
        [3, 4, 2], [3, 3, 1], [8, 10, 0], idx_mapping=[2, 0, 1]
    )
    batch.input_ids[6] = -1
    metadata = _expert_budget_metadata(4)
    metadata.draft_confidence_by_slot = torch.tensor(
        [[0.25, 0.125], [0.5, 0.5], [0.75, 0.625]], device=DEVICE
    )
    metadata.token_confidence = torch.full((9,), -1.0, device=DEVICE)
    prepare_expert_budget_metadata(metadata, batch, torch.zeros(3, device=DEVICE), 2)
    assert metadata.starts.tolist() == [0, 4, 0, 0]
    assert metadata.lengths.tolist() == [3, 2, 0, 0]
    assert metadata.token_confidence.tolist() == [
        1,
        0.75,
        0.625,
        -1,
        1,
        0.25,
        -1,
        -1,
        -1,
    ]


def test_expert_budget_metadata_cudagraph_replay_changes_eligibility():
    """A graph warmed with no eligible spans must read new GPU boundaries."""
    metadata = _expert_budget_metadata(3)
    batch = _expert_budget_batch([4, 4], [4, 4], [0, 0])
    prefill_len = torch.tensor([10, 20], device=DEVICE)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        prepare_expert_budget_metadata(metadata, batch, prefill_len, 3)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        prepare_expert_budget_metadata(metadata, batch, prefill_len, 3)

    batch.positions[:4].add_(10)
    batch.positions[4:].add_(20)
    graph.replay()
    assert metadata.starts.tolist() == [0, 4, 0]
    assert metadata.lengths.tolist() == [4, 4, 0]

    batch.query_start_loc.copy_(torch.tensor([0, 3, 8], device=DEVICE))
    batch.cu_num_logits.copy_(torch.tensor([0, 3, 7], device=DEVICE))
    batch.input_ids[5] = -1
    graph.replay()
    assert metadata.starts.tolist() == [0, 0, 0]
    assert metadata.lengths.tolist() == [3, 0, 0]
