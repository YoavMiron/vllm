# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time Nemotron's stock, AcceptMoE and MoE-Spec selectors under graph replay.

Uses synthetic FP32 router logits and seven drafts per sequence. This measures
selection alone, excluding the gate GEMM, expert execution and draft model.
"""

import statistics

import torch

from vllm.forward_context import (
    ExpertBudgetMetadata,
    ForwardContext,
    override_forward_context,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    FusedTopKBiasRouter,
)
from vllm.model_executor.layers.fused_moe.router.nemotron_budget_router import (
    NemotronBudgetRouter,
)


def measure(router, hidden, logits, context):
    # Amortize the event overhead over 40 calls, like the 40 target MoE layers.
    layers = 40
    graph = torch.cuda.CUDAGraph()
    with override_forward_context(context):
        for _ in range(3):
            router.select_experts(hidden, logits)
        with torch.cuda.graph(graph):
            for _ in range(layers):
                router.select_experts(hidden, logits)
    for _ in range(8):
        graph.replay()
    timings = []
    for _ in range(50):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        timings.append((start, end))
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) for a, b in timings) * 1000 / layers


@torch.inference_mode()
def main():
    print("batch,policy,median_us")
    for batch in [1, 3, 16, 64, 128]:
        torch.manual_seed(3)
        logits = torch.randn(batch * 8, 512, device="cuda")
        hidden = torch.empty(batch * 8, 32, device="cuda")
        bias = torch.randn(512, device="cuda") * 0.12
        metadata = ExpertBudgetMetadata(
            starts=torch.arange(batch, device="cuda", dtype=torch.int32) * 8,
            lengths=torch.full((batch,), 8, device="cuda", dtype=torch.int32),
        )
        context = ForwardContext(
            no_compile_layers={},
            attn_metadata={},
            slot_mapping={},
            expert_budget_metadata=metadata,
        )
        routers = {
            "native": FusedTopKBiasRouter(22, 512, e_score_correction_bias=bias),
            "acceptmoe": NemotronBudgetRouter(bias, None, 8),
            "moespec-48": NemotronBudgetRouter(bias, 48, 8),
        }
        # Illustrative position weights after exponentiation, including root.
        alpha = torch.tensor(
            [1, 0.8, 0.65, 0.5, 0.4, 0.3, 0.2, 0.1], device="cuda", dtype=torch.float64
        )
        for name, router in routers.items():
            metadata.commitment_weights = alpha if name == "acceptmoe" else None
            us = measure(router, hidden, logits, context)
            print(f"{batch},{name},{us:.3f}")


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
