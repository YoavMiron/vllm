# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check and time Gemma 4 DFlash expert selection under CUDA graph replay."""

import statistics

import torch

from vllm.model_executor.layers.fused_moe.router.gb300_router import try_gemma4
from vllm.model_executor.layers.fused_moe.router.gemma4_budget_router import (
    _mask_gemma4_logits,
)
from vllm.model_executor.models.gemma4 import gemma4_fused_routing_kernel_triton


def measure(route):
    layers = 30
    for _ in range(5):
        route()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(layers):
            route()
    for _ in range(10):
        graph.replay()
    times = []
    for _ in range(41):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        times.append((start, end))
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) for a, b in times) * 1000 / layers


def benchmark(positions, batch):
    logits = torch.randn(batch * positions, 128, device="cuda")
    scale = (0.98 + 0.04 * torch.rand(128, device="cuda")).bfloat16()
    starts = torch.arange(batch, device="cuda", dtype=torch.int32) * positions
    lengths = torch.full_like(starts, positions)
    alpha = torch.tensor(
        [0.88**j for j in range(positions)], device="cuda", dtype=torch.float64
    )

    def native(x=logits):
        return gemma4_fused_routing_kernel_triton(x, 8, scale)

    def reference():
        x = logits.clone()
        _mask_gemma4_logits[(batch,)](
            x,
            starts,
            lengths,
            weights,
            scale if scaled else None,
            len(x),
            budget,
            positions,
            positions,
        )
        return native(x)

    def fused():
        result = try_gemma4(
            logits, scale, starts, lengths, weights, budget, positions, None, scaled
        )
        if result is None:
            raise RuntimeError("Enable the Gemma 4 GB300 library and both fused flags.")
        return result

    print(f"{positions - 1},{batch},native,{measure(native):.3f},")
    for name, budget, scaled in [
        ("moespec-20", 20, False),
        ("acceptmoe", None, False),
        ("acceptmoe-scaled", None, True),
    ]:
        weights = alpha if budget is None else None
        torch.testing.assert_close(reference(), fused(), rtol=0, atol=0)
        ref_us, fused_us = measure(reference), measure(fused)
        print(f"{positions - 1},{batch},{name},{ref_us:.3f},{fused_us:.3f}")


if __name__ == "__main__":
    torch.manual_seed(5)
    print("drafts,batch,policy,triton_us,cuda_us")
    with torch.cuda.stream(torch.cuda.Stream()):
        for positions in (8, 16):
            for batch in (1, 4, 32):
                benchmark(positions, batch)
