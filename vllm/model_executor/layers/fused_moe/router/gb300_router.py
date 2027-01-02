# SPDX-License-Identifier: Apache-2.0
"""GB300 routing dispatch for Qwen, Nemotron and Gemma 4."""

import ctypes as c
import logging
import os
from functools import cache
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


@cache
def _launcher(device, accept):
    flag = "ACCEPT_MOE_FUSED" if accept else "GB300_NATIVE_TOPK"
    if os.environ.get(flag, "1") == "0":
        return None
    so = Path(__file__).with_name("libgb300_router.so")
    if not so.is_file() or torch.cuda.get_device_capability(device) != (10, 3):
        return None
    lib = c.CDLL(str(so))
    fn = lib.accept_route if accept else lib.native_route
    fn.argtypes = [c.c_void_p] * (7 if accept else 4) + [c.c_int, c.c_int, c.c_void_p]
    fn.restype = c.c_int
    logger.info("GB300 router enabled: %s on %s", fn.__name__, device)
    return fn


def _route(x, padding, meta=None):
    if (
        not x.is_cuda
        or torch.version.hip is not None
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape[1] != 256
        or not 1 <= x.shape[0] <= 0x7FFFFFFF // 256
        or not x.is_contiguous()
        or x.data_ptr() % 16
        or (
            padding is not None
            and (
                padding.device != x.device
                or padding.dtype != torch.bool
                or padding.shape != (x.shape[0],)
                or not padding.is_contiguous()
            )
        )
    ):
        return None
    args = [x.data_ptr()]
    # W=4 was within 0.1% of the per-batch best on the GB300 trace sweep.
    width = 4
    if meta is not None:
        starts, lengths, alpha = meta
        if (
            starts.dtype != torch.int32
            or lengths.dtype != torch.int32
            or starts.ndim != 1
            or lengths.shape != starts.shape
            or starts.numel() > 0x7FFFFFFF // 8
            or alpha.dtype != torch.float64
            or alpha.shape != (8,)
            or any(t.device != x.device or not t.is_contiguous() for t in meta)
        ):
            return None
        args.extend(t.data_ptr() for t in meta)
        width = starts.numel()
    launch = _launcher(x.device, meta is not None)
    if launch is None:
        return None
    with torch.cuda.device(x.device):
        shape = (x.shape[0], 8)
        w = torch.empty(shape, device=x.device, dtype=torch.float32)
        ids = torch.empty(shape, device=x.device, dtype=torch.int32)
        err = launch(
            *args,
            w.data_ptr(),
            ids.data_ptr(),
            None if padding is None else padding.data_ptr(),
            len(x),
            width,
            torch.cuda.current_stream().cuda_stream,
        )
        if err:
            raise RuntimeError(f"{launch.__name__} CUDA launch failed with code {err}")
    return w, ids


def try_native(logits, padding=None):
    return _route(logits, padding)


def try_fused(logits, starts, lengths, alpha, padding=None):
    return _route(logits, padding, (starts, lengths, alpha))


def route(logits, *, starts=None, lengths=None, alpha=None, padding=None):
    """Return (weights, ids). Omit all metadata for regular top-8 routing.

    Supply all three tensors for AcceptMoE. Spans must be disjoint and in
    bounds. No device values are copied to the host to validate this contract.
    """
    if torch.compiler.is_compiling():
        raise RuntimeError("Call route outside torch.compile or use the vLLM overlay")
    meta = (starts, lengths, alpha)
    if all(t is None for t in meta):
        meta = None
    elif any(t is None for t in meta):
        raise ValueError("Provide starts, lengths and alpha together")
    result = _route(logits, padding, meta)
    if result is None:
        raise ValueError(
            "GB300 routing unavailable. Check the library, flags, SM 10.3, "
            "tensor layout, and verification metadata."
        )
    return result


@cache
def _budget_launcher(device, symbol):
    so = Path(__file__).with_name("libgb300_router.so")
    if not so.is_file() or torch.cuda.get_device_capability(device) != (10, 3):
        return None
    # Older installations may only provide a subset of the entry points.
    launch = getattr(c.CDLL(str(so)), symbol, None)
    if launch is not None:
        num_ints = 5 if symbol.startswith("gemma4_") else 4
        launch.argtypes = [c.c_void_p] * 8 + [c.c_int] * num_ints + [c.c_void_p]
        launch.restype = c.c_int
        logger.info("GB300 router enabled: %s on %s", symbol, device)
    return launch


def try_nemotron(logits, bias, starts, lengths, alpha, budget, positions, padding):
    if bias.dtype != torch.float32:
        return None
    return _try_budget(
        logits,
        bias,
        starts,
        lengths,
        alpha,
        budget,
        positions,
        padding,
        "nemotron_route",
        512,
        22,
        8,
    )


def try_gemma4(
    logits,
    scale,
    starts,
    lengths,
    alpha,
    budget,
    positions,
    padding,
    use_expert_scale=False,
):
    if scale.dtype not in (torch.bfloat16, torch.float32):
        return None
    symbol = (
        "gemma4_route_bf16" if scale.dtype == torch.bfloat16 else "gemma4_route_fp32"
    )
    return _try_budget(
        logits,
        scale,
        starts,
        lengths,
        alpha,
        budget,
        positions,
        padding,
        symbol,
        128,
        8,
        16,
        use_expert_scale,
    )


def _try_budget(
    logits,
    parameter,
    starts,
    lengths,
    alpha,
    budget,
    positions,
    padding,
    symbol,
    experts,
    top_k,
    max_positions,
    use_expert_scale=None,
):
    """Use a single CUDA launch for both native and verification rows."""
    if (
        os.environ.get(
            "ACCEPT_MOE_FUSED" if alpha is not None else "MOE_SPEC_FUSED", "1"
        )
        == "0"
        or not logits.is_cuda
        or torch.version.hip is not None
        or logits.dtype != torch.float32
        or logits.ndim != 2
        or logits.shape[1] != experts
        or not 1 <= logits.shape[0] <= 0x7FFFFFFF // experts
        or parameter.shape != (experts,)
        or starts.dtype != torch.int32
        or lengths.dtype != torch.int32
        or starts.ndim != 1
        or lengths.shape != starts.shape
        or starts.numel() > 0x7FFFFFFF // max_positions
        or not 2 <= positions <= max_positions
        or (
            alpha is not None
            and (alpha.dtype != torch.float64 or alpha.shape != (positions,))
        )
        or (
            padding is not None
            and (padding.dtype != torch.bool or padding.shape != (len(logits),))
        )
        or any(
            t.device != logits.device or not t.is_contiguous()
            for t in (logits, parameter, starts, lengths, alpha, padding)
            if t is not None
        )
    ):
        return None
    launch = _budget_launcher(logits.device, symbol)
    if launch is None:
        return None
    with torch.cuda.device(logits.device):
        shape = (len(logits), top_k)
        weights = torch.empty(shape, device=logits.device, dtype=torch.float32)
        ids = torch.empty(shape, device=logits.device, dtype=torch.int32)
        err = launch(
            logits.data_ptr(),
            parameter.data_ptr(),
            starts.data_ptr(),
            lengths.data_ptr(),
            alpha.data_ptr() if alpha is not None else None,
            padding.data_ptr() if padding is not None else None,
            weights.data_ptr(),
            ids.data_ptr(),
            len(logits),
            starts.numel(),
            budget or 0,
            positions,
            *((int(use_expert_scale),) if use_expert_scale is not None else ()),
            torch.cuda.current_stream().cuda_stream,
        )
        if err:
            raise RuntimeError(f"{symbol} CUDA launch failed with code {err}")
    return weights, ids
