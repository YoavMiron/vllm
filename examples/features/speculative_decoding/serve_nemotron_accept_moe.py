# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serve Nemotron Super NVFP4 with LiLiCorr on a single GPU."""

import argparse
import json
import math
import os
import shlex
import sys
from pathlib import Path

TARGET = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4"
DRAFT = TARGET + "-LiLiCorr"
# Marginal probabilities for the seven draft positions. The root is implicit.
PROBS = [0.8159, 0.6362, 0.4915, 0.3806, 0.2978, 0.2362, 0.1899]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--draft", default=DRAFT)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--native", action="store_true", help="Keep LiLiCorr only")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.beta) or args.beta < 0:
        parser.error("--beta must be finite and nonnegative")
    spec = {
        "method": "dflash",
        "model": args.draft,
        "num_speculative_tokens": len(PROBS),
        "draft_sample_method": "probabilistic",
    }
    if not args.native:
        spec.update(accept_moe_commitment_probs=PROBS, accept_moe_beta=args.beta)
    env = dict(os.environ, VLLM_USE_V2_MODEL_RUNNER="1")
    env.setdefault("ACCEPT_MOE_FUSED", "1")
    # Use the CLI installed alongside the current interpreter.
    cli = Path(sys.executable).with_name("vllm")
    command = [
        str(cli),
        "serve",
        args.target,
        "--served-model-name",
        "nemotron",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--language-model-only",
        "--trust-remote-code",
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        "1",
        "--mamba-ssm-cache-dtype",
        "float32",
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--no-enable-prefix-caching",
        "--per-request-spec-decode-metrics",
        "detailed",
        "--speculative-config",
        json.dumps(spec),
    ]
    print(
        "VLLM_USE_V2_MODEL_RUNNER=1",
        "ACCEPT_MOE_FUSED=" + shlex.quote(env["ACCEPT_MOE_FUSED"]),
        shlex.join(command),
        flush=True,
    )
    if not args.dry_run:
        os.execve(cli, command, env)


if __name__ == "__main__":
    main()
