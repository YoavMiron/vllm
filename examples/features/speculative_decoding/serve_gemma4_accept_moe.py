# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serve Gemma 4 26B-A4B IT with DFlash on a single GPU."""

import argparse
import json
import math
import os
import shlex
import sys
from pathlib import Path

TARGET = "google/gemma-4-26B-A4B-it"
DRAFT = "z-lab/gemma-4-26B-A4B-it-DFlash"
# Marginal probabilities for the seven draft positions. The root is implicit.
PROBS = [0.6260, 0.3976, 0.2664, 0.1890, 0.1407, 0.1054, 0.0786]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--draft", default=DRAFT)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--scaled", action="store_true", help="Use learned scales in AcceptMoE voting"
    )
    mode.add_argument(
        "--native", action="store_true", help="Keep DFlash with native routing"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.beta) or args.beta < 0:
        parser.error("--beta must be finite and nonnegative")
    spec = {
        "method": "dflash",
        "attention_backend": "FLASH_ATTN",
        "model": args.draft,
        "num_speculative_tokens": len(PROBS),
        "draft_sample_method": "probabilistic",
    }
    if not args.native:
        spec.update(
            accept_moe_commitment_probs=PROBS,
            accept_moe_beta=args.beta,
            accept_moe_use_expert_scale=args.scaled,
        )
    env = dict(os.environ, VLLM_USE_V2_MODEL_RUNNER="1")
    env.setdefault("ACCEPT_MOE_FUSED", "1")
    # Use the CLI installed alongside the current interpreter.
    cli = Path(sys.executable).with_name("vllm")
    command = [
        str(cli),
        "serve",
        args.target,
        "--served-model-name",
        "gemma",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--language-model-only",
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        "1",
        "--attention-backend",
        "TRITON_ATTN",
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
