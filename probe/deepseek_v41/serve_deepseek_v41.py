"""Standalone 3-card OpenAI API server entrypoint for DeepSeek V4.1 Flash 1214."""

from __future__ import annotations

import argparse
import json
import os
import sys

import deepseek_vllm_xpu
import vllm.entrypoints.cli.main as vllm_cli


def main() -> None:
    deepseek_vllm_xpu.register()

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8041)
    ap.add_argument("--served-model-name", default="deepseek-v41-3card")
    ap.add_argument("--max-model-len", type=int, default=262144)
    ap.add_argument("--kv-bytes", type=int, default=1509949440)
    ap.add_argument("--max-batched-tokens", type=int, default=8192)
    ap.add_argument("--speculative", default="none", choices=["none", "dspark", "suffix", "ngram"])
    ap.add_argument("--spec-tokens", type=int, default=4)
    ap.add_argument("--enable-thinking", action="store_true")
    args = ap.parse_args()

    cfg_path = os.environ["DEEPSEEK_PAGED_CONFIG"]
    cli_args = [
        "vllm",
        "serve",
        cfg_path,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--served-model-name",
        args.served_model_name,
        "--load-format",
        "deepseek_v41_paged",
        "--dtype",
        "bfloat16",
        "--enforce-eager",
        "--no-async-scheduling",
        "--no-enable-prefix-caching",
        "--tensor-parallel-size",
        "1",
        "--max-num-seqs",
        "1",
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-batched-tokens",
        str(args.max_batched_tokens),
        "--gpu-memory-utilization",
        "0.08",
        "--kv-cache-memory-bytes",
        str(args.kv_bytes),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "deepseek_v41",
        "--reasoning-parser",
        "deepseek_v41",
        "--default-chat-template-kwargs",
        json.dumps({"enable_thinking": bool(args.enable_thinking)}),
        "--limit-mm-per-prompt",
        json.dumps({"image": 0, "video": 0}),
    ]

    if args.speculative == "dspark":
        cli_args += [
            "--speculative-config",
            json.dumps({
                "method": "deepseek_v41_dspark",
                "num_speculative_tokens": args.spec_tokens,
            }),
        ]
    elif args.speculative == "suffix":
        cli_args += [
            "--speculative-config",
            json.dumps({
                "method": "suffix",
                "num_speculative_tokens": args.spec_tokens,
                "suffix_decoding_corpus_tokens": 65536,
            }),
        ]
    elif args.speculative == "ngram":
        cli_args += [
            "--speculative-config",
            json.dumps({
                "method": "ngram",
                "num_speculative_tokens": args.spec_tokens,
                "prompt_lookup_min": 3,
                "prompt_lookup_max": 5,
            }),
        ]

    sys.argv = cli_args
    vllm_cli.main()


if __name__ == "__main__":
    main()
