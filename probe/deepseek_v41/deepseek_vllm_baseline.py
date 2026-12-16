"""Measure a small, single-sequence experimental DeepSeek vLLM baseline."""

import argparse
import json
import os
import time

import psutil
import torch
from vllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    cases_group = parser.add_mutually_exclusive_group()
    cases_group.add_argument("--depth-only", action="store_true")
    cases_group.add_argument("--hello-only", action="store_true")
    backend_group = parser.add_mutually_exclusive_group()
    backend_group.add_argument("--require-sycl", action="store_true")
    backend_group.add_argument("--require-triton", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    backend = os.environ.get("DEEPSEEK_EXPERT_BACKEND", "auto")
    if args.require_triton and backend != "triton":
        raise RuntimeError("The explicit Triton expert backend was not selected")
    if args.require_sycl and backend != "auto":
        raise RuntimeError("The explicit Triton expert backend bypasses SYCL")
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    path = os.environ["DEEPSEEK_PAGED_CONFIG"]
    start = time.monotonic()
    engine = LLM(
        model=path,
        tokenizer=path,
        load_format="deepseek_v41_paged",
        dtype="float32",
        enforce_eager=True,
        enable_prefix_caching=False,
        tensor_parallel_size=1,
        max_model_len=64,
        max_num_seqs=1,
        max_num_batched_tokens=1,
        gpu_memory_utilization=0.1,
        kv_cache_memory_bytes=32 * 1024**2,
        disable_log_stats=False,
    )
    startup = time.monotonic() - start
    if args.require_sycl:
        from vllm_gguf_plugin import xpu_kernels

        if not xpu_kernels.available():
            raise RuntimeError("The requested SYCL expert backend did not load")
    print(json.dumps({
        "startup_seconds": startup,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }), flush=True)

    if args.depth_only:
        cases = [
            ("The secret code is 813. " + " ".join(["Apples are green."] * 3)
             + " What is the secret code? Answer with digits.", 8)
        ]
    elif args.hello_only:
        cases = [("Hi", 12)]
    else:
        cases = [("Hi", 12), ("Remember 813. What number?", 6)]
    for prompt, limit in cases:
        start = time.monotonic()
        result = engine.chat(
            [{"role": "user", "content": prompt}],
            SamplingParams(temperature=0, max_tokens=limit),
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )[0]
        wall = time.monotonic() - start
        output = result.outputs[0]
        metrics = result.metrics
        if metrics is None or not metrics.first_token_ts or not metrics.last_token_ts:
            raise RuntimeError("vLLM did not return token timing metrics")
        generated = len(output.token_ids)
        if generated == 0:
            raise RuntimeError("vLLM returned no output tokens")
        decode_seconds = metrics.last_token_ts - metrics.first_token_ts
        process_memory = psutil.Process().memory_info()
        print(
            json.dumps({
                "prompt": prompt,
                "prompt_tokens": len(result.prompt_token_ids),
                "generated_tokens": generated,
                "final_context_tokens": len(result.prompt_token_ids) + generated,
                "output_token_ids": list(output.token_ids),
                "output": output.text,
                "finish_reason": output.finish_reason,
                "request_seconds": wall,
                "time_to_first_token_seconds": metrics.first_token_latency,
                "decode_seconds_after_first": decode_seconds,
                "decode_tokens_per_second": (
                    (generated - 1) / decode_seconds
                    if generated > 1 and decode_seconds > 0 else None
                ),
                "frontend_rss_bytes_after": process_memory.rss,
                "frontend_private_bytes_after": process_memory.private,
            }),
            flush=True,
        )


if __name__ == "__main__":
    main()
