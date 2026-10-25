
import os, sys, time
os.environ.pop("ZE_AFFINITY_MASK", None)
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ["VLLM_XPU_EXCHANGE_PACK"] = sys.argv[1]
if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    llm = LLM(model=r"C:\Users\claude\models-hf\Qwen2.5-Coder-7B-Instruct",
              tensor_parallel_size=2, dtype="bfloat16",
              distributed_executor_backend="vllm.v1.executor.oneproc_executor.OneProcExecutor",
              max_model_len=8192, gpu_memory_utilization=0.9, enforce_eager=True)
    long_prompt = ("The conveyor belt carried the cabinet frame toward the "
                   "scanner, where the camera read its width against the hub "
                   "sticker. ") * 230
    llm.generate(["warm"], SamplingParams(temperature=0.0, max_tokens=4))
    t0 = time.time()
    out = llm.generate([long_prompt], SamplingParams(temperature=0.0, max_tokens=8))
    t_prefill = time.time() - t0
    t0 = time.time()
    outs = llm.generate(["Explain in three sentences why the sky is blue."],
                        SamplingParams(temperature=0.0, max_tokens=64))
    t_dec = time.time() - t0
    ids = list(out[0].outputs[0].token_ids) + list(outs[0].outputs[0].token_ids)
    print("PREFILL %.2f s" % t_prefill, flush=True)
    print("DECODE %.2f s (64 tok)" % t_dec, flush=True)
    print("IDS", ids, flush=True)
    os._exit(0)
