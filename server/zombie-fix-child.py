
import os
os.environ.pop("ZE_AFFINITY_MASK", None)
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    llm = LLM(model=r"C:\Users\claude\models-hf\Qwen2.5-0.5B-Instruct",
              tensor_parallel_size=2, dtype="bfloat16",
              distributed_executor_backend="vllm.v1.executor.oneproc_executor.OneProcExecutor",
              max_model_len=1024, gpu_memory_utilization=0.3,
              enforce_eager=True)
    out = llm.generate(["The capital of France is"],
                       SamplingParams(temperature=0.0, max_tokens=4))
    print("TEXT", ascii(out[0].outputs[0].text.strip()[:30]), flush=True)
    from vllm.distributed.device_communicators import xpu_oneproc
    xpu_oneproc.shutdown_exchange()
    print("DONE pid", os.getpid(), flush=True)
    xpu_oneproc.hard_exit(0)   # TerminateProcess before ANY teardown begins
