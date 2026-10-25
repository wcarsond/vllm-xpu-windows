
import os, time
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("ZE_AFFINITY_MASK", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ["VLLM_Q13_PACKCACHE"] = "1"
if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    import vllm.model_executor.layers.quantization.q13  # noqa: F401
    t0 = time.time()
    llm = LLM(model=r"C:\Users\claude\models-hf\Qwen2.5-0.5B-Instruct",
              quantization="q12", dtype="bfloat16", max_model_len=2048,
              gpu_memory_utilization=0.5, enforce_eager=True)
    up = time.time() - t0
    out = llm.generate(["The capital of France is"],
                       SamplingParams(temperature=0.0, max_tokens=24))
    print("UP %.1f s" % up, flush=True)
    print("TEXT", ascii(out[0].outputs[0].text.strip()[:60]), flush=True)
