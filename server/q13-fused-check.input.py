# q13-fused-check.input.py - LAP 0 forensics for the fused in-engine bug.
# Runs ONE q13 engine with VLLM_Q13_CHECK=1: every fusable apply runs the
# fused kernel AND the unpack reference, logs each distinct (layer, M, K, B)
# signature once with its fused-vs-ref error, and returns the reference, so
# the engine stays correct while the log maps exactly which shapes diverge.
#   run:  ..\.venv312\Scripts\python.exe q13-fused-check.input.py > q13-fused-check.output.txt 2>&1
import os

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("ZE_AFFINITY_MASK", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ["VLLM_Q13_CHECK"] = "1"

MODEL = r"C:\Users\claude\models-hf\Qwen2.5-0.5B-Instruct"

if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    import vllm.model_executor.layers.quantization.q13  # noqa: F401 (registers "q13")

    llm = LLM(model=MODEL, quantization="q13", dtype="bfloat16", max_model_len=2048,
              gpu_memory_utilization=0.5, enforce_eager=True)
    # B=1 pass first: exercises the GEMV path in-engine (never hit with 3 prompts)
    one = llm.generate(["The capital of France is"],
                       SamplingParams(temperature=0.0, max_tokens=16))
    print("GEN1:", ascii(one[0].outputs[0].text.strip()[:70]), flush=True)
    outs = llm.generate(
        ["Count from 1 to 40, separated by spaces.",
         "def fibonacci(n):",
         "The conveyor belt carried the cabinet frame toward"],
        SamplingParams(temperature=0.0, max_tokens=24))
    for o in outs:
        print("GEN:", ascii(o.outputs[0].text.strip()[:70]), flush=True)
    print("CHECK RUN DONE", flush=True)
