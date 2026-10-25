# q13-fused-lap.input.py - steady-state fused timing after the contiguity fix.
# Warm pass compiles every (kernel, K, B) the workload uses, THEN three timed
# passes (3-prompt, B=3 decode) + one timed single-prompt pass (B=1 GEMV).
# Run with VLLM_Q13_FUSED=1 for fused, =0 (or unset) for the unpack control.
#   run:  ..\.venv312\Scripts\python.exe q13-fused-lap.input.py
import os, time

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("ZE_AFFINITY_MASK", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

MODEL = os.environ.get("Q13_LAP_MODEL",
                       r"C:\Users\claude\models-hf\Qwen2.5-0.5B-Instruct")
GPU_MEM = float(os.environ.get("Q13_LAP_GPUMEM", "0.5"))
P3 = ["Count from 1 to 40, separated by spaces.",
      "def fibonacci(n):",
      "The conveyor belt carried the cabinet frame toward"]
P1 = ["The capital of France is"]

if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    import vllm.model_executor.layers.quantization.q13  # noqa: F401

    if os.environ.get("Q13_LAP_BF16", "0") == "1":
        tag, quant = "bf16", None
    else:
        tag = os.environ.get("Q13_LAP_QUANT", "q13") + ("-unpack" if os.environ.get("VLLM_Q13_FUSED", "1") == "0" else "-fused")
        quant = os.environ.get("Q13_LAP_QUANT", "q13")
    llm = LLM(model=MODEL, quantization=quant, dtype="bfloat16", max_model_len=2048,
              gpu_memory_utilization=GPU_MEM, enforce_eager=True)
    sp = SamplingParams(temperature=0.0, max_tokens=48)
    # warm: compile every shape the timed laps will use
    llm.generate(P1, SamplingParams(temperature=0.0, max_tokens=8))
    llm.generate(P3, SamplingParams(temperature=0.0, max_tokens=8))
    for lap in range(3):
        t0 = time.time()
        outs = llm.generate(P3, sp)
        dt = time.time() - t0
        n = sum(len(o.outputs[0].token_ids) for o in outs)
        print(f"[{tag}] lap{lap} B=3: {n} tok in {dt:.2f} s = {n/dt:.1f} tok/s", flush=True)
    for o in outs:
        print(f"[{tag}] GEN:", ascii(o.outputs[0].text.strip()[:60]), flush=True)
    t0 = time.time()
    outs = llm.generate(P1, sp)
    dt = time.time() - t0
    n = sum(len(o.outputs[0].token_ids) for o in outs)
    print(f"[{tag}] B=1: {n} tok in {dt:.2f} s = {n/dt:.1f} tok/s", flush=True)
    print(f"[{tag}] GEN:", ascii(outs[0].outputs[0].text.strip()[:60]), flush=True)
    print(f"[{tag}] LAP RUN DONE", flush=True)
