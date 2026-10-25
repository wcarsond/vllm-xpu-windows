# q13-fused-sync.input.py - LAP 0 experiment: pure fused apply + device sync
# after every kernel (VLLM_Q13_FUSED=1 VLLM_Q13_SYNC=1). Check mode already
# showed every fused result is within one bf16 ulp of the reference, so if
# THIS run is coherent while plain FUSED=1 was gibberish, the bug is a
# stream/queue mismatch between the Triton launch and torch's ops.
#   run:  ..\.venv312\Scripts\python.exe q13-fused-sync.input.py > q13-fused-sync.output.txt 2>&1
import os, time

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("ZE_AFFINITY_MASK", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ["VLLM_Q13_FUSED"] = "1"
os.environ["VLLM_Q13_SYNC"] = "0"

MODEL = r"C:\Users\claude\models-hf\Qwen2.5-0.5B-Instruct"

if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    import vllm.model_executor.layers.quantization.q13  # noqa: F401 (registers "q13")

    llm = LLM(model=MODEL, quantization="q13", dtype="bfloat16", max_model_len=2048,
              gpu_memory_utilization=0.5, enforce_eager=True)
    llm.generate(["warm"], SamplingParams(temperature=0.0, max_tokens=8))
    t0 = time.time()
    outs = llm.generate(
        ["Count from 1 to 40, separated by spaces.",
         "def fibonacci(n):",
         "The conveyor belt carried the cabinet frame toward"],
        SamplingParams(temperature=0.0, max_tokens=48))
    dt = time.time() - t0
    ntok = sum(len(o.outputs[0].token_ids) for o in outs)
    for o in outs:
        print("GEN:", ascii(o.outputs[0].text.strip()[:70]), flush=True)
    print(f"TOKS: {ntok} in {dt:.2f} s = {ntok/dt:.1f} tok/s", flush=True)
    print("SYNC RUN DONE", flush=True)
