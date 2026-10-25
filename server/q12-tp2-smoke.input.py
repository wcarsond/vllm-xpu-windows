# q12-tp2-smoke.input.py - q12 meets TP=2 for the first time: both cards,
# one-process executor, eager, quantization="q12". Checks: packing engages
# on both ranks (per-rank sharded weights -> per-rank planes), generation
# coherent, decode timing, KV cache size. Writes results then self-reports
# to reap-queue (in-proc engines wedge at exit; results land first).
#   run:  ..\.venv312\Scripts\python.exe q12-tp2-smoke.input.py
import faulthandler, os, time

os.environ.pop("ZE_AFFINITY_MASK", None)
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
faulthandler.dump_traceback_later(900, repeat=True)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "q12-tp2-smoke.output.txt")

if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    import vllm.model_executor.layers.quantization.q13  # noqa: F401

    f = open(OUT, "w", buffering=1)

    def log(s):
        print(s, flush=True)
        f.write(s + "\n")

    t0 = time.time()
    llm = LLM(model=r"C:\Users\claude\models-hf\Qwen2.5-Coder-7B-Instruct",
              quantization="q12", tensor_parallel_size=2, dtype="bfloat16",
              distributed_executor_backend="vllm.v1.executor.oneproc_executor.OneProcExecutor",
              max_model_len=8192, gpu_memory_utilization=0.9,
              enforce_eager=(os.environ.get("Q12_TP2_MODE", "eager") == "eager"),
              compilation_config=(
                  {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
                  if os.environ.get("Q12_TP2_MODE") == "graphs" else None))
    log(f"engine up {time.time()-t0:.1f} s")
    llm.generate(["warm"], SamplingParams(temperature=0.0, max_tokens=4))
    t0 = time.time()
    outs = llm.generate(
        ["Explain in three sentences why the sky is blue.",
         "def fibonacci(n):"],
        SamplingParams(temperature=0.0, max_tokens=64))
    dt = time.time() - t0
    ntok = sum(len(o.outputs[0].token_ids) for o in outs)
    for o in outs:
        log("GEN: " + ascii(o.outputs[0].text.strip()[:70]))
    mode = os.environ.get("Q12_TP2_MODE", "eager")
    log(f"DECODE {ntok} tok in {dt:.2f} s = {ntok/dt:.1f} tok/s ({mode}, TP=2, q12)")
    log("Q12-TP2 SMOKE DONE")
    f.close()
    with open(os.path.join(os.path.dirname(OUT), "reap-queue.txt"), "a") as rq:
        rq.write(f"{os.getpid()}\n")
    os._exit(0)
