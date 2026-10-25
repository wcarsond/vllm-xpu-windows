# wire-pack-smoke.input.py - the exchange wire pack, correctness + timing.
# Two subprocess runs of the 7B on BOTH cards (one-process executor, eager):
# VLLM_XPU_EXCHANGE_PACK=0 then =1. Same prompts, greedy; token ids must be
# IDENTICAL (each rank adds the peer's bit-exact unpacked half to its own
# raw tensor - same values, same single addition). Timing: a ~4K-token
# prompt (prefill-dominated, the payloads the pack targets) + short decode.
# Children hard-exit after printing (in-proc engines wedge in the driver).
#   run:  ..\.venv312\Scripts\python.exe wire-pack-smoke.input.py
import pathlib, re, subprocess

HERE = pathlib.Path(__file__).parent
PY = str((HERE / ".." / ".venv312" / "Scripts" / "python.exe").resolve())

CHILD = r'''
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
'''

if __name__ == "__main__":
    (HERE / "wire-pack-child.py").write_text(CHILD)
    res = {}
    for flag in ("0", "1"):
        p = subprocess.run([PY, str(HERE / "wire-pack-child.py"), flag],
                           capture_output=True, text=True, timeout=1200)
        pre = re.search(r"PREFILL ([\d.]+) s", p.stdout)
        dec = re.search(r"DECODE ([\d.]+) s", p.stdout)
        ids = re.search(r"IDS (\[.*\])", p.stdout)
        if not ids:
            print(f"pack={flag} FAILED; stdout/stderr tails:", flush=True)
            print(p.stdout[-1500:], p.stderr[-1500:], flush=True)
            raise SystemExit(1)
        res[flag] = (float(pre.group(1)), float(dec.group(1)), ids.group(1))
        print(f"pack={flag}: prefill {pre.group(1)} s, decode {dec.group(1)} s",
              flush=True)
    same = res["0"][2] == res["1"][2]
    print(f"TOKENS IDENTICAL: {same}", flush=True)
    print(f"prefill {res['0'][0]:.2f} -> {res['1'][0]:.2f} s "
          f"({res['0'][0]/res['1'][0]:.2f}x), decode "
          f"{res['0'][1]:.2f} -> {res['1'][1]:.2f} s", flush=True)
    print("WIRE PACK SMOKE DONE", flush=True)
