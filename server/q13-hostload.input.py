# q13-hostload.input.py - race A proof: loader-pass pack (VLLM_Q13_HOSTLOAD).
# One engine per process; the caller sets VLLM_Q13_HOSTLOAD (0/1). Reads the
# loader's "Peak GPU memory after loading weights" debug line (in-process
# engine), load wall time, and a generation sanity check. Expectation: peak
# drops from ~full bf16 (15.2 GB) to ~packed (12.4 GB) = the fit-cliff
# unlock, and the upload moves 0.8125x the bytes.
#   run:  VLLM_Q13_HOSTLOAD=0|1 ..\.venv312\Scripts\python.exe q13-hostload.input.py
import os, time

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("ZE_AFFINITY_MASK", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # in-process: peak readable here
os.environ.setdefault("VLLM_LOGGING_LEVEL", "DEBUG")

MODEL = r"C:\Users\claude\models-hf\Qwen2.5-Coder-7B-Instruct"

if __name__ == "__main__":
    import torch
    from vllm import LLM, SamplingParams
    import vllm.model_executor.layers.quantization.q13  # noqa: F401 (registers "q13")

    tag = f"hostload={os.environ.get('VLLM_Q13_HOSTLOAD', '0')}"
    t0 = time.time()
    llm = LLM(model=MODEL, quantization="q13", dtype="bfloat16",
              max_model_len=2048, gpu_memory_utilization=0.92,
              enforce_eager=True)
    t_up = time.time() - t0
    peak = torch.xpu.max_memory_allocated() / (1 << 30)
    out = llm.generate(["The capital of France is"],
                       SamplingParams(temperature=0.0, max_tokens=24))
    print(f"[{tag}] engine up {t_up:.1f} s, peak device mem {peak:.2f} GiB", flush=True)
    print(f"[{tag}] GEN:", ascii(out[0].outputs[0].text.strip()[:60]), flush=True)
    print(f"[{tag}] DONE", flush=True)
    # in-process engines wedge in the driver during teardown (kernel-stuck,
    # unkillable); everything is on disk by here, so skip destructors
    os._exit(0)
