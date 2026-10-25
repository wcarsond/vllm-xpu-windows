# ar-capture.input.py - capture REAL tensor-parallel all-reduce payloads from
# the 7B on two cards (one-process executor, eager so every exchange passes
# through Python). Each rank's half is saved separately, paired by per-rank
# call index (SPMD order: call k on rank 0 and rank 1 belong to the same
# collective). These are the tensors the wire codec would compress - the
# RELOM-on-partial-sums fidelity question gets answered on THESE, not on
# synthetic data. Writes server\ar-capture\ar-<k>-rank<r>.pt + a manifest.
#   run:  ..\.venv312\Scripts\python.exe ar-capture.input.py
import faulthandler, json, os, pathlib, threading, time

os.environ.pop("ZE_AFFINITY_MASK", None)
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # engine in-process so the patch below sees the exchanges
faulthandler.dump_traceback_later(900, repeat=True)

MODEL = r"C:\Users\claude\models-hf\Qwen2.5-Coder-7B-Instruct"
OUTDIR = pathlib.Path(__file__).with_name("ar-capture")
OUTDIR.mkdir(exist_ok=True)
BIG = 1 << 20          # >=1 MB = prefill-size
MAX_BIG = 32
MAX_SMALL = 8          # a few decode-size ones too

if __name__ == "__main__":
    import torch
    import vllm.distributed.device_communicators.xpu_oneproc as xo
    from vllm import LLM, SamplingParams

    counters = {0: 0, 1: 0}
    saved = {"big": 0, "small": 0}
    manifest = []
    lock = threading.Lock()
    orig = xo.exchange

    def capturing_exchange(t, mode):
        if mode == 0:
            r = xo.current_rank()
            nbytes = t.numel() * t.element_size()
            with lock:
                k = counters.get(r, 0)
                counters[r] = k + 1
                big = nbytes >= BIG
                want = (big and saved["big"] < 2 * MAX_BIG) or \
                       (not big and saved["small"] < 2 * MAX_SMALL)
                if want:
                    saved["big" if big else "small"] += 1
            if want:
                p = OUTDIR / f"ar-{k:04d}-rank{r}.pt"
                torch.save(t.detach().to("cpu"), p)
                with lock:
                    manifest.append({"call": k, "rank": r, "shape": list(t.shape),
                                     "dtype": str(t.dtype), "bytes": nbytes})
        return orig(t, mode)

    xo.exchange = capturing_exchange

    # ~4K-token prompt: prefill chunks at the 14.7 MB exchange size
    prompt = ("The conveyor belt carried the cabinet frame toward the scanner, "
              "where the camera read its width against the hub sticker. ") * 230
    llm = LLM(model=MODEL, tensor_parallel_size=2, dtype="bfloat16",
              distributed_executor_backend="vllm.v1.executor.oneproc_executor.OneProcExecutor",
              max_model_len=8192, gpu_memory_utilization=0.9, enforce_eager=True)
    out = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=8))
    print("GEN:", ascii(out[0].outputs[0].text.strip()[:60]), flush=True)
    (OUTDIR / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"captured {saved['big']} big + {saved['small']} small halves, "
          f"{counters} exchange calls per rank", flush=True)
    print("CAPTURE DONE", flush=True)
