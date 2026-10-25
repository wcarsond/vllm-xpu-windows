# ar-capture2.input.py - capture v2. v1's first 32 "big" payloads were the
# memory-profile dummy forward (parent + slot-piece triplets, half all-zero,
# band 1) - not real traffic. v2: (a) installs the hook AFTER the engine is
# up, so the profile run is excluded; (b) captures only parent calls (2D
# tensors), not the recursive slot pieces; (c) computes per-call stats
# in-hook on card for EVERY all-reduce (exponent band, zeroable fraction at
# four taus) and saves full tensors only for the first 8 prefill-size pairs,
# sliced to 4096 rows, so the disk cost stays sane.
#   run:  ..\.venv312\Scripts\python.exe ar-capture2.input.py
import faulthandler, json, os, pathlib, threading, time

os.environ.pop("ZE_AFFINITY_MASK", None)
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
faulthandler.dump_traceback_later(900, repeat=True)

MODEL = r"C:\Users\claude\models-hf\Qwen2.5-Coder-7B-Instruct"
OUTDIR = pathlib.Path(__file__).with_name("ar-capture2")
OUTDIR.mkdir(exist_ok=True)
TAUS = (0.001, 0.003, 0.01, 0.03)
MAX_SAVED_PAIRS = 8
SLICE_ROWS = 4096

if __name__ == "__main__":
    import torch
    import vllm.distributed.device_communicators.xpu_oneproc as xo
    from vllm import LLM, SamplingParams

    prompt = ("The conveyor belt carried the cabinet frame toward the scanner, "
              "where the camera read its width against the hub sticker. ") * 230
    llm = LLM(model=MODEL, tensor_parallel_size=2, dtype="bfloat16",
              distributed_executor_backend="vllm.v1.executor.oneproc_executor.OneProcExecutor",
              max_model_len=8192, gpu_memory_utilization=0.9, enforce_eager=True)

    # engine (and its profile run) are done - NOW install the hook
    counters = {0: 0, 1: 0}
    stats = []
    saved = {"n": 0}
    lock = threading.Lock()
    orig = xo.exchange

    def stats_exchange(t, mode):
        if mode == 0 and t.dim() == 2:  # parent calls only, not slot pieces
            r = xo.current_rank()
            with lock:
                k = counters.get(r, 0)
                counters[r] = k + 1
            tf = t.detach()
            u = (tf.reshape(-1).view(torch.int16).to(torch.int32) >> 7) & 0xFF
            band = int(torch.unique(u).numel())
            a = tf.abs().float()
            rmax = a.amax(dim=-1, keepdim=True).clamp_min(1e-20)
            zf = [float((a < tau * rmax).float().mean()) for tau in TAUS]
            row = {"call": k, "rank": r, "shape": list(t.shape),
                   "bytes": t.numel() * t.element_size(), "band": band,
                   "zeroable": dict(zip(map(str, TAUS), zf))}
            with lock:
                stats.append(row)
                big = t.numel() * t.element_size() >= (1 << 20)
                keep = big and k < MAX_SAVED_PAIRS
            if keep:
                torch.save(tf[:SLICE_ROWS].to("cpu"),
                           OUTDIR / f"ar-{k:04d}-rank{r}.pt")
        return orig(t, mode)

    xo.exchange = stats_exchange
    out = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=16))
    xo.exchange = orig
    print("GEN:", ascii(out[0].outputs[0].text.strip()[:60]), flush=True)
    (OUTDIR / "stats.json").write_text(json.dumps(stats, indent=1))
    big = [s for s in stats if s["bytes"] >= (1 << 20)]
    small = [s for s in stats if s["bytes"] < (1 << 20)]
    for name, rows in (("PREFILL-size", big), ("decode-size", small)):
        if not rows:
            continue
        wb = max(s["band"] for s in rows)
        for tau in map(str, TAUS):
            zs = [s["zeroable"][tau] for s in rows]
            print(f"{name}: n={len(rows)} worst band={wb} tau={tau}: "
                  f"zeroable mean {sum(zs)/len(zs):.1%} min {min(zs):.1%} max {max(zs):.1%}",
                  flush=True)
    print("CAPTURE2 DONE", flush=True)
