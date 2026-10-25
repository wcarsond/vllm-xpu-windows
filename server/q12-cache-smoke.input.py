# q12-cache-smoke.input.py - pack-cache proof on the 0.5B: run the engine
# twice in subprocesses with VLLM_Q13_PACKCACHE=1. Run 1 packs and writes the
# cache; run 2 must hit it (no pack compute), come up faster, and generate
# identical text. Each engine runs spawn-style (no in-proc teardown wedge).
#   run:  ..\.venv312\Scripts\python.exe q12-cache-smoke.input.py
import os, pathlib, re, subprocess, sys, time

HERE = pathlib.Path(__file__).parent
PY = str((HERE / ".." / ".venv312" / "Scripts" / "python.exe").resolve())
CACHE = pathlib.Path(os.path.expanduser("~/.cache/vllm-q13"))

CHILD = r'''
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
'''

if __name__ == "__main__":
    (HERE / "q12-cache-child.py").write_text(CHILD)
    results = []
    for run in (1, 2):
        before = len(list(CACHE.glob("q12-*.pt"))) if CACHE.exists() else 0
        p = subprocess.run([PY, str(HERE / "q12-cache-child.py")],
                           capture_output=True, text=True, timeout=900)
        after = len(list(CACHE.glob("q12-*.pt"))) if CACHE.exists() else 0
        up = re.search(r"UP ([\d.]+) s", p.stdout)
        txt = re.search(r"TEXT (.+)", p.stdout)
        print(f"run {run}: up {up.group(1) if up else '??'} s, cache files "
              f"{before} -> {after}, text {txt.group(1)[:50] if txt else '**MISSING**'}",
              flush=True)
        if not up:
            print(p.stdout[-2000:], p.stderr[-2000:], flush=True)
            sys.exit(1)
        results.append((float(up.group(1)), txt.group(1)))
    same = results[0][1] == results[1][1]
    print(f"VERDICT: run2 {'HIT (faster)' if results[1][0] < results[0][0] else '**no speedup**'}"
          f" {results[0][0]:.1f} -> {results[1][0]:.1f} s, text identical: {same}", flush=True)
    print("CACHE SMOKE DONE", flush=True)
