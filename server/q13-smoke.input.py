# q13-smoke.input.py - race C smoke, v3. v1 hung (no __main__ guard under spawn); v2 found: EngineCore is a
# separate process (parent-side counters are blind), q13 tokens differed with non-ASCII text (then cp1252 killed
# the logger), and the port's own notes flag oneDNN as not always run-to-run reproducible. v3: baseline run TWICE
# as the determinism control, then q13; UTF-8-safe logging; engagement read from the engine's own log marker.
#   run:  ..\.venv312\Scripts\python.exe q13-smoke.input.py      (writes q13-smoke.output.txt)
import datetime, gc, os, pathlib, time

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("ZE_AFFINITY_MASK", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
MODEL = r"C:\Users\claude\models-hf\Qwen2.5-0.5B-Instruct"
out = pathlib.Path(__file__).with_name("q13-smoke.output.txt")
lines = [f"run {datetime.datetime.now():%Y-%m-%d %H:%M:%S}  model {MODEL}"]

def log(s):
    s = str(s).encode("ascii", "backslashreplace").decode()
    print(s, flush=True); lines.append(s)

if __name__ == "__main__":
    import torch
    from vllm import LLM, SamplingParams
    import vllm.model_executor.layers.quantization.q13  # noqa: F401  (registers "q13")

    PROMPTS = [
        "Count from 1 to 40, separated by spaces.",
        "def fibonacci(n):",
        "The conveyor belt carried the cabinet frame toward",
    ]
    SP = SamplingParams(temperature=0.0, max_tokens=48)

    def run(tag, quant):
        t0 = time.time()
        llm = LLM(model=MODEL, quantization=quant, dtype="bfloat16", max_model_len=2048,
                  gpu_memory_utilization=0.5, enforce_eager=True)
        log(f"[{tag}] engine up in {time.time()-t0:.1f} s")
        llm.generate(PROMPTS[:1], SamplingParams(temperature=0.0, max_tokens=8))  # warm
        t1 = time.time()
        outs = llm.generate(PROMPTS, SP)
        dt = time.time() - t1
        toks = [list(o.outputs[0].token_ids) for o in outs]
        texts = [o.outputs[0].text.strip().replace("\n", " ")[:70] for o in outs]
        ntok = sum(len(t) for t in toks)
        log(f"[{tag}] {ntok} tokens in {dt:.2f} s = {ntok/dt:.1f} tok/s")
        del llm
        gc.collect(); torch.xpu.empty_cache()
        return toks, texts

    b1, t1 = run("bf16 #1", None)
    b2, t2 = run("bf16 #2 (control)", None)
    q, tq = run("q13", "q13")

    det = all(a == b for a, b in zip(b1, b2))
    log(f"CONTROL bf16-vs-bf16 identical: {det}  (if False, token identity is an invalid test on this stack)")
    for i in range(len(PROMPTS)):
        same = b1[i] == q[i]
        log(f"prompt {i}: bf16-vs-q13 identical: {same}")
        if not same:
            log(f"   bf16: {t1[i]!r}")
            log(f"   q13 : {tq[i]!r}")
    verdict = "GREEDY-IDENTICAL" if all(b1[i] == q[i] for i in range(len(PROMPTS))) else (
        "DIFFERS (but control also differs - nondeterministic stack)" if not det else "**Q13 BROKEN - real divergence**")
    log("RESULT: " + verdict)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
