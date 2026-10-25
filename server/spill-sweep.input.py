# spill-sweep.input.py - map the context-length cliff on qwen3-next-80b at the current 64GB RAM.
#   run:  ..\.venv312\Scripts\python.exe spill-sweep.input.py
# Method: for each target context length, send the SAME prompt twice - max_tokens=8 and max_tokens=136 - so the
# prompt-eval cost cancels and decode_tok/s = 128 / (t_long - t_short). Non-streaming, robust, no SSE parsing.
# Baseline vs long context tells us where decode falls off (the KV/offload cliff). Writes incrementally to
# spill-sweep.output.txt with the RAM config stamped, so the number isn't floating. Defensive per-length.
import datetime, json, pathlib, time, urllib.request

ROUTER = "http://127.0.0.1:11434/v1/chat/completions"
MODEL = "qwen3-next-80b"
OUT = pathlib.Path(__file__).parent / "spill-sweep.output.txt"
TARGETS = [1000, 32000, 64000, 100000]   # approx prompt tokens
FILLER = ("The quick brown fox jumps over the lazy dog, and then considers the nature of caches, "
          "pointers, racetracks, and the long game of learning. ")  # ~30 tokens


def log(s):
    line = "%s  %s" % (datetime.datetime.now().strftime("%H:%M:%S"), s)
    print(line, flush=True)
    with OUT.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def ask(prompt, max_tokens):
    body = {"model": MODEL, "temperature": 0, "stream": False, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(ROUTER, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=1200).read())
    dt = time.time() - t
    usage = r.get("usage", {})
    return dt, usage.get("prompt_tokens"), usage.get("completion_tokens")


log("=== spill sweep qwen3-next-80b @ 64GB RAM (RAM=63.3GB installed) %s ===" % datetime.date.today())
log("warming/loading the model with a tiny request...")
try:
    dt, _, _ = ask("hi", 8)
    log("model ready (first request %.1fs incl load)" % dt)
except Exception as e:
    log("FAILED to load/first-request: %s" % e)
    raise SystemExit(1)

for tgt in TARGETS:
    reps = max(1, tgt // 30)
    prompt = (FILLER * reps) + "\n\nIn one sentence, summarize the text above."
    try:
        t_short, p_short, _ = ask(prompt, 8)
        t_long, p_long, c_long = ask(prompt, 136)
        decode_s = t_long - t_short
        rate = 128.0 / decode_s if decode_s > 0 else 0.0
        log("ctx~%-7d prompt_tokens=%-7s  prompt-eval~%5.1fs  decode=%5.1f tok/s" %
            (tgt, p_long, t_short, rate))
    except Exception as e:
        log("ctx~%-7d FAILED: %s" % (tgt, e))

log("=== done ===")
