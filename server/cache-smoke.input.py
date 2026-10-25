# cache-smoke.input.py - verify cache.py end to end with no network and no installs (stdlib only).
#   run:  ..\.venv312\Scripts\python.exe cache-smoke.input.py
# Checks: temp-0 keys / temp>0 and n>1 refuse; a streamed answer assembles, stores, hits, replays as SSE;
# a truncated ("length") answer and a tool-call answer are both refused; stats count right.
import json, os, tempfile
import cache

ok = True


def check(name, cond):
    global ok
    ok = ok and bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


b0 = {"model": "qwen3.5-27b", "temperature": 0, "messages": [{"role": "user", "content": "hi"}]}
k0 = cache.request_key(b0)
check("temp0 request keys", bool(k0))
check("temp1 refused", cache.request_key({**b0, "temperature": 1}) is None)
check("n>1 refused", cache.request_key({**b0, "n": 2}) is None)
check("empty refused", cache.request_key({"model": "x", "temperature": 0}) is None)
check("key is stable", cache.request_key(dict(reversed(list(b0.items())))) == k0)

sse = (
    'data: {"id":"x","model":"qwen3.5-27b","choices":[{"delta":{"role":"assistant"}}]}\n\n'
    'data: {"id":"x","model":"qwen3.5-27b","choices":[{"delta":{"content":"switch ok"}}]}\n\n'
    'data: {"id":"x","model":"qwen3.5-27b","choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":2}}\n\n'
    'data: [DONE]\n\n'
)
body, fr, tool, toks = cache.assemble_stream(sse)
check("assembles streamed text", body["choices"][0]["message"]["content"] == "switch ok")
check("finish_reason stop", fr == "stop")
check("no tool flag", tool is False)
check("tokens parsed", toks == 2)

tf = tempfile.mktemp(suffix=".db")
db = cache.open_db(tf)
check("cold miss", cache.get(db, k0) is None)
cache.put(db, k0, body["model"], json.dumps(body), toks, fr, tool)
got = cache.get(db, k0)
check("warm hit", got is not None and json.loads(got)["choices"][0]["message"]["content"] == "switch ok")

sse_line = cache.as_sse(got).decode().splitlines()[0]
check("replays as SSE", sse_line.startswith("data: ") and '"delta"' in sse_line)

# truncation must not cache
k_trunc = cache.request_key({**b0, "messages": [{"role": "user", "content": "long"}]})
cache.put(db, k_trunc, "m", json.dumps(body), 5, "length", False)
check("truncation refused", cache.get(db, k_trunc) is None)

# tool-call response must not cache
k_tool = cache.request_key({**b0, "messages": [{"role": "user", "content": "call"}]})
cache.put(db, k_tool, "m", json.dumps(body), 5, "tool_calls", True)
check("tool-call refused", cache.get(db, k_tool) is None)

s = cache.stats(db)
check("stats: 1 entry", s["entries"] == 1)
check("stats: hit_rate between 0 and 1", 0.0 <= s["hit_rate"] <= 1.0)
print("stats:", s)

db.close()
os.remove(tf)
print("\nALL GREEN" if ok else "\nSOMETHING FAILED")
raise SystemExit(0 if ok else 1)
