# test-router-cache.input.py - exercise the EDITED router's cache wiring end to end against a MOCK upstream.
#   run:  ..\.venv312\Scripts\python.exe test-router-cache.input.py
# No GPU, no live service. Loads vllm-router.input.py as a module (its server only starts under __main__, so the
# import is inert), points it at a stub upstream that stamps an incrementing call# into every answer. That lets us
# SEE from outside whether a response was recomputed (counter advanced) or served from cache (counter frozen).
# Proves: hit-before-switch + SSE capture/replay, non-stream capture/replay, growing-context MISS, temp>0 never
# cached, truncation never cached, and identical-when-off.
import http.server, importlib.util, json, pathlib, socket, tempfile, threading, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
MOCK_PORT, ROUTER_PORT = 11561, 11562
TMPDB = tempfile.mktemp(suffix=".db")

spec = importlib.util.spec_from_file_location("vllm_router_under_test", str(HERE / "vllm-router.input.py"))
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)                      # inert: the HTTP server only starts under __main__

CACHE_ON = {"v": "1"}
R.read_ini = lambda: ({"cache": CACHE_ON["v"], "upstream_port": str(MOCK_PORT), "cache_db": TMPDB, "default": "m"},
                      {"m": {"max_len": "4096"}})
R.ENGINE.model_id = "m"; R.ENGINE.ready = True; R.ENGINE.upstream_port = MOCK_PORT
R.ENGINE.alive = lambda: True                    # no model switch: go straight to _forward

STATE = {"n": 0}                                 # the counter stamped into each upstream answer


class Mock(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        STATE["n"] += 1
        content = "call#%d" % STATE["n"]
        fr = "length" if body.get("max_tokens") == 1 else "stop"
        if body.get("stream"):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for d in ({"role": "assistant"}, {"content": content}):
                self.wfile.write(("data: " + json.dumps({"id": "u", "model": "m", "choices": [{"index": 0, "delta": d}]}) + "\n\n").encode())
            self.wfile.write(("data: " + json.dumps({"id": "u", "model": "m", "choices": [{"index": 0, "delta": {}, "finish_reason": fr}], "usage": {"completion_tokens": 1}}) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            obj = {"id": "u", "object": "chat.completion", "model": "m",
                   "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": fr}],
                   "usage": {"completion_tokens": 1}}
            b = json.dumps(obj).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


mock = http.server.ThreadingHTTPServer(("127.0.0.1", MOCK_PORT), Mock); mock.daemon_threads = True
rtr = R.Server(("127.0.0.1", ROUTER_PORT), R.Handler)
threading.Thread(target=mock.serve_forever, daemon=True).start()
threading.Thread(target=rtr.serve_forever, daemon=True).start()


def wait(port):
    for _ in range(200):
        try:
            with socket.create_connection(("127.0.0.1", port), 0.2):
                return
        except OSError:
            time.sleep(0.02)
    raise RuntimeError("port %d never came up" % port)


wait(MOCK_PORT); wait(ROUTER_PORT)


def ask(messages, temperature=0, stream=True, max_tokens=None):
    body = {"model": "m", "temperature": temperature, "messages": messages, "stream": stream}
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % ROUTER_PORT,
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    raw = urllib.request.urlopen(req, timeout=10).read().decode("utf-8", "replace")
    if not stream:
        return json.loads(raw)["choices"][0]["message"]["content"]
    txt = ""
    for line in raw.splitlines():
        p = line[5:].strip() if line.startswith("data:") else ""
        if p and p != "[DONE]":
            for c in json.loads(p).get("choices", []):
                txt += (c.get("delta") or {}).get("content", "")
    return txt


ok = True
def check(name, cond):
    global ok; ok = ok and bool(cond); print(("PASS " if cond else "FAIL ") + name)


a1 = ask([{"role": "user", "content": "hello"}]); time.sleep(0.3)          # let the async-ish write land
a2 = ask([{"role": "user", "content": "hello"}])
check("stream temp0: miss then HIT, counter frozen   [%s -> %s]" % (a1, a2), a1 == a2 and a1.startswith("call#"))

b1 = ask([{"role": "user", "content": "foo"}], stream=False); time.sleep(0.3)
b2 = ask([{"role": "user", "content": "foo"}], stream=False)
check("nonstream temp0: miss then HIT, frozen         [%s -> %s]" % (b1, b2), b1 == b2)

c1 = ask([{"role": "user", "content": "g"}]); time.sleep(0.3)
c2 = ask([{"role": "user", "content": "g"}, {"role": "assistant", "content": "r"}, {"role": "user", "content": "g"}])
check("growing context -> MISS, counter advances      [%s vs %s]" % (c1, c2), c1 != c2)

d1 = ask([{"role": "user", "content": "hot"}], temperature=0.7); time.sleep(0.3)
d2 = ask([{"role": "user", "content": "hot"}], temperature=0.7)
check("temp>0 -> never cached, advances               [%s vs %s]" % (d1, d2), d1 != d2)

e1 = ask([{"role": "user", "content": "trunc"}], max_tokens=1); time.sleep(0.3)
e2 = ask([{"role": "user", "content": "trunc"}], max_tokens=1)
check("truncation -> not cached, advances             [%s vs %s]" % (e1, e2), e1 != e2)

CACHE_ON["v"] = "0"
f1 = ask([{"role": "user", "content": "offtest"}]); time.sleep(0.3)
f2 = ask([{"role": "user", "content": "offtest"}])
check("cache OFF -> identical temp0 recomputes         [%s vs %s]" % (f1, f2), f1 != f2)

print("\nALL GREEN" if ok else "\nSOMETHING FAILED")
raise SystemExit(0 if ok else 1)
