# cache-live-probe.input.py - prove the LIVE cache on the real stack.
#   run:  ..\.venv312\Scripts\python.exe cache-live-probe.input.py
# Three temp-0 requests to the running router (11434):
#   req1  identical prompt A  -> loads qwen3.5-4b (~45s) + computes (MISS)
#   req2  identical prompt A  -> must be a cache HIT: same answer, no recompute, no reload
#   req3  different prompt B   -> MISS at the already-loaded state, so dt2(hit) vs dt3(miss) is the clean
#                                cache speedup with model-load factored OUT.
# Proof of hit = cache.db stats (1 hit, 2 entries) + the router's own "cache HIT" log line; dt is only color.
import json, pathlib, time, urllib.request
import cache

ROUTER = "http://127.0.0.1:11434/v1/chat/completions"
MODEL = "qwen3.5-4b"
HERE = pathlib.Path(__file__).parent
DB = str(HERE / "cache.db")
LOG = HERE / "router.console.log"


def ask(prompt):
    body = {"model": MODEL, "temperature": 0, "stream": False, "max_tokens": 64,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(ROUTER, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=240).read())
    return r["choices"][0]["message"]["content"], time.time() - t


A = "In one sentence, what is a cache?"
B = "In one sentence, what is a compiler?"

print("req1  A  (loads model ~45s + computes, MISS)...")
c1, d1 = ask(A); print("  %6.1fs  %s" % (d1, c1[:70]))
time.sleep(0.6)  # let the router's post-serve write commit
print("req2  A  (identical -> expect cache HIT, model already loaded)...")
c2, d2 = ask(A); print("  %6.2fs  %s" % (d2, c2[:70]))
print("req3  B  (different -> MISS at loaded state, the clean comparison)...")
c3, d3 = ask(B); print("  %6.2fs  %s" % (d3, c3[:70]))

print()
print("answer A identical (req1==req2):", c1 == c2)
if d2:
    print("HIT vs MISS at loaded state: req2 %.2fs  vs  req3 %.2fs  = %.0fx faster" % (d2, d3, d3 / d2))
db = cache.open_db(DB)
print("live cache stats:", cache.stats(db))
db.close()
print("router 'cache HIT' log lines:")
for l in [x.strip() for x in LOG.read_text(encoding="utf-8", errors="replace").splitlines() if "cache HIT" in x][-3:]:
    print("  ", l)
