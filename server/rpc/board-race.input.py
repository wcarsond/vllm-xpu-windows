# board-race.input.py - the board executor v1 race: a self-destructing ticket
# list (Carson's JIRA board) dealt across the two B60 lanes, vs the same work
# on one card. Tickets start full, workers take them down till none are left.
#   A: board across 2 lanes (each card B=1, under the knee - the codec regime)
#   B: single lane, all tickets queued on one card (llama-server queues them)
# N = 2, 4, 8 tickets of 128 greedy tokens each. Metric: aggregate tok/s
# (N*128 / wall) and per-ticket wait+gen. Requires board-up.input.py running.
#   run:  python board-race.input.py
import json, pathlib, statistics, threading, time, urllib.request

import os
BASE  = int(os.environ.get("BASEPORT", "8191"))
LANES = [BASE, BASE + 1]
if os.environ.get("LANE3"):          # the 3070 flywheel lane (RPC0 via :47000)
    LANES.append(int(os.environ["LANE3"]))
OUT = pathlib.Path(__file__).parent / "board-race.output.txt"
PROMPT = "Write a short C function that reverses a linked list."
NGEN = 128

lines = []
def log(s):
    print(s, flush=True)
    lines.append(s)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

def completion(port, results, i):
    t0 = time.time()
    body = json.dumps({"prompt": PROMPT, "n_predict": NGEN, "temperature": 0,
                       "cache_prompt": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    results[i] = (time.time() - t0, d.get("tokens_predicted", NGEN))

def race(tag, ports, n, w=1):
    # the board: tickets 0..n-1 start posted; each worker thread takes the
    # next ticket down; a lane with no ticket left goes home. Self-destructing
    # list = a lock and a pop. w = workers per lane (= the lane's -np slots,
    # so continuous batching gets fed).
    tickets = list(range(n))
    lock = threading.Lock()
    results = {}
    def worker(port):
        while True:
            with lock:
                if not tickets: return
                i = tickets.pop(0)
            completion(port, results, i)
    t0 = time.time()
    threads = [threading.Thread(target=worker, args=(p,)) for p in ports for _ in range(w)]
    for t in threads: t.start()
    for t in threads: t.join()
    wall = time.time() - t0
    toks = sum(v[1] for v in results.values())
    lat = sorted(v[0] for v in results.values())
    log("%-14s N=%d  wall %6.2fs  aggregate %6.1f tok/s  ticket latency med %5.2fs max %5.2fs"
        % (tag, n, wall, toks / wall, statistics.median(lat), lat[-1]))

import sys
W = int(sys.argv[1]) if len(sys.argv) > 1 else 1   # workers per lane = lane -np
log("== warm-up (discarded), workers/lane=%d ==" % W)
race("warm-board", LANES, 2 * W, W)
race("warm-single", LANES[:1], W, W)
for n in (2 * W, 4 * W, 8 * W):
    race("board-%dlane" % len(LANES), LANES, n, W)
    race("single-lane", LANES[:1], n, 2 * W)   # single card gets BOTH lanes' worth of slots
log("BOARD RACE DONE")
