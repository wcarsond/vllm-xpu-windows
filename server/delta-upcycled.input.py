# delta-upcycled.input.py - the from-scratch-vs-upcycled comparison. Same MSB/LSB metric as delta-full-sweep,
# but on Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4 (an UPCYCLED MoE, 60 fine-grained experts, 24 layers, sharded x3).
#   run:  ..\.venv312\Scripts\python.exe delta-upcycled.input.py
# Question: do upcycled experts share at the WEIGHT level (unlike from-scratch's ~1%)? If upcycling replicated a
# dense FFN into the experts, early layers especially should show high full-weight sharing. MEASURE, don't assume.
# Shard-aware: the index maps each tensor to its shard; we cache one safe_open handle per shard.
import datetime, json, os, pathlib
import numpy as np
from safetensors import safe_open

MODEL = r"C:\Users\claude\models-hf\Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4"
OUT = pathlib.Path(__file__).parent / "delta-upcycled.output.txt"
IDX = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))["weight_map"]
LAYERS = [0, 1, 11, 23]          # early layers first - upcycling similarity should fade with depth if present
PROJS = ["gate_proj", "up_proj", "down_proj"]
NEXP = 60

_handles = {}
def handle(shard):
    if shard not in _handles:
        _handles[shard] = safe_open(os.path.join(MODEL, shard), framework="numpy")
    return _handles[shard]

def tensor(name):
    return handle(IDX[name]).get_tensor(name)

def log(s):
    print(s, flush=True)
    with OUT.open("a", encoding="utf-8") as f:
        f.write(s + "\n")

def unpack_rows(q):
    q = q.astype(np.uint32); o = np.empty((q.shape[0] * 8, q.shape[1]), np.uint8)
    for i in range(8): o[i::8] = (q >> (4 * i)) & 0xF
    return o

def unpack_cols(q):
    q = q.astype(np.uint32); o = np.empty((q.shape[0], q.shape[1] * 8), np.uint8)
    for i in range(8): o[:, i::8] = (q >> (4 * i)) & 0xF
    return o

def dequant(L, proj, e):
    b = "model.layers.%d.mlp.experts.%d.%s" % (L, e, proj)
    codes = unpack_rows(tensor(b + ".qweight")).astype(np.float32)
    zeros = unpack_cols(tensor(b + ".qzeros")).astype(np.float32)
    scales = tensor(b + ".scales").astype(np.float32)
    g = tensor(b + ".g_idx").astype(np.int64)
    return (codes - (zeros[g] + 1.0)) * scales[g], scales.reshape(-1)

def explained(vecs):
    S = np.stack(vecs); base = S.mean(0)
    return 100.0 * (1.0 - ((S - base) ** 2).sum() / (S ** 2).sum())

log("=== MSB/LSB split across Qwen1.5-MoE-A2.7B (UPCYCLED MoE) %s ===" % datetime.date.today())
log("explained-by-shared-base %%:  SCALES (magnitude/MSB)  vs  FULL-WEIGHT (pattern/LSB)")
log("compare to from-scratch Qwen3-30B: scales ~88-97%%, full-weight ~0.8-1.4%%")
gated = False
for L in LAYERS:
    probe = "model.layers.%d.mlp.experts.0.gate_proj.scales" % L
    if probe not in IDX:
        log("layer %d: absent" % L); continue
    for proj in PROJS:
        wv, sv = [], []
        for e in range(NEXP):
            W, s = dequant(L, proj, e)
            if not gated:
                assert abs(W.mean()) / (W.std() + 1e-9) < 0.15, "dequant gate FAILED (mean not ~0)"
                gated = True
                log("(dequant gate passed: zero-centered)")
            wv.append(W.reshape(-1)); sv.append(s)
        log("L%-3d %-10s  scales=%5.1f%%   full-weight=%5.1f%%" %
            (L, proj, explained(sv), explained(wv)))
log("=== done ===")
