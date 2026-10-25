# delta-full-sweep.input.py - does the MSB/LSB split (scales shared ~96%, full weights independent ~1%) hold
# across the whole from-scratch MoE? Sweep layers x projections, report SCALES-explained vs FULL-WEIGHT-explained
# side by side. Verified GPTQ dequant (+1 zero-point, gated on the first cell). Writes delta-full-sweep.output.txt.
#   run:  ..\.venv312\Scripts\python.exe delta-full-sweep.input.py
import datetime, glob, os, pathlib
import numpy as np
from safetensors import safe_open

MODEL = r"C:\Users\claude\models-hf\Qwen3-30B-A3B-GPTQ-Int4"
F = sorted(glob.glob(os.path.join(MODEL, "*.safetensors")))[0]
OUT = pathlib.Path(__file__).parent / "delta-full-sweep.output.txt"
LAYERS = [0, 5, 20, 40]
PROJS = ["gate_proj", "up_proj", "down_proj"]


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


def dequant(sf, L, proj, e):
    b = "model.layers.%d.mlp.experts.%d.%s" % (L, e, proj)
    codes = unpack_rows(sf.get_tensor(b + ".qweight")).astype(np.float32)
    zeros = unpack_cols(sf.get_tensor(b + ".qzeros")).astype(np.float32)
    scales = sf.get_tensor(b + ".scales").astype(np.float32)
    g = sf.get_tensor(b + ".g_idx").astype(np.int64)
    return (codes - (zeros[g] + 1.0)) * scales[g], scales.reshape(-1)


def explained(vecs):
    S = np.stack(vecs); base = S.mean(0)
    return 100.0 * (1.0 - ((S - base) ** 2).sum() / (S ** 2).sum())


log("=== MSB/LSB split across Qwen3-30B-A3B (from-scratch MoE) %s ===" % datetime.date.today())
log("explained-by-shared-base %%:  SCALES (magnitude/MSB)  vs  FULL-WEIGHT (pattern/LSB)")
with safe_open(F, framework="numpy") as sf:
    keys = set(sf.keys())
    gated = False
    for L in LAYERS:
        if "model.layers.%d.mlp.experts.0.gate_proj.scales" % L not in keys:
            log("layer %d: absent" % L); continue
        nexp = 0
        while ("model.layers.%d.mlp.experts.%d.gate_proj.scales" % (L, nexp)) in keys:
            nexp += 1
        for proj in PROJS:
            wv, sv = [], []
            for e in range(nexp):
                W, s = dequant(sf, L, proj, e)
                if not gated:   # verify once: weights must be ~zero-centered
                    assert abs(W.mean()) / (W.std() + 1e-9) < 0.15, "dequant gate FAILED"
                    gated = True
                    log("(dequant gate passed: zero-centered)")
                wv.append(W.reshape(-1)); sv.append(s)
            log("L%-3d %-10s  scales=%5.1f%%   full-weight=%5.1f%%" %
                (L, proj, explained(sv), explained(wv)))
log("=== done ===")
