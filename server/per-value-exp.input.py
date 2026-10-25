# per-value-exp.input.py - the sci-notation question at the PER-VALUE level (not per-group scale).
#   run:  ..\.venv312\Scripts\python.exe per-value-exp.input.py
# We showed: per-GROUP scale exponent = 1.04 bits, 97% shared across experts; full weights ~1% shared.
# QUESTION: if we re-express EVERY weight as exponent+mantissa, is the per-VALUE exponent plane (a) low-entropy
# and (b) shared across experts - i.e. does the MSB/LSB split hold at per-value granularity, which is what the
# sci-notation separate-plane model needs. Dequant (gated), e=floor(log2|W|), measure entropy + cross-expert share.
# CAVEAT built in: these are already int4 weights (W=(code-zero)*scale), so the group scale ALREADY factored out
# the group magnitude - this measures what's LEFT at per-value level on an int4 model. The full fp16 sci-notation
# story would want a bf16 model; this is the honest first number on what we have.
import glob, os
import numpy as np
from safetensors import safe_open

MODEL = r"C:\Users\claude\models-hf\Qwen3-30B-A3B-GPTQ-Int4"
LAYERS = [0, 20]
PROJS = ["gate_proj", "up_proj"]
NEXP = 16

shards = sorted(glob.glob(os.path.join(MODEL, "*.safetensors")))
kmap, handles = {}, {}
for s in shards:
    h = safe_open(s, framework="numpy"); handles[s] = h
    for k in h.keys():
        kmap[k] = s
def get(n): return handles[kmap[n]].get_tensor(n)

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
    codes = unpack_rows(get(b + ".qweight")).astype(np.float32)
    zeros = unpack_cols(get(b + ".qzeros")).astype(np.float32)
    sc = get(b + ".scales").astype(np.float32)
    g = get(b + ".g_idx").astype(np.int64)
    return (codes - (zeros[g] + 1.0)) * sc[g]
def Hbits(x):
    v, c = np.unique(x, return_counts=True); p = c / c.sum()
    return float(-(p * np.log2(p)).sum()), len(v)
def explained(vecs):
    S = np.stack(vecs); base = S.mean(0)
    return 100.0 * (1.0 - ((S - base) ** 2).sum() / ((S ** 2).sum() + 1e-12))

print("=== per-VALUE exponent plane (Qwen3-30B-A3B int4) ===")
print("compare: per-GROUP scale exp = 1.04 bits & 97%% shared ; full weights ~1%% shared\n")
gated = False
for L in LAYERS:
    for proj in PROJS:
        exps, mans = [], []
        zf = 0.0; Hacc = []; dacc = []
        for e in range(NEXP):
            W = dequant(L, proj, e)
            if not gated:
                assert abs(W.mean()) / (W.std() + 1e-9) < 0.15, "gate FAILED"
                gated = True
            flat = W.reshape(-1)
            nz = flat != 0
            zf += 1.0 - nz.mean()
            ex = np.where(nz, np.floor(np.log2(np.abs(flat) + 1e-20)), 0).astype(np.int32)
            # underflow floor for the zero positions so they don't blow up variance
            if nz.any():
                ex[~nz] = ex[nz].min() - 1
            h, d = Hbits(ex[nz]); Hacc.append(h); dacc.append(d)
            exps.append(ex.astype(np.float32))
            man = np.where(nz, np.abs(flat) / np.power(2.0, ex.astype(np.float32)), 0.0)  # in [1,2)
            mans.append(man)
        print("L%-3d %-10s  exp-entropy=%.2f bits (%d distinct)  zeros=%4.1f%%  |  cross-expert: exp=%5.1f%%  mantissa=%5.1f%%"
              % (L, proj, np.mean(Hacc), int(np.mean(dacc)), 100.0 * zf / NEXP,
                 explained(exps), explained(mans)))
print("\nread: exp-entropy = bits to store one per-value exponent (freq-coded). cross-expert exp% = how much a")
print("shared base explains the per-value exponent map (high => sci-notation exponent plane is shared/separable).")
