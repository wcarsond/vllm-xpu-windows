# mag-skip-test.input.py - TEST B: does skipping small-magnitude dot-product terms change the output, and does
# the error concentrate on near-cancellation outputs (the risk I flagged)?
#   run:  ..\.venv312\Scripts\python.exe mag-skip-test.input.py
# For a real weight matrix W (dequantized GPTQ) and Gaussian activations x, compute y = x@W exactly, and a
# SKIPPED y where each output drops the terms more than G bits below THAT output's largest term (Carson's
# order-of-magnitude / exponent-gap skip). Sweep G. Report: % of MAC terms skipped, median & p99 relative error,
# and rel-error split by output magnitude (small |y| = near-cancellation). If small-|y| error >> big-|y| error,
# cancellation kills the skip - exactly the thing to find out.
# CAVEAT: Gaussian activations are a proxy; real LLM activations have outliers/structure. First signal at the
# matmul level, NOT an end-to-end next-token claim (that's the follow-up if this looks promising).
import glob, os
import numpy as np
from safetensors import safe_open

MODEL = r"C:\Users\claude\models-hf\Qwen3-30B-A3B-GPTQ-Int4"
MATS = [(0, "gate_proj"), (0, "down_proj"), (20, "gate_proj")]
GBITS = [2, 4, 6, 8, 10, 12]
B = 128
rng = np.random.default_rng(0)

shards = sorted(glob.glob(os.path.join(MODEL, "*.safetensors")))
kmap, handles = {}, {}
for s in shards:
    h = safe_open(s, framework="numpy"); handles[s] = h
    for k in h.keys(): kmap[k] = s
def get(n): return handles[kmap[n]].get_tensor(n)
def urows(q):
    q = q.astype(np.uint32); o = np.empty((q.shape[0]*8, q.shape[1]), np.uint8)
    for i in range(8): o[i::8] = (q >> (4*i)) & 0xF
    return o
def ucols(q):
    q = q.astype(np.uint32); o = np.empty((q.shape[0], q.shape[1]*8), np.uint8)
    for i in range(8): o[:, i::8] = (q >> (4*i)) & 0xF
    return o
def dequant(L, proj, e):
    b = "model.layers.%d.mlp.experts.%d.%s" % (L, e, proj)
    c = urows(get(b+".qweight")).astype(np.float32)
    z = ucols(get(b+".qzeros")).astype(np.float32)
    sc = get(b+".scales").astype(np.float32); g = get(b+".g_idx").astype(np.int64)
    return (c - (z[g]+1.0)) * sc[g]

for (L, proj) in MATS:
    W = dequant(L, proj, 0)                       # (in, out)
    nin, nout = W.shape
    X = rng.standard_normal((B, nin)).astype(np.float32)
    print("=== L%d %s  W=%s  (Gaussian acts, B=%d) ===" % (L, proj, W.shape, B))
    print(" Gbits  MACs-skipped  relerr-median  relerr-p99  relerr@small|y|  relerr@big|y|")
    for G in GBITS:
        skipped = total = 0
        re_all = []; re_small = []; re_big = []
        for b in range(B):
            terms = X[b][:, None] * W             # (in, out)
            a = np.abs(terms)
            top = a.max(0, keepdims=True)
            keep = a >= top / (2.0 ** G)
            yf = terms.sum(0)
            ys = np.where(keep, terms, 0.0).sum(0)
            re = np.abs(yf - ys) / (np.abs(yf) + 1e-12)
            skipped += int((~keep).sum()); total += keep.size
            re_all.append(re)
            mag = np.abs(yf); q1, q3 = np.quantile(mag, [0.1, 0.9])
            re_small.append(re[mag <= q1]); re_big.append(re[mag >= q3])
        re_all = np.concatenate(re_all)
        re_small = np.concatenate(re_small); re_big = np.concatenate(re_big)
        print(" %4d  %11.1f%%  %13.2e  %10.2e  %13.2e  %12.2e" % (
            G, 100.0*skipped/total, np.median(re_all), np.quantile(re_all, 0.99),
            np.median(re_small), np.median(re_big)))
    print()
