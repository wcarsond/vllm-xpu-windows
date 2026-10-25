# sharing-recheck.input.py - the "explained-by-mean" metric divides by raw energy Sum(x^2). For zero-centered
# data (weights) that IS the variance and the number is honest. For OFFSET data (scales ~ -5 exponent band,
# positive scales) the DC offset inflates the denominator and overstates cross-expert sharing. This recomputes
# sharing with the OFFSET-INVARIANT (ANOVA/variance) metric and prints both side by side, so we know which of
# our earlier numbers were real vs DC artifact.
#   run:  ..\.venv312\Scripts\python.exe sharing-recheck.input.py
# raw%      = 1 - SS(S-posmean)/SS(S)                  (old metric; denominator uncentered)
# centered% = 1 - SS(S-posmean)/SS(S-globalmean)       = between-position variance / total variance (honest)
import glob, os
import numpy as np
from safetensors import safe_open

MODEL = r"C:\Users\claude\models-hf\Qwen3-30B-A3B-GPTQ-Int4"
LAYERS = [0, 20]
NEXP = 16

shards = sorted(glob.glob(os.path.join(MODEL, "*.safetensors")))
kmap, handles = {}, {}
for s in shards:
    h = safe_open(s, framework="numpy"); handles[s] = h
    for k in h.keys(): kmap[k] = s
def get(n): return handles[kmap[n]].get_tensor(n)
def unpack_rows(q):
    q = q.astype(np.uint32); o = np.empty((q.shape[0]*8, q.shape[1]), np.uint8)
    for i in range(8): o[i::8] = (q >> (4*i)) & 0xF
    return o
def unpack_cols(q):
    q = q.astype(np.uint32); o = np.empty((q.shape[0], q.shape[1]*8), np.uint8)
    for i in range(8): o[:, i::8] = (q >> (4*i)) & 0xF
    return o
def dequant(L, proj, e):
    b = "model.layers.%d.mlp.experts.%d.%s" % (L, e, proj)
    codes = unpack_rows(get(b+".qweight")).astype(np.float32)
    zeros = unpack_cols(get(b+".qzeros")).astype(np.float32)
    sc = get(b+".scales").astype(np.float32); g = get(b+".g_idx").astype(np.int64)
    return (codes - (zeros[g]+1.0))*sc[g]
def scales_vec(L, proj, e):
    return get("model.layers.%d.mlp.experts.%d.%s.scales" % (L, proj, e)).astype(np.float32).reshape(-1)

def both(vecs):
    S = np.stack(vecs); base = S.mean(0); gm = S.mean()
    raw = 100.0*(1.0 - ((S-base)**2).sum()/((S**2).sum()+1e-12))
    cen = 100.0*(1.0 - ((S-base)**2).sum()/(((S-gm)**2).sum()+1e-12))
    return raw, cen

print("=== cross-expert sharing: raw (old, DC-inflated) vs centered (honest, variance) ===\n")
for L in LAYERS:
    for proj in ["gate_proj", "up_proj"]:
        scl = [scales_vec(L, "experts.%d.%s" % (e, proj) if False else "x", e) for e in range(0)]  # placeholder
        # scales
        sv = [get("model.layers.%d.mlp.experts.%d.%s.scales" % (L, e, proj)).astype(np.float32).reshape(-1) for e in range(NEXP)]
        # full weights + per-value exponent
        wv, ev = [], []
        for e in range(NEXP):
            W = dequant(L, proj, e).reshape(-1)
            wv.append(W)
            nz = W != 0
            ex = np.zeros_like(W)
            ex[nz] = np.floor(np.log2(np.abs(W[nz])))
            if nz.any(): ex[~nz] = ex[nz].min()-1
            ev.append(ex)
        sr = both(sv); wr = both(wv); er = both(ev)
        print("L%-3d %-9s  group-scale raw=%5.1f%% cen=%5.1f%%  |  full-weight raw=%5.1f%% cen=%5.1f%%  |  per-val-exp raw=%5.1f%% cen=%5.1f%%"
              % (L, proj, sr[0], sr[1], wr[0], wr[1], er[0], er[1]))
print("\nif cen% collapses toward 0 where raw% was high -> that 'sharing' was DC offset, not real agreement.")
