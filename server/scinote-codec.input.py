# scinote-codec.input.py - Carson's scientific-notation codec vs standard grouped-linear quant, head to head on
# real bf16 weights, as a rate-distortion comparison.
#   run:  ..\.venv312\Scripts\python.exe scinote-codec.input.py   (after download-fp16 finishes)
# HIS codec (per-value sci-notation, separate planes): w = sign * 2^e * frac, frac in [1,2) quantized to M bits.
#   Store sign + exponent-plane + mantissa-plane, each ENTROPY-CODED separately. bits/wt = H(sign)+H(e)+H(mant).
#   => uniform RELATIVE precision (log quant). Sweep M.
# STANDARD (k-quant surrogate): per-group-of-128 symmetric linear quant to B bits + one fp16 scale/group.
#   => uniform ABSOLUTE precision (linear quant). bits/wt = B + 16/128 (raw) or H(codes)+16/128 (entropy-coded).
#   Sweep B.
# Both measured with the Shannon-entropy FLOOR (arithmetic coding reaches it) and relative L2 reconstruction error.
# CAVEAT: weight reconstruction error is a proxy for model quality, not perplexity - this is the codec-vs-codec
# rate-distortion first pass; the end-to-end perplexity check is the follow-up if his codec wins or ties here.
import glob, os
import numpy as np
from safetensors import safe_open

MODEL = r"C:\Users\claude\models-hf\Qwen3-1.7B-bf16"
LAYERS = [0, 13, 27]
PROJS = ["self_attn.q_proj", "mlp.gate_proj", "mlp.down_proj"]
M_LIST = [2, 3, 4, 5]        # his mantissa bits
B_LIST = [3, 4, 5, 6]        # standard code bits
GROUP = 128

shards = sorted(glob.glob(os.path.join(MODEL, "*.safetensors")))
kmap, handles = {}, {}
for s in shards:
    h = safe_open(s, framework="pt"); handles[s] = h
    for k in h.keys(): kmap[k] = s
def getw(name):
    return handles[kmap[name]].get_tensor(name).to(dtype=__import__("torch").float32).numpy()

def Hbits(x):
    _, c = np.unique(x, return_counts=True); p = c / c.sum()
    return float(-(p * np.log2(p)).sum())

def scinote(w, M):
    s = np.sign(w).astype(np.int8); a = np.abs(w).astype(np.float64)
    nz = a > 0
    e = np.zeros(a.shape, np.int32)
    e[nz] = np.floor(np.log2(a[nz])).astype(np.int32)
    frac = np.ones(a.shape, np.float64)
    frac[nz] = a[nz] / np.power(2.0, e[nz].astype(np.float64))     # [1,2)
    levels = 2 ** M
    q = np.clip(np.round((frac - 1.0) * levels), 0, levels - 1).astype(np.int32)
    frac_q = 1.0 + (q + 0.5) / levels
    rec = np.where(nz, s * frac_q * np.power(2.0, e.astype(np.float64)), 0.0)
    bits = Hbits(s[nz]) + Hbits(e[nz]) + Hbits(q[nz])
    relerr = np.linalg.norm(w.reshape(-1) - rec.reshape(-1)) / (np.linalg.norm(w.reshape(-1)) + 1e-12)
    return bits, relerr

def grouped_linear(w, B, group=GROUP):
    flat = w.reshape(-1).astype(np.float64); n = flat.size
    pad = (-n) % group
    g = np.concatenate([flat, np.zeros(pad)]).reshape(-1, group)
    amax = np.abs(g).max(1, keepdims=True) + 1e-12
    half = (2 ** B - 1) / 2.0
    q = np.clip(np.round(g / amax * half), -half, half)
    rec = (q / half * amax).reshape(-1)[:n]
    bits_raw = B + 16.0 / group
    bits_ent = Hbits(q.reshape(-1)) + 16.0 / group
    relerr = np.linalg.norm(flat - rec) / (np.linalg.norm(flat) + 1e-12)
    return bits_raw, bits_ent, relerr

print("=== Carson sci-notation codec  vs  grouped-linear (k-quant surrogate) | Qwen3-1.7B bf16 ===")
print("rate-distortion: lower rel-error at lower bits/weight = better frontier\n")
# aggregate rel-error (energy-weighted) and bits across sampled tensors
for scheme in ["SCI-NOTATION (his)", "GROUPED-LINEAR (standard)"]:
    print("--- %s ---" % scheme)
    if scheme.startswith("SCI"):
        for M in M_LIST:
            bits_s, err_s = [], []
            for L in LAYERS:
                for p in PROJS:
                    name = "model.layers.%d.%s.weight" % (L, p)
                    if name not in kmap: continue
                    b, r = scinote(getw(name), M)
                    bits_s.append(b); err_s.append(r)
            print("  M=%d  bits/wt(entropy)=%5.2f   rel-err=%.4e" % (M, np.mean(bits_s), np.mean(err_s)))
    else:
        for B in B_LIST:
            braw, bent, err = [], [], []
            for L in LAYERS:
                for p in PROJS:
                    name = "model.layers.%d.%s.weight" % (L, p)
                    if name not in kmap: continue
                    r0, r1, r2 = grouped_linear(getw(name), B)
                    braw.append(r0); bent.append(r1); err.append(r2)
            print("  B=%d  bits/wt(raw)=%5.2f  bits/wt(entropy)=%5.2f   rel-err=%.4e"
                  % (B, np.mean(braw), np.mean(bent), np.mean(err)))
    print()
print("read: compare at matched bits/weight. If SCI rel-err <= GROUPED at the same bits, his separation wins.")
