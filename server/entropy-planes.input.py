# entropy-planes.input.py - "sort by occurrence" (Huffman/frequency) headroom on the ALREADY-quantized weights.
# Answers two questions with numbers, not assertions:
#   (1) PRECISION bits: Shannon entropy of the int4 weight codes. H==4.0 => incompressible by frequency coding
#       (nothing to sort, ABAB dead on the mantissa). H<4 => a frequency pass saves (4-H) bits/code.
#   (2) EXPONENT prize: entropy of the per-group scale's order-of-magnitude, vs the 16 bits of F16 we store now.
# No dequant needed - we measure the STORED symbols directly (int4 codes, F16 scales). Shard-robust via header scan.
#   run:  ..\.venv312\Scripts\python.exe entropy-planes.input.py
import glob, os
import numpy as np
from safetensors import safe_open

MODEL = r"C:\Users\claude\models-hf\Qwen3-30B-A3B-GPTQ-Int4"
LAYERS = [0, 20]
PROJS = ["gate_proj", "up_proj", "down_proj"]
EXPERTS = range(0, 16)   # sample; plenty for a 16-bin histogram

shards = sorted(glob.glob(os.path.join(MODEL, "*.safetensors")))
kmap, handles = {}, {}
for s in shards:
    h = safe_open(s, framework="numpy"); handles[s] = h
    for k in h.keys():
        kmap[k] = s

def get(name):
    return handles[kmap[name]].get_tensor(name)

def unpack_rows(q):
    q = q.astype(np.uint32); o = np.empty((q.shape[0] * 8, q.shape[1]), np.uint8)
    for i in range(8): o[i::8] = (q >> (4 * i)) & 0xF
    return o

def H(counts):
    p = counts.astype(np.float64); p = p[p > 0]; p = p / p.sum()
    return float(-(p * np.log2(p)).sum())

code_hist = np.zeros(16, dtype=np.int64)
scale_exps = []
n_tensors = 0
for L in LAYERS:
    for proj in PROJS:
        for e in EXPERTS:
            b = "model.layers.%d.mlp.experts.%d.%s" % (L, e, proj)
            if (b + ".qweight") not in kmap:
                continue
            codes = unpack_rows(get(b + ".qweight"))
            code_hist += np.bincount(codes.reshape(-1), minlength=16)
            s = np.abs(get(b + ".scales").astype(np.float32).reshape(-1))
            s = s[s > 0]
            scale_exps.append(np.floor(np.log2(s)).astype(np.int32))
            n_tensors += 1

print("=== frequency-coding headroom on quantized weights (Qwen3-30B-A3B) ===")
print("sampled %d expert tensors (layers %s x %s x experts %d..%d)\n" %
      (n_tensors, LAYERS, PROJS, EXPERTS.start, EXPERTS.stop - 1))

hc = H(code_hist); tot = code_hist.sum()
print("(1) PRECISION / int4 weight codes:")
print("    histogram (code 0..15):")
for i in range(16):
    bar = "#" * int(60 * code_hist[i] / code_hist.max())
    print("      %2d  %5.2f%%  %s" % (i, 100.0 * code_hist[i] / tot, bar))
print("    Shannon entropy = %.3f bits/code  (stored = 4.000)" % hc)
print("    frequency-coding floor saves %.3f bits/code = %.1f%%  <- ABAB-on-mantissa headroom\n" %
      (4.0 - hc, 100.0 * (4.0 - hc) / 4.0))

allexp = np.concatenate(scale_exps)
ec = np.bincount(allexp - allexp.min()); he = H(ec)
print("(2) EXPONENT / per-group scale order-of-magnitude:")
print("    distinct exponents present: %d  (range %d..%d)" % ((ec > 0).sum(), allexp.min(), allexp.max()))
print("    Shannon entropy = %.3f bits/exponent" % he)
print("    (today that magnitude lives inside a 16-bit F16 scale; frequency-coded it needs ~%.2f bits)\n" % he)
print("note: this is WITHIN-plane frequency coding. The ~97%% CROSS-EXPERT sharing already measured is a")
print("separate axis (delta vs the mean expert) and STACKS on top of these numbers.")
