# scan-int4-headroom.input.py - "don't assume on the big ones": measure the LOSSLESS headroom actually left in a
# large int4 checkpoint (Qwen3.6-27B-GPTQ-Int4, the router's big dense). Codes: entropy of the unpacked nibbles
# vs the 4 bits stored (the bell). Scales: exponent entropy vs the fp16 field. Honest split: entropy headroom is
# a TRANSFER/disk win (rANS, variable width); the fixed-width RESIDENT win on an int4 checkpoint is ~only the
# scales plane. Samples every 4th layer and extrapolates.
#   run:  ..\.venv312\Scripts\python.exe scan-int4-headroom.input.py
import glob, os, re
import numpy as np
from safetensors import safe_open

MODEL = r"C:\Users\claude\models-hf\Qwen3.6-27B-GPTQ-Int4"

def H(counts):
    p = counts.astype(np.float64); p = p[p > 0]; p /= p.sum()
    return float(-(p * np.log2(p)).sum())

files = sorted(glob.glob(os.path.join(MODEL, "*.safetensors")))
code_hist = np.zeros(16, np.int64)
exp_hist = np.zeros(64, np.int64)
code_bytes = scale_bytes = other_bytes = 0
sampled = skipped = 0
for f in files:
    with safe_open(f, framework="numpy") as sf:
        for name in sf.keys():
            m = re.search(r"layers\.(\d+)\.", name)
            lay = int(m.group(1)) if m else 0
            sl = sf.get_slice(name)
            nbytes = int(np.prod(sl.get_shape())) * {"I32": 4, "F16": 2, "BF16": 2, "F32": 4}.get(str(sl.get_dtype()), 2)
            if name.endswith("qweight"):
                code_bytes += nbytes
                if lay % 4 == 0:
                    q = sf.get_tensor(name).astype(np.uint32)
                    for i in range(8):
                        code_hist += np.bincount(((q >> (4 * i)) & 0xF).reshape(-1), minlength=16)
                    sampled += 1
                else:
                    skipped += 1
            elif name.endswith("scales"):
                scale_bytes += nbytes
                if lay % 4 == 0:
                    s = np.abs(sf.get_tensor(name).astype(np.float32).reshape(-1))
                    s = s[s > 0]
                    e = np.clip(np.floor(np.log2(s)).astype(np.int32) + 40, 0, 63)
                    exp_hist += np.bincount(e, minlength=64)
            else:
                other_bytes += nbytes

hc = H(code_hist)
he = H(exp_hist)
tot = code_bytes + scale_bytes + other_bytes
print("=== lossless headroom scan: Qwen3.6-27B-GPTQ-Int4 (every 4th layer sampled; %d qweights read) ===" % sampled)
print("checkpoint: %.1f GB total = codes %.1f + scales %.2f + other %.1f GB" %
      (tot/1e9, code_bytes/1e9, scale_bytes/1e9, other_bytes/1e9))
print("codes:  H = %.3f bits of 4 stored  -> entropy (transfer) headroom %.1f%% of the code bytes = %.2f GB" %
      (hc, 100*(4-hc)/4, code_bytes*(4-hc)/4/1e9))
print("scales: exponent H = %.2f bits (fp16 spends ~5+) -> ~%.2f GB savable of %.2f GB" %
      (he, scale_bytes*(5-min(he,5))/16/1e9, scale_bytes/1e9))
print("\nhonest split:")
print("  TRANSFER/disk (rANS, variable width): ~%.1f GB off %.1f GB (%.0f%%) - load/shuttle/spill wins" %
      ((code_bytes*(4-hc)/4 + scale_bytes*0.2)/1e9, tot/1e9, 100*(code_bytes*(4-hc)/4 + scale_bytes*0.2)/tot))
print("  RESIDENT fixed-width: ~%.2f GB (scales plane only; the int4 codes are already dense)" %
      (scale_bytes*0.25/1e9))
