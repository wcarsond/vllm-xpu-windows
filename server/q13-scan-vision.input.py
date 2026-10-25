# q13-scan-vision.input.py - race A: do VISION weights band like LLM weights? Scan SigLIP-base (a real vision
# tower): every float tensor converted to bf16 (the deploy dtype), per-chunk 32-exponent LUTs, EXACT round-trip,
# whole-model ratio. Answers Carson's "tiny-tiny to biggest-big at depth" worry with data. (Activation sparsity on
# real belt frames = the work-side follow-up; this is the weights half.)
#   run:  ..\.venv312\Scripts\python.exe q13-scan-vision.input.py
import glob, os
import numpy as np
import torch
from safetensors import safe_open

MODEL = r"C:\Users\claude\models-hf\siglip-base-patch16-224"
CH = 1 << 20

def pack_chunk(c):
    exp = ((c >> 7) & 0xFF).astype(np.uint8)
    uniq = np.unique(exp)
    if len(uniq) > 32:
        return None, len(uniq)
    lut = np.zeros(32, np.uint16); lut[:len(uniq)] = uniq
    inv = np.zeros(256, np.uint8); inv[uniq] = np.arange(len(uniq), dtype=np.uint8)
    n = c.size; pad = (-n) % 8
    up = np.concatenate([c, np.zeros(pad, np.uint16)]) if pad else c
    sm = (((up >> 15) & 1).astype(np.uint8) << 7) | (up & 0x7F).astype(np.uint8)
    idx = inv[((up >> 7) & 0xFF).astype(np.uint8)]
    nib = ((idx[0::2] & 0xF) | ((idx[1::2] & 0xF) << 4)).astype(np.uint8)
    hi = np.packbits((idx >> 4).astype(np.uint8), bitorder="little")
    i2 = np.empty_like(idx)
    i2[0::2] = nib & 0xF; i2[1::2] = nib >> 4
    i2 = i2 | (np.unpackbits(hi, bitorder="little")[:up.size] << 4)
    rec = ((sm.astype(np.uint16) >> 7) << 15) | (lut[i2].astype(np.uint16) << 7) | (sm.astype(np.uint16) & 0x7F)
    if not (rec[:n] == c).all():
        return None, -1
    return sm.nbytes + nib.nbytes + hi.nbytes + lut.nbytes + 4, len(uniq)

files = sorted(glob.glob(os.path.join(MODEL, "*.safetensors")))
tot_raw = tot_out = 0
n_t = n_chunks = n_fb = n_fail = 0
band_max = 0; bands = []
for f in files:
    with safe_open(f, framework="pt") as sf:
        for name in sf.keys():
            t = sf.get_tensor(name)
            if not t.is_floating_point():
                continue
            tb = t.to(torch.bfloat16)
            u16 = tb.contiguous().view(torch.int16).numpy().reshape(-1).view(np.uint16)
            tot_raw += u16.nbytes; n_t += 1
            for s in range(0, u16.size, CH):
                c = u16[s:s+CH]; n_chunks += 1
                packed, band = pack_chunk(c)
                band_max = max(band_max, band); bands.append(band)
                if packed is None:
                    (n_fail if band == -1 else n_fb)
                    if band == -1: n_fail += 1
                    else: n_fb += 1
                    tot_out += c.nbytes
                else:
                    tot_out += packed

bands = np.array(bands)
print("=== Q13 scan: SigLIP-base vision tower (as bf16) ===")
print("float tensors: %d  chunks: %d  |  band>32 fallbacks: %d  |  failures: %d" % (n_t, n_chunks, n_fb, n_fail))
print("chunk bands: median %d, p95 %d, max %d   (LLM chunks ran ~14-27)" %
      (int(np.median(bands)), int(np.percentile(bands, 95)), band_max))
print("bf16 bytes:   %.3f GB" % (tot_raw / 1e9))
print("packed bytes: %.3f GB" % (tot_out / 1e9))
print("VISION-TOWER ratio r = %.4f   (LLM hit 0.8125 exactly)" % (tot_out / tot_raw))
print("verdict: vision weights %s like LLM weights for Q13." %
      ("band and pack the same" if n_fb == 0 and tot_out / tot_raw < 0.83 else "differ - read the numbers"))
