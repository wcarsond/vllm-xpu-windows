# q13-pack-model.input.py - pack a REAL model end to end, v2: per-CHUNK exponent LUTs (1M elements each, 64-byte
# LUT amortized to ~0.0005 bits/wt). v1 used per-TENSOR LUTs and embed_tokens + lm_head came in at band 33 - one
# exponent over the 32-entry budget - dragging whole-model r to 0.87 and the 14B headline past the card. Finer
# bounds (the same instrument, smaller gears) absorb any local band; a chunk that still exceeds 32 falls back to
# raw and is counted. Every packed chunk round-trips in numpy and must be EXACT. CPU only.
#   run:  ..\.venv312\Scripts\python.exe q13-pack-model.input.py
import glob, os
import numpy as np
import torch
from safetensors import safe_open

MODEL = r"C:\Users\claude\models-hf\Qwen3-1.7B-bf16"
CH = 1 << 20                                      # elements per chunk (2 MB bf16)

def pack_chunk(c):
    """-> (packed_bytes or None, band). EXACT-verified."""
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
        return None, -1                            # verify failure (should never happen)
    return sm.nbytes + nib.nbytes + hi.nbytes + lut.nbytes + 4, len(uniq)

files = sorted(glob.glob(os.path.join(MODEL, "*.safetensors")))
tot_raw = tot_out = 0
n_t = n_chunks = n_fb = n_fail = 0
band_max = 0
for f in files:
    with safe_open(f, framework="pt") as sf:
        for name in sf.keys():
            t = sf.get_tensor(name)
            if t.dtype != torch.bfloat16:
                b = t.numel() * t.element_size(); tot_raw += b; tot_out += b
                continue
            u16 = t.contiguous().view(torch.int16).numpy().reshape(-1).view(np.uint16)
            tot_raw += u16.nbytes; n_t += 1
            for s in range(0, u16.size, CH):
                c = u16[s:s+CH]; n_chunks += 1
                packed, band = pack_chunk(c)
                band_max = max(band_max, band)
                if packed is None:
                    if band == -1: n_fail += 1
                    else: n_fb += 1
                    tot_out += c.nbytes
                else:
                    tot_out += packed

print("=== Q13 whole-model pack v2: per-chunk LUTs | Qwen3-1.7B bf16, EXACT-verified ===")
print("tensors: %d  chunks: %d  |  band>32 fallback chunks: %d  |  verify FAILURES: %d  |  widest chunk band: %d"
      % (n_t, n_chunks, n_fb, n_fail, band_max))
print("bf16 bytes:   %.3f GB" % (tot_raw / 1e9))
print("packed bytes: %.3f GB" % (tot_out / 1e9))
r = tot_out / tot_raw
print("WHOLE-MODEL ratio r = %.4f   (ideal 0.8125; v1 per-tensor LUTs hit 0.8699)" % r)
print("=> a 28.0 GB bf16 14B packs to %.1f GB  (24 GB card: %s)" %
      (28.0 * r, "FITS" if 28.0 * r < 23.5 else "does not fit"))
