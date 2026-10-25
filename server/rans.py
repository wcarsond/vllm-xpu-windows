# rans.py - static byte-wise rANS entropy coder (Stage 1 of the codec: CPU-correct, GPU-portable design).
# This replaces zlib in planezip: rANS reaches the entropy floor (pushes the ratio) AND is GPU-decodable (the
# DietGPU engine). Static freq model per plane, 12-bit precision, byte renormalization. Decoder is the piece that
# ports to the B60 (SYCL/Vulkan) in Stage 2; the many-stream parallelism comes later. Here: correctness + ratio.
#   test:  ..\.venv312\Scripts\python.exe rans.py
import zlib
import numpy as np
import torch

SCALE_BITS = 12
M = 1 << SCALE_BITS
RANS_L = 1 << 23            # renorm lower bound (byte renorm)

def normalize_freqs(counts):
    counts = counts.astype(np.int64)
    nz = counts > 0
    freq = np.zeros(256, np.int64)
    # proportional allocation to total M, floor nonzero to 1, fix rounding on the argmax
    scaled = np.floor(counts * M / counts.sum()).astype(np.int64)
    scaled[nz & (scaled == 0)] = 1
    diff = M - scaled.sum()
    scaled[np.argmax(counts)] += diff          # absorb rounding error into the most common symbol
    freq = scaled
    assert freq.sum() == M and (freq[nz] > 0).all()
    cum = np.zeros(257, np.int64); cum[1:] = np.cumsum(freq)
    slot2sym = np.zeros(M, np.uint8)
    for s in range(256):
        if freq[s]: slot2sym[cum[s]:cum[s+1]] = s
    return freq, cum, slot2sym

def rans_encode(symbols, freq, cum):
    out = bytearray(); x = RANS_L
    f = freq; c = cum
    for s in symbols[::-1]:
        fs = f[s]
        x_max = ((RANS_L >> SCALE_BITS) << 8) * fs
        while x >= x_max:
            out.append(x & 0xFF); x >>= 8
        x = ((x // fs) << SCALE_BITS) + (x % fs) + c[s]
    for _ in range(4):
        out.append(x & 0xFF); x >>= 8
    return bytes(out)

def rans_decode(buf, n, freq, cum, slot2sym):
    ptr = len(buf) - 1; x = 0
    for _ in range(4):
        x = (x << 8) | buf[ptr]; ptr -= 1
    out = np.empty(n, np.uint8)
    mask = M - 1
    for i in range(n):
        slot = x & mask; s = slot2sym[slot]; out[i] = s
        x = freq[s] * (x >> SCALE_BITS) + slot - cum[s]
        while x < RANS_L:
            x = (x << 8) | buf[ptr]; ptr -= 1
    return out

def code_plane(sym):                       # -> (compressed_bytes_incl_table, lossless_ok)
    counts = np.bincount(sym, minlength=256)
    freq, cum, slot2sym = normalize_freqs(counts)
    enc = rans_encode(sym.tolist(), freq, cum)
    dec = rans_decode(enc, len(sym), freq, cum, slot2sym)
    ok = bool((dec == sym).all())
    table_bytes = int((counts > 0).sum()) * 2 + 2    # crude freq-table overhead (tiny, amortized)
    return len(enc) + table_bytes, ok

if __name__ == "__main__":
    from transformers import AutoModelForCausalLM
    M_ = r"C:\Users\claude\models-hf\Qwen3-1.7B-bf16"
    model = AutoModelForCausalLM.from_pretrained(M_, dtype=torch.bfloat16)
    W = model.model.layers[0].mlp.gate_proj.weight
    i16 = W.detach().contiguous().view(torch.int16).cpu().numpy().reshape(-1)
    u = i16.view(np.uint16)[:200000]       # slice: ratio + correctness, scalar Python is slow at full size
    sign = np.packbits(((u >> 15) & 1).astype(np.uint8))
    exp  = ((u >> 7) & 0xFF).astype(np.uint8)
    mant = (u & 0x7F).astype(np.uint8)
    n = u.size
    print("=== rANS vs zlib on real bf16 planes (Qwen3-1.7B L0.gate, %d weights) ===" % n)
    print(" plane     rANS bits/wt   zlib bits/wt   entropy floor   lossless?")
    tot_r = tot_z = 0.0
    for name, plane, cnt in [("sign", sign, n), ("exp", exp, n), ("mant", mant, n)]:
        rbytes, ok = code_plane(plane)
        zbytes = len(zlib.compress(plane.tobytes(), 9))
        p = np.bincount(plane, minlength=256).astype(np.float64); p = p[p > 0]; p /= p.sum()
        H = float(-(p * np.log2(p)).sum())           # bits per plane-byte
        rbpw = rbytes * 8 / cnt; zbpw = zbytes * 8 / cnt
        hbpw = H * len(plane) * 8 / cnt / 8          # entropy floor in bits/weight
        tot_r += rbpw; tot_z += zbpw
        print(" %-6s    %8.3f      %8.3f       %8.3f        %s" %
              (name, rbpw, zbpw, hbpw, "EXACT" if ok else "**FAIL**"))
    print(" %-6s    %8.3f      %8.3f" % ("TOTAL", tot_r, tot_z))
    print("\nrANS total should sit at/below zlib and near the entropy floor. This is the engine that ports to the B60.")
