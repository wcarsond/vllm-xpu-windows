# planezip.py - lossless plane-split weight compressor (Carson's sci-notation idea, lossless regime = where it
# won). Splits bf16 into sign / exponent / mantissa planes (each homogeneous, compresses on its own terms) and
# entropy-codes each. This is the cross-card / SSD transfer codec (DietGPU-shaped). Python reference first:
# correctness + ratio. GPU decode kernel (B60 SYCL/Vulkan) is the later port.
#   test:  ..\.venv312\Scripts\python.exe planezip.py
import struct, zlib, lzma
import numpy as np
import torch

MAGIC = b"PZ01"

def _u16(W):                                   # bf16 tensor -> uint16 bit-image (numpy)
    i16 = W.detach().contiguous().view(torch.int16).cpu().numpy()
    return i16.view(np.uint16)

def split_planes(u16):
    sign = ((u16 >> 15) & 1).astype(np.uint8)
    exp  = ((u16 >> 7) & 0xFF).astype(np.uint8)
    mant = (u16 & 0x7F).astype(np.uint8)
    return sign, exp, mant

def join_planes(sign, exp, mant):
    return ((sign.astype(np.uint16) << 15) | (exp.astype(np.uint16) << 7) | mant.astype(np.uint16))

def _enc(b, codec):
    return zlib.compress(b, 9) if codec == "zlib" else lzma.compress(b, preset=6)
def _dec(b, codec):
    return zlib.decompress(b) if codec == "zlib" else lzma.decompress(b)

def compress(W, codec="zlib"):
    """bf16 tensor -> self-contained compressed bytes (lossless)."""
    u = _u16(W); n = u.size
    sign, exp, mant = split_planes(u)
    cs = _enc(np.packbits(sign).tobytes(), codec)
    ce = _enc(exp.tobytes(), codec)
    cm = _enc(mant.tobytes(), codec)
    cid = 0 if codec == "zlib" else 1
    head = MAGIC + struct.pack("<BQ III", cid, n, len(cs), len(ce), len(cm))
    return head + cs + ce + cm

def decompress(blob):
    """compressed bytes -> uint16 bit-image (then view as bf16 to restore the tensor)."""
    assert blob[:4] == MAGIC
    cid, n, ls, le, lm = struct.unpack_from("<BQ III", blob, 4)
    codec = "zlib" if cid == 0 else "lzma"
    off = 4 + struct.calcsize("<BQ III")
    cs, ce, cm = blob[off:off+ls], blob[off+ls:off+ls+le], blob[off+ls+le:off+ls+le+lm]
    sign = np.unpackbits(np.frombuffer(_dec(cs, codec), np.uint8))[:n]
    exp  = np.frombuffer(_dec(ce, codec), np.uint8)
    mant = np.frombuffer(_dec(cm, codec), np.uint8)
    return join_planes(sign, exp, mant)

if __name__ == "__main__":
    from transformers import AutoModelForCausalLM
    M = r"C:\Users\claude\models-hf\Qwen3-1.7B-bf16"
    model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16)
    tensors = [
        ("L0.gate", model.model.layers[0].mlp.gate_proj.weight),
        ("L14.down", model.model.layers[14].mlp.down_proj.weight),
        ("L0.q", model.model.layers[0].self_attn.q_proj.weight),
    ]
    print("=== planezip lossless weight codec | bf16=16.00 bits/wt baseline ===")
    print(" tensor      n(M)   zlib-raw   zlib-split   lzma-split   plane-split-gain   lossless?")
    for name, W in tensors:
        u = _u16(W); n = u.size
        raw_zlib = len(zlib.compress(u.tobytes(), 9)) * 8 / n
        bz = compress(W, "zlib"); bl = compress(W, "lzma")
        bz_bpw = len(bz) * 8 / n; bl_bpw = len(bl) * 8 / n
        uf = u.reshape(-1)
        ok = bool((decompress(bz) == uf).all() and (decompress(bl) == uf).all())
        print(" %-10s %5.1f   %6.2f     %6.2f       %6.2f       %+5.1f%% vs zlib-raw   %s"
              % (name, n/1e6, raw_zlib, bz_bpw, bl_bpw,
                 100*(bz_bpw-raw_zlib)/raw_zlib, "EXACT" if ok else "**FAIL**"))
    print("\nbits/wt lower = smaller. plane-split-gain = does separating sign/exp/mant beat zlib on the raw bytes?")
    print("this is the transfer codec (SSD->VRAM, card->card); lossless so it shrinks bytes-on-the-wire, not resident.")
