# triton-rans-vec32.input.py - close the gap: int32 state (31-bit fits; avoids slow 64-bit on the B60) + sweep
# BLOCK (lanes/program) and L (frame size - Carson's 128->2048 taper). Verify EXACT each config.
#   run:  ..\.venv312\Scripts\python.exe triton-rans-vec32.input.py
import time, numpy as np, torch, triton, triton.language as tl
from rans import normalize_freqs, rans_encode

SCALE_BITS = 12; M = 1 << SCALE_BITS; RANS_L = 1 << 23
N = 49152

@triton.jit
def k(buf_ptr, rowlen_ptr, out_ptr, freq_ptr, cum_ptr, s2s_ptr, maxlen,
      L: tl.constexpr, BLOCK: tl.constexpr, SCALE_BITS: tl.constexpr, RANS_L: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    base = lane * maxlen
    ptr = tl.load(rowlen_ptr + lane) - 1
    x = tl.zeros((BLOCK,), tl.int32)
    for _ in range(4):
        x = (x << 8) | tl.load(buf_ptr + base + ptr); ptr = ptr - 1
    mask = (1 << SCALE_BITS) - 1
    for i in range(L):
        slot = x & mask
        s = tl.load(s2s_ptr + slot)
        f = tl.load(freq_ptr + s); c = tl.load(cum_ptr + s)
        x = f * (x >> SCALE_BITS) + (slot - c)
        tl.store(out_ptr + lane * L + i, s)
        for _ in range(3):
            need = x < RANS_L
            b = tl.load(buf_ptr + base + tl.maximum(ptr, 0))
            x = tl.where(need, (x << 8) | b, x)
            ptr = ptr - need.to(tl.int32)

def build(L):
    rng = np.random.default_rng(0)
    one = np.clip(rng.normal(8, 2, L).round(), 0, 15).astype(np.uint8)
    counts = np.bincount(one, minlength=256); freq, cum, s2s = normalize_freqs(counts)
    enc = rans_encode(one.tolist(), freq, cum); ln = len(enc)
    buf = np.tile(np.frombuffer(enc, np.uint8), (N, 1))
    dev = "xpu"
    return (torch.from_numpy(buf.reshape(-1).astype(np.int32)).to(dev),
            torch.full((N,), ln, dtype=torch.int32, device=dev),
            torch.empty(N * L, dtype=torch.int32, device=dev),
            torch.from_numpy(freq.astype(np.int32)).to(dev),
            torch.from_numpy(cum.astype(np.int32)).to(dev),
            torch.from_numpy(s2s.astype(np.int32)).to(dev), ln, one)

print("=== int32 rANS decode, BLOCK/frame sweep on B60 (scalar=1.1, vec-int64=6.5 GB/s) ===")
print("  L     BLOCK   T (GB/s)   correct")
for L in (512, 2048):
    buf_t, rowlen_t, out_t, freq_t, cum_t, s2s_t, ln, one = build(L)
    for BLOCK in (128, 256, 512, 1024):
        def launch(): k[(N // BLOCK,)](buf_t, rowlen_t, out_t, freq_t, cum_t, s2s_t, ln,
                                       L=L, BLOCK=BLOCK, SCALE_BITS=SCALE_BITS, RANS_L=RANS_L)
        launch(); torch.xpu.synchronize()
        ok = bool((out_t.cpu().numpy().reshape(N, L) == one[None, :]).all())
        t = time.time()
        for _ in range(15): launch()
        torch.xpu.synchronize(); dt = (time.time() - t) / 15
        print("  %-5d %-6d  %7.1f    %s" % (L, BLOCK, N * L / dt / 1e9, "EXACT" if ok else "FAIL"))
print("\nbest T vs T_min 53 (8 GB/s) / 91 (13.7). int32 should beat int64's 6.5 if 64-bit was the tax.")
