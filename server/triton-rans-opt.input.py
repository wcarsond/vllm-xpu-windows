# triton-rans-opt.input.py - trim the renorm loop (<=2 bytes ever needed, not 3) + finer BLOCK sweep around the
# 128 sweet spot. int32 state, L=512. Verify EXACT (if RENORM=2 breaks it, FAIL shows and we keep 3).
#   run:  ..\.venv312\Scripts\python.exe triton-rans-opt.input.py
import time, numpy as np, torch, triton, triton.language as tl
from rans import normalize_freqs, rans_encode

SCALE_BITS = 12; M = 1 << SCALE_BITS; RANS_L = 1 << 23; N = 49152; L = 512

@triton.jit
def k(buf_ptr, rowlen_ptr, out_ptr, freq_ptr, cum_ptr, s2s_ptr, maxlen,
      L: tl.constexpr, BLOCK: tl.constexpr, RENORM: tl.constexpr, SCALE_BITS: tl.constexpr, RANS_L: tl.constexpr):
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
        for _ in range(RENORM):
            need = x < RANS_L
            b = tl.load(buf_ptr + base + tl.maximum(ptr, 0))
            x = tl.where(need, (x << 8) | b, x)
            ptr = ptr - need.to(tl.int32)

rng = np.random.default_rng(0)
one = np.clip(rng.normal(8, 2, L).round(), 0, 15).astype(np.uint8)
counts = np.bincount(one, minlength=256); freq, cum, s2s = normalize_freqs(counts)
enc = rans_encode(one.tolist(), freq, cum); ln = len(enc)
buf = np.tile(np.frombuffer(enc, np.uint8), (N, 1)); dev = "xpu"
buf_t = torch.from_numpy(buf.reshape(-1).astype(np.int32)).to(dev)
rowlen_t = torch.full((N,), ln, dtype=torch.int32, device=dev)
out_t = torch.empty(N * L, dtype=torch.int32, device=dev)
freq_t = torch.from_numpy(freq.astype(np.int32)).to(dev); cum_t = torch.from_numpy(cum.astype(np.int32)).to(dev)
s2s_t = torch.from_numpy(s2s.astype(np.int32)).to(dev)

print("=== renorm-trim + fine BLOCK | int32 L=512 (prev best 16.5 @BLOCK128,RENORM3) ===")
print("  RENORM  BLOCK   T(GB/s)  correct")
best = 0.0
for RENORM in (3, 2):
    for BLOCK in (32, 64, 128, 256, 512):
        if N % BLOCK: continue
        def launch(): k[(N // BLOCK,)](buf_t, rowlen_t, out_t, freq_t, cum_t, s2s_t, ln,
                                       L=L, BLOCK=BLOCK, RENORM=RENORM, SCALE_BITS=SCALE_BITS, RANS_L=RANS_L)
        launch(); torch.xpu.synchronize()
        ok = bool((out_t.cpu().numpy().reshape(N, L) == one[None, :]).all())
        t = time.time()
        for _ in range(15): launch()
        torch.xpu.synchronize(); dt = (time.time() - t) / 15
        T = N * L / dt / 1e9; best = max(best, T) if ok else best
        print("  %-6d  %-6d  %6.1f   %s" % (RENORM, BLOCK, T, "EXACT" if ok else "FAIL"))
print("\nbest EXACT T = %.1f GB/s  (need 53 @8GB/s lossless, 23 @8GB/s lossy-0.31)" % best)
