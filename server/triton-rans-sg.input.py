# triton-rans-sg.input.py - the DietGPU revisit: the rANS decode sweeps all
# ran at Triton's defaults (num_warps=4, subgroup 32). The GEMV gained 10-20%
# from warp_size=16 / num_warps=1 (found 2026-10-25), and rANS is exactly the
# lane-twiddly kernel subgroup width should matter for. Sweep BLOCK x
# num_warps x warp_size at RENORM=2 (verified EXACT earlier). Prev best:
# 20.9 GB/s. Targets: 25.9 (host->card spill link, where rANS lost to
# fixed-width) and ~40+ (where rANS r=0.664 beats fixed-width r=0.8125 on the
# spill path, 1.5x vs 1.22x).
#   run:  ..\.venv312\Scripts\python.exe triton-rans-sg.input.py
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

print("=== rANS decode, subgroup/warps sweep | int32 L=512 RENORM=2 (prev best 20.9 @BLOCK64 defaults) ===")
print("  BLOCK  warps  sg   T(GB/s)  correct")
best = (0.0, None)
for BLOCK in (32, 64, 128, 256):
    if N % BLOCK: continue
    for nw in (1, 2, 4):
        for ws in (16, 32):
            def launch(BLOCK=BLOCK, nw=nw, ws=ws):
                k[(N // BLOCK,)](buf_t, rowlen_t, out_t, freq_t, cum_t, s2s_t, ln,
                                 L=L, BLOCK=BLOCK, RENORM=2, SCALE_BITS=SCALE_BITS,
                                 RANS_L=RANS_L, num_warps=nw, warp_size=ws)
            try:
                launch(); torch.xpu.synchronize()
            except Exception as ex:
                print("  %-5d  %-5d  %-3d  FAIL: %s" % (BLOCK, nw, ws, str(ex)[:40]))
                continue
            ok = bool((out_t.cpu().numpy().reshape(N, L) == one[None, :]).all())
            t = time.time()
            for _ in range(15): launch()
            torch.xpu.synchronize(); dt = (time.time() - t) / 15
            T = N * L / dt / 1e9
            mark = ""
            if ok and T > best[0]:
                best = (T, (BLOCK, nw, ws)); mark = " <-"
            print("  %-5d  %-5d  %-3d  %6.1f   %s%s" % (BLOCK, nw, ws, T, "EXACT" if ok else "FAIL", mark))
print("\nbest EXACT T = %.1f GB/s @ BLOCK,warps,sg %s  (prev 20.9; spill link 25.9; rANS beats fixed-width past ~40)" % best)
