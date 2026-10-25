# triton-fused-gemm.input.py - race D: Q13 under BATCH. y[M,B] = W[M,K] @ X[K,B], ref and packed with IDENTICAL
# structure (bitwise comparable at matched schedule). Sweep B: the byte-win should pay at small batch (decode,
# memory-bound) and fade toward parity at large batch (prefill, compute-bound). This run maps Q13's paying zone.
#   run:  ..\.venv312\Scripts\python.exe triton-fused-gemm.input.py
import time, numpy as np, torch, triton, triton.language as tl

M = 8192; K = 8192; BK = 256

@triton.jit
def gemm_ref(w_ptr, x_ptr, y_ptr, K: tl.constexpr, B: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0); bb = tl.program_id(1)
    ob = bb * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + tl.arange(0, BK)
        wv = tl.load(w_ptr + row * K + kk).to(tl.float32)
        xt = tl.load(x_ptr + kk[:, None] * B + ob[None, :])
        acc += tl.sum(wv[:, None] * xt, 0)
    tl.store(y_ptr + row * B + ob, acc)

@triton.jit
def gemm_packed(sm32_ptr, nib32_ptr, hi32_ptr, lut_ptr, x_ptr, y_ptr,
                K: tl.constexpr, B: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0); bb = tl.program_id(1)
    ob = bb * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), tl.float32)
    for k0 in range(0, K, BK):
        base = row * K + k0
        w4 = tl.load(sm32_ptr + (base >> 2) + tl.arange(0, BK // 4))
        sm = tl.reshape(w4[:, None] >> ((tl.arange(0, 4) * 8)[None, :]), (BK,)) & 0xFF
        w8 = tl.load(nib32_ptr + (base >> 3) + tl.arange(0, BK // 8))
        nb = tl.reshape(w8[:, None] >> ((tl.arange(0, 8) * 4)[None, :]), (BK,)) & 0xF
        w32 = tl.load(hi32_ptr + (base >> 5) + tl.arange(0, BK // 32))
        hb = tl.reshape(w32[:, None] >> (tl.arange(0, 32)[None, :]), (BK,)) & 1
        e = tl.load(lut_ptr + (nb | (hb << 4)))
        u = ((sm >> 7) << 15) | (e << 7) | (sm & 0x7F)
        wv = u.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        xt = tl.load(x_ptr + (k0 + tl.arange(0, BK))[:, None] * B + ob[None, :])
        acc += tl.sum(wv[:, None] * xt, 0)
    tl.store(y_ptr + row * B + ob, acc)

rng = np.random.default_rng(0)
Wb = torch.from_numpy(rng.normal(0, 0.02, M * K).astype(np.float32)).to(torch.bfloat16)
u16 = Wb.view(torch.int16).numpy().view(np.uint16)
exp = ((u16 >> 7) & 0xFF).astype(np.uint8); uniq = np.unique(exp)
lut_np = np.zeros(32, np.int32); lut_np[:len(uniq)] = uniq
inv = np.zeros(256, np.uint8); inv[uniq] = np.arange(len(uniq), dtype=np.uint8)
sm_np = (((u16 >> 15) & 1).astype(np.uint8) << 7) | (u16 & 0x7F).astype(np.uint8)
idx_np = inv[exp]
nib_np = ((idx_np[0::2] & 0xF) | ((idx_np[1::2] & 0xF) << 4)).astype(np.uint8)
hi_np = np.packbits((idx_np >> 4).astype(np.uint8), bitorder="little")

dev = "xpu:0"
W_d = Wb.reshape(M, K).to(dev)
sm32_d = torch.from_numpy(sm_np.view(np.int32)).to(dev)
nib32_d = torch.from_numpy(nib_np.view(np.int32)).to(dev)
hi32_d = torch.from_numpy(hi_np.view(np.int32)).to(dev)
lut_d = torch.from_numpy(lut_np).to(dev)

def timed(fn, it=30):
    fn(); torch.xpu.synchronize(); t = time.time()
    for _ in range(it): fn()
    torch.xpu.synchronize(); return (time.time() - t) / it

print("=== race D: Q13 under batch | M=K=8192, BK=%d ===" % BK)
print("   B     BN    ref ms   packed ms   speedup   exact")
for B in (1, 8, 64, 256):
    BN = min(B, 32)
    x_d = torch.randn(K * B, dtype=torch.float32, device=dev)
    y_r = torch.empty(M * B, dtype=torch.float32, device=dev)
    y_p = torch.empty(M * B, dtype=torch.float32, device=dev)
    grid = (M, B // BN)
    def r(): gemm_ref[grid](W_d, x_d, y_r, K=K, B=B, BK=BK, BN=BN, num_warps=2)
    def p(): gemm_packed[grid](sm32_d, nib32_d, hi32_d, lut_d, x_d, y_p, K=K, B=B, BK=BK, BN=BN, num_warps=2)
    try:
        tr = timed(r); tp = timed(p)
        ok = bool((y_r == y_p).all())
        print("  %4d   %3d   %6.3f   %7.3f    %5.2fx    %s" % (B, BN, tr*1e3, tp*1e3, tr/tp, "EXACT" if ok else "ulp"))
    except Exception as e:
        print("  %4d   error: %s" % (B, repr(e)[:90]))
print("\nexpectation: ~1.08x at B=1 fading toward 1.00x as compute dominates - the map of where Q13 pays.")
