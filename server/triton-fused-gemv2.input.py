# triton-fused-gemv2.input.py - race 1, lap 2: WORD-PACKED Q13 GEMV. Lap 1 was bitwise-exact but 0.64x because
# every lane fetched its own plane bytes (nibble byte 2x, bitmap byte 8x redundant). Here each plane is loaded as
# contiguous int32 WORDS - every byte once, coalesced - and unpacked in registers via 2D broadcast shifts
# (Marlin's trick, Triton spelling). Win condition: beat the bf16 ref (458 GB/s = roofline); ideal 1.23x.
#   run:  ..\.venv312\Scripts\python.exe triton-fused-gemv2.input.py
import time, numpy as np, torch, triton, triton.language as tl

M = 8192; K = 8192; BK = 512          # base offsets stay 32-aligned: K, BK multiples of 32

@triton.jit
def gemv_ref(w_ptr, x_ptr, y_ptr, K: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BK)
    acc = tl.zeros((BK,), tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + offs
        acc += tl.load(w_ptr + row * K + kk).to(tl.float32) * tl.load(x_ptr + kk)
    tl.store(y_ptr + row, tl.sum(acc, axis=0))

@triton.jit
def gemv_packed2(sm32_ptr, nib32_ptr, hi32_ptr, lut_ptr, x_ptr, y_ptr, K: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros((BK,), tl.float32)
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
        acc += wv * tl.load(x_ptr + k0 + tl.arange(0, BK))
    tl.store(y_ptr + row, tl.sum(acc, axis=0))

rng = np.random.default_rng(0)
Wb = torch.from_numpy(rng.normal(0, 0.02, M * K).astype(np.float32)).to(torch.bfloat16)
u16 = Wb.view(torch.int16).numpy().view(np.uint16)
exp = ((u16 >> 7) & 0xFF).astype(np.uint8); uniq = np.unique(exp)
assert len(uniq) <= 32, len(uniq)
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
x_d = torch.randn(K, dtype=torch.float32, device=dev)
y_ref = torch.empty(M, dtype=torch.float32, device=dev)
y_pkd = torch.empty(M, dtype=torch.float32, device=dev)

def ref(): gemv_ref[(M,)](W_d, x_d, y_ref, K=K, BK=BK)
def pkd(): gemv_packed2[(M,)](sm32_d, nib32_d, hi32_d, lut_d, x_d, y_pkd, K=K, BK=BK)

print("=== Q13 resident GEMV, lap 2 (word-packed loads) | lap 1 was 0.64x ===")
try:
    ref(); pkd(); torch.xpu.synchronize()
    exact = bool((y_ref == y_pkd).all())
    def timed(fn, it=50):
        fn(); torch.xpu.synchronize(); t = time.time()
        for _ in range(it): fn()
        torch.xpu.synchronize(); return (time.time() - t) / it
    t_r = timed(ref); t_p = timed(pkd)
    print("packed == ref bitwise: %s" % exact)
    print("bf16 GEMV:   %.3f ms  (%.0f GB/s)" % (t_r*1e3, M*K*2/t_r/1e9))
    print("packed GEMV: %.3f ms  (%.0f GB/s effective)" % (t_p*1e3, M*K*2/t_p/1e9))
    print("Q13 lap-2 speedup = %.2fx   (lap 1: 0.64x; ideal 1.23x)" % (t_r/t_p))
except Exception as e:
    print("error:", repr(e)[:300])
