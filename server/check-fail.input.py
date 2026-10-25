# check-fail.input.py - what do the depth-sweep FAILs actually mean? Run a FAIL config (BK=512, warps=2) and
# print the max abs/rel difference. ULP-scale -> fp32 accumulation reassociation across schedules (normal; the
# weights are exact). Large -> a real kernel bug. Also re-check the clean config as control.
#   run:  ..\.venv312\Scripts\python.exe check-fail.input.py
import numpy as np, torch, triton, triton.language as tl

M = 8192; K = 8192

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
y_r = torch.empty(M, dtype=torch.float32, device=dev)
y_p = torch.empty(M, dtype=torch.float32, device=dev)

for (BK, W, tag) in [(512, 2, "FAIL config"), (512, 4, "EXACT config (control)"), (2048, 8, "FAIL config")]:
    gemv_ref[(M,)](W_d, x_d, y_r, K=K, BK=BK, num_warps=W)
    gemv_packed2[(M,)](sm32_d, nib32_d, hi32_d, lut_d, x_d, y_p, K=K, BK=BK, num_warps=W)
    torch.xpu.synchronize()
    d = (y_r - y_p).abs()
    rel = (d / y_r.abs().clamp_min(1e-9)).max().item()
    print("BK=%-5d warps=%d  %-24s  bitwise=%-5s  max abs diff=%.3e  max rel=%.3e  (|y| max %.3f)"
          % (BK, W, tag, bool((d == 0).all()), d.max().item(), rel, y_r.abs().max().item()))
print("\nULP-scale rel (~1e-7..1e-5) = fp32 reassociation across schedules, weights exact. Large = real bug.")
