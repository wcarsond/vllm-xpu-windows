# confirm-best.input.py - is the depth sweep's best packed point (BK=512, warps=2, 0.256 ms) stable, or a fluke?
# Re-time best-ref (512/w8) and best-packed (512/w2) 3 x 100 iterations, report each repeat and the medians.
#   run:  ..\.venv312\Scripts\python.exe confirm-best.input.py
import time, numpy as np, torch, triton, triton.language as tl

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

def r(): gemv_ref[(M,)](W_d, x_d, y_r, K=K, BK=512, num_warps=8)
def p(): gemv_packed2[(M,)](sm32_d, nib32_d, hi32_d, lut_d, x_d, y_p, K=K, BK=512, num_warps=2)

def timed(fn, it=100):
    fn(); torch.xpu.synchronize(); t = time.time()
    for _ in range(it): fn()
    torch.xpu.synchronize(); return (time.time() - t) / it

print("=== confirm best-vs-best (3 repeats x 100 iters) ===")
trs = []; tps = []
for rep in range(3):
    tr = timed(r); tp = timed(p); trs.append(tr); tps.append(tp)
    print("  rep %d: ref %.3f ms   packed %.3f ms" % (rep + 1, tr*1e3, tp*1e3))
mr = sorted(trs)[1]; mp = sorted(tps)[1]
print("medians: ref %.3f ms (%.0f GB/s)  packed %.3f ms (%.0f GB/s eff)  -> Q13 speedup %.2fx"
      % (mr*1e3, M*K*2/mr/1e9, mp*1e3, M*K*2/mp/1e9, mr/mp))
