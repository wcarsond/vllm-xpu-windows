# triton-fused-gemv.input.py - race 1, first lap: the RESIDENT form of the fixed-width codec. A GEMV (batch=1
# decode, the memory-bound case) where W lives in VRAM as the 13-bit packed planes and is unpacked IN-REGISTER
# before the multiply - "Q13": bf16-exact math from a 13/16 footprint. If memory-bound holds, up to ~1.23x per
# token off the weight reads, at ZERO precision cost. Reference kernel has identical structure/accumulation, so
# outputs must match EXACTLY (the reconstructed weights are bit-identical).
#   run:  ..\.venv312\Scripts\python.exe triton-fused-gemv.input.py
import time, numpy as np, torch, triton, triton.language as tl

M = 8192; K = 8192; BK = 512          # W is MxK; K divisible by 8 so planes don't split across rows

@triton.jit
def gemv_ref(w_ptr, x_ptr, y_ptr, K: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BK)
    acc = tl.zeros((BK,), tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + offs
        w = tl.load(w_ptr + row * K + kk).to(tl.float32)
        acc += w * tl.load(x_ptr + kk)
    tl.store(y_ptr + row, tl.sum(acc, axis=0))

@triton.jit
def gemv_packed(sm_ptr, nib_ptr, hi_ptr, lut_ptr, x_ptr, y_ptr, K: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BK)
    acc = tl.zeros((BK,), tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + offs
        i = row * K + kk
        sm = tl.load(sm_ptr + i).to(tl.int32)
        nb = tl.load(nib_ptr + (i >> 1)).to(tl.int32)
        hb = tl.load(hi_ptr + (i >> 3)).to(tl.int32)
        idx = ((nb >> ((i & 1) * 4)) & 0xF) | (((hb >> (i & 7)) & 1) << 4)
        e = tl.load(lut_ptr + idx)
        u = ((sm >> 7) << 15) | (e << 7) | (sm & 0x7F)
        w = u.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        acc += w * tl.load(x_ptr + kk)
    tl.store(y_ptr + row, tl.sum(acc, axis=0))

rng = np.random.default_rng(0)
Wf = rng.normal(0, 0.02, M * K).astype(np.float32)
Wb = torch.from_numpy(Wf).to(torch.bfloat16)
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
sm_d = torch.from_numpy(sm_np).to(dev); nib_d = torch.from_numpy(nib_np).to(dev); hi_d = torch.from_numpy(hi_np).to(dev)
lut_d = torch.from_numpy(lut_np).to(dev)
x_d = torch.randn(K, dtype=torch.float32, device=dev)
y_ref = torch.empty(M, dtype=torch.float32, device=dev)
y_pkd = torch.empty(M, dtype=torch.float32, device=dev)

def ref(): gemv_ref[(M,)](W_d, x_d, y_ref, K=K, BK=BK)
def pkd(): gemv_packed[(M,)](sm_d, nib_d, hi_d, lut_d, x_d, y_pkd, K=K, BK=BK)

print("=== Q13 resident GEMV | W %dx%d | bf16 128 MB vs packed 104 MB ===" % (M, K))
try:
    ref(); pkd(); torch.xpu.synchronize()
    exact = bool((y_ref == y_pkd).all())
    sane = bool(torch.allclose(y_ref, (W_d.to(torch.float32) @ x_d), rtol=1e-2, atol=1e-2))
    def timed(fn, it=50):
        fn(); torch.xpu.synchronize(); t = time.time()
        for _ in range(it): fn()
        torch.xpu.synchronize(); return (time.time() - t) / it
    t_r = timed(ref); t_p = timed(pkd)
    print("outputs: packed == ref bitwise: %s   ref ~ torch matmul: %s" % (exact, sane))
    print("bf16 GEMV:   %.3f ms  (%.0f GB/s weight read)" % (t_r*1e3, M*K*2/t_r/1e9))
    print("packed GEMV: %.3f ms  (%.0f GB/s effective bf16 rate)" % (t_p*1e3, M*K*2/t_p/1e9))
    print("Q13 resident speedup = %.2fx   (ideal if purely memory-bound: 1.23x)" % (t_r/t_p))
except Exception as e:
    print("error:", repr(e)[:300])
