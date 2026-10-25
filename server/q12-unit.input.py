# q12-unit.input.py - unit tests for the Q12 occurrence-sorted format:
# (1) pack/unpack round-trip bitwise on real 7B weights AND on a synthetic
#     wide-band tensor that FORCES exceptions (the real model is 0.015%
#     exceptions, so the side-list path needs deliberate exercise);
# (2) fused GEMV / small-batch / big-batch kernels vs F.linear, on the
#     exception-heavy tensor (CSR correction correctness) and a real one;
# (3) speed: GEMV q12 vs q13 vs F.linear on gate (expect q12 fastest -
#     fewer bytes, fewer unpack ops).
#   run:  ..\.venv312\Scripts\python.exe q12-unit.input.py
import glob, time
import numpy as np
import torch
from safetensors import safe_open
import vllm.model_executor.layers.quantization.q13 as q13

DEV = "xpu:0"

def rt(w, tag):
    sm, nib, luts, gpos, val, n, shape = q13._pack_q12(w)
    r = q13._unpack_q12(sm, nib, luts, gpos, val, n, shape)
    ok = bool((w.view(torch.int16).cpu().numpy() == r.view(torch.int16).cpu().numpy()).all())
    exc = gpos.numel()
    print("%-44s %s  (%d exceptions, %.4f%%)" % (tag, "EXACT" if ok else "**FAIL**",
                                                 exc, 100.0 * exc / max(n, 1)))
    return ok

def csr(w):
    M, K = w.shape
    sm, nib, luts, gpos, val, n, shape = q13._pack_q12(w)
    rows = (gpos // K).to(torch.int64)
    counts = torch.bincount(rows, minlength=M)
    order = torch.argsort(rows)
    gpos_s, val_s = gpos[order], val[order]
    cols = (gpos_s % K).to(torch.int32)
    row_ptr = torch.zeros(M + 1, dtype=torch.int32, device=w.device)
    row_ptr[1:] = torch.cumsum(counts, 0).to(torch.int32)
    smv = sm[gpos_s].to(torch.int32)
    lut0 = luts[(gpos_s // q13.CHUNK).long(), 0]
    u_used = ((smv >> 7) << 15) | (lut0 << 7) | (smv & 0x7F)
    w_used = u_used.to(torch.int16).view(torch.bfloat16).to(torch.float32)
    w_true = val_s.view(torch.bfloat16).to(torch.float32)
    dw = (w_true - w_used).contiguous()
    if cols.numel() == 0:
        cols = torch.zeros(1, dtype=torch.int32, device=w.device)
        dw = torch.zeros(1, dtype=torch.float32, device=w.device)
    return (sm.view(torch.int32), nib.view(torch.int32),
            luts.reshape(-1).contiguous(), row_ptr, cols, dw)

def fused(w, B, tag):
    w = w.to(DEV)
    M, K = w.shape
    args = csr(w)
    x = torch.randn(B, K, device=DEV).to(torch.bfloat16)
    ref = torch.nn.functional.linear(x.to(torch.float32), w.to(torch.float32))
    y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
    BKv = 512 if K % 512 == 0 else 128
    if B == 1:
        q13._gemv_q12[(M,)](*args, x, y, K=K, BK=BKv,
                            CHUNK_SHIFT=q13.CHUNK_SHIFT, EXC_CAP=64,
                            num_warps=1, warp_size=16)
    elif B < 32:
        q13._gemm_q12_sb[(M, (B + 3) // 4)](*args, x, y, B, M, K=K, BK=BKv,
                                            BN=4, CHUNK_SHIFT=q13.CHUNK_SHIFT,
                                            EXC_CAP=64, num_warps=2)
    else:
        q13._gemm_q12[(M, (B + 31) // 32)](*args, x, y, B, M, K=K, BK=128,
                                           BN=32, CHUNK_SHIFT=q13.CHUNK_SHIFT,
                                           EXC_CAP=64, num_warps=2)
    torch.xpu.synchronize()
    md = (y.to(torch.float32) - ref).abs().max().item()
    rel = md / ref.abs().max().clamp_min(1e-9).item()
    ok = rel < 5e-3
    print("%-44s %s  (rel %.2e)" % (tag, "CLOSE" if ok else "**FAIL**", rel))
    return ok

f = sorted(glob.glob(r"C:\Users\claude\models-hf\Qwen2.5-Coder-7B-Instruct\*.safetensors"))
W = {}
for path in f:
    with safe_open(path, framework="pt") as sf:
        for k in ("model.layers.1.mlp.gate_proj.weight",
                  "model.layers.0.mlp.down_proj.weight"):
            if k in sf.keys():
                W[k] = sf.get_tensor(k).to(torch.bfloat16)

# synthetic wide-band tensor: normal bulk + sprinkled huge/tiny outliers
rng = np.random.default_rng(0)
base = rng.normal(0, 0.02, (1024, 3584)).astype(np.float32)
pos = rng.choice(base.size, 4000, replace=False)
base.reshape(-1)[pos[:2000]] *= 1e8    # way above the band
base.reshape(-1)[pos[2000:]] *= 1e-8   # way below it
wide = torch.from_numpy(base).to(torch.bfloat16)

gate = W["model.layers.1.mlp.gate_proj.weight"]  # worst real tensor (0.073%)
down = W["model.layers.0.mlp.down_proj.weight"]

rt(gate.cpu(), "gate L1 (worst real) [cpu rt]")
rt(gate.to(DEV), "gate L1 [xpu rt]")
rt(wide.to(DEV), "synthetic wide-band [xpu rt]")
fused(wide, 1, "wide-band fused GEMV B=1 (exceptions hot)")
fused(wide, 3, "wide-band fused sb GEMM B=3")
fused(wide, 64, "wide-band fused GEMM B=64")
fused(gate, 1, "gate L1 fused GEMV B=1")
fused(down, 5, "down L0 fused sb GEMM B=5")

# speed: GEMV on gate, q12 vs q13 vs F.linear
w = gate.to(DEV)
M, K = w.shape
x = torch.randn(1, K, device=DEV).to(torch.bfloat16)
def bench(fn, reps=200):
    for _ in range(5): fn()
    torch.xpu.synchronize(); t0 = time.time()
    for _ in range(reps): fn()
    torch.xpu.synchronize(); return (time.time() - t0) / reps * 1e3
tref = bench(lambda: torch.nn.functional.linear(x, w))
a12 = csr(w)
y12 = torch.empty(1, M, dtype=torch.bfloat16, device=DEV)
t12 = bench(lambda: q13._gemv_q12[(M,)](*a12, x, y12, K=K, BK=512,
                                        CHUNK_SHIFT=q13.CHUNK_SHIFT, EXC_CAP=64,
                                        num_warps=1, warp_size=16))
sm, nib, hi, luts, n, shape = q13._pack_q13(w)
a13 = (sm.view(torch.int32), nib.view(torch.int32), hi.view(torch.int32),
       luts.reshape(-1).contiguous())
y13 = torch.empty(1, M, dtype=torch.bfloat16, device=DEV)
t13 = bench(lambda: q13._gemv_q13[(M,)](*a13, x, y13, K=K, BK=512,
                                        CHUNK_SHIFT=q13.CHUNK_SHIFT,
                                        num_warps=1, warp_size=16))
print(f"\ngate GEMV: F.linear {tref:.3f} ms | q13 {t13:.3f} ({tref/t13:.2f}x) "
      f"| q12 {t12:.3f} ({tref/t12:.2f}x)")
print("Q12 UNIT DONE")
