# arc-selectshift.input.py - the ROG's dot-v2 LUT fix, backported to Arc:
# replace the data-dependent LUT gather (which breaks pipelining on both
# vendors) with uniform word loads + register select/shift. Intel variant:
# each chunk's 16 exponent bytes pack into FOUR int32 words (not 2xint64 -
# int64 arithmetic measured as a tax on this backend). A (BK,) block spans
# at most two chunks, so each k-block loads 8 scalar words, then per weight:
# pick chunk (1 select) -> pick word by nb>>2 (2 selects) -> shift (nb&3)*8.
# Benches on real 7B tensors: GEMV B=1 and small-batch B=2..16, gather vs
# select/shift, best config each. Arc reference: sb gather best ~0.44-0.56x
# in-engine; probe said no-lut would be ~0.79x at B=16.
#   run:  ..\.venv312\Scripts\python.exe arc-selectshift.input.py
import glob, time

import torch
import triton
import triton.language as tl
from safetensors import safe_open
import vllm.model_executor.layers.quantization.q13 as q13

DEV = "xpu:0"
CHUNK_SHIFT = q13.CHUNK_SHIFT


@triton.jit
def _gemv_ss(sm32_ptr, nib32_ptr, lut32_ptr, rowptr_ptr, exccol_ptr,
             excdw_ptr, x_ptr, y_ptr, K: tl.constexpr, BK: tl.constexpr,
             CHUNK_SHIFT: tl.constexpr, EXC_CAP: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros((BK,), tl.float32)
    for k0 in range(0, K, BK):
        base = row * K + k0
        i = base + tl.arange(0, BK)
        w4 = tl.load(sm32_ptr + (base >> 2) + tl.arange(0, BK // 4))
        sm = tl.reshape(w4[:, None] >> ((tl.arange(0, 4) * 8)[None, :]), (BK,)) & 0xFF
        w8 = tl.load(nib32_ptr + (base >> 3) + tl.arange(0, BK // 8))
        nb = tl.reshape(w8[:, None] >> ((tl.arange(0, 8) * 4)[None, :]), (BK,)) & 0xF
        c0 = base >> CHUNK_SHIFT
        c1 = (base + BK - 1) >> CHUNK_SHIFT
        a0 = tl.load(lut32_ptr + c0 * 4 + 0)
        a1 = tl.load(lut32_ptr + c0 * 4 + 1)
        a2 = tl.load(lut32_ptr + c0 * 4 + 2)
        a3 = tl.load(lut32_ptr + c0 * 4 + 3)
        b0 = tl.load(lut32_ptr + c1 * 4 + 0)
        b1 = tl.load(lut32_ptr + c1 * 4 + 1)
        b2 = tl.load(lut32_ptr + c1 * 4 + 2)
        b3 = tl.load(lut32_ptr + c1 * 4 + 3)
        inc1 = (i >> CHUNK_SHIFT) > c0
        w0 = tl.where(inc1, b0, a0)
        w1 = tl.where(inc1, b1, a1)
        w2 = tl.where(inc1, b2, a2)
        w3 = tl.where(inc1, b3, a3)
        hiw = tl.where(nb >= 8, w3, w1)
        low = tl.where(nb >= 8, w2, w0)
        word = tl.where((nb & 7) >= 4, hiw, low)
        e = (word >> ((nb & 3) * 8)) & 0xFF
        u = ((sm >> 7) << 15) | (e << 7) | (sm & 0x7F)
        wv = u.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        xv = tl.load(x_ptr + k0 + tl.arange(0, BK)).to(tl.float32)
        acc += wv * xv
    s = tl.sum(acc, axis=0)
    r0 = tl.load(rowptr_ptr + row)
    r1 = tl.load(rowptr_ptr + row + 1)
    for jb in range(r0, r1, EXC_CAP):
        jj = jb + tl.arange(0, EXC_CAP)
        m = jj < r1
        cols = tl.load(exccol_ptr + jj, mask=m, other=0)
        dws = tl.load(excdw_ptr + jj, mask=m, other=0.0)
        xe = tl.load(x_ptr + cols, mask=m, other=0.0).to(tl.float32)
        s += tl.sum(dws * xe, 0)
    tl.store(y_ptr + row, s.to(tl.bfloat16))


@triton.jit
def _gemm_ss_sb(sm32_ptr, nib32_ptr, lut32_ptr, rowptr_ptr, exccol_ptr,
                excdw_ptr, x_ptr, y_ptr, B, M,
                K: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
                CHUNK_SHIFT: tl.constexpr, EXC_CAP: tl.constexpr):
    row = tl.program_id(0)
    bb = tl.program_id(1)
    ob = bb * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), tl.float32)
    ktrue = tl.arange(0, BK) < K
    for k0 in range(0, K, BK):
        base = row * K + k0
        i = base + tl.arange(0, BK)
        w4 = tl.load(sm32_ptr + (base >> 2) + tl.arange(0, BK // 4))
        sm = tl.reshape(w4[:, None] >> ((tl.arange(0, 4) * 8)[None, :]), (BK,)) & 0xFF
        w8 = tl.load(nib32_ptr + (base >> 3) + tl.arange(0, BK // 8))
        nb = tl.reshape(w8[:, None] >> ((tl.arange(0, 8) * 4)[None, :]), (BK,)) & 0xF
        c0 = base >> CHUNK_SHIFT
        c1 = (base + BK - 1) >> CHUNK_SHIFT
        a0 = tl.load(lut32_ptr + c0 * 4 + 0)
        a1 = tl.load(lut32_ptr + c0 * 4 + 1)
        a2 = tl.load(lut32_ptr + c0 * 4 + 2)
        a3 = tl.load(lut32_ptr + c0 * 4 + 3)
        b0 = tl.load(lut32_ptr + c1 * 4 + 0)
        b1 = tl.load(lut32_ptr + c1 * 4 + 1)
        b2 = tl.load(lut32_ptr + c1 * 4 + 2)
        b3 = tl.load(lut32_ptr + c1 * 4 + 3)
        inc1 = (i >> CHUNK_SHIFT) > c0
        w0 = tl.where(inc1, b0, a0)
        w1 = tl.where(inc1, b1, a1)
        w2 = tl.where(inc1, b2, a2)
        w3 = tl.where(inc1, b3, a3)
        hiw = tl.where(nb >= 8, w3, w1)
        low = tl.where(nb >= 8, w2, w0)
        word = tl.where((nb & 7) >= 4, hiw, low)
        e = (word >> ((nb & 3) * 8)) & 0xFF
        u = ((sm >> 7) << 15) | (e << 7) | (sm & 0x7F)
        wv = u.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        for b in tl.static_range(BN):
            ob_b = bb * BN + b
            xb = tl.load(x_ptr + ob_b * K + k0 + tl.arange(0, BK),
                         mask=ktrue & (ob_b < B), other=0.0).to(tl.float32)
            sb = tl.sum(wv * xb, 0)
            acc = tl.where(tl.arange(0, BN) == b, acc + sb, acc)
    r0 = tl.load(rowptr_ptr + row)
    r1 = tl.load(rowptr_ptr + row + 1)
    for jb in range(r0, r1, EXC_CAP):
        jj = jb + tl.arange(0, EXC_CAP)
        m = jj < r1
        cols = tl.load(exccol_ptr + jj, mask=m, other=0)
        dws = tl.load(excdw_ptr + jj, mask=m, other=0.0)
        for b in tl.static_range(BN):
            ob_b = bb * BN + b
            xe = tl.load(x_ptr + ob_b * K + cols, mask=m & (ob_b < B),
                         other=0.0).to(tl.float32)
            sb = tl.sum(dws * xe, 0)
            acc = tl.where(tl.arange(0, BN) == b, acc + sb, acc)
    tl.store(y_ptr + ob * M + row, acc.to(tl.bfloat16), mask=ob < B)


def bench(fn, reps=100):
    for _ in range(5):
        fn()
    torch.xpu.synchronize()
    t0 = time.time()
    for _ in range(reps):
        fn()
    torch.xpu.synchronize()
    return (time.time() - t0) / reps * 1e3


def prep(w):
    sm, nib, luts, gpos, val, n, shape = q13._pack_q12(w)
    M, K = shape
    lut8 = luts.to(torch.int32) & 0xFF  # (n_chunks, 16) exponent bytes
    lut32 = (lut8[:, 0::4] | (lut8[:, 1::4] << 8) | (lut8[:, 2::4] << 16)
             | (lut8[:, 3::4] << 24)).to(torch.int32).reshape(-1).contiguous()
    rp = torch.zeros(M + 1, dtype=torch.int32, device=w.device)
    cols = torch.zeros(1, dtype=torch.int32, device=w.device)
    dw = torch.zeros(1, dtype=torch.float32, device=w.device)
    if gpos.numel():
        rows = (gpos // K).to(torch.int64)
        o = torch.argsort(rows)
        gs, vs = gpos[o], val[o]
        cols = (gs % K).to(torch.int32)
        rp[1:] = torch.cumsum(torch.bincount(rows, minlength=M), 0).to(torch.int32)
        smv = sm[gs].to(torch.int32)
        lut0 = luts[(gs // q13.CHUNK).long(), 0]
        uu = ((smv >> 7) << 15) | (lut0 << 7) | (smv & 0x7F)
        dw = (vs.view(torch.bfloat16).to(torch.float32)
              - uu.to(torch.int16).view(torch.bfloat16).to(torch.float32)).contiguous()
    return (sm.view(torch.int32), nib.view(torch.int32),
            luts.reshape(-1).contiguous(), lut32, rp, cols, dw)


f = sorted(glob.glob(r"C:\Users\claude\models-hf\Qwen2.5-Coder-7B-Instruct\*.safetensors"))
W = {}
want = {"model.layers.1.mlp.gate_proj.weight": "gate",
        "model.layers.0.mlp.down_proj.weight": "down"}
for path in f:
    with safe_open(path, framework="pt") as sf:
        for k in want:
            if k in sf.keys():
                W[want[k]] = sf.get_tensor(k).to(torch.bfloat16).to(DEV)

for name, w in W.items():
    M, K = w.shape
    sm32, nib32, lutflat, lut32, rp, cols, dw = prep(w)
    for B in (1, 2, 3, 4, 8, 16):
        x = torch.randn(B, K, device=DEV).to(torch.bfloat16)
        ref = torch.nn.functional.linear(x.float(), w.float())
        tref = bench(lambda: torch.nn.functional.linear(x, w))
        best = {"gather": (0, None), "selshift": (0, None)}
        for BK in (256, 512):
            for nw in (1, 2):
                for ws in (16, 32):
                    y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
                    if B == 1:
                        runs = {
                            "gather": lambda BK=BK, nw=nw, ws=ws, y=y: q13._gemv_q12[(M,)](
                                sm32, nib32, lutflat, rp, cols, dw, x, y, K=K,
                                BK=BK, CHUNK_SHIFT=CHUNK_SHIFT, EXC_CAP=64,
                                num_warps=nw, warp_size=ws),
                            "selshift": lambda BK=BK, nw=nw, ws=ws, y=y: _gemv_ss[(M,)](
                                sm32, nib32, lut32, rp, cols, dw, x, y, K=K,
                                BK=BK, CHUNK_SHIFT=CHUNK_SHIFT, EXC_CAP=64,
                                num_warps=nw, warp_size=ws),
                        }
                    else:
                        runs = {
                            "gather": lambda BK=BK, nw=nw, ws=ws, y=y, B=B, x=x: q13._gemm_q12_sb[(M, (B + 3) // 4)](
                                sm32, nib32, lutflat, rp, cols, dw, x, y, B, M,
                                K=K, BK=BK, BN=4, CHUNK_SHIFT=CHUNK_SHIFT,
                                EXC_CAP=64, num_warps=nw, warp_size=ws),
                            "selshift": lambda BK=BK, nw=nw, ws=ws, y=y, B=B, x=x: _gemm_ss_sb[(M, (B + 3) // 4)](
                                sm32, nib32, lut32, rp, cols, dw, x, y, B, M,
                                K=K, BK=BK, BN=4, CHUNK_SHIFT=CHUNK_SHIFT,
                                EXC_CAP=64, num_warps=nw, warp_size=ws),
                        }
                    for tag, fn in runs.items():
                        try:
                            t = bench(fn)
                        except Exception:
                            continue
                        rel = ((y.float() - ref).abs().max()
                               / ref.abs().max()).item()
                        if rel < 5e-3 and (best[tag][1] is None or t < best[tag][1]):
                            best[tag] = (tref / t, t)
        g, s = best["gather"][0], best["selshift"][0]
        print(f"{name} B={B:2d}: gather x{g:4.2f}  selshift x{s:4.2f}  "
              f"{'<< WIN' if s > g * 1.03 else ''}", flush=True)
print("SELECTSHIFT DONE")
