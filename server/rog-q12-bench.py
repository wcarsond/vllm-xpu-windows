# rog-q12-bench.py - q12 on NVIDIA: self-contained, no vLLM needed.
# The question: does the lossless 12-bit format's batch-1 speed win travel
# off Arc? (On two Arc Pro B60s: GEMV 1.21-1.31x vs bf16 F.linear, in-engine
# 7B decode 1.22x, bit-exact.) This runs the same kernels through Triton's
# CUDA backend: round-trip exactness, GEMV B=1 sweep (BK x num_warps - CUDA
# warps are fixed 32 wide, so no subgroup knob), and the small-batch pocket
# shape (B=2..8) to see where this card's free-ride boundary sits.
#
# ROG setup (once):
#   pip install torch --index-url https://download.pytorch.org/whl/cu121
#   pip install triton-windows
# Run (expects rog-gate-tensor.pt beside it; falls back to synthetic):
#   python rog-q12-bench.py
import os, time

import torch
import triton
import triton.language as tl

CHUNK = 1 << 20
CHUNK_SHIFT = 20
DEV = "cuda"


@triton.jit
def _gemv_q12(sm32_ptr, nib32_ptr, lut_ptr, rowptr_ptr, exccol_ptr,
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
        e = tl.load(lut_ptr + ((i >> CHUNK_SHIFT) << 4) + nb)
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
def _gemm_q12_sb(sm32_ptr, nib32_ptr, lut_ptr, rowptr_ptr, exccol_ptr,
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
        e = tl.load(lut_ptr + ((i >> CHUNK_SHIFT) << 4) + nb)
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


def pack_q12(w):
    assert w.dtype == torch.bfloat16
    shape = w.shape
    u = w.reshape(-1).view(torch.int16).to(torch.int32) & 0xFFFF
    n = u.numel()
    pad = (-n) % 32
    if pad:
        u = torch.nn.functional.pad(u, (0, pad))
    exp = (u >> 7) & 0xFF
    sm = ((((u >> 15) & 1) << 7) | (u & 0x7F)).to(torch.uint8)
    idx = torch.empty_like(exp)
    luts, exc = [], []
    for s in range(0, u.numel(), CHUNK):
        e = exp[s:s + CHUNK]
        counts = torch.bincount(e, minlength=256)
        top = counts.sort(descending=True).indices[:16].to(torch.int32)
        lut = torch.zeros(16, dtype=torch.int32, device=u.device)
        lut[: top.numel()] = top
        inv = torch.full((256,), -1, dtype=torch.int32, device=u.device)
        inv[top.long()] = torch.arange(top.numel(), dtype=torch.int32, device=u.device)
        ix = inv[e.long()]
        bad = torch.nonzero(ix < 0).reshape(-1)
        if bad.numel():
            exc.append(bad + s)
            ix[bad] = 0
        idx[s:s + CHUNK] = ix
        luts.append(lut)
    nib = ((idx[0::2] & 0xF) | ((idx[1::2] & 0xF) << 4)).to(torch.uint8)
    gpos = (torch.cat(exc) if exc else
            torch.empty(0, dtype=torch.int64, device=u.device)).to(torch.int64)
    gpos = gpos[gpos < n]
    val = u[gpos].to(torch.int16)
    return sm, nib, torch.stack(luts), gpos, val, n, shape


def unpack_q12(sm, nib, luts, gpos, val, n, shape):
    total = sm.numel()
    idx = torch.empty(total, dtype=torch.int32, device=sm.device)
    nib32 = nib.to(torch.int32)
    idx[0::2] = nib32 & 0xF
    idx[1::2] = nib32 >> 4
    cid = torch.arange(total, dtype=torch.int64, device=sm.device) // CHUNK
    exp = luts[cid, idx.long()]
    sm32 = sm.to(torch.int32)
    u = ((sm32 >> 7) << 15) | (exp << 7) | (sm32 & 0x7F)
    u[gpos] = val.to(torch.int32) & 0xFFFF
    return u.to(torch.int16).view(torch.bfloat16)[:n].reshape(shape)


def csr(sm, luts, gpos, val, M, K, dev):
    rp = torch.zeros(M + 1, dtype=torch.int32, device=dev)
    cols = torch.zeros(1, dtype=torch.int32, device=dev)
    dw = torch.zeros(1, dtype=torch.float32, device=dev)
    if gpos.numel():
        rows = (gpos // K).to(torch.int64)
        o = torch.argsort(rows)
        gs, vs = gpos[o], val[o]
        cols = (gs % K).to(torch.int32)
        rp[1:] = torch.cumsum(torch.bincount(rows, minlength=M), 0).to(torch.int32)
        smv = sm[gs].to(torch.int32)
        lut0 = luts[(gs // CHUNK).long(), 0]
        uu = ((smv >> 7) << 15) | (lut0 << 7) | (smv & 0x7F)
        dw = (vs.view(torch.bfloat16).to(torch.float32)
              - uu.to(torch.int16).view(torch.bfloat16).to(torch.float32)).contiguous()
    return rp, cols, dw


def bench(fn, reps=200):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / reps * 1e3


if __name__ == "__main__":
    print(torch.__version__, torch.cuda.get_device_name(0))
    here = os.path.dirname(os.path.abspath(__file__))
    tp = os.path.join(here, "rog-gate-tensor.pt")
    if os.path.exists(tp):
        w = torch.load(tp, map_location=DEV)
        print("real tensor", tuple(w.shape))
    else:
        torch.manual_seed(0)
        w = (torch.randn(18944, 3584, device=DEV) * 0.02).to(torch.bfloat16)
        print("synthetic tensor (put rog-gate-tensor.pt beside me for real weights)")
    M, K = w.shape
    sm, nib, luts, gpos, val, n, shape = pack_q12(w)
    r = unpack_q12(sm, nib, luts, gpos, val, n, shape)
    exact = bool((w.view(torch.int16) == r.view(torch.int16)).all())
    print(f"round-trip: {'EXACT' if exact else '**FAIL**'}  "
          f"({gpos.numel()} exceptions, {100.0*gpos.numel()/n:.4f}%)")
    sm32, nib32 = sm.view(torch.int32), nib.view(torch.int32)
    lut = luts.reshape(-1).contiguous()
    rp, cols, dw = csr(sm, luts, gpos, val, M, K, DEV)

    x = torch.randn(1, K, device=DEV).to(torch.bfloat16)
    ref = torch.nn.functional.linear(x.float(), w.float())
    tref = bench(lambda: torch.nn.functional.linear(x, w))
    gbs = M * K * 2 / (tref * 1e-3) / 1e9
    print(f"\nB=1  F.linear(cuBLAS bf16): {tref:7.3f} ms ({gbs:.0f} GB/s)")
    best = (0.0, None)
    for BK in (128, 256, 512):
        if K % BK:
            continue
        for nw in (1, 2, 4, 8):
            y = torch.empty(1, M, dtype=torch.bfloat16, device=DEV)
            try:
                t = bench(lambda BK=BK, nw=nw, y=y: _gemv_q12[(M,)](
                    sm32, nib32, lut, rp, cols, dw, x, y, K=K, BK=BK,
                    CHUNK_SHIFT=CHUNK_SHIFT, EXC_CAP=64, num_warps=nw))
            except Exception as ex:
                print(f"  BK={BK} w={nw}: FAIL {str(ex)[:60]}")
                continue
            rel = ((y.float() - ref).abs().max() / ref.abs().max()).item()
            ok = rel < 5e-3
            mark = ""
            if ok and tref / t > best[0]:
                best = (tref / t, (BK, nw))
                mark = " <-"
            print(f"  q12 GEMV BK={BK:3d} w={nw}: {t:7.3f} ms  "
                  f"x{tref/t:4.2f} vs bf16  {'ok' if ok else '**FAIL**'}{mark}")
    print(f"B=1 BEST: x{best[0]:.2f} @ BK,warps {best[1]}  "
          f"(Arc B60 got 1.21-1.31x)")

    print("\nsmall-batch pocket (B=2..8, BN=4):")
    for B in (2, 3, 4, 8):
        xb = torch.randn(B, K, device=DEV).to(torch.bfloat16)
        refb = torch.nn.functional.linear(xb.float(), w.float())
        trefb = bench(lambda: torch.nn.functional.linear(xb, w))
        bb = (0.0, None)
        for BK in (256, 512):
            for nw in (1, 2, 4):
                y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
                try:
                    t = bench(lambda BK=BK, nw=nw, y=y, B=B, xb=xb:
                              _gemm_q12_sb[(M, (B + 3) // 4)](
                                  sm32, nib32, lut, rp, cols, dw, xb, y, B, M,
                                  K=K, BK=BK, BN=4, CHUNK_SHIFT=CHUNK_SHIFT,
                                  EXC_CAP=64, num_warps=nw))
                except Exception:
                    continue
                rel = ((y.float() - refb).abs().max() / refb.abs().max()).item()
                if rel < 5e-3 and trefb / t > bb[0]:
                    bb = (trefb / t, (BK, nw))
        print(f"  B={B}: best x{bb[0]:.2f} @ {bb[1]}  (B60: 0.44-0.56x in-engine)")
    print("\nROG BENCH DONE")
