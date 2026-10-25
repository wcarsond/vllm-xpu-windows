# rog-q12-dot-v4.py - cheaper exception tails for the lossless dot kernel.
# dot-v3's tail pads every row of a tile to 8 slots per pass and loops the
# tile to its worst row (per-row max 154, mean 1.96), so it issues
# BM*8*BN x-gathers per pass for ~2 real exceptions a row. The CSR is
# row-sorted, so a tile's exceptions are one run rp[R0]..rp[R0+BM]. Tails:
#   TAIL 0  none (main plane only - the floor)
#   TAIL 1  dot-v3 per-row walk
#   TAIL 2  flat run: gather x once per exception (EXC, BN), scale by dw,
#           route to rows with a one-hot (BM, EXC) broadcast-sum in fp32
#   TAIL 3  flat run, routed on the tensor cores: dw (fp32) splits exactly
#           into hi+mid+lo bf16, so acc += dot(onehot*hi, x) + mid + lo with
#           exact bf16 products and fp32 accumulation
# Same harness as v3: config sweep per tail, then CUDA-event medians over
# interleaved rounds, error vs fp32 on the real weights.
import importlib.util
import os
import statistics

import torch
import triton
import triton.language as tl

here = os.path.dirname(os.path.abspath(__file__))


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(here, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


q = _load("q12bench", "rog-q12-bench.py")
v2 = _load("q12dot2", "rog-q12-dot-v2.py")
v3 = _load("q12dot3", "rog-q12-dot-v3.py")
DEV = q.DEV
ROUNDS = 9
TAILS = ("none", "per-row", "flat-fma", "flat-dot")


@triton.jit
def _gemm_q12_dot4(sm32_ptr, nib32_ptr, lutp_ptr, rowptr_ptr, exccol_ptr,
                   excdw_ptr, excrow_ptr, dhi_ptr, dmid_ptr, dlo_ptr,
                   tmax_ptr, x_ptr, y_ptr, B, M,
                   K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                   BN: tl.constexpr, CHUNK_SHIFT: tl.constexpr,
                   EXC: tl.constexpr, TAIL: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    nmask = offs_n < B
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        base = rows * K + k0
        w4 = tl.load(sm32_ptr + (base >> 2)[:, None] + tl.arange(0, BK // 4)[None, :])
        sm = tl.reshape(w4[:, :, None] >> (tl.arange(0, 4) * 8)[None, None, :],
                        (BM, BK)) & 0xFF
        w8 = tl.load(nib32_ptr + (base >> 3)[:, None] + tl.arange(0, BK // 8)[None, :])
        nb = tl.reshape(w8[:, :, None] >> (tl.arange(0, 8) * 4)[None, None, :],
                        (BM, BK)) & 0xF
        c0 = (pid_m * BM * K + k0) >> CHUNK_SHIFT
        lo0 = tl.load(lutp_ptr + c0 * 2)
        hi0 = tl.load(lutp_ptr + c0 * 2 + 1)
        lo1 = tl.load(lutp_ptr + c0 * 2 + 2)
        hi1 = tl.load(lutp_ptr + c0 * 2 + 3)
        i = base[:, None] + tl.arange(0, BK)[None, :]
        first = (i >> CHUNK_SHIFT) == c0
        word = tl.where(nb < 8, tl.where(first, lo0, lo1), tl.where(first, hi0, hi1))
        e = ((word >> ((nb & 7) * 8).to(tl.int64)) & 0xFF).to(tl.int32)
        u = ((sm >> 7) << 15) | (e << 7) | (sm & 0x7F)
        wt = u.to(tl.int16).to(tl.bfloat16, bitcast=True)
        xt = tl.load(x_ptr + offs_n[:, None] * K + k0 + tl.arange(0, BK)[None, :],
                     mask=nmask[:, None], other=0.0)
        acc += tl.dot(wt, tl.trans(xt))
    if TAIL == 1:
        r0 = tl.load(rowptr_ptr + rows)
        r1 = tl.load(rowptr_ptr + rows + 1)
        nmax = tl.load(tmax_ptr + pid_m)
        for jb in range(0, nmax, 8):
            jj = r0[:, None] + jb + tl.arange(0, 8)[None, :]
            m = jj < r1[:, None]
            cols = tl.load(exccol_ptr + jj, mask=m, other=0)
            dws = tl.load(excdw_ptr + jj, mask=m, other=0.0)
            xe = tl.load(x_ptr + offs_n[None, None, :] * K + cols[:, :, None],
                         mask=m[:, :, None] & nmask[None, None, :],
                         other=0.0).to(tl.float32)
            acc += tl.sum(dws[:, :, None] * xe, 1)
    if TAIL >= 2:
        e0 = tl.load(rowptr_ptr + pid_m * BM)
        e1 = tl.load(rowptr_ptr + pid_m * BM + BM)
        for jb in range(e0, e1, EXC):
            jj = jb + tl.arange(0, EXC)
            m = jj < e1
            cols = tl.load(exccol_ptr + jj, mask=m, other=0)
            lr = tl.load(excrow_ptr + jj, mask=m, other=-1) - pid_m * BM
            xe = tl.load(x_ptr + offs_n[None, :] * K + cols[:, None],
                         mask=m[:, None] & nmask[None, :], other=0.0)
            oh = tl.arange(0, BM)[:, None] == lr[None, :]
            if TAIL == 2:
                dws = tl.load(excdw_ptr + jj, mask=m, other=0.0)
                prod = dws[:, None] * xe.to(tl.float32)
                acc += tl.sum(tl.where(oh[:, :, None], prod[None, :, :], 0.0), 1)
            else:
                zero = tl.zeros((BM, EXC), tl.bfloat16)
                dh = tl.load(dhi_ptr + jj, mask=m, other=0.0)
                acc = tl.dot(tl.where(oh, dh[None, :], zero), xe, acc)
                dm = tl.load(dmid_ptr + jj, mask=m, other=0.0)
                acc = tl.dot(tl.where(oh, dm[None, :], zero), xe, acc)
                dl = tl.load(dlo_ptr + jj, mask=m, other=0.0)
                acc = tl.dot(tl.where(oh, dl[None, :], zero), xe, acc)
    tl.store(y_ptr + offs_n[None, :] * M + rows[:, None], acc.to(tl.bfloat16),
             mask=nmask[None, :])


def split3(dw):
    hi = dw.to(torch.bfloat16)
    r = dw - hi.float()
    mid = r.to(torch.bfloat16)
    r = r - mid.float()
    lo = r.to(torch.bfloat16)
    resid = r - lo.float()
    return hi, mid, lo, resid


if __name__ == "__main__":
    print(torch.__version__, triton.__version__, torch.cuda.get_device_name(0))
    print("gpu state at start (temp, sm clock, power):", v3.gpu_state())
    w = torch.load(os.path.join(here, "rog-gate-tensor.pt"), map_location=DEV)
    M, K = w.shape
    sm, nib, luts, gpos, val, n, shape = q.pack_q12(w)
    lutp = v2.pack_luts(luts)
    sm32, nib32 = sm.view(torch.int32), nib.view(torch.int32)
    lut = luts.reshape(-1).contiguous()
    rp, cols, dw = q.csr(sm, luts, gpos, val, M, K, DEV)
    excrow = torch.sort(gpos // K).values.to(torch.int32).contiguous()
    assert torch.equal(torch.bincount(excrow.long(), minlength=M).cumsum(0).to(torch.int32),
                       rp[1:]), "excrow does not match the CSR row order"
    dhi, dmid, dlo, resid = split3(dw)
    print(f"dw -> hi+mid+lo bf16 split: {int((resid != 0).sum())} of {dw.numel()} "
          f"leave a residual (max {resid.abs().max().item():.1e})")
    per_row = (rp[1:] - rp[:-1]).long()
    for BM in (16, 32, 64):
        t = per_row.view(-1, BM)
        print(f"  BM={BM}: exceptions per tile mean {t.sum(1).float().mean():.1f} "
              f"max {int(t.sum(1).max())}; per-row-walk slots/real "
              f"{(BM * 8 * ((t.max(1).values + 7) // 8)).sum().item() / per_row.sum().item():.1f}x")
    print(f"  rows with >8 exceptions: {int((per_row > 8).sum())}, >32: {int((per_row > 32).sum())}")
    tmax = {BM: per_row.view(-1, BM).max(1).values.to(torch.int32).contiguous()
            for BM in (16, 32, 64)}

    def dot4(xb, y, B, cfg, tail):
        BM, BK, BN, nw, ns = cfg
        return lambda: _gemm_q12_dot4[(M // BM, triton.cdiv(B, BN))](
            sm32, nib32, lutp, rp, cols, dw, excrow, dhi, dmid, dlo, tmax[BM],
            xb, y, B, M, K=K, BM=BM, BK=BK, BN=BN, CHUNK_SHIFT=q.CHUNK_SHIFT,
            EXC=16, TAIL=tail, num_warps=nw, num_stages=ns)

    configs = [(BM, BK, BN, nw, ns)
               for BM in (16, 32, 64) for BK in (64, 128)
               for BN in (16, 32, 64) for nw in (2, 4) for ns in (2, 3)]
    print(f"\nmedians of {ROUNDS} interleaved CUDA-event rounds; x = cuBLAS / kernel; "
          f"err = max rel err vs fp32 on the real weights; cfg = BM,BK,BN,w,s")
    for B in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64):
        torch.manual_seed(B)
        xb = torch.randn(B, K, device=DEV).to(torch.bfloat16)
        ref = torch.nn.functional.linear(xb.float(), w.float())
        y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
        best = {}
        for tail in range(4):
            for cfg in configs:
                if cfg[2] > max(16, triton.next_power_of_2(B)):
                    continue
                try:
                    t = v3.ev_time(dot4(xb, y, B, cfg, tail), reps=50)
                except Exception as ex:
                    if "shared memory" not in str(ex):
                        print(f"    fail {TAILS[tail]} {cfg}: {str(ex)[:100]}")
                    continue
                ok = tail == 0 or v3.rel_err(y, ref) < 5e-3
                if ok and (tail not in best or t < best[tail][0]):
                    best[tail] = (t, cfg)
        outs = {k: torch.empty_like(y) for k in ("cublas", *range(4))}
        fns = {"cublas": lambda: torch.nn.functional.linear(xb, w, out=outs["cublas"])}
        for tail, (_, cfg) in best.items():
            fns[tail] = dot4(xb, outs[tail], B, cfg, tail)
        times = {k: [] for k in fns}
        for _ in range(ROUNDS):
            for k, fn in fns.items():
                times[k].append(v3.ev_time(fn))
        med = {k: statistics.median(v) for k, v in times.items()}
        tc = med["cublas"]
        line = f"{B:3d} | cuBLAS {tc:.3f} err {v3.rel_err(outs['cublas'], ref):.1e}"
        for tail in range(4):
            if tail not in med:
                line += f" | {TAILS[tail]} none passed"
                continue
            line += f" | {TAILS[tail]} {med[tail]:.3f} x{tc / med[tail]:.2f}"
            if tail:
                line += f" err {v3.rel_err(outs[tail], ref):.1e}"
        print(line)
        print("      cfg: " + "  ".join(f"{TAILS[t]} {best[t][1]}" for t in best)
              + "  | spread: " + " ".join(
                  f"{k if k == 'cublas' else TAILS[k]} "
                  f"{100 * (max(v) - min(v)) / statistics.median(v):.0f}%"
                  for k, v in times.items()))
        if 2 in outs and 3 in outs:
            d = (outs[2].view(torch.int16) != outs[3].view(torch.int16)).sum().item()
            print(f"      flat-fma vs flat-dot outputs differ in {d} of {outs[2].numel()} values")
    print("\ngpu state at end (temp, sm clock, power):", v3.gpu_state())
    print("DOT4 DONE")
