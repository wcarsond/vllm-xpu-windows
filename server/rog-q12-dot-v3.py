# rog-q12-dot-v3.py - lossless tensor-core q12, timed with CUDA events.
# dot-v2 (gather-free LUT) beat bf16 to B=16 but on the main plane only.
# v3 bolts the CSR exception tail onto it: after the k-loop each tile walks
# its rows' exceptions EXC_CAP at a time, gathers x[n, col] as a
# (BM, EXC_CAP, BN) block and adds dw * x, so the output now covers every
# weight. Checked against the real weights in fp32. Timing moves from
# time.time() to CUDA events, and the final numbers are medians over
# interleaved rounds (cuBLAS, lossless anchor, dot3 main-only, dot3 full) so
# drift hits every column equally.
import importlib.util
import os
import statistics
import subprocess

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
DEV = q.DEV
ROUNDS = 9


@triton.jit
def _gemm_q12_dot3(sm32_ptr, nib32_ptr, lutp_ptr, rowptr_ptr, exccol_ptr,
                   excdw_ptr, tmax_ptr, x_ptr, y_ptr, B, M,
                   K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                   BN: tl.constexpr, CHUNK_SHIFT: tl.constexpr,
                   EXC_CAP: tl.constexpr, HAS_EXC: tl.constexpr):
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
    if HAS_EXC:
        r0 = tl.load(rowptr_ptr + rows)
        r1 = tl.load(rowptr_ptr + rows + 1)
        nmax = tl.load(tmax_ptr + pid_m)
        for jb in range(0, nmax, EXC_CAP):
            jj = r0[:, None] + jb + tl.arange(0, EXC_CAP)[None, :]
            m = jj < r1[:, None]
            cols = tl.load(exccol_ptr + jj, mask=m, other=0)
            dws = tl.load(excdw_ptr + jj, mask=m, other=0.0)
            xe = tl.load(x_ptr + offs_n[None, None, :] * K + cols[:, :, None],
                         mask=m[:, :, None] & nmask[None, None, :],
                         other=0.0).to(tl.float32)
            acc += tl.sum(dws[:, :, None] * xe, 1)
    tl.store(y_ptr + offs_n[None, :] * M + rows[:, None], acc.to(tl.bfloat16),
             mask=nmask[None, :])


def ev_time(fn, reps=100):
    for _ in range(5):
        fn()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


def gpu_state():
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw",
         "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()


def rel_err(y, ref):
    return ((y.float() - ref).abs().max() / ref.abs().max()).item()


if __name__ == "__main__":
    print(torch.__version__, triton.__version__, torch.cuda.get_device_name(0))
    print("gpu state at start (temp, sm clock, power):", gpu_state())
    w = torch.load(os.path.join(here, "rog-gate-tensor.pt"), map_location=DEV)
    M, K = w.shape
    sm, nib, luts, gpos, val, n, shape = q.pack_q12(w)
    lutp = v2.pack_luts(luts)
    sm32, nib32 = sm.view(torch.int32), nib.view(torch.int32)
    lut = luts.reshape(-1).contiguous()
    rp, cols, dw = q.csr(sm, luts, gpos, val, M, K, DEV)
    per_row = (rp[1:] - rp[:-1]).long()
    print(f"real tensor {(M, K)}, {gpos.numel()} exceptions; per row: "
          f"mean {per_row.float().mean():.2f}, max {int(per_row.max())}, "
          f"rows with none {int((per_row == 0).sum())}")
    # dw = true - main is rounded to fp32; count where main + dw != true
    wm = v2.unpack_main(sm, nib, luts, n, shape).reshape(-1)
    o = torch.argsort(gpos // K)
    gs = gpos[o]
    recon = wm[gs].float() + dw
    true = w.reshape(-1)[gs].float()
    print(f"exceptions where main + dw != true weight in fp32: "
          f"{int((recon != true).sum())} of {gs.numel()} "
          f"(max |diff| {(recon - true).abs().max().item():.3e})")
    tmax = {BM: per_row.view(-1, BM).max(1).values.to(torch.int32).contiguous()
            for BM in (16, 32, 64)}

    def dot3(xb, y, B, cfg, has_exc):
        BM, BK, BN, nw, ns = cfg
        return lambda: _gemm_q12_dot3[(M // BM, triton.cdiv(B, BN))](
            sm32, nib32, lutp, rp, cols, dw, tmax[BM], xb, y, B, M, K=K,
            BM=BM, BK=BK, BN=BN, CHUNK_SHIFT=q.CHUNK_SHIFT, EXC_CAP=8,
            HAS_EXC=has_exc, num_warps=nw, num_stages=ns)

    def anchor(xb, y, B):
        if B == 1:
            return "gemv", lambda: q._gemv_q12[(M,)](
                sm32, nib32, lut, rp, cols, dw, xb, y, K=K, BK=512,
                CHUNK_SHIFT=q.CHUNK_SHIFT, EXC_CAP=64, num_warps=1)
        BNs = 4 if B <= 4 else 8
        return f"sb{BNs}", lambda: q._gemm_q12_sb[(M, triton.cdiv(B, BNs))](
            sm32, nib32, lut, rp, cols, dw, xb, y, B, M, K=K, BK=512, BN=BNs,
            CHUNK_SHIFT=q.CHUNK_SHIFT, EXC_CAP=64, num_warps=1)

    configs = [(BM, BK, BN, nw, ns)
               for BM in (16, 32, 64) for BK in (64, 128)
               for BN in (16, 32, 64) for nw in (2, 4) for ns in (2, 3)]
    print(f"\nmedians of {ROUNDS} interleaved CUDA-event rounds; x = cuBLAS / kernel; "
          f"err = max rel err vs fp32 on the real weights")
    print("  B | cuBLAS ms err    | anchor       ms     x   err    | "
          "dot3 main ms  x   | dot3 lossless ms  x    err    GB/s | BM  BK BN w s")
    for B in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64):
        torch.manual_seed(B)
        xb = torch.randn(B, K, device=DEV).to(torch.bfloat16)
        ref = torch.nn.functional.linear(xb.float(), w.float())
        y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
        best = None
        for cfg in configs:
            if cfg[2] > max(16, triton.next_power_of_2(B)):
                continue
            try:
                t = ev_time(dot3(xb, y, B, cfg, True), reps=50)
            except Exception as ex:
                if "shared memory" not in str(ex):
                    print(f"    fail {cfg}: {str(ex)[:100]}")
                continue
            if rel_err(y, ref) < 5e-3 and (best is None or t < best[0]):
                best = (t, cfg)
        cfg = best[1]
        y_ref, y_anc = torch.empty_like(y), torch.empty_like(y)
        y_main, y_full = torch.empty_like(y), torch.empty_like(y)
        aname, afn = anchor(xb, y_anc, B)
        fns = {"cublas": lambda: torch.nn.functional.linear(xb, w, out=y_ref),
               "anchor": afn,
               "main": dot3(xb, y_main, B, cfg, False),
               "full": dot3(xb, y_full, B, cfg, True)}
        times = {k: [] for k in fns}
        for _ in range(ROUNDS):
            for k, fn in fns.items():
                times[k].append(ev_time(fn))
        med = {k: statistics.median(v) for k, v in times.items()}
        tc = med["cublas"]
        BM, BK, BN, nw, ns = cfg
        gbs = M * K * 1.5 * triton.cdiv(B, BN) / (med["full"] * 1e-3) / 1e9
        print(f"{B:3d} | {tc:6.3f} {rel_err(y_ref, ref):.1e} | "
              f"{aname:5s} {med['anchor']:6.3f} x{tc / med['anchor']:4.2f} "
              f"{rel_err(y_anc, ref):.1e} | {med['main']:6.3f} x{tc / med['main']:4.2f} | "
              f"{med['full']:6.3f} x{tc / med['full']:4.2f} {rel_err(y_full, ref):.1e} "
              f"{gbs:4.0f} | {BM:2d} {BK:3d} {BN:2d} {nw} {ns}")
        spread = {k: (max(v) - min(v)) / statistics.median(v) for k, v in times.items()}
        print(f"      round spread (max-min)/median: "
              + "  ".join(f"{k} {100 * s:.0f}%" for k, s in spread.items()))
    print("\ngpu state at end (temp, sm clock, power):", gpu_state())
    print("DOT3 DONE")
