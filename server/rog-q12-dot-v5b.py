# rog-q12-dot-v5b.py - does skipping empty slots rescue the in-tile patch?
# dot-v5 patched exceptions into the weight tile but lost to v4's tail: every
# weight paid a compare + select per slot even in the ~45% of blocks with no
# exception, and clustered exceptions still overflowed to the tail. v5b wraps
# each slot's compare + select in a block-uniform branch (skip when the slot
# is empty; slots fill in order, so an empty slot also ends the block's list).
# Quick read at B = 4, 8, 16 against v4 flat-dot and v5, CAP 1 and 2.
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
v4 = _load("q12dot4", "rog-q12-dot-v4.py")
v5 = _load("q12dot5", "rog-q12-dot-v5.py")
DEV = q.DEV
ROUNDS = 9


@triton.jit
def _gemm_q12_dot5b(sm32_ptr, nib32_ptr, lutp_ptr, rec_ptr, rowptr_ptr, exccol_ptr,
                    excrow_ptr, dhi_ptr, dmid_ptr, dlo_ptr, x_ptr, y_ptr, B, M,
                    K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                    BN: tl.constexpr, CHUNK_SHIFT: tl.constexpr, CAP: tl.constexpr,
                    EXC: tl.constexpr, HAS_RESID: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    nmask = offs_n < B
    lid = tl.arange(0, BM)[:, None] * BK + tl.arange(0, BK)[None, :] + 1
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
        slot0 = (pid_m * (K // BK) + k0 // BK) * CAP
        for s in tl.static_range(CAP):
            rec = tl.load(rec_ptr + slot0 + s)
            if rec != 0:
                u = tl.where(lid == (rec >> 16), rec & 0xFFFF, u)
        wt = u.to(tl.int16).to(tl.bfloat16, bitcast=True)
        xt = tl.load(x_ptr + offs_n[:, None] * K + k0 + tl.arange(0, BK)[None, :],
                     mask=nmask[:, None], other=0.0)
        acc += tl.dot(wt, tl.trans(xt))
    if HAS_RESID:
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
            zero = tl.zeros((BM, EXC), tl.bfloat16)
            dh = tl.load(dhi_ptr + jj, mask=m, other=0.0)
            acc = tl.dot(tl.where(oh, dh[None, :], zero), xe, acc)
            dm = tl.load(dmid_ptr + jj, mask=m, other=0.0)
            acc = tl.dot(tl.where(oh, dm[None, :], zero), xe, acc)
            dl = tl.load(dlo_ptr + jj, mask=m, other=0.0)
            acc = tl.dot(tl.where(oh, dl[None, :], zero), xe, acc)
    tl.store(y_ptr + offs_n[None, :] * M + rows[:, None], acc.to(tl.bfloat16),
             mask=nmask[None, :])


if __name__ == "__main__":
    print(torch.__version__, triton.__version__, torch.cuda.get_device_name(0))
    w = torch.load(os.path.join(here, "rog-gate-tensor.pt"), map_location=DEV)
    M, K = w.shape
    sm, nib, luts, gpos, val, n, shape = q.pack_q12(w)
    lutp = v2.pack_luts(luts)
    wm = v2.unpack_main(sm, nib, luts, n, shape)
    sm32, nib32 = sm.view(torch.int32), nib.view(torch.int32)
    rp, cols, dw = q.csr(sm, luts, gpos, val, M, K, DEV)
    excrow = torch.sort(gpos // K).values.to(torch.int32).contiguous()
    dhi, dmid, dlo, _ = v4.split3(dw)
    tmax = {16: (rp[1:] - rp[:-1]).view(-1, 16).max(1).values.to(torch.int32).contiguous()}
    slots = {cap: v5.build_slots(w, wm, gpos, M, K, 16, 128, cap) for cap in (1, 2, 13)}

    def run(kernel, xb, y, B, cap, nw, ns):
        s = slots[cap]
        return lambda: kernel[(M // 16, triton.cdiv(B, 16))](
            sm32, nib32, lutp, s["rec"], s["rp"], s["cols"], s["rows"], s["dhi"],
            s["dmid"], s["dlo"], xb, y, B, M, K=K, BM=16, BK=128, BN=16,
            CHUNK_SHIFT=q.CHUNK_SHIFT, CAP=cap, EXC=16, HAS_RESID=s["n_res"] > 0,
            num_warps=nw, num_stages=ns)

    xb = torch.randn(8, K, device=DEV).to(torch.bfloat16)
    ya, yb = (torch.empty(8, M, dtype=torch.bfloat16, device=DEV) for _ in range(2))
    run(_gemm_q12_dot5b, xb, ya, 8, 13, 2, 2)()
    run(v5._gemm_q12_dot5, xb, yb, 8, 13, 2, 2)()
    torch.cuda.synchronize()
    print(f"v5b vs v5 at CAP=13 (no tail): "
          f"{int((ya.view(torch.int16) != yb.view(torch.int16)).sum())} outputs differ")

    print(f"\nBM=16 BK=128 BN=16; best of w(2,4) x s(2,3); medians of {ROUNDS} interleaved rounds")
    for B in (4, 8, 16):
        torch.manual_seed(B)
        xb = torch.randn(B, K, device=DEV).to(torch.bfloat16)
        ref = torch.nn.functional.linear(xb.float(), w.float())
        y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
        makers = {
            "v4 flat-dot": lambda y, nw, ns: (lambda: v4._gemm_q12_dot4[(M // 16, triton.cdiv(B, 16))](
                sm32, nib32, lutp, rp, cols, dw, excrow, dhi, dmid, dlo, tmax[16], xb, y, B, M,
                K=K, BM=16, BK=128, BN=16, CHUNK_SHIFT=q.CHUNK_SHIFT, EXC=16, TAIL=3,
                num_warps=nw, num_stages=ns)),
            "v5 cap1": lambda y, nw, ns: run(v5._gemm_q12_dot5, xb, y, B, 1, nw, ns),
            "v5b cap1": lambda y, nw, ns: run(_gemm_q12_dot5b, xb, y, B, 1, nw, ns),
            "v5b cap2": lambda y, nw, ns: run(_gemm_q12_dot5b, xb, y, B, 2, nw, ns),
        }
        best = {}
        for name, mk in makers.items():
            for nw in (2, 4):
                for ns in (2, 3):
                    t = v3.ev_time(mk(y, nw, ns), reps=50)
                    if v3.rel_err(y, ref) < 5e-3 and (name not in best or t < best[name][0]):
                        best[name] = (t, nw, ns)
        outs = {k: torch.empty_like(y) for k in ["cublas", *best]}
        fns = {"cublas": lambda: torch.nn.functional.linear(xb, w, out=outs["cublas"])}
        for name, (_, nw, ns) in best.items():
            fns[name] = makers[name](outs[name], nw, ns)
        times = {k: [] for k in fns}
        for _ in range(ROUNDS):
            for k, fn in fns.items():
                times[k].append(v3.ev_time(fn))
        med = {k: statistics.median(v) for k, v in times.items()}
        tc = med["cublas"]
        print(f"{B:3d} | cuBLAS {tc:.3f} | " + " | ".join(
            f"{k} {med[k]:.3f} x{tc / med[k]:.2f}" for k in best), flush=True)
    print("DOT5B DONE")
