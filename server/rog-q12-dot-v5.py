# rog-q12-dot-v5.py - exceptions patched into the weight tile, inside the k-loop.
# dot-v4's best tail (flat run, 3x bf16 tensor-core routing) still costs ~10%
# because it runs after the k-loop with nothing to overlap. v5 instead gives
# every (BM, BK) block CAP fixed slots of exception records, packed as
# ((local_index + 1) << 16) | true_bf16_bits with 0 = empty. Each k-step loads
# its block's CAP slots at an address that depends only on (pid_m, k0) - no
# data-dependent addressing, so the pipeline survives - and patches the
# unpacked tile with a compare + select per slot before tl.dot. Exceptions
# that overflow a block's slots go to v4's flat tail (dw vs the main plane).
# With CAP >= the busiest block the dot sees the real weights exactly, so the
# output must be bit-identical to the same tile kernel fed plain bf16 weights.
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
probe = _load("q12probe", "rog-q12-dot-probe.py")
DEV = q.DEV
ROUNDS = 9
CAPS = (1, 2, 4)


@triton.jit
def _gemm_q12_dot5(sm32_ptr, nib32_ptr, lutp_ptr, rec_ptr, rowptr_ptr, exccol_ptr,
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


def build_slots(w, wm, gpos, M, K, BM, BK, cap):
    # per-block slot records for the first `cap` exceptions of each (BM, BK)
    # block, plus the overflow as a row-sorted residual (dw vs main plane)
    rows, cols = gpos // K, gpos % K
    blk = (rows // BM) * (K // BK) + cols // BK
    order = torch.argsort(blk * (BM * BK) + (rows % BM) * BK + cols % BK)
    rows, cols, blk = rows[order], cols[order], blk[order]
    first = torch.searchsorted(blk, blk, right=False)
    rank = torch.arange(blk.numel(), device=blk.device) - first
    nblk = (M // BM) * (K // BK)
    true_bits = w.reshape(-1).view(torch.int16)[rows * K + cols].to(torch.int64) & 0xFFFF
    local = (rows % BM) * BK + cols % BK
    rec = torch.zeros(nblk * cap, dtype=torch.int64, device=w.device)
    inslot = rank < cap
    rec[blk[inslot] * cap + rank[inslot]] = ((local[inslot] + 1) << 16) | true_bits[inslot]
    rec = rec.to(torch.int32).contiguous()
    rrow, rcol = rows[~inslot], cols[~inslot]
    o = torch.argsort(rrow * K + rcol)
    rrow, rcol = rrow[o], rcol[o]
    rp = torch.zeros(M + 1, dtype=torch.int32, device=w.device)
    rp[1:] = torch.cumsum(torch.bincount(rrow, minlength=M), 0).to(torch.int32)
    dw = (w.reshape(-1)[rrow * K + rcol].float() - wm.reshape(-1)[rrow * K + rcol].float())
    dhi, dmid, dlo, resid = v4.split3(dw)
    assert int((resid != 0).sum()) == 0
    n_res = int(rrow.numel())
    pad = lambda t, dt: (t if t.numel() else torch.zeros(1, device=w.device)).to(dt).contiguous()
    return dict(rec=rec, rp=rp, cols=pad(rcol, torch.int32), rows=pad(rrow, torch.int32),
                dhi=pad(dhi, torch.bfloat16), dmid=pad(dmid, torch.bfloat16),
                dlo=pad(dlo, torch.bfloat16), n_res=n_res, busiest=int(rank.max()) + 1)


if __name__ == "__main__":
    print(torch.__version__, triton.__version__, torch.cuda.get_device_name(0))
    print("gpu state at start (temp, sm clock, power):", v3.gpu_state())
    w = torch.load(os.path.join(here, "rog-gate-tensor.pt"), map_location=DEV)
    M, K = w.shape
    sm, nib, luts, gpos, val, n, shape = q.pack_q12(w)
    lutp = v2.pack_luts(luts)
    wm = v2.unpack_main(sm, nib, luts, n, shape)
    sm32, nib32 = sm.view(torch.int32), nib.view(torch.int32)
    rp, cols, dw = q.csr(sm, luts, gpos, val, M, K, DEV)
    excrow = torch.sort(gpos // K).values.to(torch.int32).contiguous()
    dhi, dmid, dlo, _ = v4.split3(dw)
    tmax = {BM: (rp[1:] - rp[:-1]).view(-1, BM).max(1).values.to(torch.int32).contiguous()
            for BM in (16, 32, 64)}

    slots = {}
    print(f"{gpos.numel()} exceptions; per-block slot coverage:")
    for BM in (16, 32):
        for BK in (64, 128):
            for cap in CAPS:
                s = build_slots(w, wm, gpos, M, K, BM, BK, cap)
                slots[(BM, BK, cap)] = s
                print(f"  BM={BM:2d} BK={BK:3d} CAP={cap}: {s['n_res']:6d} overflow to tail "
                      f"({100 * s['n_res'] / gpos.numel():5.2f}%), busiest block {s['busiest']}, "
                      f"slot table {s['rec'].numel() * 4 / 1024:.0f} KB")
            s = build_slots(w, wm, gpos, M, K, BM, BK, slots[(BM, BK, 1)]["busiest"])
            slots[(BM, BK, "all")] = s

    def dot5(xb, y, B, cfg, cap):
        BM, BK, BN, nw, ns = cfg
        s = slots[(BM, BK, cap)]
        capn = s["busiest"] if cap == "all" else cap
        return lambda: _gemm_q12_dot5[(M // BM, triton.cdiv(B, BN))](
            sm32, nib32, lutp, s["rec"], s["rp"], s["cols"], s["rows"], s["dhi"],
            s["dmid"], s["dlo"], xb, y, B, M, K=K, BM=BM, BK=BK, BN=BN,
            CHUNK_SHIFT=q.CHUNK_SHIFT, CAP=capn, EXC=16, HAS_RESID=s["n_res"] > 0,
            num_warps=nw, num_stages=ns)

    def dot4(xb, y, B, cfg, tail):
        BM, BK, BN, nw, ns = cfg
        return lambda: v4._gemm_q12_dot4[(M // BM, triton.cdiv(B, BN))](
            sm32, nib32, lutp, rp, cols, dw, excrow, dhi, dmid, dlo, tmax[BM],
            xb, y, B, M, K=K, BM=BM, BK=BK, BN=BN, CHUNK_SHIFT=q.CHUNK_SHIFT,
            EXC=16, TAIL=tail, num_warps=nw, num_stages=ns)

    def plain(xb, y, B, cfg):
        BM, BK, BN, nw, ns = cfg
        return lambda: probe._probe[(M // BM, triton.cdiv(B, BN))](
            sm32, nib32, lutp, w, xb, y, B, M, K=K, BM=BM, BK=BK, BN=BN,
            CHUNK_SHIFT=q.CHUNK_SHIFT, MODE=2, num_warps=nw, num_stages=ns)

    print("\n== exactness: CAP = busiest block (no tail) vs the same tile kernel on plain bf16")
    for B in (1, 8, 64):
        xb = torch.randn(B, K, device=DEV).to(torch.bfloat16)
        for cfg in ((16, 128, 16 if B <= 16 else 64, 2, 2), (32, 64, 16 if B <= 16 else 64, 4, 3)):
            ya, yb = (torch.empty(B, M, dtype=torch.bfloat16, device=DEV) for _ in range(2))
            dot5(xb, ya, B, cfg, "all")()
            plain(xb, yb, B, cfg)()
            torch.cuda.synchronize()
            d = int((ya.view(torch.int16) != yb.view(torch.int16)).sum())
            print(f"  B={B:2d} cfg {cfg}: {d} of {ya.numel()} outputs differ "
                  f"-> {'BIT-EXACT' if d == 0 else 'DIFFERS'}")

    names = ["none", "v4 flat-dot"] + [f"v5 cap{c}" for c in CAPS]
    configs = [(BM, BK, nw, ns) for BM in (16, 32) for BK in (64, 128)
               for nw in (2, 4) for ns in (2, 3)]
    print(f"\nmedians of {ROUNDS} interleaved CUDA-event rounds; x = cuBLAS / kernel; "
          f"err = max rel err vs fp32 on the real weights")
    for B in (1, 2, 4, 8, 12, 16, 32, 64):
        torch.manual_seed(B)
        BN = 16 if B <= 16 else (32 if B <= 32 else 64)
        xb = torch.randn(B, K, device=DEV).to(torch.bfloat16)
        ref = torch.nn.functional.linear(xb.float(), w.float())
        y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
        makers = {"none": lambda c, y: dot4(xb, y, B, c, 0),
                  "v4 flat-dot": lambda c, y: dot4(xb, y, B, c, 3)}
        for cap in CAPS:
            makers[f"v5 cap{cap}"] = lambda c, y, cap=cap: dot5(xb, y, B, c, cap)
        best = {}
        for name, mk in makers.items():
            for BM, BK, nw, ns in configs:
                cfg = (BM, BK, BN, nw, ns)
                try:
                    t = v3.ev_time(mk(cfg, y), reps=50)
                except Exception as ex:
                    if "shared memory" not in str(ex):
                        print(f"    fail {name} {cfg}: {str(ex)[:100]}")
                    continue
                ok = name == "none" or v3.rel_err(y, ref) < 5e-3
                if ok and (name not in best or t < best[name][0]):
                    best[name] = (t, cfg)
        outs = {k: torch.empty_like(y) for k in ["cublas", *best]}
        fns = {"cublas": lambda: torch.nn.functional.linear(xb, w, out=outs["cublas"])}
        for name, (_, cfg) in best.items():
            fns[name] = makers[name](cfg, outs[name])
        times = {k: [] for k in fns}
        for _ in range(ROUNDS):
            for k, fn in fns.items():
                times[k].append(v3.ev_time(fn))
        med = {k: statistics.median(v) for k, v in times.items()}
        tc = med["cublas"]
        line = f"{B:3d} | cuBLAS {tc:.3f}"
        for name in names:
            if name in med:
                line += f" | {name} {med[name]:.3f} x{tc / med[name]:.2f}"
                if name != "none":
                    line += f" err {v3.rel_err(outs[name], ref):.1e}"
        print(line, flush=True)
        print("      cfg: " + "  ".join(f"{k} {best[k][1]}" for k in best), flush=True)
    print("\ngpu state at end (temp, sm clock, power):", v3.gpu_state())
    print("DOT5 DONE")
