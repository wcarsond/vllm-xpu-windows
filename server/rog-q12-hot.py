# rog-q12-hot.py - hot rows as plain bf16: attack exception clustering at the source.
# The exception tail costs 0.02-0.05 ms on a ~0.29 ms kernel because exceptions
# cluster (1,103 rows hold >8 each, one holds 154). Here the rows with more than
# T exceptions leave q12 and are stored as plain bf16 (2 bytes/weight instead of
# 1.5); the cold rows are repacked as q12 on their own (their LUTs are chosen
# without the outliers). One launch: tiles below NCT run v4's q12 path with the
# flat-dot tail for what exceptions remain, tiles above it feed bf16 hot tiles
# straight to tl.dot. Outputs are stored through a row map back to the original
# order, so no model surgery is needed. Same harness as v4/v5.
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
DEV = q.DEV
ROUNDS = 9
THRESHOLDS = (2, 4, 8)
ROW_ALIGN = 64


@triton.jit
def _gemm_q12_hot(sm32_ptr, nib32_ptr, lutp_ptr, rowptr_ptr, exccol_ptr, excrow_ptr,
                  dhi_ptr, dmid_ptr, dlo_ptr, whot_ptr, rowmap_ptr, x_ptr, y_ptr,
                  B, M, NCT, MC, H,
                  K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                  BN: tl.constexpr, CHUNK_SHIFT: tl.constexpr, EXC: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    nmask = offs_n < B
    acc = tl.zeros((BM, BN), tl.float32)
    if pid_m < NCT:
        rows = pid_m * BM + tl.arange(0, BM)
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
        dest = tl.load(rowmap_ptr + rows)
        tl.store(y_ptr + offs_n[None, :] * M + dest[:, None], acc.to(tl.bfloat16),
                 mask=nmask[None, :])
    else:
        hrows = (pid_m - NCT) * BM + tl.arange(0, BM)
        hmask = hrows < H
        for k0 in range(0, K, BK):
            wt = tl.load(whot_ptr + hrows[:, None] * K + k0 + tl.arange(0, BK)[None, :],
                         mask=hmask[:, None], other=0.0)
            xt = tl.load(x_ptr + offs_n[:, None] * K + k0 + tl.arange(0, BK)[None, :],
                         mask=nmask[:, None], other=0.0)
            acc += tl.dot(wt, tl.trans(xt))
        dest = tl.load(rowmap_ptr + MC + hrows, mask=hmask, other=0)
        tl.store(y_ptr + offs_n[None, :] * M + dest[:, None], acc.to(tl.bfloat16),
                 mask=hmask[:, None] & nmask[None, :])


def build_hot(w, per_row, T):
    # rows with > T exceptions go hot; round the hot set up so the cold rows
    # tile evenly at any BM <= ROW_ALIGN (the next-busiest rows join it)
    M, K = w.shape
    order = torch.argsort(per_row, descending=True, stable=True)
    H = int((per_row > T).sum())
    H = M - ((M - H) // ROW_ALIGN) * ROW_ALIGN
    hot = torch.sort(order[:H]).values
    keep = torch.ones(M, dtype=torch.bool, device=w.device)
    keep[hot] = False
    cold = torch.nonzero(keep).reshape(-1)
    wc = w[cold].contiguous()
    sm, nib, luts, gpos, val, n, shape = q.pack_q12(wc)
    MC = wc.shape[0]
    rp, cols, dw = q.csr(sm, luts, gpos, val, MC, K, w.device)
    excrow = torch.sort(gpos // K).values.to(torch.int32).contiguous()
    dhi, dmid, dlo, resid = v4.split3(dw)
    assert int((resid != 0).sum()) == 0
    rowmap = torch.cat([cold, hot]).to(torch.int32).contiguous()
    return dict(T=T, H=H, MC=MC, sm32=sm.view(torch.int32), nib32=nib.view(torch.int32),
                lutp=v2.pack_luts(luts), rp=rp, cols=cols, excrow=excrow,
                dhi=dhi, dmid=dmid, dlo=dlo, whot=w[hot].contiguous(), rowmap=rowmap,
                n_exc=int(gpos.numel()),
                bytes=MC * K * 1.5 + H * K * 2 + gpos.numel() * 8)


if __name__ == "__main__":
    print(torch.__version__, triton.__version__, torch.cuda.get_device_name(0))
    print("gpu state at start (temp, sm clock, power):", v3.gpu_state())
    w = torch.load(os.path.join(here, "rog-gate-tensor.pt"), map_location=DEV)
    M, K = w.shape
    sm, nib, luts, gpos, val, n, shape = q.pack_q12(w)
    lutp = v2.pack_luts(luts)
    sm32, nib32 = sm.view(torch.int32), nib.view(torch.int32)
    rp, cols, dw = q.csr(sm, luts, gpos, val, M, K, DEV)
    excrow = torch.sort(gpos // K).values.to(torch.int32).contiguous()
    dhi, dmid, dlo, _ = v4.split3(dw)
    per_row = (rp[1:] - rp[:-1]).long()
    tmax = {BM: per_row.view(-1, BM).max(1).values.to(torch.int32).contiguous() for BM in (16, 32)}
    full_bytes = M * K * 1.5 + gpos.numel() * 8

    plans = {}
    print(f"full q12: {gpos.numel()} exceptions, {full_bytes / 1e6:.1f} MB "
          f"(bf16 would be {M * K * 2 / 1e6:.1f} MB)")
    for T in THRESHOLDS:
        p = build_hot(w, per_row, T)
        plans[T] = p
        print(f"  T={T}: {p['H']:5d} hot rows ({100 * p['H'] / M:4.1f}%), cold exceptions "
              f"{p['n_exc']:6d} ({100 * p['n_exc'] / gpos.numel():4.1f}% of before), "
              f"{p['bytes'] / 1e6:.1f} MB (+{100 * (p['bytes'] / full_bytes - 1):.1f}%)")

    def full(xb, y, B, cfg, tail):
        BM, BK, BN, nw, ns = cfg
        return lambda: v4._gemm_q12_dot4[(M // BM, triton.cdiv(B, BN))](
            sm32, nib32, lutp, rp, cols, dw, excrow, dhi, dmid, dlo, tmax[BM],
            xb, y, B, M, K=K, BM=BM, BK=BK, BN=BN, CHUNK_SHIFT=q.CHUNK_SHIFT,
            EXC=16, TAIL=tail, num_warps=nw, num_stages=ns)

    def hot(xb, y, B, cfg, p):
        BM, BK, BN, nw, ns = cfg
        nct = p["MC"] // BM
        return lambda: _gemm_q12_hot[(nct + triton.cdiv(p["H"], BM), triton.cdiv(B, BN))](
            p["sm32"], p["nib32"], p["lutp"], p["rp"], p["cols"], p["excrow"], p["dhi"],
            p["dmid"], p["dlo"], p["whot"], p["rowmap"], xb, y, B, M, nct, p["MC"], p["H"],
            K=K, BM=BM, BK=BK, BN=BN, CHUNK_SHIFT=q.CHUNK_SHIFT, EXC=16,
            num_warps=nw, num_stages=ns)

    names = ["floor (no exc)", "v4 full"] + [f"hot T={T}" for T in THRESHOLDS]
    configs = [(BM, BK, nw, ns) for BM in (16, 32) for BK in (64, 128)
               for nw in (2, 4) for ns in (2, 3)]
    print(f"\nmedians of {ROUNDS} interleaved CUDA-event rounds; x = cuBLAS / kernel; "
          f"err = max rel err vs fp32 on the real weights (output in original row order)")
    for B in (1, 2, 4, 8, 16, 32):
        torch.manual_seed(B)
        BN = 16 if B <= 16 else 32
        xb = torch.randn(B, K, device=DEV).to(torch.bfloat16)
        ref = torch.nn.functional.linear(xb.float(), w.float())
        y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
        makers = {"floor (no exc)": lambda c, y: full(xb, y, B, c, 0),
                  "v4 full": lambda c, y: full(xb, y, B, c, 3)}
        for T in THRESHOLDS:
            makers[f"hot T={T}"] = lambda c, y, T=T: hot(xb, y, B, c, plans[T])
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
                ok = name.startswith("floor") or v3.rel_err(y, ref) < 5e-3
                if not ok:
                    print(f"    WRONG {name} {cfg}: rel {v3.rel_err(y, ref):.2e}")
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
                if name != "floor (no exc)":
                    line += f" err {v3.rel_err(outs[name], ref):.1e}"
        print(line, flush=True)
        print("      cfg: " + "  ".join(f"{k} {best[k][1]}" for k in best), flush=True)
    print("\ngpu state at end (temp, sm clock, power):", v3.gpu_state())
    print("HOT DONE")
