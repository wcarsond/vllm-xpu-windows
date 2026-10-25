# rog-q12-dot-v2.py - tensor-core q12 with the LUT gather taken out.
# rog-q12-dot-probe.py found the dot kernel's whole penalty is the
# data-dependent LUT load (lut[chunk*16 + nibble]) sitting in a tl.dot loop:
# swap it out and B=16 goes from 0.494 ms to 0.263 ms. The 16 exponents of a
# chunk are bytes, so they pack into two int64 words (slots 0-7, 8-15); a
# (BM, BK) tile spans BM*K < 2^20 weights, so it touches at most two chunks.
# Each program loads those 4 words once per k-step and picks the exponent
# with a select and a shift - no gather. Same main-plane reference as v1
# (CSR exception tail still off), sweep B = 1..64 with the sb kernel and
# the 1D GEMV re-timed in the same session as anchors.
import importlib.util
import os
import subprocess

import torch
import triton
import triton.language as tl

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "q12bench", os.path.join(here, "rog-q12-bench.py"))
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)
DEV = q.DEV


@triton.jit
def _gemm_q12_dot2(sm32_ptr, nib32_ptr, lutp_ptr, x_ptr, y_ptr, B, M,
                   K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                   BN: tl.constexpr, CHUNK_SHIFT: tl.constexpr):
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
    tl.store(y_ptr + offs_n[None, :] * M + rows[:, None], acc.to(tl.bfloat16),
             mask=nmask[None, :])


def pack_luts(luts):
    # (chunks, 16) int32 exponents -> (chunks + 1, 2) int64, one spare chunk
    # so a tile in the last chunk can still load "chunk + 1"
    lut8 = torch.zeros(luts.shape[0] + 1, 16, dtype=torch.uint8, device=luts.device)
    lut8[:-1] = luts.to(torch.uint8)
    packed = lut8.view(torch.int64).contiguous()
    back = packed.view(torch.uint8).reshape(-1, 16)[:-1].to(torch.int32)
    assert torch.equal(back, luts), "LUT pack round-trip failed"
    return packed.reshape(-1)


def unpack_main(sm, nib, luts, n, shape):
    # unpack_q12 without the exception patch: what the dot kernel computes
    total = sm.numel()
    idx = torch.empty(total, dtype=torch.int32, device=sm.device)
    nib32 = nib.to(torch.int32)
    idx[0::2] = nib32 & 0xF
    idx[1::2] = nib32 >> 4
    cid = torch.arange(total, dtype=torch.int64, device=sm.device) // q.CHUNK
    exp = luts[cid, idx.long()]
    sm32 = sm.to(torch.int32)
    u = ((sm32 >> 7) << 15) | (exp << 7) | (sm32 & 0x7F)
    return u.to(torch.int16).view(torch.bfloat16)[:n].reshape(shape)


def gpu_state():
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw",
         "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()


if __name__ == "__main__":
    print(torch.__version__, triton.__version__, torch.cuda.get_device_name(0))
    print("gpu state at start (temp, sm clock, power):", gpu_state())
    w = torch.load(os.path.join(here, "rog-gate-tensor.pt"), map_location=DEV)
    M, K = w.shape
    print("real tensor", (M, K))
    sm, nib, luts, gpos, val, n, shape = q.pack_q12(w)
    wm = unpack_main(sm, nib, luts, n, shape)
    lutp = pack_luts(luts)
    sm32, nib32 = sm.view(torch.int32), nib.view(torch.int32)
    lut = luts.reshape(-1).contiguous()
    rp, cols, dw = q.csr(sm, luts, gpos, val, M, K, DEV)
    q12_bytes = M * K * 1.5
    assert 64 * K + 128 < q.CHUNK, "a tile could span three chunks"

    configs = [(BM, BK, BN, nw, ns)
               for BM in (16, 32, 64) for BK in (64, 128)
               for BN in (16, 32, 64) for nw in (2, 4) for ns in (2, 3, 4)]
    print("\n  B | cuBLAS ms | anchor ms  x   | dot2 ms  x     GB/s | BM  BK BN w s | rel")
    for B in (1, 2, 4, 8, 16, 32, 64):
        xb = torch.randn(B, K, device=DEV).to(torch.bfloat16)
        ref = torch.nn.functional.linear(xb.float(), wm.float())
        tref = q.bench(lambda: torch.nn.functional.linear(xb, w))
        y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
        if B == 1:
            ta = q.bench(lambda: q._gemv_q12[(M,)](
                sm32, nib32, lut, rp, cols, dw, xb, y, K=K, BK=512,
                CHUNK_SHIFT=q.CHUNK_SHIFT, EXC_CAP=64, num_warps=1))
        else:
            BNs = 4 if B <= 4 else 8
            ta = q.bench(lambda: q._gemm_q12_sb[(M, triton.cdiv(B, BNs))](
                sm32, nib32, lut, rp, cols, dw, xb, y, B, M, K=K, BK=512,
                BN=BNs, CHUNK_SHIFT=q.CHUNK_SHIFT, EXC_CAP=64, num_warps=1))
        best, wrong, fails = None, 0, []
        for BM, BK, BN, nw, ns in configs:
            if BN > max(16, triton.next_power_of_2(B)):
                continue
            y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
            try:
                t = q.bench(lambda: _gemm_q12_dot2[(M // BM, triton.cdiv(B, BN))](
                    sm32, nib32, lutp, xb, y, B, M, K=K, BM=BM, BK=BK, BN=BN,
                    CHUNK_SHIFT=q.CHUNK_SHIFT, num_warps=nw, num_stages=ns))
            except Exception as ex:
                fails.append(((BM, BK, BN, nw, ns), str(ex)[:100]))
                continue
            rel = ((y.float() - ref).abs().max() / ref.abs().max()).item()
            if rel >= 5e-3:
                wrong += 1
                continue
            if best is None or t < best[0]:
                best = (t, rel, (BM, BK, BN, nw, ns))
        if best is None:
            print(f"{B:3d} | {tref:9.3f} | no passing dot2 config ({wrong} wrong)")
        else:
            t, rel, (BM, BK, BN, nw, ns) = best
            gbs = q12_bytes * triton.cdiv(B, BN) / (t * 1e-3) / 1e9
            print(f"{B:3d} | {tref:9.3f} | {ta:7.3f} x{tref / ta:4.2f} | "
                  f"{t:6.3f} x{tref / t:4.2f} {gbs:5.0f} | "
                  f"{BM:2d} {BK:3d} {BN:2d} {nw} {ns} | {rel:.1e}"
                  + (f"  ({wrong} WRONG)" if wrong else ""))
        for key, msg in fails[:2]:
            print(f"    fail {key}: {msg}")
    print("\ngpu state at end (temp, sm clock, power):", gpu_state())
    print("DOT2 SWEEP DONE")
