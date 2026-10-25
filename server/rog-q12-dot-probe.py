# rog-q12-dot-probe.py - where does the dot kernel's flat ~0.49 ms go?
# rog-q12-dot.py showed the tl.dot kernel flat from B=4 to B=16 (batch
# columns ride free) but stuck at ~207 GB/s, against ~433 GB/s for the
# 1D GEMV. Same kernel, B=16, with one stage swapped out per MODE:
#   0 full      - as rog-q12-dot.py
#   1 no-lut    - exponent = nibble + 112 instead of the LUT gather
#   2 bf16-tile - load real bf16 weights, no unpack at all (tl.dot floor)
#   3 no-dot    - full unpack, then a row sum instead of tl.dot
# Modes 1 and 3 compute wrong numbers on purpose; they are timing only.
import importlib.util
import os

import torch
import triton
import triton.language as tl

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "q12bench", os.path.join(here, "rog-q12-bench.py"))
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)
DEV = q.DEV
MODES = ("full", "no-lut", "bf16-tile", "no-dot")


@triton.jit
def _probe(sm32_ptr, nib32_ptr, lut_ptr, w_ptr, x_ptr, y_ptr, B, M,
           K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
           BN: tl.constexpr, CHUNK_SHIFT: tl.constexpr, MODE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    nmask = offs_n < B
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        base = rows * K + k0
        if MODE == 2:
            wt = tl.load(w_ptr + base[:, None] + tl.arange(0, BK)[None, :])
        else:
            w4 = tl.load(sm32_ptr + (base >> 2)[:, None] + tl.arange(0, BK // 4)[None, :])
            sm = tl.reshape(w4[:, :, None] >> (tl.arange(0, 4) * 8)[None, None, :],
                            (BM, BK)) & 0xFF
            w8 = tl.load(nib32_ptr + (base >> 3)[:, None] + tl.arange(0, BK // 8)[None, :])
            nb = tl.reshape(w8[:, :, None] >> (tl.arange(0, 8) * 4)[None, None, :],
                            (BM, BK)) & 0xF
            if MODE == 1:
                e = nb + 112
            else:
                i = base[:, None] + tl.arange(0, BK)[None, :]
                e = tl.load(lut_ptr + ((i >> CHUNK_SHIFT) << 4) + nb)
            u = ((sm >> 7) << 15) | (e << 7) | (sm & 0x7F)
            wt = u.to(tl.int16).to(tl.bfloat16, bitcast=True)
        xt = tl.load(x_ptr + offs_n[:, None] * K + k0 + tl.arange(0, BK)[None, :],
                     mask=nmask[:, None], other=0.0)
        if MODE == 3:
            acc += tl.sum(wt.to(tl.float32), 1)[:, None]
        else:
            acc += tl.dot(wt, tl.trans(xt))
    tl.store(y_ptr + offs_n[None, :] * M + rows[:, None], acc.to(tl.bfloat16),
             mask=nmask[None, :])


if __name__ == "__main__":
    print(torch.__version__, triton.__version__, torch.cuda.get_device_name(0))
    w = torch.load(os.path.join(here, "rog-gate-tensor.pt"), map_location=DEV)
    M, K = w.shape
    sm, nib, luts, gpos, val, n, shape = q.pack_q12(w)
    sm32, nib32 = sm.view(torch.int32), nib.view(torch.int32)
    lut = luts.reshape(-1).contiguous()
    B, BN = 16, 16
    xb = torch.randn(B, K, device=DEV).to(torch.bfloat16)
    tref = q.bench(lambda: torch.nn.functional.linear(xb, w))
    print(f"B={B}: cuBLAS bf16 {tref:.3f} ms")
    for mode in range(4):
        best = None
        for BM in (16, 32, 64):
            for BK in (64, 128):
                for nw in (2, 4):
                    for ns in (2, 3):
                        y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
                        try:
                            t = q.bench(lambda: _probe[(M // BM, 1)](
                                sm32, nib32, lut, w, xb, y, B, M, K=K, BM=BM,
                                BK=BK, BN=BN, CHUNK_SHIFT=q.CHUNK_SHIFT,
                                MODE=mode, num_warps=nw, num_stages=ns))
                        except Exception as ex:
                            print(f"  {MODES[mode]} {(BM, BK, nw, ns)}: FAIL {str(ex)[:80]}")
                            continue
                        if best is None or t < best[0]:
                            best = (t, (BM, BK, nw, ns))
        t, cfg = best
        nbytes = M * K * (2 if mode == 2 else 1.5)
        print(f"  {MODES[mode]:9s}: {t:.3f} ms  x{tref / t:.2f} vs bf16  "
              f"{nbytes / (t * 1e-3) / 1e9:.0f} GB/s  @ BM,BK,w,s {cfg}")
    print("PROBE DONE")
