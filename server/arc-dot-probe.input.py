# arc-dot-probe.input.py - the ROG sibling's confound test, ported to the
# B60. Our Arc tl.dot verdict ("XMX can't be fed from registers", 0.03-0.5x)
# used the LUT gather inside the dot loop - the exact thing the 3070 showed
# costs 2x BY ITSELF (it breaks software pipelining around tl.dot). Four
# modes separate the causes, same tensor as the ROG run:
#   0 full      - unpack with LUT gather -> tl.dot   (our original design)
#   1 no-lut    - exponent = nibble + 112 (wrong numbers, timing only)
#   2 bf16-tile - real bf16 load, no unpack = the XMX/tl.dot floor itself
#   3 no-dot    - full unpack, row sum instead of tl.dot
# Verdict key: mode 2 slow -> XMX feed really is the wall, verdict stands.
# Mode 2 fast + mode 1 fast -> the gather was the killer, dot-v2's
# select/shift fix carries to Arc, and our tl.dot retraction gets retracted.
#   run:  ..\.venv312\Scripts\python.exe arc-dot-probe.input.py
import os, time

import torch
import triton
import triton.language as tl
import vllm.model_executor.layers.quantization.q13 as q13

DEV = "xpu:0"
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


def bench(fn, reps=100):
    for _ in range(5):
        fn()
    torch.xpu.synchronize()
    t0 = time.time()
    for _ in range(reps):
        fn()
    torch.xpu.synchronize()
    return (time.time() - t0) / reps * 1e3


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    w = torch.load(r"C:\Users\wcars\Desktop\rog-gate-tensor.pt",
                   map_location=DEV)
    M, K = w.shape
    print(f"B60 probe, same tensor as the ROG run: {tuple(w.shape)}")
    sm, nib, luts, gpos, val, n, shape = q13._pack_q12(w)
    sm32, nib32 = sm.view(torch.int32), nib.view(torch.int32)
    lut = luts.reshape(-1).contiguous()
    B, BN = 16, 16
    xb = torch.randn(B, K, device=DEV).to(torch.bfloat16)
    tref = bench(lambda: torch.nn.functional.linear(xb, w))
    print(f"B={B}: oneDNN bf16 {tref:.3f} ms")
    out = open(os.path.join(here, "arc-dot-probe.output.txt"), "w", buffering=1)
    out.write(f"B={B}: oneDNN bf16 {tref:.3f} ms\n")
    for mode in range(4):
        best = None
        for BM in (16, 32, 64):
            for BK in (64, 128):
                for nw in (2, 4):
                    y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
                    try:
                        t = bench(lambda BM=BM, BK=BK, nw=nw, y=y: _probe[(M // BM, 1)](
                            sm32, nib32, lut, w, xb, y, B, M, K=K, BM=BM,
                            BK=BK, BN=BN, CHUNK_SHIFT=q13.CHUNK_SHIFT,
                            MODE=mode, num_warps=nw))
                    except Exception as ex:
                        print(f"  {MODES[mode]} {(BM, BK, nw)}: FAIL {str(ex)[:70]}")
                        continue
                    if best is None or t < best[0]:
                        best = (t, (BM, BK, nw))
        if best is None:
            line = f"  {MODES[mode]:9s}: ALL CONFIGS FAILED"
        else:
            t, cfg = best
            nbytes = M * K * (2 if mode == 2 else 1.5)
            line = (f"  {MODES[mode]:9s}: {t:.3f} ms  x{tref / t:.2f} vs bf16  "
                    f"{nbytes / (t * 1e-3) / 1e9:.0f} GB/s  @ BM,BK,w {cfg}")
        print(line)
        out.write(line + "\n")
    out.write("ARC PROBE DONE\n")
    out.close()
    print("ARC PROBE DONE")
