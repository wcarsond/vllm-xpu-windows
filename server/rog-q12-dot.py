# rog-q12-dot.py - find the 3070's true q12 batch wall with tensor cores.
# The sb kernel (rog-q12-bench.py) does one tl.sum per batch column on the
# CUDA cores, so it goes compute-bound past B=4 (rog-q12-bn-sweep.py). Here
# each program unpacks a (BM, BK) weight tile to bf16 in registers exactly as
# the GEMV does, but 2D, and feeds it to tl.dot with a (BN, BK) x tile, so
# the batch columns ride the mma units. v1 skips the CSR exception tail and
# checks against the format's main plane (exceptions at LUT slot 0), which
# isolates the dot mechanics. Sweep BM x BK x BN x warps x stages at
# B = 4..64 vs cuBLAS bf16 same-B; the sb kernel's best is re-timed in the
# same session at B=4/8 as the anchor. (Arc tl.dot: 0.03-0.5x, XMX feed.)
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
def _gemm_q12_dot(sm32_ptr, nib32_ptr, lut_ptr, x_ptr, y_ptr, B, M,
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
        i = base[:, None] + tl.arange(0, BK)[None, :]
        e = tl.load(lut_ptr + ((i >> CHUNK_SHIFT) << 4) + nb)
        u = ((sm >> 7) << 15) | (e << 7) | (sm & 0x7F)
        wt = u.to(tl.int16).to(tl.bfloat16, bitcast=True)
        xt = tl.load(x_ptr + offs_n[:, None] * K + k0 + tl.arange(0, BK)[None, :],
                     mask=nmask[:, None], other=0.0)
        acc += tl.dot(wt, tl.trans(xt))
    tl.store(y_ptr + offs_n[None, :] * M + rows[:, None], acc.to(tl.bfloat16),
             mask=nmask[None, :])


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
    print(f"main plane differs from real weights at "
          f"{int((wm.view(torch.int16) != w.view(torch.int16)).sum())} positions "
          f"(exceptions: {gpos.numel()})")
    sm32, nib32 = sm.view(torch.int32), nib.view(torch.int32)
    lut = luts.reshape(-1).contiguous()
    rp, cols, dw = q.csr(sm, luts, gpos, val, M, K, DEV)
    q12_bytes = M * K * 1.5

    configs = [(BM, BK, BN, nw, ns)
               for BM in (16, 32, 64) for BK in (32, 64, 128)
               for BN in (16, 32, 64) for nw in (2, 4, 8) for ns in (2, 3)]
    dead = {}
    for B in (4, 8, 16, 32, 64):
        xb = torch.randn(B, K, device=DEV).to(torch.bfloat16)
        ref = torch.nn.functional.linear(xb.float(), wm.float())
        tref = q.bench(lambda: torch.nn.functional.linear(xb, w))
        print(f"\nB={B}: cuBLAS bf16 {tref:.3f} ms")
        if B in (4, 8):
            BNs = 4 if B == 4 else 8
            y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
            t = q.bench(lambda: q._gemm_q12_sb[(M, 1)](
                sm32, nib32, lut, rp, cols, dw, xb, y, B, M, K=K, BK=512,
                BN=BNs, CHUNK_SHIFT=q.CHUNK_SHIFT, EXC_CAP=64, num_warps=1))
            print(f"  sb anchor (BN={BNs} BK=512 w=1): {t:.3f} ms  x{tref / t:.2f}")
        rows = []
        for BM, BK, BN, nw, ns in configs:
            if BN > max(16, triton.next_power_of_2(B)):
                continue
            key = (BM, BK, BN, nw, ns)
            if key in dead:
                continue
            y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
            try:
                t = q.bench(lambda: _gemm_q12_dot[(M // BM, triton.cdiv(B, BN))](
                    sm32, nib32, lut, xb, y, B, M, K=K, BM=BM, BK=BK, BN=BN,
                    CHUNK_SHIFT=q.CHUNK_SHIFT, num_warps=nw, num_stages=ns))
            except Exception as ex:
                dead[key] = str(ex).splitlines()[0][:100] if str(ex) else type(ex).__name__
                continue
            rel = ((y.float() - ref).abs().max() / ref.abs().max()).item()
            rows.append((t, rel, key))
        bad = [r for r in rows if r[1] >= 5e-3]
        good = sorted(r for r in rows if r[1] < 5e-3)
        print(f"  dot configs: {len(good)} pass, {len(bad)} WRONG, "
              f"{len(dead)} failed to build/run so far")
        for t, rel, (BM, BK, BN, nw, ns) in good[:3]:
            passes = triton.cdiv(B, BN)
            print(f"  dot BM={BM:2d} BK={BK:3d} BN={BN:2d} w={nw} s={ns}: "
                  f"{t:.3f} ms  x{tref / t:.2f} vs bf16  "
                  f"{q12_bytes * passes / (t * 1e-3) / 1e9:.0f} GB/s  rel={rel:.1e}")
        for t, rel, key in bad[:3]:
            print(f"  WRONG {key}: rel={rel:.2e}")
    if dead:
        print("\nfailed configs (first 5):")
        for key, msg in list(dead.items())[:5]:
            print(f"  {key}: {msg}")
    print("\ngpu state at end (temp, sm clock, power):", gpu_state())
    print("DOT SWEEP DONE")
