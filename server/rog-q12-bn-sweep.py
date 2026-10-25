# rog-q12-bn-sweep.py - where does the 3070's q12 small-batch pocket close?
# rog-q12-bench.py ran the pocket at BN=4 only, so B=8 launched a (M, 2) grid
# and streamed every weight row twice. This sweeps BN = 4, 8, 16 against
# B = 1..16 so each B gets a grid that reads the weights once, and reports
# the best q12 time vs cuBLAS bf16 per B. Kernels and packer are imported
# from rog-q12-bench.py unchanged.
import importlib.util
import os

import torch

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "q12bench", os.path.join(here, "rog-q12-bench.py"))
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)
DEV = q.DEV

if __name__ == "__main__":
    print(torch.__version__, torch.cuda.get_device_name(0))
    w = torch.load(os.path.join(here, "rog-gate-tensor.pt"), map_location=DEV)
    M, K = w.shape
    print("real tensor", (M, K))
    sm, nib, luts, gpos, val, n, shape = q.pack_q12(w)
    r = q.unpack_q12(sm, nib, luts, gpos, val, n, shape)
    exact = bool((w.view(torch.int16) == r.view(torch.int16)).all())
    print(f"round-trip: {'EXACT' if exact else '**FAIL**'}")
    sm32, nib32 = sm.view(torch.int32), nib.view(torch.int32)
    lut = luts.reshape(-1).contiguous()
    rp, cols, dw = q.csr(sm, luts, gpos, val, M, K, DEV)
    q12_bytes = M * K * 1.5

    print("\n  B | cuBLAS ms |  BN  BK w |  q12 ms | q12 GB/s | vs bf16 | BN=4 best")
    for B in (1, 2, 3, 4, 5, 6, 8, 12, 16):
        xb = torch.randn(B, K, device=DEV).to(torch.bfloat16)
        refb = torch.nn.functional.linear(xb.float(), w.float())
        tref = q.bench(lambda: torch.nn.functional.linear(xb, w))
        best, best4 = None, None
        for BN in (4, 8, 16):
            if BN >= 2 * B and BN > 4:
                continue
            for BK in (256, 512):
                for nw in (1, 2, 4):
                    y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
                    try:
                        t = q.bench(lambda BK=BK, nw=nw, BN=BN, y=y:
                                    q._gemm_q12_sb[(M, (B + BN - 1) // BN)](
                                        sm32, nib32, lut, rp, cols, dw, xb, y,
                                        B, M, K=K, BK=BK, BN=BN,
                                        CHUNK_SHIFT=q.CHUNK_SHIFT, EXC_CAP=64,
                                        num_warps=nw))
                    except Exception as ex:
                        print(f"  B={B} BN={BN} BK={BK} w={nw}: FAIL {str(ex)[:80]}")
                        continue
                    rel = ((y.float() - refb).abs().max()
                           / refb.abs().max()).item()
                    if rel >= 5e-3:
                        print(f"  B={B} BN={BN} BK={BK} w={nw}: **WRONG** rel={rel:.2e}")
                        continue
                    if best is None or t < best[0]:
                        best = (t, BN, BK, nw)
                    if BN == 4 and (best4 is None or t < best4):
                        best4 = t
        if best is None:
            print(f"{B:3d} | {tref:9.3f} | no passing config")
            continue
        t, BN, BK, nw = best
        passes = (B + BN - 1) // BN
        print(f"{B:3d} | {tref:9.3f} | {BN:3d} {BK:4d} {nw} | {t:7.3f} | "
              f"{q12_bytes * passes / (t * 1e-3) / 1e9:8.0f} | x{tref / t:5.2f} | "
              f"x{tref / best4:5.2f}")
    print("\nBN SWEEP DONE")
