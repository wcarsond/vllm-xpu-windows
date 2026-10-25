# rog-q12-gemv-recheck.py - re-time the B=1 GEMV anchor that read 1.573 ms
# in rog-q12-dot-v2.py (it read 0.235 ms in rog-q12-bench.py). Five rounds
# of cuBLAS then GEMV, same tensors and launch args as the dot-v2 anchor.
import importlib.util, os
import torch
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("q12bench", os.path.join(here, "rog-q12-bench.py"))
q = importlib.util.module_from_spec(spec); spec.loader.exec_module(q)
w = torch.load(os.path.join(here, "rog-gate-tensor.pt"), map_location=q.DEV)
M, K = w.shape
sm, nib, luts, gpos, val, n, shape = q.pack_q12(w)
sm32, nib32 = sm.view(torch.int32), nib.view(torch.int32)
lut = luts.reshape(-1).contiguous()
rp, cols, dw = q.csr(sm, luts, gpos, val, M, K, q.DEV)
x = torch.randn(1, K, device=q.DEV).to(torch.bfloat16)
y = torch.empty(1, M, dtype=torch.bfloat16, device=q.DEV)
for r in range(5):
    tref = q.bench(lambda: torch.nn.functional.linear(x, w))
    t = q.bench(lambda: q._gemv_q12[(M,)](sm32, nib32, lut, rp, cols, dw, x, y, K=K, BK=512,
                CHUNK_SHIFT=q.CHUNK_SHIFT, EXC_CAP=64, num_warps=1))
    print(f"round {r}: cuBLAS {tref:.3f} ms  GEMV {t:.3f} ms  x{tref/t:.2f}")
