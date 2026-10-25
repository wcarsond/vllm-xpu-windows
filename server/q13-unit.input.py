# q13-unit.input.py - unit tests for vllm q13.py v2: (1) pack/unpack round-trip bitwise (now padded to %32);
# (2) the FUSED GEMV/GEMM kernels vs F.linear on real weights (fp32-close, not bitwise - different accumulation).
#   run:  ..\.venv312\Scripts\python.exe q13-unit.input.py
import glob
import numpy as np
import torch
from safetensors import safe_open
import vllm.model_executor.layers.quantization.q13 as q13

def rt(w, tag):
    sm, nib, hi, luts, n, shape = q13._pack_q13(w)
    r = q13._unpack_q13(sm, nib, hi, luts, n, shape)
    ok = bool((w.view(torch.int16).cpu().numpy() == r.view(torch.int16).cpu().numpy()).all())
    print("%-40s %s" % (tag, "EXACT" if ok else "**FAIL**"))
    return ok

def fused(w, B, tag):
    # v3 kernels: bf16 x (B, K) row-major in, bf16 y (B, M) row-major out,
    # B a runtime arg with masked tail (no padding copies). Tolerance is
    # bf16-output-ulp (~4e-3), not fp32: the kernel rounds y to bf16.
    dev = "xpu:0"
    w = w.to(dev)
    sm, nib, hi, luts, n, shape = q13._pack_q13(w)
    M, K = shape
    sm32 = sm.view(torch.int32); nib32 = nib.view(torch.int32); hi32 = hi.view(torch.int32)
    lutflat = luts.reshape(-1).contiguous()
    x = torch.randn(B, K, dtype=torch.float32, device=dev).to(torch.bfloat16)
    ref = torch.nn.functional.linear(x.to(torch.float32), w.to(torch.float32))
    y = torch.empty(B, M, dtype=torch.bfloat16, device=dev)
    if B == 1:
        q13._gemv_q13[(M,)](sm32, nib32, hi32, lutflat, x, y, K=K, BK=128,
                            CHUNK_SHIFT=q13.CHUNK_SHIFT, num_warps=2)
    else:
        BN = 32 if B >= 32 else 8
        q13._gemm_q13[(M, (B + BN - 1) // BN)](sm32, nib32, hi32, lutflat, x, y,
                                               B, M, K=K, BK=128, BN=BN,
                                               CHUNK_SHIFT=q13.CHUNK_SHIFT, num_warps=2)
    torch.xpu.synchronize()
    out = y.to(torch.float32)
    md = (out - ref).abs().max().item()
    rel = md / ref.abs().max().clamp_min(1e-9).item()
    ok = rel < 5e-3
    print("%-40s %s  (max abs %.2e, rel %.2e)" % (tag, "CLOSE" if ok else "**FAIL**", md, rel))
    return ok

f = sorted(glob.glob(r"C:\Users\claude\models-hf\Qwen2.5-0.5B-Instruct\*.safetensors"))[0]
with safe_open(f, framework="pt") as sf:
    names = [k for k in sf.keys() if k.endswith("proj.weight")][:2]
    W0 = sf.get_tensor(names[0]).to(torch.bfloat16)
    W1 = sf.get_tensor(names[1]).to(torch.bfloat16)

rt(W0.cpu(), names[0] + " [cpu rt]")
rt(W0.to("xpu:0"), names[0] + " [xpu rt]")
rng = np.random.default_rng(0)
odd = torch.from_numpy(rng.normal(0, 0.02, 1000003).astype(np.float32)).to(torch.bfloat16)
rt(odd.to("xpu:0"), "odd-size n=1000003 (pad %32) [xpu rt]")
fused(W0, 1, names[0] + " fused GEMV B=1")
fused(W0, 8, names[0] + " fused GEMM B=8")
fused(W1, 64, names[1] + " fused GEMM B=64")
fused(W1, 27, names[1] + " fused GEMM B=27 (padded)")
