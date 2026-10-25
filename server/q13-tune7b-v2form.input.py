# q13-tune7b-v2form.input.py - resurrect the v2 GEMM form on 7B shapes.
# v2 (the formulation that measured 1.10-1.11x at B=64-256 on 1.7B shapes):
# x as COLUMN-MAJOR fp32 xT (K, Bp) so the (BK, BN) tile's BN axis is the
# contiguous one, fp32 y, sum over axis 0. v3/v5/dot all lost at B>1 on 7B
# shapes; this answers whether v2's win was the formulation or the shapes.
# Store goes transposed (ob*M + row, M-strided scatter) so the engine gets
# row-major (B, M) without a host-side transpose; store traffic is B*M
# elements, negligible vs the W read.
#   run:  ..\.venv312\Scripts\python.exe q13-tune7b-v2form.input.py
import glob, time
import torch
import triton
import triton.language as tl
from safetensors import safe_open
import vllm.model_executor.layers.quantization.q13 as q13

DEV = "xpu:0"

@triton.jit
def _gemm_v2f(sm32_ptr, nib32_ptr, hi32_ptr, lut_ptr, xT_ptr, y_ptr,
              Bp, B, M, K: tl.constexpr, BK: tl.constexpr,
              BN: tl.constexpr, CHUNK_SHIFT: tl.constexpr):
    row = tl.program_id(0)
    bb = tl.program_id(1)
    ob = bb * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), tl.float32)
    for k0 in range(0, K, BK):
        base = row * K + k0
        i = base + tl.arange(0, BK)
        w4 = tl.load(sm32_ptr + (base >> 2) + tl.arange(0, BK // 4))
        sm = tl.reshape(w4[:, None] >> ((tl.arange(0, 4) * 8)[None, :]), (BK,)) & 0xFF
        w8 = tl.load(nib32_ptr + (base >> 3) + tl.arange(0, BK // 8))
        nb = tl.reshape(w8[:, None] >> ((tl.arange(0, 8) * 4)[None, :]), (BK,)) & 0xF
        w32 = tl.load(hi32_ptr + (base >> 5) + tl.arange(0, BK // 32))
        hb = tl.reshape(w32[:, None] >> (tl.arange(0, 32)[None, :]), (BK,)) & 1
        idx = nb | (hb << 4)
        e = tl.load(lut_ptr + ((i >> CHUNK_SHIFT) << 5) + idx)
        u = ((sm >> 7) << 15) | (e << 7) | (sm & 0x7F)
        wv = u.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        xt = tl.load(xT_ptr + (k0 + tl.arange(0, BK))[:, None] * Bp + ob[None, :])
        acc += tl.sum(wv[:, None] * xt, 0)
    tl.store(y_ptr + ob * M + row, acc.to(tl.bfloat16), mask=ob < B)

def bench(fn, reps=50):
    for _ in range(3):
        fn()
    torch.xpu.synchronize()
    t0 = time.time()
    for _ in range(reps):
        fn()
    torch.xpu.synchronize()
    return (time.time() - t0) / reps * 1e3

def planes(w):
    sm, nib, hi, luts, n, shape = q13._pack_q13(w)
    return (sm.view(torch.int32), nib.view(torch.int32), hi.view(torch.int32),
            luts.reshape(-1).contiguous())

f = sorted(glob.glob(r"C:\Users\claude\models-hf\Qwen2.5-Coder-7B-Instruct\*.safetensors"))
tensors = {}
want = {"model.layers.0.self_attn.q_proj.weight": "q  (3584x3584)",
        "model.layers.0.mlp.gate_proj.weight": "gate (18944x3584)",
        "model.layers.0.mlp.down_proj.weight": "down (3584x18944)"}
for path in f:
    with safe_open(path, framework="pt") as sf:
        for k in list(want):
            if k in sf.keys():
                tensors[k] = sf.get_tensor(k).to(torch.bfloat16).to(DEV)

for name, w in tensors.items():
    M, K = w.shape
    sm32, nib32, hi32, lut = planes(w)
    for B in (2, 3, 8, 64, 256):
        x = torch.randn(B, K, device=DEV).to(torch.bfloat16)
        tref = bench(lambda: torch.nn.functional.linear(x, w))
        ref = torch.nn.functional.linear(x.float(), w.float())
        print(f"{want[name]:20s} B={B:3d}  F.linear {tref:7.3f} ms")
        for BN in (8, 16, 32):
            if BN > 2 * B:
                continue
            for BK in (128, 256):
                if K % BK:
                    continue
                Bp = ((B + BN - 1) // BN) * BN
                # host prep measured separately: part of the real cost
                def prep(Bp=Bp, x=x, B=B):
                    xT = torch.zeros(K, Bp, dtype=torch.float32, device=DEV)
                    xT[:, :B] = x.t().to(torch.float32)
                    return xT
                xT = prep()
                y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
                def run(BN=BN, BK=BK, Bp=Bp, xT=xT, y=y, B=B):
                    _gemm_v2f[(M, Bp // BN)](
                        sm32, nib32, hi32, lut, xT, y, Bp, B, M,
                        K=K, BK=BK, BN=BN, CHUNK_SHIFT=q13.CHUNK_SHIFT,
                        num_warps=2)
                t = bench(run)
                tprep = bench(prep)
                rel = (y.float() - ref).abs().max().item() / ref.abs().max().item()
                flag = "ok" if rel < 5e-3 else "**FAIL**"
                print(f"   v2f BN={BN:2d} BK={BK:3d}  {t:7.3f} ms (+prep {tprep:5.3f})"
                      f"  x{tref/(t+tprep):4.2f} vs bf16  {flag}")
print("V2FORM TUNE DONE")
