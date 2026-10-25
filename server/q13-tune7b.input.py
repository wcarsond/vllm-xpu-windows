# q13-tune7b.input.py - standalone kernel tuning on REAL 7B tensors.
# Phase 1: GEMV (B=1) BK x num_warps sweep on 7B-size K (3584, 18944).
# Phase 2: small-B GEMM, v3 tile (BK,BN - K-strided innermost, the suspected
# coalescing killer for row-major x) vs v4 tile (BN,BK - contiguous rows).
# Reference timing = F.linear on the bf16 weight, B matching.
#   run:  ..\.venv312\Scripts\python.exe q13-tune7b.input.py
import glob, time
import torch
import triton
import triton.language as tl
from safetensors import safe_open
import vllm.model_executor.layers.quantization.q13 as q13

DEV = "xpu:0"

@triton.jit
def _gemm_v4(sm32_ptr, nib32_ptr, hi32_ptr, lut_ptr, x_ptr, y_ptr,
             B, M, K: tl.constexpr, BK: tl.constexpr,
             BN: tl.constexpr, CHUNK_SHIFT: tl.constexpr):
    row = tl.program_id(0)
    bb = tl.program_id(1)
    ob = bb * BN + tl.arange(0, BN)
    bmask = ob < B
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
        xt = tl.load(x_ptr + ob[:, None] * K + (k0 + tl.arange(0, BK))[None, :],
                     mask=bmask[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(wv[None, :] * xt, 1)
    tl.store(y_ptr + ob * M + row, acc.to(tl.bfloat16), mask=bmask)

def bench(fn, reps=50):
    for _ in range(3):
        fn()
    torch.xpu.synchronize()
    t0 = time.time()
    for _ in range(reps):
        fn()
    torch.xpu.synchronize()
    return (time.time() - t0) / reps * 1e3  # ms

def planes(w):
    sm, nib, hi, luts, n, shape = q13._pack_q13(w)
    return (sm.view(torch.int32), nib.view(torch.int32), hi.view(torch.int32),
            luts.reshape(-1).contiguous(), shape)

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
for k, w in tensors.items():
    print(f"loaded {want[k]}")

print("\n== phase 1: GEMV B=1, BK x warps sweep (ms, lower = better) ==")
for name, w in tensors.items():
    M, K = w.shape
    sm32, nib32, hi32, lut, _ = planes(w)
    x = torch.randn(1, K, device=DEV).to(torch.bfloat16)
    tref = bench(lambda: torch.nn.functional.linear(x, w))
    gbs = M * K * 2 / (tref * 1e-3) / 1e9
    print(f"{want[name]:20s} F.linear {tref:7.3f} ms ({gbs:.0f} GB/s bf16)")
    best = (None, 1e9)
    for BK in (128, 256, 512):
        if K % BK:
            continue
        for nw in (2, 4, 8):
            y = torch.empty(1, M, dtype=torch.bfloat16, device=DEV)
            def run(BK=BK, nw=nw, y=y):
                q13._gemv_q13[(M,)](sm32, nib32, hi32, lut, x, y, K=K, BK=BK,
                                    CHUNK_SHIFT=q13.CHUNK_SHIFT, num_warps=nw)
            t = bench(run)
            ref = torch.nn.functional.linear(x.float(), w.float())
            rel = (y.float() - ref).abs().max().item() / ref.abs().max().item()
            flag = "ok" if rel < 5e-3 else "**FAIL**"
            mark = ""
            if t < best[1]:
                best = ((BK, nw), t); mark = " <-"
            print(f"   BK={BK:3d} w={nw}  {t:7.3f} ms  x{tref/t:4.2f} vs bf16  {flag}{mark}")
    print(f"   BEST {best[0]}  x{tref/best[1]:4.2f}")

print("\n== phase 2: GEMM B=3, v3 (BK,BN strided) vs v4 (BN,BK contig) ==")
B = 3
for name, w in tensors.items():
    M, K = w.shape
    sm32, nib32, hi32, lut, _ = planes(w)
    x = torch.randn(B, K, device=DEV).to(torch.bfloat16)
    tref = bench(lambda: torch.nn.functional.linear(x, w))
    print(f"{want[name]:20s} F.linear B=3 {tref:7.3f} ms")
    ref = torch.nn.functional.linear(x.float(), w.float())
    for tag, kern in (("v3", q13._gemm_q13), ("v4", _gemm_v4)):
        for BN in (4, 8):
            for BK in (128, 256):
                if K % BK:
                    continue
                y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
                def run(kern=kern, BN=BN, BK=BK, y=y):
                    kern[(M, (B + BN - 1) // BN)](sm32, nib32, hi32, lut, x, y,
                                                  B, M, K=K, BK=BK, BN=BN,
                                                  CHUNK_SHIFT=q13.CHUNK_SHIFT,
                                                  num_warps=2)
                t = bench(run)
                rel = (y.float() - ref).abs().max().item() / ref.abs().max().item()
                flag = "ok" if rel < 5e-3 else "**FAIL**"
                print(f"   {tag} BN={BN} BK={BK:3d}  {t:7.3f} ms  x{tref/t:4.2f} vs bf16  {flag}")
print("TUNE DONE")
