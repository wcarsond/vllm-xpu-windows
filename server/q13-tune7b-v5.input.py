# q13-tune7b-v5.input.py - small-B GEMM, take 2. The phase-2 result said tile
# orientation is innocent (v3==v4) and both run 3-5x slower than the GEMV on
# the SAME weight read -> register spill from the (BK,BN) product tile is the
# suspect. v5 keeps the GEMV's register shape: wv (BK,) once per k-block, then
# a static_range loop over BN batch columns, each a load + multiply + scalar
# reduce, scalars folded into a (BN,) acc via tl.where. Also sweeps BK=512
# (the phase-1 GEMV winner on 7B-size K).
#   run:  ..\.venv312\Scripts\python.exe q13-tune7b-v5.input.py
import glob, time
import torch
import triton
import triton.language as tl
from safetensors import safe_open
import vllm.model_executor.layers.quantization.q13 as q13

DEV = "xpu:0"

@triton.jit
def _gemm_v5(sm32_ptr, nib32_ptr, hi32_ptr, lut_ptr, x_ptr, y_ptr,
             B, M, K: tl.constexpr, BK: tl.constexpr,
             BN: tl.constexpr, CHUNK_SHIFT: tl.constexpr):
    row = tl.program_id(0)
    bb = tl.program_id(1)
    ob = bb * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), tl.float32)
    ktrue = tl.arange(0, BK) < K  # all-true tensor, carries scalar masks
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
        for b in tl.static_range(BN):
            ob_b = bb * BN + b
            xb = tl.load(x_ptr + ob_b * K + k0 + tl.arange(0, BK),
                         mask=ktrue & (ob_b < B), other=0.0).to(tl.float32)
            s = tl.sum(wv * xb, 0)
            acc = tl.where(tl.arange(0, BN) == b, acc + s, acc)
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
    for B in (2, 3, 4, 8):
        x = torch.randn(B, K, device=DEV).to(torch.bfloat16)
        tref = bench(lambda: torch.nn.functional.linear(x, w))
        ref = torch.nn.functional.linear(x.float(), w.float())
        print(f"{want[name]:20s} B={B}  F.linear {tref:7.3f} ms")
        for BN in (2, 4, 8):
            if BN > max(B, 2):
                continue
            for BK in (256, 512):
                if K % BK:
                    continue
                y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
                def run(BN=BN, BK=BK, y=y, B=B, x=x):
                    _gemm_v5[(M, (B + BN - 1) // BN)](
                        sm32, nib32, hi32, lut, x, y, B, M, K=K, BK=BK, BN=BN,
                        CHUNK_SHIFT=q13.CHUNK_SHIFT, num_warps=2)
                t = bench(run)
                rel = (y.float() - ref).abs().max().item() / ref.abs().max().item()
                flag = "ok" if rel < 5e-3 else "**FAIL**"
                print(f"   v5 BN={BN} BK={BK:3d}  {t:7.3f} ms  x{tref/t:4.2f} vs bf16  {flag}")
print("V5 TUNE DONE")
