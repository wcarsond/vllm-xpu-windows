# q13-tune7b-v6.input.py - Carson's challenge: "fast with one => at least as
# fast with two or three." Structural audit says he has a point: the GEMV
# defers its reduction (elementwise acc down K, ONE tl.sum at the end) while
# every batched variant so far (v3/v4/v5) paid a cross-lane tl.sum per
# k-block. v6 = the GEMV's exact shape, BN deep: acc is (BN, BK), the loop is
# pure elementwise fma, the reduction happens once after the loop. Marginal
# cost per extra column = one load + one fma per element.
#   run:  ..\.venv312\Scripts\python.exe q13-tune7b-v6.input.py
import glob, time
import torch
import triton
import triton.language as tl
from safetensors import safe_open
import vllm.model_executor.layers.quantization.q13 as q13

DEV = "xpu:0"

@triton.jit
def _gemm_v6(sm32_ptr, nib32_ptr, hi32_ptr, lut_ptr, x_ptr, y_ptr,
             B, M, K: tl.constexpr, BK: tl.constexpr,
             BN: tl.constexpr, CHUNK_SHIFT: tl.constexpr):
    row = tl.program_id(0)
    bb = tl.program_id(1)
    ob = bb * BN + tl.arange(0, BN)
    bmask = ob < B
    acc = tl.zeros((BN, BK), tl.float32)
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
        acc += wv[None, :] * xt          # elementwise only - no reduce here
    out = tl.sum(acc, axis=1)            # ONE reduction, after the K loop
    tl.store(y_ptr + ob * M + row, out.to(tl.bfloat16), mask=bmask)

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
    # GEMV reference point: the speed "one" gets
    xg = torch.randn(1, K, device=DEV).to(torch.bfloat16)
    yg = torch.empty(1, M, dtype=torch.bfloat16, device=DEV)
    BKg = 512 if K % 512 == 0 else 128
    tg = bench(lambda: q13._gemv_q13[(M,)](sm32, nib32, hi32, lut, xg, yg,
                                           K=K, BK=BKg,
                                           CHUNK_SHIFT=q13.CHUNK_SHIFT,
                                           num_warps=2))
    print(f"{want[name]:20s} GEMV B=1 (BK={BKg}): {tg:7.3f} ms")
    for B in (2, 3, 4, 8, 16):
        x = torch.randn(B, K, device=DEV).to(torch.bfloat16)
        tref = bench(lambda: torch.nn.functional.linear(x, w))
        ref = torch.nn.functional.linear(x.float(), w.float())
        print(f"{want[name]:20s} B={B:2d}  F.linear {tref:7.3f} ms")
        for BN in (2, 4, 8, 16):
            if BN > B + 1:
                continue
            for BK in (128, 256, 512):
                if K % BK:
                    continue
                for nw in (1, 2, 4):
                    y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
                    def run(BN=BN, BK=BK, nw=nw, y=y, B=B, x=x):
                        _gemm_v6[(M, (B + BN - 1) // BN)](
                            sm32, nib32, hi32, lut, x, y, B, M, K=K, BK=BK,
                            BN=BN, CHUNK_SHIFT=q13.CHUNK_SHIFT, num_warps=nw)
                    try:
                        t = bench(run)
                    except Exception as ex:
                        print(f"   v6 BN={BN:2d} BK={BK:3d} w={nw}  FAIL: {str(ex)[:50]}")
                        continue
                    rel = (y.float() - ref).abs().max().item() / ref.abs().max().item()
                    flag = "ok" if rel < 5e-3 else "**FAIL**"
                    print(f"   v6 BN={BN:2d} BK={BK:3d} w={nw}  {t:7.3f} ms"
                          f"  x{tref/t:4.2f} vs bf16  (x{tg/t:4.2f} vs own GEMV)  {flag}")
print("V6 TUNE DONE")
