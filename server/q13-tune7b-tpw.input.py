# q13-tune7b-tpw.input.py - the last unturned knob: threads_per_warp (XPU
# subgroup size, 16 vs 32). Tested on the GEMV (best known config) and v6
# (BN=2/4, w=1, the small-B best) on the gate tensor. If this moves nothing,
# the kernel-level knob space is exhausted and the B>=2 answer is routing
# (unpack-to-scratch + oneDNN), not more Triton.
#   run:  ..\.venv312\Scripts\python.exe q13-tune7b-tpw.input.py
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
        acc += wv[None, :] * xt
    out = tl.sum(acc, axis=1)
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

f = sorted(glob.glob(r"C:\Users\claude\models-hf\Qwen2.5-Coder-7B-Instruct\*.safetensors"))
w = None
for path in f:
    with safe_open(path, framework="pt") as sf:
        if "model.layers.0.mlp.gate_proj.weight" in sf.keys():
            w = sf.get_tensor("model.layers.0.mlp.gate_proj.weight").to(torch.bfloat16).to(DEV)
M, K = w.shape
sm, nib, hi, luts, n, shape = q13._pack_q13(w)
sm32, nib32, hi32 = sm.view(torch.int32), nib.view(torch.int32), hi.view(torch.int32)
lut = luts.reshape(-1).contiguous()

x1 = torch.randn(1, K, device=DEV).to(torch.bfloat16)
t_lin1 = bench(lambda: torch.nn.functional.linear(x1, w))
print(f"gate F.linear B=1: {t_lin1:7.3f} ms")
for tpw in (16, 32):
    for nw in (1, 2, 4):
        y = torch.empty(1, M, dtype=torch.bfloat16, device=DEV)
        try:
            t = bench(lambda tpw=tpw, nw=nw, y=y: q13._gemv_q13[(M,)](
                sm32, nib32, hi32, lut, x1, y, K=K, BK=512,
                CHUNK_SHIFT=q13.CHUNK_SHIFT, num_warps=nw, warp_size=tpw))
            ref = torch.nn.functional.linear(x1.float(), w.float())
            rel = (y.float() - ref).abs().max().item() / ref.abs().max().item()
            print(f"  GEMV BK=512 w={nw} tpw={tpw}: {t:7.3f} ms  x{t_lin1/t:4.2f}"
                  f"  {'ok' if rel < 5e-3 else '**FAIL**'}")
        except Exception as ex:
            print(f"  GEMV w={nw} tpw={tpw}: FAIL {str(ex)[:60]}")

for B, BN in ((2, 2), (3, 4), (4, 4)):
    x = torch.randn(B, K, device=DEV).to(torch.bfloat16)
    t_lin = bench(lambda x=x: torch.nn.functional.linear(x, w))
    ref = torch.nn.functional.linear(x.float(), w.float())
    print(f"gate F.linear B={B}: {t_lin:7.3f} ms")
    for tpw in (16, 32):
        for BK in (128, 256):
            y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
            try:
                t = bench(lambda BK=BK, tpw=tpw, y=y, B=B, x=x, BN=BN: _gemm_v6[
                    (M, (B + BN - 1) // BN)](sm32, nib32, hi32, lut, x, y, B, M,
                                             K=K, BK=BK, BN=BN,
                                             CHUNK_SHIFT=q13.CHUNK_SHIFT,
                                             num_warps=1, warp_size=tpw))
                rel = (y.float() - ref).abs().max().item() / ref.abs().max().item()
                print(f"  v6 BN={BN} BK={BK} w=1 tpw={tpw}: {t:7.3f} ms  x{t_lin/t:4.2f}"
                      f"  {'ok' if rel < 5e-3 else '**FAIL**'}")
            except Exception as ex:
                print(f"  v6 BN={BN} BK={BK} tpw={tpw}: FAIL {str(ex)[:60]}")
print("TPW TUNE DONE")
