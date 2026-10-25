# q13-tune7b-dot.input.py - the tl.dot GEMM. v5 showed the small-B wall is
# issue-bound: unpack ALU + per-column fma/tl.sum reductions compete for the
# same vector lanes, so time grows ~linearly in B. tl.dot moves the
# multiply-reduce onto the XMX engines; the vector ALUs keep the unpack.
# Tile: (BM, BK) weights unpacked in-register to bf16, x loaded (BN, BK),
# acc fp32 (BM, BN). Requires M % BM == 0 and K % BK == 0 (true for the 7B
# and the 0.5B linears). Sweeps B from decode (2,3,8) to prefill (64, 256).
#   run:  ..\.venv312\Scripts\python.exe q13-tune7b-dot.input.py
import glob, time
import torch
import triton
import triton.language as tl
from safetensors import safe_open
import vllm.model_executor.layers.quantization.q13 as q13

DEV = "xpu:0"

@triton.jit
def _gemm_dot(sm32_ptr, nib32_ptr, hi32_ptr, lut_ptr, x_ptr, y_ptr,
              B, M, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
              BN: tl.constexpr, CHUNK_SHIFT: tl.constexpr):
    pm = tl.program_id(0)
    pb = tl.program_id(1)
    rows = pm * BM + tl.arange(0, BM)
    ob = pb * BN + tl.arange(0, BN)
    bmask = ob < B
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        base = rows * K + k0                                   # (BM,)
        i = base[:, None] + tl.arange(0, BK)[None, :]          # (BM, BK)
        w4 = tl.load(sm32_ptr + (base[:, None] >> 2) + tl.arange(0, BK // 4)[None, :])
        sm = tl.reshape(w4[:, :, None] >> ((tl.arange(0, 4) * 8)[None, None, :]),
                        (BM, BK)) & 0xFF
        w8 = tl.load(nib32_ptr + (base[:, None] >> 3) + tl.arange(0, BK // 8)[None, :])
        nb = tl.reshape(w8[:, :, None] >> ((tl.arange(0, 8) * 4)[None, None, :]),
                        (BM, BK)) & 0xF
        w32 = tl.load(hi32_ptr + (base[:, None] >> 5) + tl.arange(0, BK // 32)[None, :])
        hb = tl.reshape(w32[:, :, None] >> (tl.arange(0, 32)[None, None, :]),
                        (BM, BK)) & 1
        idx = nb | (hb << 4)
        e = tl.load(lut_ptr + ((i >> CHUNK_SHIFT) << 5) + idx)
        u = ((sm >> 7) << 15) | (e << 7) | (sm & 0x7F)
        wt = u.to(tl.int16).to(tl.bfloat16, bitcast=True)      # (BM, BK) bf16
        xt = tl.load(x_ptr + ob[:, None] * K + (k0 + tl.arange(0, BK))[None, :],
                     mask=bmask[:, None], other=0.0)           # (BN, BK) bf16
        acc += tl.dot(wt, tl.trans(xt), out_dtype=tl.float32)  # (BM, BN)
    tl.store(y_ptr + ob[None, :] * M + rows[:, None], acc.to(tl.bfloat16),
             mask=bmask[None, :])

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
        for BM in (16, 32):
            if M % BM:
                continue
            for BK in (32, 64):
                for BN in (16, 32):
                    if BN > 16 and B <= 16:
                        continue
                    for nw in (4, 8):
                        y = torch.empty(B, M, dtype=torch.bfloat16, device=DEV)
                        def run(BM=BM, BK=BK, BN=BN, nw=nw, y=y, B=B, x=x):
                            _gemm_dot[(M // BM, (B + BN - 1) // BN)](
                                sm32, nib32, hi32, lut, x, y, B, M,
                                K=K, BM=BM, BK=BK, BN=BN,
                                CHUNK_SHIFT=q13.CHUNK_SHIFT, num_warps=nw)
                        try:
                            t = bench(run)
                        except Exception as ex:
                            print(f"   dot BM={BM} BK={BK} BN={BN} w={nw}  COMPILE/RUN FAIL: {str(ex)[:60]}")
                            continue
                        rel = (y.float() - ref).abs().max().item() / ref.abs().max().item()
                        flag = "ok" if rel < 5e-3 else "**FAIL**"
                        print(f"   dot BM={BM} BK={BK} BN={BN} w={nw}  {t:7.3f} ms  x{tref/t:4.2f} vs bf16  {flag}")
print("DOT TUNE DONE")
