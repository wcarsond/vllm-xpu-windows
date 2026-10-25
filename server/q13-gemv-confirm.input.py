# q13-gemv-confirm.input.py - confirm GEMV warp_size=16/num_warps=1 (the
# subgroup knob found 2026-10-25) against the wired config (w=2, subgroup-32
# default) on all three 7B shapes, 200 reps each, before wiring it in.
#   run:  ..\.venv312\Scripts\python.exe q13-gemv-confirm.input.py
import glob, time
import torch
from safetensors import safe_open
import vllm.model_executor.layers.quantization.q13 as q13

DEV = "xpu:0"

def bench(fn, reps=200):
    for _ in range(5):
        fn()
    torch.xpu.synchronize()
    t0 = time.time()
    for _ in range(reps):
        fn()
    torch.xpu.synchronize()
    return (time.time() - t0) / reps * 1e3

f = sorted(glob.glob(r"C:\Users\claude\models-hf\Qwen2.5-Coder-7B-Instruct\*.safetensors"))
want = {"model.layers.0.self_attn.q_proj.weight": "q  (3584x3584)",
        "model.layers.0.mlp.gate_proj.weight": "gate (18944x3584)",
        "model.layers.0.mlp.down_proj.weight": "down (3584x18944)"}
tensors = {}
for path in f:
    with safe_open(path, framework="pt") as sf:
        for k in list(want):
            if k in sf.keys():
                tensors[k] = sf.get_tensor(k).to(torch.bfloat16).to(DEV)

for name, w in tensors.items():
    M, K = w.shape
    sm, nib, hi, luts, n, shape = q13._pack_q13(w)
    sm32, nib32, hi32 = sm.view(torch.int32), nib.view(torch.int32), hi.view(torch.int32)
    lut = luts.reshape(-1).contiguous()
    x = torch.randn(1, K, device=DEV).to(torch.bfloat16)
    BK = 512 if K % 512 == 0 else 128
    tref = bench(lambda: torch.nn.functional.linear(x, w))
    ref = torch.nn.functional.linear(x.float(), w.float())
    print(f"{want[name]:20s} F.linear {tref:7.3f} ms")
    for tag, nw, ws in (("wired  w=2 sg32", 2, 32), ("new    w=1 sg16", 1, 16),
                        ("mix    w=2 sg16", 2, 16), ("mix    w=1 sg32", 1, 32)):
        y = torch.empty(1, M, dtype=torch.bfloat16, device=DEV)
        t = bench(lambda nw=nw, ws=ws, y=y: q13._gemv_q13[(M,)](
            sm32, nib32, hi32, lut, x, y, K=K, BK=BK,
            CHUNK_SHIFT=q13.CHUNK_SHIFT, num_warps=nw, warp_size=ws))
        rel = (y.float() - ref).abs().max().item() / ref.abs().max().item()
        print(f"   {tag}  {t:7.3f} ms  x{tref/t:4.2f}  {'ok' if rel < 5e-3 else '**FAIL**'}")
print("GEMV CONFIRM DONE")
