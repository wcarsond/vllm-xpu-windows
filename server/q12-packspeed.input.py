# q12-packspeed.input.py - the vectorized pack, proven: round-trip EXACT on
# real tensors (cpu + xpu) and pack TIME on both devices. The old python
# chunk loop packed the whole 7B in ~90 s of CPU (the hostload tax); the
# batched version should be seconds. Carson's framing made it obvious:
# chunks "wrap up together, they don't run together" - and batched tensor
# ops are the strongest form of that.
#   run:  ..\.venv312\Scripts\python.exe q12-packspeed.input.py
import glob, time
import torch
from safetensors import safe_open
import vllm.model_executor.layers.quantization.q13 as q13

f = sorted(glob.glob(r"C:\Users\claude\models-hf\Qwen2.5-Coder-7B-Instruct\*.safetensors"))
W = {}
for path in f:
    with safe_open(path, framework="pt") as sf:
        for k in ("model.layers.1.mlp.gate_proj.weight",
                  "model.layers.0.mlp.down_proj.weight"):
            if k in sf.keys():
                W[k] = sf.get_tensor(k).to(torch.bfloat16)

for name, w in W.items():
    for dev in ("cpu", "xpu:0"):
        wd = w.to(dev)
        t0 = time.time()
        sm, nib, luts, gpos, val, n, shape = q13._pack_q12(wd)
        if dev != "cpu":
            torch.xpu.synchronize()
        dt = time.time() - t0
        r = q13._unpack_q12(sm, nib, luts, gpos, val, n, shape)
        ok = bool((wd.view(torch.int16).cpu().numpy()
                   == r.view(torch.int16).cpu().numpy()).all())
        print(f"{name.split('.')[-2]:10s} {dev:6s} pack {dt:6.3f} s  "
              f"{'EXACT' if ok else '**FAIL**'}  ({gpos.numel()} exc, "
              f"{100.0*gpos.numel()/n:.4f}%)  luts {tuple(luts.shape)}")

# whole-7B CPU projection from the big tensor's rate
big = W["model.layers.1.mlp.gate_proj.weight"]
t0 = time.time()
q13._pack_q12(big)
rate = big.numel() / (time.time() - t0)
print(f"\nCPU rate {rate/1e6:.0f} M wt/s -> whole 7B (7.62B) projected "
      f"{7.62e9/rate:.1f} s (loop version was ~90 s)")
print("PACKSPEED DONE")
