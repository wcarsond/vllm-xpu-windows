# q13-unit.input.py - unit-test the torch pack/unpack inside vllm q13.py (the fresh code the smoke exposed):
# round-trip real 0.5B linear weights + a pad-path tensor + a QKV-shaped one, on cpu AND xpu, bitwise.
#   run:  ..\.venv312\Scripts\python.exe q13-unit.input.py
import glob
import numpy as np
import torch
from safetensors import safe_open
from vllm.model_executor.layers.quantization.q13 import _pack_q13, _unpack_q13

def rt(w, tag):
    sm, nib, hi, luts, n, shape = _pack_q13(w)
    r = _unpack_q13(sm, nib, hi, luts, n, shape)
    a = w.view(torch.int16).cpu().numpy()
    b = r.view(torch.int16).cpu().numpy()
    ok = bool((a == b).all())
    bad = int((a != b).sum())
    print("%-34s %s  (%d/%d mismatched)" % (tag, "EXACT" if ok else "**FAIL**", bad, a.size))
    return ok

f = sorted(glob.glob(r"C:\Users\claude\models-hf\Qwen2.5-0.5B-Instruct\*.safetensors"))[0]
with safe_open(f, framework="pt") as sf:
    names = [k for k in sf.keys() if k.endswith("proj.weight")][:3]
    for name in names:
        w = sf.get_tensor(name).to(torch.bfloat16)
        rt(w.cpu(), name + " [cpu]")
        rt(w.to("xpu:0"), name + " [xpu]")

rng = np.random.default_rng(0)
odd = torch.from_numpy(rng.normal(0, 0.02, 1000003).astype(np.float32)).to(torch.bfloat16)
rt(odd.cpu(), "odd-size n=1000003 (pad path) [cpu]")
rt(odd.to("xpu:0"), "odd-size n=1000003 (pad path) [xpu]")
big = torch.from_numpy(rng.normal(0, 0.02, 3 * (1 << 20) + 4096).astype(np.float32)).to(torch.bfloat16).reshape(-1)
rt(big.to("xpu:0"), "multi-chunk 3M+4096 [xpu]")
