# q13-top16.input.py - Carson's Factorio sort, measured: if each 1M chunk's
# exponent LUT is sorted by OCCURRENCE, how much do the top-16 exponents
# cover? Weights in the top 16 need only a 4-bit index (no hi bitmap - the
# "5th bit" becomes which memory group the weight files under); the rare
# tail leaves the bus into a per-chunk side list (position + exact value,
# ~48 bits/exception). Decides "Q12x": r = 12/16 + tail * 48/16.
#   run:  ..\.venv312\Scripts\python.exe q13-top16.input.py  (CPU only)
import glob
import torch
from safetensors import safe_open

MODEL = r"C:\Users\claude\models-hf\Qwen2.5-Coder-7B-Instruct"
CHUNK = 1 << 20

tot_w = 0
tot_exc = 0
worst = (1.0, "")
per_tensor = []
for path in sorted(glob.glob(MODEL + r"\*.safetensors")):
    with safe_open(path, framework="pt") as sf:
        for name in sf.keys():
            t = sf.get_tensor(name)
            if t.dtype != torch.bfloat16 or t.dim() != 2:
                continue
            u = (t.reshape(-1).view(torch.int16).to(torch.int32) >> 7) & 0xFF
            n = u.numel()
            exc = 0
            for s in range(0, n, CHUNK):
                c = torch.bincount(u[s:s + CHUNK], minlength=256)
                top16 = c.sort(descending=True).values[:16].sum().item()
                exc += (min(CHUNK, n - s) - top16)
            tot_w += n
            tot_exc += exc
            frac = exc / n
            per_tensor.append((frac, name, n))
            if frac > worst[0] or worst[1] == "":
                worst = (frac, name) if frac > worst[0] else worst

per_tensor.sort(reverse=True)
print("worst 8 tensors by exception fraction (beyond top-16 exponents/chunk):")
for frac, name, n in per_tensor[:8]:
    print(f"  {frac:8.4%}  {name}  ({n/1e6:.1f}M)")
frac = tot_exc / tot_w
bits = 12 + frac * 48
print(f"\nmodel-wide: {tot_w/1e9:.2f}B weights, exception fraction {frac:.4%}")
print(f"Q12x bits/weight = 12 + {frac:.4%}*48 = {bits:.3f}  ->  r = {bits/16:.4f}")
print(f"(Q13 today: 13 bits, r = 0.8125; floor was 10.6)")
print("TOP16 DONE")
