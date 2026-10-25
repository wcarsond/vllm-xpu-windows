# kv-quant.input.py - ITEM 2: real-time KV-cache quantization. Fake-quantize the K and V projections on the fly
# (per-token symmetric to B bits), sweep B, measure end-to-end top-1 token agreement + perplexity vs full KV.
#   run:  ..\.venv312\Scripts\python.exe kv-quant.input.py
# KV at B bits = B/16 of the fp16 KV footprint - this is the thing that eats VRAM as a conversation gets long.
# Per-token-vector quant (first approximation; real KV-quant often per-channel for K). CPU, no VRAM/router conflict.
import torch, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = r"C:\Users\claude\models-hf\Qwen3-1.7B-bf16"
BITS = [8, 4, 3, 2]
PROMPTS = [
    "The quick brown fox jumps over the lazy dog near the river bank at dawn.",
    "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
    "In 1969, Apollo 11 landed the first humans on the Moon after a four-day journey.",
    "The warehouse conveyor sizes each cabinet frame on the belt, then reconciles the count to the order.",
    "Photosynthesis converts carbon dioxide and water into glucose using energy from sunlight.",
]

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
model.eval()

def fakequant(x, B):
    amax = x.abs().amax(dim=-1, keepdim=True) + 1e-12
    q = (2 ** (B - 1)) - 1
    scale = amax / q
    return torch.clamp(torch.round(x / scale), -q, q) * scale

def mk(B):
    def post(mod, args, out):
        return fakequant(out, B)
    return post

def run():
    lo, nx = [], []
    with torch.no_grad():
        for p in PROMPTS:
            enc = tok(p, return_tensors="pt")
            lg = model(**enc).logits[0]
            ids = enc["input_ids"][0]
            lo.append(lg[:-1]); nx.append(ids[1:])
    return torch.cat(lo, 0), torch.cat(nx, 0)

def ppl(lg, nx):
    lp = torch.log_softmax(lg.float(), -1)
    return float(torch.exp(-lp[torch.arange(len(nx)), nx].mean()))

base, nxt = run()
base_arg = base.argmax(-1); base_ppl = ppl(base, nxt)
print("=== real-time KV quant | Qwen3-1.7B | per-token K&V | base ppl=%.3f ===" % base_ppl)
print("  bits   KV-footprint   top1-agree   skip-ppl   ppl-ratio")
for B in BITS:
    hk = []
    for l in model.model.layers:
        hk.append(l.self_attn.k_proj.register_forward_hook(mk(B)))
        hk.append(l.self_attn.v_proj.register_forward_hook(mk(B)))
    sk, _ = run()
    for h in hk: h.remove()
    agree = (sk.argmax(-1) == base_arg).float().mean().item()
    skp = ppl(sk, nxt)
    print("  %4d    %5.1f%% of fp16   %7.1f%%    %8.3f   %.3fx" %
          (B, 100.0 * B / 16.0, 100 * agree, skp, skp / base_ppl))
print("\nread: high agree + ppl-ratio ~1.0 at low bits = KV quantizes cheap (real-time KV quant wins VRAM).")
