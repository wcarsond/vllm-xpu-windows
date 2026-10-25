# relom-realact.input.py - RELOM's STRONG form on REAL activations (the fair test the Gaussian run couldn't do).
#   run:  ..\.venv312\Scripts\python.exe relom-realact.input.py
# Contextual sparsity lives at the FFN down_proj INPUT = act(gate(x))*up(x). Load Qwen3-1.7B bf16 on CPU (no VRAM,
# no router conflict), hook real prompts, and measure at down_proj:
#   - natural ~0 fraction (SiLU-killed neurons, skippable at ZERO error)
#   - at relative threshold tau: % input-dims skipped and the EXACT linear output rel-error (down_proj is linear
#     in its input, so skip-error is exact). Sweep tau.
# Also report gate_proj INPUT (the hidden state) sparsity for contrast - expected dense.
# If down_proj input is very sparse with low skip-error => RELOM-as-contextual-sparsity is real (vs Gaussian: dead).
import torch, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = r"C:\Users\claude\models-hf\Qwen3-1.7B-bf16"
SAMPLE = [0, 14, 27]
TAUS = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05]
PROMPTS = [
    "The quick brown fox jumps over the lazy dog near the river bank at dawn.",
    "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
    "In 1969, Apollo 11 landed the first humans on the Moon after a four-day journey.",
    "Why does adding a tiny number to a very large number sometimes change nothing at all?",
    "The warehouse conveyor sizes each cabinet frame on the belt, then reconciles the count to the order.",
    "Photosynthesis converts carbon dioxide and water into glucose using energy from sunlight.",
]

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
model.eval()

cap_down = {i: [] for i in SAMPLE}
cap_hidden = {i: [] for i in SAMPLE}
def mk(store, i):
    def pre(mod, args): store[i].append(args[0].detach().reshape(-1, args[0].shape[-1]))
    return pre
hooks = []
for i in SAMPLE:
    mlp = model.model.layers[i].mlp
    hooks.append(mlp.down_proj.register_forward_pre_hook(mk(cap_down, i)))
    hooks.append(mlp.gate_proj.register_forward_pre_hook(mk(cap_hidden, i)))

with torch.no_grad():
    for p in PROMPTS:
        model(**tok(p, return_tensors="pt"))

print("=== RELOM real-activation test | Qwen3-1.7B | down_proj input = FFN intermediate (the sparse site) ===\n")
for i in SAMPLE:
    H = torch.cat(cap_down[i], 0).float()                 # (tokens, intermediate)
    W = model.model.layers[i].mlp.down_proj.weight.detach().float()   # (hidden, intermediate)
    full = H @ W.T
    hid = torch.cat(cap_hidden[i], 0).float()
    nat = (H.abs() < 1e-6).float().mean().item()
    hid_nat = (hid.abs() < 1e-6).float().mean().item()
    print("--- layer %d | tokens=%d  intermediate=%d  hidden=%d ---" % (i, H.shape[0], H.shape[1], hid.shape[1]))
    print("    natural ~0 (free skip): down_proj input=%4.1f%%   gate_proj input(hidden)=%4.1f%%" %
          (100*nat, 100*hid_nat))
    print("    tau     dims-skipped   output-rel-err")
    mx = H.abs().max(1, keepdim=True).values + 1e-12
    for tau in TAUS:
        mask = H.abs() >= tau * mx
        sk = (~mask).float().mean().item()
        out = (H * mask) @ W.T
        re = (full - out).norm() / (full.norm() + 1e-12)
        print("   %5.3f    %6.1f%%       %.4e" % (tau, 100*sk, re.item()))
    print()
print("read: high dims-skipped at low output-rel-err = contextual sparsity is real and skippable (RELOM lives).")
