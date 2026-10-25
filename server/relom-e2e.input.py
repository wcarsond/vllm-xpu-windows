# relom-e2e.input.py - RELOM end-to-end: APPLY the contextual-sparsity skip inside EVERY layer's down_proj and
# see if it survives 28 layers of compounding and changes the actual next TOKEN.
#   run:  ..\.venv312\Scripts\python.exe relom-e2e.input.py
# For each threshold tau, a forward_pre_hook zeros each down_proj input dim below tau*(per-token max) in ALL
# layers. Compare to the clean run on: top-1 next-token agreement, mean KL(base||skip), and perplexity (teacher
# forced NLL) base vs skip. Uniform tau (pessimistic - the per-layer judge would do better, late layers tolerate
# far more). CPU, no VRAM/router conflict. This is the real verdict the isolated per-layer test couldn't give.
import torch, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = r"C:\Users\claude\models-hf\Qwen3-1.7B-bf16"
TAUS = [0.001, 0.005, 0.01, 0.02]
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

def mk(tau):
    def pre(mod, args):
        x = args[0]
        mx = x.abs().amax(dim=-1, keepdim=True) + 1e-12
        return (x * (x.abs() >= tau * mx),) + tuple(args[1:])
    return pre

def run():
    all_logits, all_next = [], []
    with torch.no_grad():
        for p in PROMPTS:
            enc = tok(p, return_tensors="pt")
            lg = model(**enc).logits[0]            # (seq, vocab)
            ids = enc["input_ids"][0]
            all_logits.append(lg[:-1]); all_next.append(ids[1:])
    return torch.cat(all_logits, 0), torch.cat(all_next, 0)

def ppl(logits, nxt):
    lp = torch.log_softmax(logits.float(), -1)
    return float(torch.exp(-lp[torch.arange(len(nxt)), nxt].mean()))

base_lg, nxt = run()
base_arg = base_lg.argmax(-1)
base_p = torch.softmax(base_lg.float(), -1)
base_ppl = ppl(base_lg, nxt)
print("=== RELOM end-to-end | Qwen3-1.7B | skip applied in ALL 28 down_proj | base ppl=%.3f ===" % base_ppl)
print(" tau     top1-agree   mean-KL(base||skip)   skip-ppl   ppl-ratio")
for tau in TAUS:
    hk = [l.mlp.down_proj.register_forward_pre_hook(mk(tau)) for l in model.model.layers]
    sk_lg, _ = run()
    for h in hk: h.remove()
    agree = (sk_lg.argmax(-1) == base_arg).float().mean().item()
    sk_logp = torch.log_softmax(sk_lg.float(), -1)
    kl = (base_p * (torch.log(base_p + 1e-12) - sk_logp)).sum(-1).mean().item()
    sk_ppl = ppl(sk_lg, nxt)
    print(" %5.3f   %7.1f%%     %.4e          %8.3f   %.3fx" %
          (tau, 100*agree, kl, sk_ppl, sk_ppl/base_ppl))
print("\nread: high top1-agree + ppl-ratio near 1.0 = skip survives all layers (RELOM real end-to-end).")
print("uniform tau is pessimistic; a per-layer judge (late layers tolerate far more) would Pareto-beat this.")
