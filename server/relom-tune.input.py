# relom-tune.input.py - MEASURE the per-layer RELOM judge (the static, offline, no-training kind).
#   run:  ..\.venv312\Scripts\python.exe relom-tune.input.py
# Pass 1: capture every layer's down_proj input, and for each layer pick the LARGEST tau whose isolated output
#         rel-err <= budget. Record per-layer tau + skip%.  (This IS the judge's config - a calibration, measured.)
# Pass 2: apply those per-layer taus together, measure end-to-end top-1 agreement + ppl + AGGREGATE skip%.
# Headline: "skip X% of down_proj input dims at Y% token fidelity" - the number the uniform-tau run couldn't give.
import torch, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = r"C:\Users\claude\models-hf\Qwen3-1.7B-bf16"
BUDGETS = [0.02, 0.05]          # per-layer isolated rel-err budgets to calibrate against
TAU_GRID = np.concatenate([[0.0], np.logspace(-4, -0.7, 24)])   # up to ~0.2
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
NL = len(model.model.layers)

# ---- Pass 1: capture down_proj inputs for all layers ----
cap = {i: [] for i in range(NL)}
def mk_cap(i):
    def pre(mod, args): cap[i].append(args[0].detach().reshape(-1, args[0].shape[-1]))
    return pre
hk = [model.model.layers[i].mlp.down_proj.register_forward_pre_hook(mk_cap(i)) for i in range(NL)]
with torch.no_grad():
    for p in PROMPTS: model(**tok(p, return_tensors="pt"))
for h in hk: h.remove()

def skip_err(H, W, tau):
    mx = H.abs().amax(1, keepdim=True) + 1e-12
    mask = H.abs() >= tau * mx
    out = (H * mask) @ W.T
    full = H @ W.T
    return float((~mask).float().mean()), float((full - out).norm() / (full.norm() + 1e-12))

def choose_tau(H, W, budget):
    best_tau, best_sk = 0.0, 0.0
    for tau in TAU_GRID:
        sk, re = skip_err(H, W, tau)
        if re <= budget and tau >= best_tau:
            best_tau, best_sk = tau, sk
    return best_tau, best_sk

# baseline logits
def run_hooked(taus=None):
    hh = []
    if taus is not None:
        def mk(i):
            def pre(mod, args):
                x = args[0]; mx = x.abs().amax(-1, keepdim=True) + 1e-12
                return (x * (x.abs() >= taus[i] * mx),) + tuple(args[1:])
            return pre
        hh = [model.model.layers[i].mlp.down_proj.register_forward_pre_hook(mk(i)) for i in range(NL)]
    lo, nx = [], []
    with torch.no_grad():
        for p in PROMPTS:
            enc = tok(p, return_tensors="pt"); lg = model(**enc).logits[0]; ids = enc["input_ids"][0]
            lo.append(lg[:-1]); nx.append(ids[1:])
    for h in hh: h.remove()
    return torch.cat(lo, 0), torch.cat(nx, 0)

def ppl(lg, nx):
    lp = torch.log_softmax(lg.float(), -1); return float(torch.exp(-lp[torch.arange(len(nx)), nx].mean()))

Hs = {i: torch.cat(cap[i], 0).float() for i in range(NL)}
Ws = {i: model.model.layers[i].mlp.down_proj.weight.detach().float() for i in range(NL)}
base, nxt = run_hooked(None); base_arg = base.argmax(-1); base_ppl = ppl(base, nxt)

print("=== RELOM per-layer judge, MEASURED | Qwen3-1.7B | base ppl=%.3f ===" % base_ppl)
for budget in BUDGETS:
    taus = {}; sks = []
    for i in range(NL):
        t, sk = choose_tau(Hs[i], Ws[i], budget)
        taus[i] = t; sks.append(sk)
    sk_lg, _ = run_hooked(taus)
    agree = (sk_lg.argmax(-1) == base_arg).float().mean().item()
    e2e_ppl = ppl(sk_lg, nxt)
    lo_sk, hi_sk = 100*min(sks), 100*max(sks)
    print("\n per-layer budget=%.0f%% isolated err:" % (100*budget))
    print("   AGGREGATE down_proj dims skipped = %.1f%%   (per-layer range %.0f%%..%.0f%%)" %
          (100*np.mean(sks), lo_sk, hi_sk))
    print("   end-to-end: top1-agree=%.1f%%   ppl=%.3f (%.3fx)" % (100*agree, e2e_ppl, e2e_ppl/base_ppl))
    print("   tau by depth (every 4th layer): " +
          " ".join("L%d=%.3f" % (i, taus[i]) for i in range(0, NL, 4)))
print("\nread: the per-layer judge is just this sweep - a calibration, not a trained model. Aggregate skip at")
print("fixed fidelity is the headline; note late layers get big tau (sparse), early layers small (busy).")
