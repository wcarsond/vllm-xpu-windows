# relom-judge.input.py - descend the J-curve: tune the per-layer RELOM judge against the END-TO-END objective
# (token agreement), not the local isolated-error proxy that over-skipped. Sweep the per-layer budget knob low
# enough to find where end-to-end agreement hits ~99%, and report the AGGREGATE skip there = the real headline.
#   run:  ..\.venv312\Scripts\python.exe relom-judge.input.py
# Per-layer shape from isolated-error budget b (late layers get big tau, early small); b is the global knob;
# we read the frontier (aggregate skip, top1-agree, ppl) across b. NOTE: budget-knob descent is the cheap version;
# full greedy per-layer-vs-e2e would Pareto-improve but needs many more forward passes (GPU, not CPU-interactive).
import torch, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = r"C:\Users\claude\models-hf\Qwen3-1.7B-bf16"
BUDGETS = [0.0005, 0.001, 0.002, 0.004, 0.008, 0.02]
TAU_GRID = np.concatenate([[0.0], np.logspace(-4, -0.7, 24)])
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

cap = {i: [] for i in range(NL)}
def mk_cap(i):
    def pre(mod, args): cap[i].append(args[0].detach().reshape(-1, args[0].shape[-1]))
    return pre
hk = [model.model.layers[i].mlp.down_proj.register_forward_pre_hook(mk_cap(i)) for i in range(NL)]
with torch.no_grad():
    for p in PROMPTS: model(**tok(p, return_tensors="pt"))
for h in hk: h.remove()
Hs = {i: torch.cat(cap[i], 0).float() for i in range(NL)}
Ws = {i: model.model.layers[i].mlp.down_proj.weight.detach().float() for i in range(NL)}

def choose_tau(H, W, budget):
    full = H @ W.T; fn = full.norm() + 1e-12
    mx = H.abs().amax(1, keepdim=True) + 1e-12
    best_t, best_sk = 0.0, 0.0
    for tau in TAU_GRID:
        mask = H.abs() >= tau * mx
        re = float(((H * mask) @ W.T - full).norm() / fn)
        if re <= budget and tau >= best_t:
            best_t, best_sk = tau, float((~mask).float().mean())
    return best_t, best_sk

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

base, nxt = run_hooked(None); base_arg = base.argmax(-1); base_ppl = ppl(base, nxt)
print("=== RELOM judge tuned vs END-TO-END | Qwen3-1.7B | base ppl=%.3f ===" % base_ppl)
print("  per-layer b   agg-skip   top1-agree   ppl-ratio   (headline = skip at >=99%% agree)")
for b in BUDGETS:
    taus = {}; sks = []
    for i in range(NL):
        t, sk = choose_tau(Hs[i], Ws[i], b); taus[i] = t; sks.append(sk)
    lg, _ = run_hooked(taus)
    agree = (lg.argmax(-1) == base_arg).float().mean().item()
    pr = ppl(lg, nxt) / base_ppl
    flag = "  <== 99%+ fidelity" if agree >= 0.99 else ""
    print("   %6.4f     %6.1f%%    %7.1f%%     %.3fx%s" % (b, 100*np.mean(sks), 100*agree, pr, flag))
print("\nread: the highest agg-skip row that still holds >=99%% agree is the honest headline. budget-knob descent;")
print("a full greedy per-layer-vs-e2e tune would push the frontier further but needs many more forward passes.")
