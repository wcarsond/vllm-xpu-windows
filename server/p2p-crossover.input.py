# p2p-crossover.input.py - SIZE the inter-card-zip thesis AND the RELOM+rANS stack, before building the kernel.
#   run:  ..\.venv312\Scripts\python.exe p2p-crossover.input.py
# 1) measure rANS bits/wt on real ACTIVATIONS (the P2P payload), lossless (tau=0) and with RELOM-zeroing (tau>0,
#    lossy: zero per-vector elements below tau*max -> floods zeros -> rANS crushes them). RELOM is a cheap
#    threshold+mask, so it folds into the codec for free; question is how much extra compression it buys.
# 2) crossover: required GPU codec throughput T_min = 2*pcie/(1-r) per PCIe tier. Slower PCIe -> lower T_min = the
#    consumer unlock. Uses the RELOM+rANS r to show the stacked gain.
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rans import code_plane

MODEL = r"C:\Users\claude\models-hf\Qwen3-1.7B-bf16"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16); model.eval()

caps = []
def pre(mod, args): caps.append(args[0].detach().reshape(-1, args[0].shape[-1]))
h = [model.model.layers[i].register_forward_pre_hook(pre) for i in (6, 14, 22)]
with torch.no_grad():
    model(**tok("The warehouse conveyor sizes each cabinet frame on the belt and reconciles the count to the order. "
                "Why does adding a tiny number to a very large number change nothing?", return_tensors="pt"))
for x in h: x.remove()
A = torch.cat(caps, 0).float()                      # (tokens, hidden), fp32 for masking
A = A[:400]                                          # cap rows (scalar rANS is slow)

def ratio_at(tau):
    mx = A.abs().amax(1, keepdim=True) + 1e-12
    masked = torch.where(A.abs() >= tau * mx, A, torch.zeros_like(A)) if tau > 0 else A
    zf = float((masked == 0).float().mean())
    u = masked.to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().reshape(-1).view(np.uint16)
    sign = np.packbits(((u >> 15) & 1).astype(np.uint8)); exp = ((u >> 7) & 0xFF).astype(np.uint8); mant = (u & 0x7F).astype(np.uint8)
    n = u.size; bits = 0.0; ok = True
    for pl in (sign, exp, mant):
        b, o = code_plane(pl); bits += b * 8 / n; ok &= o
    return bits, zf, ok

print("=== P2P payload: RELOM + rANS on real activations (Qwen3-1.7B, %d vecs) ===" % A.shape[0])
print(" tau     zeroed    bits/wt   r=comp/16   lossless-at-tau0   note")
best_r = None
for tau in [0.0, 0.003, 0.01, 0.03]:
    bits, zf, ok = ratio_at(tau)
    r = bits / 16.0
    if tau == 0.0: best_r = r
    tag = "lossless baseline" if tau == 0 else "lossy (RELOM-zeroed)"
    print("  %5.3f   %5.1f%%    %6.3f    %6.3f      %s   %s" %
          (tau, 100*zf, bits, r, "EXACT" if ok else "FAIL", tag))

print("\n=== crossover: required GPU codec throughput T_min = 2*pcie/(1-r), r=%.3f (lossless) ===" % best_r)
print("  PCIe tier       link GB/s   T_min GB/s   GPU rANS (~100-300 GB/s) wins?")
for name, bw in [("gen3 x4", 3.9), ("gen3 x8", 7.9), ("gen3 x16", 15.8),
                 ("gen4 x16", 31.5), ("gen5 x16", 63.0)]:
    tmin = 2 * bw / (1 - best_r)
    v = "YES - easy" if tmin < 100 else ("maybe" if tmin < 300 else "no - link too fast")
    print("  %-13s   %6.1f      %7.1f       %s" % (name, bw, tmin, v))
print("\nRELOM lowers r further (lossy) -> lowers T_min -> widens the unlock. consumer/slow PCIe is where it wins.")
