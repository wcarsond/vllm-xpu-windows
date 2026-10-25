# delta-experts.input.py - measure how well a MoE's experts DELTA-ENCODE, using the clean F16 GPTQ `scales`
# as a reliable proxy for each expert's magnitude structure (no risky int4 dequant).
#   run:  ..\.venv312\Scripts\python.exe delta-experts.input.py
# Per (layer, projection): stack all experts' scale vectors, take the MEAN as the base (center of mass = the
# L2-optimal delta base, per Carson), and report how much energy the shared base explains vs what's left as
# per-expert residual. High "explained" = experts are mostly the shared base = delta-encodes great. Low = each
# expert is its own thing = delta-encodes poorly. Proxy: scales, not full weights - stated plainly.
import glob, os
import numpy as np
from safetensors import safe_open

MODEL = r"C:\Users\claude\models-hf\Qwen3-30B-A3B-GPTQ-Int4"
f = sorted(glob.glob(os.path.join(MODEL, "*.safetensors")))[0]
PROJS = ["gate_proj", "up_proj", "down_proj"]
LAYERS = [0, 5, 20]

print("model: Qwen3-30B-A3B-GPTQ-Int4  (proxy = F16 scales; mean-expert base)")
print("metric: energy explained by shared base = 1 - sum|s_i - mean|^2 / sum|s_i|^2   (1.0 = identical experts)")
print("        rel-residual = mean_i |s_i - mean| / |s_i|   (0 = identical, ~1 = independent)")
print()

with safe_open(f, framework="numpy") as sf:
    keys = set(sf.keys())
    for L in LAYERS:
        # count experts present for this layer
        nexp = 0
        while ("model.layers.%d.mlp.experts.%d.gate_proj.scales" % (L, nexp)) in keys:
            nexp += 1
        if nexp == 0:
            print("layer %d: no experts found" % L); continue
        for proj in PROJS:
            vecs = []
            for e in range(nexp):
                k = "model.layers.%d.mlp.experts.%d.%s.scales" % (L, e, proj)
                if k not in keys:
                    break
                vecs.append(sf.get_tensor(k).astype(np.float32).reshape(-1))
            if not vecs:
                continue
            S = np.stack(vecs)                      # [nexp, D]
            base = S.mean(axis=0)                   # center of mass
            resid = S - base
            explained = 1.0 - (resid ** 2).sum() / (S ** 2).sum()
            rel = np.mean(np.linalg.norm(resid, axis=1) / (np.linalg.norm(S, axis=1) + 1e-9))
            print("layer %2d  %-10s  experts=%-3d  explained-by-base=%5.1f%%   rel-residual=%.3f" %
                  (L, proj, nexp, explained * 100, rel))
    print()
    print("note: scales proxy. Low explained% / high rel-residual => experts diverge => poor delta-encode")
    print("      => consistent with 'from-scratch experts are independently learned'. High => worth a full-dequant check.")
