# ar-analyze.input.py - offline analysis of captured TP all-reduce halves
# (ar-capture). Three questions, answered on real payloads:
# 1. fixed-width eligibility: exponent band per 1M chunk (needs <=32) - does
#    the lossless 13-bit scheme even apply to activations/partial sums?
# 2. RELOM on partial sums: zero each HALF below tau * its row max, ADD the
#    halves, compare against the exact sum - the compounding-into-the-sum
#    risk, measured. Reports zero fraction, bitmap+pack ratio r, sum error.
# 3. where the mass sits per call (early/late layers) - the boost-map angle.
#   run:  ..\.venv312\Scripts\python.exe ar-analyze.input.py
import glob, json, pathlib, re
import torch

D = pathlib.Path(__file__).with_name("ar-capture")
pairs = {}
for f in sorted(D.glob("ar-*.pt")):
    m = re.match(r"ar-(\d+)-rank(\d)\.pt", f.name)
    k, r = int(m.group(1)), int(m.group(2))
    pairs.setdefault(k, {})[r] = f

full = {k: v for k, v in pairs.items() if len(v) == 2}
print(f"{len(full)} paired collectives")

TAUS = (0.001, 0.003, 0.01, 0.03)

print("\n== exponent bands (fixed-width eligibility, per 1M chunk) ==")
worst = 0
for k in sorted(full)[:6]:
    t0 = torch.load(full[k][0]).to(torch.bfloat16)
    u = (t0.reshape(-1).view(torch.int16).to(torch.int32) >> 7) & 0xFF
    bands = []
    for s in range(0, u.numel(), 1 << 20):
        bands.append(int(torch.unique(u[s:s + (1 << 20)]).numel()))
    worst = max(worst, max(bands))
    print(f"call {k:4d}  shape {list(t0.shape)}  bands {bands}")
print(f"worst band: {worst}  ({'fits 32 -> 13-bit applies' if worst <= 32 else '**exceeds 32 -> 13-bit needs fallback/wider LUT**'})")

print("\n== RELOM zeroing of HALVES, error on the SUM (per-row tau) ==")
print("tau      zeroed   r(pack)  relL2(sum)  relMax(sum)   [mean over calls]")
agg = {t: [0.0, 0.0, 0.0, 0.0, 0] for t in TAUS}
for k in sorted(full):
    h = [torch.load(full[k][r]).to(torch.float32) for r in (0, 1)]
    exact = h[0] + h[1]
    en = exact.norm().clamp_min(1e-20)
    emax = exact.abs().max().clamp_min(1e-20)
    for tau in TAUS:
        zs = []
        zfrac = 0.0
        for t in h:
            rmax = t.abs().amax(dim=-1, keepdim=True).clamp_min(1e-20)
            mask = t.abs() >= tau * rmax
            zs.append(t * mask)
            zfrac += (1 - mask.float().mean().item()) / 2
        approx = zs[0] + zs[1]
        relL2 = ((approx - exact).norm() / en).item()
        relMax = ((approx - exact).abs().max() / emax).item()
        r = 1 / 16 + (1 - zfrac)
        a = agg[tau]
        a[0] += zfrac; a[1] += r; a[2] += relL2; a[3] += relMax; a[4] += 1
for tau in TAUS:
    z, r, l2, mx, n = agg[tau]
    print(f"{tau:<8g} {z/n:6.1%}  {r/n:7.3f}  {l2/n:10.2e}  {mx/n:10.2e}")

print("\n== per-call zeroed fraction at tau=0.003 (layer spread) ==")
for k in sorted(full):
    h = [torch.load(full[k][r]).to(torch.float32) for r in (0, 1)]
    zf = 0.0
    for t in h:
        rmax = t.abs().amax(dim=-1, keepdim=True).clamp_min(1e-20)
        zf += (t.abs() < 0.003 * rmax).float().mean().item() / 2
    print(f"call {k:4d}: {zf:6.1%} zeroable")
print("ANALYZE DONE")
