# ar-wire-r.input.py - price the q12-style wire pack on REAL all-reduce
# payloads (ar-capture2 saved halves). Per tensor: top-16-by-frequency
# exponent coverage (single LUT for the whole payload vs per-1M-chunk LUTs),
# exception fraction, and the implied wire ratio r = 12/16 + frac*48/16.
# Decides whether the wire pack is q12-shaped or needs a wider nibble.
#   run:  ..\.venv312\Scripts\python.exe ar-wire-r.input.py   (CPU only)
import glob, pathlib
import torch

D = pathlib.Path(__file__).with_name("ar-capture2")
files = sorted(D.glob("ar-*.pt"))
print(f"{len(files)} captured halves")
CH = 1 << 20

tot = {"n": 0, "exc1": 0, "excC": 0}
for f in files:
    t = torch.load(f)
    u = (t.reshape(-1).view(torch.int16).to(torch.int32) >> 7) & 0xFF
    n = u.numel()
    c = torch.bincount(u, minlength=256)
    top16 = c.sort(descending=True).values[:16].sum().item()
    exc1 = n - top16
    excC = 0
    for s in range(0, n, CH):
        cc = torch.bincount(u[s:s + CH], minlength=256)
        excC += min(CH, n - s) - cc.sort(descending=True).values[:16].sum().item()
    tot["n"] += n; tot["exc1"] += exc1; tot["excC"] += excC
    r1 = 12 / 16 + (exc1 / n) * 48 / 16
    rC = 12 / 16 + (excC / n) * 48 / 16
    print(f"{f.name}: n={n/1e6:5.1f}M  exc single-LUT {exc1/n:7.3%} (r={r1:.3f})"
          f"  per-chunk {excC/n:7.3%} (r={rC:.3f})")

n = tot["n"]
for tag, e in (("single-LUT", tot["exc1"]), ("per-chunk", tot["excC"])):
    frac = e / n
    r = 12 / 16 + frac * 48 / 16
    print(f"\nOVERALL {tag}: exceptions {frac:.3%} -> wire r = {r:.4f}"
          f"  (weights were 0.015% -> 0.7504)")
print("WIRE-R DONE")
