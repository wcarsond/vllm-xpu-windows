# dequant-delta.input.py - full-weight expert delta-encodability, with a SCALES GATE so we never ship garbage.
#   run:  ..\.venv312\Scripts\python.exe dequant-delta.input.py
# Hand-dequant layer-5 gate_proj for all 128 experts (standard GPTQ int4), but VERIFY the dequant against the
# known F16 scales (Carson's differential check): the result must come out ~zero-centered per group (the
# zero-point convention is right) and its per-group magnitude must track the stored scales. If the gate fails,
# we print FAIL and no delta numbers. If it passes, we measure full-weight sharing vs the 96.5% scales proxy.
import glob, os
import numpy as np
from safetensors import safe_open

MODEL = r"C:\Users\claude\models-hf\Qwen3-30B-A3B-GPTQ-Int4"
F = sorted(glob.glob(os.path.join(MODEL, "*.safetensors")))[0]
L, PROJ, NEXP = 5, "gate_proj", 128


def unpack_i4_rows(qweight):          # [in//8, out] int32 -> [in, out] codes 0..15, 8 vals per int32 along dim0
    q = qweight.astype(np.uint32)
    out = np.empty((q.shape[0] * 8, q.shape[1]), dtype=np.uint8)
    for i in range(8):
        out[i::8] = (q >> (4 * i)) & 0xF
    return out


def unpack_i4_cols(qzeros):           # [groups, out//8] int32 -> [groups, out] codes 0..15, 8 vals per int32 along dim1
    q = qzeros.astype(np.uint32)
    out = np.empty((q.shape[0], q.shape[1] * 8), dtype=np.uint8)
    for i in range(8):
        out[:, i::8] = (q >> (4 * i)) & 0xF
    return out


def dequant_expert(sf, e, plus_one):
    base = "model.layers.%d.mlp.experts.%d.%s" % (L, e, PROJ)
    codes = unpack_i4_rows(sf.get_tensor(base + ".qweight")).astype(np.float32)   # [in, out]
    zeros = unpack_i4_cols(sf.get_tensor(base + ".qzeros")).astype(np.float32)    # [groups, out]
    scales = sf.get_tensor(base + ".scales").astype(np.float32)                   # [groups, out]
    g_idx = sf.get_tensor(base + ".g_idx").astype(np.int64)                       # [in]
    z = zeros[g_idx] + (1.0 if plus_one else 0.0)                                 # [in, out]
    s = scales[g_idx]                                                             # [in, out]
    return (codes - z) * s, scales


with safe_open(F, framework="numpy") as sf:
    # --- GATE: pick the zero-point convention that yields ~zero-centered weights, on expert 0 ---
    best = None
    for plus_one in (True, False):
        W0, sc0 = dequant_expert(sf, 0, plus_one)
        center = abs(W0.mean()) / (W0.std() + 1e-9)        # ~0 if correctly centered
        if best is None or center < best[0]:
            best = (center, plus_one, W0, sc0)
    center, plus_one, W0, sc0 = best
    gate_center_ok = center < 0.15                          # mean should be well under one std
    # scales-consistency: per-column max|W| should track ~ scale * (code span ~7)
    approx = np.abs(W0).max(axis=0) / (sc0.max(axis=0) + 1e-9)   # expect ~7-8
    gate_scale_ok = 2.0 < np.median(approx) < 12.0
    print("GATE: zero-point '+1'=%s  center-ratio=%.3f (<0.15 ok)  scale-track-median=%.2f (2..12 ok)"
          % (plus_one, center, np.median(approx)))
    if not (gate_center_ok and gate_scale_ok):
        print("GATE FAILED - dequant not trustworthy. Not reporting delta numbers (no garbage).")
        raise SystemExit(1)
    print("GATE PASSED - dequant reproduces the stored scales. Measuring full-weight sharing.\n")

    # --- measure: full-weight delta-encodability vs mean expert ---
    vecs = []
    for e in range(NEXP):
        W, _ = dequant_expert(sf, e, plus_one)
        vecs.append(W.reshape(-1))
    S = np.stack(vecs)
    base = S.mean(axis=0)
    resid = S - base
    explained = 1.0 - (resid ** 2).sum() / (S ** 2).sum()
    rel = float(np.mean(np.linalg.norm(resid, axis=1) / (np.linalg.norm(S, axis=1) + 1e-9)))
    print("layer %d %s  experts=%d  FULL-WEIGHT explained-by-base=%.1f%%  rel-residual=%.3f"
          % (L, PROJ, NEXP, explained * 100, rel))
    print("compare: SCALES-proxy said ~96.5%% explained for this layer/proj.")
    print("read: if full-weight explained is also high -> experts truly share a base (delta-encode for real);")
    print("      if much lower than 96.5%% -> only the magnitude/exponent shared, mantissa/pattern diverges.")
