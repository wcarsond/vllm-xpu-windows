# inspect-upcycled.input.py - learn the key layout of the UPCYCLED Qwen1.5-MoE before running the sharing sweep.
#   run:  ..\.venv312\Scripts\python.exe inspect-upcycled.input.py
# Prints: #layers, #routed experts/layer, whether a shared_expert exists, the GPTQ tensor names + shapes for
# layer-0 expert-0 gate_proj, and the intermediate size. Qwen1.5-MoE uses "fine-grained" experts (slices of a
# dense FFN), NOT identical copies - so this also tells us if experts are even the same shape to compare.
import glob, json, os, re
from safetensors import safe_open

MODEL = r"C:\Users\claude\models-hf\Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4"
idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))["weight_map"]
keys = list(idx.keys())

# layer count
layers = sorted({int(m.group(1)) for k in keys for m in [re.search(r"layers\.(\d+)\.", k)] if m})
print("layers: %d (%d..%d)" % (len(layers), layers[0], layers[-1]))

# routed experts in layer 0
exp = sorted({int(m.group(1)) for k in keys
              for m in [re.search(r"layers\.0\.mlp\.experts\.(\d+)\.", k)] if m})
print("layer-0 routed experts: %d" % len(exp))
print("has shared_expert:", any("shared_expert" in k for k in keys))
print("has mlp.gate (router):", any(re.search(r"layers\.0\.mlp\.gate\.", k) for k in keys))

# tensor names + shapes for L0 E0 gate_proj
print("\nL0 expert-0 gate_proj tensors:")
f0 = os.path.join(MODEL, sorted(set(idx.values()))[0])
want = "model.layers.0.mlp.experts.0.gate_proj"
# the gate_proj may live in any shard; find it
shard = None
for k, v in idx.items():
    if k.startswith(want + "."):
        shard = v; break
with safe_open(os.path.join(MODEL, shard), framework="numpy") as sf:
    for suf in ["qweight", "qzeros", "scales", "g_idx"]:
        name = want + "." + suf
        if name in sf.keys():
            t = sf.get_slice(name)
            print("  %-10s %s %s" % (suf, t.get_dtype(), tuple(t.get_shape())))
    print("group_size (scales rows -> implied):", "see scales shape vs qweight")
