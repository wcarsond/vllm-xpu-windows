# inspect-moe.input.py - look at the tensor layout of a local MoE's experts BEFORE computing anything, so we
# know the real format (quantized? fp? how are experts stored?) instead of guessing and shipping garbage.
#   run:  ..\.venv312\Scripts\python.exe inspect-moe.input.py [model_dir]
# Reads the safetensors HEADER only (keys/dtype/shape) - instant, loads no tensor data.
import glob, os, sys
from safetensors import safe_open

MODEL = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\claude\models-hf\Qwen3-30B-A3B-GPTQ-Int4"
files = sorted(glob.glob(os.path.join(MODEL, "*.safetensors")))
print("model:", MODEL)
print("safetensors files:", len(files))
if not files:
    raise SystemExit("no safetensors found")

f = files[0]
with safe_open(f, framework="numpy") as sf:
    keys = list(sf.keys())
    print("tensors in first file:", len(keys))
    expert_keys = [k for k in keys if "expert" in k.lower()]
    print("expert-related tensors: %d" % len(expert_keys))
    # show the distinct tensor-name shapes for ONE early layer's experts
    sample = [k for k in expert_keys if ".0." in k or "layers.0" in k][:24] or expert_keys[:24]
    print("sample expert tensors (name  dtype  shape):")
    for k in sample:
        s = sf.get_slice(k)
        print("  %-66s %-9s %s" % (k, s.get_dtype(), s.get_shape()))
    # also show a non-expert FFN/attn tensor for dtype contrast
    others = [k for k in keys if "expert" not in k.lower() and ("proj" in k or "mlp" in k)][:4]
    print("non-expert tensors for dtype contrast:")
    for k in others:
        s = sf.get_slice(k)
        print("  %-66s %-9s %s" % (k, s.get_dtype(), s.get_shape()))
