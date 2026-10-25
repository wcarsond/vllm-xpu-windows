# download-fp16.input.py - pull a small bf16 model (full exponent+mantissa, unfactored) so we can implement and
# measure Carson's scientific-notation separate-plane codec on REAL weights. int4/Q8 won't do - their per-group
# scale already factored the exponent out. bf16 safetensors reads cleanly (via torch) and 1.7B params is a
# rock-solid sample for a bits/weight ratio.
#   run (background):  ..\.venv312\Scripts\python.exe download-fp16.input.py
import glob, os
from huggingface_hub import snapshot_download

REPO = "Qwen/Qwen3-1.7B"
DEST = r"C:\Users\claude\models-hf\Qwen3-1.7B-bf16"
snapshot_download(REPO, local_dir=DEST, allow_patterns=["*.safetensors", "*.json", "*.txt"])
st = glob.glob(os.path.join(DEST, "*.safetensors"))
print("DONE: %d safetensors, %.2f GB" % (len(st), sum(os.path.getsize(x) for x in st) / 1e9))
