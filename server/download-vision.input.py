# download-vision.input.py - pull a real vision tower (SigLIP base, ~0.8 GB) for the Q13/RELOM band + sparsity
# scan: do vision weights band like LLM weights, and are real-frame activations as sparse as the belt suggests?
#   run (background):  ..\.venv312\Scripts\python.exe download-vision.input.py
import glob, os
from huggingface_hub import snapshot_download

REPO = "google/siglip-base-patch16-224"
DEST = r"C:\Users\claude\models-hf\siglip-base-patch16-224"
snapshot_download(REPO, local_dir=DEST, allow_patterns=["*.safetensors", "*.json", "*.txt"])
st = glob.glob(os.path.join(DEST, "*.safetensors"))
print("DONE: %d safetensors, %.2f GB" % (len(st), sum(os.path.getsize(x) for x in st) / 1e9))
