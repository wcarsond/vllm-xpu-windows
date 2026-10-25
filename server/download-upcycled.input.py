# download-upcycled.input.py - pull a known UPCYCLED MoE (Qwen1.5-MoE-A2.7B GPTQ-Int4) to models-hf, to compare
# its expert delta-encodability against the from-scratch Qwen3-30B-A3B (which came back 1.2% full-weight shared).
# Same GPTQ-Int4 format, so the verified dequant pipeline (dequant-delta.input.py) reads it unchanged.
#   run (background):  ..\.venv312\Scripts\python.exe download-upcycled.input.py
import glob, os
from huggingface_hub import list_repo_files, snapshot_download

REPO = "Qwen/Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4"
DEST = r"C:\Users\claude\models-hf\Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4"

try:
    files = list_repo_files(REPO)
    print("repo resolved: %s  (%d files)" % (REPO, len(files)), flush=True)
except Exception as e:
    print("REPO NOT FOUND (%s): %s" % (REPO, e))
    print("fallbacks: Qwen/Qwen1.5-MoE-A2.7B-Chat (fp16 ~28GB) or an AWQ build")
    raise SystemExit(1)

print("downloading weights + config to %s ..." % DEST, flush=True)
snapshot_download(REPO, local_dir=DEST, allow_patterns=["*.safetensors", "*.json", "*.txt"])
st = glob.glob(os.path.join(DEST, "*.safetensors"))
print("DONE: %d safetensors, %.1f GB" % (len(st), sum(os.path.getsize(x) for x in st) / 1e9))
