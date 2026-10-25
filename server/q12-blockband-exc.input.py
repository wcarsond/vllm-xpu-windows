# q12-blockband.input.py - design-deciding scan for the llama.cpp q12 type.
# llama.cpp demands fixed-stride self-contained blocks (256 weights), so the
# chunk LUT + global exception list must become block-local. Question: the
# distribution of DISTINCT EXPONENTS per 256-weight block across the whole
# 7B. If band<=16 ~everywhere: clean 12.5 bit/wt type (sm8 + nib4 + 16B
# LUT/block), bit-exact, no exceptions. The tail of blocks with band>16
# decides the escape mechanism (wider LUT? 5-bit index at 13.5 bits?).
#   run:  ..\.venv312\Scripts\python.exe q12-blockband.input.py
import glob
import torch
from safetensors import safe_open

MODEL = r"C:\Users\claude\models-hf\Qwen2.5-Coder-7B-Instruct"
BLOCK = 256

hist = torch.zeros(257, dtype=torch.long)
tot_blocks = 0
worst = 0
worst_name = ""
for path in sorted(glob.glob(MODEL + r"\*.safetensors")):
    with safe_open(path, framework="pt") as sf:
        for name in sf.keys():
            t = sf.get_tensor(name)
            if t.dtype != torch.bfloat16 or t.dim() != 2:
                continue
            u = (t.reshape(-1).view(torch.int16).to(torch.int32) >> 7) & 0xFF
            n = u.numel() - (u.numel() % BLOCK)
            blocks = u[:n].reshape(-1, BLOCK)
            # distinct exponents per block, batched: sort rows, count steps
            s, _ = blocks.sort(dim=1)
            distinct = 1 + (s[:, 1:] != s[:, :-1]).sum(dim=1)
            over = torch.nonzero(distinct > 16).reshape(-1)
            for bi in over.tolist():
                e = blocks[bi]
                counts = torch.bincount(e, minlength=256)
                top16 = counts.sort(descending=True).values[:16].sum().item()
                nexc = BLOCK - top16
                hist[min(nexc, 256)] += 1
                tot_blocks += 1
                if nexc > worst:
                    worst, worst_name = nexc, name

print(f"{tot_blocks} over-band blocks; worst EXCEPTION-WEIGHT count {worst} ({worst_name})")
for k in range(1, 13):
    if hist[k]:
        print(f"  blocks needing {k:2d} exception slots: {hist[k].item()}")
print("BLOCKBAND DONE")
