# relom-faf.input.py - prove the FAF RELOM: thresholding on the EXPONENT BYTE (integer, exp>=max_exp-K) gives the
# same drop/compression as thresholding on float magnitude (|a|>=tau*max) with tau=2^-K. If they match, we can
# compute tau with pure integer ops on the exponent plane the codec already extracts - no float math, fusable.
#   run:  ..\.venv312\Scripts\python.exe relom-faf.input.py
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rans import code_plane

MODEL = r"C:\Users\claude\models-hf\Qwen3-1.7B-bf16"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16); model.eval()
caps = []
def pre(mod, args): caps.append(args[0].detach().reshape(-1, args[0].shape[-1]))
h = [model.model.layers[i].register_forward_pre_hook(pre) for i in (6, 14, 22)]
with torch.no_grad():
    model(**tok("The warehouse conveyor sizes each frame on the belt and reconciles the count. "
                "Why does a tiny number added to a huge number change nothing?", return_tensors="pt"))
for x in h: x.remove()
A = torch.cat(caps, 0).float()[:150]

def bits_of(masked):
    u = masked.to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().reshape(-1).view(np.uint16)
    sign = np.packbits(((u>>15)&1).astype(np.uint8)); exp=((u>>7)&0xFF).astype(np.uint8); mant=(u&0x7F).astype(np.uint8)
    n=u.size; b=0.0
    for pl in (sign, exp, mant): bb,_=code_plane(pl); b+=bb*8/n
    return b

def float_relom(A, K):                  # threshold on float magnitude, tau=2^-K
    tau = 2.0 ** (-K); mx = A.abs().amax(1, keepdim=True) + 1e-12
    return torch.where(A.abs() >= tau * mx, A, torch.zeros_like(A))

def exp_relom(A, K):                     # exponent-BYTE only (coarse: ignores mantissa)
    u = A.to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    exp = ((u >> 7) & 0xFF).astype(np.int16)
    maxe = exp.max(1, keepdims=True)
    return A * torch.from_numpy((exp >= (maxe - K)).astype(np.float32))

def mag15_relom(A, K):                   # FAF + mantissa-aware: 15-bit magnitude int, threshold max_mag - K*128
    u = A.to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    mag = (u & 0x7FFF).astype(np.int32)                      # sign-masked bits = monotonic in |value|
    maxm = mag.max(1, keepdims=True)
    return A * torch.from_numpy((mag >= (maxm - K * 128)).astype(np.float32))

print("=== FAF RELOM: float vs exp-byte(coarse) vs mag15-int(FAF+accurate) | %d vecs ===" % A.shape[0])
print("  K    float z/bits      exp-byte z/bits       mag15-int z/bits      mag15 match float?")
for K in [5, 7, 10]:
    mf = float_relom(A, K); me = exp_relom(A, K); mg = mag15_relom(A, K)
    zf, ze, zg = (float((m == 0).float().mean()) for m in (mf, me, mg))
    bf, be, bg = bits_of(mf), bits_of(me), bits_of(mg)
    print("  %2d   %5.1f%%/%5.2f     %5.1f%%/%5.2f       %5.1f%%/%5.2f       %s" %
          (K, 100*zf, bf, 100*ze, be, 100*zg, bg,
           "~SAME" if abs(zf-zg) < 0.03 and abs(bf-bg) < 0.2 else "diff"))
print("\nif ~same: the exponent-byte threshold is a drop-in for the float one = compute tau with integer ops on the")
print("exponent plane the codec already extracts. no float math, one fused pass. FAF.")
