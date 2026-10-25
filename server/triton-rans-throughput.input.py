# triton-rans-throughput.input.py - #1: throughput-tune the B60 rANS decode + the codec ON/OFF number.
#   run:  ..\.venv312\Scripts\python.exe triton-rans-throughput.input.py
# Scale to many parallel streams (one per program), measure decompressed GB/s = T. Then the on/off model:
#   OFF (raw):  time = P/link              ON (codec): time = P*r/link + P/T
#   speedup = OFF/ON = 1/(r + link/T).  Also check T vs T_min = 2*link/(1-r).
# Encode ONE representative stream on CPU (fast) and tile to N streams - the GPU still does N real decodes.
import time, numpy as np, torch, triton, triton.language as tl
from rans import normalize_freqs, rans_encode

SCALE_BITS = 12; M = 1 << SCALE_BITS; RANS_L = 1 << 23
N = 49152        # parallel streams (programs)
L = 512          # symbols per stream

@triton.jit
def rans_decode_kernel(buf_ptr, rowlen_ptr, out_ptr, freq_ptr, cum_ptr, s2s_ptr,
                       maxlen, L: tl.constexpr, SCALE_BITS: tl.constexpr, RANS_L: tl.constexpr):
    p = tl.program_id(0); base = p * maxlen
    ptr = tl.load(rowlen_ptr + p) - 1
    x = tl.zeros((), tl.int64)
    for _ in range(4):
        x = (x << 8) | tl.load(buf_ptr + base + ptr).to(tl.int64); ptr = ptr - 1
    mask = (1 << SCALE_BITS) - 1
    for i in range(L):
        slot = (x & mask).to(tl.int32)
        s = tl.load(s2s_ptr + slot)
        f = tl.load(freq_ptr + s).to(tl.int64); c = tl.load(cum_ptr + s).to(tl.int64)
        x = f * (x >> SCALE_BITS) + (slot.to(tl.int64) - c)
        tl.store(out_ptr + p * L + i, s)
        for _ in range(3):
            need = x < RANS_L
            b = tl.load(buf_ptr + base + tl.maximum(ptr, 0)).to(tl.int64)
            x = tl.where(need, (x << 8) | b, x); ptr = ptr - need.to(tl.int32)

rng = np.random.default_rng(0)
one = np.clip(rng.normal(8, 2, L).round(), 0, 15).astype(np.uint8)   # peaked, like an exponent plane
counts = np.bincount(one, minlength=256); freq, cum, s2s = normalize_freqs(counts)
enc = rans_encode(one.tolist(), freq, cum); ln = len(enc); maxlen = ln
buf = np.tile(np.frombuffer(enc, np.uint8), (N, 1))                  # same stream x N (GPU still does N decodes)
dev = "xpu"
buf_t = torch.from_numpy(buf.reshape(-1).astype(np.int32)).to(dev)
rowlen_t = torch.full((N,), ln, dtype=torch.int32, device=dev)
out_t = torch.empty(N * L, dtype=torch.int32, device=dev)
freq_t = torch.from_numpy(freq.astype(np.int32)).to(dev); cum_t = torch.from_numpy(cum.astype(np.int32)).to(dev)
s2s_t = torch.from_numpy(s2s.astype(np.int32)).to(dev)

def launch(): rans_decode_kernel[(N,)](buf_t, rowlen_t, out_t, freq_t, cum_t, s2s_t, maxlen, L=L, SCALE_BITS=SCALE_BITS, RANS_L=RANS_L)
launch(); torch.xpu.synchronize()
ok = bool((out_t[:L].cpu().numpy() == one).all())
t = time.time()
for _ in range(20): launch()
torch.xpu.synchronize(); dt = (time.time() - t) / 20
decomp_bytes = N * L
T = decomp_bytes / dt / 1e9
print("=== B60 rANS decode throughput + codec ON/OFF ===")
print("streams=%d x L=%d  correctness(subset)=%s  decode T = %.1f GB/s decompressed\n" % (N, L, "EXACT" if ok else "FAIL", T))
print("  codec ON/OFF speedup = 1/(r + link/T):")
print("  link(GB/s)   r=0.70(lossless)   r=0.58(lossy)   r=0.31(lossy)   T_min@r=0.70")
for link in (8.0, 13.7):
    sp = lambda r: 1.0 / (r + link / T)
    tmin = 2 * link / (1 - 0.70)
    print("   %5.1f        %5.2fx            %5.2fx          %5.2fx         %5.1f GB/s (%s)" %
          (link, sp(0.70), sp(0.58), sp(0.31), tmin, "cleared" if T > tmin else "NOT cleared"))
print("\nspeedup>1 = codec wins on that link. static/spill path = this is the full picture (encode offline);")
print("card<->card adds a GPU-encode cost not measured here.")
