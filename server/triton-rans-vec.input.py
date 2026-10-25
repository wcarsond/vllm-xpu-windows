# triton-rans-vec.input.py - VECTORIZED/interleaved rANS decode: one program drives BLOCK streams in lockstep as
# a vector (the DietGPU design), using the subgroup lanes the scalar version wasted. Same workload as the scalar
# throughput test (tiled stream) so the speedup is apples-to-apples.
#   run:  ..\.venv312\Scripts\python.exe triton-rans-vec.input.py
# HONEST CAVEAT: tiled (identical) streams make the byte-gathers cache perfectly -> this is the COMPUTE-ceiling /
# memory-optimistic number. Real distinct streams would be lower on the gathers; this measures whether
# vectorization lifts us off the 1.1 GB/s scalar floor at all.
import time, numpy as np, torch, triton, triton.language as tl
from rans import normalize_freqs, rans_encode

SCALE_BITS = 12; M = 1 << SCALE_BITS; RANS_L = 1 << 23
N = 49152; L = 512; BLOCK = 256         # N must be divisible by BLOCK

@triton.jit
def rans_vec_kernel(buf_ptr, rowlen_ptr, out_ptr, freq_ptr, cum_ptr, s2s_ptr, maxlen,
                    L: tl.constexpr, BLOCK: tl.constexpr, SCALE_BITS: tl.constexpr, RANS_L: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)          # (BLOCK,) stream ids
    base = lane * maxlen
    ptr = tl.load(rowlen_ptr + lane) - 1                          # (BLOCK,)
    x = tl.zeros((BLOCK,), tl.int64)
    for _ in range(4):                                            # init state (vector)
        x = (x << 8) | tl.load(buf_ptr + base + ptr).to(tl.int64)
        ptr = ptr - 1
    mask = (1 << SCALE_BITS) - 1
    for i in range(L):
        slot = (x & mask).to(tl.int32)
        s = tl.load(s2s_ptr + slot)                               # gather (BLOCK,)
        f = tl.load(freq_ptr + s).to(tl.int64)
        c = tl.load(cum_ptr + s).to(tl.int64)
        x = f * (x >> SCALE_BITS) + (slot.to(tl.int64) - c)
        tl.store(out_ptr + lane * L + i, s)                       # scatter (BLOCK,)
        for _ in range(3):                                        # per-lane renorm, masked
            need = x < RANS_L
            b = tl.load(buf_ptr + base + tl.maximum(ptr, 0)).to(tl.int64)
            x = tl.where(need, (x << 8) | b, x)
            ptr = ptr - need.to(tl.int32)

rng = np.random.default_rng(0)
one = np.clip(rng.normal(8, 2, L).round(), 0, 15).astype(np.uint8)
counts = np.bincount(one, minlength=256); freq, cum, s2s = normalize_freqs(counts)
enc = rans_encode(one.tolist(), freq, cum); ln = len(enc); maxlen = ln
buf = np.tile(np.frombuffer(enc, np.uint8), (N, 1))
dev = "xpu"
buf_t = torch.from_numpy(buf.reshape(-1).astype(np.int32)).to(dev)
rowlen_t = torch.full((N,), ln, dtype=torch.int32, device=dev)
out_t = torch.empty(N * L, dtype=torch.int32, device=dev)
freq_t = torch.from_numpy(freq.astype(np.int32)).to(dev); cum_t = torch.from_numpy(cum.astype(np.int32)).to(dev)
s2s_t = torch.from_numpy(s2s.astype(np.int32)).to(dev)

def launch(): rans_vec_kernel[(N // BLOCK,)](buf_t, rowlen_t, out_t, freq_t, cum_t, s2s_t, maxlen,
                                             L=L, BLOCK=BLOCK, SCALE_BITS=SCALE_BITS, RANS_L=RANS_L)
launch(); torch.xpu.synchronize()
got = out_t.cpu().numpy().reshape(N, L)
ok = bool((got == one[None, :]).all())
t = time.time()
for _ in range(20): launch()
torch.xpu.synchronize(); dt = (time.time() - t) / 20
T = N * L / dt / 1e9
print("=== VECTORIZED rANS decode on B60 | BLOCK=%d lanes/program ===" % BLOCK)
print("streams=%d L=%d  correctness=%s   T = %.1f GB/s  (scalar was 1.1 GB/s)" %
      (N, L, "EXACT" if ok else "**FAIL**", T))
print("\n  link   r=0.70   r=0.58   r=0.31   T_min@0.70   cleared?")
for link in (8.0, 13.7):
    sp = lambda r: 1.0 / (r + link / T); tmin = 2 * link / 0.30
    print("  %4.1f   %5.2fx   %5.2fx   %5.2fx    %5.1f       %s" %
          (link, sp(0.70), sp(0.58), sp(0.31), tmin, "YES" if T > tmin else "no"))
print("\n(tiled streams = memory-optimistic; this is the compute-ceiling signal vs the scalar floor.)")
