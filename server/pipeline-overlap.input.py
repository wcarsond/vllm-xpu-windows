# pipeline-overlap.input.py - does the OVERLAP mechanism work on the B60? Run a host->xpu copy and the rANS
# decode CONCURRENTLY on two xpu streams; if wall ~= max(copy,decode) it overlaps (the model is realizable),
# if wall ~= copy+decode the streams serialize (need lower-level async). R iterations so both are measurable.
#   run:  ..\.venv312\Scripts\python.exe pipeline-overlap.input.py
import time, numpy as np, torch, triton, triton.language as tl
from rans import normalize_freqs, rans_encode

SCALE_BITS = 12; M = 1 << SCALE_BITS; RANS_L = 1 << 23; N = 49152; L = 512; BLOCK = 128; R = 100

@triton.jit
def k(buf_ptr, rowlen_ptr, out_ptr, freq_ptr, cum_ptr, s2s_ptr, maxlen,
      L: tl.constexpr, BLOCK: tl.constexpr, SCALE_BITS: tl.constexpr, RANS_L: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    base = lane * maxlen; ptr = tl.load(rowlen_ptr + lane) - 1
    x = tl.zeros((BLOCK,), tl.int32)
    for _ in range(4):
        x = (x << 8) | tl.load(buf_ptr + base + ptr); ptr = ptr - 1
    mask = (1 << SCALE_BITS) - 1
    for i in range(L):
        slot = x & mask; s = tl.load(s2s_ptr + slot)
        f = tl.load(freq_ptr + s); c = tl.load(cum_ptr + s)
        x = f * (x >> SCALE_BITS) + (slot - c)
        tl.store(out_ptr + lane * L + i, s)
        for _ in range(3):
            need = x < RANS_L; b = tl.load(buf_ptr + base + tl.maximum(ptr, 0))
            x = tl.where(need, (x << 8) | b, x); ptr = ptr - need.to(tl.int32)

rng = np.random.default_rng(0)
one = np.clip(rng.normal(8, 2, L).round(), 0, 15).astype(np.uint8)
counts = np.bincount(one, minlength=256); freq, cum, s2s = normalize_freqs(counts)
enc = rans_encode(one.tolist(), freq, cum); ln = len(enc)
buf = np.tile(np.frombuffer(enc, np.uint8), (N, 1)); dev = "xpu"
buf_t = torch.from_numpy(buf.reshape(-1).astype(np.int32)).to(dev)
rowlen_t = torch.full((N,), ln, dtype=torch.int32, device=dev)
out_t = torch.empty(N * L, dtype=torch.int32, device=dev)
freq_t = torch.from_numpy(freq.astype(np.int32)).to(dev); cum_t = torch.from_numpy(cum.astype(np.int32)).to(dev)
s2s_t = torch.from_numpy(s2s.astype(np.int32)).to(dev)
host_src = torch.empty(buf_t.numel(), dtype=torch.int32).pin_memory() if hasattr(torch, "pin_memory") else torch.empty(buf_t.numel(), dtype=torch.int32)
dst = torch.empty_like(buf_t)

def decode(): k[(N // BLOCK,)](buf_t, rowlen_t, out_t, freq_t, cum_t, s2s_t, ln, L=L, BLOCK=BLOCK, SCALE_BITS=SCALE_BITS, RANS_L=RANS_L)
def copy(): dst.copy_(host_src, non_blocking=True)

decode(); torch.xpu.synchronize()
def timed(fn):
    fn(); torch.xpu.synchronize(); t = time.time()
    for _ in range(R): fn()
    torch.xpu.synchronize(); return time.time() - t

d = timed(decode); c = timed(copy)
print("=== B60 overlap mechanism test (R=%d) ===" % R)
print("decode-only: %.1f ms   copy-only: %.1f ms   sum: %.1f ms" % (d*1e3, c*1e3, (d+c)*1e3))
try:
    sc = torch.xpu.Stream(); sd = torch.xpu.Stream()
    torch.xpu.synchronize(); t = time.time()
    for _ in range(R):
        with torch.xpu.stream(sc): copy()
        with torch.xpu.stream(sd): decode()
    torch.xpu.synchronize(); w = time.time() - t
    print("concurrent (2 streams): %.1f ms" % (w*1e3))
    print("overlap factor (sum/wall) = %.2f   -> %s" %
          ((d+c)/w, "OVERLAPS (model realizable)" if (d+c)/w > 1.3 else "serializes (need lower-level async)"))
except Exception as e:
    print("xpu streams error:", repr(e)[:200])
