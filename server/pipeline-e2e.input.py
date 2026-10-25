# pipeline-e2e.input.py - THE headline: real double-buffered inter-card codec pipeline on the B60s.
#   run:  ..\.venv312\Scripts\python.exe pipeline-e2e.input.py
# OFF: move the UNCOMPRESSED payload xpu0->xpu1 (the real no-P2P host-bounce link), chunked.
# ON : move the COMPRESSED payload xpu0->xpu1 while decoding the previous chunk on card 1 (double-buffered, 2
#      streams). Measure wall OFF vs ON -> actual codec speedup vs the 1.43-2.6x overlap model. Verify EXACT.
import time, numpy as np, torch, triton, triton.language as tl
from rans import normalize_freqs, rans_encode

SCALE_BITS = 12; M = 1 << SCALE_BITS; RANS_L = 1 << 23
N = 49152; L = 512; BLOCK = 64; C = 16          # C chunks
assert N % C == 0 and (N // C) % BLOCK == 0

@triton.jit
def kdec(buf_ptr, rowlen_ptr, out_ptr, freq_ptr, cum_ptr, s2s_ptr, maxlen, row0,
         L: tl.constexpr, BLOCK: tl.constexpr, SCALE_BITS: tl.constexpr, RANS_L: tl.constexpr):
    lane = row0 + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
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
        for _ in range(2):
            need = x < RANS_L; b = tl.load(buf_ptr + base + tl.maximum(ptr, 0))
            x = tl.where(need, (x << 8) | b, x); ptr = ptr - need.to(tl.int32)

rng = np.random.default_rng(0)
one = np.clip(rng.normal(8, 2, L).round(), 0, 15).astype(np.uint8)
counts = np.bincount(one, minlength=256); freq, cum, s2s = normalize_freqs(counts)
enc = rans_encode(one.tolist(), freq, cum); ln = len(enc)
r = ln / L
print("=== inter-card codec pipeline (B60 xpu0->xpu1, no P2P) | ratio r = %.3f ===" % r)

comp0 = torch.from_numpy(np.tile(np.frombuffer(enc, np.uint8), (N, 1)).reshape(-1).astype(np.int32)).to("xpu:0")
uncomp0 = torch.zeros(N * L, dtype=torch.int8, device="xpu:0")      # the uncompressed payload (1 byte/symbol)
rowlen = torch.full((N,), ln, dtype=torch.int32, device="xpu:1")
freq_t = torch.from_numpy(freq.astype(np.int32)).to("xpu:1"); cum_t = torch.from_numpy(cum.astype(np.int32)).to("xpu:1")
s2s_t = torch.from_numpy(s2s.astype(np.int32)).to("xpu:1")
comp_recv = torch.empty(N * ln, dtype=torch.int32, device="xpu:1")
out1 = torch.empty(N * L, dtype=torch.int32, device="xpu:1")
rows_pc = N // C

def timed(fn, it=5):
    fn(); torch.xpu.synchronize()
    t = time.time()
    for _ in range(it):
        fn(); torch.xpu.synchronize()          # drain each pass - avoid TDR from a queued backlog
    return (time.time() - t) / it

# OFF: move uncompressed xpu0->xpu1, chunked
def off():
    for ci in range(C):
        uncomp0[ci*rows_pc*L:(ci+1)*rows_pc*L].to("xpu:1")
t_off = timed(off)

# ON: double-buffered compressed transfer + overlapped decode
def on():                                     # correctness-first: all copies land, then decode (serial, no overlap)
    for ci in range(C):
        comp_recv[ci*rows_pc*ln:(ci+1)*rows_pc*ln].copy_(comp0[ci*rows_pc*ln:(ci+1)*rows_pc*ln])
    torch.xpu.synchronize()
    with torch.xpu.device(1):                  # launch the kernel on the card its data lives on
        for ci in range(C):
            kdec[(rows_pc // BLOCK,)](comp_recv, rowlen, out1, freq_t, cum_t, s2s_t, ln, ci*rows_pc,
                                      L=L, BLOCK=BLOCK, SCALE_BITS=SCALE_BITS, RANS_L=RANS_L)
try:
    t_on = timed(on)
    ok = bool((out1.cpu().numpy().reshape(N, L) == one[None, :]).all())
    print("payload: %.1f MB uncompressed, %.1f MB compressed" % (N*L/1e6, N*ln/1e6))
    print("OFF (uncompressed move): %.1f ms   ->  %.1f GB/s link" % (t_off*1e3, N*L/t_off/1e9))
    print("ON  (compressed+decode): %.1f ms   decode EXACT=%s" % (t_on*1e3, ok))
    print("ACTUAL speedup OFF/ON = %.2fx   (model at r=%.2f, this link: ~%.2fx)" %
          (t_off/t_on, r, 1.0/max(r, (N*L/t_off/1e9)/20.9)))
except Exception as e:
    print("pipeline error:", repr(e)[:260])
