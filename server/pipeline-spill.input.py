# pipeline-spill.input.py - the SINGLE-DEVICE win: compressed weights in host RAM, streamed to ONE card and
# decoded there, overlapped (host->card copy on one stream, decode on another = the proven 1.85x intra-device
# overlap). No cross-device, no DEVICE_LOST. OFF = move uncompressed host->card; ON = move compressed + overlapped
# decode. speedup = OFF/ON = the real RAM-spill codec win.
#   run:  ..\.venv312\Scripts\python.exe pipeline-spill.input.py
import time, numpy as np, torch, triton, triton.language as tl
from rans import normalize_freqs, rans_encode

SCALE_BITS = 12; M = 1 << SCALE_BITS; RANS_L = 1 << 23
N = 49152; L = 512; BLOCK = 64; C = 16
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
enc = rans_encode(one.tolist(), freq, cum); ln = len(enc); r = ln / L
dev = "xpu:0"
comp_host = torch.from_numpy(np.tile(np.frombuffer(enc, np.uint8), (N, 1)).reshape(-1).astype(np.int32)).pin_memory()
unc_host = torch.zeros(N * L, dtype=torch.int8).pin_memory()
comp_dev = torch.empty(N * ln, dtype=torch.int32, device=dev)
unc_dev = torch.empty(N * L, dtype=torch.int8, device=dev)
out = torch.empty(N * L, dtype=torch.int32, device=dev)
rowlen = torch.full((N,), ln, dtype=torch.int32, device=dev)
freq_t = torch.from_numpy(freq.astype(np.int32)).to(dev); cum_t = torch.from_numpy(cum.astype(np.int32)).to(dev)
s2s_t = torch.from_numpy(s2s.astype(np.int32)).to(dev)
rpc = N // C

def timed(fn, it=5):
    fn(); torch.xpu.synchronize(); t = time.time()
    for _ in range(it): fn(); torch.xpu.synchronize()
    return (time.time() - t) / it

def off():                                      # move uncompressed host->card, chunked
    for ci in range(C):
        unc_dev[ci*rpc*L:(ci+1)*rpc*L].copy_(unc_host[ci*rpc*L:(ci+1)*rpc*L], non_blocking=True)

scopy = torch.xpu.Stream(dev); sdec = torch.xpu.Stream(dev)
def on():                                       # compressed host->card + overlapped decode (intra-device)
    ev = [None]*C
    for ci in range(C):
        with torch.xpu.stream(scopy):
            comp_dev[ci*rpc*ln:(ci+1)*rpc*ln].copy_(comp_host[ci*rpc*ln:(ci+1)*rpc*ln], non_blocking=True)
            e = torch.xpu.Event(); e.record(scopy); ev[ci] = e
    for ci in range(C):
        with torch.xpu.stream(sdec):
            sdec.wait_event(ev[ci])
            kdec[(rpc // BLOCK,)](comp_dev, rowlen, out, freq_t, cum_t, s2s_t, ln, ci*rpc,
                                  L=L, BLOCK=BLOCK, SCALE_BITS=SCALE_BITS, RANS_L=RANS_L)

print("=== single-device RAM-spill codec pipeline (host->B60, overlap) | r=%.3f ===" % r)
try:
    t_off = timed(off)
    t_on = timed(on)
    ok = bool((out.cpu().numpy().reshape(N, L) == one[None, :]).all())
    print("payload: %.1f MB unc / %.1f MB comp" % (N*L/1e6, N*ln/1e6))
    print("OFF (unc host->card): %.1f ms  (%.1f GB/s)" % (t_off*1e3, N*L/t_off/1e9))
    print("ON  (comp+decode):    %.1f ms   EXACT=%s" % (t_on*1e3, ok))
    print("ACTUAL spill speedup OFF/ON = %.2fx" % (t_off/t_on))
except Exception as e:
    print("error:", repr(e)[:220])
