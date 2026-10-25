# fixed-codec.input.py - the FIXED-WIDTH plane codec (Carson's "simpler algo, better at high throughput"):
# bf16 -> 1 byte (sign<<7 | mantissa) + 4-bit exponent nibble + 1-bit high-exponent bitmap, through a <=32-entry
# LUT = 13 bits/wt, r = 0.8125, pure elementwise unpack (no state machine). Decode should run at the 145-593 GB/s
# tier, outrunning EVERY link on this box including the fast 25 GB/s host->card - so the spill test rANS lost
# (0.44x: decode 20.9 < link 25.2) should flip to ~1.23x. Lossless, EXACT-verified. (First cut asserted a 16-exp
# band; 48M real-tailed samples span 27, so the 5th bit rides its own bitmap plane - all planes stay fixed-width.)
#   run:  ..\.venv312\Scripts\python.exe fixed-codec.input.py
import time, numpy as np, torch, triton, triton.language as tl

N = 48 * 1024 * 1024          # elements (96 MB as bf16); divisible by 16*8
C = 16                        # transfer chunks
BLOCK = 1024

@triton.jit
def unpack(sm_ptr, nib_ptr, hi_ptr, lut_ptr, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    sm = tl.load(sm_ptr + i, mask=m, other=0).to(tl.int32)
    nb = tl.load(nib_ptr + (i >> 1), mask=m, other=0).to(tl.int32)
    hb = tl.load(hi_ptr + (i >> 3), mask=m, other=0).to(tl.int32)
    idx = ((nb >> ((i & 1) * 4)) & 0xF) | (((hb >> (i & 7)) & 1) << 4)
    e = tl.load(lut_ptr + idx, mask=m, other=0)
    u = ((sm >> 7) << 15) | (e << 7) | (sm & 0x7F)
    tl.store(out_ptr + i, u.to(tl.int16), mask=m)

# --- data: weight-scaled normals (the narrow-band-with-real-tails case) ---
rng = np.random.default_rng(0)
W = torch.from_numpy(rng.normal(0, 0.02, N).astype(np.float32)).to(torch.bfloat16)
u16 = W.view(torch.int16).numpy().view(np.uint16)
exp = ((u16 >> 7) & 0xFF).astype(np.uint8)
uniq = np.unique(exp)
assert len(uniq) <= 32, "exp band too wide even for 5 bits: %d" % len(uniq)
lut_np = np.zeros(32, np.int32); lut_np[:len(uniq)] = uniq
inv = np.zeros(256, np.uint8); inv[uniq] = np.arange(len(uniq), dtype=np.uint8)

# --- CPU pack (the offline half; trivial) ---
sm_np = (((u16 >> 15) & 1).astype(np.uint8) << 7) | (u16 & 0x7F).astype(np.uint8)
idx_np = inv[exp]
nib_np = ((idx_np[0::2] & 0xF) | ((idx_np[1::2] & 0xF) << 4)).astype(np.uint8)
hi_np = np.packbits((idx_np >> 4).astype(np.uint8), bitorder="little")
packed_bytes = sm_np.nbytes + nib_np.nbytes + hi_np.nbytes
r = packed_bytes / u16.nbytes
print("=== fixed-width plane codec | %d distinct exps -> 4-bit nibble + hi bitmap | r = %.4f ===" % (len(uniq), r))

dev = "xpu:0"
sm_host = torch.from_numpy(sm_np).pin_memory(); nib_host = torch.from_numpy(nib_np).pin_memory()
hi_host = torch.from_numpy(hi_np).pin_memory()
unc_host = torch.from_numpy(u16.view(np.int16)).pin_memory()
sm_d = torch.empty(N, dtype=torch.uint8, device=dev); nib_d = torch.empty(N // 2, dtype=torch.uint8, device=dev)
hi_d = torch.empty(N // 8, dtype=torch.uint8, device=dev)
unc_d = torch.empty(N, dtype=torch.int16, device=dev)
out_d = torch.empty(N, dtype=torch.int16, device=dev)
lut_d = torch.from_numpy(lut_np).to(dev)

def decode_all():
    unpack[(triton.cdiv(N, BLOCK),)](sm_d, nib_d, hi_d, lut_d, out_d, N, BLOCK=BLOCK)

sm_d.copy_(sm_host); nib_d.copy_(nib_host); hi_d.copy_(hi_host); torch.xpu.synchronize()
decode_all(); torch.xpu.synchronize()
ok = bool((out_d.cpu().numpy().view(np.uint16) == u16).all())
t = time.time()
for _ in range(20): decode_all()
torch.xpu.synchronize()
T = 20 * N * 2 / (time.time() - t) / 1e9
print("decode: EXACT=%s   T = %.0f GB/s (bf16 output rate)" % (ok, T))

# --- the spill test rANS lost: OFF = move bf16; ON = move packed planes + overlapped decode ---
def timed(fn, it=5):
    fn(); torch.xpu.synchronize(); t = time.time()
    for _ in range(it): fn(); torch.xpu.synchronize()
    return (time.time() - t) / it

epc = N // C
def off():
    for ci in range(C):
        unc_d[ci*epc:(ci+1)*epc].copy_(unc_host[ci*epc:(ci+1)*epc], non_blocking=True)

scopy = torch.xpu.Stream(dev); sdec = torch.xpu.Stream(dev)
def on():
    ev = [None] * C
    for ci in range(C):
        with torch.xpu.stream(scopy):
            sm_d[ci*epc:(ci+1)*epc].copy_(sm_host[ci*epc:(ci+1)*epc], non_blocking=True)
            nib_d[ci*epc//2:(ci+1)*epc//2].copy_(nib_host[ci*epc//2:(ci+1)*epc//2], non_blocking=True)
            hi_d[ci*epc//8:(ci+1)*epc//8].copy_(hi_host[ci*epc//8:(ci+1)*epc//8], non_blocking=True)
            e = torch.xpu.Event(); e.record(scopy); ev[ci] = e
    for ci in range(C):
        with torch.xpu.stream(sdec):
            sdec.wait_event(ev[ci])
            unpack[(triton.cdiv(epc, BLOCK),)](sm_d[ci*epc:], nib_d[ci*epc//2:], hi_d[ci*epc//8:],
                                               lut_d, out_d[ci*epc:], epc, BLOCK=BLOCK)

t_off = timed(off); t_on = timed(on)
ok2 = bool((out_d.cpu().numpy().view(np.uint16) == u16).all())
print("payload: %.0f MB unc / %.0f MB packed" % (N*2/1e6, packed_bytes/1e6))
print("OFF (bf16 host->card):   %.1f ms  (%.1f GB/s)" % (t_off*1e3, N*2/t_off/1e9))
print("ON  (packed + decode):   %.1f ms   EXACT=%s" % (t_on*1e3, ok2))
print("ACTUAL spill speedup = %.2fx   (rANS lost this at 0.44x)" % (t_off/t_on))
