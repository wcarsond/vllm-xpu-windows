# triton-sparse-unpack.input.py - race B: RELOM bitmap+pack as a fixed-width GPU kernel. Payload = 1-bit survivor
# bitmap + densely packed surviving bf16 values (+ a per-block offset table from the encoder). Decode: load bits,
# block-local exclusive cumsum, gather survivors, scatter into the dense (zeroed) tensor. Bit-exact against the
# RELOM-zeroed original (bitmap keyed on u16!=0 so even -0.0 round-trips). Ratios at the measured sparsity levels.
#   run:  ..\.venv312\Scripts\python.exe triton-sparse-unpack.input.py
import time, numpy as np, torch, triton, triton.language as tl

N = 32 * 1024 * 1024
BLOCK = 1024

@triton.jit
def sparse_unpack(bm_ptr, off_ptr, surv_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    byte = tl.load(bm_ptr + (i >> 3), mask=m, other=0)
    bit = (byte >> (i & 7)) & 1
    base = tl.load(off_ptr + pid)
    loc = tl.cumsum(bit, 0) - bit                     # exclusive scan of survivor flags
    val = tl.load(surv_ptr + base + loc, mask=m & (bit == 1), other=0)
    tl.store(out_ptr + i, tl.where(bit == 1, val, 0), mask=m)

rng = np.random.default_rng(0)
Xb = torch.from_numpy(rng.normal(0, 1, N).astype(np.float32)).to(torch.bfloat16)
u16_full = Xb.view(torch.int16).numpy().view(np.uint16)

print("=== race B: RELOM bitmap+pack kernel | N=%d ===" % N)
print(" zeroed   bits/wt    r      decode GB/s   EXACT")
for target in (0.33, 0.73):
    # RELOM-zero to the target fraction (threshold on the 15-bit magnitude = FAF form, global here for the testbed)
    mag = (u16_full & 0x7FFF).astype(np.uint16)
    thr = np.quantile(mag[mag > 0], target)
    u16 = np.where(mag >= thr, u16_full, 0).astype(np.uint16)
    # encode (the offline/sender half)
    bits = (u16 != 0).astype(np.uint8)
    surv = u16[bits == 1].view(np.int16)
    bm = np.packbits(bits, bitorder="little")
    per_block = bits.reshape(-1, BLOCK).sum(1)
    off = np.zeros(len(per_block), np.int32); off[1:] = np.cumsum(per_block)[:-1]
    payload_bits = (bm.nbytes + surv.nbytes + off.nbytes) * 8 / N
    dev = "xpu:0"
    bm_d = torch.from_numpy(bm.astype(np.int32)).to(dev) if False else torch.from_numpy(bm).to(dev)
    off_d = torch.from_numpy(off).to(dev)
    surv_d = torch.from_numpy(surv.copy()).to(dev)
    out_d = torch.empty(N, dtype=torch.int16, device=dev)
    def dec(): sparse_unpack[(N // BLOCK,)](bm_d, off_d, surv_d, out_d, N, BLOCK=BLOCK)
    dec(); torch.xpu.synchronize()
    ok = bool((out_d.cpu().numpy().view(np.uint16) == u16).all())
    t = time.time()
    for _ in range(20): dec()
    torch.xpu.synchronize()
    T = 20 * N * 2 / (time.time() - t) / 1e9
    zf = 1 - bits.mean()
    print("  %4.0f%%   %6.2f   %.3f     %7.0f      %s" % (100*zf, payload_bits, payload_bits/16, T, "EXACT" if ok else "**FAIL**"))
print("\nsurvivors stored as raw bf16 here; Q13-packing them stacks another 19% off the survivor bytes.")
