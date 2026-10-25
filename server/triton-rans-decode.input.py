# triton-rans-decode.input.py - rANS DECODE on the B60, transliterated from the verified CPU rans_decode
# (one stream per Triton program = DietGPU's structure). Encode N independent streams on CPU (rans.py), decode
# all N in parallel on the card, verify EXACT. Correctness first; interleaving/throughput tuning comes after.
#   run:  ..\.venv312\Scripts\python.exe triton-rans-decode.input.py
import numpy as np, torch, triton, triton.language as tl
from rans import normalize_freqs, rans_encode

SCALE_BITS = 12; M = 1 << SCALE_BITS; RANS_L = 1 << 23
N = 512          # independent streams (parallel programs)
L = 128          # symbols per stream

@triton.jit
def rans_decode_kernel(buf_ptr, rowlen_ptr, out_ptr, freq_ptr, cum_ptr, s2s_ptr,
                       maxlen, L: tl.constexpr, SCALE_BITS: tl.constexpr, RANS_L: tl.constexpr):
    p = tl.program_id(0)
    base = p * maxlen
    ptr = tl.load(rowlen_ptr + p) - 1
    x = tl.zeros((), tl.int64)
    for _ in range(4):                                   # init state from flush bytes
        x = (x << 8) | tl.load(buf_ptr + base + ptr).to(tl.int64)
        ptr = ptr - 1
    mask = (1 << SCALE_BITS) - 1
    for i in range(L):
        slot = (x & mask).to(tl.int32)
        s = tl.load(s2s_ptr + slot)
        f = tl.load(freq_ptr + s).to(tl.int64)
        c = tl.load(cum_ptr + s).to(tl.int64)
        x = f * (x >> SCALE_BITS) + (slot.to(tl.int64) - c)
        tl.store(out_ptr + p * L + i, s)
        for _ in range(3):                               # renorm up to 3 bytes (<=2 ever needed)
            need = x < RANS_L
            rp = tl.maximum(ptr, 0)
            b = tl.load(buf_ptr + base + rp).to(tl.int64)
            x = tl.where(need, (x << 8) | b, x)
            ptr = ptr - need.to(tl.int32)

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # a realistic-ish byte distribution (peaked, like an exponent plane)
    base_sym = np.clip(rng.normal(8, 2, N * L).round(), 0, 15).astype(np.uint8)
    counts = np.bincount(base_sym, minlength=256)
    freq, cum, s2s = normalize_freqs(counts)
    streams = base_sym.reshape(N, L)
    encoded = [rans_encode(streams[p].tolist(), freq, cum) for p in range(N)]
    rowlen = np.array([len(e) for e in encoded], np.int32)
    maxlen = int(rowlen.max())
    buf = np.zeros((N, maxlen), np.uint8)
    for p, e in enumerate(encoded): buf[p, :len(e)] = np.frombuffer(e, np.uint8)

    dev = "xpu"
    buf_t = torch.from_numpy(buf.reshape(-1).astype(np.int32)).to(dev)
    rowlen_t = torch.from_numpy(rowlen).to(dev)
    out_t = torch.empty(N * L, dtype=torch.int32, device=dev)
    freq_t = torch.from_numpy(freq.astype(np.int32)).to(dev)
    cum_t = torch.from_numpy(cum.astype(np.int32)).to(dev)
    s2s_t = torch.from_numpy(s2s.astype(np.int32)).to(dev)

    print("=== rANS DECODE on the B60 (Triton) | %d streams x %d symbols ===" % (N, L))
    try:
        rans_decode_kernel[(N,)](buf_t, rowlen_t, out_t, freq_t, cum_t, s2s_t,
                                 maxlen, L=L, SCALE_BITS=SCALE_BITS, RANS_L=RANS_L)
        torch.xpu.synchronize()
        got = out_t.cpu().numpy().reshape(N, L)
        ok = bool((got == streams).all())
        print("kernel compiled + ran on the B60:", "YES")
        print("decoded matches original symbols:", "EXACT" if ok else "**MISMATCH (%d/%d streams ok)**"
              % (int((got == streams).all(1).sum()), N))
        if not ok:
            bad = np.where(~(got == streams).all(1))[0][:1]
            if len(bad): print("  first bad stream", int(bad[0]), "got[:8]", got[bad[0]][:8], "exp", streams[bad[0]][:8])
    except Exception as e:
        print("kernel error (tells us Triton's limit for this pattern):", repr(e)[:300])
