# triton-relom.input.py - the FAF RELOM (mag15 integer threshold) as a Triton-XPU kernel on the B60. Per row:
# max of the 15-bit magnitude, keep elements with mag >= rowmax - K*128, zero the rest. Pure integer, one pass,
# one program per row (Triton-idiomatic reduction+mask). A real codec stage on the card; verifies vs CPU mag15.
#   run:  ..\.venv312\Scripts\python.exe triton-relom.input.py
import torch, triton, triton.language as tl

@triton.jit
def relom_kernel(u_ptr, out_ptr, row_len, K, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < row_len
    base = row * row_len
    u = tl.load(u_ptr + base + offs, mask=m, other=0)
    mag = u & 0x7FFF
    rowmax = tl.max(tl.where(m, mag, 0), axis=0)
    keep = mag >= (rowmax - K * 128)
    tl.store(out_ptr + base + offs, tl.where(keep & m, u, 0), mask=m)

def relom_triton(u, K):                       # u: (rows, row_len) int32 (u16 bit-images)
    rows, row_len = u.shape
    out = torch.empty_like(u)
    BLOCK = triton.next_power_of_2(row_len)
    relom_kernel[(rows,)](u, out, row_len, K, BLOCK=BLOCK)
    return out

if __name__ == "__main__":
    dev = "xpu"; torch.manual_seed(0); K = 7
    u = (torch.rand(2048, 2048, device=dev) * 65535).to(torch.int32)
    out_t = relom_triton(u, K); torch.xpu.synchronize()
    # CPU/torch reference: same mag15 threshold
    mag = u & 0x7FFF
    rowmax = mag.max(dim=1, keepdim=True).values
    keep = mag >= (rowmax - K * 128)
    out_ref = torch.where(keep, u, torch.zeros_like(u))
    ok = bool((out_t == out_ref).all())
    zf = float((out_t == 0).float().mean())
    print("=== Triton-XPU FAF RELOM (mag15) on the B60 ===")
    print("shape: %s  K=%d   kept-threshold = rowmax - K*128" % (tuple(u.shape), K))
    print("matches torch reference:", "EXACT" if ok else "**MISMATCH**")
    print("zeroed fraction: %.1f%%" % (100 * zf))
    import time
    torch.xpu.synchronize(); t = time.time()
    for _ in range(100): relom_triton(u, K)
    torch.xpu.synchronize(); dt = time.time() - t
    print("throughput: %.1f Gelem/s  (~%.0f GB/s feel)" % (100*u.numel()/dt/1e9, 100*u.numel()*4*2/dt/1e9))
    print("\nif EXACT: the FAF RELOM runs on the card, reduction+mask, Triton-idiomatic. rANS (interleaved) is next.")
