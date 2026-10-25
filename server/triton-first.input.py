# triton-first.input.py - first real Triton-XPU kernel on the B60: the plane-split (u16 -> exp/mant), a codec
# primitive. Proves the custom-kernel toolchain compiles + runs + is CORRECT on Arc/Windows before we build the
# hard rANS decode on the same path.
#   run:  ..\.venv312\Scripts\python.exe triton-first.input.py
import torch, triton, triton.language as tl

@triton.jit
def split_kernel(u_ptr, exp_ptr, mant_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    u = tl.load(u_ptr + offs, mask=m, other=0)
    tl.store(exp_ptr + offs, (u >> 7) & 0xFF, mask=m)
    tl.store(mant_ptr + offs, u & 0x7F, mask=m)

def split_triton(u):
    n = u.numel()
    exp = torch.empty_like(u); mant = torch.empty_like(u)
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    split_kernel[grid](u, exp, mant, n, BLOCK=BLOCK)
    return exp, mant

if __name__ == "__main__":
    dev = "xpu"
    torch.manual_seed(0)
    u = (torch.rand(5_000_000, device=dev) * 65535).to(torch.int32)
    exp_t, mant_t = split_triton(u)
    torch.xpu.synchronize()
    exp_ref = (u >> 7) & 0xFF
    mant_ref = u & 0x7F
    ok = bool((exp_t == exp_ref).all() and (mant_t == mant_ref).all())
    print("=== first Triton-XPU kernel on the B60: plane-split u16 -> exp/mant ===")
    print("elements: %d   device: %s" % (u.numel(), u.device))
    print("kernel compiled + ran on the B60:", "YES")
    print("result matches torch reference:", "EXACT" if ok else "**MISMATCH**")
    # quick throughput feel
    import time
    torch.xpu.synchronize(); t = time.time()
    for _ in range(100): split_triton(u)
    torch.xpu.synchronize(); dt = time.time() - t
    gbps = 100 * u.numel() * 4 / dt / 1e9
    print("throughput: %.1f Gelem/s  (~%.1f GB/s read+write feel)" % (100*u.numel()/dt/1e9, gbps))
    print("\nif EXACT: the custom-kernel path to the rANS decoder is OPEN on Arc/Windows. this is the 'how'.")
