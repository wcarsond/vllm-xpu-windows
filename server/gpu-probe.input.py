# gpu-probe.input.py - foundation probe for the rANS GPU kernel: can we run compute on the B60 from this Python
# env, and via what path? torch-XPU (standard ops: plane-split/RELOM/quantize), Triton-XPU (custom kernels in
# Python - the dream for rANS), else native SYCL/Vulkan.
#   run:  ..\.venv312\Scripts\python.exe gpu-probe.input.py
import time
import torch

print("torch:", torch.__version__)
try:
    ok = torch.xpu.is_available()
    print("xpu available:", ok)
    if ok:
        n = torch.xpu.device_count(); print("xpu device count:", n)
        for i in range(n):
            print("  dev %d: %s" % (i, torch.xpu.get_device_name(i)))
        a = torch.randn(2048, 2048, device="xpu"); b = torch.randn(2048, 2048, device="xpu")
        torch.xpu.synchronize(); t = time.time()
        for _ in range(50): c = a @ b
        torch.xpu.synchronize(); dt = time.time() - t
        flops = 50 * 2 * 2048**3
        print("  matmul on %s OK, %.1f TFLOP/s (standard ops run on the B60)" % (c.device, flops/dt/1e12))
        # bit ops (what the codec's plane-split / RELOM need) on XPU:
        u = (torch.rand(1_000_000, device="xpu") * 65535).to(torch.int32)
        expb = (u >> 7) & 0xFF
        torch.xpu.synchronize()
        print("  integer bit-ops (>>,&) on XPU OK:", expb.device, "min/max", int(expb.min()), int(expb.max()))
except Exception as e:
    print("xpu probe error:", repr(e))

try:
    import triton
    print("triton:", triton.__version__)
    try:
        import triton.language as tl
        be = triton.runtime.driver.active.get_current_target()
        print("  triton active target:", be)
    except Exception as e:
        print("  triton target probe:", repr(e)[:120])
except Exception as e:
    print("triton: NOT available (%s)" % repr(e)[:80])
