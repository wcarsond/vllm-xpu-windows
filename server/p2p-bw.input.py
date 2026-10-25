# p2p-bw.input.py - challenge the "P2P is the limit" rule: MEASURE the real B60<->B60 transfer bandwidth.
# Direct xpu:0->xpu:1 (does PCIe peer-to-peer DMA work?) vs through-host xpu:0->cpu->xpu:1. The faster of these
# is the actual link the inter-card codec competes against; it also replaces the assumed PCIe-tier numbers in the
# crossover model with the real one for this board (ProArt Z890 + two B60s).
#   run:  ..\.venv312\Scripts\python.exe p2p-bw.input.py
import time, torch

assert torch.xpu.device_count() >= 2, "need 2 XPUs"
print("dev0:", torch.xpu.get_device_name(0), "| dev1:", torch.xpu.get_device_name(1))
N = 64 * 1024 * 1024                      # 64M float32 = 256 MB
a = torch.randn(N, device="xpu:0"); torch.xpu.synchronize()
GB = N * 4 / 1e9

def bench(fn, it=10):
    fn(); torch.xpu.synchronize()
    t = time.time()
    for _ in range(it): fn()
    torch.xpu.synchronize()
    return GB / ((time.time() - t) / it)

direct = bench(lambda: a.to("xpu:1"))
host   = bench(lambda: a.cpu().to("xpu:1"))
print("\n=== B60 <-> B60 transfer (%.0f MB payload) ===" % (GB*1000))
print("  xpu0 -> xpu1 (direct)        : %6.1f GB/s" % direct)
print("  xpu0 -> cpu -> xpu1 (through) : %6.1f GB/s" % host)
print("  verdict:", "P2P DMA path is faster - direct card-to-card works" if direct > host*1.3
      else "direct ~= through-host - likely bouncing through RAM (the rule, confirmed-ish)")
print("\nthis real number is the link the inter-card zip competes against; feed it into the crossover T_min.")
