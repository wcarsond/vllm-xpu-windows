# health-check.input.py - did the B60s recover after DEVICE_LOST? tiny ops on each card + a small cross-device copy.
#   run:  ..\.venv312\Scripts\python.exe health-check.input.py
import torch
print("xpu available:", torch.xpu.is_available(), "count:", torch.xpu.device_count())
try:
    a0 = torch.ones(1024, device="xpu:0"); s0 = float(a0.sum()); torch.xpu.synchronize()
    print("xpu:0 compute OK  sum=%.0f" % s0)
    a1 = torch.ones(1024, device="xpu:1"); s1 = float(a1.sum()); torch.xpu.synchronize()
    print("xpu:1 compute OK  sum=%.0f" % s1)
    b = a0.to("xpu:1"); torch.xpu.synchronize()
    print("xpu0->xpu1 copy OK  sum=%.0f" % float(b.sum()))
    print("DEVICES HEALTHY")
except Exception as e:
    print("STILL BAD:", repr(e)[:200])
