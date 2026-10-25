# baton-mixed-probe.input.py - the surgical arm after baton-free-probe's
# SURVIVED: concurrent Triton GEMV (card 0) vs oneDNN torch matmul (card 1).
# If this survives, only oneDNN x oneDNN collisions hang and the baton
# shrinks to a narrow lock around the remaining oneDNN ops; if it hangs,
# any oneDNN participation needs the fence. THIS ARM MAY HANG THE DRIVER
# BY DESIGN - run sacrificially, verdict written before any exit attempt,
# 120 s judgment window. Devices recover in a fresh process.
#   run:  ..\.venv312\Scripts\python.exe baton-mixed-probe.input.py
import os, threading, time

os.environ.pop("ZE_AFFINITY_MASK", None)
N = 2000

if __name__ == "__main__":
    import torch
    import vllm.model_executor.layers.quantization.q13 as q13

    out = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "baton-mixed-probe.output.txt"), "w", buffering=1)

    def log(s):
        print(s, flush=True)
        out.write(s + "\n")

    M, K = 3584, 3584
    with torch.xpu.device(0):
        torch.manual_seed(0)
        w0 = (torch.randn(M, K, device="xpu:0") * 0.02).to(torch.bfloat16)
        sm, nib, luts, gpos, val, n, shape = q13._pack_q12(w0)
        x0 = torch.randn(1, K, device="xpu:0").to(torch.bfloat16)
        y0 = torch.empty(1, M, dtype=torch.bfloat16, device="xpu:0")
        rp = torch.zeros(M + 1, dtype=torch.int32, device="xpu:0")
        cols = torch.zeros(1, dtype=torch.int32, device="xpu:0")
        dw = torch.zeros(1, dtype=torch.float32, device="xpu:0")
        if gpos.numel():
            rows = (gpos // K).to(torch.int64)
            o = torch.argsort(rows)
            gs, vs = gpos[o], val[o]
            cols = (gs % K).to(torch.int32)
            rp[1:] = torch.cumsum(torch.bincount(rows, minlength=M), 0).to(torch.int32)
            smv = sm[gs].to(torch.int32)
            lut0 = luts[(gs // q13.CHUNK).long(), 0]
            uu = ((smv >> 7) << 15) | (lut0 << 7) | (smv & 0x7F)
            dw = (vs.view(torch.bfloat16).to(torch.float32)
                  - uu.to(torch.int16).view(torch.bfloat16).to(torch.float32)).contiguous()
        sm32, nib32 = sm.view(torch.int32), nib.view(torch.int32)
        lut = luts.reshape(-1).contiguous()
    with torch.xpu.device(1):
        w1 = torch.randn(M, K, device="xpu:1").to(torch.bfloat16)
        x1 = torch.randn(1, K, device="xpu:1").to(torch.bfloat16)
    log("setup done; racing triton(card0) vs oneDNN(card1)")

    barrier = threading.Barrier(2)
    done = {}

    def triton_side():
        with torch.xpu.device(0):
            q13._gemv_q12[(M,)](sm32, nib32, lut, rp, cols, dw, x0, y0,
                                K=K, BK=512, CHUNK_SHIFT=q13.CHUNK_SHIFT,
                                EXC_CAP=64, num_warps=1, warp_size=16)
            torch.xpu.synchronize()
            barrier.wait()
            for i in range(N):
                q13._gemv_q12[(M,)](sm32, nib32, lut, rp, cols, dw, x0, y0,
                                    K=K, BK=512, CHUNK_SHIFT=q13.CHUNK_SHIFT,
                                    EXC_CAP=64, num_warps=1, warp_size=16)
                if i % 100 == 0:
                    torch.xpu.synchronize()
            torch.xpu.synchronize()
            done["triton"] = True

    def onednn_side():
        with torch.xpu.device(1):
            _ = torch.nn.functional.linear(x1, w1)
            torch.xpu.synchronize()
            barrier.wait()
            for i in range(N):
                _ = torch.nn.functional.linear(x1, w1)
                if i % 100 == 0:
                    torch.xpu.synchronize()
            torch.xpu.synchronize()
            done["onednn"] = True

    ths = [threading.Thread(target=triton_side, daemon=True),
           threading.Thread(target=onednn_side, daemon=True)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout=120)
    if all(not t.is_alive() for t in ths) and len(done) == 2:
        log(f"VERDICT: SURVIVED - triton(card0) concurrent with oneDNN(card1), "
            f"{N} iters each. Only oneDNN x oneDNN collisions need the baton.")
        out.close()
        os._exit(0)
    log(f"VERDICT: **HUNG** - finished sides: {list(done)}. Any oneDNN "
        f"participation in concurrent two-card submission needs the fence.")
    out.close()
    os._exit(1)
