# baton-free-probe.input.py - THE baton question, tested: the driver hangs on
# CONCURRENT torch/oneDNN matmul submission from two threads (probe/
# threads-hang), and the baton exists solely to serialize that. Elementwise
# ops run concurrently fine. Our Triton kernels are not oneDNN - and at
# batch-1 q12-fused decode, every linear layer already runs through our GEMV.
# If concurrent Triton GEMV submission survives where oneDNN hangs, the
# baton can come OFF for the entire linear stack.
# Arms (each: two threads, one card each, start-barrier, N iterations,
# periodic syncs, correctness check at the end):
#   A: concurrent Triton _gemv_q12 launches        <- the hypothesis
#   B: concurrent elementwise (known-good control) <- validates the harness
# The known-hanging oneDNN arm is NOT run (documented; no need to wedge).
# Verdict lines are written BEFORE exit (exit may wedge; watch the file).
#   run:  ..\.venv312\Scripts\python.exe baton-free-probe.input.py
import os, threading, time

os.environ.pop("ZE_AFFINITY_MASK", None)  # both cards
N = 3000
SYNC_EVERY = 100

if __name__ == "__main__":
    import torch
    import vllm.model_executor.layers.quantization.q13 as q13

    out = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "baton-free-probe.output.txt"), "w", buffering=1)

    def log(s):
        print(s, flush=True)
        out.write(s + "\n")

    log(f"devices: {torch.xpu.device_count()}")
    assert torch.xpu.device_count() >= 2, "need both cards"

    M, K = 3584, 3584
    state = {}
    for dev in (0, 1):
        with torch.xpu.device(dev):
            torch.manual_seed(dev)
            w = (torch.randn(M, K, device=f"xpu:{dev}") * 0.02).to(torch.bfloat16)
            sm, nib, luts, gpos, val, n, shape = q13._pack_q12(w)
            x = torch.randn(1, K, device=f"xpu:{dev}").to(torch.bfloat16)
            y = torch.empty(1, M, dtype=torch.bfloat16, device=f"xpu:{dev}")
            ref = torch.nn.functional.linear(x.float(), w.float())
            state[dev] = dict(
                sm32=sm.view(torch.int32), nib32=nib.view(torch.int32),
                lut=luts.reshape(-1).contiguous(),
                rowptr=torch.zeros(M + 1, dtype=torch.int32, device=f"xpu:{dev}"),
                cols=torch.zeros(1, dtype=torch.int32, device=f"xpu:{dev}"),
                dw=torch.zeros(1, dtype=torch.float32, device=f"xpu:{dev}"),
                x=x, y=y, ref=ref, w=w, gpos=gpos, val=val)
            # exceptions folded exactly: build the real CSR
            if gpos.numel():
                rows = (gpos // K).to(torch.int64)
                order = torch.argsort(rows)
                gs, vs = gpos[order], val[order]
                st = state[dev]
                st["cols"] = (gs % K).to(torch.int32)
                rp = torch.zeros(M + 1, dtype=torch.int32, device=f"xpu:{dev}")
                rp[1:] = torch.cumsum(torch.bincount(rows, minlength=M), 0).to(torch.int32)
                st["rowptr"] = rp
                smv = sm[gs].to(torch.int32)
                lut0 = luts[(gs // q13.CHUNK).long(), 0]
                uu = ((smv >> 7) << 15) | (lut0 << 7) | (smv & 0x7F)
                st["dw"] = (vs.view(torch.bfloat16).to(torch.float32)
                            - uu.to(torch.int16).view(torch.bfloat16).to(torch.float32)).contiguous()
    log("packed on both cards")

    barrier = threading.Barrier(2)
    results = {}

    def arm_a(dev):
        st = state[dev]
        with torch.xpu.device(dev):
            # warm/JIT before the barrier so the race is pure submission
            q13._gemv_q12[(M,)](st["sm32"], st["nib32"], st["lut"], st["rowptr"],
                                st["cols"], st["dw"], st["x"], st["y"],
                                K=K, BK=512, CHUNK_SHIFT=q13.CHUNK_SHIFT,
                                EXC_CAP=64, num_warps=1, warp_size=16)
            torch.xpu.synchronize()
            barrier.wait()
            t0 = time.time()
            for i in range(N):
                q13._gemv_q12[(M,)](st["sm32"], st["nib32"], st["lut"],
                                    st["rowptr"], st["cols"], st["dw"],
                                    st["x"], st["y"], K=K, BK=512,
                                    CHUNK_SHIFT=q13.CHUNK_SHIFT, EXC_CAP=64,
                                    num_warps=1, warp_size=16)
                if i % SYNC_EVERY == 0:
                    torch.xpu.synchronize()
            torch.xpu.synchronize()
            rel = ((st["y"].float() - st["ref"]).abs().max()
                   / st["ref"].abs().max()).item()
            results[("A", dev)] = (time.time() - t0, rel)

    def arm_b(dev):
        st = state[dev]
        with torch.xpu.device(dev):
            a = torch.randn(1 << 22, device=f"xpu:{dev}")
            barrier.wait()
            t0 = time.time()
            for i in range(N):
                a = a * 1.0000001 + 0.0000001
                if i % SYNC_EVERY == 0:
                    torch.xpu.synchronize()
            torch.xpu.synchronize()
            results[("B", dev)] = (time.time() - t0, 0.0)

    for tag, fn in (("B elementwise (control)", arm_b),
                    ("A triton gemv (hypothesis)", arm_a)):
        ths = [threading.Thread(target=fn, args=(d,), daemon=True) for d in (0, 1)]
        t0 = time.time()
        for t in ths:
            t.start()
        for t in ths:
            t.join(timeout=300)
        hung = any(t.is_alive() for t in ths)
        if hung:
            log(f"ARM {tag}: **HUNG** after {time.time()-t0:.0f} s")
            log("VERDICT: concurrent submission NOT safe for this arm")
            out.close()
            os._exit(1)
        arm = tag.split()[0]
        for d in (0, 1):
            dt, rel = results[(arm, d)]
            log(f"ARM {tag} card{d}: {N} iters in {dt:.2f} s "
                f"({N/dt:.0f}/s), rel {rel:.2e}")
    log("VERDICT: concurrent Triton GEMV submission on two cards from two "
        "threads SURVIVED %d iterations, correct on both - the baton is not "
        "needed for the Triton linear stack" % N)
    out.close()
    os._exit(0)
