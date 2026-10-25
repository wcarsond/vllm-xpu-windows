# Two-card concurrent submission on Arc Pro B60 / Windows: the defect, fenced

**Summary.** On Windows 11 with two Arc Pro B60s (driver as of 2026-10,
oneAPI 2026.1, PyTorch XPU, Triton 3.8 Level-Zero backend), submitting work
to the two cards from two host threads concurrently is safe in general and
hangs in exactly one case: when **both threads submit oneDNN matmuls at the
same time**. The defect is in oneDNN's XPU concurrency path, not in the
Level-Zero submission queues.

## Evidence

| concurrent pairing (2 threads, 1 card each) | result |
|---|---|
| torch/oneDNN matmul x torch/oneDNN matmul | **hangs** (warm or cold, any matmul; elementwise is fine) - `probe/threads-hang` |
| Triton kernel x Triton kernel | safe: 3,000 iterations each side, 11,820 launches/s **per card simultaneously**, results correct, clean exit - `server/baton-free-probe.input.py` |
| Triton kernel x torch/oneDNN matmul | safe: 2,000 iterations each side, clean exit - `server/baton-mixed-probe.input.py` |

The Triton kernels in the probes are real workloads (a packed-weight GEMV
that reads three bit-planes and a LUT), not no-ops, and go through the same
Level-Zero queues as everything else. Since Triton x Triton and Triton x
oneDNN both run concurrently without incident, the Level-Zero driver's
submission path handles two-threaded two-device use correctly; the hang
requires oneDNN on both sides.

## Why it matters

This port's one-process tensor-parallel executor serializes the two rank
threads with a baton (strict alternation of host-side submission) purely to
avoid the oneDNN x oneDNN hang. Measured cost: ~4.4 hand-overs per decoded
token and ~1.5 ms of combined baton wait out of a 17.8 ms step (~8.5% of
decode), plus per-rank module-state swapping on every hand-over.

With the defect fenced to oneDNN x oneDNN, the serialization can shrink
from "whole step" to "a mutex held only while a rank submits oneDNN ops".
A model whose linear layers run through Triton kernels (this repo's q12/q13
fused path at batch 1 replaces every linear-layer oneDNN GEMM) would
free-run across both cards for the bulk of each step, taking the lock only
around the remaining oneDNN calls (attention internals, lm_head).

Correction (same day, later): an earlier internal conclusion that "XMX
cannot be fed from in-register unpacked tiles" was wrong - a controlled
4-mode probe (server/arc-dot-probe.input.py) shows a plain bf16 tile drives
tl.dot at 96% of the oneDNN floor on the B60. The real cost in the failed
kernels was a data-dependent LUT gather inside the tl.dot loop, which
breaks software pipelining on BOTH the Intel and NVIDIA Triton backends
(confirmed on an RTX 3070 by the same probe design).

## Related teardown behavior

Separately: a process whose rank threads are parked inside the two-card
exchange protocol at exit time can become unkillable (a thread blocked in a
kernel-mode driver wait survives `os._exit`, `taskkill /F`, and
`Stop-Process -Force`; termination from an elevated Task Manager session
succeeds, or the thread is released by a driver timeout after ~20 minutes).
Raw two-card Triton use does not exhibit this - both probes above exit
cleanly - so it is specific to exiting with exchange kernels in flight.

## Repro

```
# oneDNN x oneDNN (hangs):      probe/threads-hang
# Triton x Triton (safe):       server/baton-free-probe.input.py
# Triton x oneDNN (safe):       server/baton-mixed-probe.input.py
```

Each safe probe writes its verdict to its `.output.txt` before exiting.

## The unkillable-process defect, root-caused (2026-10-25 evening)

Symptom: any process that used the two-card path could survive its own
exit - and every kill (`os._exit`, `TerminateProcess` from inside,
`taskkill /F`, `Stop-Process -Force`) - as a 1-thread corpse burning a
full core, until an elevated Task Manager kill or a ~20-minute timeout.

Forensics (nine controlled rounds, each changing one variable):
- The corpse's surviving thread exists DURING NORMAL OPERATION: a healthy
  engine shows 86 threads with exactly one in state Running; the same
  thread id anchors the corpse. It is immune to unelevated termination.
- A procdump minidump + stack scan names it: the thread parks in ntdll
  with its frames in **igdrcl64.dll** (the OpenCL compute runtime),
  reached via **ur_adapter_opencl.dll / ur_loader.dll** - the oneAPI
  Unified Runtime's OpenCL adapter, which the loader initializes even
  though all compute in this stack runs on Level Zero.
- `ONEAPI_DEVICE_SELECTOR=level_zero:*` does not prevent the adapter
  loading (it filters devices, not adapters); `UR_ADAPTERS_FORCE_LOAD`
  pointed at the Level-Zero adapter is ignored by this UR build. Both
  were verified by module census of the resulting corpses.
- Renaming `ur_adapter_opencl.dll` (venv Library/bin) so it cannot load:
  the engine runs identically (generation verified) and a PLAIN exit
  completes in 2.5 s. Reproduced zero zombies since.

Mitigation shipped: `ur_adapter_opencl.dll` -> `.disabled` in the serving
venv. For Intel: the OpenCL runtime should not spin a thread that cannot
be reaped by process termination, and the UR loader should honor adapter
restriction. Minidump available (`tools/zombie-26224.dmp` pattern);
repro: any torch-xpu two-card process on this stack with the adapter
present, then exit.

Footnote (op-enum hazard, concrete case): ggml-rpc serializes graph ops as
raw enum integers with no count/version guard on either side. Upstream
added GGML_OP_TOP_K_MASK between this tree's base (2145525a) and b11886,
so every op numbered after it differs between the two trees - an RPC pair
mixed across them mis-dispatches ops silently even when the RPC protocol
versions match. Worth an upstream issue: an op-count (or op-list hash) in
the HELLO would turn silent corruption into a clean refusal.
