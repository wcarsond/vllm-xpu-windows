# Codec notes: compressing the slow links on two B60s

One night, 2026-10-24/25. The cards have no peer access on Windows (README, bug 2), so card-to-card is
card->host->card at 8.0 GB/s (torch `.to`) to 13.7 GB/s (SYCL two-copy, `probe/p2p.cpp`), and a model that
spills streams over the same kind of slow link. The question: can compression make the slow links act fast -
lossless by default, a sparsity boost where a layer tolerates it? Every script is in `server/`, named
`<thing>.input.py`, outputs beside it; same machine as the rest of this repo.

## The ratio (what is in the bytes)

| measurement | script | result |
|---|---|---|
| bf16 weight planes, zlib on raw bytes | `planezip.py` | 12.70 bits/wt |
| sign/exponent/mantissa plane split, zlib each | `planezip.py` | **11.10** (the split is worth 12.6%), EXACT round trip |
| static rANS on the planes | `rans.py` | **10.63** against an entropy floor of 10.58, EXACT |
| real activations, lossless | `p2p-crossover.input.py` | r = 0.70 |
| + RELOM zeroing, tau=0.01 / 0.03 | same | r = 0.58 / **0.31**; the coding stays EXACT, the loss is the zeroing |

The planes compress oppositely: exponent ~2.6 bits of entropy, mantissa ~7.0 (near random), sign ~1.0. The win
lives in the exponent plane. The int4 codes of a GPTQ model are a bell centered on code 8 with 14.1% frequency-
coding headroom (`entropy-planes.input.py`).

Dead ends, measured dead:

- **Delta-encoding MoE experts against a shared base: dead for both origins.** Full weights ~6% explained by the
  mean expert, from-scratch (Qwen3-30B-A3B) and upcycled (Qwen1.5-MoE) alike. An earlier headline of "scales
  88-97% shared" was a metric artifact: explained-by-mean divided by raw energy instead of variance, inflated by
  the DC offset of all-positive data. The centered metric collapses it to 5-6% (`sharing-recheck.input.py`).
- **Per-value scientific notation as a lossy format loses to grouped-linear** by ~3 bits/wt at matched error
  (`scinote-codec.input.py`): a per-value exponent costs ~2 bits/wt where a shared group scale costs ~0.1.
  The split pays lossless, not lossy.
- **Per-term magnitude skipping on Gaussian activations**: only the exact zeros are free; the error concentrates
  10-35x on near-cancellation outputs (`mag-skip-test.input.py`).

## RELOM, the sparsity boost

Real activations are contextually sparse and it is violently layer-dependent: layer 27's down_proj input drops
81% of its dims at under 2% output error, layer 0 manages ~14% (`relom-realact.input.py`). End to end through
all 28 layers, tau=0.001 keeps 99.0% top-1 agreement at ppl 1.007x; uniform tau=0.02 detonates (78.1%, 1.40x).
Per-layer local error budgets over-skip because the compounding is global (`relom-e2e`, `relom-tune`,
`relom-judge`: 8.5% aggregate skip at 100% fidelity on the local-budget knob). The threshold runs in pure
integer on the 15-bit magnitude code - keep if `mag >= rowmax - K*128` - and matches the float decision's drop
fraction exactly; thresholding the exponent byte alone is power-of-2 coarse and was rejected (`relom-faf`).

## The GPU side: Triton-XPU on Windows works

| kernel | result |
|---|---|
| plane split (`triton-first.input.py`) | EXACT, 145 GB/s |
| RELOM mag15 (`triton-relom.input.py`) | EXACT, 593 GB/s |
| rANS decode, one stream per program (`triton-rans-decode`) | EXACT, 1.1 GB/s - 50-90x too slow |
| vectorized lanes, int64 state (`triton-rans-vec`) | EXACT, 6.5 |
| int32 state, BLOCK=64, renorm bounded at 2 (`triton-rans-opt`) | EXACT, **20.9 GB/s** |

int64 is a tax (the rANS state fits 31 bits). Bigger frames hurt: L=512 -> 2048 is 4-5x slower - the card wants
many small streams, not few big ones. BLOCK=256 is a dead zone; 64 is the sweet spot. Throughput was measured on
tiled identical streams, which is cache-optimistic.

## Overlap is the whole game

Serial transfer-then-decode **loses**: 0.49x against just moving the raw bytes (`pipeline-e2e.input.py`).
Overlapped - decode chunk k while chunk k+1 crosses - the win condition drops from T > 2*link/(1-r) to
**T > link**, and 20.9 clears 8-13.7: modeled 1.43x lossless, up to 2.6x with RELOM (`p3-overlap-model`).
The mechanism is real: a copy and the decode on two streams of ONE card run concurrently, 1.85x toward the
ideal 2.0 (`pipeline-overlap.input.py`).

Two cards is another story and the README already knew it: concurrent cross-device streams took DEVICE_LOST
twice before the lesson landed. The correctness fix was launching the card-1 kernel under
`torch.xpu.device(1)`; the architectural fix is that a card<->card codec must ride the existing one-process
LL all_reduce exchange (threads under the baton), compressing its payload - not invent a concurrent pipeline
the driver faults on. The clean overlap win is the single-card spill path: host -> card, decode on the same
card (`pipeline-spill.input.py`, written, not yet measured).

## Q13: the resident form (measured)

The fixed-width planes are random-access, so they also work as a RESIDENT format with the unpack fused into the
matmul - a quant level that does not exist elsewhere: **bf16 in 81% of the VRAM, bit-identical**. GEMV at batch 1
(the memory-bound decode case), W 8192x8192, unpack in-register before the multiply:

| lap | kernel | result |
|---|---|---|
| 1 (`triton-fused-gemv.input.py`) | per-element plane loads | bitwise EXACT, **0.64x** - nibble byte fetched 2x, bitmap byte 8x |
| 2 (`triton-fused-gemv2.input.py`) | word-packed int32 loads, 2D-broadcast shifts in registers | bitwise EXACT, 1.02x single-point |
| 3 (`triton-fused-gemv3.input.py`: depth sweep, BK x num_warps on BOTH kernels) | best ref 0.296 ms vs best packed 0.274 ms | **1.08x, stable over 3x100-iter repeats** (`confirm-best.input.py`) |

Two honest notes from the depth lap. The sweep's bitwise "fails" across schedules are fp32 accumulation
reassociation, not a bug: max abs diff <= 1.2e-6 on 8192-term dots and exactly 0 at matched schedule
(`check-fail.input.py`) - the same class of variation cuBLAS shows between algorithms; the weights themselves
are bit-exact. And best-vs-best only counts because both kernels were tuned; a tuned packed kernel against an
untuned reference would have been juice. Final claim: **bf16 weights in 81% of the VRAM, outputs exact to fp32
reassociation, 1.08x faster at batch-1 GEMV** (~9 GB back on this pair; 14B bf16 fits one 24 GB card, ~28B the
pair). The gap to the 1.23x byte-ideal is unpack ALU not fully hidden; bigger models are more memory-bound per
token, so they keep more of the win.

**Whole model, for real** (`q13-pack-model.input.py`): every tensor of Qwen3-1.7B packed and round-tripped
EXACT. Per-TENSOR LUTs failed honestly first - `embed_tokens` and `lm_head` came in at band 33, one exponent
over the 32-entry budget, and being the two fattest tensors they dragged whole-model r to 0.8699 (the 14B
extrapolation missed the card by 0.9 GB). Per-CHUNK LUTs (1M elements, a 64-byte LUT each - the same bounds
instrument at finer grain) absorb it completely: 2051 chunks, zero fallbacks, zero verify failures, widest
chunk band 27, whole-model **r = 0.8125 exactly**. A 28.0 GB bf16 14B packs to 22.8 GB: **one 24 GB card.**
Local bounds also answer the vision worry (wide scale spreads at depth): the chunk tracks the local band, so no
layer's dynamic range can blow the format.

**Batch map** (`triton-fused-gemm.input.py`): a batch-vectorized GEMM (ref and packed identical in structure,
all rows EXACT) wins **1.10-1.11x at batch 64-256**. The printed expectation said the win would fade with
batch; the data said otherwise - this formulation stays weight-traffic-dominant (each W row re-read per
32-column block), so the byte cut keeps paying. The B=1 rows of the same kernel lose (0.79x) because that
shape belongs to the tuned GEMV (1.08x): right kernel per shape. A fully compute-bound tl.dot prefill kernel
should still fade toward parity; unbuilt.

**Vision** (`q13-scan-vision.input.py`: SigLIP-base converted to bf16): 408 tensors, 532 chunks, zero
fallbacks, zero failures, chunk bands median 21 / p95 25 / max 29, ratio **r = 0.8126** - one ten-thousandth
off the LLM's 0.8125. Vision towers band and pack exactly like language models; per-chunk bounds absorb any
depth-wise scale spread. Activation sparsity on real frames (the mostly-empty-belt case) is the open half.

**RELOM bitmap+pack as a kernel** (`triton-sparse-unpack.input.py`): 1-bit survivor bitmap + densely packed
surviving bf16 + a per-block offset table; decode = block-local cumsum + gather + scatter. At 33% zeroed:
11.76 bits/wt (r=0.735), 128 GB/s, EXACT. At 73% (belt-grade sparsity): **5.39 bits/wt (r=0.337), 188 GB/s,
EXACT** - decode outruns every link by 5-7x, so the lossy lane gives ~2.97x on all of them, the fast host->card
included. Q13-packing the survivors stacks another 19%.

## Integration plan (vLLM, this port)

The seam is the quantization plug-in: `model_executor/layers/quantization/` (awq/gptq/fp8/mxfp4 precedent),
`LinearMethodBase` in `layers/linear.py` with its two hooks. The plan, grounded in this tree:

1. `quantization/q13.py`: `Q13Config(QuantizationConfig)` + `Q13LinearMethod(LinearMethodBase)`.
   - `create_weights`: allocate the sm/nib/hi planes + per-chunk LUTs. Pack inside the bug-6 private-copy
     loader pass (it already memcpys every tensor on host) - so the host->card upload also drops 19% and cold
     start gets faster, not slower.
   - `apply`: route by shape - batch-1 to the tuned fused GEMV, batched to the GEMM variant; any untuned shape
     falls back to unpack-to-scratch + torch.matmul (correct first, Creedo).
2. Flag-gated (`--quantization q13`), byte-identical when off - same ship discipline as the router cache.
3. Validation ladder: greedy-token identity vs bf16 on the 7B via the existing race harness
   (`server/race-7b-depth.input.py`), then resident footprint from the driver counters, then decode tok/s.
   Expected: 7B bf16 15.2 -> 12.4 GB resident, 14B bf16 becomes single-card loadable, decode 1.0-1.08x.
4. KV cache is a separate lane (`quantization/kv_cache.py` precedent; KV8 measured free earlier).

**Shipped and smoked** (`q13.py` on the fork's `windows-xpu` branch, commit 4acf2ade; harness
`q13-smoke.input.py`, unit test `q13-unit.input.py`): a control pair of bf16 runs is token-identical (the
stack is deterministic, so the identity test is valid), Q13 engages inside the EngineCore process, model
memory drops 0.93 -> 0.81 GiB on the 0.5B, and **all prompts are GREEDY-IDENTICAL to bf16**. Three bugs found
by the harness on the way, each killed by measurement: no `__main__` guard under spawn (the Windows hang), the
parent process's counters are blind to the EngineCore process, and a dropped `& 0xF` in the torch nibble pack -
the unit test fingerprinted it from its 25% mismatch rate (the high index bit bleeding into the partner
nibble). v1 packs after load: steady-state shrinks (vLLM's profiler turns the freed bytes into KV blocks
automatically) but the load-time peak is still full bf16 - the loader-pass pack is the fit-cliff lap. MoE
experts route through FusedMoE and are not yet covered (Q13MoEMethod off the experts_int8 template).

## Next

- **Fixed-width is the production codec, and it is measured** (`fixed-codec.input.py`): a sign+mantissa byte,
  a 4-bit exponent nibble, and a 1-bit high bitmap (48M real-tailed samples span 27 exponents, so the fifth
  index bit rides its own fixed plane) = 13 bits/wt, r = 0.8125, pure elementwise unpack. Decode **198 GB/s,
  EXACT**. The spill test rANS lost at 0.44x it **wins at 1.22x, measured, on the fastest link in the box**
  (25.9 GB/s host->card); the overlap model predicted 1.23. Decode outruns every link, so ~1/r is the win
  everywhere. The system is an adaptive per-link choice: fixed-width floor (1.22x measured), rANS where the
  link is slower than its 20.9 (1.43x modeled at r=0.70), RELOM bitmap+pack boost where the layer map allows
  (~3x). rANS stays as the ratio ceiling (the entropy floor, proven reachable on this card).
- GPU encode for live card<->card payloads; the end-to-end spill number; per-layer tau wired into the codec.

Honesty notes: the overlap win on the real link is assembled from measured parts (ratio, decode throughput,
link bandwidth, the 1.85x overlap), not yet measured end to end; activations came from one short prompt set;
rANS throughput is the tiled-streams number.

## Lap 0, next season (2026-10-25): the fused bug was one word

The in-engine gibberish that closed last season was never the kernels. The
forensic chain, one variable at a time:

1. **Check mode** (`VLLM_Q13_CHECK=1` in q13.py): run fused AND the unpack
   reference on every apply, log per-(layer, M, K, B) error, return the
   reference. Result: every shape within one bf16 output ulp (4e-3) -
   merged QKV, bias, B=8192 profile pass, all of it. The math was fine.
2. **Sync mode** (`VLLM_Q13_SYNC=1`): device-synchronize after every kernel.
   Still gibberish -> not a stream race (triton-xpu launches on torch's
   current stream, driver.py:725).
3. Every-call compare + B=1 in-engine: still zero divergence. The only thing
   left that differed was what fused RETURNED vs what check returned.

And there it was: `y.reshape(M, Bp)[:, :B].t()` - a non-contiguous view,
stride (1, Bp). silu_and_mul and friends read raw pointers assuming
row-major. QKV survived (bias add materializes a copy); every no-bias layer
poisoned the stream. One `.contiguous()` and the model spoke English again.
Lesson for the notebook: an instrument that returns the reference can never
see a layout bug - it validates values, consumers validate strides.

Second find: the "296 tok/s" we had next to the broken run was the bf16
number. The unpack path was never fast - it rebuilds every weight tensor
(~10 torch passes) per step: 24.6 tok/s on the 0.5B where bf16 does 317.
The default was the worst mode we had. Corrected.

The speed rebuild (v3 + small-batch kernel), all measured on real 7B tensors:
- v3: bf16 x consumed in native (B,K) row-major, bf16 y written (B,M)
  row-major by the kernel, B runtime (no per-B recompile, no pad/transpose/
  convert copies - v2's apply burned ~6 extra XPU launches per linear).
- GEMV BK sweep: BK=512/w2 hits 1.10x (gate) / 1.03x (down) vs F.linear;
  BK=128 left ~20% on the table. Wired as largest-BK-dividing-K.
- Small-batch GEMM: five formulations raced. Wide (BK,BN) tiles 0.2-0.38x
  (issue-bound: the ~12 int-op/element unpack + per-column fma/tl.sum all
  fight for the same vector lanes); tl.dot/XMX 0.03-0.5x (feeding XMX from
  in-register unpacked tiles costs more than the reduce saves); v2's
  column-major-x form 0.01-0.18x on 7B shapes AND it re-reads W per column
  block - the old "1.10x at B=64-256" from race D does not survive 7B
  shapes, retired. Winner: GEMV-shaped kernel, static loop over 4 columns,
  scalar tl.where-fold - "v5", wired for B=2..31.

Scoreboard (greedy text identical to bf16 everywhere):
| model | mode | B=1 | B=3 | KV cache |
|---|---|---|---|---|
| 0.5B | bf16 | 107.3 | 317 | - |
| 0.5B | q13 fused | **115.6 (1.08x)** | **313 (0.99x)** | - |
| 7B | bf16 | 30.0 | 89.6 | 5.19 GiB |
| 7B | q13 fused | **29.5 (0.98x)** | 39.4 (0.44x) | **7.26 GiB (+40%)** |

Fused is now the default (pushed public, 7b95f9508c); VLLM_Q13_FUSED=0 keeps
the bit-exact reference path. The open pocket: 7B batched decode 0.44x -
physics says one batch column rides free under the weight read and more
don't, on this unpack. Candidates for next stint: lighter unpack (fewer int
ops), subgroup tricks, or calling the pocket what it is and routing q13 to
single-stream presets.

## The morning stint (2026-10-25): "fast with one means fast with two" + "all the knobs?"

Both challenges tested to the ground:

**The two-or-three theory.** v6 built the strongest version of it: the GEMV's
exact structure, accumulator BN deep, loop purely elementwise, ONE reduction
after the K loop (v3/v4/v5 all paid a cross-lane tl.sum per k-block). Result:
same law as every other structure - each extra batch column costs ~0.8 of a
full GEMV regardless of arrangement (B=2 ~1.8x GEMV, B=3 ~2.4x, B=8 ~3.7x).
Six structures agree. Conclusion with a mechanism: the GEMV is not riding
idle hardware - unpack (~12 int ops/weight) + exactly one fma fills the
vector pipe while the weight bytes stream. One column fits in the draft.
bf16 escapes via XMX for batch, and tl.dot proved XMX can't be fed from
in-register unpacked tiles. The B=2-31 pocket is a routing problem
(unpack-to-scratch + oneDNN crosses over around B~8; prefill B>=32 likewise),
not a tuning problem.

**The knob audit.** Two knobs had never been turned: num_warps=1 (new best
for v6) and warp_size - the XPU subgroup width, which the ENTIRE season ran
at Triton's default 32. Subgroup 16 + one warp: gate 1.21x, down 1.14x vs
F.linear standalone (200 reps, all shapes). Wired into the GEMV.

**Engine verdict (7B, text identical):** batch-1 32.7 vs 30.0 tok/s =
**1.09x - the packed model is now FASTER than the bf16 it bit-exactly
stores**, at -19% weight VRAM and +40% KV cache. B=3 unchanged at 0.44x
(see above - routing lap queued). Fork at 7e294c4b1a.

## The sort stint (2026-10-25 midday): Q12, hostload, and the cache

Carson looked at 0.8125 and saw 13/16, then asked whether we ever built his
original Factorio sort - file the rare stuff under a different pointer so
the common case doesn't pay a bit for it. We hadn't. Measured it: sort each
chunk's exponent LUT by OCCURRENCE and the top 16 cover 99.985% of all
7.62B weights of the 7B (worst tensor 0.076%). So the hi bitmap dies: 4-bit
nibble for the common case, rare exponents leave the bus into a per-row
exception list with their exact values. 12.007 bits/weight, r = 0.7504 -
12/16 plus a sliver, still bit-exact.

Build notes with the scars: the CSR exception tail started with a 64-cap
per row and a REAL down_proj row blew past it - exceptions cluster by row
structure, not Poisson. Wave-read loop, no cap, zero-exception rows (99.9%)
skip free. 7B in-engine: B=1 36.5 vs 30.0 bf16 = 1.22x (q13: 1.09x), B=3
0.44 -> 0.56x, weights 14.19 -> 11.22 GiB, KV +44%, text identical.

Hostload (the loader-pass pack): create weights on CPU, checkpoint loads to
host, pack there, upload planes only. Loader's own peak line: 14.25 -> 2.04
GiB. The card never holds the bf16 model - the 14B-on-one-card door is open.
Pack cache on top: content-fingerprint keyed, pack once ever (0.5B restart
25.8 -> 17.1 s, 96 plane files, identical text).

Wire findings the same day: real all-reduce traffic is DENSE (4.3% zeroable
at tau=0.003 - RELOM retired from the wire, its home is pre-matmul), wire
bands hit 37 > 32 so the flat 5-bit LUT can't serve the wire; the top-16 +
exceptions scheme is REQUIRED there. One format family for resident and
wire. rANS retune with the new subgroup knobs: 20.9 -> 23.1 GB/s - still
the slow-link specialist, dial stands. In-proc engine harnesses wedge at
exit in the driver (kernel-stuck, unkillable, ~1 core + 5-7 GB RAM each,
found from Carson's phone); os._exit(0) after outputs is the pattern now.
Fork at dfcca6ca81.
