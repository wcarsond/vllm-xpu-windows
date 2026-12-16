# DeepSeek V4.1 XPU experiments

These are **experimental prototypes**, not a supported serving implementation.
They do not modify the router, enable a model, or install a plugin. They read
the GGUF read-only.

GGUF metadata is mapped read-only; tensor data is read by offset into bounded
buffers rather than faulting tensor pages through that mapping. A lock keeps
seek/read operations from the two expert workers from interfering. Paged
matrix-vector projections reuse host and device buffers within each projection;
routed experts reuse one host and one device buffer per GPU during each layer.

The experiments cover the checkpoint's tensor-name routes and compressed-KV
and indexer source metadata, bounded Q4_K
Engram row reads, Q4_K/Q6_K expert paging, single-token Engram, MoE, Q/KV
projections, rotary embedding, grouped output projections and in-order
compressed-KV sources, an eager single-sequence sparse-attention forward, and
compressed-indexer top-k/candidate selection, and selected XPU mHC and
sparse-attention operations. The
two-device MoE prototype assigns selected experts across both XPUs and sums
their outputs on the CPU. Host paging and synchronization are not graph-safe;
these prototypes do not establish generation quality.
Paged matrix-vector projections reuse one host buffer and one XPU buffer per
projection, synchronizing before reusing them.
Before allocating a model, checkpoint metadata and tensor layouts are checked
against the prototype's supported architecture, routing and quantization.
Compressor KV and gate projections use FP32 inputs and outputs before pooling.
An experimental single-sequence model composes these primitives and shares
compressed sources across layers. Discard its model instance after any forward
failure.
The model prototype also has an optional FP32 execution path, including an
eager FP32 attention cache; the default remains BF16.
An experimental request-isolated eager batch can interleave and chunk requests
and return normalized hidden states without projecting every prefill token to
the vocabulary. It can use private caches and requires replay after preemption.
Sliding and compressed attention can alternatively read and write externally
owned physical blocks through stable request block tables.
An opt-in adapter connects these blocks to the vLLM scheduler and allocator.
An eager vLLM smoke test initialized 44 cache layers, profiled real model work,
and produced the expected greedy next token for `Hello` and `2 + 2 =` using
token IDs. A later three-token `Hello` generation matched the CPU reference's
greedy token IDs, but token probabilities differed. These tests do not
establish general or chat generation quality.
A short eight-token chat completed through vLLM with direct reads, though its
response repeated words and stopped at the token limit.

On the B65+B60, an in-process eager vLLM baseline with FP32 activations,
`max_model_len=64`, one sequence, one batched token, and 32 MiB manually
allocated KV cache measured:

| Prompt | Prompt tokens | Output tokens | First-token latency | Decode after first token | Result |
|---|---:|---:|---:|---:|---|
| `Hi` | 5 | 12 | 28.7 s | 0.23 tokens/s | `Hello! How can\n can I help you today?` |
| `Remember 813. What number?` | 11 | 6 | 59.6 s | 0.25 tokens/s | `I'm not sure what` (output limit reached) |
| 33-token code retrieval | 33 | 2 | 164.9 s | 0.18 tokens/s (one interval) | `813`, correct |

The retrieval needle was token 8 of 33 (about 24% from the start); the
longest resulting context was 35 tokens including the stop token. This is one
short-context retrieval check, not a long-context or general-quality result.
The retrieval run peaked at 8.46 GiB job commit under the experimental
8.5 GiB job cap, so it leaves little headroom. It ran alongside the existing
service; GPU and system memory figures are not exclusive to DeepSeek.
The measured decode rates include the stop token when present.

An isolated Windows build of the GGUF plugin's SYCL expert kernel matched a
six-expert BF16 CPU reference on both cards (dual-device relative RMS 0.00031,
versus approximately 0.00906 with the previously tested Triton backend). In
one warmed FP32 six-expert case, median dual-device time was 27.4 ms with
SYCL and 32.7 ms with Triton, including reads and transfers. In a separate
end-to-end `Hi` run, however, both backends produced the same token IDs and
approximately 0.23 tokens/s. This single comparison does not establish a
model-level speedup or general quality improvement; the isolated SYCL build
is not enabled by default.

In a separate isolated probe, SYCL Q4_K and Q6_K graph replays matched eager
execution with changing inputs and weights on both cards. Capturing three
experts per card also matched the eager dual-card FP32 result for ten cases
with changed inputs, expert IDs and routing weights. With alternating test
order, the eight warm runs had median times of 26.9 ms eager and 24.7 ms
graphed, including checkpoint reads and transfers. These repeatedly used two
expert sets and do not represent cold or full-model performance. The graph
probe keeps separate staging buffers for each projection; it is not integrated
into the adapter, and paging, routing and the full model remain outside the
captured segment.

Another isolated FP32 probe kept the 517.8 MiB packed output matrix on XPU 0.
Its results matched the paged projection for four different model inputs. The
median of the last three output projections was 52.9 ms resident versus
207.8 ms paged, with alternating measurement order. This is a projection-only
comparison, not an end-to-end speedup; the resident cache is not integrated.
The experimental job peaked at 7.82 GiB commit under the 8.5 GiB job cap.
During the same four-token experiment, the system-wide M: physical-disk read
counter peaked at 505 MiB/s and averaged 66 MiB/s over 65 seconds including
idle time. A separate two-token profile measured approximately 9.25 GiB of
checkpoint reads per token. These warm-run measurements are consistent with
substantial OS caching; the disk counter is system-wide and does not establish
cold-start throughput.

In a later guarded deterministic vLLM `Hi` run, 148.139 GiB of checkpoint
reads were requested during the 67.609-second chat, while the M: physical
disk counter reported zero reads. A subsequent 1 MiB unbuffered checkpoint
read incremented that counter by exactly 1 MiB and one read operation. This
is evidence of a warm OS-cache hit for that run, not for cold or longer runs.
Decode was 0.260 tokens/s after the first token. A separate instrumented chat
took 77.714 seconds: routed experts accounted for 30.546 seconds, attention
projections 26.863 seconds, shared-expert projections 7.540 seconds, and all
file-read calls 45.609 seconds summed across threads. The read timing includes
lock waits and overlaps the other categories; these figures cannot be added.
Instrumentation reduced decode throughput to 0.226 tokens/s, so these are
diagnostic timings rather than an uninstrumented benchmark.
Another warm deterministic chat timestamped each confirmed layer route and
the first expert read in later layers. Across 16 processed tokens, the
one-layer-ahead window had a median of 90.63 ms (p10 82.75 ms, p90
106.14 ms); two and three layers ahead had medians of 180.67 and 270.37 ms.
These are observed lead times in the current warm, slow implementation—not
proof that a speculative read finishes in time under cold I/O contention.

A read-only unbuffered M: microbenchmark read 24 actual expert projections
(163.5 MiB total) with physical-disk counters confirming 163.6 MiB per pass.
Three sample reads matched buffered checkpoint bytes. Across two alternating
passes, a single worker completed the batch in 37.7–41.2 ms with individual
read medians of 1.42–1.63 ms. Four workers took 38.0–38.2 ms for the batch
but individual read medians rose to 5.96–6.03 ms. Individual timings exclude
time waiting for an application worker; batch timing includes it. These are
isolated cold-read timings, not prefetch deadlines or whole-model latency.
A same-range hot/cold comparison alternated six passes through 24 expert
projection reads on M:. The existing buffered reader's warm median was
20.46 ms with zero physical reads; explicit unbuffered reads into a reusable
aligned host buffer took 37.12 ms median and read 163.6 MiB physically per
pass. Three samples matched byte checks. This single-drive I/O microbenchmark
does not compare two-drive cold reads, GPU transfers, or end-to-end inference.
A second read-only microbenchmark copied 16 of those 24 aligned ranges into
a disposable C: sample and checked every copied range against the checkpoint;
the other eight ranges stayed on M:. Six alternating passes gave median batch
times of 38.47 ms from M: alone versus 19.00 ms using two C: cursors and one
M: cursor. Physical counters showed approximately 101.3 MiB read from C: and
62.3 MiB from M: per dual-drive pass. The temporary sample was removed. This
shows a benefit for this isolated cold batch, not a DeepSeek tokens/s result;
it did not stripe or modify the checkpoint.
A later six-pass comparison of the same ranges measured medians of 20.04 ms
from the warm M: cache, 38.60 ms from M: using unbuffered reads, and 21.71 ms
using both NVMes with unbuffered reads. Dual-drive batches varied from 16.69
to 36.83 ms, versus 19.61 to 20.34 ms warm. The dual path used three workers;
warm used one cursor. Physical counters confirmed no disk reads in the warm
passes and reads from both SSDs in the dual passes. Thread setup was included
in the cold batch timing, so this does not establish full-model performance.
Repeating that comparison with persistent read-only handles, allocated
buffers and a persistent worker pool gave six-pass medians of 20.84 ms warm,
37.35 ms unbuffered M: alone, and 16.34 ms unbuffered dual-NVMe. Dual batches
ranged from 15.47 to 18.27 ms. The warm path still used one cursor while the
dual path used three; the result does not compare parallel RAM reads, remove
host-memory staging, or demonstrate an inference throughput improvement.

To test end-to-end model impact under the unchanged 8.50 GiB job commit cap,
a temporary 21.50 GiB 4 KiB-padded C: stripe file was built for the 1,072
`Hi`-trace `(layer, expert)` pairs matching `expert_id % 3 != 2` (33 spot
checks and six live projection reads matched the GGUF byte-for-byte; the
remaining third stayed on M:). Using Win32 `OVERLAPPED` positional reads and
a persistent three-cursor `FILE_FLAG_NO_BUFFERING` pool (two C: cursors and
one M: cursor) that dispatches each layer's 18 expert projections into a
reusable 4 KiB-aligned arena with per-projection readiness events, a guarded
deterministic Triton vLLM `Hi` lap completed in 55.89 s (21.09 s TTFT,
0.316 decode tokens/s, 8.11 GiB peak job commit) with matching output tokens,
physically reading 51.45 GiB from C: and 25.21 GiB from M: while spending
13.21 s total wall time in routed experts (versus 68.68 s / 0.259 tokens/s /
25.29 s routed-expert wall in the locked reader after cache eviction, and
69.67 s / 0.274 tokens/s / 25.85 s routed-expert wall using a four-handle
warm positional cursor pool with zero physical M: reads but serial per-GPU
projection reads). Bypassing RAM cache on all non-expert reads as well on M:
did not reach the first decode log within nearly five minutes and was
aborted, confirming that the 4.47 GiB static dense core (`2.70 GiB`
attention/indexer, `0.80 GiB` shared experts, `0.51 GiB` `output.weight`,
`0.30 GiB` norms/router/mHC, `0.17 GiB` `engram_kv`) should remain resident
rather than cold-paged.

Step-by-step Windows commit tracing showed that dedicated XPU VRAM charges
1:1 against Windows WDDM virtual commit (`0.00 GiB` physical RSS delta for a
512 MiB XPU allocation), while `gguf.GGUFReader` consumed 1.30 GiB of private
commit parsing unused `tokenizer.*` metadata and first-use XPU kernel loads
accounted for 3.80 GiB (`mHC` oneDNN +1.16 GiB, attention +1.61 GiB, MoE
+0.76 GiB, Engram +0.25 GiB). Replacing `GGUFReader` in the test harness with
a binary header parser that skips `tokenizer.*` matched all 1,043 tensor
headers at 7.29 MiB commit, freeing headroom inside the unchanged 8.50 GiB
cap:
- Pinning `1.49 GiB` on XPU 0 (`output.weight`, all 120 `shared_experts`,
  `engram_kv`, all 80 `mHC` weights, and small F32 norms) alongside the
  persistent cold dual-NVMe expert cursor pool reduced guarded vLLM `Hi` to
  48.85 s (18.32 s TTFT, 0.360 decode tokens/s, 8.31 GiB peak commit), with
  shared-expert wall time dropping to 0.172 s across all 640 layers.
- Ranking static non-expert tensors strictly by `hits_per_token / byte` into
  a `1.31 GiB` XPU 0 budget (`322` static tensors: all `mHC`, `indexer`,
  `compressor`, `attn_kv`, `attn_q_a`, `shared_experts`, plus `attn_output_a`
  layers) further reduced guarded vLLM `Hi` to 44.94 s (17.01 s TTFT,
  0.394 decode tokens/s, 8.20 GiB peak commit), with matching output tokens.
- In a standalone guarded `PagedModel` `Hi` run on the same token IDs,
  pinning `2.17 GiB` (`243` of `267` attention/indexer matrices ranked by
  `hits_per_token / byte`) alongside the dual-NVMe cursor pool reduced
  attention wall time from 26.68 s to 7.71 s (42.44 s total, 12.86 s TTFT,
  0.372 decode tokens/s, 8.14 GiB peak commit).
The temporary 21.50 GiB C: stripe file was deleted after testing.

These components were subsequently integrated as opt-in modules in
`probe\deepseek_v41` (`deepseek_gguf_lean.py`, `deepseek_cursor_pool.py`,
`deepseek_vram_cache.py`, and `deepseek_triton_moe_fast.py`), along with
loop-hoisting, Xe2 tile-sizing, pinned DMA, and lookahead-prefetch
optimizations:
- `VRAMWeightCache` ranks weights by staticness density (`hits_per_token /
  byte`): Tier-0 static every-token weights (`4.94 GiB` including
  pre-dequantized FP32 `mHC` matrices, all `351` static `Q4_K`/`Q6_K`
  projections, and `451` `F32` norms/router gates) are pinned on XPU 0 first,
  followed by Tier-1 routed experts ranked by intrinsic checkpoint router
  staticness (`sqrt(softplus(0.5 * ||gate||_2)) + bias`, which recalled
  16.38% vs 8.96% for index order at 10.9% capacity) balanced across XPU 0
  and XPU 1 above `min_vram_free_bytes` and loaded sequentially with
  `FILE_FLAG_NO_BUFFERING` so Windows's DDR5 cache is not polluted with
  duplicates of VRAM-resident weights.
- Loop-invariant hoists cached `AttentionLayout`, precomputed GPU `(cos, sin)`
  RoPE/YaRN tables, kept `F32` norms resident on XPU, precomputed GPU flat
  block-cache indices (`BlockWindowCache` / `BlockCompressedCache`), batched
  multi-expert `ggml_moe_a8_triton` per GPU with cached `moe_align_block_size`
  tables, and replaced the 8-way `attn_output_a` loop with a single bit-exact
  grouped `ggml_moe_a8_triton` call (`297.17 ms -> 31.48 ms` across 40 layers).
- Inspecting compiled `.ttgir` confirmed both `q4_k_moe_kernel` and
  `q6_k_moe_kernel` emit Xe2 `#ttig.dpas` (`inputPrecision = tf32`), while
  stock `BLOCK_M=32, BLOCK_N=128` under-occupied Xe2 cores at `M <= 4`.
  Switching to `BLOCK_M=4, BLOCK_N=32, num_warps=2` for `Q4_K` and
  `BLOCK_M=4, BLOCK_N=16, num_warps=1` for `Q6_K` matched stock outputs
  bit-for-bit (`diff = 0.0`) while cutting 3-expert Layer-0 MoE from
  `0.805 -> 0.232 ms` (`gate`), `1.066 -> 0.390 ms` (`down`), `attn_q_b`
  from `1.446 -> 0.267 ms` (`5.42x`), `ffn_down_shexp` from
  `1.388 -> 0.188 ms` (`7.38x`), and `output.weight` from
  `52.60 -> 6.85 ms` (`7.68x`).
- `AsyncExpertDispatcher` uses a 4 KiB-aligned `pin_memory=True` host tensor
  (`ptr % 4096 == 0`) for direct NVMe-to-pinned-host reads and
  `non_blocking=True` PCIe transfers (`24.0 GiB/s` vs `14.7–17.2 GiB/s`
  unpinned), split into two 18-slot (`even`/`odd` layer) banks so Layer `L`
  speculatively prefetches Layer `L+1`'s top-6 predicted experts (`DEEPSEEK_LOOKAHEAD_PREFETCH=1`,
  default enabled when `AsyncExpertDispatcher` is active) while preserving
  authoritative routing at Layer `L+1`.
- Entropy measurements on Layer-0 experts for `Q12H`-style lossless packing
  showed `Q4_K` (`144 B/block`) at `7.753 / 8.00` bits/byte, `Q6_K`
  (`210 B/block`, `ffn_down_exps`) at `7.031 / 8.00` bits/byte (`d` `2.22`,
  `scales` `4.31`, `ql` `5.97` bits/byte), and BF16 router gates covered
  `99.987%` by a 16-entry `w=4` exponent LUT (`0.013%` escapes).
- Under the VRAM-aware Job Object guard (`12 GiB` commit floor, `16 GiB`
  physical-memory floor, `5 GiB` per-GPU free-VRAM floor, `OMP_NUM_THREADS=8`),
  combining `23.99 GiB` across B65+B60 (`4.94 GiB` static dense + `1,026`
  experts) with a temporary 21.50 GiB C: 2:1 stripe and three persistent
  `FILE_FLAG_NO_BUFFERING` cursors reached `25.52 s` total / `8.72 s` decode
  (`1.262` decode tokens/s after initial tile compilation during prefill) on
  Pass 1 and `21.86 s` total (`8.19 s` TTFT, `0.805` decode tokens/s) on
  Pass 2 with matching output tokens. Without a C: stripe (`M:` buffered
  two-turn run), Turn 1 measured `26.81 s` (`10.29 s` TTFT, `0.665` tokens/s)
  and Turn 2 measured `23.91 s` (`7.98 s` TTFT, `0.691` tokens/s). Temporary
  stripe files were removed. The 10–20 tokens/s target, repeated-word output,
  permanent striping, NPU offload of lookahead, `Q12H` `Q6_K`/router/KV
  packing, and 3-card (`ROG B60`) expansion remain open.
A separate temporary 239.41 MiB C: sidecar packed 12 experts selected from
the first half of a short saved trace; all 36 copied projections were checked
byte-for-byte against the checkpoint. An isolated guarded deterministic vLLM
run redirected 444 projection reads to the sidecar, checked five live hits
against the checkpoint, and produced the same `Hi` output tokens at 0.285
tokens/s. This single warm run is not evidence of a speedup or cold behavior.
An initial attempt failed during vLLM startup at the unchanged job memory
limit; releasing the temporary builder and buffers before startup allowed the
second run to complete, peaking at 7.94 GiB. The sidecar was deleted after
the test and is not connected to the adapter.
A second guarded chat read each selected sidecar expert's three projections
as one record, using a per-worker temporary buffer: 444 projection hits
required 148 group reads. The copied data checks and output tokens matched;
decode measured 0.287 tokens/s and peak job commit was 7.95 GiB. This is
one warm, small-sidecar run, not proof of an end-to-end speedup.
A physical-read microbenchmark on C: packed 12 experts, checked all 36
projections, and read the same 242.3 MiB either as 36 projection reads or
12 full-expert reads. Six alternating passes had median batch times of
43.95 ms and 43.72 ms respectively. Both modes used the same already
contiguous layout, so this measures call grouping, not the benefit of
rearranging originally scattered weights or prefetching them ahead of use.
The disposable sample was removed.
Repeating on M: compared those experts' original scattered checkpoint ranges
with a verified packed sample on the same SSD. Six alternating cold passes
read approximately 242 MiB each and had median batch times of 58.77 ms
for 36 original reads versus 44.97 ms for 12 packed reads. This combines
layout and call grouping, and is not an end-to-end inference measurement.
The checkpoint was unchanged and the temporary sample was removed.

A short `Hi` trace (five prompt tokens and five subsequent processed tokens)
was also replayed through simulated bounded expert caches. Excluding the first
token, per-layer LRU hit 34.8% of requested expert bytes with an 8 GiB budget,
50.8% with 16 GiB, and 56.2% with 32 GiB. These are simulations on one short
trace, not measured cache speedups.
An isolated 256 MiB CPU LRU pool was then tested on layer 0 with two
alternating sets of six expert IDs and the SYCL expert path on both GPUs.
Across ten paired random inputs the pooled and existing outputs matched at
`rtol=atol=1e-5`. The last six paired runs had medians of 22.5 ms pooled
versus 27.5 ms existing; repeated-set pool hits took 12.2–13.6 ms and
alternating-set misses 31.5–39.6 ms. The two sets exceeded the pool, causing
98 projection hits and 82 misses over the ten runs. This deliberately
repeating one-layer microbenchmark is not an end-to-end speedup or a
representative routing trace.

An optional per-layer host pool is now connected to the eager adapter. The
exact router still selects experts; the pool retains previously cached selected
experts first and uses remaining slots for other selected experts. It does not
prefetch or use the NPU. Its byte limit applies to cached projection arrays;
the process also needs memory for the model, staging and other allocations.
With a 1 GiB budget, a seven-token fixed-input full-model comparison measured
4.440 s pooled versus 4.238 s and 3.909 s for surrounding unpooled runs.
There were 435 cached-projection hits and 405 misses out of 5,040 projection
requests, and 120 cached arrays matched checkpoint reads byte-for-byte. The
greedy tokens agreed at the three checked output positions, but one of 280
layer routing decisions differed in both the pooled comparison and the
unpooled repeat, so numerical equivalence is not established.

In the guarded vLLM chat test, a 1 GiB pool reached the 8.5 GiB job commit
limit during startup. Two 384 MiB runs failed after several generated tokens
with an out-of-order request position; in one the scheduler expected position
9 but the GPU supplied 8. A separate instrumented 384 MiB run reached the
job commit limit and failed with Level Zero out-of-device-memory during the
forward before a position mismatch occurred. These observations do not prove
the cause of the earlier mismatch. The same chat completed with 128 MiB and
256 MiB budgets, at 0.241 and 0.232 decode tokens/s respectively, repeating
`can` in both cases. A direct, unpooled model run outside the vLLM scheduler
generated the same first six output token IDs through the repetition. This
does not determine whether the repetition reflects a model or numerical
implementation issue. These runs are not quality or speedup validation.
The pool is disabled by default and should not be treated as a serving
recommendation.

On one pre-existing CPU reference trace for token 1234, the direct FP32 XPU
model's first-layer normalized input matched at the displayed precision;
Q/KV projection errors began around 0.4% relative RMS, and a different
sixth routed expert appeared at layer 8. These are comparison results between
different implementations and arithmetic, not proof of which is more
accurate or of the cause of the chat repetition.
Using each layer's actual router input to predict the next layers' six
experts matched 71.2%, 64.5%, and 58.4% of selections one, two, and three
layers ahead, respectively. These are CPU predictions on the same short trace,
not NPU-driven prefetch results. The actual DeepSeek router uses
`sqrt(softplus(logits)) + bias` for selection, so the older switchman's
raw/sigmoid scoring cannot be reused without adapting it.

On a separate single-token CPU reference trace, one-layer-ahead top-six
predictions recalled 61.5% of actual selections across 39 layer pairs.
Splitting these pairs by predicted sixth-to-seventh score gap gave 64.0%
recall in the smaller-gap half and 59.2% in the larger-gap half. Taking
the top 12 predicted experts contained all six actual experts in 43.6% of
pairs, versus 56.4% for the top 24. This tiny trace does not validate
confidence calibration or the effectiveness of wider prefetch; in
particular, the gap alone should not be treated as a proven lock-in signal.

For a separate 16-processed-token deterministic vLLM `Hi` trace, an offline
chronological replay used the current layer's six-expert set as a fingerprint
and selected the nearest prior fingerprint at that layer, using only earlier
tokens. On 585 one-layer-ahead decisions it recalled 43.4% of selected experts,
versus 36.3% when simply predicting the previous token's selections; an exact
fingerprint match was available for only 3.9% of decisions. On the same
decisions, applying the future layer's actual router to the current layer's
input recalled 72.5%. The replay reconstructed all 640 recorded current-layer
routes exactly. This is one short conversation, and none of these replay
figures measures prefetch readiness, bandwidth, or end-to-end speed.
`deepseek_expert_fingerprint.py` contains a separate bounded experimental
lookup: keys are the source layer and its unordered active experts; values
are recent observed routes for later target layers. It uses exact hash
matches first, then the closest nonzero expert overlap, and learns only when
`observe` is called with an actual route. Entry count and history per path
are bounded. It neither performs I/O nor changes the router, and is not
connected to the adapter or NPU. Replaying the same trace chronologically
with 640 entries and six candidates recalled 42.8% one layer ahead.
A guarded vLLM `Hi` run also exercised the lookup in shadow mode: it
returned predictions on 560 of 624 one-layer opportunities and recalled
1,501 of 3,744 selected experts (40.1%, counting missing predictions as
misses). Lookup and learning took 0.130 seconds in a 63.469-second chat,
decode was 0.273 tokens/s after the first token, and the output tokens
matched the deterministic baseline. No weights were prefetched, so this
does not establish an inference speedup.
An offline reciprocal-rank fusion selected its fingerprint weight on the
first eight trace tokens and evaluated the last eight. At two layers ahead,
six-candidate recall rose from 65.5% for router-only lookahead to 66.9%
with fingerprint fusion; at three layers, from 59.9% to 62.7%. At one layer,
training selected no fingerprint contribution. With 12 candidates, the
two- and three-layer recalls rose from 80.9% to 83.1% and 75.6% to 77.9%.
This tiny correlated holdout is not evidence of generalization or a runtime
speedup; neither fusion nor NPU-driven prefetch is integrated.

An isolated OpenVINO test used the real layer-1 router matrix on the Intel AI
Boost NPU. For 20 random inputs its top-six selections matched an FP32 CPU
reference in 120 of 120 choices after applying DeepSeek's scoring on CPU.
Median NPU matrix inference was 0.493 ms over 100 calls, excluding CPU scoring
and model-to-NPU transfers. This does not establish end-to-end NPU performance
or exact routing for all inputs; any lookahead must remain speculative.
Combining three real router matrices in a single NPU graph took 0.941 ms
median over 100 calls; after CPU scoring, all 360 selected experts agreed
with the CPU reference across 20 random inputs. This is a fixed three-layer
matrix benchmark, not an end-to-end prefetch benchmark.
Because the existing OpenVINO installation uses Python 3.10 while the
DeepSeek environment uses Python 3.12, an isolated pipe-based Python 3.10
worker was also tested. Three-layer NPU round trips measured 0.912 ms median
and 1.038 ms p95 over 100 calls; 360 of 360 top-six choices matched the CPU
reference on 20 random inputs. This includes pipe dispatch but excludes
model-to-host synchronization, CPU scoring and prefetch.

An isolated CPU-predicted next-layer prefetch prototype was slower in one
seven-token run: warm positions 1–6 took 32.10 s with prefetch versus 23.92 s
without. The baseline ran first; this is not a controlled throughput benchmark.
Prefetch supplied 3,489 of 5,040 expert projection requests. In a separate
three-token check, all 1,404 prefetched projection hits were checked byte for
byte against the checkpoint and router IDs agreed with two baseline runs.
Hidden states nevertheless differed at strict `1e-5` tolerances: baseline
repeat runs showed similar variation. Neither correctness nor a speedup is
established, and this prototype is not integrated.

An isolated pinned-host-memory (UVA) test matched copied-device-buffer expert
outputs after changing Q4_K and Q6_K weights on both GPUs. For these individual
warm projections, however, median Q6_K UVA execution took 7.36–7.50 ms versus
1.42–1.47 ms for copying the pinned data to the GPU and executing there.
Q4_K UVA was also slower (about 0.56 ms versus 0.38 ms). These are kernel
microbenchmarks, not end-to-end cache comparisons; they do not justify
switching the adapter to direct UVA execution.

For I/O, four independent file handles read the same warm expert samples
faster than the shared lock in an isolated rotating-order microbenchmark;
three sample reads also matched checksums. In a separate seven-token model
comparison (locked first), warm median time was 4.373 s with the lock and
4.257 s with independent handles. The runs differed in one of 280 routing
decisions and are subject to the model's existing numerical variation, so
this does not establish a reliable speedup or equivalent generation. The
reader still uses the shared lock. A subsequent guarded vLLM chat using a
four-handle experimental pool did not finish within the five-minute deadline
and was terminated. Its cause is not established; the pool was not integrated.

An isolated layer-zero Triton test compared the existing 3/3 expert split
with four experts on the B65 and two on the B60. Across eight warm,
alternating-order trials, medians were 32.8 ms and 32.5 ms respectively;
outputs matched at `rtol=atol=2e-5` in ten paired trials. This small
microbenchmark does not establish a meaningful speedup or end-to-end
equivalence, so the 3/3 adapter remains unchanged.

The adapter requires eager execution, TP/PP/DP/PCP/DCP=1, and no
microbatching, prefix caching, speculation or LoRA.
Its model-parallel expert paging is independent of vLLM tensor parallelism.
The prepared HF configuration declares three DSpark draft stages, but the
local Q4_K_M GGUF contains no draft tensors. A separate
[1214 DSpark GGUF sidecar](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF)
is published, but has not been downloaded or validated with this adapter.
The adapter does not implement DSpark; V4.1 DSpark is not classic MTP.
The adapter checks HF vocabulary, hidden size, layer and attention dimensions,
expert counts, sliding window, and context length against the GGUF before
execution, including the dimensions required by its paged cache layout.
The upstream tokenizer and chat template were checked against this GGUF:
112 text samples matched llama.cpp tokenization, and the vLLM V4.1 prompt
encoder matched the upstream chat template for tested chat and tool prompts.
These checks do not establish chat generation or tool-call correctness.
For short CPU llama.cpp comparisons, the FP32 prototype matched the greedy
next token for `Hello` and `2 + 2 =`, but their probability distributions
differed. These smoke tests do not establish generation quality.

Repeated direct-model experiments found that the FP32 oneDNN matrix multiply
in mHC can vary on identical inputs. On one captured layer-zero input, 39 of
39 repeats varied with deterministic algorithms disabled; the largest
matmul difference was 1.91e-6. Across three short full-model runs this small
variation began in layer zero and was amplified; in another serial-only
comparison a later token's logits differed by 10.4% relative RMS even though
the greedy tokens matched. With `torch.use_deterministic_algorithms(True)`,
three direct three-token runs were bit-identical in the captured layer outputs
and logits. This is a limited reproducibility test, not proof of correctness
or determinism for all inputs. Two guarded vLLM `Hi` runs in deterministic
mode achieved 0.272 and 0.274 tokens/s and still repeated `can`. The baseline script
supports opt-in `--deterministic`; it does not change the default serving
configuration.
The oneDNN log identifies the mHC operation as an FP32 GPU GEMM but does not
establish its generated machine instructions. An unintegrated direct
quantized Triton mHC prototype was bit-identical across two short runs and
used DPAS in its generated kernel, but its guarded vLLM `Hi` run achieved
0.226 tokens/s with the same repeated response. It was not adopted.

Do not enable the generic GGUF loader for this model: it copies
whole tensors, including the very large Engram table.

## Running

The probes use the repository's Python 3.12 XPU environment, a GGUF Python
checkout that knows `deepseek41`, and an isolated Arc GGUF plugin providing
Triton kernels. Set `$ggufPy` and `$plugin` to those existing checkouts or
installations; they are not installed into the serving environment. Run from
the repository root:

```powershell
$ggufPy = 'D:\agent-wt\q12h-moe\gguf-py'
$plugin = '<isolated-plugin-directory>'
$probe = Join-Path (Get-Location) 'probe\deepseek_v41'
$env:PYTHONPATH = "$probe;$(Get-Location);$plugin;$ggufPy;$(Get-Location)\src\vllm-035;$(Get-Location)\.venv312-035\Lib\site-packages"
$env:PATH = 'C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin;' + $env:PATH
$env:TRITON_INTEL_DEVICE_EXTENSIONS = 'cl_intel_subgroup_matrix_multiply_accumulate cl_intel_subgroup_2d_block_io cl_intel_bfloat16_conversions'
$env:VLLM_GGUF_USE_CUDA = '0'
$python = '.\.venv312\Scripts\python.exe'
$model = 'M:\models-b60\DeepSeek-V4.1-Flash-1214-Q4_K_M\DeepSeek-V4.1-Flash-1214-Q4_K_M.gguf'

& $python -m unittest -v test_deepseek_gguf_paging test_deepseek_gguf_routes test_deepseek_gguf_hash test_deepseek_gguf_attention test_deepseek_gguf_validate test_deepseek_xpu_model test_deepseek_xpu_batch test_deepseek_xpu_block_cache test_deepseek_vllm_config test_deepseek_expert_fingerprint test_deepseek_vram_and_cursors
& $python "$probe\deepseek_validate_gguf_probe.py" $model
& $python "$probe\deepseek_hash_xpu_probe.py" $model
& $python "$probe\deepseek_paging_xpu_probe.py" $model
& $python "$probe\deepseek_expert_xpu_probe.py" $model
& $python "$probe\deepseek_routed_xpu_probe.py" $model
& $python "$probe\deepseek_mhc_xpu_probe.py" $model
& $python "$probe\deepseek_sparse_xpu_probe.py" $model
& $python "$probe\deepseek_attention_xpu_probe.py" $model
& $python "$probe\deepseek_attention_fp32_xpu_probe.py" $model
& $python "$probe\deepseek_block_cache_xpu_probe.py" $model
& $python "$probe\deepseek_sources_xpu_probe.py" $model
& $python "$probe\deepseek_sources_xpu_probe.py" $model --dtype fp32
& $python "$probe\deepseek_sources_xpu_probe.py" $model --dtype fp32 --block-cache
& $python "$probe\deepseek_decoder_xpu_probe.py" $model
& $python "$probe\deepseek_model_io_xpu_probe.py" $model
& $python "$probe\deepseek_batch_xpu_probe.py" $model
& $python "$probe\deepseek_batch_xpu_probe.py" $model --block-cache
& $python "$probe\deepseek_model_xpu_probe.py" $model
& $python "$probe\deepseek_model_xpu_probe.py" $model 1234 16 --dtype fp32
& $python "$probe\deepseek_engram_xpu_probe.py" $model
& $python "$probe\deepseek_moe_xpu_probe.py" $model
```

For the experimental vLLM adapter, add
`$probe\experimental-plugin` to `PYTHONPATH`, set
`VLLM_PLUGINS=deepseek_paged_experimental` and `DEEPSEEK_PAGED_GGUF` to the
checkpoint, and use the `deepseek_v41_paged` load format. The model path must
point to a matching DeepSeek V4.1 HF configuration and tokenizer, not the GGUF
file. To create these outside the model folders, run
`& $python "$probe\prepare_hf_config.py" '<new-config-directory>'`. It downloads
only the upstream config, tokenizer and chat template at one pinned revision,
then removes the HF FP8 declaration because GGUF supplies the quantization.
It refuses to overwrite an existing output directory. Keep the plugin directory
off normal serving environments' `PYTHONPATH`; it replaces the V4.1 model
registration when loaded.

The short baseline above also sets `VLLM_ENABLE_V1_MULTIPROCESSING=0` and
`DEEPSEEK_PAGED_CONFIG` to the prepared HF directory. Run
`& $python "$probe\deepseek_vllm_baseline.py"` for the two short chats, or
add `--depth-only` for the 33-token retrieval check. Run these under an
appropriate memory guard; the model reads several GiB per token.
For a bounded pool experiment only, set `DEEPSEEK_EXPERT_POOL_BYTES` to a
positive integer byte budget; unset it or set it to `0` to disable the pool.
The pool shares that budget across layers and cannot exceed six experts per
layer. A budget too small for one expert is rejected.
Alternatively, set `DEEPSEEK_VRAM_CACHE_BYTES` (bytes or `auto`, with
`DEEPSEEK_MIN_VRAM_FREE_BYTES` defaulting to 4 GiB per card) to populate
`VRAMWeightCache` and `DEEPSEEK_EXPERT_CURSORS` (with optional
`DEEPSEEK_STRIPE_MANIFEST` and `DEEPSEEK_EXPERT_UNBUFFERED=1`) to enable the
persistent `OVERLAPPED` `AsyncExpertDispatcher` cursor pool. Set
`DEEPSEEK_LEAN_GGUF=0` to fall back to `gguf.GGUFReader` instead of the lean
header parser.

Set `DEEPSEEK_EXPERT_BACKEND=triton` to call the Triton expert kernels
directly without falling back to the optional scalar SYCL kernel. This mode
requires `cl_intel_subgroup_matrix_multiply_accumulate` in
`TRITON_INTEL_DEVICE_EXTENSIONS`; leave the variable unset for the existing
automatic backend selection. `deepseek_vllm_baseline.py --require-triton`
checks that explicit selection. A fresh Triton cache may also require MSVC
initialized with `vcvars64.bat` and `CC=cl` in the same process.

With Qwen unloaded, two guarded FP32, 64-token-limit vLLM `Hi` runs using that
explicit Triton path produced 12 tokens at 0.255 and 0.267 tokens/s after the
first, with 26.4 and 24.2 seconds to first token and 17 final context tokens.
Their response was
`Hello! How can\n can I help you today?`; the repetition remains unresolved.
In a separate 33-token prompt, a short retrieval test returned `813` with
158.2 seconds to first token and 35 final context tokens. It peaked at 8.46 GiB
against the 8.5 GiB job commit cap; the configured 64-token limit itself and
long-context retrieval were not tested.
The isolated cache for that run contains DPAS TTGIR for the Q4_K and Q6_K
expert and dense GEMM variants on the two devices. This confirms those matrix
kernels use the Intel matrix path, not that every operation is matrix
accelerated. It does not validate long context, overall generation quality,
or a 10-20 tokens/s target. The optional SYCL expert implementation uses scalar
multiply-accumulate loops and is not an XMX path.

An unintegrated prototype overlapped the shared expert with the routed experts.
In two direct three-token comparisons its warm per-token median was 3.85-4.04 s
versus 4.28-4.91 s for serial execution, and the same greedy tokens were
produced. One overlap run nevertheless had a 10.4% relative-RMS logit
difference at one position; a repeated serial run differed by 0.15% there.
Sixteen isolated layer/input comparisons matched within `rtol=atol=1e-5`,
but do not settle the full-model discrepancy. A later serial-only comparison
also showed a 10.4% difference at that position, so this cannot be attributed
to overlap. In an actual guarded vLLM `Hi`
run the prototype reached 0.253 tokens/s, slower than the 0.255 and 0.267
serial runs, with the same repeated response. It has not been integrated.

A second unintegrated prototype split the existing dense-projection staging
budget in half to overlap the next file read with GPU work. Its isolated
output projection median improved from 200.9 ms to 132.7 ms with matching
outputs, but an actual guarded vLLM `Hi` run achieved only 0.238 tokens/s
with the same repeated response. The isolated projection speedup therefore
did not translate into an end-to-end speedup in this test.
Reusing one host and device dense-staging buffer instead of allocating them
per projection improved a direct model comparison (3.54 s versus 4.32 s
warm median) with bit-identical logits, but a guarded vLLM `Hi` run reached
0.267 tokens/s versus 0.272 and 0.274 in uncached deterministic runs. This
prototype was not integrated either.
In a separate vLLM memory probe, after three forwards the PyTorch XPU allocator
reported 0.145 GiB reserved on GPU 0 and 0.021 GiB on GPU 1 while the
process's private commit was 8.002 GiB. Emptying the allocator cache reduced
reported GPU reserves to 0.029 and 0.000 GiB, but did not change the reported
8.002 GiB private commit at that point. This does not identify the source of
the remaining commit or make a substantial weight cache safe under the guard.
An unintegrated 517.8 MiB GPU output-weight cache did fit in one deterministic
`Hi` run, but peaked at 8.45 GiB of the 8.5 GiB job cap and measured 0.268
tokens/s versus 0.272 and 0.274 in uncached runs. It is not evidence of an
end-to-end improvement or sufficient safety margin for general use.

For a small eager smoke test, explicit `--kv-cache-memory-bytes` skipped the
startup memory-profiling forward in this build. A 32 MiB test allocation
provided 256 cache tokens; it is not a general serving recommendation.
`--gpu-memory-utilization` still affects the XPU worker's startup free-memory
check even with an explicit KV allocation. Manual sizing does not bound the
pager's staging allocations. The native weight-offload and safetensors
prefetch flags do not manage the GGUF pager's weight reads; the build's native
prefetch offloader also creates a CUDA stream.

Paging limits are per read, not a global memory reservation. The prototypes
use the existing Windows guard's loading commit and physical-memory floors;
its current defaults are experimental. Checks before mapping and between reads
cannot prevent sudden allocations elsewhere or during initialization. The
probes create GPU contexts and use disk bandwidth; monitor headroom and the
serving workload while they run.

### 3-Card Hybrid Cluster Extension (`ProArt B65 + ProArt B60 + ROG B60`, 2026-12-16)

Optional 3-way shard and remote-activation modules (`deepseek_shard_lru.py`,
`rog_moe_daemon.py`, `deepseek_rog_client.py`, and `test_deepseek_3way_and_rog.py`,
activated via `DEEPSEEK_3WAY_MANIFEST`, `DEEPSEEK_ROG_ENDPOINT`,
`DEEPSEEK_ROG_KEY_FILE`, and `DEEPSEEK_RAM_LRU_BYTES`) extend the prototype
across three Intel Arc Battlemage GPUs while keeping attention and KV caches
100% local on `ProArt`:
- **3-way `4 KiB`-aligned expert shards (`120/120` CRC32 spot checks):**
  `shard0.bin` (`eid % 3 == 0` on `C:`), `shard1.bin` (`eid % 3 == 1` on `M:`),
  and `shard2.bin` (`eid % 3 == 2` on `ROG` local NVMe, `102.18 GiB` each).
  Zero-copy `(gu_q4, dn_q4)` and `(gu_q6, dn_q6)` VRAM slabs (requiring
  `tl.int64` expert pointer promotion in `vllm_gguf_plugin` for slabs above
  `2.14 GiB`) hold `780` experts on `B65`, `674` on `B60`, `374` (`8.0 GiB`)
  in disjoint `ProArt` DDR5, plus `1,020` in `ROG B60` VRAM and `374` (`8.0 GiB`)
  in `ROG` `mmap` DDR (`3,222` total cached routed experts + dual-resident
  dynamic `shexp` balancing).
- **Activation-only `RGATE1` RPC (`10.10.10.2:50055`):** authenticates once via
  32-byte mutual HMAC-SHA256, then exchanges `10.3 KiB` `BF16` activations +
  expert IDs out and `10.0 KiB` `BF16` partial sums back over `10 GbE`
  (`6.72 ms` wire RTT + `26.66 ms` `ROG` Xe2 compute across 40 layers).
- **Fused Xe2 Triton kernels:** 2-launch `fast_mhc_pre_delayed` with fused
  `RMSNorm`, `fast_mhc_output_norm`, `_fused_q_a_kv` + `fast_split_qkv_rmsnorm`,
  zero-slice `fast_apply_rotary_qkv`, `640`-stride-aware `fast_gather_mla_history`,
  `fast_indexer_scores`, `oneDNN` `torch.mm` + 1-launch top-6 router,
  `fast_reduce_3card_moe`, and `t=0` parallel Engram prefetch + `16,384`-row LRU.
- **Measured guarded 3-card vLLM results (`BF16`, `max_num_batched_tokens=32`):**
  `13.49 s` engine startup; warm `Hi` (`5` prompt + `12` generated tokens)
  reached **`10.055 decode tokens/s`** (`1.750 s` wall, `0.628 s` TTFT) with
  bit-identical greedy token IDs (`[19923, 3, 1730, 588, 201, 588, 342, 1694,
  440, 4316, 33, 1]`), while 32-token `fib(n)` generation completed in
  `20.42 s` wall (`2.345 decode tokens/s`, `98.5%` memory hit rate on `ROG`),
  maintaining `>= 14.16 GiB` free system commit and `>= 29.61 GiB` free
  physical RAM throughout.
- **256K Long-Context & Live Hermes Serving (`serve_deepseek_v41.py`, `run-deepseek-v41-server.input.cmd`):**
  `RingWindowCache` (`256`-slot ring for all 40 SWA layers) + 4 paged compressed
  MLA source layers (`[2, 8, 14, 20]`) provide `294,912` physical KV tokens
  (`max_model_len=262144`) in `1.41 GiB` VRAM. Non-evicting 3-card `BM=32`
  16-expert wave prefill (`max_num_batched_tokens=8192`, `unbuffered`/`O_DIRECT`
  wave handles + OS-cached `M=1` decode handles, `--speculative none`) measured
  whole-model uncached `PP` of **`30.89 tok/s`** (`1,827` tokens), **`56.79 tok/s`**
  (`3,741` tokens), **`75.44 tok/s`** (`7,474` tokens in `99.07 s`, `1.16 -> 1.34 tok/s`
  `TG`), and **`66.68 tok/s` `PP` + `1.23 tok/s` `TG`** (`1.59 tok/s` tail) on a
  live **`15,015`-prompt + `195`-output** Hermes agent turn (`383.70 s` end-to-end).

