# Qwen4 35B-A3B on vLLM (Intel Arc, Windows): Root-Caused & Fixed (2026-12-13)

Originally written 2026-12-13 by Claude; root-caused, profiled, and fixed 2026-12-13 afternoon.
Every number below is measured on the local B65 (32 GB) + B60 (24 GB) pair.

## Headline Results (Before vs After)

| Case | Before (`--enforce-eager`, 2026-12-12) | After (`FULL_DECODE_ONLY` graphs + fused HC + staged PLE) | After + **MTP (`mtp = 3`)** | llama.cpp reference |
|---|---:|---:|---:|---:|
| **2 cards (B65+B60, 256K), 1 request** | 5.6–5.9 tok/s | **53.5 tok/s** (`18.7 ms/tok`) | **110.2 tok/s** (`9.1 ms/tok`, w/ Xe2 XMX DPAS) | 57 tok/s (`gps` + MTP) |
| **2 cards (B65+B60, 256K), 3 concurrent** | 13–15 tok/s | **133.3 tok/s** (`22.5 ms/step`) | **196.1 tok/s** (`65.4 tok/s` each!) | — |
| **2 cards (B65+B60), 50.3K -> 51.7K Hermes + 19 tools** | — | — | **67.3–70.2 tok/s** (`0` NaNs across 18×1.4K runs) | — |
| **1 card (B65 only, 32K + Vision), 1 request** | untested (13.1 tok/s eager) | **52.5 tok/s** (`19.1 ms/tok`) | **79.3–80.2 tok/s** (`12.5 ms/tok`) | 47 tok/s (`1card` + MTP) |
| **1 card (B65 only), 3 concurrent** | untested (38.4 tok/s eager) | **117.6 tok/s** (`25.5 ms/step`) | **77.9 tok/s** | — |
| **First request after load** | 65.1 s | **0.58 s** | **0.33 s** | — |
| **Stochastic (`temp=1.0, top_k=20, top_p=0.95`)** | — | — | **77.1 tok/s** (2-card) / **69.1 tok/s** (1-card) | — |
| **Tool call (`--tool-call-parser qwen4`)** | HTTP 200 (slow) | HTTP 200 | **HTTP 200 in 0.56 s**, exact args | — |

### Prompt Processing (PP, 0% prefix-cache hit) & Decode (TG) by Context Depth — Live Router (`qwen4-35b-a3b-vllm-w4a16`, 256K)

| Context / Prompt Size | Cold PP Before Xe2 QSA Tuning | **Cold PP After Xe2 QSA Tuning** | **Cold TTFT** | **Decode (TG) at Depth** |
|---|---:|---:|---:|---:|
| **~512 tokens** | 666.5 tok/s (`0.82 s`) | **1,904.2 tok/s** | **0.28 s** | **84.4 tok/s** (87.3 on code) |
| **~2K tokens** | 381.5 tok/s (`5.38 s`) | **2,656.2 tok/s** | **0.77 s** | — |
| **~4K tokens** | 251.3 tok/s (`16.11 s`) | **2,199.1 tok/s** | **1.84 s** | — |
| **~8K tokens** | 216.0 tok/s (`37.29 s`) | **2,000.1 tok/s** | **4.03 s** | **76.6 tok/s** |
| **~16K tokens** | 198.9 tok/s (`80.72 s`) | **1,868.9 tok/s** | **8.59 s** | **68.7 tok/s** |
| **~32K tokens** | 185.6 tok/s (`172.70 s`) | **1,679.9 tok/s** | **19.08 s** | **70.7 tok/s** |

## Why It Was Slow (Measured with `torch.profiler` CPU + XPU)

Profiling 1-card eager (`tp1_eager`) revealed that **actual GPU kernel execution on a single B65 was only ~22.5 ms/token** (~44.4 tok/s raw 1-card ceiling, ~66 tok/s 2-card ceiling), broken down as:
- All 515 BF16 GEMMs (`gemm_kernel`): **10.69 ms/tok**
- All 80 W4A16 MoE grouped GEMMs (`w4a16_policy_m_8`): **3.95 ms/tok**
- All 10 QSA sparse-attention + indexer layers: **1.54 ms/tok**
- PLE n-gram host-RAM lookup: **1.48 ms/tok**
- All 30 SYCL Gated DeltaNet (`gdn_attention`) layers: **0.58 ms/tok**

Yet wall time was **76.5 ms/tok (13.1 tok/s)** on 1 card and **172 ms/tok (5.8 tok/s)** on 2 cards because the engine was completely **CPU kernel-launch-bound**:

1. **3,042 Level-Zero kernel launches per token per rank (`6,084` serialized across two ranks under `OneProcExecutor`'s baton).** Because `--enforce-eager` disabled XPU graphs and `OneProcExecutor` strictly alternates host threads around oneDNN matmuls (`BATON-FINDINGS.md`), Rank 0 and Rank 1 took turns paying ~76 ms of Python/SYCL/Level-Zero launch overhead each (`2 × 76.5 ms + baton/spin ≈ 172 ms/tok = 5.8 tok/s`).
2. **Unfused Python `HyperConnection` in `vllm/models/qwen4_exp/xpu/model.py` accounted for ~50% of all host CPU dispatch (`67.6 ms/step` CPU!).** Unlike `nvidia/ops/hc.py`, `xpu/model.py` ran ~22 separate eager ATen ops per HC block (81× per token, even recomputing `1.0 + hc_norm.weight.float()` from scratch every call) plus separate `down` and `inject` skinny GEMMs and an unused `residual.mean(dim=1)` on all 40 layers.
3. **Why `--enforce-eager` was "required": `Qwen4ExpPLE.lookup` ran `rows.reshape(-1).cpu()` synchronously inside Layer 1's `forward()`.** Attempting XPU graph capture crashed at `xpu/model.py:532` with `UR_RESULT_ERROR_UNKNOWN` because device-to-host `.cpu()` sync is illegal during Level-Zero stream capture. Because Layer 1 PLE's token-id hash depends only on `input_ids`, `query_start_loc`, and `ngram_context` (never Layer 0's hidden states), staging it in `Qwen4ExpModelState.prepare_inputs` outside the graph unblocked `FULL_DECODE_ONLY` XPU graphs cleanly.
4. **No MTP speculative decoding (`speculative_config=None`).** All llama.cpp Qwen4 presets (`47 tok/s` 1-card, `57 tok/s` 2-card) run `draft-mtp` (`draft_n = 4`), whereas vLLM was decoding 1 token/step even though the checkpoint ships all 797 `mtp.*` weights.

## Suspects Ruled Out (Red Herrings)

- **`auto_round_kernel` missing (Suspect #3):** Harmless. Without ARK, `XPUExpertsWNA16` dispatches to `vllm-xpu-kernels`'s native Xe2 CUTLASS DPAS `w4a16_policy_m_8` kernel, which runs all 80 MoE grouped GEMMs in **3.95 ms/tok** total on 1 card (~2 ms on 2 cards).
- **`vllm-xpu-kernels 0.1.16.dev19` vs `0.1.18.1` (Suspect #4):** `0.1.16.dev19` already has `_xpu_C::gdn_attention` (0.58 ms/tok across 30 layers), `cutlass_grouped_gemm_interface` Xe2 W4A16, and `_C::top_k_per_row_decode`. Only one compatibility shim was needed for MTP: transposing unquantized BF16 MoE weights `[E, N, K] -> [E, K, N]` in `xpu_moe.py` when `prepack_weights()` is absent.
- **PLE n-gram table in system RAM (Suspect #6):** Only **1.48 ms/step** (~0.7 ms after deduplicating Rank 1's gather in `OneProcExecutor`).
- **B65 (32 GB, 608 GB/s) + B60 (24 GB, 456 GB/s) asymmetry:** Both cards have identical compute (`20 Xe-cores / 160 XVEs / 18 MB L2`, `is_xe2=True`, `g31` vs `g21`). Under 50/50 TP=2, B60 paces memory bandwidth (`2 × 456 = 912 GB/s` effective vs `1,064 GB/s` sum, a ~14% ceiling trim) and clamps per-card KV cache to B60's free memory, which still beats 1-card B65 (`608 GB/s`) at `batch >= 2` and unlocks full 256K context + 193 tok/s concurrent throughput. Also verified `OneProcExecutor` beats 2-process `mp` (`53.5` vs `46.0 tok/s`) because Qwen4 executes 80 `all_reduce`s per step.

## Fixes Applied (in `src\vllm-035` and `server\`)

| File | Fix |
|---|---|
| `src\vllm-035\vllm\models\qwen4_exp\xpu\model_state.py` | Pre-stage PLE n-gram embeddings into a static device buffer in `prepare_inputs` (outside XPU graph capture/replay) and keep fixed-address `ple_query_start_loc` / `ngram_context` buffers. |
| `src\vllm-035\vllm\models\qwen4_exp\xpu\model.py` | Consume staged PLE buffer during graph capture/replay, deduplicate Rank 1's host gather under `OneProcExecutor`, fuse `key_proj + value_proj`, replace eager Python `HyperConnection` with Triton `grouped_gemma_rmsnorm` / `hc_silu` / `hc_gate_mix` / `hc_combine` / `hc_combine_norm` + merged `down + inject` GEMM, and drop unused per-layer `residual.mean(dim=1)`. |
| `src\vllm-035\vllm\models\qwen4_exp\xpu\mtp.py` | Wire `Qwen4ExpMTP` to QSA (`qwen_sparse_attention`), `get_draft_quant_config`, `packed_modules_mapping`, `GemmaRMSNorm`, `ReplicatedLinear` FC stages, and `get_top_tokens` (8-byte rank-local argmax reduction). |
| `src\vllm-035\vllm\model_executor\layers\fused_moe\experts\xpu_moe.py` | Transpose BF16/FP16 MoE weights (`[E, N, K] -> [E, K, N]`) when `vllm-xpu-kernels < 0.1.18` lacks `prepack_weights()` (fixes unquantized BF16 MTP MoE layer). |
| `src\vllm-035\vllm\platforms\xpu.py` & `vllm\config\vllm.py` | Cap vLLM 0.35's split `prefill_cudagraph_capture_token_sizes` / `decode_cudagraph_capture_request_sizes` / draft decode request sizes to Windows XPU's 64 KB graph-safe exchange limit, and auto-enable `use_local_argmax_reduction` for greedy multi-card drafting so draft graphs exchange 8 B instead of 496 KB. (Benefits all models on 0.35!) |
| `src\vllm-035\vllm\platforms\interface.py` & `vllm\v1\worker\gpu\cudagraph_utils.py` | Make `profile_cudagraph_memory`'s throwaway graph pool per-rank under `OneProcExecutor` so profiling teardown never drops the real rank pool's `CachingHostAllocator` `use_count` to 0. |
| `src\vllm-035\vllm\distributed\device_communicators\xpu_oneproc.py` | Default `ALIGN_REPLAYS` (`VLLM_XPU_ONEPROC_ALIGN`) to `1` so Rank 0 waits for Rank 1 to finish host input staging / graph capture before launching `replay()`. |
| `src\vllm-035\vllm\platforms\xpu.py`, `server\run-router.input.cmd`, & `server\vllm-router.input.py` | Ensure `oneAPI\ocloc\latest\bin` is on `PATH` and `TRITON_INTEL_DEVICE_EXTENSIONS` advertises `cl_intel_subgroup_matrix_multiply_accumulate`, `cl_intel_subgroup_2d_block_io`, and `cl_intel_bfloat16_conversions` under Windows Level-Zero / Session-0 `LocalSystem` services (`extension_utils.c` previously returned `False` for all hardware capabilities without OpenCL/`ocloc`, disabling Xe2 XMX DPAS across every Triton kernel!). |
| `src\vllm-035\vllm\models\qwen4_exp\nvidia\ops\qsa.py` & `qsa_indexer.py` | Fix `_maybe_dequant` with `tl.constexpr(...)` so BF16 KV stays `tl.bfloat16` (hitting hardware Xe2 BF16 XMX DPAS instead of unifying `fp16`/`bf16` branches to `fp32` in SLM), and use single-subgroup (`num_warps=1, STAGES=1`) tiles `((16, 32, 1), (16, 4, 1), (16, 1, 1))` / `(8, 16, 16, 1, 1)` to eliminate cross-subgroup SLM barrier hazards while cutting QSA decode latency 2.5× (boosting 1-stream decode from `87.3` to **110.2 tok/s** and 51K Hermes decode from `38.9` to **70.2 tok/s**). |
| `src\vllm-035\vllm\v1\worker\gpu\sample\states.py` & `model_runner.py` | Fix the stochastic `"duct"` (`NaN` -> token `1023`) desync under `OneProcExecutor` + `temperature > 0` + MTP: give each `SamplingStates` instance its own `np.random.RandomState(0)` (sharing global `np.random` in one process gave Rank 0 and Rank 1 different per-request seeds, causing Rank 1's GPU `seq_lens` to drift ahead of Rank 0 across `1,088`-token KV block boundaries into unallocated `block_table == 0` null pages!) and sync Rank 0's `(sampled_token_ids, num_sampled, num_rejected)` and `draft_tokens` to Rank 1 via `xpu_oneproc.exchange(..., 1)` (~7 µs on GPU). |
| `src\vllm-xpu-kernels\csrc\topk_per_row.cpp` | Reset `smemFoundTopKValues[0] = 0; smemFinalDstIdx[0] = 0;` before falling through from Step 0 (FP16 histogram) to Step 1 (FP32 histogram) and guard `dstIdx < topK` in `top_k_per_row_decode`, eliminating duplicate QSA block indices on subnormal ReLU scores. |
| `src\vllm-xpu-kernels\csrc\xpu\gdn_attn\{causal_conv1d.hpp,gated_delta_rule.hpp,xe_2\chunk_*}` | Fix 32-bit signed `int` multiplication overflow (`states_id * conv_states_stride_0` -> `int64_t`) across all 7 GDN `conv_states` pointer sites + negative-slot guards. In vLLM V1's interleaved hybrid pool (`stride_0 ≈ 6.51M` BF16 elements = `12.42 MiB/block`), once FIFO block allocation reached block `#330` (`330 × 6.51M > INT32_MAX`), 32-bit overflow wrapped `-4.0 GiB` backward and overwrote model weights in VRAM (`"duct"` / token-salad bug). Rebuilt `_xpu_C.pyd` + `gdn_attn_kernels_xe_2.dll` and verified past 600+ block allocations. |
| `server\vllm-router.input.py` & `server\models.input.ini` | Enable `graphs = full`, `mtp = 3` on `qwen4-35b-a3b-vllm-w4a16` (256K, `util = 0.85` for 4.5 GiB WDDM/allocator headroom on 24 GB B60) and `qwen4-35b-a3b-vllm-w4a16-1card` (32K, `util = 0.90`), add `mtp` support in `serve_cmd`, and bind `tp = 1` vLLM presets to their single card (`ZE_AFFINITY_MASK` + `cards_for`). |

> **Operational status (updated 2026-12-14):** `vllm-b60` router service is live and warm on `http://127.0.0.1:11434` serving `qwen4-35b-a3b-vllm-w4a16` at **512K (`max_len = 524288`) with `kv = fp8_e4m3`** (`2,176` tokens per hybrid block, `198.1 tok/s` measured across 4 concurrent streams, `20.40 GiB` B65 / `19.66 GiB` B60 dedicated VRAM). Hermes (`model.default`, `delegation`, `auxiliary.vision`, `approvals.mode = off`), `pi`, OpenCode, and `ModelDesk` roles (`orchestrator, worker, vision, cross`) all share this single hot 16-seat pool.

