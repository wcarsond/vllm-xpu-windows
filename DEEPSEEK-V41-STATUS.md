# DeepSeek V4.1 Flash 1214 (414 GiB Q4_K_M) on vLLM + Intel Arc Windows: Status & 3-Card Blueprint (2026-12-15)

Every number below is measured on the ProArt Z890-CREATOR WIFI (`Intel Arc Pro B65 32 GB` + `Intel Arc Pro B60 24 GB`, `64 GB DDR5`, `C:` CPU-direct Predator GM7 NVMe + `M:` chipset Predator GM7 NVMe) under strict Windows Job Object memory guards. Notably, the final multi-bolt benchmarks were recorded under **live non-lab CPU/RAM contention** (~36% sustained CPU load across 25 active `icx` / `clang-cl` / `cmake` / `ninja` SYCL compilation processes and ~15 GiB of concurrent host RAM usage).

---

## 1. End-to-End vLLM Scoreboard (`Hi`, 5 prompt + 12 generated tokens, deterministic Triton XMX)

| Milestone | Wall Time | TTFT | Decode `tok/s` | Key Architecture Change |
|---|---:|---:|---:|---|
| **Baseline (single-lock buffered M:)** | `68.68 s` | `26.17 s` | **`0.259`** | Shared mutex `seek+readinto`, 0 GiB VRAM residency, stock `BM=32, BN=128` tiles |
| **100% Cold NVMe (dense + experts)** | `>280 s` (aborted) | — | — | Confirmed the `4.82 GiB` static dense core must never be cold-paged |
| **Cold Dual-NVMe Cursor Pool** | `55.89 s` | `21.09 s` | **`0.316`** | 2 `C:` + 1 `M:` persistent `OVERLAPPED` `NO_BUFFERING` cursors (`13.21 s` routed experts) |
| **+ `1.31 GiB` Staticness-Ranked VRAM** | `44.94 s` | `17.01 s` | **`0.394`** | `LeanGGUFReader` (`1.30 GiB -> 7.3 MiB` commit) + top-322 `hits/byte` static tensors |
| **+ Full `4.82 GiB` Static Dense in `B65`** | `30.23 s` | `11.37 s` | **`0.583`** | 100% of dense/attn/shexp/mHC/norms/output on `B65` + `OMP_NUM_THREADS=8` (`4.39 GiB` RSS) |
| **+ Big-O Hoists + `24 GiB` `B65+B60` VRAM** | `26.84 s` | `10.01 s` | **`0.654`** | Grouped `attn_output_a` (`9.44x`), GPU RoPE/block tables, batched MoE, `1,026` cached experts |
| **+ All 3 Bolts (`M:` only, Turn 2 warm)** | `23.91 s` | **`7.98 s`** | **`0.691`** | Xe2 `BM=4, BN=16/32` tiles + `pin_memory` DMA + 2-bank `L->L+1` lookahead prefetch |
| **+ All 3 Bolts (`2:1 C:+M:` cold NVMe)** | **`21.86 s`** | `8.19 s` | **`0.805` steady / `1.262` burst** | `8.72 s` decode (`792 ms/tok` = `1.262 tok/s`) on Pass 1; `21.86 s` total wall on Pass 2 |

All runs produced identical greedy token IDs (`[19923, 3, 1730, 588, 201, 588, 342, 1694, 440, 4316, 33, 1]`). Note: the `can\n can` repetition on `Hi` and long-context quality validation remain open items independent of the I/O and kernel pipeline.

---

## 2. Fleet-Wide Xe2 Triton Kernel Speedup (`patches/vllm-gguf-plugin-005-xe2-tiles.patch`)

Inspecting compiled `.ttgir` in `deepseek-dpas-verified\rank0` confirmed that both `q4_k` and `q6_k` kernels emit hardware Intel Xe2 `#ttig.dpas` (`systolicDepth = 8, executionSize = 16, inputPrecision = tf32`) — **no scalar fallback**. However, `vllm_gguf_plugin` hardcoded `TRITON_BLOCK_M = 32, TRITON_BLOCK_N = 128, TRITON_NUM_WARPS = 2` for GEMM and `BLOCK_N = 128` for Fused MoE, wasting 31/32 DPAS rows at `M = 1` and starving `B65`'s 20 Xe2 cores of workgroups.

Switching `XPU` decode (`M <= 4` GEMM, `tokens <= 8` MoE) to **`BLOCK_M = 4, BLOCK_N = 32, num_warps = 2`** (`Q4_K`, `Q8_0`, `IQ4_XS`, etc.) and **`BLOCK_M = 4, BLOCK_N = 16, num_warps = 1`** (`Q6_K`) is **100% bit-identical (`max_abs_diff = 0.0`)** across all tested formats:

| Kernel / Real DeepSeek Layer-0 Tensor | Quant | Stock (`BM=32, BN=128`) | Xe2 Tuned (`BM=4, BN=16/32`) | Speedup | Effective BW |
|---|---|---:|---:|---:|---:|
| **MoE `gate` / `up` (3 experts)** | `Q4_K` | `0.805 ms` | **`0.232 ms`** | **`3.47x`** | `79.8 GiB/s` |
| **MoE `down` (3 experts)** | `Q6_K` | `1.066 ms` | **`0.390 ms`** | **`2.73x`** | `69.3 GiB/s` |
| **Full 1-Layer GPU MoE (`gate+up+down`)** | `Q4_K+Q6_K` | `2.670 ms` | **`0.854 ms`** | **`3.13x`** | **`29.3 tok/s` GPU ceiling** |
| **Dense `blk.0.attn_q_b.weight`** | `Q4_K` | `1.446 ms` | **`0.267 ms`** | **`5.42x`** | `82.1 GiB/s` |
| **Dense `blk.0.ffn_down_shexp.weight`** | `Q6_K` | `1.388 ms` | **`0.188 ms`** | **`7.38x`** | `47.9 GiB/s` |
| **Dense `output.weight` (`129,280` rows)** | `Q6_K` | `52.596 ms` | **`6.849 ms`** | **`7.68x`** | `73.8 GiB/s` |
| **Dense `Q8_0` (`4096 x 8192`)** | `Q8_0` | `11.096 ms` | **`0.442 ms`** | **`25.09x`** | `diff = 0.0` |
| **Dense `IQ4_XS` (`4096 x 8192`)** | `IQ4_XS` | `0.811 ms` | **`0.369 ms`** | **`2.20x`** | `diff = 0.0` |

This patch is now applied directly to the isolated `vllm_gguf_plugin` 0.0.5 installation and saved at [`patches/vllm-gguf-plugin-005-xe2-tiles.patch`](./patches/vllm-gguf-plugin-005-xe2-tiles.patch) so every GGUF model on ProArt and ROG (`Qwen 4 35B`, `Gemma 4`, `Qwen 3.8 27B`, `Granite 4.2`) gets the decode boost.

---

## 3. OS & Memory-Hierarchy Architecture Integrated in `probe/deepseek_v41`

1. **Exact GGUF Footprint & WDDM Virtual Commit Discovery**
   - Total 414.34 GiB checkpoint splits cleanly into:
     - `306.52 GiB` routed experts (`120` tensors; `6/384` active per layer = `21.88 MiB/expert` = **`5.13 GiB/token`**)
     - `103.00 GiB` Engram table (`per_layer_token_embd.weight`; tiny KB hash slices per token)
     - **`4.82 GiB` 100%-static dense backbone** (`2.70 GiB` attention/indexer, `0.80 GiB` shared experts, `0.51 GiB` `output.weight`, `0.35 GiB` `token_embd`, `0.30 GiB` norms/router/mHC, `0.17 GiB` `engram_kv`)
   - On Windows WDDM (`Dxgkrnl`), dedicated XPU VRAM charges `1:1` against process virtual commit while consuming **`0.00 GiB` of physical DDR5 RAM** (`4.4–4.9 GiB` host RSS even with `36 GiB` in VRAM).
   - [`deepseek_gguf_lean.py`](./probe/deepseek_v41/deepseek_gguf_lean.py) parses GGUF v2/v3 headers in binary while skipping unused `tokenizer.*` arrays, cutting header commit from **`1,329 MiB` to `7.29 MiB`**.

2. **Staticness-Ranked Multi-GPU Residency ([`deepseek_vram_cache.py`](./probe/deepseek_v41/deepseek_vram_cache.py))**
   - Packs Tier-0 static tensors by `hits_per_token / byte` onto `B65` (`XPU 0`) first (including pre-dequantized FP32 `mHC` matrices), then balances Tier-1 routed experts across `B65` + `B60` above `DEEPSEEK_MIN_VRAM_FREE_BYTES`.
   - Ranks routed experts zero-shot using the checkpoint's own router staticness prior `sqrt(softplus(0.5 * ||gate||_2)) + bias` (`16.38%` recall vs `8.96%` index order at `10.9%` capacity, zero prompt leakage).
   - Streams Tier-1 experts into VRAM using `FILE_FLAG_NO_BUFFERING` in ascending file-offset order (`~2.0 GiB/s`) so **Windows's DDR5 standby cache is never polluted with duplicates of GPU-resident weights** (`~36 GiB` VRAM + `~32 GiB` disjoint DDR5 cache).

3. **SQLite-Style `OVERLAPPED` Cursor Pool + Pinned Two-Bank `L -> L+1` Prefetch ([`deepseek_cursor_pool.py`](./probe/deepseek_v41/deepseek_cursor_pool.py))**
   - Persistent read-only `CreateFileW` handles stay open for the life of the worker and execute single-syscall `OVERLAPPED` positional reads (`pread_win32`, zero `SetFilePointerEx` or mutex contention).
   - Backed by a `4096`-byte aligned Level-Zero `pin_memory=True` PyTorch arena (`24.0 GiB/s` `non_blocking=True` PCIe DMA vs `15 GiB/s` unpinned bounce copies) split into two 18-slot (`even`/`odd` layer) banks: while GPUs execute Layer `L`, cursors prefetch Layer `L+1`'s top-6 predicted experts into the opposite bank and reclaim only mispredicted slots at `L+1`.

4. **Big-O Loop Hoisting Across Attention & MoE**
   - Replaced 8-way `for group in range(8)` `attn_output_a` loop with one grouped `ggml_moe_a8_triton` launch (`297.17 ms -> 31.48 ms` per 40 layers, `diff = 0.0`).
   - Precomputed GPU `_flat_positions` in `BlockWindowCache` / `BlockCompressedCache`, GPU `(cos, sin)` RoPE/YaRN tables, XPU-resident `F32` norms, cached `moe_align_block_size` index tables, and eliminated `38` per-token `selected.cpu().tolist()` GPU->CPU sync stalls.

---

## 4. How `Q12H` Plugs Into DeepSeek V4.1 Next

Measured Shannon entropies on actual Layer-0 DeepSeek weights identify three high-leverage `Q12H` targets:
1. **Lossless `Q6_K` `ffn_down_exps` Stripe Compression (`119.5 GiB` tensor):** `7.031 / 8.00` bits/byte total — `d` is `2.223` bits/byte, `int8 scales` are `4.309` bits/byte (a 4-bit `Q12H` LUT + escape cuts `scales` nearly in half), and `ql` is `5.969` bits/byte (~`12–15%` fewer cold NVMe bytes on the largest projection).
2. **Planar `uint32` Stripe Layout (`sm32`/`nib32` pattern):** Repacking stripe records into transposed `uint32` word planes eliminates strided `uint8` row gathers so GPU kernels move closer to `B65`'s `~456 GB/s` GDDR6 ceiling.
3. **BF16 Router Gates & Long-Context MLA KV Cache:** A 16-entry `w=4` exponent LUT covers **`99.987%`** of `ffn_gate_inp` weights (`0.013%` escapes, `2.67x` smaller than `F32`) and shrinks `512`-dim BF16 MLA KV cache ~`25%` losslessly.

---

## 5. Post-Compact Plan: Breaking Double Digits (`10+ tok/s`) With the 3rd Card (`ROG B60`)

Pure GPU MoE compute is now **`0.854 ms/layer` (`34.2 ms/token` = `29.3 tok/s` ceiling)**, and the direct ProArt <-> ROG link (`10.10.10.2`) measured **`0 ms` (`<1 ms`) RTT**.

### Phase 1 — Permanent 3-Way `4 KiB`-Aligned Expert Stripe (`C:` + `M:` + `ROG NVMe`)
- Keep the archival `.gguf` untouched on `F:`.
- Convert the `306.5 GiB` routed experts into three `4 KiB`-padded shard packs (`2` experts/layer expected per shard):
  - **Shard 0 (`ProArt C:` CPU-direct NVMe, `~6.3 GiB/s`):** `~115 GiB` (`C:` has `229.75 GiB` free)
  - **Shard 1 (`ProArt M:` chipset NVMe, `~3.5 GiB/s`):** `~90 GiB` (`M:` has `326.6 GiB` free, or `~500 GiB` once monolithic `.gguf` is replaced)
  - **Shard 2 (`ROG` local NVMe):** `~102 GiB` local to `10.10.10.2`

### Phase 2 — `2 + 2 + 2` 3-Card Expert Worker (`80 GB` Total VRAM: `B65 32G + B60 24G + ROG B60 24G`)
- Lightweight persistent Python/Triton expert daemon on `ROG` (`10.10.10.2`, pinned TCP `TCP_NODELAY` socket):
  - Holds **`~19 GiB` (`~950` experts)** in `ROG B60` VRAM + **`~20 GiB` (`~1,000` experts)** in `ROG`'s `32 GB` DDR + local `NO_BUFFERING` NVMe cursor pool for Shard 2.
  - Combined across all 3 machines/cards: **`~58 GiB` VRAM (`4.94 GiB` dense + `~2,600` hot experts in GDDR6) + `~55 GiB` disjoint DDR (`~2,700` warm experts) = `>35%` of the entire 306 GiB MoE cached in RAM/VRAM (`>55–65%` routed hit rate with staticness + fingerprint learning!)**.
  - Per-layer wire payload to `ROG` is tiny: `(layer, [eid_a, eid_b], [w_a, w_b], hidden_bf16[2560])` = **`5.1 KiB` out + `5.1 KiB` back** (`0.4 MiB/token` total over `<1 ms` LAN — zero weights ever cross the network!).

### Phase 3 — Intel AI Boost NPU Switchman (`L+1 .. L+3` Lookahead) + Persistent Fingerprints
- Offload the `300 MiB` static router matrices onto the ProArt's **Intel AI Boost NPU** (`0.91 ms` for 3 layers) fused with `ExpertFingerprint` (`deepseek_expert_fingerprint.py`) to send `L+1, L+2, L+3` speculative prefetch hints simultaneously to **`C:` cursors, `M:` cursors, AND the `ROG` daemon** `90+ ms` ahead of consumption.
- Combine with BF16 activation path / SYCL graph capture of the fixed-shape VRAM dense sublayers to crush Python launch overhead below `3 ms/layer` (`< 100 ms/token` -> **`10+ tok/s`**).
