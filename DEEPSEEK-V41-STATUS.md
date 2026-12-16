# DeepSeek V4.1 Flash 1214 (414 GiB Q4_K_M; 552B Backbone + 196B Engram) on vLLM + 3-Card Intel Arc Cluster (2026-12-16)

Every number below is measured end-to-end through vLLM across the 3-card Intel Arc Battlemage cluster:
- **`ProArt` (`Windows 11`, Z890-CREATOR WIFI):** `Intel Arc Pro B65 32 GB` (`26.10 GB/s` Gen5 H2D, `766.6 GB/s` GDDR6) + `Intel Arc Pro B60 24 GB` (`27.57 GB/s` Gen5 H2D, `830.7 GB/s` GDDR6) + `64 GB DDR5` + `C:` (CPU-direct Predator GM7 NVMe) + `M:` (chipset Predator GM7 NVMe).
- **`ROG` (`Ubuntu 24.04`, `10.10.10.2` over direct `10 GbE` at `65.7 us` min / `113.7 us` median RTT):** `Intel Arc Pro B60 24 GB` (`13.52 GB/s` Gen4 H2D, `745.3 GB/s` GDDR6, pinned `2400 MHz`) + `32 GB DDR` + `Samsung 990 1 TB` NVMe (`3.36 GB/s` `O_DIRECT`), running seamlessly alongside `hermes-vm` (`10+ GiB` host RAM free).
- Enforced under strict Windows Job Object memory floors (`>= 14 GiB` system commit floor, `>= 16 GiB` physical DDR5 floor, `>= 3 GiB` per-GPU VRAM floor).

---

## 1. End-to-End vLLM Scoreboard (`Hi`, 5 prompt + 12 generated tokens, greedy `T=0`)

| Milestone | Wall Time | TTFT | Decode `tok/s` | Key Architecture Change |
|---|---:|---:|---:|---|
| **Baseline (single-lock buffered `M:`)** | `68.68 s` | `26.17 s` | **`0.259`** | Shared mutex `seek+readinto`, 0 GiB VRAM residency, stock `BM=32, BN=128` tiles |
| **Cold Dual-NVMe Cursor Pool** | `55.89 s` | `21.09 s` | **`0.316`** | 2 `C:` + 1 `M:` persistent `OVERLAPPED` `NO_BUFFERING` cursors |
| **+ Full `4.82 GiB` Static Dense in `B65`** | `30.23 s` | `11.37 s` | **`0.583`** | 100% of dense/attn/shexp/mHC/norms/output on `B65` + `LeanGGUFReader` (`7.3 MiB`) |
| **+ 2-Card `24 GiB` `B65+B60` + 3 Bolts** | `21.86 s` | `8.19 s` | **`0.805`** | Xe2 `BM=4` tiles + `pin_memory` DMA + 2-bank `L->L+1` prefetch (`1,026` experts) |
| **+ 3-Card Shards + `ROG` RPC (`FP32`)** | `8.36 s` | `3.04 s` | **`2.070`** | Permanent 3-way `4 KiB`-aligned shards (`C:`, `M:`, `ROG`), `-95 ms/tok` WDDM query bypass |
| **+ Native `BF16` + Fused `mHC` Sinkhorn** | `5.56 s` | `2.22 s` | **`3.290`** | Fused Triton `fast_mhc_pre_delayed` (`125.2 -> 4.4 ms/tok`, `28.5x` faster) |
| **+ Adaptive Lookahead Gate + 1-Thread SYCL** | `3.64 s` | `1.38 s` | **`4.857`** | Disables `L+1` disk speculation at `>= 75%` hit rate; single-thread multi-XPU launch |
| **+ Fused `shexp` + Concatenated QKV + RoPE** | `2.67 s` | `0.997 s` | **`6.579`** | `_fused_q_a_kv.weight` + Triton `RMSNorm` + fused `RoPE` (sub-1s TTFT!) |
| **+ Zero-Copy Slabs (`tl.int64`) + TinyLFU 2Q** | `2.09 s` | `0.773 s` | **`8.378`** | In-place `(gu_q4, dn_q4)` / `(gu_q6, dn_q6)` slabs across all 3 GPUs (`0` hit copies) |
| **+ Shape-Aware `BN=16` + Fused `mHC+Norm` + `oneDNN` Router + Dual-Balanced `shexp`** | **`1.750 s`** | **`0.628 s`** | **`10.055`** | **`39.2x` wall speedup (`38.8x` decode)**; `13.49 s` startup; `3,222` cached experts (`~81 GiB` pooled) |

All milestones produced bit-identical greedy output token IDs (`[19923, 3, 1730, 588, 201, 588, 342, 1694, 440, 4316, 33, 1]`). On the 32-token Python coding benchmark (`Write a concise Python function fib(n)...`), the 3-card engine generates clean `def fib(n):` code in **`20.42 s` wall (`2.345 tok/s` decode)** with a **`98.5%` memory hit rate on `ROG`** (`3,429` VRAM hits + `592` DDR hits vs only `57` cold NVMe reads).

---

## 2. Fleet-Wide Xe2 Triton Kernel & 64-Bit Slab Patch (`patches/vllm-gguf-plugin-005-xe2-tiles.patch`)

1. **Critical 64-Bit Pointer Fix (`tl.int64`) for Multi-GiB Expert Slabs:**
   - Stock `q4_k_moe_kernel` and `q6_k_moe_kernel` compute `w_u8_ptr + expert * stride_we` using `int32` `expert`. At `stride_we = 9.68–13.27 MB`, `expert * stride_we` overflows `INT32_MAX` (`2.14 GiB`) at `slot >= 162–222`. Casting `expert = tl.load(...).to(tl.int64)` fixes zero-copy in-place slabs of arbitrary VRAM size on both Windows and Linux.
2. **Shape-Aware Xe2 `BLOCK_M = 4, BLOCK_N = 16, num_warps = 1 / 2` Selector (`diff = 0.0`):**
   - Moderate-row wide-`K` `Q4_K`/`Q6_K` projections (`_fused_q_a_kv` `1792x5120`, `attn_out_b` `5120x8192`, `Q6_K` `down` MoE) run at **`BLOCK_N = 16, num_warps = 2`** (`7.22 -> 4.33 ms`, `12.61 -> 9.27 ms`, `13.40 -> 10.02 ms` per 40 layers).
   - Large-row projections (`attn_q_b` `32,768` rows, `output.weight` `129,280` rows, `Q4_K` `gate_up` MoE) saturate Xe2 cores with `2,048–8,080` workgroups and run fastest at **`BLOCK_N = 16, num_warps = 1`** (`52.60 -> 6.16 ms` = **`8.54x` faster** on `output.weight`!).

---

## 3. 3-Card Hybrid Architecture (`probe/deepseek_v41`)

1. **3-Way `4 KiB`-Aligned Contiguous Expert Shards (`120/120` CRC32 Spot Checks Verified)**
   - `Shard 0` (`eid % 3 == 0`, `102.18 GiB`): `C:\models-stripe\deepseek-v41\shard0.bin` -> `ProArt B65` (`780` zero-copy VRAM slots + `40` `shexp`).
   - `Shard 1` (`eid % 3 == 1`, `102.18 GiB`): `M:\models-b60\DeepSeek-V4.1-Flash-1214-Q4_K_M\shard1.bin` -> `ProArt B60` (`674` zero-copy VRAM slots + `40` `shexp`), plus `374` (`8.0 GiB`) disjoint `VirtualAlloc` DDR5 slots on `ProArt`.
   - `Shard 2` (`eid % 3 == 2`, `102.18 GiB`): `roglinux:/home/wcarsond/deepseek-rog/shard/shard2.bin` -> `ROG B60` (`1,020` zero-copy VRAM slots + `374` `mmap` DDR slots = `1,394` Shard-2 experts = `28.25 GiB` resident!).
   - Grouping zero-copy slabs by `(shard, down_qtype)` (`20` `Q4_K` layers at `19.88 MiB/expert` vs `20` `Q6_K` layers at `21.88 MiB/expert`) keeps stacked `[gate; up]` and `down` 100% contiguous with zero runtime weight copies on VRAM hits, guarded by TinyLFU-admitted 2Q (`_SegmentedLRU`) so cyclic loops never evict hot experts.

2. **Activation-Only Mutual-HMAC `RGATE1` MoE RPC (`rog_moe_daemon.py` & `deepseek_rog_client.py`)**
   - Authenticates once per TCP connection with 32-byte mutual HMAC-SHA256 (`RGATE1`), then streams **`10.3 KiB` `BF16` activations + expert IDs out / `10.0 KiB` `BF16` partial sum back** (`6.72 ms / 40 layers` wire RTT over `10 GbE`, `26.66 ms / 40 layers` `ROG` Xe2 GPU compute).
   - Zero-thread `send_async` / `recv_into_mv` overlaps `ROG` execution with `ProArt B60` (`Event`-synchronized `10 KiB` `BF16` D2H) and `ProArt B65`, dynamically placing each layer's `shexp` shared expert on whichever local GPU has fewer routed experts (`fast_reduce_3card_moe` fuses the final 3-way FP32-accumulated sum in 1 launch).
   - Uses `mmap.mmap(-1, ...)` (`4 KiB` struct-page memory) for Linux `O_DIRECT` `preadv` on `ROG` (avoiding Level-Zero `zeMemAllocHost` `VM_PFNMAP` `EFAULT`).

3. **Fused Xe2 Triton Dense, MLA, Indexer, Router & Engram Pipeline**
   - **Attention (`MLA` CSA2 + SWA):** `100%` local on `ProArt` (zero KV traffic over Ethernet). Concatenated `_fused_q_a_kv.weight`, 1-launch `fast_split_qkv_rmsnorm`, zero-slice 2D table `fast_apply_rotary_qkv` (`HAS_KV`), `640`-stride-aware `fast_gather_mla_history` (`matching CombineTopkSwaIndicesKernel`), and 1-launch `fast_indexer_scores` (with register `candidate_blocks` masking).
   - **Context Length Scaling:** DeepSeek V4.1 caches compressed KV at only 4 `kv_source_layer_ids = [2, 8, 14, 20]` (`3.125 KiB/token` BF16 + constant `5 MiB` SWA = **`405 MiB` at `128K` context** and **`3.13 GiB` at `1M` context**).
   - **Delayed `mHC` + `RMSNorm` + Router:** 2-launch `fast_mhc_pre_delayed` with fused `RMSNorm` (`125.2 -> 3.84 ms/tok`), 1-launch `fast_mhc_output_norm`, and `oneDNN` `torch.mm` + 1-launch `_deepseek_router_logits_top6_kernel` (`1.3 ms/tok` with piggybacked `x` D2H).
   - **Engram (`196B`, `103 GiB` table on Layers 1 & 14):** `t=0` parallel cursor prefetching + `16,384`-row LRU cache (`1.37 ms/tok`, `0` disk reads after warm-up).

---

## 4. `256K` (`262,144`-Token) Long-Context Serving & Live Hermes Integration (`:8041`)

1. **`RingWindowCache` + 4-Layer Compressed MLA (`1.41 GiB` KV Cache for `262,144` Tokens):**
   - Replaced per-token physical block allocation on all 40 `128`-token sliding-window layers with `RingWindowCache` (`256`-slot ring buffer = `10 MiB` total, `O(1)` in sequence length) while keeping vLLM's paged allocator exclusively on the 4 compressed MLA source layers (`[2, 8, 14, 20]`), yielding **`294,912` physical KV tokens (`262,144` `max_model_len`) in `1.41 GiB` VRAM**.
2. **Non-Evicting 3-Card `BM=32` Wave Prefill (`M <= 8,192`) + Dual I/O Handles:**
   - Prefill chunks (`M <= 8,192`) stream missed experts in sorted `16`-expert double-buffered waves simultaneously across `Shard 0` (`C:` + `B65`), `Shard 1` (`M:` + `B60`), and `Shard 2` (`ROG` NVMe + `ROG B60`) into `16` dedicated tail scratch slots per `(shard, down_qtype)` (`zero` eviction of hot decode VRAM experts).
   - Dual file handles keep wave prefill on `FILE_FLAG_NO_BUFFERING` / `O_DIRECT` (`avoiding OS Standby/page-cache thrash`) while `M=1` `TG` decode reads through OS-buffered handles (`caching cold expert reads in 38+ GiB free DDR5 + 17 GiB Linux RAM`) with `--speculative none` (`pure M=1 + L+1 lookahead`).
   - Numerically exact float32 `softplus` (`u * (1 - 0.5 * u)` for `lg < -10.0`) in all Triton router kernels prevents catastrophic `1.0f + exp(lg) == 1.0f` underflow (`NaN` weights / out-of-range expert IDs) on long multi-tool prompts.
3. **Measured Whole-Model `PP` & `TG` Across Prompt Lengths (`serve_deepseek_v41.py` on `:8041`, 3 GPUs):**

| Workload (End-to-End `/v1/chat/completions` on `:8041`) | Uncached Prompt Tokens | Output Tokens | Whole-Model `PP` (`tok/s`) | TTFT | Whole-Model `TG` (`tok/s`) | Notes |
|---|---:|---:|---:|---:|---:|---|
| Short Chat / OpenAI `read_file` Tool Call | `5–64` | `12–48` | — | `0.63–2.4 s` | **`3.5 – 4.9`** (`up to 10.1 warm Hi`) | Hot experts stay in 3-card VRAM/RAM |
| Medium Cold Document | `1,827` | `48` | **`30.89`** | `59.14 s` | **`1.2+`** | 1 partial `8K` wave sweep |
| Half-Chunk Cold Document | `3,741` | `48` | **`56.79`** | `65.88 s` | **`1.2+`** | 1 half-full `8K` wave sweep |
| Full-Wave Cold Coding Prompt (`parse_latency`) | `7,474` | `48` | **`75.44`** (`72.08–75.44`) | `99.07 s` | **`1.16` -> `1.34`** (Turn 2) | `38.6 GiB` physical DDR5 free; Turn-2 KV-cached prefix skips in `6.96 s` |
| **Live Hermes Singleton Turn 1 (`16` tools + `44` skills)** | **`15,015`** | **`195`** | **`66.68`** | `225.19 s` | **`1.23` avg** (`1.59` tail) | Includes one-time boot `xgrammar` FSM compile; `383.70 s` total e2e |

---

## 5. Next Frontier

1. **Local `TP=2` Attention (`ProArt B65 + ProArt B60`) + 3-Card `ROG` MoE:**
   - Splitting `attn_output_a` and `attn_output_b` across `B65 + B60` while `B60` is otherwise idle during dense attention.
2. **Gen4 M.2 Slot Relocation on `ROG` (`PCIe 3.0 x4 -> PCIe 4.0 x4`):**
   - `ROG`'s Samsung 990 SSD currently sits in a `PCIe 3.0 x4` M.2 slot (`3.0 GB/s` sequential ceiling vs `5.6–6.1 GB/s` per Gen4 NVMe on `ProArt`), setting the single-sweep `8K` cold `PP` ceiling around `72–85 tok/s`.
3. **`Q12H` Lossless `Q6_K` / Router Gate Compression:**
   - Shrinking `ffn_down_exps` (`7.031 bits/byte`) and `F32` router gates to pack `+15%` more experts into the `80 GB` total GDDR6 pool and reduce cold `TG` misses.
