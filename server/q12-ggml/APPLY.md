# Q12H into llama.cpp - apply plan

Reference implementation: `q12h-reference.c` (block struct + traits entry in
its header comment). Design data: `../q12-blockband*.input.py` outputs -
29.7M real blocks, worst case 4 exceptions in one block model-wide.

Touch-points, in order (Carson's tree, `vk-allreduce-fa/llama.cpp`):

1. `ggml/include/ggml.h` - add `GGML_TYPE_Q12H` before `GGML_TYPE_COUNT`
   (take COUNT's current value, bump COUNT). Also `GGML_FTYPE_MOSTLY_Q12H`.
2. `ggml/src/ggml-common.h` - `QK12H` + `block_q12h` + static_assert
   (from the reference file's header comment).
3. `ggml/src/ggml-quants.c` / `.h` - paste both functions, declare in the
   header alongside the q8_0 pair.
4. `ggml/src/ggml.c` - the `type_traits[GGML_TYPE_Q12H]` entry; add the
   FTYPE<->TYPE mapping in `ggml_ftype_to_ggml_type`.
5. `src/llama-quant.cpp` (and `include/llama.h` LLAMA_FTYPE enum) - add
   `LLAMA_FTYPE_MOSTLY_Q12H`, map it so `llama-quantize <in> <out> Q12H`
   converts every 2D weight; leave token_embd/output in bf16 first pass
   (match how Q8_0 handles them) or quantize all - both are lossless here.
6. Backends, in value order:
   a. CPU works immediately via to_float (mat-vec goes through dequant;
      slow but correct - the round-trip gate).
   b. CUDA: `ggml/src/ggml-cuda/convert.cu` - dequant kernel following the
      `dequantize_block_q8_0` pattern (reconstruct u16, <<16, write half/
      float; apply the 4 exceptions from thread 0 or branchless per-thread
      compare). Gets GPU inference via dequant+cuBLAS on the 3070.
   c. Vulkan: `ggml/src/ggml-vulkan/vulkan-shaders/dequant_funcs.glsl` +
      shader registration - same reconstruction for the B60s.
   d. Later: dedicated mmvq/mat-vec kernels per backend (the 1.2-1.4x
      class wins our Triton kernels showed; dequant-path first).

Validation gates (house rules - measure before claiming):
- Round-trip: quantize_row_q12h_ref -> dequantize_row_q12h == input f32
  bitwise, on every tensor of the 7B (script it against the GGUF).
- Worst-block guard: the GGML_ASSERT on slot overflow must never fire on
  the 7B (measured: exactly one block uses all 4 slots). If a future model
  trips it, the fallback is that tensor at Q13-flat (add later, not now).
- End-to-end: llama-quantize the bf16 7B GGUF -> greedy tokens identical
  to the bf16 GGUF on the standard prompts, CPU first, then CUDA/Vulkan.
- Size check: file ~= 0.805 of bf16 GGUF.
- Perf: llama-bench tg128/pp512 vs bf16 GGUF on 3070 and B60; expectation
  at dequant-path stage is parity-ish decode (bandwidth saving offsets
  dequant cost); dedicated kernels later claim the 1.2x+.

Conventions: commits in Carson's tree are his (no AI trailer; he writes
messages and pushes). This folder is the staging area; nothing in his tree
is touched until he applies or green-lights the apply.
