# Answers to have ready

Carson: you don't need to know the code to field these. Every answer below is a
real answer to a real question, in plain language, with the number that backs it.
If something gets asked that isn't here, say "good question, let me check" and ask
me — that is a completely normal thing to say and costs you nothing.

Golden rule: if someone hands you prior art, **thank them and engage with it**.
That is the single best outcome of posting. Getting told "this exists, it's called
X" saves months. Defensiveness is the only way to actually lose here.

---

### 1. "Isn't this just ANS / entropy coding / DietGPU?"

Related, different goal. Entropy coders (ANS, Huffman, DietGPU) get closer to the
theoretical floor — around 10.6 bits/weight for these tensors versus our 12.0 — but
the output is a **variable-length bitstream**. You have to decode it start to
finish, in order. That's fine for shrinking a file on disk, and it's useless for a
matmul, where the kernel needs to jump straight to whatever weight it wants.

Ours is fixed-width, so weight number N is always at byte offset N × constant. That
means the kernel can read it in place, which is the entire point. We deliberately
left ~1.4 bits/weight on the table to buy random access.

So: if the comparison is compression ratio, they win. If the comparison is "can the
GPU read this during a matmul without unpacking it first," we're not in the same
category.

### 2. "Isn't this block floating point / shared exponents?"

Shared-exponent formats pick **one** exponent per block and force every weight into
it, which rounds the small ones away — that's lossy, and it's what formats like
MXFP4 do on purpose. We keep the **16 most common** exponents per chunk and give
each weight a 4-bit index to its own, plus an exception list for the rare weights
whose exponent didn't make the top 16. Nothing gets forced into the wrong exponent,
so nothing is lost.

### 3. "Why is compressed *faster*? Decompression costs cycles."

Because single-stream decode is bandwidth-bound, not compute-bound. The GPU spends
its time waiting on memory while the ALUs idle, so unpacking costs nothing you were
using anyway.

The numbers line up with that story exactly: bf16 7B is 14.19 GiB of weights and
runs 30.0 tok/s; ours is 11.22 GiB and runs 36.5. The ratio of the speeds (1.22x)
is the ratio of the bytes. That's what you'd predict if the unpack were free and
memory were the only wall — which is the hypothesis, and it held.

### 4. "How is this different from Q8_0 or the other GGUF quants?"

Those are lossy. They produce different numbers than the original model, and the
whole conversation about them is how much quality you lose. We produce **the same
numbers** — bit-for-bit identical weights, token-identical greedy output. There's
no quality axis to argue about. The only axis is size and speed.

Direct consequence: we're bigger than Q4 (12 bits vs 4) and always will be. We're
not competing with Q4. We're competing with running the model unquantized.

### 5. "What about the exception list — doesn't it blow up on some tensors?"

Good instinct, and it bit us. The exceptions **cluster** — they're not spread
evenly. One real down_proj row had more than 64 of them while most rows had zero.
Our first kernel assumed a cap per row and that assumption died on real data; the
fix was a loop that handles any count, with zero-exception rows skipping free.

Overall rate across all 7.62 billion weights of the 7B: 0.015% land in exceptions,
worst single tensor 0.076%.

### 6. "Did you benchmark against a real bf16 baseline or a strawman?"

Same engine, same model, same machine, same harness — only the weight format
differs, and the generated tokens are identical, which is itself proof the
comparison is apples to apples. We also got burned early by a mislabeled number
(a figure we'd recorded as the compressed path turned out to be the bf16 baseline)
and corrected it in the record. Every number in the post comes from a script in the
repo that you can run.

### 7. "What's the catch?"

Three, stated in the post: it does nothing for already-quantized models (Q4 has
already discarded these bits), it loses at larger batch sizes (0.80x at batch 3,
where the ALU is saturated and the unpack stops being free), and it does nothing
much for prefill. It's a single-user, bandwidth-bound, full-precision-model
technique. That happens to be a very common case for local inference, but it's not
a universal win and I'm not going to pretend it is.

### 8. "Can I use this today?"

Honestly, not easily — it's a research fork, not a package. The vLLM side is a
registered quantization method you can select; the llama.cpp side is a work in
progress. If there's interest I'll clean it up, and if somebody who knows these
codebases wants to help land it properly, that'd be welcome.

### 9. "Why Intel Arc / why Windows?"

Because that's what's in the box. Two Arc Pro B60s and an RTX 3070, on Windows.
The format is not vendor-specific — it's measured on both Intel and NVIDIA (1.31x
and 1.36x on the isolated kernel respectively), which is part of why I believe the
result is about memory bandwidth and not about one driver.

### 10. "Numbers for a model that doesn't fit the card?"

That's the other half of the value and it's simple arithmetic: at 0.75x you fit
models you otherwise can't. A 14B in bf16 is 28.0 GB and doesn't fit a 24 GB card;
compressed it's 22.8 GB and does, with the output bit-identical to the bf16 model.
Fitting is worth more than speed when fitting is the problem.

### 11. If anyone asks about the multi-GPU work

Separate project, same homelab: llama.cpp's Vulkan backend has no implementation of
upstream's multi-device all-reduce interface (CUDA, SYCL and Hexagon do). I wrote
one — two GPUs exchange partial results through a block of host memory that both
map directly, instead of routing every exchange through the CPU. Measured against
upstream's generic fallback on the same build: +39% decode, +43% prefill on a 7B
across two B60s. That's headed upstream as a PR separately.
