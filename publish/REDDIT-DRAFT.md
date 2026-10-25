# r/LocalLLaMA draft

Carson: read this as a stranger would. Anything that sounds like a press release,
cut it. Anything you wouldn't say out loud, rewrite in your words. Numbers are all
measured on your hardware and reproducible from the repo.

---

**Title options (pick one):**

1. Lossless weight compression that runs *faster* than the original — bf16 in 12 bits/weight, bit-exact, on Arc B60 and RTX 3070
2. I got bf16 down to 12 bits/weight with zero precision loss, and decode got *faster*. Looking for holes in it.
3. Bit-exact bf16 at 75% the VRAM, 1.22-1.45x faster decode — is this already a known trick?

(My vote: #3. It leads with the number, and the question mark invites experts to
engage instead of swinging. On this sub that difference is everything.)

---

**Body:**

I run two Intel Arc Pro B60s and an RTX 3070 at home and spent the last few weeks
on a dumb question: bf16 weights waste a lot of bits in the exponent — can you get
them back without losing anything?

Turns out yes, and the compressed version is *faster* than the original, because
decode is bandwidth-bound and you're moving fewer bytes.

**What it is:** per chunk of weights, take the 16 most common bf16 exponent bytes
and put them in a lookup table. Each weight then stores a 4-bit index into that
table plus its sign and mantissa byte. Weights whose exponent isn't in the top 16
(about 0.015% of them) go in an exception list with their exact value. Nothing is
rounded, nothing is approximated — the unpacked weights are bit-identical to the
originals.

- 12.007 bits/weight (0.75x of bf16)
- Fixed width, so it's random-access: no entropy coder, no sequential decode
- The unpack is fused *inside* the matmul kernel, so the weights are never
  materialized in VRAM

**Measured** (Qwen2.5-Coder-7B, greedy output token-identical to bf16 in every run):

| | bf16 | this |
|---|---|---|
| weights in VRAM | 14.19 GiB | 11.22 GiB |
| decode, batch 1 (Arc B60, in-engine) | 30.0 tok/s | 36.5 tok/s (1.22x) |
| isolated GEMV kernel (Arc B60) | 1.00x | 1.31x |
| isolated GEMV kernel (RTX 3070) | 1.00x | 1.36x |

**Where it does NOT help, so nobody wastes their time:**

- **Already-quantized models.** Q4 has already thrown away the bits this exploits.
  Measured on an int4 27B: essentially nothing left to compress. This is a
  bf16/fp16 technique.
- **Large batches.** At batch 1 you're bandwidth-bound and the compression wins. By
  batch 3 the ALU is saturated and the extra unpack work costs you — currently
  0.80x there. Batch-1 (single-user local inference) is the sweet spot, which is
  most of what this sub actually does, but it's a real limitation.
- **Prefill.** Compute-bound, so no meaningful win.

**The honest question I'm here to ask:** is this already a known technique with a
name I should be citing? I know about ANS/entropy coding for weights (DietGPU and
friends) — the difference as I understand it is that those compress for *storage*
and have to decompress sequentially, while this is fixed-width and random-access so
it can live decompressed-on-the-fly inside the kernel. But I'd genuinely rather
find out I reinvented something than keep going in the dark. Tell me if I'm a
dumbass.

Code, kernels and the scripts that produce every number above: [repo link]

Hardware if it matters: 2x Arc Pro B60 (24GB each) + RTX 3070, Windows, Triton/XPU
for the Arc kernels and a separate CUDA path for the 3070.

---

**Comment replies to have ready** (don't post these, just have them):

- *"Isn't this just <X>?"* → See QUESTIONS.md, answer #1. Thank them, engage with
  the specific paper/project, say clearly what's the same and what's different.
  Never get defensive — someone handing you prior art is doing you a favor.
- *"Post the code"* → link directly to the kernel file, not the repo root.
- *"Does it work on <model>"* → the technique needs bf16/fp16 weights; any dense
  model qualifies. MoE works but the win is smaller per byte moved.
- *"What about accuracy"* → there is no accuracy question. It's bit-exact. The
  unpacked tensor compares equal to the original, and greedy generation is
  token-identical. That's the whole point and it's worth repeating plainly.
