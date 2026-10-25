# Lossless weight compression for bf16 models

Store bf16 weights in **12 bits each, bit-exact**, and decode *faster* than
uncompressed — because single-stream inference is bandwidth-bound, so moving fewer
bytes is worth more than the cycles spent unpacking them.

Not a quantization scheme. The unpacked weights compare **equal** to the originals,
and greedy generation is token-identical. There is no quality tradeoff to discuss,
which is the point.

Measured on Qwen2.5-Coder-7B, Intel Arc Pro B60, inside vLLM:

| | bf16 | q12 |
|---|---|---|
| bits per weight | 16 | 12.007 |
| weights resident | 14.19 GiB | 11.22 GiB |
| decode, batch 1 | 30.0 tok/s | **36.5 tok/s** (1.22x) |
| isolated GEMV kernel, Arc B60 | 1.00x | **1.31x** |
| isolated GEMV kernel, RTX 3070 | 1.00x | **1.36x** |
| output tokens | — | identical |

---

## How it works

A bf16 value is 1 sign bit, 8 exponent bits, 7 mantissa bits. In a trained model
the mantissas are close to random — there's nothing to exploit there — but the
**exponents are extremely skewed**: weights in a tensor cluster tightly in
magnitude, so a handful of exponent values cover nearly everything.

Measured across all 7.62B weights of the 7B: the **16 most frequent exponent bytes
cover 99.985%** of them.

So, per chunk of 1M weights:

```
lut[16]          the 16 most frequent exponent bytes, by count
per weight:
  nibble (4b)    index into lut
  sign+mant (8b) the sign bit and the 7 mantissa bits, verbatim
exceptions       (weight index, exact bf16 value) for the ~0.015% whose
                 exponent isn't in the top 16
```

12 bits per weight in the main planes, plus the exception list, works out to
**12.007 bits/weight measured on a real model** — a ratio of 0.7504 against bf16.

Reconstruction is three shifts and an OR:

```
bf16_bits = sign << 15 | lut[nibble] << 7 | mantissa
```

Two properties matter more than the ratio:

**Fixed width.** Weight N lives at a computed offset. No entropy coder, no
sequential dependency, so the kernel reads exactly the weights it wants. This is
what entropy coders (ANS, Huffman, DietGPU) give up — they beat us on ratio
(~10.6 bits/weight at the entropy floor) and cannot be read out of order, which
makes them storage formats rather than resident formats.

**Fused.** The unpack happens inside the matmul kernel, register-side. The weights
are never materialized in VRAM in bf16 form, so the saving is real at runtime and
not just on disk.

### Exceptions cluster

Exceptions are not evenly distributed — they concentrate in particular rows. One
real `down_proj` row carried more than 64 while most rows carried none. An early
kernel assumed a fixed cap per row and produced wrong results on real weights; the
working version loops over whatever count is actually there, and rows with no
exceptions skip the path entirely.

### Variants

| | bits/wt | ratio | note |
|---|---|---|---|
| q13 | 13.0 | 0.8125 | 5-bit exponent index, no exception list |
| **q12** | **12.007** | **0.7504** | 4-bit index + exceptions (this README) |
| q12h | 12.875 | 0.8047 | self-contained 256-weight blocks, for GGUF-style formats |

`q12h` trades ratio for a fixed-stride block that carries its own LUT and up to 4
exception slots, which is what a format like GGUF requires. Measured on the 7B:
99.9955% of 256-weight blocks need ≤16 distinct exponents, and the worst block in
the entire model needs exactly 4 exception slots.

---

## Where it does not help

- **Already-quantized models.** Q4 has already discarded the bits this exploits.
  Measured on an int4 27B: essentially nothing left. This is a bf16/fp16 technique.
- **Larger batches.** At batch 1 the GPU waits on memory and the compression wins.
  By batch 3 the ALUs are saturated, the unpack stops being free, and it currently
  runs at 0.80x. Work in progress.
- **Prefill.** Compute-bound; no meaningful change.

---

## Reproducing the numbers

Each script writes its output beside itself, so every number in this README has a
file behind it.

```
q12-unit.input.py        round-trip exactness on real weights, including
                         exception-heavy synthetic cases
q13-top16.input.py       the exponent coverage scan across the whole 7B
q13-fused-lap.input.py   in-engine decode: bf16 vs q13 vs q12, token comparison
q12-packspeed.input.py   pack cost
q12-blockband.input.py   the per-block exponent-band scan behind q12h
```

Kernels (Triton, Intel XPU) and the vLLM integration live in the fork:
`<vllm fork link>` — `vllm/model_executor/layers/quantization/q13.py`, registered
as quantization methods `q13` and `q12`.

---

## Status

Research code from a home setup (2x Arc Pro B60, RTX 3070, Windows). It works and
the numbers are real; it is not a package you can pip install. If people find it
useful, cleaning it up and getting it into a shape that could land upstream is the
obvious next step — help from anyone who knows these codebases is welcome.

If this duplicates existing work, please say so. Knowing beats not knowing.
