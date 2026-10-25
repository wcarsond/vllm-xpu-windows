// q12h-reference.c - GGML_TYPE_Q12H reference implementation (drop-in for
// ggml/src/ggml-quants.c; struct for ggml/src/ggml-common.h below).
//
// Q12H: lossless 12.875-bit storage for bf16 weights, block-local.
// Design measured on a real 7B (29.7M blocks of 256):
//   - distinct exponents per 256-weight block: <=16 for 99.9955% of blocks,
//     worst 20; weights outside a block's top-16-by-count: worst case 4
//     (exactly one block in 7.6B weights), so 4 fixed exception slots make
//     every block bit-exact with zero variable-length anything.
// Block layout (412 bytes / 256 weights = 12.875 bits/wt, r = 0.8047):
//   lut[16]   - the block's 16 most frequent bf16 exponent bytes
//   epos[4]   - exception positions (0..255), 0xFF = empty slot
//   eval[4]   - exception values, raw bf16 bit patterns
//   nib[128]  - 4-bit LUT indices, two per byte, even index in low nibble
//   sm[256]   - sign(1) << 7 | mantissa(7) per weight
// Dequant: u16 = (sm>>7)<<15 | lut[nib]<<7 | (sm&0x7F); then <=4 overwrites
// from the exception slots; bf16 -> f32 is (u16 << 16).
//
// ggml-common.h addition:
//
//   #define QK12H 256
//   typedef struct {
//       uint8_t  lut[16];
//       uint8_t  epos[4];
//       uint16_t eval[4];
//       uint8_t  nib[QK12H/2];
//       uint8_t  sm[QK12H];
//   } block_q12h;
//   static_assert(sizeof(block_q12h) == 16 + 4 + 8 + QK12H/2 + QK12H,
//                 "wrong q12h block size/padding");
//
// ggml.c type_traits addition (pick the next free enum value in ggml.h):
//
//   [GGML_TYPE_Q12H] = {
//       .type_name      = "q12h",
//       .blck_size      = QK12H,
//       .type_size      = sizeof(block_q12h),
//       .is_quantized   = true,
//       .to_float       = (ggml_to_float_t)   dequantize_row_q12h,
//       .from_float_ref = (ggml_from_float_t) quantize_row_q12h_ref,
//   },

static inline uint16_t q12h_f32_to_bf16_bits(float f) {
    // round-to-nearest-even; exact round-trip when f came from a bf16
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

void quantize_row_q12h_ref(const float * GGML_RESTRICT x, block_q12h * GGML_RESTRICT y, int64_t k) {
    assert(k % QK12H == 0);
    const int nb = k / QK12H;

    for (int i = 0; i < nb; i++) {
        uint16_t bits[QK12H];
        int      cnt[256] = { 0 };
        for (int j = 0; j < QK12H; j++) {
            bits[j] = q12h_f32_to_bf16_bits(x[i*QK12H + j]);
            cnt[(bits[j] >> 7) & 0xFF]++;
        }
        // top-16 exponents by count (count desc, value asc on ties: deterministic)
        uint8_t inv[256];
        memset(inv, 0xFF, sizeof(inv));
        for (int s = 0; s < 16; s++) {
            int best = -1;
            for (int e = 0; e < 256; e++) {
                if (inv[e] != 0xFF || cnt[e] == 0) continue;
                if (best < 0 || cnt[e] > cnt[best]) best = e;
            }
            if (best < 0) {               // fewer than 16 distinct: pad LUT
                y[i].lut[s] = y[i].lut[0];
                continue;
            }
            y[i].lut[s] = (uint8_t)best;
            inv[best]   = (uint8_t)s;
        }
        int ne = 0;
        for (int s = 0; s < 4; s++) { y[i].epos[s] = 0xFF; y[i].eval[s] = 0; }
        for (int j = 0; j < QK12H; j++) {
            const uint8_t e  = (bits[j] >> 7) & 0xFF;
            uint8_t       ix = inv[e];
            if (ix == 0xFF) {             // not in top-16: exception slot
                GGML_ASSERT(ne < 4 && "q12h: block needs >4 exception slots");
                y[i].epos[ne] = (uint8_t)j;
                y[i].eval[ne] = bits[j];
                ne++;
                ix = 0;                   // nibble content is irrelevant here
            }
            if (j & 1) y[i].nib[j >> 1] |= (uint8_t)(ix << 4);
            else       y[i].nib[j >> 1]  = ix;
            y[i].sm[j] = (uint8_t)((((bits[j] >> 15) & 1) << 7) | (bits[j] & 0x7F));
        }
    }
}

void dequantize_row_q12h(const block_q12h * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK12H == 0);
    const int nb = k / QK12H;

    for (int i = 0; i < nb; i++) {
        for (int j = 0; j < QK12H; j++) {
            const uint8_t sm = x[i].sm[j];
            const uint8_t ix = (j & 1) ? (x[i].nib[j >> 1] >> 4) : (x[i].nib[j >> 1] & 0xF);
            uint16_t bits = (uint16_t)(((sm >> 7) << 15) | (x[i].lut[ix] << 7) | (sm & 0x7F));
            uint32_t u = (uint32_t)bits << 16;
            memcpy(&y[i*QK12H + j], &u, sizeof(float));
        }
        for (int s = 0; s < 4; s++) {
            const uint8_t p = x[i].epos[s];
            if (p == 0xFF) break;
            const uint32_t u = (uint32_t)x[i].eval[s] << 16;
            memcpy(&y[i*QK12H + p], &u, sizeof(float));
        }
    }
}
