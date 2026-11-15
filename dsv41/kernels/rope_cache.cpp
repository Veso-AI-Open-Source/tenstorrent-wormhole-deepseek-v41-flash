// SPDX-License-Identifier: Apache-2.0
// Fast s=1 decode kernels for DeepSeek-V4.1-Flash on Wormhole B0:
//   1. MODE_ROPE (default): In-place RoPE rotation of the last 64 dims (last 2 tiles per head) of x [1, H, 1, D].
//   2. MODE_ROPE_COPY: Fused 64-worker (32 cores x 2 RISCs) reshape ([1,1,1,4096] <-> [1,8,1,512]) + RoPE / inv-RoPE.
//   3. MODE_CACHE_WRITE: In-place single-row update cache[0, 0, j, :] = row[0, 0, 0, :] across Wt cores, with optional
//      fused in-L1 RoPE on the last 2 tiles (cid >= wt - 2).
//   4. MODE_ATTN_SOFTMAX: Fused s=1 scale (512^-0.5) + causal/reach mask + sink logit + softmax in-place on [1, 8, 1, k]
//      across 8 cores (1 core/head) x 2 RISCs (RISCV_0 computes active tiles in Q20; RISCV_1 zeroes inactive tiles).
//   5. MODE_TILIZE_ROW0: 64-worker device tilizer from 1-page ROW_MAJOR [1,1,1,D] into TILE [1,HC,1,D] (+ optional pre0).
//   6. MODE_UNTILIZE_ROW0: 64-worker device untilizer of row 0 from TILE [1,1,1,D] into 1-page ROW_MAJOR [1,1,1,D].
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v = { ((uint32_t)b) << 16 };
    return v.f;
}

static inline uint16_t f32_bits_to_bf16(uint32_t u) {
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline uint16_t f32_to_bf16(float f) {
    union { float f; uint32_t u; } v = { f };
    return f32_bits_to_bf16(v.u);
}

static inline uint32_t read_pos24(volatile tt_l1_ptr uint16_t* pos16, uint32_t slot) {
    return ((uint32_t)(pos16[slot] & 0xFFFu)) | (((uint32_t)(pos16[slot + 8u] & 0xFFFu)) << 12);
}

static inline void rotate_tile_rows(
    volatile tt_l1_ptr uint16_t* xp,
    volatile tt_l1_ptr uint16_t* cp,
    volatile tt_l1_ptr uint16_t* sp,
    float sign,
    uint32_t s_rows
) {
    for (uint32_t r = 0; r < s_rows; ++r) {
        const uint32_t r_off = (r < 16u) ? (r * 16u) : (512u + (r - 16u) * 16u);
        for (uint32_t face = 0; face < 2u; ++face) {
            const uint32_t base = r_off + face * 256u;
            for (uint32_t i = 0; i < 16u; i += 2u) {
                const uint32_t idx = base + i;
                const float x0 = bf16_to_f32(xp[idx]);
                const float x1 = bf16_to_f32(xp[idx + 1u]);
                const float c0 = bf16_to_f32(cp[idx]);
                const float c1 = bf16_to_f32(cp[idx + 1u]);
                const float s0 = bf16_to_f32(sp[idx]) * sign;
                const float s1 = bf16_to_f32(sp[idx + 1u]) * sign;
                xp[idx]      = f32_to_bf16(x0 * c0 - x1 * s0);
                xp[idx + 1u] = f32_to_bf16(x1 * c1 + x0 * s1);
            }
        }
    }
}

static inline uint32_t rc_clz32(uint32_t x) {
    uint32_t n = 0;
    if (!(x & 0xFFFF0000u)) { n += 16u; x <<= 16; }
    if (!(x & 0xFF000000u)) { n += 8u;  x <<= 8; }
    if (!(x & 0xF0000000u)) { n += 4u;  x <<= 4; }
    if (!(x & 0xC0000000u)) { n += 2u;  x <<= 2; }
    if (!(x & 0x80000000u)) { n += 1u; }
    return n;
}

static inline uint64_t rc_recip40(uint32_t d) {
    if (__builtin_expect(d <= 1u, 0)) {
        return 1ULL << 40;
    }
    if (__builtin_expect(d > (1u << 24), 0)) {
        return (1ULL << 40) / d;
    }
    uint32_t q_hi = 0xFFFFFFFFu / d;
    uint32_t rem = (0xFFFFFFFFu - q_hi * d) + 1u;
    if (rem == d) {
        q_hi += 1u;
        return ((uint64_t)q_hi) << 8;
    }
    uint32_t q_lo = (rem << 8) / d;
    return (((uint64_t)q_hi) << 8) | (uint64_t)q_lo;
}

static inline uint32_t rc_peer_vx(const uint32_t xy_pack[4], uint32_t q) {
    return (xy_pack[q >> 1] >> ((q & 1u) * 16u)) & 0xFFu;
}

static inline uint32_t rc_peer_vy(const uint32_t xy_pack[4], uint32_t q) {
    return (xy_pack[q >> 1] >> ((q & 1u) * 16u + 8u)) & 0xFFu;
}

static inline uint16_t bf16_mul_bf16_int(uint16_t a, uint16_t b) {
    const uint32_t ea = (a >> 7) & 0xFFu;
    const uint32_t eb = (b >> 7) & 0xFFu;
    if (ea == 0u || eb == 0u) return 0u;
    const uint32_t sign = (a ^ b) & 0x8000u;
    const uint32_t prod = (((uint32_t)(a & 0x7Fu)) | 0x80u) * (((uint32_t)(b & 0x7Fu)) | 0x80u);
    const uint32_t p_bit = (prod >= 32768u) ? 15u : 14u;
    int32_t exp_out = (int32_t)ea + (int32_t)eb + (int32_t)p_bit - 141;
    const uint32_t sh = p_bit - 7u;
    uint32_t q = (prod + (1u << (sh - 1u)) - 1u + ((prod >> sh) & 1u)) >> sh;
    if (q >= 256u) { q >>= 1; exp_out += 1; }
    if (exp_out <= 0) return 0u;
    if (exp_out >= 255) return (uint16_t)(sign | 0x7F7Fu);
    return (uint16_t)(sign | (((uint32_t)exp_out) << 7) | (q & 0x7Fu));
}

static inline uint16_t bf16_mul_u20_to_bf16(uint16_t a, uint32_t sq20) {
    const uint32_t ea = (a >> 7) & 0xFFu;
    if (ea == 0u || sq20 == 0u) return 0u;
    const uint32_t sign = a & 0x8000u;
    const uint32_t prod = (((uint32_t)(a & 0x7Fu)) | 0x80u) * sq20;
    const uint32_t p_bit = 31u - rc_clz32(prod);
    int32_t exp_out = (int32_t)ea + (int32_t)p_bit - 27;
    if (exp_out <= 0) return 0u;
    if (exp_out >= 255) return (uint16_t)(sign | 0x7F7Fu);
    uint32_t q;
    if (p_bit > 7u) {
        const uint32_t sh = p_bit - 7u;
        q = (prod + (1u << (sh - 1u)) - 1u + ((prod >> sh) & 1u)) >> sh;
        if (q >= 256u) { q >>= 1; exp_out += 1; if (exp_out >= 255) return (uint16_t)(sign | 0x7F7Fu); }
    } else {
        q = prod << (7u - p_bit);
    }
    return (uint16_t)(sign | (((uint32_t)exp_out) << 7) | (q & 0x7Fu));
}

static inline uint16_t sum_bf16_strided(volatile tt_l1_ptr uint16_t* p, uint32_t stride, uint32_t n) {
    uint32_t emax = 0u;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t e = (p[i * stride] >> 7) & 0xFFu;
        if (e > emax) emax = e;
    }
    if (emax == 0u) return 0u;
    int32_t acc = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint16_t b = p[i * stride];
        const uint32_t e = (b >> 7) & 0xFFu;
        const uint32_t de = emax - e;
        if (e != 0u && de < 24u) {
            const int32_t m = (int32_t)(((((uint32_t)(b & 0x7Fu)) | 0x80u) << 16) >> de);
            acc += (b & 0x8000u) ? -m : m;
        }
    }
    if (acc == 0) return 0u;
    uint32_t sign = 0u, mag = (uint32_t)acc;
    if (acc < 0) { sign = 0x8000u; mag = 0u - mag; }
    const uint32_t p_bit = 31u - rc_clz32(mag);
    int32_t exp_out = (int32_t)emax + (int32_t)p_bit - 23;
    if (exp_out <= 0) return 0u;
    if (exp_out >= 255) return (uint16_t)(sign | 0x7F7Fu);
    uint32_t q;
    if (p_bit > 7u) {
        const uint32_t sh = p_bit - 7u;
        q = (mag + (1u << (sh - 1u)) - 1u + ((mag >> sh) & 1u)) >> sh;
        if (q >= 256u) { q >>= 1; exp_out += 1; if (exp_out >= 255) return (uint16_t)(sign | 0x7F7Fu); }
    } else {
        q = mag << (7u - p_bit);
    }
    return (uint16_t)(sign | (((uint32_t)exp_out) << 7) | (q & 0x7Fu));
}

static inline uint16_t sum4_bf16_vals(uint16_t b0, uint16_t b1, uint16_t b2, uint16_t b3) {
    const uint16_t v[4] = {b0, b1, b2, b3};
    uint32_t emax = 0u;
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t e = (v[i] >> 7) & 0xFFu;
        if (e > emax) emax = e;
    }
    if (emax == 0u) return 0u;
    int32_t acc = 0;
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t e = (v[i] >> 7) & 0xFFu;
        const uint32_t de = emax - e;
        if (e != 0u && de < 24u) {
            const int32_t m = (int32_t)(((((uint32_t)(v[i] & 0x7Fu)) | 0x80u) << 16) >> de);
            acc += (v[i] & 0x8000u) ? -m : m;
        }
    }
    if (acc == 0) return 0u;
    uint32_t sign = 0u, mag = (uint32_t)acc;
    if (acc < 0) { sign = 0x8000u; mag = 0u - mag; }
    const uint32_t p_bit = 31u - rc_clz32(mag);
    int32_t exp_out = (int32_t)emax + (int32_t)p_bit - 23;
    if (exp_out <= 0) return 0u;
    if (exp_out >= 255) return (uint16_t)(sign | 0x7F7Fu);
    uint32_t q;
    if (p_bit > 7u) {
        const uint32_t sh = p_bit - 7u;
        q = (mag + (1u << (sh - 1u)) - 1u + ((mag >> sh) & 1u)) >> sh;
        if (q >= 256u) { q >>= 1; exp_out += 1; if (exp_out >= 255) return (uint16_t)(sign | 0x7F7Fu); }
    } else {
        q = mag << (7u - p_bit);
    }
    return (uint16_t)(sign | (((uint32_t)exp_out) << 7) | (q & 0x7Fu));
}

static inline uint32_t sum_f32_strided_to_bits(volatile tt_l1_ptr uint32_t* p, uint32_t stride, uint32_t n) {
    uint32_t emax = 0u;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t e = (p[i * stride] >> 23) & 0xFFu;
        if (e > emax) emax = e;
    }
    if (emax == 0u) return 0u;
    int32_t acc = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t u = p[i * stride];
        const uint32_t e = (u >> 23) & 0xFFu;
        const uint32_t de = emax - e;
        if (e != 0u && de < 26u) {
            const int32_t m = (int32_t)((((u & 0x7FFFFFu) | 0x800000u) << 2) >> de);
            acc += (u & 0x80000000u) ? -m : m;
        }
    }
    if (acc == 0) return 0u;
    uint32_t sign = 0u, mag = (uint32_t)acc;
    if (acc < 0) { sign = 0x80000000u; mag = 0u - mag; }
    const uint32_t p_bit = 31u - rc_clz32(mag);
    int32_t exp_out = (int32_t)emax + (int32_t)p_bit - 25;
    if (exp_out <= 0) return 0u;
    if (exp_out >= 255) return sign | 0x7F7FFFFFu;
    uint32_t man;
    if (p_bit > 23u) {
        const uint32_t sh = p_bit - 23u;
        man = (mag + (1u << (sh - 1u)) - 1u + ((mag >> sh) & 1u)) >> sh;
        if (man >= (1u << 24)) { man >>= 1; exp_out += 1; if (exp_out >= 255) return sign | 0x7F7FFFFFu; }
    } else {
        man = mag << (23u - p_bit);
    }
    return sign | (((uint32_t)exp_out) << 23) | (man & 0x7FFFFFu);
}

static inline uint16_t sum_f32_strided_to_bf16(volatile tt_l1_ptr uint32_t* p, uint32_t stride, uint32_t n) {
    const uint32_t u = sum_f32_strided_to_bits(p, stride, n);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline uint32_t f32_add_bf16_bits(uint32_t a, uint16_t b) {
    if ((b & 0x7FFFu) == 0u) return a;
    const uint32_t b32 = ((uint32_t)b) << 16;
    if ((a & 0x7FFFFFFFu) == 0u) return b32;
    const uint32_t ea = (a >> 23) & 0xFFu;
    const uint32_t eb = (b32 >> 23) & 0xFFu;
    const uint32_t emax = (ea >= eb) ? ea : eb;
    int32_t acc = 0;
    const uint32_t dea = emax - ea;
    if (dea < 26u) {
        const int32_t ma = (int32_t)((((a & 0x7FFFFFu) | 0x800000u) << 2) >> dea);
        acc += (a & 0x80000000u) ? -ma : ma;
    }
    const uint32_t deb = emax - eb;
    if (deb < 26u) {
        const int32_t mb = (int32_t)((((b32 & 0x7FFFFFu) | 0x800000u) << 2) >> deb);
        acc += (b32 & 0x80000000u) ? -mb : mb;
    }
    if (acc == 0) return 0u;
    uint32_t sign = 0u, mag = (uint32_t)acc;
    if (acc < 0) { sign = 0x80000000u; mag = 0u - mag; }
    const uint32_t p_bit = 31u - rc_clz32(mag);
    int32_t exp_out = (int32_t)emax + (int32_t)p_bit - 25;
    if (exp_out <= 0) return 0u;
    if (exp_out >= 255) return sign | 0x7F7FFFFFu;
    uint32_t man;
    if (p_bit > 23u) {
        const uint32_t sh = p_bit - 23u;
        man = (mag + (1u << (sh - 1u)) - 1u + ((mag >> sh) & 1u)) >> sh;
        if (man >= (1u << 24)) { man >>= 1; exp_out += 1; if (exp_out >= 255) return sign | 0x7F7FFFFFu; }
    } else {
        man = mag << (23u - p_bit);
    }
    return sign | (((uint32_t)exp_out) << 23) | (man & 0x7FFFFFu);
}

#if defined(MODE_ATTN_SOFTMAX) || defined(MODE_ATTN_SOFTMAX_ROWS) || defined(MODE_POOL2_ROWS) || defined(MODE_SWIGLU_SUM4_ROWS)

static inline int32_t bf16_to_q20(uint16_t b) {
    uint32_t u = ((uint32_t)(b & 0x7FFFu)) << 16;
    if (u == 0) return 0;
    int32_t e = (int32_t)((u >> 23) & 0xFF) - 127;
    uint32_t m = (u & 0x7FFFFFu) | 0x800000u;
    int32_t q;
    if (e - 3 >= 7) {
        q = 0x3FFFFFFF;
    } else if (e - 3 >= 0) {
        q = (int32_t)(m << (e - 3));
    } else {
        int32_t sh = 3 - e;
        q = sh >= 24 ? 0 : (int32_t)(m >> sh);
    }
    return (b & 0x8000u) ? -q : q;
}

static inline uint16_t uq20_to_bf16(uint32_t q) {
    if (q == 0) return 0;
    uint32_t p = 31u - rc_clz32(q);
    uint32_t man = p >= 23 ? (q >> (p - 23)) : (q << (23 - p));
    uint32_t u = ((p + 107) << 23) | (man & 0x7FFFFFu);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline uint16_t sq20_to_bf16(int32_t q) {
    if (q == 0) return 0;
    uint32_t sign = 0;
    uint32_t uq = (uint32_t)q;
    if (q < 0) {
        sign = 0x8000u;
        uq = (uint32_t)(-q);
    }
    return (uint16_t)(sign | uq20_to_bf16(uq));
}

static inline uint32_t exp_neg_q20(int32_t x_q20) {
    if (x_q20 >= 0) return 1048576u;
    if (x_q20 < -(20 << 20)) return 0u;
    int32_t t = (int32_t)(((int64_t)x_q20 * 1512775LL) >> 20);
    int32_t k = t >> 20;
    uint32_t f = (uint32_t)(t & 0xFFFFF);
    uint32_t p = 1398u;
    p = 10085u + (uint32_t)(((uint64_t)p * f) >> 20);
    p = 58201u + (uint32_t)(((uint64_t)p * f) >> 20);
    p = 251904u + (uint32_t)(((uint64_t)p * f) >> 20);
    p = 726817u + (uint32_t)(((uint64_t)p * f) >> 20);
    p = 1048576u + (uint32_t)(((uint64_t)p * f) >> 20);
    int32_t sh = -k;
    return sh >= 32 ? 0u : (p >> sh);
}

static inline int32_t scale_q20(uint16_t b) {
    // Full-precision Q20 (b * 512^-0.5): avoids intermediate bf16 truncation (+-3.1% exp error on chat).
    const uint32_t eb = (b >> 7) & 0xFFu;
    if (eb <= 110u) return 0;
    int32_t q;
    if (eb >= 141u) {
        q = 0x3FFFFFFF;
    } else {
        const uint32_t m = ((uint32_t)(b & 0x7Fu)) | 0x80u;
        const uint32_t p = m * 11863283u;   // round(sqrt(2) * 2^23)
        const uint32_t sh = 142u - eb;      // 2..31
        q = (int32_t)((p + (1u << (sh - 1u))) >> sh);
    }
    return (b & 0x8000u) ? -q : q;
}
#endif

#if defined(MODE_QKV_NORM_ROPE)
static inline uint32_t rc_fn_rne(uint32_t p, uint32_t sh) {
    return (p + (1u << (sh - 1u)) - 1u + ((p >> sh) & 1u)) >> sh;
}

static inline uint16_t rc_fn_mul3(uint16_t hb, uint32_t inv_m, int32_t inv_e, uint16_t wb) {
    const uint32_t e1 = (hb >> 7) & 0xFFu, e2 = (wb >> 7) & 0xFFu;
    const uint16_t sgn = (uint16_t)((hb ^ wb) & 0x8000u);
    if (e1 == 0u || e2 == 0u) return sgn;
    const uint32_t m1 = ((uint32_t)(hb & 0x7Fu)) | 0x80u;
    const uint32_t m2 = ((uint32_t)(wb & 0x7Fu)) | 0x80u;
    uint32_t p = m1 * inv_m;
    int32_t e = (int32_t)e1 + inv_e - 127;
    uint32_t t;
    if (p & 0x80000000u) { t = rc_fn_rne(p, 8u); e += 1; } else { t = rc_fn_rne(p, 7u); }
    if (t >> 24) { t >>= 1; e += 1; }
    if (e <= -24) return sgn;
    p = t * m2;
    e = e + (int32_t)e2 - 127;
    if (p & 0x80000000u) { t = rc_fn_rne(p, 8u); e += 1; } else { t = rc_fn_rne(p, 7u); }
    if (t >> 24) { t >>= 1; e += 1; }
    uint32_t b = rc_fn_rne(t, 16u);
    if (b >> 8) { b >>= 1; e += 1; }
    if (e <= 0) return sgn;
    if (e >= 255) return (uint16_t)(sgn | 0x7F7Fu);
    return (uint16_t)(sgn | (((uint32_t)e) << 7) | (b & 0x7Fu));
}

static inline void rc_rms_partial(
    volatile tt_l1_ptr uint16_t* xp,
    uint32_t n,
    uint32_t* out_emax,
    uint64_t* out_acc64
) {
    uint32_t emax = 0u;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t e = (xp[i] >> 7) & 0xFFu;
        if (e > emax) emax = e;
    }
    uint64_t acc64 = 0ULL;
    if (emax != 0u) {
        for (uint32_t i = 0; i < n; ++i) {
            const uint16_t b = xp[i];
            const uint32_t e = (b >> 7) & 0xFFu;
            const uint32_t de = emax - e;
            if (e != 0u && de < 16u) {
                const uint32_t m = ((uint32_t)(b & 0x7Fu)) | 0x80u;
                acc64 += ((uint64_t)(m * m) << 30) >> (2u * de);
            }
        }
    }
    *out_emax = emax;
    *out_acc64 = acc64;
}

static inline void rc_inv_rms_from_emax_acc(
    uint32_t emax,
    uint64_t acc64,
    uint32_t inv_n_bits,
    uint32_t* out_inv_m,
    int32_t* out_inv_e
) {
    float sum_sq = 0.0f;
    if (emax != 0u && acc64 != 0ULL) {
        const uint32_t hi = (uint32_t)(acc64 >> 32);
        const uint32_t msb = hi ? (63u - rc_clz32(hi)) : (31u - rc_clz32((uint32_t)acc64));
        int32_t exp_f = 2 * ((int32_t)emax - 127) - 44 + (int32_t)msb + 127;
        uint32_t man24;
        if (msb > 23u) {
            const uint32_t sh = msb - 23u;
            const uint64_t rnd = (1ULL << (sh - 1u)) - 1ULL + ((acc64 >> sh) & 1ULL);
            uint64_t q = (acc64 + rnd) >> sh;
            if (q >= (1ULL << 24)) { q >>= 1; exp_f += 1; }
            man24 = (uint32_t)q;
        } else {
            man24 = ((uint32_t)acc64) << (23u - msb);
        }
        if (exp_f > 0) {
            const uint32_t bits = (exp_f >= 255) ? 0x7F7FFFFFu : ((((uint32_t)exp_f) << 23) | (man24 & 0x7FFFFFu));
            union { uint32_t u; float f; } u = { bits };
            sum_sq = u.f;
        }
    }
    union { uint32_t u; float f; } inv_n_u = { inv_n_bits };
    const float mean_sq = sum_sq * inv_n_u.f + 1e-20f;
    union { float f; uint32_t u; } v = { mean_sq };
    v.u = 0x5f3759dfu - (v.u >> 1);
    float inv = v.f;
    inv = inv * (1.5f - 0.5f * mean_sq * inv * inv);
    inv = inv * (1.5f - 0.5f * mean_sq * inv * inv);
    inv = inv * (1.5f - 0.5f * mean_sq * inv * inv);
    union { float f; uint32_t u; } iv = { inv };
    *out_inv_m = (iv.u & 0x7FFFFFu) | 0x800000u;
    *out_inv_e = (int32_t)((iv.u >> 23) & 0xFFu);
}

static inline void rc_rms_norm_row(
    volatile tt_l1_ptr uint16_t* xp,
    volatile tt_l1_ptr uint16_t* wp,
    volatile tt_l1_ptr uint16_t* op,
    uint32_t n,
    uint32_t inv_n_bits
) {
    uint32_t emax = 0u, inv_m = 0u;
    uint64_t acc64 = 0ULL;
    int32_t inv_e = 0;
    rc_rms_partial(xp, n, &emax, &acc64);
    rc_inv_rms_from_emax_acc(emax, acc64, inv_n_bits, &inv_m, &inv_e);
    for (uint32_t i = 0; i < n; ++i) {
        op[i] = rc_fn_mul3(xp[i], inv_m, inv_e, wp[i]);
    }
}
#endif

void kernel_main() {
    constexpr uint32_t PAGE = 2048;

#if defined(MODE_TILIZE_ROW0)
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t pre_addr = get_arg_val<uint32_t>(2);
    const uint32_t n_tiles  = get_arg_val<uint32_t>(3);
    const uint32_t hc       = get_arg_val<uint32_t>(4);
    const uint32_t cid      = get_arg_val<uint32_t>(5);   // 0..31

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

    const auto src_ac = TensorAccessor(src_args, src_addr);
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE);

#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0;
    const uint32_t wid = cid;           // 0..31
#else
    constexpr uint32_t cb_id = 1;
    const uint32_t wid = 32u + cid;     // 32..63
#endif

    const uint32_t t_start = wid * 3u;
    if (t_start < n_tiles) {
        const uint32_t t_end = (t_start + 3u < n_tiles) ? (t_start + 3u) : n_tiles;
        const uint32_t cnt   = t_end - t_start;

        cb_reserve_back(cb_id, 5);
        const uint32_t buf_rm    = get_write_ptr(cb_id);
        const uint32_t buf_tiles = buf_rm + PAGE;

        const uint64_t src_noc_addr = src_ac.get_noc_addr(0) + (uint64_t)(t_start * 64u);
        noc_async_read(src_noc_addr, buf_rm, cnt * 64u);

        volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_tiles);
        for (uint32_t i = 0; i < 4u * 512u; ++i) z32[i] = 0;
        noc_async_read_barrier();

        volatile tt_l1_ptr uint32_t* rm32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_rm);
        for (uint32_t k = 0; k < cnt; ++k) {
            const uint32_t t_page = buf_tiles + k * PAGE;
            volatile tt_l1_ptr uint32_t* tile32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t_page);
            const uint32_t base32 = k * 16u;
            for (uint32_t i = 0; i < 8u; ++i) {
                tile32[i]        = rm32[base32 + i];
                tile32[128u + i] = rm32[base32 + 8u + i];
            }
            for (uint32_t c = 0; c < hc; ++c) {
                noc_async_write_page(c * n_tiles + t_start + k, dst_ac, t_page);
            }
        }
        if (pre_addr != 0 && wid < 4u) {
            const auto pre_ac = TensorAccessor(dst_args, pre_addr, PAGE);
            const uint32_t pre_page = buf_tiles + 3u * PAGE;
            volatile tt_l1_ptr uint16_t* tile16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pre_page);
            tile16[0] = (wid == 0u) ? 0x3F80u : 0u;
            noc_async_write_page(wid, pre_ac, pre_page);
        }
        noc_async_write_barrier();
    }

#elif defined(MODE_UNTILIZE_ROW0)
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t nt_pack  = get_arg_val<uint32_t>(2);
    const uint32_t cid      = get_arg_val<uint32_t>(3);   // 0..63
    const uint32_t n_tiles  = nt_pack & 0xFFFFu;
    const uint32_t s_rows   = (nt_pack >> 16) ? (nt_pack >> 16) : 1u;

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

    const auto src_ac = TensorAccessor(src_args, src_addr, PAGE);
    const auto dst_ac = TensorAccessor(dst_args, dst_addr);

#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0;
    const uint32_t wid = cid;           // 0..63
#else
    constexpr uint32_t cb_id = 1;
    const uint32_t wid = 64u + cid;     // 64..127
#endif

    uint32_t chunk = (n_tiles + 127u) >> 7;
    if (chunk == 0u) chunk = 1u;
    if (chunk > 8u) chunk = 8u;
    const uint32_t t_start = wid * chunk;
    if (t_start < n_tiles) {
        const uint32_t t_end = (t_start + chunk < n_tiles) ? (t_start + chunk) : n_tiles;
        const uint32_t cnt   = t_end - t_start;

        cb_reserve_back(cb_id, 9);
        const uint32_t buf_out   = get_write_ptr(cb_id);
        const uint32_t buf_tiles = buf_out + PAGE;

        for (uint32_t k = 0; k < cnt; ++k) {
            noc_async_read_page(t_start + k, src_ac, buf_tiles + k * PAGE);
        }
        noc_async_read_barrier();

        if (cnt <= 4u && s_rows <= 8u) {
            for (uint32_t r = 0; r < s_rows; ++r) {
                const uint32_t r_stage = buf_out + r * (cnt * 64u);
                volatile tt_l1_ptr uint32_t* out32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(r_stage);
                const uint32_t f0 = r * 8u;
                const uint32_t f1 = f0 + 128u;
                for (uint32_t k = 0; k < cnt; ++k) {
                    volatile tt_l1_ptr uint32_t* t32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_tiles + k * PAGE);
                    const uint32_t base32 = k * 16u;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        out32[base32 + i]      = t32[f0 + i];
                        out32[base32 + 8u + i] = t32[f1 + i];
                    }
                }
                const uint64_t dst_noc_addr = dst_ac.get_noc_addr(r) + (uint64_t)(t_start * 64u);
                noc_async_write(r_stage, dst_noc_addr, cnt * 64u);
            }
            noc_async_write_barrier();
        } else {
            volatile tt_l1_ptr uint32_t* out32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_out);
            for (uint32_t r = 0; r < s_rows; ++r) {
                const uint32_t f0 = (r < 16u) ? (r * 8u) : (256u + (r - 16u) * 8u);
                const uint32_t f1 = f0 + 128u;
                for (uint32_t k = 0; k < cnt; ++k) {
                    volatile tt_l1_ptr uint32_t* t32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_tiles + k * PAGE);
                    const uint32_t base32 = k * 16u;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        out32[base32 + i]      = t32[f0 + i];
                        out32[base32 + 8u + i] = t32[f1 + i];
                    }
                }
                const uint64_t dst_noc_addr = dst_ac.get_noc_addr(r) + (uint64_t)(t_start * 64u);
                noc_async_write(buf_out, dst_noc_addr, cnt * 64u);
                noc_async_write_barrier();
            }
        }
    }

#elif defined(MODE_ATTN_SOFTMAX)
    const uint32_t sc_addr   = get_arg_val<uint32_t>(0);
    const uint32_t sink_addr = get_arg_val<uint32_t>(1);
    const uint32_t pos_addr  = get_arg_val<uint32_t>(2);
    const uint32_t kt        = get_arg_val<uint32_t>(3);
    const uint32_t mode_slot = get_arg_val<uint32_t>(4);
    const uint32_t mask_addr = get_arg_val<uint32_t>(5);   // ATTN_MASKED: additive selection mask [1,1,1,ckv] (0 / -1e9)
    const uint32_t h         = get_arg_val<uint32_t>(6);   // 0..7

    constexpr auto sc_args   = TensorAccessorArgs<0>();
    constexpr auto sink_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto pos_args  = TensorAccessorArgs<sink_args.next_compile_time_args_offset()>();
#if defined(ATTN_MASKED)
    constexpr auto mask_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr uint32_t OUT_CTA = mask_args.next_compile_time_args_offset();
#else
    constexpr uint32_t OUT_CTA = pos_args.next_compile_time_args_offset();
#endif
#if defined(ATTN_MASKED) && !defined(IS_WRITER)
    const auto mask_ac = TensorAccessor(mask_args, mask_addr, PAGE);
#else
    (void)mask_addr;
#endif
#if defined(P_F32)
    // probabilities go out as fp32 into a separate persistent [1,8,1,k] buffer (row 0 only; its padding rows stay zero)
    constexpr uint32_t PAGE32 = 4096;
    constexpr auto out_args = TensorAccessorArgs<OUT_CTA>();
    const auto out_ac = TensorAccessor(out_args, get_arg_val<uint32_t>(7), PAGE32);
#else
    (void)OUT_CTA;
#endif

    const auto sc_ac  = TensorAccessor(sc_args, sc_addr, PAGE);
    const auto pos_ac = TensorAccessor(pos_args, pos_addr, PAGE);
    (void)sc_ac;
#if defined(ROWS)
    // heads as rows: scores [1,1,8,k] (one batch); head h is row h of every tile
#if !defined(SM_FAST)
#error "ROWS needs SM_FAST"
#endif
    const uint32_t base_page = 0;
    const uint32_t ROFF = h * 16u;
#else
    const uint32_t base_page = h * kt;
    constexpr uint32_t ROFF = 0;
#endif

#if !defined(IS_WRITER)
    const auto sink_ac = TensorAccessor(sink_args, sink_addr, PAGE);
#if defined(P_F32)
    constexpr uint32_t SM_SCR = 6;                            // + Q20 / exp cache (3 pages) + fp32 row-0 staging (36 x 128 B)
#elif defined(SM_FAST)
    constexpr uint32_t SM_SCR = 3;                            // + Q20 / exp cache, 1152 x 4 B
#else
    constexpr uint32_t SM_SCR = 0;
#endif
#if defined(ATTN_MASKED)
    cb_reserve_back(0, 70 + SM_SCR);                          // pos, sink, 36 score tiles, 32 mask tiles
#else
    cb_reserve_back(0, 38 + SM_SCR);
#endif
    const uint32_t buf_pos   = get_write_ptr(0);
    const uint32_t buf_sink  = buf_pos + PAGE;
    const uint32_t buf_tiles = buf_pos + 2 * PAGE;

    noc_async_read_page(0, pos_ac, buf_pos);
    noc_async_read_page(h, sink_ac, buf_sink);
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* pos16  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_pos);
    volatile tt_l1_ptr uint16_t* sink16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_sink);
    const uint32_t n_win = read_pos24(pos16, 3u);
    uint32_t n_ckv = (mode_slot == 0u) ? 0u : read_pos24(pos16, mode_slot);
    // never past this head's row: a count above the attended slab would read and write the next head's pages
    if (n_ckv > (kt - 4u) * 32u) n_ckv = (kt > 4u) ? (kt - 4u) * 32u : 0u;
    const uint32_t n_win_tiles = (n_win + 31u) >> 5;
    const uint32_t n_ckv_tiles = (n_ckv + 31u) >> 5;

#if defined(SPLIT4)
    // four cores per head: core `part` owns active tiles part, part+4, ... (window tiles first, then compressed)
    const uint32_t part = get_arg_val<uint32_t>(8);
#ifndef NPART
#define NPART 4u
#endif
    for (uint32_t i = part; i < n_win_tiles + n_ckv_tiles; i += NPART) {
        if (i < n_win_tiles) {
            noc_async_read_page(base_page + i, sc_ac, buf_tiles + i * PAGE);
        } else {
            const uint32_t t = i - n_win_tiles;
            noc_async_read_page(base_page + 4u + t, sc_ac, buf_tiles + (4u + t) * PAGE);
#if defined(ATTN_MASKED)
            noc_async_read_page(t, mask_ac, buf_tiles + (36u + t) * PAGE);
#endif
        }
    }
#else
    for (uint32_t t = 0; t < n_win_tiles; ++t) {
        noc_async_read_page(base_page + t, sc_ac, buf_tiles + t * PAGE);
    }
    for (uint32_t t = 0; t < n_ckv_tiles; ++t) {
        noc_async_read_page(base_page + 4u + t, sc_ac, buf_tiles + (4u + t) * PAGE);
#if defined(ATTN_MASKED)
        noc_async_read_page(t, mask_ac, buf_tiles + (36u + t) * PAGE);
#endif
    }
#endif
    noc_async_read_barrier();
#if defined(ATTN_MASKED)
    // an entry the selection drops (mask <= -1.0) is excluded exactly like one past the reach count
#define CKV_OFF(t, idx) ((reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_tiles + (36u + (t)) * PAGE)[idx] & 0xFFFFu) >= 0xBF80u)
#else
#define CKV_OFF(t, idx) false
#endif

#if defined(SPLIT4)
#ifndef NPART
#define NPART 4u
#endif
    // SM_FAST arithmetic over this core's tiles; the max and the (integer, exact) exp sum are combined across the four
    // cores of the head through the hub core (part 0) with semaphores 0-3: bitwise the same result as one core.
#if defined(ATTN_MASKED)
    volatile tt_l1_ptr int32_t* qv = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buf_tiles + 68u * PAGE);
#else
    volatile tt_l1_ptr int32_t* qv = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buf_tiles + 36u * PAGE);
#endif
    constexpr int32_t OFFQ = (int32_t)0x80000000;
    const uint32_t hub_xy = get_arg_val<uint32_t>(9);
    const uint32_t xch = reinterpret_cast<uint32_t>(qv) + 5120u;   // exchange slots: same L1 offset on every core, never a DMA target
    volatile tt_l1_ptr int32_t* xv = reinterpret_cast<volatile tt_l1_ptr int32_t*>(xch);
    volatile tt_l1_ptr uint32_t* xu = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xch);
    const int32_t sink_q = bf16_to_q20(sink16[0]);
    int32_t max_q = (part == 0u) ? sink_q : (int32_t)0x80000001;
    uint32_t ne = 0;
    const uint32_t nt = n_win_tiles + n_ckv_tiles;
    for (uint32_t i = part; i < nt; i += NPART) {
        const bool is_win = i < n_win_tiles;
        const uint32_t t = is_win ? i : i - n_win_tiles;
        const uint32_t nn = is_win ? n_win : n_ckv, ntl = is_win ? n_win_tiles : n_ckv_tiles;
        const uint32_t col_lim = (t + 1u == ntl && (nn & 31u)) ? (nn & 31u) : 32u;
        volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_tiles + (is_win ? t : 4u + t) * PAGE);
        for (uint32_t c = 0; c < col_lim; ++c) {
            const uint32_t idx = (c < 16u) ? c : (256u + c - 16u);
            if (!is_win && CKV_OFF(t, idx)) { qv[ne++] = OFFQ; continue; }
            const int32_t vq = scale_q20(tp[idx + ROFF]);
            qv[ne++] = vq;
            if (vq > max_q) max_q = vq;
        }
    }
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* sem2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* sem3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    const uint32_t hx = hub_xy & 0xFFFFu, hy = hub_xy >> 16;
    if (part == 0u) {                                         // hub: gather the maxima, answer the global one
        noc_semaphore_wait(sem0, NPART - 1u);
        noc_semaphore_set(sem0, 0u);
        invalidate_l1_cache();
        for (uint32_t j = 1; j < NPART; ++j) { const int32_t m = xv[j * 4u]; if (m > max_q) max_q = m; }
        xv[64] = max_q;
        for (uint32_t j = 1; j < NPART; ++j) {
            const uint32_t pxy = get_arg_val<uint32_t>(9u + j);
            noc_async_write(xch + 256u, get_noc_addr(pxy & 0xFFFFu, pxy >> 16, xch + 256u), 16u);
        }
        noc_async_write_barrier();
        for (uint32_t j = 1; j < NPART; ++j) {
            const uint32_t pxy = get_arg_val<uint32_t>(9u + j);
            noc_semaphore_inc(get_noc_addr(pxy & 0xFFFFu, pxy >> 16, get_semaphore(1)), 1);
        }
        noc_async_atomic_barrier();
    } else {
        xv[part * 4u] = max_q;
        noc_async_write(xch + part * 16u, get_noc_addr(hx, hy, xch + part * 16u), 16u);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(0)), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait(sem1, 1u);
        noc_semaphore_set(sem1, 0u);
        invalidate_l1_cache();
        max_q = xv[64];
    }
    uint32_t sum_l = (part == 0u) ? exp_neg_q20(sink_q - max_q) : 0u;
    for (uint32_t i = 0; i < ne; ++i) {
        const int32_t vq = qv[i];
        const uint32_t e = (vq == OFFQ) ? 0u : exp_neg_q20(vq - max_q);
        qv[i] = (int32_t)e;
        sum_l += e;
    }
    uint32_t sum_all = sum_l;
    if (part == 0u) {                                         // hub: total of the integer sums
        noc_semaphore_wait(sem2, NPART - 1u);
        noc_semaphore_set(sem2, 0u);
        invalidate_l1_cache();
        for (uint32_t j = 1; j < NPART; ++j) sum_all += xu[32u + j * 4u];
        xu[68] = sum_all;
        for (uint32_t j = 1; j < NPART; ++j) {
            const uint32_t pxy = get_arg_val<uint32_t>(9u + j);
            noc_async_write(xch + 272u, get_noc_addr(pxy & 0xFFFFu, pxy >> 16, xch + 272u), 16u);
        }
        noc_async_write_barrier();
        for (uint32_t j = 1; j < NPART; ++j) {
            const uint32_t pxy = get_arg_val<uint32_t>(9u + j);
            noc_semaphore_inc(get_noc_addr(pxy & 0xFFFFu, pxy >> 16, get_semaphore(3)), 1);
        }
        noc_async_atomic_barrier();
    } else {
        xu[32u + part * 4u] = sum_l;
        noc_async_write(xch + 128u + part * 16u, get_noc_addr(hx, hy, xch + 128u + part * 16u), 16u);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(2)), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait(sem3, 1u);
        noc_semaphore_set(sem3, 0u);
        invalidate_l1_cache();
        sum_all = xu[68];
    }
    const uint64_t recip = sum_all ? rc_recip40(sum_all) : (1ULL << 40);
    ne = 0;
#if defined(P_F32)
    const uint32_t stage = reinterpret_cast<uint32_t>(qv) + 3u * PAGE;
#endif
    for (uint32_t i = part; i < nt; i += NPART) {
        const bool is_win = i < n_win_tiles;
        const uint32_t t = is_win ? i : i - n_win_tiles;
        const uint32_t page = is_win ? t : 4u + t;
        const uint32_t nn = is_win ? n_win : n_ckv, ntl = is_win ? n_win_tiles : n_ckv_tiles;
        const uint32_t col_lim = (t + 1u == ntl && (nn & 31u)) ? (nn & 31u) : 32u;
#if defined(P_F32)
        volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + i * 128u);
        for (uint32_t c = 0; c < 32u; ++c) {
            uint32_t bits = 0;
            if (c < col_lim) {
                const uint32_t pq = (uint32_t)(((uint64_t)(uint32_t)qv[ne++] * recip + 524288ULL) >> 20);
                if (pq) {
                    const uint32_t pb = 31u - rc_clz32(pq);
                    const uint32_t man = pb >= 23u ? (pq >> (pb - 23u)) : (pq << (23u - pb));
                    bits = ((pb + 107u) << 23) | (man & 0x7FFFFFu);
                }
            }
            st[c] = bits;
        }
        const uint64_t dst = out_ac.get_noc_addr(base_page + page) + ROFF * 4u;
        noc_async_write(stage + i * 128u, dst, 64u);
        noc_async_write(stage + i * 128u + 64u, dst + 1024u, 64u);
#else
        volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_tiles + page * PAGE);
        for (uint32_t c = 0; c < 32u; ++c) {
            const uint32_t idx = (c < 16u) ? c : (256u + c - 16u);
            tp[idx + ROFF] = (c < col_lim) ? uq20_to_bf16((uint32_t)(((uint64_t)(uint32_t)qv[ne++] * recip + 524288ULL) >> 20)) : (uint16_t)0;
        }
#if defined(ROWS)
        { const uint64_t d = sc_ac.get_noc_addr(base_page + page);
          noc_async_write(buf_tiles + page * PAGE + ROFF * 2u, d + ROFF * 2u, 32u);
          noc_async_write(buf_tiles + page * PAGE + 512u + ROFF * 2u, d + 512u + ROFF * 2u, 32u); }
#else
        noc_async_write_page(base_page + page, sc_ac, buf_tiles + page * PAGE);
#endif
#endif
    }
#elif defined(SM_FAST)
    // Same arithmetic, same summation order as the loops below, but every entry is converted to Q20 once and
    // exponentiated once (cached in L1), instead of 3 conversions + 2 exps per entry.
#if defined(ATTN_MASKED)
    volatile tt_l1_ptr int32_t* qv = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buf_tiles + 68u * PAGE);
#else
    volatile tt_l1_ptr int32_t* qv = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buf_tiles + 36u * PAGE);
#endif
    constexpr int32_t OFFQ = (int32_t)0x80000000;
    const int32_t sink_q = bf16_to_q20(sink16[0]);
    int32_t max_q = sink_q;
    uint32_t ne = 0;
    for (uint32_t t = 0; t < n_win_tiles; ++t) {
        volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_tiles + t * PAGE);
        const uint32_t col_lim = (t + 1u == n_win_tiles && (n_win & 31u)) ? (n_win & 31u) : 32u;
        for (uint32_t c = 0; c < col_lim; ++c) {
            const int32_t vq = scale_q20(tp[((c < 16u) ? c : (256u + c - 16u)) + ROFF]);
            qv[ne++] = vq;
            if (vq > max_q) max_q = vq;
        }
    }
    for (uint32_t t = 0; t < n_ckv_tiles; ++t) {
        volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_tiles + (4u + t) * PAGE);
        const uint32_t col_lim = (t + 1u == n_ckv_tiles && (n_ckv & 31u)) ? (n_ckv & 31u) : 32u;
        for (uint32_t c = 0; c < col_lim; ++c) {
            const uint32_t idx = (c < 16u) ? c : (256u + c - 16u);
            if (CKV_OFF(t, idx)) { qv[ne++] = OFFQ; continue; }
            const int32_t vq = scale_q20(tp[idx + ROFF]);
            qv[ne++] = vq;
            if (vq > max_q) max_q = vq;
        }
    }
    uint64_t sum_exp = exp_neg_q20(sink_q - max_q);
    for (uint32_t i = 0; i < ne; ++i) {
        const int32_t vq = qv[i];
        const uint32_t e = (vq == OFFQ) ? 0u : exp_neg_q20(vq - max_q);
        qv[i] = (int32_t)e;
        sum_exp += e;
    }
    const uint64_t recip = (sum_exp && sum_exp <= 0xFFFFFFFFULL) ? rc_recip40((uint32_t)sum_exp) : ((1ULL << 40) / (sum_exp ? sum_exp : 1ULL));
    ne = 0;
#if defined(P_F32)
    // row 0 of each active tile as fp32 (exact Q20 -> fp32), written as its two 64 B face rows
    const uint32_t stage = reinterpret_cast<uint32_t>(qv) + 3u * PAGE;
    for (uint32_t tt = 0; tt < n_win_tiles + n_ckv_tiles; ++tt) {
        const bool is_win = tt < n_win_tiles;
        const uint32_t t = is_win ? tt : tt - n_win_tiles;
        const uint32_t nn = is_win ? n_win : n_ckv, ntl = is_win ? n_win_tiles : n_ckv_tiles;
        const uint32_t col_lim = (t + 1u == ntl && (nn & 31u)) ? (nn & 31u) : 32u;
        volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + tt * 128u);
        for (uint32_t c = 0; c < 32u; ++c) {
            uint32_t bits = 0;
            if (c < col_lim) {
                const uint32_t pq = (uint32_t)(((uint64_t)(uint32_t)qv[ne++] * recip + 524288ULL) >> 20);
                if (pq) {
                    const uint32_t pb = 31u - rc_clz32(pq);
                    const uint32_t man = pb >= 23u ? (pq >> (pb - 23u)) : (pq << (23u - pb));
                    bits = ((pb + 107u) << 23) | (man & 0x7FFFFFu);
                }
            }
            st[c] = bits;
        }
        const uint64_t dst = out_ac.get_noc_addr(base_page + (is_win ? t : 4u + t)) + ROFF * 4u;   // fp32 face row h
        noc_async_write(stage + tt * 128u, dst, 64u);
        noc_async_write(stage + tt * 128u + 64u, dst + 1024u, 64u);
    }
#else
    for (uint32_t t = 0; t < n_win_tiles; ++t) {
        volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_tiles + t * PAGE);
        const uint32_t col_lim = (t + 1u == n_win_tiles && (n_win & 31u)) ? (n_win & 31u) : 32u;
        for (uint32_t c = 0; c < 32u; ++c) {
            const uint32_t idx = (c < 16u) ? c : (256u + c - 16u);
            tp[idx + ROFF] = (c < col_lim) ? uq20_to_bf16((uint32_t)(((uint64_t)(uint32_t)qv[ne++] * recip) >> 20)) : (uint16_t)0;
        }
#if defined(ROWS)
        { const uint64_t d = sc_ac.get_noc_addr(base_page + t);
          noc_async_write(buf_tiles + t * PAGE + ROFF * 2u, d + ROFF * 2u, 32u);
          noc_async_write(buf_tiles + t * PAGE + 512u + ROFF * 2u, d + 512u + ROFF * 2u, 32u); }
#else
        noc_async_write_page(base_page + t, sc_ac, buf_tiles + t * PAGE);
#endif
    }
    for (uint32_t t = 0; t < n_ckv_tiles; ++t) {
        volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_tiles + (4u + t) * PAGE);
        const uint32_t col_lim = (t + 1u == n_ckv_tiles && (n_ckv & 31u)) ? (n_ckv & 31u) : 32u;
        for (uint32_t c = 0; c < 32u; ++c) {
            const uint32_t idx = (c < 16u) ? c : (256u + c - 16u);
            tp[idx + ROFF] = (c < col_lim) ? uq20_to_bf16((uint32_t)(((uint64_t)(uint32_t)qv[ne++] * recip) >> 20)) : (uint16_t)0;
        }
#if defined(ROWS)
        { const uint64_t d = sc_ac.get_noc_addr(base_page + 4u + t);
          noc_async_write(buf_tiles + (4u + t) * PAGE + ROFF * 2u, d + ROFF * 2u, 32u);
          noc_async_write(buf_tiles + (4u + t) * PAGE + 512u + ROFF * 2u, d + 512u + ROFF * 2u, 32u); }
#else
        noc_async_write_page(base_page + 4u + t, sc_ac, buf_tiles + (4u + t) * PAGE);
#endif
    }
#endif
#else
    const int32_t sink_q = bf16_to_q20(sink16[0]);
    int32_t max_q = sink_q;

    for (uint32_t t = 0; t < n_win_tiles; ++t) {
        volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_tiles + t * PAGE);
        const uint32_t col_lim = (t + 1u == n_win_tiles && (n_win & 31u)) ? (n_win & 31u) : 32u;
        for (uint32_t c = 0; c < col_lim; ++c) {
            const uint32_t idx = (c < 16u) ? c : (256u + c - 16u);
            const int32_t vq = scale_q20(tp[idx]);
            if (vq > max_q) max_q = vq;
        }
    }
    for (uint32_t t = 0; t < n_ckv_tiles; ++t) {
        volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_tiles + (4u + t) * PAGE);
        const uint32_t col_lim = (t + 1u == n_ckv_tiles && (n_ckv & 31u)) ? (n_ckv & 31u) : 32u;
        for (uint32_t c = 0; c < col_lim; ++c) {
            const uint32_t idx = (c < 16u) ? c : (256u + c - 16u);
            if (CKV_OFF(t, idx)) continue;
            const int32_t vq = scale_q20(tp[idx]);
            if (vq > max_q) max_q = vq;
        }
    }

    uint64_t sum_exp = exp_neg_q20(sink_q - max_q);
    for (uint32_t t = 0; t < n_win_tiles; ++t) {
        volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_tiles + t * PAGE);
        const uint32_t col_lim = (t + 1u == n_win_tiles && (n_win & 31u)) ? (n_win & 31u) : 32u;
        for (uint32_t c = 0; c < col_lim; ++c) {
            const uint32_t idx = (c < 16u) ? c : (256u + c - 16u);
            sum_exp += exp_neg_q20(scale_q20(tp[idx]) - max_q);
        }
    }
    for (uint32_t t = 0; t < n_ckv_tiles; ++t) {
        volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_tiles + (4u + t) * PAGE);
        const uint32_t col_lim = (t + 1u == n_ckv_tiles && (n_ckv & 31u)) ? (n_ckv & 31u) : 32u;
        for (uint32_t c = 0; c < col_lim; ++c) {
            const uint32_t idx = (c < 16u) ? c : (256u + c - 16u);
            if (CKV_OFF(t, idx)) continue;
            sum_exp += exp_neg_q20(scale_q20(tp[idx]) - max_q);
        }
    }

    const uint64_t recip = (1ULL << 40) / (sum_exp ? sum_exp : 1ULL);
    for (uint32_t t = 0; t < n_win_tiles; ++t) {
        volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_tiles + t * PAGE);
        const uint32_t col_lim = (t + 1u == n_win_tiles && (n_win & 31u)) ? (n_win & 31u) : 32u;
        for (uint32_t c = 0; c < 32u; ++c) {
            const uint32_t idx = (c < 16u) ? c : (256u + c - 16u);
            if (c < col_lim) {
                const uint32_t e = exp_neg_q20(scale_q20(tp[idx]) - max_q);
                tp[idx] = uq20_to_bf16((uint32_t)(((uint64_t)e * recip) >> 20));
            } else {
                tp[idx] = 0;
            }
        }
        noc_async_write_page(base_page + t, sc_ac, buf_tiles + t * PAGE);
    }
    for (uint32_t t = 0; t < n_ckv_tiles; ++t) {
        volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_tiles + (4u + t) * PAGE);
        const uint32_t col_lim = (t + 1u == n_ckv_tiles && (n_ckv & 31u)) ? (n_ckv & 31u) : 32u;
        for (uint32_t c = 0; c < 32u; ++c) {
            const uint32_t idx = (c < 16u) ? c : (256u + c - 16u);
            if (c < col_lim && !CKV_OFF(t, idx)) {
                const uint32_t e = exp_neg_q20(scale_q20(tp[idx]) - max_q);
                tp[idx] = uq20_to_bf16((uint32_t)(((uint64_t)e * recip) >> 20));
            } else {
                tp[idx] = 0;
            }
        }
        noc_async_write_page(base_page + 4u + t, sc_ac, buf_tiles + (4u + t) * PAGE);
    }
#endif
    noc_async_write_barrier();
#undef CKV_OFF
#else
    (void)sink_addr;
#if defined(P_F32)
    cb_reserve_back(1, 3);
#else
    cb_reserve_back(1, 2);
#endif
    const uint32_t buf_pos  = get_write_ptr(1);
    const uint32_t buf_zero = buf_pos + PAGE;

    noc_async_read_page(0, pos_ac, buf_pos);
    volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_zero);
#if defined(P_F32) && !defined(ROWS)
    for (uint32_t i = 0; i < 16u; ++i) z32[i] = 0;
#define SM_ZERO_PAGE(pg) do { const uint64_t _d = out_ac.get_noc_addr((pg)); \
        noc_async_write(buf_zero, _d, 64u); noc_async_write(buf_zero, _d + 1024u, 64u); } while (0)
#elif defined(P_F32)
    for (uint32_t i = 0; i < 1024u; ++i) z32[i] = 0;
#define SM_ZERO_PAGE(pg) noc_async_write_page((pg), out_ac, buf_zero)
#else
    for (uint32_t i = 0; i < 512u; ++i) z32[i] = 0;
#define SM_ZERO_PAGE(pg) noc_async_write_page((pg), sc_ac, buf_zero)
#endif
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* pos16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_pos);
    const uint32_t n_win = read_pos24(pos16, 3u);
    uint32_t n_ckv = (mode_slot == 0u) ? 0u : read_pos24(pos16, mode_slot);
    // never past this head's row: a count above the attended slab would read and write the next head's pages
    if (n_ckv > (kt - 4u) * 32u) n_ckv = (kt > 4u) ? (kt - 4u) * 32u : 0u;
    const uint32_t n_win_tiles = (n_win + 31u) >> 5;
    const uint32_t n_ckv_tiles = (n_ckv + 31u) >> 5;

#if defined(SPLIT4)
    const bool zero_here = get_arg_val<uint32_t>(8) == 0u;   // one of the four cores of the head
#else
    const bool zero_here = true;
#endif
#if defined(ROWS)
    if (h == 0u && zero_here) {                               // the pages are shared by all eight heads: zero once
#else
    if (zero_here) {
#endif
    for (uint32_t t = n_win_tiles; t < 4u; ++t) {
        SM_ZERO_PAGE(base_page + t);
    }
    if (mode_slot != 0u) {
        for (uint32_t t = 4u + n_ckv_tiles; t < kt; ++t) {
            SM_ZERO_PAGE(base_page + t);
        }
    }
    }
    noc_async_write_barrier();
#undef SM_ZERO_PAGE
#endif

#elif defined(MODE_ROPE_COPY)
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t cos_addr = get_arg_val<uint32_t>(1);
    const uint32_t sin_addr = get_arg_val<uint32_t>(2);
    const uint32_t dst_addr = get_arg_val<uint32_t>(3);
    const uint32_t inv_s    = get_arg_val<uint32_t>(4);
    const uint32_t cid      = get_arg_val<uint32_t>(5);   // 0..31
    const uint32_t inv      = inv_s & 1u;
    const uint32_t s_rows   = (inv_s >> 1) ? (inv_s >> 1) : 1u;

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto cos_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto dst_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();

#if defined(SRC_F32)
    constexpr uint32_t PAGE32 = 4096u;
    const auto src_ac = TensorAccessor(src_args, src_addr, PAGE32);
#else
    const auto src_ac = TensorAccessor(src_args, src_addr, PAGE);
#endif
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE);

#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0;
    const uint32_t wid = cid;           // 0..31
#else
    constexpr uint32_t cb_id = 1;
    const uint32_t wid = 32u + cid;     // 32..63
#endif

#if defined(SRC_F32)
    cb_reserve_back(cb_id, 8);
#else
    cb_reserve_back(cb_id, 6);
#endif
    const uint32_t buf_0 = get_write_ptr(cb_id);
    const uint32_t buf_1 = buf_0 + PAGE;

    const uint32_t p0 = wid * 2u;
    const uint32_t p1 = p0 + 1u;
#if defined(ROWS_Q) || defined(ROWS_O)
    // heads-as-rows layout [1,1,8,512]: page p of the flat/[1,8,1,512] side is head p/16, tile p%16 of the rows side
    const uint32_t hh = wid >> 3, rt0 = (wid & 7u) * 2u;
    const uint32_t tp0 = rt0, tp1 = rt0 + 1u;
#else
    const uint32_t tp0 = p0, tp1 = p1;
#endif
#if defined(ROWS_O)
    // row hh of the two source tiles -> row 0 (both faces), where the rotation and the flat layout expect it
#define ROWS_O_MOVE() do { if (hh) { for (uint32_t k = 0; k < 2u; ++k) { \
        volatile tt_l1_ptr uint16_t* bp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(k ? buf_1 : buf_0); \
        for (uint32_t i = 0; i < 16u; ++i) { bp[i] = bp[hh * 16u + i]; bp[256u + i] = bp[256u + hh * 16u + i]; } } } } while (0)
#else
#define ROWS_O_MOVE() do {} while (0)
#endif
#if defined(SRC_F32)
    const uint32_t buf_f0 = buf_0 + 6u * PAGE;
    const uint32_t buf_f1 = buf_0 + 7u * PAGE;
    if (s_rows <= 16u) {
        const uint32_t fbytes = s_rows * 64u;
        const uint64_t sn0 = src_ac.get_noc_addr(tp0);
        const uint64_t sn1 = src_ac.get_noc_addr(tp1);
        noc_async_read(sn0,          buf_f0,          fbytes);
        noc_async_read(sn0 + 1024u,  buf_f0 + 1024u,  fbytes);
        noc_async_read(sn1,          buf_f1,          fbytes);
        noc_async_read(sn1 + 1024u,  buf_f1 + 1024u,  fbytes);
    } else {
        noc_async_read_page(tp0, src_ac, buf_f0);
        noc_async_read_barrier();
        const volatile tt_l1_ptr uint32_t* sf0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(buf_f0);
        volatile tt_l1_ptr uint16_t* db0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_0);
        for (uint32_t i = 0; i < 1024u; ++i) db0[i] = f32_bits_to_bf16(sf0[i]);
        noc_async_read_page(tp1, src_ac, buf_f0);
    }
#elif defined(ROWS_O)
    noc_async_read_page(rt0, src_ac, buf_0);
    noc_async_read_page(rt0 + 1u, src_ac, buf_1);
#else
    if (s_rows <= 16u) {
        const uint32_t bbytes = s_rows * 32u;
        const uint64_t sn0 = src_ac.get_noc_addr(p0);
        const uint64_t sn1 = src_ac.get_noc_addr(p1);
        noc_async_read(sn0,        buf_0,        bbytes);
        noc_async_read(sn0 + 512u, buf_0 + 512u, bbytes);
        noc_async_read(sn1,        buf_1,        bbytes);
        noc_async_read(sn1 + 512u, buf_1 + 512u, bbytes);
    } else {
        noc_async_read_page(p0, src_ac, buf_0);
        noc_async_read_page(p1, src_ac, buf_1);
    }
#endif

#if defined(SRC_F32)
#define FINISH_SRC_F32() do { \
    if (s_rows <= 16u) { \
        for (uint32_t k = 0; k < 2u; ++k) { \
            const volatile tt_l1_ptr uint32_t* sf = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(k ? buf_f1 : buf_f0); \
            volatile tt_l1_ptr uint16_t* db = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(k ? buf_1 : buf_0); \
            for (uint32_t r = 0; r < s_rows; ++r) { \
                const volatile tt_l1_ptr uint32_t* sf_a = sf + r * 16u; \
                const volatile tt_l1_ptr uint32_t* sf_b = sf + 256u + r * 16u; \
                volatile tt_l1_ptr uint16_t* db_a = db + r * 16u; \
                volatile tt_l1_ptr uint16_t* db_b = db + 256u + r * 16u; \
                for (uint32_t c = 0; c < 16u; ++c) { \
                    db_a[c] = f32_bits_to_bf16(sf_a[c]); \
                    db_b[c] = f32_bits_to_bf16(sf_b[c]); \
                } \
            } \
        } \
    } else { \
        const volatile tt_l1_ptr uint32_t* sf1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(buf_f0); \
        volatile tt_l1_ptr uint16_t* db1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_1); \
        for (uint32_t i = 0; i < 1024u; ++i) db1[i] = f32_bits_to_bf16(sf1[i]); \
    } \
} while (0)
#else
#define FINISH_SRC_F32() do {} while (0)
#endif

    if ((wid & 7u) == 7u) {
        const auto cos_ac = TensorAccessor(cos_args, cos_addr, PAGE);
        const auto sin_ac = TensorAccessor(sin_args, sin_addr, PAGE);
        const uint32_t buf_c0 = buf_0 + 2 * PAGE;
        const uint32_t buf_c1 = buf_0 + 3 * PAGE;
        const uint32_t buf_s0 = buf_0 + 4 * PAGE;
        const uint32_t buf_s1 = buf_0 + 5 * PAGE;
#if defined(ROWS_O)
        const uint32_t rot_rows = 1u;
#else
        const uint32_t rot_rows = s_rows;
#endif
        if (rot_rows <= 16u) {
            const uint32_t cbytes = rot_rows * 32u;
            const uint64_t cn0 = cos_ac.get_noc_addr(0);
            const uint64_t cn1 = cos_ac.get_noc_addr(1);
            const uint64_t sn_0 = sin_ac.get_noc_addr(0);
            const uint64_t sn_1 = sin_ac.get_noc_addr(1);
            noc_async_read(cn0,         buf_c0,        cbytes);
            noc_async_read(cn0 + 512u,  buf_c0 + 512u, cbytes);
            noc_async_read(cn1,         buf_c1,        cbytes);
            noc_async_read(cn1 + 512u,  buf_c1 + 512u, cbytes);
            noc_async_read(sn_0,        buf_s0,        cbytes);
            noc_async_read(sn_0 + 512u, buf_s0 + 512u, cbytes);
            noc_async_read(sn_1,        buf_s1,        cbytes);
            noc_async_read(sn_1 + 512u, buf_s1 + 512u, cbytes);
        } else {
            noc_async_read_page(0, cos_ac, buf_c0);
            noc_async_read_page(1, cos_ac, buf_c1);
            noc_async_read_page(0, sin_ac, buf_s0);
            noc_async_read_page(1, sin_ac, buf_s1);
        }
        noc_async_read_barrier();
        FINISH_SRC_F32();
#if defined(ROWS_O)
        ROWS_O_MOVE();
#endif

        const float sign = inv ? -1.0f : 1.0f;
        rotate_tile_rows(
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_0),
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_c0),
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_s0),
            sign,
            rot_rows
        );
        rotate_tile_rows(
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_1),
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_c1),
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_s1),
            sign,
            rot_rows
        );
    } else {
        (void)cos_addr; (void)sin_addr; (void)inv_s; (void)s_rows;
        noc_async_read_barrier();
        FINISH_SRC_F32();
#if defined(ROWS_O)
        ROWS_O_MOVE();
#endif
    }
#undef FINISH_SRC_F32

#if defined(ROWS_Q)
    // row 0 of each rotated/copied tile -> row hh of rows-side tile rt0 / rt0+1 (32 B per face row)
    for (uint32_t k = 0; k < 2u; ++k) {
        const uint64_t d = dst_ac.get_noc_addr(rt0 + k);
        const uint32_t b = k ? buf_1 : buf_0;
        noc_async_write(b, d + hh * 32u, 32u);
        noc_async_write(b + 512u, d + 512u + hh * 32u, 32u);
    }
#else
#if defined(ROWS_O)
    const uint32_t w_rows = 1u;
#else
    const uint32_t w_rows = s_rows;
#endif
    if (w_rows <= 16u) {
        const uint32_t wbytes = w_rows * 32u;
        const uint64_t dn0 = dst_ac.get_noc_addr(p0);
        const uint64_t dn1 = dst_ac.get_noc_addr(p1);
        noc_async_write(buf_0,        dn0,        wbytes);
        noc_async_write(buf_0 + 512u, dn0 + 512u, wbytes);
        noc_async_write(buf_1,        dn1,        wbytes);
        noc_async_write(buf_1 + 512u, dn1 + 512u, wbytes);
    } else {
        noc_async_write_page(p0, dst_ac, buf_0);
        noc_async_write_page(p1, dst_ac, buf_1);
    }
#endif
    noc_async_write_barrier();
#undef ROWS_O_MOVE

#elif defined(MODE_CACHE_WRITE)
    const uint32_t cache_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_addr   = get_arg_val<uint32_t>(1);
    const uint32_t pos_addr   = get_arg_val<uint32_t>(2);
    const uint32_t slot_idx   = get_arg_val<uint32_t>(3);
    const uint32_t max_rows   = get_arg_val<uint32_t>(4);
    const uint32_t wt         = get_arg_val<uint32_t>(5);
    const uint32_t cos_addr   = get_arg_val<uint32_t>(6);
    const uint32_t sin_addr   = get_arg_val<uint32_t>(7);
    const uint32_t n_cores    = get_arg_val<uint32_t>(8);
    const uint32_t cid        = get_arg_val<uint32_t>(9);

    constexpr auto cache_args = TensorAccessorArgs<0>();
    constexpr auto row_args   = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto pos_args   = TensorAccessorArgs<row_args.next_compile_time_args_offset()>();

    const auto cache_ac = TensorAccessor(cache_args, cache_addr, PAGE);
    const auto row_ac   = TensorAccessor(row_args, row_addr, PAGE);
    const auto pos_ac   = TensorAccessor(pos_args, pos_addr, PAGE);

    cb_reserve_back(0, 6);
    const uint32_t buf_pos   = get_write_ptr(0);
    const uint32_t buf_row   = buf_pos + PAGE;
    const uint32_t buf_cache = buf_pos + 2 * PAGE;

    if (pos_addr != 0) {
        noc_async_read_page(0, pos_ac, buf_pos);
        noc_async_read_barrier();
    }

    uint32_t j0 = 0u;
    uint32_t s_rows = 1u;
    uint32_t is_ring = 0u;
    uint32_t src_base = 0u;
    if (pos_addr != 0) {
        volatile tt_l1_ptr uint16_t* pos16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_pos);
        j0 = read_pos24(pos16, slot_idx);
    } else {
        j0 = slot_idx & 0xFFFFu;
        s_rows = (slot_idx >> 16) & 0xFFu;
        is_ring = (slot_idx >> 24) & 1u;
        src_base = (slot_idx >> 25) & 0x3Fu;
    }

    volatile tt_l1_ptr uint32_t* row32   = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_row);
    volatile tt_l1_ptr uint32_t* cache32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_cache);

    for (uint32_t c_tile = cid; c_tile < wt; c_tile += n_cores) {
        const uint32_t src_tr0 = src_base >> 5;
        noc_async_read_page(src_tr0 * wt + c_tile, row_ac, buf_row);
        if (cos_addr != 0 && c_tile >= wt - 2u) {
            const auto cos_ac = TensorAccessor(pos_args, cos_addr, PAGE);
            const auto sin_ac = TensorAccessor(pos_args, sin_addr, PAGE);
            const uint32_t rt = c_tile - (wt - 2u);
            noc_async_read_page(rt, cos_ac, buf_pos + 3 * PAGE);
            noc_async_read_page(rt, sin_ac, buf_pos + 4 * PAGE);
        }
        noc_async_read_barrier();

        if (cos_addr != 0 && c_tile >= wt - 2u) {
            rotate_tile_rows(
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_row),
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_pos + 3 * PAGE),
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_pos + 4 * PAGE),
                1.0f,
                s_rows
            );
        }

        uint32_t cur_src_tr = src_tr0;
        for (uint32_t r = 0; r < s_rows; ++r) {
            const uint32_t sr = src_base + r;
            const uint32_t sr_tr = sr >> 5;
            const uint32_t sr_in_tile = sr & 31u;
            if (sr_tr != cur_src_tr) {
                cur_src_tr = sr_tr;
                noc_async_read_page(cur_src_tr * wt + c_tile, row_ac, buf_row);
                noc_async_read_barrier();
            }
            const uint32_t j = is_ring ? ((j0 + r) % max_rows) : (j0 + r);
            if (j < max_rows) {
                const uint32_t tr = j >> 5;
                const uint32_t r_in_tile = j & 31u;
                const uint32_t cache_page = tr * wt + c_tile;

                noc_async_read_page(cache_page, cache_ac, buf_cache);
                noc_async_read_barrier();

                const uint32_t f0_src = (sr_in_tile < 16u) ? (sr_in_tile * 8u) : (256u + (sr_in_tile - 16u) * 8u);
                const uint32_t f1_src = f0_src + 128u;
                const uint32_t f0_dst = (r_in_tile < 16u) ? (r_in_tile * 8u) : (256u + (r_in_tile - 16u) * 8u);
                const uint32_t f1_dst = f0_dst + 128u;
                for (uint32_t i = 0; i < 8u; ++i) {
                    cache32[f0_dst + i] = row32[f0_src + i];
                    cache32[f1_dst + i] = row32[f1_src + i];
                }

                noc_async_write_page(cache_page, cache_ac, buf_cache);
                noc_async_write_barrier();
            }
        }
    }
#elif defined(MODE_FOLD_ROW)
    // One bf16 row [1,1,1,W] <-> [1,1,32,W/32] (W/32 a multiple of 32, Tc = W/1024 tiles per folded row), pure data
    // movement: folded tile j, row r  <->  flat tile r*Tc + j, row 0. Each face row is 16 bf16 = 32 B.
    // UNFOLD defined: folded -> flat. Worker `wid` handles output tiles wid, wid + nw, ...
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t tc       = get_arg_val<uint32_t>(2);
    const uint32_t nw       = get_arg_val<uint32_t>(3);
    const uint32_t wid      = get_arg_val<uint32_t>(4);
    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src_ac = TensorAccessor(src_args, src_addr, PAGE);
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE);
    cb_reserve_back(0, 2);
    const uint32_t buf = get_write_ptr(0);
#if !defined(UNFOLD)
    for (uint32_t j = wid; j < tc; j += nw) {                 // folded tile j: rows r = flat tiles r*tc + j
        for (uint32_t r = 0; r < 32u; ++r) {
            const uint64_t s0 = src_ac.get_noc_addr(r * tc + j);
            const uint32_t d = buf + (r < 16u ? 0u : 1024u) + (r & 15u) * 32u;
            noc_async_read(s0, d, 32u);                           // cols 0-15 (face 0 row 0) -> face 0/2 row r
            noc_async_read(s0 + 512u, d + 512u, 32u);             // cols 16-31 (face 1 row 0) -> face 1/3 row r
        }
        noc_async_read_barrier();
        noc_async_write_page(j, dst_ac, buf);
        noc_async_write_barrier();
    }
#else
    volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    for (uint32_t i = 0; i < 512u; ++i) z32[i] = 0;           // padding rows of the flat tiles stay zero
    for (uint32_t i = wid; i < 32u * tc; i += nw) {           // flat tile i = r*tc + j  <-  folded tile j, row r
        const uint32_t r = i / tc, j = i - r * tc;
        const uint64_t s0 = src_ac.get_noc_addr(j) + (r < 16u ? 0u : 1024u) + (r & 15u) * 32u;
        noc_async_read(s0, buf, 32u);
        noc_async_read(s0 + 512u, buf + 512u, 32u);
        noc_async_read_barrier();
        noc_async_write_page(i, dst_ac, buf);
        noc_async_write_barrier();
    }
#endif
#elif defined(MODE_TOPK_MASK)
    // Top-k selection mask of one score row (one core): replaces add(reach) + topk + slice + ge + sub/mul/add + copy.
    // scores [1,1,1,W] bf16 TILE (row 0), n = pos16[slot] reachable entries; keeps every reachable entry whose score is
    // >= the k-th largest reachable score (ties included, as ge(kth) does); mask row 0 = 0 kept / -1e9 otherwise.
    const uint32_t sc_addr   = get_arg_val<uint32_t>(0);
    const uint32_t pos_addr  = get_arg_val<uint32_t>(1);
    const uint32_t mask_addr = get_arg_val<uint32_t>(2);
    const uint32_t wt        = get_arg_val<uint32_t>(3);   // tiles in the row, <= 32
    const uint32_t slot      = get_arg_val<uint32_t>(4);
    const uint32_t topk      = get_arg_val<uint32_t>(5);

    constexpr auto sc_args   = TensorAccessorArgs<0>();
    constexpr auto pos_args  = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    const auto sc_ac   = TensorAccessor(sc_args, sc_addr, PAGE);
    const auto pos_ac  = TensorAccessor(pos_args, pos_addr, PAGE);
    const auto mask_ac = TensorAccessor(mask_args, mask_addr, PAGE);

    cb_reserve_back(0, 34);                                   // pos, histogram, 32 row tiles
    const uint32_t buf_pos   = get_write_ptr(0);
    const uint32_t buf_hist  = buf_pos + PAGE;
    const uint32_t buf_tiles = buf_pos + 2 * PAGE;
    noc_async_read_page(0, pos_ac, buf_pos);
    for (uint32_t t = 0; t < wt; ++t) noc_async_read_page(t, sc_ac, buf_tiles + t * PAGE);
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* pos16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_pos);
    volatile tt_l1_ptr uint32_t* hist = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_hist);
    uint32_t n = read_pos24(pos16, slot);
    if (n > wt * 32u) n = wt * 32u;
#define TK_VAL(j) (reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_tiles + ((j) >> 5) * PAGE)[(((j) & 31u) < 16u) ? ((j) & 31u) : (256u + ((j) & 31u) - 16u)])
#define TK_KEY(v) ((uint32_t)(((v) == 0x8000u) ? 0x8000u : (((v) & 0x8000u) ? ((~(v)) & 0xFFFFu) : ((v) | 0x8000u))))   // -0 == +0
    uint32_t thr = 0;                                         // keep key >= thr (0 keeps every reachable entry)
    if (n > topk) {
        for (uint32_t i = 0; i < 256u; ++i) hist[i] = 0;
        for (uint32_t j = 0; j < n; ++j) { const uint32_t v = TK_VAL(j); hist[TK_KEY(v) >> 8]++; }
        uint32_t cum = 0, b = 255;
        while (cum + hist[b] < topk) { cum += hist[b]; --b; }
        const uint32_t need = topk - cum;
        for (uint32_t i = 0; i < 256u; ++i) hist[i] = 0;
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t v = TK_VAL(j);
            const uint32_t k = TK_KEY(v);
            if ((k >> 8) == b) hist[k & 0xFFu]++;
        }
        uint32_t c2 = 0, lo = 255;
        while (c2 + hist[lo] < need) { c2 += hist[lo]; --lo; }
        thr = (b << 8) | lo;
    }
    for (uint32_t j = 0; j < wt * 32u; ++j) {
        const uint32_t v = TK_VAL(j);
        const bool keep = j < n && TK_KEY(v) >= thr;
        TK_VAL(j) = keep ? (uint16_t)0x0000u : (uint16_t)0xCE6Eu;        // 0 / -1e9 (bf16)
    }
#undef TK_VAL
#undef TK_KEY
    for (uint32_t t = 0; t < wt; ++t) noc_async_write_page(t, mask_ac, buf_tiles + t * PAGE);
    noc_async_write_barrier();

#elif defined(MODE_TOPK_MASK_ROWS)
#if defined(SPLIT8_TKR)
    // Multi-row (s_rows <= 8, W <= 65536) top-512 additive selection mask across 8 * s_rows cores (16 RISCs per row):
    constexpr uint32_t PAGE32 = 4096;
    const uint32_t sc_addr   = get_arg_val<uint32_t>(0);
    const uint32_t lim_addr  = get_arg_val<uint32_t>(1);
    const uint32_t mask_addr = get_arg_val<uint32_t>(2);
    const uint32_t wt        = get_arg_val<uint32_t>(3);   // <= 2048, multiple of 8
    const uint32_t row_i     = get_arg_val<uint32_t>(4);   // 0..s_rows-1
    const uint32_t topk      = get_arg_val<uint32_t>(5);
    const uint32_t p         = get_arg_val<uint32_t>(6);   // 0..7
    const uint32_t xy_pack[4] = {
        get_arg_val<uint32_t>(7),
        get_arg_val<uint32_t>(8),
        get_arg_val<uint32_t>(9),
        get_arg_val<uint32_t>(10),
    };

    constexpr auto sc_args   = TensorAccessorArgs<0>();
    constexpr auto lim_args  = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<lim_args.next_compile_time_args_offset()>();
    const auto sc_ac   = TensorAccessor(sc_args, sc_addr, PAGE);
    const auto lim_ac  = TensorAccessor(lim_args, lim_addr, PAGE32);
    const auto mask_ac = TensorAccessor(mask_args, mask_addr, PAGE);

#if !defined(IS_WRITER)
    cb_reserve_back(0, 16);
    constexpr uint32_t t_start = 0u;
#else
    constexpr uint32_t t_start = 1u;
#endif
    const uint32_t base0     = get_write_ptr(0);
    const uint32_t buf_lim   = base0 + t_start * 64u;
    const uint32_t buf_meta  = base0 + 128u;
    const uint32_t buf_bcast = base0 + 192u;
    const uint32_t buf_hist0 = base0 + 512u;
    const uint32_t buf_hist1 = base0 + 1024u;
    const uint32_t buf_hist32 = base0 + 2048u;
    const uint32_t buf_red   = base0 + 4096u;
    const uint32_t buf_vals  = base0 + 8192u;

    const uint32_t sx     = rc_peer_vx(xy_pack, p), sy = rc_peer_vy(xy_pack, p);
    const uint32_t hx     = rc_peer_vx(xy_pack, 0u), hy = rc_peer_vy(xy_pack, 0u);
    const uint32_t r_off  = row_i * 32u;
    const uint32_t wt_sub = wt >> 3;
    const uint32_t t_p0   = p * wt_sub;
    const uint32_t j_p0   = t_p0 * 32u;

    noc_async_read(lim_ac.get_noc_addr(0) + row_i * 64u, buf_lim, 16u);
    for (uint32_t tl = t_start; tl < wt_sub; tl += 2u) {
        const uint64_t sn = sc_ac.get_noc_addr(t_p0 + tl);
        const uint32_t d  = buf_vals + tl * 64u;
        noc_async_read(sn + r_off,        d,       32u);
        noc_async_read(sn + 512u + r_off, d + 32u, 32u);
    }
    noc_async_read_barrier();

    const float lim_f = reinterpret_cast<volatile tt_l1_ptr float*>(buf_lim)[0];
    uint32_t n_vis = (lim_f > 0.0f) ? static_cast<uint32_t>(lim_f) : 0u;
    if (n_vis > wt * 32u) n_vis = wt * 32u;

    volatile tt_l1_ptr uint16_t* vals = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_vals);
#define TKR_KEY(v) ((uint32_t)(((v) == 0x8000u) ? 0x8000u : (((v) & 0x8000u) ? ((~(v)) & 0xFFFFu) : ((v) | 0x8000u))))

    uint32_t thr_v = 0u;
    if (n_vis > topk) {
        volatile tt_l1_ptr uint32_t* sem0  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        volatile tt_l1_ptr uint32_t* sem1  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        volatile tt_l1_ptr uint32_t* sem2  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
        volatile tt_l1_ptr uint32_t* meta  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_meta);
        volatile tt_l1_ptr uint32_t* bcast = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_bcast);
        const uint32_t my_hist_buf         = t_start ? buf_hist1 : buf_hist0;
        volatile tt_l1_ptr uint32_t* hloc32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(my_hist_buf);
        volatile tt_l1_ptr uint16_t* hloc16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(my_hist_buf);

        // Pass 1: upper-byte 256-bin histogram + in-place TKR_KEY conversion for j < n_vis
        for (uint32_t i = 0; i < 128u; ++i) hloc32[i] = 0u;
        for (uint32_t tl = t_start; tl < wt_sub; tl += 2u) {
            const uint32_t j0 = j_p0 + tl * 32u;
            if (j0 >= n_vis) break;
            const uint32_t c_lim = (n_vis - j0 < 32u) ? (n_vis - j0) : 32u;
            const uint32_t idx0  = tl * 32u;
            for (uint32_t c = 0; c < c_lim; ++c) {
                const uint16_t k = static_cast<uint16_t>(TKR_KEY(vals[idx0 + c]));
                vals[idx0 + c] = k;
                hloc16[k >> 8]++;
            }
        }

#if defined(IS_WRITER)
        (void)hx; (void)hy; (void)sem2; (void)bcast; (void)buf_hist32; (void)buf_red;
        noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(0)), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait(sem1, 1u);
        noc_semaphore_set(sem1, 0u);
        invalidate_l1_cache();
        const uint32_t b_hi = meta[2];
#else
        noc_semaphore_wait(sem0, 1u);
        noc_semaphore_set(sem0, 0u);
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* h0_32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_hist0);
        volatile tt_l1_ptr uint32_t* h1_32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_hist1);
        for (uint32_t i = 0; i < 128u; ++i) h0_32[i] += h1_32[i];

        uint32_t b_hi = 0u, need = 0u;
        if (p > 0u) {
            noc_async_write(buf_hist0, get_noc_addr(hx, hy, buf_red + p * 512u), 512u);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(2)), 1);
            noc_async_atomic_barrier();
            noc_semaphore_wait(sem2, 1u);
            noc_semaphore_set(sem2, 0u);
            invalidate_l1_cache();
            b_hi = bcast[0];
        } else {
            noc_semaphore_wait_min(sem2, 7u);
            noc_semaphore_set(sem2, 0u);
            invalidate_l1_cache();
            volatile tt_l1_ptr uint16_t* h0_16  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_hist0);
            volatile tt_l1_ptr uint32_t* hist32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_hist32);
            for (uint32_t i = 0; i < 256u; ++i) hist32[i] = h0_16[i];
            for (uint32_t q = 1u; q < 8u; ++q) {
                volatile tt_l1_ptr uint16_t* rq = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_red + q * 512u);
                for (uint32_t i = 0; i < 256u; ++i) hist32[i] += rq[i];
            }
            uint32_t cum = 0u, b = 255u;
            while (cum + hist32[b] < topk) { cum += hist32[b]; --b; }
            need = topk - cum;
            b_hi = b;
            bcast[0] = b_hi;
            bcast[1] = 0u;
            bcast[2] = 0u;
            bcast[3] = 0u;
            for (uint32_t q = 1u; q < 8u; ++q) {
                noc_async_write(buf_bcast, get_noc_addr(rc_peer_vx(xy_pack, q), rc_peer_vy(xy_pack, q), buf_bcast), 16u);
            }
            noc_async_write_barrier();
            for (uint32_t q = 1u; q < 8u; ++q) {
                noc_semaphore_inc(get_noc_addr(rc_peer_vx(xy_pack, q), rc_peer_vy(xy_pack, q), get_semaphore(2)), 1);
            }
            noc_async_atomic_barrier();
        }
        meta[2] = b_hi;
        noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(1)), 1);
        noc_async_atomic_barrier();
#endif

        // Pass 2: lower-byte 256-bin histogram for (k >> 8) == b_hi
        for (uint32_t i = 0; i < 128u; ++i) hloc32[i] = 0u;
        for (uint32_t tl = t_start; tl < wt_sub; tl += 2u) {
            const uint32_t j0 = j_p0 + tl * 32u;
            if (j0 >= n_vis) break;
            const uint32_t c_lim = (n_vis - j0 < 32u) ? (n_vis - j0) : 32u;
            const uint32_t idx0  = tl * 32u;
            for (uint32_t c = 0; c < c_lim; ++c) {
                const uint32_t k = vals[idx0 + c];
                if ((k >> 8) == b_hi) hloc16[k & 0xFFu]++;
            }
        }

#if defined(IS_WRITER)
        noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(0)), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait(sem1, 1u);
        noc_semaphore_set(sem1, 0u);
        invalidate_l1_cache();
        thr_v = meta[1];
#else
        noc_semaphore_wait(sem0, 1u);
        noc_semaphore_set(sem0, 0u);
        invalidate_l1_cache();
        for (uint32_t i = 0; i < 128u; ++i) h0_32[i] += h1_32[i];

        if (p > 0u) {
            noc_async_write(buf_hist0, get_noc_addr(hx, hy, buf_red + p * 512u), 512u);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(2)), 1);
            noc_async_atomic_barrier();
            noc_semaphore_wait(sem2, 1u);
            noc_semaphore_set(sem2, 0u);
            invalidate_l1_cache();
            thr_v = bcast[0];
        } else {
            noc_semaphore_wait_min(sem2, 7u);
            noc_semaphore_set(sem2, 0u);
            invalidate_l1_cache();
            volatile tt_l1_ptr uint16_t* h0_16  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_hist0);
            volatile tt_l1_ptr uint32_t* hist32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_hist32);
            for (uint32_t i = 0; i < 256u; ++i) hist32[i] = h0_16[i];
            for (uint32_t q = 1u; q < 8u; ++q) {
                volatile tt_l1_ptr uint16_t* rq = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_red + q * 512u);
                for (uint32_t i = 0; i < 256u; ++i) hist32[i] += rq[i];
            }
            uint32_t c2 = 0u, lo = 255u;
            while (c2 + hist32[lo] < need) { c2 += hist32[lo]; --lo; }
            thr_v = (b_hi << 8) | lo;
            bcast[0] = thr_v;
            bcast[1] = 0u;
            bcast[2] = 0u;
            bcast[3] = 0u;
            for (uint32_t q = 1u; q < 8u; ++q) {
                noc_async_write(buf_bcast, get_noc_addr(rc_peer_vx(xy_pack, q), rc_peer_vy(xy_pack, q), buf_bcast), 16u);
            }
            noc_async_write_barrier();
            for (uint32_t q = 1u; q < 8u; ++q) {
                noc_semaphore_inc(get_noc_addr(rc_peer_vx(xy_pack, q), rc_peer_vy(xy_pack, q), get_semaphore(2)), 1);
            }
            noc_async_atomic_barrier();
        }
        meta[1] = thr_v;
        noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(1)), 1);
        noc_async_atomic_barrier();
#endif
        for (uint32_t tl = t_start; tl < wt_sub; tl += 2u) {
            const uint32_t j0   = j_p0 + tl * 32u;
            const uint32_t idx0 = tl * 32u;
            for (uint32_t c = 0; c < 32u; ++c) {
                const uint32_t j = j0 + c;
                vals[idx0 + c] = (j < n_vis && vals[idx0 + c] >= thr_v) ? (uint16_t)0x0000u : (uint16_t)0xCE6Eu;
            }
            const uint64_t mn = mask_ac.get_noc_addr(t_p0 + tl);
            const uint32_t s  = buf_vals + tl * 64u;
            noc_async_write(s,       mn + r_off,        32u);
            noc_async_write(s + 32u, mn + 512u + r_off, 32u);
        }
    } else {
        for (uint32_t tl = t_start; tl < wt_sub; tl += 2u) {
            const uint32_t j0   = j_p0 + tl * 32u;
            const uint32_t idx0 = tl * 32u;
            for (uint32_t c = 0; c < 32u; ++c) {
                vals[idx0 + c] = (j0 + c < n_vis) ? (uint16_t)0x0000u : (uint16_t)0xCE6Eu;
            }
            const uint64_t mn = mask_ac.get_noc_addr(t_p0 + tl);
            const uint32_t s  = buf_vals + tl * 64u;
            noc_async_write(s,       mn + r_off,        32u);
            noc_async_write(s + 32u, mn + 512u + r_off, 32u);
        }
    }
    noc_async_write_barrier();
#undef TKR_KEY
#else
    // Multi-row (s_rows <= 8, W <= 65536) top-512 additive selection mask across s_rows cores (1 core x 2 RISCs per row):
    //   scores [1,1,s_rows,W] bf16 TILE, lim [1,1,s_rows,1] fp32 TILE -> mask_out [1,1,s_rows,W] bf16 TILE (rows 0..s_rows-1).
    constexpr uint32_t PAGE32 = 4096;
    const uint32_t sc_addr   = get_arg_val<uint32_t>(0);
    const uint32_t lim_addr  = get_arg_val<uint32_t>(1);
    const uint32_t mask_addr = get_arg_val<uint32_t>(2);
    const uint32_t wt        = get_arg_val<uint32_t>(3);   // <= 2048 (W <= 65536)
    const uint32_t row_i     = get_arg_val<uint32_t>(4);   // 0..s_rows-1
    const uint32_t topk      = get_arg_val<uint32_t>(5);
    const uint32_t self_xy   = get_arg_val<uint32_t>(6);

    constexpr auto sc_args   = TensorAccessorArgs<0>();
    constexpr auto lim_args  = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<lim_args.next_compile_time_args_offset()>();
    const auto sc_ac   = TensorAccessor(sc_args, sc_addr, PAGE);
    const auto lim_ac  = TensorAccessor(lim_args, lim_addr, PAGE32);
    const auto mask_ac = TensorAccessor(mask_args, mask_addr, PAGE);
    (void)lim_ac;

#if !defined(IS_WRITER)
    cb_reserve_back(0, 68);
    constexpr uint32_t t_start = 0u;
#else
    constexpr uint32_t t_start = 1u;
#endif
    const uint32_t base0    = get_write_ptr(0);
    const uint32_t buf_lim  = base0;
    const uint32_t buf_hist = base0 + PAGE;
    const uint32_t buf_meta = base0 + 2u * PAGE;
    const uint32_t buf_vals = base0 + 3u * PAGE;           // up to 65536 bf16 scores (64 pages = 131072 B)
    const uint32_t sx = self_xy & 0xFFFFu, sy = self_xy >> 16;
    const uint32_t r_off = row_i * 32u;

#if !defined(IS_WRITER)
    noc_async_read(lim_ac.get_noc_addr(0) + row_i * 64u, buf_lim, 64u);
#endif
    for (uint32_t t = t_start; t < wt; t += 2u) {
        const uint64_t sn = sc_ac.get_noc_addr(t);
        const uint32_t d  = buf_vals + t * 64u;
        noc_async_read(sn + r_off,        d,       32u);
        noc_async_read(sn + 512u + r_off, d + 32u, 32u);
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_meta);
    volatile tt_l1_ptr uint16_t* vals = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_vals);

#define TKR_KEY(v) ((uint32_t)(((v) == 0x8000u) ? 0x8000u : (((v) & 0x8000u) ? ((~(v)) & 0xFFFFu) : ((v) | 0x8000u))))
#if defined(IS_WRITER)
    noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(0)), 1);
    noc_semaphore_wait(sem1, 1u);
    noc_semaphore_set(sem1, 0u);
    invalidate_l1_cache();
#else
    noc_semaphore_wait(sem0, 1u);
    noc_semaphore_set(sem0, 0u);
    invalidate_l1_cache();
    const float lim_f = reinterpret_cast<volatile tt_l1_ptr float*>(buf_lim)[0];
    uint32_t n = (lim_f > 0.0f) ? static_cast<uint32_t>(lim_f) : 0u;
    if (n > wt * 32u) n = wt * 32u;
    uint32_t thr = 0u;
    if (n > topk) {
        volatile tt_l1_ptr uint32_t* hist = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_hist);
        for (uint32_t i = 0; i < 256u; ++i) hist[i] = 0u;
        for (uint32_t j = 0; j < n; ++j) hist[TKR_KEY(vals[j]) >> 8]++;
        uint32_t cum = 0u, b = 255u;
        while (cum + hist[b] < topk) { cum += hist[b]; --b; }
        const uint32_t need = topk - cum;
        for (uint32_t i = 0; i < 256u; ++i) hist[i] = 0u;
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t k = TKR_KEY(vals[j]);
            if ((k >> 8) == b) hist[k & 0xFFu]++;
        }
        uint32_t c2 = 0u, lo = 255u;
        while (c2 + hist[lo] < need) { c2 += hist[lo]; --lo; }
        thr = (b << 8) | lo;
    }
    meta[0] = n;
    meta[1] = thr;
    noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(1)), 1);
    noc_async_atomic_barrier();
#endif
    const uint32_t n_vis = meta[0];
    const uint32_t thr_v = meta[1];
    for (uint32_t t = t_start; t < wt; t += 2u) {
        const uint32_t j0 = t * 32u;
        for (uint32_t c = 0; c < 32u; ++c) {
            const uint32_t j = j0 + c;
            const uint32_t v = vals[j];
            vals[j] = (j < n_vis && TKR_KEY(v) >= thr_v) ? (uint16_t)0x0000u : (uint16_t)0xCE6Eu;
        }
        const uint64_t mn = mask_ac.get_noc_addr(t);
        const uint32_t s  = buf_vals + t * 64u;
        noc_async_write(s,       mn + r_off,        32u);
        noc_async_write(s + 32u, mn + 512u + r_off, 32u);
    }
    noc_async_write_barrier();
#undef TKR_KEY
#endif

#elif defined(MODE_FOLD_ADD_F32)
    // Fused fp32 row-0 fold + bf16 shared-expert add:
    // y_f32 [1,1,1,W] fp32 TILE (row 0) + sh_bf16 [1,1,1,W] bf16 TILE (row 0) -> dst [1,1,32,W/32] fp32 TILE (tc = W/1024).
    // RISCV_0 folds rows 0..15 (faces 0 & 1, bytes 0..2047); RISCV_1 folds rows 16..31 (faces 2 & 3, bytes 2048..4095).
    constexpr uint32_t PAGE32 = 4096;
    const uint32_t y_addr   = get_arg_val<uint32_t>(0);
    const uint32_t sh_addr  = get_arg_val<uint32_t>(1);
    const uint32_t dst_addr = get_arg_val<uint32_t>(2);
    const uint32_t tc       = get_arg_val<uint32_t>(3);
    const uint32_t nw       = get_arg_val<uint32_t>(4);
    const uint32_t cid      = get_arg_val<uint32_t>(5);

    constexpr auto y_args   = TensorAccessorArgs<0>();
    constexpr auto sh_args  = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto dst_args = TensorAccessorArgs<sh_args.next_compile_time_args_offset()>();
    const auto y_ac   = TensorAccessor(y_args, y_addr, PAGE32);
    const auto sh_ac  = TensorAccessor(sh_args, sh_addr, PAGE);
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE32);

#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0;
    constexpr uint32_t r_base = 0u;
#else
    constexpr uint32_t cb_id = 1;
    constexpr uint32_t r_base = 16u;
#endif
    cb_reserve_back(cb_id, 4);
    const uint32_t buf_out = get_write_ptr(cb_id);            // 2048 B (faces 0&1 or 2&3)
    const uint32_t buf_y   = buf_out + 2048u;                 // 16 * 128 B = 2048 B
    const uint32_t buf_sh  = buf_y + 2048u;                   // 16 * 64 B  = 1024 B

    for (uint32_t j = cid; j < tc; j += nw) {
        for (uint32_t k = 0; k < 16u; ++k) {
            const uint32_t flat_t = (r_base + k) * tc + j;
            const uint64_t yn = y_ac.get_noc_addr(flat_t);
            const uint64_t sn = sh_ac.get_noc_addr(flat_t);
            noc_async_read(yn,         buf_y + k * 128u,       64u);
            noc_async_read(yn + 1024u, buf_y + k * 128u + 64u, 64u);
            noc_async_read(sn,         buf_sh + k * 64u,       32u);
            noc_async_read(sn + 512u,  buf_sh + k * 64u + 32u, 32u);
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr float* out_f = reinterpret_cast<volatile tt_l1_ptr float*>(buf_out);
        for (uint32_t k = 0; k < 16u; ++k) {
            volatile tt_l1_ptr float* yp    = reinterpret_cast<volatile tt_l1_ptr float*>(buf_y + k * 128u);
            volatile tt_l1_ptr uint16_t* sp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_sh + k * 64u);
            for (uint32_t c = 0; c < 16u; ++c) {
                out_f[k * 16u + c]        = bf16_to_f32(sp[c]) + yp[c];
                out_f[256u + k * 16u + c] = bf16_to_f32(sp[16u + c]) + yp[16u + c];
            }
        }
        noc_async_write(buf_out, dst_ac.get_noc_addr(j) + (r_base ? 2048u : 0u), 2048u);
        noc_async_write_barrier();
    }

#elif defined(MODE_SUM8_UNFOLD)
    // Fused 8-chip sum + unfold + RNE bf16 cast across 64 workers (32 cores x 2 RISCs):
    // gathered [1,8,32,W/32] (fp32 TILE, or bf16 TILE if IN_BF16) -> dst [1,1,1,W] bf16 TILE (row 0, padding rows zero).
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t tc       = get_arg_val<uint32_t>(2);
    const uint32_t nw_cores = get_arg_val<uint32_t>(3);
    const uint32_t cid      = get_arg_val<uint32_t>(4);

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
#if defined(IN_BF16)
    const auto src_ac = TensorAccessor(src_args, src_addr, PAGE);
#else
    constexpr uint32_t PAGE32 = 4096;
    const auto src_ac = TensorAccessor(src_args, src_addr, PAGE32);
#endif
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE);

#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0;
    const uint32_t wid = cid;
#else
    constexpr uint32_t cb_id = 1;
    const uint32_t wid = nw_cores + cid;
#endif
    const uint32_t nw = nw_cores * 2u;
    cb_reserve_back(cb_id, 3);
    const uint32_t buf_out = get_write_ptr(cb_id);
    const uint32_t buf_in  = buf_out + PAGE;
    volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_out);
    for (uint32_t k = 0; k < 512u; ++k) z32[k] = 0;

    volatile tt_l1_ptr uint16_t* out16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_out);
    for (uint32_t i = wid; i < 32u * tc; i += nw) {
        const uint32_t r = i / tc, j = i - r * tc;
#if defined(IN_BF16)
        const uint32_t roff = (r < 16u ? 0u : 1024u) + (r & 15u) * 32u;
        for (uint32_t c = 0; c < 8u; ++c) {
            const uint64_t s0 = src_ac.get_noc_addr(c * tc + j) + roff;
            noc_async_read(s0,        buf_in + c * 64u,       32u);
            noc_async_read(s0 + 512u, buf_in + c * 64u + 32u, 32u);
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint16_t* in16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_in);
        for (uint32_t col = 0; col < 32u; ++col) {
            out16[(col < 16u) ? col : (256u + col - 16u)] = sum_bf16_strided(in16 + col, 32u, 8u);
        }
#else
        const uint32_t roff = (r < 16u ? 0u : 2048u) + (r & 15u) * 64u;
        for (uint32_t c = 0; c < 8u; ++c) {
            const uint64_t s0 = src_ac.get_noc_addr(c * tc + j) + roff;
            noc_async_read(s0,         buf_in + c * 128u,       64u);
            noc_async_read(s0 + 1024u, buf_in + c * 128u + 64u, 64u);
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* in_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_in);
        for (uint32_t col = 0; col < 32u; ++col) {
            out16[(col < 16u) ? col : (256u + col - 16u)] = sum_f32_strided_to_bf16(in_u + col, 32u, 8u);
        }
#endif
        const uint64_t dn = dst_ac.get_noc_addr(i);
        noc_async_write(buf_out,        dn,        32u);
        noc_async_write(buf_out + 512u, dn + 512u, 32u);
        noc_async_write_barrier();
    }

#elif defined(MODE_FOLD_ROWS)
    // Multi-row bf16 fold [1,1,s,W] -> [1,1,32,fc*32] (1 < s <= 8, nt = W/32, fc = ceil(s*nt/32)) across 32 workers.
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t nt       = get_arg_val<uint32_t>(2);
    const uint32_t s_rows   = get_arg_val<uint32_t>(3);
    const uint32_t fc       = get_arg_val<uint32_t>(4);
    const uint32_t nw_cores = get_arg_val<uint32_t>(5);
    const uint32_t cid      = get_arg_val<uint32_t>(6);

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src_ac = TensorAccessor(src_args, src_addr, PAGE);
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE);

#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0;
    const uint32_t wid = cid;
#else
    constexpr uint32_t cb_id = 1;
    const uint32_t wid = nw_cores + cid;
#endif
    const uint32_t nw = nw_cores * 2u;
    const uint32_t total_segs = s_rows * nt;
    cb_reserve_back(cb_id, 2);
    const uint32_t buf = get_write_ptr(cb_id);
    for (uint32_t j = wid; j < fc; j += nw) {
        if ((j + 1u) * 32u > total_segs) {
            volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
            for (uint32_t k = 0; k < 512u; ++k) z32[k] = 0;
        }
        for (uint32_t r = 0; r < 32u; ++r) {
            const uint32_t seg = j * 32u + r;
            if (seg >= total_segs) break;
            const uint32_t sr = seg / nt;
            const uint32_t t = seg - sr * nt;
            const uint64_t s0 = src_ac.get_noc_addr(t) + (sr < 16u ? 0u : 1024u) + (sr & 15u) * 32u;
            const uint32_t d = buf + (r < 16u ? 0u : 1024u) + (r & 15u) * 32u;
            noc_async_read(s0, d, 32u);
            noc_async_read(s0 + 512u, d + 512u, 32u);
        }
        noc_async_read_barrier();
        noc_async_write_page(j, dst_ac, buf);
        noc_async_write_barrier();
    }

#elif defined(MODE_SUM8_UNFOLD_ROWS)
    // Fused 8-chip fp32 sum + multi-row unfold [1,8,32,fc*32] bf16 -> [1,1,s,W] bf16 (1 < s <= 8) across 64 workers.
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t nt       = get_arg_val<uint32_t>(2);
    const uint32_t s_rows   = get_arg_val<uint32_t>(3);
    const uint32_t fc       = get_arg_val<uint32_t>(4);
    const uint32_t nw_cores = get_arg_val<uint32_t>(5);
    const uint32_t cid      = get_arg_val<uint32_t>(6);

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src_ac = TensorAccessor(src_args, src_addr, PAGE);
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE);

#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0;
    const uint32_t wid = cid;
#else
    constexpr uint32_t cb_id = 1;
    const uint32_t wid = nw_cores + cid;
#endif
    const uint32_t nw = nw_cores * 2u;
    cb_reserve_back(cb_id, 4);
    const uint32_t buf_out = get_write_ptr(cb_id);
    const uint32_t buf_in  = buf_out + PAGE;
    volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_out);
    for (uint32_t k = 0; k < 512u; ++k) z32[k] = 0;

    volatile tt_l1_ptr uint16_t* out16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_out);
    for (uint32_t t = wid; t < nt; t += nw) {
        for (uint32_t sr = 0; sr < s_rows; ++sr) {
            const uint32_t seg = sr * nt + t;
            const uint32_t j = seg >> 5, r = seg & 31u;
            const uint32_t roff = (r < 16u ? 0u : 1024u) + (r & 15u) * 32u;
            for (uint32_t c = 0; c < 8u; ++c) {
                const uint64_t s0 = src_ac.get_noc_addr(c * fc + j) + roff;
                const uint32_t in_off = buf_in + (sr * 8u + c) * 64u;
                noc_async_read(s0,        in_off,       32u);
                noc_async_read(s0 + 512u, in_off + 32u, 32u);
            }
        }
        noc_async_read_barrier();
        for (uint32_t sr = 0; sr < s_rows; ++sr) {
            const uint32_t dst_base = (sr < 16u ? 0u : 512u) + (sr & 15u) * 16u;
            volatile tt_l1_ptr uint16_t* in16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_in + sr * 512u);
            for (uint32_t col = 0; col < 32u; ++col) {
                out16[dst_base + (col < 16u ? col : (256u + col - 16u))] = sum_bf16_strided(in16 + col, 32u, 8u);
            }
        }
        const uint64_t dn = dst_ac.get_noc_addr(t);
        const uint32_t wb = s_rows * 32u;
        noc_async_write(buf_out,        dn,        wb);
        noc_async_write(buf_out + 512u, dn + 512u, wb);
        noc_async_write_barrier();
    }

#elif defined(MODE_TOPK_GATHER)
    // Long-context (W <= 65536) top-512 index selection + compressed KV gather across 16 cores (x=0..7, y=0..1) x 2 RISCs:
    //   1. All 32 workers read their slice of row-0 scores [1,1,1,W] bf16 TILE and send contiguous bf16 chunks to hub (0,0).
    //   2. Hub wid 0 selects exact min(n, topk) indices in ascending position order via 2-pass radix histogram + tie-break,
    //      and broadcasts (cnt, sel_idx[0..cnt-1]) to all 16 cores.
    //   3. Core cid (0..15 = column tile cid of D=512) gathers ckv[sel_idx[0..cnt-1]] into ckv_sel_out [1,1,512,512]
    //      (RISCV_0 writes row-tiles 0..7, RISCV_1 writes row-tiles 8..15; rows >= cnt are zeroed).
    const uint32_t sc_addr  = get_arg_val<uint32_t>(0);
    const uint32_t pos_addr = get_arg_val<uint32_t>(1);
    const uint32_t ckv_addr = get_arg_val<uint32_t>(2);
    const uint32_t out_addr = get_arg_val<uint32_t>(3);
    const uint32_t wt_sc    = get_arg_val<uint32_t>(4);   // <= 2048 (W <= 65536)
    const uint32_t slot     = get_arg_val<uint32_t>(5);
    const uint32_t topk     = get_arg_val<uint32_t>(6);
    const uint32_t cid      = get_arg_val<uint32_t>(7);   // 0..15
    const uint32_t hub_xy   = get_arg_val<uint32_t>(8);

    constexpr auto sc_args  = TensorAccessorArgs<0>();
    constexpr auto pos_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto ckv_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<ckv_args.next_compile_time_args_offset()>();
    const auto sc_ac  = TensorAccessor(sc_args, sc_addr, PAGE);
    const auto pos_ac = TensorAccessor(pos_args, pos_addr, PAGE);
    (void)sc_ac;
    const auto ckv_ac = TensorAccessor(ckv_args, ckv_addr, PAGE);
    const auto out_ac = TensorAccessor(out_args, out_addr, PAGE);

#if !defined(IS_WRITER)
    const uint32_t wid = cid;           // 0..15
    cb_reserve_back(0, 70);
    cb_reserve_back(1, 4);
    const uint32_t stage = get_write_ptr(1);
#else
    const uint32_t wid = 16u + cid;     // 16..31
    cb_reserve_back(2, 4);
    const uint32_t stage = get_write_ptr(2);
#endif
    const uint32_t base0    = get_write_ptr(0);
    const uint32_t buf_pos  = base0;
    const uint32_t buf_hist = base0 + PAGE;
    const uint32_t buf_sel  = base0 + 2u * PAGE;          // [0]=cnt, [4..515]=sel_idx (2080 B)
    const uint32_t buf_vals = base0 + 4u * PAGE;          // up to 65536 bf16 scores (131072 B = 64 pages)

    const uint32_t hx = hub_xy & 0xFFFFu, hy = hub_xy >> 16;
    const uint32_t chunk = (wt_sc + 31u) >> 5;            // <= 64 tiles/worker = 4096 B = 2 pages of `stage`
    const uint32_t t0 = wid * chunk;
    const uint32_t t1 = (t0 + chunk < wt_sc) ? (t0 + chunk) : ((t0 < wt_sc) ? wt_sc : t0);
    if (wid == 0u) {
        noc_async_read_page(0, pos_ac, buf_pos);
        for (uint32_t t = t0; t < t1; ++t) {
            const uint64_t sn = sc_ac.get_noc_addr(t);
            noc_async_read(sn,        buf_vals + t * 64u,       32u);
            noc_async_read(sn + 512u, buf_vals + t * 64u + 32u, 32u);
        }
        noc_async_read_barrier();
    } else {
        for (uint32_t t = t0; t < t1; ++t) {
            const uint64_t sn = sc_ac.get_noc_addr(t);
            const uint32_t d = stage + (t - t0) * 64u;
            noc_async_read(sn,        d,       32u);
            noc_async_read(sn + 512u, d + 32u, 32u);
        }
        noc_async_read_barrier();
        if (t1 > t0) {
            noc_async_write(stage, get_noc_addr(hx, hy, buf_vals + t0 * 64u), (t1 - t0) * 64u);
            noc_async_write_barrier();
        }
        noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(0)), 1);
        noc_async_atomic_barrier();
    }

    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* sem2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));

    if (wid == 0u) {
        noc_semaphore_wait(sem0, 31u);
        noc_semaphore_set(sem0, 0);
        invalidate_l1_cache();
        volatile tt_l1_ptr uint16_t* pos16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_pos);
        volatile tt_l1_ptr uint32_t* hist  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_hist);
        volatile tt_l1_ptr uint16_t* vals  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_vals);
        volatile tt_l1_ptr uint32_t* sel32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_sel);
        uint32_t n = read_pos24(pos16, slot);
        if (n > wt_sc * 32u) n = wt_sc * 32u;
#define TK_KEY(v) ((uint32_t)(((v) == 0x8000u) ? 0x8000u : (((v) & 0x8000u) ? ((~(v)) & 0xFFFFu) : ((v) | 0x8000u))))
        uint32_t cnt = 0;
        if (n <= topk) {
            for (uint32_t j = 0; j < n; ++j) sel32[4u + cnt++] = j;
        } else {
            for (uint32_t i = 0; i < 256u; ++i) hist[i] = 0;
            for (uint32_t j = 0; j < n; ++j) hist[TK_KEY(vals[j]) >> 8]++;
            uint32_t cum = 0, b = 255;
            while (cum + hist[b] < topk) { cum += hist[b]; --b; }
            const uint32_t need = topk - cum;
            for (uint32_t i = 0; i < 256u; ++i) hist[i] = 0;
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t k = TK_KEY(vals[j]);
                if ((k >> 8) == b) hist[k & 0xFFu]++;
            }
            uint32_t c2 = 0, lo = 255;
            while (c2 + hist[lo] < need) { c2 += hist[lo]; --lo; }
            const uint32_t thr = (b << 8) | lo;
            uint32_t gt_cnt = 0;
            for (uint32_t j = 0; j < n; ++j) {
                if (TK_KEY(vals[j]) > thr) gt_cnt++;
            }
            uint32_t eq_rem = topk - gt_cnt;
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t k = TK_KEY(vals[j]);
                if (k > thr) {
                    sel32[4u + cnt++] = j;
                } else if (k == thr && eq_rem > 0) {
                    sel32[4u + cnt++] = j;
                    eq_rem--;
                }
            }
        }
#undef TK_KEY
        sel32[0] = cnt;
        for (uint32_t j = 1; j < 16u; ++j) {
            const uint32_t pxy = get_arg_val<uint32_t>(8u + j);
            noc_async_write(buf_sel, get_noc_addr(pxy & 0xFFFFu, pxy >> 16, buf_sel), 2080u);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(2)), 1);
        for (uint32_t j = 1; j < 16u; ++j) {
            const uint32_t pxy = get_arg_val<uint32_t>(8u + j);
            noc_semaphore_inc(get_noc_addr(pxy & 0xFFFFu, pxy >> 16, get_semaphore(1)), 1);
            noc_semaphore_inc(get_noc_addr(pxy & 0xFFFFu, pxy >> 16, get_semaphore(2)), 1);
        }
        noc_async_atomic_barrier();
    } else {
#if !defined(IS_WRITER)
        noc_semaphore_wait(sem1, 1u);
        noc_semaphore_set(sem1, 0);
        invalidate_l1_cache();
#else
        noc_semaphore_wait(sem2, 1u);
        noc_semaphore_set(sem2, 0);
        invalidate_l1_cache();
#endif
    }

    volatile tt_l1_ptr uint32_t* sel32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_sel);
    const uint32_t cnt = sel32[0];
    const uint32_t tr_tiles = (topk + 31u) >> 5;          // 16 row-tiles for topk=512
#if !defined(IS_WRITER)
    const uint32_t tr_start = 0u, tr_end = tr_tiles >> 1;
#else
    const uint32_t tr_start = tr_tiles >> 1, tr_end = tr_tiles;
#endif
    bool zeroed = false;
    for (uint32_t tr = tr_start; tr < tr_end; ++tr) {
        if (tr * 32u >= cnt) {
            if (!zeroed) {
                volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
                for (uint32_t i = 0; i < 512u; ++i) z32[i] = 0;
                zeroed = true;
            }
            noc_async_write_page(tr * 16u + cid, out_ac, stage);
            noc_async_write_barrier();
            continue;
        }
        for (uint32_t r = 0; r < 32u; ++r) {
            const uint32_t g = tr * 32u + r;
            const uint32_t d = stage + (r < 16u ? 0u : 1024u) + (r & 15u) * 32u;
            if (g < cnt) {
                const uint32_t sr = sel32[4u + g];
                const uint32_t sp = (sr >> 5) * 16u + cid;
                const uint32_t so = ((sr & 31u) < 16u ? 0u : 1024u) + (sr & 15u) * 32u;
                const uint64_t sn = ckv_ac.get_noc_addr(sp) + so;
                noc_async_read(sn,        d,        32u);
                noc_async_read(sn + 512u, d + 512u, 32u);
            } else {
                volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d);
                volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d + 512u);
                for (uint32_t i = 0; i < 8u; ++i) { d0[i] = 0; d1[i] = 0; }
            }
        }
        noc_async_read_barrier();
        noc_async_write_page(tr * 16u + cid, out_ac, stage);
        noc_async_write_barrier();
    }

#elif defined(MODE_COPY_TILES)
    // Fast 64-worker in-place page range copy: dst[dst_off + p] = src[p] for p in 0..n_pages-1.
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t dst_off  = get_arg_val<uint32_t>(2);
    const uint32_t n_pages  = get_arg_val<uint32_t>(3);
    const uint32_t cid      = get_arg_val<uint32_t>(4);   // 0..31

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src_ac = TensorAccessor(src_args, src_addr, PAGE);
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE);

#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0;
    const uint32_t wid = cid;
#else
    constexpr uint32_t cb_id = 1;
    const uint32_t wid = 32u + cid;
#endif
    cb_reserve_back(cb_id, 9);
    const uint32_t buf = get_write_ptr(cb_id);
    for (uint32_t base = wid * 8u; base < n_pages; base += 64u * 8u) {
        const uint32_t cnt = (base + 8u <= n_pages) ? 8u : (n_pages - base);
        for (uint32_t k = 0; k < cnt; ++k) {
            noc_async_read_page(base + k, src_ac, buf + k * PAGE);
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < cnt; ++k) {
            noc_async_write_page(dst_off + base + k, dst_ac, buf + k * PAGE);
        }
        noc_async_write_barrier();
    }
#elif defined(MODE_POOL2_ROWS)
    // Softmax-gated ratio=2 pooling across 16 cores (1 core x 2 RISCs per col-tile, 1 <= n <= 4):
    // kv [1,1,>=2*n,512] bf16 TILE, sc [1,1,>=2*n,512] bf16 TILE -> dst [1,1,n,512] bf16 TILE (pre-zeroed).
    const uint32_t kv_addr  = get_arg_val<uint32_t>(0);
    const uint32_t sc_addr  = get_arg_val<uint32_t>(1);
    const uint32_t dst_addr = get_arg_val<uint32_t>(2);
    const uint32_t n_pairs  = get_arg_val<uint32_t>(3);
    const uint32_t cid      = get_arg_val<uint32_t>(4);   // 0..15

    constexpr auto kv_args  = TensorAccessorArgs<0>();
    constexpr auto sc_args  = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto dst_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    const auto kv_ac  = TensorAccessor(kv_args, kv_addr, PAGE);
    const auto sc_ac  = TensorAccessor(sc_args, sc_addr, PAGE);
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE);

#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0;
    constexpr uint32_t face_off = 0u;
#else
    constexpr uint32_t cb_id = 1;
    constexpr uint32_t face_off = 512u;
#endif
    cb_reserve_back(cb_id, 2);
    const uint32_t buf_kv  = get_write_ptr(cb_id);
    const uint32_t buf_sc  = buf_kv + 512u;
    const uint32_t buf_out = buf_kv + 1024u;
    const uint32_t in_bytes = (2u * n_pairs) * 32u;
    noc_async_read(kv_ac.get_noc_addr(cid) + face_off, buf_kv, in_bytes);
    noc_async_read(sc_ac.get_noc_addr(cid) + face_off, buf_sc, in_bytes);
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* kv16  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_kv);
    volatile tt_l1_ptr uint16_t* sc16  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_sc);
    volatile tt_l1_ptr uint16_t* out16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_out);
    for (uint32_t g = 0; g < n_pairs; ++g) {
        const uint32_t r0 = (2u * g) * 16u;
        const uint32_t r1 = r0 + 16u;
        const uint32_t rd = g * 16u;
        for (uint32_t c = 0; c < 16u; ++c) {
            const float s0 = bf16_to_f32(sc16[r0 + c]);
            const float s1 = bf16_to_f32(sc16[r1 + c]);
            const float diff = (s0 >= s1) ? (s1 - s0) : (s0 - s1);
            const uint32_t e_lo = (diff <= -20.0f) ? 0u : exp_neg_q20(static_cast<int32_t>(diff * 1048576.0f));
            const float denom = static_cast<float>(1048576u + e_lo);
            const float p_hi = 1048576.0f / denom;
            const float p_lo = static_cast<float>(e_lo) / denom;
            const float w0 = bf16_to_f32(f32_to_bf16((s0 >= s1) ? p_hi : p_lo));
            const float w1 = bf16_to_f32(f32_to_bf16((s0 >= s1) ? p_lo : p_hi));
            const float v0 = bf16_to_f32(f32_to_bf16(bf16_to_f32(kv16[r0 + c]) * w0));
            const float v1 = bf16_to_f32(f32_to_bf16(bf16_to_f32(kv16[r1 + c]) * w1));
            out16[rd + c] = f32_to_bf16(v0 + v1);
        }
    }
    noc_async_write(buf_out, dst_ac.get_noc_addr(cid) + face_off, n_pairs * 32u);
    noc_async_write_barrier();

#elif defined(MODE_IDX_SCORE_SUM4)
    // Fused CSA index score head-sum across 64 workers (32 cores x 2 RISCs, 1 <= s_rows <= 8):
    // raw [1,4,s_rows,n_c] bf16 TILE, wt_raw [1,1,s_rows,4] bf16 TILE -> dst [1,1,s_rows,n_c] bf16 TILE (pre-zeroed).
    const uint32_t raw_addr = get_arg_val<uint32_t>(0);
    const uint32_t wt_addr  = get_arg_val<uint32_t>(1);
    const uint32_t dst_addr = get_arg_val<uint32_t>(2);
    const uint32_t wt_nc    = get_arg_val<uint32_t>(3);
    const uint32_t s_rows   = get_arg_val<uint32_t>(4);
    const uint32_t cid      = get_arg_val<uint32_t>(5);   // 0..31

    constexpr auto raw_args = TensorAccessorArgs<0>();
    constexpr auto wt_args  = TensorAccessorArgs<raw_args.next_compile_time_args_offset()>();
    constexpr auto dst_args = TensorAccessorArgs<wt_args.next_compile_time_args_offset()>();
    const auto raw_ac = TensorAccessor(raw_args, raw_addr, PAGE);
    const auto wt_ac  = TensorAccessor(wt_args, wt_addr, PAGE);
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE);

#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0;
    const uint32_t wid = cid;
#else
    constexpr uint32_t cb_id = 1;
    const uint32_t wid = 64u + cid;
#endif
    cb_reserve_back(cb_id, 4);
    const uint32_t buf_wt  = get_write_ptr(cb_id);        // 256 B
    const uint32_t buf_out = buf_wt + 512u;               // 512 B (2 faces * s_rows * 32 B)
    const uint32_t buf_raw = buf_wt + PAGE;               // 4 heads * 512 B = 2048 B
    const uint32_t r_bytes = s_rows * 32u;

    noc_async_read(wt_ac.get_noc_addr(0), buf_wt, r_bytes);
    noc_async_read_barrier();

    uint16_t wt_b[8][4];
    volatile tt_l1_ptr uint16_t* wt16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_wt);
    for (uint32_t r = 0; r < s_rows; ++r) {
        for (uint32_t h = 0; h < 4u; ++h) {
            wt_b[r][h] = bf16_mul_bf16_int(wt16[r * 16u + h], 0x3C80u); // 0.015625f == 2^-6 == 0x3C80
        }
    }

    volatile tt_l1_ptr uint16_t* out16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_out);
    for (uint32_t t = wid; t < wt_nc; t += 128u) {
        for (uint32_t h = 0; h < 4u; ++h) {
            const uint64_t rn = raw_ac.get_noc_addr(h * wt_nc + t);
            const uint32_t d  = buf_raw + h * 512u;
            noc_async_read(rn,        d,        r_bytes);
            noc_async_read(rn + 512u, d + 256u, r_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t f = 0; f < 2u; ++f) {
            for (uint32_t r = 0; r < s_rows; ++r) {
                volatile tt_l1_ptr uint16_t* op = out16 + f * 128u + r * 16u;
                const uint32_t off16 = f * 128u + r * 16u;
                const uint16_t w0 = wt_b[r][0], w1 = wt_b[r][1], w2 = wt_b[r][2], w3 = wt_b[r][3];
                volatile tt_l1_ptr uint16_t* r0p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_raw) + off16;
                volatile tt_l1_ptr uint16_t* r1p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_raw + 512u) + off16;
                volatile tt_l1_ptr uint16_t* r2p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_raw + 1024u) + off16;
                volatile tt_l1_ptr uint16_t* r3p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_raw + 1536u) + off16;
                for (uint32_t c = 0; c < 16u; ++c) {
                    const uint16_t b0 = r0p[c], b1 = r1p[c], b2 = r2p[c], b3 = r3p[c];
                    const uint16_t p0 = ((b0 & 0x8000u) == 0u && (b0 & 0x7FFFu) != 0u) ? bf16_mul_bf16_int(b0, w0) : 0u;
                    const uint16_t p1 = ((b1 & 0x8000u) == 0u && (b1 & 0x7FFFu) != 0u) ? bf16_mul_bf16_int(b1, w1) : 0u;
                    const uint16_t p2 = ((b2 & 0x8000u) == 0u && (b2 & 0x7FFFu) != 0u) ? bf16_mul_bf16_int(b2, w2) : 0u;
                    const uint16_t p3 = ((b3 & 0x8000u) == 0u && (b3 & 0x7FFFu) != 0u) ? bf16_mul_bf16_int(b3, w3) : 0u;
                    op[c] = sum4_bf16_vals(p0, p1, p2, p3);
                }
            }
        }
        const uint64_t dn = dst_ac.get_noc_addr(t);
        noc_async_write(buf_out,        dn,        r_bytes);
        noc_async_write(buf_out + 256u, dn + 512u, r_bytes);
        noc_async_write_barrier();
    }

#elif defined(MODE_SUM_B1_ROWS)
    // Fast dim=1 partial tile reduction:
    // src [1, groups*per_group, s_rows, W] fp32 TILE -> dst [1, groups, s_rows, W] (bf16 TILE if OUT_BF16 else fp32 TILE, pre-zeroed).
    constexpr uint32_t PAGE32 = 4096;
    const uint32_t src_addr  = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr  = get_arg_val<uint32_t>(1);
    const uint32_t per_group = get_arg_val<uint32_t>(2);
    const uint32_t wt        = get_arg_val<uint32_t>(3);
    const uint32_t s_rows    = get_arg_val<uint32_t>(4);
    const uint32_t n_out     = get_arg_val<uint32_t>(5);
    const uint32_t tid_arg   = get_arg_val<uint32_t>(6);

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src_ac = TensorAccessor(src_args, src_addr, PAGE32);
#if defined(OUT_BF16)
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE);
#else
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE32);
#endif

#if defined(SPLIT_ROW_FACE)
    if (tid_arg < n_out * s_rows) {
        const uint32_t oid = tid_arg / s_rows;
        const uint32_t r0  = tid_arg - oid * s_rows;
        const uint32_t g   = oid / wt;
        const uint32_t ct  = oid - g * wt;
#if !defined(IS_WRITER)
        constexpr uint32_t cb_id = 0;
        const uint32_t src_off   = r0 * 64u;
        const uint32_t dst_off16 = r0 * 32u;
#else
        constexpr uint32_t cb_id = 1;
        const uint32_t src_off   = 1024u + r0 * 64u;
        const uint32_t dst_off16 = 512u + r0 * 32u;
#endif
        cb_reserve_back(cb_id, 9);
        const uint32_t buf_out = get_write_ptr(cb_id);
        const uint32_t buf_in  = buf_out + PAGE;
        for (uint32_t p = 0; p < per_group; ++p) {
            const uint64_t sn = src_ac.get_noc_addr((g * per_group + p) * wt + ct);
            noc_async_read(sn + src_off, buf_in + p * 64u, 64u);
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* in_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_in);
#if defined(OUT_BF16)
        volatile tt_l1_ptr uint16_t* out16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_out);
        for (uint32_t e = 0; e < 16u; ++e) {
            out16[e] = sum_f32_strided_to_bf16(in_u + e, 16u, per_group);
        }
        noc_async_write(buf_out, dst_ac.get_noc_addr(oid) + dst_off16, 32u);
#else
        volatile tt_l1_ptr uint32_t* out_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_out);
        for (uint32_t e = 0; e < 16u; ++e) {
            out_u[e] = sum_f32_strided_to_bits(in_u + e, 16u, per_group);
        }
        noc_async_write(buf_out, dst_ac.get_noc_addr(oid) + src_off, 64u);
#endif
        noc_async_write_barrier();
    }
#else
#if defined(SPLIT_ROW_PAIR)
    const uint32_t n_rp    = (s_rows + 1u) >> 1;
    const uint32_t n_tasks = n_out * n_rp;
#else
    const uint32_t n_tasks = n_out;
#endif
    if (tid_arg < n_tasks) {
#if defined(SPLIT_ROW_PAIR)
        const uint32_t oid = tid_arg / n_rp;
        const uint32_t rp  = tid_arg - oid * n_rp;
#if !defined(IS_WRITER)
        constexpr uint32_t cb_id = 0;
        const uint32_t r0 = 2u * rp;
#else
        constexpr uint32_t cb_id = 1;
        const uint32_t r0 = 2u * rp + 1u;
#endif
        const uint32_t r1 = (r0 < s_rows) ? (r0 + 1u) : r0;
#else
        const uint32_t oid   = tid_arg;
        const uint32_t r_mid = (s_rows + 1u) >> 1;
#if !defined(IS_WRITER)
        constexpr uint32_t cb_id = 0;
        const uint32_t r0 = 0u, r1 = r_mid;
#else
        constexpr uint32_t cb_id = 1;
        const uint32_t r0 = r_mid, r1 = s_rows;
#endif
#endif
        if (r0 < r1) {
            const uint32_t nr = r1 - r0;
            const uint32_t f_bytes = nr * 64u;
            const uint32_t roff32  = r0 * 64u;
            cb_reserve_back(cb_id, 9);
            const uint32_t buf_out = get_write_ptr(cb_id);
            const uint32_t buf_in  = buf_out + PAGE;
            const uint32_t g  = oid / wt;
            const uint32_t ct = oid - g * wt;
            for (uint32_t p = 0; p < per_group; ++p) {
                const uint64_t sn = src_ac.get_noc_addr((g * per_group + p) * wt + ct);
                const uint32_t d  = buf_in + p * (2u * f_bytes);
                noc_async_read(sn + roff32,         d,           f_bytes);
                noc_async_read(sn + 1024u + roff32, d + f_bytes, f_bytes);
            }
            noc_async_read_barrier();
            const uint32_t stride_f = (2u * f_bytes) >> 2;
            const uint32_t elems_f  = nr * 32u;
            volatile tt_l1_ptr uint32_t* in_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_in);
#if defined(OUT_BF16)
            volatile tt_l1_ptr uint16_t* out16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_out);
            for (uint32_t e = 0; e < elems_f; ++e) {
                out16[e] = sum_f32_strided_to_bf16(in_u + e, stride_f, per_group);
            }
            const uint32_t out_fb = nr * 32u;
            const uint64_t dn = dst_ac.get_noc_addr(oid);
            noc_async_write(buf_out,          dn + r0 * 32u,        out_fb);
            noc_async_write(buf_out + out_fb, dn + 512u + r0 * 32u, out_fb);
#else
            volatile tt_l1_ptr uint32_t* out_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_out);
            for (uint32_t e = 0; e < elems_f; ++e) {
                out_u[e] = sum_f32_strided_to_bits(in_u + e, stride_f, per_group);
            }
            const uint64_t dn = dst_ac.get_noc_addr(oid);
            noc_async_write(buf_out,           dn + roff32,         f_bytes);
            noc_async_write(buf_out + f_bytes, dn + 1024u + roff32, f_bytes);
#endif
            noc_async_write_barrier();
        }
    }
#endif

#elif defined(MODE_SWIGLU_SUM4_ROWS)
    // Fused shared-expert K-split sum + clamp + SwiGLU:
    // p4 [1, 4, s_rows, 576] fp32 TILE -> dst [1, 1, s_rows, 288] bf16 TILE (pre-zeroed).
    constexpr uint32_t PAGE32 = 4096;
    const uint32_t p4_addr  = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t s_rows   = get_arg_val<uint32_t>(2);
    const uint32_t cid      = get_arg_val<uint32_t>(3);

    constexpr auto p4_args  = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<p4_args.next_compile_time_args_offset()>();
    const auto p4_ac  = TensorAccessor(p4_args, p4_addr, PAGE32);
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE);

#if defined(SPLIT_ROW_FACE)
    if (cid < 9u * s_rows) {
        const uint32_t tile_id = cid / s_rows;
        const uint32_t r0      = cid - tile_id * s_rows;
#if !defined(IS_WRITER)
        constexpr uint32_t cb_id = 0;
        const uint32_t src_off = r0 * 64u;
        const uint32_t dst_off = r0 * 32u;
#else
        constexpr uint32_t cb_id = 1;
        const uint32_t src_off = 1024u + r0 * 64u;
        const uint32_t dst_off = 512u + r0 * 32u;
#endif
        cb_reserve_back(cb_id, 6);
        const uint32_t buf_out = get_write_ptr(cb_id);
        const uint32_t buf_g   = buf_out + PAGE;
        const uint32_t buf_u   = buf_g + 2u * PAGE;
        for (uint32_t p = 0; p < 4u; ++p) {
            noc_async_read(p4_ac.get_noc_addr(p * 18u + tile_id) + src_off,      buf_g + p * 64u, 64u);
            noc_async_read(p4_ac.get_noc_addr(p * 18u + 9u + tile_id) + src_off, buf_u + p * 64u, 64u);
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* gu     = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_g);
        volatile tt_l1_ptr uint32_t* uu     = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_u);
        volatile tt_l1_ptr uint16_t* out16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_out);
        for (uint32_t e = 0; e < 16u; ++e) {
            uint16_t gb = sum_f32_strided_to_bf16(gu + e, 16u, 4u);
            uint16_t ub = sum_f32_strided_to_bf16(uu + e, 16u, 4u);
            if ((gb & 0x8000u) == 0u && gb > 0x4120u) gb = 0x4120u;
            if ((ub & 0x7FFFu) > 0x4120u) ub = (uint16_t)((ub & 0x8000u) | 0x4120u);
            const uint32_t gm15 = gb & 0x7FFFu;
            uint16_t sg = 0u;
            if (gm15 != 0u && !((gb & 0x8000u) != 0u && gm15 >= 0x41A0u)) {
                const uint32_t ge = (gm15 >> 7) & 0xFFu;
                const uint32_t gm = (gm15 & 0x7Fu) | 0x80u;
                const uint32_t abs_q20 = (ge >= 114u) ? (gm << (ge - 114u)) : ((ge >= 101u) ? (gm >> (114u - ge)) : 0u);
                const uint32_t ex = exp_neg_q20(-static_cast<int32_t>(abs_q20));
                const uint32_t r20 = static_cast<uint32_t>(rc_recip40(1048576u + ex));
                const uint32_t sq20 = ((gb & 0x8000u) == 0u) ? r20 : (1048576u - r20);
                sg = bf16_mul_u20_to_bf16(gb, sq20);
            }
            out16[e] = bf16_mul_bf16_int(sg, ub);
        }
        noc_async_write(buf_out, dst_ac.get_noc_addr(tile_id) + dst_off, 32u);
        noc_async_write_barrier();
    }
#else
    if (cid < 9u) {
        const uint32_t r_mid = (s_rows + 1u) >> 1;
#if !defined(IS_WRITER)
        constexpr uint32_t cb_id = 0;
        const uint32_t r0 = 0u, r1 = r_mid;
#else
        constexpr uint32_t cb_id = 1;
        const uint32_t r0 = r_mid, r1 = s_rows;
#endif
        if (r0 < r1) {
            const uint32_t nr      = r1 - r0;
            const uint32_t f_bytes = nr * 64u;
            const uint32_t roff32  = r0 * 64u;
            cb_reserve_back(cb_id, 6);
            const uint32_t buf_out = get_write_ptr(cb_id);
            const uint32_t buf_g   = buf_out + PAGE;
            const uint32_t buf_u   = buf_g + 2u * PAGE;
            for (uint32_t p = 0; p < 4u; ++p) {
                const uint64_t gn = p4_ac.get_noc_addr(p * 18u + cid);
                const uint64_t un = p4_ac.get_noc_addr(p * 18u + 9u + cid);
                const uint32_t dg = buf_g + p * (2u * f_bytes);
                const uint32_t du = buf_u + p * (2u * f_bytes);
                noc_async_read(gn + roff32,         dg,           f_bytes);
                noc_async_read(gn + 1024u + roff32, dg + f_bytes, f_bytes);
                noc_async_read(un + roff32,         du,           f_bytes);
                noc_async_read(un + 1024u + roff32, du + f_bytes, f_bytes);
            }
            noc_async_read_barrier();
            const uint32_t stride_f = (2u * f_bytes) >> 2;
            const uint32_t elems_f  = nr * 32u;
            volatile tt_l1_ptr uint32_t* gu     = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_g);
            volatile tt_l1_ptr uint32_t* uu     = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_u);
            volatile tt_l1_ptr uint16_t* out16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_out);
            for (uint32_t e = 0; e < elems_f; ++e) {
                uint16_t gb = sum_f32_strided_to_bf16(gu + e, stride_f, 4u);
                uint16_t ub = sum_f32_strided_to_bf16(uu + e, stride_f, 4u);
                if ((gb & 0x8000u) == 0u && gb > 0x4120u) gb = 0x4120u;
                if ((ub & 0x7FFFu) > 0x4120u) ub = (uint16_t)((ub & 0x8000u) | 0x4120u);
                const uint32_t gm15 = gb & 0x7FFFu;
                uint16_t sg = 0u;
                if (gm15 != 0u && !((gb & 0x8000u) != 0u && gm15 >= 0x41A0u)) {
                    const uint32_t ge = (gm15 >> 7) & 0xFFu;
                    const uint32_t gm = (gm15 & 0x7Fu) | 0x80u;
                    const uint32_t abs_q20 = (ge >= 114u) ? (gm << (ge - 114u)) : ((ge >= 101u) ? (gm >> (114u - ge)) : 0u);
                    const uint32_t ex = exp_neg_q20(-static_cast<int32_t>(abs_q20));
                    const uint32_t r20 = static_cast<uint32_t>(rc_recip40(1048576u + ex));
                    const uint32_t sq20 = ((gb & 0x8000u) == 0u) ? r20 : (1048576u - r20);
                    sg = bf16_mul_u20_to_bf16(gb, sq20);
                }
                out16[e] = bf16_mul_bf16_int(sg, ub);
            }
            const uint32_t out_fb = nr * 32u;
            const uint64_t dn = dst_ac.get_noc_addr(cid);
            noc_async_write(buf_out,          dn + r0 * 32u,        out_fb);
            noc_async_write(buf_out + out_fb, dn + 512u + r0 * 32u, out_fb);
            noc_async_write_barrier();
        }
    }
#endif

#elif defined(MODE_FOLD_ADD6_F32)
    // Fused 6-row shared-expert fold + fp32 MX expert add across 64 cores (cid 0..63) x 2 RISCs (128 workers):
    // moe_fold32 [1,1,32,1024] fp32 TILE + sh_bf16 [1,1,6,5120] bf16 TILE -> dst_fold32 [1,1,32,1024] fp32 TILE.
    constexpr uint32_t PAGE32 = 4096;
    const uint32_t moe_addr = get_arg_val<uint32_t>(0);
    const uint32_t sh_addr  = get_arg_val<uint32_t>(1);
    const uint32_t dst_addr = get_arg_val<uint32_t>(2);
    const uint32_t cid      = get_arg_val<uint32_t>(3);   // 0..63

    constexpr auto moe_args = TensorAccessorArgs<0>();
    constexpr auto sh_args  = TensorAccessorArgs<moe_args.next_compile_time_args_offset()>();
    constexpr auto dst_args = TensorAccessorArgs<sh_args.next_compile_time_args_offset()>();
    const auto moe_ac = TensorAccessor(moe_args, moe_addr, PAGE32);
    const auto sh_ac  = TensorAccessor(sh_args, sh_addr, PAGE);
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE32);

    const uint32_t tile_id = cid >> 1;
    const uint32_t half    = cid & 1u;
#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0;
    constexpr uint32_t sub   = 0u;
#else
    constexpr uint32_t cb_id = 1;
    constexpr uint32_t sub   = 1u;
#endif
    const uint32_t rd0      = half * 16u + sub * 8u;
    const uint32_t moe_off0 = half * 2048u + sub * 512u;
    const uint32_t moe_off1 = moe_off0 + 1024u;
    const uint32_t g0       = rd0 / 6u;
    const uint32_t rd_end   = (rd0 + 8u <= 30u) ? (rd0 + 8u) : 30u;
    const uint32_t g1       = (rd_end - 1u) / 6u;

    cb_reserve_back(cb_id, 2);
    const uint32_t buf_moe = get_write_ptr(cb_id);        // 1024 B (2 x 512 B)
    const uint32_t buf_sh  = buf_moe + 1024u;             // <= 2 * 384 B = 768 B

    const uint64_t mn = moe_ac.get_noc_addr(tile_id);
    noc_async_read(mn + moe_off0, buf_moe,        512u);
    noc_async_read(mn + moe_off1, buf_moe + 512u, 512u);
    for (uint32_t g = g0; g <= g1; ++g) {
        const uint64_t sn = sh_ac.get_noc_addr(tile_id * 5u + g);
        const uint32_t d  = buf_sh + (g - g0) * 384u;
        noc_async_read(sn,        d,        192u);
        noc_async_read(sn + 512u, d + 192u, 192u);
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* moe_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_moe);
    volatile tt_l1_ptr uint16_t* sh16  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_sh);
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t rd = rd0 + k;
        volatile tt_l1_ptr uint32_t* mp0 = moe_u + k * 16u;
        volatile tt_l1_ptr uint32_t* mp1 = moe_u + 128u + k * 16u;
        if (rd < 30u) {
            const uint32_t g = rd / 6u;
            const uint32_t r = rd - g * 6u;
            volatile tt_l1_ptr uint16_t* sp0 = sh16 + (g - g0) * 192u + r * 16u;
            volatile tt_l1_ptr uint16_t* sp1 = sp0 + 96u;
            for (uint32_t c = 0; c < 16u; ++c) {
                mp0[c] = f32_add_bf16_bits(mp0[c], sp0[c]);
                mp1[c] = f32_add_bf16_bits(mp1[c], sp1[c]);
            }
        } else {
            for (uint32_t c = 0; c < 16u; ++c) {
                mp0[c] = 0u;
                mp1[c] = 0u;
            }
        }
    }
    const uint64_t dn = dst_ac.get_noc_addr(tile_id);
    noc_async_write(buf_moe,        dn + moe_off0, 512u);
    noc_async_write(buf_moe + 512u, dn + moe_off1, 512u);
    noc_async_write_barrier();

#elif defined(MODE_SUM8_UNFOLD6)
    // Fused 8-chip sum + 6-row unfold across 64 cores (cid 0..63) x 2 RISCs (128 workers):
    // gathered [1,8,32,1024] (bf16 TILE if IN_BF16 else fp32 TILE) -> dst [1,1,6,5120] bf16 TILE.
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t cid      = get_arg_val<uint32_t>(2);   // 0..63

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
#if defined(IN_BF16)
    constexpr uint32_t ROW_B = 32u;
    const auto src_ac = TensorAccessor(src_args, src_addr, PAGE);
#else
    constexpr uint32_t PAGE32 = 4096;
    constexpr uint32_t ROW_B  = 64u;
    const auto src_ac = TensorAccessor(src_args, src_addr, PAGE32);
#endif
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE);

    const uint32_t tile_id = cid >> 1;
    const uint32_t half    = cid & 1u;

#if !defined(IS_WRITER)
    cb_reserve_back(0, 8);
    const uint32_t buf_out = get_write_ptr(0);
    const uint32_t buf_in  = buf_out + PAGE;
    volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_out);
    for (uint32_t i = 0; i < 512u; ++i) z32[i] = 0;

    for (uint32_t c = 0; c < 8u; ++c) {
        const uint64_t sn = src_ac.get_noc_addr(c * 32u + tile_id);
        const uint32_t d  = buf_in + c * (12u * ROW_B);
        if (half == 0u) {
#if defined(IN_BF16)
            noc_async_read(sn,        d,        192u);
            noc_async_read(sn + 512u, d + 192u, 192u);
#else
            noc_async_read(sn,         d,        384u);
            noc_async_read(sn + 1024u, d + 384u, 384u);
#endif
        } else {
#if defined(IN_BF16)
            noc_async_read(sn + 384u,  d,        128u);
            noc_async_read(sn + 1024u, d + 128u,  64u);
            noc_async_read(sn + 896u,  d + 192u, 128u);
            noc_async_read(sn + 1536u, d + 320u,  64u);
#else
            noc_async_read(sn + 768u,  d,        256u);
            noc_async_read(sn + 2048u, d + 256u, 128u);
            noc_async_read(sn + 1792u, d + 384u, 256u);
            noc_async_read(sn + 3072u, d + 640u, 128u);
#endif
        }
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* out16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_out);
#if defined(IN_BF16)
    volatile tt_l1_ptr uint16_t* in16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_in);
#else
    volatile tt_l1_ptr uint32_t* in32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_in);
#endif
    for (uint32_t r = 0; r < 6u; ++r) {
        const uint32_t f0  = r * 16u;
        const uint32_t f1  = 96u + f0;
        const uint32_t df0 = r * 16u;
        const uint32_t df1 = 256u + df0;
        for (uint32_t col = 0; col < 16u; ++col) {
#if defined(IN_BF16)
            out16[df0 + col] = sum_bf16_strided(in16 + f0 + col, 192u, 8u);
            out16[df1 + col] = sum_bf16_strided(in16 + f1 + col, 192u, 8u);
#else
            out16[df0 + col] = sum_f32_strided_to_bf16(in32 + f0 + col, 192u, 8u);
            out16[df1 + col] = sum_f32_strided_to_bf16(in32 + f1 + col, 192u, 8u);
#endif
        }
    }
    const uint32_t g_out = (half == 0u) ? 0u : 2u;
    noc_async_write_page(tile_id * 5u + g_out, dst_ac, buf_out);
    noc_async_write_barrier();
#else
    cb_reserve_back(1, 10);
    const uint32_t buf_out = get_write_ptr(1);
    const uint32_t buf_in  = buf_out + 2u * PAGE;
    volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_out);
    if (half == 0u) {
        for (uint32_t i = 0; i < 512u; ++i) z32[i] = 0;
        for (uint32_t c = 0; c < 8u; ++c) {
            const uint64_t sn = src_ac.get_noc_addr(c * 32u + tile_id);
            const uint32_t d  = buf_in + c * (12u * ROW_B);
#if defined(IN_BF16)
            noc_async_read(sn + 192u,        d,        192u);
            noc_async_read(sn + 512u + 192u, d + 192u, 192u);
#else
            noc_async_read(sn + 384u,         d,        384u);
            noc_async_read(sn + 1024u + 384u, d + 384u, 384u);
#endif
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint16_t* out16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_out);
#if defined(IN_BF16)
        volatile tt_l1_ptr uint16_t* in16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_in);
#else
        volatile tt_l1_ptr uint32_t* in32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_in);
#endif
        for (uint32_t r = 0; r < 6u; ++r) {
            const uint32_t f0  = r * 16u;
            const uint32_t f1  = 96u + f0;
            const uint32_t df0 = r * 16u;
            const uint32_t df1 = 256u + df0;
            for (uint32_t col = 0; col < 16u; ++col) {
#if defined(IN_BF16)
                out16[df0 + col] = sum_bf16_strided(in16 + f0 + col, 192u, 8u);
                out16[df1 + col] = sum_bf16_strided(in16 + f1 + col, 192u, 8u);
#else
                out16[df0 + col] = sum_f32_strided_to_bf16(in32 + f0 + col, 192u, 8u);
                out16[df1 + col] = sum_f32_strided_to_bf16(in32 + f1 + col, 192u, 8u);
#endif
            }
        }
        noc_async_write_page(tile_id * 5u + 1u, dst_ac, buf_out);
        noc_async_write_barrier();
    } else {
        for (uint32_t i = 0; i < 1024u; ++i) z32[i] = 0;
        for (uint32_t c = 0; c < 8u; ++c) {
            const uint64_t sn = src_ac.get_noc_addr(c * 32u + tile_id);
            const uint32_t d  = buf_in + c * (24u * ROW_B);
#if defined(IN_BF16)
            noc_async_read(sn + 1024u + 64u, d,        384u);
            noc_async_read(sn + 1536u + 64u, d + 384u, 384u);
#else
            noc_async_read(sn + 2048u + 128u, d,        768u);
            noc_async_read(sn + 3072u + 128u, d + 768u, 768u);
#endif
        }
        noc_async_read_barrier();
#if defined(IN_BF16)
        volatile tt_l1_ptr uint16_t* in16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_in);
#else
        volatile tt_l1_ptr uint32_t* in32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_in);
#endif
        for (uint32_t gi = 0; gi < 2u; ++gi) {
            const uint32_t cur_out = buf_out + gi * PAGE;
            volatile tt_l1_ptr uint16_t* out16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cur_out);
            for (uint32_t r = 0; r < 6u; ++r) {
                const uint32_t f0  = (gi * 6u + r) * 16u;
                const uint32_t f1  = 192u + f0;
                const uint32_t df0 = r * 16u;
                const uint32_t df1 = 256u + df0;
                for (uint32_t col = 0; col < 16u; ++col) {
#if defined(IN_BF16)
                    out16[df0 + col] = sum_bf16_strided(in16 + f0 + col, 384u, 8u);
                    out16[df1 + col] = sum_bf16_strided(in16 + f1 + col, 384u, 8u);
#else
                    out16[df0 + col] = sum_f32_strided_to_bf16(in32 + f0 + col, 384u, 8u);
                    out16[df1 + col] = sum_f32_strided_to_bf16(in32 + f1 + col, 384u, 8u);
#endif
                }
            }
            noc_async_write_page(tile_id * 5u + 3u + gi, dst_ac, cur_out);
        }
        noc_async_write_barrier();
    }
#endif

#elif defined(MODE_ATTN_SOFTMAX_ROWS)
    // Fused multi-row (1 <= s_rows <= 8) scale + causal/selection mask + sink + Q20 softmax in-place on sc [1,8,s_rows,k]
    // across 8 * s_rows cores (core (h, r) owns head h, query row r; RISCV_0 handles even tiles, RISCV_1 handles odd tiles).
    const uint32_t sc_addr   = get_arg_val<uint32_t>(0);
    const uint32_t sink_addr = get_arg_val<uint32_t>(1);
    const uint32_t wm_addr   = get_arg_val<uint32_t>(2);
    const uint32_t cm_addr   = get_arg_val<uint32_t>(3);
    const uint32_t kt        = get_arg_val<uint32_t>(4);   // 5 + wt_ckv (<= 1248)
    const uint32_t wt_ckv    = get_arg_val<uint32_t>(5);
    const uint32_t cm_off    = get_arg_val<uint32_t>(6);
    const uint32_t h         = get_arg_val<uint32_t>(7);   // 0..7
    const uint32_t row_r     = get_arg_val<uint32_t>(8);   // 0..s_rows-1
    const uint32_t self_xy   = get_arg_val<uint32_t>(9);

    constexpr auto sc_args   = TensorAccessorArgs<0>();
    constexpr auto sink_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto wm_args   = TensorAccessorArgs<sink_args.next_compile_time_args_offset()>();
    constexpr auto cm_args   = TensorAccessorArgs<wm_args.next_compile_time_args_offset()>();
    const auto sc_ac   = TensorAccessor(sc_args, sc_addr, PAGE);
    const auto sink_ac = TensorAccessor(sink_args, sink_addr, PAGE);
    const auto wm_ac   = TensorAccessor(wm_args, wm_addr, PAGE);
    const auto cm_ac   = TensorAccessor(cm_args, cm_addr, PAGE);

#if !defined(IS_WRITER)
    cb_reserve_back(0, 96);
    constexpr uint32_t t_start = 0u;
#else
    (void)sink_ac;
    constexpr uint32_t t_start = 1u;
#endif
    const uint32_t base0    = get_write_ptr(0);
    const uint32_t buf_sink = base0;
    const uint32_t buf_meta = base0 + PAGE;
    const uint32_t slot_sc  = base0 + (2u + t_start * 4u) * PAGE;     // 8 KB per RISC (128 tiles * 64 B)
    const uint32_t slot_msk = base0 + (10u + t_start * 4u) * PAGE;    // 8 KB per RISC
    const uint32_t buf_qv   = base0 + 18u * PAGE;                     // 78 pages = 39,936 int32_t (<= 1,248 tiles)
    const uint32_t sx = self_xy & 0xFFFFu, sy = self_xy >> 16;
    const uint32_t r_off = row_r * 32u;
    const uint32_t base_page = h * kt;
    constexpr int32_t OFFQ = static_cast<int32_t>(0x80000000u);

    volatile tt_l1_ptr int32_t* qv        = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buf_qv);
    volatile tt_l1_ptr int32_t* meta_i32  = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buf_meta);
    volatile tt_l1_ptr uint64_t* meta_u64 = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(buf_meta + 64u);
    volatile tt_l1_ptr uint32_t* sem0     = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem1     = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));

#if !defined(IS_WRITER)
    noc_async_read_page(h, sink_ac, buf_sink);
    noc_async_read_barrier();
    const int32_t sink_q = bf16_to_q20(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_sink)[0]);
    int32_t local_max = sink_q;
#else
    int32_t local_max = static_cast<int32_t>(0x80000001u);
#endif

    for (uint32_t b0 = 0; b0 < kt; b0 += 256u) {
        const uint32_t b1 = (b0 + 256u < kt) ? (b0 + 256u) : kt;
        for (uint32_t t = b0 + t_start; t < b1; t += 2u) {
            const uint32_t si = (t - b0) >> 1;
            const uint64_t sn = sc_ac.get_noc_addr(base_page + t);
            noc_async_read(sn + r_off,        slot_sc + si * 64u,       32u);
            noc_async_read(sn + 512u + r_off, slot_sc + si * 64u + 32u, 32u);
            if (t < 4u) {
                const uint64_t mn = wm_ac.get_noc_addr(t);
                noc_async_read(mn + r_off,        slot_msk + si * 64u,       32u);
                noc_async_read(mn + 512u + r_off, slot_msk + si * 64u + 32u, 32u);
            } else if (t < 4u + wt_ckv) {
                const uint64_t mn = cm_ac.get_noc_addr(cm_off + (t - 4u));
                noc_async_read(mn + r_off,        slot_msk + si * 64u,       32u);
                noc_async_read(mn + 512u + r_off, slot_msk + si * 64u + 32u, 32u);
            }
        }
        noc_async_read_barrier();
        for (uint32_t t = b0 + t_start; t < b1; t += 2u) {
            const uint32_t si = (t - b0) >> 1;
            volatile tt_l1_ptr uint16_t* sp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(slot_sc + si * 64u);
            volatile tt_l1_ptr uint16_t* mp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(slot_msk + si * 64u);
            const uint32_t qbase = t * 32u;
            if (t == 4u + wt_ckv) {
                for (uint32_t c = 0; c < 32u; ++c) {
                    if (c <= row_r) {
                        const int32_t vq = scale_q20(sp[c]);
                        qv[qbase + c] = vq;
                        if (vq > local_max) local_max = vq;
                    } else {
                        qv[qbase + c] = OFFQ;
                    }
                }
            } else {
                for (uint32_t c = 0; c < 32u; ++c) {
                    if ((mp[c] & 0x7FFFu) != 0u) {
                        qv[qbase + c] = OFFQ;
                    } else {
                        const int32_t vq = scale_q20(sp[c]);
                        qv[qbase + c] = vq;
                        if (vq > local_max) local_max = vq;
                    }
                }
            }
        }
    }

#if defined(IS_WRITER)
    meta_i32[0] = local_max;
    noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(0)), 1);
    noc_async_atomic_barrier();
    noc_semaphore_wait(sem1, 1u);
    noc_semaphore_set(sem1, 0u);
    invalidate_l1_cache();
    const int32_t max_q = meta_i32[1];
#else
    noc_semaphore_wait(sem0, 1u);
    noc_semaphore_set(sem0, 0u);
    invalidate_l1_cache();
    int32_t max_q = local_max;
    if (meta_i32[0] > max_q) max_q = meta_i32[0];
    meta_i32[1] = max_q;
    noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(1)), 1);
    noc_async_atomic_barrier();
#endif

    uint64_t local_sum = 0;
    for (uint32_t t = t_start; t < kt; t += 2u) {
        const uint32_t qbase = t * 32u;
        for (uint32_t c = 0; c < 32u; ++c) {
            const int32_t vq = qv[qbase + c];
            const uint32_t e = (vq == OFFQ) ? 0u : exp_neg_q20(vq - max_q);
            qv[qbase + c] = static_cast<int32_t>(e);
            local_sum += e;
        }
    }

#if defined(IS_WRITER)
    meta_u64[0] = local_sum;
    noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(0)), 1);
    noc_async_atomic_barrier();
    noc_semaphore_wait(sem1, 1u);
    noc_semaphore_set(sem1, 0u);
    invalidate_l1_cache();
    const uint64_t recip = meta_u64[1];
#else
    noc_semaphore_wait(sem0, 1u);
    noc_semaphore_set(sem0, 0u);
    invalidate_l1_cache();
    const uint64_t sum_all = static_cast<uint64_t>(exp_neg_q20(sink_q - max_q)) + local_sum + meta_u64[0];
    const uint64_t recip = (sum_all && sum_all <= 0xFFFFFFFFULL) ? rc_recip40(static_cast<uint32_t>(sum_all)) : ((1ULL << 40) / (sum_all ? sum_all : 1ULL));
    meta_u64[1] = recip;
    noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(1)), 1);
    noc_async_atomic_barrier();
#endif

#if defined(P_F32)
    constexpr uint32_t PAGE32 = 4096u;
    constexpr auto out_args = TensorAccessorArgs<cm_args.next_compile_time_args_offset()>();
    const uint32_t out_addr = get_arg_val<uint32_t>(10);
    const auto out_ac = TensorAccessor(out_args, out_addr, PAGE32);
    const uint32_t out_stage = base0 + (2u + t_start * 8u) * PAGE;   // 16 KB per RISC (128 tiles * 128 B)
    const uint32_t r_off32 = row_r * 64u;
    for (uint32_t b0 = 0; b0 < kt; b0 += 256u) {
        const uint32_t b1 = (b0 + 256u < kt) ? (b0 + 256u) : kt;
        for (uint32_t t = b0 + t_start; t < b1; t += 2u) {
            const uint32_t si = (t - b0) >> 1;
            volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_stage + si * 128u);
            const uint32_t qbase = t * 32u;
            for (uint32_t c = 0; c < 32u; ++c) {
                const uint32_t pq = static_cast<uint32_t>((static_cast<uint64_t>(static_cast<uint32_t>(qv[qbase + c])) * recip + 524288ULL) >> 20);
                uint32_t bits = 0u;
                if (pq) {
                    const uint32_t pb = 31u - rc_clz32(pq);
                    const uint32_t man = pb >= 23u ? (pq >> (pb - 23u)) : (pq << (23u - pb));
                    bits = ((pb + 107u) << 23) | (man & 0x7FFFFFu);
                }
                op[c] = bits;
            }
            const uint64_t dn = out_ac.get_noc_addr(base_page + t);
            noc_async_write(out_stage + si * 128u,       dn + r_off32,         64u);
            noc_async_write(out_stage + si * 128u + 64u, dn + 1024u + r_off32, 64u);
        }
        noc_async_write_barrier();
    }
#else
    for (uint32_t b0 = 0; b0 < kt; b0 += 256u) {
        const uint32_t b1 = (b0 + 256u < kt) ? (b0 + 256u) : kt;
        for (uint32_t t = b0 + t_start; t < b1; t += 2u) {
            const uint32_t si = (t - b0) >> 1;
            volatile tt_l1_ptr uint16_t* op = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(slot_sc + si * 64u);
            const uint32_t qbase = t * 32u;
            for (uint32_t c = 0; c < 32u; ++c) {
                op[c] = uq20_to_bf16(static_cast<uint32_t>((static_cast<uint64_t>(static_cast<uint32_t>(qv[qbase + c])) * recip + 524288ULL) >> 20));
            }
            const uint64_t sn = sc_ac.get_noc_addr(base_page + t);
            noc_async_write(slot_sc + si * 64u,       sn + r_off,        32u);
            noc_async_write(slot_sc + si * 64u + 32u, sn + 512u + r_off, 32u);
        }
        noc_async_write_barrier();
    }
#endif
#elif defined(MODE_QKV_NORM_ROPE)
#if defined(SPLIT8_QKV)
    // 8-way per-row split + q_norm + kv_norm (+ optional RoPE on kv) across 8 * s_rows cores (1 <= s_rows <= 8):
    const uint32_t y_addr      = get_arg_val<uint32_t>(0);
    const uint32_t qn_addr     = get_arg_val<uint32_t>(1);
    const uint32_t kvn_addr    = get_arg_val<uint32_t>(2);
    const uint32_t qr_addr     = get_arg_val<uint32_t>(3);
    const uint32_t kv_addr     = get_arg_val<uint32_t>(4);
    const uint32_t qt          = get_arg_val<uint32_t>(5);   // q_lora / 32 (48 or 64, multiple of 8)
    const uint32_t inv_qn_bits = get_arg_val<uint32_t>(6);   // float32 bits of 1.0f / q_lora
    const uint32_t r           = get_arg_val<uint32_t>(7);   // row index 0..s_rows-1
    const uint32_t p           = get_arg_val<uint32_t>(8);   // slice index 0..7
    const uint32_t xy_pack[4]  = {
        get_arg_val<uint32_t>(9),
        get_arg_val<uint32_t>(10),
        get_arg_val<uint32_t>(11),
        get_arg_val<uint32_t>(12),
    };

    constexpr auto y_args   = TensorAccessorArgs<0>();
    constexpr auto qn_args  = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto kvn_args = TensorAccessorArgs<qn_args.next_compile_time_args_offset()>();
    constexpr auto qr_args  = TensorAccessorArgs<kvn_args.next_compile_time_args_offset()>();

    const auto y_ac        = TensorAccessor(y_args, y_addr, PAGE);
    const uint32_t r_bytes = r * 32u;
    const uint32_t hx      = rc_peer_vx(xy_pack, 0u), hy = rc_peer_vy(xy_pack, 0u);

#if !defined(IS_WRITER)
    (void)kvn_addr;
    (void)kv_addr;
    const auto qn_ac       = TensorAccessor(qn_args, qn_addr, PAGE);
    const auto qr_ac       = TensorAccessor(qr_args, qr_addr, PAGE);
    const uint32_t qt_sub  = qt >> 3;
    const uint32_t t_base  = p * qt_sub;
    const uint32_t n_sub   = qt_sub * 32u;

    cb_reserve_back(0, 9);
    const uint32_t base    = get_write_ptr(0);
    const uint32_t buf_x   = base;
    const uint32_t buf_w   = base + 512u;
    const uint32_t buf_out = base + 1024u;
    const uint32_t buf_loc = base + 1536u;
    const uint32_t buf_inv = base + 1568u;
    const uint32_t buf_red = base + 1600u;

    for (uint32_t t = 0; t < qt_sub; ++t) {
        const uint64_t sy = y_ac.get_noc_addr(t_base + t) + r_bytes;
        const uint64_t sw = qn_ac.get_noc_addr(t_base + t);
        noc_async_read(sy,        buf_x + t * 64u,       32u);
        noc_async_read(sy + 512u, buf_x + t * 64u + 32u, 32u);
        noc_async_read(sw,        buf_w + t * 64u,       32u);
        noc_async_read(sw + 512u, buf_w + t * 64u + 32u, 32u);
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* xp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_x);
    volatile tt_l1_ptr uint16_t* wp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_w);
    volatile tt_l1_ptr uint16_t* op = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_out);
    uint32_t emax_p = 0u, inv_m = 0u;
    uint64_t acc64_p = 0ULL;
    int32_t inv_e = 0;
    rc_rms_partial(xp, n_sub, &emax_p, &acc64_p);

    volatile tt_l1_ptr uint32_t* sem_g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem_b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* inv_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_inv);

    if (p > 0u) {
        volatile tt_l1_ptr uint64_t* loc = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(buf_loc);
        loc[0] = static_cast<uint64_t>(emax_p);
        loc[1] = acc64_p;
        noc_async_write(buf_loc, get_noc_addr(hx, hy, buf_red + p * 16u), 16u);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(0)), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait(sem_b, 1u);
        noc_semaphore_set(sem_b, 0u);
        invalidate_l1_cache();
        inv_m = inv_p[0];
        inv_e = static_cast<int32_t>(inv_p[1]);
    } else {
        noc_semaphore_wait_min(sem_g, 7u);
        noc_semaphore_set(sem_g, 0u);
        invalidate_l1_cache();
        uint32_t emax = emax_p;
        for (uint32_t q = 1u; q < 8u; ++q) {
            volatile tt_l1_ptr uint64_t* rq = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(buf_red + q * 16u);
            const uint32_t eq = static_cast<uint32_t>(rq[0]);
            if (eq > emax) emax = eq;
        }
        uint64_t acc64 = 0ULL;
        if (emax != 0u) {
            if (emax_p != 0u && emax - emax_p < 16u) acc64 += (acc64_p >> (2u * (emax - emax_p)));
            for (uint32_t q = 1u; q < 8u; ++q) {
                volatile tt_l1_ptr uint64_t* rq = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(buf_red + q * 16u);
                const uint32_t eq = static_cast<uint32_t>(rq[0]);
                if (eq != 0u && emax - eq < 16u) acc64 += (rq[1] >> (2u * (emax - eq)));
            }
        }
        rc_inv_rms_from_emax_acc(emax, acc64, inv_qn_bits, &inv_m, &inv_e);
        inv_p[0] = inv_m;
        inv_p[1] = static_cast<uint32_t>(inv_e);
        inv_p[2] = 0u;
        inv_p[3] = 0u;
        for (uint32_t q = 1u; q < 8u; ++q) {
            noc_async_write(buf_inv, get_noc_addr(rc_peer_vx(xy_pack, q), rc_peer_vy(xy_pack, q), buf_inv), 16u);
        }
        noc_async_write_barrier();
        for (uint32_t q = 1u; q < 8u; ++q) {
            noc_semaphore_inc(get_noc_addr(rc_peer_vx(xy_pack, q), rc_peer_vy(xy_pack, q), get_semaphore(1)), 1);
        }
        noc_async_atomic_barrier();
    }

    for (uint32_t i = 0; i < n_sub; ++i) {
        op[i] = rc_fn_mul3(xp[i], inv_m, inv_e, wp[i]);
    }
    for (uint32_t t = 0; t < qt_sub; ++t) {
        const uint64_t dq = qr_ac.get_noc_addr(t_base + t) + r_bytes;
        noc_async_write(buf_out + t * 64u,       dq,        32u);
        noc_async_write(buf_out + t * 64u + 32u, dq + 512u, 32u);
    }
    noc_async_write_barrier();
#else
    (void)qn_addr;
    (void)qr_addr;
    (void)inv_qn_bits;
    constexpr auto kv_args = TensorAccessorArgs<qr_args.next_compile_time_args_offset()>();
    const auto kvn_ac      = TensorAccessor(kvn_args, kvn_addr, PAGE);
    const auto kv_ac       = TensorAccessor(kv_args, kv_addr, PAGE);
    const uint32_t t_base  = 2u * p;

    cb_reserve_back(1, 9);
    const uint32_t base    = get_write_ptr(1);
    const uint32_t buf_x   = base;
    const uint32_t buf_w   = base + 128u;
    const uint32_t buf_out = base + 256u;
    const uint32_t buf_cs  = base + 384u;
    const uint32_t buf_loc = base + 640u;
    const uint32_t buf_inv = base + 672u;
    const uint32_t buf_red = base + 704u;
    (void)buf_cs;

    for (uint32_t t = 0; t < 2u; ++t) {
        const uint64_t sy = y_ac.get_noc_addr(qt + t_base + t) + r_bytes;
        const uint64_t sw = kvn_ac.get_noc_addr(t_base + t);
        noc_async_read(sy,        buf_x + t * 64u,       32u);
        noc_async_read(sy + 512u, buf_x + t * 64u + 32u, 32u);
        noc_async_read(sw,        buf_w + t * 64u,       32u);
        noc_async_read(sw + 512u, buf_w + t * 64u + 32u, 32u);
    }
#if defined(ROPE_KV)
    const uint32_t cos_addr = get_arg_val<uint32_t>(13);
    const uint32_t sin_addr = get_arg_val<uint32_t>(14);
    constexpr auto cos_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    const auto cos_ac = TensorAccessor(cos_args, cos_addr, PAGE);
    const auto sin_ac = TensorAccessor(sin_args, sin_addr, PAGE);
    if (p == 7u) {
        for (uint32_t rt = 0; rt < 2u; ++rt) {
            const uint64_t sc_a = cos_ac.get_noc_addr(rt) + r_bytes;
            const uint64_t ss_a = sin_ac.get_noc_addr(rt) + r_bytes;
            noc_async_read(sc_a,        buf_cs + rt * 64u,              32u);
            noc_async_read(sc_a + 512u, buf_cs + rt * 64u + 32u,        32u);
            noc_async_read(ss_a,        buf_cs + 128u + rt * 64u,       32u);
            noc_async_read(ss_a + 512u, buf_cs + 128u + rt * 64u + 32u, 32u);
        }
    }
#endif
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* xp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_x);
    volatile tt_l1_ptr uint16_t* wp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_w);
    volatile tt_l1_ptr uint16_t* op = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_out);
    uint32_t emax_p = 0u, inv_m = 0u;
    uint64_t acc64_p = 0ULL;
    int32_t inv_e = 0;
    rc_rms_partial(xp, 64u, &emax_p, &acc64_p);

    volatile tt_l1_ptr uint32_t* sem_g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* sem_b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    volatile tt_l1_ptr uint32_t* inv_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_inv);

    if (p > 0u) {
        volatile tt_l1_ptr uint64_t* loc = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(buf_loc);
        loc[0] = static_cast<uint64_t>(emax_p);
        loc[1] = acc64_p;
        noc_async_write(buf_loc, get_noc_addr(hx, hy, buf_red + p * 16u), 16u);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(2)), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait(sem_b, 1u);
        noc_semaphore_set(sem_b, 0u);
        invalidate_l1_cache();
        inv_m = inv_p[0];
        inv_e = static_cast<int32_t>(inv_p[1]);
    } else {
        noc_semaphore_wait_min(sem_g, 7u);
        noc_semaphore_set(sem_g, 0u);
        invalidate_l1_cache();
        uint32_t emax = emax_p;
        for (uint32_t q = 1u; q < 8u; ++q) {
            volatile tt_l1_ptr uint64_t* rq = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(buf_red + q * 16u);
            const uint32_t eq = static_cast<uint32_t>(rq[0]);
            if (eq > emax) emax = eq;
        }
        uint64_t acc64 = 0ULL;
        if (emax != 0u) {
            if (emax_p != 0u && emax - emax_p < 16u) acc64 += (acc64_p >> (2u * (emax - emax_p)));
            for (uint32_t q = 1u; q < 8u; ++q) {
                volatile tt_l1_ptr uint64_t* rq = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(buf_red + q * 16u);
                const uint32_t eq = static_cast<uint32_t>(rq[0]);
                if (eq != 0u && emax - eq < 16u) acc64 += (rq[1] >> (2u * (emax - eq)));
            }
        }
        rc_inv_rms_from_emax_acc(emax, acc64, 0x3B000000u, &inv_m, &inv_e);
        inv_p[0] = inv_m;
        inv_p[1] = static_cast<uint32_t>(inv_e);
        inv_p[2] = 0u;
        inv_p[3] = 0u;
        for (uint32_t q = 1u; q < 8u; ++q) {
            noc_async_write(buf_inv, get_noc_addr(rc_peer_vx(xy_pack, q), rc_peer_vy(xy_pack, q), buf_inv), 16u);
        }
        noc_async_write_barrier();
        for (uint32_t q = 1u; q < 8u; ++q) {
            noc_semaphore_inc(get_noc_addr(rc_peer_vx(xy_pack, q), rc_peer_vy(xy_pack, q), get_semaphore(3)), 1);
        }
        noc_async_atomic_barrier();
    }

    for (uint32_t i = 0; i < 64u; ++i) {
        op[i] = rc_fn_mul3(xp[i], inv_m, inv_e, wp[i]);
    }
#if defined(ROPE_KV)
    if (p == 7u) {
        volatile tt_l1_ptr uint16_t* cp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_cs);
        volatile tt_l1_ptr uint16_t* sp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_cs + 128u);
        for (uint32_t i = 0; i < 64u; i += 2u) {
            const float x0 = bf16_to_f32(op[i]);
            const float x1 = bf16_to_f32(op[i + 1u]);
            const float c0 = bf16_to_f32(cp[i]);
            const float c1 = bf16_to_f32(cp[i + 1u]);
            const float s0 = bf16_to_f32(sp[i]);
            const float s1 = bf16_to_f32(sp[i + 1u]);
            op[i]      = f32_to_bf16(x0 * c0 - x1 * s0);
            op[i + 1u] = f32_to_bf16(x1 * c1 + x0 * s1);
        }
    }
#endif
    for (uint32_t t = 0; t < 2u; ++t) {
        const uint64_t dk = kv_ac.get_noc_addr(t_base + t) + r_bytes;
        noc_async_write(buf_out + t * 64u,       dk,        32u);
        noc_async_write(buf_out + t * 64u + 32u, dk + 512u, 32u);
    }
    noc_async_write_barrier();
#endif
#else
    // Zero-hub fused split + q_norm + kv_norm (+ optional RoPE on kv) across s_rows cores (1 <= s_rows <= 8):
    //   Core r (cid = 0..s_rows-1) owns row r:
    //     RISCV_0: y[0,0,r,0:q_lora] -> rms_norm(q_norm, eps=1e-20) -> qr_out[0,0,r,0:q_lora]
    //     RISCV_1: y[0,0,r,q_lora:q_lora+512] -> rms_norm(kv_norm, eps=1e-20) (+ RoPE last 64 dims) -> kv_out[0,0,r,0:512]
    const uint32_t y_addr      = get_arg_val<uint32_t>(0);
    const uint32_t qn_addr     = get_arg_val<uint32_t>(1);
    const uint32_t kvn_addr    = get_arg_val<uint32_t>(2);
    const uint32_t qr_addr     = get_arg_val<uint32_t>(3);
    const uint32_t kv_addr     = get_arg_val<uint32_t>(4);
    const uint32_t qt          = get_arg_val<uint32_t>(5);   // q_lora / 32 (<= 64)
    const uint32_t inv_qn_bits = get_arg_val<uint32_t>(6);   // float32 bits of 1.0f / q_lora
    const uint32_t r           = get_arg_val<uint32_t>(7);   // row index 0..s_rows-1

    constexpr auto y_args   = TensorAccessorArgs<0>();
    constexpr auto qn_args  = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto kvn_args = TensorAccessorArgs<qn_args.next_compile_time_args_offset()>();
    constexpr auto qr_args  = TensorAccessorArgs<kvn_args.next_compile_time_args_offset()>();

    const auto y_ac   = TensorAccessor(y_args, y_addr, PAGE);
    const uint32_t r_bytes = r * 32u;

#if !defined(IS_WRITER)
    (void)kvn_addr;
    (void)kv_addr;
    const auto qn_ac = TensorAccessor(qn_args, qn_addr, PAGE);
    const auto qr_ac = TensorAccessor(qr_args, qr_addr, PAGE);
    cb_reserve_back(0, 7);
    const uint32_t base    = get_write_ptr(0);
    const uint32_t buf_x   = base;
    const uint32_t buf_w   = base + 2u * PAGE;
    const uint32_t buf_out = base + 4u * PAGE;
    for (uint32_t t = 0; t < qt; ++t) {
        const uint64_t sy = y_ac.get_noc_addr(t) + r_bytes;
        const uint64_t sw = qn_ac.get_noc_addr(t);
        noc_async_read(sy,        buf_x + t * 64u,       32u);
        noc_async_read(sy + 512u, buf_x + t * 64u + 32u, 32u);
        noc_async_read(sw,        buf_w + t * 64u,       32u);
        noc_async_read(sw + 512u, buf_w + t * 64u + 32u, 32u);
    }
    noc_async_read_barrier();
    rc_rms_norm_row(
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_x),
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_w),
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_out),
        qt * 32u,
        inv_qn_bits
    );
    for (uint32_t t = 0; t < qt; ++t) {
        const uint64_t dq = qr_ac.get_noc_addr(t) + r_bytes;
        noc_async_write(buf_out + t * 64u,       dq,        32u);
        noc_async_write(buf_out + t * 64u + 32u, dq + 512u, 32u);
    }
    noc_async_write_barrier();
#else
    (void)qn_addr;
    (void)qr_addr;
    (void)inv_qn_bits;
    constexpr auto kv_args = TensorAccessorArgs<qr_args.next_compile_time_args_offset()>();
    const auto kvn_ac = TensorAccessor(kvn_args, kvn_addr, PAGE);
    const auto kv_ac  = TensorAccessor(kv_args, kv_addr, PAGE);
    cb_reserve_back(1, 4);
    const uint32_t base    = get_write_ptr(1);
    const uint32_t buf_x   = base;
    const uint32_t buf_w   = base + 1024u;
    const uint32_t buf_out = base + 2u * PAGE;
    for (uint32_t t = 0; t < 16u; ++t) {
        const uint64_t sy = y_ac.get_noc_addr(qt + t) + r_bytes;
        const uint64_t sw = kvn_ac.get_noc_addr(t);
        noc_async_read(sy,        buf_x + t * 64u,       32u);
        noc_async_read(sy + 512u, buf_x + t * 64u + 32u, 32u);
        noc_async_read(sw,        buf_w + t * 64u,       32u);
        noc_async_read(sw + 512u, buf_w + t * 64u + 32u, 32u);
    }
#if defined(ROPE_KV)
    const uint32_t cos_addr = get_arg_val<uint32_t>(8);
    const uint32_t sin_addr = get_arg_val<uint32_t>(9);
    constexpr auto cos_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    const auto cos_ac = TensorAccessor(cos_args, cos_addr, PAGE);
    const auto sin_ac = TensorAccessor(sin_args, sin_addr, PAGE);
    const uint32_t buf_cs = base + 2048u;
    for (uint32_t rt = 0; rt < 2u; ++rt) {
        const uint64_t sc_a = cos_ac.get_noc_addr(rt) + r_bytes;
        const uint64_t ss_a = sin_ac.get_noc_addr(rt) + r_bytes;
        noc_async_read(sc_a,        buf_cs + rt * 64u,              32u);
        noc_async_read(sc_a + 512u, buf_cs + rt * 64u + 32u,        32u);
        noc_async_read(ss_a,        buf_cs + 128u + rt * 64u,       32u);
        noc_async_read(ss_a + 512u, buf_cs + 128u + rt * 64u + 32u, 32u);
    }
#endif
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* op = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_out);
    rc_rms_norm_row(
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_x),
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_w),
        op,
        512u,
        0x3B000000u
    );
#if defined(ROPE_KV)
    volatile tt_l1_ptr uint16_t* cp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_cs);
    volatile tt_l1_ptr uint16_t* sp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_cs + 128u);
    for (uint32_t i = 0; i < 64u; i += 2u) {
        const float x0 = bf16_to_f32(op[448u + i]);
        const float x1 = bf16_to_f32(op[448u + i + 1u]);
        const float c0 = bf16_to_f32(cp[i]);
        const float c1 = bf16_to_f32(cp[i + 1u]);
        const float s0 = bf16_to_f32(sp[i]);
        const float s1 = bf16_to_f32(sp[i + 1u]);
        op[448u + i]      = f32_to_bf16(x0 * c0 - x1 * s0);
        op[448u + i + 1u] = f32_to_bf16(x1 * c1 + x0 * s1);
    }
#endif
    for (uint32_t t = 0; t < 16u; ++t) {
        const uint64_t dk = kv_ac.get_noc_addr(t) + r_bytes;
        noc_async_write(buf_out + t * 64u,       dk,        32u);
        noc_async_write(buf_out + t * 64u + 32u, dk + 512u, 32u);
    }
    noc_async_write_barrier();
#endif
#endif
#else
    // MODE_ROPE: In-place rotate last 2 tiles (64 dims) of head `cid` in x [1, H, s, D] (s <= 32)
    const uint32_t x_addr   = get_arg_val<uint32_t>(0);
    const uint32_t cos_addr = get_arg_val<uint32_t>(1);
    const uint32_t sin_addr = get_arg_val<uint32_t>(2);
    const uint32_t wt       = get_arg_val<uint32_t>(3);
    const uint32_t inv_s    = get_arg_val<uint32_t>(4);
    const uint32_t cid      = get_arg_val<uint32_t>(5);
    const uint32_t inv      = inv_s & 1u;
    const uint32_t s_rows   = (inv_s >> 1) ? (inv_s >> 1) : 1u;

    constexpr auto x_args   = TensorAccessorArgs<0>();
    constexpr auto cos_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();

    const auto x_ac   = TensorAccessor(x_args, x_addr, PAGE);
    const auto cos_ac = TensorAccessor(cos_args, cos_addr, PAGE);
    const auto sin_ac = TensorAccessor(sin_args, sin_addr, PAGE);

    cb_reserve_back(0, 6);
    const uint32_t buf_x0 = get_write_ptr(0);
    const uint32_t buf_x1 = buf_x0 + PAGE;
    const uint32_t buf_c0 = buf_x0 + 2 * PAGE;
    const uint32_t buf_c1 = buf_x0 + 3 * PAGE;
    const uint32_t buf_s0 = buf_x0 + 4 * PAGE;
    const uint32_t buf_s1 = buf_x0 + 5 * PAGE;

    const uint32_t p0 = cid * wt + (wt - 2u);
    const uint32_t p1 = p0 + 1u;

    noc_async_read_page(p0, x_ac, buf_x0);
    noc_async_read_page(p1, x_ac, buf_x1);
    noc_async_read_page(0, cos_ac, buf_c0);
    noc_async_read_page(1, cos_ac, buf_c1);
    noc_async_read_page(0, sin_ac, buf_s0);
    noc_async_read_page(1, sin_ac, buf_s1);
    noc_async_read_barrier();

    const float sign = inv ? -1.0f : 1.0f;
    for (uint32_t t = 0; t < 2u; ++t) {
        volatile tt_l1_ptr uint16_t* xp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(t == 0 ? buf_x0 : buf_x1);
        volatile tt_l1_ptr uint16_t* cp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(t == 0 ? buf_c0 : buf_c1);
        volatile tt_l1_ptr uint16_t* sp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(t == 0 ? buf_s0 : buf_s1);
        rotate_tile_rows(xp, cp, sp, sign, s_rows);
    }

    noc_async_write_page(p0, x_ac, buf_x0);
    noc_async_write_page(p1, x_ac, buf_x1);
    noc_async_write_barrier();
#endif
}
