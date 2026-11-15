// SPDX-License-Identifier: Apache-2.0
// mHC Sinkhorn on ONE data-movement RISC: a 4x4 positive matrix -> doubly stochastic, exactly the
// reference sequence (kernel.py hc_split_sinkhorn): comb /= (colsum + eps); then (iters-1) x
// { comb /= (rowsum + eps); comb /= (colsum + eps) }.
// Why a kernel: as stock ops this is 79 launches of ~36 us each on a 16-element tensor (2.9 ms), twice
// per layer, 80 times per token. Here it is one launch and ~1e5 integer cycles.
// Arithmetic is Q20 fixed point (no FPU on these cores): one 64-bit reciprocal per row/column, then
// 32x32->64 multiplies. Resolution 1e-6, far below the bf16 the result is cast back to.
// io: fp32 TILE tensors [1,1,4,4] -> element (r,c) at float index r*16 + c of face 0 of tile 0.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static inline uint32_t sh_clz32(uint32_t x) {
    uint32_t n = 0;
    if (!(x & 0xFFFF0000u)) { n += 16u; x <<= 16; }
    if (!(x & 0xFF000000u)) { n += 8u;  x <<= 8; }
    if (!(x & 0xF0000000u)) { n += 4u;  x <<= 4; }
    if (!(x & 0xC0000000u)) { n += 2u;  x <<= 2; }
    if (!(x & 0x80000000u)) { n += 1u; }
    return n;
}

// Exact (1ULL << 40) / d for 1 <= d <= 16,777,216 using 2 hardware 32-bit divu ops (no libgcc __udivdi3).
static inline uint64_t recip40(uint32_t d) {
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

static inline uint32_t to_q20(uint32_t u) {            // fp32 bits (value in [0, 4)) -> Q20
    uint32_t e = (u >> 23) & 0xFF;
    if (e == 0) return 0;
    uint32_t m = (u & 0x7FFFFFu) | 0x800000u;          // value = m * 2^(e-150); Q20 = m * 2^(e-130)
    if (e >= 130) return m << (e - 130);
    uint32_t sh = 130 - e;
    return sh >= 32 ? 0 : (m >> sh);
}/**/
static inline uint32_t from_q20(uint32_t q) {          // Q20 -> fp32 bits
    if (q == 0) return 0;
    uint32_t p = 31u - sh_clz32(q);
    uint32_t man = p >= 23 ? (q >> (p - 23)) : (q << (23 - p));
    return ((p + 107) << 23) | (man & 0x7FFFFFu);      // exponent = p - 20 + 127
}
static inline uint32_t qdiv(uint32_t v, uint64_t recip) {   // v * recip >> 20, recip = 2^40 / sum
    return (uint32_t)(((uint64_t)v * recip) >> 20);
}

#if defined(MHC_FUSED)
static inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v = { ((uint32_t)b) << 16 };
    return v.f;
}

static inline uint16_t f32_to_bf16(float f) {
    union { float f; uint32_t u; } v = { f };
    return (uint16_t)((v.u + 0x7FFFu + ((v.u >> 16) & 1u)) >> 16);
}

static inline float sum_nonneg_f32(volatile tt_l1_ptr uint32_t* base, uint32_t stride, uint32_t n) {
    uint32_t emax = 0u;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t e = (base[i * stride] >> 23) & 0xFFu;
        if (e > emax) emax = e;
    }
    if (emax == 0u) return 0.0f;
    uint64_t acc = 0ULL;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t u = base[i * stride];
        const uint32_t e = (u >> 23) & 0xFFu;
        if (e == 0u) continue;
        const uint32_t de = emax - e;
        if (de < 30u) {
            acc += (((uint64_t)((u & 0x7FFFFFu) | 0x800000u)) << 6) >> de;
        }
    }
    if (acc == 0ULL) return 0.0f;
    const uint32_t hi = (uint32_t)(acc >> 32);
    const uint32_t p_bit = hi ? (63u - sh_clz32(hi)) : (31u - sh_clz32((uint32_t)acc));
    int32_t exp_out = (int32_t)emax + (int32_t)p_bit - 29;
    if (exp_out <= 0) return 0.0f;
    if (exp_out >= 255) {
        union { uint32_t u; float f; } inf_v = { 0x7F7FFFFFu };
        return inf_v.f;
    }
    uint32_t man;
    if (p_bit > 23u) {
        const uint32_t sh = p_bit - 23u;
        uint64_t q = (acc + (1ULL << (sh - 1u)) - 1ULL + ((acc >> sh) & 1ULL)) >> sh;
        if (q >= (1ULL << 24)) {
            q >>= 1;
            exp_out += 1;
        }
        man = (uint32_t)q;
    } else {
        man = ((uint32_t)acc) << (23u - p_bit);
    }
    union { uint32_t u; float f; } out_v = { (((uint32_t)exp_out) << 23) | (man & 0x7FFFFFu) };
    return out_v.f;
}

static inline uint16_t sum4_bf16(uint16_t b0, uint16_t b1, uint16_t b2, uint16_t b3) {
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
    const uint32_t p_bit = 31u - sh_clz32(mag);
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

static inline uint16_t bf16_mul_bf16(uint16_t a, uint16_t b) {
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

static inline uint16_t bf16_add_bf16(uint16_t a, uint16_t b) {
    return sum4_bf16(a, b, 0u, 0u);
}

static inline float fast_rsqrt(float x) {
    x += 1e-20f;
    union { float f; uint32_t u; } v = { x };
    v.u = 0x5f3759dfu - (v.u >> 1);
    float y = v.f;
    y = y * (1.5f - 0.5f * x * y * y);
    y = y * (1.5f - 0.5f * x * y * y);
    y = y * (1.5f - 0.5f * x * y * y);
    return y;
}

static inline int32_t bf16_to_q20(uint16_t b) {
    uint32_t u = ((uint32_t)(b & 0x7FFFu)) << 16;
    if (u == 0) return 0;
    int32_t e = (int32_t)((u >> 23) & 0xFF) - 127;
    uint32_t m = (u & 0x7FFFFFu) | 0x800000u;              // m * 2^(e - 23); Q20 = m * 2^(e - 3)
    int32_t q;
    if (e - 3 >= 7) {
        q = 0x3FFFFFFF;                                    // saturate at ~1024.0
    } else if (e - 3 >= 0) {
        q = (int32_t)(m << (e - 3));
    } else {
        int32_t sh = 3 - e;
        q = sh >= 24 ? 0 : (int32_t)(m >> sh);
    }
    return (b & 0x8000u) ? -q : q;
}

static inline uint16_t q20_to_bf16(uint32_t q) {
    uint32_t u = from_q20(q);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline uint32_t exp_neg_q20(int32_t x_q20) {        // x_q20 <= 0 -> exp(x) in Q20 [0, 2^20]
    if (x_q20 >= 0) return 1048576u;
    if (x_q20 < -(20 << 20)) return 0u;
    // t = x * log2(e) in Q20, log2(e) * 2^20 = 1512775
    int32_t t = (int32_t)(((int64_t)x_q20 * 1512775LL) >> 20);
    int32_t k = t >> 20;                                   // k <= 0
    uint32_t f = (uint32_t)(t & 0xFFFFF);                  // f in [0, 2^20)
    uint32_t p = 1398u;
    p = 10085u + (uint32_t)(((uint64_t)p * f) >> 20);
    p = 58201u + (uint32_t)(((uint64_t)p * f) >> 20);
    p = 251904u + (uint32_t)(((uint64_t)p * f) >> 20);
    p = 726817u + (uint32_t)(((uint64_t)p * f) >> 20);
    p = 1048576u + (uint32_t)(((uint64_t)p * f) >> 20);
    int32_t sh = -k;
    return sh >= 32 ? 0u : (p >> sh);
}

static inline uint32_t sigmoid_q20(int32_t x_q20) {
    if (x_q20 >= 0) {
        uint32_t e = exp_neg_q20(-x_q20);
        return (uint32_t)recip40(1048576u + e);
    } else {
        uint32_t e = exp_neg_q20(x_q20);
        return qdiv(e, recip40(1048576u + e));
    }
}

void kernel_main() {
    const uint32_t mm4_addr   = get_arg_val<uint32_t>(0);
    const uint32_t ms_addr    = get_arg_val<uint32_t>(1);
    const uint32_t scale_addr = get_arg_val<uint32_t>(2);
    const uint32_t base_addr  = get_arg_val<uint32_t>(3);
    const uint32_t pre_addr   = get_arg_val<uint32_t>(4);
    const uint32_t post_addr  = get_arg_val<uint32_t>(5);
    const uint32_t comb_addr  = get_arg_val<uint32_t>(6);
    const uint32_t iters      = get_arg_val<uint32_t>(7);
    const uint32_t ms_pages   = get_arg_val<uint32_t>(8);
    const uint32_t s_rows     = get_arg_val<uint32_t>(9);
    const uint32_t cid        = get_arg_val<uint32_t>(10);
    const uint32_t n_cores    = get_arg_val<uint32_t>(11);
    constexpr uint32_t PAGE = 2048, cb_in = 0, cb_out = 16, EPS_Q = 1;
    constexpr auto mm4_args   = TensorAccessorArgs<0>();
    constexpr auto ms_args    = TensorAccessorArgs<mm4_args.next_compile_time_args_offset()>();
    constexpr auto scale_args = TensorAccessorArgs<ms_args.next_compile_time_args_offset()>();
    constexpr auto base_args  = TensorAccessorArgs<scale_args.next_compile_time_args_offset()>();
    constexpr auto pre_args   = TensorAccessorArgs<base_args.next_compile_time_args_offset()>();
    constexpr auto post_args  = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    constexpr auto comb_args  = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    const auto mm4a   = TensorAccessor(mm4_args, mm4_addr, PAGE);
    const auto msa    = TensorAccessor(ms_args, ms_addr, PAGE);
    const auto scalea = TensorAccessor(scale_args, scale_addr, PAGE);
    const auto basea  = TensorAccessor(base_args, base_addr, PAGE);
    const auto prea   = TensorAccessor(pre_args, pre_addr, PAGE);
    const auto posta  = TensorAccessor(post_args, post_addr, PAGE);
    const auto comba  = TensorAccessor(comb_args, comb_addr, PAGE);

#if defined(DUAL_MIX)
    const uint32_t self_xy = get_arg_val<uint32_t>(12);
    const uint32_t sx = self_xy & 0xFFFFu, sy = self_xy >> 16;
    if (cid >= s_rows) {
        return;
    }
#if !defined(IS_WRITER)
    cb_reserve_back(cb_in, 4);
#endif
    const uint32_t ib       = get_write_ptr(cb_in);
    const uint32_t buf_sc   = ib;               // 64 B
    const uint32_t buf_bs   = ib + 64u;         // 64 B
    const uint32_t buf_mm   = ib + 128u;        // 4 * 64 B = 256 B
    const uint32_t ob_pre   = ib + 384u;        // 4 * 32 B = 128 B
    const uint32_t ob_post  = ib + 512u;        // 4 * 32 B = 128 B
    const uint32_t ob_comb  = ib + 640u;        // 128 B
    const uint32_t buf_meta = ib + 768u;        // 64 B
    const uint32_t buf_ms   = ib + 1024u;       // up to 64 * 64 B = 4096 B

    const uint32_t r_tok  = cid;
    const uint32_t f0_off = (r_tok < 16u ? 0u : 1024u) + (r_tok & 15u) * 32u;
    volatile tt_l1_ptr uint32_t* sem0   = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem1   = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint16_t* meta16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_meta);

#if !defined(IS_WRITER)
    (void)prea;
    (void)posta;
    (void)n_cores;
    noc_async_read(scalea.get_noc_addr(0),        buf_sc,       32u);
    noc_async_read(scalea.get_noc_addr(0) + 512u, buf_sc + 32u, 32u);
    noc_async_read(basea.get_noc_addr(0),         buf_bs,       32u);
    noc_async_read(basea.get_noc_addr(0) + 512u,  buf_bs + 32u, 32u);
    if (ms_pages == 128u) {
        for (uint32_t k = 0; k < 32u; ++k) {
            noc_async_read(msa.get_noc_addr(k), buf_ms + k * 64u, 64u);
        }
    } else if (ms_pages > 1u) {
        const uint32_t ms_half = ms_pages >> 1;
        for (uint32_t k = 0; k < ms_half; ++k) {
            noc_async_read(msa.get_noc_addr(k), buf_ms + k * 32u, 32u);
        }
    } else {
        noc_async_read(msa.get_noc_addr(0) + f0_off, buf_ms, 32u);
    }
    for (uint32_t k = 0; k < 2u; ++k) {
        const uint64_t mn = mm4a.get_noc_addr(k) + f0_off;
        noc_async_read(mn,        buf_mm + k * 64u,       32u);
        noc_async_read(mn + 512u, buf_mm + k * 64u + 32u, 32u);
    }
    noc_async_read_barrier();

    noc_semaphore_wait(sem0, 1u);
    noc_semaphore_set(sem0, 0u);
    invalidate_l1_cache();

    float ms_val = 0.0f;
    if (ms_pages == 1u) {
        volatile tt_l1_ptr uint16_t* ms_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_ms);
        ms_val = bf16_to_f32(ms_p[0]);
    } else {
        volatile tt_l1_ptr uint32_t* p32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_ms);
        const float sum_sq = sum_nonneg_f32(p32 + r_tok, 8u, ms_pages);
        ms_val = bf16_to_f32(f32_to_bf16(sum_sq * (1.0f / 20480.0f)));
    }
    const uint16_t inv_rms_b = f32_to_bf16(fast_rsqrt(ms_val));
    meta16[0] = inv_rms_b;
    noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(1)), 1);
    noc_async_atomic_barrier();

    volatile tt_l1_ptr uint16_t* sc_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_sc);
    volatile tt_l1_ptr uint16_t* bs_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_bs);
    volatile tt_l1_ptr uint16_t* mm0  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_mm + 0 * 64u);
    volatile tt_l1_ptr uint16_t* mm1  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_mm + 1 * 64u);
    volatile tt_l1_ptr uint16_t* mm2  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_mm + 2 * 64u);
    volatile tt_l1_ptr uint16_t* mm3  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_mm + 3 * 64u);

    int32_t vc[16];
    for (uint32_t i = 0; i < 16u; ++i) {
        const uint32_t c      = 8u + i;
        const uint16_t s4_b   = sum4_bf16(mm0[c], mm1[c], mm2[c], mm3[c]);
        const uint16_t norm_b = bf16_mul_bf16(s4_b, inv_rms_b);
        const uint16_t m_bf16 = bf16_add_bf16(bf16_mul_bf16(norm_b, sc_p[c]), bs_p[c]);
        vc[i] = bf16_to_q20(m_bf16);
    }

    uint32_t m[4][4];
    for (uint32_t r = 0; r < 4u; ++r) {
        int32_t row_max = vc[r * 4];
        for (uint32_t c = 1; c < 4u; ++c) {
            if (vc[r * 4 + c] > row_max) row_max = vc[r * 4 + c];
        }
        uint32_t e[4], sum_e = 0;
        for (uint32_t c = 0; c < 4u; ++c) {
            e[c] = exp_neg_q20(vc[r * 4 + c] - row_max);
            sum_e += e[c];
        }
        uint64_t recip = recip40(sum_e ? sum_e : 1u);
        for (uint32_t c = 0; c < 4u; ++c) {
            uint32_t sm_q = qdiv(e[c], recip);
            uint16_t sm_b = q20_to_bf16(sm_q);
            uint32_t sm_round = to_q20(((uint32_t)sm_b) << 16);
            uint16_t sm_eps_b = (sm_round == 0) ? 0x3586u : q20_to_bf16(sm_round + EPS_Q);
            m[r][c] = to_q20(((uint32_t)sm_eps_b) << 16);
        }
    }

    for (uint32_t it = 0; it < 2 * iters - 1; ++it) {
        const bool cols = (it & 1) == 0;
        for (uint32_t a = 0; a < 4u; ++a) {
            uint32_t s = EPS_Q;
            for (uint32_t b = 0; b < 4u; ++b) s += cols ? m[b][a] : m[a][b];
            const uint64_t recip = recip40(s);
            for (uint32_t b = 0; b < 4u; ++b) {
                if (cols) m[b][a] = qdiv(m[b][a], recip); else m[a][b] = qdiv(m[a][b], recip);
            }
        }
    }

    volatile tt_l1_ptr uint16_t* comb16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ob_comb);
    for (uint32_t r = 0; r < 4u; ++r) {
        for (uint32_t c = 0; c < 4u; ++c) {
            comb16[c * 16u + r] = q20_to_bf16(m[r][c]);
        }
    }
    noc_async_write(ob_comb, comba.get_noc_addr(0) + r_tok * 128u, 128u);
    noc_async_write_barrier();
#else
    (void)scalea;
    (void)basea;
    (void)comba;
    (void)iters;
    (void)n_cores;
    if (ms_pages == 128u) {
        for (uint32_t k = 32u; k < 64u; ++k) {
            noc_async_read(msa.get_noc_addr(k), buf_ms + k * 64u, 64u);
        }
    } else if (ms_pages > 1u) {
        for (uint32_t k = (ms_pages >> 1); k < ms_pages; ++k) {
            noc_async_read(msa.get_noc_addr(k), buf_ms + k * 32u, 32u);
        }
    }
    for (uint32_t k = 2u; k < 4u; ++k) {
        const uint64_t mn = mm4a.get_noc_addr(k) + f0_off;
        noc_async_read(mn,        buf_mm + k * 64u,       32u);
        noc_async_read(mn + 512u, buf_mm + k * 64u + 32u, 32u);
    }
    volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob_pre);
    for (uint32_t i = 0; i < 96u; ++i) z32[i] = 0u;
    noc_async_read_barrier();

    noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(0)), 1);
    noc_async_atomic_barrier();
    noc_semaphore_wait(sem1, 1u);
    noc_semaphore_set(sem1, 0u);
    invalidate_l1_cache();

    const uint16_t inv_rms_b = meta16[0];
    volatile tt_l1_ptr uint16_t* sc_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_sc);
    volatile tt_l1_ptr uint16_t* bs_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_bs);
    volatile tt_l1_ptr uint16_t* mm0  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_mm + 0 * 64u);
    volatile tt_l1_ptr uint16_t* mm1  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_mm + 1 * 64u);
    volatile tt_l1_ptr uint16_t* mm2  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_mm + 2 * 64u);
    volatile tt_l1_ptr uint16_t* mm3  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_mm + 3 * 64u);

    int32_t vp[8];
    for (uint32_t c = 0; c < 8u; ++c) {
        const uint16_t s4_b   = sum4_bf16(mm0[c], mm1[c], mm2[c], mm3[c]);
        const uint16_t norm_b = bf16_mul_bf16(s4_b, inv_rms_b);
        const uint16_t m_bf16 = bf16_add_bf16(bf16_mul_bf16(norm_b, sc_p[c]), bs_p[c]);
        vp[c] = bf16_to_q20(m_bf16);
    }
    for (uint32_t k = 0; k < 4u; ++k) {
        volatile tt_l1_ptr uint16_t* pre16  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ob_pre  + k * 32u);
        volatile tt_l1_ptr uint16_t* post16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ob_post + k * 32u);

        uint32_t sq0 = sigmoid_q20(vp[k]);
        uint16_t sb0 = q20_to_bf16(sq0);
        uint32_t sq0_round = to_q20(((uint32_t)sb0) << 16);
        pre16[0] = (sq0_round == 0) ? 0x3586u : q20_to_bf16(sq0_round + EPS_Q);

        uint32_t sq1 = sigmoid_q20(vp[4 + k]);
        uint16_t sb1 = q20_to_bf16(sq1);
        uint32_t sq1_round = to_q20(((uint32_t)sb1) << 16);
        post16[0] = q20_to_bf16(sq1_round << 1);

        noc_async_write(ob_pre  + k * 32u, prea.get_noc_addr(k)  + f0_off, 32u);
        noc_async_write(ob_post + k * 32u, posta.get_noc_addr(k) + f0_off, 32u);
    }
    noc_async_write_barrier();
#endif
    (void)cb_out;
#else
    cb_reserve_back(cb_in, 4);
    const uint32_t ib      = get_write_ptr(cb_in);
    const uint32_t buf_sc  = ib;               // 64 B
    const uint32_t buf_bs  = ib + 64u;         // 64 B
    const uint32_t buf_mm  = ib + 128u;        // 4 * 64 B = 256 B
    const uint32_t ob_pre  = ib + 384u;        // 4 * 32 B = 128 B
    const uint32_t ob_post = ib + 512u;        // 4 * 32 B = 128 B
    const uint32_t ob_comb = ib + 640u;        // 128 B
    const uint32_t buf_ms  = ib + 1024u;       // up to 80 * 32 B = 2560 B

    noc_async_read(scalea.get_noc_addr(0),        buf_sc,       32u);
    noc_async_read(scalea.get_noc_addr(0) + 512u, buf_sc + 32u, 32u);
    noc_async_read(basea.get_noc_addr(0),         buf_bs,       32u);
    noc_async_read(basea.get_noc_addr(0) + 512u,  buf_bs + 32u, 32u);
    if (ms_pages == 128u) {
        for (uint32_t k = 0; k < 64u; ++k) {
            noc_async_read(msa.get_noc_addr(k), buf_ms + k * 64u, 64u);
        }
    } else if (ms_pages > 1u) {
        for (uint32_t k = 0; k < ms_pages; ++k) {
            noc_async_read(msa.get_noc_addr(k), buf_ms + k * 32u, 32u);
        }
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* sc_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_sc);
    volatile tt_l1_ptr uint16_t* bs_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_bs);

    for (uint32_t r_tok = cid; r_tok < s_rows; r_tok += n_cores) {
        const uint32_t f0_off = (r_tok < 16u ? 0u : 1024u) + (r_tok & 15u) * 32u;
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint64_t mn = mm4a.get_noc_addr(k) + f0_off;
            noc_async_read(mn,        buf_mm + k * 64u,       32u);
            noc_async_read(mn + 512u, buf_mm + k * 64u + 32u, 32u);
        }
        if (ms_pages == 1u) {
            noc_async_read(msa.get_noc_addr(0) + f0_off, buf_ms, 32u);
        }
        volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob_pre);
        for (uint32_t i = 0; i < 96u; ++i) z32[i] = 0u;
        noc_async_read_barrier();

        float ms_val = 0.0f;
        if (ms_pages == 1u) {
            volatile tt_l1_ptr uint16_t* ms_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_ms);
            ms_val = bf16_to_f32(ms_p[0]);
        } else {
            volatile tt_l1_ptr uint32_t* p32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_ms);
            const float sum_sq = sum_nonneg_f32(p32 + r_tok, 8u, ms_pages);
            ms_val = bf16_to_f32(f32_to_bf16(sum_sq * (1.0f / 20480.0f)));
        }
        const uint16_t inv_rms_b = f32_to_bf16(fast_rsqrt(ms_val));

        volatile tt_l1_ptr uint16_t* mm0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_mm + 0 * 64u);
        volatile tt_l1_ptr uint16_t* mm1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_mm + 1 * 64u);
        volatile tt_l1_ptr uint16_t* mm2 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_mm + 2 * 64u);
        volatile tt_l1_ptr uint16_t* mm3 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_mm + 3 * 64u);

        int32_t v[24];
        for (uint32_t c = 0; c < 24u; ++c) {
            const uint16_t s4_b   = sum4_bf16(mm0[c], mm1[c], mm2[c], mm3[c]);
            const uint16_t norm_b = bf16_mul_bf16(s4_b, inv_rms_b);
            const uint16_t m_bf16 = bf16_add_bf16(bf16_mul_bf16(norm_b, sc_p[c]), bs_p[c]);
            v[c] = bf16_to_q20(m_bf16);
        }

        for (uint32_t k = 0; k < 4u; ++k) {
            volatile tt_l1_ptr uint16_t* pre16  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ob_pre  + k * 32u);
            volatile tt_l1_ptr uint16_t* post16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ob_post + k * 32u);

            uint32_t sq0 = sigmoid_q20(v[k]);
            uint16_t sb0 = q20_to_bf16(sq0);
            uint32_t sq0_round = to_q20(((uint32_t)sb0) << 16);
            pre16[0] = (sq0_round == 0) ? 0x3586u : q20_to_bf16(sq0_round + EPS_Q);

            uint32_t sq1 = sigmoid_q20(v[4 + k]);
            uint16_t sb1 = q20_to_bf16(sq1);
            uint32_t sq1_round = to_q20(((uint32_t)sb1) << 16);
            post16[0] = q20_to_bf16(sq1_round << 1);
        }

        uint32_t m[4][4];
        for (uint32_t r = 0; r < 4u; ++r) {
            int32_t row_max = v[8 + r * 4];
            for (uint32_t c = 1; c < 4u; ++c) {
                if (v[8 + r * 4 + c] > row_max) row_max = v[8 + r * 4 + c];
            }
            uint32_t e[4], sum_e = 0;
            for (uint32_t c = 0; c < 4u; ++c) {
                e[c] = exp_neg_q20(v[8 + r * 4 + c] - row_max);
                sum_e += e[c];
            }
            uint64_t recip = recip40(sum_e ? sum_e : 1u);
            for (uint32_t c = 0; c < 4u; ++c) {
                uint32_t sm_q = qdiv(e[c], recip);
                uint16_t sm_b = q20_to_bf16(sm_q);
                uint32_t sm_round = to_q20(((uint32_t)sm_b) << 16);
                uint16_t sm_eps_b = (sm_round == 0) ? 0x3586u : q20_to_bf16(sm_round + EPS_Q);
                m[r][c] = to_q20(((uint32_t)sm_eps_b) << 16);
            }
        }

        for (uint32_t it = 0; it < 2 * iters - 1; ++it) {
            const bool cols = (it & 1) == 0;
            for (uint32_t a = 0; a < 4u; ++a) {
                uint32_t s = EPS_Q;
                for (uint32_t b = 0; b < 4u; ++b) s += cols ? m[b][a] : m[a][b];
                const uint64_t recip = recip40(s);
                for (uint32_t b = 0; b < 4u; ++b) {
                    if (cols) m[b][a] = qdiv(m[b][a], recip); else m[a][b] = qdiv(m[a][b], recip);
                }
            }
        }

        volatile tt_l1_ptr uint16_t* comb16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ob_comb);
        for (uint32_t r = 0; r < 4u; ++r) {
            for (uint32_t c = 0; c < 4u; ++c) {
                comb16[c * 16u + r] = q20_to_bf16(m[r][c]);
            }
        }

        for (uint32_t k = 0; k < 4u; ++k) {
            noc_async_write(ob_pre  + k * 32u, prea.get_noc_addr(k)  + f0_off, 32u);
            noc_async_write(ob_post + k * 32u, posta.get_noc_addr(k) + f0_off, 32u);
        }
        noc_async_write(ob_comb, comba.get_noc_addr(0) + r_tok * 128u, 128u);
        noc_async_write_barrier();
    }
    (void)cb_out;
#endif
}
#else
void kernel_main() {
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t iters = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3);          // number of [4,4] matrices = tiles (pages), processed in turn
    constexpr uint32_t PAGE = 4096, cb_in = 0, cb_out = 16, EPS_Q = 1;   // 1e-6 * 2^20 ~= 1
    constexpr auto i_args = TensorAccessorArgs<0>();
    constexpr auto o_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    const auto ia = TensorAccessor(i_args, in_addr, PAGE);
    const auto oa = TensorAccessor(o_args, out_addr, PAGE);

    cb_reserve_back(cb_in, 1);
    const uint32_t ib = get_write_ptr(cb_in);
    cb_reserve_back(cb_out, 1);
    const uint32_t ob = get_write_ptr(cb_out);
    for (uint32_t page = 0; page < n; ++page) {
    noc_async_read_page(page, ia, ib);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ib);

    uint32_t m[4][4];
    for (uint32_t r = 0; r < 4; ++r)
        for (uint32_t c = 0; c < 4; ++c) m[r][c] = to_q20(in[r * 16 + c]);

    for (uint32_t it = 0; it < 2 * iters - 1; ++it) {
        const bool cols = (it & 1) == 0;                // starts with a COLUMN normalization
        for (uint32_t a = 0; a < 4; ++a) {
            uint32_t s = EPS_Q;
            for (uint32_t b = 0; b < 4; ++b) s += cols ? m[b][a] : m[a][b];
            const uint64_t recip = recip40(s);
            for (uint32_t b = 0; b < 4; ++b) {
                if (cols) m[b][a] = qdiv(m[b][a], recip); else m[a][b] = qdiv(m[a][b], recip);
            }
        }
    }

    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob);
    for (uint32_t i = 0; i < 1024; ++i) out[i] = 0;
    for (uint32_t r = 0; r < 4; ++r)
        for (uint32_t c = 0; c < 4; ++c) out[r * 16 + c] = from_q20(m[r][c]);
    noc_async_write_page(page, oa, ob);
    noc_async_write_barrier();
    }
}
#endif
