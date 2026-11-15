// SPDX-License-Identifier: Apache-2.0
// Fused 40-core x 2-RISC (80 workers, 2 col tiles/worker) s=1 mHC stream kernels on Wormhole B0.
// Uses hardware integer Q16 arithmetic for normal channels (|x| < 512) and exact IEEE-754 float32
// for massive-activation channels (|x| >= 512, 1-2 channels out of 5120).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#if defined(FAST_CLZ)
// MK_GLUE: count leading zeros inline (rv32im has no clz instruction; __builtin_clz is a libgcc call per conversion)
static inline uint32_t clz32(uint32_t x) {           // x != 0
    uint32_t n = 0;
    if (!(x & 0xFFFF0000u)) { n += 16; x <<= 16; }
    if (!(x & 0xFF000000u)) { n += 8; x <<= 8; }
    if (!(x & 0xF0000000u)) { n += 4; x <<= 4; }
    if (!(x & 0xC0000000u)) { n += 2; x <<= 2; }
    if (!(x & 0x80000000u)) { n += 1; }
    return n;
}
static inline uint32_t clz64(uint64_t x) {           // x != 0
    const uint32_t hi = (uint32_t)(x >> 32);
    return hi ? clz32(hi) : 32u + clz32((uint32_t)x);
}
#define CLZ32(x) clz32(x)
#define CLZ64(x) clz64(x)
#else
#define CLZ32(x) ((uint32_t)__builtin_clz(x))
#define CLZ64(x) ((uint32_t)__builtin_clzll(x))
#endif

static inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v = { ((uint32_t)b) << 16 };
    return v.f;
}

static inline uint16_t f32_to_bf16(float f) {
    union { float f; uint32_t u; } v = { f };
    return (uint16_t)((v.u + 0x7FFFu + ((v.u >> 16) & 1u)) >> 16);
}

static inline uint32_t f32_to_bits(float f) {
    union { float f; uint32_t u; } v = { f };
    return v.u;
}

static inline float q24_u64_to_f32(uint64_t v) {
    if (v == 0) return 0.0f;
    uint32_t lz = CLZ64(v);
    uint32_t p = 63u - lz; // MSB at bit p, value = v * 2^-24
    uint32_t man = (p >= 23u) ? (uint32_t)(v >> (p - 23u)) : (uint32_t)(v << (23u - p));
    uint32_t exp = p + 103u; // p - 24 + 127
    union { uint32_t u; float f; } u2f = { (exp << 23) | (man & 0x7FFFFFu) };
    return u2f.f;
}

static inline int32_t bf16_to_q16(uint16_t b) {
    uint32_t e = (b >> 7) & 0xFFu;
    if (e < 104u) return 0;
    uint32_t m = (b & 0x7Fu) | 0x80u; // value = m * 2^(e - 134); Q16 = m * 2^(e - 118)
    int32_t q = (e >= 118u) ? (int32_t)(m << (e - 118u)) : (int32_t)(m >> (118u - e));
    return (b & 0x8000u) ? -q : q;
}

static inline uint16_t q16_to_bf16(int32_t q) {
    if (q == 0) return 0;
    uint32_t sign = 0, u = (uint32_t)q;
    if (q < 0) { sign = 0x80000000u; u = 0u - u; }
    uint32_t p = 31u - CLZ32(u);
    uint32_t man = (p >= 23u) ? (u >> (p - 23u)) : (u << (23u - p));
    uint32_t f32 = sign | ((p + 111u) << 23) | (man & 0x7FFFFFu);
    return (uint16_t)((f32 + 0x7FFFu + ((f32 >> 16) & 1u)) >> 16);
}

#if defined(__riscv) && defined(__riscv_mul)
static inline int64_t mul_s32(int32_t a, int32_t b) {
    uint32_t lo;
    int32_t hi;
    __asm__("mul %0, %2, %3\n\tmulh %1, %2, %3" : "=&r"(lo), "=r"(hi) : "r"(a), "r"(b));
    return ((int64_t)hi << 32) | (uint64_t)lo;
}
static inline int32_t q16_mul(int32_t a, int32_t b) {
    uint32_t lo;
    int32_t hi;
    __asm__("mul %0, %2, %3\n\tmulh %1, %2, %3" : "=&r"(lo), "=r"(hi) : "r"(a), "r"(b));
    return (int32_t)((lo >> 16) | ((uint32_t)hi << 16));
}
static inline uint64_t q16_sq_q24(int32_t x) {
    uint32_t lo, hi;
    __asm__("mul %0, %2, %2\n\tmulh %1, %2, %2" : "=&r"(lo), "=r"(hi) : "r"(x));
    return (((uint64_t)hi << 24) | (lo >> 8));
}
#else
static inline int64_t mul_s32(int32_t a, int32_t b) {
    return (int64_t)a * (int64_t)b;
}
static inline int32_t q16_mul(int32_t a, int32_t b) {
    return (int32_t)(((int64_t)a * (int64_t)b) >> 16);
}
static inline uint64_t q16_sq_q24(int32_t x) {
    return (uint64_t)(((int64_t)x * (int64_t)x) >> 8);
}
#endif

static inline int32_t q16_round_bf16(int32_t q) {
    return bf16_to_q16(q16_to_bf16(q));
}

#if defined(FAST_RND)
// MK_GLUE: q16 -> bf16 rounding in the integer domain, bit-identical to bf16_to_q16(q16_to_bf16(q)) (same 24-bit
// truncation, then round-to-nearest-even at the 8th significant bit), returning the rounded Q16 value and (rq16b)
// the bf16 bits, without building an fp32 word and converting back.
static inline int32_t rq16b(int32_t q, uint16_t* bits) {
    if (q == 0) { *bits = 0; return 0; }
    uint32_t sgn = 0, u = (uint32_t)q;
    if (q < 0) { sgn = 1; u = 0u - u; }
    uint32_t p = 31u - CLZ32(u);
    if (p > 23u) u &= ~((1u << (p - 23u)) - 1u);
    if (p > 7u) {
        const uint32_t drop = p - 7u;
        u = ((u + (1u << (drop - 1u)) - 1u + ((u >> drop) & 1u)) >> drop) << drop;
        if (u >> (p + 1u)) p += 1u;
    }
    const uint32_t man = p >= 7u ? (u >> (p - 7u)) : (u << (7u - p));
    *bits = (uint16_t)((sgn << 15) | ((p + 111u) << 7) | (man & 0x7Fu));
    return sgn ? -(int32_t)u : (int32_t)u;
}
static inline int32_t rq16(int32_t q) {
    if (q == 0) return 0;
    uint32_t sgn = 0, u = (uint32_t)q;
    if (q < 0) { sgn = 1; u = 0u - u; }
    const uint32_t p = 31u - CLZ32(u);
    if (p > 23u) u &= ~((1u << (p - 23u)) - 1u);
    if (p > 7u) {
        const uint32_t drop = p - 7u;
        u = ((u + (1u << (drop - 1u)) - 1u + ((u >> drop) & 1u)) >> drop) << drop;
    }
    return sgn ? -(int32_t)u : (int32_t)u;
}
#endif

#if defined(GLUE_TS)
// timing experiments only: low 32 bits of the wall clock at the worker's phase boundaries, written to words 16..23 of
// its partial page (start, stream done, hsq sent, proj sent, go received, end)
static uint32_t g_ts[8];
static uint32_t g_nts = 0;
#define TS() do { if (g_nts < 8) g_ts[g_nts++] = (uint32_t)get_timestamp(); } while (0)
#else
#define TS() do { } while (0)
#endif
#if defined(ROW0_IO)
// MK_GLUE_ROW0 (s = 1): only row 0 of a bf16 tile carries the token: face 0 row 0 (32 B at 0) and face 1 row 0 (32 B at
// 512). Reads and writes move those 64 B instead of the 2 KB page; the other rows of the L1 copy stay stale (every
// consumer here, including the TRISC projection's row 0, depends on row 0 only).
#define R0_READ(page, ac, dst) do { noc_async_read((ac).get_noc_addr((page), 0), (dst), 32); \
        noc_async_read((ac).get_noc_addr((page), 512), (dst) + 512, 32); } while (0)
#define R0_WRITE(page, ac, src) do { noc_async_write((src), (ac).get_noc_addr((page), 0), 32); \
        noc_async_write((src) + 512, (ac).get_noc_addr((page), 512), 32); } while (0)
#define R0_SMALL(page, ac, dst, n) noc_async_read((ac).get_noc_addr((page), 0), (dst), (n))
#elif defined(SROWS_IO)
#define R0_READ(page, ac, dst) do { const uint32_t _nb = s_rows * 32u; \
        noc_async_read((ac).get_noc_addr((page), 0), (dst), _nb); \
        noc_async_read((ac).get_noc_addr((page), 512), (dst) + 512, _nb); } while (0)
#define R0_WRITE(page, ac, src) do { const uint32_t _nb = s_rows * 32u; \
        noc_async_write((src), (ac).get_noc_addr((page), 0), _nb); \
        noc_async_write((src) + 512, (ac).get_noc_addr((page), 512), _nb); } while (0)
#define R0_SMALL(page, ac, dst, n) noc_async_read((ac).get_noc_addr((page), 0), (dst), s_rows * (n))
#else
#define R0_READ(page, ac, dst) noc_async_read_page((page), (ac), (dst))
#define R0_WRITE(page, ac, src) noc_async_write_page((page), (ac), (src))
#define R0_SMALL(page, ac, dst, n) noc_async_read_page((page), (ac), (dst))
#endif
#define MG_READ(page, ac, dst, off_b, len_b) do { \
        noc_async_read((ac).get_noc_addr((page), (off_b)),        (dst) + (off_b),        (len_b)); \
        noc_async_read((ac).get_noc_addr((page), 512u + (off_b)), (dst) + 512u + (off_b), (len_b)); } while (0)
#define MG_WRITE(page, ac, src, off_b, len_b) do { \
        noc_async_write((src) + (off_b),        (ac).get_noc_addr((page), (off_b)),        (len_b)); \
        noc_async_write((src) + 512u + (off_b), (ac).get_noc_addr((page), 512u + (off_b)), (len_b)); } while (0)

#if defined(HSQ)
// MK_GLUE: also accumulate sum(h_pre^2) of the bf16 h_pre this worker writes (word 8 + r of its partial page), so the
// rms_norm of h_pre can be applied by mhc_glue.cpp MODE_NORM without a stock rms_norm launch.
#define HSQ_ACC(r, hb) do { const uint16_t _hb = (hb); \
        if ((_hb & 0x7FFFu) >= 0x4500u) { const float _hf = bf16_to_f32(_hb); hsq_big[r] += _hf * _hf; } \
        else { const int32_t _hq = bf16_to_q16(_hb); hsq_q24[r] += (uint64_t)(((int64_t)_hq * (int64_t)_hq) >> 8); } } while (0)
#define HSQ_DECL uint64_t hsq_q24[8] = {0, 0, 0, 0, 0, 0, 0, 0}; float hsq_big[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#define HSQ_STORE(ms32, r) ms32[8u + (r)] = f32_to_bits(q24_u64_to_f32(hsq_q24[r]) + hsq_big[r])
#else
#define HSQ_ACC(r, hb) do { } while (0)
#define HSQ_DECL
#define HSQ_STORE(ms32, r) do { } while (0)
#endif

#if defined(NORM_SYNC)
// MK_GLUE norm sync (s = 1, needs HSQ): every worker sends sum(h_pre^2) of its 2 column tiles to the hub core (a 32 B
// slot in the hub's CB 2, then semaphore 0 on the hub), the hub (mhc_glue.cpp MODE_HUB) answers with
// inv = rsqrt(mean + 1e-20) in word 0 of every worker core's CB 2 (then semaphore 1), and the worker writes
// h = bf16(h_pre * inv * w) (and float(h)) for its columns. Replaces the h_pre write + a separate rms_norm launch.
#define NS_CB 2
static inline float ns_bits_f32(uint32_t u) {
    union { uint32_t u; float f; } v = { u };
    return v.f;
}
static inline void ns_wait(volatile tt_l1_ptr uint32_t* p, uint32_t v) {
    const uint64_t t0 = get_timestamp();
    while (*p < v) {                                     // deadman: never hang the board on a lost increment
        if (get_timestamp() - t0 > 1000000000ull) return;
        invalidate_l1_cache();
    }
    invalidate_l1_cache();
}
#if defined(FAST_NORM)
// bf16(fp32(fp32(h * inv) * w)) with IEEE round-to-nearest-even at each step, in integers (bit-identical to the soft-float
// expression it replaces, ~5x cheaper): an 8 x 24-bit and a 24 x 8-bit mantissa product, each < 2^32.
static inline uint32_t fn_rne(uint32_t p, uint32_t sh) {
    return (p + (1u << (sh - 1u)) - 1u + ((p >> sh) & 1u)) >> sh;
}
static inline uint16_t fn_mul3(uint16_t hb, uint32_t inv_m, int32_t inv_e, uint16_t wb) {
    const uint32_t e1 = (hb >> 7) & 0xFFu, e2 = (wb >> 7) & 0xFFu;
    const uint16_t sgn = (uint16_t)((hb ^ wb) & 0x8000u);
    if (e1 == 0 || e2 == 0) return sgn;                         // zero (no denormals in these streams)
    const uint32_t m1 = (hb & 0x7Fu) | 0x80u, m2 = (wb & 0x7Fu) | 0x80u;
    uint32_t p = m1 * inv_m;                                    // [2^30, 2^32)
    int32_t e = (int32_t)e1 + inv_e - 127;
    uint32_t t;
    if (p & 0x80000000u) { t = fn_rne(p, 8); e += 1; } else { t = fn_rne(p, 7); }
    if (t >> 24) { t >>= 1; e += 1; }                           // rounding carried to 2^24
    if (e <= -24) return sgn;                                   // first product flushed to zero
    p = t * m2;                                                 // [2^30, 2^32)
    e = e + (int32_t)e2 - 127;
    if (p & 0x80000000u) { t = fn_rne(p, 8); e += 1; } else { t = fn_rne(p, 7); }
    if (t >> 24) { t >>= 1; e += 1; }
    uint32_t b = fn_rne(t, 16);                                 // 24 -> 8 significant bits
    if (b >> 8) { b >>= 1; e += 1; }
    if (e <= 0) return sgn;                                     // underflow: flush to zero (no denormals)
    if (e >= 255) return (uint16_t)(sgn | 0x7F80u);             // overflow: inf, as the float expression gives
    return (uint16_t)(sgn | ((uint32_t)e << 7) | (b & 0x7Fu));
}
#endif
template <typename WA, typename HA, typename HA32>
inline void ns_tail(uint32_t wid, uint32_t c_start, float hsq, const uint16_t* hp_keep, uint32_t hub_xy,
                    const WA& wa, const HA& ha, const HA32& h32a, uint32_t h32_addr, uint32_t scratch,
                    float ms = 0.0f, bool fwd_proj = false, uint32_t h_cb = 0) {
    const uint32_t cb2 = get_write_ptr(NS_CB);           // same address on every core of the program
    volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    for (uint32_t t = 0; t < 2; ++t) {
        noc_async_read(wa.get_noc_addr(c_start + t, 0), scratch + 256 + t * 64, 32);
        noc_async_read(wa.get_noc_addr(c_start + t, 512), scratch + 256 + t * 64 + 32, 32);
    }
    sc[0] = f32_to_bits(hsq);
    sc[1] = f32_to_bits(ms);
    const uint32_t hx = hub_xy & 0xFFFFu, hy = hub_xy >> 16;
    noc_async_write(scratch, get_noc_addr(hx, hy, cb2 + wid * 32), 32);
    noc_async_write_barrier();                           // data before the increment (B13)
    noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(0)), 1);
    TS();
#if defined(PROJ_TRISC)
    if (fwd_proj) {                                      // this core's 24 projection partials (row 0 of the fp32 tile)
        cb_wait_front(16, 1);
        const uint32_t rp = get_read_ptr(16);
        const uint32_t slot = cb2 + 2560 + (wid >> 1) * 128;
        noc_async_write(rp, get_noc_addr(hx, hy, slot), 64);
        noc_async_write(rp + 1024, get_noc_addr(hx, hy, slot + 64), 64);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(2)), 1);
        cb_pop_front(16, 1);
    }
    TS();
#else
    (void)fwd_proj;
#endif
    noc_async_read_barrier();
#if defined(ROUTER_TRISC)
    if (h_cb != 0) cb_push_back(h_cb + 2, 24);              // the router weight CB (9 / 10) is h_cb + 2
#endif
    ns_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
    TS();
    const float inv = ns_bits_f32(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb2)[0]);
    volatile tt_l1_ptr uint16_t* wv = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + 256);
#if defined(FAST_NORM)
    const uint32_t inv_bits = f32_to_bits(inv);
    const uint32_t inv_m = (inv_bits & 0x7FFFFFu) | 0x800000u;
    const int32_t inv_e = (int32_t)((inv_bits >> 23) & 0xFFu);
#endif
    for (uint32_t t = 0; t < 2; ++t) {
        const uint32_t o = scratch + 512 + t * 192;
        volatile tt_l1_ptr uint16_t* o16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(o);
        volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(o + 64);
        for (uint32_t i = 0; i < 32; ++i) {
#if defined(FAST_NORM)
            const uint16_t b = fn_mul3(hp_keep[t * 32 + i], inv_m, inv_e, wv[t * 32 + i]);
#else
            const uint16_t b = f32_to_bf16((bf16_to_f32(hp_keep[t * 32 + i]) * inv) * bf16_to_f32(wv[t * 32 + i]));
#endif
            o16[i] = b;
            o32[i] = ((uint32_t)b) << 16;
        }
#if defined(ROUTER_TRISC)
        if (h_cb != 0) {                                 // h as a bf16 tile (row 0) for the TRISC router partial
            if (t == 0) cb_reserve_back(h_cb, 2);
            volatile tt_l1_ptr uint16_t* ht = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(h_cb) + t * 2048);
            for (uint32_t i = 0; i < 16; ++i) { ht[i] = o16[i]; ht[256 + i] = o16[16 + i]; }
            if (t == 1) cb_push_back(h_cb, 2);
        }
#else
        (void)h_cb;
#endif
        const uint32_t c = c_start + t;
        noc_async_write(o, ha.get_noc_addr(c, 0), 32);
        noc_async_write(o + 32, ha.get_noc_addr(c, 512), 32);
        if (h32_addr != 0) {
            noc_async_write(o + 64, h32a.get_noc_addr(c, 0), 64);
            noc_async_write(o + 128, h32a.get_noc_addr(c, 1024), 64);
        }
    }
    noc_async_write_barrier();
    TS();
}
#define NS_KEEP(dc, hp16) do { for (uint32_t _f = 0; _f < 2; ++_f) for (uint32_t _c = 0; _c < 16; ++_c) \
        hp_keep[(dc) * 32 + _f * 16 + _c] = hp16[_f * 256 + _c]; } while (0)
#endif

void kernel_main() {
    constexpr uint32_t PAGE = 2048;
    constexpr uint32_t WT = 160; // 5120 / 32 = 160 tiles per HC copy
#if defined(IS_WRITER)
    constexpr uint32_t cb_id = 1;
    constexpr uint32_t is_writer = 1;
#else
    constexpr uint32_t cb_id = 0;
    constexpr uint32_t is_writer = 0;
#endif

#if defined(MODE_POST_PRE_MS)
    const uint32_t y_addr     = get_arg_val<uint32_t>(0);
    const uint32_t res_addr   = get_arg_val<uint32_t>(1);
    const uint32_t post_addr  = get_arg_val<uint32_t>(2);
    const uint32_t comb_addr  = get_arg_val<uint32_t>(3);
    const uint32_t pre_addr   = get_arg_val<uint32_t>(4);
    const uint32_t xout_addr  = get_arg_val<uint32_t>(5);
    const uint32_t hpre_addr  = get_arg_val<uint32_t>(6);
    const uint32_t ms_addr    = get_arg_val<uint32_t>(7);
    const uint32_t cid        = get_arg_val<uint32_t>(8); // 0..39
    const uint32_t s_rows     = get_arg_val<uint32_t>(9); // 1..8
    const uint32_t wid        = cid * 2u + is_writer;    // 0..79
    TS();
#if defined(NORM_SYNC)
    const uint32_t ns_hub_xy = get_arg_val<uint32_t>(10);
    const uint32_t ns_w_addr = get_arg_val<uint32_t>(11);
    const uint32_t ns_h_addr = get_arg_val<uint32_t>(12);
    const uint32_t ns_h32    = get_arg_val<uint32_t>(13);
#if defined(PROJ_TRISC)
    const uint32_t ns_fn     = get_arg_val<uint32_t>(14);
#endif
#if defined(ROUTER_TRISC)
    const uint32_t rt_w      = get_arg_val<uint32_t>(15);   // router weight [5120,384] (fp32 tiles, RW_PAGE bytes)
    const uint32_t rt_p      = get_arg_val<uint32_t>(16);   // router partials [1,40,1,384] fp32: page cid * 12 + nt
#endif
#endif

    constexpr auto y_args    = TensorAccessorArgs<0>();
    constexpr auto res_args  = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto post_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
    constexpr auto comb_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    constexpr auto pre_args  = TensorAccessorArgs<comb_args.next_compile_time_args_offset()>();
    constexpr auto xout_args = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    constexpr auto hpre_args = TensorAccessorArgs<xout_args.next_compile_time_args_offset()>();
    constexpr auto ms_args   = TensorAccessorArgs<hpre_args.next_compile_time_args_offset()>();

    const auto y_ac    = TensorAccessor(y_args, y_addr, PAGE);
    const auto res_ac  = TensorAccessor(res_args, res_addr, PAGE);
    const auto post_ac = TensorAccessor(post_args, post_addr, PAGE);
    const auto comb_ac = TensorAccessor(comb_args, comb_addr, PAGE);
    const auto pre_ac  = TensorAccessor(pre_args, pre_addr, PAGE);
    const auto xout_ac = TensorAccessor(xout_args, xout_addr, PAGE);
    const auto hpre_ac = TensorAccessor(hpre_args, hpre_addr, PAGE);
    const auto ms_ac   = TensorAccessor(ms_args, ms_addr, PAGE);
#if defined(NORM_SYNC)
    constexpr auto ns_w_args   = TensorAccessorArgs<ms_args.next_compile_time_args_offset()>();
    constexpr auto ns_h_args   = TensorAccessorArgs<ns_w_args.next_compile_time_args_offset()>();
    constexpr auto ns_h32_args = TensorAccessorArgs<ns_h_args.next_compile_time_args_offset()>();
    const auto ns_wa   = TensorAccessor(ns_w_args, ns_w_addr, PAGE);
    const auto ns_ha   = TensorAccessor(ns_h_args, ns_h_addr, PAGE);
    const auto ns_h32a = TensorAccessor(ns_h32_args, ns_h32, 2 * PAGE);
#if defined(PROJ_TRISC)
    constexpr auto ns_fn_args  = TensorAccessorArgs<ns_h32_args.next_compile_time_args_offset()>();
    const auto ns_fna  = TensorAccessor(ns_fn_args, ns_fn, PAGE);
#endif
#if defined(ROUTER_TRISC)
    constexpr auto rt_w_args = TensorAccessorArgs<ns_fn_args.next_compile_time_args_offset()>();
    constexpr auto rt_p_args = TensorAccessorArgs<rt_w_args.next_compile_time_args_offset()>();
    const auto rt_wa = TensorAccessor(rt_w_args, rt_w, RW_PAGE);
    const auto rt_pa = TensorAccessor(rt_p_args, rt_p, 4096);
#endif
    uint16_t hp_keep[64];
#endif

    cb_reserve_back(cb_id, 16);
    const uint32_t base_l1  = get_write_ptr(cb_id);
    const uint32_t buf_post = base_l1;                  // 4 pages (0..3)
    const uint32_t buf_pre  = base_l1 + 4 * PAGE;       // 4 pages (4..7)
    const uint32_t buf_comb = base_l1 + 8 * PAGE;       // 1 page  (8)
    const uint32_t buf_y    = base_l1 + 9 * PAGE;       // 1 page  (9)
    const uint32_t buf_res  = base_l1 + 10 * PAGE;      // 4 pages (10..13)
    const uint32_t buf_hpre = base_l1 + 14 * PAGE;      // 1 page  (14)
    const uint32_t buf_ms   = base_l1 + 15 * PAGE;      // 1 page  (15)

    for (uint32_t j = 0; j < 4; ++j) {
        R0_SMALL(j, post_ac, buf_post + j * PAGE, 32);
        R0_SMALL(j, pre_ac,  buf_pre  + j * PAGE, 32);
    }
    R0_SMALL(0, comb_ac, buf_comb, 128);
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* comb16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_comb);
#if !defined(SROWS_IO) && !defined(NORM_SYNC)
    volatile tt_l1_ptr uint32_t* hpre32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_hpre);
    for (uint32_t i = 0; i < 512; ++i) hpre32[i] = 0;
#endif

    uint64_t sum_sq_q24[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float big_sq[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    bool has_big[8] = {false, false, false, false, false, false, false, false};
    HSQ_DECL
    const uint32_t c_start = wid * 2u;
#if defined(PROJ_TRISC)
    // fn4 tiles of this worker's columns (copy i, column tile c: page i * 160 + c) for the TRISC projection, and the
    // stream tiles land in this worker's CB (3 reader / 4 writer) instead of the scratch pages
    constexpr uint32_t pt_cbx = is_writer ? 4 : 3, pt_cbf = is_writer ? 6 : 5;
    cb_reserve_back(pt_cbf, 8);
    const uint32_t pt_fbase = get_write_ptr(pt_cbf);
    for (uint32_t dc = 0; dc < 2; ++dc)
        for (uint32_t i = 0; i < 4; ++i) noc_async_read_page(i * WT + c_start + dc, ns_fna, pt_fbase + (dc * 4 + i) * PAGE);
    cb_reserve_back(pt_cbx, 8);
    const uint32_t pt_xbase = get_write_ptr(pt_cbx);
#endif
#if defined(ROUTER_TRISC)
    constexpr uint32_t rt_cbw = is_writer ? 10 : 9, rt_cbh = is_writer ? 8 : 7;
#endif
#if defined(TPOST)
    // ---- MK_GLUE_TPOST: the mHC post and pre on this core's TRISCs. Each worker stacks, per column tile, the four
    // residual rows and y into rows 0..4 of one tile (CB 11 / 12); the reader builds M (rows j: comb[j][0..3], post_j;
    // CB 13) and P (row 0: pre_0..3; CB 14). TRISCs: X = M S (row j = copy j of the new stream, CB 15) and
    // H = P X (row 0 = h_pre, CB 18), fp32 accumulation, bf16 out. Here: rows to DRAM, the stream and h_pre statistics.
    {
        constexpr uint32_t tp_cbs = is_writer ? 12 : 11;
        if (!is_writer) {
            cb_reserve_back(13, 1);
            cb_reserve_back(14, 1);
            const uint32_t mb = get_write_ptr(13), pb = get_write_ptr(14);
            volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mb);
            for (uint32_t i = 0; i < 512; ++i) z[i] = 0;
            z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pb);
            for (uint32_t i = 0; i < 512; ++i) z[i] = 0;
            volatile tt_l1_ptr uint16_t* m16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(mb);
            volatile tt_l1_ptr uint16_t* p16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pb);
            for (uint32_t j = 0; j < 4; ++j) {
                for (uint32_t i = 0; i < 4; ++i) m16[j * 16 + i] = comb16[j * 16 + i];
                m16[j * 16 + 4] = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_post + j * PAGE)[0];
                p16[j] = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_pre + j * PAGE)[0];
            }
            cb_push_back(13, 1);
            cb_push_back(14, 1);
        }
        cb_reserve_back(tp_cbs, 2);
        const uint32_t sbase = get_write_ptr(tp_cbs);
        volatile tt_l1_ptr uint32_t* zs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sbase);
        for (uint32_t i = 0; i < 1024; ++i) zs[i] = 0;
        for (uint32_t dc = 0; dc < 2; ++dc) {
            const uint32_t c = c_start + dc, S = sbase + dc * PAGE;
            for (uint32_t i = 0; i < 4; ++i) {
                noc_async_read(res_ac.get_noc_addr(i * WT + c, 0), S + i * 32, 32);
                noc_async_read(res_ac.get_noc_addr(i * WT + c, 512), S + 512 + i * 32, 32);
            }
            noc_async_read(y_ac.get_noc_addr(c, 0), S + 128, 32);
            noc_async_read(y_ac.get_noc_addr(c, 512), S + 512 + 128, 32);
        }
        noc_async_read_barrier();
        cb_push_back(tp_cbs, 2);
        cb_wait_front(15, 4);
        cb_wait_front(18, 4);
        const uint32_t xb = get_read_ptr(15), hb = get_read_ptr(18);
        for (uint32_t dc = 0; dc < 2; ++dc) {
            const uint32_t c = c_start + dc, t = is_writer * 2u + dc;
            const uint32_t X = xb + t * PAGE, H = hb + t * PAGE;
            for (uint32_t j = 0; j < 4; ++j) {
                noc_async_write(X + j * 32, xout_ac.get_noc_addr(j * WT + c, 0), 32);
                noc_async_write(X + 512 + j * 32, xout_ac.get_noc_addr(j * WT + c, 512), 32);
                // the projection's per-copy tile: row 0 <- row j of X
                volatile tt_l1_ptr uint32_t* src0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(X + j * 32);
                volatile tt_l1_ptr uint32_t* src1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(X + 512 + j * 32);
                volatile tt_l1_ptr uint32_t* dst0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pt_xbase + (dc * 4 + j) * PAGE);
                volatile tt_l1_ptr uint32_t* dst1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pt_xbase + (dc * 4 + j) * PAGE + 512);
                for (uint32_t k = 0; k < 8; ++k) { dst0[k] = src0[k]; dst1[k] = src1[k]; }
            }
            volatile tt_l1_ptr uint16_t* x16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(X);
            volatile tt_l1_ptr uint16_t* h16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(H);
            for (uint32_t face = 0; face < 2; ++face) {
                for (uint32_t col = 0; col < 16; ++col) {
                    for (uint32_t j = 0; j < 4; ++j) {
                        const uint16_t b = x16[face * 256u + j * 16u + col];
                        if ((b & 0x7FFFu) >= 0x4500u) {
                            const float f = bf16_to_f32(b);
                            has_big[0] = true;
                            big_sq[0] += f * f;
                        } else {
                            const int32_t q = bf16_to_q16(b);
                            sum_sq_q24[0] += (uint64_t)(((int64_t)q * (int64_t)q) >> 8);
                        }
                    }
                    const uint16_t hbv = h16[face * 256u + col];
                    hp_keep[dc * 32 + face * 16 + col] = hbv;
                    HSQ_ACC(0, hbv);
                }
            }
        }
        noc_async_write_barrier();
    }
#elif defined(MULTI_GRID64)
    (void)c_start;
    int32_t post_q[8][4], pre_q[8][4], comb_q[8][4][4];
    for (uint32_t r = 0; r < s_rows; ++r) {
        const uint32_t r_off = r * 16u;
        const uint32_t c_base = r * 64u;
        for (uint32_t j = 0; j < 4; ++j) {
            volatile tt_l1_ptr uint16_t* p_post = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_post + j * PAGE);
            volatile tt_l1_ptr uint16_t* p_pre  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_pre  + j * PAGE);
            post_q[r][j] = bf16_to_q16(p_post[r_off]);
            pre_q[r][j]  = bf16_to_q16(p_pre[r_off]);
            for (uint32_t i = 0; i < 4; ++i) {
                comb_q[r][j][i] = bf16_to_q16(comb16[c_base + j * 16 + i]);
            }
        }
    }
    const uint32_t total_items = WT * s_rows;
    uint32_t cur = (wid * total_items) >> 7;
    const uint32_t item_end = ((wid + 1u) * total_items) >> 7;
    while (cur < item_end) {
        const uint32_t c     = cur / s_rows;
        const uint32_t r0_c  = cur - c * s_rows;
        uint32_t r1_c        = r0_c + (item_end - cur);
        if (r1_c > s_rows) r1_c = s_rows;
        const uint32_t nr_c  = r1_c - r0_c;
        const uint32_t off_b = r0_c * 32u;
        const uint32_t len_b = nr_c * 32u;
        cur += nr_c;

        MG_READ(c, y_ac, buf_y, off_b, len_b);
        for (uint32_t i = 0; i < 4; ++i) {
            MG_READ(i * WT + c, res_ac, buf_res + i * PAGE, off_b, len_b);
        }
        noc_async_read_barrier();

        volatile tt_l1_ptr uint16_t* y16   = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_y);
        volatile tt_l1_ptr uint16_t* r0_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_res + 0 * PAGE);
        volatile tt_l1_ptr uint16_t* r1_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_res + 1 * PAGE);
        volatile tt_l1_ptr uint16_t* r2_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_res + 2 * PAGE);
        volatile tt_l1_ptr uint16_t* r3_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_res + 3 * PAGE);
        volatile tt_l1_ptr uint16_t* hp16  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_hpre);
        volatile tt_l1_ptr uint16_t* r_ptrs[4] = {r0_16, r1_16, r2_16, r3_16};

        for (uint32_t r = r0_c; r < r1_c; ++r) {
            const uint32_t r_off = r * 16u;
            const uint32_t c_base = r * 64u;
            const int32_t pv0 = post_q[r][0], pv1 = post_q[r][1], pv2 = post_q[r][2], pv3 = post_q[r][3];
            const int32_t qv0 = pre_q[r][0],  qv1 = pre_q[r][1],  qv2 = pre_q[r][2],  qv3 = pre_q[r][3];
            const int32_t post_vr[4] = {pv0, pv1, pv2, pv3};
            const int32_t pre_vr[4]  = {qv0, qv1, qv2, qv3};
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t base = face * 256u + r_off;
                for (uint32_t col = 0; col < 16; ++col) {
                    const uint32_t idx = base + col;
                    const uint16_t yb = y16[idx], b0 = r0_16[idx], b1 = r1_16[idx], b2 = r2_16[idx], b3 = r3_16[idx];
                    if (__builtin_expect(((yb & 0x7FFFu) >= 0x4500u) | ((b0 & 0x7FFFu) >= 0x4500u) | ((b1 & 0x7FFFu) >= 0x4500u) | ((b2 & 0x7FFFu) >= 0x4500u) | ((b3 & 0x7FFFu) >= 0x4500u), 0)) {
                        has_big[r] = true;
                        const float yf = bf16_to_f32(yb);
                        const float rf0 = bf16_to_f32(b0), rf1 = bf16_to_f32(b1), rf2 = bf16_to_f32(b2), rf3 = bf16_to_f32(b3);
                        float hp_f = 0.0f;
                        for (uint32_t j = 0; j < 4; ++j) {
                            volatile tt_l1_ptr uint16_t* p_post = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_post + j * PAGE);
                            volatile tt_l1_ptr uint16_t* p_pre  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_pre  + j * PAGE);
                            const float mixed = bf16_to_f32(comb16[c_base + j * 16 + 0]) * rf0
                                              + bf16_to_f32(comb16[c_base + j * 16 + 1]) * rf1
                                              + bf16_to_f32(comb16[c_base + j * 16 + 2]) * rf2
                                              + bf16_to_f32(comb16[c_base + j * 16 + 3]) * rf3;
                            const uint16_t x_b = f32_to_bf16(bf16_to_f32(p_post[r_off]) * yf + mixed);
                            r_ptrs[j][idx] = x_b;
                            const float xf = bf16_to_f32(x_b);
                            hp_f += bf16_to_f32(f32_to_bf16(xf * bf16_to_f32(p_pre[r_off])));
                            big_sq[r] += xf * xf;
                        }
                        hp16[idx] = f32_to_bf16(hp_f);
                    } else {
                        const int32_t y_q = bf16_to_q16(yb);
                        const int32_t r0  = bf16_to_q16(b0);
                        const int32_t r1  = bf16_to_q16(b1);
                        const int32_t r2  = bf16_to_q16(b2);
                        const int32_t r3  = bf16_to_q16(b3);

                        int32_t hp_acc = 0;
                        uint64_t sq_acc = 0;
                        #pragma GCC unroll 4
                        for (uint32_t j = 0; j < 4; ++j) {
                            const int64_t mixed64 = mul_s32(comb_q[r][j][0], r0) + mul_s32(comb_q[r][j][1], r1)
                                                  + mul_s32(comb_q[r][j][2], r2) + mul_s32(comb_q[r][j][3], r3)
                                                  + mul_s32(post_vr[j], y_q);
#if defined(FAST_RND)
                            uint16_t x_b;
                            const int32_t x_q = rq16b((int32_t)(mixed64 >> 16), &x_b);
                            r_ptrs[j][idx] = x_b;
                            hp_acc += rq16(q16_mul(x_q, pre_vr[j]));
#else
                            const uint16_t x_b = q16_to_bf16((int32_t)(mixed64 >> 16));
                            r_ptrs[j][idx] = x_b;
                            const int32_t x_q = bf16_to_q16(x_b);
                            hp_acc += q16_round_bf16(q16_mul(x_q, pre_vr[j]));
#endif
                            sq_acc += q16_sq_q24(x_q);
                        }
                        sum_sq_q24[r] += sq_acc;
#if defined(FAST_RND)
                        { uint16_t hb; (void)rq16b(hp_acc, &hb); hp16[idx] = hb; }
#else
                        hp16[idx] = q16_to_bf16(hp_acc);
#endif
                    }
                }
            }
        }

        for (uint32_t j = 0; j < 4; ++j) {
            MG_WRITE(j * WT + c, xout_ac, buf_res + j * PAGE, off_b, len_b);
        }
        MG_WRITE(c, hpre_ac, buf_hpre, off_b, len_b);
        noc_async_write_barrier();
    }
#else
    for (uint32_t dc = 0; dc < 2; ++dc) {
        const uint32_t c = c_start + dc;
#if defined(PROJ_TRISC)
        const uint32_t buf_res = pt_xbase + dc * 4 * PAGE;      // shadows the scratch pages
#endif
        R0_READ(c, y_ac, buf_y);
        for (uint32_t i = 0; i < 4; ++i) {
            R0_READ(i * WT + c, res_ac, buf_res + i * PAGE);
        }
        noc_async_read_barrier();

        volatile tt_l1_ptr uint16_t* y16   = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_y);
        volatile tt_l1_ptr uint16_t* r0_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_res + 0 * PAGE);
        volatile tt_l1_ptr uint16_t* r1_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_res + 1 * PAGE);
        volatile tt_l1_ptr uint16_t* r2_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_res + 2 * PAGE);
        volatile tt_l1_ptr uint16_t* r3_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_res + 3 * PAGE);
        volatile tt_l1_ptr uint16_t* hp16  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_hpre);
        volatile tt_l1_ptr uint16_t* r_ptrs[4] = {r0_16, r1_16, r2_16, r3_16};

        for (uint32_t r = 0; r < s_rows; ++r) {
            const uint32_t r_off = r * 16u;
            const uint32_t c_base = r * 64u;
            int32_t post_v[4], pre_v[4], comb_v[4][4];
            for (uint32_t j = 0; j < 4; ++j) {
                volatile tt_l1_ptr uint16_t* p_post = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_post + j * PAGE);
                volatile tt_l1_ptr uint16_t* p_pre  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_pre  + j * PAGE);
                post_v[j] = bf16_to_q16(p_post[r_off]);
                pre_v[j]  = bf16_to_q16(p_pre[r_off]);
                for (uint32_t i = 0; i < 4; ++i) {
                    comb_v[j][i] = bf16_to_q16(comb16[c_base + j * 16 + i]);
                }
            }
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t base = face * 256u + r_off;
                for (uint32_t col = 0; col < 16; ++col) {
                    const uint32_t idx = base + col;
                    const uint16_t yb = y16[idx], b0 = r0_16[idx], b1 = r1_16[idx], b2 = r2_16[idx], b3 = r3_16[idx];
                    if (__builtin_expect(((yb & 0x7FFFu) >= 0x4500u) | ((b0 & 0x7FFFu) >= 0x4500u) | ((b1 & 0x7FFFu) >= 0x4500u) | ((b2 & 0x7FFFu) >= 0x4500u) | ((b3 & 0x7FFFu) >= 0x4500u), 0)) {
                        has_big[r] = true;
                        const float yf = bf16_to_f32(yb);
                        const float rf0 = bf16_to_f32(b0), rf1 = bf16_to_f32(b1), rf2 = bf16_to_f32(b2), rf3 = bf16_to_f32(b3);
                        float hp_f = 0.0f;
                        for (uint32_t j = 0; j < 4; ++j) {
                            volatile tt_l1_ptr uint16_t* p_post = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_post + j * PAGE);
                            volatile tt_l1_ptr uint16_t* p_pre  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_pre  + j * PAGE);
                            const float mixed = bf16_to_f32(comb16[c_base + j * 16 + 0]) * rf0
                                              + bf16_to_f32(comb16[c_base + j * 16 + 1]) * rf1
                                              + bf16_to_f32(comb16[c_base + j * 16 + 2]) * rf2
                                              + bf16_to_f32(comb16[c_base + j * 16 + 3]) * rf3;
                            const uint16_t x_b = f32_to_bf16(bf16_to_f32(p_post[r_off]) * yf + mixed);
                            r_ptrs[j][idx] = x_b;
                            const float xf = bf16_to_f32(x_b);
                            hp_f += bf16_to_f32(f32_to_bf16(xf * bf16_to_f32(p_pre[r_off])));
                            big_sq[r] += xf * xf;
                        }
                        hp16[idx] = f32_to_bf16(hp_f);
                        HSQ_ACC(r, hp16[idx]);
                    } else {
                        const int32_t y_q = bf16_to_q16(yb);
                        const int32_t r0  = bf16_to_q16(b0);
                        const int32_t r1  = bf16_to_q16(b1);
                        const int32_t r2  = bf16_to_q16(b2);
                        const int32_t r3  = bf16_to_q16(b3);

                        int32_t hp_acc = 0;
                        #pragma GCC unroll 4
                        for (uint32_t j = 0; j < 4; ++j) {
                            const int64_t mixed64 = mul_s32(comb_v[j][0], r0) + mul_s32(comb_v[j][1], r1)
                                                  + mul_s32(comb_v[j][2], r2) + mul_s32(comb_v[j][3], r3)
                                                  + mul_s32(post_v[j], y_q);
#if defined(FAST_RND)
                            uint16_t x_b;
                            const int32_t x_q = rq16b((int32_t)(mixed64 >> 16), &x_b);
                            r_ptrs[j][idx] = x_b;
                            hp_acc += rq16(q16_mul(x_q, pre_v[j]));
#else
                            const uint16_t x_b = q16_to_bf16((int32_t)(mixed64 >> 16));
                            r_ptrs[j][idx] = x_b;
                            const int32_t x_q = bf16_to_q16(x_b);
                            hp_acc += q16_round_bf16(q16_mul(x_q, pre_v[j]));
#endif
                            sum_sq_q24[r] += q16_sq_q24(x_q);
                        }
#if defined(FAST_RND)
                        { uint16_t hb; (void)rq16b(hp_acc, &hb); hp16[idx] = hb; }
#else
                        hp16[idx] = q16_to_bf16(hp_acc);
#endif
                        HSQ_ACC(r, hp16[idx]);
                    }
                }
            }
        }

        for (uint32_t j = 0; j < 4; ++j) {
            R0_WRITE(j * WT + c, xout_ac, buf_res + j * PAGE);
        }
#if defined(NORM_SYNC)
        NS_KEEP(dc, hp16);
#else
        R0_WRITE(c, hpre_ac, buf_hpre);
#endif
        noc_async_write_barrier();
    }

#endif
#if defined(PROJ_TRISC)
    cb_push_back(pt_cbf, 8);
    cb_push_back(pt_cbx, 8);
#endif
#if defined(ROUTER_TRISC)
    // the router weight rows of this worker's 2 column tiles (12 n-tiles each): page (c * 12 + nt) -> slot t * 12 + nt.
    // Issued only now, so the stream's own read barriers above never wait for these 96 KB; ns_tail's read barrier
    // completes them and pushes the CB.
    cb_reserve_back(rt_cbw, 24);
    {
        const uint32_t rt_wbase = get_write_ptr(rt_cbw);
        for (uint32_t t = 0; t < 2; ++t)
            for (uint32_t nt = 0; nt < 12; ++nt) noc_async_read_page((c_start + t) * 12 + nt, rt_wa, rt_wbase + (t * 12 + nt) * RW_PAGE);
    }
#endif
    TS();
    volatile tt_l1_ptr uint32_t* ms32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_ms);
    for (uint32_t r = 0; r < s_rows; ++r) {
        float total_worker_sq = q24_u64_to_f32(sum_sq_q24[r]);
        if (has_big[r]) total_worker_sq += big_sq[r];
        ms32[r] = f32_to_bits(total_worker_sq);
        HSQ_STORE(ms32, r);
    }
#if defined(MULTI_GRID64)
    noc_async_write(buf_ms, ms_ac.get_noc_addr(cid, is_writer * 32u), 32);
#elif defined(SROWS_IO) && !defined(HSQ)
    noc_async_write(buf_ms, ms_ac.get_noc_addr(wid, 0), 32);
#else
    noc_async_write_page(wid, ms_ac, buf_ms);
#endif
    noc_async_write_barrier();
#if defined(NORM_SYNC)
    ns_tail(wid, c_start, q24_u64_to_f32(hsq_q24[0]) + hsq_big[0], hp_keep, ns_hub_xy, ns_wa, ns_ha, ns_h32a, ns_h32, buf_y,
            q24_u64_to_f32(sum_sq_q24[0]) + (has_big[0] ? big_sq[0] : 0.0f), is_writer != 0
#if defined(ROUTER_TRISC)
            , rt_cbh
#endif
            );
#if defined(ROUTER_TRISC)
    if (is_writer) {                                     // this core's 384 router partials (row 0 of 12 fp32 tiles)
        cb_wait_front(17, 12);
        const uint32_t rp = get_read_ptr(17);
#if defined(TAP_FOLD)
        // MK_GLUE_TAPFOLD: straight into the hub core's staging page (CB 19, 40 x 1536 B), which the hub sends to the
        // host over the D2H socket (no DRAM round trip, no separate tap launch); semaphore 5 counts the cores
        const uint32_t hx = ns_hub_xy & 0xFFFFu, hy = ns_hub_xy >> 16;
        const uint32_t stage = get_write_ptr(19) + cid * 1536;
        for (uint32_t nt = 0; nt < 12; ++nt) {
            noc_async_write(rp + nt * 4096, get_noc_addr(hx, hy, stage + nt * 128), 64);
            noc_async_write(rp + nt * 4096 + 1024, get_noc_addr(hx, hy, stage + nt * 128 + 64), 64);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(5)), 1);
        (void)rt_pa;
#else
        for (uint32_t nt = 0; nt < 12; ++nt) {
            noc_async_write(rp + nt * 4096, rt_pa.get_noc_addr(cid * 12 + nt, 0), 64);
            noc_async_write(rp + nt * 4096 + 1024, rt_pa.get_noc_addr(cid * 12 + nt, 1024), 64);
        }
        noc_async_write_barrier();
#endif
        cb_pop_front(17, 12);
    }
#endif
#if defined(GLUE_TS)
    {
        volatile tt_l1_ptr uint32_t* tw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_ms + 64);
        for (uint32_t k = 0; k < 8; ++k) tw[k] = k < g_nts ? g_ts[k] - g_ts[0] : 0;
        noc_async_write(buf_ms + 64, ms_ac.get_noc_addr(wid, 64), 32);
        noc_async_write_barrier();
    }
#endif
#endif

#elif defined(MODE_POST_ONLY)
    const uint32_t y_addr     = get_arg_val<uint32_t>(0);
    const uint32_t res_addr   = get_arg_val<uint32_t>(1);
    const uint32_t post_addr  = get_arg_val<uint32_t>(2);
    const uint32_t comb_addr  = get_arg_val<uint32_t>(3);
    const uint32_t xout_addr  = get_arg_val<uint32_t>(4);
    const uint32_t cid        = get_arg_val<uint32_t>(5); // 0..39
    const uint32_t s_rows     = get_arg_val<uint32_t>(6); // 1..8
    const uint32_t wid        = cid * 2u + is_writer;    // 0..79

    constexpr auto y_args    = TensorAccessorArgs<0>();
    constexpr auto res_args  = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto post_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
    constexpr auto comb_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    constexpr auto xout_args = TensorAccessorArgs<comb_args.next_compile_time_args_offset()>();

    const auto y_ac    = TensorAccessor(y_args, y_addr, PAGE);
    const auto res_ac  = TensorAccessor(res_args, res_addr, PAGE);
    const auto post_ac = TensorAccessor(post_args, post_addr, PAGE);
    const auto comb_ac = TensorAccessor(comb_args, comb_addr, PAGE);
    const auto xout_ac = TensorAccessor(xout_args, xout_addr, PAGE);

    cb_reserve_back(cb_id, 10);
    const uint32_t base_l1  = get_write_ptr(cb_id);
    const uint32_t buf_post = base_l1;                  // 4 pages (0..3)
    const uint32_t buf_comb = base_l1 + 4 * PAGE;       // 1 page  (4)
    const uint32_t buf_y    = base_l1 + 5 * PAGE;       // 1 page  (5)
    const uint32_t buf_res  = base_l1 + 6 * PAGE;       // 4 pages (6..9)

    for (uint32_t j = 0; j < 4; ++j) {
        R0_SMALL(j, post_ac, buf_post + j * PAGE, 32);
    }
    R0_SMALL(0, comb_ac, buf_comb, 128);
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* comb16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_comb);
#if defined(MULTI_GRID64)
    int32_t post_q[8][4], comb_q[8][4][4];
    for (uint32_t r = 0; r < s_rows; ++r) {
        const uint32_t r_off = r * 16u;
        const uint32_t c_base = r * 64u;
        for (uint32_t j = 0; j < 4; ++j) {
            volatile tt_l1_ptr uint16_t* p_post = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_post + j * PAGE);
            post_q[r][j] = bf16_to_q16(p_post[r_off]);
            for (uint32_t i = 0; i < 4; ++i) {
                comb_q[r][j][i] = bf16_to_q16(comb16[c_base + j * 16 + i]);
            }
        }
    }
    const uint32_t total_items = WT * s_rows;
    uint32_t cur = (wid * total_items) >> 7;
    const uint32_t item_end = ((wid + 1u) * total_items) >> 7;
    while (cur < item_end) {
        const uint32_t c     = cur / s_rows;
        const uint32_t r0_c  = cur - c * s_rows;
        uint32_t r1_c        = r0_c + (item_end - cur);
        if (r1_c > s_rows) r1_c = s_rows;
        const uint32_t nr_c  = r1_c - r0_c;
        const uint32_t off_b = r0_c * 32u;
        const uint32_t len_b = nr_c * 32u;
        cur += nr_c;

        MG_READ(c, y_ac, buf_y, off_b, len_b);
        for (uint32_t i = 0; i < 4; ++i) {
            MG_READ(i * WT + c, res_ac, buf_res + i * PAGE, off_b, len_b);
        }
        noc_async_read_barrier();

        volatile tt_l1_ptr uint16_t* y16   = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_y);
        volatile tt_l1_ptr uint16_t* r0_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_res + 0 * PAGE);
        volatile tt_l1_ptr uint16_t* r1_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_res + 1 * PAGE);
        volatile tt_l1_ptr uint16_t* r2_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_res + 2 * PAGE);
        volatile tt_l1_ptr uint16_t* r3_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_res + 3 * PAGE);
        volatile tt_l1_ptr uint16_t* r_ptrs[4] = {r0_16, r1_16, r2_16, r3_16};

        for (uint32_t r = r0_c; r < r1_c; ++r) {
            const uint32_t r_off = r * 16u;
            const uint32_t c_base = r * 64u;
            const int32_t post_vr[4] = {post_q[r][0], post_q[r][1], post_q[r][2], post_q[r][3]};
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t base = face * 256u + r_off;
                for (uint32_t col = 0; col < 16; ++col) {
                    const uint32_t idx = base + col;
                    const uint16_t yb = y16[idx], b0 = r0_16[idx], b1 = r1_16[idx], b2 = r2_16[idx], b3 = r3_16[idx];
                    if (__builtin_expect(((yb & 0x7FFFu) >= 0x4500u) | ((b0 & 0x7FFFu) >= 0x4500u) | ((b1 & 0x7FFFu) >= 0x4500u) | ((b2 & 0x7FFFu) >= 0x4500u) | ((b3 & 0x7FFFu) >= 0x4500u), 0)) {
                        const float yf = bf16_to_f32(yb);
                        const float rf0 = bf16_to_f32(b0), rf1 = bf16_to_f32(b1), rf2 = bf16_to_f32(b2), rf3 = bf16_to_f32(b3);
                        for (uint32_t j = 0; j < 4; ++j) {
                            volatile tt_l1_ptr uint16_t* p_post = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_post + j * PAGE);
                            const float mixed = bf16_to_f32(comb16[c_base + j * 16 + 0]) * rf0
                                              + bf16_to_f32(comb16[c_base + j * 16 + 1]) * rf1
                                              + bf16_to_f32(comb16[c_base + j * 16 + 2]) * rf2
                                              + bf16_to_f32(comb16[c_base + j * 16 + 3]) * rf3;
                            r_ptrs[j][idx] = f32_to_bf16(bf16_to_f32(p_post[r_off]) * yf + mixed);
                        }
                    } else {
                        const int32_t y_q = bf16_to_q16(yb);
                        const int32_t r0  = bf16_to_q16(b0);
                        const int32_t r1  = bf16_to_q16(b1);
                        const int32_t r2  = bf16_to_q16(b2);
                        const int32_t r3  = bf16_to_q16(b3);

                        #pragma GCC unroll 4
                        for (uint32_t j = 0; j < 4; ++j) {
                            const int64_t mixed64 = mul_s32(comb_q[r][j][0], r0) + mul_s32(comb_q[r][j][1], r1)
                                                  + mul_s32(comb_q[r][j][2], r2) + mul_s32(comb_q[r][j][3], r3)
                                                  + mul_s32(post_vr[j], y_q);
#if defined(FAST_RND)
                            { uint16_t xb; (void)rq16b((int32_t)(mixed64 >> 16), &xb); r_ptrs[j][idx] = xb; }
#else
                            r_ptrs[j][idx] = q16_to_bf16((int32_t)(mixed64 >> 16));
#endif
                        }
                    }
                }
            }
        }

        for (uint32_t j = 0; j < 4; ++j) {
            MG_WRITE(j * WT + c, xout_ac, buf_res + j * PAGE, off_b, len_b);
        }
        noc_async_write_barrier();
    }
#else
    const uint32_t c_start = wid * 2u;
    for (uint32_t dc = 0; dc < 2; ++dc) {
        const uint32_t c = c_start + dc;
        R0_READ(c, y_ac, buf_y);
        for (uint32_t i = 0; i < 4; ++i) {
            R0_READ(i * WT + c, res_ac, buf_res + i * PAGE);
        }
        noc_async_read_barrier();

        volatile tt_l1_ptr uint16_t* y16   = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_y);
        volatile tt_l1_ptr uint16_t* r0_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_res + 0 * PAGE);
        volatile tt_l1_ptr uint16_t* r1_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_res + 1 * PAGE);
        volatile tt_l1_ptr uint16_t* r2_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_res + 2 * PAGE);
        volatile tt_l1_ptr uint16_t* r3_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_res + 3 * PAGE);
        volatile tt_l1_ptr uint16_t* r_ptrs[4] = {r0_16, r1_16, r2_16, r3_16};

#if !defined(NO_MATH)       // NO_MATH: the I/O + launch floor of this mode (timing experiments only, wrong output)
        for (uint32_t r = 0; r < s_rows; ++r) {
            const uint32_t r_off = r * 16u;
            const uint32_t c_base = r * 64u;
            int32_t post_v[4], comb_v[4][4];
            for (uint32_t j = 0; j < 4; ++j) {
                volatile tt_l1_ptr uint16_t* p_post = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_post + j * PAGE);
                post_v[j] = bf16_to_q16(p_post[r_off]);
                for (uint32_t i = 0; i < 4; ++i) {
                    comb_v[j][i] = bf16_to_q16(comb16[c_base + j * 16 + i]);
                }
            }
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t base = face * 256u + r_off;
                for (uint32_t col = 0; col < 16; ++col) {
                    const uint32_t idx = base + col;
                    const uint16_t yb = y16[idx], b0 = r0_16[idx], b1 = r1_16[idx], b2 = r2_16[idx], b3 = r3_16[idx];
                    if (__builtin_expect(((yb & 0x7FFFu) >= 0x4500u) | ((b0 & 0x7FFFu) >= 0x4500u) | ((b1 & 0x7FFFu) >= 0x4500u) | ((b2 & 0x7FFFu) >= 0x4500u) | ((b3 & 0x7FFFu) >= 0x4500u), 0)) {
                        const float yf = bf16_to_f32(yb);
                        const float rf0 = bf16_to_f32(b0), rf1 = bf16_to_f32(b1), rf2 = bf16_to_f32(b2), rf3 = bf16_to_f32(b3);
                        for (uint32_t j = 0; j < 4; ++j) {
                            volatile tt_l1_ptr uint16_t* p_post = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_post + j * PAGE);
                            const float mixed = bf16_to_f32(comb16[c_base + j * 16 + 0]) * rf0
                                              + bf16_to_f32(comb16[c_base + j * 16 + 1]) * rf1
                                              + bf16_to_f32(comb16[c_base + j * 16 + 2]) * rf2
                                              + bf16_to_f32(comb16[c_base + j * 16 + 3]) * rf3;
                            r_ptrs[j][idx] = f32_to_bf16(bf16_to_f32(p_post[r_off]) * yf + mixed);
                        }
                    } else {
                        const int32_t y_q = bf16_to_q16(yb);
                        const int32_t r0  = bf16_to_q16(b0);
                        const int32_t r1  = bf16_to_q16(b1);
                        const int32_t r2  = bf16_to_q16(b2);
                        const int32_t r3  = bf16_to_q16(b3);

                        #pragma GCC unroll 4
                        for (uint32_t j = 0; j < 4; ++j) {
                            const int64_t mixed64 = mul_s32(comb_v[j][0], r0) + mul_s32(comb_v[j][1], r1)
                                                  + mul_s32(comb_v[j][2], r2) + mul_s32(comb_v[j][3], r3)
                                                  + mul_s32(post_v[j], y_q);
#if defined(FAST_RND)
                            { uint16_t xb; (void)rq16b((int32_t)(mixed64 >> 16), &xb); r_ptrs[j][idx] = xb; }
#else
                            r_ptrs[j][idx] = q16_to_bf16((int32_t)(mixed64 >> 16));
#endif
                        }
                    }
                }
            }
        }
#else
        (void)y16; (void)r_ptrs; (void)comb16;
#endif

        for (uint32_t j = 0; j < 4; ++j) {
            R0_WRITE(j * WT + c, xout_ac, buf_res + j * PAGE);
        }
        noc_async_write_barrier();
    }
#endif
#else
    // MODE_PRE_MS: Reads x [1, 4, s, 5120] and pre [1, 4, s, 1] -> writes h_pre [1, 1, s, 5120] and ms_buf[wid]
    const uint32_t x_addr    = get_arg_val<uint32_t>(0);
    const uint32_t pre_addr  = get_arg_val<uint32_t>(1);
    const uint32_t hpre_addr = get_arg_val<uint32_t>(2);
    const uint32_t ms_addr   = get_arg_val<uint32_t>(3);
    const uint32_t cid       = get_arg_val<uint32_t>(4); // 0..39
    const uint32_t s_rows    = get_arg_val<uint32_t>(5); // 1..8
    const uint32_t wid       = cid * 2u + is_writer;    // 0..79
    TS();
#if defined(NORM_SYNC)
    const uint32_t ns_hub_xy = get_arg_val<uint32_t>(6);
    const uint32_t ns_w_addr = get_arg_val<uint32_t>(7);
    const uint32_t ns_h_addr = get_arg_val<uint32_t>(8);
    const uint32_t ns_h32    = get_arg_val<uint32_t>(9);
#if defined(PROJ_TRISC)
    const uint32_t ns_fn     = get_arg_val<uint32_t>(10);
#endif
#endif

    constexpr auto x_args    = TensorAccessorArgs<0>();
    constexpr auto pre_args  = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto hpre_args = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    constexpr auto ms_args   = TensorAccessorArgs<hpre_args.next_compile_time_args_offset()>();

    const auto x_ac    = TensorAccessor(x_args, x_addr, PAGE);
    const auto pre_ac  = TensorAccessor(pre_args, pre_addr, PAGE);
    const auto hpre_ac = TensorAccessor(hpre_args, hpre_addr, PAGE);
    const auto ms_ac   = TensorAccessor(ms_args, ms_addr, PAGE);
#if defined(NORM_SYNC)
    constexpr auto ns_w_args   = TensorAccessorArgs<ms_args.next_compile_time_args_offset()>();
    constexpr auto ns_h_args   = TensorAccessorArgs<ns_w_args.next_compile_time_args_offset()>();
    constexpr auto ns_h32_args = TensorAccessorArgs<ns_h_args.next_compile_time_args_offset()>();
    const auto ns_wa   = TensorAccessor(ns_w_args, ns_w_addr, PAGE);
    const auto ns_ha   = TensorAccessor(ns_h_args, ns_h_addr, PAGE);
    const auto ns_h32a = TensorAccessor(ns_h32_args, ns_h32, 2 * PAGE);
#if defined(PROJ_TRISC)
    constexpr auto ns_fn_args  = TensorAccessorArgs<ns_h32_args.next_compile_time_args_offset()>();
    const auto ns_fna  = TensorAccessor(ns_fn_args, ns_fn, PAGE);
#endif
    uint16_t hp_keep[64];
#endif

    cb_reserve_back(cb_id, 10);
    const uint32_t base_l1  = get_write_ptr(cb_id);
    const uint32_t buf_pre  = base_l1;                  // 4 pages (0..3)
    const uint32_t buf_x    = base_l1 + 4 * PAGE;       // 4 pages (4..7)
    const uint32_t buf_hpre = base_l1 + 8 * PAGE;       // 1 page  (8)
    const uint32_t buf_ms   = base_l1 + 9 * PAGE;       // 1 page  (9)

    for (uint32_t j = 0; j < 4; ++j) {
        R0_SMALL(j, pre_ac, buf_pre + j * PAGE, 32);
    }
    noc_async_read_barrier();

#if !defined(SROWS_IO) && !defined(NORM_SYNC)
    volatile tt_l1_ptr uint32_t* hpre32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_hpre);
    for (uint32_t i = 0; i < 512; ++i) hpre32[i] = 0;
#endif

    uint64_t sum_sq_q24[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float big_sq[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    bool has_big[8] = {false, false, false, false, false, false, false, false};
    HSQ_DECL
    const uint32_t c_start = wid * 2u;
#if defined(PROJ_TRISC)
    // fn4 tiles of this worker's columns (copy i, column tile c: page i * 160 + c) for the TRISC projection, and the
    // stream tiles land in this worker's CB (3 reader / 4 writer) instead of the scratch pages
    constexpr uint32_t pt_cbx = is_writer ? 4 : 3, pt_cbf = is_writer ? 6 : 5;
    cb_reserve_back(pt_cbf, 8);
    const uint32_t pt_fbase = get_write_ptr(pt_cbf);
    for (uint32_t dc = 0; dc < 2; ++dc)
        for (uint32_t i = 0; i < 4; ++i) noc_async_read_page(i * WT + c_start + dc, ns_fna, pt_fbase + (dc * 4 + i) * PAGE);
    cb_reserve_back(pt_cbx, 8);
    const uint32_t pt_xbase = get_write_ptr(pt_cbx);
#endif
#if defined(MULTI_GRID64)
    (void)c_start;
    int32_t pre_q[8][4];
    for (uint32_t r = 0; r < s_rows; ++r) {
        const uint32_t r_off = r * 16u;
        for (uint32_t j = 0; j < 4; ++j) {
            volatile tt_l1_ptr uint16_t* p_pre = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_pre + j * PAGE);
            pre_q[r][j] = bf16_to_q16(p_pre[r_off]);
        }
    }
    const uint32_t total_items = WT * s_rows;
    uint32_t cur = (wid * total_items) >> 7;
    const uint32_t item_end = ((wid + 1u) * total_items) >> 7;
    while (cur < item_end) {
        const uint32_t c     = cur / s_rows;
        const uint32_t r0_c  = cur - c * s_rows;
        uint32_t r1_c        = r0_c + (item_end - cur);
        if (r1_c > s_rows) r1_c = s_rows;
        const uint32_t nr_c  = r1_c - r0_c;
        const uint32_t off_b = r0_c * 32u;
        const uint32_t len_b = nr_c * 32u;
        cur += nr_c;

        for (uint32_t j = 0; j < 4; ++j) {
            MG_READ(j * WT + c, x_ac, buf_x + j * PAGE, off_b, len_b);
        }
        noc_async_read_barrier();

        volatile tt_l1_ptr uint16_t* x0_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_x + 0 * PAGE);
        volatile tt_l1_ptr uint16_t* x1_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_x + 1 * PAGE);
        volatile tt_l1_ptr uint16_t* x2_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_x + 2 * PAGE);
        volatile tt_l1_ptr uint16_t* x3_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_x + 3 * PAGE);
        volatile tt_l1_ptr uint16_t* hp16  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_hpre);

        for (uint32_t r = r0_c; r < r1_c; ++r) {
            const uint32_t r_off = r * 16u;
            const int32_t pv0 = pre_q[r][0], pv1 = pre_q[r][1], pv2 = pre_q[r][2], pv3 = pre_q[r][3];
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t base = face * 256u + r_off;
                for (uint32_t col = 0; col < 16; ++col) {
                    const uint32_t idx = base + col;
                    const uint16_t b0 = x0_16[idx], b1 = x1_16[idx], b2 = x2_16[idx], b3 = x3_16[idx];
                    if (__builtin_expect(((b0 & 0x7FFFu) >= 0x4500u) | ((b1 & 0x7FFFu) >= 0x4500u) | ((b2 & 0x7FFFu) >= 0x4500u) | ((b3 & 0x7FFFu) >= 0x4500u), 0)) {
                        has_big[r] = true;
                        const float xf0 = bf16_to_f32(b0), xf1 = bf16_to_f32(b1), xf2 = bf16_to_f32(b2), xf3 = bf16_to_f32(b3);
                        big_sq[r] += (xf0 * xf0 + xf1 * xf1) + (xf2 * xf2 + xf3 * xf3);
                        float hp_f = 0.0f;
                        const float xfs[4] = {xf0, xf1, xf2, xf3};
                        for (uint32_t j = 0; j < 4; ++j) {
                            volatile tt_l1_ptr uint16_t* p_pre = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_pre + j * PAGE);
                            hp_f += bf16_to_f32(f32_to_bf16(xfs[j] * bf16_to_f32(p_pre[r_off])));
                        }
                        hp16[idx] = f32_to_bf16(hp_f);
                    } else {
                        const int32_t x0 = bf16_to_q16(b0);
                        const int32_t x1 = bf16_to_q16(b1);
                        const int32_t x2 = bf16_to_q16(b2);
                        const int32_t x3 = bf16_to_q16(b3);

                        sum_sq_q24[r] += ((uint64_t)(mul_s32(x0, x0) + mul_s32(x1, x1) + mul_s32(x2, x2) + mul_s32(x3, x3))) >> 8;
#if defined(FAST_RND)
                        const int32_t hp = (rq16(q16_mul(x0, pv0)) + rq16(q16_mul(x1, pv1)))
                                         + (rq16(q16_mul(x2, pv2)) + rq16(q16_mul(x3, pv3)));
                        { uint16_t hb; (void)rq16b(hp, &hb); hp16[idx] = hb; }
#else
                        const int32_t hp = (q16_round_bf16(q16_mul(x0, pv0)) + q16_round_bf16(q16_mul(x1, pv1)))
                                         + (q16_round_bf16(q16_mul(x2, pv2)) + q16_round_bf16(q16_mul(x3, pv3)));
                        hp16[idx] = q16_to_bf16(hp);
#endif
                    }
                }
            }
        }

        MG_WRITE(c, hpre_ac, buf_hpre, off_b, len_b);
        noc_async_write_barrier();
    }
#else
    for (uint32_t dc = 0; dc < 2; ++dc) {
        const uint32_t c = c_start + dc;
#if defined(PROJ_TRISC)
        const uint32_t buf_x = pt_xbase + dc * 4 * PAGE;      // shadows the scratch pages
#endif
        for (uint32_t j = 0; j < 4; ++j) {
            R0_READ(j * WT + c, x_ac, buf_x + j * PAGE);
        }
        noc_async_read_barrier();

        volatile tt_l1_ptr uint16_t* x0_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_x + 0 * PAGE);
        volatile tt_l1_ptr uint16_t* x1_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_x + 1 * PAGE);
        volatile tt_l1_ptr uint16_t* x2_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_x + 2 * PAGE);
        volatile tt_l1_ptr uint16_t* x3_16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_x + 3 * PAGE);
        volatile tt_l1_ptr uint16_t* hp16  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_hpre);

        for (uint32_t r = 0; r < s_rows; ++r) {
            const uint32_t r_off = r * 16u;
            int32_t pre_v[4];
            for (uint32_t j = 0; j < 4; ++j) {
                volatile tt_l1_ptr uint16_t* p_pre = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_pre + j * PAGE);
                pre_v[j] = bf16_to_q16(p_pre[r_off]);
            }
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t base = face * 256u + r_off;
                for (uint32_t col = 0; col < 16; ++col) {
                    const uint32_t idx = base + col;
                    const uint16_t b0 = x0_16[idx], b1 = x1_16[idx], b2 = x2_16[idx], b3 = x3_16[idx];
                    if (__builtin_expect(((b0 & 0x7FFFu) >= 0x4500u) | ((b1 & 0x7FFFu) >= 0x4500u) | ((b2 & 0x7FFFu) >= 0x4500u) | ((b3 & 0x7FFFu) >= 0x4500u), 0)) {
                        has_big[r] = true;
                        const float xf0 = bf16_to_f32(b0), xf1 = bf16_to_f32(b1), xf2 = bf16_to_f32(b2), xf3 = bf16_to_f32(b3);
                        big_sq[r] += (xf0 * xf0 + xf1 * xf1) + (xf2 * xf2 + xf3 * xf3);
                        float hp_f = 0.0f;
                        const float xfs[4] = {xf0, xf1, xf2, xf3};
                        for (uint32_t j = 0; j < 4; ++j) {
                            volatile tt_l1_ptr uint16_t* p_pre = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_pre + j * PAGE);
                            hp_f += bf16_to_f32(f32_to_bf16(xfs[j] * bf16_to_f32(p_pre[r_off])));
                        }
                        hp16[idx] = f32_to_bf16(hp_f);
                        HSQ_ACC(r, hp16[idx]);
                    } else {
                        const int32_t x0 = bf16_to_q16(b0);
                        const int32_t x1 = bf16_to_q16(b1);
                        const int32_t x2 = bf16_to_q16(b2);
                        const int32_t x3 = bf16_to_q16(b3);

                        sum_sq_q24[r] += ((uint64_t)(mul_s32(x0, x0) + mul_s32(x1, x1) + mul_s32(x2, x2) + mul_s32(x3, x3))) >> 8;
#if defined(FAST_RND)
                        const int32_t hp = (rq16(q16_mul(x0, pre_v[0])) + rq16(q16_mul(x1, pre_v[1])))
                                         + (rq16(q16_mul(x2, pre_v[2])) + rq16(q16_mul(x3, pre_v[3])));
                        { uint16_t hb; (void)rq16b(hp, &hb); hp16[idx] = hb; }
#else
                        const int32_t hp = (q16_round_bf16(q16_mul(x0, pre_v[0])) + q16_round_bf16(q16_mul(x1, pre_v[1])))
                                         + (q16_round_bf16(q16_mul(x2, pre_v[2])) + q16_round_bf16(q16_mul(x3, pre_v[3])));
                        hp16[idx] = q16_to_bf16(hp);
#endif
                        HSQ_ACC(r, hp16[idx]);
                    }
                }
            }
        }

#if defined(NORM_SYNC)
        NS_KEEP(dc, hp16);
#else
        R0_WRITE(c, hpre_ac, buf_hpre);
#endif
        noc_async_write_barrier();
    }
#endif

#if defined(PROJ_TRISC)
    cb_push_back(pt_cbf, 8);
    cb_push_back(pt_cbx, 8);
#endif
    TS();
    volatile tt_l1_ptr uint32_t* ms32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_ms);
    for (uint32_t r = 0; r < s_rows; ++r) {
        float total_worker_sq = q24_u64_to_f32(sum_sq_q24[r]);
        if (has_big[r]) total_worker_sq += big_sq[r];
        ms32[r] = f32_to_bits(total_worker_sq);
        HSQ_STORE(ms32, r);
    }
#if defined(MULTI_GRID64)
    noc_async_write(buf_ms, ms_ac.get_noc_addr(cid, is_writer * 32u), 32);
#elif defined(SROWS_IO) && !defined(HSQ)
    noc_async_write(buf_ms, ms_ac.get_noc_addr(wid, 0), 32);
#else
    noc_async_write_page(wid, ms_ac, buf_ms);
#endif
    noc_async_write_barrier();
#if defined(NORM_SYNC)
    ns_tail(wid, c_start, q24_u64_to_f32(hsq_q24[0]) + hsq_big[0], hp_keep, ns_hub_xy, ns_wa, ns_ha, ns_h32a, ns_h32, buf_x,
            q24_u64_to_f32(sum_sq_q24[0]) + (has_big[0] ? big_sq[0] : 0.0f), is_writer != 0);
#if defined(GLUE_TS)
    {
        volatile tt_l1_ptr uint32_t* tw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_ms + 64);
        for (uint32_t k = 0; k < 8; ++k) tw[k] = k < g_nts ? g_ts[k] - g_ts[0] : 0;
        noc_async_write(buf_ms + 64, ms_ac.get_noc_addr(wid, 64), 32);
        noc_async_write_barrier();
    }
#endif
#endif
#endif
}
