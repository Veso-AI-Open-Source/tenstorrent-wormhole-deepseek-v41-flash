// SPDX-License-Identifier: Apache-2.0
// mHC glue for s=1 traced decode (MK_GLUE): one launch replaces the stock mm(x, fn4) Sinkhorn mix + rms_norm pair.
// Inputs come from the stream kernel (mhc_fused.cpp built with HSQ: per worker, word 0 of its partial page = sum x^2 of
// the stream, word 8 = sum h_pre^2) and from a batched matmul of the stream against the hc projection (NP fp32 partial
// tiles, row 0 = 24 projections of one K slice).
//   MODE_MIX  (one core, BRISC): sum the NP projection partials and the 80 stream partials in Q32 fixed point, then the
//             reference mix exactly as sinkhorn.cpp MHC_FUSED: rsqrt norm, scale/base, sigmoids, softmax, 20 Sinkhorn
//             iterations in Q20 -> pre [1,4,1,1], post [1,4,1,1], comb_t [1,1,4,4] (bf16 TILE, row 0 / face 0 only).
//   MODE_NORM (40 cores x 2 RISCs, 2 column tiles each): inv = rsqrt(sum h_pre^2 / 5120 + 1e-20) from the 80 partials,
//             h = bf16(h_pre * inv * w) into a bf16 TILE row 0, optionally float(h) into an fp32 TILE row 0 (router).
// Only row 0 of every tile is read or written: pad rows of the outputs keep whatever the buffer held (zeros at init).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#if defined(TAP_FOLD)
#include "api/socket_api.h"
// MK_GLUE_TAPFOLD (hub BRISC, the IO chip only): wait for the 40 cores' router partial rows in CB 19 (semaphore 5), then
// send the 61,440 B page to the host over the D2H socket whose config sits in this core's L1 (as score_tap.cpp does).
static inline void tf_pcie_write(uint32_t enc, uint32_t src_l1, uint64_t dst, uint32_t size) {
    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
    }
    noc_write_init_state<write_cmd_buf>(noc_index, NOC_UNICAST_WRITE_VC);
    noc_wwrite_with_state<noc_mode, write_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT, true, false>(
        noc_index, src_l1, enc, dst, size, 1);
}
static void tap_fold_send(uint32_t cfg, uint32_t n_cores) {
    volatile tt_l1_ptr uint32_t* sem5 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
    uint64_t t0 = get_timestamp();
    while (*sem5 < n_cores) {
        if (get_timestamp() - t0 > 1000000000ull) break;
        invalidate_l1_cache();
    }
    const uint32_t stage = get_write_ptr(19), page = n_cores * 1536;
    SocketSenderInterface d2h = create_sender_socket_interface(cfg);
    set_sender_socket_page_size(d2h, page);
    const uint32_t enc = d2h.d2h.pcie_xy_enc;
    const uint64_t fifo_base = (static_cast<uint64_t>(d2h.d2h.data_addr_hi) << 32) | d2h.downstream_fifo_addr;
    volatile tt_l1_ptr uint32_t* acked = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d2h.bytes_acked_base_addr);
    t0 = get_timestamp();
    while (d2h.downstream_fifo_total_size - (d2h.bytes_sent - *acked) < page && get_timestamp() - t0 < 2000000000ull) {
        invalidate_l1_cache();
    }
    for (uint32_t off = 0; off < page; off += 8192) {
        const uint32_t len = page - off < 8192 ? page - off : 8192;
        tf_pcie_write(enc, stage + off, fifo_base + d2h.write_ptr + off, len);
    }
    noc_async_writes_flushed();
    socket_push_pages(d2h, 1);
    socket_notify_receiver(d2h);
    update_socket_config(d2h);
    noc_async_write_barrier();
    noc_async_write_clear_pcie_state(noc_index, write_cmd_buf);
}
#endif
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
static inline float bits_f32(uint32_t u) {
    union { uint32_t u; float f; } v = { u };
    return v.f;
}
static inline uint32_t f32_bits(float f) {
    union { float f; uint32_t u; } v = { f };
    return v.u;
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
// fp32 bits -> signed Q32 (value * 2^32) in int64; |value| < 2^31 (saturates), below 2^-32 -> 0
static inline int64_t f32_to_q32(uint32_t u) {
    const uint32_t e = (u >> 23) & 0xFFu;
    if (e == 0) return 0;
    const int64_t m = (int64_t)((u & 0x7FFFFFu) | 0x800000u);   // value = m * 2^(e - 150); Q32 = m * 2^(e - 118)
    const int32_t sh = (int32_t)e - 118;
    int64_t q;
    if (sh >= 0) q = m << (sh > 39 ? 39 : sh);
    else if (sh <= -24) return 0;
    else q = m >> (-sh);
    return (u & 0x80000000u) ? -q : q;
}
static inline float q32_to_f32(int64_t q) {
    if (q == 0) return 0.0f;
    uint32_t sign = 0;
    uint64_t v = (uint64_t)q;
    if (q < 0) { sign = 0x80000000u; v = (uint64_t)(-q); }
    const uint32_t p = 63u - CLZ64(v);          // value = v * 2^-32, MSB at bit p
    const uint32_t man = (p >= 23u) ? (uint32_t)(v >> (p - 23u)) : (uint32_t)(v << (23u - p));
    return bits_f32(sign | ((p + 95u) << 23) | (man & 0x7FFFFFu));   // exponent = p - 32 + 127
}

// Sum of n fp32 words p[0], p[stride], ... aligned to the largest exponent in one int32 (n <= 127): two cheap passes
// instead of a 64-bit fixed-point conversion per value. Exact to n * 2^-24 of the largest term (results are then
// bf16-rounded or fed to rsqrt).
static float sum_aligned(volatile tt_l1_ptr uint32_t* p, uint32_t stride, uint32_t n) {
    uint32_t emax = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t e = (p[i * stride] >> 23) & 0xFFu;
        if (e > emax) emax = e;
    }
    if (emax == 0) return 0.0f;
    int32_t acc = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t u = p[i * stride];
        const uint32_t e = (u >> 23) & 0xFFu;
        const uint32_t sh = emax - e;
        if (e == 0 || sh > 23) continue;
        const int32_t m = (int32_t)(((u & 0x7FFFFFu) | 0x800000u) >> sh);
        acc += (u & 0x80000000u) ? -m : m;
    }
    if (acc == 0) return 0.0f;
    uint32_t sign = 0, a = (uint32_t)acc;
    if (acc < 0) { sign = 0x80000000u; a = 0u - a; }
    const uint32_t pm = 31u - CLZ32(a);
    const int32_t ex = (int32_t)emax + (int32_t)pm - 23;        // value = a * 2^(emax - 150)
    if (ex <= 0) return 0.0f;
    const uint32_t man = pm >= 23u ? (a >> (pm - 23u)) : (a << (23u - pm));
    return bits_f32(sign | ((uint32_t)ex << 23) | (man & 0x7FFFFFu));
}

#if defined(FAST_RECIP)
// MK_GLUE: 2^40 / s for the Sinkhorn normalizations (s in [1, 2^31)) by Newton steps on 32-bit multiplies instead of a
// libgcc 64-bit division: normalize s to D in [0.5, 1), linear seed 48/17 - 32/17 D (6 %), three steps (~1e-9).
// The Newton estimate is within one unit of the floor; one multiply-compare makes it exact.
static inline uint64_t recip40(uint32_t s) {
    if (s < 65536u) return (1ULL << 40) / s;                            // near-empty columns: the shift would amplify
    const uint32_t k = CLZ32(s);
    const uint32_t d = s << k;                                          // D = d / 2^32
    const uint32_t c1 = 3031741621u, c2 = 2021161080u;                  // 48/17, 32/17 in Q30
    uint32_t x = c1 - (uint32_t)(((uint64_t)c2 * d) >> 32);             // X ~ 1 / D, Q30
    for (uint32_t i = 0; i < 3; ++i) {
        const uint32_t t = (uint32_t)(((uint64_t)d * x) >> 32);         // D X, Q30
        const uint32_t e = 0x80000000u - t;                             // 2 - D X, Q30
        x = (uint32_t)(((uint64_t)x * e) >> 30);
    }
    uint64_t r = k >= 22u ? ((uint64_t)x << (k - 22u)) : ((uint64_t)x >> (22u - k));   // 2^40 / s = X 2^(k + 8), X in Q30
    const uint64_t prod = (uint64_t)s * r;                              // the estimate is within one unit: make it the
    if (prod > (1ULL << 40)) r -= 1;                                    // exact floor, so the Sinkhorn is bit-identical
    else if ((1ULL << 40) - prod >= s) r += 1;
    return r;
}
#define RECIP40(s) recip40(s)
#else
#define RECIP40(s) ((1ULL << 40) / (s))
#endif

// ------------------------------------------------------------------------------------------------ Q20 mix helpers
static inline uint32_t to_q20(uint32_t u) {
    uint32_t e = (u >> 23) & 0xFF;
    if (e == 0) return 0;
    uint32_t m = (u & 0x7FFFFFu) | 0x800000u;
    if (e >= 130) return m << (e - 130);
    uint32_t sh = 130 - e;
    return sh >= 32 ? 0 : (m >> sh);
}
static inline uint32_t from_q20(uint32_t q) {
    if (q == 0) return 0;
    uint32_t p = 31 - CLZ32(q);
    uint32_t man = p >= 23 ? (q >> (p - 23)) : (q << (23 - p));
    return ((p + 107) << 23) | (man & 0x7FFFFFu);
}
static inline uint32_t qdiv(uint32_t v, uint64_t recip) {
    return (uint32_t)(((uint64_t)v * recip) >> 20);
}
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
static inline uint16_t q20_to_bf16(uint32_t q) {
    uint32_t u = from_q20(q);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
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
static inline uint32_t sigmoid_q20(int32_t x_q20) {
    if (x_q20 >= 0) {
        uint32_t e = exp_neg_q20(-x_q20);
        return (uint32_t)((1ULL << 40) / (1048576u + e));
    } else {
        uint32_t e = exp_neg_q20(x_q20);
        return (uint32_t)(((uint64_t)e << 20) / (1048576u + e));
    }
}


// The mHC mix of one token (reference: kernel.py hc_split_sinkhorn, sinkhorn.cpp MHC_FUSED): ms_sum = sum of x^2 over the
// 4 x 5120 stream, proj[24] = fp32 projections x . fn, scale/base row-0 u16 records (cols 0..15 at u16 0.., 16..23 at u16
// 32..). Writes pre (4 x 32 B), post (4 x 32 B), comb_t (128 B) bf16 row-0 records at l1_out (zeroed here).
static void mix_math(float ms_sum, const float* proj, volatile tt_l1_ptr uint16_t* sc_p, volatile tt_l1_ptr uint16_t* bs_p,
                     uint32_t iters, uint32_t l1_out) {
    constexpr uint32_t EPS_Q = 1;
    volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_out);
    for (uint32_t i = 0; i < 96; ++i) z[i] = 0;
    const float ms_val = bf16_to_f32(f32_to_bf16(ms_sum * (1.0f / 20480.0f)));
    const float inv_rms = bf16_to_f32(f32_to_bf16(fast_rsqrt(ms_val)));
    int32_t v[24];
    for (uint32_t c = 0; c < 24; ++c) {
        const float s = bf16_to_f32(f32_to_bf16(proj[c]));
        const float m_norm = bf16_to_f32(f32_to_bf16(s * inv_rms));
        const uint32_t sb_off = (c < 16) ? c : (32u + (c - 16));
        const float sc = bf16_to_f32(sc_p[sb_off]);
        const float bs = bf16_to_f32(bs_p[sb_off]);
        v[c] = bf16_to_q20(f32_to_bf16(bf16_to_f32(f32_to_bf16(m_norm * sc)) + bs));
    }
    volatile tt_l1_ptr uint16_t* pre16  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_out);
    volatile tt_l1_ptr uint16_t* post16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_out + 128);
    volatile tt_l1_ptr uint16_t* comb16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_out + 256);
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t sq0 = sigmoid_q20(v[k]);
        uint16_t sb0 = q20_to_bf16(sq0);
        uint32_t sq0_round = to_q20(((uint32_t)sb0) << 16);
        pre16[k * 16] = (sq0_round == 0) ? 0x3586u : q20_to_bf16(sq0_round + EPS_Q);
        uint32_t sq1 = sigmoid_q20(v[4 + k]);
        uint16_t sb1 = q20_to_bf16(sq1);
        uint32_t sq1_round = to_q20(((uint32_t)sb1) << 16);
        post16[k * 16] = q20_to_bf16(sq1_round << 1);
    }
    uint32_t m[4][4];
    for (uint32_t r = 0; r < 4; ++r) {
        int32_t row_max = v[8 + r * 4];
        for (uint32_t c = 1; c < 4; ++c) {
            if (v[8 + r * 4 + c] > row_max) row_max = v[8 + r * 4 + c];
        }
        uint32_t e[4], sum_e = 0;
        for (uint32_t c = 0; c < 4; ++c) {
            e[c] = exp_neg_q20(v[8 + r * 4 + c] - row_max);
            sum_e += e[c];
        }
        uint64_t recip = (1ULL << 40) / (sum_e ? sum_e : 1u);
        for (uint32_t c = 0; c < 4; ++c) {
            uint32_t sm_q = qdiv(e[c], recip);
            uint16_t sm_b = q20_to_bf16(sm_q);
            uint32_t sm_round = to_q20(((uint32_t)sm_b) << 16);
            uint16_t sm_eps_b = (sm_round == 0) ? 0x3586u : q20_to_bf16(sm_round + EPS_Q);
            m[r][c] = to_q20(((uint32_t)sm_eps_b) << 16);
        }
    }
    for (uint32_t it = 0; it < 2 * iters - 1; ++it) {
        const bool cols = (it & 1) == 0;
        for (uint32_t a = 0; a < 4; ++a) {
            uint32_t s = EPS_Q;
            for (uint32_t b = 0; b < 4; ++b) s += cols ? m[b][a] : m[a][b];
            const uint64_t recip = RECIP40(s);
            for (uint32_t b = 0; b < 4; ++b) {
                if (cols) m[b][a] = qdiv(m[b][a], recip); else m[a][b] = qdiv(m[a][b], recip);
            }
        }
    }
    for (uint32_t r = 0; r < 4; ++r)
        for (uint32_t c = 0; c < 4; ++c) comb16[c * 16 + r] = q20_to_bf16(m[r][c]);
}

// pre/post/comb records at l1_out -> their DRAM tiles (row 0 / face 0 only)
template <typename A, typename B, typename C>
inline void mix_write(uint32_t l1_out, const A& prea, const B& posta, const C& comba) {
    for (uint32_t k = 0; k < 4; ++k) {
        noc_async_write(l1_out + k * 32, prea.get_noc_addr(k, 0), 32);
        noc_async_write(l1_out + 128 + k * 32, posta.get_noc_addr(k, 0), 32);
    }
    noc_async_write(l1_out + 256, comba.get_noc_addr(0, 0), 128);
}

#if defined(MODE_HUB)
// Norm hub for mhc_fused.cpp NORM_SYNC (BRISC of one core): wait for the 80 workers' sum(h_pre^2) slots (semaphore 0),
// inv = rsqrt(sum / 5120 + 1e-20), write it to word 0 of CB 2 of each of the 40 worker cores, then their semaphore 1.
// Args: n_workers, n_cores, then n_cores packed virtual core coordinates (x | y << 16).
#if defined(GLUE_TS)
static uint32_t g_ts[8];
static uint32_t g_nts = 0;
#define TS() do { if (g_nts < 8) g_ts[g_nts++] = (uint32_t)get_timestamp(); } while (0)
#else
#define TS() do { } while (0)
#endif
void kernel_main() {
    TS();
    const uint32_t n_workers = get_arg_val<uint32_t>(0);
    const uint32_t n_cores   = get_arg_val<uint32_t>(1);
    const uint32_t cb2 = get_write_ptr(2);
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    const uint64_t t0 = get_timestamp();
    while (*sem < n_workers) {                           // deadman: never hang the board on a lost increment
        if (get_timestamp() - t0 > 1000000000ull) break;
        invalidate_l1_cache();
    }
    invalidate_l1_cache();
    TS();
    int64_t sq = 0;
    for (uint32_t w = 0; w < n_workers; ++w) {
        sq += f32_to_q32(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb2 + w * 32)[0]);
    }
#if defined(HUB_MIX)
    constexpr uint32_t OUT_OFF = 8192;                   // above the 40 x 128 B projection slots at 2560
#else
    constexpr uint32_t OUT_OFF = 3072;
#endif
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb2 + OUT_OFF);
    out[0] = f32_bits(fast_rsqrt(q32_to_f32(sq) * (1.0f / 5120.0f)));
    for (uint32_t c = 0; c < n_cores; ++c) {
        const uint32_t xy = get_arg_val<uint32_t>(2 + c);
        noc_async_write(cb2 + OUT_OFF, get_noc_addr(xy & 0xFFFFu, xy >> 16, cb2), 32);
    }
    noc_async_write_barrier();
    for (uint32_t c = 0; c < n_cores; ++c) {
        const uint32_t xy = get_arg_val<uint32_t>(2 + c);
        noc_semaphore_inc(get_noc_addr(xy & 0xFFFFu, xy >> 16, get_semaphore(1)), 1);
    }
    TS();
#if defined(HUB_MIX)
    // MK_GLUE_PROJ: the mix of this stream, from the workers' stream sums (word 1 of their slots) and the 40 cores'
    // TRISC projection partials (semaphore 2). Args after the coordinates: scale, base, pre, post, comb, iters.
    const uint32_t a0 = 2 + n_cores;
    constexpr uint32_t PAGE16 = 2048;
    constexpr auto scale_args = TensorAccessorArgs<0>();
    constexpr auto base_args  = TensorAccessorArgs<scale_args.next_compile_time_args_offset()>();
    constexpr auto pre_args   = TensorAccessorArgs<base_args.next_compile_time_args_offset()>();
    constexpr auto post_args  = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    constexpr auto comb_args  = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    const auto scalea = TensorAccessor(scale_args, get_arg_val<uint32_t>(a0 + 0), PAGE16);
    const auto basea  = TensorAccessor(base_args, get_arg_val<uint32_t>(a0 + 1), PAGE16);
    const auto prea   = TensorAccessor(pre_args, get_arg_val<uint32_t>(a0 + 2), PAGE16);
    const auto posta  = TensorAccessor(post_args, get_arg_val<uint32_t>(a0 + 3), PAGE16);
    const auto comba  = TensorAccessor(comb_args, get_arg_val<uint32_t>(a0 + 4), PAGE16);
    const uint32_t iters = get_arg_val<uint32_t>(a0 + 5);
    const uint32_t l1_sb = cb2 + 8448, l1_out = cb2 + 8704;
    noc_async_read(scalea.get_noc_addr(0, 0), l1_sb, 64);
    noc_async_read(scalea.get_noc_addr(0, 512), l1_sb + 64, 64);
    noc_async_read(basea.get_noc_addr(0, 0), l1_sb + 128, 64);
    noc_async_read(basea.get_noc_addr(0, 512), l1_sb + 192, 64);
    const float ms_sum = sum_aligned(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb2) + 1, 8, n_workers);
    volatile tt_l1_ptr uint32_t* sem2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    const uint64_t t1 = get_timestamp();
    while (*sem2 < n_cores) {
        if (get_timestamp() - t1 > 1000000000ull) break;
        invalidate_l1_cache();
    }
    invalidate_l1_cache();
    TS();
    float proj[24];
    for (uint32_t c = 0; c < 24; ++c) {
        const uint32_t off = (c < 16) ? c : (16u + (c - 16));
        proj[c] = sum_aligned(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb2 + 2560) + off, 32, n_cores);
    }
    noc_async_read_barrier();
    TS();
    mix_math(ms_sum, proj, reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_sb),
             reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_sb + 128), iters, l1_out);
    TS();
    mix_write(l1_out, prea, posta, comba);
    noc_async_write_barrier();
    TS();
#if defined(GLUE_TS)
    {   // hub stamps (start, sem0, scatter, sem2, proj summed, mix done, end) -> words 24..31 of comb_t's page (row 6 of
        // face 0, never read by the consumers)
        volatile tt_l1_ptr uint32_t* tw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_out + 384);
        for (uint32_t k = 0; k < 8; ++k) tw[k] = k < g_nts ? g_ts[k] - g_ts[0] : 0;
        noc_async_write(l1_out + 384, comba.get_noc_addr(0, 192), 32);
        noc_async_write_barrier();
    }
#endif
#if defined(TAP_FOLD)
    if (get_arg_val<uint32_t>(a0 + 6)) tap_fold_send(get_arg_val<uint32_t>(a0 + 7), n_cores);
#endif
#endif
    noc_async_atomic_barrier();
}

#elif defined(MODE_HUB2)
// Two-RISC hub (MK_GLUE_HUB2, HUB_MIX semantics): the mix is split over the hub core's BRISC and NCRISC.
//   BRISC : norm hub (wait for the 80 h_pre^2 slots, rsqrt, scatter to the 40 worker cores) | its half of the mix
//   NCRISC: stream sum + the 40 projection partials -> v[24], pre/post sigmoids             | its half of the mix
// The halves: softmax rows 0-1 / 2-3, then every Sinkhorn half-iteration on columns (rows) 0-1 / 2-3, with an L1
// barrier per phase on two program semaphores (3: BRISC, 4: NCRISC; they reset to 0 every launch).
#if defined(GLUE_TS)
static uint32_t g_ts[8];
static uint32_t g_nts = 0;
#define TS() do { if (g_nts < 8) g_ts[g_nts++] = (uint32_t)get_timestamp(); } while (0)
#else
#define TS() do { } while (0)
#endif
static inline void hb_sync(volatile tt_l1_ptr uint32_t* mine, volatile tt_l1_ptr uint32_t* other, uint32_t k) {
    *mine = k;
    const uint64_t t0 = get_timestamp();
    while (*other < k) {
        if (get_timestamp() - t0 > 1000000000ull) return;
        invalidate_l1_cache();
    }
    invalidate_l1_cache();
}
static inline void hb_wait(volatile tt_l1_ptr uint32_t* sem, uint32_t n) {
    const uint64_t t0 = get_timestamp();
    while (*sem < n) {
        if (get_timestamp() - t0 > 1000000000ull) return;
        invalidate_l1_cache();
    }
    invalidate_l1_cache();
}
void kernel_main() {
#if defined(IS_WRITER)
    constexpr bool B = false;
#else
    constexpr bool B = true;
#endif
    constexpr uint32_t EPS_Q = 1, PAGE16 = 2048;
    TS();
    const uint32_t n_workers = get_arg_val<uint32_t>(0);
    const uint32_t n_cores   = get_arg_val<uint32_t>(1);
    const uint32_t a0 = 2 + n_cores;
    constexpr auto scale_args = TensorAccessorArgs<0>();
    constexpr auto base_args  = TensorAccessorArgs<scale_args.next_compile_time_args_offset()>();
    constexpr auto pre_args   = TensorAccessorArgs<base_args.next_compile_time_args_offset()>();
    constexpr auto post_args  = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    constexpr auto comb_args  = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    const auto scalea = TensorAccessor(scale_args, get_arg_val<uint32_t>(a0 + 0), PAGE16);
    const auto basea  = TensorAccessor(base_args, get_arg_val<uint32_t>(a0 + 1), PAGE16);
    const auto prea   = TensorAccessor(pre_args, get_arg_val<uint32_t>(a0 + 2), PAGE16);
    const auto posta  = TensorAccessor(post_args, get_arg_val<uint32_t>(a0 + 3), PAGE16);
    const auto comba  = TensorAccessor(comb_args, get_arg_val<uint32_t>(a0 + 4), PAGE16);
    const uint32_t iters = get_arg_val<uint32_t>(a0 + 5);
    const uint32_t cb2 = get_write_ptr(2);
    const uint32_t l1_sb = cb2 + 8448, l1_out = cb2 + 8704, S = cb2 + 9216;
    volatile tt_l1_ptr uint32_t* cnt_b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    volatile tt_l1_ptr uint32_t* cnt_n = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    volatile tt_l1_ptr uint32_t* mine  = B ? cnt_b : cnt_n;
    volatile tt_l1_ptr uint32_t* other = B ? cnt_n : cnt_b;
    volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(S + 64);    // [4][4] Q20
    volatile tt_l1_ptr int32_t*  v = reinterpret_cast<volatile tt_l1_ptr int32_t*>(S + 128);    // [24] Q20
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));

    const uint32_t my_sb = B ? S + 512 : l1_sb;                  // each RISC reads its own scale / base copy
    noc_async_read(scalea.get_noc_addr(0, 0), my_sb, 64);
    noc_async_read(scalea.get_noc_addr(0, 512), my_sb + 64, 64);
    noc_async_read(basea.get_noc_addr(0, 0), my_sb + 128, 64);
    noc_async_read(basea.get_noc_addr(0, 512), my_sb + 192, 64);
    if (B) {
        hb_wait(sem0, n_workers);
        TS();
        volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb2 + 8192);
        out[0] = f32_bits(fast_rsqrt(sum_aligned(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb2), 8, n_workers) * (1.0f / 5120.0f)));
        for (uint32_t c = 0; c < n_cores; ++c) {
            const uint32_t xy = get_arg_val<uint32_t>(2 + c);
            noc_async_write(cb2 + 8192, get_noc_addr(xy & 0xFFFFu, xy >> 16, cb2), 32);
        }
        noc_async_write_barrier();
        for (uint32_t c = 0; c < n_cores; ++c) {
            const uint32_t xy = get_arg_val<uint32_t>(2 + c);
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFFu, xy >> 16, get_semaphore(1)), 1);
        }
        TS();
    } else {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_out);
        for (uint32_t i = 0; i < 96; ++i) z[i] = 0;
        hb_wait(sem0, n_workers);
    }
    // both RISCs: the stream statistic, then half of the 24 projection columns each -> v[c]
    {
        const float ms_val = bf16_to_f32(f32_to_bf16(
            sum_aligned(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb2) + 1, 8, n_workers) * (1.0f / 20480.0f)));
        const float inv_rms = bf16_to_f32(f32_to_bf16(fast_rsqrt(ms_val)));
        hb_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), n_cores);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint16_t* sc_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(my_sb);
        volatile tt_l1_ptr uint16_t* bs_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(my_sb + 128);
        for (uint32_t c = B ? 12u : 0u; c < (B ? 24u : 12u); ++c) {
            const uint32_t off = (c < 16) ? c : (16u + (c - 16));
            const float sv = bf16_to_f32(f32_to_bf16(
                sum_aligned(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb2 + 2560) + off, 32, n_cores)));
            const float m_norm = bf16_to_f32(f32_to_bf16(sv * inv_rms));
            const uint32_t sb_off = (c < 16) ? c : (32u + (c - 16));
            v[c] = bf16_to_q20(f32_to_bf16(bf16_to_f32(f32_to_bf16(m_norm * bf16_to_f32(sc_p[sb_off]))) + bf16_to_f32(bs_p[sb_off])));
        }
    }
    if (!B) {
        volatile tt_l1_ptr uint16_t* pre16  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_out);
        volatile tt_l1_ptr uint16_t* post16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_out + 128);
        for (uint32_t k = 0; k < 4; ++k) {
            uint32_t sq0 = sigmoid_q20(v[k]);
            uint32_t sq0_round = to_q20(((uint32_t)q20_to_bf16(sq0)) << 16);
            pre16[k * 16] = (sq0_round == 0) ? 0x3586u : q20_to_bf16(sq0_round + EPS_Q);
            uint32_t sq1 = sigmoid_q20(v[4 + k]);
            uint32_t sq1_round = to_q20(((uint32_t)q20_to_bf16(sq1)) << 16);
            post16[k * 16] = q20_to_bf16(sq1_round << 1);
        }
    }
    hb_sync(mine, other, 1);
    if (B) TS();
    const uint32_t lo = B ? 0 : 2;
    for (uint32_t r = lo; r < lo + 2; ++r) {                     // softmax + eps of comb rows (bf16-rounded like stock)
        int32_t row_max = v[8 + r * 4];
        for (uint32_t c = 1; c < 4; ++c) {
            if (v[8 + r * 4 + c] > row_max) row_max = v[8 + r * 4 + c];
        }
        uint32_t e[4], sum_e = 0;
        for (uint32_t c = 0; c < 4; ++c) {
            e[c] = exp_neg_q20(v[8 + r * 4 + c] - row_max);
            sum_e += e[c];
        }
        const uint64_t recip = (1ULL << 40) / (sum_e ? sum_e : 1u);
        for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t sm_round = to_q20(((uint32_t)q20_to_bf16(qdiv(e[c], recip))) << 16);
            const uint16_t sm_eps_b = (sm_round == 0) ? 0x3586u : q20_to_bf16(sm_round + EPS_Q);
            m[r * 4 + c] = to_q20(((uint32_t)sm_eps_b) << 16);
        }
    }
    hb_sync(mine, other, 2);
    for (uint32_t it = 0; it < 2 * iters - 1; ++it) {
        const bool cols = (it & 1) == 0;
        for (uint32_t a = lo; a < lo + 2; ++a) {
            uint32_t s = EPS_Q;
            for (uint32_t b = 0; b < 4; ++b) s += cols ? m[b * 4 + a] : m[a * 4 + b];
            const uint64_t recip = RECIP40(s);
            for (uint32_t b = 0; b < 4; ++b) {
                if (cols) m[b * 4 + a] = qdiv(m[b * 4 + a], recip); else m[a * 4 + b] = qdiv(m[a * 4 + b], recip);
            }
        }
        hb_sync(mine, other, 3 + it);
    }
    if (B) {
        TS();
        volatile tt_l1_ptr uint16_t* comb16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_out + 256);
        for (uint32_t r = 0; r < 4; ++r)
            for (uint32_t c = 0; c < 4; ++c) comb16[c * 16 + r] = q20_to_bf16(m[r * 4 + c]);
        mix_write(l1_out, prea, posta, comba);
        noc_async_write_barrier();
        TS();
#if defined(GLUE_TS)
        volatile tt_l1_ptr uint32_t* tw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_out + 384);
        for (uint32_t k = 0; k < 8; ++k) tw[k] = k < g_nts ? g_ts[k] - g_ts[0] : 0;
        noc_async_write(l1_out + 384, comba.get_noc_addr(0, 192), 32);
        noc_async_write_barrier();
#endif
#if defined(TAP_FOLD)
        if (get_arg_val<uint32_t>(a0 + 6)) tap_fold_send(get_arg_val<uint32_t>(a0 + 7), n_cores);
#endif
        noc_async_atomic_barrier();
    }
}

#elif defined(MODE_MIX)
void kernel_main() {
    const uint32_t part_addr  = get_arg_val<uint32_t>(0);   // [1,80,1,1] TILE: page w word 0 = sum x^2 of worker w
    const uint32_t proj_addr  = get_arg_val<uint32_t>(1);   // [1,NP,32,32] fp32 TILE: row 0 cols 0..23 of each page
    const uint32_t scale_addr = get_arg_val<uint32_t>(2);
    const uint32_t base_addr  = get_arg_val<uint32_t>(3);
    const uint32_t pre_addr   = get_arg_val<uint32_t>(4);
    const uint32_t post_addr  = get_arg_val<uint32_t>(5);
    const uint32_t comb_addr  = get_arg_val<uint32_t>(6);
    const uint32_t iters      = get_arg_val<uint32_t>(7);
    const uint32_t n_part     = get_arg_val<uint32_t>(8);   // 80
    const uint32_t n_proj     = get_arg_val<uint32_t>(9);   // NP
    constexpr uint32_t PAGE16 = 2048, PAGE32 = 4096, cb = 0;
    constexpr auto part_args  = TensorAccessorArgs<0>();
    constexpr auto proj_args  = TensorAccessorArgs<part_args.next_compile_time_args_offset()>();
    constexpr auto scale_args = TensorAccessorArgs<proj_args.next_compile_time_args_offset()>();
    constexpr auto base_args  = TensorAccessorArgs<scale_args.next_compile_time_args_offset()>();
    constexpr auto pre_args   = TensorAccessorArgs<base_args.next_compile_time_args_offset()>();
    constexpr auto post_args  = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    constexpr auto comb_args  = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    const auto parta  = TensorAccessor(part_args, part_addr, PAGE16);
    const auto proja  = TensorAccessor(proj_args, proj_addr, PAGE32);
    const auto scalea = TensorAccessor(scale_args, scale_addr, PAGE16);
    const auto basea  = TensorAccessor(base_args, base_addr, PAGE16);
    const auto prea   = TensorAccessor(pre_args, pre_addr, PAGE16);
    const auto posta  = TensorAccessor(post_args, post_addr, PAGE16);
    const auto comba  = TensorAccessor(comb_args, comb_addr, PAGE16);

    cb_reserve_back(cb, 16);
    const uint32_t l1 = get_write_ptr(cb);
    const uint32_t l1_part  = l1;                  // n_part x 32 B
    const uint32_t l1_proj  = l1 + 4096;           // n_proj x 128 B (64 B face 0 row 0, 64 B face 1 row 0)
    const uint32_t l1_sb    = l1 + 4096 + 12288;   // scale 64+64, base 64+64
    const uint32_t l1_out   = l1_sb + 512;         // pre 4 x 32 B, post 4 x 32 B, comb 128 B

    for (uint32_t w = 0; w < n_part; ++w) noc_async_read(parta.get_noc_addr(w, 0), l1_part + w * 32, 32);
    for (uint32_t p = 0; p < n_proj; ++p) {
        noc_async_read(proja.get_noc_addr(p, 0), l1_proj + p * 128, 64);
        noc_async_read(proja.get_noc_addr(p, 1024), l1_proj + p * 128 + 64, 64);
    }
    noc_async_read(scalea.get_noc_addr(0, 0), l1_sb, 64);
    noc_async_read(scalea.get_noc_addr(0, 512), l1_sb + 64, 64);
    noc_async_read(basea.get_noc_addr(0, 0), l1_sb + 128, 64);
    noc_async_read(basea.get_noc_addr(0, 512), l1_sb + 192, 64);
    noc_async_read_barrier();

    int64_t ms_q = 0;
    for (uint32_t w = 0; w < n_part; ++w) {
        ms_q += f32_to_q32(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_part + w * 32)[0]);
    }
    float proj[24];
    for (uint32_t c = 0; c < 24; ++c) {
        int64_t acc = 0;
        const uint32_t off = (c < 16) ? c : (16u + (c - 16));         // word in the 128 B row-0 record of a page
        for (uint32_t p = 0; p < n_proj; ++p) {
            acc += f32_to_q32(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_proj + p * 128)[off]);
        }
        proj[c] = q32_to_f32(acc);
    }
    mix_math(q32_to_f32(ms_q), proj, reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_sb),
             reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_sb + 128), iters, l1_out);
    mix_write(l1_out, prea, posta, comba);
    noc_async_write_barrier();
}

#elif defined(MODE_NORM)
void kernel_main() {
#if defined(IS_WRITER)
    constexpr uint32_t cb = 1, is_writer = 1;
#else
    constexpr uint32_t cb = 0, is_writer = 0;
#endif
    const uint32_t part_addr = get_arg_val<uint32_t>(0);   // [1,80,1,1] TILE: page w word 8 = sum h_pre^2 of worker w
    const uint32_t hpre_addr = get_arg_val<uint32_t>(1);   // [1,1,1,5120] bf16 TILE
    const uint32_t w_addr    = get_arg_val<uint32_t>(2);   // norm weight [1,1,1,5120] bf16 TILE
    const uint32_t h_addr    = get_arg_val<uint32_t>(3);   // out [1,1,1,5120] bf16 TILE
    const uint32_t h32_addr  = get_arg_val<uint32_t>(4);   // out [1,1,1,5120] fp32 TILE (0 = none)
    const uint32_t cid       = get_arg_val<uint32_t>(5);   // 0..39
    const uint32_t n_part    = get_arg_val<uint32_t>(6);   // 80
    const uint32_t wid = cid * 2u + is_writer;             // 0..79, column tiles 2 wid, 2 wid + 1
    constexpr uint32_t PAGE16 = 2048, PAGE32 = 4096;
    constexpr auto part_args = TensorAccessorArgs<0>();
    constexpr auto hpre_args = TensorAccessorArgs<part_args.next_compile_time_args_offset()>();
    constexpr auto w_args    = TensorAccessorArgs<hpre_args.next_compile_time_args_offset()>();
    constexpr auto h_args    = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto h32_args  = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    const auto parta = TensorAccessor(part_args, part_addr, PAGE16);
    const auto hprea = TensorAccessor(hpre_args, hpre_addr, PAGE16);
    const auto wa    = TensorAccessor(w_args, w_addr, PAGE16);
    const auto ha    = TensorAccessor(h_args, h_addr, PAGE16);
    const auto h32a  = TensorAccessor(h32_args, h32_addr, PAGE32);

    cb_reserve_back(cb, 4);
    const uint32_t l1 = get_write_ptr(cb);
    const uint32_t l1_part = l1;                 // n_part x 32 B (words 8..15 of each partial page)
    const uint32_t l1_in   = l1 + 4096;          // per tile: h_pre f0 (32 B), h_pre f1 (32 B), w f0, w f1 -> 128 B
    const uint32_t l1_out  = l1 + 4096 + 256;    // per tile: bf16 f0, f1 (64 B) + fp32 f0, f1 (128 B) -> 192 B

    for (uint32_t w = 0; w < n_part; ++w) noc_async_read(parta.get_noc_addr(w, 32), l1_part + w * 32, 32);
    for (uint32_t t = 0; t < 2; ++t) {
        const uint32_t c = wid * 2u + t;
        noc_async_read(hprea.get_noc_addr(c, 0), l1_in + t * 128, 32);
        noc_async_read(hprea.get_noc_addr(c, 512), l1_in + t * 128 + 32, 32);
        noc_async_read(wa.get_noc_addr(c, 0), l1_in + t * 128 + 64, 32);
        noc_async_read(wa.get_noc_addr(c, 512), l1_in + t * 128 + 96, 32);
    }
    noc_async_read_barrier();

    int64_t sq = 0;
    for (uint32_t w = 0; w < n_part; ++w) {
        sq += f32_to_q32(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_part + w * 32)[0]);
    }
    const float inv = fast_rsqrt(q32_to_f32(sq) * (1.0f / 5120.0f));

    for (uint32_t t = 0; t < 2; ++t) {
        const uint32_t c = wid * 2u + t;
        volatile tt_l1_ptr uint16_t* hp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_in + t * 128);
        volatile tt_l1_ptr uint16_t* wv = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_in + t * 128 + 64);
        volatile tt_l1_ptr uint16_t* o16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_out + t * 192);
        volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_out + t * 192 + 64);
        for (uint32_t i = 0; i < 32; ++i) {
            const uint16_t b = f32_to_bf16((bf16_to_f32(hp[i]) * inv) * bf16_to_f32(wv[i]));
            o16[i] = b;
            o32[i] = ((uint32_t)b) << 16;
        }
        noc_async_write(l1_out + t * 192, ha.get_noc_addr(c, 0), 32);
        noc_async_write(l1_out + t * 192 + 32, ha.get_noc_addr(c, 512), 32);
        if (h32_addr != 0) {
            noc_async_write(l1_out + t * 192 + 64, h32a.get_noc_addr(c, 0), 64);
            noc_async_write(l1_out + t * 192 + 128, h32a.get_noc_addr(c, 1024), 64);
        }
    }
    noc_async_write_barrier();
}
#elif defined(MODE_ROWNORM)
// MK_ROWNORM: rms_norm of one row [1,1,1,W] bf16 (W = 32 * n_workers) over n_workers data-movement RISCs, one column
// tile each, with a hub core: sum of squares per tile -> hub (semaphore 0) -> rsqrt(sum / W + 1e-20) back (semaphore 1)
// -> h = bf16(fp32(fp32(x * inv) * w)) (bit-identical to the float expression). Replaces a one-core stock rms_norm.
static inline uint32_t rn_rne(uint32_t p, uint32_t sh) { return (p + (1u << (sh - 1u)) - 1u + ((p >> sh) & 1u)) >> sh; }
static inline uint16_t rn_mul3(uint16_t hb, uint32_t inv_m, int32_t inv_e, uint16_t wb) {
    const uint32_t e1 = (hb >> 7) & 0xFFu, e2 = (wb >> 7) & 0xFFu;
    const uint16_t sgn = (uint16_t)((hb ^ wb) & 0x8000u);
    if (e1 == 0 || e2 == 0) return sgn;
    const uint32_t m1 = (hb & 0x7Fu) | 0x80u, m2 = (wb & 0x7Fu) | 0x80u;
    uint32_t p = m1 * inv_m;
    int32_t e = (int32_t)e1 + inv_e - 127;
    uint32_t t;
    if (p & 0x80000000u) { t = rn_rne(p, 8); e += 1; } else { t = rn_rne(p, 7); }
    if (t >> 24) { t >>= 1; e += 1; }
    if (e <= -24) return sgn;
    p = t * m2;
    e = e + (int32_t)e2 - 127;
    if (p & 0x80000000u) { t = rn_rne(p, 8); e += 1; } else { t = rn_rne(p, 7); }
    if (t >> 24) { t >>= 1; e += 1; }
    uint32_t b = rn_rne(t, 16);
    if (b >> 8) { b >>= 1; e += 1; }
    if (e <= 0) return sgn;                                 // underflow: flush to zero (no denormals)
    if (e >= 255) return (uint16_t)(sgn | 0x7F80u);         // overflow: inf, as the float expression gives
    return (uint16_t)(sgn | ((uint32_t)e << 7) | (b & 0x7Fu));
}
static inline void rn_wait(volatile tt_l1_ptr uint32_t* p, uint32_t v) {
    const uint64_t t0 = get_timestamp();
    while (*p < v) {
        if (get_timestamp() - t0 > 1000000000ull) return;
        invalidate_l1_cache();
    }
    invalidate_l1_cache();
}
void kernel_main() {
#if defined(IS_HUB)
    // args: n_workers, n_cores, inv_n (fp32 bits), s_rows, then n_cores packed worker core coordinates
    const uint32_t n_workers = get_arg_val<uint32_t>(0);
    const uint32_t n_cores   = get_arg_val<uint32_t>(1);
    const float inv_n        = bits_f32(get_arg_val<uint32_t>(2));
    const uint32_t s_rows    = get_arg_val<uint32_t>(3);
    const uint32_t cb2 = get_write_ptr(2);
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(sem0, n_workers);
    noc_semaphore_set(sem0, 0u);
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb2 + 3072);
    for (uint32_t r = 0; r < s_rows; ++r) {
        float sq_tot = 0.0f;
        for (uint32_t w = 0; w < n_workers; ++w) {
            sq_tot += bits_f32(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb2 + w * 32)[r]);
        }
        out[r] = f32_bits(fast_rsqrt(sq_tot * inv_n));
    }
    for (uint32_t c = 0; c < n_cores; ++c) {
        const uint32_t xy = get_arg_val<uint32_t>(4 + c);
        noc_async_write(cb2 + 3072, get_noc_addr(xy & 0xFFFFu, xy >> 16, cb2), 32);
    }
    noc_async_write_barrier();
    for (uint32_t c = 0; c < n_cores; ++c) {
        const uint32_t xy = get_arg_val<uint32_t>(4 + c);
        noc_semaphore_inc(get_noc_addr(xy & 0xFFFFu, xy >> 16, get_semaphore(1)), 1);
        noc_semaphore_inc(get_noc_addr(xy & 0xFFFFu, xy >> 16, get_semaphore(2)), 1);
    }
    noc_async_atomic_barrier();
#else
#if defined(IS_WRITER)
    constexpr uint32_t cb = 1, is_writer = 1, my_sem_id = 2;
#else
    constexpr uint32_t cb = 0, is_writer = 0, my_sem_id = 1;
#endif
    // args: x, w, h addresses, core index, hub coordinate, s_rows (1..8), kt (1..2), t_off (+ optional cos, sin, rope_wid0)
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t h_addr = get_arg_val<uint32_t>(2);
    const uint32_t cid    = get_arg_val<uint32_t>(3);
    const uint32_t hub_xy = get_arg_val<uint32_t>(4);
    const uint32_t s_rows = get_arg_val<uint32_t>(5);
    const uint32_t kt     = get_arg_val<uint32_t>(6);
    const uint32_t t_off  = get_arg_val<uint32_t>(7);
    const uint32_t wid = cid * 2u + is_writer;              // worker index (0..79)
    const uint32_t t_base = wid * kt;
    constexpr uint32_t PAGE16 = 2048;
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto h_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto xa = TensorAccessor(x_args, x_addr, PAGE16);
    const auto wa = TensorAccessor(w_args, w_addr, PAGE16);
    const auto ha = TensorAccessor(h_args, h_addr, PAGE16);
#if defined(ROPE_FUSED)
    const uint32_t cos_addr  = get_arg_val<uint32_t>(8);
    const uint32_t sin_addr  = get_arg_val<uint32_t>(9);
    const uint32_t rope_wid0 = get_arg_val<uint32_t>(10);
    constexpr auto cos_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    cb_reserve_back(cb, 4);
#else
    cb_reserve_back(cb, 3);
#endif
    const uint32_t l1 = get_write_ptr(cb);                  // page 0: x rows (<=1024 B), w rows (<=128 B), slot (32 B); pages 1..2: out tiles
    const uint32_t r_bytes = s_rows * 32u;
    for (uint32_t k = 0; k < kt; ++k) {
        const uint32_t t = t_base + k;
        noc_async_read(xa.get_noc_addr(t_off + t, 0),   l1 + k * 512u,        r_bytes);
        noc_async_read(xa.get_noc_addr(t_off + t, 512), l1 + k * 512u + 256u, r_bytes);
        noc_async_read(wa.get_noc_addr(t, 0),           l1 + 1024u + k * 64u,       32);
        noc_async_read(wa.get_noc_addr(t, 512),         l1 + 1024u + k * 64u + 32u, 32);
    }
#if defined(ROPE_FUSED)
    if (wid >= rope_wid0) {
        const auto ca = TensorAccessor(cos_args, cos_addr, PAGE16);
        const auto sa = TensorAccessor(sin_args, sin_addr, PAGE16);
        const uint32_t rp = wid - rope_wid0;
        noc_async_read(ca.get_noc_addr(rp, 0),   l1 + 3u * PAGE16,        r_bytes);
        noc_async_read(ca.get_noc_addr(rp, 512), l1 + 3u * PAGE16 + 256u, r_bytes);
        noc_async_read(sa.get_noc_addr(rp, 0),   l1 + 3u * PAGE16 + 512u, r_bytes);
        noc_async_read(sa.get_noc_addr(rp, 512), l1 + 3u * PAGE16 + 768u, r_bytes);
    }
#endif
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* slot = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + 1152u);
    for (uint32_t r = 0; r < s_rows; ++r) {
        float sq = 0.0f;
        for (uint32_t k = 0; k < kt; ++k) {
            volatile tt_l1_ptr uint16_t* xf0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1 + k * 512u + r * 32u);
            volatile tt_l1_ptr uint16_t* xf1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1 + k * 512u + 256u + r * 32u);
            for (uint32_t i = 0; i < 16u; ++i) {
                const float v0 = bf16_to_f32(xf0[i]);
                const float v1 = bf16_to_f32(xf1[i]);
                sq += v0 * v0 + v1 * v1;
            }
        }
        slot[r] = f32_bits(sq);
    }
    const uint32_t hx = hub_xy & 0xFFFFu, hy = hub_xy >> 16;
    const uint32_t cb2 = get_write_ptr(2);
    noc_async_write(l1 + 1152u, get_noc_addr(hx, hy, cb2 + wid * 32u), 32);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(0)), 1);
    noc_async_atomic_barrier();
    // Zero output tile padding in L1 while hub computes rsqrt (hides zeroing cost off the critical path)
    const uint32_t ot_base = l1 + PAGE16;
    volatile tt_l1_ptr uint32_t* oz = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ot_base);
    const uint32_t n_words = (kt * PAGE16) / 4u;
    for (uint32_t i = 0; i < n_words; ++i) oz[i] = 0;
    volatile tt_l1_ptr uint32_t* my_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(my_sem_id));
    noc_semaphore_wait(my_sem, 1u);
    noc_semaphore_set(my_sem, 0u);
    invalidate_l1_cache();
    for (uint32_t r = 0; r < s_rows; ++r) {
        const float inv = bits_f32(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb2)[r]);
        for (uint32_t k = 0; k < kt; ++k) {
            volatile tt_l1_ptr uint16_t* xf0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1 + k * 512u + r * 32u);
            volatile tt_l1_ptr uint16_t* xf1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1 + k * 512u + 256u + r * 32u);
            volatile tt_l1_ptr uint16_t* wv  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1 + 1024u + k * 64u);
            const uint32_t ot = ot_base + k * PAGE16;
            volatile tt_l1_ptr uint16_t* o0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ot + r * 32u);
            volatile tt_l1_ptr uint16_t* o1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ot + 512u + r * 32u);
            for (uint32_t i = 0; i < 16u; ++i) {
                o0[i] = f32_to_bf16((bf16_to_f32(xf0[i]) * inv) * bf16_to_f32(wv[i]));
                o1[i] = f32_to_bf16((bf16_to_f32(xf1[i]) * inv) * bf16_to_f32(wv[16u + i]));
            }
#if defined(ROPE_FUSED)
            if (wid >= rope_wid0) {
                for (uint32_t f = 0; f < 2u; ++f) {
                    volatile tt_l1_ptr uint16_t* op = (f == 0u) ? o0 : o1;
                    volatile tt_l1_ptr uint16_t* cp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1 + 3u * PAGE16 + f * 256u + r * 32u);
                    volatile tt_l1_ptr uint16_t* sp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1 + 3u * PAGE16 + 512u + f * 256u + r * 32u);
                    for (uint32_t i = 0; i < 16u; i += 2u) {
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
            }
#endif
        }
    }
    for (uint32_t k = 0; k < kt; ++k) {
        noc_async_write(ot_base + k * PAGE16, ha.get_noc_addr(t_base + k, 0), PAGE16);
    }
    noc_async_write_barrier();
#endif
}
#endif
