"""Pure-Tenstorrent traced DSpark drafter on the 1x8 Wormhole B0 mesh (0 host CPU FLOPs).

Three draft blocks (`mtp.0-2`), each: window attention over a 128-entry ring of the main model's
`main_x` keys, MoE of 128 resident bfp4 experts (top-3 + shared), and mHC.
Every mathematical operation — including embedding/mask/RoPE tile preparation, in-place ring append,
top-3 router (`sqrt(softplus(x)) + bias`) into 3 fixed 6-expert `SlotCatOp` groups, the 5-step
sequential rank-256 Markov head + vocab-sharded argmax, and the fp32 confidence projection — runs
100% on the 8 Wormhole chips inside a captured `ttnn` trace, returning a single 128-byte packet
(`5 x int32` draft token IDs + `5 x float32` confidences).
"""
import os
import torch
import ttnn
from mesh import to_dev, mm, rms_norm, shard, rep, TP
from mhc import MHC
from attn import Attention, all_reduce_sum, NEG, WIN, D
from moe import LIMIT, ROUTE_SCALE
import rope

BLOCK, NOISE, TARGETS, NEXP_D, TOPK_D, RANK = 5, 128799, (37, 38, 39), 128, 3, 256
DIM, HC = 5120, 4
MAX_APP = 6
PAGE16, PAGE32 = 2048, 4096


_DSPARK_KERNEL_SRC = r"""
// SPDX-License-Identifier: Apache-2.0
// Pure-Tenstorrent DSpark device kernels on Wormhole B0 (dataflow RISCs):
//   - MODE_DSPARK_PREPARE     : 64-worker tilizer for x_in [1,4,5,5120], RoPE tables, mask [1,1,5,133], tok_state
//   - MODE_DSPARK_RING_APPEND : 16-core in-place ring write + RoPE rotation for 0..6 main_x keys
//   - MODE_DSPARK_ROUTE       : 1-core exact top-3 router (sqrt(softplus(x))+bias) -> 3 x 6-expert SlotCat ctrl pages
//   - MODE_DSPARK_MK_EMBED    : 1-core 8-shard argmax reduction + on-device Markov embedding lookup & tilize
//   - MODE_DSPARK_ROW_ARGMAX  : 64-worker vocab-shard (16160 cols) base+markov logit sum & argmax reduction
//   - MODE_DSPARK_FINAL_PACK  : 1-core final draft-5 winner + fp32 confidence pack into 128-byte out_rm_dev
//   - MODE_DSPARK_PACK_MH     : 64-worker zero-allocation copy from (mh37,mh38,mh39) or mh_all into mh_in
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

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

static inline float bits_to_f32(uint32_t u) {
    union { uint32_t u; float f; } v = { u };
    return v.f;
}

static inline void rotate_tile_rows(
    volatile tt_l1_ptr uint16_t* xp,
    volatile tt_l1_ptr uint16_t* cp,
    volatile tt_l1_ptr uint16_t* sp,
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
                const float s0 = bf16_to_f32(sp[idx]);
                const float s1 = bf16_to_f32(sp[idx + 1u]);
                xp[idx]      = f32_to_bf16(x0 * c0 - x1 * s0);
                xp[idx + 1u] = f32_to_bf16(x1 * c1 + x0 * s1);
            }
        }
    }
}

static inline void decode_best_candidate(
    volatile tt_l1_ptr uint16_t* gp,
    int32_t* out_q,
    uint32_t* out_tok
) {
    const uint32_t vbits = (uint32_t)(gp[0] & 0x7FFu)
                         | (((uint32_t)(gp[1] & 0x7FFu)) << 11)
                         | (((uint32_t)(gp[2] & 0x3FFu)) << 22);
    const uint32_t gtok  = (uint32_t)(gp[3] & 0x7FFu)
                         | (((uint32_t)(gp[4] & 0x7FFu)) << 11);
    *out_q = (int32_t)vbits;
    *out_tok = gtok;
}

static inline uint32_t clz32_fast(uint32_t x) {
    uint32_t n = 0u;
    if (!(x & 0xFFFF0000u)) { n += 16u; x <<= 16; }
    if (!(x & 0xFF000000u)) { n += 8u;  x <<= 8;  }
    if (!(x & 0xF0000000u)) { n += 4u;  x <<= 4;  }
    if (!(x & 0xC0000000u)) { n += 2u;  x <<= 2;  }
    if (!(x & 0x80000000u)) { n += 1u; }
    return n;
}

static inline int32_t bf16_to_q14(uint16_t b) {
    const uint32_t e = (b >> 7) & 0xFFu;
    if (e < 106u) return 0;
    if (e >= 142u) return (b & 0x8000u) ? -0x3FFFFFFF : 0x3FFFFFFF;
    const uint32_t m = (b & 0x7Fu) | 0x80u; // value = m * 2^(e - 134); Q14 = m * 2^(e - 120)
    const int32_t q = (e >= 120u) ? (int32_t)(m << (e - 120u)) : (int32_t)(m >> (120u - e));
    return (b & 0x8000u) ? -q : q;
}

static inline uint16_t q14_to_bf16(int32_t q) {
    if (q == 0) return 0u;
    uint32_t sgn = 0u, u = (uint32_t)q;
    if (q < 0) { sgn = 0x80000000u; u = 0u - u; }
    const uint32_t p = 31u - clz32_fast(u);
    const uint32_t man = (p >= 23u) ? (u >> (p - 23u)) : (u << (23u - p));
    const uint32_t f32 = sgn | ((p + 113u) << 23) | (man & 0x7FFFFFu); // exp = p - 14 + 127
    return (uint16_t)((f32 + 0x7FFFu + ((f32 >> 16) & 1u)) >> 16);
}

#if defined(MODE_DSPARK_ROUTE)
static inline int32_t f32_bits_to_q20(uint32_t u) {
    const uint32_t sgn = u & 0x80000000u;
    const int32_t e = (int32_t)((u >> 23) & 0xFFu) - 127;
    if (e < -21) return 0;
    if (e >= 10) return sgn ? -0x3FFFFFFF : 0x3FFFFFFF;
    const uint32_t m = (u & 0x7FFFFFu) | 0x800000u;
    const int32_t q = (e >= 3) ? (int32_t)(m << (e - 3)) : (int32_t)(m >> (3 - e));
    return sgn ? -q : q;
}

static inline uint16_t uq20_to_bf16_fast(uint32_t q) {
    if (q == 0u) return 0u;
    const uint32_t p = 31u - clz32_fast(q);
    const uint32_t man = (p >= 23u) ? (q >> (p - 23u)) : (q << (23u - p));
    const uint32_t u = ((p + 107u) << 23) | (man & 0x7FFFFFu);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline uint32_t exp_neg_q20(int32_t x_q20) {
    if (x_q20 >= 0) return 1048576u;
    if (x_q20 < -(20 << 20)) return 0u;
    const int32_t t = (int32_t)(((int64_t)x_q20 * 1512775LL) >> 20);
    const int32_t k = t >> 20;
    const uint32_t f = (uint32_t)(t & 0xFFFFF);
    uint32_t p = 162u;
    p = 1398u    + (uint32_t)(((uint64_t)p * f) >> 20);
    p = 10085u   + (uint32_t)(((uint64_t)p * f) >> 20);
    p = 58201u   + (uint32_t)(((uint64_t)p * f) >> 20);
    p = 251904u  + (uint32_t)(((uint64_t)p * f) >> 20);
    p = 726817u  + (uint32_t)(((uint64_t)p * f) >> 20);
    p = 1048576u + (uint32_t)(((uint64_t)p * f) >> 20);
    const int32_t sh = -k;
    return (sh >= 32) ? 0u : (p >> sh);
}

static inline int32_t log1p_q20(uint32_t z_q20) {
    if (z_q20 == 0u) return 0;
    uint32_t u = 1048576u + z_q20;
    int32_t add_ln2 = 0;
    if (u > 1482910u) {
        u >>= 1;
        add_ln2 = 726817;
    }
    const int32_t diff = (int32_t)u - 1048576;
    const uint32_t den = u + 1048576u;
    int32_t s;
    if (diff >= 0) {
        s = (int32_t)(((uint32_t)diff << 11) / (den >> 9));
    } else {
        s = -(int32_t)(((uint32_t)(-diff) << 11) / (den >> 9));
    }
    const int32_t s2 = (int32_t)(((int64_t)s * (int64_t)s) >> 20);
    int32_t poly = 116508;
    poly = 149797  + (int32_t)(((int64_t)poly * s2) >> 20);
    poly = 209715  + (int32_t)(((int64_t)poly * s2) >> 20);
    poly = 349525  + (int32_t)(((int64_t)poly * s2) >> 20);
    poly = 1048576 + (int32_t)(((int64_t)poly * s2) >> 20);
    return add_ln2 + (int32_t)(((int64_t)(2 * s) * poly) >> 20);
}

static inline int32_t softplus_sqrt_q20(int32_t xq) {
    if (xq <= -(40 << 20)) return 0;
    if (xq <= -(10 << 20)) return (int32_t)exp_neg_q20(xq >> 1);
    const int32_t ax = (xq < 0) ? -xq : xq;
    const int32_t sp = ((xq > 0) ? xq : 0) + log1p_q20(exp_neg_q20(-ax));
    if (sp <= 0) return 0;
    uint64_t n = ((uint64_t)(uint32_t)sp) << 20;
    uint64_t res = 0ULL;
    uint64_t bit = 1ULL << 50;
    while (bit > n) bit >>= 2;
    while (bit != 0ULL) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return (int32_t)res;
}
#endif

void kernel_main() {
    constexpr uint32_t PAGE = 2048;

#if defined(MODE_DSPARK_PREPARE)
    const uint32_t in_rm_addr    = get_arg_val<uint32_t>(0);
    const uint32_t noise_rm_addr = get_arg_val<uint32_t>(1);
    const uint32_t cos_all_addr  = get_arg_val<uint32_t>(2);
    const uint32_t sin_all_addr  = get_arg_val<uint32_t>(3);
    const uint32_t x_in_addr     = get_arg_val<uint32_t>(4);
    const uint32_t cos_dr_addr   = get_arg_val<uint32_t>(5);
    const uint32_t sin_dr_addr   = get_arg_val<uint32_t>(6);
    const uint32_t cos_ap_addr   = get_arg_val<uint32_t>(7);
    const uint32_t sin_ap_addr   = get_arg_val<uint32_t>(8);
    const uint32_t mask_addr     = get_arg_val<uint32_t>(9);
    const uint32_t tok_st_addr   = get_arg_val<uint32_t>(10);
    const uint32_t max_pos_rows  = get_arg_val<uint32_t>(11);
    const uint32_t cid           = get_arg_val<uint32_t>(12);

    constexpr auto a0  = TensorAccessorArgs<0>();
    constexpr auto a1  = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2  = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3  = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
    constexpr auto a4  = TensorAccessorArgs<a3.next_compile_time_args_offset()>();
    constexpr auto a5  = TensorAccessorArgs<a4.next_compile_time_args_offset()>();
    constexpr auto a6  = TensorAccessorArgs<a5.next_compile_time_args_offset()>();
    constexpr auto a7  = TensorAccessorArgs<a6.next_compile_time_args_offset()>();
    constexpr auto a8  = TensorAccessorArgs<a7.next_compile_time_args_offset()>();
    constexpr auto a9  = TensorAccessorArgs<a8.next_compile_time_args_offset()>();
    constexpr auto a10 = TensorAccessorArgs<a9.next_compile_time_args_offset()>();

    const auto in_rm_ac = TensorAccessor(a0, in_rm_addr, 10304u);

#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0;
    const uint32_t wid = cid;           // 0..31
#else
    constexpr uint32_t cb_id = 1;
    const uint32_t wid = 32u + cid;     // 32..63
#endif

    cb_reserve_back(cb_id, 10);
    const uint32_t base_l1 = get_write_ptr(cb_id);
    const uint32_t buf_hdr = base_l1;

    noc_async_read(in_rm_ac.get_noc_addr(0) + 10240u, buf_hdr, 64u);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* hdr32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_hdr);
    const uint32_t next_tok = hdr32[0];
    const uint32_t pos      = hdr32[1];
    const uint32_t app_pos  = hdr32[2];
    const uint32_t app_n    = hdr32[3];

    if (wid < 54u) {
        const auto noise_ac = TensorAccessor(a1, noise_rm_addr, 10240u);
        const auto x_in_ac  = TensorAccessor(a4, x_in_addr, PAGE);
        const uint32_t t_start = wid * 3u;
        const uint32_t t_end   = (t_start + 3u <= 160u) ? (t_start + 3u) : 160u;
        const uint32_t cnt     = t_end - t_start;
        const uint32_t buf_e0  = base_l1 + PAGE;
        const uint32_t buf_ns  = base_l1 + 2u * PAGE;
        const uint32_t buf_tl  = base_l1 + 3u * PAGE;

        noc_async_read(in_rm_ac.get_noc_addr(0) + (uint64_t)(t_start * 64u), buf_e0, cnt * 64u);
        noc_async_read(noise_ac.get_noc_addr(0) + (uint64_t)(t_start * 64u), buf_ns, cnt * 64u);
        volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_tl);
        for (uint32_t i = 0; i < cnt * 512u; ++i) z32[i] = 0;
        noc_async_read_barrier();

        volatile tt_l1_ptr uint32_t* e32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_e0);
        volatile tt_l1_ptr uint32_t* n32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_ns);
        for (uint32_t k = 0; k < cnt; ++k) {
            const uint32_t tp = buf_tl + k * PAGE;
            volatile tt_l1_ptr uint32_t* t32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tp);
            const uint32_t b32 = k * 16u;
            for (uint32_t i = 0; i < 8u; ++i) {
                t32[i]        = e32[b32 + i];
                t32[128u + i] = e32[b32 + 8u + i];
            }
            for (uint32_t r = 1u; r < 5u; ++r) {
                const uint32_t f0 = r * 8u;
                const uint32_t f1 = 128u + r * 8u;
                for (uint32_t i = 0; i < 8u; ++i) {
                    t32[f0 + i] = n32[b32 + i];
                    t32[f1 + i] = n32[b32 + 8u + i];
                }
            }
            for (uint32_t c = 0; c < 4u; ++c) {
                noc_async_write_page(c * 160u + t_start + k, x_in_ac, tp);
            }
        }
        noc_async_write_barrier();
    } else if (wid == 54u) {
        const auto cos_all_ac = TensorAccessor(a2, cos_all_addr, 128u);
        const auto sin_all_ac = TensorAccessor(a3, sin_all_addr, 128u);
        const auto cos_dr_ac  = TensorAccessor(a5, cos_dr_addr, PAGE);
        const auto sin_dr_ac  = TensorAccessor(a6, sin_dr_addr, PAGE);
        const uint32_t buf_rc = base_l1 + PAGE;
        const uint32_t buf_rs = buf_rc + 128u;
        const uint32_t buf_c0 = base_l1 + 2u * PAGE;
        const uint32_t buf_c1 = base_l1 + 3u * PAGE;
        const uint32_t buf_s0 = base_l1 + 4u * PAGE;
        const uint32_t buf_s1 = base_l1 + 5u * PAGE;
        volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_c0);
        for (uint32_t i = 0; i < 4u * 512u; ++i) z32[i] = 0;
        volatile tt_l1_ptr uint32_t* c0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_c0);
        volatile tt_l1_ptr uint32_t* c1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_c1);
        volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_s0);
        volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_s1);
        volatile tt_l1_ptr uint32_t* rc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_rc);
        volatile tt_l1_ptr uint32_t* rs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_rs);
        for (uint32_t r = 0; r < 5u; ++r) {
            uint32_t p = pos + 1u + r;
            if (p >= max_pos_rows) p = max_pos_rows - 1u;
            noc_async_read(cos_all_ac.get_noc_addr(p), buf_rc, 128u);
            noc_async_read(sin_all_ac.get_noc_addr(p), buf_rs, 128u);
            noc_async_read_barrier();
            for (uint32_t i = 0; i < 8u; ++i) {
                c0[r * 8u + i]        = rc[i];
                c0[128u + r * 8u + i] = rc[8u + i];
                c1[r * 8u + i]        = rc[16u + i];
                c1[128u + r * 8u + i] = rc[24u + i];
                s0[r * 8u + i]        = rs[i];
                s0[128u + r * 8u + i] = rs[8u + i];
                s1[r * 8u + i]        = rs[16u + i];
                s1[128u + r * 8u + i] = rs[24u + i];
            }
        }
        noc_async_write_page(0, cos_dr_ac, buf_c0);
        noc_async_write_page(1, cos_dr_ac, buf_c1);
        noc_async_write_page(0, sin_dr_ac, buf_s0);
        noc_async_write_page(1, sin_dr_ac, buf_s1);
        noc_async_write_barrier();
    } else if (wid == 55u) {
        if (app_n > 0u) {
            const auto cos_all_ac = TensorAccessor(a2, cos_all_addr, 128u);
            const auto sin_all_ac = TensorAccessor(a3, sin_all_addr, 128u);
            const auto cos_ap_ac  = TensorAccessor(a7, cos_ap_addr, PAGE);
            const auto sin_ap_ac  = TensorAccessor(a8, sin_ap_addr, PAGE);
            const uint32_t buf_rc = base_l1 + PAGE;
            const uint32_t buf_rs = buf_rc + 128u;
            const uint32_t buf_c0 = base_l1 + 2u * PAGE;
            const uint32_t buf_c1 = base_l1 + 3u * PAGE;
            const uint32_t buf_s0 = base_l1 + 4u * PAGE;
            const uint32_t buf_s1 = base_l1 + 5u * PAGE;
            volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_c0);
            for (uint32_t i = 0; i < 4u * 512u; ++i) z32[i] = 0;
            volatile tt_l1_ptr uint32_t* c0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_c0);
            volatile tt_l1_ptr uint32_t* c1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_c1);
            volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_s0);
            volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_s1);
            volatile tt_l1_ptr uint32_t* rc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_rc);
            volatile tt_l1_ptr uint32_t* rs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_rs);
            const uint32_t nr = (app_n <= 6u) ? app_n : 6u;
            for (uint32_t r = 0; r < nr; ++r) {
                uint32_t p = app_pos + r;
                if (p >= max_pos_rows) p = max_pos_rows - 1u;
                noc_async_read(cos_all_ac.get_noc_addr(p), buf_rc, 128u);
                noc_async_read(sin_all_ac.get_noc_addr(p), buf_rs, 128u);
                noc_async_read_barrier();
                for (uint32_t i = 0; i < 8u; ++i) {
                    c0[r * 8u + i]        = rc[i];
                    c0[128u + r * 8u + i] = rc[8u + i];
                    c1[r * 8u + i]        = rc[16u + i];
                    c1[128u + r * 8u + i] = rc[24u + i];
                    s0[r * 8u + i]        = rs[i];
                    s0[128u + r * 8u + i] = rs[8u + i];
                    s1[r * 8u + i]        = rs[16u + i];
                    s1[128u + r * 8u + i] = rs[24u + i];
                }
            }
            noc_async_write_page(0, cos_ap_ac, buf_c0);
            noc_async_write_page(1, cos_ap_ac, buf_c1);
            noc_async_write_page(0, sin_ap_ac, buf_s0);
            noc_async_write_page(1, sin_ap_ac, buf_s1);
            noc_async_write_barrier();
        }
    } else if (wid == 56u) {
        const auto mask_ac = TensorAccessor(a9, mask_addr, PAGE);
        const uint32_t vis_lim = (pos + 1u < 128u) ? (pos + 1u) : 128u;
        const uint32_t buf_m = base_l1 + PAGE;
        for (uint32_t kt = 0; kt < 5u; ++kt) {
            volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_m);
            for (uint32_t i = 0; i < 512u; ++i) z32[i] = 0;
            if (kt < 4u && vis_lim < 128u) {
                volatile tt_l1_ptr uint16_t* m16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_m);
                for (uint32_t c = 0; c < 32u; ++c) {
                    const uint32_t gcol = kt * 32u + c;
                    if (gcol >= vis_lim) {
                        const uint32_t coff = (c < 16u) ? c : (256u + c - 16u);
                        for (uint32_t r = 0; r < 5u; ++r) {
                            m16[r * 16u + coff] = 0xCE6Eu;
                        }
                    }
                }
            }
            noc_async_write_page(kt, mask_ac, buf_m);
            noc_async_write_barrier();
        }
    } else if (wid == 57u) {
        const auto tok_st_ac = TensorAccessor(a10, tok_st_addr, 64u);
        const uint32_t buf_ts = base_l1 + PAGE;
        volatile tt_l1_ptr uint32_t* ts32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_ts);
        for (uint32_t i = 0; i < 16u; ++i) ts32[i] = 0;
        ts32[0] = next_tok;
        noc_async_write(buf_ts, tok_st_ac.get_noc_addr(0), 64u);
        noc_async_write_barrier();
    }

#elif defined(MODE_DSPARK_RING_APPEND)
    const uint32_t win_addr   = get_arg_val<uint32_t>(0);
    const uint32_t kv_addr    = get_arg_val<uint32_t>(1);
    const uint32_t cos_addr   = get_arg_val<uint32_t>(2);
    const uint32_t sin_addr   = get_arg_val<uint32_t>(3);
    const uint32_t in_rm_addr = get_arg_val<uint32_t>(4);
    const uint32_t cid        = get_arg_val<uint32_t>(5);   // 0..15

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
    constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset()>();

    const auto in_rm_ac = TensorAccessor(a4, in_rm_addr, 10304u);
    cb_reserve_back(0, 6);
    const uint32_t buf_hdr = get_write_ptr(0);
    noc_async_read(in_rm_ac.get_noc_addr(0) + 10240u, buf_hdr, 64u);
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* hdr32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_hdr);
    const uint32_t app_pos = hdr32[2];
    const uint32_t app_n   = hdr32[3];
    if (app_n > 0u) {
        const uint32_t nr     = (app_n <= 6u) ? app_n : 6u;
        const auto win_ac     = TensorAccessor(a0, win_addr, PAGE);
        const auto kv_ac      = TensorAccessor(a1, kv_addr, PAGE);
        const uint32_t buf_kv  = buf_hdr + PAGE;
        const uint32_t buf_win = buf_hdr + 2u * PAGE;

        noc_async_read_page(cid, kv_ac, buf_kv);
        if (cid >= 14u) {
            const auto cos_ac = TensorAccessor(a2, cos_addr, PAGE);
            const auto sin_ac = TensorAccessor(a3, sin_addr, PAGE);
            const uint32_t rt = cid - 14u;
            noc_async_read_page(rt, cos_ac, buf_hdr + 3u * PAGE);
            noc_async_read_page(rt, sin_ac, buf_hdr + 4u * PAGE);
        }
        noc_async_read_barrier();

        if (cid >= 14u) {
            rotate_tile_rows(
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_kv),
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_hdr + 3u * PAGE),
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_hdr + 4u * PAGE),
                nr
            );
        }

        volatile tt_l1_ptr uint32_t* row32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_kv);
        volatile tt_l1_ptr uint32_t* win32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_win);
        for (uint32_t r = 0; r < nr; ++r) {
            const uint32_t j = (app_pos + r) & 127u;
            const uint32_t tr = j >> 5;
            const uint32_t r_in_tile = j & 31u;
            const uint32_t win_page = tr * 16u + cid;

            noc_async_read_page(win_page, win_ac, buf_win);
            noc_async_read_barrier();

            const uint32_t f0_src = r * 8u;
            const uint32_t f1_src = f0_src + 128u;
            const uint32_t f0_dst = (r_in_tile < 16u) ? (r_in_tile * 8u) : (256u + (r_in_tile - 16u) * 8u);
            const uint32_t f1_dst = f0_dst + 128u;
            for (uint32_t i = 0; i < 8u; ++i) {
                win32[f0_dst + i] = row32[f0_src + i];
                win32[f1_dst + i] = row32[f1_src + i];
            }
            noc_async_write_page(win_page, win_ac, buf_win);
            noc_async_write_barrier();
        }
    }

#elif defined(MODE_DSPARK_ROUTE)
    constexpr uint32_t PAGE32 = 4096;
    const uint32_t sc_addr      = get_arg_val<uint32_t>(0);
    const uint32_t tbl_addr     = get_arg_val<uint32_t>(1);
    const uint32_t ctrl0_addr   = get_arg_val<uint32_t>(2);
    const uint32_t ctrl1_addr   = get_arg_val<uint32_t>(3);
    const uint32_t ctrl2_addr   = get_arg_val<uint32_t>(4);
    const uint32_t active_rows  = get_arg_val<uint32_t>(5);

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
    constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset()>();

    const auto sc_ac    = TensorAccessor(a0, sc_addr, PAGE32);
    const auto tbl_ac   = TensorAccessor(a1, tbl_addr, 2816u);
    const auto ctrl0_ac = TensorAccessor(a2, ctrl0_addr, 256u);
    const auto ctrl1_ac = TensorAccessor(a3, ctrl1_addr, 256u);
    const auto ctrl2_ac = TensorAccessor(a4, ctrl2_addr, 256u);

    cb_reserve_back(0, 12);
    const uint32_t buf_sc   = get_write_ptr(0);              // 4 * 4096 = 8 * 2048 B
    const uint32_t buf_tbl  = buf_sc + 8u * PAGE;            // 2816 B
    const uint32_t buf_ctrl = buf_sc + 10u * PAGE;           // 3 * 256 B

    for (uint32_t kt = 0; kt < 4u; ++kt) {
        noc_async_read_page(kt, sc_ac, buf_sc + kt * PAGE32);
    }
    noc_async_read(tbl_ac.get_noc_addr(0), buf_tbl, 2816u);
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* bias_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_tbl);
    volatile tt_l1_ptr uint16_t* adr9   = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_tbl + 512u);

    int32_t bias_q[128];
    for (uint32_t e = 0; e < 128u; ++e) {
        bias_q[e] = f32_bits_to_q20(bias_u[e]);
    }

    uint32_t top_idx[5][3];
    uint16_t top_wt[5][3];
    uint32_t used_mask[4] = {0u, 0u, 0u, 0u};

    const uint32_t nr = (active_rows <= 5u) ? active_rows : 5u;
    for (uint32_t r = 0; r < nr; ++r) {
        int32_t sc_row[128];
        int32_t sel_row[128];
        for (uint32_t kt = 0; kt < 4u; ++kt) {
            volatile tt_l1_ptr uint32_t* tp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_sc + kt * PAGE32);
            const uint32_t base_e = kt * 32u;
            for (uint32_t c = 0; c < 16u; ++c) {
                const int32_t v0 = softplus_sqrt_q20(f32_bits_to_q20(tp[r * 16u + c]));
                const int32_t v1 = softplus_sqrt_q20(f32_bits_to_q20(tp[256u + r * 16u + c]));
                sc_row[base_e + c]        = v0;
                sel_row[base_e + c]       = v0 + bias_q[base_e + c];
                sc_row[base_e + 16u + c]  = v1;
                sel_row[base_e + 16u + c] = v1 + bias_q[base_e + 16u + c];
            }
        }
        for (uint32_t k = 0; k < 3u; ++k) {
            int32_t best_v = -0x7FFFFFFF;
            uint32_t best_e = 0u;
            for (uint32_t e = 0; e < 128u; ++e) {
                if (sel_row[e] > best_v) {
                    best_v = sel_row[e];
                    best_e = e;
                }
            }
            top_idx[r][k] = best_e;
            sel_row[best_e] = -0x7FFFFFFF;
            used_mask[best_e >> 5] |= (1u << (best_e & 31u));
        }
        const uint32_t w0 = (uint32_t)sc_row[top_idx[r][0]];
        const uint32_t w1 = (uint32_t)sc_row[top_idx[r][1]];
        const uint32_t w2 = (uint32_t)sc_row[top_idx[r][2]];
        const uint32_t wsum = w0 + w1 + w2;
        if (wsum == 0u) {
            top_wt[r][0] = 0u;
            top_wt[r][1] = 0u;
            top_wt[r][2] = 0u;
        } else {
            // ROUTE_SCALE = 1.5 -> 1.5 * 2^20 = 1572864; compute 32-bit reciprocal once (1 hardware divu!)
            const uint32_t scale_rec = (uint32_t)((1572864ULL << 20) / (uint64_t)wsum);
            top_wt[r][0] = uq20_to_bf16_fast((uint32_t)(((uint64_t)w0 * scale_rec) >> 20));
            top_wt[r][1] = uq20_to_bf16_fast((uint32_t)(((uint64_t)w1 * scale_rec) >> 20));
            top_wt[r][2] = uq20_to_bf16_fast((uint32_t)(((uint64_t)w2 * scale_rec) >> 20));
        }
    }

    uint32_t used[18];
    uint8_t e2u[128];
    for (uint32_t e = 0; e < 128u; ++e) e2u[e] = 0xFFu;
    uint32_t n_u = 0u;
    for (uint32_t e = 0; e < 128u; ++e) {
        if (used_mask[e >> 5] & (1u << (e & 31u))) {
            e2u[e] = (uint8_t)n_u;
            used[n_u++] = e;
        }
    }
    if (n_u == 0u) {
        used[0] = 0u;
        n_u = 1u;
    }
    const uint32_t pad_e = used[n_u - 1u];
    for (uint32_t u = n_u; u < 18u; ++u) used[u] = pad_e;

    uint16_t wt_grid[18][5];
    for (uint32_t u = 0; u < 18u; ++u) {
        for (uint32_t r = 0; r < 5u; ++r) wt_grid[u][r] = 0u;
    }
    for (uint32_t r = 0; r < nr; ++r) {
        for (uint32_t k = 0; k < 3u; ++k) {
            const uint32_t u = (uint32_t)e2u[top_idx[r][k]];
            if (u < 18u) wt_grid[u][r] = top_wt[r][k];
        }
    }

    volatile tt_l1_ptr uint32_t* zc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_ctrl);
    for (uint32_t i = 0; i < 3u * 64u; ++i) zc[i] = 0;

    for (uint32_t g = 0; g < 3u; ++g) {
        volatile tt_l1_ptr uint16_t* c16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_ctrl + g * 256u);
        for (uint32_t k = 0; k < 6u; ++k) {
            const uint32_t u = g * 6u + k;
            const uint32_t e = used[u];
            for (uint32_t j = 0; j < 9u; ++j) {
                c16[k * 10u + j] = adr9[e * 9u + j];
            }
            c16[k * 10u + 9u] = wt_grid[u][0];
            for (uint32_t r = 0; r < 5u; ++r) {
                c16[64u + k * 8u + r] = wt_grid[u][r];
            }
        }
    }
    noc_async_write(buf_ctrl + 0u,   ctrl0_ac.get_noc_addr(0), 256u);
    noc_async_write(buf_ctrl + 256u, ctrl1_ac.get_noc_addr(0), 256u);
    noc_async_write(buf_ctrl + 512u, ctrl2_ac.get_noc_addr(0), 256u);
    noc_async_write_barrier();

#elif defined(MODE_DSPARK_MK_EMBED)
    const uint32_t tok_st_addr = get_arg_val<uint32_t>(0);
    const uint32_t gath_addr   = get_arg_val<uint32_t>(1);
    const uint32_t mk_emb_addr = get_arg_val<uint32_t>(2);
    const uint32_t me_i_addr   = get_arg_val<uint32_t>(3);
    const uint32_t me_all_addr = get_arg_val<uint32_t>(4);
    const uint32_t step_i      = get_arg_val<uint32_t>(5);

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
    constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset()>();

    const auto tok_st_ac = TensorAccessor(a0, tok_st_addr, 64u);
    const auto gath_ac   = TensorAccessor(a1, gath_addr, PAGE);
    const auto mk_emb_ac = TensorAccessor(a2, mk_emb_addr, 512u);
    const auto me_i_ac   = TensorAccessor(a3, me_i_addr, PAGE);
    const auto me_all_ac = TensorAccessor(a4, me_all_addr, PAGE);

    cb_reserve_back(0, 20);
    const uint32_t buf_st   = get_write_ptr(0);
    const uint32_t buf_gath = buf_st + PAGE;           // 8 pages
    const uint32_t buf_rm   = buf_st + 9u * PAGE;      // 1 page (512 B)
    const uint32_t buf_ti   = buf_st + 10u * PAGE;     // 8 pages

    noc_async_read(tok_st_ac.get_noc_addr(0), buf_st, 64u);
    if (step_i > 0u) {
        for (uint32_t c = 0; c < 8u; ++c) {
            noc_async_read_page(c, gath_ac, buf_gath + c * PAGE);
        }
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* st32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_st);
    uint32_t tok = st32[0];
    if (step_i > 0u) {
        int32_t win_q = -0x7FFFFFFF;
        uint32_t win_tok = 0u;
        for (uint32_t c = 0; c < 8u; ++c) {
            int32_t cq;
            uint32_t ct;
            decode_best_candidate(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_gath + c * PAGE), &cq, &ct);
            if (c == 0u || cq > win_q || (cq == win_q && ct < win_tok)) {
                win_q = cq;
                win_tok = ct;
            }
        }
        st32[step_i] = win_tok;
        tok = win_tok;
        noc_async_write(buf_st, tok_st_ac.get_noc_addr(0), 64u);
        noc_async_write_barrier();
    }
    if (tok >= 129280u) tok = 0u;

    noc_async_read(mk_emb_ac.get_noc_addr(tok), buf_rm, 512u);
    if (step_i > 0u) {
        for (uint32_t kt = 0; kt < 8u; ++kt) {
            noc_async_read_page(kt, me_all_ac, buf_ti + kt * PAGE);
        }
    } else {
        volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_ti);
        for (uint32_t i = 0; i < 8u * 512u; ++i) z32[i] = 0;
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* rm32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_rm);
    const uint32_t one_tile = buf_st + 18u * PAGE;
    volatile tt_l1_ptr uint32_t* ot32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_tile);
    for (uint32_t i = 0; i < 512u; ++i) ot32[i] = 0;

    for (uint32_t kt = 0; kt < 8u; ++kt) {
        const uint32_t b32 = kt * 16u;
        for (uint32_t i = 0; i < 8u; ++i) {
            ot32[i]        = rm32[b32 + i];
            ot32[128u + i] = rm32[b32 + 8u + i];
        }
        noc_async_write_page(kt, me_i_ac, one_tile);
        noc_async_write_barrier();

        volatile tt_l1_ptr uint32_t* all32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_ti + kt * PAGE);
        const uint32_t f0 = step_i * 8u;
        const uint32_t f1 = 128u + step_i * 8u;
        for (uint32_t i = 0; i < 8u; ++i) {
            all32[f0 + i] = rm32[b32 + i];
            all32[f1 + i] = rm32[b32 + 8u + i];
        }
        noc_async_write_page(kt, me_all_ac, buf_ti + kt * PAGE);
        noc_async_write_barrier();
    }

#elif defined(MODE_DSPARK_ROW_ARGMAX)
    const uint32_t base_lg_addr  = get_arg_val<uint32_t>(0);
    const uint32_t bias_i_addr   = get_arg_val<uint32_t>(1);
    const uint32_t chip_off_addr = get_arg_val<uint32_t>(2);
    const uint32_t loc_best_addr = get_arg_val<uint32_t>(3);
    const uint32_t step_i        = get_arg_val<uint32_t>(4);
    const uint32_t hub_xy        = get_arg_val<uint32_t>(5);
    const uint32_t cid           = get_arg_val<uint32_t>(6);   // 0..31

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();

    const auto base_ac = TensorAccessor(a0, base_lg_addr, PAGE);
    const auto bias_ac = TensorAccessor(a1, bias_i_addr, PAGE);

#if !defined(IS_WRITER)
    const uint32_t wid = cid;           // 0..31
    cb_reserve_back(0, 4);
    const uint32_t work = get_write_ptr(0);
#else
    const uint32_t wid = 32u + cid;     // 32..63
    cb_reserve_back(1, 2);
    const uint32_t work = get_write_ptr(1);
#endif
    const uint32_t xch = get_write_ptr(0) + PAGE;
    const uint32_t hx = hub_xy & 0xFFFFu, hy = hub_xy >> 16;

    const uint32_t t0 = wid * 8u;
    const uint32_t t1 = (t0 + 8u <= 505u) ? (t0 + 8u) : ((t0 < 505u) ? 505u : t0);
    const uint32_t roff = step_i * 32u;

    const uint32_t buf_b = work;
    const uint32_t buf_d = work + 512u;
    for (uint32_t t = t0; t < t1; ++t) {
        const uint32_t k = t - t0;
        const uint64_t bn = base_ac.get_noc_addr(t);
        const uint64_t dn = bias_ac.get_noc_addr(t);
        noc_async_read(bn + roff,        buf_b + k * 64u,       32u);
        noc_async_read(bn + 512u + roff, buf_b + k * 64u + 32u, 32u);
        noc_async_read(dn,               buf_d + k * 64u,       32u);
        noc_async_read(dn + 512u,        buf_d + k * 64u + 32u, 32u);
    }
    if (wid == 0u) {
        const auto off_ac = TensorAccessor(a2, chip_off_addr, 64u);
        noc_async_read(off_ac.get_noc_addr(0), work + 1024u, 64u);
    }
    noc_async_read_barrier();

    int32_t best_q = -0x7FFFFFFF;
    uint32_t best_col = 0u;
    volatile tt_l1_ptr uint16_t* bp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_b);
    volatile tt_l1_ptr uint16_t* dp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_d);
    for (uint32_t t = t0; t < t1; ++t) {
        const uint32_t k = t - t0;
        for (uint32_t c = 0; c < 32u; ++c) {
            const int32_t v = bf16_to_q14(bp[k * 32u + c]) + bf16_to_q14(dp[k * 32u + c]);
            if (v > best_q) {
                best_q = v;
                best_col = t * 32u + c;
            }
        }
    }

    if (wid == 0u) {
        volatile tt_l1_ptr uint32_t* x32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xch);
        x32[0] = (uint32_t)best_q;
        x32[1] = best_col;
        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        noc_semaphore_wait(sem0, 63u);
        noc_semaphore_set(sem0, 0);

        int32_t win_q = best_q;
        uint32_t win_col = best_col;
        for (uint32_t w = 1u; w < 64u; ++w) {
            const int32_t wq = (int32_t)x32[w * 4u + 0u];
            const uint32_t wc = x32[w * 4u + 1u];
            if (wq > win_q) {
                win_q = wq;
                win_col = wc;
            }
        }
        const uint32_t chip_col_base = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(work + 1024u)[0];
        const uint32_t gtok = chip_col_base + win_col;
        const uint32_t vbits = (uint32_t)win_q;

        const uint32_t out_page = get_write_ptr(0) + 2u * PAGE;
        volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_page);
        for (uint32_t i = 0; i < 512u; ++i) z32[i] = 0;
        volatile tt_l1_ptr uint16_t* o16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_page);
        o16[0] = (uint16_t)(0x4000u | (vbits & 0x7FFu));
        o16[1] = (uint16_t)(0x4000u | ((vbits >> 11) & 0x7FFu));
        o16[2] = (uint16_t)(0x4000u | ((vbits >> 22) & 0x3FFu));
        o16[3] = (uint16_t)(0x4000u | (gtok & 0x7FFu));
        o16[4] = (uint16_t)(0x4000u | ((gtok >> 11) & 0x7FFu));

        const auto lb_ac = TensorAccessor(a3, loc_best_addr, PAGE);
        noc_async_write_page(0, lb_ac, out_page);
        noc_async_write_barrier();
    } else {
        const uint32_t pkt = work + 1088u;
        volatile tt_l1_ptr uint32_t* p32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pkt);
        p32[0] = (uint32_t)best_q;
        p32[1] = best_col;
        p32[2] = 0u;
        p32[3] = 0u;
        noc_async_write(pkt, get_noc_addr(hx, hy, xch + wid * 16u), 16u);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(0)), 1);
    }

#elif defined(MODE_DSPARK_FINAL_PACK)
    constexpr uint32_t PAGE32 = 4096;
    const uint32_t tok_st_addr = get_arg_val<uint32_t>(0);
    const uint32_t gath_addr   = get_arg_val<uint32_t>(1);
    const uint32_t conf_addr   = get_arg_val<uint32_t>(2);
    const uint32_t out_rm_addr = get_arg_val<uint32_t>(3);

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();

    const auto tok_st_ac = TensorAccessor(a0, tok_st_addr, 64u);
    const auto gath_ac   = TensorAccessor(a1, gath_addr, PAGE);
    const auto conf_ac   = TensorAccessor(a2, conf_addr, PAGE32);
    const auto out_rm_ac = TensorAccessor(a3, out_rm_addr, 128u);

    cb_reserve_back(0, 14);
    const uint32_t buf_st   = get_write_ptr(0);
    const uint32_t buf_gath = buf_st + PAGE;
    const uint32_t buf_conf = buf_st + 9u * PAGE;      // 4096 B
    const uint32_t buf_out  = buf_st + 11u * PAGE;     // 128 B

    noc_async_read(tok_st_ac.get_noc_addr(0), buf_st, 64u);
    for (uint32_t c = 0; c < 8u; ++c) {
        noc_async_read_page(c, gath_ac, buf_gath + c * PAGE);
    }
    noc_async_read_page(0, conf_ac, buf_conf);
    noc_async_read_barrier();

    int32_t win_q = -0x7FFFFFFF;
    uint32_t win_tok = 0u;
    for (uint32_t c = 0; c < 8u; ++c) {
        int32_t cq;
        uint32_t ct;
        decode_best_candidate(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_gath + c * PAGE), &cq, &ct);
        if (c == 0u || cq > win_q || (cq == win_q && ct < win_tok)) {
            win_q = cq;
            win_tok = ct;
        }
    }

    volatile tt_l1_ptr uint32_t* st32  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_st);
    volatile tt_l1_ptr uint32_t* cf32  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_conf);
    volatile tt_l1_ptr uint32_t* out32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_out);
    for (uint32_t i = 0; i < 32u; ++i) out32[i] = 0;

    out32[0] = st32[1];
    out32[1] = st32[2];
    out32[2] = st32[3];
    out32[3] = st32[4];
    out32[4] = win_tok;
    out32[5] = st32[0];
    for (uint32_t r = 0; r < 5u; ++r) {
        out32[8u + r] = cf32[r * 16u];
    }

    noc_async_write(buf_out, out_rm_ac.get_noc_addr(0), 128u);
    noc_async_write_barrier();

#elif defined(MODE_DSPARK_PACK_MH)
    const uint32_t mh0_addr = get_arg_val<uint32_t>(0);
    const uint32_t mh1_addr = get_arg_val<uint32_t>(1);
    const uint32_t mh2_addr = get_arg_val<uint32_t>(2);
    const uint32_t dst_addr = get_arg_val<uint32_t>(3);
    const uint32_t cid      = get_arg_val<uint32_t>(4);   // 0..31

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();

    const auto mh0_ac = TensorAccessor(a0, mh0_addr, PAGE);
    const auto dst_ac = TensorAccessor(a3, dst_addr, PAGE);

#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0;
    const uint32_t wid = cid;           // 0..31
#else
    constexpr uint32_t cb_id = 1;
    const uint32_t wid = 32u + cid;     // 32..63
#endif
    cb_reserve_back(cb_id, 9);
    const uint32_t buf = get_write_ptr(cb_id);

    const uint32_t p0 = wid * 8u;
    if (p0 < 480u) {
        const uint32_t cnt = (p0 + 8u <= 480u) ? 8u : (480u - p0);
        if (mh1_addr == 0u) {
            for (uint32_t k = 0; k < cnt; ++k) {
                noc_async_read_page(p0 + k, mh0_ac, buf + k * PAGE);
            }
        } else {
            const auto mh1_ac = TensorAccessor(a1, mh1_addr, PAGE);
            const auto mh2_ac = TensorAccessor(a2, mh2_addr, PAGE);
            for (uint32_t k = 0; k < cnt; ++k) {
                const uint32_t p = p0 + k;
                if (p < 160u) {
                    noc_async_read_page(p, mh0_ac, buf + k * PAGE);
                } else if (p < 320u) {
                    noc_async_read_page(p - 160u, mh1_ac, buf + k * PAGE);
                } else {
                    noc_async_read_page(p - 320u, mh2_ac, buf + k * PAGE);
                }
            }
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < cnt; ++k) {
            noc_async_write_page(p0 + k, dst_ac, buf + k * PAGE);
        }
        noc_async_write_barrier();
    }

#elif defined(MODE_DSPARK_FOLD5)
    // Pack the 5 live rows (320 B/tile) of 6 tiles from src [1,1,5,5120] (160 tiles) into 1 tile of dst [1,1,32,864] (27 tiles).
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t cid      = get_arg_val<uint32_t>(2);   // 0..31

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    const auto src_ac = TensorAccessor(a0, src_addr, PAGE);
    const auto dst_ac = TensorAccessor(a1, dst_addr, PAGE);

#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0;
    const uint32_t wid = cid;
#else
    constexpr uint32_t cb_id = 1;
    const uint32_t wid = 32u + cid;
#endif
    if (wid < 27u) {
        cb_reserve_back(cb_id, 2);
        const uint32_t buf = get_write_ptr(cb_id);
        volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
        for (uint32_t i = 0; i < 512u; ++i) z32[i] = 0;

        const uint32_t t0 = wid * 6u;
        const uint32_t t1 = (t0 + 6u <= 160u) ? (t0 + 6u) : 160u;
        for (uint32_t t = t0; t < t1; ++t) {
            const uint32_t k = t - t0;
            const uint64_t s_noc = src_ac.get_noc_addr(t);
            noc_async_read(s_noc,        buf + k * 320u,        160u);
            noc_async_read(s_noc + 512u, buf + k * 320u + 160u, 160u);
        }
        noc_async_read_barrier();
        noc_async_write_page(wid, dst_ac, buf);
        noc_async_write_barrier();
    }

#elif defined(MODE_DSPARK_UNFOLD5)
    // Fused 8-chip fp32 sum + RNE bf16 cast + unfold: gathered [1,8,32,864] -> dst [1,1,5,5120] (rows 5..31 guaranteed zero).
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t cid      = get_arg_val<uint32_t>(2);   // 0..31

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    const auto src_ac = TensorAccessor(a0, src_addr, PAGE);
    const auto dst_ac = TensorAccessor(a1, dst_addr, PAGE);

#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0;
    const uint32_t wid = cid;
#else
    constexpr uint32_t cb_id = 1;
    const uint32_t wid = 32u + cid;
#endif
    cb_reserve_back(cb_id, 3);
    const uint32_t buf_out = get_write_ptr(cb_id);
    const uint32_t buf_in  = buf_out + PAGE;
    volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_out);
    for (uint32_t i = 0; i < 512u; ++i) z32[i] = 0;

    volatile tt_l1_ptr uint16_t* out16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_out);
    volatile tt_l1_ptr uint16_t* in16  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_in);

    for (uint32_t t = wid; t < 160u; t += 64u) {
        const uint32_t f = t / 6u;
        const uint32_t k_off = (t - f * 6u) * 320u;
        for (uint32_t c = 0; c < 8u; ++c) {
            const uint64_t g_noc = src_ac.get_noc_addr(c * 27u + f) + k_off;
            noc_async_read(g_noc, buf_in + c * 320u, 320u);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < 80u; ++i) {
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            for (uint32_t c = 0; c < 8u; ++c) {
                acc0 += bf16_to_f32(in16[c * 160u + i]);
                acc1 += bf16_to_f32(in16[c * 160u + 80u + i]);
            }
            out16[i]        = f32_to_bf16(acc0);
            out16[256u + i] = f32_to_bf16(acc1);
        }
        noc_async_write_page(t, dst_ac, buf_out);
        noc_async_write_barrier();
    }
#endif
}
"""


class _DSparkOps:
    """Compiled descriptor helpers for all Pure-TT DSpark device kernels."""

    def __init__(self, dev):
        import collections
        self.dev = dev
        self._ct = {}
        self._trace_ags = None
        self._eager_ag_ring = collections.deque()
        self.crs1 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        self.crs16 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 1))])
        self.coords16 = [(x, y) for y in range(2) for x in range(8)]
        self.crs32 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))])
        self.coords32 = [(x, y) for y in range(4) for x in range(8)]

        wc0 = dev.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        self.hub_xy = int(wc0.x) | (int(wc0.y) << 16)

        def _cb1(n_pages):
            return [
                ttnn.CBDescriptor(
                    total_size=n_pages * PAGE16,
                    core_ranges=self.crs1,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE16)],
                )
            ]

        def _cb32_pair(p0, p1=None):
            p1 = p0 if p1 is None else p1
            return [
                ttnn.CBDescriptor(
                    total_size=p0 * PAGE16,
                    core_ranges=self.crs32,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE16)],
                ),
                ttnn.CBDescriptor(
                    total_size=p1 * PAGE16,
                    core_ranges=self.crs32,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=PAGE16)],
                ),
            ]

        self.cb_prep = _cb32_pair(10)
        self.cb_pack = _cb32_pair(9)
        self.cb_ar5 = _cb32_pair(3)
        self.cb_argmax = _cb32_pair(4, 2)
        self.sem_argmax = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.crs32, initial_value=0)]
        self.cb_ring = [
            ttnn.CBDescriptor(
                total_size=6 * PAGE16,
                core_ranges=self.crs16,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE16)],
            )
        ]
        self.cb_route = _cb1(12)
        self.cb_mk = _cb1(20)
        self.cb_final = _cb1(14)

    def _ct_for(self, key, tensors):
        ct = self._ct.get(key)
        if ct is None:
            ct = []
            for t in tensors:
                ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            self._ct[key] = ct
        return ct

    def prepare(self, in_rm, noise_rm, cos_all, sin_all, x_in, cos_dr, sin_dr, cos_ap, sin_ap, mask, tok_st, max_pos_rows: int):
        tensors = [in_rm, noise_rm, cos_all, sin_all, x_in, cos_dr, sin_dr, cos_ap, sin_ap, mask, tok_st]
        ct = self._ct_for("prep", tensors)
        base = [int(t.buffer_address()) for t in tensors] + [int(max_pos_rows)]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(self.coords32):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_DSPARK_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_DSPARK_PREPARE", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_DSPARK_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_DSPARK_PREPARE", "1"), ("IS_WRITER", "1")],
                    runtime_args=rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=self.cb_prep,
        )
        ttnn.generic_op(tensors, prog)

    def ring_append(self, win, kv, cos_ap, sin_ap, in_rm):
        tensors = [win, kv, cos_ap, sin_ap, in_rm]
        ct = self._ct_for("ring", tensors)
        base = [int(t.buffer_address()) for t in tensors]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(self.coords16):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_DSPARK_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs16,
                    compile_time_args=ct,
                    defines=[("MODE_DSPARK_RING_APPEND", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=self.cb_ring,
        )
        ttnn.generic_op(tensors, prog)

    def route(self, sc_dev, exp_tbl, ctrl0, ctrl1, ctrl2, active_rows: int = BLOCK):
        tensors = [sc_dev, exp_tbl, ctrl0, ctrl1, ctrl2]
        ct = self._ct_for("route", tensors)
        rt = ttnn.RuntimeArgs()
        rt[0][0] = [int(t.buffer_address()) for t in tensors] + [int(active_rows)]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_DSPARK_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs1,
                    compile_time_args=ct,
                    defines=[("MODE_DSPARK_ROUTE", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=self.cb_route,
        )
        ttnn.generic_op(tensors, prog)

    def mk_embed_step(self, tok_st, gathered, mk_embed_dev, me_i, me_all, step_i: int):
        tensors = [tok_st, gathered, mk_embed_dev, me_i, me_all]
        ct = self._ct_for("mk_emb", tensors)
        rt = ttnn.RuntimeArgs()
        rt[0][0] = [int(t.buffer_address()) for t in tensors] + [int(step_i)]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_DSPARK_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs1,
                    compile_time_args=ct,
                    defines=[("MODE_DSPARK_MK_EMBED", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=self.cb_mk,
        )
        ttnn.generic_op(tensors, prog)

    def row_argmax(self, base_lg, bias_i, chip_off_dev, local_best, step_i: int):
        tensors = [base_lg, bias_i, chip_off_dev, local_best]
        ct = self._ct_for("argmax", tensors)
        base = [int(t.buffer_address()) for t in tensors] + [int(step_i), self.hub_xy]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(self.coords32):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_DSPARK_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_DSPARK_ROW_ARGMAX", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_DSPARK_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_DSPARK_ROW_ARGMAX", "1"), ("IS_WRITER", "1")],
                    runtime_args=rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=self.sem_argmax,
            cbs=self.cb_argmax,
        )
        ttnn.generic_op(tensors, prog)

    def final_pack(self, tok_st, gathered, conf_tile, out_rm):
        tensors = [tok_st, gathered, conf_tile, out_rm]
        ct = self._ct_for("final", tensors)
        rt = ttnn.RuntimeArgs()
        rt[0][0] = [int(t.buffer_address()) for t in tensors]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_DSPARK_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs1,
                    compile_time_args=ct,
                    defines=[("MODE_DSPARK_FINAL_PACK", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=self.cb_final,
        )
        ttnn.generic_op(tensors, prog)

    def pack_mh(self, mh0, dst_mh_in, mh1=None, mh2=None):
        m1 = mh0 if mh1 is None else mh1
        m2 = mh0 if mh2 is None else mh2
        tensors = [mh0, m1, m2, dst_mh_in]
        ct = self._ct_for("pack_mh", tensors)
        base = [
            int(mh0.buffer_address()),
            0 if mh1 is None else int(mh1.buffer_address()),
            0 if mh2 is None else int(mh2.buffer_address()),
            int(dst_mh_in.buffer_address()),
        ]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(self.coords32):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_DSPARK_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_DSPARK_PACK_MH", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_DSPARK_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_DSPARK_PACK_MH", "1"), ("IS_WRITER", "1")],
                    runtime_args=rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=self.cb_pack,
        )
        ttnn.generic_op(tensors, prog)

    def fold5(self, src, dst):
        tensors = [src, dst]
        ct = self._ct_for("fold5", tensors)
        base = [int(src.buffer_address()), int(dst.buffer_address())]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(self.coords32):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_DSPARK_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_DSPARK_FOLD5", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_DSPARK_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_DSPARK_FOLD5", "1"), ("IS_WRITER", "1")],
                    runtime_args=rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=self.cb_ar5,
        )
        ttnn.generic_op(tensors, prog)

    def unfold5(self, gathered, dst):
        tensors = [gathered, dst]
        ct = self._ct_for("unfold5", tensors)
        base = [int(gathered.buffer_address()), int(dst.buffer_address())]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(self.coords32):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_DSPARK_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_DSPARK_UNFOLD5", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_DSPARK_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_DSPARK_UNFOLD5", "1"), ("IS_WRITER", "1")],
                    runtime_args=rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=self.cb_ar5,
        )
        ttnn.generic_op(tensors, prog)

    def keep_or_free_ag(self, t):
        if self._trace_ags is not None:
            self._trace_ags.append(t)
            return
        if len(self._eager_ag_ring) >= 16:
            old = self._eager_ag_ring.popleft()
            try:
                ttnn.deallocate(old)
            except Exception:
                pass
        self._eager_ag_ring.append(t)

    def flush_eager_ags(self):
        while self._eager_ag_ring:
            old = self._eager_ag_ring.popleft()
            try:
                ttnn.deallocate(old)
            except Exception:
                pass

    def ar5_reduce(self, x, fold_buf, out_buf, ag_buf=None):
        """Fold [1,1,5,5120] (160 tiles) -> [1,1,32,864] (27 tiles), all_gather across 8 chips, fused fp32 sum + unfold."""
        self.fold5(x, fold_buf)
        if ag_buf is not None:
            ag = ttnn.all_gather(fold_buf, dim=1, output_tensor=ag_buf)
            self.unfold5(ag, out_buf)
            return out_buf
        ag = ttnn.all_gather(fold_buf, dim=1)
        self.unfold5(ag, out_buf)
        self.keep_or_free_ag(ag)
        return out_buf


def _zero_dev_tensor(dev, t):
    dt = torch.float32 if t.dtype == ttnn.float32 else torch.bfloat16
    z = to_dev(dev, torch.zeros(tuple(int(d) for d in t.shape), dtype=dt), dtype=t.dtype)
    ttnn.copy(z, t)
    ttnn.deallocate(z)


class DraftBlock:
    def __init__(self, dev, R, m, store, sink_op=None, max_pos=4096, slots=None, slot_cat=None, ops: _DSparkOps = None):
        self.dev, self.m, self.sink_op, self.slot_cat, self.ops = dev, m, sink_op, slot_cat, ops
        self.ar5_fold = None
        self.ar5_out_attn = None
        self.ar5_out_moe = None
        self.ag_ar5_attn = None
        self.ag_ar5_moe = None
        self.cat = slots.cat if slots is not None else None
        w = self.w = R.layer(m, prefix="mtp")
        p = f"mtp.{m}"
        self.attn = Attention(dev, w, max_pos=max_pos)
        self._win_persistent = self.attn.win
        qkv_w = int(self.attn.w["wq_a"].shape[3]) * TP if self.attn.qkv_fused else 0
        self.ag_kv_app = to_dev(dev, torch.zeros(1, 1, MAX_APP, qkv_w)) if self.attn.qkv_fused else None
        self.ag_qkv_dr = to_dev(dev, torch.zeros(1, 1, BLOCK, qkv_w)) if self.attn.qkv_fused else None
        self.hc_attn = MHC(dev, R.torch(f"{p}.hc_attn_fn"), w["hc_attn_base"], w["hc_attn_scale"], sink_op=sink_op)
        self.hc_ffn = MHC(dev, R.torch(f"{p}.hc_ffn_fn"), w["hc_ffn_base"], w["hc_ffn_scale"], sink_op=sink_op)
        self.gate_w32, self.bias = w["gate_w32"], w["gate_bias"].float()
        self.bias_dev = to_dev(dev, self.bias.view(1, 1, 1, NEXP_D), dtype=ttnn.float32)
        self.sh_w13 = ttnn.concat([w["sh_w1"], w["sh_w3"]], dim=3)
        self.experts = [{pj: ttnn.to_device(t, dev) for pj, t in store.get(f"Lm{m}", e).items()} for e in range(NEXP_D)]

        tbl_i32 = torch.zeros(1, 1, 1, 704, dtype=torch.int32)
        tbl_i32.view(torch.float32)[0, 0, 0, :NEXP_D].copy_(self.bias)
        adr_u16 = tbl_i32.view(torch.uint16)[0, 0, 0, 256 : 256 + NEXP_D * 9].view(NEXP_D, 9)
        for e, sl in enumerate(self.experts):
            a1, a3, a2 = int(sl["w1"].buffer_address()), int(sl["w3"].buffer_address()), int(sl["w2"].buffer_address())
            sl["addrs"] = (a1, a3, a2)
            adr_u16[e, 0] = 0x4000 | (a1 & 0x3FFF)
            adr_u16[e, 1] = 0x4000 | ((a1 >> 14) & 0x3FFF)
            adr_u16[e, 2] = 0x4000 | ((a1 >> 28) & 0xF)
            adr_u16[e, 3] = 0x4000 | (a3 & 0x3FFF)
            adr_u16[e, 4] = 0x4000 | ((a3 >> 14) & 0x3FFF)
            adr_u16[e, 5] = 0x4000 | ((a3 >> 28) & 0xF)
            adr_u16[e, 6] = 0x4000 | (a2 & 0x3FFF)
            adr_u16[e, 7] = 0x4000 | ((a2 >> 14) & 0x3FFF)
            adr_u16[e, 8] = 0x4000 | ((a2 >> 28) & 0xF)
        self.exp_table_dev = ttnn.from_torch(
            tbl_i32, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, mesh_mapper=rep(dev)
        )
        self.ctrl_groups = [
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 1, 128]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
            )
            for _ in range(3)
        ]

    def _kv_app_traced(self, mx_app):
        a = self.attn
        if a.qkv_fused:
            wq_loc = mm(mx_app, a.w["wq_a"])
            use_pre = self.ag_kv_app is not None and int(mx_app.shape[2]) == MAX_APP
            y = (
                ttnn.all_gather(wq_loc, dim=3, output_tensor=self.ag_kv_app)
                if use_pre
                else ttnn.all_gather(wq_loc, dim=3)
            )
            ttnn.deallocate(wq_loc)
            kv_raw = y[:, :, :, a.q_lora :]
            kv = rms_norm(kv_raw, a.w["kv_norm"])
            ttnn.deallocate(kv_raw)
            if not use_pre:
                if self.ops is not None:
                    self.ops.keep_or_free_ag(y)
                else:
                    ttnn.deallocate(y)
            return kv
        return a._kv(mx_app, None, None, apply_rope=False)

    def _q_kv_traced(self, h, cos_dr, sin_dr):
        a = self.attn
        s = int(h.shape[2])
        if a.qkv_fused and 1 <= s <= 8 and a.q_lora <= 2048:
            from mesh import mm1
            from rope_cache_op import qkv_norm_rope, rope_reshape_q1
            wq_loc = mm(h, a.w["wq_a"])
            use_pre = self.ag_qkv_dr is not None and s == BLOCK
            y = (
                ttnn.all_gather(wq_loc, dim=3, output_tensor=self.ag_qkv_dr)
                if use_pre
                else ttnn.all_gather(wq_loc, dim=3)
            )
            ttnn.deallocate(wq_loc)
            qr, kv = qkv_norm_rope(a.dev, y, a.w["q_norm"], a.w["kv_norm"], a.q_lora, cos=cos_dr, sin=sin_dr)
            if not use_pre:
                if self.ops is not None:
                    self.ops.keep_or_free_ag(y)
                else:
                    ttnn.deallocate(y)
            q_flat = mm1(qr, a.w["wq_b"], "wq_b")
            q = rope_reshape_q1(a.dev, q_flat, cos_dr, sin_dr)
            ttnn.deallocate(q_flat)
            return q, kv
        _, q = a._q(h, cos_dr, sin_dr)
        kv = a._kv(h, cos_dr, sin_dr)
        return q, kv

    def attend_traced(self, h, mx_app, cos_ap, sin_ap, in_rm, cos_dr, sin_dr, mask):
        """Trace-safe DSpark attention: optional in-place ring append + 5-row bidirectional window attention."""
        a = self.attn
        kv_app = self._kv_app_traced(mx_app)
        self.ops.ring_append(a.win, kv_app, cos_ap, sin_ap, in_rm)
        ttnn.deallocate(kv_app)
        q, kv = self._q_kv_traced(h, cos_dr, sin_dr)
        keys = ttnn.concat([a.win, kv], dim=2)
        if self.ar5_fold is not None and int(q.shape[2]) == BLOCK:
            from attn import PAD_SOFTMAX, H
            from rope_cache_op import rope_reshape_o1
            sc = ttnn.add(ttnn.mul(mm(q, keys, transpose_b=True), a.scale), mask)
            k = int(sc.shape[3])
            pad = (-(k + 1)) % 256
            if pad and PAD_SOFTMAX:
                key = (BLOCK, pad)
                if key not in a._pad1:
                    a._pad1[key] = ttnn.concat(
                        [a._sink_col(BLOCK), to_dev(a.dev, torch.full((1, H, BLOCK, pad), NEG), shard(a.dev, 1))], dim=3
                    )
                cols = [sc, a._pad1[key]]
            else:
                cols = [sc, a._sink_col(BLOCK)]
            p = ttnn.softmax(ttnn.concat(cols, dim=3), dim=-1)[:, :, :, :k]
            o = rope_reshape_o1(a.dev, mm(p, keys), cos_dr, sin_dr)
            out_loc = mm(mm(o, a.w["wo_a"]), a.w["wo_b"])
            res = self.ops.ar5_reduce(out_loc, self.ar5_fold, self.ar5_out_attn, ag_buf=self.ag_ar5_attn)
            ttnn.deallocate(out_loc)
            return res
        return a._attend(q, keys, mask, cos_dr, sin_dr)

    def attend(self, h, main_x, pos, ctx):
        """Eager fallback when called with an explicit DraftCtx."""
        a = self.attn
        if main_x is not None:
            from rope_cache_op import cache_write_multi
            main_kv = a._kv(main_x, None, None, apply_rope=False)
            cache_write_multi(a.win, main_kv, pos, 1, is_ring=True, cos=ctx.cs_main[0], sin=ctx.cs_main[1])
        _, q = a._q(h, *ctx.cs_draft)
        kv = a._kv(h, *ctx.cs_draft)
        return a._attend(q, ttnn.concat([a.win, kv], dim=2), ctx.mask, *ctx.cs_draft)

    def seed(self, main_x, start_pos):
        """Prefill seed: preserves self._win_persistent buffer_address() across multi-turn prefills."""
        s = main_x.shape[2]
        cos, sin = rope.tables(self.dev, self.attn.angles[start_pos : start_pos + s])
        win_keep = self._win_persistent
        self.attn.ring_from_prefill(self.attn._kv(main_x, cos, sin), s, start_pos)
        if self.attn.win is not win_keep:
            tmp = self.attn.win
            ttnn.copy(tmp, win_keep)
            ttnn.deallocate(tmp)
            self.attn.win = win_keep

    def moe(self, h, active_rows=BLOCK, sc_dev=None, gu_sh=None):
        """100% Pure-TT on-device routed MoE (top-3 of 128 resident experts across 3 fixed 6-expert SlotCat groups)."""
        if sc_dev is None:
            sc_dev = mm(ttnn.typecast(h, ttnn.float32), self.gate_w32)
        s = int(h.shape[2])
        if s <= 8 and self.slot_cat is not None and self.cat is not None and self.ops is not None:
            r_lim = s if active_rows is None else min(s, int(active_rows))
            self.ops.route(sc_dev, self.exp_table_dev, *self.ctrl_groups, active_rows=r_lim)
            if gu_sh is None:
                gu_sh = mm(h, self.sh_w13)
            orig_ctrl = self.slot_cat.ctrl_dev
            acc = None
            try:
                for gi, ctrl_g in enumerate(self.ctrl_groups):
                    self.slot_cat.ctrl_dev = ctrl_g
                    self.slot_cat.run_from_ctrl("bfp4", self.cat)
                    g = mm(h, self.cat["w1"])
                    u = mm(h, self.cat["w3"])
                    if gi == 0:
                        h_routed, h_sh = self.slot_cat.swiglu_from_ctrl(g, u, gu_sh, s_rows=s)
                        acc = ttnn.add(mm(h_sh, self.w["sh_w2"]), mm(h_routed, self.cat["w2"]))
                    else:
                        h_routed, _ = self.slot_cat.swiglu_from_ctrl(g, u, None, s_rows=s)
                        acc = ttnn.add(acc, mm(h_routed, self.cat["w2"]))
            finally:
                self.slot_cat.ctrl_dev = orig_ctrl
            if s == BLOCK and self.ar5_fold is not None:
                res = self.ops.ar5_reduce(acc, self.ar5_fold, self.ar5_out_moe, ag_buf=self.ag_ar5_moe)
                ttnn.deallocate(acc)
                return res
            return all_reduce_sum(acc)

        # Pure-TT fallback (0 host FLOPs): softplus + sqrt + bias + topk on device, gather indices only
        sc_pos = ttnn.sqrt(ttnn.softplus(sc_dev))
        sel = ttnn.add(sc_pos, self.bias_dev)
        _, idx_dev = ttnn.topk(sel, k=TOPK_D, dim=-1, largest=True, sorted=True)
        wt_top = ttnn.gather(sc_pos, dim=3, index=idx_dev)
        wt_norm = ttnn.mul(ttnn.div(wt_top, ttnn.add(ttnn.sum(wt_top, dim=-1, keepdim=True), 1e-20)), ROUTE_SCALE)
        idx_h = ttnn.to_torch(ttnn.get_device_tensors(ttnn.from_device(idx_dev))[0])[0, 0, :s].to(torch.long)
        wt_h = ttnn.to_torch(ttnn.get_device_tensors(ttnn.from_device(wt_norm))[0])[0, 0, :s].float()
        sh = {"w1": self.w["sh_w1"], "w3": self.w["sh_w3"], "w2": self.w["sh_w2"]}
        acc = self._ffn(h, sh)
        for e in idx_h.unique().tolist():
            rows, cols = torch.where(idx_h == e)
            n = len(rows)
            Dg = torch.zeros(32, s)
            Dg[torch.arange(n), rows] = 1.0
            Dw = torch.zeros(s, 32)
            Dw[rows, torch.arange(n)] = wt_h[rows, cols]
            ye = self._ffn(mm(to_dev(self.dev, Dg.view(1, 1, 32, s)), h), self.experts[e])
            acc = ttnn.add(acc, mm(to_dev(self.dev, Dw.view(1, 1, s, 32)), ye))
        return all_reduce_sum(acc)

    @staticmethod
    def _ffn(x, e):
        g = ttnn.clamp(mm(x, e["w1"]), max=LIMIT)
        u = ttnn.clamp(mm(x, e["w3"]), min=-LIMIT, max=LIMIT)
        return mm(ttnn.mul(ttnn.silu(g), u), e["w2"])

    def forward_traced(self, x, pre_mix, mx_app, cos_ap, sin_ap, in_rm, cos_dr, sin_dr, mask):
        """Single-trace block forward: zero host reads, zero allocations outside trace scratch."""
        h_pre, ms = self.sink_op.pre_ms(x, pre_mix)
        a_pre, a_post, a_comb = self.hc_attn.mixes(x, ms=ms)
        h = rms_norm(h_pre, self.w["attn_norm"])
        att = self.attend_traced(h, mx_app, cos_ap, sin_ap, in_rm, cos_dr, sin_dr, mask)
        x, h_pre, ms = self.sink_op.post_pre_ms(att, x, a_post, a_comb, a_pre)
        h = rms_norm(h_pre, self.w["ffn_norm"])
        sc_dev = mm(ttnn.typecast(h, ttnn.float32), self.gate_w32)
        f_pre, f_post, f_comb = self.hc_ffn.mixes(x, ms=ms)
        gu_sh = mm(h, self.sh_w13)
        y_moe = self.moe(h, active_rows=BLOCK, sc_dev=sc_dev, gu_sh=gu_sh)
        return self.sink_op.post_only(y_moe, x, f_post, f_comb), f_pre

    def forward(self, x, pre_mix, main_x, pos, ctx, active_rows=None):
        """Eager block forward compatible with legacy DraftCtx callers."""
        if self.sink_op is not None and x.shape[2] <= 8 and hasattr(self.sink_op, "pre_ms"):
            h_pre, ms = self.sink_op.pre_ms(x, pre_mix)
            a_pre, a_post, a_comb = self.hc_attn.mixes(x, ms=ms)
            h = rms_norm(h_pre, self.w["attn_norm"])
            x, h_pre, ms = self.sink_op.post_pre_ms(self.attend(h, main_x, pos, ctx), x, a_post, a_comb, a_pre)
            h = rms_norm(h_pre, self.w["ffn_norm"])
            sc_dev = mm(ttnn.typecast(h, ttnn.float32), self.gate_w32)
            f_pre, f_post, f_comb = self.hc_ffn.mixes(x, ms=ms)
            gu_sh = mm(h, self.sh_w13)
            return self.sink_op.post_only(self.moe(h, active_rows=active_rows, sc_dev=sc_dev, gu_sh=gu_sh), x, f_post, f_comb), f_pre
        a_pre, a_post, a_comb = self.hc_attn.mixes(x)
        h = rms_norm(MHC.pre(x, pre_mix), self.w["attn_norm"])
        x = MHC.post(self.attend(h, main_x, pos, ctx), x, a_post, a_comb)
        f_pre, f_post, f_comb = self.hc_ffn.mixes(x)
        h = rms_norm(MHC.pre(x, a_pre), self.w["ffn_norm"])
        return MHC.post(self.moe(h, active_rows=active_rows), x, f_post, f_comb), f_pre


class DraftCtx:
    """Legacy position helper retained for backwards compatibility."""

    def __init__(self, dev, angles, pos, R=1, need_main=True):
        if need_main:
            ang = angles[pos : pos + R]
            self.cs_main = rope.tables(dev, ang if ang.shape[0] == R else torch.cat([ang, torch.zeros(R - ang.shape[0], ang.shape[1])]))
        else:
            self.cs_main = None
        self.cs_draft = rope.tables(dev, angles[pos + 1 : pos + 1 + BLOCK])
        vis = torch.cat([torch.arange(WIN) < min(WIN, pos + 1), torch.ones(BLOCK, dtype=torch.bool)])
        self.mask = to_dev(dev, torch.where(vis, 0.0, NEG).view(1, 1, 1, WIN + BLOCK).expand(1, 1, BLOCK, WIN + BLOCK).contiguous())


class Drafter:
    def __init__(self, dev, R, store, embed, head, max_pos=4096, sink_op=None, slots=None, slot_cat=None):
        """embed: host bf16 [V,d] table (row byte lookup only); head: main model's Head."""
        self.dev, self.embed, self.head, self.sink_op, self.slot_cat = dev, embed, head, sink_op, slot_cat
        self.ops = _DSparkOps(dev)
        self.blocks = [
            DraftBlock(dev, R, m, store, sink_op=sink_op, max_pos=max_pos, slots=slots, slot_cat=slot_cat, ops=self.ops)
            for m in range(3)
        ]
        # Column-sharded main_proj saves 137.6 MB/chip DRAM and cuts main_x matmul latency ~5x
        self.main_proj = R.linear("mtp.0.main_proj.weight", "col")
        self.main_norm = R.vec("mtp.0.main_norm.weight")
        self.norm = R.vec("mtp.2.norm.weight")

        # On-device Markov head + embedding table (0 host matmuls)
        mk_emb_bf16 = R.torch("mtp.2.markov_head.embed.weight").to(torch.bfloat16).contiguous()
        self.vocab_size = int(mk_emb_bf16.shape[0])
        self.mk_embed_dev = ttnn.from_torch(
            mk_emb_bf16.view(1, 1, self.vocab_size, RANK),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            mesh_mapper=rep(dev),
        )
        self.mk_head_dev = R.linear("mtp.2.markov_head.head.weight", "col")

        # On-device fp32 confidence head weights (col 0 of 1-col-tile fp32 matrices)
        conf_w = R.torch("mtp.2.confidence_head.proj.weight").float().view(-1)
        ch = torch.zeros(1, 1, DIM, 32, dtype=torch.float32)
        ch[0, 0, :, 0] = conf_w[:DIM]
        cm = torch.zeros(1, 1, RANK, 32, dtype=torch.float32)
        cm[0, 0, :, 0] = conf_w[DIM:]
        self.conf_h_dev = to_dev(dev, ch, dtype=ttnn.float32)
        self.conf_m_dev = to_dev(dev, cm, dtype=ttnn.float32)

        # Per-shard vocab offset table (sharded identically to head.head and mk_head_dev along dim 3)
        shard_vocab = self.vocab_size // TP
        chip_tbl = torch.zeros(1, 1, 1, TP * 32, dtype=torch.bfloat16)
        chip_i32 = chip_tbl.view(torch.int32)[0, 0, 0]
        for c in range(TP):
            chip_i32[c * 16] = c * shard_vocab
            chip_i32[c * 16 + 1] = c
        self.chip_off_dev = ttnn.from_torch(
            chip_tbl, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, mesh_mapper=shard(dev, 3)
        )

        # Precomputed device RoPE cos/sin lookup table for all positions 0 .. max_pos + 15
        self.angles = self.blocks[0].attn.angles
        pad_ang = torch.cat([self.angles, torch.zeros(16, self.angles.shape[1], dtype=self.angles.dtype)], dim=0)
        self.max_pos_rows = int(pad_ang.shape[0])
        cos_all = pad_ang.cos().repeat_interleave(2, -1).to(torch.bfloat16).contiguous().view(1, 1, self.max_pos_rows, 64)
        sin_all = pad_ang.sin().repeat_interleave(2, -1).to(torch.bfloat16).contiguous().view(1, 1, self.max_pos_rows, 64)
        self.cos_all_dev = ttnn.from_torch(
            cos_all, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, mesh_mapper=rep(dev)
        )
        self.sin_all_dev = ttnn.from_torch(
            sin_all, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, mesh_mapper=rep(dev)
        )

        # Persistent device workspace buffers (allocated once before any DecodeTrace or DSpark trace capture)
        noise_row = self.embed[NOISE].to(torch.bfloat16).contiguous().view(1, 1, 1, DIM)
        self.noise_rm_dev = ttnn.from_torch(
            noise_row, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, mesh_mapper=rep(dev)
        )
        self.in_rm_dev = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, DIM + 32]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        self._rep = rep(dev)
        self._in_stage = torch.zeros(DIM + 32, dtype=torch.bfloat16)
        self._in_emb_view = self._in_stage[:DIM]
        self._in_hdr_i32 = self._in_stage[DIM:].view(torch.int32)
        self._in_ring_len = 64
        self._in_ring_idx = 0
        self._async_appends = 0
        self._in_hosts = []
        self._in_views_ring = []
        try:
            import ctypes
            _libc = ctypes.CDLL("libc.so.6", use_errno=True)
            _libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        except Exception:
            _libc = None
        for _ in range(self._in_ring_len):
            in_h = ttnn.from_torch(
                self._in_stage.view(1, 1, 1, DIM + 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep
            )
            hb = in_h.host_buffer()
            views = []
            for c in range(TP):
                v = torch.from_dlpack(hb.get_shard(ttnn.MeshCoordinate(0, c))).view(torch.bfloat16).view(DIM + 32)
                if not any(v.data_ptr() == u.data_ptr() for u in views):
                    if _libc is not None:
                        try:
                            p0 = int(v.data_ptr()) & ~4095
                            sp = ((int(v.data_ptr()) + v.numel() * v.element_size() + 4095) & ~4095) - p0
                            _libc.madvise(p0, sp, 14)
                        except Exception:
                            pass
                    views.append(v)
            self._in_hosts.append(in_h)
            self._in_views_ring.append(views)
        self._in_host = self._in_hosts[0]
        self._in_views = self._in_views_ring[0]
        ttnn.copy_host_to_device_tensor(self._in_host, self.in_rm_dev)

        self.ar5_fold = to_dev(dev, torch.zeros(1, 1, 32, 864))
        self.ar5_out_attn = to_dev(dev, torch.zeros(1, 1, BLOCK, DIM))
        self.ar5_out_moe = to_dev(dev, torch.zeros(1, 1, BLOCK, DIM))
        for b in self.blocks:
            b.ar5_fold = self.ar5_fold
            b.ar5_out_attn = self.ar5_out_attn
            b.ar5_out_moe = self.ar5_out_moe
            b.ag_ar5_attn = to_dev(dev, torch.zeros(1, TP, 32, 864))
            b.ag_ar5_moe = to_dev(dev, torch.zeros(1, TP, 32, 864))

        self.mh_in = to_dev(dev, torch.zeros(1, 1, MAX_APP, 3 * DIM))
        self.ag_main_x_app = to_dev(dev, torch.zeros(1, 1, MAX_APP, DIM))
        self.ag_steps = [to_dev(dev, torch.zeros(1, TP, 32, 32)) for _ in range(BLOCK)]
        self.x_in = to_dev(dev, torch.zeros(1, HC, BLOCK, DIM))
        pre0 = torch.zeros(1, HC, BLOCK, 1)
        pre0[:, 0] = 1.0
        self.pre0_const = to_dev(dev, pre0)
        self.cos_draft = to_dev(dev, torch.zeros(1, 1, BLOCK, 64))
        self.sin_draft = to_dev(dev, torch.zeros(1, 1, BLOCK, 64))
        self.cos_app = to_dev(dev, torch.zeros(1, 1, MAX_APP, 64))
        self.sin_app = to_dev(dev, torch.zeros(1, 1, MAX_APP, 64))
        self.mask_dev = to_dev(dev, torch.zeros(1, 1, BLOCK, WIN + BLOCK))
        self.tok_state_dev = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, 32]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        self.gathered_init = to_dev(dev, torch.zeros(1, TP, 32, 32))
        self.me_i_tile = to_dev(dev, torch.zeros(1, 1, 1, RANK))
        self.me_all_tile = to_dev(dev, torch.zeros(1, 1, BLOCK, RANK))
        self.local_best_tile = to_dev(dev, torch.zeros(1, 1, 32, 32))
        self.out_rm_dev = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, 32]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        self.base_lg_buf = None
        if os.environ.get("DSV41_DSPARK_LOGITS", "0") == "1":
            self.base_lg_buf = to_dev(dev, torch.zeros(1, 1, BLOCK, shard_vocab * TP), shard(dev, 3))

        self.traced = os.environ.get("DSV41_DSPARK_EAGER", "0") != "1"
        self._draft_tid = None
        self._append_tid = None
        self._trace_ag_keep = []
        self._can_fast = (
            self.sink_op is not None
            and hasattr(self.sink_op, "pre_ms")
            and self.slot_cat is not None
            and self.blocks[0].cat is not None
        )
        if self._can_fast:
            sbufs = self.sink_op._get_s_bufs(BLOCK)
            for pair in sbufs["mix"]:
                for t in pair:
                    _zero_dev_tensor(dev, t)
            for k_b in ("h_pre", "x_mid", "x_post"):
                _zero_dev_tensor(dev, sbufs[k_b])
            if hasattr(self.sink_op, "_out"):
                _zero_dev_tensor(dev, self.sink_op._out(BLOCK))
            if hasattr(self.slot_cat, "h_sh_bufs") and BLOCK in self.slot_cat.h_sh_bufs:
                _zero_dev_tensor(dev, self.slot_cat.h_sh_bufs[BLOCK])
            self._warm_init()

    def _warm_init(self):
        """Compile all DSpark kernels and populate all s=1..6 op caches before any trace capture."""
        self._write_in(0, 0, 0, 1)
        self.ops.pack_mh(self.mh_in, self.mh_in)
        z_mh1 = to_dev(self.dev, torch.zeros(1, 1, 1, DIM))
        self.ops.pack_mh(z_mh1, self.mh_in, z_mh1, z_mh1)
        ttnn.deallocate(z_mh1)
        for s_c in range(1, MAX_APP):
            z_mhs = to_dev(self.dev, torch.zeros(1, 1, s_c, 3 * DIM))
            self.ops.pack_mh(z_mhs, self.mh_in)
            ttnn.deallocate(z_mhs)
        _zero_dev_tensor(self.dev, self.mh_in)
        self._run_append_graph()
        self._write_in(0, 0, 0, 0)
        self._run_draft_graph(save_base_lg=self.base_lg_buf is not None)
        z_win = to_dev(self.dev, torch.zeros(1, 1, WIN, D))
        for b in self.blocks:
            ttnn.copy(z_win, b.attn.win)
        ttnn.deallocate(z_win)
        ttnn.synchronize_device(self.dev)
        self.ops.flush_eager_ags()
        self._warmed_init = True

    def release_traces(self):
        if self._draft_tid is not None:
            try:
                ttnn.release_trace(self.dev, self._draft_tid)
            except Exception:
                pass
            self._draft_tid = None
        if self._append_tid is not None:
            try:
                ttnn.release_trace(self.dev, self._append_tid)
            except Exception:
                pass
            self._append_tid = None
        for t_ag in self._trace_ag_keep:
            try:
                ttnn.deallocate(t_ag)
            except Exception:
                pass
        self._trace_ag_keep = []

    def capture_traces(self):
        """Explicitly capture (or ensure captured) both standalone append and full draft traces."""
        if not (self.traced and self._can_fast):
            return
        if self._append_tid is None:
            self._write_in(0, 0, 0, 0)
            if not getattr(self, "_warmed_init", False):
                self._run_append_graph()
            ttnn.synchronize_device(self.dev)
            self.ops.flush_eager_ags()
            self.ops._trace_ags = self._trace_ag_keep
            try:
                tid_a = ttnn.begin_trace_capture(self.dev, cq_id=0)
                self._run_append_graph()
                ttnn.end_trace_capture(self.dev, tid_a, cq_id=0)
            finally:
                self.ops._trace_ags = None
            self._append_tid = tid_a
        if self._draft_tid is None:
            self._write_in(0, 0, 0, 0)
            if not getattr(self, "_warmed_init", False):
                self._run_draft_graph(save_base_lg=False)
            ttnn.synchronize_device(self.dev)
            self.ops.flush_eager_ags()
            self.ops._trace_ags = self._trace_ag_keep
            try:
                tid_d = ttnn.begin_trace_capture(self.dev, cq_id=0)
                self._run_draft_graph(save_base_lg=False)
                ttnn.end_trace_capture(self.dev, tid_d, cq_id=0)
            finally:
                self.ops._trace_ags = None
            self._draft_tid = tid_d

    def _write_in(self, next_token: int, pos: int, app_pos: int, app_n: int):
        slot = self._in_ring_idx & (self._in_ring_len - 1)
        self._in_ring_idx = (self._in_ring_idx + 1) & 0x7FFFFFFF
        self._in_emb_view.copy_(self.embed[int(next_token)])
        self._in_hdr_i32[0] = int(next_token)
        self._in_hdr_i32[1] = max(int(pos), 0)
        self._in_hdr_i32[2] = max(int(app_pos), 0)
        self._in_hdr_i32[3] = int(app_n)
        st_u16 = self._in_stage.view(torch.uint16)
        for v in self._in_views_ring[slot]:
            v.view(torch.uint16).copy_(st_u16)
        ttnn.copy_host_to_device_tensor(self._in_hosts[slot], self.in_rm_dev)

    def _stage_mh(self, mh_src):
        """Zero-allocation copy of mh_src (either [mh37, mh38, mh39] tuple/list or [1,1,s,15360] tensor) into self.mh_in."""
        if isinstance(mh_src, (tuple, list)):
            assert len(mh_src) == 3, len(mh_src)
            self.ops.pack_mh(mh_src[0], self.mh_in, mh_src[1], mh_src[2])
        else:
            self.ops.pack_mh(mh_src, self.mh_in)

    def main_x(self, main_hidden):
        """main_hidden [1,1,s,3*d] on device -> main_x [1,1,s,d] (column-sharded main_proj + all_gather + main_norm)."""
        mp_loc = mm(main_hidden, self.main_proj)
        if main_hidden is self.mh_in:
            ag_mx = ttnn.all_gather(mp_loc, dim=3, output_tensor=self.ag_main_x_app)
            ttnn.deallocate(mp_loc)
            return rms_norm(ag_mx, self.main_norm)
        ag_mx = ttnn.all_gather(mp_loc, dim=3)
        ttnn.deallocate(mp_loc)
        out = rms_norm(ag_mx, self.main_norm)
        self.ops.keep_or_free_ag(ag_mx)
        return out

    def _run_append_graph(self):
        self.ops.prepare(
            self.in_rm_dev,
            self.noise_rm_dev,
            self.cos_all_dev,
            self.sin_all_dev,
            self.x_in,
            self.cos_draft,
            self.sin_draft,
            self.cos_app,
            self.sin_app,
            self.mask_dev,
            self.tok_state_dev,
            self.max_pos_rows,
        )
        mx_app = self.main_x(self.mh_in)
        for b in self.blocks:
            kv_app = b._kv_app_traced(mx_app)
            self.ops.ring_append(b.attn.win, kv_app, self.cos_app, self.sin_app, self.in_rm_dev)
            ttnn.deallocate(kv_app)
        ttnn.deallocate(mx_app)

    def _run_draft_graph(self, save_base_lg: bool = False):
        self.ops.prepare(
            self.in_rm_dev,
            self.noise_rm_dev,
            self.cos_all_dev,
            self.sin_all_dev,
            self.x_in,
            self.cos_draft,
            self.sin_draft,
            self.cos_app,
            self.sin_app,
            self.mask_dev,
            self.tok_state_dev,
            self.max_pos_rows,
        )
        mx_app = self.main_x(self.mh_in)
        x, pre = self.x_in, self.pre0_const
        for b in self.blocks:
            x, pre = b.forward_traced(
                x, pre, mx_app, self.cos_app, self.sin_app, self.in_rm_dev, self.cos_draft, self.sin_draft, self.mask_dev
            )
        ttnn.deallocate(mx_app)
        hcol = self.sink_op.pre_ms(x, pre)[0]
        base_lg = mm(rms_norm(hcol, self.norm), self.head.head)
        if save_base_lg and self.base_lg_buf is not None:
            ttnn.copy(base_lg, self.base_lg_buf)

        gathered = self.gathered_init
        for step_i in range(BLOCK):
            self.ops.mk_embed_step(self.tok_state_dev, gathered, self.mk_embed_dev, self.me_i_tile, self.me_all_tile, step_i)
            bias_i = mm(self.me_i_tile, self.mk_head_dev)
            self.ops.row_argmax(base_lg, bias_i, self.chip_off_dev, self.local_best_tile, step_i)
            ttnn.deallocate(bias_i)
            gathered = ttnn.all_gather(self.local_best_tile, dim=1, output_tensor=self.ag_steps[step_i])

        conf_tile = ttnn.add(
            mm(ttnn.typecast(hcol, ttnn.float32), self.conf_h_dev),
            mm(ttnn.typecast(self.me_all_tile, ttnn.float32), self.conf_m_dev),
        )
        self.ops.final_pack(self.tok_state_dev, gathered, conf_tile, self.out_rm_dev)
        ttnn.deallocate(base_lg)
        ttnn.deallocate(conf_tile)

    def seed(self, main_hidden, start_pos):
        self.release_traces()
        mx = self.main_x(main_hidden)
        for b in self.blocks:
            b.seed(mx, start_pos)

    def rows(self, t, lo, hi):
        """t[:, :, lo:hi, :] as a fresh tensor with ZERO tile padding."""
        n = hi - lo
        sel = torch.zeros(32, t.shape[2])
        sel[torch.arange(n), torch.arange(lo, hi)] = 1.0
        return mm(to_dev(self.dev, sel.view(1, 1, 32, t.shape[2])), t)

    def append_trace_mh(self, mh_list, pos: int):
        """Zero-concat, zero-allocation ring append directly from DecodeTrace's 3 layer mh buffers."""
        self.append(tuple(mh_list), pos, a=1)

    def append(self, main_hidden, start_pos, a=None):
        """Verified positions start_pos.. (first `a` rows of main_hidden) join every block's ring in place."""
        if isinstance(main_hidden, (tuple, list)):
            a = 1 if a is None else int(a)
            s = 1
        else:
            s = int(main_hidden.shape[2])
            a = s if a is None else int(a)
        if a <= 0:
            return
        if self._can_fast and a <= MAX_APP and s <= 32:
            if self._async_appends >= self._in_ring_len - 4:
                ttnn.synchronize_device(self.dev)
                self._async_appends = 0
            self._stage_mh(main_hidden)
            if self.traced:
                if self._append_tid is None:
                    self.capture_traces()
                self._write_in(0, 0, start_pos, a)
                ttnn.execute_trace(self.dev, self._append_tid, cq_id=0, blocking=False)
                self._async_appends += 1
                return
            self._write_in(0, 0, start_pos, a)
            self._run_append_graph()
            self._async_appends += 1
            return

        from rope_cache_op import cache_write_multi
        mx = self.main_x(main_hidden)
        ang = self.angles[start_pos : start_pos + s]
        cos, sin = rope.tables(self.dev, ang if ang.shape[0] == s else torch.cat([ang, torch.zeros(s - ang.shape[0], ang.shape[1])]))
        for b in self.blocks:
            kv = b.attn._kv(mx, None, None, apply_rope=False)
            cache_write_multi(b.attn.win, kv, start_pos, a, is_ring=True, cos=cos, sin=sin)

    def snapshot(self):
        self.release_traces()
        return [ttnn.clone(b.attn.win) for b in self.blocks]

    def restore(self, snap):
        self.release_traces()
        for b, w in zip(self.blocks, snap):
            ttnn.copy(w, b.attn.win)

    def _read_out(self, k: int, want_conf: bool):
        raw = ttnn.to_torch(ttnn.get_device_tensors(ttnn.from_device(self.out_rm_dev))[0]).reshape(-1)
        self._async_appends = 0
        drafts = raw.view(torch.int32)[:k].tolist()
        conf = raw.view(torch.float32)[8 : 8 + k].clone() if want_conf else None
        return drafts, conf

    def append_and_draft(self, mh_src, app_pos: int, app_n: int, next_token: int, pos: int, k: int = BLOCK, want_conf: bool = True):
        """Fused single-trace `append(mh_src, app_pos, app_n)` + `draft(next_token, None, pos, k, want_conf)`."""
        if not self._can_fast or app_n > MAX_APP:
            if app_n > 0 and mh_src is not None:
                self.append(mh_src, app_pos, app_n)
            return self.draft(next_token, None, pos, k=k, want_conf=want_conf)

        if app_n > 0 and mh_src is not None:
            self._stage_mh(mh_src)
        else:
            app_n = 0
        if self.traced:
            if self._draft_tid is None:
                self.capture_traces()
            self._write_in(next_token, pos, app_pos, app_n)
            ttnn.execute_trace(self.dev, self._draft_tid, cq_id=0, blocking=False)
        else:
            self._write_in(next_token, pos, app_pos, app_n)
            self._run_draft_graph(save_base_lg=False)
        drafts, conf = self._read_out(k, want_conf)
        return drafts, None, conf

    def draft(self, next_token, main_hidden, pos, k=BLOCK, want_conf=True, want_logits=None):
        """Pure-TT DSpark forward_spec: returns (drafts[:k], logits_or_none, conf_or_none) with 0 CPU FLOPs."""
        if want_logits is None:
            want_logits = os.environ.get("DSV41_DSPARK_LOGITS", "0") == "1"

        if self._can_fast and not want_logits:
            app_n = 1 if main_hidden is not None else 0
            return self.append_and_draft(main_hidden, pos, app_n, next_token, pos, k=k, want_conf=want_conf)

        if self._can_fast and want_logits:
            if self.base_lg_buf is None:
                self.release_traces()
                shard_vocab = self.vocab_size // TP
                self.base_lg_buf = to_dev(self.dev, torch.zeros(1, 1, BLOCK, shard_vocab * TP), shard(self.dev, 3))
            if main_hidden is not None:
                self._stage_mh(main_hidden)
                self._write_in(next_token, pos, pos, 1)
            else:
                self._write_in(next_token, pos, 0, 0)
            self._run_draft_graph(save_base_lg=True)
            drafts, conf = self._read_out(k, want_conf)
            mk_bias = mm(self.me_all_tile, self.mk_head_dev)
            lg_full = ttnn.add(self.base_lg_buf, mk_bias)
            ttnn.deallocate(mk_bias)
            from rope_cache_op import untilize_head_1
            lg_rm = untilize_head_1(self.dev, lg_full, s_rows=k)
            ttnn.deallocate(lg_full)
            logits = torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(ttnn.from_device(lg_rm))], dim=-1)[0, 0]
            self.ops.flush_eager_ags()
            import gc
            gc.collect()
            return drafts, logits[:k], conf

        # Legacy non-Sinkhorn/non-SlotCat fallback: still 100% Pure-TT on device (zero host matmuls)
        ids = [int(next_token)] + [NOISE] * (BLOCK - 1)
        rows = self.embed[torch.as_tensor(ids, dtype=torch.long)].float().view(1, 1, BLOCK, DIM)
        x = ttnn.concat([to_dev(self.dev, rows)] * HC, dim=1)
        pre = torch.zeros(1, HC, BLOCK, 1)
        pre[:, 0] = 1.0
        pre = to_dev(self.dev, pre)
        mx = self.main_x(main_hidden) if main_hidden is not None else None
        ctx = DraftCtx(self.dev, self.angles, pos, R=1 if main_hidden is None else main_hidden.shape[2], need_main=main_hidden is not None)
        for b in self.blocks:
            x, pre = b.forward(x, pre, mx, pos, ctx, active_rows=(k if b.m == 2 else None))
        hcol = MHC.pre(x, pre)
        base_lg = mm(rms_norm(hcol, self.norm), self.head.head)
        self._write_in(next_token, pos, 0, 0)
        self.ops.prepare(
            self.in_rm_dev, self.noise_rm_dev, self.cos_all_dev, self.sin_all_dev,
            self.x_in, self.cos_draft, self.sin_draft, self.cos_app, self.sin_app, self.mask_dev, self.tok_state_dev, self.max_pos_rows,
        )
        gathered = self.gathered_init
        for step_i in range(BLOCK):
            self.ops.mk_embed_step(self.tok_state_dev, gathered, self.mk_embed_dev, self.me_i_tile, self.me_all_tile, step_i)
            bias_i = mm(self.me_i_tile, self.mk_head_dev)
            self.ops.row_argmax(base_lg, bias_i, self.chip_off_dev, self.local_best_tile, step_i)
            gathered = ttnn.all_gather(self.local_best_tile, dim=1)
        conf_tile = ttnn.add(
            mm(ttnn.typecast(hcol, ttnn.float32), self.conf_h_dev),
            mm(ttnn.typecast(self.me_all_tile, ttnn.float32), self.conf_m_dev),
        )
        self.ops.final_pack(self.tok_state_dev, gathered, conf_tile, self.out_rm_dev)
        drafts, conf = self._read_out(k, want_conf)
        logits = None
        if want_logits:
            lg_full = ttnn.add(base_lg, mm(self.me_all_tile, self.mk_head_dev))
            from rope_cache_op import untilize_head_1
            lg_rm = untilize_head_1(self.dev, lg_full, s_rows=k)
            logits = torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(ttnn.from_device(lg_rm))], dim=-1)[0, 0][:k]
        return drafts, logits, conf
