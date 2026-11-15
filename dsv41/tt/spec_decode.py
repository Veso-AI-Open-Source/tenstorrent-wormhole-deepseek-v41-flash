"""Pure-TT DSpark speculative decoding, adaptive-k confidence pruning, and zero-allocation multi-token rollback.

Owned by `tracka-dspark`. Every FLOP of drafting and multi-token verification runs on the 8-chip Wormhole mesh
(zero host CPU/GPU matmuls). Host work is strictly token ID / scalar confidence control flow, ring/pair state
bookkeeping, and expert slot paging.

Key invariants:
1. Exact greedy equivalence: accepted prefix + free bonus token produces the exact token distribution of `s=1`
   greedy target decoding (up to standard bf16 tile path noise, KL < 0.01).
2. Multi-turn & caller state invariant: `generate_spec` ALWAYS exits with `model.pos == base_pos + len(out) - 1`
   (i.e. `out[:-1]` fed into `model` and `drafter`'s KV ring, `out[-1]` emitted-but-unfed) for every `n >= 1`
   and every `eos_ids` stop — matching plain `s=1` decode (`mk/engine/live_model.py` and `physical_gate_20tps.py`).
3. Trace-allocation safety (`DecodeTrace` hazard): all persistent `verify` buffers (`s = 1..8`, short CSA slabs
   `ckv_w = 64..512`, MX verify output buffers, ring-row snapshot buffer) are pre-allocated BEFORE `DecodeTrace`
   captures its traces; ring save/restore, CSA short-slab sync, and ratio-2 pair restore execute in-place via
   compact C++ RISC kernels with zero device memory allocations.
"""
import contextlib
import os
import time
import numpy as np
import torch
import ttnn
from mesh import to_dev, rep
from attn import MultiCtx
from dspark import BLOCK, DIM


DEFAULT_CONF_TAU = -0.5


_SPEC_KERNEL_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE uint32_t decode_u32_3x11(volatile tt_l1_ptr uint16_t* p) {
    return ((uint32_t)(p[0] & 0x7FFFu) & 0x7FFu)
         | (((uint32_t)(p[1] & 0x7FFu)) << 11)
         | (((uint32_t)(p[2] & 0x3FFu)) << 22);
}

#if defined(MODE_ROPE_PACK_Q64) || defined(MODE_ROPE_UNPACK_O64)
static FORCE_INLINE float spec_bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v = { ((uint32_t)b) << 16 };
    return v.f;
}

static FORCE_INLINE uint16_t spec_f32_bits_to_bf16(uint32_t u) {
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static FORCE_INLINE uint16_t spec_f32_to_bf16(float f) {
    union { float f; uint32_t u; } v = { f };
    return spec_f32_bits_to_bf16(v.u);
}

static FORCE_INLINE void spec_rotate_tile_rows(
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
                const float x0 = spec_bf16_to_f32(xp[idx]);
                const float x1 = spec_bf16_to_f32(xp[idx + 1u]);
                const float c0 = spec_bf16_to_f32(cp[idx]);
                const float c1 = spec_bf16_to_f32(cp[idx + 1u]);
                const float s0 = spec_bf16_to_f32(sp[idx]) * sign;
                const float s1 = spec_bf16_to_f32(sp[idx + 1u]) * sign;
                xp[idx]      = spec_f32_to_bf16(x0 * c0 - x1 * s0);
                xp[idx + 1u] = spec_f32_to_bf16(x1 * c1 + x0 * s1);
            }
        }
    }
}
#endif

#if defined(MODE_ATTN_SOFTMAX_ROWS64)
static FORCE_INLINE uint32_t spec_clz32(uint32_t x) {
    uint32_t n = 0;
    if (!(x & 0xFFFF0000u)) { n += 16u; x <<= 16; }
    if (!(x & 0xFF000000u)) { n += 8u;  x <<= 8; }
    if (!(x & 0xF0000000u)) { n += 4u;  x <<= 4; }
    if (!(x & 0xC0000000u)) { n += 2u;  x <<= 2; }
    if (!(x & 0x80000000u)) { n += 1u; }
    return n;
}

static FORCE_INLINE uint64_t spec_recip40(uint32_t d) {
    if (__builtin_expect(d > (1u << 24), 0)) {
        return (1ULL << 40) / d;
    }
    const uint32_t q1 = (1u << 16) / d;
    const uint32_t r1 = (1u << 16) - q1 * d;
    const uint32_t n2 = r1 << 8;
    const uint32_t q2 = n2 / d;
    const uint32_t r2 = n2 - q2 * d;
    const uint32_t n3 = r2 << 8;
    const uint32_t q3 = n3 / d;
    const uint32_t r3 = n3 - q3 * d;
    const uint32_t q4 = (r3 << 8) / d;
    return ((uint64_t)q1 << 24) | ((uint64_t)q2 << 16) | ((uint64_t)q3 << 8) | (uint64_t)q4;
}

static FORCE_INLINE int32_t spec_bf16_to_q20(uint16_t b) {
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

static FORCE_INLINE uint16_t spec_uq20_to_bf16(uint32_t q) {
    if (q == 0) return 0;
    uint32_t p = 31u - spec_clz32(q);
    uint32_t man = p >= 23 ? (q >> (p - 23)) : (q << (23 - p));
    uint32_t u = ((p + 107) << 23) | (man & 0x7FFFFFu);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static FORCE_INLINE uint32_t spec_exp_neg_q20(int32_t x_q20) {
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

static FORCE_INLINE int32_t spec_scale_q20(uint16_t b) {
    const uint32_t eb = (b >> 7) & 0xFFu;
    if (eb <= 110u) return 0;
    int32_t q;
    if (eb >= 141u) {
        q = 0x3FFFFFFF;
    } else {
        const uint32_t m = ((uint32_t)(b & 0x7Fu)) | 0x80u;
        const uint32_t p = m * 11863283u;
        const uint32_t sh = 142u - eb;
        q = (int32_t)((p + (1u << (sh - 1u))) >> sh);
    }
    return (b & 0x8000u) ? -q : q;
}
#endif

void kernel_main() {
    constexpr uint32_t PAGE = 2048;

#if defined(MODE_RING_SAVE_ALL)
    const uint32_t addrs_addr = get_arg_val<uint32_t>(0);
    const uint32_t snap_addr  = get_arg_val<uint32_t>(1);
    const uint32_t pos        = get_arg_val<uint32_t>(2);
    const uint32_t s_rows     = get_arg_val<uint32_t>(3);
    const uint32_t L          = get_arg_val<uint32_t>(4);

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();

    const auto addrs_ac = TensorAccessor(a0, addrs_addr, 256u);
    const auto snap_ac  = TensorAccessor(a2, snap_addr, PAGE);

    cb_reserve_back(0, 4);
    const uint32_t buf_ad   = get_write_ptr(0);
    const uint32_t win_tile = buf_ad + PAGE;
    const uint32_t snp_tile = buf_ad + 2u * PAGE;

    noc_async_read(addrs_ac.get_noc_addr(0), buf_ad, 256u);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* ad16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_ad);
    const uint32_t win_addr = decode_u32_3x11(ad16 + L * 3u);
    const auto win_ac = TensorAccessor(a1, win_addr, PAGE);

    const uint32_t nr = (s_rows <= 8u) ? s_rows : 8u;
    volatile tt_l1_ptr uint32_t* w32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(win_tile);
    volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(snp_tile);

    for (uint32_t kt = 0; kt < 16u; ++kt) {
        for (uint32_t z = 0; z < 512u; ++z) s32[z] = 0;
        uint32_t cached_tr = 0xFFFFFFFFu;
        for (uint32_t i = 0; i < nr; ++i) {
            const uint32_t r_ring = (pos + i) & 127u;
            const uint32_t tr = r_ring >> 5;
            const uint32_t ir = r_ring & 31u;
            if (tr != cached_tr) {
                noc_async_read_page(tr * 16u + kt, win_ac, win_tile);
                noc_async_read_barrier();
                cached_tr = tr;
            }
            const uint32_t sf0 = (ir < 16u) ? (ir * 8u) : (256u + (ir - 16u) * 8u);
            const uint32_t sf1 = sf0 + 128u;
            const uint32_t df0 = i * 8u;
            const uint32_t df1 = 128u + i * 8u;
            for (uint32_t c = 0; c < 8u; ++c) {
                s32[df0 + c] = w32[sf0 + c];
                s32[df1 + c] = w32[sf1 + c];
            }
        }
        noc_async_write_page(L * 16u + kt, snap_ac, snp_tile);
        noc_async_write_barrier();
    }

#elif defined(MODE_RING_RESTORE_ALL)
    const uint32_t addrs_addr = get_arg_val<uint32_t>(0);
    const uint32_t snap_addr  = get_arg_val<uint32_t>(1);
    const uint32_t pos        = get_arg_val<uint32_t>(2);
    const uint32_t accepted   = get_arg_val<uint32_t>(3);
    const uint32_t s_rows     = get_arg_val<uint32_t>(4);
    const uint32_t L          = get_arg_val<uint32_t>(5);

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();

    const auto addrs_ac = TensorAccessor(a0, addrs_addr, 256u);
    const auto snap_ac  = TensorAccessor(a2, snap_addr, PAGE);

    cb_reserve_back(0, 4);
    const uint32_t buf_ad   = get_write_ptr(0);
    const uint32_t win_tile = buf_ad + PAGE;
    const uint32_t snp_tile = buf_ad + 2u * PAGE;

    noc_async_read(addrs_ac.get_noc_addr(0), buf_ad, 256u);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* ad16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_ad);
    const uint32_t win_addr = decode_u32_3x11(ad16 + L * 3u);
    const auto win_ac = TensorAccessor(a1, win_addr, PAGE);

    const uint32_t nr = (s_rows <= 8u) ? s_rows : 8u;
    volatile tt_l1_ptr uint32_t* w32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(win_tile);
    volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(snp_tile);

    if (accepted < nr) {
        for (uint32_t kt = 0; kt < 16u; ++kt) {
            noc_async_read_page(L * 16u + kt, snap_ac, snp_tile);
            noc_async_read_barrier();
            uint32_t cached_tr = 0xFFFFFFFFu;
            bool dirty = false;
            for (uint32_t i = accepted; i < nr; ++i) {
                const uint32_t r_ring = (pos + i) & 127u;
                const uint32_t tr = r_ring >> 5;
                const uint32_t ir = r_ring & 31u;
                if (tr != cached_tr) {
                    if (dirty) {
                        noc_async_write_page(cached_tr * 16u + kt, win_ac, win_tile);
                        noc_async_write_barrier();
                        dirty = false;
                    }
                    noc_async_read_page(tr * 16u + kt, win_ac, win_tile);
                    noc_async_read_barrier();
                    cached_tr = tr;
                }
                const uint32_t df0 = (ir < 16u) ? (ir * 8u) : (256u + (ir - 16u) * 8u);
                const uint32_t df1 = df0 + 128u;
                const uint32_t sf0 = i * 8u;
                const uint32_t sf1 = 128u + i * 8u;
                for (uint32_t c = 0; c < 8u; ++c) {
                    w32[df0 + c] = s32[sf0 + c];
                    w32[df1 + c] = s32[sf1 + c];
                }
                dirty = true;
            }
            if (dirty) {
                noc_async_write_page(cached_tr * 16u + kt, win_ac, win_tile);
                noc_async_write_barrier();
            }
        }
    }

#elif defined(MODE_COPY_ROW_TO_ROW0)
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t row_j    = get_arg_val<uint32_t>(2);
    const uint32_t kt       = get_arg_val<uint32_t>(3);

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();

    const auto src_ac = TensorAccessor(a0, src_addr, PAGE);
    const auto dst_ac = TensorAccessor(a1, dst_addr, PAGE);

    cb_reserve_back(0, 2);
    const uint32_t src_tile = get_write_ptr(0);
    const uint32_t dst_tile = src_tile + PAGE;

    const uint32_t tr = row_j >> 5;
    const uint32_t jr = row_j & 31u;
    noc_async_read_page(tr * 16u + kt, src_ac, src_tile);
    volatile tt_l1_ptr uint32_t* d32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile);
    for (uint32_t z = 0; z < 512u; ++z) d32[z] = 0;
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_tile);
    const uint32_t sf0 = (jr < 16u) ? (jr * 8u) : (256u + (jr - 16u) * 8u);
    const uint32_t sf1 = sf0 + 128u;
    for (uint32_t c = 0; c < 8u; ++c) {
        d32[c]        = s32[sf0 + c];
        d32[128u + c] = s32[sf1 + c];
    }
    noc_async_write_page(kt, dst_ac, dst_tile);
    noc_async_write_barrier();

#elif defined(MODE_COPY_PAGES)
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t n_pages  = get_arg_val<uint32_t>(2);
    const uint32_t cid      = get_arg_val<uint32_t>(3);

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();

    const auto src_ac = TensorAccessor(a0, src_addr, PAGE);
    const auto dst_ac = TensorAccessor(a1, dst_addr, PAGE);

    cb_reserve_back(0, 2);
    const uint32_t buf = get_write_ptr(0);

    for (uint32_t p = cid; p < n_pages; p += 32u) {
        noc_async_read_page(p, src_ac, buf);
        noc_async_read_barrier();
        noc_async_write_page(p, dst_ac, buf);
        noc_async_write_barrier();
    }

#elif defined(MODE_EXTRACT_ROW_160)
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t row_r    = get_arg_val<uint32_t>(2);
    const uint32_t cid      = get_arg_val<uint32_t>(3);   // 0..31 -> 5 tiles each = 160 tiles (5120 cols)

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();

    const auto src_ac = TensorAccessor(a0, src_addr, PAGE);
    const auto dst_ac = TensorAccessor(a1, dst_addr, PAGE);

    cb_reserve_back(0, 2);
    const uint32_t src_tile = get_write_ptr(0);
    const uint32_t dst_tile = src_tile + PAGE;

    const uint32_t tr = row_r >> 5;
    const uint32_t jr = row_r & 31u;
    const uint32_t sf0 = (jr < 16u) ? (jr * 8u) : (256u + (jr - 16u) * 8u);
    const uint32_t sf1 = sf0 + 128u;
    volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_tile);
    volatile tt_l1_ptr uint32_t* d32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile);

    const uint32_t kt0 = cid * 5u;
    for (uint32_t k = 0; k < 5u; ++k) {
        const uint32_t kt = kt0 + k;
        noc_async_read_page(tr * 160u + kt, src_ac, src_tile);
        for (uint32_t z = 0; z < 512u; ++z) d32[z] = 0;
        noc_async_read_barrier();
        for (uint32_t c = 0; c < 8u; ++c) {
            d32[c]        = s32[sf0 + c];
            d32[128u + c] = s32[sf1 + c];
        }
        noc_async_write_page(kt, dst_ac, dst_tile);
        noc_async_write_barrier();
    }

#elif defined(MODE_INSERT_ROW_160)
    const uint32_t src_addr   = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr   = get_arg_val<uint32_t>(1);
    const uint32_t row_r      = get_arg_val<uint32_t>(2);
    const uint32_t zero_first = get_arg_val<uint32_t>(3);
    const uint32_t cid        = get_arg_val<uint32_t>(4);   // 0..31 -> 5 tiles each = 160 tiles (5120 cols)

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();

    const auto src_ac = TensorAccessor(a0, src_addr, PAGE);
    const auto dst_ac = TensorAccessor(a1, dst_addr, PAGE);

    cb_reserve_back(0, 2);
    const uint32_t src_tile = get_write_ptr(0);
    const uint32_t dst_tile = src_tile + PAGE;

    const uint32_t tr = row_r >> 5;
    const uint32_t jr = row_r & 31u;
    const uint32_t df0 = (jr < 16u) ? (jr * 8u) : (256u + (jr - 16u) * 8u);
    const uint32_t df1 = df0 + 128u;
    volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_tile);
    volatile tt_l1_ptr uint32_t* d32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile);

    const uint32_t kt0 = cid * 5u;
    for (uint32_t k = 0; k < 5u; ++k) {
        const uint32_t kt = kt0 + k;
        noc_async_read_page(kt, src_ac, src_tile);
        if (zero_first != 0u) {
            for (uint32_t z = 0; z < 512u; ++z) d32[z] = 0;
        } else {
            noc_async_read_page(tr * 160u + kt, dst_ac, dst_tile);
        }
        noc_async_read_barrier();
        for (uint32_t c = 0; c < 8u; ++c) {
            d32[df0 + c] = s32[c];
            d32[df1 + c] = s32[128u + c];
        }
        noc_async_write_page(tr * 160u + kt, dst_ac, dst_tile);
        noc_async_write_barrier();
    }

#elif defined(MODE_TILIZE_ROWS)
    const uint32_t rm_addr   = get_arg_val<uint32_t>(0);
    const uint32_t tile_addr = get_arg_val<uint32_t>(1);
    const uint32_t n_tiles   = get_arg_val<uint32_t>(2);
    const uint32_t hc        = get_arg_val<uint32_t>(3);
    const uint32_t s_rows    = get_arg_val<uint32_t>(4);
    const uint32_t cid       = get_arg_val<uint32_t>(5);

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();

    const auto rm_ac   = TensorAccessor(a0, rm_addr, n_tiles * 64u);
    const auto tile_ac = TensorAccessor(a1, tile_addr, PAGE);

    cb_reserve_back(0, 4);
    const uint32_t row_buf  = get_write_ptr(0);
    const uint32_t dst_tile = row_buf + PAGE;

    const uint32_t nr = (s_rows <= 8u) ? s_rows : 8u;
    volatile tt_l1_ptr uint32_t* r32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_buf);
    volatile tt_l1_ptr uint32_t* d32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile);

    for (uint32_t kt = cid; kt < n_tiles; kt += 32u) {
        for (uint32_t z = 0; z < 512u; ++z) d32[z] = 0;
        for (uint32_t r = 0; r < nr; ++r) {
            noc_async_read(rm_ac.get_noc_addr(r) + kt * 64u, row_buf + r * 64u, 64u);
        }
        noc_async_read_barrier();
        for (uint32_t r = 0; r < nr; ++r) {
            volatile tt_l1_ptr uint32_t* rs = r32 + r * 16u;
            const uint32_t df0 = r * 8u;
            const uint32_t df1 = 128u + r * 8u;
            for (uint32_t c = 0; c < 8u; ++c) {
                d32[df0 + c] = rs[c];
                d32[df1 + c] = rs[8u + c];
            }
        }
        for (uint32_t h = 0; h < hc; ++h) {
            noc_async_write_page(h * n_tiles + kt, tile_ac, dst_tile);
        }
        noc_async_write_barrier();
    }

#elif defined(MODE_VERIFY_CACHE_WRITE)
    const uint32_t cache_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_addr   = get_arg_val<uint32_t>(1);
    const uint32_t pos_addr   = get_arg_val<uint32_t>(2);
    const uint32_t slot_idx   = get_arg_val<uint32_t>(3);
    const uint32_t max_rows   = get_arg_val<uint32_t>(4);
    const uint32_t wt         = get_arg_val<uint32_t>(5);
    const uint32_t n_cores    = get_arg_val<uint32_t>(6);
    const uint32_t cid        = get_arg_val<uint32_t>(7);

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();

    const auto cache_ac = TensorAccessor(a0, cache_addr, PAGE);
    const auto row_ac   = TensorAccessor(a1, row_addr, PAGE);
    const auto pos_ac   = TensorAccessor(a2, pos_addr, 64u);

    cb_reserve_back(0, 4);
    const uint32_t buf_pos   = get_write_ptr(0);
    const uint32_t buf_row   = buf_pos + PAGE;
    const uint32_t buf_cache = buf_pos + 2u * PAGE;

    noc_async_read(pos_ac.get_noc_addr(0), buf_pos, 64u);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* pos32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_pos);
    const uint32_t packed  = pos32[slot_idx];
    const uint32_t j0      = packed & 0xFFFFFFu;
    const uint32_t s_rows  = (packed >> 24) & 0xFu;
    const uint32_t is_ring = (packed >> 28) & 1u;

    volatile tt_l1_ptr uint32_t* row32   = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_row);
    volatile tt_l1_ptr uint32_t* cache32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_cache);

    for (uint32_t c_tile = cid; c_tile < wt; c_tile += n_cores) {
        noc_async_read_page(c_tile, row_ac, buf_row);
        noc_async_read_barrier();
        uint32_t cached_tr = 0xFFFFFFFFu;
        bool dirty = false;
        for (uint32_t r = 0; r < s_rows; ++r) {
            const uint32_t j = is_ring ? ((j0 + r) % max_rows) : (j0 + r);
            if (j < max_rows) {
                const uint32_t tr = j >> 5;
                const uint32_t jr = j & 31u;
                if (tr != cached_tr) {
                    if (dirty) {
                        noc_async_write_page(cached_tr * wt + c_tile, cache_ac, buf_cache);
                        noc_async_write_barrier();
                        dirty = false;
                    }
                    noc_async_read_page(tr * wt + c_tile, cache_ac, buf_cache);
                    noc_async_read_barrier();
                    cached_tr = tr;
                }
                const uint32_t sf0 = r * 8u;
                const uint32_t sf1 = 128u + r * 8u;
                const uint32_t df0 = (jr < 16u) ? (jr * 8u) : (256u + (jr - 16u) * 8u);
                const uint32_t df1 = df0 + 128u;
                for (uint32_t c = 0; c < 8u; ++c) {
                    cache32[df0 + c] = row32[sf0 + c];
                    cache32[df1 + c] = row32[sf1 + c];
                }
                dirty = true;
            }
        }
        if (dirty) {
            noc_async_write_page(cached_tr * wt + c_tile, cache_ac, buf_cache);
            noc_async_write_barrier();
        }
    }

#elif defined(MODE_ROW_RANGE_SAVE)
    const uint32_t cache_addr = get_arg_val<uint32_t>(0);
    const uint32_t snap_addr  = get_arg_val<uint32_t>(1);
    const uint32_t j0         = get_arg_val<uint32_t>(2);
    const uint32_t n_rows     = get_arg_val<uint32_t>(3);
    const uint32_t max_rows   = get_arg_val<uint32_t>(4);
    const uint32_t wt         = get_arg_val<uint32_t>(5);
    const uint32_t cid        = get_arg_val<uint32_t>(6);

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();

    const auto cache_ac = TensorAccessor(a0, cache_addr, PAGE);
    const auto snap_ac  = TensorAccessor(a1, snap_addr, PAGE);

    cb_reserve_back(0, 2);
    const uint32_t c_tile_buf = get_write_ptr(0);
    const uint32_t s_tile_buf = c_tile_buf + PAGE;
    volatile tt_l1_ptr uint32_t* c32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_tile_buf);
    volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_tile_buf);
    for (uint32_t z = 0; z < 512u; ++z) s32[z] = 0;

    const uint32_t nr = (n_rows <= 8u) ? n_rows : 8u;
    uint32_t cached_tr = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < nr; ++i) {
        const uint32_t j = j0 + i;
        if (j < max_rows) {
            const uint32_t tr = j >> 5;
            const uint32_t jr = j & 31u;
            if (tr != cached_tr) {
                noc_async_read_page(tr * wt + cid, cache_ac, c_tile_buf);
                noc_async_read_barrier();
                cached_tr = tr;
            }
            const uint32_t sf0 = (jr < 16u) ? (jr * 8u) : (256u + (jr - 16u) * 8u);
            const uint32_t sf1 = sf0 + 128u;
            const uint32_t df0 = i * 8u;
            const uint32_t df1 = 128u + i * 8u;
            for (uint32_t c = 0; c < 8u; ++c) {
                s32[df0 + c] = c32[sf0 + c];
                s32[df1 + c] = c32[sf1 + c];
            }
        }
    }
    noc_async_write_page(cid, snap_ac, s_tile_buf);
    noc_async_write_barrier();

#elif defined(MODE_ROW_RANGE_RESTORE)
    const uint32_t cache_addr = get_arg_val<uint32_t>(0);
    const uint32_t snap_addr  = get_arg_val<uint32_t>(1);
    const uint32_t j0         = get_arg_val<uint32_t>(2);
    const uint32_t keep_rows  = get_arg_val<uint32_t>(3);
    const uint32_t n_rows     = get_arg_val<uint32_t>(4);
    const uint32_t max_rows   = get_arg_val<uint32_t>(5);
    const uint32_t wt         = get_arg_val<uint32_t>(6);
    const uint32_t cid        = get_arg_val<uint32_t>(7);

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();

    const auto cache_ac = TensorAccessor(a0, cache_addr, PAGE);
    const auto snap_ac  = TensorAccessor(a1, snap_addr, PAGE);

    cb_reserve_back(0, 2);
    const uint32_t c_tile_buf = get_write_ptr(0);
    const uint32_t s_tile_buf = c_tile_buf + PAGE;
    volatile tt_l1_ptr uint32_t* c32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_tile_buf);
    volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_tile_buf);

    const uint32_t nr = (n_rows <= 8u) ? n_rows : 8u;
    if (keep_rows < nr) {
        noc_async_read_page(cid, snap_ac, s_tile_buf);
        noc_async_read_barrier();
        uint32_t cached_tr = 0xFFFFFFFFu;
        bool dirty = false;
        for (uint32_t i = keep_rows; i < nr; ++i) {
            const uint32_t j = j0 + i;
            if (j < max_rows) {
                const uint32_t tr = j >> 5;
                const uint32_t jr = j & 31u;
                if (tr != cached_tr) {
                    if (dirty) {
                        noc_async_write_page(cached_tr * wt + cid, cache_ac, c_tile_buf);
                        noc_async_write_barrier();
                        dirty = false;
                    }
                    noc_async_read_page(tr * wt + cid, cache_ac, c_tile_buf);
                    noc_async_read_barrier();
                    cached_tr = tr;
                }
                const uint32_t df0 = (jr < 16u) ? (jr * 8u) : (256u + (jr - 16u) * 8u);
                const uint32_t df1 = df0 + 128u;
                const uint32_t sf0 = i * 8u;
                const uint32_t sf1 = 128u + i * 8u;
                for (uint32_t c = 0; c < 8u; ++c) {
                    c32[df0 + c] = s32[sf0 + c];
                    c32[df1 + c] = s32[sf1 + c];
                }
                dirty = true;
            }
        }
        if (dirty) {
            noc_async_write_page(cached_tr * wt + cid, cache_ac, c_tile_buf);
            noc_async_write_barrier();
        }
    }

#elif defined(MODE_PACK_MOE_F32_ROW)
    constexpr uint32_t PAGE32 = 4096;
    const uint32_t y_addr     = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr   = get_arg_val<uint32_t>(1);
    const uint32_t row_r      = get_arg_val<uint32_t>(2);
    const uint32_t zero_first = get_arg_val<uint32_t>(3);
    const uint32_t cid        = get_arg_val<uint32_t>(4);   // 0..31 -> 5 flat tiles each -> 1 packed tile [32,32] fp32

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();

    const auto y_ac   = TensorAccessor(a0, y_addr, PAGE32);
    const auto dst_ac = TensorAccessor(a1, dst_addr, PAGE32);

    cb_reserve_back(0, 4);
    const uint32_t buf_tile = get_write_ptr(0);             // 4096 B (2 * PAGE)
    const uint32_t buf_in   = buf_tile + PAGE32;            // 5 * 128 B = 640 B

    for (uint32_t g = 0; g < 5u; ++g) {
        const uint64_t yn = y_ac.get_noc_addr(cid * 5u + g);
        noc_async_read(yn,          buf_in + g * 128u,       64u);
        noc_async_read(yn + 1024u,  buf_in + g * 128u + 64u, 64u);
    }
    volatile tt_l1_ptr uint32_t* t32  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_tile);
    volatile tt_l1_ptr uint32_t* in32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_in);
    if (zero_first != 0u) {
        for (uint32_t z = 0; z < 1024u; ++z) t32[z] = 0;
    } else {
        noc_async_read_page(cid, dst_ac, buf_tile);
    }
    noc_async_read_barrier();

    for (uint32_t g = 0; g < 5u; ++g) {
        const uint32_t rd  = g * 6u + row_r;
        const uint32_t df0 = (rd < 16u) ? (rd * 16u) : (512u + (rd - 16u) * 16u);
        const uint32_t df1 = df0 + 256u;
        const uint32_t sb  = g * 32u;
        for (uint32_t c = 0; c < 16u; ++c) {
            t32[df0 + c] = in32[sb + c];
            t32[df1 + c] = in32[sb + 16u + c];
        }
    }
    noc_async_write_page(cid, dst_ac, buf_tile);
    noc_async_write_barrier();

#elif defined(MODE_FOLD6_BF16)
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t cid      = get_arg_val<uint32_t>(2);     // 0..31 -> packs 5x6 rows into 1 bf16 tile (rows 0..29)

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();

    const auto src_ac = TensorAccessor(a0, src_addr, PAGE);
    const auto dst_ac = TensorAccessor(a1, dst_addr, PAGE);

    cb_reserve_back(0, 8);
    const uint32_t buf_dst = get_write_ptr(0);
    const uint32_t buf_src = buf_dst + PAGE;

    volatile tt_l1_ptr uint32_t* d32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_dst);
    for (uint32_t z = 0; z < 512u; ++z) d32[z] = 0;
    for (uint32_t g = 0; g < 5u; ++g) {
        noc_async_read_page(cid * 5u + g, src_ac, buf_src + g * PAGE);
    }
    noc_async_read_barrier();

    for (uint32_t g = 0; g < 5u; ++g) {
        volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_src + g * PAGE);
        for (uint32_t r = 0; r < 6u; ++r) {
            const uint32_t rd  = g * 6u + r;
            const uint32_t sf0 = r * 8u;
            const uint32_t sf1 = 128u + sf0;
            const uint32_t df0 = (rd < 16u) ? (rd * 8u) : (256u + (rd - 16u) * 8u);
            const uint32_t df1 = df0 + 128u;
            for (uint32_t c = 0; c < 8u; ++c) {
                d32[df0 + c] = s32[sf0 + c];
                d32[df1 + c] = s32[sf1 + c];
            }
        }
    }
    noc_async_write_page(cid, dst_ac, buf_dst);
    noc_async_write_barrier();

#elif defined(MODE_UNFOLD6_BF16)
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t cid      = get_arg_val<uint32_t>(2);     // 0..31 -> unpacks 1 bf16 tile (rows 0..29) into 5x6 rows

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();

    const auto src_ac = TensorAccessor(a0, src_addr, PAGE);
    const auto dst_ac = TensorAccessor(a1, dst_addr, PAGE);

    cb_reserve_back(0, 2);
    const uint32_t buf_src = get_write_ptr(0);
    const uint32_t buf_dst = buf_src + PAGE;

    noc_async_read_page(cid, src_ac, buf_src);
    volatile tt_l1_ptr uint32_t* d32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_dst);
    for (uint32_t z = 0; z < 512u; ++z) d32[z] = 0;
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_src);
    for (uint32_t g = 0; g < 5u; ++g) {
        for (uint32_t r = 0; r < 6u; ++r) {
            const uint32_t rd  = g * 6u + r;
            const uint32_t sf0 = (rd < 16u) ? (rd * 8u) : (256u + (rd - 16u) * 8u);
            const uint32_t sf1 = sf0 + 128u;
            const uint32_t df0 = r * 8u;
            const uint32_t df1 = 128u + df0;
            for (uint32_t c = 0; c < 8u; ++c) {
                d32[df0 + c] = s32[sf0 + c];
                d32[df1 + c] = s32[sf1 + c];
            }
        }
        noc_async_write_page(cid * 5u + g, dst_ac, buf_dst);
        noc_async_write_barrier();
    }

#elif defined(MODE_ROPE_PACK_Q64)
    // 128-worker (64 cores x 2 RISCs, 1 page/worker) fused reshape + RoPE into 2-tile-row MQA [1,1,64,512] bf16:
    // q_flat [1,1,6,4096] bf16 + cos [1,1,6,64] bf16 + sin [1,1,6,64] bf16 -> dst_q64 [1,1,64,512] bf16 (pre-zeroed).
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t cos_addr = get_arg_val<uint32_t>(1);
    const uint32_t sin_addr = get_arg_val<uint32_t>(2);
    const uint32_t dst_addr = get_arg_val<uint32_t>(3);
    const uint32_t cid      = get_arg_val<uint32_t>(4);   // 0..63

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto cos_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto dst_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();

    const auto src_ac = TensorAccessor(src_args, src_addr, PAGE);
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE);

#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0u;
    const uint32_t wid = cid;           // 0..63
#else
    constexpr uint32_t cb_id = 1u;
    const uint32_t wid = 64u + cid;     // 64..127
#endif
    cb_reserve_back(cb_id, 4);
    const uint32_t buf_0 = get_write_ptr(cb_id);

    const uint32_t h   = wid >> 4;
    const uint32_t ct  = wid & 15u;
    const uint32_t tr  = h >> 2;
    const uint32_t ir0 = (h & 3u) * 8u;
    const uint32_t dp  = tr * 16u + ct;

    const uint64_t sn = src_ac.get_noc_addr(wid);
    volatile tt_l1_ptr uint32_t* z0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_0 + 192u);
    volatile tt_l1_ptr uint32_t* z1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_0 + 704u);
    for (uint32_t z = 0; z < 16u; ++z) {
        z0[z] = 0u;
        z1[z] = 0u;
    }
    noc_async_read(sn,        buf_0,        192u);
    noc_async_read(sn + 512u, buf_0 + 512u, 192u);

    if (ct >= 14u) {
        const uint32_t rt    = ct - 14u;
        const auto cos_ac    = TensorAccessor(cos_args, cos_addr, PAGE);
        const auto sin_ac    = TensorAccessor(sin_args, sin_addr, PAGE);
        const uint32_t buf_c = buf_0 + PAGE;
        const uint32_t buf_s = buf_0 + 2u * PAGE;
        const uint64_t cn    = cos_ac.get_noc_addr(rt);
        const uint64_t s_n   = sin_ac.get_noc_addr(rt);
        noc_async_read(cn,         buf_c,        192u);
        noc_async_read(cn + 512u,  buf_c + 512u, 192u);
        noc_async_read(s_n,        buf_s,        192u);
        noc_async_read(s_n + 512u, buf_s + 512u, 192u);
        noc_async_read_barrier();
        spec_rotate_tile_rows(
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_0),
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_c),
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_s),
            1.0f,
            6u
        );
    } else {
        (void)cos_addr;
        (void)sin_addr;
        noc_async_read_barrier();
    }

    const uint32_t df0 = (ir0 < 16u) ? (ir0 * 32u) : (1024u + (ir0 - 16u) * 32u);
    const uint32_t df1 = df0 + 512u;
    const uint64_t dn  = dst_ac.get_noc_addr(dp);
    noc_async_write(buf_0,        dn + df0, 256u);
    noc_async_write(buf_0 + 512u, dn + df1, 256u);
    noc_async_write_barrier();

#elif defined(MODE_ATTN_SOFTMAX_ROWS64)
    // Fused 48-core (8 heads x 6 rows) x 2 RISCs scale + causal/selection mask + sink + Q20 softmax on 2-tile-row MQA sc [1,1,64,k].
    const uint32_t sc_addr   = get_arg_val<uint32_t>(0);
    const uint32_t sink_addr = get_arg_val<uint32_t>(1);
    const uint32_t wm_addr   = get_arg_val<uint32_t>(2);
    const uint32_t cm_addr   = get_arg_val<uint32_t>(3);
    const uint32_t kt        = get_arg_val<uint32_t>(4);   // 5 + wt_ckv (<= 1248)
    const uint32_t wt_ckv    = get_arg_val<uint32_t>(5);
    const uint32_t cm_off    = get_arg_val<uint32_t>(6);
    const uint32_t h         = get_arg_val<uint32_t>(7);   // 0..7
    const uint32_t row_r     = get_arg_val<uint32_t>(8);   // 0..5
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
    const uint32_t base0     = get_write_ptr(0);
    const uint32_t buf_sink  = base0;
    const uint32_t buf_meta  = base0 + PAGE;
    const uint32_t slot_sc   = base0 + (2u + t_start * 4u) * PAGE;
    const uint32_t slot_msk  = base0 + (10u + t_start * 4u) * PAGE;
    const uint32_t buf_qv    = base0 + 18u * PAGE;
    const uint32_t sx        = self_xy & 0xFFFFu, sy = self_xy >> 16;
    const uint32_t base_page = (h >> 2) * kt;
    const uint32_t ir        = (h & 3u) * 8u + row_r;
    const uint32_t sc_f0     = (ir < 16u) ? (ir * 32u) : (1024u + (ir - 16u) * 32u);
    const uint32_t sc_f1     = sc_f0 + 512u;
    const uint32_t msk_f0    = row_r * 32u;
    const uint32_t msk_f1    = 512u + msk_f0;
    constexpr int32_t OFFQ   = static_cast<int32_t>(0x80000000u);

    volatile tt_l1_ptr int32_t* qv        = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buf_qv);
    volatile tt_l1_ptr int32_t* meta_i32  = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buf_meta);
    volatile tt_l1_ptr uint64_t* meta_u64 = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(buf_meta + 64u);
    volatile tt_l1_ptr uint32_t* sem0     = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem1     = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));

#if !defined(IS_WRITER)
    noc_async_read_page(h, sink_ac, buf_sink);
    noc_async_read_barrier();
    const int32_t sink_q = spec_bf16_to_q20(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_sink)[0]);
    int32_t local_max = sink_q;
#else
    int32_t local_max = static_cast<int32_t>(0x80000001u);
#endif

    for (uint32_t b0 = 0; b0 < kt; b0 += 256u) {
        const uint32_t b1 = (b0 + 256u < kt) ? (b0 + 256u) : kt;
        for (uint32_t t = b0 + t_start; t < b1; t += 2u) {
            const uint32_t si = (t - b0) >> 1;
            const uint64_t sn = sc_ac.get_noc_addr(base_page + t);
            noc_async_read(sn + sc_f0, slot_sc + si * 64u,       32u);
            noc_async_read(sn + sc_f1, slot_sc + si * 64u + 32u, 32u);
            if (t < 4u) {
                const uint64_t mn = wm_ac.get_noc_addr(t);
                noc_async_read(mn + msk_f0, slot_msk + si * 64u,       32u);
                noc_async_read(mn + msk_f1, slot_msk + si * 64u + 32u, 32u);
            } else if (t < 4u + wt_ckv) {
                const uint64_t mn = cm_ac.get_noc_addr(cm_off + (t - 4u));
                noc_async_read(mn + msk_f0, slot_msk + si * 64u,       32u);
                noc_async_read(mn + msk_f1, slot_msk + si * 64u + 32u, 32u);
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
                        const int32_t vq = spec_scale_q20(sp[c]);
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
                        const int32_t vq = spec_scale_q20(sp[c]);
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
            const uint32_t e = (vq == OFFQ) ? 0u : spec_exp_neg_q20(vq - max_q);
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
    const uint64_t sum_all = static_cast<uint64_t>(spec_exp_neg_q20(sink_q - max_q)) + local_sum + meta_u64[0];
    const uint64_t recip = (sum_all && sum_all <= 0xFFFFFFFFULL) ? spec_recip40(static_cast<uint32_t>(sum_all)) : ((1ULL << 40) / (sum_all ? sum_all : 1ULL));
    meta_u64[1] = recip;
    noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(1)), 1);
    noc_async_atomic_barrier();
#endif

#if defined(P_F32)
    constexpr uint32_t PAGE32 = 4096u;
    constexpr auto out_args = TensorAccessorArgs<cm_args.next_compile_time_args_offset()>();
    const uint32_t out_addr = get_arg_val<uint32_t>(10);
    const auto out_ac = TensorAccessor(out_args, out_addr, PAGE32);
    const uint32_t out_stage = base0 + (2u + t_start * 8u) * PAGE;
    const uint32_t out_f0    = (ir < 16u) ? (ir * 64u) : (2048u + (ir - 16u) * 64u);
    const uint32_t out_f1    = out_f0 + 1024u;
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
                    const uint32_t pb = 31u - spec_clz32(pq);
                    const uint32_t man = pb >= 23u ? (pq >> (pb - 23u)) : (pq << (23u - pb));
                    bits = ((pb + 107u) << 23) | (man & 0x7FFFFFu);
                }
                op[c] = bits;
            }
            const uint64_t dn = out_ac.get_noc_addr(base_page + t);
            noc_async_write(out_stage + si * 128u,       dn + out_f0, 64u);
            noc_async_write(out_stage + si * 128u + 64u, dn + out_f1, 64u);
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
                op[c] = spec_uq20_to_bf16(static_cast<uint32_t>((static_cast<uint64_t>(static_cast<uint32_t>(qv[qbase + c])) * recip + 524288ULL) >> 20));
            }
            const uint64_t sn = sc_ac.get_noc_addr(base_page + t);
            noc_async_write(slot_sc + si * 64u,       sn + sc_f0, 32u);
            noc_async_write(slot_sc + si * 64u + 32u, sn + sc_f1, 32u);
        }
        noc_async_write_barrier();
    }
#endif

#elif defined(MODE_ROPE_UNPACK_O64)
    // 128-worker (64 cores x 2 RISCs, 1 page/worker) fused unpack + inverse-RoPE from [1,1,64,512] -> dst_o [1,1,6,4096] bf16.
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t cos_addr = get_arg_val<uint32_t>(1);
    const uint32_t sin_addr = get_arg_val<uint32_t>(2);
    const uint32_t dst_addr = get_arg_val<uint32_t>(3);
    const uint32_t cid      = get_arg_val<uint32_t>(4);   // 0..63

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
    constexpr uint32_t cb_id = 0u;
    const uint32_t wid = cid;           // 0..63
#else
    constexpr uint32_t cb_id = 1u;
    const uint32_t wid = 64u + cid;     // 64..127
#endif
    cb_reserve_back(cb_id, 4);
    const uint32_t buf_0 = get_write_ptr(cb_id);
    volatile tt_l1_ptr uint32_t* z_o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_0);
    for (uint32_t z = 0; z < 512u; ++z) z_o[z] = 0u;

    const uint32_t h   = wid >> 4;
    const uint32_t ct  = wid & 15u;
    const uint32_t tr  = h >> 2;
    const uint32_t ir0 = (h & 3u) * 8u;
    const uint32_t sp  = tr * 16u + ct;

    const uint64_t sn = src_ac.get_noc_addr(sp);
#if defined(SRC_F32)
    const uint32_t buf_f0 = buf_0 + 3u * PAGE;
    const uint32_t sf0    = (ir0 < 16u) ? (ir0 * 64u) : (2048u + (ir0 - 16u) * 64u);
    const uint32_t sf1    = sf0 + 1024u;
    noc_async_read(sn + sf0, buf_f0,        384u);
    noc_async_read(sn + sf1, buf_f0 + 512u, 384u);
#else
    const uint32_t sf0 = (ir0 < 16u) ? (ir0 * 32u) : (1024u + (ir0 - 16u) * 32u);
    const uint32_t sf1 = sf0 + 512u;
    noc_async_read(sn + sf0, buf_0,        192u);
    noc_async_read(sn + sf1, buf_0 + 512u, 192u);
#endif

    if (ct >= 14u) {
        const uint32_t rt    = ct - 14u;
        const auto cos_ac    = TensorAccessor(cos_args, cos_addr, PAGE);
        const auto sin_ac    = TensorAccessor(sin_args, sin_addr, PAGE);
        const uint32_t buf_c = buf_0 + PAGE;
        const uint32_t buf_s = buf_0 + 2u * PAGE;
        const uint64_t cn    = cos_ac.get_noc_addr(rt);
        const uint64_t s_n   = sin_ac.get_noc_addr(rt);
        noc_async_read(cn,         buf_c,        192u);
        noc_async_read(cn + 512u,  buf_c + 512u, 192u);
        noc_async_read(s_n,        buf_s,        192u);
        noc_async_read(s_n + 512u, buf_s + 512u, 192u);
        noc_async_read_barrier();
#if defined(SRC_F32)
        const volatile tt_l1_ptr uint32_t* sf = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(buf_f0);
        volatile tt_l1_ptr uint16_t* db       = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_0);
        for (uint32_t r = 0; r < 6u; ++r) {
            const volatile tt_l1_ptr uint32_t* sf_a = sf + r * 16u;
            const volatile tt_l1_ptr uint32_t* sf_b = sf + 128u + r * 16u;
            volatile tt_l1_ptr uint16_t* db_a       = db + r * 16u;
            volatile tt_l1_ptr uint16_t* db_b       = db + 256u + r * 16u;
            for (uint32_t c = 0; c < 16u; ++c) {
                db_a[c] = spec_f32_bits_to_bf16(sf_a[c]);
                db_b[c] = spec_f32_bits_to_bf16(sf_b[c]);
            }
        }
#endif
        spec_rotate_tile_rows(
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_0),
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_c),
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_s),
            -1.0f,
            6u
        );
    } else {
        (void)cos_addr;
        (void)sin_addr;
        noc_async_read_barrier();
#if defined(SRC_F32)
        const volatile tt_l1_ptr uint32_t* sf = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(buf_f0);
        volatile tt_l1_ptr uint16_t* db       = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf_0);
        for (uint32_t r = 0; r < 6u; ++r) {
            const volatile tt_l1_ptr uint32_t* sf_a = sf + r * 16u;
            const volatile tt_l1_ptr uint32_t* sf_b = sf + 128u + r * 16u;
            volatile tt_l1_ptr uint16_t* db_a       = db + r * 16u;
            volatile tt_l1_ptr uint16_t* db_b       = db + 256u + r * 16u;
            for (uint32_t c = 0; c < 16u; ++c) {
                db_a[c] = spec_f32_bits_to_bf16(sf_a[c]);
                db_b[c] = spec_f32_bits_to_bf16(sf_b[c]);
            }
        }
#endif
    }

    noc_async_write_page(wid, dst_ac, buf_0);
    noc_async_write_barrier();

#elif defined(MODE_CONCAT_KEYS)
    // 128-worker (64 cores x 2 RISCs, 4 pages/worker) zero-retilize page/row copy for keys = [win (128), ckv (ckv_w), kv_w (6)].
    const uint32_t win_addr = get_arg_val<uint32_t>(0);
    const uint32_t ckv_addr = get_arg_val<uint32_t>(1);
    const uint32_t kv_addr  = get_arg_val<uint32_t>(2);
    const uint32_t dst_addr = get_arg_val<uint32_t>(3);
    const uint32_t kv_start = get_arg_val<uint32_t>(4);
    const uint32_t cid      = get_arg_val<uint32_t>(5);   // 0..63

    constexpr auto win_args = TensorAccessorArgs<0>();
    constexpr auto ckv_args = TensorAccessorArgs<win_args.next_compile_time_args_offset()>();
    constexpr auto kv_args  = TensorAccessorArgs<ckv_args.next_compile_time_args_offset()>();
    constexpr auto dst_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();

    const auto win_ac = TensorAccessor(win_args, win_addr, PAGE);
    const auto ckv_ac = TensorAccessor(ckv_args, ckv_addr, PAGE);
    const auto kv_ac  = TensorAccessor(kv_args, kv_addr, PAGE);
    const auto dst_ac = TensorAccessor(dst_args, dst_addr, PAGE);

#if !defined(IS_WRITER)
    constexpr uint32_t cb_id = 0u;
    const uint32_t wid = cid;           // 0..63
#else
    constexpr uint32_t cb_id = 1u;
    const uint32_t wid = 64u + cid;     // 64..127
#endif
    cb_reserve_back(cb_id, 4);
    const uint32_t buf = get_write_ptr(cb_id);

    for (uint32_t base = wid * 4u; base < kv_start; base += 128u * 4u) {
        const uint32_t cnt = (base + 4u <= kv_start) ? 4u : (kv_start - base);
        for (uint32_t k = 0; k < cnt; ++k) {
            const uint32_t p = base + k;
            if (p < 64u) {
                noc_async_read_page(p, win_ac, buf + k * PAGE);
            } else {
                noc_async_read_page(p - 64u, ckv_ac, buf + k * PAGE);
            }
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < cnt; ++k) {
            noc_async_write_page(base + k, dst_ac, buf + k * PAGE);
        }
        noc_async_write_barrier();
    }
    if (wid >= 112u) {
        const uint32_t q = wid - 112u;
        const uint64_t sn = kv_ac.get_noc_addr(q);
        volatile tt_l1_ptr uint32_t* z_k = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
        for (uint32_t z = 0; z < 512u; ++z) z_k[z] = 0u;
        noc_async_read(sn,        buf,        192u);
        noc_async_read(sn + 512u, buf + 512u, 192u);
        noc_async_read_barrier();
        noc_async_write_page(kv_start + q, dst_ac, buf);
        noc_async_write_barrier();
    }
#endif
}
"""


class _SpecOps:
    """Compiled C++ RISC kernels for zero-allocation ring save/restore, CSA short-slab sync, and pair restore."""

    PAGE = 2048

    def __init__(self, dev, n_layers: int):
        self.dev = dev
        self.n_layers = n_layers
        self._ct_cache = {}
        self.coords_l = [(i % 8, i // 8) for i in range(n_layers)]
        self.crs_l = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in self.coords_l])
        self.coords4 = [(i, 0) for i in range(4)]
        self.crs4 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))])
        self.coords16 = [(i % 8, i // 8) for i in range(16)]
        self.crs16 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 1))])
        self.coords32 = [(i % 8, i // 8) for i in range(32)]
        self.crs32 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))])
        self.coords64 = [(i % 8, i // 8) for i in range(64)]
        self.crs64 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        self.coords48 = [(h, r) for r in range(6) for h in range(8)]
        self.crs48 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 5))])
        self.xy48 = {}
        for h, r in self.coords48:
            v = dev.worker_core_from_logical_core(ttnn.CoreCoord(h, r))
            self.xy48[(h, r)] = int(v.x) | (int(v.y) << 16)

        def _cb(crs, n_pages):
            return [
                ttnn.CBDescriptor(
                    total_size=n_pages * self.PAGE,
                    core_ranges=crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=self.PAGE)],
                )
            ]

        self.cb_ring = _cb(self.crs_l, 4)
        self.cb_row0 = _cb(self.crs16, 2)
        self.cb_vcw16 = _cb(self.crs16, 4)
        self.cb_vcw4 = _cb(self.crs4, 4)
        self.cb_snap4 = _cb(self.crs4, 2)
        self.cb_pages = _cb(self.crs32, 2)
        self.cb_tilize = _cb(self.crs32, 4)
        self.cb_fold6 = _cb(self.crs32, 8)
        self.cb32_both8 = [
            ttnn.CBDescriptor(
                total_size=8 * self.PAGE,
                core_ranges=self.crs32,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=self.PAGE)],
            )
            for i in (0, 1)
        ]
        self.cb64_both4 = [
            ttnn.CBDescriptor(
                total_size=4 * self.PAGE,
                core_ranges=self.crs64,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=self.PAGE)],
            )
            for i in (0, 1)
        ]
        self.cb_sm48 = _cb(self.crs48, 96)
        self.sems48 = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=self.crs48, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=self.crs48, initial_value=0),
        ]

    def _ct_for(self, key, tensors):
        ct = self._ct_cache.get(key)
        if ct is None:
            ct = []
            for t in tensors:
                ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            self._ct_cache[key] = ct
        return ct

    def save_rings(self, win_addrs_dev, win_sample, ring_snap_buf, pos: int, s_rows: int):
        tensors = [win_addrs_dev, win_sample, ring_snap_buf]
        ct = self._ct_for("ring_save", tensors)
        base = [int(win_addrs_dev.buffer_address()), int(ring_snap_buf.buffer_address()), int(pos), int(s_rows)]
        rt = ttnn.RuntimeArgs()
        for L, (cx, cy) in enumerate(self.coords_l):
            rt[cx][cy] = base + [L]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs_l,
                    compile_time_args=ct,
                    defines=[("MODE_RING_SAVE_ALL", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=self.cb_ring,
        )
        ttnn.generic_op(tensors, prog)

    def restore_rings(self, win_addrs_dev, win_sample, ring_snap_buf, pos: int, accepted: int, s_rows: int):
        tensors = [win_addrs_dev, win_sample, ring_snap_buf]
        ct = self._ct_for("ring_restore", tensors)
        base = [int(win_addrs_dev.buffer_address()), int(ring_snap_buf.buffer_address()), int(pos), int(accepted), int(s_rows)]
        rt = ttnn.RuntimeArgs()
        for L, (cx, cy) in enumerate(self.coords_l):
            rt[cx][cy] = base + [L]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs_l,
                    compile_time_args=ct,
                    defines=[("MODE_RING_RESTORE_ALL", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=self.cb_ring,
        )
        ttnn.generic_op(tensors, prog)

    def copy_row_to_row0(self, src, dst, row_j: int):
        tensors = [src, dst]
        ct = self._ct_for(("row0", int(src.shape[2]), int(src.shape[3]), int(dst.shape[3])), tensors)
        base = [int(src.buffer_address()), int(dst.buffer_address()), int(row_j)]
        rt = ttnn.RuntimeArgs()
        for kt, (cx, cy) in enumerate(self.coords16):
            rt[cx][cy] = base + [kt]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs16,
                    compile_time_args=ct,
                    defines=[("MODE_COPY_ROW_TO_ROW0", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=self.cb_row0,
        )
        ttnn.generic_op(tensors, prog)

    def copy_pages(self, src, dst, n_pages: int):
        tensors = [src, dst]
        ct = self._ct_for(("pages", int(src.shape[2]), int(dst.shape[2]), int(src.shape[3]), int(dst.shape[3])), tensors)
        base = [int(src.buffer_address()), int(dst.buffer_address()), int(n_pages)]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(self.coords32):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_COPY_PAGES", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=self.cb_pages,
        )
        ttnn.generic_op(tensors, prog)

    def extract_row_160(self, src, dst, row_r: int):
        tensors = [src, dst]
        ct = self._ct_for(("ex160", int(src.shape[2])), tensors)
        base = [int(src.buffer_address()), int(dst.buffer_address()), int(row_r)]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(self.coords32):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_EXTRACT_ROW_160", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=self.cb_pages,
        )
        ttnn.generic_op(tensors, prog)

    def insert_row_160(self, src, dst, row_r: int, zero_first: bool = False):
        tensors = [src, dst]
        ct = self._ct_for(("in160", int(dst.shape[2])), tensors)
        base = [int(src.buffer_address()), int(dst.buffer_address()), int(row_r), 1 if zero_first else 0]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(self.coords32):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_INSERT_ROW_160", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=self.cb_pages,
        )
        ttnn.generic_op(tensors, prog)

    def tilize_rows(self, rm_src, tile_dst, s_rows: int):
        tensors = [rm_src, tile_dst]
        n_tiles = int(tile_dst.shape[3]) // 32
        hc = int(tile_dst.shape[1])
        ct = self._ct_for(("tilize_rows", n_tiles, hc, int(rm_src.shape[2])), tensors)
        base = [int(rm_src.buffer_address()), int(tile_dst.buffer_address()), n_tiles, hc, int(s_rows)]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(self.coords32):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_TILIZE_ROWS", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=self.cb_tilize,
        )
        ttnn.generic_op(tensors, prog)

    def verify_cache_write(self, cache, row, pos_dev, slot_idx: int):
        tensors = [cache, row, pos_dev]
        max_rows = int(cache.shape[2])
        wt = int(cache.shape[3]) // 32
        coords, crs, cb = (self.coords4, self.crs4, self.cb_vcw4) if wt == 4 else (self.coords16, self.crs16, self.cb_vcw16)
        n_cores = len(coords)
        ct = self._ct_for(("vcw", max_rows, wt, int(row.shape[2])), tensors)
        base = [int(cache.buffer_address()), int(row.buffer_address()), int(pos_dev.buffer_address()), int(slot_idx), max_rows, wt, n_cores]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(coords):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct,
                    defines=[("MODE_VERIFY_CACHE_WRITE", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=cb,
        )
        ttnn.generic_op(tensors, prog)

    def save_row_range(self, cache, snap, j0: int, n_rows: int):
        if n_rows <= 0:
            return
        tensors = [cache, snap]
        max_rows = int(cache.shape[2])
        wt = int(cache.shape[3]) // 32
        coords, crs, cb = (self.coords4, self.crs4, self.cb_snap4) if wt == 4 else (self.coords16, self.crs16, self.cb_row0)
        ct = self._ct_for(("rr_save", max_rows, wt), tensors)
        base = [int(cache.buffer_address()), int(snap.buffer_address()), int(j0), int(n_rows), max_rows, wt]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(coords):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct,
                    defines=[("MODE_ROW_RANGE_SAVE", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=cb,
        )
        ttnn.generic_op(tensors, prog)

    def restore_row_range(self, cache, snap, j0: int, keep_rows: int, n_rows: int):
        if keep_rows >= n_rows:
            return
        tensors = [cache, snap]
        max_rows = int(cache.shape[2])
        wt = int(cache.shape[3]) // 32
        coords, crs, cb = (self.coords4, self.crs4, self.cb_snap4) if wt == 4 else (self.coords16, self.crs16, self.cb_row0)
        ct = self._ct_for(("rr_rest", max_rows, wt), tensors)
        base = [int(cache.buffer_address()), int(snap.buffer_address()), int(j0), int(keep_rows), int(n_rows), max_rows, wt]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(coords):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct,
                    defines=[("MODE_ROW_RANGE_RESTORE", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=cb,
        )
        ttnn.generic_op(tensors, prog)

    def pack_moe_f32_row(self, y_f32, fold_dst, row_r: int, zero_first: bool = False):
        tensors = [y_f32, fold_dst]
        ct = self._ct_for("pack_moe_f32", tensors)
        base = [int(y_f32.buffer_address()), int(fold_dst.buffer_address()), int(row_r), 1 if zero_first else 0]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(self.coords32):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_PACK_MOE_F32_ROW", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=self.cb_tilize,
        )
        ttnn.generic_op(tensors, prog)

    def fold6_bf16(self, src_bf16, fold_dst):
        tensors = [src_bf16, fold_dst]
        ct = self._ct_for(("fold6_bf16", int(src_bf16.shape[2])), tensors)
        base = [int(src_bf16.buffer_address()), int(fold_dst.buffer_address())]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(self.coords32):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_FOLD6_BF16", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=self.cb_fold6,
        )
        ttnn.generic_op(tensors, prog)

    def unfold6_bf16(self, fold_src, dst_bf16):
        tensors = [fold_src, dst_bf16]
        ct = self._ct_for(("unfold6_bf16", int(dst_bf16.shape[2])), tensors)
        base = [int(fold_src.buffer_address()), int(dst_bf16.buffer_address())]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(self.coords32):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs32,
                    compile_time_args=ct,
                    defines=[("MODE_UNFOLD6_BF16", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=self.cb_pages,
        )
        ttnn.generic_op(tensors, prog)

    def rope_pack_q64(self, q_flat, cos, sin, dst_q64):
        tensors = [q_flat, cos, sin, dst_q64]
        ct = self._ct_for("rope_pack_q64", tensors)
        base = [
            int(q_flat.buffer_address()),
            int(cos.buffer_address()),
            int(sin.buffer_address()),
            int(dst_q64.buffer_address()),
        ]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(self.coords64):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs64,
                    compile_time_args=ct,
                    defines=[("MODE_ROPE_PACK_Q64", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs64,
                    compile_time_args=ct,
                    defines=[("MODE_ROPE_PACK_Q64", "1"), ("IS_WRITER", "1")],
                    runtime_args=rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=self.cb64_both4,
        )
        ttnn.generic_op(tensors, prog)
        return dst_q64

    def attn_softmax_rows64(self, sc, sink1, win_mask, ckv_mask=None, ckv_mask_tile_off: int = 0, ckv_w: int = 0, out=None):
        wt_ckv = int(ckv_w) // 32
        kt = 5 + wt_ckv
        cm_use = win_mask if ckv_mask is None else ckv_mask
        use_p32 = out is not None
        tensors = [sc, sink1, win_mask, cm_use] + ([out] if use_p32 else [])
        ct = self._ct_for(("sm_rows64", kt, ckv_mask is None, use_p32), tensors)
        defs = [("MODE_ATTN_SOFTMAX_ROWS64", "1")] + ([("P_F32", "1")] if use_p32 else [])
        sa, ska, wma, cma = (
            int(sc.buffer_address()),
            int(sink1.buffer_address()),
            int(win_mask.buffer_address()),
            int(cm_use.buffer_address()),
        )
        tail = [int(out.buffer_address())] if use_p32 else []
        rt = ttnn.RuntimeArgs()
        for h, r in self.coords48:
            rt[h][r] = [sa, ska, wma, cma, kt, wt_ckv, int(ckv_mask_tile_off), h, r, self.xy48[(h, r)]] + tail
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs48,
                    compile_time_args=ct,
                    defines=defs,
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs48,
                    compile_time_args=ct,
                    defines=defs + [("IS_WRITER", "1")],
                    runtime_args=rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=self.sems48,
            cbs=self.cb_sm48,
        )
        ttnn.generic_op(tensors, prog)
        return out if use_p32 else sc

    def rope_unpack_o64(self, pv, cos, sin, dst_o):
        src_f32 = pv.dtype == ttnn.float32
        tensors = [pv, cos, sin, dst_o]
        ct = self._ct_for(("rope_unpack_o64", src_f32), tensors)
        defs = [("MODE_ROPE_UNPACK_O64", "1")] + ([("SRC_F32", "1")] if src_f32 else [])
        base = [
            int(pv.buffer_address()),
            int(cos.buffer_address()),
            int(sin.buffer_address()),
            int(dst_o.buffer_address()),
        ]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(self.coords64):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs64,
                    compile_time_args=ct,
                    defines=defs,
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs64,
                    compile_time_args=ct,
                    defines=defs + [("IS_WRITER", "1")],
                    runtime_args=rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=self.cb64_both4,
        )
        ttnn.generic_op(tensors, prog)
        return dst_o

    def concat_keys(self, win, ckv, kv_w, dst_keys, ckv_w: int = 0):
        if win is None:
            win_t = kv_w
            ckv_t = kv_w
            kv_start = 0
        else:
            n_ckv_pages = (int(ckv_w) // 32) * 16
            win_t = win
            ckv_t = win if (ckv is None or n_ckv_pages == 0) else ckv
            kv_start = 64 + n_ckv_pages
        tensors = [win_t, ckv_t, kv_w, dst_keys]
        ct = self._ct_for(("concat_keys", int(win_t.shape[2]), int(ckv_t.shape[2]), int(dst_keys.shape[2])), tensors)
        base = [
            int(win_t.buffer_address()),
            int(ckv_t.buffer_address()),
            int(kv_w.buffer_address()),
            int(dst_keys.buffer_address()),
            kv_start,
        ]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(self.coords64):
            rt[cx][cy] = base + [cid]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs64,
                    compile_time_args=ct,
                    defines=[("MODE_CONCAT_KEYS", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_SPEC_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=self.crs64,
                    compile_time_args=ct,
                    defines=[("MODE_CONCAT_KEYS", "1"), ("IS_WRITER", "1")],
                    runtime_args=rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=self.cb64_both4,
        )
        ttnn.generic_op(tensors, prog)
        return dst_keys


def select_adaptive_k(conf: torch.Tensor | None, k_cap: int, conf_tau: float | None = DEFAULT_CONF_TAU) -> int:
    """Stop the draft prefix at the first position j < k_cap whose confidence score < conf_tau.

    Calibrated on silicon (`dspark_audit_probe`): `conf_tau = -0.5` retains 97.3%-100% of greedy accepted tokens
    while reducing verified sequence length `s` and 40-layer unique experts `U` by ~38%-44%, and returns `k_eff = 0`
    when `conf[0] < -0.5` (<25% accept probability) so the step takes a single fast `s=1` traced decode instead.
    """
    if k_cap <= 0:
        return 0
    if conf is None or conf_tau is None:
        return int(k_cap)
    vals = conf.tolist() if hasattr(conf, "tolist") else list(conf)
    n = min(int(k_cap), len(vals))
    tau = float(conf_tau)
    k_eff = 0
    for j in range(n):
        if float(vals[j]) < tau:
            break
        k_eff += 1
    return k_eff


def _zero_dev_tensor(dev, t):
    dt = torch.float32 if t.dtype == ttnn.float32 else torch.bfloat16
    z = to_dev(dev, torch.zeros(tuple(int(d) for d in t.shape), dtype=dt), dtype=t.dtype)
    ttnn.copy(z, t)
    ttnn.deallocate(z)


_LIBC_MADVISE = False


def _madvise_hugepage(ptr: int, nbytes: int):
    global _LIBC_MADVISE
    if _LIBC_MADVISE is False:
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            libc.madvise.restype = ctypes.c_int
            _LIBC_MADVISE = libc.madvise
        except Exception:
            _LIBC_MADVISE = None
    if _LIBC_MADVISE is not None and ptr and nbytes > 0:
        page_base = int(ptr) & ~4095
        span = ((int(ptr) + int(nbytes) + 4095) & ~4095) - page_base
        try:
            _LIBC_MADVISE(page_base, span, 14)  # MADV_HUGEPAGE = 14 on Linux x86_64
        except Exception:
            pass


_SPEC_ROUTE_CPP_SRC = r"""
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <sys/mman.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

extern "C" {

static inline uint32_t f32_to_bf16_rne_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(uint32_t));
    return (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
}

#ifdef __AVX512F__
static inline __m512 avx512_expf(__m512 x) {
    x = _mm512_max_ps(x, _mm512_set1_ps(-88.0f));
    x = _mm512_min_ps(x, _mm512_set1_ps(20.5f));
    const __m512 inv_ln2 = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi  = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo  = _mm512_set1_ps(1.428606765330187045e-6f);
    __m512 fn = _mm512_roundscale_ps(_mm512_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(fn, ln2_hi, x);
    r = _mm512_fnmadd_ps(fn, ln2_lo, r);
    __m512 p = _mm512_set1_ps(1.38888889e-3f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.33333333e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.16666667e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.66666667e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.00000000e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, fn);
}
#endif

int spec_route_try_pack_v6(
    const float* __restrict__ raw_scores,
    const float* __restrict__ bias,
    int s,
    const uint32_t* __restrict__ addr_tab_L,
    const uint64_t* __restrict__ slot_view_ptrs,
    int n_views,
    int32_t* __restrict__ out_used_e,
    int32_t* __restrict__ out_n_u,
    uint32_t* __restrict__ out_w_groups
) {
    int top_idx[8][6];
    uint32_t top_wt_u32[8][6];
    uint64_t used_bits[6] = {0, 0, 0, 0, 0, 0};

#ifdef __AVX512F__
    const __m512 v20 = _mm512_set1_ps(20.0f);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.428606765330187045e-6f);
#endif

    for (int r = 0; r < s; ++r) {
        const float* row = raw_scores + r * 384;
        float best_val[6] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
        int best_idx[6] = {0, 1, 2, 3, 4, 5};

#ifdef __AVX512F__
        float sel_arr[384];
        for (int e = 0; e < 384; e += 16) {
            __m512 x = _mm512_loadu_ps(row + e);
            __mmask16 gt20 = _mm512_cmp_ps_mask(x, v20, _CMP_GT_OQ);
            __m512 ex = avx512_expf(x);
            __m512 u = _mm512_add_ps(one, ex);
            __mmask16 tiny = _mm512_cmp_ps_mask(u, one, _CMP_EQ_OQ);
            __m512i ui = _mm512_castps_si512(u);
            __m512i adj = _mm512_add_epi32(ui, _mm512_set1_epi32(0x004afb0d));
            __m512i exp_i = _mm512_sub_epi32(_mm512_srli_epi32(adj, 23), _mm512_set1_epi32(127));
            __m512 kf = _mm512_cvtepi32_ps(exp_i);
            __m512i mant_i = _mm512_sub_epi32(ui, _mm512_slli_epi32(exp_i, 23));
            __m512 f = _mm512_sub_ps(_mm512_castsi512_ps(mant_i), one);
            __m512 corr = _mm512_scalef_ps(_mm512_sub_ps(ex, _mm512_sub_ps(u, one)), _mm512_sub_ps(_mm512_setzero_ps(), kf));
            f = _mm512_add_ps(f, corr);
            __m512 lp = _mm512_set1_ps(-0.125000000f);
            lp = _mm512_fmadd_ps(lp, f, _mm512_set1_ps(0.142857143f));
            lp = _mm512_fmadd_ps(lp, f, _mm512_set1_ps(-0.166666667f));
            lp = _mm512_fmadd_ps(lp, f, _mm512_set1_ps(0.200000000f));
            lp = _mm512_fmadd_ps(lp, f, _mm512_set1_ps(-0.250000000f));
            lp = _mm512_fmadd_ps(lp, f, _mm512_set1_ps(0.333333333f));
            lp = _mm512_fmadd_ps(lp, f, _mm512_set1_ps(-0.500000000f));
            __m512 f2 = _mm512_mul_ps(f, f);
            __m512 log1p_v = _mm512_fmadd_ps(lp, f2, f);
            log1p_v = _mm512_fmadd_ps(kf, ln2_lo, log1p_v);
            log1p_v = _mm512_fmadd_ps(kf, ln2_hi, log1p_v);
            log1p_v = _mm512_mask_blend_ps(tiny, log1p_v, ex);
            __m512 sp = _mm512_mask_blend_ps(gt20, log1p_v, x);
            __m512 sv = _mm512_sqrt_ps(sp);
            __m512 bv = _mm512_loadu_ps(bias + e);
            _mm512_storeu_ps(sel_arr + e, _mm512_add_ps(sv, bv));
        }
        for (int e = 0; e < 384; ++e) {
            float sel = sel_arr[e];
            if (!(sel == sel)) continue;
            if (sel > best_val[5]) {
                int pos = 5;
                while (pos > 0 && sel > best_val[pos - 1]) {
                    best_val[pos] = best_val[pos - 1];
                    best_idx[pos] = best_idx[pos - 1];
                    --pos;
                }
                best_val[pos] = sel;
                best_idx[pos] = e;
            }
        }
#else
        for (int e = 0; e < 384; ++e) {
            float x = row[e];
            float sp = (x > 20.0f) ? x : log1pf(expf(x));
            float sel = sqrtf(sp) + bias[e];
            if (!(sel == sel)) continue;
            if (sel > best_val[5]) {
                int pos = 5;
                while (pos > 0 && sel > best_val[pos - 1]) {
                    best_val[pos] = best_val[pos - 1];
                    best_idx[pos] = best_idx[pos - 1];
                    --pos;
                }
                best_val[pos] = sel;
                best_idx[pos] = e;
            }
        }
#endif

        // Exact IEEE-754 libm evaluation on the 6 chosen experts only (36 floats total -> 0.5 us, 0-ULP exact!)
        float sc6[6];
        for (int k = 0; k < 6; ++k) {
            float xk = row[best_idx[k]];
            float spk = (xk > 20.0f) ? xk : log1pf(expf(xk));
            sc6[k] = sqrtf(spk);
        }
        float wsum = (((((sc6[0] + sc6[1]) + sc6[2]) + sc6[3]) + sc6[4]) + sc6[5]) + 1e-20f;
        for (int k = 0; k < 6; ++k) {
            int e = best_idx[k];
            top_idx[r][k] = e;
            float wt = (sc6[k] / wsum) * 1.5f;
            top_wt_u32[r][k] = f32_to_bf16_rne_u32(wt);
            used_bits[e >> 6] |= (1ULL << (e & 63));
        }
    }

    int n_u = 0;
    uint8_t e_gi[384];
    uint8_t e_pi[384];
    for (int w = 0; w < 6; ++w) {
        uint64_t b = used_bits[w];
        while (b) {
            int bit = __builtin_ctzll(b);
            int e = (w << 6) + bit;
            out_used_e[n_u] = e;
            e_gi[e] = (uint8_t)(n_u / 6);
            e_pi[e] = (uint8_t)(n_u % 6);
            ++n_u;
            b &= (b - 1);
        }
    }
    *out_n_u = n_u;
    int n_groups = (n_u + 5) / 6;
    memset(out_w_groups, 0, (size_t)(n_groups * 36) * sizeof(uint32_t));
    for (int r = 0; r < s; ++r) {
        for (int k = 0; k < 6; ++k) {
            int e = top_idx[r][k];
            int gi = e_gi[e];
            int pi = e_pi[e];
            out_w_groups[gi * 36 + r * 6 + pi] = top_wt_u32[r][k];
        }
    }

    if (addr_tab_L == NULL || slot_view_ptrs == NULL || n_views <= 0) {
        return 0;
    }
    for (int i = 0; i < n_u; ++i) {
        if (addr_tab_L[out_used_e[i]] == 0u) {
            return 0;
        }
    }

    uint32_t cr[256];
    cr[0] = (uint32_t)n_groups;
    cr[1] = 0u;
    cr[2] = 0u;
    cr[3] = 0u;
    for (int gi = 0; gi < n_groups; ++gi) {
        int off = 4 + gi * 42;
        int base_i = gi * 6;
        uint32_t a0 = addr_tab_L[out_used_e[base_i]];
        for (int p = 0; p < 6; ++p) {
            int idx_u = base_i + p;
            cr[off + p] = (idx_u < n_u) ? addr_tab_L[out_used_e[idx_u]] : a0;
        }
        memcpy(cr + off + 6, out_w_groups + gi * 36, 36 * sizeof(uint32_t));
    }
    size_t n_bytes = (size_t)(4 + n_groups * 42) * sizeof(uint32_t);
    for (int v = 0; v < n_views; ++v) {
        void* dst = (void*)(uintptr_t)slot_view_ptrs[v];
        memcpy(dst, cr, n_bytes);
    }
    return n_groups;
}

int spec_pack_v6_with_addrs(
    int n_u,
    const uint32_t* __restrict__ addrs,
    const uint32_t* __restrict__ w_groups,
    const uint64_t* __restrict__ slot_view_ptrs,
    int n_views
) {
    int n_groups = (n_u + 5) / 6;
    uint32_t cr[256];
    cr[0] = (uint32_t)n_groups;
    cr[1] = 0u;
    cr[2] = 0u;
    cr[3] = 0u;
    for (int gi = 0; gi < n_groups; ++gi) {
        int off = 4 + gi * 42;
        int base_i = gi * 6;
        uint32_t a0 = addrs[base_i];
        for (int p = 0; p < 6; ++p) {
            int idx_u = base_i + p;
            cr[off + p] = (idx_u < n_u) ? addrs[idx_u] : a0;
        }
        memcpy(cr + off + 6, w_groups + gi * 36, 36 * sizeof(uint32_t));
    }
    size_t n_bytes = (size_t)(4 + n_groups * 42) * sizeof(uint32_t);
    for (int v = 0; v < n_views; ++v) {
        void* dst = (void*)(uintptr_t)slot_view_ptrs[v];
        memcpy(dst, cr, n_bytes);
    }
    return n_groups;
}

void spec_madvise_engram(
    uintptr_t w_base,
    int64_t w_stride,
    uintptr_t sc_base,
    int64_t sc_stride,
    const int64_t* __restrict__ ids,
    int n_ids
) {
    const uintptr_t pg_mask = ~uintptr_t(4095);
    const uintptr_t w_last = (w_stride > 1) ? uintptr_t(w_stride - 1) : 0u;
    const uintptr_t sc_last = (sc_stride > 1) ? uintptr_t(sc_stride - 1) : 0u;
    for (int i = 0; i < n_ids; ++i) {
        int64_t id = ids[i];
        if (id >= 0) {
            uintptr_t addr = w_base + uintptr_t(id) * uintptr_t(w_stride);
            uintptr_t p0 = addr & pg_mask;
            uintptr_t p1 = (addr + w_last) & pg_mask;
            madvise((void*)p0, (p1 - p0) + 4096u, MADV_WILLNEED);
        }
    }
    for (int i = 0; i < n_ids; ++i) {
        int64_t id = ids[i];
        if (id >= 0) {
            uintptr_t addr = sc_base + uintptr_t(id) * uintptr_t(sc_stride);
            uintptr_t p0 = addr & pg_mask;
            uintptr_t p1 = (addr + sc_last) & pg_mask;
            madvise((void*)p0, (p1 - p0) + 4096u, MADV_WILLNEED);
        }
    }
}

}
"""

_SPEC_ROUTE_LIB = False


def _get_spec_route_lib():
    global _SPEC_ROUTE_LIB
    if _SPEC_ROUTE_LIB is not False:
        return _SPEC_ROUTE_LIB
    if os.environ.get("MK_SPEC_C_ROUTE", "1") == "0":
        _SPEC_ROUTE_LIB = None
        return None
    try:
        import ctypes
        import hashlib
        import subprocess
        tag = hashlib.sha1(_SPEC_ROUTE_CPP_SRC.encode("utf-8")).hexdigest()[:12]
        so_path = f"/tmp/libmk41_spec_route_{tag}.so"
        if not os.path.exists(so_path):
            pid = os.getpid()
            cpp_tmp = f"/tmp/libmk41_spec_route_{tag}_{pid}.cpp"
            so_tmp = f"/tmp/libmk41_spec_route_{tag}_{pid}.so"
            try:
                with open(cpp_tmp, "w") as f:
                    f.write(_SPEC_ROUTE_CPP_SRC)
                try:
                    subprocess.run(
                        ["g++", "-O3", "-march=native", "-fno-math-errno", "-std=c++17", "-shared", "-fPIC", cpp_tmp, "-o", so_tmp, "-lm"],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                except Exception:
                    subprocess.run(
                        ["g++", "-O3", "-fno-math-errno", "-std=c++17", "-shared", "-fPIC", cpp_tmp, "-o", so_tmp, "-lm"],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                os.replace(so_tmp, so_path)
            finally:
                for p in (cpp_tmp, so_tmp):
                    if os.path.exists(p):
                        try:
                            os.remove(p)
                        except Exception:
                            pass
        lib = ctypes.CDLL(so_path)
        lib.spec_route_try_pack_v6.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.spec_route_try_pack_v6.restype = ctypes.c_int
        lib.spec_pack_v6_with_addrs.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        lib.spec_pack_v6_with_addrs.restype = ctypes.c_int
        lib.spec_madvise_engram.argtypes = [
            ctypes.c_uint64,
            ctypes.c_int64,
            ctypes.c_uint64,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        lib.spec_madvise_engram.restype = None
        _SPEC_ROUTE_LIB = lib
    except Exception:
        _SPEC_ROUTE_LIB = None
    return _SPEC_ROUTE_LIB


def _host_views(host_tensor, dtype_torch, shape):
    hb = host_tensor.host_buffer()
    views = []
    for c in range(8):
        v = torch.from_dlpack(hb.get_shard(ttnn.MeshCoordinate(0, c))).view(dtype_torch).view(*shape)
        if not any(v.data_ptr() == u.data_ptr() for u in views):
            _madvise_hugepage(int(v.data_ptr()), v.numel() * v.element_size())
            v.zero_()
            views.append(v)
    return views


class _HostTileStage:
    """Persistent pinned/HugePage TILE_LAYOUT host staging buffer for zero-alloc H2D updates (`r <= 16`)."""

    def __init__(self, rep_mapper, r_max: int, w: int, dt=ttnn.bfloat16):
        assert 1 <= int(r_max) <= 16 and int(w) >= 1
        self.r_max = int(r_max)
        self.w = int(w)
        self.nt = (self.w + 31) // 32
        self.w_pad = self.nt * 32
        torch_dt = torch.float32 if dt == ttnn.float32 else torch.bfloat16
        self.view_dt = torch.int32 if dt == ttnn.float32 else torch.uint16
        self.host = ttnn.from_torch(
            torch.zeros(1, 1, self.r_max, self.w, dtype=torch_dt),
            dtype=dt,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=rep_mapper,
        )
        self.views = _host_views(self.host, self.view_dt, (self.nt, 4, 16, 16))
        self.stage_pad = torch.zeros(self.r_max, self.w_pad, dtype=self.view_dt)
        self.tile_buf = torch.zeros(self.nt, 4, 16, 16, dtype=self.view_dt)

    def tilize_cpu(self, t_host: torch.Tensor) -> torch.Tensor:
        raw = t_host.reshape(self.r_max, self.w).contiguous().view(self.view_dt)
        self.stage_pad.zero_()
        self.stage_pad[:, : self.w].copy_(raw)
        out = torch.zeros(self.nt, 4, 16, 16, dtype=self.view_dt)
        out[:, :2, : self.r_max, :].copy_(
            self.stage_pad.view(self.r_max, self.nt, 2, 16).permute(1, 2, 0, 3)
        )
        return out

    def write(self, t_host: torch.Tensor, dst_dev):
        raw = t_host.reshape(self.r_max, self.w).contiguous().view(self.view_dt)
        self.stage_pad[:, : self.w].copy_(raw)
        self.tile_buf[:, :2, : self.r_max, :].copy_(
            self.stage_pad.view(self.r_max, self.nt, 2, 16).permute(1, 2, 0, 3)
        )
        for v in self.views:
            v.copy_(self.tile_buf)
        ttnn.copy_host_to_device_tensor(self.host, dst_dev)

    def write_pretilized(self, pretilized: torch.Tensor, dst_dev):
        for v in self.views:
            v.copy_(pretilized)
        ttnn.copy_host_to_device_tensor(self.host, dst_dev)


class SpecDecoder:
    """Pure-TT multi-token verification, zero-allocation rollback, and adaptive-k DSpark loop for `Model`."""

    MAX_VERIFY_S = 8
    S_VERIFY = 6  # Fixed-bucket traced verify width (covers s=1..6 inside a single 32-row tile)

    def __init__(self, model):
        self.m = model
        self.dev = model.dev
        mx_init = getattr(model, "mx", None)
        if mx_init is not None and hasattr(mx_init, "shrink_slots"):
            try:
                import gc
                gc.collect()
                free_b = int(ttnn.get_memory_view(self.dev, ttnn.BufferType.DRAM).total_bytes_free_per_bank)
                need_b = int(os.environ.get("MK_SPEC_PRE_FREE_MB", "76")) << 20
                if free_b < need_b:
                    drop = -(-(need_b - free_b) // 196608)
                    target = max(2000, mx_init.n_slots - drop)
                    if target < mx_init.n_slots:
                        mx_init.shrink_slots(target)
                        gc.collect()
                        model.log(f"[spec] shrunk mx slots -> {mx_init.n_slots} for SpecDecoder + CED headroom")
            except Exception:
                pass
        self.n_layers = len(model.layers)
        self.ops = _SpecOps(self.dev, self.n_layers)
        self._rep = rep(self.dev)
        self.full_layers = [L for L, l in enumerate(model.layers) if l.mode == "full"]
        self.r2_full_layers = [L for L in self.full_layers if model.layers[L].ratio == 2]
        self.csa_src_layer = {}
        for L, l in enumerate(model.layers):
            if l.mode is not None and self.full_layers:
                self.csa_src_layer[L] = max(f for f in self.full_layers if f <= L)

        # Persistent ring-row snapshot buffer [1, n_layers, 32, 512] (stores up to 8 touched rows per layer)
        self.ring_snap_buf = to_dev(self.dev, torch.zeros(1, self.n_layers, 32, 512))
        self.win_addrs_dev = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, 128]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG
        )
        self._win_stage = torch.zeros(128, dtype=torch.bfloat16)
        self._win_u16 = self._win_stage.view(torch.uint16)
        self._win_host = ttnn.from_torch(
            self._win_stage.view(1, 1, 1, 128), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep
        )
        ttnn.copy_host_to_device_tensor(self._win_host, self.win_addrs_dev)
        self._win_views = _host_views(self._win_host, torch.uint16, (128,))
        self._win_sig = None

        # Exact compressed-KV / index-key snapshot buffers (8 rows per full layer) for bit-exact rollback(0..s)
        self.ckv_snap = {L: to_dev(self.dev, torch.zeros(1, 1, 8, 512)) for L in self.full_layers}
        self.ik_snap = {L: to_dev(self.dev, torch.zeros(1, 1, 8, 128)) for L in self.full_layers}
        self.bk_save = {L: to_dev(self.dev, torch.zeros(1, 1, 1, 512)) for L in self.r2_full_layers}
        self.bs_save = {L: to_dev(self.dev, torch.zeros(1, 1, 1, 512)) for L in self.r2_full_layers}

        # Pre-allocated main_hidden verify output buffers for s=1..8 (avoids ttnn.concat(mh_parts, dim=3) allocations)
        self.mh_verify_bufs = {
            s: to_dev(self.dev, torch.zeros(1, 1, s, 3 * DIM))
            for s in range(1, self.MAX_VERIFY_S + 1)
        }

        # Pre-allocated single-row [1, 1, 1, 5120] staging buffers + traced MX MoE replay + 32-slot async-safe H2D ctrl ring
        self.mx_x_r = to_dev(self.dev, torch.zeros(1, 1, 1, DIM))
        self.mx_sh_r = to_dev(self.dev, torch.zeros(1, 1, 1, DIM))
        self._mx_moe_tid = None
        self._mx_moe_out = None
        self._v_ctrl_row = np.zeros(16, dtype=np.uint32)
        self._v_ctrl_idx = 0
        self._v_ctrl_hosts = []
        self._v_ctrl_views = []
        for _ in range(64):
            ch = ttnn.from_torch(
                torch.zeros((1, 16), dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=self._rep,
            )
            hb = ch.host_buffer()
            cviews = []
            for c in range(8):
                v = (
                    torch.from_dlpack(hb.get_shard(ttnn.MeshCoordinate(0, c)))
                    .view(torch.int32)
                    .numpy()
                    .view(np.uint32)
                    .reshape(1, 16)
                )
                if not any(v.ctypes.data == u.ctypes.data for u in cviews):
                    _madvise_hugepage(int(v.ctypes.data), v.nbytes)
                    cviews.append(v)
            self._v_ctrl_hosts.append(ch)
            self._v_ctrl_views.append(cviews)

        # Fixed-Bucket S_VERIFY=6 persistent device & host staging buffers (all allocated BEFORE DecodeTrace!)
        sv = self.S_VERIFY
        hc = 4
        self.v_pos_dev = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, 16]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG
        )
        self._v_pos_stage = torch.zeros(16, dtype=torch.int32)
        self._v_pos_host = ttnn.from_torch(
            self._v_pos_stage.view(1, 1, 1, 16), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep
        )
        ttnn.copy_host_to_device_tensor(self._v_pos_host, self.v_pos_dev)
        self._v_pos_views = _host_views(self._v_pos_host, torch.int32, (16,))

        self.v_embed_rm = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, sv, DIM]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG
        )
        self._v_embed_host = ttnn.from_torch(
            torch.zeros(1, 1, sv, DIM, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep
        )
        ttnn.copy_host_to_device_tensor(self._v_embed_host, self.v_embed_rm)
        self._v_embed_views = _host_views(self._v_embed_host, torch.uint16, (sv, DIM))

        self.v_engram_rm = {}
        self.v_engram_tile = {}
        self._v_eg_stage = {}
        self._v_eg_host = {}
        self._v_eg_views = {}
        for L, eg in getattr(model, "engram", {}).items():
            w_eg = int(eg.wkv.shape[2])
            self.v_engram_rm[L] = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, sv, w_eg]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG
            )
            self.v_engram_tile[L] = to_dev(self.dev, torch.zeros(1, 1, sv, w_eg))
            self._v_eg_stage[L] = torch.zeros(sv, w_eg, dtype=torch.uint16)
            self._v_eg_host[L] = ttnn.from_torch(
                torch.zeros(1, 1, sv, w_eg, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep
            )
            ttnn.copy_host_to_device_tensor(self._v_eg_host[L], self.v_engram_rm[L])
            self._v_eg_views[L] = _host_views(self._v_eg_host[L], torch.uint16, (sv, w_eg))

        self.v_x_in = to_dev(self.dev, torch.zeros(1, hc, sv, DIM))
        self.v_x_mid = to_dev(self.dev, torch.zeros(1, hc, sv, DIM))
        self.v_pre0_const = model._pre0(sv)
        self.v_pre_in = to_dev(self.dev, torch.zeros(1, hc, sv, 1))
        self.v_f_pre = to_dev(self.dev, torch.zeros(1, hc, sv, 1))
        self.v_f_post = to_dev(self.dev, torch.zeros(1, hc, sv, 1))
        self.v_f_comb = to_dev(self.dev, torch.zeros(1, 1, hc, hc))
        self.v_h_buf = to_dev(self.dev, torch.zeros(1, 1, sv, DIM))
        self.v_sh_buf = to_dev(self.dev, torch.zeros(1, 1, sv, DIM))
        self.v_out_buf = to_dev(self.dev, torch.zeros(1, 1, sv, DIM))
        self.v_moe_fold32 = to_dev(self.dev, torch.zeros(1, 1, 32, 1024, dtype=torch.float32), dtype=ttnn.float32)
        self.v_sh_fold32 = to_dev(self.dev, torch.zeros(1, 1, 32, 1024))
        self.v_attn_fold32 = to_dev(self.dev, torch.zeros(1, 1, 32, 1024))
        self.v_attn_out = to_dev(self.dev, torch.zeros(1, 1, sv, DIM))
        self.v_q64_buf = to_dev(self.dev, torch.zeros(1, 1, 64, 512))
        self.v_o_flat_buf = to_dev(self.dev, torch.zeros(1, 1, sv, 4096))
        self.v_kv_pad32 = to_dev(self.dev, torch.zeros(1, 1, 32, 512))
        self.v_keys_buf = (
            {
                0: to_dev(self.dev, torch.zeros(1, 1, 128 + sv, 512)),
                512: to_dev(self.dev, torch.zeros(1, 1, 128 + 512 + sv, 512)),
            }
            if self._use_concat_keys()
            else {}
        )
        self.v_p32_rows64 = {}
        self.v_sc_buf = to_dev(self.dev, torch.zeros(1, 1, sv, 384, dtype=torch.float32), dtype=ttnn.float32)
        self._v_sc_pred_buf = to_dev(self.dev, torch.zeros(1, 1, sv, 384, dtype=torch.float32), dtype=ttnn.float32)
        self.v_mh_parts = [to_dev(self.dev, torch.zeros(1, 1, sv, DIM)) for _ in range(3)]
        self.v_last_kv_even = {L: to_dev(self.dev, torch.zeros(1, 1, sv, 512)) for L in self.r2_full_layers}
        self.v_last_sc_even = {L: to_dev(self.dev, torch.zeros(1, 1, sv, 512)) for L in self.r2_full_layers}
        self.v_last_kv_odd = {L: to_dev(self.dev, torch.zeros(1, 1, sv + 1, 512)) for L in self.r2_full_layers}
        self.v_last_sc_odd = {L: to_dev(self.dev, torch.zeros(1, 1, sv + 1, 512)) for L in self.r2_full_layers}

        # Fixed S_VERIFY=6 RoPE + causal/reach mask device buffers & precomputed host cos/sin tables
        self.v_cos_win = to_dev(self.dev, torch.zeros(1, 1, sv, 64))
        self.v_sin_win = to_dev(self.dev, torch.zeros(1, 1, sv, 64))
        self.v_cos_csa = to_dev(self.dev, torch.zeros(1, 1, sv, 64))
        self.v_sin_csa = to_dev(self.dev, torch.zeros(1, 1, sv, 64))
        self.v_cos_grp2 = to_dev(self.dev, torch.zeros(1, 1, 3, 64))
        self.v_sin_grp2 = to_dev(self.dev, torch.zeros(1, 1, 3, 64))
        from attn import NEG, WIN
        self.v_win_mask = to_dev(self.dev, torch.zeros(1, 1, sv, 128 + sv))
        self.v_new_mask = to_dev(
            self.dev,
            torch.where(torch.arange(sv)[None, :] <= torch.arange(sv)[:, None], 0.0, NEG).view(1, 1, sv, sv),
        )
        self.v_csa_short_mask = {
            2: to_dev(self.dev, torch.zeros(1, 1, sv, 128 + 512 + sv)),
            1: to_dev(self.dev, torch.zeros(1, 1, sv, 128 + 512 + sv)),
        }
        self.v_lim = {
            2: to_dev(self.dev, torch.zeros(1, 1, sv, 1, dtype=torch.float32), dtype=ttnn.float32),
            1: to_dev(self.dev, torch.zeros(1, 1, sv, 1, dtype=torch.float32), dtype=ttnn.float32),
        }
        # Dedicated persistent HugePage TILE_LAYOUT host staging buffers (eliminates ~55 ms/pass ttnn.from_torch overhead)
        self._ts_cos_win = _HostTileStage(self._rep, sv, 64)
        self._ts_sin_win = _HostTileStage(self._rep, sv, 64)
        self._ts_cos_csa = _HostTileStage(self._rep, sv, 64)
        self._ts_sin_csa = _HostTileStage(self._rep, sv, 64)
        self._ts_cos_grp2 = _HostTileStage(self._rep, 3, 64)
        self._ts_sin_grp2 = _HostTileStage(self._rep, 3, 64)
        self._ts_win_mask = _HostTileStage(self._rep, sv, WIN + sv)
        self._ts_csa_sm2 = _HostTileStage(self._rep, sv, WIN + 512 + sv)
        self._ts_csa_sm1 = _HostTileStage(self._rep, sv, WIN + 512 + sv)
        self._ts_lim2 = _HostTileStage(self._rep, sv, 1, dt=ttnn.float32)
        self._ts_lim1 = _HostTileStage(self._rep, sv, 1, dt=ttnn.float32)
        self._sv_idx = torch.arange(sv)[:, None]
        self._j_ring = torch.arange(WIN)
        self._j_ckv = torch.arange(512)[None, :]
        self._ok_new = torch.arange(sv)[None, :] <= torch.arange(sv)[:, None]
        self._wm_ring_pretilized = []
        for r_mod in range(WIN):
            p_steady = WIN + r_mod
            qi_s = self._sv_idx + p_steady
            p_ring_s = ((p_steady - 1) - ((p_steady - 1 - self._j_ring) % WIN))[None, :]
            ok_ring_s = (p_ring_s >= 0) & (p_ring_s <= qi_s) & (p_ring_s > qi_s - WIN)
            wm_s = torch.where(torch.cat([ok_ring_s, self._ok_new], dim=1), 0.0, NEG).to(torch.bfloat16)
            self._wm_ring_pretilized.append(self._ts_win_mask.tilize_cpu(wm_s))
        self.v_cols = {}
        self.v_mask_multi = {}
        self._build_host_rope_tables()

        self._fn_views = {}
        self._gate_views = {}
        self._sh13_views = {}
        self._vb_row_tids = {}
        self._vpost_tid = None
        self._vpost_xl_tid = None
        self._vpost_tids = []
        self._vpost_xl_tids = []
        self._vpost_layer_tids = []
        self._vhead_tid = None
        self._v_lg_rm = None
        self._va_tids = {}
        self._va_sig = None
        import collections
        self._capturing_trace = False
        self._cur_trace_ags = None
        self._cur_va_layer = None
        self._ag_qkv = {}
        self._ag_attn = []
        self._ag_vpost = []
        self._ag_mx_moe = None
        self._ag_idx = {}
        self._idx_ag_slot = {
            L_i: idx_i & 3
            for idx_i, L_i in enumerate(L_j for L_j, l_j in enumerate(model.layers) if l_j.mode in ("full", "reindex"))
        }
        self._va_ag_keep = []
        self._b_ag_keep = []
        self._eager_ag_ring = collections.deque()
        self._n_v6_groups = 0
        self._n_v6_layers = 0
        self._decode_trace_guard = None
        self._spec_trace_guard = None
        self._drafter_trace_guard = None
        self._warmed_ops = False
        self._traced_ops_warmed = False
        self.last_stats = None
        self._in_spec_warm = False
        self._defer_tail_restore = False

        # Native -O3 C router + HugePage ctrl_v6 packer state (<10 us/layer host dispatch)
        import ctypes
        n_L = len(model.layers)
        self._route_lib = _get_spec_route_lib()
        self._bias_f32 = [l.moe.bias.detach().float().contiguous() for l in model.layers]
        self._bias_ptrs = [int(b.data_ptr()) for b in self._bias_f32]
        self._mx_key_tab = tuple(tuple((L_i, e_i) for e_i in range(384)) for L_i in range(n_L))
        self._addr_tab = np.zeros((n_L, 384), dtype=np.uint32)
        self._addr_row_ptrs = [int(self._addr_tab[L_i].ctypes.data) for L_i in range(n_L)]
        self._addr_ver = None
        self._v6_views_id = None
        self._v6_view_ptrs = None
        self._v6_slot_ptrs = None
        self._v6_n_views = 0
        self._c_used_e = (ctypes.c_int32 * 48)()
        self._c_n_u = ctypes.c_int32(0)
        self._c_w_groups = (ctypes.c_uint32 * (8 * 36))()
        self._c_addrs = (ctypes.c_uint32 * 48)()
        self._c_used_e_ref = ctypes.byref(self._c_used_e)
        self._c_n_u_ref = ctypes.byref(self._c_n_u)
        self._c_w_groups_ref = ctypes.byref(self._c_w_groups)
        self._c_addrs_ref = ctypes.byref(self._c_addrs)
        tap_obj = getattr(model, "tap", None)
        mtap_obj = getattr(tap_obj, "_mtap", tap_obj) if tap_obj is not None else None
        if mtap_obj is not None and getattr(mtap_obj, "buf_m", None) is not None:
            _madvise_hugepage(int(mtap_obj.buf_m.data_ptr()), mtap_obj.buf_m.numel() * 4)

        self.preallocate()

    def _ensure_v6_view_ptrs(self, mx):
        views_all = getattr(mx, "_ctrl_v6_views", None)
        if views_all is None:
            return False
        if self._v6_views_id == id(views_all) and self._v6_slot_ptrs is not None:
            return True
        n_views = len(views_all[0])
        arr = np.zeros((len(views_all), n_views), dtype=np.uint64)
        for sl, vs in enumerate(views_all):
            for vi, v in enumerate(vs):
                ptr = int(v.ctypes.data)
                _madvise_hugepage(ptr, v.nbytes)
                v[0, 0] = v[0, 0]
                arr[sl, vi] = ptr
        self._v6_view_ptrs = arr
        self._v6_slot_ptrs = [int(arr[sl].ctypes.data) for sl in range(len(views_all))]
        self._v6_n_views = n_views
        self._v6_views_id = id(views_all)
        return True

    def _sync_addr_tab(self, mx, force: bool = False):
        pf_loads = mx.pf.n_load if mx.pf is not None else 0
        pager_n = getattr(mx.pager, "n_page", 0) if getattr(mx, "pager", None) is not None else 0
        ver = (id(mx), mx.seq, pager_n, mx.misses, mx.vpred_loads, pf_loads, len(mx.where), mx.n_slots)
        if force or self._addr_ver != ver:
            tab = self._addr_tab
            tab.fill(0)
            s_addr = mx.slot_addr
            for (L_k, e_k), sid in mx.where.items():
                tab[L_k, e_k] = s_addr[sid]
            self._addr_ver = ver

    @staticmethod
    def _use_smfast() -> bool:
        return os.environ.get("MK_VERIFY_SMFAST", "1") == "1"

    @staticmethod
    def _use_mqa64() -> bool:
        return os.environ.get("MK_SPEC_MQA64", "1") == "1"

    @staticmethod
    def _use_concat_keys() -> bool:
        return os.environ.get("MK_SPEC_CONCAT_KEYS", "1") != "0"

    @staticmethod
    def _use_p32() -> bool:
        return os.environ.get("MK_ATTN_P32", "0") == "1"

    def _p32_rows64_buf(self, k_w: int):
        k_w = int(k_w)
        buf = self.v_p32_rows64.get(k_w)
        if buf is None:
            buf = self.v_p32_rows64[k_w] = to_dev(
                self.dev, torch.zeros(1, 1, 64, k_w, dtype=torch.float32), dtype=ttnn.float32
            )
        return buf

    @staticmethod
    def _smfast_max_kt() -> int:
        from rope_cache_op import attn_softmax_rows
        consts = attn_softmax_rows.__code__.co_consts
        return 1248 if 1248 in consts else 1056

    @staticmethod
    def _mx_v6_enabled(mx) -> bool:
        return (
            os.environ.get("MK_MX_V6", "1") == "1"
            and mx is not None
            and hasattr(mx, "capture_v6_trace")
            and hasattr(mx, "exec_v6_groups")
            and getattr(mx, "ctrl_d", None) is not None
        )

    def _route_row(self, mx, L: int, idx_row, wt_row, addr_map: dict):
        if getattr(mx, "ctrl_d", None) is None:
            mx.route(L, idx_row, wt_row)
            return
        topk = len(idx_row)
        order = sorted(range(topk), key=lambda i: int(idx_row[i]))
        cr = self._v_ctrl_row
        for k_i, orig_i in enumerate(order):
            cr[k_i] = addr_map[(int(L), int(idx_row[orig_i]))]
        wt_f = np.array([float(wt_row[i]) for i in order], dtype=np.float32)
        u = wt_f.view(np.uint32)
        cr[topk : 2 * topk] = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
        slot = self._v_ctrl_idx & 63
        self._v_ctrl_idx = (self._v_ctrl_idx + 1) & 0x7FFFFFFF
        for v in self._v_ctrl_views[slot]:
            v[0, : 2 * topk] = cr[: 2 * topk]
        t0 = time.perf_counter()
        ttnn.copy_host_to_device_tensor(self._v_ctrl_hosts[slot], mx.ctrl_d)
        mx.t_ctrl += time.perf_counter() - t0

    def _alloc_guard_mb(self, target_mb: int, reserve_mb: int):
        try:
            lfb = int(self.dev.allocator().get_statistics(ttnn.BufferType.DRAM).largest_free_block_bytes)
        except Exception:
            lfb = (target_mb + reserve_mb) * 1024 * 1024
        avail_mb = max(0, (lfb // (1024 * 1024)) - reserve_mb)
        use_mb = min(target_mb, avail_mb)
        if use_mb < 1:
            return None
        rows = max(1024, (use_mb * 1024 * 1024 * 12 // (DIM * 2) // 1024) * 1024)
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, rows, DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG
        )

    def _hc_mixes_fast(self, hc, x, ms, out=None):
        from mesh import mm
        from rope_cache_op import sum_b1_rows
        sv = self.S_VERIFY
        if os.environ.get("MK_SPEC_MHC64", "1") == "1":
            key = (id(hc), 64)
            fv = self._fn_views.get(key)
            if fv is None:
                fv = self._fn_views[key] = ttnn.experimental.view(hc.fn4, [1, 64, 320, 24])
            p64 = mm(ttnn.experimental.view(x, [1, 64, sv, 320]), fv, dtype=ttnn.float32)
            s4 = sum_b1_rows(self.dev, p64, 4, 16, s_rows=sv, out_bf16=True)
            ttnn.deallocate(p64)
            return self.m.sink_op.mixes_1(s4, ms, hc.scale, hc.base, out=out)
        fv = self._fn_views.get(id(hc))
        if fv is None:
            fv = self._fn_views[id(hc)] = ttnn.experimental.view(hc.fn4, [1, 80, 256, 24])
        p80 = mm(ttnn.experimental.view(x, [1, 80, sv, 256]), fv, dtype=ttnn.float32)
        s4 = sum_b1_rows(self.dev, p80, 4, 20, s_rows=sv, out_bf16=True)
        ttnn.deallocate(p80)
        return self.m.sink_op.mixes_1(s4, ms, hc.scale, hc.base, out=out)

    def _router_scores_fast_w(self, gw, x32, dst=None):
        from mesh import mm
        from rope_cache_op import sum_b1_rows
        sv = self.S_VERIFY
        gv = self._gate_views.get(id(gw))
        if gv is None:
            gv = self._gate_views[id(gw)] = ttnn.experimental.view(gw, [1, 5, 1024, 384])
        p5 = mm(ttnn.experimental.view(x32, [1, 5, sv, 1024]), gv)
        return sum_b1_rows(self.dev, p5, 1, 5, s_rows=sv, dst=self.v_sc_buf if dst is None else dst, out_bf16=False)

    def _router_scores_fast(self, layer_moe, x):
        x32 = ttnn.typecast(x, ttnn.float32)
        sc = self._router_scores_fast_w(layer_moe.w["gate_w32"], x32, dst=self.v_sc_buf)
        tap = self.m.tap
        if tap is not None and getattr(tap, "vpred_on", False):
            if layer_moe.next_gate_w32 is not None and layer_moe.L is not None:
                tap._set_pred(
                    sc,
                    int(layer_moe.L) + 1,
                    self._router_scores_fast_w(layer_moe.next_gate_w32, x32, dst=self._v_sc_pred_buf),
                )
            else:
                tap._clear_pred()
        return sc

    def _shared_ffn_fast(self, layer_moe, x, out=None):
        from mesh import mm
        from rope_cache_op import swiglu_sum4_rows
        sv = self.S_VERIFY
        sw13 = layer_moe.sh_w13
        sv13 = self._sh13_views.get(id(sw13))
        if sv13 is None:
            sv13 = self._sh13_views[id(sw13)] = ttnn.experimental.view(sw13, [1, 4, 1280, 576])
        p4 = mm(ttnn.experimental.view(x, [1, 4, sv, 1280]), sv13, dtype=ttnn.float32)
        return mm(swiglu_sum4_rows(self.dev, p4, s_rows=sv), layer_moe.w["sh_w2"], optional_output_tensor=out)

    def _keep_or_free_ag(self, t):
        if self._capturing_trace and self._cur_trace_ags is not None:
            self._cur_trace_ags.append(t)
            return
        if len(self._eager_ag_ring) >= 16:
            old = self._eager_ag_ring.popleft()
            try:
                ttnn.deallocate(old)
            except Exception:
                pass
        self._eager_ag_ring.append(t)

    def _flush_eager_ags(self):
        while self._eager_ag_ring:
            old = self._eager_ag_ring.popleft()
            try:
                ttnn.deallocate(old)
            except Exception:
                pass

    def _q_and_kv_va(self, attn, x_attn, cos, sin, pack_rows64: bool):
        from mesh import mm, mm1, rms_norm
        s = int(x_attn.shape[2])
        if attn.qkv_fused and 1 <= s <= 8 and attn.q_lora <= 2048 and os.environ.get("MK_SPEC_QKV_NR", "1") != "0":
            from rope_cache_op import qkv_norm_rope
            wq_loc = mm(x_attn, attn.w["wq_a"])
            ag_qkv = self._ag_qkv.get(self._cur_va_layer) if s == self.S_VERIFY else None
            y = (
                ttnn.all_gather(wq_loc, dim=3, output_tensor=ag_qkv)
                if ag_qkv is not None
                else ttnn.all_gather(wq_loc, dim=3)
            )
            ttnn.deallocate(wq_loc)
            qr, kv = qkv_norm_rope(
                self.dev,
                y,
                attn.w["q_norm"],
                attn.w["kv_norm"],
                attn.q_lora,
                cos=cos,
                sin=sin,
            )
            if ag_qkv is None:
                self._keep_or_free_ag(y)
        elif not pack_rows64:
            qr, q = attn._q(x_attn, cos, sin)
            kv = attn._kv(x_attn, cos, sin)
            return qr, q, kv
        else:
            qr = rms_norm(attn._proj(x_attn)[0], attn.w["q_norm"])
            kv = attn._kv(x_attn, cos, sin)
        q_flat = mm1(qr, attn.w["wq_b"], "wq_b")
        if pack_rows64:
            self.ops.rope_pack_q64(q_flat, cos, sin, self.v_q64_buf)
            ttnn.deallocate(q_flat)
            return qr, self.v_q64_buf, kv
        from rope_cache_op import rope_reshape_q1
        q = rope_reshape_q1(self.dev, q_flat, cos, sin)
        ttnn.deallocate(q_flat)
        return qr, q, kv

    def _index_scores_va(self, attn, x_attn, qr, index_k, cos, sin):
        from attn import AR_FOLD, AR_SMALL
        from csa import IDX_DIM, IDX_HEADS, TP
        from mesh import mm
        import rope
        s = int(x_attn.shape[2])
        hl = IDX_HEADS // TP
        n_c = int(index_k.shape[2])
        if (
            AR_SMALL
            and AR_FOLD
            and 1 < s <= 8
            and n_c > 0
            and n_c % 32 == 0
            and qr.dtype == ttnn.bfloat16
            and index_k.dtype == ttnn.bfloat16
        ):
            from rope_cache_op import fold_rows_bf16, idx_score_sum4_rows, sum8_unfold_rows_bf16
            q_loc = mm(qr, attn.w["idx_wq_b"])
            q = rope.apply(ttnn.experimental.view(q_loc, [1, hl, s, IDX_DIM]), cos, sin)
            ttnn.deallocate(q_loc)
            qk = mm(q, index_k, transpose_b=True)
            ttnn.deallocate(q)
            wp = mm(x_attn, attn.w["idx_weights_proj"])
            sc_loc = idx_score_sum4_rows(self.dev, qk, wp, s)
            ttnn.deallocate(qk)
            ttnn.deallocate(wp)
            folded = fold_rows_bf16(sc_loc)
            fc = int(folded.shape[3]) // 32
            ag_idx_buf = (
                self._ag_idx.get((self._idx_ag_slot.get(self._cur_va_layer, 0), fc))
                if (self._cur_va_layer is not None and s == self.S_VERIFY)
                else None
            )
            ag_idx = (
                ttnn.all_gather(folded, dim=1, output_tensor=ag_idx_buf)
                if ag_idx_buf is not None
                else ttnn.all_gather(folded, dim=1)
            )
            out = sum8_unfold_rows_bf16(ag_idx, s, n_c)
            if ag_idx_buf is None:
                self._keep_or_free_ag(ag_idx)
            return out
        return attn.index_scores(x_attn, qr, index_k, cos, sin)

    def _attend_fast(self, attn, q, keys, cos, sin, mask=None, ckv_mask=None, ckv_mask_tile_off: int = 0, ckv_w: int = 0):
        from attn import H, NEG, PAD_SOFTMAX
        from mesh import mm, shard
        from rope_cache_op import attn_softmax_rows, rope_reshape_o1, sum8_unfold6_bf16
        if int(q.shape[1]) == 1 and int(q.shape[2]) == 64:
            sc = mm(q, keys, transpose_b=True)
            p_out = self._p32_rows64_buf(int(sc.shape[3])) if self._use_p32() else None
            p = self.ops.attn_softmax_rows64(
                sc,
                attn.sink1,
                self.v_win_mask,
                ckv_mask=ckv_mask,
                ckv_mask_tile_off=ckv_mask_tile_off,
                ckv_w=ckv_w,
                out=p_out,
            )
            pv = mm(p, keys)
            o = self.ops.rope_unpack_o64(pv, cos, sin, self.v_o_flat_buf)
            ttnn.deallocate(sc)
            ttnn.deallocate(pv)
            wo_a_out = mm(o, attn.w["wo_a"])
            wo_local = mm(wo_a_out, attn.w["wo_b"])
            ttnn.deallocate(wo_a_out)
            self.ops.fold6_bf16(wo_local, self.v_attn_fold32)
            ttnn.deallocate(wo_local)
            ag_attn = self._ag_attn[self._cur_va_layer if self._cur_va_layer is not None else 0] if self._ag_attn else None
            ag = (
                ttnn.all_gather(self.v_attn_fold32, dim=1, output_tensor=ag_attn)
                if ag_attn is not None
                else ttnn.all_gather(self.v_attn_fold32, dim=1)
            )
            out = sum8_unfold6_bf16(ag, self.v_attn_out)
            if ag_attn is None:
                self._keep_or_free_ag(ag)
            return out
        s = int(q.shape[2])
        free_sc = None
        if self._use_smfast() and (5 + (int(ckv_w) // 32) <= self._smfast_max_kt()):
            sc = mm(q, keys, transpose_b=True)
            p = attn_softmax_rows(
                sc,
                attn.sink1,
                self.v_win_mask,
                ckv_mask=ckv_mask,
                ckv_mask_tile_off=ckv_mask_tile_off,
                ckv_w=ckv_w,
                s_rows=s,
            )
            if p is not sc:
                ttnn.deallocate(sc)
            else:
                free_sc = sc
        else:
            sc = ttnn.mul(mm(q, keys, transpose_b=True), attn.scale)
            if mask is not None:
                sc = ttnn.add(sc, mask)
            k = int(sc.shape[3])
            pad = (-(k + 1)) % 256
            if pad and PAD_SOFTMAX:
                key = (s, pad)
                if key not in attn._pad1:
                    sink_s = attn._sink_col(s)
                    attn._pad1[key] = ttnn.concat(
                        [sink_s, to_dev(self.dev, torch.full((1, H, s, pad), NEG), shard(self.dev, 1))], dim=3
                    )
                cols = [sc, attn._pad1[key]]
            else:
                skey = ("sink", s)
                if skey not in attn._pad1:
                    attn._pad1[skey] = attn._sink_col(s)
                cols = [sc, attn._pad1[skey]]
            p = ttnn.softmax(ttnn.concat(cols, dim=3), dim=-1)[:, :, :, :k]
        pv = mm(p, keys)
        if free_sc is not None:
            ttnn.deallocate(free_sc)
        o = rope_reshape_o1(self.dev, pv, cos, sin)
        ttnn.deallocate(pv)
        wo_a_out = mm(o, attn.w["wo_a"])
        wo_local = mm(wo_a_out, attn.w["wo_b"])
        ttnn.deallocate(wo_a_out)
        self.ops.fold6_bf16(wo_local, self.v_attn_fold32)
        ttnn.deallocate(wo_local)
        ag_attn = self._ag_attn[self._cur_va_layer if self._cur_va_layer is not None else 0] if self._ag_attn else None
        ag = (
            ttnn.all_gather(self.v_attn_fold32, dim=1, output_tensor=ag_attn)
            if ag_attn is not None
            else ttnn.all_gather(self.v_attn_fold32, dim=1)
        )
        out = sum8_unfold6_bf16(ag, self.v_attn_out)
        if ag_attn is None:
            self._keep_or_free_ag(ag)
        return out

    def _run_vpost(self, sink_op, ag_buf=None):
        from rope_cache_op import fold_add6_f32, sum8_unfold6_bf16
        tot32 = fold_add6_f32(self.v_moe_fold32, self.v_sh_buf)
        ag_out = ag_buf if ag_buf is not None else (self._ag_vpost[0] if self._ag_vpost else None)
        ag = (
            ttnn.all_gather(tot32, dim=1, output_tensor=ag_out)
            if ag_out is not None
            else ttnn.all_gather(tot32, dim=1)
        )
        sum8_unfold6_bf16(ag, self.v_out_buf)
        if ag_out is None:
            self._keep_or_free_ag(ag)
        sink_op.post_only(self.v_out_buf, self.v_x_mid, self.v_f_post, self.v_f_comb, x_out=self.v_x_in)
        ttnn.copy(self.v_f_pre, self.v_pre_in)

    def _run_vpost_xl(self, sink_op, ag_buf=None):
        from rope_cache_op import fold_add6_f32, sum8_unfold6_bf16
        tot32 = fold_add6_f32(self.v_moe_fold32, self.v_sh_buf)
        ag_out = ag_buf if ag_buf is not None else (self._ag_vpost[0] if self._ag_vpost else None)
        ag = (
            ttnn.all_gather(tot32, dim=1, output_tensor=ag_out)
            if ag_out is not None
            else ttnn.all_gather(tot32, dim=1)
        )
        sum8_unfold6_bf16(ag, self.v_out_buf)
        if ag_out is None:
            self._keep_or_free_ag(ag)
        sink_op.post_pre_ms(
            self.v_out_buf, self.v_x_mid, self.v_f_post, self.v_f_comb, self.v_f_pre, x_out=self.v_x_in
        )

    def _run_vhead(self, sink_op, drafter):
        from mesh import CK, mm
        from rope_cache_op import untilize_head_1
        can_pack = drafter is not None and hasattr(drafter, "ops") and len(self.m.spark_targets) == 3
        h_hd = sink_op.pre_ms(self.v_x_in, self.v_pre_in)[0]
        h_hdn = ttnn.rms_norm(h_hd, weight=self.m.head.norm, epsilon=1e-20, compute_kernel_config=CK)
        lg_hd = mm(h_hdn, self.m.head.head)
        ttnn.deallocate(h_hdn)
        self._v_lg_rm = untilize_head_1(self.dev, lg_hd, s_rows=self.S_VERIFY)
        ttnn.deallocate(lg_hd)
        if can_pack:
            drafter.ops.pack_mh(
                self.v_mh_parts[0], self.mh_verify_bufs[self.S_VERIFY], self.v_mh_parts[1], self.v_mh_parts[2]
            )

    def _build_host_rope_tables(self):
        ang_w = self.m.layers[0].attn.angles
        self._cos_win_tab = ang_w.cos().repeat_interleave(2, -1).to(torch.bfloat16).contiguous()
        self._sin_win_tab = ang_w.sin().repeat_interleave(2, -1).to(torch.bfloat16).contiguous()
        csa_l = next((l for l in self.m.layers if l.mode is not None), None)
        ang_c = csa_l.attn.angles if csa_l is not None else ang_w
        self._cos_csa_tab = ang_c.cos().repeat_interleave(2, -1).to(torch.bfloat16).contiguous()
        self._sin_csa_tab = ang_c.sin().repeat_interleave(2, -1).to(torch.bfloat16).contiguous()

    def _release_va_traces(self):
        drafter = getattr(self.m, "drafter", None)
        if drafter is not None and getattr(drafter, "_draft_tid", None) is not None:
            drafter.release_traces()
        for tid in self._va_tids.values():
            try:
                ttnn.release_trace(self.dev, tid)
            except Exception:
                pass
        self._va_tids = {}
        self._va_sig = None
        for t_ag in self._va_ag_keep:
            try:
                ttnn.deallocate(t_ag)
            except Exception:
                pass
        self._va_ag_keep = []
        for g_attr in ("_drafter_trace_guard", "_spec_trace_guard"):
            g_t = getattr(self, g_attr, None)
            if g_t is not None:
                try:
                    ttnn.deallocate(g_t)
                except Exception:
                    pass
                setattr(self, g_attr, None)

    def release_mx_moe_trace(self):
        self._release_va_traces()
        mx = getattr(self.m, "mx", None)
        if mx is not None and hasattr(mx, "release_v6_trace"):
            mx.release_v6_trace()
        released_tids = set()
        for tid in [*self._vpost_layer_tids, *self._vpost_tids, *self._vpost_xl_tids]:
            if tid is not None and tid not in released_tids:
                released_tids.add(tid)
                try:
                    ttnn.release_trace(self.dev, tid)
                except Exception:
                    pass
        self._vpost_layer_tids = []
        self._vpost_tids = []
        self._vpost_xl_tids = []
        for tid_attr in ("_mx_moe_tid", "_vpost_tid", "_vpost_xl_tid", "_vhead_tid"):
            tid = getattr(self, tid_attr, None)
            if tid is not None and tid not in released_tids:
                released_tids.add(tid)
                try:
                    ttnn.release_trace(self.dev, tid)
                except Exception:
                    pass
            setattr(self, tid_attr, None)
        for tid in self._vb_row_tids.values():
            try:
                ttnn.release_trace(self.dev, tid)
            except Exception:
                pass
        self._vb_row_tids = {}
        self._mx_moe_out = None
        for t_ag in self._b_ag_keep:
            try:
                ttnn.deallocate(t_ag)
            except Exception:
                pass
        self._b_ag_keep = []
        if self._decode_trace_guard is not None:
            try:
                ttnn.deallocate(self._decode_trace_guard)
            except Exception:
                pass
            self._decode_trace_guard = None

    def _csa_long_width(self, attn, pos: int, s: int) -> int:
        n_c = (pos + s) // attn.ratio
        if attn.nmax <= 4096:
            return attn.nmax
        if n_c + 512 <= 8192:
            return min(attn.nmax, 8192)
        if n_c + 512 <= 32768:
            return min(attn.nmax, 32768)
        return attn.nmax

    def _verify_sig(self, pos: int):
        sv = self.S_VERIFY
        r2_attn = self.m.layers[self.r2_full_layers[0]].attn if self.r2_full_layers else None
        r1_layers = [L for L in self.full_layers if self.m.layers[L].ratio == 1]
        r1_attn = self.m.layers[r1_layers[0]].attn if r1_layers else None
        short2 = ((pos + sv) // 2) <= 512 if r2_attn is not None else True
        short1 = (pos + sv) <= 512 if r1_attn is not None else True
        w2 = 512 if short2 or r2_attn is None else self._csa_long_width(r2_attn, pos, sv)
        w1 = 512 if short1 or r1_attn is None else self._csa_long_width(r1_attn, pos, sv)
        return (
            short2,
            short1,
            w2,
            w1,
            tuple(id(l.attn.win) for l in self.m.layers),
            tuple(
                (id(self.m.layers[L].attn.ckv), id(self.m.layers[L].attn.ckv_512), id(self.m.layers[L].attn.ik))
                for L in self.full_layers
            )
            + (self._use_mqa64(), self._use_concat_keys(), os.environ.get("MK_SPEC_MHC64", "1") == "1"),
        )

    def _can_use_traced_verify(self, pos: int, s: int, prof) -> bool:
        m = self.m
        if prof is not None or not m.traced or self._in_spec_warm or not self._warmed_ops or s < 1 or s > self.S_VERIFY or pos < 0:
            return False
        if not self._vb_row_tids:
            tr = getattr(m, "_trace", None)
            if tr is not None and not tr.tid:
                return False
        mx = getattr(m, "mx", None)
        if mx is None or not getattr(mx, "ar_small", False):
            return False
        sink_op = getattr(m, "sink_op", None)
        if sink_op is None or not hasattr(sink_op, "pre_ms"):
            return False
        max_ang = int(m.layers[0].attn.angles.shape[0])
        if pos + self.S_VERIFY > max_ang:
            return False
        return True

    def _madvise_engram_all(self, hid):
        if self._route_lib is None:
            return
        m = self.m
        eh = m.engram_host
        fn = self._route_lib.spec_madvise_engram
        for idx_e, L_eg in enumerate(eh.layer_ids):
            if L_eg in m.engram and L_eg in eh.tab:
                w, sc = eh.tab[L_eg]
                ids_c = np.ascontiguousarray(hid[:, idx_e], dtype=np.int64)
                fn(
                    int(w.ctypes.data),
                    int(w.strides[0]),
                    int(sc.ctypes.data),
                    int(sc.strides[0]),
                    int(ids_c.ctypes.data),
                    int(ids_c.size),
                )

    def _stage_engram_one(self, L: int, s: int, hid):
        eh = self.m.engram_host
        st = self._v_eg_stage[L]
        st.zero_()
        eg_idx = eh.layer_ids.index(L)
        r_u16 = eh.rows(L, hid[:, eg_idx]).to(torch.bfloat16).view(torch.uint16)
        st[:s].copy_(r_u16)
        for v in self._v_eg_views[L]:
            v.copy_(st)
        ttnn.copy_host_to_device_tensor(self._v_eg_host[L], self.v_engram_rm[L])

    def _hash_engram_safe(self, tokens, pos: int):
        eh = self.m.engram_host
        if len(eh.hist) < pos:
            eh.hist.extend([-1] * (pos - len(eh.hist)))
        return eh.hash_ids(tokens, pos)

    def _stage_verify_inputs(self, tokens, pos: int, defer_engram: bool = False, pre_hid=None):
        m = self.m
        sv = self.S_VERIFY
        s = len(tokens)
        toks6 = list(tokens) + [int(tokens[-1])] * (sv - s)

        # 0. Kick off concurrent NVMe readahead (`MADV_WILLNEED`, QD=288) on 98 GB Engram mmap before staging
        eg_hid = None
        if m.engram:
            if pre_hid is not None:
                eg_hid = pre_hid
            else:
                eg_hid = self._hash_engram_safe(tokens, pos)
                self._madvise_engram_all(eg_hid)

        # 1. Packed dynamic cache indices in v_pos_dev (64 B int32 H2D; j0 in bits 0..23 up to 16M)
        g0 = pos - (pos & 1)
        self._v_pos_stage.zero_()
        self._v_pos_stage[0] = (pos & 127) | (sv << 24) | (1 << 28)
        self._v_pos_stage[1] = ((g0 // 2) & 0xFFFFFF) | (3 << 24)
        self._v_pos_stage[2] = (pos & 0xFFFFFF) | (sv << 24)
        for v in self._v_pos_views:
            v.copy_(self._v_pos_stage)
        ttnn.copy_host_to_device_tensor(self._v_pos_host, self.v_pos_dev)

        # 2. Embedding rows (uint16 gather, zero host FP math, 60 KB H2D)
        emb_rows = m.embed.view(torch.uint16)[torch.as_tensor(toks6, dtype=torch.long)]
        for v in self._v_embed_views:
            v.copy_(emb_rows)
        ttnn.copy_host_to_device_tensor(self._v_embed_host, self.v_embed_rm)

        # 3. RoPE tables & causal/reach masks via persistent HugePage TILE_LAYOUT host buffers (0 ttnn.from_torch allocs)
        if self._cos_win_tab.shape[0] < pos + sv:
            self._build_host_rope_tables()

        self._ts_cos_win.write(self._cos_win_tab[pos : pos + sv], self.v_cos_win)
        self._ts_sin_win.write(self._sin_win_tab[pos : pos + sv], self.v_sin_win)
        self._ts_cos_csa.write(self._cos_csa_tab[pos : pos + sv], self.v_cos_csa)
        self._ts_sin_csa.write(self._sin_csa_tab[pos : pos + sv], self.v_sin_csa)
        self._ts_cos_grp2.write(self._cos_csa_tab[g0 : g0 + 6 : 2], self.v_cos_grp2)
        self._ts_sin_grp2.write(self._sin_csa_tab[g0 : g0 + 6 : 2], self.v_sin_grp2)

        from attn import WIN, NEG
        qi = self._sv_idx + pos
        short2 = ((pos + sv) // 2) <= 512
        short1 = (pos + sv) <= 512
        need_ok_ring = (pos < WIN) or short2 or short1
        if need_ok_ring:
            j_r = self._j_ring
            p_ring = torch.where(j_r < pos, (pos - 1) - ((pos - 1 - j_r) % WIN), -1)[None, :]
            ok_ring = (p_ring >= 0) & (p_ring <= qi) & (p_ring > qi - WIN)
        if pos >= WIN:
            self._ts_win_mask.write_pretilized(self._wm_ring_pretilized[pos & 127], self.v_win_mask)
        else:
            wm = torch.where(torch.cat([ok_ring, self._ok_new], dim=1), 0.0, NEG).to(torch.bfloat16)
            self._ts_win_mask.write(wm, self.v_win_mask)

        if short2:
            sm2 = torch.where(torch.cat([ok_ring, self._j_ckv < ((qi + 1) // 2), self._ok_new], dim=1), 0.0, NEG).to(
                torch.bfloat16
            )
            self._ts_csa_sm2.write(sm2, self.v_csa_short_mask[2])
        else:
            self._ts_lim2.write(((qi + 1) // 2).float(), self.v_lim[2])
        if short1:
            sm1 = torch.where(torch.cat([ok_ring, self._j_ckv < (qi + 1), self._ok_new], dim=1), 0.0, NEG).to(
                torch.bfloat16
            )
            self._ts_csa_sm1.write(sm1, self.v_csa_short_mask[1])
        else:
            self._ts_lim1.write((qi + 1).float(), self.v_lim[1])

        # 4. Engram rows on real `tokens` only (host hist grows by `s`, dummy tail zeroed)
        if eg_hid is not None:
            if defer_engram:
                if 0 in m.engram:
                    self._stage_engram_one(0, s, eg_hid)
            else:
                for L in m.engram:
                    self._stage_engram_one(L, s, eg_hid)
        return eg_hid

    def _run_va_attn(self, L: int, layer, x_attn, par: int, short2: bool, short1: bool, w2: int, w1: int):
        from mesh import mm, rms_norm
        from rope_cache_op import pool2_rows, topk_mask_rows
        import rope
        attn = layer.attn
        use_ck = self._use_concat_keys()
        if layer.mode is None:
            cos, sin = self.v_cos_win, self.v_sin_win
            mqa64 = self._use_mqa64() and self._use_smfast()
            _, q, kv = self._q_and_kv_va(attn, x_attn, cos, sin, mqa64)
            if use_ck:
                keys = self.ops.concat_keys(attn.win, None, kv, self.v_keys_buf[0], ckv_w=0)
            elif mqa64 or self._use_smfast():
                keys = ttnn.concat([attn.win, self.ops.concat_keys(None, None, kv, self.v_kv_pad32)], dim=2)
            else:
                keys = ttnn.concat([attn.win, kv], dim=2)
            out = self._attend_fast(attn, q, keys, cos, sin, mask=self.v_win_mask)
            if not use_ck:
                ttnn.deallocate(keys)
            self.ops.verify_cache_write(attn.win, kv, self.v_pos_dev, 0)
            return out

        r = attn.ratio
        is_short = short2 if r == 2 else short1
        w_c = 512 if is_short else (w2 if r == 2 else w1)
        can_smfast = self._use_smfast() and (5 + (int(w_c) // 32) <= self._smfast_max_kt())
        mqa64 = self._use_mqa64() and can_smfast
        cos, sin = self.v_cos_csa, self.v_sin_csa
        qr, q, kv_w = self._q_and_kv_va(attn, x_attn, cos, sin, mqa64)

        if layer.mode == "full":
            kv_c = mm(x_attn, attn.w["comp_wkv"])
            if r == 2:
                sc_c = mm(x_attn, attn.w["comp_wgate"])
                bk, bs = attn.st_bufs()
                if par == 1:
                    kv_all = ttnn.concat([bk, kv_c], dim=2)
                    sc_all = ttnn.concat([bs, sc_c], dim=2)
                    ttnn.deallocate(kv_c)
                    ttnn.deallocate(sc_c)
                    ttnn.copy(kv_all, self.v_last_kv_odd[L])
                    ttnn.copy(sc_all, self.v_last_sc_odd[L])
                    self.ops.copy_row_to_row0(kv_all, bk, 6)
                    self.ops.copy_row_to_row0(sc_all, bs, 6)
                    latent = pool2_rows(self.dev, kv_all, sc_all, 3)
                    ttnn.deallocate(kv_all)
                    ttnn.deallocate(sc_all)
                else:
                    ttnn.copy(kv_c, self.v_last_kv_even[L])
                    ttnn.copy(sc_c, self.v_last_sc_even[L])
                    latent = pool2_rows(self.dev, kv_c, sc_c, 3)
                    ttnn.deallocate(kv_c)
                    ttnn.deallocate(sc_c)
                cos_c, sin_c = self.v_cos_grp2, self.v_sin_grp2
                slot_idx = 1
            else:
                latent = kv_c
                cos_c, sin_c = self.v_cos_csa, self.v_sin_csa
                slot_idx = 2

            from mesh import CK
            latent_n = ttnn.rms_norm(latent, weight=attn.w["comp_norm"], epsilon=1e-20, compute_kernel_config=CK)
            if r == 1:
                ttnn.deallocate(latent)
            ik_in = mm(latent_n, attn.w["idx_wk"])
            ik_rot = rope.apply(
                ttnn.rms_norm(ik_in, weight=attn.w["idx_k_norm"], epsilon=1e-20, compute_kernel_config=CK), cos_c, sin_c
            )
            ttnn.deallocate(ik_in)
            self.ops.verify_cache_write(attn.ik, ik_rot, self.v_pos_dev, slot_idx)
            ttnn.deallocate(ik_rot)
            ckv_rot = rope.apply(latent_n, cos_c, sin_c)
            self.ops.verify_cache_write(attn.ckv, ckv_rot, self.v_pos_dev, slot_idx)
            if attn.ckv_512 is not attn.ckv:
                self.ops.verify_cache_write(attn.ckv_512, ckv_rot, self.v_pos_dev, slot_idx)
            ttnn.deallocate(ckv_rot)

        src_attn = self.m.layers[self.csa_src_layer[L]].attn
        if is_short:
            if use_ck:
                keys = self.ops.concat_keys(attn.win, src_attn.ckv_512, kv_w, self.v_keys_buf[512], ckv_w=512)
            elif mqa64 or can_smfast:
                keys = ttnn.concat(
                    [attn.win, src_attn.ckv_512, self.ops.concat_keys(None, None, kv_w, self.v_kv_pad32)], dim=2
                )
            else:
                keys = ttnn.concat([attn.win, src_attn.ckv_512, kv_w], dim=2)
            self.ops.verify_cache_write(attn.win, kv_w, self.v_pos_dev, 0)
            out = self._attend_fast(
                attn,
                q,
                keys,
                cos,
                sin,
                mask=self.v_csa_short_mask[r],
                ckv_mask=self.v_csa_short_mask[r],
                ckv_mask_tile_off=4,
                ckv_w=512,
            )
            if not use_ck:
                ttnn.deallocate(keys)
            return out

        ik_use = src_attn.ik if w_c == src_attn.nmax else src_attn.ik[:, :, :w_c, :]
        ckv_use = src_attn.ckv if w_c == src_attn.nmax else src_attn.ckv[:, :, :w_c, :]
        mask_buf = self.v_mask_multi[(r, w_c)]
        if layer.mode in ("full", "reindex"):
            raw_sc = self._index_scores_va(attn, x_attn, qr, ik_use, cos, sin)
            topk_mask_rows(self.dev, raw_sc, self.v_lim[r], mask_buf, s_rows=self.S_VERIFY, topk=512)
        if use_ck and w_c in self.v_keys_buf:
            keys = self.ops.concat_keys(attn.win, src_attn.ckv, kv_w, self.v_keys_buf[w_c], ckv_w=w_c)
            free_keys = False
        elif mqa64 or can_smfast:
            keys = ttnn.concat([attn.win, ckv_use, self.ops.concat_keys(None, None, kv_w, self.v_kv_pad32)], dim=2)
            free_keys = True
        else:
            keys = ttnn.concat([attn.win, ckv_use, kv_w], dim=2)
            free_keys = True
        self.ops.verify_cache_write(attn.win, kv_w, self.v_pos_dev, 0)
        if can_smfast:
            out = self._attend_fast(attn, q, keys, cos, sin, ckv_mask=mask_buf, ckv_mask_tile_off=0, ckv_w=w_c)
            if free_keys:
                ttnn.deallocate(keys)
            return out
        w_ring = self.v_win_mask[:, :, :, :128]
        m_long = ttnn.concat([w_ring, mask_buf, self.v_new_mask], dim=3)
        out = self._attend_fast(attn, q, keys, cos, sin, mask=m_long)
        ttnn.deallocate(m_long)
        ttnn.deallocate(w_ring)
        if free_keys:
            ttnn.deallocate(keys)
        return out

    def _run_va(self, L: int, par: int, short2: bool, short1: bool, w2: int, w1: int):
        from mesh import CK
        m = self.m
        sv = self.S_VERIFY
        layer = m.layers[L]
        self._cur_va_layer = L
        try:
            if L == 0:
                self.ops.tilize_rows(self.v_embed_rm, self.v_x_in, sv)
                pre_mix = self.v_pre0_const
            else:
                pre_mix = self.v_pre_in

            if L in m.engram:
                self.ops.tilize_rows(self.v_engram_rm[L], self.v_engram_tile[L], sv)
                x = m.engram[L].forward(self.v_x_in, self.v_engram_tile[L])
            else:
                x = self.v_x_in

            if L in m.spark_targets:
                sp_idx = list(m.spark_targets).index(L)
                mh_tmp = ttnn.mean(x, dim=1, keepdim=True)
                ttnn.copy(mh_tmp, self.v_mh_parts[sp_idx])
                ttnn.deallocate(mh_tmp)

            if L == 0 or L in m.engram:
                h_pre, ms = m.sink_op.pre_ms(x, pre_mix)
            else:
                h_pre = m.sink_op._get_s_bufs(sv)["h_pre"]
                ms = m.sink_op.ms_buf
            a_pre, a_post, a_comb = self._hc_mixes_fast(layer.hc_attn, x, ms)
            # At [1, 1, 6, 5120] (single 32-row tile), Tensix HiFi4/fp32-acc ttnn.rms_norm is 0.278 ms vs 0.384 ms ROWNORM
            h_attn = ttnn.rms_norm(h_pre, weight=layer.w["attn_norm"], epsilon=1e-20, compute_kernel_config=CK)
            y = self._run_va_attn(L, layer, h_attn, par, short2, short1, w2, w1)
            ttnn.deallocate(h_attn)
            _, h_pre_f, ms_f = m.sink_op.post_pre_ms(y, x, a_post, a_comb, a_pre, x_out=self.v_x_mid)
            if x is not self.v_x_in:
                ttnn.deallocate(x)
            h_ffn = ttnn.rms_norm(h_pre_f, weight=layer.w["ffn_norm"], epsilon=1e-20, compute_kernel_config=CK)
            ttnn.copy(h_ffn, self.v_h_buf)
            ttnn.deallocate(h_ffn)
            sc_dev = self._router_scores_fast(layer.moe, self.v_h_buf)
            use_tap = m.tap is not None and hasattr(m.tap, "run_multi")
            if use_tap:
                m.tap.run_multi(sc_dev, sv)
            elif sc_dev is not self.v_sc_buf:
                ttnn.copy(sc_dev, self.v_sc_buf)
            if sc_dev is not self.v_sc_buf:
                ttnn.deallocate(sc_dev)
            self._hc_mixes_fast(layer.hc_ffn, self.v_x_mid, ms_f, out=(self.v_f_pre, self.v_f_post, self.v_f_comb))
            self._shared_ffn_fast(layer.moe, self.v_h_buf, out=self.v_sh_buf)
        finally:
            self._cur_va_layer = None

    def _save_ckv_state(self, pos: int, s_cap: int):
        for L in self.full_layers:
            attn = self.m.layers[L].attn
            if attn.ratio == 2:
                j0 = (pos - (pos & 1)) // 2
                nr = (s_cap + (pos & 1)) // 2
            else:
                j0 = pos
                nr = s_cap
            self.ops.save_row_range(attn.ckv, self.ckv_snap[L], j0, nr)
            self.ops.save_row_range(attn.ik, self.ik_snap[L], j0, nr)

    def _restore_ckv_state(self, pos: int, accepted: int, s_cap: int):
        if accepted >= s_cap:
            return
        for L in self.full_layers:
            attn = self.m.layers[L].attn
            if attn.ratio == 2:
                j0 = (pos - (pos & 1)) // 2
                nr = (s_cap + (pos & 1)) // 2
                kr = (accepted + (pos & 1)) // 2
            else:
                j0 = pos
                nr = s_cap
                kr = accepted
            self.ops.restore_row_range(attn.ckv, self.ckv_snap[L], j0, kr, nr)
            if getattr(attn, "ckv_512", None) is not None and attn.ckv_512 is not attn.ckv:
                self.ops.restore_row_range(attn.ckv_512, self.ckv_snap[L], j0, kr, nr)
            self.ops.restore_row_range(attn.ik, self.ik_snap[L], j0, kr, nr)

    def _set_traced_pair_state(self, pos: int, P: int):
        par = pos & 1
        g0 = pos - par
        for L in self.r2_full_layers:
            attn = self.m.layers[L].attn
            bk, bs = attn.st_bufs()
            if P & 1:
                j = P - 1 - g0
                src_kv = self.v_last_kv_odd[L] if par == 1 else self.v_last_kv_even[L]
                src_sc = self.v_last_sc_odd[L] if par == 1 else self.v_last_sc_even[L]
                self.ops.copy_row_to_row0(src_kv, bk, j)
                self.ops.copy_row_to_row0(src_sc, bs, j)
                attn.st = (bk, bs)
            else:
                attn.st = None

    def _warm_traced_verify_ops(self):
        """Warm 100% of traced verify ops (`_run_va` short+long, `_mx_moe_out`, `_vb_row`, `_vpost`, `_vhead`)
        BEFORE `DecodeTrace` captures any trace on the mesh, so zero persistent device buffers are allocated post-trace."""
        if self._traced_ops_warmed:
            return
        m = self.m
        tr = getattr(m, "_trace", None)
        if tr is not None and tr.tid:
            return
        mx = getattr(m, "mx", None)
        sink_op = getattr(m, "sink_op", None)
        if mx is None or not getattr(mx, "ar_small", False) or sink_op is None or not hasattr(sink_op, "pre_ms"):
            return

        import gc
        from mesh import mm, rms_norm
        from rope_cache_op import fold_add_f32, sum8_unfold_bf16, untilize_head_1

        sv = self.S_VERIFY
        self._ensure_long_ctx_bufs()

        saved_hist = list(m.engram_host.hist)
        saved_st = {}
        for L in self.r2_full_layers:
            attn = m.layers[L].attn
            attn.adopt_state()
            saved_st[L] = attn.st is not None
            bk, bs = attn.st_bufs()
            ttnn.copy(bk, self.bk_save[L])
            ttnn.copy(bs, self.bs_save[L])
        self._sync_win_addrs()
        cap_pos = max(0, int(m.pos))
        self.ops.save_rings(self.win_addrs_dev, m.layers[0].attn.win, self.ring_snap_buf, cap_pos, sv)
        self._save_ckv_state(cap_pos, sv)

        self._stage_verify_inputs([0] * sv, cap_pos)
        m.engram_host.hist = list(saved_hist)
        lim_zero = ttnn.from_torch(
            torch.ones(1, 1, sv, 1, dtype=torch.float32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=self._rep,
        )
        ttnn.copy_host_to_device_tensor(lim_zero, self.v_lim[2])
        ttnn.copy_host_to_device_tensor(lim_zero, self.v_lim[1])

        r2_attn = m.layers[self.r2_full_layers[0]].attn if self.r2_full_layers else None
        r1_layers = [L for L in self.full_layers if m.layers[L].ratio == 1]
        r1_attn = m.layers[r1_layers[0]].attn if r1_layers else None
        w2_long = (8192 if r2_attn.nmax > 4096 else r2_attn.nmax) if r2_attn is not None else 512
        w1_long = (8192 if r1_attn.nmax > 4096 else r1_attn.nmax) if r1_attn is not None else 512

        use_tap = m.tap is not None and hasattr(m.tap, "run_multi")
        mx._suppress_pf = True
        try:
            if use_tap:
                m.tap._next_pred = None
                m.tap._armed_vpred = False
                m.tap._clear_pred()

            for L, layer in enumerate(m.layers):
                pars = (0, 1) if (layer.mode == "full" and layer.ratio == 2) else (0,)
                for par in pars:
                    self._run_va(L, par, True, True, 512, 512)
                    if use_tap:
                        _ = m.tap.read_multi(sv)
                if layer.mode is not None:
                    for par in pars:
                        self._run_va(L, par, False, False, w2_long, w1_long)
                        if use_tap:
                            _ = m.tap.read_multi(sv)

            if use_tap:
                m.tap._next_pred = None
                m.tap._armed_vpred = False
                m.tap._clear_pred()

            mx.route(0, [0, 1, 2, 3, 4, 5], [0.2, 0.2, 0.2, 0.2, 0.1, 0.1])
            _ = mx.moe(self.mx_x_r, self.mx_sh_r, 0)
            y_m = mx.run(self.mx_x_r)
            folded_m = fold_add_f32(y_m, self.mx_sh_r)
            ag_m = (
                ttnn.all_gather(folded_m, dim=1, output_tensor=self._ag_mx_moe)
                if self._ag_mx_moe is not None
                else ttnn.all_gather(folded_m, dim=1)
            )
            _ = sum8_unfold_bf16(ag_m)
            if self._ag_mx_moe is None:
                ttnn.deallocate(ag_m)
            del y_m, folded_m, ag_m

            self.ops.extract_row_160(self.v_h_buf, self.mx_x_r, 0)
            y_w = mx.run(self.mx_x_r)
            self.ops.pack_moe_f32_row(y_w, self.v_moe_fold32, 0, zero_first=True)
            self.ops.pack_moe_f32_row(y_w, self.v_moe_fold32, 1, zero_first=False)
            del y_w

            # Pre-initialize and warm `mx_expert_v6` persistent buffers BEFORE DecodeTrace captures!
            if self._mx_v6_enabled(mx) and hasattr(mx, "init_v6"):
                mx.init_v6()
                a0_w = [mx.slot_addr[i % len(mx.slot_addr)] for i in range(6)]
                cr_w = mx._ctrl_v6_stage
                cr_w.fill(0)
                cr_w[0] = 2
                cr_w[4:10] = a0_w
                cr_w[46:52] = a0_w
                mx._push_ctrl_v6(88)
                mx.run_v6(self.v_h_buf, self.v_moe_fold32)
                cr_w.fill(0)
                cr_w[0] = 1
                cr_w[4:10] = a0_w
                mx._push_ctrl_v6(46)
                mx.run_v6(self.v_h_buf, self.v_moe_fold32)
                mx._zero(mx.sync_v6_t, 64)

            if hasattr(sink_op, "post_only"):
                self._run_vpost(sink_op)
                self._run_vpost_xl(sink_op)

            drafter = getattr(m, "drafter", None)
            self._run_vhead(sink_op, drafter)

            # Pre-warm all s < sv traced post-verify generic_op shapes (`copy_pages`, `copy_row_to_row0`, `pack_mh`)
            # while 0 traces exist on device, so no program-cache device buffer is ever allocated post-capture.
            if sv in self.mh_verify_bufs:
                for s_c in range(1, sv):
                    if s_c in self.mh_verify_bufs:
                        self.ops.copy_pages(self.mh_verify_bufs[sv], self.mh_verify_bufs[s_c], 480)
                        if drafter is not None and hasattr(drafter, "ops"):
                            drafter.ops.pack_mh(self.mh_verify_bufs[s_c], drafter.mh_in)
                        _zero_dev_tensor(self.dev, self.mh_verify_bufs[s_c])
                if drafter is not None and hasattr(drafter, "ops"):
                    drafter.ops.pack_mh(self.mh_verify_bufs[sv], drafter.mh_in)
                    _zero_dev_tensor(self.dev, drafter.mh_in)
                _zero_dev_tensor(self.dev, self.mh_verify_bufs[sv])
            if self.r2_full_layers:
                L0_r2 = self.r2_full_layers[0]
                bk0, bs0 = m.layers[L0_r2].attn.st_bufs()
                self.ops.copy_row_to_row0(self.v_last_kv_even[L0_r2], bk0, 0)
                self.ops.copy_row_to_row0(self.v_last_sc_even[L0_r2], bs0, 0)
                self.ops.copy_row_to_row0(self.v_last_kv_odd[L0_r2], bk0, 0)
                self.ops.copy_row_to_row0(self.v_last_sc_odd[L0_r2], bs0, 0)
        finally:
            mx._suppress_pf = False

        self.ops.restore_rings(self.win_addrs_dev, m.layers[0].attn.win, self.ring_snap_buf, cap_pos, 0, sv)
        self._restore_ckv_state(cap_pos, 0, sv)
        for L in self.r2_full_layers:
            attn = m.layers[L].attn
            bk, bs = attn.st_bufs()
            ttnn.copy(self.bk_save[L], bk)
            ttnn.copy(self.bs_save[L], bs)
            attn.st = (bk, bs) if saved_st[L] else None
        gc.collect()
        ttnn.synchronize_device(self.dev)
        self._flush_eager_ags()
        self._traced_ops_warmed = True

    def _capture_va_traces(self, pos: int):
        m = self.m
        sv = self.S_VERIFY
        sig = self._verify_sig(pos)
        if self._va_tids and self._va_sig == sig:
            return
        self._release_va_traces()
        tr = getattr(m, "_trace", None)
        if not self._traced_ops_warmed and (tr is None or not tr.tid):
            self._warm_traced_verify_ops()
        elif not self._traced_ops_warmed:
            self._ensure_long_ctx_bufs()
        short2, short1, w2, w1, _, _ = sig

        # Snapshot exact live device + host state before trace capture so zero bytes change
        saved_hist = list(m.engram_host.hist)
        saved_st = {}
        for L in self.r2_full_layers:
            attn = m.layers[L].attn
            attn.adopt_state()
            saved_st[L] = attn.st is not None
            bk, bs = attn.st_bufs()
            ttnn.copy(bk, self.bk_save[L])
            ttnn.copy(bs, self.bs_save[L])
        self._sync_win_addrs()
        cap_pos = max(0, int(pos))
        self.ops.save_rings(self.win_addrs_dev, m.layers[0].attn.win, self.ring_snap_buf, cap_pos, sv)
        self._save_ckv_state(cap_pos, sv)

        self._stage_verify_inputs([0] * sv, cap_pos)
        m.engram_host.hist = list(saved_hist)
        use_tap = m.tap is not None and hasattr(m.tap, "run_multi")
        if use_tap:
            m.tap._next_pred = None
            m.tap._armed_vpred = False
            m.tap._clear_pred()

        if not self._traced_ops_warmed:
            for L, layer in enumerate(m.layers):
                pars = (0, 1) if (layer.mode == "full" and layer.ratio == 2) else (0,)
                for par in pars:
                    self._run_va(L, par, short2, short1, w2, w1)
                    if use_tap:
                        _ = m.tap.read_multi(sv)
            if use_tap:
                m.tap._next_pred = None
                m.tap._armed_vpred = False
                m.tap._clear_pred()
            ttnn.synchronize_device(self.dev)
        self._flush_eager_ags()

        self._capturing_trace = True
        self._cur_trace_ags = self._va_ag_keep
        try:
            for L, layer in enumerate(m.layers):
                pars = (0, 1) if (layer.mode == "full" and layer.ratio == 2) else (0,)
                for par in pars:
                    tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
                    self._run_va(L, par, short2, short1, w2, w1)
                    ttnn.end_trace_capture(self.dev, tid, cq_id=0)
                    self._va_tids[(L, par)] = tid
        finally:
            self._capturing_trace = False
            self._cur_trace_ags = None

        # Restore exact live device state
        self.ops.restore_rings(self.win_addrs_dev, m.layers[0].attn.win, self.ring_snap_buf, cap_pos, 0, sv)
        self._restore_ckv_state(cap_pos, 0, sv)
        for L in self.r2_full_layers:
            attn = m.layers[L].attn
            bk, bs = attn.st_bufs()
            ttnn.copy(self.bk_save[L], bk)
            ttnn.copy(self.bs_save[L], bs)
            attn.st = (bk, bs) if saved_st[L] else None
        ttnn.synchronize_device(self.dev)

        drafter = getattr(m, "drafter", None)
        if drafter is not None and hasattr(drafter, "capture_traces"):
            drafter.capture_traces()
        self._va_sig = sig

    def capture_mx_moe_trace(self):
        """Capture SpecDecoder's fused B-row/v6 traces, Post trace, Head trace, S=6 A-traces, and Drafter traces AFTER `DecodeTrace`."""
        mx = getattr(self.m, "mx", None)
        if mx is None or not getattr(mx, "ar_small", False):
            return
        tr = getattr(self.m, "_trace", None)
        if tr is not None and getattr(self.m, "glue", None) is not None and self.m.glue.ns and tr._lg_rm is None:
            from mesh import mm
            from rope_cache_op import untilize_head_1
            h_hd_w = self.m.glue.pre_norm(tr.x_in, tr.pre_in, self.m.head.norm, self.m.glue.h_head)[0]
            tr._lg_rm = untilize_head_1(self.dev, mm(h_hd_w, self.m.head.head))
            del h_hd_w
            ttnn.synchronize_device(self.dev)
        # If called at the top of DecodeTrace._capture_all BEFORE tr.tid is populated, warm all traced verify ops now
        # (while 0 traces exist on device!) and defer trace capture until AFTER DecodeTrace finishes its 84 traces!
        if tr is not None and not tr.tid:
            if not self._traced_ops_warmed:
                self.preallocate()
                self._warm_traced_verify_ops()
            return

        if not self._traced_ops_warmed and tr is None:
            self.preallocate()
            self._warm_traced_verify_ops()

        drafter = getattr(self.m, "drafter", None)
        need_b_cap = (
            self._mx_moe_tid is None
            or (self._mx_v6_enabled(mx) and getattr(mx, "_v6_tid", None) is None)
            or not self._vb_row_tids
            or not self._vpost_layer_tids
            or self._vhead_tid is None
        )
        if need_b_cap and self._spec_trace_guard is not None:
            try:
                ttnn.deallocate(self._spec_trace_guard)
            except Exception:
                pass
            self._spec_trace_guard = None
        from rope_cache_op import fold_add_f32, sum8_unfold_bf16, untilize_head_1
        from mesh import mm, rms_norm
        mx._suppress_pf = True
        try:
            if self._mx_moe_tid is None:
                if not self._traced_ops_warmed:
                    mx.route(0, [0, 1, 2, 3, 4, 5], [0.2, 0.2, 0.2, 0.2, 0.1, 0.1])
                    _ = mx.moe(self.mx_x_r, self.mx_sh_r, 0)
                    ttnn.synchronize_device(self.dev)
                self._capturing_trace = True
                self._cur_trace_ags = self._b_ag_keep
                try:
                    tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
                    y = mx.run(self.mx_x_r)
                    folded = fold_add_f32(y, self.mx_sh_r)
                    ag_m = (
                        ttnn.all_gather(folded, dim=1, output_tensor=self._ag_mx_moe)
                        if self._ag_mx_moe is not None
                        else ttnn.all_gather(folded, dim=1)
                    )
                    self._mx_moe_out = sum8_unfold_bf16(ag_m)
                    if self._ag_mx_moe is None:
                        self._keep_or_free_ag(ag_m)
                    ttnn.end_trace_capture(self.dev, tid, cq_id=0)
                finally:
                    self._capturing_trace = False
                    self._cur_trace_ags = None
                del y, folded, ag_m
                self._mx_moe_tid = tid

            if self._mx_v6_enabled(mx) and getattr(mx, "_v6_tid", None) is None:
                self._capture_v6_tid(mx)

            if not self._vb_row_tids:
                if not self._traced_ops_warmed:
                    self.ops.extract_row_160(self.v_h_buf, self.mx_x_r, 0)
                    y_w = mx.run(self.mx_x_r)
                    self.ops.pack_moe_f32_row(y_w, self.v_moe_fold32, 0, zero_first=True)
                    self.ops.pack_moe_f32_row(y_w, self.v_moe_fold32, 1, zero_first=False)
                    del y_w
                    ttnn.synchronize_device(self.dev)
                for r in range(self.S_VERIFY):
                    tid_r = ttnn.begin_trace_capture(self.dev, cq_id=0)
                    self.ops.extract_row_160(self.v_h_buf, self.mx_x_r, r)
                    y_r = mx.run(self.mx_x_r)
                    self.ops.pack_moe_f32_row(y_r, self.v_moe_fold32, r, zero_first=(r == 0))
                    ttnn.end_trace_capture(self.dev, tid_r, cq_id=0)
                    del y_r
                    self._vb_row_tids[r] = tid_r

            sink_op = getattr(self.m, "sink_op", None)
            if sink_op is not None and hasattr(sink_op, "post_only") and not self._vpost_layer_tids:
                if not self._traced_ops_warmed:
                    self._run_vpost(sink_op)
                    self._run_vpost_xl(sink_op)
                    ttnn.synchronize_device(self.dev)
                n_layers = len(self.m.layers)
                engram_set = self.m.engram
                self._capturing_trace = True
                self._cur_trace_ags = self._b_ag_keep
                try:
                    for L in range(n_layers):
                        use_xl = (L + 1) < n_layers and (L + 1) not in engram_set
                        ag_l = self._ag_vpost[L] if L < len(self._ag_vpost) else None
                        tid_l = ttnn.begin_trace_capture(self.dev, cq_id=0)
                        if use_xl:
                            self._run_vpost_xl(sink_op, ag_buf=ag_l)
                        else:
                            self._run_vpost(sink_op, ag_buf=ag_l)
                        ttnn.end_trace_capture(self.dev, tid_l, cq_id=0)
                        self._vpost_layer_tids.append(tid_l)
                        if use_xl:
                            self._vpost_xl_tids.append(tid_l)
                        else:
                            self._vpost_tids.append(tid_l)
                finally:
                    self._capturing_trace = False
                    self._cur_trace_ags = None
                self._vpost_tid = self._vpost_tids[0] if self._vpost_tids else self._vpost_layer_tids[-1]
                self._vpost_xl_tid = self._vpost_xl_tids[0] if self._vpost_xl_tids else self._vpost_tid

            if sink_op is not None and hasattr(sink_op, "pre_ms") and self._vhead_tid is None:
                if not self._traced_ops_warmed:
                    self._run_vhead(sink_op, drafter)
                    ttnn.synchronize_device(self.dev)
                tid_h = ttnn.begin_trace_capture(self.dev, cq_id=0)
                self._run_vhead(sink_op, drafter)
                ttnn.end_trace_capture(self.dev, tid_h, cq_id=0)
                self._vhead_tid = tid_h
        finally:
            mx._suppress_pf = False

        if self._can_use_traced_verify(max(0, int(self.m.pos)), self.S_VERIFY, None):
            self._capture_va_traces(max(0, int(self.m.pos)))

        if drafter is not None and hasattr(drafter, "capture_traces"):
            drafter.capture_traces()

    def _mx_verify_moe(self, x, layer_moe, L, idx, wt, prof=None):
        """Zero-slice, 8x8-grid-safe, trace-accelerated multi-token MX MoE verify (`s <= 8`)."""
        mx = self.m.mx
        s = int(x.shape[2])
        if mx.pf is not None and mx.pf.sync:
            while not mx.pf.q.empty():
                mx.pf.step()
            for seq_k in list(mx.pf.pending):
                mx.pf.wait(mx.pf.pending.pop(seq_k), set())
        out_s = mx.__dict__.setdefault("_verify_out_bufs", {})[s]
        idx_l = idx.tolist()
        wt_l = wt.tolist() if hasattr(wt, "tolist") else wt
        used = [(int(L), int(e)) for e in sorted({int(v) for row in idx_l for v in row})]
        mx._suppress_pf = True
        try:
            if (
                self.m.traced
                and self._mx_moe_tid is None
                and self._warmed_ops
                and getattr(self.m, "_trace", None) is not None
                and self.m._trace.tid
            ):
                self.capture_mx_moe_trace()
            if prof is not None:
                ttnn.synchronize_device(self.dev)
                t0 = time.perf_counter()
                m0 = mx.misses
            addr_map = dict(zip(used, mx._ensure(used)))
            if prof is not None:
                ttnn.synchronize_device(self.dev)
                prof["moe ensure"] += time.perf_counter() - t0
                prof["misses"] += mx.misses - m0
                prof["unique"] += len(used)
            sh_all = layer_moe.shared(x)
            for r in range(s):
                if s == 1:
                    ttnn.copy(x, self.mx_x_r)
                    ttnn.copy(sh_all, self.mx_sh_r)
                else:
                    self.ops.extract_row_160(x, self.mx_x_r, r)
                    self.ops.extract_row_160(sh_all, self.mx_sh_r, r)
                self._route_row(mx, L, idx_l[r], wt_l[r], addr_map)
                if self._mx_moe_tid is not None:
                    ttnn.execute_trace(self.dev, self._mx_moe_tid, cq_id=0, blocking=False)
                    out_r = self._mx_moe_out
                else:
                    out_r = mx.moe(self.mx_x_r, self.mx_sh_r, L)
                self.ops.insert_row_160(out_r, out_s, r, zero_first=(r == 0))
            ttnn.deallocate(sh_all)
        finally:
            mx._suppress_pf = False
        return out_s

    def _sync_win_addrs(self):
        addrs = tuple(int(l.attn.win.buffer_address()) for l in self.m.layers)
        if addrs == self._win_sig:
            return
        self._win_u16.zero_()
        for L, a in enumerate(addrs):
            self._win_u16[L * 3 + 0] = 0x4000 | (a & 0x7FF)
            self._win_u16[L * 3 + 1] = 0x4000 | ((a >> 11) & 0x7FF)
            self._win_u16[L * 3 + 2] = 0x4000 | ((a >> 22) & 0x3FF)
        for v in self._win_views:
            v.copy_(self._win_u16)
        ttnn.copy_host_to_device_tensor(self._win_host, self.win_addrs_dev)
        self._win_sig = addrs

    def _ensure_long_ctx_bufs(self):
        from attn import H, NEG, PAD_SOFTMAX
        from mesh import shard
        from rope_cache_op import _fold_buf, _idx_sc_buf, p32_multi_buf
        sv = self.S_VERIFY
        max_kt = self._smfast_max_kt()
        p32_on = os.environ.get("MK_ATTN_P32", "0") == "1"
        if p32_on and self._use_smfast():
            k_tail = sv if self._use_concat_keys() else 32
            p32_multi_buf(self.dev, sv, 128 + k_tail)
            p32_multi_buf(self.dev, sv, 128 + 512 + k_tail)
            if self._use_mqa64():
                self._p32_rows64_buf(128 + k_tail)
                self._p32_rows64_buf(128 + 512 + k_tail)
        for L in self.full_layers:
            attn = self.m.layers[L].attn
            r = attn.ratio
            if attn.nmax <= 4096:
                w_set = {attn.nmax}
            elif attn.nmax <= 32768:
                w_set = {8192, attn.nmax}
            else:
                w_set = {8192, 32768, attn.nmax}
            for w_c in sorted(w_set):
                if (r, w_c) not in self.v_mask_multi:
                    self.v_mask_multi[(r, w_c)] = to_dev(self.dev, torch.zeros(1, 1, sv, w_c))
                if self._use_concat_keys() and w_c <= 8192 and w_c not in self.v_keys_buf:
                    self.v_keys_buf[w_c] = to_dev(self.dev, torch.zeros(1, 1, 128 + w_c + sv, 512))
                _idx_sc_buf(self.dev, sv, w_c)
                nt = w_c // 32
                fc = -(-(sv * nt) // 32)
                _fold_buf(self.dev, (1, 1, 32, fc * 32), ttnn.bfloat16)
                _fold_buf(self.dev, (1, 1, sv, w_c), ttnn.bfloat16)
                n_idx_slots = min(4, max(1, len(self._idx_ag_slot)))
                for sl_i in range(n_idx_slots):
                    if (sl_i, fc) not in self._ag_idx:
                        self._ag_idx[(sl_i, fc)] = to_dev(self.dev, torch.zeros(1, 8, 32, fc * 32))
                if p32_on and self._use_smfast() and (5 + (int(w_c) // 32) <= max_kt):
                    k_tail_w = sv if (self._use_concat_keys() and w_c in self.v_keys_buf) else 32
                    p32_multi_buf(self.dev, sv, 128 + w_c + k_tail_w)
                    if self._use_mqa64():
                        self._p32_rows64_buf(128 + w_c + k_tail_w)
        for L, layer in enumerate(self.m.layers):
            attn = layer.attn
            if layer.mode is None:
                k_widths = (128 + sv,)
            else:
                src_attn = self.m.layers[self.csa_src_layer[L]].attn
                if src_attn.nmax <= 4096:
                    w_set = {src_attn.nmax}
                elif src_attn.nmax <= 32768:
                    w_set = {8192, src_attn.nmax}
                else:
                    w_set = {8192, 32768, src_attn.nmax}
                k_widths = (128 + 512 + sv, *(128 + w_c + sv for w_c in sorted(w_set)))
            for k_w in k_widths:
                if self._use_smfast() and (5 + ((k_w - 128 - sv) // 32) <= max_kt):
                    continue
                pad = (-(k_w + 1)) % 256
                if pad and PAD_SOFTMAX:
                    key = (sv, pad)
                    if key not in attn._pad1:
                        col = torch.cat(
                            [
                                attn.sink.view(1, H, 1, 1).expand(1, H, sv, 1),
                                torch.full((1, H, sv, pad), NEG),
                            ],
                            dim=3,
                        ).contiguous()
                        attn._pad1[key] = to_dev(self.dev, col, shard(self.dev, 1))
                else:
                    skey = ("sink", sv)
                    if skey not in attn._pad1:
                        attn._pad1[skey] = attn._sink_col(sv)

    def preallocate(self):
        """Pre-allocate all lazy persistent device buffers used by `verify(s=1..8)` BEFORE `DecodeTrace` capture."""
        from rope_cache_op import _dev_bufs, _fa6_buf, _hc_s4_buf, _pool_buf, _swi_buf
        try:
            from rope_cache_op import _qkv_bufs
        except ImportError:
            _qkv_bufs = None
        q_loras = {
            int(l.attn.q_lora)
            for l in self.m.layers
            if getattr(l.attn, "qkv_fused", False) and int(getattr(l.attn, "q_lora", 0)) <= 2048
        }
        for s in range(1, self.MAX_VERIFY_S + 1):
            _dev_bufs(self.dev, s)
            _hc_s4_buf(self.dev, s)
            _swi_buf(self.dev, s)
            if _qkv_bufs is not None:
                for ql in sorted(q_loras):
                    _qkv_bufs(self.dev, s, ql)
        for n_p in (1, 2, 3, 4):
            _pool_buf(self.dev, n_p)
        _fa6_buf(self.dev)
        if self._use_p32():
            sv = self.S_VERIFY
            p32_widths = {128 + sv, 128 + 512 + sv}
            for L in self.full_layers:
                nm = int(self.m.layers[L].attn.nmax)
                for w_c in (4096, 8192, 32768, nm):
                    if w_c <= nm and (5 + (w_c // 32) <= self._smfast_max_kt()):
                        p32_widths.add(128 + w_c + sv)
            for kw in sorted(p32_widths):
                _zero_dev_tensor(self.dev, self._p32_rows64_buf(kw))
            from rope_cache_op import p32_buf
            for kp in (128, 640):
                _zero_dev_tensor(self.dev, p32_buf(self.dev, kp))

        for L in self.full_layers:
            if L not in self.ckv_snap:
                self.ckv_snap[L] = to_dev(self.dev, torch.zeros(1, 1, 8, 512))
                self.ik_snap[L] = to_dev(self.dev, torch.zeros(1, 1, 8, 128))
        for L in self.r2_full_layers:
            if L not in self.bk_save:
                self.bk_save[L] = to_dev(self.dev, torch.zeros(1, 1, 1, 512))
                self.bs_save[L] = to_dev(self.dev, torch.zeros(1, 1, 1, 512))

        if not self._ag_attn:
            sv = self.S_VERIFY
            for L, l in enumerate(self.m.layers):
                if getattr(l.attn, "qkv_fused", False) and int(getattr(l.attn, "q_lora", 0)) <= 2048:
                    self._ag_qkv[L] = to_dev(self.dev, torch.zeros(1, 1, sv, int(l.attn.w["wq_a"].shape[3]) * 8))
                self._ag_attn.append(to_dev(self.dev, torch.zeros(1, 8, 32, 1024)))
                self._ag_vpost.append(to_dev(self.dev, torch.zeros(1, 8, 32, 1024, dtype=torch.float32), dtype=ttnn.float32))
            self._ag_mx_moe = to_dev(self.dev, torch.zeros(1, 8, 32, 160, dtype=torch.float32), dtype=ttnn.float32)
        self._ensure_long_ctx_bufs()

        sink_op = getattr(self.m, "sink_op", None)
        if sink_op is not None and hasattr(sink_op, "_get_s_bufs"):
            for s in range(1, self.MAX_VERIFY_S + 1):
                sbufs = sink_op._get_s_bufs(s)
                for pair in sbufs["mix"]:
                    for t in pair:
                        _zero_dev_tensor(self.dev, t)
                for k_b in ("h_pre", "x_mid", "x_post"):
                    _zero_dev_tensor(self.dev, sbufs[k_b])
                if hasattr(sink_op, "_out"):
                    _zero_dev_tensor(self.dev, sink_op._out(s))

        slot_cat = getattr(self.m, "slot_cat", None)
        if slot_cat is not None and hasattr(slot_cat, "h_sh_bufs"):
            for s in range(1, self.MAX_VERIFY_S + 1):
                if s in slot_cat.h_sh_bufs:
                    _zero_dev_tensor(self.dev, slot_cat.h_sh_bufs[s])

        mx = getattr(self.m, "mx", None)
        if mx is not None:
            if self._mx_v6_enabled(mx) and hasattr(mx, "init_v6") and getattr(mx, "ctrl_d", None) is not None:
                mx.init_v6()
            from rope_cache_op import _fold_buf
            _fold_buf(self.dev, (1, 1, 32, DIM // 32), ttnn.float32)
            _fold_buf(self.dev, (1, 1, 1, DIM), ttnn.bfloat16)
            vbufs = mx.__dict__.setdefault("_verify_out_bufs", {})
            for s in range(1, self.MAX_VERIFY_S + 1):
                if s not in vbufs:
                    vbufs[s] = ttnn.from_torch(
                        torch.zeros(1, 1, s, DIM, dtype=torch.bfloat16),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=self.dev,
                        mesh_mapper=mx._rep,
                    )
            mx.verify_moe = self._mx_verify_moe

        for l in self.m.layers:
            if l.mode == "full":
                if l.ratio == 2:
                    l.attn.st_bufs()
                if not hasattr(l.attn, "ckv_512"):
                    cbufs = l.attn.__dict__.setdefault("_ckv_bufs", {})
                    for ckv_w in (64, 128, 192, 256, 320, 384, 448, 512):
                        if ckv_w <= l.attn.nmax and ckv_w not in cbufs:
                            cbufs[ckv_w] = to_dev(self.dev, torch.zeros(1, 1, ckv_w, 512))

        shared = getattr(self.m, "shared", None)
        if shared is not None:
            for l in self.m.layers:
                if l.mode == "full":
                    r = l.attn.ratio
                    if r not in shared.mask_bufs:
                        shared.mask_bufs[r] = to_dev(self.dev, torch.zeros(1, 1, 1, l.attn.nmax))
                    if r not in shared.ckv_sel_bufs:
                        shared.ckv_sel_bufs[r] = to_dev(self.dev, torch.zeros(1, 1, 512, 512))

        self._ensure_long_ctx_bufs()
        self._sync_win_addrs()

    def _sync_short_ckv(self, pos: int, s: int):
        """Ensure CSA short-context slabs reflect every prior prefill and `s=1` step (no-op when `ckv_512` is present)."""
        for l in self.m.layers:
            if l.mode == "full":
                if hasattr(l.attn, "ckv_512"):
                    return
                r = l.attn.ratio
                n_c = (pos + s) // r
                if n_c <= 512:
                    ckv_w = min(l.attn.nmax, max(64, -(-max(n_c, 1) // 64) * 64))
                    cbufs = l.attn.__dict__.setdefault("_ckv_bufs", {})
                    buf = cbufs.get(ckv_w)
                    if buf is None:
                        buf = cbufs[ckv_w] = to_dev(self.dev, torch.zeros(1, 1, ckv_w, 512))
                    if ckv_w == l.attn.nmax:
                        ttnn.copy(l.attn.ckv, buf)
                    else:
                        self.ops.copy_pages(l.attn.ckv, buf, (ckv_w // 32) * 16)

    def _capture_v6_tid(self, mx):
        if not self._traced_ops_warmed:
            return mx.capture_v6_trace(self.v_h_buf, self.v_moe_fold32)
        mx.init_v6()
        a0 = [mx.slot_addr[i % len(mx.slot_addr)] for i in range(6)]
        cr = mx._ctrl_v6_stage
        cr.fill(0)
        cr[0] = 1
        cr[4:10] = a0
        mx._push_ctrl_v6(46)
        ttnn.synchronize_device(self.dev)
        mx._zero(mx.sync_v6_t, 64)
        ttnn.synchronize_device(self.dev)
        tid_v6 = ttnn.begin_trace_capture(self.dev, cq_id=0)
        mx.run_v6(self.v_h_buf, self.v_moe_fold32)
        ttnn.end_trace_capture(self.dev, tid_v6, cq_id=0)
        ttnn.synchronize_device(self.dev)
        mx._zero(mx.sync_v6_t, 64)
        ttnn.synchronize_device(self.dev)
        mx._v6_tid = tid_v6
        return tid_v6

    def _verify_traced(self, tokens, pos: int):
        """Zero-allocation Fixed-Bucket `S_VERIFY=6` traced multi-token verification (`s = 1..6`)."""
        m = self.m
        s = len(tokens)
        sv = self.S_VERIFY
        if not self._vb_row_tids or not self._vpost_layer_tids or self._vhead_tid is None:
            self.capture_mx_moe_trace()
        if not self._va_tids or self._va_sig != self._verify_sig(pos):
            self._capture_va_traces(pos)

        mx = m.mx
        use_v6 = self._mx_v6_enabled(mx)
        if use_v6 and getattr(mx, "_v6_tid", None) is None:
            mx._suppress_pf = True
            try:
                self._capture_v6_tid(mx)
            finally:
                mx._suppress_pf = False
        if mx.pf is not None and mx.pf.sync:
            while not mx.pf.q.empty():
                mx.pf.step()
            for seq_k in list(mx.pf.pending):
                mx.pf.wait(mx.pf.pending.pop(seq_k), set())

        for L in self.r2_full_layers:
            m.layers[L].attn.adopt_state()

        eg_hid = None
        if m.engram:
            eg_hid = self._hash_engram_safe(tokens, pos)
            self._madvise_engram_all(eg_hid)

        self._sync_win_addrs()
        self.ops.save_rings(self.win_addrs_dev, m.layers[0].attn.win, self.ring_snap_buf, pos, sv)
        self._save_ckv_state(pos, sv)
        self._stage_verify_inputs(tokens, pos, defer_engram=True, pre_hid=eg_hid)

        par = pos & 1
        use_tap = m.tap is not None and hasattr(m.tap, "run_multi")
        use_v6_trace = use_v6 and getattr(mx, "_v6_tid", None) is not None
        use_c_v6 = (
            use_tap
            and use_v6_trace
            and self._route_lib is not None
            and self._ensure_v6_view_ptrs(mx)
        )
        if use_c_v6:
            from mx_moe import MxExperts
            self._sync_addr_tab(mx, force=True)
            fn_try_pack = self._route_lib.spec_route_try_pack_v6
            fn_pack_addrs = self._route_lib.spec_pack_v6_with_addrs
            bias_ptrs = self._bias_ptrs
            addr_row_ptrs = self._addr_row_ptrs
            v6_slot_ptrs = self._v6_slot_ptrs
            v6_n_views = self._v6_n_views
            v6_hosts = mx._ctrl_v6_hosts
            v6_ring_mask = len(v6_hosts) - 1
            ctrl_v6_d = mx.ctrl_v6_d
            v6_tid = mx._v6_tid
            key_tab = self._mx_key_tab
            lru_move = mx.lru.move_to_end
            c_used_e = self._c_used_e
            c_n_u = self._c_n_u
            c_addrs = self._c_addrs
            c_used_e_ref = self._c_used_e_ref
            c_n_u_ref = self._c_n_u_ref
            c_w_groups_ref = self._c_w_groups_ref
            c_addrs_ref = self._c_addrs_ref
            mtap = getattr(m.tap, "_mtap", m.tap)
            can_direct_tap = not getattr(m.tap, "vpred_active", False) and m.tap._next_pred is None
            tap_sock_read = mtap.sock_m.read_tensor
            tap_buf_m = mtap.buf_m
            tap_buf_ptr = int(tap_buf_m.data_ptr())
            can_fast_hit_base = mx.pf is None and getattr(mx._ensure, "__func__", None) is MxExperts._ensure

        dev = self.dev
        exec_trace = ttnn.execute_trace
        copy_h2d = ttnn.copy_host_to_device_tensor
        perf = time.perf_counter
        va_tids = self._va_tids
        vpost_layer_tids = self._vpost_layer_tids
        engram_set = m.engram

        mx._suppress_pf = True
        try:
            for L, layer in enumerate(m.layers):
                m.where = f"verify(traced) pos={pos} s={s} L{L}"
                key = (L, par if (layer.mode == "full" and layer.ratio == 2) else 0)
                exec_trace(dev, va_tids[key], cq_id=0, blocking=False)

                if eg_hid is not None:
                    if L == 0 and 1 in engram_set:
                        self._stage_engram_one(1, s, eg_hid)
                    elif L == 1:
                        for L_eg in engram_set:
                            if L_eg > 1:
                                self._stage_engram_one(L_eg, s, eg_hid)

                if use_c_v6:
                    if can_direct_tap:
                        tap_sock_read(tap_buf_m)
                        raw_ptr = tap_buf_ptr
                    else:
                        raw_t = m.tap.read_multi(s).contiguous()
                        raw_ptr = int(raw_t.data_ptr())
                    slot = mx._ctrl_v6_idx & v6_ring_mask
                    slot_vp = v6_slot_ptrs[slot]
                    allow_hit = can_fast_hit_base and mx._vpred_ev is None and m.tap._next_pred is None
                    ng = fn_try_pack(
                        raw_ptr,
                        bias_ptrs[L],
                        s,
                        addr_row_ptrs[L] if allow_hit else 0,
                        slot_vp,
                        v6_n_views,
                        c_used_e_ref,
                        c_n_u_ref,
                        c_w_groups_ref,
                    )
                    nu = c_n_u.value
                    row_keys = key_tab[L]
                    if ng > 0:
                        mx.hits += nu
                        mx.seq += 1
                        need = set()
                        for i_u in range(nu):
                            k_u = row_keys[c_used_e[i_u]]
                            lru_move(k_u)
                            need.add(k_u)
                        mx._pin_hist.append(need)
                        mx.pinned = need if len(mx._pin_hist) == 1 else set().union(*mx._pin_hist)
                    else:
                        used = [row_keys[c_used_e[i_u]] for i_u in range(nu)]
                        addrs = mx._ensure(used)
                        self._sync_addr_tab(mx, force=True)
                        for i_u in range(nu):
                            c_addrs[i_u] = addrs[i_u]
                        ng = fn_pack_addrs(nu, c_addrs_ref, c_w_groups_ref, slot_vp, v6_n_views)
                    mx._ctrl_v6_idx = (slot + 1) & 0x7FFFFFFF
                    t_c0 = perf()
                    copy_h2d(v6_hosts[slot], ctrl_v6_d)
                    mx.t_ctrl += perf() - t_c0
                    exec_trace(dev, v6_tid, cq_id=0, blocking=False)
                    self._n_v6_groups += ng
                    self._n_v6_layers += 1
                else:
                    if use_tap:
                        idx, wt, _ = layer.moe.pick_scores(m.tap.read_multi(s))
                    else:
                        sc_h = ttnn.from_device(self.v_sc_buf)
                        idx, wt, _ = layer.moe.pick_from_host(sc_h)
                        idx, wt = idx[:s], wt[:s]

                    idx_l = idx.tolist()
                    wt_l = wt.tolist() if hasattr(wt, "tolist") else wt
                    used = [(int(L), int(e)) for e in sorted({int(v) for row in idx_l for v in row})]
                    addr_map = dict(zip(used, mx._ensure(used)))
                    if use_v6_trace:
                        ng = mx.exec_v6_groups(L, idx_l, wt_l, addr_map, self.v_h_buf, self.v_moe_fold32)
                        self._n_v6_groups += int(ng)
                        self._n_v6_layers += 1
                    else:
                        for r in range(s):
                            self._route_row(mx, L, idx_l[r], wt_l[r], addr_map)
                            exec_trace(dev, self._vb_row_tids[r], cq_id=0, blocking=False)

                exec_trace(dev, vpost_layer_tids[L], cq_id=0, blocking=False)

            exec_trace(dev, self._vhead_tid, cq_id=0, blocking=False)
        finally:
            mx._suppress_pf = False

        defer_tail = bool(self._defer_tail_restore)
        if not defer_tail:
            # If s < 6, immediately restore dummy tail rows s..5 so device state at return is exact `pos + s`!
            if s < sv:
                self.ops.restore_rings(self.win_addrs_dev, m.layers[0].attn.win, self.ring_snap_buf, pos, s, sv)
                self._restore_ckv_state(pos, s, sv)
            self._set_traced_pair_state(pos, pos + s)

        parts = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(ttnn.from_device(self._v_lg_rm))]
        out = torch.cat(parts, dim=-1)[0, 0][:s]

        m.pos = pos + s
        m.ids += list(tokens)

        drafter = getattr(m, "drafter", None)
        if drafter is not None and hasattr(drafter, "ops") and len(m.spark_targets) == 3:
            if defer_tail:
                mh_out = self.mh_verify_bufs[sv]
            else:
                mh_out = self.mh_verify_bufs[s]
                if s != sv:
                    self.ops.copy_pages(self.mh_verify_bufs[sv], mh_out, 480)
        elif m.spark_targets:
            mh_out = ttnn.concat([self.v_mh_parts[i][:, :, :s, :] for i in range(len(m.spark_targets))], dim=3)
        else:
            mh_out = None

        tag = "traced_deferred" if defer_tail else "traced"
        return out, mh_out, (pos, s, (tag, sv))

    def verify(self, tokens):
        """Multi-token verification pass (`s = len(tokens)`) with Fixed-Bucket `S=6` trace acceleration."""
        m = self.m
        s, pos = len(tokens), m.pos
        if s <= 0:
            raise ValueError("verify requires at least 1 token")
        prof = getattr(m, "vprof", None)
        if self._can_use_traced_verify(pos, s, prof):
            return self._verify_traced(tokens, pos)

        self._sync_short_ckv(pos, s)
        x, pre = m._embed(tokens), m._pre0(s)
        hid = self._hash_engram_safe(tokens, pos)
        ctxm = MultiCtx(
            m.dev,
            pos,
            s,
            m.layers[0].attn.angles,
            m.layers[2].attn.angles,
            m.layers[2].attn.nmax,
            m.layers[20].attn.nmax,
        )
        if s <= self.MAX_VERIFY_S:
            self._sync_win_addrs()
            self.ops.save_rings(self.win_addrs_dev, m.layers[0].attn.win, self.ring_snap_buf, pos, s)
            self._save_ckv_state(pos, s)
            rings = self.ring_snap_buf
        else:
            if pos + s > 128:
                for l, snap in zip(m.layers, m._ring_snaps):
                    ttnn.copy(l.attn.win, snap)
            rings = m._ring_snaps

        mh_parts = []
        mx = getattr(m, "mx", None)
        for L, layer in enumerate(m.layers):
            if L in m.engram:
                x = m.engram[L].forward(x, m.engram_host.rows(L, hid[:, (1, 14).index(L)]))
            m.where = f"verify pos={pos} s={s} L{L}"
            x, pre, mh = layer.decode_multi(
                x,
                pre,
                pos,
                m.shared,
                m.store.get,
                ctxm,
                m.pools.get(m.store.fmt(L)),
                want_mh=(L in m.spark_targets),
                prof=prof,
                mx=mx,
            )
            if mh is not None:
                mh_parts.append(mh)

        if prof is not None:
            ttnn.synchronize_device(m.dev)
            t0 = time.perf_counter()
        out = m.head.logits(x, pre, last_only=False)
        if prof is not None:
            prof["head"] += time.perf_counter() - t0

        m.pos = pos + s
        m.ids += list(tokens)

        drafter = getattr(m, "drafter", None)
        if len(mh_parts) == 3 and s <= self.MAX_VERIFY_S and drafter is not None and hasattr(drafter, "ops"):
            mh_out = self.mh_verify_bufs[s]
            drafter.ops.pack_mh(mh_parts[0], mh_out, mh_parts[1], mh_parts[2])
            for mp in mh_parts:
                try:
                    ttnn.deallocate(mp)
                except Exception:
                    pass
        elif mh_parts:
            mh_out = ttnn.concat(mh_parts, dim=3)
        else:
            mh_out = None

        return out, mh_out, (pos, s, rings)

    def rollback(self, handle, accepted: int):
        """Restore rejected KV ring rows, compressed KV/index-key rows, CSA ratio-2 pair state, and host histories."""
        m = self.m
        pos, s, rings = handle
        accepted = int(accepted)
        P = pos + accepted

        if isinstance(rings, tuple) and len(rings) == 2 and rings[0] in ("traced", "traced_deferred"):
            deferred = rings[0] == "traced_deferred"
            sv_cap = int(rings[1])
            if accepted < sv_cap:
                self._sync_win_addrs()
                self.ops.restore_rings(
                    self.win_addrs_dev, m.layers[0].attn.win, self.ring_snap_buf, pos, accepted, sv_cap
                )
                self._restore_ckv_state(pos, accepted, sv_cap)
            if accepted < s or deferred:
                self._set_traced_pair_state(pos, P)
            if accepted < s:
                drop = s - accepted
                m.ids = m.ids[:-drop]
                m.engram_host.hist = m.engram_host.hist[:-drop]
            if getattr(m, "_trace", None) is not None:
                m._trace._ctx_ready = None
                if getattr(m._trace, "ctx", None) is not None:
                    m._trace.ctx.pos = None
            m.pos = P
            return

        if accepted < s:
            if s <= self.MAX_VERIFY_S and rings is self.ring_snap_buf:
                self._sync_win_addrs()
                self.ops.restore_rings(self.win_addrs_dev, m.layers[0].attn.win, self.ring_snap_buf, pos, accepted, s)
                self._restore_ckv_state(pos, accepted, s)
            elif pos + s > 128:
                rej = torch.zeros(1, 1, 128, 1)
                for i in range(accepted, s):
                    rej[0, 0, (pos + i) % 128, 0] = 1.0
                rej_d, keep_d = to_dev(m.dev, rej), to_dev(m.dev, 1.0 - rej)
                for l, saved in zip(m.layers, rings):
                    ttnn.copy(ttnn.add(ttnn.mul(l.attn.win, keep_d), ttnn.mul(saved, rej_d)), l.attn.win)
            drop = s - accepted
            m.ids = m.ids[:-drop]
            m.engram_host.hist = m.engram_host.hist[:-drop]

        for l in m.layers:
            if l.mode == "full" and l.ratio == 2:
                attn = l.attn
                if attn.last_rows is not None:
                    kv, sc, g0 = attn.last_rows
                    bk, bs = attn.st_bufs()
                    if P % 2:
                        j = P - 1 - g0
                        self.ops.copy_row_to_row0(kv, bk, j)
                        self.ops.copy_row_to_row0(sc, bs, j)
                        attn.st = (bk, bs)
                    else:
                        attn.st = None
                    attn.last_rows = None
                    for tmp in (kv, sc):
                        try:
                            ttnn.deallocate(tmp)
                        except Exception:
                            pass

        if getattr(m.shared, "mask_multi", None) is not None:
            try:
                ttnn.deallocate(m.shared.mask_multi)
            except Exception:
                pass
            m.shared.mask_multi = None

        if getattr(m, "_trace", None) is not None:
            m._trace._ctx_ready = None
            if getattr(m._trace, "ctx", None) is not None:
                m._trace.ctx.pos = None
        m.pos = P

    def spec_warm(self, k: int = BLOCK):
        """Compile all `verify` / `rollback` / `drafter` kernels and allocate all persistent op state BEFORE trace capture."""
        m = self.m
        m._spec_warmed = True
        self.preallocate()
        self.release_mx_moe_trace()
        if getattr(m, "_trace", None) is not None and m._trace.tid:
            m._trace.release()
            m._trace = None
        if m.drafter is not None:
            m.drafter.release_traces()

        # Warm verify + rollback across adaptive-k widths at current parity (restoring exact state on every pass)
        widths = sorted({2, max(2, int(k) + 1)}) if self._warmed_ops else list(range(2, int(k) + 2))
        self._in_spec_warm = True
        try:
            for s_w in widths:
                _, _, handle = self.verify([0] * s_w)
                self.rollback(handle, 0)
        finally:
            self._in_spec_warm = False
        self._warm_traced_verify_ops()
        self._warmed_ops = True

    def iter_generate_spec(
        self,
        first_logits,
        n: int,
        k: int | None = None,
        eos_ids=(),
        eos_id=None,
        conf_tau: float | None = None,
        is_cancelled=None,
        on_step=None,
        stats_out: dict | None = None,
    ):
        """Live per-step Pure-TT speculative token generator with exact partial-batch rollback.

        Yields verified `int` token IDs immediately as each step completes (zero buffering).
        Invariant on ANY exit (normal completion, `max_tokens`, `eos_ids`, `is_cancelled()`, or caller
        `break`/`.close()` mid-verify-batch): for `n_emitted >= 1`, `model.pos == base_pos + n_emitted - 1`
        (`emitted[:-1]` fed in `model` & `drafter`, `emitted[-1]` unfed). When holding a named generator
        reference and breaking early, wrap with `contextlib.closing(...)` so `finally` flushes immediately.
        """
        m = self.m
        assert m.drafter is not None, "enable_dspark() must be called before iter_generate_spec()"
        n = int(n)
        if k is None:
            k = int(os.environ.get("MK_DSPARK_K", str(BLOCK)))
        k = max(1, min(int(k), BLOCK))
        if conf_tau is None:
            env_tau = os.environ.get("MK_DSPARK_TAU")
            conf_tau = float(env_tau) if env_tau is not None else DEFAULT_CONF_TAU
        eos_set = set(int(x) for x in eos_ids) if eos_ids else set()
        if eos_id is not None:
            eos_set.add(int(eos_id))

        stats = stats_out if stats_out is not None else {}
        stats.clear()
        stats.update(
            {
                "passes": 0,
                "verified": 0,
                "accepted_drafts": 0,
                "plain": 0,
                "skipped_drafts": 0,
                "k_hist": {},
                "t": {"draft": 0.0, "verify": 0.0, "rollback": 0.0, "append": 0.0, "plain": 0.0},
            }
        )
        self.last_stats = stats
        if n <= 0 or (is_cancelled is not None and is_cancelled()):
            m._unfed_tok = None
            return

        self.preallocate()
        T = stats["t"]
        pending_app = None  # tuple (mh_src, app_pos, app_n) to fuse into next draft or flush on exit
        n_emitted = 0
        last_tok = None

        def flush_pending():
            nonlocal pending_app
            if pending_app is not None:
                mh_src, app_pos, app_n = pending_app
                pending_app = None
                t_a = time.perf_counter()
                defer_cap = m.traced and (m._trace is None or m._trace.stale() or not m._trace.tid)
                orig_tr = m.drafter.traced
                if defer_cap:
                    m.drafter.traced = False
                try:
                    m.drafter.append(mh_src, app_pos, app_n)
                finally:
                    if defer_cap:
                        m.drafter.traced = orig_tr
                T["append"] += time.perf_counter() - t_a

        def plain_step(tok: int):
            nonlocal pending_app
            flush_pending()
            t_p = time.perf_counter()
            if m.traced:
                lg = m.decode(int(tok))
                stats["plain"] += 1
                T["plain"] += time.perf_counter() - t_p
                if m._trace is not None and m.spark_targets:
                    mh_tuple = tuple(m._trace.bufs[L]["mh"] for L in m.spark_targets)
                    pending_app = (mh_tuple, m.pos - 1, 1)
                return lg
            lg, mh_1, h_1 = self.verify([int(tok)])
            self.rollback(h_1, 1)
            stats["plain"] += 1
            T["plain"] += time.perf_counter() - t_p
            if mh_1 is not None:
                pending_app = (mh_1, h_1[0], 1)
            return lg

        try:
            # Emit token 0 immediately from prefill/extend logits (`model.pos == base_pos`, `cur` unfed)
            cur = int(first_logits[-1].argmax())
            n_emitted = 1
            last_tok = cur
            if on_step is not None:
                on_step([cur], stats)
            yield cur
            if n_emitted >= n or cur in eos_set or (is_cancelled is not None and is_cancelled()):
                return

            # If DecodeTrace is enabled and not yet captured, warm both parities cleanly while streaming real tokens
            if m.traced and (m._trace is None or m._trace.stale() or not m._trace.tid):
                if not self._warmed_ops:
                    self.spec_warm(k)
                    if n_emitted < n and cur not in eos_set and not (is_cancelled is not None and is_cancelled()):
                        lg = plain_step(cur)
                        flush_pending()
                        cur = int(lg[-1].argmax())
                        # Warm opposite ratio-2 parity before yielding so even early break leaves both parities warm
                        self._in_spec_warm = True
                        try:
                            _, _, h_odd = self.verify([0] * (k + 1))
                            self.rollback(h_odd, 0)
                        finally:
                            self._in_spec_warm = False
                        n_emitted += 1
                        last_tok = cur
                        if on_step is not None:
                            on_step([cur], stats)
                        yield cur
                while (
                    (m._trace is None or m._trace.stale() or m._trace.n_warm < m._trace.WARM)
                    and n_emitted < n
                    and cur not in eos_set
                ):
                    if is_cancelled is not None and is_cancelled():
                        return
                    lg = plain_step(cur)
                    cur = int(lg[-1].argmax())
                    n_emitted += 1
                    last_tok = cur
                    if on_step is not None:
                        on_step([cur], stats)
                    yield cur
                if (
                    n_emitted < n
                    and cur not in eos_set
                    and not (is_cancelled is not None and is_cancelled())
                    and m._trace is not None
                    and not m._trace.tid
                    and m._trace.n_warm >= m._trace.WARM
                ):
                    flush_pending()
                    m._trace._capture_all(m.pos)
                    self.capture_mx_moe_trace()
            elif m.traced:
                if not self._vb_row_tids or not self._vpost_layer_tids or self._vhead_tid is None:
                    self.capture_mx_moe_trace()
                else:
                    m.drafter.capture_traces()

            while n_emitted < n and cur not in eos_set:
                if is_cancelled is not None and is_cancelled():
                    break
                rem_to_emit = n - n_emitted
                # If only 1 token remains to emit, it must stay UNFED on exit (`model.pos == base_pos + n - 1`):
                # a single fast `s=1` plain_step(cur) feeds `cur` and yields the final token directly!
                if rem_to_emit == 1:
                    lg = plain_step(cur)
                    cur = int(lg[-1].argmax())
                    n_emitted += 1
                    last_tok = cur
                    if on_step is not None:
                        on_step([cur], stats)
                    yield cur
                    break

                k_cap = min(k, rem_to_emit - 1)
                t0 = time.perf_counter()
                if pending_app is not None:
                    mh_src, app_pos, app_n = pending_app
                    pending_app = None
                    drafts, _, conf = m.drafter.append_and_draft(
                        mh_src, app_pos, app_n, cur, m.pos - 1, k=k_cap, want_conf=(conf_tau is not None)
                    )
                else:
                    drafts, _, conf = m.drafter.draft(
                        cur, None, m.pos - 1, k=k_cap, want_conf=(conf_tau is not None)
                    )
                k_eff = select_adaptive_k(conf, k_cap, conf_tau)
                stats["k_hist"][k_eff] = stats["k_hist"].get(k_eff, 0) + 1
                t1 = time.perf_counter()
                T["draft"] += t1 - t0

                # Adaptive-k zero-draft bypass: when conf[0] < conf_tau, run 1 fast traced s=1 step instead of verify
                if k_eff == 0:
                    stats["skipped_drafts"] += 1
                    lg = plain_step(cur)
                    cur = int(lg[-1].argmax())
                    n_emitted += 1
                    last_tok = cur
                    if on_step is not None:
                        on_step([cur], stats)
                    yield cur
                    continue

                toks = [cur] + [int(x) for x in drafts[:k_eff]]
                self._defer_tail_restore = True
                try:
                    logits, mh_all, handle = self.verify(toks)
                finally:
                    self._defer_tail_restore = False
                stats["passes"] += 1
                stats["verified"] += len(toks)

                a = 1
                for i in range(len(toks) - 1):
                    if int(logits[i].argmax()) == toks[i + 1]:
                        a += 1
                    else:
                        break

                # Bound `max_emit` by `rem_to_emit` and truncate if an accepted draft token hits `eos_set`
                max_emit = min(a, rem_to_emit)
                if eos_set:
                    for j in range(1, max_emit):
                        if toks[j] in eos_set:
                            max_emit = j
                            break
                if max_emit < a:
                    step_emits = [int(t) for t in toks[1 : max_emit + 1]]
                else:
                    step_emits = [int(t) for t in toks[1:a]] + [int(logits[a - 1].argmax())]

                t2 = time.perf_counter()
                T["verify"] += t2 - t1
                if os.environ.get("DSV41_SPEC_TRACE"):
                    m.log(
                        f"[spec] pos {handle[0]} k_eff {k_eff} toks {toks} accepted {a} max_emit {max_emit} step_emits {step_emits}"
                    )

                # Stream verified tokens live; commit exact `keep_actual = m_emitted` rollback even on mid-batch break/cancel
                m_emitted = 0
                stopped_early = False
                try:
                    for tok in step_emits:
                        if is_cancelled is not None and is_cancelled():
                            stopped_early = True
                            break
                        n_emitted += 1
                        m_emitted += 1
                        last_tok = tok
                        cur = tok
                        yield tok
                finally:
                    keep_actual = m_emitted
                    t_rb = time.perf_counter()
                    self.rollback(handle, keep_actual)
                    T["rollback"] += time.perf_counter() - t_rb
                    if keep_actual > 0:
                        pending_app = (mh_all, handle[0], keep_actual)
                        stats["accepted_drafts"] += max(0, keep_actual - 1)

                if on_step is not None and m_emitted > 0:
                    on_step(step_emits[:m_emitted], stats)
                if stopped_early or m_emitted < len(step_emits):
                    break
        finally:
            flush_pending()
            m._unfed_tok = last_tok

    def generate_spec(
        self,
        first_logits,
        n: int,
        k: int | None = None,
        emit=None,
        eos_ids=(),
        eos_id=None,
        conf_tau: float | None = None,
        is_cancelled=None,
        on_step=None,
    ):
        """Pure-TT greedy speculative decoding with live per-token `emit`, cancel/disconnect stop, and exact `model.pos`.

        If `emit(tok)` returns `False` (strict identity `is False`, e.g. client disconnect or stop-sequence hit),
        generation halts immediately and rolls back any unemitted tail of the current verify batch so that
        `model.pos == base_pos + len(out) - 1` (`out[:-1]` fed in `model` & `drafter`, `out[-1]` unfed).
        """
        stats: dict = {}
        out: list[int] = []
        with contextlib.closing(
            self.iter_generate_spec(
                first_logits,
                n,
                k=k,
                eos_ids=eos_ids,
                eos_id=eos_id,
                conf_tau=conf_tau,
                is_cancelled=is_cancelled,
                on_step=on_step,
                stats_out=stats,
            )
        ) as gen:
            for tok in gen:
                out.append(tok)
                if emit is not None:
                    if emit(tok) is False:
                        break
        return out, stats


def get_spec_decoder(model) -> SpecDecoder:
    """Return (or lazily attach) the `SpecDecoder` instance on `model`."""
    spec = getattr(model, "_spec_decoder", None)
    if spec is None:
        spec = SpecDecoder(model)
        model._spec_decoder = spec
    return spec


def install_spec_hooks(model) -> SpecDecoder:
    """Bind `verify`, `rollback`, `spec_warm`, `iter_generate_spec`, and `generate_spec` on `model`."""
    spec = get_spec_decoder(model)
    model.verify = spec.verify
    model.rollback = spec.rollback
    model.spec_warm = spec.spec_warm
    model.iter_generate_spec = spec.iter_generate_spec
    model.generate_spec = spec.generate_spec
    return spec
