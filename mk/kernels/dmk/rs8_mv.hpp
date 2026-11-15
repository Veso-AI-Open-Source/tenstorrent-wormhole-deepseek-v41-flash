// SPDX-License-Identifier: Apache-2.0
// Residue-8 split-HiFi2 M=1 matvec (OP_MV_RS8) for bf16-origin weights (router ffn.gate, DESIGN S9).
//
// Wormhole MVMUL shares one block exponent per 8-element K-group before its 19-bit mantissa adder. Placing at most
// one non-zero activation element per 8-element K-group (residue r in 0..7 for x_hi and x_lo, 16 [1x32] bf16 pages
// per K-tile) eliminates intra-group alignment shift completely while accumulating all 16 residues directly into
// IEEE fp32 Dst[0..ct-1] with zero CB reconfiguration.
#pragma once
#include <cstdint>

namespace dmk_rs8 {

constexpr uint32_t OP_MV_RS8 = 9;

#if defined(COMPILE_FOR_TRISC)

template <typename MathFid, uint32_t CB_RS8, uint32_t CB_W, uint32_t CB_O, typename MmInitFn, typename MmBlockFn,
          typename RingAlignFn, typename PackNFn>
inline void op_mv_rs8_impl(uint32_t J, uint32_t nk, uint32_t bct, MmInitFn&& mm_init_fn, MmBlockFn&& mm_block_fn,
                           RingAlignFn&& ring_align_fn, PackNFn&& pack_n_fn) {
    reconfig_full_operand<SrcOrder::Reverse>(CB_RS8, CB_W);
    pack_reconfig_data_format<true>(CB_O);
    for (uint32_t j0 = 0; j0 < J; j0 += bct) {
        const uint32_t ct = (J - j0) < bct ? (J - j0) : bct;
        mm_init_fn(CB_RS8, CB_W, ct);
        tile_regs_acquire();
        for (uint32_t k = 0; k < nk; ++k) {
            ring_align_fn(CB_W, ct);
            cb_wait_front(CB_W, ct);
            for (uint32_t p = 0; p < 16; ++p) {
                cb_wait_front(CB_RS8, 1);
                mm_block_fn(CB_RS8, CB_W, 0, 0, 0, ct);
                cb_pop_front(CB_RS8, 1);
            }
            cb_pop_front(CB_W, ct);
        }
        tile_regs_commit();
        pack_n_fn(CB_O, ct);
    }
}

#else

FORCE_INLINE uint32_t bf16_lo_bits(uint32_t v) {
    if (!(v & 1u)) {
        return 0;
    }
    const uint32_t e = (v >> 7) & 0xFFu, s = v & 0x8000u;
    if (e == 0xFFu) {
        return 0;
    }
    if (e >= 8) {
        return s | ((e - 7) << 7);
    }
    if (e >= 1) {
        return s | (1u << (e - 1));
    }
    return s | 1u;
}

FORCE_INLINE void rs8_fence_l1(uint32_t last_word_addr) {
    uint32_t v;
    asm volatile("lw %0, 0(%1)\n\tandi %0, %0, 0\n\t" : "=r"(v) : "r"(last_word_addr) : "memory");
    (void)v;
}

// Push 16 [1x32] bf16 residue pages per K-tile k in [0..nk) for each j0 group of bct n-tiles, 1 page at a time
// so CB_act2 never straddles wraparound regardless of prior non-multiple-of-16 pushes (op_mv_split / op_mv_mhc).
__attribute__((noinline)) inline void split_rs8(uint32_t act_base, uint32_t a0, uint32_t nk, uint32_t J, uint32_t bct,
                                                uint32_t cb_rs8) {
    invalidate_l1_cache();
    const uint32_t* __restrict__ s = reinterpret_cast<const uint32_t*>(act_base + a0 * 64u);
    for (uint32_t j0 = 0; j0 < J; j0 += bct) {
        for (uint32_t k = 0; k < nk; ++k) {
            uint32_t w[16];
            for (uint32_t i = 0; i < 16u; ++i) {
                w[i] = s[k * 16u + i];
            }
            for (uint32_t r = 0; r < 8u; ++r) {
                const uint32_t woff = r >> 1;
                const uint32_t sh = (r & 1u) * 16u;
                cb_reserve_back(cb_rs8, 1);
                const uint32_t hi_l1 = get_write_ptr(cb_rs8);
                uint32_t* __restrict__ d_hi = reinterpret_cast<uint32_t*>(hi_l1);
                for (uint32_t i = 0; i < 16u; ++i) d_hi[i] = 0u;
                for (uint32_t g = 0; g < 4u; ++g) {
                    const uint32_t v = (w[4u * g + woff] >> sh) & 0xFFFFu;
                    const uint32_t hi = (((v >> 7) & 0xFFu) == 0xFFu) ? v : (v & 0xFFFEu);
                    d_hi[4u * g + woff] = hi << sh;
                }
                rs8_fence_l1(hi_l1 + 60u);
                cb_push_back(cb_rs8, 1);

                cb_reserve_back(cb_rs8, 1);
                const uint32_t lo_l1 = get_write_ptr(cb_rs8);
                uint32_t* __restrict__ d_lo = reinterpret_cast<uint32_t*>(lo_l1);
                for (uint32_t i = 0; i < 16u; ++i) d_lo[i] = 0u;
                for (uint32_t g = 0; g < 4u; ++g) {
                    const uint32_t v = (w[4u * g + woff] >> sh) & 0xFFFFu;
                    const uint32_t lo = bf16_lo_bits(v);
                    d_lo[4u * g + woff] = lo << sh;
                }
                rs8_fence_l1(lo_l1 + 60u);
                cb_push_back(cb_rs8, 1);
            }
        }
    }
}

#endif

}  // namespace dmk_rs8
