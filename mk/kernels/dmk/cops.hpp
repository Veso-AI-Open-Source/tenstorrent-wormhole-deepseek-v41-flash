// mk41 DMK production compute ops (TRISC; compiled 3x: UNPACK / MATH / PACK).
//
// Every op re-programs BOTH unpack and pack tile geometry + data formats on entry (reconfig_full_operand* +
// pack_reconfig_data_format<true>) so [1x32], [16x32], and [32x32] tiles mix freely within a role with zero mid-token
// OP_RECONFIG stalls. All loop bounds come from CB_CTRL via read_tile_value (UNPACK -> MATH/PACK mailbox).
#pragma once
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/reduce.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/tilize.h"
#include "api/compute/transpose.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/fill.h"
#include "dmk_common.hpp"
#include "u2d_fp32.hpp"
#include "rs8_mv.hpp"
#ifdef TRISC_MATH
#include "sfpi.h"
#endif
#include "../smallops/sops_sfpu.hpp"
#include "../attn/attn_sfpu.hpp"
#include "../indexer/idx_sfpu.hpp"

#ifndef SOPS
#define SOPS(...) MATH((sops::run(__VA_ARGS__)))
#endif

#ifndef SOPS_INIT
#define SOPS_INIT() MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {})))
#endif

namespace dmk {

using ckernel::MathFidelity;

ALWI uint32_t ctrl_word(uint32_t i) { return read_tile_value(CB_CTRL, 0, i); }

#ifndef MX_NEG0_FIX
#define MX_NEG0_FIX 1
#endif

constexpr uint32_t BFP8_TILE_BYTES = 1088;
constexpr uint32_t SCALE_BYTES = 32;

#ifdef TRISC_MATH
namespace sfpu_mk {
inline void mx_lut_init() {
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(2.0f, 4.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(-2.0f, -8.0f);
#if MX_NEG0_FIX
    TTI_REPLAY(0, 24, 0, 1);
#pragma GCC unroll 4
    for (int d = 0; d < 4; d++) {
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::FP32, ADDR_MOD_3, 0);
        TTI_SFPEXEXP(0, p_sfpu::LREG3, p_sfpu::LREG7, 0);
        TTI_SFPLUTFP32(p_sfpu::LREG3, 6);
        TTI_SFPIADD((-128) & 0xFFF, p_sfpu::LREG7, p_sfpu::LREG7, 5);
        TTI_SFPAND(0, p_sfpu::LREG7, p_sfpu::LREG3, 0);
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::FP32, ADDR_MOD_2, 0);
    }
#else
    TTI_REPLAY(0, 16, 0, 1);
#pragma GCC unroll 4
    for (int d = 0; d < 4; d++) {
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::FP32, ADDR_MOD_3, 0);
        TTI_SFPLUTFP32(p_sfpu::LREG3, 6);
        TTI_SFPNOP;
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::FP32, ADDR_MOD_2, 0);
    }
#endif
}

inline void mx_lut_tile_body() {
#pragma GCC unroll 8
    for (int r = 0; r < 8; r++) {
#if MX_NEG0_FIX
        TTI_REPLAY(0, 24, 0, 0);
#else
        TTI_REPLAY(0, 16, 0, 0);
#endif
    }
}

inline void mx_lut_tiles_math(uint32_t n) {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t j = 0; j < n; ++j) {
        mx_lut_tile_body();
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void rne_tile1_body() {
#pragma GCC unroll 0
    for (int k = 0; k < 16; ++k) {
        sfpi::dst_reg[sops::TILE + k] = sops::rne_bf16(sfpi::dst_reg[sops::TILE + k]);
    }
}

inline void split_bf16_pair_body() {
#pragma GCC unroll 0
    for (int k = 0; k < 32; ++k) {
        sfpi::vFloat x = sfpi::dst_reg[k];
        sfpi::vFloat hi = sops::rne_bf16(x);
        sfpi::vFloat lo = sops::rne_bf16(x - hi);
        sfpi::dst_reg[k] = hi;
        sfpi::dst_reg[3 * sops::TILE + k] = lo;
    }
}

inline void sumsq_hub_body(uint32_t nt) {
    sfpi::dst_reg[4 * sops::TILE] = sops::tile_sumsq(0);
#pragma GCC unroll 0
    for (uint32_t t = 1; t < nt; ++t) {
        sfpi::vFloat p = sops::tile_sumsq(t * sops::TILE);
        sfpi::dst_reg[4 * sops::TILE] = sfpi::vFloat(sfpi::dst_reg[4 * sops::TILE]) + p;
    }
    sfpi::dst_reg[0] = sfpi::vFloat(sfpi::dst_reg[4 * sops::TILE]);
}

template <bool ROUTED>
sfpi_inline void swiglu_vec_body(int k, uint32_t w_bits) {
    sfpi::vFloat gb = sops::rne_bf16(sfpi::dst_reg[k]);
    sfpi::vFloat ub = sops::rne_bf16(sfpi::dst_reg[sops::TILE + k]);
    sfpi::dst_reg[2 * sops::TILE + k] = gb;
    sfpi::dst_reg[3 * sops::TILE + k] = sfpi::clamp(ub, -10.0f, 10.0f);
    sfpi::vFloat g = sfpi::min(gb, 10.0f);
    sfpi::vFloat sl = g * sops::sigmoid(g);
    sfpi::vFloat h = sl * sfpi::vFloat(sfpi::dst_reg[3 * sops::TILE + k]);
    if constexpr (ROUTED) {
        h = h * sops::f32c(w_bits);
    }
    sfpi::dst_reg[k] = sops::rne_bf16(h);
}

template <bool ROUTED>
inline void swiglu_body(uint32_t w_bits, uint32_t tiny) {
    sops::load_recip_consts();
    if (tiny) {
        swiglu_vec_body<ROUTED>(0, w_bits);
        swiglu_vec_body<ROUTED>(1, w_bits);
        swiglu_vec_body<ROUTED>(8, w_bits);
        swiglu_vec_body<ROUTED>(9, w_bits);
    } else {
#pragma GCC unroll 0
        for (int k = 0; k < 32; ++k) {
            swiglu_vec_body<ROUTED>(k, w_bits);
        }
    }
}
}  // namespace sfpu_mk
#endif

ALWI void mx_lut_tile_init() { MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu_mk::mx_lut_init))); }
ALWI void mx_lut_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu_mk::mx_lut_tile_body, idst, VectorMode::RC_custom)));
}
ALWI void mx_lut_tiles(uint32_t n) {
    MATH((sfpu_mk::mx_lut_tiles_math(n)));
}

#if defined(TRISC_PACK) || defined(TRISC_UNPACK)
#define MX_PATCH_STEP(E0, E1, SW, NE0, NE1, NSW, OE0, OE1, ONE0, ONE1, ONSW) \
    "add " #E0 ", " #E0 ", %[k02]\n\t" \
    "and %[nz0], " #E0 ", %[k80]\n\t" \
    "srli %[b0], %[nz0], 7\n\t" \
    "sub %[m7_0], %[nz0], %[b0]\n\t" \
    "and " #E0 ", " #E0 ", %[m7_0]\n\t" \
    "or %[nz0], %[m7_0], %[nz0]\n\t" \
    "and %[nz0], %[nz0], " #SW "\n\t" \
    "add " #E0 ", " #E0 ", %[nz0]\n\t" \
    "sub " #E0 ", " #E0 ", %[b0]\n\t" \
    "sw " #E0 ", " #OE0 "(%[ep])\n\t" \
    "add " #E1 ", " #E1 ", %[k02]\n\t" \
    "and %[nz1], " #E1 ", %[k80]\n\t" \
    "srli %[b1], %[nz1], 7\n\t" \
    "sub %[m7_1], %[nz1], %[b1]\n\t" \
    "and " #E1 ", " #E1 ", %[m7_1]\n\t" \
    "lw " #NE0 ", " #ONE0 "(%[ep])\n\t" \
    "lw " #NE1 ", " #ONE1 "(%[ep])\n\t" \
    "lw " #NSW ", " #ONSW "(%[sp])\n\t" \
    "or %[nz1], %[m7_1], %[nz1]\n\t" \
    "and %[nz1], %[nz1], " #SW "\n\t" \
    "add %[nz1], %[nz1], " #E1 "\n\t" \
    "sub %[nz1], %[nz1], %[b1]\n\t" \
    "sw %[nz1], " #OE1 "(%[ep])\n\t"

template <uint32_t H>
inline void patch_tiles_half(uint32_t tiles_addr, uint32_t scales_addr, uint32_t ntiles) {
    const uint32_t k02 = 0x02020202u;
    const uint32_t k80 = 0x80808080u;
    for (uint32_t t = 0; t < ntiles; ++t) {
        uint32_t ep = tiles_addr + t * BFP8_TILE_BYTES + H * 32;
        uint32_t sp = scales_addr + t * SCALE_BYTES + H * 16;
        uint32_t e0, e1, sw, ne0, ne1, nsw;
        uint32_t nz0, nz1, b0, b1, m7_0, m7_1;
        asm volatile(
            "lw %[e0], 0(%[ep])\n\t"
            "lw %[e1], 16(%[ep])\n\t"
            "lw %[sw], 0(%[sp])\n\t"
            MX_PATCH_STEP(%[e0], %[e1], %[sw], %[ne0], %[ne1], %[nsw], 0, 16, 4, 20, 4)
            MX_PATCH_STEP(%[ne0], %[ne1], %[nsw], %[e0], %[e1], %[sw], 4, 20, 8, 24, 8)
            MX_PATCH_STEP(%[e0], %[e1], %[sw], %[ne0], %[ne1], %[nsw], 8, 24, 12, 28, 12)
            "add %[ne0], %[ne0], %[k02]\n\t"
            "and %[nz0], %[ne0], %[k80]\n\t"
            "srli %[b0], %[nz0], 7\n\t"
            "sub %[m7_0], %[nz0], %[b0]\n\t"
            "and %[ne0], %[ne0], %[m7_0]\n\t"
            "or %[nz0], %[m7_0], %[nz0]\n\t"
            "and %[nz0], %[nz0], %[nsw]\n\t"
            "add %[ne0], %[ne0], %[nz0]\n\t"
            "sub %[ne0], %[ne0], %[b0]\n\t"
            "sw %[ne0], 12(%[ep])\n\t"
            "add %[ne1], %[ne1], %[k02]\n\t"
            "and %[nz1], %[ne1], %[k80]\n\t"
            "srli %[b1], %[nz1], 7\n\t"
            "sub %[m7_1], %[nz1], %[b1]\n\t"
            "and %[ne1], %[ne1], %[m7_1]\n\t"
            "or %[nz1], %[m7_1], %[nz1]\n\t"
            "and %[nz1], %[nz1], %[nsw]\n\t"
            "add %[nz1], %[nz1], %[ne1]\n\t"
            "sub %[nz1], %[nz1], %[b1]\n\t"
            "sw %[nz1], 28(%[ep])\n\t"
            : [e0] "=&r"(e0), [e1] "=&r"(e1), [sw] "=&r"(sw),
              [ne0] "=&r"(ne0), [ne1] "=&r"(ne1), [nsw] "=&r"(nsw),
              [nz0] "=&r"(nz0), [nz1] "=&r"(nz1), [b0] "=&r"(b0), [b1] "=&r"(b1),
              [m7_0] "=&r"(m7_0), [m7_1] "=&r"(m7_1)
            : [ep] "r"(ep), [sp] "r"(sp), [k02] "r"(k02), [k80] "r"(k80)
            : "memory"
        );
    }
}

inline void l1_store_fence(uint32_t addr) {
    uint32_t v;
    asm volatile("lw %0, 0(%1)\n\tandi %0, %0, 0\n\t" : "=r"(v) : "r"(addr) : "memory");
    (void)v;
}
#endif

#ifdef TRISC_PACK
inline void mb_push_t2_to_t0(uint32_t val) {
    asm volatile("sw %0, 0(%1)\n\t" :: "r"(val), "r"(0xFFEC1000u) : "memory");
}
inline void l1_store_fence_and_mb_pop_t0_to_t2(uint32_t addr) {
    uint32_t v1, v2;
    asm volatile(
        "lw %0, 0(%2)\n\t"
        "lw %1, 0(%3)\n\t"
        "or %0, %0, %1\n\t"
        "andi %0, %0, 0\n\t"
        : "=&r"(v1), "=&r"(v2)
        : "r"(addr), "r"(0xFFEC1000u)
        : "memory"
    );
}
#endif

#ifdef TRISC_UNPACK
inline uint32_t mb_pop_t2_to_t0() {
    uint32_t val;
    asm volatile("lw %0, 0(%1)\n\t" : "=r"(val) : "r"(0xFFEC3000u) : "memory");
    return val;
}
inline void l1_store_fence_and_mb_push_t0_to_t2(uint32_t addr) {
    uint32_t v;
    asm volatile(
        "lw %0, 0(%1)\n\t"
        "andi %0, %0, 0\n\t"
        "sw %0, 0(%2)\n\t"
        : "=&r"(v)
        : "r"(addr), "r"(0xFFEC3000u)
        : "memory"
    );
}
#endif

template <MathFidelity F>
ALWI void mm_init(uint32_t in0, uint32_t in1, uint32_t transpose, uint32_t ct, uint32_t rt, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose, ct, rt, kt)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, transpose, ct, rt)));
}
template <MathFidelity F>
ALWI void mm_block(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t idst, uint32_t ct, uint32_t rt,
                   uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, rt, kt)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(idst, ct, rt)));
}

ALWI void pack_one(uint32_t cb_out) {
    cb_reserve_back(cb_out, 1);
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
}

ALWI void pack_n(uint32_t cb_out, uint32_t n) {
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        cb_reserve_back(cb_out, 1);
        pack_tile(i, cb_out);
        cb_push_back(cb_out, 1);
    }
    tile_regs_release();
}

#ifdef TRISC_UNPACK
inline uint32_t ring_pads_popped = 0;
#endif
ALWI void ring_align(uint32_t cb, uint32_t n) {
#ifdef TRISC_UNPACK
    LocalCBInterface& cbi = get_local_cb_interface(cb);
    if (cbi.fifo_rd_ptr + n * cbi.fifo_page_size > cbi.fifo_limit) {
        const uint32_t rem = (cbi.fifo_limit - cbi.fifo_rd_ptr) / cbi.fifo_page_size;
        llk_wait_tiles(cb, rem);
        llk_pop_tiles(cb, rem);
        ring_pads_popped += rem;
    }
#else
    (void)cb;
    (void)n;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Production M = 1 matvec family matching resident_format.py / matvec_plan.py stream order:
//   - op_mv_std:   HiFi3, groups of bct n-tiles, CB_X stays resident in L1 (popped at sublayer boundary).
//   - op_mv_split: HiFi2 split (x_hi in CB_X, x_lo in CB_XLO), groups of bct <= 2 n-tiles.
//   - op_mv_mhc:   HiFi2 4-way split (x_hi/x_lo x Fh/Fl), bct = 1.
//   - op_mv_rs8:   HiFi2 16-page residue-8 split (router ffn.gate, DESIGN S9).
// ---------------------------------------------------------------------------------------------------------------
template <MathFidelity F, uint32_t CB_X, uint32_t CB_W, uint32_t CB_O>
inline void op_mv_std(uint32_t J, uint32_t nk, uint32_t a0, uint32_t bct) {
    const uint32_t bsz = bct ? bct : 4u;
    reconfig_full_operand<SrcOrder::Reverse>(CB_X, CB_W);
    pack_reconfig_data_format<true>(CB_O);
    cb_wait_front(CB_X, a0 + nk);
    for (uint32_t j0 = 0; j0 < J; j0 += bsz) {
        const uint32_t ct = (J - j0) < bsz ? (J - j0) : bsz;
        mm_init<F>(CB_X, CB_W, 0, ct, 1, 1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < nk; ++k) {
            ring_align(CB_W, ct);
            cb_wait_front(CB_W, ct);
            mm_block<F>(CB_X, CB_W, a0 + k, 0, 0, ct, 1, 1);
            cb_pop_front(CB_W, ct);
        }
        tile_regs_commit();
        pack_n(CB_O, ct);
    }
}

template <uint32_t CB_X, uint32_t CB_XLO, uint32_t CB_W, uint32_t CB_O>
inline void op_mv_split(uint32_t J, uint32_t nk, uint32_t a0, uint32_t bct) {
    const uint32_t bsz = bct ? bct : 2u;
    reconfig_full_operand<SrcOrder::Reverse>(CB_X, CB_W);
    pack_reconfig_data_format<true>(CB_O);
    cb_wait_front(CB_X, a0 + nk);
    ring_align(CB_XLO, nk);
    cb_wait_front(CB_XLO, nk);
    for (uint32_t j0 = 0; j0 < J; j0 += bsz) {
        const uint32_t ct = (J - j0) < bsz ? (J - j0) : bsz;
        mm_init<MathFidelity::HiFi2>(CB_X, CB_W, 0, ct, 1, 1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < nk; ++k) {
            ring_align(CB_W, ct);
            cb_wait_front(CB_W, ct);
            mm_block<MathFidelity::HiFi2>(CB_X, CB_W, a0 + k, 0, 0, ct, 1, 1);
            mm_block<MathFidelity::HiFi2>(CB_XLO, CB_W, k, 0, ct, ct, 1, 1);
            cb_pop_front(CB_W, ct);
        }
        add_binary_tile_init();
        for (uint32_t i = 0; i < ct; ++i) {
            add_binary_tile(i, ct + i, i);
        }
        tile_regs_commit();
        pack_n(CB_O, ct);
    }
    cb_pop_front(CB_XLO, nk);
}

template <uint32_t CB_X, uint32_t CB_XLO, uint32_t CB_W, uint32_t CB_O>
inline void op_mv_mhc(uint32_t J, uint32_t nk, uint32_t a0) {
    reconfig_full_operand<SrcOrder::Reverse>(CB_X, CB_W);
    pack_reconfig_data_format<true>(CB_O);
    cb_wait_front(CB_X, a0 + nk);
    ring_align(CB_XLO, nk);
    cb_wait_front(CB_XLO, nk);
    for (uint32_t j = 0; j < J; ++j) {
        mm_init<MathFidelity::HiFi2>(CB_X, CB_W, 0, 1, 1, 1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < nk; ++k) {
            ring_align(CB_W, 2);
            cb_wait_front(CB_W, 2);
            mm_block<MathFidelity::HiFi2>(CB_X, CB_W, a0 + k, 0, 0, 1, 1, 1);
            mm_block<MathFidelity::HiFi2>(CB_XLO, CB_W, k, 0, 1, 1, 1, 1);
            mm_block<MathFidelity::HiFi2>(CB_X, CB_W, a0 + k, 1, 2, 1, 1, 1);
            mm_block<MathFidelity::HiFi2>(CB_XLO, CB_W, k, 1, 3, 1, 1, 1);
            cb_pop_front(CB_W, 2);
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        pack_n(CB_O, 1);
    }
    cb_pop_front(CB_XLO, nk);
}

template <uint32_t CB_RS8, uint32_t CB_W, uint32_t CB_O>
inline void op_mv_rs8(uint32_t J, uint32_t nk, uint32_t bct) {
    const uint32_t bsz = bct ? bct : 2u;
    const uint32_t npages = nk * 16u;
    reconfig_full_operand<SrcOrder::Reverse>(CB_RS8, CB_W);
    pack_reconfig_data_format<true>(CB_O);
    ring_align(CB_RS8, npages);
    cb_wait_front(CB_RS8, npages);
    for (uint32_t j0 = 0; j0 < J; j0 += bsz) {
        const uint32_t ct = (J - j0) < bsz ? (J - j0) : bsz;
        mm_init<MathFidelity::HiFi2>(CB_RS8, CB_W, 0, ct, 1, 1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < nk; ++k) {
            ring_align(CB_W, ct);
            cb_wait_front(CB_W, ct);
            const uint32_t pbase = k * 16u;
            for (uint32_t p = 0; p < 16u; ++p) {
                mm_block<MathFidelity::HiFi2>(CB_RS8, CB_W, pbase + p, 0, 0, ct, 1, 1);
            }
            cb_pop_front(CB_W, ct);
        }
        tile_regs_commit();
        pack_n(CB_O, ct);
    }
    cb_pop_front(CB_RS8, npages);
}

// ---------------------------------------------------------------------------------------------------------------
// MXFP4 K2 decode + transposed M=1 matvec chunks (mx_expert.cpp: MX tiles are [out, in], so TRANSPOSE = 1!)
// ---------------------------------------------------------------------------------------------------------------
#if defined(TRISC_PACK) || defined(TRISC_UNPACK)
inline uint32_t mx_sc_rd_ptr = 0;
#endif
inline uint32_t mx_in_pos = 0;
inline uint32_t mx_out_pos = 0;
inline uint32_t mx_w_rd_pos = 0;

template <uint32_t CB_IN, uint32_t CB_OUT>
inline void op_mx_decode(uint32_t ntiles, uint32_t scale_addr, uint32_t sc_wait = 10u) {
    if (scale_addr) {
        cb_wait_front(CB_MX_SC, sc_wait ? sc_wait : 10u);
    }
#if defined(TRISC_PACK) || defined(TRISC_UNPACK)
    uint32_t sc_base = scale_addr;
    if (scale_addr == 1u) {
        const auto& sc_cb = get_local_cb_interface(CB_MX_SC);
        const uint32_t sc_base_init = (sc_cb.fifo_limit - sc_cb.fifo_size) << 4;
        const uint32_t sc_limit_bytes = sc_cb.fifo_limit << 4;
        if (mx_sc_rd_ptr < sc_base_init || mx_sc_rd_ptr >= sc_limit_bytes) {
            mx_sc_rd_ptr = sc_base_init;
        }
        sc_base = mx_sc_rd_ptr;
    }
#endif
    reconfig_full_operand_srca(CB_IN);
    pack_reconfig_data_format<true>(CB_OUT);
    copy_init(CB_IN);
    mx_lut_tile_init();

    for (uint32_t span_b = 0u; span_b < ntiles;) {
        uint32_t span_len = ntiles - span_b;
        const uint32_t out_room = 80u - mx_out_pos;
        if (span_len > out_room) {
            span_len = out_room;
        }
        cb_reserve_back(CB_OUT, span_len);
#ifdef TRISC_PACK
        const uint32_t span_out_addr = (get_local_cb_interface(CB_OUT).fifo_wr_ptr << 4);
#endif
        uint32_t packed_so_far = 0u;
        while (packed_so_far < span_len) {
            uint32_t n = span_len - packed_so_far;
            if (n > 4u) {
                n = 4u;
            }
            const uint32_t in_room = 16u - mx_in_pos;
            if (n > in_room) {
                n = in_room;
            }

            cb_wait_front(CB_IN, n);
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                copy_tile(CB_IN, j, j);
            }
            mx_lut_tiles(n);
            tile_regs_commit();
            cb_pop_front(CB_IN, n);

            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile<true>(j, CB_OUT, packed_so_far + j);
            }
            tile_regs_release();

            mx_in_pos = (mx_in_pos + n) & 15u;
            packed_so_far += n;
        }
        if (scale_addr) {
#ifdef TRISC_PACK
            ckernel::tensix_sync();
            mb_push_t2_to_t0(span_out_addr);
            patch_tiles_half<0>(span_out_addr, sc_base + span_b * SCALE_BYTES, span_len);
            l1_store_fence_and_mb_pop_t0_to_t2(span_out_addr + (span_len - 1u) * BFP8_TILE_BYTES + 28u);
#endif
#ifdef TRISC_UNPACK
            const uint32_t span_out_addr = mb_pop_t2_to_t0();
            patch_tiles_half<1>(span_out_addr, sc_base + span_b * SCALE_BYTES, span_len);
            l1_store_fence_and_mb_push_t0_to_t2(span_out_addr + (span_len - 1u) * BFP8_TILE_BYTES + 60u);
#endif
        }
        cb_push_back(CB_OUT, span_len);

        mx_out_pos += span_len;
        if (mx_out_pos == 80u) {
            mx_out_pos = 0u;
        }
        span_b += span_len;
    }
#if defined(TRISC_PACK) || defined(TRISC_UNPACK)
    if (ntiles > 0u && scale_addr) {
#ifdef TRISC_PACK
        mb_push_t2_to_t0(1u);
#endif
#ifdef TRISC_UNPACK
        (void)mb_pop_t2_to_t0();
#endif
    }
    if (scale_addr == 1u) {
        const auto& sc_cb = get_local_cb_interface(CB_MX_SC);
        const uint32_t sc_base_init = (sc_cb.fifo_limit - sc_cb.fifo_size) << 4;
        const uint32_t sc_limit_bytes = sc_cb.fifo_limit << 4;
        mx_sc_rd_ptr = sc_base + 10u * (sc_cb.fifo_page_size << 4);
        if (mx_sc_rd_ptr >= sc_limit_bytes) {
            mx_sc_rd_ptr = sc_base_init;
        }
    }
#endif
    if (scale_addr == 1u) {
        cb_pop_front(CB_MX_SC, sc_wait ? sc_wait : 10u);
    }
}

// Computes y[j] (+)= sum_{k=0..nk-1} CB_X[a0 + k] @ CB_W[j*nk + k]^T (TRANSPOSE = 1, HiFi3) for j in 0..nn-1 (nn <= 4).
// Pops nn * nk tiles from CB_W (and sc_pop pages from CB_MX_SC after CB_W is consumed); leaves CB_X in place.
// mode bits (used by OP_MV_W2): bit0 = reload Dst[0..nn-1] from CB_P first, bit1 = pack to CB_ACC instead of CB_O,
// bit2 = accumulate 2 consecutive picks (a0 and a0 + nk) inside one Dst residency!
template <uint32_t CB_X, uint32_t CB_W, uint32_t CB_O, uint32_t CB_ACC = CB_O>
inline void op_mv_mx_chunk(uint32_t nn, uint32_t nk, uint32_t a0, uint32_t sc_pop = 0u, uint32_t mode = 0u,
                           uint32_t out_lo = 0u, uint32_t out_hi = 0u) {
    const bool reload = (mode & 1u) != 0u;
    const uint32_t cb_dst = (mode & 2u) ? CB_ACC : CB_O;
    const uint32_t npicks = (mode & 4u) ? 2u : 1u;
    const uint32_t has_out = out_lo | out_hi;
    cb_wait_front(CB_X, has_out ? 248u : (a0 + npicks * nk));
    tile_regs_acquire();
    if (reload) {
        reconfig_full_operand_srca(CB_O);
        copy_init(CB_O);
        for (uint32_t j = 0; j < nn; ++j) {
            cb_wait_front(CB_O, 1);
            dmk_copy_fp32(CB_O, 0, j);
            cb_pop_front(CB_O, 1);
        }
    }
    reconfig_full_operand<SrcOrder::Reverse>(CB_X, CB_W);
    mm_init<MathFidelity::HiFi2>(CB_X, CB_W, 1, 1, 1, 1);
    for (uint32_t p = 0; p < npicks; ++p) {
        const uint32_t a_base = a0 + p * nk;
        for (uint32_t j = 0; j < nn; ++j) {
            for (uint32_t k = 0; k < nk;) {
                uint32_t take = nk - k;
                const uint32_t room = 80u - mx_w_rd_pos;
                if (take > room) {
                    take = room;
                }
                cb_wait_front(CB_W, take);
                for (uint32_t m = 0; m < take; ++m) {
                    mm_block<MathFidelity::HiFi2>(CB_X, CB_W, a_base + k + m, m, j, 1, 1, 1);
                }
                if (has_out) {
                    const uint32_t out_pbase = 232u + ((a0 >= 80u) ? 8u : 0u);
                    for (uint32_t s = 0; s < 4u; ++s) {
                        const uint32_t enc = (out_lo >> (s * 8u)) & 0xFFu;
                        if (!enc) break;
                        const uint32_t kt = enc - 1u;
                        if (kt >= k && kt < k + take) {
                            mm_block<MathFidelity::HiFi2>(CB_X, CB_W, out_pbase + s, kt - k, j, 1, 1, 1);
                        }
                    }
                    if (out_hi) {
                        for (uint32_t s = 0; s < 4u; ++s) {
                            const uint32_t enc = (out_hi >> (s * 8u)) & 0xFFu;
                            if (!enc) break;
                            const uint32_t kt = enc - 1u;
                            if (kt >= k && kt < k + take) {
                                mm_block<MathFidelity::HiFi2>(CB_X, CB_W, out_pbase + 4u + s, kt - k, j, 1, 1, 1);
                            }
                        }
                    }
                }
                cb_pop_front(CB_W, take);
                mx_w_rd_pos += take;
                if (mx_w_rd_pos == 80u) {
                    mx_w_rd_pos = 0u;
                }
                k += take;
            }
        }
        if (sc_pop) {
            cb_pop_front(CB_MX_SC, sc_pop);
        }
    }
    tile_regs_commit();
    pack_reconfig_data_format<true>(cb_dst);
    pack_n(cb_dst, nn);
}

template <uint32_t CB_GU, uint32_t CB_H>
inline void op_swiglu(uint32_t ntiles, uint32_t w_bits, uint32_t tiny = 1) {
    reconfig_full_operand_srca(CB_GU);
    pack_reconfig_data_format<true>(CB_H);
    for (uint32_t t = 0; t < ntiles; ++t) {
        tile_regs_acquire();
        copy_init(CB_GU);
        cb_wait_front(CB_GU, 1);
        dmk_copy_fp32(CB_GU, 0, 0);
        cb_pop_front(CB_GU, 1);
        cb_wait_front(CB_GU, 1);
        dmk_copy_fp32(CB_GU, 0, 1);
        cb_pop_front(CB_GU, 1);
        SOPS_INIT();
        if (w_bits) {
            SOPS(0, sfpu_mk::swiglu_body<true>, w_bits, tiny);
        } else {
            SOPS(0, sfpu_mk::swiglu_body<false>, 0u, tiny);
        }
        tile_regs_commit();
        pack_one(CB_H);
    }
}

// Routed MX w13 SwiGLU from 4 partial pages [gate_0, gate_1, up_0, up_1] in CB_GU (sums 2x80=160 K-tiles per proj)
template <uint32_t CB_GU, uint32_t CB_H>
inline void op_swiglu2(uint32_t w_bits) {
    reconfig_full_operand_srca(CB_GU);
    pack_reconfig_data_format<true>(CB_H);
    copy_init(CB_GU);
    tile_regs_acquire();
    const uint32_t dst_map[4] = {0u, 2u, 1u, 3u};
    for (uint32_t i = 0; i < 4; ++i) {
        cb_wait_front(CB_GU, 1);
        dmk_copy_fp32(CB_GU, 0, dst_map[i]);
        cb_pop_front(CB_GU, 1);
    }
    add_binary_tile_init();
    add_binary_tile(0, 2, 0);
    add_binary_tile(1, 3, 1);
    SOPS_INIT();
    SOPS(0, sfpu_mk::swiglu_body<true>, w_bits, 1u);
    tile_regs_commit();
    pack_one(CB_H);
}

template <uint32_t CB, uint32_t CAP>
inline void op_pop_rem(uint32_t used) {
    if (used < CAP) {
        const uint32_t rem = CAP - used;
        cb_wait_front(CB, rem);
        cb_pop_front(CB, rem);
    }
}

// Fixed-order reduction (1-page-at-a-time pop so every CB_P is 100% wraparound-safe across arbitrary page offsets!):
// - stride_major == 0: reduces `nslot` consecutive pages per output tile.
// - stride_major == 1: CB_P holds [nslot][ntiles] (ntiles <= 3, e.g. 6 experts x nn w2 cols) and sums s = 0..nslot-1.
template <uint32_t CB_P, uint32_t CB_O>
inline void op_reduce_parts(uint32_t ntiles, uint32_t nslot, uint32_t stride_major = 0) {
    reconfig_full_operand_srca(CB_P);
    pack_reconfig_data_format<true>(CB_O);
    copy_init(CB_P);
    if (stride_major && ntiles <= 3u) {
        tile_regs_acquire();
        for (uint32_t t = 0; t < ntiles; ++t) {
            cb_wait_front(CB_P, 1);
            dmk_copy_fp32(CB_P, 0, t);
            cb_pop_front(CB_P, 1);
        }
        for (uint32_t s = 1; s < nslot; ++s) {
            for (uint32_t t = 0; t < ntiles; ++t) {
                cb_wait_front(CB_P, 1);
                copy_init(CB_P);
                dmk_copy_fp32(CB_P, 0, 3u);
                cb_pop_front(CB_P, 1);
                add_binary_tile_init();
                add_binary_tile(t, 3u, t);
            }
        }
        tile_regs_commit();
        pack_n(CB_O, ntiles);
    } else {
        for (uint32_t t = 0u; t < ntiles; ++t) {
            tile_regs_acquire();
            cb_wait_front(CB_P, 1);
            copy_init(CB_P);
            dmk_copy_fp32(CB_P, 0, 0u);
            cb_pop_front(CB_P, 1);
            uint32_t s = 1u;
            while (s < nslot) {
                const uint32_t batch = (nslot - s) < 3u ? (nslot - s) : 3u;
                if (s > 1u) {
                    copy_init(CB_P);
                }
                for (uint32_t k = 0u; k < batch; ++k) {
                    cb_wait_front(CB_P, 1);
                    dmk_copy_fp32(CB_P, 0, 1u + k);
                    cb_pop_front(CB_P, 1);
                }
                add_binary_tile_init();
                for (uint32_t k = 0u; k < batch; ++k) {
                    add_binary_tile(0u, 1u + k, 0u);
                }
                s += batch;
            }
            tile_regs_commit();
            pack_one(CB_O);
        }
    }
}

// Fused reduction + Float32 -> Float16_b typecast directly in Dst[0..1] before packing to CB_O (pairs 2 tiles per Dst acquire).
template <uint32_t CB_P, uint32_t CB_O>
inline void op_reduce_parts_bf16(uint32_t ntiles, uint32_t nslot) {
    reconfig_full_operand_srca(CB_P);
    pack_reconfig_data_format<true>(CB_O);
    uint32_t t = 0u;
    for (; t + 1u < ntiles; t += 2u) {
        tile_regs_acquire();
        // Tile t into Dst[0] using Dst[1..3] (batch <= 3), identical left-to-right s=0..nslot-1 summation
        cb_wait_front(CB_P, 1);
        copy_init(CB_P);
        dmk_copy_fp32(CB_P, 0, 0u);
        cb_pop_front(CB_P, 1);
        uint32_t s = 1u;
        while (s < nslot) {
            const uint32_t batch = (nslot - s) < 3u ? (nslot - s) : 3u;
            if (s > 1u) {
                copy_init(CB_P);
            }
            for (uint32_t k = 0u; k < batch; ++k) {
                cb_wait_front(CB_P, 1);
                dmk_copy_fp32(CB_P, 0, 1u + k);
                cb_pop_front(CB_P, 1);
            }
            add_binary_tile_init();
            for (uint32_t k = 0u; k < batch; ++k) {
                add_binary_tile(0u, 1u + k, 0u);
            }
            s += batch;
        }

        // Tile t+1 into Dst[1] using Dst[2..3] (batch <= 2), preserving Dst[0]
        cb_wait_front(CB_P, 1);
        copy_init(CB_P);
        dmk_copy_fp32(CB_P, 0, 1u);
        cb_pop_front(CB_P, 1);
        s = 1u;
        while (s < nslot) {
            const uint32_t batch = (nslot - s) < 2u ? (nslot - s) : 2u;
            if (s > 1u) {
                copy_init(CB_P);
            }
            for (uint32_t k = 0u; k < batch; ++k) {
                cb_wait_front(CB_P, 1);
                dmk_copy_fp32(CB_P, 0, 2u + k);
                cb_pop_front(CB_P, 1);
            }
            add_binary_tile_init();
            for (uint32_t k = 0u; k < batch; ++k) {
                add_binary_tile(1u, 2u + k, 1u);
            }
            s += batch;
        }

        typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
        typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(0u);
        typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(1u);
        tile_regs_commit();
        pack_n(CB_O, 2u);
    }
    if (t < ntiles) {
        tile_regs_acquire();
        cb_wait_front(CB_P, 1);
        copy_init(CB_P);
        dmk_copy_fp32(CB_P, 0, 0u);
        cb_pop_front(CB_P, 1);
        uint32_t s = 1u;
        while (s < nslot) {
            const uint32_t batch = (nslot - s) < 3u ? (nslot - s) : 3u;
            if (s > 1u) {
                copy_init(CB_P);
            }
            for (uint32_t k = 0u; k < batch; ++k) {
                cb_wait_front(CB_P, 1);
                dmk_copy_fp32(CB_P, 0, 1u + k);
                cb_pop_front(CB_P, 1);
            }
            add_binary_tile_init();
            for (uint32_t k = 0u; k < batch; ++k) {
                add_binary_tile(0u, 1u + k, 0u);
            }
            s += batch;
        }
        typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
        typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(0u);
        tile_regs_commit();
        pack_one(CB_O);
    }
}

// Sum first `nslot` (1..8) bf16 32x32 tiles out of an 8-page R_AR_RING slot in CB_P into 1 fp32 32x32 tile in CB_O,
// popping all 8 pages of CB_P so the 4-slot (32-page) ring stays phase-locked to R_AR_RING_STRIDE (16384 B).
template <uint32_t CB_P, uint32_t CB_O>
inline void op_ar_sum_bf16(uint32_t nslot) {
    reconfig_full_operand_srca(CB_P);
    pack_reconfig_data_format<true>(CB_O);
    copy_init(CB_P);
    cb_wait_front(CB_P, 8u);
    tile_regs_acquire();
    for (uint32_t s = 0u; s < nslot; ++s) {
        copy_tile(CB_P, s, s);
    }
    if (nslot > 1u) {
        add_binary_tile_init();
        for (uint32_t s = 1u; s < nslot; ++s) {
            add_binary_tile(0u, s, 0u);
        }
    }
    tile_regs_commit();
    cb_pop_front(CB_P, 8u);
    pack_one(CB_O);
}

// ---------------------------------------------------------------------------------------------------------------
// Role R: Residual hub ops (1024-dim slice = 1 dense 32x32 tile per copy c=0..3; dst_full_sync_en = true -> 8 Dst tiles)
// ---------------------------------------------------------------------------------------------------------------
// Computes sum(x^2) across all 4 copies on this hub (4 bf16 32x32 tiles in CB_X, kept in place or popped per pop_x)
// and packs 1 fp32 tile whose element [0] holds the hub's partial sumsq.
template <uint32_t CB_X, uint32_t CB_STAT>
inline void op_hub_sumsq(uint32_t nt, uint32_t pop_x) {
    reconfig_full_operand_srca(CB_X);
    pack_reconfig_data_format<true>(CB_STAT);
    copy_init(CB_X);
    cb_wait_front(CB_X, nt);
    tile_regs_acquire();
    for (uint32_t t = 0; t < nt; ++t) {
        copy_tile(CB_X, t, t);
    }
    SOPS_INIT();
    MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu_mk::sumsq_hub_body, 0, VectorMode::RC_custom, nt)));
    tile_regs_commit();
    if (pop_x) {
        cb_pop_front(CB_X, nt);
    }
    pack_one(CB_STAT);
}

// Fused Role R pre-collapse + dual sumsq: reads 4 bf16 residual tiles in CB_X (without popping CB_X!),
// computes sx = sum_{c=0..3} sumsq(X_c), collapses h = hc_pre(X, pre_mix) into Dst[0], computes sh = sumsq(h),
// packs Dst[0] (bf16) to CB_H, and packs Dst[4] (fp32: word[0] = sx, word[1] = sh) to CB_STAT!
template <uint32_t CB_X, uint32_t CB_H, uint32_t CB_STAT>
inline void op_hub_pre_sumsq(uint32_t coef_addr) {
    const volatile uint32_t* p = reinterpret_cast<const volatile uint32_t*>(coef_addr);
    const uint32_t p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
    reconfig_full_operand_srca(CB_X);
    copy_init(CB_X);
    cb_wait_front(CB_X, 4);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) {
        copy_tile(CB_X, c, c);
    }
    SOPS_INIT();
#ifdef TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(
        [](uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3) {
            sfpi::dst_reg[4 * sops::TILE + 0] = sops::tile_sumsq(0);
#pragma GCC unroll 0
            for (int c = 1; c < 4; ++c) {
                sfpi::vFloat p = sops::tile_sumsq(c * sops::TILE);
                sfpi::dst_reg[4 * sops::TILE + 0] = sfpi::vFloat(sfpi::dst_reg[4 * sops::TILE + 0]) + p;
            }
            sops::hc_pre(c0, c1, c2, c3);
            sfpi::dst_reg[4 * sops::TILE + 1] = sops::tile_sumsq(0);
        },
        0, VectorMode::RC_custom, p0, p1, p2, p3);
#endif
    tile_regs_commit();
    cb_reserve_back(CB_H, 1);
    cb_reserve_back(CB_STAT, 1);
    tile_regs_wait();
    pack_reconfig_data_format<true>(CB_H);
    pack_tile(0, CB_H);
    pack_reconfig_data_format<true>(CB_STAT);
    pack_tile(4, CB_STAT);
    tile_regs_release();
    cb_push_back(CB_H, 1);
    cb_push_back(CB_STAT, 1);
}

// Lookahead Role R pre-collapse during Attn(L): q[i] = sum_j comb_attn[i,j] * a_pre[j],
// collapsing CB_X -> CB_H (bf16) without popping CB_X, and packing (0, sumsq(h)) -> CB_STAT (fp32).
template <uint32_t CB_X, uint32_t CB_H, uint32_t CB_STAT>
inline void op_hub_pred_sumsq(uint32_t coef_addr) {
#ifdef TRISC_MATH
    const volatile uint32_t* p = reinterpret_cast<const volatile uint32_t*>(coef_addr);
    auto u2f = [](uint32_t u) -> float {
        union { uint32_t u; float f; } c{u};
        return c.f;
    };
    auto f2u = [](float f) -> uint32_t {
        union { float f; uint32_t u; } c{f};
        return c.u;
    };
    const float ap0 = u2f(p[0]), ap1 = u2f(p[1]), ap2 = u2f(p[2]), ap3 = u2f(p[3]);
    uint32_t q[4];
    for (uint32_t i = 0; i < 4u; ++i) {
        const volatile uint32_t* row = p + 8u + 4u * i;
        q[i] = f2u(u2f(row[0]) * ap0 + u2f(row[1]) * ap1 + u2f(row[2]) * ap2 + u2f(row[3]) * ap3);
    }
#endif
    reconfig_full_operand_srca(CB_X);
    copy_init(CB_X);
    cb_wait_front(CB_X, 4);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) {
        copy_tile(CB_X, c, c);
    }
    SOPS_INIT();
#ifdef TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(
        [](uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3) {
            sfpi::dst_reg[4 * sops::TILE + 0] = 0.0f;
            sops::hc_pre(c0, c1, c2, c3);
            sfpi::dst_reg[4 * sops::TILE + 1] = sops::tile_sumsq(0);
        },
        0, VectorMode::RC_custom, q[0], q[1], q[2], q[3]);
#endif
    tile_regs_commit();
    cb_reserve_back(CB_H, 1);
    cb_reserve_back(CB_STAT, 1);
    tile_regs_wait();
    pack_reconfig_data_format<true>(CB_H);
    pack_tile(0, CB_H);
    pack_reconfig_data_format<true>(CB_STAT);
    pack_tile(4, CB_STAT);
    tile_regs_release();
    cb_push_back(CB_H, 1);
    cb_push_back(CB_STAT, 1);
}

// hc_pre: CB_X holds 4 bf16 32x32 tiles (c=0..3); pre[0..3] read from coef_addr[0..3]. Packs 1 bf16 32x32 tile to CB_O.
template <uint32_t CB_X, uint32_t CB_O>
inline void op_hc_pre(uint32_t coef_addr, uint32_t pop_x = 0) {
    const volatile uint32_t* p = reinterpret_cast<const volatile uint32_t*>(coef_addr);
    const uint32_t p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
    reconfig_full_operand_srca(CB_X);
    pack_reconfig_data_format<true>(CB_O);
    copy_init(CB_X);
    cb_wait_front(CB_X, 4);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) {
        copy_tile(CB_X, c, c);
    }
    SOPS_INIT();
    SOPS(0, sops::hc_pre, p0, p1, p2, p3);
    tile_regs_commit();
    if (pop_x) {
        cb_pop_front(CB_X, 4);
    }
    pack_one(CB_O);
}

// hc_post: CB_Y holds 1 fp32 32x32 tile (summed sublayer output y), CB_X holds 4 bf16 32x32 tiles (residual R0..R3).
// coef_addr holds [pre[4], post[4], comb[16]] (24 fp32 words). Updates all 4 copies in Dst[5,6,7,0] and packs 4 bf16
// tiles to CB_O; pops CB_Y (1) and CB_X (4).
template <uint32_t CB_Y, uint32_t CB_X, uint32_t CB_O>
inline void op_hc_post(uint32_t coef_addr) {
#ifdef TRISC_MATH
    const volatile uint32_t* cf = reinterpret_cast<const volatile uint32_t*>(coef_addr);
    uint32_t post[4], comb[16];
    for (uint32_t j = 0; j < 4; ++j) post[j] = cf[4 + j];
    for (uint32_t i = 0; i < 16; ++i) comb[i] = cf[8 + i];
#else
    (void)coef_addr;
#endif

    cb_wait_front(CB_Y, 1);
    cb_wait_front(CB_X, 4);
    tile_regs_acquire();
    reconfig_full_operand_srca(CB_Y);
    copy_init(CB_Y);
    dmk_copy_fp32(CB_Y, 0, 0);
    reconfig_full_operand_srca(CB_X);
    copy_init(CB_X);
    for (uint32_t c = 0; c < 4; ++c) {
        copy_tile(CB_X, c, 1 + c);
    }
    // Cast sublayer output y in Dst[0] to bf16-exact fp32 to match dsv41/tt/mhc.py (y arrives as bf16 in reference)
    typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
    typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(0);
    SOPS_INIT();
    // dsv41/tt/mhc.py:66: out_j = post_j * y + sum_i comb[i, j] * residual_i (column j of comb = comb[0+j, 4+j, 8+j, 12+j])
    SOPS(0, sops::hc_post, 5u, post[0], comb[0], comb[4], comb[8], comb[12]);
    SOPS(0, sops::hc_post, 6u, post[1], comb[1], comb[5], comb[9], comb[13]);
    SOPS(0, sops::hc_post, 7u, post[2], comb[2], comb[6], comb[10], comb[14]);
    SOPS(0, sops::hc_post, 0u, post[3], comb[3], comb[7], comb[11], comb[15]);
    tile_regs_commit();
    cb_pop_front(CB_Y, 1);
    cb_pop_front(CB_X, 4);

    pack_reconfig_data_format<true>(CB_O);
    cb_reserve_back(CB_O, 4);
    tile_regs_wait();
    pack_tile(5, CB_O);
    pack_tile(6, CB_O);
    pack_tile(7, CB_O);
    pack_tile(0, CB_O);
    tile_regs_release();
    cb_push_back(CB_O, 4);
}

// Engram step 1 (per hub): compute partial (hh_c, kk_c, hwk_c) for c=0..3 from CB_X (4 bf16 tiles, kept),
// CB_KV (5 bf16 tiles: key0..3, val, kept), and CB_QK (4 fp32 tiles: qk0..3, popped) -> pack Dst[4] to CB_STAT.
template <uint32_t CB_X, uint32_t CB_KV, uint32_t CB_QK, uint32_t CB_STAT>
inline void op_engram_stats() {
    cb_wait_front(CB_X, 4);
    cb_wait_front(CB_KV, 5);
    cb_wait_front(CB_QK, 4);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) {
        reconfig_full_operand_srca(CB_X);
        copy_init(CB_X);
        copy_tile(CB_X, c, 0);
        reconfig_full_operand_srca(CB_KV);
        copy_init(CB_KV);
        copy_tile(CB_KV, c, 1);
        reconfig_full_operand_srca(CB_QK);
        copy_init(CB_QK);
        dmk_copy_fp32(CB_QK, c, 2u);
        SOPS_INIT();
        SOPS(0, sops::engram_accum, c, 1u);
    }
    tile_regs_commit();
    cb_pop_front(CB_QK, 4);
    pack_reconfig_data_format<true>(CB_STAT);
    cb_reserve_back(CB_STAT, 1);
    tile_regs_wait();
    pack_tile(4, CB_STAT);
    tile_regs_release();
    cb_push_back(CB_STAT, 1);
}

template <uint32_t CB_IN, uint32_t CB_O>
inline void op_copy(uint32_t ntiles);

// Engram step 2 (per hub): CB_STAT holds global (hh_c, kk_c, hwk_c) in tile 0 vectors 3c+0..2 -> computes gate_0..3
// on SFPU into CB_G_TMP, reads scalar gate bits via read_tile_value (k08_ops.cpp:448-468), and applies
// x_c' = rne_bf16(x_c + gate_c * val) through CB_H_TMP -> CB_O!
template <uint32_t CB_X, uint32_t CB_KV, uint32_t CB_STAT, uint32_t CB_G_TMP, uint32_t CB_H_TMP, uint32_t CB_O>
inline void op_engram_apply() {
    cb_wait_front(CB_STAT, 1);
    cb_wait_front(CB_X, 4);
    cb_wait_front(CB_KV, 5);
    tile_regs_acquire();
    reconfig_full_operand_srca(CB_STAT);
    copy_init(CB_STAT);
    dmk_copy_fp32(CB_STAT, 0, 4);
    SOPS_INIT();
    for (uint32_t c = 0; c < 4; ++c) {
        SOPS(0, sops::engram_gate, c, F32_INV_5120, F32_EPS_RMS, F32_RSQRT_5120, F32_CLAMP_1E6);
    }
    tile_regs_commit();
    cb_pop_front(CB_STAT, 1);
    pack_reconfig_data_format<true>(CB_G_TMP);
    cb_reserve_back(CB_G_TMP, 1);
    tile_regs_wait();
    pack_tile(5, CB_G_TMP);
    tile_regs_release();
    cb_push_back(CB_G_TMP, 1);

    cb_wait_front(CB_G_TMP, 1);
    uint32_t gates[4] = {0, 0, 0, 0};
    for (uint32_t c = 0; c < 4; ++c) {
        gates[c] = read_tile_value(CB_G_TMP, 0, 64 * c);
    }
    (void)gates;
    cb_pop_front(CB_G_TMP, 1);

    pack_reconfig_data_format<true>(CB_H_TMP);
    for (uint32_t c = 0; c < 4; ++c) {
        tile_regs_acquire();
        reconfig_full_operand_srca(CB_X);
        copy_init(CB_X);
        copy_tile(CB_X, c, 0);
        reconfig_full_operand_srca(CB_KV);
        copy_init(CB_KV);
        copy_tile(CB_KV, 4, 1);
        SOPS_INIT();
        SOPS(0, sops::engram_apply, gates[c]);
        tile_regs_commit();
        pack_one(CB_H_TMP);
    }
    cb_pop_front(CB_X, 4);
    cb_pop_front(CB_KV, 5);

    op_copy<CB_H_TMP, CB_O>(4);
}

// RMSNorm: supports both local stats (ext_rstd_bits == 0: computes rsqrt(mean(x^2)+eps) over nt tiles in CB_X)
// and external global rstd (ext_rstd_bits != 0: e.g. 5-hub 5120-dim RMSNorm on R0..R4 where BRISC passes rstd in CR_A!).
template <uint32_t CB_X, uint32_t CB_G, uint32_t CB_O, bool X_IS_FP32 = false>
inline void op_rmsnorm(uint32_t nt, uint32_t inv_n_or_rstd, uint32_t eps_bits, bool use_ext_rstd = false) {
    pack_reconfig_data_format<true>(CB_O);
    tile_regs_acquire();
    reconfig_full_operand_srca(CB_X);
    copy_init(CB_X);
    for (uint32_t t = 0; t < nt; ++t) {
        cb_wait_front(CB_X, 1);
        if constexpr (X_IS_FP32) {
            dmk_copy_fp32(CB_X, 0, t);
        } else {
            copy_tile(CB_X, 0, t);
        }
        cb_pop_front(CB_X, 1);
    }
    SOPS_INIT();
    if (use_ext_rstd) {
#ifdef TRISC_MATH
        _llk_math_eltwise_unary_sfpu_params_(
            [](uint32_t r_bits) { sfpi::dst_reg[7 * sops::TILE + 1] = sops::f32c(r_bits); },
            0, VectorMode::RC_custom, inv_n_or_rstd);
#endif
    } else {
        SOPS(0, sops::rmsnorm_stats, nt, inv_n_or_rstd, eps_bits ? eps_bits : F32_EPS_RMS);
    }
    reconfig_full_operand_srca(CB_G);
    copy_init(CB_G);
    SOPS_INIT();
    for (uint32_t t = 0; t < nt; ++t) {
        cb_wait_front(CB_G, 1);
        dmk_copy_fp32(CB_G, 0, nt);
        cb_pop_front(CB_G, 1);
        SOPS(0, sops::rmsnorm_apply, t, nt);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < nt; ++t) {
        cb_reserve_back(CB_O, 1);
        pack_tile(t, CB_O);
        cb_push_back(CB_O, 1);
    }
    tile_regs_release();
}

template <uint32_t CB_IN, uint32_t CB_O>
inline void op_typecast(uint32_t ntiles) {
    reconfig_full_operand_srca(CB_IN);
    pack_reconfig_data_format<true>(CB_O);
    uint32_t done = 0u;
    while (done < ntiles) {
        const uint32_t chunk = (ntiles - done) < 4u ? (ntiles - done) : 4u;
        tile_regs_acquire();
        copy_init(CB_IN);
        for (uint32_t i = 0u; i < chunk; ++i) {
            cb_wait_front(CB_IN, 1);
            dmk_copy_fp32(CB_IN, 0, i);
            cb_pop_front(CB_IN, 1);
        }
        typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
        for (uint32_t i = 0u; i < chunk; ++i) {
            typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(i);
        }
        tile_regs_commit();
        pack_n(CB_O, chunk);
        done += chunk;
    }
}

template <uint32_t CB_IN, uint32_t CB_O>
inline void op_mul_typecast(uint32_t ntiles, uint32_t scale_bits) {
    reconfig_full_operand_srca(CB_IN);
    pack_reconfig_data_format<true>(CB_O);
    uint32_t done = 0u;
    while (done < ntiles) {
        const uint32_t chunk = (ntiles - done) < 4u ? (ntiles - done) : 4u;
        tile_regs_acquire();
        copy_init(CB_IN);
        for (uint32_t i = 0u; i < chunk; ++i) {
            cb_wait_front(CB_IN, 1);
            dmk_copy_fp32(CB_IN, 0, i);
            cb_pop_front(CB_IN, 1);
        }
        binop_with_scalar_tile_init();
        for (uint32_t i = 0u; i < chunk; ++i) {
            mul_unary_tile(i, scale_bits);
        }
        typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
        for (uint32_t i = 0u; i < chunk; ++i) {
            typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(i);
        }
        tile_regs_commit();
        pack_n(CB_O, chunk);
        done += chunk;
    }
}

// Role R0: combine 5 hubs' partial sumsq tiles in CB_AR8 (vec 0 = sumsq_x, vec 1 = sumsq_h) in exact hub order 0..4,
// then compute rstd_x = rsqrt(tot_x / 20480 + eps) in vec 0 and rstd_h = rsqrt(tot_h / 5120 + eps) in vec 1 on SFPU!
template <uint32_t CB_P, uint32_t CB_O>
inline void op_r0_rstd(uint32_t eps_bits = 0) {
    const uint32_t eps = eps_bits ? eps_bits : F32_EPS_RMS;
    reconfig_full_operand_srca(CB_P);
    pack_reconfig_data_format<true>(CB_O);
    copy_init(CB_P);
    tile_regs_acquire();
    cb_wait_front(CB_P, 1);
    dmk_copy_fp32(CB_P, 0, 0);
    cb_pop_front(CB_P, 1);
    for (uint32_t s = 1; s < 5; ++s) {
        cb_wait_front(CB_P, 1);
        copy_init(CB_P);
        dmk_copy_fp32(CB_P, 0, 1u);
        cb_pop_front(CB_P, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1u, 0);
    }
    SOPS_INIT();
#ifdef TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(
        [](uint32_t inv_x, uint32_t inv_h, uint32_t ep) {
            sops::load_sqrt_consts();
            sfpi::vFloat epv = sops::f32c(ep);
            sfpi::vFloat sx = sfpi::dst_reg[0];
            sfpi::dst_reg[0] = sops::rsqrt(sx * sops::f32c(inv_x) + epv);
            sfpi::vFloat sh = sfpi::dst_reg[1];
            sfpi::dst_reg[1] = sops::rsqrt(sh * sops::f32c(inv_h) + epv);
        },
        0, VectorMode::RC_custom, F32_INV_20480, F32_INV_5120, eps);
#endif
    tile_regs_commit();
    pack_one(CB_O);
}

// ---------------------------------------------------------------------------------------------------------------
// Role M: Quad-plane Sinkhorn across all 6 tiles in Dst[0..5] simultaneously (dst_full_sync_en = true on Role M!)
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t CB_M, uint32_t CB_O>
inline void op_sinkhorn(uint32_t iters, uint32_t rstd_bits = 0) {
#ifdef TRISC_MATH
    const uint32_t arena = get_arg_val<uint32_t>(RT_ARENA);
    volatile const uint32_t* params = reinterpret_cast<volatile const uint32_t*>(arena + mk41::m::OFF_hc_params);
    uint32_t P[28];
    for (uint32_t i = 0; i < 28; ++i) {
        P[i] = params[i];
    }
#endif
    reconfig_full_operand_srca(CB_M);
    pack_reconfig_data_format<true>(CB_O);
    copy_init(CB_M);
    const uint32_t it = iters ? iters : 20u;
    cb_reserve_back(CB_O, 6);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 6; ++t) {
        cb_wait_front(CB_M, 1);
        dmk_copy_fp32(CB_M, 0, t);
        cb_pop_front(CB_M, 1);
    }
    if (rstd_bits) {
        binop_with_scalar_tile_init();
        for (uint32_t t = 0; t < 6; ++t) {
            mul_unary_tile(t, rstd_bits);
        }
    }
    SOPS_INIT();
    SOPS(0, sops::sinkhorn, 1u, it, (const uint32_t*)P);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < 6; ++t) {
        pack_tile(t, CB_O);
    }
    tile_regs_release();
    cb_push_back(CB_O, 6);
}

// ---------------------------------------------------------------------------------------------------------------
// Role S: Router scores s = sqrt(softplus(l)), key = s + bias; and top-6 weight renormalization
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t CB_L, uint32_t CB_O>
inline void op_router_score(uint32_t ntiles) {
    reconfig_full_operand_srca(CB_L);
    pack_reconfig_data_format<true>(CB_O);
    for (uint32_t base = 0; base < ntiles; base += 2) {
        const uint32_t chunk = (ntiles - base >= 2) ? 2 : (ntiles - base);
        const uint32_t n2 = chunk * 2;
        tile_regs_acquire();
        copy_init(CB_L);
        for (uint32_t i = 0; i < n2; ++i) {
            cb_wait_front(CB_L, 1);
            dmk_copy_fp32(CB_L, 0, i);
            cb_pop_front(CB_L, 1);
        }
        softplus_tile_init();
        for (uint32_t i = 0; i < chunk; ++i) {
            softplus_tile(2 * i, F32_ONE, F32_ONE, F32_TWENTY);
        }
        sqrt_tile_init();
        for (uint32_t i = 0; i < chunk; ++i) {
            sqrt_tile(2 * i);
        }
        add_binary_tile_init();
        for (uint32_t i = 0; i < chunk; ++i) {
            add_binary_tile(2 * i, 2 * i + 1, 2 * i + 1);
        }
        tile_regs_commit();
        pack_n(CB_O, n2);
    }
}

template <uint32_t CB_IN32, uint32_t CB_OUT32>
inline void op_router_score_384_dense() {
    reconfig_full_operand_srca(CB_IN32);
    pack_reconfig_data_format<true>(CB_OUT32);
    copy_init(CB_IN32);
    cb_wait_front(CB_IN32, 2u);
    tile_regs_acquire();
    dmk_copy_fp32(CB_IN32, 0u, 0u);
    dmk_copy_fp32(CB_IN32, 1u, 1u);
    cb_pop_front(CB_IN32, 2u);
    softplus_tile_init();
    softplus_tile(0u, F32_ONE, F32_ONE, F32_TWENTY);
    sqrt_tile_init();
    sqrt_tile(0u);
    add_binary_tile_init();
    add_binary_tile(0u, 1u, 1u);
    tile_regs_commit();
    pack_n(CB_OUT32, 2u);
}

template <uint32_t CB_S, uint32_t CB_O>
inline void op_router_renorm() {
    reconfig_full_operand_srca(CB_S);
    pack_reconfig_data_format<true>(CB_O);
    copy_init(CB_S);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 6; ++k) {
        cb_wait_front(CB_S, 1);
        dmk_copy_fp32(CB_S, 0, k);
        cb_pop_front(CB_S, 1);
    }
    SOPS_INIT();
#ifdef TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(
        [](uint32_t eps_b, uint32_t sc_b) {
            sops::load_recip_consts();
            sfpi::vFloat s = sfpi::dst_reg[0 * sops::TILE];
            for (int k = 1; k < 6; ++k) {
                s = s + sfpi::vFloat(sfpi::dst_reg[k * sops::TILE]);
            }
            sfpi::vFloat r = sops::recip(s + sops::f32c(eps_b));
            sfpi::vFloat rs = sops::f32c(sc_b);
            for (int k = 0; k < 6; ++k) {
                sfpi::vFloat w = sfpi::vFloat(sfpi::dst_reg[k * sops::TILE]) * r;
                sfpi::dst_reg[k * sops::TILE] = w * rs;
            }
        },
        0, VectorMode::RC_custom, F32_EPS_RMS, F32_ROUTE_SCALE);
#endif
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t k = 0; k < 6; ++k) {
        cb_reserve_back(CB_O, 1);
        pack_tile(k, CB_O);
        cb_push_back(CB_O, 1);
    }
    tile_regs_release();
}

// ---------------------------------------------------------------------------------------------------------------
// Forward / Inverse RoPE on [1x32] tiles (CB_X: fp32 u2d or bf16, CB_CS: 2 fp32 u2d tiles cos & sin -> CB_O: bf16)
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t CB_X, uint32_t CB_CS, uint32_t CB_O, bool X_IS_FP32 = true>
inline void op_rope(uint32_t ntiles, uint32_t inverse = 0, uint32_t shared_cs = 0) {
    pack_reconfig_data_format<true>(CB_O);
    if constexpr (X_IS_FP32) {
        reconfig_full_operand_srca(CB_X);
        copy_init(CB_X);
        SOPS_INIT();
    }
    if (shared_cs) {
        cb_wait_front(CB_CS, 4);
    }
    for (uint32_t t = 0; t < ntiles; ++t) {
        tile_regs_acquire();
        if constexpr (!X_IS_FP32) {
            reconfig_full_operand_srca(CB_X);
            copy_init(CB_X);
        }
        cb_wait_front(CB_X, 1);
        if constexpr (X_IS_FP32) {
            dmk_copy_fp32(CB_X, 0, 0);
        } else {
            copy_tile(CB_X, 0, 0);
        }
        cb_pop_front(CB_X, 1);
        if constexpr (!X_IS_FP32) {
            reconfig_full_operand_srca(CB_CS);
            copy_init(CB_CS);
        }
        if (shared_cs) {
            const uint32_t cs_idx = (t & 1u) * 2u;
            dmk_copy_fp32(CB_CS, cs_idx, 1);
            dmk_copy_fp32(CB_CS, cs_idx + 1u, 2);
        } else {
            cb_wait_front(CB_CS, 1);
            dmk_copy_fp32(CB_CS, 0, 1);
            cb_pop_front(CB_CS, 1);
            cb_wait_front(CB_CS, 1);
            dmk_copy_fp32(CB_CS, 0, 2);
            cb_pop_front(CB_CS, 1);
        }
        if constexpr (!X_IS_FP32) {
            SOPS_INIT();
        }
        if (inverse) {
            SOPS(0, sops::rope<true>);
        } else {
            SOPS(0, sops::rope<false>);
        }
        tile_regs_commit();
        pack_one(CB_O);
    }
    if (shared_cs) {
        cb_pop_front(CB_CS, 4);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Role Q: Compressor pooling + RMSNorm (idx_kernel.cpp:155-186, dense [32x32] tiles holding 512 dims in faces 0..1)
//   - is_r1 == 0 (ratio=2, L2/L8/L14): CB_CMP_IN pushes 5 fp32 tiles (sc0, sc1, kv0, kv1, norm_w) -> Dst[2] to CB_O.
//   - is_r1 == 1 (ratio=1, L20):       CB_CMP_IN pushes 2 fp32 tiles (kv_f32, norm_w) -> rne_bf16 + cmp_r1 -> CB_O.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t CB_CMP_IN, uint32_t CB_O>
inline void op_pair_softmax(uint32_t is_r1, uint32_t eps_bits) {
    const uint32_t eps = eps_bits ? eps_bits : F32_EPS_RMS;
    reconfig_full_operand_srca(CB_CMP_IN);
    copy_init(CB_CMP_IN);
    pack_reconfig_data_format<true>(CB_O);
    if (is_r1) {
        tile_regs_acquire();
        cb_wait_front(CB_CMP_IN, 1);
        dmk_copy_fp32(CB_CMP_IN, 0, 1);
        cb_pop_front(CB_CMP_IN, 1);
        cb_wait_front(CB_CMP_IN, 1);
        dmk_copy_fp32(CB_CMP_IN, 0, 4);
        cb_pop_front(CB_CMP_IN, 1);
        idx::idx_sfpu_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu_mk::rne_tile1_body, 0, VectorMode::RC_custom)));
        idx::cmp_r1_sfpu(F32_INV_512, eps);
        tile_regs_commit();
        cb_reserve_back(CB_O, 1);
        tile_regs_wait();
        pack_tile(2, CB_O);
        tile_regs_release();
        cb_push_back(CB_O, 1);
    } else {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 5; ++i) {
            cb_wait_front(CB_CMP_IN, 1);
            dmk_copy_fp32(CB_CMP_IN, 0, i);
            cb_pop_front(CB_CMP_IN, 1);
        }
        idx::idx_sfpu_init();
        idx::cmp_r2_sfpu(F32_INV_512, eps);
        tile_regs_commit();
        cb_reserve_back(CB_O, 1);
        tile_regs_wait();
        pack_tile(2, CB_O);
        tile_regs_release();
        cb_push_back(CB_O, 1);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Role W: Bit-exact 32x32 residue-8 split-HiFi2 Indexer scoring (matches mk/kernels/indexer/idx_kernel.cpp:88-145)
// ---------------------------------------------------------------------------------------------------------------
inline void op_index_score_full(uint32_t n_tiles_32) {
    constexpr uint32_t CB_KVR   = mk41::w::CB_ik_stage;
    constexpr uint32_t CB_K     = w_ext::CB_IK_TIL;
    constexpr uint32_t CB_Q0    = w_ext::CB_QEXP0;
    constexpr uint32_t CB_W     = w_ext::CB_W_IDX;
    constexpr uint32_t CB_SCORE = w_ext::CB_IDX_SC;

    cb_wait_front(CB_Q0, 8);
    cb_wait_front(CB_W, 1);
    for (uint32_t t = 0; t < n_tiles_32; ) {
        const uint32_t rem = n_tiles_32 - t;
        const uint32_t chunk = (rem >= 8u) ? 8u : rem;

        reconfig_full_operand_srca(CB_KVR);
        pack_reconfig_data_format<true>(CB_K);
        tilize_init(CB_KVR, 4, CB_K);
        for (uint32_t b = 0; b < chunk; ++b) {
            cb_wait_front(CB_KVR, 4);
            cb_reserve_back(CB_K, 4);
            tilize_block(CB_KVR, 4, CB_K);
            cb_push_back(CB_K, 4);
            cb_pop_front(CB_KVR, 4);
        }
        tilize_uninit(CB_KVR, CB_K);

        cb_wait_front(CB_K, 4u * chunk);
        reconfig_full_operand<SrcOrder::Reverse>(CB_Q0, CB_K);
        pack_reconfig_data_format<true>(CB_SCORE);
        for (uint32_t b = 0; b < chunk; ++b) {
            tile_regs_acquire();
            mm_init<MathFidelity::HiFi2>(CB_Q0, CB_K, 1, 1, 1, 4);
            for (uint32_t kt = 0; kt < 4u; ++kt) {
                mm_block<MathFidelity::HiFi2>(CB_Q0, CB_K, 2u * kt + 0u, kt, 0, 1, 1, 4);
                mm_block<MathFidelity::HiFi2>(CB_Q0, CB_K, 2u * kt + 1u, kt, 0, 1, 1, 4);
            }
            reconfig_full_operand_srca(CB_W);
            copy_init(CB_W);
            copy_tile(CB_W, 0, 3);
            idx::idx_sfpu_init();
            idx::idx_score_sfpu_fast();
            tile_regs_commit();

            cb_reserve_back(CB_SCORE, 1);
            tile_regs_wait();
            pack_tile(3, CB_SCORE);
            tile_regs_release();
            cb_push_back(CB_SCORE, 1);
            cb_pop_front(CB_K, 4);
        }
        t += chunk;
    }
    cb_pop_front(CB_Q0, 8);
    cb_pop_front(CB_W, 1);
}

// ---------------------------------------------------------------------------------------------------------------
// Role A: Full 20-core 2-pass decode attention T1..T7 (silicon-proven sequence from mk/kernels/attn/attn_block.cpp)
// role_bits: bit0 = COMB (c in 4..19), bit1 = ROPE (c in 18, 19), bit2 = RED (c == 0). DT = 16.
// ---------------------------------------------------------------------------------------------------------------
inline void op_attn_full(uint32_t role_bits, uint32_t scale_bits) {
    constexpr uint32_t DT = 16;
    constexpr uint32_t CB_KVR  = mk41::a::CB_kv_tiles;
    constexpr uint32_t CB_S    = mk41::a::CB_scores;
    constexpr uint32_t CB_PT   = mk41::a::CB_p_bf16;
    constexpr uint32_t CB_K    = a_ext::CB_K;
    constexpr uint32_t CB_QR   = a_ext::CB_QR;
    constexpr uint32_t CB_QT   = a_ext::CB_QT;
    constexpr uint32_t CB_MASK = a_ext::CB_MASK;
    constexpr uint32_t CB_LMAX = a_ext::CB_LMAX;
    constexpr uint32_t CB_GMAX = a_ext::CB_GMAX;
    constexpr uint32_t CB_L    = a_ext::CB_L;
    constexpr uint32_t CB_P    = a_ext::CB_P;
    constexpr uint32_t CB_O    = a_ext::CB_O;
    constexpr uint32_t CB_LG   = a_ext::CB_LG;
    constexpr uint32_t CB_SINK = a_ext::CB_SINK;
    constexpr uint32_t CB_M    = a_ext::CB_M;
    constexpr uint32_t CB_R    = a_ext::CB_R;
    constexpr uint32_t CB_COMB = a_ext::CB_COMB;
    constexpr uint32_t CB_RB   = a_ext::CB_RB;
    constexpr uint32_t CB_OB   = a_ext::CB_OB;
    constexpr uint32_t CB_CS   = a_ext::CB_CS;
    constexpr uint32_t CB_OUT  = a_ext::CB_OUT;

    const bool is_comb = (role_bits & 1u) != 0;
    const bool is_rope = (role_bits & 2u) != 0;
    const bool is_red  = (role_bits & 4u) != 0;
    const bool has_kv  = (role_bits & 8u) != 0;
    const uint32_t n_act = (role_bits >> 8) ? (role_bits >> 8) : 20u;
    const uint32_t sc  = scale_bits ? scale_bits : F32_ATTN_SCALE;

    auto ld_f32 = [](uint32_t cb, uint32_t tile, uint32_t dst) {
        reconfig_full_operand_srca(cb);
        copy_init(cb);
        dmk_copy_fp32(cb, tile, dst);
    };
    auto pack_to = [](uint32_t dst, uint32_t cb) {
        pack_reconfig_data_format<true>(cb);
        pack_tile(dst, cb);
    };
    auto colmax = [](uint32_t dst) {
        sfpu_reduce_init<PoolType::MAX, DataFormat::Float32>();
        sfpu_reduce<PoolType::MAX, DataFormat::Float32, ReduceDim::REDUCE_COL>(dst);
    };
    auto colsum = [](uint32_t dst) {
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(dst);
    };

    if (has_kv) {
        // T1: tilize 32 kv rows -> 16 32x32 bf16 K tiles
        reconfig_full_operand_srca(CB_KVR);
        pack_reconfig_data_format<true>(CB_K);
        tilize_init(CB_KVR, DT, CB_K);
        cb_wait_front(CB_KVR, DT);
        cb_reserve_back(CB_K, DT);
        tilize_block(CB_KVR, DT, CB_K);
        cb_push_back(CB_K, DT);
        cb_pop_front(CB_KVR, DT);
        tilize_uninit(CB_KVR, CB_K);

        // T0: tilize 8 q heads (padded to 32 rows) -> 16 32x32 bf16 Q tiles (transposed in Unpacker A during T2)
        reconfig_full_operand_srca(CB_QR);
        pack_reconfig_data_format<true>(CB_QT);
        tilize_init(CB_QR, DT, CB_QT);
        cb_wait_front(CB_QR, DT);
        cb_reserve_back(CB_QT, DT);
        tilize_block(CB_QR, DT, CB_QT);
        cb_push_back(CB_QT, DT);
        cb_pop_front(CB_QR, DT);
        tilize_uninit(CB_QR, CB_QT);

        // T2: S^T = K @ Q^T (HiFi4, transpose_in1=1), s' = S^T * scale + MASK, LMAX = colmax(s')
        cb_wait_front(CB_K, DT);
        cb_wait_front(CB_QT, DT);
        cb_wait_front(CB_MASK, 1);
        reconfig_full_operand<SrcOrder::Reverse>(CB_K, CB_QT);
        mm_init<MathFidelity::HiFi4>(CB_K, CB_QT, 1, 1, 1, DT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) {
            mm_block<MathFidelity::HiFi4>(CB_K, CB_QT, t, t, 0, 1, 1, DT);
        }
        ld_f32(CB_MASK, 0, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, sc);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(0, 2);
        colmax(2);
        tile_regs_commit();
        cb_reserve_back(CB_S, 1);
        cb_reserve_back(CB_LMAX, 1);
        tile_regs_wait();
        pack_to(0, CB_S);
        pack_to(2, CB_LMAX);
        tile_regs_release();
        cb_push_back(CB_S, 1);
        cb_push_back(CB_LMAX, 1);
        cb_pop_front(CB_MASK, 1);
        cb_pop_front(CB_QT, DT);

        // T3: global max M = colmax(GMAX) (incl. sink), e = exp(s' - M), l = colsum(e), split e = PT_hi + PT_lo
        cb_wait_front(CB_S, 1);
        cb_wait_front(CB_GMAX, 1);
        tile_regs_acquire();
        ld_f32(CB_S, 0, 0);
        ld_f32(CB_GMAX, 0, 1);
        colmax(1);
        attn::sfpu_custom_init();
        attn::bcast_sub_row0_tile(0, 1);
        exp_tile_init<false>();
        exp_tile<false>(0);
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(0, 2);
        colsum(2);
        SOPS_INIT();
        SOPS(0, sfpu_mk::split_bf16_pair_body);
        tile_regs_commit();
        cb_reserve_back(CB_PT, 2);
        cb_reserve_back(CB_L, 1);
        if (is_red) {
            cb_reserve_back(CB_M, 1);
        }
        tile_regs_wait();
        pack_to(0, CB_PT);
        pack_tile(3, CB_PT);
        pack_to(2, CB_L);
        if (is_red) {
            pack_to(1, CB_M);
        }
        tile_regs_release();
        cb_push_back(CB_PT, 2);
        cb_push_back(CB_L, 1);
        if (is_red) {
            cb_push_back(CB_M, 1);
        }
        cb_pop_front(CB_S, 1);
        cb_pop_front(CB_GMAX, 1);

        // T4: (P_hi, P_lo) = transpose(PT_hi, PT_lo) -> 2 x [16x32] bf16
        cb_wait_front(CB_PT, 2);
        reconfig_full_operand_srca(CB_PT);
        transpose_init(CB_PT);
        pack_reconfig_data_format<true>(CB_P);
        cb_reserve_back(CB_P, 2);
        tile_regs_acquire();
        transpose_tile(CB_PT, 0, 0);
        transpose_tile(CB_PT, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_P);
        pack_tile(1, CB_P);
        tile_regs_release();
        cb_push_back(CB_P, 2);
        cb_pop_front(CB_PT, 2);

        // T5: o_j = P_hi @ K_j + P_lo @ K_j (HiFi4, 16 [16x32] fp32 partial tiles, 4 per Dst residency)
        cb_wait_front(CB_P, 2);
        reconfig_full_operand<SrcOrder::Reverse>(CB_P, CB_K);
        mm_init<MathFidelity::HiFi4>(CB_P, CB_K, 0, 1, 1, 1);
        pack_reconfig_data_format<true>(CB_O);
        for (uint32_t j0 = 0; j0 < DT; j0 += 4) {
            tile_regs_acquire();
            for (uint32_t jj = 0; jj < 4; ++jj) {
                mm_block<MathFidelity::HiFi4>(CB_P, CB_K, 0, j0 + jj, jj, 1, 1, 1);
                mm_block<MathFidelity::HiFi4>(CB_P, CB_K, 1, j0 + jj, jj, 1, 1, 1);
            }
            tile_regs_commit();
            cb_reserve_back(CB_O, 4);
            tile_regs_wait();
            for (uint32_t jj = 0; jj < 4; ++jj) {
                pack_tile(jj, CB_O);
            }
            tile_regs_release();
            cb_push_back(CB_O, 4);
        }
        cb_pop_front(CB_P, 2);
        cb_pop_front(CB_K, DT);
    }

    // T6 (reducer A0): den = colsum(LG) + exp(sink - M), r = 1/den -> CB_R
    if (is_red) {
        cb_wait_front(CB_LG, 1);
        cb_wait_front(CB_SINK, 1);
        cb_wait_front(CB_M, 1);
        tile_regs_acquire();
        ld_f32(CB_LG, 0, 0);
        ld_f32(CB_SINK, 0, 1);
        ld_f32(CB_M, 0, 2);
        colsum(0);
        sub_binary_tile_init();
        sub_binary_tile(1, 2, 1);
        exp_tile_init<false>();
        exp_tile<false>(1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        recip_tile_init();
        recip_tile(0);
        tile_regs_commit();
        cb_reserve_back(CB_R, 1);
        tile_regs_wait();
        pack_to(0, CB_R);
        tile_regs_release();
        cb_push_back(CB_R, 1);
        cb_pop_front(CB_LG, 1);
        cb_pop_front(CB_SINK, 1);
        cb_pop_front(CB_M, 1);
    }

    // T7 (combiners A4..A19): sum_{c=0..n_act-1} COMB[c] * RB -> bf16 (+ inverse RoPE on A18, A19) -> CB_OUT
    if (is_comb) {
        cb_wait_front(CB_COMB, 20);
        cb_wait_front(CB_RB, 1);
        tile_regs_acquire();
        reconfig_full_operand_srca(CB_COMB);
        copy_init(CB_COMB);
        dmk_copy_fp32(CB_COMB, 0, 0);
        for (uint32_t base = 1; base < n_act; base += 3u) {
            uint32_t batch = n_act - base;
            if (batch > 3u) {
                batch = 3u;
            }
            copy_init(CB_COMB);
            for (uint32_t k = 0; k < batch; ++k) {
                dmk_copy_fp32(CB_COMB, base + k, 1u + k);
            }
            add_binary_tile_init();
            for (uint32_t k = 0; k < batch; ++k) {
                add_binary_tile(0, 1u + k, 0);
            }
        }
        ld_f32(CB_RB, 0, 1u);
        mul_binary_tile_init();
        mul_binary_tile(0, 1u, 0);
        tile_regs_commit();
        const uint32_t cb_first = is_rope ? CB_OB : CB_OUT;
        cb_reserve_back(cb_first, 1);
        tile_regs_wait();
        pack_to(0, cb_first);
        tile_regs_release();
        cb_push_back(cb_first, 1);
        cb_pop_front(CB_COMB, 20);
        cb_pop_front(CB_RB, 1);
        if (is_rope) {
            cb_wait_front(CB_OB, 1);
            cb_wait_front(CB_CS, 1);
            tile_regs_acquire();
            reconfig_full_operand_srca(CB_OB);
            copy_init(CB_OB);
            copy_tile(CB_OB, 0, 0);
            ld_f32(CB_CS, 0, 1);
            attn::sfpu_custom_init();
            attn::rope_inv_tile(0, 1);
            tile_regs_commit();
            cb_reserve_back(CB_OUT, 1);
            tile_regs_wait();
            pack_to(0, CB_OUT);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
            cb_pop_front(CB_OB, 1);
            cb_pop_front(CB_CS, 1);
        }
    }
}

template <uint32_t CB_IN, uint32_t CB_O>
inline void op_copy(uint32_t ntiles) {
    reconfig_full_operand_srca(CB_IN);
    pack_reconfig_data_format<true>(CB_O);
    copy_init(CB_IN);
    for (uint32_t t = 0; t < ntiles; ++t) {
        cb_wait_front(CB_IN, 1);
        tile_regs_acquire();
        copy_tile(CB_IN, 0, 0);
        tile_regs_commit();
        cb_pop_front(CB_IN, 1);
        pack_one(CB_O);
    }
}

template <uint32_t CB_IN, uint32_t CB_O>
inline void op_add_scalar(uint32_t ntiles, uint32_t c_bits) {
    reconfig_full_operand_srca(CB_IN);
    pack_reconfig_data_format<true>(CB_O);
    for (uint32_t t = 0; t < ntiles; ++t) {
        cb_wait_front(CB_IN, 1);
        tile_regs_acquire();
        copy_init(CB_IN);
        dmk_copy_fp32(CB_IN, 0, 0);
        binop_with_scalar_tile_init();
        add_unary_tile(0, c_bits);
        tile_regs_commit();
        cb_pop_front(CB_IN, 1);
        pack_one(CB_O);
    }
}

}  // namespace dmk
