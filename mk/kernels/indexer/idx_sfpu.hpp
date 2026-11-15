// mk41 decode indexer + compressor (stage k12_indexer_sim): custom SFPU routines (TRISC MATH thread).
//
// 1. idx_score_sfpu():
//    Inputs in Dst:
//      tile 0 = S [32 heads, 32 keys] fp32 (from split-HiFi2 matmul_block)
//      tile 4 = W [32 heads, 32 keys] fp32 (row h = w[h] across all 32 cols, from copy_tile of bf16 CB_W)
//    Outputs in Dst:
//      tile 1 = head [32, 32]   = rne_bf16(S)
//      tile 2 = prod [32, 32]   = rne_bf16(relu(head) * w)    (negative and -0.0 -> +0.0)
//      tile 3 = score [32, 32]  = row 0 cols 0..31 hold rne_bf16((p_0 + ... + p_15) + (p_16 + ... + p_31))
//
// 2. cmp_r2_sfpu(inv_d_bits, eps_bits):
//    Inputs in Dst:
//      tile 0 = sc_state[0], tile 1 = sc_state[1], tile 2 = kv_state[0], tile 3 = kv_state[1], tile 4 = norm_w
//    Outputs in Dst:
//      tile 0 = pooled (fp32), tile 1 = pooled_bf16 (rne_bf16), tile 2 = latent (rne_bf16 of RMSNorm(pooled_bf16, norm_w))
//
// 3. cmp_r1_sfpu(inv_d_bits, eps_bits):
//    Inputs in Dst:
//      tile 1 = kv_bf16, tile 4 = norm_w
//    Outputs in Dst:
//      tile 2 = latent (rne_bf16 of RMSNorm(kv_bf16, norm_w))
#pragma once
#include <cstdint>

#ifdef TRISC_MATH
#include "sfpi.h"
#include "ckernel_sfpu_conversions.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_sqrt.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu_params.h"

namespace idx {
namespace sfpu_impl {
using namespace sfpi;
using ckernel::sfpu::Converter;

constexpr int TILE = 32;   // sfpi vectors per 32x32 Dst tile

sfpi_inline vFloat f32c(uint32_t bits) { return vFloat(Converter::as_float(bits)); }
sfpi_inline vFloat rne_bf16(vFloat x) { return ::float32_to_bf16_rne(x); }
sfpi_inline vFloat recip(vFloat x) { return ckernel::sfpu::sfpu_reciprocal_iter<2>(x); }
sfpi_inline vFloat rsqrt(vFloat x) { return ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(x); }
sfpi_inline vFloat expf_(vFloat x) { return ckernel::sfpu::_sfpu_exp_accurate_<true>(x); }
sfpi_inline vFloat rot1(vFloat v) { return vFloat(subvec_shflror1(v)); }

sfpi_inline void load_recip_consts() { ckernel::sfpu::sfpu_reciprocal_init<false>(); }
sfpi_inline void load_sqrt_consts() {
    vConstIntPrgm0 = 0x5f1110a0;
    vConstFloatPrgm1 = 2.2825186f;
    vConstFloatPrgm2 = 2.2533049f;
}

sfpi_inline vFloat lanes_allsum(vFloat v) {
    vFloat r = rot1(rot1(rot1(rot1(v))));
    v = v + r;
    r = rot1(rot1(v));
    v = v + r;
    r = rot1(v);
    v = v + r;
    vFloat a = v, b = v, c = v, d = v;
    subvec_transp(a, b, c, d);
    return (a + b) + (c + d);
}

inline void score_body() {
    // Pass 1: head = rne_bf16(S) -> tile 1; relu(head) * w -> rne_bf16 -> tile 2
#pragma GCC unroll 0
    for (int k = 0; k < 32; k++) {
        vFloat s = dst_reg[k];
        vFloat h = rne_bf16(s);
        dst_reg[TILE + k] = h;
        v_if (h < 0.0f) {
            h = 0.0f;
        }
        v_endif;
        vFloat w = dst_reg[3 * TILE + k];
        vFloat p = h * w;
        dst_reg[2 * TILE + k] = rne_bf16(p);
    }

    // Pass 2: two sequential 16-head fp32 chunks (heads 0..15 and 16..31) over tile 2 (prod)
    // Accumulators live in dst_reg[3*TILE + half] across subvec_transp calls so SFPTRANSP never touches them.
    dst_reg[3 * TILE + 0] = 0.0f;
    dst_reg[3 * TILE + 1] = 0.0f;
#pragma GCC unroll 0
    for (int half = 0; half < 2; half++) {
        const int f0 = 2 * half;
        const int f1 = 2 * half + 1;
#pragma GCC unroll 0
        for (int g = 0; g < 4; g++) {
            vFloat a0 = dst_reg[2 * TILE + 8 * f0 + 2 * g + 0];
            vFloat a1 = dst_reg[2 * TILE + 8 * f0 + 2 * g + 1];
            vFloat a2 = dst_reg[2 * TILE + 8 * f1 + 2 * g + 0];
            vFloat a3 = dst_reg[2 * TILE + 8 * f1 + 2 * g + 1];
            subvec_transp(a0, a1, a2, a3);
            vFloat acc = dst_reg[3 * TILE + half];
            acc = acc + a0;
            acc = acc + a1;
            acc = acc + a2;
            acc = acc + a3;
            dst_reg[3 * TILE + half] = acc;
        }
    }

    // Combine top + bot, round to bf16 RNE, transpose back into row 0 of tile 3 (vectors 0, 1, 8, 9)
    vFloat top = dst_reg[3 * TILE + 0];
    vFloat bot = dst_reg[3 * TILE + 1];
    vFloat sc0 = rne_bf16(top + bot);
    vFloat sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
    subvec_transp(sc0, sc1, sc2, sc3);
    dst_reg[3 * TILE + 0] = sc0;
    dst_reg[3 * TILE + 1] = sc1;
    dst_reg[3 * TILE + 8] = sc2;
    dst_reg[3 * TILE + 9] = sc3;
}

inline void score_body_fast() {
    // Pass 1: h = rne_bf16(S); relu(h) * w -> rne_bf16 -> tile 2 (no tile 1 write needed when !dump_dram)
#pragma GCC unroll 4
    for (int k = 0; k < 32; k++) {
        vFloat s = dst_reg[k];
        vFloat h = rne_bf16(s);
        v_if (h < 0.0f) {
            h = 0.0f;
        }
        v_endif;
        vFloat w = dst_reg[3 * TILE + k];
        vFloat p = h * w;
        dst_reg[2 * TILE + k] = rne_bf16(p);
    }

    dst_reg[3 * TILE + 0] = 0.0f;
    dst_reg[3 * TILE + 1] = 0.0f;
#pragma GCC unroll 2
    for (int half = 0; half < 2; half++) {
        const int f0 = 2 * half;
        const int f1 = 2 * half + 1;
#pragma GCC unroll 4
        for (int g = 0; g < 4; g++) {
            vFloat a0 = dst_reg[2 * TILE + 8 * f0 + 2 * g + 0];
            vFloat a1 = dst_reg[2 * TILE + 8 * f0 + 2 * g + 1];
            vFloat a2 = dst_reg[2 * TILE + 8 * f1 + 2 * g + 0];
            vFloat a3 = dst_reg[2 * TILE + 8 * f1 + 2 * g + 1];
            subvec_transp(a0, a1, a2, a3);
            vFloat acc = dst_reg[3 * TILE + half];
            acc = acc + a0;
            acc = acc + a1;
            acc = acc + a2;
            acc = acc + a3;
            dst_reg[3 * TILE + half] = acc;
        }
    }

    vFloat top = dst_reg[3 * TILE + 0];
    vFloat bot = dst_reg[3 * TILE + 1];
    vFloat sc0 = rne_bf16(top + bot);
    vFloat sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
    subvec_transp(sc0, sc1, sc2, sc3);
    dst_reg[3 * TILE + 0] = sc0;
    dst_reg[3 * TILE + 1] = sc1;
    dst_reg[3 * TILE + 8] = sc2;
    dst_reg[3 * TILE + 9] = sc3;
}

inline void cmp_rmsnorm_from_tile1(uint32_t inv_d_bits, uint32_t eps_bits) {
    load_sqrt_consts();
    vFloat acc = 0.0f;
#pragma GCC unroll 0
    for (int k = 0; k < 16; k++) {
        vFloat x = dst_reg[TILE + k];
        acc = x * x + acc;
    }
    vFloat tot = lanes_allsum(acc);
    vFloat r = rsqrt(tot * f32c(inv_d_bits) + f32c(eps_bits));
    dst_reg[3 * TILE + 0] = r;
#pragma GCC unroll 0
    for (int k = 0; k < 16; k++) {
        vFloat rv = dst_reg[3 * TILE + 0];
        vFloat xr = vFloat(dst_reg[TILE + k]) * rv;
        vFloat y = vFloat(dst_reg[4 * TILE + k]) * xr;
        dst_reg[2 * TILE + k] = rne_bf16(y);
    }
#pragma GCC unroll 0
    for (int k = 16; k < 32; k++) {
        dst_reg[2 * TILE + k] = 0.0f;
    }
}

inline void cmp_r2_body(uint32_t inv_d_bits, uint32_t eps_bits) {
    // 1. 2-entry softmax pool over tiles 0,1 (sc0, sc1) and tiles 2,3 (kv0, kv1) -> tile 0 (pooled fp32)
    load_recip_consts();
#pragma GCC unroll 0
    for (int k = 0; k < 16; k++) {
        vFloat s0 = dst_reg[0 * TILE + k];
        vFloat s1 = dst_reg[1 * TILE + k];
        vFloat mx = sfpi::max(s0, s1);
        vFloat e0 = expf_(s0 - mx);
        dst_reg[0 * TILE + k] = e0;
        e0 = dst_reg[0 * TILE + k];
        vFloat e1 = expf_(s1 - mx);
        dst_reg[1 * TILE + k] = e1;
        e1 = dst_reg[1 * TILE + k];
        vFloat inv = recip(e0 + e1);
        vFloat w0 = e0 * inv;
        vFloat w1 = e1 * inv;
        vFloat kv0 = dst_reg[2 * TILE + k];
        vFloat kv1 = dst_reg[3 * TILE + k];
        vFloat p = kv1 * w1 + (kv0 * w0);
        dst_reg[0 * TILE + k] = p;
    }
#pragma GCC unroll 0
    for (int k = 16; k < 32; k++) {
        dst_reg[0 * TILE + k] = 0.0f;
        dst_reg[1 * TILE + k] = 0.0f;
    }
    // 2. Round pooled -> pooled_bf16 in tile 1
#pragma GCC unroll 0
    for (int k = 0; k < 16; k++) {
        vFloat p = dst_reg[0 * TILE + k];
        dst_reg[1 * TILE + k] = rne_bf16(p);
    }
    // 3. RMSNorm(tile 1, tile 4) -> tile 2 (latent)
    cmp_rmsnorm_from_tile1(inv_d_bits, eps_bits);
}

inline void cmp_r1_body(uint32_t inv_d_bits, uint32_t eps_bits) {
    cmp_rmsnorm_from_tile1(inv_d_bits, eps_bits);
}

}  // namespace sfpu_impl
}  // namespace idx
#endif  // TRISC_MATH

namespace idx {
ALWI void idx_sfpu_init() {
    MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {})));
}
ALWI void idx_score_sfpu() {
    MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu_impl::score_body, 0, VectorMode::RC_custom)));
}
ALWI void idx_score_sfpu_fast() {
    MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu_impl::score_body_fast, 0, VectorMode::RC_custom)));
}
ALWI void cmp_r2_sfpu(uint32_t inv_d_bits, uint32_t eps_bits) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu_impl::cmp_r2_body, 0, VectorMode::RC_custom, inv_d_bits, eps_bits)));
}
ALWI void cmp_r1_sfpu(uint32_t inv_d_bits, uint32_t eps_bits) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu_impl::cmp_r1_body, 0, VectorMode::RC_custom, inv_d_bits, eps_bits)));
}
}  // namespace idx
