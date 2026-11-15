// mk41 s02s_r1_actquant_sim: R1 fake-quantization SFPU building blocks (TRISC MATH thread).
//
// Implements all 4 R1 fake-quant sites bit-exact vs dsv41/ref/kernel.py (DESIGN 5.4, 5.7, 6.2, 6.6, F02, F22):
//   1. act_quant E4M3/UE8M0-32 (block_size=32, scale_fmt='ue8m0')
//   2. fp4_act_quant index q/k E2M1/E8M0-32 (block_size=32, scale_dtype=float8_e8m0fnu)
//   3. act_quant window KV inplace E4M3/UE8M0-32 (block_size=32, scale_fmt='ue8m0')
//   4. fp4_act_quant ckv E2M1/E4M3-16 (block_size=16, scale_dtype=float8_e4m3fn)
//
// Key exactness invariants (c02_semantics_refs):
//   - E2M1 codes are decided by exact comparisons against mu * s for the 7 bf16-representable midpoints
//     mu in {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0} (strict > at even codes 0, 1, 2, 4; >= at odd codes 0.5, 1.5, 3.0),
//     avoiding x / s division rounding drift at midpoints.
//   - E4M3(amax / 6) scale in fp4_ckv is decided by comparing amax against 6x the E4M3 midpoints, avoiding amax / 6
//     float32 rounding drift at midpoints.
//   - Integer comparisons (as<vInt>(ax) vs as<vInt>(thr)) and MOD0_FMT_INT32 stores preserve bf16 subnormals and -0.0.
#pragma once
#include <cstdint>

#ifdef TRISC_MATH
#include "sfpi.h"
#include "ckernel_sfpu_conversions.h"
#include "ckernel_sfpu_recip.h"
#include "sfpu/ckernel_sfpu_converter.h"

#ifndef FQ_NEG_RECIP
#define FQ_NEG_RECIP 0
#endif

namespace fq {
using namespace sfpi;
using namespace ckernel;
using ckernel::sfpu::Converter;

constexpr int TILE = 32;  // sfpi units per 32x32 fp32 Dst tile

sfpi_inline vFloat f32c(uint32_t bits) { return vFloat(Converter::as_float(bits)); }
sfpi_inline vFloat rne_bf16(vFloat x) { return ::float32_to_bf16_rne(x); }
sfpi_inline vFloat rot1(vFloat v) { return vFloat(subvec_shflror1(v)); }
sfpi_inline void load_recip_consts() { ckernel::sfpu::sfpu_reciprocal_init<false>(); }
sfpi_inline vFloat recip(vFloat x) { return ckernel::sfpu::sfpu_reciprocal_iter<2>(x); }

template <typename F, typename... A>
inline void run(uint32_t base, F&& f, A... a) {
    _llk_math_eltwise_unary_sfpu_params_(f, base, VectorMode::RC_custom, a...);
}

// Store 32-bit pattern to Dst[k] using MOD0_FMT_INT32 so neither -0.0 nor fp32/bf16 subnormals are flushed.
sfpi_inline void store_u32(int k, vUInt v) {
    l_reg[LRegs::LReg0] = v;
    TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_3, k << 1);
    vUInt rel = l_reg[LRegs::LReg0];
    (void)rel;
}

// Broadcast row-wise maximum across all 8 column-pair lanes of each of the 4 rows in an SFPU vector.
sfpi_inline vFloat row8_allmax(vFloat v) {
    v = sfpi::max(v, rot1(rot1(rot1(rot1(v)))));
    v = sfpi::max(v, rot1(rot1(v)));
    v = sfpi::max(v, rot1(v));
    return v;
}

// ---------------------------------------------------------------------------------------------------------------------
// Site 1 & Site 3: act_quant E4M3/UE8M0-32 (block_size=32, scale_fmt="ue8m0")
// ---------------------------------------------------------------------------------------------------------------------
sfpi_inline void act_quant_vec(int k, vFloat s, vFloat inv_s) {
    vFloat x = dst_reg[k];
    vFloat ax = sfpi::abs(x);
    vFloat z_abs = sfpi::min(ax * inv_s, 448.0f);
    // Normal E4M3 (z_abs >= 2^-6 = 0x3C800000): round 23-bit mantissa to 3 bits (RNE)
    vUInt u = as<vUInt>(z_abs);
    vUInt lsb = (u >> 20) & 1u;
    vUInt u_rne3 = (u + 0x0007FFFFu + lsb) & 0xFFF00000u;
    vFloat z_q = as<vFloat>(u_rne3);
    // Subnormal E4M3 (z_abs < 2^-6): RNE to step 2^-9 via magic add 2^14 = 16384.0f
    vFloat z_sub = (z_abs + 16384.0f) - 16384.0f;
    v_if (as<vInt>(z_abs) < 0x3C800000) {
        z_q = z_sub;
    }
    v_endif;
    vFloat y_abs = z_q * s;
#if FQ_NEG_RECIP
    y_abs = rne_bf16(y_abs);
#endif
    vUInt sign_x = as<vUInt>(vFloat(dst_reg[k])) & 0x80000000u;
    store_u32(k, as<vUInt>(y_abs) | sign_x);
}

inline void act_quant_tile(uint32_t tile_idx) {
    const int base = static_cast<int>(tile_idx) * TILE;
#if FQ_NEG_RECIP
    load_recip_consts();
#endif
#pragma GCC unroll 0
    for (int fh = 0; fh < 2; ++fh) {
#pragma GCC unroll 0
        for (int rg = 0; rg < 4; ++rg) {
            const int k0 = base + 16 * fh + 2 * rg;
            const int k1 = k0 + 1;
            const int k2 = k0 + 8;
            const int k3 = k0 + 9;
            vFloat m0 = sfpi::max(sfpi::abs(vFloat(dst_reg[k0])), sfpi::abs(vFloat(dst_reg[k1])));
            vFloat m1 = sfpi::max(sfpi::abs(vFloat(dst_reg[k2])), sfpi::abs(vFloat(dst_reg[k3])));
            vFloat amax = row8_allmax(sfpi::max(m0, m1));
            // Clamp amax >= 1e-4f (0x38D1B717)
            vFloat a = sfpi::max(amax, f32c(0x38D1B717u));
            vInt bits_a = as<vInt>(a);
            vInt exp_a = as<vInt>((as<vUInt>(a) >> 23) & 0xFFu);
            vInt mant_a = bits_a & 0x007FFFFF;
            // 448.0 = 1.75 * 2^8 -> mantissa 0x00600000
            vInt exp_s = exp_a - 8;
            v_if (mant_a > 0x00600000) {
                exp_s = exp_a - 7;
            }
            v_endif;
            vFloat s = as<vFloat>(exp_s << 23);
#if FQ_NEG_RECIP
            // Negative control: approximate SFPU reciprocal + slightly perturbed scale divide
            vFloat inv_s = recip(a * f32c(0x3B124925u)); // a * (1/448)
            s = a * f32c(0x3B124925u);
#else
            vFloat inv_s = as<vFloat>((254 - exp_s) << 23);
#endif
            act_quant_vec(k0, s, inv_s);
            act_quant_vec(k1, s, inv_s);
            act_quant_vec(k2, s, inv_s);
            act_quant_vec(k3, s, inv_s);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Site 2: fp4_act_quant index q/k E2M1/E8M0-32 (block_size=32, scale_dtype=float8_e8m0fnu)
// ---------------------------------------------------------------------------------------------------------------------
sfpi_inline void fp4_idx_vec(int k, vFloat s_scaled, vInt shift) {
    vFloat x = dst_reg[k];
    vFloat ax = sfpi::abs(x);
    vInt axi = as<vInt>(ax);
#if FQ_NEG_RECIP
    // Negative control: multiply by approximate reciprocal of s_scaled instead of exact midpoint comparison
    vFloat z = ax * recip(s_scaled);
    vInt zi = as<vInt>(z);
    vFloat q = 0.0f;
    v_if (zi >  0x3E800000) { q = 0.5f; } v_endif; // 0.25f
    v_if (zi >= 0x3F400000) { q = 1.0f; } v_endif; // 0.75f
    v_if (zi >  0x3FA00000) { q = 1.5f; } v_endif; // 1.25f
    v_if (zi >= 0x3FE00000) { q = 2.0f; } v_endif; // 1.75f
    v_if (zi >  0x40200000) { q = 3.0f; } v_endif; // 2.5f
    v_if (zi >= 0x40600000) { q = 4.0f; } v_endif; // 3.5f
    v_if (zi >  0x40A00000) { q = 6.0f; } v_endif; // 5.0f
    vFloat y_abs = rne_bf16(q * s_scaled);
    vUInt sign_y = as<vUInt>(vFloat(dst_reg[k])) & 0x80000000u;
    v_if (axi == 0) { sign_y = 0u; } v_endif;
    store_u32(k, as<vUInt>(y_abs) | sign_y);
#else
    vFloat ax_scaled = ax;
    v_if (shift > 0) {
        vInt exp_x = as<vInt>((as<vUInt>(ax) >> 23) & 0xFFu);
        vInt mant_x = axi & 0x007FFFFF;
        vFloat ax_sub = (as<vFloat>(0x3F800000 | mant_x) - 1.0f) * f32c(0x02800000u);
        vFloat ax_norm = as<vFloat>(axi + (4 << 23));
        ax_scaled = ax_norm;
        v_if (exp_x == 0) {
            ax_scaled = ax_sub;
        }
        v_endif;
    }
    v_endif;
    vInt ax_si = as<vInt>(ax_scaled);
    vFloat q = 0.0f;
    v_if (ax_si >  as<vInt>(s_scaled * 0.25f)) { q = 0.5f; } v_endif;
    v_if (ax_si >= as<vInt>(s_scaled * 0.75f)) { q = 1.0f; } v_endif;
    v_if (ax_si >  as<vInt>(s_scaled * 1.25f)) { q = 1.5f; } v_endif;
    v_if (ax_si >= as<vInt>(s_scaled * 1.75f)) { q = 2.0f; } v_endif;
    v_if (ax_si >  as<vInt>(s_scaled * 2.5f))  { q = 3.0f; } v_endif;
    v_if (ax_si >= as<vInt>(s_scaled * 3.5f))  { q = 4.0f; } v_endif;
    v_if (ax_si >  as<vInt>(s_scaled * 5.0f))  { q = 6.0f; } v_endif;

    vInt prod_bits = as<vInt>(q * s_scaled);
    vInt res_bits = 0;
    v_if (prod_bits != 0) {
        vInt res_exp = as<vInt>((as<vUInt>(prod_bits) >> 23) & 0xFFu) - shift;
        vInt res_mant = prod_bits & 0x007FFFFF;
        res_bits = (res_exp << 23) | res_mant;
        v_if (res_exp <= 0) {
            res_bits = 0x00400000;
        }
        v_endif;
    }
    v_endif;
    vUInt sign_y = as<vUInt>(vFloat(dst_reg[k])) & 0x80000000u;
    v_if (axi == 0) {
        sign_y = 0u;
    }
    v_endif;
    store_u32(k, as<vUInt>(res_bits) | sign_y);
#endif
}

inline void fp4_idx_tile(uint32_t tile_idx) {
    const int base = static_cast<int>(tile_idx) * TILE;
#if FQ_NEG_RECIP
    load_recip_consts();
#endif
#pragma GCC unroll 0
    for (int fh = 0; fh < 2; ++fh) {
#pragma GCC unroll 0
        for (int rg = 0; rg < 4; ++rg) {
            const int k0 = base + 16 * fh + 2 * rg;
            const int k1 = k0 + 1;
            const int k2 = k0 + 8;
            const int k3 = k0 + 9;
            vFloat m0 = sfpi::max(sfpi::abs(vFloat(dst_reg[k0])), sfpi::abs(vFloat(dst_reg[k1])));
            vFloat m1 = sfpi::max(sfpi::abs(vFloat(dst_reg[k2])), sfpi::abs(vFloat(dst_reg[k3])));
            vFloat amax = row8_allmax(sfpi::max(m0, m1));
            // Clamp amax >= 6 * 2^-126 = 1.5 * 2^-124 = 0x01C00000
            vFloat a = sfpi::max(amax, f32c(0x01C00000u));
            vInt bits_a = as<vInt>(a);
            vInt exp_a = as<vInt>((as<vUInt>(a) >> 23) & 0xFFu);
            vInt mant_a = bits_a & 0x007FFFFF;
            // 6.0 = 1.5 * 2^2 -> mantissa 0x00400000
            vInt exp_s = exp_a - 2;
            v_if (mant_a > 0x00400000) {
                exp_s = exp_a - 1;
            }
            v_endif;
            vInt shift = 0;
#if !FQ_NEG_RECIP
            v_if (exp_s < 4) {
                shift = 4;
            }
            v_endif;
#endif
            vFloat s_scaled = as<vFloat>((exp_s + shift) << 23);
            fp4_idx_vec(k0, s_scaled, shift);
            fp4_idx_vec(k1, s_scaled, shift);
            fp4_idx_vec(k2, s_scaled, shift);
            fp4_idx_vec(k3, s_scaled, shift);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Site 4: fp4_act_quant ckv E2M1/E4M3-16 (block_size=16, scale_dtype=float8_e4m3fn)
// ---------------------------------------------------------------------------------------------------------------------
sfpi_inline vFloat e4m3_div6_scale(vFloat amax) {
    // Clamp amax to [6 * 2^-9 = 0.01171875f = 0x3C400000, 2688.0f]
    vFloat a = sfpi::min(sfpi::max(amax, f32c(0x3C400000u)), 2688.0f);
#if FQ_NEG_RECIP
    // Negative control: multiply amax by 1/6 (0x3E2AAAAB) instead of exact 6x midpoint comparisons
    vFloat raw_s = a * f32c(0x3E2AAAABu);
    vUInt u = as<vUInt>(raw_s);
    vUInt lsb = (u >> 20) & 1u;
    return as<vFloat>((u + 0x0007FFFFu + lsb) & 0xFFF00000u);
#else
    vFloat s = 0.0f;
    v_if (as<vInt>(a) < 0x3DB40000) {
        // Subnormal E4M3 scale: a < 45 * 2^-9 = 0.087890625f
        vInt u_sub_i = as<vInt>(a * 512.0f);
        vFloat m_sub = 1.0f;
        v_if (u_sub_i >= 0x41100000) { m_sub += 1.0f; } v_endif; // 9.0f
        v_if (u_sub_i >  0x41700000) { m_sub += 1.0f; } v_endif; // 15.0f
        v_if (u_sub_i >= 0x41A80000) { m_sub += 1.0f; } v_endif; // 21.0f
        v_if (u_sub_i >  0x41D80000) { m_sub += 1.0f; } v_endif; // 27.0f
        v_if (u_sub_i >= 0x42040000) { m_sub += 1.0f; } v_endif; // 33.0f
        v_if (u_sub_i >  0x421C0000) { m_sub += 1.0f; } v_endif; // 39.0f
        s = m_sub * f32c(0x3B000000u); // * 2^-9
    }
    v_else {
        // Normal E4M3 scale: a >= 45 * 2^-9
        vInt exp_a = as<vInt>((as<vUInt>(a) >> 23) & 0xFFu);
        vInt e = exp_a - 123;
        v_if (e < 1)  { e = 1; }  v_endif;
        v_if (e > 15) { e = 15; } v_endif;
        vFloat u = a * as<vFloat>((137 - e) << 23);
        v_if (as<vInt>(u) >= 0x42BA0000 && e < 15) { // 93.0f = 0x42BA0000
            e = e + 1;
            u = u * 0.5f;
        }
        v_endif;
        vInt u_i = as<vInt>(u);
        vFloat m_norm = 8.0f;
        v_if (u_i >  0x424C0000) { m_norm += 1.0f; } v_endif; // 51.0f
        v_if (u_i >= 0x42640000) { m_norm += 1.0f; } v_endif; // 57.0f
        v_if (u_i >  0x427C0000) { m_norm += 1.0f; } v_endif; // 63.0f
        v_if (u_i >= 0x428A0000) { m_norm += 1.0f; } v_endif; // 69.0f
        v_if (u_i >  0x42960000) { m_norm += 1.0f; } v_endif; // 75.0f
        v_if (u_i >= 0x42A20000) { m_norm += 1.0f; } v_endif; // 81.0f
        v_if (u_i >  0x42AE0000) { m_norm += 1.0f; } v_endif; // 87.0f
        s = m_norm * as<vFloat>((117 + e) << 23);
    }
    v_endif;
    return s;
#endif
}

sfpi_inline void fp4_ckv_vec(int k, vFloat s, vInt ovf) {
    vFloat x = dst_reg[k];
    vFloat ax = sfpi::abs(x);
    vInt axi = as<vInt>(ax);
    vFloat q = 0.0f;
#if FQ_NEG_RECIP
    vInt zi = as<vInt>(ax * recip(s));
    v_if (zi >  0x3E800000) { q = 0.5f; } v_endif;
    v_if (zi >= 0x3F400000) { q = 1.0f; } v_endif;
    v_if (zi >  0x3FA00000) { q = 1.5f; } v_endif;
    v_if (zi >= 0x3FE00000) { q = 2.0f; } v_endif;
    v_if (zi >  0x40200000) { q = 3.0f; } v_endif;
    v_if (zi >= 0x40600000) { q = 4.0f; } v_endif;
    v_if (zi >  0x40A00000) { q = 6.0f; } v_endif;
#else
    v_if (axi >  as<vInt>(s * 0.25f)) { q = 0.5f; } v_endif;
    v_if (axi >= as<vInt>(s * 0.75f)) { q = 1.0f; } v_endif;
    v_if (axi >  as<vInt>(s * 1.25f)) { q = 1.5f; } v_endif;
    v_if (axi >= as<vInt>(s * 1.75f)) { q = 2.0f; } v_endif;
    v_if (axi >  as<vInt>(s * 2.5f))  { q = 3.0f; } v_endif;
    v_if (axi >= as<vInt>(s * 3.5f))  { q = 4.0f; } v_endif;
    v_if (axi >  as<vInt>(s * 5.0f))  { q = 6.0f; } v_endif;
#endif
    vFloat y_abs = rne_bf16(q * s);
    vUInt sign_y = as<vUInt>(vFloat(dst_reg[k])) & 0x80000000u;
    v_if (axi == 0) {
        sign_y = 0u;
    }
    v_endif;
    vUInt out_bits = as<vUInt>(y_abs) | sign_y;
    v_if (ovf != 0) {
        out_bits = 0xFFFF0000u;
    }
    v_endif;
    store_u32(k, out_bits);
}

inline void fp4_ckv_tile(uint32_t tile_idx) {
    const int base = static_cast<int>(tile_idx) * TILE;
#if FQ_NEG_RECIP
    load_recip_consts();
#endif
#pragma GCC unroll 0
    for (int f = 0; f < 4; ++f) {
#pragma GCC unroll 0
        for (int rg = 0; rg < 4; ++rg) {
            const int k0 = base + 8 * f + 2 * rg;
            const int k1 = k0 + 1;
            vFloat m0 = sfpi::max(sfpi::abs(vFloat(dst_reg[k0])), sfpi::abs(vFloat(dst_reg[k1])));
            vFloat amax = row8_allmax(m0);
            vFloat s = e4m3_div6_scale(amax);
            // In float8_e4m3fn, amax / 6 > 464.0 (amax > 2784.0f = 0x452E0000) rounds to 0x7F (NaN -> 0xFFFF in bf16)
            vInt ovf = 0;
#if !FQ_NEG_RECIP
            v_if (as<vInt>(amax) > 0x452E0000) {
                ovf = 1;
            }
            v_endif;
#endif
            fp4_ckv_vec(k0, s, ovf);
            fp4_ckv_vec(k1, s, ovf);
        }
    }
}

}  // namespace fq
#endif
