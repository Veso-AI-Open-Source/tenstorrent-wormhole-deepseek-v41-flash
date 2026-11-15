// mk41 prefill attention block (stage pf03_pattn_sim / pf04_pattn_cards): SFPU routines (TRISC MATH thread).
// Combines the exact SFPU bodies of SATT (bcast_sub_row0, rope_inv), IDX / Compressor (score_body, cmp_r2_body,
// cmp_r1_body), and prefill SmallOps (rmsnorm, hc_pre, hc_post, token-parallel sinkhorn, router_renorm, rope,
// rs8_rowsum, engram_accum, engram_gate, engram_apply, rne_tile).
#pragma once
#include <cstdint>

#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_math_eltwise_binary_sfpu_init.h"
#include "llk_math_eltwise_binary_sfpu_params.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpi.h"
#include "ckernel_sfpu_conversions.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_sigmoid.h"
#include "ckernel_sfpu_sqrt.h"
#include "sfpu/ckernel_sfpu_converter.h"
#endif

namespace pattn {

// =====================================================================================================================
// 1. SATT SFPU routines (raw Tensix instructions, matching attn_sfpu.hpp)
// =====================================================================================================================
#ifdef TRISC_MATH
namespace satt_sfpu {
using namespace ckernel;
constexpr uint32_t LD = static_cast<uint32_t>(InstrModLoadStore::FP32);

inline void bcast_sub_row0(const uint32_t t_x, const uint32_t t_m, const uint32_t /*unused*/) {
    for (uint32_t h = 0; h < 2; ++h) {
        for (uint32_t par = 0; par < 2; ++par) {
            TT_SFPLOAD(p_sfpu::LREG0, LD, ADDR_MOD_3, t_m * 64 + h * 16 + par * 2);
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG2, 0);
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG3, 0);
            TTI_SFPTRANSP(0, 0, 0, 0);
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG6, 1);
            for (uint32_t f = h; f < 4; f += 2) {
                for (uint32_t g = 0; g < 4; ++g) {
                    const uint32_t a = t_x * 64 + f * 16 + g * 4 + par * 2;
                    TT_SFPLOAD(p_sfpu::LREG4, LD, ADDR_MOD_3, a);
                    TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG5, 0);
                    TTI_SFPNOP;
                    TT_SFPSTORE(p_sfpu::LREG5, LD, ADDR_MOD_3, a);
                }
            }
        }
    }
}

inline void rope_inv(const uint32_t t_x, const uint32_t t_cs, const uint32_t /*unused*/) {
    for (uint32_t f = 0; f < 2; ++f) {
        TT_SFPLOAD(p_sfpu::LREG2, LD, ADDR_MOD_3, t_cs * 64 + f * 16 + 0);
        TT_SFPLOAD(p_sfpu::LREG3, LD, ADDR_MOD_3, t_cs * 64 + f * 16 + 2);
        for (uint32_t g = 0; g < 4; ++g) {
            const uint32_t ae = t_x * 64 + f * 16 + g * 4;
            TT_SFPLOAD(p_sfpu::LREG0, LD, ADDR_MOD_3, ae);
            TT_SFPLOAD(p_sfpu::LREG1, LD, ADDR_MOD_3, ae + 2);
            TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
            TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG3, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
            TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG6, 0);
            TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LCONST_0, p_sfpu::LREG7, 0);
            TTI_SFPNOP;
            TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG4, 0);
            TTI_SFPMOV(0, p_sfpu::LREG7, p_sfpu::LREG7, 1);
            TTI_SFPADD(p_sfpu::LREG6, p_sfpu::LCONST_1, p_sfpu::LREG7, p_sfpu::LREG6, 0);
            TTI_SFPNOP;
            TT_SFPSTORE(p_sfpu::LREG4, LD, ADDR_MOD_3, ae);
            TT_SFPSTORE(p_sfpu::LREG6, LD, ADDR_MOD_3, ae + 2);
        }
    }
}
}  // namespace satt_sfpu
#endif

ALWI void satt_sfpu_init() { MATH((::ckernel::llk_math_eltwise_binary_sfpu_init<::SfpuType::unused>())); }
ALWI void sfpu_custom_init() { satt_sfpu_init(); }
ALWI void bcast_sub_row0_tile(uint32_t t_x, uint32_t t_m) {
    MATH((_llk_math_eltwise_binary_sfpu_params_(satt_sfpu::bcast_sub_row0, t_x, t_m, 0, VectorMode::RC_custom)));
}
ALWI void rope_inv_tile(uint32_t t_x, uint32_t t_cs) {
    MATH((_llk_math_eltwise_binary_sfpu_params_(satt_sfpu::rope_inv, t_x, t_cs, 0, VectorMode::RC_custom)));
}

// =====================================================================================================================
// 2. SmallOps & Indexer/Compressor SFPU routines (matching sops_sfpu.hpp and idx_sfpu.hpp)
// =====================================================================================================================
#ifdef TRISC_MATH
namespace sops {
using namespace sfpi;
using ckernel::sfpu::Converter;

constexpr int TILE = 32;

sfpi_inline vFloat f32c(uint32_t bits) { return vFloat(Converter::as_float(bits)); }

template <typename F, typename... A>
inline void run(uint32_t base, F&& f, A... a) {
    _llk_math_eltwise_unary_sfpu_params_(f, base, VectorMode::RC_custom, a...);
}

sfpi_inline void load_recip_consts() { ckernel::sfpu::sfpu_reciprocal_init<false>(); }
sfpi_inline void load_sqrt_consts() {
    vConstIntPrgm0 = 0x5f1110a0;
    vConstFloatPrgm1 = 2.2825186f;
    vConstFloatPrgm2 = 2.2533049f;
}

sfpi_inline vFloat rne_bf16(vFloat x) { return ::float32_to_bf16_rne(x); }
sfpi_inline vFloat recip(vFloat x) { return ckernel::sfpu::sfpu_reciprocal_iter<2>(x); }
sfpi_inline vFloat rsqrt(vFloat x) { return ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(x); }
sfpi_inline vFloat sqrt_(vFloat x) { return ckernel::sfpu::_calculate_sqrt_body_<false, false, false>(x); }
sfpi_inline vFloat expf_(vFloat x) { return ckernel::sfpu::_sfpu_exp_accurate_<true>(x); }
sfpi_inline vFloat sigmoid(vFloat x) { return ckernel::sfpu::_sfpu_sigmoid_<true>(x); }
sfpi_inline vFloat rot1(vFloat v) { return vFloat(subvec_shflror1(v)); }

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

sfpi_inline vFloat tile_sumsq(int t) {
    vFloat acc = 0.0f;
#pragma GCC unroll 0
    for (int k = 0; k < 32; k++) {
        vFloat x = dst_reg[t + k];
        acc = x * x + acc;
    }
    return lanes_allsum(acc);
}

sfpi_inline vFloat tile_sum3(int ta, int tw, int tb) {
    vFloat acc = 0.0f;
#pragma GCC unroll 0
    for (int k = 0; k < 32; k++) {
        vFloat aw = vFloat(dst_reg[ta + k]) * vFloat(dst_reg[tw + k]);
        acc = aw * vFloat(dst_reg[tb + k]) + acc;
    }
    return lanes_allsum(acc);
}

inline void rmsnorm_stats(uint32_t nt, uint32_t inv_n_bits, uint32_t eps_bits) {
    load_sqrt_consts();
    dst_reg[7 * TILE + 0] = tile_sumsq(0);
#pragma GCC unroll 0
    for (uint32_t t = 1; t < nt; t++) {
        vFloat p = tile_sumsq(t * TILE);
        dst_reg[7 * TILE + 0] = vFloat(dst_reg[7 * TILE + 0]) + p;
    }
    vFloat tot = dst_reg[7 * TILE + 0];
    vFloat ms = tot * f32c(inv_n_bits);
    vFloat r = rsqrt(ms + f32c(eps_bits));
    dst_reg[7 * TILE + 1] = r;
}

inline void rmsnorm_apply(uint32_t t, uint32_t nt) {
    vFloat r = dst_reg[7 * TILE + 1];
    const int xt = t * TILE, wt = nt * TILE;
#pragma GCC unroll 0
    for (int k = 0; k < 32; k++) {
        dst_reg[xt + k] = vFloat(dst_reg[xt + k]) * r;
    }
#pragma GCC unroll 0
    for (int k = 0; k < 32; k++) {
        vFloat xw = vFloat(dst_reg[wt + k]) * vFloat(dst_reg[xt + k]);
        dst_reg[xt + k] = rne_bf16(xw);
    }
}

inline void hc_pre(uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
    vFloat c0 = f32c(p0), c1 = f32c(p1), c2 = f32c(p2), c3 = f32c(p3);
#pragma GCC unroll 0
    for (int k = 0; k < 32; k++) {
        vFloat y = vFloat(dst_reg[k]) * c0;
        y = vFloat(dst_reg[TILE + k]) * c1 + y;
        y = vFloat(dst_reg[2 * TILE + k]) * c2 + y;
        y = vFloat(dst_reg[3 * TILE + k]) * c3 + y;
        dst_reg[k] = rne_bf16(y);
    }
}

inline void hc_post(uint32_t out, uint32_t post, uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3) {
    vFloat q = f32c(post), a0 = f32c(c0), a1 = f32c(c1), a2 = f32c(c2), a3 = f32c(c3);
#pragma GCC unroll 0
    for (int k = 0; k < 32; k++) {
        vFloat s = vFloat(dst_reg[TILE + k]) * a0;
        s = vFloat(dst_reg[2 * TILE + k]) * a1 + s;
        s = vFloat(dst_reg[3 * TILE + k]) * a2 + s;
        s = vFloat(dst_reg[4 * TILE + k]) * a3 + s;
        vFloat y = vFloat(dst_reg[k]) * q + s;
        dst_reg[out * TILE + k] = rne_bf16(y);
    }
}

sfpi_inline int pl(int j, int k, int v) { return (2 + j) * TILE + 8 * k + v; }

inline void sinkhorn_rows(int v, vFloat eps) {
#pragma GCC unroll 0
    for (int j = 0; j < 4; j++) {
        vFloat s = dst_reg[pl(j, 0, v)];
        s = s + vFloat(dst_reg[pl(j, 1, v)]);
        s = s + vFloat(dst_reg[pl(j, 2, v)]);
        s = s + vFloat(dst_reg[pl(j, 3, v)]);
        vFloat r = recip(s + eps);
        dst_reg[pl(j, 0, v)] = vFloat(dst_reg[pl(j, 0, v)]) * r;
        dst_reg[pl(j, 1, v)] = vFloat(dst_reg[pl(j, 1, v)]) * r;
        dst_reg[pl(j, 2, v)] = vFloat(dst_reg[pl(j, 2, v)]) * r;
        dst_reg[pl(j, 3, v)] = vFloat(dst_reg[pl(j, 3, v)]) * r;
    }
}

inline void sinkhorn_cols(int v, vFloat eps) {
#pragma GCC unroll 0
    for (int k = 0; k < 4; k++) {
        vFloat s = dst_reg[pl(0, k, v)];
        s = s + vFloat(dst_reg[pl(1, k, v)]);
        s = s + vFloat(dst_reg[pl(2, k, v)]);
        s = s + vFloat(dst_reg[pl(3, k, v)]);
        vFloat r = recip(s + eps);
        dst_reg[pl(0, k, v)] = vFloat(dst_reg[pl(0, k, v)]) * r;
        dst_reg[pl(1, k, v)] = vFloat(dst_reg[pl(1, k, v)]) * r;
        dst_reg[pl(2, k, v)] = vFloat(dst_reg[pl(2, k, v)]) * r;
        dst_reg[pl(3, k, v)] = vFloat(dst_reg[pl(3, k, v)]) * r;
    }
}

inline void sinkhorn(uint32_t nv, uint32_t iters, const uint32_t* P) {
    load_recip_consts();
    const vFloat eps = f32c(P[27]);
#pragma GCC unroll 0
    for (uint32_t v = 0; v < nv; v++) {
#pragma GCC unroll 0
        for (int f = 0; f < 4; f++) {
            vFloat x = vFloat(dst_reg[8 * f + v]) * f32c(P[0]) + f32c(P[3 + f]);
            dst_reg[8 * f + v] = sigmoid(x) + eps;
            vFloat y = vFloat(dst_reg[TILE + 8 * f + v]) * f32c(P[1]) + f32c(P[3 + 4 + f]);
            vFloat sy = sigmoid(y);
            dst_reg[TILE + 8 * f + v] = sy + sy;
        }
#pragma GCC unroll 0
        for (int j = 0; j < 4; j++) {
            vFloat m = 0.0f;
#pragma GCC unroll 0
            for (int k = 0; k < 4; k++) {
                vFloat c = vFloat(dst_reg[pl(j, k, v)]) * f32c(P[2]) + f32c(P[3 + 8 + 4 * j + k]);
                dst_reg[pl(j, k, v)] = c;
                m = (k == 0) ? c : sfpi::max(m, c);
            }
            vFloat s = 0.0f;
#pragma GCC unroll 0
            for (int k = 0; k < 4; k++) {
                vFloat e = expf_(vFloat(dst_reg[pl(j, k, v)]) - m);
                dst_reg[pl(j, k, v)] = e;
                s = (k == 0) ? e : s + e;
            }
            vFloat r = recip(s);
#pragma GCC unroll 0
            for (int k = 0; k < 4; k++) {
                vFloat e = vFloat(dst_reg[pl(j, k, v)]) * r;
                dst_reg[pl(j, k, v)] = e + eps;
            }
        }
        sinkhorn_cols(v, eps);
#pragma GCC unroll 0
        for (uint32_t it = 1; it < iters; it++) {
            sinkhorn_rows(v, eps);
            sinkhorn_cols(v, eps);
        }
    }
}

inline void router_renorm(uint32_t eps_bits, uint32_t scale_bits) {
    load_recip_consts();
    vFloat s = dst_reg[0];
    s = s + vFloat(dst_reg[1]);
    s = s + vFloat(dst_reg[2]);
    s = s + vFloat(dst_reg[3]);
    s = s + vFloat(dst_reg[4]);
    s = s + vFloat(dst_reg[5]);
    vFloat r = recip(s + f32c(eps_bits));
    vFloat rs = f32c(scale_bits);
#pragma GCC unroll 0
    for (int k = 0; k < 6; k++) {
        vFloat w = vFloat(dst_reg[k]) * r;
        dst_reg[k] = w * rs;
    }
}

template <bool INVERSE>
inline void rope() {
#pragma GCC unroll 0
    for (int f = 0; f < 4; f++) {
#pragma GCC unroll 0
        for (int rg = 0; rg < 4; rg++) {
            const int e = 8 * f + 2 * rg, o = e + 1;
            vFloat re = dst_reg[e], im = dst_reg[o];
            vFloat c = dst_reg[TILE + e], s = dst_reg[2 * TILE + e];
            vFloat re2, im2;
            if constexpr (!INVERSE) {
                vFloat t = im * s;
                re2 = re * c - t;
                vFloat u = re * s;
                im2 = im * c + u;
            } else {
                vFloat t = im * s;
                re2 = re * c + t;
                vFloat u = re * s;
                im2 = im * c - u;
            }
            dst_reg[e] = rne_bf16(re2);
            dst_reg[o] = rne_bf16(im2);
        }
    }
}

sfpi_inline vFloat rows16_sum(int t, int par, int face) {
    const int b = t + 8 * face + par;
    vFloat s = (vFloat(dst_reg[b]) + vFloat(dst_reg[b + 2])) + (vFloat(dst_reg[b + 4]) + vFloat(dst_reg[b + 6]));
    vFloat a0 = s, a1 = s, a2 = s, a3 = s;
    subvec_transp(a0, a1, a2, a3);
    return (a0 + a1) + (a2 + a3);
}

inline void rs8_rowsum(int t, int scale_at) {
#pragma GCC unroll 0
    for (int face = 0; face < 2; face++) {
#pragma GCC unroll 0
        for (int par = 0; par < 2; par++) {
            vFloat tot = rows16_sum(t, par, face);
            if (scale_at >= 0) {
                tot = tot * vFloat(dst_reg[scale_at]);
            }
            const int b = t + 8 * face + par;
            dst_reg[b] = tot;
            dst_reg[b + 2] = tot;
            dst_reg[b + 4] = tot;
            dst_reg[b + 6] = tot;
        }
    }
}

inline void engram_accum(uint32_t c, uint32_t first) {
    const int a = 4 * TILE + 3 * c;
    vFloat hh = tile_sumsq(0);
    if (!first) {
        hh = vFloat(dst_reg[a]) + hh;
    }
    dst_reg[a] = hh;
    vFloat kk = tile_sumsq(TILE);
    if (!first) {
        kk = vFloat(dst_reg[a + 1]) + kk;
    }
    dst_reg[a + 1] = kk;
    vFloat hwk = tile_sum3(0, 2 * TILE, TILE);
    if (!first) {
        hwk = vFloat(dst_reg[a + 2]) + hwk;
    }
    dst_reg[a + 2] = hwk;
}

inline void engram_gate(uint32_t c, uint32_t inv_n_bits, uint32_t eps_bits, uint32_t sdim_bits, uint32_t clamp_bits) {
    const int a = 4 * TILE + 3 * c;
    load_sqrt_consts();
    vFloat eps = f32c(eps_bits), inv_n = f32c(inv_n_bits);
    vFloat r1 = rsqrt(vFloat(dst_reg[a]) * inv_n + eps);
    vFloat r2 = rsqrt(vFloat(dst_reg[a + 1]) * inv_n + eps);
    vFloat rstd = r1 * r2;
    vFloat dot = vFloat(dst_reg[a + 2]) * rstd;
    dot = dot * f32c(sdim_bits);
    vFloat m = sfpi::max(sfpi::abs(dot), f32c(clamp_bits));
    vFloat sq = sqrt_(m);
    sq = sfpi::copysgn(sq, dot);
    load_recip_consts();
    dst_reg[5 * TILE + 2 * c] = sigmoid(sq);
    dst_reg[5 * TILE + 2 * c + 1] = dot;
}

inline void engram_apply(uint32_t gate_bits) {
    vFloat g = f32c(gate_bits);
#pragma GCC unroll 0
    for (int k = 0; k < 32; k++) {
        vFloat y = vFloat(dst_reg[TILE + k]) * g + vFloat(dst_reg[k]);
        dst_reg[k] = rne_bf16(y);
    }
}

inline void rne_tile(uint32_t t) {
    const int b = t * TILE;
#pragma GCC unroll 0
    for (int k = 0; k < 32; k++) {
        dst_reg[b + k] = rne_bf16(dst_reg[b + k]);
    }
}

inline void score_body() {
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
#pragma GCC unroll 0
    for (int k = 0; k < 16; k++) {
        vFloat p = dst_reg[0 * TILE + k];
        dst_reg[1 * TILE + k] = rne_bf16(p);
    }
    cmp_rmsnorm_from_tile1(inv_d_bits, eps_bits);
}

inline void cmp_r1_body(uint32_t inv_d_bits, uint32_t eps_bits) {
    cmp_rmsnorm_from_tile1(inv_d_bits, eps_bits);
}

}  // namespace sops
#endif  // TRISC_MATH

ALWI void idx_sfpu_init() {
    MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {})));
}
ALWI void idx_score_sfpu() {
    MATH((_llk_math_eltwise_unary_sfpu_params_(sops::score_body, 0, VectorMode::RC_custom)));
}
ALWI void cmp_r2_sfpu(uint32_t inv_d_bits, uint32_t eps_bits) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(sops::cmp_r2_body, 0, VectorMode::RC_custom, inv_d_bits, eps_bits)));
}
ALWI void cmp_r1_sfpu(uint32_t inv_d_bits, uint32_t eps_bits) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(sops::cmp_r1_body, 0, VectorMode::RC_custom, inv_d_bits, eps_bits)));
}

}  // namespace pattn
