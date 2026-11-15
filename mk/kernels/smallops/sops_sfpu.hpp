// mk41 k08 small ops -- SFPU building blocks (TRISC MATH thread). Stage k08_smallops_sim.
//
// Every function here is the numerics contract of one decode/prefill small op (DESIGN 4.3, 5.6, 6.4); the numpy
// device model of each one, instruction for instruction, is mk/kernels/smallops/sops_ref.py (built on the bit-exact
// mk/tests/whemu.py primitives: SFPMAD = whemu.sfpu.mad, the stock exp / sigmoid / softplus / silu bodies =
// whemu.sfpu.<op> (extracted programs), reciprocal / sqrt / rsqrt = the whemu ports).
//
// LANES. An SFPU vector is 32 lanes = 4 Dst rows x 8 columns (even OR odd columns): sfpi index k of a 32x32 fp32 tile
// is face k/8, row group (k%8)/2, column parity k%2 (Dst address 2k: ISA SFPLOAD.md). So the two members of an
// interleaved RoPE pair (columns 2j, 2j+1) sit in the SAME lane of the even and the odd vector of a row group.
//
// DENSE TILES (doctrine P5, WT A50): decode vectors are processed as dense fp32 tiles (1024 consecutive elements per
// 32x32 tile, row-major inside the tile); the DM relayout from/to [1x32] rows is pure data movement.
//
// CANONICAL REDUCTIONS (DESIGN 6.5). lanes_allsum(v): rotate-by-4/2/1 butterfly inside each 8-lane row (SFPSHFT2
// SUBVEC_SHFLROR1), then the four rows by SFPTRANSP with v in all four registers (every register then holds one row,
// broadcast to all four rows): total = (R0 + R1) + (R2 + R3), R = ((s0+s4)+(s2+s6)) + ((s1+s5)+(s3+s7)). Every lane
// ends with the IDENTICAL value (each butterfly level adds a symmetric pair), so a reduced scalar (RMSNorm r, mHC
// rinv, Engram gate) is lane-broadcast for free -- no pack / read_tile_value round trip. Tile sums run the 32 vectors
// of a tile sequentially (vector 0 first) per lane, then lanes_allsum; several tiles combine sequentially in tile
// order (= the 5 R-hub partials in hub order, DESIGN 4.2).
//
// ROUNDING POINTS: rne_bf16 = the stock float32_to_bf16_rne (integer RNE, the reference's .to(bfloat16)); a later
// fp32 -> bf16 pack of an already-rounded value is exact (the packer's ties-away never sees a tie).
// CONSTANTS: reciprocal (sigmoid, Sinkhorn) and sqrt/rsqrt use the SAME programmable LRegs 12-14 with different
// values: every function below that needs one of them loads its own constants first (load_recip_consts /
// load_sqrt_consts) and documents which set it leaves behind.
#pragma once
#include <cstdint>

#ifdef TRISC_MATH
#include "sfpi.h"
#include "ckernel_sfpu_conversions.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_sigmoid.h"
#include "ckernel_sfpu_sqrt.h"
#include "sfpu/ckernel_sfpu_converter.h"

namespace sops {
using namespace sfpi;
using ckernel::sfpu::Converter;

constexpr int TILE = 32;   // sfpi units per 32x32 fp32 Dst tile (64 rows / SFP_DESTREG_STRIDE)

sfpi_inline vFloat f32c(uint32_t bits) { return vFloat(Converter::as_float(bits)); }

// run f(args...) once on the SFPU with the Dst base at tile `base` (VectorMode::RC_custom: f walks every face itself)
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
sfpi_inline vFloat recip(vFloat x) { return ckernel::sfpu::sfpu_reciprocal_iter<2>(x); }                 // recip consts
sfpi_inline vFloat rsqrt(vFloat x) { return ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(x); }  // sqrt consts
sfpi_inline vFloat sqrt_(vFloat x) { return ckernel::sfpu::_calculate_sqrt_body_<false, false, false>(x); } // sqrt consts
sfpi_inline vFloat expf_(vFloat x) { return ckernel::sfpu::_sfpu_exp_accurate_<true>(x); }
sfpi_inline vFloat sigmoid(vFloat x) { return ckernel::sfpu::_sfpu_sigmoid_<true>(x); }                   // recip consts

sfpi_inline vFloat rot1(vFloat v) { return vFloat(subvec_shflror1(v)); }

// every lane <- the canonical sum of all 32 lanes (see header)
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

// sum of x*x over the 1024 elements of the dense tile at sfpi offset t (x bf16-valued: each square is exact, so the
// fused SFPMAD equals round(acc + x^2)); returns the lane-broadcast total
sfpi_inline vFloat tile_sumsq(int t) {
    vFloat acc = 0.0f;
#pragma GCC unroll 0
    for (int k = 0; k < 32; k++) {
        vFloat x = dst_reg[t + k];
        acc = x * x + acc;
    }
    return lanes_allsum(acc);
}

// sum over the tile of (a*w)*b (Engram dot: a*w exact for bf16 a and w = bf16*bf16; the second product is fused
// into the accumulate)
sfpi_inline vFloat tile_sum3(int ta, int tw, int tb) {
    vFloat acc = 0.0f;
#pragma GCC unroll 0
    for (int k = 0; k < 32; k++) {
        vFloat aw = vFloat(dst_reg[ta + k]) * vFloat(dst_reg[tw + k]);
        acc = aw * vFloat(dst_reg[tb + k]) + acc;
    }
    return lanes_allsum(acc);
}

// ------------------------------------------------------------------------------------------------ RMSNorm (dense)
// Dst (relative to the op's base tile): tiles 0..nt-1 = x (bf16-valued fp32), tile nt = w (streamed, one tile),
// scratch tile 7 vector 0 = r (lane-broadcast). Stats: total = ((p0 + p1) + ...) + p_{nt-1} (tile order),
// r = rsqrt(total * inv_n + eps). Leaves the sqrt constants loaded.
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
// y = rne_bf16(w * (x * r)) for x tile t (in place), w in tile nt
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

// ------------------------------------------------------------------------------------------------ mHC hc_pre / hc_post
// hc_pre: tiles 0..3 = X_c (one 1024-dim slice of every copy); y = rne_bf16(((X0*p0 + X1*p1) + X2*p2) + X3*p3) -> tile 0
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
// hc_post for destination copy j: tile 0 = x (sublayer output), tiles 1..4 = R_0..R_3 (residual copies);
// y_j = rne_bf16(x*post_j + (((R0*c0j + R1*c1j) + R2*c2j) + R3*c3j)) -> tile `out` (out may be 0 only for the LAST j:
// x[k] is read before y[k] is written)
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

// ------------------------------------------------------------------------------------------------ Sinkhorn (planes)
// QUAD-PLANE layout, one 256-token block per call: Dst tile 0 = m[0..3] (face f = entry f = pre j), tile 1 = m[4..7]
// (post), tiles 2..5 = comb rows j = 0..3 (face k = entry 8 + 4j + k = column k). Token n of the block = element n of
// every face (vector n/32 of the face, lane n%32 in SFPLOAD order). nv = vectors per face to process: 8 (256 tokens) or
// 1 (decode: token 0 at lane 0 of vector 0; the other 31 lanes carry don't-care tokens).
// Params (fp32 bits): P[0..2] scale, P[3..26] base, P[27] eps; iters total (20: softmax + col, then iters-1 x
// (row, col)). Mirrors hc_split_sinkhorn (dsv41/ref/kernel.py): pre = sigmoid(m*s0 + b) + eps; post =
// 2 * sigmoid(m*s1 + b); comb = softmax_k(m*s2 + b) + eps, then col / row normalizations with + eps on every sum.
// Division = recip then multiply (2-step Newton, <= 1 ulp). Leaves the recip constants loaded.
sfpi_inline int pl(int j, int k, int v) { return (2 + j) * TILE + 8 * k + v; }   // comb entry (row j, col k), vector v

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

// params live in L1 (u32 words), read by the MATH thread through the runtime-arg pointer the caller passes
inline void sinkhorn(uint32_t nv, uint32_t iters, const uint32_t* P) {
    load_recip_consts();
    const vFloat eps = f32c(P[27]);
#pragma GCC unroll 0
    for (uint32_t v = 0; v < nv; v++) {
        // pre / post
#pragma GCC unroll 0
        for (int f = 0; f < 4; f++) {
            vFloat x = vFloat(dst_reg[8 * f + v]) * f32c(P[0]) + f32c(P[3 + f]);
            dst_reg[8 * f + v] = sigmoid(x) + eps;
            vFloat y = vFloat(dst_reg[TILE + 8 * f + v]) * f32c(P[1]) + f32c(P[3 + 4 + f]);
            vFloat sy = sigmoid(y);
            dst_reg[TILE + 8 * f + v] = sy + sy;
        }
        // comb: affine, row softmax (max-subtracted), + eps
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

// ------------------------------------------------------------------------------------------------ router renorm
// vectors 0..5 of tile 0, lane 0 = s[idx_k] (gathered by the S core's BRISC, k = 0..5 in selection order):
// w_k = (s_k * recip(((((s0+s1)+s2)+s3)+s4)+s5 + 1e-20)) * route_scale. Leaves the recip constants loaded.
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

// ------------------------------------------------------------------------------------------------ RoPE (pairs)
// tile 0 = x (rope slices, interleaved pairs (2j, 2j+1) in adjacent columns), tile 1 = cos, tile 2 = sin (each pair's
// value at BOTH of its columns); inverse = conjugate rotation (o rope^-1). re' = re*c - im*s, im' = re*s + im*c
// (fp32; t = im*s rounded, then one fused re*c - t), result rne_bf16 in place.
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

// ------------------------------------------------------------------------------------------------ SwiGLU
// tile 0 = g, tile 1 = u (fp32 GEMM outputs). Mirror of Expert.forward (M:843-851): gb = rne_bf16(g), ub = rne_bf16(u)
// (the reference's Linear outputs are bf16), g' = min(gb, 10), u' = clamp(ub, -10, 10), h = silu(g') * u'
// (silu = g' * sigmoid(g'), the stock silu body), h = h * w when routed (w = routing weight), out = rne_bf16(h).
// Writes h -> tile 0, gb -> tile 2, ub -> tile 3 (the mirror evidence). nk = vectors per tile to process (32 dense,
// 4 for a [1x32] Dst tile: rows 0-3 of faces 0 and 1 = sfpi 0, 1, 8, 9). Leaves the recip constants loaded.
template <bool ROUTED>
inline void swiglu_vec(int k, vFloat w) {
#if defined(SOPS_NO_GU_RNE) && SOPS_NO_GU_RNE
    vFloat gb = dst_reg[k];
    vFloat ub = dst_reg[TILE + k];
#else
    vFloat gb = rne_bf16(dst_reg[k]);
    vFloat ub = rne_bf16(dst_reg[TILE + k]);
#endif
    dst_reg[2 * TILE + k] = gb;
    dst_reg[3 * TILE + k] = ub;
    vFloat g = sfpi::min(gb, 10.0f);
    vFloat u = sfpi::clamp(ub, -10.0f, 10.0f);
    vFloat sl = g * sigmoid(g);
    vFloat h = sl * u;
    if constexpr (ROUTED) {
        h = h * w;
    }
    dst_reg[k] = rne_bf16(h);
}
template <bool ROUTED>
inline void swiglu(uint32_t w_bits, uint32_t tiny) {
    load_recip_consts();
    const vFloat w = f32c(w_bits);
    if (tiny) {
        swiglu_vec<ROUTED>(0, w);
        swiglu_vec<ROUTED>(1, w);
        swiglu_vec<ROUTED>(8, w);
        swiglu_vec<ROUTED>(9, w);
    } else {
#pragma GCC unroll 0
        for (int k = 0; k < 32; k++) {
            swiglu_vec<ROUTED>(k, w);
        }
    }
}

// ------------------------------------------------------------------------------------------------ rs8 row sum
// residue-spread split matvec output (mk/kernels/smallops/k08_mv_rs8.cpp): a [16 x 32] Dst tile at offset t whose 16
// rows are partial dot products (rows 0-7: x_hi residues 0-7, rows 8-15: x_lo residues 0-7). Every row <- the column
// total ((T0 + T1) + (T2 + T3)), T_i = (r_i + r_{4+i}) + (r_{8+i} + r_{12+i}), optionally times a lane-broadcast scale
// read from sfpi offset `scale_at` (< 0: none).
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

// ------------------------------------------------------------------------------------------------ Engram gate
// One copy c per call (one R hub's slice in decode; here the whole 5120 = nt dense tiles streamed through Dst):
//   acc: tile 4 vectors 3c+0 / 3c+1 / 3c+2 = running sum(h^2), sum(key^2), sum(h*w*key) (lane-broadcast), tiles 0..2 =
//   h, key, w of the current 1024-dim slice. engram_accum(c, first) folds one slice in (tile order).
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
// gate_c = sigmoid(copysign(sqrt(max(|dot|, clampv)), dot)), dot = (hwk * rstd) * dim^-0.5,
// rstd = rsqrt(hh*inv_n + eps) * rsqrt(kk*inv_n + eps)   (M:357-362) -> tile 5 vector 2c (lane-broadcast);
// tile 5 vector 2c+1 = dot (evidence). Leaves the recip constants loaded.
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
// out = rne_bf16(h + gate * v): tile 0 = h, tile 1 = value -> tile 0; gate = fp32 bits (read back by the caller)
inline void engram_apply(uint32_t gate_bits) {
    vFloat g = f32c(gate_bits);
#pragma GCC unroll 0
    for (int k = 0; k < 32; k++) {
        vFloat y = vFloat(dst_reg[TILE + k]) * g + vFloat(dst_reg[k]);
        dst_reg[k] = rne_bf16(y);
    }
}

// ------------------------------------------------------------------------------------------------ capability probe
// tile 0 = x: tile 1 <- rne_bf16(x), tile 2 <- lanes_allsum(vector k) per vector, tile 3 <- max(x, x') with x' = the
// next vector, tile 4 <- the RoPE-style fused pattern a*c - b*s (probe of the compiler's mad fusion)
inline void probe() {
#pragma GCC unroll 0
    for (int k = 0; k < 32; k++) {
        vFloat x = dst_reg[k];
        vFloat y = dst_reg[(k + 1) & 31];
        dst_reg[3 * TILE + k] = sfpi::max(x, y);
        vFloat t = y * x;
        dst_reg[4 * TILE + k] = x * y - t;
        dst_reg[TILE + k] = rne_bf16(x);
        dst_reg[2 * TILE + k] = lanes_allsum(x);
    }
}

}  // namespace sops
#endif  // TRISC_MATH
