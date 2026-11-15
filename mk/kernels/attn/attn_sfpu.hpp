// mk41 decode attention (k10): the two custom SFPU routines of the attention block (MATH thread only).
//
// Written as RAW Tensix instructions with explicit SFPNOPs (MAD-class results are readable 2 cycles after issue,
// ISA VectorUnit.md), so the exact op sequence -- which the whemu golden replays op by op -- cannot be changed by the
// SFPI compiler (no mul+add fusion into one SFPMAD). Both run once per call (VectorMode::RC_custom) with the Dst base
// at tile 0 and address tiles absolutely: SFPLOAD/SFPSTORE Imm10 = 64 * tile + 16 * face + 4 * row_group + 2 * parity
// (Dst rows; bit 1 selects the odd columns; lane L <-> row 4g + L / 8, column 2 * (L % 8) + parity; ISA SFPLOAD.md).
//
//   bcast_sub_row0(t_x, t_m):  Dst[t_x][r][c] = Dst[t_x][r][c] - Dst[t_m][0][c]   for all 32 rows / 32 columns
//       row 0 of t_m is replicated to the 4 sub-rows of a vector with SFPMOV x3 + SFPTRANSP (column-wise 4x4
//       transpose of LReg[0:4]); then x + (-M) in ONE SFPADD rounding (the negation is a sign flip, exact).
//   rope_inv(t_x, t_cs):  inverse RoPE on a 16x32 tile (faces 0, 1): pair (2k, 2k+1) = (even column, odd column)
//       of the same lane; cos / sin of pair 8f + lane from rows 0-3 of t_cs face f (even / odd columns);
//       re' = RNE(RNE(a c) + RNE(b s)), im' = RNE(RNE(b c) - RNE(a s)) -- torch's (AVX512) non-fused complex multiply
//       x * conj(f), checked bit-exact on 2^20 samples (scratch cmul_check.py, k10 builder).
#pragma once
#include <cstdint>
#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_math_eltwise_binary_sfpu_init.h"
#include "llk_math_eltwise_binary_sfpu_params.h"
#endif

namespace attn {
#ifdef TRISC_MATH
namespace sfpu {
using namespace ckernel;
constexpr uint32_t LD = static_cast<uint32_t>(InstrModLoadStore::FP32);

inline void bcast_sub_row0(const uint32_t t_x, const uint32_t t_m, const uint32_t /*unused*/) {
    for (uint32_t h = 0; h < 2; ++h) {             // column half: faces h (rows 0-15) and 2 + h (rows 16-31)
        for (uint32_t par = 0; par < 2; ++par) {   // even / odd columns
            TT_SFPLOAD(p_sfpu::LREG0, LD, ADDR_MOD_3, t_m * 64 + h * 16 + par * 2);   // M face h rows 0-3
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG2, 0);
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG3, 0);
            TTI_SFPTRANSP(0, 0, 0, 0);                         // LREG0 sub-rows 0..3 = row 0 of M
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG6, 1);   // LREG6 = -M (SFPMOV_MOD1_NEGATE: sign flip)
            for (uint32_t f = h; f < 4; f += 2) {
                for (uint32_t g = 0; g < 4; ++g) {
                    const uint32_t a = t_x * 64 + f * 16 + g * 4 + par * 2;
                    TT_SFPLOAD(p_sfpu::LREG4, LD, ADDR_MOD_3, a);
                    TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG5, 0);   // x*1 + (-M)
                    TTI_SFPNOP;
                    TT_SFPSTORE(p_sfpu::LREG5, LD, ADDR_MOD_3, a);
                }
            }
        }
    }
}

inline void rope_inv(const uint32_t t_x, const uint32_t t_cs, const uint32_t /*unused*/) {
    for (uint32_t f = 0; f < 2; ++f) {
        TT_SFPLOAD(p_sfpu::LREG2, LD, ADDR_MOD_3, t_cs * 64 + f * 16 + 0);   // cos (even columns, rows 0-3)
        TT_SFPLOAD(p_sfpu::LREG3, LD, ADDR_MOD_3, t_cs * 64 + f * 16 + 2);   // sin (odd columns, rows 0-3)
        for (uint32_t g = 0; g < 4; ++g) {
            const uint32_t ae = t_x * 64 + f * 16 + g * 4;
            TT_SFPLOAD(p_sfpu::LREG0, LD, ADDR_MOD_3, ae);       // a = x[2k]
            TT_SFPLOAD(p_sfpu::LREG1, LD, ADDR_MOD_3, ae + 2);   // b = x[2k+1]
            TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);   // a c
            TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG3, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);   // b s
            TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG6, 0);   // b c
            TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LCONST_0, p_sfpu::LREG7, 0);   // a s
            TTI_SFPNOP;
            TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG4, 0);   // re' = a c + b s
            TTI_SFPMOV(0, p_sfpu::LREG7, p_sfpu::LREG7, 1);                                  // -(a s)
            TTI_SFPADD(p_sfpu::LREG6, p_sfpu::LCONST_1, p_sfpu::LREG7, p_sfpu::LREG6, 0);   // im' = b c - a s
            TTI_SFPNOP;
            TT_SFPSTORE(p_sfpu::LREG4, LD, ADDR_MOD_3, ae);
            TT_SFPSTORE(p_sfpu::LREG6, LD, ADDR_MOD_3, ae + 2);
        }
    }
}
}  // namespace sfpu
#endif

// compute-API style wrappers (MATH only; call with the Dst section acquired)
ALWI void sfpu_custom_init() { MATH((::ckernel::llk_math_eltwise_binary_sfpu_init<::SfpuType::unused>())); }
ALWI void bcast_sub_row0_tile(uint32_t t_x, uint32_t t_m) {
    MATH((_llk_math_eltwise_binary_sfpu_params_(sfpu::bcast_sub_row0, t_x, t_m, 0, VectorMode::RC_custom)));
}
ALWI void rope_inv_tile(uint32_t t_x, uint32_t t_cs) {
    MATH((_llk_math_eltwise_binary_sfpu_params_(sfpu::rope_inv, t_x, t_cs, 0, VectorMode::RC_custom)));
}

}  // namespace attn
