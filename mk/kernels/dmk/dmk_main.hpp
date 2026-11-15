// mk41 decode megakernel (DMK): unified role bodies for every RISC across all 9 roles.
// Included by mk/kernels/dmk/dmk_<role>.cpp, which defines MK_ROLE_ID (0..8).
//
// Dispatches production 40-layer + LM head execution (dmk_role_*.hpp) by default, and retains census / smoke_lists
// compatibility when (RT_FLAGS & FLAG_SMOKE) != 0.
#pragma once
#include "dmk_common.hpp"
#if defined(COMPILE_FOR_TRISC)
#include "dmk_trisc.hpp"
#else
#include "dops.hpp"
#endif

#ifndef MK_ROLE_ID
#error "MK_ROLE_ID must be defined by the role source (dmk_<role>.cpp)"
#endif

namespace dmk {
constexpr uint32_t CBX_SCALER = 17, CBX_STAT = 18, CBX_AUX = 19, CBX_LAND = 20, CBX_OUT = 21;
}  // namespace dmk

// =====================================================================================================================
#if MK_ROLE_ID == 0  // ------------------------------------------------------------------------------------- W
#if !defined(COMPILE_FOR_TRISC)
#include "dmk_role_w.hpp"
#endif
namespace R_ = mk41::w;
#if defined(COMPILE_FOR_TRISC)
void kernel_main() {
    using namespace dmk;
#ifdef DMK_PROD_ONLY
    constexpr bool is_smoke = false;
#else
    const bool is_smoke = (get_arg_val<uint32_t>(RT_FLAGS) & FLAG_SMOKE) != 0u;
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(R_::CB_act_in, R_::CB_res_ring, R_::CB_part_out);
    trisc_main<R_::OFF_counters, R_::OFF_cbcfg>([&](uint32_t op, uint32_t n, uint32_t k, uint32_t a, uint32_t b) {
        switch (op) {
            case OP_MV_HIFI3:
                if (is_smoke) {
                    if (a == 1u) {
                        op_mv_std<MathFidelity::HiFi3, R_::CB_act_in, R_::CB_res16, R_::CB_part_out>(n, k, 0u, 1u);
                    } else {
                        op_mv_std<MathFidelity::HiFi3, R_::CB_act_in, R_::CB_res_ring, R_::CB_part_out>(n, k, 0u, 1u);
                    }
                } else if (b == 1u) {
                    op_mv_std<MathFidelity::HiFi3, R_::CB_q_bcast, R_::CB_res_ring, R_::CB_part_out>(
                        n, k, a & 0xFFFFu, a >> 16);
                } else if (b == 2u) {
                    op_mv_std<MathFidelity::HiFi3, R_::CB_cb_h, R_::CB_res_ring, R_::CB_part_out>(
                        n, k, a & 0xFFFFu, a >> 16);
                } else if (b == 3u) {
                    op_mv_std<MathFidelity::HiFi3, w_ext::CB_PRED_ACT, R_::CB_res_ring, R_::CB_part_out>(
                        n, k, a & 0xFFFFu, a >> 16);
                } else {
                    op_mv_std<MathFidelity::HiFi3, R_::CB_act_in, R_::CB_res_ring, R_::CB_part_out>(
                        n, k, a & 0xFFFFu, a >> 16);
                }
                break;
            case OP_MV_SPLIT_HIFI2:
                if (is_smoke) {
                    if (a == 2u) {
                        op_mv_std<MathFidelity::HiFi2, R_::CB_act_in, R_::CB_router, R_::CB_part_out>(n, k, 0u, 1u);
                    } else {
                        op_mv_std<MathFidelity::HiFi2, R_::CB_act_in, R_::CB_res_ring, R_::CB_part_out>(n, k, 0u, 1u);
                    }
                } else if (b == 1u) {
                    op_mv_split<R_::CB_q_bcast, R_::CB_act2, R_::CB_res_ring, R_::CB_part_out>(
                        n, k, a & 0xFFFFu, a >> 16);
                } else if (b == 2u) {
                    op_mv_split<R_::CB_cb_h, R_::CB_act2, R_::CB_res_ring, R_::CB_part_out>(
                        n, k, a & 0xFFFFu, a >> 16);
                } else {
                    op_mv_split<R_::CB_act_in, R_::CB_act2, R_::CB_res_ring, R_::CB_part_out>(
                        n, k, a & 0xFFFFu, a >> 16);
                }
                break;
            case OP_MV_FP32W:
                if (is_smoke) {
                    op_mv_std<MathFidelity::HiFi3, R_::CB_act2, R_::CB_res32, R_::CB_part_out>(n, k, 0u, 1u);
                } else {
                    op_mv_mhc<R_::CB_act_in, R_::CB_act2, R_::CB_res_ring, R_::CB_part_out>(n, k, a);
                }
                break;
            case OP_MV_RS8:
                op_mv_rs8<R_::CB_act2, R_::CB_res_ring, R_::CB_part_out>(n, k, a);
                break;
            case OP_MX_DECODE:
                op_mx_decode<R_::CB_mx_stage, R_::CB_mx_dec>(n, a, k);
                break;
            case OP_MV_MX: {
                const uint32_t fl = is_smoke ? 0u : ctrl_word(CR_FLAGS);
                op_mv_mx_chunk<R_::CB_act_in, R_::CB_mx_dec, R_::CB_mx_part>(
                    n, k, a, 0u, 0u, is_smoke ? 0u : b, fl);
                break;
            }
            case OP_SWIGLU:
                op_swiglu<R_::CB_mx_part, R_::CB_cb_h>(n, a);
                break;
            case OP_SWIGLU2:
                op_swiglu2<R_::CB_mx_part, CB_SWIG_O>(a);
                break;
            case OP_MV_W2:
                op_mv_mx_chunk<R_::CB_cb_h, R_::CB_mx_dec, R_::CB_mx_part, R_::CB_mx_acc>(
                    n, k, a, 0u, b);
                break;
            case OP_REDUCE_PARTS:
                op_reduce_parts<R_::CB_mx_part, R_::CB_mx_acc>(n, k, b);
                break;
            case OP_INDEX_SCORE:
                if (!is_smoke) {
                    op_index_score_full(n);
                }
                break;
            case OP_HEAD_LOGITS:
                op_mv_std<MathFidelity::HiFi3, R_::CB_act_in, R_::CB_res_ring, R_::CB_logits>(n, k, 0u, 1u);
                break;
            case OP_COPY:
                op_copy<R_::CB_act_in, R_::CB_act2>(n);
                break;
            default:
                break;
        }
    });
}
#elif defined(COMPILE_FOR_BRISC)
void kernel_main() {
    using namespace dmk;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<true, CNT_PROG_BR, CNT_OPS_BR>(c);
    } else {
        role_w::run_brisc(c);
    }
#else
    role_w::run_brisc(c);
#endif
}
#else
void kernel_main() {
    using namespace dmk;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<false, CNT_PROG_NC, CNT_OPS_NC>(c);
    } else {
        role_w::run_ncrisc(c);
    }
#else
    role_w::run_ncrisc(c);
#endif
}
#endif

// =====================================================================================================================
#elif MK_ROLE_ID == 1  // ----------------------------------------------------------------------------------- A
#if !defined(COMPILE_FOR_TRISC)
#include "dmk_role_a.hpp"
#endif
namespace R_ = mk41::a;
#if defined(COMPILE_FOR_TRISC)
void kernel_main() {
    using namespace dmk;
#ifdef DMK_PROD_ONLY
    constexpr bool is_smoke = false;
#else
    const bool is_smoke = (get_arg_val<uint32_t>(RT_FLAGS) & FLAG_SMOKE) != 0u;
#endif
#ifdef DMK_PROD_ONLY
    compute_kernel_hw_startup<SrcOrder::Reverse>(a_ext::CB_QR, R_::CB_kv_tiles, R_::CB_scores);
#else
    compute_kernel_hw_startup<SrcOrder::Reverse>(is_smoke ? R_::CB_q_bcast : a_ext::CB_QR, R_::CB_kv_tiles, R_::CB_scores);
#endif
    trisc_main<R_::OFF_counters, R_::OFF_cbcfg>([&](uint32_t op, uint32_t n, uint32_t k, uint32_t a, uint32_t b) {
        switch (op) {
            case OP_REDUCE_LAND:
                for (uint32_t s = 0u; s < b; ++s) {
                    cb_wait_front(a_ext::CB_LAND, 288u);
                    cb_pop_front(a_ext::CB_LAND, 288u);
                }
                if (a == 1u) {
                    op_reduce_parts<a_ext::CB_LAND, R_::CB_mx_acc>(n, k, 0u);
                } else if (a == 2u) {
                    op_reduce_parts_bf16<a_ext::CB_LAND, CB_SWIG_O>(n, k);
                } else {
                    op_reduce_parts<a_ext::CB_LAND, R_::CB_red_out>(n, k, 0u);
                }
                op_pop_rem<a_ext::CB_LAND, 288u>(n * k);
                break;
#if !defined(DMK_PROD_ONLY)
            case OP_TYPECAST:
                op_typecast<R_::CB_red_out, CB_SWIG_O>(n);
                break;
#endif
            case OP_MUL_TYPECAST:
                op_mul_typecast<R_::CB_red_out, CB_SWIG_O>(n, a);
                break;
            case OP_ATTN_FULL:
                op_attn_full(n, k);
                break;
            case OP_SWIGLU:
                if (b == 1u) {
                    op_swiglu<R_::CB_red_out, CB_SWIG_O>(n, a);
                } else {
                    op_swiglu<R_::CB_mx_part, R_::CB_cb_h>(n, a);
                }
                break;
            case OP_SWIGLU2:
                op_swiglu2<R_::CB_mx_part, CB_SWIG_O>(a);
                break;
            case OP_MX_DECODE:
                op_mx_decode<R_::CB_mx_stage, R_::CB_mx_dec>(n, a, k);
                break;
            case OP_MV_MX: {
                const uint32_t fl = is_smoke ? 0u : ctrl_word(CR_FLAGS);
                op_mv_mx_chunk<R_::CB_act_in, R_::CB_mx_dec, R_::CB_mx_part>(
                    n, k, a, 0u, 0u, is_smoke ? 0u : b, fl);
                break;
            }
            case OP_MV_W2:
                op_mv_mx_chunk<R_::CB_cb_h, R_::CB_mx_dec, R_::CB_mx_part, R_::CB_mx_acc>(
                    n, k, a, 0u, b);
                break;
            case OP_REDUCE_PARTS:
                if (a == 1u) {
                    op_reduce_parts<a_ext::CB_LAND, R_::CB_red_out>(n, k, b);
                } else {
                    op_reduce_parts<R_::CB_mx_part, R_::CB_mx_acc>(n, k, b);
                }
                break;
#if !defined(DMK_PROD_ONLY)
            case OP_COPY:
                op_copy<R_::CB_act_in, R_::CB_q_bcast>(n);
                break;
#endif
            default:
                break;
        }
    });
}
#elif defined(COMPILE_FOR_BRISC)
void kernel_main() {
    using namespace dmk;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<true, CNT_PROG_BR, CNT_OPS_BR>(c);
    } else {
        role_a::run_brisc(c);
    }
#else
    role_a::run_brisc(c);
#endif
}
#else
void kernel_main() {
    using namespace dmk;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<false, CNT_PROG_NC, CNT_OPS_NC>(c);
    } else {
        role_a::run_ncrisc(c);
    }
#else
    role_a::run_ncrisc(c);
#endif
}
#endif

// =====================================================================================================================
#elif MK_ROLE_ID == 2  // ----------------------------------------------------------------------------------- R
#if !defined(COMPILE_FOR_TRISC)
#include "dmk_role_r.hpp"
#endif
namespace R_ = mk41::r;
#if defined(COMPILE_FOR_TRISC)
void kernel_main() {
    using namespace dmk;
#ifdef DMK_PROD_ONLY
    constexpr bool is_smoke = false;
#else
    const bool is_smoke = (get_arg_val<uint32_t>(RT_FLAGS) & FLAG_SMOKE) != 0u;
#endif
    compute_kernel_hw_startup(R_::CB_x_f32, R_::CB_x_res);
    trisc_main<R_::OFF_counters, R_::OFF_cbcfg>([&](uint32_t op, uint32_t n, uint32_t k, uint32_t a, uint32_t b) {
        switch (op) {
            case OP_HUB_PRE_SUMSQ:
                if (b == 1u) {
                    op_hub_pred_sumsq<R_::CB_x_res, r_ext::CB_H_MID, r_ext::CB_STAT>(a);
                } else {
                    op_hub_pre_sumsq<R_::CB_x_res, r_ext::CB_H_MID, r_ext::CB_STAT>(a);
                }
                break;
            case OP_R0_RSTD:
                op_r0_rstd<r_ext::CB_AR8, r_ext::CB_STAT>(a);
                break;
            case OP_RMSNORM:
                if (is_smoke) {
                    op_rmsnorm<R_::CB_sfpu_tmp, R_::CB_norm_w_cb, R_::CB_x_res, true>(n, a, 0u, false);
                } else {
                    op_rmsnorm<r_ext::CB_H_MID, R_::CB_norm_w_cb, r_ext::CB_RN_OUT, false>(n, a, b, k != 0u);
                }
                break;
            case OP_AR_SUM:
                if (a == 1u) {
                    op_reduce_parts<r_ext::CB_AR8, r_ext::CB_STAT>(n, k, 0u);
                } else if (a == 2u) {
                    op_ar_sum_bf16<r_ext::CB_AR_BF16, R_::CB_x_f32>(k);
                } else {
                    op_reduce_parts<r_ext::CB_AR8, R_::CB_x_f32>(n, k, 0u);
                }
                break;
            case OP_HC_POST:
                op_hc_post<R_::CB_x_f32, R_::CB_x_res, R_::CB_x_res>(a);
                break;
            case OP_ENGRAM_STATS:
                op_engram_stats<R_::CB_x_res, r_ext::CB_EG_KV, r_ext::CB_EG_QK, r_ext::CB_STAT>();
                break;
            case OP_ENGRAM_GATE:
                op_engram_apply<R_::CB_x_res, r_ext::CB_EG_KV, R_::CB_sfpu_tmp, R_::CB_x_f32, r_ext::CB_H_MID, R_::CB_x_res>();
                break;
            case OP_TYPECAST:
                op_typecast<R_::CB_x_f32, R_::CB_x_post>(n);
                break;
            case OP_COPY:
                if (is_smoke) {
                    op_copy<R_::CB_x_res, R_::CB_x_post>(n);
                } else {
                    op_copy<R_::CB_x_post, R_::CB_x_res>(n);
                }
                break;
            case OP_POP_X_RES:
                op_copy<R_::CB_x_res, r_ext::CB_RN_OUT>(n);
                break;
            default:
                break;
        }
    });
}
#elif defined(COMPILE_FOR_BRISC)
void kernel_main() {
    using namespace dmk;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<true, CNT_PROG_BR, CNT_OPS_BR>(c);
    } else {
        role_r::run_brisc(c);
    }
#else
    role_r::run_brisc(c);
#endif
}
#else
void kernel_main() {
    using namespace dmk;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<false, CNT_PROG_NC, CNT_OPS_NC>(c);
    } else {
        role_r::run_ncrisc(c);
    }
#else
    role_r::run_ncrisc(c);
#endif
}
#endif

// =====================================================================================================================
#elif MK_ROLE_ID == 3  // ----------------------------------------------------------------------------------- Q
#if !defined(COMPILE_FOR_TRISC)
#include "dmk_role_q.hpp"
#endif
namespace R_ = mk41::q;
#if defined(COMPILE_FOR_TRISC)
void kernel_main() {
    using namespace dmk;
#ifdef DMK_PROD_ONLY
    constexpr bool is_smoke = false;
#else
    const bool is_smoke = (get_arg_val<uint32_t>(RT_FLAGS) & FLAG_SMOKE) != 0u;
#endif
    compute_kernel_hw_startup(R_::CB_qkv_f32, R_::CB_q_bcast);
    trisc_main<R_::OFF_counters, R_::OFF_cbcfg>([&](uint32_t op, uint32_t n, uint32_t k, uint32_t a, uint32_t b) {
        switch (op) {
            case OP_RMSNORM:
                if (is_smoke) {
                    op_rmsnorm<R_::CB_qkv_f32, CBX_AUX, CBX_OUT, true>(n, a, 0u, false);
                } else {
                    op_rmsnorm<q_ext::CB_DN_IN, q_ext::CB_DN_W, q_ext::CB_DN_OUT, true>(n, a, b, false);
                }
                break;
            case OP_ROPE:
                if (is_smoke) {
                    op_rope<R_::CB_qkv_f32, CBX_AUX, CBX_LAND, true>(n, 0u);
                } else {
                    op_rope<R_::CB_qkv_f32, q_ext::CB_RP_CS, q_ext::CB_RP_O, true>(n, 0u, b);
                }
                break;
            case OP_PAIR_SOFTMAX:
                if (is_smoke) {
                    op_pair_softmax<R_::CB_qkv_f32, CBX_LAND>(1u, a);
                } else {
                    op_pair_softmax<q_ext::CB_CMP_IN, q_ext::CB_CMP_O>(n, a);
                }
                break;
            case OP_MX_DECODE:
                op_mx_decode<R_::CB_mx_stage, R_::CB_mx_dec>(n, a, k);
                break;
            case OP_MV_MX: {
                const uint32_t fl = is_smoke ? 0u : ctrl_word(CR_FLAGS);
                op_mv_mx_chunk<R_::CB_act_in, R_::CB_mx_dec, R_::CB_mx_part>(
                    n, k, a, 0u, 0u, is_smoke ? 0u : b, fl);
                break;
            }
            case OP_SWIGLU:
                op_swiglu<R_::CB_mx_part, R_::CB_cb_h>(n, a);
                break;
            case OP_SWIGLU2:
                op_swiglu2<R_::CB_mx_part, CB_SWIG_O>(a);
                break;
            case OP_MV_W2:
                op_mv_mx_chunk<R_::CB_cb_h, R_::CB_mx_dec, R_::CB_mx_part, R_::CB_mx_acc>(
                    n, k, a, 0u, b);
                break;
            case OP_REDUCE_PARTS:
                op_reduce_parts<R_::CB_mx_part, R_::CB_mx_acc>(n, k, b);
                break;
#if !defined(DMK_PROD_ONLY)
            case OP_COPY:
                op_copy<R_::CB_act_in, R_::CB_q_bcast>(n);
                break;
#endif
            default:
                break;
        }
    });
}
#elif defined(COMPILE_FOR_BRISC)
void kernel_main() {
    using namespace dmk;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<true, CNT_PROG_BR, CNT_OPS_BR>(c);
    } else {
        role_q::run_brisc(c);
    }
#else
    role_q::run_brisc(c);
#endif
}
#else
void kernel_main() {
    using namespace dmk;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<false, CNT_PROG_NC, CNT_OPS_NC>(c);
    } else {
        role_q::run_ncrisc(c);
    }
#else
    role_q::run_ncrisc(c);
#endif
}
#endif

// =====================================================================================================================
#elif MK_ROLE_ID == 4  // ----------------------------------------------------------------------------------- S
#if !defined(COMPILE_FOR_TRISC)
#include "dmk_role_smcio.hpp"
#endif
namespace R_ = mk41::s;
#if defined(COMPILE_FOR_TRISC)
void kernel_main() {
    using namespace dmk;
    compute_kernel_hw_startup(R_::CB_sfpu_io, R_::CB_router_out);
    trisc_main<R_::OFF_counters, R_::OFF_cbcfg>([&](uint32_t op, uint32_t n, uint32_t k, uint32_t a, uint32_t b) {
        switch (op) {
            case OP_ROUTER_SCORE:
                if (a == 1u) {
                    op_router_score_384_dense<s_ext::CB_RTR_IN32, s_ext::CB_RTR_OUT32>();
                } else {
                    op_router_score<R_::CB_sfpu_io, R_::CB_router_out>(n);
                }
                break;
            case OP_ROUTER_RENORM:
                op_router_renorm<R_::CB_sfpu_io, R_::CB_router_out>();
                break;
#if !defined(DMK_PROD_ONLY)
            case OP_COPY:
                op_copy<R_::CB_act_in, R_::CB_q_bcast>(n);
                break;
#endif
            default:
                break;
        }
        (void)k;
        (void)a;
        (void)b;
    });
}
#elif defined(COMPILE_FOR_BRISC)
void kernel_main() {
    using namespace dmk;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<true, CNT_PROG_BR, CNT_OPS_BR>(c);
    } else {
        role_s::run_brisc(c);
    }
#else
    role_s::run_brisc(c);
#endif
}
#else
void kernel_main() {
    using namespace dmk;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<false, CNT_PROG_NC, CNT_OPS_NC>(c);
    } else {
        role_s::run_ncrisc(c);
    }
#else
    role_s::run_ncrisc(c);
#endif
}
#endif

// =====================================================================================================================
#elif MK_ROLE_ID == 5  // ----------------------------------------------------------------------------------- M
#if !defined(COMPILE_FOR_TRISC)
#include "dmk_role_smcio.hpp"
#endif
namespace R_ = mk41::m;
#if defined(COMPILE_FOR_TRISC)
void kernel_main() {
    using namespace dmk;
#ifdef DMK_PROD_ONLY
    constexpr bool is_smoke = false;
#else
    const bool is_smoke = (get_arg_val<uint32_t>(RT_FLAGS) & FLAG_SMOKE) != 0u;
#endif
    compute_kernel_hw_startup(R_::CB_mix_land_cb, R_::CB_mix_out);
    trisc_main<R_::OFF_counters, R_::OFF_cbcfg>([&](uint32_t op, uint32_t n, uint32_t k, uint32_t a, uint32_t b) {
        switch (op) {
            case OP_REDUCE_PARTS:
                op_reduce_parts<R_::CB_mix_land_cb, R_::CB_mix_out>(n, k, 0u);
                break;
            case OP_SINKHORN:
                if (is_smoke) {
                    op_sinkhorn<R_::CB_sk_f32, CBX_OUT>(n, k);
                } else {
                    op_sinkhorn<m_ext::CB_SK_IN, m_ext::CB_SK_OUT>(n, k);
                }
                break;
#if !defined(DMK_PROD_ONLY)
            case OP_COPY:
                op_copy<R_::CB_act_in, R_::CB_q_bcast>(n);
                break;
#endif
            default:
                break;
        }
        (void)a;
        (void)b;
    });
}
#elif defined(COMPILE_FOR_BRISC)
void kernel_main() {
    using namespace dmk;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<true, CNT_PROG_BR, CNT_OPS_BR>(c);
    } else {
        role_m::run_brisc(c);
    }
#else
    role_m::run_brisc(c);
#endif
}
#else
void kernel_main() {
    using namespace dmk;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<false, CNT_PROG_NC, CNT_OPS_NC>(c);
    } else {
        role_m::run_ncrisc(c);
    }
#else
    role_m::run_ncrisc(c);
#endif
}
#endif

// =====================================================================================================================
#elif MK_ROLE_ID == 6  // ----------------------------------------------------------------------------------- C
#if defined(COMPILE_FOR_BRISC)
#pragma GCC optimize("Os")
#include "dmk_role_smcio.hpp"
void kernel_main() {
    using namespace dmk;
    namespace R_ = mk41::c;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
    c_role::Fabric f;
    if (c.flags & FLAG_HAS_FABRIC) {
        size_t idx = RT_FABRIC;
        f.mgr = FabricConnectionManager::build_from_args<
            FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(idx);
        f.mgr.open_finish();
        f.up = f.mgr.has_forward_connection() && f.mgr.has_backward_connection();
    }
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<false, CNT_PROG_BR, CNT_OPS_BR>(c);
    } else {
        role_c::run_brisc(c, f);
    }
#else
    role_c::run_brisc(c, f);
#endif
    if (f.up) {
        f.mgr.close();
    }
}
#elif defined(COMPILE_FOR_NCRISC)
#include "dmk_role_smcio.hpp"
void kernel_main() {
    using namespace dmk;
    namespace R_ = mk41::c;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<false, CNT_PROG_NC, CNT_OPS_NC>(c);
    } else {
        role_c::run_ncrisc(c);
    }
#else
    role_c::run_ncrisc(c);
#endif
}
#else
void kernel_main() {}
#endif

// =====================================================================================================================
#elif MK_ROLE_ID == 7  // ----------------------------------------------------------------------------------- IO
#if defined(COMPILE_FOR_BRISC)
#include "dmk_role_smcio.hpp"
void kernel_main() {
    using namespace dmk;
    namespace R_ = mk41::io;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
    SocketSenderInterface s{};
    const bool sock = (c.flags & FLAG_HAS_SOCKET) && (c.d2h_cfg != 0u);
    if (sock) {
        s = create_sender_socket_interface(c.d2h_cfg);
        set_sender_socket_page_size(s, 128);
    }
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<false, CNT_PROG_BR, CNT_OPS_BR>(c);
    } else {
        role_io::run_brisc(c, s, sock);
    }
#else
    role_io::run_brisc(c, s, sock);
#endif
    if (sock) {
        update_socket_config(s);
        noc_async_write_barrier();
        noc_async_write_clear_pcie_state(NOC_INDEX, write_cmd_buf);
    }
}
#elif defined(COMPILE_FOR_NCRISC)
#include "dmk_role_smcio.hpp"
void kernel_main() {
    using namespace dmk;
    namespace R_ = mk41::io;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<false, CNT_PROG_NC, CNT_OPS_NC>(c);
    } else {
        role_io::run_ncrisc(c);
    }
#else
    role_io::run_ncrisc(c);
#endif
}
#else
void kernel_main() {}
#endif

// =====================================================================================================================
#elif MK_ROLE_ID == 8  // ------------------------------------------------------------------------------- SPARE
#if !defined(COMPILE_FOR_TRISC)
#include "dmk_role_smcio.hpp"
#endif
namespace R_ = mk41::spare;
#if defined(COMPILE_FOR_TRISC)
void kernel_main() {
    using namespace dmk;
#ifdef DMK_PROD_ONLY
    constexpr bool is_smoke = false;
#else
    const bool is_smoke = (get_arg_val<uint32_t>(RT_FLAGS) & FLAG_SMOKE) != 0u;
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(R_::CB_act_in, R_::CB_mx_dec, R_::CB_mx_part);
    trisc_main<R_::OFF_counters, R_::OFF_cbcfg>([&](uint32_t op, uint32_t n, uint32_t k, uint32_t a, uint32_t b) {
        switch (op) {
            case OP_MX_DECODE:
                op_mx_decode<R_::CB_mx_stage, R_::CB_mx_dec>(n, a, k);
                break;
            case OP_MV_MX: {
                const uint32_t fl = is_smoke ? 0u : ctrl_word(CR_FLAGS);
                op_mv_mx_chunk<R_::CB_act_in, R_::CB_mx_dec, R_::CB_mx_part>(
                    n, k, a, 0u, 0u, is_smoke ? 0u : b, fl);
                break;
            }
            case OP_SWIGLU:
                op_swiglu<R_::CB_mx_part, R_::CB_cb_h>(n, a);
                break;
            case OP_SWIGLU2:
                op_swiglu2<R_::CB_mx_part, CB_SWIG_O>(a);
                break;
            case OP_MV_W2:
                op_mv_mx_chunk<R_::CB_cb_h, R_::CB_mx_dec, R_::CB_mx_part, R_::CB_mx_acc>(
                    n, k, a, 0u, b);
                break;
            case OP_REDUCE_PARTS:
                if (a == 1u) {
                    op_reduce_parts<spare_ext::CB_PRED_LAND, R_::CB_mx_acc>(n, k, b);
                } else {
                    op_reduce_parts<R_::CB_mx_part, R_::CB_mx_acc>(n, k, b);
                }
                break;
            default:
                break;
        }
    });
}
#elif defined(COMPILE_FOR_BRISC)
void kernel_main() {
    using namespace dmk;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<true, CNT_PROG_BR, CNT_OPS_BR>(c);
    } else {
        role_spare::run_brisc(c);
    }
#else
    role_spare::run_brisc(c);
#endif
}
#else
void kernel_main() {
    using namespace dmk;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag>();
#if !defined(DMK_PROD_ONLY)
    if (c.flags & FLAG_SMOKE) {
        smoke_dm_main<false, CNT_PROG_NC, CNT_OPS_NC>(c);
    } else {
        role_spare::run_ncrisc(c);
    }
#else
    role_spare::run_ncrisc(c);
#endif
}
#endif

#else
#error "unknown MK_ROLE_ID"
#endif
