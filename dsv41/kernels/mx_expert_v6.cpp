// 6-token multi-group batched MX expert kernel on the 54 c04_plan.json consumer cores per chip.
//
// Executes all n_groups (1 <= n_groups <= 6) 6-expert groups of a layer in ONE kernel/trace launch:
//   1. Coalesced distributed CB_X load + L1 multicast: each worker reads <= 3 tiles (6 x 192 B DRAM reads,
//      320 DRAM reads total across the chip instead of 103,680) and multicasts contiguous 192 B L1 blocks
//      into CB_X across all 54 workers ONCE per layer (< 20 us).
//   2. Double-buffered multi-group streaming: NCRISC streams group gi+1's w13 + w2 MXFP4 weights into
//      CB_STAGE / CB_SC / CB_SC_W2 in parallel behind TRISC's 6-token L1 matmuls of group gi.
//   3. In-L1 group-to-group accumulation: intermediate groups pack reduced fp32 partials directly into
//      32-page CB_SH_IN (zero DRAM round-trips), and BRISC writes v_moe_fold32 ONCE on the final group,
//      preserving bit-exact ascending-expert IEEE-754 fp32 summation order.
#include <cstdint>

namespace mx_exp_v6 {

constexpr uint32_t N_TOK       = 6;
constexpr uint32_t CB_STAGE    = 0,  OFF_STAGE   = 0,       PG_STAGE   = 576,  NP_STAGE   = 512;  // 294912 B
constexpr uint32_t CB_SC       = 1,  OFF_SC      = 294912,  PG_SC      = 32,   NP_SC      = 640;  // 20480 B (2 x 320)
constexpr uint32_t CB_DEC      = 2,  OFF_DEC     = 315392,  PG_DEC     = 1088, NP_DEC     = 320;  // 348160 B (w1 + w3)
constexpr uint32_t CB_SC_W2    = 3,  OFF_SC_W2   = 663552,  PG_SC_W2   = 32,   NP_SC_W2   = 324;  // 10368 B (2 x 162 / 3 x 108)
constexpr uint32_t CB_DEC_W2   = 4,  OFF_DEC_W2  = 673920,  PG_DEC_W2  = 1088, NP_DEC_W2  = 324;  // 352512 B (w2)
constexpr uint32_t CB_X        = 5,  OFF_X       = 1058304, PG_X       = 64,   NP_X_ONE   = 160, NP_X_ALL = 960; // 61440 B
constexpr uint32_t CB_PART     = 6,  OFF_PART    = 1036672, PG_PART    = 128,  NP_PART    = 4;    // 512 B (u2d fp32)
constexpr uint32_t CB_G        = 7,  OFF_G       = 1037184, PG_G       = 128,  NP_G       = 2;    // 256 B (u2d fp32)
constexpr uint32_t CB_U        = 8,  OFF_U       = 1037440, PG_U       = 128,  NP_U       = 2;    // 256 B (u2d fp32)
constexpr uint32_t CB_H_OUT    = 11, OFF_H_OUT   = 1038208, PG_H_OUT   = 64,   NP_H_OUT   = 2;    // 128 B
constexpr uint32_t CB_H_BCAST  = 12, OFF_H_BCAST = 1038336, PG_H_BCAST = 64,   NP_H_BCAST = 128;  // 8192 B (2 x 64)
constexpr uint32_t CB_W2_PART  = 13, OFF_W2_PART = 1046528, PG_W2_PART = 128,  NP_W2_PART = 18;   // 2304 B (u2d fp32)
constexpr uint32_t CB_SH_IN    = 14, OFF_SH_IN   = 1026432, PG_SH_IN   = 128,  NP_SH_BUF  = 32;   // 4096 B (u2d fp32, 8 x 4)
constexpr uint32_t CB_Y_OUT    = 15, OFF_Y_OUT   = 1030528, PG_Y_OUT   = 128,  NP_Y_ALL   = 24;   // 3072 B

constexpr uint32_t OFF_SCHED   = 1049856; // 8448 B scratch before OFF_X (1058304)

// Persistent sync_v6_t layout (64 uint32 words per worker):
//   words [0..5]: 6-slot cyclic barrier counters for h_bcast tok = 0..5 (tok resets (tok + 3) % 6 after barrier)
//   words [6..9]: 4-slot cyclic barrier counters for CB_X multicast (x_slot resets (x_slot + 2) & 3 after barrier)
//   word  [16]:   per-worker CB_X launch generation counter
constexpr uint32_t W_H_RING    = 0;
constexpr uint32_t W_X_RING    = 6;
constexpr uint32_t W_DONE_BR   = 10, W_DONE_NC = 11, W_DONE_TR0 = 12, W_DONE_TR1 = 13, W_DONE_TR2 = 14;
constexpr uint32_t W_X_GEN     = 16;
constexpr uint32_t W_H_GEN     = 17;
constexpr uint32_t W_DIAG      = 20;
constexpr uint32_t DONE_MAGIC  = 0x600DF00Du;
constexpr uint32_t N_WORKERS   = 54;
constexpr uint32_t STRIDE_W13  = 8;
constexpr uint32_t STRIDE_W2   = 8;
constexpr uint32_t CTRL_GRP_STRIDE = 42; // [0..5] = addrs6, [6..41] = weights36

inline __attribute__((always_inline)) uint32_t calc_active_mask(
    const volatile uint32_t tt_l1_ptr* g_ctrl, uint32_t tok) {
    const volatile uint32_t tt_l1_ptr* w_row = g_ctrl + 6u + tok * 6u;
    uint32_t mask = 0u;
    for (uint32_t e = 0; e < 6u; ++e) {
        if ((w_row[e] & 0x7FFFFFFFu) != 0u) {
            mask |= (1u << e);
        }
    }
    return mask;
}

inline __attribute__((always_inline)) uint32_t calc_group_mask(
    const volatile uint32_t tt_l1_ptr* g_ctrl) {
    uint32_t mask = 0u;
    for (uint32_t tok = 0; tok < N_TOK; ++tok) {
        mask |= calc_active_mask(g_ctrl, tok);
    }
    return mask;
}

inline __attribute__((always_inline)) uint32_t calc_group_w2_slots(
    uint32_t group_mask, uint32_t gi, uint32_t n_groups) {
    if (group_mask == 0u) {
        return 0u;
    }
    if (gi + 1u < n_groups) {
        return 6u;
    }
    uint32_t m_w2 = 0u;
    for (uint32_t e = 0; e < 6u; ++e) {
        if (group_mask & (1u << e)) {
            m_w2 = e + 1u;
        }
    }
    return m_w2;
}

constexpr uint32_t RT_W_IDX     = 0;
constexpr uint32_t RT_ARENA     = 1;
constexpr uint32_t RT_MX_ADDR   = 2;
constexpr uint32_t RT_X_ADDR    = 3;
constexpr uint32_t RT_SH_ADDR   = 4;
constexpr uint32_t RT_Y_ADDR    = 5;
constexpr uint32_t RT_DUMP_ADDR = 6;
constexpr uint32_t RT_DEADMAN   = 8;
constexpr uint32_t RT_XY0       = 9;

}  // namespace mx_exp_v6

inline __attribute__((always_inline)) uint32_t read_wall_clock_lo() {
    volatile uint32_t tt_reg_ptr* clk_lo = reinterpret_cast<volatile uint32_t tt_reg_ptr*>(0xFFB121F0u);
    return *clk_lo;
}

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_api.h"
#include "../../mk/kernels/dmk/u2d_fp32.hpp"
#include "../../mk/kernels/mx/mx_k2.hpp"
#include "../../mk/kernels/smallops/sops_sfpu.hpp"

using namespace mx_exp_v6;

#define SOPS(...) MATH((sops::run(__VA_ARGS__)))
#define SOPS_INIT() MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {})))

namespace {

#ifdef TRISC_MATH
sfpi_inline void exp_swiglu_vec(int k, const sfpi::vFloat& w) {
    sfpi::vFloat gb = sops::rne_bf16(sfpi::dst_reg[k]);
    sfpi::vFloat ub = sops::rne_bf16(sfpi::dst_reg[sops::TILE + k]);
    sfpi::vFloat g = sfpi::min(gb, 10.0f);
    sfpi::vFloat u = sfpi::clamp(ub, -10.0f, 10.0f);
    sfpi::vFloat sl = g * sops::sigmoid(g);
    sfpi::vFloat h = (sl * u) * w;
    sfpi::dst_reg[k] = sops::rne_bf16(h);
}

sfpi_inline void exp_swiglu(uint32_t w_bits) {
    if (w_bits == 0u) {
        sfpi::dst_reg[0] = 0.0f;
        sfpi::dst_reg[1] = 0.0f;
        sfpi::dst_reg[8] = 0.0f;
        sfpi::dst_reg[9] = 0.0f;
        return;
    }
    sops::load_recip_consts();
    const sfpi::vFloat w = sops::f32c(w_bits);
    exp_swiglu_vec(0, w);
    exp_swiglu_vec(1, w);
    exp_swiglu_vec(8, w);
    exp_swiglu_vec(9, w);
}

sfpi_inline void exp_sum4_vec(int k) {
    sfpi::vFloat acc = sfpi::vFloat(sfpi::dst_reg[k]);
    acc = acc + sfpi::vFloat(sfpi::dst_reg[sops::TILE + k]);
    acc = acc + sfpi::vFloat(sfpi::dst_reg[2 * sops::TILE + k]);
    acc = acc + sfpi::vFloat(sfpi::dst_reg[3 * sops::TILE + k]);
    sfpi::dst_reg[k] = acc;
}

sfpi_inline void exp_sum4() {
    exp_sum4_vec(0);
    exp_sum4_vec(1);
    exp_sum4_vec(8);
    exp_sum4_vec(9);
}

sfpi_inline void exp_zero() {
    sfpi::dst_reg[0] = 0.0f;
    sfpi::dst_reg[1] = 0.0f;
    sfpi::dst_reg[8] = 0.0f;
    sfpi::dst_reg[9] = 0.0f;
}

sfpi_inline void exp_sum1_vec(int k) {
    sfpi::dst_reg[k] = sfpi::vFloat(sfpi::dst_reg[k]) + 0.0f;
}

sfpi_inline void exp_sum1() {
    exp_sum1_vec(0);
    exp_sum1_vec(1);
    exp_sum1_vec(8);
    exp_sum1_vec(9);
}

sfpi_inline void exp_sum2_vec(int k) {
    sfpi::dst_reg[k] = sfpi::vFloat(sfpi::dst_reg[k]) + sfpi::vFloat(sfpi::dst_reg[sops::TILE + k]);
}

sfpi_inline void exp_sum2() {
    exp_sum2_vec(0);
    exp_sum2_vec(1);
    exp_sum2_vec(8);
    exp_sum2_vec(9);
}

sfpi_inline void exp_sum3_vec(int k) {
    sfpi::vFloat acc = sfpi::vFloat(sfpi::dst_reg[k]);
    acc = acc + sfpi::vFloat(sfpi::dst_reg[sops::TILE + k]);
    acc = acc + sfpi::vFloat(sfpi::dst_reg[2 * sops::TILE + k]);
    sfpi::dst_reg[k] = acc;
}

sfpi_inline void exp_sum3() {
    exp_sum3_vec(0);
    exp_sum3_vec(1);
    exp_sum3_vec(8);
    exp_sum3_vec(9);
}
#endif

inline void run_swiglu(uint32_t w_bits) {
    cb_wait_front(CB_G, 1);
    cb_wait_front(CB_U, 1);
    tile_regs_acquire();
    reconfig_full_operand_srca(CB_G);
    copy_init(CB_G);
    dmk_copy_fp32(CB_G, 0, 0);
    dmk_copy_fp32(CB_U, 0, 1);
    SOPS_INIT();
    SOPS(0, exp_swiglu, w_bits);
    tile_regs_commit();
    cb_pop_front(CB_G, 1);
    cb_pop_front(CB_U, 1);

    cb_reserve_back(CB_H_OUT, 1);
    tile_regs_wait();
    pack_reconfig_data_format<true>(CB_H_OUT);
    pack_tile<true>(0, CB_H_OUT, 0);
    tile_regs_release();
    cb_push_back(CB_H_OUT, 1);
}

inline void reduce_experts_w2_v6_sparse(uint32_t nn, uint32_t acc_prev, uint32_t m_act, uint32_t cb_out) {
    cb_reserve_back(cb_out, 4);
    SOPS_INIT();
    pack_reconfig_data_format<true>(cb_out);
    if (m_act == 0u) {
        if (acc_prev) {
            reconfig_full_operand_srca(CB_SH_IN);
            copy_init(CB_SH_IN);
            for (uint32_t j = 0; j < nn; ++j) {
                tile_regs_acquire();
                dmk_copy_fp32(CB_SH_IN, j, 0);
                SOPS(0, exp_sum1);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, cb_out, j);
                tile_regs_release();
            }
            cb_pop_front(CB_SH_IN, 4);
        } else {
            for (uint32_t j = 0; j < nn; ++j) {
                tile_regs_acquire();
                SOPS(0, exp_zero);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, cb_out, j);
                tile_regs_release();
            }
        }
        cb_push_back(cb_out, 4);
        return;
    }

    cb_wait_front(CB_W2_PART, 18);
    reconfig_full_operand_srca(CB_W2_PART);
    copy_init(CB_W2_PART);
    const uint32_t n_terms = acc_prev + m_act;
    for (uint32_t j = 0; j < nn; ++j) {
        uint32_t cb_t[7], idx_t[7];
        uint32_t nt = 0u;
        if (acc_prev) {
            cb_t[nt]  = CB_SH_IN;
            idx_t[nt] = j;
            nt++;
        }
        for (uint32_t i = 0; i < m_act; ++i) {
            cb_t[nt]  = CB_W2_PART;
            idx_t[nt] = i * 3u + j;
            nt++;
        }
        if (n_terms <= 4u) {
            tile_regs_acquire();
            for (uint32_t t = 0; t < n_terms; ++t) {
                dmk_copy_fp32(cb_t[t], idx_t[t], t);
            }
            if (n_terms == 1u) {
                SOPS(0, exp_sum1);
            } else if (n_terms == 2u) {
                SOPS(0, exp_sum2);
            } else if (n_terms == 3u) {
                SOPS(0, exp_sum3);
            } else {
                SOPS(0, exp_sum4);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_out, j);
            tile_regs_release();
        } else {
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4u; ++t) {
                dmk_copy_fp32(cb_t[t], idx_t[t], t);
            }
            SOPS(0, exp_sum4);
            tile_regs_commit();
            cb_reserve_back(CB_PART, 1);
            tile_regs_wait();
            pack_tile<true>(0, CB_PART, 0);
            tile_regs_release();
            cb_push_back(CB_PART, 1);

            const uint32_t rem = n_terms - 4u;
            cb_wait_front(CB_PART, 1);
            tile_regs_acquire();
            dmk_copy_fp32(CB_PART, 0, 0);
            for (uint32_t r = 0; r < rem; ++r) {
                dmk_copy_fp32(cb_t[4u + r], idx_t[4u + r], 1u + r);
            }
            if (rem == 1u) {
                SOPS(0, exp_sum2);
            } else if (rem == 2u) {
                SOPS(0, exp_sum3);
            } else {
                SOPS(0, exp_sum4);
            }
            tile_regs_commit();
            cb_pop_front(CB_PART, 1);
            tile_regs_wait();
            pack_tile<true>(0, cb_out, j);
            tile_regs_release();
        }
    }
    cb_pop_front(CB_W2_PART, 18);
    if (acc_prev) {
        cb_pop_front(CB_SH_IN, 4);
    }
    cb_push_back(cb_out, 4);
}

}  // namespace

void kernel_main() {
    const volatile uint32_t tt_l1_ptr* sched =
        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_arg_val<uint32_t>(RT_SH_ADDR));
    const volatile uint32_t tt_l1_ptr* ctrl =
        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_arg_val<uint32_t>(RT_MX_ADDR));
    volatile uint32_t tt_l1_ptr* sync =
        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_arg_val<uint32_t>(RT_DUMP_ADDR));

    const uint32_t k_pick   = sched[0];
    const uint32_t nn       = sched[3];
    const uint32_t n_groups = ctrl[0];
    const uint32_t w2_tiles = 9 * nn;
    const uint32_t w2_total = 6 * w2_tiles;   // always full: CB_SC_W2 / CB_DEC_W2 rings (324) need unit | capacity

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_DEC, CB_G);
    mx::K2State st_w13, st_w2;
    mx::k2_state_init<CB_SC>(st_w13, NP_STAGE);
    mx::k2_state_init<CB_SC_W2>(st_w2, NP_STAGE);
    uint32_t cur_stage_pos = 0u;

    cb_wait_front(CB_X, NP_X_ALL);

    for (uint32_t gi = 0; gi < n_groups; ++gi) {
        const volatile uint32_t tt_l1_ptr* g_ctrl = ctrl + 4u + gi * CTRL_GRP_STRIDE;
        const uint32_t acc_prev = (gi > 0u) ? 1u : 0u;
        const uint32_t is_last  = (gi + 1u == n_groups) ? 1u : 0u;
        const uint32_t cb_out   = is_last ? CB_Y_OUT : CB_SH_IN;
        const uint32_t group_mask = calc_group_mask(g_ctrl);
        const bool own_active   = (group_mask & (1u << k_pick)) != 0u;
        const uint32_t w2_cnt   = w2_total;

        // 1. Decode 320 w1/w3 tiles of group gi into L1 CB_DEC ONLY if k_pick is active in group gi
        if (own_active) {
            st_w13.stage_pos = cur_stage_pos;
            mx::decode_unit<CB_STAGE, CB_DEC>(st_w13, 320, 4);
            cb_wait_front(CB_DEC, 320);
            cb_pop_front(CB_SC, 320);
            cur_stage_pos = st_w13.stage_pos;
        }

        for (uint32_t tok = 0; tok < N_TOK; ++tok) {
            const uint32_t active_mask = calc_active_mask(g_ctrl, tok);
            uint32_t act_e[6];
            uint32_t m_act = 0u;
            for (uint32_t e = 0; e < 6u; ++e) {
                if (active_mask & (1u << e)) {
                    act_e[m_act++] = e;
                }
            }
            if (acc_prev) {
                cb_wait_front(CB_SH_IN, 4);
            }

            if (m_act == 0u) {
                if (tok == 0u && w2_cnt > 0u) {
                    st_w2.stage_pos = cur_stage_pos;
                    mx::decode_unit<CB_STAGE, CB_DEC_W2>(st_w2, w2_cnt, 4);
                    cb_wait_front(CB_DEC_W2, w2_cnt);
                    cb_pop_front(CB_SC_W2, w2_cnt);
                    cur_stage_pos = st_w2.stage_pos;
                }
                reduce_experts_w2_v6_sparse(nn, acc_prev, 0u, cb_out);
                continue;
            }

            // 2 & 3. Matvec w1 -> CB_G and w3 -> CB_U + SwiGLU -> CB_H_OUT ONLY if k_pick is active for tok
            if (active_mask & (1u << k_pick)) {
                const uint32_t w_bits = g_ctrl[6u + tok * 6u + k_pick];
                const uint32_t x_base = tok * NP_X_ONE;
                reconfig_full_operand<SrcOrder::Reverse>(CB_X, CB_DEC);
                mx::mm_init<ckernel::MathFidelity::HiFi3>(CB_X, CB_DEC, 1, 1, 1, 160);
                pack_reconfig_data_format<true>(CB_G);
                cb_reserve_back(CB_G, 1);
                cb_reserve_back(CB_U, 1);

                tile_regs_acquire();
                for (uint32_t k = 0; k < 160; ++k) {
                    mx::mm_block<ckernel::MathFidelity::HiFi3>(CB_X, CB_DEC, x_base + k, k, 0, 1, 1, 160);
                }
                tile_regs_commit();

                tile_regs_acquire();
                for (uint32_t k = 0; k < 160; ++k) {
                    mx::mm_block<ckernel::MathFidelity::HiFi3>(CB_X, CB_DEC, x_base + k, 160 + k, 0, 1, 1, 160);
                }
                tile_regs_commit();

                tile_regs_wait();
                pack_tile<true>(0, CB_G, 0);
                tile_regs_release();
                cb_push_back(CB_G, 1);

                tile_regs_wait();
                pack_tile<true>(0, CB_U, 0);
                tile_regs_release();
                cb_push_back(CB_U, 1);

                run_swiglu(w_bits);
            } else {
                // Handshake CB_H_OUT so all 54 workers' BRISC advance in lockstep without running 320 w1/w3 matvecs
                cb_reserve_back(CB_H_OUT, 1);
                cb_push_back(CB_H_OUT, 1);
            }

            // 4. On tok == 0, overlap K2 decode of active w2 experts into CB_DEC_W2 with BRISC's tok=0 h broadcast!
            if (tok == 0u && w2_cnt > 0u) {
                st_w2.stage_pos = cur_stage_pos;
                mx::decode_unit<CB_STAGE, CB_DEC_W2>(st_w2, w2_cnt, 4);
                cb_wait_front(CB_DEC_W2, w2_cnt);
                cb_pop_front(CB_SC_W2, w2_cnt);
                cur_stage_pos = st_w2.stage_pos;
            }

            // 5. Wait for tok's active broadcast h tiles in CB_H_BCAST and evaluate w2 ONLY on the m_act active experts
            cb_wait_front(CB_H_BCAST, 64);
            cb_reserve_back(CB_W2_PART, 18);
            reconfig_full_operand<SrcOrder::Reverse>(CB_H_BCAST, CB_DEC_W2);
            mx::mm_init<ckernel::MathFidelity::HiFi3>(CB_H_BCAST, CB_DEC_W2, 1, 1, 1, 1);
            pack_reconfig_data_format<true>(CB_W2_PART);
            for (uint32_t idx = 0; idx < m_act; ++idx) {
                const uint32_t e_pick = act_e[idx];
                const uint32_t e_base = e_pick * w2_tiles;
                tile_regs_acquire();
                for (uint32_t j = 0; j < nn; ++j) {
                    const uint32_t base = e_base + j * 9;
                    for (uint32_t k = 0; k < 9; ++k) {
                        mx::mm_block<ckernel::MathFidelity::HiFi3>(CB_H_BCAST, CB_DEC_W2, e_pick * 9 + k, base + k, j, 1, 1, 1);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < nn; ++j) {
                    pack_tile<true>(j, CB_W2_PART, idx * 3 + j);
                }
                tile_regs_release();
            }
            cb_pop_front(CB_H_BCAST, 64);
            cb_push_back(CB_W2_PART, 18);

            // 6. Reduce active terms in ascending expert order into CB_SH_IN (intermediate group) or CB_Y_OUT (final group)
            reduce_experts_w2_v6_sparse(nn, acc_prev, m_act, cb_out);
        }

        if (own_active) {
            cb_pop_front(CB_DEC, 320);
        }
        if (w2_cnt > 0u) {
            cb_pop_front(CB_DEC_W2, w2_cnt);
        }
    }

    cb_pop_front(CB_X, NP_X_ALL);
    ckernel::tensix_sync();

#if defined(UCK_CHLKC_UNPACK)
    sync[W_DONE_TR0] = DONE_MAGIC;
#elif defined(UCK_CHLKC_MATH)
    sync[W_DONE_TR1] = DONE_MAGIC;
#elif defined(UCK_CHLKC_PACK)
    sync[W_DONE_TR2] = DONE_MAGIC;
#endif
}

#else  // ======================================== data movement (BRISC / NCRISC) ========================================
#include "api/dataflow/dataflow_api.h"

using namespace mx_exp_v6;

namespace {

inline uint64_t xy_noc(uint32_t xy, uint32_t addr) {
    return get_noc_addr(xy & 0xFFFFu, xy >> 16, addr);
}

#if defined(COMPILE_FOR_NCRISC)
struct RunEntry {
    uint64_t page_noc;
    uint16_t s0;
    uint16_t cnt;
    uint32_t pad;
};

inline void stream_mx_phase(const RunEntry* runs, uint32_t n_runs, uint32_t total_tiles,
                            uint32_t cb_sc, uint32_t st_base, uint32_t st_limit,
                            uint32_t& wr_shadow) {
    constexpr uint32_t EXP_BYTES = 64, NIB_BYTES = 512, SCALE_BYTES = 32, PAGE_NIBS = 4096;
    constexpr uint32_t NB = 4, BLK = 8;

    cb_reserve_back(cb_sc, total_tiles);
    uint32_t sw = get_write_ptr(cb_sc);

    uint32_t f_tiles[NB];
    uint32_t head = 0, tail = 0, inflight = 0;
    uint32_t r_idx = 0, r_off = 0;

    while (r_idx < n_runs || head != tail) {
        if (r_idx < n_runs && (head - tail) < NB) {
            const uint32_t room = (st_limit - wr_shadow) / PG_STAGE;
            const uint32_t cap = BLK < room ? BLK : room;

            uint32_t tr_idx = r_idx, tr_off = r_off, cur_tiles = 0;
            while (tr_idx < n_runs && cur_tiles < cap) {
                const uint32_t rem = runs[tr_idx].cnt - tr_off;
                const uint32_t take = (rem < (cap - cur_tiles)) ? rem : (cap - cur_tiles);
                cur_tiles += take;
                tr_off += take;
                if (tr_off == runs[tr_idx].cnt) {
                    tr_idx += 1;
                    tr_off = 0;
                }
            }

            cb_reserve_back(CB_STAGE, inflight + cur_tiles);
            const uint32_t trid = (head & 3u) + 1u;
            noc_async_read_set_trid(trid);
            while (r_idx < tr_idx || (r_idx == tr_idx && r_off < tr_off)) {
                const uint32_t cnt = runs[r_idx].cnt;
                const uint32_t end_off = (r_idx == tr_idx) ? tr_off : cnt;
                const uint32_t n = end_off - r_off;
                const uint64_t p_noc = runs[r_idx].page_noc;
                const uint32_t s0 = runs[r_idx].s0 + r_off;
                if (runs[r_idx].pad == 0u) {
                    noc_async_read(p_noc + (PAGE_NIBS + SCALE_BYTES * s0), sw, SCALE_BYTES * n);
                    for (uint32_t j = 0; j < n; ++j) {
                        noc_async_read(p_noc + NIB_BYTES * (s0 + j), wr_shadow + j * PG_STAGE + EXP_BYTES, NIB_BYTES);
                    }
                }
                sw += SCALE_BYTES * n;
                wr_shadow += n * PG_STAGE;
                r_off = end_off;
                if (r_off == cnt) {
                    r_idx += 1;
                    r_off = 0;
                }
            }
            if (wr_shadow == st_limit) {
                wr_shadow = st_base;
            }
            f_tiles[head & 3u] = cur_tiles;
            inflight += cur_tiles;
            head += 1;
            continue;
        }

        const uint32_t i = tail & 3u;
        noc_async_read_barrier_with_trid(i + 1u);
        cb_push_back(CB_STAGE, f_tiles[i]);
        inflight -= f_tiles[i];
        tail += 1;
    }
    cb_push_back(cb_sc, total_tiles);
}
#endif

}  // namespace

#if defined(COMPILE_FOR_NCRISC)
void kernel_main() {
    constexpr auto x_args = TensorAccessorArgs<0>();

    const uint32_t w_idx     = get_arg_val<uint32_t>(RT_W_IDX);
    const uint32_t arena     = get_arg_val<uint32_t>(RT_ARENA);
    const uint32_t x_addr    = get_arg_val<uint32_t>(RT_X_ADDR);
    const uint32_t sync_addr = get_arg_val<uint32_t>(RT_DUMP_ADDR);
    const uint32_t deadman   = get_arg_val<uint32_t>(RT_DEADMAN);
    const auto x_tiles       = TensorAccessor(x_args, x_addr);

    const volatile uint32_t tt_l1_ptr* ctrl =
        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_arg_val<uint32_t>(RT_MX_ADDR));
    const volatile uint32_t tt_l1_ptr* sched =
        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_arg_val<uint32_t>(RT_SH_ADDR));
    volatile uint32_t tt_l1_ptr* sync =
        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(sync_addr);

    const uint32_t nn       = sched[3];
    const uint32_t n_groups = ctrl[0];
    const uint32_t w2_tiles = 9 * nn;
    const uint32_t w2_total = 6 * w2_tiles;

    // 1. Pre-fill CB_STAGE exponent headers to 0x80
    const uint32_t st_base  = get_write_ptr(CB_STAGE);
    const uint32_t st_limit = get_local_cb_interface(CB_STAGE).fifo_limit;
    for (uint32_t p = 0; p < NP_STAGE; ++p) {
        volatile uint32_t tt_l1_ptr* e =
            reinterpret_cast<volatile uint32_t tt_l1_ptr*>(st_base + p * PG_STAGE);
        for (uint32_t w = 0; w < 16; ++w) {
            e[w] = 0x80808080u;
        }
    }

    // 2. Coalesced distributed DRAM read + L1 multicast of all 6 tokens' activations into CB_X ONCE per layer:
    //    worker w_idx reads <= 3 tiles (6 x 192 B DRAM reads) and multicasts 6 x 192 B blocks across the 54 workers.
    cb_reserve_back(CB_X, NP_X_ALL);
    const uint32_t kt0 = w_idx * 3u;
    const uint32_t kt1 = (kt0 + 3u <= NP_X_ONE) ? (kt0 + 3u) : NP_X_ONE;
    const uint32_t cnt = kt1 - kt0;
    const uint32_t raw_l1  = arena + OFF_SCHED + 4096u;
    const uint32_t pack_l1 = raw_l1 + 1152u;

    for (uint32_t dk = 0; dk < cnt; ++dk) {
        const uint32_t kt = kt0 + dk;
        noc_async_read(x_tiles.get_noc_addr(kt, 0),   raw_l1 + dk * 384u,        192u);
        noc_async_read(x_tiles.get_noc_addr(kt, 512), raw_l1 + dk * 384u + 192u, 192u);
    }
    noc_async_read_barrier();

    for (uint32_t tok = 0; tok < N_TOK; ++tok) {
        for (uint32_t dk = 0; dk < cnt; ++dk) {
            const volatile uint32_t tt_l1_ptr* s0 =
                reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(raw_l1 + dk * 384u + tok * 32u);
            const volatile uint32_t tt_l1_ptr* s1 = s0 + 48u;
            volatile uint32_t tt_l1_ptr* d =
                reinterpret_cast<volatile uint32_t tt_l1_ptr*>(pack_l1 + (tok * cnt + dk) * PG_X);
            for (uint32_t u = 0; u < 8u; ++u) d[u]      = s0[u];
            for (uint32_t u = 0; u < 8u; ++u) d[8u + u] = s1[u];
        }
    }

    const uint32_t bcast_len = cnt * PG_X;
    for (uint32_t tok = 0; tok < N_TOK; ++tok) {
        const uint32_t src_p = pack_l1 + tok * bcast_len;
        const uint32_t dst_p = arena + OFF_X + (tok * NP_X_ONE + kt0) * PG_X;
        for (uint32_t w = 0; w < N_WORKERS; ++w) {
            const uint32_t xy = get_arg_val<uint32_t>(RT_XY0 + w);
            noc_async_write(src_p, xy_noc(xy, dst_p), bcast_len);
        }
    }
    noc_async_writes_flushed();

    const uint32_t x_slot = sync[W_X_GEN] & 3u;
    sync[W_X_GEN] = x_slot + 1u;
    const uint32_t x_sem_off = sync_addr + 4u * (W_X_RING + x_slot);
    for (uint32_t w = 0; w < N_WORKERS; ++w) {
        const uint32_t xy = get_arg_val<uint32_t>(RT_XY0 + w);
        noc_semaphore_inc(xy_noc(xy, x_sem_off), 1);
    }
    const uint32_t x_t0 = read_wall_clock_lo();
    while (static_cast<int32_t>(sync[W_X_RING + x_slot] - N_WORKERS) < 0) {
        invalidate_l1_cache();
        if (read_wall_clock_lo() - x_t0 > deadman) {
            sync[W_DIAG + 1] = 0x100u | x_slot;
            sync[W_DIAG + 3] = sync[W_X_RING + x_slot];
            sync[W_DIAG] = 0xDEAD0041u;
            break;
        }
    }
    sync[W_X_RING + ((x_slot + 2u) & 3u)] = 0u;
    noc_async_atomic_barrier();
    cb_push_back(CB_X, NP_X_ALL);

    // 3. Stream w13 and w2 MXFP4 weights across all n_groups continuously (group gi+1 overlaps behind TRISC's gi compute!)
    RunEntry* runs_w13 = reinterpret_cast<RunEntry*>(arena + OFF_SCHED);
    RunEntry* runs_w2  = reinterpret_cast<RunEntry*>(arena + OFF_SCHED + 2048u);
    const volatile uint32_t tt_l1_ptr* w13_tab = sched + 16;
    const volatile uint32_t tt_l1_ptr* w2_tab  = sched + 80;
    const uint32_t k_pick = sched[0];

    uint32_t wr_shadow = st_base;
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    for (uint32_t gi = 0; gi < n_groups; ++gi) {
        const volatile uint32_t tt_l1_ptr* g_ctrl = ctrl + 4u + gi * CTRL_GRP_STRIDE;
        const uint32_t group_mask = calc_group_mask(g_ctrl);
        const bool own_active = (group_mask & (1u << k_pick)) != 0u;
        const uint32_t m_w2 = calc_group_w2_slots(group_mask, gi, n_groups);
        const uint32_t w2_cnt = w2_total;
        if (own_active) {
            const uint32_t own_addr = g_ctrl[k_pick];
            uint32_t n_runs_w13 = 0;
            for (uint32_t u = 0; u < 8; ++u) {
                const volatile uint32_t tt_l1_ptr* rec = w13_tab + u * STRIDE_W13;
                const uint32_t nr = rec[0];
                for (uint32_t r = 0; r < nr; ++r) {
                    const uint32_t run = rec[1 + r];
                    runs_w13[n_runs_w13++] = RunEntry{
                        get_noc_addr_from_bank_id<true>((run >> 8) % 12u, own_addr + ((run >> 8) / 12u) * 4352u),
                        static_cast<uint16_t>((run >> 4) & 7u),
                        static_cast<uint16_t>(run & 15u),
                        0u
                    };
                }
            }
            stream_mx_phase(runs_w13, n_runs_w13, 320, CB_SC, st_base, st_limit, wr_shadow);
        }
        if (w2_cnt > 0u) {
            uint32_t n_runs_w2 = 0;
            for (uint32_t e_pick = 0; e_pick < 6; ++e_pick) {
                const uint32_t e_addr = g_ctrl[e_pick];
                const uint32_t skip = (e_pick >= m_w2) ? 1u : 0u;   // never-used tail slot: stage stays stale, no DRAM read
                const volatile uint32_t tt_l1_ptr* rec = w2_tab + e_pick * STRIDE_W2;
                const uint32_t nr = rec[0];
                for (uint32_t r = 0; r < nr; ++r) {
                    const uint32_t run = rec[1 + r];
                    runs_w2[n_runs_w2++] = RunEntry{
                        get_noc_addr_from_bank_id<true>((run >> 8) % 12u, e_addr + ((run >> 8) / 12u) * 4352u),
                        static_cast<uint16_t>((run >> 4) & 7u),
                        static_cast<uint16_t>(run & 15u),
                        skip
                    };
                }
            }
            stream_mx_phase(runs_w2, n_runs_w2, w2_cnt, CB_SC_W2, st_base, st_limit, wr_shadow);
        }
    }
    noc_async_read_set_trid(0);

    sync[W_DONE_NC] = DONE_MAGIC;
}

#elif defined(COMPILE_FOR_BRISC)
void kernel_main() {
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t arena     = get_arg_val<uint32_t>(RT_ARENA);
    const uint32_t y_addr    = get_arg_val<uint32_t>(RT_Y_ADDR);
    const uint32_t sync_addr = get_arg_val<uint32_t>(RT_DUMP_ADDR);
    const uint32_t deadman   = get_arg_val<uint32_t>(RT_DEADMAN);
    const auto y_tiles       = TensorAccessor(y_args, y_addr);

    const volatile uint32_t tt_l1_ptr* ctrl =
        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_arg_val<uint32_t>(RT_MX_ADDR));
    const volatile uint32_t tt_l1_ptr* sched =
        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_arg_val<uint32_t>(RT_SH_ADDR));
    volatile uint32_t tt_l1_ptr* sync =
        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(sync_addr);

    const uint32_t k_pick   = sched[0];
    const uint32_t j_pair   = sched[1];
    const uint32_t nn       = sched[3];
    const uint32_t n_groups = ctrl[0];
    const uint32_t h_slot   = k_pick * 9 + j_pair;

    uint32_t h_gen     = sync[W_H_GEN];
    uint32_t bcast_par = 0u;

    for (uint32_t gi = 0; gi < n_groups; ++gi) {
        const volatile uint32_t tt_l1_ptr* g_ctrl = ctrl + 4u + gi * CTRL_GRP_STRIDE;
        const uint32_t is_last = (gi + 1u == n_groups) ? 1u : 0u;
        for (uint32_t tok = 0; tok < N_TOK; ++tok) {
            const uint32_t active_mask = calc_active_mask(g_ctrl, tok);
            if (active_mask != 0u) {
                cb_wait_front(CB_H_OUT, 1);
                if (active_mask & (1u << k_pick)) {
                    const uint32_t hrd = get_read_ptr(CB_H_OUT);
                    // Broadcast 64 B h tile ONLY from active workers to double-buffered OFF_H_BCAST
                    const uint32_t h_dst = arena + OFF_H_BCAST + (bcast_par * 64u + h_slot) * PG_H_BCAST;
                    for (uint32_t w = 0; w < N_WORKERS; ++w) {
                        const uint32_t xy = get_arg_val<uint32_t>(RT_XY0 + w);
                        noc_async_write(hrd, xy_noc(xy, h_dst), PG_H_BCAST);
                    }
                    noc_async_writes_flushed();
                }
                bcast_par ^= 1u;

                const uint32_t h_ring = h_gen % 6u;
                h_gen += 1u;
                const uint32_t sem_off = sync_addr + 4u * (W_H_RING + h_ring);
                for (uint32_t w = 0; w < N_WORKERS; ++w) {
                    const uint32_t xy = get_arg_val<uint32_t>(RT_XY0 + w);
                    noc_semaphore_inc(xy_noc(xy, sem_off), 1);
                }

                const uint32_t h_t0 = read_wall_clock_lo();
                while (static_cast<int32_t>(sync[W_H_RING + h_ring] - N_WORKERS) < 0) {
                    invalidate_l1_cache();
                    if (read_wall_clock_lo() - h_t0 > deadman) {
                        sync[W_DIAG + 1] = (gi << 8) | tok;
                        sync[W_DIAG + 3] = sync[W_H_RING + h_ring];
                        sync[W_DIAG] = 0xDEAD0040u;
                        break;
                    }
                }
                // Reset counter 3 steps away (separated by 3 global barriers from all readers & writers)
                sync[W_H_RING + ((h_ring + 3u) % 6u)] = 0u;

                cb_reserve_back(CB_H_BCAST, 64);
                cb_push_back(CB_H_BCAST, 64);
                noc_async_atomic_barrier();
                cb_pop_front(CB_H_OUT, 1);
            }

            if (is_last) {
                // Stream tok's final reduced fp32 output tiles directly into packed v_moe_fold32 ([1, 1, 32, 1024] fp32 TILE)
                cb_wait_front(CB_Y_OUT, 4);
                const uint32_t yrd = get_read_ptr(CB_Y_OUT);
                for (uint32_t j = 0; j < nn; ++j) {
                    const uint32_t out_n  = sched[5 + j];
                    const uint32_t cid    = out_n / 5u;
                    const uint32_t rd     = (out_n % 5u) * 6u + tok;
                    const uint32_t off_f0 = (rd < 16u) ? (rd * 64u) : (2048u + (rd - 16u) * 64u);
                    noc_async_write(yrd + j * PG_Y_OUT, y_tiles.get_noc_addr(cid, off_f0), 64u);
                    noc_async_write(yrd + j * PG_Y_OUT + 64u, y_tiles.get_noc_addr(cid, off_f0 + 1024u), 64u);
                }
                cb_pop_front(CB_Y_OUT, 4);
            }
        }
    }
    sync[W_H_GEN] = h_gen;
    noc_async_write_barrier();
    sync[W_DONE_BR] = DONE_MAGIC;
}
#endif
#endif
