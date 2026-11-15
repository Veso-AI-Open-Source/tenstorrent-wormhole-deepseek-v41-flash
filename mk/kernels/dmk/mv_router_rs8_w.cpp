// SPDX-License-Identifier: Apache-2.0
// W-role kernel for real_slice_router.py supporting OP_MV_RS8 (residue-8 split-HiFi2) alongside k02/k03 ops.
#include <cstdint>
#include "../matvec/mv_common.hpp"
#include "../../engine/plan/mk41_plan.h"
#if defined(COMPILE_FOR_TRISC)
#include "../matvec/mv_ops.hpp"
#else
#include "../matvec/mv_dm.hpp"
#endif
#include "rs8_mv.hpp"

namespace R_ = mk41::w;

#if defined(COMPILE_FOR_TRISC)
void kernel_main() {
    using namespace mv;
    compute_kernel_hw_startup<SrcOrder::Reverse>(R_::CB_act_in, R_::CB_res_ring, R_::CB_part_out);
    trisc_main<R_::OFF_counters, R_::OFF_cbcfg>([&](uint32_t op, uint32_t n, uint32_t k, uint32_t a, uint32_t b) {
        switch (op) {
            case OP_MV_STD:
                op_mv_std<MathFidelity::HiFi3, R_::CB_act_in, R_::CB_res_ring, R_::CB_part_out>(n, k, a, b);
                break;
            case OP_MV_SPLIT: op_mv_split<R_::CB_act_in, R_::CB_act2, R_::CB_res_ring, R_::CB_part_out>(n, k, a, b); break;
            case OP_MV_MHC: op_mv_mhc<R_::CB_act_in, R_::CB_act2, R_::CB_res_ring, R_::CB_part_out>(n, k, a); break;
            case dmk_rs8::OP_MV_RS8:
                dmk_rs8::op_mv_rs8_impl<MathFidelity, R_::CB_act2, R_::CB_res_ring, R_::CB_part_out>(
                    n, k, b,
                    [](uint32_t in0, uint32_t in1, uint32_t ct) { mm_init<MathFidelity::HiFi2>(in0, in1, ct); },
                    [](uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t idst, uint32_t ct) {
                        mm_block<MathFidelity::HiFi2>(in0, in1, i0, i1, idst, ct);
                    },
                    [](uint32_t cb, uint32_t cnt) { ring_align(cb, cnt); },
                    [](uint32_t cb_out, uint32_t cnt) { pack_n(cb_out, cnt); });
                break;
            case OP_ACT: cb_wait_front(R_::CB_act_in, n); break;
            case OP_ACT_END: cb_pop_front(R_::CB_act_in, n); break;
            default: break;
        }
    });
}
#elif defined(COMPILE_FOR_BRISC)
void kernel_main() {
    using namespace mv;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag, 0>();
    dm_main<true, CNT_PROG_BR, CNT_OPS_BR, CNT_FAIL_BR, CNT_T0_BR>(
        c, [&](DmCtx& c, const volatile uint32_t tt_l1_ptr* rec, uint32_t r) {
            switch (rec[CR_OP]) {
                case OP_ACT:
                    wait_ge(c, c.arena + R_::OFF_common_ctl + 4 * rec[W_EPOCH_WORD], rec[W_EPOCH], 0x01);
                    cb_reserve_back(R_::CB_act_in, rec[CR_N]);
                    cb_push_back(R_::CB_act_in, rec[CR_N]);
                    break;
                case OP_MV_SPLIT:
                case OP_MV_MHC:
                    split_lo(c.arena + R_::OFF_act_in, rec[CR_A], rec[CR_K], R_::CB_act2);
                    send_partials(c, rec, rec[CR_N], R_::CB_part_out);
                    break;
                case dmk_rs8::OP_MV_RS8:
                    dmk_rs8::split_rs8(c.arena + R_::OFF_act_in, rec[CR_A], rec[CR_K], rec[CR_N], rec[CR_B], R_::CB_act2);
                    send_partials(c, rec, rec[CR_N], R_::CB_part_out);
                    break;
                case OP_MV_STD: send_partials(c, rec, rec[CR_N], R_::CB_part_out); break;
                default: break;
            }
            (void)r;
        });
}
#else  // NCRISC
void kernel_main() {
    using namespace mv;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag, 1>();
    uint32_t unit = 0, tiles = 0, pads = 0;
    dm_main<false, CNT_PROG_NC, CNT_OPS_NC, CNT_FAIL_NC, CNT_T0_NC>(
        c, [&](DmCtx& c, const volatile uint32_t tt_l1_ptr* rec, uint32_t r) {
            const uint32_t op = rec[CR_OP];
            if ((op < OP_MV_STD || op > OP_MV_MHC) && op != dmk_rs8::OP_MV_RS8) {
                return;
            }
            const uint32_t npages = rec[CR_N] * rec[CR_K] * (op == OP_MV_MHC ? 2u : 1u);
            const uint32_t tok = rec[W_TOK];
            wait_ge(c, reinterpret_cast<uint32_t>(c.cnt + CNT_TOKEN), tok & ~TOK_PASS, 0x02);
            c.cnt[CNT_TOK_SEEN] = c.cnt[CNT_TOKEN];
#if MK_U2D == 2
            pads += stream_unit<3, 8>(c, rec, R_::CB_res_ring, unit);
#else
            pads += stream_unit<4, 32>(c, rec, R_::CB_res_ring, unit);
#endif
            if (tok & TOK_PASS) {
                token_pass(c);
            }
            ++unit;
            tiles += npages;
            c.cnt[CNT_UNITS] = unit;
            c.cnt[CNT_TILES] = tiles;
            c.cnt[CNT_PADS_NC] = pads;
            (void)r;
        });
    noc_async_atomic_barrier();
}
#endif
