// mk41 k02_matvec_sim: role W (weight streamer + M=1 matvec), one source for BRISC, NCRISC and the 3 TRISCs.
//
// CB layout (c04 plan role W, bound into the lockstep ARENA at the planner offsets, mk41_plan.h mk41::w):
//   CB 0  act_in   bf16 [1x32] x 256 pages   activations as landed (x, or the mHC X[:,D_c] slice), pushed by BRISC
//   CB 2  act2     bf16 [1x32] x 256         x_lo tiles of the K-slice (split-row / mHC units), BRISC -> TRISC
//   CB 3  res_ring bf16 32x32 x 320 (640 KiB) resident stream ring, NCRISC -> TRISC (FP8 image / bf16 / Fh,Fl pairs)
//   CB 11 part_out fp32 [1x32] x 92          fp32 K-slice partials, TRISC -> BRISC (dense-row sends)
//   CB 14 ctrl     u32  [1x32] x 8           control records, BRISC -> TRISC (read_tile_value on all 3 TRISCs)
// Arena words: counters (mv_common.hpp CNT_*), diag (BRISC +0, NCRISC +16), unit_plan = the CtrlList,
//   cbcfg = CB reconfig tables, common_ctl = activation epochs (written by the activation producer).
// Runtime args (16, mv_common.hpp RT_*): arena, -, -, flags, maxit, slice index, partner NoC xy (ring token), bank
//   stream base (bank-local byte address), deadman lo/hi (cycles), CtrlList address, bank id, member (0 reader /
//   1 partner), NoC VC, -, -.
// NoCs (c04 w_pairs): the reader streams on NOC0; a partner whose plan entry says partner_noc = 1 runs its NCRISC on
//   NOC1 and its BRISC on NOC0 (the host builds the two variants from this file; nothing here assumes a NoC index).
// Per record (mv_common.hpp): OP_ACT (BRISC waits the activation epoch, pushes the landed act_in pages; TRISC waits for
//   them), OP_MV_STD / OP_MV_SPLIT / OP_MV_MHC (NCRISC: ring-token wait, stream the unit, pass the token; TRISC: the
//   unit; BRISC: x_lo tiles for SPLIT/MHC, then the dense-row partial sends), OP_ACT_END (TRISC pops act_in).
#include <cstdint>
#include "mv_common.hpp"
#include "../../engine/plan/mk41_plan.h"
#if defined(COMPILE_FOR_TRISC)
#include "mv_ops.hpp"
#else
#include "mv_dm.hpp"
#endif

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
                case OP_ACT:   // activations landed (producer epoch in common_ctl), then make them visible to the TRISCs
                    wait_ge(c, c.arena + R_::OFF_common_ctl + 4 * rec[W_EPOCH_WORD], rec[W_EPOCH], 0x01);
                    cb_reserve_back(R_::CB_act_in, rec[CR_N]);
                    cb_push_back(R_::CB_act_in, rec[CR_N]);
                    break;
                case OP_MV_SPLIT:
                case OP_MV_MHC:
                    split_lo(c.arena + R_::OFF_act_in, rec[CR_A], rec[CR_K], R_::CB_act2);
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
            if (op < OP_MV_STD || op > OP_MV_MHC) {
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
