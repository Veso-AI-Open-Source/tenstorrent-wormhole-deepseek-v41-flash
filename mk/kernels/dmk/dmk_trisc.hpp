// mk41 DMK: TRISC control loop (all roles). Stage k01_census_sim.
//
// The three TRISCs of a core run THIS loop over the control CB (plan CB 14). Every word they branch or loop on comes
// through read_tile_value (cops.hpp ctrl_word): UNPACK reads it from L1 and mailboxes it to MATH and PACK, so the
// threads stay in lock step on data-dependent bounds (WT A21, DESIGN 4.7). Records:
//   OP_STOP      -> leave the loop (every thread)
//   OP_RECONFIG  -> CB reconfig to table k of the role's cbcfg region (vendor/b1 epoch-word barrier; MATH no-op)
//   other        -> role dispatch(op, n, k, a, b); the record is popped only after the op (ops may read more words)
// At exit each TRISC writes its own progress words (single writer): counters[CNT_OPS_TRx] = records processed,
// counters[CNT_PROG_TRx] = DONE_MAGIC.
#pragma once
#include "cops.hpp"
#include "../vendor/b1/kernel_utils.hpp"

namespace dmk {

template <uint32_t OFF_COUNTERS, uint32_t OFF_CBCFG, typename Dispatch>
inline void trisc_main(Dispatch&& dispatch) {
    const uint32_t arena = get_arg_val<uint32_t>(RT_ARENA);
    volatile uint32_t tt_l1_ptr* cnt = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(arena + OFF_COUNTERS);
#if defined(TRISC_PACK) || defined(TRISC_UNPACK)
    mx_sc_rd_ptr = 0;
#endif
    mx_in_pos = 0;
    mx_out_pos = 0;
    mx_w_rd_pos = 0;
    uint32_t epoch = 0;
    uint32_t nrec = 0;
    for (;;) {
        cb_wait_front(CB_CTRL, 1);
        const uint32_t op = ctrl_word(CR_OP);
        if (op == OP_STOP) {
            cb_pop_front(CB_CTRL, 1);
            break;
        }
        const uint32_t n = ctrl_word(CR_N);
        const uint32_t k = ctrl_word(CR_K);
        if (op == OP_RECONFIG) {
            cb_pop_front(CB_CTRL, 1);   // the ctrl CB is reset by the reconfig: release the record first
            ++epoch;
            unified_kernels::reconfig_cb_interfaces(
                reinterpret_cast<uint32_t tt_l1_ptr*>(arena + OFF_CBCFG + k * CBCFG_BYTES), cnt + CNT_SYNC, epoch);
#if defined(TRISC_PACK) || defined(TRISC_UNPACK)
            mx_sc_rd_ptr = 0;
#endif
            mx_in_pos = 0;
            mx_out_pos = 0;
            mx_w_rd_pos = 0;
        } else {
            const uint32_t a = ctrl_word(CR_A);
            const uint32_t b = ctrl_word(CR_B);
            dispatch(op, n, k, a, b);
            cb_pop_front(CB_CTRL, 1);
        }
        ++nrec;
    }
#if defined(UCK_CHLKC_UNPACK)
    cnt[CNT_OPS_TR0] = nrec;
    cnt[CNT_PROG_TR0] = DONE_MAGIC;
#elif defined(UCK_CHLKC_MATH)
    cnt[CNT_OPS_TR1] = nrec;
    cnt[CNT_PROG_TR1] = DONE_MAGIC;
#elif defined(UCK_CHLKC_PACK)
    cnt[CNT_OPS_TR2] = nrec;
    cnt[CNT_PROG_TR2] = DONE_MAGIC;
#endif
}

}  // namespace dmk
