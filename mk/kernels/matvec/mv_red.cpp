// mk41 k02_matvec_sim: gang reducer (A cells, DESIGN 4.2 'gang-reduce duty'), one source for BRISC, NCRISC, 3 TRISCs.
//
// CB layout (A arena; the planner's red_land / red_out regions, k02 CB ids, mk/engine/plan/k02_matvec_contract.json):
//   CB 20 land  fp32 [RH x 32] x S pages at red_land   dense landing: tile s = K-slice s, row j = slice s's partial of
//                                                       the reducer's j-th n-tile (written by the W BRISCs, NoC)
//   CB 21 out   fp32 or bf16 [RH x 32] x 1 page        the fixed-order sum (row j = n-tile j0 + j)
//   CB 14 ctrl  u32 [1x32] x 8                         control records, BRISC -> TRISC
// CB 20 is UnpackToDestFp32 (read only by unpack-to-dest copies: T101). RH is a property of the CB descriptors (the
// host's tile shape), so the TRISC binary follows it; nothing here depends on RH.
// Arena words: counters[CNT_TOKEN] = partial-row arrival counter (W BRISCs add the rows they sent, free-running),
//   counters[CNT_UNITS] = reduces done, counters[CNT_TILES] = arrivals seen when the last reduce started.
// OP_REDUCE: BRISC waits arrivals >= the cumulative target (bounded), pushes the S landing pages (the data is already
//   in place), waits the result tile and copies it to the record's result region; TRISC sums T0..T(S-1) in slice order.
#include <cstdint>
#include "mv_common.hpp"
#include "../../engine/plan/mk41_plan.h"
#if defined(COMPILE_FOR_TRISC)
#include "mv_ops.hpp"
#else
#include "mv_dm.hpp"
#endif

namespace R_ = mk41::a;

#if defined(COMPILE_FOR_TRISC)
void kernel_main() {
    using namespace mv;
    compute_kernel_hw_startup(CB_RED_LAND, CB_RED_OUT);
    trisc_main<R_::OFF_counters, R_::OFF_cbcfg>([&](uint32_t op, uint32_t n, uint32_t k, uint32_t a, uint32_t b) {
        if (op == OP_REDUCE) {
            op_reduce<CB_RED_LAND, CB_RED_OUT>(n);
        }
        (void)k;
        (void)a;
        (void)b;
    });
}
#elif defined(COMPILE_FOR_BRISC)
void kernel_main() {
    using namespace mv;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag, 0>();
    uint32_t done = 0;
    dm_main<true, CNT_PROG_BR, CNT_OPS_BR, CNT_FAIL_BR, CNT_T0_BR>(
        c, [&](DmCtx& c, const volatile uint32_t tt_l1_ptr* rec, uint32_t r) {
            if (rec[CR_OP] != OP_REDUCE) {
                return;
            }
            const uint32_t S = rec[CR_N];
            const uint32_t cnt_addr = c.arena + rec[R_CNT];
            wait_ge(c, cnt_addr, rec[R_TARGET], 0x20);
            c.cnt[CNT_TILES] = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(cnt_addr)[0];
            cb_reserve_back(CB_RED_LAND, S);
            cb_push_back(CB_RED_LAND, S);
            cb_wait_front(CB_RED_OUT, 1);
            const volatile uint32_t tt_l1_ptr* s =
                reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_read_ptr(CB_RED_OUT));
            volatile uint32_t tt_l1_ptr* d = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + rec[R_RES]);
            for (uint32_t i = 0; i < (rec[R_RES_BYTES] >> 2); ++i) {
                d[i] = s[i];
            }
            cb_pop_front(CB_RED_OUT, 1);
            ++done;
            c.cnt[CNT_UNITS] = done;
            if (rec[R_DONE]) {
                c.cnt[rec[R_DONE]] = done;
            }
            (void)r;
        });
}
#else  // NCRISC: participates in the CB reconfig phase groups only
void kernel_main() {
    using namespace mv;
    DmCtx c = dm_ctx<R_::OFF_counters, R_::OFF_cbcfg, R_::OFF_diag, 1>();
    dm_main<false, CNT_PROG_NC, CNT_OPS_NC, CNT_FAIL_NC, CNT_T0_NC>(
        c, [&](DmCtx& c, const volatile uint32_t tt_l1_ptr* rec, uint32_t r) {
            (void)c;
            (void)rec;
            (void)r;
        });
}
#endif
