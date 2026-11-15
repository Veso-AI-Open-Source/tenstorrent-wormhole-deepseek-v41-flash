// k01 census: DATA-DEPENDENT LOOP BOUNDS on all three TRISCs (DESIGN 4.7, WT A21; gate trisc_dynamic_bounds_ok) and
// the fp32-Dst smoke of our own matvec op (gate text: "fp32-dest smoke decides the sim build flavour").
//
// Built from the SAME DMK headers as every role binary: the BRISC controller and NCRISC run dmk::dm_main in SMOKE mode
// (self-feed: push the input pages the host pre-filled, drain the outputs), the TRISCs run dmk::trisc_main, whose op
// bounds come only from the control records through read_tile_value (UNPACK reads L1, mailboxes to MATH and PACK).
// The host writes different control lists into L1 between launches of the SAME binary and checks every output tile
// bit-exactly, that no extra tile was packed (poisoned tail), and that the three TRISCs processed the same records.
//
// ONE core. L1 test block = one HEIGHT_SHARDED u32 tensor (RT arg 0 = its base, used as the 'arena'):
//   0x0000 counters (dmk CNT_*)   0x0100 CB reconfig table 0 (576 B)   0x0340 diag   0x0400 CtrlList (<= 31 records)
// CBs (tensor-backed, host-filled): 0 in bf16 32x32 (16)  1 in fp32 32x32 (8, unpack-to-dest)  2 act bf16 1x32 (32)
//   3 weights bf16 32x32 (16)  14 ctrl (8)  16 out bf16 32x32 (16)  17 out fp32 32x32 (8)  18 out fp32 1x32 (16)
// Ops: OP_COPY (CB0 -> CB16), OP_ADD_SCALAR (CB1 + a -> CB17, fp32 SFPU via the u2d path), OP_MV_HIFI3
//   (CB2 [1x32] x CB3 -> CB18, fp32 Dst, K = k tiles whole in Dst, n output tiles), OP_RECONFIG, OP_STOP.
#include <cstdint>
#include "../dmk/dmk_common.hpp"
#if defined(COMPILE_FOR_TRISC)
#include "../dmk/dmk_trisc.hpp"
#else
#include "../dmk/dops.hpp"
#endif

namespace dynb {
constexpr uint32_t OFF_COUNTERS = 0x0000, OFF_CBCFG = 0x0100, OFF_DIAG = 0x0340;
constexpr uint32_t CB_IN = 0, CB_INF = 1, CB_ACT = 2, CB_W = 3, CB_OUT = 16, CB_OUTF = 17, CB_OUTMV = 18;
}  // namespace dynb

#if defined(COMPILE_FOR_TRISC)
void kernel_main() {
    using namespace dmk;
    compute_kernel_hw_startup<SrcOrder::Reverse>(dynb::CB_ACT, dynb::CB_W, dynb::CB_OUTMV);
    trisc_main<dynb::OFF_COUNTERS, dynb::OFF_CBCFG>([&](uint32_t op, uint32_t n, uint32_t k, uint32_t a, uint32_t b) {
        switch (op) {
            case OP_COPY: op_copy<dynb::CB_IN, dynb::CB_OUT>(n); break;
            case OP_ADD_SCALAR: op_add_scalar<dynb::CB_INF, dynb::CB_OUTF>(n, a); break;
            case OP_MV_HIFI3: op_mv<MathFidelity::HiFi3, dynb::CB_ACT, dynb::CB_W, dynb::CB_OUTMV, 1, 0>(k, n); break;
            default: break;
        }
        (void)b;
    });
}
#elif defined(COMPILE_FOR_BRISC)
void kernel_main() {
    using namespace dmk;
    DmCtx c = dm_ctx<dynb::OFF_COUNTERS, dynb::OFF_CBCFG, dynb::OFF_DIAG>();
    dm_main<true, CNT_PROG_BR, CNT_OPS_BR>(c, [](DmCtx&, const volatile uint32_t tt_l1_ptr*, uint32_t) {});
}
#else
void kernel_main() {
    using namespace dmk;
    DmCtx c = dm_ctx<dynb::OFF_COUNTERS, dynb::OFF_CBCFG, dynb::OFF_DIAG>();
    dm_main<false, CNT_PROG_NC, CNT_OPS_NC>(c, [](DmCtx&, const volatile uint32_t tt_l1_ptr*, uint32_t) {});
}
#endif
