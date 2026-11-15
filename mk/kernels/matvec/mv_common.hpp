// mk41 k02_matvec_sim: W-core streamer + M=1 matvec units + fixed-order SFPU gang reduce -- shared protocol.
//
// LINEAGE: the DMK role-binary skeleton of stage k01_census_sim (mk/kernels/dmk at commit 780d691: control-CB protocol,
// 16-word runtime-arg block, counters/diag words, CB reconfig phase groups, bounded DM waits). The pieces k02 needs are
// VENDORED here (mv_dm.hpp / mv_ops.hpp) instead of included: six k-stages edit mk/kernels/dmk in parallel (T109), and a
// gated build must not change under a concurrent edit. Integration into dmk_main.hpp's W / A roles is e01's job: the
// op codes, record words and arena offsets below are the contract (mk/engine/plan/k02_matvec_contract.json).
//
// ROLES (c04 plan cells; DESIGN 4.2):
//   W   (24 = 12 banks x {reader, partner}): NCRISC streams this core's units of its bank's resident stream into res_ring
//       (bank-local, trid-pipelined, 2-core ring token per bank); TRISC runs the M=1 matvec unit (whole K-slice in
//       fp32 Dst, [1x32] activation tiles); BRISC is the controller (pushes the control records), lands the activation
//       pages, builds the x_lo split tiles, and ships the fp32 partials as ROWS of the reducers' dense landing tiles.
//   RED (A cells, gang-reduce duty): BRISC waits for every partial row (one free-running arrival counter), pushes the S
//       dense landing tiles; TRISC sums them in K-slice order 0..S-1 on the SFPU (fp32); BRISC copies the result tile out.
// UNITS (TRISC op, fp32 Dst everywhere, P2):
//   OP_MV_STD   y = x . W        x bf16 [1x32] tiles (act_in), W = bf16 FP8-image tiles, HiFi3 (exact products, 6.3)
//   OP_MV_SPLIT y = x . W + x_lo . W   bf16-origin W, HiFi2: SrcB reads only x's top 1+6 bits at HiFi2 (= x_hi, A02),
//               the dropped LSB is x_lo (BRISC-built bf16 tiles in act2); two Dst tiles, one SFPU fp32 add
//   OP_MV_MHC   y = (x.Fh + x_lo.Fh) + (x.Fl + x_lo.Fl)   mHC fn fp32 = Fh + Fl (host-split bf16 tile PAIRS in the stream),
//               HiFi2, four Dst tiles, three SFPU fp32 adds in that order (rel 2^-17 representation of fn, 6.3)
// PARTIAL LANDING (k02 contract, "K-split partials to dense-tile rows"): the reducer of n-tiles [j0, j0+JR) owns S dense
//   fp32 tiles [RH x 32] (RH = 8 in the engine, 16/32 tested) at red_land; tile s = K-slice s, ROW (j - j0) = slice s's
//   [1x32] partial of n-tile j (two 64 B NoC writes: face-left row, face-right row). The SFPU sum then works on dense
//   tiles (DESIGN P5 / WT A50) and its order is the slice index, never the arrival order or a core coordinate (6.5).
#pragma once
#include <cstdint>

namespace mv {

// ---- op codes (CtrlRecord word 0): DENSE (T103: a sparse switch costs TRISC local-memory .rodata) ----
enum Op : uint32_t {
    OP_NOP = 0, OP_STOP = 1, OP_RECONFIG = 2,
    OP_MV_STD = 3, OP_MV_SPLIT = 4, OP_MV_MHC = 5,
    OP_ACT = 6, OP_ACT_END = 7, OP_REDUCE = 8,
};

// ---- CtrlRecord: one 128 B page of the control CB (32 u32). Words 0..5 reach all 3 TRISCs (read_tile_value). ----
constexpr uint32_t CR_OP = 0, CR_N = 1, CR_K = 2, CR_A = 3, CR_B = 4, CR_FLAGS = 5;
constexpr uint32_t CR_WORDS = 32, CR_BYTES = 128;
// W unit records (OP_MV_*):  N = J n-tiles, K = nk K-tiles of the slice, A = first act_in tile of the slice, B = bct
//   [20] act epoch target   [21] act epoch word (common_ctl u32 index)   [22] landing arena offset on the reducers
//   [23] slice index s      [24] RH | JR << 8 | nred << 16               [25] reducer arrival-counter arena offset
//   [26..29] reducer NoC xy (two per word: x | y << 8 in each 16-bit half), reducer r owns n-tiles [r*JR, r*JR+JR)
//   [30] unit stream byte offset (from the bank stream base RT_DRAM)     [31] ring-token wait target | PASS << 31
constexpr uint32_t W_EPOCH = 20, W_EPOCH_WORD = 21, W_LAND = 22, W_SLICE = 23, W_GEOM = 24, W_RCNT = 25, W_RXY = 26,
                   W_SOFF = 30, W_TOK = 31;
constexpr uint32_t TOK_PASS = 0x80000000u;
// OP_ACT: N = act_in tiles landed (x), [20]/[21] epoch target / word.   OP_ACT_END: N = the same count (TRISC pops).
// RED record (OP_REDUCE): N = S slices (dense landing tiles), A = 1 if the out CB is bf16 (else fp32)
//   [20] cumulative arrival target (partial rows)  [21] arrival-counter arena offset  [22] result arena offset
//   [23] result bytes   [24] done-epoch counter index (BRISC writes the record ordinal + 1 after the copy)
constexpr uint32_t R_TARGET = 20, R_CNT = 21, R_RES = 22, R_RES_BYTES = 23, R_DONE = 24;

// ---- runtime args (fixed count on every RISC, T086): dmk_common.hpp RT_* + k02 role words ----
constexpr uint32_t RT_ARENA = 0, RT_READY = 1, RT_D2H = 2, RT_FLAGS = 3, RT_MAXIT = 4, RT_INDEX = 5, RT_PEER = 6,
                   RT_DRAM = 7, RT_DEADMAN_LO = 8, RT_DEADMAN_HI = 9, RT_LIST = 10, RT_BANK = 11, RT_MEMBER = 12,
                   RT_VC = 13, RT_SPARE0 = 14, RT_SPARE1 = 15;
constexpr uint32_t RT_COUNT = 16;
constexpr uint32_t FLAG_VERIFY = 16;   // NCRISC checksums every streamed unit (sim / X1; off for speed runs)

// ---- counters region (u32 index), dmk_common.hpp layout + k02 words ----
constexpr uint32_t CNT_SYNC = 0;      // 5 words: vendor/b1 reconfig sync block
constexpr uint32_t CNT_PROG_BR = 8, CNT_PROG_NC = 9, CNT_PROG_TR0 = 10, CNT_PROG_TR1 = 11, CNT_PROG_TR2 = 12;
constexpr uint32_t CNT_TERM = 16;
constexpr uint32_t CNT_OPS_BR = 20, CNT_OPS_NC = 21, CNT_OPS_TR0 = 22, CNT_OPS_TR1 = 23, CNT_OPS_TR2 = 24;
constexpr uint32_t CNT_DEADMAN = 27;  // count of bounded waits that gave up (any RISC of the core adds its own word)
constexpr uint32_t CNT_FAIL_BR = 28, CNT_FAIL_NC = 29;   // per-RISC give-up counts (single writer each)
constexpr uint32_t CNT_T0_BR = 30, CNT_T1_BR = 31;        // BRISC wall clock (low 32 bits) at list start / end
constexpr uint32_t CNT_T0_NC = 32, CNT_T1_NC = 33;
constexpr uint32_t CNT_PADS_NC = 34;  // W NCRISC: ring pad pages pushed (chunk rule, mv_dm.hpp stream_unit)
constexpr uint32_t CNT_PADS_TR0 = 35; // W TRISC0 (UNPACK): ring pad pages popped (mv_ops.hpp ring_align)
constexpr uint32_t CNT_TOKEN = 40;    // W: ring-token word (the PARTNER increments it); RED: partial-row arrival counter
constexpr uint32_t CNT_TOK_SEEN = 41; // W NCRISC: token value seen when its last unit started
constexpr uint32_t CNT_UNITS = 42;    // W NCRISC: units streamed      RED BRISC: reduces done
constexpr uint32_t CNT_TILES = 43;    // W NCRISC: tiles streamed      RED BRISC: arrivals seen at the last reduce
constexpr uint32_t CNT_CSUM = 44;     // W NCRISC (FLAG_VERIFY): per unit u: [44 + 2u] sum, [45 + 2u] Fletcher sum
constexpr uint32_t CSUM_MAX_UNITS = 10;
constexpr uint32_t DONE_MAGIC = 0x444F4E45u;   // 'DONE'
constexpr uint32_t CBCFG_BYTES = 576;          // sizeof(mk41::CbCfgTable)
constexpr uint32_t CL_N = 0, CL_LAYERS = 1, CL_HDR_BYTES = 16;   // CtrlList header in unit_plan

// ---- CB ids ----
// W (c04 plan role W): act_in 0, act2 2, res_ring 3, part_out 11, ctrl 14 (mk41_plan.h).
// RED (A cells): ctrl 14 (plan), landing view 20 and result 21: dense [RH x 32] fp32 tiles over red_land / red_out
// (the c04 cb_table has no CB on red_land and a [1x32] CB 5 on red_out: k02 contract, see the contract JSON).
constexpr uint32_t CB_CTRL = 14;
constexpr uint32_t CB_RED_LAND = 20, CB_RED_OUT = 21;

}  // namespace mv
