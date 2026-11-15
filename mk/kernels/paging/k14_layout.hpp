// SPDX-License-Identifier: Apache-2.0
// mk41 k14 paging controller: per-core CONFIG BLOCK, ctrl words and NoC line formats (stage k14_paging_sim).
// The host runner (mk/kernels/paging/run_paging.py) parses every `constexpr uint32_t NAME = value` of this file, so this
// header is the single source of the layout. Protocol v1 records/READY: ../paging_proto.hpp. Policy tables: pc_policy.h.
//
// Every core of the k14 program runs one kernel with RT args [0] ctrl block, [1] cfg block (both L1, host-written
// before launch, same address on every core: one height-sharded allocator tensor, I5). The cfg block carries the
// role, the scalars and every region address of that core.
//
// NoC line formats (16 B, one write each, self-validating; staging lines are not reused before noc_async_writes_flushed):
//   S -> IO   ring record   128 B at io_ring + (wr & (ring_n - 1)) * 128, then the WR line {wr, ~wr, 0, 0} at io_ctl
//   IO -> S   RD line       {rd, ~rd, fwd_records, 0} at the S core's iord (credit; IO is the D2H socket's only sender)
//   S -> cons WO block      128 B (mk41_plan.h WorkOrderBlock layout) at cons_wo, then {seq, n, ~seq, WO_MAGIC} at cons_woline
//   S -> cons READY mask    {seq, mask, ~mask, seq ^ RDY_MAGIC} at cons_rdy (mask grows within one step)
//   cons -> S results       n x (a, b) at cland + c * CLAND_STRIDE + 16, then {seq, err, ~seq, CDONE_MAGIC} at cland + c*96
//   cons -> S exit          {CEXIT_MAGIC, reason, steps, err} at cexit + 16 c
//   S <-> S hash exchange   {epoch, hash, index, epoch ^ rotl(hash, 9) ^ index ^ key ^ HASH_SALT} at
//                           hland + ((epoch & 1) * ns + index) * 16 of EVERY S core (double-buffered by epoch parity)
#pragma once

#include <cstdint>

namespace k14 {

constexpr uint32_t CFG_MAGIC = 0x4B313443u;  // 'K14C'
constexpr uint32_t CFG_WORDS = 128;
constexpr uint32_t MAX_S = 8, MAX_CONS = 4;

// roles (CF_ROLE)
constexpr uint32_t ROLE_NONE = 0, ROLE_S_PRIMARY = 1, ROLE_S_REPLICA = 2, ROLE_IO = 3, ROLE_CONS = 4;

// ---- cfg words common to every role
constexpr uint32_t CF_MAGIC = 0, CF_ROLE = 1, CF_INDEX = 2, CF_DEADMAN_LO = 3, CF_DEADMAN_HI = 4, CF_KEY = 5,
                   CF_FLAGS = 6;
// ---- S role (primary / replica)
constexpr uint32_t CF_NS = 8, CF_NCONS = 9, CF_NL = 10, CF_NE = 11, CF_K = 12, CF_P = 13, CF_NSLOT = 14,
                   CF_TIMEOUT = 15, CF_TORN_MAX = 16, CF_HASH_EVERY = 17, CF_CHECK_EVERY = 18, CF_HASH0 = 19,
                   CF_ROUTE_SLOTS = 20, CF_ROUTE_WORDS = 21, CF_RING_N = 22, CF_IO_XY = 23, CF_IO_RING = 24,
                   CF_IO_CTL = 25, CF_IO_CTRL = 26, CF_CONS_WO = 27, CF_CONS_WOLINE = 28, CF_CONS_RDY = 29,
                   CF_CONS_CTRL = 30, CF_HLOG_N = 31;
constexpr uint32_t CF_S_XY0 = 32;     // MAX_S words: translated NoC (x << 16) | y of every S core, index order
constexpr uint32_t CF_CONS_XY0 = 40;  // MAX_CONS words
constexpr uint32_t CF_A_TOK = 48, CF_A_REC = 49, CF_A_LINE = 50, CF_A_RECTAB = 51, CF_A_POOL = 52, CF_A_DIR = 53,
                   CF_A_RSEQ = 54, CF_A_OUT = 55, CF_A_PEND = 56, CF_A_READY = 57, CF_A_H2D = 58, CF_A_ROUTE = 59,
                   CF_A_RBUF = 60, CF_A_HLAND = 61, CF_A_HLOG = 62, CF_A_CLAND = 63, CF_A_CEXIT = 64, CF_A_IORD = 65,
                   CF_A_WO = 66, CF_A_CANARY = 67, CF_N_CANARY = 68;
// ---- consumer role
constexpr uint32_t CF_C_SXY = 8, CF_C_SCLAND = 9, CF_C_SCEXIT = 10, CF_C_SLOTBUF = 11, CF_C_PAGE = 12, CF_C_PPS = 13,
                   CF_C_NB = 14, CF_C_CPAGES = 15, CF_C_CSTRIDE = 16, CF_C_NL = 17, CF_C_NSLOT = 18, CF_C_NCONS = 19,
                   CF_C_A_POOL = 20, CF_C_A_WO = 21, CF_C_A_WOLINE = 22, CF_C_A_RDY = 23, CF_C_A_LAND = 24,
                   CF_C_A_RES = 25, CF_C_A_LINE = 26, CF_C_A_BLK = 27;
// ---- IO role
constexpr uint32_t CF_I_RING_N = 8, CF_I_A_RING = 9, CF_I_A_REQCTL = 10, CF_I_A_STAGE = 11, CF_I_A_D2H = 12,
                   CF_I_SXY = 13, CF_I_S_IORD = 14, CF_I_A_LINE = 15;

// CF_FLAGS bits
constexpr uint32_t F_REPORT_CONSUMED = 1;  // primary: one CONSUMED record per pick after the layer's consumers finish
constexpr uint32_t F_STALE_CHECK = 2;
constexpr uint32_t F_READY_MOD256 = 4;      // re-verify READY[s] of every HIT slot (RV9 / I2 stale-overwrite detector)

// k14 S ctrl words (protocol v1 C_* own 0..32, 40..43 and the canaries 48..63; 64..127 are free: no streamers here)
constexpr uint32_t KC_HASH = 33, KC_EPOCH = 34, KC_CHECKS = 35, KC_ERRA = 36, KC_ERRB = 37, KC_POL_CYC = 38,
                   KC_WO = 39, KC_HITCHK = 44, KC_FULLHASH = 45, KC_NOPS = 46, KC_RING_MAX = 47;
constexpr uint32_t KC_HX_CYC = 64, KC_CK_CYC = 65, KC_TOK_CYC = 66, KC_LAYER_CYC = 67, KC_CONS_WAIT = 68,
                   KC_READY_WAIT = 69, KC_REC_CYC = 70, KC_HASH_CYC = 71, KC_PEND_MAX = 72, KC_CONS_STOPPED = 73,
                   KC_IO_STOPPED = 74, KC_ROLE = 75, KC_LAST_EPOCH_HASH = 76;
// consumer / IO ctrl words (C_STOP 0, C_STATE 4, C_REASON 5, C_ERRCODE 6 as protocol v1; C_D2H_BLOCKED 32 on IO)
constexpr uint32_t CC_STEPS = 8, CC_ORDERS = 9, CC_PAGES = 10, CC_ERR_A = 11, CC_ERR_B = 12, CC_WAIT_CYC = 13,
                   CC_READ_CYC = 14, CC_ROLE = 15;
constexpr uint32_t IC_FWD = 8, IC_D2H_WAITS = 9, IC_IDLE_POLLS = 10, IC_ROLE = 15;

// line magics
constexpr uint32_t WO_MAGIC = 0x574F4C31u;     // 'WOL1'
constexpr uint32_t RDY_MAGIC = 0x52444C31u;    // 'RDL1'
constexpr uint32_t CDONE_MAGIC = 0x43444E31u;  // 'CDN1'
constexpr uint32_t CEXIT_MAGIC = 0x43455831u;  // 'CEX1'
constexpr uint32_t HASH_SALT = 0x48534831u;    // 'HSH1'

// layouts
constexpr uint32_t PEND_WORDS = 8, MAX_PEND = 16;  // pend entry: slot, t_issue, torn, timeouts, t_create, pick j
constexpr uint32_t CLAND_STRIDE = 96;              // consumer c: 16 B done line + 8 x (a, b)
constexpr uint32_t HLOG_WORDS = 4;                 // checkpoint: token count, full hash, incremental hash, layer steps
constexpr uint32_t WO_ORDERS = 7;                  // mk41_plan.h WorkOrderBlock.orders[7]

// consumer error codes (cons -> S done line word 1, consumer ctrl C_ERRCODE)
constexpr uint32_t CE_BLOCK = 1, CE_POOL = 2, CE_N = 3, CE_LAYER = 4;
// WorkOrder fields (mk41_plan.h: WoKind ROUTED = 0; UnitFmt MX = 3)
constexpr uint32_t WO_KIND_ROUTED = 0, WO_FMT_MX = 3;

}  // namespace k14
