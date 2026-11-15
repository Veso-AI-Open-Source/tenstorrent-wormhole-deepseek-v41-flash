// mk41 decode megakernel (DMK) -- shared definitions for every role and every RISC.
//
// ONE program per chip, every role is a group of cores of that program (DESIGN 4.1/4.2, c04 plan). Each role has its
// own kernel source mk/kernels/dmk/dmk_<role>.cpp (= #define MK_ROLE + #include "dmk_main.hpp") so the JIT cache
// directory names the role; the three TRISCs, BRISC and NCRISC of a role compile from that one file (B1 unified-
// kernel model: COMPILE_FOR_{BRISC,NCRISC,TRISC} + UCK_CHLKC_{UNPACK,MATH,PACK}).
//
// CONTROL PROTOCOL (DESIGN 4.7 'data-dependent compute', WT A21): every role drives its TRISCs through a CONTROL CB
// (plan CB 14, UInt32, 128 B pages = one [1x32] u32 tile = 32 words): the role's controller RISC (BRISC) pushes one
// CtrlRecord per op; the TRISC loop reads words 0..5 with read_tile_value (UNPACK reads L1 and mailboxes the value to
// MATH and PACK), so the three threads run identical op sequences and loop bounds. OP_STOP ends the TRISC loop.
#pragma once
#include <cstdint>
#include "../../engine/plan/mk41_plan.h"

#ifndef MK_U2D
#define MK_U2D 0  // 2 = ttsim-legal unpack-to-dest fp32 (T082, q04 variant), 0 = stock copy_tile (cards)
#endif

namespace dmk {

enum Role : uint32_t { ROLE_W = 0, ROLE_A = 1, ROLE_R = 2, ROLE_Q = 3, ROLE_S = 4, ROLE_M = 5, ROLE_C = 6,
                       ROLE_IO = 7, ROLE_SPARE = 8 };

// ---- op codes (CtrlRecord word 0). DENSE on purpose so TRISC switch jump tables stay <= 128 B in 2 KiB local RAM ----
enum Op : uint32_t {
    OP_NOP = 0, OP_STOP = 1, OP_RECONFIG = 2,
    // matvec family (M = 1, [1x32] activation tiles, fp32 Dst, K whole in Dst)
    OP_MV_HIFI3 = 3, OP_MV_SPLIT_HIFI2 = 4, OP_MV_FP32W = 5, OP_MV_MX = 6, OP_MV_W2 = 7, OP_HEAD_LOGITS = 8,
    // experts
    OP_MX_DECODE = 9, OP_SWIGLU = 10, OP_REDUCE_PARTS = 11,
    // attention
    OP_ATTN_QK = 12, OP_ATTN_SOFTMAX = 13, OP_ATTN_PV = 14, OP_COMBINE = 15, OP_ROPE = 16,
    // residual / norms / mixes
    OP_HC_MIX = 17, OP_RMSNORM = 18, OP_AR_SUM = 19, OP_TYPECAST = 20,
    // small ops
    OP_SINKHORN = 21, OP_ROUTER_SCORE = 22, OP_INDEX_SCORE = 23, OP_PAIR_SOFTMAX = 24,
    // census / test ops
    OP_COPY = 25, OP_ADD_SCALAR = 26,
    // production 40L + head ops
    OP_MV_RS8 = 27, OP_ATTN_FULL = 28, OP_HC_POST = 29, OP_ENGRAM_GATE = 30, OP_ROUTER_RENORM = 31,
    OP_HUB_PRE_SUMSQ = 32, OP_R0_RSTD = 33, OP_MUL_TYPECAST = 34, OP_SWIGLU2 = 35, OP_REDUCE_LAND = 36,
    OP_ENGRAM_STATS = 37, OP_POP_X_RES = 38,
};

// ---- CtrlRecord: one 128 B page of the control CB (32 u32) ----
constexpr uint32_t CR_OP = 0, CR_N = 1, CR_K = 2, CR_A = 3, CR_B = 4, CR_FLAGS = 5;   // read by all 3 TRISCs
constexpr uint32_t CR_TRISC_WORDS = 6;
constexpr uint32_t CR_FEED = 8;   // [8..17] smoke self-feed (controller only)
constexpr uint32_t CR_DM = 20;    // [20..31] data-movement half parameters (role specific)
constexpr uint32_t CR_WORDS = 32, CR_BYTES = 128;
constexpr uint32_t FEED_NONE = 0xFF;
constexpr uint32_t CB_CTRL = 14;   // plan ctrl_cb on every role with TRISC work (UInt32, 128 B pages, 8 pages)

// ---- runtime arg slots (16 u32 words on every RISC; C appends fabric connection args at RT_FABRIC = 16) ----
constexpr uint32_t RT_ARENA = 0, RT_READY = 1, RT_D2H = 2, RT_FLAGS = 3, RT_MAXIT = 4, RT_INDEX = 5, RT_PEER = 6,
                   RT_DRAM = 7, RT_DEADMAN_LO = 8, RT_DEADMAN_HI = 9, RT_ROLE0 = 10, RT_LDT_BASE = 11,
                   RT_KV_BASE = 12, RT_SHARED_BASE = 13, RT_HEAD_BASE = 14, RT_CHIP = 15, RT_FABRIC = 16;
constexpr uint32_t RT_COUNT = 16;
constexpr uint32_t FLAG_SMOKE = 1, FLAG_HAS_FABRIC = 2, FLAG_HAS_SOCKET = 4, FLAG_PERSISTENT = 8,
                   FLAG_HOST_SEEDED_X = 16, FLAG_PRIMARY_IO = 32;

// TokBcast.flags bitmask
constexpr uint32_t TOK_FLAG_SEEDED_X    = 1u << 0;  // x_res + pre_mix pre-populated on R0..R4 (skip embed load)
constexpr uint32_t TOK_FLAG_DUMP_LOGITS = 1u << 1;  // write full [16160] fp32 logits/chip toDRAM on L40
constexpr uint32_t TOK_FLAG_IMAGE       = 1u << 2;  // use bias_vl for router & gate Engram shut
constexpr uint32_t TOK_FLAG_SKIP_HEAD   = 1u << 3;  // skip L40 head matvec on prompt tokens 0..P-2 (still ack Publish)
constexpr uint32_t TOK_FLAG_STOP        = 1u << 4;  // clean persistent-loop stop sentinel TokenRecord

// Dedicated MX worker helper CBs on W, A, SPARE, Q
constexpr uint32_t CB_MX_SC  = 30;  // UInt32, pg=128, npg=20 (2560 B = 2 x 1280 B scale halves @ OFF_mx_scale)
constexpr uint32_t CB_SWIG_O = 31;  // Float16_b, pg=64, npg=4 (256 B @ OFF_act_in + 15872 for SwiGLU 1-tile out)
constexpr uint32_t OFF_SWIG_SCRATCH = 15872;

// IEEE-754 fp32 bit-pattern constants shared across BRISC, NCRISC, and TRISC
constexpr uint32_t F32_ONE         = 0x3F800000u;  // 1.0f
constexpr uint32_t F32_TEN         = 0x41200000u;  // 10.0f
constexpr uint32_t F32_NEG_TEN     = 0xC1200000u;  // -10.0f
constexpr uint32_t F32_TWENTY      = 0x41A00000u;  // 20.0f
constexpr uint32_t F32_NEG_MAX     = 0xFF7FFFFFu;  // -FLT_MAX
constexpr uint32_t F32_EPS_RMS     = 0x1E3CE508u;  // 1e-20f
constexpr uint32_t F32_ROUTE_SCALE = 0x3FC00000u;  // 1.5f
constexpr uint32_t F32_ATTN_SCALE  = 0x3D3504F3u;  // 512^-0.5 = 0.04419417382f
constexpr uint32_t F32_INV_512     = 0x3B000000u;  // 1.0f / 512.0f
constexpr uint32_t F32_INV_128     = 0x3C000000u;  // 1.0f / 128.0f
constexpr uint32_t F32_INV_64      = 0x3C800000u;  // 1.0f / 64.0f ((128 * 32)^-0.5)
constexpr uint32_t F32_INV_1280    = 0x3A4CCCCDu;  // 1.0f / 1280.0f
constexpr uint32_t F32_INV_5120    = 0x394CCCCDu;  // 1.0f / 5120.0f
constexpr uint32_t F32_INV_20480   = 0x384CCCCDu;  // 1.0f / 20480.0f
constexpr uint32_t F32_RSQRT_5120  = 0x3C64F92Eu;  // 5120^-0.5 = 0.01397542486f
constexpr uint32_t F32_CLAMP_1E6   = 0x358637BDu;  // 1e-6f
constexpr uint32_t F32_NEG_1E30    = 0xF149F2CAu;  // -1e30f

// ---- counters region (u32 index) ----
constexpr uint32_t CNT_SYNC = 0;      // 5 words: vendor/b1 reconfig sync block
constexpr uint32_t CNT_PROG_BR = 8, CNT_PROG_NC = 9, CNT_PROG_TR0 = 10, CNT_PROG_TR1 = 11, CNT_PROG_TR2 = 12;
constexpr uint32_t CNT_TERM = 16;
constexpr uint32_t CNT_OPS_BR = 20, CNT_OPS_NC = 21, CNT_OPS_TR0 = 22, CNT_OPS_TR1 = 23, CNT_OPS_TR2 = 24;
constexpr uint32_t CNT_FEED_IN = 25, CNT_FEED_OUT = 26, CNT_DEADMAN = 27;
// Dedicated single-purpose local arrival semaphores in counters[32..63] (each 4-byte atomic inc target)
constexpr uint32_t CNT_R0_BAR = 32;     // R1..R4 -> R0 arrival count before R0 multicasts act_in epoch
constexpr uint32_t CNT_RED_ARR = 33;    // W -> A / M / S partial arrival counter
constexpr uint32_t CNT_COMB_ARR = 34;   // A0..A19 -> A0..A7 attention combiner arrival counter
constexpr uint32_t CNT_GMAX_ARR = 35;   // A0..A19 global max arrival counter
constexpr uint32_t CNT_NC_READY = 36;   // intra-core NCRISC -> BRISC ready counter
constexpr uint32_t CNT_BR_READY = 37;   // intra-core BRISC -> NCRISC ready counter
constexpr uint32_t CNT_C_DONE = 38;     // C -> local consumer completion counter
constexpr uint32_t CNT_W_DONE = 39;     // W / MX worker completion counter
constexpr uint32_t CNT_C_RING0 = 48;    // [48..51] 4-slot C-collective arrival ring
constexpr uint32_t CNT_RED_RING0 = 52;  // [52..55] 4-slot local gang-reduce arrival ring
constexpr uint32_t CNT_AUX_RING0 = 56;  // [56..59] 4-slot secondary arrival ring / C barrier
constexpr uint32_t CNT_PRED_RING0 = 60; // [60..63] 4-slot decoupled gate(L+1) arrival ring on Role S
constexpr uint32_t DONE_MAGIC = 0x444F4E45u;   // 'DONE'
constexpr uint32_t CBCFG_BYTES = 576;          // sizeof(mk41::CbCfgTable)

// Dedicated single-writer C-ring producer IDs (0..7 < N_PRODUCERS=8)
constexpr uint32_t CPROD_R0 = 0, CPROD_A0 = 1, CPROD_A1 = 2, CPROD_Q = 3, CPROD_W0 = 4, CPROD_IO = 5, CPROD_S = 6,
                   CPROD_A2 = 7;

// Role C 64-slot local send staging in free L1 [150016 .. 1051136)
constexpr uint32_t C_SEND_BASE = 150016, C_SEND_STRIDE = 14080;

// Non-overlapping 4-slot collective / gang-reduce landing rings in each role's free L1
constexpr uint32_t R_AR_RING_BASE       = 280576, R_AR_RING_STRIDE       = 16384;
constexpr uint32_t R0_WOB_STAGE_BASE    = 346112, R0_WOB_STAGE_STRIDE    = 10240;
constexpr uint32_t R0_EMBED_RING_BASE   = 390144, R0_EMBED_RING_STRIDE   = 10240;
constexpr uint32_t R0_ENGRAM_RING_BASE  = 431104, R0_ENGRAM_RING_STRIDE  = 51200;
constexpr uint32_t R0_STAGE_TMP         = 640000;  // 16 KB strictly local scratch on R0..R4
constexpr uint32_t R0_ENGRAM_STATS_LAND = 656384;  // 2 slots x 10240 B on R0 for R0..R4 Engram partial stats gather
constexpr uint32_t R_ENGRAM_GSTAT_LAND  = 676864;  // 2 slots x 2048 B on R0..R4 for R0 -> R_CLUSTER Engram global stats

constexpr uint32_t A_WLAND_RING_BASE    = 524288, A_WLAND_RING_STRIDE    = 36864;
constexpr uint32_t A0_P3_STAGE_BASE     = 671744, A0_P3_STAGE_STRIDE     = 8192;
constexpr uint32_t A_STAGE_TMP          = 704512;  // 8 KB local scratch per A core

constexpr uint32_t Q_P3_RING_BASE       = 385024, Q_P3_RING_STRIDE       = 6144;
constexpr uint32_t Q_IDXQ_RING_BASE     = 409600, Q_IDXQ_RING_STRIDE     = 8192;
constexpr uint32_t Q_WQB_STAGE_BASE     = 442368, Q_WQB_STAGE_STRIDE     = 9472;
constexpr uint32_t Q_STAGE_TMP          = 480256;  // 36 KB local scratch on Q (tilized QT [32768 B] + cmd stage)

constexpr uint32_t S_TOP512_RING_BASE   = 256000, S_TOP512_RING_STRIDE   = 24576;
constexpr uint32_t S_CAND_RING_BASE     = 354304, S_CAND_RING_STRIDE     = 16384;
constexpr uint32_t S_ARGMAX_RING_BASE   = 425984, S_ARGMAX_RING_STRIDE   = 128;
constexpr uint32_t S_HEAD20_RING_BASE   = 426496, S_HEAD20_RING_STRIDE   = 320;
constexpr uint32_t S_STAGE_TMP          = 428032;  // 8 KB local scratch on S
constexpr uint32_t S_SLOT_EXP_BASE      = 436224;  // 9 KB local O(1) reverse map uint16_t slot_exp[4425] on S
constexpr uint32_t S_CAND_BITS_OFF      = 452608;  // 16 KB 1M-context bit-packed L20 cand_blocks (131,072 blocks)
constexpr uint32_t S_CAND_BIG_RING_BASE = 468992, S_CAND_BIG_RING_STRIDE = 65536;  // 2 x 64 KB (8 chips x 2048 u32)
constexpr uint32_t S_ROUTER_RING_BASE   = 600064, S_ROUTER_RING_STRIDE   = 1536;   // 4 x 1.5 KB (8 chips x 192 B gate(L))
constexpr uint32_t S_PRED_RING_BASE     = 606208, S_PRED_RING_STRIDE     = 1536;   // 4 x 1.5 KB (8 chips x 192 B gate(L+1))
constexpr uint32_t S_PF_EPOCH_BASE      = 612352, S_PF_EPOCH_STRIDE      = 4096;   // 2 x 1024 uint32_t ((gen << 16) | slot)
constexpr uint32_t S_RDY_BUSY_BASE      = 620544;                                  // 32 x uint32_t (1024-bit READY-index busy mask)

#ifndef DMK_PF_SCAN
#define DMK_PF_SCAN 6u
#endif
#ifndef DMK_PF_MAX
#define DMK_PF_MAX 2u
#endif
#ifndef DMK_PF_MARGIN_MILLI
#define DMK_PF_MARGIN_MILLI 15u
#endif

constexpr uint32_t M_MIX_RING_BASE      = 200704, M_MIX_RING_STRIDE      = 1024;
constexpr uint32_t M_STAGE_TMP          = 204800;  // 4 KB local scratch on M

// Role -> plan namespace offsets
#define MK_ROLE_NS_W mk41::w
#define MK_ROLE_NS_A mk41::a
#define MK_ROLE_NS_R mk41::r
#define MK_ROLE_NS_Q mk41::q
#define MK_ROLE_NS_S mk41::s
#define MK_ROLE_NS_M mk41::m
#define MK_ROLE_NS_C mk41::c
#define MK_ROLE_NS_IO mk41::io
#define MK_ROLE_NS_SPARE mk41::spare

// CtrlList header in unit_plan:
// [0] n_records
// [1] (layer_start << 16) | layer_count  (0 -> 1 layer starting at 0; production 40L+head -> (0 << 16) | 41)
constexpr uint32_t CL_N = 0, CL_LAYERS = 1, CL_HDR_BYTES = 16;

// Per-layer feature mask bits encoded in CR_FLAGS bits [2..8] (lreq = (fl >> 2) & 0x7F; 0 = every layer).
constexpr uint32_t LF_ENGRAM   = 1u << 0;  // L1, L14
constexpr uint32_t LF_PAIR_R2  = 1u << 1;  // L2, L8, L14 (full ratio-2 pair compressor)
constexpr uint32_t LF_COMPRESS = 1u << 2;  // L2, L8, L14, L20 (full KV compressor sources)
constexpr uint32_t LF_INDEX    = 1u << 3;  // L2, L8, L14, L20, L24, L28, L32, L36 (full + reindex)
constexpr uint32_t LF_CSA      = 1u << 4;  // L2..L39 (all CSA layers)
constexpr uint32_t LF_HEAD     = 1u << 5;  // L40 (final RMSNorm + LM head)
constexpr uint32_t LF_BODY     = 1u << 6;  // L0..L39 (transformer block body)

// ---- Top-of-ARENA (1071872 .. 1072128, free across all 9 MK roles; max extent W = 1071872) ----
constexpr uint32_t OFF_CHIP_MAP     = 1071872;  // 128 B: per-chip physical NoC coordinate map + staticDRAM params
constexpr uint32_t OFF_TOK_BCAST    = 1072000;  //  64 B: current token header broadcast to all 63 MK cores (16B aligned)
constexpr uint32_t OFF_MCAST_EPOCHS = 1072064;  //  64 B: 4 x 16B-aligned extra multicast epoch slots

struct ChipMap {
    uint16_t w_xy[24];      //  48 B: W0r, W0p, ..., W11r, W11p physical NoC coords ((x+18) | ((y+18)<<8))
    uint16_t a_xy[20];      //  40 B: A0..A19 physical NoC coords
    uint16_t sp_xy[9];      //  18 B: SP0..SP8 physical NoC coords
    uint16_t r_xy[5];       //  10 B: R0..R4 physical NoC coords
    uint16_t c_xy;          //   2 B
    uint16_t io_xy;         //   2 B
    uint16_t m_xy;          //   2 B
    uint16_t q_xy;          //   2 B
    uint16_t s_xy;          //   2 B
    uint16_t my_xy;         //   2 B: this core's own physical NoC coord
};
static_assert(sizeof(ChipMap) == 128, "ChipMap must be 128 B");

struct TokBcast {
    uint32_t seq;
    uint32_t mode;
    uint32_t pos;
    uint32_t tok;
    uint32_t flags;
    uint32_t temperature_bits;
    uint32_t embed_base;
    uint32_t mx_slot_stride;
    uint32_t n_mx_slots;
    uint32_t is_io_chip;
    uint32_t logits_dram_base;     // bank-0 DRAM address for [16160] fp32 logits dump when TOK_FLAG_DUMP_LOGITS
    uint32_t kv_cand_blocks_addr;  // bank-0 DRAM address of L20 8-entry candidate block mask (uint8[4096])
    uint32_t max_seq;              // KV capacity (default 8192)
    uint32_t pf_cfg;               // runtime prefetch override (0 = compile-time defaults)
    uint32_t pad[2];
};
static_assert(sizeof(TokBcast) == 64, "TokBcast must be 64 B");

// Production per-core static plan header at RT_ROLE0 (OFF_unit_plan on W, arena tail on other roles).
// On W, followed immediately at +208 by WUnitDesc[n_w_units] (deduplicated across 8 layer kinds: ~108 * 12 = 1296 B).
// On MX worker roles (W, A, SPARE, Q), MxWorkerHdr + MxPlanEntry[w13 + w2] sit at mx_plan_off.
constexpr uint32_t DMK_PLAN_MAGIC = 0x31344B4Du;  // "MK41"

struct DmkPlanHdr {
    uint32_t magic;                //   0: DMK_PLAN_MAGIC (distinguishes production plan from smoke CtrlList)
    uint16_t layer_start;          //   4: first layer to execute (0..40)
    uint16_t layer_count;          //   6: number of consecutive layers to execute (1..41; 41 = L0..L39 + Head)
    uint16_t n_w_units;            //   8: total WUnitDesc entries in deduplicated table (on W)
    uint16_t mx_plan_off;          //  10: byte offset from RT_ROLE0 (or arena on W) to MxWorkerHdr
    uint8_t  phys_bank[12];        //  12: logical bank b (0..11) -> physical DRAM bank id on this chip
    uint32_t d2h_dram_base;        //  24: optional DRAM debug/status sink
    uint32_t engram_dram_base;     //  28: optional DRAM Engram staging address (2 slots x 6336 B or 12288 B bf16)
    uint32_t rope_dram_base;       //  32: optional DRAM RoPE table base ([max_seq, 1024 B/pos] on bank 0)
    uint32_t tok_in_dram_base;     //  36: optional DRAM host token input box on bank 0
    uint16_t layer_u0[41];         //  40..122: start index in WUnitDesc[] for L=0..40
    uint16_t layer_un[41];         // 122..204: unit count in WUnitDesc[] for L=0..40
    uint32_t pad[1];               // 204..208
};
static_assert(sizeof(DmkPlanHdr) == 208, "DmkPlanHdr must be 208 B");

// WUnitDesc flags
constexpr uint8_t WU_HAS_PARTNER = 1u << 0;  // bank has a partner unit in this matvec (reader passes bank, partner returns)
constexpr uint8_t WU_FL_SPLIT    = 1u << 1;  // OP_MV_SPLIT_HIFI2 (uses CB_act2 for low bf16 residual)
constexpr uint8_t WU_FL_MHC      = 1u << 2;  // OP_MV_FP32W (2 bf16 tiles per K tile)
constexpr uint8_t WU_FL_RS8      = 1u << 3;  // OP_MV_RS8 (router S9 exact fp32 activation)
constexpr uint8_t WU_ACT_H       = 1u << 4;  // read activation from CB_cb_h (sh.w2)
constexpr uint8_t WU_ACT2        = WU_ACT_H;
constexpr uint8_t WU_HEAD        = 1u << 5;  // read weights from head_base instead of ldt->res_off[b]
constexpr uint8_t WU_COMP_ODD    = 1u << 6;  // mv_id == 9 (idx_wk) on r=2 layer: run ONLY when (pos & 1) == 1!
constexpr uint8_t WU_Q_BCAST     = 1u << 7;  // read activation from CB_q_bcast (wq_b, idx.wq_b @ a0=0; idx.wk @ a0=64)

// Lockstep multicast sub-regions inside OFF_qidx_bcast [24576 .. 41088) across ALL 9 MK roles:
//   [0 .. 8320):      q_idx hi/lo + w_idx (from Q)
//   [12288 .. 13056): OFF_ROPE_BCAST (768 B = 192 f32: SWA cos/sin, CSA cos/sin @ pos, CSA cos/sin @ pos-1)
//   [14464 .. 16512): OFF_TOP512_BCAST (2048 B = 512 u32 selected compressed indices from S)
constexpr uint32_t OFF_ROPE_BCAST   = mk41::w::OFF_qidx_bcast + 12288;
constexpr uint32_t OFF_TOP512_BCAST = mk41::w::OFF_qidx_bcast + 14464;

struct WUnitDesc {
    uint8_t  mv_id;            //  0: 0..17
    uint8_t  flags;            //  1: WU_*
    uint8_t  nk;               //  2: K tiles in this unit
    uint8_t  a0;               //  3: activation start tile in CB_act_in / CB_act2
    uint16_t j_tiles;          //  4: output N tiles (1..505)
    uint8_t  bct;              //  6: block column tiles (1..8)
    uint8_t  slice_s;          //  7: slice index s (0..23) within matvec (determines reducer slot!)
    uint16_t bank_page_off;    //  8: exact 2048-B tile offset inside logical bank b's layer slab
    uint16_t n_pages;          // 10: total 2048-B weight pages in this unit ((2 if mhc else 1) * nk * j_tiles)
};
static_assert(sizeof(WUnitDesc) == 12, "WUnitDesc must be 12 B");

struct MxWorkerHdr {
    uint8_t  has_work;         //  0: 1 if this core is one of the 54 MX workers
    uint8_t  pick;             //  1: routed expert pick 0..5 for w13 + SwiGLU
    uint8_t  pair;             //  2: column pair 0..8 for w13 + SwiGLU (writes tile 9 + pick*9 + pair in Q's cb_h)
    uint8_t  w2_n0;            //  3: first output column tile in [0..159] for w2
    uint8_t  w2_nn;            //  4: number of contiguous w2 output column tiles (2 or 3; sum across 54 workers = 160)
    uint8_t  n_w13_entries;    //  5: always 8 (entries[0..3] = gate 4x40, entries[4..7] = up 4x40)
    uint8_t  n_w2_entries;     //  6: always 2 * w2_nn (for each col j: [full_page(col), rem_tile(col)])
    uint8_t  pad8;             //  7
    uint32_t pad32[2];         //  8..16
};
static_assert(sizeof(MxWorkerHdr) == 16, "MxWorkerHdr must be 16 B");

// 16-byte-aligned multicast epoch slots in common_ctl (45312, 128 B = 8 x 16 B), ready_bcast (45248, 64 B = 4 x 16 B),
// and OFF_MCAST_EPOCHS (1072064, 64 B = 4 x 16 B). Every slot has ONE writer across the entire chip.
constexpr uint32_t MSLOT_TOK       = mk41::w::OFF_common_ctl + 16 * 0;   // C/IO -> ALL_MK (TokBcast + RoPE)
constexpr uint32_t MSLOT_ENGRAM    = mk41::w::OFF_common_ctl + 16 * 1;   // IO   -> ALL_MK (Engram act_in)
constexpr uint32_t MSLOT_ACT_ATTN  = mk41::w::OFF_common_ctl + 16 * 2;   // R0   -> ALL_MK (x_attn + row_mhc)
constexpr uint32_t MSLOT_Q_BCAST   = mk41::w::OFF_common_ctl + 16 * 3;   // Q    -> ALL_MK (qr in act2 + q_bcast + ring)
constexpr uint32_t MSLOT_WO_IN     = mk41::w::OFF_common_ctl + 16 * 4;   // A0   -> ALL_MK (o_g / wo_a mid in act_in)
constexpr uint32_t MSLOT_ACT_FFN   = mk41::w::OFF_common_ctl + 16 * 5;   // R0   -> ALL_MK (x_ffn + row_mhc)
constexpr uint32_t MSLOT_H_BCAST   = mk41::w::OFF_common_ctl + 16 * 6;   // Q    -> ALL_MK (all 63 SwiGLU h tiles ready)
constexpr uint32_t MSLOT_ACT_HEAD  = mk41::w::OFF_common_ctl + 16 * 7;   // R0   -> ALL_MK (x_final)

constexpr uint32_t MSLOT_WO_BCAST  = mk41::w::OFF_ready_bcast + 16 * 0;  // S    -> ALL_MK (WorkOrderBlock)
constexpr uint32_t MSLOT_QIDX      = mk41::w::OFF_ready_bcast + 16 * 1;  // Q    -> ALL_MK (qidx_bcast + comp ckv)
constexpr uint32_t MSLOT_C_DONE    = mk41::w::OFF_ready_bcast + 16 * 2;  // C    -> R_CLUSTER / ALL_MK
constexpr uint32_t MSLOT_S_IDX     = mk41::w::OFF_ready_bcast + 16 * 3;  // S    -> ALL_MK (merged top-512 ready)

constexpr uint32_t MSLOT_RSTATS    = OFF_MCAST_EPOCHS + 16 * 0;          // R0   -> R_CLUSTER (5-hub sumsq ready)
constexpr uint32_t MSLOT_MCOEF     = OFF_MCAST_EPOCHS + 16 * 1;          // M    -> R_CLUSTER (Sinkhorn coefs)
constexpr uint32_t MSLOT_CKV_GAT   = OFF_MCAST_EPOCHS + 16 * 2;          // C    -> ALL_MK (gathered ckv ready)
constexpr uint32_t MSLOT_AUX       = OFF_MCAST_EPOCHS + 16 * 3;

// Physical NOC1 / NOC0 rectangle bounds (inclusive physical coords x+18, y+18):
// ALL_MK Rect 0: [18..24, 18..25] (56 cores), ALL_MK Rect 1: [25..25, 19..25] (7 cores), R_CLUSTER: [19..19, 19..23] (5 cores)
constexpr uint32_t RECT_MK0_X0 = 18, RECT_MK0_Y0 = 18, RECT_MK0_X1 = 24, RECT_MK0_Y1 = 25;
constexpr uint32_t RECT_MK1_X0 = 25, RECT_MK1_Y0 = 19, RECT_MK1_X1 = 25, RECT_MK1_Y1 = 25;
constexpr uint32_t RECT_R_X0   = 19, RECT_R_Y0   = 19, RECT_R_X1   = 19, RECT_R_Y1   = 23;

// Fixed per-layer small-parameter slab offsets on DRAM bank 0 (relative to ldt->small_off; matches dmk_store.py)
constexpr uint32_t SLAB_ATTN_NORM_F32  = 0;      // 5 x 4096 B = 20,480 B
constexpr uint32_t SLAB_FFN_NORM_F32   = 20480;  // 5 x 4096 B = 20,480 B
constexpr uint32_t SLAB_Q_NORM_F32     = 40960;  // 2 x 4096 B =  8,192 B
constexpr uint32_t SLAB_KV_NORM_F32    = 49152;  // 1 x 4096 B =  4,096 B
constexpr uint32_t SLAB_COMP_NORM_F32  = 53248;  // 1 x 4096 B =  4,096 B
constexpr uint32_t SLAB_IDX_KNORM_F32  = 57344;  // 1 x 4096 B =  4,096 B
constexpr uint32_t SLAB_HC_ATTN_PARAMS = 61440;  // 128 B (32 u32)
constexpr uint32_t SLAB_HC_FFN_PARAMS  = 61568;  // 128 B (32 u32)
constexpr uint32_t SLAB_ATTN_SINK      = 61696;  // 128 B (8 f32 + pad)
constexpr uint32_t SLAB_GATE_BIAS      = 61824;  // 256 B (48 f32 + -inf pad)
constexpr uint32_t SLAB_GATE_BIAS_VL   = 62080;  // 256 B (48 f32 + -inf pad)
constexpr uint32_t SLAB_GATE_BIAS_ALL    = 62464;  // 1536 B (384 f32 replicated across all 8 chips)
constexpr uint32_t SLAB_GATE_BIAS_VL_ALL = 64000;  // 1536 B (384 f32 replicated across all 8 chips)
constexpr uint32_t SLAB_ENGRAM_QK_F32  = 65536;  // 20 x 4096 B = 81,920 B
constexpr uint32_t KV_CAND_BLOCKS_OFF  = 540672; // bank-0 offset from kv_base for L20 1M-context cand_bits (16 KB)
constexpr uint32_t ROPE_POS_STRIDE     = 1024;   // 1024 B per pos on bank 0 (768 B payload + 256 B pad)

// Role A dedicated single-producer CBs in the free arena tail [373568 .. 520000) for zero-reconfig T1..T7 attention
namespace a_ext {
constexpr uint32_t CB_K    = 10, OFF_K    = 373568, PG_K    = 2048, NP_K    = 16;  // 32768 B bf16 32x32
constexpr uint32_t CB_QT   = 11, OFF_QT   = 406336, PG_QT   = 2048, NP_QT   = 16;  // 32768 B bf16 32x32
constexpr uint32_t CB_MASK = 12, OFF_MASK = 439104, PG_MASK = 4096, NP_MASK = 1;   //  4096 B fp32 32x32 u2d
constexpr uint32_t CB_LMAX = 13, OFF_LMAX = 443200, PG_LMAX = 4096, NP_LMAX = 1;   //  4096 B fp32 32x32
constexpr uint32_t CB_GMAX = 15, OFF_GMAX = 447296, PG_GMAX = 4096, NP_GMAX = 1;   //  4096 B fp32 32x32 u2d
constexpr uint32_t CB_L    = 17, OFF_L    = 451392, PG_L    = 4096, NP_L    = 1;   //  4096 B fp32 32x32
constexpr uint32_t CB_P    = 18, OFF_P    = 517952, PG_P    = 1024, NP_P    = 2;   //  2048 B bf16 16x32 (P_hi, P_lo)
constexpr uint32_t CB_O    = 19, OFF_O    = 456512, PG_O    = 2048, NP_O    = 16;  // 32768 B fp32 16x32
constexpr uint32_t CB_LAND = 20, OFF_LAND = A_WLAND_RING_BASE, PG_LAND = 128, NP_LAND = 1152; // 147456 B 4x288 zero-copy ring
constexpr uint32_t CB_LG   = 21, OFF_LG   = 489280, PG_LG   = 4096, NP_LG   = 1;   //  4096 B fp32 32x32 u2d
constexpr uint32_t CB_SINK = 22, OFF_SINK = 493376, PG_SINK = 4096, NP_SINK = 1;   //  4096 B fp32 32x32 u2d
constexpr uint32_t CB_M    = 23, OFF_M    = 497472, PG_M    = 4096, NP_M    = 1;   //  4096 B fp32 32x32 u2d
constexpr uint32_t CB_R    = 24, OFF_R    = 501568, PG_R    = 4096, NP_R    = 1;   //  4096 B fp32 32x32
constexpr uint32_t CB_COMB = 25, OFF_COMB = mk41::a::OFF_comb_land, PG_COMB = 2048, NP_COMB = 20; // 40960 B fp32 16x32 u2d
constexpr uint32_t CB_RB   = 26, OFF_RB   = 505664, PG_RB   = 2048, NP_RB   = 1;   //  2048 B fp32 16x32 u2d
constexpr uint32_t CB_OB   = 27, OFF_OB   = 507712, PG_OB   = 1024, NP_OB   = 1;   //  1024 B bf16 16x32
constexpr uint32_t CB_CS   = 28, OFF_CS   = 508736, PG_CS   = 4096, NP_CS   = 1;   //  4096 B fp32 32x32 u2d
constexpr uint32_t CB_OUT  = 29, OFF_OUT  = 512832, PG_OUT  = 1024, NP_OUT  = 1;   //  1024 B bf16 16x32
constexpr uint32_t OFF_RBUILD     = 520192, SZ_RBUILD     = 2048;                          //  2048 B reducer R scratch (above c.list)
constexpr uint32_t OFF_SEL        = 522240, SZ_SEL        = 2048;                          //  2048 B top-512 selected indices
constexpr uint32_t OFF_LDT_CACHE  = 716800, SZ_LDT_CACHE  = 41u * 256u;                    // 10496 B cached LayerDesc[0..40]
constexpr uint32_t OFF_SINK_CACHE = 727296, SZ_SINK_CACHE = 40u * 64u;                     //  2560 B cached SLAB_ATTN_SINK[0..39]
constexpr uint32_t OFF_MX_PG_BUF  = 730112;                                                // 43520 B (2 x 21760 B) MX burst buffer
constexpr uint32_t CB_QR          = 1,      OFF_QR        = 774144, PG_QR = 2048, NP_QR = 16; // 32768 B bf16 32x512 row-major Q
}  // namespace a_ext

// Role R extra CBs (dense 32x32 tiles for 1024-dim slice ops on each of R0..R4; dst_full_sync_en = true -> 8 fp32 Dst tiles)
namespace r_ext {
// CB 2 (CB_x_res): 32x32 bf16, 2048 B x 4 = 8192 B @ OFF_x_res (4 residual stream copies c=0..3)
// CB 3 (CB_x_f32): 32x32 fp32 u2d, 4096 B x 4 = 16384 B @ OFF_x_f32
// CB 4 (CB_x_post): 32x32 bf16, 2048 B x 4 = 8192 B @ OFF_x_post (x_norm output & post scratch)
// CB 5 (CB_sfpu_tmp): 32x32 fp32 u2d, 4096 B x 1 = 4096 B @ OFF_sfpu_tmp
// CB 19 (CB_norm_w_cb): 32x32 fp32 u2d, 4096 B x 1 @ OFF_norm_w_cb (5120 B)
// CB 20 (CB_ar_land_cb): 32x32 fp32 u2d, 4096 B x 8 = 32768 B @ OFF_ar1_land (or staged into 200000+)
constexpr uint32_t CB_AR8   = 20, OFF_AR8   = 196736, PG_AR8   = 4096, NP_AR8   = 8;  // 32768 B fp32 32x32 u2d
constexpr uint32_t CB_EG_KV = 21, OFF_EG_KV = 229504, PG_EG_KV = 2048, NP_EG_KV = 5;  // 10240 B bf16 32x32 (key0..3, val)
constexpr uint32_t CB_EG_QK = 22, OFF_EG_QK = 239744, PG_EG_QK = 4096, NP_EG_QK = 4;  // 16384 B fp32 32x32 u2d
constexpr uint32_t CB_STAT  = 18, OFF_STAT  = 256128, PG_STAT  = 4096, NP_STAT  = 1;  //  4096 B fp32 32x32
constexpr uint32_t CB_H_MID = 23, OFF_H_MID = 260224, PG_H_MID = 2048, NP_H_MID = 4;  //  8192 B bf16 32x32 (PACK -> UNPACK)
constexpr uint32_t CB_RN_OUT = 24, OFF_RN_OUT = 268416, PG_RN_OUT = 2048, NP_RN_OUT = 1; // 2048 B bf16 32x32 (PACK -> BRISC)
constexpr uint32_t CB_AR_BF16 = 25, OFF_AR_BF16 = R_AR_RING_BASE, PG_AR_BF16 = 2048, NP_AR_BF16 = 32; // 65536 B bf16 32x32
constexpr uint32_t OFF_LDT_CACHE  = 684032, SZ_LDT_CACHE = 41u * 256u; // 10496 B cached LayerDesc[0..40]
constexpr uint32_t OFF_NORM_CACHE = 696320;                               // 89 x 4096 B = 364544 B cached norm/eg weights (< 1071872)
}  // namespace r_ext

// Role Q extra CBs (dense 32x32 tiles for RMSNorm/Compressor + [1x32] tiles for RoPE/SwiGLU/MX; dst_full_sync_en = true)
namespace q_ext {
constexpr uint32_t CB_DN_IN  = 22, OFF_DN_IN  = 279552, PG_DN_IN  = 4096, NP_DN_IN  = 4;  // 16384 B fp32 32x32 u2d
constexpr uint32_t CB_DN_W   = 23, OFF_DN_W   = 295936, PG_DN_W   = 4096, NP_DN_W   = 2;  //  8192 B fp32 32x32 u2d
constexpr uint32_t CB_DN_OUT = 24, OFF_DN_OUT = 304128, PG_DN_OUT = 2048, NP_DN_OUT = 2;  //  4096 B bf16 32x32
constexpr uint32_t CB_CMP_IN = 25, OFF_CMP_IN = 308224, PG_CMP_IN = 4096, NP_CMP_IN = 5;  // 20480 B fp32 32x32 u2d (sc0,sc1,kv0,kv1,w)
constexpr uint32_t CB_CMP_O  = 26, OFF_CMP_O  = 328704, PG_CMP_O  = 2048, NP_CMP_O  = 3;  //  6144 B bf16 32x32 (latent)
constexpr uint32_t CB_RP_O   = 27, OFF_RP_O   = 334848, PG_RP_O   = 64,   NP_RP_O   = 64;  //  4096 B bf16 1x32
constexpr uint32_t CB_Q_SCAL = 28, OFF_Q_SCAL = 338944, PG_Q_SCAL = 128,  NP_Q_SCAL = 16;  //  2048 B fp32 1x32 u2d
constexpr uint32_t CB_RP_CS  = 29, OFF_RP_CS  = 340992, PG_RP_CS  = 128,  NP_RP_CS  = 256; // 32768 B fp32 1x32 u2d
constexpr uint32_t OFF_LDT_BR_CACHE = 520192, SZ_LDT_CACHE = 41u * 256u;                   // 10496 B cached LayerDesc[0..40] (BRISC)
constexpr uint32_t OFF_LDT_NC_CACHE = 530688;                                              // 10496 B cached LayerDesc[0..40] (NCRISC)
constexpr uint32_t OFF_MX_PG_BUF    = 541184;                                              // 43520 B (2 x 21760 B) MX burst buffer
constexpr uint32_t OFF_QNORM_CACHE   = 585728;                                              // 40 x (4096 + 2048) B = 245760 B
constexpr uint32_t OFF_KVNORM_CACHE  = 831488;                                              // 40 x 2048 B = 81920 B
constexpr uint32_t OFF_IKNORM_CACHE  = 913408;                                              //  4 x 2048 B =  8192 B (L2, L8, L14, L20)
constexpr uint32_t OFF_CMPNORM_CACHE = 921600;                                              //  4 x 4096 B = 16384 B (L2, L8, L14, L20) (< 1071872)
}  // namespace q_ext

// Role W extra CBs in unused OFF_res16 (728192..793728), OFF_res32 (793728..842880), OFF_router (945920..1027840)
// for bit-exact 32x32 residue-8 split-HiFi2 Indexer scoring (matches mk/kernels/indexer/idx_kernel.cpp).
namespace w_ext {
constexpr uint32_t CB_QEXP0  = 17, OFF_QEXP0  = 728192, PG_QEXP0  = 2048, NP_QEXP0  = 8;  // 16384 B bf16 32x32 (kt=0..3 hi/lo)
constexpr uint32_t CB_PRED_ACT = 18, OFF_PRED_ACT = 945920, PG_PRED_ACT = 64, NP_PRED_ACT = 256; // 16384 B bf16 1x32 predicted x_ffn
constexpr uint32_t CB_IK_TIL = 19, OFF_IK_TIL = 744576, PG_IK_TIL = 2048, NP_IK_TIL = 32; // 65536 B bf16 32x32 (8x4 batch)
constexpr uint32_t CB_W_IDX  = 20, OFF_W_IDX  = 962304, PG_W_IDX  = 2048, NP_W_IDX  = 1;  //  2048 B bf16 32x32
constexpr uint32_t CB_IDX_SC = 21, OFF_IDX_SC = 964352, PG_IDX_SC = 4096, NP_IDX_SC = 8;  // 32768 B fp32 32x32
constexpr uint32_t OFF_KEYS_U16   = 812160;  //  8192 B: uint16_t keys[4096] per 128-tile window
constexpr uint32_t OFF_PREV_BLKS  = 820352;  //  8192 B: uint32_t prev_blk[2048] running local candidate blocks
constexpr uint32_t OFF_LOCAL_TOPK = 828544;  //  3072 B: keys[512] u16 (1024 B) + idxs[512] u32 (2048 B)
constexpr uint32_t OFF_BKEYS_U32  = 831616;  //  4096 B: uint32_t hist[512] + ccmd_stage @ +3968
constexpr uint32_t OFF_PREV_TOPK  = 835712;  //  3072 B: prev_k[512] u16 + prev_i[512] u32 across >32K windows
constexpr uint32_t OFF_CAND_MASK  = 1011456; // 16384 B: 1M-context bit-packed cand_blocks (131,072 blocks) in OFF_router tail
constexpr uint32_t OFF_LOCAL_BLKS = 1056000; //  8192 B: uint32_t out_blk[2048] ((bkey << 16) | (0xFFFF - lb)) in OFF_idx_keys
constexpr uint32_t OFF_LO_CACHE   = 838784;  //  4096 B: non-aliasing split_act_lo cache ([838784..842880))
constexpr uint32_t OFF_MX_PG_BUF  = mk41::w::OFF_res16; // 43520 B (2 x 21760 B) MX burst buffer (disjoint from P9 Indexer)
}  // namespace w_ext

// Role M extra CBs (6 quad-plane 32x32 fp32 tiles in Dst[0..5]; dst_full_sync_en = true)
namespace m_ext {
constexpr uint32_t CB_SK_IN     = 22, OFF_SK_IN  = 87072,  PG_SK_IN  = 4096, NP_SK_IN  = 6;  // 24576 B fp32 32x32 u2d
constexpr uint32_t CB_SK_OUT    = 23, OFF_SK_OUT = 111648, PG_SK_OUT = 4096, NP_SK_OUT = 6;  // 24576 B fp32 32x32
constexpr uint32_t OFF_HC_CACHE = 212992, SZ_HC_CACHE = 10240;                                // 40 x 2 x 128 B cached HC params
}  // namespace m_ext

// Role S extra CBs & static L1 parameter caches in free L1 [622592 .. 764160) (< OFF_CHIP_MAP = 1071872)
namespace s_ext {
constexpr uint32_t OFF_SFPU_IO_24    = 622592, SZ_SFPU_IO_24    = 3072;   // 24 x 128 B [1x32] fp32 u2d (CB 2)
constexpr uint32_t OFF_ROUTER_OUT_24 = 625664, SZ_ROUTER_OUT_24 = 3072;   // 24 x 128 B [1x32] fp32 (CB 21)
constexpr uint32_t OFF_LDT_CACHE     = 630784, SZ_LDT_CACHE     = 10496;  // 41 x 256 B cached LayerDesc[41] (+2 KB guard)
constexpr uint32_t OFF_BIAS_CACHE    = 641280, SZ_BIAS_CACHE    = 61440;  // 40 x 1536 B cached SLAB_GATE_BIAS_ALL
constexpr uint32_t OFF_BIAS_VL_CACHE = 702720, SZ_BIAS_VL_CACHE = 61440;  // 40 x 1536 B cached SLAB_GATE_BIAS_VL_ALL
constexpr uint32_t CB_RTR_IN32       = 22, OFF_RTR_IN32  = 765952, PG_RTR_IN32  = 4096, NP_RTR_IN32  = 2;  // 8192 B fp32 32x32 u2d (lg, bias)
constexpr uint32_t CB_RTR_OUT32      = 23, OFF_RTR_OUT32 = 774144, PG_RTR_OUT32 = 4096, NP_RTR_OUT32 = 2;  // 8192 B fp32 32x32 (s, s+bias)
}  // namespace s_ext

namespace spare_ext {
constexpr uint32_t OFF_MX_PG_BUF  = 204800;  // 43520 B (2 x 21760 B) MX burst buffer above mk41::spare::EXTENT
constexpr uint32_t CB_PRED_LAND   = 20, OFF_PRED_LAND = 256000, PG_PRED_LAND = 128, NP_PRED_LAND = 96; // 12288 B fp32 1x32 u2d
constexpr uint32_t OFF_PRED_STAGE = 268288;  // 512 B AG send + ccmd stage
}  // namespace spare_ext

}  // namespace dmk
