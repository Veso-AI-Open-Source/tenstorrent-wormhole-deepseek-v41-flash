// mk41 prefill attention block (stage pf03_pattn_sim / pf04_pattn_cards): shared constants for pattn_satt.cpp
// (20-core SATT + window halo + compressed KV gather + inverse RoPE) and pattn_ops.cpp (ATTN_A, Sinkhorn,
// Compressor r2 across passes, L20KV r1 bulk half, IDX with exact streaming top-512 + tie-storm guard,
// Engram prefill dequant/wkv/gate, Epilogue, and Dense MM).
// pattn_host.py parses `constexpr uint32_t NAME = value;` lines of THIS file as single source of truth.
#pragma once
#include <cstdint>

namespace pattn {

// =====================================================================================================================
// 1. SATT 20-core rig constants (pattn_satt.cpp on c04 A0..A19)
// =====================================================================================================================
constexpr uint32_t CB_KVR = 0, OFF_KVR = 0, PG_KVR = 2048, NP_KVR = 16;
constexpr uint32_t CB_K = 1, OFF_K = 32768, PG_K = 2048, NP_K = 16;
constexpr uint32_t CB_QT = 2, OFF_QT = 65536, PG_QT = 2048, NP_QT = 16;
constexpr uint32_t CB_MASK = 3, OFF_MASK = 98304, PG_MASK = 4096, NP_MASK = 1;
constexpr uint32_t CB_S = 4, OFF_S = 102400, PG_S = 4096, NP_S = 1;
constexpr uint32_t CB_LMAX = 5, OFF_LMAX = 106496, PG_LMAX = 4096, NP_LMAX = 1;
constexpr uint32_t CB_GMAX = 6, OFF_GMAX = 110592, PG_GMAX = 4096, NP_GMAX = 1;
constexpr uint32_t CB_PT = 7, OFF_PT = 114688, PG_PT = 2048, NP_PT = 1;
constexpr uint32_t CB_L = 8, OFF_L = 116736, PG_L = 4096, NP_L = 1;
constexpr uint32_t CB_P = 9, OFF_P = 120832, PG_P = 1024, NP_P = 1;
constexpr uint32_t CB_O = 10, OFF_O = 121856, PG_O = 2048, NP_O = 16;
constexpr uint32_t CB_LG = 11, OFF_LG = 154624, PG_LG = 4096, NP_LG = 1;
constexpr uint32_t CB_SINK = 12, OFF_SINK = 158720, PG_SINK = 4096, NP_SINK = 1;
constexpr uint32_t CB_M = 13, OFF_M = 162816, PG_M = 4096, NP_M = 1;
constexpr uint32_t CB_R = 15, OFF_R = 166912, PG_R = 4096, NP_R = 1;
constexpr uint32_t CB_COMB = 16, OFF_COMB = 171008, PG_COMB = 2048, NP_COMB = 20;
constexpr uint32_t CB_RB = 17, OFF_RB = 211968, PG_RB = 2048, NP_RB = 1;
constexpr uint32_t CB_OB = 18, OFF_OB = 214016, PG_OB = 1024, NP_OB = 1;
constexpr uint32_t CB_CS = 19, OFF_CS = 215040, PG_CS = 4096, NP_CS = 1;
constexpr uint32_t CB_OUT = 20, OFF_OUT = 219136, PG_OUT = 1024, NP_OUT = 1;

constexpr uint32_t OFF_RBUILD = 220160, SZ_RBUILD = 2048;
constexpr uint32_t OFF_SATT_SEL = 222208, SZ_SATT_SEL = 128;   // uint32_t[32] gathered DRAM page indices per core
constexpr uint32_t OFF_SYNC = 222336, SZ_SYNC = 256;
constexpr uint32_t SATT_ARENA_BYTES = 222592;

constexpr uint32_t W_GMAX_CNT = 0;
constexpr uint32_t W_L_CNT = 1;
constexpr uint32_t W_COMB_CNT = 2;
constexpr uint32_t W_RB_CNT = 3;
constexpr uint32_t W_DONE_BR = 8, W_DONE_NC = 9, W_DONE_TR0 = 10, W_DONE_TR1 = 11, W_DONE_TR2 = 12;
constexpr uint32_t W_DIAG = 16;
constexpr uint32_t W_ECHO = 24;
constexpr uint32_t W_STAMP = 32;

constexpr uint32_t ROLE_COMB = 1, ROLE_ROPE = 2, ROLE_RED = 4, ROLE_WINDOW = 8;
constexpr uint32_t N_SATT_CORES = 20, N_CORES = 20, N_WIN = 4, MAX_DT = 16, ROWS = 32;
constexpr uint32_t F32_NEG_INF = 0xFF800000u;
constexpr uint32_t F32_NEG_1E30 = 0xF149F2CAu;
constexpr uint32_t SATT_GATHER_FLAG = 0x80000000u;
constexpr uint32_t SATT_HALO_FLAG = 0x40000000u;
constexpr uint32_t SATT_ROW0_MASK = 0x3FFFFFFFu;

constexpr uint32_t RT_C = 0;
constexpr uint32_t RT_ROLE = 1;
constexpr uint32_t RT_EPOCH = 2;
constexpr uint32_t RT_ARENA = 3;
constexpr uint32_t RT_KV_ADDR = 4;
constexpr uint32_t RT_KV_ROW0 = 5;
constexpr uint32_t RT_POS = 6;
constexpr uint32_t RT_FLOOR = 7;
constexpr uint32_t RT_NSEL = 8;
constexpr uint32_t RT_DEADMAN = 9;
constexpr uint32_t RT_RED_XY = 10;
constexpr uint32_t RT_DT = 11;
constexpr uint32_t RT_XY0 = 12;
constexpr uint32_t SATT_RT_COUNT = RT_XY0 + N_SATT_CORES;

// =====================================================================================================================
// 2. Prefill Ops rig constants (pattn_ops.cpp)
// =====================================================================================================================
constexpr uint32_t OP_IDX_STREAM = 1;
constexpr uint32_t OP_COMPRESS = 2;
constexpr uint32_t OP_SINKHORN = 3;
constexpr uint32_t OP_RMSNORM = 4;
constexpr uint32_t OP_HC_PRE = 5;
constexpr uint32_t OP_HC_POST = 6;
constexpr uint32_t OP_ROPE = 7;
constexpr uint32_t OP_ROUTER = 8;
constexpr uint32_t OP_ENGRAM = 9;
constexpr uint32_t OP_DENSE_MM = 10;
constexpr uint32_t OP_WIN_HALO = 11;

constexpr uint32_t FLAG_IDX_SCORE = 1;
constexpr uint32_t FLAG_IDX_FILTER = 2;
constexpr uint32_t FLAG_IDX_CAND_SRC = 4;
constexpr uint32_t FLAG_IDX_USE_CAND = 8;
constexpr uint32_t FLAG_IDX_DUMP_TILES = 16;

constexpr uint32_t FLAG_CMP_EMITS = 1;
constexpr uint32_t FLAG_ENG_DEQUANT = 1;
constexpr uint32_t FLAG_ENG_GATE = 2;
constexpr uint32_t FLAG_ENG_IMG_MASK = 4;

constexpr uint32_t D_IDX = 128;
constexpr uint32_t DT_IDX = 4;
constexpr uint32_t H_IDX = 32;
constexpr uint32_t QEXP_TILES = 64;
constexpr uint32_t MAX_IDX_ENTRIES = 8192;
constexpr uint32_t MAX_TOPK = 512;
constexpr uint32_t MAX_SURV_CAP = 1024;
constexpr uint32_t DEFAULT_TIE_STORM_LIMIT = 2048;
constexpr uint32_t PINNED_BLOCK_KEY = 0x10000u;
constexpr uint32_t INVALID_IDX = 0xFFFFFFFFu;

// ---- CB table for pattn_ops.cpp ----
constexpr uint32_t CB_OP_KVR = 0, OFF_OP_KVR = 0, PG_OP_KVR = 2048, NP_OP_KVR = 8;
constexpr uint32_t CB_OP_K = 1, OFF_OP_K = 16384, PG_OP_K = 2048, NP_OP_K = 8;
constexpr uint32_t CB_OP_QEXP = 2, OFF_OP_QEXP = 32768, PG_OP_QEXP = 2048, NP_OP_QEXP = 64;
constexpr uint32_t CB_OP_W = 3, OFF_OP_W = 163840, PG_OP_W = 2048, NP_OP_W = 1;
constexpr uint32_t CB_OP_S = 4, OFF_OP_S = 165888, PG_OP_S = 4096, NP_OP_S = 2;
constexpr uint32_t CB_OP_HEAD = 5, OFF_OP_HEAD = 174080, PG_OP_HEAD = 4096, NP_OP_HEAD = 2;
constexpr uint32_t CB_OP_PROD = 6, OFF_OP_PROD = 182272, PG_OP_PROD = 4096, NP_OP_PROD = 2;
constexpr uint32_t CB_OP_SCORE = 7, OFF_OP_SCORE = 190464, PG_OP_SCORE = 4096, NP_OP_SCORE = 2;
constexpr uint32_t CB_OP_FIN0 = 8, OFF_OP_FIN0 = 198656, PG_OP_FIN0 = 4096, NP_OP_FIN0 = 24;
constexpr uint32_t CB_OP_FIN1 = 9, OFF_OP_FIN1 = 296960, PG_OP_FIN1 = 4096, NP_OP_FIN1 = 8;
constexpr uint32_t CB_OP_FIN2 = 10, OFF_OP_FIN2 = 329728, PG_OP_FIN2 = 4096, NP_OP_FIN2 = 8;
constexpr uint32_t CB_OP_FOUT = 11, OFF_OP_FOUT = 362496, PG_OP_FOUT = 4096, NP_OP_FOUT = 24;
constexpr uint32_t CB_OP_GATES = 12, OFF_OP_GATES = 460800, PG_OP_GATES = 4096, NP_OP_GATES = 1;

// ---- Plain L1 regions in pattn_ops.cpp arena ----
constexpr uint32_t OFF_OP_Q_RAW = 464896, SZ_OP_Q_RAW = 8192;
constexpr uint32_t OFF_OP_W_RAW = 473088, SZ_OP_W_RAW = 256;
constexpr uint32_t OFF_OP_CAND_BITS = 473344, SZ_OP_CAND_BITS = 4096;
constexpr uint32_t OFF_OP_SCORES_U16 = 477440, SZ_OP_SCORES_U16 = 45056;
constexpr uint32_t OFF_OP_KEYS_U16 = 522496, SZ_OP_KEYS_U16 = 45056;
constexpr uint32_t OFF_OP_SURV_BUF = 567552, SZ_OP_SURV_BUF = 8192;
constexpr uint32_t OFF_OP_RADIX = 575744, SZ_OP_RADIX = 4096;
constexpr uint32_t OFF_OP_BKEYS_U32 = 579840, SZ_OP_BKEYS_U32 = 16384;
constexpr uint32_t OFF_OP_TOPK_OUT = 596224, SZ_OP_TOPK_OUT = 8192;
constexpr uint32_t OFF_OP_CMP_STATE = 604416, SZ_OP_CMP_STATE = 28672;
constexpr uint32_t OFF_OP_ENG_RAW = 633088, SZ_OP_ENG_RAW = 16384;
constexpr uint32_t OFF_OP_ENG_BF16 = 649472, SZ_OP_ENG_BF16 = 32768;
constexpr uint32_t OFF_OP_PARAMS = 682240, SZ_OP_PARAMS = 4096;
constexpr uint32_t OFF_OP_META = 686336, SZ_OP_META = 1024;
constexpr uint32_t OFF_OP_SYNC = 687360, SZ_OP_SYNC = 1024;
constexpr uint32_t OP_ARENA_BYTES = 688384;

// ---- Sub-offsets inside OFF_OP_CMP_STATE (16 KB) ----
constexpr uint32_t SUB_CMP_KV_STATE = 0;        // fp32 [2, 512] = 4096 B
constexpr uint32_t SUB_CMP_SC_STATE = 4096;     // fp32 [2, 512] = 4096 B
constexpr uint32_t SUB_CMP_KC = 8192;           // fp32 [512] (or u16 kv_bf16[512]) = 2048 B
constexpr uint32_t SUB_CMP_SC = 10240;          // fp32 [512] = 2048 B
constexpr uint32_t SUB_CMP_NORM_W = 12288;      // fp32 [512] = 2048 B
constexpr uint32_t SUB_CMP_LATENT = 14336;      // u16 [512] = 1024 B
constexpr uint32_t SUB_CMP_POOLED_BF16 = 15360; // u16 [512] = 1024 B

// ---- Metadata indices in OFF_OP_META (u32 words) ----
constexpr uint32_t M_OP = 0;
constexpr uint32_t M_FLAGS = 1;
constexpr uint32_t M_ARG0 = 2;
constexpr uint32_t M_ARG1 = 3;
constexpr uint32_t M_ARG2 = 4;
constexpr uint32_t M_ARG3 = 5;
constexpr uint32_t M_ARG4 = 6;
constexpr uint32_t M_ARG5 = 7;
constexpr uint32_t M_ARG6 = 8;

// ---- Sync / telemetry indices in OFF_OP_SYNC (u32 words) ----
constexpr uint32_t W_OP_DONE_BR = 8, W_OP_DONE_NC = 9, W_OP_DONE_TR0 = 10, W_OP_DONE_TR1 = 11, W_OP_DONE_TR2 = 12;
constexpr uint32_t W_OP_DIAG = 16;
constexpr uint32_t W_OP_ECHO = 24;
constexpr uint32_t W_FILT_N_VALID = 40;
constexpr uint32_t W_FILT_K_SEL = 41;
constexpr uint32_t W_FILT_THETA = 42;
constexpr uint32_t W_FILT_COMPACTIONS = 43;
constexpr uint32_t W_FILT_TIES_AT_THETA = 44;
constexpr uint32_t W_FILT_TIE_STORM_TRIG = 45;
constexpr uint32_t W_FILT_TOTAL_SURV = 46;
constexpr uint32_t W_FILT_N_BLK = 47;
constexpr uint32_t W_CMP_OWNER = 48;
constexpr uint32_t W_CMP_LSLOT = 49;
constexpr uint32_t W_CMP_ENTRY = 50;

// ---- Runtime args for pattn_ops.cpp DM RISCs ----
constexpr uint32_t OP_RT_EPOCH = 0;
constexpr uint32_t OP_RT_ARENA = 1;
constexpr uint32_t OP_RT_IK_ADDR = 2;
constexpr uint32_t OP_RT_OUT_ADDR = 3;
constexpr uint32_t OP_RT_DEADMAN = 4;
constexpr uint32_t OP_RT_COUNT = 5;

// ---- Tile index helpers ----
constexpr uint32_t f32_tile_off(uint32_t r, uint32_t c) {
    return (((r >> 4) * 2u + (c >> 4)) * 256u + (r & 15u) * 16u + (c & 15u)) * 4u;
}
constexpr uint32_t f32_t16_off(uint32_t r, uint32_t c) {
    return (((c >> 4) * 256u) + (r & 15u) * 16u + (c & 15u)) * 4u;
}
constexpr uint32_t bf16_tile_idx(uint32_t r, uint32_t c) {
    return ((r >> 4) * 2u + (c >> 4)) * 256u + (r & 15u) * 16u + (c & 15u);
}
constexpr uint16_t score_to_key16(uint16_t b) {
    if (b == 0x8000u) {
        b = 0u;
    }
    return (b & 0x8000u) ? static_cast<uint16_t>(~b) : static_cast<uint16_t>(b | 0x8000u);
}

}  // namespace pattn
