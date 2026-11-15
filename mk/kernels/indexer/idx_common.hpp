// mk41 decode indexer + compressor (stages k12_indexer_sim, k13_indexer_cards): shared constants for the 10-core
// program (W0..W7 shard scorers, Q compressor/splitter/appender, S 8-list top-k & candidate-block merger),
// C-core in-kernel 1x8 ring AG (idx_c_ag.cpp), and idx_host.py.
// idx_host.py parses `constexpr uint32_t NAME = value;` lines of THIS file as single source of truth.
#pragma once
#include <cstdint>

namespace idx {

// ---- cores and roles (c04_plan.json chip 1: W0..W7 = 0..7, Q = 8, S = 9) ----
constexpr uint32_t N_W = 8;
constexpr uint32_t CORE_Q = 8;
constexpr uint32_t CORE_S = 9;
constexpr uint32_t N_CORES = 10;

constexpr uint32_t ROLE_W = 1;
constexpr uint32_t ROLE_Q = 2;
constexpr uint32_t ROLE_S = 4;

// ---- operation flags in OFF_META[M_OP] ----
constexpr uint32_t FLAG_SCORE = 1;
constexpr uint32_t FLAG_CAND_SRC = 2;
constexpr uint32_t FLAG_USE_CAND = 4;
constexpr uint32_t FLAG_COMPRESS = 8;
constexpr uint32_t FLAG_APPEND_IK = 16;
constexpr uint32_t FLAG_DUMP_DRAM = 32;
constexpr uint32_t FLAG_AG8 = 64;
constexpr uint32_t FLAG_SYNTH_1M = 128;

// ---- dimensions & limits ----
constexpr uint32_t D_IDX = 128;
constexpr uint32_t DT_IDX = 4;                // D_IDX / 32
constexpr uint32_t H_IDX = 32;
constexpr uint32_t QEXP_TILES = 64;           // 16 * DT_IDX (8 hi residues + 8 lo residues per 32-dim tile)
constexpr uint32_t MAX_LOCAL = 4096;          // max local entries per shard (8 * 4096 = 32768 global entries)
constexpr uint32_t MAX_LOCAL_BLOCKS = 512;    // MAX_LOCAL / 8
constexpr uint32_t MAX_TOPK = 512;
constexpr uint32_t BLOCK_SIZE = 8;
constexpr uint32_t PINNED_BLOCK_KEY = 0x10000u;
constexpr uint32_t INVALID_IDX = 0xFFFFFFFFu;

// ---- CB table (bound to the sharded L1 arena tensor on all 10 cores) ----
constexpr uint32_t CB_KVR = 0, OFF_KVR = 0, PG_KVR = 2048, NP_KVR = 8;               // bf16 rows (2*DT pages double-buf)
constexpr uint32_t CB_K = 1, OFF_K = 16384, PG_K = 2048, NP_K = 4;                   // bf16 32x32 tilized K
constexpr uint32_t CB_QEXP = 2, OFF_QEXP = 24576, PG_QEXP = 2048, NP_QEXP = 64;      // bf16 32x32 residue-split Q
constexpr uint32_t CB_W = 3, OFF_W = 155648, PG_W = 2048, NP_W = 1;                  // bf16 32x32 head weights w[h]
constexpr uint32_t CB_S = 4, OFF_S = 157696, PG_S = 4096, NP_S = 2;                  // fp32 32x32 raw S
constexpr uint32_t CB_HEAD = 5, OFF_HEAD = 165888, PG_HEAD = 4096, NP_HEAD = 2;      // fp32 32x32 rne_bf16(S)
constexpr uint32_t CB_PROD = 6, OFF_PROD = 174080, PG_PROD = 4096, NP_PROD = 2;      // fp32 32x32 rne_bf16(relu(head)*w)
constexpr uint32_t CB_SCORE = 7, OFF_SCORE = 182272, PG_SCORE = 4096, NP_SCORE = 2;  // fp32 32x32 row 0 = score
constexpr uint32_t CB_CMP_IN = 8, OFF_CMP_IN = 190464, PG_CMP_IN = 4096, NP_CMP_IN = 5;   // fp32 u2d compressor inputs
constexpr uint32_t CB_CMP_OUT = 9, OFF_CMP_OUT = 210944, PG_CMP_OUT = 4096, NP_CMP_OUT = 3; // fp32 compressor outputs

// ---- plain L1 regions in the arena ----
constexpr uint32_t OFF_QEXP_BUILD = 223232, SZ_QEXP_BUILD = 131072;     // Q core: 64 bf16 tiles built before bcast
constexpr uint32_t OFF_W_BUILD = 354304, SZ_W_BUILD = 2048;             // Q core: 1 bf16 W tile built before bcast
constexpr uint32_t OFF_Q_RAW = 356352, SZ_Q_RAW = 8192;                 // Q core: [32, 128] u16 raw q
constexpr uint32_t OFF_W_RAW = 364544, SZ_W_RAW = 256;                  // Q core: [32] u16 raw w
constexpr uint32_t OFF_CAND_BITS = 364800, SZ_CAND_BITS = 4096;         // W cores: uint8_t[4096] input cand_blocks
constexpr uint32_t OFF_SCORES_U16 = 368896, SZ_SCORES_U16 = 8192;       // W cores: uint16_t[4096] local bf16 scores
constexpr uint32_t OFF_KEYS_U16 = 377088, SZ_KEYS_U16 = 8192;           // W cores: uint16_t[4096] local u16 keys
constexpr uint32_t OFF_BKEYS_U32 = 385280, SZ_BKEYS_U32 = 2048;         // W cores: uint32_t[512] local block keys
constexpr uint32_t OFF_RADIX = 387328, SZ_RADIX = 4096;                 // W/S cores: hist_hi[257] + hist_lo[256]
constexpr uint32_t OFF_LOCAL_TOPK = 391424, SZ_LOCAL_TOPK = 4096;       // W cores: uint32_t[512][2] (key, global_idx)
constexpr uint32_t OFF_LOCAL_BLOCKS = 395520, SZ_LOCAL_BLOCKS = 4096;   // W cores: uint32_t[512][2] (bk, block_idx)
constexpr uint32_t OFF_S_LISTS = 399616, SZ_S_LISTS = 32768;            // S core: 8 * 4096 B local top-k lists
constexpr uint32_t OFF_S_BLISTS = 432384, SZ_S_BLISTS = 32768;          // S core: 8 * 4096 B local block lists
constexpr uint32_t OFF_S_TIES = 465152, SZ_S_TIES = 16384;              // S core: uint32_t[4096] tie scratch
constexpr uint32_t OFF_GLOBAL_TOPK = 481536, SZ_GLOBAL_TOPK = 2048;     // S core: uint32_t[512] sorted selected idxs
constexpr uint32_t OFF_CAND_OUT = 483584, SZ_CAND_OUT = 4096;           // S core: uint8_t[4096] output cand_blocks
constexpr uint32_t OFF_CMP_KV_STATE = 487680, SZ_CMP_KV_STATE = 4096;   // Q core: [2, 512] fp32 kv_state
constexpr uint32_t OFF_CMP_SC_STATE = 491776, SZ_CMP_SC_STATE = 4096;   // Q core: [2, 512] fp32 sc_state
constexpr uint32_t OFF_CMP_KC = 495872, SZ_CMP_KC = 2048;               // Q core: [512] fp32 kc
constexpr uint32_t OFF_CMP_SC = 497920, SZ_CMP_SC = 2048;               // Q core: [512] fp32 sc
constexpr uint32_t OFF_CMP_KV_BF16 = 499968, SZ_CMP_KV_BF16 = 1024;     // Q core: [512] u16 kv_bf16 (r1)
constexpr uint32_t OFF_CMP_NORM_W = 500992, SZ_CMP_NORM_W = 2048;       // Q core: [512] fp32 norm_w
constexpr uint32_t OFF_CMP_POOLED = 503040, SZ_CMP_POOLED = 2048;       // Q core: [512] fp32 pooled out
constexpr uint32_t OFF_CMP_POOLED_BF16 = 505088, SZ_CMP_POOLED_BF16 = 1024; // Q core: [512] u16 pooled_bf16 out
constexpr uint32_t OFF_CMP_LATENT = 506112, SZ_CMP_LATENT = 1024;       // Q core: [512] u16 latent out
constexpr uint32_t OFF_APPEND_ROW = 507136, SZ_APPEND_ROW = 512;        // Q core: [256] u16 ik row to append
constexpr uint32_t OFF_APPEND_LAND = 507648, SZ_APPEND_LAND = 512;      // W cores: [256] u16 landed ik row
constexpr uint32_t OFF_APPEND_META = 508160, SZ_APPEND_META = 64;       // Q core: [0]=owner, [1]=local_slot, [2]=entry
constexpr uint32_t OFF_META = 508224, SZ_META = 256;                    // all cores: M_* launch parameters
constexpr uint32_t OFF_SYNC = 508480, SZ_SYNC = 256;                    // all cores: W_* sync words
constexpr uint32_t ARENA_BYTES = 508928;

// ---- OFF_META word indices (written by host before launch, read by all 5 RISCs) ----
constexpr uint32_t M_OP = 0;                  // FLAG_* bitmask
constexpr uint32_t M_NC = 1;                  // total compressed entries n_c
constexpr uint32_t M_K = 2;                   // top-k target (e.g. 512)
constexpr uint32_t M_TOPK_BLOCKS = 3;         // candidate pool topk_blocks (e.g. 2048)
constexpr uint32_t M_NTILES = 4;              // 32-key tiles on this W shard (>= 1 when FLAG_SCORE)
constexpr uint32_t M_NLOCAL = 5;              // valid local slots on this W shard: count of l with global_index(c,l) < n_c
constexpr uint32_t M_MAX_LOCAL = 6;           // DRAM ik stride per shard (pages per shard in ik_dram)
constexpr uint32_t M_MAX_TILES = 7;           // DRAM out stride per shard (32-key tiles per shard in out_dram)
constexpr uint32_t M_CMP_RATIO = 8;           // compressor ratio (2 or 1)
constexpr uint32_t M_CMP_D = 9;               // compressor head_dim D (256 in f03)
constexpr uint32_t M_CMP_EMITS = 10;          // 1 if compressor emits a latent this step, else 0
constexpr uint32_t M_START_POS = 11;          // token start_pos
constexpr uint32_t M_CMP_INV_D = 12;          // fp32 bits of 1.0f / D
constexpr uint32_t M_CMP_EPS = 13;            // fp32 bits of 1e-20f
constexpr uint32_t M_APPEND_ENTRY = 14;       // global entry j for ik append
constexpr uint32_t M_APPEND_D = 15;           // row width in bf16 elements for ik append
constexpr uint32_t M_SCORE_EPOCH = 16;        // 1-based counter of FLAG_SCORE launches
constexpr uint32_t M_APPEND_EPOCH = 17;       // 1-based counter of FLAG_APPEND_IK launches on this owner
constexpr uint32_t M_CHIP_ID = 18;            // chip coordinate 0..7 in FLAG_AG8 mode
constexpr uint32_t M_C_XY = 19;               // NoC virtual xy (x | (y << 16)) of C core (0,6)
constexpr uint32_t M_SYNTH_EPOCH = 20;        // 1-based counter of FLAG_SYNTH_1M launches
constexpr uint32_t M_AG_TARGET = 21;          // cumulative W_AG_CNT target on S core in FLAG_AG8 mode

// ---- OFF_SYNC word indices ----
constexpr uint32_t W_Q_CNT = 0;               // W cores: += 1 per launch from Q core when Q_exp + W landed
constexpr uint32_t W_LIST_CNT = 1;            // S core: += 1 per W core per launch (8 senders)
constexpr uint32_t W_APPEND_CNT = 2;          // W owner core: += 1 when Q core lands appended ik row
constexpr uint32_t W_NSEL_OUT = 4;            // S core: number of selected global indices
constexpr uint32_t W_NBLK_OUT = 5;            // S core: number of selected candidate blocks
constexpr uint32_t W_LOCAL_K = 6;             // W cores: number of local selected top-k entries
constexpr uint32_t W_LOCAL_BK = 7;            // W cores: number of local selected candidate blocks
constexpr uint32_t W_DONE_BR = 8, W_DONE_NC = 9, W_DONE_TR0 = 10, W_DONE_TR1 = 11, W_DONE_TR2 = 12;
constexpr uint32_t W_DIAG = 16;               // [16] 0xDEAD0000 | tag, [17] word, [18] target, [19] value
constexpr uint32_t W_ECHO = 24;               // [24] NC role, [25] NC n_tiles, [26] BR role, [27] BR op_flags
constexpr uint32_t W_STAMP = 32;              // [32..39] timestamps
constexpr uint32_t W_AG_CNT = 40;             // S core (16-B aligned): += 1 per list landed in FLAG_AG8; W0: synth done
constexpr uint32_t W_C_GO = 44;               // Q/S cores (16-B aligned): += 1 from C core after 8-chip READY barrier
constexpr uint32_t W_C_READY = 48;            // C core (16-B aligned): += 8 per launch across 1x8 ring
constexpr uint32_t W_C_SEM_W = 52;            // C core (16-B aligned): += 1 from local W core when staged
constexpr uint32_t W_C_LOCAL_DONE = 56;       // C core (16-B aligned): += 1 from local S core when merged
constexpr uint32_t W_C_DONE = 60;             // C core (16-B aligned): += 8 per launch across 1x8 ring

// ---- runtime args (DM RISCs; fixed count = RT_COUNT for every core, T086) ----
constexpr uint32_t RT_C = 0;                  // core index 0..9
constexpr uint32_t RT_ROLE = 1;               // ROLE_*
constexpr uint32_t RT_EPOCH = 2;              // 1-based launch counter on this rig
constexpr uint32_t RT_ARENA = 3;              // L1 arena base address
constexpr uint32_t RT_IK_ADDR = 4;            // DRAM ik tensor base address
constexpr uint32_t RT_OUT_ADDR = 5;           // DRAM intermediates tensor base address
constexpr uint32_t RT_DEADMAN = 6;            // cycle timeout
constexpr uint32_t RT_XY0 = 7;                // NoC virtual xy (x | (y << 16)) of cores 0..9
constexpr uint32_t RT_COUNT = RT_XY0 + N_CORES;

// ---- tile & key helpers ----
// fp32 32x32 tile byte offset of (row r, col c) in 4-face layout
constexpr uint32_t f32_tile_off(uint32_t r, uint32_t c) {
    return (((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15)) * 4;
}
// bf16 32x32 tile halfword (uint16_t) index of (row r, col c) in 4-face layout
constexpr uint32_t bf16_tile_idx(uint32_t r, uint32_t c) {
    return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15);
}
// Entry sharding (DESIGN 2.3): owner(j) = (j >> 3) & 7; global_index(chip, l) = ((l >> 3) << 6) | (chip << 3) | (l & 7)
constexpr uint32_t owner_of(uint32_t j) { return (j >> 3) & 7u; }
constexpr uint32_t local_index_of(uint32_t j) { return ((j >> 6) << 3) | (j & 7u); }
constexpr uint32_t global_index_of(uint32_t chip, uint32_t l) {
    return ((l >> 3) << 6) | (chip << 3) | (l & 7u);
}
// Order-preserving 16-bit key of a bf16 score: -0 -> +0, neg -> ~bits, non-neg -> bits | 0x8000
constexpr uint16_t score_to_key16(uint16_t b) {
    return (__builtin_expect(b <= 0x8000u, 1)) ? static_cast<uint16_t>(b | 0x8000u) : static_cast<uint16_t>(~b);
}
// Monotone 8-bit bucket for uint16_t key kv:
//   b = 0:      kv in [0x0000, 0xBF04)
//   b = 1..254: kv in [0xBF00 + (b << 2), 0xBF00 + ((b + 1) << 2))  (width = 4 keys)
//   b = 255:    kv in [0xC2FC, 0x10000)
constexpr uint32_t key_bucket8(uint32_t kv) {
    return (__builtin_expect((kv - 0xBF04u) < 0x03F8u, 1)) ? ((kv >> 2) - 0x2FC0u) : ((kv < 0xBF04u) ? 0u : 255u);
}
constexpr uint32_t bucket8_lo(uint32_t b) {
    return (b == 0u) ? 0u : (0xBF00u + (b << 2));
}

}  // namespace idx
