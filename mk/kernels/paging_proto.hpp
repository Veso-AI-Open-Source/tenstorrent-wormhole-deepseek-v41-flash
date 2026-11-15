// SPDX-License-Identifier: Apache-2.0
// mk41 paging transport protocol v1 — DEVICE side (Wormhole b0, tt-metal v0.81).
// Host mirror: mk/engine/paging_proto.py. Change both files together (q02s gates the pair on ttsim).
//
// Records (DESIGN 3.6, concrete v1 layout fixed by stage q02s):
//   One record = one 128 B socket page (D2H: device -> host; H2D: host -> device token records).
//   w0 magic | w1 kind | w2 seq (+1 per record, from 1) | w3 token | w4 (layer | n << 16) for D2H,
//   (nl | k << 8 | p << 16 | flags << 24) for H2D | w5..w30 payload | w31 rec_crc(w0..w30).
//   REQUEST payload: up to MAX_ENTRIES entries of 2 words:
//     e0 = kind | layer << 8 | expert << 16   e1 = slot | gen << 16        (field widths as DESIGN 3.6)
//   (13 entries + CRC per page instead of the design's 14 without CRC: a corrupted record is caught.)
//   READY[s] (16 B, host-written only, one 16 B L1 line per slot):
//     w0 gen (u16, never 0) | w1 layer << 16 | expert | w2 req_seq (seq of the REQUEST page that created the job)
//     w3 ready_xor(w0, w1, w2, key)   key = per-launch epoch (a stale READY of another launch fails the xor)
//   Device check order: w0 == expected gen -> xor (mismatch = torn write in flight: retry up to torn_max polls,
//   then ERR_TAG_XOR) -> (w1, w2) == expected (mismatch = ERR_TAG_MISMATCH). Then the slot is consumed.
// k14 additions (stage k14_paging_sim, ADDITIVE: every q02s record keeps its layout; parsers ignore extra words):
//   * token record flag TOK_F_ROUTES (w4 bit 24): the token's picks/predictions are not inline; w5 = route-ring slot,
//     w6 = rec_crc-style CRC (CRC_SEED, rotl 5, + 0x9E3779B9) over the route table words, which the host wrote into
//     the S core's route ring before the record (sample-before-ack, T010). Needed when nl*(k+p) > TOK_U16_MAX.
//   * ERROR codes ERR_DIR_HASH (a replica's directory hash differs: DESIGN 3.3 / I6) and ERR_INVARIANT (a policy or
//     controller invariant failed: pc_policy.h PC_INV_*); ERROR payload words 9, 10 (r[14], r[15]) = details.
//   * CONSUMED payload words 8..10 (r[13..15]): pick index, layer-step seq, pick class (pc_policy.h PC_HIT/MISS/PROMOTED).
//   * HELLO payload words 16..19 (r[21..24]): nslot, initial full table hash, S cores, consumers.
//   * STOPPED payload words 16..19 (r[21..24]): final full hash, hash checkpoints, pc_check runs, consumers stopped.
#pragma once

#include <cstdint>

namespace mkp {

constexpr uint32_t REC_BYTES = 128;
constexpr uint32_t REC_WORDS = REC_BYTES / 4;
constexpr uint32_t REC_PAYLOAD0 = 5;
constexpr uint32_t REC_CRC_W = REC_WORDS - 1;
constexpr uint32_t MAX_ENTRIES = 13;            // (REC_CRC_W - REC_PAYLOAD0) / 2
constexpr uint32_t TOK_U16_MAX = 52;            // nl * (k + p) u16 values in one token record (w5..w30)

constexpr uint32_t TOK_MAGIC = 0x544F4B31u;     // 'TOK1'
constexpr uint32_t REC_MAGIC = 0x4D4B5231u;     // 'MKR1'
constexpr uint32_t READY_SALT = 0x52445931u;    // 'RDY1'
constexpr uint32_t CRC_SEED = 0x6D6B3431u;      // 'mk41'
constexpr uint32_t STOP_MAGIC = 0x53544F50u;    // 'STOP'
constexpr uint32_t STATE_BOOT = 0x424F4F54u;    // 'BOOT'
constexpr uint32_t STATE_RUN = 0x52554E21u;     // 'RUN!'
constexpr uint32_t STATE_DONE = 0x444F4E45u;    // 'DONE'
constexpr uint32_t CANARY = 0xC0A7C0DEu;
constexpr uint32_t STREAM_DONE = 0x5D0E0000u;   // | streamer index
constexpr uint32_t DIR_NONE = 0xFFFFu;

// H2D token record kinds; token record flags (w4 bits 24..31)
constexpr uint32_t TOK_TOKEN = 1, TOK_STOP = 2;
constexpr uint32_t TOK_F_ROUTES = 1;
// D2H record kinds
constexpr uint32_t R_HELLO = 1, R_REQUEST = 2, R_CONSUMED = 3, R_ERROR = 4, R_TIMEOUT = 5, R_STOPPED = 6;
// REQUEST entry kinds (DESIGN 3.6)
constexpr uint32_t E_DEMAND = 1, E_PREFETCH = 2, E_PROMOTE = 3, E_CANCEL = 4;
// ERROR codes
constexpr uint32_t ERR_TAG_MISMATCH = 1, ERR_TAG_XOR = 2, ERR_TIMEOUT_ABORT = 3, ERR_TOKEN_BAD = 4,
                   ERR_NO_VICTIM = 5, ERR_D2H_STALL = 6, ERR_CONFIG = 7, ERR_DIR_HASH = 8, ERR_INVARIANT = 9;
// exit reasons (ctrl[C_REASON], STOPPED payload[0])
constexpr uint32_t X_STOP_DOORBELL = 1, X_STOP_RECORD = 2, X_ERROR = 3, X_DEADMAN = 4;
// slot states / creating kinds
constexpr uint32_t S_FREE = 0, S_LOADING = 1, S_VALID = 2;
constexpr uint32_t K_NONE = 0, K_DEMAND = 1, K_PREFETCH = 2;

// CTRL block (uint32 words in the S core's L1). Host-written: words 0..3 (one 16 B line). Device-written: 4..47.
// Streamer DONE lines: 64 + 4 i (16 B each, NoC-written by streamer i). Canaries: 48..63 (host writes CANARY ^ i).
constexpr uint32_t C_STOP = 0, C_HOST1 = 1;
constexpr uint32_t C_STATE = 4, C_REASON = 5, C_ERRCODE = 6, C_TOKENS = 7, C_RECORDS = 8, C_CONSUMED = 9,
                   C_HITS = 10, C_DEMANDS = 11, C_PREFETCHES = 12, C_CANCELS = 13, C_PROMOTES = 14, C_TORN = 15,
                   C_TIMEOUTS = 16, C_SPIN = 17, C_T0_LO = 18, C_T0_HI = 19, C_LAST_TOKSEQ = 20,
                   C_STREAM_STOPPED = 21, C_CANARY_OK = 22, C_D2H_WAITS = 23, C_LAT_MAX = 24, C_LAT_SUM = 25,
                   C_CONS_CYC = 26, C_STEP = 27, C_T1_LO = 28, C_T1_HI = 29, C_ERRSLOT = 30, C_D2H_DROPS = 31;
constexpr uint32_t C_D2H_BLOCKED = 32;          // record kind being pushed while the D2H FIFO is full, else 0
constexpr uint32_t C_STOPLINE = 40;             // 4 words: 16 B source line for the NoC STOP write to streamers
constexpr uint32_t C_CANARY0 = 48, N_CANARY = 16;
constexpr uint32_t C_STREAM_DONE0 = 64, MAX_STREAMERS = 16;
constexpr uint32_t CTRL_WORDS = 128;

// Streamer mailbox (uint32 words in each streamer core's L1). Word 0 line: STOP (S core or host).
constexpr uint32_t M_STOP = 0;
constexpr uint32_t M_STATE = 4, M_REASON = 5, M_PASSES = 6, M_PAGES = 7, M_BAD = 8, M_BAD_PAGE = 9, M_BAD_W0 = 10,
                   M_BAD_WL = 11, M_BLOCKS = 12, M_T0_LO = 13, M_T1_LO = 14;
constexpr uint32_t M_DONE_LINE = 16;            // 16 B staging line sent to the S core's DONE slot
constexpr uint32_t MBOX_WORDS = 32;

inline __attribute__((always_inline)) uint32_t rotl(uint32_t x, uint32_t r) { return (x << r) | (x >> (32u - r)); }

template <typename P>
inline uint32_t rec_crc(P w) {
    uint32_t h = CRC_SEED;
    for (uint32_t i = 0; i < REC_CRC_W; i++) {
        h = rotl(h ^ w[i], 5) + 0x9E3779B9u;
    }
    return h;
}

inline __attribute__((always_inline)) uint32_t ready_xor(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t key) {
    return w0 ^ rotl(w1, 7) ^ rotl(w2, 19) ^ key ^ READY_SALT;
}

inline __attribute__((always_inline)) uint32_t next_gen(uint32_t g) {
    g = (g + 1u) & 0xFFFFu;
    return g ? g : 1u;
}

}  // namespace mkp
