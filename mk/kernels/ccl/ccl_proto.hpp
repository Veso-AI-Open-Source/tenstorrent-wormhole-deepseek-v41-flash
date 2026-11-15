// mk41 in-kernel CCL protocol v1 (stage k06_ccl_sim). SINGLE SOURCE OF TRUTH for the L1 layout: the host side
// (mk/kernels/ccl/ccl_host.py) parses every `constexpr uint32_t NAME = VALUE;` line of this file, so keep one constant
// per line and plain integer (decimal / hex) values.
//
// WHAT IT IS (DESIGN 4.6 / 4.7 / D19): the decode collectives as one primitive = a one-shot all-gather on the 1x8
// FABRIC_1D_RING. Each chip's payload goes to every other chip ONCE as 1D chip-multicast fused write + atomic-inc
// packets (EAST start 1 range 4 = ring chips c+1..c+4, WEST start 1 range 3 = c-1..c-3; flush = true) into
// slot[src chip] of a landing buffer on the SAME core / L1 address of every chip (lockstep allocation). The receiver
// waits `count >= base + 7 x packets` on a FREE-RUNNING u32 counter with a wrap-safe compare ((int32_t)(a - b) >= 0),
// then (all-reduce) sums the 8 fp32 slots in FIXED CHIP ORDER 0..7 on the SFPU, so every chip gets the same bits.
//
// CORE ROLES per chip (c04 cells; logical coords, same virtual NoC xy on all 8 chips):
//   C  (0,6)  BRISC, ccl_c.cpp: the chip's ONLY fabric endpoint (both directions, D19). Serves a command ring that the
//             producers fill over the NoC; relays GO / TERM / DONE over the fabric.
//   H0 (1,1), H1 (1,2)  ccl_p.cpp ROLE 0 (BRISC) + ccl_sum.cpp (TRISC): all-reduce hubs. Each posts its 4 KB fp32
//             partial tile (one 32x32 fp32 tile) per iteration and sums the 8 landed tiles in chip order.
//   G  (1,7)  ccl_p.cpp ROLE 1 (BRISC): all-gather of variable payloads (16 B .. 4800 B, multi-chunk above CHUNK).
//
// COMMAND RING (C L1): N_PROD classes x RING_SLOTS slots of one mk41::CCmd (32 B, mk/engine/plan/mk41_plan.h, c04
// contract). Producer p, posting its command number w (free-running): wait CREDIT >= w - 1 (<= 2 commands in flight =
// its two staging slots), NoC-write the payload into C's STAGE[p][w & 1], NoC-write the CCmd into RING[p][w & 7],
// write barrier, then NoC atomic-inc C's WR[p]. C drains producers in fixed order 0..N_PROD-1; per command it sends the
// packets, flushes its NoC writes (payload + headers have left L1), bumps RD[p] and NoC atomic-incs the producer's
// CREDIT. Every counter is a free-running u32 (PREP sets the bases; wrap test = bases just below 2^32).
//
// SYNCHRONISATION (no host access to R chips while traffic is live, T085): GO: the host writes go_target into the
// COLLECTOR's (an L chip) C GO word after all 8 programs are launched; the collector multicasts +1 to the other C
// cores, every C core NoC-incs its producers' GO. TERM (termination-aware waits): host -> collector C TERM word ->
// fabric multicast +1 to every other C -> NoC +1 to every producer; every wait in every kernel polls its TERM word and
// leaves cleanly (TRISC gets a STOP control record, C closes its connections). DONE: each C, when its producers are
// done (LDONE), atomic-incs the collector's DONE (fabric unicast, shorter direction); the collector stays up (relaying
// a late TERM) until DONE reaches 8 per launch; the host polls only that L-chip word (which also clocks ttsim, T050).
// Every wait is also bounded by a cycle deadman (status DEAD, the kernel still closes and exits: no wedged board).
#pragma once
#include <cstdint>

namespace ccl {
constexpr uint32_t PROTO_VERSION = 1;
constexpr uint32_t N_CHIPS = 8;
constexpr uint32_t N_REMOTE = 7;
constexpr uint32_t RANGE_E = 4;
constexpr uint32_t RANGE_W = 3;
constexpr uint32_t N_PROD = 3;
constexpr uint32_t RING_SLOTS = 8;
constexpr uint32_t CMD_BYTES = 32;
constexpr uint32_t CHUNK_MAX = 4096;
constexpr uint32_t NITER_MAX = 16;
constexpr uint32_t BLK_BYTES = 91136;
constexpr uint32_t POISON = 0xDEAD0000;
constexpr uint32_t REC_MAGIC = 0x43434C31;
constexpr uint32_t DONE_MAGIC = 0x444F4E45;
constexpr uint32_t SEED_GOLD = 0x9E3779B9;
constexpr uint32_t FNV_BASIS = 0x811C9DC5;
constexpr uint32_t FNV_PRIME = 0x01000193;
constexpr uint32_t NONE = 0xFFFFFFFF;

// ---- common header of every core's shard (16-B line per word: written only by NoC atomics / one writer) ----
constexpr uint32_t OFF_TERM = 0x000;
constexpr uint32_t OFF_GO = 0x010;
constexpr uint32_t OFF_DONE = 0x030;
constexpr uint32_t OFF_LDONE = 0x040;
constexpr uint32_t OFF_CREDIT = 0x050;
constexpr uint32_t OFF_REC = 0x080;
constexpr uint32_t REC_WORDS = 32;
constexpr uint32_t HDR_ZERO_BYTES = 0x100;

// ---- C core ----
constexpr uint32_t OFF_RING = 0x100;
constexpr uint32_t OFF_WR = 0x400;
constexpr uint32_t OFF_RD = 0x440;
constexpr uint32_t OFF_CSTAT = 0x480;
constexpr uint32_t OFF_PKT_HDR = 0x500;
constexpr uint32_t PKT_HDR_SLOT = 64;
constexpr uint32_t N_PKT_HDR = 8;
constexpr uint32_t OFF_STAGE = 0x800;
constexpr uint32_t STAGE_H = 4096;
constexpr uint32_t STAGE_G = 4800;
constexpr uint32_t OFF_STAGE_H0 = 0x800;
constexpr uint32_t OFF_STAGE_H1 = 0x2800;
constexpr uint32_t OFF_STAGE_G = 0x4800;
constexpr uint32_t C_END = 0x6D80;

// ---- producer cores (H and G) ----
constexpr uint32_t OFF_CTRL = 0x100;
constexpr uint32_t CTRL_PAGE = 128;
constexpr uint32_t CTRL_PAGES = 4;
constexpr uint32_t OFF_CMD = 0x300;
constexpr uint32_t OFF_CNT0 = 0x340;
constexpr uint32_t OFF_CNT1 = 0x350;
constexpr uint32_t OFF_ROWS = 0x400;
constexpr uint32_t ROW_WORDS = 16;
constexpr uint32_t OFF_SCR = 0x800;
constexpr uint32_t OFF_LAND = 0x2000;
constexpr uint32_t SLOT_H = 4096;
constexpr uint32_t SLOT_G = 4800;
constexpr uint32_t OFF_OUT = 0x12000;
constexpr uint32_t OUT_PAGES = 2;
constexpr uint32_t OFF_RES = 0x14000;
constexpr uint32_t H_END = 0x16000;
constexpr uint32_t G_END = 0x14C00;

// ---- CB ids (H cores) ----
constexpr uint32_t CB_LAND = 0;
constexpr uint32_t CB_CTRL = 14;
constexpr uint32_t CB_OUT = 16;
constexpr uint32_t CTRL_SUM = 1;
constexpr uint32_t CTRL_STOP = 2;

// ---- record words (REC, 32 u32 at OFF_REC) ----
constexpr uint32_t R_MAGIC = 0;
constexpr uint32_t R_CHIP = 1;
constexpr uint32_t R_ROLE = 2;
constexpr uint32_t R_STAGE = 3;
constexpr uint32_t R_STATUS = 4;
constexpr uint32_t R_ITERS = 5;
constexpr uint32_t R_DEAD_TAG = 6;
constexpr uint32_t R_TERM_AT = 7;
constexpr uint32_t R_T0 = 8;
constexpr uint32_t R_T_GO = 9;
constexpr uint32_t R_T_END = 10;
constexpr uint32_t R_GO_SPINS = 11;
constexpr uint32_t R_WR = 12;
constexpr uint32_t R_CREDIT = 13;
constexpr uint32_t R_CREDIT_SPINS = 14;
constexpr uint32_t R_DONE = 15;
constexpr uint32_t R_CMDS0 = 16;
constexpr uint32_t R_CMDS1 = 17;
constexpr uint32_t R_CMDS2 = 18;
constexpr uint32_t R_PKTS = 19;
constexpr uint32_t R_RELAY = 20;
constexpr uint32_t R_DONE_SPINS = 21;
constexpr uint32_t R_LOOPS = 22;
constexpr uint32_t R_CONN = 23;
constexpr uint32_t R_HDR_B = 24;
constexpr uint32_t R_DONE_HOPS = 25;
constexpr uint32_t R_OUT_SPINS = 26;
constexpr uint32_t R_MODE = 27;

// roles / stages / status
constexpr uint32_t ROLE_C = 0;
constexpr uint32_t ROLE_H = 1;
constexpr uint32_t ROLE_G = 2;
constexpr uint32_t ST_START = 1;
constexpr uint32_t ST_OPEN = 2;
constexpr uint32_t ST_GO_WAIT = 3;
constexpr uint32_t ST_RUN = 4;
constexpr uint32_t ST_FINISH = 5;
constexpr uint32_t ST_DONE_WAIT = 6;
constexpr uint32_t ST_CLOSED = 7;
constexpr uint32_t ST_WAIT_LAND = 8;
constexpr uint32_t ST_WAIT_CREDIT = 9;
constexpr uint32_t ST_WAIT_OUT = 10;
constexpr uint32_t STATUS_RUNNING = 0;
constexpr uint32_t STATUS_OK = 1;
constexpr uint32_t STATUS_TERM = 2;
constexpr uint32_t STATUS_DEAD = 3;
constexpr uint32_t STATUS_CONN = 4;

// per-iteration row (16 u32 at OFF_ROWS + i * 64): [0..7] slot hashes, [8] result hash (H) / size (G), then
constexpr uint32_t W_TARGET = 9;
constexpr uint32_t W_CNT0 = 10;
constexpr uint32_t W_RELEASE = 11;
constexpr uint32_t W_SPINS = 12;
constexpr uint32_t W_T = 13;
constexpr uint32_t W_CSPINS = 14;
constexpr uint32_t W_FLAGS = 15;
constexpr uint32_t F_POSTED = 1;
constexpr uint32_t F_WAITED = 2;
constexpr uint32_t F_SUMMED = 4;
constexpr uint32_t F_DROPPED = 8;
constexpr uint32_t F_TERM = 16;
constexpr uint32_t F_DEAD = 32;

// payload generator regions (seed byte) and the H payload kinds
constexpr uint32_t RG_H = 1;
constexpr uint32_t RG_G = 2;
constexpr uint32_t KIND_RANDOM = 0;
constexpr uint32_t KIND_CANCEL = 1;

// ---- runtime-arg layout of ccl_c.cpp (fixed count, T086; fabric connection args appended at C_RT_FABRIC) ----
constexpr uint32_t CA_BASE = 0;
constexpr uint32_t CA_ME = 1;
constexpr uint32_t CA_K = 2;
constexpr uint32_t CA_GO = 3;
constexpr uint32_t CA_DONE = 4;
constexpr uint32_t CA_LDONE = 5;
constexpr uint32_t CA_NPROD = 6;
constexpr uint32_t CA_PXY0 = 7;
constexpr uint32_t CA_DEAD_LO = 10;
constexpr uint32_t CA_DEAD_HI = 11;
constexpr uint32_t CA_CHUNK = 12;
constexpr uint32_t CA_MYXY = 13;
constexpr uint32_t CA_FLAGS = 14;
constexpr uint32_t C_RT_FABRIC = 16;

// ---- runtime-arg layout of ccl_p.cpp (fixed count P_RT_COUNT) ----
constexpr uint32_t PA_BASE = 0;
constexpr uint32_t PA_ME = 1;
constexpr uint32_t PA_P = 2;
constexpr uint32_t PA_CXY = 3;
constexpr uint32_t PA_MYXY = 4;
constexpr uint32_t PA_NITER = 5;
constexpr uint32_t PA_ITER0 = 6;
constexpr uint32_t PA_GO = 7;
constexpr uint32_t PA_WR = 8;
constexpr uint32_t PA_CNT0 = 9;
constexpr uint32_t PA_CNT1 = 10;
constexpr uint32_t PA_DEAD_LO = 11;
constexpr uint32_t PA_DEAD_HI = 12;
constexpr uint32_t PA_DROP = 13;
constexpr uint32_t PA_KIND = 14;
constexpr uint32_t PA_CHUNK = 15;
constexpr uint32_t PA_NSIZES = 16;
constexpr uint32_t PA_SIZE0 = 17;
constexpr uint32_t PA_SLOT = 22;
constexpr uint32_t PA_STAGE = 23;
constexpr uint32_t PA_STAGE_SLOT = 24;
constexpr uint32_t PA_FLAGS = 25;
constexpr uint32_t P_RT_COUNT = 28;

// ---- runtime-arg layout of ccl_prep.cpp: [base, bytes, n_set, (off, val) x PREP_NSET] ----
constexpr uint32_t PREP_NSET = 24;
constexpr uint32_t PREP_RT_COUNT = 51;

// ---- tier S (k07_ccl_cards: 5 R hubs R0..R4 + G + C, up to 10 KB AG and 20 KB fp32 AR, 10^6 iters) ----
constexpr uint32_t N_PROD_S = 6;
constexpr uint32_t CHUNK_S = 5120;
constexpr uint32_t BLK_BYTES_S = 262144;
constexpr uint32_t OFF_READY = 0x020;
constexpr uint32_t OFF_WR_S = 0x900;
constexpr uint32_t OFF_RD_S = 0x980;
constexpr uint32_t OFF_PKT_HDR_S = 0xA00;
constexpr uint32_t N_PKT_HDR_S = 32;
constexpr uint32_t OFF_STAGE_S = 0x2000;
constexpr uint32_t STAGE_STRIDE_S = 0x6000;
constexpr uint32_t STAGE_SLOT_S = 0x3000;
constexpr uint32_t SLOT_G_S = 0x3000;
constexpr uint32_t OFF_SAMPLES_H = 0x18000;
constexpr uint32_t OFF_SAMPLES_G = 0x34000;
constexpr uint32_t NSAMP_MAX = 4096;
constexpr uint32_t KIND_BENCH = 2;
constexpr uint32_t KIND_BENCH_CANCEL = 3;
constexpr uint32_t CA_PXY3 = 14;
constexpr uint32_t CA_PXY4 = 15;
constexpr uint32_t R_T_GO_HI = 28;
constexpr uint32_t R_T_END_HI = 29;
constexpr uint32_t R_NSAMP = 30;
constexpr uint32_t R_HASH = 31;

// ---- device-side helpers (integer only; the host mirrors them in ccl_host.py) ----
inline uint32_t xs32(uint32_t x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}
inline uint32_t seed_of(uint32_t region, uint32_t k, uint32_t src, uint32_t p) {
    uint32_t s = SEED_GOLD ^ (region << 28) ^ (k << 12) ^ (src << 4) ^ p;
    return s ? s : 1u;
}
// fp32 bit pattern of an all-reduce partial word: 1/64 zero-exponent (denormal / +-0), 1/64 signed zero, the rest
// normal values with exponents 2^-15 .. 2^16 and random sign / mantissa (adversarial for the SFPU add: FTZ, zero sign,
// 31 binades of alignment shifts)
inline uint32_t f32_word(uint32_t x) {
    const uint32_t sel = (x >> 26) & 63u;
    if (sel == 0) {
        return x & 0x807FFFFFu;
    }
    if (sel == 1) {
        return x & 0x80000000u;
    }
    return (x & 0x807FFFFFu) | ((112u + ((x >> 21) & 31u)) << 23);
}
}  // namespace ccl

// Build tag: the host passes CCL_SRC_SHA (sha of every CCL source) as a define, which (1) changes the kernel hash
// whenever a source changes (the JIT builds each hash once per process: a long-lived sim session would otherwise run
// stale binaries) and (2) names this function in the ELF symbol table, so the runner finds exactly the builds of the
// current sources in the JIT cache (binary sizes for T085, the fabric-symbol scan of single_fabric_endpoint).
#ifdef CCL_SRC_SHA
#define CCL_CAT_(a, b) a##b
#define CCL_CAT(a, b) CCL_CAT_(a, b)
#define CCL_TAG_FN CCL_CAT(ccl_tag_, CCL_SRC_SHA)
extern "C" __attribute__((noinline, used)) void CCL_TAG_FN() { asm volatile(""); }
#else
#define CCL_TAG_FN()
#endif
