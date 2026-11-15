// mk41 pf05_pgemm_ccl_sim / pf06_pgemm_ccl_cards: shared protocol, L1 layout, op codes, and deterministic generators.
// Single source of truth parsed by pgemm_host.py and included by pgemm_{prep,c,ccl,sum,g_dm,g_tr}.cpp.
#pragma once
#include <cstdint>

namespace pgemm {

// ---- Mesh & collective geometry ----
constexpr uint32_t N_CHIPS = 8;
constexpr uint32_t N_REMOTE = 7;
constexpr uint32_t RANGE_E = 4;
constexpr uint32_t RANGE_W = 3;
constexpr uint32_t N_PROD = 4;       // CCL producers using C: 0=RS, 1=AG, 2=EMB, 3=L20
constexpr uint32_t N_LOCAL = 6;      // Local workers reporting LDONE to C: RS, AG, EMB, L20, G0, G1
constexpr uint32_t RING_CAP = 16;    // CCmd slots per producer ring on C (power of 2)
constexpr uint32_t RING_MASK = 15;
constexpr uint32_t CHUNK_MAX = 3072; // Max bytes per multi-chunk AG packet (<= 4352 B WH fabric payload)
constexpr uint32_t STAGE_BYTES = 4096;
constexpr uint32_t SLOT_CCL = 4096;  // 1024 fp32 words (RS) or up to 4 KB per chip slot (AG/EMB/L20)
constexpr uint32_t TILE_WORDS = 1024;
constexpr uint32_t N_HDR = 16;       // Fabric packet header slots on C
constexpr uint32_t HDR_BYTES = 64;

// ---- Producer IDs (p = 0..3) and core roles ----
constexpr uint32_t PROD_RS = 0;
constexpr uint32_t PROD_AG = 1;
constexpr uint32_t PROD_EMB = 2;
constexpr uint32_t PROD_L20 = 3;

constexpr uint32_t ROLE_C = 0;
constexpr uint32_t ROLE_RS = 1;
constexpr uint32_t ROLE_AG = 2;
constexpr uint32_t ROLE_EMB = 3;
constexpr uint32_t ROLE_L20 = 4;
constexpr uint32_t ROLE_G0 = 5;
constexpr uint32_t ROLE_G1 = 6;

// ---- CCmd op codes (w0 low byte) ----
constexpr uint32_t CMD_AG_MCAST = 1;      // 1D ring multicast east 4 / west 3 + fused atomic inc
constexpr uint32_t CMD_UNICAST = 2;       // 1D ring unicast to dst_chip ((w0 >> 16) & 0xFF) + fused atomic inc

// ---- TRISC control op codes ----
constexpr uint32_t OP_STOP = 1;
constexpr uint32_t OP_RS_SUM = 2;         // pgemm_sum.cpp: fixed chip-order 0..7 fp32 SFPU sum
constexpr uint32_t OP_G_STD = 3;          // pgemm_g_tr.cpp: HiFi3 fp8img x bf16 -> fp32 Dst -> fp32/bf16 out
constexpr uint32_t OP_G_SPLIT = 4;        // pgemm_g_tr.cpp: HiFi2 bf16 x (x_hi, x_lo) -> SFPU fp32 sum or parts
constexpr uint32_t OP_G_MHC = 5;          // pgemm_g_tr.cpp: HiFi2 (Fh, Fl) x (x_hi, x_lo) -> SFPU (D0+D1)+(D2+D3)

// ---- L1 block layout (256 KB per core in ORDER = [C, RS, AG, EMB, L20, G0, G1]) ----
constexpr uint32_t BLK_BYTES = 0x40000;   // 262,144 B
constexpr uint32_t WIN_HEADER = 0x00800;  // First 2 KB on every core holds counters + REC + ROWS (fast R-chip readback)

constexpr uint32_t OFF_TERM = 0x0000;
constexpr uint32_t OFF_GO = 0x0010;
constexpr uint32_t OFF_DONE = 0x0020;
constexpr uint32_t OFF_LDONE = 0x0030;
constexpr uint32_t OFF_CNT0 = 0x0040;
constexpr uint32_t OFF_CNT1 = 0x0050;
constexpr uint32_t OFF_CREDIT = 0x0060;
constexpr uint32_t OFF_REC = 0x0080;      // 32 u32 words (128 B)
constexpr uint32_t OFF_WR = 0x0100;       // C core: 4 x 16 B producer write pointers
constexpr uint32_t OFF_RD = 0x0140;       // C core: 4 x 16 B consumer read pointers
constexpr uint32_t OFF_ROWS = 0x0200;     // 48 rows x 8 u32 words (32 B) = 1536 B (0x0200 .. 0x0800)
constexpr uint32_t ROW_WORDS = 8;
constexpr uint32_t ROW_BYTES = 32;
constexpr uint32_t MAX_ROWS = 48;

// ---- C core layout (above 0x0800) ----
constexpr uint32_t OFF_HDR = 0x0800;      // 16 x 64 B = 1024 B
constexpr uint32_t OFF_RING = 0x1000;     // 4 x 16 x 32 B = 2048 B
constexpr uint32_t RING_STRIDE = 512;     // 16 x 32 B per producer
constexpr uint32_t OFF_STAGE = 0x2000;    // 4 producers x 2 parity slots x 4096 B = 32 KB (0x2000 .. 0xA000)
constexpr uint32_t STAGE_PROD_STRIDE = 8192;
constexpr uint32_t C_END = 0xA000;

// ---- CCL producer/reducer core layout (RS, AG, EMB, L20; above 0x0800) ----
constexpr uint32_t OFF_SRC = 0x1000;      // 4 KB streaming source slot (no full-input intermediate buffer!)
constexpr uint32_t OFF_LAND = 0x2000;     // 2 parity banks x 8 chips x 4096 B = 64 KB (0x2000 .. 0x12000)
constexpr uint32_t OFF_CTRL = 0x12000;    // 4 pages x 128 B = 512 B (CB_CTRL on RS)
constexpr uint32_t OFF_OUT = 0x13000;     // 2 pages x 4096 B = 8192 B (CB_OUT on RS)
constexpr uint32_t OFF_RES = 0x15000;     // 8 slots x 4096 B = 32 KB (0x15000 .. 0x1D000) verified outputs
constexpr uint32_t CCL_END = 0x1D000;

// ---- DENSE_GEMM worker core layout (G0, G1; above 0x0800) ----
constexpr uint32_t OFF_GW = 0x01000;      // CB 0: 8 pages x 2048 B = 16 KB (32x32 bf16 weights)
constexpr uint32_t OFF_GX0 = 0x05000;     // CB 1: 4 pages x 2048 B = 8 KB (32x32 bf16 act)
constexpr uint32_t OFF_GX1 = 0x07000;     // CB 2: 4 pages x 1024 B = 4 KB (16x32 bf16 act)
constexpr uint32_t OFF_GX2 = 0x08000;     // CB 3: 4 pages x 128 B = 512 B (2x32 bf16 act)
constexpr uint32_t OFF_GX3 = 0x08200;     // CB 4: 4 pages x 64 B = 256 B (1x32 bf16 act)
constexpr uint32_t OFF_GXLO0 = 0x09000;   // CB 5: 4 pages x 2048 B = 8 KB (32x32 bf16 x_lo)
constexpr uint32_t OFF_GXLO1 = 0x0B000;   // CB 6: 4 pages x 1024 B = 4 KB (16x32 bf16 x_lo)
constexpr uint32_t OFF_GXLO2 = 0x0C000;   // CB 7: 4 pages x 128 B = 512 B (2x32 bf16 x_lo)
constexpr uint32_t OFF_GXLO3 = 0x0C200;   // CB 8: 4 pages x 64 B = 256 B (1x32 bf16 x_lo)
constexpr uint32_t OFF_GCTRL = 0x0C400;   // CB 14: 4 pages x 128 B = 512 B (1x32 u32 ctrl)
constexpr uint32_t OFF_GO32_0 = 0x0D000;  // CB 16: 4 pages x 4096 B = 16 KB (32x32 fp32 out)
constexpr uint32_t OFF_GO32_1 = 0x11000;  // CB 17: 4 pages x 2048 B = 8 KB (16x32 fp32 out)
constexpr uint32_t OFF_GO32_2 = 0x13000;  // CB 18: 4 pages x 256 B = 1 KB (2x32 fp32 out)
constexpr uint32_t OFF_GO32_3 = 0x13400;  // CB 19: 4 pages x 128 B = 512 B (1x32 fp32 out)
constexpr uint32_t OFF_GO16_0 = 0x14000;  // CB 20: 4 pages x 2048 B = 8 KB (32x32 bf16 out)
constexpr uint32_t OFF_GO16_1 = 0x16000;  // CB 21: 4 pages x 1024 B = 4 KB (16x32 bf16 out)
constexpr uint32_t OFF_GO16_2 = 0x17000;  // CB 22: 4 pages x 128 B = 512 B (2x32 bf16 out)
constexpr uint32_t OFF_GO16_3 = 0x17200;  // CB 23: 4 pages x 64 B = 256 B (1x32 bf16 out)
constexpr uint32_t OFF_G_OUT = 0x18000;   // 160 KB (0x18000 .. 0x40000) packed unit outputs + 64 B poison guards
constexpr uint32_t G_GUARD_BYTES = 64;

// ---- Circular Buffer IDs ----
constexpr uint32_t CB_LAND = 0;           // RS fp32 landing (UnpackToDestFp32)
constexpr uint32_t CB_CTRL = 14;          // Control CB (RS and G0/G1)
constexpr uint32_t CB_OUT = 16;           // RS fp32 output CB
constexpr uint32_t CTRL_PAGES = 4;
constexpr uint32_t CTRL_PAGE = 128;
constexpr uint32_t OUT_PAGES = 2;

constexpr uint32_t CB_W = 0;              // G0/G1 weight CB (32x32 bf16, 8 pages)
constexpr uint32_t CB_X_BASE = 1;         // G0/G1 act CBs 1..4 for g = 0..3 (th = 32, 16, 2, 1)
constexpr uint32_t CB_XLO_BASE = 5;       // G0/G1 x_lo CBs 5..8 for g = 0..3
constexpr uint32_t CB_O32_BASE = 16;      // G0/G1 fp32 out CBs 16..19 for g = 0..3
constexpr uint32_t CB_O16_BASE = 20;      // G0/G1 bf16 out CBs 20..23 for g = 0..3

// ---- Workload counts & sizes ----
constexpr uint32_t N_RS_ITERS = 2;        // 2 iterations x 2 chunks = 4 RS steps (iter 0 random, iter 1 cancel)
constexpr uint32_t N_RS_CHUNKS = 2;       // 2 chunks of 4096 B per owner shard -> 8 KB/shard, 64 KB total input/chip
constexpr uint32_t N_RS_STEPS = 4;        // N_RS_ITERS * N_RS_CHUNKS
constexpr uint32_t N_AG_ITERS = 4;        // 4 iterations: 1280 B, 2560 B, 3072 B, 4096 B (2 chunks)
constexpr uint32_t AG_SIZE0 = 1280;
constexpr uint32_t AG_SIZE1 = 2560;
constexpr uint32_t AG_SIZE2 = 3072;
constexpr uint32_t AG_SIZE3 = 4096;
constexpr uint32_t N_EMB_ITERS = 2;       // 2 iterations: 8 tokens/owner x 32 bf16 cols/shard = 512 B/slice, 4 KB assembled
constexpr uint32_t EMB_SLICE_BYTES = 512;
constexpr uint32_t EMB_ROW_SLICE_BYTES = 64;
constexpr uint32_t EMB_T_OWN = 8;
constexpr uint32_t N_L20_ITERS = 2;       // 2 iterations: 128 positions/pass -> 16 entries x 256 B = 4 KB/owner shard
constexpr uint32_t L20_ENTRY_BYTES = 256;
constexpr uint32_t L20_ENTRIES_PER_CHIP = 16;
constexpr uint32_t L20_SLICE_BYTES = 512; // 2 entries x 256 B per (src, dst) pair per iter
constexpr uint32_t N_G_UNITS = 24;        // 24 DENSE_GEMM units per G core (48 per chip, 384 across 8 chips)

// ---- DENSE_GEMM unit encodings ----
constexpr uint32_t GEN_RAND = 0;
constexpr uint32_t GEN_WIDE = 1;
constexpr uint32_t GEN_TINY = 2;

constexpr uint32_t WK_FP8IMG = 0;
constexpr uint32_t WK_BF16 = 1;
constexpr uint32_t WK_MHC_FL = 2;
constexpr uint32_t WK_FP8IMG_PADGARB = 3;

// ---- Record word indices (OFF_REC, 32 u32 words) ----
constexpr uint32_t R_MAGIC = 0;
constexpr uint32_t R_CHIP = 1;
constexpr uint32_t R_ROLE = 2;
constexpr uint32_t R_MODE = 3;
constexpr uint32_t R_STAGE = 4;
constexpr uint32_t R_STATUS = 5;
constexpr uint32_t R_TERM_AT = 6;
constexpr uint32_t R_ITERS = 7;
constexpr uint32_t R_CMDS0 = 8;           // C: commands processed for p = 0..3 at R_CMDS0 + p
constexpr uint32_t R_PKTS = 12;           // C: fabric packets sent; G: total tiles packed
constexpr uint32_t R_RELAY = 13;          // C: bit 0 = GO relayed, bit 1 = TERM relayed, bit 2 = saw TERM
constexpr uint32_t R_CONN = 14;           // C: fabric connections mask (3 = east+west)
constexpr uint32_t R_DONE_HOPS = 15;      // C: hops to collector K
constexpr uint32_t R_HASH0 = 16;          // Rolling FNV-1a across all outputs of this core
constexpr uint32_t R_HASH1 = 17;          // Rolling FNV-1a across all inputs/landings of this core
constexpr uint32_t R_BAD = 18;            // In-kernel self-check mismatch count (L20 owner/slot tags, etc.)
constexpr uint32_t R_T0 = 20;
constexpr uint32_t R_T_GO = 21;
constexpr uint32_t R_T_END = 22;
constexpr uint32_t R_GO_SPINS = 23;
constexpr uint32_t R_LOOPS = 24;
constexpr uint32_t R_TR0_DONE = 28;       // TRISC0 completion magic
constexpr uint32_t R_TR1_DONE = 29;       // TRISC1 completion magic
constexpr uint32_t R_TR2_DONE = 30;       // TRISC2 completion magic
constexpr uint32_t R_DONE = 31;           // BRISC completion magic

// ---- Per-row record words (OFF_ROWS + r * 32, 8 u32 words) ----
// On CCL cores (RS, AG, EMB, L20):
constexpr uint32_t W_ITER = 0;
constexpr uint32_t W_SIZE = 1;
constexpr uint32_t W_TARGET = 2;
constexpr uint32_t W_CNT0 = 3;
constexpr uint32_t W_RELEASE = 4;
constexpr uint32_t W_SPINS = 5;
constexpr uint32_t W_LAND_HASH = 6;
constexpr uint32_t W_RES_HASH = 7;
// On G0/G1 cores (per unit u = 0..23):
constexpr uint32_t GW_META = 0;           // u | (g << 8) | (op << 12) | (Kt << 16) | (gen << 24) | (out_bf16 << 28)
constexpr uint32_t GW_OUT_OFF = 1;        // byte offset in OFF_G_OUT
constexpr uint32_t GW_OUT_BYTES = 2;      // valid output bytes written
constexpr uint32_t GW_X_HASH = 3;         // FNV-1a of x tiles
constexpr uint32_t GW_XLO_HASH = 4;       // FNV-1a of x_lo tiles (0 for STD)
constexpr uint32_t GW_W_HASH = 5;         // FNV-1a of W tiles
constexpr uint32_t GW_OUT_HASH = 6;       // FNV-1a of packed output tiles
constexpr uint32_t GW_CYCLES = 7;         // elapsed timestamp cycles

// ---- Stage & Status codes ----
constexpr uint32_t ST_INIT = 1;
constexpr uint32_t ST_GO_WAIT = 2;
constexpr uint32_t ST_RUN = 3;
constexpr uint32_t ST_WAIT_CREDIT = 4;
constexpr uint32_t ST_WAIT_LAND = 5;
constexpr uint32_t ST_WAIT_TRISC = 6;
constexpr uint32_t ST_DONE_WAIT = 7;
constexpr uint32_t ST_CLOSED = 8;

constexpr uint32_t STATUS_RUNNING = 0;
constexpr uint32_t STATUS_OK = 1;
constexpr uint32_t STATUS_TERM = 2;
constexpr uint32_t STATUS_DEADMAN = 0xDEAD0000u;

// ---- Magic values & seeds ----
constexpr uint32_t REC_MAGIC = 0x50474D35u;   // PGM5
constexpr uint32_t DONE_MAGIC = 0x444F4E45u;  // DONE
constexpr uint32_t POISON = 0xDEAD7F55u;
constexpr uint32_t SEED_GOLD = 0x50463035u;   // PF05
constexpr uint32_t FNV_BASIS = 0x811C9DC5u;
constexpr uint32_t FNV_PRIME = 0x01000193u;
constexpr uint32_t NONE = 0xFFFFFFFFu;

constexpr uint32_t RG_RS = 1;
constexpr uint32_t RG_AG = 2;
constexpr uint32_t RG_EMB = 3;
constexpr uint32_t RG_L20 = 4;
constexpr uint32_t RG_GX = 5;
constexpr uint32_t RG_GW = 6;

// ---- Runtime arg indices ----
constexpr uint32_t PREP_NSET = 12;
constexpr uint32_t PREP_RT_COUNT = 3 + 2 * PREP_NSET;

constexpr uint32_t CA_BASE = 0;
constexpr uint32_t CA_ME = 1;
constexpr uint32_t CA_K = 2;
constexpr uint32_t CA_GO = 3;
constexpr uint32_t CA_DONE = 4;
constexpr uint32_t CA_LDONE = 5;
constexpr uint32_t CA_NPROD = 6;
constexpr uint32_t CA_NLOCAL = 7;
constexpr uint32_t CA_XY0 = 8;            // 6 worker virtual NoC xy (RS, AG, EMB, L20, G0, G1) at 8..13
constexpr uint32_t CA_DEAD_LO = 14;
constexpr uint32_t CA_DEAD_HI = 15;
constexpr uint32_t CA_CHUNK = 16;
constexpr uint32_t CA_MYXY = 17;
constexpr uint32_t C_RT_FABRIC = 18;      // Fabric connection args start here

constexpr uint32_t PA_BASE = 0;
constexpr uint32_t PA_ME = 1;
constexpr uint32_t PA_ROLE = 2;           // ROLE_RS / ROLE_AG / ROLE_EMB / ROLE_L20 / ROLE_G0 / ROLE_G1
constexpr uint32_t PA_P = 3;              // Producer index 0..3 (or 0, 1 for G0, G1)
constexpr uint32_t PA_CXY = 4;
constexpr uint32_t PA_MYXY = 5;
constexpr uint32_t PA_NITER = 6;
constexpr uint32_t PA_ITER0 = 7;
constexpr uint32_t PA_GO = 8;
constexpr uint32_t PA_WR = 9;
constexpr uint32_t PA_CNT0 = 10;
constexpr uint32_t PA_CNT1 = 11;
constexpr uint32_t PA_DEAD_LO = 12;
constexpr uint32_t PA_DEAD_HI = 13;
constexpr uint32_t PA_DROP = 14;          // Global step to skip sending (fault injection for TERM test)
constexpr uint32_t PA_CHUNK = 15;
constexpr uint32_t P_RT_COUNT = 16;

// ---- Deterministic generators & helpers (shared by C++ kernels and host selftest) ----
inline constexpr uint32_t xs32(uint32_t x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

inline constexpr uint32_t seed_of(uint32_t rg, uint32_t a, uint32_t b, uint32_t c) {
    uint32_t s = SEED_GOLD ^ (rg << 26) ^ (a * 0x9E3779B1u) ^ (b * 0x85EBCA77u) ^ (c * 0xC2B2AE3Du);
    return s ? s : 1u;
}

// Normal fp32 word for RS (exponents 112..143 = 2^-15..2^16, plus exact +-0.0f)
inline constexpr uint32_t f32_word(uint32_t x) {
    const uint32_t sel = (x >> 26) & 63u;
    if (sel == 0u) {
        return x & 0x807FFFFFu;  // denormal -> flushed to 0 by SFPU FTZ, or exact 0 when mant=0
    }
    if (sel == 1u) {
        return x & 0x80000000u;  // exact signed zero
    }
    const uint32_t exp = 112u + ((x >> 21) & 31u);
    return (x & 0x807FFFFFu) | (exp << 23);
}

// Single bf16 activation value from a 16-bit half h and generator mode gen
inline constexpr uint32_t bf16_act_one(uint32_t h, uint32_t gen) {
    const uint32_t s = h & 0x8000u;
    if ((h & 0x7F00u) == 0u) {
        return s;
    }
    const uint32_t m = h & 0x007Fu;
    uint32_t e = 123u + ((h >> 8) & 7u);
    if (gen == GEN_WIDE) {
        e = 119u + ((h >> 8) % 27u);
    } else if (gen == GEN_TINY) {
        e = 113u + ((h >> 8) & 7u);
    }
    return s | (e << 7) | m;
}

inline constexpr uint32_t bf16_act_pair(uint32_t x, uint32_t gen) {
    return bf16_act_one(x & 0xFFFFu, gen) | (bf16_act_one(x >> 16, gen) << 16);
}

// Single bf16 weight value from a 16-bit half h and weight kind wkind
inline constexpr uint32_t bf16_w_one(uint32_t h, uint32_t wkind) {
    const uint32_t s = h & 0x8000u;
    if ((h & 0x7F00u) == 0u) {
        return s;
    }
    uint32_t e = 120u + ((h >> 8) & 7u);
    uint32_t m = h & 0x007Fu;
    if (wkind == WK_FP8IMG || wkind == WK_FP8IMG_PADGARB) {
        m = h & 0x0070u;  // Exact FP8 E4M3 (3 mantissa bits) image in bf16
    } else if (wkind == WK_MHC_FL) {
        e -= 8u;          // Low bf16 term Fl of fp32 mHC fn = Fh + Fl
    }
    return s | (e << 7) | m;
}

inline constexpr uint32_t bf16_w_pair(uint32_t x, uint32_t wkind, uint32_t word_idx, uint32_t tile_j) {
    if (wkind == WK_FP8IMG_PADGARB && tile_j == 1u && ((word_idx & 128u) != 0u) && (word_idx & 7u) >= 4u) {
        return 0x6000E000u;  // Huge finite garbage (+4.25e37 / -4.25e37) in pad columns 24..31 of tile 1 (cols 56..63)
    }
    return bf16_w_one(x & 0xFFFFu, wkind) | (bf16_w_one(x >> 16, wkind) << 16);
}

// Exact bf16 x_lo = x - x_hi, where x_hi has the bf16 mantissa LSB cleared (what SrcB reads at HiFi2)
inline constexpr uint32_t bf16_lo_one(uint32_t v) {
    if (!(v & 1u)) {
        return 0u;
    }
    const uint32_t e = (v >> 7) & 0xFFu;
    const uint32_t s = v & 0x8000u;
    if (e == 0xFFu) {
        return 0u;
    }
    if (e >= 8u) {
        return s | ((e - 7u) << 7);
    }
    if (e >= 1u) {
        return s | (1u << (e - 1u));
    }
    return s | 1u;
}

inline constexpr uint32_t bf16_lo_pair(uint32_t w) {
    return bf16_lo_one(w & 0xFFFFu) | (bf16_lo_one(w >> 16) << 16);
}

// L20 entry all-to-all position bijection: computing chip src in 0..7, dst_owner in 0..7, sub-entry m in 0..1
// In iter 0 (striped SP): position j has block b = (m << 3) | dst_owner, offset in block = (src + dst_owner) & 7
// In iter 1 (rotated SP): position j has block b = (m << 3) | dst_owner, offset in block = (src + 3 * dst_owner + 1) & 7
// In both cases: owner(j) = (j >> 3) & 7 == dst_owner, and local_slot(j) = ((j >> 6) << 3) | (j & 7)!
inline constexpr uint32_t l20_pos_j(uint32_t it, uint32_t src_chip, uint32_t dst_owner, uint32_t m) {
    const uint32_t off = (it & 1u) ? ((src_chip + 3u * dst_owner + 1u) & 7u) : ((src_chip + dst_owner) & 7u);
    return (m << 6) | (dst_owner << 3) | off;
}

inline constexpr uint32_t l20_owner_of(uint32_t j) { return (j >> 3) & 7u; }
inline constexpr uint32_t l20_slot_of(uint32_t j) { return ((j >> 6) << 3) | (j & 7u); }
inline constexpr uint32_t l20_tag_word(uint32_t it, uint32_t j) {
    return 0x52300000u | ((it & 0xFFu) << 16) | ((j & 0xFFu) << 8) | (l20_owner_of(j) << 4) | l20_slot_of(j);
}

// Tile height th for group g in 0..3
inline constexpr uint32_t g_th(uint32_t g) {
    return (g == 0u) ? 32u : (g == 1u) ? 16u : (g == 2u) ? 2u : 1u;
}

// Deterministic schedule of the 24 DENSE_GEMM units per G core (gi = 0 for G0, 1 for G1; u = 0..23)
struct GUnitSpec {
    uint32_t g;         // 0..3 -> th = 32, 16, 2, 1
    uint32_t op;        // OP_G_STD, OP_G_SPLIT, OP_G_MHC
    uint32_t Kt;        // K tiles (2 -> K=64, 5 -> K=160, 33 -> K=1056)
    uint32_t gen;       // GEN_RAND, GEN_WIDE, GEN_TINY
    uint32_t wkind;     // WK_FP8IMG, WK_BF16, WK_MHC_FL, WK_FP8IMG_PADGARB
    uint32_t out_bf16;  // 0 = fp32out, 1 = bf16out
    uint32_t combine;   // For OP_G_SPLIT: 1 = SFPU hi+lo combine (2 tiles), 0 = raw D_hi, D_lo parts (4 tiles)
    uint32_t out_tiles; // 2 or 4
};

inline constexpr GUnitSpec g_unit_spec(uint32_t gi, uint32_t u) {
    const uint32_t g = u / 6u;
    const uint32_t k = u % 6u;
    const uint32_t kt_hi = (g == 3u) ? 9u : 4u;
    if (gi == 0u) {
        // G0 (HiFi3): 24 STD fp8img units covering all 4 tile heights x 3 K buckets (32, 64, 128/288) x {fp32out, bf16out}
        // across GEN_RAND, GEN_WIDE, GEN_TINY, plus WK_FP8IMG_PADGARB (huge finite garbage in pad cols 56..63) on g=0.
        if (k == 0u) return {g, OP_G_STD, 1u, GEN_RAND, WK_FP8IMG, 0u, 1u, 2u};
        if (k == 1u) return {g, OP_G_STD, 2u, GEN_WIDE, (g == 0u) ? WK_FP8IMG_PADGARB : WK_FP8IMG, 0u, 1u, 2u};
        if (k == 2u) return {g, OP_G_STD, kt_hi, GEN_TINY, WK_FP8IMG, 0u, 1u, 2u};
        if (k == 3u) return {g, OP_G_STD, 1u, GEN_TINY, WK_FP8IMG, 1u, 1u, 2u};
        if (k == 4u) return {g, OP_G_STD, 2u, GEN_RAND, (g == 0u) ? WK_FP8IMG_PADGARB : WK_FP8IMG, 1u, 1u, 2u};
        return {g, OP_G_STD, kt_hi, GEN_WIDE, WK_FP8IMG, 1u, 1u, 2u};
    } else {
        // G1 (HiFi2): 24 split-row bf16 + MHC (Fh, Fl) units covering all 4 tile heights x 3 K buckets (32, 64, 128/288)
        // across SPLIT_PARTS (4 tiles), SPLIT_COMBINE (fp32out & bf16out, 2 tiles), and MHC (Fh, Fl) tree sum (2 tiles).
        if (k == 0u) return {g, OP_G_SPLIT, 1u, GEN_TINY, WK_BF16, 0u, 0u, 4u};
        if (k == 1u) return {g, OP_G_SPLIT, 2u, GEN_RAND, WK_BF16, 0u, 1u, 2u};
        if (k == 2u) return {g, OP_G_SPLIT, kt_hi, GEN_WIDE, WK_BF16, 0u, 1u, 2u};
        if (k == 3u) return {g, OP_G_MHC, 1u, GEN_RAND, WK_BF16, 0u, 1u, 2u};
        if (k == 4u) return {g, OP_G_MHC, 2u, GEN_WIDE, WK_BF16, 0u, 1u, 2u};
        return {g, OP_G_SPLIT, kt_hi, GEN_RAND, WK_BF16, 1u, 1u, 2u};
    }
}

inline constexpr uint32_t g_unit_bytes(const GUnitSpec& s) {
    const uint32_t th = g_th(s.g);
    const uint32_t b_per_elem = s.out_bf16 ? 2u : 4u;
    return s.out_tiles * th * 32u * b_per_elem;
}

inline constexpr uint32_t g_unit_out_off(uint32_t gi, uint32_t u) {
    uint32_t off = G_GUARD_BYTES;  // Leading 64 B poison guard before unit 0
    for (uint32_t i = 0; i < u; ++i) {
        off += g_unit_bytes(g_unit_spec(gi, i)) + G_GUARD_BYTES;
    }
    return off;
}

namespace ccl {

inline uint32_t fnv1a_words(volatile const uint32_t* p, uint32_t n_words, uint32_t h = FNV_BASIS) {
    for (uint32_t i = 0; i < n_words; ++i) {
        h = (h ^ p[i]) * FNV_PRIME;
    }
    return h;
}

inline constexpr bool reached(uint32_t cur, uint32_t target) {
    return static_cast<int32_t>(cur - target) >= 0;
}

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
inline volatile tt_l1_ptr uint32_t* l1_ptr(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

inline uint32_t rd_cycle32() {
    return static_cast<uint32_t>(get_timestamp());
}

inline bool past_deadline(uint64_t deadline) {
    return get_timestamp() > deadline;
}

inline uint64_t noc_xy_addr(uint32_t xy16, uint32_t l1_addr) {
    return get_noc_addr(xy16 & 0xFFu, (xy16 >> 8) & 0xFFu, l1_addr);
}
#endif

}  // namespace ccl

}  // namespace pgemm
