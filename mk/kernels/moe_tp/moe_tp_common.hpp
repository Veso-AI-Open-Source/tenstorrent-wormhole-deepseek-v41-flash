// mk41 prefill MOE_TP grouped GEMM (stage pf01_moe_tp_sim): shared constants for the G/D core kernels (moe_tp.cpp)
// and the host builder (moe_tp_host.py parses `constexpr uint32_t NAME = value;` lines of THIS file).
//
// ROLES & G:D = 2:1 (DESIGN 5.4, 6.3, 6.4):
//   G-units: U_units lockstep units x J G-cores per unit = N_G G-cores (c in 0 .. N_G - 1, u = c / J, j = c % J).
//   D-cores: N_D = N_G / 2 D-cores (d = c - N_G in 0 .. N_D - 1; G:D = 2:1 strictly).
//   Every expert e is processed by all U_units G-units in lockstep in ascending expert id order (routed experts
//   0 .. E_routed - 1, then the shared expert last). Within expert e, its routed tokens tok_e[0 .. n_e - 1]
//   (in ascending token index order from counting sort of routes[C, K_top]) are statically partitioned across the
//   U_units G-units: unit u processes token slice [t0(e, u), t1(e, u)).
//   - Weight decode / broadcast:
//     * Routed expert e (MX format, 4352 B pages in DRAM): G-core (0, j) K2-decodes 2*D tiles (w1 col j, w3 col j)
//       into CB_DEC (Bfp8_b 32x32) and NoC-writes them to CB_DEC of partner G-cores (u > 0, j); D-core d K2-decodes
//       its own N_d * J tiles of w2 into CB_DEC.
//     * Shared expert (bf16 FP8-image or MX): when bf16 (SH_MODE == 1), G-core (0, j) reads 2*D bf16 tiles of
//       shared w1/w3 col j from DRAM into CB_SH and NoC-writes them to partners (u > 0, j); D-core d reads N_d * J
//       bf16 tiles of shared w2 into CB_SH.
//   - Token loop (per token slot s in unit u's partition of expert e):
//     * G-core (u, j): NCRISC reads x[t, 0..dim-1] (D bf16 [1x32] tiles) into CB_X; TRISC computes
//       g = x @ W1_j^T (Dst 0) and u_val = x @ W3_j^T (Dst 1) at HiFi3 (fp32 Dst), then SFPU SwiGLU:
//       gb = rne_bf16(g), ub = rne_bf16(u_val) (M:843-844 mirror -> packed to CB_GB, CB_UB and dumped to DRAM for
//       verification), g' = min(gb, 10), u' = clamp(ub, -10, 10), h = rne_bf16(silu(g') * u' * w_route) -> CB_H;
//       BRISC writes CB_H (64 B) to the landing slot (u, j) of every D-core d, and dumps gb, ub, h to DRAM.
//     * D-core d: for each unit u = 0 .. U_units - 1 that has a token in slot s, NCRISC waits for all J G-cores of
//       unit u to land h[u, 0..J-1], publishes CB_DH, and reads the current fp32 acc[t, cols_d] (N_d fp32 [1x32] tiles)
//       from DRAM into CB_ACC_IN; TRISC loads CB_ACC_IN into Dst 0..N_d-1 via unpack-to-dest fp32 (dmk_copy_fp32)
//       and accumulates y_d = h @ W2_d^T at HiFi3 (fp32 Dst) directly onto Dst 0..N_d-1 -> CB_ACC_OUT;
//       BRISC writes the updated N_d fp32 tiles back to DRAM acc[t, cols_d].
//   - Inter-expert barrier: after all tokens of expert e finish (and all D-core DRAM acc writes complete), all
//     N_TOT = N_G + N_D cores synchronize on W_EXP_BAR before advancing to expert e + 1. Because each token t appears
//     at most once per expert e (so the U_units units touch disjoint token rows t within expert e) and each D-core d
//     owns disjoint output columns of acc[t, :], the DRAM fp32 acc RMW is 100% deterministic and invariant to both
//     core execution skew and token row permutation.
#pragma once
#include <cstdint>

namespace moe_tp {

// ---- circular buffers (id, arena offset in bytes, page bytes, pages); sized for D <= 16, J <= 8, N_d <= 8 ----
constexpr uint32_t CB_STAGE = 0, OFF_STAGE = 0, PG_STAGE = 576, NP_STAGE = 16;          // Bfp4_b 32x32 staging ring (9216 B)
constexpr uint32_t CB_SC = 1, OFF_SC = 9216, PG_SC = 32, NP_SC = 64;                    // E8M0 scale pages (2048 B)
constexpr uint32_t CB_DEC = 2, OFF_DEC = 11264, PG_DEC = 1088, NP_DEC = 64;             // Bfp8_b 32x32 decoded weights (69632 B)
constexpr uint32_t CB_SH = 3, OFF_SH = 80896, PG_SH = 2048, NP_SH = 64;                 // bf16 32x32 shared-expert weights (131072 B)
constexpr uint32_t CB_X = 4, OFF_X = 211968, PG_X = 64, NP_X = 32;                      // bf16 [1x32] token x (2048 B, 2x16 tiles)
constexpr uint32_t CB_H = 5, OFF_H = 214016, PG_H = 64, NP_H = 2;                       // bf16 [1x32] G-core h out (128 B)
constexpr uint32_t CB_GB = 6, OFF_GB = 214144, PG_GB = 128, NP_GB = 2;                  // fp32 [1x32] G-core gb mirror (256 B)
constexpr uint32_t CB_UB = 7, OFF_UB = 214400, PG_UB = 128, NP_UB = 2;                  // fp32 [1x32] G-core ub mirror (256 B)
constexpr uint32_t CB_DH = 8, OFF_DH = 214656, PG_DH = 64, NP_DH = 16;                  // bf16 [1x32] D-core h in (1024 B)
constexpr uint32_t CB_ACC_IN = 9, OFF_ACC_IN = 215680, PG_ACC_IN = 128, NP_ACC_IN = 16; // fp32 [1x32] u2d D-core acc in (2048 B)
constexpr uint32_t CB_ACC_OUT = 10, OFF_ACC_OUT = 217728, PG_ACC_OUT = 128, NP_ACC_OUT = 16; // fp32 [1x32] D-core acc out (2048 B)
constexpr uint32_t CB_CTRL = 14, OFF_CTRL = 219776, PG_CTRL = 128, NP_CTRL = 4;         // u32 [1x32] control records NC->TRISC (512 B)

// ---- plain regions in arena ----
constexpr uint32_t OFF_HLAND = 220288, SZ_HLAND = 2048;   // D-core landing slots: slot (u * 8 + j) * 64 B (u < 4, j < 8)
constexpr uint32_t OFF_SCHED = 222336, SZ_SCHED = 32768;  // host-uploaded schedule + unit tables
constexpr uint32_t OFF_SYNC = 255104, SZ_SYNC = 256;      // u32 sync / status / diag words
constexpr uint32_t ARENA_BYTES = 255360;

// ---- sync words (u32 index into OFF_SYNC) ----
constexpr uint32_t W_WDEC_RDY = 0;      // G-core (0,j) BRISC -> partner G-cores (u>0,j) NCRISC: weight broadcast ready
constexpr uint32_t W_WDEC_CON = 1;      // partner G-cores (u>0,j) TRISC -> G-core (u,j) BRISC -> G-core (0,j): weight consumed
constexpr uint32_t W_H_LAND0 = 2;       // W_H_LAND0 + u (u in 0..3): G-cores of unit u -> D-core NCRISC (J arrivals per step)
constexpr uint32_t W_H_FREE = 6;        // D-core NCRISC -> G-core BRISC: h landing slot consumed (N_D arrivals per step)
constexpr uint32_t W_EXP_ARR = 7;       // all cores -> core 0 BRISC: expert e finished (N_TOT arrivals per expert)
constexpr uint32_t W_EXP_GO = 8;        // core 0 BRISC -> all cores: proceed to next expert
constexpr uint32_t W_DONE_BR = 10, W_DONE_NC = 11, W_DONE_TR0 = 12, W_DONE_TR1 = 13, W_DONE_TR2 = 14;
constexpr uint32_t W_UNITS_TR2 = 15, W_TILES_TR2 = 16, W_STAGE_BAD = 17, W_OPS_DONE = 18;
constexpr uint32_t W_DIAG = 20;         // [20] 0xDEAD0000 | tag, [21] word, [22] target, [23] value
constexpr uint32_t W_STAMP = 24;        // [24..27] cycle stamps

// ---- roles & opcodes ----
constexpr uint32_t ROLE_G = 1, ROLE_D = 2;
constexpr uint32_t OP_STOP = 0, OP_W_MX = 1, OP_W_SH = 2, OP_W_WAIT = 3, OP_W_POP = 4, OP_G_TOK = 5, OP_D_TOK = 6;
constexpr uint32_t DONE_MAGIC = 0x600DF00Du;
constexpr uint32_t MAX_CORES = 18;      // up to 12 G + 6 D cores

// ---- runtime args (fixed count = RT_COUNT for every core, T086) ----
constexpr uint32_t RT_C = 0;            // global core index 0 .. N_TOT - 1
constexpr uint32_t RT_ROLE = 1;         // ROLE_G (1) or ROLE_D (2)
constexpr uint32_t RT_U = 2;            // G-core: unit index u (0..U_units-1); D-core: d (0..N_D-1)
constexpr uint32_t RT_J = 3;            // G-core: col index j (0..J-1); D-core: N_d (output tiles per D-core)
constexpr uint32_t RT_U_UNITS = 4;      // U_units
constexpr uint32_t RT_J_TILES = 5;      // J (intermediate tiles per chip)
constexpr uint32_t RT_D_TILES = 6;      // D (hidden dim tiles)
constexpr uint32_t RT_N_G = 7;          // N_G = U_units * J
constexpr uint32_t RT_N_D = 8;          // N_D = N_G / 2
constexpr uint32_t RT_EPOCH = 9;        // launch epoch (1-based)
constexpr uint32_t RT_ARENA = 10;       // arena L1 base address
constexpr uint32_t RT_MX_ADDR = 11;     // DRAM MX pages buffer address (4352 B pages)
constexpr uint32_t RT_SH_ADDR = 12;     // DRAM shared-expert bf16 tiles buffer address (2048 B pages)
constexpr uint32_t RT_X_ADDR = 13;      // DRAM x_all buffer address (64 B pages = [1x32] bf16 tiles)
constexpr uint32_t RT_ACC_ADDR = 14;    // DRAM acc buffer address (128 B pages = [1x32] fp32 tiles)
constexpr uint32_t RT_DUMP_ADDR = 15;   // DRAM mirror dump buffer address (128 B pages = [1x32] fp32 tiles: gb, ub, hb)
constexpr uint32_t RT_DEADMAN = 16;     // deadman timeout in cycles
constexpr uint32_t RT_SKEW = 17;        // artificial start delay loop count (for skew injection test)
constexpr uint32_t RT_DB = 18;          // max decode tiles per Dst residency (1..4)
constexpr uint32_t RT_XY0 = 19;         // virtual NoC xy (x | y << 16) of core 0 .. MAX_CORES - 1
constexpr uint32_t RT_COUNT = RT_XY0 + MAX_CORES;

}  // namespace moe_tp
