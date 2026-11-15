// mk41 decode attention block (stage k10_attn_sim): shared constants for the A-core kernels (attn_block.cpp) and the
// host builder (attn_host.py parses the `constexpr uint32_t NAME = value;` lines of THIS file: single source of truth).
//
// ONE PROGRAM, 20 A-CORES PER CHIP (DESIGN 4.2/4.5): core c in 0..19 (c04 A cells A0..A19, in that order)
//   c = 0..3   window slices: ring slots 32c .. 32c+31 (slot s holds the absolute position p - ((p - s) mod 128);
//              valid iff that position >= floor, floor = 0 in DECODE, s0 in TAIL -- masked by ABSOLUTE position, MS trap 7)
//   c = 4..19  compressed slices: gathered (selected, ascending) entries 32(c-4) .. +31; valid iff entry < n_sel
//   combiner j = c - 4 (j < DT, DT = head_dim / 32) owns output dims 32j .. 32j+31 of all heads; the last two
//              (j = DT-2, DT-1) hold the 64 rope dims and also apply the inverse RoPE
//   den-reducer = core 0 (sum of the 20 per-core exp sums + the sink term, reciprocal, row-broadcast to the combiners)
// head_dim is a parameter: DT = 16 (512, the real model: 8 heads/chip) or DT = 8 (256, the f03 tiny model: 2 heads/chip);
// heads always occupy score columns / P rows 0..7 (unused heads have q = 0 and sink = 0: finite, ignored by the host).
//
// MATH (= the F9a function of mk/fixtures/c02_shims.py, D20 / SEM-3), per head h, scale = head_dim^-0.5:
//   s_i = fp32(q_h . k_i) * scale (HiFi3, fp32 Dst), invalid i -> -inf     (keys of invalid rows are ZEROED by the reader)
//   M_h = max(-1e30, max_i s_i)                       (two-pass: GLOBAL max over the 20 cores, exchanged all-to-all)
//   e_i = exp(s_i - M_h) (fp32 SFPU);  P_i = bf16(e_i) (packer, ties away)
//   o_h = (sum_i P_i v_i) * (1 / (sum_i e_i + exp(sink_h - M_h)))   (fp32 partials per core, fixed-order fp32 combine)
//   o_h -> bf16; rope dims: inverse RoPE at the query position in fp32 (torch's non-fused complex multiply:
//   re' = a c + b s, im' = b c - a s, each product rounded), -> bf16
// An all-invalid row gives exactly 0 (M = -1e30 floor, e = 0, den = inf, 1/den = 0).
//
// LAYOUTS (scores are TRANSPOSED: keys on tile rows, heads on tile columns, so every reduction over keys is a column
// reduction = lane-wise on the SFPU; v81 sfpu_reduce REDUCE_COL + SFPTRANSP, no cross-lane shuffles):
//   QT   q^T: DT bf16 32x32 tiles, tile t = dims 32t..32t+31 (rows) x heads 0..31 (cols; >= 8 zero)
//   KVR  32 kv rows x head_dim bf16 row-major (DT * 64 B per row) -> tilized on the TRISC into K: DT bf16 32x32 tiles
//   QK   S^T = K (in0 -> SrcB) @ q^T (in1 -> SrcA)   swapped mapping, HiFi3, fp32 Dst, K = head_dim (trust class
//        mm/swp/HiFi3/bf16/w32/k129-1024/fp32dst/fp32out)
//   PV   o_c = P (in0 [16x32] bf16, rows = heads) @ V (in1 = K tile j, keys x dims), HiFi3, fp32 Dst, K = 32
//        (mm/std/HiFi3/bf16/h16/k32-128/fp32dst/fp32out); P = transpose(bf16(P^T)) through the unpacker (exact)
//
// ARENA (one HEIGHT_SHARDED uint32 L1 tensor over the 20 cores, same address on every core; CBs bound at OFF_*):
//   every CB below is single-use per launch (the fifo pointers start at the base each launch, so a remote writer
//   lands data at OFF_* + slot * page and the local NCRISC publishes it with reserve+push). One producer RISC per CB.
//   CB        producer            consumer         content
//   KVR  0    NCRISC (DRAM)       TRISC tilize     32 kv rows (invalid rows zero-filled, never read from DRAM)
//   K    1    TRISC (tilize)      TRISC QK + PV    DT tiles (keys x dims)
//   QT   2    host / NCRISC push  TRISC QK         DT tiles
//   MASK 3    NCRISC              TRISC (u2d)      row k = 0 (valid) / -inf (invalid), all 32 columns
//   S    4    TRISC               TRISC (u2d)      s' = S^T * scale + MASK
//   LMAX 5    TRISC               BRISC            row 0 = column max of s' (per head)
//   GMAX 6    remote BRISCs/NC    TRISC (u2d)      rows 0..19 = core maxima (cols 0..7), rows 20..31 = -1e30 (host)
//   PT   7    TRISC               TRISC            bf16(e) (keys x heads)
//   L    8    TRISC               BRISC            row 0 = column sum of e (per head, unrounded fp32)
//   P    9    TRISC (transpose)   TRISC PV         bf16 [16x32] heads x keys
//   O    10   TRISC               BRISC            DT fp32 [16x32] partials (P.V)
//   LG   11   remote BRISCs/NC    reducer TRISC    rows 0..19 = l_c (cols 0..7)
//   SINK 12   host / NCRISC push  reducer TRISC    row 0 = sink_h
//   M    13   reducer TRISC       reducer TRISC    row 0 = M_h (the colmax tile)
//   R    15   reducer TRISC       reducer BRISC    row 0 = 1/den_h
//   COMB 16   remote BRISCs/NC    combiner TRISC   slot c = core c's partial tile j (fixed-order sum c = 0..19)
//   RB   17   reducer BRISC/NC    combiner TRISC   [16x32] row h = 1/den_h (h < 8), rows 8..15 = 0
//   OB   18   rope TRISC          rope TRISC       bf16(o) before the inverse RoPE
//   CS   19   host / NCRISC push  rope TRISC       rows 0-3: cos (even columns) / sin (odd columns) of pair 16(j-DT+2)+8f+cc
//   OUT  20   combiner TRISC      host readback    bf16 [16x32] output tile j (heads x dims 32j..32j+31)
#pragma once
#include <cstdint>

namespace attn {

// ---- circular buffers (id, arena offset in bytes, page bytes, pages); pages sized for DT <= MAX_DT ----
constexpr uint32_t CB_KVR = 0, OFF_KVR = 0, PG_KVR = 2048, NP_KVR = 16;          // bf16 rows, tilize input
constexpr uint32_t CB_K = 1, OFF_K = 32768, PG_K = 2048, NP_K = 16;              // bf16 32x32 (K tiles = V tiles)
constexpr uint32_t CB_QT = 2, OFF_QT = 65536, PG_QT = 2048, NP_QT = 16;          // bf16 32x32 q^T tiles
constexpr uint32_t CB_MASK = 3, OFF_MASK = 98304, PG_MASK = 4096, NP_MASK = 1;   // fp32 u2d: row k = 0 / -inf
constexpr uint32_t CB_S = 4, OFF_S = 102400, PG_S = 4096, NP_S = 1;              // fp32 u2d: s' (scaled + masked)
constexpr uint32_t CB_LMAX = 5, OFF_LMAX = 106496, PG_LMAX = 4096, NP_LMAX = 1;  // fp32: row 0 = local column max
constexpr uint32_t CB_GMAX = 6, OFF_GMAX = 110592, PG_GMAX = 4096, NP_GMAX = 1;  // fp32 u2d landing: row c = core c max
constexpr uint32_t CB_PT = 7, OFF_PT = 114688, PG_PT = 2048, NP_PT = 1;          // bf16 32x32: P^T (keys x heads)
constexpr uint32_t CB_L = 8, OFF_L = 116736, PG_L = 4096, NP_L = 1;              // fp32: row 0 = sum_keys e
constexpr uint32_t CB_P = 9, OFF_P = 120832, PG_P = 1024, NP_P = 1;              // bf16 16x32: P (heads x keys)
constexpr uint32_t CB_O = 10, OFF_O = 121856, PG_O = 2048, NP_O = 16;            // fp32 16x32: P.V partials
constexpr uint32_t CB_LG = 11, OFF_LG = 154624, PG_LG = 4096, NP_LG = 1;         // fp32 u2d landing (reducer): row c = l_c
constexpr uint32_t CB_SINK = 12, OFF_SINK = 158720, PG_SINK = 4096, NP_SINK = 1; // fp32 u2d: row 0 = sink_h (host)
constexpr uint32_t CB_M = 13, OFF_M = 162816, PG_M = 4096, NP_M = 1;             // fp32 u2d (reducer): row 0 = M
constexpr uint32_t CB_R = 15, OFF_R = 166912, PG_R = 4096, NP_R = 1;             // fp32 (reducer): row 0 = 1/den
constexpr uint32_t CB_COMB = 16, OFF_COMB = 171008, PG_COMB = 2048, NP_COMB = 20; // fp32 16x32 u2d landing: slot c
constexpr uint32_t CB_RB = 17, OFF_RB = 211968, PG_RB = 2048, NP_RB = 1;          // fp32 16x32 u2d landing: row h = 1/den_h
constexpr uint32_t CB_OB = 18, OFF_OB = 214016, PG_OB = 1024, NP_OB = 1;          // bf16 16x32: bf16(o) before RoPE
constexpr uint32_t CB_CS = 19, OFF_CS = 215040, PG_CS = 4096, NP_CS = 1;          // fp32 u2d: rows 0-3 cos (even) / sin (odd)
constexpr uint32_t CB_OUT = 20, OFF_OUT = 219136, PG_OUT = 1024, NP_OUT = 1;      // bf16 16x32: output tile j
// ---- plain regions (not CBs) ----
constexpr uint32_t OFF_RBUILD = 220160, SZ_RBUILD = 2048;   // reducer BRISC scratch: the R tile it broadcasts
constexpr uint32_t OFF_SYNC = 222208, SZ_SYNC = 256;        // u32 words, see W_*
constexpr uint32_t ARENA_BYTES = 222464;

// ---- sync words (u32 index into OFF_SYNC); counters are free-running, waits are (int32)(cnt - epoch*n) >= 0 ----
constexpr uint32_t W_GMAX_CNT = 0;    // += 1 per core per launch (20 senders), every core
constexpr uint32_t W_L_CNT = 1;       // reducer: += 1 per core per launch
constexpr uint32_t W_COMB_CNT = 2;    // combiners: += 1 per core per launch
constexpr uint32_t W_RB_CNT = 3;      // combiners: += 1 per launch (from the reducer)
constexpr uint32_t W_DONE_BR = 8, W_DONE_NC = 9, W_DONE_TR0 = 10, W_DONE_TR1 = 11, W_DONE_TR2 = 12;   // launches done
constexpr uint32_t W_DIAG = 16;       // [16] 0xDEAD0000 | tag of the first deadman, [17] word, [18] target, [19] value
constexpr uint32_t W_ECHO = 24;       // [24] NC: role bits, [25] NC: valid-row bitmask, [26] BR: role bits, [27] NC: DT
constexpr uint32_t W_STAMP = 32;      // [32..39] wall-clock stamps (lo words): NC start/end, BR start/end

// ---- roles (bit mask; TRISC gets it as compile-time arg 0, the DM RISCs as a runtime arg) ----
constexpr uint32_t ROLE_COMB = 1, ROLE_ROPE = 2, ROLE_RED = 4, ROLE_WINDOW = 8;

constexpr uint32_t N_CORES = 20, N_WIN = 4, MAX_DT = 16;
constexpr uint32_t ROWS = 32;                 // kv rows per core
constexpr uint32_t F32_NEG_INF = 0xFF800000u;
constexpr uint32_t F32_NEG_1E30 = 0xF149F2CAu;   // fp32(-1e30): the official kernel's finite floor (K:355)
constexpr uint32_t DONE_MAGIC = 0x444F4E45u;

// ---- compile-time args of the TRISC kernel: 0 ROLE, 1 ARENA base, 2 DT, 3 fp32 bits of the softmax scale ----
// ---- runtime args (DM RISCs; fixed count = RT_COUNT for every core, T086) ----
constexpr uint32_t RT_C = 0;          // core index 0..19
constexpr uint32_t RT_ROLE = 1;       // ROLE_* bits
constexpr uint32_t RT_EPOCH = 2;      // launch counter (1-based)
constexpr uint32_t RT_ARENA = 3;      // arena base (same on every core)
constexpr uint32_t RT_KV_ADDR = 4;    // DRAM kv tensor base (rows of head_dim bf16, interleaved, page = row)
constexpr uint32_t RT_KV_ROW0 = 5;    // first DRAM row of this core's slice
constexpr uint32_t RT_POS = 6;        // query position p
constexpr uint32_t RT_FLOOR = 7;      // window floor (0 = DECODE, s0 = TAIL)
constexpr uint32_t RT_NSEL = 8;       // valid compressed entries (selected count)
constexpr uint32_t RT_DEADMAN = 9;    // cycles per wait before the deadman fires
constexpr uint32_t RT_RED_XY = 10;    // reducer NoC xy (x | y << 16), virtual coords
constexpr uint32_t RT_DT = 11;        // head_dim / 32 (8 or 16)
constexpr uint32_t RT_XY0 = 12;       // NoC xy of core 0 .. 19 (RT_XY0 + i)
constexpr uint32_t RT_COUNT = RT_XY0 + N_CORES;

// fp32 32x32 tile: byte offset of (row r, col c) in the face layout (faces TL, TR, BL, BR of 16x16, row-major)
constexpr uint32_t f32_tile_off(uint32_t r, uint32_t c) {
    return (((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15)) * 4;
}
// fp32 16x32 tile (2 faces: cols 0-15, 16-31)
constexpr uint32_t f32_t16_off(uint32_t r, uint32_t c) { return (((c >> 4) * 256) + (r & 15) * 16 + (c & 15)) * 4; }

}  // namespace attn
