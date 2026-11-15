// mk41 DMK production shared helpers across all 9 roles (BRISC / NCRISC).
//
// Contains deterministic layer-kind predicates, tile<->row relayout helpers ([32x32] and [16x32] <-> linear rows),
// bank-0 LayerDesc staging, MSLOT / C-ring bounded waits, canonical W->A gang-reduction routing, and the shared
// 54-core MX expert worker (used identically by W, A, SPARE, and Q).
#pragma once
#include <cstdint>
#include "dops.hpp"

namespace dmk::prod {

// ---- Deterministic DeepSeek-V4.1-Flash 40L + Head layer predicates ----
FORCE_INLINE bool is_head_layer(uint32_t L)   { return L == 40u; }
FORCE_INLINE bool is_body_layer(uint32_t L)   { return L < 40u; }
FORCE_INLINE bool is_engram_layer(uint32_t L) { return L == 1u || L == 14u; }
FORCE_INLINE bool is_csa_layer(uint32_t L)    { return L >= 2u && L < 40u; }
FORCE_INLINE bool is_r2_layer(uint32_t L)     { return L >= 2u && L < 20u; }
FORCE_INLINE bool is_pair_r2_src(uint32_t L)  { return L == 2u || L == 8u || L == 14u; }
FORCE_INLINE bool is_kv_src(uint32_t L)       { return L == 2u || L == 8u || L == 14u || L == 20u; }
FORCE_INLINE uint32_t kv_src_slot(uint32_t L) { return (L == 2u) ? 0u : (L == 8u) ? 1u : (L == 14u) ? 2u : 3u; }
FORCE_INLINE bool is_idx_src(uint32_t L) {
    return L == 2u || L == 8u || L == 14u || L == 20u || L == 24u || L == 28u || L == 32u || L == 36u;
}
FORCE_INLINE bool is_reuse_layer(uint32_t L)  { return is_csa_layer(L) && !is_idx_src(L); }

// Long-context (>16K) L20 candidate-block pool emission and L24/28/32/36 candidate-block filtering
FORCE_INLINE bool active_cand_src(uint32_t L, uint32_t n_c, uint32_t cand_blocks_addr) {
    return (L == 20u) && (((n_c + 7u) >> 3) > 2048u) && (cand_blocks_addr != 0u);
}
FORCE_INLINE bool active_cand_use(uint32_t L, uint32_t n_c, uint32_t cand_blocks_addr) {
    return (L == 24u || L == 28u || L == 32u || L == 36u) && (((n_c + 7u) >> 3) > 2048u) && (cand_blocks_addr != 0u);
}

// Number of compressed KV entries visible at decode position `pos` (after current token's emit if any)
FORCE_INLINE uint32_t comp_entries_at(uint32_t L, uint32_t pos) {
    if (!is_csa_layer(L)) {
        return 0u;
    }
    return is_r2_layer(L) ? ((pos + 1u) >> 1) : (pos + 1u);
}

// Whether KV source layer L emits a new compressed entry at `pos`
FORCE_INLINE bool emits_ckv_at(uint32_t L, uint32_t pos) {
    if (!is_kv_src(L)) {
        return false;
    }
    return is_r2_layer(L) ? ((pos & 1u) == 1u) : true;
}

FORCE_INLINE const volatile DmkPlanHdr tt_l1_ptr* plan_hdr(const DmCtx& c) {
    return reinterpret_cast<const volatile DmkPlanHdr tt_l1_ptr*>(c.list);
}

FORCE_INLINE const volatile TokBcast tt_l1_ptr* tok_bcast(const DmCtx& c) {
    return reinterpret_cast<const volatile TokBcast tt_l1_ptr*>(c.arena + OFF_TOK_BCAST);
}

// Stage LayerDesc for `layer` (0..40) from DRAM bank 0 into `c.arena + off_ldt`
__attribute__((noinline)) inline const volatile mk41::LayerDesc tt_l1_ptr* stage_ldt_row(
    const DmCtx& c, uint32_t layer, uint32_t off_ldt) {
    const uint32_t dst = c.arena + off_ldt + (layer & 1u) * sizeof(mk41::LayerDesc);
    dram_read(0u, c.ldt_base + layer * sizeof(mk41::LayerDesc), dst, sizeof(mk41::LayerDesc));
    invalidate_l1_cache();
    return reinterpret_cast<const volatile mk41::LayerDesc tt_l1_ptr*>(dst);
}

FORCE_INLINE uint64_t idle_deadman_cycles(const DmCtx& c) {
    constexpr uint64_t MIN_IDLE_CYC = 180000000000ULL;  // 180s inter-token host scoring/serving idle allowance
    return c.deadman > MIN_IDLE_CYC ? c.deadman : MIN_IDLE_CYC;
}

FORCE_INLINE bool wait_mslot(const DmCtx& c, uint32_t mslot_off, uint32_t target, uint32_t tag) {
    return wait_epoch(c, c.arena + mslot_off, target, tag);
}

// Inter-token wait for MSLOT_TOK (allows host CPU KL scoring / serving idle gaps without weakening 5s intra-token deadman)
__attribute__((noinline)) inline bool wait_tok_start(const DmCtx& c, uint32_t tok_it, uint32_t tag) {
    const uint32_t addr = c.arena + MSLOT_TOK;
    const uint32_t target = ep_of(tok_it, 0u, 0u);
    volatile uint32_t tt_l1_ptr* w = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(addr);
    const uint64_t lim = idle_deadman_cycles(c);
    const uint64_t t0 = dmk_now();
    uint32_t spins = 0u;
    while (static_cast<int32_t>(w[0] - target) < 0) {
        invalidate_l1_cache();
        if ((++spins & 255u) == 0u && dmk_now() - t0 > lim) {
            volatile uint32_t tt_l1_ptr* d = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.diag);
            if ((d[0] >> 16) != 0xDEADu) {
                d[0] = 0xDEAD0000u | tag;
                d[1] = addr;
                d[2] = target;
                d[3] = w[0];
            }
            c.cnt[CNT_DEADMAN] = c.cnt[CNT_DEADMAN] + 1u;
            return false;
        }
    }
    invalidate_l1_cache();
    return true;
}

FORCE_INLINE uint32_t n_ring_chips(const DmCtx& c) {
    return (c.flags & FLAG_HAS_FABRIC) ? 8u : 1u;
}

FORCE_INLINE uint32_t tok_pf_max(const volatile TokBcast tt_l1_ptr* tb) {
    const uint32_t cfg = tb->pf_cfg;
    return cfg ? (cfg & 0xFFu) : static_cast<uint32_t>(DMK_PF_MAX);
}

FORCE_INLINE uint32_t tok_pf_scan(const volatile TokBcast tt_l1_ptr* tb) {
    const uint32_t cfg = tb->pf_cfg;
    return cfg ? ((cfg >> 8) & 0xFFu) : static_cast<uint32_t>(DMK_PF_SCAN);
}

FORCE_INLINE bool tok_pf_cancel(const volatile TokBcast tt_l1_ptr* tb) {
    const uint32_t cfg = tb->pf_cfg;
    return cfg ? (((cfg >> 16) & 1u) != 0u) : true;
}

FORCE_INLINE uint32_t tok_pf_margin_milli(const volatile TokBcast tt_l1_ptr* tb) {
    const uint32_t cfg = tb->pf_cfg;
    return ((cfg & (1u << 28)) != 0u) ? ((cfg >> 20) & 0xFFu) : static_cast<uint32_t>(DMK_PF_MARGIN_MILLI);
}

FORCE_INLINE uint32_t c_ring_target(const DmCtx& c, uint32_t seq) {
    return ((seq >> 2) + 1u) * n_ring_chips(c);
}

FORCE_INLINE bool wait_c_ring(const DmCtx& c, uint32_t seq, uint32_t tag) {
    const uint32_t addr = reinterpret_cast<uint32_t>(&c.cnt[CNT_C_RING0 + (seq & 3u)]);
    return wait_epoch(c, addr, c_ring_target(c, seq), tag);
}

// Build an 8-chip AllGather CCmd targeting `(dst_xy, dst_l1_base + chip * chip_stride)` and `sem_l1`
FORCE_INLINE mk41::CCmd make_ag_cmd(const DmCtx& c, uint32_t src_l1, uint32_t len, uint32_t dst_xy,
                                    uint32_t dst_l1_base, uint32_t chip_stride, uint32_t sem_l1, uint32_t seq) {
    mk41::CCmd cmd{};
    cmd.op = static_cast<uint8_t>(mk41::CCmdOp::AG_FUSED_ATOMIC);
    cmd.dirs = 3u;
    cmd.range_e = 4u;
    cmd.range_w = 3u;
    cmd.dst_x = static_cast<uint8_t>(dst_xy & 0xFFu);
    cmd.dst_y = static_cast<uint8_t>((dst_xy >> 8) & 0xFFu);
    cmd.flags = 1u;  // CCMD_INC_LOCAL: also copy to local chip and inc local sem_l1 by +1
    cmd.dst_addr = dst_l1_base + c.chip * chip_stride;
    cmd.src_addr = src_l1;
    cmd.len = len;
    cmd.sem_addr = sem_l1;
    cmd.sem_inc = 1u;
    cmd.seq = seq;
    return cmd;
}

// ---- Tile <-> Linear Row Relayout Helpers ----
// 16-bit element index of (row r, col c) inside a 32x32 bf16 tile (4 faces of 16x16)
FORCE_INLINE constexpr uint32_t bf16_tile_idx(uint32_t r, uint32_t c) {
    return (((r >> 4) * 2u + (c >> 4)) * 256u) + (r & 15u) * 16u + (c & 15u);
}

// Byte offset of (row r, col c) inside a 32x32 fp32 tile (4 faces of 16x16)
FORCE_INLINE constexpr uint32_t f32_tile_off(uint32_t r, uint32_t c) {
    return ((((r >> 4) * 2u + (c >> 4)) * 256u) + (r & 15u) * 16u + (c & 15u)) * 4u;
}

// Byte offset of (row r, col c) inside a 16x32 fp32 tile (2 faces of 16x16: cols 0..15, 16..31)
FORCE_INLINE constexpr uint32_t f32_t16_off(uint32_t r, uint32_t c) {
    return (((c >> 4) * 256u) + (r & 15u) * 16u + (c & 15u)) * 4u;
}

// Drain BabyRISC-V L1 posted store buffer via load-consume dependency on the last written L1 word
FORCE_INLINE void fence_l1_stores(uint32_t last_word_addr) {
    uint32_t v;
    asm volatile("lw %0, 0(%1)\n\tandi %0, %0, 0\n\t" : "=r"(v) : "r"(last_word_addr) : "memory");
    (void)v;
}

// Build 16 transposed q^T 32x32 bf16 tiles (32,768 B) at `dst_qt`:
//   tile t (0..15): row r (0..31) = dim 32*t + r, col h (0..7) = head h (cols 8..31 = 0, pre-zeroed once at startup!)
__attribute__((noinline)) inline void build_qt_tiles_bf16(uint32_t wqb_8heads_l1, uint32_t dst_qt) {
    invalidate_l1_cache();
    const uint32_t* __restrict__ q32 = reinterpret_cast<const uint32_t*>(wqb_8heads_l1);
    uint32_t* __restrict__ qt32 = reinterpret_cast<uint32_t*>(dst_qt);
    for (uint32_t t = 0; t < 16u; ++t) {
        uint32_t* __restrict__ tile32 = qt32 + t * 512u;
        const uint32_t d_half0 = t * 16u;
        for (uint32_t r = 0; r < 32u; r += 2u) {
            const uint32_t dh = d_half0 + (r >> 1);
            const uint32_t f_row0 = ((r >> 4) * 256u) + (r & 15u) * 8u;
            const uint32_t f_row1 = f_row0 + 8u;
            const uint32_t p0 = q32[0u * 256u + dh], p1 = q32[1u * 256u + dh];
            const uint32_t p2 = q32[2u * 256u + dh], p3 = q32[3u * 256u + dh];
            const uint32_t p4 = q32[4u * 256u + dh], p5 = q32[5u * 256u + dh];
            const uint32_t p6 = q32[6u * 256u + dh], p7 = q32[7u * 256u + dh];
            tile32[f_row0 + 0u] = (p0 & 0xFFFFu) | (p1 << 16);
            tile32[f_row0 + 1u] = (p2 & 0xFFFFu) | (p3 << 16);
            tile32[f_row0 + 2u] = (p4 & 0xFFFFu) | (p5 << 16);
            tile32[f_row0 + 3u] = (p6 & 0xFFFFu) | (p7 << 16);
            tile32[f_row1 + 0u] = (p0 >> 16) | (p1 & 0xFFFF0000u);
            tile32[f_row1 + 1u] = (p2 >> 16) | (p3 & 0xFFFF0000u);
            tile32[f_row1 + 2u] = (p4 >> 16) | (p5 & 0xFFFF0000u);
            tile32[f_row1 + 3u] = (p6 >> 16) | (p7 & 0xFFFF0000u);
        }
    }
    fence_l1_stores(dst_qt + 15u * 2048u + (256u + 15u * 8u + 3u) * 4u);
}

// Pack 1024 contiguous bf16 values (32 rows x 32 cols) into one 32x32 Tenstorrent bf16 tile (2048 B, 4 faces of 16x16)
__attribute__((noinline)) inline void rows_to_tile32_bf16(uint32_t src_linear, uint32_t dst_tile) {
    invalidate_l1_cache();
    const uint32_t* __restrict__ s = reinterpret_cast<const uint32_t*>(src_linear);
    uint32_t* __restrict__ d = reinterpret_cast<uint32_t*>(dst_tile);
    for (uint32_t half = 0; half < 2u; ++half) {
        const uint32_t* __restrict__ sh = s + half * 256u;
        uint32_t* __restrict__ dl = d + half * 256u;
        uint32_t* __restrict__ dr = dl + 128u;
        for (uint32_t r = 0; r < 16u; ++r) {
            const uint32_t* __restrict__ sr = sh + r * 16u;
            const uint32_t w0 = sr[0], w1 = sr[1], w2 = sr[2], w3 = sr[3];
            const uint32_t w4 = sr[4], w5 = sr[5], w6 = sr[6], w7 = sr[7];
            uint32_t* __restrict__ dlr = dl + r * 8u;
            dlr[0] = w0; dlr[1] = w1; dlr[2] = w2; dlr[3] = w3;
            dlr[4] = w4; dlr[5] = w5; dlr[6] = w6; dlr[7] = w7;

            const uint32_t u0 = sr[8],  u1 = sr[9],  u2 = sr[10], u3 = sr[11];
            const uint32_t u4 = sr[12], u5 = sr[13], u6 = sr[14], u7 = sr[15];
            uint32_t* __restrict__ drr = dr + r * 8u;
            drr[0] = u0; drr[1] = u1; drr[2] = u2; drr[3] = u3;
            drr[4] = u4; drr[5] = u5; drr[6] = u6; drr[7] = u7;
        }
    }
    fence_l1_stores(dst_tile + 2044u);
}

// Unpack one 32x32 Tenstorrent bf16 tile (2048 B) into 1024 contiguous bf16 values (2048 B)
__attribute__((noinline)) inline void tile32_bf16_to_rows(uint32_t src_tile, uint32_t dst_linear) {
    invalidate_l1_cache();
    const uint32_t* __restrict__ s = reinterpret_cast<const uint32_t*>(src_tile);
    uint32_t* __restrict__ d = reinterpret_cast<uint32_t*>(dst_linear);
    for (uint32_t half = 0; half < 2u; ++half) {
        const uint32_t* __restrict__ sl = s + half * 256u;
        const uint32_t* __restrict__ sr = sl + 128u;
        uint32_t* __restrict__ dh = d + half * 256u;
        for (uint32_t r = 0; r < 16u; ++r) {
            const uint32_t* __restrict__ slr = sl + r * 8u;
            const uint32_t w0 = slr[0], w1 = slr[1], w2 = slr[2], w3 = slr[3];
            const uint32_t w4 = slr[4], w5 = slr[5], w6 = slr[6], w7 = slr[7];
            uint32_t* __restrict__ dhr = dh + r * 16u;
            dhr[0] = w0; dhr[1] = w1; dhr[2] = w2; dhr[3] = w3;
            dhr[4] = w4; dhr[5] = w5; dhr[6] = w6; dhr[7] = w7;

            const uint32_t* __restrict__ srr = sr + r * 8u;
            const uint32_t u0 = srr[0], u1 = srr[1], u2 = srr[2], u3 = srr[3];
            const uint32_t u4 = srr[4], u5 = srr[5], u6 = srr[6], u7 = srr[7];
            dhr[8]  = u0; dhr[9]  = u1; dhr[10] = u2; dhr[11] = u3;
            dhr[12] = u4; dhr[13] = u5; dhr[14] = u6; dhr[15] = u7;
        }
    }
    fence_l1_stores(dst_linear + 2044u);
}

// Unpack 1024 contiguous bf16 values into one 32x32 fp32 tile (4096 B, 4 faces of 16x16 fp32)
__attribute__((noinline)) inline void rows_bf16_to_tile32_f32(uint32_t src_bf16_linear, uint32_t dst_f32_tile) {
    invalidate_l1_cache();
    const uint32_t* __restrict__ s = reinterpret_cast<const uint32_t*>(src_bf16_linear);
    uint32_t* __restrict__ d = reinterpret_cast<uint32_t*>(dst_f32_tile);
    for (uint32_t half = 0; half < 2u; ++half) {
        const uint32_t* __restrict__ sh = s + half * 256u;
        uint32_t* __restrict__ dl = d + half * 512u;
        uint32_t* __restrict__ dr = dl + 256u;
        for (uint32_t r = 0; r < 16u; ++r) {
            const uint32_t* __restrict__ sr = sh + r * 16u;
            const uint32_t w0 = sr[0], w1 = sr[1], w2 = sr[2], w3 = sr[3];
            const uint32_t w4 = sr[4], w5 = sr[5], w6 = sr[6], w7 = sr[7];
            uint32_t* __restrict__ dlr = dl + r * 16u;
            dlr[0]  = w0 << 16; dlr[1]  = w0 & 0xFFFF0000u;
            dlr[2]  = w1 << 16; dlr[3]  = w1 & 0xFFFF0000u;
            dlr[4]  = w2 << 16; dlr[5]  = w2 & 0xFFFF0000u;
            dlr[6]  = w3 << 16; dlr[7]  = w3 & 0xFFFF0000u;
            dlr[8]  = w4 << 16; dlr[9]  = w4 & 0xFFFF0000u;
            dlr[10] = w5 << 16; dlr[11] = w5 & 0xFFFF0000u;
            dlr[12] = w6 << 16; dlr[13] = w6 & 0xFFFF0000u;
            dlr[14] = w7 << 16; dlr[15] = w7 & 0xFFFF0000u;

            const uint32_t u0 = sr[8],  u1 = sr[9],  u2 = sr[10], u3 = sr[11];
            const uint32_t u4 = sr[12], u5 = sr[13], u6 = sr[14], u7 = sr[15];
            uint32_t* __restrict__ drr = dr + r * 16u;
            drr[0]  = u0 << 16; drr[1]  = u0 & 0xFFFF0000u;
            drr[2]  = u1 << 16; drr[3]  = u1 & 0xFFFF0000u;
            drr[4]  = u2 << 16; drr[5]  = u2 & 0xFFFF0000u;
            drr[6]  = u3 << 16; drr[7]  = u3 & 0xFFFF0000u;
            drr[8]  = u4 << 16; drr[9]  = u4 & 0xFFFF0000u;
            drr[10] = u5 << 16; drr[11] = u5 & 0xFFFF0000u;
            drr[12] = u6 << 16; drr[13] = u6 & 0xFFFF0000u;
            drr[14] = u7 << 16; drr[15] = u7 & 0xFFFF0000u;
        }
    }
    fence_l1_stores(dst_f32_tile + 4092u);
}

// Pack `n_elems` (<= 1024, multiple of 32) bf16 values into 1 dense 32x32 fp32 tile (zero-padded)
__attribute__((noinline)) inline void partial_bf16_to_tile32_f32(uint32_t src_bf16, uint32_t n_elems, uint32_t dst_f32_tile) {
    invalidate_l1_cache();
    const uint32_t* __restrict__ s = reinterpret_cast<const uint32_t*>(src_bf16);
    uint32_t* __restrict__ d = reinterpret_cast<uint32_t*>(dst_f32_tile);
    const uint32_t nrows = n_elems >> 5;
    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t f_base = (r < 16u) ? (r * 16u) : (512u + (r - 16u) * 16u);
        const uint32_t* __restrict__ sr = s + r * 16u;
        for (uint32_t w = 0; w < 8u; ++w) {
            const uint32_t v0 = sr[w];
            const uint32_t v1 = sr[8u + w];
            d[f_base + 2u * w]              = v0 << 16;
            d[f_base + 2u * w + 1u]         = v0 & 0xFFFF0000u;
            d[f_base + 256u + 2u * w]       = v1 << 16;
            d[f_base + 256u + 2u * w + 1u]  = v1 & 0xFFFF0000u;
        }
    }
    for (uint32_t r = nrows; r < 32u; ++r) {
        const uint32_t f_base = (r < 16u) ? (r * 16u) : (512u + (r - 16u) * 16u);
        for (uint32_t w = 0; w < 16u; ++w) {
            d[f_base + w] = 0u;
            d[f_base + 256u + w] = 0u;
        }
    }
    fence_l1_stores(dst_f32_tile + 4092u);
}

// Reuse-aware partial bf16 -> fp32 tile pack: clears only rows [nrows .. prev_nrows) when destination CB was pre-zeroed.
__attribute__((noinline)) inline void partial_bf16_to_tile32_f32_reuse(
    uint32_t src_bf16, uint32_t n_elems, uint32_t dst_f32_tile, uint8_t& prev_nrows) {
    invalidate_l1_cache();
    const uint32_t* __restrict__ s = reinterpret_cast<const uint32_t*>(src_bf16);
    uint32_t* __restrict__ d = reinterpret_cast<uint32_t*>(dst_f32_tile);
    const uint32_t nrows = n_elems >> 5;
    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t f_base = (r < 16u) ? (r * 16u) : (512u + (r - 16u) * 16u);
        const uint32_t* __restrict__ sr = s + r * 16u;
        for (uint32_t w = 0; w < 8u; ++w) {
            const uint32_t v0 = sr[w];
            const uint32_t v1 = sr[8u + w];
            d[f_base + 2u * w]              = v0 << 16;
            d[f_base + 2u * w + 1u]         = v0 & 0xFFFF0000u;
            d[f_base + 256u + 2u * w]       = v1 << 16;
            d[f_base + 256u + 2u * w + 1u]  = v1 & 0xFFFF0000u;
        }
    }
    const uint32_t clear_end = prev_nrows;
    for (uint32_t r = nrows; r < clear_end; ++r) {
        const uint32_t f_base = (r < 16u) ? (r * 16u) : (512u + (r - 16u) * 16u);
        for (uint32_t w = 0; w < 16u; ++w) {
            d[f_base + w] = 0u;
            d[f_base + 256u + w] = 0u;
        }
    }
    const uint32_t max_r = (nrows > clear_end) ? nrows : clear_end;
    if (max_r > 0u) {
        const uint32_t lr = max_r - 1u;
        const uint32_t lf = (lr < 16u) ? (lr * 16u) : (512u + (lr - 16u) * 16u);
        fence_l1_stores(dst_f32_tile + (lf + 256u + 15u) * 4u);
    }
    prev_nrows = static_cast<uint8_t>(nrows);
}

// Unpack `n_elems` (<= 1024, multiple of 32) from 1 dense 32x32 bf16 tile into contiguous bf16
__attribute__((noinline)) inline void tile32_bf16_to_partial_rows(uint32_t src_tile, uint32_t n_elems, uint32_t dst_bf16) {
    invalidate_l1_cache();
    const uint32_t* __restrict__ s = reinterpret_cast<const uint32_t*>(src_tile);
    uint32_t* __restrict__ d = reinterpret_cast<uint32_t*>(dst_bf16);
    const uint32_t nrows = n_elems >> 5;
    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t f_base = (r < 16u) ? (r * 8u) : (256u + (r - 16u) * 8u);
        for (uint32_t w = 0; w < 8u; ++w) {
            d[r * 16u + w]      = s[f_base + w];
            d[r * 16u + 8u + w] = s[f_base + 128u + w];
        }
    }
    if (nrows) {
        fence_l1_stores(dst_bf16 + nrows * 64u - 4u);
    }
}

// ---- Canonical W -> A Gang-Reduction Routing (shared by W and A so they cannot diverge!) ----
struct MvRoute {
    uint8_t a_idx;     // destination A core 0..19
    uint8_t local_t;   // output tile index on that A core
    uint8_t nslot;     // total reduction slots per output tile on that A core
    uint8_t slot;      // this producer's slot 0..nslot-1
    uint8_t ring_sub;  // which of A's 4 landing rings (0..3) this mv_id uses within the layer
};

FORCE_INLINE MvRoute route_mv_tile(uint32_t mv_id, uint32_t j, uint32_t slice_s) {
    MvRoute r{0, 0, 24, static_cast<uint8_t>(slice_s), 0};
    switch (mv_id) {
        case 0:  // engram.wkv (J=100, S=24) -> A0..A19 (5 tiles each), ring 0
            r.a_idx = static_cast<uint8_t>(j / 5u);
            r.local_t = static_cast<uint8_t>(j % 5u);
            r.ring_sub = 0u;
            break;
        case 1:  // attn.wq_a (J=5, S=24) -> A2..A6 (1 tile each), ring 1
            r.a_idx = static_cast<uint8_t>(2u + j);
            r.ring_sub = 1u;
            break;
        case 2:  // attn.wkv (J=2, S=24) -> A7..A8, ring 1
            r.a_idx = static_cast<uint8_t>(7u + j);
            r.ring_sub = 1u;
            break;
        case 3:  // comp.wkv (J=2, S=24) -> A9..A10, ring 1
            r.a_idx = static_cast<uint8_t>(9u + j);
            r.ring_sub = 1u;
            break;
        case 4:  // comp.wgate (J=2, S=24) -> A11..A12, ring 1
            r.a_idx = static_cast<uint8_t>(11u + j);
            r.ring_sub = 1u;
            break;
        case 5:  // idx.weights_proj (J=1, S=24) -> A13, ring 1
            r.a_idx = 13u;
            r.ring_sub = 1u;
            break;
        case 6:  // hc_attn_fn (J=1, S=24) -> A1, ring 1
            r.a_idx = 1u;
            r.ring_sub = 1u;
            break;
        case 7:  // attn.wq_b (J=128, S=24) -> A0..A15 (8 tiles each), ring 2
            r.a_idx = static_cast<uint8_t>(j >> 3);
            r.local_t = static_cast<uint8_t>(j & 7u);
            r.ring_sub = 2u;
            break;
        case 8:  // idx.wq_b (J=16, S=24) -> A16..A19 (4 tiles each), ring 2
            r.a_idx = static_cast<uint8_t>(16u + (j >> 2));
            r.local_t = static_cast<uint8_t>(j & 3u);
            r.ring_sub = 2u;
            break;
        case 9:  // idx.wk (J=4, S=16) -> A16..A19 (1 tile each), ring 3
            r.a_idx = static_cast<uint8_t>(16u + j);
            r.local_t = 0u;
            r.nslot = 16u;
            r.ring_sub = 3u;
            break;
        case 10: // attn.wo_a (J=32, S=24) -> A0..A15 (2 tiles each), ring 3
            r.a_idx = static_cast<uint8_t>(j >> 1);
            r.local_t = static_cast<uint8_t>(j & 1u);
            r.ring_sub = 3u;
            break;
        case 11: // attn.wo_b (J=160, S=24) -> A0..A19 (8 tiles each), ring 0
            r.a_idx = static_cast<uint8_t>(j >> 3);
            r.local_t = static_cast<uint8_t>(j & 7u);
            r.ring_sub = 0u;
            break;
        case 12: // ffn.gate (J=2, S=24) -> A0 (2 tiles), ring 1
            r.a_idx = 0u;
            r.local_t = static_cast<uint8_t>(j);
            r.ring_sub = 1u;
            break;
        case 13: // sh.w1 (J=9, S=24) -> A5..A13 local_t=0, ring 1
            r.a_idx = static_cast<uint8_t>(5u + j);
            r.local_t = 0u;
            r.ring_sub = 1u;
            break;
        case 14: // sh.w3 (J=9, S=24) -> A5..A13 local_t=1, ring 1
            r.a_idx = static_cast<uint8_t>(5u + j);
            r.local_t = 1u;
            r.ring_sub = 1u;
            break;
        case 15: // hc_ffn_fn (J=1, S=24) -> A1, ring 1
            r.a_idx = 1u;
            r.ring_sub = 1u;
            break;
        case 16: // sh.w2 (J=160, S=9) -> A0..A19 (8 tiles each, slots 1..9 alongside MX w2 at slot 0!), ring 2
            r.a_idx = static_cast<uint8_t>(j >> 3);
            r.local_t = static_cast<uint8_t>(j & 7u);
            r.nslot = 10u;
            r.slot = static_cast<uint8_t>(1u + slice_s);
            r.ring_sub = 2u;
            break;
        default: // 17: head pass-relative j_rel -> A_{j_rel / 9}, local_t = j_rel % 9
            r.a_idx = static_cast<uint8_t>(j / 9u);
            r.local_t = static_cast<uint8_t>(j % 9u);
            r.ring_sub = 0u;
            break;
    }
    return r;
}

// Extract massive RMSNorm activation outliers (|v| >= 2.75f, bf16 >= 0x4030u) from x_norm[0..159] into CB_act_in
// pages 232..239 (half 0) and 240..247 (half 1), zeroing them in-place so Wormhole's 8-element shared-exponent SrcB
// mantissa never right-shifts neighbor channels out of precision in routed MX w13 Gate & Up matvecs.
static constexpr uint32_t MX_OUTLIER_PAGE_BASE = 232u;
__attribute__((noinline)) inline void split_mx_outliers_brisc(uint32_t act_in_l1, uint32_t (&out_lo)[2],
                                                              uint32_t (&out_hi)[2]) {
    invalidate_l1_cache();
    out_lo[0] = 0u;
    out_lo[1] = 0u;
    out_hi[0] = 0u;
    out_hi[1] = 0u;
    uint32_t last_out_written = 0u, last_tile_written = 0u;
    for (uint32_t h = 0; h < 2u; ++h) {
        uint32_t n_out = 0u;
        uint32_t lo = 0u, hi = 0u;
        const uint32_t h_base = act_in_l1 + h * (80u * 64u);
        const uint32_t dst_base = act_in_l1 + (MX_OUTLIER_PAGE_BASE + h * 8u) * 64u;
        for (uint32_t kt = 0; kt < 80u && n_out < 8u; ++kt) {
            const uint32_t tile_l1 = h_base + kt * 64u;
            uint32_t* __restrict__ tile = reinterpret_cast<uint32_t*>(tile_l1);
            bool hit = false;
            for (uint32_t i = 0; i < 16u; ++i) {
                const uint32_t w = tile[i];
                if (((w & 0x7FFFu) >= 0x4030u) || (((w >> 16) & 0x7FFFu) >= 0x4030u)) {
                    hit = true;
                    break;
                }
            }
            if (!hit) continue;
            const uint32_t out_l1 = dst_base + n_out * 64u;
            uint32_t* __restrict__ outp = reinterpret_cast<uint32_t*>(out_l1);
            for (uint32_t i = 0; i < 16u; ++i) {
                const uint32_t w = tile[i];
                const uint32_t v0 = w & 0xFFFFu;
                const uint32_t v1 = w >> 16;
                const bool m0 = (v0 & 0x7FFFu) >= 0x4030u;
                const bool m1 = (v1 & 0x7FFFu) >= 0x4030u;
                outp[i] = (m0 ? v0 : 0u) | ((m1 ? v1 : 0u) << 16);
                tile[i] = (m0 ? 0u : v0) | ((m1 ? 0u : v1) << 16);
            }
            last_out_written = out_l1 + 60u;
            last_tile_written = tile_l1 + 60u;
            const uint32_t enc = kt + 1u;
            if (n_out < 4u) {
                lo |= enc << (n_out * 8u);
            } else {
                hi |= enc << ((n_out - 4u) * 8u);
            }
            ++n_out;
        }
        out_lo[h] = lo;
        out_hi[h] = hi;
    }
    if (last_out_written) {
        dmk_rs8::rs8_fence_l1(last_out_written);
        dmk_rs8::rs8_fence_l1(last_tile_written);
    }
}

// ---- Shared 54-Core MX Expert Worker (W0..W23, A0..A19, SP0..SP8, Q = 54 cores!) ----
// Phase 1 (w13 + SwiGLU): waits on MSLOT_ACT_FFN & MSLOT_WO_BCAST, decodes & runs gate(160) + up(160), applies
// weighted SwiGLU(w_k) -> writes 64 B bf16 tile to Q's OFF_h_bcast + (9 + pick*9 + pair)*64 + inc Q's CNT_W_DONE.
// Phase 2 (w2): overlaps K2 decode of all 6 picks' w2 spans, waits on MSLOT_H_BCAST, runs 6 x w2_nn matvecs,
// sums 6 picks in ascending expert order -> writes each col to A_{col/8}'s ring_sub=2 slot=0!
template <uint32_t CB_STAGE, uint32_t CB_DEC, uint32_t CB_PART, uint32_t CB_ACC>
__attribute__((noinline)) inline bool mx_worker_brisc_w13(DmCtx& c, const volatile MxWorkerHdr tt_l1_ptr* mh,
                                                          uint32_t tok_it, uint32_t l_idx) {
    if (!mh->has_work) {
        return true;
    }
    if (!wait_mslot(c, MSLOT_ACT_FFN, ep_of(tok_it, l_idx, 0u), 0x31u)) return false;

    uint32_t out_lo[2], out_hi[2];
    split_mx_outliers_brisc(c.arena + mk41::w::OFF_act_in, out_lo, out_hi);

    if (!wait_mslot(c, MSLOT_WO_BCAST, ep_of(tok_it, l_idx, 0u), 0x32u)) return false;

    const volatile mk41::WorkOrderBlock tt_l1_ptr* wo =
        reinterpret_cast<const volatile mk41::WorkOrderBlock tt_l1_ptr*>(c.arena + mk41::w::OFF_wo_bcast);
    union { float f; uint32_t u; } wb;
    wb.f = wo->orders[mh->pick].weight;

    // Gate (2 x 80 K-tiles -> 2 partials in CB_PART) + Up (2 x 80 K-tiles -> 2 partials in CB_PART)
    for (uint32_t half = 0; half < 4u; ++half) {
        const uint32_t h = half & 1u;
        push_ctrl_op(OP_MX_DECODE, 40u, 10u, 1u, 0u);
        push_ctrl_op(OP_MX_DECODE, 40u, 10u, 1u, 0u);
        push_ctrl_op(OP_MV_MX, 1u, 80u, h ? 80u : 0u, out_lo[h], out_hi[h]);
    }
    push_ctrl_op(OP_SWIGLU2, 1u, 0u, wb.u, 0u);

    cb_wait_front(CB_SWIG_O, 1u);
    const uint32_t tile_idx = 9u + static_cast<uint32_t>(mh->pick) * 9u + static_cast<uint32_t>(mh->pair);
    const uint32_t q_xy = c.map->q_xy;
    write_partial_inc(q_xy, c.arena + mk41::q::OFF_h_bcast + tile_idx * 64u, get_read_ptr(CB_SWIG_O), 64u,
                      c.arena + mk41::q::OFF_counters + CNT_W_DONE * 4u, 1u);
    cb_pop_front(CB_SWIG_O, 1u);
    return true;
}

template <uint32_t CB_STAGE, uint32_t CB_DEC, uint32_t CB_PART, uint32_t CB_ACC>
__attribute__((noinline)) inline bool mx_worker_brisc_w2(DmCtx& c, const volatile MxWorkerHdr tt_l1_ptr* mh,
                                                         uint32_t tok_it, uint32_t l_idx, uint32_t body_idx) {
    const uint32_t nn = mh->w2_nn;
    if (!mh->has_work || !nn) {
        return true;
    }
    if (!wait_mslot(c, MSLOT_WO_BCAST, ep_of(tok_it, l_idx, 0u), 0x33u)) return false;

    const uint32_t ntiles = nn * 9u;
    // Overlap K2 decode of picks 0 & 1 (<= 54 tiles in 80-page CB_mx_dec, double-buffered 10-page CB_MX_SC) with Q's h broadcast!
    push_ctrl_op(OP_MX_DECODE, ntiles, 10u, 1u, 0u);
    push_ctrl_op(OP_MX_DECODE, ntiles, 10u, 1u, 0u);

    if (!wait_mslot(c, MSLOT_H_BCAST, ep_of(tok_it, l_idx, 1u), 0x34u)) return false;

    for (uint32_t p = 0; p < 3u; ++p) {
        const uint32_t mode = (p > 0u ? 1u : 0u) | (p == 2u ? 2u : 0u) | 4u;
        push_ctrl_op(OP_MV_W2, nn, 9u, 9u + p * 18u, mode);
        if (p < 2u) {
            push_ctrl_op(OP_MX_DECODE, ntiles, 10u, 1u, 0u);
            push_ctrl_op(OP_MX_DECODE, ntiles, 10u, 1u, 0u);
        }
    }

    const uint32_t ring_slot = (body_idx * 4u + 2u) & 3u;
    const uint32_t cnt_l1 = c.arena + mk41::a::OFF_counters + (CNT_RED_RING0 + ring_slot) * 4u;
    uint32_t dst_xy_arr[3];
    for (uint32_t j = 0; j < nn; ++j) {
        cb_wait_front(CB_ACC, 1u);
        const uint32_t rd_l1 = get_read_ptr(CB_ACC);
        cb_pop_front(CB_ACC, 1u);
        const uint32_t col = static_cast<uint32_t>(mh->w2_n0) + j;
        const uint32_t a_idx = col >> 3;
        const uint32_t local_t = col & 7u;
        const uint32_t a_xy = c.map->a_xy[a_idx];
        const uint32_t dst_l1 = c.arena + A_WLAND_RING_BASE + ring_slot * A_WLAND_RING_STRIDE +
                                (local_t * 10u + 0u) * 128u;
        noc_async_write(rd_l1, get_noc_addr(a_xy & 0xFFu, (a_xy >> 8) & 0xFFu, dst_l1), 128u);
        dst_xy_arr[j] = a_xy;
    }
    noc_async_writes_flushed();
    uint32_t cur_xy = dst_xy_arr[0], cur_inc = 1u;
    for (uint32_t j = 1; j < nn; ++j) {
        if (dst_xy_arr[j] == cur_xy) {
            ++cur_inc;
        } else {
            noc_semaphore_inc(get_noc_addr(cur_xy & 0xFFu, (cur_xy >> 8) & 0xFFu, cnt_l1), cur_inc);
            cur_xy = dst_xy_arr[j];
            cur_inc = 1u;
        }
    }
    noc_semaphore_inc(get_noc_addr(cur_xy & 0xFFu, (cur_xy >> 8) & 0xFFu, cnt_l1), cur_inc);
    return true;
}

template <uint32_t CB_STAGE, uint32_t PG_BUF_OFF>
__attribute__((noinline)) inline bool mx_worker_ncrisc_w13(DmCtx& c, const volatile MxWorkerHdr tt_l1_ptr* mh,
                                                           uint32_t tok_it, uint32_t l_idx) {
    if (!mh->has_work) {
        return true;
    }
    if (!wait_mslot(c, MSLOT_WO_BCAST, ep_of(tok_it, l_idx, 0u), 0x35u)) return false;

    const volatile TokBcast tt_l1_ptr* tb = tok_bcast(c);
    const uint32_t slot_stride = tb->mx_slot_stride ? tb->mx_slot_stride : (45u * mk41::mx::PAGE_BYTES);
    const volatile mk41::WorkOrderBlock tt_l1_ptr* wo =
        reinterpret_cast<const volatile mk41::WorkOrderBlock tt_l1_ptr*>(c.arena + mk41::w::OFF_wo_bcast);
    const volatile mk41::MxPlanEntry tt_l1_ptr* ents =
        reinterpret_cast<const volatile mk41::MxPlanEntry tt_l1_ptr*>(
            reinterpret_cast<const volatile uint8_t tt_l1_ptr*>(mh) + sizeof(MxWorkerHdr));

    const uint32_t w13_slot = wo->orders[mh->pick].slot;
    stream_mx_w13_coalesced<PG_BUF_OFF>(c, w13_slot, slot_stride, ents, CB_STAGE, c.mx_st_wr);
    return true;
}

template <uint32_t CB_STAGE, uint32_t PG_BUF_OFF>
__attribute__((noinline)) inline bool mx_worker_ncrisc_w2(DmCtx& c, const volatile MxWorkerHdr tt_l1_ptr* mh,
                                                          uint32_t tok_it, uint32_t l_idx) {
    if (!mh->has_work || !mh->w2_nn || !mh->n_w2_entries) {
        return true;
    }
    if (!wait_mslot(c, MSLOT_WO_BCAST, ep_of(tok_it, l_idx, 0u), 0x36u)) return false;

    const volatile TokBcast tt_l1_ptr* tb = tok_bcast(c);
    const uint32_t slot_stride = tb->mx_slot_stride ? tb->mx_slot_stride : (45u * mk41::mx::PAGE_BYTES);
    const volatile mk41::WorkOrderBlock tt_l1_ptr* wo =
        reinterpret_cast<const volatile mk41::WorkOrderBlock tt_l1_ptr*>(c.arena + mk41::w::OFF_wo_bcast);
    const volatile mk41::MxPlanEntry tt_l1_ptr* ents =
        reinterpret_cast<const volatile mk41::MxPlanEntry tt_l1_ptr*>(
            reinterpret_cast<const volatile uint8_t tt_l1_ptr*>(mh) + sizeof(MxWorkerHdr));
    const volatile mk41::MxPlanEntry tt_l1_ptr* w2_ents = ents + mh->n_w13_entries;

    stream_mx_w2_coalesced<PG_BUF_OFF>(c, wo, slot_stride, w2_ents, mh->w2_nn, CB_STAGE, c.mx_st_wr);
    return true;
}

template <uint32_t CB_STAGE, uint32_t PG_BUF_OFF>
__attribute__((noinline)) inline bool mx_worker_ncrisc_layer(DmCtx& c, const volatile MxWorkerHdr tt_l1_ptr* mh,
                                                             uint32_t tok_it, uint32_t l_idx) {
    if (!mx_worker_ncrisc_w13<CB_STAGE, PG_BUF_OFF>(c, mh, tok_it, l_idx)) return false;
    return mx_worker_ncrisc_w2<CB_STAGE, PG_BUF_OFF>(c, mh, tok_it, l_idx);
}

__attribute__((noinline)) inline void push_cached_cb_slice(
    const DmCtx& c, uint32_t cb_id, uint32_t arena_off, uint32_t bytes) {
    cb_reserve_back(cb_id, 1u);
    noc_async_read(get_noc_addr(c.map->my_xy & 0xFFu, (c.map->my_xy >> 8) & 0xFFu, c.arena + arena_off),
                   get_write_ptr(cb_id), bytes);
    noc_async_read_barrier();
    cb_push_back(cb_id, 1u);
}

}  // namespace dmk::prod
