// mk41 DMK Role A (20 cores A0..A19):
//   - Gang reducer for all 18 resident/MX matvecs (streaming A_WLAND_RING_BASE into 288-page a_ext::CB_LAND)
//   - Engram wkv (L1, L14): 5 tiles/core -> bf16 -> A0 8-chip AllGather (6400 B/chip) -> R0_ENGRAM_RING_BASE
//   - P3: A2..A12 -> A0 8-chip AllGather (768 B/chip) -> Q_P3_RING_BASE; A13 (idx.weights_proj * 1/64) -> Q;
//         A1 (hc_attn_fn fp32) -> 8-chip AllGather -> M_MIX_RING_BASE
//   - P5/P6: A0..A15 (wq_b) -> Q; A16..A19 (idx.wq_b, idx.wk) -> Q
//   - Full 20-core 2-pass decode attention T1..T7 (A0..A3 window 128, A4..A19 compressed 512 + combiners, A0 sink
//     reducer, A18..A19 inverse-RoPE) -> head-major o_g [8, 512] bf16 on A0 -> MSLOT_WO_IN(0)
//   - wo_a: A0..A15 (2 tiles/core) -> A0 [1024] bf16 -> MSLOT_WO_IN(1)
//   - wo_b: A0..A19 (8 tiles/core) -> R0_WOB_STAGE_BASE
//   - P17: A0 (ffn.gate fp32 192 B) -> 8-chip AllGather -> S_ROUTER_RING_BASE; A1 (hc_ffn_fn) -> M_MIX_RING_BASE;
//          A5..A13 (sh.w1, sh.w3 SwiGLU) -> Q's OFF_h_bcast[0..8]
//   - 20 of the 54 MX expert workers (w13 + SwiGLU -> Q; w2 -> A0..A19 slot 0)
//   - FFN w2 + sh.w2 (10-slot gang reduce, 8 tiles/core) -> R0_WOB_STAGE_BASE
//   - L40 LM head (3 passes of 180 + 180 + 145 tiles): optional DRAM logits dump + per-core argmax -> S_HEAD20_RING_BASE
#pragma once
#include "dmk_prod_common.hpp"

namespace dmk::role_a {

using namespace dmk::prod;

constexpr uint32_t F32_NEG_INF_BITS = 0xFF800000u;
static_assert(45u * sizeof(uint32_t) <= mk41::r::SIZE_counters,
              "Per-hub WOB counters c.cnt[40..44] must fit inside mk41::r::SIZE_counters");

FORCE_INLINE const volatile MxWorkerHdr tt_l1_ptr* mx_hdr_a(const DmCtx& c, const volatile DmkPlanHdr tt_l1_ptr* hdr) {
    return reinterpret_cast<const volatile MxWorkerHdr tt_l1_ptr*>(c.list + hdr->mx_plan_off);
}

FORCE_INLINE void publish_cb(uint32_t cb, uint32_t npages) {
    cb_reserve_back(cb, npages);
    cb_push_back(cb, npages);
}

// Wait for `ntiles * nslot` partials on `ring_sub` (0..3) and push zero-copy OP_REDUCE_LAND over 4x288-page CB_LAND.
// `out_mode`: 0 = fp32 CB_red_out, 1 = fp32 CB_mx_acc (BRISC), 2 = fused bf16 CB_SWIG_O (zero CB_red_out spill / OP_TYPECAST).
__attribute__((noinline)) inline bool reduce_w_ring_to_cb(
    DmCtx& c, uint32_t ring_sub, uint32_t ntiles, uint32_t nslot,
    uint32_t& land_wr, uint32_t (&red_expect)[4], uint32_t tag, uint32_t out_mode = 0u) {
    const uint32_t npages = ntiles * nslot;
    red_expect[ring_sub] += npages;
    const uint32_t cnt_addr = reinterpret_cast<uint32_t>(&c.cnt[CNT_RED_RING0 + ring_sub]);
    if (!wait_epoch(c, cnt_addr, red_expect[ring_sub], tag)) {
        return false;
    }

    const uint32_t skip_slots = (ring_sub - land_wr) & 3u;
    for (uint32_t s = 0u; s <= skip_slots; ++s) {
        cb_reserve_back(a_ext::CB_LAND, 288u);
        cb_push_back(a_ext::CB_LAND, 288u);
    }
    land_wr = (ring_sub + 1u) & 3u;

    push_ctrl_op(OP_REDUCE_LAND, ntiles, nslot, out_mode, skip_slots);
    return true;
}

// Read `ntiles` bf16 pages fused directly into CB_SWIG_O by OP_REDUCE_LAND (out_mode=2) or OP_TYPECAST
// and write contiguous `ntiles * 64` bytes to `(dst_xy, dst_l1)` + atomic inc `cnt_l1` by `inc`.
__attribute__((noinline)) inline void cast_and_send_bf16(
    const DmCtx& c, uint32_t ntiles, uint32_t dst_xy, uint32_t dst_l1, uint32_t cnt_l1, uint32_t inc = 1u) {
    const uint32_t stage = c.arena + A_STAGE_TMP;
    for (uint32_t p = 0; p < ntiles; ++p) {
        cb_wait_front(CB_SWIG_O, 1u);
        const volatile uint32_t tt_l1_ptr* s =
            reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_read_ptr(CB_SWIG_O));
        volatile uint32_t tt_l1_ptr* d =
            reinterpret_cast<volatile uint32_t tt_l1_ptr*>(stage + p * 64u);
        for (uint32_t w = 0; w < 16u; ++w) {
            d[w] = s[w];
        }
        cb_pop_front(CB_SWIG_O, 1u);
    }
    write_partial_inc(dst_xy, dst_l1, stage, ntiles * 64u, cnt_l1, inc);
}

// Read 8 [1x32] bf16 pages fused into CB_SWIG_O and write directly in 32x32 tilized face layout to R0's WOB stage!
// Core `a_idx` (0..19) owns rows `8*sub .. 8*sub+7` (`sub = a_idx & 3`) of hub `dst_h = a_idx >> 2`'s 32x32 bf16 tile:
// cols 0..15 sit contiguously at `base_off` (256 B) and cols 16..31 sit contiguously at `base_off + 512` (256 B).
__attribute__((noinline)) inline void cast_and_send_wob_tilized_bf16(
    const DmCtx& c, uint32_t a_idx, uint32_t r0_xy, uint32_t wob_stage_base) {
    const uint32_t stage = c.arena + A_STAGE_TMP;
    volatile uint32_t tt_l1_ptr* left = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(stage);
    volatile uint32_t tt_l1_ptr* right = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(stage + 256u);
    for (uint32_t row = 0; row < 8u; ++row) {
        cb_wait_front(CB_SWIG_O, 1u);
        const volatile uint32_t tt_l1_ptr* s =
            reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_read_ptr(CB_SWIG_O));
        for (uint32_t w = 0; w < 8u; ++w) {
            left[row * 8u + w] = s[w];
            right[row * 8u + w] = s[8u + w];
        }
        cb_pop_front(CB_SWIG_O, 1u);
    }
    fence_l1_stores(stage + 508u);
    const uint32_t dst_h = a_idx >> 2;
    const uint32_t sub = a_idx & 3u;
    const uint32_t base_off = dst_h * 2048u + (sub >> 1) * 1024u + (sub & 1u) * 256u;
    const uint32_t rx = r0_xy & 0xFFu, ry = (r0_xy >> 8) & 0xFFu;
    noc_async_write(stage, get_noc_addr(rx, ry, wob_stage_base + base_off), 256u);
    noc_async_write(stage + 256u, get_noc_addr(rx, ry, wob_stage_base + base_off + 512u), 256u);
    noc_async_writes_flushed();
    const uint32_t hub_cnt_l1 = c.arena + mk41::r::OFF_counters + (40u + dst_h) * 4u;
    noc_semaphore_inc(get_noc_addr(rx, ry, hub_cnt_l1), 1u);
}

// Run BRISC half of 20-core 2-pass decode attention T1..T7 and multicast head-major o_g [8, 512] bf16 via MSLOT_WO_IN(0)
__attribute__((noinline)) inline bool run_attn_brisc(
    DmCtx& c, uint32_t tok_it, uint32_t l_idx, uint32_t n_active_a, uint32_t& og_seq) {
    const uint32_t a_idx = c.index;
    const bool is_comb = (a_idx >= 4u);
    const bool is_rope = (a_idx >= 18u);
    const bool is_red  = (a_idx == 0u);
    const bool has_kv  = (a_idx < n_active_a);
    const uint32_t role_bits = (is_comb ? 1u : 0u) | (is_rope ? 2u : 0u) | (is_red ? 4u : 0u) |
                               (has_kv ? 8u : 0u) | (n_active_a << 8);

    push_ctrl_op(OP_ATTN_FULL, role_bits, F32_ATTN_SCALE, 0u, 0u);

    const uint32_t a0_xy = c.map->a_xy[0];
    const uint32_t row_off = f32_tile_off(a_idx, 0u);

    if (has_kv) {
        // B1: local max row (8 fp32s = 32 B) -> OFF_GMAX row `a_idx` on active A cores 0..n_active_a-1 + inc CNT_GMAX_ARR
        cb_wait_front(a_ext::CB_LMAX, 1u);
        {
            const uint32_t src = get_read_ptr(a_ext::CB_LMAX);
            uint32_t dst_i = (a_idx < n_active_a) ? a_idx : 0u;
            for (uint32_t i = 0; i < n_active_a; ++i) {
                const uint32_t xy = c.map->a_xy[dst_i];
                noc_async_write(src, get_noc_addr(xy & 0xFFu, (xy >> 8) & 0xFFu, c.arena + a_ext::OFF_GMAX + row_off), 32u);
                if (++dst_i == n_active_a) dst_i = 0u;
            }
            noc_async_writes_flushed();
            dst_i = (a_idx < n_active_a) ? a_idx : 0u;
            for (uint32_t i = 0; i < n_active_a; ++i) {
                const uint32_t xy = c.map->a_xy[dst_i];
                noc_semaphore_inc(get_noc_addr(xy & 0xFFu, (xy >> 8) & 0xFFu,
                                               c.arena + mk41::a::OFF_counters + CNT_GMAX_ARR * 4u),
                                  1u);
                if (++dst_i == n_active_a) dst_i = 0u;
            }
        }
        cb_pop_front(a_ext::CB_LMAX, 1u);

        // B2: exp-sum row (32 B) -> OFF_LG row `a_idx` on reducer A0 + inc A0's CNT_R0_BAR
        cb_wait_front(a_ext::CB_L, 1u);
        write_partial_inc(a0_xy, c.arena + a_ext::OFF_LG + row_off, get_read_ptr(a_ext::CB_L), 32u,
                          c.arena + mk41::a::OFF_counters + CNT_R0_BAR * 4u, 1u);
        cb_pop_front(a_ext::CB_L, 1u);

        // B3: 16 [16x32] fp32 partial tiles (2048 B each) -> OFF_COMB slot `a_idx` on combiners A4..A19 + inc CNT_COMB_ARR
        for (uint32_t j0 = 0; j0 < 16u; j0 += 4u) {
            cb_wait_front(a_ext::CB_O, j0 + 4u);
            const uint32_t src_base = get_read_ptr(a_ext::CB_O);
            for (uint32_t jj = 0; jj < 4u; ++jj) {
                const uint32_t j = j0 + ((jj + a_idx) & 3u);
                const uint32_t cxy = c.map->a_xy[4u + j];
                noc_async_write(src_base + j * a_ext::PG_O,
                                get_noc_addr(cxy & 0xFFu, (cxy >> 8) & 0xFFu,
                                             c.arena + a_ext::OFF_COMB + a_idx * a_ext::PG_COMB),
                                a_ext::PG_O);
            }
        }
        noc_async_writes_flushed();
        for (uint32_t jj = 0; jj < 16u; ++jj) {
            const uint32_t j = (jj + a_idx) & 15u;
            const uint32_t cxy = c.map->a_xy[4u + j];
            noc_semaphore_inc(get_noc_addr(cxy & 0xFFu, (cxy >> 8) & 0xFFu,
                                           c.arena + mk41::a::OFF_counters + CNT_COMB_ARR * 4u),
                              1u);
        }
        cb_pop_front(a_ext::CB_O, 16u);
    }

    // B4 (reducer A0): send 8 fp32 reciprocal denominators (32 B) in reverse order A19..A4 -> A_STAGE_TMP + 3840
    if (is_red) {
        cb_wait_front(a_ext::CB_R, 1u);
        const uint32_t r_src = get_read_ptr(a_ext::CB_R);
        for (uint32_t jj = 16u; jj > 0u; ) {
            const uint32_t j = --jj;
            const uint32_t cxy = c.map->a_xy[4u + j];
            noc_async_write(r_src,
                            get_noc_addr(cxy & 0xFFu, (cxy >> 8) & 0xFFu, c.arena + A_STAGE_TMP + 3840u),
                            32u);
        }
        noc_async_writes_flushed();
        for (uint32_t jj = 16u; jj > 0u; ) {
            const uint32_t j = --jj;
            const uint32_t cxy = c.map->a_xy[4u + j];
            noc_semaphore_inc(get_noc_addr(cxy & 0xFFu, (cxy >> 8) & 0xFFu,
                                           c.arena + mk41::a::OFF_counters + CNT_C_DONE * 4u),
                              1u);
        }
        cb_pop_front(a_ext::CB_R, 1u);
    }

    // B5 (combiners A4..A19): unpack [16x32] bf16 CB_OUT -> head-major o_g [8, 512] bf16 on A0 OFF_act_in
    if (is_comb) {
        const uint32_t j = a_idx - 4u;
        cb_wait_front(a_ext::CB_OUT, 1u);
        const uint32_t out_rd = get_read_ptr(a_ext::CB_OUT);
        const uint32_t stage = c.arena + A_STAGE_TMP;
        for (uint32_t h = 0; h < 8u; ++h) {
            const volatile uint32_t tt_l1_ptr* f0 =
                reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(out_rd + h * 32u);
            const volatile uint32_t tt_l1_ptr* f1 =
                reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(out_rd + 512u + h * 32u);
            volatile uint32_t tt_l1_ptr* d =
                reinterpret_cast<volatile uint32_t tt_l1_ptr*>(stage + h * 64u);
            for (uint32_t w = 0; w < 8u; ++w) {
                d[w] = f0[w];
                d[8u + w] = f1[w];
            }
        }
        fence_l1_stores(stage + 508u);
        for (uint32_t h = 0; h < 8u; ++h) {
            noc_async_write(stage + h * 64u,
                            get_noc_addr(a0_xy & 0xFFu, (a0_xy >> 8) & 0xFFu,
                                         c.arena + mk41::a::OFF_act_in + (h * 16u + j) * 64u),
                            64u);
        }
        noc_async_writes_flushed();
        noc_semaphore_inc(get_noc_addr(a0_xy & 0xFFu, (a0_xy >> 8) & 0xFFu,
                                       c.arena + mk41::a::OFF_counters + (CNT_AUX_RING0 + 1u) * 4u),
                          1u);
        cb_pop_front(a_ext::CB_OUT, 1u);
    }

    ++og_seq;
    if (is_red) {
        if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_AUX_RING0 + 1u]), og_seq * 16u, 0x60u)) {
            return false;
        }
        mcast_all_mk(c, c.arena + mk41::a::OFF_act_in, c.arena + mk41::a::OFF_act_in, 8192u, MSLOT_WO_IN,
                     ep_of(tok_it, l_idx, 0u));
    }
    return true;
}

__attribute__((noinline)) inline void run_brisc(DmCtx& c) {
    const volatile DmkPlanHdr tt_l1_ptr* hdr = plan_hdr(c);
    const volatile MxWorkerHdr tt_l1_ptr* mh = mx_hdr_a(c, hdr);
    const uint32_t l_start = hdr->layer_start;
    const uint32_t l_end = l_start + hdr->layer_count;
    const uint32_t a_idx = c.index;
    const uint32_t a0_xy = c.map->a_xy[0];
    const uint32_t q_xy = c.map->q_xy;
    const uint32_t r0_xy = c.map->r_xy[0];
    const uint32_t s_xy = c.map->s_xy;
    const uint32_t m_xy = c.map->m_xy;
    const uint32_t stage = c.arena + A_STAGE_TMP;
    const uint32_t ccmd_stage = stage + 4096u;

    // Pin resident multicast landing CBs for MX worker
    cb_reserve_back(mk41::a::CB_act_in, 256u);
    cb_push_back(mk41::a::CB_act_in, 256u);
    cb_reserve_back(mk41::a::CB_cb_h, 63u);
    cb_push_back(mk41::a::CB_cb_h, 63u);
    if (a_idx == 0u) {
        volatile uint32_t tt_l1_ptr* rb_init =
            reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + a_ext::OFF_RBUILD);
        for (uint32_t i = 0; i < (a_ext::PG_RB >> 2); ++i) rb_init[i] = 0u;
    }

    uint32_t red_expect[4] = {0u, 0u, 0u, 0u};
    uint32_t land_wr = 0u;
    uint32_t r0_aux_cseq = 0u;
    uint32_t a0_eg_bar_expect = 0u;
    uint32_t a0_p3_bar_expect = 0u;
    uint32_t q_cseq_mirror = 0u;
    uint32_t a1_m_cseq = 0u;
    uint32_t s_cseq_mirror = 0u;
    uint32_t og_seq = 0u;
    uint32_t woa_seq = 0u;
    uint32_t r0_wob_seq = 0u;
    uint32_t body_idx = 0u;
    uint32_t head_seq = 0u;

    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    uint32_t tok_it = 0u;
    while (loop.next()) {
        if (!wait_tok_start(c, tok_it, 0x61u)) break;
        const volatile TokBcast tt_l1_ptr* tb = tok_bcast(c);
        if (tb->flags & TOK_FLAG_STOP) break;

        // Mirror R0's CNT_AUX_RING0 slot advance when R0 executes on-card embedding AG at token start
        if (!((tb->flags & TOK_FLAG_SEEDED_X) || l_start > 0u)) {
            ++r0_aux_cseq;
        }

        bool ok = true;
        for (uint32_t L = l_start; L < l_end; ++L) {
            const uint32_t l_idx = L - l_start;
            const uint32_t slot4 = l_idx & 3u;

            if (is_head_layer(L)) {
                if (tb->flags & TOK_FLAG_SKIP_HEAD) continue;
                // L40 head.weight: 3 passes of 180 + 180 + 145 tiles across ring_sub = 0, 1, 2
                uint32_t best_key = 0u, best_bits = F32_NEG_INF_BITS, best_vid = 0xFFFFFFFFu;
                const bool dump_logits = (tb->flags & TOK_FLAG_DUMP_LOGITS) != 0u && tb->logits_dram_base != 0u;

                for (uint32_t p = 0; p < 3u; ++p) {
                    uint32_t nt = 9u;
                    if (p == 2u) {
                        nt = (a_idx < 16u) ? 9u : ((a_idx == 16u) ? 1u : 0u);
                    }
                    if (!nt) {
                        continue;
                    }
                    if (!reduce_w_ring_to_cb(c, p, nt, 24u, land_wr, red_expect, 0x62u, 1u)) { ok = false; break; }
                    for (uint32_t lt = 0; lt < nt; ++lt) {
                        cb_wait_front(mk41::a::CB_mx_acc, 1u);
                        const uint32_t rd_l1 = get_read_ptr(mk41::a::CB_mx_acc);
                        const uint32_t local_j = p * 180u + a_idx * 9u + lt;
                        if (dump_logits) {
                            dram_write(0u, tb->logits_dram_base + local_j * 128u, rd_l1, 128u);
                        }
                        const volatile uint32_t tt_l1_ptr* lv =
                            reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(rd_l1);
                        const uint32_t base_vid = c.chip * 16160u + local_j * 32u;
                        for (uint32_t col = 0; col < 32u; ++col) {
                            const uint32_t bits = lv[col];
                            const uint32_t key = f32_key(bits);
                            const uint32_t vid = base_vid + col;
                            if (best_vid == 0xFFFFFFFFu || key > best_key || (key == best_key && vid < best_vid)) {
                                best_key = key;
                                best_bits = bits;
                                best_vid = vid;
                            }
                        }
                        cb_pop_front(mk41::a::CB_mx_acc, 1u);
                    }
                }
                if (!ok) break;

                volatile uint32_t tt_l1_ptr* am = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(stage);
                am[0] = best_bits;
                am[1] = best_vid;
                am[2] = 0u;
                am[3] = 0u;
                const uint32_t s_dst = c.arena + S_HEAD20_RING_BASE + (head_seq & 3u) * S_HEAD20_RING_STRIDE + a_idx * 16u;
                const uint32_t s_cnt = c.arena + mk41::s::OFF_counters + (CNT_RED_RING0 + (head_seq & 3u)) * 4u;
                write_partial_inc(s_xy, s_dst, stage, 16u, s_cnt, 1u);
                ++head_seq;
                continue;
            }

            // ---- 1. Engram wkv (mv_id = 0, ring_sub = 0) on L1 / L14 when !(tb->flags & TOK_FLAG_IMAGE) ----
            if (is_engram_layer(L) && !(tb->flags & TOK_FLAG_IMAGE)) {
                if (!reduce_w_ring_to_cb(c, 0u, 5u, 24u, land_wr, red_expect, 0x63u, 2u)) { ok = false; break; }
                // Reuse A0_P3_STAGE_BASE[0..6400) for gathering 20 x 320 B = 6400 B (5 blocks x 1280 B/chip)!
                // Note: j in 0..99 is ordered 5 blocks x 20 tiles/block (640 dims = 20 tiles per block!), so
                // a_idx in 0..19 owns 5 contiguous tiles within block `a_idx / 4`, sub-offset `(a_idx % 4) * 320`!
                cast_and_send_bf16(c, 5u, a0_xy, c.arena + A0_P3_STAGE_BASE + a_idx * 320u,
                                   c.arena + mk41::a::OFF_counters + CNT_RED_ARR * 4u, 1u);
                a0_eg_bar_expect += 20u;
                if (a_idx == 0u) {
                    if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_RED_ARR]), a0_eg_bar_expect, 0x64u)) {
                        ok = false; break;
                    }
                    const uint32_t dst_ring = c.arena + R0_ENGRAM_RING_BASE + (r0_aux_cseq & 3u) * R0_ENGRAM_RING_STRIDE;
                    const uint32_t sem_l1 = c.arena + mk41::r::OFF_counters + (CNT_AUX_RING0 + (r0_aux_cseq & 3u)) * 4u;
                    mk41::CCmd cmd = make_ag_cmd(c, c.arena + A0_P3_STAGE_BASE, 6400u, r0_xy, dst_ring, 6400u,
                                                 sem_l1, r0_aux_cseq);
                    post_ccmd(c, CPROD_A0, ccmd_stage, cmd);
                }
                ++r0_aux_cseq;
            }

            // ---- 2. P3 (mv_id = 1..6, ring_sub = 1) ----
            const uint32_t p3_stage = c.arena + A0_P3_STAGE_BASE + slot4 * A0_P3_STAGE_STRIDE;
            const uint32_t p3_cnt_l1 = c.arena + mk41::a::OFF_counters + (CNT_AUX_RING0 + 3u) * 4u;
            if (a_idx == 1u) {
                // hc_attn_fn (mv_id = 6): 1 fp32 tile (128 B) -> 4-slot async staging ring -> CPROD_A1 AG to M_MIX_RING_BASE
                if (!reduce_w_ring_to_cb(c, 1u, 1u, 24u, land_wr, red_expect, 0x65u, 1u)) { ok = false; break; }
                const uint32_t ag_buf = stage + 2048u + (a1_m_cseq & 3u) * 256u;
                volatile uint32_t tt_l1_ptr* m_st = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(ag_buf);
                cb_wait_front(mk41::a::CB_mx_acc, 1u);
                {
                    const volatile uint32_t tt_l1_ptr* m_rd =
                        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_read_ptr(mk41::a::CB_mx_acc));
                    for (uint32_t w = 0; w < 32u; ++w) m_st[w] = m_rd[w];
                }
                cb_pop_front(mk41::a::CB_mx_acc, 1u);
                dmk_rs8::rs8_fence_l1(ag_buf + 124u);
                const uint32_t dst_ring = c.arena + M_MIX_RING_BASE + (a1_m_cseq & 3u) * M_MIX_RING_STRIDE;
                const uint32_t sem_l1 = c.arena + mk41::m::OFF_counters + (CNT_C_RING0 + (a1_m_cseq & 3u)) * 4u;
                mk41::CCmd cmd = make_ag_cmd(c, ag_buf, 128u, m_xy, dst_ring, 128u, sem_l1, a1_m_cseq);
                post_ccmd(c, CPROD_A1, ccmd_stage, cmd);
                ++a1_m_cseq;
            } else if (a_idx >= 2u && a_idx <= 6u) {
                if (!reduce_w_ring_to_cb(c, 1u, 1u, 24u, land_wr, red_expect, 0x66u, 2u)) { ok = false; break; }
                cast_and_send_bf16(c, 1u, a0_xy, p3_stage + (a_idx - 2u) * 64u, p3_cnt_l1, 1u);
            } else if (a_idx >= 7u && a_idx <= 8u) {
                if (!reduce_w_ring_to_cb(c, 1u, 1u, 24u, land_wr, red_expect, 0x66u, 2u)) { ok = false; break; }
                cast_and_send_bf16(c, 1u, a0_xy, p3_stage + 320u + (a_idx - 7u) * 64u, p3_cnt_l1, 1u);
            } else if (a_idx >= 9u && a_idx <= 10u && is_kv_src(L)) {
                if (!reduce_w_ring_to_cb(c, 1u, 1u, 24u, land_wr, red_expect, 0x66u, 2u)) { ok = false; break; }
                cast_and_send_bf16(c, 1u, a0_xy, p3_stage + 448u + (a_idx - 9u) * 64u, p3_cnt_l1, 1u);
            } else if (a_idx >= 11u && a_idx <= 12u && is_pair_r2_src(L)) {
                if (!reduce_w_ring_to_cb(c, 1u, 1u, 24u, land_wr, red_expect, 0x66u, 2u)) { ok = false; break; }
                cast_and_send_bf16(c, 1u, a0_xy, p3_stage + 576u + (a_idx - 11u) * 64u, p3_cnt_l1, 1u);
            } else if (a_idx == 13u && is_idx_src(L)) {
                // idx.weights_proj (mv_id = 5, replicated_pad32): scale by (128*32)^-0.5 = 1/64 and cast to bf16 -> Q!
                if (!reduce_w_ring_to_cb(c, 1u, 1u, 24u, land_wr, red_expect, 0x67u)) { ok = false; break; }
                push_ctrl_op(OP_MUL_TYPECAST, 1u, 0u, F32_INV_64, 0u);
                cb_wait_front(CB_SWIG_O, 1u);
                write_partial_inc(q_xy, c.arena + Q_STAGE_TMP + 32768u + slot4 * 64u, get_read_ptr(CB_SWIG_O), 64u,
                                  c.arena + mk41::q::OFF_counters + (CNT_RED_RING0 + 2u) * 4u, 1u);
                cb_pop_front(CB_SWIG_O, 1u);
            }

            if (a_idx == 0u) {
                const uint32_t n_p3_arr = 7u + (is_kv_src(L) ? 2u : 0u) + (is_pair_r2_src(L) ? 2u : 0u);
                a0_p3_bar_expect += n_p3_arr;
                if (!wait_epoch(c, p3_cnt_l1, a0_p3_bar_expect, 0x68u)) { ok = false; break; }
                const uint32_t dst_ring = c.arena + Q_P3_RING_BASE + (q_cseq_mirror & 3u) * Q_P3_RING_STRIDE;
                const uint32_t sem_l1 = c.arena + mk41::q::OFF_counters + (CNT_C_RING0 + (q_cseq_mirror & 3u)) * 4u;
                mk41::CCmd cmd = make_ag_cmd(c, p3_stage, 768u, q_xy, dst_ring, 768u, sem_l1, q_cseq_mirror);
                post_ccmd(c, CPROD_A0, ccmd_stage, cmd);
                ++q_cseq_mirror;
                if (is_idx_src(L) && comp_entries_at(L, tb->pos) > 512u) {
                    ++q_cseq_mirror;
                }
            }

            // ---- 3. P5 / P6 (wq_b & idx.wq_b on ring_sub = 2; idx.wk on ring_sub = 3) ----
            const uint32_t q_wqb_base = c.arena + Q_WQB_STAGE_BASE + slot4 * Q_WQB_STAGE_STRIDE;
            if (a_idx < 16u) {
                if (!reduce_w_ring_to_cb(c, 2u, 8u, 24u, land_wr, red_expect, 0x69u, 2u)) { ok = false; break; }
                cast_and_send_bf16(c, 8u, q_xy, q_wqb_base + a_idx * 512u,
                                   c.arena + mk41::q::OFF_counters + (CNT_RED_RING0 + 0u) * 4u, 1u);
            } else {
                if (is_idx_src(L)) {
                    if (!reduce_w_ring_to_cb(c, 2u, 4u, 24u, land_wr, red_expect, 0x6Au, 2u)) { ok = false; break; }
                    cast_and_send_bf16(c, 4u, q_xy, q_wqb_base + 8192u + (a_idx - 16u) * 256u,
                                       c.arena + mk41::q::OFF_counters + (CNT_RED_RING0 + 2u) * 4u, 1u);
                }
                if (emits_ckv_at(L, tb->pos)) {
                    if (!reduce_w_ring_to_cb(c, 3u, 1u, 16u, land_wr, red_expect, 0x6Bu, 2u)) { ok = false; break; }
                    cast_and_send_bf16(c, 1u, q_xy, q_wqb_base + 9216u + (a_idx - 16u) * 64u,
                                       c.arena + mk41::q::OFF_counters + (CNT_RED_RING0 + 1u) * 4u, 1u);
                }
            }

            // ---- 4. Full 20-core 2-pass Decode Attention T1..T7 -> MSLOT_WO_IN(0) ----
            {
                const uint32_t n_c_a = comp_entries_at(L, tb->pos);
                const uint32_t n_sel_a = is_csa_layer(L) ? ((n_c_a < 512u) ? n_c_a : 512u) : 0u;
                const uint32_t n_active_a = 4u + ((n_sel_a + 31u) >> 5);
                if (!run_attn_brisc(c, tok_it, l_idx, n_active_a, og_seq)) { ok = false; break; }
            }

            // ---- 5. wo_a (mv_id = 10, ring_sub = 3 on A0..A15) -> MSLOT_WO_IN(1) ----
            if (a_idx < 16u) {
                if (!reduce_w_ring_to_cb(c, 3u, 2u, 24u, land_wr, red_expect, 0x6Cu, 2u)) { ok = false; break; }
                cast_and_send_bf16(c, 2u, a0_xy, c.arena + mk41::a::OFF_act_in + a_idx * 128u,
                                   c.arena + mk41::a::OFF_counters + (CNT_AUX_RING0 + 2u) * 4u, 1u);
            }
            ++woa_seq;
            if (a_idx == 0u) {
                if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_AUX_RING0 + 2u]), woa_seq * 16u, 0x6Du)) {
                    ok = false; break;
                }
                mcast_all_mk(c, c.arena + mk41::a::OFF_act_in, c.arena + mk41::a::OFF_act_in, 2048u, MSLOT_WO_IN,
                             ep_of(tok_it, l_idx, 1u));
            }

            // ---- 6. wo_b (mv_id = 11, ring_sub = 0 on A0..A19) -> R0_WOB_STAGE_BASE ----
            if (!reduce_w_ring_to_cb(c, 0u, 8u, 24u, land_wr, red_expect, 0x6Eu, 2u)) { ok = false; break; }
            cast_and_send_wob_tilized_bf16(
                c, a_idx, r0_xy,
                c.arena + R0_WOB_STAGE_BASE + (r0_wob_seq & 1u) * R0_WOB_STAGE_STRIDE);
            ++r0_wob_seq;

            // ---- 7. P17 (mv_id = 12..15, ring_sub = 1): ffn.gate (A0), hc_ffn_fn, sh.w1+w3 ----
            if (a_idx == 0u) {
                if (!reduce_w_ring_to_cb(c, 1u, 2u, 24u, land_wr, red_expect, 0x6Fu, 1u)) { ok = false; break; }
                const uint32_t ag_buf = stage + 2048u + (s_cseq_mirror & 3u) * 256u;
                volatile uint32_t tt_l1_ptr* g_st = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(ag_buf);
                cb_wait_front(mk41::a::CB_mx_acc, 1u);
                {
                    const volatile uint32_t tt_l1_ptr* g_rd0 =
                        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_read_ptr(mk41::a::CB_mx_acc));
                    for (uint32_t w = 0; w < 32u; ++w) g_st[w] = g_rd0[w];
                }
                cb_pop_front(mk41::a::CB_mx_acc, 1u);
                cb_wait_front(mk41::a::CB_mx_acc, 1u);
                {
                    const volatile uint32_t tt_l1_ptr* g_rd1 =
                        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_read_ptr(mk41::a::CB_mx_acc));
                    for (uint32_t w = 0; w < 16u; ++w) g_st[32u + w] = g_rd1[w];
                }
                cb_pop_front(mk41::a::CB_mx_acc, 1u);
                dmk_rs8::rs8_fence_l1(ag_buf + 188u);
                const uint32_t dst_ring = c.arena + S_ROUTER_RING_BASE + (s_cseq_mirror & 3u) * S_ROUTER_RING_STRIDE;
                const uint32_t sem_l1 = c.arena + mk41::s::OFF_counters + (CNT_C_RING0 + (s_cseq_mirror & 3u)) * 4u;
                mk41::CCmd cmd = make_ag_cmd(c, ag_buf, 192u, s_xy, dst_ring, 192u, sem_l1, s_cseq_mirror);
                post_ccmd(c, CPROD_A0, ccmd_stage, cmd);
                ++s_cseq_mirror;
            } else if (a_idx == 1u) {
                if (!reduce_w_ring_to_cb(c, 1u, 1u, 24u, land_wr, red_expect, 0x70u, 1u)) { ok = false; break; }
                const uint32_t ag_buf = stage + 2048u + (a1_m_cseq & 3u) * 256u;
                volatile uint32_t tt_l1_ptr* m_st = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(ag_buf);
                cb_wait_front(mk41::a::CB_mx_acc, 1u);
                {
                    const volatile uint32_t tt_l1_ptr* m_rd =
                        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_read_ptr(mk41::a::CB_mx_acc));
                    for (uint32_t w = 0; w < 32u; ++w) m_st[w] = m_rd[w];
                }
                cb_pop_front(mk41::a::CB_mx_acc, 1u);
                dmk_rs8::rs8_fence_l1(ag_buf + 124u);
                const uint32_t dst_ring = c.arena + M_MIX_RING_BASE + (a1_m_cseq & 3u) * M_MIX_RING_STRIDE;
                const uint32_t sem_l1 = c.arena + mk41::m::OFF_counters + (CNT_C_RING0 + (a1_m_cseq & 3u)) * 4u;
                mk41::CCmd cmd = make_ag_cmd(c, ag_buf, 128u, m_xy, dst_ring, 128u, sem_l1, a1_m_cseq);
                post_ccmd(c, CPROD_A1, ccmd_stage, cmd);
                ++a1_m_cseq;
            } else if (a_idx >= 5u && a_idx <= 13u) {
                if (!reduce_w_ring_to_cb(c, 1u, 2u, 24u, land_wr, red_expect, 0x71u)) { ok = false; break; }
                push_ctrl_op(OP_SWIGLU, 1u, 0u, 0u, 1u);
                cb_wait_front(CB_SWIG_O, 1u);
                write_partial_inc(q_xy, c.arena + mk41::q::OFF_h_bcast + (a_idx - 5u) * 64u, get_read_ptr(CB_SWIG_O),
                                  64u, c.arena + mk41::q::OFF_counters + CNT_R0_BAR * 4u, 1u);
                cb_pop_front(CB_SWIG_O, 1u);
            }

            // ---- 8. MX routed w13 + SwiGLU -> MX routed w2 -> FFN w2 + sh.w2 10-slot gang reduce ----
            if (!mx_worker_brisc_w13<mk41::a::CB_mx_stage, mk41::a::CB_mx_dec,
                                     mk41::a::CB_mx_part, mk41::a::CB_mx_acc>(c, mh, tok_it, l_idx)) {
                ok = false; break;
            }
            if (!mx_worker_brisc_w2<mk41::a::CB_mx_stage, mk41::a::CB_mx_dec,
                                    mk41::a::CB_mx_part, mk41::a::CB_mx_acc>(c, mh, tok_it, l_idx, body_idx)) {
                ok = false; break;
            }
            if (!reduce_w_ring_to_cb(c, 2u, 8u, 10u, land_wr, red_expect, 0x72u, 2u)) { ok = false; break; }
            cast_and_send_wob_tilized_bf16(
                c, a_idx, r0_xy,
                c.arena + R0_WOB_STAGE_BASE + (r0_wob_seq & 1u) * R0_WOB_STAGE_STRIDE);
            ++r0_wob_seq;
            ++body_idx;
        }
        if (!ok) break;
        ++tok_it;
    }

    push_stop();
    cb_wait_front(mk41::a::CB_cb_h, 63u);
    cb_pop_front(mk41::a::CB_cb_h, 63u);
    cb_wait_front(mk41::a::CB_act_in, 256u);
    cb_pop_front(mk41::a::CB_act_in, 256u);
    c.cnt[CNT_PROG_BR] = DONE_MAGIC;
}

__attribute__((noinline)) inline void run_ncrisc(DmCtx& c) {
    const volatile DmkPlanHdr tt_l1_ptr* hdr = plan_hdr(c);
    const volatile MxWorkerHdr tt_l1_ptr* mh = mx_hdr_a(c, hdr);
    const uint32_t l_start = hdr->layer_start;
    const uint32_t l_end = l_start + hdr->layer_count;
    const uint32_t a_idx = c.index;
    const bool is_win  = (a_idx < 4u);
    const bool is_comb = (a_idx >= 4u);
    const bool is_rope = (a_idx >= 18u);
    const bool is_red  = (a_idx == 0u);

    init_mx_stage_exps(c.arena + mk41::a::OFF_mx_stage);

    // Pre-initialize unused rows of GMAX (-1e30f), LG (0), SINK (0), CS (0), MASK (0) once across persistent lifetime!
    {
        volatile uint32_t tt_l1_ptr* gmax = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + a_ext::OFF_GMAX);
        volatile uint32_t tt_l1_ptr* mask0 = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + a_ext::OFF_MASK);
        for (uint32_t i = 0; i < 1024u; ++i) {
            gmax[i] = F32_NEG_1E30;
            mask0[i] = 0u;
        }
        if (is_red) {
            volatile uint32_t tt_l1_ptr* lg = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + a_ext::OFF_LG);
            volatile uint32_t tt_l1_ptr* sk = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + a_ext::OFF_SINK);
            for (uint32_t i = 0; i < 1024u; ++i) {
                lg[i] = 0u;
                sk[i] = 0u;
            }
        }
        if (is_rope) {
            volatile uint32_t tt_l1_ptr* cs = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + a_ext::OFF_CS);
            for (uint32_t i = 0; i < 1024u; ++i) cs[i] = 0u;
        }
        volatile uint32_t tt_l1_ptr* kvz = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + mk41::a::OFF_kv_tiles);
        for (uint32_t i = 0; i < (mk41::a::SIZE_kv_tiles >> 2); ++i) kvz[i] = 0u;
        volatile uint32_t tt_l1_ptr* qrz = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + a_ext::OFF_QR);
        for (uint32_t i = 0; i < (32768u >> 2); ++i) qrz[i] = 0u;
        fence_l1_stores(c.arena + a_ext::OFF_QR + 32764u);
    }

    uint32_t gmax_expect = 0u;
    uint32_t lg_expect = 0u;
    uint32_t comb_expect = 0u;
    uint32_t b4_expect = 0u;
    uint32_t gmax_dirty_hi = 0u;
    uint32_t lg_dirty_hi = 0u;
    uint32_t kv_dirty[2] = {0u, 0u};
    uint32_t kv_half = 0u;
    uint32_t mask_valid_prev = 0xFFFFFFFFu;
    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    uint32_t tok_it = 0u;
    bool ldt_cached = false;
    while (loop.next()) {
        if (!wait_tok_start(c, tok_it, 0x73u)) break;
        const volatile TokBcast tt_l1_ptr* tb = tok_bcast(c);
        if (tb->flags & TOK_FLAG_STOP) break;
        if (!ldt_cached) {
            dram_read(0u, c.ldt_base, c.arena + a_ext::OFF_LDT_CACHE, 41u * sizeof(mk41::LayerDesc));
            invalidate_l1_cache();
            for (uint32_t LL = 0u; LL < 40u; ++LL) {
                const volatile mk41::LayerDesc tt_l1_ptr* ldt_ll =
                    reinterpret_cast<const volatile mk41::LayerDesc tt_l1_ptr*>(
                        c.arena + a_ext::OFF_LDT_CACHE + LL * sizeof(mk41::LayerDesc));
                noc_async_read(get_noc_addr_from_bank_id<true>(0u, ldt_ll->small_off + SLAB_ATTN_SINK),
                               c.arena + a_ext::OFF_SINK_CACHE + LL * 64u, 32u);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            ldt_cached = true;
        }

        bool ok = true;
        for (uint32_t L = l_start; L < l_end; ++L) {
            if (is_head_layer(L)) {
                continue;
            }
            const uint32_t l_idx = L - l_start;
            const volatile mk41::LayerDesc tt_l1_ptr* ldt =
                reinterpret_cast<const volatile mk41::LayerDesc tt_l1_ptr*>(
                    c.arena + a_ext::OFF_LDT_CACHE + L * sizeof(mk41::LayerDesc));
            const uint32_t pos = tb->pos;
            const uint32_t n_c = comp_entries_at(L, pos);
            const uint32_t n_sel = is_csa_layer(L) ? ((n_c < 512u) ? n_c : 512u) : 0u;
            const uint32_t n_active_a = 4u + ((n_sel + 31u) >> 5);
            const bool has_kv = (a_idx < n_active_a);
            const bool early_reuse_kv = is_reuse_layer(L) && (l_start == 0u) && !is_win && has_kv;

            auto issue_kv_and_mask = [&]() -> bool {
                const volatile uint32_t tt_l1_ptr* sel_idxs =
                    reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.arena + OFF_TOP512_BCAST);

                uint32_t valid = 0u;
                cb_reserve_back(mk41::a::CB_kv_tiles, 16u);
                const uint32_t kvr = get_write_ptr(mk41::a::CB_kv_tiles);
                bool any_read_local = false;

                for (uint32_t k = 0; k < 32u; ++k) {
                    const uint32_t dst_row = kvr + k * 1024u;
                    bool row_ok = false;
                    if (is_win) {
                        const uint32_t s = a_idx * 32u + k;
                        const uint32_t d = ((pos & 127u) + 128u - s) & 127u;
                        row_ok = (static_cast<int32_t>(pos) - static_cast<int32_t>(d)) >= 0;
                        if (row_ok) {
                            noc_async_read(get_noc_addr_from_bank_id<true>(s % 12u, ldt->ring_addr + (s / 12u) * 1024u),
                                           dst_row, 1024u);
                            any_read_local = true;
                        }
                    } else {
                        const uint32_t idx = (a_idx - 4u) * 32u + k;
                        if (idx < n_sel) {
                            const uint32_t g = (n_c <= 512u) ? idx : sel_idxs[idx];
                            if (g < n_c) {
                                row_ok = true;
                                noc_async_read(get_noc_addr_from_bank_id<true>(g % 12u, ldt->ckv_addr + (g / 12u) * 1024u),
                                               dst_row, 1024u);
                                any_read_local = true;
                            }
                        }
                    }
                    if (row_ok) {
                        valid |= (1u << k);
                        kv_dirty[kv_half] |= (1u << k);
                    } else if (kv_dirty[kv_half] & (1u << k)) {
                        volatile uint32_t tt_l1_ptr* z = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(dst_row);
                        for (uint32_t w = 0; w < 256u; ++w) z[w] = 0u;
                        kv_dirty[kv_half] &= ~(1u << k);
                    }
                }
                kv_half ^= 1u;

                if (n_active_a < gmax_dirty_hi) {
                    uint32_t last_g = 0u;
                    for (uint32_t r = n_active_a; r < gmax_dirty_hi; ++r) {
                        const uint32_t roff = c.arena + a_ext::OFF_GMAX + f32_tile_off(r, 0u);
                        volatile uint32_t tt_l1_ptr* gr = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(roff);
                        for (uint32_t h = 0; h < 8u; ++h) gr[h] = F32_NEG_1E30;
                        last_g = roff + 28u;
                    }
                    fence_l1_stores(last_g);
                }
                gmax_dirty_hi = n_active_a;

                if (is_red) {
                    if (n_active_a < lg_dirty_hi) {
                        uint32_t last_l = 0u;
                        for (uint32_t r = n_active_a; r < lg_dirty_hi; ++r) {
                            const uint32_t roff = c.arena + a_ext::OFF_LG + f32_tile_off(r, 0u);
                            volatile uint32_t tt_l1_ptr* lr = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(roff);
                            for (uint32_t h = 0; h < 8u; ++h) lr[h] = 0u;
                            last_l = roff + 28u;
                        }
                        fence_l1_stores(last_l);
                    }
                    lg_dirty_hi = n_active_a;
                }

                const uint32_t sc_addr = c.arena + a_ext::OFF_SINK_CACHE + L * 64u;
                const volatile uint32_t tt_l1_ptr* sc = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(sc_addr);
                const uint32_t gdst_addr = c.arena + a_ext::OFF_GMAX + f32_tile_off(20u, 0u);
                volatile uint32_t tt_l1_ptr* gdst = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(gdst_addr);
                for (uint32_t w = 0u; w < 8u; ++w) {
                    gdst[w] = sc[w];
                }
                fence_l1_stores(gdst_addr + 28u);
                if (is_red) {
                    const uint32_t sdst_addr = c.arena + a_ext::OFF_SINK;
                    volatile uint32_t tt_l1_ptr* sdst =
                        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(sdst_addr);
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        sdst[w] = sc[w];
                    }
                    fence_l1_stores(sdst_addr + 28u);
                }

                cb_reserve_back(a_ext::CB_MASK, 1u);
                const uint32_t mask_diff = valid ^ mask_valid_prev;
                if (mask_diff) {
                    const uint32_t mask_base = get_write_ptr(a_ext::CB_MASK);
                    volatile uint32_t tt_l1_ptr* m = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(mask_base);
                    uint32_t last_k = 0u;
                    for (uint32_t k = 0; k < 32u; ++k) {
                        if (mask_diff & (1u << k)) {
                            const uint32_t v = (valid & (1u << k)) ? 0u : F32_NEG_INF_BITS;
                            volatile uint32_t tt_l1_ptr* r0 = m + (f32_tile_off(k, 0u) >> 2);
                            volatile uint32_t tt_l1_ptr* r1 = m + (f32_tile_off(k, 16u) >> 2);
                            for (uint32_t i = 0; i < 16u; ++i) {
                                r0[i] = v;
                                r1[i] = v;
                            }
                            last_k = k;
                        }
                    }
                    fence_l1_stores(mask_base + f32_tile_off(last_k, 16u) + 60u);
                    mask_valid_prev = valid;
                }
                cb_push_back(a_ext::CB_MASK, 1u);
                return any_read_local;
            };

            // On the 30 CSA reuse layers, OFF_TOP512_BCAST and ckv_addr are already immutable at layer start:
            // pre-issue all 32x1024 B compressed KV reads on A4..A19 in the P1..P3 shadow before wq_b!
            bool any_read = false;
            if (early_reuse_kv) {
                any_read = issue_kv_and_mask();
            }

            // 1. Wait for Q BRISC to commit ring_addr / ckv_addr DRAM writes (MSLOT_AUX sub=0)
            if (!wait_mslot(c, MSLOT_AUX, ep_of(tok_it, l_idx, 0u), 0x74u)) {
                ok = false; break;
            }
            if (has_kv && is_win) {
                any_read = issue_kv_and_mask();
            }

            // Combiners A18, A19 always run inverse-RoPE in T7 (even when has_kv == false!); OFF_ROPE_BCAST is immutable.
            if (is_rope) {
                cb_reserve_back(a_ext::CB_CS, 1u);
                volatile uint32_t tt_l1_ptr* cs =
                    reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(a_ext::CB_CS));
                const uint32_t rt = a_idx - 18u;
                const volatile uint32_t tt_l1_ptr* cos_tab =
                    reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(
                        c.arena + OFF_ROPE_BCAST + (is_csa_layer(L) ? 256u : 0u));
                const volatile uint32_t tt_l1_ptr* sin_tab = cos_tab + 32u;
                for (uint32_t f = 0; f < 2u; ++f) {
                    for (uint32_t m = 0; m < 8u; ++m) {
                        const uint32_t pair = rt * 16u + f * 8u + m;
                        const uint32_t cv = cos_tab[pair];
                        const uint32_t sv = sin_tab[pair];
                        for (uint32_t r = 0; r < 8u; ++r) {
                            cs[f * 256u + r * 16u + 2u * m] = cv;
                            cs[f * 256u + r * 16u + 2u * m + 1u] = sv;
                        }
                    }
                }
                cb_push_back(a_ext::CB_CS, 1u);
            }

            // Early publish of window / reuse KV + SINK before MSLOT_AUX(1) so TRISC runs T1 during wq_b RoPE!
            if (has_kv && (is_win || early_reuse_kv)) {
                if (any_read) {
                    noc_async_read_barrier();
                }
                cb_push_back(mk41::a::CB_kv_tiles, 16u);
                if (is_red) {
                    publish_cb(a_ext::CB_SINK, 1u);
                }
            }

            // 2. Wait for OFF_q_bcast rotated wq_b (MSLOT_AUX sub=1) and DMA 8 KB q -> CB_QR BEFORE MSLOT_S_IDX
            if (!wait_mslot(c, MSLOT_AUX, ep_of(tok_it, l_idx, 1u), 0x7Au)) {
                ok = false; break;
            }
            if (has_kv) {
                const uint32_t self_xy = c.map->a_xy[a_idx];
                cb_reserve_back(a_ext::CB_QR, 16u);
                noc_async_read(
                    get_noc_addr(self_xy & 0xFFu, (self_xy >> 8) & 0xFFu, c.arena + mk41::a::OFF_q_bcast),
                    get_write_ptr(a_ext::CB_QR), 8192u);
                noc_async_read_barrier();
                cb_push_back(a_ext::CB_QR, 16u);
            }

            // 3. On CSA layers wait MSLOT_S_IDX, then finish remaining !is_win && !early_reuse_kv KV loads on index layers
            if (is_csa_layer(L)) {
                if (!wait_mslot(c, MSLOT_S_IDX, ep_of(tok_it, l_idx, 0u), 0x75u)) {
                    ok = false; break;
                }
                if (has_kv && !is_win && !early_reuse_kv) {
                    any_read = issue_kv_and_mask();
                    if (any_read) {
                        noc_async_read_barrier();
                    }
                    cb_push_back(mk41::a::CB_kv_tiles, 16u);
                }
            }

            // 3. Attention inter-core landings -> publish GMAX (active KV cores), LG (A0), COMB & RB (all combiners)
            if (has_kv) {
                gmax_expect += n_active_a;
                if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_GMAX_ARR]), gmax_expect, 0x76u)) {
                    ok = false; break;
                }
                publish_cb(a_ext::CB_GMAX, 1u);
            }

            if (is_red) {
                lg_expect += n_active_a;
                if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_R0_BAR]), lg_expect, 0x77u)) {
                    ok = false; break;
                }
                publish_cb(a_ext::CB_LG, 1u);
            }
            if (is_comb) {
                comb_expect += n_active_a;
                if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_COMB_ARR]), comb_expect, 0x78u)) {
                    ok = false; break;
                }
                publish_cb(a_ext::CB_COMB, 20u);
                ++b4_expect;
                if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_C_DONE]), b4_expect, 0x79u)) {
                    ok = false; break;
                }
                const volatile uint32_t tt_l1_ptr* r =
                    reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.arena + A_STAGE_TMP + 3840u);
                volatile uint32_t tt_l1_ptr* rb =
                    reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + a_ext::OFF_RB);
                for (uint32_t h = 0; h < 8u; ++h) {
                    const uint32_t v = r[h];
                    volatile uint32_t tt_l1_ptr* rb0 = rb + h * 16u;
                    volatile uint32_t tt_l1_ptr* rb1 = rb + 256u + h * 16u;
                    for (uint32_t col = 0; col < 16u; ++col) {
                        rb0[col] = v;
                        rb1[col] = v;
                    }
                }
                fence_l1_stores(c.arena + a_ext::OFF_RB + (256u + 7u * 16u + 15u) * 4u);
                publish_cb(a_ext::CB_RB, 1u);
            }

            // 4. MX expert page streaming (w13 + w2)
            if (!mx_worker_ncrisc_layer<mk41::a::CB_mx_stage, a_ext::OFF_MX_PG_BUF>(c, mh, tok_it, l_idx)) {
                ok = false; break;
            }
        }
        if (!ok) break;
        ++tok_it;
    }
    c.cnt[CNT_PROG_NC] = DONE_MAGIC;
}

}  // namespace dmk::role_a
