// mk41 DMK Role R (5 hubs R0..R4): residual stream x[4, 5120] (1024 dims = 1 dense 32x32 tile per hub per copy),
// embedding load, Engram normalized-dot gate + residual add, fused mHC pre-collapse + dual sumsq + 5120-dim RMSNorm +
// act_in + row_mhc multicast, 8-chip bf16 AllReduce unpack + fp32 sum, mHC post-mix, and L40 final norm!
#pragma once
#include "dmk_prod_common.hpp"

namespace dmk::role_r {

using namespace dmk::prod;

// Extract hub h's row_mhc slice: for each copy c=0..3, chip `ci` owns dims [ci*640 .. (ci+1)*640) of copy c's 5120 dims!
// Wait: hub h holds dims [h*1024 .. (h+1)*1024) of copy c! Which hubs overlap [ci*640 .. (ci+1)*640)?
// ANY overlap `[max(h*1024, ci*640) .. min((h+1)*1024, (ci+1)*640))` is written by hub `h` directly into R0's
// `OFF_act_in + 10240 + c * 1280 + (pos - ci*640) * 2`!
// Check that: across h=0..4, `[0..5120)` partitions `[ci*640 .. (ci+1)*640)` completely and disjointly!
// Every 32-bit word (`2` bf16s) is 4B-aligned because 640 and 1024 are both multiples of 128!
__attribute__((noinline)) inline void write_hub_row_mhc_overlap(const DmCtx& c, uint32_t h, uint32_t x_res_base,
                                                                uint32_t r0_xy, uint32_t stage_tmp) {
    const uint32_t h_lo = h * 1024u, h_hi = h_lo + 1024u;
    const uint32_t c_lo = c.chip * 640u, c_hi = c_lo + 640u;
    const uint32_t lo = h_lo > c_lo ? h_lo : c_lo;
    const uint32_t hi = h_hi < c_hi ? h_hi : c_hi;
    if (lo >= hi) {
        return;
    }
    const uint32_t sub_off = (lo - h_lo) * 2u;
    const uint32_t dst_in_c = (lo - c_lo) * 2u;
    const uint32_t bytes = (hi - lo) * 2u;
    const uint32_t rx = r0_xy & 0xFFu, ry = (r0_xy >> 8) & 0xFFu;
    for (uint32_t copy = 0; copy < 4u; ++copy) {
        const uint32_t dst_lin = stage_tmp + copy * 2048u;
        tile32_bf16_to_rows(x_res_base + copy * 2048u, dst_lin);
        noc_async_write(dst_lin + sub_off,
                        get_noc_addr(rx, ry, c.arena + mk41::r::OFF_act_in + 10240u + copy * 1280u + dst_in_c),
                        bytes);
    }
    noc_async_writes_flushed();
}

// Run sublayer pre-collapse + dual sumsq + R0 global rstd + M rstd handoff + 5120-dim RMSNorm + act_in multicast!
// `sub_kind`: 0 = Attn (MSLOT_ACT_ATTN, +row_mhc), 1 = FFN (MSLOT_ACT_FFN, +row_mhc), 2 = Head (MSLOT_ACT_HEAD, no mhc)
__attribute__((noinline)) inline bool run_sublayer_prenorm_brisc(
    DmCtx& c, uint32_t tok_it, uint32_t l_idx, uint32_t sub_kind,
    uint32_t& r0_bar_seq, uint32_t& rstats_ep_seq, uint32_t& m_rstd_seq) {
    const uint32_t h = c.index;
    const uint32_t r0_xy = c.map->r_xy[0];
    const uint32_t stage_tmp = c.arena + R0_STAGE_TMP;

    // 1. Collapse 4 copies with OFF_r_coef[0..3] -> CB_H_MID (bf16) and pack (sx, sh) -> CB_STAT (fp32)
    push_ctrl_op(OP_HUB_PRE_SUMSQ, 1u, 0u, c.arena + mk41::r::OFF_r_coef, 0u);

    cb_wait_front(r_ext::CB_STAT, 1u);
    const uint32_t stat_rd = get_read_ptr(r_ext::CB_STAT);
    // Send 16 bytes (word[0] = sx, word[1] = sh) to R0's OFF_r_stats + h * 16 + inc R0's CNT_R0_BAR
    const uint32_t bar_cnt_l1 = c.arena + mk41::r::OFF_counters + CNT_R0_BAR * 4u;
    write_partial_inc(r0_xy, c.arena + mk41::r::OFF_r_stats + h * 16u, stat_rd, 16u, bar_cnt_l1, 1u);
    cb_pop_front(r_ext::CB_STAT, 1u);

    // Once CB_STAT arrives, OP_HUB_PRE_SUMSQ has completed so OFF_x_res[0..8192) is 100% settled in L1!
    if (sub_kind != 2u) {
        write_hub_row_mhc_overlap(c, h, c.arena + mk41::r::OFF_x_res, r0_xy, stage_tmp);
    }

    ++r0_bar_seq;
    ++rstats_ep_seq;
    if (h == 0u) {
        if (!wait_epoch(c, bar_cnt_l1, r0_bar_seq * 5u, 0x20u)) return false;
        // Push 5 hubs' partial tiles into CB_AR8 in hub order 0..4 -> OP_R0_RSTD -> CB_STAT
        const volatile uint32_t tt_l1_ptr* rs =
            reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.arena + mk41::r::OFF_r_stats);
        for (uint32_t s = 0; s < 5u; ++s) {
            cb_reserve_back(r_ext::CB_AR8, 1u);
            volatile uint32_t tt_l1_ptr* wr = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(r_ext::CB_AR8));
            wr[0] = rs[s * 4u + 0u];
            wr[1] = rs[s * 4u + 1u];
            cb_push_back(r_ext::CB_AR8, 1u);
        }
        push_ctrl_op(OP_R0_RSTD, 1u, 0u, F32_EPS_RMS, 0u);
        cb_wait_front(r_ext::CB_STAT, 1u);
        const volatile uint32_t tt_l1_ptr* rstd_ptr =
            reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_read_ptr(r_ext::CB_STAT));
        const uint32_t rstd_x = rstd_ptr[0];
        const uint32_t rstd_h = rstd_ptr[1];
        cb_pop_front(r_ext::CB_STAT, 1u);

        volatile uint32_t tt_l1_ptr* st = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(stage_tmp);
        st[0] = rstd_x;
        st[1] = rstd_h;
        st[2] = 0u;
        st[3] = 0u;
        // Send rstd_x to M's M_STAGE_TMP + (m_rstd_seq & 3) * 16 + inc M's CNT_R0_BAR
        if (sub_kind != 2u) {
            const uint32_t m_xy = c.map->m_xy;
            write_partial_inc(m_xy, c.arena + M_STAGE_TMP + (m_rstd_seq & 3u) * 16u, stage_tmp, 16u,
                              c.arena + mk41::m::OFF_counters + CNT_R0_BAR * 4u, 1u);
            ++m_rstd_seq;
        }
        // Multicast (rstd_x, rstd_h) to R0..R4's OFF_r_stats + 96 via MSLOT_RSTATS
        mcast_r_cluster(c, stage_tmp, c.arena + mk41::r::OFF_r_stats + 96u, 16u, MSLOT_RSTATS, rstats_ep_seq);
    } else if (sub_kind != 2u) {
        ++m_rstd_seq;
    }
    if (!wait_mslot(c, MSLOT_RSTATS, rstats_ep_seq, 0x21u)) return false;

    const volatile uint32_t tt_l1_ptr* rst =
        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.arena + mk41::r::OFF_r_stats + 96u);
    const uint32_t rstd_h = rst[1];

    // 2. Run 5120-dim RMSNorm on CB_H_MID using external rstd_h -> CB_RN_OUT (1 bf16 32x32 tile)
    push_ctrl_op(OP_RMSNORM, 1u, 1u, rstd_h, F32_EPS_RMS);
    cb_wait_front(r_ext::CB_RN_OUT, 1u);
    tile32_bf16_to_rows(get_read_ptr(r_ext::CB_RN_OUT), stage_tmp);
    cb_pop_front(r_ext::CB_RN_OUT, 1u);

    // 3. Gather 5 x 2048 B = 10,240 B onto R0's OFF_act_in[h * 2048] + inc R0's CNT_R0_BAR
    write_partial_inc(r0_xy, c.arena + mk41::r::OFF_act_in + h * 2048u, stage_tmp, 2048u, bar_cnt_l1, 1u);
    ++r0_bar_seq;
    if (h == 0u) {
        if (!wait_epoch(c, bar_cnt_l1, r0_bar_seq * 5u, 0x22u)) return false;
        const uint32_t mcast_len = (sub_kind == 2u) ? 10240u : 15360u;
        const uint32_t mslot = (sub_kind == 0u) ? MSLOT_ACT_ATTN : ((sub_kind == 1u) ? MSLOT_ACT_FFN : MSLOT_ACT_HEAD);
        mcast_all_mk(c, c.arena + mk41::r::OFF_act_in, c.arena + mk41::r::OFF_act_in, mcast_len, mslot,
                     ep_of(tok_it, l_idx, 0u));
    }
    return true;
}

// Same-layer lookahead: collapse CB_x_res with q[i] = sum_j comb_attn[i,j] * a_pre[j] -> RMSNorm -> P2P send to 24 W cores!
__attribute__((noinline)) inline bool run_pred_ffn_prenorm_brisc(
    DmCtx& c, uint32_t& r0_bar_seq, uint32_t& rstats_ep_seq, uint32_t& mcoef_seq) {
    ++mcoef_seq;
    if (!wait_mslot(c, MSLOT_MCOEF, mcoef_seq, 0x2Eu)) return false;

    const uint32_t h = c.index;
    const uint32_t r0_xy = c.map->r_xy[0];
    const uint32_t stage_tmp = c.arena + R0_STAGE_TMP;
    const uint32_t bar_cnt_l1 = c.arena + mk41::r::OFF_counters + CNT_R0_BAR * 4u;

    push_ctrl_op(OP_HUB_PRE_SUMSQ, 1u, 0u, c.arena + mk41::r::OFF_r_coef, 1u);
    cb_wait_front(r_ext::CB_STAT, 1u);
    write_partial_inc(r0_xy, c.arena + mk41::r::OFF_r_stats + h * 16u, get_read_ptr(r_ext::CB_STAT), 16u, bar_cnt_l1, 1u);
    cb_pop_front(r_ext::CB_STAT, 1u);

    ++r0_bar_seq;
    ++rstats_ep_seq;
    if (h == 0u) {
        if (!wait_epoch(c, bar_cnt_l1, r0_bar_seq * 5u, 0x2Fu)) return false;
        const volatile uint32_t tt_l1_ptr* rs =
            reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.arena + mk41::r::OFF_r_stats);
        for (uint32_t s = 0; s < 5u; ++s) {
            cb_reserve_back(r_ext::CB_AR8, 1u);
            volatile uint32_t tt_l1_ptr* wr = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(r_ext::CB_AR8));
            wr[0] = rs[s * 4u + 0u];
            wr[1] = rs[s * 4u + 1u];
            cb_push_back(r_ext::CB_AR8, 1u);
        }
        push_ctrl_op(OP_R0_RSTD, 1u, 0u, F32_EPS_RMS, 0u);
        cb_wait_front(r_ext::CB_STAT, 1u);
        const volatile uint32_t tt_l1_ptr* rstd_ptr =
            reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_read_ptr(r_ext::CB_STAT));
        volatile uint32_t tt_l1_ptr* st = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(stage_tmp);
        st[0] = rstd_ptr[0];
        st[1] = rstd_ptr[1];
        st[2] = 0u;
        st[3] = 0u;
        cb_pop_front(r_ext::CB_STAT, 1u);
        mcast_r_cluster(c, stage_tmp, c.arena + mk41::r::OFF_r_stats + 96u, 16u, MSLOT_RSTATS, rstats_ep_seq);
    }
    if (!wait_mslot(c, MSLOT_RSTATS, rstats_ep_seq, 0x2Au)) return false;

    const volatile uint32_t tt_l1_ptr* rst =
        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.arena + mk41::r::OFF_r_stats + 96u);
    const uint32_t rstd_h = rst[1];

    push_ctrl_op(OP_RMSNORM, 1u, 1u, rstd_h, F32_EPS_RMS);
    cb_wait_front(r_ext::CB_RN_OUT, 1u);
    tile32_bf16_to_rows(get_read_ptr(r_ext::CB_RN_OUT), stage_tmp);
    cb_pop_front(r_ext::CB_RN_OUT, 1u);

    write_partial_inc(r0_xy, c.arena + mk41::r::OFF_act_in + h * 2048u, stage_tmp, 2048u, bar_cnt_l1, 1u);
    ++r0_bar_seq;
    if (h == 0u) {
        if (!wait_epoch(c, bar_cnt_l1, r0_bar_seq * 5u, 0x2Bu)) return false;
        dmk_rs8::rs8_fence_l1(c.arena + mk41::r::OFF_act_in + 10236u);
        for (uint32_t wi = 0u; wi < 24u; ++wi) {
            const uint32_t wxy = c.map->w_xy[wi];
            noc_async_write(c.arena + mk41::r::OFF_act_in,
                            get_noc_addr(wxy & 0xFFu, (wxy >> 8) & 0xFFu, c.arena + w_ext::OFF_PRED_ACT),
                            10240u);
        }
        noc_async_writes_flushed();
        for (uint32_t wi = 0u; wi < 24u; ++wi) {
            const uint32_t wxy = c.map->w_xy[wi];
            noc_semaphore_inc(
                get_noc_addr(wxy & 0xFFu, (wxy >> 8) & 0xFFu,
                             c.arena + mk41::w::OFF_counters + CNT_AUX_RING0 * 4u),
                1u);
        }
    }
    return true;
}

// Run 8-chip bf16 AllReduce + fp32 sum + mHC post-mix for Attn (`wo_b`) or FFN (`w2`)!
__attribute__((noinline)) inline bool run_sublayer_post_brisc(
    DmCtx& c, uint32_t& r0_wob_seq, uint32_t& rh_cseq, uint32_t& mcoef_seq,
    bool mcoef_already_waited = false) {
    const uint32_t h = c.index;
    const uint32_t stage_tmp = c.arena + R0_STAGE_TMP;

    // 1. On R0: wait per hub dst_h = 0..4 for its 4 A cores into R0_WOB_STAGE_BASE + (r0_wob_seq & 1)*10240
    //    and stream each completed 2048 B hub slice immediately to Role C -> 8-chip AllGather!
    if (h == 0u) {
        const uint32_t slot2 = r0_wob_seq & 1u;
        const uint32_t want_hub = (r0_wob_seq + 1u) * 4u;
        const uint32_t wob_src_base = c.arena + R0_WOB_STAGE_BASE + slot2 * R0_WOB_STAGE_STRIDE;
        const uint32_t c_xy = c.map->c_xy;
        const uint32_t cx = c_xy & 0xFFu, cy = (c_xy >> 8) & 0xFFu;
        const uint32_t cmd_stage_base = stage_tmp + 8192u;
        for (uint32_t dst_h = 0; dst_h < 5u; ++dst_h) {
            const uint32_t hub_cnt_l1 = c.arena + mk41::r::OFF_counters + (40u + dst_h) * 4u;
            if (!wait_epoch(c, hub_cnt_l1, want_hub, 0x23u)) return false;
            dmk_rs8::rs8_fence_l1(wob_src_base + dst_h * 2048u + 2044u);
            const uint32_t slot = CPROD_R0 * 8u + (c.ccmd_wr & 7u);
            const uint32_t c_slot_buf = c.arena + C_SEND_BASE + slot * C_SEND_STRIDE;
            noc_async_write(wob_src_base + dst_h * 2048u, get_noc_addr(cx, cy, c_slot_buf), 2048u);
            const uint32_t rh_xy = c.map->r_xy[dst_h];
            const uint32_t dst_ring = c.arena + R_AR_RING_BASE + (rh_cseq & 3u) * R_AR_RING_STRIDE;
            const uint32_t sem_l1 = c.arena + mk41::r::OFF_counters + (CNT_C_RING0 + (rh_cseq & 3u)) * 4u;
            mk41::CCmd cmd = make_ag_cmd(c, c_slot_buf, 2048u, rh_xy, dst_ring, 2048u, sem_l1, rh_cseq);
            const uint32_t st_i = cmd_stage_base + dst_h * 32u;
            const uint32_t* cmd_words = reinterpret_cast<const uint32_t*>(&cmd);
            volatile uint32_t tt_l1_ptr* st_words = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(st_i);
            for (uint32_t i = 0; i < 8u; ++i) {
                st_words[i] = cmd_words[i];
            }
            dmk_rs8::rs8_fence_l1(st_i + 28u);
            noc_async_write(st_i, get_noc_addr(cx, cy, c.arena + mk41::c::OFF_cmd_ring + slot * 32u), 32u);
            noc_async_writes_flushed();
            ++c.ccmd_wr;
            noc_semaphore_inc(get_noc_addr(cx, cy, c.arena + mk41::c::OFF_cmd_wr + CPROD_R0 * 4u), 1u);
        }
    }
    ++r0_wob_seq;

    // 2. Wait for all 8 chips' 2048 B tilized bf16 slices on this hub + M's Sinkhorn coefficients
    if (!wait_c_ring(c, rh_cseq, 0x24u)) return false;
    ++rh_cseq;

    if (!mcoef_already_waited) {
        ++mcoef_seq;
        if (!wait_mslot(c, MSLOT_MCOEF, mcoef_seq, 0x25u)) return false;
    }

    // 3. Push 8-page R_AR_RING slot directly via zero-copy CB_AR_BF16 -> OP_AR_SUM (a=2) -> CB_x_f32 -> OP_HC_POST
    const uint32_t nch = n_ring_chips(c);
    cb_reserve_back(r_ext::CB_AR_BF16, 8u);
    cb_push_back(r_ext::CB_AR_BF16, 8u);
    push_ctrl_op(OP_AR_SUM, 1u, nch, 2u, 0u);
    push_ctrl_op(OP_HC_POST, 1u, 0u, c.arena + mk41::r::OFF_r_coef, 0u);
    return true;
}

// Run Engram step on L1 / L14 when !(tb->flags & TOK_FLAG_IMAGE)
__attribute__((noinline)) inline bool run_engram_brisc(
    DmCtx& c, uint32_t& r0_cseq, uint32_t& r0_bar_seq, uint32_t& rstats_ep_seq) {
    const uint32_t h = c.index;
    const uint32_t r0_xy = c.map->r_xy[0];
    const uint32_t stage_tmp = c.arena + R0_STAGE_TMP;
    const uint32_t bar_cnt_l1 = c.arena + mk41::r::OFF_counters + CNT_R0_BAR * 4u;

    // 1. Wait on R0 for A0's 8-chip engram.wkv AG (8 chips x 6400 B = 51,200 B), reassemble 5 x 1024 bf16 per hub -> R_h
    if (h == 0u) {
        const uint32_t sem_l1 = reinterpret_cast<uint32_t>(&c.cnt[CNT_AUX_RING0 + (r0_cseq & 3u)]);
        if (!wait_epoch(c, sem_l1, c_ring_target(c, r0_cseq), 0x26u)) return false;
        const uint32_t eg_ag = c.arena + R0_ENGRAM_RING_BASE + (r0_cseq & 3u) * R0_ENGRAM_RING_STRIDE;
        const uint32_t nch = n_ring_chips(c);
        for (uint32_t dst_h = 0; dst_h < 5u; ++dst_h) {
            // Assemble 5 blocks (key0..3, val) x 1024 bf16 for hub dst_h into stage_tmp (10,240 B)
            const uint32_t g0 = dst_h * 1024u;
            const uint32_t init_ci = (nch == 8u) ? (g0 / 640u) : 0u;
            const uint32_t init_off = g0 % 640u;
            for (uint32_t blk = 0; blk < 5u; ++blk) {
                uint32_t d = 0u;
                uint32_t src_ci = init_ci;
                uint32_t src_off = init_off;
                while (d < 1024u) {
                    const uint32_t rem_d = 1024u - d;
                    const uint32_t rem_c = 640u - src_off;
                    const uint32_t take = (rem_d < rem_c) ? rem_d : rem_c;
                    const volatile uint32_t tt_l1_ptr* s32 = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(
                        eg_ag + src_ci * 6400u + blk * 1280u + src_off * 2u);
                    volatile uint32_t tt_l1_ptr* d32 = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(
                        stage_tmp + (blk * 1024u + d) * 2u);
                    const uint32_t nw = take >> 1;
                    for (uint32_t w = 0; w < nw; ++w) {
                        d32[w] = s32[w];
                    }
                    d += take;
                    src_off += take;
                    if (src_off == 640u) {
                        src_off = 0u;
                        if (nch == 8u) ++src_ci;
                    }
                }
            }
            const uint32_t rh_xy = c.map->r_xy[dst_h];
            write_partial_inc(rh_xy, c.arena + mk41::r::OFF_engram_land, stage_tmp, 10240u,
                              c.arena + mk41::r::OFF_counters + CNT_C_DONE * 4u, 1u);
        }
    }
    ++r0_cseq;

    if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_C_DONE]), r0_cseq, 0x27u)) return false;

    // 2. Push 5 tilized 32x32 bf16 tiles (key0..3, val) into CB_EG_KV -> OP_ENGRAM_STATS -> CB_STAT
    for (uint32_t blk = 0; blk < 5u; ++blk) {
        cb_reserve_back(r_ext::CB_EG_KV, 1u);
        rows_to_tile32_bf16(c.arena + mk41::r::OFF_engram_land + blk * 2048u, get_write_ptr(r_ext::CB_EG_KV));
        cb_push_back(r_ext::CB_EG_KV, 1u);
    }
    push_ctrl_op(OP_ENGRAM_STATS, 1u, 0u, 0u, 0u);

    // 3. Exchange partial (hh_c, kk_c, hwk_c) across 5 hubs on R0 (12 sfpi vectors -> words in faces 0 & 1!)
    // Dedicated 2-slot ring R0_ENGRAM_STATS_LAND prevents racing R0's dst_h=0..4 stage_tmp assembly loop above!
    const uint32_t eg_slot = (r0_cseq - 1u) & 1u;
    const uint32_t stats_land = c.arena + R0_ENGRAM_STATS_LAND + eg_slot * 10240u;
    const uint32_t gstat_land = c.arena + R_ENGRAM_GSTAT_LAND + eg_slot * 2048u;
    cb_wait_front(r_ext::CB_STAT, 1u);
    const uint32_t stat_rd = get_read_ptr(r_ext::CB_STAT);
    write_partial_inc(r0_xy, stats_land + h * 2048u, stat_rd, 2048u, bar_cnt_l1, 1u);
    cb_pop_front(r_ext::CB_STAT, 1u);

    ++r0_bar_seq;
    ++rstats_ep_seq;
    if (h == 0u) {
        if (!wait_epoch(c, bar_cnt_l1, r0_bar_seq * 5u, 0x28u)) return false;
        for (uint32_t s = 0; s < 5u; ++s) {
            cb_reserve_back(r_ext::CB_AR8, 1u);
            volatile uint32_t tt_l1_ptr* wr = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(r_ext::CB_AR8));
            const volatile uint32_t tt_l1_ptr* sr =
                reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(stats_land + s * 2048u);
            for (uint32_t w = 0; w < 512u; ++w) wr[w] = sr[w];
            for (uint32_t w = 512u; w < 1024u; ++w) wr[w] = 0u;
            cb_push_back(r_ext::CB_AR8, 1u);
        }
        push_ctrl_op(OP_AR_SUM, 1u, 5u, 1u, 0u);  // sums 5 hubs into BRISC-consumed r_ext::CB_STAT!
        // Read first 2048 B of r_ext::CB_STAT and multicast to R0..R4's dedicated gstat_land!
        cb_wait_front(r_ext::CB_STAT, 1u);
        const uint32_t sum_rd = get_read_ptr(r_ext::CB_STAT);
        mcast_r_cluster(c, sum_rd, gstat_land, 2048u, MSLOT_RSTATS, rstats_ep_seq);
        cb_pop_front(r_ext::CB_STAT, 1u);
    }
    if (!wait_mslot(c, MSLOT_RSTATS, rstats_ep_seq, 0x29u)) return false;

    // 4. Push global stats into CB_sfpu_tmp -> OP_ENGRAM_GATE -> updates CB_x_res in place!
    cb_reserve_back(mk41::r::CB_sfpu_tmp, 1u);
    {
        volatile uint32_t tt_l1_ptr* wr = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(mk41::r::CB_sfpu_tmp));
        const volatile uint32_t tt_l1_ptr* sr =
            reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(gstat_land);
        for (uint32_t w = 0; w < 512u; ++w) wr[w] = sr[w];
        for (uint32_t w = 512u; w < 1024u; ++w) wr[w] = 0u;
    }
    cb_push_back(mk41::r::CB_sfpu_tmp, 1u);
    push_ctrl_op(OP_ENGRAM_GATE, 1u, 0u, 0u, 0u);
    return true;
}

__attribute__((noinline)) inline void run_brisc(DmCtx& c) {
    const volatile DmkPlanHdr tt_l1_ptr* hdr = plan_hdr(c);
    const uint32_t l_start = hdr->layer_start;
    const uint32_t l_end = l_start + hdr->layer_count;
    const uint32_t h = c.index;
    const uint32_t r0_xy = c.map->r_xy[0];
    const uint32_t stage_tmp = c.arena + R0_STAGE_TMP;

    uint32_t r0_bar_seq = 0, rstats_ep_seq = 0, m_rstd_seq = 0, r0_wob_seq = 0, rh_cseq = 0, mcoef_seq = 0;
    uint32_t embed_cseq = 0, engram_cseq = 0;
    if (h == 0u) {
        for (uint32_t dh = 0u; dh < 5u; ++dh) {
            c.cnt[40u + dh] = 0u;
        }
        dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(const_cast<uint32_t*>(&c.cnt[44])));
    }

    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    uint32_t tok_it = 0;
    while (loop.next()) {
        if (!wait_tok_start(c, tok_it, 0x2Au)) break;
        const volatile TokBcast tt_l1_ptr* tb = tok_bcast(c);
        if (tb->flags & TOK_FLAG_STOP) break;

        // 1. Seed CB_x_res (4 copies) + OFF_r_coef[0..3] at token start
        if ((tb->flags & TOK_FLAG_SEEDED_X) || l_start > 0u) {
            // Host pre-populated 4 tilized 32x32 bf16 tiles in OFF_embed_row.. or OFF_ar1_land[0..8192) + OFF_r_coef[0..3]
            for (uint32_t copy = 0; copy < 4u; ++copy) {
                cb_reserve_back(mk41::r::CB_x_post, 1u);
                const volatile uint32_t tt_l1_ptr* s =
                    reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.arena + mk41::r::OFF_ar1_land + copy * 2048u);
                volatile uint32_t tt_l1_ptr* d =
                    reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(mk41::r::CB_x_post));
                for (uint32_t w = 0; w < 512u; ++w) d[w] = s[w];
                cb_push_back(mk41::r::CB_x_post, 1u);
            }
            push_ctrl_op(OP_COPY, 4u, 0u, 0u, 0u);  // CB_x_post -> CB_x_res
        } else {
            // Read 1280 B embedding slice on R0 -> 8-chip AllGather -> tilize 1024 bf16 per hub -> 4 copies in CB_x_res
            if (h == 0u) {
                const uint32_t tok_id = tb->tok;
                const uint32_t pb = hdr->phys_bank[tok_id % 12u];
                const uint32_t emb_addr = tb->embed_base + (tok_id / 12u) * 1280u;
                dram_read(pb, emb_addr, stage_tmp, 1280u);

                const uint32_t dst_ring = c.arena + R0_EMBED_RING_BASE + (embed_cseq & 3u) * R0_EMBED_RING_STRIDE;
                const uint32_t sem_l1 = reinterpret_cast<uint32_t>(&c.cnt[CNT_AUX_RING0 + (embed_cseq & 3u)]);
                // Wait: share CNT_AUX_RING0 cleanly via separate monotonic sequence `engram_cseq` = total R0 aux collectives!
                const uint32_t aux_sem = reinterpret_cast<uint32_t>(&c.cnt[CNT_AUX_RING0 + (engram_cseq & 3u)]);
                mk41::CCmd cmd = make_ag_cmd(c, stage_tmp, 1280u, r0_xy, dst_ring, 1280u, aux_sem, engram_cseq);
                post_ccmd(c, CPROD_R0, stage_tmp + 8192u, cmd);
                if (!wait_epoch(c, aux_sem, c_ring_target(c, engram_cseq), 0x2Bu)) break;

                // Distribute [h * 2048 .. (h+1) * 2048) to R0..R4's OFF_embed_row!
                for (uint32_t dst_h = 0; dst_h < 5u; ++dst_h) {
                    write_partial_inc(c.map->r_xy[dst_h], c.arena + mk41::r::OFF_embed_row,
                                      dst_ring + dst_h * 2048u, 2048u,
                                      c.arena + mk41::r::OFF_counters + CNT_C_DONE * 4u, 1u);
                }
            }
            ++embed_cseq;
            ++engram_cseq;
            if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_C_DONE]), engram_cseq, 0x2Cu)) break;

            rows_to_tile32_bf16(c.arena + mk41::r::OFF_embed_row, stage_tmp);
            for (uint32_t copy = 0; copy < 4u; ++copy) {
                cb_reserve_back(mk41::r::CB_x_post, 1u);
                const volatile uint32_t tt_l1_ptr* s = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(stage_tmp);
                volatile uint32_t tt_l1_ptr* d =
                    reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(mk41::r::CB_x_post));
                for (uint32_t w = 0; w < 512u; ++w) d[w] = s[w];
                cb_push_back(mk41::r::CB_x_post, 1u);
            }
            push_ctrl_op(OP_COPY, 4u, 0u, 0u, 0u);  // CB_x_post -> CB_x_res
            volatile uint32_t tt_l1_ptr* cf = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + mk41::r::OFF_r_coef);
            cf[0] = F32_ONE;
            cf[1] = 0u;
            cf[2] = 0u;
            cf[3] = 0u;
        }

        // 2. Execute layers l_start .. l_end - 1
        bool ok = true;
        for (uint32_t L = l_start; L < l_end; ++L) {
            const uint32_t l_idx = L - l_start;
            if (is_head_layer(L)) {
                if (tb->flags & TOK_FLAG_SKIP_HEAD) continue;
                if (!run_sublayer_prenorm_brisc(c, tok_it, l_idx, 2u, r0_bar_seq, rstats_ep_seq, m_rstd_seq)) { ok = false; break; }
            } else {
                if (is_engram_layer(L) && !(tb->flags & TOK_FLAG_IMAGE)) {
                    if (!run_engram_brisc(c, engram_cseq, r0_bar_seq, rstats_ep_seq)) { ok = false; break; }
                }
                const bool do_pred = (tok_pf_max(tb) > 0u);
                if (!run_sublayer_prenorm_brisc(c, tok_it, l_idx, 0u, r0_bar_seq, rstats_ep_seq, m_rstd_seq)) { ok = false; break; }
                if (do_pred) {
                    if (!run_pred_ffn_prenorm_brisc(c, r0_bar_seq, rstats_ep_seq, mcoef_seq)) { ok = false; break; }
                }
                if (!run_sublayer_post_brisc(c, r0_wob_seq, rh_cseq, mcoef_seq, do_pred)) { ok = false; break; }
                if (!run_sublayer_prenorm_brisc(c, tok_it, l_idx, 1u, r0_bar_seq, rstats_ep_seq, m_rstd_seq)) { ok = false; break; }
                if (!run_sublayer_post_brisc(c, r0_wob_seq, rh_cseq, mcoef_seq)) { ok = false; break; }
                if (h == 0u && (L == 0u || L == 13u) && (L + 1u < l_end) && !(tb->flags & TOK_FLAG_IMAGE)) {
                    write_partial_inc(c.map->io_xy, 0u, 0u, 0u,
                                      c.arena + mk41::io::OFF_counters + CNT_R0_BAR * 4u, 1u);
                }
            }
        }
        if (!ok) break;

        // Drain CB_x_res (4 tiles) through CB_RN_OUT (1 tile at a time) so BRISC waits on TRISC_PACK;
        // if partial slice ended before L40, snapshot all 4 tilized residual tiles to OFF_ar2_land[0..8192)!
        push_ctrl_op(OP_POP_X_RES, 4u, 0u, 0u, 0u);
        for (uint32_t copy = 0; copy < 4u; ++copy) {
            cb_wait_front(r_ext::CB_RN_OUT, 1u);
            if (l_end <= 40u) {
                const volatile uint32_t tt_l1_ptr* s =
                    reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_read_ptr(r_ext::CB_RN_OUT));
                volatile uint32_t tt_l1_ptr* d =
                    reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + mk41::r::OFF_ar2_land + copy * 2048u);
                for (uint32_t w = 0; w < 512u; ++w) d[w] = s[w];
            }
            cb_pop_front(r_ext::CB_RN_OUT, 1u);
        }
        write_partial_inc(c.map->io_xy, 0u, 0u, 0u,
                          c.arena + mk41::io::OFF_counters + CNT_AUX_RING0 * 4u, 1u);
        ++tok_it;
    }
    push_stop();
    c.cnt[CNT_PROG_BR] = DONE_MAGIC;
}

__attribute__((noinline)) inline void run_ncrisc(DmCtx& c) {
    const volatile DmkPlanHdr tt_l1_ptr* hdr = plan_hdr(c);
    const uint32_t l_start = hdr->layer_start;
    const uint32_t l_end = l_start + hdr->layer_count;
    const uint32_t h = c.index;

    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    bool ldt_cached = false;
    uint32_t tok_it = 0;
    while (loop.next()) {
        if (!wait_tok_start(c, tok_it, 0x2Du)) break;
        const volatile TokBcast tt_l1_ptr* tb = tok_bcast(c);
        if (tb->flags & TOK_FLAG_STOP) break;
        if (!ldt_cached) {
            dram_read(0u, c.ldt_base, c.arena + r_ext::OFF_LDT_CACHE, 41u * sizeof(mk41::LayerDesc));
            invalidate_l1_cache();
            uint32_t coff = r_ext::OFF_NORM_CACHE;
            for (uint32_t LL = l_start; LL < l_end; ++LL) {
                const volatile mk41::LayerDesc tt_l1_ptr* lldt =
                    reinterpret_cast<const volatile mk41::LayerDesc tt_l1_ptr*>(
                        c.arena + r_ext::OFF_LDT_CACHE + LL * sizeof(mk41::LayerDesc));
                const uint32_t lslab = lldt->small_off;
                if (is_head_layer(LL)) {
                    noc_async_read(get_noc_addr_from_bank_id<true>(0u, lslab + SLAB_ATTN_NORM_F32 + h * 4096u),
                                   c.arena + coff, 4096u);
                    coff += 4096u;
                } else {
                    if (is_engram_layer(LL)) {
                        for (uint32_t c_eg = 0; c_eg < 4u; ++c_eg) {
                            noc_async_read(get_noc_addr_from_bank_id<true>(0u, lslab + SLAB_ENGRAM_QK_F32 + (h * 4u + c_eg) * 4096u),
                                           c.arena + coff, 4096u);
                            coff += 4096u;
                        }
                    }
                    noc_async_read(get_noc_addr_from_bank_id<true>(0u, lslab + SLAB_ATTN_NORM_F32 + h * 4096u),
                                   c.arena + coff, 4096u);
                    coff += 4096u;
                    noc_async_read(get_noc_addr_from_bank_id<true>(0u, lslab + SLAB_FFN_NORM_F32 + h * 4096u),
                                   c.arena + coff, 4096u);
                    coff += 4096u;
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            ldt_cached = true;
        }

        uint32_t norm_off = r_ext::OFF_NORM_CACHE;
        for (uint32_t L = l_start; L < l_end; ++L) {
            if (is_head_layer(L)) {
                if (!(tb->flags & TOK_FLAG_SKIP_HEAD)) {
                    push_cached_cb_slice(c, mk41::r::CB_norm_w_cb, norm_off, 4096u);
                }
                norm_off += 4096u;
            } else {
                if (is_engram_layer(L)) {
                    if (!(tb->flags & TOK_FLAG_IMAGE)) {
                        for (uint32_t c_eg = 0; c_eg < 4u; ++c_eg) {
                            push_cached_cb_slice(c, r_ext::CB_EG_QK, norm_off + c_eg * 4096u, 4096u);
                        }
                    }
                    norm_off += 4u * 4096u;
                }
                push_cached_cb_slice(c, mk41::r::CB_norm_w_cb, norm_off, 4096u);
                norm_off += 4096u;

                const uint32_t ffn_n = (tok_pf_max(tb) > 0u) ? 2u : 1u;
                for (uint32_t r = 0u; r < ffn_n; ++r) {
                    push_cached_cb_slice(c, mk41::r::CB_norm_w_cb, norm_off, 4096u);
                }
                norm_off += 4096u;
            }
        }
        ++tok_it;
    }
    c.cnt[CNT_PROG_NC] = DONE_MAGIC;
}

}  // namespace dmk::role_r
