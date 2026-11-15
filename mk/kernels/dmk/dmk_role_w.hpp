// mk41 DMK Role W (24 cores: 12 bank reader/partner pairs W0r, W0p .. W11r, W11p):
//   - Resident DRAM bank streaming (chunk-aligned into 320-page CB_res_ring) + 2-core bank-pair turn handoff
//   - M=1 matvecs (HiFi3 std, HiFi2 bf16-split, HiFi2 4-way fp32 mHC, HiFi2 residue-8 S9 router) -> A0..A19 gang rings
//   - W0r bit-exact 32x32 residue-8 split-HiFi2 Indexer scoring + local top-512 selection -> CPROD_W0 AG to S
//   - 24 of the 54 MX expert workers (w13 + SwiGLU -> Q; w2 -> A0..A19)
//   - L40 LM head (505 output tiles per chip in 3 passes of 180 + 180 + 145 split-HiFi2 tiles -> A0..A19)
#pragma once
#include "dmk_prod_common.hpp"

namespace dmk::role_w {

using namespace dmk::prod;

FORCE_INLINE const volatile WUnitDesc tt_l1_ptr* unit_table(const DmCtx& c) {
    return reinterpret_cast<const volatile WUnitDesc tt_l1_ptr*>(c.list + sizeof(DmkPlanHdr));
}

FORCE_INLINE const volatile MxWorkerHdr tt_l1_ptr* mx_hdr_w(const DmCtx& c, const volatile DmkPlanHdr tt_l1_ptr* hdr) {
    return reinterpret_cast<const volatile MxWorkerHdr tt_l1_ptr*>(c.list + hdr->mx_plan_off);
}

FORCE_INLINE bool should_skip_unit(const WUnitDesc& u, const volatile TokBcast tt_l1_ptr* tb) {
    if (u.mv_id == 0u && (tb->flags & TOK_FLAG_IMAGE)) {
        return true;
    }
    if ((u.flags & WU_COMP_ODD) && ((tb->pos & 1u) == 0u)) {
        return true;
    }
    return false;
}

// Wait on the activation multicast epoch required by `mv_id` (tracked per layer via bitmask so we wait once per phase)
__attribute__((noinline)) inline bool ensure_mv_act_ready(
    DmCtx& c, uint32_t mv_id, uint32_t tok_it, uint32_t l_idx, uint32_t& phase_mask) {
    uint32_t bit = 0u, mslot = 0u, sub = 0u, tag = 0x41u;
    if (mv_id == 0u) {
        bit = 1u << 0; mslot = MSLOT_ENGRAM;   sub = 0u; tag = 0x41u;
    } else if (mv_id <= 6u) {
        bit = 1u << 1; mslot = MSLOT_ACT_ATTN; sub = 0u; tag = 0x42u;
    } else if (mv_id <= 9u) {
        bit = 1u << 2; mslot = MSLOT_Q_BCAST;  sub = 0u; tag = 0x43u;
    } else if (mv_id == 10u) {
        bit = 1u << 3; mslot = MSLOT_WO_IN;    sub = 0u; tag = 0x45u;
    } else if (mv_id == 11u) {
        bit = 1u << 4; mslot = MSLOT_WO_IN;    sub = 1u; tag = 0x46u;
    } else if (mv_id <= 15u) {
        bit = 1u << 5; mslot = MSLOT_ACT_FFN;  sub = 0u; tag = 0x47u;
    } else if (mv_id == 16u) {
        bit = 1u << 6; mslot = MSLOT_H_BCAST;  sub = 0u; tag = 0x48u;
    } else {
        bit = 1u << 7; mslot = MSLOT_ACT_HEAD; sub = 0u; tag = 0x49u;
    }
    if (phase_mask & bit) {
        return true;
    }
    if (!wait_mslot(c, mslot, ep_of(tok_it, l_idx, sub), tag)) {
        return false;
    }
    phase_mask |= bit;
    return true;
}

struct SplitLoCache {
    uint32_t act_base = 0u;
    uint32_t phase_id = 0xFFFFFFFFu;
    uint16_t a0 = 0u;
    uint16_t nk = 0u;
    uint32_t rs8_act_base = 0u;
    uint32_t rs8_phase_id = 0xFFFFFFFFu;
    uint16_t rs8_a0 = 0u;
    uint16_t rs8_nk = 0u;
};

FORCE_INLINE uint32_t mv_phase_id(uint32_t mv_id) {
    if (mv_id == 0u) return 0u;
    if (mv_id <= 6u) return 1u;
    if (mv_id <= 9u) return 2u;
    if (mv_id == 10u) return 3u;
    if (mv_id == 11u) return 4u;
    if (mv_id <= 15u) return 5u;
    if (mv_id == 16u) return 6u;
    return 7u;
}

// Split bf16 low residual tiles once per (phase_id, act_base, a0, nk) into w_ext::OFF_LO_CACHE (4096 B) for body
// layers or mk41::w::OFF_idx_keys (10922 B) for L40 head (phase_id == 7u), then DMA-copy into CB_act2 on repeats.
__attribute__((noinline)) inline void split_act_lo_cached(
    DmCtx& c, SplitLoCache& cache, uint32_t phase_id, uint32_t act_base, uint32_t a0, uint32_t nk, uint32_t cb_xlo) {
    const uint32_t cache_off = (phase_id != 7u) ? w_ext::OFF_LO_CACHE : mk41::w::OFF_idx_keys;
    const uint32_t cache_cap = (phase_id != 7u) ? 4096u : mk41::w::SIZE_idx_keys;
    if (nk * 64u > cache_cap) {
        split_act_lo(c, act_base, a0, nk, cb_xlo);
        return;
    }
    if (c.act2_pos + nk > 256u) {
        const uint32_t pad = 256u - c.act2_pos;
        cb_reserve_back(cb_xlo, pad);
        cb_push_back(cb_xlo, pad);
        c.act2_pos = 0u;
    }
    if (!nk) {
        return;
    }
    const uint32_t cache_l1 = c.arena + cache_off;
    const uint32_t nbytes = nk * 64u;
    if (cache.phase_id != phase_id || cache.act_base != act_base || cache.a0 != a0 || cache.nk != nk) {
        invalidate_l1_cache();
        const uint32_t* __restrict__ s = reinterpret_cast<const uint32_t*>(act_base + a0 * 64u);
        uint32_t* __restrict__ d = reinterpret_cast<uint32_t*>(cache_l1);
        const uint32_t nw = nk * 16u;
        for (uint32_t i = 0; i < nw; ++i) {
            const uint32_t w = s[i];
            const uint32_t lo0 = dmk_rs8::bf16_lo_bits(w & 0xFFFFu);
            const uint32_t lo1 = dmk_rs8::bf16_lo_bits((w >> 16) & 0xFFFFu);
            d[i] = lo0 | (lo1 << 16);
        }
        dmk_rs8::rs8_fence_l1(cache_l1 + nbytes - 4u);
        cache.act_base = act_base;
        cache.phase_id = phase_id;
        cache.a0 = static_cast<uint16_t>(a0);
        cache.nk = static_cast<uint16_t>(nk);
    }
    cb_reserve_back(cb_xlo, nk);
    const uint32_t wr_base = get_write_ptr(cb_xlo);
    const uint32_t mx = c.map->my_xy & 0xFFu, my = (c.map->my_xy >> 8) & 0xFFu;
    noc_async_read(get_noc_addr(mx, my, cache_l1), wr_base, nbytes);
    noc_async_read_barrier();
    cb_push_back(cb_xlo, nk);
    c.act2_pos = (c.act2_pos + nk) & 255u;
}

// Expand nk activation tiles into nk * 16 [1x32] residue-8 bf16 split pages (eliminating 8-element FPU block-exponent
// outlier shift and bf16 LSB loss), cached once per (phase_id, act_base, a0, nk) in OFF_idx_keys (10922 B).
__attribute__((noinline)) inline void split_rs8_cached(
    DmCtx& c, SplitLoCache& cache, uint32_t phase_id, uint32_t act_base, uint32_t a0, uint32_t nk, uint32_t cb_rs8,
    bool skip_cache = false) {
    const uint32_t npages = nk * 16u;
    if (c.act2_pos + npages > 256u) {
        const uint32_t pad = 256u - c.act2_pos;
        cb_reserve_back(cb_rs8, pad);
        cb_push_back(cb_rs8, pad);
        c.act2_pos = 0u;
    }
    if (!npages) {
        return;
    }
    const uint32_t rs8_tag = phase_id | 0x80000000u;
    const uint32_t cache_l1 = c.arena + mk41::w::OFF_idx_keys;
    const uint32_t nbytes = npages * 64u;
    const bool can_cache = (!skip_cache) && (nbytes <= mk41::w::SIZE_idx_keys);
    if (!can_cache || cache.rs8_phase_id != rs8_tag || cache.rs8_act_base != act_base || cache.rs8_a0 != a0 || cache.rs8_nk != nk) {
        cb_reserve_back(cb_rs8, npages);
        const uint32_t wr_base = get_write_ptr(cb_rs8);
        const uint32_t dst_base = can_cache ? cache_l1 : wr_base;
        invalidate_l1_cache();
        const uint32_t* __restrict__ s = reinterpret_cast<const uint32_t*>(act_base + a0 * 64u);
        for (uint32_t k = 0; k < nk; ++k) {
            uint32_t w[16];
            for (uint32_t i = 0; i < 16u; ++i) {
                w[i] = s[k * 16u + i];
            }
            for (uint32_t r = 0; r < 8u; ++r) {
                const uint32_t woff = r >> 1;
                const uint32_t sh = (r & 1u) * 16u;
                uint32_t* __restrict__ d_hi = reinterpret_cast<uint32_t*>(dst_base + (k * 16u + 2u * r + 0u) * 64u);
                uint32_t* __restrict__ d_lo = reinterpret_cast<uint32_t*>(dst_base + (k * 16u + 2u * r + 1u) * 64u);
                for (uint32_t g = 0; g < 4u; ++g) {
                    const uint32_t v = (w[4u * g + woff] >> sh) & 0xFFFFu;
                    const uint32_t hi = (((v >> 7) & 0xFFu) == 0xFFu) ? v : (v & 0xFFFEu);
                    const uint32_t lo = dmk_rs8::bf16_lo_bits(v);
                    const uint32_t hi_w = hi << sh;
                    const uint32_t lo_w = lo << sh;
                    d_hi[4u * g + 0u] = (woff == 0u) ? hi_w : 0u;
                    d_hi[4u * g + 1u] = (woff == 1u) ? hi_w : 0u;
                    d_hi[4u * g + 2u] = (woff == 2u) ? hi_w : 0u;
                    d_hi[4u * g + 3u] = (woff == 3u) ? hi_w : 0u;
                    d_lo[4u * g + 0u] = (woff == 0u) ? lo_w : 0u;
                    d_lo[4u * g + 1u] = (woff == 1u) ? lo_w : 0u;
                    d_lo[4u * g + 2u] = (woff == 2u) ? lo_w : 0u;
                    d_lo[4u * g + 3u] = (woff == 3u) ? lo_w : 0u;
                }
            }
        }
        dmk_rs8::rs8_fence_l1(dst_base + nbytes - 4u);
        if (!can_cache) {
            cb_push_back(cb_rs8, npages);
            c.act2_pos = (c.act2_pos + npages) & 255u;
            return;
        }
        cache.rs8_act_base = act_base;
        cache.rs8_phase_id = rs8_tag;
        cache.rs8_a0 = static_cast<uint16_t>(a0);
        cache.rs8_nk = static_cast<uint16_t>(nk);
        const uint32_t mx = c.map->my_xy & 0xFFu, my = (c.map->my_xy >> 8) & 0xFFu;
        noc_async_read(get_noc_addr(mx, my, cache_l1), wr_base, nbytes);
        noc_async_read_barrier();
        cb_push_back(cb_rs8, npages);
        c.act2_pos = (c.act2_pos + npages) & 255u;
        return;
    }
    cb_reserve_back(cb_rs8, npages);
    const uint32_t wr_base = get_write_ptr(cb_rs8);
    const uint32_t mx = c.map->my_xy & 0xFFu, my = (c.map->my_xy >> 8) & 0xFFu;
    noc_async_read(get_noc_addr(mx, my, cache_l1), wr_base, nbytes);
    noc_async_read_barrier();
    cb_push_back(cb_rs8, npages);
    c.act2_pos = (c.act2_pos + npages) & 255u;
}

// Execute one body-layer resident WUnitDesc (`mv_id` in 0..16) on BRISC and ship partials in wrap-safe batches to A
__attribute__((noinline)) inline bool exec_body_unit_brisc(
    DmCtx& c, const WUnitDesc& u, uint32_t tok_it, uint32_t l_idx, uint32_t l_abs,
    uint32_t& phase_mask, SplitLoCache& lo_cache) {
    if (!ensure_mv_act_ready(c, u.mv_id, tok_it, l_idx, phase_mask)) {
        return false;
    }
    const uint32_t J = u.j_tiles;
    const uint32_t nk = u.nk;
    const uint32_t a0 = u.a0;
    const uint32_t bct = u.bct ? u.bct : 2u;
    const uint32_t pid = mv_phase_id(u.mv_id);

    uint32_t act_sel = 0u;
    uint32_t act_base = c.arena + mk41::w::OFF_act_in;
    if (u.flags & WU_Q_BCAST) {
        act_sel = 1u;
        act_base = c.arena + mk41::w::OFF_q_bcast;
    } else if (u.flags & WU_ACT_H) {
        act_sel = 2u;
        act_base = c.arena + mk41::w::OFF_h_bcast;
    }

    if (u.flags & WU_FL_MHC) {
        push_ctrl_op(OP_MV_FP32W, J, nk, a0, 0u);
        split_act_lo(c, act_base, a0, nk, mk41::w::CB_act2);
    } else if (u.flags & WU_FL_RS8) {
        push_ctrl_op(OP_MV_RS8, J, nk, bct, 0u);
        const bool skip_rs8_cache = (pid == 4u) || (pid == 0u && !is_idx_src(l_abs));
        split_rs8_cached(c, lo_cache, pid, act_base, a0, nk, mk41::w::CB_act2, skip_rs8_cache);
    } else if (u.flags & WU_FL_SPLIT) {
        push_ctrl_op(OP_MV_SPLIT_HIFI2, J, nk, a0 | (bct << 16), act_sel);
        split_act_lo_cached(c, lo_cache, pid, act_base, a0, nk, mk41::w::CB_act2);
    } else {
        push_ctrl_op(OP_MV_HIFI3, J, nk, a0 | (bct << 16), act_sel);
    }

    const uint32_t cb_beg = c.arena + mk41::w::OFF_part_out;
    const uint32_t cb_end = cb_beg + mk41::w::SIZE_part_out;
    const uint32_t step = 8u;
    uint32_t cur_xy = 0xFFFFFFFFu, cur_cnt_l1 = 0u, cur_inc = 0u;
    uint32_t blk_xy[8], blk_cnt[8];
    for (uint32_t j0 = 0; j0 < J; j0 += step) {
        const uint32_t ct = (J - j0) < step ? (J - j0) : step;
        cb_wait_front(mk41::w::CB_part_out, ct);
        uint32_t rd_l1 = get_read_ptr(mk41::w::CB_part_out);
        for (uint32_t k = 0; k < ct; ++k) {
            const MvRoute rt = route_mv_tile(u.mv_id, j0 + k, u.slice_s);
            const uint32_t a_xy = c.map->a_xy[rt.a_idx];
            const uint32_t dst_l1 = c.arena + A_WLAND_RING_BASE +
                                    static_cast<uint32_t>(rt.ring_sub) * A_WLAND_RING_STRIDE +
                                    (static_cast<uint32_t>(rt.local_t) * static_cast<uint32_t>(rt.nslot) +
                                     static_cast<uint32_t>(rt.slot)) * 128u;
            const uint32_t cnt_l1 = c.arena + mk41::a::OFF_counters +
                                    (CNT_RED_RING0 + static_cast<uint32_t>(rt.ring_sub)) * 4u;
            noc_async_write(rd_l1, get_noc_addr(a_xy & 0xFFu, (a_xy >> 8) & 0xFFu, dst_l1), 128u);
            blk_xy[k] = a_xy;
            blk_cnt[k] = cnt_l1;
            rd_l1 += 128u;
            if (rd_l1 == cb_end) rd_l1 = cb_beg;
        }
        noc_async_writes_flushed();
        cb_pop_front_wrap(mk41::w::CB_part_out, ct);
        for (uint32_t k = 0; k < ct; ++k) {
            const uint32_t a_xy = blk_xy[k];
            const uint32_t cnt_l1 = blk_cnt[k];
            if (cur_inc && (a_xy != cur_xy || cnt_l1 != cur_cnt_l1)) {
                noc_semaphore_inc(get_noc_addr(cur_xy & 0xFFu, (cur_xy >> 8) & 0xFFu, cur_cnt_l1), cur_inc);
                cur_inc = 0u;
            }
            cur_xy = a_xy;
            cur_cnt_l1 = cnt_l1;
            ++cur_inc;
        }
    }
    if (cur_inc) {
        noc_semaphore_inc(get_noc_addr(cur_xy & 0xFFu, (cur_xy >> 8) & 0xFFu, cur_cnt_l1), cur_inc);
    }
    return true;
}

FORCE_INLINE bool find_gate_unit(
    const volatile DmkPlanHdr tt_l1_ptr* hdr,
    const volatile WUnitDesc tt_l1_ptr* units,
    uint32_t layer,
    WUnitDesc& out_u) {
    const uint32_t u0 = hdr->layer_u0[layer];
    const uint32_t un = hdr->layer_un[layer];
    for (uint32_t ui = 0; ui < un; ++ui) {
        const WUnitDesc cand =
            *const_cast<const WUnitDesc*>(reinterpret_cast<const volatile WUnitDesc*>(&units[u0 + ui]));
        if (cand.mv_id == 12u) {
            out_u = cand;
            return true;
        }
    }
    return false;
}

// Same-layer lookahead `ffn.gate(L)` matvec on predicted `x_ffn(L)` in `w_ext::CB_PRED_ACT` -> SP0 ping-pong `OFF_PRED_LAND`
__attribute__((noinline)) inline bool exec_pred_gate_unit_brisc(
    DmCtx& c, const WUnitDesc& u_gate, uint32_t& pred_seq) {
    const uint32_t rslot = pred_seq & 1u;
    ++pred_seq;
    if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_AUX_RING0]), pred_seq, 0x4Eu)) {
        return false;
    }
    const uint32_t J = u_gate.j_tiles;
    const uint32_t nk = u_gate.nk;
    const uint32_t a0 = u_gate.a0;
    const uint32_t bct = u_gate.bct ? u_gate.bct : 2u;
    push_ctrl_op(OP_MV_HIFI3, J, nk, a0 | (bct << 16), 3u);

    const uint32_t cb_beg = c.arena + mk41::w::OFF_part_out;
    const uint32_t cb_end = cb_beg + mk41::w::SIZE_part_out;
    const uint32_t sp0_xy = c.map->sp_xy[0];
    const uint32_t cnt_l1 = c.arena + mk41::spare::OFF_counters + (CNT_RED_RING0 + rslot) * 4u;
    cb_wait_front(mk41::w::CB_part_out, J);
    uint32_t rd_l1 = get_read_ptr(mk41::w::CB_part_out);
    for (uint32_t local_t = 0; local_t < J; ++local_t) {
        const uint32_t dst_l1 = c.arena + spare_ext::OFF_PRED_LAND + rslot * 6144u +
                                (local_t * 24u + static_cast<uint32_t>(u_gate.slice_s)) * 128u;
        noc_async_write(rd_l1, get_noc_addr(sp0_xy & 0xFFu, (sp0_xy >> 8) & 0xFFu, dst_l1), 128u);
        rd_l1 += 128u;
        if (rd_l1 == cb_end) rd_l1 = cb_beg;
    }
    noc_async_writes_flushed();
    cb_pop_front_wrap(mk41::w::CB_part_out, J);
    noc_semaphore_inc(get_noc_addr(sp0_xy & 0xFFu, (sp0_xy >> 8) & 0xFFu, cnt_l1), J);
    return true;
}

// Execute L40 LM head unit (`J = 505`, `fl = "split"`, `bct = 2`) in 3 passes (180 + 180 + 145) -> ring_slot = 0, 1, 2
__attribute__((noinline)) inline bool exec_head_unit_brisc(
    DmCtx& c, const WUnitDesc& u, uint32_t tok_it, uint32_t l_idx, uint32_t& phase_mask, SplitLoCache& lo_cache) {
    if (!ensure_mv_act_ready(c, 17u, tok_it, l_idx, phase_mask)) {
        return false;
    }
    const uint32_t nk = u.nk;
    const uint32_t a0 = u.a0;
    const uint32_t bct = 2u;
    const uint32_t pass_j[3] = {180u, 180u, 145u};
    const uint32_t act_base = c.arena + mk41::w::OFF_act_in;
    const uint32_t cb_beg = c.arena + mk41::w::OFF_part_out;
    const uint32_t cb_end = cb_beg + mk41::w::SIZE_part_out;

    for (uint32_t p = 0; p < 3u; ++p) {
        const uint32_t Jp = pass_j[p];
        const uint32_t cnt_l1 = c.arena + mk41::a::OFF_counters + (CNT_RED_RING0 + p) * 4u;
        if (u.flags & WU_FL_RS8) {
            push_ctrl_op(OP_MV_RS8, Jp, nk, bct, 0u);
            split_rs8_cached(c, lo_cache, 7u, act_base, a0, nk, mk41::w::CB_act2);
        } else {
            push_ctrl_op(OP_MV_SPLIT_HIFI2, Jp, nk, a0 | (bct << 16), 0u);
            split_act_lo_cached(c, lo_cache, 7u, act_base, a0, nk, mk41::w::CB_act2);
        }
        for (uint32_t j0 = 0; j0 < Jp; j0 += 9u) {
            const uint32_t ct = (Jp - j0) < 9u ? (Jp - j0) : 9u;
            cb_wait_front(mk41::w::CB_part_out, ct);
            uint32_t rd_l1 = get_read_ptr(mk41::w::CB_part_out);
            const uint32_t a_idx = j0 / 9u;
            const uint32_t a_xy = c.map->a_xy[a_idx];
            for (uint32_t local_t = 0; local_t < ct; ++local_t) {
                const uint32_t dst_l1 = c.arena + A_WLAND_RING_BASE + p * A_WLAND_RING_STRIDE +
                                        (local_t * 24u + static_cast<uint32_t>(u.slice_s)) * 128u;
                noc_async_write(rd_l1, get_noc_addr(a_xy & 0xFFu, (a_xy >> 8) & 0xFFu, dst_l1), 128u);
                rd_l1 += 128u;
                if (rd_l1 == cb_end) rd_l1 = cb_beg;
            }
            noc_async_writes_flushed();
            cb_pop_front_wrap(mk41::w::CB_part_out, ct);
            noc_semaphore_inc(get_noc_addr(a_xy & 0xFFu, (a_xy >> 8) & 0xFFu, cnt_l1), ct);
        }
    }
    return true;
}

constexpr uint32_t N_IDX_W = 24u;
static_assert((40u + N_IDX_W) * sizeof(uint32_t) <= mk41::w::SIZE_counters,
              "W0 indexer peer sync counters c.cnt[41..63] must fit inside mk41::w::SIZE_counters");

FORCE_INLINE void idx_worker_slice(
    uint32_t n_tiles, uint32_t w_idx, uint32_t& n_active, uint32_t& t_beg, uint32_t& my_tiles) {
    n_active = (n_tiles < N_IDX_W) ? n_tiles : N_IDX_W;
    if (w_idx >= n_active) {
        t_beg = 0u;
        my_tiles = 0u;
        return;
    }
    const uint32_t base_t = n_tiles / n_active;
    const uint32_t rem_t = n_tiles - base_t * n_active;
    t_beg = w_idx * base_t + (w_idx < rem_t ? w_idx : rem_t);
    my_tiles = base_t + (w_idx < rem_t ? 1u : 0u);
}

FORCE_INLINE bool idx_lb_active(
    const uint8_t* __restrict__ cand_bits, uint32_t n_c, uint32_t chip, uint32_t lb) {
    const uint32_t gb = (lb << 3) | chip;
    return ((gb << 3) < n_c) && (((cand_bits[gb >> 3] >> (gb & 7u)) & 1u) != 0u);
}

// 24-core parallel bit-exact 1M-context Indexer scoring + local top-512 selection -> W0 gathers & posts CPROD_W0 AG to S
__attribute__((noinline)) inline bool run_w0_indexer_brisc(
    DmCtx& c, uint32_t L, uint32_t n_c, uint32_t cand_blocks_addr, uint32_t tok_it, uint32_t l_idx,
    uint32_t n_idx_active, uint32_t t_beg, uint32_t my_tiles,
    uint32_t& w0_cseq, uint32_t& w0_cand_seq, uint32_t* w0_peer_seq, SplitLoCache& lo_cache,
    bool& cand_loaded_tok, uint32_t& br_cand_seq) {
    if (!wait_mslot(c, MSLOT_QIDX, ep_of(tok_it, l_idx, 0u), 0x44u)) {
        return false;
    }
    const bool use_cand = active_cand_use(L, n_c, cand_blocks_addr);
    const bool emit_cand = active_cand_src(L, n_c, cand_blocks_addr);
    const uint8_t* __restrict__ cand_bits =
        reinterpret_cast<const uint8_t*>(c.arena + w_ext::OFF_CAND_MASK);
    const uint32_t lb_beg = t_beg << 2;
    const uint32_t lb_end = (t_beg + my_tiles) << 2;
    uint32_t active_tiles = my_tiles;
    if (use_cand) {
        if (!cand_loaded_tok) {
            if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_NC_READY]), ++br_cand_seq, 0x4Du)) {
                return false;
            }
            cand_loaded_tok = true;
        }
        invalidate_l1_cache();
        uint32_t active_lbs = 0u;
        for (uint32_t lb = lb_beg; lb < lb_end; ++lb) {
            if (idx_lb_active(cand_bits, n_c, c.chip, lb)) {
                ++active_lbs;
            }
        }
        active_tiles = (active_lbs + 3u) >> 2;
    } else {
        invalidate_l1_cache();
    }

    uint16_t* __restrict__ keys = reinterpret_cast<uint16_t*>(c.arena + w_ext::OFF_KEYS_U16);
    uint32_t* __restrict__ hist = reinterpret_cast<uint32_t*>(c.arena + w_ext::OFF_BKEYS_U32);
    uint16_t* __restrict__ out_k = reinterpret_cast<uint16_t*>(c.arena + w_ext::OFF_LOCAL_TOPK);
    uint32_t* __restrict__ out_i = reinterpret_cast<uint32_t*>(c.arena + w_ext::OFF_LOCAL_TOPK + 1024u);
    uint16_t* __restrict__ prev_k = reinterpret_cast<uint16_t*>(c.arena + w_ext::OFF_PREV_TOPK);
    uint32_t* __restrict__ prev_i = reinterpret_cast<uint32_t*>(c.arena + w_ext::OFF_PREV_TOPK + 1024u);
    uint32_t* __restrict__ out_blk = reinterpret_cast<uint32_t*>(c.arena + w_ext::OFF_LOCAL_BLKS);
    uint32_t* __restrict__ prev_blk = reinterpret_cast<uint32_t*>(c.arena + w_ext::OFF_PREV_BLKS);

    uint32_t run_n = 0u, blk_n = 0u;
    if (active_tiles > 0u) {
    // 1. Expand q_idx [32, 128] bf16 into residue-8 split CB_QEXP0 (kt=0..1) and CB_QEXP1 (kt=2..3) + CB_W_IDX
    const uint16_t* __restrict__ q_raw =
        reinterpret_cast<const uint16_t*>(c.arena + mk41::w::OFF_qidx_bcast);
    const uint16_t* __restrict__ w_raw =
        reinterpret_cast<const uint16_t*>(c.arena + mk41::w::OFF_qidx_bcast + 8192u);

    cb_reserve_back(w_ext::CB_QEXP0, 8u);
    cb_reserve_back(w_ext::CB_W_IDX, 1u);
    const uint32_t q0_addr = get_write_ptr(w_ext::CB_QEXP0);
    const uint32_t wb_addr = get_write_ptr(w_ext::CB_W_IDX);
    uint16_t* __restrict__ q0 = reinterpret_cast<uint16_t*>(q0_addr);

    auto split_qv = [](uint16_t qv, uint16_t& hi, uint16_t& lo) __attribute__((always_inline)) {
        hi = static_cast<uint16_t>(qv & 0xFFFEu);
        const uint16_t E = static_cast<uint16_t>((qv >> 7) & 0xFFu);
        lo = ((qv & 1u) != 0u && E > 7u) ? static_cast<uint16_t>((qv & 0x8000u) | ((E - 7u) << 7)) : 0u;
    };
    for (uint32_t kt = 0u; kt < 4u; ++kt) {
        uint16_t* __restrict__ d_hi = q0 + (2u * kt + 0u) * 1024u;
        uint16_t* __restrict__ d_lo = q0 + (2u * kt + 1u) * 1024u;
        const uint32_t kt_base = kt * 32u;
        for (uint32_t h = 0u; h < 32u; ++h) {
            const uint32_t f_h = ((h & 16u) << 5) + ((h & 15u) << 4);
            const uint16_t* __restrict__ qr = q_raw + h * 128u + kt_base;
            for (uint32_t c = 0u; c < 16u; ++c) {
                uint16_t hi0, lo0, hi1, lo1;
                split_qv(qr[c],       hi0, lo0);
                split_qv(qr[16u + c], hi1, lo1);
                d_hi[f_h + c]        = hi0;
                d_lo[f_h + c]        = lo0;
                d_hi[f_h + 256u + c] = hi1;
                d_lo[f_h + 256u + c] = lo1;
            }
        }
    }
    uint32_t* __restrict__ wb32 = reinterpret_cast<uint32_t*>(wb_addr);
    for (uint32_t h = 0u; h < 32u; ++h) {
        const uint16_t wv = w_raw[h];
        const uint32_t wv2 = (static_cast<uint32_t>(wv) << 16) | static_cast<uint32_t>(wv);
        const uint32_t h_w32 = (((h & 16u) << 5) + ((h & 15u) << 4)) >> 1;
        for (uint32_t cw = 0u; cw < 8u; ++cw) {
            wb32[h_w32 + cw] = wv2;
            wb32[h_w32 + 128u + cw] = wv2;
        }
    }
    dmk_rs8::rs8_fence_l1(q0_addr + 16380u);
    dmk_rs8::rs8_fence_l1(wb_addr + 2044u);
    cb_push_back(w_ext::CB_QEXP0, 8u);
    cb_push_back(w_ext::CB_W_IDX, 1u);

    // 2. Dispatch OP_INDEX_SCORE across this worker's densely packed active tiles
    push_ctrl_op(OP_INDEX_SCORE, active_tiles, 0u, 0u, 0u);

    // prev_blk (8192 B) is unused when use_cand && !emit_cand; reuse [0..512) u32s as dense win_lbs[512]
    uint32_t* __restrict__ win_lbs = prev_blk;
    uint32_t scan_lb = lb_beg;
    for (uint32_t at0 = 0u; at0 < active_tiles; at0 += 128u) {
        const uint32_t t0 = t_beg + at0;
        const uint32_t win_tiles = (active_tiles - at0) < 128u ? (active_tiles - at0) : 128u;
        const uint32_t win_n = win_tiles << 5;
        if (use_cand) {
            const uint32_t max_win_lbs = win_tiles << 2;
            uint32_t wcnt = 0u;
            while (wcnt < max_win_lbs && scan_lb < lb_end) {
                if (idx_lb_active(cand_bits, n_c, c.chip, scan_lb)) {
                    win_lbs[wcnt++] = scan_lb;
                }
                ++scan_lb;
            }
            while (wcnt < max_win_lbs) {
                win_lbs[wcnt++] = 0xFFFFFFFFu;
            }
        }
        for (uint32_t m = 0u; m < run_n; ++m) {
            prev_k[m] = out_k[m];
            prev_i[m] = out_i[m];
        }
        for (uint32_t b = 0u; b < 256u; ++b) hist[b] = 0u;
        for (uint32_t m = 0u; m < run_n; ++m) {
            ++hist[prev_k[m] >> 8];
        }
        uint32_t cand_cnt = run_n;

        for (uint32_t wt = 0u; wt < win_tiles; ++wt) {
            cb_wait_front(w_ext::CB_IDX_SC, 1u);
            invalidate_l1_cache();
            const uint32_t* __restrict__ sc = reinterpret_cast<const uint32_t*>(get_read_ptr(w_ext::CB_IDX_SC));
            for (uint32_t b_sub = 0u; b_sub < 4u; ++b_sub) {
                const uint32_t lb = use_cand ? win_lbs[(wt << 2) | b_sub] : (((t0 + wt) << 2) | b_sub);
                const uint32_t base_r = b_sub << 3;
                const uint32_t base_wl = (wt << 5) | base_r;
                if (lb == 0xFFFFFFFFu) {
                    for (uint32_t rr = 0u; rr < 8u; ++rr) {
                        keys[base_wl | rr] = 0u;
                    }
                    continue;
                }
                const uint32_t g_base = (lb << 6) | (c.chip << 3);
                for (uint32_t rr = 0u; rr < 8u; ++rr) {
                    const uint32_t wl = base_wl | rr;
                    const uint32_t g = g_base | rr;
                    if (g < n_c) {
                        const uint32_t r = base_r | rr;
                        const uint32_t bits = (r < 16u) ? sc[r] : sc[256u + (r - 16u)];
                        uint16_t kv = static_cast<uint16_t>(bf16_key(bits >> 16));
                        if (kv == 0u) kv = 1u;  // reserve 0 strictly for unused padding slots
                        keys[wl] = kv;
                        ++hist[kv >> 8];
                        ++cand_cnt;
                    } else {
                        keys[wl] = 0u;
                    }
                }
            }
            cb_pop_front(w_ext::CB_IDX_SC, 1u);
        }

        if (cand_cnt <= 512u) {
            uint32_t out_n = run_n;
            for (uint32_t wl = 0u; wl < win_n; ++wl) {
                const uint16_t kv = keys[wl];
                if (kv != 0u) {
                    const uint32_t lb = use_cand ? win_lbs[wl >> 3] : ((t0 << 2) + (wl >> 3));
                    out_k[out_n] = kv;
                    out_i[out_n] = (lb << 6) | (c.chip << 3) | (wl & 7u);
                    ++out_n;
                }
            }
            run_n = out_n;
        } else {
            const uint32_t want_k = 512u;
            uint32_t above = 0u, cut_hi = 255u;
            for (;; --cut_hi) {
                if (above + hist[cut_hi] >= want_k || cut_hi == 0u) break;
                above += hist[cut_hi];
            }
            uint32_t* __restrict__ lo_hist = hist + 256u;
            for (uint32_t b = 0u; b < 256u; ++b) lo_hist[b] = 0u;
            for (uint32_t m = 0u; m < run_n; ++m) {
                const uint16_t kv = prev_k[m];
                if ((kv >> 8) == cut_hi) ++lo_hist[kv & 0xFFu];
            }
            for (uint32_t wl = 0u; wl < win_n; ++wl) {
                const uint16_t kv = keys[wl];
                if (kv != 0u && (kv >> 8) == cut_hi) ++lo_hist[kv & 0xFFu];
            }
            const uint32_t need_lo = want_k - above;
            uint32_t lo_above = 0u, cut_lo = 255u;
            for (;; --cut_lo) {
                if (lo_above + lo_hist[cut_lo] >= need_lo || cut_lo == 0u) break;
                lo_above += lo_hist[cut_lo];
            }
            const uint16_t cut_kv = static_cast<uint16_t>((cut_hi << 8) | cut_lo);
            uint32_t eq_rem = need_lo - lo_above;
            uint32_t out_n = 0u;
            for (uint32_t m = 0u; m < run_n && out_n < want_k; ++m) {
                const uint16_t kv = prev_k[m];
                if (kv > cut_kv || (kv == cut_kv && eq_rem > 0u && (--eq_rem, true))) {
                    out_k[out_n] = kv;
                    out_i[out_n] = prev_i[m];
                    ++out_n;
                }
            }
            for (uint32_t wl = 0u; wl < win_n && out_n < want_k; ++wl) {
                const uint16_t kv = keys[wl];
                if (kv > cut_kv || (kv != 0u && kv == cut_kv && eq_rem > 0u && (--eq_rem, true))) {
                    const uint32_t lb = use_cand ? win_lbs[wl >> 3] : ((t0 << 2) + (wl >> 3));
                    out_k[out_n] = kv;
                    out_i[out_n] = (lb << 6) | (c.chip << 3) | (wl & 7u);
                    ++out_n;
                }
            }
            run_n = out_n;
        }

        // Fold window's <= 512 local 8-entry blocks into running top-2048 local blocks on L20 (>16K)
        if (emit_cand) {
            const uint32_t lb0 = t0 << 2;
            const uint32_t win_lb = win_n >> 3;
            for (uint32_t m = 0u; m < blk_n; ++m) prev_blk[m] = out_blk[m];
            for (uint32_t b = 0u; b < 256u; ++b) hist[b] = 0u;
            for (uint32_t m = 0u; m < blk_n; ++m) {
                ++hist[prev_blk[m] >> 24];
            }
            uint32_t bcand = blk_n;
            for (uint32_t wlb = 0u; wlb < win_lb; ++wlb) {
                const uint32_t lb = lb0 + wlb;
                const uint32_t b = (lb << 3) | c.chip;
                uint16_t bk = 0u;
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if ((b << 3) + m < n_c) {
                        const uint16_t kv = keys[(wlb << 3) + m];
                        if (kv > bk) bk = kv;
                    }
                }
                keys[wlb] = bk;
                if (bk != 0u) {
                    ++hist[bk >> 8];
                    ++bcand;
                }
            }
            if (bcand <= 2048u) {
                uint32_t bout = blk_n;
                for (uint32_t wlb = 0u; wlb < win_lb; ++wlb) {
                    const uint16_t bk = keys[wlb];
                    if (bk != 0u) {
                        out_blk[bout++] = (static_cast<uint32_t>(bk) << 16) | (0xFFFFu - (lb0 + wlb));
                    }
                }
                blk_n = bout;
            } else {
                const uint32_t want_b = 2048u;
                uint32_t babove = 0u, bcut_hi = 255u;
                for (;; --bcut_hi) {
                    if (babove + hist[bcut_hi] >= want_b || bcut_hi == 0u) break;
                    babove += hist[bcut_hi];
                }
                uint32_t* __restrict__ lo_hist = hist + 256u;
                for (uint32_t b = 0u; b < 256u; ++b) lo_hist[b] = 0u;
                for (uint32_t m = 0u; m < blk_n; ++m) {
                    if ((prev_blk[m] >> 24) == bcut_hi) ++lo_hist[(prev_blk[m] >> 16) & 0xFFu];
                }
                for (uint32_t wlb = 0u; wlb < win_lb; ++wlb) {
                    const uint16_t bk = keys[wlb];
                    if (bk != 0u && (bk >> 8) == bcut_hi) ++lo_hist[bk & 0xFFu];
                }
                const uint32_t bneed_lo = want_b - babove;
                uint32_t blo_above = 0u, bcut_lo = 255u;
                for (;; --bcut_lo) {
                    if (blo_above + lo_hist[bcut_lo] >= bneed_lo || bcut_lo == 0u) break;
                    blo_above += lo_hist[bcut_lo];
                }
                const uint16_t cut_bk = static_cast<uint16_t>((bcut_hi << 8) | bcut_lo);
                uint32_t beq_rem = bneed_lo - blo_above;
                uint32_t bout = 0u;
                for (uint32_t m = 0u; m < blk_n && bout < want_b; ++m) {
                    const uint16_t bk = static_cast<uint16_t>(prev_blk[m] >> 16);
                    if (bk > cut_bk || (bk == cut_bk && beq_rem > 0u && (--beq_rem, true))) {
                        out_blk[bout++] = prev_blk[m];
                    }
                }
                for (uint32_t wlb = 0u; wlb < win_lb && bout < want_b; ++wlb) {
                    const uint16_t bk = keys[wlb];
                    if (bk > cut_bk || (bk != 0u && bk == cut_bk && beq_rem > 0u && (--beq_rem, true))) {
                        out_blk[bout++] = (static_cast<uint32_t>(bk) << 16) | (0xFFFFu - (lb0 + wlb));
                    }
                }
                blk_n = bout;
            }
        }
    }
    }

    lo_cache.rs8_phase_id = 0xFFFFFFFFu;  // OFF_idx_keys / CB_act2 scratch reused during indexer
    if (lo_cache.phase_id == 7u) lo_cache.phase_id = 0xFFFFFFFFu;

    // 4-subgroup parallel top-512 merge: {0..5}->W0, {6..11}->W6, {12..17}->W12, {18..23}->W18, then leaders -> W0.
    // Encode `(run_n << 20)` in `out_i[0]` when `run_n > 0` so downstream readers know exact count without trailing fill.
    const uint32_t g_lead = (c.index / 6u) * 6u;
    if (c.index != g_lead) {
        if (run_n > 0u) {
            out_i[0] = (out_i[0] & 0xFFFFFu) | (run_n << 20);
        } else {
            out_k[0] = 0u;
            out_i[0] = 0u;
        }
        if (run_n < 512u) out_k[run_n] = 0u;
        dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(&out_k[run_n < 512u ? run_n : 511u]));
        dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(&out_i[run_n > 0u ? (run_n - 1u) : 0u]));
        if (emit_cand) {
            if (blk_n < 2048u) out_blk[blk_n] = 0u;
            dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(&out_blk[blk_n < 2048u ? blk_n : 2047u]));
        }
        const uint32_t lead_xy = c.map->w_xy[g_lead];
        noc_semaphore_inc(get_noc_addr(lead_xy & 0xFFu, (lead_xy >> 8) & 0xFFu,
                                       reinterpret_cast<uint32_t>(&c.cnt[40u + c.index])),
                          1u);
        return true;
    }

    const uint32_t total_idx_tiles = (n_c + 255u) >> 8;
    const uint32_t all_peers_buf = c.arena + mk41::w::OFF_mx_dec;
    auto merge_peer_group = [&](const uint32_t* peers, uint32_t n_peers, const uint16_t* peer_max_k) -> bool {
        if (!n_peers) return true;
        for (uint32_t bi = 0u; bi < n_peers; ++bi) {
            const uint32_t pw = peers[bi];
            const uint32_t target = ++w0_peer_seq[pw];
            if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[40u + pw]), target, 0x4Cu)) {
                return false;
            }
        }
        for (uint32_t bi = 0u; bi < n_peers; ++bi) {
            const uint32_t pw = peers[bi];
            const uint32_t max_k = peer_max_k[bi];
            const uint32_t k_cnt_with_sentinel = (max_k < 512u) ? (max_k + 1u) : 512u;
            const uint32_t pw_k_bytes = ((k_cnt_with_sentinel * 2u) + 31u) & ~31u;
            const uint32_t pw_i_bytes = ((max_k * 4u) + 31u) & ~31u;
            const uint32_t pxy = c.map->w_xy[pw];
            const uint32_t peer_dst = all_peers_buf + bi * 3072u;
            noc_async_read(get_noc_addr(pxy & 0xFFu, (pxy >> 8) & 0xFFu, c.arena + w_ext::OFF_LOCAL_TOPK),
                           peer_dst, pw_k_bytes);
            noc_async_read(get_noc_addr(pxy & 0xFFu, (pxy >> 8) & 0xFFu, c.arena + w_ext::OFF_LOCAL_TOPK + 1024u),
                           peer_dst + 1024u, pw_i_bytes);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        uint16_t peer_len[6];
        uint32_t total_cand = run_n;
        for (uint32_t bi = 0u; bi < n_peers; ++bi) {
            const uint16_t* __restrict__ pk = reinterpret_cast<const uint16_t*>(all_peers_buf + bi * 3072u);
            uint32_t* __restrict__ pi = reinterpret_cast<uint32_t*>(all_peers_buf + bi * 3072u + 1024u);
            uint32_t pn = (pk[0] == 0u) ? 0u : (pi[0] >> 20);
            if (pn > peer_max_k[bi]) pn = peer_max_k[bi];
            if (pn > 0u) pi[0] &= 0xFFFFFu;
            peer_len[bi] = static_cast<uint16_t>(pn);
            total_cand += pn;
        }
        if (run_n > 0u) out_i[0] &= 0xFFFFFu;

        if (total_cand <= 512u) {
            for (uint32_t bi = 0u; bi < n_peers; ++bi) {
                const uint32_t pn = peer_len[bi];
                const uint16_t* __restrict__ pk = reinterpret_cast<const uint16_t*>(all_peers_buf + bi * 3072u);
                const uint32_t* __restrict__ pi = reinterpret_cast<const uint32_t*>(all_peers_buf + bi * 3072u + 1024u);
                for (uint32_t m = 0u; m < pn; ++m) {
                    out_k[run_n + m] = pk[m];
                    out_i[run_n + m] = pi[m];
                }
                run_n += pn;
            }
        } else {
            for (uint32_t m = 0u; m < run_n; ++m) {
                prev_k[m] = out_k[m];
                prev_i[m] = out_i[m];
            }
            for (uint32_t b = 0u; b < 256u; ++b) hist[b] = 0u;
            for (uint32_t m = 0u; m < run_n; ++m) ++hist[prev_k[m] >> 8];
            for (uint32_t bi = 0u; bi < n_peers; ++bi) {
                const uint32_t pn = peer_len[bi];
                const uint16_t* __restrict__ pk = reinterpret_cast<const uint16_t*>(all_peers_buf + bi * 3072u);
                for (uint32_t m = 0u; m < pn; ++m) ++hist[pk[m] >> 8];
            }
            const uint32_t want_k = 512u;
            uint32_t above = 0u, cut_hi = 255u;
            for (;; --cut_hi) {
                if (above + hist[cut_hi] >= want_k || cut_hi == 0u) break;
                above += hist[cut_hi];
            }
            uint32_t* __restrict__ lo_hist = hist + 256u;
            for (uint32_t b = 0u; b < 256u; ++b) lo_hist[b] = 0u;
            for (uint32_t m = 0u; m < run_n; ++m) {
                if ((prev_k[m] >> 8) == cut_hi) ++lo_hist[prev_k[m] & 0xFFu];
            }
            for (uint32_t bi = 0u; bi < n_peers; ++bi) {
                const uint32_t pn = peer_len[bi];
                const uint16_t* __restrict__ pk = reinterpret_cast<const uint16_t*>(all_peers_buf + bi * 3072u);
                for (uint32_t m = 0u; m < pn; ++m) {
                    if ((pk[m] >> 8) == cut_hi) ++lo_hist[pk[m] & 0xFFu];
                }
            }
            const uint32_t need_lo = want_k - above;
            uint32_t lo_above = 0u, cut_lo = 255u;
            for (;; --cut_lo) {
                if (lo_above + lo_hist[cut_lo] >= need_lo || cut_lo == 0u) break;
                lo_above += lo_hist[cut_lo];
            }
            const uint16_t cut_kv = static_cast<uint16_t>((cut_hi << 8) | cut_lo);
            uint32_t eq_rem = need_lo - lo_above;
            uint32_t out_n = 0u;
            for (uint32_t m = 0u; m < run_n && out_n < want_k; ++m) {
                const uint16_t kv = prev_k[m];
                if (kv > cut_kv || (kv == cut_kv && eq_rem > 0u && (--eq_rem, true))) {
                    out_k[out_n] = kv;
                    out_i[out_n] = prev_i[m];
                    ++out_n;
                }
            }
            for (uint32_t bi = 0u; bi < n_peers && out_n < want_k; ++bi) {
                const uint32_t pn = peer_len[bi];
                const uint16_t* __restrict__ pk = reinterpret_cast<const uint16_t*>(all_peers_buf + bi * 3072u);
                const uint32_t* __restrict__ pi = reinterpret_cast<const uint32_t*>(all_peers_buf + bi * 3072u + 1024u);
                for (uint32_t m = 0u; m < pn && out_n < want_k; ++m) {
                    const uint16_t kv = pk[m];
                    if (kv > cut_kv || (kv == cut_kv && eq_rem > 0u && (--eq_rem, true))) {
                        out_k[out_n] = kv;
                        out_i[out_n] = pi[m];
                        ++out_n;
                    }
                }
            }
            run_n = out_n;
        }
        return true;
    };

    // NOTE: Must be called immediately after merge_peer_group() on the exact same peers[] so w0_peer_seq barriers have already fired.
    auto merge_peer_blks = [&](const uint32_t* peers, uint32_t n_peers, const uint16_t* peer_max_b) -> void {
        if (!n_peers) return;
        for (uint32_t bi = 0u; bi < n_peers; ++bi) {
            const uint32_t pw = peers[bi];
            const uint32_t max_b = peer_max_b[bi];
            const uint32_t b_cnt_with_sentinel = (max_b < 2048u) ? (max_b + 1u) : 2048u;
            const uint32_t pw_blk_bytes = ((b_cnt_with_sentinel * 4u) + 31u) & ~31u;
            const uint32_t pxy = c.map->w_xy[pw];
            noc_async_read(get_noc_addr(pxy & 0xFFu, (pxy >> 8) & 0xFFu, c.arena + w_ext::OFF_LOCAL_BLKS),
                           all_peers_buf + bi * 8192u, pw_blk_bytes);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        uint16_t peer_bn[5];
        uint32_t total_blks = blk_n;
        for (uint32_t bi = 0u; bi < n_peers; ++bi) {
            const uint32_t* __restrict__ pblk =
                reinterpret_cast<const uint32_t*>(all_peers_buf + bi * 8192u);
            const uint32_t max_b = peer_max_b[bi];
            uint32_t pbn = 0u;
            while (pbn < max_b && pblk[pbn] != 0u) ++pbn;
            peer_bn[bi] = static_cast<uint16_t>(pbn);
            total_blks += pbn;
        }
        if (total_blks <= blk_n) return;
        if (total_blks <= 2048u) {
            for (uint32_t bi = 0u; bi < n_peers; ++bi) {
                const uint32_t pbn = peer_bn[bi];
                const uint32_t* __restrict__ pblk =
                    reinterpret_cast<const uint32_t*>(all_peers_buf + bi * 8192u);
                for (uint32_t m = 0u; m < pbn; ++m) out_blk[blk_n + m] = pblk[m];
                blk_n += pbn;
            }
        } else {
            for (uint32_t m = 0u; m < blk_n; ++m) prev_blk[m] = out_blk[m];
            for (uint32_t b = 0u; b < 256u; ++b) hist[b] = 0u;
            for (uint32_t m = 0u; m < blk_n; ++m) ++hist[prev_blk[m] >> 24];
            for (uint32_t bi = 0u; bi < n_peers; ++bi) {
                const uint32_t pbn = peer_bn[bi];
                const uint32_t* __restrict__ pblk =
                    reinterpret_cast<const uint32_t*>(all_peers_buf + bi * 8192u);
                for (uint32_t m = 0u; m < pbn; ++m) ++hist[pblk[m] >> 24];
            }
            const uint32_t want_b = 2048u;
            uint32_t babove = 0u, bcut_hi = 255u;
            for (;; --bcut_hi) {
                if (babove + hist[bcut_hi] >= want_b || bcut_hi == 0u) break;
                babove += hist[bcut_hi];
            }
            uint32_t* __restrict__ lo_hist = hist + 256u;
            for (uint32_t b = 0u; b < 256u; ++b) lo_hist[b] = 0u;
            for (uint32_t m = 0u; m < blk_n; ++m) {
                if ((prev_blk[m] >> 24) == bcut_hi) ++lo_hist[(prev_blk[m] >> 16) & 0xFFu];
            }
            for (uint32_t bi = 0u; bi < n_peers; ++bi) {
                const uint32_t pbn = peer_bn[bi];
                const uint32_t* __restrict__ pblk =
                    reinterpret_cast<const uint32_t*>(all_peers_buf + bi * 8192u);
                for (uint32_t m = 0u; m < pbn; ++m) {
                    if ((pblk[m] >> 24) == bcut_hi) ++lo_hist[(pblk[m] >> 16) & 0xFFu];
                }
            }
            const uint32_t bneed_lo = want_b - babove;
            uint32_t blo_above = 0u, bcut_lo = 255u;
            for (;; --bcut_lo) {
                if (blo_above + lo_hist[bcut_lo] >= bneed_lo || bcut_lo == 0u) break;
                blo_above += lo_hist[bcut_lo];
            }
            const uint16_t cut_bk = static_cast<uint16_t>((bcut_hi << 8) | bcut_lo);
            uint32_t beq_rem = bneed_lo - blo_above;
            uint32_t bout = 0u;
            for (uint32_t m = 0u; m < blk_n && bout < want_b; ++m) {
                const uint16_t bk = static_cast<uint16_t>(prev_blk[m] >> 16);
                if (bk > cut_bk || (bk == cut_bk && beq_rem > 0u && (--beq_rem, true))) {
                    out_blk[bout++] = prev_blk[m];
                }
            }
            for (uint32_t bi = 0u; bi < n_peers && bout < want_b; ++bi) {
                const uint32_t pbn = peer_bn[bi];
                const uint32_t* __restrict__ pblk =
                    reinterpret_cast<const uint32_t*>(all_peers_buf + bi * 8192u);
                for (uint32_t m = 0u; m < pbn && bout < want_b; ++m) {
                    const uint16_t bk = static_cast<uint16_t>(pblk[m] >> 16);
                    if (bk > cut_bk || (bk == cut_bk && beq_rem > 0u && (--beq_rem, true))) {
                        out_blk[bout++] = pblk[m];
                    }
                }
            }
            blk_n = bout;
        }
    };

    // Subgroup Stage 1: merge up to 5 local subgroup peers into this leader's OFF_LOCAL_TOPK (+ optional OFF_LOCAL_BLKS)
    {
        const uint32_t g_end = (g_lead + 6u < n_idx_active) ? (g_lead + 6u) : n_idx_active;
        uint32_t sub_peers[5];
        uint16_t sub_max[5];
        uint16_t sub_max_b[5];
        uint32_t n_sub = 0u;
        for (uint32_t pw = g_lead + 1u; pw < g_end; ++pw) {
            uint32_t dummy_act = 0u, dummy_beg = 0u, pw_tiles = 0u;
            idx_worker_slice(total_idx_tiles, pw, dummy_act, dummy_beg, pw_tiles);
            const uint32_t max_k = (pw_tiles << 5) < 512u ? (pw_tiles << 5) : 512u;
            const uint32_t max_b = (pw_tiles << 2) < 2048u ? (pw_tiles << 2) : 2048u;
            sub_peers[n_sub] = pw;
            sub_max[n_sub] = static_cast<uint16_t>(max_k);
            sub_max_b[n_sub] = static_cast<uint16_t>(max_b);
            ++n_sub;
        }
        if (!merge_peer_group(sub_peers, n_sub, sub_max)) return false;
        if (emit_cand && n_sub > 0u) {
            merge_peer_blks(sub_peers, n_sub, sub_max_b);
        }
    }

    // Secondary leaders (W6, W12, W18) encode count, fence local top-k + candidate blks, notify W0, and return
    if (c.index > 0u) {
        if (run_n > 0u) {
            out_i[0] = (out_i[0] & 0xFFFFFu) | (run_n << 20);
        } else {
            out_k[0] = 0u;
            out_i[0] = 0u;
        }
        if (run_n < 512u) out_k[run_n] = 0u;
        dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(&out_k[run_n < 512u ? run_n : 511u]));
        dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(&out_i[run_n > 0u ? (run_n - 1u) : 0u]));
        if (emit_cand) {
            if (blk_n < 2048u) out_blk[blk_n] = 0u;
            dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(&out_blk[blk_n < 2048u ? blk_n : 2047u]));
        }
        const uint32_t w0_xy = c.map->w_xy[0];
        noc_semaphore_inc(get_noc_addr(w0_xy & 0xFFu, (w0_xy >> 8) & 0xFFu,
                                       reinterpret_cast<uint32_t>(&c.cnt[40u + c.index])),
                          1u);
        return true;
    }

    // Stage 2 on W0: merge active secondary leaders {6, 12, 18}, plus their subgroup-merged L20 (>16K) candidate blocks
    if (n_idx_active > 6u) {
        uint32_t gl_peers[3];
        uint16_t gl_max[3];
        uint32_t n_gl = 0u;
        for (uint32_t gl = 6u; gl < n_idx_active; gl += 6u) {
            gl_peers[n_gl] = gl;
            gl_max[n_gl] = 512u;
            ++n_gl;
        }
        if (!merge_peer_group(gl_peers, n_gl, gl_max)) return false;
        if (emit_cand && n_gl > 0u) {
            const uint16_t gl_max_b[3] = {2048u, 2048u, 2048u};
            merge_peer_blks(gl_peers, n_gl, gl_max_b);
        }
    }

    if (run_n > 0u) {
        out_i[0] = (out_i[0] & 0xFFFFFu) | (run_n << 20);
    } else {
        out_k[0] = 0u;
        out_i[0] = 0u;
    }
    if (run_n < 512u) {
        out_k[run_n] = 0u;
    }
    dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(&out_k[run_n < 512u ? run_n : 511u]));
    dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(&out_i[run_n > 0u ? (run_n - 1u) : 0u]));

    // 3. AllGather 3072 B per chip onto S's S_TOP512_RING_BASE + inc S's CNT_AUX_RING0
    const uint32_t ccmd_stage = c.arena + w_ext::OFF_BKEYS_U32 + 3968u;
    const uint32_t dst_ring = c.arena + S_TOP512_RING_BASE + (w0_cseq & 3u) * S_TOP512_RING_STRIDE;
    const uint32_t sem_l1 = c.arena + mk41::s::OFF_counters + (CNT_AUX_RING0 + (w0_cseq & 3u)) * 4u;
    mk41::CCmd cmd = make_ag_cmd(c, c.arena + w_ext::OFF_LOCAL_TOPK, 3072u, c.map->s_xy, dst_ring, 3072u, sem_l1, w0_cseq);
    post_ccmd(c, CPROD_W0, ccmd_stage, cmd);
    ++w0_cseq;

    // 4. On L20 when nb > 2048: AllGather top-2048 packed local candidate blocks (8192 B/chip) to S_CAND_BIG_RING_BASE
    if (emit_cand) {
        for (uint32_t i = blk_n; i < 2048u; ++i) out_blk[i] = 0u;
        dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(&out_blk[2047]));
        const uint32_t cring = c.arena + S_CAND_BIG_RING_BASE + (w0_cand_seq & 1u) * S_CAND_BIG_RING_STRIDE;
        const uint32_t csem = c.arena + mk41::s::OFF_counters + (CNT_AUX_RING0 + (w0_cseq & 3u)) * 4u;
        mk41::CCmd bcmd = make_ag_cmd(c, c.arena + w_ext::OFF_LOCAL_BLKS, 8192u,
                                      c.map->s_xy, cring, 8192u, csem, w0_cseq);
        post_ccmd(c, CPROD_W0, ccmd_stage, bcmd);
        ++w0_cand_seq;
        ++w0_cseq;
    }
    lo_cache.rs8_phase_id = 0xFFFFFFFFu;
    if (lo_cache.phase_id == 7u) lo_cache.phase_id = 0xFFFFFFFFu;
    return true;
}

__attribute__((noinline)) inline void run_brisc(DmCtx& c) {
    const volatile DmkPlanHdr tt_l1_ptr* hdr = plan_hdr(c);
    const volatile WUnitDesc tt_l1_ptr* units = unit_table(c);
    const volatile MxWorkerHdr tt_l1_ptr* mh = mx_hdr_w(c, hdr);
    const uint32_t l_start = hdr->layer_start;
    const uint32_t l_end = l_start + hdr->layer_count;

    // Pin resident multicast landing CBs once across the entire persistent lifetime
    cb_reserve_back(mk41::w::CB_act_in, 256u);
    cb_push_back(mk41::w::CB_act_in, 256u);
    cb_reserve_back(mk41::w::CB_q_bcast, 128u);
    cb_push_back(mk41::w::CB_q_bcast, 128u);
    cb_reserve_back(mk41::w::CB_cb_h, 63u);
    cb_push_back(mk41::w::CB_cb_h, 63u);
    cb_reserve_back(w_ext::CB_PRED_ACT, 256u);
    cb_push_back(w_ext::CB_PRED_ACT, 256u);

    c.cnt[CNT_AUX_RING0] = 0u;
    c.cnt[CNT_NC_READY] = 0u;
    dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(const_cast<uint32_t*>(&c.cnt[CNT_AUX_RING0])));
    dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(const_cast<uint32_t*>(&c.cnt[CNT_NC_READY])));

    if (c.index < N_IDX_W) {
        uint32_t* __restrict__ z0 = reinterpret_cast<uint32_t*>(c.arena + w_ext::OFF_QEXP0);
        for (uint32_t i = 0; i < (16384u >> 2); ++i) {
            z0[i] = 0u;
        }
        for (uint32_t i = 41u; i < 64u; ++i) {
            c.cnt[i] = 0u;
        }
        c.cnt[CNT_BR_READY] = 0u;
        dmk_rs8::rs8_fence_l1(c.arena + w_ext::OFF_QEXP0 + 16380u);
        dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(const_cast<uint32_t*>(&c.cnt[CNT_BR_READY])));
        dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(const_cast<uint32_t*>(&c.cnt[63])));
    }

    uint32_t w0_cseq = 0u, w0_cand_seq = 0u, body_idx = 0u, br_cand_seq = 0u, pred_seq = 0u;
    uint32_t w0_peer_seq[24] = {};
    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    uint32_t tok_it = 0u;
    while (loop.next()) {
        if (!wait_tok_start(c, tok_it, 0x40u)) break;
        const volatile TokBcast tt_l1_ptr* tb = tok_bcast(c);
        if (tb->flags & TOK_FLAG_STOP) break;

        bool ok = true;
        bool br_cand_loaded = false;
        for (uint32_t L = l_start; L < l_end; ++L) {
            const uint32_t l_idx = L - l_start;
            const uint32_t u0 = hdr->layer_u0[L];
            const uint32_t un = hdr->layer_un[L];
            uint32_t phase_mask = 0u;
            SplitLoCache lo_cache{};

            if (is_head_layer(L)) {
                if (tb->flags & TOK_FLAG_SKIP_HEAD) continue;
                for (uint32_t ui = 0; ui < un; ++ui) {
                    const WUnitDesc u = *const_cast<const WUnitDesc*>(reinterpret_cast<const volatile WUnitDesc*>(&units[u0 + ui]));
                    if (!exec_head_unit_brisc(c, u, tok_it, l_idx, phase_mask, lo_cache)) { ok = false; break; }
                }
            } else {
                const uint32_t n_c = comp_entries_at(L, tb->pos);
                uint32_t n_idx_active = 0u, idx_t_beg = 0u, idx_my_tiles = 0u;
                if (is_idx_src(L) && (n_c > 512u)) {
                    idx_worker_slice((n_c + 255u) >> 8, c.index, n_idx_active, idx_t_beg, idx_my_tiles);
                }
                const bool do_idx = (idx_my_tiles > 0u);
                bool idx_done = !do_idx;
                const bool has_pred_gate = (tok_pf_max(tb) > 0u);
                bool pred_done = !has_pred_gate;

                // 1. Execute resident body units mv_id <= 16, running same-layer lookahead gate(L) right after
                //    Indexer / mv_id >= 10u (`wo_a`) as soon as `pred_act(L)` lands from R0!
                for (uint32_t ui = 0u; ui <= un; ++ui) {
                    WUnitDesc u{};
                    const bool at_end = (ui == un);
                    if (!at_end) {
                        u = *const_cast<const WUnitDesc*>(reinterpret_cast<const volatile WUnitDesc*>(&units[u0 + ui]));
                    }
                    if (!pred_done && (at_end || u.mv_id >= 7u)) {
                        WUnitDesc u_gate{};
                        if (find_gate_unit(hdr, units, L, u_gate)) {
                            if (!exec_pred_gate_unit_brisc(c, u_gate, pred_seq)) { ok = false; break; }
                        }
                        pred_done = true;
                    }
                    if (!idx_done && (at_end || u.mv_id >= 10u)) {
                        if (!run_w0_indexer_brisc(c, L, n_c, tb->kv_cand_blocks_addr, tok_it, l_idx,
                                                  n_idx_active, idx_t_beg, idx_my_tiles,
                                                  w0_cseq, w0_cand_seq, w0_peer_seq, lo_cache,
                                                  br_cand_loaded, br_cand_seq)) { ok = false; break; }
                        idx_done = true;
                    }
                    if (at_end) break;
                    if (should_skip_unit(u, tb)) {
                        continue;
                    }
                    if (!exec_body_unit_brisc(c, u, tok_it, l_idx, L, phase_mask, lo_cache)) { ok = false; break; }
                }
                if (!ok) break;

                // 2. MX routed w13 + SwiGLU -> Q's OFF_h_bcast[9..62]
                if (!mx_worker_brisc_w13<mk41::w::CB_mx_stage, mk41::w::CB_mx_dec,
                                         mk41::w::CB_mx_part, mk41::w::CB_mx_acc>(c, mh, tok_it, l_idx)) {
                    ok = false; break;
                }

                // 3. MX routed w2 (waits on MSLOT_H_BCAST sub=1) -> A0..A19 ring_sub=2 slot=0
                if (!mx_worker_brisc_w2<mk41::w::CB_mx_stage, mk41::w::CB_mx_dec,
                                        mk41::w::CB_mx_part, mk41::w::CB_mx_acc>(c, mh, tok_it, l_idx, body_idx)) {
                    ok = false; break;
                }
                ++body_idx;
            }
        }
        if (!ok) break;
        ++tok_it;
    }

    push_stop();
    cb_wait_front(w_ext::CB_PRED_ACT, 256u);
    cb_pop_front(w_ext::CB_PRED_ACT, 256u);
    cb_wait_front(mk41::w::CB_cb_h, 63u);
    cb_pop_front(mk41::w::CB_cb_h, 63u);
    cb_wait_front(mk41::w::CB_q_bcast, 128u);
    cb_pop_front(mk41::w::CB_q_bcast, 128u);
    cb_wait_front(mk41::w::CB_act_in, 256u);
    cb_pop_front(mk41::w::CB_act_in, 256u);
    c.cnt[CNT_PROG_BR] = DONE_MAGIC;
}

// Stream one resident unit on NCRISC concurrently across all 24 W cores (hardware GDDR6/NoC arbiter interleaves bursts)
__attribute__((noinline, noclone)) inline bool stream_w_unit_ncrisc(
    DmCtx& c, const WUnitDesc& u, uint32_t phys_bank, uint32_t layer_bank_base,
    uint32_t my_tok_addr, uint32_t peer_tok_addr, uint32_t& turn_wait) {
    (void)my_tok_addr;
    (void)peer_tok_addr;
    (void)turn_wait;

    const uint32_t dram_addr = layer_bank_base + static_cast<uint32_t>(u.bank_page_off) * 2048u;
    if (u.flags & WU_HEAD) {
        const uint32_t nk = u.nk;
        const uint32_t pass_j[3] = {180u, 180u, 145u};
        uint32_t page_off = 0u;
        for (uint32_t p = 0; p < 3u; ++p) {
            stream_unit_to_ring(c, phys_bank, dram_addr + page_off * 2048u, false, pass_j[p], nk, 2u,
                                mk41::w::CB_res_ring, 0u);
            page_off += pass_j[p] * nk;
        }
    } else {
        const bool is_mhc = (u.flags & WU_FL_MHC) != 0u;
        const uint32_t bct = u.bct ? u.bct : 2u;
        stream_unit_to_ring(c, phys_bank, dram_addr, is_mhc, u.j_tiles, u.nk, bct, mk41::w::CB_res_ring, 0u);
    }
    return true;
}

__attribute__((noinline, noclone)) inline bool stream_w0_ik_ncrisc(
    DmCtx& c, uint32_t L, uint32_t cand_blocks_addr, uint32_t ik_addr, uint32_t n_c,
    uint32_t t_beg, uint32_t my_tiles, bool emits_ckv, uint32_t tok_it, uint32_t l_idx,
    bool& cand_loaded_tok, uint32_t& nc_cand_seq) {
    flush_res_ring(c, mk41::w::CB_res_ring);
    noc_async_read_barrier();
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    const bool use_cand = active_cand_use(L, n_c, cand_blocks_addr);
    if (use_cand && !cand_loaded_tok) {
        const uint32_t nb = (n_c + 7u) >> 3;
        uint32_t rd_bytes = (((nb + 7u) >> 3) + 15u) & ~15u;
        if (rd_bytes > 16384u) rd_bytes = 16384u;
        dram_read(0u, cand_blocks_addr, c.arena + w_ext::OFF_CAND_MASK, rd_bytes);
        invalidate_l1_cache();
        c.cnt[CNT_NC_READY] = ++nc_cand_seq;
        dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(const_cast<uint32_t*>(&c.cnt[CNT_NC_READY])));
        cand_loaded_tok = true;
    }
    const uint8_t* __restrict__ cand_bits =
        reinterpret_cast<const uint8_t*>(c.arena + w_ext::OFF_CAND_MASK);
    bool waited_aux = !emits_ckv;

    constexpr uint32_t PG4 = 8192u;
    // BabyRISC LocalCBInterface stores fifo_limit and fifo_size in BYTES (NOT 16B words!).
    const LocalCBInterface& cbi = get_local_cb_interface(mk41::w::CB_ik_stage);
    const uint32_t cb_base = cbi.fifo_limit - cbi.fifo_size;
    const uint32_t cb_end  = cbi.fifo_limit;
    uint32_t wa = get_write_ptr(mk41::w::CB_ik_stage);

    uint32_t scan_lb = t_beg << 2;
    const uint32_t lb_end = (t_beg + my_tiles) << 2;
    auto next_packed_tile = [&](uint32_t out_lbs[4]) -> bool {
        if (!use_cand) {
            if (scan_lb >= lb_end) return false;
            out_lbs[0] = scan_lb;
            out_lbs[1] = (scan_lb + 1u < lb_end) ? (scan_lb + 1u) : 0xFFFFFFFFu;
            out_lbs[2] = (scan_lb + 2u < lb_end) ? (scan_lb + 2u) : 0xFFFFFFFFu;
            out_lbs[3] = (scan_lb + 3u < lb_end) ? (scan_lb + 3u) : 0xFFFFFFFFu;
            scan_lb += 4u;
            return true;
        }
        uint32_t cnt = 0u;
        while (cnt < 4u && scan_lb < lb_end) {
            if (idx_lb_active(cand_bits, n_c, c.chip, scan_lb)) {
                out_lbs[cnt++] = scan_lb;
            }
            ++scan_lb;
        }
        if (cnt == 0u) return false;
        while (cnt < 4u) out_lbs[cnt++] = 0xFFFFFFFFu;
        return true;
    };

    uint32_t cur_lbs[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    bool has_next = next_packed_tile(cur_lbs);
    bool slot_read[2] = {false, false};
    uint32_t head = 0u, tail = 0u;
    while (has_next || tail < head) {
        if (has_next && (head - tail) < 2u) {
            const uint32_t inflight = (head - tail) * 4u;
            cb_reserve_back(mk41::w::CB_ik_stage, inflight + 4u);
            const uint32_t slot = head & 1u;
            noc_async_read_set_trid(slot + 1u);
            bool any_read = false;
            bool any_zero = false;
            uint32_t last_zero_addr = wa;
            for (uint32_t b_sub = 0u; b_sub < 4u; ++b_sub) {
                const uint32_t b_off = b_sub * 8u;
                const uint32_t lb = cur_lbs[b_sub];
                if (lb != 0xFFFFFFFFu) {
                    const uint32_t g_base = (lb << 6) | (c.chip << 3);
                    for (uint32_t rr = 0u; rr < 8u; ++rr) {
                        const uint32_t r = b_off + rr;
                        const uint32_t g = g_base | rr;
                        const uint32_t dst = wa + r * 256u;
                        if (g < n_c) {
                            if (!waited_aux && (g + 1u == n_c)) {
                                if (!wait_mslot(c, MSLOT_QIDX, ep_of(tok_it, l_idx, 0u), 0x4Au)) {
                                    return false;
                                }
                                waited_aux = true;
                            }
                            noc_async_read(get_noc_addr_from_bank_id<true>(g % 12u, ik_addr + (g / 12u) * 256u),
                                           dst, 256u);
                            any_read = true;
                        } else {
                            uint32_t* __restrict__ z = reinterpret_cast<uint32_t*>(dst);
                            for (uint32_t w = 0; w < 64u; ++w) z[w] = 0u;
                            any_zero = true;
                            last_zero_addr = dst + 252u;
                        }
                    }
                } else {
                    const uint32_t dst_blk = wa + b_off * 256u;
                    uint32_t* __restrict__ z = reinterpret_cast<uint32_t*>(dst_blk);
                    for (uint32_t w = 0; w < 512u; ++w) z[w] = 0u;
                    any_zero = true;
                    last_zero_addr = dst_blk + 2044u;
                }
            }
            if (any_zero) {
                dmk_rs8::rs8_fence_l1(last_zero_addr);
            }
            slot_read[slot] = any_read;
            wa += PG4;
            if (wa >= cb_end) wa = cb_base;
            ++head;
            has_next = next_packed_tile(cur_lbs);
            continue;
        }
        const uint32_t slot = tail & 1u;
        if (slot_read[slot]) {
            noc_async_read_barrier_with_trid(slot + 1u);
        }
        cb_push_back(mk41::w::CB_ik_stage, 4u);
        ++tail;
    }
    noc_async_read_set_trid(0u);
    return true;
}

__attribute__((noinline)) inline void run_ncrisc(DmCtx& c) {
    const volatile DmkPlanHdr tt_l1_ptr* hdr = plan_hdr(c);
    const volatile WUnitDesc tt_l1_ptr* units = unit_table(c);
    const volatile MxWorkerHdr tt_l1_ptr* mh = mx_hdr_w(c, hdr);
    const uint32_t l_start = hdr->layer_start;
    const uint32_t l_end = l_start + hdr->layer_count;
    const uint32_t log_bank = c.index >> 1;
    const uint32_t phys_bank = hdr->phys_bank[log_bank];
    const uint32_t my_tok_addr = reinterpret_cast<uint32_t>(&c.cnt[40]);
    const uint32_t peer_tok_addr = c.arena + mk41::w::OFF_counters + 40u * 4u;

    init_mx_stage_exps(c.arena + mk41::w::OFF_mx_stage);

    uint32_t bank_base_cache[40];
    uint32_t ik_addr_cache[40];
    bool ldt_cached = false;
    uint32_t turn_wait = 0u, nc_cand_seq = 0u;
    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    uint32_t tok_it = 0u;
    while (loop.next()) {
        if (!wait_tok_start(c, tok_it, 0x4Bu)) break;
        const volatile TokBcast tt_l1_ptr* tb = tok_bcast(c);
        if (tb->flags & TOK_FLAG_STOP) break;
        if (!ldt_cached) {
            for (uint32_t LL = l_start; LL < l_end && LL < 40u; ++LL) {
                const volatile mk41::LayerDesc tt_l1_ptr* ldt_init = stage_ldt_row(c, LL, mk41::w::OFF_ldt_rows);
                bank_base_cache[LL] = c.dram + ldt_init->res_off[log_bank];
                ik_addr_cache[LL] = ldt_init->ik_addr;
            }
            ldt_cached = true;
        }

        bool ok = true;
        bool nc_cand_loaded = false;
        for (uint32_t L = l_start; L < l_end; ++L) {
            const uint32_t l_idx = L - l_start;
            const uint32_t u0 = hdr->layer_u0[L];
            const uint32_t un = hdr->layer_un[L];

            if (is_head_layer(L)) {
                if (tb->flags & TOK_FLAG_SKIP_HEAD) continue;
                for (uint32_t ui = 0; ui < un; ++ui) {
                    const WUnitDesc u = *const_cast<const WUnitDesc*>(reinterpret_cast<const volatile WUnitDesc*>(&units[u0 + ui]));
                    if (!stream_w_unit_ncrisc(c, u, phys_bank, c.head_base, my_tok_addr, peer_tok_addr, turn_wait)) {
                        ok = false; break;
                    }
                }
                flush_res_ring(c, mk41::w::CB_res_ring);
            } else {
                const uint32_t bank_base = bank_base_cache[L];
                const uint32_t ik_addr = ik_addr_cache[L];
                const uint32_t n_c = comp_entries_at(L, tb->pos);
                uint32_t n_idx_active = 0u, idx_t_beg = 0u, idx_my_tiles = 0u;
                if (is_idx_src(L) && (n_c > 512u)) {
                    idx_worker_slice((n_c + 255u) >> 8, c.index, n_idx_active, idx_t_beg, idx_my_tiles);
                }
                const bool emits_ckv = emits_ckv_at(L, tb->pos);
                const bool do_idx = (idx_my_tiles > 0u);
                bool idx_done = !do_idx;
                const bool has_pred_gate = (tok_pf_max(tb) > 0u);
                bool pred_done = !has_pred_gate;

                for (uint32_t ui = 0u; ui <= un; ++ui) {
                    WUnitDesc u{};
                    const bool at_end = (ui == un);
                    if (!at_end) {
                        u = *const_cast<const WUnitDesc*>(reinterpret_cast<const volatile WUnitDesc*>(&units[u0 + ui]));
                    }
                    if (!pred_done && (at_end || u.mv_id >= 7u)) {
                        WUnitDesc u_gate{};
                        if (find_gate_unit(hdr, units, L, u_gate)) {
                            if (!stream_w_unit_ncrisc(c, u_gate, phys_bank, bank_base,
                                                      my_tok_addr, peer_tok_addr, turn_wait)) {
                                ok = false; break;
                            }
                        }
                        pred_done = true;
                    }
                    if (!idx_done && (at_end || u.mv_id >= 10u)) {
                        if (!stream_w0_ik_ncrisc(c, L, tb->kv_cand_blocks_addr, ik_addr, n_c,
                                                 idx_t_beg, idx_my_tiles, emits_ckv, tok_it, l_idx,
                                                 nc_cand_loaded, nc_cand_seq)) {
                            ok = false; break;
                        }
                        idx_done = true;
                    }
                    if (at_end) break;
                    if (should_skip_unit(u, tb)) {
                        continue;
                    }
                    if (!stream_w_unit_ncrisc(c, u, phys_bank, bank_base, my_tok_addr, peer_tok_addr, turn_wait)) {
                        ok = false; break;
                    }
                }
                if (!ok) break;

                flush_res_ring(c, mk41::w::CB_res_ring);
                if (!mx_worker_ncrisc_w13<mk41::w::CB_mx_stage, w_ext::OFF_MX_PG_BUF>(c, mh, tok_it, l_idx)) { ok = false; break; }
                if (!mx_worker_ncrisc_w2<mk41::w::CB_mx_stage, w_ext::OFF_MX_PG_BUF>(c, mh, tok_it, l_idx)) { ok = false; break; }
            }
        }
        flush_res_ring(c, mk41::w::CB_res_ring);
        if (!ok) break;
        ++tok_it;
    }
    c.cnt[CNT_PROG_NC] = DONE_MAGIC;
}

}  // namespace dmk::role_w
