// mk41 DMK Roles S, M, C, IO, and SPARE:
//   - Role S: CSA top-512 merge/broadcast (MSLOT_S_IDX), 384-expert router score + top-6 ascending + renorm +
//             LRU directory + Request/Ready paging + WorkOrderBlock multicast (MSLOT_WO_BCAST), and L40 8-chip argmax!
//   - Role M: 8-chip hc_attn_fn / hc_ffn_fn sum + quad-plane 20-iter Sinkhorn -> MSLOT_MCOEF to R0..R4!
//   - Role C: 1x8 ring tt-fabric endpoint draining exact per-token CCmd count + end-of-token 8-chip ring barrier!
//   - Role IO: BRISC D2HSocket sender (Requests + Publish); NCRISC TokenRecord intake/DRAM read, RoPE + TokBcast
//              multicast (MSLOT_TOK), and bit-exact E4M3xE8M0 Engram dequant + multicast (MSLOT_ENGRAM)!
//   - Role SPARE (9 cores): 9 of the 54 MX expert workers (w13 + SwiGLU -> Q; w2 -> A0..A19)!
#pragma once
#include "dmk_prod_common.hpp"
#include "s_policy.hpp"

#if MK_ROLE_ID == 6 && defined(COMPILE_FOR_BRISC)
#include "fabric_c.hpp"
#endif

#if MK_ROLE_ID == 7 && !defined(COMPILE_FOR_TRISC)
#include "host_io.hpp"
#endif

namespace dmk {

// =====================================================================================================================
// Role S
// =====================================================================================================================
namespace role_s {

using namespace dmk::prod;

__attribute__((noinline)) inline uint32_t run_router_score_384(
    DmCtx& c, const uint32_t* __restrict__ raw_ring, uint32_t nch, uint32_t bias_l1) {
    cb_reserve_back(s_ext::CB_RTR_IN32, 2u);
    const uint32_t wr_base = get_write_ptr(s_ext::CB_RTR_IN32);
    const uint32_t mx = c.map->my_xy & 0xFFu, my = (c.map->my_xy >> 8) & 0xFFu;
    noc_async_read(get_noc_addr(mx, my, bias_l1), wr_base + 4096u, 1536u);
    invalidate_l1_cache();
    uint32_t* __restrict__ lg_dst = reinterpret_cast<uint32_t*>(wr_base);
    for (uint32_t ci = 0; ci < nch; ++ci) {
        const uint32_t* __restrict__ src = raw_ring + ci * 48u;
        uint32_t* __restrict__ dst = lg_dst + ci * 48u;
        for (uint32_t i = 0; i < 48u; ++i) dst[i] = src[i];
    }
    for (uint32_t e = nch * 48u; e < 384u; ++e) lg_dst[e] = 0u;
    dmk_rs8::rs8_fence_l1(wr_base + 1532u);
    noc_async_read_barrier();
    cb_push_back(s_ext::CB_RTR_IN32, 2u);

    push_ctrl_op(OP_ROUTER_SCORE, 1u, 0u, 1u, 0u);
    cb_wait_front(s_ext::CB_RTR_OUT32, 2u);
    invalidate_l1_cache();
    return get_read_ptr(s_ext::CB_RTR_OUT32);
}

__attribute__((noinline)) inline bool issue_pred_prefetch_layer(
    DmCtx& c, uint32_t L_next, uint32_t pos, uint32_t nch, uint32_t io_xy,
    uint32_t pf_scan_cur, uint32_t pf_max_cur, uint32_t pf_margin_cur, uint32_t bias_next_buf,
    uint32_t& pred_cseq, uint32_t& wo_seq, uint32_t& req_wr, uint32_t& tok_nreq,
    s_role::PfQueue& pfq, uint32_t* tok_pf_slots, uint32_t* tok_pf_n, uint32_t* rdy_busy) {
    const uint32_t p_sem = reinterpret_cast<uint32_t>(&c.cnt[CNT_PRED_RING0 + (pred_cseq & 3u)]);
    if (!wait_epoch(c, p_sem, c_ring_target(c, pred_cseq), 0x8Fu)) {
        return false;
    }
    const uint32_t p_land = c.arena + S_PRED_RING_BASE + (pred_cseq & 3u) * S_PRED_RING_STRIDE;
    ++pred_cseq;

    const uint32_t rtr_rd = run_router_score_384(c, reinterpret_cast<const uint32_t*>(p_land), nch, bias_next_buf);
    uint16_t preds[s_role::MAX_PF];
    for (uint32_t i = 0; i < s_role::MAX_PF; ++i) preds[i] = 0xFFFFu;
    s_role::select_top_preds_desc_dense(c, rtr_rd, pf_scan_cur, preds, pf_margin_cur);
    cb_pop_front(s_ext::CB_RTR_OUT32, 2u);
    const uint32_t n_pf = s_role::build_prefetch_request(
        c, L_next, pos, ++wo_seq, preds, pf_scan_cur, pf_max_cur, pfq, tok_pf_slots, tok_pf_n, rdy_busy);
    if (n_pf && (c.flags & FLAG_HAS_SOCKET) && (c.flags & FLAG_PRIMARY_IO)) {
        if (!s_role::post_request(c, io_xy, c.arena + mk41::io::OFF_req_ring,
                                  c.arena + mk41::io::OFF_req_ctl, req_wr++)) {
            return false;
        }
        tok_nreq += 1u;
    }
    return true;
}

__attribute__((noinline)) inline void run_brisc(DmCtx& c) {
    const volatile DmkPlanHdr tt_l1_ptr* hdr = plan_hdr(c);
    const uint32_t l_start = hdr->layer_start;
    const uint32_t l_end = l_start + hdr->layer_count;
    const uint32_t io_xy = c.map->io_xy;
    const uint32_t stage = c.arena + S_STAGE_TMP;
    const uint32_t pub_buf       = stage + 2048u;  // [2048 .. 2176): 128 B Publish page (L40)
    const uint32_t ccmd_buf      = stage + 4096u;  // [4096 .. 4224): CCmd staging (L40)

    // Pre-zero CB_RTR_IN32 (8192 B) once at startup so padding lanes in [384..1024) of both tiles stay 0.0f
    {
        volatile uint32_t tt_l1_ptr* z = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + s_ext::OFF_RTR_IN32);
        for (uint32_t i = 0u; i < 2048u; ++i) z[i] = 0u;
    }

    uint32_t router_cseq = 0u, pred_cseq = 0u, top512_seq = 0u, s_cand_seq = 0u, head_seq = 0u, argmax_cseq = 0u;
    uint32_t wo_seq = 0u, req_wr = 0u;
    bool dir_inited = false;
    bool ldt_bias_cached = false;
    uint32_t dir_n_slots = 240u;
    s_role::PfQueue pfq{};
    pfq.layer = 0u;
    pfq.n = 0u;
    uint32_t tok_pf_n[2] = {0u, 0u};
    uint32_t* const rdy_busy = reinterpret_cast<uint32_t*>(c.arena + S_RDY_BUSY_BASE);
    for (uint32_t w = 0u; w < 32u; ++w) rdy_busy[w] = 0u;
    *reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + mk41::s::OFF_io_rd_mirror) = 0u;

    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    uint32_t tok_it = 0u;
    while (loop.next()) {
        if (!wait_tok_start(c, tok_it, 0x80u)) break;
        const volatile TokBcast tt_l1_ptr* tb = tok_bcast(c);
        if (tb->flags & TOK_FLAG_STOP) {
            write_partial_inc(io_xy, 0u, 0u, 0u, c.arena + mk41::io::OFF_counters + CNT_C_DONE * 4u, 1u);
            break;
        }
        if (!dir_inited) {
            dir_n_slots = tb->n_mx_slots ? tb->n_mx_slots : 240u;
            s_role::ensure_dir_init(c, dir_n_slots);
            dir_inited = true;
        }
        if (!ldt_bias_cached) {
            for (uint32_t LL = l_start; LL < l_end; ++LL) {
                const uint32_t ldt_dst = c.arena + s_ext::OFF_LDT_CACHE + LL * sizeof(mk41::LayerDesc);
                dram_read(0u, c.ldt_base + LL * sizeof(mk41::LayerDesc), ldt_dst, sizeof(mk41::LayerDesc));
                invalidate_l1_cache();
                if (!is_head_layer(LL)) {
                    const volatile mk41::LayerDesc tt_l1_ptr* ldt_r =
                        reinterpret_cast<const volatile mk41::LayerDesc tt_l1_ptr*>(ldt_dst);
                    dram_read(0u, ldt_r->small_off + SLAB_GATE_BIAS_ALL,
                              c.arena + s_ext::OFF_BIAS_CACHE + LL * 1536u, 1536u);
                    dram_read(0u, ldt_r->small_off + SLAB_GATE_BIAS_VL_ALL,
                              c.arena + s_ext::OFF_BIAS_VL_CACHE + LL * 1536u, 1536u);
                }
            }
            invalidate_l1_cache();
            ldt_bias_cached = true;
        }
        const uint32_t pf_ep = tok_it & 1u;
        uint32_t* const cur_pf_slots = reinterpret_cast<uint32_t*>(c.arena + S_PF_EPOCH_BASE + pf_ep * S_PF_EPOCH_STRIDE);
        volatile s_role::SlotRec tt_l1_ptr* slots_dir =
            reinterpret_cast<volatile s_role::SlotRec tt_l1_ptr*>(c.arena + mk41::s::OFF_dir_slots);
        volatile uint16_t tt_l1_ptr* pools_dir =
            reinterpret_cast<volatile uint16_t tt_l1_ptr*>(c.arena + mk41::s::OFF_dir_pools);
        if (tok_pf_n[pf_ep] > 0u) {
            volatile uint16_t tt_l1_ptr* slot_exp =
                reinterpret_cast<volatile uint16_t tt_l1_ptr*>(c.arena + S_SLOT_EXP_BASE);
            for (uint32_t i = 0u; i < tok_pf_n[pf_ep]; ++i) {
                const uint32_t entry = cur_pf_slots[i];
                const uint16_t ps = static_cast<uint16_t>(entry & 0xFFFFu);
                const uint16_t eg = static_cast<uint16_t>(entry >> 16);
                if (slots_dir[ps].gen == eg) {
                    if ((slots_dir[ps].state & 0x7Fu) == static_cast<uint8_t>(mk41::SlotState::LOADING)) {
                        if (ps < 4425u && slot_exp[ps] != s_role::SLOT_NONE) {
                            slots_dir[ps].state = (slots_dir[ps].state & 0x80u) | static_cast<uint8_t>(mk41::SlotState::VALID);
                        } else {
                            slots_dir[ps].state = static_cast<uint8_t>(mk41::SlotState::FREE);
                            s_role::lru_to_tail(slots_dir, pools_dir, slots_dir[ps].layer, ps);
                        }
                    }
                }
            }
            tok_pf_n[pf_ep] = 0u;
        }
        // Rebuild 1024-bit rdy_busy cleanly from live prev_ep prefetches (t-2 slots were already promoted/freed above)
        for (uint32_t w = 0u; w < 32u; ++w) rdy_busy[w] = 0u;
        const uint32_t prev_ep = pf_ep ^ 1u;
        if (tok_pf_n[prev_ep] > 0u) {
            uint32_t* const prev_pf_slots =
                reinterpret_cast<uint32_t*>(c.arena + S_PF_EPOCH_BASE + prev_ep * S_PF_EPOCH_STRIDE);
            uint32_t keep = 0u;
            for (uint32_t i = 0u; i < tok_pf_n[prev_ep]; ++i) {
                const uint32_t entry = prev_pf_slots[i];
                const uint16_t ps = static_cast<uint16_t>(entry & 0xFFFFu);
                const uint16_t eg = static_cast<uint16_t>(entry >> 16);
                if (slots_dir[ps].gen == eg) {
                    prev_pf_slots[keep++] = entry;
                    s_role::rdy_set_busy(rdy_busy, ps);
                }
            }
            tok_pf_n[prev_ep] = keep;
        }
        pfq.n = 0u;
        const uint32_t nch = n_ring_chips(c);
        const uint64_t t_tok0 = dmk_now();
        uint64_t t_prof = t_tok0;
        uint32_t prof_cyc[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        const bool full_prof = (l_start == 0u && l_end == 41u);
        uint32_t tok_nreq = 0u;

        bool ok = true;
        bool has_cached_idx = false;

        for (uint32_t L = l_start; L < l_end; ++L) {
            const uint32_t l_idx = L - l_start;
            const volatile mk41::LayerDesc tt_l1_ptr* ldt =
                reinterpret_cast<const volatile mk41::LayerDesc tt_l1_ptr*>(
                    c.arena + s_ext::OFF_LDT_CACHE + L * sizeof(mk41::LayerDesc));

            if (is_head_layer(L)) {
                if (full_prof) {
                    if (!wait_mslot(c, MSLOT_H_BCAST, ep_of(tok_it, 39u, 1u), 0x88u)) { ok = false; break; }
                    uint64_t t_now = dmk_now();
                    prof_cyc[5] += static_cast<uint32_t>(t_now - t_prof);
                    t_prof = t_now;
                    if (!(tb->flags & TOK_FLAG_SKIP_HEAD)) {
                        if (!wait_mslot(c, MSLOT_ACT_HEAD, ep_of(tok_it, 40u, 0u), 0x89u)) { ok = false; break; }
                        t_now = dmk_now();
                        prof_cyc[6] += static_cast<uint32_t>(t_now - t_prof);
                        t_prof = t_now;
                    }
                }
                uint32_t g_bits = 0u, g_vid = 0u;
                if (!(tb->flags & TOK_FLAG_SKIP_HEAD)) {
                    // 1. Wait for all 20 local A cores' {best_bits, best_vocab_idx} pairs in S_HEAD20_RING_BASE (16B stride)
                    const uint32_t h_cnt_addr = reinterpret_cast<uint32_t>(&c.cnt[CNT_RED_RING0 + (head_seq & 3u)]);
                    const uint32_t want_h = ((head_seq >> 2) + 1u) * 20u;
                    if (!wait_epoch(c, h_cnt_addr, want_h, 0x81u)) { ok = false; break; }

                    const volatile uint32_t tt_l1_ptr* pairs = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(
                        c.arena + S_HEAD20_RING_BASE + (head_seq & 3u) * S_HEAD20_RING_STRIDE);
                    ++head_seq;

                    uint32_t loc_key = 0u, loc_bits = 0xFF800000u, loc_vid = 0xFFFFFFFFu;
                    for (uint32_t i = 0; i < 20u; ++i) {
                        const uint32_t b = pairs[4u * i];
                        const uint32_t v = pairs[4u * i + 1u];
                        if (v == 0xFFFFFFFFu) continue;
                        const uint32_t k = f32_key(b);
                        if (loc_vid == 0xFFFFFFFFu || k > loc_key || (k == loc_key && v < loc_vid)) {
                            loc_key = k;
                            loc_bits = b;
                            loc_vid = v;
                        }
                    }

                    // 2. AllGather 16 B {loc_bits, loc_vid, 0, 0} across all 8 chips onto S_ARGMAX_RING_BASE (sem = CNT_C_DONE)
                    volatile uint32_t tt_l1_ptr* loc_am = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(stage + 3072u);
                    loc_am[0] = loc_bits;
                    loc_am[1] = loc_vid;
                    loc_am[2] = 0u;
                    loc_am[3] = 0u;
                    const uint32_t ag_ring = c.arena + S_ARGMAX_RING_BASE + (argmax_cseq & 3u) * S_ARGMAX_RING_STRIDE;
                    const uint32_t ag_sem  = reinterpret_cast<uint32_t>(&c.cnt[CNT_C_DONE]);
                    mk41::CCmd cmd = make_ag_cmd(c, stage + 3072u, 16u, c.map->s_xy, ag_ring, 16u, ag_sem, argmax_cseq);
                    post_ccmd(c, CPROD_S, ccmd_buf, cmd);
                    ++argmax_cseq;
                    if (!wait_epoch(c, ag_sem, argmax_cseq * nch, 0x82u)) { ok = false; break; }

                    const volatile uint32_t tt_l1_ptr* all_am =
                        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(ag_ring);
                    uint32_t g_key = 0u;
                    g_bits = 0xFF800000u;
                    g_vid = 0u;
                    for (uint32_t ci = 0; ci < nch; ++ci) {
                        const uint32_t b = all_am[4u * ci];
                        const uint32_t v = all_am[4u * ci + 1u];
                        const uint32_t k = f32_key(b);
                        if (ci == 0u || k > g_key || (k == g_key && v < g_vid)) {
                            g_key = k;
                            g_bits = b;
                            g_vid = v;
                        }
                    }
                    if (full_prof) {
                        const uint64_t t_now = dmk_now();
                        prof_cyc[7] += static_cast<uint32_t>(t_now - t_prof);
                        t_prof = t_now;
                    }
                }

                // 3. Build Publish (64 B + head_cyc in 128 B page) -> write to IO's OFF_d2h_stage (+ optional d2h_dram_base)
                volatile uint32_t tt_l1_ptr* pz = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(pub_buf);
                for (uint32_t w = 0; w < 32u; ++w) pz[w] = 0u;
                volatile mk41::Publish tt_l1_ptr* pub = reinterpret_cast<volatile mk41::Publish tt_l1_ptr*>(pub_buf);
                pub->magic = mk41::MAGIC_Publish;
                pub->seq = tb->seq ? tb->seq : (tok_it + 1u);
                pub->token = g_vid;
                pub->pos = tb->pos;
                union { uint32_t u; float f; } tl = {g_bits};
                pub->top_logit = tl.f;
                pub->mode = tb->mode;
                const uint64_t dt_cyc = dmk_now() - t_tok0;
                pub->t_lo = static_cast<uint32_t>(dt_cyc & 0xFFFFFFFFull);
                pub->t_hi = static_cast<uint32_t>(dt_cyc >> 32);
                pub->n_req = tok_nreq;
                for (uint32_t k = 0; k < 7u; ++k) pub->stats[k] = prof_cyc[k];
                pz[16] = prof_cyc[7];

                if (hdr->d2h_dram_base) {
                    dram_write(0u, hdr->d2h_dram_base + (tok_it & 63u) * 128u, pub_buf, 128u);
                }
                write_partial_inc(io_xy, c.arena + mk41::io::OFF_d2h_stage, pub_buf, 128u, 0u, 0u);
                continue;
            }

            if (full_prof) {
                if (L == 0u) {
                    if (!wait_mslot(c, MSLOT_ACT_ATTN, ep_of(tok_it, 0u, 0u), 0x8Au)) { ok = false; break; }
                    const uint64_t t_now = dmk_now();
                    prof_cyc[0] += static_cast<uint32_t>(t_now - t_prof);
                    t_prof = t_now;
                } else {
                    if (!wait_mslot(c, MSLOT_H_BCAST, ep_of(tok_it, l_idx - 1u, 1u), 0x8Bu)) { ok = false; break; }
                    uint64_t t_now = dmk_now();
                    prof_cyc[5] += static_cast<uint32_t>(t_now - t_prof);
                    t_prof = t_now;
                    if (!wait_mslot(c, MSLOT_ACT_ATTN, ep_of(tok_it, l_idx, 0u), 0x8Cu)) { ok = false; break; }
                    t_now = dmk_now();
                    prof_cyc[6] += static_cast<uint32_t>(t_now - t_prof);
                    t_prof = t_now;
                }
            }

            const uint32_t bias_cache_base =
                c.arena + ((tb->flags & TOK_FLAG_IMAGE) ? s_ext::OFF_BIAS_VL_CACHE : s_ext::OFF_BIAS_CACHE);
            const uint32_t cur_bias_l1 = bias_cache_base + L * 1536u;
            const uint32_t pf_max_cur = tok_pf_max(tb);
            const uint32_t pf_scan_cur = tok_pf_scan(tb);
            const uint32_t pf_margin_cur = tok_pf_margin_milli(tb);
            const bool pf_cancel_cur = tok_pf_cancel(tb);
            const bool has_pred_gate = (pf_max_cur > 0u);
            bool pred_issued = false;

            // ---- 1. CSA top-512 selection / reuse broadcast (MSLOT_S_IDX) ----
            if (is_csa_layer(L)) {
                const uint32_t n_c = comp_entries_at(L, tb->pos);
                volatile uint32_t tt_l1_ptr* top_dst =
                    reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + OFF_TOP512_BCAST);
                if (is_idx_src(L)) {
                    uint32_t mcast_src = c.arena + OFF_TOP512_BCAST;
                    const bool do_big_merge = (n_c > 512u);
                    if (!do_big_merge) {
                        for (uint32_t i = 0; i < 512u; ++i) {
                            top_dst[i] = (i < n_c) ? i : 0xFFFFFFFFu;
                        }
                    } else {
                        if (has_pred_gate) {
                            if (!issue_pred_prefetch_layer(c, L, tb->pos, nch, io_xy, pf_scan_cur, pf_max_cur,
                                                           pf_margin_cur, cur_bias_l1, pred_cseq, wo_seq, req_wr,
                                                           tok_nreq, pfq, cur_pf_slots, &tok_pf_n[pf_ep], rdy_busy)) {
                                ok = false;
                                break;
                            }
                            pred_issued = true;
                        }
                        const uint32_t sem_addr =
                            reinterpret_cast<uint32_t>(&c.cnt[CNT_AUX_RING0 + (top512_seq & 3u)]);
                        if (!wait_epoch(c, sem_addr, c_ring_target(c, top512_seq), 0x83u)) {
                            volatile uint32_t tt_l1_ptr* d = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.diag);
                            d[4] = (tok_it << 16) | L;
                            d[5] = tb->pos;
                            ok = false;
                            break;
                        }
                        const uint32_t land_off = S_TOP512_RING_BASE + (top512_seq & 3u) * S_TOP512_RING_STRIDE;
                        s_role::merge_top512(c, nch, 512u, 512u, land_off);
                        ++top512_seq;
                        mcast_src = c.arena + mk41::s::OFF_merge_out;
                    }
                    has_cached_idx = true;
                    mcast_all_mk(c, mcast_src, c.arena + OFF_TOP512_BCAST, 2048u, MSLOT_S_IDX,
                                 ep_of(tok_it, l_idx, 0u));
                    if (do_big_merge) {
                        if (ldt->cand_addr && l_end < 40u) {
                            dram_write(0u, ldt->cand_addr, mcast_src, 2048u);
                        }
                        if (active_cand_src(L, n_c, tb->kv_cand_blocks_addr)) {
                            const uint32_t csem_addr =
                                reinterpret_cast<uint32_t>(&c.cnt[CNT_AUX_RING0 + (top512_seq & 3u)]);
                            if (!wait_epoch(c, csem_addr, c_ring_target(c, top512_seq), 0x87u)) { ok = false; break; }
                            const uint32_t cland_off = S_CAND_BIG_RING_BASE + (s_cand_seq & 1u) * S_CAND_BIG_RING_STRIDE;
                            ++s_cand_seq;
                            ++top512_seq;
                            const uint32_t wr_bytes = s_role::merge_cand_blocks_2048(c, n_c, cland_off);
                            dram_write(0u, tb->kv_cand_blocks_addr, c.arena + S_CAND_BITS_OFF, wr_bytes);
                        }
                    }
                } else {
                    if (!has_cached_idx) {
                        if (n_c <= 512u) {
                            for (uint32_t i = 0; i < 512u; ++i) {
                                top_dst[i] = (i < n_c) ? i : 0xFFFFFFFFu;
                            }
                        } else if (ldt->cand_addr) {
                            dram_read(0u, ldt->cand_addr, c.arena + OFF_TOP512_BCAST, 2048u);
                        }
                        has_cached_idx = true;
                        mcast_all_mk(c, c.arena + OFF_TOP512_BCAST, c.arena + OFF_TOP512_BCAST, 2048u, MSLOT_S_IDX,
                                     ep_of(tok_it, l_idx, 0u));
                    } else {
                        mcast_all_mk(c, c.arena + OFF_TOP512_BCAST, c.arena + OFF_TOP512_BCAST, 0u, MSLOT_S_IDX,
                                     ep_of(tok_it, l_idx, 0u));
                    }
                }
            }

            // ---- 2. Router 384-expert score + top-6 ascending + renorm + Request/Ready + same-layer pred_gate(L) ----
            if (has_pred_gate && !pred_issued) {
                if (!issue_pred_prefetch_layer(c, L, tb->pos, nch, io_xy, pf_scan_cur, pf_max_cur,
                                               pf_margin_cur, cur_bias_l1, pred_cseq, wo_seq, req_wr, tok_nreq,
                                               pfq, cur_pf_slots, &tok_pf_n[pf_ep], rdy_busy)) {
                    ok = false;
                    break;
                }
            }

            if (full_prof) {
                if (!wait_mslot(c, MSLOT_WO_IN, ep_of(tok_it, l_idx, 0u), 0x8Du)) { ok = false; break; }
                uint64_t t_now = dmk_now();
                prof_cyc[1] += static_cast<uint32_t>(t_now - t_prof);
                t_prof = t_now;
                if (!wait_mslot(c, MSLOT_ACT_FFN, ep_of(tok_it, l_idx, 0u), 0x8Eu)) { ok = false; break; }
                t_now = dmk_now();
                prof_cyc[2] += static_cast<uint32_t>(t_now - t_prof);
                t_prof = t_now;
            }

            if (!wait_c_ring(c, router_cseq, 0x84u)) { ok = false; break; }
            const uint32_t r_land = c.arena + S_ROUTER_RING_BASE + (router_cseq & 3u) * S_ROUTER_RING_STRIDE;
            ++router_cseq;

            const LocalCBInterface& ro_cbi = get_local_cb_interface(mk41::s::CB_router_out);
            const uint32_t cb_ro_beg = ro_cbi.fifo_limit - ro_cbi.fifo_size;
            const uint32_t cb_ro_end = ro_cbi.fifo_limit;
            const uint32_t rtr_rd = run_router_score_384(c, reinterpret_cast<const uint32_t*>(r_land), nch, cur_bias_l1);

            uint16_t picks[6];
            s_role::select_and_stage_renorm_dense(c, rtr_rd, picks);
            cb_pop_front(s_ext::CB_RTR_OUT32, 2u);
            push_ctrl_op(OP_ROUTER_RENORM, 6u, 0u, 0u, 0u);
            uint32_t w_bits[6];
            cb_wait_front(mk41::s::CB_router_out, 6u);
            invalidate_l1_cache();
            {
                uint32_t rd_ptr = get_read_ptr(mk41::s::CB_router_out);
                for (uint32_t k = 0; k < 6u; ++k) {
                    w_bits[k] = *reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(rd_ptr);
                    rd_ptr += 128u;
                    if (rd_ptr == cb_ro_end) rd_ptr = cb_ro_beg;
                }
            }
            cb_pop_front_wrap(mk41::s::CB_router_out, 6u);

            bool any_loading_wo = false;
            const uint32_t n_ent = s_role::build_work_orders(
                c, L, tb->pos, ++wo_seq, picks, w_bits, pfq, pf_cancel_cur,
                nullptr, 0u, 0u, cur_pf_slots, &tok_pf_n[pf_ep], rdy_busy, &any_loading_wo);
            if (n_ent && (c.flags & FLAG_HAS_SOCKET) && (c.flags & FLAG_PRIMARY_IO)) {
                if (!s_role::post_request(c, io_xy, c.arena + mk41::io::OFF_req_ring,
                                          c.arena + mk41::io::OFF_req_ctl, req_wr++)) {
                    ok = false;
                    break;
                }
                tok_nreq += 1u;
            }
            if (full_prof) {
                const uint64_t t_now = dmk_now();
                prof_cyc[3] += static_cast<uint32_t>(t_now - t_prof);
                t_prof = t_now;
            }

            const volatile mk41::WorkOrderBlock tt_l1_ptr* wo =
                reinterpret_cast<const volatile mk41::WorkOrderBlock tt_l1_ptr*>(c.arena + mk41::s::OFF_wo_bcast);
            const uint32_t want_mask = (1u << wo->n) - 1u;
            const uint64_t t_wait = dmk_now();
            uint32_t got_mask = 0u;
            for (;;) {
                got_mask = s_role::poll_ready(c, (c.flags & FLAG_HAS_SOCKET) ? c.ready_base : 0u, wo);
                if (got_mask == want_mask) break;
                if (dmk_now() - t_wait > c.deadman) {
                    volatile uint32_t tt_l1_ptr* d = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.diag);
                    d[0] = 0xDEAD0085u;
                    d[1] = L;
                    d[2] = want_mask;
                    d[3] = got_mask;
                    c.cnt[CNT_DEADMAN] = c.cnt[CNT_DEADMAN] + 1u;
                    ok = false;
                    break;
                }
            }
            if (!ok) break;

            mcast_all_mk(c, c.arena + mk41::s::OFF_wo_bcast, c.arena + mk41::s::OFF_wo_bcast, 128u, MSLOT_WO_BCAST,
                         ep_of(tok_it, l_idx, 0u));
            if (full_prof) {
                const uint64_t t_now = dmk_now();
                prof_cyc[4] += static_cast<uint32_t>(t_now - t_prof);
                t_prof = t_now;
            }
        }
        if (!ok) break;

        // Signal IO BRISC that this token's Requests (and Publish if l_end > 40) are complete!
        write_partial_inc(io_xy, 0u, 0u, 0u, c.arena + mk41::io::OFF_counters + CNT_C_DONE * 4u, 1u);
        ++tok_it;
    }

    push_stop();
    c.cnt[CNT_PROG_BR] = DONE_MAGIC;
}

__attribute__((noinline)) inline void run_ncrisc(DmCtx& c) {
    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    uint32_t tok_it = 0u;
    while (loop.next()) {
        if (!wait_tok_start(c, tok_it, 0x86u)) break;
        if (tok_bcast(c)->flags & TOK_FLAG_STOP) break;
        ++tok_it;
    }
    c.cnt[CNT_PROG_NC] = DONE_MAGIC;
}

}  // namespace role_s

// =====================================================================================================================
// Role M
// =====================================================================================================================
namespace role_m {

using namespace dmk::prod;

__attribute__((noinline)) inline void run_brisc(DmCtx& c) {
    const volatile DmkPlanHdr tt_l1_ptr* hdr = plan_hdr(c);
    const uint32_t l_start = hdr->layer_start;
    const uint32_t l_end = l_start + hdr->layer_count;

    // Pre-zero CB_SK_IN (6 x 4096 B = 24,576 B) once at startup so only face word 0 (4 * 6 = 24 words) is written per sublayer!
    {
        volatile uint32_t tt_l1_ptr* z = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + m_ext::OFF_SK_IN);
        for (uint32_t i = 0; i < (24576u >> 2); ++i) z[i] = 0u;
    }

    bool hc_cached = false;
    uint32_t m_cseq = 0u, m_rstd_seq = 0u, mcoef_seq = 0u;
    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    uint32_t tok_it = 0u;
    while (loop.next()) {
        if (!wait_tok_start(c, tok_it, 0x90u)) break;
        if (tok_bcast(c)->flags & TOK_FLAG_STOP) break;
        const uint32_t nch = n_ring_chips(c);
        if (!hc_cached) {
            for (uint32_t LL = l_start; LL < l_end; ++LL) {
                if (is_head_layer(LL)) continue;
                const volatile mk41::LayerDesc tt_l1_ptr* ldt_init = stage_ldt_row(c, LL, mk41::m::OFF_ldt_rows);
                dram_read(0u, ldt_init->small_off + SLAB_HC_ATTN_PARAMS,
                          c.arena + m_ext::OFF_HC_CACHE + LL * 256u, 256u);
            }
            invalidate_l1_cache();
            hc_cached = true;
        }

        bool ok = true;
        for (uint32_t L = l_start; L < l_end; ++L) {
            if (is_head_layer(L)) {
                continue;
            }

            for (uint32_t sub = 0; sub < 2u; ++sub) {
                {
                    const volatile uint32_t tt_l1_ptr* hc_src = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(
                        c.arena + m_ext::OFF_HC_CACHE + L * 256u + sub * 128u);
                    volatile uint32_t tt_l1_ptr* hc_dst = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(
                        c.arena + mk41::m::OFF_hc_params);
                    for (uint32_t w = 0; w < 32u; ++w) hc_dst[w] = hc_src[w];
                    fence_l1_stores(c.arena + mk41::m::OFF_hc_params + 124u);
                }

                // Wait for R0's rstd_x (CNT_R0_BAR) and A1's 8-chip hc_*_fn AG (CNT_C_RING0)
                if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_R0_BAR]), m_rstd_seq + 1u, 0x91u)) {
                    ok = false; break;
                }
                const uint32_t rstd_x = *reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(
                    c.arena + M_STAGE_TMP + (m_rstd_seq & 3u) * 16u);
                ++m_rstd_seq;

                if (!wait_c_ring(c, m_cseq, 0x92u)) { ok = false; break; }
                const uint32_t mix_land = c.arena + M_MIX_RING_BASE + (m_cseq & 3u) * M_MIX_RING_STRIDE;
                ++m_cseq;

                // Sum nch [1x32] fp32 partial tiles in chip order 0..nch-1 on TRISC via CB_mix_land_cb -> CB_mix_out!
                for (uint32_t ci = 0; ci < nch; ++ci) {
                    cb_reserve_back(mk41::m::CB_mix_land_cb, 1u);
                    const volatile uint32_t tt_l1_ptr* s =
                        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(mix_land + ci * 128u);
                    volatile uint32_t tt_l1_ptr* d =
                        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(mk41::m::CB_mix_land_cb));
                    for (uint32_t w = 0; w < 32u; ++w) d[w] = s[w];
                    cb_push_back(mk41::m::CB_mix_land_cb, 1u);
                }
                push_ctrl_op(OP_REDUCE_PARTS, 1u, nch, 0u, 0u);
                cb_wait_front(mk41::m::CB_mix_out, 1u);
                const volatile uint32_t tt_l1_ptr* m_sum =
                    reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_read_ptr(mk41::m::CB_mix_out));

                // Stage 6 quad-plane 32x32 fp32 tiles into m_ext::CB_SK_IN (lane 0 of face f = word f*256)
                cb_reserve_back(m_ext::CB_SK_IN, 6u);
                {
                    volatile uint32_t tt_l1_ptr* sk_in =
                        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(m_ext::CB_SK_IN));
                    for (uint32_t t = 0; t < 6u; ++t) {
                        for (uint32_t f = 0; f < 4u; ++f) {
                            sk_in[t * 1024u + f * 256u] = m_sum[t * 4u + f];
                        }
                    }
                }
                cb_push_back(m_ext::CB_SK_IN, 6u);
                cb_pop_front(mk41::m::CB_mix_out, 1u);

                // Run 20-iter Sinkhorn on Dst[0..5] and unpack [pre[4], post[4], comb[16]] (96 B) -> MSLOT_MCOEF
                push_ctrl_op(OP_SINKHORN, 20u, rstd_x, 0u, 0u);
                cb_wait_front(m_ext::CB_SK_OUT, 6u);
                {
                    const volatile uint32_t tt_l1_ptr* sk_out =
                        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_read_ptr(m_ext::CB_SK_OUT));
                    volatile uint32_t tt_l1_ptr* cf =
                        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + mk41::m::OFF_coef_out);
                    for (uint32_t t = 0; t < 6u; ++t) {
                        for (uint32_t f = 0; f < 4u; ++f) {
                            cf[t * 4u + f] = sk_out[t * 1024u + f * 256u];
                        }
                    }
                }
                cb_pop_front(m_ext::CB_SK_OUT, 6u);

                ++mcoef_seq;
                mcast_r_cluster(c, c.arena + mk41::m::OFF_coef_out, c.arena + mk41::r::OFF_r_coef, 96u,
                                MSLOT_MCOEF, mcoef_seq);
            }
            if (!ok) break;
        }
        if (!ok) break;
        ++tok_it;
    }

    push_stop();
    c.cnt[CNT_PROG_BR] = DONE_MAGIC;
}

__attribute__((noinline)) inline void run_ncrisc(DmCtx& c) {
    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    uint32_t tok_it = 0u;
    while (loop.next()) {
        if (!wait_tok_start(c, tok_it, 0x93u)) break;
        if (tok_bcast(c)->flags & TOK_FLAG_STOP) break;
        ++tok_it;
    }
    c.cnt[CNT_PROG_NC] = DONE_MAGIC;
}

}  // namespace role_m

// =====================================================================================================================
// Role C
// =====================================================================================================================
#if MK_ROLE_ID == 6
namespace role_c {

using namespace dmk::prod;

#if defined(COMPILE_FOR_BRISC)
__attribute__((noinline)) inline uint32_t expected_token_ccmds(
    const DmCtx& c, uint32_t l_start, uint32_t l_end, const volatile TokBcast tt_l1_ptr* tb) {
    if (tb->flags & TOK_FLAG_STOP) return 0u;
    uint32_t want = 0u;
    if (!((tb->flags & TOK_FLAG_SEEDED_X) || l_start > 0u)) {
        want += 1u;  // R0 embed AG
    }
    for (uint32_t L = l_start; L < l_end; ++L) {
        if (is_head_layer(L)) {
            if (!(tb->flags & TOK_FLAG_SKIP_HEAD)) {
                want += 1u;  // S global argmax AG
            }
        } else {
            want += 14u;  // P3(1) + hc_attn(1) + wo_b(5) + ffn.gate(1) + hc_ffn(1) + w2(5)
            if (tok_pf_max(tb) > 0u) {
                want += 1u;  // SP0 same-layer pred_gate(L) AG
            }
            if (is_engram_layer(L) && !(tb->flags & TOK_FLAG_IMAGE)) {
                want += 1u;  // A0 engram.wkv AG
            }
            if (is_idx_src(L) && comp_entries_at(L, tb->pos) > 512u) {
                const uint32_t n_c = comp_entries_at(L, tb->pos);
                want += 2u;  // Q idx.wq_b AG + W0 local_topk AG
                if (active_cand_src(L, n_c, tb->kv_cand_blocks_addr)) {
                    want += 1u;  // W0 local candidate block keys AG
                }
            }
        }
    }
    return want;
}

__attribute__((noinline)) inline void run_brisc(DmCtx& c, c_role::Fabric& f) {
    const volatile DmkPlanHdr tt_l1_ptr* hdr = plan_hdr(c);
    const uint32_t l_start = hdr->layer_start;
    const uint32_t l_end = l_start + hdr->layer_count;
    volatile uint32_t tt_l1_ptr* rd = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + mk41::c::OFF_cmd_rd);
    const bool relay_io = (c.flags & FLAG_PERSISTENT) && (c.flags & FLAG_PRIMARY_IO) && (c.flags & FLAG_HAS_FABRIC);

    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    uint32_t tok_it = 0u;
    while (loop.next()) {
        uint32_t got = 0u;
        // On primary IO chip in persistent mode, drain IO's TokenRecord relay while/before MSLOT_TOK fires
        if (relay_io) {
            const uint64_t idle_lim = idle_deadman_cycles(c);
            const uint64_t t0 = dmk_now();
            while (got < 1u) {
                got += c_role::drain_ring(c, f, rd);
                if (got < 1u && dmk_now() - t0 > idle_lim) break;
            }
        }
        if (!wait_tok_start(c, tok_it, 0xA0u)) break;
        const volatile TokBcast tt_l1_ptr* tb = tok_bcast(c);

        const uint32_t want = expected_token_ccmds(c, l_start, l_end, tb) + (relay_io ? 1u : 0u);
        const uint64_t t0 = dmk_now();
        bool ok = true;
        while (got < want) {
            got += c_role::drain_ring(c, f, rd);
            if (got < want && dmk_now() - t0 > c.deadman) {
                volatile uint32_t tt_l1_ptr* d = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.diag);
                d[0] = 0xDEAD00A1u;
                d[1] = tok_it;
                d[2] = want;
                d[3] = got;
                c.cnt[CNT_DEADMAN] = c.cnt[CNT_DEADMAN] + 1u;
                ok = false;
                break;
            }
        }
        if (!ok) break;

        // End-of-token 8-chip ring barrier so all remote fabric packets land before tear-down or next token!
        const uint32_t bar_sem = reinterpret_cast<uint32_t>(&c.cnt[CNT_AUX_RING0 + (tok_it & 3u)]);
        const uint32_t bar_target = ((tok_it >> 2) + 1u) * 8u;
        if (!c_role::ring_barrier(c, f, c.map->c_xy, bar_sem, bar_target, c.arena + mk41::c::OFF_pkt_hdr + 128u, 0xA2u)) {
            break;
        }
        if (tb->flags & TOK_FLAG_STOP) break;
        write_partial_inc(c.map->io_xy, 0u, 0u, 0u,
                          c.arena + mk41::io::OFF_counters + CNT_AUX_RING0 * 4u, 1u);
        ++tok_it;
    }
    c.cnt[CNT_PROG_BR] = DONE_MAGIC;
}
#elif defined(COMPILE_FOR_NCRISC)
__attribute__((noinline)) inline void run_ncrisc(DmCtx& c) {
    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    uint32_t tok_it = 0u;
    while (loop.next()) {
        if (!wait_tok_start(c, tok_it, 0xA3u)) break;
        if (tok_bcast(c)->flags & TOK_FLAG_STOP) break;
        ++tok_it;
    }
    c.cnt[CNT_PROG_NC] = DONE_MAGIC;
}
#endif

}  // namespace role_c
#endif

// =====================================================================================================================
// Role IO
// =====================================================================================================================
#if MK_ROLE_ID == 7 && !defined(COMPILE_FOR_TRISC)
namespace role_io {

using namespace dmk::prod;

#if defined(COMPILE_FOR_BRISC)
__attribute__((noinline)) inline void run_brisc(DmCtx& c, SocketSenderInterface& s, bool sock) {
    const volatile DmkPlanHdr tt_l1_ptr* hdr = plan_hdr(c);
    const uint32_t l_end = hdr->layer_start + hdr->layer_count;
    const volatile uint32_t tt_l1_ptr* req_ctl =
        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.arena + mk41::io::OFF_req_ctl);
    const uint64_t s_mir_noc =
        get_noc_addr(c.map->s_xy & 0xFFu, (c.map->s_xy >> 8) & 0xFFu, c.arena + mk41::s::OFF_io_rd_mirror);
    uint32_t req_rd = 0u;

    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    uint32_t tok_it = 0u;
    while (loop.next()) {
        const uint64_t idle_lim = idle_deadman_cycles(c);
        uint64_t t0 = dmk_now();
        bool tok_started = false;
        bool ok = true;
        // Forward S's Request records in real time until S signals token end via CNT_C_DONE >= tok_it + 1
        for (;;) {
            invalidate_l1_cache();
            if (!tok_started &&
                static_cast<int32_t>(*reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.arena + MSLOT_TOK) -
                                     ep_of(tok_it, 0u, 0u)) >= 0) {
                tok_started = true;
                t0 = dmk_now();
            }
            while (static_cast<int32_t>(req_ctl[0] - req_rd) > 0) {
                if (sock) {
                    if (!io_role::d2h_push(c, s, c.arena + mk41::io::OFF_req_ring + (req_rd & 15u) * 128u, 1u)) {
                        ok = false; break;
                    }
                }
                ++req_rd;
                noc_semaphore_inc(s_mir_noc, 1u);
            }
            if (!ok) break;
            if (static_cast<int32_t>(c.cnt[CNT_C_DONE] - (tok_it + 1u)) >= 0) {
                const bool is_stop =
                    (*reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.arena + MSLOT_TOK) == ep_of(tok_it, 0u, 0u)) &&
                    ((tok_bcast(c)->flags & TOK_FLAG_STOP) != 0u);
                if (is_stop || static_cast<int32_t>(c.cnt[CNT_AUX_RING0] - (tok_it + 1u) * 6u) >= 0) {
                    // Drain any final Request written right before CNT_C_DONE
                    invalidate_l1_cache();
                    while (static_cast<int32_t>(req_ctl[0] - req_rd) > 0) {
                        if (sock) {
                            if (!io_role::d2h_push(c, s, c.arena + mk41::io::OFF_req_ring + (req_rd & 15u) * 128u, 1u)) {
                                ok = false; break;
                            }
                        }
                        ++req_rd;
                        noc_semaphore_inc(s_mir_noc, 1u);
                    }
                    break;
                }
            }
            if ((*reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.arena + MSLOT_TOK) == ep_of(tok_it, 0u, 0u)) &&
                (tok_bcast(c)->flags & TOK_FLAG_STOP)) {
                break;
            }
            const uint64_t cur_lim = tok_started ? (c.deadman + (c.deadman >> 2)) : idle_lim;
            if (dmk_now() - t0 > cur_lim) {
                volatile uint32_t tt_l1_ptr* d = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.diag);
                d[0] = 0xDEAD00B0u;
                d[1] = tok_it + 1u;
                d[2] = c.cnt[CNT_C_DONE];
                c.cnt[CNT_DEADMAN] = c.cnt[CNT_DEADMAN] + 1u;
                if (sock) {
                    volatile uint32_t tt_l1_ptr* err_pg =
                        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + mk41::io::OFF_d2h_stage);
                    err_pg[0] = 0xDEAD00B0u;
                    err_pg[1] = tok_it + 1u;
                    err_pg[2] = c.cnt[CNT_C_DONE];
                    err_pg[3] = c.cnt[CNT_AUX_RING0];
                    io_role::d2h_push(c, s, c.arena + mk41::io::OFF_d2h_stage, 1u);
                }
                ok = false;
                break;
            }
        }
        if (!ok) break;
        if (tok_bcast(c)->flags & TOK_FLAG_STOP) break;

        if (l_end > 40u && sock) {
            if (!io_role::d2h_push(c, s, c.arena + mk41::io::OFF_d2h_stage, 1u)) break;
        }
        ++tok_it;
    }
    c.cnt[CNT_PROG_BR] = DONE_MAGIC;
}
#else  // NCRISC
__attribute__((noinline)) inline void run_ncrisc(DmCtx& c) {
    const volatile DmkPlanHdr tt_l1_ptr* hdr = plan_hdr(c);
    const uint32_t l_start = hdr->layer_start;
    const uint32_t l_end = l_start + hdr->layer_count;
    const uint32_t crc_tab = c.arena + mk41::io::OFF_d2h_stage + 8192u;
    io_role::crc32_table(crc_tab);

    uint32_t last_seq = 0u, io_eg_bar_seq = 0u;
    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    uint32_t tok_it = 0u;
    while (loop.next()) {
        const uint32_t rec_work = c.arena + mk41::io::OFF_rec_work;
        if (c.flags & FLAG_PERSISTENT) {
            const uint64_t idle_lim = idle_deadman_cycles(c);
            const uint64_t t0 = dmk_now();
            uint32_t st = 0u;
            while ((st = io_role::intake(c, last_seq, crc_tab)) == 0u) {
                if (dmk_now() - t0 > idle_lim) break;
            }
            if (!st) {
                volatile uint32_t tt_l1_ptr* d = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.diag);
                d[0] = 0xDEAD00B1u;
                d[1] = last_seq;
                c.cnt[CNT_DEADMAN] = c.cnt[CNT_DEADMAN] + 1u;
                break;
            }
            volatile uint32_t tt_l1_ptr* db =
                reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + mk41::io::OFF_doorbells);
            last_seq = db[0];
            if (c.flags & FLAG_PRIMARY_IO) {
                io_role::bcast_record_all_chips(c, last_seq);
            }
        } else if (hdr->tok_in_dram_base) {
            dram_read(0u, hdr->tok_in_dram_base + tok_it * sizeof(mk41::TokenRecord), rec_work,
                      sizeof(mk41::TokenRecord));
        }

        // Ensure previous token's R0..R4 + Role C have 100% completed on this chip before touching OFF_TOK_BCAST / OFF_ROPE_BCAST!
        if (tok_it > 0u) {
            if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_AUX_RING0]), tok_it * 6u, 0xB3u)) break;
        }

        const volatile mk41::TokenRecord tt_l1_ptr* tr =
            reinterpret_cast<const volatile mk41::TokenRecord tt_l1_ptr*>(rec_work);
        volatile TokBcast tt_l1_ptr* tb = reinterpret_cast<volatile TokBcast tt_l1_ptr*>(c.arena + OFF_TOK_BCAST);

        // Populate TokBcast + OFF_ROPE_BCAST from TokenRecord when magic != 0 (otherwise preserve host-seeded TokBcast!)
        if (tr->hdr.magic != 0u) {
            const volatile uint32_t tt_l1_ptr* meta =
                reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(rec_work + offsetof(mk41::TokenRecord, rope));
            tb->seq = tr->hdr.seq;
            tb->mode = tr->hdr.mode;
            tb->pos = tr->hdr.pos;
            tb->tok = tr->hdr.host_token;
            tb->flags = tr->hdr.flags;
            union { float f; uint32_t u; } tbits;
            tbits.f = tr->hdr.temperature;
            tb->temperature_bits = tbits.u;
            tb->embed_base = meta[io_role::TR_META_EMBED_BASE];
            tb->mx_slot_stride = meta[io_role::TR_META_MX_SLOT_STRIDE];
            tb->n_mx_slots = meta[io_role::TR_META_N_MX_SLOTS];
            tb->is_io_chip = (c.flags & FLAG_PRIMARY_IO) ? 1u : 0u;
            tb->logits_dram_base = meta[io_role::TR_META_LOGITS_DRAM];
            tb->kv_cand_blocks_addr = c.kv_base + KV_CAND_BLOCKS_OFF;
            tb->max_seq = meta[io_role::TR_META_MAX_SEQ] ? meta[io_role::TR_META_MAX_SEQ] : 8192u;
            tb->pf_cfg = meta[io_role::TR_META_PF_CFG];

            if (hdr->rope_dram_base && tr->hdr.n_rope_pos == 0u) {
                dram_read(0u, hdr->rope_dram_base + tb->pos * ROPE_POS_STRIDE, c.arena + OFF_ROPE_BCAST, 768u);
            } else {
                volatile uint32_t tt_l1_ptr* rp =
                    reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + OFF_ROPE_BCAST);
                for (uint32_t w = 0; w < 192u; ++w) rp[w] = meta[w];
            }
        } else if (hdr->rope_dram_base) {
            dram_read(0u, hdr->rope_dram_base + tb->pos * ROPE_POS_STRIDE, c.arena + OFF_ROPE_BCAST, 768u);
        }

        // Multicast OFF_ROPE_BCAST (768 B) + OFF_TOK_BCAST (64 B) + MSLOT_TOK to all 63 MK cores!
        mcast_rect_data(c, c.arena + OFF_ROPE_BCAST, c.arena + OFF_ROPE_BCAST, 768u,
                        RECT_MK0_X0, RECT_MK0_Y0, RECT_MK0_X1, RECT_MK0_Y1);
        mcast_rect_data(c, c.arena + OFF_ROPE_BCAST, c.arena + OFF_ROPE_BCAST, 768u,
                        RECT_MK1_X0, RECT_MK1_Y0, RECT_MK1_X1, RECT_MK1_Y1);
        mcast_all_mk(c, c.arena + OFF_TOK_BCAST, c.arena + OFF_TOK_BCAST, sizeof(TokBcast), MSLOT_TOK,
                     ep_of(tok_it, 0u, 0u));
        if (tb->flags & TOK_FLAG_STOP) break;

        // Engram E4M3xE8M0 dequant + MSLOT_ENGRAM on L1 / L14
        bool ok = true;
        for (uint32_t L = l_start; L < l_end; ++L) {
            if (!is_engram_layer(L) || (tb->flags & TOK_FLAG_IMAGE)) {
                continue;
            }
            if (L > l_start) {
                ++io_eg_bar_seq;
                if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_R0_BAR]), io_eg_bar_seq, 0xB2u)) {
                    ok = false; break;
                }
            }
            const uint32_t eg_slot = (L == 14u) ? 1u : 0u;
            if (hdr->engram_dram_base && tr->hdr.n_engram_rows == 0u) {
                dram_read(0u, hdr->engram_dram_base + eg_slot * 6336u,
                          rec_work + offsetof(mk41::TokenRecord, engram) + eg_slot * 6336u, 6336u);
            }
            io_role::dequant_engram_slot(rec_work, eg_slot, c.arena + mk41::io::OFF_engram_out);
            mcast_all_mk(c, c.arena + mk41::io::OFF_engram_out, c.arena + mk41::w::OFF_act_in, 12288u, MSLOT_ENGRAM,
                         ep_of(tok_it, L - l_start, 0u));
        }
        if (!ok) break;
        ++tok_it;
    }
    c.cnt[CNT_PROG_NC] = DONE_MAGIC;
}
#endif

}  // namespace role_io
#endif

// =====================================================================================================================
// Role SPARE (9 MX worker cores)
// =====================================================================================================================
namespace role_spare {

using namespace dmk::prod;

FORCE_INLINE const volatile MxWorkerHdr tt_l1_ptr* mx_hdr_sp(const DmCtx& c, const volatile DmkPlanHdr tt_l1_ptr* hdr) {
    return reinterpret_cast<const volatile MxWorkerHdr tt_l1_ptr*>(c.list + hdr->mx_plan_off);
}

__attribute__((noinline)) inline void run_brisc(DmCtx& c) {
    const volatile DmkPlanHdr tt_l1_ptr* hdr = plan_hdr(c);
    const volatile MxWorkerHdr tt_l1_ptr* mh = mx_hdr_sp(c, hdr);
    const uint32_t l_start = hdr->layer_start;
    const uint32_t l_end = l_start + hdr->layer_count;

    cb_reserve_back(mk41::spare::CB_act_in, 256u);
    cb_push_back(mk41::spare::CB_act_in, 256u);
    cb_reserve_back(mk41::spare::CB_cb_h, 63u);
    cb_push_back(mk41::spare::CB_cb_h, 63u);

    uint32_t body_idx = 0u, sp_pred_seq = 0u;
    if (c.index == 0u) {
        c.cnt[CNT_RED_RING0] = 0u;
        c.cnt[CNT_RED_RING0 + 1u] = 0u;
        dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(const_cast<uint32_t*>(&c.cnt[CNT_RED_RING0 + 1u])));
    }
    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    uint32_t tok_it = 0u;
    while (loop.next()) {
        if (!wait_tok_start(c, tok_it, 0xC0u)) break;
        const volatile TokBcast tt_l1_ptr* tb = tok_bcast(c);
        if (tb->flags & TOK_FLAG_STOP) break;
        const bool do_pred = (c.index == 0u) && (tok_pf_max(tb) > 0u);
        bool ok = true;
        for (uint32_t L = l_start; L < l_end; ++L) {
            if (is_head_layer(L)) continue;
            const uint32_t l_idx = L - l_start;
            if (do_pred) {
                const uint32_t rslot = sp_pred_seq & 1u;
                const uint32_t want_red = ((sp_pred_seq >> 1) + 1u) * 48u;
                if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_RED_RING0 + rslot]), want_red, 0xC2u)) {
                    ok = false; break;
                }
                cb_reserve_back(spare_ext::CB_PRED_LAND, 48u);
                cb_push_back(spare_ext::CB_PRED_LAND, 48u);
                push_ctrl_op(OP_REDUCE_PARTS, 2u, 24u, 1u, 0u);
                const uint32_t ag_buf = c.arena + spare_ext::OFF_PRED_STAGE + (sp_pred_seq & 3u) * 256u;
                const uint32_t ccmd_stage = c.arena + spare_ext::OFF_PRED_STAGE + 1024u;
                volatile uint32_t tt_l1_ptr* p_st = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(ag_buf);
                cb_wait_front(mk41::spare::CB_mx_acc, 1u);
                {
                    const volatile uint32_t tt_l1_ptr* p_rd0 =
                        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_read_ptr(mk41::spare::CB_mx_acc));
                    for (uint32_t w = 0; w < 32u; ++w) p_st[w] = p_rd0[w];
                }
                cb_pop_front(mk41::spare::CB_mx_acc, 1u);
                cb_wait_front(mk41::spare::CB_mx_acc, 1u);
                {
                    const volatile uint32_t tt_l1_ptr* p_rd1 =
                        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_read_ptr(mk41::spare::CB_mx_acc));
                    for (uint32_t w = 0; w < 16u; ++w) p_st[32u + w] = p_rd1[w];
                }
                cb_pop_front(mk41::spare::CB_mx_acc, 1u);
                dmk_rs8::rs8_fence_l1(ag_buf + 188u);
                const uint32_t pred_ring = c.arena + S_PRED_RING_BASE + (sp_pred_seq & 3u) * S_PRED_RING_STRIDE;
                const uint32_t pred_sem = c.arena + mk41::s::OFF_counters + (CNT_PRED_RING0 + (sp_pred_seq & 3u)) * 4u;
                mk41::CCmd pcmd = make_ag_cmd(c, ag_buf, 192u, c.map->s_xy, pred_ring, 192u, pred_sem, sp_pred_seq);
                post_ccmd(c, CPROD_A2, ccmd_stage, pcmd);
                ++sp_pred_seq;
            }
            if (!mx_worker_brisc_w13<mk41::spare::CB_mx_stage, mk41::spare::CB_mx_dec,
                                     mk41::spare::CB_mx_part, mk41::spare::CB_mx_acc>(c, mh, tok_it, l_idx)) {
                ok = false; break;
            }
            if (!mx_worker_brisc_w2<mk41::spare::CB_mx_stage, mk41::spare::CB_mx_dec,
                                    mk41::spare::CB_mx_part, mk41::spare::CB_mx_acc>(c, mh, tok_it, l_idx, body_idx)) {
                ok = false; break;
            }
            ++body_idx;
        }
        if (!ok) break;
        ++tok_it;
    }

    push_stop();
    cb_wait_front(mk41::spare::CB_cb_h, 63u);
    cb_pop_front(mk41::spare::CB_cb_h, 63u);
    cb_wait_front(mk41::spare::CB_act_in, 256u);
    cb_pop_front(mk41::spare::CB_act_in, 256u);
    c.cnt[CNT_PROG_BR] = DONE_MAGIC;
}

__attribute__((noinline)) inline void run_ncrisc(DmCtx& c) {
    const volatile DmkPlanHdr tt_l1_ptr* hdr = plan_hdr(c);
    const volatile MxWorkerHdr tt_l1_ptr* mh = mx_hdr_sp(c, hdr);
    const uint32_t l_start = hdr->layer_start;
    const uint32_t l_end = l_start + hdr->layer_count;

    init_mx_stage_exps(c.arena + mk41::spare::OFF_mx_stage);

    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    uint32_t tok_it = 0u;
    while (loop.next()) {
        if (!wait_tok_start(c, tok_it, 0xC1u)) break;
        if (tok_bcast(c)->flags & TOK_FLAG_STOP) break;
        bool ok = true;
        for (uint32_t L = l_start; L < l_end; ++L) {
            if (is_head_layer(L)) continue;
            if (!mx_worker_ncrisc_layer<mk41::spare::CB_mx_stage, spare_ext::OFF_MX_PG_BUF>(c, mh, tok_it, L - l_start)) {
                ok = false; break;
            }
        }
        if (!ok) break;
        ++tok_it;
    }
    c.cnt[CNT_PROG_NC] = DONE_MAGIC;
}

}  // namespace role_spare

}  // namespace dmk
