// mk41 DMK Role Q (1 core per chip, 54th MX worker):
//   - Receives 8-chip AllGathered P3 projections (wq_a [1280], wkv [512], comp.wkv [512], comp.wgate [512])
//   - Runs q_norm (1280), kv_norm (512), and Compressor (ratio=2 pair softmax + norm, or ratio=1 norm)
//   - Multicasts qr (OFF_q_bcast + 0, 2560 B) + unrotated latent (OFF_q_bcast + 4096, 1024 B) via MSLOT_Q_BCAST
//   - Applies forward RoPE ONLY to the LAST 64 dims (2 [1x32] tiles) of wkv, latent, idx.wk, wq_b, and idx.wq_b
//   - Writes ring_addr (pos % 128), ckv_addr, and ik_addr to local DRAM (12-bank interleaved)
//   - Tilizes q^T (16 32x32 bf16 tiles: rows = dims 32t..32t+31, cols 0..7 = heads 0..7) -> A0..A19 OFF_QT
//   - On Indexer layers with n_c > 512: AllGathers 8 chips' rotated idx.wq_b -> multicasts OFF_qidx_bcast (MSLOT_QIDX)
//   - FFN: 54th MX worker + waits for all 63 SwiGLU tiles (CNT_W_DONE) -> multicasts OFF_h_bcast (MSLOT_H_BCAST)
#pragma once
#include "dmk_prod_common.hpp"

namespace dmk::role_q {

using namespace dmk::prod;

FORCE_INLINE const volatile MxWorkerHdr tt_l1_ptr* mx_hdr_q(const DmCtx& c, const volatile DmkPlanHdr tt_l1_ptr* hdr) {
    return reinterpret_cast<const volatile MxWorkerHdr tt_l1_ptr*>(c.list + hdr->mx_plan_off);
}

// Pre-expand 4 [1x32] fp32 tiles (t=0 cos, t=0 sin, t=1 cos, t=1 sin; 512 B total) from cs_raw_l1 once per token
__attribute__((noinline)) inline void expand_rope_cs_512(uint32_t cs_raw_l1, uint32_t dst_512_l1) {
    const volatile uint32_t tt_l1_ptr* cos_tab = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(cs_raw_l1);
    const volatile uint32_t tt_l1_ptr* sin_tab = cos_tab + 32u;
    volatile uint32_t tt_l1_ptr* dst = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(dst_512_l1);
    for (uint32_t t = 0u; t < 2u; ++t) {
        volatile uint32_t tt_l1_ptr* wc = dst + (t * 2u + 0u) * 32u;
        volatile uint32_t tt_l1_ptr* ws = dst + (t * 2u + 1u) * 32u;
        for (uint32_t m = 0u; m < 16u; ++m) {
            const uint32_t cv = cos_tab[t * 16u + m];
            const uint32_t sv = sin_tab[t * 16u + m];
            wc[2u * m] = cv;
            wc[2u * m + 1u] = cv;
            ws[2u * m] = sv;
            ws[2u * m + 1u] = sv;
        }
    }
}

// Forward-RoPE ONLY the LAST 64 bf16 dims (128 B = 2 [1x32] tiles) of each of `n_heads` heads (stride `head_bytes`) in-place
__attribute__((noinline)) inline void rope_last64_inplace(
    const DmCtx& c, uint32_t buf_l1, uint32_t n_heads, uint32_t head_bytes, uint32_t cs_exp_l1) {
    const uint32_t tail_off = head_bytes - 128u;
    for (uint32_t h = 0; h < n_heads; ++h) {
        const volatile uint32_t tt_l1_ptr* src_h =
            reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(buf_l1 + h * head_bytes + tail_off);
        for (uint32_t t = 0; t < 2u; ++t) {
            cb_reserve_back(mk41::q::CB_qkv_f32, 1u);
            volatile uint32_t tt_l1_ptr* wx =
                reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(mk41::q::CB_qkv_f32));
            for (uint32_t m = 0; m < 16u; ++m) {
                const uint32_t w = src_h[t * 16u + m];
                wx[2u * m] = w << 16;
                wx[2u * m + 1u] = w & 0xFFFF0000u;
            }
            cb_push_back(mk41::q::CB_qkv_f32, 1u);
        }
    }
    cb_reserve_back(q_ext::CB_RP_CS, 4u);
    const uint32_t qxy = c.map->q_xy;
    noc_async_read(get_noc_addr(qxy & 0xFFu, (qxy >> 8) & 0xFFu, cs_exp_l1),
                   get_write_ptr(q_ext::CB_RP_CS), 512u);
    noc_async_read_barrier();
    cb_push_back(q_ext::CB_RP_CS, 4u);
    push_ctrl_op(OP_ROPE, n_heads * 2u, 0u, 0u, 1u);
    for (uint32_t h = 0; h < n_heads; ++h) {
        const uint32_t dst_tail = buf_l1 + h * head_bytes + tail_off;
        for (uint32_t t = 0; t < 2u; ++t) {
            cb_wait_front(q_ext::CB_RP_O, 1u);
            const volatile uint32_t tt_l1_ptr* rp =
                reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_read_ptr(q_ext::CB_RP_O));
            volatile uint32_t tt_l1_ptr* dp =
                reinterpret_cast<volatile uint32_t tt_l1_ptr*>(dst_tail + t * 64u);
            for (uint32_t w = 0; w < 16u; ++w) dp[w] = rp[w];
            cb_pop_front(q_ext::CB_RP_O, 1u);
        }
    }
}

// Reassemble a column-sharded vector from P3 AG ring (`8` chips x `768 B` stride, sub-offset `sub_off`, `per_chip_bytes`)
__attribute__((noinline)) inline void gather_p3_vec(
    uint32_t p3_ring_l1, uint32_t sub_off, uint32_t per_chip_bytes, uint32_t nch, uint32_t dst_l1) {
    volatile uint32_t tt_l1_ptr* d = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(dst_l1);
    const uint32_t nw = per_chip_bytes >> 2;
    for (uint32_t ci = 0; ci < nch; ++ci) {
        const volatile uint32_t tt_l1_ptr* s =
            reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(p3_ring_l1 + ci * 768u + sub_off);
        for (uint32_t w = 0; w < nw; ++w) {
            d[ci * nw + w] = s[w];
        }
    }
}

__attribute__((noinline)) inline void run_brisc(DmCtx& c) {
    const volatile DmkPlanHdr tt_l1_ptr* hdr = plan_hdr(c);
    const volatile MxWorkerHdr tt_l1_ptr* mh = mx_hdr_q(c, hdr);
    const uint32_t l_start = hdr->layer_start;
    const uint32_t l_end = l_start + hdr->layer_count;

    // Pin resident multicast landing CBs for MX worker (CB_act_in + CB_cb_h)
    cb_reserve_back(mk41::q::CB_act_in, 256u);
    cb_push_back(mk41::q::CB_act_in, 256u);
    cb_reserve_back(mk41::q::CB_cb_h, 63u);
    cb_push_back(mk41::q::CB_cb_h, 63u);

    {
        volatile uint32_t tt_l1_ptr* dnz =
            reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + q_ext::OFF_DN_IN);
        for (uint32_t i = 0u; i < 4096u; ++i) dnz[i] = 0u;
        fence_l1_stores(c.arena + q_ext::OFF_DN_IN + 16380u);
    }
    uint8_t dn_rows[4] = {0u, 0u, 0u, 0u};
    uint32_t dn_pg = 0u;

    const uint32_t qt_stage = c.arena + Q_STAGE_TMP;
    const uint32_t widx_ring = qt_stage + 32768u;               // [32768 .. 33024): 4 slots x 64 B w_idx from A13
    const uint32_t ccmd_stage = qt_stage + 33024u;              // [33024 .. 33152): CCmd staging
    const uint32_t vec_tmp = qt_stage + 33280u;                 // [33280 .. 36864): linear vector scratch (<= 3584 B)

    uint32_t q_cseq = 0u, wqb_seq = 0u, ik_seq = 0u, idxq_seq = 0u, body_idx = 0u;
    bool ldt_br_cached = false;
    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    uint32_t tok_it = 0u;
    while (loop.next()) {
        if (!wait_tok_start(c, tok_it, 0x50u)) break;
        const volatile TokBcast tt_l1_ptr* tb = tok_bcast(c);
        if (tb->flags & TOK_FLAG_STOP) break;
        const uint32_t rope_cs_exp = qt_stage;
        expand_rope_cs_512(c.arena + OFF_ROPE_BCAST + 0u,   rope_cs_exp + 0u);
        expand_rope_cs_512(c.arena + OFF_ROPE_BCAST + 256u, rope_cs_exp + 512u);
        expand_rope_cs_512(c.arena + OFF_ROPE_BCAST + 512u, rope_cs_exp + 1024u);
        fence_l1_stores(rope_cs_exp + 1532u);
        if (!ldt_br_cached) {
            dram_read(0u, c.ldt_base, c.arena + q_ext::OFF_LDT_BR_CACHE, 41u * sizeof(mk41::LayerDesc));
            invalidate_l1_cache();
            for (uint32_t LL = l_start; LL < l_end; ++LL) {
                if (is_kv_src(LL)) {
                    const volatile mk41::LayerDesc tt_l1_ptr* kldt =
                        reinterpret_cast<const volatile mk41::LayerDesc tt_l1_ptr*>(
                            c.arena + q_ext::OFF_LDT_BR_CACHE + LL * sizeof(mk41::LayerDesc));
                    noc_async_read(get_noc_addr_from_bank_id<true>(0u, kldt->small_off + SLAB_COMP_NORM_F32),
                                   c.arena + q_ext::OFF_CMPNORM_CACHE + kv_src_slot(LL) * 4096u, 4096u);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            ldt_br_cached = true;
        }
        const uint32_t nch = n_ring_chips(c);

        bool ok = true;
        for (uint32_t L = l_start; L < l_end; ++L) {
            if (is_head_layer(L)) {
                continue;
            }
            const uint32_t l_idx = L - l_start;
            const uint32_t slot4 = l_idx & 3u;
            const volatile mk41::LayerDesc tt_l1_ptr* ldt =
                reinterpret_cast<const volatile mk41::LayerDesc tt_l1_ptr*>(
                    c.arena + q_ext::OFF_LDT_BR_CACHE + L * sizeof(mk41::LayerDesc));

            const uint32_t cs_main = rope_cs_exp + (is_csa_layer(L) ? 512u : 0u);
            const uint32_t cs_comp = rope_cs_exp + (is_pair_r2_src(L) ? 1024u : 512u);

            // 1. Wait for A0's 8-chip P3 AllGather (wq_a, wkv, + optional comp.wkv / comp.wgate)
            if (!wait_c_ring(c, q_cseq, 0x51u)) { ok = false; break; }
            const uint32_t p3_land = c.arena + Q_P3_RING_BASE + (q_cseq & 3u) * Q_P3_RING_STRIDE;
            ++q_cseq;

            // 1a. q_norm(wq_a [1280]) -> 2 dense 32x32 tiles -> OFF_q_bcast[0..2560)
            gather_p3_vec(p3_land, 0u, 320u, nch, vec_tmp);
            cb_reserve_back(q_ext::CB_DN_IN, 1u);
            rows_bf16_to_tile32_f32(vec_tmp, get_write_ptr(q_ext::CB_DN_IN));
            dn_rows[dn_pg] = 32u;
            dn_pg = (dn_pg + 1u) & 3u;
            cb_push_back(q_ext::CB_DN_IN, 1u);
            cb_reserve_back(q_ext::CB_DN_IN, 1u);
            partial_bf16_to_tile32_f32_reuse(vec_tmp + 2048u, 256u, get_write_ptr(q_ext::CB_DN_IN), dn_rows[dn_pg]);
            dn_pg = (dn_pg + 1u) & 3u;
            cb_push_back(q_ext::CB_DN_IN, 1u);
            push_ctrl_op(OP_RMSNORM, 2u, 0u, F32_INV_1280, F32_EPS_RMS);
            cb_wait_front(q_ext::CB_DN_OUT, 1u);
            tile32_bf16_to_rows(get_read_ptr(q_ext::CB_DN_OUT), c.arena + mk41::q::OFF_q_bcast);
            cb_pop_front(q_ext::CB_DN_OUT, 1u);
            cb_wait_front(q_ext::CB_DN_OUT, 1u);
            tile32_bf16_to_partial_rows(get_read_ptr(q_ext::CB_DN_OUT), 256u, c.arena + mk41::q::OFF_q_bcast + 2048u);
            cb_pop_front(q_ext::CB_DN_OUT, 1u);

            // 1b. kv_norm(wkv [512]) -> 1 dense 32x32 tile -> OFF_ring_row (1024 B unrotated)
            gather_p3_vec(p3_land, 320u, 128u, nch, vec_tmp);
            cb_reserve_back(q_ext::CB_DN_IN, 1u);
            partial_bf16_to_tile32_f32_reuse(vec_tmp, 512u, get_write_ptr(q_ext::CB_DN_IN), dn_rows[dn_pg]);
            dn_pg = (dn_pg + 1u) & 3u;
            cb_push_back(q_ext::CB_DN_IN, 1u);
            push_ctrl_op(OP_RMSNORM, 1u, 0u, F32_INV_512, F32_EPS_RMS);
            cb_wait_front(q_ext::CB_DN_OUT, 1u);
            tile32_bf16_to_partial_rows(get_read_ptr(q_ext::CB_DN_OUT), 512u, c.arena + mk41::q::OFF_ring_row);
            cb_pop_front(q_ext::CB_DN_OUT, 1u);

            // 1c. Compressor on KV source layers (L2, L8, L14, L20) -> unrotated latent in OFF_q_bcast + 4096 (a0=64)
            const bool emits_ckv = emits_ckv_at(L, tb->pos);
            if (is_kv_src(L)) {
                gather_p3_vec(p3_land, 448u, 128u, nch, vec_tmp);           // comp.wkv [512] bf16
                if (is_pair_r2_src(L)) {
                    gather_p3_vec(p3_land, 576u, 128u, nch, vec_tmp + 1024u); // comp.wgate [512] bf16
                    if ((tb->pos & 1u) == 0u) {
                        // Even pos: park tilized fp32 (sc0 @ +0, kv0 @ +4096) at ldt->pair_state_addr on bank 0
                        const uint32_t ps_stage = c.arena + mk41::q::OFF_pair_state;
                        partial_bf16_to_tile32_f32(vec_tmp + 1024u, 512u, ps_stage);
                        partial_bf16_to_tile32_f32(vec_tmp, 512u, ps_stage + 4096u);
                        dram_write(0u, ldt->pair_state_addr, ps_stage, 8192u);
                    } else {
                        // Odd pos: push all 5 tiles 1 page at a time so CB_CMP_IN never straddles wraparound
                        cb_reserve_back(q_ext::CB_CMP_IN, 1u);
                        dram_read(0u, ldt->pair_state_addr, get_write_ptr(q_ext::CB_CMP_IN), 4096u);
                        cb_push_back(q_ext::CB_CMP_IN, 1u);

                        cb_reserve_back(q_ext::CB_CMP_IN, 1u);
                        partial_bf16_to_tile32_f32(vec_tmp + 1024u, 512u, get_write_ptr(q_ext::CB_CMP_IN));
                        cb_push_back(q_ext::CB_CMP_IN, 1u);

                        cb_reserve_back(q_ext::CB_CMP_IN, 1u);
                        dram_read(0u, ldt->pair_state_addr + 4096u, get_write_ptr(q_ext::CB_CMP_IN), 4096u);
                        cb_push_back(q_ext::CB_CMP_IN, 1u);

                        cb_reserve_back(q_ext::CB_CMP_IN, 1u);
                        partial_bf16_to_tile32_f32(vec_tmp, 512u, get_write_ptr(q_ext::CB_CMP_IN));
                        cb_push_back(q_ext::CB_CMP_IN, 1u);

                        push_cached_cb_slice(
                            c, q_ext::CB_CMP_IN, q_ext::OFF_CMPNORM_CACHE + kv_src_slot(L) * 4096u, 4096u);

                        push_ctrl_op(OP_PAIR_SOFTMAX, 0u, 0u, F32_EPS_RMS, 0u);
                        cb_wait_front(q_ext::CB_CMP_O, 1u);
                        tile32_bf16_to_partial_rows(get_read_ptr(q_ext::CB_CMP_O), 512u,
                                                    c.arena + mk41::q::OFF_q_bcast + 4096u);
                        cb_pop_front(q_ext::CB_CMP_O, 1u);
                    }
                } else {
                    // Ratio=1 (L20): push kv_f32 + comp_norm (1 page at a time so CB_CMP_IN NP=5 wraps safely!)
                    cb_reserve_back(q_ext::CB_CMP_IN, 1u);
                    partial_bf16_to_tile32_f32(vec_tmp, 512u, get_write_ptr(q_ext::CB_CMP_IN));
                    cb_push_back(q_ext::CB_CMP_IN, 1u);

                    push_cached_cb_slice(
                        c, q_ext::CB_CMP_IN, q_ext::OFF_CMPNORM_CACHE + kv_src_slot(L) * 4096u, 4096u);

                    push_ctrl_op(OP_PAIR_SOFTMAX, 1u, 0u, F32_EPS_RMS, 0u);
                    cb_wait_front(q_ext::CB_CMP_O, 1u);
                    tile32_bf16_to_partial_rows(get_read_ptr(q_ext::CB_CMP_O), 512u,
                                                c.arena + mk41::q::OFF_q_bcast + 4096u);
                    cb_pop_front(q_ext::CB_CMP_O, 1u);
                }
            }

            // 1d. Multicast OFF_q_bcast (qr [2560 B] + unrotated latent @ +4096 [1024 B]) to all 63 MK cores!
            const uint32_t qb_len = emits_ckv ? 5120u : 2560u;
            mcast_all_mk(c, c.arena + mk41::q::OFF_q_bcast, c.arena + mk41::q::OFF_q_bcast, qb_len, MSLOT_Q_BCAST,
                         ep_of(tok_it, l_idx, 0u));

            // 2. Rotate last 64 dims of wkv -> write window ring row (pos % 128) to local DRAM BEFORE A reads it!
            rope_last64_inplace(c, c.arena + mk41::q::OFF_ring_row, 1u, 1024u, cs_main);
            {
                const uint32_t r_slot = tb->pos & 127u;
                dram_write(r_slot % 12u, ldt->ring_addr + (r_slot / 12u) * 1024u,
                           c.arena + mk41::q::OFF_ring_row, 1024u);
            }

            // 3. If emits_ckv: rotate copy of latent -> write ckv_addr; signal MSLOT_AUX(0) immediately so Role A
            //    NCRISC overlaps all 32x1024 B KV DRAM reads with W+A wq_b + Q idx.wk!
            const uint32_t wqb_slot_base = c.arena + Q_WQB_STAGE_BASE + slot4 * Q_WQB_STAGE_STRIDE;
            if (emits_ckv) {
                const uint32_t g_entry = is_r2_layer(L) ? (tb->pos >> 1) : tb->pos;
                const uint32_t ckv_stage = c.arena + mk41::q::OFF_ckv_stage;
                {
                    const volatile uint32_t tt_l1_ptr* ls =
                        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.arena + mk41::q::OFF_q_bcast + 4096u);
                    volatile uint32_t tt_l1_ptr* ld = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(ckv_stage);
                    for (uint32_t w = 0; w < 256u; ++w) ld[w] = ls[w];
                }
                rope_last64_inplace(c, ckv_stage, 1u, 1024u, cs_comp);
                dram_write(g_entry % 12u, ldt->ckv_addr + (g_entry / 12u) * 1024u, ckv_stage, 1024u);
                mcast_all_mk(c, wqb_slot_base, c.arena + mk41::q::OFF_q_bcast, 0u, MSLOT_AUX, ep_of(tok_it, l_idx, 0u));

                ++ik_seq;
                if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_RED_RING0 + 1u]), ik_seq * 4u, 0x52u)) {
                    ok = false; break;
                }
                const uint32_t ik_raw = wqb_slot_base + 9216u;
                cb_reserve_back(q_ext::CB_DN_IN, 1u);
                partial_bf16_to_tile32_f32_reuse(ik_raw, 128u, get_write_ptr(q_ext::CB_DN_IN), dn_rows[dn_pg]);
                dn_pg = (dn_pg + 1u) & 3u;
                cb_push_back(q_ext::CB_DN_IN, 1u);
                push_ctrl_op(OP_RMSNORM, 1u, 0u, F32_INV_128, F32_EPS_RMS);
                cb_wait_front(q_ext::CB_DN_OUT, 1u);
                tile32_bf16_to_partial_rows(get_read_ptr(q_ext::CB_DN_OUT), 128u, ik_raw);
                cb_pop_front(q_ext::CB_DN_OUT, 1u);

                rope_last64_inplace(c, ik_raw, 1u, 256u, cs_comp);
                dram_write(g_entry % 12u, ldt->ik_addr + (g_entry / 12u) * 256u, ik_raw, 256u);
            } else {
                mcast_all_mk(c, wqb_slot_base, c.arena + mk41::q::OFF_q_bcast, 0u, MSLOT_AUX, ep_of(tok_it, l_idx, 0u));
            }

            // 4. Overlap idx.wq_b (MSLOT_QIDX via CPROD_Q AllGather) with wq_b RoPE + MSLOT_AUX(1), ready-first!
            const bool run_idx_ag = is_idx_src(L) && (comp_entries_at(L, tb->pos) > 512u);
            ++wqb_seq;
            if (is_idx_src(L)) {
                ++idxq_seq;
            }
            {
                bool idx_arr_done = !is_idx_src(L);
                bool idx_ag_pending = false;
                bool idx_done = !is_idx_src(L);
                bool wqb_done = false;
                uint32_t idxq_dst_ring = 0u;
                uint32_t idx_cseq_addr = 0u;
                uint32_t idx_cseq_target = 0u;
                volatile uint32_t tt_l1_ptr* const cnt_wqb =
                    reinterpret_cast<volatile uint32_t tt_l1_ptr*>(&c.cnt[CNT_RED_RING0 + 0u]);
                volatile uint32_t tt_l1_ptr* const cnt_idxq =
                    reinterpret_cast<volatile uint32_t tt_l1_ptr*>(&c.cnt[CNT_RED_RING0 + 2u]);
                const uint32_t wqb_target = wqb_seq * 16u;
                const uint32_t idxq_target = idxq_seq * 5u;
                const uint64_t t0 = dmk_now();
                uint32_t spins = 0u;
                while (!idx_done || !wqb_done) {
                    invalidate_l1_cache();
                    if (!idx_arr_done && static_cast<int32_t>(cnt_idxq[0] - idxq_target) >= 0) {
                        idx_arr_done = true;
                        if (run_idx_ag) {
                            const uint32_t idxq_local = wqb_slot_base + 8192u;
                            rope_last64_inplace(c, idxq_local, 4u, 256u, cs_main);
                            idxq_dst_ring = c.arena + Q_IDXQ_RING_BASE + (q_cseq & 3u) * Q_IDXQ_RING_STRIDE;
                            const uint32_t sem_l1 = reinterpret_cast<uint32_t>(&c.cnt[CNT_C_RING0 + (q_cseq & 3u)]);
                            idx_cseq_addr = sem_l1;
                            idx_cseq_target = c_ring_target(c, q_cseq);
                            mk41::CCmd cmd = make_ag_cmd(c, idxq_local, 1024u, c.map->q_xy, idxq_dst_ring, 1024u,
                                                         sem_l1, q_cseq);
                            post_ccmd(c, CPROD_Q, ccmd_stage, cmd);
                            ++q_cseq;
                            idx_ag_pending = true;
                        } else {
                            idx_done = true;
                        }
                    }
                    if (idx_ag_pending) {
                        const volatile uint32_t tt_l1_ptr* c_sem =
                            reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(idx_cseq_addr);
                        if (static_cast<int32_t>(c_sem[0] - idx_cseq_target) >= 0) {
                            const uint32_t qxy = c.map->q_xy;
                            const uint32_t qx = qxy & 0xFFu, qy = (qxy >> 8) & 0xFFu;
                            noc_async_write(idxq_dst_ring, get_noc_addr(qx, qy, c.arena + mk41::q::OFF_qidx_bcast),
                                            8192u);
                            noc_async_write(widx_ring + slot4 * 64u,
                                            get_noc_addr(qx, qy, c.arena + mk41::q::OFF_qidx_bcast + 8192u), 64u);
                            noc_async_write_barrier();
                            mcast_all_mk(c, c.arena + mk41::q::OFF_qidx_bcast, c.arena + mk41::q::OFF_qidx_bcast, 8256u,
                                         MSLOT_QIDX, ep_of(tok_it, l_idx, 0u));
                            idx_ag_pending = false;
                            idx_done = true;
                        }
                    }
                    if (!wqb_done && static_cast<int32_t>(cnt_wqb[0] - wqb_target) >= 0) {
                        rope_last64_inplace(c, wqb_slot_base, 8u, 1024u, cs_main);
                        mcast_all_mk(c, wqb_slot_base, c.arena + mk41::q::OFF_q_bcast, 8192u, MSLOT_AUX,
                                     ep_of(tok_it, l_idx, 1u));
                        wqb_done = true;
                    }
                    if ((!idx_done || !wqb_done) && (++spins & 255u) == 0u && (dmk_now() - t0) > c.deadman) {
                        volatile uint32_t tt_l1_ptr* d = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.diag);
                        if ((d[0] >> 16) != 0xDEADu) {
                            const uint32_t tag = !wqb_done ? 0x53u : (idx_ag_pending ? 0x55u : 0x54u);
                            d[0] = 0xDEAD0000u | tag;
                            d[1] = !wqb_done ? reinterpret_cast<uint32_t>(cnt_wqb)
                                             : (idx_ag_pending ? idx_cseq_addr : reinterpret_cast<uint32_t>(cnt_idxq));
                            d[2] = !wqb_done ? wqb_target : (idx_ag_pending ? idx_cseq_target : idxq_target);
                            d[3] = !wqb_done
                                       ? cnt_wqb[0]
                                       : (idx_ag_pending
                                              ? *reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(idx_cseq_addr)
                                              : cnt_idxq[0]);
                        }
                        c.cnt[CNT_DEADMAN] = c.cnt[CNT_DEADMAN] + 1;
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
            }

            // 6. FFN: multicast 9 shared SwiGLU tiles early (MSLOT_H_BCAST sub=0) so W0..W8 run sh.w2 concurrently with
            //    router/paging, then 54th MX worker w13 -> wait 54 routed SwiGLU tiles -> MSLOT_H_BCAST sub=1 -> MX w2!
            if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_R0_BAR]), (body_idx + 1u) * 9u, 0x58u)) {
                ok = false; break;
            }
            mcast_all_mk(c, c.arena + mk41::q::OFF_h_bcast, c.arena + mk41::q::OFF_h_bcast, 576u, MSLOT_H_BCAST,
                         ep_of(tok_it, l_idx, 0u));
            if (!mx_worker_brisc_w13<mk41::q::CB_mx_stage, mk41::q::CB_mx_dec,
                                     mk41::q::CB_mx_part, mk41::q::CB_mx_acc>(c, mh, tok_it, l_idx)) {
                ok = false; break;
            }
            if (!wait_epoch(c, reinterpret_cast<uint32_t>(&c.cnt[CNT_W_DONE]), (body_idx + 1u) * 54u, 0x56u)) {
                ok = false; break;
            }
            mcast_all_mk(c, c.arena + mk41::q::OFF_h_bcast + 576u, c.arena + mk41::q::OFF_h_bcast + 576u, 3456u,
                         MSLOT_H_BCAST, ep_of(tok_it, l_idx, 1u));
            if (!mx_worker_brisc_w2<mk41::q::CB_mx_stage, mk41::q::CB_mx_dec,
                                    mk41::q::CB_mx_part, mk41::q::CB_mx_acc>(c, mh, tok_it, l_idx, body_idx)) {
                ok = false; break;
            }
            ++body_idx;
        }
        if (!ok) break;
        ++tok_it;
    }

    push_stop();
    cb_wait_front(mk41::q::CB_cb_h, 63u);
    cb_pop_front(mk41::q::CB_cb_h, 63u);
    cb_wait_front(mk41::q::CB_act_in, 256u);
    cb_pop_front(mk41::q::CB_act_in, 256u);
    c.cnt[CNT_PROG_BR] = DONE_MAGIC;
}

__attribute__((noinline)) inline void run_ncrisc(DmCtx& c) {
    const volatile DmkPlanHdr tt_l1_ptr* hdr = plan_hdr(c);
    const volatile MxWorkerHdr tt_l1_ptr* mh = mx_hdr_q(c, hdr);
    const uint32_t l_start = hdr->layer_start;
    const uint32_t l_end = l_start + hdr->layer_count;

    init_mx_stage_exps(c.arena + mk41::q::OFF_mx_stage);
    volatile uint32_t tt_l1_ptr* dnw_z =
        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + q_ext::OFF_DN_W);
    for (uint32_t w = 0u; w < 2048u; ++w) {
        dnw_z[w] = 0u;
    }
    fence_l1_stores(c.arena + q_ext::OFF_DN_W + 8188u);

    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    bool ldt_nc_cached = false;
    uint32_t tok_it = 0u;
    while (loop.next()) {
        if (!wait_tok_start(c, tok_it, 0x57u)) break;
        const volatile TokBcast tt_l1_ptr* tb = tok_bcast(c);
        if (tb->flags & TOK_FLAG_STOP) break;
        if (!ldt_nc_cached) {
            dram_read(0u, c.ldt_base, c.arena + q_ext::OFF_LDT_NC_CACHE, 41u * sizeof(mk41::LayerDesc));
            invalidate_l1_cache();
            for (uint32_t LL = l_start; LL < l_end; ++LL) {
                if (is_head_layer(LL)) {
                    continue;
                }
                const volatile mk41::LayerDesc tt_l1_ptr* lldt =
                    reinterpret_cast<const volatile mk41::LayerDesc tt_l1_ptr*>(
                        c.arena + q_ext::OFF_LDT_NC_CACHE + LL * sizeof(mk41::LayerDesc));
                const uint32_t lslab = lldt->small_off;
                noc_async_read(get_noc_addr_from_bank_id<true>(0u, lslab + SLAB_Q_NORM_F32),
                               c.arena + q_ext::OFF_QNORM_CACHE + LL * 6144u, 4096u);
                noc_async_read(get_noc_addr_from_bank_id<true>(0u, lslab + SLAB_Q_NORM_F32 + 4096u),
                               c.arena + q_ext::OFF_QNORM_CACHE + LL * 6144u + 4096u, 2048u);
                noc_async_read(get_noc_addr_from_bank_id<true>(0u, lslab + SLAB_KV_NORM_F32),
                               c.arena + q_ext::OFF_KVNORM_CACHE + LL * 2048u, 2048u);
                if (is_kv_src(LL)) {
                    noc_async_read(get_noc_addr_from_bank_id<true>(0u, lslab + SLAB_IDX_KNORM_F32),
                                   c.arena + q_ext::OFF_IKNORM_CACHE + kv_src_slot(LL) * 2048u, 2048u);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            ldt_nc_cached = true;
        }

        bool ok = true;
        for (uint32_t L = l_start; L < l_end; ++L) {
            if (is_head_layer(L)) {
                continue;
            }
            const uint32_t l_idx = L - l_start;

            // Stream cached q_norm (4096 + 2048 B) + kv_norm (2048 B) + optional idx.k_norm (2048 B) into pre-zeroed CB_DN_W
            push_cached_cb_slice(c, q_ext::CB_DN_W, q_ext::OFF_QNORM_CACHE + L * 6144u, 4096u);
            push_cached_cb_slice(c, q_ext::CB_DN_W, q_ext::OFF_QNORM_CACHE + L * 6144u + 4096u, 2048u);
            push_cached_cb_slice(c, q_ext::CB_DN_W, q_ext::OFF_KVNORM_CACHE + L * 2048u, 2048u);
            if (emits_ckv_at(L, tb->pos)) {
                push_cached_cb_slice(c, q_ext::CB_DN_W, q_ext::OFF_IKNORM_CACHE + kv_src_slot(L) * 2048u, 2048u);
            }

            if (!mx_worker_ncrisc_layer<mk41::q::CB_mx_stage, q_ext::OFF_MX_PG_BUF>(c, mh, tok_it, l_idx)) {
                ok = false; break;
            }
        }
        if (!ok) break;
        ++tok_it;
    }
    c.cnt[CNT_PROG_NC] = DONE_MAGIC;
}

}  // namespace dmk::role_q
