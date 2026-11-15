// SPDX-License-Identifier: Apache-2.0
// mk41 segment-mode device controller kernel for stage k15_paging_cards (DESIGN 4.10).
// Compile-time arg 0: SEG_PHASE (0 = P1..P19 router+request segment, 1 = P20..P30 READY-poll+consume segment).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"

#include "../paging_proto.hpp"
#include "k14_layout.hpp"
#include "pc_policy.h"

using namespace mkp;
using namespace k14;

#ifndef READY_STRIDE_W
#define READY_STRIDE_W 4u
#endif

constexpr uint32_t SEG_PHASE = get_compile_time_arg_val(0);

// Segment-mode persistent scratch words inside ctrl[] (words 80..111, outside 0..76)
constexpr uint32_t SC_N_STEPS    = 80u;
constexpr uint32_t SC_SEQ        = 81u;
constexpr uint32_t SC_N_WAIT     = 82u;
constexpr uint32_t SC_WAIT_BASE  = 83u; // words 83..98: up to 16 waiting slots
constexpr uint32_t SC_PFQ_N      = 99u;
constexpr uint32_t SC_PFQ_LAYER  = 100u;
constexpr uint32_t SC_HLOG_IDX   = 101u;
constexpr uint32_t SC_CRC_OK     = 102u;

// Extra cfg words for segment-mode (words 72..78 of cfg[])
constexpr uint32_t CF_SEG_D2H_CFG  = 72u;
constexpr uint32_t CF_SEG_SLOTBUF  = 73u;
constexpr uint32_t CF_SEG_PAGE     = 74u;
constexpr uint32_t CF_SEG_PPS      = 75u;
constexpr uint32_t CF_SEG_NB       = 76u;
constexpr uint32_t CF_SEG_CPAGES   = 77u;
constexpr uint32_t CF_SEG_CSTRIDE  = 78u;

typedef volatile tt_l1_ptr uint32_t* vp32;

FORCE_INLINE void zero_rec(vp32 p) {
    for (uint32_t i = 0u; i < REC_WORDS; i++) {
        p[i] = 0u;
    }
}

FORCE_INLINE void d2h_send_rec(uint32_t d2h_cfg_addr, vp32 rec, uint32_t rec_l1, uint32_t seq) {
    if (d2h_cfg_addr == 0u) {
        return;
    }
    rec[0] = REC_MAGIC;
    rec[2] = seq;
    rec[REC_CRC_W] = rec_crc(rec);

    SocketSenderInterface sock = create_sender_socket_interface(d2h_cfg_addr);
    set_sender_socket_page_size(sock, REC_BYTES);
    socket_reserve_pages(sock, 1u);
    uint32_t enc = sock.d2h.pcie_xy_enc;
    uint64_t dst = ((uint64_t)sock.d2h.data_addr_hi << 32) |
                   (uint64_t)(sock.downstream_fifo_addr + sock.write_ptr);
    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
    }
    noc_write_init_state<write_cmd_buf>(noc_index, NOC_UNICAST_WRITE_VC);
    noc_wwrite_with_state<noc_mode, write_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT, true, false>(
        noc_index, rec_l1, enc, dst, REC_BYTES, 1);
    noc_async_writes_flushed();
    socket_push_pages(sock, 1u);
    socket_notify_receiver(sock);
    update_socket_config(sock);
    noc_async_write_barrier();
    noc_async_write_clear_pcie_state(noc_index, write_cmd_buf);
}

FORCE_INLINE void load_pc(pc_t* pc, vp32 cfg, vp32 ctrl) {
    pc->rec   = reinterpret_cast<uint32_t*>(cfg[CF_A_RECTAB]);
    pc->pool  = reinterpret_cast<uint32_t*>(cfg[CF_A_POOL]);
    pc->dir   = reinterpret_cast<uint16_t*>(cfg[CF_A_DIR]);
    pc->nl    = cfg[CF_NL];
    pc->ne    = cfg[CF_NE];
    pc->nslot = cfg[CF_NSLOT];
    pc->k     = cfg[CF_K];
    pc->p     = 0u; // DESIGN 4.10: prefetch is off in 1-CQ segment mode
    pc->pfq_n = ctrl[SC_PFQ_N];
    pc->pfq_layer = ctrl[SC_PFQ_LAYER];
    for (uint32_t i = 0u; i < PC_MAX_P; i++) {
        pc->pfq[i] = 0u;
    }
    pc->hash  = ctrl[KC_HASH];
    pc->n_ops = ctrl[KC_NOPS];
    pc->err   = 0u;
    pc->err_a = 0u;
    pc->err_b = 0u;
}

FORCE_INLINE void save_pc(const pc_t* pc, vp32 ctrl) {
    ctrl[KC_HASH]      = pc->hash;
    ctrl[SC_PFQ_N]     = pc->pfq_n;
    ctrl[SC_PFQ_LAYER] = pc->pfq_layer;
    ctrl[KC_NOPS]      = pc->n_ops;
}

FORCE_INLINE void dram_slot_stripe_sums(
    uint32_t slot_buf, uint32_t pps, uint32_t page, uint32_t nb,
    uint32_t ncons, uint32_t cpages, uint32_t cstride, uint32_t land_l1, uint32_t s,
    uint32_t* out_a, uint32_t* out_b
) {
    const uint32_t slot_stride = nb ? (pps / nb) * page : 0u;
    const uint32_t pw = page >> 2;
    const uint32_t np = (cpages < pps) ? cpages : pps;
    const uint32_t st = cstride ? cstride : 1u;
    const uint32_t nc = ncons ? ncons : 1u;
    vp32 land = reinterpret_cast<vp32>(land_l1);
    uint32_t tot_a = 0u, tot_b = 0u;
    for (uint32_t c = 0u; c < nc; c++) {
        uint32_t a = 0u, b = 0u;
        uint32_t bank = c, row = 0u;
        while (bank >= nb) {
            bank -= nb;
            row++;
        }
        for (uint32_t pg = c; pg < np; pg += nc) {
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, slot_buf + s * slot_stride + row * page),
                           land_l1, page);
            noc_async_read_barrier();
            for (uint32_t w = 0u; w < pw; w += st) {
                a += land[w];
                b += a;
            }
            bank += nc;
            while (bank >= nb) {
                bank -= nb;
                row++;
            }
        }
        tot_a += a;
        tot_b += b;
    }
    *out_a = tot_a;
    *out_b = tot_b;
}

void kernel_main() {
    vp32 ctrl = reinterpret_cast<vp32>(get_arg_val<uint32_t>(0));
    vp32 cfg  = reinterpret_cast<vp32>(get_arg_val<uint32_t>(1));

    invalidate_l1_cache();
    const uint32_t step    = ctrl[C_STEP];
    const uint32_t n_steps = ctrl[SC_N_STEPS];
    const uint32_t reason  = ctrl[C_REASON];
    if (step >= n_steps || reason != 0u) {
        return;
    }

    pc_t pc;
    load_pc(&pc, cfg, ctrl);
    const uint32_t rec_l1 = cfg[CF_A_REC];
    vp32 rec = reinterpret_cast<vp32>(rec_l1);
    const uint32_t d2h_cfg = cfg[CF_SEG_D2H_CFG];
    const uint32_t tok = (step / pc.nl) + 1u;
    const uint32_t L   = step % pc.nl;

    if constexpr (SEG_PHASE == 0u) {
        // Segment P1..P19: execute router/cache policy for layer L and emit R_REQUEST(L)
        ctrl[C_STATE] = STATE_RUN;
        pc_out_t* out = reinterpret_cast<pc_out_t*>(cfg[CF_A_OUT]);
        const uint32_t route_words = cfg[CF_ROUTE_WORDS];
        const uint32_t r_idx = (tok - 1u < cfg[CF_ROUTE_SLOTS]) ? (tok - 1u) : (cfg[CF_ROUTE_SLOTS] - 1u);
        const uint16_t* r_base = reinterpret_cast<const uint16_t*>(cfg[CF_A_ROUTE] + r_idx * route_words * 4u);
        const uint16_t* picks_L = r_base + L * pc.k;

        uint32_t pe = pc_layer(&pc, L, picks_L, nullptr, 0u, out);
        if (pe != PC_OK) {
            ctrl[C_ERRCODE] = ERR_INVARIANT;
            ctrl[C_REASON]  = X_ERROR;
            ctrl[C_STATE]   = STATE_DONE;
            return;
        }
        save_pc(&pc, ctrl);
        ctrl[C_HITS]    += out->n_hit;
        ctrl[C_DEMANDS] += out->n_miss;
        ctrl[SC_N_WAIT]  = out->n_wait;

        for (uint32_t i = 0u; i < out->n_wait; i++) {
            const uint32_t s = out->wait[i];
            ctrl[SC_WAIT_BASE + i] = s;
        }

        if (out->n_ent > 0u) {
            uint32_t seq = ctrl[SC_SEQ] + 1u;
            ctrl[SC_SEQ] = seq;
            uint32_t* rseq = reinterpret_cast<uint32_t*>(cfg[CF_A_RSEQ]);
            for (uint32_t i = 0u; i < out->n_wait; i++) {
                const uint32_t s = out->wait[i];
                rseq[s] = seq;
            }
            zero_rec(rec);
            rec[1] = R_REQUEST;
            rec[3] = tok;
            rec[4] = (L & 0xFFFFu) | (out->n_ent << 16);
            for (uint32_t i = 0u; i < out->n_ent; i++) {
                rec[REC_PAYLOAD0 + 2u * i]      = out->ent[2u * i];
                rec[REC_PAYLOAD0 + 2u * i + 1u] = out->ent[2u * i + 1u];
            }
            d2h_send_rec(d2h_cfg, rec, rec_l1, seq);
            ctrl[C_RECORDS] += 1u;
        }
    } else {
        // Segment P20..P30: wait for any demand READY[s] of layer L (bounded by deadman), commit, verify slot, advance
        const uint32_t n_wait  = ctrl[SC_N_WAIT];
        const uint64_t deadman = ((uint64_t)cfg[CF_DEADMAN_HI] << 32) | (uint64_t)cfg[CF_DEADMAN_LO];
        vp32 ready             = reinterpret_cast<vp32>(cfg[CF_A_READY]);
        uint32_t* rseq         = reinterpret_cast<uint32_t*>(cfg[CF_A_RSEQ]);
        const uint32_t key     = cfg[CF_KEY];
        uint32_t done_mask     = 0u;
        const uint32_t full_mask = (n_wait >= 32u) ? 0xFFFFFFFFu : ((1u << n_wait) - 1u);
        const uint64_t t0      = get_timestamp();

        while (done_mask != full_mask) {
            invalidate_l1_cache();
            for (uint32_t i = 0u; i < n_wait; i++) {
                if (done_mask & (1u << i)) {
                    continue;
                }
                const uint32_t s  = ctrl[SC_WAIT_BASE + i];
                const uint32_t w0 = pc.rec[s * PC_REC_WORDS + 0u];
                const uint32_t w1 = pc.rec[s * PC_REC_WORDS + 1u];
                const uint32_t exp_gen = w1 & 0xFFFFu;
                const uint32_t exp_lay = (w0 >> 8) & 0xFFu;
                const uint32_t exp_exp = w0 >> 16;
                const uint32_t exp_seq = rseq[s];
                vp32 rl = ready + READY_STRIDE_W * ((cfg[CF_FLAGS] & F_READY_MOD256) ? (s & 255u) : s);
                const uint32_t rw0 = rl[0];
                if (rw0 == exp_gen && (!(cfg[CF_FLAGS] & F_READY_MOD256) || (rl[1] >> 16) == exp_lay)) {
                    const uint32_t rw1 = rl[1], rw2 = rl[2], rw3 = rl[3];
                    if (rw3 == ready_xor(rw0, rw1, rw2, key) &&
                        rw1 == ((exp_lay << 16) | exp_exp) &&
                        (exp_seq == 0u || rw2 == exp_seq)) {
                        if (pc_commit(&pc, s) != PC_OK) {
                            ctrl[C_ERRCODE] = ERR_INVARIANT;
                            ctrl[C_REASON]  = X_ERROR;
                            ctrl[C_STATE]   = STATE_DONE;
                            return;
                        }
                        const uint32_t cpages = cfg[CF_SEG_CPAGES];
                        if (cpages > 0u) {
                            uint32_t sa = 0u, sb = 0u;
                            dram_slot_stripe_sums(cfg[CF_SEG_SLOTBUF], cfg[CF_SEG_PPS], cfg[CF_SEG_PAGE],
                                                  cfg[CF_SEG_NB], cfg[CF_NCONS], cpages, cfg[CF_SEG_CSTRIDE],
                                                  cfg[CF_A_RBUF], s, &sa, &sb);
                            if (cfg[CF_FLAGS] & F_REPORT_CONSUMED) {
                                uint32_t seq = ctrl[SC_SEQ] + 1u;
                                ctrl[SC_SEQ] = seq;
                                zero_rec(rec);
                                rec[1] = R_CONSUMED;
                                rec[3] = tok;
                                rec[4] = (exp_lay & 0xFFFFu) | (1u << 16);
                                rec[REC_PAYLOAD0 + 0u] = s;
                                rec[REC_PAYLOAD0 + 1u] = exp_gen;
                                rec[REC_PAYLOAD0 + 2u] = (exp_lay << 16) | exp_exp;
                                rec[REC_PAYLOAD0 + 3u] = sa;
                                rec[REC_PAYLOAD0 + 4u] = sb;
                                rec[REC_PAYLOAD0 + 5u] = 0u;
                                rec[REC_PAYLOAD0 + 6u] = (uint32_t)(get_timestamp() - t0);
                                rec[REC_PAYLOAD0 + 7u] = exp_seq;
                                d2h_send_rec(d2h_cfg, rec, rec_l1, seq);
                                ctrl[C_RECORDS] += 1u;
                            }
                            ctrl[SC_CRC_OK] += 1u;
                        }
                        ctrl[C_CONSUMED] += 1u;
                        done_mask |= (1u << i);
                    }
                }
            }
            if (done_mask != full_mask && deadman != 0u && (get_timestamp() - t0) > deadman) {
                const uint32_t s_pending = ctrl[SC_WAIT_BASE + __builtin_ctz(~done_mask)];
                const uint32_t w0 = pc.rec[s_pending * PC_REC_WORDS + 0u];
                const uint32_t w1 = pc.rec[s_pending * PC_REC_WORDS + 1u];
                ctrl[C_TIMEOUTS] += 1u;
                ctrl[C_REASON]    = X_DEADMAN;
                ctrl[C_ERRSLOT]   = s_pending;
                ctrl[C_STATE]     = STATE_DONE;
                uint32_t seq = ctrl[SC_SEQ] + 1u;
                ctrl[SC_SEQ] = seq;
                zero_rec(rec);
                rec[1] = R_TIMEOUT;
                rec[3] = tok;
                rec[4] = (L & 0xFFFFu) | (1u << 16);
                rec[REC_PAYLOAD0 + 0u] = s_pending;
                rec[REC_PAYLOAD0 + 1u] = w1 & 0xFFFFu;
                rec[REC_PAYLOAD0 + 2u] = (((w0 >> 8) & 0xFFu) << 16) | (w0 >> 16);
                rec[REC_PAYLOAD0 + 3u] = rseq[s_pending];
                rec[REC_PAYLOAD0 + 4u] = 1u;
                d2h_send_rec(d2h_cfg, rec, rec_l1, seq);
                ctrl[C_RECORDS] += 1u;
                return;
            }
        }

        const uint32_t next_step = step + 1u;
        ctrl[C_STEP]    = next_step;
        ctrl[SC_N_WAIT] = 0u;
        save_pc(&pc, ctrl);

        if ((next_step % pc.nl) == 0u) {
            const uint32_t tokens = ctrl[C_TOKENS] + 1u;
            ctrl[C_TOKENS] = tokens;
            const uint32_t hf = pc_hash_full(&pc);
            ctrl[KC_FULLHASH] = hf;
            const uint32_t hidx = ctrl[SC_HLOG_IDX];
            if (hidx < cfg[CF_HLOG_N]) {
                vp32 hl = reinterpret_cast<vp32>(cfg[CF_A_HLOG]) + 4u * hidx;
                hl[0] = tokens;
                hl[1] = hf;
                hl[2] = pc.hash;
                hl[3] = next_step;
                ctrl[SC_HLOG_IDX] = hidx + 1u;
            }
            if (hf != pc.hash || pc_check(&pc, 1u) != PC_OK) {
                ctrl[C_ERRCODE] = ERR_INVARIANT;
                ctrl[C_REASON]  = X_ERROR;
                ctrl[C_STATE]   = STATE_DONE;
                return;
            }
            ctrl[KC_CHECKS] += 1u;
        }

        if (next_step == n_steps) {
            ctrl[C_REASON] = X_STOP_RECORD;
            ctrl[C_STATE]  = STATE_DONE;
            uint32_t seq = ctrl[SC_SEQ] + 1u;
            ctrl[SC_SEQ] = seq;
            zero_rec(rec);
            rec[1] = R_STOPPED;
            rec[3] = ctrl[C_TOKENS];
            rec[4] = (L & 0xFFFFu);
            rec[REC_PAYLOAD0 + 0u] = X_STOP_RECORD;
            rec[REC_PAYLOAD0 + 1u] = ctrl[C_TOKENS];
            rec[REC_PAYLOAD0 + 2u] = ctrl[C_RECORDS];
            rec[REC_PAYLOAD0 + 3u] = ctrl[C_CONSUMED];
            rec[REC_PAYLOAD0 + 4u] = ctrl[C_HITS];
            rec[REC_PAYLOAD0 + 5u] = ctrl[C_DEMANDS];
            rec[REC_PAYLOAD0 + 16u] = ctrl[KC_FULLHASH];
            rec[REC_PAYLOAD0 + 17u] = ctrl[SC_HLOG_IDX];
            rec[REC_PAYLOAD0 + 18u] = ctrl[KC_CHECKS];
            d2h_send_rec(d2h_cfg, rec, rec_l1, seq);
            ctrl[C_RECORDS] += 1u;
        }
    }
}
