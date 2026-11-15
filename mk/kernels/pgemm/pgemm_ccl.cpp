// mk41 pf05_pgemm_ccl_sim / pf06_pgemm_ccl_cards: CCL producer + reducer BRISC kernel.
// Shared binary across RS, AG, EMB, and L20, parameterized by runtime role.
// - RS: row-major fp32 ring reduce-scatter (fixed canonical chip order 0..7, streaming 4 KB source slot, no full-input buffer).
// - AG: all-gather across 1D ring (multi-chunk for > CHUNK_MAX).
// - EMB: column-split embedding all-to-all ([T_own=8, D_slice=32] bf16 -> contiguous row-major [8, 256] bf16).
// - L20: bulk L20 entry all-to-all (128 positions j -> owner (j>>3)&7, canonical local slot ((j>>6)<<3)|(j&7)).
#pragma GCC optimize("Os")

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "pgemm_proto.hpp"

#ifndef PGEMM_MODE
#define PGEMM_MODE 0
#endif
#ifndef PGEMM_SRC_SHA
#define PGEMM_SRC_SHA 0
#endif
#define PGEMM_CAT2(a, b) a##b
#define PGEMM_CAT(a, b) PGEMM_CAT2(a, b)
extern "C" __attribute__((used)) const uint32_t PGEMM_CAT(pgemm_tag_, PGEMM_SRC_SHA) = 0x50474D35u;

namespace pgemm {

// Fill words [0..n_words) for a given role, iteration, src_chip, dst_chip, chunk
__attribute__((noinline)) void fill_slice(
    volatile tt_l1_ptr uint32_t* dst,
    uint32_t role,
    uint32_t it,
    uint32_t src_chip,
    uint32_t dst_chip,
    uint32_t chunk,
    uint32_t n_words) {
    if (role == ROLE_RS) {
        // Iter 0: random normal fp32 words per (src_chip, dst_chip, chunk)
        // Iter 1: cancellation sensitivity test where chip (c+4) = -chip c, so canonical sum 0..7 is sensitive to order!
        const uint32_t base_c = (it & 1u) ? (src_chip & 3u) : src_chip;
        const uint32_t neg = (it & 1u) && (src_chip >= 4u);
        const uint32_t dtag = (it == 1u && chunk == 1u) ? 0u : dst_chip;
        uint32_t s = seed_of(RG_RS, it, (base_c << 8) | dtag, chunk);
        for (uint32_t i = 0; i < n_words; ++i) {
            s = xs32(s);
            uint32_t w = f32_word(s);
            if (neg) {
                w ^= 0x80000000u;
            }
            dst[i] = w;
        }
    } else if (role == ROLE_AG) {
        uint32_t s = seed_of(RG_AG, it, src_chip, chunk);
        for (uint32_t i = 0; i < n_words; ++i) {
            s = xs32(s);
            dst[i] = (i == 0u) ? (0x41470000u | (it << 12) | (src_chip << 8) | chunk)
                               : bf16_act_pair(s, GEN_RAND);
        }
    } else if (role == ROLE_EMB) {
        // 8 owner tokens x 32 bf16 cols = 128 u32 words (512 B)
        uint32_t s = seed_of(RG_EMB, it, src_chip, dst_chip);
        for (uint32_t i = 0; i < n_words; ++i) {
            s = xs32(s);
            const uint32_t tok = i >> 4;
            const uint32_t col_w = i & 15u;
            dst[i] = (col_w == 0u)
                         ? (0x454D0000u | (it << 12) | (dst_chip << 9) | (tok << 6) | (src_chip << 3))
                         : bf16_act_pair(s, GEN_RAND);
        }
    } else {
        // ROLE_L20: 2 entries (m=0, 1) of 256 B (64 u32 words) each = 128 u32 words (512 B)
        for (uint32_t m = 0; m < 2u; ++m) {
            const uint32_t j = l20_pos_j(it, src_chip, dst_chip, m);
            uint32_t s = seed_of(RG_L20, it, j, m);
            volatile tt_l1_ptr uint32_t* e = dst + m * 64u;
            e[0] = l20_tag_word(it, j);
            e[1] = (src_chip << 24) | (dst_chip << 16) | (m << 8) | j;
            for (uint32_t w = 2u; w < 64u; ++w) {
                s = xs32(s);
                e[w] = bf16_act_pair(s, GEN_RAND);
            }
        }
    }
}

}  // namespace pgemm

void kernel_main() {
    using namespace pgemm;

    const uint32_t base = get_arg_val<uint32_t>(PA_BASE);
    const uint32_t me = get_arg_val<uint32_t>(PA_ME);
    const uint32_t role = get_arg_val<uint32_t>(PA_ROLE);
    const uint32_t p = get_arg_val<uint32_t>(PA_P);
    const uint32_t c_xy = get_arg_val<uint32_t>(PA_CXY);
    const uint32_t my_xy = get_arg_val<uint32_t>(PA_MYXY);
    const uint32_t n_iters = get_arg_val<uint32_t>(PA_NITER);
    const uint32_t iter0 = get_arg_val<uint32_t>(PA_ITER0);
    const uint32_t go_target = get_arg_val<uint32_t>(PA_GO);
    uint32_t wr_seq = get_arg_val<uint32_t>(PA_WR);
    uint32_t cnt0 = get_arg_val<uint32_t>(PA_CNT0);
    uint32_t cnt1 = get_arg_val<uint32_t>(PA_CNT1);
    const uint64_t deadman =
        (static_cast<uint64_t>(get_arg_val<uint32_t>(PA_DEAD_HI)) << 32) |
        static_cast<uint64_t>(get_arg_val<uint32_t>(PA_DEAD_LO));
    const uint64_t deadline = get_timestamp() + deadman;
    const uint32_t drop_step = get_arg_val<uint32_t>(PA_DROP);
    const uint32_t chunk_max = get_arg_val<uint32_t>(PA_CHUNK);

    volatile tt_l1_ptr uint32_t* term_p = ccl::l1_ptr(base + OFF_TERM);
    volatile tt_l1_ptr uint32_t* go_p = ccl::l1_ptr(base + OFF_GO);
    volatile tt_l1_ptr uint32_t* cnt_p[2] = {ccl::l1_ptr(base + OFF_CNT0), ccl::l1_ptr(base + OFF_CNT1)};
    volatile tt_l1_ptr uint32_t* credit_p = ccl::l1_ptr(base + OFF_CREDIT);
    volatile tt_l1_ptr uint32_t* rec = ccl::l1_ptr(base + OFF_REC);
    volatile tt_l1_ptr uint32_t* rows = ccl::l1_ptr(base + OFF_ROWS);
    volatile tt_l1_ptr uint32_t* src_buf = ccl::l1_ptr(base + OFF_SRC);

    rec[R_MAGIC] = REC_MAGIC;
    rec[R_CHIP] = me;
    rec[R_ROLE] = role;
    rec[R_MODE] = PGEMM_MODE;
    rec[R_STAGE] = ST_INIT;
    rec[R_STATUS] = STATUS_RUNNING;
    rec[R_TERM_AT] = NONE;
    rec[R_ITERS] = 0;
    rec[R_HASH0] = FNV_BASIS;
    rec[R_HASH1] = FNV_BASIS;
    rec[R_BAD] = 0;
    rec[R_T0] = ccl::rd_cycle32();

    // Wait for GO or TERM
    rec[R_STAGE] = ST_GO_WAIT;
    uint32_t go_spins = 0;
    while (!ccl::reached(*go_p, go_target)) {
        invalidate_l1_cache();
        go_spins += 1u;
        if (*term_p) {
            rec[R_STATUS] = STATUS_TERM;
            rec[R_TERM_AT] = 0;
            break;
        }
        if (ccl::past_deadline(deadline)) {
            rec[R_STATUS] = STATUS_DEADMAN | ST_GO_WAIT;
            break;
        }
    }
    rec[R_GO_SPINS] = go_spins;
    rec[R_T_GO] = ccl::rd_cycle32();

    uint32_t credit_seq = *credit_p;
    (void)credit_seq;
    uint32_t hash_out = FNV_BASIS;
    uint32_t hash_in = FNV_BASIS;
    uint32_t bad_cnt = 0;
    uint32_t row_idx = 0;

    // Helper lambda to push a command to C with our worker xy in cmd[5]
    auto emit_cmd = [&](uint32_t op, uint32_t par, uint32_t dst_chip, uint32_t size, uint32_t dst_off, uint32_t sem_off) {
        const uint32_t stage_slot = wr_seq & 1u;
        if (wr_seq >= 2u) {
            const uint32_t need = wr_seq - 1u;
            rec[R_STAGE] = ST_WAIT_CREDIT;
            while (!ccl::reached(*credit_p, need)) {
                invalidate_l1_cache();
                if (*term_p || ccl::past_deadline(deadline)) {
                    return false;
                }
            }
            credit_seq = *credit_p;
        }
        const uint32_t stage_addr = base + OFF_STAGE + p * STAGE_PROD_STRIDE + stage_slot * STAGE_BYTES;
        noc_async_write(base + OFF_SRC, ccl::noc_xy_addr(c_xy, stage_addr), size);

        const uint32_t cmd_l1 = base + 0x0800u;
        volatile tt_l1_ptr uint32_t* cmd = ccl::l1_ptr(cmd_l1);
        cmd[0] = (op & 0xFFu) | ((par & 0xFFu) << 8) | ((dst_chip & 0xFFu) << 16) | ((stage_slot & 0xFFu) << 24);
        cmd[1] = size;
        cmd[2] = base + dst_off;
        cmd[3] = base + sem_off;
        cmd[4] = stage_addr;
        cmd[5] = my_xy;
        cmd[6] = wr_seq + 1u;
        cmd[7] = 0u;
        noc_async_write_barrier();

        const uint32_t ring_slot = wr_seq & RING_MASK;
        const uint32_t ring_addr = base + OFF_RING + p * RING_STRIDE + ring_slot * 32u;
        noc_async_write(cmd_l1, ccl::noc_xy_addr(c_xy, ring_addr), 32u);
        noc_async_write_barrier();

        wr_seq += 1u;
        noc_inline_dw_write(ccl::noc_xy_addr(c_xy, base + OFF_WR + p * 16u), wr_seq);
        noc_async_full_barrier();
        return true;
    };

    auto push_trisc_ctrl = [&](uint32_t op, uint32_t bank) {
        cb_reserve_back(CB_CTRL, 1);
        volatile tt_l1_ptr uint32_t* ctrl = ccl::l1_ptr(get_write_ptr(CB_CTRL));
        ctrl[0] = op;
        ctrl[1] = bank;
        ctrl[2] = row_idx;
        ctrl[3] = 0u;
        noc_async_full_barrier();
        cb_push_back(CB_CTRL, 1);
    };

    for (uint32_t local_i = 0; local_i < n_iters && rec[R_STATUS] == STATUS_RUNNING; ++local_i) {
        const uint32_t it = iter0 + local_i;
        const uint32_t n_sub = (role == ROLE_RS) ? N_RS_CHUNKS : 1u;

        for (uint32_t sub = 0; sub < n_sub && rec[R_STATUS] == STATUS_RUNNING; ++sub) {
            const uint32_t step = row_idx;
            const uint32_t g_step = iter0 * n_sub + step;
            const uint32_t par = g_step & 1u;
            const uint32_t sem_off = par ? OFF_CNT1 : OFF_CNT0;
            uint32_t& cur_cnt = par ? cnt1 : cnt0;
            const uint32_t bank_off = OFF_LAND + par * (N_CHIPS * SLOT_CCL);

            rec[R_STAGE] = ST_RUN;
            uint32_t total_size = 0;
            uint32_t n_expected_remotes = N_REMOTE;

            if (role == ROLE_AG) {
                const uint32_t ag_idx = it & 3u;
                total_size = (ag_idx == 0u) ? AG_SIZE0 : (ag_idx == 1u) ? AG_SIZE1 : (ag_idx == 2u) ? AG_SIZE2 : AG_SIZE3;
                const uint32_t n_chunks = (total_size + chunk_max - 1u) / chunk_max;
                n_expected_remotes = N_REMOTE * n_chunks;

                for (uint32_t ch = 0; ch < n_chunks; ++ch) {
                    const uint32_t ch_off = ch * chunk_max;
                    const uint32_t ch_sz = (total_size - ch_off > chunk_max) ? chunk_max : (total_size - ch_off);
#if PGEMM_MODE == 0
                    fill_slice(src_buf, role, it, me, me, ch, ch_sz >> 2);
                    const uint32_t dst_off = bank_off + me * SLOT_CCL + ch_off;
                    noc_async_write(base + OFF_SRC, ccl::noc_xy_addr(my_xy, base + dst_off), ch_sz);
                    noc_async_write_barrier();
                    if (g_step != drop_step) {
                        if (!emit_cmd(CMD_AG_MCAST, par, 0u, ch_sz, dst_off, sem_off)) {
                            break;
                        }
                    }
#else
                    for (uint32_t v = 0; v < N_CHIPS; ++v) {
                        fill_slice(src_buf, role, it, v, v, ch, ch_sz >> 2);
                        const uint32_t dst_off = bank_off + v * SLOT_CCL + ch_off;
                        if (v == me) {
                            noc_async_write(base + OFF_SRC, ccl::noc_xy_addr(my_xy, base + dst_off), ch_sz);
                            noc_async_write_barrier();
                        } else if (g_step != drop_step || v != ((me + 1u) & 7u)) {
                            if (!emit_cmd(CMD_AG_MCAST, par, 0u, ch_sz, dst_off, sem_off)) {
                                break;
                            }
                        }
                    }
#endif
                }
            } else {
                // RS, EMB, L20: unicast to each remote dst_chip in ring order (me + h) & 7, and local copy for dst == me
                total_size = (role == ROLE_RS) ? SLOT_CCL : (role == ROLE_EMB) ? EMB_SLICE_BYTES : L20_SLICE_BYTES;
                n_expected_remotes = N_REMOTE;
                for (uint32_t h = 0; h < N_CHIPS; ++h) {
                    const uint32_t peer = (me + h) & 7u;
#if PGEMM_MODE == 0
                    fill_slice(src_buf, role, it, me, peer, sub, total_size >> 2);
                    const uint32_t dst_off = bank_off + me * SLOT_CCL;
                    if (peer == me) {
                        noc_async_write(base + OFF_SRC, ccl::noc_xy_addr(my_xy, base + dst_off), total_size);
                        noc_async_write_barrier();
                    } else if (g_step != drop_step) {
                        if (!emit_cmd(CMD_UNICAST, par, peer, total_size, dst_off, sem_off)) {
                            break;
                        }
                    }
#else
                    fill_slice(src_buf, role, it, peer, me, sub, total_size >> 2);
                    const uint32_t dst_off = bank_off + peer * SLOT_CCL;
                    if (peer == me) {
                        noc_async_write(base + OFF_SRC, ccl::noc_xy_addr(my_xy, base + dst_off), total_size);
                        noc_async_write_barrier();
                    } else if (g_step != drop_step || peer != ((me + 1u) & 7u)) {
                        if (!emit_cmd(CMD_UNICAST, par, me, total_size, dst_off, sem_off)) {
                            break;
                        }
                    }
#endif
                }
            }

            // Wait for all remote arrivals on cnt_p[par]
            const uint32_t target = cur_cnt + n_expected_remotes;
            rec[R_STAGE] = ST_WAIT_LAND;
            uint32_t spins = 0;
            while (!ccl::reached(*cnt_p[par], target)) {
                invalidate_l1_cache();
                spins += 1u;
                if (*term_p) {
                    rec[R_STATUS] = STATUS_TERM;
                    rec[R_TERM_AT] = g_step;
                    break;
                }
                if (ccl::past_deadline(deadline)) {
                    rec[R_STATUS] = STATUS_DEADMAN | ST_WAIT_LAND;
                    rec[R_TERM_AT] = g_step;
                    break;
                }
            }
            if (rec[R_STATUS] != STATUS_RUNNING) {
                break;
            }
            cur_cnt = target;
            invalidate_l1_cache();

            // Hash landed bank and produce output in OFF_RES + (step & 7) * SLOT_CCL
            const uint32_t res_slot_off = OFF_RES + (step & 7u) * SLOT_CCL;
            volatile tt_l1_ptr uint32_t* res_ptr = ccl::l1_ptr(base + res_slot_off);
            uint32_t land_h = FNV_BASIS;
            for (uint32_t c = 0; c < N_CHIPS; ++c) {
                land_h = ccl::fnv1a_words(
                    ccl::l1_ptr(base + bank_off + c * SLOT_CCL), total_size >> 2, land_h);
            }
            hash_in ^= land_h;

            uint32_t res_words = 0;
            if (role == ROLE_RS) {
                rec[R_STAGE] = ST_WAIT_TRISC;
                push_trisc_ctrl(OP_RS_SUM, par);
                cb_wait_front(CB_OUT, 1);
                invalidate_l1_cache();
                const uint32_t rd_addr = get_read_ptr(CB_OUT);
                noc_async_write(rd_addr, ccl::noc_xy_addr(my_xy, base + res_slot_off), SLOT_CCL);
                noc_async_write_barrier();
                cb_pop_front(CB_OUT, 1);
                res_words = TILE_WORDS;
            } else if (role == ROLE_AG) {
                // Verify & summarize landed AG slices into OFF_RES slot (first 128 words = 16 words from each of 8 chips)
                for (uint32_t c = 0; c < N_CHIPS; ++c) {
                    volatile tt_l1_ptr uint32_t* lp = ccl::l1_ptr(base + bank_off + c * SLOT_CCL);
                    for (uint32_t w = 0; w < 16u; ++w) {
                        res_ptr[c * 16u + w] = lp[w];
                    }
                    // Also record tail 16 words of each chip's landed slice at res_ptr[128 + c*16 + w]
                    const uint32_t tail_base = (total_size >> 2) - 16u;
                    for (uint32_t w = 0; w < 16u; ++w) {
                        res_ptr[128u + c * 16u + w] = lp[tail_base + w];
                    }
                }
                res_words = 256u;
            } else if (role == ROLE_EMB) {
                // Assemble column-split slices from chip c = 0..7 ([T_own=8, D_slice=32 bf16 = 16 words])
                // into contiguous row-major [T_own=8, D=256 bf16 = 128 words] at res_ptr (4096 B total)
                for (uint32_t c = 0; c < N_CHIPS; ++c) {
                    const uint32_t src_addr = base + bank_off + c * SLOT_CCL;
                    for (uint32_t tok = 0; tok < EMB_T_OWN; ++tok) {
                        const uint32_t dst_addr =
                            base + res_slot_off + tok * (N_CHIPS * EMB_ROW_SLICE_BYTES) + c * EMB_ROW_SLICE_BYTES;
                        noc_async_write(src_addr + tok * EMB_ROW_SLICE_BYTES, ccl::noc_xy_addr(my_xy, dst_addr), EMB_ROW_SLICE_BYTES);
                    }
                }
                noc_async_write_barrier();
                res_words = TILE_WORDS;
            } else {
                // ROLE_L20: place each landed entry (2 per src_chip = 16 entries of 256 B) at canonical decode slot
                // local_slot(j) = ((j >> 6) << 3) | (j & 7), and verify owner(j) == me
                for (uint32_t c = 0; c < N_CHIPS; ++c) {
                    for (uint32_t m = 0; m < 2u; ++m) {
                        const uint32_t j = l20_pos_j(it, c, me, m);
                        const uint32_t slot = l20_slot_of(j);
                        const uint32_t src_addr = base + bank_off + c * SLOT_CCL + m * L20_ENTRY_BYTES;
                        volatile tt_l1_ptr uint32_t* ep = ccl::l1_ptr(src_addr);
                        if (l20_owner_of(j) != me || ep[0] != l20_tag_word(it, j)) {
                            bad_cnt += 1u;
                        }
                        const uint32_t dst_addr = base + res_slot_off + slot * L20_ENTRY_BYTES;
                        noc_async_write(src_addr, ccl::noc_xy_addr(my_xy, dst_addr), L20_ENTRY_BYTES);
                    }
                }
                noc_async_write_barrier();
                res_words = TILE_WORDS;
            }

            invalidate_l1_cache();
            const uint32_t res_h = ccl::fnv1a_words(res_ptr, res_words);
            hash_out = ccl::fnv1a_words(&res_h, 1u, hash_out);

            volatile tt_l1_ptr uint32_t* rp = rows + row_idx * ROW_WORDS;
            rp[W_ITER] = g_step;
            rp[W_SIZE] = total_size;
            rp[W_TARGET] = target;
            rp[W_CNT0] = *cnt_p[0];
            rp[W_RELEASE] = *cnt_p[1];
            rp[W_SPINS] = spins;
            rp[W_LAND_HASH] = land_h;
            rp[W_RES_HASH] = res_h;

            row_idx += 1u;
            rec[R_ITERS] = row_idx;
        }
    }

    if (role == ROLE_RS) {
        push_trisc_ctrl(OP_STOP, 0u);
        while (rec[R_TR0_DONE] != DONE_MAGIC || rec[R_TR1_DONE] != DONE_MAGIC || rec[R_TR2_DONE] != DONE_MAGIC) {
            invalidate_l1_cache();
            if (ccl::past_deadline(deadline)) {
                break;
            }
        }
    }

    if (rec[R_STATUS] == STATUS_RUNNING) {
        rec[R_STATUS] = STATUS_OK;
    }
    rec[R_HASH0] = hash_out;
    rec[R_HASH1] = hash_in;
    rec[R_BAD] = bad_cnt;
    rec[R_T_END] = ccl::rd_cycle32();
    rec[R_STAGE] = ST_CLOSED;
    rec[R_DONE] = DONE_MAGIC;
    noc_async_full_barrier();

    // Signal local completion to C (both on OK and on TERM so C knows all local workers have stopped)
    noc_semaphore_inc(ccl::noc_xy_addr(c_xy, base + OFF_LDONE), 1u);
    noc_async_atomic_barrier();
}
