// mk41 pf05_pgemm_ccl_sim / pf06_pgemm_ccl_cards: prefill DENSE_GEMM BRISC data-movement kernel.
// Runs on G0 [HiFi3 quantized-origin STD] and G1 [HiFi2 bf16-origin SPLIT + MHC (Fh, Fl)].
// Streams deterministic tiled activations (x, x_lo) and weights (W / Fh, Fl) into CBs per tile-height group g=0..3,
// collects packed fp32/bf16 output tiles into OFF_G_OUT with 64 B poison guards between units, and records hashes.
#pragma GCC optimize("Os")

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "pgemm_proto.hpp"

#ifndef PGEMM_SRC_SHA
#define PGEMM_SRC_SHA 0
#endif
#define PGEMM_CAT2(a, b) a##b
#define PGEMM_CAT(a, b) PGEMM_CAT2(a, b)
extern "C" __attribute__((used)) const uint32_t PGEMM_CAT(pgemm_tag_, PGEMM_SRC_SHA) = 0x50474D35u;

void kernel_main() {
    using namespace pgemm;

    const uint32_t base = get_arg_val<uint32_t>(PA_BASE);
    const uint32_t me = get_arg_val<uint32_t>(PA_ME);
    const uint32_t role = get_arg_val<uint32_t>(PA_ROLE);
    const uint32_t gi = get_arg_val<uint32_t>(PA_P);  // 0 for G0, 1 for G1
    const uint32_t c_xy = get_arg_val<uint32_t>(PA_CXY);
    const uint32_t my_xy = get_arg_val<uint32_t>(PA_MYXY);
    const uint32_t n_iters = get_arg_val<uint32_t>(PA_NITER);
    const uint32_t iter0 = get_arg_val<uint32_t>(PA_ITER0);
    const uint32_t go_target = get_arg_val<uint32_t>(PA_GO);
    const uint64_t deadman =
        (static_cast<uint64_t>(get_arg_val<uint32_t>(PA_DEAD_HI)) << 32) |
        static_cast<uint64_t>(get_arg_val<uint32_t>(PA_DEAD_LO));
    const uint64_t deadline = get_timestamp() + deadman;

    volatile tt_l1_ptr uint32_t* term_p = ccl::l1_ptr(base + OFF_TERM);
    volatile tt_l1_ptr uint32_t* go_p = ccl::l1_ptr(base + OFF_GO);
    volatile tt_l1_ptr uint32_t* rec = ccl::l1_ptr(base + OFF_REC);
    volatile tt_l1_ptr uint32_t* rows = ccl::l1_ptr(base + OFF_ROWS);

    rec[R_MAGIC] = REC_MAGIC;
    rec[R_CHIP] = me;
    rec[R_ROLE] = role;
    rec[R_MODE] = gi;
    rec[R_STAGE] = ST_INIT;
    rec[R_STATUS] = STATUS_RUNNING;
    rec[R_TERM_AT] = NONE;
    rec[R_ITERS] = 0;
    rec[R_PKTS] = 0;
    rec[R_HASH0] = FNV_BASIS;
    rec[R_HASH1] = FNV_BASIS;
    rec[R_BAD] = 0;
    rec[R_T0] = ccl::rd_cycle32();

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

    auto push_ctrl = [&](uint32_t op, uint32_t g, uint32_t Kt, uint32_t out_bf16, uint32_t combine, uint32_t out_tiles) {
        cb_reserve_back(CB_CTRL, 1);
        volatile tt_l1_ptr uint32_t* ctrl = ccl::l1_ptr(get_write_ptr(CB_CTRL));
        ctrl[0] = op;
        ctrl[1] = g;
        ctrl[2] = Kt;
        ctrl[3] = out_bf16;
        ctrl[4] = combine;
        ctrl[5] = out_tiles;
        noc_async_full_barrier();
        cb_push_back(CB_CTRL, 1);
    };

    uint32_t hash_out = FNV_BASIS;
    uint32_t hash_in = FNV_BASIS;
    uint32_t total_out_tiles = 0;

    for (uint32_t local_i = 0; local_i < n_iters && rec[R_STATUS] == STATUS_RUNNING; ++local_i) {
        const uint32_t it = iter0 + local_i;
        for (uint32_t u = 0; u < N_G_UNITS; ++u) {
            invalidate_l1_cache();
            if (*term_p) {
                rec[R_STATUS] = STATUS_TERM;
                rec[R_TERM_AT] = u;
                break;
            }
            if (ccl::past_deadline(deadline)) {
                rec[R_STATUS] = STATUS_DEADMAN | ST_RUN;
                rec[R_TERM_AT] = u;
                break;
            }

            const uint32_t t_u0 = ccl::rd_cycle32();
            const GUnitSpec s = g_unit_spec(gi, u);
            const uint32_t g = s.g;
            const uint32_t th = g_th(g);
            const uint32_t cb_x = CB_X_BASE + g;
            const uint32_t cb_xlo = CB_XLO_BASE + g;
            const uint32_t cb_out = (s.out_bf16 ? CB_O16_BASE : CB_O32_BASE) + g;
            const uint32_t x_words = th * 16u;
            const uint32_t w_words = 512u;
            const uint32_t out_tile_words = th * (s.out_bf16 ? 16u : 32u);
            const uint32_t out_tile_bytes = out_tile_words * 4u;
            const uint32_t tag = (it << 12) | (me << 8) | (gi << 4) | g;

            rec[R_STAGE] = ST_RUN;
            push_ctrl(s.op, g, s.Kt, s.out_bf16, s.combine, s.out_tiles);

            uint32_t x_hash = FNV_BASIS;
            uint32_t xlo_hash = (s.op == OP_G_STD) ? 0u : FNV_BASIS;
            uint32_t w_hash = FNV_BASIS;

            for (uint32_t kt = 0; kt < s.Kt; ++kt) {
                cb_reserve_back(cb_x, 1);
                volatile tt_l1_ptr uint32_t* xp = ccl::l1_ptr(get_write_ptr(cb_x));
                volatile tt_l1_ptr uint32_t* xlop = nullptr;
                if (s.op != OP_G_STD) {
                    cb_reserve_back(cb_xlo, 1);
                    xlop = ccl::l1_ptr(get_write_ptr(cb_xlo));
                }

                uint32_t sx = seed_of(RG_GX, tag, u, kt);
                for (uint32_t i = 0; i < x_words; ++i) {
                    sx = xs32(sx);
                    const uint32_t val = bf16_act_pair(sx, s.gen);
                    xp[i] = val;
                    x_hash = (x_hash ^ val) * FNV_PRIME;
                    if (xlop) {
                        const uint32_t v_lo = bf16_lo_pair(val);
                        xlop[i] = v_lo;
                        xlo_hash = (xlo_hash ^ v_lo) * FNV_PRIME;
                    }
                }

                cb_reserve_back(CB_W, 2);
                volatile tt_l1_ptr uint32_t* wp = ccl::l1_ptr(get_write_ptr(CB_W));
                for (uint32_t j = 0; j < 2u; ++j) {
                    const uint32_t wk = (s.op == OP_G_MHC && j == 1u) ? WK_MHC_FL : s.wkind;
                    uint32_t sw = seed_of(RG_GW, tag, u, (kt << 2) | j);
                    volatile tt_l1_ptr uint32_t* wj = wp + j * w_words;
                    for (uint32_t i = 0; i < w_words; ++i) {
                        sw = xs32(sw);
                        const uint32_t wv = bf16_w_pair(sw, wk, i, j);
                        wj[i] = wv;
                        w_hash = (w_hash ^ wv) * FNV_PRIME;
                    }
                }

                noc_async_full_barrier();
                cb_push_back(cb_x, 1);
                if (xlop) {
                    cb_push_back(cb_xlo, 1);
                }
                cb_push_back(CB_W, 2);
            }

            rec[R_STAGE] = ST_WAIT_TRISC;
            const uint32_t out_off = g_unit_out_off(gi, u);
            const uint32_t out_dst_base = base + OFF_G_OUT + out_off;
            for (uint32_t j = 0; j < s.out_tiles; ++j) {
                cb_wait_front(cb_out, 1);
                invalidate_l1_cache();
                const uint32_t rd_addr = get_read_ptr(cb_out);
                noc_async_write(rd_addr, ccl::noc_xy_addr(my_xy, out_dst_base + j * out_tile_bytes), out_tile_bytes);
                noc_async_write_barrier();
                cb_pop_front(cb_out, 1);
            }
            invalidate_l1_cache();

            const uint32_t out_hash = ccl::fnv1a_words(ccl::l1_ptr(out_dst_base), s.out_tiles * out_tile_words);
            hash_out = ccl::fnv1a_words(&out_hash, 1u, hash_out);
            hash_in ^= x_hash ^ xlo_hash ^ w_hash;
            total_out_tiles += s.out_tiles;

            volatile tt_l1_ptr uint32_t* rp = rows + u * ROW_WORDS;
            rp[GW_META] = u | (g << 8) | (s.op << 12) | (s.Kt << 16) | (s.gen << 24) | (s.out_bf16 << 28) | (s.combine << 30);
            rp[GW_OUT_OFF] = out_off;
            rp[GW_OUT_BYTES] = s.out_tiles * out_tile_bytes;
            rp[GW_X_HASH] = x_hash;
            rp[GW_XLO_HASH] = xlo_hash;
            rp[GW_W_HASH] = w_hash;
            rp[GW_OUT_HASH] = out_hash;
            rp[GW_CYCLES] = ccl::rd_cycle32() - t_u0;

            rec[R_ITERS] = u + 1u;
            rec[R_PKTS] = total_out_tiles;
        }
    }

    push_ctrl(OP_STOP, 0u, 0u, 0u, 0u, 0u);
    while (rec[R_TR0_DONE] != DONE_MAGIC || rec[R_TR1_DONE] != DONE_MAGIC || rec[R_TR2_DONE] != DONE_MAGIC) {
        invalidate_l1_cache();
        if (ccl::past_deadline(deadline)) {
            break;
        }
    }

    if (rec[R_STATUS] == STATUS_RUNNING) {
        rec[R_STATUS] = STATUS_OK;
    }
    rec[R_HASH0] = hash_out;
    rec[R_HASH1] = hash_in;
    rec[R_T_END] = ccl::rd_cycle32();
    rec[R_STAGE] = ST_CLOSED;
    rec[R_DONE] = DONE_MAGIC;
    noc_async_full_barrier();

    noc_semaphore_inc(ccl::noc_xy_addr(c_xy, base + OFF_LDONE), 1u);
    noc_async_atomic_barrier();
}
