// mk41 k06 CCL: producer / consumer roles (BRISC, NOC0). No fabric code here: every byte this core sends to another
// chip goes through the C core's command ring (D19). Protocol, L1 layout and runtime args: ccl_proto.hpp.
//
// CCL_ROLE 0 = H (all-reduce hub, cells (1,1) / (1,2)): per iteration i (global k = iter0 + i, landing parity i & 1)
//   1. generate this chip's fp32 partial tile (ccl_host.gen_h, 32x32 fp32 = 4 KB) straight into LAND[par][me]
//   2. post it: wait CREDIT >= wr - 1, NoC-write it into C's STAGE[p][wr & 1], NoC-write the mk41::CCmd
//      (AG_FUSED_ATOMIC, east 4 / west 3, dst = LAND[par][me] on this core's xy, sem = CNT[par], +1 per chunk) into
//      C's RING[p][wr & 7], write barrier, NoC atomic +1 on C's WR[p]
//   3. wait CNT[par] >= base[par] + 7 x chunks (free-running u32, wrap-safe, termination-aware, deadman)
//   4. FNV-hash the 8 slots, hand the 8 landed tiles to the TRISCs (ctrl record SUM on CB_CTRL, then cb_push_back
//      8 pages of CB_LAND, which IS the landing buffer), wait the result tile on CB_OUT, hash it, copy it to RES[par]
//   Landing reuse is race-free with 2 parities: chip c sends iteration k into LAND[k & 1] only after it completed
//   k - 1, which needed every chip's k - 1 packet, which each chip sent after it had consumed iteration k - 2.
// CCL_ROLE 1 = G (all-gather, cell (1,7)): the same without the TRISC step; payload size sizes[k % n_sizes] (raw
//   xorshift words), multi-chunk above CHUNK.
// CCL_MODE 1 (loopback, 1-chip sim): the core also posts 7 commands per iteration for VIRTUAL source chips v != me
//   (payload generated into SCR, landing slot v); C writes them locally. Fault injection: PA_DROP = a global iteration
//   whose own post is skipped (the termination test: the other chips then wait until the host terminates).
// Every wait is termination-aware (TERM word) and bounded (deadman); on TERM / deadman the core stops the TRISCs
// (CTRL_STOP), still reports LDONE to C and records why.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../engine/plan/mk41_plan.h"
#include "ccl_dm.hpp"
#ifndef CCL_ROLE
#define CCL_ROLE 0
#endif
#ifndef CCL_MODE
#define CCL_MODE 0
#endif
#ifndef CCL_TIER_S
#define CCL_TIER_S 0
#endif

using namespace ccl;

namespace {
constexpr uint32_t WR_BASE = CCL_TIER_S ? OFF_WR_S : OFF_WR;
uint32_t g_base, g_me, g_p, g_cxy, g_myxy, g_stage, g_stage_slot, g_wr;
uint64_t g_bound;
volatile tt_l1_ptr uint32_t* g_rec;

#if CCL_ROLE == 0
void push_ctrl(uint32_t op) {
    cb_reserve_back(CB_CTRL, 1);
    l1w(get_write_ptr(CB_CTRL))[0] = op;
    cb_push_back(CB_CTRL, 1);
}
#endif

// post one AG command for `bytes` at local `src` into landing slot address `dst` (same address on every chip)
__attribute__((noinline)) uint32_t post(uint32_t src, uint32_t dst, uint32_t bytes, uint32_t cnt_addr, uint32_t vsrc,
                                        volatile tt_l1_ptr uint32_t* row) {
    WaitOut w;
    const uint32_t st = wait_ge(g_base + OFF_CREDIT, g_wr - 1, g_base + OFF_TERM, g_bound, &w);
    row[W_CSPINS] = row[W_CSPINS] + w.spins;
    if (w.spins > g_rec[R_CREDIT_SPINS]) {
        g_rec[R_CREDIT_SPINS] = w.spins;
    }
    if (st != W_OK) {
        return st;
    }
    const uint32_t stage = g_base + g_stage + (g_wr & 1) * g_stage_slot;
    noc_async_write(src, noc_xy(g_cxy, stage), bytes);
    volatile tt_l1_ptr mk41::CCmd* cmd = reinterpret_cast<volatile tt_l1_ptr mk41::CCmd*>(g_base + OFF_CMD);
    cmd->op = static_cast<uint8_t>(mk41::CCmdOp::AG_FUSED_ATOMIC);
    cmd->dirs = 3;
    cmd->range_e = (CCL_MODE == 0) ? RANGE_E : 0;
    cmd->range_w = (CCL_MODE == 0) ? RANGE_W : 0;
    cmd->dst_x = static_cast<uint8_t>(g_myxy & 0xFF);
    cmd->dst_y = static_cast<uint8_t>((g_myxy >> 8) & 0xFF);
    cmd->flags = static_cast<uint16_t>(vsrc);
    cmd->dst_addr = dst;
    cmd->src_addr = stage;
    cmd->len = bytes;
    cmd->sem_addr = cnt_addr;
    cmd->sem_inc = 1;
    cmd->seq = g_wr;
    const uint32_t slot = g_p * RING_SLOTS + (g_wr & (RING_SLOTS - 1));
    noc_async_write(g_base + OFF_CMD, noc_xy(g_cxy, g_base + OFF_RING + slot * CMD_BYTES), CMD_BYTES);
    noc_async_write_barrier();   // payload + command are in C's L1 before WR moves
    noc_semaphore_inc(noc_xy(g_cxy, g_base + WR_BASE + 16 * g_p), 1);
    noc_async_atomic_barrier();
    g_wr = g_wr + 1;
    return W_OK;
}

#if CCL_TIER_S
__attribute__((noinline)) uint32_t post_fast(uint32_t src, uint32_t dst, uint32_t bytes, uint32_t cnt_addr) {
    WaitOut w;
    const uint32_t st = wait_ge(g_base + OFF_CREDIT, g_wr - 1, g_base + OFF_TERM, g_bound, &w);
    if (w.spins > g_rec[R_CREDIT_SPINS]) {
        g_rec[R_CREDIT_SPINS] = w.spins;
    }
    if (st != W_OK) {
        return st;
    }
    const uint32_t stage = g_base + g_stage + (g_wr & 1) * g_stage_slot;
    noc_async_write(src, noc_xy(g_cxy, stage), bytes);
    volatile tt_l1_ptr mk41::CCmd* cmd = reinterpret_cast<volatile tt_l1_ptr mk41::CCmd*>(g_base + OFF_CMD);
    cmd->dst_addr = dst;
    cmd->src_addr = stage;
    cmd->sem_addr = cnt_addr;
    cmd->seq = g_wr;
    const uint32_t slot = g_p * RING_SLOTS + (g_wr & (RING_SLOTS - 1));
    noc_async_write(g_base + OFF_CMD, noc_xy(g_cxy, g_base + OFF_RING + slot * CMD_BYTES), CMD_BYTES);
    noc_async_write_barrier();
    noc_semaphore_inc(noc_xy(g_cxy, g_base + WR_BASE + 16 * g_p), 1);
    g_wr = g_wr + 1;
    return W_OK;
}
#endif
}  // namespace

void kernel_main() {
    CCL_TAG_FN();
    g_base = get_arg_val<uint32_t>(PA_BASE);
    g_me = get_arg_val<uint32_t>(PA_ME);
    g_p = get_arg_val<uint32_t>(PA_P);
    g_cxy = get_arg_val<uint32_t>(PA_CXY);
    g_myxy = get_arg_val<uint32_t>(PA_MYXY);
    const uint32_t niter = get_arg_val<uint32_t>(PA_NITER);
    const uint32_t iter0 = get_arg_val<uint32_t>(PA_ITER0);
    const uint32_t go_target = get_arg_val<uint32_t>(PA_GO);
    g_wr = get_arg_val<uint32_t>(PA_WR);
    uint32_t tgt[2] = {get_arg_val<uint32_t>(PA_CNT0), get_arg_val<uint32_t>(PA_CNT1)};
    g_bound = (static_cast<uint64_t>(get_arg_val<uint32_t>(PA_DEAD_HI)) << 32) | get_arg_val<uint32_t>(PA_DEAD_LO);
    const uint32_t drop = get_arg_val<uint32_t>(PA_DROP);
    const uint32_t kind = get_arg_val<uint32_t>(PA_KIND);
    const uint32_t chunk = get_arg_val<uint32_t>(PA_CHUNK);
    const uint32_t nsizes = get_arg_val<uint32_t>(PA_NSIZES);
    const uint32_t slot_b = get_arg_val<uint32_t>(PA_SLOT);
    g_stage = get_arg_val<uint32_t>(PA_STAGE);
    g_stage_slot = get_arg_val<uint32_t>(PA_STAGE_SLOT);
    (void)kind;
    (void)nsizes;

    g_rec = l1w(g_base + OFF_REC);
    for (uint32_t i = R_STAGE; i < REC_WORDS; ++i) {
        g_rec[i] = 0;
    }
    g_rec[R_MAGIC] = REC_MAGIC;
    g_rec[R_CHIP] = g_me;
    g_rec[R_ROLE] = (CCL_ROLE == 0) ? ROLE_H : ROLE_G;
    g_rec[R_MODE] = CCL_MODE;
    g_rec[R_T0] = static_cast<uint32_t>(get_timestamp());
    g_rec[R_STAGE] = ST_GO_WAIT;
    WaitOut w;
    uint32_t status = STATUS_OK;
    uint32_t st = W_OK;

#if CCL_TIER_S
    if (kind >= KIND_BENCH) {
        const uint32_t bytes = (CCL_ROLE == 0) ? SLOT_H : get_arg_val<uint32_t>(PA_SIZE0);
        const uint32_t nch = (bytes + chunk - 1) / chunk;
        for (uint32_t par = 0; par < 2; ++par) {
            const uint32_t own = g_base + OFF_LAND + (par * N_CHIPS + g_me) * slot_b;
#if CCL_ROLE == 0
            const bool cancel = (par == 1) || (kind == KIND_BENCH_CANCEL);
            const uint32_t ssrc = (cancel && g_me >= 4) ? g_me - 4 : g_me;
            const uint32_t sign = (cancel && g_me >= 4) ? 0x80000000u : 0u;
            gen_h(own, bytes, seed_of(RG_H, iter0 + par, ssrc, g_p), sign);
#else
            gen_g(own, bytes, seed_of(RG_G, iter0 + par, g_me, g_p));
#endif
        }
        volatile tt_l1_ptr mk41::CCmd* cmd = reinterpret_cast<volatile tt_l1_ptr mk41::CCmd*>(g_base + OFF_CMD);
        cmd->op = static_cast<uint8_t>(mk41::CCmdOp::AG_FUSED_ATOMIC);
        cmd->dirs = 3;
        cmd->range_e = (CCL_MODE == 0) ? RANGE_E : 0;
        cmd->range_w = (CCL_MODE == 0) ? RANGE_W : 0;
        cmd->dst_x = static_cast<uint8_t>(g_myxy & 0xFF);
        cmd->dst_y = static_cast<uint8_t>((g_myxy >> 8) & 0xFF);
        cmd->flags = static_cast<uint16_t>(g_me);
        cmd->len = bytes;
        cmd->sem_inc = 1;
#if CCL_ROLE == 0
        push_ctrl(CTRL_STOP + niter);
#endif
        st = wait_ge(g_base + OFF_GO, go_target, g_base + OFF_TERM, g_bound, &w);
        g_rec[R_GO_SPINS] = w.spins;
        const uint64_t t_go64 = get_timestamp();
        g_rec[R_T_GO] = static_cast<uint32_t>(t_go64);
        g_rec[R_T_GO_HI] = static_cast<uint32_t>(t_go64 >> 32);
        if (st != W_OK) {
            status = (st == W_TERM) ? STATUS_TERM : STATUS_DEAD;
            g_rec[st == W_TERM ? R_TERM_AT : R_DEAD_TAG] = ST_GO_WAIT;
        }
        g_rec[R_STAGE] = ST_RUN;
        uint32_t t_prev = static_cast<uint32_t>(t_go64);
        uint32_t nsamp = 0, rhash = FNV_BASIS;
        const uint32_t smask = (niter >= 131072u) ? 63u : ((niter >= 16384u) ? 7u : 0u);
        volatile tt_l1_ptr uint32_t* samps = l1w(g_base + (CCL_ROLE == 0 ? OFF_SAMPLES_H : OFF_SAMPLES_G));

        for (uint32_t i = 0; i < niter && status == STATUS_OK; ++i) {
            const uint32_t par = i & 1;
            const uint32_t land = g_base + OFF_LAND + par * N_CHIPS * slot_b;
            const uint32_t own = land + g_me * slot_b;
            const uint32_t cnt = g_base + (par ? OFF_CNT1 : OFF_CNT0);
            st = post_fast(own, own, bytes, cnt);
            if (st != W_OK) {
                status = (st == W_TERM) ? STATUS_TERM : STATUS_DEAD;
                g_rec[st == W_TERM ? R_TERM_AT : R_DEAD_TAG] = ST_WAIT_CREDIT;
                break;
            }
            tgt[par] = tgt[par] + N_REMOTE * nch;
            g_rec[R_STAGE] = ST_WAIT_LAND;
            st = wait_ge(cnt, tgt[par], g_base + OFF_TERM, g_bound, &w);
            if (st != W_OK) {
                status = (st == W_TERM) ? STATUS_TERM : STATUS_DEAD;
                g_rec[st == W_TERM ? R_TERM_AT : R_DEAD_TAG] = ST_WAIT_LAND;
                break;
            }
            g_rec[R_STAGE] = ST_RUN;
#if CCL_ROLE == 0
            cb_reserve_back(CB_LAND, N_CHIPS);
            cb_push_back(CB_LAND, N_CHIPS);
            g_rec[R_STAGE] = ST_WAIT_OUT;
            const uint64_t t0 = get_timestamp();
            uint32_t spins = 0;
            bool dead = false;
            while (!cb_pages_available_at_front(CB_OUT, 1)) {
                if ((++spins & 63) == 0 && get_timestamp() - t0 > g_bound) {
                    dead = true;
                    break;
                }
            }
            if (spins > g_rec[R_OUT_SPINS]) {
                g_rec[R_OUT_SPINS] = spins;
            }
            if (dead) {
                status = STATUS_DEAD;
                g_rec[R_DEAD_TAG] = ST_WAIT_OUT;
                break;
            }
            const uint32_t out = get_read_ptr(CB_OUT);
            rhash = (rhash ^ l1w(out)[i & 1023u]) * FNV_PRIME;
            if (i >= niter - 2) {
                copy_words(g_base + OFF_RES + par * SLOT_H, out, SLOT_H);
            }
            cb_pop_front(CB_OUT, 1);
            g_rec[R_STAGE] = ST_RUN;
#else
            const uint32_t rchip = ((i + g_me) & 7u) == g_me ? ((g_me + 1u) & 7u) : ((i + g_me) & 7u);
            rhash = (rhash ^ l1w(land + rchip * slot_b)[(i >> 1) & ((bytes >> 2) - 1u)]) * FNV_PRIME;
#endif
            const uint32_t t_now = static_cast<uint32_t>(get_timestamp());
            const uint32_t dt = t_now - t_prev;
            t_prev = t_now;
            if (i >= 64u && ((i - 64u) & smask) == 0 && nsamp < NSAMP_MAX) {
                samps[nsamp++] = dt;
            }
            g_rec[R_ITERS] = i + 1;
        }
        const uint64_t t_end64 = get_timestamp();
        g_rec[R_T_END] = static_cast<uint32_t>(t_end64);
        g_rec[R_T_END_HI] = static_cast<uint32_t>(t_end64 >> 32);
        g_rec[R_NSAMP] = nsamp;
        g_rec[R_HASH] = rhash;
        if (status == STATUS_OK) {
            for (uint32_t par = 0; par < 2; ++par) {
                const uint32_t land = g_base + OFF_LAND + par * N_CHIPS * slot_b;
                volatile tt_l1_ptr uint32_t* row = l1w(g_base + OFF_ROWS + par * ROW_WORDS * 4);
                for (uint32_t s = 0; s < N_CHIPS; ++s) {
                    row[s] = fnv_words(land + s * slot_b, bytes);
                }
#if CCL_ROLE == 0
                row[8] = fnv_words(g_base + OFF_RES + par * SLOT_H, SLOT_H);
                row[W_FLAGS] = F_POSTED | F_WAITED | F_SUMMED;
#else
                row[8] = bytes;
                row[W_FLAGS] = F_POSTED | F_WAITED;
#endif
                row[W_TARGET] = tgt[par];
                row[W_RELEASE] = tgt[par];
            }
        }
    } else
#endif
    {
    st = wait_ge(g_base + OFF_GO, go_target, g_base + OFF_TERM, g_bound, &w);
    g_rec[R_GO_SPINS] = w.spins;
    const uint64_t t_go64 = get_timestamp();
    g_rec[R_T_GO] = static_cast<uint32_t>(t_go64);
#if CCL_TIER_S
    g_rec[R_T_GO_HI] = static_cast<uint32_t>(t_go64 >> 32);
#endif
    if (st != W_OK) {
        status = (st == W_TERM) ? STATUS_TERM : STATUS_DEAD;
        g_rec[st == W_TERM ? R_TERM_AT : R_DEAD_TAG] = ST_GO_WAIT;
    }
    g_rec[R_STAGE] = ST_RUN;
    for (uint32_t i = 0; i < niter && status == STATUS_OK; ++i) {
        const uint32_t k = iter0 + i, par = i & 1;
#if CCL_ROLE == 0
        const uint32_t bytes = SLOT_H;
        const uint32_t sign_of_cancel = 0x80000000u;
#else
        const uint32_t bytes = get_arg_val<uint32_t>(PA_SIZE0 + (k % nsizes));
#endif
        const uint32_t nch = (bytes + chunk - 1) / chunk;
        const uint32_t land = g_base + OFF_LAND + par * N_CHIPS * slot_b;
        const uint32_t cnt = g_base + (par ? OFF_CNT1 : OFF_CNT0);
        volatile tt_l1_ptr uint32_t* row = l1w(g_base + OFF_ROWS + i * ROW_WORDS * 4);
        row[W_FLAGS] = 0;
        row[W_CSPINS] = 0;

        // 1. own payload straight into my own landing slot
        const uint32_t own = land + g_me * slot_b;
#if CCL_ROLE == 0
        const uint32_t ssrc = (kind == KIND_CANCEL && g_me >= 4) ? g_me - 4 : g_me;
        gen_h(own, bytes, seed_of(RG_H, k, ssrc, g_p), (kind == KIND_CANCEL && g_me >= 4) ? sign_of_cancel : 0u);
#else
        gen_g(own, bytes, seed_of(RG_G, k, g_me, g_p));
#endif
        // 2. post through C (fabric: one command, C multicasts it to the 7 others; loopback: 7 virtual sources)
        if (k == drop) {
            row[W_FLAGS] = row[W_FLAGS] | F_DROPPED;
        } else {
#if CCL_MODE == 0
            st = post(own, own, bytes, cnt, g_me, row);
#else
            st = W_OK;
            for (uint32_t v = 0; v < N_CHIPS && st == W_OK; ++v) {
                if (v == g_me) {
                    continue;
                }
#if CCL_ROLE == 0
                const uint32_t vs = (kind == KIND_CANCEL && v >= 4) ? v - 4 : v;
                gen_h(g_base + OFF_SCR, bytes, seed_of(RG_H, k, vs, g_p),
                      (kind == KIND_CANCEL && v >= 4) ? sign_of_cancel : 0u);
#else
                gen_g(g_base + OFF_SCR, bytes, seed_of(RG_G, k, v, g_p));
#endif
                st = post(g_base + OFF_SCR, land + v * slot_b, bytes, cnt, v, row);
            }
#endif
            if (st != W_OK) {
                status = (st == W_TERM) ? STATUS_TERM : STATUS_DEAD;
                g_rec[st == W_TERM ? R_TERM_AT : R_DEAD_TAG] = ST_WAIT_CREDIT;
                row[W_FLAGS] = row[W_FLAGS] | (st == W_TERM ? F_TERM : F_DEAD);
                break;
            }
            row[W_FLAGS] = row[W_FLAGS] | F_POSTED;
        }

        // 3. wait for the 7 other chips' packets (free-running counter per parity, wrap-safe)
        tgt[par] = tgt[par] + N_REMOTE * nch;
        row[W_TARGET] = tgt[par];
        g_rec[R_STAGE] = ST_WAIT_LAND;
        st = wait_ge(cnt, tgt[par], g_base + OFF_TERM, g_bound, &w);
        row[W_CNT0] = w.first;
        row[W_RELEASE] = w.last;
        row[W_SPINS] = w.spins;
        row[W_T] = static_cast<uint32_t>(get_timestamp());
        if (st != W_OK) {
            status = (st == W_TERM) ? STATUS_TERM : STATUS_DEAD;
            g_rec[st == W_TERM ? R_TERM_AT : R_DEAD_TAG] = ST_WAIT_LAND;
            row[W_FLAGS] = row[W_FLAGS] | (st == W_TERM ? F_TERM : F_DEAD);
            break;
        }
        row[W_FLAGS] = row[W_FLAGS] | F_WAITED;
        g_rec[R_STAGE] = ST_RUN;

        // 4. verify-by-hash every slot (the host compares with its generator), then (H) the fixed-order SFPU sum
        for (uint32_t s = 0; s < N_CHIPS; ++s) {
            row[s] = fnv_words(land + s * slot_b, bytes);
        }
#if CCL_ROLE == 0
        push_ctrl(CTRL_SUM);
        cb_reserve_back(CB_LAND, N_CHIPS);
        cb_push_back(CB_LAND, N_CHIPS);   // the 8 landed tiles ARE the CB pages (parity i & 1 = pages 8 * par ..)
        g_rec[R_STAGE] = ST_WAIT_OUT;
        const uint64_t t0 = get_timestamp();
        uint32_t spins = 0;
        bool dead = false;
        while (!cb_pages_available_at_front(CB_OUT, 1)) {
            if ((++spins & 63) == 0 && get_timestamp() - t0 > g_bound) {
                dead = true;
                break;
            }
        }
        if (spins > g_rec[R_OUT_SPINS]) {
            g_rec[R_OUT_SPINS] = spins;
        }
        if (dead) {
            status = STATUS_DEAD;
            g_rec[R_DEAD_TAG] = ST_WAIT_OUT;
            row[W_FLAGS] = row[W_FLAGS] | F_DEAD;
            break;
        }
        const uint32_t out = get_read_ptr(CB_OUT);
        row[8] = fnv_words(out, SLOT_H);
        copy_words(g_base + OFF_RES + par * SLOT_H, out, SLOT_H);
        cb_pop_front(CB_OUT, 1);
        row[W_FLAGS] = row[W_FLAGS] | F_SUMMED;
        g_rec[R_STAGE] = ST_RUN;
#else
        row[8] = bytes;
#endif
        g_rec[R_ITERS] = i + 1;
    }
    }

    // ---- finish: stop the TRISCs, wait until C executed every command I posted, tell C I am done
    g_rec[R_STAGE] = ST_FINISH;
#if CCL_ROLE == 0
    push_ctrl(CTRL_STOP);
#endif
    if (status == STATUS_OK) {
        st = wait_ge(g_base + OFF_CREDIT, g_wr, g_base + OFF_TERM, g_bound, &w);
        if (st != W_OK) {
            status = (st == W_TERM) ? STATUS_TERM : STATUS_DEAD;
            g_rec[st == W_TERM ? R_TERM_AT : R_DEAD_TAG] = ST_FINISH;
        }
    }
    noc_semaphore_inc(noc_xy(g_cxy, g_base + OFF_LDONE), 1);
    noc_async_atomic_barrier();
    invalidate_l1_cache();
    g_rec[R_WR] = g_wr;
    g_rec[R_CREDIT] = l1w(g_base + OFF_CREDIT)[0];
    g_rec[R_STATUS] = status;
#if CCL_TIER_S
    if (kind < KIND_BENCH) {
        const uint64_t t_end64 = get_timestamp();
        g_rec[R_T_END] = static_cast<uint32_t>(t_end64);
        g_rec[R_T_END_HI] = static_cast<uint32_t>(t_end64 >> 32);
    }
#else
    g_rec[R_T_END] = static_cast<uint32_t>(get_timestamp());
#endif
    g_rec[R_STAGE] = ST_CLOSED;
    g_rec[R_DONE] = DONE_MAGIC;
}
