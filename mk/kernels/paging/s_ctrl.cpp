// SPDX-License-Identifier: Apache-2.0
// mk41 decode megakernel core kernel #7: the S-CORE EXPERT-CACHE CONTROLLER (Wormhole b0, tt-metal v0.81; stage
// k14_paging_sim). BRISC (RISCV_0) on NOC0, persistent: it leaves on a STOP doorbell (host word ctrl[C_STOP]), a STOP
// token record, an ERROR (halt) or the deadman (one wait longer than `deadman` cycles).
//
// ROLES (cfg CF_ROLE; one binary, the program puts it on every S cell):
//   S_PRIMARY (the IO chip's S core, DESIGN 3.6): makes the decisions, sends HELLO / REQUEST / CONSUMED / TIMEOUT /
//     ERROR / STOPPED records through the IO core's L1 ring (I5: the IO core is the D2H socket's only sender;
//     k14_layout.hpp line formats), dispatches WORK ORDERS to the MoE consumer cores and READY masks as slots land.
//   S_REPLICA (another chip's S core): the same decisions on the same token stream, silent (no records, no
//     consumers); it polls its own READY array (the host writes READY to every chip), and takes READY w2 (req_seq)
//     from the record it accepts, since only the IO chip knows record sequence numbers.
// PER TOKEN: token record via an H2D socket (ttsim: MockH2D, T023) with the routes in the S core's route ring
//   (TOK_F_ROUTES), sample-before-ack (T010: record + route table copied, then CRC/seq/range/distinct-pick checks).
// PER LAYER L: pc_layer() (pc_policy.h: resolve pool L's prefetches -> PROMOTE / CANCEL, picks -> hit / miss with
//   pinned victims, prefetch top-p of L+1 at the LRU tail) -> REQUEST pages (13 entries + CRC each) -> work-order
//   block to the consumers (hits ready at once, after the stale-READY recheck) -> READY poll of every waited slot
//   (gen -> xor (torn: retry torn_max polls, then ERR_TAG_XOR) -> tag + req_seq (ERR_TAG_MISMATCH); no READY within
//   timeout -> TIMEOUT record + one more window -> ERR_TIMEOUT_ABORT) -> pc_commit + READY mask update -> wait for
//   every consumer's done line (the AR2(L) stand-in: pool L is read only inside layer L, I1) -> CONSUMED records.
// PER TOKEN END: every hash_every tokens the FULL table hash is exchanged with every S core (I6 stand-in for the
//   64-token hash all-gather: one 16 B line per peer, double-buffered by epoch parity) -> mismatch ERR_DIR_HASH;
//   then incremental == full (else ERR_INVARIANT: the tables changed outside the policy); every check_every tokens
//   pc_check(idle) (else ERR_INVARIANT). Each checkpoint is logged (token, full hash, incremental hash, steps).
// EXIT: primary: STOP lines to the consumers, wait their exit lines, STOPPED record, wait until the IO core forwarded
//   the ring, STOP line to the IO core. Every role: final hashes, canary check, ctrl[C_STATE] = STATE_DONE.
// CBs: none. Semaphores: none (single-writer words + self-validating 16 B lines, DESIGN 4.7). NoC: NOC0 only.
// RUNTIME ARGS: [0] ctrl block (CTRL_WORDS u32) [1] cfg block (k14_layout.hpp CF_*; every region address is there).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"
#include "../paging_proto.hpp"
#include "../../engine/plan/mk41_plan.h"
#include "k14_layout.hpp"
#include "pc_policy.h"

using namespace mkp;
using namespace k14;

#ifndef READY_STRIDE_W
#define READY_STRIDE_W 4u
#endif

namespace {

static_assert(sizeof(mk41::WorkOrderBlock) == 128 && sizeof(mk41::WorkOrder) == 16, "plan WorkOrderBlock layout");
static_assert(sizeof(pc_out_t) == 4 * (1 + 2 * PC_MAX_ENT + 1 + 3 * PC_MAX_K + 5), "pc_out_t layout");

typedef volatile tt_l1_ptr uint32_t* vp32;

struct G {
    vp32 ctrl;
    vp32 cfg;
    pc_t pc;
    pc_out_t* out;
    vp32 tok;
    vp32 rec;
    vp32 line;  // 4 staging lines: [0] ring WR, [1] wo line, [2] ready line, [3] hash line / stop line
    vp32 wo;
    vp32 ready;
    uint32_t* rseq;
    vp32 pend;
    vp32 hland;
    vp32 hlog;
    vp32 cland;
    vp32 cexit;
    vp32 iord;
    vp32 rring;
    uint16_t* route;
    uint32_t rec_l1, line_l1, wo_l1, hland_l1;
    SocketReceiverInterface h2d;
    uint32_t role, primary, index, ns, ncons, nl, ne, k, p, nslot, key, timeout, torn_max, flags;
    uint32_t hash_every, check_every, route_slots, route_words, ring_n, hlog_n;
    uint32_t io_xy, io_ring, io_ctl, io_ctrl, cons_wo, cons_woline, cons_rdy, cons_ctrl;
    uint64_t deadman;
    uint32_t rec_seq, ring_wr, tok_seq, token, step, reason, err, spin, epoch, tokens, ready_mask, nlog;
    uint32_t ca[PC_MAX_K], cb[PC_MAX_K], lat[PC_MAX_K];
};

inline uint32_t ts32() { return static_cast<uint32_t>(get_timestamp()); }
inline bool stop_rung(G& g) { return g.ctrl[C_STOP] == STOP_MAGIC; }
inline uint64_t noc_at(uint32_t xy, uint32_t addr) { return get_noc_addr(xy >> 16, xy & 0xFFFFu, addr); }
inline uint32_t words_crc(const uint32_t* w, uint32_t n) {
    uint32_t h = CRC_SEED;
    for (uint32_t i = 0; i < n; i++) {
        h = rotl(h ^ w[i], 5) + 0x9E3779B9u;
    }
    return h;
}
inline uint32_t hash_line_xor(uint32_t ep, uint32_t h, uint32_t idx, uint32_t key) {
    return ep ^ rotl(h, 9) ^ idx ^ key ^ HASH_SALT;
}

inline void clear_payload(G& g, uint32_t from) {
    for (uint32_t i = from; i < REC_CRC_W; i++) {
        g.rec[i] = 0;
    }
}

// Header + CRC on the staged record, then one ring slot of the IO core + its WR line. Credit = the IO core's RD line.
// honor_stop: give up when the STOP doorbell rings (in the token loop); finish() passes false (bounded by deadman).
bool ring_push(G& g, uint32_t kind, uint32_t w4, bool honor_stop) {
    if (!g.primary) {
        return true;
    }
    const uint32_t t0 = ts32();
    vp32 r = g.rec;
    r[0] = REC_MAGIC;
    r[1] = kind;
    r[2] = g.rec_seq + 1;
    r[3] = g.token;
    r[4] = w4;
    r[REC_CRC_W] = rec_crc(r);
    const uint64_t tw = get_timestamp();
    uint32_t it = 0;
    bool waited = false;
    while (true) {
        const uint32_t rd = g.iord[0];
        if (g.iord[1] == ~rd && g.ring_wr - rd < g.ring_n) {
            break;
        }
        if (!waited) {
            waited = true;
            g.ctrl[C_D2H_BLOCKED] = kind;
        }
        if (((++it) & 63u) == 0) {
            if (get_timestamp() - tw > g.deadman || (honor_stop && stop_rung(g))) {
                g.ctrl[C_D2H_BLOCKED] = 0;
                g.ctrl[C_D2H_DROPS] = g.ctrl[C_D2H_DROPS] + 1;
                return false;
            }
        }
    }
    if (waited) {
        g.ctrl[C_D2H_BLOCKED] = 0;
        g.ctrl[C_D2H_WAITS] = g.ctrl[C_D2H_WAITS] + 1;
    }
    noc_async_write(g.rec_l1, noc_at(g.io_xy, g.io_ring + (g.ring_wr & (g.ring_n - 1u)) * REC_BYTES), REC_BYTES);
    noc_async_write_barrier();  // the record landed before the WR line can show it
    const uint32_t wr = g.ring_wr + 1;
    g.line[0] = wr;
    g.line[1] = ~wr;
    g.line[2] = 0;
    g.line[3] = 0;
    noc_async_write(g.line_l1, noc_at(g.io_xy, g.io_ctl), 16);
    noc_async_write_barrier();
    g.ring_wr = wr;
    g.rec_seq++;
    g.ctrl[C_RECORDS] = g.rec_seq;
    const uint32_t occ = g.ring_wr - g.iord[0];
    if (occ > g.ctrl[KC_RING_MAX]) {
        g.ctrl[KC_RING_MAX] = occ;
    }
    g.ctrl[KC_REC_CYC] = g.ctrl[KC_REC_CYC] + (ts32() - t0);
    return true;
}

// A record could not be sent: the STOP doorbell (a clean stop) or the ring stayed full for the deadman (host gone).
bool fail_d2h(G& g) {
    if (!g.reason) {
        if (stop_rung(g)) {
            g.reason = X_STOP_DOORBELL;
        } else {
            g.err = ERR_D2H_STALL;
            g.reason = X_ERROR;
            g.ctrl[C_ERRCODE] = ERR_D2H_STALL;
        }
    }
    return false;
}

// ERROR record (halts the run): what was seen + the slot's expected tag + 2 detail words.
void error_record(G& g, uint32_t code, uint32_t s, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t d1,
                  uint32_t d2) {
    g.err = code;
    g.reason = X_ERROR;
    g.ctrl[C_ERRCODE] = code;
    g.ctrl[C_ERRSLOT] = s;
    g.ctrl[KC_ERRA] = d1;
    g.ctrl[KC_ERRB] = d2;
    if (!g.primary) {
        return;
    }
    vp32 r = g.rec;
    const bool ok = s < g.nslot;
    const uint32_t* rr = ok ? g.pc.rec + s * PC_REC_WORDS : nullptr;
    r[5] = code;
    r[6] = s;
    r[7] = ok ? (rr[1] & 0xFFFFu) : 0;
    r[8] = ok ? ((pc_lay(rr[0]) << 16) | pc_exp(rr[0])) : 0;
    r[9] = ok ? g.rseq[s] : 0;
    r[10] = w0;
    r[11] = w1;
    r[12] = w2;
    r[13] = w3;
    r[14] = d1;
    r[15] = d2;
    clear_payload(g, 16);
    ring_push(g, R_ERROR, ok ? pc_lay(rr[0]) : 0, false);
}

void policy_error(G& g, uint32_t e) {
    const uint32_t code = e == PC_ERR_NO_VICTIM ? ERR_NO_VICTIM : (e == PC_ERR_CONFIG ? ERR_CONFIG : ERR_INVARIANT);
    error_record(g, code, 0xFFFFu, e, g.pc.err_a, g.pc.err_b, g.pc.n_ops, (e << 16) | g.pc.err_a, g.pc.err_b);
}

// Token wait. 1 = record + route table copied (and acked), 0 = STOP doorbell, -1 = deadman.
int wait_token(G& g) {
    const uint64_t t0 = get_timestamp();
    const uint32_t c0 = ts32();
    uint32_t it = 0;
    while (!socket_wait_for_pages(g.h2d, 1, 1)) {
        if (((++it) & 63u) == 0) {
            if (stop_rung(g)) {
                return 0;
            }
            if (get_timestamp() - t0 > g.deadman) {
                return -1;
            }
        }
    }
    g.spin += it;
    vp32 src = reinterpret_cast<vp32>(g.h2d.read_ptr);
    for (uint32_t i = 0; i < REC_WORDS; i++) {
        g.tok[i] = src[i];
    }
    const uint32_t slot = g.tok[REC_PAYLOAD0];
    if (g.tok[0] == TOK_MAGIC && g.tok[1] == TOK_TOKEN && slot < g.route_slots) {
        vp32 rs = g.rring + slot * g.route_words;
        uint32_t* d = reinterpret_cast<uint32_t*>(g.route);
        for (uint32_t i = 0; i < g.route_words; i++) {
            d[i] = rs[i];
        }
    }
    socket_pop_pages(g.h2d, 1);
    socket_notify_sender(g.h2d);  // ack only after both copies (T010)
    g.ctrl[KC_TOK_CYC] = g.ctrl[KC_TOK_CYC] + (ts32() - c0);
    return 1;
}

// 0 = record OK; else a detail code for ERR_TOKEN_BAD.
uint32_t check_token(G& g) {
    vp32 t = g.tok;
    if (t[0] != TOK_MAGIC) {
        return 1;
    }
    if (rec_crc(t) != t[REC_CRC_W]) {
        return 2;
    }
    if (t[2] != g.tok_seq + 1) {
        return 3;
    }
    if (t[1] == TOK_STOP) {
        return 0;
    }
    if (t[1] != TOK_TOKEN) {
        return 4;
    }
    const uint32_t w4 = t[4];
    if ((w4 & 0xFFu) != g.nl || ((w4 >> 8) & 0xFFu) != g.k || ((w4 >> 16) & 0xFFu) != g.p ||
        !((w4 >> 24) & TOK_F_ROUTES)) {
        return 5;
    }
    if (t[REC_PAYLOAD0] >= g.route_slots) {
        return 8;
    }
    if (words_crc(reinterpret_cast<const uint32_t*>(g.route), g.route_words) != t[REC_PAYLOAD0 + 1]) {
        return 9;
    }
    for (uint32_t L = 0; L < g.nl; L++) {
        const uint16_t* pk = g.route + L * g.k;
        for (uint32_t j = 0; j < g.k; j++) {
            if (pk[j] >= g.ne) {
                return 6;
            }
            for (uint32_t i = 0; i < j; i++) {
                if (pk[i] == pk[j]) {
                    return 7;
                }
            }
        }
    }
    const uint16_t* pr = g.route + g.nl * g.k;
    for (uint32_t i = 0; i < g.nl * g.p; i++) {
        if (pr[i] >= g.ne) {
            return 6;
        }
    }
    return 0;
}

// Work-order block (mk41_plan.h WorkOrderBlock layout) + its line to every consumer.
void post_wo(G& g, uint32_t L) {
    const uint32_t seq = g.step + 1;
    vp32 w = g.wo;
    const uint16_t* picks = g.route + L * g.k;
    w[0] = seq;
    w[1] = L | (g.k << 16);
    w[2] = g.token;
    w[3] = g.pc.hash;
    for (uint32_t j = 0; j < WO_ORDERS; j++) {
        const uint32_t b = 4 + 4 * j;
        if (j < g.k) {
            w[b] = seq;
            w[b + 1] = L | (j << 8) | (WO_KIND_ROUTED << 16) | (WO_FMT_MX << 24);
            w[b + 2] = g.out->pick_slot[j] | (static_cast<uint32_t>(picks[j]) << 16);
            w[b + 3] = 0;
        } else {
            w[b] = w[b + 1] = w[b + 2] = w[b + 3] = 0;
        }
    }
    for (uint32_t c = 0; c < g.ncons; c++) {
        noc_async_write(g.wo_l1, noc_at(g.cfg[CF_CONS_XY0 + c], g.cons_wo), 128);
    }
    noc_async_write_barrier();
    vp32 l = g.line + 4;
    l[0] = seq;
    l[1] = g.k;
    l[2] = ~seq;
    l[3] = WO_MAGIC;
    for (uint32_t c = 0; c < g.ncons; c++) {
        noc_async_write(g.line_l1 + 16, noc_at(g.cfg[CF_CONS_XY0 + c], g.cons_woline), 16);
    }
    noc_async_write_barrier();
    g.ctrl[KC_WO] = g.ctrl[KC_WO] + 1;
}

void post_ready(G& g) {
    noc_async_writes_flushed();  // the previous ready line has left the staging line
    const uint32_t seq = g.step + 1, m = g.ready_mask;
    vp32 l = g.line + 8;
    l[0] = seq;
    l[1] = m;
    l[2] = ~m;
    l[3] = seq ^ RDY_MAGIC;
    for (uint32_t c = 0; c < g.ncons; c++) {
        noc_async_write(g.line_l1 + 32, noc_at(g.cfg[CF_CONS_XY0 + c], g.cons_rdy), 16);
    }
    noc_async_writes_flushed();
}

bool push_timeout(G& g, uint32_t s, uint32_t n) {
    vp32 r = g.rec;
    const uint32_t* rr = g.pc.rec + s * PC_REC_WORDS;
    r[5] = s;
    r[6] = rr[1] & 0xFFFFu;
    r[7] = (pc_lay(rr[0]) << 16) | pc_exp(rr[0]);
    r[8] = g.rseq[s];
    r[9] = n;
    clear_payload(g, 10);
    return ring_push(g, R_TIMEOUT, pc_lay(rr[0]), true);
}

// Poll READY of every pending slot until all landed. false = the run stops (g.reason set).
bool wait_pending(G& g, uint32_t npend) {
    uint64_t t_wait = get_timestamp();
    const uint32_t c0 = ts32();
    uint32_t it = 0;
    while (npend) {
        uint32_t i = 0;
        while (i < npend) {
            vp32 pe = g.pend + PEND_WORDS * i;
            const uint32_t s = pe[0];
            vp32 r = g.ready + READY_STRIDE_W * ((g.flags & F_READY_MOD256) ? (s & 255u) : s);
            const uint32_t* rr = g.pc.rec + s * PC_REC_WORDS;
            const uint32_t gen = rr[1] & 0xFFFFu;
            const uint32_t w0 = r[0];
            if (w0 == gen && (!(g.flags & F_READY_MOD256) || (r[1] >> 16) == pc_lay(rr[0]))) {
                const uint32_t w1 = r[1], w2 = r[2], w3 = r[3];
                if (w3 != ready_xor(w0, w1, w2, g.key)) {  // torn (still landing) or corrupt
                    g.ctrl[C_TORN] = g.ctrl[C_TORN] + 1;
                    pe[2] = pe[2] + 1;
                    if (pe[2] > g.torn_max) {
                        error_record(g, ERR_TAG_XOR, s, w0, w1, w2, w3, 0, 0);
                        return false;
                    }
                    i++;
                    continue;
                }
                const uint32_t tag = (pc_lay(rr[0]) << 16) | pc_exp(rr[0]);
                if (w1 != tag || (g.primary && w2 != g.rseq[s])) {
                    error_record(g, ERR_TAG_MISMATCH, s, w0, w1, w2, w3, 1, 0);
                    return false;
                }
                if (!g.primary) {
                    g.rseq[s] = w2;
                }
                const uint32_t ce = pc_commit(&g.pc, s);
                if (ce) {
                    policy_error(g, ce);
                    return false;
                }
                const uint32_t j = pe[5];
                g.lat[j] = ts32() - pe[4];
                if (g.lat[j] > g.ctrl[C_LAT_MAX]) {
                    g.ctrl[C_LAT_MAX] = g.lat[j];
                }
                g.ctrl[C_LAT_SUM] = g.ctrl[C_LAT_SUM] + g.lat[j];
                g.ready_mask |= 1u << j;
                if (g.ncons) {
                    post_ready(g);
                }
                npend--;
                if (i != npend) {
                    vp32 last = g.pend + PEND_WORDS * npend;
                    for (uint32_t w = 0; w < PEND_WORDS; w++) {
                        pe[w] = last[w];
                    }
                }
                t_wait = get_timestamp();
                continue;  // entry i now holds the moved entry
            }
            if (ts32() - pe[1] > g.timeout) {
                if (pe[3] == 0) {
                    pe[3] = 1;
                    pe[1] = ts32();
                    g.ctrl[C_TIMEOUTS] = g.ctrl[C_TIMEOUTS] + 1;
                    if (!push_timeout(g, s, 1)) {
                        return fail_d2h(g);
                    }
                } else {
                    error_record(g, ERR_TIMEOUT_ABORT, s, w0, r[1], r[2], r[3], 0, 0);
                    return false;
                }
            }
            i++;
        }
        if (((++it) & 63u) == 0) {
            if (stop_rung(g)) {
                g.reason = X_STOP_DOORBELL;
                return false;
            }
            if (get_timestamp() - t_wait > g.deadman) {
                g.reason = X_DEADMAN;
                return false;
            }
        }
    }
    g.spin += it;
    g.ctrl[KC_READY_WAIT] = g.ctrl[KC_READY_WAIT] + (ts32() - c0);
    return true;
}

// Every consumer's done line for this step (the AR2(L) stand-in), then the per-pick checksums summed over consumers.
bool wait_cons(G& g) {
    const uint32_t seq = g.step + 1, c0 = ts32();
    const uint64_t tw = get_timestamp();
    for (uint32_t j = 0; j < g.k; j++) {
        g.ca[j] = 0;
        g.cb[j] = 0;
    }
    for (uint32_t c = 0; c < g.ncons; c++) {
        vp32 d = g.cland + c * (CLAND_STRIDE / 4);
        uint32_t it = 0;
        while (!(d[0] == seq && d[2] == ~seq && d[3] == CDONE_MAGIC)) {
            if (((++it) & 63u) == 0) {
                if (stop_rung(g)) {
                    g.reason = X_STOP_DOORBELL;
                    return false;
                }
                if (get_timestamp() - tw > g.deadman) {
                    g.reason = X_DEADMAN;
                    return false;
                }
            }
        }
        if (d[1]) {
            error_record(g, ERR_INVARIANT, 0xFFFFu, d[1], c, seq, 0, 0x100u + c, d[1]);
            return false;
        }
        for (uint32_t j = 0; j < g.k; j++) {
            g.ca[j] += d[4 + 2 * j];
            g.cb[j] += d[5 + 2 * j];
        }
    }
    g.ctrl[KC_CONS_WAIT] = g.ctrl[KC_CONS_WAIT] + (ts32() - c0);
    return true;
}

// One layer of one token.
bool layer_step(G& g, uint32_t L) {
    const uint32_t c_l0 = ts32();
    const uint16_t* picks = g.route + L * g.k;
    const uint32_t npred = (L + 1 < g.nl) ? g.p : 0;
    const uint16_t* preds = npred ? g.route + g.nl * g.k + (L + 1) * g.p : picks;
    pc_out_t* o = g.out;
    uint32_t c0 = ts32();
    const uint32_t e = pc_layer(&g.pc, L, picks, preds, npred, o);
    g.ctrl[KC_POL_CYC] = g.ctrl[KC_POL_CYC] + (ts32() - c0);
    g.ctrl[KC_NOPS] = g.pc.n_ops;
    if (e) {
        policy_error(g, e);
        return false;
    }
    // I1 (controller side): every pick slot inside pool L; every waited slot a demand load of pool L
    const uint32_t q0 = g.pc.pool[L * PC_POOL_WORDS], pb = q0 & 0xFFFFu, pn = q0 >> 16;
    for (uint32_t j = 0; j < g.k; j++) {
        const uint32_t s = o->pick_slot[j];
        if (s < pb || s >= pb + pn) {
            error_record(g, ERR_INVARIANT, s, L, j, 0, 0, 0x200u, s);
            return false;
        }
    }
    for (uint32_t i = 0; i < o->n_wait; i++) {
        const uint32_t s = o->wait[i], w0 = g.pc.rec[s * PC_REC_WORDS];
        if (s < pb || s >= pb + pn || pc_state(w0) != PC_LOADING || pc_kind(w0) != PC_K_DEMAND) {
            error_record(g, ERR_INVARIANT, s, L, i, w0, 0, 0x201u, s);
            return false;
        }
    }
    g.ctrl[C_HITS] = g.ctrl[C_HITS] + o->n_hit;
    g.ctrl[C_DEMANDS] = g.ctrl[C_DEMANDS] + o->n_miss;
    g.ctrl[C_PREFETCHES] = g.ctrl[C_PREFETCHES] + o->n_prefetch;
    g.ctrl[C_CANCELS] = g.ctrl[C_CANCELS] + o->n_cancel;
    g.ctrl[C_PROMOTES] = g.ctrl[C_PROMOTES] + o->n_promote;
    // REQUEST pages (primary): DEMAND / PREFETCH slots remember the seq of the page that carries them (READY w2)
    if (g.primary && o->n_ent) {
        uint32_t i = 0;
        while (i < o->n_ent) {
            const uint32_t n = (o->n_ent - i) < MAX_ENTRIES ? (o->n_ent - i) : MAX_ENTRIES;
            for (uint32_t j = 0; j < n; j++) {
                const uint32_t e0 = o->ent[2 * (i + j)], e1 = o->ent[2 * (i + j) + 1];
                g.rec[REC_PAYLOAD0 + 2 * j] = e0;
                g.rec[REC_PAYLOAD0 + 2 * j + 1] = e1;
                const uint32_t kind = e0 & 0xFFu;
                if (kind == E_DEMAND || kind == E_PREFETCH) {
                    g.rseq[e1 & 0xFFFFu] = g.rec_seq + 1;
                }
            }
            clear_payload(g, REC_PAYLOAD0 + 2 * n);
            if (!ring_push(g, R_REQUEST, L | (n << 16), true)) {
                return fail_d2h(g);
            }
            i += n;
        }
    }
    // pending list (waited slots, each mapped to its pick index)
    uint32_t npend = 0;
    const uint32_t now = ts32();
    for (uint32_t i = 0; i < o->n_wait; i++) {
        const uint32_t s = o->wait[i];
        uint32_t j = 0;
        while (j < g.k && o->pick_slot[j] != s) {
            j++;
        }
        vp32 pe = g.pend + PEND_WORDS * npend;
        pe[0] = s;
        pe[1] = now;
        pe[2] = 0;
        pe[3] = 0;
        pe[4] = now;
        pe[5] = j;
        npend++;
    }
    if (npend > g.ctrl[KC_PEND_MAX]) {
        g.ctrl[KC_PEND_MAX] = npend;
    }
    // hits: READY[s] must still hold the slot's own tag (a stale job landing after a newer one = RV9 violation, I2)
    g.ready_mask = 0;
    for (uint32_t j = 0; j < g.k; j++) {
        g.lat[j] = 0;
        if (o->pick_cls[j] != PC_HIT) {
            continue;
        }
        const uint32_t s = o->pick_slot[j];
        if (g.flags & F_STALE_CHECK) {
            vp32 r = g.ready + READY_STRIDE_W * ((g.flags & F_READY_MOD256) ? (s & 255u) : s);
            const uint32_t* rr = g.pc.rec + s * PC_REC_WORDS;
            const uint32_t w0 = r[0], w1 = r[1], w2 = r[2], w3 = r[3];
            g.ctrl[KC_HITCHK] = g.ctrl[KC_HITCHK] + 1;
            if (w0 != (rr[1] & 0xFFFFu) || w1 != ((pc_lay(rr[0]) << 16) | pc_exp(rr[0])) || w2 != g.rseq[s] ||
                w3 != ready_xor(w0, w1, w2, g.key)) {
                error_record(g, ERR_TAG_MISMATCH, s, w0, w1, w2, w3, 2, j);
                return false;
            }
        }
        g.ready_mask |= 1u << j;
    }
    if (g.ncons) {
        post_wo(g, L);
        post_ready(g);
    }
    if (!wait_pending(g, npend)) {
        return false;
    }
    if (g.ncons && !wait_cons(g)) {
        return false;
    }
    if (g.primary && (g.flags & F_REPORT_CONSUMED)) {
        for (uint32_t j = 0; j < g.k; j++) {
            const uint32_t s = o->pick_slot[j];
            const uint32_t* rr = g.pc.rec + s * PC_REC_WORDS;
            vp32 r = g.rec;
            r[5] = s;
            r[6] = rr[1] & 0xFFFFu;
            r[7] = (pc_lay(rr[0]) << 16) | pc_exp(rr[0]);
            r[8] = g.ca[j];
            r[9] = g.cb[j];
            r[10] = o->pick_cls[j] == PC_HIT ? 1u : 0u;
            r[11] = g.lat[j];
            r[12] = g.rseq[s];
            r[13] = j;
            r[14] = g.step + 1;
            r[15] = o->pick_cls[j];
            clear_payload(g, 16);
            if (!ring_push(g, R_CONSUMED, L, true)) {
                return fail_d2h(g);
            }
            g.ctrl[C_CONSUMED] = g.ctrl[C_CONSUMED] + 1;
        }
    }
    g.step++;
    g.ctrl[C_STEP] = g.step;
    g.ctrl[KC_LAYER_CYC] = g.ctrl[KC_LAYER_CYC] + (ts32() - c_l0);
    return true;
}

// I6 stand-in: every S core sends its full table hash to every S core, waits for all of this epoch, compares.
bool hash_exchange(G& g, uint32_t h) {
    if (g.ns <= 1) {
        return true;
    }
    const uint32_t c0 = ts32();
    const uint32_t ep = ++g.epoch, buf = ep & 1u;
    noc_async_writes_flushed();
    vp32 l = g.line + 12;
    l[0] = ep;
    l[1] = h;
    l[2] = g.index;
    l[3] = hash_line_xor(ep, h, g.index, g.key);
    const uint32_t off = g.hland_l1 + (buf * g.ns + g.index) * 16;
    for (uint32_t j = 0; j < g.ns; j++) {
        noc_async_write(g.line_l1 + 48, noc_at(g.cfg[CF_S_XY0 + j], off), 16);
    }
    noc_async_write_barrier();
    const uint64_t tw = get_timestamp();
    for (uint32_t j = 0; j < g.ns; j++) {
        vp32 x = g.hland + (buf * g.ns + j) * 4;
        uint32_t it = 0;
        while (!(x[0] == ep && x[2] == j && x[3] == hash_line_xor(ep, x[1], j, g.key))) {
            if (((++it) & 63u) == 0) {
                if (stop_rung(g)) {
                    g.reason = X_STOP_DOORBELL;
                    return false;
                }
                if (get_timestamp() - tw > g.deadman) {
                    g.reason = X_DEADMAN;
                    return false;
                }
            }
        }
        if (x[1] != h) {
            error_record(g, ERR_DIR_HASH, 0xFFFFu, h, x[1], j, ep, j, x[1]);
            return false;
        }
    }
    g.ctrl[KC_EPOCH] = ep;
    g.ctrl[KC_LAST_EPOCH_HASH] = h;
    g.ctrl[KC_HX_CYC] = g.ctrl[KC_HX_CYC] + (ts32() - c0);
    return true;
}

bool token_end(G& g) {
    g.tokens++;
    g.ctrl[C_TOKENS] = g.tokens;
    if (g.hash_every && (g.tokens % g.hash_every) == 0) {
        uint32_t c0 = ts32();
        const uint32_t hf = pc_hash_full(&g.pc);
        g.ctrl[KC_HASH_CYC] = g.ctrl[KC_HASH_CYC] + (ts32() - c0);
        g.ctrl[KC_FULLHASH] = hf;
        g.ctrl[KC_HASH] = g.pc.hash;
        vp32 lg = g.hlog + (g.nlog % g.hlog_n) * HLOG_WORDS;
        lg[0] = g.tokens;
        lg[1] = hf;
        lg[2] = g.pc.hash;
        lg[3] = g.step;
        g.nlog++;
        if (!hash_exchange(g, hf)) {
            return false;
        }
        if (hf != g.pc.hash) {
            error_record(g, ERR_INVARIANT, 0xFFFFu, hf, g.pc.hash, g.tokens, 0, (PC_ERR_INVARIANT << 16) | PC_INV_HASH, 0);
            return false;
        }
    }
    if (g.check_every && (g.tokens % g.check_every) == 0) {
        uint32_t c0 = ts32();
        const uint32_t e = pc_check(&g.pc, 1u);
        g.ctrl[KC_CK_CYC] = g.ctrl[KC_CK_CYC] + (ts32() - c0);
        g.ctrl[KC_CHECKS] = g.ctrl[KC_CHECKS] + 1;
        if (e) {
            policy_error(g, e);
            return false;
        }
    }
    return true;
}

void finish(G& g) {
    vp32 c = g.ctrl;
    uint32_t cons_stopped = 0;
    if (g.primary) {
        // stop the consumers (16 B STOP line into each consumer's ctrl word 0) and collect their exit lines
        noc_async_writes_flushed();
        vp32 l = g.line + 12;
        l[0] = STOP_MAGIC;
        l[1] = 0;
        l[2] = 0;
        l[3] = 0;
        for (uint32_t i = 0; i < g.ncons; i++) {
            noc_async_write(g.line_l1 + 48, noc_at(g.cfg[CF_CONS_XY0 + i], g.cons_ctrl), 16);
        }
        noc_async_write_barrier();
        const uint64_t t0 = get_timestamp();
        while (true) {
            cons_stopped = 0;
            for (uint32_t i = 0; i < g.ncons; i++) {
                cons_stopped += g.cexit[4 * i] == CEXIT_MAGIC ? 1u : 0u;
            }
            if (cons_stopped == g.ncons || get_timestamp() - t0 > g.deadman) {
                break;
            }
        }
        c[KC_CONS_STOPPED] = cons_stopped;
    }
    const uint32_t hf = pc_hash_full(&g.pc);
    c[KC_FULLHASH] = hf;
    c[KC_HASH] = g.pc.hash;
    uint32_t canary_ok = 1;
    vp32 cn = reinterpret_cast<vp32>(g.cfg[CF_A_CANARY]);
    for (uint32_t i = 0; i < g.cfg[CF_N_CANARY]; i++) {
        if (cn[i] != (CANARY ^ i)) {
            canary_ok = 0;
        }
    }
    c[C_CANARY_OK] = canary_ok;
    if (g.primary) {
        vp32 r = g.rec;
        r[5] = g.reason;
        r[6] = g.err;
        r[7] = c[C_TOKENS];
        r[8] = c[C_CONSUMED];
        r[9] = c[C_HITS];
        r[10] = c[C_DEMANDS];
        r[11] = c[C_PREFETCHES];
        r[12] = c[C_CANCELS];
        r[13] = c[C_PROMOTES];
        r[14] = c[C_TORN];
        r[15] = c[C_TIMEOUTS];
        r[16] = cons_stopped;
        r[17] = canary_ok;
        r[18] = c[C_D2H_WAITS];
        r[19] = g.step;
        r[20] = g.tok_seq;
        r[21] = hf;
        r[22] = g.nlog;
        r[23] = c[KC_CHECKS];
        r[24] = cons_stopped;
        clear_payload(g, 25);
        if (ring_push(g, R_STOPPED, 0, false)) {
            const uint64_t t1 = get_timestamp();  // the IO core forwards everything before it is stopped
            while (g.iord[0] != g.ring_wr && get_timestamp() - t1 <= g.deadman) {
            }
        }
        noc_async_writes_flushed();
        vp32 l = g.line + 12;
        l[0] = STOP_MAGIC;
        l[1] = 0;
        l[2] = 0;
        l[3] = 0;
        noc_async_write(g.line_l1 + 48, noc_at(g.io_xy, g.io_ctrl), 16);
        noc_async_write_barrier();
        c[KC_IO_STOPPED] = 1;
    }
    update_socket_config(g.h2d);
    noc_async_write_barrier();
    const uint64_t t_end = get_timestamp();
    c[C_T1_LO] = static_cast<uint32_t>(t_end);
    c[C_T1_HI] = static_cast<uint32_t>(t_end >> 32);
    c[C_SPIN] = g.spin;
    c[C_REASON] = g.reason;
    c[C_ERRCODE] = g.err;
    c[C_STATE] = STATE_DONE;
}

}  // namespace

void kernel_main() {
    G g{};
    g.ctrl = reinterpret_cast<vp32>(get_arg_val<uint32_t>(0));
    g.cfg = reinterpret_cast<vp32>(get_arg_val<uint32_t>(1));
    vp32 c = g.ctrl;
    vp32 f = g.cfg;
    c[C_STATE] = STATE_BOOT;
    for (uint32_t i = C_REASON; i < C_CANARY0; i++) {  // device words only (host words 0..3, canaries untouched)
        c[i] = 0;
    }
    for (uint32_t i = 64; i < CTRL_WORDS; i++) {
        c[i] = 0;
    }
    g.role = f[CF_ROLE];
    c[KC_ROLE] = g.role;
    if (f[CF_MAGIC] != CFG_MAGIC || (g.role != ROLE_S_PRIMARY && g.role != ROLE_S_REPLICA)) {
        c[C_REASON] = 0;
        c[C_STATE] = STATE_DONE;  // idle cell of this launch
        return;
    }
    g.primary = g.role == ROLE_S_PRIMARY;
    g.index = f[CF_INDEX];
    g.ns = f[CF_NS];
    g.ncons = g.primary ? f[CF_NCONS] : 0;
    g.nl = f[CF_NL];
    g.ne = f[CF_NE];
    g.k = f[CF_K];
    g.p = f[CF_P];
    g.nslot = f[CF_NSLOT];
    g.key = f[CF_KEY];
    g.timeout = f[CF_TIMEOUT];
    g.torn_max = f[CF_TORN_MAX];
    g.flags = f[CF_FLAGS];
    g.hash_every = f[CF_HASH_EVERY];
    g.check_every = f[CF_CHECK_EVERY];
    g.route_slots = f[CF_ROUTE_SLOTS];
    g.route_words = f[CF_ROUTE_WORDS];
    g.ring_n = f[CF_RING_N];
    g.hlog_n = f[CF_HLOG_N];
    g.io_xy = f[CF_IO_XY];
    g.io_ring = f[CF_IO_RING];
    g.io_ctl = f[CF_IO_CTL];
    g.io_ctrl = f[CF_IO_CTRL];
    g.cons_wo = f[CF_CONS_WO];
    g.cons_woline = f[CF_CONS_WOLINE];
    g.cons_rdy = f[CF_CONS_RDY];
    g.cons_ctrl = f[CF_CONS_CTRL];
    g.deadman = (static_cast<uint64_t>(f[CF_DEADMAN_HI]) << 32) | f[CF_DEADMAN_LO];
    g.tok = reinterpret_cast<vp32>(f[CF_A_TOK]);
    g.rec_l1 = f[CF_A_REC];
    g.rec = reinterpret_cast<vp32>(g.rec_l1);
    g.line_l1 = f[CF_A_LINE];
    g.line = reinterpret_cast<vp32>(g.line_l1);
    g.wo_l1 = f[CF_A_WO];
    g.wo = reinterpret_cast<vp32>(g.wo_l1);
    g.ready = reinterpret_cast<vp32>(f[CF_A_READY]);
    g.rseq = reinterpret_cast<uint32_t*>(f[CF_A_RSEQ]);
    g.pend = reinterpret_cast<vp32>(f[CF_A_PEND]);
    g.hland_l1 = f[CF_A_HLAND];
    g.hland = reinterpret_cast<vp32>(g.hland_l1);
    g.hlog = reinterpret_cast<vp32>(f[CF_A_HLOG]);
    g.cland = reinterpret_cast<vp32>(f[CF_A_CLAND]);
    g.cexit = reinterpret_cast<vp32>(f[CF_A_CEXIT]);
    g.iord = reinterpret_cast<vp32>(f[CF_A_IORD]);
    g.rring = reinterpret_cast<vp32>(f[CF_A_ROUTE]);
    g.route = reinterpret_cast<uint16_t*>(f[CF_A_RBUF]);
    g.out = reinterpret_cast<pc_out_t*>(f[CF_A_OUT]);

    g.h2d = create_receiver_socket_interface(f[CF_A_H2D]);
    set_receiver_socket_page_size(g.h2d, REC_BYTES);
    const uint64_t t0 = get_timestamp();
    c[C_T0_LO] = static_cast<uint32_t>(t0);
    c[C_T0_HI] = static_cast<uint32_t>(t0 >> 32);

    // the host wrote the tables (cold = pc_init image, warm = a host-build state): bind, verify, prove consistent
    uint32_t cfg_err = pc_bind(&g.pc, reinterpret_cast<uint32_t*>(f[CF_A_RECTAB]), reinterpret_cast<uint32_t*>(f[CF_A_POOL]),
                               reinterpret_cast<uint16_t*>(f[CF_A_DIR]), g.nl, g.ne, g.nslot, g.k, g.p);
    if (!cfg_err && g.pc.hash != f[CF_HASH0]) {
        cfg_err = pc_fail(&g.pc, PC_ERR_CONFIG, PC_CFG_HASH, g.pc.hash);
    }
    if (!cfg_err) {
        cfg_err = pc_check(&g.pc, 1u);
    }
    const bool cfg_ok = !cfg_err && g.ns >= 1 && g.ns <= MAX_S && g.index < g.ns && g.ncons <= MAX_CONS &&
                        g.k <= (g.ncons ? WO_ORDERS : PC_MAX_K) && g.nl * (g.k + g.p) <= 2 * g.route_words &&
                        g.route_slots >= 1 && g.hlog_n >= 1 && g.ring_n >= 2 && (g.ring_n & (g.ring_n - 1)) == 0;
    c[KC_HASH] = g.pc.hash;
    if (g.primary) {  // HELLO: the device's view of its configuration
        vp32 r = g.rec;
        r[5] = static_cast<uint32_t>(t0);
        r[6] = static_cast<uint32_t>(t0 >> 32);
        r[7] = g.nl;
        r[8] = g.ne;
        r[9] = 0;
        r[10] = g.k;
        r[11] = g.p;
        r[12] = g.key;
        r[13] = 0;
        r[14] = 0;
        r[15] = 0;
        r[16] = 0;
        r[17] = 0;
        r[18] = g.timeout;
        r[19] = g.torn_max;
        r[20] = cfg_ok ? 1u : 0u;
        r[21] = g.nslot;
        r[22] = g.pc.hash;
        r[23] = g.ns;
        r[24] = g.ncons;
        clear_payload(g, 25);
    }
    bool run = ring_push(g, R_HELLO, 0, true) || fail_d2h(g);
    if (run && !cfg_ok) {
        error_record(g, ERR_CONFIG, 0xFFFFu, cfg_err, g.pc.err_a, g.pc.err_b, g.ns, 0, 0);
        run = false;
    }
    c[C_STATE] = STATE_RUN;
    while (run) {
        const int w = wait_token(g);
        if (w <= 0) {
            g.reason = w == 0 ? X_STOP_DOORBELL : X_DEADMAN;
            break;
        }
        asm volatile("" ::: "memory");  // the host may have rewritten tables between tokens (N7 corruption test)
        const uint32_t bad = check_token(g);
        if (bad) {
            error_record(g, ERR_TOKEN_BAD, 0xFFFFu, bad, g.tok[0], g.tok[2], g.tok[REC_CRC_W], bad, 0);
            break;
        }
        g.tok_seq = g.tok[2];
        c[C_LAST_TOKSEQ] = g.tok_seq;
        if (g.tok[1] == TOK_STOP) {
            g.reason = X_STOP_RECORD;
            break;
        }
        g.token = g.tok[3];
        for (uint32_t L = 0; L < g.nl && run; L++) {
            run = layer_step(g, L);
        }
        if (run) {
            run = token_end(g);
        }
    }
    finish(g);
}
