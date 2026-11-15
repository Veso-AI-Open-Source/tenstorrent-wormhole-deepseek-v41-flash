/* SPDX-License-Identifier: Apache-2.0
 * mk41 expert-cache POLICY of the S core (DESIGN 3.3-3.6; built by stage k14_paging_sim). ONE C source, two builds:
 *   device: #included by mk/kernels/paging/s_ctrl.cpp (BRISC of the S core, riscv32 g++, tt-metal v0.81 JIT)
 *   host:   mk/kernels/paging/pc_host.c -> libpc_host.so (x86-64 gcc -std=c11), ctypes wrapper
 *           mk/engine/paging_policy.py: the k14/k15 replica that predicts every REQUEST bit for bit, the c05 route-log
 *           replay and the CPU fuzz.
 * Common C99/C++17 subset: fixed-width unsigned integers only, no libc, no floats, no pointers inside the tables, no UB,
 * so both builds make identical decisions and leave byte-identical tables (k14 compares them byte for byte).
 *
 * TABLES (all little-endian u32/u16 arrays; the device keeps them in S-core L1, the host in malloc'ed memory):
 *   rec[nslot][3]   slot record   w0 = state | kind << 2 | layer << 8 | expert << 16
 *                                   state PC_FREE/PC_LOADING/PC_VALID (== paging_proto S_*), kind PC_K_* (== K_*)
 *                                 w1 = gen (u16, 0 = never assigned; protocol v1 next_gen skips 0) | 0 << 16
 *                                 w2 = prev | next << 16   LRU links inside the slot's pool, PC_NONE = list end;
 *                                       prev points toward the HEAD (MRU), next toward the TAIL (LRU)
 *   pool[nl][2]     p0 = base | size << 16 (host-written, fixed)   p1 = head | tail << 16 (head = MRU, tail = LRU)
 *   dir[nl][ne]     u16 slot of (layer, expert) or PC_NONE         (DESIGN 3.3 slot_of[40][384])
 *   Slots of pool L are [base, base + size); a slot never changes pool. Slots outside every pool hold
 *   w0 = PC_FREE | 0xFF << 8, links PC_NONE.
 *   hash = XOR over slots of pc_mix4(s, w0, w1, w2) XOR over pools of pc_mix4(0x80000000 | L, p0, p1, 'POOL'),
 *   maintained INCREMENTALLY by every table write (pc_put / pc_pool_put); pc_hash_full() recomputes it. The
 *   directory is not hashed: it is a function of the records, and pc_check() proves it consistent.
 *   Production size (DESIGN 3.4 + decision dram_arena_mx_slots 4300): 4300 x 12 + 40 x 8 + 40 x 384 x 2 = 82,640 B.
 *
 * POLICY (one layer step pc_layer(L, picks[k], preds[npred] of layer L+1); identical on every chip, DESIGN 3.3):
 *   (1) RESOLVE the prefetches made into pool L at layer L-1 (pfq, in issue order): picked -> PROMOTE entry, the slot
 *       becomes a demand load (still LOADING; the caller waits for its READY); not picked -> CANCEL entry, the slot is
 *       FREEd at the LRU tail even if its data already landed. Rationale: a decision that depended on READY arrival
 *       would differ between chips (I6); protocol v1 / q02s gated the same rule (R021). The DES (des_d00.py) instead
 *       keeps a landed unpicked prefetch as a cold entry: c05 measures the difference (k14 LEDGER, 2026-10-21).
 *   (2) PICKS: VALID slots holding a pick are pinned; then per pick in order: VALID -> HIT; LOADING (promoted in 1) ->
 *       PROMOTED; absent -> MISS: victim = the LRU-most slot of pool L that is neither LOADING nor pinned (walk from the
 *       tail), gen = next_gen(gen), LOADING/DEMAND, DEMAND entry. Then every pick is touched to the MRU head in pick
 *       order (the last pick ends at the head).
 *   (3) PREFETCH (L + 1 < nl): per prediction in order, if (L+1, e) is absent: victim = LRU-most non-LOADING slot of
 *       pool L+1 (no pins), LOADING/PREFETCH, inserted at the LRU TAIL (cold, DESIGN 3.3), PREFETCH entry, pfq += slot.
 *   Entries are emitted in this order: resolutions, demands, prefetches; the caller packs them 13 per REQUEST page.
 *   pc_commit(s) after the slot's READY: LOADING/DEMAND -> VALID (the LRU position was set in 2).
 *   Victims exist whenever every pool has size >= max(k, p) (pc_init / pc_bind check it): at (2) the only LOADING
 *   slots of pool L are promoted picks, at (3) pool L+1 holds no LOADING slot before this step's prefetches.
 *
 * INVARIANTS (asserted here; a violation latches st->err = PC_ERR_INVARIANT with err_a = PC_INV_* and err_b = detail;
 * every later call returns the latched error): I1 victims are never LOADING or pinned and always in the layer's pool
 * (assign), a pick's directory slot carries its own tag, pfq resolves only at its layer; pc_check() is the full
 * consistency proof (lists, membership, tags, directory <-> records, gens, idle = no LOADING slot, incremental ==
 * full hash). The transport invariants I2-I7 are asserted by the kernel (READY tag/gen/xor, stale-READY recheck at
 * every hit, timeouts, canaries, hash exchange) and by the host pager (per-slot job order, depth-2 CQ window).
 */
#ifndef MK41_PC_POLICY_H
#define MK41_PC_POLICY_H

#include <stdint.h>

#if defined(__riscv)
#define PC_NOINLINE __attribute__((noinline))
#else
#define PC_NOINLINE
#endif
#define PC_FN static inline

#define PC_NONE 0xFFFFu
#define PC_REC_WORDS 3u
#define PC_POOL_WORDS 2u
#define PC_MAX_K 8u
#define PC_MAX_P 8u
#define PC_MAX_ENT 24u /* <= p resolutions + k demands + p prefetches = 2 * PC_MAX_P + PC_MAX_K */
#define PC_NO_POOL 0xFFu

/* slot states / creating kinds (== paging_proto.hpp S_* / K_*) */
#define PC_FREE 0u
#define PC_LOADING 1u
#define PC_VALID 2u
#define PC_K_NONE 0u
#define PC_K_DEMAND 1u
#define PC_K_PREFETCH 2u
/* REQUEST entry kinds (== paging_proto.hpp E_*) */
#define PC_E_DEMAND 1u
#define PC_E_PREFETCH 2u
#define PC_E_PROMOTE 3u
#define PC_E_CANCEL 4u
/* pick classes (pc_out_t.pick_cls) */
#define PC_HIT 1u
#define PC_MISS 2u
#define PC_PROMOTED 3u
/* error codes (pc_t.err) */
#define PC_OK 0u
#define PC_ERR_NO_VICTIM 1u
#define PC_ERR_INVARIANT 2u
#define PC_ERR_CONFIG 3u
#define PC_ERR_ARG 4u
/* invariant / argument detail codes (pc_t.err_a) */
#define PC_INV_PFQ_LAYER 1u
#define PC_INV_PF_STATE 2u
#define PC_INV_DIR_TAG 3u
#define PC_INV_PICK_STATE 4u
#define PC_INV_VICTIM 5u
#define PC_INV_COMMIT 6u
#define PC_INV_HASH 7u
#define PC_INV_LIST 8u
#define PC_INV_SLOT 9u
#define PC_INV_DIR 10u
#define PC_INV_IDLE 11u
#define PC_INV_PFQ 12u
#define PC_ARG_LAYER 20u
#define PC_ARG_PICK 21u
#define PC_ARG_PRED 22u
#define PC_CFG_DIMS 30u
#define PC_CFG_POOL 31u
#define PC_CFG_OVERLAP 32u
#define PC_CFG_HASH 33u

#define PC_W0(state, kind, layer, expert) \
    ((uint32_t)(state) | ((uint32_t)(kind) << 2) | ((uint32_t)(layer) << 8) | ((uint32_t)(expert) << 16))

typedef struct pc_s {
    uint32_t* rec;  /* nslot x PC_REC_WORDS */
    uint32_t* pool; /* nl x PC_POOL_WORDS */
    uint16_t* dir;  /* nl x ne */
    uint32_t nl, ne, nslot, k, p;
    uint32_t hash; /* incremental table hash (== pc_hash_full while the tables are consistent) */
    uint32_t err, err_a, err_b;
    uint32_t pfq_layer, pfq_n;
    uint32_t pfq[PC_MAX_P];
    uint32_t n_ops;
} pc_t;

/* One layer step's results (caller memory; all u32, identical layout in both builds). */
typedef struct pc_out_s {
    uint32_t n_ent;
    uint32_t ent[2 * PC_MAX_ENT]; /* protocol v1 REQUEST entry words: e0 = kind | layer << 8 | expert << 16,
                                     e1 = slot | gen << 16, in emission order */
    uint32_t n_wait;
    uint32_t wait[PC_MAX_K]; /* slots whose READY the caller waits for (promoted, then demand), entry order */
    uint32_t pick_slot[PC_MAX_K];
    uint32_t pick_cls[PC_MAX_K];
    uint32_t n_hit, n_miss, n_promote, n_cancel, n_prefetch;
} pc_out_t;

PC_FN uint32_t pc_state(uint32_t w0) { return w0 & 3u; }
PC_FN uint32_t pc_kind(uint32_t w0) { return (w0 >> 2) & 3u; }
PC_FN uint32_t pc_lay(uint32_t w0) { return (w0 >> 8) & 0xFFu; }
PC_FN uint32_t pc_exp(uint32_t w0) { return w0 >> 16; }

PC_FN uint32_t pc_mix4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    uint32_t h = (a + 0x7F4A7C15u) * 0x9E3779B1u;
    h ^= b;
    h *= 0x85EBCA77u;
    h ^= h >> 13;
    h ^= c;
    h *= 0xC2B2AE3Du;
    h ^= h >> 16;
    h ^= d;
    h *= 0x27D4EB2Fu;
    h ^= h >> 15;
    return h;
}
PC_FN uint32_t pc_rec_hash(uint32_t s, const uint32_t* r) { return pc_mix4(s, r[0], r[1], r[2]); }
PC_FN uint32_t pc_pool_hash(uint32_t L, const uint32_t* q) { return pc_mix4(0x80000000u | L, q[0], q[1], 0x504F4F4Cu); }

PC_FN uint32_t pc_fail(pc_t* st, uint32_t code, uint32_t a, uint32_t b) {
    if (!st->err) {
        st->err = code;
        st->err_a = a;
        st->err_b = b;
    }
    return st->err;
}

/* ---- every table write goes through these two (incremental hash) ---- */
PC_FN void pc_put(pc_t* st, uint32_t s, uint32_t w0, uint32_t w1, uint32_t w2) {
    uint32_t* r = st->rec + s * PC_REC_WORDS;
    st->hash ^= pc_rec_hash(s, r);
    r[0] = w0;
    r[1] = w1;
    r[2] = w2;
    st->hash ^= pc_rec_hash(s, r);
}
PC_FN void pc_pool_put(pc_t* st, uint32_t L, uint32_t head, uint32_t tail) {
    uint32_t* q = st->pool + L * PC_POOL_WORDS;
    st->hash ^= pc_pool_hash(L, q);
    q[1] = head | (tail << 16);
    st->hash ^= pc_pool_hash(L, q);
}
PC_FN void pc_set_prev(pc_t* st, uint32_t s, uint32_t prev) {
    const uint32_t* r = st->rec + s * PC_REC_WORDS;
    pc_put(st, s, r[0], r[1], prev | (r[2] & 0xFFFF0000u));
}
PC_FN void pc_set_next(pc_t* st, uint32_t s, uint32_t next) {
    const uint32_t* r = st->rec + s * PC_REC_WORDS;
    pc_put(st, s, r[0], r[1], (r[2] & 0xFFFFu) | (next << 16));
}

/* ---- per-pool LRU list ---- */
PC_FN void pc_unlink(pc_t* st, uint32_t L, uint32_t s) {
    const uint32_t* r = st->rec + s * PC_REC_WORDS;
    const uint32_t prev = r[2] & 0xFFFFu, next = r[2] >> 16;
    const uint32_t q1 = st->pool[L * PC_POOL_WORDS + 1];
    uint32_t head = q1 & 0xFFFFu, tail = q1 >> 16;
    if (prev != PC_NONE) {
        pc_set_next(st, prev, next);
    } else {
        head = next;
    }
    if (next != PC_NONE) {
        pc_set_prev(st, next, prev);
    } else {
        tail = prev;
    }
    pc_put(st, s, r[0], r[1], PC_NONE | (PC_NONE << 16));
    pc_pool_put(st, L, head, tail);
}
PC_FN void pc_push_head(pc_t* st, uint32_t L, uint32_t s) { /* s unlinked */
    const uint32_t q1 = st->pool[L * PC_POOL_WORDS + 1];
    const uint32_t head = q1 & 0xFFFFu;
    uint32_t tail = q1 >> 16;
    const uint32_t* r = st->rec + s * PC_REC_WORDS;
    pc_put(st, s, r[0], r[1], PC_NONE | (head << 16));
    if (head != PC_NONE) {
        pc_set_prev(st, head, s);
    } else {
        tail = s;
    }
    pc_pool_put(st, L, s, tail);
}
PC_FN void pc_push_tail(pc_t* st, uint32_t L, uint32_t s) { /* s unlinked */
    const uint32_t q1 = st->pool[L * PC_POOL_WORDS + 1];
    uint32_t head = q1 & 0xFFFFu;
    const uint32_t tail = q1 >> 16;
    const uint32_t* r = st->rec + s * PC_REC_WORDS;
    pc_put(st, s, r[0], r[1], tail | (PC_NONE << 16));
    if (tail != PC_NONE) {
        pc_set_next(st, tail, s);
    } else {
        head = s;
    }
    pc_pool_put(st, L, head, s);
}
PC_FN void pc_touch(pc_t* st, uint32_t L, uint32_t s) { /* move to the MRU head */
    if ((st->pool[L * PC_POOL_WORDS + 1] & 0xFFFFu) == s) {
        return;
    }
    pc_unlink(st, L, s);
    pc_push_head(st, L, s);
}
PC_FN void pc_to_tail(pc_t* st, uint32_t L, uint32_t s) {
    if ((st->pool[L * PC_POOL_WORDS + 1] >> 16) == s) {
        return;
    }
    pc_unlink(st, L, s);
    pc_push_tail(st, L, s);
}

PC_FN uint32_t pc_pinned(const uint32_t* pins, uint32_t npin, uint32_t s) {
    uint32_t i;
    for (i = 0; i < npin; i++) {
        if (pins[i] == s) {
            return 1u;
        }
    }
    return 0u;
}

/* LRU-most slot of pool L that is neither LOADING nor pinned, or PC_NONE. */
PC_NOINLINE PC_FN uint32_t pc_victim(const pc_t* st, uint32_t L, const uint32_t* pins, uint32_t npin) {
    const uint32_t* q = st->pool + L * PC_POOL_WORDS;
    uint32_t s = q[1] >> 16, guard = q[0] >> 16;
    while (s != PC_NONE && guard) {
        const uint32_t* r = st->rec + s * PC_REC_WORDS;
        if (pc_state(r[0]) != PC_LOADING && !pc_pinned(pins, npin, s)) {
            return s;
        }
        s = r[2] & 0xFFFFu;
        guard--;
    }
    return PC_NONE;
}

/* Re-assign victim v of pool L to (L, e) as a LOADING load of `kind`; returns the new gen (0 on violation). */
PC_FN uint32_t pc_assign(pc_t* st, uint32_t v, uint32_t L, uint32_t e, uint32_t kind, const uint32_t* pins,
                         uint32_t npin) {
    const uint32_t* r = st->rec + v * PC_REC_WORDS;
    const uint32_t q0 = st->pool[L * PC_POOL_WORDS];
    uint32_t g;
    if (v < (q0 & 0xFFFFu) || v >= (q0 & 0xFFFFu) + (q0 >> 16) || pc_state(r[0]) == PC_LOADING ||
        pc_pinned(pins, npin, v) || pc_lay(r[0]) != L) {
        pc_fail(st, PC_ERR_INVARIANT, PC_INV_VICTIM, v);
        return 0u;
    }
    if (pc_state(r[0]) == PC_VALID) {
        st->dir[pc_lay(r[0]) * st->ne + pc_exp(r[0])] = (uint16_t)PC_NONE;
    }
    g = (r[1] + 1u) & 0xFFFFu;
    if (!g) {
        g = 1u;
    }
    pc_put(st, v, PC_W0(PC_LOADING, kind, L, e), g, r[2]);
    st->dir[L * st->ne + e] = (uint16_t)v;
    return g;
}

PC_FN void pc_ent(pc_out_t* o, uint32_t kind, uint32_t L, uint32_t e, uint32_t s, uint32_t g) {
    o->ent[2u * o->n_ent] = kind | (L << 8) | (e << 16);
    o->ent[2u * o->n_ent + 1u] = s | (g << 16);
    o->n_ent++;
}

PC_FN uint32_t pc_hash_full(const pc_t* st) {
    uint32_t h = 0u, s, L;
    for (s = 0; s < st->nslot; s++) {
        h ^= pc_rec_hash(s, st->rec + s * PC_REC_WORDS);
    }
    for (L = 0; L < st->nl; L++) {
        h ^= pc_pool_hash(L, st->pool + L * PC_POOL_WORDS);
    }
    return h;
}

/* Dimension + pool-table check (pool p0 words must be set). */
PC_FN uint32_t pc_config_check(pc_t* st) {
    uint32_t L, M, need = st->k > st->p ? st->k : st->p;
    if (st->nl < 1u || st->nl > 255u || st->ne < 1u || st->ne >= PC_NONE || st->nslot < 1u || st->nslot >= PC_NONE ||
        st->k < 1u || st->k > PC_MAX_K || st->p > PC_MAX_P) {
        return pc_fail(st, PC_ERR_CONFIG, PC_CFG_DIMS, 0u);
    }
    if (need < 1u) {
        need = 1u;
    }
    for (L = 0; L < st->nl; L++) {
        const uint32_t b = st->pool[L * PC_POOL_WORDS] & 0xFFFFu, n = st->pool[L * PC_POOL_WORDS] >> 16;
        if (n < need || b + n > st->nslot) {
            return pc_fail(st, PC_ERR_CONFIG, PC_CFG_POOL, L);
        }
        for (M = 0; M < L; M++) {
            const uint32_t b2 = st->pool[M * PC_POOL_WORDS] & 0xFFFFu, n2 = st->pool[M * PC_POOL_WORDS] >> 16;
            if (b < b2 + n2 && b2 < b + n) {
                return pc_fail(st, PC_ERR_CONFIG, PC_CFG_OVERLAP, L);
            }
        }
    }
    return PC_OK;
}

/* Bind existing tables (device start: the host wrote them); the incremental hash starts at the full hash. */
PC_FN uint32_t pc_bind(pc_t* st, uint32_t* rec, uint32_t* pool, uint16_t* dir, uint32_t nl, uint32_t ne,
                       uint32_t nslot, uint32_t k, uint32_t p) {
    st->rec = rec;
    st->pool = pool;
    st->dir = dir;
    st->nl = nl;
    st->ne = ne;
    st->nslot = nslot;
    st->k = k;
    st->p = p;
    st->err = st->err_a = st->err_b = 0u;
    st->pfq_layer = 0u;
    st->pfq_n = 0u;
    st->n_ops = 0u;
    if (pc_config_check(st)) {
        return st->err;
    }
    st->hash = pc_hash_full(st);
    return PC_OK;
}

/* Cold tables: every slot FREE, gen 0; per pool head = base + size - 1 ... tail = base (base is the first victim). */
PC_FN uint32_t pc_init(pc_t* st) {
    uint32_t s, L, i;
    if (pc_config_check(st)) {
        return st->err;
    }
    for (i = 0; i < st->nl * st->ne; i++) {
        st->dir[i] = (uint16_t)PC_NONE;
    }
    for (s = 0; s < st->nslot; s++) {
        uint32_t* r = st->rec + s * PC_REC_WORDS;
        r[0] = PC_W0(PC_FREE, PC_K_NONE, PC_NO_POOL, 0u);
        r[1] = 0u;
        r[2] = PC_NONE | (PC_NONE << 16);
    }
    for (L = 0; L < st->nl; L++) {
        const uint32_t b = st->pool[L * PC_POOL_WORDS] & 0xFFFFu, n = st->pool[L * PC_POOL_WORDS] >> 16;
        for (s = b; s < b + n; s++) {
            uint32_t* r = st->rec + s * PC_REC_WORDS;
            r[0] = PC_W0(PC_FREE, PC_K_NONE, L, 0u);
            r[2] = (s + 1u < b + n ? s + 1u : PC_NONE) | ((s > b ? s - 1u : PC_NONE) << 16);
        }
        st->pool[L * PC_POOL_WORDS + 1] = (b + n - 1u) | (b << 16);
    }
    st->hash = pc_hash_full(st);
    st->pfq_n = 0u;
    return PC_OK;
}

/* One layer step (header comment). picks: k distinct expert ids of layer L; preds: npred (<= p) ids of layer L+1. */
PC_NOINLINE PC_FN uint32_t pc_layer(pc_t* st, uint32_t L, const uint16_t* picks, const uint16_t* preds, uint32_t npred,
                                    pc_out_t* o) {
    uint32_t i, j, npin = 0u;
    uint32_t pins[PC_MAX_K];
    const uint32_t k = st->k, ne = st->ne;
    uint16_t* dirL;
    o->n_ent = 0u;
    o->n_wait = 0u;
    o->n_hit = o->n_miss = o->n_promote = o->n_cancel = o->n_prefetch = 0u;
    if (st->err) {
        return st->err;
    }
    if (L >= st->nl || npred > st->p || (npred && L + 1u >= st->nl)) {
        return pc_fail(st, PC_ERR_ARG, PC_ARG_LAYER, L);
    }
    for (j = 0; j < k; j++) {
        if (picks[j] >= ne) {
            return pc_fail(st, PC_ERR_ARG, PC_ARG_PICK, j);
        }
        for (i = 0; i < j; i++) {
            if (picks[i] == picks[j]) {
                return pc_fail(st, PC_ERR_ARG, PC_ARG_PICK, j);
            }
        }
    }
    for (j = 0; j < npred; j++) {
        if (preds[j] >= ne) {
            return pc_fail(st, PC_ERR_ARG, PC_ARG_PRED, j);
        }
    }
    dirL = st->dir + L * ne;
    /* (1) resolve the prefetches made into this pool at layer L-1 */
    if (st->pfq_n) {
        if (st->pfq_layer != L) {
            return pc_fail(st, PC_ERR_INVARIANT, PC_INV_PFQ_LAYER, st->pfq_layer);
        }
        for (i = 0; i < st->pfq_n; i++) {
            const uint32_t s = st->pfq[i];
            const uint32_t* r = st->rec + s * PC_REC_WORDS;
            const uint32_t w0 = r[0], e = pc_exp(w0);
            uint32_t picked = 0u;
            if (pc_state(w0) != PC_LOADING || pc_kind(w0) != PC_K_PREFETCH || pc_lay(w0) != L || dirL[e] != s) {
                return pc_fail(st, PC_ERR_INVARIANT, PC_INV_PF_STATE, s);
            }
            for (j = 0; j < k; j++) {
                if (picks[j] == e) {
                    picked = 1u;
                }
            }
            if (picked) {
                pc_ent(o, PC_E_PROMOTE, L, e, s, r[1]);
                pc_put(st, s, PC_W0(PC_LOADING, PC_K_DEMAND, L, e), r[1], r[2]);
                o->wait[o->n_wait++] = s;
                o->n_promote++;
            } else {
                pc_ent(o, PC_E_CANCEL, L, e, s, r[1]);
                dirL[e] = (uint16_t)PC_NONE;
                pc_put(st, s, PC_W0(PC_FREE, PC_K_NONE, L, e), r[1], r[2]);
                pc_to_tail(st, L, s);
                o->n_cancel++;
            }
        }
        st->pfq_n = 0u;
    }
    /* (2) the picks: pin the VALID ones, then hit / promoted / miss in pick order */
    for (j = 0; j < k; j++) {
        const uint32_t s = dirL[picks[j]];
        if (s != PC_NONE && pc_state(st->rec[s * PC_REC_WORDS]) == PC_VALID) {
            pins[npin++] = s;
        }
    }
    for (j = 0; j < k; j++) {
        const uint32_t e = picks[j];
        uint32_t s = dirL[e], cls;
        if (s != PC_NONE) {
            const uint32_t w0 = st->rec[s * PC_REC_WORDS];
            if (s >= st->nslot || pc_lay(w0) != L || pc_exp(w0) != e) {
                return pc_fail(st, PC_ERR_INVARIANT, PC_INV_DIR_TAG, s);
            }
            if (pc_state(w0) == PC_VALID) {
                cls = PC_HIT;
                o->n_hit++;
            } else if (pc_state(w0) == PC_LOADING && pc_kind(w0) == PC_K_DEMAND) {
                cls = PC_PROMOTED;
            } else {
                return pc_fail(st, PC_ERR_INVARIANT, PC_INV_PICK_STATE, s);
            }
        } else {
            const uint32_t v = pc_victim(st, L, pins, npin);
            uint32_t g;
            if (v == PC_NONE) {
                return pc_fail(st, PC_ERR_NO_VICTIM, L, e);
            }
            g = pc_assign(st, v, L, e, PC_K_DEMAND, pins, npin);
            if (!g) {
                return st->err;
            }
            pc_ent(o, PC_E_DEMAND, L, e, v, g);
            o->wait[o->n_wait++] = v;
            o->n_miss++;
            s = v;
            cls = PC_MISS;
        }
        o->pick_slot[j] = s;
        o->pick_cls[j] = cls;
    }
    for (j = 0; j < k; j++) {
        pc_touch(st, L, o->pick_slot[j]);
    }
    /* (3) prefetch the predicted experts of layer L+1 into pool L+1 at the LRU tail */
    if (npred) {
        uint16_t* dirN = dirL + ne;
        for (j = 0; j < npred; j++) {
            const uint32_t e = preds[j];
            uint32_t v, g;
            if (dirN[e] != PC_NONE) {
                continue;
            }
            v = pc_victim(st, L + 1u, pins, 0u);
            if (v == PC_NONE) {
                return pc_fail(st, PC_ERR_NO_VICTIM, L + 1u, e);
            }
            g = pc_assign(st, v, L + 1u, e, PC_K_PREFETCH, pins, 0u);
            if (!g) {
                return st->err;
            }
            pc_to_tail(st, L + 1u, v);
            pc_ent(o, PC_E_PREFETCH, L + 1u, e, v, g);
            st->pfq[st->pfq_n++] = v;
            st->pfq_layer = L + 1u;
            o->n_prefetch++;
        }
    }
    st->n_ops++;
    return PC_OK;
}

/* After READY(s) was accepted: LOADING/DEMAND -> VALID. */
PC_FN uint32_t pc_commit(pc_t* st, uint32_t s) {
    const uint32_t* r;
    if (st->err) {
        return st->err;
    }
    if (s >= st->nslot) {
        return pc_fail(st, PC_ERR_INVARIANT, PC_INV_COMMIT, s);
    }
    r = st->rec + s * PC_REC_WORDS;
    if (pc_state(r[0]) != PC_LOADING || pc_kind(r[0]) != PC_K_DEMAND) {
        return pc_fail(st, PC_ERR_INVARIANT, PC_INV_COMMIT, s);
    }
    pc_put(st, s, PC_W0(PC_VALID, PC_K_NONE, pc_lay(r[0]), pc_exp(r[0])), r[1], r[2]);
    return PC_OK;
}

/* Full consistency proof. idle = 1 between tokens (no LOADING slot, no pending prefetch). 0 = consistent. */
PC_NOINLINE PC_FN uint32_t pc_check(pc_t* st, uint32_t idle) {
    uint32_t L, s, i, used = 0u, nd = 0u;
    if (st->err) {
        return st->err;
    }
    if (pc_hash_full(st) != st->hash) {
        return pc_fail(st, PC_ERR_INVARIANT, PC_INV_HASH, 0u);
    }
    for (L = 0; L < st->nl; L++) {
        const uint32_t b = st->pool[L * PC_POOL_WORDS] & 0xFFFFu, n = st->pool[L * PC_POOL_WORDS] >> 16;
        const uint32_t head = st->pool[L * PC_POOL_WORDS + 1] & 0xFFFFu, tail = st->pool[L * PC_POOL_WORDS + 1] >> 16;
        uint32_t cnt = 0u, prev = PC_NONE;
        s = head;
        while (s != PC_NONE) {
            const uint32_t* r = st->rec + s * PC_REC_WORDS;
            if (s < b || s >= b + n || (r[2] & 0xFFFFu) != prev || pc_lay(r[0]) != L || ++cnt > n) {
                return pc_fail(st, PC_ERR_INVARIANT, PC_INV_LIST, L);
            }
            prev = s;
            s = r[2] >> 16;
        }
        if (cnt != n || prev != tail) {
            return pc_fail(st, PC_ERR_INVARIANT, PC_INV_LIST, L);
        }
    }
    for (s = 0; s < st->nslot; s++) {
        const uint32_t* r = st->rec + s * PC_REC_WORDS;
        const uint32_t w0 = r[0], state = pc_state(w0), kind = pc_kind(w0);
        if (state > PC_VALID || (w0 & 0xF0u) || (r[1] >> 16) || ((state == PC_FREE || state == PC_VALID) && kind) ||
            (state == PC_LOADING && kind != PC_K_DEMAND && kind != PC_K_PREFETCH)) {
            return pc_fail(st, PC_ERR_INVARIANT, PC_INV_SLOT, s);
        }
        if (idle && state == PC_LOADING) {
            return pc_fail(st, PC_ERR_INVARIANT, PC_INV_IDLE, s);
        }
        if (state != PC_FREE) {
            if (pc_lay(w0) >= st->nl || pc_exp(w0) >= st->ne || !r[1] ||
                st->dir[pc_lay(w0) * st->ne + pc_exp(w0)] != s) {
                return pc_fail(st, PC_ERR_INVARIANT, PC_INV_SLOT, s);
            }
            used++;
        } else if (pc_lay(w0) != PC_NO_POOL && pc_lay(w0) >= st->nl) {
            return pc_fail(st, PC_ERR_INVARIANT, PC_INV_SLOT, s);
        }
    }
    for (i = 0; i < st->nl * st->ne; i++) {
        const uint32_t d = st->dir[i];
        if (d != PC_NONE) {
            const uint32_t w0 = d < st->nslot ? st->rec[d * PC_REC_WORDS] : 0u;
            if (d >= st->nslot || pc_state(w0) == PC_FREE || pc_lay(w0) * st->ne + pc_exp(w0) != i) {
                return pc_fail(st, PC_ERR_INVARIANT, PC_INV_DIR, i);
            }
            nd++;
        }
    }
    if (nd != used) {
        return pc_fail(st, PC_ERR_INVARIANT, PC_INV_DIR, nd);
    }
    if (idle && st->pfq_n) {
        return pc_fail(st, PC_ERR_INVARIANT, PC_INV_PFQ, st->pfq_n);
    }
    for (i = 0; i < st->pfq_n; i++) {
        const uint32_t w0 = st->rec[st->pfq[i] * PC_REC_WORDS];
        if (pc_state(w0) != PC_LOADING || pc_kind(w0) != PC_K_PREFETCH || pc_lay(w0) != st->pfq_layer) {
            return pc_fail(st, PC_ERR_INVARIANT, PC_INV_PFQ, i);
        }
    }
    return PC_OK;
}

#endif /* MK41_PC_POLICY_H */
