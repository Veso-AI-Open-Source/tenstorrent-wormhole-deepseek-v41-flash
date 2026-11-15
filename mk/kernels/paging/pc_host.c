/* SPDX-License-Identifier: Apache-2.0
 * mk41 HOST build of the S-core cache policy (mk/kernels/paging/pc_policy.h), stage k14_paging_sim.
 * gcc -O2 -std=c11 -shared -fPIC -Wall -Wextra -Werror pc_host.c -o libpc_host.so   (mk/engine/paging_policy.py
 * builds it on demand into a cache dir keyed by the sha of both sources and wraps it with ctypes).
 * Exports: table handles (new/init/clone/free + raw table pointers for numpy views), the policy calls (layer, commit,
 * hash, check), a whole-token driver (warm-up and the c05 route-log replay), and pc_h_fuzz: random configurations and
 * routes with pc_check after every layer step and at every token end, entry-stream well-formedness, and a corruption
 * self-test (every single-word corruption of a consistent table must be caught by pc_check). */
#include <stdlib.h>
#include <string.h>

#include "pc_policy.h"

#define EXPORT __attribute__((visibility("default")))

EXPORT uint32_t pc_h_sizeof_pc(void) { return (uint32_t)sizeof(pc_t); }
EXPORT uint32_t pc_h_sizeof_out(void) { return (uint32_t)sizeof(pc_out_t); }

EXPORT pc_t* pc_h_new(uint32_t nl, uint32_t ne, uint32_t nslot, uint32_t k, uint32_t p, const uint32_t* pool_p0) {
    pc_t* st = (pc_t*)calloc(1, sizeof(pc_t));
    uint32_t L;
    if (!st) {
        return NULL;
    }
    st->rec = (uint32_t*)calloc((size_t)nslot * PC_REC_WORDS + 1u, 4);
    st->pool = (uint32_t*)calloc((size_t)nl * PC_POOL_WORDS + 1u, 4);
    st->dir = (uint16_t*)calloc((size_t)nl * ne + 1u, 2);
    if (!st->rec || !st->pool || !st->dir) {
        free(st->rec);
        free(st->pool);
        free(st->dir);
        free(st);
        return NULL;
    }
    st->nl = nl;
    st->ne = ne;
    st->nslot = nslot;
    st->k = k;
    st->p = p;
    for (L = 0; L < nl; L++) {
        st->pool[L * PC_POOL_WORDS] = pool_p0[L];
    }
    return st;
}

EXPORT void pc_h_free(pc_t* st) {
    if (st) {
        free(st->rec);
        free(st->pool);
        free(st->dir);
        free(st);
    }
}

EXPORT pc_t* pc_h_clone(const pc_t* src) {
    pc_t* st = (pc_t*)malloc(sizeof(pc_t));
    if (!st) {
        return NULL;
    }
    *st = *src;
    st->rec = (uint32_t*)malloc((size_t)src->nslot * PC_REC_WORDS * 4 + 4);
    st->pool = (uint32_t*)malloc((size_t)src->nl * PC_POOL_WORDS * 4 + 4);
    st->dir = (uint16_t*)malloc((size_t)src->nl * src->ne * 2 + 2);
    memcpy(st->rec, src->rec, (size_t)src->nslot * PC_REC_WORDS * 4);
    memcpy(st->pool, src->pool, (size_t)src->nl * PC_POOL_WORDS * 4);
    memcpy(st->dir, src->dir, (size_t)src->nl * src->ne * 2);
    return st;
}

EXPORT uint32_t pc_h_init(pc_t* st) { return pc_init(st); }
/* re-derive the incremental hash after the tables were written from outside (warm-start injection) */
EXPORT uint32_t pc_h_rebind(pc_t* st) {
    st->err = st->err_a = st->err_b = 0u;
    if (pc_config_check(st)) {
        return st->err;
    }
    st->hash = pc_hash_full(st);
    return PC_OK;
}
EXPORT uint32_t pc_h_layer(pc_t* st, uint32_t L, const uint16_t* picks, const uint16_t* preds, uint32_t npred,
                           pc_out_t* o) {
    return pc_layer(st, L, picks, preds, npred, o);
}
EXPORT uint32_t pc_h_commit(pc_t* st, uint32_t s) { return pc_commit(st, s); }
EXPORT uint32_t pc_h_hash(const pc_t* st) { return st->hash; }
EXPORT uint32_t pc_h_hash_full(const pc_t* st) { return pc_hash_full(st); }
EXPORT uint32_t pc_h_check(pc_t* st, uint32_t idle) { return pc_check(st, idle); }
EXPORT void pc_h_err(const pc_t* st, uint32_t* out) {
    out[0] = st->err;
    out[1] = st->err_a;
    out[2] = st->err_b;
    out[3] = st->pfq_n;
    out[4] = st->pfq_layer;
    out[5] = st->n_ops;
}
EXPORT uint32_t* pc_h_rec(pc_t* st) { return st->rec; }
EXPORT uint32_t* pc_h_pool(pc_t* st) { return st->pool; }
EXPORT uint16_t* pc_h_dir(pc_t* st) { return st->dir; }

/* One whole token: layer steps 0..nl-1, every wait committed at its layer. picks [nl][k]; preds [nl][npred] with row
 * L = the predictions OF layer L (made at layer L-1; row 0 unused). stats += hits, misses, promotes, cancels,
 * prefetches, entries. Returns the policy error (0 = ok). */
EXPORT uint32_t pc_h_token(pc_t* st, const uint16_t* picks, const uint16_t* preds, uint32_t npred, uint32_t* stats) {
    pc_out_t o;
    uint32_t L, i, e;
    for (L = 0; L < st->nl; L++) {
        const uint32_t np = (L + 1u < st->nl) ? npred : 0u;
        e = pc_layer(st, L, picks + (size_t)L * st->k, np ? preds + (size_t)(L + 1u) * npred : picks, np, &o);
        if (e) {
            return e;
        }
        for (i = 0; i < o.n_wait; i++) {
            e = pc_commit(st, o.wait[i]);
            if (e) {
                return e;
            }
        }
        stats[0] += o.n_hit;
        stats[1] += o.n_miss;
        stats[2] += o.n_promote;
        stats[3] += o.n_cancel;
        stats[4] += o.n_prefetch;
        stats[5] += o.n_ent;
    }
    return PC_OK;
}

/* ---------------------------------------------------------------- fuzz */
static uint64_t rng_s;
static uint32_t rnd(void) {
    rng_s ^= rng_s >> 12;
    rng_s ^= rng_s << 25;
    rng_s ^= rng_s >> 27;
    return (uint32_t)((rng_s * 0x2545F4914F6CDD1DULL) >> 32);
}
static uint32_t rndn(uint32_t n) { return n ? rnd() % n : 0u; }

/* entry stream well-formedness for one step: kinds in phase order, slots inside the right pool, gens != 0 */
static uint32_t check_out(const pc_t* st, uint32_t L, const uint16_t* picks, const pc_out_t* o) {
    uint32_t i, phase = 0u;
    for (i = 0; i < o->n_ent; i++) {
        const uint32_t e0 = o->ent[2 * i], e1 = o->ent[2 * i + 1];
        const uint32_t kind = e0 & 0xFFu, lay = (e0 >> 8) & 0xFFu, slot = e1 & 0xFFFFu, gen = e1 >> 16;
        const uint32_t ph = (kind == PC_E_PROMOTE || kind == PC_E_CANCEL) ? 0u : (kind == PC_E_DEMAND ? 1u : 2u);
        uint32_t b, n;
        if (kind < PC_E_DEMAND || kind > PC_E_CANCEL || ph < phase || gen == 0u) {
            return 1u;
        }
        phase = ph;
        if (lay != (kind == PC_E_PREFETCH ? L + 1u : L) || lay >= st->nl) {
            return 2u;
        }
        b = st->pool[lay * PC_POOL_WORDS] & 0xFFFFu;
        n = st->pool[lay * PC_POOL_WORDS] >> 16;
        if (slot < b || slot >= b + n) {
            return 3u;
        }
    }
    for (i = 0; i < st->k; i++) {
        if (st->dir[L * st->ne + picks[i]] != o->pick_slot[i]) {
            return 4u;
        }
    }
    return o->n_ent <= PC_MAX_ENT ? 0u : 5u;
}

/* stats: [0] configs [1] tokens [2] layer steps [3] entries [4] hits [5] misses [6] promotes [7] cancels
 *        [8] prefetches [9] checks [10] violations [11] corruptions tried [12] corruptions caught
 *        [13] first violation code [14] its detail [15] no-victim errors */
EXPORT uint32_t pc_h_fuzz(uint64_t seed, uint32_t n_cfg, uint32_t tokens_per_cfg, uint32_t* stats) {
    uint32_t c;
    rng_s = seed ? seed : 0x9E3779B97F4A7C15ULL;
    for (c = 0; c < n_cfg; c++) {
        const uint32_t k = 1u + rndn(PC_MAX_K), p = rndn(PC_MAX_P + 1u), nl = 1u + rndn(8u);
        const uint32_t need = k > p ? k : p;
        const uint32_t ne = need + 1u + rndn(48u);
        uint32_t pool_p0[8], order[8], sizes[8], L, t, i, j, nslot = 0u, base;
        pc_t* st;
        uint16_t picks[8 * PC_MAX_K], preds[8 * PC_MAX_P], hot[8][16];
        uint32_t nhot[8];
        for (L = 0; L < nl; L++) {
            sizes[L] = need + rndn(7u);
            order[L] = L;
            nhot[L] = 1u + rndn(16u);
            for (i = 0; i < 16u; i++) {
                hot[L][i] = (uint16_t)rndn(ne);
            }
        }
        for (L = nl; L > 1u; L--) { /* pools in a random order with random gaps */
            const uint32_t x = rndn(L), tmp = order[L - 1u];
            order[L - 1u] = order[x];
            order[x] = tmp;
        }
        base = rndn(3u);
        for (i = 0; i < nl; i++) {
            L = order[i];
            pool_p0[L] = base | (sizes[L] << 16);
            base += sizes[L] + rndn(3u);
        }
        nslot = base + rndn(3u);
        st = pc_h_new(nl, ne, nslot, k, p, pool_p0);
        if (!st || pc_init(st) || pc_check(st, 1u)) {
            stats[10]++;
            if (!stats[13]) {
                stats[13] = 100u + (st ? st->err : 99u);
            }
            pc_h_free(st);
            continue;
        }
        stats[0]++;
        for (t = 0; t < tokens_per_cfg; t++) {
            for (L = 0; L < nl; L++) { /* distinct picks, mostly from a drifting hot set */
                for (j = 0; j < k; j++) {
                    uint16_t e;
                    uint32_t dup, tries = 0u;
                    do {
                        e = (rndn(4u) && tries < 8u) ? hot[L][rndn(nhot[L])] : (uint16_t)rndn(ne);
                        dup = 0u;
                        for (i = 0; i < j; i++) {
                            dup |= picks[L * k + i] == e;
                        }
                        tries++;
                    } while (dup);
                    picks[L * k + j] = e;
                }
                if (rndn(8u) == 0u) {
                    hot[L][rndn(16u)] = (uint16_t)rndn(ne);
                }
            }
            for (L = 0; L < nl; L++) { /* predictions of layer L: often a real pick, else random (dups allowed) */
                for (j = 0; j < p; j++) {
                    preds[L * p + j] = rndn(10u) < 6u ? picks[L * k + rndn(k)] : (uint16_t)rndn(ne);
                }
            }
            for (L = 0; L < nl; L++) {
                pc_out_t o;
                const uint32_t np = (L + 1u < nl) ? p : 0u;
                uint32_t e = pc_layer(st, L, picks + L * k, np ? preds + (L + 1u) * p : picks, np, &o);
                if (!e) {
                    e = check_out(st, L, picks + L * k, &o) ? 200u + check_out(st, L, picks + L * k, &o) : 0u;
                }
                for (i = 0; !e && i < o.n_wait; i++) {
                    e = pc_commit(st, o.wait[i]);
                }
                for (j = 0; !e && j < k; j++) { /* every pick resident and VALID after its layer */
                    const uint32_t s = st->dir[L * ne + picks[L * k + j]];
                    if (s == PC_NONE || pc_state(st->rec[s * PC_REC_WORDS]) != PC_VALID) {
                        e = 300u;
                    }
                }
                if (!e) {
                    e = pc_check(st, 0u);
                    stats[9]++;
                }
                stats[2]++;
                stats[3] += o.n_ent;
                stats[4] += o.n_hit;
                stats[5] += o.n_miss;
                stats[6] += o.n_promote;
                stats[7] += o.n_cancel;
                stats[8] += o.n_prefetch;
                if (e) {
                    stats[10]++;
                    if (e == PC_ERR_NO_VICTIM) {
                        stats[15]++;
                    }
                    if (!stats[13]) {
                        stats[13] = e;
                        stats[14] = st->err_a | (st->err_b << 16);
                    }
                    break;
                }
            }
            if (st->err || stats[10]) {
                break;
            }
            if (pc_check(st, 1u)) {
                stats[10]++;
                if (!stats[13]) {
                    stats[13] = 400u + st->err_a;
                }
                break;
            }
            stats[9]++;
            stats[1]++;
            if (rndn(16u) == 0u) { /* corruption self-test on a clone: one random word must be caught */
                pc_t* cl = pc_h_clone(st);
                const uint32_t where = rndn(3u);
                stats[11]++;
                if (where == 0u) {
                    const uint32_t w = rndn(st->nslot * PC_REC_WORDS);
                    cl->rec[w] ^= 1u << rndn(32u);
                } else if (where == 1u) {
                    const uint32_t w = rndn(st->nl * PC_POOL_WORDS);
                    cl->pool[w] ^= 1u << rndn(32u);
                } else {
                    const uint32_t w = rndn(st->nl * st->ne);
                    cl->dir[w] ^= (uint16_t)(1u << rndn(16u));
                }
                if (pc_check(cl, 1u)) {
                    stats[12]++;
                }
                pc_h_free(cl);
            }
        }
        pc_h_free(st);
    }
    return stats[10];
}
