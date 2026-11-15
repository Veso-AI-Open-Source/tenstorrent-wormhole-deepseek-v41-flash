// mk41 DMK S role scalar policy (BRISC router top-6 + LRU slot directory + Request/Ready; NCRISC top-512 merge).
//
// CRITICAL INVARIANT (mx_expert.cpp:15,220): after selecting the top-6 experts by `s + bias` (ties -> lowest expert
// index), the 6 picks MUST be sorted by `expert` ID ASCENDING in `WorkOrderBlock.orders[0..5]` so the 54 MX workers
// reduce `(((((y_0 + y_1) + y_2) + y_3) + y_4) + y_5) + y_sh` in ascending expert order matching the reference!
#pragma once
#include <cstdint>
#include "dops.hpp"

namespace dmk::s_role {

using namespace mk41;

constexpr uint32_t N_EXP = 384, TOPK = 6, N_LAYERS = 40;
constexpr uint32_t SLOT_NONE = 0xFFFFu;

struct SlotRec {   // 8 B (plan dir_slots)
    uint8_t layer;
    uint8_t state;  // SlotState | (pin << 7)
    uint16_t gen;
    uint16_t prev, next;
};
static_assert(sizeof(SlotRec) == 8, "SlotRec size");

// Initialize per-layer LRU pools across n_slots if not already seeded by host
__attribute__((noinline)) inline void ensure_dir_init(DmCtx& c, uint32_t n_slots) {
    const uint32_t a = c.arena;
    volatile uint16_t tt_l1_ptr* slot_of = reinterpret_cast<volatile uint16_t tt_l1_ptr*>(a + s::OFF_dir_slot_of);
    volatile SlotRec tt_l1_ptr* slots = reinterpret_cast<volatile SlotRec tt_l1_ptr*>(a + s::OFF_dir_slots);
    volatile uint16_t tt_l1_ptr* pools = reinterpret_cast<volatile uint16_t tt_l1_ptr*>(a + s::OFF_dir_pools);
    volatile uint16_t tt_l1_ptr* slot_exp = reinterpret_cast<volatile uint16_t tt_l1_ptr*>(a + S_SLOT_EXP_BASE);
    for (uint32_t s = 0; s < 4425u; ++s) {
        slot_exp[s] = SLOT_NONE;
    }
    // Host pre-seeds dir_pools[0] != dir_pools[1] or slots[0].gen != 0 when pre-populated; build O(1) slot_exp[] once
    if (pools[0] != 0 || pools[1] != 0 || slots[0].gen != 0) {
        for (uint32_t L = 0; L < N_LAYERS; ++L) {
            for (uint32_t e = 0; e < N_EXP; ++e) {
                const uint16_t sl = slot_of[L * N_EXP + e];
                if (sl != SLOT_NONE && sl < 4425u) {
                    slot_exp[sl] = static_cast<uint16_t>(e);
                }
            }
        }
        return;
    }
    for (uint32_t i = 0; i < N_LAYERS * N_EXP; ++i) {
        slot_of[i] = SLOT_NONE;
    }
    if (n_slots < N_LAYERS * TOPK) {
        // Small single-layer test pool (e.g. 6..64 slots): assign all slots to every layer pool head..tail or layer 0
        for (uint32_t L = 0; L < N_LAYERS; ++L) {
            pools[2 * L] = 0;
            pools[2 * L + 1] = static_cast<uint16_t>(n_slots - 1);
        }
        for (uint32_t s = 0; s < n_slots; ++s) {
            slots[s].layer = 0;
            slots[s].state = static_cast<uint8_t>(SlotState::FREE);
            slots[s].gen = 0;
            slots[s].prev = (s == 0) ? SLOT_NONE : static_cast<uint16_t>(s - 1);
            slots[s].next = (s + 1 == n_slots) ? SLOT_NONE : static_cast<uint16_t>(s + 1);
        }
        return;
    }
    const uint32_t per_l = n_slots / N_LAYERS;
    const uint32_t rem_l = n_slots % N_LAYERS;
    uint32_t cur = 0;
    for (uint32_t L = 0; L < N_LAYERS; ++L) {
        const uint32_t cnt = per_l + (L < rem_l ? 1u : 0u);
        pools[2 * L] = static_cast<uint16_t>(cur);
        pools[2 * L + 1] = static_cast<uint16_t>(cur + cnt - 1u);
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t s = cur + i;
            slots[s].layer = static_cast<uint8_t>(L);
            slots[s].state = static_cast<uint8_t>(SlotState::FREE);
            slots[s].gen = 0;
            slots[s].prev = (i == 0) ? SLOT_NONE : static_cast<uint16_t>(s - 1);
            slots[s].next = (i + 1 == cnt) ? SLOT_NONE : static_cast<uint16_t>(s + 1);
        }
        cur += cnt;
    }
}

// Select top-6 by (key desc, index asc), THEN sort the 6 chosen expert IDs in ASCENDING expert order!
__attribute__((noinline)) inline void top6_sorted(const uint32_t* __restrict__ keys, uint32_t n, uint16_t* out) {
    uint32_t bk[TOPK];
    uint16_t bi[TOPK];
    for (uint32_t j = 0; j < TOPK; ++j) {
        bk[j] = 0;
        bi[j] = 0xFFFFu;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t k = keys[i];
        if (bi[TOPK - 1] != 0xFFFFu && k <= bk[TOPK - 1]) {
            continue;
        }
        uint32_t p = TOPK - 1;
        while (p > 0 && (bi[p - 1] == 0xFFFFu || k > bk[p - 1])) {
            bk[p] = bk[p - 1];
            bi[p] = bi[p - 1];
            --p;
        }
        bk[p] = k;
        bi[p] = static_cast<uint16_t>(i);
    }
    // Insertion-sort the 6 picked expert IDs ascending (0 < 1 < ... < 5)
    for (uint32_t i = 1; i < TOPK; ++i) {
        const uint16_t v = bi[i];
        uint32_t j = i;
        while (j > 0 && bi[j - 1] > v) {
            bi[j] = bi[j - 1];
            --j;
        }
        bi[j] = v;
    }
    for (uint32_t j = 0; j < TOPK; ++j) {
        out[j] = bi[j];
    }
}

__attribute__((noinline)) inline void lru_touch(volatile SlotRec tt_l1_ptr* slots, volatile uint16_t tt_l1_ptr* heads,
                                                uint32_t layer, uint32_t s) {
    const uint16_t p = slots[s].prev, nx = slots[s].next;
    if (p != SLOT_NONE) {
        slots[p].next = nx;
    }
    if (nx != SLOT_NONE) {
        slots[nx].prev = p;
    }
    if (heads[2 * layer] == s) {
        heads[2 * layer] = nx;
    }
    if (heads[2 * layer + 1] == s) {
        heads[2 * layer + 1] = p;
    }
    const uint16_t h = heads[2 * layer];
    slots[s].prev = SLOT_NONE;
    slots[s].next = h;
    if (h != SLOT_NONE) {
        slots[h].prev = static_cast<uint16_t>(s);
    }
    heads[2 * layer] = static_cast<uint16_t>(s);
    if (heads[2 * layer + 1] == SLOT_NONE) {
        heads[2 * layer + 1] = static_cast<uint16_t>(s);
    }
}

__attribute__((noinline)) inline void lru_to_tail(volatile SlotRec tt_l1_ptr* slots, volatile uint16_t tt_l1_ptr* heads,
                                                  uint32_t layer, uint32_t s) {
    if (heads[2 * layer + 1] == s) {
        return;
    }
    const uint16_t p = slots[s].prev, nx = slots[s].next;
    if (p != SLOT_NONE) {
        slots[p].next = nx;
    }
    if (nx != SLOT_NONE) {
        slots[nx].prev = p;
    }
    if (heads[2 * layer] == s) {
        heads[2 * layer] = nx;
    }
    if (heads[2 * layer + 1] == s) {
        heads[2 * layer + 1] = p;
    }
    const uint16_t tl = heads[2 * layer + 1];
    slots[s].prev = tl;
    slots[s].next = SLOT_NONE;
    if (tl != SLOT_NONE) {
        slots[tl].next = static_cast<uint16_t>(s);
    }
    heads[2 * layer + 1] = static_cast<uint16_t>(s);
    if (heads[2 * layer] == SLOT_NONE) {
        heads[2 * layer] = static_cast<uint16_t>(s);
    }
}

// Select top-6 (sorted ascending by expert ID) and push their raw s[pick[0..5]] into CB_sfpu_io (6 [1x32] pages)
// so TRISC runs OP_ROUTER_RENORM; returns picked expert IDs in `pick_out[0..5]`.
__attribute__((noinline)) inline void select_and_stage_renorm_dense(DmCtx& c, uint32_t rtr_out_rd, uint16_t* pick_out) {
    const uint32_t a = c.arena;
    const uint32_t* __restrict__ s_vals = reinterpret_cast<const uint32_t*>(rtr_out_rd);
    const uint32_t* __restrict__ k_vals = s_vals + 1024u;
    uint32_t* __restrict__ keys = reinterpret_cast<uint32_t*>(a + s::OFF_router_scores);
    for (uint32_t e = 0; e < N_EXP; ++e) {
        keys[e] = f32_key(k_vals[e]);
    }
    top6_sorted(keys, N_EXP, pick_out);

    const LocalCBInterface& cbi_io = get_local_cb_interface(s::CB_sfpu_io);
    const uint32_t cb_io_beg = cbi_io.fifo_limit - cbi_io.fifo_size;
    const uint32_t cb_io_end = cbi_io.fifo_limit;
    cb_reserve_back(s::CB_sfpu_io, TOPK);
    uint32_t wr_ptr = get_write_ptr(s::CB_sfpu_io);
    uint32_t last_wr = wr_ptr;
    for (uint32_t k = 0; k < TOPK; ++k) {
        uint32_t* __restrict__ wr = reinterpret_cast<uint32_t*>(wr_ptr);
        const uint32_t sv = s_vals[pick_out[k]];
        for (uint32_t i = 0; i < 32u; ++i) {
            wr[i] = sv;
        }
        last_wr = wr_ptr;
        wr_ptr += 128u;
        if (wr_ptr == cb_io_end) wr_ptr = cb_io_beg;
    }
    dmk_rs8::rs8_fence_l1(last_wr + 124u);
    cb_push_back_wrap(s::CB_sfpu_io, TOPK);
}

constexpr uint32_t MAX_PF = 12u;
constexpr uint32_t TOK_PF_CAP = 1024u;

#ifndef DMK_READY_STRIDE
#define DMK_READY_STRIDE 16u
#endif
#ifndef DMK_READY_MASK
#define DMK_READY_MASK 0xFFFFFFFFu
#endif

FORCE_INLINE bool rdy_is_busy(const uint32_t* rdy_busy, uint32_t slot) {
    const uint32_t idx = (slot & DMK_READY_MASK) & 1023u;
    return ((rdy_busy[idx >> 5] >> (idx & 31u)) & 1u) != 0u;
}

FORCE_INLINE void rdy_set_busy(uint32_t* rdy_busy, uint32_t slot) {
    const uint32_t idx = (slot & DMK_READY_MASK) & 1023u;
    rdy_busy[idx >> 5] |= (1u << (idx & 31u));
}

FORCE_INLINE void rdy_clear_busy(uint32_t* rdy_busy, uint32_t slot) {
    const uint32_t idx = (slot & DMK_READY_MASK) & 1023u;
    rdy_busy[idx >> 5] &= ~(1u << (idx & 31u));
}

struct PfQueue {
    uint32_t layer;
    uint32_t n;
    uint16_t slot[MAX_PF];
    uint16_t exp[MAX_PF];
    uint16_t gen[MAX_PF];
};

// Select top-K (K <= MAX_PF) expert IDs in DESCENDING score order (ties -> lowest expert index)
__attribute__((noinline)) inline void topk_desc(const uint32_t* __restrict__ keys, uint32_t n, uint32_t k_out,
                                                uint16_t* out) {
    uint32_t bk[MAX_PF];
    uint16_t bi[MAX_PF];
    for (uint32_t j = 0; j < k_out; ++j) {
        bk[j] = 0u;
        bi[j] = 0xFFFFu;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t k = keys[i];
        if (bi[k_out - 1u] != 0xFFFFu && k <= bk[k_out - 1u]) {
            continue;
        }
        uint32_t p = k_out - 1u;
        while (p > 0u && (bi[p - 1u] == 0xFFFFu || k > bk[p - 1u])) {
            bk[p] = bk[p - 1u];
            bi[p] = bi[p - 1u];
            --p;
        }
        bk[p] = k;
        bi[p] = static_cast<uint16_t>(i);
    }
    for (uint32_t j = 0; j < k_out; ++j) {
        out[j] = bi[j];
    }
}

__attribute__((noinline)) inline void select_top_preds_desc_dense(
    DmCtx& c, uint32_t rtr_out_rd, uint32_t k_out, uint16_t* pred_out,
    uint32_t margin_milli = DMK_PF_MARGIN_MILLI) {
    if (!k_out) return;
    if (k_out > MAX_PF) k_out = MAX_PF;
    const uint32_t a = c.arena;
    const uint32_t* __restrict__ k_vals = reinterpret_cast<const uint32_t*>(rtr_out_rd) + 1024u;
    uint32_t* __restrict__ keys = reinterpret_cast<uint32_t*>(a + s::OFF_router_scores);
    for (uint32_t e = 0; e < N_EXP; ++e) {
        keys[e] = f32_key(k_vals[e]);
    }
    const uint32_t k_top = (k_out > 7u) ? k_out : 7u;
    uint16_t top_buf[16];
    for (uint32_t i = 0; i < 16u; ++i) top_buf[i] = 0xFFFFu;
    topk_desc(keys, N_EXP, k_top, top_buf);

    const float* __restrict__ k_f32 = reinterpret_cast<const float*>(k_vals);
    const bool has_runner_up = (margin_milli > 0u) && (top_buf[6] < N_EXP);
    const float min_top6 = has_runner_up
        ? (k_f32[top_buf[6]] + static_cast<float>(margin_milli) * 0.001f)
        : -1.0e30f;
    const float floor_extra = (top_buf[5] < N_EXP) ? (k_f32[top_buf[5]] - 0.015f) : 1.0e30f;

    for (uint32_t r = 0u; r < k_out; ++r) {
        const uint16_t pe = top_buf[r];
        if (pe >= N_EXP) {
            pred_out[r] = 0xFFFFu;
        } else if (r < 3u) {
            pred_out[r] = pe;
        } else if (r < 6u) {
            pred_out[r] = (!has_runner_up || k_f32[pe] >= min_top6) ? pe : 0xFFFFu;
        } else {
            pred_out[r] = (margin_milli == 0u && k_f32[pe] >= floor_extra) ? pe : 0xFFFFu;
        }
    }
}

FORCE_INLINE void clear_slot_reverse(volatile uint16_t tt_l1_ptr* slot_of,
                                     volatile uint16_t tt_l1_ptr* slot_exp,
                                     uint32_t vic_layer,
                                     uint32_t slot) {
    const uint16_t old_e = (slot < 4425u) ? slot_exp[slot] : SLOT_NONE;
    if (old_e < N_EXP && slot_of[vic_layer * N_EXP + old_e] == slot) {
        slot_of[vic_layer * N_EXP + old_e] = SLOT_NONE;
    } else if (old_e >= N_EXP && old_e != SLOT_NONE) {
        for (uint32_t oe = 0; oe < N_EXP; ++oe) {
            if (slot_of[vic_layer * N_EXP + oe] == slot) {
                slot_of[vic_layer * N_EXP + oe] = SLOT_NONE;
                break;
            }
        }
    }
    if (slot < 4425u) {
        slot_exp[slot] = SLOT_NONE;
    }
}

// Build Request + WorkOrderBlock using renormalized weights w_bits[0..5], LRU directory, and lookahead PfQueue.
// Deterministic across all 8 chips (never branches directory state on asynchronous READY arrival). Returns req->n.
__attribute__((noinline)) inline uint32_t build_work_orders(
    DmCtx& c, uint32_t layer, uint32_t token, uint32_t seq,
    const uint16_t* pick, const uint32_t* w_bits,
    PfQueue& pfq, bool cancel_unpicked = true,
    const uint16_t* preds = nullptr, uint32_t npred = 0u, uint32_t max_pf_issue = 0u,
    uint32_t* tok_pf_slots = nullptr, uint32_t* tok_pf_n = nullptr,
    uint32_t* rdy_busy = nullptr, bool* out_any_loading = nullptr) {
    const uint32_t a = c.arena;
    volatile uint16_t tt_l1_ptr* slot_of = reinterpret_cast<volatile uint16_t tt_l1_ptr*>(a + s::OFF_dir_slot_of);
    volatile SlotRec tt_l1_ptr* slots = reinterpret_cast<volatile SlotRec tt_l1_ptr*>(a + s::OFF_dir_slots);
    volatile uint16_t tt_l1_ptr* pools = reinterpret_cast<volatile uint16_t tt_l1_ptr*>(a + s::OFF_dir_pools);
    volatile uint16_t tt_l1_ptr* slot_exp = reinterpret_cast<volatile uint16_t tt_l1_ptr*>(a + S_SLOT_EXP_BASE);
    volatile Request tt_l1_ptr* req = reinterpret_cast<volatile Request tt_l1_ptr*>(a + s::OFF_req_stage);
    volatile WorkOrderBlock tt_l1_ptr* wo = reinterpret_cast<volatile WorkOrderBlock tt_l1_ptr*>(a + s::OFF_wo_bcast);

    uint32_t n_ent = 0u;
    req->magic_ver = (MAGIC_Request & 0xFFFFFF00u) | 1u;
    req->seq = seq;
    req->token = token;
    req->layer = static_cast<uint16_t>(layer);
    req->flags = 0;
    wo->seq = seq;
    wo->layer = static_cast<uint16_t>(layer);
    wo->n = static_cast<uint8_t>(TOPK);
    wo->flags = 0;
    wo->token = token;
    wo->dir_hash = 0;

    // 1. Resolve lookahead prefetches issued at layer - 1 for `layer`:
    //    - PROMOTE picked prefetches to urgent host priority.
    //    - Leave unpicked prefetches in `slot_of` (LOADING -> promoted to VALID 2 tokens later after {AUX} retires)
    //      so lookahead prefetches enrich the warm 4246-slot pool without stalling inter-token execution!
    uint32_t promoted_mask = 0u;
    if (pfq.n > 0u && pfq.layer == layer) {
        for (uint32_t i = 0; i < pfq.n && n_ent < 14u; ++i) {
            const uint16_t ps = pfq.slot[i];
            const uint16_t pe = pfq.exp[i];
            const uint16_t pg = pfq.gen[i];
            bool picked = false;
            for (uint32_t j = 0; j < TOPK; ++j) {
                if (pick[j] == pe) {
                    picked = true;
                    promoted_mask |= (1u << j);
                    break;
                }
            }
            if (picked) {
                volatile RequestEntry tt_l1_ptr* re = &req->entries[n_ent++];
                re->kind = static_cast<uint8_t>(ReqKind::PROMOTE);
                re->layer = static_cast<uint8_t>(layer);
                re->expert = pe;
                re->slot = ps;
                re->gen = pg;
            } else if (cancel_unpicked) {
                clear_slot_reverse(slot_of, slot_exp, layer, ps);
                slots[ps].state = static_cast<uint8_t>(SlotState::FREE);
                lru_to_tail(slots, pools, slots[ps].layer, ps);
                volatile RequestEntry tt_l1_ptr* re = &req->entries[n_ent++];
                re->kind = static_cast<uint8_t>(ReqKind::CANCEL);
                re->layer = static_cast<uint8_t>(layer);
                re->expert = pe;
                re->slot = ps;
                re->gen = pg;
            }
        }
        pfq.n = 0u;
    } else if (pfq.n > 0u) {
        pfq.n = 0u;
    }

    // 2. Pin already-resident / promoted picks of `layer`, then allocate DEMAND slots for any remaining misses
    for (uint32_t j = 0; j < TOPK; ++j) {
        const uint16_t s = slot_of[layer * N_EXP + pick[j]];
        if (s != SLOT_NONE) {
            const bool was_loading = ((slots[s].state & 0x7Fu) == static_cast<uint8_t>(SlotState::LOADING));
            slots[s].state = static_cast<uint8_t>(slots[s].state | 0x80u);
            if (was_loading && ((promoted_mask & (1u << j)) == 0u) && n_ent < 14u) {
                volatile RequestEntry tt_l1_ptr* re = &req->entries[n_ent++];
                re->kind = static_cast<uint8_t>(ReqKind::PROMOTE);
                re->layer = static_cast<uint8_t>(layer);
                re->expert = pick[j];
                re->slot = s;
                re->gen = slots[s].gen;
            }
        }
    }

    for (uint32_t j = 0; j < TOPK; ++j) {
        const uint32_t e = pick[j];
        uint32_t slot = slot_of[layer * N_EXP + e];
        if (slot == SLOT_NONE) {
            uint32_t cand = pools[2 * layer + 1];
            while (cand != SLOT_NONE &&
                   ((slots[cand].state & 0x80u) != 0u ||
                    (slots[cand].state & 0x7Fu) == static_cast<uint8_t>(SlotState::LOADING) ||
                    (rdy_busy != nullptr && rdy_is_busy(rdy_busy, cand)))) {
                cand = slots[cand].prev;
            }
            slot = cand;
            if (slot != SLOT_NONE) {
                clear_slot_reverse(slot_of, slot_exp, slots[slot].layer, slot);
                if (slot < 4425u) {
                    slot_exp[slot] = static_cast<uint16_t>(e);
                }
                slots[slot].layer = static_cast<uint8_t>(layer);
                slots[slot].state = static_cast<uint8_t>(SlotState::LOADING) | 0x80u;
                if (rdy_busy != nullptr) {
                    rdy_set_busy(rdy_busy, slot);
                }
                uint16_t ng = static_cast<uint16_t>(slots[slot].gen + 1u);
                if (ng == 0u) ng = 1u;
                slots[slot].gen = ng;
                if (tok_pf_slots != nullptr && tok_pf_n != nullptr && *tok_pf_n < TOK_PF_CAP) {
                    tok_pf_slots[(*tok_pf_n)++] = (static_cast<uint32_t>(ng) << 16) | static_cast<uint32_t>(slot);
                }
                slot_of[layer * N_EXP + e] = static_cast<uint16_t>(slot);
                if (n_ent < 14u) {
                    volatile RequestEntry tt_l1_ptr* re = &req->entries[n_ent++];
                    re->kind = static_cast<uint8_t>(ReqKind::DEMAND);
                    re->layer = static_cast<uint8_t>(layer);
                    re->expert = static_cast<uint16_t>(e);
                    re->slot = static_cast<uint16_t>(slot);
                    re->gen = ng;
                }
            }
        }
        if (slot != SLOT_NONE) {
            lru_touch(slots, pools, slots[slot].layer, slot);
        }
        volatile WorkOrder tt_l1_ptr* w = &wo->orders[j];
        w->seq = seq;
        w->layer = static_cast<uint8_t>(layer);
        w->pick = static_cast<uint8_t>(j);
        w->kind = static_cast<uint8_t>(WoKind::ROUTED);
        w->fmt = static_cast<uint8_t>(UnitFmt::MX);
        w->slot = static_cast<uint16_t>(slot);
        w->expert = static_cast<uint16_t>(e);
        union { uint32_t u; float f; } u = {w_bits[j]};
        w->weight = u.f;
    }

    bool any_loading = false;
    for (uint32_t j = 0; j < TOPK; ++j) {
        const uint16_t s = wo->orders[j].slot;
        if (s != SLOT_NONE) {
            const uint8_t st = static_cast<uint8_t>(slots[s].state & 0x7Fu);
            slots[s].state = st;
            if (st == static_cast<uint8_t>(SlotState::LOADING)) {
                any_loading = true;
            }
        }
    }
    if (out_any_loading != nullptr) {
        *out_any_loading = any_loading;
    }

    // 3. Optional inline lookahead PREFETCH for `layer + 1`: allocate at LRU tail (NO lru_touch!) so unpicked
    //    speculative prefetches never cascade-evict active warm slots; picked ones are promoted by Step 2 above!
    const uint32_t next_layer = layer + 1u;
    if (preds != nullptr && npred > 0u && max_pf_issue > 0u && next_layer < N_LAYERS &&
        pools[2u * next_layer] != pools[2u * layer]) {
        pfq.layer = next_layer;
        pfq.n = 0u;
        for (uint32_t p = 0; p < npred && pfq.n < max_pf_issue && n_ent < 14u; ++p) {
            const uint32_t pe = preds[p];
            if (pe >= N_EXP || slot_of[next_layer * N_EXP + pe] != SLOT_NONE) {
                continue;
            }
            uint32_t cand = pools[2u * next_layer + 1u];
            while (cand != SLOT_NONE &&
                   ((slots[cand].state & 0x80u) != 0u ||
                    (slots[cand].state & 0x7Fu) == static_cast<uint8_t>(SlotState::LOADING) ||
                    (rdy_busy != nullptr && rdy_is_busy(rdy_busy, cand)))) {
                cand = slots[cand].prev;
            }
            if (cand == SLOT_NONE) {
                break;
            }
            clear_slot_reverse(slot_of, slot_exp, slots[cand].layer, cand);
            if (cand < 4425u) {
                slot_exp[cand] = static_cast<uint16_t>(pe);
            }
            slots[cand].layer = static_cast<uint8_t>(next_layer);
            slots[cand].state = static_cast<uint8_t>(SlotState::LOADING);
            if (rdy_busy != nullptr) {
                rdy_set_busy(rdy_busy, cand);
            }
            uint16_t ng = static_cast<uint16_t>(slots[cand].gen + 1u);
            if (ng == 0u) ng = 1u;
            slots[cand].gen = ng;
            slot_of[next_layer * N_EXP + pe] = static_cast<uint16_t>(cand);
            lru_to_tail(slots, pools, next_layer, cand);

            volatile RequestEntry tt_l1_ptr* re = &req->entries[n_ent++];
            re->kind = static_cast<uint8_t>(ReqKind::PREFETCH);
            re->layer = static_cast<uint8_t>(next_layer);
            re->expert = static_cast<uint16_t>(pe);
            re->slot = static_cast<uint16_t>(cand);
            re->gen = ng;

            pfq.slot[pfq.n] = static_cast<uint16_t>(cand);
            pfq.exp[pfq.n] = static_cast<uint16_t>(pe);
            pfq.gen[pfq.n] = ng;
            ++pfq.n;
            if (tok_pf_slots != nullptr && tok_pf_n != nullptr && *tok_pf_n < TOK_PF_CAP) {
                tok_pf_slots[(*tok_pf_n)++] = (static_cast<uint32_t>(ng) << 16) | static_cast<uint32_t>(cand);
            }
        }
    }

    req->n = static_cast<uint8_t>(n_ent);
    return n_ent;
}

// Build decoupled post-WO_BCAST PREFETCH Request for `next_layer` while MX workers execute `layer`.
// Leaves speculative prefetches at the LRU tail until actually picked by `next_layer` (zero warm-pool cascade).
__attribute__((noinline)) inline uint32_t build_prefetch_request(
    DmCtx& c, uint32_t next_layer, uint32_t token, uint32_t seq,
    const uint16_t* preds, uint32_t npred, uint32_t max_pf_issue,
    PfQueue& pfq, uint32_t* tok_pf_slots, uint32_t* tok_pf_n, uint32_t* rdy_busy = nullptr) {
    pfq.n = 0u;
    if (preds == nullptr || npred == 0u || max_pf_issue == 0u || next_layer >= N_LAYERS) {
        return 0u;
    }
    const uint32_t a = c.arena;
    volatile uint16_t tt_l1_ptr* slot_of = reinterpret_cast<volatile uint16_t tt_l1_ptr*>(a + s::OFF_dir_slot_of);
    volatile SlotRec tt_l1_ptr* slots = reinterpret_cast<volatile SlotRec tt_l1_ptr*>(a + s::OFF_dir_slots);
    volatile uint16_t tt_l1_ptr* pools = reinterpret_cast<volatile uint16_t tt_l1_ptr*>(a + s::OFF_dir_pools);
    volatile uint16_t tt_l1_ptr* slot_exp = reinterpret_cast<volatile uint16_t tt_l1_ptr*>(a + S_SLOT_EXP_BASE);
    volatile Request tt_l1_ptr* req = reinterpret_cast<volatile Request tt_l1_ptr*>(a + s::OFF_req_stage);
    if (next_layer > 0u && pools[2u * next_layer] == pools[2u * (next_layer - 1u)]) {
        return 0u;
    }

    uint32_t n_ent = 0u;
    req->magic_ver = (MAGIC_Request & 0xFFFFFF00u) | 1u;
    req->seq = seq;
    req->token = token;
    req->layer = static_cast<uint16_t>(next_layer);
    req->flags = 0u;

    pfq.layer = next_layer;
    for (uint32_t p = 0; p < npred && pfq.n < max_pf_issue && n_ent < 14u; ++p) {
        const uint32_t pe = preds[p];
        if (pe >= N_EXP || slot_of[next_layer * N_EXP + pe] != SLOT_NONE) {
            continue;
        }
        uint32_t cand = pools[2u * next_layer + 1u];
        while (cand != SLOT_NONE &&
               ((slots[cand].state & 0x80u) != 0u ||
                (slots[cand].state & 0x7Fu) == static_cast<uint8_t>(SlotState::LOADING) ||
                (rdy_busy != nullptr && rdy_is_busy(rdy_busy, cand)))) {
            cand = slots[cand].prev;
        }
        if (cand == SLOT_NONE) {
            break;
        }
        clear_slot_reverse(slot_of, slot_exp, slots[cand].layer, cand);
        if (cand < 4425u) {
            slot_exp[cand] = static_cast<uint16_t>(pe);
        }
        slots[cand].layer = static_cast<uint8_t>(next_layer);
        slots[cand].state = static_cast<uint8_t>(SlotState::LOADING);
        if (rdy_busy != nullptr) {
            rdy_set_busy(rdy_busy, cand);
        }
        uint16_t ng = static_cast<uint16_t>(slots[cand].gen + 1u);
        if (ng == 0u) ng = 1u;
        slots[cand].gen = ng;
        slot_of[next_layer * N_EXP + pe] = static_cast<uint16_t>(cand);
        lru_to_tail(slots, pools, next_layer, cand);

        volatile RequestEntry tt_l1_ptr* re = &req->entries[n_ent++];
        re->kind = static_cast<uint8_t>(ReqKind::PREFETCH);
        re->layer = static_cast<uint8_t>(next_layer);
        re->expert = static_cast<uint16_t>(pe);
        re->slot = static_cast<uint16_t>(cand);
        re->gen = ng;

        pfq.slot[pfq.n] = static_cast<uint16_t>(cand);
        pfq.exp[pfq.n] = static_cast<uint16_t>(pe);
        pfq.gen[pfq.n] = ng;
        ++pfq.n;
        if (tok_pf_slots != nullptr && tok_pf_n != nullptr && *tok_pf_n < TOK_PF_CAP) {
            tok_pf_slots[(*tok_pf_n)++] = (static_cast<uint32_t>(ng) << 16) | static_cast<uint32_t>(cand);
        }
    }

    req->n = static_cast<uint8_t>(n_ent);
    return n_ent;
}

#ifndef DMK_READY_STRIDE
#define DMK_READY_STRIDE 16u
#endif
#ifndef DMK_READY_MASK
#define DMK_READY_MASK 0xFFFFFFFFu
#endif

__attribute__((noinline)) inline bool post_request(DmCtx& c, uint32_t io_xy, uint32_t ring_l1, uint32_t ctl_l1,
                                                   uint32_t wr) {
    const volatile uint32_t tt_l1_ptr* rd_mir =
        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.arena + s::OFF_io_rd_mirror);
    const uint64_t t0 = dmk_now();
    for (;;) {
        invalidate_l1_cache();
        if (static_cast<int32_t>(wr - rd_mir[0]) < 16) break;
        if (dmk_now() - t0 > c.deadman) {
            volatile uint32_t tt_l1_ptr* d = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.diag);
            d[0] = 0xDEAD0086u;
            d[1] = wr;
            d[2] = rd_mir[0];
            c.cnt[CNT_DEADMAN] = c.cnt[CNT_DEADMAN] + 1u;
            return false;
        }
    }
    const uint32_t x = io_xy & 0xFFu, y = (io_xy >> 8) & 0xFFu;
    dmk_rs8::rs8_fence_l1(c.arena + s::OFF_req_stage + 124u);
    noc_async_write(c.arena + s::OFF_req_stage, get_noc_addr(x, y, ring_l1 + (wr & 15u) * 128u), 128u);
    noc_async_writes_flushed();
    noc_semaphore_inc(get_noc_addr(x, y, ctl_l1), 1u);
    return true;
}

__attribute__((noinline)) inline uint32_t poll_ready(DmCtx& c, uint32_t ready_base,
                                                     const volatile WorkOrderBlock tt_l1_ptr* wo) {
    uint32_t ready_mask = 0;
    volatile SlotRec tt_l1_ptr* slots = reinterpret_cast<volatile SlotRec tt_l1_ptr*>(c.arena + s::OFF_dir_slots);
    invalidate_l1_cache();
    for (uint32_t j = 0; j < wo->n; ++j) {
        const uint32_t slot = wo->orders[j].slot;
        const uint8_t st = slots[slot].state & 0x7Fu;
        if (st == static_cast<uint8_t>(SlotState::VALID)) {
            ready_mask |= 1u << j;
            continue;
        }
        if (!ready_base) {
            slots[slot].state = (slots[slot].state & 0x80u) | static_cast<uint8_t>(SlotState::VALID);
            ready_mask |= 1u << j;
            continue;
        }
        const volatile Ready tt_l1_ptr* r = reinterpret_cast<const volatile Ready tt_l1_ptr*>(
            ready_base + (slot & DMK_READY_MASK) * DMK_READY_STRIDE);
        const uint32_t want_gen = slots[slot].gen;
        const uint32_t want_le = (static_cast<uint32_t>(wo->orders[j].expert) << 16) | static_cast<uint32_t>(wo->layer);
        const uint32_t got_gen = r->gen;
        const uint32_t got_le = (static_cast<uint32_t>(r->expert) << 16) | static_cast<uint32_t>(r->layer);
        const uint32_t got_seq = r->req_seq;
        const uint32_t got_xor = r->xor_tag;
        if (got_gen == want_gen && got_le == want_le &&
            got_xor == (got_gen ^ got_le ^ got_seq ^ 0xA5A55A5Au)) {
            slots[slot].state = (slots[slot].state & 0x80u) | static_cast<uint8_t>(SlotState::VALID);
            ready_mask |= 1u << j;
        }
    }
    return ready_mask;
}

// Global top-512 merge across 8 chips' local top-k lists: each chip i writes `per_list` entries of `{u32 idx, u16 key, u16 pad}`
// (8 B/entry, 512 * 8 = 4096 B/chip -> 8 * 4096 = 32768 B? Wait: SIZE_top512_land = 24576 B = 8 * 3072 B = 8 * 512 * 6 B!
// Packing keys[512] u16 (1024 B) + idxs[512] u32 (2048 B) = 3072 B per chip -> 8 * 3072 = 24,576 B = SIZE_top512_land EXACTLY!)
__attribute__((noinline)) inline uint32_t merge_top512(DmCtx& c, uint32_t nlists, uint32_t per_list, uint32_t k,
                                                       uint32_t land_off = s::OFF_top512_land) {
    invalidate_l1_cache();
    const uint32_t a = c.arena;
    uint32_t* __restrict__ out = reinterpret_cast<uint32_t*>(a + s::OFF_merge_out);
    uint32_t* __restrict__ hist = out + 512u;
    uint32_t* __restrict__ tmp = out + 768u;
    uint32_t* __restrict__ lo_hist = reinterpret_cast<uint32_t*>(a + s::OFF_hist_land);
    uint32_t* __restrict__ ties = lo_hist + 256u;

    for (uint32_t b = 0u; b < 256u; ++b) {
        hist[b] = 0u;
    }
    uint32_t cn_arr[8] = {};
    for (uint32_t ci = 0u; ci < nlists; ++ci) {
        const uint16_t* __restrict__ ck = reinterpret_cast<const uint16_t*>(a + land_off + ci * 3072u);
        const uint32_t* __restrict__ cidx = reinterpret_cast<const uint32_t*>(a + land_off + ci * 3072u + 1024u);
        uint32_t cn = (ck[0] == 0u) ? 0u : (cidx[0] >> 20);
        if (cn > per_list) cn = per_list;
        cn_arr[ci] = cn;
        for (uint32_t i = 0u; i < cn; ++i) {
            ++hist[ck[i] >> 8];
        }
    }
    uint32_t above = 0u, bin = 255u;
    for (;; --bin) {
        if (above + hist[bin] >= k || bin == 0u) {
            break;
        }
        above += hist[bin];
    }
    uint32_t n = 0u;
    if (above + hist[bin] == k) {
        for (uint32_t ci = 0u; ci < nlists && n < k; ++ci) {
            const uint32_t cn = cn_arr[ci];
            const uint16_t* __restrict__ ck = reinterpret_cast<const uint16_t*>(a + land_off + ci * 3072u);
            const uint32_t* __restrict__ cidx = reinterpret_cast<const uint32_t*>(a + land_off + ci * 3072u + 1024u);
            for (uint32_t i = 0u; i < cn && n < k; ++i) {
                if ((ck[i] >> 8) >= bin) {
                    out[n++] = cidx[i] & 0xFFFFFu;
                }
            }
        }
    } else {
        const bool use_tmp_bin = (hist[bin] <= 896u);
        uint32_t nb = 0u;
        for (uint32_t l = 0u; l < 256u; ++l) {
            lo_hist[l] = 0u;
        }
        for (uint32_t ci = 0u; ci < nlists; ++ci) {
            const uint32_t cn = cn_arr[ci];
            const uint16_t* __restrict__ ck = reinterpret_cast<const uint16_t*>(a + land_off + ci * 3072u);
            const uint32_t* __restrict__ cidx = reinterpret_cast<const uint32_t*>(a + land_off + ci * 3072u + 1024u);
            for (uint32_t i = 0u; i < cn; ++i) {
                const uint16_t kv = ck[i];
                const uint32_t hi = kv >> 8;
                if (hi > bin) {
                    if (n < k) {
                        out[n++] = cidx[i] & 0xFFFFFu;
                    }
                } else if (hi == bin) {
                    ++lo_hist[kv & 0xFFu];
                    if (use_tmp_bin) {
                        tmp[2u * nb] = kv;
                        tmp[2u * nb + 1u] = cidx[i] & 0xFFFFFu;
                        ++nb;
                    }
                }
            }
        }
        if (n < k) {
            const uint32_t need_lo = k - n;
            uint32_t lo_above = 0u, cut_lo = 255u;
            for (;; --cut_lo) {
                if (lo_above + lo_hist[cut_lo] >= need_lo || cut_lo == 0u) break;
                lo_above += lo_hist[cut_lo];
            }
            const uint16_t cut_kv = static_cast<uint16_t>((bin << 8) | cut_lo);
            uint32_t nt = 0u;
            if (use_tmp_bin) {
                for (uint32_t m = 0u; m < nb; ++m) {
                    const uint16_t kv = static_cast<uint16_t>(tmp[2u * m]);
                    const uint32_t idx = tmp[2u * m + 1u];
                    if (kv > cut_kv) {
                        if (n < k) out[n++] = idx;
                    } else if (kv == cut_kv) {
                        ties[nt++] = idx;
                    }
                }
            } else {
                for (uint32_t ci = 0u; ci < nlists; ++ci) {
                    const uint32_t cn = cn_arr[ci];
                    const uint16_t* __restrict__ ck = reinterpret_cast<const uint16_t*>(a + land_off + ci * 3072u);
                    const uint32_t* __restrict__ cidx =
                        reinterpret_cast<const uint32_t*>(a + land_off + ci * 3072u + 1024u);
                    for (uint32_t i = 0u; i < cn; ++i) {
                        const uint16_t kv = ck[i];
                        if ((kv >> 8) == bin) {
                            if (kv > cut_kv) {
                                if (n < k) out[n++] = cidx[i] & 0xFFFFFu;
                            } else if (kv == cut_kv) {
                                ties[nt++] = cidx[i] & 0xFFFFFu;
                            }
                        }
                    }
                }
            }
            if (n < k && nt > 0u) {
                const uint32_t want_ties = k - n;
                if (nt <= want_ties) {
                    for (uint32_t t = 0u; t < nt; ++t) out[n++] = ties[t];
                } else {
                    uint32_t prefix = 0u;
                    uint32_t rem_t = want_ties;
                    for (int shift = 16; shift >= 0 && rem_t > 0u; shift -= 8) {
                        for (uint32_t b = 0u; b < 256u; ++b) lo_hist[b] = 0u;
                        const uint32_t mask_hi = (shift == 16) ? 0u : ((shift == 8) ? 0xFF0000u : 0xFFFF00u);
                        for (uint32_t t = 0u; t < nt; ++t) {
                            const uint32_t v = ties[t];
                            if ((v & mask_hi) == prefix) ++lo_hist[(v >> shift) & 0xFFu];
                        }
                        uint32_t byte_cut = 0u;
                        for (; byte_cut < 255u; ++byte_cut) {
                            if (lo_hist[byte_cut] >= rem_t) break;
                            rem_t -= lo_hist[byte_cut];
                        }
                        for (uint32_t t = 0u; t < nt && n < k; ++t) {
                            const uint32_t v = ties[t];
                            if ((v & mask_hi) == prefix && ((v >> shift) & 0xFFu) < byte_cut) {
                                out[n++] = v;
                            }
                        }
                        prefix |= (byte_cut << shift);
                    }
                    for (uint32_t t = 0u; t < nt && n < k; ++t) {
                        if (ties[t] == prefix) out[n++] = prefix;
                    }
                }
            }
        }
    }
    if (n > 1u) {
        uint32_t or_all = 0u;
        for (uint32_t i = 0u; i < n; ++i) or_all |= out[i];
        uint32_t* src = out;
        uint32_t* dst = tmp;
        for (uint32_t shift = 0u; shift <= 16u; shift += 8u) {
            if (shift == 16u && (or_all >> 16) == 0u) break;
            for (uint32_t b = 0u; b < 256u; ++b) lo_hist[b] = 0u;
            for (uint32_t i = 0u; i < n; ++i) ++lo_hist[(src[i] >> shift) & 0xFFu];
            uint32_t sum = 0u;
            for (uint32_t b = 0u; b < 256u; ++b) {
                const uint32_t cnt = lo_hist[b];
                lo_hist[b] = sum;
                sum += cnt;
            }
            for (uint32_t i = 0u; i < n; ++i) {
                const uint32_t v = src[i];
                dst[lo_hist[(v >> shift) & 0xFFu]++] = v;
            }
            uint32_t* swp = src;
            src = dst;
            dst = swp;
        }
        if (src != out) {
            for (uint32_t i = 0u; i < n; ++i) out[i] = src[i];
        }
    }
    if (n) {
        dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(&out[n - 1u]));
    }
    return n;
}

// Merge 8 chips' local top-2048 packed candidate blocks (`uint32_t packed = (bkey << 16) | (0xFFFF - lb)`, chip stride
// 8192 B = 2048 u32 at `cand_land_off`) into bit-packed `c.arena + S_CAND_BITS_OFF` (`1` bit per 8-entry block `b`,
// up to 131,072 blocks = 16,384 B for full 1,048,576-token context), pinning `pinned_b = (n_c - 1) >> 3` and selecting
// the top 2047 remaining blocks by `(bkey desc, b asc)`. Returns byte length aligned up to 16 B.
__attribute__((noinline)) inline uint32_t merge_cand_blocks_2048(DmCtx& c, uint32_t n_c, uint32_t cand_land_off) {
    invalidate_l1_cache();
    const uint32_t a = c.arena;
    const uint32_t nb = (n_c + 7u) >> 3;
    uint8_t* __restrict__ cand_bits = reinterpret_cast<uint8_t*>(a + S_CAND_BITS_OFF);
    const uint32_t wr_bytes = (((nb + 7u) >> 3) + 15u) & ~15u;
    for (uint32_t i = 0u; i < wr_bytes; ++i) {
        cand_bits[i] = 0u;
    }
    if (nb <= 2048u) {
        for (uint32_t b = 0u; b < nb; ++b) {
            cand_bits[b >> 3] = static_cast<uint8_t>(cand_bits[b >> 3] | (1u << (b & 7u)));
        }
        if (wr_bytes >= 4u) {
            dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(cand_bits) + wr_bytes - 4u);
        }
        return wr_bytes;
    }
    const uint32_t pinned_b = (n_c - 1u) >> 3;
    cand_bits[pinned_b >> 3] = static_cast<uint8_t>(cand_bits[pinned_b >> 3] | (1u << (pinned_b & 7u)));
    const uint32_t want = 2047u;

    uint32_t* __restrict__ hist = reinterpret_cast<uint32_t*>(a + s::OFF_hist_land);
    for (uint32_t h = 0u; h < 256u; ++h) hist[h] = 0u;

    const uint32_t* __restrict__ land32 = reinterpret_cast<const uint32_t*>(a + cand_land_off);
    for (uint32_t ci = 0u; ci < 8u; ++ci) {
        const uint32_t* __restrict__ clist = land32 + ci * 2048u;
        for (uint32_t i = 0u; i < 2048u; ++i) {
            const uint32_t pk = clist[i];
            if (!pk) break;
            const uint32_t lb = 0xFFFFu - (pk & 0xFFFFu);
            const uint32_t b = (lb << 3) | ci;
            if (b < nb && b != pinned_b) {
                ++hist[pk >> 24];
            }
        }
    }
    uint32_t above = 0u, cut_hi = 255u;
    for (;; --cut_hi) {
        if (above + hist[cut_hi] >= want || cut_hi == 0u) break;
        above += hist[cut_hi];
    }
    uint32_t* __restrict__ lo_hist = hist + 256u;
    for (uint32_t l = 0u; l < 256u; ++l) lo_hist[l] = 0u;

    uint32_t picked = 0u;
    for (uint32_t ci = 0u; ci < 8u; ++ci) {
        const uint32_t* __restrict__ clist = land32 + ci * 2048u;
        for (uint32_t i = 0u; i < 2048u; ++i) {
            const uint32_t pk = clist[i];
            if (!pk) break;
            const uint32_t lb = 0xFFFFu - (pk & 0xFFFFu);
            const uint32_t b = (lb << 3) | ci;
            if (b >= nb || b == pinned_b) continue;
            const uint32_t hi = pk >> 24;
            if (hi > cut_hi) {
                if (picked < want) {
                    cand_bits[b >> 3] = static_cast<uint8_t>(cand_bits[b >> 3] | (1u << (b & 7u)));
                    ++picked;
                }
            } else if (hi == cut_hi) {
                ++lo_hist[(pk >> 16) & 0xFFu];
            }
        }
    }
    if (picked < want) {
        const uint32_t need_lo = want - picked;
        uint32_t lo_above = 0u, cut_lo = 255u;
        for (;; --cut_lo) {
            if (lo_above + lo_hist[cut_lo] >= need_lo || cut_lo == 0u) break;
            lo_above += lo_hist[cut_lo];
        }
        const uint16_t cut_bk = static_cast<uint16_t>((cut_hi << 8) | cut_lo);
        uint32_t* __restrict__ ties = hist + 512u;  // 5,632 u32 capacity in OFF_hist_land
        uint32_t nt = 0u;
        for (uint32_t ci = 0u; ci < 8u; ++ci) {
            const uint32_t* __restrict__ clist = land32 + ci * 2048u;
            for (uint32_t i = 0u; i < 2048u; ++i) {
                const uint32_t pk = clist[i];
                if (!pk) break;
                if ((pk >> 24) == cut_hi) {
                    const uint32_t lb = 0xFFFFu - (pk & 0xFFFFu);
                    const uint32_t b = (lb << 3) | ci;
                    if (b >= nb || b == pinned_b) continue;
                    const uint16_t bk = static_cast<uint16_t>(pk >> 16);
                    if (bk > cut_bk) {
                        if (picked < want) {
                            cand_bits[b >> 3] = static_cast<uint8_t>(cand_bits[b >> 3] | (1u << (b & 7u)));
                            ++picked;
                        }
                    } else if (bk == cut_bk) {
                        if (nt < 5632u) ties[nt] = b;
                        ++nt;
                    }
                }
            }
        }
        if (picked < want && nt > 0u) {
            const uint32_t want_ties = want - picked;
            if (nt <= want_ties && nt <= 5632u) {
                for (uint32_t t = 0u; t < nt; ++t) {
                    const uint32_t b = ties[t];
                    cand_bits[b >> 3] = static_cast<uint8_t>(cand_bits[b >> 3] | (1u << (b & 7u)));
                    ++picked;
                }
            } else {
                uint32_t prefix = 0u;
                uint32_t rem_t = (nt <= want_ties) ? nt : want_ties;
                for (int shift = 16; shift >= 0 && rem_t > 0u; shift -= 8) {
                    for (uint32_t h = 0u; h < 256u; ++h) lo_hist[h] = 0u;
                    const uint32_t mask_hi = (shift == 16) ? 0u : ((shift == 8) ? 0xFF0000u : 0xFFFF00u);
                    if (nt <= 5632u) {
                        for (uint32_t t = 0u; t < nt; ++t) {
                            const uint32_t b = ties[t];
                            if ((b & mask_hi) == prefix) ++lo_hist[(b >> shift) & 0xFFu];
                        }
                    } else {
                        for (uint32_t ci = 0u; ci < 8u; ++ci) {
                            const uint32_t* __restrict__ clist = land32 + ci * 2048u;
                            for (uint32_t i = 0u; i < 2048u; ++i) {
                                const uint32_t pk = clist[i];
                                if (!pk) break;
                                if ((pk >> 16) == cut_bk) {
                                    const uint32_t b = ((0xFFFFu - (pk & 0xFFFFu)) << 3) | ci;
                                    if (b < nb && b != pinned_b && (b & mask_hi) == prefix) ++lo_hist[(b >> shift) & 0xFFu];
                                }
                            }
                        }
                    }
                    uint32_t byte_cut = 0u;
                    for (; byte_cut < 255u; ++byte_cut) {
                        if (lo_hist[byte_cut] >= rem_t) break;
                        rem_t -= lo_hist[byte_cut];
                    }
                    if (nt <= 5632u) {
                        for (uint32_t t = 0u; t < nt && picked < want; ++t) {
                            const uint32_t b = ties[t];
                            if ((b & mask_hi) == prefix && ((b >> shift) & 0xFFu) < byte_cut) {
                                cand_bits[b >> 3] = static_cast<uint8_t>(cand_bits[b >> 3] | (1u << (b & 7u)));
                                ++picked;
                            }
                        }
                    } else {
                        for (uint32_t ci = 0u; ci < 8u && picked < want; ++ci) {
                            const uint32_t* __restrict__ clist = land32 + ci * 2048u;
                            for (uint32_t i = 0u; i < 2048u && picked < want; ++i) {
                                const uint32_t pk = clist[i];
                                if (!pk) break;
                                if ((pk >> 16) == cut_bk) {
                                    const uint32_t b = ((0xFFFFu - (pk & 0xFFFFu)) << 3) | ci;
                                    if (b < nb && b != pinned_b && (b & mask_hi) == prefix && ((b >> shift) & 0xFFu) < byte_cut) {
                                        cand_bits[b >> 3] = static_cast<uint8_t>(cand_bits[b >> 3] | (1u << (b & 7u)));
                                        ++picked;
                                    }
                                }
                            }
                        }
                    }
                    prefix |= (byte_cut << shift);
                }
                if (picked < want && prefix < nb && prefix != pinned_b) {
                    cand_bits[prefix >> 3] = static_cast<uint8_t>(cand_bits[prefix >> 3] | (1u << (prefix & 7u)));
                    ++picked;
                }
            }
        }
    }
    if (wr_bytes >= 4u) {
        dmk_rs8::rs8_fence_l1(reinterpret_cast<uint32_t>(cand_bits) + wr_bytes - 4u);
    }
    return wr_bytes;
}

}  // namespace dmk::s_role
