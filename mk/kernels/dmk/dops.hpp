// mk41 DMK production data-movement building blocks (BRISC / NCRISC).
//
// Provides bounded waits with diagnostic reporting, NOC0/NOC1-safe rectangle multicasts with per-slot monotonic epochs,
// chunk-aligned DRAM bank-to-CB resident streaming (matching cops.hpp::ring_align), MXFP4 page-run streaming (matching
// mx_expert.cpp), bf16 split_act_lo, pure-integer IEEE-754 RNE e4m3_e8m0_to_bf16, and C-ring command submission.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "dmk_common.hpp"
#include "rs8_mv.hpp"
#include "../vendor/b1/kernel_utils.hpp"
#include "../vendor/b1/persistent_loop.hpp"
#include "../vendor/b1/dataflow_utils.hpp"

namespace dmk {

struct DmCtx {
    uint32_t arena;
    volatile uint32_t tt_l1_ptr* cnt;
    const volatile ChipMap tt_l1_ptr* map;
    uint32_t cbcfg;
    uint32_t list;
    uint32_t flags;
    uint32_t maxit;
    uint32_t index;
    uint32_t peer_xy;
    uint32_t dram;
    uint32_t ldt_base;
    uint32_t kv_base;
    uint32_t shared_base;
    uint32_t head_base;
    uint32_t chip;
    uint32_t ready_base;
    uint32_t d2h_cfg;
    uint64_t deadman;
    uint32_t diag;
    uint32_t epoch;
    uint32_t step;
    uint32_t ring_ep;
    uint32_t wr_pos;        // CB_res_ring write page cursor mod 320 (tracks ring_align pads dynamically)
    uint32_t act2_pos;      // CB_act2 write page cursor mod 256 (tracks ring_align pads dynamically)
    uint32_t ccmd_wr;       // per-producer C-command write counter
    uint32_t mx_st_wr;      // CB_mx_stage write page cursor mod 16 (persists across layers & tokens)
    uint32_t mx_sc_half;    // CB_MX_SC ping-pong half 0/1 (persists across layers & tokens)
    uint32_t mslot_ep[16];  // local expected epoch per MSLOT index 0..15
    uint32_t res_cb_base;   // persistent CB_res_ring streaming state (avoids per-unit GDDR6 drains)
    uint32_t res_cb_end;
    uint32_t res_wa;
    uint32_t res_f_pages[4];
    bool     res_f_pad[4];
    uint32_t res_head;
    uint32_t res_tail;
    uint32_t res_inflight;
    uint8_t  res_active;
};

template <uint32_t OFF_COUNTERS, uint32_t OFF_CBCFG, uint32_t OFF_DIAG>
inline DmCtx dm_ctx() {
    DmCtx c;
    c.arena = get_arg_val<uint32_t>(RT_ARENA);
    c.cnt = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + OFF_COUNTERS);
    c.map = reinterpret_cast<const volatile ChipMap tt_l1_ptr*>(c.arena + OFF_CHIP_MAP);
    c.cbcfg = c.arena + OFF_CBCFG;
    c.list = get_arg_val<uint32_t>(RT_ROLE0);
    c.flags = get_arg_val<uint32_t>(RT_FLAGS);
    c.maxit = get_arg_val<uint32_t>(RT_MAXIT);
    c.index = get_arg_val<uint32_t>(RT_INDEX);
    c.peer_xy = get_arg_val<uint32_t>(RT_PEER);
    c.dram = get_arg_val<uint32_t>(RT_DRAM);
    c.ldt_base = get_arg_val<uint32_t>(RT_LDT_BASE);
    c.kv_base = get_arg_val<uint32_t>(RT_KV_BASE);
    c.shared_base = get_arg_val<uint32_t>(RT_SHARED_BASE);
    c.head_base = get_arg_val<uint32_t>(RT_HEAD_BASE);
    c.chip = get_arg_val<uint32_t>(RT_CHIP);
    c.ready_base = get_arg_val<uint32_t>(RT_READY);
    c.d2h_cfg = get_arg_val<uint32_t>(RT_D2H);
    c.deadman = (static_cast<uint64_t>(get_arg_val<uint32_t>(RT_DEADMAN_HI)) << 32) | get_arg_val<uint32_t>(RT_DEADMAN_LO);
    c.diag = c.arena + OFF_DIAG;
    c.epoch = 0;
    c.step = 0;
    c.ring_ep = 0;
    c.wr_pos = 0;
    c.act2_pos = 0;
    c.ccmd_wr = 0;
    c.mx_st_wr = 0;
    c.mx_sc_half = 0;
    for (uint32_t i = 0; i < 16; ++i) {
        c.mslot_ep[i] = 0;
    }
    c.res_cb_base = 0;
    c.res_cb_end = 0;
    c.res_wa = 0;
    for (uint32_t i = 0; i < 4; ++i) {
        c.res_f_pages[i] = 0;
        c.res_f_pad[i] = false;
    }
    c.res_head = 0;
    c.res_tail = 0;
    c.res_inflight = 0;
    c.res_active = 0;
    return c;
}

// ---- Tear-free 64-bit wall clock ----
// On Wormhole, reading RISCV_DEBUG_REG_WALL_CLOCK_L latches the upper word into ONE per-tile WALL_CLOCK_H register
// shared by BRISC / NCRISC / TRISC. When two RISCs of the same core interleave their (L, H) pairs across a low-word wrap
// (every 2^32 cycles ~ 4.3 s), get_timestamp() splices lo(old) with hi(new) and jumps +2^32 cycles, which fires
// spurious deadmans (observed: random seq=34..75 "lost increment" hangs whose counters later complete).
// Read only the atomic 32-bit low word and extend it in software per RISC (all wait loops poll far below 4.3 s).
inline uint32_t g_dmk_ts_lo = 0u;
inline uint32_t g_dmk_ts_hi = 0u;
FORCE_INLINE uint64_t dmk_now() {
    const uint32_t lo = get_timestamp_32b();
    if (lo < g_dmk_ts_lo) {
        ++g_dmk_ts_hi;
    }
    g_dmk_ts_lo = lo;
    return (static_cast<uint64_t>(g_dmk_ts_hi) << 32) | lo;
}

// ---- bounded waits (DESIGN 4.1 deadman: write diagnostic word and return false instead of wedging cards) ----
__attribute__((noinline)) inline bool wait_epoch(const DmCtx& c, uint32_t addr, uint32_t target, uint32_t tag) {
    volatile uint32_t tt_l1_ptr* w = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(addr);
    const uint64_t t0 = dmk_now();
    uint32_t spins = 0;
    while (static_cast<int32_t>(w[0] - target) < 0) {
        invalidate_l1_cache();
        if ((++spins & 255u) == 0u && dmk_now() - t0 > c.deadman) {
            volatile uint32_t tt_l1_ptr* d = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.diag);
            if ((d[0] >> 16) != 0xDEADu) {
                d[0] = 0xDEAD0000u | tag;
                d[1] = addr;
                d[2] = target;
                d[3] = w[0];
            }
            c.cnt[CNT_DEADMAN] = c.cnt[CNT_DEADMAN] + 1;
            return false;
        }
    }
    invalidate_l1_cache();
    return true;
}

struct TokenLoop {
    deepseek_b1_ops::PersistentLoop<true> term;
    uint32_t maxit, it;
    TokenLoop(uint32_t term_addr, uint32_t cap) : term(term_addr), maxit(cap), it(0) {}
    bool next() {
        if (maxit && it >= maxit) {
            return false;
        }
        if (!term.next()) {
            return false;
        }
        ++it;
        return true;
    }
};

// ---- control CB helpers (BRISC -> 3 TRISCs) ----
FORCE_INLINE void push_ctrl_op(uint32_t op, uint32_t n = 0, uint32_t k = 0, uint32_t a = 0, uint32_t b = 0,
                               uint32_t flags = 0) {
    cb_reserve_back(CB_CTRL, 1);
    volatile uint32_t tt_l1_ptr* dst = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(CB_CTRL));
    dst[CR_OP] = op;
    dst[CR_N] = n;
    dst[CR_K] = k;
    dst[CR_A] = a;
    dst[CR_B] = b;
    dst[CR_FLAGS] = flags;
    cb_push_back(CB_CTRL, 1);
}

FORCE_INLINE void push_stop() {
    cb_reserve_back(CB_CTRL, 1);
    volatile uint32_t tt_l1_ptr* dst = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(CB_CTRL));
    dst[CR_OP] = OP_STOP;
    cb_push_back(CB_CTRL, 1);
}

// Safe multi-page CB push/pop when a caller wraps its L1 staging/reading pointer across fifo_limit
// (TT-Metal's cb_push_back/cb_pop_front only wraps when fifo_{wr,rd}_ptr == fifo_limit).
FORCE_INLINE void cb_push_back_wrap(int32_t cb, uint32_t num_pages) {
    LocalCBInterface& cbi = get_local_cb_interface(cb);
    const uint32_t rem = cbi.fifo_limit - cbi.fifo_wr_ptr;
    const uint32_t need = num_pages * cbi.fifo_page_size;
    if (need > rem) {
        const uint32_t first = rem / cbi.fifo_page_size;
        cb_push_back(cb, first);
        cb_push_back(cb, num_pages - first);
    } else {
        cb_push_back(cb, num_pages);
    }
}

FORCE_INLINE void cb_pop_front_wrap(int32_t cb, uint32_t num_pages) {
    LocalCBInterface& cbi = get_local_cb_interface(cb);
    const uint32_t rem = cbi.fifo_limit - cbi.fifo_rd_ptr;
    const uint32_t need = num_pages * cbi.fifo_page_size;
    if (need > rem) {
        const uint32_t first = rem / cbi.fifo_page_size;
        cb_pop_front(cb, first);
        cb_pop_front(cb, num_pages - first);
    } else {
        cb_pop_front(cb, num_pages);
    }
}

// ---- NOC0 / NOC1 safe rectangle multicast (x0 <= x1, y0 <= y1 physical translated coords) ----
FORCE_INLINE uint64_t rect_mcast_noc_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t dst_l1) {
    if (noc_index == 1) {
        return get_noc_multicast_addr(x1, y1, x0, y0, dst_l1);
    }
    return get_noc_multicast_addr(x0, y0, x1, y1, dst_l1);
}

__attribute__((noinline)) inline void mcast_rect_data(const DmCtx& c, uint32_t src, uint32_t dst_l1, uint32_t len,
                                                      uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    if (!len) {
        return;
    }
    if (len >= 4u) {
        dmk_rs8::rs8_fence_l1(src + ((len - 1u) & ~3u));
    }
    const uint32_t my_xy = c.map->my_xy;
    const uint32_t mx = my_xy & 0xFFu, my = (my_xy >> 8) & 0xFFu;
    const bool inside = (mx >= x0 && mx <= x1 && my >= y0 && my <= y1);
    const uint32_t ncores = (x1 - x0 + 1u) * (y1 - y0 + 1u);
    const uint32_t remote_dests = inside ? (ncores - 1u) : ncores;
    if (remote_dests > 0) {
        const uint64_t m = rect_mcast_noc_addr(x0, y0, x1, y1, dst_l1);
        noc_async_write_multicast(src, m, len, remote_dests, false);
    }
    if (inside && src != dst_l1) {
        noc_async_write(src, get_noc_addr(mx, my, dst_l1), len);
    }
}

// Multicast payload (optional, len=0 for pure barrier) + monotonic epoch bump to ALL 63 MK cores (2 rects)
__attribute__((noinline)) inline void mcast_all_mk(DmCtx& c, uint32_t src, uint32_t dst_l1, uint32_t len,
                                                   uint32_t mslot_off, uint32_t new_ep) {
    if (len) {
        mcast_rect_data(c, src, dst_l1, len, RECT_MK0_X0, RECT_MK0_Y0, RECT_MK0_X1, RECT_MK0_Y1);
        mcast_rect_data(c, src, dst_l1, len, RECT_MK1_X0, RECT_MK1_Y0, RECT_MK1_X1, RECT_MK1_Y1);
        if (src != dst_l1) {
            noc_async_write_barrier();
        } else {
            noc_async_writes_flushed();
        }
    }
    const uint32_t ep_addr = c.arena + mslot_off;
    volatile uint32_t tt_l1_ptr* ep = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(ep_addr);
    ep[0] = new_ep;
    dmk_rs8::rs8_fence_l1(ep_addr);
    mcast_rect_data(c, ep_addr, ep_addr, 16, RECT_MK0_X0, RECT_MK0_Y0, RECT_MK0_X1, RECT_MK0_Y1);
    mcast_rect_data(c, ep_addr, ep_addr, 16, RECT_MK1_X0, RECT_MK1_Y0, RECT_MK1_X1, RECT_MK1_Y1);
    noc_async_writes_flushed();
}

// Multicast payload + monotonic epoch bump to R_CLUSTER (5 cores: x=19, y=19..23)
__attribute__((noinline)) inline void mcast_r_cluster(DmCtx& c, uint32_t src, uint32_t dst_l1, uint32_t len,
                                                      uint32_t mslot_off, uint32_t new_ep) {
    if (len) {
        mcast_rect_data(c, src, dst_l1, len, RECT_R_X0, RECT_R_Y0, RECT_R_X1, RECT_R_Y1);
        if (src != dst_l1) {
            noc_async_write_barrier();
        } else {
            noc_async_writes_flushed();
        }
    }
    const uint32_t ep_addr = c.arena + mslot_off;
    volatile uint32_t tt_l1_ptr* ep = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(ep_addr);
    ep[0] = new_ep;
    dmk_rs8::rs8_fence_l1(ep_addr);
    mcast_rect_data(c, ep_addr, ep_addr, 16, RECT_R_X0, RECT_R_Y0, RECT_R_X1, RECT_R_Y1);
    noc_async_writes_flushed();
}

// Data write to remote/local L1 + NoC atomic increment of arrival counter
__attribute__((noinline)) inline void write_partial_inc(uint32_t dst_xy, uint32_t dst_l1, uint32_t src, uint32_t len,
                                                        uint32_t cnt_l1, uint32_t inc = 1) {
    const uint32_t x = dst_xy & 0xFFu, y = (dst_xy >> 8) & 0xFFu;
    if (len) {
        noc_async_write(src, get_noc_addr(x, y, dst_l1), len);
        noc_async_writes_flushed();
    }
    if (cnt_l1) {
        noc_semaphore_inc(get_noc_addr(x, y, cnt_l1), inc);
    }
}

__attribute__((noinline)) inline void dram_write(uint32_t bank, uint32_t addr, uint32_t src, uint32_t len) {
    noc_async_write(src, get_noc_addr_from_bank_id<true>(bank, addr), len);
    noc_async_write_barrier();
}

__attribute__((noinline)) inline void dram_read(uint32_t bank, uint32_t addr, uint32_t dst, uint32_t len) {
    noc_async_read(get_noc_addr_from_bank_id<true>(bank, addr), dst, len);
    noc_async_read_barrier();
}

// ---- Chunk-aligned persistent resident DRAM streamer into CB_res_ring (cap = 320 pages, 2048 B/page) ----
// Keeps up to 4 TRIDs (<= 32 pages / 64 KB each) continuously in flight across back-to-back stream_unit_to_ring calls.
// Call flush_res_ring(c, cb) before switching NCRISC to another TRID user or at token end; guarantees zero deadlock by
// draining in-flight slots whenever CB free space is smaller than inflight + need.
FORCE_INLINE uint32_t res_ring_free_pages(uint32_t cb) {
    const uint32_t pages_received = get_cb_tiles_received_ptr(cb)[0];
    invalidate_l1_cache();
    const uint16_t pages_acked =
        static_cast<uint16_t>(reg_read(reinterpret_cast<uintptr_t>(get_cb_tiles_acked_ptr(cb))));
    const uint16_t free_pages = get_local_cb_interface(cb).fifo_num_pages - (pages_received - pages_acked);
    return static_cast<uint32_t>(free_pages);
}

FORCE_INLINE void push_res_tail(DmCtx& c, uint32_t cb) {
    const uint32_t i = c.res_tail & 3u;
    if (!c.res_f_pad[i]) {
        noc_async_read_barrier_with_trid(i + 1u);
    }
    cb_push_back(cb, c.res_f_pages[i]);
    c.res_inflight -= c.res_f_pages[i];
    ++c.res_tail;
}

FORCE_INLINE void reap_res_ring(DmCtx& c, uint32_t cb) {
    while (c.res_tail != c.res_head) {
        const uint32_t i = c.res_tail & 3u;
        if (c.res_f_pad[i] || ncrisc_noc_read_with_transaction_id_flushed(noc_index, i + 1u)) {
            cb_push_back(cb, c.res_f_pages[i]);
            c.res_inflight -= c.res_f_pages[i];
            ++c.res_tail;
        } else {
            break;
        }
    }
}

__attribute__((noinline, noclone)) inline void flush_res_ring(DmCtx& c, uint32_t cb) {
    if (!c.res_active) {
        return;
    }
    while (c.res_tail != c.res_head) {
        push_res_tail(c, cb);
    }
    noc_async_read_set_trid(0);
    c.wr_pos = (c.res_wa - c.res_cb_base) / 2048u;
    c.res_active = 0u;
    c.res_inflight = 0u;
    c.res_head = 0u;
    c.res_tail = 0u;
}

__attribute__((noinline, noclone)) inline void stream_unit_to_ring(DmCtx& c, uint32_t bank, uint32_t dram_addr, bool is_mhc,
                                                          uint32_t J, uint32_t nk, uint32_t bct, uint32_t cb,
                                                          uint32_t vc) {
    (void)vc;
    if (!J || !nk) {
        return;
    }
    constexpr uint32_t CAP = 320u;
    constexpr uint32_t PG = 2048u;
    constexpr uint32_t NB = 4u;
    constexpr uint32_t BLK = 32u;

    if (!c.res_active) {
        noc_async_read_barrier();
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
        const uint32_t wa0 = get_write_ptr(cb);
        c.res_wa = wa0;
        c.res_cb_base = wa0 - c.wr_pos * PG;
        c.res_cb_end = c.res_cb_base + CAP * PG;
        c.res_head = 0u;
        c.res_tail = 0u;
        c.res_inflight = 0u;
        c.res_active = 1u;
    }

    const uint64_t bank_noc = get_noc_addr_from_bank_id<true>(bank, dram_addr);
    const uint32_t cb_base = c.res_cb_base;
    const uint32_t cb_end = c.res_cb_end;

    const uint32_t bsz = bct ? bct : 4u;
    uint32_t c_sz = is_mhc ? 2u : (J < bsz ? J : bsz);
    uint32_t rem_in_grp = is_mhc ? (J * nk) : nk;
    uint32_t j_rem = is_mhc ? 0u : (J - c_sz);
    uint32_t off = 0u;

    while (rem_in_grp > 0u) {
        reap_res_ring(c, cb);
        if ((c.res_head - c.res_tail) >= NB) {
            push_res_tail(c, cb);
            continue;
        }
        if (c.res_wa + c_sz * PG > cb_end) {
            const uint32_t rem = (cb_end - c.res_wa) / PG;
            if (c.res_inflight + rem > CAP) {
                push_res_tail(c, cb);
                continue;
            }
            if (res_ring_free_pages(cb) < c.res_inflight + rem) {
                while (c.res_tail != c.res_head) {
                    push_res_tail(c, cb);
                }
            }
            cb_reserve_back(cb, c.res_inflight + rem);
            const uint32_t slot = c.res_head & 3u;
            c.res_f_pages[slot] = rem;
            c.res_f_pad[slot] = true;
            ++c.res_head;
            c.res_inflight += rem;
            c.res_wa = cb_base;
            continue;
        }
        uint32_t n = 0u;
        while (rem_in_grp > 0u) {
            if (n + c_sz > BLK || c.res_wa + (n + c_sz) * PG > cb_end || c.res_inflight + n + c_sz > CAP) {
                break;
            }
            n += c_sz;
            --rem_in_grp;
            if (rem_in_grp == 0u && j_rem > 0u) {
                c_sz = (j_rem < bsz) ? j_rem : bsz;
                j_rem -= c_sz;
                rem_in_grp = nk;
            }
        }
        if (n == 0u) {
            push_res_tail(c, cb);
            continue;
        }
        if (res_ring_free_pages(cb) < c.res_inflight + n) {
            while (c.res_tail != c.res_head) {
                push_res_tail(c, cb);
            }
        }
        cb_reserve_back(cb, c.res_inflight + n);
        const uint32_t trid = (c.res_head & 3u) + 1u;
        noc_async_read_set_trid(trid);
        noc_async_read(bank_noc + off, c.res_wa, n * PG);
        off += n * PG;
        c.res_wa += n * PG;
        if (c.res_wa >= cb_end) {
            c.res_wa = cb_base;
        }
        const uint32_t slot = c.res_head & 3u;
        c.res_f_pages[slot] = n;
        c.res_f_pad[slot] = false;
        ++c.res_head;
        c.res_inflight += n;
    }
    reap_res_ring(c, cb);
    c.wr_pos = (c.res_wa - cb_base) / PG;
}

// 2-core bank-pair ring token: pass 1 token to partner when `pass_tok`, wait for own token >= `wait_target` before streaming
FORCE_INLINE bool wait_bank_turn(const DmCtx& c, uint32_t tok_word_addr, uint32_t wait_target) {
    if (!wait_target || !c.peer_xy) {
        return true;
    }
    return wait_epoch(c, tok_word_addr, wait_target, 0x10);
}
FORCE_INLINE void pass_bank_turn(const DmCtx& c, uint32_t partner_tok_word_addr, bool pass_tok) {
    if (!pass_tok || !c.peer_xy) {
        return;
    }
    const uint32_t px = c.peer_xy & 0xFFu, py = (c.peer_xy >> 8) & 0xFFu;
    noc_semaphore_inc(get_noc_addr(px, py, partner_tok_word_addr), 1);
}

// ---- Split bf16 low residual tiles into CB_act2 (matches cops.hpp::ring_align(CB_XLO, nk) across 256-page boundary!) ----
__attribute__((noinline)) inline void split_act_lo(DmCtx& c, uint32_t act_base, uint32_t a0, uint32_t nk, uint32_t cb_xlo) {
    if (c.act2_pos + nk > 256u) {
        const uint32_t pad = 256u - c.act2_pos;
        cb_reserve_back(cb_xlo, pad);
        cb_push_back(cb_xlo, pad);
        c.act2_pos = 0u;
    }
    if (!nk) {
        return;
    }
    invalidate_l1_cache();
    const uint32_t* __restrict__ s = reinterpret_cast<const uint32_t*>(act_base + a0 * 64u);
    cb_reserve_back(cb_xlo, nk);
    const uint32_t wr_base = get_write_ptr(cb_xlo);
    uint32_t* __restrict__ d = reinterpret_cast<uint32_t*>(wr_base);
    const uint32_t nw = nk * 16u;
    for (uint32_t i = 0; i < nw; ++i) {
        const uint32_t w = s[i];
        const uint32_t lo0 = dmk_rs8::bf16_lo_bits(w & 0xFFFFu);
        const uint32_t lo1 = dmk_rs8::bf16_lo_bits((w >> 16) & 0xFFFFu);
        d[i] = lo0 | (lo1 << 16);
    }
    dmk_rs8::rs8_fence_l1(wr_base + (nw - 1u) * 4u);
    cb_push_back(cb_xlo, nk);
    c.act2_pos = (c.act2_pos + nk) & 255u;
}

// ---- Pre-fill CB_mx_stage (16 pages x 576 B) constant Bfp4_b exponent headers with 0x80808080 (mx_expert.cpp:595) ----
inline void init_mx_stage_exps(uint32_t stage_base) {
    for (uint32_t p = 0; p < 16; ++p) {
        volatile uint32_t tt_l1_ptr* e = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(stage_base + p * 576);
        for (uint32_t w = 0; w < 16; ++w) {
            e[w] = 0x80808080u;
        }
    }
}

// ---- Stream a span of MxPlanEntry records for a given expert `slot` into CB_MX_SC (10 pages = 1280 B) + CB_mx_stage ----
// Each 4352 B DRAM page holds 8 tiles: nibbles at [512*t .. 512*(t+cnt)), scales at [4096 + 32*t .. +32*cnt).
// Note (planner/mx.py:180,206): when n_pages > 1 (w13: n_pages=5, tile_cnt=8), EVERY page reads all 8 tiles (40 total);
// when n_pages == 1 (w2: full page or partial remainder), that single page reads [tile_lo .. tile_lo + tile_cnt).
__attribute__((noinline)) inline void stream_mx_span(const DmCtx& c, uint32_t slot, uint32_t slot_stride,
                                                     const volatile mk41::MxPlanEntry tt_l1_ptr* entries,
                                                     uint32_t n_entries, uint32_t cb_stage, uint32_t& st_wr_idx,
                                                     uint32_t sc_pages = 10u) {
    const uint32_t slot_base = c.shared_base + slot * slot_stride;
    cb_reserve_back(CB_MX_SC, sc_pages);
    if (!n_entries) {
        cb_push_back(CB_MX_SC, sc_pages);
        return;
    }

    constexpr uint32_t NB = 4u;
    constexpr uint32_t BLK = 4u;
    noc_async_read_barrier();
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_set_trid(5u);
    uint32_t sc_wr = get_write_ptr(CB_MX_SC);
    for (uint32_t ei = 0; ei < n_entries; ++ei) {
        const uint32_t bank  = entries[ei].bank;
        const uint32_t pos0  = entries[ei].pos;
        const uint32_t npg   = entries[ei].n_pages;
        const uint32_t t_lo  = entries[ei].tile_lo;
        const uint32_t t_cnt = entries[ei].tile_cnt;
        for (uint32_t pg = 0; pg < npg; ++pg) {
            const uint32_t s0  = (npg == 1u) ? t_lo : 0u;
            const uint32_t cnt = (npg == 1u) ? t_cnt : 8u;
            const uint32_t dram_addr = slot_base + (pos0 + pg) * mk41::mx::PAGE_BYTES;
            const uint64_t p_noc = get_noc_addr_from_bank_id<true>(bank, dram_addr);
            noc_async_read(p_noc + 4096u + 32u * s0, sc_wr, 32u * cnt);
            sc_wr += 32u * cnt;
        }
    }
    bool sc_pushed = false;
    const uint32_t stage_base = get_write_ptr(cb_stage) - st_wr_idx * 576u;

    uint32_t f_tiles[4] = {0u, 0u, 0u, 0u};
    uint32_t head = 0u, tail = 0u, inflight = 0u;
    uint32_t ei = 0u, pg = 0u, t_done = 0u;
    while (ei < n_entries && entries[ei].n_pages == 0u) {
        ++ei;
    }

    while (ei < n_entries || head != tail) {
        if (ei < n_entries && (head - tail) < NB) {
            const uint32_t room = 16u - st_wr_idx;
            const uint32_t cap = BLK < room ? BLK : room;

            uint32_t tei = ei, tpg = pg, ttd = t_done, cur_tiles = 0u;
            while (tei < n_entries && cur_tiles < cap) {
                const uint32_t npg = entries[tei].n_pages;
                const uint32_t cnt = (npg == 1u) ? static_cast<uint32_t>(entries[tei].tile_cnt) : 8u;
                const uint32_t rem = cnt - ttd;
                const uint32_t take = (rem < (cap - cur_tiles)) ? rem : (cap - cur_tiles);
                cur_tiles += take;
                ttd += take;
                if (ttd == cnt) {
                    ttd = 0u;
                    ++tpg;
                    if (tpg == npg) {
                        tpg = 0u;
                        ++tei;
                        while (tei < n_entries && entries[tei].n_pages == 0u) {
                            ++tei;
                        }
                    }
                }
            }

            if (cur_tiles > 0u) {
                cb_reserve_back(cb_stage, inflight + cur_tiles);
                const uint32_t trid = (head & 3u) + 1u;
                noc_async_read_set_trid(trid);
                uint32_t issued = 0u;
                while (issued < cur_tiles) {
                    const uint32_t bank = entries[ei].bank;
                    const uint32_t pos0 = entries[ei].pos;
                    const uint32_t npg  = entries[ei].n_pages;
                    const uint32_t s0   = (npg == 1u) ? static_cast<uint32_t>(entries[ei].tile_lo) : 0u;
                    const uint32_t cnt  = (npg == 1u) ? static_cast<uint32_t>(entries[ei].tile_cnt) : 8u;
                    const uint32_t rem  = cnt - t_done;
                    const uint32_t n_sub = (rem < (cur_tiles - issued)) ? rem : (cur_tiles - issued);
                    const uint64_t p_noc = get_noc_addr_from_bank_id<true>(
                        bank, slot_base + (pos0 + pg) * mk41::mx::PAGE_BYTES);
                    for (uint32_t j = 0; j < n_sub; ++j) {
                        noc_async_read(p_noc + 512u * (s0 + t_done + j),
                                       stage_base + st_wr_idx * 576u + 64u, 512u);
                        ++st_wr_idx;
                    }
                    issued += n_sub;
                    t_done += n_sub;
                    if (t_done == cnt) {
                        t_done = 0u;
                        ++pg;
                        if (pg == npg) {
                            pg = 0u;
                            ++ei;
                            while (ei < n_entries && entries[ei].n_pages == 0u) {
                                ++ei;
                            }
                        }
                    }
                }
                st_wr_idx &= 15u;
                f_tiles[head & 3u] = cur_tiles;
                inflight += cur_tiles;
                ++head;
                continue;
            }
        }

        const uint32_t i = tail & 3u;
        if (!sc_pushed) {
            noc_async_read_barrier_with_trid(5u);
            cb_push_back(CB_MX_SC, sc_pages);
            sc_pushed = true;
        }
        noc_async_read_barrier_with_trid(i + 1u);
        cb_push_back(cb_stage, f_tiles[i]);
        inflight -= f_tiles[i];
        ++tail;
    }
    if (!sc_pushed) {
        noc_async_read_barrier_with_trid(5u);
        cb_push_back(CB_MX_SC, sc_pages);
    }
    noc_async_read_set_trid(0);
}

// Coalesced double-buffered GDDR6 burst streamer for MX w13 (8 entries x 5 contiguous 4352 B pages = 21,760 B each)
// Uses a 2 x 21,760 B ping-pong L1 buffer at c.arena + PG_BUF_OFF on trid 1..2, scattering scales & 512 B tiles locally
// on trid 3 with zero inter-entry GDDR6 pipeline drains.
__attribute__((noinline)) inline void push_mx_stage_wrap(uint32_t cb_stage, uint32_t pend) {
    cb_push_back_wrap(static_cast<int32_t>(cb_stage), pend);
}

template <uint32_t PG_BUF_OFF>
__attribute__((noinline, noclone)) inline void stream_mx_w13_coalesced(
    const DmCtx& c, uint32_t slot, uint32_t slot_stride,
    const volatile mk41::MxPlanEntry tt_l1_ptr* ents, uint32_t cb_stage, uint32_t& st_wr_idx) {
    constexpr uint32_t HALF_BYTES = 5u * mk41::mx::PAGE_BYTES;
    const uint32_t slot_base = c.shared_base + slot * slot_stride;
    const uint32_t buf0 = c.arena + PG_BUF_OFF;
    const LocalCBInterface& cbi_st = get_local_cb_interface(cb_stage);
    const uint32_t stage_base = cbi_st.fifo_limit - cbi_st.fifo_size;
    const uint32_t mx = c.map->my_xy & 0xFFu, my = (c.map->my_xy >> 8) & 0xFFu;

    noc_async_read_barrier();
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);

    auto issue_entry = [&](uint32_t e) {
        const uint32_t s = e & 1u;
        noc_async_read_set_trid(s + 1u);
        const uint32_t dram_addr = slot_base + static_cast<uint32_t>(ents[e].pos) * mk41::mx::PAGE_BYTES;
        noc_async_read(get_noc_addr_from_bank_id<true>(ents[e].bank, dram_addr), buf0 + s * HALF_BYTES, HALF_BYTES);
    };

    issue_entry(0u);
    for (uint32_t e = 0u; e < 8u; ++e) {
        if (e + 1u < 8u) {
            issue_entry(e + 1u);
        }
        const uint32_t pg_e = buf0 + (e & 1u) * HALF_BYTES;
        noc_async_read_barrier_with_trid((e & 1u) + 1u);

        cb_reserve_back(CB_MX_SC, 10u);
        const uint32_t sc_wr = get_write_ptr(CB_MX_SC);
        noc_async_read_set_trid(5u);
        for (uint32_t pg = 0u; pg < 5u; ++pg) {
            const uint32_t src_sc = pg_e + pg * mk41::mx::PAGE_BYTES + 4096u;
            noc_async_read(get_noc_addr(mx, my, src_sc), sc_wr + pg * 256u, 256u);
        }

        uint32_t pg = 0u, t_in_pg = 0u;
        uint32_t half = 0u;
        uint32_t pend = 4u;
        cb_reserve_back(cb_stage, pend);
        noc_async_read_set_trid(3u);
        for (uint32_t b = 0u; b < pend; ++b) {
            const uint32_t src_t = pg_e + pg * mk41::mx::PAGE_BYTES + t_in_pg * 512u;
            noc_async_read(get_noc_addr(mx, my, src_t), stage_base + st_wr_idx * 576u + 64u, 512u);
            st_wr_idx = (st_wr_idx + 1u) & 15u;
            ++t_in_pg;
        }
        noc_async_read_barrier_with_trid(5u);
        cb_push_back(CB_MX_SC, 10u);

        for (uint32_t rem_t = 36u; rem_t > 0u;) {
            const uint32_t nxt = (rem_t < 4u) ? rem_t : 4u;
            cb_reserve_back(cb_stage, pend + nxt);
            noc_async_read_set_trid(3u + (half ^ 1u));
            for (uint32_t b = 0u; b < nxt; ++b) {
                const uint32_t src_t = pg_e + pg * mk41::mx::PAGE_BYTES + t_in_pg * 512u;
                noc_async_read(get_noc_addr(mx, my, src_t), stage_base + st_wr_idx * 576u + 64u, 512u);
                st_wr_idx = (st_wr_idx + 1u) & 15u;
                if (++t_in_pg == 8u) {
                    t_in_pg = 0u;
                    ++pg;
                }
            }
            noc_async_read_barrier_with_trid(3u + half);
            push_mx_stage_wrap(cb_stage, pend);
            pend = nxt;
            half ^= 1u;
            rem_t -= nxt;
        }
        noc_async_read_barrier_with_trid(3u + half);
        push_mx_stage_wrap(cb_stage, pend);
    }
    noc_async_read_set_trid(0u);
}

// Coalesced double-buffered GDDR6 burst streamer for MX w2 across all 6 picks (w2_nn <= 3 cols, 2*w2_nn interleaved entries).
// Coalesces consecutive full pages + unique remainder page(s) per pick into 2..4 GDDR6 reads pipelined on trid 1..2.
template <uint32_t PG_BUF_OFF>
__attribute__((noinline, noclone)) inline void stream_mx_w2_coalesced(
    const DmCtx& c, const volatile mk41::WorkOrderBlock tt_l1_ptr* wo, uint32_t slot_stride,
    const volatile mk41::MxPlanEntry tt_l1_ptr* w2_ents, uint32_t w2_nn, uint32_t cb_stage, uint32_t& st_wr_idx) {
    constexpr uint32_t HALF_BYTES = 5u * mk41::mx::PAGE_BYTES;
    const uint32_t buf0 = c.arena + PG_BUF_OFF;
    const LocalCBInterface& cbi_st = get_local_cb_interface(cb_stage);
    const uint32_t stage_base = cbi_st.fifo_limit - cbi_st.fifo_size;
    const uint32_t mx = c.map->my_xy & 0xFFu, my = (c.map->my_xy >> 8) & 0xFFu;

    // Precompute coalesced full runs + unique remainder pages (static across all 6 picks)
    uint8_t run_j0[3], run_cnt[3], run_bank[3], run_pos[3];
    uint32_t n_runs = 0u;
    for (uint32_t j = 0u; j < w2_nn;) {
        uint32_t cnt = 1u;
        const uint8_t b0 = w2_ents[2u * j].bank;
        const uint8_t p0 = w2_ents[2u * j].pos;
        while (j + cnt < w2_nn && w2_ents[2u * (j + cnt)].bank == b0 && w2_ents[2u * (j + cnt)].pos == p0 + cnt) {
            ++cnt;
        }
        run_j0[n_runs] = static_cast<uint8_t>(j);
        run_cnt[n_runs] = static_cast<uint8_t>(cnt);
        run_bank[n_runs] = b0;
        run_pos[n_runs] = p0;
        ++n_runs;
        j += cnt;
    }
    uint8_t uniq_bank[3], uniq_pos[3], rem_pg_idx[3], rem_tlo[3];
    uint32_t n_uniq = 0u;
    for (uint32_t j = 0u; j < w2_nn; ++j) {
        const uint8_t rb = w2_ents[2u * j + 1u].bank;
        const uint8_t rp = w2_ents[2u * j + 1u].pos;
        rem_tlo[j] = w2_ents[2u * j + 1u].tile_lo;
        uint32_t u = 0u;
        while (u < n_uniq && (uniq_bank[u] != rb || uniq_pos[u] != rp)) ++u;
        if (u == n_uniq) {
            uniq_bank[u] = rb;
            uniq_pos[u] = rp;
            ++n_uniq;
        }
        rem_pg_idx[j] = static_cast<uint8_t>(u);
    }

    noc_async_read_barrier();
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);

    auto issue_pick = [&](uint32_t pick) {
        const uint32_t s = pick & 1u;
        const uint32_t buf = buf0 + s * HALF_BYTES;
        const uint32_t slot_base = c.shared_base + wo->orders[pick].slot * slot_stride;
        noc_async_read_set_trid(s + 1u);
        for (uint32_t r = 0u; r < n_runs; ++r) {
            noc_async_read(
                get_noc_addr_from_bank_id<true>(run_bank[r], slot_base + static_cast<uint32_t>(run_pos[r]) * mk41::mx::PAGE_BYTES),
                buf + static_cast<uint32_t>(run_j0[r]) * mk41::mx::PAGE_BYTES,
                static_cast<uint32_t>(run_cnt[r]) * mk41::mx::PAGE_BYTES);
        }
        if (n_uniq <= 2u) {
            for (uint32_t u = 0u; u < n_uniq; ++u) {
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(uniq_bank[u], slot_base + static_cast<uint32_t>(uniq_pos[u]) * mk41::mx::PAGE_BYTES),
                    buf + (3u + u) * mk41::mx::PAGE_BYTES,
                    mk41::mx::PAGE_BYTES);
            }
        } else {
            for (uint32_t j = 0u; j < w2_nn; ++j) {
                const uint32_t rb = w2_ents[2u * j + 1u].bank;
                const uint32_t rp = w2_ents[2u * j + 1u].pos;
                const uint32_t t_lo = rem_tlo[j];
                const uint64_t p_noc = get_noc_addr_from_bank_id<true>(rb, slot_base + rp * mk41::mx::PAGE_BYTES);
                const uint32_t dst_r = buf + 3u * mk41::mx::PAGE_BYTES + j * 576u;
                noc_async_read(p_noc + 512u * t_lo, dst_r, 512u);
                noc_async_read(p_noc + 4096u + 32u * t_lo, dst_r + 512u, 32u);
            }
        }
    };

    issue_pick(0u);
    for (uint32_t pick = 0u; pick < 6u; ++pick) {
        if (pick + 1u < 6u) {
            issue_pick(pick + 1u);
        }
        const uint32_t buf = buf0 + (pick & 1u) * HALF_BYTES;
        noc_async_read_barrier_with_trid((pick & 1u) + 1u);

        cb_reserve_back(CB_MX_SC, 10u);
        uint32_t sc_wr = get_write_ptr(CB_MX_SC);
        noc_async_read_set_trid(5u);
        for (uint32_t j = 0u; j < w2_nn; ++j) {
            noc_async_read(get_noc_addr(mx, my, buf + j * mk41::mx::PAGE_BYTES + 4096u), sc_wr, 256u);
            sc_wr += 256u;
            const uint32_t src_r_sc = (n_uniq <= 2u)
                ? (buf + (3u + static_cast<uint32_t>(rem_pg_idx[j])) * mk41::mx::PAGE_BYTES + 4096u +
                   32u * static_cast<uint32_t>(rem_tlo[j]))
                : (buf + 3u * mk41::mx::PAGE_BYTES + j * 576u + 512u);
            noc_async_read(get_noc_addr(mx, my, src_r_sc), sc_wr, 32u);
            sc_wr += 32u;
        }

        const uint32_t tot = w2_nn * 9u;
        uint32_t done = 0u, j = 0u, tk = 0u;
        uint32_t half = 0u, pend = 0u;
        auto issue_w2_tiles = [&](uint32_t cnt, uint32_t trid) {
            noc_async_read_set_trid(trid);
            for (uint32_t b = 0u; b < cnt; ++b) {
                uint32_t src_t;
                if (tk < 8u) {
                    src_t = buf + j * mk41::mx::PAGE_BYTES + tk * 512u;
                } else {
                    src_t = (n_uniq <= 2u)
                        ? (buf + (3u + static_cast<uint32_t>(rem_pg_idx[j])) * mk41::mx::PAGE_BYTES +
                           512u * static_cast<uint32_t>(rem_tlo[j]))
                        : (buf + 3u * mk41::mx::PAGE_BYTES + j * 576u);
                }
                noc_async_read(get_noc_addr(mx, my, src_t), stage_base + st_wr_idx * 576u + 64u, 512u);
                st_wr_idx = (st_wr_idx + 1u) & 15u;
                if (++tk == 9u) {
                    tk = 0u;
                    ++j;
                }
            }
        };
        if (tot > 0u) {
            pend = (tot < 4u) ? tot : 4u;
            cb_reserve_back(cb_stage, pend);
            issue_w2_tiles(pend, 3u);
            done = pend;
        }
        noc_async_read_barrier_with_trid(5u);
        cb_push_back(CB_MX_SC, 10u);

        while (done < tot) {
            const uint32_t nxt = ((tot - done) < 4u) ? (tot - done) : 4u;
            cb_reserve_back(cb_stage, pend + nxt);
            issue_w2_tiles(nxt, 3u + (half ^ 1u));
            noc_async_read_barrier_with_trid(3u + half);
            push_mx_stage_wrap(cb_stage, pend);
            pend = nxt;
            half ^= 1u;
            done += nxt;
        }
        if (pend > 0u) {
            noc_async_read_barrier_with_trid(3u + half);
            push_mx_stage_wrap(cb_stage, pend);
        }
    }
    noc_async_read_set_trid(0u);
}

// ---- Submit one 32-byte CCmd to C's command ring under producer class `prod_id` (0..7, single writer per prod_id) ----
// Copies `cmd_val.len` bytes from caller's local `cmd_val.src_addr` into C's dedicated per-slot staging buffer
// `c.arena + C_SEND_BASE + slot * C_SEND_STRIDE` so C's fabric sender reads its own L1 with zero cross-slot aliasing.
__attribute__((noinline)) inline void post_ccmd(DmCtx& c, uint32_t prod_id, uint32_t stage_l1,
                                                const mk41::CCmd& cmd_val) {
    const uint32_t c_xy = c.map->c_xy;
    const uint32_t cx = c_xy & 0xFFu, cy = (c_xy >> 8) & 0xFFu;
    const uint32_t slot = prod_id * 8u + (c.ccmd_wr & 7u);
    const uint32_t c_slot_buf = c.arena + C_SEND_BASE + slot * C_SEND_STRIDE;
    if (cmd_val.len && cmd_val.src_addr) {
        if (cmd_val.len >= 4u) {
            dmk_rs8::rs8_fence_l1(cmd_val.src_addr + ((cmd_val.len - 1u) & ~3u));
        }
        noc_async_write(cmd_val.src_addr, get_noc_addr(cx, cy, c_slot_buf), cmd_val.len);
        noc_async_writes_flushed();
    }
    mk41::CCmd local_cmd = cmd_val;
    if (local_cmd.len && local_cmd.src_addr) {
        local_cmd.src_addr = c_slot_buf;
    }
    const uint32_t* cmd_words = reinterpret_cast<const uint32_t*>(&local_cmd);
    volatile uint32_t tt_l1_ptr* st_words = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(stage_l1);
    for (uint32_t i = 0; i < 8u; ++i) {
        st_words[i] = cmd_words[i];
    }
    dmk_rs8::rs8_fence_l1(stage_l1 + 28u);
    noc_async_write(stage_l1, get_noc_addr(cx, cy, c.arena + mk41::c::OFF_cmd_ring + slot * 32u), 32u);
    noc_async_writes_flushed();
    c.ccmd_wr += 1u;
    noc_semaphore_inc(get_noc_addr(cx, cy, c.arena + mk41::c::OFF_cmd_wr + prod_id * 4u), 1u);
}

// ---- Pure-integer IEEE-754 RNE E4M3 x E8M0 -> bf16 bit-exact converter (handles subnormals & underflow) ----
FORCE_INLINE uint16_t e4m3_e8m0_to_bf16(uint8_t q, uint8_t sc) {
    const uint32_t sign = static_cast<uint32_t>(q & 0x80u) << 8;
    const uint32_t e = (q >> 3) & 0x0Fu;
    const uint32_t m = q & 0x07u;
    if (e == 0 && m == 0) {
        return static_cast<uint16_t>(sign);
    }
    if (e == 15 && m == 7) {
        return static_cast<uint16_t>(sign | 0x7FC0u);
    }
    if (sc == 255u) {
        return static_cast<uint16_t>(sign | 0x7FC0u);
    }
    int32_t exp_unbiased;
    uint32_t sig4;  // 4-bit integer [8..15] representing sig4 * 2^-3
    if (e == 0) {
        // Subnormal E4M3: m * 2^-9. Normalize m in {1..7} into [8..14]:
        if (m >= 4u) {
            sig4 = m << 1;
            exp_unbiased = -7;
        } else if (m >= 2u) {
            sig4 = m << 2;
            exp_unbiased = -8;
        } else {
            sig4 = 8u;
            exp_unbiased = -9;
        }
    } else {
        sig4 = 8u | m;
        exp_unbiased = static_cast<int32_t>(e) - 7;
    }
    const int32_t bf_exp = exp_unbiased + (static_cast<int32_t>(sc) - 127) + 127;
    if (bf_exp >= 255) {
        return static_cast<uint16_t>(sign | 0x7F80u);
    }
    if (bf_exp >= 1) {
        // Exact in bf16 (only 3 fraction bits << 4 into 7-bit bf16 mantissa!)
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(bf_exp) << 7) | ((sig4 & 7u) << 4));
    }
    // Subnormal bf16: value = (sig4 << 4) * 2^(bf_exp - 8), shift right by (1 - bf_exp) with RNE
    const int32_t shift = 1 - bf_exp;
    if (shift > 9) {
        return static_cast<uint16_t>(sign);
    }
    const uint32_t full = sig4 << 4;  // 8-bit mantissa with hidden 1 at bit 7 (0x80..0xF0)
    const uint32_t q_part = full >> shift;
    const uint32_t rem = full & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1);
    const uint32_t rne = q_part + ((rem > half || (rem == half && (q_part & 1u))) ? 1u : 0u);
    return static_cast<uint16_t>(sign | rne);
}

// ---- Integer helpers for fp32 / bf16 order-preserving keys (-0.0 canonicalized to +0.0) ----
FORCE_INLINE uint32_t f32_key(uint32_t bits) {
    return (bits <= 0x80000000u) ? (bits | 0x80000000u) : ~bits;
}
FORCE_INLINE uint32_t bf16_key(uint32_t bits16) {
    return (bits16 <= 0x8000u) ? (bits16 | 0x8000u) : (~bits16 & 0xFFFFu);
}

__attribute__((noinline)) inline uint32_t argmax_f32(uint32_t addr, uint32_t n, uint32_t* best_bits) {
    const volatile uint32_t tt_l1_ptr* v = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(addr);
    uint32_t bi = 0, bk = f32_key(v[0]);
    for (uint32_t i = 1; i < n; ++i) {
        const uint32_t k = f32_key(v[i]);
        if (k > bk) {
            bk = k;
            bi = i;
        }
    }
    *best_bits = v[bi];
    return bi;
}

__attribute__((noinline)) inline void hist_hi_byte(uint32_t keys_addr, uint32_t n, uint32_t hist_addr) {
    const volatile uint16_t tt_l1_ptr* k = reinterpret_cast<const volatile uint16_t tt_l1_ptr*>(keys_addr);
    volatile uint32_t tt_l1_ptr* h = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(hist_addr);
    for (uint32_t i = 0; i < n; ++i) {
        h[k[i] >> 8] = h[k[i] >> 8] + 1;
    }
}

__attribute__((noinline)) inline void f32_scores_to_bf16_keys(uint32_t src_f32, uint32_t dst_u16, uint32_t n) {
    const volatile uint32_t tt_l1_ptr* s = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(src_f32);
    volatile uint16_t tt_l1_ptr* d = reinterpret_cast<volatile uint16_t tt_l1_ptr*>(dst_u16);
    for (uint32_t i = 0; i < n; ++i) {
        d[i] = static_cast<uint16_t>(bf16_key(s[i] >> 16));
    }
}

// Monotonic non-zero multicast epoch value for (token_iter, layer_idx in 0..40, sub_step in 0..7)
FORCE_INLINE uint32_t ep_of(uint32_t tok_it, uint32_t l_idx, uint32_t sub = 0) {
    return (tok_it * 41u + l_idx) * 8u + sub + 1u;
}

// Pure-integer IEEE-754 RNE fp32 -> bf16 converter (preserves NaNs; ties round to even)
FORCE_INLINE uint16_t f32_to_bf16_rne(uint32_t u) {
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t bias = ((u >> 16) & 1u) + 0x7FFFu;
    return static_cast<uint16_t>((u + bias) >> 16);
}

// Layer feature mask for smoke_lists / census mode
FORCE_INLINE uint32_t layer_feats(uint32_t layer, uint32_t layers) {
    uint32_t f = 0;
    if (layer == 1u || layer == 14u) f |= LF_ENGRAM;
    if (layer == 2u || layer == 8u || layer == 14u) f |= LF_PAIR_R2 | LF_COMPRESS | LF_INDEX;
    if (layer == 20u) f |= LF_COMPRESS | LF_INDEX;
    if (layer == 24u || layer == 28u || layer == 32u || layer == 36u) f |= LF_INDEX;
    if (layer >= 2u && layer < 40u) f |= LF_CSA;
    if (layer + 1u == layers) f |= LF_HEAD;
    if (layer < 40u) f |= LF_BODY;
    return f;
}

// Census / smoke_lists self-feed loop (used ONLY when c.flags & FLAG_SMOKE)
template <bool IS_CTRL, uint32_t CNT_PROG, uint32_t CNT_OPS>
__attribute__((noinline)) inline void smoke_dm_main(DmCtx& c) {
    const volatile uint32_t tt_l1_ptr* hdr = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.list);
    const uint32_t nrec = hdr[CL_N];
    const uint32_t layers = hdr[CL_LAYERS] ? (hdr[CL_LAYERS] & 0xFFFFu) : 1u;
    const volatile uint32_t tt_l1_ptr* recs = hdr + 4;
    TokenLoop loop(reinterpret_cast<uint32_t>(&c.cnt[CNT_TERM]), c.maxit);
    while (loop.next()) {
        for (uint32_t layer = 0; layer < layers; ++layer) {
            const uint32_t lf = layer_feats(layer, layers);
            for (uint32_t r = 0; r < nrec; ++r) {
                const volatile uint32_t tt_l1_ptr* rec = recs + r * CR_WORDS;
                const uint32_t lreq = (rec[CR_FLAGS] >> 2) & 0x3Fu;
                if (lreq && (lf & lreq) != lreq) {
                    continue;
                }
                ++c.step;
                if constexpr (IS_CTRL) {
                    for (uint32_t i = 0; i < 3; ++i) {
                        const uint32_t cb = rec[CR_FEED + 2 * i];
                        const uint32_t p = rec[CR_FEED + 2 * i + 1];
                        if (cb != FEED_NONE && p) {
                            cb_reserve_back(cb, p);
                            cb_push_back(cb, p);
                            c.cnt[CNT_FEED_IN] = c.cnt[CNT_FEED_IN] + p;
                        }
                    }
                    push_ctrl_op(rec[0], rec[1], rec[2], rec[3], rec[4], rec[5]);
                    if (rec[CR_OP] == OP_RECONFIG) {
                        ++c.epoch;
                        unified_kernels::reconfig_cb_interfaces(
                            reinterpret_cast<uint32_t tt_l1_ptr*>(c.cbcfg + rec[CR_K] * CBCFG_BYTES),
                            c.cnt + CNT_SYNC, c.epoch);
                    }
                    for (uint32_t i = 0; i < 2; ++i) {
                        const uint32_t cb = rec[CR_FEED + 6 + 2 * i];
                        const uint32_t p = rec[CR_FEED + 7 + 2 * i];
                        if (cb != FEED_NONE && p) {
                            cb_wait_front(cb, p);
                            cb_pop_front(cb, p);
                            c.cnt[CNT_FEED_OUT] = c.cnt[CNT_FEED_OUT] + p;
                        }
                    }
                }
                c.cnt[CNT_OPS] = c.cnt[CNT_OPS] + 1;
            }
        }
    }
    if constexpr (IS_CTRL) {
        push_stop();
    }
    c.cnt[CNT_PROG] = DONE_MAGIC;
}

}  // namespace dmk
