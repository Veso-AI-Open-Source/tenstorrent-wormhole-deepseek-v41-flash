// mk41 k02_matvec_sim: data-movement half (BRISC / NCRISC) of the W-core streamer + matvec units and the gang reducer.
//
// DM skeleton VENDORED from mk/kernels/dmk/dops.hpp (k01_census_sim, commit 780d691): DmCtx, bounded epoch waits that
// write a diagnostic word and give up instead of wedging the board (DESIGN 4.1 deadman), the token loop
// (PersistentLoop + iteration cap), control-record push to the TRISCs, CB reconfig phase groups (vendor/b1 epoch-word
// barrier, no AMO). k02 adds (DESIGN 4.2 / 4.3 P3-P5, decode.md 6.2):
//   stream_unit    W NCRISC: one unit of this core's bank stream into the res_ring CB, bank-local, pipelined: blocks of
//                  <= BLK pages, NB blocks in flight on trids 1..NB, each block pushed after ITS trid barrier in issue
//                  order, never straddling the CB wrap (WT A48); FLAG_VERIFY checksums every landed block (sum and
//                  Fletcher sum of its u32 words) before the push, so the host can prove addresses bit-exactly
//   ring token     W NCRISC: the bank's units are serialized in bank order: before its unit at bank position p a member
//                  waits until its token word (incremented by the partner after each partner unit) has reached the
//                  number of partner units before p, then streams, then passes one token (B1
//                  matmul_expert_compressed_dram.hpp ring idea, single-writer counters, wrap-safe compares)
//   split_lo       W BRISC: x_lo tiles of the K-slice for the split-row units (x_lo = the bf16 mantissa LSB of x as an
//                  exact bf16; x_hi needs no tile: at HiFi2 SrcB only reads x's top 1+6 bits)
//   send_partials  W BRISC: the unit's J fp32 [1x32] partials -> ROW (j - j0) of the slice-s dense [RH x 32] tile of
//                  the reducer owning n-tile j (two 64 B writes: face-left row, face-right row), one write barrier,
//                  then ONE NoC atomic increment per reducer by the number of rows it received
// No __atomic anywhere (T105): single-writer words + NoC atomic increments only.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "mv_common.hpp"
#include "../vendor/b1/kernel_utils.hpp"
#include "../vendor/b1/persistent_loop.hpp"

namespace mv {

struct DmCtx {
    uint32_t arena;
    volatile uint32_t tt_l1_ptr* cnt;
    uint32_t cbcfg;
    uint32_t list;
    uint32_t flags;
    uint32_t maxit;
    uint32_t index;
    uint32_t peer_xy;
    uint32_t dram;
    uint32_t bank;
    uint32_t member;
    uint32_t vc;
    uint64_t deadman;
    uint32_t diag;    // this RISC's 16 B of the role's diag region (BRISC +0, NCRISC +16)
    uint32_t epoch;   // this RISC's CB-reconfig epoch
    uint32_t fail;    // bounded waits that gave up on this RISC
};

template <uint32_t OFF_COUNTERS, uint32_t OFF_CBCFG, uint32_t OFF_DIAG, uint32_t DIAG_SLOT>
inline DmCtx dm_ctx() {
    DmCtx c;
    c.arena = get_arg_val<uint32_t>(RT_ARENA);
    c.cnt = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + OFF_COUNTERS);
    c.cbcfg = c.arena + OFF_CBCFG;
    c.list = get_arg_val<uint32_t>(RT_LIST);
    c.flags = get_arg_val<uint32_t>(RT_FLAGS);
    c.maxit = get_arg_val<uint32_t>(RT_MAXIT);
    c.index = get_arg_val<uint32_t>(RT_INDEX);
    c.peer_xy = get_arg_val<uint32_t>(RT_PEER);
    c.dram = get_arg_val<uint32_t>(RT_DRAM);
    c.bank = get_arg_val<uint32_t>(RT_BANK);
    c.member = get_arg_val<uint32_t>(RT_MEMBER);
    c.vc = get_arg_val<uint32_t>(RT_VC);
    c.deadman = (static_cast<uint64_t>(get_arg_val<uint32_t>(RT_DEADMAN_HI)) << 32) | get_arg_val<uint32_t>(RT_DEADMAN_LO);
    c.diag = c.arena + OFF_DIAG + 16 * DIAG_SLOT;
    c.epoch = 0;
    c.fail = 0;
    return c;
}

// ---- bounded wait: word >= target (wrap-safe). On timeout: diag {0xDEAD0000|tag, addr, target, seen}, return false ----
__attribute__((noinline)) inline bool wait_ge(DmCtx& c, uint32_t addr, uint32_t target, uint32_t tag) {
    volatile uint32_t tt_l1_ptr* w = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(addr);
    const uint64_t t0 = get_timestamp();
    uint32_t spins = 0;
    while (static_cast<int32_t>(w[0] - target) < 0) {
        invalidate_l1_cache();
        if ((++spins & 255) == 0 && get_timestamp() - t0 > c.deadman) {
            volatile uint32_t tt_l1_ptr* d = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.diag);
            d[0] = 0xDEAD0000u | tag;
            d[1] = addr;
            d[2] = target;
            d[3] = w[0];
            ++c.fail;
            return false;
        }
    }
    return true;
}

// ---- token loop: PersistentLoop semantics (host-written termination word) with an iteration cap ----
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

// ---- control CB producer (controller RISC = BRISC) ----
FORCE_INLINE void push_ctrl(const volatile uint32_t tt_l1_ptr* rec) {
    cb_reserve_back(CB_CTRL, 1);
    volatile uint32_t tt_l1_ptr* dst = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(CB_CTRL));
    for (uint32_t i = 0; i < CR_WORDS; ++i) {
        dst[i] = rec[i];
    }
    cb_push_back(CB_CTRL, 1);
}
FORCE_INLINE void push_stop() {
    cb_reserve_back(CB_CTRL, 1);
    volatile uint32_t tt_l1_ptr* dst = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(CB_CTRL));
    dst[CR_OP] = OP_STOP;
    cb_push_back(CB_CTRL, 1);
}

FORCE_INLINE void dm_reconfig(DmCtx& c, uint32_t table) {
    ++c.epoch;
    unified_kernels::reconfig_cb_interfaces(reinterpret_cast<uint32_t tt_l1_ptr*>(c.cbcfg + table * CBCFG_BYTES),
                                            c.cnt + CNT_SYNC, c.epoch);
}

// The role's DM loop over its CtrlList. IS_CONTROLLER: push every record to the TRISCs and STOP at the end.
template <bool IS_CONTROLLER, uint32_t PROG_WORD, uint32_t OPS_WORD, uint32_t FAIL_WORD, uint32_t T0_WORD,
          typename Half>
inline void dm_main(DmCtx& c, Half&& half) {
    c.cnt[T0_WORD] = static_cast<uint32_t>(get_timestamp());
    TokenLoop loop(reinterpret_cast<uint32_t>(c.cnt + CNT_TERM), c.maxit);
    const volatile uint32_t tt_l1_ptr* hdr = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.list);
    uint32_t nrec = 0;
    while (loop.next()) {
        c.cnt[PROG_WORD] = loop.it;
        const uint32_t n = hdr[CL_N];
        const volatile uint32_t tt_l1_ptr* rec =
            reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.list + CL_HDR_BYTES);
        for (uint32_t r = 0; r < n; ++r, rec += CR_WORDS) {
            if constexpr (IS_CONTROLLER) {
                push_ctrl(rec);
            }
            if (rec[CR_OP] == OP_RECONFIG) {
                dm_reconfig(c, rec[CR_K]);
            } else {
                half(c, rec, r);
            }
            ++nrec;
        }
    }
    if constexpr (IS_CONTROLLER) {
        push_stop();
    }
    c.cnt[T0_WORD + 1] = static_cast<uint32_t>(get_timestamp());
    c.cnt[FAIL_WORD] = c.fail;
    c.cnt[OPS_WORD] = nrec;
    c.cnt[PROG_WORD] = DONE_MAGIC;
}

// =====================================================================================================================
// W NCRISC: bank-local resident streamer (R004 / p05a dram_bank_reader.cpp trid window; T013: 2 KiB pages saturate)
// =====================================================================================================================
// RING CHUNK RULE (k02 contract 'ring'): the TRISC consumes the ring in CHUNKS -- one K step of one n-tile group: ct =
// min(bct, J - j0) pages for STD / SPLIT, 2 pages (Fh, Fl) for MHC -- and reads a chunk's pages at consecutive L1
// addresses (llk_unpack_AB_matmul has no wrap; llk_pop_tiles asserts a pop never straddles fifo_limit). So a chunk
// never straddles the ring end: when the next chunk does not fit before the end, the producer pushes the remaining
// (end - wr) / page slots as a PAD block (no reads, no data) and the chunk starts at the ring base; the consumer
// (mv_ops.hpp ring_align) pops the same pad. Both sides decide from the same ring position with the same chunk
// sizes, so they agree without communication. The DRAM stream itself has no pads (the c04b image is unchanged).
// Chunk order of one unit = the contract tile order: for j0 in 0, bct, ...: for k in the slice: chunk(ct).
struct Chunks {
    uint32_t J, nk, step, per, j0, k, ct;
    bool more;
    FORCE_INLINE Chunks(uint32_t op, uint32_t J_, uint32_t nk_, uint32_t bct) :
        J(J_), nk(nk_), step(op == OP_MV_MHC ? 1u : bct), per(op == OP_MV_MHC ? 2u : 0u), j0(0), k(0), ct(0),
        more(J_ > 0 && nk_ > 0) {
        ct = (J < step) ? J : step;
    }
    FORCE_INLINE uint32_t size() const { return per ? per : ct; }
    FORCE_INLINE void next() {
        if (++k == nk) {
            k = 0;
            j0 += step;
            if (j0 >= J) {
                more = false;
            } else {
                ct = (J - j0) < step ? (J - j0) : step;
            }
        }
    }
};

// One unit of this core's bank stream into the ring CB: rec[W_SOFF] = byte offset of the unit inside the bank's
// contiguous span (page p of a DRAM-interleaved buffer lives in bank p % 12 at offset (p / 12) * page, so bank b's
// pages are base + i * page). Blocks = whole chunks, <= BLK pages, never straddling the ring end, NB in flight
// (trids 1..NB), each pushed in issue order after its own trid barrier; never more unpushed pages than the ring holds.
// FLAG_VERIFY: sum + Fletcher sum of every landed u32 word in stream order (pads excluded) -> counters[CSUM + 2 slot].
template <uint32_t NB, uint32_t BLK>
__attribute__((noinline)) inline uint32_t stream_unit(DmCtx& c, const volatile uint32_t tt_l1_ptr* rec, uint32_t cb,
                                                      uint32_t slot) {
    const uint64_t bank_noc = get_noc_addr_from_bank_id<true>(c.bank, c.dram);
    const uint32_t src = static_cast<uint32_t>(bank_noc);
    LocalCBInterface& cbi = get_local_cb_interface(cb);
    const uint32_t page = cbi.fifo_page_size;
    const uint32_t cb_end = cbi.fifo_limit;
    const uint32_t cb_base = cbi.fifo_limit - cbi.fifo_size;
    const uint32_t cap = cbi.fifo_num_pages;
    const bool verify = (c.flags & FLAG_VERIFY) != 0;
    uint32_t off = rec[W_SOFF];
    Chunks ch(rec[CR_OP], rec[CR_N], rec[CR_K], rec[CR_B]);
    uint32_t s1 = 0, s2 = 0, pads = 0;
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(bank_noc, page, c.vc);
    uint32_t wa = get_write_ptr(cb);       // == the CB's write pointer: every block is pushed in order, none straddles
    uint32_t f_pages[NB], f_l1[NB];        // in-flight ring: pages and L1 start of the block on trid (i % NB) + 1
    bool f_pad[NB];
    uint32_t head = 0, tail = 0, inflight = 0;
    while (ch.more || head != tail) {
        if (ch.more && (head - tail) < NB) {
            const uint32_t first = ch.size();
            if (wa + first * page > cb_end) {          // the next chunk would straddle: PAD to the ring end
                const uint32_t rem = (cb_end - wa) / page;
                if (inflight + rem <= cap) {
                    cb_reserve_back(cb, inflight + rem);
                    f_pages[head % NB] = rem;
                    f_l1[head % NB] = wa;
                    f_pad[head % NB] = true;
                    ++head;
                    inflight += rem;
                    pads += rem;
                    wa = cb_base;
                    continue;
                }
            } else {
                uint32_t n = 0;
                while (ch.more) {                     // pack whole chunks into one block
                    const uint32_t cs = ch.size();
                    if (n + cs > BLK || wa + (n + cs) * page > cb_end || inflight + n + cs > cap) {
                        break;
                    }
                    n += cs;
                    ch.next();
                }
                if (n) {
                    cb_reserve_back(cb, inflight + n);
                    const uint32_t trid = (head % NB) + 1;
                    noc_async_read_set_trid(trid);
                    uint32_t l1 = wa;
                    for (uint32_t i = 0; i < n; ++i) {
                        noc_async_read_one_packet_with_state_with_trid(src, off, l1, trid);
                        off += page;
                        l1 += page;
                    }
                    f_pages[head % NB] = n;
                    f_l1[head % NB] = wa;
                    f_pad[head % NB] = false;
                    ++head;
                    inflight += n;
                    wa = (l1 >= cb_end) ? cb_base : l1;
                    continue;   // keep NB blocks in flight before waiting on the oldest
                }
            }
            if (head == tail) {   // nothing in flight and nothing fits: ring smaller than a chunk (host asserts)
                break;
            }
        }
        // retire the oldest block: its trid barrier, optional checksum, push (pads: push only)
        const uint32_t i = tail % NB;
        if (!f_pad[i]) {
            noc_async_read_barrier_with_trid(i + 1);
            if (verify) {
                const volatile uint32_t tt_l1_ptr* p = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(f_l1[i]);
                const uint32_t nw = (f_pages[i] * page) >> 2;
                for (uint32_t w = 0; w < nw; ++w) {
                    s1 += p[w];
                    s2 += s1;
                }
            }
        }
        cb_push_back(cb, f_pages[i]);
        inflight -= f_pages[i];
        ++tail;
    }
    noc_async_read_set_trid(0);
    if (verify && slot < CSUM_MAX_UNITS) {
        c.cnt[CNT_CSUM + 2 * slot] = s1;
        c.cnt[CNT_CSUM + 2 * slot + 1] = s2;
    }
    return pads;
}

// ring token: one increment of the partner's token word (the partner waits on it)
FORCE_INLINE void token_pass(const DmCtx& c) {
    const uint32_t px = c.peer_xy & 0xFF, py = (c.peer_xy >> 8) & 0xFF;
    noc_semaphore_inc(get_noc_addr(px, py, reinterpret_cast<uint32_t>(c.cnt + CNT_TOKEN)), 1);
}

// =====================================================================================================================
// W BRISC: x_lo tiles of the split-row units, dense-row partial sends
// =====================================================================================================================
// x_lo of one bf16 value: x - x_hi, x_hi = x with the mantissa LSB cleared (exactly what SrcB reads at HiFi2). The LSB
// is 2^(e-134) for biased exponent e: a normal bf16 (exponent e-7) for e >= 8, a bf16 denormal (mantissa bit e-1) for
// 1 <= e <= 7, the smallest denormal for a denormal x; +0 when the LSB is clear; Inf/NaN -> 0.
FORCE_INLINE uint32_t bf16_lo(uint32_t v) {
    if (!(v & 1u)) {
        return 0;
    }
    const uint32_t e = (v >> 7) & 0xFFu, s = v & 0x8000u;
    if (e == 0xFFu) {
        return 0;
    }
    if (e >= 8) {
        return s | ((e - 7) << 7);
    }
    if (e >= 1) {
        return s | (1u << (e - 1));
    }
    return s | 1u;
}

// nk [1x32] bf16 tiles of x (act_in tiles a0..a0+nk-1, 64 B each = the 32 values row-major) -> x_lo tiles in cb_lo
__attribute__((noinline)) inline void split_lo(uint32_t act_base, uint32_t a0, uint32_t nk, uint32_t cb_lo) {
    cb_reserve_back(cb_lo, nk);
    const volatile uint32_t tt_l1_ptr* s = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(act_base + a0 * 64);
    volatile uint32_t tt_l1_ptr* d = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(cb_lo));
    for (uint32_t i = 0; i < nk * 16; ++i) {
        const uint32_t w = s[i];
        d[i] = bf16_lo(w & 0xFFFFu) | (bf16_lo(w >> 16) << 16);
    }
    cb_push_back(cb_lo, nk);
}

// byte offset of row j inside a dense [RH x 32] fp32 tile: face-left row and face-right row (faces of min(RH,16) rows)
FORCE_INLINE uint32_t dense_row_left(uint32_t RH, uint32_t j) {
    const uint32_t fr = RH < 16 ? RH : 16;
    return (2 * (j >> 4)) * fr * 64 + (j & 15) * 64;
}

// The unit's J partials ([1x32] fp32 pages of cb_part, popped here) -> the reducers' dense landing rows, then one
// write barrier and one arrival increment per reducer (the row count it received).
__attribute__((noinline)) inline void send_partials(DmCtx& c, const volatile uint32_t tt_l1_ptr* rec, uint32_t J,
                                                    uint32_t cb_part) {
    const uint32_t s = rec[W_SLICE];
    const uint32_t geom = rec[W_GEOM];
    const uint32_t RH = geom & 0xFFu, JR = (geom >> 8) & 0xFFu, nred = (geom >> 16) & 0xFFu;
    const uint32_t fr = RH < 16 ? RH : 16;
    const uint32_t land = c.arena + rec[W_LAND] + s * RH * 128;
    cb_wait_front(cb_part, J);
    const uint32_t src = get_read_ptr(cb_part);
    for (uint32_t j = 0; j < J; ++j) {
        const uint32_t r = j / JR, row = j - r * JR;
        const uint32_t xy = (rec[W_RXY + (r >> 1)] >> (16 * (r & 1))) & 0xFFFFu;
        const uint32_t x = xy & 0xFF, y = xy >> 8;
        const uint32_t left = land + dense_row_left(RH, row);
        noc_async_write(src + j * 128, get_noc_addr(x, y, left), 64);
        noc_async_write(src + j * 128 + 64, get_noc_addr(x, y, left + fr * 64), 64);
    }
    noc_async_write_barrier();
    for (uint32_t r = 0; r < nred; ++r) {
        const uint32_t xy = (rec[W_RXY + (r >> 1)] >> (16 * (r & 1))) & 0xFFFFu;
        const uint32_t rows = (J - r * JR) < JR ? (J - r * JR) : JR;
        noc_semaphore_inc(get_noc_addr(xy & 0xFF, xy >> 8, c.arena + rec[W_RCNT]), rows);
    }
    noc_async_atomic_barrier();
    cb_pop_front(cb_part, J);
}

}  // namespace mv
