// mk41 K2 MX decode: page reader (NCRISC, NOC0), stage k04_mx_decode_sim / k05_mx_decode_cards (driver mk/kernels/mx/run_mx.py).
//
// Source: an MX slot image in DRAM, 4352 B pages (mk/weights/mx_format.py PAGE: 8 tiles x 512 B face-ordered nibbles,
// then 8 x 32 B E8M0 tile-row scales), page p in bank p % 12 (an interleaved buffer with 4352 B pages, = c04 page_rule).
// Per unit (the unit table names its tiles as runs of consecutive slots of one page, in unit order):
//   1. the scales of EVERY tile of the unit -> CB_SC (one 32 B page per tile, one NoC read per run), pushed before the
//      unit's first staging tile: the exponent patch (TRISC2, after the unit's last pack) reads them, and the CB_SC
//      consumer (the CB_DEC consumer) releases them (mx_k2.hpp)
//   2. the nibbles of each tile -> bytes [64, 576) of a Bfp4_b staging page of CB_STAGE (512 B NoC read); the 64
//      exponent bytes of every staging page were set to 0x80 once at kernel start and are never written again (RV8).
//      A run is split at the ring end so every reservation is contiguous.
// Startup: exponent pre-fill of the whole staging ring; push the resident activation tiles of CB_ACT (tensor-backed).
// Exit self-check: every staging exponent byte is still 0x80 (status word).
// CT args: 0 MODE (unused here, kept so both RISCs of a variant share it), then TensorAccessorArgs(pages).
// RT args: 0 pages DRAM address, 1 unit table L1 address (u32 records of STRIDE words: n_runs, then runs
//          page << 8 | slot0 << 4 | count; or 0 for in-L1 benchmark prefill), 2 U units, 3 T tiles per unit, 4 STRIDE,
//          5 KA activation tiles to push, 6 status L1 address (this RISC writes words 12..15:
//          {0xD0E0000C, units, tiles, staging exponent bytes != 0x80}).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t CB_ACT = 0, CB_STAGE = 2, CB_SC = 3;
    constexpr uint32_t STAGE_PAGE = 576, EXP_BYTES = 64, NIB_BYTES = 512, SCALE_BYTES = 32, PAGE_NIBS = 4096;
    constexpr auto pa = TensorAccessorArgs<1>();
    const uint32_t pages_addr = get_arg_val<uint32_t>(0);
    const uint32_t table = get_arg_val<uint32_t>(1);
    const uint32_t U = get_arg_val<uint32_t>(2);
    const uint32_t T = get_arg_val<uint32_t>(3);
    const uint32_t STRIDE = get_arg_val<uint32_t>(4);
    const uint32_t KA = get_arg_val<uint32_t>(5);
    const uint32_t status = get_arg_val<uint32_t>(6);
    const auto pages = TensorAccessor(pa, pages_addr);

    // staging ring: exponent bytes of every page = 0x80 (each nibble then unpacks to (-1)^s * c/2 exactly)
    const uint32_t st_base = get_write_ptr(CB_STAGE);
    const uint32_t st_limit = get_local_cb_interface(CB_STAGE).fifo_limit;
    const uint32_t st_pages = (st_limit - st_base) / STAGE_PAGE;
    for (uint32_t p = 0; p < st_pages; ++p) {
        volatile uint32_t tt_l1_ptr* e = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(st_base + p * STAGE_PAGE);
        for (uint32_t w = 0; w < EXP_BYTES / 4; ++w) {
            e[w] = 0x80808080u;
        }
    }
    if (KA) {
        cb_reserve_back(CB_ACT, KA);
        cb_push_back(CB_ACT, KA);
    }

    // In-L1 decode throughput benchmark prefill (k05, MODE >= 2 passes table == 0):
    if (table == 0) {
        for (uint32_t p = 0; p < st_pages; ++p) {
            volatile uint32_t tt_l1_ptr* nib =
                reinterpret_cast<volatile uint32_t tt_l1_ptr*>(st_base + p * STAGE_PAGE + EXP_BYTES);
            for (uint32_t w = 0; w < NIB_BYTES / 4; ++w) {
                nib[w] = 0x12345678u ^ ((p * 131u + w * 17u) * 0x01010101u);
            }
        }
        const uint32_t sc_base = get_write_ptr(CB_SC);
        const uint32_t sc_limit = get_local_cb_interface(CB_SC).fifo_limit;
        for (uint32_t addr = sc_base; addr < sc_limit; addr += 4) {
            *reinterpret_cast<volatile uint32_t tt_l1_ptr*>(addr) = 0x7F7F7F7Fu;
        }
        cb_reserve_back(CB_SC, T);
        cb_push_back(CB_SC, T);
        cb_reserve_back(CB_STAGE, st_pages);
        cb_push_back(CB_STAGE, st_pages);
        volatile uint32_t tt_l1_ptr* s = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(status);
        s[12] = 0xD0E0000Cu;
        s[13] = U;
        s[14] = U * T;
        s[15] = 0;
        return;
    }

    uint32_t tiles = 0;
    for (uint32_t u = 0; u < U; ++u) {
        const volatile uint32_t tt_l1_ptr* rec = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(table) + u * STRIDE;
        const uint32_t nr = rec[0];
        // 1. scales of the whole unit
        cb_reserve_back(CB_SC, T);
        uint32_t sw = get_write_ptr(CB_SC);
        for (uint32_t r = 0; r < nr; ++r) {
            const uint32_t run = rec[1 + r];
            const uint32_t page = run >> 8, s0 = (run >> 4) & 7, cnt = run & 15;
            noc_async_read(pages.get_noc_addr(page, PAGE_NIBS + SCALE_BYTES * s0), sw, SCALE_BYTES * cnt);
            sw += SCALE_BYTES * cnt;
        }
        noc_async_read_barrier();
        cb_push_back(CB_SC, T);
        // 2. nibbles -> staging tiles
        for (uint32_t r = 0; r < nr; ++r) {
            const uint32_t run = rec[1 + r];
            const uint32_t page = run >> 8, s0 = (run >> 4) & 7, cnt = run & 15;
            uint32_t i = 0;
            while (i < cnt) {
                const uint32_t wr = get_write_ptr(CB_STAGE);
                const uint32_t room = (st_limit - wr) / STAGE_PAGE;
                const uint32_t n = (cnt - i) < room ? (cnt - i) : room;
                cb_reserve_back(CB_STAGE, n);
                for (uint32_t j = 0; j < n; ++j) {
                    noc_async_read(pages.get_noc_addr(page, NIB_BYTES * (s0 + i + j)), wr + j * STAGE_PAGE + EXP_BYTES,
                                   NIB_BYTES);
                }
                noc_async_read_barrier();
                cb_push_back(CB_STAGE, n);
                i += n;
                tiles += n;
            }
        }
    }

    uint32_t bad = 0;
    for (uint32_t p = 0; p < st_pages; ++p) {
        const volatile uint32_t tt_l1_ptr* e =
            reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(st_base + p * STAGE_PAGE);
        for (uint32_t w = 0; w < EXP_BYTES / 4; ++w) {
            const uint32_t x = e[w] ^ 0x80808080u;
            bad += ((x & 0xFFu) != 0) + ((x & 0xFF00u) != 0) + ((x & 0xFF0000u) != 0) + ((x & 0xFF000000u) != 0);
        }
    }
    volatile uint32_t tt_l1_ptr* s = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(status);
    s[12] = 0xD0E0000Cu;
    s[13] = U;
    s[14] = tiles;
    s[15] = bad;
}
