// SPDX-License-Identifier: Apache-2.0
// mk41 k14 MoE CONSUMER stand-in (Wormhole b0, tt-metal v0.81; stage k14_paging_sim). BRISC (RISCV_0) on NOC0.
// In the decode megakernel 53 W/A/spare cores consume every routed expert's slot (DESIGN 4.4); here each consumer c of
// n reads its stripe (pages c, c + n, c + 2n, ... < consume_pages) of every ordered slot and Fletcher-sums it, which
// is enough to prove the S core's work orders, READY masks and slot ownership (I1) end to end.
//   per layer step: wait for the WO line {seq, n, ~seq, WO_MAGIC} -> copy the WorkOrderBlock (sample-before-use) ->
//   validate (seq, n <= 7, every order of the block's layer, pick index j at position j, slot inside that layer's
//   pool: CE_* error codes, reported in the done line, the S core then raises ERR_INVARIANT) -> consume orders as their
//   bit shows in the READY mask line (hits at once, misses as READY lands; lowest pick index first) -> results
//   n x (a, b) into the S core's cland slot, then the done line {seq, err, ~seq, CDONE_MAGIC}.
//   exit: STOP word in ctrl[C_STOP] (written by the S core, or the host as a backstop) or the deadman; then the exit
//   line {CEXIT_MAGIC, reason, steps, err} at the S core's cexit + 16 c.
// Slot page p of slot s lives in DRAM bank p % nb at bank offset slot_buf + s * (pps / nb) * page + (p / nb) * page
// (the interleaved buffer's page = one row, T051 / R030).
// CBs: none. Semaphores: none. RUNTIME ARGS: [0] ctrl block [1] cfg block (k14_layout.hpp CF_C_*).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "../paging_proto.hpp"
#include "k14_layout.hpp"

using namespace mkp;
using namespace k14;

typedef volatile tt_l1_ptr uint32_t* vp32;

void kernel_main() {
    vp32 ctrl = reinterpret_cast<vp32>(get_arg_val<uint32_t>(0));
    vp32 f = reinterpret_cast<vp32>(get_arg_val<uint32_t>(1));
    ctrl[C_STATE] = STATE_BOOT;
    for (uint32_t i = C_REASON; i < 32; i++) {
        ctrl[i] = 0;
    }
    ctrl[CC_ROLE] = f[CF_ROLE];
    if (f[CF_MAGIC] != CFG_MAGIC || f[CF_ROLE] != ROLE_CONS) {
        ctrl[C_STATE] = STATE_DONE;
        return;
    }
    const uint32_t c = f[CF_INDEX], ncons = f[CF_C_NCONS];
    const uint32_t sxy = f[CF_C_SXY], s_cland = f[CF_C_SCLAND], s_cexit = f[CF_C_SCEXIT];
    const uint32_t slot_buf = f[CF_C_SLOTBUF], page = f[CF_C_PAGE], pps = f[CF_C_PPS], nb = f[CF_C_NB];
    const uint32_t cpages = f[CF_C_CPAGES], cstride = f[CF_C_CSTRIDE], nl = f[CF_C_NL], nslot = f[CF_C_NSLOT];
    vp32 pool = reinterpret_cast<vp32>(f[CF_C_A_POOL]);
    vp32 woline = reinterpret_cast<vp32>(f[CF_C_A_WOLINE]);
    vp32 wo = reinterpret_cast<vp32>(f[CF_C_A_WO]);
    vp32 rdy = reinterpret_cast<vp32>(f[CF_C_A_RDY]);
    const uint32_t land_l1 = f[CF_C_A_LAND];
    vp32 land = reinterpret_cast<vp32>(land_l1);
    const uint32_t res_l1 = f[CF_C_A_RES];
    vp32 res = reinterpret_cast<vp32>(res_l1);
    const uint32_t line_l1 = f[CF_C_A_LINE];
    vp32 line = reinterpret_cast<vp32>(line_l1);
    vp32 blk = reinterpret_cast<vp32>(f[CF_C_A_BLK]);
    const uint64_t deadman = (static_cast<uint64_t>(f[CF_DEADMAN_HI]) << 32) | f[CF_DEADMAN_LO];
    const uint32_t slot_stride = nb ? (pps / nb) * page : 0;
    const uint32_t pw = page >> 2;
    const uint64_t s_res = get_noc_addr(sxy >> 16, sxy & 0xFFFFu, s_cland + c * CLAND_STRIDE);
    uint32_t step = 0, reason = 0, err = 0, orders = 0, pages = 0;
    uint32_t wait_cyc = 0, read_cyc = 0;
    ctrl[C_STATE] = STATE_RUN;
    while (true) {
        const uint32_t seq = step + 1;
        uint64_t t0 = get_timestamp();
        uint32_t c0 = static_cast<uint32_t>(t0), it = 0;
        while (!(woline[0] == seq && woline[2] == ~seq && woline[3] == WO_MAGIC)) {
            if (((++it) & 63u) == 0) {
                if (ctrl[C_STOP] == STOP_MAGIC) {
                    reason = X_STOP_DOORBELL;
                    goto out;
                }
                if (get_timestamp() - t0 > deadman) {
                    reason = X_DEADMAN;
                    goto out;
                }
            }
        }
        {
            const uint32_t n = woline[1];
            for (uint32_t i = 0; i < 32; i++) {
                blk[i] = wo[i];
            }
            const uint32_t L = blk[1] & 0xFFFFu;
            uint32_t e = 0;
            if (blk[0] != seq || n > WO_ORDERS || ((blk[1] >> 16) & 0xFFu) != n) {
                e = CE_BLOCK;
            } else if (L >= nl) {
                e = CE_LAYER;
            } else {
                const uint32_t q0 = pool[2 * L], pb = q0 & 0xFFFFu, pn = q0 >> 16;
                for (uint32_t j = 0; j < n && !e; j++) {
                    vp32 o = blk + 4 + 4 * j;
                    const uint32_t s = o[2] & 0xFFFFu;
                    if (o[0] != seq || (o[1] & 0xFFu) != L || ((o[1] >> 8) & 0xFFu) != j) {
                        e = CE_BLOCK;
                    } else if (s < pb || s >= pb + pn || s >= nslot) {
                        e = CE_POOL;  // I1: a work order outside the layer's pool
                    }
                }
            }
            for (uint32_t j = 0; j < 2 * WO_ORDERS + 2; j++) {
                res[4 + j] = 0;
            }
            if (!e) {
                const uint32_t full = (1u << n) - 1u;
                uint32_t done = 0;
                t0 = get_timestamp();
                it = 0;
                while (done != full) {
                    uint32_t mask = 0;
                    const uint32_t m = rdy[1];
                    if (rdy[0] == seq && rdy[2] == ~m && rdy[3] == (seq ^ RDY_MAGIC)) {
                        mask = m & full & ~done;
                    }
                    if (!mask) {
                        if (((++it) & 63u) == 0) {
                            if (ctrl[C_STOP] == STOP_MAGIC) {
                                reason = X_STOP_DOORBELL;
                                goto out;
                            }
                            if (get_timestamp() - t0 > deadman) {
                                reason = X_DEADMAN;
                                goto out;
                            }
                        }
                        continue;
                    }
                    uint32_t j = 0;
                    while (!((mask >> j) & 1u)) {
                        j++;
                    }
                    const uint32_t s = blk[4 + 4 * j + 2] & 0xFFFFu;
                    const uint32_t r0 = static_cast<uint32_t>(get_timestamp());
                    uint32_t a = 0, b = 0;
                    uint32_t bank = c, row = 0;  // page c, c + ncons, ...: bank = pg % nb, row = pg / nb, no divide
                    while (bank >= nb) {
                        bank -= nb;
                        row++;
                    }
                    for (uint32_t pg = c; pg < cpages; pg += ncons) {
                        noc_async_read(get_noc_addr_from_bank_id<true>(bank, slot_buf + s * slot_stride + row * page),
                                       land_l1, page);
                        noc_async_read_barrier();
                        for (uint32_t w = 0; w < pw; w += cstride) {
                            a += land[w];
                            b += a;
                        }
                        pages++;
                        bank += ncons;
                        while (bank >= nb) {
                            bank -= nb;
                            row++;
                        }
                    }
                    read_cyc += static_cast<uint32_t>(get_timestamp()) - r0;
                    res[4 + 2 * j] = a;
                    res[5 + 2 * j] = b;
                    done |= 1u << j;
                    orders++;
                    t0 = get_timestamp();
                }
            } else {
                err = e;
                ctrl[C_ERRCODE] = e;
                ctrl[CC_ERR_A] = seq;
                ctrl[CC_ERR_B] = blk[1];
            }
            // results first, then the done line (same NoC, same target: the barrier orders them)
            noc_async_write(res_l1 + 16, s_res + 16, 64);
            noc_async_write_barrier();
            res[0] = seq;
            res[1] = e;
            res[2] = ~seq;
            res[3] = CDONE_MAGIC;
            noc_async_write(res_l1, s_res, 16);
            noc_async_write_barrier();
            wait_cyc += static_cast<uint32_t>(get_timestamp()) - c0;
            step++;
            ctrl[CC_STEPS] = step;
            ctrl[CC_ORDERS] = orders;
            ctrl[CC_PAGES] = pages;
            ctrl[CC_WAIT_CYC] = wait_cyc;
            ctrl[CC_READ_CYC] = read_cyc;
        }
    }
out:
    line[0] = CEXIT_MAGIC;
    line[1] = reason;
    line[2] = step;
    line[3] = err;
    noc_async_write(line_l1, get_noc_addr(sxy >> 16, sxy & 0xFFFFu, s_cexit + 16 * c), 16);
    noc_async_write_barrier();
    ctrl[CC_STEPS] = step;
    ctrl[C_REASON] = reason;
    ctrl[C_STATE] = STATE_DONE;
}
