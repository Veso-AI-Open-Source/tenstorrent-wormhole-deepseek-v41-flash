// mk41 pf05_pgemm_ccl_sim / pf06_pgemm_ccl_cards: C core (0,6) single fabric endpoint (BRISC).
// Supports both 1D ring multicast (CMD_AG_MCAST: east 4 / west 3) and 1D ring unicast (CMD_UNICAST: shortest ring path
// to dst_chip) with fused write + atomic semaphore increment, plus GO/TERM relay and DONE collection.
// Compiled with -Os and a single noinline fused-packet helper so .text stays well under 8 KB on R chips (T085).
#pragma GCC optimize("Os")
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "pgemm_proto.hpp"

#ifndef PGEMM_MODE
#define PGEMM_MODE 0
#endif
#ifndef PGEMM_SRC_SHA
#define PGEMM_SRC_SHA 0
#endif
#define PGEMM_CAT2(a, b) a##b
#define PGEMM_CAT(a, b) PGEMM_CAT2(a, b)
extern "C" __attribute__((used)) const uint32_t PGEMM_CAT(pgemm_tag_, PGEMM_SRC_SHA) = 0x50474D35u;

#if PGEMM_MODE == 0
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#endif

namespace {
using namespace pgemm;

inline uint64_t noc_xy(uint32_t xy16, uint32_t l1) {
    return get_noc_addr(xy16 & 0xFFu, (xy16 >> 8) & 0xFFu, l1);
}

#if PGEMM_MODE == 0
using Sender = tt::tt_fabric::WorkerToFabricEdmSender;
using Hdr = volatile tt_l1_ptr PACKET_HEADER_TYPE*;

__attribute__((noinline)) void send_fused(
    Sender* s, Hdr h, uint32_t src_l1, uint32_t size, uint64_t dst_noc, uint64_t sem_noc, uint32_t inc, uint32_t hops,
    bool mcast) {
    if (mcast) {
        h->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(hops)});
    } else {
        h->to_chip_unicast(static_cast<uint8_t>(hops));
    }
    h->to_noc_fused_unicast_write_atomic_inc(
        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_noc, sem_noc, static_cast<uint16_t>(inc), true}, size);
    s->wait_for_empty_write_slot();
    s->send_payload_without_header_non_blocking_from_address(src_l1, size);
    s->send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(h), sizeof(PACKET_HEADER_TYPE));
    noc_async_writes_flushed();
}

__attribute__((noinline)) void send_inc(Sender* s, Hdr h, uint64_t sem_noc, uint32_t hops, bool mcast) {
    if (mcast) {
        h->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(hops)});
    } else {
        h->to_chip_unicast(static_cast<uint8_t>(hops));
    }
    h->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{sem_noc, 1, true});
    s->wait_for_empty_write_slot();
    s->send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(h), sizeof(PACKET_HEADER_TYPE));
    noc_async_writes_flushed();
}
#endif

__attribute__((noinline)) void relay_local(
    uint32_t nlocal, const uint32_t* wxy, uint32_t l1_addr, uint32_t val) {
    for (uint32_t i = 0; i < nlocal; ++i) {
        noc_inline_dw_write(noc_xy(wxy[i], l1_addr), val);
    }
}

}  // namespace

void kernel_main() {
    using namespace pgemm;
    const uint32_t base = get_arg_val<uint32_t>(CA_BASE);
    const uint32_t me = get_arg_val<uint32_t>(CA_ME);
    const uint32_t K = get_arg_val<uint32_t>(CA_K);
    const uint32_t go_target = get_arg_val<uint32_t>(CA_GO);
    const uint32_t done_target = get_arg_val<uint32_t>(CA_DONE);
    const uint32_t ldone_target = get_arg_val<uint32_t>(CA_LDONE);
    const uint32_t nprod = get_arg_val<uint32_t>(CA_NPROD);
    const uint32_t nlocal = get_arg_val<uint32_t>(CA_NLOCAL);
    uint32_t wxy[N_LOCAL];
    for (uint32_t i = 0; i < N_LOCAL; ++i) {
        wxy[i] = get_arg_val<uint32_t>(CA_XY0 + i);
    }
    const uint64_t deadman =
        (static_cast<uint64_t>(get_arg_val<uint32_t>(CA_DEAD_HI)) << 32) | get_arg_val<uint32_t>(CA_DEAD_LO);
    (void)get_arg_val<uint32_t>(CA_CHUNK);
    const uint32_t my_xy = get_arg_val<uint32_t>(CA_MYXY);

    volatile tt_l1_ptr uint32_t* blk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + OFF_REC);
    for (uint32_t i = 0; i < 32; ++i) {
        rec[i] = 0;
    }
    rec[R_MAGIC] = REC_MAGIC;
    rec[R_CHIP] = me;
    rec[R_ROLE] = ROLE_C;
    rec[R_MODE] = PGEMM_MODE;
    rec[R_STAGE] = ST_INIT;
    rec[R_T0] = static_cast<uint32_t>(get_timestamp());

#if PGEMM_MODE == 0
    size_t arg_idx = C_RT_FABRIC;
    auto fab = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
    fab.open_finish();
    rec[R_CONN] = (fab.has_forward_connection() ? 1u : 0u) | (fab.has_backward_connection() ? 2u : 0u);
    if (!fab.has_forward_connection() || !fab.has_backward_connection()) {
        rec[R_STATUS] = STATUS_DEADMAN | ST_INIT;
        fab.close();
        rec[R_DONE] = DONE_MAGIC;
        return;
    }
    Sender* east = &fab.get_forward_connection();
    Sender* west = &fab.get_backward_connection();
    auto hdr = [&](uint32_t slot) -> Hdr {
        return reinterpret_cast<Hdr>(base + OFF_HDR + (slot & (N_HDR - 1u)) * HDR_BYTES);
    };
    uint32_t h = 0;
#endif

    // ---- 1. Wait for GO ----
    rec[R_STAGE] = ST_GO_WAIT;
    const uint64_t t_go0 = get_timestamp();
    uint32_t go_spins = 0;
    while (static_cast<int32_t>(blk[OFF_GO / 4] - go_target) < 0) {
        invalidate_l1_cache();
        if (blk[OFF_TERM / 4] != 0) {
            break;
        }
        if ((++go_spins & 63u) == 0u && (get_timestamp() - t_go0) > deadman) {
            rec[R_STATUS] = STATUS_DEADMAN | ST_GO_WAIT;
            break;
        }
    }
    rec[R_GO_SPINS] = go_spins;
    rec[R_T_GO] = static_cast<uint32_t>(get_timestamp());

#if PGEMM_MODE == 0
    if (me == K && rec[R_STATUS] == STATUS_RUNNING) {
        const uint64_t go_noc = noc_xy(my_xy, base + OFF_GO);
        send_inc(east, hdr(h++), go_noc, RANGE_E, true);
        send_inc(west, hdr(h++), go_noc, RANGE_W, true);
        rec[R_RELAY] |= 1u;
    }
#endif
    relay_local(nlocal, wxy, base + OFF_GO, go_target);
    noc_async_writes_flushed();

    // ---- 2. Drain producer command rings & monitor LDONE / TERM ----
    rec[R_STAGE] = ST_RUN;
    uint32_t rd[N_PROD];
    uint32_t cmds[N_PROD];
    for (uint32_t p = 0; p < N_PROD; ++p) {
        rd[p] = blk[(OFF_RD + 16 * p) / 4];
        cmds[p] = 0;
    }
    uint32_t pkts = 0;
    uint32_t loops = 0;
    bool term_relayed = false;
    const uint64_t t_run0 = get_timestamp();

    while (rec[R_STATUS] == STATUS_RUNNING) {
        invalidate_l1_cache();
        ++loops;
        if (blk[OFF_TERM / 4] != 0 && !term_relayed) {
            term_relayed = true;
            rec[R_RELAY] |= 4u;
            rec[R_TERM_AT] = ST_RUN;
#if PGEMM_MODE == 0
            if (me == K) {
                const uint64_t term_noc = noc_xy(my_xy, base + OFF_TERM);
                send_inc(east, hdr(h++), term_noc, RANGE_E, true);
                send_inc(west, hdr(h++), term_noc, RANGE_W, true);
                rec[R_RELAY] |= 2u;
            }
#endif
            relay_local(nlocal, wxy, base + OFF_TERM, 1u);
            noc_async_writes_flushed();
        }

        bool any_work = false;
        for (uint32_t p = 0; p < nprod; ++p) {
            const uint32_t wr = blk[(OFF_WR + 16 * p) / 4];
            if (static_cast<int32_t>(wr - rd[p]) <= 0) {
                continue;
            }
            any_work = true;
            const uint32_t w = rd[p];
            volatile tt_l1_ptr const uint32_t* cmd = reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(
                base + OFF_RING + p * RING_STRIDE + (w & RING_MASK) * 32u);
            const uint32_t w0 = cmd[0];
            const uint32_t cmd_op = w0 & 0xFFu;
            const uint32_t dst_chip = (w0 >> 16) & 0xFFu;
            const uint32_t sz = cmd[1];
            const uint32_t dst_base = cmd[2];
            const uint32_t sem_addr = cmd[3];
            const uint32_t src_l1 = cmd[4];
            const uint32_t xy = cmd[5] & 0xFFFFu;
            const uint64_t dst_noc = noc_xy(xy, dst_base);
            const uint64_t sem_noc = noc_xy(xy, sem_addr);

#if PGEMM_MODE == 0
            if (cmd_op == CMD_AG_MCAST) {
                send_fused(east, hdr(h++), src_l1, sz, dst_noc, sem_noc, 1u, RANGE_E, true);
                send_fused(west, hdr(h++), src_l1, sz, dst_noc, sem_noc, 1u, RANGE_W, true);
                pkts += 2u;
            } else {
                const uint32_t eh = (dst_chip + N_CHIPS - me) & 7u;
                const uint32_t wh = (me + N_CHIPS - dst_chip) & 7u;
                if (eh <= wh) {
                    send_fused(east, hdr(h++), src_l1, sz, dst_noc, sem_noc, 1u, eh, false);
                } else {
                    send_fused(west, hdr(h++), src_l1, sz, dst_noc, sem_noc, 1u, wh, false);
                }
                pkts += 1u;
            }
#else
            noc_async_write(src_l1, dst_noc, sz);
            noc_async_write_barrier();
            noc_semaphore_inc(sem_noc, 1u);
            noc_async_atomic_barrier();
            pkts += 1u;
#endif
            rd[p] = w + 1u;
            blk[(OFF_RD + 16 * p) / 4] = rd[p];
            noc_inline_dw_write(noc_xy(wxy[p], base + OFF_CREDIT), rd[p]);
            noc_async_writes_flushed();
            cmds[p] += 1u;
        }

        if (!any_work) {
            if (static_cast<int32_t>(blk[OFF_LDONE / 4] - ldone_target) >= 0) {
                break;
            }
            if ((loops & 255u) == 0u && (get_timestamp() - t_run0) > deadman) {
                rec[R_STATUS] = STATUS_DEADMAN | ST_RUN;
                break;
            }
        }
    }

    for (uint32_t p = 0; p < N_PROD; ++p) {
        rec[R_CMDS0 + p] = cmds[p];
    }
    rec[R_PKTS] = pkts;
    rec[R_LOOPS] = loops;

    // ---- 3. Report DONE to collector K and close fabric ----
    rec[R_STAGE] = ST_DONE_WAIT;
    const uint64_t done_noc = noc_xy(my_xy, base + OFF_DONE);
#if PGEMM_MODE == 0
    if (me == K) {
        noc_semaphore_inc(done_noc, 1);
        noc_async_atomic_barrier();
        rec[R_DONE_HOPS] = 0;
    } else {
        const uint32_t eh = (K + N_CHIPS - me) & 7u;
        const uint32_t wh = (me + N_CHIPS - K) & 7u;
        if (eh <= wh) {
            send_inc(east, hdr(h++), done_noc, eh, false);
            rec[R_DONE_HOPS] = eh;
        } else {
            send_inc(west, hdr(h++), done_noc, wh, false);
            rec[R_DONE_HOPS] = 0x100u | wh;
        }
    }
    if (me == K && rec[R_STATUS] == STATUS_RUNNING) {
        const uint64_t t_d0 = get_timestamp();
        uint32_t d_spins = 0;
        while (static_cast<int32_t>(blk[OFF_DONE / 4] - done_target) < 0) {
            invalidate_l1_cache();
            if (blk[OFF_TERM / 4] != 0 && !term_relayed) {
                term_relayed = true;
                rec[R_RELAY] |= 6u;
                rec[R_TERM_AT] = ST_DONE_WAIT;
                const uint64_t term_noc = noc_xy(my_xy, base + OFF_TERM);
                send_inc(east, hdr(h++), term_noc, RANGE_E, true);
                send_inc(west, hdr(h++), term_noc, RANGE_W, true);
                relay_local(nlocal, wxy, base + OFF_TERM, 1u);
                noc_async_writes_flushed();
            }
            if ((++d_spins & 63u) == 0u && (get_timestamp() - t_d0) > deadman) {
                rec[R_STATUS] = STATUS_DEADMAN | ST_DONE_WAIT;
                break;
            }
        }
    }
    fab.close();
#else
    noc_semaphore_inc(done_noc, 1);
    noc_async_atomic_barrier();
    (void)done_target;
#endif

    if (rec[R_STATUS] == STATUS_RUNNING) {
        rec[R_STATUS] = term_relayed ? STATUS_TERM : STATUS_OK;
    }
    rec[R_T_END] = static_cast<uint32_t>(get_timestamp());
    rec[R_STAGE] = ST_CLOSED;
    rec[R_DONE] = DONE_MAGIC;
}
