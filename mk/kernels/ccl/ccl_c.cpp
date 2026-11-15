// mk41 k06 CCL: role C = the chip's ONLY tt-fabric endpoint (DESIGN 4.6, D19) + the command-ring server.
// BRISC (RISCV_0, NOC0), one core per chip at the c04 C cell (0,6). Protocol, L1 layout and runtime args: ccl_proto.hpp.
//
// MODES (define CCL_MODE): 0 = fabric (both FabricConnectionManager connections from the host's setup_fabric_connection
// args at C_RT_FABRIC: EAST = forward = toward ring chip c+1, WEST = backward = toward c-1); 1 = loopback (no fabric:
// every AG command is a local NoC write + atomic inc into this chip's own landing; the producers then post one command
// per VIRTUAL source chip, so the ring / staging / credits / counters / SFPU-sum logic runs on the 1-chip simulator).
//
// FLOW: open -> wait GO (termination-aware, deadman) -> [collector relays GO over the fabric] -> +1 on every producer's
// GO -> SERVE: drain the ring (producers 0..N_PROD-1 in fixed order; per command: packets, flush, RD+1, credit+1) until
// LDONE reaches its target (all producers finished), TERM (forward it; the collector also relays it to the other 7
// chips), or the deadman -> DONE report to the collector (fabric unicast, shorter direction) -> the collector waits for
// all 8 DONEs (still relaying a late TERM) -> close both connections -> record.
//
// PACKET HEADERS: slots 0/1 data chunks (east/west, reused only after noc_async_writes_flushed), 2/3 GO relay, 4/5 TERM
// relay, 6 DONE. Payload sources are C's STAGE slots (a fabric packet's payload must be in the sender's L1).
//
// CODE SIZE (T085): in ttsim x8 every R-chip binary is one UMD remote write with a 5 s flush budget (~8 KB loads,
// ~15 KB fails): -Os for the whole TU and one noinline wrapper per fabric packet type.
#pragma GCC optimize("Os")
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#ifndef CCL_MODE
#define CCL_MODE 0
#endif
#ifndef CCL_TIER_S
#define CCL_TIER_S 0
#endif
#if CCL_MODE == 0
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#endif
#include "../../engine/plan/mk41_plan.h"
#include "ccl_dm.hpp"

using namespace ccl;

namespace {
#if CCL_MODE == 0
using namespace tt::tt_fabric::linear::experimental;
using Sender = tt::tt_fabric::WorkerToFabricEdmSender;
using Hdr = volatile tt_l1_ptr PACKET_HEADER_TYPE*;
static_assert(sizeof(PACKET_HEADER_TYPE) <= PKT_HDR_SLOT, "packet header slot too small");

__attribute__((noinline)) void mc_fused(Sender* s, Hdr h, uint32_t src, uint32_t size, uint64_t dst, uint64_t sem,
                                        uint32_t inc, uint32_t range) {
    fabric_multicast_noc_fused_unicast_with_atomic_inc(
        s, h, src, size, tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, sem, inc, true}, 1,
        static_cast<uint8_t>(range));
}
__attribute__((noinline)) void mc_inc(Sender* s, Hdr h, uint64_t sem, uint32_t range) {
    fabric_multicast_noc_unicast_atomic_inc(s, h, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{sem, 1, true}, 1,
                                            static_cast<uint8_t>(range));
}
__attribute__((noinline)) void uc_inc(Sender* s, Hdr h, uint64_t sem, uint32_t hops) {
    fabric_unicast_noc_unicast_atomic_inc(s, h, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{sem, 1, true},
                                          static_cast<uint8_t>(hops));
}
Sender* g_east = nullptr;
Sender* g_west = nullptr;
#endif

constexpr uint32_t MAX_PROD = CCL_TIER_S ? N_PROD_S : N_PROD;
constexpr uint32_t WR_BASE = CCL_TIER_S ? OFF_WR_S : OFF_WR;
constexpr uint32_t RD_BASE = CCL_TIER_S ? OFF_RD_S : OFF_RD;
constexpr uint32_t HDR_BASE = CCL_TIER_S ? OFF_PKT_HDR_S : OFF_PKT_HDR;

uint32_t g_base, g_me, g_K, g_myxy, g_chunk, g_nprod, g_hseq, g_next_p;
uint32_t g_pxy[MAX_PROD];
volatile tt_l1_ptr uint32_t* g_rec;
bool g_collector, g_term_fwd, g_term_relayed;

[[maybe_unused]] uint32_t hdr_addr(uint32_t i) { return g_base + HDR_BASE + i * PKT_HDR_SLOT; }

bool term_set() {
    invalidate_l1_cache();
    return l1w(g_base + OFF_TERM)[0] != 0;
}

// TERM seen: forward it once to the local producers; the collector also relays it once to the other 7 C cores
__attribute__((noinline)) void on_term() {
    if (!g_term_fwd) {
        for (uint32_t p = 0; p < g_nprod; ++p) {
            noc_semaphore_inc(noc_xy(g_pxy[p], g_base + OFF_TERM), 1);
        }
        g_term_fwd = true;
        g_rec[R_RELAY] = g_rec[R_RELAY] | 4u;
    }
#if CCL_MODE == 0
    if (g_collector && !g_term_relayed) {
        const uint64_t t = noc_xy(g_myxy, g_base + OFF_TERM);
        mc_inc(g_east, reinterpret_cast<Hdr>(hdr_addr(4)), t, RANGE_E);
        mc_inc(g_west, reinterpret_cast<Hdr>(hdr_addr(5)), t, RANGE_W);
        g_term_relayed = true;
        g_rec[R_RELAY] = g_rec[R_RELAY] | 2u;
    }
#endif
    noc_async_writes_flushed();
    noc_async_atomic_barrier();
}

// one AG_FUSED_ATOMIC command (mk41::CCmd, c04 contract): chunks of <= chunk bytes, east range_e + west range_w
__attribute__((noinline)) uint32_t exec_cmd(const volatile tt_l1_ptr mk41::CCmd* cmd) {
    const uint32_t len = cmd->len, src = cmd->src_addr;
    const uint32_t dxy = cmd->dst_x | (static_cast<uint32_t>(cmd->dst_y) << 8);
    const uint64_t dst = noc_xy(dxy, cmd->dst_addr);
    const uint64_t sem = noc_xy(dxy, cmd->sem_addr);
    const uint32_t inc = cmd->sem_inc;
    uint32_t pkts = 0;
#if CCL_TIER_S && CCL_MODE == 0
    for (uint32_t off = 0; off < len; off += g_chunk) {
        const uint32_t sz = (len - off) < g_chunk ? (len - off) : g_chunk;
        const uint32_t hs = 8 + 2 * (g_hseq & 7);
        ++g_hseq;
        if (cmd->range_e) {
            mc_fused(g_east, reinterpret_cast<Hdr>(hdr_addr(hs)), src + off, sz, dst + off, sem, inc, cmd->range_e);
            ++pkts;
        }
        if (cmd->range_w) {
            mc_fused(g_west, reinterpret_cast<Hdr>(hdr_addr(hs + 1)), src + off, sz, dst + off, sem, inc, cmd->range_w);
            ++pkts;
        }
    }
    return pkts;
#else
    for (uint32_t off = 0; off < len; off += g_chunk) {
        const uint32_t sz = (len - off) < g_chunk ? (len - off) : g_chunk;
#if CCL_MODE == 0
        if (cmd->range_e) {
            mc_fused(g_east, reinterpret_cast<Hdr>(hdr_addr(0)), src + off, sz, dst + off, sem, inc, cmd->range_e);
            ++pkts;
        }
        if (cmd->range_w) {
            mc_fused(g_west, reinterpret_cast<Hdr>(hdr_addr(1)), src + off, sz, dst + off, sem, inc, cmd->range_w);
            ++pkts;
        }
        noc_async_writes_flushed();   // headers 0/1 and this chunk of the payload have left L1
#else
        noc_async_write(src + off, dst + off, sz);   // loopback: this chip's own landing, data first
        noc_async_write_barrier();
        noc_semaphore_inc(sem, inc);
        ++pkts;
#endif
    }
    noc_async_writes_flushed();
    noc_async_atomic_barrier();
    return pkts;
#endif
}

// drain every producer's new commands in producer order (deterministic); returns commands executed
__attribute__((noinline)) uint32_t drain(uint32_t* rd) {
    uint32_t n = 0;
    invalidate_l1_cache();
#if CCL_TIER_S
    for (uint32_t k = 0; k < g_nprod; ++k) {
        const uint32_t p = g_next_p;
        volatile tt_l1_ptr uint32_t* wr = l1w(g_base + WR_BASE + 16 * p);
        if (static_cast<int32_t>(wr[0] - rd[p]) <= 0) {
            break;
        }
        const uint32_t slot = p * RING_SLOTS + (rd[p] & (RING_SLOTS - 1));
        const auto* cmd = reinterpret_cast<const volatile tt_l1_ptr mk41::CCmd*>(g_base + OFF_RING + slot * CMD_BYTES);
        g_rec[R_PKTS] = g_rec[R_PKTS] + exec_cmd(cmd);
        rd[p] = rd[p] + 1;
        l1w(g_base + RD_BASE + 16 * p)[0] = rd[p];
        noc_async_writes_flushed();
        noc_semaphore_inc(noc_xy(g_pxy[p], g_base + OFF_CREDIT), 1);
        if (p < 3) {
            g_rec[R_CMDS0 + p] = g_rec[R_CMDS0 + p] + 1;
        }
        g_next_p = (p + 1 == g_nprod) ? 0u : (p + 1);
        ++n;
        invalidate_l1_cache();
    }
    return n;
#else
    for (uint32_t p = 0; p < g_nprod; ++p) {
        volatile tt_l1_ptr uint32_t* wr = l1w(g_base + OFF_WR + 16 * p);
        while (static_cast<int32_t>(wr[0] - rd[p]) > 0) {
            const uint32_t slot = p * RING_SLOTS + (rd[p] & (RING_SLOTS - 1));
            const auto* cmd = reinterpret_cast<const volatile tt_l1_ptr mk41::CCmd*>(g_base + OFF_RING + slot * CMD_BYTES);
            g_rec[R_PKTS] = g_rec[R_PKTS] + exec_cmd(cmd);
            rd[p] = rd[p] + 1;
            l1w(g_base + OFF_RD + 16 * p)[0] = rd[p];
            noc_semaphore_inc(noc_xy(g_pxy[p], g_base + OFF_CREDIT), 1);   // staging + ring slot free again
            g_rec[R_CMDS0 + p] = g_rec[R_CMDS0 + p] + 1;
            ++n;
            invalidate_l1_cache();
        }
    }
    if (n) {
        noc_async_atomic_barrier();
    }
    return n;
#endif
}

void finish(uint32_t status) {
    g_rec[R_STATUS] = status;
    const uint64_t t_end64 = get_timestamp();
    g_rec[R_T_END] = static_cast<uint32_t>(t_end64);
#if CCL_TIER_S
    g_rec[R_T_END_HI] = static_cast<uint32_t>(t_end64 >> 32);
#endif
}
}  // namespace

void kernel_main() {
    CCL_TAG_FN();
    g_base = get_arg_val<uint32_t>(CA_BASE);
    g_me = get_arg_val<uint32_t>(CA_ME);
    g_K = get_arg_val<uint32_t>(CA_K);
    const uint32_t go_target = get_arg_val<uint32_t>(CA_GO);
    const uint32_t done_target = get_arg_val<uint32_t>(CA_DONE);
    const uint32_t ldone_target = get_arg_val<uint32_t>(CA_LDONE);
    g_nprod = get_arg_val<uint32_t>(CA_NPROD);
    g_hseq = g_next_p = 0;
    for (uint32_t p = 0; p < MAX_PROD; ++p) {
#if CCL_TIER_S
        const uint32_t idx = (p < 3) ? (CA_PXY0 + p) : (CA_PXY3 + (p - 3));
        g_pxy[p] = (p < g_nprod) ? get_arg_val<uint32_t>(idx) : 0u;
#else
        g_pxy[p] = get_arg_val<uint32_t>(CA_PXY0 + p);
#endif
    }
    const uint64_t bound =
        (static_cast<uint64_t>(get_arg_val<uint32_t>(CA_DEAD_HI)) << 32) | get_arg_val<uint32_t>(CA_DEAD_LO);
    g_chunk = get_arg_val<uint32_t>(CA_CHUNK);
    g_myxy = get_arg_val<uint32_t>(CA_MYXY);
    g_collector = (g_me == g_K);
    g_term_fwd = g_term_relayed = false;

    g_rec = l1w(g_base + OFF_REC);
    for (uint32_t i = R_STAGE; i < REC_WORDS; ++i) {
        g_rec[i] = 0;
    }
    g_rec[R_MAGIC] = REC_MAGIC;
    g_rec[R_CHIP] = g_me;
    g_rec[R_ROLE] = ROLE_C;
    g_rec[R_MODE] = CCL_MODE;
    g_rec[R_T0] = static_cast<uint32_t>(get_timestamp());
    g_rec[R_STAGE] = ST_START;

#if CCL_MODE == 0
    size_t ai = C_RT_FABRIC;
    auto fab = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(ai);
    fab.open_finish();
    g_rec[R_CONN] = (fab.has_forward_connection() ? 1u : 0u) | (fab.has_backward_connection() ? 2u : 0u);
    g_rec[R_HDR_B] = sizeof(PACKET_HEADER_TYPE);
    if (!fab.has_forward_connection() || !fab.has_backward_connection()) {
        fab.close();
        finish(STATUS_CONN);
        g_rec[R_DONE] = DONE_MAGIC;
        return;
    }
    g_east = &fab.get_forward_connection();
    g_west = &fab.get_backward_connection();
#endif
    g_rec[R_STAGE] = ST_OPEN;

#if CCL_TIER_S && CCL_MODE == 0
    {
        const uint64_t rdy = noc_xy(g_myxy, g_base + OFF_READY);
        if (g_collector) {
            noc_semaphore_inc(rdy, 1);
        } else {
            const uint32_t eh = (g_K + N_CHIPS - g_me) % N_CHIPS, wh = (g_me + N_CHIPS - g_K) % N_CHIPS;
            if (eh <= wh) {
                uc_inc(g_east, reinterpret_cast<Hdr>(hdr_addr(7)), rdy, eh);
            } else {
                uc_inc(g_west, reinterpret_cast<Hdr>(hdr_addr(7)), rdy, wh);
            }
        }
        noc_async_writes_flushed();
        noc_async_atomic_barrier();
        if (g_collector) {
            WaitOut wrdy;
            wait_ge(g_base + OFF_READY, done_target, g_base + OFF_TERM, bound, &wrdy);
        }
    }
#endif
    // ---- GO gate: no fabric traffic before all 8 programs are launched (T085); the host releases the collector
    g_rec[R_STAGE] = ST_GO_WAIT;
    WaitOut w;
    uint32_t st = wait_ge(g_base + OFF_GO, go_target, g_base + OFF_TERM, bound, &w);
    g_rec[R_GO_SPINS] = w.spins;
    const uint64_t t_go64 = get_timestamp();
    g_rec[R_T_GO] = static_cast<uint32_t>(t_go64);
#if CCL_TIER_S
    g_rec[R_T_GO_HI] = static_cast<uint32_t>(t_go64 >> 32);
#endif
    uint32_t status = STATUS_OK;
    if (st == W_OK) {
#if CCL_MODE == 0
        if (g_collector) {
            const uint64_t go = noc_xy(g_myxy, g_base + OFF_GO);
            mc_inc(g_east, reinterpret_cast<Hdr>(hdr_addr(2)), go, RANGE_E);
            mc_inc(g_west, reinterpret_cast<Hdr>(hdr_addr(3)), go, RANGE_W);
            g_rec[R_RELAY] = 1u;
        }
#endif
        for (uint32_t p = 0; p < g_nprod; ++p) {
            noc_semaphore_inc(noc_xy(g_pxy[p], g_base + OFF_GO), 1);
        }
        noc_async_writes_flushed();
        noc_async_atomic_barrier();

        // ---- SERVE
        g_rec[R_STAGE] = ST_RUN;
        uint32_t rd[MAX_PROD];
        for (uint32_t p = 0; p < MAX_PROD; ++p) {
            rd[p] = l1w(g_base + RD_BASE + 16 * p)[0];
        }
        uint64_t t_last = get_timestamp();
        uint32_t loops = 0;
        for (;;) {
            ++loops;
            if (drain(rd)) {
#if CCL_TIER_S
                if ((loops & 63) == 0) {
                    t_last = get_timestamp();
                }
                continue;
#else
                t_last = get_timestamp();
#endif
            }
#if CCL_TIER_S
            if ((loops & 63) == 0) {
                if (term_set()) {
                    g_rec[R_TERM_AT] = ST_RUN;
                    on_term();
                    status = STATUS_TERM;
                    break;
                }
                if (get_timestamp() - t_last > bound) {
                    g_rec[R_DEAD_TAG] = ST_RUN;
                    status = STATUS_DEAD;
                    break;
                }
            }
            invalidate_l1_cache();
            if (static_cast<int32_t>(l1w(g_base + OFF_LDONE)[0] - ldone_target) >= 0) {
                while (drain(rd)) {}
                break;
            }
#else
            if (term_set()) {
                g_rec[R_TERM_AT] = ST_RUN;
                on_term();
                status = STATUS_TERM;
                break;
            }
            invalidate_l1_cache();
            if (static_cast<int32_t>(l1w(g_base + OFF_LDONE)[0] - ldone_target) >= 0) {
                drain(rd);   // LDONE comes after each producer's last credit: nothing can be left, drain is a no-op
                break;
            }
            if ((loops & 63) == 0 && get_timestamp() - t_last > bound) {
                g_rec[R_DEAD_TAG] = ST_RUN;
                status = STATUS_DEAD;
                break;
            }
#endif
        }
        g_rec[R_LOOPS] = loops;
    } else if (st == W_TERM) {
        g_rec[R_TERM_AT] = ST_GO_WAIT;
        on_term();
        status = STATUS_TERM;
    } else {
        g_rec[R_DEAD_TAG] = ST_GO_WAIT;
        status = STATUS_DEAD;
    }

    // ---- DONE report (collector: local atomic; others: fabric unicast on the shorter ring direction)
    g_rec[R_STAGE] = ST_FINISH;
    const uint64_t done = noc_xy(g_myxy, g_base + OFF_DONE);
    if (g_collector) {
        noc_semaphore_inc(done, 1);
        g_rec[R_DONE_HOPS] = 0;
    } else {
#if CCL_MODE == 0
        const uint32_t eh = (g_K + N_CHIPS - g_me) % N_CHIPS, wh = (g_me + N_CHIPS - g_K) % N_CHIPS;
        if (eh <= wh) {
            uc_inc(g_east, reinterpret_cast<Hdr>(hdr_addr(6)), done, eh);
            g_rec[R_DONE_HOPS] = eh;
        } else {
            uc_inc(g_west, reinterpret_cast<Hdr>(hdr_addr(6)), done, wh);
            g_rec[R_DONE_HOPS] = 0x100u | wh;
        }
#endif
    }
    noc_async_writes_flushed();
    noc_async_atomic_barrier();

    // ---- the collector stays up until every chip reported (and relays a TERM the host sends meanwhile)
    if (g_collector) {
        g_rec[R_STAGE] = ST_DONE_WAIT;
        const uint64_t t0 = get_timestamp();
        uint32_t spins = 0;
        for (;;) {
            invalidate_l1_cache();
            if (static_cast<int32_t>(l1w(g_base + OFF_DONE)[0] - done_target) >= 0) {
                break;
            }
            if (term_set()) {
                if (!g_term_relayed || !g_term_fwd) {
                    if (!g_rec[R_TERM_AT]) {
                        g_rec[R_TERM_AT] = ST_DONE_WAIT;
                    }
                    on_term();
                    if (status == STATUS_OK) {
                        status = STATUS_TERM;
                    }
                }
            }
            if ((++spins & 63) == 0 && get_timestamp() - t0 > bound) {
                g_rec[R_DEAD_TAG] = ST_DONE_WAIT;
                status = STATUS_DEAD;
                break;
            }
        }
        g_rec[R_DONE_SPINS] = spins;
    }

#if CCL_MODE == 0
    fab.close();   // waits for the routers' close acks
#endif
    g_rec[R_STAGE] = ST_CLOSED;
    finish(status);
    g_rec[R_DONE] = DONE_MAGIC;
}
