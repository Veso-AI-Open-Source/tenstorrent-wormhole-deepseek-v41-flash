// mk41 DMK C role: the chip's only tt-fabric endpoint (DESIGN 4.2/4.6, D19; 1x8 ring Z_8).
//
// On Z_8 (8 Wormhole chips in a 1D ring), range_e = 4 and range_w = 3 from ANY chip reaches all 7 peers in <= 4 hops.
// Multi-packet AG_FUSED_ATOMIC (> 4096 B, e.g. 20,480 B AR1/AR2 or 13,760 B TokenRecord) sends mc_write on prefix
// chunks and mc_fused ONLY on the final chunk so remote sem_addr increments by +1 per sender (+7 across 7 peers).
#pragma once
#include <cstdint>
#include "dops.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"

namespace dmk::c_role {

using namespace mk41;
using namespace tt::tt_fabric::linear::experimental;
using Sender = tt::tt_fabric::WorkerToFabricEdmSender;
using Hdr = volatile tt_l1_ptr PACKET_HEADER_TYPE*;

constexpr uint32_t PAYLOAD_MAX = 4096;
constexpr uint32_t N_PRODUCERS = 8;
constexpr uint16_t CCMD_INC_LOCAL = 1;  // also write src -> local (dst_x, dst_y, dst_addr) and inc sem_addr by +1

__attribute__((noinline)) void uc_write(Sender* s, Hdr h, uint32_t src, uint32_t size, uint64_t dst, uint32_t hops) {
    fabric_unicast_noc_unicast_write(s, h, src, size, tt::tt_fabric::NocUnicastCommandHeader{dst},
                                     static_cast<uint8_t>(hops));
}
__attribute__((noinline)) void uc_inc(Sender* s, Hdr h, uint64_t sem, uint32_t inc, uint32_t hops) {
    fabric_unicast_noc_unicast_atomic_inc(s, h, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{sem, inc, true},
                                          static_cast<uint8_t>(hops));
}
__attribute__((noinline)) void mc_inc(Sender* s, Hdr h, uint64_t sem, uint32_t range) {
    fabric_multicast_noc_unicast_atomic_inc(s, h, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{sem, 1, true}, 1,
                                            static_cast<uint8_t>(range));
}
__attribute__((noinline)) void mc_fused(Sender* s, Hdr h, uint32_t src, uint32_t size, uint64_t dst, uint64_t sem,
                                        uint32_t range) {
    fabric_multicast_noc_fused_unicast_with_atomic_inc(
        s, h, src, size, tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, sem, 1, true}, 1,
        static_cast<uint8_t>(range));
}
__attribute__((noinline)) void mc_write(Sender* s, Hdr h, uint32_t src, uint32_t size, uint64_t dst, uint32_t range) {
    fabric_multicast_noc_unicast_write(s, h, src, size, tt::tt_fabric::NocUnicastCommandHeader{dst}, 1,
                                       static_cast<uint8_t>(range));
}

struct Fabric {
    FabricConnectionManager mgr;
    bool up = false;
};

// 8-chip ring barrier across all C cores (proven in idx_c_ag.cpp: prevents closing fabric while neighbor packets fly)
__attribute__((noinline)) inline bool ring_barrier(const DmCtx& c, Fabric& f, uint32_t my_c_xy, uint32_t sem_l1,
                                                   uint32_t target, uint32_t hdr_l1, uint32_t tag) {
    if (!f.up) {
        return true;
    }
    const uint64_t sem = get_noc_addr(my_c_xy & 0xFFu, (my_c_xy >> 8) & 0xFFu, sem_l1);
    auto& east = f.mgr.get_forward_connection();
    auto& west = f.mgr.get_backward_connection();
    Hdr h0 = reinterpret_cast<Hdr>(hdr_l1);
    Hdr h1 = reinterpret_cast<Hdr>(hdr_l1 + 64);
    mc_inc(&east, h0, sem, 4);
    mc_inc(&west, h1, sem, 3);
    noc_semaphore_inc(sem, 1);
    noc_async_writes_flushed();
    return wait_epoch(c, sem_l1, target, tag);
}

__attribute__((noinline)) inline void exec_cmd(DmCtx& c, Fabric& f, const volatile CCmd tt_l1_ptr* cmd, uint32_t hdr_l1) {
    (void)c;
    const uint64_t dst = get_noc_addr(cmd->dst_x, cmd->dst_y, cmd->dst_addr);
    const uint64_t sem = get_noc_addr(cmd->dst_x, cmd->dst_y, cmd->sem_addr);
    const bool local_inc = !f.up || ((cmd->flags & CCMD_INC_LOCAL) != 0u);
    const bool has_local_wr = local_inc && cmd->len && cmd->dst_addr &&
                              !(cmd->dst_addr == cmd->src_addr &&
                                cmd->dst_x == (cell::C_X + cell::VIRT_OFFSET) &&
                                cmd->dst_y == (cell::C_Y + cell::VIRT_OFFSET));
    if (has_local_wr) {
        noc_async_write(cmd->src_addr, dst, cmd->len);
    }
    if (!f.up) {
        if (has_local_wr) {
            noc_async_writes_flushed();
        }
        if (cmd->sem_addr) {
            noc_semaphore_inc(sem, cmd->sem_inc ? cmd->sem_inc : 1);
        }
        return;
    }
    auto& east = f.mgr.get_forward_connection();
    auto& west = f.mgr.get_backward_connection();
    Hdr h0 = reinterpret_cast<Hdr>(hdr_l1);
    Hdr h1 = reinterpret_cast<Hdr>(hdr_l1 + 64);
    switch (static_cast<CCmdOp>(cmd->op)) {
        case CCmdOp::AG_FUSED_ATOMIC: {
            if (cmd->len == 0) {
                if (cmd->sem_addr) {
                    if (cmd->range_e) mc_inc(&east, h0, sem, cmd->range_e);
                    if (cmd->range_w) mc_inc(&west, h1, sem, cmd->range_w);
                }
                break;
            }
            for (uint32_t off = 0; off < cmd->len; off += PAYLOAD_MAX) {
                const uint32_t sz = (cmd->len - off) < PAYLOAD_MAX ? (cmd->len - off) : PAYLOAD_MAX;
                const bool last = (off + sz >= cmd->len);
                if (cmd->range_e) {
                    if (last && cmd->sem_addr) {
                        mc_fused(&east, h0, cmd->src_addr + off, sz, dst + off, sem, cmd->range_e);
                    } else {
                        mc_write(&east, h0, cmd->src_addr + off, sz, dst + off, cmd->range_e);
                    }
                }
                if (cmd->range_w) {
                    if (last && cmd->sem_addr) {
                        mc_fused(&west, h1, cmd->src_addr + off, sz, dst + off, sem, cmd->range_w);
                    } else {
                        mc_write(&west, h1, cmd->src_addr + off, sz, dst + off, cmd->range_w);
                    }
                }
                noc_async_writes_flushed();
            }
            break;
        }
        case CCmdOp::UNICAST_WRITE:
        case CCmdOp::RELAY_RECORD: {
            Sender* s = (cmd->dirs & 1) ? &east : &west;
            const uint32_t hops = (cmd->dirs & 1) ? cmd->range_e : cmd->range_w;
            for (uint32_t off = 0; off < cmd->len; off += PAYLOAD_MAX) {
                const uint32_t sz = (cmd->len - off) < PAYLOAD_MAX ? (cmd->len - off) : PAYLOAD_MAX;
                uc_write(s, h0, cmd->src_addr + off, sz, dst + off, hops);
                noc_async_writes_flushed();
            }
            if (cmd->sem_addr) {
                uc_inc(s, h1, sem, cmd->sem_inc ? cmd->sem_inc : 1, hops);
                noc_async_writes_flushed();
            }
            break;
        }
        case CCmdOp::ATOMIC_INC: {
            Sender* s = (cmd->dirs & 1) ? &east : &west;
            uc_inc(s, h0, sem, cmd->sem_inc ? cmd->sem_inc : 1, (cmd->dirs & 1) ? cmd->range_e : cmd->range_w);
            noc_async_writes_flushed();
            break;
        }
        case CCmdOp::KV_GATHER: {
            for (uint32_t off = 0; off < cmd->len; off += PAYLOAD_MAX) {
                const uint32_t sz = (cmd->len - off) < PAYLOAD_MAX ? (cmd->len - off) : PAYLOAD_MAX;
                if (cmd->range_e) mc_write(&east, h0, cmd->src_addr + off, sz, dst + off, cmd->range_e);
                if (cmd->range_w) mc_write(&west, h1, cmd->src_addr + off, sz, dst + off, cmd->range_w);
                noc_async_writes_flushed();
            }
            break;
        }
        default: break;
    }
    if (local_inc) {
        if (has_local_wr) {
            noc_async_writes_flushed();
        }
        if (cmd->sem_addr) {
            noc_semaphore_inc(sem, cmd->sem_inc ? cmd->sem_inc : 1);
        }
    }
}

__attribute__((noinline)) inline uint32_t drain_ring(DmCtx& c, Fabric& f, volatile uint32_t tt_l1_ptr* rd) {
    const volatile uint32_t tt_l1_ptr* wr = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(c.arena + mk41::c::OFF_cmd_wr);
    uint32_t done = 0;
    invalidate_l1_cache();
    for (uint32_t p = 0; p < N_PRODUCERS; ++p) {
        while (static_cast<int32_t>(wr[p] - rd[p]) > 0) {
            const uint32_t slot = (p * 8 + (rd[p] & 7));
            exec_cmd(c, f, reinterpret_cast<const volatile CCmd tt_l1_ptr*>(c.arena + mk41::c::OFF_cmd_ring + slot * 32),
                     c.arena + mk41::c::OFF_pkt_hdr);
            rd[p] = rd[p] + 1;
            ++done;
        }
    }
    noc_async_writes_flushed();
    return done;
}

}  // namespace dmk::c_role
