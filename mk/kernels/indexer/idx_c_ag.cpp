// mk41 decode indexer (stage k13_indexer_cards): C-core (0,6) in-kernel 1x8 ring all-gather endpoint for top-512
// local lists (and L20 candidate block lists). Runs ONLY on C core (single_fabric_endpoint == 1).
#pragma GCC optimize("Os")
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "idx_common.hpp"

using namespace idx;
using namespace tt::tt_fabric::linear::experimental;
using Sender = tt::tt_fabric::WorkerToFabricEdmSender;
using Hdr = volatile tt_l1_ptr PACKET_HEADER_TYPE*;

namespace {
constexpr uint32_t PKT_HDR_SLOT = 64u;
static_assert(sizeof(PACKET_HEADER_TYPE) <= PKT_HDR_SLOT, "packet header slot too small");

inline uint64_t xy_noc(uint32_t xy, uint32_t addr) { return get_noc_addr(xy & 0xFFFFu, xy >> 16, addr); }
inline Hdr pkt_hdr(uint32_t arena, uint32_t slot) {
    return reinterpret_cast<Hdr>(arena + OFF_QEXP_BUILD + slot * PKT_HDR_SLOT);
}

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

__attribute__((noinline)) bool wait_cnt(volatile tt_l1_ptr uint32_t* sync, uint32_t w, uint32_t target,
                                        uint32_t deadman, uint32_t tag) {
    volatile tt_l1_ptr uint32_t* p = sync + w;
    const uint64_t t0 = get_timestamp();
    uint32_t spins = 0;
    while (static_cast<int32_t>(p[0] - target) < 0) {
        invalidate_l1_cache();
        if ((++spins & 63u) == 0u && get_timestamp() - t0 > deadman) {
            if ((sync[W_DIAG] >> 16) != 0xDEADu) {
                sync[W_DIAG + 1] = w;
                sync[W_DIAG + 2] = target;
                sync[W_DIAG + 3] = p[0];
                sync[W_DIAG] = 0xDEAD0000u | tag;
            }
            return false;
        }
    }
    return true;
}
}  // namespace

void kernel_main() {
    const uint32_t arena = get_arg_val<uint32_t>(0);
    const uint32_t chip = get_arg_val<uint32_t>(1);
    const uint32_t score_epoch = get_arg_val<uint32_t>(2);
    const uint32_t deadman = get_arg_val<uint32_t>(3);
    const uint32_t c_xy = get_arg_val<uint32_t>(4);
    const uint32_t q_xy = get_arg_val<uint32_t>(5);
    const uint32_t s_xy = get_arg_val<uint32_t>(6);
    const uint32_t is_cand_src = get_arg_val<uint32_t>(7);

    volatile tt_l1_ptr uint32_t* sync = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arena + OFF_SYNC);
    sync[W_STAMP + 0] = static_cast<uint32_t>(get_timestamp());

    size_t ai = 8;
    auto fab = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(ai);
    fab.open_finish();
    if (!fab.has_forward_connection() || !fab.has_backward_connection()) {
        sync[W_DIAG] = 0xDEAD0049u;
        fab.close();
        return;
    }
    Sender* east = &fab.get_forward_connection();
    Sender* west = &fab.get_backward_connection();

    // 1. All-to-all READY barrier across the 8 chips before starting Q/W/S
    const uint64_t rdy_noc = xy_noc(c_xy, arena + OFF_SYNC + 4u * W_C_READY);
    noc_semaphore_inc(rdy_noc, 1u);
    mc_inc(east, pkt_hdr(arena, 0u), rdy_noc, 4u);
    mc_inc(west, pkt_hdr(arena, 1u), rdy_noc, 3u);
    noc_async_writes_flushed();
    noc_async_atomic_barrier();
    wait_cnt(sync, W_C_READY, score_epoch * 8u, deadman, 0x40u);

    // 2. Release local Q and S cores in lockstep
    sync[W_STAMP + 1] = static_cast<uint32_t>(get_timestamp());
    noc_semaphore_inc(xy_noc(q_xy, arena + OFF_SYNC + 4u * W_C_GO), 1u);
    noc_semaphore_inc(xy_noc(s_xy, arena + OFF_SYNC + 4u * W_C_GO), 1u);
    noc_async_atomic_barrier();

    // 3. Wait for local active W core to stage local top-k (and candidate blocks) into C L1
    wait_cnt(sync, W_C_SEM_W, score_epoch, deadman, 0x41u);
    sync[W_STAMP + 2] = static_cast<uint32_t>(get_timestamp());

    // 4. One-shot 1D ring multicast (east range 4, west range 3) into remote S cores' slot[chip]
    const uint64_t dst_sel = xy_noc(s_xy, arena + OFF_S_LISTS + chip * SZ_LOCAL_TOPK);
    const uint64_t sem_ag = xy_noc(s_xy, arena + OFF_SYNC + 4u * W_AG_CNT);
    mc_fused(east, pkt_hdr(arena, 2u), arena + OFF_LOCAL_TOPK, SZ_LOCAL_TOPK, dst_sel, sem_ag, 1u, 4u);
    mc_fused(west, pkt_hdr(arena, 3u), arena + OFF_LOCAL_TOPK, SZ_LOCAL_TOPK, dst_sel, sem_ag, 1u, 3u);
    if (is_cand_src != 0u) {
        const uint64_t dst_blk = xy_noc(s_xy, arena + OFF_S_BLISTS + chip * SZ_LOCAL_BLOCKS);
        mc_fused(east, pkt_hdr(arena, 4u), arena + OFF_LOCAL_BLOCKS, SZ_LOCAL_BLOCKS, dst_blk, sem_ag, 1u, 4u);
        mc_fused(west, pkt_hdr(arena, 5u), arena + OFF_LOCAL_BLOCKS, SZ_LOCAL_BLOCKS, dst_blk, sem_ag, 1u, 3u);
    }
    noc_async_writes_flushed();
    noc_async_atomic_barrier();

    // 5. Wait for local S core to finish merging all 8 lists
    wait_cnt(sync, W_C_LOCAL_DONE, score_epoch, deadman, 0x42u);
    sync[W_STAMP + 3] = static_cast<uint32_t>(get_timestamp());

    // 6. All-to-all DONE barrier across the 8 chips before closing fabric connections
    const uint64_t done_noc = xy_noc(c_xy, arena + OFF_SYNC + 4u * W_C_DONE);
    noc_semaphore_inc(done_noc, 1u);
    mc_inc(east, pkt_hdr(arena, 6u), done_noc, 4u);
    mc_inc(west, pkt_hdr(arena, 7u), done_noc, 3u);
    noc_async_writes_flushed();
    noc_async_atomic_barrier();
    wait_cnt(sync, W_C_DONE, score_epoch * 8u, deadman, 0x43u);

    fab.close();
    sync[W_STAMP + 4] = static_cast<uint32_t>(get_timestamp());
    sync[W_DONE_BR] = sync[W_DONE_BR] + 1u;
}
