// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// VENDORED for mk41 (stage k01_census_sim) from tt-metal v0.81 (e5b49d7b)
//   models/demos/deepseek_v3_b1/unified_kernels/kernel_utils.hpp  (verbatim copy: kernel_utils_upstream.hpp)
// WORMHOLE ADAPTATION (DESIGN 4.7, up.md W7, UPSTREAM_B1.md 8/10.3):
//   * NO RISC-V AMO on WH: -mcpu=tt-wh is rv32im (no 'A'); __atomic_fetch_add/sub become libcalls
//     (__atomic_fetch_add_4) that the WH libgcc does not provide (wh-ilp32/libgcc.a atomic.o is empty), so the
//     upstream semaphore_inc/dec, sem_atomic_load/inc/dec and sync_riscs_enter/exit do not link on WH.
//     Replaced by SINGLE-WRITER EPOCH WORDS: every word has exactly one writer RISC; readers spin with a
//     wrap-safe compare. No read-modify-write of a shared word anywhere.
//   * 32 circular buffers (WH NUM_CIRCULAR_BUFFERS, TRISC local memory holds cb_interface[32] = 1 KiB): the CB
//     reconfig table is the c04 formats.CbCfgTable (576 B): entries[32] x {addr, size, num_pages, page_size} (B),
//     data_format[32], local_mask (word 136), remote_mask, sync_word, table_epoch, pad.  No upper 32-CB half.
//   * The reconfig barrier lives in a per-core SYNC BLOCK (5 u32, caller-supplied L1 address, e.g. the role's
//     'counters' region):  [0] BR enter  [1] TR0 enter  [2] TR1 enter  [3] TR2 enter  [4] NC release.
//     Each RISC keeps its own free-running epoch (one local u32); every RISC of the core calls reconfig the same
//     number of times, so the epochs agree without communication.
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#endif
#if defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#endif

// Firmware-set logical coordinates (defined in brisc.cc, ncrisc.cc, trisc.cc)
extern uint8_t my_logical_x_;
extern uint8_t my_logical_y_;

namespace unified_kernels {

// ============================================================================
// Grid coordinate utilities (verbatim)
// ============================================================================
template <bool RowMajor>
uint32_t linear_id_in_grid(uint32_t grid_start_x, uint32_t grid_start_y, uint32_t grid_end_x, uint32_t grid_end_y) {
    uint32_t rel_x = my_logical_x_ - grid_start_x;
    uint32_t rel_y = my_logical_y_ - grid_start_y;
    if constexpr (RowMajor) {
        uint32_t grid_width = grid_end_x - grid_start_x + 1;
        return rel_y * grid_width + rel_x;
    } else {
        uint32_t grid_height = grid_end_y - grid_start_y + 1;
        return rel_x * grid_height + rel_y;
    }
}

// ============================================================================
// Sharded persistent buffer setup (verbatim)
// ============================================================================
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
FORCE_INLINE void setup_sharded_buffer(uint32_t cb_id, uint32_t num_tiles) {
    cb_reserve_back(cb_id, num_tiles);
    cb_push_back(cb_id, num_tiles);
}
#endif

// ============================================================================
// Single-writer epoch words (replace upstream __atomic semaphores, W7)
// ============================================================================
FORCE_INLINE void epoch_store(volatile uint32_t tt_l1_ptr* word, uint32_t epoch) { word[0] = epoch; }

// wrap-safe "word has reached epoch" (free-running u32, never reset inside the token loop: DESIGN 4.7)
FORCE_INLINE bool epoch_reached(volatile uint32_t tt_l1_ptr* word, uint32_t epoch) {
    return static_cast<int32_t>(word[0] - epoch) >= 0;
}

FORCE_INLINE void epoch_wait(volatile uint32_t tt_l1_ptr* word, uint32_t epoch) {
    while (!epoch_reached(word, epoch)) {
        invalidate_l1_cache();
    }
}

// sync-block word index of the calling RISC (enter words) and the NC release word
constexpr uint32_t SYNC_BR = 0, SYNC_TR0 = 1, SYNC_TR1 = 2, SYNC_TR2 = 3, SYNC_NC = 4, SYNC_WORDS = 5;

// Two-phase cross-RISC barrier around a CB reconfig, epoch-word form of upstream sync_riscs_enter/exit.
// Participants (BR, TR0, TR2 and, if sync_math_risc, TR1) publish 'epoch' in their own enter word; NC waits until
// all enter words reached it, does its work, publishes 'epoch' in the release word; participants wait for it.
template <bool sync_math_risc = false, bool sync_tensix = true>
FORCE_INLINE void sync_riscs_enter(volatile uint32_t tt_l1_ptr* sync, uint32_t epoch) {
#if defined(COMPILE_FOR_BRISC)
    epoch_store(&sync[SYNC_BR], epoch);
#elif defined(COMPILE_FOR_TRISC)
#if defined(UCK_CHLKC_MATH)
    if constexpr (sync_math_risc)
#endif
    {
        if constexpr (sync_tensix) {
            tensix_sync();
        }
#if defined(UCK_CHLKC_UNPACK)
        epoch_store(&sync[SYNC_TR0], epoch);
#elif defined(UCK_CHLKC_MATH)
        epoch_store(&sync[SYNC_TR1], epoch);
#else
        epoch_store(&sync[SYNC_TR2], epoch);
#endif
    }
#elif defined(COMPILE_FOR_NCRISC)
    epoch_wait(&sync[SYNC_BR], epoch);
    epoch_wait(&sync[SYNC_TR0], epoch);
    epoch_wait(&sync[SYNC_TR2], epoch);
    if constexpr (sync_math_risc) {
        epoch_wait(&sync[SYNC_TR1], epoch);
    }
#endif
}

template <bool sync_math_risc = false>
FORCE_INLINE void sync_riscs_exit(volatile uint32_t tt_l1_ptr* sync, uint32_t epoch) {
#if defined(COMPILE_FOR_NCRISC)
    epoch_store(&sync[SYNC_NC], epoch);
#elif defined(COMPILE_FOR_BRISC)
    epoch_wait(&sync[SYNC_NC], epoch);
#elif defined(COMPILE_FOR_TRISC)
#if defined(UCK_CHLKC_MATH)
    if constexpr (sync_math_risc)
#endif
    {
        epoch_wait(&sync[SYNC_NC], epoch);
    }
#endif
}

// ============================================================================
// CB read and write pointer override utilities (TRISC only, verbatim)
// ============================================================================
#if defined(COMPILE_FOR_TRISC) && !defined(UCK_CHLKC_MATH)
FORCE_INLINE uint32_t get_cb_rd_ptr(uint32_t cb_id) { return get_local_cb_interface(cb_id).fifo_rd_ptr << cb_addr_shift; }
FORCE_INLINE uint32_t get_cb_buf_addr(uint32_t cb_id) {
    auto& cb = get_local_cb_interface(cb_id);
    return (cb.fifo_limit - cb.fifo_size) << cb_addr_shift;
}
FORCE_INLINE uint32_t get_cb_page_size(uint32_t cb_id) {
    return get_local_cb_interface(cb_id).fifo_page_size << cb_addr_shift;
}
FORCE_INLINE void override_cb_rd_ptr(uint32_t cb_id, uint32_t byte_address) {
    get_local_cb_interface(cb_id).fifo_rd_ptr = byte_address >> cb_addr_shift;
}
FORCE_INLINE void override_cb_wr_ptr(uint32_t cb_id, uint32_t byte_address) {
    get_local_cb_interface(cb_id).fifo_wr_ptr = byte_address >> cb_addr_shift;
    get_local_cb_interface(cb_id).fifo_wr_tile_ptr = 0;
}
#endif

// ============================================================================
// CB reconfig from a c04 CbCfgTable in L1 (32-entry WH variant of upstream reconfig_cb_interfaces)
// ============================================================================
constexpr uint32_t CBCFG_WORDS_PER_ENTRY = 4;
constexpr uint32_t CBCFG_LOCAL_MASK_WORD = 136;  // offsetof(CbCfgTable, local_mask) / 4 (mk41_plan.h)

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC) || defined(UCK_CHLKC_UNPACK) || defined(UCK_CHLKC_PACK)
template <bool do_read, bool do_write, bool do_write_tile_ptr, bool do_reset_stream_regs>
FORCE_INLINE void reconfig_cbs_for_mask(uint32_t tt_l1_ptr* cb_config, uint32_t mask) {
    uint32_t cb = 0;
    while (mask) {
        if (mask & 1) {
            const uint32_t base = cb * CBCFG_WORDS_PER_ENTRY;
            const uint32_t fifo_addr = cb_config[base + 0] >> cb_addr_shift;
            const uint32_t fifo_size = cb_config[base + 1] >> cb_addr_shift;
            const uint32_t fifo_num_pages = cb_config[base + 2];
            const uint32_t fifo_page_size = cb_config[base + 3] >> cb_addr_shift;
            LocalCBInterface& iface = get_local_cb_interface(cb);
            if constexpr (do_read) {
                iface.fifo_rd_ptr = fifo_addr;
            }
            if constexpr (do_write) {
                iface.fifo_wr_ptr = fifo_addr;
                iface.fifo_num_pages = fifo_num_pages;
            }
            if constexpr (do_write_tile_ptr) {
                iface.fifo_wr_tile_ptr = 0;
            }
            iface.fifo_size = fifo_size;
            iface.fifo_limit = fifo_addr + fifo_size;
            iface.fifo_page_size = fifo_page_size;
            iface.tiles_acked_received_init = 0;
            if constexpr (do_reset_stream_regs) {
                *get_cb_tiles_received_ptr(cb) = 0;
                *get_cb_tiles_acked_ptr(cb) = 0;
            }
        }
        mask >>= 1;
        cb++;
    }
}
#endif

// Every RISC of the core calls this with the same table at the same point of its program; 'epoch' is that RISC's
// free-running reconfig count (the same sequence on all RISCs). MATH (TRISC1) has no CB interfaces: no-op.
FORCE_INLINE void reconfig_cb_interfaces(uint32_t tt_l1_ptr* cb_config, volatile uint32_t tt_l1_ptr* sync,
                                         uint32_t epoch) {
#if defined(COMPILE_FOR_NCRISC) or defined(COMPILE_FOR_BRISC) or defined(UCK_CHLKC_UNPACK) or defined(UCK_CHLKC_PACK)
#if defined(COMPILE_FOR_NCRISC)
    constexpr bool do_read = true, do_write = true, do_write_tile_ptr = false, do_reset_stream_regs = true;
#elif defined(COMPILE_FOR_BRISC)
    constexpr bool do_read = true, do_write = true, do_write_tile_ptr = false, do_reset_stream_regs = false;
#elif defined(UCK_CHLKC_UNPACK)
    constexpr bool do_read = true, do_write = false, do_write_tile_ptr = false, do_reset_stream_regs = false;
#elif defined(UCK_CHLKC_PACK)
    constexpr bool do_read = false, do_write = true, do_write_tile_ptr = true, do_reset_stream_regs = false;
#endif
    // Same order as upstream: participants announce (enter) and rebuild their own interfaces; NC waits for all of
    // them before it rebuilds and resets the stream registers; nobody leaves (exit) before NC released.
    sync_riscs_enter<false>(sync, epoch);
    reconfig_cbs_for_mask<do_read, do_write, do_write_tile_ptr, do_reset_stream_regs>(
        cb_config, cb_config[CBCFG_LOCAL_MASK_WORD]);
    sync_riscs_exit<false>(sync, epoch);
#endif
}

}  // namespace unified_kernels
