// SPDX-License-Identifier: Apache-2.0
// mk41 k14 IO-core RECORD RELAY (Wormhole b0, tt-metal v0.81; stage k14_paging_sim). BRISC (RISCV_0) on NOC0 (T030:
// socket PCIe writes must use NOC0). DESIGN 3.6 I5 / 4.8: one D2HSocket has exactly one sender, the IO core; the S core
// posts its records into this core's L1 ring (k14_layout.hpp) and the IO core forwards them, in order, one 128 B socket
// page each (ttsim: MockD2H, pages looped back into this core's L1, T011/T023; cards: ttnn.D2HSocket on the IO chip).
//   loop: WR line {wr, ~wr} (S-written) ahead of rd -> copy ring[rd & (n-1)] to the stage (the slot may be reused
//   once the RD line says so) -> wait D2H FIFO space (ctrl[C_D2H_BLOCKED] = record kind while full; bounded by the
//   deadman) -> page out -> RD line {rd, ~rd, forwarded, 0} into the S core's iord (its ring credit).
//   exit: STOP word in ctrl[C_STOP] once the ring is drained (the S core writes it after STOPPED was forwarded; the
//   host as a backstop) or the deadman (no new record for `deadman` cycles); then a bounded wait for the host to drain
//   the FIFO, ctrl[C_STATE] = STATE_DONE.
// CBs: none. Semaphores: none. RUNTIME ARGS: [0] ctrl block [1] cfg block (k14_layout.hpp CF_I_*).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"
#include "../paging_proto.hpp"
#include "k14_layout.hpp"

using namespace mkp;
using namespace k14;

typedef volatile tt_l1_ptr uint32_t* vp32;

namespace {
// One page L1 -> "PCIe" (q02_pager_s.cpp pcie_write_page: wait for the command buffer before noc_write_init_state).
inline void pcie_write_page(uint32_t enc, uint32_t src_l1, uint64_t dst, uint32_t size) {
    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
    }
    noc_write_init_state<write_cmd_buf>(noc_index, NOC_UNICAST_WRITE_VC);
    noc_wwrite_with_state<noc_mode, write_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT, true, false>(
        noc_index, src_l1, enc, dst, size, 1);
}
}  // namespace

void kernel_main() {
    vp32 ctrl = reinterpret_cast<vp32>(get_arg_val<uint32_t>(0));
    vp32 f = reinterpret_cast<vp32>(get_arg_val<uint32_t>(1));
    ctrl[C_STATE] = STATE_BOOT;
    for (uint32_t i = C_REASON; i < 40; i++) {
        ctrl[i] = 0;
    }
    ctrl[IC_ROLE] = f[CF_ROLE];
    if (f[CF_MAGIC] != CFG_MAGIC || f[CF_ROLE] != ROLE_IO) {
        ctrl[C_STATE] = STATE_DONE;
        return;
    }
    const uint32_t ring_n = f[CF_I_RING_N];
    vp32 ring = reinterpret_cast<vp32>(f[CF_I_A_RING]);
    vp32 reqctl = reinterpret_cast<vp32>(f[CF_I_A_REQCTL]);
    const uint32_t stage_l1 = f[CF_I_A_STAGE];
    vp32 stage = reinterpret_cast<vp32>(stage_l1);
    const uint32_t line_l1 = f[CF_I_A_LINE];
    vp32 line = reinterpret_cast<vp32>(line_l1);
    const uint32_t sxy = f[CF_I_SXY];
    const uint64_t s_iord = get_noc_addr(sxy >> 16, sxy & 0xFFFFu, f[CF_I_S_IORD]);
    const uint64_t deadman = (static_cast<uint64_t>(f[CF_DEADMAN_HI]) << 32) | f[CF_DEADMAN_LO];

    SocketSenderInterface d2h = create_sender_socket_interface(f[CF_I_A_D2H]);
    set_sender_socket_page_size(d2h, REC_BYTES);
    const uint32_t enc = d2h.d2h.pcie_xy_enc;
    const uint64_t fifo_base = (static_cast<uint64_t>(d2h.d2h.data_addr_hi) << 32) | d2h.downstream_fifo_addr;
    volatile tt_l1_ptr uint32_t* acked = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d2h.bytes_acked_base_addr);

    uint32_t rd = 0, fwd = 0, reason = 0, idle = 0, d2h_waits = 0;
    ctrl[C_STATE] = STATE_RUN;
    uint64_t t_last = get_timestamp();
    while (true) {
        const uint32_t wr = reqctl[0];
        if (reqctl[1] == ~wr && wr != rd) {
            vp32 src = ring + (rd & (ring_n - 1u)) * REC_WORDS;
            for (uint32_t i = 0; i < REC_WORDS; i++) {
                stage[i] = src[i];
            }
            const uint64_t tw = get_timestamp();
            uint32_t it = 0;
            bool waited = false, dead = false;
            while (d2h.downstream_fifo_total_size - (d2h.bytes_sent - *acked) < REC_BYTES) {
                if (!waited) {
                    waited = true;
                    ctrl[C_D2H_BLOCKED] = stage[1];
                }
                if (((++it) & 63u) == 0 && get_timestamp() - tw > deadman) {
                    dead = true;
                    break;
                }
            }
            if (waited) {
                ctrl[C_D2H_BLOCKED] = 0;
                d2h_waits++;
                ctrl[IC_D2H_WAITS] = d2h_waits;
            }
            if (dead) {
                reason = X_DEADMAN;
                break;
            }
            pcie_write_page(enc, stage_l1, fifo_base + d2h.write_ptr, REC_BYTES);
            noc_async_writes_flushed();
            socket_push_pages(d2h, 1);
            socket_notify_receiver(d2h);  // bytes_sent: same NoC, VC and target as the data -> ordered behind it
            rd++;
            fwd++;
            line[0] = rd;
            line[1] = ~rd;
            line[2] = fwd;
            line[3] = 0;
            noc_async_write(line_l1, s_iord, 16);
            noc_async_writes_flushed();
            ctrl[IC_FWD] = fwd;
            t_last = get_timestamp();
            continue;
        }
        idle++;
        if ((idle & 63u) == 0) {
            if (ctrl[C_STOP] == STOP_MAGIC && reqctl[0] == rd) {
                reason = X_STOP_DOORBELL;
                break;
            }
            if (get_timestamp() - t_last > deadman) {
                reason = X_DEADMAN;
                break;
            }
        }
    }
    ctrl[IC_IDLE_POLLS] = idle;
    const uint64_t t1 = get_timestamp();  // let the host drain the FIFO (bounded)
    while (*acked != d2h.bytes_sent && get_timestamp() - t1 <= deadman) {
    }
    update_socket_config(d2h);
    noc_async_write_barrier();
    noc_async_write_clear_pcie_state(noc_index, write_cmd_buf);
    ctrl[C_REASON] = reason;
    ctrl[C_STATE] = STATE_DONE;
}
