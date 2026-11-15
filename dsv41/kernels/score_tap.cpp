// Router scores to host memory over PCIe, one socket page per layer, inside the decode trace.
// BRISC on NOC0, as PCIe socket writes require. Flow follows mk/kernels/paging/io_relay.cpp, gated on silicon by k15.
// Args: scores tensor address, socket config address, tiles in row 0 of the fp32 scores tensor.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"

namespace {
inline void pcie_write_page(uint32_t enc, uint32_t src_l1, uint64_t dst, uint32_t size) {
    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
    }
    noc_write_init_state<write_cmd_buf>(noc_index, NOC_UNICAST_WRITE_VC);
    noc_wwrite_with_state<noc_mode, write_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT, true, false>(
        noc_index, src_l1, enc, dst, size, 1);
}
}  // namespace

void kernel_main() {
    constexpr auto sc_args = TensorAccessorArgs<0>();
    const auto sc = TensorAccessor(sc_args, get_arg_val<uint32_t>(0));
    const uint32_t cfg = get_arg_val<uint32_t>(1);
    const uint32_t n = get_arg_val<uint32_t>(2);
    const uint32_t stage = get_write_ptr(0);
#if defined(MULTI_ROWS)
    const uint32_t s_rows     = get_arg_val<uint32_t>(3);
    const uint32_t pred_addr  = get_arg_val<uint32_t>(4);
    const uint32_t pred_layer = get_arg_val<uint32_t>(5);
    const uint32_t page_rows  = get_arg_val<uint32_t>(6);
    for (uint32_t r = 0; r < s_rows; ++r) {
        const uint32_t dst_row = stage + r * (n * 128);
        const uint32_t roff = r * 64;
        for (uint32_t t = 0; t < n; ++t) {
            noc_async_read(sc.get_noc_addr(t, roff), dst_row + t * 128, 64);
            noc_async_read(sc.get_noc_addr(t, 1024 + roff), dst_row + t * 128 + 64, 64);
        }
    }
    if (page_rows >= 16u && pred_layer > 0u && pred_addr != 0u) {
        const auto pr = TensorAccessor(sc_args, pred_addr);
        const uint32_t pred_base = stage + 8u * (n * 128u);
        for (uint32_t r = 0; r < s_rows; ++r) {
            const uint32_t dst_row = pred_base + r * (n * 128);
            const uint32_t roff = r * 64;
            for (uint32_t t = 0; t < n; ++t) {
                noc_async_read(pr.get_noc_addr(t, roff), dst_row + t * 128, 64);
                noc_async_read(pr.get_noc_addr(t, 1024 + roff), dst_row + t * 128 + 64, 64);
            }
        }
    }
    noc_async_read_barrier();
    if (page_rows >= 16u) {
        volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage + 15u * (n * 128u));
        meta[0] = pred_layer;
    }

    const uint32_t page = page_rows * n * 128u;
#else
    for (uint32_t t = 0; t < n; ++t) {
        noc_async_read(sc.get_noc_addr(t, 0), stage + t * 128, 64);
        noc_async_read(sc.get_noc_addr(t, 1024), stage + t * 128 + 64, 64);
    }
    noc_async_read_barrier();

    const uint32_t page = n * 128;
#endif
    SocketSenderInterface d2h = create_sender_socket_interface(cfg);
    set_sender_socket_page_size(d2h, page);
    const uint32_t enc = d2h.d2h.pcie_xy_enc;
    const uint64_t fifo_base = (static_cast<uint64_t>(d2h.d2h.data_addr_hi) << 32) | d2h.downstream_fifo_addr;
    volatile tt_l1_ptr uint32_t* acked = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d2h.bytes_acked_base_addr);
    const uint64_t t0 = get_timestamp();
    while (d2h.downstream_fifo_total_size - (d2h.bytes_sent - *acked) < page && get_timestamp() - t0 < 2000000000ull) {
        invalidate_l1_cache();
    }
    for (uint32_t off = 0; off < page; off += 8192) {      // NoC bursts of at most 8 KB (pages > 8 KB: K-split rows)
        const uint32_t len = page - off < 8192 ? page - off : 8192;
        pcie_write_page(enc, stage + off, fifo_base + d2h.write_ptr + off, len);
    }
    noc_async_writes_flushed();
    socket_push_pages(d2h, 1);
    socket_notify_receiver(d2h);
    update_socket_config(d2h);
    noc_async_write_barrier();
    noc_async_write_clear_pcie_state(noc_index, write_cmd_buf);
}
