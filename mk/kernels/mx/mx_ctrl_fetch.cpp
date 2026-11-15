// MX ctrl fetch (MK_MX_CTRL=1, dsv41/tt/mx_moe.py): one 64 B DRAM page (6 slot addresses, then 6 routing-weight bits, written
// by the host before the layer's replay) -> the persistent L1 ctrl block that mx_expert.cpp (MX_TRACED) reads through
// RT_MX_ADDR. Runs on every MX worker core as its own program just before the expert program in the same trace, so the
// host writes one small DRAM page per layer instead of a 54-core L1-sharded tensor (about 0.9 ms of host time per layer).
// Args: DRAM address of the page (an interleaved buffer: page 0 is in bank 0), L1 address of the ctrl block.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0);
    const uint32_t dst = get_arg_val<uint32_t>(1);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, src), dst, 64);
    noc_async_read_barrier();
}
