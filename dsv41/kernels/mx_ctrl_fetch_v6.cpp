// MX 6-token multi-group ctrl fetch: copies one 1024 B (256 uint32) DRAM page from bank 0 into
// every MX worker core's persistent L1 ctrl_v6 block inside the captured verify layer trace.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0);
    const uint32_t dst = get_arg_val<uint32_t>(1);
    const uint32_t nbytes = get_arg_val<uint32_t>(2);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, src), dst, nbytes);
    noc_async_read_barrier();
}
