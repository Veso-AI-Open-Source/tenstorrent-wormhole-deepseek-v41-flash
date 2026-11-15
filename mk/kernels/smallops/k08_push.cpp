// mk41 k08 small ops: mark L1-resident input CBs as FULL (NCRISC). Stage k08_smallops_sim.
// Every input CB of the k08 test programs is globally allocated on an L1 HEIGHT_SHARDED tensor of the single core
// (ttnn.cb_descriptor_from_sharded_tensor), so the data is in place: only the tiles_received counters are bumped.
// Generalises mk/probes/kernels/q04_cb_push.cpp to up to 6 CBs. No NoC traffic, no runtime args.
// CT args: [n (0..6), cb_0, tiles_0, cb_1, tiles_1, ...]
#include "api/dataflow/dataflow_api.h"

template <uint32_t I>
FORCE_INLINE void push_one() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    if constexpr (I < n) {
        constexpr uint32_t cb = get_compile_time_arg_val((I < n) ? (1 + 2 * I) : 0);
        constexpr uint32_t nt = get_compile_time_arg_val((I < n) ? (2 + 2 * I) : 0);
        cb_reserve_back(cb, nt);
        cb_push_back(cb, nt);
    }
}

void kernel_main() {
    push_one<0>();
    push_one<1>();
    push_one<2>();
    push_one<3>();
    push_one<4>();
    push_one<5>();
}
