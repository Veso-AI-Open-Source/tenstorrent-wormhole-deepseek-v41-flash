// mk41 k08 small ops: DRAM streamer for the residue-spread matvec (NCRISC). Stage k08_smallops_sim.
// Lifted unchanged in behaviour from mk/probes/kernels/c01b_dram_reader.cpp (c01b, GREEN): streams the two
// DRAM-interleaved operands of K08_OP 9 into CB0 / CB1 in the order the compute kernel consumes them:
//   for n-block of BCT tiles: for kt: CB0 <- in0 tile kt (page kt), CB1 <- in1 tiles (kt, n0 .. n0+BCT-1)
// in0 is re-read once per n-block. CT args: 0 Kt, 1 Nt, 2 BCT, then TensorAccessorArgs(in0), TensorAccessorArgs(in1).
// RT args: 0 in0 DRAM base address, 1 in1 DRAM base address.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in0 = 0, cb_in1 = 1;
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t BCT = get_compile_time_arg_val(2);
    constexpr auto a0 = TensorAccessorArgs<3>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    const uint32_t addr0 = get_arg_val<uint32_t>(0);
    const uint32_t addr1 = get_arg_val<uint32_t>(1);
    const auto s0 = TensorAccessor(a0, addr0);
    const auto s1 = TensorAccessor(a1, addr1);
    const uint32_t pg1 = get_tile_size(cb_in1);
    for (uint32_t n0 = 0; n0 < Nt; n0 += BCT) {
        for (uint32_t kt = 0; kt < Kt; ++kt) {
            cb_reserve_back(cb_in0, 1);
            cb_reserve_back(cb_in1, BCT);
            noc_async_read_page(kt, s0, get_write_ptr(cb_in0));
            const uint32_t w1 = get_write_ptr(cb_in1);
            for (uint32_t j = 0; j < BCT; ++j) {
                noc_async_read_page(kt * Nt + n0 + j, s1, w1 + j * pg1);
            }
            noc_async_read_barrier();
            cb_push_back(cb_in0, 1);
            cb_push_back(cb_in1, BCT);
        }
    }
}
