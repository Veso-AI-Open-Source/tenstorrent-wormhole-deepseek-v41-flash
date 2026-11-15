// k01 census: every vendored deepseek_v3_b1 piece (mk/kernels/vendor/b1) builds for WH on every RISC.
// Verbatim: kernel_op_api.hpp, persistent_loop.hpp, termination.hpp (DM), dataflow_utils.hpp (DM).
// Adapted: kernel_utils.hpp (32-entry CB reconfig table, single-writer epoch words instead of __atomic, W7).
// Each piece is INSTANTIATED (not just included) so its code reaches the binary. RT args: [0] scratch L1 base.
#include <cstdint>
#include "../vendor/b1/kernel_op_api.hpp"
#include "../vendor/b1/persistent_loop.hpp"
#include "../vendor/b1/kernel_utils.hpp"
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "../vendor/b1/termination.hpp"
#include "../vendor/b1/dataflow_utils.hpp"
#endif

void kernel_main() {
    const uint32_t base = get_arg_val<uint32_t>(0);
    volatile uint32_t tt_l1_ptr* term = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(base);
    deepseek_b1_ops::PersistentLoop<true> ploop(base);
    deepseek_b1_ops::PersistentLoop<false> loop(base, get_arg_val<uint32_t>(1));
    uint32_t it = 0;
    while (loop.next()) {
        ++it;
        unified_kernels::reconfig_cb_interfaces(reinterpret_cast<uint32_t tt_l1_ptr*>(base + 1024),
                                                reinterpret_cast<volatile uint32_t tt_l1_ptr*>(base + 64), it);
        if (get_arg_val<uint32_t>(2) && !ploop.next()) {
            break;
        }
    }
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
    if (get_arg_val<uint32_t>(3)) {   // never taken in the census launch: instantiates the remaining pieces
        deepseek_b1_ops::cb_wait_for_pages_with_termination(0, 1, term);
        unified_kernels::noc_async_read_preprogram_all_state(get_noc_addr(1, 1, base), base + 2048, 64);
        unified_kernels::noc_async_read_issue_txn();
        unified_kernels::noc_async_write_preprogram_all_state<false>(base + 2048, get_noc_addr(1, 1, base), 64);
        unified_kernels::noc_async_write_issue_txn<false>();
        unified_kernels::noc_async_atomic_inc_preprogram_all_state<false>(get_noc_addr(1, 1, base), 1);
        unified_kernels::noc_async_atomic_inc_issue_txn<false>();
        unified_kernels::setup_sharded_buffer(0, 1);
    }
#endif
    term[4] = it;
    term[5] = 0x56423141u;   // 'VB1A'
}
