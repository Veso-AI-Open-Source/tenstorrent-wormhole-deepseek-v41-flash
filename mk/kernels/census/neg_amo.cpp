// k01 census NEGATIVE CONTROL (must NOT build for WH): the UPSTREAM B1 kernel_utils.hpp semaphore helpers use
// __atomic_fetch_add / __atomic_load_n; -mcpu=tt-wh (rv32im, no 'A') turns the RMW into a libcall that the WH libgcc
// does not provide, so the link must fail with "undefined reference to `__atomic_fetch_add_4'" (W7). The census
// requires this failure: it proves an atomic can never slip silently into a role binary.
#include <cstdint>
#include "../vendor/b1/kernel_utils_upstream.hpp"
void kernel_main() {
    const uint32_t a = get_arg_val<uint32_t>(0);
    unified_kernels::sem_atomic_inc(a, 1);
    volatile uint32_t tt_l1_ptr* p = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(a);
    p[1] = unified_kernels::sem_atomic_load(a);
}
