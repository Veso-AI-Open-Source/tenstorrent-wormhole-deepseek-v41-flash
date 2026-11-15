// mk41 k06 CCL: PREP program (BRISC, every CCL core of every chip; its own program, run and synchronized BEFORE a
// test launch, so no fabric packet can race the initialisation). Fills the core's whole CCL block with the poison
// pattern (word i = POISON ^ i: stray-write detection on readback), zeroes the control header + record
// (HDR_ZERO_BYTES), then sets the counters to their free-running BASES: n_set (offset, value) pairs from the runtime args
// (wrap test: bases just below 2^32). Runtime args (fixed count PREP_RT_COUNT, T086): [base, bytes, n_set, (off, val) x
// PREP_NSET].
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ccl_proto.hpp"

void kernel_main() {
    CCL_TAG_FN();
    using namespace ccl;
    const uint32_t base = get_arg_val<uint32_t>(0);
    const uint32_t bytes = get_arg_val<uint32_t>(1);
    const uint32_t n_set = get_arg_val<uint32_t>(2);
    volatile tt_l1_ptr uint32_t* blk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        blk[i] = POISON ^ i;
    }
    for (uint32_t i = 0; i < HDR_ZERO_BYTES / 4; ++i) {
        blk[i] = 0;
    }
    for (uint32_t j = 0; j < n_set && j < PREP_NSET; ++j) {
        blk[get_arg_val<uint32_t>(3 + 2 * j) / 4] = get_arg_val<uint32_t>(4 + 2 * j);
    }
}
