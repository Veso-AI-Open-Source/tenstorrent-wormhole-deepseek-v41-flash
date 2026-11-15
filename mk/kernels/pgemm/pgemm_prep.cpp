// mk41 pf05_pgemm_ccl_sim: PREP kernel (BRISC on C, RS, AG, EMB, L20, G0, G1).
// Poisons the entire 256 KB block with POISON ^ word_index, clears the 2 KB header/record window,
// and initializes the free-running counters (near 2^32 for counter-wrap verification).
#pragma GCC optimize("Os")
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "pgemm_proto.hpp"

#ifndef PGEMM_SRC_SHA
#define PGEMM_SRC_SHA 0
#endif
#define PGEMM_CAT2(a, b) a##b
#define PGEMM_CAT(a, b) PGEMM_CAT2(a, b)
extern "C" __attribute__((used)) const uint32_t PGEMM_CAT(pgemm_tag_, PGEMM_SRC_SHA) = 0x50474D35u;

void kernel_main() {
    using namespace pgemm;
    const uint32_t base = get_arg_val<uint32_t>(0);
    const uint32_t bytes = get_arg_val<uint32_t>(1);
    const uint32_t nset = get_arg_val<uint32_t>(2);

    volatile tt_l1_ptr uint32_t* blk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        blk[i] = POISON ^ i;
    }
    for (uint32_t i = 0; i < WIN_HEADER / 4; ++i) {
        blk[i] = 0;
    }
    for (uint32_t k = 0; k < nset && k < PREP_NSET; ++k) {
        const uint32_t off = get_arg_val<uint32_t>(3 + 2 * k);
        const uint32_t val = get_arg_val<uint32_t>(4 + 2 * k);
        blk[off / 4] = val;
    }
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + OFF_REC);
    rec[R_MAGIC] = REC_MAGIC;
    rec[R_DONE] = DONE_MAGIC;
}
