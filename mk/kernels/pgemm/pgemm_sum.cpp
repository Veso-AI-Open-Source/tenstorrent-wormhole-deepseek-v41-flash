// mk41 pf05_pgemm_ccl_sim / pf06_pgemm_ccl_cards: RS fp32 fixed-order TRISC reducer.
// Sums the 8 landed fp32 tiles in canonical chip order c = 0..7 using UnpackToDestFp32 + add_binary_tile.
#pragma GCC optimize("Os")

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "../dmk/u2d_fp32.hpp"
#include "pgemm_proto.hpp"

#ifndef PGEMM_SRC_SHA
#define PGEMM_SRC_SHA 0
#endif
#define PGEMM_CAT2(a, b) a##b
#define PGEMM_CAT(a, b) PGEMM_CAT2(a, b)
extern "C" __attribute__((used)) const uint32_t PGEMM_CAT(pgemm_tag_, PGEMM_SRC_SHA) = 0x50474D35u;

void kernel_main() {
    using namespace pgemm;
    constexpr uint32_t base = get_compile_time_arg_val(0);
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + OFF_REC);

    compute_kernel_hw_startup(CB_LAND, CB_OUT);
    copy_init(CB_LAND);
    pack_reconfig_data_format<true>(CB_OUT);

    for (;;) {
        cb_wait_front(CB_CTRL, 1);
        const uint32_t op = read_tile_value(CB_CTRL, 0, 0);
        const uint32_t bank = read_tile_value(CB_CTRL, 0, 1);
        cb_pop_front(CB_CTRL, 1);

        if (op == OP_STOP) {
            break;
        }

        const uint32_t tile_base = bank * N_CHIPS;
        tile_regs_acquire();
        dmk_copy_fp32(CB_LAND, tile_base + 0u, 0u);
        for (uint32_t c = 1u; c < N_CHIPS; ++c) {
            dmk_copy_fp32(CB_LAND, tile_base + c, 1u);
            add_binary_tile_init();
            add_binary_tile(0u, 1u, 0u);
        }
        tile_regs_commit();

        cb_reserve_back(CB_OUT, 1);
        tile_regs_wait();
        pack_tile(0u, CB_OUT);
        tile_regs_release();
        cb_push_back(CB_OUT, 1);
    }

    UNPACK((rec[R_TR0_DONE] = DONE_MAGIC));
    MATH((rec[R_TR1_DONE] = DONE_MAGIC));
    PACK((rec[R_TR2_DONE] = DONE_MAGIC));
}
