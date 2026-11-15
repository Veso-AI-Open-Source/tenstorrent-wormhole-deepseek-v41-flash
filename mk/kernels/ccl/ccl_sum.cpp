// mk41 k06 CCL: fixed chip-order fp32 all-reduce sum on the SFPU (TRISC x3, H cores). Protocol: ccl_proto.hpp.
//
// CBs (all bound into the core's CCL block by the host): CB_LAND (0) = the landing buffer itself, 2 parities x 8 slots
// x one 32x32 fp32 tile (16 pages of 4096 B, UnpackToDestFp32); CB_CTRL (14) = UInt32 [1x32] control records (word 0 =
// CTRL_SUM / CTRL_STOP), read with read_tile_value so UNPACK, MATH and PACK take the same branch (WT A21, DESIGN 4.7);
// CB_OUT (16) = one fp32 result tile per SUM.
// Per SUM record: Dst0 = slot 0; for s = 1..7: Dst1 = slot s, Dst0 = Dst0 + Dst1 (SFPU fp32 add, add_binary_tile)
// -> ((((((s0 + s1) + s2) + s3) + s4) + s5) + s6) + s7 in chip order on every chip, independent of arrival order, so
// all 8 chips produce identical bits; pack fp32 -> CB_OUT. The fp32 slots enter Dst bit-for-bit through the 32-bit
// unpack-to-dest: MK_U2D = 2 is the ttsim-legal variant (T082, mk/kernels/dmk/u2d_fp32.hpp), 0 the stock copy_tile.
// Golden: whemu.sfpu.add chained in the same order (SFPMAD: denormal inputs read as 0, zero results +0, FTZ).
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "../dmk/u2d_fp32.hpp"
#include "ccl_proto.hpp"

void kernel_main() {
    CCL_TAG_FN();
    constexpr uint32_t CL = ccl::CB_LAND, CC = ccl::CB_CTRL, CO = ccl::CB_OUT;
    compute_kernel_hw_startup(CL, CO);
    copy_init(CL);
    for (;;) {
        cb_wait_front(CC, 1);
        const uint32_t op = read_tile_value(CC, 0, 0);
        cb_pop_front(CC, 1);
        if (op == ccl::CTRL_STOP || op == 0) {
            break;
        }
        const uint32_t reps = (op > ccl::CTRL_STOP) ? (op - ccl::CTRL_STOP) : 1u;
        for (uint32_t r = 0; r < reps; ++r) {
            cb_wait_front(CL, ccl::N_CHIPS);
            tile_regs_acquire();
            dmk_copy_fp32(CL, 0, 0);
            for (uint32_t s = 1; s < ccl::N_CHIPS; ++s) {
                dmk_copy_fp32(CL, s, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            cb_reserve_back(CO, 1);
            tile_regs_wait();
            pack_tile(0, CO);
            tile_regs_release();
            cb_push_back(CO, 1);
            cb_pop_front(CL, ccl::N_CHIPS);
        }
    }
}
