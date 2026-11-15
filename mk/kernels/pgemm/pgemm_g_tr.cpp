// mk41 pf05_pgemm_ccl_sim / pf06_pgemm_ccl_cards: prefill DENSE_GEMM TRISC compute kernel.
// Runs on G0 [MATH_FIDELITY = HiFi3] and G1 [MATH_FIDELITY = HiFi2].
// Template-dispatched per tile-height group G in 0..3 (th = 32, 16, 2, 1) so all CB IDs passed to LLKs are
// compile-time constants (0 bytes of chlkc_descriptors.h arrays emitted in TRISC0/2 .rodata, T103).
#pragma GCC optimize("Os")

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "pgemm_proto.hpp"

#ifndef PGEMM_SRC_SHA
#define PGEMM_SRC_SHA 0
#endif
#define PGEMM_CAT2(a, b) a##b
#define PGEMM_CAT(a, b) PGEMM_CAT2(a, b)
extern "C" __attribute__((used)) const uint32_t PGEMM_CAT(pgemm_tag_, PGEMM_SRC_SHA) = 0x50474D35u;

namespace pgemm {

template <uint32_t G>
__attribute__((noinline)) void run_unit(
    uint32_t op, uint32_t Kt, uint32_t out_bf16, uint32_t combine, uint32_t out_tiles) {
    constexpr uint32_t cb_x = CB_X_BASE + G;
    constexpr uint32_t cb_xlo = CB_XLO_BASE + G;
    constexpr uint32_t cb_o32 = CB_O32_BASE + G;
    constexpr uint32_t cb_o16 = CB_O16_BASE + G;

    reconfig_full_operand<SrcOrder::Reverse>(cb_x, CB_W);
    matmul_init(cb_x, CB_W, 0);

    tile_regs_acquire();
    for (uint32_t kt = 0; kt < Kt; ++kt) {
        cb_wait_front(cb_x, 1);
        cb_wait_front(CB_W, 2);
        if (op == OP_G_STD) {
            matmul_tiles(cb_x, CB_W, 0, 0, 0);
            matmul_tiles(cb_x, CB_W, 0, 1, 1);
        } else if (op == OP_G_SPLIT) {
            cb_wait_front(cb_xlo, 1);
            matmul_tiles(cb_x, CB_W, 0, 0, 0);
            matmul_tiles(cb_x, CB_W, 0, 1, 1);
            matmul_tiles(cb_xlo, CB_W, 0, 0, 2);
            matmul_tiles(cb_xlo, CB_W, 0, 1, 3);
            cb_pop_front(cb_xlo, 1);
        } else {
            // OP_G_MHC: W tile 0 = Fh, W tile 1 = Fl
            // Dst[0] += x_hi @ Fh, Dst[1] += x_lo @ Fh, Dst[2] += x_hi @ Fl, Dst[3] += x_lo @ Fl
            cb_wait_front(cb_xlo, 1);
            matmul_tiles(cb_x, CB_W, 0, 0, 0);
            matmul_tiles(cb_xlo, CB_W, 0, 0, 1);
            matmul_tiles(cb_x, CB_W, 0, 1, 2);
            matmul_tiles(cb_xlo, CB_W, 0, 1, 3);
            cb_pop_front(cb_xlo, 1);
        }
        cb_pop_front(cb_x, 1);
        cb_pop_front(CB_W, 2);
    }

    if (op == OP_G_SPLIT && combine) {
        add_binary_tile_init();
        add_binary_tile(0u, 2u, 0u);
        add_binary_tile(1u, 3u, 1u);
    } else if (op == OP_G_MHC) {
        add_binary_tile_init();
        add_binary_tile(0u, 1u, 0u);  // Dst[0] = D0 + D1 (Fh split-row sum)
        add_binary_tile(2u, 3u, 1u);  // Dst[1] = D2 + D3 (Fl split-row sum)
        add_binary_tile(0u, 1u, 0u);  // Dst[0] = (D0 + D1) + (D2 + D3) (full 4-term MHC tree sum)
    }
    tile_regs_commit();

    tile_regs_wait();
    if (out_bf16) {
        pack_reconfig_data_format<true>(cb_o16);
        for (uint32_t j = 0; j < out_tiles; ++j) {
            cb_reserve_back(cb_o16, 1);
            pack_tile(j, cb_o16);
            cb_push_back(cb_o16, 1);
        }
    } else {
        pack_reconfig_data_format<true>(cb_o32);
        for (uint32_t j = 0; j < out_tiles; ++j) {
            cb_reserve_back(cb_o32, 1);
            pack_tile(j, cb_o32);
            cb_push_back(cb_o32, 1);
        }
    }
    tile_regs_release();
}

}  // namespace pgemm

void kernel_main() {
    using namespace pgemm;
    constexpr uint32_t base = get_compile_time_arg_val(0);
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + OFF_REC);

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X_BASE, CB_W, CB_O32_BASE);

    for (;;) {
        cb_wait_front(CB_CTRL, 1);
        const uint32_t op = read_tile_value(CB_CTRL, 0, 0);
        const uint32_t g = read_tile_value(CB_CTRL, 0, 1);
        const uint32_t Kt = read_tile_value(CB_CTRL, 0, 2);
        const uint32_t out_bf16 = read_tile_value(CB_CTRL, 0, 3);
        const uint32_t combine = read_tile_value(CB_CTRL, 0, 4);
        const uint32_t out_tiles = read_tile_value(CB_CTRL, 0, 5);
        cb_pop_front(CB_CTRL, 1);

        if (op == OP_STOP) {
            break;
        }

        if (g == 0u) {
            run_unit<0u>(op, Kt, out_bf16, combine, out_tiles);
        } else if (g == 1u) {
            run_unit<1u>(op, Kt, out_bf16, combine, out_tiles);
        } else if (g == 2u) {
            run_unit<2u>(op, Kt, out_bf16, combine, out_tiles);
        } else {
            run_unit<3u>(op, Kt, out_bf16, combine, out_tiles);
        }
    }

    UNPACK((rec[R_TR0_DONE] = DONE_MAGIC));
    MATH((rec[R_TR1_DONE] = DONE_MAGIC));
    PACK((rec[R_TR2_DONE] = DONE_MAGIC));
}
