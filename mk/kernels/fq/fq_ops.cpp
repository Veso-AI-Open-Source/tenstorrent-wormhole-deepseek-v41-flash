// mk41 s02s_r1_actquant_sim: R1 fake-quantization compute kernel (TRISC x3).
// Runner: mk/kernels/fq/run_fq.py
//
// FQ_OP  name                           CBs (in -> out)                                   CT args
//   0    ACT_QUANT_E4M3_UE8M0_32        c0 x[NT] f32 -> c16 y[NT] f32                     NT
//   1    FP4_QUANT_IDX_E2M1_E8M0_32     c0 x[NT] f32 -> c16 y[NT] f32                     NT
//   2    ACT_QUANT_KV_INPLACE_32        c0 kv[NT] f32 -> c16 kv_f32[NT], c17 kv_bf16[NT]  NT
//   3    FP4_QUANT_CKV_E2M1_E4M3_16     c0 x[NT] f32 -> c16 y[NT] f32                     NT
//   4    FUSED_FQ_MATMUL                c0 x[KT] bf16, c1 w[KT*NT] -> c24 xq[KT] bf16,   KT, NT, SITE
//                                       c17 xq_f32[KT] f32, c16 out[NT] f32
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_api.h"
#include "../dmk/u2d_fp32.hpp"
#include "fq_sfpu.hpp"

#ifndef FQ_OP
#define FQ_OP 0
#endif

#define FQ(...) MATH((fq::run(__VA_ARGS__)))
#define FQ_INIT() MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {})))

void kernel_main() {
#if FQ_OP == 0
    // ---------------------------------------------------------------- Site 1: act_quant E4M3/UE8M0-32
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    FQ_INIT();
    cb_wait_front(0, NT);
    cb_reserve_back(16, NT);
    for (uint32_t t = 0; t < NT; ++t) {
        tile_regs_acquire();
        dmk_copy_fp32(0, t, 0);
        FQ(0, fq::act_quant_tile, 0u);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, 16, t);
        tile_regs_release();
    }
    cb_push_back(16, NT);
    cb_pop_front(0, NT);

#elif FQ_OP == 1
    // ---------------------------------------------------------------- Site 2: fp4_act_quant index q/k E2M1/E8M0-32
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    FQ_INIT();
    cb_wait_front(0, NT);
    cb_reserve_back(16, NT);
    for (uint32_t t = 0; t < NT; ++t) {
        tile_regs_acquire();
        dmk_copy_fp32(0, t, 0);
        FQ(0, fq::fp4_idx_tile, 0u);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, 16, t);
        tile_regs_release();
    }
    cb_push_back(16, NT);
    cb_pop_front(0, NT);

#elif FQ_OP == 2
    // ---------------------------------------------------------------- Site 3: FP8 window KV inplace E4M3/UE8M0-32
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    FQ_INIT();
    cb_wait_front(0, NT);
    cb_reserve_back(16, NT);
    cb_reserve_back(17, NT);
    for (uint32_t t = 0; t < NT; ++t) {
        tile_regs_acquire();
        dmk_copy_fp32(0, t, 0);
        FQ(0, fq::act_quant_tile, 0u);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format<true>(16);
        pack_tile<true>(0, 16, t);
        pack_reconfig_data_format<true>(17);
        pack_tile<true>(0, 17, t);
        tile_regs_release();
    }
    cb_push_back(16, NT);
    cb_push_back(17, NT);
    cb_pop_front(0, NT);

#elif FQ_OP == 3
    // ---------------------------------------------------------------- Site 4: fp4_act_quant ckv E2M1/E4M3-16
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    FQ_INIT();
    cb_wait_front(0, NT);
    cb_reserve_back(16, NT);
    for (uint32_t t = 0; t < NT; ++t) {
        tile_regs_acquire();
        dmk_copy_fp32(0, t, 0);
        FQ(0, fq::fp4_ckv_tile, 0u);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, 16, t);
        tile_regs_release();
    }
    cb_push_back(16, NT);
    cb_pop_front(0, NT);

#elif FQ_OP == 4
    // ---------------------------------------------------------------- Fused SFPU fake-quant + LoFi/HiFi3 matmul
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t SITE = get_compile_time_arg_val(2);
    compute_kernel_hw_startup(0, 1, 24);
    copy_init(0);
    FQ_INIT();
    cb_wait_front(0, KT);
    cb_reserve_back(24, KT);
    cb_reserve_back(17, KT);
    for (uint32_t kt = 0; kt < KT; ++kt) {
        tile_regs_acquire();
        copy_tile(0, kt, 0);
        if constexpr (SITE == 0) {
            FQ(0, fq::act_quant_tile, 0u);
        } else if constexpr (SITE == 1) {
            FQ(0, fq::fp4_idx_tile, 0u);
        } else {
            FQ(0, fq::fp4_ckv_tile, 0u);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format<true>(24);
        pack_tile<true>(0, 24, kt);
        pack_reconfig_data_format<true>(17);
        pack_tile<true>(0, 17, kt);
        tile_regs_release();
    }
    cb_push_back(24, KT);
    cb_push_back(17, KT);
    cb_pop_front(0, KT);

    cb_wait_front(24, KT);
    cb_wait_front(1, KT * NT);
    matmul_block_init(24, 1, 0, NT, 1, KT);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < KT; ++kt) {
        matmul_block(24, 1, kt, kt * NT, 0, 0, NT, 1, KT);
    }
    tile_regs_commit();
    cb_reserve_back(16, NT);
    tile_regs_wait();
    pack_reconfig_data_format<true>(16);
    for (uint32_t nt = 0; nt < NT; ++nt) {
        pack_tile(nt, 16);
    }
    tile_regs_release();
    cb_push_back(16, NT);
    cb_pop_front(24, KT);
    cb_pop_front(1, KT * NT);
#endif
}
