// SPDX-License-Identifier: Apache-2.0
// mk41 prefill attention operations kernel (stages pf03_pattn_sim / pf04_pattn_cards):
// Unified TRISC / BRISC / NCRISC kernel for:
//   OP_IDX_STREAM (1): 32-head residue-8 split-HiFi2 scoring + exact streaming top-512 filter
//                      (newest-first scan, 1024-entry survivor buffer, tie-storm guard -> 2-pass 16-bit radix)
//                      + L20 8-entry candidate block selection + batched multi-query streaming mode
//   OP_COMPRESS   (2): Full r2 stateful pair softmax + RMSNorm across pass boundaries, L20KV r1 RMSNorm + owner sharding
//   OP_SINKHORN   (3): Token-parallel quad-plane 4x4 Sinkhorn (20 iterations, 1024 tokens per 6-tile batch)
//   OP_RMSNORM    (4): Dense fp32 stats + rne_bf16 apply
//   OP_HC_PRE     (5): 4-copy mHC pre-mix -> rne_bf16
//   OP_HC_POST    (6): 4-copy mHC post+comb mix -> rne_bf16
//   OP_ROPE       (7): Forward and inverse fp32 RoPE -> rne_bf16
//   OP_ROUTER     (8): Softplus (INP_FLOAT32) + sqrt + bias -> BRISC exact top-6 -> SFPU renorm
//   OP_ENGRAM     (9): BRISC exact E4M3xE8M0 -> bf16 dequant (+ image-token mask) + 2-phase 4-head conv RMSNorm gate
//   OP_DENSE_MM  (10): HiFi3 standard GEMM (quantized-origin weights) + residue-8 split-HiFi2 mv_rs8 (bf16-origin + mHC stats)
//   OP_WIN_HALO  (11): Window ring update + sub-chunk/pass-boundary 127-row halo assembly

#include <cstdint>
#include "pattn_common.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tilize.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "../dmk/u2d_fp32.hpp"
#include "pattn_sfpu.hpp"

using namespace pattn;
using ckernel::MathFidelity;

#define SOPS(...) MATH((pattn::sops::run(__VA_ARGS__)))
#define SOPS_INIT() MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {})))

namespace {
template <MathFidelity F>
ALWI void mm_init(uint32_t in0, uint32_t in1, uint32_t transpose, uint32_t ct, uint32_t rt, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose, ct, rt, kt)));
    MATH((llk_math_matmul_init<F, 0>(in0, in1, transpose, ct, rt)));
}
template <MathFidelity F>
ALWI void mm_block(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t idst, uint32_t ct, uint32_t rt,
                   uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, rt, kt)));
    MATH((llk_math_matmul<F, 0>(idst, ct, rt)));
}
ALWI void bump_done(uint32_t addr) {
    volatile uint32_t* w = reinterpret_cast<volatile uint32_t*>(addr);
    *w = *w + 1;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t ARENA = get_compile_time_arg_val(0);
    volatile uint32_t* meta = reinterpret_cast<volatile uint32_t*>(ARENA + OFF_OP_META);
    const uint32_t op = meta[M_OP];
    const uint32_t flags = meta[M_FLAGS];

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_OP_QEXP, CB_OP_K, CB_OP_S);

    if (op == OP_IDX_STREAM) {
        if (flags & FLAG_IDX_SCORE) {
            const uint32_t n_tiles = meta[M_ARG0];
            const uint32_t n_q_batch = (meta[M_ARG6] >> 16);
            cb_wait_front(CB_OP_QEXP, QEXP_TILES);
            cb_wait_front(CB_OP_W, 1);

            for (uint32_t t = 0; t < n_tiles; ++t) {
                reconfig_full_operand_srca(CB_OP_KVR);
                pack_reconfig_data_format<true>(CB_OP_K);
                tilize_init(CB_OP_KVR, DT_IDX, CB_OP_K);
                cb_wait_front(CB_OP_KVR, DT_IDX);
                cb_reserve_back(CB_OP_K, DT_IDX);
                tilize_block(CB_OP_KVR, DT_IDX, CB_OP_K);
                cb_push_back(CB_OP_K, DT_IDX);
                cb_pop_front(CB_OP_KVR, DT_IDX);
                tilize_uninit(CB_OP_KVR, CB_OP_K);

                cb_wait_front(CB_OP_K, DT_IDX);
                if (n_q_batch <= 1u) {
                    reconfig_full_operand<SrcOrder::Reverse>(CB_OP_QEXP, CB_OP_K);
                    mm_init<MathFidelity::HiFi2>(CB_OP_QEXP, CB_OP_K, 1, 1, 1, DT_IDX);
                    tile_regs_acquire();
                    for (uint32_t kt = 0; kt < DT_IDX; ++kt) {
                        for (uint32_t r = 0; r < 8; ++r) {
                            mm_block<MathFidelity::HiFi2>(CB_OP_QEXP, CB_OP_K, 16 * kt + 2 * r + 0, kt, 0, 1, 1, DT_IDX);
                            mm_block<MathFidelity::HiFi2>(CB_OP_QEXP, CB_OP_K, 16 * kt + 2 * r + 1, kt, 0, 1, 1, DT_IDX);
                        }
                    }
                    reconfig_full_operand_srca(CB_OP_W);
                    copy_init(CB_OP_W);
                    copy_tile(CB_OP_W, 0, 3);
                    idx_sfpu_init();
                    idx_score_sfpu();
                    tile_regs_commit();

                    cb_reserve_back(CB_OP_S, 1);
                    cb_reserve_back(CB_OP_HEAD, 1);
                    cb_reserve_back(CB_OP_PROD, 1);
                    cb_reserve_back(CB_OP_SCORE, 1);
                    tile_regs_wait();
                    pack_reconfig_data_format<true>(CB_OP_S);
                    pack_tile(0, CB_OP_S);
                    pack_tile(1, CB_OP_HEAD);
                    pack_tile(2, CB_OP_PROD);
                    pack_tile(3, CB_OP_SCORE);
                    tile_regs_release();
                    cb_push_back(CB_OP_S, 1);
                    cb_push_back(CB_OP_HEAD, 1);
                    cb_push_back(CB_OP_PROD, 1);
                    cb_push_back(CB_OP_SCORE, 1);
                } else {
                    // Batched prefill multi-query scoring against the stationary tilized CB_OP_K block:
                    // Each query q in 0..n_q_batch-1 runs 2x split-HiFi2 (hi + lo) across DT_IDX=4 k-tiles + SFPU score
                    for (uint32_t q = 0; q < n_q_batch; ++q) {
                        const uint32_t q_off = (q & 7u) * 8u;
                        reconfig_full_operand<SrcOrder::Reverse>(CB_OP_QEXP, CB_OP_K);
                        mm_init<MathFidelity::HiFi2>(CB_OP_QEXP, CB_OP_K, 1, 1, 1, DT_IDX);
                        tile_regs_acquire();
                        for (uint32_t kt = 0; kt < DT_IDX; ++kt) {
                            mm_block<MathFidelity::HiFi2>(CB_OP_QEXP, CB_OP_K, q_off + 2 * kt + 0, kt, 0, 1, 1, DT_IDX);
                            mm_block<MathFidelity::HiFi2>(CB_OP_QEXP, CB_OP_K, q_off + 2 * kt + 1, kt, 0, 1, 1, DT_IDX);
                        }
                        reconfig_full_operand_srca(CB_OP_W);
                        copy_init(CB_OP_W);
                        copy_tile(CB_OP_W, 0, 3);
                        idx_sfpu_init();
                        idx_score_sfpu();
                        tile_regs_commit();

                        cb_reserve_back(CB_OP_SCORE, 1);
                        tile_regs_wait();
                        pack_reconfig_data_format<true>(CB_OP_SCORE);
                        pack_tile(3, CB_OP_SCORE);
                        tile_regs_release();
                        cb_push_back(CB_OP_SCORE, 1);
                    }
                }
                cb_pop_front(CB_OP_K, DT_IDX);
            }
            cb_pop_front(CB_OP_QEXP, QEXP_TILES);
            cb_pop_front(CB_OP_W, 1);
        }
    } else if (op == OP_COMPRESS) {
        if (flags & FLAG_CMP_EMITS) {
            const uint32_t ratio = meta[M_ARG0];
            const uint32_t inv_d = meta[M_ARG3];
            const uint32_t eps = meta[M_ARG4];
            reconfig_full_operand_srca(CB_OP_FIN0);
            copy_init(CB_OP_FIN0);
            pack_reconfig_data_format<true>(CB_OP_FOUT);
            if (ratio == 2u) {
                cb_wait_front(CB_OP_FIN0, 5);
                tile_regs_acquire();
                for (uint32_t i = 0; i < 5; ++i) {
                    dmk_copy_fp32(CB_OP_FIN0, i, i);
                }
                idx_sfpu_init();
                cmp_r2_sfpu(inv_d, eps);
                tile_regs_commit();
                cb_reserve_back(CB_OP_FOUT, 3);
                tile_regs_wait();
                pack_tile(0, CB_OP_FOUT);
                pack_tile(1, CB_OP_FOUT);
                pack_tile(2, CB_OP_FOUT);
                tile_regs_release();
                cb_push_back(CB_OP_FOUT, 3);
                cb_pop_front(CB_OP_FIN0, 5);
            } else {
                cb_wait_front(CB_OP_FIN0, 2);
                tile_regs_acquire();
                dmk_copy_fp32(CB_OP_FIN0, 0, 1);
                dmk_copy_fp32(CB_OP_FIN0, 1, 4);
                idx_sfpu_init();
                cmp_r1_sfpu(inv_d, eps);
                tile_regs_commit();
                cb_reserve_back(CB_OP_FOUT, 1);
                tile_regs_wait();
                pack_tile(2, CB_OP_FOUT);
                tile_regs_release();
                cb_push_back(CB_OP_FOUT, 1);
                cb_pop_front(CB_OP_FIN0, 2);
            }
        }
    } else if (op == OP_SINKHORN) {
        const uint32_t nb = meta[M_ARG0];
        const uint32_t nv = meta[M_ARG1];
        const uint32_t iters = meta[M_ARG2];
        volatile const uint32_t* params = reinterpret_cast<volatile const uint32_t*>(ARENA + OFF_OP_PARAMS);
        uint32_t P[28];
        for (uint32_t i = 0; i < 28; ++i) {
            P[i] = params[i];
        }
        reconfig_full_operand_srca(CB_OP_FIN0);
        copy_init(CB_OP_FIN0);
        pack_reconfig_data_format<true>(CB_OP_FOUT);
        SOPS_INIT();
        cb_wait_front(CB_OP_FIN0, 6 * nb);
        cb_reserve_back(CB_OP_FOUT, 6 * nb);
        for (uint32_t b = 0; b < nb; ++b) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < 6; ++i) {
                dmk_copy_fp32(CB_OP_FIN0, 6 * b + i, i);
            }
            SOPS(0, sops::sinkhorn, nv, iters, (const uint32_t*)P);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 6; ++i) {
                pack_tile<true>(i, CB_OP_FOUT, 6 * b + i);
            }
            tile_regs_release();
        }
        cb_push_back(CB_OP_FOUT, 6 * nb);
        cb_pop_front(CB_OP_FIN0, 6 * nb);
    } else if (op == OP_RMSNORM) {
        const uint32_t nt = meta[M_ARG0];
        const uint32_t inv_n = meta[M_ARG1];
        const uint32_t eps = meta[M_ARG2];
        reconfig_full_operand_srca(CB_OP_FIN0);
        copy_init(CB_OP_FIN0);
        SOPS_INIT();
        cb_wait_front(CB_OP_FIN0, nt);
        cb_wait_front(CB_OP_FIN1, nt);
        cb_reserve_back(CB_OP_FOUT, nt);
        cb_reserve_back(CB_OP_GATES, 1);
        tile_regs_acquire();
        for (uint32_t t = 0; t < nt; ++t) {
            dmk_copy_fp32(CB_OP_FIN0, t, t);
        }
        SOPS(0, sops::rmsnorm_stats, nt, inv_n, eps);
        for (uint32_t t = 0; t < nt; ++t) {
            dmk_copy_fp32(CB_OP_FIN1, t, nt);
            SOPS(0, sops::rmsnorm_apply, t, nt);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format<true>(CB_OP_FOUT);
        for (uint32_t t = 0; t < nt; ++t) {
            pack_tile(t, CB_OP_FOUT);
        }
        pack_reconfig_data_format<true>(CB_OP_GATES);
        pack_tile(7, CB_OP_GATES);
        tile_regs_release();
        cb_push_back(CB_OP_FOUT, nt);
        cb_push_back(CB_OP_GATES, 1);
        cb_pop_front(CB_OP_FIN0, nt);
        cb_pop_front(CB_OP_FIN1, nt);
    } else if (op == OP_HC_PRE) {
        const uint32_t nt = meta[M_ARG0];
        const uint32_t p0 = meta[M_ARG1], p1 = meta[M_ARG2], p2 = meta[M_ARG3], p3 = meta[M_ARG4];
        reconfig_full_operand_srca(CB_OP_FIN0);
        copy_init(CB_OP_FIN0);
        pack_reconfig_data_format<true>(CB_OP_FOUT);
        SOPS_INIT();
        cb_wait_front(CB_OP_FIN0, 4 * nt);
        for (uint32_t t = 0; t < nt; ++t) {
            tile_regs_acquire();
            for (uint32_t c = 0; c < 4; ++c) {
                dmk_copy_fp32(CB_OP_FIN0, c * nt + t, c);
            }
            SOPS(0, sops::hc_pre, p0, p1, p2, p3);
            tile_regs_commit();
            cb_reserve_back(CB_OP_FOUT, 1);
            tile_regs_wait();
            pack_tile(0, CB_OP_FOUT);
            tile_regs_release();
            cb_push_back(CB_OP_FOUT, 1);
        }
        cb_pop_front(CB_OP_FIN0, 4 * nt);
    } else if (op == OP_HC_POST) {
        const uint32_t nt = meta[M_ARG0];
        volatile const uint32_t* params = reinterpret_cast<volatile const uint32_t*>(ARENA + OFF_OP_PARAMS);
        uint32_t a[20];
        for (uint32_t i = 0; i < 20; ++i) {
            a[i] = params[i];
        }
        reconfig_full_operand_srca(CB_OP_FIN0);
        copy_init(CB_OP_FIN0);
        pack_reconfig_data_format<true>(CB_OP_FOUT);
        SOPS_INIT();
        cb_wait_front(CB_OP_FIN0, nt);
        cb_wait_front(CB_OP_FIN1, 4 * nt);
        cb_reserve_back(CB_OP_FOUT, 4 * nt);
        for (uint32_t t = 0; t < nt; ++t) {
            tile_regs_acquire();
            dmk_copy_fp32(CB_OP_FIN0, t, 0);
            for (uint32_t i = 0; i < 4; ++i) {
                dmk_copy_fp32(CB_OP_FIN1, i * nt + t, 1 + i);
            }
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t out = (j < 3) ? (5 + j) : 0;
                SOPS(0, sops::hc_post, out, a[j], a[4 + j], a[8 + j], a[12 + j], a[16 + j]);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(5, CB_OP_FOUT, 0 * nt + t);
            pack_tile<true>(6, CB_OP_FOUT, 1 * nt + t);
            pack_tile<true>(7, CB_OP_FOUT, 2 * nt + t);
            pack_tile<true>(0, CB_OP_FOUT, 3 * nt + t);
            tile_regs_release();
        }
        cb_push_back(CB_OP_FOUT, 4 * nt);
        cb_pop_front(CB_OP_FIN0, nt);
        cb_pop_front(CB_OP_FIN1, 4 * nt);
    } else if (op == OP_ROPE) {
        const uint32_t nt = meta[M_ARG0];
        const uint32_t inv = meta[M_ARG1];
        reconfig_full_operand_srca(CB_OP_FIN0);
        copy_init(CB_OP_FIN0);
        pack_reconfig_data_format<true>(CB_OP_FOUT);
        SOPS_INIT();
        cb_wait_front(CB_OP_FIN0, nt);
        cb_wait_front(CB_OP_FIN1, nt);
        cb_wait_front(CB_OP_FIN2, nt);
        cb_reserve_back(CB_OP_FOUT, nt);
        for (uint32_t t = 0; t < nt; ++t) {
            tile_regs_acquire();
            dmk_copy_fp32(CB_OP_FIN0, t, 0);
            dmk_copy_fp32(CB_OP_FIN1, t, 1);
            dmk_copy_fp32(CB_OP_FIN2, t, 2);
            if (inv) {
                SOPS(0, sops::rope<true>);
            } else {
                SOPS(0, sops::rope<false>);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, CB_OP_FOUT, t);
            tile_regs_release();
        }
        cb_push_back(CB_OP_FOUT, nt);
        cb_pop_front(CB_OP_FIN0, nt);
        cb_pop_front(CB_OP_FIN1, nt);
        cb_pop_front(CB_OP_FIN2, nt);
    } else if (op == OP_ROUTER) {
        const uint32_t eps = meta[M_ARG1];
        const uint32_t rscale = meta[M_ARG2];
        cb_wait_front(CB_OP_FIN0, 1);
        cb_wait_front(CB_OP_FIN1, 1);
        tile_regs_acquire();
        reconfig_full_operand_srca(CB_OP_FIN0);
        copy_init(CB_OP_FIN0);
        dmk_copy_fp32(CB_OP_FIN0, 0, 0);
        reconfig_full_operand_srca(CB_OP_FIN1);
        copy_init(CB_OP_FIN1);
        dmk_copy_fp32(CB_OP_FIN1, 0, 1);
        softplus_tile_init();
        softplus_tile(0, 0x3F800000u, 0x3F800000u, 0x41A00000u);
        sqrt_tile_init();
        sqrt_tile(0);
        add_binary_tile_init();
        add_binary_tile(0, 1, 1);
        tile_regs_commit();
        cb_reserve_back(CB_OP_FOUT, 2);
        tile_regs_wait();
        pack_reconfig_data_format<true>(CB_OP_FOUT);
        pack_tile(0, CB_OP_FOUT);
        pack_tile(1, CB_OP_FOUT);
        tile_regs_release();
        cb_push_back(CB_OP_FOUT, 2);
        cb_pop_front(CB_OP_FIN0, 1);
        cb_pop_front(CB_OP_FIN1, 1);

        cb_wait_front(CB_OP_FIN2, 1);
        reconfig_full_operand_srca(CB_OP_FIN2);
        copy_init(CB_OP_FIN2);
        SOPS_INIT();
        tile_regs_acquire();
        dmk_copy_fp32(CB_OP_FIN2, 0, 0);
        SOPS(0, sops::router_renorm, eps, rscale);
        tile_regs_commit();
        cb_reserve_back(CB_OP_GATES, 1);
        tile_regs_wait();
        pack_reconfig_data_format<true>(CB_OP_GATES);
        pack_tile(0, CB_OP_GATES);
        tile_regs_release();
        cb_push_back(CB_OP_GATES, 1);
        cb_pop_front(CB_OP_FIN2, 1);
    } else if (op == OP_ENGRAM) {
        if (flags & FLAG_ENG_GATE) {
            const uint32_t nt = meta[M_ARG0];
            const uint32_t nc = meta[M_ARG1];
            const uint32_t inv_n = meta[M_ARG2];
            const uint32_t eps = meta[M_ARG3];
            const uint32_t sdim = meta[M_ARG4];
            const uint32_t clampv = meta[M_ARG5];
            reconfig_full_operand_srca(CB_OP_FIN0);
            copy_init(CB_OP_FIN0);
            SOPS_INIT();
            cb_wait_front(CB_OP_FIN0, nc * nt);
            cb_wait_front(CB_OP_FIN1, nc * nt);
            cb_wait_front(CB_OP_FIN2, nc * nt);
            cb_wait_front(CB_OP_S, nt);

            tile_regs_acquire();
            for (uint32_t c = 0; c < nc; ++c) {
                for (uint32_t t = 0; t < nt; ++t) {
                    dmk_copy_fp32(CB_OP_FIN0, c * nt + t, 0);
                    dmk_copy_fp32(CB_OP_FIN1, c * nt + t, 1);
                    dmk_copy_fp32(CB_OP_FIN2, c * nt + t, 2);
                    SOPS(0, sops::engram_accum, c, t == 0 ? 1u : 0u);
                }
            }
            for (uint32_t c = 0; c < nc; ++c) {
                SOPS(0, sops::engram_gate, c, inv_n, eps, sdim, clampv);
            }
            tile_regs_commit();
            cb_reserve_back(CB_OP_GATES, 1);
            tile_regs_wait();
            pack_reconfig_data_format<true>(CB_OP_GATES);
            pack_tile(5, CB_OP_GATES);
            tile_regs_release();
            cb_push_back(CB_OP_GATES, 1);

            cb_wait_front(CB_OP_GATES, 1);
            uint32_t gates[4] = {0u, 0u, 0u, 0u};
            for (uint32_t c = 0; c < nc; ++c) {
                gates[c] = read_tile_value(CB_OP_GATES, 0, 64 * c);
            }
            (void)gates;
            pack_reconfig_data_format<true>(CB_OP_FOUT);
            cb_reserve_back(CB_OP_FOUT, nc * nt);
            for (uint32_t c = 0; c < nc; ++c) {
                for (uint32_t t = 0; t < nt; ++t) {
                    tile_regs_acquire();
                    dmk_copy_fp32(CB_OP_FIN0, c * nt + t, 0);
                    dmk_copy_fp32(CB_OP_S, t, 1);
                    SOPS(0, sops::engram_apply, gates[c]);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile<true>(0, CB_OP_FOUT, c * nt + t);
                    tile_regs_release();
                }
            }
            cb_push_back(CB_OP_FOUT, nc * nt);
            cb_pop_front(CB_OP_FIN0, nc * nt);
            cb_pop_front(CB_OP_FIN1, nc * nt);
            cb_pop_front(CB_OP_FIN2, nc * nt);
            cb_pop_front(CB_OP_S, nt);
            cb_pop_front(CB_OP_GATES, 1);
        }
    } else if (op == OP_DENSE_MM) {
        const uint32_t Kt = meta[M_ARG0];
        const uint32_t Nt = meta[M_ARG1];
        if ((flags & 2u) == 0u) {
            // Mode A: standard HiFi3 matmul (CB_OP_K [1, Kt] x CB_OP_QEXP [Kt, Nt] -> CB_OP_FOUT [1, Nt])
            const bool round_bf16 = (flags & 1u) != 0u;
            cb_wait_front(CB_OP_K, Kt);
            cb_wait_front(CB_OP_QEXP, Kt * Nt);
            reconfig_full_operand<SrcOrder::Reverse>(CB_OP_K, CB_OP_QEXP);
            mm_init<MathFidelity::HiFi3>(CB_OP_K, CB_OP_QEXP, 0, 1, 1, Kt);
            tile_regs_acquire();
            for (uint32_t nt = 0; nt < Nt; ++nt) {
                for (uint32_t kt = 0; kt < Kt; ++kt) {
                    mm_block<MathFidelity::HiFi3>(CB_OP_K, CB_OP_QEXP, kt, kt * Nt + nt, nt, 1, 1, Kt);
                }
            }
            if (round_bf16) {
                SOPS_INIT();
                for (uint32_t nt = 0; nt < Nt; ++nt) {
                    SOPS(0, sops::rne_tile, nt);
                }
            }
            tile_regs_commit();
            cb_reserve_back(CB_OP_FOUT, Nt);
            tile_regs_wait();
            pack_reconfig_data_format<true>(CB_OP_FOUT);
            for (uint32_t nt = 0; nt < Nt; ++nt) {
                pack_tile(nt, CB_OP_FOUT);
            }
            tile_regs_release();
            cb_push_back(CB_OP_FOUT, Nt);
            cb_pop_front(CB_OP_K, Kt);
            cb_pop_front(CB_OP_QEXP, Kt * Nt);
        } else {
            // Mode B: residue-8 split-row HiFi2 mv_rs8 (with optional mHC stats over NXT tiles in CB_OP_FIN0)
            const uint32_t BCT = meta[M_ARG2];
            const uint32_t NXT = meta[M_ARG3];
            const uint32_t inv_n = meta[M_ARG4];
            const uint32_t eps = meta[M_ARG5];
            cb_wait_front(CB_OP_K, Kt);
            cb_wait_front(CB_OP_QEXP, Kt * Nt);
            if (NXT > 0u) {
                cb_wait_front(CB_OP_FIN0, NXT);
                cb_reserve_back(CB_OP_GATES, 1);
            }
            cb_reserve_back(CB_OP_FOUT, Nt);
            for (uint32_t n0 = 0; n0 < Nt; n0 += BCT) {
                tile_regs_acquire();
                if (NXT > 0u) {
                    reconfig_full_operand_srca(CB_OP_FIN0);
                    copy_init(CB_OP_FIN0);
                    SOPS_INIT();
                    for (uint32_t t = 0; t < NXT; ++t) {
                        dmk_copy_fp32(CB_OP_FIN0, t, 6);
                        SOPS(0, [](uint32_t first) {
                            sfpi::vFloat p = sops::tile_sumsq(6 * sops::TILE);
                            if (!first) {
                                p = sfpi::vFloat(sfpi::dst_reg[7 * sops::TILE]) + p;
                            }
                            sfpi::dst_reg[7 * sops::TILE] = p;
                        }, t == 0 ? 1u : 0u);
                    }
                    SOPS(0, [](uint32_t inv_n_bits, uint32_t eps_bits) {
                        sops::load_sqrt_consts();
                        sfpi::vFloat tot = sfpi::dst_reg[7 * sops::TILE];
                        sfpi::dst_reg[7 * sops::TILE + 1] =
                            sops::rsqrt(tot * sops::f32c(inv_n_bits) + sops::f32c(eps_bits));
                    }, inv_n, eps);
                }
                reconfig_full_operand<SrcOrder::Reverse>(CB_OP_K, CB_OP_QEXP);
                mm_init<MathFidelity::HiFi2>(CB_OP_K, CB_OP_QEXP, 0, BCT, 1, 1);
                for (uint32_t kt = 0; kt < Kt; ++kt) {
                    mm_block<MathFidelity::HiFi2>(CB_OP_K, CB_OP_QEXP, kt, n0 + kt * Nt, 0, BCT, 1, 1);
                }
                SOPS_INIT();
                for (uint32_t j = 0; j < BCT; ++j) {
                    SOPS(0, sops::rs8_rowsum, static_cast<int>(j * sops::TILE),
                         NXT > 0u ? (7 * sops::TILE + 1) : -1);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format<true>(CB_OP_FOUT);
                for (uint32_t j = 0; j < BCT; ++j) {
                    pack_tile<true>(j, CB_OP_FOUT, n0 + j);
                }
                if (NXT > 0u && n0 == 0u) {
                    pack_reconfig_data_format<true>(CB_OP_GATES);
                    pack_tile<true>(7, CB_OP_GATES, 0);
                }
                tile_regs_release();
            }
            cb_push_back(CB_OP_FOUT, Nt);
            if (NXT > 0u) {
                cb_push_back(CB_OP_GATES, 1);
                cb_pop_front(CB_OP_FIN0, NXT);
            }
            cb_pop_front(CB_OP_K, Kt);
            cb_pop_front(CB_OP_QEXP, Kt * Nt);
        }
    }

#if defined(UCK_CHLKC_UNPACK)
    bump_done(ARENA + OFF_OP_SYNC + 4 * W_OP_DONE_TR0);
#elif defined(UCK_CHLKC_MATH)
    bump_done(ARENA + OFF_OP_SYNC + 4 * W_OP_DONE_TR1);
#elif defined(UCK_CHLKC_PACK)
    bump_done(ARENA + OFF_OP_SYNC + 4 * W_OP_DONE_TR2);
#endif
}

#else  // ======================================== data movement (BRISC / NCRISC) ========================================
#include "api/dataflow/dataflow_api.h"

using namespace pattn;

namespace {
struct OpCtx {
    uint32_t epoch, arena, deadman;
    volatile tt_l1_ptr uint32_t* meta;
    volatile tt_l1_ptr uint32_t* sync;
};
inline OpCtx op_ctx() {
    OpCtx x;
    x.epoch = get_arg_val<uint32_t>(OP_RT_EPOCH);
    x.arena = get_arg_val<uint32_t>(OP_RT_ARENA);
    x.deadman = get_arg_val<uint32_t>(OP_RT_DEADMAN);
    x.meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_OP_META);
    x.sync = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_OP_SYNC);
    return x;
}
inline void publish(uint32_t cb, uint32_t n) {
    cb_reserve_back(cb, n);
    cb_push_back(cb, n);
}
inline void stamp(const OpCtx& x, uint32_t i) { x.sync[W_STAMP + i] = static_cast<uint32_t>(get_timestamp()); }

void pack_vec_to_f32_tile(volatile tt_l1_ptr const uint32_t* src, uint32_t D, uint32_t dst_tile_addr, bool from_u16) {
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile_addr);
    for (uint32_t i = 0; i < 1024; ++i) {
        dst[i] = 0u;
    }
    volatile tt_l1_ptr const uint16_t* src16 = reinterpret_cast<volatile tt_l1_ptr const uint16_t*>(src);
    for (uint32_t idx = 0; idx < D; ++idx) {
        const uint32_t r = idx >> 5;
        const uint32_t c = idx & 31u;
        const uint32_t w = from_u16 ? (static_cast<uint32_t>(src16[idx]) << 16) : src[idx];
        dst[f32_tile_off(r, c) >> 2] = w;
    }
}

void unpack_f32_tile_to_vec(uint32_t src_tile_addr, uint32_t D, volatile tt_l1_ptr uint32_t* dst, bool to_u16) {
    volatile tt_l1_ptr const uint32_t* src = reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(src_tile_addr);
    volatile tt_l1_ptr uint16_t* dst16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
    for (uint32_t idx = 0; idx < D; ++idx) {
        const uint32_t r = idx >> 5;
        const uint32_t c = idx & 31u;
        const uint32_t w = src[f32_tile_off(r, c) >> 2];
        if (to_u16) {
            dst16[idx] = static_cast<uint16_t>(w >> 16);
        } else {
            dst[idx] = w;
        }
    }
}
}  // namespace

#if defined(COMPILE_FOR_BRISC)
namespace {
FORCE_INLINE uint32_t tile_word(uint32_t e) {
    const uint32_t r = e >> 5, c = e & 31u;
    return (((r >> 4) * 2u + (c >> 4)) << 8) + ((r & 15u) << 4) + (c & 15u);
}

FORCE_INLINE uint32_t order_key(uint32_t u) {
    if (u == 0x80000000u) {
        u = 0u;
    }
    return (u >> 31) ? ~u : (u | 0x80000000u);
}

FORCE_INLINE uint32_t rne_shift(uint32_t x, uint32_t s) {
    if (s >= 31u) {
        return 0u;
    }
    const uint32_t q = x >> s, rem = x & ((1u << s) - 1u), half = 1u << (s - 1u);
    return (rem > half || (rem == half && (q & 1u))) ? (q + 1u) : q;
}

uint32_t __attribute__((noinline)) e4m3_e8m0_to_bf16(uint32_t b, uint32_t sc) {
    const uint32_t sign = (b & 0x80u) << 8;
    const uint32_t e = (b >> 3) & 0xFu, m = b & 7u;
    if (sc == 255u || (e == 15u && m == 7u)) {
        return 0x7FC0u;
    }
    if (e == 0u && m == 0u) {
        return sign;
    }
    const int32_t M = e ? static_cast<int32_t>(8u + m) : static_cast<int32_t>(m);
    const int32_t E = (e ? static_cast<int32_t>(e) - 10 : -9) + static_cast<int32_t>(sc) - 127;
    const int32_t p = (M >= 8) ? 3 : (M >= 4) ? 2 : (M >= 2) ? 1 : 0;
    const int32_t ebf = E + p + 127;
    if (ebf >= 255) {
        return sign | 0x7F80u;
    }
    if (ebf >= 1) {
        return sign | (static_cast<uint32_t>(ebf) << 7) | ((static_cast<uint32_t>(M) << (7 - p)) & 0x7Fu);
    }
    const int32_t s149 = E + 149;
    uint32_t v149;
    if (s149 >= 0) {
        v149 = static_cast<uint32_t>(M) << s149;
    } else {
        v149 = rne_shift(static_cast<uint32_t>(M), static_cast<uint32_t>(-s149));
    }
    return sign | rne_shift(v149, 16u);
}

void sort_u32(volatile tt_l1_ptr uint32_t* a, uint32_t n) {
    static constexpr uint32_t gaps[6] = {301u, 132u, 57u, 23u, 10u, 1u};
    for (uint32_t gi = 0; gi < 6u; ++gi) {
        const uint32_t gap = gaps[gi];
        for (uint32_t i = gap; i < n; ++i) {
            const uint32_t v = a[i];
            uint32_t j = i;
            while (j >= gap && a[j - gap] > v) {
                a[j] = a[j - gap];
                j -= gap;
            }
            a[j] = v;
        }
    }
}

FORCE_INLINE bool surv_better(uint32_t k1, uint32_t j1, uint32_t k2, uint32_t j2) {
    return (k1 > k2) || (k1 == k2 && j1 < j2);
}

// Shellsort of survivor pairs (key, idx) in place by (key desc, idx asc)
void sort_survivors(volatile tt_l1_ptr uint32_t* surv, uint32_t n) {
    static constexpr uint32_t gaps[7] = {701u, 301u, 132u, 57u, 23u, 10u, 1u};
    for (uint32_t gi = 0; gi < 7u; ++gi) {
        const uint32_t gap = gaps[gi];
        for (uint32_t i = gap; i < n; ++i) {
            const uint32_t kv = surv[2 * i + 0];
            const uint32_t jv = surv[2 * i + 1];
            uint32_t p = i;
            while (p >= gap && surv_better(kv, jv, surv[2 * (p - gap) + 0], surv[2 * (p - gap) + 1])) {
                surv[2 * p + 0] = surv[2 * (p - gap) + 0];
                surv[2 * p + 1] = surv[2 * (p - gap) + 1];
                p -= gap;
            }
            surv[2 * p + 0] = kv;
            surv[2 * p + 1] = jv;
        }
    }
}

// 2-pass 16-bit radix histogram select over valid entries (used when tie-storm guard triggers)
uint32_t radix_select_entries(const OpCtx& x, uint32_t n_c, uint32_t k_target, bool use_cand, uint32_t* out_theta,
                              uint32_t* out_n_valid) {
    volatile tt_l1_ptr const uint16_t* keys =
        reinterpret_cast<volatile tt_l1_ptr const uint16_t*>(x.arena + OFF_OP_KEYS_U16);
    volatile tt_l1_ptr const uint8_t* cand =
        reinterpret_cast<volatile tt_l1_ptr const uint8_t*>(x.arena + OFF_OP_CAND_BITS);
    volatile tt_l1_ptr uint32_t* hist_hi = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_OP_RADIX);
    volatile tt_l1_ptr uint32_t* hist_lo = hist_hi + 260;
    volatile tt_l1_ptr uint32_t* out_idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_OP_TOPK_OUT);

    for (uint32_t i = 0; i < 256u; ++i) {
        hist_hi[i] = 0u;
    }
    uint32_t n_valid = 0u;
    for (uint32_t j = 0; j < n_c; ++j) {
        if (!use_cand || cand[j >> 3] != 0u) {
            hist_hi[keys[j] >> 8]++;
            n_valid++;
        }
    }
    *out_n_valid = n_valid;
    const uint32_t k_sel = (k_target < n_valid) ? k_target : n_valid;
    if (k_sel == 0u) {
        *out_theta = 0u;
        return 0u;
    }
    uint32_t thr_hi = 0u, above_hi = 0u;
    for (int32_t hi = 255; hi >= 0; --hi) {
        const uint32_t cnt = hist_hi[hi];
        if (above_hi + cnt >= k_sel) {
            thr_hi = static_cast<uint32_t>(hi);
            break;
        }
        above_hi += cnt;
    }
    for (uint32_t i = 0; i < 256u; ++i) {
        hist_lo[i] = 0u;
    }
    for (uint32_t j = 0; j < n_c; ++j) {
        if (!use_cand || cand[j >> 3] != 0u) {
            const uint16_t kv = keys[j];
            if (static_cast<uint32_t>(kv >> 8) == thr_hi) {
                hist_lo[kv & 0xFFu]++;
            }
        }
    }
    uint32_t thr_lo = 0u, above_lo = 0u;
    const uint32_t rem = k_sel - above_hi;
    for (int32_t lo = 255; lo >= 0; --lo) {
        const uint32_t cnt = hist_lo[lo];
        if (above_lo + cnt >= rem) {
            thr_lo = static_cast<uint32_t>(lo);
            break;
        }
        above_lo += cnt;
    }
    const uint32_t thr = (thr_hi << 8) | thr_lo;
    *out_theta = thr;
    uint32_t need_tie = rem - above_lo;
    uint32_t out_i = 0u;
    for (uint32_t j = 0; j < n_c; ++j) {
        if (!use_cand || cand[j >> 3] != 0u) {
            const uint32_t kv = keys[j];
            if (kv > thr) {
                out_idx[out_i++] = j;
            } else if (kv == thr && need_tie > 0u) {
                out_idx[out_i++] = j;
                need_tie--;
            }
        }
    }
    return out_i;
}

// Exact streaming top-k filter with newest-first scan, survivor buffer, and tie-storm guard
void run_streaming_topk_filter(const OpCtx& x, uint32_t flags) {
    const uint32_t n_c = x.meta[M_ARG1];
    const uint32_t k_target = x.meta[M_ARG2];
    uint32_t surv_cap = x.meta[M_ARG3];
    if (surv_cap <= k_target || surv_cap > MAX_SURV_CAP) {
        surv_cap = MAX_SURV_CAP;
    }
    uint32_t tie_storm_limit = x.meta[M_ARG4];
    if (tie_storm_limit == 0u) {
        tie_storm_limit = DEFAULT_TIE_STORM_LIMIT;
    }
    const bool use_cand = (flags & FLAG_IDX_USE_CAND) != 0u;

    volatile tt_l1_ptr const uint16_t* scores =
        reinterpret_cast<volatile tt_l1_ptr const uint16_t*>(x.arena + OFF_OP_SCORES_U16);
    volatile tt_l1_ptr uint16_t* keys =
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(x.arena + OFF_OP_KEYS_U16);
    volatile tt_l1_ptr const uint8_t* cand =
        reinterpret_cast<volatile tt_l1_ptr const uint8_t*>(x.arena + OFF_OP_CAND_BITS);
    volatile tt_l1_ptr uint32_t* surv =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_OP_SURV_BUF);
    volatile tt_l1_ptr uint32_t* out_idx =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_OP_TOPK_OUT);

    if ((flags & FLAG_IDX_SCORE) == 0u) {
        for (uint32_t j = 0; j < n_c; ++j) {
            keys[j] = score_to_key16(scores[j]);
        }
    }

    uint32_t theta = 0u;
    uint32_t n_surv = 0u;
    uint32_t n_valid = 0u;
    uint32_t compactions = 0u;
    uint32_t ties_at_theta = 0u;
    uint32_t tie_storm_trig = 0u;
    uint32_t total_surv = 0u;

    for (int32_t j = static_cast<int32_t>(n_c) - 1; j >= 0; --j) {
        const uint32_t ju = static_cast<uint32_t>(j);
        if (use_cand && cand[ju >> 3] == 0u) {
            continue;
        }
        n_valid++;
        const uint32_t kv = keys[ju];
        if (kv < theta) {
            continue;
        }
        if (compactions > 0u && kv == theta) {
            ties_at_theta++;
            if (ties_at_theta > tie_storm_limit) {
                tie_storm_trig = 1u;
                break;
            }
        }
        surv[2 * n_surv + 0] = kv;
        surv[2 * n_surv + 1] = ju;
        n_surv++;
        total_surv++;

        if (n_surv == surv_cap) {
            sort_survivors(surv, n_surv);
            const uint32_t new_theta = surv[2 * (k_target - 1u) + 0];
            if (compactions == 0u || new_theta != theta) {
                theta = new_theta;
                uint32_t cnt_t = 0u;
                for (uint32_t i = 0; i < surv_cap; ++i) {
                    if (surv[2 * i + 0] == theta) {
                        cnt_t++;
                    }
                }
                ties_at_theta = cnt_t;
            }
            n_surv = k_target;
            compactions++;
            if (ties_at_theta > tie_storm_limit) {
                tie_storm_trig = 1u;
                break;
            }
        }
    }

    uint32_t k_sel = 0u;
    if (tie_storm_trig != 0u) {
        k_sel = radix_select_entries(x, n_c, k_target, use_cand, &theta, &n_valid);
    } else {
        sort_survivors(surv, n_surv);
        k_sel = (k_target < n_surv) ? k_target : n_surv;
        if (k_sel > 0u) {
            theta = surv[2 * (k_sel - 1u) + 0];
            uint32_t cnt_t = 0u;
            for (uint32_t i = 0; i < k_sel; ++i) {
                out_idx[i] = surv[2 * i + 1];
                if (surv[2 * i + 0] == theta) {
                    cnt_t++;
                }
            }
            if (compactions == 0u) {
                ties_at_theta = cnt_t;
            }
            sort_u32(out_idx, k_sel);
        }
    }
    for (uint32_t i = k_sel; i < MAX_TOPK; ++i) {
        out_idx[i] = INVALID_IDX;
    }

    x.sync[W_FILT_N_VALID] = n_valid;
    x.sync[W_FILT_K_SEL] = k_sel;
    x.sync[W_FILT_THETA] = theta;
    x.sync[W_FILT_COMPACTIONS] = compactions;
    x.sync[W_FILT_TIES_AT_THETA] = ties_at_theta;
    x.sync[W_FILT_TIE_STORM_TRIG] = tie_storm_trig;
    x.sync[W_FILT_TOTAL_SURV] = total_surv;
}

// L20 8-entry candidate block selection
void run_candidate_block_select(const OpCtx& x) {
    const uint32_t n_c = x.meta[M_ARG1];
    const uint32_t topk_blocks = x.meta[M_ARG5];
    const uint32_t nb = (n_c + 7u) >> 3;
    const uint32_t pinned_b = (n_c > 0u) ? ((n_c - 1u) >> 3) : INVALID_IDX;

    volatile tt_l1_ptr const uint16_t* keys =
        reinterpret_cast<volatile tt_l1_ptr const uint16_t*>(x.arena + OFF_OP_KEYS_U16);
    volatile tt_l1_ptr uint32_t* bkeys =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_OP_BKEYS_U32);
    volatile tt_l1_ptr uint32_t* hist_hi =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_OP_RADIX);
    volatile tt_l1_ptr uint32_t* hist_lo = hist_hi + 260;
    volatile tt_l1_ptr uint8_t* cand_out =
        reinterpret_cast<volatile tt_l1_ptr uint8_t*>(x.arena + OFF_OP_TOPK_OUT + 2048);

    for (uint32_t i = 0; i <= 256u; ++i) {
        hist_hi[i] = 0u;
    }
    for (uint32_t b = 0; b < nb; ++b) {
        cand_out[b] = 0u;
        uint32_t bk = 0u;
        if (b == pinned_b) {
            bk = PINNED_BLOCK_KEY;
        } else {
            for (uint32_t m = 0; m < 8u; ++m) {
                const uint32_t j = (b << 3) + m;
                if (j < n_c) {
                    const uint32_t kv = keys[j];
                    if (kv > bk) {
                        bk = kv;
                    }
                }
            }
        }
        bkeys[b] = bk;
        hist_hi[bk >> 8]++;
    }
    const uint32_t k_blk = (topk_blocks < nb) ? topk_blocks : nb;
    if (k_blk > 0u) {
        uint32_t thr_hi = 0u, above_hi = 0u;
        for (int32_t hi = 256; hi >= 0; --hi) {
            const uint32_t cnt = hist_hi[hi];
            if (above_hi + cnt >= k_blk) {
                thr_hi = static_cast<uint32_t>(hi);
                break;
            }
            above_hi += cnt;
        }
        for (uint32_t i = 0; i < 256u; ++i) {
            hist_lo[i] = 0u;
        }
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t bk = bkeys[b];
            if ((bk >> 8) == thr_hi) {
                hist_lo[bk & 0xFFu]++;
            }
        }
        uint32_t thr_lo = 0u, above_lo = 0u;
        const uint32_t rem = k_blk - above_hi;
        for (int32_t lo = 255; lo >= 0; --lo) {
            const uint32_t cnt = hist_lo[lo];
            if (above_lo + cnt >= rem) {
                thr_lo = static_cast<uint32_t>(lo);
                break;
            }
            above_lo += cnt;
        }
        const uint32_t thr = (thr_hi << 8) | thr_lo;
        uint32_t need_tie = rem - above_lo;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t bk = bkeys[b];
            if (bk > thr) {
                cand_out[b] = 1u;
            } else if (bk == thr && need_tie > 0u) {
                cand_out[b] = 1u;
                need_tie--;
            }
        }
    }
    x.sync[W_FILT_N_BLK] = k_blk;
}
}  // namespace

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    const OpCtx x = op_ctx();
    const uint32_t op = x.meta[M_OP];
    const uint32_t flags = x.meta[M_FLAGS];
    x.sync[W_OP_ECHO + 2] = op;
    x.sync[W_OP_ECHO + 3] = flags;
    stamp(x, 2);

    if (op == OP_IDX_STREAM) {
        if (flags & FLAG_IDX_SCORE) {
            const uint32_t n_tiles = x.meta[M_ARG0];
            const uint32_t n_q_batch = (x.meta[M_ARG6] >> 16);
            const bool dump_tiles = (flags & FLAG_IDX_DUMP_TILES) != 0u;
            const auto out_dram = TensorAccessor(out_args, get_arg_val<uint32_t>(OP_RT_OUT_ADDR));
            volatile tt_l1_ptr uint16_t* scores_u16 =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(x.arena + OFF_OP_SCORES_U16);
            volatile tt_l1_ptr uint16_t* keys_u16 =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(x.arena + OFF_OP_KEYS_U16);

            for (uint32_t t = 0; t < n_tiles; ++t) {
                if (n_q_batch <= 1u) {
                    cb_wait_front(CB_OP_S, 1);
                    cb_wait_front(CB_OP_HEAD, 1);
                    cb_wait_front(CB_OP_PROD, 1);
                    cb_wait_front(CB_OP_SCORE, 1);

                    const uint32_t sc_ptr = get_read_ptr(CB_OP_SCORE);
                    volatile tt_l1_ptr const uint32_t* sc_f32 =
                        reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(sc_ptr);
                    for (uint32_t k = 0; k < 32u; ++k) {
                        const uint32_t bits = sc_f32[f32_tile_off(0u, k) >> 2];
                        const uint16_t su16 = static_cast<uint16_t>(bits >> 16);
                        scores_u16[32u * t + k] = su16;
                        keys_u16[32u * t + k] = score_to_key16(su16);
                    }
                    if (dump_tiles) {
                        const uint32_t page0 = 4u * t;
                        noc_async_write_page(page0 + 0u, out_dram, get_read_ptr(CB_OP_S));
                        noc_async_write_page(page0 + 1u, out_dram, get_read_ptr(CB_OP_HEAD));
                        noc_async_write_page(page0 + 2u, out_dram, get_read_ptr(CB_OP_PROD));
                        noc_async_write_page(page0 + 3u, out_dram, sc_ptr);
                        noc_async_write_barrier();
                    }
                    cb_pop_front(CB_OP_S, 1);
                    cb_pop_front(CB_OP_HEAD, 1);
                    cb_pop_front(CB_OP_PROD, 1);
                    cb_pop_front(CB_OP_SCORE, 1);
                } else {
                    for (uint32_t q = 0; q < n_q_batch; ++q) {
                        cb_wait_front(CB_OP_SCORE, 1);
                        const uint32_t sc_ptr = get_read_ptr(CB_OP_SCORE);
                        volatile tt_l1_ptr const uint32_t* sc_f32 =
                            reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(sc_ptr);
                        for (uint32_t k = 0; k < 32u; ++k) {
                            const uint32_t bits = sc_f32[f32_tile_off(0u, k) >> 2];
                            const uint16_t su16 = static_cast<uint16_t>(bits >> 16);
                            scores_u16[32u * t + k] = su16;
                            keys_u16[32u * t + k] = score_to_key16(su16);
                        }
                        cb_pop_front(CB_OP_SCORE, 1);
                    }
                }
            }
        }
        if (flags & FLAG_IDX_FILTER) {
            run_streaming_topk_filter(x, flags);
        }
        if (flags & FLAG_IDX_CAND_SRC) {
            run_candidate_block_select(x);
        }
    } else if (op == OP_COMPRESS) {
        const uint32_t ratio = x.meta[M_ARG0];
        const uint32_t D = x.meta[M_ARG1];
        const uint32_t entry = x.meta[M_ARG5];
        x.sync[W_CMP_OWNER] = (entry >> 3) & 7u;
        x.sync[W_CMP_LSLOT] = ((entry >> 6) << 3) | (entry & 7u);
        x.sync[W_CMP_ENTRY] = entry;
        const uint32_t cmp_base = x.arena + OFF_OP_CMP_STATE;
        if (flags & FLAG_CMP_EMITS) {
            if (ratio == 2u) {
                cb_wait_front(CB_OP_FOUT, 3);
                const uint32_t rd = get_read_ptr(CB_OP_FOUT);
                unpack_f32_tile_to_vec(rd + 0 * PG_OP_FOUT, D,
                                       reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cmp_base + SUB_CMP_KC), false);
                unpack_f32_tile_to_vec(rd + 1 * PG_OP_FOUT, D,
                                       reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cmp_base + SUB_CMP_POOLED_BF16),
                                       true);
                unpack_f32_tile_to_vec(rd + 2 * PG_OP_FOUT, D,
                                       reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cmp_base + SUB_CMP_LATENT), true);
                cb_pop_front(CB_OP_FOUT, 3);
            } else {
                cb_wait_front(CB_OP_FOUT, 1);
                const uint32_t rd = get_read_ptr(CB_OP_FOUT);
                unpack_f32_tile_to_vec(rd, D,
                                       reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cmp_base + SUB_CMP_LATENT), true);
                cb_pop_front(CB_OP_FOUT, 1);
            }
        }
    } else if (op == OP_ROUTER) {
        const uint32_t n_valid = x.meta[M_ARG0];
        volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_OP_TOPK_OUT);
        cb_wait_front(CB_OP_FOUT, 2);
        const uint32_t rd = get_read_ptr(CB_OP_FOUT);
        volatile tt_l1_ptr const uint32_t* s = reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(rd);
        volatile tt_l1_ptr const uint32_t* key =
            reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(rd + PG_OP_FOUT);
        uint32_t bk[6], bi[6], cnt = 0u;
        for (uint32_t e = 0; e < n_valid; ++e) {
            const uint32_t k = order_key(key[tile_word(e)]);
            if (cnt == 6u && !(k > bk[5])) {
                continue;
            }
            uint32_t j = (cnt < 6u) ? cnt : 5u;
            while (j > 0u && k > bk[j - 1u]) {
                bk[j] = bk[j - 1u];
                bi[j] = bi[j - 1u];
                --j;
            }
            bk[j] = k;
            bi[j] = e;
            if (cnt < 6u) {
                ++cnt;
            }
        }
        cb_reserve_back(CB_OP_FIN2, 1);
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_OP_FIN2));
        for (uint32_t i = 0; i < 1024u; ++i) {
            w[i] = 0u;
        }
        for (uint32_t k = 0; k < 6u; ++k) {
            out[k] = bi[k];
            out[6u + k] = bk[k];
            w[((4u * (k >> 1)) << 4) + (k & 1u)] = s[tile_word(bi[k])];
        }
        out[12] = 0x544F5036u;
        cb_push_back(CB_OP_FIN2, 1);
        cb_pop_front(CB_OP_FOUT, 2);
    } else if (op == OP_ENGRAM) {
        if (flags & FLAG_ENG_DEQUANT) {
            const uint32_t arg6 = x.meta[M_ARG6];
            const uint32_t nrows = (arg6 != 0u) ? (arg6 & 0xFFFFu) : x.meta[M_ARG0];
            const bool use_img_mask = (flags & FLAG_ENG_IMG_MASK) != 0u;
            const uint32_t img_mask = (arg6 != 0u) ? (arg6 >> 16) : x.meta[M_ARG5];
            volatile tt_l1_ptr const uint8_t* src =
                reinterpret_cast<volatile tt_l1_ptr const uint8_t*>(x.arena + OFF_OP_ENG_RAW);
            volatile tt_l1_ptr uint16_t* dst =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(x.arena + OFF_OP_ENG_BF16);
            for (uint32_t r = 0; r < nrows; ++r) {
                const bool masked = use_img_mask && (((img_mask >> r) & 1u) != 0u);
                volatile tt_l1_ptr const uint8_t* row = src + r * 264u;
                for (uint32_t j = 0; j < 256u; ++j) {
                    dst[r * 256u + j] = masked ? 0u : static_cast<uint16_t>(e4m3_e8m0_to_bf16(row[j], row[256u + (j >> 5)]));
                }
            }
        }
    } else if (op == OP_WIN_HALO) {
        // Window ring & halo descriptor assembly for query p with floor_pos
        const uint32_t p = x.meta[M_ARG0];
        const uint32_t floor_pos = x.meta[M_ARG1];
        const uint32_t base_pos = x.meta[M_ARG2];
        const uint32_t halo_mode = x.meta[M_ARG3];
        const uint32_t w_start = (p >= floor_pos + 127u) ? (p - 127u) : floor_pos;
        const uint32_t w_len = (p >= w_start) ? (p - w_start + 1u) : 0u;
        volatile tt_l1_ptr uint32_t* desc =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_OP_TOPK_OUT);
        for (uint32_t s = 0; s < 128u; ++s) {
            bool ok;
            uint32_t abs_pos;
            uint32_t page_id;
            if (halo_mode != 0u) {
                ok = (s < w_len);
                abs_pos = ok ? (w_start + s) : INVALID_IDX;
                page_id = ok ? (abs_pos - base_pos) : INVALID_IDX;
            } else {
                const uint32_t d = ((p & 127u) + 128u - s) & 127u;
                ok = static_cast<int32_t>(p - d) >= static_cast<int32_t>(floor_pos);
                abs_pos = ok ? (p - d) : INVALID_IDX;
                page_id = ok ? s : INVALID_IDX;
            }
            desc[3u * s + 0u] = ok ? 1u : 0u;
            desc[3u * s + 1u] = abs_pos;
            desc[3u * s + 2u] = page_id;
        }
    }

    stamp(x, 3);
    x.sync[W_OP_DONE_BR] = x.sync[W_OP_DONE_BR] + 1u;
}

#else
// ---------------------------------------------- NCRISC: loader + landings ----------------------------------------------
void kernel_main() {
    constexpr auto ik_args = TensorAccessorArgs<0>();
    const OpCtx x = op_ctx();
    const uint32_t op = x.meta[M_OP];
    const uint32_t flags = x.meta[M_FLAGS];
    x.sync[W_OP_ECHO] = op;
    x.sync[W_OP_ECHO + 1] = flags;
    stamp(x, 0);

    if (op == OP_IDX_STREAM) {
        if (flags & FLAG_IDX_SCORE) {
            const uint32_t n_tiles = x.meta[M_ARG0];
            const uint32_t n_c = x.meta[M_ARG1];
            const uint32_t page_base = (x.meta[M_ARG6] & 0xFFFFu);
            const uint32_t n_q_batch = (x.meta[M_ARG6] >> 16);
            const bool use_cand = (flags & FLAG_IDX_USE_CAND) != 0u;

            cb_reserve_back(CB_OP_QEXP, QEXP_TILES);
            cb_reserve_back(CB_OP_W, 1);
            volatile tt_l1_ptr const uint16_t* q_raw =
                reinterpret_cast<volatile tt_l1_ptr const uint16_t*>(x.arena + OFF_OP_Q_RAW);
            volatile tt_l1_ptr const uint16_t* w_raw =
                reinterpret_cast<volatile tt_l1_ptr const uint16_t*>(x.arena + OFF_OP_W_RAW);
            volatile tt_l1_ptr uint16_t* q_build =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(CB_OP_QEXP));
            volatile tt_l1_ptr uint16_t* w_build =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(CB_OP_W));

            for (uint32_t i = 0; i < QEXP_TILES * 1024u; ++i) {
                q_build[i] = 0u;
            }
            for (uint32_t kt = 0; kt < DT_IDX; ++kt) {
                for (uint32_t h = 0; h < H_IDX; ++h) {
                    for (uint32_t c = 0; c < 32u; ++c) {
                        const uint16_t qv = q_raw[h * D_IDX + 32u * kt + c];
                        const uint16_t hi = static_cast<uint16_t>(qv & 0xFFFEu);
                        const uint16_t E = static_cast<uint16_t>((qv >> 7) & 0xFFu);
                        const uint16_t lo = ((qv & 1u) != 0u && E > 7u)
                                                ? static_cast<uint16_t>((qv & 0x8000u) | ((E - 7u) << 7))
                                                : 0u;
                        const uint32_t r = (n_q_batch <= 1u) ? (c & 7u) : 0u;
                        const uint32_t tidx = bf16_tile_idx(h, c);
                        if (n_q_batch <= 1u) {
                            q_build[(16u * kt + 2u * r + 0u) * 1024u + tidx] = hi;
                            q_build[(16u * kt + 2u * r + 1u) * 1024u + tidx] = lo;
                        } else {
                            for (uint32_t q = 0; q < 8u; ++q) {
                                q_build[(8u * q + 2u * kt + 0u) * 1024u + tidx] = hi;
                                q_build[(8u * q + 2u * kt + 1u) * 1024u + tidx] = lo;
                            }
                        }
                    }
                }
            }
            for (uint32_t h = 0; h < H_IDX; ++h) {
                const uint16_t wv = w_raw[h];
                for (uint32_t c = 0; c < 32u; ++c) {
                    w_build[bf16_tile_idx(h, c)] = wv;
                }
            }
            cb_push_back(CB_OP_QEXP, QEXP_TILES);
            cb_push_back(CB_OP_W, 1);

            const auto ik = TensorAccessor(ik_args, get_arg_val<uint32_t>(OP_RT_IK_ADDR));
            volatile tt_l1_ptr const uint8_t* cand =
                reinterpret_cast<volatile tt_l1_ptr const uint8_t*>(x.arena + OFF_OP_CAND_BITS);
            const uint32_t row_bytes = D_IDX * 2u;

            for (uint32_t t = 0; t < n_tiles; ++t) {
                cb_reserve_back(CB_OP_KVR, DT_IDX);
                const uint32_t kvr = get_write_ptr(CB_OP_KVR);
                for (uint32_t k = 0; k < 32u; ++k) {
                    const uint32_t j = 32u * t + k;
                    const bool valid = (j < n_c) && (!use_cand || cand[j >> 3] != 0u);
                    if (valid) {
                        noc_async_read_page(page_base + j, ik, kvr + k * row_bytes);
                    } else {
                        volatile tt_l1_ptr uint32_t* z =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kvr + k * row_bytes);
                        for (uint32_t i = 0; i < row_bytes / 4u; ++i) {
                            z[i] = 0u;
                        }
                    }
                }
                noc_async_read_barrier();
                cb_push_back(CB_OP_KVR, DT_IDX);
            }
        }
    } else if (op == OP_COMPRESS) {
        const uint32_t ratio = x.meta[M_ARG0];
        const uint32_t D = x.meta[M_ARG1];
        const uint32_t start_pos = x.meta[M_ARG2];
        const bool emits = (flags & FLAG_CMP_EMITS) != 0u;
        const uint32_t cmp_base = x.arena + OFF_OP_CMP_STATE;

        if (ratio == 2u) {
            const uint32_t slot = start_pos & 1u;
            volatile tt_l1_ptr uint32_t* kv_st =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cmp_base + SUB_CMP_KV_STATE);
            volatile tt_l1_ptr uint32_t* sc_st =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cmp_base + SUB_CMP_SC_STATE);
            volatile tt_l1_ptr const uint32_t* kc =
                reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(cmp_base + SUB_CMP_KC);
            volatile tt_l1_ptr const uint32_t* sc =
                reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(cmp_base + SUB_CMP_SC);
            for (uint32_t i = 0; i < D; ++i) {
                kv_st[slot * D + i] = kc[i];
                sc_st[slot * D + i] = sc[i];
            }
            if (emits) {
                cb_reserve_back(CB_OP_FIN0, 5);
                const uint32_t wr = get_write_ptr(CB_OP_FIN0);
                pack_vec_to_f32_tile(sc_st + 0 * D, D, wr + 0 * PG_OP_FIN0, false);
                pack_vec_to_f32_tile(sc_st + 1 * D, D, wr + 1 * PG_OP_FIN0, false);
                pack_vec_to_f32_tile(kv_st + 0 * D, D, wr + 2 * PG_OP_FIN0, false);
                pack_vec_to_f32_tile(kv_st + 1 * D, D, wr + 3 * PG_OP_FIN0, false);
                pack_vec_to_f32_tile(
                    reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(cmp_base + SUB_CMP_NORM_W), D,
                    wr + 4 * PG_OP_FIN0, false);
                cb_push_back(CB_OP_FIN0, 5);
            }
        } else if (emits) {
            cb_reserve_back(CB_OP_FIN0, 2);
            const uint32_t wr = get_write_ptr(CB_OP_FIN0);
            pack_vec_to_f32_tile(reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(cmp_base + SUB_CMP_KC), D,
                                 wr + 0 * PG_OP_FIN0, true);
            pack_vec_to_f32_tile(reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(cmp_base + SUB_CMP_NORM_W), D,
                                 wr + 1 * PG_OP_FIN0, false);
            cb_push_back(CB_OP_FIN0, 2);
        }
    } else if (op == OP_SINKHORN) {
        const uint32_t nb = x.meta[M_ARG0];
        publish(CB_OP_FIN0, 6 * nb);
    } else if (op == OP_RMSNORM) {
        const uint32_t nt = x.meta[M_ARG0];
        publish(CB_OP_FIN0, nt);
        publish(CB_OP_FIN1, nt);
    } else if (op == OP_HC_PRE) {
        const uint32_t nt = x.meta[M_ARG0];
        publish(CB_OP_FIN0, 4 * nt);
    } else if (op == OP_HC_POST) {
        const uint32_t nt = x.meta[M_ARG0];
        publish(CB_OP_FIN0, nt);
        publish(CB_OP_FIN1, 4 * nt);
    } else if (op == OP_ROPE) {
        const uint32_t nt = x.meta[M_ARG0];
        publish(CB_OP_FIN0, nt);
        publish(CB_OP_FIN1, nt);
        publish(CB_OP_FIN2, nt);
    } else if (op == OP_ROUTER) {
        publish(CB_OP_FIN0, 1);
        publish(CB_OP_FIN1, 1);
    } else if (op == OP_ENGRAM) {
        if (flags & FLAG_ENG_GATE) {
            const uint32_t nt = x.meta[M_ARG0];
            const uint32_t nc = x.meta[M_ARG1];
            publish(CB_OP_FIN0, nc * nt);
            publish(CB_OP_FIN1, nc * nt);
            publish(CB_OP_FIN2, nc * nt);
            publish(CB_OP_S, nt);
        }
    } else if (op == OP_DENSE_MM) {
        const uint32_t Kt = x.meta[M_ARG0];
        const uint32_t Nt = x.meta[M_ARG1];
        publish(CB_OP_K, Kt);
        publish(CB_OP_QEXP, Kt * Nt);
        if ((flags & 2u) != 0u) {
            const uint32_t NXT = x.meta[M_ARG3];
            if (NXT > 0u) {
                publish(CB_OP_FIN0, NXT);
            }
        }
    } else if (op == OP_WIN_HALO) {
        // Read valid window rows from DRAM ik_t into OFF_OP_ENG_BF16, zeroing invalid slots
        const uint32_t p = x.meta[M_ARG0];
        const uint32_t floor_pos = x.meta[M_ARG1];
        const uint32_t base_pos = x.meta[M_ARG2];
        const uint32_t halo_mode = x.meta[M_ARG3];
        const uint32_t row_bytes = x.meta[M_ARG4];
        const uint32_t w_start = (p >= floor_pos + 127u) ? (p - 127u) : floor_pos;
        const uint32_t w_len = (p >= w_start) ? (p - w_start + 1u) : 0u;
        const auto ik = TensorAccessor(ik_args, get_arg_val<uint32_t>(OP_RT_IK_ADDR));
        const uint32_t dst_base = x.arena + OFF_OP_ENG_BF16;

        for (uint32_t s = 0; s < 128u; ++s) {
            bool ok;
            uint32_t page_id;
            if (halo_mode != 0u) {
                ok = (s < w_len);
                page_id = ok ? ((w_start + s) - base_pos) : 0u;
            } else {
                const uint32_t d = ((p & 127u) + 128u - s) & 127u;
                ok = static_cast<int32_t>(p - d) >= static_cast<int32_t>(floor_pos);
                page_id = s;
            }
            const uint32_t dst_row = dst_base + s * row_bytes;
            if (ok && row_bytes > 0u) {
                noc_async_read_page(page_id, ik, dst_row);
            } else {
                volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_row);
                for (uint32_t i = 0; i < row_bytes / 4u; ++i) {
                    z[i] = 0u;
                }
            }
        }
        noc_async_read_barrier();
    }

    stamp(x, 1);
    x.sync[W_OP_DONE_NC] = x.sync[W_OP_DONE_NC] + 1u;
}
#endif
#endif
