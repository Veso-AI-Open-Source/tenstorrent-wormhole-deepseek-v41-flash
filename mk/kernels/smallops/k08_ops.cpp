// mk41 k08 small ops -- test/compute kernel (TRISC x3). Stage k08_smallops_sim (runner mk/kernels/smallops/run_smallops.py).
//
// One build per op (define K08_OP). Every input CB is a globally allocated CB backed by an L1 HEIGHT_SHARDED tensor on
// the single core (filled by k08_push.cpp / k08_brisc.cpp); every fp32 input CB is declared UnpackToDestFp32 and read
// with dmk_copy_fp32 (MK_U2D=2 = the ttsim-legal q04 variant, T082/T095). Outputs are L1 tensors pre-filled with a poison
// value. fp32 Dst everywhere; full-sync Dst (8 tiles) for the ops that hold more than 4 tiles.
//
// K08_OP  name           CBs (in -> out)                                                    CT args        RT args (u32)
//   0     PROBE          c0 x[1] f32 -> c16 4 f32 tiles (rne, lanes_allsum, max, fused probe)  -              -
//   1     RMSNORM        c0 x[NT] f32, c1 w[NT] f32 -> c16 y[NT] bf16, c17 stats f32         NT             inv_n, eps
//   2     HC_PRE         c0 X[4*NT] f32 (copy-major) -> c16 y[NT] bf16                        NT             p0..p3
//   3     HC_POST        c0 x[NT] f32, c1 R[4*NT] f32 -> c16 out[4*NT] bf16 (dest-major)      NT             post0..3, comb[i][j] (4+4i+j)
//   4     SINKHORN       c0 planes[6*NB] f32 -> c16 planes[6*NB] f32                          NB, NV, ITERS  28 params (sops_sfpu.hpp)
//   5     ROUTER         c0 logits[1] f32, c1 bias[1] f32 -> c16 s, c17 key (f32);           -              eps, route_scale
//                        BRISC top-6 -> c2 gathered s -> c18 w (f32)
//   6     ROPE           c0 x[NT] f32, c1 cos[NT], c2 sin[NT] f32 -> c16 y[NT] bf16           NT, INVERSE    -
//   7     SWIGLU         c0 g[NT], c1 u[NT] f32 -> c16 h[NT] bf16, c17 gb[NT], c18 ub[NT] f32 NT, ROUTED, TINY  w
//   8     SWIGLU_PAIR    c0 x[Kt] bf16 [1x32], c1 W1[Kt], c2 W3[Kt] bfp8 [out,in] (transposed)   Kt, ROUTED     w
//                        -> c16 h bf16 [1x32], c17 gb, c18 ub, c19 g|u raw (2 tiles) f32 [1x32]
//   9     MV_RS8         c0 in0 [16x32] bf16 and c1 in1 [32x32] bf16 streamed by k08_dram_reader.cpp;   Kt, Nt, BCT, NXT  inv_n, eps
//                        optional c2 X[NXT] f32 (mHC stats) -> c16 [16x32] f32 per n-tile (every row = total)
//  10     ENGRAM_GATE    c0 h[NC*NT], c1 key[NC*NT], c2 w[NC*NT], c3 v[NT] f32               NT, NC         inv_n, eps, sdim, clamp
//                        -> c17 gates f32 (tile 5: vector 2c = gate_c, 2c+1 = dot_c) -> c16 out[NC*NT] bf16
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "../dmk/u2d_fp32.hpp"
#include "sops_sfpu.hpp"

#ifndef K08_OP
#define K08_OP 0
#endif

// SOPS(base, fn, args...): run sops::fn(args...) once on the SFPU with the Dst base at tile `base` (MATH thread only:
// the whole call, lambdas included, vanishes from the UNPACK and PACK builds, where sops:: does not exist)
#define SOPS(...) MATH((sops::run(__VA_ARGS__)))
#define SOPS_INIT() MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {})))

ALWI void pack_range(uint32_t cb, uint32_t first_dst, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(first_dst + i, cb);
    }
}

void kernel_main() {
#if K08_OP == 0
    // ---------------------------------------------------------------- PROBE
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    SOPS_INIT();
    cb_wait_front(0, 1);
    cb_reserve_back(16, 4);
    tile_regs_acquire();
    dmk_copy_fp32(0, 0, 0);
    SOPS(0, sops::probe);
    tile_regs_commit();
    tile_regs_wait();
    pack_range(16, 1, 4);
    tile_regs_release();
    cb_push_back(16, 4);
    cb_pop_front(0, 1);

#elif K08_OP == 1
    // ---------------------------------------------------------------- RMSNORM (dense, NT <= 6)
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    static_assert(NT >= 1 && NT <= 6, "RMSNORM: x tiles + w tile + scratch tile 7 must fit the 8-tile full-sync Dst");
    const uint32_t inv_n = get_arg_val<uint32_t>(0), eps = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    SOPS_INIT();
    cb_wait_front(0, NT);
    cb_wait_front(1, NT);
    cb_reserve_back(16, NT);
    cb_reserve_back(17, 1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < NT; ++t) {
        dmk_copy_fp32(0, t, t);
    }
    SOPS(0, sops::rmsnorm_stats, NT, inv_n, eps);
    for (uint32_t t = 0; t < NT; ++t) {
        dmk_copy_fp32(1, t, NT);
        SOPS(0, sops::rmsnorm_apply, t, NT);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format<true>(16);
    pack_range(16, 0, NT);
    pack_reconfig_data_format<true>(17);
    pack_tile(7, 17);
    tile_regs_release();
    cb_push_back(16, NT);
    cb_push_back(17, 1);
    cb_pop_front(0, NT);
    cb_pop_front(1, NT);

#elif K08_OP == 2
    // ---------------------------------------------------------------- HC_PRE
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    const uint32_t p0 = get_arg_val<uint32_t>(0), p1 = get_arg_val<uint32_t>(1), p2 = get_arg_val<uint32_t>(2),
                   p3 = get_arg_val<uint32_t>(3);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    SOPS_INIT();
    cb_wait_front(0, 4 * NT);
    for (uint32_t t = 0; t < NT; ++t) {
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; ++c) {
            dmk_copy_fp32(0, c * NT + t, c);
        }
        SOPS(0, sops::hc_pre, p0, p1, p2, p3);
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
    cb_pop_front(0, 4 * NT);

#elif K08_OP == 3
    // ---------------------------------------------------------------- HC_POST
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    uint32_t a[20];
    for (uint32_t i = 0; i < 20; ++i) {
        a[i] = get_arg_val<uint32_t>(i);
    }
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    SOPS_INIT();
    cb_wait_front(0, NT);
    cb_wait_front(1, 4 * NT);
    cb_reserve_back(16, 4 * NT);
    for (uint32_t t = 0; t < NT; ++t) {
        tile_regs_acquire();
        dmk_copy_fp32(0, t, 0);
        for (uint32_t i = 0; i < 4; ++i) {
            dmk_copy_fp32(1, i * NT + t, 1 + i);
        }
        // destination copies 0..2 -> Dst 5..7, copy 3 in place over x (Dst 0) last
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t out = (j < 3) ? 5 + j : 0;
            SOPS(0, sops::hc_post, out, a[j], a[4 + j], a[8 + j], a[12 + j], a[16 + j]);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(5, 16, 0 * NT + t);
        pack_tile<true>(6, 16, 1 * NT + t);
        pack_tile<true>(7, 16, 2 * NT + t);
        pack_tile<true>(0, 16, 3 * NT + t);
        tile_regs_release();
    }
    cb_push_back(16, 4 * NT);
    cb_pop_front(0, NT);
    cb_pop_front(1, 4 * NT);

#elif K08_OP == 4
    // ---------------------------------------------------------------- SINKHORN (quad planes)
    constexpr uint32_t NB = get_compile_time_arg_val(0);
    constexpr uint32_t NV = get_compile_time_arg_val(1);
    constexpr uint32_t ITERS = get_compile_time_arg_val(2);
    uint32_t P[28];
    for (uint32_t i = 0; i < 28; ++i) {
        P[i] = get_arg_val<uint32_t>(i);
    }
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    SOPS_INIT();
    cb_wait_front(0, 6 * NB);
    cb_reserve_back(16, 6 * NB);
    for (uint32_t b = 0; b < NB; ++b) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 6; ++i) {
            dmk_copy_fp32(0, 6 * b + i, i);
        }
        SOPS(0, sops::sinkhorn, NV, ITERS, (const uint32_t*)P);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 6; ++i) {
            pack_tile<true>(i, 16, 6 * b + i);
        }
        tile_regs_release();
    }
    cb_push_back(16, 6 * NB);
    cb_pop_front(0, 6 * NB);

#elif K08_OP == 5
    // ---------------------------------------------------------------- ROUTER (S core)
    const uint32_t eps = get_arg_val<uint32_t>(0), rscale = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    cb_wait_front(0, 1);
    cb_wait_front(1, 1);
    tile_regs_acquire();
    dmk_copy_fp32(0, 0, 0);
    dmk_copy_fp32(1, 0, 1);
    softplus_tile_init();
    softplus_tile(0, 0x3F800000u, 0x3F800000u, 0x41A00000u);   // beta 1, 1/beta 1, threshold 20 (M:817 F.softplus)
    sqrt_tile_init();
    sqrt_tile(0);
    add_binary_tile_init();
    add_binary_tile(0, 1, 1);                                     // Dst1 = s + bias (selection key), Dst0 = s
    tile_regs_commit();
    cb_reserve_back(16, 1);
    cb_reserve_back(17, 1);
    tile_regs_wait();
    pack_tile(0, 16);
    pack_tile(1, 17);
    tile_regs_release();
    cb_push_back(16, 1);
    cb_push_back(17, 1);
    cb_pop_front(0, 1);
    cb_pop_front(1, 1);
    // BRISC selects the top 6 of key (integer keys, lowest index on ties) and gathers s[idx] into c2
    copy_init(2);
    SOPS_INIT();
    cb_wait_front(2, 1);
    tile_regs_acquire();
    dmk_copy_fp32(2, 0, 0);
    SOPS(0, sops::router_renorm, eps, rscale);
    tile_regs_commit();
    cb_reserve_back(18, 1);
    tile_regs_wait();
    pack_tile(0, 18);
    tile_regs_release();
    cb_push_back(18, 1);
    cb_pop_front(2, 1);

#elif K08_OP == 6
    // ---------------------------------------------------------------- ROPE
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t INVERSE = get_compile_time_arg_val(1);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    SOPS_INIT();
    cb_wait_front(0, NT);
    cb_wait_front(1, NT);
    cb_wait_front(2, NT);
    cb_reserve_back(16, NT);
    for (uint32_t t = 0; t < NT; ++t) {
        tile_regs_acquire();
        dmk_copy_fp32(0, t, 0);
        dmk_copy_fp32(1, t, 1);
        dmk_copy_fp32(2, t, 2);
        SOPS(0, sops::rope<INVERSE != 0>);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, 16, t);
        tile_regs_release();
    }
    cb_push_back(16, NT);
    cb_pop_front(0, NT);
    cb_pop_front(1, NT);
    cb_pop_front(2, NT);

#elif K08_OP == 7
    // ---------------------------------------------------------------- SWIGLU (dense / tiny)
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t ROUTED = get_compile_time_arg_val(1);
    constexpr uint32_t TINY = get_compile_time_arg_val(2);
    const uint32_t w = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    SOPS_INIT();
    cb_wait_front(0, NT);
    cb_wait_front(1, NT);
    cb_reserve_back(16, NT);
    cb_reserve_back(17, NT);
    cb_reserve_back(18, NT);
    for (uint32_t t = 0; t < NT; ++t) {
        tile_regs_acquire();
        dmk_copy_fp32(0, t, 0);
        dmk_copy_fp32(1, t, 1);
        SOPS(0, sops::swiglu<ROUTED != 0>, w, TINY);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format<true>(16);
        pack_tile<true>(0, 16, t);
        pack_reconfig_data_format<true>(17);
        pack_tile<true>(2, 17, t);
        pack_tile<true>(3, 18, t);
        tile_regs_release();
    }
    cb_push_back(16, NT);
    cb_push_back(17, NT);
    cb_push_back(18, NT);
    cb_pop_front(0, NT);
    cb_pop_front(1, NT);

#elif K08_OP == 8
    // ---------------------------------------------------------------- SWIGLU_PAIR (full-K w1/w3 n-tile pair, HiFi3)
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t ROUTED = get_compile_time_arg_val(1);
    const uint32_t w = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_block_init(0, 1, 1, 1, 1, Kt);
    cb_wait_front(0, Kt);
    cb_wait_front(1, Kt);
    cb_wait_front(2, Kt);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < Kt; ++kt) {
        matmul_block(0, 1, kt, kt, 0, 1, 1, 1, Kt);
    }
    for (uint32_t kt = 0; kt < Kt; ++kt) {
        matmul_block(0, 2, kt, kt, 1, 1, 1, 1, Kt);
    }
    SOPS_INIT();
    // raw fp32 g / u -> Dst 4 / 5 (evidence), then SwiGLU in place
    SOPS(0, []() {
        for (int k = 0; k < 32; k++) {
            sfpi::dst_reg[4 * sops::TILE + k] = sfpi::vFloat(sfpi::dst_reg[k]);
            sfpi::dst_reg[5 * sops::TILE + k] = sfpi::vFloat(sfpi::dst_reg[sops::TILE + k]);
        }
    });
    SOPS(0, sops::swiglu<ROUTED != 0>, w, 0u);
    tile_regs_commit();
    cb_reserve_back(16, 1);
    cb_reserve_back(17, 1);
    cb_reserve_back(18, 1);
    cb_reserve_back(19, 2);
    tile_regs_wait();
    pack_reconfig_data_format<true>(16);
    pack_tile(0, 16);
    pack_reconfig_data_format<true>(17);
    pack_tile(2, 17);
    pack_tile(3, 18);
    pack_tile(4, 19);
    pack_tile(5, 19);
    tile_regs_release();
    cb_push_back(16, 1);
    cb_push_back(17, 1);
    cb_push_back(18, 1);
    cb_push_back(19, 2);
    cb_pop_front(0, Kt);
    cb_pop_front(1, Kt);
    cb_pop_front(2, Kt);

#elif K08_OP == 9
    // ---------------------------------------------------------------- MV_RS8 (residue-spread split-HiFi2 matvec)
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t BCT = get_compile_time_arg_val(2);
    constexpr uint32_t NXT = get_compile_time_arg_val(3);   // > 0: mHC stats over NXT dense X tiles (c2), scale = rinv
    static_assert(Nt % BCT == 0 && BCT <= 6, "BCT accumulators + stats tiles must fit the 8-tile Dst");
    const uint32_t inv_n = get_arg_val<uint32_t>(0), eps = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    cb_reserve_back(16, Nt);
    for (uint32_t n0 = 0; n0 < Nt; n0 += BCT) {
        tile_regs_acquire();
        if constexpr (NXT > 0) {
            // rinv = rsqrt(sum_x x^2 * inv_n + eps) over every X tile (tile order) -> Dst 7 vector 1 (lane-broadcast)
            reconfig_full_operand_srca(2);
            copy_init(2);
            SOPS_INIT();
            if (n0 == 0) {
                cb_wait_front(2, NXT);
            }
            for (uint32_t t = 0; t < NXT; ++t) {
                dmk_copy_fp32(2, t, 6);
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
                sfpi::dst_reg[7 * sops::TILE + 1] = sops::rsqrt(tot * sops::f32c(inv_n_bits) + sops::f32c(eps_bits));
            }, inv_n, eps);
            reconfig_full_operand<SrcOrder::Reverse>(0, 1);
        }
        matmul_block_init(0, 1, 0, BCT, 1, 1);
        for (uint32_t kt = 0; kt < Kt; ++kt) {
            cb_wait_front(0, 1);
            cb_wait_front(1, BCT);
            matmul_block(0, 1, 0, 0, 0, 0, BCT, 1, 1);
            cb_pop_front(0, 1);
            cb_pop_front(1, BCT);
        }
        SOPS_INIT();
        for (uint32_t j = 0; j < BCT; ++j) {
            SOPS(0, sops::rs8_rowsum, (int)(j * sops::TILE), NXT > 0 ? 7 * sops::TILE + 1 : -1);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < BCT; ++j) {
            pack_tile<true>(j, 16, n0 + j);
        }
        if constexpr (NXT > 0) {
            if (n0 == 0) {
                pack_tile<true>(7, 17, 0);
            }
        }
        tile_regs_release();
    }
    cb_push_back(16, Nt);
    if constexpr (NXT > 0) {
        cb_push_back(17, 1);
        cb_pop_front(2, NXT);
    }

#elif K08_OP == 10
    // ---------------------------------------------------------------- ENGRAM_GATE (two phases)
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t NC = get_compile_time_arg_val(1);
    static_assert(NC <= 4, "gates of NC copies live in Dst 4/5");
    const uint32_t inv_n = get_arg_val<uint32_t>(0), eps = get_arg_val<uint32_t>(1), sdim = get_arg_val<uint32_t>(2),
                   clampv = get_arg_val<uint32_t>(3);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    SOPS_INIT();
    cb_wait_front(0, NC * NT);
    cb_wait_front(1, NC * NT);
    cb_wait_front(2, NC * NT);
    cb_wait_front(3, NT);
    // phase 1: statistics + gates
    tile_regs_acquire();
    for (uint32_t c = 0; c < NC; ++c) {
        for (uint32_t t = 0; t < NT; ++t) {
            dmk_copy_fp32(0, c * NT + t, 0);
            dmk_copy_fp32(1, c * NT + t, 1);
            dmk_copy_fp32(2, c * NT + t, 2);
            SOPS(0, sops::engram_accum, c, t == 0 ? 1u : 0u);
        }
    }
    for (uint32_t c = 0; c < NC; ++c) {
        SOPS(0, sops::engram_gate, c, inv_n, eps, sdim, clampv);
    }
    tile_regs_commit();
    cb_reserve_back(17, 1);
    tile_regs_wait();
    pack_reconfig_data_format<true>(17);
    pack_tile(5, 17);
    tile_regs_release();
    cb_push_back(17, 1);
    // phase 2: X[c] = rne_bf16(h + gate_c * v); the gate bits come back through L1 (UNPACK reads, mailboxes MATH/PACK)
    cb_wait_front(17, 1);
    uint32_t gates[4] = {0, 0, 0, 0};
    for (uint32_t c = 0; c < NC; ++c) {
        gates[c] = read_tile_value(17, 0, 64 * c);
    }
    (void)gates;
    pack_reconfig_data_format<true>(16);
    cb_reserve_back(16, NC * NT);
    for (uint32_t c = 0; c < NC; ++c) {
        for (uint32_t t = 0; t < NT; ++t) {
            tile_regs_acquire();
            dmk_copy_fp32(0, c * NT + t, 0);
            dmk_copy_fp32(3, t, 1);
            SOPS(0, sops::engram_apply, gates[c]);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, 16, c * NT + t);
            tile_regs_release();
        }
    }
    cb_push_back(16, NC * NT);
    cb_pop_front(0, NC * NT);
    cb_pop_front(1, NC * NT);
    cb_pop_front(2, NC * NT);
    cb_pop_front(3, NT);
#endif
}
