// mk41 k05_mx_decode_cards: fused decode expert-phase kernel on the 54 c04_plan.json consumer cores per chip.
//
// Executes the complete single-token decode expert phase (DESIGN.md §4.3 P20, §4.4):
//   1. w13 phase: each of the 54 workers (24 W + 20 A + 9 SPARE + 1 Q) decodes all 320 MX tiles of w1[k_pick, j_pair]
//      (0..159) and w3[k_pick, j_pair] (160..319) in a single uninterrupted K2 decode_unit call into CB_DEC, then
//      accumulates g = x @ W1^T and u = x @ W3^T in fp32 Dst at HiFi3 across opposite Dst halves.
//   2. SwiGLU + router scale: on TRISC SFPU, gb = rne_bf16(g), ub = rne_bf16(u), g' = min(gb, 10), u' = clamp(ub, -10, 10),
//      h = rne_bf16(silu(g') * u' * w_k) -> CB_H_OUT (64 B bf16 [1x32] tile), plus gb -> CB_GB, ub -> CB_UB mirrors.
//   3. h broadcast + overlapped w2 K2 decode: BRISC writes its 64 B h[k_pick, j_pair] tile into the double-buffered
//      CB_H_BCAST slot on all 54 consumer cores and increments W_H_ARR. Simultaneously, TRISC decodes all 6 * w2_tiles
//      (162 or 108 tiles) of w2 across all 6 active experts in a single uninterrupted decode_unit call into CB_DEC_W2.
//   4. w2 matvec phase: each worker owns nn in {2, 3} output n-tiles (52 cores x 3 + 2 cores x 2 = 160 output tiles = 5120 cols).
//      For each of the 6 active experts e_pick in 0..5, TRISC computes y_e[0..nn-1] = h[e_pick, 0..8] @ W2_e^T in fp32
//      Dst at HiFi3 -> CB_W2_PART in one continuous loop without reconfiguration stalls.
//   5. Ascending-expert + shared-expert reduction: TRISC sums the 6 routed expert partials in ascending expert order
//      (((((y_0 + y_1) + y_2) + y_3) + y_4) + y_5) + y_sh on the fp32 SFPU -> CB_Y_OUT (nn fp32 [1x32] tiles);
//      BRISC writes the nn output tiles to DRAM y_out[w2_out_idx[0..nn-1]].
//   6. Dual-NoC concurrent resident prefetch: on the 24 W-cores (2 per DRAM bank b in 0..11), the 314 pages x 2048 B =
//      643,072 B/W-core (15.43 MB/chip) resident prefetch is split across both NoCs and DM RISCs: BRISC (NOC_1) streams
//      the first 327,680 B in 8 KB bursts during the w13/w2 compute windows into OFF_RES_RING[0..32KB], while NCRISC
//      (NOC_0) streams the remaining 315,392 B in 8 KB bursts into OFF_RES_RING[32..64KB] after pushing the MX pages.
#include <cstdint>

#ifndef MX_NO_GU_RNE
#define MX_NO_GU_RNE 0      // 1 = NEGATIVE CONTROL: skip rne_bf16(g) and rne_bf16(u) before SwiGLU clamps
#endif
#ifndef MX_REV_EXPERT_SUM
#define MX_REV_EXPERT_SUM 0 // 1 = NEGATIVE CONTROL: sum routed experts in reverse order 5..0 instead of ascending 0..5
#endif

#ifndef MX_TRACED
#define MX_TRACED 0         // 1 = runs inside the engine's decode trace (see the block below)
#endif

// MX_TRACED: the arena is only valid while this program runs, so everything that must survive lives in persistent L1
// blocks named by runtime args: RT_SH_ADDR = this core's schedule, RT_MX_ADDR = per-layer control (6 slot addresses, then
// 6 routing weight bits, written by the host before each replay), RT_DUMP_ADDR = sync words. x is row 0 of a bf16 tile
// tensor, y goes to row 0 of an fp32 tile tensor. One iteration, no shared expert, no prefetch, no dump.
#if MX_TRACED
#define MX_SCHED_ADDR(arena) get_arg_val<uint32_t>(RT_SH_ADDR)
#define MX_SYNC_ADDR(arena) get_arg_val<uint32_t>(RT_DUMP_ADDR)
#else
#define MX_SCHED_ADDR(arena) ((arena) + OFF_SCHED)
#define MX_SYNC_ADDR(arena) ((arena) + OFF_SYNC)
#endif

namespace mx_exp {

constexpr uint32_t CB_STAGE   = 0,  OFF_STAGE   = 0,      PG_STAGE   = 576,  NP_STAGE   = 512;  // 294912 B
constexpr uint32_t CB_SC      = 1,  OFF_SC      = 294912, PG_SC      = 32,   NP_SC      = 640;  // 20480 B (2x320)
constexpr uint32_t CB_DEC     = 2,  OFF_DEC     = 315392, PG_DEC     = 1088, NP_DEC     = 320;  // 348160 B (w1 + w3)
constexpr uint32_t CB_SC_W2   = 3,  OFF_SC_W2   = 663552, PG_SC_W2   = 32,   NP_SC_W2   = 324;  // 10368 B (2x162 = 3x108)
constexpr uint32_t CB_DEC_W2  = 4,  OFF_DEC_W2  = 673920, PG_DEC_W2  = 1088, NP_DEC_W2  = 324;  // 352512 B (2x162 = 3x108)
constexpr uint32_t CB_X       = 5,  OFF_X       = 1026432, PG_X       = 64,   NP_X       = 160;  // 10240 B
constexpr uint32_t CB_PART    = 6,  OFF_PART    = 1036672, PG_PART    = 128,  NP_PART    = 4;    // 512 B (u2d fp32)
constexpr uint32_t CB_G       = 7,  OFF_G       = 1037184, PG_G       = 128,  NP_G       = 2;    // 256 B (u2d fp32)
constexpr uint32_t CB_U       = 8,  OFF_U       = 1037440, PG_U       = 128,  NP_U       = 2;    // 256 B (u2d fp32)
constexpr uint32_t CB_GB      = 9,  OFF_GB      = 1037696, PG_GB      = 128,  NP_GB      = 2;    // 256 B
constexpr uint32_t CB_UB      = 10, OFF_UB      = 1037952, PG_UB      = 128,  NP_UB      = 2;    // 256 B
constexpr uint32_t CB_H_OUT   = 11, OFF_H_OUT   = 1038208, PG_H_OUT   = 64,   NP_H_OUT   = 2;    // 128 B
constexpr uint32_t CB_H_BCAST = 12, OFF_H_BCAST = 1038336, PG_H_BCAST = 64,   NP_H_BCAST = 128;  // 8192 B (2 x 64 double-buffered)
constexpr uint32_t CB_W2_PART = 13, OFF_W2_PART = 1046528, PG_W2_PART = 128,  NP_W2_PART = 18;   // 2304 B (u2d fp32)
constexpr uint32_t CB_SH_IN   = 14, OFF_SH_IN   = 1048832, PG_SH_IN   = 128,  NP_SH_IN   = 4;    // 512 B (u2d fp32)
constexpr uint32_t CB_Y_OUT   = 15, OFF_Y_OUT   = 1049344, PG_Y_OUT   = 128,  NP_Y_OUT   = 4;    // 512 B

constexpr uint32_t OFF_SCHED    = 1049856, SZ_SCHED    = 8192;
constexpr uint32_t OFF_SYNC     = 1058048, SZ_SYNC     = 256;
constexpr uint32_t OFF_RES_RING = 1058304, SZ_RES_RING = 65536;
constexpr uint32_t ARENA_BYTES  = 1123840;

constexpr uint32_t W_H_ARR      = 0;
constexpr uint32_t W_ITER_ARR   = 1;
constexpr uint32_t W_ITER_GO    = 2;
constexpr uint32_t W_NC_RES_BYTES = 3;
constexpr uint32_t W_NC_RES_CHK   = 4;
constexpr uint32_t W_NC_RES_DONE  = 5;
constexpr uint32_t W_DONE_BR    = 10, W_DONE_NC = 11, W_DONE_TR0 = 12, W_DONE_TR1 = 13, W_DONE_TR2 = 14;
constexpr uint32_t W_UNITS_TR2  = 15, W_TILES_TR2 = 16, W_STAGE_BAD = 17, W_RES_BYTES = 18, W_RES_CHK = 19;
constexpr uint32_t W_DIAG       = 20;
constexpr uint32_t W_STAMP      = 24;   // [24]=nc_t0, [25]=nc_t1, [26]=br_t0, [27]=br_t1, [28]=tr2_t0, [29]=tr2_t1, [30]=tr2_dt, [31]=br_dt
constexpr uint32_t DONE_MAGIC   = 0x600DF00Du;
constexpr uint32_t N_WORKERS    = 54;
constexpr uint32_t STRIDE_W13   = 8;
constexpr uint32_t STRIDE_W2    = 8;

constexpr uint32_t RT_W_IDX     = 0;
constexpr uint32_t RT_ARENA     = 1;
constexpr uint32_t RT_MX_ADDR   = 2;
constexpr uint32_t RT_X_ADDR    = 3;
constexpr uint32_t RT_SH_ADDR   = 4;
constexpr uint32_t RT_Y_ADDR    = 5;
constexpr uint32_t RT_DUMP_ADDR = 6;
constexpr uint32_t RT_RES_ADDR  = 7;
constexpr uint32_t RT_DEADMAN   = 8;
constexpr uint32_t RT_XY0       = 9;

}  // namespace mx_exp

inline __attribute__((always_inline)) uint32_t read_wall_clock_lo() {
    volatile uint32_t tt_reg_ptr* clk_lo = reinterpret_cast<volatile uint32_t tt_reg_ptr*>(0xFFB121F0u);
    return *clk_lo;
}

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_api.h"
#include "../dmk/u2d_fp32.hpp"
#include "mx_k2.hpp"
#include "../smallops/sops_sfpu.hpp"

using namespace mx_exp;

#define SOPS(...) MATH((sops::run(__VA_ARGS__)))
#define SOPS_INIT() MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {})))

namespace {

#ifdef TRISC_MATH
inline void exp_swiglu_vec(int k, sfpi::vFloat w) {
#if MX_NO_GU_RNE
    sfpi::vFloat gb = sfpi::dst_reg[k];
    sfpi::vFloat ub = sfpi::dst_reg[sops::TILE + k];
#else
    sfpi::vFloat gb = sops::rne_bf16(sfpi::dst_reg[k]);
    sfpi::vFloat ub = sops::rne_bf16(sfpi::dst_reg[sops::TILE + k]);
#endif
    sfpi::dst_reg[2 * sops::TILE + k] = gb;
    sfpi::dst_reg[3 * sops::TILE + k] = ub;
    sfpi::vFloat g = sfpi::min(gb, 10.0f);
    sfpi::vFloat u = sfpi::clamp(ub, -10.0f, 10.0f);
    sfpi::vFloat sl = g * sops::sigmoid(g);
    sfpi::vFloat h = (sl * u) * w;
    sfpi::vFloat hb = sops::rne_bf16(h);
    sfpi::dst_reg[k] = hb;
}

inline void exp_swiglu(uint32_t w_bits) {
    sops::load_recip_consts();
    const sfpi::vFloat w = sops::f32c(w_bits);
    exp_swiglu_vec(0, w);
    exp_swiglu_vec(1, w);
    exp_swiglu_vec(8, w);
    exp_swiglu_vec(9, w);
}

inline void exp_sum4_vec(int k) {
    sfpi::vFloat acc = sfpi::vFloat(sfpi::dst_reg[k]);
    acc = acc + sfpi::vFloat(sfpi::dst_reg[sops::TILE + k]);
    acc = acc + sfpi::vFloat(sfpi::dst_reg[2 * sops::TILE + k]);
    acc = acc + sfpi::vFloat(sfpi::dst_reg[3 * sops::TILE + k]);
    sfpi::dst_reg[k] = acc;
}

inline void exp_sum4() {
    exp_sum4_vec(0);
    exp_sum4_vec(1);
    exp_sum4_vec(8);
    exp_sum4_vec(9);
}

inline void exp_sum_tail_vec(int k, uint32_t has_sh) {
    sfpi::vFloat acc = sfpi::vFloat(sfpi::dst_reg[k]);
    acc = acc + sfpi::vFloat(sfpi::dst_reg[sops::TILE + k]);
    acc = acc + sfpi::vFloat(sfpi::dst_reg[2 * sops::TILE + k]);
    if (has_sh) {
        acc = acc + sfpi::vFloat(sfpi::dst_reg[3 * sops::TILE + k]);
    }
    sfpi::dst_reg[k] = acc;
}

inline void exp_sum_tail(uint32_t has_sh) {
    exp_sum_tail_vec(0, has_sh);
    exp_sum_tail_vec(1, has_sh);
    exp_sum_tail_vec(8, has_sh);
    exp_sum_tail_vec(9, has_sh);
}
#endif

inline void run_swiglu(uint32_t w_bits) {
    cb_wait_front(CB_G, 1);
    cb_wait_front(CB_U, 1);
    tile_regs_acquire();
    reconfig_full_operand_srca(CB_G);
    copy_init(CB_G);
    dmk_copy_fp32(CB_G, 0, 0);
    dmk_copy_fp32(CB_U, 0, 1);
    SOPS_INIT();
    SOPS(0, exp_swiglu, w_bits);
    tile_regs_commit();
    cb_pop_front(CB_G, 1);
    cb_pop_front(CB_U, 1);

    cb_reserve_back(CB_H_OUT, 1);
    cb_reserve_back(CB_GB, 1);
    cb_reserve_back(CB_UB, 1);
    tile_regs_wait();
    pack_reconfig_data_format<true>(CB_H_OUT);
    pack_tile<true>(0, CB_H_OUT, 0);
    pack_reconfig_data_format<true>(CB_GB);
    pack_tile<true>(2, CB_GB, 0);
    pack_tile<true>(3, CB_UB, 0);
    tile_regs_release();
    cb_push_back(CB_H_OUT, 1);
    cb_push_back(CB_GB, 1);
    cb_push_back(CB_UB, 1);
}

inline void reduce_experts_w2(uint32_t nn, uint32_t has_shared) {
    cb_wait_front(CB_W2_PART, 18);
    cb_reserve_back(CB_Y_OUT, 4);
#if MX_REV_EXPERT_SUM
    constexpr uint32_t k0 = 5, k1 = 4, k2 = 3, k3 = 2, k4 = 1, k5 = 0;
#else
    constexpr uint32_t k0 = 0, k1 = 1, k2 = 2, k3 = 3, k4 = 4, k5 = 5;
#endif
    reconfig_full_operand_srca(CB_W2_PART);
    copy_init(CB_W2_PART);
    SOPS_INIT();
    pack_reconfig_data_format<true>(CB_Y_OUT);
    for (uint32_t j = 0; j < nn; ++j) {
        // Pass 1: sum first 4 experts into CB_PART[0]
        tile_regs_acquire();
        dmk_copy_fp32(CB_W2_PART, k0 * 3 + j, 0);
        dmk_copy_fp32(CB_W2_PART, k1 * 3 + j, 1);
        dmk_copy_fp32(CB_W2_PART, k2 * 3 + j, 2);
        dmk_copy_fp32(CB_W2_PART, k3 * 3 + j, 3);
        SOPS(0, exp_sum4);
        tile_regs_commit();
        cb_reserve_back(CB_PART, 1);
        tile_regs_wait();
        pack_tile<true>(0, CB_PART, 0);
        tile_regs_release();
        cb_push_back(CB_PART, 1);

        // Pass 2: add experts 4, 5 and optional shared expert -> CB_Y_OUT[j]
        cb_wait_front(CB_PART, 1);
        tile_regs_acquire();
        dmk_copy_fp32(CB_PART, 0, 0);
        dmk_copy_fp32(CB_W2_PART, k4 * 3 + j, 1);
        dmk_copy_fp32(CB_W2_PART, k5 * 3 + j, 2);
        if (has_shared) {
            dmk_copy_fp32(CB_SH_IN, j, 3);
        }
        SOPS(0, exp_sum_tail, has_shared);
        tile_regs_commit();
        cb_pop_front(CB_PART, 1);
        tile_regs_wait();
        pack_tile<true>(0, CB_Y_OUT, j);
        tile_regs_release();
    }
    cb_pop_front(CB_W2_PART, 18);
    cb_push_back(CB_Y_OUT, 4);
}

}  // namespace

void kernel_main() {
    const uint32_t arena = get_arg_val<uint32_t>(RT_ARENA);
    const volatile uint32_t tt_l1_ptr* sched =
        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(MX_SCHED_ADDR(arena));
    volatile uint32_t tt_l1_ptr* sync =
        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(MX_SYNC_ADDR(arena));

#if MX_TRACED
    const uint32_t w_bits =
        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_arg_val<uint32_t>(RT_MX_ADDR))[6 + sched[0]];
#else
    const uint32_t w_bits     = sched[2];
#endif
    const uint32_t nn         = sched[3];
    const uint32_t has_shared = sched[4];
    const uint32_t n_iters    = sched[11];
    const uint32_t w2_tiles   = 9 * nn;
    const uint32_t w2_total   = 6 * w2_tiles;

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_DEC, CB_G);
    mx::K2State st_w13, st_w2;
    mx::k2_state_init<CB_SC>(st_w13, NP_STAGE);
    mx::k2_state_init<CB_SC_W2>(st_w2, NP_STAGE);

    cb_wait_front(CB_X, NP_X);
    if (has_shared) {
        cb_wait_front(CB_SH_IN, 4);
    }

    uint32_t t0 = 0;
    for (uint32_t it = 0; it < n_iters; ++it) {
        if ((n_iters == 1 && it == 0) || (n_iters > 1 && it == 1)) {
            ckernel::tensix_sync();
            t0 = read_wall_clock_lo();
        }
        // 1. Decode all 320 tiles of w1 (0..159) and w3 (160..319) in one uninterrupted pipeline
        mx::decode_unit<CB_STAGE, CB_DEC>(st_w13, 320, 4);

        // 2. Matvec w1 -> CB_G (Dst half 0) and w3 -> CB_U (Dst half 1, overlapped with packing CB_G)
        reconfig_full_operand<SrcOrder::Reverse>(CB_X, CB_DEC);
        mx::mm_init<ckernel::MathFidelity::HiFi3>(CB_X, CB_DEC, 1, 1, 1, 160);
        pack_reconfig_data_format<true>(CB_G);
        cb_wait_front(CB_DEC, 320);
        cb_reserve_back(CB_G, 1);
        cb_reserve_back(CB_U, 1);

        tile_regs_acquire();
        for (uint32_t k = 0; k < 160; ++k) {
            mx::mm_block<ckernel::MathFidelity::HiFi3>(CB_X, CB_DEC, k, k, 0, 1, 1, 160);
        }
        tile_regs_commit();

        tile_regs_acquire();
        for (uint32_t k = 0; k < 160; ++k) {
            mx::mm_block<ckernel::MathFidelity::HiFi3>(CB_X, CB_DEC, k, 160 + k, 0, 1, 1, 160);
        }
        tile_regs_commit();
        cb_pop_front(CB_DEC, 320);
        cb_pop_front(CB_SC, 320);

        tile_regs_wait();
        pack_tile<true>(0, CB_G, 0);
        tile_regs_release();
        cb_push_back(CB_G, 1);

        tile_regs_wait();
        pack_tile<true>(0, CB_U, 0);
        tile_regs_release();
        cb_push_back(CB_U, 1);

        // 3. SwiGLU(g, u) * w_k -> CB_H_OUT (64 B bf16) + CB_GB + CB_UB
        run_swiglu(w_bits);

        // 4. Overlap K2 decode of all 6 w2 experts (162 or 108 tiles) with BRISC's 54-core h broadcast!
        st_w2.stage_pos = st_w13.stage_pos;
        mx::decode_unit<CB_STAGE, CB_DEC_W2>(st_w2, w2_total, 4);
        st_w13.stage_pos = st_w2.stage_pos;

        // 5. Wait for all 54 h tiles in CB_H_BCAST and run w2 across all 6 active experts without reconfig stalls
        cb_wait_front(CB_H_BCAST, 64);
        cb_wait_front(CB_DEC_W2, w2_total);
        cb_reserve_back(CB_W2_PART, 18);
        reconfig_full_operand<SrcOrder::Reverse>(CB_H_BCAST, CB_DEC_W2);
        mx::mm_init<ckernel::MathFidelity::HiFi3>(CB_H_BCAST, CB_DEC_W2, 1, 1, 1, 1);
        pack_reconfig_data_format<true>(CB_W2_PART);
        for (uint32_t e_pick = 0; e_pick < 6; ++e_pick) {
            const uint32_t e_base = e_pick * w2_tiles;
            tile_regs_acquire();
            for (uint32_t j = 0; j < nn; ++j) {
                const uint32_t base = e_base + j * 9;
                for (uint32_t k = 0; k < 9; ++k) {
                    mx::mm_block<ckernel::MathFidelity::HiFi3>(CB_H_BCAST, CB_DEC_W2, e_pick * 9 + k, base + k, j, 1, 1, 1);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < nn; ++j) {
                pack_tile<true>(j, CB_W2_PART, e_pick * 3 + j);
            }
            tile_regs_release();
        }
        cb_pop_front(CB_DEC_W2, w2_total);
        cb_pop_front(CB_SC_W2, w2_total);
        cb_pop_front(CB_H_BCAST, 64);
        cb_push_back(CB_W2_PART, 18);

        // 6. Sum the 6 routed experts in ascending order + optional shared expert -> CB_Y_OUT
        reduce_experts_w2(nn, has_shared);
    }
    ckernel::tensix_sync();
    const uint32_t t1 = read_wall_clock_lo();
    (void)t0;
    (void)t1;

    cb_pop_front(CB_X, NP_X);
    if (has_shared) {
        cb_pop_front(CB_SH_IN, 4);
    }

#if defined(UCK_CHLKC_UNPACK)
    sync[W_DONE_TR0] = DONE_MAGIC;
#elif defined(UCK_CHLKC_MATH)
    sync[W_DONE_TR1] = DONE_MAGIC;
#elif defined(UCK_CHLKC_PACK)
    sync[W_UNITS_TR2] = st_w13.units + st_w2.units;
    sync[W_TILES_TR2] = st_w13.tiles + st_w2.tiles;
    sync[W_STAMP + 4] = t0;
    sync[W_STAMP + 5] = t1;
    sync[W_STAMP + 6] = t1 - t0;
    sync[W_DONE_TR2]  = DONE_MAGIC;
#endif
}

#else  // ======================================== data movement (BRISC / NCRISC) ========================================
#include "api/dataflow/dataflow_api.h"

using namespace mx_exp;

namespace {

inline uint64_t xy_noc(uint32_t xy, uint32_t addr) {
    return get_noc_addr(xy & 0xFFFFu, xy >> 16, addr);
}

__attribute__((noinline)) bool wait_cnt(volatile tt_l1_ptr uint32_t* sync, uint32_t w, uint32_t target,
                                        uint32_t deadman, uint32_t tag) {
    volatile tt_l1_ptr uint32_t* p = sync + w;
    const uint64_t t0 = get_timestamp();
    uint32_t spins = 0;
    while (static_cast<int32_t>(p[0] - target) < 0) {
        invalidate_l1_cache();
        if ((++spins & 63u) == 0u && get_timestamp() - t0 > deadman) {
            if ((sync[W_DIAG] >> 16) != 0xDEADu) {
                sync[W_DIAG + 1] = w;
                sync[W_DIAG + 2] = target;
                sync[W_DIAG + 3] = p[0];
                sync[W_DIAG]     = 0xDEAD0000u | tag;
            }
            return false;
        }
    }
    return true;
}

struct ResPrefetch {
    uint32_t active;
    uint32_t bank;
    uint32_t dram_base;
    uint32_t total_bytes;
    uint32_t ring_base;
    uint32_t issued_bytes;
    uint32_t head;
    uint32_t tail;
    uint32_t chk;
};

// Non-blocking 4-trid 16 KB bank-local resident prefetch pump: retires completed trids 1..4 and keeps 4 x 16 KB in flight
inline void res_pump_step(ResPrefetch& rp) {
    if (!rp.active) {
        return;
    }
    constexpr uint32_t CHUNK = 16384;
    constexpr uint32_t NB = 4;
    while (rp.tail < rp.head) {
        const uint32_t i = rp.tail & 3u;
        if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, i + 1u)) {
            break;
        }
        invalidate_l1_cache();
        rp.chk ^= *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rp.ring_base + i * CHUNK);
        rp.tail += 1;
    }
    while (rp.issued_bytes < rp.total_bytes && (rp.head - rp.tail) < NB) {
        const uint32_t slot = rp.head & 3u;
        const uint32_t trid = slot + 1u;
        const uint32_t rem = rp.total_bytes - rp.issued_bytes;
        const uint32_t len = rem < CHUNK ? rem : CHUNK;
        const uint64_t src = get_noc_addr_from_bank_id<true>(rp.bank, rp.dram_base + rp.issued_bytes);
        noc_async_read_set_trid(trid);
        noc_async_read(src, rp.ring_base + slot * CHUNK, len);
        rp.issued_bytes += len;
        rp.head += 1;
    }
}

#if defined(COMPILE_FOR_NCRISC)
struct RunEntry {
    uint64_t page_noc;
    uint16_t s0;
    uint16_t cnt;
    uint32_t pad;
};

// 4-trid pipelined MX phase streamer on NOC_0: streams blocks of <= 8 tiles (both scales and nibbles on the same trid
// in 1..4), keeping 4 blocks in flight before retiring the oldest block.
inline void stream_mx_phase(const RunEntry* runs, uint32_t n_runs, uint32_t total_tiles,
                            uint32_t cb_sc, uint32_t st_base, uint32_t st_limit,
                            uint32_t& wr_shadow) {
    constexpr uint32_t EXP_BYTES = 64, NIB_BYTES = 512, SCALE_BYTES = 32, PAGE_NIBS = 4096;
    constexpr uint32_t NB = 4, BLK = 8;

    cb_reserve_back(cb_sc, total_tiles);
    uint32_t sw = get_write_ptr(cb_sc);

    uint32_t f_tiles[NB];
    uint32_t head = 0, tail = 0, inflight = 0;
    uint32_t r_idx = 0, r_off = 0;

    while (r_idx < n_runs || head != tail) {
        if (r_idx < n_runs && (head - tail) < NB) {
            const uint32_t room = (st_limit - wr_shadow) / PG_STAGE;
            const uint32_t cap = BLK < room ? BLK : room;

            uint32_t tr_idx = r_idx, tr_off = r_off, cur_tiles = 0;
            while (tr_idx < n_runs && cur_tiles < cap) {
                const uint32_t rem = runs[tr_idx].cnt - tr_off;
                const uint32_t take = (rem < (cap - cur_tiles)) ? rem : (cap - cur_tiles);
                cur_tiles += take;
                tr_off += take;
                if (tr_off == runs[tr_idx].cnt) {
                    tr_idx += 1;
                    tr_off = 0;
                }
            }

            cb_reserve_back(CB_STAGE, inflight + cur_tiles);
            const uint32_t trid = (head & 3u) + 1u;
            noc_async_read_set_trid(trid);
            while (r_idx < tr_idx || (r_idx == tr_idx && r_off < tr_off)) {
                const uint32_t cnt = runs[r_idx].cnt;
                const uint32_t end_off = (r_idx == tr_idx) ? tr_off : cnt;
                const uint32_t n = end_off - r_off;
                const uint64_t p_noc = runs[r_idx].page_noc;
                const uint32_t s0 = runs[r_idx].s0 + r_off;
                noc_async_read(p_noc + (PAGE_NIBS + SCALE_BYTES * s0), sw, SCALE_BYTES * n);
                sw += SCALE_BYTES * n;
                for (uint32_t j = 0; j < n; ++j) {
                    noc_async_read(p_noc + NIB_BYTES * (s0 + j), wr_shadow + j * PG_STAGE + EXP_BYTES, NIB_BYTES);
                }
                wr_shadow += n * PG_STAGE;
                r_off = end_off;
                if (r_off == cnt) {
                    r_idx += 1;
                    r_off = 0;
                }
            }
            if (wr_shadow == st_limit) {
                wr_shadow = st_base;
            }
            f_tiles[head & 3u] = cur_tiles;
            inflight += cur_tiles;
            head += 1;
            continue;
        }

        const uint32_t i = tail & 3u;
        noc_async_read_barrier_with_trid(i + 1u);
        cb_push_back(CB_STAGE, f_tiles[i]);
        inflight -= f_tiles[i];
        tail += 1;
    }
    cb_push_back(cb_sc, total_tiles);
}
#endif

}  // namespace

#if defined(COMPILE_FOR_NCRISC)
void kernel_main() {
#if MX_TRACED
    constexpr auto x_args  = TensorAccessorArgs<0>();
    const uint32_t arena    = get_arg_val<uint32_t>(RT_ARENA);
    const uint32_t x_addr   = get_arg_val<uint32_t>(RT_X_ADDR);
    const uint32_t res_addr = 0;
    const auto x_tiles  = TensorAccessor(x_args, x_addr);
    const volatile uint32_t tt_l1_ptr* slot_addr =
        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(get_arg_val<uint32_t>(RT_MX_ADDR));
#else
    constexpr auto mx_args = TensorAccessorArgs<0>();
    constexpr auto x_args  = TensorAccessorArgs<mx_args.next_compile_time_args_offset()>();
    constexpr auto sh_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t arena    = get_arg_val<uint32_t>(RT_ARENA);
    const uint32_t mx_addr  = get_arg_val<uint32_t>(RT_MX_ADDR);
    const uint32_t x_addr   = get_arg_val<uint32_t>(RT_X_ADDR);
    const uint32_t sh_addr  = get_arg_val<uint32_t>(RT_SH_ADDR);
    const uint32_t res_addr = get_arg_val<uint32_t>(RT_RES_ADDR);

    const auto mx_pages = TensorAccessor(mx_args, mx_addr);
    const auto x_tiles  = TensorAccessor(x_args, x_addr);
    const auto sh_tiles = TensorAccessor(sh_args, sh_addr);
#endif

    const volatile uint32_t tt_l1_ptr* sched =
        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(MX_SCHED_ADDR(arena));
    volatile uint32_t tt_l1_ptr* sync =
        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(MX_SYNC_ADDR(arena));

    const uint32_t nn         = sched[3];
    const uint32_t has_shared = sched[4];
    const uint32_t n_iters    = sched[11];
    const uint32_t w2_tiles   = 9 * nn;
    const uint32_t w2_total   = 6 * w2_tiles;
    (void)res_addr;

    // 1. Pre-fill CB_STAGE exponent headers to 0x80
    const uint32_t st_base  = get_write_ptr(CB_STAGE);
    const uint32_t st_limit = get_local_cb_interface(CB_STAGE).fifo_limit;
    for (uint32_t p = 0; p < NP_STAGE; ++p) {
        volatile uint32_t tt_l1_ptr* e =
            reinterpret_cast<volatile uint32_t tt_l1_ptr*>(st_base + p * PG_STAGE);
        for (uint32_t w = 0; w < 16; ++w) {
            e[w] = 0x80808080u;
        }
    }

    // 2. Pre-resolve all MX page NoC addresses once outside the timed loop (zero software divides in-loop)
    RunEntry* runs_w13 = reinterpret_cast<RunEntry*>(arena + OFF_SCHED + 1024);
    RunEntry* runs_w2  = reinterpret_cast<RunEntry*>(arena + OFF_SCHED + 3072);
    uint32_t n_runs_w13 = 0, n_runs_w2 = 0;
    const volatile uint32_t tt_l1_ptr* w13_tab = sched + 16;
    const volatile uint32_t tt_l1_ptr* w2_tab  = sched + 80;
    for (uint32_t u = 0; u < 8; ++u) {
        const volatile uint32_t tt_l1_ptr* rec = w13_tab + u * STRIDE_W13;
        const uint32_t nr = rec[0];
        for (uint32_t r = 0; r < nr; ++r) {
            const uint32_t run = rec[1 + r];
            runs_w13[n_runs_w13++] = RunEntry{
#if MX_TRACED
                get_noc_addr_from_bank_id<true>((run >> 8) % 12u, slot_addr[sched[0]] + ((run >> 8) / 12u) * 4352u),
#else
                mx_pages.get_noc_addr(run >> 8, 0),
#endif
                static_cast<uint16_t>((run >> 4) & 7u),
                static_cast<uint16_t>(run & 15u),
                0u
            };
        }
    }
    for (uint32_t e_pick = 0; e_pick < 6; ++e_pick) {
        const volatile uint32_t tt_l1_ptr* rec = w2_tab + e_pick * STRIDE_W2;
        const uint32_t nr = rec[0];
        for (uint32_t r = 0; r < nr; ++r) {
            const uint32_t run = rec[1 + r];
            runs_w2[n_runs_w2++] = RunEntry{
#if MX_TRACED
                get_noc_addr_from_bank_id<true>((run >> 8) % 12u, slot_addr[e_pick] + ((run >> 8) / 12u) * 4352u),
#else
                mx_pages.get_noc_addr(run >> 8, 0),
#endif
                static_cast<uint16_t>((run >> 4) & 7u),
                static_cast<uint16_t>(run & 15u),
                0u
            };
        }
    }

    // 3. Load resident activation x (160 bf16 [1x32] tiles) into CB_X
    cb_reserve_back(CB_X, NP_X);
    const uint32_t x_wr = get_write_ptr(CB_X);
#if MX_TRACED
    for (uint32_t kt = 0; kt < NP_X; ++kt) {
        noc_async_read(x_tiles.get_noc_addr(kt, 0), x_wr + kt * PG_X, 32);
        noc_async_read(x_tiles.get_noc_addr(kt, 512), x_wr + kt * PG_X + 32, 32);
    }
#else
    for (uint32_t kt = 0; kt < NP_X; ++kt) {
        noc_async_read(x_tiles.get_noc_addr(kt), x_wr + kt * PG_X, PG_X);
    }
    if (has_shared) {
        cb_reserve_back(CB_SH_IN, 4);
        const uint32_t sh_wr = get_write_ptr(CB_SH_IN);
        for (uint32_t j = 0; j < nn; ++j) {
            const uint32_t out_n = sched[5 + j];
            noc_async_read(sh_tiles.get_noc_addr(out_n), sh_wr + j * PG_SH_IN, PG_SH_IN);
        }
    }
#endif
    noc_async_read_barrier();
    cb_push_back(CB_X, NP_X);
    if (has_shared) {
        cb_push_back(CB_SH_IN, 4);
    }

    uint32_t t0 = 0;
    uint32_t wr_shadow = st_base;
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);

    for (uint32_t it = 0; it < n_iters; ++it) {
        if ((n_iters == 1 && it == 0) || (n_iters > 1 && it == 1)) {
            t0 = read_wall_clock_lo();
        }
        stream_mx_phase(runs_w13, n_runs_w13, 320, CB_SC, st_base, st_limit, wr_shadow);
        stream_mx_phase(runs_w2, n_runs_w2, w2_total, CB_SC_W2, st_base, st_limit, wr_shadow);
    }
    noc_async_read_set_trid(0);
    const uint32_t t1 = read_wall_clock_lo();

    uint32_t bad = 0;
#if !MX_TRACED
    // Verify all CB_STAGE exponent bytes are still 0x80
    for (uint32_t p = 0; p < NP_STAGE; ++p) {
        const volatile uint32_t tt_l1_ptr* e =
            reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(st_base + p * PG_STAGE);
        for (uint32_t w = 0; w < 16; ++w) {
            const uint32_t x = e[w] ^ 0x80808080u;
            bad += ((x & 0xFFu) != 0) + ((x & 0xFF00u) != 0) + ((x & 0xFF0000u) != 0) + ((x & 0xFF000000u) != 0);
        }
    }
#endif
    sync[W_STAGE_BAD] = bad;
    sync[W_STAMP + 0] = t0;
    sync[W_STAMP + 1] = t1;
    sync[W_DONE_NC]   = DONE_MAGIC;
}

#elif defined(COMPILE_FOR_BRISC)
void kernel_main() {
#if MX_TRACED
    constexpr auto x_args    = TensorAccessorArgs<0>();
    constexpr auto y_args    = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto dump_args = y_args;
#else
    constexpr auto mx_args   = TensorAccessorArgs<0>();
    constexpr auto x_args    = TensorAccessorArgs<mx_args.next_compile_time_args_offset()>();
    constexpr auto sh_args   = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto y_args    = TensorAccessorArgs<sh_args.next_compile_time_args_offset()>();
    constexpr auto dump_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
#endif

    const uint32_t w_idx     = get_arg_val<uint32_t>(RT_W_IDX);
    const uint32_t arena     = get_arg_val<uint32_t>(RT_ARENA);
    const uint32_t y_addr    = get_arg_val<uint32_t>(RT_Y_ADDR);
#if MX_TRACED
    const uint32_t dump_addr = 0;
    const uint32_t res_addr  = 0;
#else
    const uint32_t dump_addr = get_arg_val<uint32_t>(RT_DUMP_ADDR);
    const uint32_t res_addr  = get_arg_val<uint32_t>(RT_RES_ADDR);
#endif
    const uint32_t deadman   = get_arg_val<uint32_t>(RT_DEADMAN);

    const auto y_tiles    = TensorAccessor(y_args, y_addr);
    const auto dump_tiles = TensorAccessor(dump_args, dump_addr);

    const volatile uint32_t tt_l1_ptr* sched =
        reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(MX_SCHED_ADDR(arena));
    volatile uint32_t tt_l1_ptr* sync =
        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(MX_SYNC_ADDR(arena));

    const uint32_t k_pick    = sched[0];
    const uint32_t j_pair    = sched[1];
    const uint32_t nn        = sched[3];
    const uint32_t is_w_core = sched[8];
    const uint32_t res_bank  = sched[9];
    const uint32_t res_pages = sched[10];
    const uint32_t n_iters   = sched[11];
    const uint32_t h_slot    = k_pick * 9 + j_pair;

    uint32_t t0 = 0;
    uint32_t last_res_bytes = 0, last_res_chk = 0;
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);

    for (uint32_t it = 0; it < n_iters; ++it) {
        if ((n_iters == 1 && it == 0) || (n_iters > 1 && it == 1)) {
            t0 = read_wall_clock_lo();
        }
        ResPrefetch rp{is_w_core, res_bank, res_addr, is_w_core ? (res_pages * 2048u) : 0u,
                       arena + OFF_RES_RING, 0u, 0u, 0u, 0xA5A50000u ^ it};

        // 1. Pump W-core bank-local resident prefetch non-blockingly until TRISC produces CB_H_OUT
        while (!cb_pages_available_at_front(CB_H_OUT, 1)) {
            res_pump_step(rp);
        }
        noc_async_read_set_trid(0);

        // 2. Immediately broadcast this worker's SwiGLU output h[k_pick, j_pair] while 4 x 16 KB reads stay in flight
        cb_wait_front(CB_H_OUT, 1);
        cb_wait_front(CB_GB, 1);
        cb_wait_front(CB_UB, 1);
        const uint32_t hrd  = get_read_ptr(CB_H_OUT);
        const uint32_t gbrd = get_read_ptr(CB_GB);
        const uint32_t ubrd = get_read_ptr(CB_UB);

        if (it >= 2) {
            wait_cnt(sync, W_ITER_GO, it - 1, deadman, 0x31);
        }

        // Broadcast 64 B h tile to all 54 workers' double-buffered OFF_H_BCAST + ((it & 1) * 64 + h_slot) * 64
        const uint32_t h_dst = arena + OFF_H_BCAST + ((it & 1u) * 64u + h_slot) * PG_H_BCAST;
        for (uint32_t w = 0; w < N_WORKERS; ++w) {
            const uint32_t xy = get_arg_val<uint32_t>(RT_XY0 + w);
            noc_async_write(hrd, xy_noc(xy, h_dst), PG_H_BCAST);
        }
        res_pump_step(rp);
        noc_async_read_set_trid(0);
        noc_async_writes_flushed();

        for (uint32_t w = 0; w < N_WORKERS; ++w) {
            const uint32_t xy = get_arg_val<uint32_t>(RT_XY0 + w);
            noc_semaphore_inc(xy_noc(xy, MX_SYNC_ADDR(arena) + 4 * W_H_ARR), 1);
        }

        if (it + 1 == n_iters && dump_addr != 0) {
            noc_async_write(gbrd, dump_tiles.get_noc_addr(3 * h_slot + 0), PG_GB);
            noc_async_write(ubrd, dump_tiles.get_noc_addr(3 * h_slot + 1), PG_UB);
            noc_async_write(hrd,  dump_tiles.get_noc_addr(3 * h_slot + 2), PG_H_OUT);
        }

        // 3. Pump resident prefetch while waiting for all 54 workers' h tiles to arrive in OFF_H_BCAST
#if MX_TRACED
        const uint32_t h_t0 = read_wall_clock_lo();
#endif
        while (static_cast<int32_t>(sync[W_H_ARR] - (it + 1) * N_WORKERS) < 0) {
            invalidate_l1_cache();
            res_pump_step(rp);
#if MX_TRACED
            if (read_wall_clock_lo() - h_t0 > deadman) {
                sync[W_DIAG + 3] = sync[W_H_ARR];
                sync[W_DIAG] = 0xDEAD0040u;
                break;
            }
#endif
        }
        noc_async_read_set_trid(0);
        cb_reserve_back(CB_H_BCAST, 64);
        cb_push_back(CB_H_BCAST, 64);

        if (it + 1 == n_iters && dump_addr != 0) {
            noc_async_write_barrier();
        } else {
            noc_async_atomic_barrier();
        }
        cb_pop_front(CB_H_OUT, 1);
        cb_pop_front(CB_GB, 1);
        cb_pop_front(CB_UB, 1);

        // 4. Pump remaining W-core bank-local resident prefetch while TRISC computes w2
        while (rp.issued_bytes < rp.total_bytes || rp.tail < rp.head) {
            res_pump_step(rp);
        }
        noc_async_read_set_trid(0);
        last_res_bytes = rp.issued_bytes;
        last_res_chk   = rp.chk;

        // 5. Wait for TRISC to finish w2 + reduction -> CB_Y_OUT
        cb_wait_front(CB_Y_OUT, 4);
        if (it + 1 == n_iters && y_addr != 0) {
            const uint32_t yrd = get_read_ptr(CB_Y_OUT);
            for (uint32_t j = 0; j < nn; ++j) {
                const uint32_t out_n = sched[5 + j];
#if MX_TRACED
                noc_async_write(yrd + j * PG_Y_OUT, y_tiles.get_noc_addr(out_n, 0), 64);
                noc_async_write(yrd + j * PG_Y_OUT + 64, y_tiles.get_noc_addr(out_n, 1024), 64);
#else
                noc_async_write(yrd + j * PG_Y_OUT, y_tiles.get_noc_addr(out_n), PG_Y_OUT);
#endif
            }
            noc_async_write_barrier();
        }
        cb_pop_front(CB_Y_OUT, 4);

        // 6. Non-blocking inter-iteration completion signal (retired asynchronously during next iteration's w13)
        if (n_iters > 1) {
            const uint32_t xy0 = get_arg_val<uint32_t>(RT_XY0 + 0);
            noc_semaphore_inc(xy_noc(xy0, arena + OFF_SYNC + 4 * W_ITER_ARR), 1);
            if (w_idx == 0) {
                wait_cnt(sync, W_ITER_ARR, (it + 1) * N_WORKERS, deadman, 0x30);
                for (uint32_t w = 0; w < N_WORKERS; ++w) {
                    const uint32_t xy = get_arg_val<uint32_t>(RT_XY0 + w);
                    noc_semaphore_inc(xy_noc(xy, arena + OFF_SYNC + 4 * W_ITER_GO), 1);
                }
            }
            if (it + 1 == n_iters) {
                noc_async_atomic_barrier();
                wait_cnt(sync, W_ITER_GO, n_iters, deadman, 0x32);
            }
        }
    }
    const uint32_t t1 = read_wall_clock_lo();
#if MX_TRACED
    sync[W_H_ARR] = 0;
#endif

    sync[W_RES_BYTES] = last_res_bytes;
    sync[W_RES_CHK]   = last_res_chk;
    sync[W_STAMP + 2] = t0;
    sync[W_STAMP + 3] = t1;
    sync[W_STAMP + 7] = t1 - t0;
    sync[W_DONE_BR]   = DONE_MAGIC;
}
#endif
#endif
