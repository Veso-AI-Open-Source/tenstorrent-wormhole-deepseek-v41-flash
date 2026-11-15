// mk41 k02_matvec_sim: compute half (TRISC; compiled 3x: UNPACK / MATH / PACK) of the M=1 matvec units and the
// fixed-order SFPU gang reduce.
//
// Control loop VENDORED from mk/kernels/dmk/dmk_trisc.hpp + cops.hpp (k01, commit 780d691): the three TRISCs walk the
// control CB; every word they branch or loop on comes through read_tile_value (UNPACK reads L1 and mailboxes it to MATH
// and PACK), so data-dependent bounds stay in lock step (DESIGN 4.7, WT A21); the record is popped after the op.
// The fp32 CB -> Dst copy is the q04 sim-legal unpack-to-dest (MK_U2D = 2, T082; bit-identical to the stock copy on
// silicon, T095) or the stock copy_tile (MK_U2D = 0, cards).
// GEOMETRY (T100): the W core mixes [1x32] activation/partial tiles with 32x32 weight tiles and the reducer [RH x 32]
// dense tiles: every op re-programs both sides (reconfig_full_operand*, pack_reconfig_data_format<true>).
// FIDELITY per op through the raw llk_math_matmul_init<F> / llk_math_matmul<F> (MATH_FIDELITY is one value per
// kernel): HiFi3 for FP8-image weights, HiFi2 for the split-row units; never HiFi4 (P1, bug #38306).
// Dst use (fp32, half sync = 4 tiles): STD bct <= 4 output tiles per residency; SPLIT 2*bct <= 4 (hi | lo);
// MHC 4 tiles per n-tile; REDUCE 2 tiles (accumulator, incoming slice).
#pragma once
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "mv_common.hpp"
#include "../vendor/b1/kernel_utils.hpp"

#ifndef MK_U2D
#define MK_U2D 0  // 2 = ttsim-legal unpack-to-dest fp32 (T082, q04 variant), 0 = stock copy_tile (cards)
#endif

#ifdef TRISC_UNPACK
// q04_unpack_to_dest_fp32 (mk/probes/kernels/q04_sfpu.cpp, via mk/kernels/dmk/u2d_fp32.hpp): every tile in config
// context 0, the TEN-3868 dummy as a plain 16-datum SrcA unpack with SrcA out format Tf32 (no ZeroWrite2)
inline void mv_unpack_to_dest_fp32(const uint32_t operand, const uint32_t tile_index) {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    const uint32_t operand_id = get_operand_id(operand);
    const uint32_t address = get_local_cb_interface(operand_id).fifo_rd_ptr - 1 +
                             get_local_cb_interface(operand_id).fifo_page_size * tile_index;
    const uint32_t dst_fmt = unpack_dst_format[operand_id];
    wait_for_idle();
    reset_config_context();
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    cfg[THCON_SEC0_REG3_Base_address_ADDR32] = address;
    set_dst_write_addr(unp_cfg_context, dst_fmt);
    wait_for_dest_available();
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    ckernel_template::run();
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    t6_semaphore_post<p_stall::UNPACK0>(semaphore::UNPACK_TO_DEST);
    TT_SETDMAREG(0, LOWER_HALFWORD(canonical_unpA_z_stride(dst_fmt) << UNP0_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT), 0,
                 LO_16(p_gpr_unpack::TMP_LO));
    TTI_WRCFG(p_gpr_unpack::TMP_LO, p_cfg::WRCFG_32b, UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(4 * 16);
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0x4);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Out_data_format_RMW>(static_cast<uint32_t>(DataFormat::Tf32));
    TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXX(p_setadc::UNP_A, FACE_C_DIM - 1, 0x0);
    TTI_UNPACR(SrcA, 0, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    TTI_SETADCXX(p_setadc::UNP_A, FACE_R_DIM * FACE_C_DIM - 1, 0x0);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Out_data_format_RMW>(dst_fmt);
}
#endif

namespace mv {

using ckernel::MathFidelity;

// copy one tile of an fp32 CB (declared UnpackToDestFp32 by the host) into Dst[dst]
ALWI void copy_fp32(uint32_t cb, uint32_t tile, uint32_t dst) {
#if MK_U2D == 2
    UNPACK((mv_unpack_to_dest_fp32(cb, tile)));
    MATH((llk_math_eltwise_unary_datacopy<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(
        dst, cb)));
#else
    copy_tile(cb, tile, dst);
#endif
}

// word i of the CURRENT control record (popped only after the op returned)
ALWI uint32_t ctrl_word(uint32_t i) { return read_tile_value(CB_CTRL, 0, i); }

// RING CHUNK RULE, consumer side (mv_dm.hpp stream_unit): before waiting for a chunk of n ring pages, pop the ring
// tail as a pad when the chunk would straddle the ring end (the producer pushed exactly those pad pages). UNPACK
// thread only: MATH and PACK never touch the ring's pointers, so the three threads still run identical op sequences.
#ifdef TRISC_UNPACK
inline uint32_t ring_pads_popped = 0;
#endif
ALWI void ring_align(uint32_t cb, uint32_t n) {
#ifdef TRISC_UNPACK
    LocalCBInterface& cbi = get_local_cb_interface(cb);   // TRISC CB interface: 16 B units throughout
    if (cbi.fifo_rd_ptr + n * cbi.fifo_page_size > cbi.fifo_limit) {
        const uint32_t rem = (cbi.fifo_limit - cbi.fifo_rd_ptr) / cbi.fifo_page_size;
        llk_wait_tiles(cb, rem);
        llk_pop_tiles(cb, rem);
        ring_pads_popped += rem;
    }
#else
    (void)cb;
    (void)n;
#endif
}

// ---- matmul with a per-op fidelity (rt = 1: M = 1, one [1x32] in0 tile per K step) ----
template <MathFidelity F>
ALWI void mm_init(uint32_t in0, uint32_t in1, uint32_t ct) {
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, ct, 1, 1)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, 0, ct, 1)));
}
template <MathFidelity F>
ALWI void mm_block(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t idst, uint32_t ct) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, 1, 1)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(idst, ct, 1)));
}

ALWI void pack_n(uint32_t cb_out, uint32_t n) {
    cb_reserve_back(cb_out, n);
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(i, cb_out);
    }
    tile_regs_release();
    cb_push_back(cb_out, n);
}

// ---------------------------------------------------------------------------------------------------------------
// OP_MV_STD: y[j] = sum_k x[a0+k] . W[k][j], j < J, HiFi3, groups of bct n-tiles per Dst residency.
// Stream order of W (contract): for each group g: for k: the group's ct tiles (n-tile ascending).
// ---------------------------------------------------------------------------------------------------------------
template <MathFidelity F, uint32_t CB_X, uint32_t CB_W, uint32_t CB_O>
inline void op_mv_std(uint32_t J, uint32_t nk, uint32_t a0, uint32_t bct) {
    reconfig_full_operand<SrcOrder::Reverse>(CB_X, CB_W);
    pack_reconfig_data_format<true>(CB_O);
    cb_wait_front(CB_X, a0 + nk);
    for (uint32_t j0 = 0; j0 < J; j0 += bct) {
        const uint32_t ct = (J - j0) < bct ? (J - j0) : bct;
        mm_init<F>(CB_X, CB_W, ct);
        tile_regs_acquire();
        for (uint32_t k = 0; k < nk; ++k) {
            ring_align(CB_W, ct);
            cb_wait_front(CB_W, ct);
            mm_block<F>(CB_X, CB_W, a0 + k, 0, 0, ct);
            cb_pop_front(CB_W, ct);
        }
        tile_regs_commit();
        pack_n(CB_O, ct);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// OP_MV_SPLIT: y[j] = sum_k x[a0+k] . W[k][j] (Dst i, SrcB sees x_hi at HiFi2) + sum_k xlo[k] . W[k][j] (Dst ct+i),
// HiFi2 (exact products for bf16-origin W, 6.3), then ONE SFPU fp32 add per n-tile: y = hi + lo.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t CB_X, uint32_t CB_XLO, uint32_t CB_W, uint32_t CB_O>
inline void op_mv_split(uint32_t J, uint32_t nk, uint32_t a0, uint32_t bct) {
    reconfig_full_operand<SrcOrder::Reverse>(CB_X, CB_W);
    pack_reconfig_data_format<true>(CB_O);
    cb_wait_front(CB_X, a0 + nk);
    cb_wait_front(CB_XLO, nk);
    for (uint32_t j0 = 0; j0 < J; j0 += bct) {
        const uint32_t ct = (J - j0) < bct ? (J - j0) : bct;
        mm_init<MathFidelity::HiFi2>(CB_X, CB_W, ct);
        tile_regs_acquire();
        for (uint32_t k = 0; k < nk; ++k) {
            ring_align(CB_W, ct);
            cb_wait_front(CB_W, ct);
            mm_block<MathFidelity::HiFi2>(CB_X, CB_W, a0 + k, 0, 0, ct);
            mm_block<MathFidelity::HiFi2>(CB_XLO, CB_W, k, 0, ct, ct);
            cb_pop_front(CB_W, ct);
        }
        add_binary_tile_init();
        for (uint32_t i = 0; i < ct; ++i) {
            add_binary_tile(i, ct + i, i);
        }
        tile_regs_commit();
        pack_n(CB_O, ct);
    }
    cb_pop_front(CB_XLO, nk);
}

// ---------------------------------------------------------------------------------------------------------------
// OP_MV_MHC: mHC fn (fp32) as host-split bf16 tile pairs (Fh, Fl) per K step: Dst 0 = x.Fh, 1 = xlo.Fh, 2 = x.Fl,
// 3 = xlo.Fl (HiFi2), then y = (D0 + D1) + (D2 + D3) on the SFPU (fp32), one n-tile per residency.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t CB_X, uint32_t CB_XLO, uint32_t CB_W, uint32_t CB_O>
inline void op_mv_mhc(uint32_t J, uint32_t nk, uint32_t a0) {
    reconfig_full_operand<SrcOrder::Reverse>(CB_X, CB_W);
    pack_reconfig_data_format<true>(CB_O);
    cb_wait_front(CB_X, a0 + nk);
    cb_wait_front(CB_XLO, nk);
    for (uint32_t j = 0; j < J; ++j) {
        mm_init<MathFidelity::HiFi2>(CB_X, CB_W, 1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < nk; ++k) {
            ring_align(CB_W, 2);
            cb_wait_front(CB_W, 2);
            mm_block<MathFidelity::HiFi2>(CB_X, CB_W, a0 + k, 0, 0, 1);
            mm_block<MathFidelity::HiFi2>(CB_XLO, CB_W, k, 0, 1, 1);
            mm_block<MathFidelity::HiFi2>(CB_X, CB_W, a0 + k, 1, 2, 1);
            mm_block<MathFidelity::HiFi2>(CB_XLO, CB_W, k, 1, 3, 1);
            cb_pop_front(CB_W, 2);
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        pack_n(CB_O, 1);
    }
    cb_pop_front(CB_XLO, nk);
}

// ---------------------------------------------------------------------------------------------------------------
// OP_REDUCE: fixed-order fp32 sum of the S dense landing tiles (tile s = K-slice s): acc = T0; acc += T1; ...; acc +=
// T(S-1) on the SFPU (DESIGN 6.5: the order is the slice index, never arrival or core coordinate). One output tile.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t CB_L, uint32_t CB_O>
inline void op_reduce(uint32_t S) {
    reconfig_full_operand_srca(CB_L);
    pack_reconfig_data_format<true>(CB_O);
    copy_init(CB_L);
    cb_wait_front(CB_L, S);
    tile_regs_acquire();
    copy_fp32(CB_L, 0, 0);
    for (uint32_t s = 1; s < S; ++s) {
        copy_fp32(CB_L, s, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    cb_pop_front(CB_L, S);
    pack_n(CB_O, 1);
}

// ---------------------------------------------------------------------------------------------------------------
// TRISC control loop (dmk_trisc.hpp): STOP leaves, RECONFIG switches CB table k, everything else -> dispatch
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t OFF_COUNTERS, uint32_t OFF_CBCFG, typename Dispatch>
inline void trisc_main(Dispatch&& dispatch) {
    const uint32_t arena = get_arg_val<uint32_t>(RT_ARENA);
    volatile uint32_t tt_l1_ptr* cnt = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(arena + OFF_COUNTERS);
    uint32_t epoch = 0;
    uint32_t nrec = 0;
    for (;;) {
        cb_wait_front(CB_CTRL, 1);
        const uint32_t op = ctrl_word(CR_OP);
        if (op == OP_STOP) {
            cb_pop_front(CB_CTRL, 1);
            break;
        }
        const uint32_t n = ctrl_word(CR_N);
        const uint32_t k = ctrl_word(CR_K);
        if (op == OP_RECONFIG) {
            cb_pop_front(CB_CTRL, 1);   // the ctrl CB is reset by the reconfig: release the record first
            ++epoch;
            unified_kernels::reconfig_cb_interfaces(
                reinterpret_cast<uint32_t tt_l1_ptr*>(arena + OFF_CBCFG + k * CBCFG_BYTES), cnt + CNT_SYNC, epoch);
        } else {
            const uint32_t a = ctrl_word(CR_A);
            const uint32_t b = ctrl_word(CR_B);
            dispatch(op, n, k, a, b);
            cb_pop_front(CB_CTRL, 1);
        }
        ++nrec;
    }
#if defined(UCK_CHLKC_UNPACK)
    cnt[CNT_PADS_TR0] = ring_pads_popped;
    cnt[CNT_OPS_TR0] = nrec;
    cnt[CNT_PROG_TR0] = DONE_MAGIC;
#elif defined(UCK_CHLKC_MATH)
    cnt[CNT_OPS_TR1] = nrec;
    cnt[CNT_PROG_TR1] = DONE_MAGIC;
#elif defined(UCK_CHLKC_PACK)
    cnt[CNT_OPS_TR2] = nrec;
    cnt[CNT_PROG_TR2] = DONE_MAGIC;
#endif
}

}  // namespace mv
