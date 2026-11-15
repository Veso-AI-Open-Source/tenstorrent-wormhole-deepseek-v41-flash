// mk41 DMK: fp32 CB -> Dst copy (UnpackToDestFp32). Vendored from mk/probes/kernels/q04_sfpu.cpp (q04s, T082).
//
// ttsim v1.12.1 aborts EVERY stock 32-bit unpack-to-dest (copy_tile of an UnpackToDestFp32 CB): the TEN-3868 tail of
// unpack_to_dest_tile_done issues a dummy UNPACR to SrcA while SrcA is still configured Float32->Float32, with the
// current config context and ZeroWrite2 (cunpack_common.h:963-985). MK_U2D = 2 (the sim flavour) runs every tile in
// config context 0 and keeps the TEN-3868 dummy as a plain 16-datum SrcA unpack with SrcA out format Tf32; MK_U2D = 0
// (cards) is the stock copy_tile. q04 A/Bs the two on silicon. Same MOP, semaphores and Dst handshake either way.
#pragma once
#include <cstdint>
#include "api/compute/tile_move_copy.h"

#ifndef MK_U2D
#define MK_U2D 0
#endif

#ifdef TRISC_UNPACK
inline void dmk_unpack_to_dest_fp32(const uint32_t operand, const uint32_t tile_index) {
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

// copy one tile of an fp32 CB (declared UnpackToDestFp32 by the host) into Dst[dst]
ALWI void dmk_copy_fp32(uint32_t cb, uint32_t tile, uint32_t dst) {
#if MK_U2D == 2
    UNPACK((dmk_unpack_to_dest_fp32(cb, tile)));
    MATH((llk_math_eltwise_unary_datacopy<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(
        dst, cb)));
#else
    copy_tile(cb, tile, dst);
#endif
}
