// SPDX-License-Identifier: Apache-2.0
// MK_GLUE_PROJ (TRISC side of mhc_fused.cpp PROJ_TRISC): the mHC projection partial of one core inside the stream launch.
// Each core's two data-movement workers leave their 8 stream tiles (2 column tiles x 4 copies, bf16, row 0 is the token)
// in CB 3 / CB 4 and the matching 8 tiles of fn4 (copy i, rows of those columns, 24 of 32 cols valid) in CB 5 / CB 6.
// 16 accumulating matmul_tiles into one fp32 dst tile; row 0 of the packed tile (CB 16, fp32) holds this core's
// 24 partial projections, which the writer RISC forwards to the hub core.
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    constexpr uint32_t cx0 = 3, cx1 = 4, cf0 = 5, cf1 = 6, co = 16, NT = 8;
#if defined(TPOST)
    // MK_GLUE_TPOST: the mHC post and pre first. X_t = M S_t (rows 0..3 = the new stream copies of column tile t, CB 15),
    // then H_t = P X_t (row 0 = h_pre, CB 18); bf16 in, fp32 accumulate, bf16 out
    constexpr uint32_t cm = 13, cp = 14, cs0 = 11, cs1 = 12, cxo = 15, cho = 18;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cm, cs0, cxo);
    matmul_init(cm, cs0);
    cb_wait_front(cm, 1);
    cb_wait_front(cs0, 2);
    cb_wait_front(cs1, 2);
    for (uint32_t t = 0; t < 4; ++t) {
        tile_regs_acquire();
        matmul_tiles(cm, t < 2 ? cs0 : cs1, 0, t & 1u, 0);
        tile_regs_commit();
        cb_reserve_back(cxo, 1);
        tile_regs_wait();
        pack_tile(0, cxo);
        tile_regs_release();
        cb_push_back(cxo, 1);
    }
    cb_wait_front(cp, 1);
    cb_wait_front(cxo, 4);
    matmul_init(cp, cxo);
    for (uint32_t t = 0; t < 4; ++t) {
        tile_regs_acquire();
        matmul_tiles(cp, cxo, 0, t, 0);
        tile_regs_commit();
        cb_reserve_back(cho, 1);
        tile_regs_wait();
        pack_tile(0, cho);
        tile_regs_release();
        cb_push_back(cho, 1);
    }
    pack_reconfig_data_format(co);                       // the projection partial is fp32
    matmul_init(cx0, cf0);
#else
    compute_kernel_hw_startup<SrcOrder::Reverse>(cx0, cf0, co);
    matmul_init(cx0, cf0);
#endif
    cb_wait_front(cf0, NT);
    cb_wait_front(cx0, NT);
    tile_regs_acquire();
    for (uint32_t t = 0; t < NT; ++t) {
        matmul_tiles(cx0, cf0, t, t, 0);
    }
    cb_wait_front(cf1, NT);
    cb_wait_front(cx1, NT);
    for (uint32_t t = 0; t < NT; ++t) {
        matmul_tiles(cx1, cf1, t, t, 0);
    }
    tile_regs_commit();
    cb_pop_front(cx0, NT);
    cb_pop_front(cf0, NT);
    cb_pop_front(cx1, NT);
    cb_pop_front(cf1, NT);
    cb_reserve_back(co, 1);
    tile_regs_wait();
    pack_tile(0, co);
    tile_regs_release();
    cb_push_back(co, 1);
#if defined(ROUTER_TRISC)
    // router partial of this core: h (4 K tiles: CB 7 reader's 2, CB 8 writer's 2, bf16 row 0) x Wg rows of those K
    // tiles (CB 9 / CB 10: 2 x 12 tiles each, fp32 on the cards) -> 12 fp32 tiles in CB 17, 4 at a time (fp32 dst half)
    constexpr uint32_t ch0 = 7, ch1 = 8, cw0 = 9, cw1 = 10, cr = 17;
    cb_wait_front(cw0, 24);
    cb_wait_front(cw1, 24);
    cb_wait_front(ch0, 2);
    cb_wait_front(ch1, 2);
    reconfig_data_format<SrcOrder::Reverse>(ch0, cw0);   // matmul order: in0 (h) -> srcB, in1 (weights) -> srcA
    matmul_init(ch0, cw0);
    for (uint32_t chunk = 0; chunk < 3; ++chunk) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t nt = chunk * 4 + j;
            for (uint32_t t = 0; t < 2; ++t) {
                matmul_tiles(ch0, cw0, t, t * 12 + nt, j);
                matmul_tiles(ch1, cw1, t, t * 12 + nt, j);
            }
        }
        tile_regs_commit();
        cb_reserve_back(cr, 4);
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; ++j) pack_tile(j, cr);
        tile_regs_release();
        cb_push_back(cr, 4);
    }
    cb_pop_front(cw0, 24);
    cb_pop_front(cw1, 24);
    cb_pop_front(ch0, 2);
    cb_pop_front(ch1, 2);
#endif
}
