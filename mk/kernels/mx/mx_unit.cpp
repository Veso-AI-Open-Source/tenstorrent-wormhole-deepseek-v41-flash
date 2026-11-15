// mk41 K2 MX decode-at-use test kernel (TRISC0/1/2), stage k04_mx_decode_sim / k05_mx_decode_cards (driver mk/kernels/mx/run_mx.py).
// The K2 pieces live in mx_k2.hpp (reusable by the decode megakernel roles W/A/spare: c04 CBs mx_stage/mx_dec/mx_part).
//
// MODE (CT arg 0): 0 = DECODE-ONLY (units go to CB_DEC; the BRISC dump kernel mx_dump.cpp consumes CB_DEC + CB_SC)
//                  1 = MATVEC (each unit is decoded, then consumed by matmul_block; chains of C units accumulate a K
//                      reduction exactly, see mx_k2.hpp)
//                  2..6 = IN-L1 DECODE BENCHMARK (k05, SUBMODE = MODE - 2: 0=full, 1=unpack, 2=unpack+lut,
//                      3=unpack+pack, 4=patch-only; 1 warmup unit + U-1 timed units, cycle span in s[20..25])
// STAGE_RING (CT arg 1): CB_STAGE capacity in tiles (c04 plan NPAGES_mx_stage = 16; the k04 cases also run 10 and 6)
// CBs: 0 CB_ACT bf16 [1x32] (resident, tensor-backed), 1 CB_DEC Bfp8_b (2 units), 2 CB_STAGE Bfp4_b (STAGE_RING),
//      3 CB_SC E8M0 32 B pages (2 units), 4 CB_PART fp32 [1x32] (UnpackToDestFp32), 16 CB_OUT fp32|bf16 [1x32]
//      (tensor-backed, poison-filled by the host).
// RT args (identical on the three TRISCs): 0 U units, 1 T tiles per unit, 2 NT n-tiles per unit (KT = T / NT),
//      3 C units per K chain (groups = U / C; unit u has chain position u % C and reads activation tiles
//      [(u % C) * KT, +KT)), 4 DB max decode tiles per Dst residency (blocks split at the staging ring end), 5 KA
//      resident activation tiles, 6 status L1 address.
// Status words (single writer each, read by the host after the run): TRISCi writes [4i .. 4i+3] =
//      {0xD0E00000 | i, units, tiles, magic 0x600DF00D}; TRISC2 tiles = tiles decoded + patched.
//      Words [20..25] record wall-clock cycle spans: s[20]=t0, s[21]=t1, s[22]=dt_pack, s[23]=timed_tiles,
//      s[24]=dt_unpack, s[25]=dt_math.
#include <cstdint>
#include "mx_k2.hpp"

ALWI uint32_t read_wall_clock_lo() {
    volatile uint32_t tt_reg_ptr* clk_lo = reinterpret_cast<volatile uint32_t tt_reg_ptr*>(0xFFB121F0u);
    return *clk_lo;
}

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0);
    constexpr uint32_t STAGE_RING = get_compile_time_arg_val(1);
    constexpr uint32_t CB_ACT = 0, CB_DEC = 1, CB_STAGE = 2, CB_SC = 3, CB_PART = 4, CB_OUT = 16;
    const uint32_t U = get_arg_val<uint32_t>(0);
    const uint32_t T = get_arg_val<uint32_t>(1);
    const uint32_t NT = get_arg_val<uint32_t>(2);
    const uint32_t C = get_arg_val<uint32_t>(3);
    const uint32_t DB = get_arg_val<uint32_t>(4);
    const uint32_t KA = get_arg_val<uint32_t>(5);
    const uint32_t status = get_arg_val<uint32_t>(6);
    const uint32_t KT = T / NT;

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_ACT, CB_DEC, CB_OUT);   // every phase re-programs its formats
    mx::K2State st;
    mx::k2_state_init<CB_SC>(st, STAGE_RING);
    volatile uint32_t tt_l1_ptr* s = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(status);

    if constexpr (MODE >= 2) {
        constexpr uint32_t SUBMODE = MODE - 2;
        cb_wait_front(CB_STAGE, STAGE_RING);
        cb_wait_front(CB_SC, T);
        reconfig_full_operand_srca(CB_STAGE);
        pack_reconfig_data_format<true>(CB_DEC);
        copy_init(CB_STAGE);
        mx::lut_tile_init();
        cb_reserve_back(CB_DEC, T);

        // Warmup unit u = 0
        mx::bench_decode_unit<CB_STAGE, CB_DEC, SUBMODE>(st, T, DB);
        ckernel::tensix_sync();

        const uint32_t t0 = read_wall_clock_lo();
        for (uint32_t u = 1; u < U; ++u) {
            if constexpr (SUBMODE == 0) {
                reconfig_full_operand_srca(CB_STAGE);
                pack_reconfig_data_format<true>(CB_DEC);
                copy_init(CB_STAGE);
                mx::lut_tile_init();
            }
            mx::bench_decode_unit<CB_STAGE, CB_DEC, SUBMODE>(st, T, DB);
        }
        ckernel::tensix_sync();
        const uint32_t t1 = read_wall_clock_lo();

        cb_push_back(CB_DEC, T);
        cb_pop_front(CB_STAGE, STAGE_RING);
        cb_pop_front(CB_SC, T);

#if defined(UCK_CHLKC_UNPACK)
        s[0] = 0xD0E00000u; s[1] = U; s[2] = U * T; s[3] = 0x600DF00Du;
        s[24] = t1 - t0;
#elif defined(UCK_CHLKC_MATH)
        s[4] = 0xD0E00001u; s[5] = U; s[6] = U * T; s[7] = 0x600DF00Du;
        s[25] = t1 - t0;
#elif defined(UCK_CHLKC_PACK)
        s[8] = 0xD0E00002u; s[9] = st.units; s[10] = st.tiles; s[11] = 0x600DF00Du;
        s[20] = t0; s[21] = t1; s[22] = t1 - t0; s[23] = (U - 1) * T;
#endif
        return;
    }

    if constexpr (MODE == 1) {
        cb_wait_front(CB_ACT, KA);
    }
    const uint32_t t0 = read_wall_clock_lo();
    uint32_t units = 0;
    for (uint32_t u = 0; u < U; ++u) {
        mx::decode_unit<CB_STAGE, CB_DEC>(st, T, DB);
        if constexpr (MODE == 1) {
            const uint32_t c = u % C;
            mx::unit_matvec<CB_ACT, CB_DEC, CB_SC, CB_PART, CB_OUT>(c * KT, KT, NT, c > 0, c + 1 == C);
        }
        ++units;
    }
    ckernel::tensix_sync();
    const uint32_t t1 = read_wall_clock_lo();
    if constexpr (MODE == 1) {
        cb_pop_front(CB_ACT, KA);
    }
#if defined(UCK_CHLKC_UNPACK)
    s[0] = 0xD0E00000u; s[1] = units; s[2] = units * T; s[3] = 0x600DF00Du;
    s[24] = t1 - t0;
#elif defined(UCK_CHLKC_MATH)
    s[4] = 0xD0E00001u; s[5] = units; s[6] = units * T; s[7] = 0x600DF00Du;
    s[25] = t1 - t0;
#elif defined(UCK_CHLKC_PACK)
    s[8] = 0xD0E00002u; s[9] = st.units; s[10] = st.tiles; s[11] = 0x600DF00Du;
    s[20] = t0; s[21] = t1; s[22] = t1 - t0; s[23] = units * T;
#endif
}
