// mk41 K2: MX (MXFP4) tile decode AT USE + unit matvec (TRISC side). Stage k04_mx_decode_sim (V tier), k05 (cards).
//
// Contract: mk/weights/mx_format.py docstring "K2 DECODE CONTRACT" (c03) and DESIGN 3.1 "on use"; two-phase unit
// decode per paging review RV1 (design/proposals/paging.md:564): a unit of <= 40 tiles is decoded into an L1 Bfp8_b CB,
// then stock matmul_block consumes the unit (an accumulator cannot live in Dst across per-tile decode packs: every
// pack-side release ZEROACCs its Dst section).
//
// Per tile (DECODE phase):
//   NCRISC  page nibbles (512 B, face-ordered exactly like a Bfp4_b mantissa section) -> a Bfp4_b staging tile whose 64
//           exponent bytes are 0x80 (pre-filled once by the reader, RV8), so every nibble unpacks to (-1)^s * c/2 exactly
//           (except -0, code 8: the unpacker returns -INF for sign 1 / magnitude 0, ISA BFP8ToBF16; fixed below)
//   TRISC0  copy_tile (Bfp4_b -> SrcA -> fp32 Dst) + co-operative SWAR exponent patch of faces 2..3 (h=1)
//   TRISC1  SFPLUTFP32 FP16 6-entry TABLE1 (|x| cuts .5/1/1.5/2/3), slopes {1,1,1,1,2,4}, intercepts {0,0,0,0,-2,-8},
//           SGN_RETAIN: c/2 -> E2M1 magnitude {0,.5,1,1.5,2,3,4,6} with the nibble's sign. Exact: the segments meet at
//           2 and 3, every input is a multiple of .5 below 4, every product/sum is exact in fp32.
//   TRISC2  pack Bfp8_b (face-row exponent E_row = 127 + floor(log2 max|v|) in 126..129, 0 for an all-zero row;
//           mantissas exact, zero magnitudes as +0 bytes: a 0x80 byte would unpack as -INF in the consumer), then
//           per-block co-operative SWAR exponent patch across TRISC2 (faces 0..1, h=0) and TRISC0 (faces 2..3, h=1)
//           synchronized via hardware TENSIX_MAILBOX: E = E_row + scale[tile row] - 127 if E_row != 0 else 0 (all-zero
//           face rows get the DEFINED exponent 0; T081: 968 real rows would wrap).
// MATVEC phase (unit = KT k-tiles x NT n-tiles, in1 tile index kt*NT + n): y[1 x NT*32] (+)= x[1 x KT*32] . W^T with
//   W tiles in [out,in] orientation (transposed unpack), HiFi3, fp32 Dst (DESIGN 6.3: MXFP4->bfp8 x bf16 is exact per
//   product at HiFi3), activations bf16 [1x32] tiles. A K chain of C units accumulates EXACTLY like one whole-K
//   matmul_block: unit c > 0 first reloads the fp32 partial of unit c-1 into Dst (UnpackToDestFp32 CB; sim flavour =
//   the q04 variant, MK_U2D=2, T082/T095), so the Dst state per output is identical to a continuous accumulation.
//
// Exponent-patch preconditions (c03 gates them over the whole store: mx_scale_patch_range_ok): every face row with a
// nonzero nibble has 1 <= E_row + scale - 127 <= 254; the packer's face-row exponents are in {0, 0x7E..0x81}
// (guaranteed by the LUT's outputs). Zero face rows may carry ANY scale byte (masked). Under them the SWAR patch below
// is exact (no carry or borrow crosses a byte).
//
// CB roles (ids are template args; the k04 test kernel mx_unit.cpp uses 0/1/2/3/4/16):
//   CB_STAGE Bfp4_b 32x32 staging ring, any capacity (producer NCRISC, consumer TRISC0 copy; decode blocks split at
//            its end, K2State.stage_pos/stage_ring)
//   CB_DEC   Bfp8_b 32x32 decoded units, capacity a multiple of the unit size (producer TRISC2 pack+patch, consumer
//            TRISC0 matmul or a DM dump); out-of-order packs at fifo_wr_ptr + t, so a unit never straddles the ring end
//   CB_SC    E8M0 scales, 32 B per tile (producer NCRISC, pushed for the WHOLE unit before its first staging tile;
//            consumer = whoever consumes CB_DEC, because the patch reads them after the unit's last pack). TRISC2/TRISC0
//            only READ them through a shadow pointer (causality: unit u's packs follow TRISC0's unpack of u's staging
//            tiles, which NCRISC pushed after CB_SC). Capacity a multiple of the unit size.
//   CB_ACT   bf16 [1x32] activation tiles (resident for the whole run), CB_PART fp32 [1x32] partials (u2d only),
//   CB_OUT   fp32 or bf16 [1x32] outputs.
#pragma once
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "../dmk/u2d_fp32.hpp"
#ifdef TRISC_MATH
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"   // llk_math_eltwise_unary_sfpu_init / _llk_..._sfpu_params_
#endif

#ifndef MX_NEG0_FIX
#define MX_NEG0_FIX 1   // 0 only for a store whose -0 nibbles were canonicalized to +0 (not the c03 store v1)
#endif

namespace mx {

using ckernel::MathFidelity;
constexpr uint32_t BFP8_TILE_BYTES = 1088;   // 64 face-row exponents + 1024 sign|7-bit mantissa bytes
constexpr uint32_t SCALE_BYTES = 32;         // one E8M0 per tile row

// ------------------------------------------------------------------------------------------------ E2M1 LUT (MATH)
#ifdef TRISC_MATH
namespace sfpu {
// LReg0/1/2 = slopes, LReg4/5/6 = intercepts, each LReg = two FP16 entries (low half = the lower |x| segment).
// sfpi encodes 0.0f as 0x7C00 (Lut16ToFp32 -> exact +0: an FP16 0x0000 would read back as 2^-15, ISA SFPLUTFP32.md).
inline void lut_init() {
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(1.0f, 1.0f);    // |x| in [0, .5) and [.5, 1): y = x
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(1.0f, 1.0f);    // [1, 1.5) and [1.5, 2): y = x
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(2.0f, 4.0f);    // [2, 3): y = 2x - 2; [3, inf): y = 4x - 8
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(-2.0f, -8.0f);
#if MX_NEG0_FIX
    // Record 4 vectors (24 instructions = 6 insns/vector) into TRISC1 replay buffer so lut_tile_body fits in 32B I$.
    // Unpredicated -0 (-INF) flush: SFPEXEXP extracts unbiased exp into LREG7 (+128 for -INF, in {-127,-1,0,+1} for
    // finite nibbles). In the 1-cycle delay slot of SFPLUTFP32, SFPIADD subtracts 128 with CC_NONE (Mod1=5), yielding
    // 0x00000000 on -INF and 0xFFFFFFxx (top 24 bits all 1s) on finite nibbles. Since all LUT outputs in {0..6} have
    // bits 21..0 == 0, SFPAND(LREG7, LREG3) clears -INF to +0.0f and preserves finite outputs bit-exactly without CC!
    TTI_REPLAY(0, 24, 0, 1);
#pragma GCC unroll 4
    for (int d = 0; d < 4; d++) {
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::FP32, ADDR_MOD_3, 0);
        TTI_SFPEXEXP(0, p_sfpu::LREG3, p_sfpu::LREG7, 0);
        TTI_SFPLUTFP32(p_sfpu::LREG3, 6);
        TTI_SFPIADD((-128) & 0xFFF, p_sfpu::LREG7, p_sfpu::LREG7, 5);
        TTI_SFPAND(0, p_sfpu::LREG7, p_sfpu::LREG3, 0);
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::FP32, ADDR_MOD_2, 0);
    }
#else
    TTI_REPLAY(0, 16, 0, 1);
#pragma GCC unroll 4
    for (int d = 0; d < 4; d++) {
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::FP32, ADDR_MOD_3, 0);
        TTI_SFPLUTFP32(p_sfpu::LREG3, 6);
        TTI_SFPNOP;
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::FP32, ADDR_MOD_2, 0);
    }
#endif
}
inline void lut_tile_body() {
#pragma GCC unroll 8
    for (int r = 0; r < 8; r++) {
#if MX_NEG0_FIX
        TTI_REPLAY(0, 24, 0, 0);
#else
        TTI_REPLAY(0, 16, 0, 0);
#endif
    }
}
// Run SFPU LUT across n contiguous tiles in Dst[0..n-1] with a single _llk_math_eltwise_sfpu_start_(0) and
// _llk_math_eltwise_sfpu_done_() per n-tile block: ADDR_MOD_6 (.dest = {.incr = 2}) advances RWCs.Dst by 64 rows
// per tile automatically, avoiding 3 out of 4 STALLWAIT(STALL_CFG, WAIT_SFPU) pipeline drains per 4-tile block.
inline void lut_tiles_math(uint32_t n) {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t j = 0; j < n; ++j) {
        lut_tile_body();
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace sfpu
#endif

ALWI void lut_tile_init() { MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::lut_init))); }
ALWI void lut_tile(uint32_t idst) { MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu::lut_tile_body, idst, VectorMode::RC_custom))); }
ALWI void lut_tiles(uint32_t n) { MATH((sfpu::lut_tiles_math(n))); }

// ------------------------------------------------------------------------------------ exponent patch (PACK + UNPACK)
// One u32 = 4 face-row exponent bytes e, s = the 4 matching scale bytes. Per byte, exact under the preconditions:
//   t = e + 2 (no byte carry: e <= 0x81)  -> bit 7 set iff e is a packer exponent 0x7E..0x81 (nonzero row)
//   w = t & 3 = e - 126 on nonzero rows; m = 0xFF on nonzero rows else 0
//   E = ((s & m) + w) - 1 = e + s - 127 on nonzero rows (s + w in [2, 255] for 1 <= E <= 254), 1 on zero rows (no
//   borrow), then & m -> 0 on zero rows.
ALWI uint32_t patch_word(uint32_t e, uint32_t s) {
    const uint32_t t = e + 0x02020202u;
    const uint32_t nz = t & 0x80808080u;
    const uint32_t b = nz >> 7;
    const uint32_t m7 = nz - b;
    const uint32_t m = m7 | nz;
    return ((s & m) + (t & m7)) - b;
}

#if defined(TRISC_PACK) || defined(TRISC_UNPACK)
// BabyRISC-V LSU queue-aware software-pipelined SWAR exponent patch (ISA BabyRISCV/README.md, L1.md):
// Each BabyRISC-V core has one L1 port limited to 1 narrow 32b store every 5 cycles. Splitting the 16 exponent words
// per tile across TRISC2 (H=0: faces 0..1, bytes 0..31) and TRISC0 (H=1: faces 2..3, bytes 32..63) doubles L1 store
// and ALU bandwidth (~130 cyc/tile per core) and eliminates the inner h loop.
#define MX_PATCH_STEP(E0, E1, SW, NE0, NE1, NSW, OE0, OE1, ONE0, ONE1, ONSW) \
    "add " #E0 ", " #E0 ", %[k02]\n\t" \
    "and %[nz0], " #E0 ", %[k80]\n\t" \
    "srli %[b0], %[nz0], 7\n\t" \
    "sub %[m7_0], %[nz0], %[b0]\n\t" \
    "and " #E0 ", " #E0 ", %[m7_0]\n\t" \
    "or %[nz0], %[m7_0], %[nz0]\n\t" \
    "and %[nz0], %[nz0], " #SW "\n\t" \
    "add " #E0 ", " #E0 ", %[nz0]\n\t" \
    "sub " #E0 ", " #E0 ", %[b0]\n\t" \
    "sw " #E0 ", " #OE0 "(%[ep])\n\t" \
    "add " #E1 ", " #E1 ", %[k02]\n\t" \
    "and %[nz1], " #E1 ", %[k80]\n\t" \
    "srli %[b1], %[nz1], 7\n\t" \
    "sub %[m7_1], %[nz1], %[b1]\n\t" \
    "and " #E1 ", " #E1 ", %[m7_1]\n\t" \
    "lw " #NE0 ", " #ONE0 "(%[ep])\n\t" \
    "lw " #NE1 ", " #ONE1 "(%[ep])\n\t" \
    "lw " #NSW ", " #ONSW "(%[sp])\n\t" \
    "or %[nz1], %[m7_1], %[nz1]\n\t" \
    "and %[nz1], %[nz1], " #SW "\n\t" \
    "add %[nz1], %[nz1], " #E1 "\n\t" \
    "sub %[nz1], %[nz1], %[b1]\n\t" \
    "sw %[nz1], " #OE1 "(%[ep])\n\t"

template <uint32_t H>
inline void patch_tiles_half(uint32_t tiles_addr, uint32_t scales_addr, uint32_t ntiles) {
    const uint32_t k02 = 0x02020202u;
    const uint32_t k80 = 0x80808080u;
    for (uint32_t t = 0; t < ntiles; ++t) {
        uint32_t ep = tiles_addr + t * BFP8_TILE_BYTES + H * 32;
        uint32_t sp = scales_addr + t * SCALE_BYTES + H * 16;
        uint32_t e0, e1, sw, ne0, ne1, nsw;
        uint32_t nz0, nz1, b0, b1, m7_0, m7_1;
        asm volatile(
            "lw %[e0], 0(%[ep])\n\t"
            "lw %[e1], 16(%[ep])\n\t"
            "lw %[sw], 0(%[sp])\n\t"
            MX_PATCH_STEP(%[e0], %[e1], %[sw], %[ne0], %[ne1], %[nsw], 0, 16, 4, 20, 4)
            MX_PATCH_STEP(%[ne0], %[ne1], %[nsw], %[e0], %[e1], %[sw], 4, 20, 8, 24, 8)
            MX_PATCH_STEP(%[e0], %[e1], %[sw], %[ne0], %[ne1], %[nsw], 8, 24, 12, 28, 12)
            "add %[ne0], %[ne0], %[k02]\n\t"
            "and %[nz0], %[ne0], %[k80]\n\t"
            "srli %[b0], %[nz0], 7\n\t"
            "sub %[m7_0], %[nz0], %[b0]\n\t"
            "and %[ne0], %[ne0], %[m7_0]\n\t"
            "or %[nz0], %[m7_0], %[nz0]\n\t"
            "and %[nz0], %[nz0], %[nsw]\n\t"
            "add %[ne0], %[ne0], %[nz0]\n\t"
            "sub %[ne0], %[ne0], %[b0]\n\t"
            "sw %[ne0], 12(%[ep])\n\t"
            "add %[ne1], %[ne1], %[k02]\n\t"
            "and %[nz1], %[ne1], %[k80]\n\t"
            "srli %[b1], %[nz1], 7\n\t"
            "sub %[m7_1], %[nz1], %[b1]\n\t"
            "and %[ne1], %[ne1], %[m7_1]\n\t"
            "or %[nz1], %[m7_1], %[nz1]\n\t"
            "and %[nz1], %[nz1], %[nsw]\n\t"
            "add %[nz1], %[nz1], %[ne1]\n\t"
            "sub %[nz1], %[nz1], %[b1]\n\t"
            "sw %[nz1], 28(%[ep])\n\t"
            : [e0] "=&r"(e0), [e1] "=&r"(e1), [sw] "=&r"(sw),
              [ne0] "=&r"(ne0), [ne1] "=&r"(ne1), [nsw] "=&r"(nsw),
              [nz0] "=&r"(nz0), [nz1] "=&r"(nz1), [b0] "=&r"(b0), [b1] "=&r"(b1),
              [m7_0] "=&r"(m7_0), [m7_1] "=&r"(m7_1)
            : [ep] "r"(ep), [sp] "r"(sp), [k02] "r"(k02), [k80] "r"(k80)
            : "memory"
        );
    }
}

// RISC-V L1 store fence (ISA BabyRISCV/MemoryOrdering.md): a load from the LAST stored address is processed after
// every earlier store of this core's L1 port; consuming its result (andi) holds back every later memory request
// (the cb_push_back instruction stores) until it returned. fence is a NOP on Wormhole.
inline void l1_store_fence(uint32_t addr) {
    uint32_t v;
    asm volatile("lw %0, 0(%1)\n\tandi %0, %0, 0\n\t" : "=r"(v) : "r"(addr) : "memory");
    (void)v;
}
#endif

#ifdef TRISC_PACK
// On RISCV T2: TENSIX_MAILBOX1_BASE (0xFFEC1000) writes T2->T0 and reads T0->T2 (ISA BabyRISCV/Mailboxes.md)
inline void mb_push_t2_to_t0(uint32_t val) {
    asm volatile("sw %0, 0(%1)\n\t" :: "r"(val), "r"(0xFFEC1000u) : "memory");
}
inline void l1_store_fence_and_mb_pop_t0_to_t2(uint32_t addr) {
    uint32_t v1, v2;
    asm volatile(
        "lw %0, 0(%2)\n\t"
        "lw %1, 0(%3)\n\t"
        "or %0, %0, %1\n\t"
        "andi %0, %0, 0\n\t"
        : "=&r"(v1), "=&r"(v2)
        : "r"(addr), "r"(0xFFEC1000u)
        : "memory"
    );
}
#endif

#ifdef TRISC_UNPACK
// On RISCV T0: TENSIX_MAILBOX3_BASE (0xFFEC3000) writes T0->T2 and reads T2->T0 (ISA BabyRISCV/Mailboxes.md)
inline uint32_t mb_pop_t2_to_t0() {
    uint32_t val;
    asm volatile("lw %0, 0(%1)\n\t" : "=r"(val) : "r"(0xFFEC3000u) : "memory");
    return val;
}
inline void l1_store_fence_and_mb_push_t0_to_t2(uint32_t addr) {
    uint32_t v;
    asm volatile(
        "lw %0, 0(%1)\n\t"
        "andi %0, %0, 0\n\t"
        "sw %0, 0(%2)\n\t"
        : "=&r"(v)
        : "r"(addr), "r"(0xFFEC3000u)
        : "memory"
    );
}
#endif

// per-run state, one copy per TRISC: the staging-ring position (identical on the three threads: every thread advances
// it by the same block sizes, so the block split below is the same everywhere) and, on PACK + UNPACK, the shadow read
// pointer of CB_SC.
struct K2State {
    uint32_t sc_rd, sc_base, sc_limit, units, tiles, stage_pos, stage_ring;
};

// stage_ring = CB_STAGE capacity in tiles (the NCRISC reader derives the same number from the CB interface)
template <uint32_t CB_SC>
ALWI void k2_state_init(K2State& st, uint32_t stage_ring) {
    st.sc_rd = st.sc_base = st.sc_limit = st.units = st.tiles = st.stage_pos = 0;
    st.stage_ring = stage_ring;
#if defined(TRISC_PACK) || defined(TRISC_UNPACK)
    const auto& sc_cb = get_local_cb_interface(CB_SC);
    st.sc_limit = sc_cb.fifo_limit << 4;
    st.sc_base = (sc_cb.fifo_limit - sc_cb.fifo_size) << 4;   // TRISC CB pointers are in 16 B units
    st.sc_rd = st.sc_base;
#endif
}

// ------------------------------------------------------------------------------------------------ DECODE phase
// Decodes ONE unit of `ntiles` staging tiles into CB_DEC (reserved as one contiguous block), patches it and pushes it.
// Blocks of n = min(db, rest of the unit, tiles left before the staging ring wraps) tiles per Dst residency (db <= 4
// with fp32 Dst in half sync): copy_tile reads tile j of a block at rd_ptr + j pages WITHOUT wrapping, so a block must
// never straddle the ring end (WH A48; k04 sim: a w2 unit of 9 tiles in blocks of 3 over a 16-tile ring read past the
// end of L1, "tensix_unpacr: out of bounds"). Any unit size and any db work; the CB counters are per tile, so the
// reader's reservation split (at the ring end too) need not match these blocks.
//
// Co-operative pipeline overlap (k05): after TRISC2 syncs block `b`'s PACRs to L1, it pushes block `b`'s L1 address
// to TRISC0 via TENSIX_MAILBOX and patches H=0 (faces 0..1) while TRISC0 patches H=1 (faces 2..3) after unpacking the
// next block into SrcA, and TRISC1 runs the 6-insn SFPU LUT on the next block in the opposite Dst half.
template <uint32_t CB_STAGE, uint32_t CB_DEC>
inline void decode_unit(K2State& st, uint32_t ntiles, uint32_t db) {
    reconfig_full_operand_srca(CB_STAGE);
    pack_reconfig_data_format<true>(CB_DEC);
    copy_init(CB_STAGE);
    lut_tile_init();
    cb_reserve_back(CB_DEC, ntiles);
#ifdef TRISC_PACK
    const uint32_t tiles = get_local_cb_interface(CB_DEC).fifo_wr_ptr << 4;
#endif
#ifdef TRISC_UNPACK
    uint32_t prev_b = 0;
    uint32_t prev_n = 0;
#endif
    for (uint32_t b = 0; b < ntiles;) {
        uint32_t n = ntiles - b;
        if (n > db) {
            n = db;
        }
        const uint32_t room = st.stage_ring - st.stage_pos;
        if (n > room) {
            n = room;
        }
        cb_wait_front(CB_STAGE, n);
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            copy_tile(CB_STAGE, j, j);
        }
#ifndef MX_DBG_NOLUT
        lut_tiles(n);
#endif
        tile_regs_commit();
        cb_pop_front(CB_STAGE, n);
#ifdef TRISC_UNPACK
#ifndef MX_DBG_NOPATCH
        if (prev_n != 0) {
            uint32_t p_tiles = mb_pop_t2_to_t0();
            patch_tiles_half<1>(p_tiles, st.sc_rd + prev_b * SCALE_BYTES, prev_n);
        }
#endif
        prev_b = b;
        prev_n = n;
#endif
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile<true>(j, CB_DEC, b + j);
        }
        tile_regs_release();
#ifdef TRISC_PACK
        ckernel::tensix_sync();
#ifndef MX_DBG_NOPATCH
        const uint32_t blk_tiles = tiles + b * BFP8_TILE_BYTES;
        mb_push_t2_to_t0(blk_tiles);
        patch_tiles_half<0>(blk_tiles, st.sc_rd + b * SCALE_BYTES, n);
#endif
#endif
        b += n;
        st.stage_pos += n;
        if (st.stage_pos == st.stage_ring) {
            st.stage_pos = 0;
        }
    }
#ifdef TRISC_UNPACK
#ifndef MX_DBG_NOPATCH
    {
        uint32_t p_tiles = mb_pop_t2_to_t0();
        patch_tiles_half<1>(p_tiles, st.sc_rd + prev_b * SCALE_BYTES, prev_n);
        l1_store_fence_and_mb_push_t0_to_t2(p_tiles + (prev_n - 1) * BFP8_TILE_BYTES + 60);
    }
#endif
    st.sc_rd += ntiles * SCALE_BYTES;
    if (st.sc_rd >= st.sc_limit) {
        st.sc_rd = st.sc_base;
    }
    st.units += 1;
    st.tiles += ntiles;
#endif
#ifdef TRISC_PACK
#ifndef MX_DBG_NOPATCH
    l1_store_fence_and_mb_pop_t0_to_t2(tiles + (ntiles - 1) * BFP8_TILE_BYTES + 28);
#else
    l1_store_fence(tiles + (ntiles - 1) * BFP8_TILE_BYTES + 60);
#endif
    st.sc_rd += ntiles * SCALE_BYTES;
    if (st.sc_rd >= st.sc_limit) {
        st.sc_rd = st.sc_base;   // host asserts capacity % unit == 0, so a unit's scales never straddle the end
    }
    st.units += 1;
    st.tiles += ntiles;
#endif
    cb_push_back(CB_DEC, ntiles);
}

// In-L1 decode throughput & component breakdown benchmark helper (k05, MODE 2..6 -> SUBMODE 0..4):
//   SUBMODE 0: full decode_unit (unpack + SFPU LUT + pack + co-operative SWAR patch)
//   SUBMODE 1: unpack-only (copy_tile only)
//   SUBMODE 2: unpack + SFPU LUT (copy_tile + lut_tiles, no pack/patch)
//   SUBMODE 3: unpack + pack (copy_tile + pack_tile, no LUT/patch)
//   SUBMODE 4: SWAR patch-only (co-operative TRISC2 H=0 + TRISC0 H=1 patch_tiles_half + l1_store_fence)
// Assumes CB_STAGE and CB_SC are pre-populated in L1 (`st.stage_ring` tiles) and CB_DEC has `ntiles` reserved.
template <uint32_t CB_STAGE, uint32_t CB_DEC, uint32_t SUBMODE>
inline void bench_decode_unit(K2State& st, uint32_t ntiles, uint32_t db) {
#ifdef TRISC_PACK
    const uint32_t tiles = get_local_cb_interface(CB_DEC).fifo_wr_ptr << 4;
#endif
#ifdef TRISC_UNPACK
    uint32_t prev_b = 0;
    uint32_t prev_n = 0;
#endif
    if constexpr (SUBMODE == 4) {
#ifdef TRISC_PACK
        mb_push_t2_to_t0(tiles);
        for (uint32_t b = 0; b < ntiles; b += db) {
            uint32_t n = (ntiles - b < db) ? (ntiles - b) : db;
            patch_tiles_half<0>(tiles + b * BFP8_TILE_BYTES, st.sc_rd + b * SCALE_BYTES, n);
        }
        l1_store_fence_and_mb_pop_t0_to_t2(tiles + (ntiles - 1) * BFP8_TILE_BYTES + 28);
        st.sc_rd += ntiles * SCALE_BYTES;
        if (st.sc_rd >= st.sc_limit) {
            st.sc_rd = st.sc_base;
        }
        st.units += 1;
        st.tiles += ntiles;
#endif
#ifdef TRISC_UNPACK
        uint32_t u_tiles = mb_pop_t2_to_t0();
        for (uint32_t b = 0; b < ntiles; b += db) {
            uint32_t n = (ntiles - b < db) ? (ntiles - b) : db;
            patch_tiles_half<1>(u_tiles + b * BFP8_TILE_BYTES, st.sc_rd + b * SCALE_BYTES, n);
        }
        l1_store_fence_and_mb_push_t0_to_t2(u_tiles + (ntiles - 1) * BFP8_TILE_BYTES + 60);
        st.sc_rd += ntiles * SCALE_BYTES;
        if (st.sc_rd >= st.sc_limit) {
            st.sc_rd = st.sc_base;
        }
        st.units += 1;
        st.tiles += ntiles;
#endif
        return;
    }

    for (uint32_t b = 0; b < ntiles;) {
        uint32_t n = ntiles - b;
        if (n > db) {
            n = db;
        }
        const uint32_t room = st.stage_ring - st.stage_pos;
        if (n > room) {
            n = room;
        }
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            copy_tile(CB_STAGE, j, j);
        }
        if constexpr (SUBMODE == 0 || SUBMODE == 2) {
            lut_tiles(n);
        }
        tile_regs_commit();
#ifdef TRISC_UNPACK
        {
            auto& cb = get_local_cb_interface(CB_STAGE);
            cb.fifo_rd_ptr += n * cb.fifo_page_size;
            if (cb.fifo_rd_ptr >= cb.fifo_limit) {
                cb.fifo_rd_ptr = cb.fifo_limit - cb.fifo_size;
            }
        }
        if constexpr (SUBMODE == 0) {
            if (prev_n != 0) {
                uint32_t p_tiles = mb_pop_t2_to_t0();
                patch_tiles_half<1>(p_tiles, st.sc_rd + prev_b * SCALE_BYTES, prev_n);
            }
            prev_b = b;
            prev_n = n;
        }
#endif
        tile_regs_wait();
        if constexpr (SUBMODE == 0 || SUBMODE == 3) {
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile<true>(j, CB_DEC, b + j);
            }
        }
        tile_regs_release();
        if constexpr (SUBMODE == 0) {
#ifdef TRISC_PACK
            ckernel::tensix_sync();
            const uint32_t blk_tiles = tiles + b * BFP8_TILE_BYTES;
            mb_push_t2_to_t0(blk_tiles);
            patch_tiles_half<0>(blk_tiles, st.sc_rd + b * SCALE_BYTES, n);
#endif
        }
        b += n;
        st.stage_pos += n;
        if (st.stage_pos == st.stage_ring) {
            st.stage_pos = 0;
        }
    }
#ifdef TRISC_UNPACK
    if constexpr (SUBMODE == 0) {
        uint32_t p_tiles = mb_pop_t2_to_t0();
        patch_tiles_half<1>(p_tiles, st.sc_rd + prev_b * SCALE_BYTES, prev_n);
        l1_store_fence_and_mb_push_t0_to_t2(p_tiles + (prev_n - 1) * BFP8_TILE_BYTES + 60);
    }
    st.sc_rd += ntiles * SCALE_BYTES;
    if (st.sc_rd >= st.sc_limit) {
        st.sc_rd = st.sc_base;
    }
    st.units += 1;
    st.tiles += ntiles;
#endif
#ifdef TRISC_PACK
    if constexpr (SUBMODE == 0) {
        l1_store_fence_and_mb_pop_t0_to_t2(tiles + (ntiles - 1) * BFP8_TILE_BYTES + 28);
    }
    st.sc_rd += ntiles * SCALE_BYTES;
    if (st.sc_rd >= st.sc_limit) {
        st.sc_rd = st.sc_base;
    }
    st.units += 1;
    st.tiles += ntiles;
#endif
}

// matmul with an explicit fidelity (the compute API binds MATH_FIDELITY once per kernel; cops.hpp idiom)
template <MathFidelity F>
ALWI void mm_init(uint32_t in0, uint32_t in1, uint32_t transpose, uint32_t ct, uint32_t rt, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose, ct, rt, kt)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, transpose, ct, rt)));
}
template <MathFidelity F>
ALWI void mm_block(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t idst, uint32_t ct, uint32_t rt,
                   uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, rt, kt)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(idst, ct, rt)));
}

// ------------------------------------------------------------------------------------------------ MATVEC phase
// Consumes the unit at the front of CB_DEC: y[n] (+)= sum_kt x[a0 + kt] . W(kt, n)^T for n < nt (Dst 0..nt-1).
// reload: Dst starts from the nt fp32 partials at the front of CB_PART (popped); last: pack to CB_OUT (pushed nt
// tiles), else to CB_PART. The scales of the unit are released here (CB_SC consumer).
template <uint32_t CB_ACT, uint32_t CB_DEC, uint32_t CB_SC, uint32_t CB_PART, uint32_t CB_OUT>
inline void unit_matvec(uint32_t a0, uint32_t kt_n, uint32_t nt, bool reload, bool last) {
    const uint32_t ntiles = kt_n * nt;
    const uint32_t cb_dst = last ? CB_OUT : CB_PART;
    tile_regs_acquire();
    if (reload) {
        reconfig_full_operand_srca(CB_PART);
        copy_init(CB_PART);
        cb_wait_front(CB_PART, nt);
        for (uint32_t j = 0; j < nt; ++j) {
            dmk_copy_fp32(CB_PART, j, j);
        }
        cb_pop_front(CB_PART, nt);
    }
    reconfig_full_operand<SrcOrder::Reverse>(CB_ACT, CB_DEC);
    mm_init<MathFidelity::HiFi3>(CB_ACT, CB_DEC, 1, nt, 1, kt_n);
    cb_wait_front(CB_DEC, ntiles);
    for (uint32_t k = 0; k < kt_n; ++k) {
        mm_block<MathFidelity::HiFi3>(CB_ACT, CB_DEC, a0 + k, k * nt, 0, nt, 1, kt_n);
    }
    tile_regs_commit();
    cb_pop_front(CB_DEC, ntiles);
    cb_pop_front(CB_SC, ntiles);
    pack_reconfig_data_format<true>(cb_dst);
    cb_reserve_back(cb_dst, nt);
    tile_regs_wait();
    for (uint32_t j = 0; j < nt; ++j) {
        pack_tile<true>(j, cb_dst, j);
    }
    tile_regs_release();
    cb_push_back(cb_dst, nt);
}

// Consumes a w2 unit at the front of CB_DEC where tiles are stored in n-major order
// (tile index j * kt_n + k for output j in 0..nt-1 and reduction k in 0..kt_n-1).
// Accumulates into Dst[0..nt-1] in fp32 at HiFi3 and packs nt tiles to CB_OUT.
template <uint32_t CB_ACT, uint32_t CB_DEC, uint32_t CB_SC, uint32_t CB_OUT>
inline void unit_matvec_w2(uint32_t a0, uint32_t kt_n, uint32_t nt) {
    const uint32_t ntiles = kt_n * nt;
    tile_regs_acquire();
    reconfig_full_operand<SrcOrder::Reverse>(CB_ACT, CB_DEC);
    mm_init<MathFidelity::HiFi3>(CB_ACT, CB_DEC, 1, 1, 1, 1);
    cb_wait_front(CB_DEC, ntiles);
    for (uint32_t j = 0; j < nt; ++j) {
        const uint32_t base = j * kt_n;
        for (uint32_t k = 0; k < kt_n; ++k) {
            mm_block<MathFidelity::HiFi3>(CB_ACT, CB_DEC, a0 + k, base + k, j, 1, 1, 1);
        }
    }
    tile_regs_commit();
    cb_pop_front(CB_DEC, ntiles);
    cb_pop_front(CB_SC, ntiles);
    pack_reconfig_data_format<true>(CB_OUT);
    cb_reserve_back(CB_OUT, nt);
    tile_regs_wait();
    for (uint32_t j = 0; j < nt; ++j) {
        pack_tile<true>(j, CB_OUT, j);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, nt);
}

}  // namespace mx
