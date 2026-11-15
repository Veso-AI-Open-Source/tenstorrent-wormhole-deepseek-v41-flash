// mk41 decode attention block with separated KV-staging barrier vs attention-core timing stamps
// for kperf_decode_speed (k11_attn_core_us). Preserves 100% bit-exact math and CB layouts of
// mk/kernels/attn/attn_block.cpp while placing a 20-core arrival barrier after T1 (KV DRAM gather
// + tilize_block into L1 CB_K) and precomputing NoC descriptors in 1-cycle BRISC local Data RAM.
//
// Per-core wall-clock stamps (all within the same Tensix tile's WALL_CLOCK register):
//   stamp[0] (BRISC):  W_BAR_GO release (start of T2: QK^T + scale + mask + colmax)
//   stamp[1] (BRISC):  CB_LMAX ready    (end of T2 / start of B1 NoC exchange)
//   stamp[2] (NCRISC): CB_GMAX published (end of B1 / start of T3: global max + exp + colsum)
//   stamp[3] (BRISC):  CB_L ready       (end of T3 / start of T4 transpose + T5 PV matmul)
//   stamp[4] (BRISC):  CB_O(DT) ready   (end of T4 + T5 PV matmul)
//   stamp[5] (BRISC):  B3/B4 complete   (end of BRISC sender)
//   stamp[6] (NCRISC): kernel entry     (start of T1 KV DRAM gather + tilize)
//   stamp[7] (NCRISC): W_K_READY        (end of T1 KV DRAM gather + tilize)
#include <cstdint>
#include "../../kernels/attn/attn_common.hpp"

namespace attn_perf {
constexpr uint32_t W_K_READY = 40;
constexpr uint32_t W_BAR_CNT = 41;
constexpr uint32_t W_BAR_GO = 42;
}  // namespace attn_perf

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/tilize.h"
#include "api/compute/transpose.h"
#include "../../kernels/dmk/u2d_fp32.hpp"
#include "../../kernels/attn/attn_sfpu.hpp"

using namespace attn;
using namespace attn_perf;

namespace {
ALWI uint32_t read_wall_clock_lo() {
    volatile uint32_t tt_reg_ptr* clk_lo = reinterpret_cast<volatile uint32_t tt_reg_ptr*>(0xFFB121F0u);
    return *clk_lo;
}
ALWI void tr2_stamp(uint32_t addr) {
    volatile uint32_t* w = reinterpret_cast<volatile uint32_t*>(addr);
    *w = read_wall_clock_lo();
}
ALWI void ld_f32(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_full_operand_srca(cb);
    copy_init(cb);
    dmk_copy_fp32(cb, tile, dst);
}
ALWI void pack_to(uint32_t dst, uint32_t cb) {
    pack_reconfig_data_format<true>(cb);
    pack_tile(dst, cb);
}
ALWI void colmax(uint32_t dst) {
    sfpu_reduce_init<PoolType::MAX, DataFormat::Float32>();
    sfpu_reduce<PoolType::MAX, DataFormat::Float32, ReduceDim::REDUCE_COL>(dst);
}
ALWI void colsum(uint32_t dst) {
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(dst);
}
ALWI void bump_done(uint32_t addr) {
    volatile uint32_t* w = reinterpret_cast<volatile uint32_t*>(addr);
    *w = *w + 1;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t ARENA = get_compile_time_arg_val(1);
    constexpr uint32_t DT = get_compile_time_arg_val(2);
    constexpr uint32_t SCALE = get_compile_time_arg_val(3);
    constexpr bool COMB = (ROLE & ROLE_COMB) != 0, ROPE = (ROLE & ROLE_ROPE) != 0, RED = (ROLE & ROLE_RED) != 0;
    static_assert(DT % 4 == 0 && DT >= 4 && DT <= MAX_DT, "head_dim / 32 must be 4, 8, 12 or 16");

    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_K, CB_QT, CB_S);

    // ---- T1: tilize the 32 kv rows into L1 CB_K (pre-core KV staging) ----
    reconfig_full_operand_srca(CB_KVR);
    pack_reconfig_data_format<true>(CB_K);
    tilize_init(CB_KVR, DT, CB_K);
    cb_wait_front(CB_KVR, DT);
    cb_reserve_back(CB_K, DT);
    tilize_block(CB_KVR, DT, CB_K);
    cb_push_back(CB_K, DT);
    cb_pop_front(CB_KVR, DT);
    tilize_uninit(CB_KVR, CB_K);

    // Pre-configure T2 matmul before signaling W_K_READY so all 20 cores are poised at CB_MASK
    cb_wait_front(CB_K, DT);
    cb_wait_front(CB_QT, DT);
    reconfig_full_operand<SrcOrder::Reverse>(CB_K, CB_QT);
    matmul_block_init(CB_K, CB_QT, 0, 1, 1, DT);
    ckernel::tensix_sync();
#if defined(UCK_CHLKC_PACK)
    bump_done(ARENA + OFF_SYNC + 4 * W_K_READY);
#endif

    // ---- T2: S^T = K @ q^T, s' = S^T * scale + mask, local column max ----
    cb_wait_front(CB_MASK, 1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < DT; ++t) {
        matmul_block(CB_K, CB_QT, t, t, 0, 0, 1, 1, DT);
    }
    ld_f32(CB_MASK, 0, 1);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, SCALE);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(0, 2);
    colmax(2);
    tile_regs_commit();
    cb_reserve_back(CB_LMAX, 1);
    cb_reserve_back(CB_S, 1);
    tile_regs_wait();
    // Pack and push CB_LMAX first so BRISC starts B1 NoC writes while CB_S is packing
    pack_to(2, CB_LMAX);
    cb_push_back(CB_LMAX, 1);
    pack_tile(0, CB_S);
    tile_regs_release();
    cb_push_back(CB_S, 1);
#if defined(UCK_CHLKC_PACK)
    tr2_stamp(ARENA + OFF_SYNC + 4 * (W_STAMP + 1));
#endif
    cb_pop_front(CB_MASK, 1);
    cb_pop_front(CB_QT, DT);

    // ---- T3: global max (incl. the -1e30 floor rows), e = exp(s' - M), l = colsum(e) ----
    // Pre-load CB_S into Dst[0] while B1 NoC exchange (CB_GMAX) is in flight
    cb_wait_front(CB_S, 1);
    tile_regs_acquire();
    ld_f32(CB_S, 0, 0);
    cb_pop_front(CB_S, 1);
    cb_wait_front(CB_GMAX, 1);
    dmk_copy_fp32(CB_GMAX, 0, 1);
    colmax(1);
    sfpu_custom_init();
    bcast_sub_row0_tile(0, 1);
    exp_tile_init<false>();
    exp_tile<false>(0);
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(0, 2);
    colsum(2);
    tile_regs_commit();
    cb_reserve_back(CB_PT, 1);
    cb_reserve_back(CB_L, 1);
    if constexpr (RED) {
        cb_reserve_back(CB_M, 1);
    }
    tile_regs_wait();
    // Pack and push CB_PT first so UNPACK starts T4 transpose while PACK finishes CB_L / CB_M
    pack_to(0, CB_PT);
    cb_push_back(CB_PT, 1);
    pack_to(2, CB_L);
    cb_push_back(CB_L, 1);
    if constexpr (RED) {
        pack_tile(1, CB_M);
        cb_push_back(CB_M, 1);
    }
    tile_regs_release();
#if defined(UCK_CHLKC_PACK)
    tr2_stamp(ARENA + OFF_SYNC + 4 * (W_STAMP + 3));
#endif
    cb_pop_front(CB_GMAX, 1);

    // ---- T4: P = transpose(P^T) (bf16 through the unpacker: exact), packed as a 16x32 tile (heads 0..15) ----
    cb_wait_front(CB_PT, 1);
    reconfig_full_operand_srca(CB_PT);
    transpose_init(CB_PT);
    tile_regs_acquire();
    transpose_tile(CB_PT, 0, 0);
    tile_regs_commit();
    cb_reserve_back(CB_P, 1);
    tile_regs_wait();
    pack_to(0, CB_P);
    tile_regs_release();
    cb_push_back(CB_P, 1);
    cb_pop_front(CB_PT, 1);

    // ---- T5: o_j = P @ K_j (DT partial tiles, 4 per Dst residency) ----
    cb_wait_front(CB_P, 1);
    reconfig_full_operand<SrcOrder::Reverse>(CB_P, CB_K);
    matmul_block_init(CB_P, CB_K, 0, 1, 1, 1);
    pack_reconfig_data_format<true>(CB_O);
    for (uint32_t j0 = 0; j0 < DT; j0 += 4) {
        tile_regs_acquire();
        for (uint32_t jj = 0; jj < 4; ++jj) {
            matmul_block(CB_P, CB_K, 0, j0 + jj, jj, 0, 1, 1, 1);
        }
        tile_regs_commit();
        cb_reserve_back(CB_O, 4);
        tile_regs_wait();
        for (uint32_t jj = 0; jj < 4; ++jj) {
            pack_tile(jj, CB_O);
        }
        tile_regs_release();
        cb_push_back(CB_O, 4);
    }
#if defined(UCK_CHLKC_PACK)
    tr2_stamp(ARENA + OFF_SYNC + 4 * (W_STAMP + 4));
#endif
    cb_pop_front(CB_P, 1);
    cb_pop_front(CB_K, DT);

    // ---- T6 (reducer): den = colsum(LG) + exp(sink - M); r = 1 / den ----
    if constexpr (RED) {
        cb_wait_front(CB_LG, 1);
        cb_wait_front(CB_SINK, 1);
        cb_wait_front(CB_M, 1);
        tile_regs_acquire();
        ld_f32(CB_LG, 0, 0);
        dmk_copy_fp32(CB_SINK, 0, 1);
        dmk_copy_fp32(CB_M, 0, 2);
        colsum(0);
        sub_binary_tile_init();
        sub_binary_tile(1, 2, 1);
        exp_tile_init<false>();
        exp_tile<false>(1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        recip_tile_init();
        recip_tile(0);
        tile_regs_commit();
        cb_reserve_back(CB_R, 1);
        tile_regs_wait();
        pack_to(0, CB_R);
        tile_regs_release();
        cb_push_back(CB_R, 1);
        cb_pop_front(CB_LG, 1);
        cb_pop_front(CB_SINK, 1);
        cb_pop_front(CB_M, 1);
    }

    // ---- T7 (combiner j): fixed-order fp32 sum of the 20 partials, * 1/den per head row, bf16 (+ inverse RoPE) ----
    if constexpr (COMB) {
        cb_wait_front(CB_COMB, NP_COMB);
        cb_wait_front(CB_RB, 1);
        tile_regs_acquire();
        reconfig_full_operand_srca(CB_COMB);
        copy_init(CB_COMB);
        dmk_copy_fp32(CB_COMB, 0, 0);
        add_binary_tile_init();
        for (uint32_t c = 1; c < NP_COMB; ++c) {
            dmk_copy_fp32(CB_COMB, c, 1);
            add_binary_tile(0, 1, 0);
        }
        dmk_copy_fp32(CB_RB, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        constexpr uint32_t cb_first = ROPE ? CB_OB : CB_OUT;
        cb_reserve_back(cb_first, 1);
        tile_regs_wait();
        pack_to(0, cb_first);
        tile_regs_release();
        cb_push_back(cb_first, 1);
        cb_pop_front(CB_COMB, NP_COMB);
        cb_pop_front(CB_RB, 1);
        if constexpr (ROPE) {
            cb_wait_front(CB_OB, 1);
            cb_wait_front(CB_CS, 1);
            tile_regs_acquire();
            reconfig_full_operand_srca(CB_OB);
            copy_init(CB_OB);
            copy_tile(CB_OB, 0, 0);
            ld_f32(CB_CS, 0, 1);
            sfpu_custom_init();
            rope_inv_tile(0, 1);
            tile_regs_commit();
            cb_reserve_back(CB_OUT, 1);
            tile_regs_wait();
            pack_to(0, CB_OUT);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
            cb_pop_front(CB_OB, 1);
            cb_pop_front(CB_CS, 1);
        }
    }

#if defined(UCK_CHLKC_UNPACK)
    bump_done(ARENA + OFF_SYNC + 4 * W_DONE_TR0);
#elif defined(UCK_CHLKC_MATH)
    bump_done(ARENA + OFF_SYNC + 4 * W_DONE_TR1);
#elif defined(UCK_CHLKC_PACK)
    bump_done(ARENA + OFF_SYNC + 4 * W_DONE_TR2);
#endif
}

#else  // ======================================== data movement (BRISC / NCRISC) ========================================
#include "api/dataflow/dataflow_api.h"

using namespace attn;
using namespace attn_perf;

namespace {
struct Ctx {
    uint32_t c, role, epoch, arena, deadman, dt;
    volatile tt_l1_ptr uint32_t* sync;
};
inline Ctx ctx() {
    Ctx x;
    x.c = get_arg_val<uint32_t>(RT_C);
    x.role = get_arg_val<uint32_t>(RT_ROLE);
    x.epoch = get_arg_val<uint32_t>(RT_EPOCH);
    x.arena = get_arg_val<uint32_t>(RT_ARENA);
    x.deadman = get_arg_val<uint32_t>(RT_DEADMAN);
    x.dt = get_arg_val<uint32_t>(RT_DT);
    x.sync = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_SYNC);
    return x;
}
inline uint64_t xy_noc(uint32_t xy, uint32_t addr) { return get_noc_addr(xy & 0xFFFF, xy >> 16, addr); }

__attribute__((noinline)) bool wait_cnt(const Ctx& x, uint32_t w, uint32_t target, uint32_t tag) {
    volatile tt_l1_ptr uint32_t* p = x.sync + w;
    const uint64_t t0 = get_timestamp();
    uint32_t spins = 0;
    while (static_cast<int32_t>(p[0] - target) < 0) {
        invalidate_l1_cache();
        if ((++spins & 63) == 0 && get_timestamp() - t0 > x.deadman) {
            if ((x.sync[W_DIAG] >> 16) != 0xDEADu) {
                x.sync[W_DIAG + 1] = w;
                x.sync[W_DIAG + 2] = target;
                x.sync[W_DIAG + 3] = p[0];
                x.sync[W_DIAG] = 0xDEAD0000u | tag;
            }
            return false;
        }
    }
    return true;
}
inline void publish(uint32_t cb, uint32_t n) {
    cb_reserve_back(cb, n);
    cb_push_back(cb, n);
}
inline void stamp(const Ctx& x, uint32_t i) { x.sync[W_STAMP + i] = static_cast<uint32_t>(get_timestamp()); }
}  // namespace

#if defined(COMPILE_FOR_BRISC)
// ---------------------------------------------- BRISC: sender ----------------------------------------------
void kernel_main() {
    const Ctx x = ctx();
    x.sync[W_ECHO + 2] = x.role;
    const uint32_t red_xy = get_arg_val<uint32_t>(RT_RED_XY);
    const uint32_t row_off = f32_tile_off(x.c, 0);

    // Precompute all NoC destination addresses in 1-cycle BRISC local Data RAM (0xFFB00000) while T1 runs
    uint64_t gmax_noc[N_CORES];
    uint64_t gsem_noc[N_CORES];
    for (uint32_t i = 0; i < N_CORES; ++i) {
        const uint32_t xy = get_arg_val<uint32_t>(RT_XY0 + i);
        gmax_noc[i] = xy_noc(xy, x.arena + OFF_GMAX + row_off);
        gsem_noc[i] = xy_noc(xy, x.arena + OFF_SYNC + 4 * W_GMAX_CNT);
    }
    uint64_t comb_noc[MAX_DT];
    uint64_t csem_noc[MAX_DT];
    uint64_t rb_noc[MAX_DT];
    uint64_t rsem_noc[MAX_DT];
    for (uint32_t j = 0; j < x.dt; ++j) {
        const uint32_t xy = get_arg_val<uint32_t>(RT_XY0 + N_WIN + j);
        comb_noc[j] = xy_noc(xy, x.arena + OFF_COMB + x.c * PG_COMB);
        csem_noc[j] = xy_noc(xy, x.arena + OFF_SYNC + 4 * W_COMB_CNT);
        rb_noc[j] = xy_noc(xy, x.arena + OFF_RB);
        rsem_noc[j] = xy_noc(xy, x.arena + OFF_SYNC + 4 * W_RB_CNT);
    }
    const uint64_t lg_noc = xy_noc(red_xy, x.arena + OFF_LG + row_off);
    const uint64_t lsem_noc = xy_noc(red_xy, x.arena + OFF_SYNC + 4 * W_L_CNT);

    if (x.role & ROLE_RED) {
        volatile tt_l1_ptr uint32_t* rb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_RBUILD);
        for (uint32_t h = 8; h < 16; ++h) {
            volatile tt_l1_ptr uint32_t* f0 = rb + h * 16;
            volatile tt_l1_ptr uint32_t* f1 = rb + 256 + h * 16;
            for (uint32_t col = 0; col < 16; ++col) {
                f0[col] = 0u;
                f1[col] = 0u;
            }
        }
    }

    // Wait for all 20 cores to finish T1 (KV tilize into L1 CB_K) before starting the attention-core timer
    wait_cnt(x, W_BAR_GO, x.epoch, 14);

    // B1: local max row -> GMAX row c of every core
    cb_wait_front(CB_LMAX, 1);
    {
        const uint32_t src = get_read_ptr(CB_LMAX);
        for (uint32_t i = 0; i < N_CORES; ++i) {
            noc_async_write(src, gmax_noc[i], 32);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < N_CORES; ++i) {
            noc_semaphore_inc(gsem_noc[i], 1);
        }
        noc_async_atomic_barrier();
    }
    cb_pop_front(CB_LMAX, 1);

    // B2: exp-sum row -> LG row c of the reducer
    cb_wait_front(CB_L, 1);
    noc_async_write(get_read_ptr(CB_L), lg_noc, 32);
    noc_async_write_barrier();
    noc_semaphore_inc(lsem_noc, 1);
    noc_async_atomic_barrier();
    cb_pop_front(CB_L, 1);

    // B3: partial tile j -> COMB slot c of combiner j (core N_WIN + j), streamed as each 4-tile T5 batch completes
    for (uint32_t j0 = 0; j0 < x.dt; j0 += 4) {
        cb_wait_front(CB_O, j0 + 4);
        const uint32_t src = get_read_ptr(CB_O);
        for (uint32_t j = j0; j < j0 + 4; ++j) {
            noc_async_write(src + j * PG_O, comb_noc[j], PG_O);
        }
    }
    noc_async_write_barrier();
    for (uint32_t j = 0; j < x.dt; ++j) {
        noc_semaphore_inc(csem_noc[j], 1);
    }
    noc_async_atomic_barrier();
    cb_pop_front(CB_O, x.dt);

    // B4 (reducer): R tile with row h = r_h in all 32 columns (heads 0..7; rows 8..15 = 0) -> RB of every combiner
    if (x.role & ROLE_RED) {
        cb_wait_front(CB_R, 1);
        const volatile tt_l1_ptr uint32_t* r = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(CB_R));
        volatile tt_l1_ptr uint32_t* rb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_RBUILD);
        for (uint32_t h = 0; h < 8; ++h) {
            const uint32_t v = r[h];
            volatile tt_l1_ptr uint32_t* f0 = rb + h * 16;
            volatile tt_l1_ptr uint32_t* f1 = rb + 256 + h * 16;
            for (uint32_t col = 0; col < 16; ++col) {
                f0[col] = v;
                f1[col] = v;
            }
        }
        for (uint32_t j = 0; j < x.dt; ++j) {
            noc_async_write(x.arena + OFF_RBUILD, rb_noc[j], PG_RB);
        }
        noc_async_write_barrier();
        for (uint32_t j = 0; j < x.dt; ++j) {
            noc_semaphore_inc(rsem_noc[j], 1);
        }
        noc_async_atomic_barrier();
        cb_pop_front(CB_R, 1);
    }
    stamp(x, 5);
    x.sync[W_DONE_BR] = x.sync[W_DONE_BR] + 1;
}

#else
// ---------------------------------------------- NCRISC: loader + landings ----------------------------------------------
void kernel_main() {
    constexpr auto kv_args = TensorAccessorArgs<0>();
    const Ctx x = ctx();
    x.sync[W_ECHO] = x.role;
    x.sync[W_ECHO + 3] = x.dt;
    stamp(x, 6); // KV gather + tilize start
    const uint32_t p = get_arg_val<uint32_t>(RT_POS);
    const uint32_t floor_pos = get_arg_val<uint32_t>(RT_FLOOR);
    const uint32_t n_sel = get_arg_val<uint32_t>(RT_NSEL);
    const uint32_t row0 = get_arg_val<uint32_t>(RT_KV_ROW0);
    const uint32_t row_bytes = x.dt * 64;
    const uint32_t red_xy = get_arg_val<uint32_t>(RT_RED_XY);
    const auto kv = TensorAccessor(kv_args, get_arg_val<uint32_t>(RT_KV_ADDR));

    // Pre-publish static L1 CBs (QT, SINK, CS) during KV stage
    publish(CB_QT, x.dt);
    if (x.role & ROLE_RED) {
        publish(CB_SINK, 1);
    }
    if (x.role & ROLE_ROPE) {
        publish(CB_CS, 1);
    }

    // 1. validity of the 32 rows (integer compares only, P7)
    uint32_t valid = 0;
    for (uint32_t k = 0; k < ROWS; ++k) {
        bool ok;
        if (x.role & ROLE_WINDOW) {
            const uint32_t s = x.c * ROWS + k;
            const uint32_t d = ((p & 127u) + 128u - s) & 127u;
            ok = static_cast<int32_t>(p - d) >= static_cast<int32_t>(floor_pos);
        } else {
            ok = (x.c - N_WIN) * ROWS + k < n_sel;
        }
        valid |= static_cast<uint32_t>(ok) << k;
    }
    x.sync[W_ECHO + 1] = valid;

    // 2. kv rows: valid -> DRAM read, invalid -> zero row
    cb_reserve_back(CB_KVR, x.dt);
    const uint32_t kvr = get_write_ptr(CB_KVR);
    for (uint32_t k = 0; k < ROWS; ++k) {
        if (valid & (1u << k)) {
            noc_async_read_page(row0 + k, kv, kvr + k * row_bytes);
        } else {
            volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kvr + k * row_bytes);
            for (uint32_t i = 0; i < row_bytes / 4; ++i) {
                z[i] = 0;
            }
        }
    }

    // 3. mask tile (fp32 32x32): row k = 0 (valid) or -inf, every column
    cb_reserve_back(CB_MASK, 1);
    {
        volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_MASK));
        for (uint32_t k = 0; k < ROWS; ++k) {
            const uint32_t v = (valid & (1u << k)) ? 0u : F32_NEG_INF;
            volatile tt_l1_ptr uint32_t* r0 = m + f32_tile_off(k, 0) / 4;
            volatile tt_l1_ptr uint32_t* r1 = m + f32_tile_off(k, 16) / 4;
            for (uint32_t i = 0; i < 16; ++i) {
                r0[i] = v;
                r1[i] = v;
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_KVR, x.dt);

    // Wait for T1 (tilize_block of CB_KVR -> CB_K + T2 matmul_block_init) to complete on this core,
    // then synchronize all 20 cores before releasing CB_MASK
    wait_cnt(x, W_K_READY, x.epoch, 10);
    stamp(x, 7); // KV gather + tilize end
    noc_semaphore_inc(xy_noc(red_xy, x.arena + OFF_SYNC + 4 * W_BAR_CNT), 1);
    noc_async_atomic_barrier();
    if (x.role & ROLE_RED) {
        wait_cnt(x, W_BAR_CNT, x.epoch * N_CORES, 11);
        for (uint32_t i = 0; i < N_CORES; ++i) {
            noc_semaphore_inc(xy_noc(get_arg_val<uint32_t>(RT_XY0 + i), x.arena + OFF_SYNC + 4 * W_BAR_GO), 1);
        }
        noc_async_atomic_barrier();
    }
    wait_cnt(x, W_BAR_GO, x.epoch, 12);

    // Start of L1-resident attention core (T2..T5)
    stamp(x, 0);
    cb_push_back(CB_MASK, 1);

    // 4. landings
    wait_cnt(x, W_GMAX_CNT, x.epoch * N_CORES, 1);
    stamp(x, 2);
    publish(CB_GMAX, 1);
    if (x.role & ROLE_RED) {
        wait_cnt(x, W_L_CNT, x.epoch * N_CORES, 2);
        publish(CB_LG, 1);
    }

    if (x.role & ROLE_COMB) {
        wait_cnt(x, W_COMB_CNT, x.epoch * N_CORES, 3);
        publish(CB_COMB, NP_COMB);
        wait_cnt(x, W_RB_CNT, x.epoch, 4);
        publish(CB_RB, 1);
    }
    x.sync[W_DONE_NC] = x.sync[W_DONE_NC] + 1;
}
#endif
#endif
