// mk41 prefill MOE_TP grouped GEMM kernel (stage pf01_moe_tp_sim).
// One source compiled for all RISCs (TRISC0/1/2 = compute, NCRISC = loader/dispatcher, BRISC = sender/RMW writer).
// Constants, CB layout, opcodes and sync words: moe_tp_common.hpp.
#include <cstdint>
#include "moe_tp_common.hpp"

#ifndef MOE_NO_GU_RNE
#define MOE_NO_GU_RNE 0   // 1 = NEGATIVE CONTROL: skip rne_bf16(g) and rne_bf16(u) before SwiGLU clamps
#endif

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
#include "../mx/mx_k2.hpp"
#include "../smallops/sops_sfpu.hpp"

using namespace moe_tp;

#define SOPS(...) MATH((sops::run(__VA_ARGS__)))
#define SOPS_INIT() MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {})))

namespace {

ALWI uint32_t ctrl_word(uint32_t i) { return read_tile_value(CB_CTRL, 0, i); }

#ifdef TRISC_MATH
template <bool ROUTED>
inline void moe_swiglu_vec(int k, sfpi::vFloat w) {
#if MOE_NO_GU_RNE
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
    sfpi::vFloat h = sl * u;
    if constexpr (ROUTED) {
        h = h * w;
    }
    sfpi::vFloat hb = sops::rne_bf16(h);
    sfpi::dst_reg[k] = hb;
}

template <bool ROUTED>
inline void moe_swiglu(uint32_t w_bits) {
    sops::load_recip_consts();
    const sfpi::vFloat w = sops::f32c(w_bits);
    moe_swiglu_vec<ROUTED>(0, w);
    moe_swiglu_vec<ROUTED>(1, w);
    moe_swiglu_vec<ROUTED>(8, w);
    moe_swiglu_vec<ROUTED>(9, w);
}
#endif

inline void op_g_tok(uint32_t D, uint32_t w_cb, uint32_t routed, uint32_t w_bits) {
    cb_wait_front(CB_X, D);
    reconfig_full_operand<SrcOrder::Reverse>(CB_X, w_cb);
    mx::mm_init<ckernel::MathFidelity::HiFi3>(CB_X, w_cb, 1, 1, 1, D);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < D; ++kt) {
        mx::mm_block<ckernel::MathFidelity::HiFi3>(CB_X, w_cb, kt, kt, 0, 1, 1, D);
    }
    for (uint32_t kt = 0; kt < D; ++kt) {
        mx::mm_block<ckernel::MathFidelity::HiFi3>(CB_X, w_cb, kt, D + kt, 1, 1, 1, D);
    }
    SOPS_INIT();
    if (routed) {
        SOPS(0, moe_swiglu<true>, w_bits);
    } else {
        SOPS(0, moe_swiglu<false>, 0u);
    }
    tile_regs_commit();
    cb_pop_front(CB_X, D);
    cb_reserve_back(CB_H, 1);
    cb_reserve_back(CB_GB, 1);
    cb_reserve_back(CB_UB, 1);
    tile_regs_wait();
    pack_reconfig_data_format<true>(CB_H);
    pack_tile(0, CB_H);
    pack_reconfig_data_format<true>(CB_GB);
    pack_tile(2, CB_GB);
    pack_reconfig_data_format<true>(CB_UB);
    pack_tile(3, CB_UB);
    tile_regs_release();
    cb_push_back(CB_H, 1);
    cb_push_back(CB_GB, 1);
    cb_push_back(CB_UB, 1);
}

inline void op_d_tok(uint32_t J, uint32_t N_d, uint32_t w_cb) {
    cb_wait_front(CB_DH, J);
    cb_wait_front(CB_ACC_IN, N_d);
    pack_reconfig_data_format<true>(CB_ACC_OUT);
    cb_reserve_back(CB_ACC_OUT, N_d);
    for (uint32_t n0 = 0; n0 < N_d; n0 += 4) {
        const uint32_t ct = (N_d - n0) < 4 ? (N_d - n0) : 4;
        tile_regs_acquire();
        reconfig_full_operand_srca(CB_ACC_IN);
        copy_init(CB_ACC_IN);
        for (uint32_t n = 0; n < ct; ++n) {
            dmk_copy_fp32(CB_ACC_IN, n0 + n, n);
        }
        reconfig_full_operand<SrcOrder::Reverse>(CB_DH, w_cb);
        mx::mm_init<ckernel::MathFidelity::HiFi3>(CB_DH, w_cb, 1, 1, 1, J);
        for (uint32_t n = 0; n < ct; ++n) {
            const uint32_t w_base = (n0 + n) * J;
            for (uint32_t kt = 0; kt < J; ++kt) {
                mx::mm_block<ckernel::MathFidelity::HiFi3>(CB_DH, w_cb, kt, w_base + kt, n, 1, 1, J);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t n = 0; n < ct; ++n) {
            pack_tile<true>(n, CB_ACC_OUT, n0 + n);
        }
        tile_regs_release();
    }
    cb_push_back(CB_ACC_OUT, N_d);
    cb_pop_front(CB_DH, J);
    cb_pop_front(CB_ACC_IN, N_d);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t ARENA = get_compile_time_arg_val(0);
    constexpr uint32_t STAGE_RING = get_compile_time_arg_val(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_DEC, CB_H);
    mx::K2State st;
    mx::k2_state_init<CB_SC>(st, STAGE_RING);
    uint32_t nrec = 0;
    for (;;) {
        cb_wait_front(CB_CTRL, 1);
        const uint32_t op = ctrl_word(0);
        if (op == OP_STOP) {
            cb_pop_front(CB_CTRL, 1);
            break;
        }
        const uint32_t a1 = ctrl_word(1);
        const uint32_t a2 = ctrl_word(2);
        const uint32_t a3 = ctrl_word(3);
        const uint32_t a4 = ctrl_word(4);
        if (op == OP_W_MX) {
            mx::decode_unit<CB_STAGE, CB_DEC>(st, a1, a2);
            cb_wait_front(CB_DEC, a1);
            cb_wait_front(CB_SC, a1);
        } else if (op == OP_W_WAIT) {
            cb_wait_front(a1, a2);
        } else if (op == OP_W_POP) {
            cb_pop_front(a1, a2);
            if (a3) {
                cb_pop_front(CB_SC, a2);
            }
        } else if (op == OP_G_TOK) {
            op_g_tok(a1, a2, a3, a4);
        } else if (op == OP_D_TOK) {
            op_d_tok(a1, a2, a3);
        }
        cb_pop_front(CB_CTRL, 1);
        ++nrec;
    }
    volatile uint32_t tt_l1_ptr* sync = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(ARENA + OFF_SYNC);
#if defined(UCK_CHLKC_UNPACK)
    sync[W_OPS_DONE] = nrec;
    sync[W_DONE_TR0] = DONE_MAGIC;
#elif defined(UCK_CHLKC_MATH)
    sync[W_DONE_TR1] = DONE_MAGIC;
#elif defined(UCK_CHLKC_PACK)
    sync[W_UNITS_TR2] = st.units;
    sync[W_TILES_TR2] = st.tiles;
    sync[W_DONE_TR2] = DONE_MAGIC;
#endif
}

#else  // ======================================== data movement (BRISC / NCRISC) ========================================
#include "api/dataflow/dataflow_api.h"

using namespace moe_tp;

namespace {

struct Ctx {
    uint32_t c, role, u, j, u_units, j_tiles, d_tiles, n_g, n_d, n_tot, epoch, arena, deadman, skew, db;
    volatile tt_l1_ptr uint32_t* sync;
    const volatile tt_l1_ptr uint32_t* sched;
};

inline Ctx ctx() {
    Ctx x;
    x.c = get_arg_val<uint32_t>(RT_C);
    x.role = get_arg_val<uint32_t>(RT_ROLE);
    x.u = get_arg_val<uint32_t>(RT_U);
    x.j = get_arg_val<uint32_t>(RT_J);
    x.u_units = get_arg_val<uint32_t>(RT_U_UNITS);
    x.j_tiles = get_arg_val<uint32_t>(RT_J_TILES);
    x.d_tiles = get_arg_val<uint32_t>(RT_D_TILES);
    x.n_g = get_arg_val<uint32_t>(RT_N_G);
    x.n_d = get_arg_val<uint32_t>(RT_N_D);
    x.n_tot = x.n_g + x.n_d;
    x.epoch = get_arg_val<uint32_t>(RT_EPOCH);
    x.arena = get_arg_val<uint32_t>(RT_ARENA);
    x.deadman = get_arg_val<uint32_t>(RT_DEADMAN);
    x.skew = get_arg_val<uint32_t>(RT_SKEW);
    x.db = get_arg_val<uint32_t>(RT_DB);
    x.sync = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_SYNC);
    x.sched = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(x.arena + OFF_SCHED);
    return x;
}

inline uint64_t xy_noc(uint32_t xy, uint32_t addr) { return get_noc_addr(xy & 0xFFFF, xy >> 16, addr); }

inline void delay_skew(uint32_t iters) {
    volatile uint32_t dummy = 0;
    for (uint32_t i = 0; i < iters; ++i) {
        dummy = dummy + 1;
    }
}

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

inline void push_ctrl(uint32_t op, uint32_t a1 = 0, uint32_t a2 = 0, uint32_t a3 = 0, uint32_t a4 = 0) {
    cb_reserve_back(CB_CTRL, 1);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_CTRL));
    p[0] = op;
    p[1] = a1;
    p[2] = a2;
    p[3] = a3;
    p[4] = a4;
    cb_push_back(CB_CTRL, 1);
}

inline void stamp(const Ctx& x, uint32_t i) { x.sync[W_STAMP + i] = static_cast<uint32_t>(get_timestamp()); }

}  // namespace

#if defined(COMPILE_FOR_NCRISC)
// ---------------------------------------------- NCRISC: loader & TRISC dispatcher --------------------------------------
void kernel_main() {
    constexpr auto mx_args = TensorAccessorArgs<0>();
    constexpr auto sh_args = TensorAccessorArgs<mx_args.next_compile_time_args_offset()>();
    constexpr auto x_args = TensorAccessorArgs<sh_args.next_compile_time_args_offset()>();
    constexpr auto acc_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const Ctx x = ctx();
    stamp(x, 0);
    if (x.skew) {
        delay_skew(x.skew);
    }
    const auto mx_pages = TensorAccessor(mx_args, get_arg_val<uint32_t>(RT_MX_ADDR));
    const auto sh_tiles = TensorAccessor(sh_args, get_arg_val<uint32_t>(RT_SH_ADDR));
    const auto x_rows = TensorAccessor(x_args, get_arg_val<uint32_t>(RT_X_ADDR));
    const auto acc_rows = TensorAccessor(acc_args, get_arg_val<uint32_t>(RT_ACC_ADDR));

    // Pre-fill staging ring exponents with 0x80
    const uint32_t st_base = get_write_ptr(CB_STAGE);
    const uint32_t st_limit = get_local_cb_interface(CB_STAGE).fifo_limit;
    const uint32_t st_pages = (st_limit - st_base) / PG_STAGE;
    for (uint32_t p = 0; p < st_pages; ++p) {
        volatile tt_l1_ptr uint32_t* e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st_base + p * PG_STAGE);
        for (uint32_t w = 0; w < 16; ++w) {
            e[w] = 0x80808080u;
        }
    }

    auto stream_mx_unit = [&](uint32_t T, uint32_t run_off) {
        const volatile tt_l1_ptr uint32_t* rec = x.sched + run_off;
        const uint32_t nr = rec[0];
        cb_reserve_back(CB_SC, T);
        uint32_t sw = get_write_ptr(CB_SC);
        for (uint32_t r = 0; r < nr; ++r) {
            const uint32_t run = rec[1 + r];
            const uint32_t page = run >> 8, s0 = (run >> 4) & 7, cnt = run & 15;
            noc_async_read(mx_pages.get_noc_addr(page, 4096 + 32 * s0), sw, 32 * cnt);
            sw += 32 * cnt;
        }
        noc_async_read_barrier();
        cb_push_back(CB_SC, T);
        for (uint32_t r = 0; r < nr; ++r) {
            const uint32_t run = rec[1 + r];
            const uint32_t page = run >> 8, s0 = (run >> 4) & 7, cnt = run & 15;
            uint32_t i = 0;
            while (i < cnt) {
                const uint32_t wr = get_write_ptr(CB_STAGE);
                const uint32_t room = (st_limit - wr) / PG_STAGE;
                const uint32_t n = (cnt - i) < room ? (cnt - i) : room;
                cb_reserve_back(CB_STAGE, n);
                for (uint32_t k = 0; k < n; ++k) {
                    noc_async_read(mx_pages.get_noc_addr(page, 512 * (s0 + i + k)), wr + k * PG_STAGE + 64, 512);
                }
                noc_async_read_barrier();
                cb_push_back(CB_STAGE, n);
                i += n;
            }
        }
    };

    const uint32_t n_exp = x.sched[0];
    uint32_t cur = 4;
    uint32_t w_bcast_epoch = 0;
    uint32_t h_land_epoch[4] = {0, 0, 0, 0};

    for (uint32_t e = 0; e < n_exp; ++e) {
        const uint32_t routed = x.sched[cur + 1];
        const uint32_t w_mode = x.sched[cur + 2];
        const uint32_t n_steps = x.sched[cur + 3];
        const uint32_t w_arg = x.sched[cur + 4];
        const uint32_t n_tok = x.sched[cur + 5];
        cur += 8;

        const uint32_t w_cb = (w_mode == 0) ? CB_DEC : CB_SH;
        const uint32_t w_tiles = (x.role == ROLE_G) ? (2 * x.d_tiles) : (x.j * x.j_tiles);

        if (n_steps > 0) {
            if (x.role == ROLE_G) {
                if (w_mode == 0) {
                    push_ctrl(OP_W_MX, w_tiles, x.db);
                    stream_mx_unit(w_tiles, w_arg);
                } else {
                    cb_reserve_back(CB_SH, w_tiles);
                    const uint32_t wr = get_write_ptr(CB_SH);
                    for (uint32_t t = 0; t < w_tiles; ++t) {
                        noc_async_read(sh_tiles.get_noc_addr(w_arg + t), wr + t * PG_SH, PG_SH);
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_SH, w_tiles);
                    push_ctrl(OP_W_WAIT, CB_SH, w_tiles);
                }
            } else {
                if (w_mode == 0) {
                    push_ctrl(OP_W_MX, w_tiles, x.db);
                    stream_mx_unit(w_tiles, w_arg);
                } else {
                    cb_reserve_back(CB_SH, w_tiles);
                    const uint32_t wr = get_write_ptr(CB_SH);
                    for (uint32_t t = 0; t < w_tiles; ++t) {
                        noc_async_read(sh_tiles.get_noc_addr(w_arg + t), wr + t * PG_SH, PG_SH);
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_SH, w_tiles);
                    push_ctrl(OP_W_WAIT, CB_SH, w_tiles);
                }
            }

            if (x.role == ROLE_G) {
                for (uint32_t s = 0; s < n_tok; ++s) {
                    const uint32_t tok = x.sched[cur + 4 * s + 0];
                    const uint32_t w_bits = x.sched[cur + 4 * s + 1];
                    cb_reserve_back(CB_X, x.d_tiles);
                    const uint32_t wr = get_write_ptr(CB_X);
                    for (uint32_t kt = 0; kt < x.d_tiles; ++kt) {
                        noc_async_read(x_rows.get_noc_addr(tok * x.d_tiles + kt), wr + kt * PG_X, PG_X);
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_X, x.d_tiles);
                    push_ctrl(OP_G_TOK, x.d_tiles, w_cb, routed, w_bits);
                }
            } else {
                const uint32_t d = x.u;
                const uint32_t N_d = x.j;
                for (uint32_t s = 0; s < n_tok; ++s) {
                    const uint32_t tok = x.sched[cur + 4 * s + 0];
                    const uint32_t u_src = x.sched[cur + 4 * s + 1];
                    h_land_epoch[u_src] += x.j_tiles;
                    wait_cnt(x, W_H_LAND0 + u_src, h_land_epoch[u_src], 0x20 + u_src);

                    cb_reserve_back(CB_DH, x.j_tiles);
                    volatile tt_l1_ptr uint32_t* dh = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_DH));
                    const volatile tt_l1_ptr uint32_t* hl =
                        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(x.arena + OFF_HLAND + (u_src * 8) * PG_H);
                    for (uint32_t w = 0; w < (x.j_tiles * PG_H) / 4; ++w) {
                        dh[w] = hl[w];
                    }
                    cb_push_back(CB_DH, x.j_tiles);

                    // Notify all J G-cores of unit u_src that this D-core copied h[u_src, :]
                    for (uint32_t jj = 0; jj < x.j_tiles; ++jj) {
                        const uint32_t gc = u_src * x.j_tiles + jj;
                        noc_semaphore_inc(xy_noc(get_arg_val<uint32_t>(RT_XY0 + gc), x.arena + OFF_SYNC + 4 * W_H_FREE), 1);
                    }
                    noc_async_atomic_barrier();

                    cb_reserve_back(CB_ACC_IN, N_d);
                    const uint32_t awr = get_write_ptr(CB_ACC_IN);
                    for (uint32_t n = 0; n < N_d; ++n) {
                        noc_async_read(acc_rows.get_noc_addr(tok * x.d_tiles + d * N_d + n), awr + n * PG_ACC_IN, PG_ACC_IN);
                    }
                    noc_async_read_barrier();
                    cb_push_back(CB_ACC_IN, N_d);
                    push_ctrl(OP_D_TOK, x.j_tiles, N_d, w_cb);
                }
            }
            push_ctrl(OP_W_POP, w_cb, w_tiles, (w_mode == 0) ? 1u : 0u);
        }
        cur += 4 * n_tok;
    }
    push_ctrl(OP_STOP);

    // Check staging ring exponents are still 0x80
    uint32_t bad = 0;
    for (uint32_t p = 0; p < st_pages; ++p) {
        const volatile tt_l1_ptr uint32_t* e = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(st_base + p * PG_STAGE);
        for (uint32_t w = 0; w < 16; ++w) {
            const uint32_t v = e[w] ^ 0x80808080u;
            bad += ((v & 0xFFu) != 0) + ((v & 0xFF00u) != 0) + ((v & 0xFF0000u) != 0) + ((v & 0xFF000000u) != 0);
        }
    }
    x.sync[W_STAGE_BAD] = bad;
    stamp(x, 1);
    x.sync[W_DONE_NC] = DONE_MAGIC;
}

#else
// ---------------------------------------------- BRISC: sender, RMW writer & expert barrier -----------------------------
void kernel_main() {
    constexpr auto mx_args = TensorAccessorArgs<0>();
    constexpr auto sh_args = TensorAccessorArgs<mx_args.next_compile_time_args_offset()>();
    constexpr auto x_args = TensorAccessorArgs<sh_args.next_compile_time_args_offset()>();
    constexpr auto acc_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto dump_args = TensorAccessorArgs<acc_args.next_compile_time_args_offset()>();
    const Ctx x = ctx();
    stamp(x, 2);
    if (x.skew) {
        delay_skew(x.skew >> 1);
    }
    const auto acc_rows = TensorAccessor(acc_args, get_arg_val<uint32_t>(RT_ACC_ADDR));
    const auto dump_rows = TensorAccessor(dump_args, get_arg_val<uint32_t>(RT_DUMP_ADDR));

    const uint32_t n_exp = x.sched[0];
    uint32_t cur = 4;
    uint32_t w_bcast_epoch = 0;
    uint32_t h_free_epoch = 0;
    uint32_t exp_bar_epoch = 0;

    for (uint32_t e = 0; e < n_exp; ++e) {
        const uint32_t w_mode = x.sched[cur + 2];
        const uint32_t n_steps = x.sched[cur + 3];
        const uint32_t n_tok = x.sched[cur + 5];
        cur += 8;

        const uint32_t w_cb = (w_mode == 0) ? CB_DEC : CB_SH;
        const uint32_t w_pg = (w_mode == 0) ? PG_DEC : PG_SH;
        const uint32_t w_tiles = (x.role == ROLE_G) ? (2 * x.d_tiles) : (x.j * x.j_tiles);
        const uint32_t w_off = (w_mode == 0) ? OFF_DEC : OFF_SH;

        if (n_steps > 0) {


            if (x.role == ROLE_G) {
                for (uint32_t s = 0; s < n_tok; ++s) {
                    const uint32_t dump_idx = x.sched[cur + 4 * s + 2];
                    cb_wait_front(CB_H, 1);
                    cb_wait_front(CB_GB, 1);
                    cb_wait_front(CB_UB, 1);
                    const uint32_t hrd = get_read_ptr(CB_H);
                    const uint32_t gbrd = get_read_ptr(CB_GB);
                    const uint32_t ubrd = get_read_ptr(CB_UB);

                    // Send h[1x32] bf16 (64 B) to every D-core d at landing slot (u * 8 + j)
                    const uint32_t land_off = OFF_HLAND + (x.u * 8 + x.j) * PG_H;
                    for (uint32_t dd = 0; dd < x.n_d; ++dd) {
                        const uint32_t dc = x.n_g + dd;
                        noc_async_write(hrd, xy_noc(get_arg_val<uint32_t>(RT_XY0 + dc), x.arena + land_off), PG_H);
                    }
                    // Also dump gb (128 B), ub (128 B), and h (64 B in a 128 B page) to DRAM dump buffer
                    noc_async_write(gbrd, dump_rows.get_noc_addr(3 * dump_idx + 0), PG_GB);
                    noc_async_write(ubrd, dump_rows.get_noc_addr(3 * dump_idx + 1), PG_UB);
                    noc_async_write(hrd, dump_rows.get_noc_addr(3 * dump_idx + 2), PG_H);
                    noc_async_write_barrier();

                    for (uint32_t dd = 0; dd < x.n_d; ++dd) {
                        const uint32_t dc = x.n_g + dd;
                        noc_semaphore_inc(xy_noc(get_arg_val<uint32_t>(RT_XY0 + dc),
                                                 x.arena + OFF_SYNC + 4 * (W_H_LAND0 + x.u)), 1);
                    }
                    noc_async_atomic_barrier();
                    cb_pop_front(CB_H, 1);
                    cb_pop_front(CB_GB, 1);
                    cb_pop_front(CB_UB, 1);

                    // Wait for all N_D D-cores to consume the h landing slot before overwriting it on next step
                    h_free_epoch += x.n_d;
                    wait_cnt(x, W_H_FREE, h_free_epoch, 0x30);
                }
            } else {
                const uint32_t d = x.u;
                const uint32_t N_d = x.j;
                for (uint32_t s = 0; s < n_tok; ++s) {
                    const uint32_t tok = x.sched[cur + 4 * s + 0];
                    cb_wait_front(CB_ACC_OUT, N_d);
                    const uint32_t ard = get_read_ptr(CB_ACC_OUT);
                    for (uint32_t n = 0; n < N_d; ++n) {
                        noc_async_write(ard + n * PG_ACC_OUT, acc_rows.get_noc_addr(tok * x.d_tiles + d * N_d + n), PG_ACC_OUT);
                    }
                    noc_async_write_barrier();
                    cb_pop_front(CB_ACC_OUT, N_d);
                }
            }
        }
        cur += 4 * n_tok;

        // Inter-expert barrier across all N_TOT cores (also prevents G-core (0,j) from overwriting partner CB_DEC/CB_SH
        // before partner finishes expert e)
        ++exp_bar_epoch;
        noc_semaphore_inc(xy_noc(get_arg_val<uint32_t>(RT_XY0 + 0), x.arena + OFF_SYNC + 4 * W_EXP_ARR), 1);
        noc_async_atomic_barrier();
        if (x.c == 0) {
            wait_cnt(x, W_EXP_ARR, exp_bar_epoch * x.n_tot, 0x40);
            for (uint32_t cc = 0; cc < x.n_tot; ++cc) {
                noc_semaphore_inc(xy_noc(get_arg_val<uint32_t>(RT_XY0 + cc), x.arena + OFF_SYNC + 4 * W_EXP_GO), 1);
            }
            noc_async_atomic_barrier();
        }
        wait_cnt(x, W_EXP_GO, exp_bar_epoch, 0x41);
    }

    stamp(x, 3);
    x.sync[W_DONE_BR] = DONE_MAGIC;
}
#endif
#endif
