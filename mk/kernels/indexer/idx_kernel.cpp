// mk41 decode indexer + compressor (stages k12_indexer_sim, k13_indexer_cards): unified 10-core program.
//
// Cores (c04_plan.json chip 1):
//   c = 0..7 (ROLE_W): shard scorers W0..W7 (32-head residue-8 split-HiFi2 q.k^T, bf16 mirror, relu * w,
//                      2x16-head sequential fp32 chunk sum, 16-bit key, 2-pass radix local top-512 & block top-k)
//   c = 8    (ROLE_Q): compressor (r2 pair-state update + 2-entry softmax pool + RMSNorm; r1 RMSNorm),
//                      entry-sharded ik owner append, and Q_idx residue-8 split + W_idx multicast to W0..W7
//   c = 9    (ROLE_S): 8-list 2-pass radix merger (exact global top-k and L20 candidate-block pool)
#include <cstdint>
#include "idx_common.hpp"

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
#include "../dmk/u2d_fp32.hpp"
#include "idx_sfpu.hpp"

using namespace idx;
using ckernel::MathFidelity;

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
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t ARENA = get_compile_time_arg_val(1);
    volatile uint32_t* meta = reinterpret_cast<volatile uint32_t*>(ARENA + OFF_META);
    const uint32_t op = meta[M_OP];

    if constexpr (ROLE == ROLE_W) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(CB_QEXP, CB_K, CB_S);
        if (op & FLAG_SCORE) {
            const uint32_t n_tiles = meta[M_NTILES];
            const bool dump_dram = (op & FLAG_DUMP_DRAM) != 0u;
            const bool synth_1m = (op & FLAG_SYNTH_1M) != 0u;
            const uint32_t qexp_tiles = synth_1m ? (2u * DT_IDX) : QEXP_TILES;
            cb_wait_front(CB_QEXP, qexp_tiles);
            cb_wait_front(CB_W, 1);
            for (uint32_t t = 0; t < n_tiles; ++t) {
                if (synth_1m) {
                    cb_wait_front(CB_KVR, DT_IDX);
                    if (t == 0u) {
                        reconfig_full_operand<SrcOrder::Reverse>(CB_QEXP, CB_KVR);
                        idx_sfpu_init();
                        pack_reconfig_data_format<true>(CB_SCORE);
                    }
                    mm_init<MathFidelity::HiFi2>(CB_QEXP, CB_KVR, 1, 1, 1, DT_IDX);
                    tile_regs_acquire();
                    for (uint32_t kt = 0; kt < DT_IDX; ++kt) {
                        mm_block<MathFidelity::HiFi2>(CB_QEXP, CB_KVR, 2 * kt + 0, kt, 0, 1, 1, DT_IDX);
                        mm_block<MathFidelity::HiFi2>(CB_QEXP, CB_KVR, 2 * kt + 1, kt, 0, 1, 1, DT_IDX);
                    }
                    copy_init(CB_W);
                    copy_tile(CB_W, 0, 3);
                    idx_score_sfpu_fast();
                    tile_regs_commit();

                    cb_reserve_back(CB_SCORE, 1);
                    tile_regs_wait();
                    pack_tile(3, CB_SCORE);
                    tile_regs_release();
                    cb_push_back(CB_SCORE, 1);
                    cb_pop_front(CB_KVR, DT_IDX);
                    continue;
                }
                // T1: tilize 32 ik rows from CB_KVR -> CB_K (DT_IDX = 4 tiles)
                reconfig_full_operand_srca(CB_KVR);
                pack_reconfig_data_format<true>(CB_K);
                tilize_init(CB_KVR, DT_IDX, CB_K);
                cb_wait_front(CB_KVR, DT_IDX);
                cb_reserve_back(CB_K, DT_IDX);
                tilize_block(CB_KVR, DT_IDX, CB_K);
                cb_push_back(CB_K, DT_IDX);
                cb_pop_front(CB_KVR, DT_IDX);
                tilize_uninit(CB_KVR, CB_K);

                // T2: residue-8 split-HiFi2 Q . K^T -> Dst[0], copy W -> Dst[3], idx_score_sfpu -> Dst[0..3]
                cb_wait_front(CB_K, DT_IDX);
                reconfig_full_operand<SrcOrder::Reverse>(CB_QEXP, CB_K);
                mm_init<MathFidelity::HiFi2>(CB_QEXP, CB_K, 1, 1, 1, DT_IDX);
                tile_regs_acquire();
                for (uint32_t kt = 0; kt < DT_IDX; ++kt) {
                    for (uint32_t r = 0; r < 8; ++r) {
                        mm_block<MathFidelity::HiFi2>(CB_QEXP, CB_K, 16 * kt + 2 * r + 0, kt, 0, 1, 1, DT_IDX);
                        mm_block<MathFidelity::HiFi2>(CB_QEXP, CB_K, 16 * kt + 2 * r + 1, kt, 0, 1, 1, DT_IDX);
                    }
                }
                reconfig_full_operand_srca(CB_W);
                copy_init(CB_W);
                copy_tile(CB_W, 0, 3);
                idx_sfpu_init();
                idx_score_sfpu();
                tile_regs_commit();

                if (dump_dram) {
                    cb_reserve_back(CB_S, 1);
                    cb_reserve_back(CB_HEAD, 1);
                    cb_reserve_back(CB_PROD, 1);
                    cb_reserve_back(CB_SCORE, 1);
                    tile_regs_wait();
                    pack_reconfig_data_format<true>(CB_S);
                    pack_tile(0, CB_S);
                    pack_tile(1, CB_HEAD);
                    pack_tile(2, CB_PROD);
                    pack_tile(3, CB_SCORE);
                    tile_regs_release();
                    cb_push_back(CB_S, 1);
                    cb_push_back(CB_HEAD, 1);
                    cb_push_back(CB_PROD, 1);
                    cb_push_back(CB_SCORE, 1);
                } else {
                    cb_reserve_back(CB_SCORE, 1);
                    tile_regs_wait();
                    pack_reconfig_data_format<true>(CB_SCORE);
                    pack_tile(3, CB_SCORE);
                    tile_regs_release();
                    cb_push_back(CB_SCORE, 1);
                }
                cb_pop_front(CB_K, DT_IDX);
            }
            cb_pop_front(CB_QEXP, qexp_tiles);
            cb_pop_front(CB_W, 1);
        }
    } else if constexpr (ROLE == ROLE_Q) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(CB_CMP_IN, CB_CMP_IN, CB_CMP_OUT);
        if ((op & FLAG_COMPRESS) && (meta[M_CMP_EMITS] != 0)) {
            const uint32_t ratio = meta[M_CMP_RATIO];
            const uint32_t inv_d = meta[M_CMP_INV_D];
            const uint32_t eps = meta[M_CMP_EPS];
            reconfig_full_operand_srca(CB_CMP_IN);
            copy_init(CB_CMP_IN);
            pack_reconfig_data_format<true>(CB_CMP_OUT);
            if (ratio == 2) {
                cb_wait_front(CB_CMP_IN, 5);
                tile_regs_acquire();
                for (uint32_t i = 0; i < 5; ++i) {
                    dmk_copy_fp32(CB_CMP_IN, i, i);
                }
                idx_sfpu_init();
                cmp_r2_sfpu(inv_d, eps);
                tile_regs_commit();
                cb_reserve_back(CB_CMP_OUT, 3);
                tile_regs_wait();
                pack_tile(0, CB_CMP_OUT);
                pack_tile(1, CB_CMP_OUT);
                pack_tile(2, CB_CMP_OUT);
                tile_regs_release();
                cb_push_back(CB_CMP_OUT, 3);
                cb_pop_front(CB_CMP_IN, 5);
            } else {
                cb_wait_front(CB_CMP_IN, 2);
                tile_regs_acquire();
                dmk_copy_fp32(CB_CMP_IN, 0, 1);
                dmk_copy_fp32(CB_CMP_IN, 1, 4);
                idx_sfpu_init();
                cmp_r1_sfpu(inv_d, eps);
                tile_regs_commit();
                cb_reserve_back(CB_CMP_OUT, 1);
                tile_regs_wait();
                pack_tile(2, CB_CMP_OUT);
                tile_regs_release();
                cb_push_back(CB_CMP_OUT, 1);
                cb_pop_front(CB_CMP_IN, 2);
            }
        }
    } else {
        compute_kernel_hw_startup<SrcOrder::Reverse>(CB_QEXP, CB_K, CB_S);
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

using namespace idx;

namespace {
struct Ctx {
    uint32_t c, role, epoch, arena, deadman;
    volatile tt_l1_ptr uint32_t* meta;
    volatile tt_l1_ptr uint32_t* sync;
};
inline Ctx ctx() {
    Ctx x;
    x.c = get_arg_val<uint32_t>(RT_C);
    x.role = get_arg_val<uint32_t>(RT_ROLE);
    x.epoch = get_arg_val<uint32_t>(RT_EPOCH);
    x.arena = get_arg_val<uint32_t>(RT_ARENA);
    x.deadman = get_arg_val<uint32_t>(RT_DEADMAN);
    x.meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_META);
    x.sync = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_SYNC);
    return x;
}
inline uint64_t xy_noc(uint32_t xy, uint32_t addr) { return get_noc_addr(xy & 0xFFFFu, xy >> 16, addr); }

__attribute__((noinline)) bool wait_cnt(const Ctx& x, uint32_t w, uint32_t target, uint32_t tag) {
    volatile tt_l1_ptr uint32_t* p = x.sync + w;
    const uint64_t t0 = get_timestamp();
    uint32_t spins = 0;
    while (static_cast<int32_t>(p[0] - target) < 0) {
        invalidate_l1_cache();
        if ((++spins & 63u) == 0u && get_timestamp() - t0 > x.deadman) {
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

// Pack first D u32 words into a 32x32 fp32 tile at dst_tile_addr (rows 0..D/32-1, zeroing remainder)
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

// Fast 32-bit paired Q_exp [kt_begin, kt_end) tile builder on Q-core for FLAG_SYNTH_1M (shared BRISC + NCRISC)
__attribute__((noinline)) void q_build_synth_range(const uint32_t* q_raw32, uint32_t* q_build32,
                                                   uint32_t kt_begin, uint32_t kt_end) {
    for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
        uint32_t* dst_hi = q_build32 + (2u * kt + 0u) * 512u;
        uint32_t* dst_lo = q_build32 + (2u * kt + 1u) * 512u;
        for (uint32_t h = 0; h < H_IDX; ++h) {
            const uint32_t* src = q_raw32 + h * (D_IDX >> 1) + 16u * kt;
            const uint32_t f_base = ((h >> 4) * 2u) * 128u + (h & 15u) * 8u;
            for (uint32_t half = 0; half < 2u; ++half) {
                const uint32_t* s_half = src + 8u * half;
                uint32_t* d_hi = dst_hi + f_base + 128u * half;
                uint32_t* d_lo = dst_lo + f_base + 128u * half;
#pragma GCC unroll 8
                for (uint32_t p = 0; p < 8u; ++p) {
                    const uint32_t qp = s_half[p];
                    d_hi[p] = qp & 0xFFFEFFFEu;
                    uint32_t lo_pair = 0u;
                    if (qp & 0x00010001u) {
                        const uint32_t q0 = qp & 0xFFFFu;
                        const uint32_t q1 = qp >> 16;
                        const uint32_t e0 = q0 & 0x7F80u;
                        const uint32_t e1 = q1 & 0x7F80u;
                        const uint32_t lo0 = ((q0 & 1u) != 0u && e0 > 0x0380u) ? ((q0 & 0x8000u) | (e0 - 0x0380u)) : 0u;
                        const uint32_t lo1 = ((q1 & 1u) != 0u && e1 > 0x0380u) ? ((q1 & 0x8000u) | (e1 - 0x0380u)) : 0u;
                        lo_pair = lo0 | (lo1 << 16);
                    }
                    d_lo[p] = lo_pair;
                }
            }
        }
    }
}

#if defined(COMPILE_FOR_BRISC)
namespace {
// Merge two adjacent sorted runs [a, m) and [m, b) from src into dst
inline __attribute__((always_inline)) void merge_adj(const uint32_t* src, uint32_t* dst, uint32_t a, uint32_t m, uint32_t b) {
    uint32_t i1 = a, i2 = m, out = a;
    if (i1 < m && i2 < b) {
        uint32_t v1 = src[i1];
        uint32_t v2 = src[i2];
        for (;;) {
            if (v1 <= v2) {
                dst[out++] = v1;
                if (++i1 == m) {
                    dst[out++] = v2;
                    ++i2;
                    break;
                }
                v1 = src[i1];
            } else {
                dst[out++] = v2;
                if (++i2 == b) {
                    dst[out++] = v1;
                    ++i1;
                    break;
                }
                v2 = src[i2];
            }
        }
    }
    while (i1 < m) {
        dst[out++] = src[i1++];
    }
    while (i2 < b) {
        dst[out++] = src[i2++];
    }
}

__attribute__((noinline)) void w_build_synth(const uint16_t* w_raw, uint32_t* w_build32) {
    for (uint32_t h = 0; h < H_IDX; ++h) {
        const uint32_t wv = w_raw[h];
        const uint32_t wp = wv | (wv << 16);
        const uint32_t f_base = ((h >> 4) * 2u) * 128u + (h & 15u) * 8u;
#pragma GCC unroll 8
        for (uint32_t p = 0; p < 8u; ++p) {
            w_build32[f_base + p] = wp;
            w_build32[f_base + 128u + p] = wp;
        }
    }
}

// Local 2-pass radix top-k on W_c over valid local entries l = 0..n_local-1 using monotone key_bucket8
// Writes packed OFF_LOCAL_TOPK:
//   [0..1023 B]:    uint16_t out_keys[512]
//   [1024..3071 B]: uint32_t out_idxs[512]
//   [3072..3583 B]: uint16_t out_hist[256] (exact key_bucket8 histogram of emitted keys)
//   [3584..3591 B]: uint32_t out_meta[2] = {out_i, max_b_emitted}
//   [3600..3663 B]: uint8_t  out_grp8_max[64] (max key_bucket8 of each 8-key group in out_keys)
__attribute__((noinline)) uint32_t w_local_select_entries(const Ctx& x, uint32_t op, uint32_t n_c, uint32_t n_local,
                                                          uint32_t k_target, bool pre_hist, uint16_t* hist) {
    constexpr uint32_t GE_CAP = 640u;
    constexpr uint32_t OVF_CAP = 2048u;
    uint16_t ge_slots[GE_CAP];
    uint16_t* ge_ovf = reinterpret_cast<uint16_t*>(x.arena + OFF_RADIX);

    const uint32_t keys_off = (op & FLAG_SYNTH_1M) ? OFF_S_BLISTS : OFF_KEYS_U16;
    const uint16_t* keys = reinterpret_cast<const uint16_t*>(x.arena + keys_off);
    const uint8_t* cand = reinterpret_cast<const uint8_t*>(x.arena + OFF_CAND_BITS);
    const uint8_t* grp8_max = reinterpret_cast<const uint8_t*>(x.arena + OFF_BKEYS_U32);
    uint16_t* out_keys = reinterpret_cast<uint16_t*>(x.arena + OFF_LOCAL_TOPK);
    uint32_t* out_idxs = reinterpret_cast<uint32_t*>(x.arena + OFF_LOCAL_TOPK + 1024u);
    uint16_t* out_hist = reinterpret_cast<uint16_t*>(x.arena + OFF_LOCAL_TOPK + 3072u);
    uint32_t* out_meta = reinterpret_cast<uint32_t*>(x.arena + OFF_LOCAL_TOPK + 3584u);
    uint8_t* out_grp8 = reinterpret_cast<uint8_t*>(x.arena + OFF_LOCAL_TOPK + 3600u);

    const bool use_cand = (op & FLAG_USE_CAND) != 0u;
    uint32_t* hist32 = reinterpret_cast<uint32_t*>(hist);
    uint32_t n_valid = 0u;
    if (pre_hist) {
        n_valid = n_local;
    } else {
        for (uint32_t i = 0; i < 128u; ++i) {
            hist32[i] = 0u;
        }
        if (!use_cand) {
            n_valid = n_local;
            const uint32_t* keys32 = reinterpret_cast<const uint32_t*>(keys);
            const uint32_t pairs = n_local >> 1;
            for (uint32_t p = 0; p < pairs; ++p) {
                const uint32_t w = keys32[p];
                hist[key_bucket8(w & 0xFFFFu)]++;
                hist[key_bucket8(w >> 16)]++;
            }
            if (n_local & 1u) {
                hist[key_bucket8(keys[n_local - 1u])]++;
            }
        } else {
            for (uint32_t l = 0; l < n_local; ++l) {
                const uint32_t j = global_index_of(x.c, l);
                if (j < n_c && cand[j >> 3] != 0u) {
                    hist[key_bucket8(keys[l])]++;
                    n_valid++;
                }
            }
        }
    }
    const uint32_t k_sel = (k_target < n_valid) ? k_target : n_valid;
    uint32_t out_i = 0u;
    if (k_sel == 0u) {
        for (uint32_t i = 0; i < 128u; ++i) {
            reinterpret_cast<uint32_t*>(out_hist)[i] = 0u;
        }
        out_meta[0] = 0u;
        out_meta[1] = 0u;
        return 0u;
    }

    uint32_t thr_b = 0u, above_b = 0u;
    for (int32_t b = 255; b >= 0; --b) {
        const uint32_t cnt = hist[b];
        if (above_b + cnt >= k_sel) {
            thr_b = static_cast<uint32_t>(b);
            break;
        }
        above_b += cnt;
    }

    // Write closed-form out_hist[0..255] before reusing hist[] for fine pass
    uint32_t max_b_emitted = thr_b;
    for (uint32_t b = 0; b < thr_b; ++b) {
        out_hist[b] = 0u;
    }
    out_hist[thr_b] = static_cast<uint16_t>(k_sel - above_b);
    for (uint32_t b = thr_b + 1u; b < 256u; ++b) {
        const uint16_t cb = hist[b];
        out_hist[b] = cb;
        if (cb != 0u) {
            max_b_emitted = b;
        }
    }

    uint32_t n_ge = 0u;
    uint32_t thr = 0u;
    uint32_t need_tie = 0u;
    auto push_ge = [&](uint16_t slot) __attribute__((always_inline)) {
        if (n_ge < GE_CAP) {
            ge_slots[n_ge] = slot;
        } else if (n_ge < GE_CAP + OVF_CAP) {
            ge_ovf[n_ge - GE_CAP] = slot;
        }
        n_ge++;
    };

    if (__builtin_expect(thr_b >= 1u && thr_b <= 254u, 1)) {
        // Fast path: bucket thr_b has exact width 4 keys [thr_b_base, thr_b_base + 4)
        const uint32_t thr_b_base = bucket8_lo(thr_b);
        const uint32_t thr_b_next = thr_b_base + 4u;
        hist32[0] = 0u;
        hist32[1] = 0u;
        if (pre_hist) {
            const uint32_t* keys32 = reinterpret_cast<const uint32_t*>(keys);
            const uint32_t n_grp8 = n_local >> 3;
            for (uint32_t g = 0; g < n_grp8; ++g) {
                if (grp8_max[g] < thr_b) {
                    continue;
                }
                const uint32_t p_base = g << 2;
#pragma GCC unroll 4
                for (uint32_t u = 0; u < 4u; ++u) {
                    const uint32_t p = p_base + u;
                    const uint32_t w = keys32[p];
                    const uint32_t kv0 = w & 0xFFFFu;
                    const uint32_t kv1 = w >> 16;
                    if (kv0 >= thr_b_base) {
                        if (kv0 < thr_b_next) {
                            hist[kv0 - thr_b_base]++;
                        }
                        push_ge(static_cast<uint16_t>(2u * p));
                    }
                    if (kv1 >= thr_b_base) {
                        if (kv1 < thr_b_next) {
                            hist[kv1 - thr_b_base]++;
                        }
                        push_ge(static_cast<uint16_t>(2u * p + 1u));
                    }
                }
            }
            for (uint32_t l = (n_grp8 << 3); l < n_local; ++l) {
                const uint32_t kv = keys[l];
                if (kv >= thr_b_base) {
                    if (kv < thr_b_next) {
                        hist[kv - thr_b_base]++;
                    }
                    push_ge(static_cast<uint16_t>(l));
                }
            }
        } else if (!use_cand) {
            const uint32_t* keys32 = reinterpret_cast<const uint32_t*>(keys);
            const uint32_t pairs = n_local >> 1;
            for (uint32_t p = 0; p < pairs; ++p) {
                const uint32_t w = keys32[p];
                const uint32_t kv0 = w & 0xFFFFu;
                const uint32_t kv1 = w >> 16;
                if (kv0 >= thr_b_base) {
                    if (kv0 < thr_b_next) {
                        hist[kv0 - thr_b_base]++;
                    }
                    push_ge(static_cast<uint16_t>(2u * p));
                }
                if (kv1 >= thr_b_base) {
                    if (kv1 < thr_b_next) {
                        hist[kv1 - thr_b_base]++;
                    }
                    push_ge(static_cast<uint16_t>(2u * p + 1u));
                }
            }
            if (n_local & 1u) {
                const uint32_t l = n_local - 1u;
                const uint32_t kv = keys[l];
                if (kv >= thr_b_base) {
                    if (kv < thr_b_next) {
                        hist[kv - thr_b_base]++;
                    }
                    push_ge(static_cast<uint16_t>(l));
                }
            }
        } else {
            for (uint32_t l = 0; l < n_local; ++l) {
                const uint32_t j = global_index_of(x.c, l);
                if (j < n_c && cand[j >> 3] != 0u) {
                    const uint32_t kv = keys[l];
                    if (kv >= thr_b_base) {
                        if (kv < thr_b_next) {
                            hist[kv - thr_b_base]++;
                        }
                        push_ge(static_cast<uint16_t>(l));
                    }
                }
            }
        }
        uint32_t thr_lo = 0u, above_lo = 0u;
        const uint32_t rem = k_sel - above_b;
        for (int32_t lo = 3; lo >= 0; --lo) {
            const uint32_t cnt = hist[lo];
            if (above_lo + cnt >= rem) {
                thr_lo = static_cast<uint32_t>(lo);
                break;
            }
            above_lo += cnt;
        }
        thr = thr_b_base + thr_lo;
        need_tie = rem - above_lo;
    } else {
        // Fallback for coarse edge buckets thr_b == 0 or thr_b == 255
        for (uint32_t i = 0; i < 128u; ++i) {
            hist32[i] = 0u;
        }
        for (uint32_t l = 0; l < n_local; ++l) {
            const uint32_t j = global_index_of(x.c, l);
            if (j < n_c && (!use_cand || cand[j >> 3] != 0u)) {
                hist[keys[l] >> 8]++;
            }
        }
        uint32_t thr_hi = 0u, above_hi = 0u;
        for (int32_t hi = 255; hi >= 0; --hi) {
            const uint32_t cnt = hist[hi];
            if (above_hi + cnt >= k_sel) {
                thr_hi = static_cast<uint32_t>(hi);
                break;
            }
            above_hi += cnt;
        }
        for (uint32_t i = 0; i < 128u; ++i) {
            hist32[i] = 0u;
        }
        const uint32_t thr_hi_base = thr_hi << 8;
        for (uint32_t l = 0; l < n_local; ++l) {
            const uint32_t j = global_index_of(x.c, l);
            if (j < n_c && (!use_cand || cand[j >> 3] != 0u)) {
                const uint32_t kv = keys[l];
                if (kv >= thr_hi_base) {
                    if ((kv >> 8) == thr_hi) {
                        hist[kv & 0xFFu]++;
                    }
                    push_ge(static_cast<uint16_t>(l));
                }
            }
        }
        uint32_t thr_lo = 0u, above_lo = 0u;
        const uint32_t rem = k_sel - above_hi;
        for (int32_t lo = 255; lo >= 0; --lo) {
            const uint32_t cnt = hist[lo];
            if (above_lo + cnt >= rem) {
                thr_lo = static_cast<uint32_t>(lo);
                break;
            }
            above_lo += cnt;
        }
        thr = (thr_hi << 8) | thr_lo;
        need_tie = rem - above_lo;
    }

    uint32_t cur_gmax = 0u;
    if (n_ge <= GE_CAP + OVF_CAP) {
        for (uint32_t gi = 0; gi < n_ge; ++gi) {
            const uint32_t l = (gi < GE_CAP) ? ge_slots[gi] : ge_ovf[gi - GE_CAP];
            const uint32_t kv = keys[l];
            if (kv > thr || (kv == thr && need_tie > 0u)) {
                if (kv == thr) {
                    need_tie--;
                }
                out_keys[out_i] = static_cast<uint16_t>(kv);
                out_idxs[out_i] = global_index_of(x.c, l);
                if (kv > cur_gmax) {
                    cur_gmax = kv;
                }
                out_i++;
                if ((out_i & 7u) == 0u) {
                    out_grp8[(out_i >> 3) - 1u] = static_cast<uint8_t>(key_bucket8(cur_gmax));
                    cur_gmax = 0u;
                }
            }
        }
    } else {
        for (uint32_t l = 0; l < n_local; ++l) {
            const uint32_t j = global_index_of(x.c, l);
            if (j < n_c && (!use_cand || cand[j >> 3] != 0u)) {
                const uint32_t kv = keys[l];
                if (kv > thr || (kv == thr && need_tie > 0u)) {
                    if (kv == thr) {
                        need_tie--;
                    }
                    out_keys[out_i] = static_cast<uint16_t>(kv);
                    out_idxs[out_i] = j;
                    if (kv > cur_gmax) {
                        cur_gmax = kv;
                    }
                    out_i++;
                    if ((out_i & 7u) == 0u) {
                        out_grp8[(out_i >> 3) - 1u] = static_cast<uint8_t>(key_bucket8(cur_gmax));
                        cur_gmax = 0u;
                    }
                }
            }
        }
    }
    if (out_i & 7u) {
        out_grp8[out_i >> 3] = static_cast<uint8_t>(key_bucket8(cur_gmax));
    }
    if (out_i & 1u) {
        out_keys[out_i] = 0u;
    }
    out_meta[0] = out_i;
    out_meta[1] = max_b_emitted;
    return out_i;
}

// Local 2-pass radix top-k over 8-entry candidate blocks on W_c
__attribute__((noinline)) uint32_t w_local_select_blocks(const Ctx& x, uint32_t op, uint32_t n_c, uint32_t topk_blocks,
                                                         uint16_t* hist) {
    const uint32_t keys_off = (op & FLAG_SYNTH_1M) ? OFF_S_BLISTS : OFF_KEYS_U16;
    const uint32_t bkeys_off = (op & FLAG_SYNTH_1M) ? OFF_S_TIES : OFF_BKEYS_U32;
    const uint16_t* keys = reinterpret_cast<const uint16_t*>(x.arena + keys_off);
    uint32_t* bkeys = reinterpret_cast<uint32_t*>(x.arena + bkeys_off);
    uint32_t* out = reinterpret_cast<uint32_t*>(x.arena + OFF_LOCAL_BLOCKS);

    const uint32_t nb = (n_c + 7u) >> 3;
    const uint32_t pinned_b = (n_c > 0u) ? ((n_c - 1u) >> 3) : INVALID_IDX;
    const uint32_t nb_local = (nb > x.c) ? (((nb - 1u - x.c) >> 3) + 1u) : 0u;
    for (uint32_t i = 0; i < 256u; ++i) {
        hist[i] = 0u;
    }
    uint32_t hist256 = 0u;
    for (uint32_t lb = 0; lb < nb_local; ++lb) {
        const uint32_t b = (lb << 3) | x.c;
        uint32_t bk = 0u;
        if (b == pinned_b) {
            bk = PINNED_BLOCK_KEY;
        } else {
            for (uint32_t m = 0; m < 8u; ++m) {
                if ((b << 3) + m < n_c) {
                    const uint32_t kv = keys[(lb << 3) + m];
                    if (kv > bk) {
                        bk = kv;
                    }
                }
            }
        }
        bkeys[lb] = bk;
        const uint32_t hi = bk >> 8;
        if (hi == 256u) {
            hist256++;
        } else {
            hist[hi]++;
        }
    }
    uint32_t k_sel = (topk_blocks < nb_local) ? topk_blocks : nb_local;
    if (k_sel > MAX_TOPK) {
        k_sel = MAX_TOPK;
    }
    uint32_t out_i = 0u;
    if (k_sel > 0u) {
        uint32_t thr_hi = 0u, above_hi = 0u;
        for (int32_t hi = 256; hi >= 0; --hi) {
            const uint32_t cnt = (hi == 256) ? hist256 : hist[hi];
            if (above_hi + cnt >= k_sel) {
                thr_hi = static_cast<uint32_t>(hi);
                break;
            }
            above_hi += cnt;
        }
        for (uint32_t i = 0; i < 256u; ++i) {
            hist[i] = 0u;
        }
        for (uint32_t lb = 0; lb < nb_local; ++lb) {
            const uint32_t bk = bkeys[lb];
            if ((bk >> 8) == thr_hi) {
                hist[bk & 0xFFu]++;
            }
        }
        uint32_t thr_lo = 0u, above_lo = 0u;
        const uint32_t rem = k_sel - above_hi;
        for (int32_t lo = 255; lo >= 0; --lo) {
            const uint32_t cnt = hist[lo];
            if (above_lo + cnt >= rem) {
                thr_lo = static_cast<uint32_t>(lo);
                break;
            }
            above_lo += cnt;
        }
        const uint32_t thr = (thr_hi << 8) | thr_lo;
        uint32_t need_tie = rem - above_lo;
        for (uint32_t lb = 0; lb < nb_local; ++lb) {
            const uint32_t bk = bkeys[lb];
            const uint32_t b = (lb << 3) | x.c;
            if (bk > thr) {
                out[2 * out_i + 0] = bk;
                out[2 * out_i + 1] = b;
                out_i++;
            } else if (bk == thr && need_tie > 0u) {
                out[2 * out_i + 0] = bk;
                out[2 * out_i + 1] = b;
                out_i++;
                need_tie--;
            }
        }
    }
    if (out_i < MAX_TOPK) {
        out[2 * out_i + 0] = INVALID_IDX;
        out[2 * out_i + 1] = INVALID_IDX;
    }
    return out_i;
}

// Fast S-core 8-list entry merger + 8-run merge sort (uses packed OFF_LOCAL_TOPK in OFF_S_LISTS)
// In the fast path (1 <= thr_b <= 254), each slot in ge_slots / ge_ovf packs:
//   bits [15..12] = tag (0..3 for kv - thr_b_base when kv in thr_b; 4 when kv >= thr_b_next)
//   bits [11..9]  = chip w (0..7)
//   bits [8..0]   = entry index e (0..511)
// This completely eliminates re-reading keys16[e] from L1 in Step 3 and Step 4!
__attribute__((noinline)) uint32_t s_merge_8_lists_entries(const Ctx& x, uint32_t k_target, uint32_t* out_idx,
                                                           uint16_t* hist_lo) {
    constexpr uint32_t GE_CAP = 640u;
    constexpr uint32_t OVF_CAP = 2048u;
    uint16_t ge_slots[GE_CAP];
    uint16_t* ge_ovf = reinterpret_cast<uint16_t*>(x.arena + OFF_RADIX);
    uint16_t len_w[N_W];
    uint16_t max_b_w[N_W];
    uint16_t run_end[N_W + 1u];

    const uint32_t* lists = reinterpret_cast<const uint32_t*>(x.arena + OFF_S_LISTS);
    uint32_t* ties = reinterpret_cast<uint32_t*>(x.arena + OFF_S_TIES);
    uint32_t* ties2 = ties + 512u;

    uint32_t n_valid = 0u;
    uint32_t top_b = 0u;
    for (uint32_t w = 0; w < N_W; ++w) {
        const uint32_t* lw = lists + w * 1024u;
        const uint32_t cw = lw[896u];
        const uint32_t mw = lw[897u];
        len_w[w] = static_cast<uint16_t>(cw);
        max_b_w[w] = static_cast<uint16_t>(mw);
        n_valid += cw;
        if (cw > 0u && mw > top_b) {
            top_b = mw;
        }
    }
    const uint32_t k_sel = (k_target < n_valid) ? k_target : n_valid;
    if (k_sel == 0u) {
        return 0u;
    }

    // 1. Find thr_b directly from the 8 chips' precomputed out_hist[b] (top-down from top_b)
    uint32_t thr_b = 0u, above_b = 0u;
    for (int32_t b = static_cast<int32_t>(top_b); b >= 0; --b) {
        uint32_t cnt = 0u;
        for (uint32_t w = 0; w < N_W; ++w) {
            const uint16_t* hw = reinterpret_cast<const uint16_t*>(lists + w * 1024u + 768u);
            cnt += hw[b];
        }
        if (above_b + cnt >= k_sel) {
            thr_b = static_cast<uint32_t>(b);
            break;
        }
        above_b += cnt;
    }

    uint32_t* hlo32 = reinterpret_cast<uint32_t*>(hist_lo);
    uint32_t n_ge = 0u;
    uint32_t thr = 0u;
    uint32_t thr_lo_tag = 0u;
    uint32_t need_tie = 0u;
    const bool fast_b = (thr_b >= 1u && thr_b <= 254u);

    auto push_ge = [&](uint16_t slot) __attribute__((always_inline)) {
        if (n_ge < GE_CAP) {
            ge_slots[n_ge] = slot;
        } else if (n_ge < GE_CAP + OVF_CAP) {
            ge_ovf[n_ge - GE_CAP] = slot;
        }
        n_ge++;
    };

    if (__builtin_expect(fast_b, 1)) {
        // 2a. Fast path: bucket thr_b has exact width 4 keys [thr_b_base, thr_b_base + 4)
        const uint32_t thr_b_base = bucket8_lo(thr_b);
        const uint32_t thr_b_next = thr_b_base + 4u;
        hlo32[0] = 0u;
        hlo32[1] = 0u;
        for (uint32_t w = 0; w < N_W; ++w) {
            const uint32_t cnt_w = len_w[w];
            if (cnt_w == 0u || max_b_w[w] < thr_b) {
                continue;
            }
            const uint32_t* lw = lists + w * 1024u;
            const uint16_t* keys16 = reinterpret_cast<const uint16_t*>(lw);
            const uint8_t* grp8 = reinterpret_cast<const uint8_t*>(lw + 900u);
            const uint32_t n_grp8 = cnt_w >> 3;
            const uint32_t base_slot = w << 9;
            for (uint32_t g = 0; g < n_grp8; ++g) {
                if (grp8[g] < thr_b) {
                    continue;
                }
                const uint32_t p_base = g << 2;
#pragma GCC unroll 4
                for (uint32_t u = 0; u < 4u; ++u) {
                    const uint32_t p = p_base + u;
                    const uint32_t kw = lw[p];
                    const uint32_t kv0 = kw & 0xFFFFu;
                    const uint32_t kv1 = kw >> 16;
                    if (kv0 >= thr_b_base) {
                        uint32_t tag = 4u;
                        if (kv0 < thr_b_next) {
                            tag = kv0 - thr_b_base;
                            hist_lo[tag]++;
                        }
                        push_ge(static_cast<uint16_t>((tag << 12) | base_slot | (2u * p)));
                    }
                    if (kv1 >= thr_b_base) {
                        uint32_t tag = 4u;
                        if (kv1 < thr_b_next) {
                            tag = kv1 - thr_b_base;
                            hist_lo[tag]++;
                        }
                        push_ge(static_cast<uint16_t>((tag << 12) | base_slot | (2u * p + 1u)));
                    }
                }
            }
            for (uint32_t e = (n_grp8 << 3); e < cnt_w; ++e) {
                const uint32_t kv = keys16[e];
                if (kv >= thr_b_base) {
                    uint32_t tag = 4u;
                    if (kv < thr_b_next) {
                        tag = kv - thr_b_base;
                        hist_lo[tag]++;
                    }
                    push_ge(static_cast<uint16_t>((tag << 12) | base_slot | e));
                }
            }
        }
        uint32_t thr_lo = 0u, above_lo = 0u;
        const uint32_t rem = k_sel - above_b;
        for (int32_t lo = 3; lo >= 0; --lo) {
            const uint32_t cnt = hist_lo[lo];
            if (above_lo + cnt >= rem) {
                thr_lo = static_cast<uint32_t>(lo);
                break;
            }
            above_lo += cnt;
        }
        thr_lo_tag = thr_lo;
        thr = thr_b_base + thr_lo;
        need_tie = rem - above_lo;
    } else {
        // 2b. Fallback for coarse edge buckets thr_b == 0 or thr_b == 255
        for (uint32_t i = 0; i < 128u; ++i) {
            hlo32[i] = 0u;
        }
        for (uint32_t w = 0; w < N_W; ++w) {
            const uint16_t* keys16 = reinterpret_cast<const uint16_t*>(lists + w * 1024u);
            const uint32_t cnt_w = len_w[w];
            for (uint32_t e = 0; e < cnt_w; ++e) {
                hist_lo[keys16[e] >> 8]++;
            }
        }
        uint32_t thr_hi = 0u, above_hi = 0u;
        for (int32_t hi = 255; hi >= 0; --hi) {
            const uint32_t cnt = hist_lo[hi];
            if (above_hi + cnt >= k_sel) {
                thr_hi = static_cast<uint32_t>(hi);
                break;
            }
            above_hi += cnt;
        }
        for (uint32_t i = 0; i < 128u; ++i) {
            hlo32[i] = 0u;
        }
        const uint32_t thr_hi_base = thr_hi << 8;
        for (uint32_t w = 0; w < N_W; ++w) {
            const uint16_t* keys16 = reinterpret_cast<const uint16_t*>(lists + w * 1024u);
            const uint32_t cnt_w = len_w[w];
            const uint32_t base_slot = w << 9;
            for (uint32_t e = 0; e < cnt_w; ++e) {
                const uint32_t kv = keys16[e];
                if (kv >= thr_hi_base) {
                    if ((kv >> 8) == thr_hi) {
                        hist_lo[kv & 0xFFu]++;
                    }
                    push_ge(static_cast<uint16_t>(base_slot + e));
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
        thr = (thr_hi << 8) | thr_lo;
        need_tie = rem - above_lo;
    }

    // 3. Determine tie_max_idx in 1-cycle local Data RAM (hlo32[0..127]) when possible
    uint32_t tie_max_idx = INVALID_IDX;
    if (need_tie > 0u) {
        uint32_t n_ties = 0u;
        if (__builtin_expect(fast_b && n_ge <= GE_CAP + OVF_CAP, 1)) {
            for (uint32_t gi = 0; gi < n_ge; ++gi) {
                const uint32_t slot = (gi < GE_CAP) ? ge_slots[gi] : ge_ovf[gi - GE_CAP];
                if ((slot >> 12) == thr_lo_tag) {
                    const uint32_t w = (slot >> 9) & 7u;
                    const uint32_t e = slot & 511u;
                    const uint32_t* idxs = lists + w * 1024u + 256u;
                    const uint32_t idx = idxs[e];
                    if (n_ties < 128u) {
                        hlo32[n_ties] = idx;
                    }
                    ties[n_ties++] = idx;
                }
            }
        } else {
            for (uint32_t w = 0; w < N_W; ++w) {
                const uint16_t* keys16 = reinterpret_cast<const uint16_t*>(lists + w * 1024u);
                const uint32_t* idxs = lists + w * 1024u + 256u;
                const uint32_t cnt_w = len_w[w];
                for (uint32_t e = 0; e < cnt_w; ++e) {
                    if (keys16[e] == thr) {
                        const uint32_t idx = idxs[e];
                        if (n_ties < 128u) {
                            hlo32[n_ties] = idx;
                        }
                        ties[n_ties++] = idx;
                    }
                }
            }
        }
        if (n_ties <= need_tie) {
            tie_max_idx = 0xFFFFFFFEu;
        } else {
            uint32_t* tbuf = (n_ties <= 128u) ? hlo32 : ties;
            for (uint32_t i = 1; i < n_ties; ++i) {
                const uint32_t v = tbuf[i];
                uint32_t j = i;
                while (j > 0u && tbuf[j - 1u] > v) {
                    tbuf[j] = tbuf[j - 1u];
                    --j;
                }
                tbuf[j] = v;
            }
            tie_max_idx = tbuf[need_tie - 1u];
        }
    }

    // 4. Emit 8 sorted runs (one per chip w = 0..7) into out_idx (ZERO keys16 L1 loads on fast path!)
    uint32_t n_out = 0u;
    run_end[0] = 0u;
    if (__builtin_expect(fast_b && n_ge <= GE_CAP + OVF_CAP, 1)) {
        uint32_t gi = 0u;
        for (uint32_t w = 0; w < N_W; ++w) {
            const uint32_t* idxs = lists + w * 1024u + 256u;
            while (gi < n_ge) {
                const uint32_t slot = (gi < GE_CAP) ? ge_slots[gi] : ge_ovf[gi - GE_CAP];
                if (((slot >> 9) & 7u) != w) {
                    break;
                }
                gi++;
                const uint32_t tag = slot >> 12;
                const uint32_t e = slot & 511u;
                if (tag > thr_lo_tag) {
                    out_idx[n_out++] = idxs[e];
                } else if (tag == thr_lo_tag && tie_max_idx != INVALID_IDX) {
                    const uint32_t idx = idxs[e];
                    if (idx <= tie_max_idx) {
                        out_idx[n_out++] = idx;
                    }
                }
            }
            run_end[w + 1u] = static_cast<uint16_t>(n_out);
        }
    } else {
        for (uint32_t w = 0; w < N_W; ++w) {
            const uint16_t* keys16 = reinterpret_cast<const uint16_t*>(lists + w * 1024u);
            const uint32_t* idxs = lists + w * 1024u + 256u;
            const uint32_t cnt_w = len_w[w];
            for (uint32_t e = 0; e < cnt_w; ++e) {
                const uint32_t kv = keys16[e];
                if (kv > thr) {
                    out_idx[n_out++] = idxs[e];
                } else if (kv == thr && tie_max_idx != INVALID_IDX) {
                    const uint32_t idx = idxs[e];
                    if (idx <= tie_max_idx) {
                        out_idx[n_out++] = idx;
                    }
                }
            }
            run_end[w + 1u] = static_cast<uint16_t>(n_out);
        }
    }

    // 5. 3-round 2-way merge tree (8 -> 4 -> 2 -> 1), using 1-cycle LDM ge_slots for Round 2 when run_end[4] <= 320
    for (uint32_t p = 0; p < 4u; ++p) {
        merge_adj(out_idx, ties, run_end[2u * p], run_end[2u * p + 1u], run_end[2u * p + 2u]);
    }
    uint32_t* ldm_ge32 = reinterpret_cast<uint32_t*>(ge_slots);
    if (run_end[4] <= (GE_CAP >> 1) && static_cast<uint32_t>(run_end[8] - run_end[4]) <= (GE_CAP >> 1)) {
        merge_adj(ties, ldm_ge32, run_end[0], run_end[2], run_end[4]);
        merge_adj(ties, ties2, run_end[4], run_end[6], run_end[8]);
        // Final merge from ldm_ge32 [0..run_end[4]) and ties2 [run_end[4]..run_end[8]) into out_idx
        const uint32_t m = run_end[4], b = run_end[8];
        uint32_t i1 = 0u, i2 = m, out = 0u;
        if (i1 < m && i2 < b) {
            uint32_t v1 = ldm_ge32[i1];
            uint32_t v2 = ties2[i2];
            for (;;) {
                if (v1 <= v2) {
                    out_idx[out++] = v1;
                    if (++i1 == m) {
                        out_idx[out++] = v2;
                        ++i2;
                        break;
                    }
                    v1 = ldm_ge32[i1];
                } else {
                    out_idx[out++] = v2;
                    if (++i2 == b) {
                        out_idx[out++] = v1;
                        ++i1;
                        break;
                    }
                    v2 = ties2[i2];
                }
            }
        }
        while (i1 < m) {
            out_idx[out++] = ldm_ge32[i1++];
        }
        while (i2 < b) {
            out_idx[out++] = ties2[i2++];
        }
    } else {
        for (uint32_t p = 0; p < 2u; ++p) {
            merge_adj(ties, ties2, run_end[4u * p], run_end[4u * p + 2u], run_end[4u * p + 4u]);
        }
        merge_adj(ties2, out_idx, run_end[0], run_end[4], run_end[8]);
    }
    return n_out;
}

// S-core 8-list 2-pass radix merger for candidate blocks (OFF_S_BLISTS)
__attribute__((noinline)) uint32_t s_merge_8_lists(const Ctx& x, uint32_t lists_off, uint32_t k_target, uint32_t max_hi,
                                                   uint32_t* out_idx, uint16_t* hist) {
    constexpr uint32_t GE_CAP = 544u;
    uint16_t ge_slots[GE_CAP];
    uint16_t len_w[N_W];

    const uint32_t* lists = reinterpret_cast<const uint32_t*>(x.arena + lists_off);
    uint32_t* ties = reinterpret_cast<uint32_t*>(x.arena + OFF_S_TIES);

    for (uint32_t i = 0; i < 256u; ++i) {
        hist[i] = 0u;
    }
    uint32_t hist256 = 0u;
    uint32_t n_valid = 0u;
    for (uint32_t w = 0; w < N_W; ++w) {
        const uint32_t* lw = lists + w * (2u * MAX_TOPK);
        uint32_t e = 0u;
        for (; e < MAX_TOPK; ++e) {
            const uint32_t kv = lw[2u * e + 0u];
            if (kv == INVALID_IDX) {
                break;
            }
            const uint32_t hi = kv >> 8;
            if (hi == 256u) {
                hist256++;
            } else {
                hist[hi]++;
            }
        }
        len_w[w] = static_cast<uint16_t>(e);
        n_valid += e;
    }
    const uint32_t k_sel = (k_target < n_valid) ? k_target : n_valid;
    if (k_sel == 0u) {
        return 0u;
    }
    uint32_t thr_hi = 0u, above_hi = 0u;
    for (int32_t hi = static_cast<int32_t>(max_hi); hi >= 0; --hi) {
        const uint32_t cnt = (hi == 256) ? hist256 : hist[hi];
        if (above_hi + cnt >= k_sel) {
            thr_hi = static_cast<uint32_t>(hi);
            break;
        }
        above_hi += cnt;
    }
    for (uint32_t i = 0; i < 256u; ++i) {
        hist[i] = 0u;
    }
    uint32_t n_ge = 0u;
    const uint32_t thr_hi_base = thr_hi << 8;
    for (uint32_t w = 0; w < N_W; ++w) {
        const uint32_t* lw = lists + w * (2u * MAX_TOPK);
        const uint32_t cnt_w = len_w[w];
        const uint32_t base_i = w * MAX_TOPK;
        for (uint32_t e = 0; e < cnt_w; ++e) {
            const uint32_t kv = lw[2u * e + 0u];
            if (kv >= thr_hi_base) {
                if ((kv >> 8) == thr_hi) {
                    hist[kv & 0xFFu]++;
                }
                if (n_ge < GE_CAP) {
                    ge_slots[n_ge] = static_cast<uint16_t>(base_i + e);
                }
                n_ge++;
            }
        }
    }
    uint32_t thr_lo = 0u, above_lo = 0u;
    const uint32_t rem = k_sel - above_hi;
    for (int32_t lo = 255; lo >= 0; --lo) {
        const uint32_t cnt = hist[lo];
        if (above_lo + cnt >= rem) {
            thr_lo = static_cast<uint32_t>(lo);
            break;
        }
        above_lo += cnt;
    }
    const uint32_t thr = (thr_hi << 8) | thr_lo;
    const uint32_t need_tie = rem - above_lo;
    uint32_t n_out = 0u, n_ties = 0u;
    if (n_ge <= GE_CAP) {
        for (uint32_t gi = 0; gi < n_ge; ++gi) {
            const uint32_t i = ge_slots[gi];
            const uint32_t kv = lists[2u * i + 0u];
            if (kv > thr) {
                out_idx[n_out++] = lists[2u * i + 1u];
            } else if (kv == thr && need_tie > 0u) {
                ties[n_ties++] = lists[2u * i + 1u];
            }
        }
    } else {
        for (uint32_t w = 0; w < N_W; ++w) {
            const uint32_t cnt_w = len_w[w];
            const uint32_t base_i = w * MAX_TOPK;
            for (uint32_t e = 0; e < cnt_w; ++e) {
                const uint32_t i = base_i + e;
                const uint32_t kv = lists[2u * i + 0u];
                if (kv > thr) {
                    out_idx[n_out++] = lists[2u * i + 1u];
                } else if (kv == thr && need_tie > 0u) {
                    ties[n_ties++] = lists[2u * i + 1u];
                }
            }
        }
    }
    if (need_tie > 0u) {
        uint32_t* ldm_ties = reinterpret_cast<uint32_t*>(ge_slots);
        if (n_ties <= (GE_CAP >> 1)) {
            for (uint32_t i = 0; i < n_ties; ++i) {
                ldm_ties[i] = ties[i];
            }
            for (uint32_t i = 1; i < n_ties; ++i) {
                const uint32_t v = ldm_ties[i];
                uint32_t j = i;
                while (j > 0u && ldm_ties[j - 1u] > v) {
                    ldm_ties[j] = ldm_ties[j - 1u];
                    --j;
                }
                ldm_ties[j] = v;
            }
            for (uint32_t i = 0; i < need_tie && i < n_ties; ++i) {
                out_idx[n_out++] = ldm_ties[i];
            }
        } else {
            for (uint32_t i = 1; i < n_ties; ++i) {
                const uint32_t v = ties[i];
                uint32_t j = i;
                while (j > 0u && ties[j - 1u] > v) {
                    ties[j] = ties[j - 1u];
                    --j;
                }
                ties[j] = v;
            }
            for (uint32_t i = 0; i < need_tie && i < n_ties; ++i) {
                out_idx[n_out++] = ties[i];
            }
        }
    }
    return n_out;
}
}  // namespace

void kernel_main() {
    uint16_t ldm_hist[256];
    constexpr auto out_args = TensorAccessorArgs<0>();
    const Ctx x = ctx();
    const uint32_t op = x.meta[M_OP];
    x.sync[W_ECHO + 2] = x.role;
    x.sync[W_ECHO + 3] = op;
    stamp(x, 2);

    if (x.role == ROLE_Q) {
        // 1. Compressor output unpack (if FLAG_COMPRESS and emits)
        if ((op & FLAG_COMPRESS) && (x.meta[M_CMP_EMITS] != 0u)) {
            const uint32_t ratio = x.meta[M_CMP_RATIO];
            const uint32_t D = x.meta[M_CMP_D];
            if (ratio == 2u) {
                cb_wait_front(CB_CMP_OUT, 3);
                const uint32_t rd = get_read_ptr(CB_CMP_OUT);
                unpack_f32_tile_to_vec(rd + 0 * PG_CMP_OUT, D,
                                       reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_CMP_POOLED), false);
                unpack_f32_tile_to_vec(rd + 1 * PG_CMP_OUT, D,
                                       reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_CMP_POOLED_BF16),
                                       true);
                unpack_f32_tile_to_vec(rd + 2 * PG_CMP_OUT, D,
                                       reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_CMP_LATENT), true);
                cb_pop_front(CB_CMP_OUT, 3);
            } else {
                cb_wait_front(CB_CMP_OUT, 1);
                const uint32_t rd = get_read_ptr(CB_CMP_OUT);
                unpack_f32_tile_to_vec(rd, D,
                                       reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_CMP_LATENT), true);
                cb_pop_front(CB_CMP_OUT, 1);
            }
        }
        // 2. Entry-sharded ik append from Q to owner W_c
        if (op & FLAG_APPEND_IK) {
            const uint32_t entry = x.meta[M_APPEND_ENTRY];
            const uint32_t D = x.meta[M_APPEND_D];
            const uint32_t own = owner_of(entry);
            const uint32_t lslot = local_index_of(entry);
            volatile tt_l1_ptr uint32_t* am = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_APPEND_META);
            am[0] = own;
            am[1] = lslot;
            am[2] = entry;
            const uint32_t own_xy = get_arg_val<uint32_t>(RT_XY0 + own);
            noc_async_write(x.arena + OFF_APPEND_ROW, xy_noc(own_xy, x.arena + OFF_APPEND_LAND), 2u * D);
            noc_async_write_barrier();
            noc_semaphore_inc(xy_noc(own_xy, x.arena + OFF_SYNC + 4u * W_APPEND_CNT), 1u);
        }
        // 3. Q_idx residue-8 split & W_idx build + send to W0..W7 (or active W_chip in FLAG_AG8)
        if (op & FLAG_SCORE) {
            if (op & FLAG_AG8) {
                wait_cnt(x, W_C_GO, x.meta[M_SCORE_EPOCH], 0x11u);
            }
            const uint16_t* q_raw = reinterpret_cast<const uint16_t*>(x.arena + OFF_Q_RAW);
            const uint16_t* w_raw = reinterpret_cast<const uint16_t*>(x.arena + OFF_W_RAW);
            uint16_t* w_build = reinterpret_cast<uint16_t*>(x.arena + OFF_W_BUILD);
            const bool synth_1m = (op & FLAG_SYNTH_1M) != 0u;
            const uint32_t qexp_src_off = synth_1m ? OFF_S_LISTS : OFF_QEXP_BUILD;
            uint16_t* q_build = reinterpret_cast<uint16_t*>(x.arena + qexp_src_off);

            if (synth_1m) {
                // BRISC builds kt = 0..1 + W and sends them over NOC_1 while NCRISC builds kt = 2..3 and sends over NOC_0
                q_build_synth_range(reinterpret_cast<const uint32_t*>(q_raw), reinterpret_cast<uint32_t*>(q_build),
                                    0u, 2u);
                w_build_synth(w_raw, reinterpret_cast<uint32_t*>(w_build));
                const uint32_t half_bytes = DT_IDX * PG_QEXP; // 4 * 2048 = 8192 B
                for (uint32_t w = 0; w < N_W; ++w) {
                    const uint32_t wxy = get_arg_val<uint32_t>(RT_XY0 + w);
                    noc_async_write(x.arena + qexp_src_off, xy_noc(wxy, x.arena + OFF_QEXP), half_bytes);
                    noc_async_write(x.arena + OFF_W_BUILD, xy_noc(wxy, x.arena + OFF_W), SZ_W_BUILD);
                }
                noc_async_write_barrier();
                wait_cnt(x, W_ECHO + 7, x.meta[M_SCORE_EPOCH], 0x12u);
                for (uint32_t w = 0; w < N_W; ++w) {
                    const uint32_t wxy = get_arg_val<uint32_t>(RT_XY0 + w);
                    noc_semaphore_inc(xy_noc(wxy, x.arena + OFF_SYNC + 4u * W_Q_CNT), 1u);
                }
            } else {
                if (x.meta[M_SCORE_EPOCH] <= 1u) {
                    uint32_t* qb32 = reinterpret_cast<uint32_t*>(q_build);
                    for (uint32_t i = 0; i < (SZ_QEXP_BUILD >> 2); ++i) {
                        qb32[i] = 0u;
                    }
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
                            const uint32_t r = c & 7u;
                            const uint32_t tidx = bf16_tile_idx(h, c);
                            q_build[(16u * kt + 2u * r + 0u) * 1024u + tidx] = hi;
                            q_build[(16u * kt + 2u * r + 1u) * 1024u + tidx] = lo;
                        }
                    }
                }
                for (uint32_t h = 0; h < H_IDX; ++h) {
                    const uint16_t wv = w_raw[h];
                    for (uint32_t c = 0; c < 32u; ++c) {
                        w_build[bf16_tile_idx(h, c)] = wv;
                    }
                }
                if (op & FLAG_AG8) {
                    const uint32_t w = x.meta[M_CHIP_ID];
                    const uint32_t wxy = get_arg_val<uint32_t>(RT_XY0 + w);
                    noc_async_write(x.arena + qexp_src_off, xy_noc(wxy, x.arena + OFF_QEXP), SZ_QEXP_BUILD);
                    noc_async_write(x.arena + OFF_W_BUILD, xy_noc(wxy, x.arena + OFF_W), SZ_W_BUILD);
                    noc_async_write_barrier();
                    noc_semaphore_inc(xy_noc(wxy, x.arena + OFF_SYNC + 4u * W_Q_CNT), 1u);
                } else {
                    for (uint32_t w = 0; w < N_W; ++w) {
                        const uint32_t wxy = get_arg_val<uint32_t>(RT_XY0 + w);
                        noc_async_write(x.arena + qexp_src_off, xy_noc(wxy, x.arena + OFF_QEXP), SZ_QEXP_BUILD);
                        noc_async_write(x.arena + OFF_W_BUILD, xy_noc(wxy, x.arena + OFF_W), SZ_W_BUILD);
                    }
                    noc_async_write_barrier();
                    for (uint32_t w = 0; w < N_W; ++w) {
                        const uint32_t wxy = get_arg_val<uint32_t>(RT_XY0 + w);
                        noc_semaphore_inc(xy_noc(wxy, x.arena + OFF_SYNC + 4u * W_Q_CNT), 1u);
                    }
                }
            }
        }
    } else if (x.role == ROLE_W) {
        if ((op & FLAG_APPEND_IK) && (owner_of(x.meta[M_APPEND_ENTRY]) == x.c)) {
            wait_cnt(x, W_APPEND_CNT, x.meta[M_APPEND_EPOCH], 0x30u);
        }
        if (op & FLAG_SCORE) {
            const uint32_t n_tiles = x.meta[M_NTILES];
            const uint32_t n_local = x.meta[M_NLOCAL];
            const uint32_t n_c = x.meta[M_NC];
            const uint32_t k_target = x.meta[M_K];
            const uint32_t topk_blocks = x.meta[M_TOPK_BLOCKS];
            const uint32_t max_tiles = x.meta[M_MAX_TILES];
            const bool dump_dram = (op & FLAG_DUMP_DRAM) != 0u;
            const auto out_dram = TensorAccessor(out_args, get_arg_val<uint32_t>(RT_OUT_ADDR));

            const uint32_t scores_off = (op & FLAG_SYNTH_1M) ? OFF_S_LISTS : OFF_SCORES_U16;
            const uint32_t keys_off = (op & FLAG_SYNTH_1M) ? OFF_S_BLISTS : OFF_KEYS_U16;
            const bool save_scores = !(op & FLAG_AG8);
            const bool pre_hist = !save_scores && ((op & FLAG_USE_CAND) == 0u);
            uint16_t* scores_u16 = reinterpret_cast<uint16_t*>(x.arena + scores_off);
            uint16_t* keys_u16 = reinterpret_cast<uint16_t*>(x.arena + keys_off);
            uint8_t* grp8_max = reinterpret_cast<uint8_t*>(x.arena + OFF_BKEYS_U32);
            if (pre_hist) {
                uint32_t* rh32 = reinterpret_cast<uint32_t*>(ldm_hist);
                for (uint32_t i = 0; i < 128u; ++i) {
                    rh32[i] = 0u;
                }
            }

            for (uint32_t t = 0; t < n_tiles; ++t) {
                if (dump_dram) {
                    cb_wait_front(CB_S, 1);
                    cb_wait_front(CB_HEAD, 1);
                    cb_wait_front(CB_PROD, 1);
                }
                cb_wait_front(CB_SCORE, 1);
                invalidate_l1_cache();

                const uint32_t sc_ptr = get_read_ptr(CB_SCORE);
                const uint32_t* sc_f32 = reinterpret_cast<const uint32_t*>(sc_ptr);
                uint16_t* ku = keys_u16 + 32u * t;
                if (save_scores) {
                    uint16_t* su = scores_u16 + 32u * t;
                    for (uint32_t k = 0; k < 32u; ++k) {
                        const uint32_t bits = sc_f32[f32_tile_off(0u, k) >> 2];
                        const uint16_t su16 = static_cast<uint16_t>(bits >> 16);
                        su[k] = su16;
                        ku[k] = score_to_key16(su16);
                    }
                } else if (pre_hist && (32u * t + 32u <= n_local)) {
                    uint32_t* ku32 = reinterpret_cast<uint32_t*>(ku);
                    for (uint32_t g = 0; g < 2u; ++g) {
                        uint32_t gmax = 0u;
#pragma GCC unroll 4
                        for (uint32_t u = 0; u < 4u; ++u) {
                            const uint32_t p = 4u * g + u;
                            const uint32_t k0 = score_to_key16(static_cast<uint16_t>(sc_f32[2u * p + 0u] >> 16));
                            const uint32_t k1 = score_to_key16(static_cast<uint16_t>(sc_f32[2u * p + 1u] >> 16));
                            ku32[p] = k0 | (k1 << 16);
                            ldm_hist[key_bucket8(k0)]++;
                            ldm_hist[key_bucket8(k1)]++;
                            if (k0 > gmax) gmax = k0;
                            if (k1 > gmax) gmax = k1;
                        }
                        grp8_max[4u * t + g] = static_cast<uint8_t>(key_bucket8(gmax));
                    }
                    for (uint32_t g = 0; g < 2u; ++g) {
                        uint32_t gmax = 0u;
#pragma GCC unroll 4
                        for (uint32_t u = 0; u < 4u; ++u) {
                            const uint32_t p = 4u * g + u;
                            const uint32_t k0 = score_to_key16(static_cast<uint16_t>(sc_f32[256u + 2u * p + 0u] >> 16));
                            const uint32_t k1 = score_to_key16(static_cast<uint16_t>(sc_f32[256u + 2u * p + 1u] >> 16));
                            ku32[8u + p] = k0 | (k1 << 16);
                            ldm_hist[key_bucket8(k0)]++;
                            ldm_hist[key_bucket8(k1)]++;
                            if (k0 > gmax) gmax = k0;
                            if (k1 > gmax) gmax = k1;
                        }
                        grp8_max[4u * t + 2u + g] = static_cast<uint8_t>(key_bucket8(gmax));
                    }
                } else {
                    uint32_t* ku32 = reinterpret_cast<uint32_t*>(ku);
                    for (uint32_t p = 0; p < 8u; ++p) {
                        const uint32_t k0 = score_to_key16(static_cast<uint16_t>(sc_f32[2u * p + 0u] >> 16));
                        const uint32_t k1 = score_to_key16(static_cast<uint16_t>(sc_f32[2u * p + 1u] >> 16));
                        ku32[p] = k0 | (k1 << 16);
                    }
                    for (uint32_t p = 0; p < 8u; ++p) {
                        const uint32_t k0 = score_to_key16(static_cast<uint16_t>(sc_f32[256u + 2u * p + 0u] >> 16));
                        const uint32_t k1 = score_to_key16(static_cast<uint16_t>(sc_f32[256u + 2u * p + 1u] >> 16));
                        ku32[8u + p] = k0 | (k1 << 16);
                    }
                    if (pre_hist) {
                        for (uint32_t g = 0; g < 4u; ++g) {
                            uint32_t gmax = 0u;
                            for (uint32_t m = 0; m < 8u; ++m) {
                                const uint32_t k = 8u * g + m;
                                if (32u * t + k < n_local) {
                                    const uint32_t kv = ku[k];
                                    ldm_hist[key_bucket8(kv)]++;
                                    if (kv > gmax) gmax = kv;
                                }
                            }
                            grp8_max[4u * t + g] = static_cast<uint8_t>(key_bucket8(gmax));
                        }
                    }
                }

                if (dump_dram) {
                    const uint32_t page0 = 4u * (x.c * max_tiles + t);
                    noc_async_write_page(page0 + 0u, out_dram, get_read_ptr(CB_S));
                    noc_async_write_page(page0 + 1u, out_dram, get_read_ptr(CB_HEAD));
                    noc_async_write_page(page0 + 2u, out_dram, get_read_ptr(CB_PROD));
                    noc_async_write_page(page0 + 3u, out_dram, sc_ptr);
                    noc_async_write_barrier();
                    cb_pop_front(CB_S, 1);
                    cb_pop_front(CB_HEAD, 1);
                    cb_pop_front(CB_PROD, 1);
                }
                cb_pop_front(CB_SCORE, 1);
            }

            stamp(x, 4);
            const uint32_t kl = w_local_select_entries(x, op, n_c, n_local, k_target, pre_hist, ldm_hist);
            stamp(x, 5);
            x.sync[W_LOCAL_K] = kl;

            if (!(op & FLAG_AG8)) {
                const uint32_t s_xy = get_arg_val<uint32_t>(RT_XY0 + CORE_S);
                noc_async_write(x.arena + OFF_LOCAL_TOPK, xy_noc(s_xy, x.arena + OFF_S_LISTS + x.c * SZ_LOCAL_TOPK),
                                SZ_LOCAL_TOPK);

                if (op & FLAG_CAND_SRC) {
                    const uint32_t bkl = w_local_select_blocks(x, op, n_c, topk_blocks, ldm_hist);
                    x.sync[W_LOCAL_BK] = bkl;
                    noc_async_write(x.arena + OFF_LOCAL_BLOCKS,
                                    xy_noc(s_xy, x.arena + OFF_S_BLISTS + x.c * SZ_LOCAL_BLOCKS), SZ_LOCAL_BLOCKS);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(xy_noc(s_xy, x.arena + OFF_SYNC + 4u * W_LIST_CNT), 1u);
            } else if ((op & FLAG_SYNTH_1M) && (x.c != 0u)) {
                const uint32_t w0_xy = get_arg_val<uint32_t>(RT_XY0 + 0u);
                noc_semaphore_inc(xy_noc(w0_xy, x.arena + OFF_SYNC + 4u * W_AG_CNT), 1u);
                noc_async_atomic_barrier();
            } else {
                if (op & FLAG_SYNTH_1M) {
                    wait_cnt(x, W_AG_CNT, x.meta[M_SYNTH_EPOCH] * (N_W - 1u), 0x35u);
                }
                stamp(x, 6);
                const uint32_t chip = x.meta[M_CHIP_ID];
                const uint32_t s_xy = get_arg_val<uint32_t>(RT_XY0 + CORE_S);
                const uint32_t c_xy = x.meta[M_C_XY];
                noc_async_write(x.arena + OFF_LOCAL_TOPK, xy_noc(s_xy, x.arena + OFF_S_LISTS + chip * SZ_LOCAL_TOPK),
                                SZ_LOCAL_TOPK);
                noc_async_write(x.arena + OFF_LOCAL_TOPK, xy_noc(c_xy, x.arena + OFF_LOCAL_TOPK), SZ_LOCAL_TOPK);

                uint32_t s_inc = 1u;
                if (op & FLAG_CAND_SRC) {
                    const uint32_t bkl = w_local_select_blocks(x, op, n_c, topk_blocks, ldm_hist);
                    x.sync[W_LOCAL_BK] = bkl;
                    noc_async_write(x.arena + OFF_LOCAL_BLOCKS,
                                    xy_noc(s_xy, x.arena + OFF_S_BLISTS + chip * SZ_LOCAL_BLOCKS), SZ_LOCAL_BLOCKS);
                    noc_async_write(x.arena + OFF_LOCAL_BLOCKS, xy_noc(c_xy, x.arena + OFF_LOCAL_BLOCKS),
                                    SZ_LOCAL_BLOCKS);
                    s_inc = 2u;
                }
                noc_async_write_barrier();
                noc_semaphore_inc(xy_noc(s_xy, x.arena + OFF_SYNC + 4u * W_AG_CNT), s_inc);
                noc_semaphore_inc(xy_noc(c_xy, x.arena + OFF_SYNC + 4u * W_C_SEM_W), 1u);
                noc_async_atomic_barrier();
            }
        }
    } else if (x.role == ROLE_S) {
        if (op & FLAG_SCORE) {
            if (op & FLAG_AG8) {
                wait_cnt(x, W_C_GO, x.meta[M_SCORE_EPOCH], 0x21u);
                stamp(x, 4);
                wait_cnt(x, W_AG_CNT, x.meta[M_AG_TARGET], 0x22u);
            } else {
                wait_cnt(x, W_LIST_CNT, x.meta[M_SCORE_EPOCH] * N_W, 0x20u);
            }
            stamp(x, 6);
            uint32_t* g_topk = reinterpret_cast<uint32_t*>(x.arena + OFF_GLOBAL_TOPK);
            const uint32_t n_sel = s_merge_8_lists_entries(x, x.meta[M_K], g_topk, ldm_hist);
            stamp(x, 7);
            for (uint32_t i = n_sel; i < MAX_TOPK; ++i) {
                g_topk[i] = INVALID_IDX;
            }
            x.sync[W_NSEL_OUT] = n_sel;

            if (op & FLAG_CAND_SRC) {
                const uint32_t nb = (x.meta[M_NC] + 7u) >> 3;
                const uint32_t topk_blocks = x.meta[M_TOPK_BLOCKS];
                uint8_t* cand_out = reinterpret_cast<uint8_t*>(x.arena + OFF_CAND_OUT);
                for (uint32_t b = 0; b < nb; ++b) {
                    cand_out[b] = 0u;
                }
                uint32_t* kept_idx = reinterpret_cast<uint32_t*>(x.arena + OFF_QEXP_BUILD);
                const uint32_t n_blk = s_merge_8_lists(x, OFF_S_BLISTS, topk_blocks, 256u, kept_idx, ldm_hist);
                for (uint32_t i = 0; i < n_blk; ++i) {
                    const uint32_t bi = kept_idx[i];
                    if (bi < nb) {
                        cand_out[bi] = 1u;
                    }
                }
                x.sync[W_NBLK_OUT] = n_blk;
            }
            if (op & FLAG_AG8) {
                stamp(x, 5);
                const uint32_t c_xy = x.meta[M_C_XY];
                noc_semaphore_inc(xy_noc(c_xy, x.arena + OFF_SYNC + 4u * W_C_LOCAL_DONE), 1u);
                noc_async_atomic_barrier();
            }
        }
    }

    stamp(x, 3);
    x.sync[W_DONE_BR] = x.sync[W_DONE_BR] + 1u;
}

#else
// ---------------------------------------------- NCRISC: loader + landings ----------------------------------------------
void kernel_main() {
    constexpr auto ik_args = TensorAccessorArgs<0>();
    const Ctx x = ctx();
    const uint32_t op = x.meta[M_OP];
    x.sync[W_ECHO] = x.role;
    x.sync[W_ECHO + 1] = x.meta[M_NTILES];
    stamp(x, 0);

    if (x.role == ROLE_Q) {
        if (op & FLAG_COMPRESS) {
            const uint32_t ratio = x.meta[M_CMP_RATIO];
            const uint32_t D = x.meta[M_CMP_D];
            const uint32_t emits = x.meta[M_CMP_EMITS];
            if (ratio == 2u) {
                const uint32_t slot = x.meta[M_START_POS] & 1u;
                volatile tt_l1_ptr uint32_t* kv_st =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_CMP_KV_STATE);
                volatile tt_l1_ptr uint32_t* sc_st =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.arena + OFF_CMP_SC_STATE);
                volatile tt_l1_ptr const uint32_t* kc =
                    reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(x.arena + OFF_CMP_KC);
                volatile tt_l1_ptr const uint32_t* sc =
                    reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(x.arena + OFF_CMP_SC);
                for (uint32_t i = 0; i < D; ++i) {
                    kv_st[slot * D + i] = kc[i];
                    sc_st[slot * D + i] = sc[i];
                }
                if (emits != 0u) {
                    cb_reserve_back(CB_CMP_IN, 5);
                    const uint32_t wr = get_write_ptr(CB_CMP_IN);
                    pack_vec_to_f32_tile(sc_st + 0 * D, D, wr + 0 * PG_CMP_IN, false);
                    pack_vec_to_f32_tile(sc_st + 1 * D, D, wr + 1 * PG_CMP_IN, false);
                    pack_vec_to_f32_tile(kv_st + 0 * D, D, wr + 2 * PG_CMP_IN, false);
                    pack_vec_to_f32_tile(kv_st + 1 * D, D, wr + 3 * PG_CMP_IN, false);
                    pack_vec_to_f32_tile(
                        reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(x.arena + OFF_CMP_NORM_W), D,
                        wr + 4 * PG_CMP_IN, false);
                    cb_push_back(CB_CMP_IN, 5);
                }
            } else if (emits != 0u) {
                cb_reserve_back(CB_CMP_IN, 2);
                const uint32_t wr = get_write_ptr(CB_CMP_IN);
                pack_vec_to_f32_tile(reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(x.arena + OFF_CMP_KV_BF16),
                                     D, wr + 0 * PG_CMP_IN, true);
                pack_vec_to_f32_tile(reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(x.arena + OFF_CMP_NORM_W), D,
                                     wr + 1 * PG_CMP_IN, false);
                cb_push_back(CB_CMP_IN, 2);
            }
        }
        if ((op & FLAG_SCORE) && (op & FLAG_SYNTH_1M)) {
            if (op & FLAG_AG8) {
                wait_cnt(x, W_C_GO, x.meta[M_SCORE_EPOCH], 0x11u);
            }
            const uint32_t* q_raw32 = reinterpret_cast<const uint32_t*>(x.arena + OFF_Q_RAW);
            uint32_t* q_build32 = reinterpret_cast<uint32_t*>(x.arena + OFF_S_LISTS);
            q_build_synth_range(q_raw32, q_build32, 2u, 4u);
            const uint32_t half_bytes = DT_IDX * PG_QEXP; // 8192 B
            for (uint32_t w = 0; w < N_W; ++w) {
                const uint32_t wxy = get_arg_val<uint32_t>(RT_XY0 + w);
                noc_async_write(x.arena + OFF_S_LISTS + half_bytes,
                                xy_noc(wxy, x.arena + OFF_QEXP + half_bytes), half_bytes);
            }
            noc_async_write_barrier();
            x.sync[W_ECHO + 7] = x.meta[M_SCORE_EPOCH];
        }
    } else if (x.role == ROLE_W) {
        if ((op & FLAG_APPEND_IK) && (owner_of(x.meta[M_APPEND_ENTRY]) == x.c)) {
            wait_cnt(x, W_APPEND_CNT, x.meta[M_APPEND_EPOCH], 0x30u);
        }
        if (op & FLAG_SCORE) {
            const bool synth_1m = (op & FLAG_SYNTH_1M) != 0u;
            const uint32_t qexp_tiles = synth_1m ? (2u * DT_IDX) : QEXP_TILES;
            wait_cnt(x, W_Q_CNT, x.meta[M_SCORE_EPOCH], 0x10u);
            publish(CB_QEXP, qexp_tiles);
            publish(CB_W, 1);

            const uint32_t n_tiles = x.meta[M_NTILES];
            const uint32_t n_c = x.meta[M_NC];
            const uint32_t max_local = x.meta[M_MAX_LOCAL];
            const bool use_cand = (op & FLAG_USE_CAND) != 0u;
            const auto ik = TensorAccessor(ik_args, get_arg_val<uint32_t>(RT_IK_ADDR));
            const uint8_t* cand = reinterpret_cast<const uint8_t*>(x.arena + OFF_CAND_BITS);
            const uint32_t row_bytes = D_IDX * 2u;   // 256 B per ik row
            const uint32_t wrap_mask = max_local - 1u;

            for (uint32_t t = 0; t < n_tiles; ++t) {
                cb_reserve_back(CB_KVR, DT_IDX);
                const uint32_t kvr = get_write_ptr(CB_KVR);
                if (synth_1m) {
                    const uint32_t base_page = x.c * max_local + ((32u * t) & wrap_mask);
                    uint32_t dst = kvr;
                    for (uint32_t k = 0; k < 32u; ++k, dst += row_bytes) {
                        noc_async_read_page(base_page + k, ik, dst);
                    }
                } else {
                    for (uint32_t k = 0; k < 32u; ++k) {
                        const uint32_t l = 32u * t + k;
                        const uint32_t j = global_index_of(x.c, l);
                        const bool valid = (j < n_c) && (!use_cand || cand[j >> 3] != 0u);
                        if (valid) {
                            noc_async_read_page(x.c * max_local + l, ik, kvr + k * row_bytes);
                        } else {
                            uint32_t* z = reinterpret_cast<uint32_t*>(kvr + k * row_bytes);
                            for (uint32_t i = 0; i < row_bytes / 4u; ++i) {
                                z[i] = 0u;
                            }
                        }
                    }
                }
                noc_async_read_barrier();
                cb_push_back(CB_KVR, DT_IDX);
            }
        }
    }

    stamp(x, 1);
    x.sync[W_DONE_NC] = x.sync[W_DONE_NC] + 1u;
}
#endif
#endif
