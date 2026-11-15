// mk41 N-split matvec for the decode trace: this core owns output tiles [j0, j0 + nj), y[j] = x . W[:, j], whole K here.
//
// No reducers, no partial landing, no ring token. Compute is op_mv_std from mv_ops.hpp, the op gated bit-exact on silicon
// by k03. Runs on any core set against ordinary engine tensors:
//   x  row 0 of a [1,1,1,K*32] bf16 tile tensor (16 values at byte 0 of each tile, 16 at byte 512)
//   W  a [K*32, Jt*32] bf16 tile tensor, tile (k, j) = page k * Jt + j
//   y  row 0 of a [1,1,1,Jt*32] tile tensor, bf16 (OUT_PAGE 64) or fp32 (OUT_PAGE 128), left untouched in other rows
// Runtime args, same on all RISCs: x, W, y addresses, K, Jt, j0, nj, bct, out page bytes.
#include <cstdint>
#include "mv_common.hpp"
#if defined(COMPILE_FOR_TRISC)
#include "mv_ops.hpp"
#else
#include "api/dataflow/dataflow_api.h"
#endif

namespace mvn {
constexpr uint32_t CB_X = 0, CB_W = 3, CB_O = 11;
constexpr uint32_t A_X = 0, A_W = 1, A_Y = 2, A_K = 3, A_JT = 4, A_J0 = 5, A_NJ = 6, A_BCT = 7, A_OUTPG = 8;
constexpr uint32_t PG_W = 2048, BLK = 8, NB = 2;
}  // namespace mvn

#if defined(COMPILE_FOR_TRISC)
void kernel_main() {
    using namespace mvn;
    const uint32_t K = get_arg_val<uint32_t>(A_K), nj = get_arg_val<uint32_t>(A_NJ), bct = get_arg_val<uint32_t>(A_BCT);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_W, CB_O);
    mv::op_mv_std<MathFidelity::HiFi3, CB_X, CB_W, CB_O>(nj, K, 0, bct);
    cb_pop_front(CB_X, K);
}
#elif defined(COMPILE_FOR_BRISC)
void kernel_main() {
    using namespace mvn;
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto y = TensorAccessor(y_args, get_arg_val<uint32_t>(A_Y));
    const uint32_t j0 = get_arg_val<uint32_t>(A_J0), nj = get_arg_val<uint32_t>(A_NJ);
    const uint32_t half = get_arg_val<uint32_t>(A_OUTPG) / 2;
    const uint32_t face1 = half == 32 ? 512 : 1024;
    for (uint32_t j = j0; j < j0 + nj; ++j) {
        cb_wait_front(CB_O, 1);
        const uint32_t src = get_read_ptr(CB_O);
        noc_async_write(src, y.get_noc_addr(j, 0), half);
        noc_async_write(src + half, y.get_noc_addr(j, face1), half);
        noc_async_writes_flushed();
        cb_pop_front(CB_O, 1);
    }
    noc_async_write_barrier();
}
#else  // NCRISC: x row, then the weight tiles in the op's chunk order, never straddling the ring end
void kernel_main() {
    using namespace mvn;
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(A_X));
    const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(A_W));
    const uint32_t K = get_arg_val<uint32_t>(A_K), Jt = get_arg_val<uint32_t>(A_JT);
    const uint32_t j0 = get_arg_val<uint32_t>(A_J0), nj = get_arg_val<uint32_t>(A_NJ), bct = get_arg_val<uint32_t>(A_BCT);

    cb_reserve_back(CB_X, K);
    const uint32_t xw = get_write_ptr(CB_X);
    for (uint32_t k = 0; k < K; ++k) {
        noc_async_read(x.get_noc_addr(k, 0), xw + k * 64, 32);
        noc_async_read(x.get_noc_addr(k, 512), xw + k * 64 + 32, 32);
    }
    noc_async_read_barrier();
    cb_push_back(CB_X, K);

    LocalCBInterface& cbi = get_local_cb_interface(CB_W);
    const uint32_t cb_end = cbi.fifo_limit, cb_base = cbi.fifo_limit - cbi.fifo_size, cap = cbi.fifo_num_pages;
    uint32_t wa = get_write_ptr(CB_W);
    uint32_t f_pages[NB];
    bool f_pad[NB];
    uint32_t head = 0, tail = 0, inflight = 0;
    uint32_t g = 0, k = 0;
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    while (g < nj || head != tail) {
        if (g < nj && (head - tail) < NB) {
            const uint32_t ct = (nj - g) < bct ? (nj - g) : bct;
            if (wa + ct * PG_W > cb_end) {           // the chunk would straddle: pad to the ring end (mv_ops ring_align pops it)
                const uint32_t rem = (cb_end - wa) / PG_W;
                if (inflight + rem <= cap) {
                    cb_reserve_back(CB_W, inflight + rem);
                    f_pages[head % NB] = rem;
                    f_pad[head % NB] = true;
                    ++head;
                    inflight += rem;
                    wa = cb_base;
                    continue;
                }
            } else if (inflight + ct <= cap) {
                uint32_t n = 0;
                const uint32_t trid = (head % NB) + 1;
                noc_async_read_set_trid(trid);
                uint32_t l1 = wa;
                while (g < nj) {                     // whole chunks into one block
                    const uint32_t c2 = (nj - g) < bct ? (nj - g) : bct;
                    if (n + c2 > BLK || l1 + c2 * PG_W > cb_end || inflight + n + c2 > cap) {
                        break;
                    }
                    if (n == 0) {
                        cb_reserve_back(CB_W, inflight + c2);
                    }
                    for (uint32_t i = 0; i < c2; ++i) {
                        noc_async_read(w.get_noc_addr(k * Jt + j0 + g + i), l1, PG_W);
                        l1 += PG_W;
                    }
                    n += c2;
                    if (++k == K) {
                        k = 0;
                        g += c2;
                    }
                }
                if (n) {
                    cb_reserve_back(CB_W, inflight + n);
                    f_pages[head % NB] = n;
                    f_pad[head % NB] = false;
                    ++head;
                    inflight += n;
                    wa = (l1 >= cb_end) ? cb_base : l1;
                    continue;
                }
            }
            if (head == tail) {
                break;
            }
        }
        const uint32_t i = tail % NB;
        if (!f_pad[i]) {
            noc_async_read_barrier_with_trid(i + 1);
        }
        cb_push_back(CB_W, f_pages[i]);
        inflight -= f_pages[i];
        ++tail;
    }
    noc_async_read_set_trid(0);
}
#endif
