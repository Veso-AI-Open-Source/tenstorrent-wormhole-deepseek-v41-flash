// mk41 k08 small ops: BRISC data-movement / integer roles. Stage k08_smallops_sim.
// RISC-V does addressing, integer compares and bit manipulation only (doctrine: no fp arithmetic on the RISCs).
//
// MODE 1 TOP6 (the S core of DESIGN 4.2 / 4.3 P17-P19): wait for the TRISC's s (c16) and key = s + bias (c17) dense
// fp32 tiles, select the 6 largest keys over the first N_VALID elements by (order-preserving u32 key DESC, element
// index ASC) -- exactly k selections, lowest index on ties (P7/P8) -- write [idx_0..5, key_0..5] to the u32 L1 buffer
// at RT arg 0, and gather s[idx_k] into the c2 tile at vector k lane 0 (face 0, row 4*(k/2), column k%2), which the
// TRISC renormalizes (sops::router_renorm). -0.0 is keyed as +0.0 (torch.topk compares values).
//   CT args: [1, cb_s, cb_key, cb_w, n_valid]   RT args: [idx_out_addr]
// MODE 2 ENGRAM_DEQUANT (DESIGN 6.4 'Engram rows: DM exponent add, exact'): rows of 256 FP8 E4M3 bytes + 8 E8M0 scale
// bytes (264 B, the token record's raw row) -> bf16 = rne_bf16(fp32(e4m3) * 2^(e8m0 - 127)), exactly torch's
// ParallelEngramEmbedding dequant (M:316-320), incl. fp32-denormal products (double rounding), overflow to inf, and
// NaN codes / scale 255 -> 0x7FC0 (c10 BFloat16's NaN).
//   CT args: [2, nrows]   RT args: [src_addr (nrows x 264 B), dst_addr (nrows x 256 u16, row-major)]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

// element e of a dense fp32 32x32 tile (row-major e = 32 r + c) -> u32 word offset in its L1 face layout
FORCE_INLINE uint32_t tile_word(uint32_t e) {
    const uint32_t r = e >> 5, c = e & 31;
    return (((r >> 4) * 2 + (c >> 4)) << 8) + ((r & 15) << 4) + (c & 15);
}

FORCE_INLINE uint32_t order_key(uint32_t u) {
    if (u == 0x80000000u) {
        u = 0;
    }
    return (u >> 31) ? ~u : (u | 0x80000000u);
}

// round-half-even of x / 2^s (s >= 1), x < 2^31
FORCE_INLINE uint32_t rne_shift(uint32_t x, uint32_t s) {
    if (s >= 31) {
        return 0;
    }
    const uint32_t q = x >> s, rem = x & ((1u << s) - 1u), half = 1u << (s - 1);
    return (rem > half || (rem == half && (q & 1u))) ? q + 1 : q;
}

uint32_t __attribute__((noinline)) e4m3_e8m0_to_bf16(uint32_t b, uint32_t sc) {
    const uint32_t sign = (b & 0x80u) << 8;
    const uint32_t e = (b >> 3) & 0xFu, m = b & 7u;
    if (sc == 255u || (e == 15u && m == 7u)) {
        return 0x7FC0u;
    }
    if (e == 0 && m == 0) {
        return sign;
    }
    // value = M * 2^E, M integer with <= 4 significant bits
    const int32_t M = e ? (int32_t)(8u + m) : (int32_t)m;
    const int32_t E = (e ? (int32_t)e - 10 : -9) + (int32_t)sc - 127;
    const int32_t p = (M >= 8) ? 3 : (M >= 4) ? 2 : (M >= 2) ? 1 : 0;   // M in [2^p, 2^(p+1))
    const int32_t ebf = E + p + 127;                                      // biased exponent of the exact value
    if (ebf >= 255) {
        return sign | 0x7F80u;                                            // fp32 product overflows -> inf
    }
    if (ebf >= 1) {
        return sign | ((uint32_t)ebf << 7) | (((uint32_t)M << (7 - p)) & 0x7Fu);   // exact in bf16
    }
    // bf16 subnormal: the fp32 product is first rounded to the 2^-149 grid (RNE), then to bf16's 2^-133 grid (RNE)
    const int32_t s149 = E + 149;                                         // value = M * 2^s149 units of 2^-149
    uint32_t v149;
    if (s149 >= 0) {
        v149 = (uint32_t)M << s149;                                       // s149 <= 22 here (ebf <= 0)
    } else {
        v149 = rne_shift((uint32_t)M, (uint32_t)(-s149));
    }
    return sign | rne_shift(v149, 16);                                    // q in [0, 128]; 128 = min normal 0x0080
}

}  // namespace

template <uint32_t mode>
FORCE_INLINE void run_mode() {
    if constexpr (mode == 1) {
        constexpr uint32_t cb_s = get_compile_time_arg_val(1);
        constexpr uint32_t cb_key = get_compile_time_arg_val((mode == 1) ? 2 : 0);
        constexpr uint32_t cb_w = get_compile_time_arg_val((mode == 1) ? 3 : 0);
        constexpr uint32_t n_valid = get_compile_time_arg_val((mode == 1) ? 4 : 0);
        volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(0));
        cb_wait_front(cb_key, 1);
        cb_wait_front(cb_s, 1);
        volatile tt_l1_ptr uint32_t* key = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_key));
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_s));
        uint32_t bk[6], bi[6], cnt = 0;
        for (uint32_t e = 0; e < n_valid; ++e) {
            const uint32_t k = order_key(key[tile_word(e)]);
            if (cnt == 6 && !(k > bk[5])) {
                continue;
            }
            uint32_t j = (cnt < 6) ? cnt : 5;
            while (j > 0 && k > bk[j - 1]) {
                bk[j] = bk[j - 1];
                bi[j] = bi[j - 1];
                --j;
            }
            bk[j] = k;
            bi[j] = e;
            if (cnt < 6) {
                ++cnt;
            }
        }
        cb_reserve_back(cb_w, 1);
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_w));
        for (uint32_t i = 0; i < 256; ++i) {
            w[i] = 0;
        }
        for (uint32_t k = 0; k < 6; ++k) {
            out[k] = bi[k];
            out[6 + k] = bk[k];
            w[((4 * (k >> 1)) << 4) + (k & 1)] = s[tile_word(bi[k])];
        }
        out[12] = 0x544F5036u;   // 'TOP6' done marker
        cb_push_back(cb_w, 1);
    } else if constexpr (mode == 2) {
        constexpr uint32_t nrows = get_compile_time_arg_val(1);
        volatile tt_l1_ptr uint8_t* src = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(get_arg_val<uint32_t>(0));
        volatile tt_l1_ptr uint16_t* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_arg_val<uint32_t>(1));
        for (uint32_t r = 0; r < nrows; ++r) {
            volatile tt_l1_ptr uint8_t* row = src + r * 264;
            for (uint32_t j = 0; j < 256; ++j) {
                dst[r * 256 + j] = (uint16_t)e4m3_e8m0_to_bf16(row[j], row[256 + (j >> 5)]);
            }
        }
    }
}

void kernel_main() {
    run_mode<get_compile_time_arg_val(0)>();
}
