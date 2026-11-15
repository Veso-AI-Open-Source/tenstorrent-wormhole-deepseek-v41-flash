// mk41 k06 CCL: data-movement helpers shared by ccl_c.cpp / ccl_p.cpp (BRISC). Integer-only RISC-V code.
// TERMINATION-AWARE BOUNDED WAITS (DESIGN 4.1/4.7): every wait polls (1) its target with the wrap-safe compare
// (int32_t)(value - target) >= 0 on a free-running u32, (2) the core's TERM word (nonzero = leave), (3) a cycle deadman;
// it returns W_OK / W_TERM / W_DEAD and records the first sampled value (the wrap-test witness: a naive unsigned
// compare would have released at that sample), the release value and the spin count.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ccl_proto.hpp"

namespace ccl {

constexpr uint32_t W_OK = 0, W_TERM = 1, W_DEAD = 2;

struct WaitOut {
    uint32_t first;
    uint32_t last;
    uint32_t spins;
};

FORCE_INLINE volatile tt_l1_ptr uint32_t* l1w(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

// wait until *addr >= target (wrap-safe). term_addr: the core's TERM word (0 = ignore termination).
__attribute__((noinline)) uint32_t wait_ge(uint32_t addr, uint32_t target, uint32_t term_addr, uint64_t bound,
                                           WaitOut* o) {
    volatile tt_l1_ptr uint32_t* c = l1w(addr);
    volatile tt_l1_ptr uint32_t* t = l1w(term_addr);
    invalidate_l1_cache();
    uint32_t v = c[0];
    o->first = v;
    const uint64_t t0 = get_timestamp();
    uint32_t spins = 0, st = W_OK;
    while (static_cast<int32_t>(v - target) < 0) {
        if (term_addr && t[0] != 0) {
            st = W_TERM;
            break;
        }
        if ((++spins & 63) == 0 && get_timestamp() - t0 > bound) {
            st = W_DEAD;
            break;
        }
        invalidate_l1_cache();
        v = c[0];
    }
    o->last = v;
    o->spins = spins;
    return st;
}

// FNV-1a over 32-bit words (the host mirrors it: ccl_host.fnv_rows)
__attribute__((noinline)) uint32_t fnv_words(uint32_t addr, uint32_t bytes) {
    volatile tt_l1_ptr uint32_t* p = l1w(addr);
    uint32_t h = FNV_BASIS;
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        h = (h ^ p[i]) * FNV_PRIME;
    }
    return h;
}

// payload generators (the host mirrors them: ccl_host.gen_h / gen_g)
__attribute__((noinline)) void gen_h(uint32_t addr, uint32_t bytes, uint32_t seed, uint32_t sign) {
    volatile tt_l1_ptr uint32_t* p = l1w(addr);
    uint32_t x = seed;
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        x = xs32(x);
        p[i] = f32_word(x) ^ sign;
    }
}
__attribute__((noinline)) void gen_g(uint32_t addr, uint32_t bytes, uint32_t seed) {
    volatile tt_l1_ptr uint32_t* p = l1w(addr);
    uint32_t x = seed;
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        x = xs32(x);
        p[i] = x;
    }
}
__attribute__((noinline)) void copy_words(uint32_t dst, uint32_t src, uint32_t bytes) {
    volatile tt_l1_ptr uint32_t* d = l1w(dst);
    volatile tt_l1_ptr uint32_t* s = l1w(src);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        d[i] = s[i];
    }
}

FORCE_INLINE uint64_t noc_xy(uint32_t xy, uint32_t addr) { return get_noc_addr(xy & 0xFF, (xy >> 8) & 0xFF, addr); }

}  // namespace ccl
