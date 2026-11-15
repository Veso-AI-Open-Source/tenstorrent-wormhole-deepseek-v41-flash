// k01 census NEGATIVE CONTROL for the static stack analysis: a compute kernel whose UNPACK thread keeps a 1 KiB
// array on its stack. The census analysis must report TRISC0 data + stack > 0.95 KiB for it (and the real role
// binaries below the limit), proving the analysis sees frames. Built only (never launched).
#include <cstdint>
#include "api/compute/common.h"
__attribute__((noinline)) uint32_t deep(uint32_t seed) {
    volatile uint32_t buf[256];
    for (uint32_t i = 0; i < 256; ++i) {
        buf[i] = seed * i;
    }
    uint32_t s = 0;
    for (uint32_t i = 0; i < 256; ++i) {
        s += buf[(i * 7) & 255];
    }
    return s;
}
void kernel_main() {
    const uint32_t a = get_arg_val<uint32_t>(0);
    uint32_t r = 0;
    UNPACK((r = deep(a)));
    volatile uint32_t tt_l1_ptr* p = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(a);
    UNPACK((p[0] = r));
}
