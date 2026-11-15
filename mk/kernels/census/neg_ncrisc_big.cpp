// k01 census NEGATIVE CONTROL for the NCRISC 16 KiB IRAM limit (WH dev_mem_map.h MEM_NCRISC_KERNEL_SIZE): an NCRISC
// kernel whose text is ~24 KiB (unrolled stores). The toolchain/loader must refuse it, so a role whose NCRISC text the
// census measures under 16 KiB is legal by the same rule the device enforces. Built only (never launched).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#define S4(i) p[(i)] = (i) * 2654435761u; p[(i) + 1] = (i) ^ 0x5A5A5A5Au; p[(i) + 2] = (i) + 77u; p[(i) + 3] = ~(i);
#define S16(i) S4(i) S4((i) + 4) S4((i) + 8) S4((i) + 12)
#define S64(i) S16(i) S16((i) + 16) S16((i) + 32) S16((i) + 48)
#define S256(i) S64(i) S64((i) + 64) S64((i) + 128) S64((i) + 192)
#define S1K(i) S256(i) S256((i) + 256) S256((i) + 512) S256((i) + 768)
void kernel_main() {
    volatile uint32_t tt_l1_ptr* p = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_arg_val<uint32_t>(0));
    S1K(0)
    S1K(1024)
}
