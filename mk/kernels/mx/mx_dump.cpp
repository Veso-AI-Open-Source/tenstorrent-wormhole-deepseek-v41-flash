// mk41 K2 MX decode: decode-only consumer (BRISC), stage k04_mx_decode_sim / k05_mx_decode_cards (driver mk/kernels/mx/run_mx.py).
// MODE 0 of mx_unit.cpp: TRISC2 pushes each decoded + patched unit (T Bfp8_b tiles, 1088 B) into CB_DEC; this kernel
// copies the unit to a DRAM dump buffer (1088 B pages: page base + u*T + t = unit u tile t, the exact bytes the
// matmul unpacker would read) and then releases the unit's CB_DEC pages and its CB_SC scale pages (it is the CB_SC
// consumer in this mode: the patch has read the scales before TRISC2 pushed the unit).
// CT args: TensorAccessorArgs(dump). RT args: 0 dump DRAM address (0 for in-L1 benchmark mode), 1 U, 2 T, 3 first dump
//          page of this core, 4 status L1 address (this RISC writes words 16..19: {0xD0E00010, units, tiles, 0x600DF00D}).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t CB_DEC = 1, CB_SC = 3;
    constexpr uint32_t TILE = 1088;
    constexpr auto da = TensorAccessorArgs<0>();
    const uint32_t dump_addr = get_arg_val<uint32_t>(0);
    const uint32_t U = get_arg_val<uint32_t>(1);
    const uint32_t T = get_arg_val<uint32_t>(2);
    const uint32_t base = get_arg_val<uint32_t>(3);
    const uint32_t status = get_arg_val<uint32_t>(4);
    if (dump_addr == 0) {
        cb_wait_front(CB_DEC, T);
        cb_pop_front(CB_DEC, T);
        volatile uint32_t tt_l1_ptr* s = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(status);
        s[16] = 0xD0E00010u;
        s[17] = U;
        s[18] = U * T;
        s[19] = 0x600DF00Du;
        return;
    }
    const auto dump = TensorAccessor(da, dump_addr);
    uint32_t tiles = 0;
    for (uint32_t u = 0; u < U; ++u) {
        cb_wait_front(CB_DEC, T);
        cb_wait_front(CB_SC, T);
        const uint32_t rd = get_read_ptr(CB_DEC);
        for (uint32_t t = 0; t < T; ++t) {
            noc_async_write(rd + t * TILE, dump.get_noc_addr(base + u * T + t), TILE);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_DEC, T);
        cb_pop_front(CB_SC, T);
        tiles += T;
    }
    volatile uint32_t tt_l1_ptr* s = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(status);
    s[16] = 0xD0E00010u;
    s[17] = U;
    s[18] = tiles;
    s[19] = 0x600DF00Du;
}
