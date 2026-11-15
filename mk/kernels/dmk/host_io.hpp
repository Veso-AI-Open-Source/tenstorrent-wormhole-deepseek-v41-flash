// mk41 DMK IO role scalar & host-I/O code (TokenRecord intake/broadcast, exact Engram E4M3xE8M0 dequant, D2HSocket).
//
// TokenRecord layout (13,760 B, mk41_plan.h):
//   hdr    [0..64):       TokenRecordHeader (seq, mode, pos, host_token, temperature, flags, payload_bytes, crc32)
//   engram [64..12736):   2 slots (slot 0 = L1, slot 1 = L14) x 24 rows x 264 B = 2 x 6336 B = 12,672 B!
//                         Each 264 B row = 256 E4M3 bytes + 8 E8M0 scale bytes (1 scale per 32 E4M3 values).
//   rope   [12736..13760): 256 fp32 values = 1024 B:
//                         [0..63]   = SWA cos[32] (even/odd duplicated = 64 floats? Wait: 64 rope dims = 32 pairs ->
//                                     cos_dup[64], sin_dup[64]! Check: 256 floats = 4 x 64 floats:
//                                     [0..63]   = SWA (base=10000, yarn=0) cos[32] interleaved (c0,c0,c1,c1.. or c0..31,s0..31):
//                                     Let's standardize cleanly:
//                                       rope[0..31]    = SWA cos[0..31] @ pos,     rope[32..63]   = SWA sin[0..31] @ pos
//                                       rope[64..95]   = CSA cos[0..31] @ pos,     rope[96..127]  = CSA sin[0..31] @ pos
//                                       rope[128..159] = CSA cos[0..31] @ pos - 1, rope[160..191] = CSA sin[0..31] @ pos - 1
//                                       rope[192..255] = extra metadata (embed_base, mx_slot_stride, n_mx_slots, floor_pos)!
#pragma once
#include <cstdint>
#include "dops.hpp"
#include "api/socket_api.h"

namespace dmk::io_role {

using namespace mk41;

// Standard indices in TokenRecord.rope[192..255] (u32 reinterpreted)
constexpr uint32_t TR_META_EMBED_BASE     = 192;
constexpr uint32_t TR_META_MX_SLOT_STRIDE = 193;
constexpr uint32_t TR_META_N_MX_SLOTS     = 194;
constexpr uint32_t TR_META_FLOOR_POS      = 195;
constexpr uint32_t TR_META_LOGITS_DRAM    = 196;  // optional per-chip [16160] fp32 DRAM output base for G2/G3 KL
constexpr uint32_t TR_META_MAX_SEQ        = 197;  // dynamic KV capacity (e.g. 8192 or 36864)
constexpr uint32_t TR_META_PF_CFG         = 198;  // runtime lookahead prefetch config (0x80000000 | cancel<<16 | scan<<8 | max)

__attribute__((noinline)) inline void crc32_table(uint32_t tab_addr) {
    volatile uint32_t tt_l1_ptr* t = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(tab_addr);
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (uint32_t k = 0; k < 8; ++k) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        t[i] = c;
    }
}

__attribute__((noinline)) inline uint32_t crc32(uint32_t tab_addr, uint32_t data, uint32_t len) {
    const volatile uint32_t tt_l1_ptr* t = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(tab_addr);
    const volatile uint8_t tt_l1_ptr* p = reinterpret_cast<const volatile uint8_t tt_l1_ptr*>(data);
    uint32_t c = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < len; ++i) {
        c = t[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

// Poll doorbells[0] for seq != last_seq, copy slot (seq & 1) to OFF_rec_work, verify CRC if payload_bytes != 0, ack doorbells[4]
__attribute__((noinline)) inline uint32_t intake(DmCtx& c, uint32_t last_seq, uint32_t crc_tab) {
    volatile uint32_t tt_l1_ptr* db = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(c.arena + io::OFF_doorbells);
    invalidate_l1_cache();
    const uint32_t seq = db[0];
    if (seq == last_seq) {
        return 0;
    }
    const uint32_t slot = seq & 1u;
    const uint32_t src = c.arena + io::OFF_rec_ring + slot * sizeof(TokenRecord);
    const uint32_t dst = c.arena + io::OFF_rec_work;
    const volatile uint32_t tt_l1_ptr* s = reinterpret_cast<const volatile uint32_t tt_l1_ptr*>(src);
    volatile uint32_t tt_l1_ptr* d = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(dst);
    for (uint32_t i = 0; i < sizeof(TokenRecord) / 4u; ++i) {
        d[i] = s[i];
    }
    const volatile TokenRecordHeader tt_l1_ptr* h = reinterpret_cast<const volatile TokenRecordHeader tt_l1_ptr*>(dst);
    bool bad_crc = false;
    if (h->payload_bytes && h->crc32) {
        const uint32_t got = crc32(crc_tab, dst + sizeof(TokenRecordHeader), h->payload_bytes);
        bad_crc = (got != h->crc32);
    }
    db[4] = seq | (bad_crc ? 0x80000000u : 0u);
    return bad_crc ? 2u : 1u;
}

// Broadcast TokenRecord (13,760 B) from the primary IO chip to OFF_rec_ring[slot] + doorbells[0] on the 7 peer chips via C!
__attribute__((noinline)) inline void bcast_record_all_chips(DmCtx& c, uint32_t seq) {
    if (!(c.flags & FLAG_HAS_FABRIC)) {
        return;
    }
    const uint32_t slot = seq & 1u;
    CCmd cmd{};
    cmd.op = static_cast<uint8_t>(CCmdOp::AG_FUSED_ATOMIC);
    cmd.dirs = 3;
    cmd.range_e = 4;
    cmd.range_w = 3;
    cmd.dst_x = static_cast<uint8_t>(c.map->io_xy & 0xFFu);
    cmd.dst_y = static_cast<uint8_t>((c.map->io_xy >> 8) & 0xFFu);
    cmd.flags = 0;  // remote 7 chips only; local chip already has rec_work!
    cmd.dst_addr = c.arena + io::OFF_rec_ring + slot * sizeof(TokenRecord);
    cmd.src_addr = c.arena + io::OFF_rec_work;
    cmd.len = sizeof(TokenRecord);
    cmd.sem_addr = c.arena + io::OFF_doorbells;  // increments doorbells[0] by +1 on all 7 peers!
    cmd.sem_inc = 1;
    cmd.seq = seq;
    post_ccmd(c, 5u, c.arena + io::OFF_d2h_stage + 15360u, cmd);
}

// Dequantize 24 Engram rows (24 x 264 B = 6,336 B -> 6,144 bf16 = 12,288 B = 192 [1x32] bf16 tiles) for slot 0 (L1) or 1 (L14)
__attribute__((noinline)) inline void dequant_engram_slot(uint32_t rec_work_addr, uint32_t engram_slot, uint32_t dst_addr) {
    const uint32_t base = rec_work_addr + offsetof(TokenRecord, engram) + (engram_slot ? 6336u : 0u);
    const volatile uint8_t tt_l1_ptr* p = reinterpret_cast<const volatile uint8_t tt_l1_ptr*>(base);
    volatile uint16_t tt_l1_ptr* o = reinterpret_cast<volatile uint16_t tt_l1_ptr*>(dst_addr);
    for (uint32_t r = 0; r < 24u; ++r) {
        const volatile uint8_t tt_l1_ptr* q = p + r * 264u;
        const volatile uint8_t tt_l1_ptr* sc = q + 256u;
        volatile uint16_t tt_l1_ptr* row_out = o + r * 256u;
        for (uint32_t b = 0; b < 8u; ++b) {
            const uint8_t s_byte = sc[b];
            for (uint32_t k = 0; k < 32u; ++k) {
                row_out[b * 32u + k] = e4m3_e8m0_to_bf16(q[b * 32u + k], s_byte);
            }
        }
    }
}

inline void d2h_write_page(uint32_t pcie_xy_enc, uint32_t src_l1, uint64_t dst_pcie, uint32_t size) {
    while (!noc_cmd_buf_ready(NOC_INDEX, write_cmd_buf)) {}
    noc_write_init_state<write_cmd_buf>(NOC_INDEX, NOC_UNICAST_WRITE_VC);
    while (size) {
        const uint32_t chunk = size > NOC_MAX_BURST_SIZE ? NOC_MAX_BURST_SIZE : size;
        noc_wwrite_with_state<noc_mode, write_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT, true, false>(
            NOC_INDEX, src_l1, pcie_xy_enc, dst_pcie, chunk, 1);
        src_l1 += chunk;
        dst_pcie += chunk;
        size -= chunk;
    }
}

__attribute__((noinline)) inline bool d2h_push(DmCtx& c, SocketSenderInterface& s, uint32_t src_l1, uint32_t pages) {
    const uint64_t t0 = dmk_now();
    volatile uint32_t tt_l1_ptr* acked = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(s.bytes_acked_base_addr);
    const uint32_t need = pages * s.page_size;
    for (;;) {
        invalidate_l1_cache();
        if (s.downstream_fifo_total_size - (s.bytes_sent - acked[0]) >= need) {
            break;
        }
        if (dmk_now() - t0 > c.deadman) {
            return false;
        }
    }
    const uint64_t base = (static_cast<uint64_t>(s.d2h.data_addr_hi) << 32) | s.downstream_fifo_addr;
    for (uint32_t p = 0; p < pages; ++p) {
        d2h_write_page(s.d2h.pcie_xy_enc, src_l1 + p * s.page_size, base + s.write_ptr, s.page_size);
        socket_push_pages(s, 1);
    }
    noc_async_writes_flushed();
    socket_notify_receiver(s);
    noc_async_write_barrier();
    noc_async_write_clear_pcie_state(NOC_INDEX, write_cmd_buf);
    return true;
}

}  // namespace dmk::io_role
