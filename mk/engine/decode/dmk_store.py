#!/usr/bin/env python3
"""Production 8-chip DRAM store & pre-tilized parameter arena for the 40-layer + head DMK.

Allocates sequential, non-overlapping lockstep DRAM buffers across all 8 Wormhole chips:
  1. residents_t : [8, 12 * 94692, 1024] uint16 (2048 B/page, 193.93 MB/bank max)
  2. head_t      : [8, 12 * 7070,  1024] uint16 (2048 B/page, 14.48 MB/bank max)
  3. embed_t     : [8, 12 * 10774,  640] uint16 (1280 B/page, row-striped tok % 12)
  4. small_ldt_t : [8, 12 * 3360,  1024] uint16 (2048 B/page, patched 41-row LDT + 160 KiB/layer slabs on bank 0)
  5. kv_t        : [8, 12 * P_KV,  1024] uint16 (2048 B/page, row-striped window KV, ckv, ik + pair_state + cand)
  6. mx_slot_ts  : n_slots x [8, 540, 1088] uint32 (4352 B/page, 195,840 B/bank/slot, live-pageable via {AUX} CQ)
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_DIR = os.path.dirname(HERE)
MK_DIR = os.path.dirname(ENGINE_DIR)
WEIGHTS_DIR = os.path.join(MK_DIR, "weights")
for _p in (ENGINE_DIR, WEIGHTS_DIR):
    if _p not in os.sys.path:
        os.sys.path.insert(0, _p)

import resident_format as RF  # noqa: E402

PLAN_PATH = os.path.join(ENGINE_DIR, "plan", "c04_plan.json")
RES_DIR_DEFAULT = os.environ.get("MK_RESIDENTS_DIR", os.path.join(WEIGHTS_DIR, "residents"))

N_CHIPS = 8
N_BANKS = 12
N_LAYERS = 40
N_LDT_ROWS = 41  # L0..L39 transformer blocks + L40 final norm & LM head

# Fixed per-layer small-parameter slab layout on DRAM bank 0 (bytes relative to ldt->small_off)
LDT_BYTES_ALIGNED = 12288       # 41 * 256 = 10496 B, padded to 6 * 2048 = 12288 B
SLAB_STRIDE = 163840            # 160 KiB = 80 x 2048 B pages per layer (L0..L40 -> 6.55 MB total)

SLAB_ATTN_NORM_F32 = 0          # 5 x [32x32] dense fp32 tiles (20,480 B) for R0..R4 (L40: norm.weight)
SLAB_FFN_NORM_F32 = 20480       # 5 x [32x32] dense fp32 tiles (20,480 B) for R0..R4
SLAB_Q_NORM_F32 = 40960         # 2 x [32x32] dense fp32 tiles ( 8,192 B) for Q (1280 + 768 zero pad)
SLAB_KV_NORM_F32 = 49152        # 1 x [32x32] dense fp32 tile  ( 4,096 B) for Q ( 512 + 512 zero pad)
SLAB_COMP_NORM_F32 = 53248      # 1 x [32x32] dense fp32 tile  ( 4,096 B) for Q ( 512 + 512 zero pad)
SLAB_IDX_KNORM_F32 = 57344      # 1 x [32x32] dense fp32 tile  ( 4,096 B) for Q ( 128 + 896 zero pad)
SLAB_HC_ATTN_PARAMS = 61440     # 32 x u32 (128 B): P[0..2]=scale, P[3..26]=base, P[27]=hc_eps, P[28]=norm_eps
SLAB_HC_FFN_PARAMS = 61568      # 32 x u32 (128 B): P[0..2]=scale, P[3..26]=base, P[27]=hc_eps, P[28]=norm_eps
SLAB_ATTN_SINK = 61696          # 32 x f32 (128 B): chip's 8 query heads attn_sink[ci*8:(ci+1)*8]
SLAB_GATE_BIAS = 61824          # 64 x f32 (256 B): chip's 48 experts ffn.gate.bias[ci*48:(ci+1)*48] + -inf pad
SLAB_GATE_BIAS_VL = 62080       # 64 x f32 (256 B): chip's 48 experts ffn.gate.bias_vl[ci*48:(ci+1)*48] + -inf pad
SLAB_GATE_BIAS_ALL = 62464      # 384 x f32 (1,536 B): full 384-expert ffn.gate.bias replicated for Role S
SLAB_GATE_BIAS_VL_ALL = 64000   # 384 x f32 (1,536 B): full 384-expert ffn.gate.bias_vl replicated for Role S
SLAB_ENGRAM_QK_F32 = 65536      # 20 x [32x32] dense fp32 tiles (81,920 B): [r=0..4, c=0..3] rne_bf16(q_w * k_w)

# Persistent KV arena bank-striped sub-offsets (relative to dram_kv_base on each bank b in 0..11)
# Window KV: 40 layers x 128 rows; row r lives on bank (r % 12) at row_slot (r // 12), 1024 B/row (512 bf16).
KV_WIN_ROWS_PER_BANK = 12       # ceil(128 / 12) = 11 -> 12 rows/bank * 1024 B = 12,288 B (6 x 2048 B) per layer
KV_WIN_LAYER_STRIDE = KV_WIN_ROWS_PER_BANK * 1024  # 12,288 B/bank/layer
KV_WIN_TOTAL_PER_BANK = N_LAYERS * KV_WIN_LAYER_STRIDE  # 491,520 B/bank

# Pair state (bank 0) & candidate lists (bank 0) live right after KV_WIN_TOTAL_PER_BANK on bank 0;
# we reserve 65,536 B across all banks so ckv/ik stay 2048 B aligned on every bank.
KV_META_OFFSET = KV_WIN_TOTAL_PER_BANK             # 491,520
KV_PAIR_STATE_OFF = KV_META_OFFSET + 0             # 3 slots (L2->0, L8->1, L14->2) x 8192 B (kv_st[2,512] f32 + sc_st[2,512] f32) = 24,576 B
KV_CAND_OFF = KV_META_OFFSET + 24576               # 8 slots x 3072 B = 24,576 B (top-512 indices per index source)
KV_CAND_BLOCKS_OFF = KV_META_OFFSET + 49152        # 16,384 B: L20 1M-context bit-packed cand_blocks (131,072 blocks)
KV_CKV_BASE_OFF = KV_META_OFFSET + 65536           # 557,056 B

KV_SOURCES = (2, 8, 14, 20)
INDEX_SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)


def tilize_f32_dense(vec_f32: np.ndarray, n_tiles: int) -> np.ndarray:
    """Pack a 1D float32 vector into n_tiles [32x32] face-ordered float32 tiles ([n_tiles, 1024] uint32 bits).

    Matches Wormhole TILE_LAYOUT + sops_sfpu.hpp dense tile contract: element (32*r + c) of tile t sits in
    face ((r // 16) * 2 + (c // 16)) at face offset ((r % 16) * 16 + (c % 16)). Trailing elements past len(vec_f32)
    are zero-padded so tile_sumsq ignores them cleanly.
    """
    buf = np.zeros(n_tiles * 1024, dtype=np.float32)
    flat = np.asarray(vec_f32, dtype=np.float32).reshape(-1)
    assert flat.size <= buf.size, (flat.size, buf.size)
    buf[: flat.size] = flat
    t32 = buf.reshape(n_tiles, 2, 16, 2, 16).transpose(0, 1, 3, 2, 4).reshape(n_tiles, 1024)
    return np.ascontiguousarray(t32).view(np.uint32).reshape(-1)


def rne_bf16_f32(x: np.ndarray) -> np.ndarray:
    """Round float32 array to nearest-even bf16, returning float32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    u = ((u + 0x7FFF + lsb) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


def _pack_hc_params(scale_f32: np.ndarray, base_f32: np.ndarray,
                    hc_eps: float = 1e-6, norm_eps: float = 1e-20) -> np.ndarray:
    """Pack 32 u32 words matching sops::sinkhorn P[0..27] (+ P[28] = norm_eps)."""
    w = np.zeros(32, dtype=np.float32)
    w[0:3] = np.asarray(scale_f32, dtype=np.float32).reshape(3)
    w[3:27] = np.asarray(base_f32, dtype=np.float32).reshape(24)
    w[27] = np.float32(hc_eps)
    w[28] = np.float32(norm_eps)
    return w.view(np.uint32)


def compute_router_bank0_offsets(geom: RF.ResidentGeom, ldt_rows_chip0: list[dict[str, Any]]) -> list[int]:
    """Compute exact byte offset of ffn.gate (mv_id=12) on DRAM bank 0 for L0..L39 (0 for L40)."""
    offs = []
    for layer in range(N_LDT_ROWS):
        if layer >= N_LAYERS:
            offs.append(0)
            continue
        bp = geom.layer_bank_plan(layer)
        mv_ord = next(i for i, m in enumerate(bp["matvecs"]) if m["name"] == "ffn.gate")
        u0 = next(u for u in bp["banks"][0] if u["matvec_ord"] == mv_ord and u["s"] == 0)
        offs.append(int(ldt_rows_chip0[layer]["res_off"][0]) + int(u0["bank_tile_off"]) * 2048)
    return offs


class KVLayout:
    """Deterministic DRAM byte offsets (per bank) for window KV, ckv, ik, pair_state, and cand."""

    def __init__(self, dram_kv_base: int, max_seq: int = 8192):
        assert max_seq >= 128 and max_seq % 128 == 0, max_seq
        self.dram_kv_base = int(dram_kv_base)
        self.max_seq = int(max_seq)
        # Compressed KV sources: L2, L8, L14 have ratio 2; L20 has ratio 1.
        self.ckv_cap = {2: max_seq // 2, 8: max_seq // 2, 14: max_seq // 2, 20: max_seq}
        self.ckv_rows_per_bank = {k: (v + N_BANKS - 1) // N_BANKS for k, v in self.ckv_cap.items()}
        cur = KV_CKV_BASE_OFF
        self.ckv_off: dict[int, int] = {}
        self.ik_off: dict[int, int] = {}
        for src in KV_SOURCES:
            rpb = self.ckv_rows_per_bank[src]
            # 1024 B per ckv row, rounded up to 2048 B page boundary
            ckv_bytes = ((rpb * 1024 + 2047) // 2048) * 2048
            self.ckv_off[src] = cur
            cur += ckv_bytes
        for src in KV_SOURCES:
            rpb = self.ckv_rows_per_bank[src]
            # 256 B per ik row, rounded up to 2048 B page boundary
            ik_bytes = ((rpb * 256 + 2047) // 2048) * 2048
            self.ik_off[src] = cur
            cur += ik_bytes
        self.bytes_per_bank = ((cur + 2047) // 2048) * 2048
        self.pages_per_bank = self.bytes_per_bank // 2048

    def ring_addr(self, layer: int) -> int:
        assert 0 <= layer < N_LAYERS
        return self.dram_kv_base + layer * KV_WIN_LAYER_STRIDE

    def ckv_addr(self, kv_src: int) -> int:
        return self.dram_kv_base + self.ckv_off[kv_src] if kv_src in self.ckv_off else 0

    def ik_addr(self, kv_src: int) -> int:
        return self.dram_kv_base + self.ik_off[kv_src] if kv_src in self.ik_off else 0

    def pair_state_addr(self, slot: int) -> int:
        return (self.dram_kv_base + KV_PAIR_STATE_OFF + slot * 8192) if 0 <= slot < 3 else 0

    def cand_addr(self, topk_src: int) -> int:
        if topk_src not in INDEX_SOURCES:
            return 0
        idx = INDEX_SOURCES.index(topk_src)
        return self.dram_kv_base + KV_CAND_OFF + idx * 3072

    def cand_blocks_addr(self) -> int:
        return self.dram_kv_base + KV_CAND_BLOCKS_OFF


def build_small_ldt_bank0(
    res_dir: str,
    geom: RF.ResidentGeom,
    dram_small_base: int,
    kv_layout: KVLayout,
    shared_dram_base: int,
) -> tuple[np.ndarray, list[list[dict[str, Any]]]]:
    """Build [8, total_pages_bank0, 1024] uint16 bank-0 payload containing patched LDT[0..40] + 41 pre-tilized slabs."""
    total_bytes = LDT_BYTES_ALIGNED + N_LDT_ROWS * SLAB_STRIDE
    assert total_bytes % 2048 == 0
    pages_b0 = total_bytes // 2048
    bank0_u8 = np.zeros((N_CHIPS, total_bytes), dtype=np.uint8)

    raw_ldts: list[list[dict[str, Any]]] = []
    small_blobs: list[bytes] = []
    for ci in range(N_CHIPS):
        cdir = os.path.join(res_dir, f"chip{ci}")
        lb = open(os.path.join(cdir, "ldt.bin"), "rb").read()
        assert len(lb) == N_LDT_ROWS * RF.LDT_ROW_BYTES
        raw_ldts.append([
            RF.unpack_ldt_row(lb[i * RF.LDT_ROW_BYTES : (i + 1) * RF.LDT_ROW_BYTES], verify_crc=True)
            for i in range(N_LDT_ROWS)
        ])
        small_blobs.append(open(os.path.join(cdir, "small.bin"), "rb").read())

    router_offs = compute_router_bank0_offsets(geom, raw_ldts[0])

    # Unpack small.bin per layer once (small.bin entries are replicated across chips; chip slices are taken here)
    parsed_small: list[dict[str, np.ndarray]] = []
    for layer in range(N_LDT_ROWS):
        r0 = raw_ldts[0][layer]
        entries, _ = RF.unpack_small_layer(
            small_blobs[0][r0["small_off"] : r0["small_off"] + r0["small_bytes"]],
            verify_crc=True,
        )
        parsed_small.append(entries)

    patched_ldts: list[list[dict[str, Any]]] = [[] for _ in range(N_CHIPS)]

    for layer in range(N_LDT_ROWS):
        ents = parsed_small[layer]
        slab_rel = LDT_BYTES_ALIGNED + layer * SLAB_STRIDE
        slab_abs = dram_small_base + slab_rel

        if layer == N_LAYERS:
            norm_f32 = RF.from_bf16_bits(ents["norm.weight"])
            norm_tiles = tilize_f32_dense(norm_f32, 5).view(np.uint8)
            for ci in range(N_CHIPS):
                bank0_u8[ci, slab_rel + SLAB_ATTN_NORM_F32 : slab_rel + SLAB_ATTN_NORM_F32 + norm_tiles.size] = norm_tiles
        else:
            p = f"layers.{layer}"
            an_tiles = tilize_f32_dense(RF.from_bf16_bits(ents[f"{p}.attn_norm.weight"]), 5).view(np.uint8)
            fn_tiles = tilize_f32_dense(RF.from_bf16_bits(ents[f"{p}.ffn_norm.weight"]), 5).view(np.uint8)
            qn_tiles = tilize_f32_dense(RF.from_bf16_bits(ents[f"{p}.attn.q_norm.weight"]), 2).view(np.uint8)
            kvn_tiles = tilize_f32_dense(RF.from_bf16_bits(ents[f"{p}.attn.kv_norm.weight"]), 1).view(np.uint8)
            cn_key = f"{p}.attn.compressor.norm.weight"
            ikn_key = f"{p}.attn.indexer.k_norm.weight"
            cn_tiles = tilize_f32_dense(RF.from_bf16_bits(ents[cn_key]), 1).view(np.uint8) if cn_key in ents else None
            ikn_tiles = tilize_f32_dense(RF.from_bf16_bits(ents[ikn_key]), 1).view(np.uint8) if ikn_key in ents else None

            hc_a = _pack_hc_params(ents[f"{p}.hc_attn_scale"], ents[f"{p}.hc_attn_base"]).view(np.uint8)
            hc_f = _pack_hc_params(ents[f"{p}.hc_ffn_scale"], ents[f"{p}.hc_ffn_base"]).view(np.uint8)

            sink_all = np.asarray(ents[f"{p}.attn.attn_sink"], dtype=np.float32).reshape(64)
            gb_all = np.asarray(ents[f"{p}.ffn.gate.bias"], dtype=np.float32).reshape(384)
            gb_vl_all = np.asarray(ents[f"{p}.ffn.gate.bias_vl"], dtype=np.float32).reshape(384)

            eg_tiles = None
            if f"{p}.engram.q_weight" in ents:
                qw = RF.from_bf16_bits(ents[f"{p}.engram.q_weight"]).reshape(4, 5120)
                kw = RF.from_bf16_bits(ents[f"{p}.engram.k_weight"]).reshape(4, 5120)
                qk = rne_bf16_f32(qw * kw)  # [4, 5120], matching weights.py eg_qk = q_weight * k_weight (bf16)
                blocks = []
                for r_idx in range(5):
                    for c_idx in range(4):
                        blocks.append(tilize_f32_dense(qk[c_idx, r_idx * 1024 : (r_idx + 1) * 1024], 1))
                eg_tiles = np.concatenate(blocks, axis=0).view(np.uint8)

            for ci in range(N_CHIPS):
                base = slab_rel
                bank0_u8[ci, base + SLAB_ATTN_NORM_F32 : base + SLAB_ATTN_NORM_F32 + 20480] = an_tiles
                bank0_u8[ci, base + SLAB_FFN_NORM_F32 : base + SLAB_FFN_NORM_F32 + 20480] = fn_tiles
                bank0_u8[ci, base + SLAB_Q_NORM_F32 : base + SLAB_Q_NORM_F32 + 8192] = qn_tiles
                bank0_u8[ci, base + SLAB_KV_NORM_F32 : base + SLAB_KV_NORM_F32 + 4096] = kvn_tiles
                if cn_tiles is not None:
                    bank0_u8[ci, base + SLAB_COMP_NORM_F32 : base + SLAB_COMP_NORM_F32 + 4096] = cn_tiles
                if ikn_tiles is not None:
                    bank0_u8[ci, base + SLAB_IDX_KNORM_F32 : base + SLAB_IDX_KNORM_F32 + 4096] = ikn_tiles
                bank0_u8[ci, base + SLAB_HC_ATTN_PARAMS : base + SLAB_HC_ATTN_PARAMS + 128] = hc_a
                bank0_u8[ci, base + SLAB_HC_FFN_PARAMS : base + SLAB_HC_FFN_PARAMS + 128] = hc_f

                sink_buf = np.zeros(32, dtype=np.float32)
                sink_buf[:8] = sink_all[ci * 8 : (ci + 1) * 8]
                bank0_u8[ci, base + SLAB_ATTN_SINK : base + SLAB_ATTN_SINK + 128] = sink_buf.view(np.uint8)

                gb_buf = np.full(64, -np.inf, dtype=np.float32)
                gb_buf[:48] = gb_all[ci * 48 : (ci + 1) * 48]
                bank0_u8[ci, base + SLAB_GATE_BIAS : base + SLAB_GATE_BIAS + 256] = gb_buf.view(np.uint8)

                gb_vl_buf = np.full(64, -np.inf, dtype=np.float32)
                gb_vl_buf[:48] = gb_vl_all[ci * 48 : (ci + 1) * 48]
                bank0_u8[ci, base + SLAB_GATE_BIAS_VL : base + SLAB_GATE_BIAS_VL + 256] = gb_vl_buf.view(np.uint8)

                bank0_u8[ci, base + SLAB_GATE_BIAS_ALL : base + SLAB_GATE_BIAS_ALL + 1536] = gb_all.view(np.uint8)
                bank0_u8[ci, base + SLAB_GATE_BIAS_VL_ALL : base + SLAB_GATE_BIAS_VL_ALL + 1536] = gb_vl_all.view(np.uint8)

                if eg_tiles is not None:
                    bank0_u8[ci, base + SLAB_ENGRAM_QK_F32 : base + SLAB_ENGRAM_QK_F32 + 81920] = eg_tiles

        for ci in range(N_CHIPS):
            row = dict(raw_ldts[ci][layer])
            row["router_off"] = int(router_offs[layer])
            row["small_off"] = int(slab_abs)
            row["small_bytes"] = int(SLAB_STRIDE)
            if layer < N_LAYERS:
                kv_src = int(row["kv_src"])
                topk_src = int(row["topk_src"])
                ps_slot = int(row["pair_state_slot"])
                row["ring_addr"] = int(kv_layout.ring_addr(layer))
                row["ckv_addr"] = int(kv_layout.ckv_addr(kv_src))
                row["ik_addr"] = int(kv_layout.ik_addr(kv_src))
                row["n_shard_cap"] = int(kv_layout.ckv_cap.get(kv_src, 0))
                row["pair_state_addr"] = int(kv_layout.pair_state_addr(ps_slot))
                row["cand_addr"] = int(kv_layout.cand_addr(topk_src))
                row["dir_base"] = int(layer * 384)
            packed_row = RF.pack_ldt_row(row)
            bank0_u8[ci, layer * RF.LDT_ROW_BYTES : (layer + 1) * RF.LDT_ROW_BYTES] = np.frombuffer(packed_row, np.uint8)
            patched_ldts[ci].append(RF.unpack_ldt_row(packed_row, verify_crc=True))

    return bank0_u8.view(np.uint16).reshape(N_CHIPS, pages_b0, 1024), patched_ldts


class DMKStore:
    """Owns all persistent 8-chip DRAM buffers for the 40L + Head DMK."""

    def __init__(
        self,
        mesh: Any,
        res_dir: str = RES_DIR_DEFAULT,
        plan_path: str = PLAN_PATH,
        max_seq: int = 8192,
        n_mx_slots: int = 2600,
        load_head: bool = True,
        load_embed: bool = True,
    ):
        import torch
        import ttnn

        self.torch = torch
        self.ttnn = ttnn
        self.mesh = mesh
        self.res_dir = res_dir
        self.plan = json.load(open(plan_path))
        schema = json.load(open(os.path.join(res_dir, "schema.json")))
        ckpt_dir = schema["ckpt_dir"]
        if not os.path.exists(ckpt_dir):
            home = os.path.expanduser("~")
            if ckpt_dir.startswith(home + "/"):
                ckpt_dir = "/host_home/" + ckpt_dir[len(home) + 1 :]
            elif ckpt_dir.startswith("/host_home/"):
                ckpt_dir = os.path.join(home, ckpt_dir[len("/host_home/") :])
        self.geom = RF.ResidentGeom(ckpt_dir)
        self.chip_wpairs = [self.plan["chips"][ci]["w_pairs"] for ci in range(N_CHIPS)]
        self.timings: dict[str, float] = {}

        t0 = time.perf_counter()
        self.residents_t, self.dram_residents_base, self.residents_bytes = self._upload_bank_files(
            "residents", page_u16=1024
        )
        self.timings["residents_s"] = time.perf_counter() - t0

        t1 = time.perf_counter()
        if load_head:
            self.head_t, self.dram_head_base, self.head_bytes = self._upload_bank_files("head", page_u16=1024)
        else:
            self.head_t, self.dram_head_base, self.head_bytes = None, 0, 0
        self.timings["head_s"] = time.perf_counter() - t1

        t2 = time.perf_counter()
        if load_embed:
            self.embed_t, self.dram_embed_base, self.embed_bytes = self._upload_bank_files("embed", page_u16=640)
        else:
            self.embed_t, self.dram_embed_base, self.embed_bytes = None, 0, 0
        self.timings["embed_s"] = time.perf_counter() - t2

        # Pre-allocate small_ldt_t and kv_t first so we know their exact DRAM base addresses + mx_slot_ts[0] base
        t3 = time.perf_counter()
        small_pages_b0 = (LDT_BYTES_ALIGNED + N_LDT_ROWS * SLAB_STRIDE) // 2048
        self.small_pages_per_bank = small_pages_b0
        self.small_ldt_t = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, N_BANKS * small_pages_b0, 1024]),
            ttnn.uint16,
            ttnn.ROW_MAJOR_LAYOUT,
            mesh,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        self.dram_ldt_base = int(self.small_ldt_t.buffer_address())

        # Compute KV layout at a provisional base, allocate kv_t, then bind exact dram_kv_base
        prov_kv = KVLayout(0, max_seq=max_seq)
        self.kv_pages_per_bank = prov_kv.pages_per_bank
        self.kv_t = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, N_BANKS * self.kv_pages_per_bank, 1024]),
            ttnn.uint16,
            ttnn.ROW_MAJOR_LAYOUT,
            mesh,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        self.kv_dram_base = int(self.kv_t.buffer_address())
        self.dram_kv_base = self.kv_dram_base
        self.max_seq = int(max_seq)
        self.kv_layout = KVLayout(self.dram_kv_base, max_seq=max_seq)
        self.zero_kv()

        # Allocate per-chip bank-0 auxiliary DRAM buffers BEFORE MX slots so n_mx_slots=-1 sees exact free DRAM
        self.logits_t = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, N_BANKS * 32, 1024]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        self.dram_logits_base = int(self.logits_t.buffer_address())

        self.engram_t = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, N_BANKS * 12, 1024]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        self.dram_engram_base = int(self.engram_t.buffer_address())

        # Host-side YaRN RoPE cos/sin table (sent inline 1 row/token in TokenRecord; zero device DRAM needed!)
        self.rope_t = None
        self.dram_rope_base = 0
        self.rope_table_f32 = self._build_rope_table_f32(min(1048576, max(int(max_seq), 65536)))

        # Auto-size MX expert slots from remaining free DRAM per bank when n_mx_slots < 0
        # (capped at 4400 = 110/layer: 4400 * sizeof(SlotRec=8B) = 35,200 B <= mk41::s::SIZE_dir_slots = 35,400 B)
        if int(n_mx_slots) < 0:
            mv = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
            free_per_bank = int(mv.total_bytes_free_per_bank)
            reserve_bytes = 512 * 1024
            slot_bytes_per_bank = 45 * 4352
            avail_slots = max(0, (free_per_bank - reserve_bytes) // slot_bytes_per_bank)
            n_mx_slots = min(4400, avail_slots)
            assert n_mx_slots >= 240, f"Insufficient free DRAM for MX pool: free_per_bank={free_per_bank} -> {n_mx_slots} slots"

        # Allocate MX expert slots in DRAM (sorted by buffer_address; verify constant slot stride if n_mx_slots > 0)
        self.mx_slot_ts: list[Any] = []
        self.shared_dram_base = 0
        self.mx_slot_stride = 45 * 4352  # 195,840 B/bank if contiguous, else exact delta from allocator
        if n_mx_slots > 0:
            mx_shape = ttnn.Shape([1, 540, 1088])
            raw_slots = [
                ttnn.allocate_tensor_on_device(
                    mx_shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
                )
                for _ in range(int(n_mx_slots))
            ]
            raw_slots.sort(key=lambda t: int(t.buffer_address()))
            self.mx_slot_ts = raw_slots
            self.shared_dram_base = int(raw_slots[0].buffer_address())
            if len(raw_slots) >= 2:
                strides = {
                    int(raw_slots[i + 1].buffer_address()) - int(raw_slots[i].buffer_address())
                    for i in range(len(raw_slots) - 1)
                }
                assert len(strides) == 1, f"Non-uniform MX slot DRAM strides: {sorted(strides)[:8]}"
                self.mx_slot_stride = next(iter(strides))
        self.n_mx_slots = len(self.mx_slot_ts)

        # Build & upload patched LDT + 41 pre-tilized per-layer small slabs into small_ldt_t bank 0
        bank0_payload, self.patched_ldts = build_small_ldt_bank0(
            res_dir=res_dir,
            geom=self.geom,
            dram_small_base=self.dram_ldt_base,
            kv_layout=self.kv_layout,
            shared_dram_base=self.shared_dram_base,
        )
        b0_u8 = np.ascontiguousarray(bank0_payload[0]).view(np.uint8).reshape(-1)
        self.gate_bias_f32 = np.zeros((N_LAYERS, 384), dtype=np.float32)
        for _l in range(N_LAYERS):
            _off = LDT_BYTES_ALIGNED + _l * SLAB_STRIDE + SLAB_GATE_BIAS_ALL
            self.gate_bias_f32[_l] = np.frombuffer(b0_u8[_off : _off + 1536], dtype=np.float32)
        small_img = np.zeros((N_CHIPS, N_BANKS * small_pages_b0, 1024), dtype=np.uint16)
        small_img[:, 0::N_BANKS, :] = bank0_payload
        h_small = ttnn.from_torch(
            torch.from_numpy(small_img),
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        ttnn.copy_host_to_device_tensor(h_small, self.small_ldt_t)

        ttnn.synchronize_device(mesh)
        self.timings["small_kv_mx_s"] = time.perf_counter() - t3

    @staticmethod
    def _build_rope_table_f32(max_seq: int) -> np.ndarray:
        """Build [max_seq, 256] float32 host RoPE cos/sin table (win, csa, grp2) via pure numpy YaRN."""
        import math

        def _freqs_np(seqlen: int, base: float, orig_len: int = 0) -> np.ndarray:
            dim = 64
            idx = np.arange(0, dim, 2, dtype=np.float32)
            f = 1.0 / (np.float32(base) ** (idx / np.float32(dim)))
            if orig_len > 0:
                def cd(r: float) -> float:
                    return dim * math.log(orig_len / (r * 2.0 * math.pi)) / (2.0 * math.log(base))
                low = max(math.floor(cd(32)), 0)
                high = min(math.ceil(cd(1)), dim - 1)
                ramp = (np.arange(dim // 2, dtype=np.float32) - np.float32(low)) / np.float32(max(high - low, 1e-3))
                smooth = 1.0 - np.clip(ramp, 0.0, 1.0)
                f = (f / np.float32(16.0)) * (np.float32(1.0) - smooth) + f * smooth
            pos_v = np.arange(seqlen, dtype=np.float32)[:, None]
            return pos_v * f[None, :]

        ang_win = _freqs_np(max_seq, 10000.0, 0)
        ang_csa = _freqs_np(max_seq, 160000.0, 65536)
        g2_idx = np.maximum(np.arange(max_seq, dtype=np.int64) - 1, 0)
        rec = np.zeros((max_seq, 256), dtype=np.float32)
        rec[:, 0:32] = np.cos(ang_win)
        rec[:, 32:64] = np.sin(ang_win)
        rec[:, 64:96] = np.cos(ang_csa)
        rec[:, 96:128] = np.sin(ang_csa)
        rec[:, 128:160] = np.cos(ang_csa[g2_idx])
        rec[:, 160:192] = np.sin(ang_csa[g2_idx])
        return rec

    def ensure_rope(self, required_seq: int) -> None:
        """Grow host-side RoPE cos/sin table on demand up to 1,048,576 tokens."""
        req = int(required_seq)
        if req <= int(self.rope_table_f32.shape[0]):
            return
        if req > 1048576:
            raise ValueError(f"Requested RoPE sequence length {req} exceeds 1,048,576 limit")
        cur = max(65536, int(self.rope_table_f32.shape[0]))
        while cur < req:
            cur = min(1048576, cur * 2)
        self.rope_table_f32 = self._build_rope_table_f32(cur)

    def _upload_bank_files(self, prefix: str, page_u16: int) -> tuple[Any, int, int]:
        torch, ttnn = self.torch, self.ttnn
        page_bytes = page_u16 * 2
        sizes = [
            os.path.getsize(os.path.join(self.res_dir, "chip0", f"{prefix}_bank{b:02d}.bin"))
            for b in range(N_BANKS)
        ]
        max_pages = (max(sizes) + page_bytes - 1) // page_bytes
        img = np.zeros((N_CHIPS, N_BANKS * max_pages, page_u16), dtype=np.uint16)
        for ci in range(N_CHIPS):
            for b in range(N_BANKS):
                raw = np.fromfile(
                    os.path.join(self.res_dir, f"chip{ci}", f"{prefix}_bank{b:02d}.bin"),
                    dtype=np.uint16,
                )
                n_full = raw.size // page_u16
                rem = raw.size % page_u16
                pb = int(self.chip_wpairs[ci][b]["bank"])
                if n_full:
                    img[ci, pb::N_BANKS][:n_full] = raw[: n_full * page_u16].reshape(n_full, page_u16)
                if rem:
                    img[ci, pb::N_BANKS][n_full, :rem] = raw[n_full * page_u16 :]
        h = ttnn.from_torch(
            torch.from_numpy(img),
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )
        dev_t = ttnn.to_device(h, self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.synchronize_device(self.mesh)
        del h, img
        return dev_t, int(dev_t.buffer_address()), sum(sizes) * N_CHIPS

    def zero_kv(self) -> None:
        """Zero all persistent KV / ckv / ik / pair_state / cand DRAM pages across all 8 chips."""
        torch, ttnn = self.torch, self.ttnn
        z = torch.zeros((N_CHIPS, N_BANKS * self.kv_pages_per_bank, 1024), dtype=torch.uint16)
        hz = ttnn.from_torch(
            z,
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )
        ttnn.copy_host_to_device_tensor(hz, self.kv_t)
        ttnn.synchronize_device(self.mesh)

    def read_logits_f32(self) -> np.ndarray:
        """Read back [129280] float32 vocabulary logits written by Role A onto bank 0 of self.logits_t."""
        ttnn = self.ttnn
        t_host = ttnn.to_torch(self.logits_t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
        u16 = t_host.view(self.torch.uint16).numpy()  # [8, 12 * 32, 1024]
        b0 = np.ascontiguousarray(u16[:, 0::N_BANKS, :]).reshape(N_CHIPS, -1).view(np.float32)
        return np.ascontiguousarray(b0[:, :16160].reshape(-1))

    def sync_kv_from_dsv41(self, dsv_model: Any, seq_len: int) -> None:
        """Copy prefilled window KV, compressed KV, indexer keys, and odd-pos pair_state from dsv41 Model into kv_t."""
        torch, ttnn = self.torch, self.ttnn
        seq_len = int(seq_len)
        assert 0 <= seq_len <= self.max_seq, (seq_len, self.max_seq)
        cat0 = ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        kv_banks = np.zeros((N_BANKS, self.kv_pages_per_bank * 2048), dtype=np.uint8)

        for layer in range(N_LAYERS):
            attn = dsv_model.layers[layer].attn
            win_t = ttnn.to_torch(attn.win, mesh_composer=cat0)[0, 0, :128, :512].contiguous()
            win_u8 = win_t.view(torch.uint16).numpy().view(np.uint8).reshape(128, 1024)
            base = layer * KV_WIN_LAYER_STRIDE
            for b in range(N_BANKS):
                rows_b = win_u8[b::N_BANKS]
                if rows_b.shape[0]:
                    kv_banks[b, base : base + rows_b.shape[0] * 1024] = rows_b.reshape(-1)

        for src in KV_SOURCES:
            attn = dsv_model.layers[src].attn
            ratio = 2 if src < 20 else 1
            n_c = seq_len // ratio
            if n_c > 0:
                ckv_t = ttnn.to_torch(attn.ckv, mesh_composer=cat0)[0, 0, :n_c, :512].contiguous()
                ckv_u8 = ckv_t.view(torch.uint16).numpy().view(np.uint8).reshape(n_c, 1024)
                ik_t = ttnn.to_torch(attn.ik, mesh_composer=cat0)[0, 0, :n_c, :128].contiguous()
                ik_u8 = ik_t.view(torch.uint16).numpy().view(np.uint8).reshape(n_c, 256)
                c_off = self.kv_layout.ckv_off[src]
                i_off = self.kv_layout.ik_off[src]
                for b in range(N_BANKS):
                    cb = ckv_u8[b::N_BANKS]
                    if cb.shape[0]:
                        kv_banks[b, c_off : c_off + cb.shape[0] * 1024] = cb.reshape(-1)
                    ib = ik_u8[b::N_BANKS]
                    if ib.shape[0]:
                        kv_banks[b, i_off : i_off + ib.shape[0] * 256] = ib.reshape(-1)

            if src in (2, 8, 14) and (seq_len & 1) == 1 and getattr(attn, "st", None) is not None:
                bk, bs = attn.st
                bk_f32 = ttnn.to_torch(bk, mesh_composer=cat0)[0, 0, 0, :512].float().numpy()
                bs_f32 = ttnn.to_torch(bs, mesh_composer=cat0)[0, 0, 0, :512].float().numpy()
                slot = (2, 8, 14).index(src)
                ps_off = KV_PAIR_STATE_OFF + slot * 8192
                kv_banks[0, ps_off : ps_off + 4096] = tilize_f32_dense(bs_f32, 1).view(np.uint8)
                kv_banks[0, ps_off + 4096 : ps_off + 8192] = tilize_f32_dense(bk_f32, 1).view(np.uint8)

        interleaved_1 = np.ascontiguousarray(
            kv_banks.view(np.uint16).reshape(N_BANKS, self.kv_pages_per_bank, 1024).transpose(1, 0, 2)
        ).reshape(1, N_BANKS * self.kv_pages_per_bank, 1024)
        img = np.repeat(interleaved_1, N_CHIPS, axis=0)
        h_kv = ttnn.from_torch(
            torch.from_numpy(img),
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )
        ttnn.copy_host_to_device_tensor(h_kv, self.kv_t)
        ttnn.synchronize_device(self.mesh)

    def ldt_row_bytes(self, chip: int, layer: int) -> bytes:
        return RF.pack_ldt_row(self.patched_ldts[chip][layer])

    def deallocate(self) -> None:
        ttnn = self.ttnn
        for t in self.mx_slot_ts:
            ttnn.deallocate(t)
        self.mx_slot_ts.clear()
        for t in (
            getattr(self, "rope_t", None),
            getattr(self, "engram_t", None),
            getattr(self, "logits_t", None),
            self.kv_t,
            self.small_ldt_t,
            self.embed_t,
            self.head_t,
            self.residents_t,
        ):
            if t is not None:
                ttnn.deallocate(t)
