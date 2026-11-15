#!/usr/bin/env python3
"""Persistent 40-layer + LM head on-card C++ DMK runner with live libk15_pager.so PCIe paging.

Drives the 504-core persistent Decode Megakernel across all 8 Wormhole B0 chips (1x8 ring):
  - SubDevice {MK} (63 Tensix/chip): runs L0..L39 + L40 Head continuously across tokens
  - SubDevice {AUX} (1 Tensix/chip): streams 18.80 MB MXFP4 expert misses into DRAM + 16 B READY into S L1
  - ttnn.D2HSocket on primary MMIO L-chip IO core: receives 128 B Request & Publish pages with sub-us wakeup
  - Zero host model FLOPs, zero Mock* stand-ins, zero time.sleep, zero fixture/golden opens
"""
from __future__ import annotations

from collections import deque
import ctypes
import json
import os
import subprocess
import struct
import sys
import threading
import time
from typing import Any, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_DIR = os.path.dirname(HERE)
MK_DIR = os.path.dirname(ENGINE_DIR)
OVERHANG_ROOT = os.path.dirname(MK_DIR)
for _p in (ENGINE_DIR, os.path.join(ENGINE_DIR, "host")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dmk_program as dp  # noqa: E402
from decode.dmk_store import DMKStore  # noqa: E402
from engine import EngramStore  # noqa: E402

MAGIC_REQUEST_V1 = 0x4D4B5201
MAGIC_REQUEST_RAW = 0x4D4B5251
MAGIC_PUBLISH = 0x4D4B5055
MAGIC_TOKEN_RECORD = 0x4D4B5452

TOK_FLAG_SEEDED_X = 1 << 0
TOK_FLAG_DUMP_LOGITS = 1 << 1
TOK_FLAG_IMAGE = 1 << 2
TOK_FLAG_SKIP_HEAD = 1 << 3
TOK_FLAG_STOP = 1 << 4

OFF_IO_REC_RING = 47872
OFF_IO_DOORBELLS = 89152
TOKEN_RECORD_BYTES = 13760
MX_SHARD_BYTES = 540 * 4352  # 2,350,080 B per chip

PAGER_CPP = os.path.join(MK_DIR, "kernels", "paging", "k15_pager.cpp")
PAGER_SO = os.path.join(MK_DIR, "kernels", "paging", "libk15_pager.so")


def _resolve_path(p: str) -> str:
    if os.path.exists(p):
        return p
    home = os.path.expanduser("~")
    if p.startswith(home + "/"):
        alt = "/host_home/" + p[len(home) + 1 :]
        if os.path.exists(alt):
            return alt
    if p.startswith("/host_home/"):
        alt = os.path.join(home, p[len("/host_home/") :])
        if os.path.exists(alt):
            return alt
    return p


class _PagerJobC(ctypes.Structure):
    _fields_ = [
        ("slot", ctypes.c_uint32),
        ("gen", ctypes.c_uint32),
        ("layer", ctypes.c_uint32),
        ("expert", ctypes.c_uint32),
        ("req_seq", ctypes.c_uint32),
        ("kind", ctypes.c_uint32),
        ("promoted", ctypes.c_uint32),
        ("token", ctypes.c_uint32),
        ("rdy_w0", ctypes.c_uint32),
        ("rdy_w1", ctypes.c_uint32),
        ("rdy_w2", ctypes.c_uint32),
        ("rdy_w3", ctypes.c_uint32),
    ]


class _PagerStatsC(ctypes.Structure):
    _fields_ = [
        ("records", ctypes.c_uint32),
        ("magic_err", ctypes.c_uint32),
        ("crc_err", ctypes.c_uint32),
        ("seq_err", ctypes.c_uint32),
        ("req_pages", ctypes.c_uint32),
        ("consumed", ctypes.c_uint32),
        ("slot_crc_errors", ctypes.c_uint32),
        ("ready_order_violations", ctypes.c_uint32),
        ("rv9_violations", ctypes.c_uint32),
        ("jobs_created", ctypes.c_uint32),
        ("jobs_issued", ctypes.c_uint32),
        ("jobs_retired", ctypes.c_uint32),
        ("cancel_dropped", ctypes.c_uint32),
        ("cancel_late", ctypes.c_uint32),
        ("promote_queued", ctypes.c_uint32),
        ("promote_late", ctypes.c_uint32),
        ("window_max", ctypes.c_uint32),
        ("window_refills", ctypes.c_uint32),
        ("timeouts", ctypes.c_uint32),
        ("errors", ctypes.c_uint32),
        ("stopped", ctypes.c_uint32),
        ("stop_reason", ctypes.c_uint32),
        ("last_err_code", ctypes.c_uint32),
        ("last_err_slot", ctypes.c_uint32),
    ]


_PAGER_CDLL = None
_LIBC = None


def _get_pager_cdll() -> ctypes.CDLL:
    global _PAGER_CDLL
    if _PAGER_CDLL is not None:
        return _PAGER_CDLL
    cpp_p = _resolve_path(PAGER_CPP)
    so_p = _resolve_path(PAGER_SO)
    if not os.path.exists(so_p) or (os.path.exists(cpp_p) and os.path.getmtime(cpp_p) > os.path.getmtime(so_p)):
        subprocess.run(
            ["g++", "-O3", "-march=native", "-std=c++17", "-pthread", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", cpp_p, "-o", so_p],
            check=True,
        )
    lib = ctypes.CDLL(so_p)
    lib.pager_new.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib.pager_new.restype = ctypes.c_void_p
    lib.pager_free.argtypes = [ctypes.c_void_p]
    lib.pager_free.restype = None
    lib.pager_reset.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.pager_reset.restype = None
    lib.pager_feed_record.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    lib.pager_feed_record.restype = ctypes.c_uint32
    lib.pager_has_queued.argtypes = [ctypes.c_void_p]
    lib.pager_has_queued.restype = ctypes.c_uint32
    lib.pager_urgent_queued.argtypes = [ctypes.c_void_p]
    lib.pager_urgent_queued.restype = ctypes.c_uint32
    lib.pager_inflight_count.argtypes = [ctypes.c_void_p]
    lib.pager_inflight_count.restype = ctypes.c_uint32
    lib.pager_min_active_req_seq.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    lib.pager_min_active_req_seq.restype = ctypes.c_uint32
    lib.pager_pop_job.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PagerJobC)]
    lib.pager_pop_job.restype = ctypes.c_uint32
    lib.pager_retire_oldest.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PagerJobC)]
    lib.pager_retire_oldest.restype = ctypes.c_uint32
    lib.pager_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PagerStatsC)]
    lib.pager_get_stats.restype = None
    lib.pager_seed_slot_gen.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.pager_seed_slot_gen.restype = None
    lib.pager_open_mx_store_fast.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    lib.pager_open_mx_store_fast.restype = ctypes.c_int
    lib.pager_stage_mx_shards.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.pager_stage_mx_shards.restype = ctypes.c_int
    lib.pager_register_stage_ring.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.pager_register_stage_ring.restype = ctypes.c_int
    lib.pager_has_pending_ring.argtypes = [ctypes.c_void_p]
    lib.pager_has_pending_ring.restype = ctypes.c_uint32
    lib.pager_pop_staged_job.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_PagerJobC),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.pager_pop_staged_job.restype = ctypes.c_uint32
    lib.pager_mx_expert_ptr.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.pager_mx_expert_ptr.restype = ctypes.c_void_p
    lib.pager_open_engram_slot.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_uint64,
    ]
    lib.pager_open_engram_slot.restype = ctypes.c_int
    lib.pager_fetch_engram_both_48.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_void_p,
    ]
    lib.pager_fetch_engram_both_48.restype = ctypes.c_int
    _PAGER_CDLL = lib
    return lib


def _madvise_hugepage(ptr: int, nbytes: int) -> None:
    global _LIBC
    try:
        if _LIBC is None:
            _LIBC = ctypes.CDLL("libc.so.6")
            _LIBC.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            _LIBC.madvise.restype = ctypes.c_int
        _LIBC.madvise(ctypes.c_void_p(ptr), ctypes.c_size_t(nbytes), 14)  # MADV_HUGEPAGE = 14
    except Exception:
        pass


class _FastEngramHasher:
    """Pure-numpy stateful N-gram hasher matching dsv41/tt/engram.py::EngramHost.hash_ids (zero OpenMP)."""

    def __init__(self, npz_path: str):
        d = np.load(_resolve_path(npz_path))
        self.token_map = np.ascontiguousarray(d["token_map"], dtype=np.int64)
        self.primes = np.ascontiguousarray(d["primes"], dtype=np.int64)        # [2, 3]
        self.offsets = np.ascontiguousarray(d["offsets"], dtype=np.int64)      # [2, 24]
        self.mult = np.ascontiguousarray(d["multipliers"], dtype=np.int64)     # [2, 4]
        self.pad = int(d["pad_id"])
        self.layer_ids = tuple(int(x) for x in d["layer_ids"].tolist())
        self.n_look = int(self.primes.shape[1]) + 1
        self.hist: list[int] = []
        n_layers = int(self.offsets.shape[0])
        self._toks = np.empty(self.n_look, dtype=np.int64)
        self._toks_view = self._toks.reshape((1,) * (self.mult.ndim - 1) + (self.n_look,))
        self._prod = np.empty_like(self.mult, dtype=np.int64)
        self._rolling = np.empty(self.mult.shape[:-1], dtype=np.int64)
        self._out = np.empty(self.offsets.shape, dtype=np.int64)
        out_flat = self._out.reshape(n_layers, -1)
        self._direct_mod = self._rolling.ndim == 2 or (self._rolling.ndim == 1 and self.primes.ndim == 3)
        self._p_views = []
        self._out_slices = []
        col = 0
        for i in range(1, self.n_look):
            p_raw = self.primes[:, i - 1]
            p_v = p_raw[:, None] if self._rolling.ndim == 2 else p_raw
            w = (
                int(self._rolling.shape[1])
                if self._rolling.ndim == 2
                else int(np.prod(np.broadcast_shapes(self._rolling[..., None].shape, p_raw.shape)) // n_layers)
            )
            self._p_views.append(p_v)
            self._out_slices.append(out_flat[:, col : col + w])
            col += w

    def reset(self) -> None:
        self.hist.clear()

    def seed_prompt(self, token_ids: Sequence[int] | np.ndarray, start_pos: int = 0,
                    token_mask: Sequence[bool] | np.ndarray | None = None) -> None:
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        comp = self.token_map[ids].astype(np.int64)
        if token_mask is not None:
            comp = np.where(np.asarray(token_mask, dtype=bool).reshape(-1), comp, -1)
        self.hist = self.hist[: int(start_pos)] + comp.tolist()

    def hash_one(self, tok_id: int, pos: int, is_valid: bool = True) -> np.ndarray:
        """Record token at `pos` and return [2, 24] int64 row indices for (L1, L14)."""
        pos = int(pos)
        cid = int(self.token_map[int(tok_id)]) if (is_valid and int(tok_id) >= 0) else -1
        hist = self.hist
        if pos < len(hist):
            del hist[pos:]
        elif pos > len(hist):
            hist.extend([-1] * (pos - len(hist)))
        hist.append(cid)

        toks = self._toks
        pad = self.pad
        blocked = False
        for sh in range(self.n_look):
            idx = pos - sh
            if idx < 0:
                blocked = True
                toks[sh] = pad
            else:
                src = hist[idx]
                if src == -1:
                    blocked = True
                toks[sh] = pad if blocked else src

        return self._finish_hash(toks)

    def _finish_hash(self, toks: np.ndarray) -> np.ndarray:
        # Match dsv41/tt/engram.py lines 38-43 with zero per-token allocations
        with np.errstate(over="ignore"):
            np.multiply(self._toks_view, self.mult, out=self._prod)
        np.copyto(self._rolling, self._prod[..., 0])
        if self._rolling.ndim == 2:
            for i, (p_v, out_sl) in enumerate(zip(self._p_views, self._out_slices), start=1):
                np.bitwise_xor(self._rolling, self._prod[..., i], out=self._rolling)
                np.remainder(self._rolling, p_v, out=out_sl)
        elif self._direct_mod:
            rolling_col = self._rolling[:, None]
            for i, (p_v, out_sl) in enumerate(zip(self._p_views, self._out_slices), start=1):
                np.bitwise_xor(self._rolling, self._prod[..., i], out=self._rolling)
                np.remainder(rolling_col, p_v, out=out_sl)
        else:
            n_layers = int(self.offsets.shape[0])
            for i, (p_v, out_sl) in enumerate(zip(self._p_views, self._out_slices), start=1):
                np.bitwise_xor(self._rolling, self._prod[..., i], out=self._rolling)
                out_sl[:] = (self._rolling[..., None] % p_v).reshape(n_layers, -1)
        np.add(self._out, self.offsets, out=self._out)
        return self._out.copy()


class _MxStageSlot:
    """Zero-copy host ttnn.Tensor buffer with pre-extracted 8-chip shard pointers for 18.80 MB MX transfers."""

    def __init__(self, ttnn: Any, torch: Any, shard_dim0: Any):
        self.h = ttnn.from_torch(
            torch.zeros((8, 540, 1088), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=shard_dim0,
        )
        hb = self.h.host_buffer()
        self.views = [torch.from_dlpack(hb.get_shard(ttnn.MeshCoordinate(0, c))).numpy() for c in range(8)]
        ptrs = []
        for v in self.views:
            assert v.nbytes == MX_SHARD_BYTES, v.nbytes
            ptr = int(v.ctypes.data)
            _madvise_hugepage(ptr, MX_SHARD_BYTES)
            ptrs.append(ptr)
        self.ptrs_arr = (ctypes.c_uint64 * 8)(*ptrs)


class _ReadyStageSlot:
    """Zero-copy host ttnn.Tensor buffer for 16 B READY writes across all 8 S cores."""

    def __init__(self, ttnn: Any, torch: Any, ready_mem: Any, shard_dim0: Any):
        self.h = ttnn.from_torch(
            torch.zeros((8, 1, 4), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ready_mem,
            mesh_mapper=shard_dim0,
        )
        hb = self.h.host_buffer()
        self.views = [
            torch.from_dlpack(hb.get_shard(ttnn.MeshCoordinate(0, c))).numpy().view(np.uint32).reshape(4)
            for c in range(8)
        ]
        self.ptrs_arr = (ctypes.c_uint64 * 8)(*(int(v.ctypes.data) for v in self.views))
        self._u64_views = [(ctypes.c_uint64 * 2).from_address(int(v.ctypes.data)) for v in self.views]

    def fill(self, w0: int, w1: int, w2: int, w3: int) -> None:
        lo = (w0 & 0xFFFFFFFF) | ((w1 & 0xFFFFFFFF) << 32)
        hi = (w2 & 0xFFFFFFFF) | ((w3 & 0xFFFFFFFF) << 32)
        for cv in self._u64_views:
            cv[0] = lo
            cv[1] = hi


class DMKPersistentRunner:
    """End-to-end persistent 40L + Head DMK runner on 8 Wormhole chips with live k15 PCIe paging."""

    RING_CAP = 64
    READY_RING_CAP = 512
    N_READY_SLOTS = 1024
    CQ_DEPTH = 128
    PAGER_WINDOW = 128

    def __init__(
        self,
        mesh: Any,
        *,
        owns_mesh: bool = False,
        store: DMKStore | None = None,
        max_seq: int = 8192,
        n_mx_slots: int = -1,
        mx_dir: str = "/dev/shm/mk41/mx",
        engram_dir: str = "/dev/shm/mk41/engram",
        engram_npz: str | None = None,
        populate_mx_ptes: bool = True,
        prewarm_experts: bool = True,
        deadman_cycles: int = 20_000_000_000,
        pf_scan: int | None = None,
        pf_max: int | None = None,
        pf_cancel: int | None = None,
        pf_max_batches: int | None = None,
        pf_inflight_cap: int | None = None,
        pf_margin_milli: int | None = None,
    ):
        import torch
        import ttnn

        self.torch = torch
        self.ttnn = ttnn
        self.mesh = mesh
        self.owns_mesh = bool(owns_mesh)
        self.prewarm_experts = bool(prewarm_experts)
        self.deadman_cycles = int(deadman_cycles)
        self.plan = dp.load_plan()
        self.timings: dict[str, float] = {}

        t_init0 = time.perf_counter()

        # 1. Resolve primary MMIO L-chip for D2HSocket + zero-hop BAR0 TokenRecord writes
        pcie_id = getattr(ttnn.device, "GetPCIeDeviceID", None) or ttnn._ttnn.device.GetPCIeDeviceID
        self.devs = [int(mesh.get_device_id(ttnn.MeshCoordinate(0, c))) for c in range(8)]
        self.mmios = [int(pcie_id(d)) for d in self.devs]
        io_col = int(self.plan.get("mesh", {}).get("io_chip_coord", 1))
        if self.devs[io_col] != self.mmios[io_col]:
            io_col = next(c for c in range(8) if self.devs[c] == self.mmios[c])
        self.io_chip = io_col
        self.dev_io = self.devs[io_col]

        # 2. Allocate L1 lockstep buffers BEFORE SubDeviceManager load: arena_t, 256 ready_ts, D2HSocket
        lp = self.plan["l1"]
        mk_crs = dp.make_mk_corerangeset(ttnn, self.plan)
        arena_rows = lp["arena_bytes"] // 1024
        arena_mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(mk_crs, [arena_rows, 256], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.arena_t = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 63 * arena_rows, 256]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, arena_mem
        )
        self.arena_addr = int(self.arena_t.buffer_address())

        s_xy = tuple(self.plan["landing"]["S"])
        io_xy = tuple(self.plan["landing"]["IO"])
        io_vc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*io_xy))
        self.io_noc_xy = (int(io_vc.x), int(io_vc.y))

        s_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*s_xy), ttnn.CoreCoord(*s_xy))])
        self.ready_mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(s_crs, [1, 4], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self._shard_dim0 = ttnn.ShardTensorToMesh(mesh, dim=0)
        self._ready_zero_host = ttnn.from_torch(
            torch.zeros((8, 1, 4), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=self.ready_mem,
            mesh_mapper=self._shard_dim0,
        )
        raw_ready = [ttnn.allocate_tensor_on_device(self._ready_zero_host.spec, mesh) for _ in range(self.N_READY_SLOTS)]
        self.ready_ts = sorted(raw_ready, key=lambda t: int(t.buffer_address()))
        self.ready_base = int(self.ready_ts[0].buffer_address())
        self.ready_stride = int(self.ready_ts[1].buffer_address()) - self.ready_base
        assert self.ready_stride in (16, 32, 64), f"Unexpected ready_stride={self.ready_stride}"
        for idx, rt in enumerate(self.ready_ts):
            assert int(rt.buffer_address()) == self.ready_base + idx * self.ready_stride

        self.d2h_sock = ttnn.D2HSocket(
            mesh,
            ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, self.io_chip), ttnn.CoreCoord(*io_xy)),
            512 * 128,
        )
        self.d2h_sock.set_page_size(128)
        self.d2h_cfg_addr = int(self.d2h_sock.get_config_buffer_address())

        # 3. Allocate or bind persistent 8-chip DRAM store
        self.owns_store = store is None
        if store is None:
            self.store = DMKStore(
                mesh,
                plan_path=dp.PLAN_PATH,
                max_seq=max_seq,
                n_mx_slots=n_mx_slots,
                load_head=True,
                load_embed=True,
            )
        else:
            self.store = store

        # 4. Bind C++ libk15_pager.so + mmap /dev/shm/mk41/mx (+ PTE pre-population) & probe zero-copy MX
        t_pg0 = time.perf_counter()
        self._plib = _get_pager_cdll()
        self._pager_ptr = self._plib.pager_new(int(self.store.n_mx_slots), 0x5EA71401, self.PAGER_WINDOW)
        assert self._pager_ptr, "pager_new failed"
        rc_mx = int(
            self._plib.pager_open_mx_store_fast(
                self._pager_ptr,
                _resolve_path(mx_dir).encode("utf-8"),
                1 if populate_mx_ptes else 0,
            )
        )
        assert rc_mx == 0, f"pager_open_mx_store_fast({mx_dir}) failed with rc={rc_mx}"
        self.timings["pager_open_s"] = round(time.perf_counter() - t_pg0, 3)

        self._zc_list: list[Any] = [None] * (40 * 384)
        self._zc_pager_ptr = int(self._pager_ptr)
        self._rdy_cursor = 0
        core_ops = getattr(getattr(getattr(ttnn, "_ttnn", None), "operations", None), "core", None)
        self._copy_h2d = getattr(core_ops, "copy_host_to_device_tensor", ttnn.copy_host_to_device_tensor)
        raw_pf_scan = int(os.environ.get("MK_DMK_PF_SCAN", "6")) if pf_scan is None else int(pf_scan)
        raw_pf_max = int(os.environ.get("MK_DMK_PF_MAX", "2")) if pf_max is None else int(pf_max)
        raw_pf_cancel = int(os.environ.get("MK_DMK_PF_CANCEL", "0")) if pf_cancel is None else int(pf_cancel)
        raw_pf_batches = (
            int(os.environ.get("MK_DMK_PF_INFLIGHT_BATCHES", "1")) if pf_max_batches is None else int(pf_max_batches)
        )
        raw_pf_cap = int(os.environ.get("MK_DMK_PF_INFLIGHT_CAP", "1")) if pf_inflight_cap is None else int(pf_inflight_cap)
        raw_pf_margin = (
            int(os.environ.get("MK_DMK_PF_MARGIN_MILLI", "15")) if pf_margin_milli is None else int(pf_margin_milli)
        )
        self.pf_scan = max(0, min(12, raw_pf_scan))
        self.pf_max = max(0, min(12, raw_pf_max))
        self.pf_cancel = 1 if raw_pf_cancel else 0
        self.pf_max_batches = max(1, raw_pf_batches)
        self.pf_inflight_cap = max(1, raw_pf_cap)
        self.pf_margin_milli = max(0, min(255, raw_pf_margin))
        self.urg_subbatch = max(1, min(8, int(os.environ.get("MK_DMK_URG_SUBBATCH", "1"))))
        self.zero_copy_mx = os.environ.get("MK_DMK_ZERO_COPY", "1") != "0"
        if self.zero_copy_mx:
            try:
                self.zero_copy_mx = self._probe_zero_copy()
            except Exception as e:  # noqa: BLE001
                print(f"[dmk] zero-copy MX probe failed ({e!r}); using staged ring", flush=True)
                self.zero_copy_mx = False
        self.timings["zero_copy_mx"] = int(self.zero_copy_mx)
        if self.zero_copy_mx and os.environ.get("MK_DMK_PREBUILD_ZC", "1") != "0":
            t_zc0 = time.perf_counter()
            for l_idx in range(40):
                for e_idx in range(384):
                    self._expert_host(l_idx, e_idx)
            self.timings["zc_prebuild_s"] = round(time.perf_counter() - t_zc0, 3)

        # 5. Pre-allocate READY staging ring (and staged MX fallback ring only when zero_copy_mx is False)
        t_ring0 = time.perf_counter()
        self._rdy_ring = [_ReadyStageSlot(ttnn, torch, self.ready_mem, self._shard_dim0) for _ in range(self.READY_RING_CAP)]
        if not self.zero_copy_mx:
            self._mx_ring = [_MxStageSlot(ttnn, torch, self._shard_dim0) for _ in range(self.RING_CAP)]
            self._mx_ptrs_flat = (ctypes.c_uint64 * (self.RING_CAP * 8))(
                *(int(p) for s in self._mx_ring for p in s.ptrs_arr)
            )
            self._rdy_ptrs_flat = (ctypes.c_uint64 * (self.RING_CAP * 8))(
                *(int(p) for s in self._rdy_ring[: self.RING_CAP] for p in s.ptrs_arr)
            )
        else:
            self._mx_ring = []
            self._mx_ptrs_flat = None
            self._rdy_ptrs_flat = None
        self._ring_cursor = 0
        self.timings["host_rings_s"] = round(time.perf_counter() - t_ring0, 3)

        # 6. Host Engram hasher & QD=96 parallel pread in libk15_pager.so (with EngramStore fallback)
        if engram_npz is None:
            engram_npz = os.path.join(OVERHANG_ROOT, "dsv41", "weights", "engram_hash.npz")
        self.engram_hasher = _FastEngramHasher(engram_npz)
        self._engram_dir = _resolve_path(engram_dir)
        self.engram_store: Any = None
        self._eg_pager_ready = self._init_engram_pager(self._engram_dir)
        if not self._eg_pager_ready:
            self.engram_store = EngramStore(self._engram_dir, layer_ids=(1, 14))
        self._eg_pager_ptr = int(self._pager_ptr)
        self.timings["engram_pread"] = int(self._eg_pager_ready)

        # 7. SubDeviceManager {MK} (63 Tensix) + {AUX} (1 Tensix at (7, 0))
        aux_xy = tuple(dp.role_cells(self.plan, 0, prod=True)["AUX"][0][:2])
        aux_cc = ttnn.CoreCoord(*aux_xy)
        mk_ranges = [
            ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y))
            for x in range(8)
            for y in range(8)
            if (x, y) != aux_xy
        ]
        self.sd_mgr = mesh.create_sub_device_manager(
            [ttnn.SubDevice([ttnn.CoreRangeSet(mk_ranges)]), ttnn.SubDevice([ttnn.CoreRangeSet([ttnn.CoreRange(aux_cc, aux_cc)])])],
            0,
        )
        self._sd_loaded = False
        self.mk_id = ttnn.SubDeviceId(0)
        self.aux_id = ttnn.SubDeviceId(1)

        # 8. Reusable TokenRecord & D2H buffers
        self._rec_buf = np.zeros(TOKEN_RECORD_BYTES, dtype=np.uint8)
        self._rec_eg_ptr = ctypes.c_void_p(int(self._rec_buf.ctypes.data) + 64)
        self._rids_48 = np.empty((2, 24), dtype=np.int64)
        self._rids_ptr = self._rids_48.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        self._rec_rope_f32 = self._rec_buf[12736:13760].view(np.float32)
        self._rec_rope_u32 = self._rec_buf[12736:13760].view(np.uint32)
        self._d2h_buf = torch.zeros(32, dtype=torch.int32)
        self._d2h_u32 = self._d2h_buf.numpy().view(np.uint32)
        self._d2h_ptr = self._d2h_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))

        self._mpd = None
        self._running = False
        self._mx_pool_uploaded = False
        self._slot_cur_expert: list[tuple[int, int]] = []
        self._warm_dir_blobs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._seq = 0
        self._in_flight: deque[tuple[Any, int]] = deque()
        self._slots_in_flight = 0
        self.total_misses_paged = 0
        self.total_demands_paged = 0
        self.total_prefetches_paged = 0
        self.total_stage_s = 0.0
        self.total_enqueue_s = 0.0
        self._bg_mtx = threading.Lock()
        self._tok_cv = threading.Condition(self._bg_mtx)
        self._cq_cv = threading.Condition(self._bg_mtx)
        self._pub_cv = threading.Condition(self._bg_mtx)
        self._bg_stop = False
        self._bg_threads_started = False
        self._active_d2h_tokens = 0
        self._cq_busy = False
        self._drain_req_gen = 0
        self._drain_done_gen = 0
        self._last_fed_rseq: int = -1
        self._tok_max_rseq: dict[int, int] = {}
        self._d2h_tok_seq = 0
        self._completed_pub_seq = 0
        self._retired_tok_seq = 0
        self._retire_want_seq = 0
        self._pub_queue: deque[tuple[str, Any, int]] = deque()
        self._bg_err: BaseException | None = None
        self._d2h_thread: threading.Thread | None = None
        self._cq_thread: threading.Thread | None = None
        self.timings["runner_init_s"] = round(time.perf_counter() - t_init0, 3)

    def _init_engram_pager(self, engram_dir: str) -> bool:
        """Bind L01 and L14 Engram files directly into libk15_pager.so for QD=96 parallel pread."""
        try:
            have_bins = all(
                os.path.isfile(os.path.join(engram_dir, f"L{lay:02d}_{k}.bin"))
                for lay in (1, 14)
                for k in ("weight", "scale")
            )
            if have_bins:
                for slot, lay in enumerate((1, 14)):
                    wp = _resolve_path(os.path.join(engram_dir, f"L{lay:02d}_weight.bin"))
                    sp = _resolve_path(os.path.join(engram_dir, f"L{lay:02d}_scale.bin"))
                    rc = int(self._plib.pager_open_engram_slot(self._pager_ptr, slot, wp.encode("utf-8"), 0, sp.encode("utf-8"), 0))
                    if rc != 0:
                        return False
                return True

            manifest_p = os.path.join(os.path.dirname(engram_dir.rstrip("/")), "manifest.json")
            nvme_marker_p = os.path.join(engram_dir, "NVME_MMAP_MANIFEST.json")
            meta_root: dict[str, Any] = {}
            if os.path.exists(manifest_p):
                with open(manifest_p, "r") as f:
                    meta_root = json.load(f)
            elif os.path.exists(nvme_marker_p):
                with open(nvme_marker_p, "r") as f:
                    meta_root = json.load(f)
            eg_items = meta_root.get("engram", [])
            if not eg_items:
                from holder import default_paths, inspect_engram_safetensors

                _, snap_src, _ = default_paths(tiny_f03=False)
                _, _, _, eg_items = inspect_engram_safetensors(snap_src)
            by_lk = {(int(it["layer"]), str(it["kind"])): it for it in eg_items}
            for slot, lay in enumerate((1, 14)):
                w_it = by_lk.get((lay, "weight"))
                s_it = by_lk.get((lay, "scale"))
                if w_it is None or s_it is None:
                    return False
                wp = _resolve_path(str(w_it["src_path"]))
                sp = _resolve_path(str(s_it["src_path"]))
                rc = int(
                    self._plib.pager_open_engram_slot(
                        self._pager_ptr,
                        slot,
                        wp.encode("utf-8"),
                        int(w_it["src_offset"]),
                        sp.encode("utf-8"),
                        int(s_it["src_offset"]),
                    )
                )
                if rc != 0:
                    return False
            return True
        except Exception as e:  # noqa: BLE001
            print(f"[dmk] _init_engram_pager fallback to EngramStore ({e!r})", flush=True)
            return False

    @classmethod
    def open_standalone(cls, **kwargs: Any) -> "DMKPersistentRunner":
        import ttnn

        plan = dp.load_plan()
        wl1 = int(plan["l1"]["worker_l1_size"])
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, ttnn.FabricReliabilityMode.RELAXED_INIT)
        mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 8), worker_l1_size=wl1, l1_small_size=0)
        try:
            return cls(mesh, owns_mesh=True, **kwargs)
        except Exception:
            ttnn.close_mesh_device(mesh)
            raise

    def _prepare_warm_pool(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Pre-stage route-frequency MX experts per layer into DRAM `mx_slot_ts` with stack-distance pool sizing."""
        n_slots = int(self.store.n_mx_slots)
        if not self.prewarm_experts or n_slots < 240:
            return None
        ttnn = self.ttnn

        c05_path = os.path.join(MK_DIR, "engine", "plan", "c05_paging_policy.json")
        prio_orders: list[list[int]] | None = None
        sd_hist: list[list[int]] | None = None
        if os.path.isfile(c05_path):
            with open(c05_path, "r") as f:
                c05 = json.load(f)
            prio_orders = c05.get("expert_priority_order")
            sd_hist = c05.get("stack_distance_hist")

        if sd_hist is not None and len(sd_hist) == 40 and n_slots >= 40 * 16:
            caps = [16] * 40
            rem = n_slots - sum(caps)
            import heapq

            heap: list[tuple[int, int]] = []
            for l_idx in range(40):
                if caps[l_idx] < 384:
                    heapq.heappush(heap, (-int(sd_hist[l_idx][caps[l_idx]]), l_idx))
            while rem > 0 and heap:
                _, l_idx = heapq.heappop(heap)
                caps[l_idx] += 1
                rem -= 1
                if caps[l_idx] < 384:
                    heapq.heappush(heap, (-int(sd_hist[l_idx][caps[l_idx]]), l_idx))
        else:
            per_l = n_slots // 40
            rem_l = n_slots % 40
            caps = [min(384, per_l + (1 if l_idx < rem_l else 0)) for l_idx in range(40)]

        slot_of = np.full((40, 384), 0xFFFF, dtype=np.uint16)
        dir_slots = np.zeros(n_slots * 8, dtype=np.uint8)
        dir_pools = np.zeros(80, dtype=np.uint16)
        assignments: list[tuple[int, int, int]] = []
        cur = 0
        for l_idx in range(40):
            cnt = int(caps[l_idx])
            if prio_orders is not None and len(prio_orders) == 40:
                order = prio_orders[l_idx][:cnt]
            else:
                order = np.argsort(-self.store.gate_bias_f32[l_idx], kind="stable")[:cnt]
            dir_pools[2 * l_idx] = cur
            dir_pools[2 * l_idx + 1] = cur + cnt - 1
            for i in range(cnt):
                s = cur + i
                e = int(order[i])
                slot_of[l_idx, e] = s
                prev_s = 0xFFFF if i == 0 else (s - 1)
                next_s = 0xFFFF if (i + 1 == cnt) else (s + 1)
                struct.pack_into("<BBHHH", dir_slots, s * 8, l_idx, 2, 1, prev_s, next_s)
                assignments.append((s, l_idx, e))
            cur += cnt

        t_w0 = time.perf_counter()
        if not self._mx_pool_uploaded or len(self._slot_cur_expert) != n_slots:
            self._slot_cur_expert = [(-1, -1)] * n_slots
            to_upload = assignments
        else:
            dirty = [
                (slot, l_idx, e_idx)
                for slot, l_idx, e_idx in assignments
                if self._slot_cur_expert[slot] != (int(l_idx), int(e_idx))
            ]
            to_upload = dirty
            self.timings["reseed_dirty_slots"] = len(dirty)

        cap = self.RING_CAP
        if to_upload:
            if self.zero_copy_mx:
                for b0 in range(0, len(to_upload), cap):
                    chunk = to_upload[b0 : b0 + cap]
                    for slot, l_idx, e_idx in chunk:
                        self._copy_h2d(self._expert_host(l_idx, e_idx), self.store.mx_slot_ts[slot])
                        self._slot_cur_expert[slot] = (int(l_idx), int(e_idx))
                    ttnn.synchronize_device(self.mesh)
            else:
                for b0 in range(0, len(to_upload), cap):
                    chunk = to_upload[b0 : b0 + cap]
                    for idx, (_, l_idx, e_idx) in enumerate(chunk):
                        rc = int(
                            self._plib.pager_stage_mx_shards(self._pager_ptr, l_idx, e_idx, self._mx_ring[idx].ptrs_arr)
                        )
                        assert rc == 0, f"prewarm pager_stage_mx_shards(L={l_idx}, E={e_idx}) rc={rc}"
                    for idx, (slot, l_idx, e_idx) in enumerate(chunk):
                        ttnn.copy_host_to_device_tensor(self._mx_ring[idx].h, self.store.mx_slot_ts[slot])
                        self._slot_cur_expert[slot] = (int(l_idx), int(e_idx))
                    ttnn.synchronize_device(self.mesh)
        self._mx_pool_uploaded = True
        self.timings["prewarm_mx_s"] = round(time.perf_counter() - t_w0, 3)

        self._warm_dir_blobs = (
            np.ascontiguousarray(slot_of).view(np.uint8).reshape(-1),
            dir_slots,
            np.ascontiguousarray(dir_pools).view(np.uint8).reshape(-1),
        )
        return self._warm_dir_blobs

    def _expert_host(self, layer: int, expert: int) -> Any:
        """Borrowed (zero-copy) [8, 540, 1088] uint32 host tensor over the pager mmap for expert (layer, expert)."""
        idx = int(layer) * 384 + int(expert)
        t = self._zc_list[idx]
        if t is None:
            ptr = self._plib.pager_mx_expert_ptr(self._pager_ptr, int(layer), int(expert))
            assert ptr, f"pager_mx_expert_ptr({layer}, {expert}) returned NULL"
            arr = np.ctypeslib.as_array((ctypes.c_uint32 * (8 * MX_SHARD_BYTES // 4)).from_address(int(ptr)))
            t = self.ttnn.from_torch(
                self.torch.from_numpy(arr.reshape(8, 540, 1088)),
                dtype=self.ttnn.uint32,
                layout=self.ttnn.ROW_MAJOR_LAYOUT,
                memory_config=self.ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=self._shard_dim0,
            )
            self._zc_list[idx] = t
        return t

    def _probe_zero_copy(self) -> bool:
        """Verify ttnn borrows the mmap (every shard pointer == mmap + c * shard_bytes); otherwise disable."""
        if getattr(self, "_zc_pager_ptr", 0) != int(self._pager_ptr):
            self._zc_list = [None] * (40 * 384)
            self._zc_pager_ptr = int(self._pager_ptr)
        ptr = int(self._plib.pager_mx_expert_ptr(self._pager_ptr, 0, 0))
        t = self._expert_host(0, 0)
        hb = t.host_buffer()
        ok = True
        for c in range(8):
            v = self.torch.from_dlpack(hb.get_shard(self.ttnn.MeshCoordinate(0, c)))
            if int(v.data_ptr()) != ptr + c * MX_SHARD_BYTES:
                ok = False
                break
        if not ok:
            self._zc_list = [None] * (40 * 384)
            print("[dmk] zero-copy MX unavailable (ttnn copied the shard); using staged ring", flush=True)
        return ok

    def _sync_pager_after_reopen(self) -> None:
        """Re-bind zero-copy MX views / fallback stage ring and Engram pread fds whenever `_pager_ptr` is recreated."""
        cur_ptr = int(self._pager_ptr)
        if getattr(self, "_zc_pager_ptr", 0) != cur_ptr:
            self._zc_list = [None] * (40 * 384)
            self._zc_pager_ptr = cur_ptr
            if os.environ.get("MK_DMK_ZERO_COPY", "1") != "0":
                try:
                    self.zero_copy_mx = self._probe_zero_copy()
                except Exception:  # noqa: BLE001
                    self.zero_copy_mx = False
            else:
                self.zero_copy_mx = False
        if self.zero_copy_mx and os.environ.get("MK_DMK_PREBUILD_ZC", "1") != "0":
            if self._zc_list[39 * 384 + 383] is None:
                for l_idx in range(40):
                    for e_idx in range(384):
                        self._expert_host(l_idx, e_idx)
        elif not self.zero_copy_mx and not self._mx_ring:
            self._mx_ring = [_MxStageSlot(self.ttnn, self.torch, self._shard_dim0) for _ in range(self.RING_CAP)]
            self._mx_ptrs_flat = (ctypes.c_uint64 * (self.RING_CAP * 8))(
                *(int(p) for s in self._mx_ring for p in s.ptrs_arr)
            )
            self._rdy_ptrs_flat = (ctypes.c_uint64 * (self.RING_CAP * 8))(
                *(int(p) for s in self._rdy_ring[: self.RING_CAP] for p in s.ptrs_arr)
            )
        if getattr(self, "_eg_pager_ptr", 0) != cur_ptr:
            self._eg_pager_ready = self._init_engram_pager(self._engram_dir)
            if not self._eg_pager_ready and self.engram_store is None:
                self.engram_store = EngramStore(self._engram_dir, layer_ids=(1, 14))
            self._eg_pager_ptr = cur_ptr

    def start(self) -> None:
        """Stage static L1 plans, zero READY slots, load {MK}+{AUX} sub-devices, and launch persistent 41-layer DMK."""
        if self._running:
            return
        self._stop_bg_threads(drain_cq=False)
        self._sync_pager_after_reopen()
        ttnn = self.ttnn
        if self._sd_loaded:
            self.mesh.reset_sub_device_stall_group()
            self.mesh.clear_loaded_sub_device_manager()
            self._sd_loaded = False

        self._plib.pager_reset(self._pager_ptr, 0x5EA71401)
        s_dir_blobs = self._prepare_warm_pool()

        for idx in range(self.N_READY_SLOTS):
            ttnn.copy_host_to_device_tensor(self._ready_zero_host, self.ready_ts[idx])
        dp.stage_prod_arena_tensor(
            ttnn,
            self.torch,
            self.mesh,
            self.plan,
            self.arena_t,
            self.store,
            layer_start=0,
            layer_count=41,
            io_chip=self.io_chip,
            s_dir_blobs=s_dir_blobs,
        )
        ttnn.synchronize_device(self.mesh)

        self._plib.pager_reset(self._pager_ptr, 0x5EA71401)
        if not self.zero_copy_mx:
            rc_ring = int(
                self._plib.pager_register_stage_ring(
                    self._pager_ptr,
                    self.RING_CAP,
                    self._mx_ptrs_flat,
                    self._rdy_ptrs_flat,
                )
            )
            assert rc_ring == 0, f"pager_register_stage_ring failed with rc={rc_ring}"
        if s_dir_blobs is not None:
            for slot in range(int(self.store.n_mx_slots)):
                self._plib.pager_seed_slot_gen(self._pager_ptr, slot, 1)
        self._in_flight.clear()
        self._slots_in_flight = 0
        self._seq = 0
        self._last_fed_rseq = -1
        self._tok_max_rseq.clear()
        self._d2h_tok_seq = 0
        self._completed_pub_seq = 0
        self._retired_tok_seq = 0
        self._retire_want_seq = 0

        # Refresh static metadata in TokenRecord.rope[192..198]
        self._rec_rope_u32[192] = int(self.store.dram_embed_base) & 0xFFFFFFFF
        self._rec_rope_u32[193] = int(self.store.mx_slot_stride) & 0xFFFFFFFF
        self._rec_rope_u32[194] = int(self.store.n_mx_slots) & 0xFFFFFFFF
        self._rec_rope_u32[195] = 0
        self._rec_rope_u32[196] = int(self.store.dram_logits_base) & 0xFFFFFFFF
        self._rec_rope_u32[197] = int(self.store.max_seq) & 0xFFFFFFFF
        self._rec_rope_u32[198] = self._encode_pf_cfg()

        if self._mpd is None:
            flags = dp.FLAG_HAS_FABRIC | dp.FLAG_HAS_SOCKET | dp.FLAG_PERSISTENT
            defines_extra = [
                ("DMK_READY_MASK", f"{self.N_READY_SLOTS - 1}u"),
                ("DMK_READY_STRIDE", f"{self.ready_stride}u"),
                ("DMK_PF_SCAN", f"{self.pf_scan}u"),
                ("DMK_PF_MAX", f"{self.pf_max}u"),
                ("DMK_PF_MARGIN_MILLI", f"{self.pf_margin_milli}u"),
            ]
            self._mpd, _ = dp.build_prod_mesh_program(
                ttnn,
                self.mesh,
                self.plan,
                self.arena_t,
                self.store,
                flags=flags,
                maxit=0,
                ready_addr=self.ready_base,
                d2h_addr=self.d2h_cfg_addr,
                deadman=self.deadman_cycles,
                io_chip=self.io_chip,
                defines_extra=defines_extra,
            )

        self.mesh.load_sub_device_manager(self.sd_mgr)
        self._sd_loaded = True
        self.mesh.set_sub_device_stall_group([self.aux_id])

        ttnn.generic_op([self.arena_t, self.arena_t], self._mpd)
        self._running = True
        self._start_bg_threads()

    def _has_pager_work(self) -> bool:
        p_ptr = self._pager_ptr
        if not p_ptr:
            return False
        if self.zero_copy_mx:
            return int(self._plib.pager_has_queued(p_ptr)) > 0
        return int(self._plib.pager_has_pending_ring(p_ptr)) > 0

    def _start_bg_threads(self) -> None:
        if self._bg_threads_started:
            return
        with self._bg_mtx:
            self._bg_stop = False
            self._active_d2h_tokens = 0
            self._cq_busy = False
            self._drain_req_gen = 0
            self._drain_done_gen = 0
            self._last_fed_rseq = -1
            self._tok_max_rseq.clear()
            self._d2h_tok_seq = 0
            self._completed_pub_seq = 0
            self._retired_tok_seq = 0
            self._retire_want_seq = 0
            self._pub_queue.clear()
            self._bg_err = None
            self._bg_threads_started = True
        self._d2h_thread = threading.Thread(target=self._d2h_reader_loop, name="dmk-d2h", daemon=True)
        self._cq_thread = threading.Thread(target=self._cq_writer_loop, name="dmk-cq", daemon=True)
        self._d2h_thread.start()
        self._cq_thread.start()

    def _advance_retired_locked(self) -> None:
        p_ptr = self._pager_ptr
        if p_ptr:
            min_c = ctypes.c_uint32(0)
            has_act = int(self._plib.pager_min_active_req_seq(p_ptr, ctypes.byref(min_c)))
            min_act = int(min_c.value)
        else:
            has_act = 0
            min_act = 0
        advanced = False
        while self._retired_tok_seq < self._completed_pub_seq:
            nxt = self._retired_tok_seq + 1
            want_rseq = self._tok_max_rseq.get(nxt, -1)
            if want_rseq < 0 or has_act == 0 or min_act > want_rseq:
                self._retired_tok_seq = nxt
                self._tok_max_rseq.pop(nxt, None)
                advanced = True
            else:
                break
        if advanced:
            self._pub_cv.notify_all()

    def _wait_tok_retired(self, target_seq: int) -> None:
        if target_seq <= 0:
            return
        with self._bg_mtx:
            if self._bg_err is not None:
                raise self._bg_err
            if not self._bg_threads_started or self._bg_stop:
                return
            self._advance_retired_locked()
            if self._retired_tok_seq >= target_seq:
                return
            if self._retire_want_seq < target_seq:
                self._retire_want_seq = target_seq
            self._cq_cv.notify()
            while self._retired_tok_seq < target_seq and not self._bg_stop and self._bg_err is None:
                self._pub_cv.wait()
            if self._bg_err is not None:
                raise self._bg_err

    def _wait_aux_idle_for_next_token(self) -> None:
        with self._bg_mtx:
            if self._bg_err is not None:
                raise self._bg_err
            if not self._bg_threads_started or self._bg_stop:
                return
            if self._active_d2h_tokens == 0 and not self._cq_busy and not self._in_flight and not self._has_pager_work():
                self._drain_done_gen = self._drain_req_gen
                return
            if self._drain_done_gen >= self._drain_req_gen and not self._cq_busy and not self._in_flight and not self._has_pager_work():
                return
            if self._drain_done_gen >= self._drain_req_gen:
                self._drain_req_gen += 1
            target = self._drain_req_gen
            self._cq_cv.notify()
            while self._drain_done_gen < target and not self._bg_stop and self._bg_err is None:
                self._pub_cv.wait()
            if self._bg_err is not None:
                raise self._bg_err

    def _stop_bg_threads(self, drain_cq: bool = True) -> None:
        if not self._bg_threads_started:
            if drain_cq and not getattr(self, "_deadman_tripped", False):
                self._drain_cq(0)
                self.ttnn.synchronize_device(self.mesh, sub_device_ids=[self.aux_id])
            return
        if drain_cq and not getattr(self, "_deadman_tripped", False):
            try:
                self._wait_aux_idle_for_next_token()
            except Exception:
                pass
        with self._bg_mtx:
            self._bg_stop = True
            self._tok_cv.notify_all()
            self._cq_cv.notify_all()
            self._pub_cv.notify_all()
        if self._d2h_thread is not None:
            self._d2h_thread.join(timeout=2.0)
            self._d2h_thread = None
        if self._cq_thread is not None:
            self._cq_thread.join(timeout=2.0)
            self._cq_thread = None
        self._bg_threads_started = False
        if drain_cq and not getattr(self, "_deadman_tripped", False):
            self._drain_cq(0)
            self.ttnn.synchronize_device(self.mesh, sub_device_ids=[self.aux_id])

    def _d2h_reader_loop(self) -> None:
        d2h_sock = self.d2h_sock
        d2h_buf = self._d2h_buf
        d2h_u32 = self._d2h_u32
        d2h_ptr = self._d2h_ptr
        plib = self._plib
        p_ptr = self._pager_ptr
        try:
            while True:
                with self._bg_mtx:
                    while not self._bg_stop and self._active_d2h_tokens <= 0:
                        self._tok_cv.wait()
                    if self._bg_stop:
                        return
                    self._d2h_tok_seq += 1
                    cur_tok_seq = self._d2h_tok_seq
                tok_req_pages = 0
                while True:
                    d2h_sock.read_tensor(d2h_buf)
                    w0 = int(d2h_u32[0])
                    if w0 in (MAGIC_REQUEST_V1, MAGIC_REQUEST_RAW):
                        rseq = int(d2h_u32[1])
                        rc = int(plib.pager_feed_record(p_ptr, d2h_ptr))
                        if rc != 0:
                            with self._bg_mtx:
                                self._bg_err = RuntimeError(f"pager_feed_record failed with rc={rc}")
                                self._bg_stop = True
                                self._pub_cv.notify_all()
                                self._cq_cv.notify_all()
                            return
                        tok_req_pages += 1
                        with self._bg_mtx:
                            if rseq > self._last_fed_rseq:
                                self._last_fed_rseq = rseq
                            self._advance_retired_locked()
                            self._cq_cv.notify()
                    elif w0 == MAGIC_PUBLISH:
                        raw_pub = bytes(d2h_u32[:17].tobytes())
                        with self._bg_mtx:
                            self._active_d2h_tokens -= 1
                            self._tok_max_rseq[cur_tok_seq] = self._last_fed_rseq
                            self._completed_pub_seq = cur_tok_seq
                            self._advance_retired_locked()
                            if (
                                self._drain_req_gen > self._drain_done_gen
                                and self._active_d2h_tokens == 0
                                and not self._in_flight
                                and not self._has_pager_work()
                            ):
                                self._drain_done_gen = self._drain_req_gen
                            if self._in_flight or self._has_pager_work() or self._drain_req_gen > self._drain_done_gen:
                                self._cq_cv.notify()
                            self._pub_queue.append(("PUB", raw_pub, tok_req_pages))
                            self._pub_cv.notify_all()
                        break
                    elif w0 == 0xDEAD00B0:
                        dead_info = (int(d2h_u32[1]), int(d2h_u32[2]), int(d2h_u32[3]))
                        with self._bg_mtx:
                            self._active_d2h_tokens = 0
                            self._bg_stop = True
                            self._pub_queue.append(("DEAD", dead_info, tok_req_pages))
                            self._pub_cv.notify_all()
                            self._cq_cv.notify_all()
                        return
                    else:
                        with self._bg_mtx:
                            self._active_d2h_tokens = 0
                            self._bg_err = RuntimeError(f"Unexpected D2H page magic 0x{w0:08X}")
                            self._bg_stop = True
                            self._pub_cv.notify_all()
                            self._cq_cv.notify_all()
                        return
        except BaseException as exc:  # noqa: BLE001
            with self._bg_mtx:
                if self._bg_err is None:
                    self._bg_err = exc
                self._bg_stop = True
                self._pub_cv.notify_all()
                self._cq_cv.notify_all()

    def _encode_pf_cfg(self) -> int:
        return (
            0x80000000
            | (1 << 28)
            | ((int(self.pf_margin_milli) & 0xFF) << 20)
            | ((int(self.pf_cancel) & 1) << 16)
            | ((int(self.pf_scan) & 0xFF) << 8)
            | (int(self.pf_max) & 0xFF)
        )

    def set_pf_config(
        self,
        pf_scan: int,
        pf_max: int,
        pf_cancel: int = 0,
        pf_max_batches: int = 1,
        pf_inflight_cap: int = 1,
        urg_subbatch: int | None = None,
        pf_margin_milli: int | None = None,
    ) -> None:
        self.pf_scan = max(0, min(12, int(pf_scan)))
        self.pf_max = max(0, min(12, int(pf_max)))
        self.pf_cancel = 1 if int(pf_cancel) else 0
        self.pf_max_batches = max(1, int(pf_max_batches))
        self.pf_inflight_cap = max(1, int(pf_inflight_cap))
        if urg_subbatch is not None:
            self.urg_subbatch = max(1, min(8, int(urg_subbatch)))
        if pf_margin_milli is not None:
            self.pf_margin_milli = max(0, min(255, int(pf_margin_milli)))
        self._rec_rope_u32[198] = self._encode_pf_cfg()

    def _cq_writer_loop(self) -> None:
        plib = self._plib
        p_ptr = self._pager_ptr
        job = _PagerJobC()
        rdy_ring_mask = self.READY_RING_CAP - 1
        try:
            while True:
                pf_max_batches = self.pf_max_batches
                pf_inflight_cap = self.pf_inflight_cap
                urg_subbatch = self.urg_subbatch
                with self._bg_mtx:
                    self._cq_busy = False
                    if (
                        self._drain_req_gen > self._drain_done_gen
                        and self._active_d2h_tokens == 0
                        and not self._in_flight
                        and not self._has_pager_work()
                    ):
                        self._drain_done_gen = self._drain_req_gen
                        self._pub_cv.notify_all()
                    while (
                        not self._bg_stop
                        and not self._has_pager_work()
                        and (self._drain_req_gen <= self._drain_done_gen or self._active_d2h_tokens > 0)
                        and not (
                            bool(self._in_flight)
                            and (
                                self._retire_want_seq > self._retired_tok_seq
                                or self._retired_tok_seq < self._completed_pub_seq
                            )
                        )
                    ):
                        self._cq_cv.wait()
                    if self._bg_stop:
                        return
                    self._cq_busy = True
                    want_drain_gen = (
                        self._drain_req_gen
                        if (self._drain_req_gen > self._drain_done_gen and self._active_d2h_tokens == 0)
                        else 0
                    )
                    want_retire = bool(self._in_flight) and (self._retire_want_seq > self._retired_tok_seq)
                    need_bg_retire = want_retire or (
                        bool(self._in_flight) and (self._retired_tok_seq < self._completed_pub_seq)
                    )

                if self.zero_copy_mx:
                    n_urg = int(plib.pager_urgent_queued(p_ptr))
                    if n_urg > 0:
                        if len(self._in_flight) >= self.CQ_DEPTH or self._slots_in_flight >= self.READY_RING_CAP - 16:
                            self._drain_cq(max_in_flight=self.CQ_DEPTH // 2, max_slots_in_flight=self.READY_RING_CAP // 2)
                        batch: list[tuple[int, int, int, Any, bool]] = []
                        for _ in range(min(urg_subbatch, n_urg)):
                            if not plib.pager_pop_job(p_ptr, ctypes.byref(job)):
                                break
                            is_dem = (int(job.kind) == 1) or (int(job.promoted) != 0)
                            rdy_st = self._rdy_ring[self._rdy_cursor & rdy_ring_mask]
                            self._rdy_cursor += 1
                            rdy_st.fill(int(job.rdy_w0), int(job.rdy_w1), int(job.rdy_w2), int(job.rdy_w3))
                            batch.append((int(job.slot), int(job.layer), int(job.expert), rdy_st, is_dem))
                        if batch:
                            self._issue_zc_batch(batch)
                            continue
                        if self._in_flight and int(plib.pager_urgent_queued(p_ptr)) > 0:
                            self._drain_cq(max_in_flight=self.CQ_DEPTH // 2, max_slots_in_flight=self.PAGER_WINDOW // 2)
                            continue
                    if want_retire:
                        self._drain_cq(max_in_flight=max(0, len(self._in_flight) - 1))
                        continue
                    elif int(plib.pager_has_queued(p_ptr)) > 0:
                        if (
                            len(self._in_flight) >= pf_max_batches
                            or self._slots_in_flight >= pf_inflight_cap
                            or len(self._in_flight) >= self.CQ_DEPTH
                        ):
                            self._drain_cq(
                                max_in_flight=max(0, min(len(self._in_flight) - 1, pf_max_batches - 1, self.CQ_DEPTH - 1)),
                                max_slots_in_flight=pf_inflight_cap - 1,
                            )
                            continue
                        if int(plib.pager_urgent_queued(p_ptr)) == 0 and plib.pager_pop_job(p_ptr, ctypes.byref(job)):
                            is_dem = (int(job.kind) == 1) or (int(job.promoted) != 0)
                            rdy_st = self._rdy_ring[self._rdy_cursor & rdy_ring_mask]
                            self._rdy_cursor += 1
                            rdy_st.fill(int(job.rdy_w0), int(job.rdy_w1), int(job.rdy_w2), int(job.rdy_w3))
                            self._issue_zc_batch([(int(job.slot), int(job.layer), int(job.expert), rdy_st, is_dem)])
                            continue
                        if self._in_flight and int(plib.pager_has_queued(p_ptr)) > 0:
                            self._drain_cq(
                                max_in_flight=max(0, len(self._in_flight) - 1),
                                max_slots_in_flight=pf_inflight_cap - 1,
                            )
                            continue
                else:
                    if int(plib.pager_has_pending_ring(p_ptr)) > 0:
                        self._service_queued_jobs_ring()
                        continue

                if want_drain_gen > 0 and not self._has_pager_work():
                    self._drain_cq(0)
                    self.ttnn.synchronize_device(self.mesh, sub_device_ids=[self.aux_id])
                    with self._bg_mtx:
                        if self._drain_done_gen < want_drain_gen:
                            self._drain_done_gen = want_drain_gen
                        self._pub_cv.notify_all()
                elif need_bg_retire and not self._has_pager_work():
                    self._drain_cq(max_in_flight=max(0, len(self._in_flight) - 1))
        except BaseException as exc:  # noqa: BLE001
            with self._bg_mtx:
                self._cq_busy = False
                if self._bg_err is None:
                    self._bg_err = exc
                self._bg_stop = True
                self._pub_cv.notify_all()
                self._tok_cv.notify_all()

    def _drain_cq(self, max_in_flight: int = 0, max_slots_in_flight: int = 1 << 30) -> None:
        if not self._in_flight or (
            len(self._in_flight) <= max_in_flight and self._slots_in_flight <= max_slots_in_flight
        ):
            return
        ttnn = self.ttnn
        dummy = _PagerJobC()
        last_ev = None
        total_retired = 0
        while self._in_flight and (
            len(self._in_flight) > max_in_flight or self._slots_in_flight - total_retired > max_slots_in_flight
        ):
            last_ev, batch_n = self._in_flight.popleft()
            total_retired += batch_n
        if last_ev is not None:
            ttnn.event_synchronize(last_ev)
        n_retired = 0
        for _ in range(total_retired):
            if self._plib.pager_retire_oldest(self._pager_ptr, ctypes.byref(dummy)):
                n_retired += 1
        self._slots_in_flight -= total_retired
        if n_retired > 0:
            with self._bg_mtx:
                self._advance_retired_locked()

    def _issue_zc_batch(self, batch: list[tuple[int, int, int, Any, bool]]) -> int:
        ttnn = self.ttnn
        copy_h2d = self._copy_h2d
        rdy_mask = self.N_READY_SLOTS - 1
        t_e0 = time.perf_counter()
        n_dem = 0
        for b_slot, b_lay, b_exp, _, is_dem in batch:
            copy_h2d(self._expert_host(b_lay, b_exp), self.store.mx_slot_ts[b_slot])
            if 0 <= int(b_slot) < len(self._slot_cur_expert):
                self._slot_cur_expert[int(b_slot)] = (int(b_lay), int(b_exp))
            if is_dem:
                n_dem += 1
        ev_done = ttnn.record_event(self.mesh, sub_device_ids=[self.aux_id])
        for b_slot, _, _, b_rdy, _ in batch:
            copy_h2d(b_rdy.h, self.ready_ts[b_slot & rdy_mask])
        k_n = len(batch)
        self._in_flight.append((ev_done, k_n))
        self._slots_in_flight += k_n
        self.total_enqueue_s += time.perf_counter() - t_e0
        self.total_misses_paged += k_n
        self.total_demands_paged += n_dem
        self.total_prefetches_paged += k_n - n_dem
        return k_n

    def _service_queued_jobs_ring(self) -> int:
        ttnn = self.ttnn
        job = _PagerJobC()
        ridx_c = ctypes.c_uint32(0)
        issued_total = 0
        rdy_mask = self.N_READY_SLOTS - 1
        while self._plib.pager_has_pending_ring(self._pager_ptr) > 0:
            if len(self._in_flight) >= self.CQ_DEPTH or self._slots_in_flight >= self.RING_CAP - 2:
                self._drain_cq(
                    max_in_flight=self.CQ_DEPTH // 2,
                    max_slots_in_flight=self.RING_CAP - 8,
                )
            t_s0 = time.perf_counter()
            if not self._plib.pager_pop_staged_job(self._pager_ptr, ctypes.byref(job), ctypes.byref(ridx_c)):
                break
            self.total_stage_s += time.perf_counter() - t_s0

            ridx = int(ridx_c.value)
            mx_st = self._mx_ring[ridx]
            rdy_st = self._rdy_ring[ridx]

            t_e0 = time.perf_counter()
            slot = int(job.slot)
            is_dem = (int(job.kind) == 1) or (int(job.promoted) != 0)
            ttnn.copy_host_to_device_tensor(mx_st.h, self.store.mx_slot_ts[slot])
            if 0 <= slot < len(self._slot_cur_expert):
                self._slot_cur_expert[slot] = (int(job.layer), int(job.expert))
            ev_done = ttnn.record_event(self.mesh, sub_device_ids=[self.aux_id])
            ttnn.copy_host_to_device_tensor(rdy_st.h, self.ready_ts[slot & rdy_mask])
            self._in_flight.append((ev_done, 1))
            self._slots_in_flight += 1
            self.total_enqueue_s += time.perf_counter() - t_e0
            self.total_misses_paged += 1
            if is_dem:
                self.total_demands_paged += 1
            else:
                self.total_prefetches_paged += 1
            issued_total += 1
        return issued_total

    def _write_token_record_and_ring_doorbell(self, seq: int) -> None:
        ttnn = self.ttnn
        io_x, io_y = self.io_noc_xy
        rec_addr = self.arena_addr + OFF_IO_REC_RING + (seq & 1) * TOKEN_RECORD_BYTES
        db_addr = self.arena_addr + OFF_IO_DOORBELLS
        ttnn.cluster.write_to_core(self.dev_io, io_x, io_y, rec_addr, self._rec_buf.tobytes())
        # Non-posted PCIe readback fence behind the posted 13.76 KB write so rec_ring lands before doorbells[0]
        _ = ttnn.cluster.read_from_core(self.dev_io, io_x, io_y, rec_addr + TOKEN_RECORD_BYTES - 4, 4)
        ttnn.cluster.write_to_core(self.dev_io, io_x, io_y, db_addr, struct.pack("<I", seq))

    def step_launch(
        self,
        tok_id: int,
        pos: int,
        *,
        is_image: bool = False,
        skip_head: bool = False,
        want_logits: bool = False,
    ) -> tuple[float, float, int, int, int, int, int, bool, bool]:
        """Prepare inputs, wait for the 2-token retirement window, and dispatch one DMK step."""
        if not self._running:
            self.start()

        t0 = time.perf_counter()
        pos = int(pos)
        tok_id = int(tok_id)
        assert 0 <= pos < self.store.max_seq, (pos, self.store.max_seq)

        self._seq += 1
        seq = self._seq
        flags = 0
        if is_image:
            flags |= TOK_FLAG_IMAGE
        if skip_head:
            flags |= TOK_FLAG_SKIP_HEAD
        if want_logits:
            flags |= TOK_FLAG_DUMP_LOGITS

        # 1. Host Engram N-gram hash + 48-row raw E4M3/E8M0 gather (device dequantizes!)
        if not is_image:
            rids = self.engram_hasher.hash_one(tok_id, pos, is_valid=True)
            if self._eg_pager_ready:
                self._rids_48[:] = rids
                rc_eg = int(self._plib.pager_fetch_engram_both_48(self._pager_ptr, self._rids_ptr, self._rec_eg_ptr))
                assert rc_eg == 0, f"pager_fetch_engram_both_48 failed with rc={rc_eg}"
            else:
                rows_l1 = self.engram_store.gather_rows(1, rids[0])
                rows_l14 = self.engram_store.gather_rows(14, rids[1])
                self._rec_buf[64 : 64 + 6336] = rows_l1.reshape(-1)
                self._rec_buf[64 + 6336 : 12736] = rows_l14.reshape(-1)
        else:
            self.engram_hasher.hash_one(-1, pos, is_valid=False)
            self._rec_buf[64:12736] = 0

        # 2. RoPE angles @ pos + TokenRecordHeader
        self.store.ensure_rope(pos + 1)
        self._rec_rope_f32[:192] = self.store.rope_table_f32[pos, :192]
        self._rec_rope_u32[198] = self._encode_pf_cfg()
        hdr_bytes = struct.pack(
            "<5If2I2H3I4I",
            MAGIC_TOKEN_RECORD,
            seq,
            1,  # Mode::DECODE
            pos,
            tok_id & 0xFFFFFFFF,
            0.0,
            0,
            0,
            0 if is_image else 48,
            1,
            flags,
            0,
            0,
            0,
            0,
            0,
            0,
        )
        self._rec_buf[:64] = np.frombuffer(hdr_bytes, dtype=np.uint8)
        t_prep = time.perf_counter()

        # 3. Ensure 2-token-prior H2D prefetches are retired (lockstep epoch promotion), arm D2H reader, and ring doorbell
        self._wait_tok_retired(seq - 2)
        misses0 = self.total_misses_paged
        dem0 = self.total_demands_paged
        pf0 = self.total_prefetches_paged
        with self._bg_mtx:
            if self._bg_err is not None:
                raise self._bg_err
            self._active_d2h_tokens += 1
            self._tok_cv.notify()
        self._write_token_record_and_ring_doorbell(seq)
        return (t0, t_prep, seq, pos, misses0, dem0, pf0, bool(skip_head), bool(want_logits))

    def step_await(
        self,
        pending: tuple[float, float, int, int, int, int, int, bool, bool],
    ) -> tuple[int, float, np.ndarray | None, dict[str, Any]]:
        """Await device completion for a launched DMK decode step and return results."""
        t0, t_prep, seq, pos, misses0, dem0, pf0, skip_head, want_logits = pending

        # 4. Background D2H reader + {AUX} CQ writer service Request pages concurrently until Publish arrives
        with self._bg_mtx:
            while not self._pub_queue and self._bg_err is None:
                self._pub_cv.wait()
            if self._bg_err is not None and not self._pub_queue:
                raise self._bg_err
            ev_kind, ev_payload, step_req_pages = self._pub_queue.popleft()

        if ev_kind == "PUB":
            raw_pub = ev_payload
            (
                pub_magic,
                pub_seq,
                pred_tok,
                pub_pos,
                top_logit,
                pub_mode,
                t_lo,
                t_hi,
                n_req,
                c_embed,
                c_attn,
                c_wo_ab,
                c_router,
                c_poll,
                c_mx_w13,
                c_mx_w2,
                c_head,
            ) = struct.unpack("<4If12I", raw_pub[:68])
            assert pub_seq == seq, f"Publish seq mismatch: got {pub_seq}, expected {seq}"
            dev_cycles = (int(t_hi) << 32) | int(t_lo)
            phase_cyc = {
                "embed": int(c_embed),
                "attn": int(c_attn),
                "wo_ab": int(c_wo_ab),
                "router": int(c_router),
                "poll_ready": int(c_poll),
                "mx_w13": int(c_mx_w13),
                "mx_w2_ar": int(c_mx_w2),
                "head": int(c_head),
            }
        elif ev_kind == "DEAD":
            d_w1, d_w2, d_w3 = ev_payload
            self._running = False
            self._arm_deadman_recovery()
            self._stop_bg_threads(drain_cq=False)
            step_misses_err = self.total_misses_paged - misses0
            _, _, bad = dp.check_prod_completion(self.ttnn, self.mesh, self.plan, self.arena_addr)
            from collections import Counter

            by_role = dict(Counter(b["role"] for b in bad))
            samples_by_role: dict[str, dict[str, Any]] = {}
            for b in bad:
                k = f"{b['role']}:{b['diag'][0]}:{b['deadman']}"
                if k not in samples_by_role and len(samples_by_role) < 32:
                    samples_by_role[k] = b
            no_dm = [b for b in bad if int(b.get("deadman", 0)) == 0][:12]
            try:
                import json as _json

                dump_dir = os.path.abspath(
                    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "harness", "logs", "dev")
                )
                os.makedirs(dump_dir, exist_ok=True)
                dump_path = os.path.join(dump_dir, f"dmk_deadman_{time.strftime('%Y%m%d-%H%M%S')}_seq{seq}.json")
                with open(dump_path, "w") as _f:
                    _json.dump({"seq": seq, "pos": pos, "io": [d_w1, d_w2, d_w3], "bad": bad}, _f)
                print(f"[dmk-deadman] full forensic dump -> {dump_path}", flush=True)
                for b in bad:
                    if b["role"] in ("R", "C", "Q", "M") or (b["role"] == "S"):
                        print(
                            f"[dmk-forensic] chip={b['chip']} {b['cell']} diag={b['diag'][:4]} "
                            f"cnt32_63={b.get('cnt32_63')} wr={b.get('cmd_wr', '')} rd={b.get('cmd_rd', '')}",
                            flush=True,
                        )
            except Exception as _e:  # noqa: BLE001
                print(f"[dmk-deadman] forensic dump failed: {_e}", flush=True)
            msg = (
                f"DMK deadman at seq={seq}, pos={pos}, req_pages={step_req_pages}, misses={step_misses_err}: "
                f"IO(tok_it={d_w1}, c_done={d_w2}, aux0={d_w3}), "
                f"by_role={by_role}, no_dm={no_dm}, samples={list(samples_by_role.values())[:8]}"
            )
            print(f"[dmk-deadman] {msg}", flush=True)
            raise RuntimeError(msg)
        else:
            raise RuntimeError(f"Unexpected D2H event {ev_kind!r} at seq={seq}, pos={pos}")

        logits_f32 = None
        if want_logits and not skip_head:
            self._wait_aux_idle_for_next_token()
            logits_f32 = self.store.read_logits_f32()

        step_misses = self.total_misses_paged - misses0
        step_demands = self.total_demands_paged - dem0
        step_prefetches = self.total_prefetches_paged - pf0
        t_end = time.perf_counter()
        info = {
            "seq": seq,
            "pos": pos,
            "req_pages": step_req_pages,
            "n_req_dev": int(n_req),
            "misses_paged": step_misses,
            "demands_paged": step_demands,
            "prefetches_paged": step_prefetches,
            "dev_cycles": dev_cycles,
            "phase_cyc": phase_cyc,
            "host_prep_ms": round((t_prep - t0) * 1000.0, 3),
            "wall_ms": round((t_end - t0) * 1000.0, 3),
        }
        return int(pred_tok), float(top_logit), logits_f32, info

    def step(
        self,
        tok_id: int,
        pos: int,
        *,
        is_image: bool = False,
        skip_head: bool = False,
        want_logits: bool = False,
    ) -> tuple[int, float, np.ndarray | None, dict[str, Any]]:
        """Execute one 40-layer (+ Head) decode step at `pos` on the persistent on-card DMK."""
        return self.step_await(
            self.step_launch(
                tok_id,
                pos,
                is_image=is_image,
                skip_head=skip_head,
                want_logits=want_logits,
            )
        )

    def ensure_kv(self, required_seq: int, preserve_seq_len: int = 0, max_ctx: int = 1048576) -> bool:
        """Elastically expand on-device KV arena (and host RoPE table) up to `max_ctx` (1M) preserving live prefix."""
        req = int(required_seq)
        if req > int(max_ctx):
            raise ValueError(f"Requested sequence length {req} exceeds max_ctx={max_ctx} (truncation is disabled)")
        self.store.ensure_rope(req)
        if req <= int(self.store.max_seq):
            return False
        was_running = bool(self._running)
        if self._running:
            self.stop(verify_completion=False)
        self._zc_list = [None] * (40 * 384)
        self._zc_pager_ptr = 0
        self._eg_pager_ptr = 0
        from mk.engine.longctx.prefix_kv import ensure_dmk_kv_capacity

        ensure_dmk_kv_capacity(self, req, preserve_seq_len=int(preserve_seq_len), max_native_ctx=int(max_ctx))
        self._sync_pager_after_reopen()
        if was_running and not self._running:
            self.start()
        return True

    def prefill_walk(
        self,
        prompt_ids: Sequence[int] | np.ndarray,
        *,
        start_pos: int = 0,
        want_logits: bool = False,
    ) -> tuple[int, float, np.ndarray | None, list[dict[str, Any]]]:
        """Pure-DMK token-by-token prompt walk (skips L40 head on tokens 0..P-2, evaluates Head on P-1)."""
        ids = [int(t) for t in prompt_ids]
        assert len(ids) >= 1
        end_seq = int(start_pos) + len(ids)
        if end_seq > int(self.store.max_seq):
            self.ensure_kv(end_seq, preserve_seq_len=int(start_pos))
        infos: list[dict[str, Any]] = []
        pred_tok, top_logit, logits = 0, 0.0, None
        for idx, tid in enumerate(ids):
            is_last = idx == len(ids) - 1
            pred_tok, top_logit, logits, inf = self.step(
                tid,
                int(start_pos) + idx,
                skip_head=(not is_last),
                want_logits=(want_logits and is_last),
            )
            infos.append(inf)
        return pred_tok, top_logit, logits, infos

    def handoff_from_dsv41(
        self,
        dsv_model: Any,
        prompt_ids: Sequence[int] | np.ndarray,
        *,
        start_pos: int = 0,
        token_mask: Sequence[bool] | np.ndarray | None = None,
    ) -> None:
        """Sync prefilled KV state from dsv41 Model into DMKStore and seed Engram lookback history."""
        was_running = self._running
        if was_running:
            self._wait_aux_idle_for_next_token()
        ids = np.asarray(prompt_ids, dtype=np.int64).reshape(-1)
        seq_len = int(start_pos) + int(ids.size)
        self.engram_hasher.seed_prompt(ids, start_pos=start_pos, token_mask=token_mask)
        if self._sd_loaded:
            self.mesh.reset_sub_device_stall_group()
        try:
            self.store.sync_kv_from_dsv41(dsv_model, seq_len=seq_len)
        finally:
            if self._sd_loaded:
                self.mesh.set_sub_device_stall_group([self.aux_id])

    def pager_stats(self) -> dict[str, int]:
        st = _PagerStatsC()
        self._plib.pager_get_stats(self._pager_ptr, ctypes.byref(st))
        return {f[0]: int(getattr(st, f[0])) for f in _PagerStatsC._fields_}

    def stop(self, verify_completion: bool = True) -> dict[str, Any]:
        """Send TOK_FLAG_STOP sentinel, synchronize device, and verify all 504 cores exited cleanly."""
        if not self._running:
            self._stop_bg_threads(drain_cq=False)
            return {"ok": 1, "already_stopped": 1}
        ttnn = self.ttnn
        self._stop_bg_threads(drain_cq=True)

        self._seq += 1
        seq = self._seq
        self._rec_buf[:] = 0
        self._rec_rope_u32[192] = int(self.store.dram_embed_base) & 0xFFFFFFFF
        self._rec_rope_u32[193] = int(self.store.mx_slot_stride) & 0xFFFFFFFF
        self._rec_rope_u32[194] = int(self.store.n_mx_slots) & 0xFFFFFFFF
        self._rec_rope_u32[196] = int(self.store.dram_logits_base) & 0xFFFFFFFF
        self._rec_rope_u32[197] = int(self.store.max_seq) & 0xFFFFFFFF
        hdr_bytes = struct.pack(
            "<5If2I2H3I4I",
            MAGIC_TOKEN_RECORD,
            seq,
            1,
            0,
            0,
            0.0,
            0,
            0,
            0,
            1,
            TOK_FLAG_STOP,
            0,
            0,
            0,
            0,
            0,
            0,
        )
        self._rec_buf[:64] = np.frombuffer(hdr_bytes, dtype=np.uint8)
        self._write_token_record_and_ring_doorbell(seq)

        ttnn.synchronize_device(self.mesh)
        if self._sd_loaded:
            self.mesh.reset_sub_device_stall_group()
            self.mesh.clear_loaded_sub_device_manager()
            self._sd_loaded = False
        self._running = False

        if verify_completion:
            ncores, nthreads, bad = dp.check_prod_completion(ttnn, self.mesh, self.plan, self.arena_addr)
            if bad:
                self._arm_deadman_recovery()
            return {"ok": int(not bad), "cores": ncores, "threads": nthreads, "bad": bad[:8]}
        return {"ok": 1}

    def _arm_deadman_recovery(self) -> None:
        self._deadman_tripped = True
        if os.environ.get("MK_DMK_AUTO_RESET", "1") != "0" and not getattr(self, "_deadman_atexit_armed", False):
            import atexit

            self._deadman_atexit_armed = True
            atexit.register(exec_deadman_board_reset, 1)

    def close(self) -> None:
        ttnn = self.ttnn
        if getattr(self, "_deadman_tripped", False):
            self._stop_bg_threads(drain_cq=False)
            if getattr(self, "_pager_ptr", None):
                self._zc_list = []
                self._plib.pager_free(self._pager_ptr)
                self._pager_ptr = None
            if getattr(self, "engram_store", None) is not None:
                self.engram_store.close()
                self.engram_store = None
            return
        try:
            if self._running:
                self.stop(verify_completion=False)
            else:
                self._stop_bg_threads(drain_cq=False)
        finally:
            if self._sd_loaded:
                try:
                    self.mesh.reset_sub_device_stall_group()
                    self.mesh.clear_loaded_sub_device_manager()
                except Exception:
                    pass
                self._sd_loaded = False
            if getattr(self, "_pager_ptr", None):
                self._zc_list = []
                self._plib.pager_free(self._pager_ptr)
                self._pager_ptr = None
            if getattr(self, "engram_store", None) is not None:
                self.engram_store.close()
                self.engram_store = None
            self.d2h_sock = None
            for rt in getattr(self, "ready_ts", []):
                try:
                    ttnn.deallocate(rt)
                except Exception:
                    pass
            self.ready_ts = []
            if getattr(self, "arena_t", None) is not None:
                try:
                    ttnn.deallocate(self.arena_t)
                except Exception:
                    pass
                self.arena_t = None
            if getattr(self, "owns_store", False) and getattr(self, "store", None) is not None:
                self.store.deallocate()
                self.store = None
            if getattr(self, "owns_mesh", False) and getattr(self, "mesh", None) is not None:
                ttnn.close_mesh_device(self.mesh)
                self.mesh = None


def exec_deadman_board_reset(exit_code: int = 1) -> None:
    """Replace the wedged tt-metal process via execv (releasing all /dev/tenstorrent mmaps/fds)
    and run `tt-smi -r` under `cards.lock` so dispatch mailboxes at 0x40 never poison subsequent runs."""
    if os.environ.get("MK_DMK_AUTO_RESET", "1") == "0":
        os._exit(int(exit_code))
    sys.stdout.flush()
    sys.stderr.flush()
    lock_file = os.environ.get("MK_CARDS_LOCK", os.path.join(OVERHANG_ROOT, "mk", "harness", "cards.lock"))
    host_smi = os.path.expanduser("~/.tenstorrent-venv/bin/tt-smi")
    sh_cmd = (
        "for fd in /proc/$$/fd/*; do f=${fd##*/}; "
        "[ \"$f\" -gt 2 ] && [ \"$f\" != 9 ] && eval \"exec $f>&-\" 2>/dev/null || true; done; "
        "if [ ! -f /.dockerenv ]; then "
        f"exec 9>>'{lock_file}'; flock -w 180 9 || exit {int(exit_code)}; "
        "fi; "
        "echo '[dmk-deadman] running automatic tt-smi -r board recovery under cards.lock...' >&2; "
        f"if [ -x '{host_smi}' ]; then "
        f"timeout 240 '{host_smi}' -r >&2 || true; "
        "elif command -v tt-smi >/dev/null 2>&1; then "
        "timeout 240 tt-smi -r >&2 || true; "
        "else "
        "UV_PY=$(ls /host_home/.local/share/uv/python/cpython-3.12*/bin/python3.12 2>/dev/null | head -1); "
        "TT_SP=$(ls -d /host_home/.tenstorrent-venv/lib/python3.*/site-packages 2>/dev/null | head -1); "
        "if [ -n \"$UV_PY\" ] && [ -n \"$TT_SP\" ]; then "
        "PYTHONPATH=\"$TT_SP\" timeout 240 \"$UV_PY\" -m tt_smi -r >&2 || true; "
        "fi; "
        "fi; "
        "echo '[dmk-deadman] automatic tt-smi -r board recovery complete.' >&2; "
        f"exit {int(exit_code)}"
    )
    os.execv("/bin/bash", ["/bin/bash", "-c", sh_cmd])


def get_tokenizer():
    import glob as _glob
    from transformers import AutoTokenizer

    snap_glob = os.environ.get(
        "DSV41_SNAP",
        os.path.expanduser("~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*"),
    )
    matches = sorted(_glob.glob(os.path.expanduser(snap_glob)))
    if not matches:
        matches = sorted(_glob.glob("/host_home/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*"))
    assert matches, "DeepSeek-V4.1-Flash tokenizer snapshot not found in HF cache"
    return AutoTokenizer.from_pretrained(matches[-1])


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Persistent 40L + Head C++ DMK silicon runner & benchmark")
    ap.add_argument("--prompt", type=str, default="The capital of France is")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--bench-tokens", type=int, default=0)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--n-mx-slots", type=int, default=-1)
    ap.add_argument("--deadman-cycles", type=int, default=5_000_000_000)
    ap.add_argument("--want-logits", action="store_true")
    ap.add_argument("--warm-replay", action="store_true")
    ap.add_argument("--no-prewarm", action="store_true")
    ap.add_argument("--pf-scan", type=int, default=None)
    ap.add_argument("--pf-max", type=int, default=None)
    ap.add_argument("--pf-cancel", type=int, default=None)
    ap.add_argument("--pf-batches", type=int, default=None)
    ap.add_argument("--pf-cap", type=int, default=None)
    ap.add_argument("--pf-margin", type=int, default=None)
    ap.add_argument("--pf-sweep", type=str, default="", help="Comma-separated scan:max:cancel:batches:cap[:margin] tuples")
    ap.add_argument("--json-out", type=str, default="")
    args = ap.parse_args(argv)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    tok = get_tokenizer()
    bos_id = int(tok.bos_token_id or 0)
    prompt_ids = [bos_id] + [int(x) for x in tok.encode(args.prompt, add_special_tokens=False)]
    print(f"[dmk] prompt={args.prompt!r} prompt_ids={prompt_ids}", flush=True)

    runner = DMKPersistentRunner.open_standalone(
        max_seq=args.max_seq,
        n_mx_slots=args.n_mx_slots,
        prewarm_experts=not args.no_prewarm,
        deadman_cycles=args.deadman_cycles,
        pf_scan=args.pf_scan,
        pf_max=args.pf_max,
        pf_cancel=args.pf_cancel,
        pf_max_batches=args.pf_batches,
        pf_inflight_cap=args.pf_cap,
        pf_margin_milli=args.pf_margin,
    )
    try:
        print(
            f"[dmk] init ok: io_chip={runner.io_chip} (dev={runner.dev_io}), "
            f"n_mx_slots={runner.store.n_mx_slots} ({runner.store.n_mx_slots // 40}/layer), "
            f"store_timings={runner.store.timings}, runner_timings={runner.timings}",
            flush=True,
        )
        t_start0 = time.perf_counter()
        runner.start()
        print(f"[dmk] persistent 41-layer DMK launched in {time.perf_counter() - t_start0:.3f}s", flush=True)

        pred, top_lg, logits, p_infos = runner.prefill_walk(prompt_ids, start_pos=0, want_logits=args.want_logits)
        out_ids = [int(pred)]
        dec_infos: list[dict[str, Any]] = []
        pos = len(prompt_ids)
        for _ in range(1, max(1, int(args.max_new_tokens))):
            pred, top_lg, _, inf = runner.step(out_ids[-1], pos, want_logits=False)
            out_ids.append(int(pred))
            dec_infos.append(inf)
            pos += 1

        def _mean_phases_mcyc(infos_list: list[dict[str, Any]]) -> dict[str, float]:
            if not infos_list:
                return {}
            keys = ("embed", "attn", "wo_ab", "router", "poll_ready", "mx_w13", "mx_w2_ar", "head")
            return {
                k: round(float(np.mean([x["phase_cyc"][k] for x in infos_list])) / 1e6, 3)
                for k in keys
            }

        gen_text = tok.decode(out_ids)
        print(f"[dmk] generated ({len(out_ids)} toks): {gen_text!r}", flush=True)
        print(f"[dmk] out_ids={out_ids}", flush=True)
        if dec_infos:
            w_ms = [x["wall_ms"] for x in dec_infos]
            print(
                f"[dmk] greedy decode ({len(dec_infos)} steps): median={float(np.median(w_ms)):.2f} ms, "
                f"mean={float(np.mean(w_ms)):.2f} ms ({1000.0 / float(np.mean(w_ms)):.2f} tok/s), "
                f"mean_misses={float(np.mean([x['misses_paged'] for x in dec_infos])):.2f}/tok, "
                f"phases_Mcyc={_mean_phases_mcyc(dec_infos)}",
                flush=True,
            )

        warm_summary: dict[str, Any] = {}
        if args.warm_replay:
            runner.engram_hasher.reset()
            w_pred, _, _, _ = runner.prefill_walk(prompt_ids, start_pos=0, want_logits=False)
            w_out_ids = [int(w_pred)]
            w_infos: list[dict[str, Any]] = []
            w_pos = len(prompt_ids)
            t_w0 = time.perf_counter()
            for _ in range(1, max(1, int(args.max_new_tokens))):
                w_pred, _, _, inf = runner.step(w_out_ids[-1], w_pos, want_logits=False)
                w_out_ids.append(int(w_pred))
                w_infos.append(inf)
                w_pos += 1
            t_w1 = time.perf_counter()
            assert w_out_ids == out_ids, f"Warm replay mismatch: {w_out_ids} vs {out_ids}"
            if w_infos:
                ww_ms = [x["wall_ms"] for x in w_infos]
                warm_summary = {
                    "steps": len(w_infos),
                    "wall_total_s": round(t_w1 - t_w0, 4),
                    "sustained_tps": round(len(w_infos) / (t_w1 - t_w0), 3),
                    "mean_ms": round(float(np.mean(ww_ms)), 3),
                    "median_ms": round(float(np.median(ww_ms)), 3),
                    "min_ms": round(float(np.min(ww_ms)), 3),
                    "mean_misses_per_tok": round(float(np.mean([x["misses_paged"] for x in w_infos])), 3),
                    "mean_dev_cycles_M": round(float(np.mean([x["dev_cycles"] / 1e6 for x in w_infos])), 3),
                    "phases_Mcyc": _mean_phases_mcyc(w_infos),
                }
                print(f"[dmk] WARM_REPLAY ({len(w_infos)} toks): {json.dumps(warm_summary)}", flush=True)
            pos = w_pos

        bench_summary: dict[str, Any] = {}
        if int(args.bench_tokens) > 0:
            n_bench = int(args.bench_tokens)
            b_infos: list[dict[str, Any]] = []
            cur_tok = out_ids[-1]
            runner._wait_aux_idle_for_next_token()
            stage0 = runner.total_stage_s
            enq0 = runner.total_enqueue_s
            misses_b0 = runner.total_misses_paged
            dem_b0 = runner.total_demands_paged
            pf_b0 = runner.total_prefetches_paged
            t_b0 = time.perf_counter()
            for _ in range(n_bench):
                cur_tok, _, _, inf = runner.step(cur_tok, pos, want_logits=False)
                b_infos.append(inf)
                pos += 1
            runner._wait_aux_idle_for_next_token()
            t_b1 = time.perf_counter()
            wall_s = t_b1 - t_b0
            b_ms = [x["wall_ms"] for x in b_infos]
            b_dev_ms = [x["dev_cycles"] / 1e6 for x in b_infos]  # Wormhole AICLK ~1.0 GHz ref
            bench_summary = {
                "bench_tokens": n_bench,
                "wall_total_s": round(wall_s, 4),
                "sustained_tps": round(n_bench / wall_s, 3),
                "mean_ms": round(1000.0 * wall_s / n_bench, 3),
                "median_ms": round(float(np.median(b_ms)), 3),
                "p90_ms": round(float(np.percentile(b_ms, 90)), 3),
                "p99_ms": round(float(np.percentile(b_ms, 99)), 3),
                "min_ms": round(float(np.min(b_ms)), 3),
                "max_ms": round(float(np.max(b_ms)), 3),
                "mean_misses_per_tok": round((runner.total_misses_paged - misses_b0) / n_bench, 3),
                "mean_demands_per_tok": round((runner.total_demands_paged - dem_b0) / n_bench, 3),
                "mean_prefetches_per_tok": round((runner.total_prefetches_paged - pf_b0) / n_bench, 3),
                "mean_host_prep_ms": round(float(np.mean([x["host_prep_ms"] for x in b_infos])), 3),
                "mean_stage_ms_per_tok": round(1000.0 * (runner.total_stage_s - stage0) / n_bench, 3),
                "mean_enqueue_ms_per_tok": round(1000.0 * (runner.total_enqueue_s - enq0) / n_bench, 3),
                "mean_dev_cycles_M": round(float(np.mean(b_dev_ms)), 3),
                "phases_Mcyc": _mean_phases_mcyc(b_infos),
            }
            print(f"[dmk] BENCH ({n_bench} toks): {json.dumps(bench_summary)}", flush=True)

        pstats = runner.pager_stats()
        sweep_results: list[dict[str, Any]] = []
        if args.pf_sweep and int(args.bench_tokens) > 0:
            n_bench = int(args.bench_tokens)
            for item in [s.strip() for s in args.pf_sweep.split(",") if s.strip()]:
                parts = [int(x) for x in item.split(":")]
                sc, mx = parts[0], parts[1]
                cn = parts[2] if len(parts) > 2 else 1
                bt = parts[3] if len(parts) > 3 else 2
                cp = parts[4] if len(parts) > 4 else 2
                mg = parts[5] if len(parts) > 5 else None
                runner.stop(verify_completion=False)
                runner.set_pf_config(sc, mx, cn, bt, cp, pf_margin_milli=mg)
                runner.engram_hasher.reset()
                runner.start()
                sp_pred, _, _, _ = runner.prefill_walk(prompt_ids, start_pos=0, want_logits=False)
                sp_ids = [int(sp_pred)]
                sp_pos = len(prompt_ids)
                for _ in range(1, max(1, int(args.max_new_tokens))):
                    sp_pred, _, _, _ = runner.step(sp_ids[-1], sp_pos, want_logits=False)
                    sp_ids.append(int(sp_pred))
                    sp_pos += 1
                assert sp_ids == out_ids, f"Sweep {item} parity mismatch: {sp_ids} vs {out_ids}"
                cur_tok = sp_ids[-1]
                runner._wait_aux_idle_for_next_token()
                enq0 = runner.total_enqueue_s
                misses_b0 = runner.total_misses_paged
                dem_b0 = runner.total_demands_paged
                pf_b0 = runner.total_prefetches_paged
                sp_infos: list[dict[str, Any]] = []
                t_b0 = time.perf_counter()
                for _ in range(n_bench):
                    cur_tok, _, _, inf = runner.step(cur_tok, sp_pos, want_logits=False)
                    sp_infos.append(inf)
                    sp_pos += 1
                runner._wait_aux_idle_for_next_token()
                wall_s = time.perf_counter() - t_b0
                sp_ms = [x["wall_ms"] for x in sp_infos]
                sp_ps = runner.pager_stats()
                assert sp_ps["rv9_violations"] == 0 and sp_ps["ready_order_violations"] == 0, sp_ps
                rec = {
                    "cfg": item,
                    "sustained_tps": round(n_bench / wall_s, 3),
                    "mean_ms": round(float(np.mean(sp_ms)), 3),
                    "median_ms": round(float(np.median(sp_ms)), 3),
                    "min_ms": round(float(np.min(sp_ms)), 3),
                    "demands": round((runner.total_demands_paged - dem_b0) / n_bench, 3),
                    "prefetches": round((runner.total_prefetches_paged - pf_b0) / n_bench, 3),
                    "misses": round((runner.total_misses_paged - misses_b0) / n_bench, 3),
                    "enqueue_ms": round(1000.0 * (runner.total_enqueue_s - enq0) / n_bench, 3),
                    "cancel_dropped": sp_ps["cancel_dropped"],
                    "cancel_late": sp_ps["cancel_late"],
                    "promote_queued": sp_ps["promote_queued"],
                    "promote_late": sp_ps["promote_late"],
                    "phases_Mcyc": _mean_phases_mcyc(sp_infos),
                }
                print(f"[dmk] SWEEP {item}: {json.dumps(rec)}", flush=True)
                sweep_results.append(rec)

        stop_info = runner.stop(verify_completion=True)
        print(f"[dmk] pager_stats={json.dumps(pstats)}", flush=True)
        print(f"[dmk] stop_info={json.dumps(stop_info)}", flush=True)

        assert pstats["magic_err"] == 0 and pstats["crc_err"] == 0, pstats
        assert pstats["rv9_violations"] == 0 and pstats["ready_order_violations"] == 0, pstats
        assert stop_info["ok"] == 1, stop_info

        if args.json_out:
            out_obj = {
                "prompt": args.prompt,
                "prompt_ids": prompt_ids,
                "out_ids": out_ids,
                "generated_text": gen_text,
                "n_mx_slots": runner.store.n_mx_slots,
                "store_timings": runner.store.timings,
                "runner_timings": runner.timings,
                "warm_replay": warm_summary,
                "bench": bench_summary,
                "sweep": sweep_results,
                "pager_stats": pstats,
                "stop_info": stop_info,
            }
            with open(args.json_out, "w") as f:
                json.dump(out_obj, f, indent=2)
        return 0
    finally:
        runner.close()
        if getattr(runner, "_deadman_tripped", False):
            exec_deadman_board_reset(1)


if __name__ == "__main__":
    raise SystemExit(main())
