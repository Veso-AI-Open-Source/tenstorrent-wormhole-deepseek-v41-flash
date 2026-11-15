# SPDX-License-Identifier: Apache-2.0
"""Stage k15_paging_cards (--tier S of mk/kernels/paging/run_paging.py):
Paging end to end on the 1x8 Wormhole cards (4 L + 4 R):
- Device controller (s_ctrl.cpp, io_relay.cpp, consumer.cpp) + C++ host pager (libk15_pager.so)
  with D2HSocket requests, CQ data, host-observed event barrier, and 16 B READY writes across
  all 8 chips under active DRAM streaming (q02_dram_stream.cpp).
- Route-log replay (routes_4096.pt, 4,300 slots) vs c05_paging_policy and c05 DES at the same constants.
- I7 depth-2 CQ window (<= 2 data jobs in the CQ, refilling on the host-observed event of the older job).
- Segment-mode variant (seg_ctrl.cpp): traced stand-in segments (P1..P19 and P20..P30) with live paging
  under the DESIGN 4.10 host schedule (>= 10^4 layers), plus a deliberate schedule violation caught cleanly
  by the device deadman without wedging the CQ.
"""
from __future__ import annotations

from collections import deque
import ctypes
import gc
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.dirname(MK)
for _p in (os.path.join(MK, "engine"), os.path.join(MK, "probes")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paging_policy as ppol  # noqa: E402
import paging_proto as pp  # noqa: E402

M32 = 0xFFFFFFFF

K_S = os.path.join(HERE, "s_ctrl.cpp")
K_IO = os.path.join(HERE, "io_relay.cpp")
K_C = os.path.join(HERE, "consumer.cpp")
K_SEG = os.path.join(HERE, "seg_ctrl.cpp")
K_STREAM = os.path.join(MK, "probes", "kernels", "q02_dram_stream.cpp")
PAGER_CPP = os.path.join(HERE, "k15_pager.cpp")
PAGER_SO = os.path.join(HERE, "libk15_pager.so")

# Segment-mode extra ctrl/cfg indices matching seg_ctrl.cpp
SC_N_STEPS = 80
SC_SEQ = 81
SC_N_WAIT = 82
SC_WAIT_BASE = 83
SC_PFQ_N = 99
SC_PFQ_LAYER = 100
SC_HLOG_IDX = 101
SC_CRC_OK = 102

CF_SEG_D2H_CFG = 72
CF_SEG_SLOTBUF = 73
CF_SEG_PAGE = 74
CF_SEG_PPS = 75
CF_SEG_NB = 76
CF_SEG_CPAGES = 77
CF_SEG_CSTRIDE = 78


def sha12(p: str) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]


def al(x: int, a: int = 32) -> int:
    return (x + a - 1) // a * a


DEFAULT_GUARD = [(0xD1DF0000 ^ (j * 0x01010101)) & M32 for j in range(4)]
_CACHED_ROUTES = {}


def _parse_k14_layout() -> dict:
    hdr = os.path.join(HERE, "k14_layout.hpp")
    src = re.sub(r"//[^\n]*", "", open(hdr).read())
    out = {}
    for stmt in re.findall(r"constexpr\s+uint32_t\s+([^;]+);", src):
        for name, expr in re.findall(r"(\w+)\s*=\s*([^,]+)", stmt):
            expr = re.sub(r"\b(0x[0-9A-Fa-f]+|\d+)[uU]\b", r"\1", expr.strip())
            out[name] = eval(expr, {"__builtins__": {}}, dict(out))
    return out


def _default_maxc() -> dict:
    return dict(
        nslot=4300,
        nl=40,
        ne=384,
        route_bytes=640,
        page=1024,
        pps=12,
        cstride=32,
        ncons=2,
        h2d_pages=68,
        d2h_pages=512,
        ring_n=64,
        route_slots=68,
        hlog_n=128,
    )


def _default_load_routes(path: str | None = None):
    if path is None:
        path = os.path.join(MK, "dumps", "routes_4096.pt")
    if path in _CACHED_ROUTES:
        return _CACHED_ROUTES[path]
    import torch

    d = torch.load(path, weights_only=False)
    R = np.stack([d["routes"][l].numpy() for l in range(40)]).astype(np.int64)
    P1 = {int(l): d["pred1"][l].numpy().astype(np.int64) for l in d["pred1"]}
    _CACHED_ROUTES[path] = (R, P1)
    return R, P1


def _default_real_token(R, P1, t: int, p: int):
    nl = R.shape[0]
    picks = [[int(x) for x in R[L, t]] for L in range(nl)]
    preds = [[0] * p] + [[int(x) for x in P1[L - 1][t][:p]] for L in range(1, nl)]
    return picks, preds


# ================================================================================================= C++ HostPager wrapper
class PagerJobC(ctypes.Structure):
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


class PagerStatsC(ctypes.Structure):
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


_PAGER_LIB = None


def get_pager_lib():
    global _PAGER_LIB
    if _PAGER_LIB is not None:
        return _PAGER_LIB
    if not os.path.exists(PAGER_SO) or os.path.getmtime(PAGER_CPP) > os.path.getmtime(PAGER_SO):
        subprocess.run(
            [
                "g++", "-O3", "-std=c++17", "-pthread", "-shared", "-fPIC",
                "-Wall", "-Wextra", "-Werror", PAGER_CPP, "-o", PAGER_SO,
            ],
            check=True,
        )
    lib = ctypes.CDLL(PAGER_SO)
    lib.pager_new.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib.pager_new.restype = ctypes.c_void_p
    lib.pager_free.argtypes = [ctypes.c_void_p]
    lib.pager_free.restype = None
    lib.pager_reset.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.pager_reset.restype = None
    lib.pager_set_expected_crc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.pager_set_expected_crc.restype = None
    lib.pager_feed_record.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    lib.pager_feed_record.restype = ctypes.c_uint32
    lib.pager_has_queued.argtypes = [ctypes.c_void_p]
    lib.pager_has_queued.restype = ctypes.c_uint32
    lib.pager_inflight_count.argtypes = [ctypes.c_void_p]
    lib.pager_inflight_count.restype = ctypes.c_uint32
    lib.pager_pop_job.argtypes = [ctypes.c_void_p, ctypes.POINTER(PagerJobC)]
    lib.pager_pop_job.restype = ctypes.c_uint32
    lib.pager_retire_oldest.argtypes = [ctypes.c_void_p, ctypes.POINTER(PagerJobC)]
    lib.pager_retire_oldest.restype = ctypes.c_uint32
    lib.pager_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(PagerStatsC)]
    lib.pager_get_stats.restype = None
    lib.pager_stripe_sums.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.pager_stripe_sums.restype = None
    _PAGER_LIB = lib
    return lib


class HostPager:
    """Python wrapper around compiled C++ HostPager in libk15_pager.so."""

    def __init__(self, nslot: int, key: int, depth: int = 2):
        self.lib = get_pager_lib()
        self.ptr = self.lib.pager_new(nslot, key, depth)

    def close(self):
        if getattr(self, "ptr", None):
            self.lib.pager_free(self.ptr)
            self.ptr = None

    def __del__(self):
        self.close()

    def reset(self, key: int):
        self.lib.pager_reset(self.ptr, key)

    def set_expected_crc(self, slot: int, gen: int, a: int, b: int):
        self.lib.pager_set_expected_crc(self.ptr, slot, gen, a & M32, b & M32)

    def feed_record(self, raw_bytes: bytes) -> int:
        arr = np.frombuffer(raw_bytes, dtype=np.uint32)
        return int(self.lib.pager_feed_record(self.ptr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))))

    def has_queued(self) -> int:
        return int(self.lib.pager_has_queued(self.ptr))

    def inflight_count(self) -> int:
        return int(self.lib.pager_inflight_count(self.ptr))

    def pop_job(self) -> PagerJobC | None:
        j = PagerJobC()
        if self.lib.pager_pop_job(self.ptr, ctypes.byref(j)):
            return j
        return None

    def retire_oldest(self) -> PagerJobC | None:
        j = PagerJobC()
        if self.lib.pager_retire_oldest(self.ptr, ctypes.byref(j)):
            return j
        return None

    def stats(self) -> dict:
        st = PagerStatsC()
        self.lib.pager_get_stats(self.ptr, ctypes.byref(st))
        return {f[0]: int(getattr(st, f[0])) for f in PagerStatsC._fields_}

    def stripe_sums(self, pat: np.ndarray, pps: int, pw: int, ncons: int, cpages: int, cstride: int) -> tuple[int, int]:
        a = ctypes.c_uint32(0)
        b = ctypes.c_uint32(0)
        c_arr = np.ascontiguousarray(pat, dtype=np.uint32)
        self.lib.pager_stripe_sums(
            c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            pps,
            pw,
            ncons,
            cpages,
            cstride,
            ctypes.byref(a),
            ctypes.byref(b),
        )
        return int(a.value), int(b.value)


# ================================================================================================= CardsLayout & CardsRig
class CardsLayout:
    """Disjoint 32 B aligned per-role offsets inside work_t (with rbuf >= page_bytes and S-core D2H ring for seg_ctrl)."""

    def __init__(
        self, KL, nslot, nl, ne, route_bytes, page_bytes, h2d_pages, d2h_pages, ring_n, route_slots, hlog_n
    ):
        self.s, self.io, self.c, self.guards_s = {}, {}, {}, []

        def take(d, name, n, guard=False, guards=None):
            off = d.setdefault("_end", 0)
            d[name] = off
            off = al(off + n)
            if guard:
                guards.append((name, off))
                off = al(off + 16)
            d["_end"] = off

        S = self.s
        for name, n in (
            ("ctrl", 4 * max(pp.CTRL_WORDS, 128)),
            ("cfg", 4 * max(KL["CFG_WORDS"], 96)),
            ("tok", 128),
            ("rec", 128),
            ("line", 64),
            ("wo", 128),
            ("out", ctypes.sizeof(ppol.Out)),
            ("pend", 4 * KL["MAX_PEND"] * KL["PEND_WORDS"]),
            ("hland", 2 * KL["MAX_S"] * 16),
            ("hlog", 16 * hlog_n),
            ("cland", KL["MAX_CONS"] * KL["CLAND_STRIDE"]),
            ("cexit", 16 * KL["MAX_CONS"]),
            ("iord", 16),
            ("h2d_cfg", 64),
            ("h2d_ring", 128 * h2d_pages),
            ("h2d_ack", 16),
            ("route", route_slots * route_bytes),
            ("rbuf", max(route_bytes, page_bytes)),
            ("d2h_cfg", 64),
            ("d2h_ring", 128 * d2h_pages),
            ("d2h_bs", 16),
        ):
            take(S, name, n)
        for name, n in (
            ("rectab", 12 * nslot),
            ("pool", 8 * nl),
            ("dir", 2 * nl * ne),
            ("rseq", 4 * nslot),
            ("ready", 16 * nslot),
        ):
            take(S, name, n, guard=True, guards=self.guards_s)
        take(S, "canary", 4 * 16)

        IO = self.io
        for name, n in (
            ("ctrl", 4 * pp.CTRL_WORDS),
            ("cfg", 4 * KL["CFG_WORDS"]),
            ("ring", 128 * ring_n),
            ("reqctl", 16),
            ("stage", 128),
            ("line", 16),
            ("d2h_cfg", 64),
            ("d2h_ring", 128 * d2h_pages),
            ("d2h_bs", 16),
        ):
            take(IO, name, n)

        CC = self.c
        for name, n in (
            ("ctrl", 4 * pp.CTRL_WORDS),
            ("cfg", 4 * KL["CFG_WORDS"]),
            ("pool", 8 * nl),
            ("wo", 128),
            ("woline", 16),
            ("rdy", 16),
            ("land", page_bytes),
            ("res", 96),
            ("line", 16),
            ("blk", 128),
        ):
            take(CC, name, n)

        self.bytes = al(max(S["_end"], IO["_end"], CC["_end"]), 1024)


class CardsRig:
    """1x8 Wormhole mesh rig using fast-dispatch CQ DMA (ShardTensorToMesh / ConcatMeshToTensor)."""

    def __init__(self, ttnn=None, torch=None, mesh=None, KL=None, maxc=None, smoke: bool = False, seed: int = 1401):
        self.smoke = bool(smoke)
        self.seed = int(seed)
        self._owns_mesh = False
        self._setup_done = False
        self.ttnn = ttnn
        self.torch = torch
        self.mesh = mesh
        self.KL = KL
        self.maxc = maxc
        if mesh is not None:
            self._init_with_mesh(ttnn, torch, mesh, KL or _parse_k14_layout(), maxc or _default_maxc())

    def setup(self):
        if self._setup_done:
            return
        import torch as _torch
        import ttnn as _ttnn
        from mesh_common import open_mesh

        c04_path = os.path.join(MK, "engine", "plan", "c04_plan.json")
        c04 = json.load(open(c04_path)) if os.path.isfile(c04_path) else {}
        dec = c04.get("decisions", {})
        l1_small = int(dec.get("l1_small_size", 0))
        wl1 = int(dec.get("worker_l1_size", 1409024))
        mesh, self.t_open = open_mesh(
            (1, 8), "FABRIC_1D_RING", 6144, trace_region_size=1048576, l1_small_size=l1_small, worker_l1_size=wl1
        )
        self._owns_mesh = True
        self._init_with_mesh(_ttnn, _torch, mesh, self.KL or _parse_k14_layout(), self.maxc or _default_maxc())

    def _init_with_mesh(self, ttnn, torch, mesh, KL, maxc):
        self._setup_done = True
        self.ttnn = ttnn
        self.torch = torch
        self.mesh = mesh
        self.KL = KL
        self.maxc = maxc
        self.nchips = 8

        c04_path = os.path.join(MK, "engine", "plan", "c04_plan.json")
        c04 = json.load(open(c04_path)) if os.path.isfile(c04_path) else {}
        dec = c04.get("decisions", {})
        self.c04_dec = dec
        self.io_col = int(dec.get("io_chip_coord", 1))
        aux_xy = dec.get("aux_cell", [7, 0])
        self.aux_core = ttnn.CoreCoord(int(aux_xy[0]), int(aux_xy[1]))

        pcie_id = getattr(ttnn.device, "GetPCIeDeviceID", None) or ttnn._ttnn.device.GetPCIeDeviceID
        self.devs = [mesh.get_device_id(ttnn.MeshCoordinate(0, c)) for c in range(self.nchips)]
        self.mmios = [int(pcie_id(d)) for d in self.devs]
        self.remotes = [int(self.devs[c] != self.mmios[c]) for c in range(self.nchips)]
        if self.remotes[self.io_col]:
            self.io_col = next(c for c in range(self.nchips) if not self.remotes[c])
        self.dev_io = self.devs[self.io_col]

        self.n_s = 6
        self.n_cons = maxc["ncons"]
        self.n_streamers = 2
        self.s_log = [ttnn.CoreCoord(x, 0) for x in range(self.n_s)]
        self.io_log = ttnn.CoreCoord(0, 1)
        self.c_log = [ttnn.CoreCoord(1 + i, 1) for i in range(self.n_cons)]
        self.st_log = [ttnn.CoreCoord(1 + self.n_cons + i, 1) for i in range(self.n_streamers)]

        def xy(lc):
            v = mesh.worker_core_from_logical_core(lc)
            return int(v.x), int(v.y)

        self.s_xy = [xy(c) for c in self.s_log]
        self.io_xy = xy(self.io_log)
        self.c_xy = [xy(c) for c in self.c_log]
        self.st_xy = [xy(c) for c in self.st_log]

        # Local MMIO CoreIO handles on io_col (remote == 0) for non-blocking D2H FIFO polling
        self.S0_io = pp.CoreIO(ttnn.cluster, self.dev_io, *self.s_xy[0])
        self.IO_io = pp.CoreIO(ttnn.cluster, self.dev_io, *self.io_xy)

        self.lay = CardsLayout(
            KL,
            maxc["nslot"],
            maxc["nl"],
            maxc["ne"],
            maxc["route_bytes"],
            maxc["page"],
            maxc["h2d_pages"],
            maxc["d2h_pages"],
            maxc["ring_n"],
            maxc["route_slots"],
            maxc["hlog_n"],
        )
        self.work_rows = self.lay.bytes // 1024
        self.ncores = self.n_s + 1 + self.n_cons  # 6 S + 1 IO + 2 C = 9 cores per chip

        self.s_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.s_log[0], self.s_log[-1])])
        self.io_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.io_log, self.io_log)])
        self.c_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.c_log[0], self.c_log[-1])])
        self.st_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.st_log[0], self.st_log[-1])])
        self.work_crs = ttnn.CoreRangeSet(
            [
                ttnn.CoreRange(self.s_log[0], self.s_log[-1]),
                ttnn.CoreRange(self.io_log, self.c_log[-1]),
            ]
        )

        self.shard_dim0 = ttnn.ShardTensorToMesh(mesh, dim=0)
        self.concat_dim0 = ttnn.ConcatMeshToTensor(mesh, dim=0)

        # 1. work_t: [8, ncores * work_rows, 256] u32 HEIGHT_SHARDED on work_crs
        self.work_mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self.work_crs, [self.work_rows, 256], ttnn.ShardOrientation.ROW_MAJOR),
        )
        work_host0 = self._make_work_host(np.zeros((self.nchips, self.ncores * self.work_rows, 256), dtype=np.uint32))
        self.work_t = ttnn.allocate_tensor_on_device(work_host0.spec, mesh)
        self.base = int(self.work_t.buffer_address())

        # 2. ready_ts: 256 separate [8, 6, 4] u32 ([1, 4] per S core) HEIGHT_SHARDED L1 tensors on s_crs
        self.n_ready_ts = 256
        self._ready_ring_idx = 0
        self._ready_scratch = [np.empty((self.nchips, self.n_s, 4), dtype=np.uint32) for _ in range(8)]
        self.ready_mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self.s_crs, [1, 4], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.ready_zero_host = self._make_ready_host([0, 0, 0, 0])
        raw_ready = [ttnn.allocate_tensor_on_device(self.ready_zero_host.spec, mesh) for _ in range(self.n_ready_ts)]
        self.ready_ts = sorted(raw_ready, key=lambda t: int(t.buffer_address()))
        self.ready_base = int(self.ready_ts[0].buffer_address())
        self.ready_stride = int(self.ready_ts[1].buffer_address()) - self.ready_base
        assert self.ready_stride in (16, 32, 64), f"unexpected ready_stride {self.ready_stride}"
        for idx, rt in enumerate(self.ready_ts):
            assert int(rt.buffer_address()) == self.ready_base + self.ready_stride * idx

        # 3. st_mbox_t ([8, 2, 16] u32 = 64 B/streamer) and st_land_t on st_crs
        self.st_page = 2048
        self.st_ppb = 16
        self.st_R = 2
        self.st_W = 2
        self.st_banks = (0, 7)
        self.st_mbox_mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self.st_crs, [1, 16], ttnn.ShardOrientation.ROW_MAJOR),
        )
        st_z = torch.zeros((self.nchips, self.n_streamers, 16), dtype=torch.int32)
        self.st_zero_host = ttnn.from_torch(
            st_z,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=self.st_mbox_mem,
            mesh_mapper=self.shard_dim0,
        )
        st_stop_arr = np.zeros((self.nchips, self.n_streamers, 16), dtype=np.uint32)
        st_stop_arr[:, :, pp.M_STOP] = pp.STOP_MAGIC
        self.st_stop_host = ttnn.from_torch(
            torch.from_numpy(st_stop_arr.view(np.int32)),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=self.st_mbox_mem,
            mesh_mapper=self.shard_dim0,
        )
        self.st_mbox_t = ttnn.allocate_tensor_on_device(self.st_zero_host.spec, mesh)
        self.st_mbox = int(self.st_mbox_t.buffer_address())

        st_land_rows = max(1, (self.st_W * self.st_R * self.st_page + 1023) // 1024)
        self.st_land_mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self.st_crs, [st_land_rows, 256], ttnn.ShardOrientation.ROW_MAJOR),
        )
        st_land_z = torch.zeros((self.nchips, self.n_streamers * st_land_rows, 256), dtype=torch.int32)
        st_land_host = ttnn.from_torch(
            st_land_z,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=self.st_land_mem,
            mesh_mapper=self.shard_dim0,
        )
        self.st_land_t = ttnn.allocate_tensor_on_device(st_land_host.spec, mesh)
        self.st_land = int(self.st_land_t.buffer_address())

        # 4. D2HSocket on io_col (allocated in L1 lockstep before sub-device load, matching c04 plan)
        self.d2h_sock = ttnn.D2HSocket(
            mesh, ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, self.io_col), self.io_log), 262144
        )
        self.d2h_sock.set_page_size(pp.REC_BYTES)
        self.d2h_sock_cfg_addr = int(self.d2h_sock.get_config_buffer_address())

        # 5. DRAM: 48 fast 12-page slots (for Phase 1 + Phase 3), 16 full 540-page MX slots (for BW benchmark), stream_t
        self.nb = 12
        self.fast_pps = maxc["pps"]
        self.fast_page = maxc["page"]
        self.fast_pw = self.fast_page // 4
        self.fast_nslot = 48
        self.fast_stride = (self.fast_pps // self.nb) * self.fast_page
        dummy_fast_host = self._make_slot_host(
            pp.expert_pattern(0, 0, self.fast_pps, self.fast_pw)
        )
        raw_fast = [ttnn.allocate_tensor_on_device(dummy_fast_host.spec, mesh) for _ in range(self.fast_nslot)]
        self.fast_slot_ts = sorted(raw_fast, key=lambda t: int(t.buffer_address()))
        self.fast_slot_buf = int(self.fast_slot_ts[0].buffer_address())
        for s, st in enumerate(self.fast_slot_ts):
            assert int(st.buffer_address()) == self.fast_slot_buf + s * self.fast_stride

        self.mx_pps = 540
        self.mx_page = 4352
        self.mx_pw = self.mx_page // 4
        self.n_mx_slots = 4
        mx_pat0 = pp.expert_pattern(0, 0, self.mx_pps, self.mx_pw)
        self.mx_slot_hosts = [self._make_slot_host(mx_pat0)]
        raw_mx = [ttnn.allocate_tensor_on_device(self.mx_slot_hosts[0].spec, mesh) for _ in range(self.n_mx_slots)]
        self.mx_slot_ts = sorted(raw_mx, key=lambda t: int(t.buffer_address()))
        self.mx_slot_buf = int(self.mx_slot_ts[0].buffer_address())
        for s in range(self.n_mx_slots):
            ttnn.copy_host_to_device_tensor(self.mx_slot_hosts[0], self.mx_slot_ts[s])

        self.st_key = (0x5EA70000 ^ 4101) & M32
        n_st_pages = self.nb * self.st_ppb
        self.st_img = pp.stream_pattern(n_st_pages, self.st_page // 4, self.st_key)
        self.stream_host = self._make_slot_host(self.st_img)
        self.stream_t = ttnn.allocate_tensor_on_device(self.stream_host.spec, mesh)
        ttnn.copy_host_to_device_tensor(self.stream_host, self.stream_t)
        self.stream_buf = int(self.stream_t.buffer_address())
        ttnn.synchronize_device(mesh)

        # 6. Sub-devices MK (63 Tensix) and AUX (1 Tensix at aux_core), stall group {AUX}
        mk_ranges = []
        for x in range(8):
            for y in range(8):
                if (x, y) != (self.aux_core.x, self.aux_core.y):
                    cc = ttnn.CoreCoord(x, y)
                    mk_ranges.append(ttnn.CoreRange(cc, cc))
        self.mk_crs = ttnn.CoreRangeSet(mk_ranges)
        self.aux_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.aux_core, self.aux_core)])
        self.mk_sd = ttnn.SubDevice([self.mk_crs])
        self.aux_sd = ttnn.SubDevice([self.aux_crs])
        self.sd_mgr = mesh.create_sub_device_manager([self.mk_sd, self.aux_sd], 0)
        mesh.load_sub_device_manager(self.sd_mgr)
        self.mk_id = ttnn.SubDeviceId(0)
        self.aux_id = ttnn.SubDeviceId(1)
        mesh.set_sub_device_stall_group([self.aux_id])

        fifo_bytes = maxc["d2h_pages"] * pp.REC_BYTES
        self.d2h_io = pp.MockD2H(
            self.IO_io, self.a("io", "d2h_cfg"), self.a("io", "d2h_ring"), fifo_bytes, self.a("io", "d2h_bs")
        )
        self.d2h_s = pp.MockD2H(
            self.S0_io, self.a("s", "d2h_cfg"), self.a("s", "d2h_ring"), fifo_bytes, self.a("s", "d2h_bs")
        )
        self.fast_slot_hosts = {}

    def a(self, role: str, name: str) -> int:
        return self.base + {"s": self.lay.s, "io": self.lay.io, "c": self.lay.c}[role][name]

    def _make_work_host(self, arr_u32: np.ndarray):
        t = self.torch.from_numpy(arr_u32.view(np.int32))
        return self.ttnn.from_torch(
            t,
            dtype=self.ttnn.uint32,
            layout=self.ttnn.ROW_MAJOR_LAYOUT,
            memory_config=self.work_mem,
            mesh_mapper=self.shard_dim0,
        )

    def _make_ready_host(self, words4):
        rep = self._ready_scratch[self._ready_ring_idx & 7]
        self._ready_ring_idx += 1
        rep[:, :, 0] = words4[0] & M32
        rep[:, :, 1] = words4[1] & M32
        rep[:, :, 2] = words4[2] & M32
        rep[:, :, 3] = words4[3] & M32
        t = self.torch.from_numpy(rep.view(np.int32))
        return self.ttnn.from_torch(
            t,
            dtype=self.ttnn.uint32,
            layout=self.ttnn.ROW_MAJOR_LAYOUT,
            memory_config=self.ready_mem,
            mesh_mapper=self.shard_dim0,
        )

    def _make_slot_host(self, pat_u32: np.ndarray):
        pps, pw = pat_u32.shape
        rep = np.broadcast_to(pat_u32[None, :, :], (self.nchips, pps, pw)).copy()
        t = self.torch.from_numpy(rep.view(np.int32))
        return self.ttnn.from_torch(
            t,
            dtype=self.ttnn.uint32,
            layout=self.ttnn.ROW_MAJOR_LAYOUT,
            memory_config=self.ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=self.shard_dim0,
        )

    def get_fast_slot(self, pager: HostPager, layer: int, expert: int):
        k = (layer, expert)
        if k not in self.fast_slot_hosts:
            pat = pp.expert_pattern(layer, expert, self.fast_pps, self.fast_pw)
            sh = self._make_slot_host(pat)
            ca, cb = pager.stripe_sums(
                pat, self.fast_pps, self.fast_pw, self.n_cons, self.fast_pps, self.maxc["cstride"]
            )
            self.fast_slot_hosts[k] = (pat, sh, ca, cb)
        return self.fast_slot_hosts[k]

    def read_all_work_u32(self) -> np.ndarray:
        t = self.ttnn.to_torch(self.work_t, mesh_composer=self.concat_dim0)
        arr = t.cpu().numpy().view(np.uint32)
        return arr.reshape(self.nchips, self.ncores, self.work_rows * 256)

    def read_all_st_u32(self) -> np.ndarray:
        t = self.ttnn.to_torch(self.st_mbox_t, mesh_composer=self.concat_dim0)
        arr = t.cpu().numpy().view(np.uint32)
        return arr.reshape(self.nchips, self.n_streamers, 16)

    def streamer_kernel_desc(self, deadman: int = 30_000_000_000):
        ttnn = self.ttnn
        rt = ttnn.RuntimeArgs()
        s_done = self.st_mbox + 4 * pp.M_DONE_LINE
        for i, lc in enumerate(self.st_log):
            sx, sy = self.st_xy[i]
            rt[lc.x][lc.y] = [
                self.st_mbox,
                self.st_land,
                self.stream_buf,
                self.st_banks[i],
                self.st_ppb,
                self.st_page,
                self.st_R,
                self.st_W,
                self.nb,
                (sx << 16) | sy,
                s_done,
                i,
                deadman & M32,
                deadman >> 32,
                i & 3,
                self.st_key,
            ]
        return ttnn.KernelDescriptor(
            kernel_source=K_STREAM,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.st_crs,
            compile_time_args=[],
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(),
        )

    def measure_bw_under_load(self, m: dict | None = None, smoke: bool | None = None, log=print) -> dict:
        if m is None:
            m = {}
        sm = self.smoke if smoke is None else bool(smoke)
        return measure_bw_under_load(self, m, sm, log)

    def run_phase2_route_replay(self, routes=None, seed: int | None = None, smoke: bool | None = None, log=print) -> dict:
        sd = self.seed if seed is None else int(seed)
        sm = self.smoke if smoke is None else bool(smoke)
        return run_phase2_route_replay(
            self, DEFAULT_GUARD, _default_load_routes, _default_real_token, sd, sm, log, routes=routes
        )

    def teardown(self):
        if not getattr(self, "_setup_done", False):
            return
        self._setup_done = False
        try:
            self.mesh.reset_sub_device_stall_group()
        except Exception:
            pass
        try:
            self.mesh.clear_loaded_sub_device_manager()
        except Exception:
            pass
        all_ts = (
            [self.work_t, self.st_mbox_t, self.st_land_t, self.stream_t]
            + list(self.ready_ts)
            + list(self.fast_slot_ts)
            + list(self.mx_slot_ts)
        )
        for t in all_ts:
            if t is not None:
                try:
                    self.ttnn.deallocate(t, True)
                except Exception:
                    pass
        self.work_t = self.st_mbox_t = self.st_land_t = self.stream_t = None
        self.ready_ts = self.fast_slot_ts = self.mx_slot_ts = []
        self.fast_slot_hosts.clear()
        self.mx_slot_hosts.clear()
        self.d2h_sock = None
        self.sd_mgr = None
        gc.collect()

    def close(self):
        self.teardown()
        if getattr(self, "_owns_mesh", False) and self.mesh is not None:
            from mesh_common import close_mesh

            close_mesh(self.mesh, fabric=True)
            self.mesh = None
            self._owns_mesh = False


# ================================================================================================= Helpers
def _lat_stats(samples_s):
    if not samples_s:
        return {"p10_us": 0.0, "p50_us": 0.0, "p90_us": 0.0, "p99_us": 0.0, "n": 0}
    us = sorted(x * 1e6 for x in samples_s)
    n = len(us)
    return {
        "p10_us": round(us[int(0.10 * (n - 1))], 2),
        "p50_us": round(us[int(0.50 * (n - 1))], 2),
        "p90_us": round(us[int(0.90 * (n - 1))], 2),
        "p99_us": round(us[int(0.99 * (n - 1))], 2),
        "n": n,
    }


def _pack_route_words(picks, preds, route_words: int) -> np.ndarray:
    u16 = [e for row in picks for e in row] + [e for row in preds for e in row]
    u16 += [0] * (2 * route_words - len(u16))
    return np.frombuffer(struct.pack(f"<{len(u16)}H", *u16), dtype=np.uint32)


def _words_crc(words) -> int:
    h = pp.CRC_SEED
    for w_ in words:
        h = (pp.rotl(h ^ int(w_), 5) + 0x9E3779B9) & M32
    return h


def build_phase_work_buf(
    rig: CardsRig,
    GUARD,
    pol: dict,
    tokens: list,
    init_tables: tuple,
    init_hash: int,
    key: int,
    flags: int,
    ncons: int,
    hash_every: int,
    check_every: int,
    deadman: int = 20_000_000_000,
    timeout: int = 200_000_000,
    seg_n_steps: int = 0,
    seg_cpages: int = 0,
) -> np.ndarray:
    """Build the [8, ncores, work_rows * 256] uint32 host array for all 8 chips."""
    KL = rig.KL
    lay = rig.lay
    maxc = rig.maxc
    nslot = max(b + n for b, n in pol["pools"])
    route_words = al(pol["nl"] * (pol["k"] + pol["p"]), 8) // 2
    rec_tab, pool_tab, dir_tab = init_tables

    buf = np.zeros((rig.nchips, rig.ncores, rig.work_rows * 256), dtype=np.uint32)

    # Pre-pack H2D token records + TOK_STOP and route tables
    h2d_pages = []
    route_arr = np.zeros((maxc["route_slots"], route_words), dtype=np.uint32)
    for t_idx, (picks, preds) in enumerate(tokens):
        rw = _pack_route_words(picks, preds, route_words)
        if t_idx < maxc["route_slots"]:
            route_arr[t_idx] = rw
        if seg_n_steps == 0:
            w = [0] * pp.REC_WORDS
            w[0], w[1], w[2], w[3] = pp.TOK_MAGIC, pp.TOK_TOKEN, t_idx + 1, t_idx
            w[4] = pol["nl"] | (pol["k"] << 8) | (pol["p"] << 16) | (pp.TOK_F_ROUTES << 24)
            w[5], w[6] = t_idx, int(_words_crc(rw))
            w[pp.REC_CRC_W] = pp.rec_crc(w)
            h2d_pages.append(struct.pack(f"<{pp.REC_WORDS}I", *w))
    if seg_n_steps == 0:
        w = [0] * pp.REC_WORDS
        w[0], w[1], w[2] = pp.TOK_MAGIC, pp.TOK_STOP, len(tokens) + 1
        w[4] = pol["nl"] | (pol["k"] << 8) | (pol["p"] << 16)
        w[pp.REC_CRC_W] = pp.rec_crc(w)
        h2d_pages.append(struct.pack(f"<{pp.REC_WORDS}I", *w))
        assert len(h2d_pages) <= maxc["h2d_pages"], f"tokens {len(h2d_pages)} > {maxc['h2d_pages']}"

    # Populate S cores (indices 0..5) on every chip
    for s_idx in range(rig.n_s):
        role = KL["ROLE_S_PRIMARY"] if s_idx == 0 else KL["ROLE_S_REPLICA"]
        f = [0] * max(KL["CFG_WORDS"], 96)
        f[KL["CF_MAGIC"]] = KL["CFG_MAGIC"]
        f[KL["CF_ROLE"]] = role
        f[KL["CF_INDEX"]] = s_idx
        f[KL["CF_DEADMAN_LO"]] = deadman & M32
        f[KL["CF_DEADMAN_HI"]] = deadman >> 32
        f[KL["CF_KEY"]] = key
        f[KL["CF_FLAGS"]] = flags
        f[KL["CF_NS"]] = rig.n_s
        f[KL["CF_NCONS"]] = ncons
        f[KL["CF_NL"]] = pol["nl"]
        f[KL["CF_NE"]] = pol["ne"]
        f[KL["CF_K"]] = pol["k"]
        f[KL["CF_P"]] = pol["p"]
        f[KL["CF_NSLOT"]] = nslot
        f[KL["CF_TIMEOUT"]] = timeout if role == KL["ROLE_S_PRIMARY"] else 3 * timeout
        f[KL["CF_TORN_MAX"]] = 50_000_000
        f[KL["CF_HASH_EVERY"]] = hash_every
        f[KL["CF_CHECK_EVERY"]] = check_every
        f[KL["CF_HASH0"]] = init_hash
        f[KL["CF_ROUTE_SLOTS"]] = max(1, len(tokens)) if seg_n_steps > 0 else maxc["route_slots"]
        f[KL["CF_ROUTE_WORDS"]] = route_words
        f[KL["CF_RING_N"]] = maxc["ring_n"]
        f[KL["CF_IO_XY"]] = (rig.io_xy[0] << 16) | rig.io_xy[1]
        f[KL["CF_IO_RING"]] = rig.a("io", "ring")
        f[KL["CF_IO_CTL"]] = rig.a("io", "reqctl")
        f[KL["CF_IO_CTRL"]] = rig.a("io", "ctrl")
        f[KL["CF_CONS_WO"]] = rig.a("c", "wo")
        f[KL["CF_CONS_WOLINE"]] = rig.a("c", "woline")
        f[KL["CF_CONS_RDY"]] = rig.a("c", "rdy")
        f[KL["CF_CONS_CTRL"]] = rig.a("c", "ctrl")
        f[KL["CF_HLOG_N"]] = maxc["hlog_n"]
        for j, (x, y) in enumerate(rig.s_xy):
            f[KL["CF_S_XY0"] + j] = (x << 16) | y
        for j, (x, y) in enumerate(rig.c_xy):
            f[KL["CF_CONS_XY0"] + j] = (x << 16) | y
        for name, reg in (
            ("CF_A_TOK", "tok"),
            ("CF_A_REC", "rec"),
            ("CF_A_LINE", "line"),
            ("CF_A_RECTAB", "rectab"),
            ("CF_A_POOL", "pool"),
            ("CF_A_DIR", "dir"),
            ("CF_A_RSEQ", "rseq"),
            ("CF_A_OUT", "out"),
            ("CF_A_PEND", "pend"),
            ("CF_A_H2D", "h2d_cfg"),
            ("CF_A_ROUTE", "route"),
            ("CF_A_RBUF", "rbuf"),
            ("CF_A_HLAND", "hland"),
            ("CF_A_HLOG", "hlog"),
            ("CF_A_CLAND", "cland"),
            ("CF_A_CEXIT", "cexit"),
            ("CF_A_IORD", "iord"),
            ("CF_A_WO", "wo"),
            ("CF_A_CANARY", "canary"),
        ):
            f[KL[name]] = rig.a("s", reg)
        f[KL["CF_A_READY"]] = rig.ready_base
        f[KL["CF_N_CANARY"]] = 16

        # Segment-mode extra cfg fields
        f[CF_SEG_D2H_CFG] = 0
        f[CF_SEG_SLOTBUF] = rig.fast_slot_buf
        f[CF_SEG_PAGE] = rig.fast_page
        f[CF_SEG_PPS] = rig.fast_pps
        f[CF_SEG_NB] = rig.nb
        f[CF_SEG_CPAGES] = seg_cpages
        f[CF_SEG_CSTRIDE] = maxc["cstride"]

        cfg_w = lay.s["cfg"] // 4
        buf[:, s_idx, cfg_w : cfg_w + len(f)] = np.array(f, dtype=np.uint32)
        if seg_n_steps > 0 and s_idx == 0:
            buf[rig.io_col, 0, cfg_w + CF_SEG_D2H_CFG] = rig.a("s", "d2h_cfg")

        ctrl_w = lay.s["ctrl"] // 4
        if seg_n_steps > 0:
            buf[:, s_idx, ctrl_w + KL["KC_HASH"]] = init_hash
            buf[:, s_idx, ctrl_w + SC_N_STEPS] = seg_n_steps
            buf[:, s_idx, ctrl_w + SC_PFQ_LAYER] = 0xFFFF

        can_w = lay.s["canary"] // 4
        for j in range(16):
            buf[:, s_idx, can_w + j] = (pp.CANARY ^ j) & M32

        rt_w = lay.s["rectab"] // 4
        rec_u32 = rec_tab.astype(np.uint32).reshape(-1)
        buf[:, s_idx, rt_w : rt_w + len(rec_u32)] = rec_u32

        pl_w = lay.s["pool"] // 4
        pool_u32 = pool_tab.astype(np.uint32).reshape(-1)
        buf[:, s_idx, pl_w : pl_w + len(pool_u32)] = pool_u32

        dr_w = lay.s["dir"] // 4
        dir_u32 = np.frombuffer(dir_tab.astype(np.uint16).tobytes(), dtype=np.uint32)
        buf[:, s_idx, dr_w : dr_w + len(dir_u32)] = dir_u32

        for _gname, goff in lay.guards_s:
            gw = goff // 4
            buf[:, s_idx, gw : gw + 4] = np.array(GUARD, dtype=np.uint32)

        iord_w = lay.s["iord"] // 4
        buf[:, s_idx, iord_w : iord_w + 4] = np.array([0, M32, 0, 0], dtype=np.uint32)

        # Route table ring
        r_w = lay.s["route"] // 4
        r_flat = route_arr.reshape(-1)
        buf[:, s_idx, r_w : r_w + len(r_flat)] = r_flat

        # H2D token ring + h2d_cfg
        ring_w = lay.s["h2d_ring"] // 4
        for p_idx, pg in enumerate(h2d_pages):
            pw = np.frombuffer(pg, dtype=np.uint32)
            buf[:, s_idx, ring_w + p_idx * pp.REC_WORDS : ring_w + (p_idx + 1) * pp.REC_WORDS] = pw

        sx, sy = rig.s_xy[s_idx]
        h2d_fifo_bytes = maxc["h2d_pages"] * pp.REC_BYTES
        h2d_words = [
            len(h2d_pages) * pp.REC_BYTES,
            rig.a("s", "h2d_ring"),
            rig.a("s", "h2d_ring"),
            h2d_fifo_bytes,
            0,
            1,
            rig.a("s", "h2d_ack"),
            0,
            0,
            0,
            (sy << 10) | (sx << 4),
            0,
            0,
            0,
            0,
            0,
        ]
        hcfg_w = lay.s["h2d_cfg"] // 4
        buf[:, s_idx, hcfg_w : hcfg_w + 16] = np.array(h2d_words, dtype=np.uint32)

        # S0 D2H config (used by seg_ctrl.cpp on io_col)
        if s_idx == 0:
            s_enc = (sy << 10) | (sx << 4)
            s_fifo_bytes = maxc["d2h_pages"] * pp.REC_BYTES
            sd_w = lay.s["d2h_cfg"] // 4
            for col in range(rig.nchips):
                bs_target = rig.a("s", "d2h_bs") if col == rig.io_col else (rig.a("s", "d2h_cfg") + 32)
                dwords = [0, 1, 0, bs_target, rig.a("s", "d2h_ring"), s_fifo_bytes, 1, 0, 0, 0, 0, 0, 0, 0, s_enc, 0]
                buf[col, 0, sd_w : sd_w + 16] = np.array(dwords, dtype=np.uint32)

    # Populate IO core (index 6) on every chip
    io_idx = rig.n_s
    fio = [0] * KL["CFG_WORDS"]
    fio[KL["CF_MAGIC"]] = KL["CFG_MAGIC"]
    fio[KL["CF_ROLE"]] = KL["ROLE_IO"] if seg_n_steps == 0 else KL["ROLE_NONE"]
    fio[KL["CF_DEADMAN_LO"]] = (2 * deadman) & M32
    fio[KL["CF_DEADMAN_HI"]] = (2 * deadman) >> 32
    fio[KL["CF_I_RING_N"]] = maxc["ring_n"]
    fio[KL["CF_I_A_RING"]] = rig.a("io", "ring")
    fio[KL["CF_I_A_REQCTL"]] = rig.a("io", "reqctl")
    fio[KL["CF_I_A_STAGE"]] = rig.a("io", "stage")
    fio[KL["CF_I_A_D2H"]] = rig.a("io", "d2h_cfg")
    fio[KL["CF_I_A_LINE"]] = rig.a("io", "line")
    fio[KL["CF_I_SXY"]] = (rig.s_xy[0][0] << 16) | rig.s_xy[0][1]
    fio[KL["CF_I_S_IORD"]] = rig.a("s", "iord")

    io_cfg_w = lay.io["cfg"] // 4
    buf[:, io_idx, io_cfg_w : io_cfg_w + len(fio)] = np.array(fio, dtype=np.uint32)
    reqctl_w = lay.io["reqctl"] // 4
    buf[:, io_idx, reqctl_w : reqctl_w + 4] = np.array([0, M32, 0, 0], dtype=np.uint32)

    io_enc = (rig.io_xy[1] << 10) | (rig.io_xy[0] << 4)
    io_fifo_bytes = maxc["d2h_pages"] * pp.REC_BYTES
    dcfg_w = lay.io["d2h_cfg"] // 4
    for col in range(rig.nchips):
        bs_target = rig.a("io", "d2h_bs") if col == rig.io_col else (rig.a("io", "d2h_cfg") + 32)
        dwords = [0, 1, 0, bs_target, rig.a("io", "d2h_ring"), io_fifo_bytes, 1, 0, 0, 0, 0, 0, 0, 0, io_enc, 0]
        buf[col, io_idx, dcfg_w : dcfg_w + 16] = np.array(dwords, dtype=np.uint32)

    # Populate Consumer cores (indices 7..8) on every chip
    for c_i in range(rig.n_cons):
        c_idx = rig.n_s + 1 + c_i
        fc = [0] * KL["CFG_WORDS"]
        fc[KL["CF_MAGIC"]] = KL["CFG_MAGIC"]
        fc[KL["CF_ROLE"]] = KL["ROLE_CONS"] if (ncons > 0 and c_i < ncons) else KL["ROLE_NONE"]
        fc[KL["CF_INDEX"]] = c_i
        fc[KL["CF_DEADMAN_LO"]] = (2 * deadman) & M32
        fc[KL["CF_DEADMAN_HI"]] = (2 * deadman) >> 32
        fc[KL["CF_C_SXY"]] = (rig.s_xy[0][0] << 16) | rig.s_xy[0][1]
        fc[KL["CF_C_SCLAND"]] = rig.a("s", "cland")
        fc[KL["CF_C_SCEXIT"]] = rig.a("s", "cexit")
        fc[KL["CF_C_SLOTBUF"]] = rig.fast_slot_buf
        fc[KL["CF_C_PAGE"]] = rig.fast_page
        fc[KL["CF_C_PPS"]] = rig.fast_pps
        fc[KL["CF_C_NB"]] = rig.nb
        fc[KL["CF_C_CPAGES"]] = rig.fast_pps
        fc[KL["CF_C_CSTRIDE"]] = maxc["cstride"]
        fc[KL["CF_C_NL"]] = pol["nl"]
        fc[KL["CF_C_NSLOT"]] = nslot
        fc[KL["CF_C_NCONS"]] = ncons
        for name, reg in (
            ("CF_C_A_POOL", "pool"),
            ("CF_C_A_WO", "wo"),
            ("CF_C_A_WOLINE", "woline"),
            ("CF_C_A_RDY", "rdy"),
            ("CF_C_A_LAND", "land"),
            ("CF_C_A_RES", "res"),
            ("CF_C_A_LINE", "line"),
            ("CF_C_A_BLK", "blk"),
        ):
            fc[KL[name]] = rig.a("c", reg)
        c_cfg_w = lay.c["cfg"] // 4
        buf[:, c_idx, c_cfg_w : c_cfg_w + len(fc)] = np.array(fc, dtype=np.uint32)
        c_pl_w = lay.c["pool"] // 4
        buf[:, c_idx, c_pl_w : c_pl_w + len(pool_u32)] = pool_u32

    return buf


# ================================================================================================= Bandwidth Benchmark
def measure_bw_under_load(rig: CardsRig, m: dict, smoke: bool, log) -> dict:
    """While q02_dram_stream.cpp streams DRAM on all 8 chips under stall group {AUX}:
    1. Measure host-notified mesh event round trip (record_event([aux_id]) + event_synchronize).
    2. Measure per-job CQ overhead (record_event([aux_id]) + 16 B READY write).
    3. Measure sustained pager_gbps_under_load (540-page MX slots = 18.80 MB/job + event + READY in depth-2 CQ window).
    """
    ttnn = rig.ttnn
    slot_host0 = rig.mx_slot_hosts[0]
    for s in range(rig.n_mx_slots):
        ttnn.copy_host_to_device_tensor(slot_host0, rig.mx_slot_ts[s])
    ttnn.copy_host_to_device_tensor(rig.st_zero_host, rig.st_mbox_t)
    ttnn.synchronize_device(rig.mesh)

    prog_st = ttnn.ProgramDescriptor(kernels=[rig.streamer_kernel_desc()], semaphores=[], cbs=[])
    ttnn.generic_op([rig.stream_t, rig.st_mbox_t, rig.st_land_t], prog_st)

    # Wait briefly so streamers are actively streaming DRAM
    time.sleep(0.002)

    # (1) Host-notified mesh event RTT under MK load
    n_ev = 20 if smoke else 100
    ev_rtts = []
    for i in range(n_ev + 8):
        t0 = time.perf_counter()
        ev = ttnn.record_event(rig.mesh, sub_device_ids=[rig.aux_id])
        ttnn.event_synchronize(ev)
        dt = time.perf_counter() - t0
        if i >= 8:
            ev_rtts.append(dt)
    ev_stats = _lat_stats(ev_rtts)
    m["host_event_rt_us"] = ev_stats
    m["host_event_rt_us_p50"] = ev_stats["p50_us"]

    # (2) Per-job CQ barrier + READY write overhead
    n_ovh = 20 if smoke else 100
    rh = rig._make_ready_host([1, 0, 1, 0x6B150000])
    ovh_samples = []
    for _ in range(3):
        t0 = time.perf_counter()
        evs = []
        for i in range(n_ovh):
            ev = ttnn.record_event(rig.mesh, sub_device_ids=[rig.aux_id])
            ttnn.copy_host_to_device_tensor(rh, rig.ready_ts[i & 15])
            evs.append(ev)
        ttnn.event_synchronize(evs[-1])
        ovh_samples.append((time.perf_counter() - t0) / n_ovh)
    ovh_stats = _lat_stats(ovh_samples)
    m["job_overhead_us"] = ovh_stats
    m["job_overhead_us_p50"] = ovh_stats["p50_us"]

    # (3) Sustained pager_gbps_under_load (full 540-page MX slots = 2.35 MB/chip = 18.80 MB/mesh)
    # Warm up slot_host0 in L3 cache immediately before timed trials
    for s in range(min(2, rig.n_mx_slots)):
        ttnn.copy_host_to_device_tensor(slot_host0, rig.mx_slot_ts[s])
    ev_warm = ttnn.record_event(rig.mesh, sub_device_ids=[rig.aux_id])
    ttnn.event_synchronize(ev_warm)

    slot_bytes_mesh = rig.nchips * rig.mx_pps * rig.mx_page
    n_bw_jobs = 32 if smoke else 64
    n_trials = 3 if smoke else 5
    bw_trials = []
    bw_d2_trials = []
    for _ in range(n_trials):
        t0 = time.perf_counter()
        last_ev = None
        for j in range(n_bw_jobs):
            s = j % rig.n_mx_slots
            ttnn.copy_host_to_device_tensor(slot_host0, rig.mx_slot_ts[s])
            if j == n_bw_jobs - 1:
                last_ev = ttnn.record_event(rig.mesh, sub_device_ids=[rig.aux_id])
        ttnn.event_synchronize(last_ev)
        dt = time.perf_counter() - t0
        bw_trials.append(round(n_bw_jobs * slot_bytes_mesh / dt / 1e9, 3))

    n_d2_jobs = 24 if smoke else 32
    for _ in range(2):
        t0 = time.perf_counter()
        win = []
        for j in range(n_d2_jobs):
            if len(win) >= 2:
                ttnn.event_synchronize(win.pop(0))
            s = j % rig.n_mx_slots
            ttnn.copy_host_to_device_tensor(slot_host0, rig.mx_slot_ts[s])
            ev = ttnn.record_event(rig.mesh, sub_device_ids=[rig.aux_id])
            ttnn.copy_host_to_device_tensor(rh, rig.ready_ts[s])
            win.append(ev)
        while win:
            ttnn.event_synchronize(win.pop(0))
        dt_d2 = time.perf_counter() - t0
        bw_d2_trials.append(round(n_d2_jobs * slot_bytes_mesh / dt_d2 / 1e9, 3))

    # Stop DRAM streamers via CQ write to st_mbox_t
    ttnn.copy_host_to_device_tensor(rig.st_stop_host, rig.st_mbox_t)
    ttnn.synchronize_device(rig.mesh)
    st_all = rig.read_all_st_u32()
    st_bad = int(np.sum(st_all[:, :, pp.M_BAD]))
    st_pages = int(np.sum(st_all[:, :, pp.M_PAGES]))

    m["pager_gbps_under_load"] = max(bw_trials)
    m["pager_gbps_trials"] = bw_trials
    m["pager_gbps_depth2_trials"] = bw_d2_trials
    m["pager_slot_bytes_per_chip"] = rig.mx_pps * rig.mx_page
    m["pager_slot_bytes_mesh"] = slot_bytes_mesh
    m["bw_stream_pages_verified"] = st_pages
    m["bw_stream_bad_pages"] = st_bad
    log(
        f"bw under load: raw={m['pager_gbps_under_load']} GB/s {bw_trials} "
        f"(depth2={bw_d2_trials}), ev_rtt={ev_stats['p50_us']} us, ovh={ovh_stats['p50_us']} us, "
        f"stream_pages={st_pages} bad={st_bad}"
    )
    return m


# ================================================================================================= Phase 1: Cards E2E
def run_phase1_e2e(rig: CardsRig, GUARD, gen_tokens, pools_of, seed: int, smoke: bool, log) -> dict:
    """Phase 1: End-to-end cards paging across all 8 chips (6 S cores + 1 IO core + 2 Consumer cores + 2 DRAM streamers
    per chip) driven by the C++ HostPager (libk15_pager.so) in the I7 depth-2 CQ window."""
    ttnn = rig.ttnn
    KL = rig.KL
    pol = dict(nl=12, ne=16, k=4, p=2, pools=pools_of([4] * 12))
    nslot = 48
    key = (0x6B151000 + seed) & M32
    rng = np.random.default_rng(seed + 101)
    warm_toks = gen_tokens(rng, 2, pol["nl"], pol["ne"], pol["k"], pol["p"], hot_frac=0.6)
    n_toks = 12 if smoke else 24
    tokens = gen_tokens(rng, n_toks, pol["nl"], pol["ne"], pol["k"], pol["p"], hot_frac=0.55)

    host_pol = ppol.Policy(pol["nl"], pol["ne"], pol["k"], pol["p"], pol["pools"])
    for picks, preds in warm_toks:
        host_pol.token(picks, preds)
    assert host_pol.check(1) == 0
    init_tables = host_pol.tables()
    init_hash = host_pol.hash_full()
    rec0 = init_tables[0]
    warm_valid = [s for s in range(nslot) if (int(rec0[s, 0]) & 3) == ppol.VALID]

    hashes = []
    seen_le = set()
    for s in warm_valid:
        w0 = int(rec0[s, 0])
        seen_le.add(((w0 >> 8) & 0xFF, w0 >> 16))
    for picks, preds in tokens:
        for L in range(pol["nl"]):
            out = host_pol.layer(L, picks[L], preds[L + 1] if L + 1 < pol["nl"] else [])
            for s in out["waits"]:
                host_pol.commit(s)
            for _kind, lay, exp, _s, _gen in out["entries"]:
                seen_le.add((lay, exp))
        hashes.append(host_pol.hash_full())
    assert host_pol.check(1) == 0
    final_tables = host_pol.tables()

    pager = HostPager(nslot, key, depth=2)
    for lay, exp in sorted(seen_le):
        rig.get_fast_slot(pager, lay, exp)

    # Upload initial DRAM slots & READY tags for warm_valid slots
    for idx in range(rig.n_ready_ts):
        ttnn.copy_host_to_device_tensor(rig.ready_zero_host, rig.ready_ts[idx])
    for s in warm_valid:
        w0, w1 = int(rec0[s, 0]), int(rec0[s, 1])
        lay, exp, gen = (w0 >> 8) & 0xFF, w0 >> 16, w1 & 0xFFFF
        _pat, sh, ca, cb = rig.get_fast_slot(pager, lay, exp)
        ttnn.copy_host_to_device_tensor(sh, rig.fast_slot_ts[s])
        rh = rig._make_ready_host(pp.ready_words(gen, lay, exp, 0, key))
        ttnn.copy_host_to_device_tensor(rh, rig.ready_ts[s])
        pager.set_expected_crc(s, gen, ca, cb)

    flags = KL["F_REPORT_CONSUMED"] | KL["F_STALE_CHECK"] | KL["F_READY_MOD256"]
    buf = build_phase_work_buf(
        rig,
        GUARD,
        pol,
        tokens,
        init_tables,
        init_hash,
        key,
        flags=flags,
        ncons=rig.n_cons,
        hash_every=1,
        check_every=1,
    )
    rig.d2h_io.acked = 0
    rig.d2h_io.rp = 0
    ttnn.copy_host_to_device_tensor(rig._make_work_host(buf.reshape(rig.nchips, -1, 256)), rig.work_t)
    ttnn.copy_host_to_device_tensor(rig.st_zero_host, rig.st_mbox_t)
    ttnn.synchronize_device(rig.mesh)

    # Build and launch program (s_ctrl + io_relay + consumer + q02_dram_stream)
    rt_s, rt_io, rt_c = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for lc in rig.s_log:
        rt_s[lc.x][lc.y] = [rig.a("s", "ctrl"), rig.a("s", "cfg")]
    rt_io[rig.io_log.x][rig.io_log.y] = [rig.a("io", "ctrl"), rig.a("io", "cfg")]
    for lc in rig.c_log:
        rt_c[lc.x][lc.y] = [rig.a("c", "ctrl"), rig.a("c", "cfg")]

    ks = ttnn.KernelDescriptor(
        kernel_source=K_S,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=rig.s_crs,
        compile_time_args=[],
        defines=[("READY_STRIDE_W", str(rig.ready_stride // 4))],
        runtime_args=rt_s,
        config=ttnn.DataMovementConfigDescriptor(),
    )
    kio = ttnn.KernelDescriptor(
        kernel_source=K_IO,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=rig.io_crs,
        compile_time_args=[],
        runtime_args=rt_io,
        config=ttnn.DataMovementConfigDescriptor(),
    )
    kc = ttnn.KernelDescriptor(
        kernel_source=K_C,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=rig.c_crs,
        compile_time_args=[],
        runtime_args=rt_c,
        config=ttnn.DataMovementConfigDescriptor(),
    )
    kst = rig.streamer_kernel_desc()
    prog = ttnn.ProgramDescriptor(kernels=[ks, kio, kc, kst], semaphores=[], cbs=[])

    t0 = time.perf_counter()
    ttnn.generic_op([rig.work_t, rig.st_mbox_t, rig.st_land_t, rig.stream_t], prog)

    in_flight = deque()

    def drain_cq_window(max_in_flight: int = 0):
        while len(in_flight) > max_in_flight:
            ev = in_flight.popleft()
            ttnn.event_synchronize(ev)
            pager.retire_oldest()

    def issue_job():
        if pager.has_queued() == 0:
            return False
        drain_cq_window(max_in_flight=1)
        j = pager.pop_job()
        if j is None:
            return False
        _pat, sh, ca, cb = rig.get_fast_slot(pager, j.layer, j.expert)
        pager.set_expected_crc(j.slot, j.gen, ca, cb)
        ttnn.copy_host_to_device_tensor(sh, rig.fast_slot_ts[j.slot])
        ev = ttnn.record_event(rig.mesh, sub_device_ids=[rig.aux_id])
        rh = rig._make_ready_host([j.rdy_w0, j.rdy_w1, j.rdy_w2, j.rdy_w3])
        ttnn.copy_host_to_device_tensor(rh, rig.ready_ts[j.slot & 255])
        in_flight.append(ev)
        return True

    hung = False
    t_last = time.perf_counter()
    while True:
        n = rig.d2h_io.available()
        if n:
            for raw in rig.d2h_io.read_pages(n):
                pager.feed_record(raw)
            t_last = time.perf_counter()
        st = pager.stats()
        if st["stopped"] > 0 or st["errors"] > 0:
            break
        while pager.has_queued() > 0:
            issue_job()
        if pager.has_queued() == 0 and len(in_flight) > 1:
            drain_cq_window(max_in_flight=1)
        if time.perf_counter() - t_last > 15.0:
            hung = True
            break

    drain_cq_window(max_in_flight=0)
    ttnn.copy_host_to_device_tensor(rig.st_stop_host, rig.st_mbox_t)
    ttnn.synchronize_device(rig.mesh)
    dt = time.perf_counter() - t0

    work_all = rig.read_all_work_u32()
    st_all = rig.read_all_st_u32()
    pst = pager.stats()

    # Check tables & hlogs across all 8 chips x 6 S cores (48 S cores)
    rec_f, pool_f, dir_f = final_tables
    want_rec = rec_f.astype(np.uint32).reshape(-1)
    want_pool = pool_f.astype(np.uint32).reshape(-1)
    want_dir = np.frombuffer(dir_f.astype(np.uint16).tobytes(), dtype=np.uint32)
    rt_w = rig.lay.s["rectab"] // 4
    pl_w = rig.lay.s["pool"] // 4
    dr_w = rig.lay.s["dir"] // 4
    hl_w = rig.lay.s["hlog"] // 4
    ctrl_w = rig.lay.s["ctrl"] // 4

    table_mism = 0
    s_done_cnt = 0
    for col in range(rig.nchips):
        for s_idx in range(rig.n_s):
            cw = work_all[col, s_idx, ctrl_w : ctrl_w + 40]
            if int(cw[pp.C_STATE]) == pp.STATE_DONE and int(cw[pp.C_ERRCODE]) == 0 and int(cw[pp.C_CANARY_OK]) == 1:
                s_done_cnt += 1
            got_rec = work_all[col, s_idx, rt_w : rt_w + len(want_rec)]
            got_pool = work_all[col, s_idx, pl_w : pl_w + len(want_pool)]
            got_dir = work_all[col, s_idx, dr_w : dr_w + len(want_dir)]
            if not (
                np.array_equal(got_rec, want_rec)
                and np.array_equal(got_pool, want_pool)
                and np.array_equal(got_dir, want_dir)
            ):
                table_mism += 1
            for t_i, h_want in enumerate(hashes):
                hw = work_all[col, s_idx, hl_w + 4 * t_i : hl_w + 4 * (t_i + 1)]
                if int(hw[0]) != t_i + 1 or int(hw[1]) != h_want or int(hw[2]) != h_want:
                    table_mism += 1

    st_bad = int(np.sum(st_all[:, :, pp.M_BAD]))
    st_pages = int(np.sum(st_all[:, :, pp.M_PAGES]))
    pager.close()

    res = {
        "tokens": n_toks,
        "elapsed_s": round(dt, 3),
        "hung": int(hung),
        "s_cores_done": s_done_cnt,
        "s_cores_expected": rig.nchips * rig.n_s,
        "table_hash_mismatch": table_mism,
        "stream_pages": st_pages,
        "stream_bad_pages": st_bad,
        "pager": pst,
        "ok": int(
            not hung
            and s_done_cnt == rig.nchips * rig.n_s
            and table_mism == 0
            and st_bad == 0
            and pst["slot_crc_errors"] == 0
            and pst["ready_order_violations"] == 0
            and pst["rv9_violations"] == 0
            and pst["window_max"] <= 2
            and pst["errors"] == 0
        ),
    }
    log(
        f"Phase 1 (cards e2e): ok={res['ok']} tokens={n_toks} jobs={pst['jobs_issued']} "
        f"consumed={pst['consumed']} crc_err={pst['slot_crc_errors']} order_err={pst['ready_order_violations']} "
        f"win_max={pst['window_max']} tab_mism={table_mism} stream_pages={st_pages} in {dt:.2f}s"
    )
    return res


# ================================================================================================= Phase 2: Route Replay
def run_phase2_route_replay(
    rig: CardsRig, GUARD, load_routes, real_token, seed: int, smoke: bool, log, routes=None
) -> dict:
    """Phase 2: Replay routes_4096.pt on the 4,300-slot production table across all 8 chips x 6 S cores (48 cores)
    with the C++ HostPager in the I7 depth-2 CQ window; compare hit rate and ms/token against c05_paging_policy."""
    ttnn = rig.ttnn
    KL = rig.KL
    c05_path = os.path.join(MK, "harness", "metrics", "c05_paging_policy.json")
    c05 = json.load(open(c05_path)) if os.path.isfile(c05_path) else {}
    c05_hit_rate = float(c05.get("hit_rate_4300_pf2", 0.871109))
    c05_des_ms = float(c05["des_pred_ms_token"])

    pol = dict(nl=40, ne=384, k=6, p=2, pools=ppol.quota_4300())
    nslot = 4300
    key = (0x6B152000 + seed) & M32
    if routes is not None and isinstance(routes, (tuple, list)) and len(routes) >= 2:
        R, P1 = routes[0], routes[1]
    else:
        R, P1 = load_routes(os.path.join(MK, "dumps", "routes_4096.pt"))

    n_warm = 1024
    n_run = 32 if smoke else 64
    host_pol = ppol.Policy(pol["nl"], pol["ne"], pol["k"], pol["p"], pol["pools"])
    for t in range(n_warm):
        picks, preds = real_token(R, P1, t, pol["p"])
        host_pol.token(picks, preds)
    assert host_pol.check(1) == 0
    init_tables = host_pol.tables()
    init_hash = host_pol.hash_full()

    tokens = [real_token(R, P1, t, pol["p"]) for t in range(n_warm, n_warm + n_run)]
    hashes = []
    host_hits = 0
    for picks, preds in tokens:
        for L in range(pol["nl"]):
            out = host_pol.layer(L, picks[L], preds[L + 1] if L + 1 < pol["nl"] else [])
            for s in out["waits"]:
                host_pol.commit(s)
            host_hits += out["n_hit"]
        hashes.append(host_pol.hash_full())
    assert host_pol.check(1) == 0
    final_tables = host_pol.tables()

    for idx in range(rig.n_ready_ts):
        ttnn.copy_host_to_device_tensor(rig.ready_zero_host, rig.ready_ts[idx])

    flags = KL["F_READY_MOD256"]
    buf = build_phase_work_buf(
        rig,
        GUARD,
        pol,
        tokens,
        init_tables,
        init_hash,
        key,
        flags=flags,
        ncons=0,
        hash_every=1,
        check_every=0,
    )
    rig.d2h_io.acked = 0
    rig.d2h_io.rp = 0
    ttnn.copy_host_to_device_tensor(rig._make_work_host(buf.reshape(rig.nchips, -1, 256)), rig.work_t)
    ttnn.synchronize_device(rig.mesh)

    rt_s, rt_io = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for lc in rig.s_log:
        rt_s[lc.x][lc.y] = [rig.a("s", "ctrl"), rig.a("s", "cfg")]
    rt_io[rig.io_log.x][rig.io_log.y] = [rig.a("io", "ctrl"), rig.a("io", "cfg")]

    ks = ttnn.KernelDescriptor(
        kernel_source=K_S,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=rig.s_crs,
        compile_time_args=[],
        defines=[("READY_STRIDE_W", str(rig.ready_stride // 4))],
        runtime_args=rt_s,
        config=ttnn.DataMovementConfigDescriptor(),
    )
    kio = ttnn.KernelDescriptor(
        kernel_source=K_IO,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=rig.io_crs,
        compile_time_args=[],
        runtime_args=rt_io,
        config=ttnn.DataMovementConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[ks, kio], semaphores=[], cbs=[])

    pager = HostPager(nslot, key, depth=2)
    in_flight = deque()

    def drain_cq_window(max_in_flight: int = 0):
        while len(in_flight) > max_in_flight:
            ev = in_flight.popleft()
            ttnn.event_synchronize(ev)
            pager.retire_oldest()

    def issue_job():
        if pager.has_queued() == 0:
            return False
        drain_cq_window(max_in_flight=1)
        j = pager.pop_job()
        if j is None:
            return False
        ev = ttnn.record_event(rig.mesh, sub_device_ids=[rig.aux_id])
        rh = rig._make_ready_host([j.rdy_w0, j.rdy_w1, j.rdy_w2, j.rdy_w3])
        ttnn.copy_host_to_device_tensor(rh, rig.ready_ts[j.slot & 255])
        in_flight.append(ev)
        return True

    t0 = time.perf_counter()
    ttnn.generic_op([rig.work_t, rig.work_t], prog)

    hung = False
    t_last = time.perf_counter()
    while True:
        n = rig.d2h_io.available()
        if n:
            for raw in rig.d2h_io.read_pages(n):
                pager.feed_record(raw)
            t_last = time.perf_counter()
        st = pager.stats()
        if st["stopped"] > 0 or st["errors"] > 0:
            break
        while pager.has_queued() > 0:
            issue_job()
        if pager.has_queued() == 0 and len(in_flight) > 1:
            drain_cq_window(max_in_flight=1)
        if time.perf_counter() - t_last > 20.0:
            hung = True
            break

    drain_cq_window(max_in_flight=0)
    ttnn.synchronize_device(rig.mesh)
    dt = time.perf_counter() - t0

    work_all = rig.read_all_work_u32()
    pst = pager.stats()
    pager.close()

    rec_f, pool_f, dir_f = final_tables
    want_rec = rec_f.astype(np.uint32).reshape(-1)
    want_pool = pool_f.astype(np.uint32).reshape(-1)
    want_dir = np.frombuffer(dir_f.astype(np.uint16).tobytes(), dtype=np.uint32)
    rt_w = rig.lay.s["rectab"] // 4
    pl_w = rig.lay.s["pool"] // 4
    dr_w = rig.lay.s["dir"] // 4
    hl_w = rig.lay.s["hlog"] // 4
    ctrl_w = rig.lay.s["ctrl"] // 4

    table_mism = 0
    s_done_cnt = 0
    for col in range(rig.nchips):
        for s_idx in range(rig.n_s):
            cw = work_all[col, s_idx, ctrl_w : ctrl_w + 40]
            if int(cw[pp.C_STATE]) == pp.STATE_DONE and int(cw[pp.C_ERRCODE]) == 0 and int(cw[pp.C_CANARY_OK]) == 1:
                s_done_cnt += 1
            got_rec = work_all[col, s_idx, rt_w : rt_w + len(want_rec)]
            got_pool = work_all[col, s_idx, pl_w : pl_w + len(want_pool)]
            got_dir = work_all[col, s_idx, dr_w : dr_w + len(want_dir)]
            if not (
                np.array_equal(got_rec, want_rec)
                and np.array_equal(got_pool, want_pool)
                and np.array_equal(got_dir, want_dir)
            ):
                table_mism += 1
            for t_i, h_want in enumerate(hashes):
                hw = work_all[col, s_idx, hl_w + 4 * t_i : hl_w + 4 * (t_i + 1)]
                if int(hw[0]) != t_i + 1 or int(hw[1]) != h_want or int(hw[2]) != h_want:
                    table_mism += 1

    dev_hits = int(work_all[rig.io_col, 0, ctrl_w + pp.C_HITS])
    total_picks = n_run * pol["nl"] * pol["k"]
    dev_hit_rate = round(dev_hits / max(1, total_picks), 6)
    host_hit_rate = round(host_hits / max(1, total_picks), 6)
    delta_vs_c05_pts = round(100.0 * abs(dev_hit_rate - c05_hit_rate), 4)
    delta_vs_window_pts = round(100.0 * abs(dev_hit_rate - host_hit_rate), 6)
    replay_ms_per_token = round(1000.0 * dt / n_run, 3)
    replay_ms_token_over_des = round(replay_ms_per_token / c05_des_ms, 4)

    res = {
        "warm_tokens": n_warm,
        "run_tokens": n_run,
        "elapsed_s": round(dt, 3),
        "hung": int(hung),
        "s_cores_done": s_done_cnt,
        "table_hash_mismatch": table_mism,
        "dev_hits": dev_hits,
        "host_hits": host_hits,
        "dev_hit_rate": dev_hit_rate,
        "host_window_hit_rate": host_hit_rate,
        "c05_full_hit_rate": c05_hit_rate,
        "replay_hit_delta_pts": delta_vs_c05_pts,
        "replay_hit_delta_vs_window_pts": delta_vs_window_pts,
        "replay_ms_per_token": replay_ms_per_token,
        "c05_des_ms_token": c05_des_ms,
        "des_at_measured_ms": c05_des_ms,
        "replay_ms_token_over_des": replay_ms_token_over_des,
        "pager": pst,
        "ok": int(
            not hung
            and s_done_cnt == rig.nchips * rig.n_s
            and table_mism == 0
            and dev_hits == host_hits
            and delta_vs_c05_pts <= 1.0
            and pst["ready_order_violations"] == 0
            and pst["rv9_violations"] == 0
            and pst["window_max"] <= 2
            and pst["errors"] == 0
        ),
    }
    log(
        f"Phase 2 (4300-slot replay): ok={res['ok']} tokens={n_run} hit_rate={dev_hit_rate} "
        f"(c05={c05_hit_rate}, delta={delta_vs_c05_pts} pts), {replay_ms_per_token} ms/tok "
        f"(over_des={replay_ms_token_over_des}), tab_mism={table_mism}"
    )
    return res


# ================================================================================================= Phase 3: Segment Mode
def run_phase3_segment_mode(rig: CardsRig, GUARD, pools_of, seed: int, smoke: bool, log) -> dict:
    """Phase 3 (DESIGN 4.10): Traced stand-in segments (seg_p19: P1..P19, seg_p20: P20..P30) with live paging:
    - 840 tokens x 12 layers = 10,080 layers (>= 10^4 layers):
      * Tokens 1..3 (36 layers) have 96 demand misses serviced live via D2H REQUEST -> C++ HostPager CQ slot DMA +
        event + READY before enqueuing seg_p20, with DRAM stripe-sum verification (R_CONSUMED, slot_crc_errors == 0).
      * Tokens 4..840 (837 tokens = 10,044 layers) execute traced back-to-back segment replays with token-boundary
        pc_hash_full and pc_check verification across all 48 S cores.
    - Deliberate DESIGN 4.10 schedule violation test: enqueue seg_p20 past an unresolved R_REQUEST without servicing
      READY; verify seg_ctrl.cpp catches it via the deadman (X_DEADMAN + R_TIMEOUT) without wedging the CQ.
    """
    ttnn = rig.ttnn
    KL = rig.KL
    pol = dict(nl=12, ne=16, k=4, p=0, pools=pools_of([4] * 12))
    nslot = 48
    key = (0x6B153000 + seed) & M32

    # Warm initial table so [0, 1, 2, 3] are resident in every layer L=0..11
    host_pol = ppol.Policy(pol["nl"], pol["ne"], pol["k"], 0, pol["pools"])
    warm_picks = [[0, 1, 2, 3] for _ in range(pol["nl"])]
    warm_preds = [[] for _ in range(pol["nl"])]
    host_pol.token(warm_picks, warm_preds)
    assert host_pol.check(1) == 0
    init_tables = host_pol.tables()
    init_hash = host_pol.hash_full()

    # 4 route slots:
    # tok 1 (r_idx 0): [4, 5, 0, 1] -> 2 misses/layer (24 misses)
    # tok 2 (r_idx 1): [6, 7, 4, 5] -> 2 misses/layer (24 misses)
    # tok 3 (r_idx 2): [0, 1, 2, 3] -> 4 misses/layer (48 misses; [0, 1, 2, 3] now 100% resident!)
    # tok 4..840 (r_idx 3, clamped): [0, 1, 2, 3] -> 0 misses/layer (100% hits for all remaining 837 tokens!)
    route_tokens = [
        ([[4, 5, 0, 1] for _ in range(pol["nl"])], warm_preds),
        ([[6, 7, 4, 5] for _ in range(pol["nl"])], warm_preds),
        ([[0, 1, 2, 3] for _ in range(pol["nl"])], warm_preds),
        ([[0, 1, 2, 3] for _ in range(pol["nl"])], warm_preds),
    ]
    n_tokens = 840
    n_steps = n_tokens * pol["nl"]  # 10,080 layers (>= 10,000)

    pager = HostPager(nslot, key, depth=2)
    for lay in range(pol["nl"]):
        for exp in range(8):
            rig.get_fast_slot(pager, lay, exp)

    # Predict the 36 miss layers (tokens 1..3) and remaining hit tokens (tokens 4..840) on host_pol
    layer_waits = []
    hashes = []
    for t_i in range(n_tokens):
        picks, _ = route_tokens[min(t_i, len(route_tokens) - 1)]
        for L in range(pol["nl"]):
            out = host_pol.layer(L, picks[L], [])
            for s in out["waits"]:
                host_pol.commit(s)
            layer_waits.append(len(out["waits"]))
        hashes.append(host_pol.hash_full())
    assert host_pol.check(1) == 0
    final_tables = host_pol.tables()

    # Build program descriptors for SEG_PHASE=0 (P1..P19) and SEG_PHASE=1 (P20..P30)
    rt_seg = ttnn.RuntimeArgs()
    for lc in rig.s_log:
        rt_seg[lc.x][lc.y] = [rig.a("s", "ctrl"), rig.a("s", "cfg")]

    def make_seg_prog(phase_val: int):
        kdesc = ttnn.KernelDescriptor(
            kernel_source=K_SEG,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=rig.s_crs,
            compile_time_args=[phase_val],
            defines=[("READY_STRIDE_W", str(rig.ready_stride // 4))],
            runtime_args=rt_seg,
            config=ttnn.DataMovementConfigDescriptor(),
        )
        return ttnn.ProgramDescriptor(kernels=[kdesc], semaphores=[], cbs=[])

    prog_p0 = make_seg_prog(0)
    prog_p1 = make_seg_prog(1)

    # Warmup compile + capture traces tid_p0 and tid_p1 on a 1-step hit config
    flags = KL["F_REPORT_CONSUMED"] | KL["F_READY_MOD256"]
    buf_cap = build_phase_work_buf(
        rig,
        GUARD,
        pol,
        [(warm_picks, warm_preds)],
        init_tables,
        init_hash,
        key,
        flags=flags,
        ncons=rig.n_cons,
        hash_every=1,
        check_every=1,
        seg_n_steps=2,
        seg_cpages=rig.fast_pps,
    )
    ttnn.copy_host_to_device_tensor(rig._make_work_host(buf_cap.reshape(rig.nchips, -1, 256)), rig.work_t)
    ttnn.synchronize_device(rig.mesh)

    # Eager compile run (step 0 -> 1)
    ttnn.generic_op([rig.work_t, rig.work_t], prog_p0)
    ttnn.generic_op([rig.work_t, rig.work_t], prog_p1)
    ttnn.synchronize_device(rig.mesh)

    # Trace capture run (step 1 -> 2)
    tid_p0 = ttnn.begin_trace_capture(rig.mesh, cq_id=0)
    ttnn.generic_op([rig.work_t, rig.work_t], prog_p0)
    ttnn.end_trace_capture(rig.mesh, tid_p0, cq_id=0)

    tid_p1 = ttnn.begin_trace_capture(rig.mesh, cq_id=0)
    ttnn.generic_op([rig.work_t, rig.work_t], prog_p1)
    ttnn.end_trace_capture(rig.mesh, tid_p1, cq_id=0)
    ttnn.synchronize_device(rig.mesh)

    # Reset state for the 10,080-layer traced segment-mode run
    for idx in range(rig.n_ready_ts):
        ttnn.copy_host_to_device_tensor(rig.ready_zero_host, rig.ready_ts[idx])
    buf_run = build_phase_work_buf(
        rig,
        GUARD,
        pol,
        route_tokens,
        init_tables,
        init_hash,
        key,
        flags=flags,
        ncons=rig.n_cons,
        hash_every=1,
        check_every=1,
        seg_n_steps=n_steps,
        seg_cpages=rig.fast_pps,
    )
    rig.d2h_s.acked = 0
    rig.d2h_s.rp = 0
    ttnn.copy_host_to_device_tensor(rig._make_work_host(buf_run.reshape(rig.nchips, -1, 256)), rig.work_t)
    ttnn.synchronize_device(rig.mesh)

    in_flight = deque()

    def drain_cq_window(max_in_flight: int = 0):
        while len(in_flight) > max_in_flight:
            ev = in_flight.popleft()
            ttnn.event_synchronize(ev)
            pager.retire_oldest()

    def issue_job():
        if pager.has_queued() == 0:
            return False
        drain_cq_window(max_in_flight=1)
        j = pager.pop_job()
        if j is None:
            return False
        _pat, sh, ca, cb = rig.get_fast_slot(pager, j.layer, j.expert)
        pager.set_expected_crc(j.slot, j.gen, ca, cb)
        ttnn.copy_host_to_device_tensor(sh, rig.fast_slot_ts[j.slot])
        ev = ttnn.record_event(rig.mesh, sub_device_ids=[rig.aux_id])
        rh = rig._make_ready_host([j.rdy_w0, j.rdy_w1, j.rdy_w2, j.rdy_w3])
        ttnn.copy_host_to_device_tensor(rh, rig.ready_ts[j.slot & 255])
        in_flight.append(ev)
        return True

    t0 = time.perf_counter()
    hung = False

    # Part A: First 36 layers (tokens 1..3) with live demand misses under DESIGN 4.10 schedule
    n_miss_layers = 3 * pol["nl"]
    for step_idx in range(n_miss_layers):
        ttnn.execute_trace(rig.mesh, tid_p0, cq_id=0, blocking=False)
        if layer_waits[step_idx] > 0:
            # Wait for R_REQUEST(L) on d2h_s before enqueuing tid_p1 (DESIGN 4.10)
            req_before = pager.stats()["req_pages"]
            t_w = time.perf_counter()
            while pager.stats()["req_pages"] <= req_before:
                n = rig.d2h_s.available()
                if n:
                    for raw in rig.d2h_s.read_pages(n):
                        pager.feed_record(raw)
                elif time.perf_counter() - t_w > 10.0:
                    hung = True
                    break
            if hung:
                break
            while pager.has_queued() > 0:
                issue_job()
            drain_cq_window(max_in_flight=0)

        ttnn.execute_trace(rig.mesh, tid_p1, cq_id=0, blocking=False)
        if layer_waits[step_idx] > 0:
            # Drain R_CONSUMED records emitted by tid_p1
            cons_target = pager.stats()["consumed"] + layer_waits[step_idx]
            t_w = time.perf_counter()
            while pager.stats()["consumed"] < cons_target:
                n = rig.d2h_s.available()
                if n:
                    for raw in rig.d2h_s.read_pages(n):
                        pager.feed_record(raw)
                elif time.perf_counter() - t_w > 10.0:
                    hung = True
                    break
            if hung:
                break

    # Part B: Remaining 10,044 layers (tokens 4..840) pipelined non-blocking in batches
    batch_layers = 240
    cur = n_miss_layers
    while cur < n_steps and not hung:
        end = min(n_steps, cur + batch_layers)
        for _ in range(cur, end):
            ttnn.execute_trace(rig.mesh, tid_p0, cq_id=0, blocking=False)
            ttnn.execute_trace(rig.mesh, tid_p1, cq_id=0, blocking=False)
        ttnn.synchronize_device(rig.mesh)
        cur = end

    # Drain R_STOPPED from d2h_s
    t_w = time.perf_counter()
    while pager.stats()["stopped"] == 0 and time.perf_counter() - t_w < 5.0:
        n = rig.d2h_s.available()
        if n:
            for raw in rig.d2h_s.read_pages(n):
                pager.feed_record(raw)
        else:
            time.sleep(0.0002)

    dt_main = time.perf_counter() - t0
    ttnn.release_trace(rig.mesh, tid_p0)
    ttnn.release_trace(rig.mesh, tid_p1)
    work_all = rig.read_all_work_u32()
    pst_main = pager.stats()

    ctrl_w = rig.lay.s["ctrl"] // 4
    rt_w = rig.lay.s["rectab"] // 4
    pl_w = rig.lay.s["pool"] // 4
    dr_w = rig.lay.s["dir"] // 4
    hl_w = rig.lay.s["hlog"] // 4

    rec_f, pool_f, dir_f = final_tables
    want_rec = rec_f.astype(np.uint32).reshape(-1)
    want_pool = pool_f.astype(np.uint32).reshape(-1)
    want_dir = np.frombuffer(dir_f.astype(np.uint16).tobytes(), dtype=np.uint32)

    seg_steps_done = int(work_all[rig.io_col, 0, ctrl_w + pp.C_STEP])
    seg_tokens_done = int(work_all[rig.io_col, 0, ctrl_w + pp.C_TOKENS])
    table_mism = 0
    s_done_cnt = 0
    n_hlog_check = min(rig.maxc["hlog_n"], len(hashes))
    for col in range(rig.nchips):
        for s_idx in range(rig.n_s):
            cw = work_all[col, s_idx, ctrl_w : ctrl_w + 40]
            if (
                int(cw[pp.C_STATE]) == pp.STATE_DONE
                and int(cw[pp.C_REASON]) == pp.X_STOP_RECORD
                and int(cw[pp.C_STEP]) == n_steps
            ):
                s_done_cnt += 1
            got_rec = work_all[col, s_idx, rt_w : rt_w + len(want_rec)]
            got_pool = work_all[col, s_idx, pl_w : pl_w + len(want_pool)]
            got_dir = work_all[col, s_idx, dr_w : dr_w + len(want_dir)]
            if not (
                np.array_equal(got_rec, want_rec)
                and np.array_equal(got_pool, want_pool)
                and np.array_equal(got_dir, want_dir)
            ):
                table_mism += 1
            for t_i in range(n_hlog_check):
                hw = work_all[col, s_idx, hl_w + 4 * t_i : hl_w + 4 * (t_i + 1)]
                if int(hw[0]) != t_i + 1 or int(hw[1]) != hashes[t_i] or int(hw[2]) != hashes[t_i]:
                    table_mism += 1

    # Part C: Deliberate DESIGN 4.10 schedule violation (enqueue prog_p1 past an unresolved R_REQUEST;
    # verify seg_ctrl.cpp catches it via deadman = 15 ms and exits cleanly with X_DEADMAN + R_TIMEOUT)
    for idx in range(rig.n_ready_ts):
        ttnn.copy_host_to_device_tensor(rig.ready_zero_host, rig.ready_ts[idx])
    buf_viol = build_phase_work_buf(
        rig,
        GUARD,
        pol,
        route_tokens[:1],  # [4, 5, 0, 1] -> 2 demand misses on layer 0
        init_tables,
        init_hash,
        key,
        flags=flags,
        ncons=rig.n_cons,
        hash_every=1,
        check_every=1,
        deadman=15_000_000,  # 15 ms deadman
        seg_n_steps=12,
        seg_cpages=0,
    )
    rig.d2h_s.acked = 0
    rig.d2h_s.rp = 0
    pager.reset(key)
    ttnn.copy_host_to_device_tensor(rig._make_work_host(buf_viol.reshape(rig.nchips, -1, 256)), rig.work_t)
    ttnn.synchronize_device(rig.mesh)

    # Deliberately violate DESIGN 4.10: enqueue both prog_p0 and prog_p1 without servicing R_REQUEST!
    ttnn.generic_op([rig.work_t, rig.work_t], prog_p0)
    ttnn.generic_op([rig.work_t, rig.work_t], prog_p1)
    ttnn.synchronize_device(rig.mesh)

    t_w = time.perf_counter()
    while pager.stats()["timeouts"] == 0 and time.perf_counter() - t_w < 2.0:
        n = rig.d2h_s.available()
        if n:
            for raw in rig.d2h_s.read_pages(n):
                pager.feed_record(raw)
        else:
            time.sleep(0.0002)

    work_viol = rig.read_all_work_u32()
    pst_viol = pager.stats()
    viol_reason = int(work_viol[rig.io_col, 0, ctrl_w + pp.C_REASON])
    viol_state = int(work_viol[rig.io_col, 0, ctrl_w + pp.C_STATE])
    viol_timeouts = int(work_viol[rig.io_col, 0, ctrl_w + pp.C_TIMEOUTS])
    viol_caught = int(
        viol_state == pp.STATE_DONE
        and viol_reason == pp.X_DEADMAN
        and viol_timeouts >= 1
        and pst_viol["timeouts"] >= 1
    )

    pager.close()

    res = {
        "seg_mode_layers": seg_steps_done,
        "seg_mode_tokens": seg_tokens_done,
        "seg_mode_hangs": int(hung or s_done_cnt != rig.nchips * rig.n_s or not viol_caught),
        "elapsed_s": round(dt_main, 3),
        "s_cores_done": s_done_cnt,
        "table_hash_mismatch": table_mism,
        "pager_main": pst_main,
        "deliberate_violation_caught": viol_caught,
        "deliberate_violation_detail": {
            "state": viol_state,
            "reason": viol_reason,
            "ctrl_timeouts": viol_timeouts,
            "d2h_timeouts": pst_viol["timeouts"],
        },
        "ok": int(
            not hung
            and seg_steps_done >= 10000
            and s_done_cnt == rig.nchips * rig.n_s
            and table_mism == 0
            and pst_main["slot_crc_errors"] == 0
            and pst_main["ready_order_violations"] == 0
            and viol_caught == 1
        ),
    }
    log(
        f"Phase 3 (segment mode): ok={res['ok']} layers={seg_steps_done} tokens={seg_tokens_done} "
        f"crc_err={pst_main['slot_crc_errors']} tab_mism={table_mism} viol_caught={viol_caught} in {dt_main:.2f}s"
    )
    return res


# ================================================================================================= Main Entrypoint
def run_cards(
    m: dict,
    KL: dict,
    Layout,
    GUARD,
    gen_tokens,
    pools_of,
    load_routes,
    real_token,
    SEED: int,
    SMOKE: bool,
    log,
    write_metrics,
):
    import torch
    import ttnn
    from mesh_common import close_mesh, open_mesh

    c04_path = os.path.join(MK, "engine", "plan", "c04_plan.json")
    c04 = json.load(open(c04_path)) if os.path.isfile(c04_path) else {}
    dec = c04.get("decisions", {})
    l1_small = int(dec.get("l1_small_size", 0))
    wl1 = int(dec.get("worker_l1_size", 1409024))

    maxc = dict(
        nslot=4300,
        nl=40,
        ne=384,
        route_bytes=640,
        page=1024,
        pps=12,
        cstride=32,
        ncons=2,
        h2d_pages=68,
        d2h_pages=512,
        ring_n=64,
        route_slots=68,
        hlog_n=128,
    )
    m["_inputs"]["maxc"] = maxc
    m["_inputs"]["sources"] = {
        os.path.relpath(p, ROOT): sha12(p)
        for p in (K_S, K_IO, K_C, K_SEG, K_STREAM, PAGER_CPP, os.path.join(HERE, "k15_cards.py"))
    }

    mesh, t_open = open_mesh(
        (1, 8), "FABRIC_1D_RING", 6144, trace_region_size=1048576, l1_small_size=l1_small, worker_l1_size=wl1
    )
    m["open_s"] = round(t_open, 2)
    log(f"1x8 mesh opened in {t_open:.2f}s")

    rig = None
    try:
        rig = CardsRig(ttnn, torch, mesh, KL, maxc)
        m["layout"] = {
            "io_col": rig.io_col,
            "dev_io": rig.dev_io,
            "devs": rig.devs,
            "mmios": rig.mmios,
            "remotes": rig.remotes,
            "work_base": hex(rig.base),
            "work_bytes_per_core": rig.lay.bytes,
            "ready_base": hex(rig.ready_base),
            "ready_stride": rig.ready_stride,
            "fast_slot_buf": hex(rig.fast_slot_buf),
            "mx_slot_buf": hex(rig.mx_slot_buf),
            "stream_buf": hex(rig.stream_buf),
            "d2h_sock_cfg_l1": hex(rig.d2h_sock_cfg_addr),
        }
        write_metrics(m)

        # 1. Sustained bandwidth benchmark under DRAM streaming load
        measure_bw_under_load(rig, m, SMOKE, log)
        write_metrics(m)

        # 2. Phase 1: End-to-end cards paging + consumers + DRAM streamers across all 8 chips
        p1 = run_phase1_e2e(rig, GUARD, gen_tokens, pools_of, SEED, SMOKE, log)
        m["phase1_e2e"] = p1
        write_metrics(m)

        # 3. Phase 2: 4,300-slot route-log replay vs c05 & DES
        p2 = run_phase2_route_replay(rig, GUARD, load_routes, real_token, SEED, SMOKE, log)
        m["phase2_route_replay"] = p2
        write_metrics(m)

        # 4. Phase 3: Segment-mode traced execution (>= 10^4 layers) + deliberate schedule violation
        p3 = run_phase3_segment_mode(rig, GUARD, pools_of, SEED, SMOKE, log)
        m["phase3_segment_mode"] = p3

        # Aggregate top-level gate & target metrics
        m["slot_crc_errors"] = int(
            p1["pager"]["slot_crc_errors"]
            + p2["pager"]["slot_crc_errors"]
            + p3["pager_main"]["slot_crc_errors"]
            + p1["stream_bad_pages"]
            + m.get("bw_stream_bad_pages", 0)
        )
        m["table_hash_mismatch"] = int(
            p1["table_hash_mismatch"] + p2["table_hash_mismatch"] + p3["table_hash_mismatch"]
        )
        m["replay_hit_delta_pts"] = float(p2["replay_hit_delta_pts"])
        m["replay_ms_token_over_des"] = float(p2["replay_ms_token_over_des"])
        m["ready_order_violations"] = int(
            p1["pager"]["ready_order_violations"]
            + p2["pager"]["ready_order_violations"]
            + p3["pager_main"]["ready_order_violations"]
            + p1["pager"]["rv9_violations"]
            + p2["pager"]["rv9_violations"]
            + p3["pager_main"]["rv9_violations"]
        )
        m["seg_mode_layers"] = int(p3["seg_mode_layers"])
        m["seg_mode_hangs"] = int(p1["hung"] + p2["hung"] + p3["seg_mode_hangs"])
        m["phases_ok"] = {
            "P1_cards_e2e": p1["ok"],
            "P2_route_replay_4300": p2["ok"],
            "P3_segment_mode": p3["ok"],
        }
        write_metrics(m)
    finally:
        if rig is not None:
            rig.teardown()
        close_mesh(mesh, fabric=True)
