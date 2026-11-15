from __future__ import annotations

import ctypes
import dataclasses
import glob
import json
import mmap
import os
import struct
import subprocess
import sys
import zlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MK_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OVERHANG_ROOT = os.path.dirname(MK_ROOT)

REC_MAGIC = 0x4D4B5452
PUB_MAGIC = 0x4D4B5042
ENGRAM_ROWS_PER_LAYER = 24
ENGRAM_LAYERS = 2
ENGRAM_ROWS_PER_RECORD = 48
ENGRAM_BYTES_PER_RECORD = 12672
ROPE_POS_PER_RECORD = 2
ROPE_FLOATS_PER_RECORD = 256
ROPE_BYTES_PER_RECORD = 1024
RECORD_HEADER_BYTES = 64
RECORD_PAYLOAD_BYTES = ENGRAM_BYTES_PER_RECORD + ROPE_BYTES_PER_RECORD
RECORD_TOTAL_BYTES = RECORD_HEADER_BYTES + RECORD_PAYLOAD_BYTES  # 13,760


class CopyJobDesc(ctypes.Structure):
    _fields_ = [
        ("src_path", ctypes.c_char_p),
        ("src_offset", ctypes.c_uint64),
        ("nbytes", ctypes.c_uint64),
        ("dst_path", ctypes.c_char_p),
    ]


class LoadBatchStats(ctypes.Structure):
    _fields_ = [
        ("load_s", ctypes.c_double),
        ("populate_s", ctypes.c_double),
        ("total_bytes", ctypes.c_uint64),
        ("pages_total", ctypes.c_uint64),
        ("pages_resident", ctypes.c_uint64),
        ("majflt_populate", ctypes.c_int64),
        ("populate_ok", ctypes.c_int),
        ("odirect_used", ctypes.c_int),
        ("err_code", ctypes.c_int),
    ]


_EXT_LIB: Optional[ctypes.CDLL] = None


def get_host_ext() -> ctypes.CDLL:
    global _EXT_LIB
    if _EXT_LIB is not None:
        return _EXT_LIB
    so_path = os.path.join(HERE, "_host_ext.so")
    cpp_path = os.path.join(HERE, "_host_ext.cpp")
    if not os.path.exists(so_path) or (
        os.path.exists(cpp_path) and os.path.getmtime(cpp_path) > os.path.getmtime(so_path)
    ):
        cmd = [
            "g++",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-shared",
            "-fPIC",
            cpp_path,
            "-o",
            so_path,
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)

    lib.odirect_load_batch.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(CopyJobDesc),
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(LoadBatchStats),
    ]
    lib.odirect_load_batch.restype = ctypes.c_int

    lib.engram_hash_seq.argtypes = [
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.engram_hash_seq.restype = None

    lib.engram_gather_slab.argtypes = [
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.engram_gather_slab.restype = None

    lib.engram_hash_and_gather_prompt.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.engram_hash_and_gather_prompt.restype = ctypes.c_double

    lib.crc32_ieee.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.crc32_ieee.restype = ctypes.c_uint32

    lib.pack_token_record.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.pack_token_record.restype = ctypes.c_uint32

    lib.device_intake_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.device_intake_step.restype = ctypes.c_uint32

    lib.benchmark_host_token_loop.argtypes = [
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.benchmark_host_token_loop.restype = ctypes.c_int

    _EXT_LIB = lib
    return lib


def crc32_ieee(data: bytes | memoryview | np.ndarray) -> int:
    lib = get_host_ext()
    if isinstance(data, np.ndarray):
        ptr = data.ctypes.data_as(ctypes.c_void_p)
        nbytes = data.nbytes
    else:
        mv = memoryview(data).cast("B")
        c_arr = (ctypes.c_uint8 * len(mv)).from_buffer_copy(mv)
        ptr = ctypes.cast(c_arr, ctypes.c_void_p)
        nbytes = len(mv)
    return int(lib.crc32_ieee(ptr, nbytes))


class EngramHasher:
    """Exact host N-gram hasher matching inference/engram.py::NgramHashState."""

    DEAD = -1

    def __init__(
        self,
        token_map: np.ndarray,
        primes: np.ndarray,
        offsets: np.ndarray,
        multipliers: np.ndarray,
        pad_id: int,
        layer_ids: Sequence[int] = (1, 14),
    ):
        self.token_map = np.ascontiguousarray(token_map, dtype=np.int64)
        self.primes = np.ascontiguousarray(primes, dtype=np.int64)
        self.offsets = np.ascontiguousarray(offsets, dtype=np.int64)
        self.multipliers = np.ascontiguousarray(multipliers, dtype=np.int64)
        self.pad_id = int(pad_id)
        self.layer_ids = tuple(int(x) for x in layer_ids)
        self.n_layers = int(self.primes.shape[0])
        self._tail_tokens = np.full(3, self.DEAD, dtype=np.int64)
        self._tail_mask = np.zeros(3, dtype=np.uint8)
        self._pos = 0

    @classmethod
    def from_npz(cls, npz_path: str) -> "EngramHasher":
        d = np.load(npz_path)
        return cls(
            token_map=d["token_map"],
            primes=d["primes"],
            offsets=d["offsets"],
            multipliers=d["multipliers"],
            pad_id=int(d["pad_id"]),
            layer_ids=d["layer_ids"].tolist(),
        )

    @classmethod
    def from_default(cls, tiny_f03: bool = False) -> "EngramHasher":
        rel = "mk/fixtures/f03/engram_hash.npz" if tiny_f03 else "mk/fixtures/f1_short/engram_hash.npz"
        p = os.path.join(OVERHANG_ROOT, rel)
        return cls.from_npz(p)

    def reset(self) -> None:
        self._tail_tokens[:] = self.DEAD
        self._tail_mask[:] = 0
        self._pos = 0

    def hash_sequence(
        self,
        tokens: np.ndarray | Sequence[int],
        start_pos: int = 0,
        token_mask: Optional[np.ndarray | Sequence[bool]] = None,
        prev_tokens: Optional[np.ndarray | Sequence[int]] = None,
        prev_mask: Optional[np.ndarray | Sequence[bool]] = None,
    ) -> np.ndarray:
        tok_arr = np.ascontiguousarray(tokens, dtype=np.int64)
        if tok_arr.ndim == 2:
            if tok_arr.shape[0] != 1:
                raise ValueError(f"Expected batch=1 or 1D tokens, got shape {tok_arr.shape}")
            tok_arr = np.ascontiguousarray(tok_arr[0], dtype=np.int64)
        L = int(tok_arr.shape[0])
        out = np.empty((L, self.n_layers, 24), dtype=np.int64)
        if L == 0:
            return out

        mask_ptr = None
        mask_arr = None
        if token_mask is not None:
            m_in = np.asarray(token_mask)
            if m_in.ndim == 2:
                m_in = m_in[0]
            mask_arr = np.ascontiguousarray(m_in.astype(np.uint8), dtype=np.uint8)
            mask_ptr = mask_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        prev_ptr = None
        prev_mask_ptr = None
        prev_buf = np.full(3, self.DEAD, dtype=np.int64)
        prev_m_buf = np.zeros(3, dtype=np.uint8)
        if start_pos > 0 and prev_tokens is not None:
            pt = np.asarray(prev_tokens, dtype=np.int64).reshape(-1)
            tail = pt[-3:]
            pad_n = 3 - len(tail)
            if len(tail) > 0:
                prev_buf[pad_n:] = tail
                if prev_mask is not None:
                    pm = np.asarray(prev_mask).reshape(-1).astype(np.uint8)[-len(tail) :]
                    prev_m_buf[pad_n:] = pm
                else:
                    prev_m_buf[pad_n:] = (tail >= 0).astype(np.uint8)
            prev_ptr = prev_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            prev_mask_ptr = prev_m_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        lib = get_host_ext()
        lib.engram_hash_seq(
            L,
            self.n_layers,
            tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            mask_ptr,
            prev_ptr,
            prev_mask_ptr,
            self.token_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            int(self.token_map.shape[0]),
            self.pad_id,
            self.multipliers.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self.primes.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self.offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        return out

    def step(
        self,
        tokens: np.ndarray | Sequence[int],
        token_mask: Optional[np.ndarray | Sequence[bool]] = None,
    ) -> np.ndarray:
        tok_arr = np.asarray(tokens, dtype=np.int64).reshape(-1)
        m_arr = (
            np.asarray(token_mask, dtype=bool).reshape(-1)
            if token_mask is not None
            else (tok_arr >= 0)
        )
        out = self.hash_sequence(
            tok_arr,
            start_pos=self._pos,
            token_mask=m_arr,
            prev_tokens=self._tail_tokens if self._pos > 0 else None,
            prev_mask=self._tail_mask.astype(bool) if self._pos > 0 else None,
        )
        # Update rolling 3-token lookback tail
        combined_t = np.concatenate([self._tail_tokens, tok_arr])
        combined_m = np.concatenate([self._tail_mask, m_arr.astype(np.uint8)])
        self._tail_tokens = np.ascontiguousarray(combined_t[-3:], dtype=np.int64)
        self._tail_mask = np.ascontiguousarray(combined_m[-3:], dtype=np.uint8)
        self._pos += int(tok_arr.shape[0])
        return out


def _resolve_host_or_container_path(p: str) -> str:
    if os.path.exists(p):
        return p
    home = os.path.expanduser("~")
    if p.startswith("/host_home/"):
        alt = os.path.join(home, p[len("/host_home/") :])
        if os.path.exists(alt):
            return alt
    if p.startswith(home + "/"):
        alt = "/host_home/" + p[len(home) + 1 :]
        if os.path.exists(alt):
            return alt
    return p


class EngramStore:
    """Memory-mapped reader and OpenMP parallel gatherer for /dev/shm/mk41/engram (or NVMe safetensors)."""

    def __init__(self, engram_dir: str = "/dev/shm/mk41/engram", layer_ids: Optional[Sequence[int]] = None):
        self.engram_dir = engram_dir
        manifest_p = os.path.join(os.path.dirname(engram_dir.rstrip("/")), "manifest.json")
        nvme_marker_p = os.path.join(engram_dir, "NVME_MMAP_MANIFEST.json")
        meta_root: Dict[str, Any] = {}
        if os.path.exists(manifest_p):
            meta_root = json.load(open(manifest_p))
        elif os.path.exists(nvme_marker_p):
            meta_root = json.load(open(nvme_marker_p))
        summary = meta_root.get("summary", meta_root)

        if layer_ids is None and summary:
            layer_ids = summary.get("engram_layers", [1, 14])
            self.w_row_bytes = int(summary.get("engram_w_row_bytes", 256))
            self.s_row_bytes = int(summary.get("engram_s_row_bytes", 8))
        else:
            if layer_ids is None:
                layer_ids = [1, 4] if os.path.exists(os.path.join(engram_dir, "L04_weight.bin")) else [1, 14]
            self.w_row_bytes = 64 if 4 in layer_ids else 256
            self.s_row_bytes = 2 if 4 in layer_ids else 8

        self.layer_ids = tuple(int(x) for x in layer_ids)
        self._fds: List[int] = []
        self._mmaps: List[mmap.mmap] = []
        self._arrs: List[np.ndarray] = []
        self.w_ptrs: List[int] = []
        self.s_ptrs: List[int] = []
        self.w_views: Dict[int, np.ndarray] = {}
        self.s_views: Dict[int, np.ndarray] = {}

        have_bins = all(
            os.path.isfile(os.path.join(engram_dir, f"L{l:02d}_{k}.bin"))
            for l in self.layer_ids
            for k in ("weight", "scale")
        )
        if have_bins:
            for l in self.layer_ids:
                wp = os.path.join(engram_dir, f"L{l:02d}_weight.bin")
                sp = os.path.join(engram_dir, f"L{l:02d}_scale.bin")
                for p, ptr_list, kind in ((wp, self.w_ptrs, "weight"), (sp, self.s_ptrs, "scale")):
                    fd = os.open(p, os.O_RDONLY)
                    sz = os.fstat(fd).st_size
                    mm = mmap.mmap(fd, sz, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
                    arr = np.frombuffer(mm, dtype=np.uint8)
                    self._fds.append(fd)
                    self._mmaps.append(mm)
                    self._arrs.append(arr)
                    ptr_list.append(int(arr.ctypes.data))
                    rb = self.w_row_bytes if kind == "weight" else self.s_row_bytes
                    (self.w_views if kind == "weight" else self.s_views)[l] = arr.reshape(-1, rb)
        else:
            eg_items = meta_root.get("engram", [])
            if not eg_items:
                from holder import default_paths, inspect_engram_safetensors
                _, snap_src, _ = default_paths(tiny_f03=(4 in self.layer_ids))
                _, self.w_row_bytes, self.s_row_bytes, eg_items = inspect_engram_safetensors(snap_src)
            by_lk = {(int(it["layer"]), str(it["kind"])): it for it in eg_items}
            shard_mm: Dict[str, mmap.mmap] = {}
            for l in self.layer_ids:
                for kind, ptr_list in (("weight", self.w_ptrs), ("scale", self.s_ptrs)):
                    it = by_lk[(l, kind)]
                    sp = _resolve_host_or_container_path(str(it["src_path"]))
                    mm = shard_mm.get(sp)
                    if mm is None:
                        fd = os.open(sp, os.O_RDONLY)
                        sz = os.fstat(fd).st_size
                        mm = mmap.mmap(fd, sz, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
                        self._fds.append(fd)
                        self._mmaps.append(mm)
                        shard_mm[sp] = mm
                    off = int(it["src_offset"])
                    nb = int(it["nbytes"])
                    arr = np.frombuffer(mm, dtype=np.uint8)[off : off + nb]
                    self._arrs.append(arr)
                    ptr_list.append(int(arr.ctypes.data))
                    rb = self.w_row_bytes if kind == "weight" else self.s_row_bytes
                    (self.w_views if kind == "weight" else self.s_views)[l] = arr.reshape(-1, rb)

        self.record_engram_bytes = 2 * 24 * (self.w_row_bytes + self.s_row_bytes)

    def gather_rows(self, layer: int, row_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        """Gather [N, w_row_bytes + s_row_bytes] uint8 rows for one Engram layer from mmap."""
        rids = np.asarray(row_ids, dtype=np.int64).reshape(-1)
        wv = self.w_views[int(layer)]
        sv = self.s_views[int(layer)]
        out = np.empty((rids.size, self.w_row_bytes + self.s_row_bytes), dtype=np.uint8)
        out[:, : self.w_row_bytes] = wv[rids]
        out[:, self.w_row_bytes :] = sv[rids]
        return out

    def close(self) -> None:
        self.w_views.clear()
        self.s_views.clear()
        self._arrs.clear()
        for mm in self._mmaps:
            mm.close()
        self._mmaps.clear()
        for fd in self._fds:
            os.close(fd)
        self._fds.clear()

    def gather_slab(
        self,
        hashes: np.ndarray,
        out_slab: Optional[np.ndarray] = None,
        n_threads: int = 32,
    ) -> np.ndarray:
        h_arr = np.ascontiguousarray(hashes, dtype=np.int64)
        if h_arr.ndim == 2 and h_arr.shape == (2, 24):
            h_arr = h_arr.reshape(1, 2, 24)
        S = int(h_arr.shape[0])
        if out_slab is None:
            out_slab = np.empty((S, self.record_engram_bytes), dtype=np.uint8)
        lib = get_host_ext()
        lib.engram_gather_slab(
            S,
            h_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_void_p(self.w_ptrs[0]),
            ctypes.c_void_p(self.s_ptrs[0]),
            ctypes.c_void_p(self.w_ptrs[1]),
            ctypes.c_void_p(self.s_ptrs[1]),
            self.w_row_bytes,
            self.s_row_bytes,
            out_slab.ctypes.data_as(ctypes.c_void_p),
            n_threads,
        )
        return out_slab

    def hash_and_gather_prompt(
        self,
        tokens: np.ndarray,
        hasher: EngramHasher,
        pass_tokens: int = 8192,
        n_threads: int = 64,
    ) -> Tuple[float, int]:
        tok_arr = np.ascontiguousarray(tokens, dtype=np.int64).reshape(-1)
        csum = ctypes.c_uint64(0)
        lib = get_host_ext()
        elapsed_s = lib.engram_hash_and_gather_prompt(
            int(tok_arr.shape[0]),
            int(pass_tokens),
            tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            hasher.token_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            int(hasher.token_map.shape[0]),
            hasher.pad_id,
            hasher.multipliers.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            hasher.primes.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            hasher.offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_void_p(self.w_ptrs[0]),
            ctypes.c_void_p(self.s_ptrs[0]),
            ctypes.c_void_p(self.w_ptrs[1]),
            ctypes.c_void_p(self.s_ptrs[1]),
            self.w_row_bytes,
            self.s_row_bytes,
            int(n_threads),
            ctypes.byref(csum),
        )
        return float(elapsed_s), int(csum.value)


class RopeTable:
    """Bit-exact fp32 RoPE tables matching inference/model.py::precompute_freqs_cis."""

    MAX_SEQ_LEN = 1_048_576
    DIM = 64
    BASE_SWA = 10000.0
    OSL_SWA = 0
    BASE_YARN = 160000.0
    OSL_YARN = 65536
    FACTOR_YARN = 16.0
    BETA_FAST = 32
    BETA_SLOW = 1

    def __init__(self, table_array: np.ndarray, mm: Optional[mmap.mmap] = None, fd: Optional[int] = None):
        # shape: [N_pos, 2, 32, 2] float32 (pos, table_idx in {0=1e4, 1=YaRN}, pair_idx, cos/sin)
        self.table = table_array
        self._mm = mm
        self._fd = fd

    @staticmethod
    def _oracle_python() -> str:
        for cand in (
            os.path.expanduser("~/colibri-src/oracle-venv/bin/python"),
            "/host_home/tt-stack/tt-metal-up/python_env/bin/python3",
            os.path.join(os.environ.get("TT_METAL_TREE", os.path.expanduser("~/tt-stack/tt-metal-up")), "python_env/bin/python3"),
            sys.executable,
        ):
            if os.path.exists(cand):
                return cand
        return sys.executable

    @classmethod
    def compute_positions_torch(cls, positions: np.ndarray | Sequence[int]) -> np.ndarray:
        """Computes [len(positions), 2, 32, 2] float32 using torch.polar (bit-exact with precompute_freqs_cis)."""
        import math
        import torch

        pos_t = torch.as_tensor(np.asarray(positions, dtype=np.int64), dtype=torch.int64)
        dim = cls.DIM

        # Table 0: rope_theta = 10000.0, original_seq_len = 0
        freqs0 = 1.0 / (cls.BASE_SWA ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        ang0 = torch.outer(pos_t, freqs0)
        cis0 = torch.polar(torch.ones_like(ang0), ang0)
        real0 = torch.view_as_real(cis0)  # [N, 32, 2]

        # Table 1: compress_rope_theta = 160000.0, original_seq_len = 65536, factor = 16, beta_fast = 32, beta_slow = 1
        freqs1 = 1.0 / (cls.BASE_YARN ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        low = math.floor(
            dim * math.log(cls.OSL_YARN / (cls.BETA_FAST * 2 * math.pi)) / (2 * math.log(cls.BASE_YARN))
        )
        high = math.ceil(
            dim * math.log(cls.OSL_YARN / (cls.BETA_SLOW * 2 * math.pi)) / (2 * math.log(cls.BASE_YARN))
        )
        low = max(low, 0)
        high = min(high, dim - 1)
        if low == high:
            high += 0.001
        linear = (torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low)
        ramp = torch.clamp(linear, 0, 1)
        smooth = 1 - ramp
        freqs1 = freqs1 / cls.FACTOR_YARN * (1 - smooth) + freqs1 * smooth
        ang1 = torch.outer(pos_t, freqs1)
        cis1 = torch.polar(torch.ones_like(ang1), ang1)
        real1 = torch.view_as_real(cis1)  # [N, 32, 2]

        stacked = torch.stack([real0, real1], dim=1)  # [N, 2, 32, 2]
        return np.ascontiguousarray(stacked.numpy(), dtype=np.float32)

    @classmethod
    def materialize_file(cls, dst_path: str = "/dev/shm/mk41/rope_tables.bin", seqlen: int = MAX_SEQ_LEN) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
        expected_bytes = (seqlen + 1) * 2 * 32 * 2 * 4
        if os.path.exists(dst_path) and os.path.getsize(dst_path) == expected_bytes:
            return dst_path

        py = cls._oracle_python()
        script = """
import math, os, sys, mmap, torch, numpy as np
dst = sys.argv[1]
seqlen = int(sys.argv[2])
n_rows = seqlen + 1
nbytes = n_rows * 2 * 32 * 2 * 4
fd = os.open(dst + '.tmp', os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
os.ftruncate(fd, nbytes)
mm = mmap.mmap(fd, nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
out = np.ndarray((n_rows, 2, 32, 2), dtype=np.float32, buffer=mm)

dim = 64
freqs0 = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
freqs1 = 1.0 / (160000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
low = max(math.floor(dim * math.log(65536 / (32 * 2 * math.pi)) / (2 * math.log(160000.0))), 0)
high = min(math.ceil(dim * math.log(65536 / (1 * 2 * math.pi)) / (2 * math.log(160000.0))), dim - 1)
if low == high:
    high += 0.001
ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
smooth = 1 - ramp
freqs1 = freqs1 / 16.0 * (1 - smooth) + freqs1 * smooth

t = torch.arange(seqlen, dtype=torch.int64)
a0 = torch.outer(t, freqs0)
c0 = torch.view_as_real(torch.polar(torch.ones_like(a0), a0)).numpy()
out[:seqlen, 0, :, :] = c0

a1 = torch.outer(t, freqs1)
c1 = torch.view_as_real(torch.polar(torch.ones_like(a1), a1)).numpy()
out[:seqlen, 1, :, :] = c1

out[seqlen] = out[seqlen - 1]
mm.flush()
mm.close()
os.close(fd)
os.replace(dst + '.tmp', dst)
"""
        subprocess.run([py, "-c", script, dst_path, str(int(seqlen))], check=True)
        return dst_path

    @classmethod
    def open_or_create(cls, path: str = "/dev/shm/mk41/rope_tables.bin", seqlen: int = MAX_SEQ_LEN) -> "RopeTable":
        cls.materialize_file(path, seqlen=seqlen)
        fd = os.open(path, os.O_RDONLY)
        sz = os.fstat(fd).st_size
        mm = mmap.mmap(fd, sz, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
        n_rows = sz // (2 * 32 * 2 * 4)
        arr = np.ndarray((n_rows, 2, 32, 2), dtype=np.float32, buffer=mm)
        return cls(arr, mm=mm, fd=fd)

    def get_record_rope(self, pos: int) -> np.ndarray:
        """Returns float32[256] (1024 B) for positions [pos, pos+1] across both tables."""
        return np.ascontiguousarray(self.table[pos : pos + 2].reshape(256), dtype=np.float32)

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


class TokenRecordFramer:
    """Frames and validates 13,760B TokenRecord and 64B Publish structs matching mk41_plan.h."""

    HDR_STRUCT = struct.Struct("<IIIIIfIIHHIII4I")
    PUB_STRUCT = struct.Struct("<IIIIfIIII7I")

    @classmethod
    def pack(
        cls,
        seq: int,
        mode: int,
        pos: int,
        host_token: int,
        engram_bytes: bytes | np.ndarray,
        rope_floats: np.ndarray,
        temperature: float = 0.0,
        seed: int = 0,
        flags: int = 0,
    ) -> bytearray:
        buf = bytearray(RECORD_TOTAL_BYTES)
        e_arr = np.ascontiguousarray(engram_bytes, dtype=np.uint8).reshape(ENGRAM_BYTES_PER_RECORD)
        r_arr = np.ascontiguousarray(rope_floats, dtype=np.float32).reshape(ROPE_FLOATS_PER_RECORD)
        lib = get_host_ext()
        c_buf = (ctypes.c_uint8 * RECORD_TOTAL_BYTES).from_buffer(buf)
        lib.pack_token_record(
            int(seq),
            int(mode),
            int(pos),
            int(host_token),
            float(temperature),
            int(seed),
            int(flags),
            e_arr.ctypes.data_as(ctypes.c_void_p),
            r_arr.ctypes.data_as(ctypes.c_void_p),
            ctypes.cast(c_buf, ctypes.c_void_p),
        )
        return buf

    @classmethod
    def unpack_header(cls, record_bytes: bytes | bytearray | memoryview) -> Dict[str, int | float]:
        fields = cls.HDR_STRUCT.unpack_from(record_bytes, 0)
        return {
            "magic": fields[0],
            "seq": fields[1],
            "mode": fields[2],
            "pos": fields[3],
            "host_token": fields[4],
            "temperature": fields[5],
            "seed_lo": fields[6],
            "seed_hi": fields[7],
            "n_engram_rows": fields[8],
            "n_rope_pos": fields[9],
            "flags": fields[10],
            "payload_bytes": fields[11],
            "crc32": fields[12],
        }

    @classmethod
    def verify_crc(cls, record_bytes: bytes | bytearray | memoryview) -> bool:
        if len(record_bytes) != RECORD_TOTAL_BYTES:
            return False
        hdr = cls.unpack_header(record_bytes)
        if hdr["magic"] != REC_MAGIC or hdr["payload_bytes"] != RECORD_PAYLOAD_BYTES:
            return False
        mv = memoryview(record_bytes)[RECORD_HEADER_BYTES:]
        got = crc32_ieee(mv)
        want = int(hdr["crc32"])
        return got == want and (zlib.crc32(mv) & 0xFFFFFFFF) == want


class DeviceRingSim:
    """Simulates the 2-slot H2D TokenRecord ring + doorbells + T010 sample-before-ack device intake."""

    def __init__(self):
        self.rec_ring = np.zeros((2, RECORD_TOTAL_BYTES), dtype=np.uint8)
        self.rec_work = np.zeros(RECORD_TOTAL_BYTES, dtype=np.uint8)
        self.doorbells = np.zeros(16, dtype=np.uint32)

    def host_send(self, seq: int, record_bytes: bytes | bytearray | np.ndarray) -> None:
        slot = int(seq) & 1
        arr = np.frombuffer(record_bytes, dtype=np.uint8)
        self.rec_ring[slot, :] = arr
        self.doorbells[0] = np.uint32(seq)

    def device_intake(self, expected_seq: int) -> Tuple[int, bool, Dict[str, int | float]]:
        lib = get_host_ext()
        ack = int(
            lib.device_intake_step(
                self.rec_ring.ctypes.data_as(ctypes.c_void_p),
                self.doorbells.ctypes.data_as(ctypes.c_void_p),
                int(expected_seq),
                self.rec_work.ctypes.data_as(ctypes.c_void_p),
            )
        )
        crc_err = bool(ack & 0x80000000)
        hdr = TokenRecordFramer.unpack_header(self.rec_work.tobytes())
        return ack, not crc_err, hdr


@dataclasses.dataclass(frozen=True)
class PassSlice:
    pass_idx: int
    start_pos: int
    seq_len: int
    end_pos: int
    n_subchunks: int
    subchunk_len: int
    prev_3_tokens: Tuple[int, int, int]
    engram_slab_bytes: int
    rope_pos_start: int
    rope_pos_end: int
    is_final_pass: bool
    tail_start_pos: int
    tail_len: int


class PassPlanner:
    """CED multi-pass prefill & decode planner for 32K / 128K / 1M prompts (DESIGN.md §2.1, §3.2)."""

    def __init__(self, pass_len: int = 8192, subchunk_len: int = 256):
        if pass_len <= 0 or pass_len % 32 != 0:
            raise ValueError(f"pass_len ({pass_len}) must be a positive multiple of 32")
        if subchunk_len <= 0 or subchunk_len % 32 != 0:
            raise ValueError(f"subchunk_len ({subchunk_len}) must be a positive multiple of 32")
        self.pass_len = int(pass_len)
        self.subchunk_len = int(subchunk_len)

    def plan_prompt(self, tokens: np.ndarray | Sequence[int]) -> List[PassSlice]:
        tok_arr = np.asarray(tokens, dtype=np.int64).reshape(-1)
        total_len = int(tok_arr.shape[0])
        if total_len == 0:
            return []
        passes: List[PassSlice] = []
        pos = 0
        pass_idx = 0
        while pos < total_len:
            slen = min(self.pass_len, total_len - pos)
            end_pos = pos + slen
            is_final = end_pos == total_len
            prev3 = []
            for k in range(3):
                p = pos - 3 + k
                prev3.append(int(tok_arr[p]) if p >= 0 else -1)
            n_sub = (slen + self.subchunk_len - 1) // self.subchunk_len
            tail_len = min(self.subchunk_len, slen) if is_final else 0
            tail_start = end_pos - tail_len if is_final else end_pos
            passes.append(
                PassSlice(
                    pass_idx=pass_idx,
                    start_pos=pos,
                    seq_len=slen,
                    end_pos=end_pos,
                    n_subchunks=n_sub,
                    subchunk_len=self.subchunk_len,
                    prev_3_tokens=(prev3[0], prev3[1], prev3[2]),
                    engram_slab_bytes=slen * ENGRAM_BYTES_PER_RECORD,
                    rope_pos_start=pos,
                    rope_pos_end=end_pos,
                    is_final_pass=is_final,
                    tail_start_pos=tail_start,
                    tail_len=tail_len,
                )
            )
            pos = end_pos
            pass_idx += 1
        return passes


class HostEngine:
    """High-level host engine combining EngramHasher, EngramStore, RopeTable, and TokenRecord loop."""

    def __init__(
        self,
        hasher: EngramHasher,
        engram_store: EngramStore,
        rope_table: RopeTable,
    ):
        self.hasher = hasher
        self.engram_store = engram_store
        self.rope_table = rope_table

    def benchmark_token_loop(
        self,
        tokens: np.ndarray,
        n_steps: int = 2048,
        start_pos: int = 4096,
    ) -> Dict[str, float]:
        tok_arr = np.ascontiguousarray(tokens, dtype=np.int64).reshape(-1)
        if tok_arr.shape[0] < n_steps + 3:
            reps = ((n_steps + 3) // max(1, tok_arr.shape[0])) + 2
            tok_arr = np.ascontiguousarray(np.tile(tok_arr, reps)[: n_steps + 3], dtype=np.int64)

        lat_us = np.zeros(n_steps, dtype=np.float64)
        lib = get_host_ext()
        # Warm-up 64 steps first
        warm_lat = np.zeros(64, dtype=np.float64)
        rc_w = lib.benchmark_host_token_loop(
            64,
            int(start_pos),
            tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self.hasher.token_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            int(self.hasher.token_map.shape[0]),
            self.hasher.pad_id,
            self.hasher.multipliers.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self.hasher.primes.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self.hasher.offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_void_p(self.engram_store.w_ptrs[0]),
            ctypes.c_void_p(self.engram_store.s_ptrs[0]),
            ctypes.c_void_p(self.engram_store.w_ptrs[1]),
            ctypes.c_void_p(self.engram_store.s_ptrs[1]),
            self.engram_store.w_row_bytes,
            self.engram_store.s_row_bytes,
            self.rope_table.table.ctypes.data_as(ctypes.c_void_p),
            int(self.rope_table.table.shape[0] - 1),
            warm_lat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc_w != 0:
            raise RuntimeError(f"Warm-up benchmark_host_token_loop failed with rc={rc_w}")

        rc = lib.benchmark_host_token_loop(
            int(n_steps),
            int(start_pos),
            tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self.hasher.token_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            int(self.hasher.token_map.shape[0]),
            self.hasher.pad_id,
            self.hasher.multipliers.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self.hasher.primes.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self.hasher.offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_void_p(self.engram_store.w_ptrs[0]),
            ctypes.c_void_p(self.engram_store.s_ptrs[0]),
            ctypes.c_void_p(self.engram_store.w_ptrs[1]),
            ctypes.c_void_p(self.engram_store.s_ptrs[1]),
            self.engram_store.w_row_bytes,
            self.engram_store.s_row_bytes,
            self.rope_table.table.ctypes.data_as(ctypes.c_void_p),
            int(self.rope_table.table.shape[0] - 1),
            lat_us.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"benchmark_host_token_loop failed with rc={rc}")

        return {
            "host_loop_us_p50": float(np.percentile(lat_us, 50)),
            "host_loop_us_p99": float(np.percentile(lat_us, 99)),
            "host_loop_us_max": float(np.max(lat_us)),
            "host_loop_us_mean": float(np.mean(lat_us)),
            "host_loop_steps": int(n_steps),
        }
