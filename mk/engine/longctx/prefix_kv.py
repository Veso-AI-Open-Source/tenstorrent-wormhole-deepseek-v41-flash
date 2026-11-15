"""Persistent Prefix KV Cache for DeepSeek-V4.1-Flash on 8x Wormhole B0.

Implements DSV41_PLAN.md Sections D2 & D4:
  * 128-token-aligned chained SHA-256 prefix addressing (matches longest shared prefix across
    multi-turn workstation/agentic sessions even when `<think>...</think>` blocks are stripped
    on subsequent turns or when switching file/tool branches).
  * Two-tier LRU storage:
      1. Fast Host RAM cache (`max_ram_bytes`, default 4 GiB)
      2. Persistent NVMe disk cache (`cache_dir`, default `<repo>/tmp/kv_prefix_cache`,
         atomic write-rename `.kvp` files surviving engine/container restarts)
  * Two storage codecs:
      - `bf16`     : Exact device BF16 bits for KV-source layers L2, L8, L14 (ratio=2) and L20 (ratio=1)
                     (`2.5 * (512 + 128) * 2 = 3,200 B/tok`, 0.0000 quantization drift; default for active turns).
      - `fp4_890b` : Exact `890.0 B/tok` quantized global KV layout from DSV41_PLAN.md D4:
                       * ckv [512]: 16x32 block-FP4 (256 B codes + 16 B FP8-E5M2 scales = 272 B/latent -> 680 B/tok)
                       * ik  [128]: 16x8  block-FP4 (64 B codes + 16 B FP8-E5M2 scales + 4 B meta = 84 B/latent -> 210 B/tok)
                       * Total global KV = 2.5 * (272 + 84) = 890.0 B/tok (`~114 MB` at 128K context).
  * Window rings (`[20, 128, 512]` encoder rings = 2.56 MB or `[40, 128, 512]` full rings = 5.12 MB)
    stored alongside global KV so encoder continuation from `start_pos = P` has exact `ring_tail(P)`
    and decoder layers `20..39` need only bounded 128-token SWA tail replay (`history=False`).
  * In-place tensor restoration on Tenstorrent mesh (`ttnn.copy` into existing `win`, `ckv`, `ik`
    allocations) so captured `DecodeTrace` instances remain valid without 83-trace recapture.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

BLOCK_TOKENS = 128
NATIVE_MAX_CTX = 1_048_576
DEFAULT_INIT_KV_SEQ = 36_864
ELASTIC_KV_TIERS: tuple[int, ...] = (36_864, 65_536, 131_072, 262_144, 524_288, 1_048_576)
KV_SOURCE_LAYERS: tuple[int, ...] = (2, 8, 14, 20)
KV_SOURCE_RATIOS: dict[int, int] = {2: 2, 8: 2, 14: 2, 20: 1}
CKV_DIM = 512
IK_DIM = 128
WIN_SIZE = 128
TOTAL_LAYERS = 40

MAGIC = b"OHKV41\x00\x01"

# 16-level symmetric non-uniform codebook in [-1, 1] (high-SNR Lloyd-Max Laplace/Gaussian hybrid; index 7 is exact 0.0)
FP4_CODEBOOK = np.array(
    [
        -1.0000000,
        -0.7500000,
        -0.5625000,
        -0.4140625,
        -0.2929688,
        -0.1875000,
        -0.0898438,
        0.0000000,
        0.0898438,
        0.1875000,
        0.2929688,
        0.4140625,
        0.5625000,
        0.7500000,
        1.0000000,
        0.0000000,
    ],
    dtype=np.float32,
)
# Midpoints between FP4_CODEBOOK[0..14] for fast vectorized np.searchsorted quantization
FP4_THRESHOLDS = 0.5 * (FP4_CODEBOOK[:14] + FP4_CODEBOOK[1:15])


def f32_to_bf16_bits(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> uint16 BF16 bit pattern."""
    x = np.ascontiguousarray(arr, dtype=np.float32)
    u = x.view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    out = np.where(is_nan, (u >> 16) | np.uint32(0x0040), rounded >> 16)
    return out.astype(np.uint16)


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    """Exact uint16 BF16 bit pattern -> float32."""
    u32 = np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16
    return u32.view(np.float32)


def f32_to_fp8_e5m2(scales: np.ndarray) -> np.ndarray:
    """Encode non-negative float32 block scales into IEEE FP8 E5M2 uint8 (covers full BF16 range [2^-14, 57344])."""
    s = np.maximum(np.asarray(scales, dtype=np.float32), 0.0)
    s = np.minimum(s, np.float32(57344.0))
    u = s.view(np.uint32)
    exp32 = (u >> 23) & np.uint32(0xFF)
    mant32 = u & np.uint32(0x7FFFFF)
    # E5M2 bias = 15, FP32 bias = 127 -> exp8 = exp32 - 112
    exp_signed = exp32.astype(np.int32) - 112
    # Round 23-bit mantissa to 2 bits (shift right 21 with RNE)
    lsb = (mant32 >> 21) & np.uint32(1)
    mant_r = (mant32 + np.uint32(0xFFFFF) + lsb) >> 21
    carry = (mant_r >> 2).astype(np.int32)
    mant8 = (mant_r & np.uint32(0x3)).astype(np.int32)
    exp8 = exp_signed + carry
    # Subnormal / underflow handling
    sub_shift = 1 - exp_signed
    sub_mant = ((np.uint32(0x800000) | mant32) >> np.clip(21 + sub_shift, 0, 31)).astype(np.int32)
    out = np.where(
        s == 0.0,
        0,
        np.where(
            exp8 <= 0,
            np.where(sub_shift <= 3, np.clip(sub_mant, 0, 3), 0),
            np.where(exp8 >= 31, (30 << 2) | 3, (exp8 << 2) | mant8),
        ),
    )
    return out.astype(np.uint8)


def fp8_e5m2_to_f32(b: np.ndarray) -> np.ndarray:
    """Decode uint8 FP8 E5M2 non-negative scales -> float32."""
    u = np.asarray(b, dtype=np.uint8).astype(np.uint32)
    exp8 = (u >> 2) & np.uint32(0x1F)
    mant8 = u & np.uint32(0x3)
    normal_u32 = ((exp8 + np.uint32(112)) << 23) | (mant8 << 21)
    normal_f32 = normal_u32.view(np.float32)
    sub_f32 = mant8.astype(np.float32) * np.float32(2.0**-16)
    return np.where(exp8 == 0, sub_f32, normal_f32).astype(np.float32)


def pack_ckv_890b(ckv_bf16_u16: np.ndarray) -> bytes:
    """Pack ckv [N, 512] BF16 bits into exact 272 B/row (16x32 block-FP4: 256 B nibbles + 16 B E5M2 scales)."""
    n_rows = int(ckv_bf16_u16.shape[0])
    if n_rows == 0:
        return b""
    x = bf16_bits_to_f32(ckv_bf16_u16).reshape(n_rows, 16, 32)
    amax = np.max(np.abs(x), axis=-1)
    scales_u8 = f32_to_fp8_e5m2(amax)
    scales_rec = np.maximum(fp8_e5m2_to_f32(scales_u8), np.float32(1e-30))[:, :, None]
    normed = np.clip(x / scales_rec, -1.0, 1.0)
    codes = np.searchsorted(FP4_THRESHOLDS, normed).astype(np.uint8)
    packed = (codes[:, :, 0::2] | (codes[:, :, 1::2] << 4)).reshape(n_rows, 256)
    out = np.empty((n_rows, 272), dtype=np.uint8)
    out[:, :256] = packed
    out[:, 256:272] = scales_u8
    return out.tobytes()


def unpack_ckv_890b(buf: bytes | memoryview, n_rows: int) -> np.ndarray:
    """Unpack 272 B/row ckv buffer -> [N, 512] uint16 BF16 bits."""
    if n_rows == 0:
        return np.zeros((0, CKV_DIM), dtype=np.uint16)
    raw = np.frombuffer(buf, dtype=np.uint8, count=n_rows * 272).reshape(n_rows, 272)
    packed = raw[:, :256].reshape(n_rows, 16, 16)
    scales = fp8_e5m2_to_f32(raw[:, 256:272])[:, :, None]
    codes = np.empty((n_rows, 16, 32), dtype=np.uint8)
    codes[:, :, 0::2] = packed & 0x0F
    codes[:, :, 1::2] = (packed >> 4) & 0x0F
    vals = FP4_CODEBOOK[codes] * scales
    return f32_to_bf16_bits(vals.reshape(n_rows, CKV_DIM))


def pack_ik_890b(ik_bf16_u16: np.ndarray) -> bytes:
    """Pack ik [N, 128] BF16 bits into exact 84 B/row (16x8 block-FP4: 64 B nibbles + 16 B E5M2 scales + 4 B row scale)."""
    n_rows = int(ik_bf16_u16.shape[0])
    if n_rows == 0:
        return b""
    x = bf16_bits_to_f32(ik_bf16_u16)
    row_max = np.maximum(np.max(np.abs(x), axis=-1), np.float32(1e-30))
    # Normalize each row into [0..16] range so E5M2 sub-block scales have maximum precision
    x_norm = (x / row_max[:, None]).reshape(n_rows, 16, 8)
    amax = np.max(np.abs(x_norm), axis=-1)
    scales_u8 = f32_to_fp8_e5m2(amax)
    scales_rec = np.maximum(fp8_e5m2_to_f32(scales_u8), np.float32(1e-30))[:, :, None]
    normed = np.clip(x_norm / scales_rec, -1.0, 1.0)
    codes = np.searchsorted(FP4_THRESHOLDS, normed).astype(np.uint8)
    packed = (codes[:, :, 0::2] | (codes[:, :, 1::2] << 4)).reshape(n_rows, 64)
    out = np.empty((n_rows, 84), dtype=np.uint8)
    out[:, :64] = packed
    out[:, 64:80] = scales_u8
    out[:, 80:84] = np.ascontiguousarray(row_max, dtype=np.float32).view(np.uint8).reshape(n_rows, 4)
    return out.tobytes()


def unpack_ik_890b(buf: bytes | memoryview, n_rows: int) -> np.ndarray:
    """Unpack 84 B/row ik buffer -> [N, 128] uint16 BF16 bits."""
    if n_rows == 0:
        return np.zeros((0, IK_DIM), dtype=np.uint16)
    raw = np.frombuffer(buf, dtype=np.uint8, count=n_rows * 84).reshape(n_rows, 84)
    packed = raw[:, :64].reshape(n_rows, 16, 4)
    scales = fp8_e5m2_to_f32(raw[:, 64:80])[:, :, None]
    row_max = np.ascontiguousarray(raw[:, 80:84]).view(np.float32).reshape(n_rows, 1, 1)
    codes = np.empty((n_rows, 16, 8), dtype=np.uint8)
    codes[:, :, 0::2] = packed & 0x0F
    codes[:, :, 1::2] = (packed >> 4) & 0x0F
    vals = FP4_CODEBOOK[codes] * scales * row_max
    return f32_to_bf16_bits(vals.reshape(n_rows, IK_DIM))


def compute_prefix_hashes(ids: list[int] | np.ndarray, block_size: int = BLOCK_TOKENS) -> list[tuple[int, str]]:
    """Return [(pos, hex_key), ...] for every `block_size`-aligned prefix `ids[:pos]` (`pos >= block_size`)."""
    n_blocks = len(ids) // block_size
    if n_blocks <= 0:
        return []
    arr = np.asarray(ids[: n_blocks * block_size], dtype=np.uint32)
    prev = b"\x00" * 32
    out: list[tuple[int, str]] = []
    for b in range(n_blocks):
        chunk_bytes = arr[b * block_size : (b + 1) * block_size].tobytes()
        digest = hashlib.sha256(prev + chunk_bytes).digest()
        prev = digest
        out.append(((b + 1) * block_size, digest[:16].hex()))
    return out


@dataclass
class PrefixKVEntry:
    key: str
    pos: int
    ids: list[int]
    codec: str  # "bf16" | "fp4_890b"
    # Mapping layer_idx -> (ckv_payload, ik_payload)
    # In "bf16" codec: np.uint16 arrays [n_c, 512] and [n_c, 128]
    # In "fp4_890b" codec: packed bytes (272*n_c and 84*n_c -> 890 B/tok across L2,L8,L14,L20)
    src_kv: dict[int, tuple[Any, Any]]
    # Window rings: np.uint16 [n_rings, 128, 512] (20 for encoder-only checkpoint, 40 for full checkpoint)
    rings_u16: np.ndarray
    created_at: float

    @property
    def has_full_rings(self) -> bool:
        return int(self.rings_u16.shape[0]) >= 40

    @property
    def global_kv_bytes(self) -> int:
        total = 0
        for ckv_p, ik_p in self.src_kv.values():
            total += ckv_p.nbytes if isinstance(ckv_p, np.ndarray) else len(ckv_p)
            total += ik_p.nbytes if isinstance(ik_p, np.ndarray) else len(ik_p)
        return total

    @property
    def total_bytes(self) -> int:
        return self.global_kv_bytes + int(self.rings_u16.nbytes) + len(self.ids) * 4

    def unpack_layer_bf16(self, layer_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Return `(ckv_u16 [n_c, 512], ik_u16 [n_c, 128])` as uint16 BF16 bit arrays."""
        ckv_p, ik_p = self.src_kv[layer_idx]
        n_c = self.pos // KV_SOURCE_RATIOS[layer_idx]
        if self.codec == "bf16":
            return np.asarray(ckv_p, dtype=np.uint16), np.asarray(ik_p, dtype=np.uint16)
        if self.codec == "fp4_890b":
            return unpack_ckv_890b(ckv_p, n_c), unpack_ik_890b(ik_p, n_c)
        raise ValueError(f"Unknown KV codec: {self.codec!r}")


class PrefixKVCache:
    """Thread-safe RAM + NVMe persistent prefix KV cache for single-user workstation multi-turn serving."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        max_ram_bytes: int | None = None,
        max_disk_bytes: int | None = None,
        codec: str | None = None,
        checkpoint_stride: int | None = None,
    ) -> None:
        default_dir = os.environ.get(
            "OVERHANG_KV_CACHE_DIR",
            str(Path(__file__).resolve().parents[3] / "tmp" / "kv_prefix_cache"),
        )
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path(default_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_ram_bytes = int(
            max_ram_bytes
            if max_ram_bytes is not None
            else int(os.environ.get("OVERHANG_KV_RAM_MB", "4096")) * (1024 * 1024)
        )
        self.max_disk_bytes = int(
            max_disk_bytes
            if max_disk_bytes is not None
            else int(os.environ.get("OVERHANG_KV_DISK_MB", "16384")) * (1024 * 1024)
        )
        self.codec = (codec or os.environ.get("OVERHANG_KV_CODEC", "bf16")).strip().lower()
        if self.codec not in ("bf16", "fp4_890b"):
            raise ValueError(f"Unsupported OVERHANG_KV_CODEC={self.codec!r}; expected 'bf16' or 'fp4_890b'")
        stride = int(
            checkpoint_stride
            if checkpoint_stride is not None
            else int(os.environ.get("OVERHANG_KV_STRIDE", "8192"))
        )
        assert stride >= BLOCK_TOKENS and stride % BLOCK_TOKENS == 0
        self.checkpoint_stride = stride

        self._lock = threading.Lock()
        self._ram: OrderedDict[str, PrefixKVEntry] = OrderedDict()
        self._dirty_keys: list[str] = []
        self._ram_bytes = 0
        self.hits_ram = 0
        self.hits_disk = 0
        self.misses = 0
        self.saves = 0

    def _disk_path(self, key: str, pos: int) -> Path:
        return self.cache_dir / f"kv_{pos:06d}_{key}.kvp"

    def has_key(self, key: str, pos: int) -> bool:
        with self._lock:
            if key in self._ram:
                return True
        return self._disk_path(key, pos).is_file()

    def lookup_longest(self, ids: list[int], max_pos: int | None = None) -> PrefixKVEntry | None:
        """Find and load the longest `128`-token-aligned cached prefix `P <= min(len(ids) - 1, max_pos)`."""
        limit = len(ids) - 1
        if max_pos is not None:
            limit = min(limit, max_pos)
        if limit < BLOCK_TOKENS:
            self.misses += 1
            return None
        chain = compute_prefix_hashes(ids[: (limit // BLOCK_TOKENS) * BLOCK_TOKENS], BLOCK_TOKENS)
        for pos, key in reversed(chain):
            entry = self.get(key, pos)
            if entry is not None and entry.ids == list(ids[:pos]):
                return entry
        self.misses += 1
        return None

    def get(self, key: str, pos: int) -> PrefixKVEntry | None:
        with self._lock:
            ent = self._ram.get(key)
            if ent is not None:
                self._ram.move_to_end(key)
                self.hits_ram += 1
                return ent
        path = self._disk_path(key, pos)
        if not path.is_file():
            return None
        try:
            ent = self._read_disk_entry(path)
        except Exception:
            return None
        with self._lock:
            self._insert_ram_locked(ent)
            self.hits_disk += 1
        return ent

    def put(self, entry: PrefixKVEntry, persist_disk: bool = True) -> None:
        assert entry.pos > 0 and entry.pos % BLOCK_TOKENS == 0, f"PrefixKVEntry pos={entry.pos} must be 128-aligned"
        with self._lock:
            self._insert_ram_locked(entry)
            self.saves += 1
            if not persist_disk and self.max_disk_bytes > 0 and entry.key in self._ram:
                if entry.key not in self._dirty_keys:
                    self._dirty_keys.append(entry.key)
        if persist_disk and self.max_disk_bytes > 0:
            self._write_disk_entry(entry)
            self._evict_disk_if_needed()

    def flush_pending_disk(self) -> int:
        """Persist queued RAM entries to NVMe while idle (after `done: true`), avoiding PCIe RC 0xc0 contention."""
        if self.max_disk_bytes <= 0:
            return 0
        with self._lock:
            keys = list(self._dirty_keys)
            self._dirty_keys.clear()
            entries = [self._ram[k] for k in keys if k in self._ram]
        written = 0
        for ent in entries:
            try:
                self._write_disk_entry(ent)
                written += 1
            except Exception:
                pass
        if written > 0:
            self._evict_disk_if_needed()
        return written

    def _insert_ram_locked(self, entry: PrefixKVEntry) -> None:
        old = self._ram.pop(entry.key, None)
        if old is not None:
            self._ram_bytes -= old.total_bytes
        if entry.total_bytes > self.max_ram_bytes:
            return
        while self._ram and self._ram_bytes + entry.total_bytes > self.max_ram_bytes:
            _, victim = self._ram.popitem(last=False)
            self._ram_bytes -= victim.total_bytes
        self._ram[entry.key] = entry
        self._ram_bytes += entry.total_bytes

    def _write_disk_entry(self, entry: PrefixKVEntry) -> None:
        target = self._disk_path(entry.key, entry.pos)
        if target.is_file():
            try:
                os.utime(target, None)
                return
            except OSError:
                pass
        tmp = self.cache_dir / f".tmp_{os.getpid()}_{threading.get_ident()}_{entry.key}.kvp"
        blobs: list[bytes] = []
        layer_meta: dict[str, dict[str, int]] = {}
        offset = 0

        ids_bytes = np.asarray(entry.ids, dtype=np.uint32).tobytes()
        ids_off, ids_len = offset, len(ids_bytes)
        blobs.append(ids_bytes)
        offset += ids_len

        rings_bytes = np.ascontiguousarray(entry.rings_u16, dtype=np.uint16).tobytes()
        rings_off, rings_len = offset, len(rings_bytes)
        blobs.append(rings_bytes)
        offset += rings_len

        for L in KV_SOURCE_LAYERS:
            ckv_p, ik_p = entry.src_kv[L]
            b_ckv = np.ascontiguousarray(ckv_p, dtype=np.uint16).tobytes() if isinstance(ckv_p, np.ndarray) else bytes(ckv_p)
            b_ik = np.ascontiguousarray(ik_p, dtype=np.uint16).tobytes() if isinstance(ik_p, np.ndarray) else bytes(ik_p)
            layer_meta[str(L)] = {
                "ckv_off": offset,
                "ckv_len": len(b_ckv),
                "ik_off": offset + len(b_ckv),
                "ik_len": len(b_ik),
            }
            blobs.append(b_ckv)
            blobs.append(b_ik)
            offset += len(b_ckv) + len(b_ik)

        hdr_obj = {
            "key": entry.key,
            "pos": entry.pos,
            "codec": entry.codec,
            "n_rings": int(entry.rings_u16.shape[0]),
            "ids_off": ids_off,
            "ids_len": ids_len,
            "rings_off": rings_off,
            "rings_len": rings_len,
            "layers": layer_meta,
            "created_at": entry.created_at,
        }
        hdr_bytes = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
        try:
            with open(tmp, "wb") as f:
                f.write(MAGIC)
                f.write(struct.pack("<I", len(hdr_bytes)))
                f.write(hdr_bytes)
                for b in blobs:
                    f.write(b)
            try:
                dir_st = self.cache_dir.stat()
                if os.geteuid() == 0 and dir_st.st_uid != 0:
                    os.chown(tmp, dir_st.st_uid, dir_st.st_gid)
            except OSError:
                pass
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def _read_disk_entry(self, path: Path) -> PrefixKVEntry:
        raw = path.read_bytes()
        if raw[:8] != MAGIC:
            raise ValueError("Invalid KV file magic")
        hdr_len = struct.unpack("<I", raw[8:12])[0]
        hdr = json.loads(raw[12 : 12 + hdr_len].decode("utf-8"))
        base = 12 + hdr_len
        mv = memoryview(raw)[base:]

        ids_arr = np.frombuffer(mv[hdr["ids_off"] : hdr["ids_off"] + hdr["ids_len"]], dtype=np.uint32).tolist()
        n_rings = int(hdr["n_rings"])
        rings_u16 = (
            np.frombuffer(mv[hdr["rings_off"] : hdr["rings_off"] + hdr["rings_len"]], dtype=np.uint16)
            .reshape(n_rings, WIN_SIZE, CKV_DIM)
            .copy()
        )
        codec = str(hdr["codec"])
        pos = int(hdr["pos"])
        src_kv: dict[int, tuple[Any, Any]] = {}
        for L in KV_SOURCE_LAYERS:
            lm = hdr["layers"][str(L)]
            b_ckv = mv[lm["ckv_off"] : lm["ckv_off"] + lm["ckv_len"]]
            b_ik = mv[lm["ik_off"] : lm["ik_off"] + lm["ik_len"]]
            n_c = pos // KV_SOURCE_RATIOS[L]
            if codec == "bf16":
                ckv_val: Any = np.frombuffer(b_ckv, dtype=np.uint16).reshape(n_c, CKV_DIM).copy()
                ik_val: Any = np.frombuffer(b_ik, dtype=np.uint16).reshape(n_c, IK_DIM).copy()
            else:
                ckv_val = bytes(b_ckv)
                ik_val = bytes(b_ik)
            src_kv[L] = (ckv_val, ik_val)
        try:
            os.utime(path, None)
        except OSError:
            pass
        return PrefixKVEntry(
            key=str(hdr["key"]),
            pos=pos,
            ids=ids_arr,
            codec=codec,
            src_kv=src_kv,
            rings_u16=rings_u16,
            created_at=float(hdr.get("created_at", time.time())),
        )

    def _evict_disk_if_needed(self) -> None:
        try:
            files = []
            total = 0
            for p in self.cache_dir.glob("kv_*.kvp"):
                try:
                    st = p.stat()
                    files.append((st.st_mtime, st.st_size, p))
                    total += st.st_size
                except OSError:
                    continue
            if total <= self.max_disk_bytes:
                return
            files.sort(key=lambda x: x[0])
            for _, sz, p in files:
                if total <= self.max_disk_bytes:
                    break
                try:
                    p.unlink()
                    total -= sz
                except OSError:
                    pass
        except OSError:
            pass

    def build_entry_from_numpy(
        self,
        ids_prefix: list[int],
        src_bf16_u16: dict[int, tuple[np.ndarray, np.ndarray]],
        rings_bf16_u16: np.ndarray,
        key: str | None = None,
        codec: str | None = None,
    ) -> PrefixKVEntry:
        pos = len(ids_prefix)
        assert pos > 0 and pos % BLOCK_TOKENS == 0
        use_codec = codec or self.codec
        if key is None:
            key = compute_prefix_hashes(ids_prefix, BLOCK_TOKENS)[-1][1]
        src_payload: dict[int, tuple[Any, Any]] = {}
        for L in KV_SOURCE_LAYERS:
            ckv_u16, ik_u16 = src_bf16_u16[L]
            if use_codec == "bf16":
                src_payload[L] = (
                    np.ascontiguousarray(ckv_u16, dtype=np.uint16).copy(),
                    np.ascontiguousarray(ik_u16, dtype=np.uint16).copy(),
                )
            elif use_codec == "fp4_890b":
                src_payload[L] = (pack_ckv_890b(ckv_u16), pack_ik_890b(ik_u16))
            else:
                raise ValueError(f"Unsupported codec {use_codec!r}")
        return PrefixKVEntry(
            key=key,
            pos=pos,
            ids=list(ids_prefix),
            codec=use_codec,
            src_kv=src_payload,
            rings_u16=np.ascontiguousarray(rings_bf16_u16, dtype=np.uint16).copy(),
            created_at=time.time(),
        )

    # ---- Tenstorrent dsv41/tt/model.py hooks ----------------------------------------------------------------
    def capture_from_model(
        self,
        model: Any,
        pos: int,
        ids_prefix: list[int],
        full_rings: bool = True,
        key: str | None = None,
        persist_disk: bool = False,
    ) -> PrefixKVEntry:
        """Snapshot global KV (`L2, L8, L14, L20`) + window rings (`20` encoder or `40` all) at 128-aligned `pos`.
        Defaults `persist_disk=False` during active prefill so NVMe writes are deferred to `flush_pending_disk()`
        after `done: true` (zero TTFT overhead and zero PCIe RC 0xc0 contention with Chip 3)."""
        import torch
        from mesh import chip

        assert pos > 0 and pos % BLOCK_TOKENS == 0 and len(ids_prefix) == pos
        n_rings = len(model.layers) if full_rings else 20
        rings_list = []
        for L in range(n_rings):
            t_bf16 = chip(model.layers[L].attn.win)[0, 0].to(torch.bfloat16).contiguous()
            rings_list.append(np.frombuffer(t_bf16.view(torch.uint16).numpy().tobytes(), dtype=np.uint16).reshape(WIN_SIZE, CKV_DIM))
        if full_rings and getattr(model, "drafter", None) is not None:
            for dblk in getattr(model.drafter, "blocks", ()):
                t_bf16 = chip(dblk.attn.win)[0, 0].to(torch.bfloat16).contiguous()
                rings_list.append(np.frombuffer(t_bf16.view(torch.uint16).numpy().tobytes(), dtype=np.uint16).reshape(WIN_SIZE, CKV_DIM))
        rings_u16 = np.stack(rings_list, axis=0)

        import ttnn

        src_u16: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for L in KV_SOURCE_LAYERS:
            a = model.layers[L].attn
            n_c = pos // KV_SOURCE_RATIOS[L]
            ckv_dev = a.ckv if (n_c == a.nmax or n_c % 32 != 0) else a.ckv[:, :, :n_c, :]
            ik_dev = a.ik if (n_c == a.nmax or n_c % 32 != 0) else a.ik[:, :, :n_c, :]
            ckv_t = chip(ckv_dev)[0, 0, :n_c].to(torch.bfloat16).contiguous()
            ik_t = chip(ik_dev)[0, 0, :n_c].to(torch.bfloat16).contiguous()
            if ckv_dev is not a.ckv:
                ttnn.deallocate(ckv_dev)
            if ik_dev is not a.ik:
                ttnn.deallocate(ik_dev)
            ckv_arr = np.frombuffer(ckv_t.view(torch.uint16).numpy().tobytes(), dtype=np.uint16).reshape(n_c, CKV_DIM).copy()
            ik_arr = np.frombuffer(ik_t.view(torch.uint16).numpy().tobytes(), dtype=np.uint16).reshape(n_c, IK_DIM).copy()
            src_u16[L] = (ckv_arr, ik_arr)

        entry = self.build_entry_from_numpy(ids_prefix, src_u16, rings_u16, key=key)
        self.put(entry, persist_disk=persist_disk)
        return entry

    def restore_to_model(self, model: Any, entry: PrefixKVEntry, require_full_rings: bool = False) -> int:
        """Restore `entry` onto `model` IN-PLACE via `copy_host_to_device_tensor` (zero device allocations!)
        so active `DecodeTrace` buffers are never overwritten and `_sig()` tensor IDs never go stale."""
        import torch
        import ttnn
        from mesh import rep, to_dev

        if require_full_rings and not entry.has_full_rings:
            raise ValueError(f"Prefix entry pos={entry.pos} only has encoder rings ({entry.rings_u16.shape[0]}), need 40")

        mapper = rep(model.dev)
        n_rings = min(int(entry.rings_u16.shape[0]), len(model.layers))
        for L in range(n_rings):
            ring_f32 = torch.from_numpy(bf16_bits_to_f32(entry.rings_u16[L])).view(1, 1, WIN_SIZE, CKV_DIM).contiguous()
            a = model.layers[L].attn
            if getattr(a, "win", None) is not None and tuple(a.win.shape) == (1, 1, WIN_SIZE, CKV_DIM):
                h_win = ttnn.from_torch(ring_f32, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
                ttnn.copy_host_to_device_tensor(h_win, a.win)
            else:
                a.win = to_dev(model.dev, ring_f32)
        drafter = getattr(model, "drafter", None)
        if drafter is not None and getattr(drafter, "blocks", None):
            d_blocks = drafter.blocks
            base_r = len(model.layers)
            if int(entry.rings_u16.shape[0]) >= base_r + len(d_blocks):
                for b_i, dblk in enumerate(d_blocks):
                    ring_f32 = torch.from_numpy(bf16_bits_to_f32(entry.rings_u16[base_r + b_i])).view(1, 1, WIN_SIZE, CKV_DIM).contiguous()
                    h_win = ttnn.from_torch(ring_f32, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
                    ttnn.copy_host_to_device_tensor(h_win, dblk.attn.win)
            elif entry.has_full_rings:
                h_zd = _host_zero_tile(model.dev, (1, 1, WIN_SIZE, CKV_DIM), ttnn.bfloat16)
                for dblk in d_blocks:
                    ttnn.copy_host_to_device_tensor(h_zd, dblk.attn.win)

        spec_dec = getattr(model, "_spec_decoder", None)
        has_active_trace = (
            getattr(model, "_trace", None) is not None
            or bool(getattr(spec_dec, "_va_tids", None))
            or getattr(spec_dec, "_mx_moe_tid", None) is not None
            or getattr(drafter, "_draft_tid", None) is not None
        )
        for L in KV_SOURCE_LAYERS:
            a = model.layers[L].attn
            ckv_u16, ik_u16 = entry.unpack_layer_bf16(L)
            n_c = ckv_u16.shape[0]
            if n_c > a.nmax:
                raise ValueError(f"Cached prefix n_c={n_c} exceeds layer {L} nmax={a.nmax} (increase max_ctx)")

            if getattr(a, "_st_bufs", None) is not None:
                bk, bs = a.st_bufs()
                h_zst = _host_zero_tile(model.dev, (1, 1, 1, CKV_DIM), ttnn.bfloat16)
                ttnn.copy_host_to_device_tensor(h_zst, bk)
                ttnn.copy_host_to_device_tensor(h_zst, bs)
            a.st = None

            if (
                not has_active_trace
                and 0 < n_c < a.nmax
                and (n_c % 32) == 0
                and getattr(a, "ckv", None) is not None
                and getattr(a, "ik", None) is not None
            ):
                from rope_cache_op import copy_rows_inplace

                ckv_sub = torch.from_numpy(bf16_bits_to_f32(ckv_u16)).view(1, 1, n_c, CKV_DIM).contiguous()
                ik_sub = torch.from_numpy(bf16_bits_to_f32(ik_u16)).view(1, 1, n_c, IK_DIM).contiguous()
                ckv_dev = to_dev(model.dev, ckv_sub)
                ik_dev = to_dev(model.dev, ik_sub)
                copy_rows_inplace(a.ckv, ckv_dev, 0)
                copy_rows_inplace(a.ik, ik_dev, 0)
                ckv_512 = getattr(a, "ckv_512", None)
                if ckv_512 is not None and ckv_512 is not a.ckv:
                    w512 = int(ckv_512.shape[2])
                    if n_c >= w512:
                        sl512 = ckv_dev if n_c == w512 else ckv_dev[:, :, :w512, :]
                        copy_rows_inplace(ckv_512, sl512, 0)
                        if sl512 is not ckv_dev:
                            ttnn.deallocate(sl512)
                    else:
                        c512_full = torch.zeros((1, 1, w512, CKV_DIM), dtype=torch.float32)
                        c512_full[0, 0, :n_c] = ckv_sub[0, 0]
                        h_512 = ttnn.from_torch(
                            c512_full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper
                        )
                        ttnn.copy_host_to_device_tensor(h_512, ckv_512)
                ttnn.deallocate(ckv_dev)
                ttnn.deallocate(ik_dev)
                ckv_bufs = getattr(a, "_ckv_bufs", None)
                if isinstance(ckv_bufs, dict) and ckv_bufs:
                    for bw, buf in list(ckv_bufs.items()):
                        c_sub = torch.zeros((1, 1, bw, CKV_DIM), dtype=torch.float32)
                        take = min(bw, n_c)
                        c_sub[0, 0, :take] = ckv_sub[0, 0, :take]
                        h_sub = ttnn.from_torch(
                            c_sub, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper
                        )
                        ttnn.copy_host_to_device_tensor(h_sub, buf)
                continue

            ckv_full = torch.zeros((1, 1, a.nmax, CKV_DIM), dtype=torch.float32)
            ik_full = torch.zeros((1, 1, a.nmax, IK_DIM), dtype=torch.float32)
            if n_c > 0:
                ckv_full[0, 0, :n_c] = torch.from_numpy(bf16_bits_to_f32(ckv_u16))
                ik_full[0, 0, :n_c] = torch.from_numpy(bf16_bits_to_f32(ik_u16))

            if getattr(a, "ckv", None) is not None and tuple(a.ckv.shape) == (1, 1, a.nmax, CKV_DIM):
                h_ckv = ttnn.from_torch(ckv_full.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
                ttnn.copy_host_to_device_tensor(h_ckv, a.ckv)
            else:
                a.ckv = to_dev(model.dev, ckv_full)

            if getattr(a, "ik", None) is not None and tuple(a.ik.shape) == (1, 1, a.nmax, IK_DIM):
                h_ik = ttnn.from_torch(ik_full.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
                ttnn.copy_host_to_device_tensor(h_ik, a.ik)
            else:
                a.ik = to_dev(model.dev, ik_full)

            ckv_512 = getattr(a, "ckv_512", None)
            if ckv_512 is not None and ckv_512 is not a.ckv:
                w512 = int(ckv_512.shape[2])
                h_512 = ttnn.from_torch(
                    ckv_full[:, :, :w512, :].contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=mapper,
                )
                ttnn.copy_host_to_device_tensor(h_512, ckv_512)
            ckv_bufs = getattr(a, "_ckv_bufs", None)
            if isinstance(ckv_bufs, dict) and ckv_bufs:
                for bw, buf in list(ckv_bufs.items()):
                    h_sub = ttnn.from_torch(
                        ckv_full[:, :, :bw, :].contiguous(),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        mesh_mapper=mapper,
                    )
                    ttnn.copy_host_to_device_tensor(h_sub, buf)

        clear_s1_p32_caches_in_place(model.dev)
        if getattr(model, "tap", None) is not None:
            model.tap._next_pred = None
            model.tap._armed_vpred = False
            if hasattr(model.tap, "_clear_pred"):
                model.tap._clear_pred()

        model.pos = entry.pos
        model.ids = list(entry.ids)
        model._unfed_tok = None
        model.engram_host.hist = model.engram_host.token_map[np.asarray(entry.ids, dtype=np.int64)].tolist()
        tr = getattr(model, "_trace", None)
        if tr is not None:
            tr._ctx_ready = None
            if getattr(tr, "ctx", None) is not None:
                tr.ctx.pos = None
        # Reset shared transient prefill fields IN-PLACE without replacing `model.shared` object reference
        sh = model.shared
        sh.compress_kv = None
        sh.index_k = None
        sh.mask_c = None
        sh.masks = None
        sh.__dict__.pop("cache", None)
        ttnn.synchronize_device(model.dev)
        return entry.pos

    def capture_from_dmk(
        self,
        dmk: Any,
        pos: int,
        ids_prefix: list[int],
        *,
        persist_disk: bool = False,
        key: str | None = None,
    ) -> PrefixKVEntry:
        """Capture a 128-aligned 40-layer `PrefixKVEntry` directly from `dmk.store.kv_t`."""
        assert pos >= BLOCK_TOKENS and pos % BLOCK_TOKENS == 0, f"Prefix checkpoint pos={pos} must be 128-aligned"
        assert len(ids_prefix) == pos
        src_u16, rings_u16 = read_kv_arrays_from_dmk_store(dmk, pos)
        entry = self.build_entry_from_numpy(ids_prefix, src_u16, rings_u16, key=key)
        self.put(entry, persist_disk=persist_disk)
        return entry

    def restore_to_dmk(
        self,
        dmk: Any,
        entry: PrefixKVEntry,
        *,
        require_full_rings: bool = True,
    ) -> int:
        """Restore a cached `PrefixKVEntry` directly into `dmk.store.kv_t` and seed `dmk.engram_hasher`."""
        if require_full_rings and not entry.has_full_rings:
            raise ValueError(
                f"Prefix entry pos={entry.pos} only has encoder rings ({entry.rings_u16.shape[0]}), need 40"
            )
        if entry.pos > int(dmk.store.max_seq):
            raise ValueError(f"Cached prefix pos={entry.pos} exceeds dmk.store.max_seq={dmk.store.max_seq}")
        src_u16: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for L in KV_SOURCE_LAYERS:
            src_u16[L] = entry.unpack_layer_bf16(L)
        sync_kv_arrays_to_dmk_store(dmk, src_u16, entry.rings_u16[:TOTAL_LAYERS], entry.pos)
        dmk.engram_hasher.seed_prompt(entry.ids, start_pos=0)
        return int(entry.pos)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "codec": self.codec,
                "ram_entries": len(self._ram),
                "ram_bytes": self._ram_bytes,
                "hits_ram": self.hits_ram,
                "hits_disk": self.hits_disk,
                "misses": self.misses,
                "saves": self.saves,
                "cache_dir": str(self.cache_dir),
            }


_HOST_ZERO_CACHE: dict[tuple[Any, ...], Any] = {}


def _host_zero_tile(dev: Any, shape: tuple[int, ...], dtype: Any) -> Any:
    """Return a cached host-only replicated TILE_LAYOUT zero tensor (`0` device DRAM allocations)."""
    import torch
    import ttnn
    import mesh as _mesh

    key = (int(_mesh.MESH_EPOCH), tuple(int(d) for d in shape), str(dtype))
    h_t = _HOST_ZERO_CACHE.get(key)
    if h_t is None:
        torch_dt = torch.float32 if "float32" in str(dtype) else torch.bfloat16
        h_t = ttnn.from_torch(
            torch.zeros(shape, dtype=torch_dt),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=_mesh.rep(dev),
        )
        _HOST_ZERO_CACHE[key] = h_t
    return h_t


def clear_s1_p32_caches_in_place(dev: Any) -> None:
    """Zero persistent `s=1` fp32 softmax buffers (`_P32` and fp32 `_ROWS`) IN-PLACE (`0` device allocations).

    `MODE_ATTN_SOFTMAX` (`rope_cache.cpp`) writes `p32_buf(dev, k)` only up to `n_win_tiles + n_ckv_tiles`;
    whenever `model.pos` decreases (boot warmup reset, `M == 0` reset, or `PrefixKVCache` restore), higher
    tiles must be zeroed so `mm(p32_buf, keys)` never reads stale probabilities from an earlier longer pos.
    """
    if dev is None:
        return
    import ttnn
    import mesh as _mesh
    import rope_cache_op

    ep_cur = _mesh.MESH_EPOCH
    for (ep, k_p), buf_p in list(getattr(rope_cache_op, "_P32", {}).items()):
        if ep == ep_cur and buf_p is not None:
            ttnn.copy_host_to_device_tensor(_host_zero_tile(dev, (1, 8, 1, int(k_p)), ttnn.float32), buf_p)
    for (ep, k_r, dt_s), buf_r in list(getattr(rope_cache_op, "_ROWS", {}).items()):
        if ep == ep_cur and buf_r is not None and "float32" in str(dt_s):
            ttnn.copy_host_to_device_tensor(_host_zero_tile(dev, (1, 1, 8, int(k_r)), ttnn.float32), buf_r)


def reset_model_zero_keep_traces(model: Any) -> None:
    """Reset `model` KV rings, short CSA `ckv_512` / `st_bufs`, `p32_buf`, `tap`, and host state IN-PLACE
    with `0` device allocations so active `DecodeTrace` / `SpecDecoder` / `Drafter` traces stay 100% valid.
    """
    import gc
    import ttnn

    dev = getattr(model, "dev", None)
    if dev is None:
        return

    clear_s1_p32_caches_in_place(dev)

    h_zwin = _host_zero_tile(dev, (1, 1, WIN_SIZE, CKV_DIM), ttnn.bfloat16)
    h_zst = _host_zero_tile(dev, (1, 1, 1, CKV_DIM), ttnn.bfloat16)

    for lyr in getattr(model, "layers", ()):
        a = getattr(lyr, "attn", None)
        if a is None:
            continue
        if getattr(a, "win", None) is not None and tuple(a.win.shape) == (1, 1, WIN_SIZE, CKV_DIM):
            ttnn.copy_host_to_device_tensor(h_zwin, a.win)
        if getattr(lyr, "mode", None) == "full":
            ckv_512 = getattr(a, "ckv_512", None)
            if ckv_512 is not None and ckv_512 is not getattr(a, "ckv", None):
                w512 = int(ckv_512.shape[2])
                ttnn.copy_host_to_device_tensor(_host_zero_tile(dev, (1, 1, w512, CKV_DIM), ttnn.bfloat16), ckv_512)
            ckv_bufs = getattr(a, "_ckv_bufs", None)
            if isinstance(ckv_bufs, dict) and ckv_bufs:
                for bw, buf in list(ckv_bufs.items()):
                    ttnn.copy_host_to_device_tensor(_host_zero_tile(dev, (1, 1, int(bw), CKV_DIM), ttnn.bfloat16), buf)
            if getattr(a, "_st_bufs", None) is not None:
                bk, bs = a.st_bufs()
                ttnn.copy_host_to_device_tensor(h_zst, bk)
                ttnn.copy_host_to_device_tensor(h_zst, bs)
            a.st = None

    for dblk in getattr(getattr(model, "drafter", None), "blocks", ()):
        da = getattr(dblk, "attn", None)
        if da is not None and getattr(da, "win", None) is not None:
            ttnn.copy_host_to_device_tensor(h_zwin, da.win)

    if getattr(model, "tap", None) is not None:
        model.tap._next_pred = None
        model.tap._armed_vpred = False
        if hasattr(model.tap, "_clear_pred"):
            model.tap._clear_pred()

    model.pos = 0
    model.ids = []
    model._unfed_tok = None
    if getattr(model, "engram_host", None) is not None:
        model.engram_host.hist = []

    tr = getattr(model, "_trace", None)
    if tr is not None:
        if tr.stale():
            try:
                tr.release()
            except Exception:
                pass
            model._trace = None
            gc.collect()
        else:
            tr._ctx_ready = None
            if getattr(tr, "ctx", None) is not None:
                tr.ctx.pos = None

    sh = getattr(model, "shared", None)
    if sh is not None:
        sh.compress_kv = None
        sh.index_k = None
        sh.mask_c = None
        sh.masks = None
        sh.__dict__.pop("cache", None)

    ttnn.synchronize_device(dev)


def sync_kv_arrays_to_dmk_store(
    dmk: Any,
    src_u16: dict[int, tuple[np.ndarray, np.ndarray]],
    rings_u16: np.ndarray,
    seq_len: int,
) -> None:
    """Write 40 window rings (`[40, 128, 512] uint16`) + 4 `(ckv, ik)` sources (`L2, L8, L14, L20`)
    directly into `dmk.store.kv_t`'s 12-bank row-interleaved layout without stalling on `{MK}`."""
    store = dmk.store
    torch, ttnn = store.torch, store.ttnn
    seq_len = int(seq_len)
    if seq_len < 0 or seq_len > int(store.max_seq):
        raise ValueError(f"seq_len={seq_len} out of range for dmk.store.max_seq={store.max_seq}")

    n_banks = 12
    n_chips = 8
    win_layer_stride = 12288
    kv_banks = np.zeros((n_banks, int(store.kv_pages_per_bank) * 2048), dtype=np.uint8)

    n_rings = min(int(rings_u16.shape[0]), TOTAL_LAYERS)
    for layer in range(n_rings):
        win_u8 = np.ascontiguousarray(rings_u16[layer], dtype=np.uint16).view(np.uint8).reshape(WIN_SIZE, 1024)
        base = layer * win_layer_stride
        for b in range(n_banks):
            rows_b = win_u8[b::n_banks]
            if rows_b.shape[0]:
                kv_banks[b, base : base + rows_b.shape[0] * 1024] = rows_b.reshape(-1)

    for src in KV_SOURCE_LAYERS:
        if src not in src_u16:
            continue
        ckv_arr, ik_arr = src_u16[src]
        n_c = min(seq_len // KV_SOURCE_RATIOS[src], int(ckv_arr.shape[0]))
        if n_c <= 0:
            continue
        ckv_u8 = np.ascontiguousarray(ckv_arr[:n_c], dtype=np.uint16).view(np.uint8).reshape(n_c, 1024)
        ik_u8 = np.ascontiguousarray(ik_arr[:n_c], dtype=np.uint16).view(np.uint8).reshape(n_c, 256)
        c_off = int(store.kv_layout.ckv_off[src])
        i_off = int(store.kv_layout.ik_off[src])
        for b in range(n_banks):
            cb = ckv_u8[b::n_banks]
            if cb.shape[0]:
                kv_banks[b, c_off : c_off + cb.shape[0] * 1024] = cb.reshape(-1)
            ib = ik_u8[b::n_banks]
            if ib.shape[0]:
                kv_banks[b, i_off : i_off + ib.shape[0] * 256] = ib.reshape(-1)

    interleaved_1 = np.ascontiguousarray(
        kv_banks.view(np.uint16).reshape(n_banks, int(store.kv_pages_per_bank), 1024).transpose(1, 0, 2)
    ).reshape(1, n_banks * int(store.kv_pages_per_bank), 1024)

    if getattr(dmk, "_running", False):
        if hasattr(dmk, "_wait_aux_idle_for_next_token"):
            dmk._wait_aux_idle_for_next_token()
        elif hasattr(dmk, "_drain_cq"):
            dmk._drain_cq(0)
    h_kv = ttnn.from_torch(
        torch.from_numpy(interleaved_1).expand(n_chips, -1, -1),
        dtype=ttnn.uint16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensorToMesh(store.mesh, dim=0),
    )
    ttnn.copy_host_to_device_tensor(h_kv, store.kv_t)
    if getattr(dmk, "_running", False) and getattr(dmk, "aux_id", None) is not None:
        ev = ttnn.record_event(store.mesh, sub_device_ids=[dmk.aux_id])
        ttnn.event_synchronize(ev)
    else:
        ttnn.synchronize_device(store.mesh)


def read_kv_arrays_from_dmk_store(
    dmk: Any,
    seq_len: int,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Read `(src_u16, rings_u16)` at `seq_len` directly from `dmk.store.kv_t`."""
    store = dmk.store
    torch, ttnn = store.torch, store.ttnn
    seq_len = int(seq_len)
    if seq_len < 0 or seq_len > int(store.max_seq):
        raise ValueError(f"seq_len={seq_len} out of range for dmk.store.max_seq={store.max_seq}")

    if getattr(dmk, "_running", False):
        if hasattr(dmk, "_wait_aux_idle_for_next_token"):
            dmk._wait_aux_idle_for_next_token()
        elif hasattr(dmk, "_drain_cq"):
            dmk._drain_cq(0)
    t_host = ttnn.to_torch(store.kv_t, mesh_composer=ttnn.ConcatMeshToTensor(store.mesh, dim=0))
    n_banks = 12
    win_layer_stride = 12288
    u16_0 = np.ascontiguousarray(t_host[0].view(torch.uint16).numpy()).reshape(
        int(store.kv_pages_per_bank), n_banks, 1024
    )
    kv_banks = np.ascontiguousarray(u16_0.transpose(1, 0, 2)).view(np.uint8).reshape(
        n_banks, int(store.kv_pages_per_bank) * 2048
    )

    rings_u16 = np.zeros((TOTAL_LAYERS, WIN_SIZE, CKV_DIM), dtype=np.uint16)
    for layer in range(TOTAL_LAYERS):
        base = layer * win_layer_stride
        win_u8 = np.empty((WIN_SIZE, 1024), dtype=np.uint8)
        for b in range(n_banks):
            n_rb = (WIN_SIZE - 1 - b) // n_banks + 1 if b < WIN_SIZE else 0
            if n_rb > 0:
                win_u8[b::n_banks] = kv_banks[b, base : base + n_rb * 1024].reshape(n_rb, 1024)
        rings_u16[layer] = win_u8.view(np.uint16).reshape(WIN_SIZE, CKV_DIM).copy()

    src_u16: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for src in KV_SOURCE_LAYERS:
        n_c = seq_len // KV_SOURCE_RATIOS[src]
        ckv_u8 = np.empty((n_c, 1024), dtype=np.uint8)
        ik_u8 = np.empty((n_c, 256), dtype=np.uint8)
        c_off = int(store.kv_layout.ckv_off[src])
        i_off = int(store.kv_layout.ik_off[src])
        for b in range(n_banks):
            n_cb = (n_c - 1 - b) // n_banks + 1 if b < n_c else 0
            if n_cb > 0:
                ckv_u8[b::n_banks] = kv_banks[b, c_off : c_off + n_cb * 1024].reshape(n_cb, 1024)
                ik_u8[b::n_banks] = kv_banks[b, i_off : i_off + n_cb * 256].reshape(n_cb, 256)
        src_u16[src] = (
            ckv_u8.view(np.uint16).reshape(n_c, CKV_DIM).copy(),
            ik_u8.view(np.uint16).reshape(n_c, IK_DIM).copy(),
        )
    return src_u16, rings_u16


def choose_elastic_kv_seq(
    required_seq: int,
    current_seq: int,
    max_native_ctx: int = NATIVE_MAX_CTX,
) -> int:
    """Choose the smallest 128-aligned tiered KV arena capacity `>= required_seq` up to `max_native_ctx`."""
    req = int(required_seq)
    cur = int(current_seq)
    cap = int(max_native_ctx)
    if req > cap:
        raise ValueError(f"Requested sequence length {req} exceeds max_ctx={cap}")
    if req <= cur:
        return cur
    for tier in ELASTIC_KV_TIERS:
        if tier >= req and tier <= cap:
            return max(cur, int(tier))
    aligned = ((req + BLOCK_TOKENS - 1) // BLOCK_TOKENS) * BLOCK_TOKENS
    if aligned > cap:
        aligned = (cap // BLOCK_TOKENS) * BLOCK_TOKENS
    if aligned < req:
        raise ValueError(f"Requested sequence length {req} exceeds 128-aligned max_ctx={aligned}")
    return max(cur, int(aligned))


def build_dmk_rope_table_f32(max_seq: int) -> np.ndarray:
    """Build host `[max_seq, 256] float32` RoPE table (win, csa, grp2) using elementwise broadcast multiply."""
    max_seq = int(max_seq)
    dim = 64
    idx = np.arange(0, dim, 2, dtype=np.float32)

    def _freqs_np(seqlen: int, base: float, orig_len: int = 0) -> np.ndarray:
        f = 1.0 / (np.float32(base) ** (idx / np.float32(dim)))
        if orig_len > 0:
            def _cd(r: float) -> float:
                return dim * math.log(orig_len / (r * 2.0 * math.pi)) / (2.0 * math.log(base))

            low = max(math.floor(_cd(32)), 0)
            high = min(math.ceil(_cd(1)), dim - 1)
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


def _select_longest_constant_stride_run(
    slots: list[Any],
    align_mult: int = TOTAL_LAYERS,
) -> tuple[list[Any], list[Any], int]:
    """Select the longest contiguous constant-stride run of DRAM MX slots (aligned to `align_mult`)."""
    if not slots:
        return [], [], 45 * 4352
    ordered = sorted(slots, key=lambda t: int(t.buffer_address()))
    if len(ordered) == 1:
        return ordered, [], 45 * 4352

    best_start = 0
    best_end = 1
    best_stride = int(ordered[1].buffer_address()) - int(ordered[0].buffer_address())
    i = 0
    n = len(ordered)
    while i < n - 1:
        stride = int(ordered[i + 1].buffer_address()) - int(ordered[i].buffer_address())
        j = i + 2
        while j < n and (int(ordered[j].buffer_address()) - int(ordered[j - 1].buffer_address())) == stride:
            j += 1
        if stride > 0 and (j - i) > (best_end - best_start):
            best_start = i
            best_end = j
            best_stride = stride
        i = j - 1

    run = ordered[best_start:best_end]
    if align_mult > 1 and len(run) >= align_mult:
        aligned_len = (len(run) // align_mult) * align_mult
        kept = run[:aligned_len]
        extra = ordered[:best_start] + run[aligned_len:] + ordered[best_end:]
    else:
        kept = run
        extra = ordered[:best_start] + ordered[best_end:]
    return kept, extra, best_stride


def _resolve_mx_store_dir() -> str:
    for cand in (
        os.environ.get("MK_MX_STORE", ""),
        "/dev/shm/mk41/mx",
        "/ramdisk/mk41/mx",
    ):
        if cand and os.path.isdir(cand):
            return cand
    return os.environ.get("MK_MX_STORE", "/dev/shm/mk41/mx")


def ensure_dmk_kv_capacity(
    dmk: Any,
    required_seq: int,
    *,
    preserve_seq_len: int = 0,
    max_native_ctx: int = NATIVE_MAX_CTX,
    skip_zero_if_overwritten: bool = False,
) -> int:
    """Elastically expand `dmk.store.kv_t` + host `rope_table_f32` + `small_ldt_t` + constant-stride `mx_slot_ts`
    up to `1,048,576` (`1M`) native context while preserving `0..36K` maximum MX slot residency at boot."""
    store = dmk.store
    cur_seq = int(store.max_seq)
    target_seq = choose_elastic_kv_seq(required_seq, cur_seq, max_native_ctx=max_native_ctx)
    if target_seq <= cur_seq:
        return cur_seq

    try:
        from mk.engine.decode.dmk_store import KV_CKV_BASE_OFF, KVLayout, build_small_ldt_bank0
    except ImportError:
        from decode.dmk_store import KV_CKV_BASE_OFF, KVLayout, build_small_ldt_bank0  # type: ignore[no-redef]

    torch, ttnn = store.torch, store.ttnn
    t0 = time.perf_counter()
    if getattr(dmk, "_running", False):
        dmk.stop(verify_completion=False)
    ttnn.synchronize_device(store.mesh)

    preserve_seq_len = max(0, min(int(preserve_seq_len), cur_seq))
    n_chips = 8
    n_banks = 12

    old_banks: np.ndarray | None = None
    old_layout = store.kv_layout
    if preserve_seq_len > 0:
        t_host = ttnn.to_torch(store.kv_t, mesh_composer=ttnn.ConcatMeshToTensor(store.mesh, dim=0))
        u16_0 = np.ascontiguousarray(t_host[0].view(torch.uint16).numpy()).reshape(
            int(store.kv_pages_per_bank), n_banks, 1024
        )
        old_banks = np.ascontiguousarray(u16_0.transpose(1, 0, 2)).view(np.uint8).reshape(
            n_banks, int(store.kv_pages_per_bank) * 2048
        ).copy()
        del t_host

    old_n_mx = len(store.mx_slot_ts)
    old_kv_t = store.kv_t
    anchor_high = max(
        int(getattr(store, "dram_logits_base", 0)),
        int(getattr(store, "dram_engram_base", 0)),
        int(getattr(store, "dram_rope_base", 0)),
    )
    old_kv_above_aux = int(old_kv_t.buffer_address()) > anchor_high

    for sl_t in store.mx_slot_ts:
        ttnn.deallocate(sl_t)
    store.mx_slot_ts.clear()

    if old_kv_above_aux:
        ttnn.deallocate(old_kv_t)
        old_kv_t = None

    kv_probe = KVLayout(0, max_seq=target_seq)
    new_pages = int(kv_probe.pages_per_bank)
    new_kv_t = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, n_banks * new_pages, 1024]),
        ttnn.uint16,
        ttnn.ROW_MAJOR_LAYOUT,
        store.mesh,
        ttnn.DRAM_MEMORY_CONFIG,
    )

    mv = ttnn.get_memory_view(store.mesh, ttnn.BufferType.DRAM)
    free_per_bank = int(getattr(mv, "total_bytes_free_per_bank", 0))
    reserve_bytes = 512 * 1024
    slot_bytes_per_bank = 45 * 4352
    avail_slots = min(4400, max(0, (free_per_bank - reserve_bytes) // slot_bytes_per_bank))
    mx_shape = ttnn.Shape([1, 540, 1088])
    raw_slots = [
        ttnn.allocate_tensor_on_device(
            mx_shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, store.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        for _ in range(int(avail_slots))
    ]
    kept_slots, extra_slots, slot_stride = _select_longest_constant_stride_run(raw_slots, align_mult=TOTAL_LAYERS)
    for ex_t in extra_slots:
        ttnn.deallocate(ex_t)
    if old_kv_t is not None:
        ttnn.deallocate(old_kv_t)
        old_kv_t = None

    if len(kept_slots) < 240:
        raise RuntimeError(
            f"Insufficient contiguous DRAM MX slots after elastic KV growth to {target_seq}: "
            f"got {len(kept_slots)} slots (< 240)"
        )

    store.kv_t = new_kv_t
    store.kv_pages_per_bank = new_pages
    store.kv_dram_base = int(new_kv_t.buffer_address())
    store.dram_kv_base = store.kv_dram_base
    store.max_seq = target_seq
    store.kv_layout = KVLayout(store.dram_kv_base, max_seq=target_seq)
    store.mx_slot_ts = kept_slots
    store.n_mx_slots = len(kept_slots)
    store.shared_dram_base = int(kept_slots[0].buffer_address())
    store.mx_slot_stride = int(slot_stride)

    if hasattr(store, "ensure_rope"):
        store.ensure_rope(target_seq)
    elif int(store.rope_table_f32.shape[0]) < target_seq:
        store.rope_table_f32 = build_dmk_rope_table_f32(target_seq)

    bank0_payload, store.patched_ldts = build_small_ldt_bank0(
        res_dir=store.res_dir,
        geom=store.geom,
        dram_small_base=store.dram_ldt_base,
        kv_layout=store.kv_layout,
        shared_dram_base=store.shared_dram_base,
    )
    small_pages_b0 = int(bank0_payload.shape[1])
    small_img = np.zeros((n_chips, n_banks * small_pages_b0, 1024), dtype=np.uint16)
    small_img[:, 0::n_banks, :] = bank0_payload
    h_small = ttnn.from_torch(
        torch.from_numpy(small_img),
        dtype=ttnn.uint16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensorToMesh(store.mesh, dim=0),
    )
    ttnn.copy_host_to_device_tensor(h_small, store.small_ldt_t)

    if old_banks is not None and preserve_seq_len > 0:
        new_banks = np.zeros((n_banks, new_pages * 2048), dtype=np.uint8)
        new_banks[:, :KV_CKV_BASE_OFF] = old_banks[:, :KV_CKV_BASE_OFF]
        for src in KV_SOURCE_LAYERS:
            n_c = preserve_seq_len // KV_SOURCE_RATIOS[src]
            if n_c <= 0:
                continue
            old_c = int(old_layout.ckv_off[src])
            new_c = int(store.kv_layout.ckv_off[src])
            old_i = int(old_layout.ik_off[src])
            new_i = int(store.kv_layout.ik_off[src])
            for b in range(n_banks):
                n_cb = (n_c - 1 - b) // n_banks + 1 if b < n_c else 0
                if n_cb > 0:
                    new_banks[b, new_c : new_c + n_cb * 1024] = old_banks[b, old_c : old_c + n_cb * 1024]
                    new_banks[b, new_i : new_i + n_cb * 256] = old_banks[b, old_i : old_i + n_cb * 256]
        del old_banks
        interleaved_1 = np.ascontiguousarray(
            new_banks.view(np.uint16).reshape(n_banks, new_pages, 1024).transpose(1, 0, 2)
        ).reshape(1, n_banks * new_pages, 1024)
        h_kv = ttnn.from_torch(
            torch.from_numpy(interleaved_1).expand(n_chips, -1, -1),
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(store.mesh, dim=0),
        )
        ttnn.copy_host_to_device_tensor(h_kv, store.kv_t)
        del new_banks, interleaved_1, h_kv
    elif not skip_zero_if_overwritten:
        z_1 = torch.zeros((1, n_banks * new_pages, 1024), dtype=torch.uint16)
        hz = ttnn.from_torch(
            z_1.expand(n_chips, -1, -1),
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(store.mesh, dim=0),
        )
        ttnn.copy_host_to_device_tensor(hz, store.kv_t)
        del z_1, hz

    ttnn.synchronize_device(store.mesh)

    if isinstance(getattr(dmk, "_zc_cache", None), dict):
        dmk._zc_cache.clear()
    if isinstance(getattr(dmk, "_zc_list", None), list):
        dmk._zc_list = [None] * len(dmk._zc_list)
    if hasattr(dmk, "_zc_pager_ptr"):
        dmk._zc_pager_ptr = 0
    if hasattr(dmk, "_eg_pager_ptr"):
        dmk._eg_pager_ptr = 0
    if getattr(dmk, "_plib", None) is not None and getattr(dmk, "_pager_ptr", None):
        dmk._plib.pager_free(dmk._pager_ptr)
        dmk._pager_ptr = dmk._plib.pager_new(int(store.n_mx_slots), 0x5EA71401, int(dmk.PAGER_WINDOW))
        mx_dir_b = _resolve_mx_store_dir().encode("utf-8")
        rc_mx = int(dmk._plib.pager_open_mx_store_fast(dmk._pager_ptr, mx_dir_b, 0))
        assert rc_mx == 0, f"pager_open_mx_store_fast failed after elastic KV growth: rc={rc_mx}"
        if hasattr(dmk, "_sync_pager_after_reopen"):
            dmk._sync_pager_after_reopen()
        elif getattr(dmk, "zero_copy_mx", False) and hasattr(dmk, "_probe_zero_copy"):
            try:
                dmk.zero_copy_mx = bool(dmk._probe_zero_copy())
            except Exception:
                dmk.zero_copy_mx = False
    dmk._mpd = None
    dmk._mx_pool_uploaded = False
    dmk._warm_dir_blobs = None

    print(
        f"[prefix_kv] elastic DMK KV growth: max_seq {cur_seq} -> {target_seq} "
        f"(preserve={preserve_seq_len}, mx_slots {old_n_mx} -> {store.n_mx_slots}) in {time.perf_counter() - t0:.2f}s",
        file=sys.stderr,
        flush=True,
    )
    return target_seq


def ensure_model_kv_capacity(
    model: Any,
    required_seq: int,
    *,
    preserve_pos: int = 0,
    max_native_ctx: int = NATIVE_MAX_CTX,
) -> int:
    """Elastically expand Track A `Model` (+ optional `Drafter`) RoPE & CSA KV caches up to `1,048,576` (`1M`)."""
    cur_seq = int(model.layers[0].attn.angles.shape[0])
    target_seq = choose_elastic_kv_seq(required_seq, cur_seq, max_native_ctx=max_native_ctx)
    if target_seq <= cur_seq:
        return cur_seq

    import torch
    import ttnn
    from mesh import rep, to_dev
    from rope import freqs
    from rope_cache_op import copy_rows_inplace

    t0 = time.perf_counter()
    preserve_pos = max(0, min(int(preserve_pos), cur_seq))

    if getattr(model, "_spec_decoder", None) is not None and hasattr(model._spec_decoder, "release_mx_moe_trace"):
        try:
            model._spec_decoder.release_mx_moe_trace()
        except Exception:
            pass
    if getattr(model, "drafter", None) is not None and hasattr(model.drafter, "release_traces"):
        try:
            model.drafter.release_traces()
        except Exception:
            pass
    if getattr(model, "_trace", None) is not None:
        try:
            model._trace.release()
        except Exception:
            pass
        model._trace = None

    sh = getattr(model, "shared", None)
    if sh is not None and isinstance(getattr(sh, "mask_bufs", None), dict):
        for mb in list(sh.mask_bufs.values()):
            try:
                ttnn.deallocate(mb)
            except Exception:
                pass
        sh.mask_bufs.clear()
        sh.mask_dec = None

    # Ensure sufficient free DRAM per bank before reallocating larger CSA ckv/ik buffers
    mx = getattr(model, "mx", None)
    if mx is not None and hasattr(mx, "shrink_slots"):
        delta_tok = max(0, target_seq - cur_seq)
        need_pb = int(delta_tok * 3200 // 12) + (32 << 20)
        mv = ttnn.get_memory_view(model.dev, ttnn.BufferType.DRAM)
        free_pb = int(getattr(mv, "total_bytes_free_per_bank", 0))
        if free_pb < need_pb and int(getattr(mx, "n_slots", 0)) > 240:
            drop_slots = -(-(need_pb - free_pb) // (45 * 4352))
            target_slots = max(240, ((int(mx.n_slots) - drop_slots) // TOTAL_LAYERS) * TOTAL_LAYERS)
            if target_slots < int(mx.n_slots):
                mx.shrink_slots(target_slots)

    ang_win = freqs(target_seq, 10000.0)
    ang_csa = freqs(target_seq, 160000.0, 65536)

    for L, lyr in enumerate(model.layers):
        a = lyr.attn
        if getattr(lyr, "mode", None) is None:
            a.angles = ang_win
            continue
        a.angles = ang_csa
        r = int(a.ratio)
        new_nmax = max(1024, -(-(target_seq // r) // 1024) * 1024)
        a.nmax = new_nmax
        if getattr(lyr, "mode", None) == "full":
            old_ckv = a.ckv
            old_ik = a.ik
            old_ckv_512 = getattr(a, "ckv_512", None)
            new_ckv = to_dev(model.dev, torch.zeros(1, 1, new_nmax, CKV_DIM))
            new_ik = to_dev(model.dev, torch.zeros(1, 1, new_nmax, IK_DIM))
            n_copy = min(preserve_pos // r, int(old_ckv.shape[2]))
            if n_copy > 0:
                sl_c = old_ckv if n_copy == int(old_ckv.shape[2]) else old_ckv[:, :, :n_copy, :]
                sl_i = old_ik if n_copy == int(old_ik.shape[2]) else old_ik[:, :, :n_copy, :]
                copy_rows_inplace(new_ckv, sl_c, 0)
                copy_rows_inplace(new_ik, sl_i, 0)
                if sl_c is not old_ckv:
                    ttnn.deallocate(sl_c)
                if sl_i is not old_ik:
                    ttnn.deallocate(sl_i)
            if old_ckv_512 is old_ckv:
                a.ckv_512 = new_ckv if new_nmax <= 512 else to_dev(model.dev, torch.zeros(1, 1, 512, CKV_DIM))
                if a.ckv_512 is not new_ckv and n_copy > 0:
                    n512 = min(n_copy, 512)
                    sl512 = old_ckv[:, :, :n512, :]
                    copy_rows_inplace(a.ckv_512, sl512, 0)
                    ttnn.deallocate(sl512)
            a.ckv = new_ckv
            a.ik = new_ik
            ttnn.deallocate(old_ckv)
            ttnn.deallocate(old_ik)

    drafter = getattr(model, "drafter", None)
    if drafter is not None:
        max_pos_rows = target_seq + 16
        ang_d = freqs(max_pos_rows, 10000.0)
        drafter.angles = ang_d
        drafter.max_pos_rows = max_pos_rows
        for dblk in getattr(drafter, "blocks", ()):
            if hasattr(dblk, "attn"):
                dblk.attn.angles = ang_d
        for attr_d in ("cos_all_dev", "sin_all_dev"):
            old_dt = getattr(drafter, attr_d, None)
            if old_dt is not None:
                try:
                    ttnn.deallocate(old_dt)
                except Exception:
                    pass
        cos_all = torch.repeat_interleave(torch.cos(ang_d), 2, dim=-1).to(torch.bfloat16).view(1, 1, max_pos_rows, 64)
        sin_all = torch.repeat_interleave(torch.sin(ang_d), 2, dim=-1).to(torch.bfloat16).view(1, 1, max_pos_rows, 64)
        drafter.cos_all_dev = ttnn.from_torch(
            cos_all, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=model.dev, mesh_mapper=rep(model.dev)
        )
        drafter.sin_all_dev = ttnn.from_torch(
            sin_all, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=model.dev, mesh_mapper=rep(model.dev)
        )

    ttnn.synchronize_device(model.dev)
    print(
        f"[prefix_kv] elastic Model KV growth: max_pos {cur_seq} -> {target_seq} "
        f"(preserve={preserve_pos}) in {time.perf_counter() - t0:.2f}s",
        file=sys.stderr,
        flush=True,
    )
    return target_seq
