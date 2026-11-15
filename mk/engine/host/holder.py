#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import fcntl
import glob
import json
import mmap
import os
import re
import resource
import signal
import struct
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
MK_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OVERHANG_ROOT = os.path.dirname(MK_ROOT)
if OVERHANG_ROOT not in sys.path:
    sys.path.insert(0, OVERHANG_ROOT)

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


def get_host_ext() -> ctypes.CDLL:
    so_path = os.path.join(HERE, "_host_ext.so")
    lib = ctypes.CDLL(so_path)
    lib.odirect_load_batch.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(CopyJobDesc),
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(LoadBatchStats),
    ]
    lib.odirect_load_batch.restype = ctypes.c_int
    lib.populate_and_verify_mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.populate_and_verify_mmap.restype = ctypes.c_int
    return lib

MX_MAGIC = 0x3134584D  # 'MX41'
MADV_WILLNEED = 3
MADV_POPULATE_READ = 22

_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
_LIBC.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_LIBC.mmap.restype = ctypes.c_void_p
_LIBC.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_LIBC.munmap.restype = ctypes.c_int
_LIBC.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_LIBC.madvise.restype = ctypes.c_int
_LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
_LIBC.mincore.restype = ctypes.c_int
_LIBC.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_LIBC.mlock.restype = ctypes.c_int
PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")


def default_paths(tiny_f03: bool = False) -> Tuple[str, str, str]:
    ovh = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    home_base = "/host_home" if os.path.exists("/host_home/.cache") else os.path.expanduser("~")
    ref_lock = os.path.join(ovh, "mk", "fixtures", ".ref.lock")
    if tiny_f03:
        store_src = os.path.join(ovh, "mk", "weights", "mx_f03")
        snap_src = os.path.join(ovh, "mk", "fixtures", "f03", "ckpt")
    else:
        store_src = os.path.join(ovh, "mk", "weights", "mx")
        snaps = sorted(
            glob.glob(
                os.path.join(
                    home_base,
                    ".cache",
                    "huggingface",
                    "hub",
                    "models--deepseek-ai--DeepSeek-V4.1-Flash",
                    "snapshots",
                    "*",
                )
            )
        )
        snap_src = snaps[-1] if snaps else ""
    return store_src, snap_src, ref_lock


def acquire_ref_lock(lock_path: str, wait_s: float) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o664)
    deadline = time.monotonic() + max(0.0, wait_s)
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.ftruncate(fd, 0)
            os.write(fd, f"mk41-store pid={os.getpid()} time={time.time():.3f}\n".encode())
            return fd
        except BlockingIOError:
            if time.monotonic() >= deadline:
                os.close(fd)
                raise TimeoutError(
                    f"Could not acquire exclusive lock on {lock_path} within {wait_s:.1f}s "
                    "(another CPU-reference job or store holder holds it)"
                )
            time.sleep(0.05)


def inspect_mx_store(store_dir: str) -> List[Dict[str, Any]]:
    mx_files = sorted(glob.glob(os.path.join(store_dir, "L*.mx")))
    if not mx_files:
        raise FileNotFoundError(f"No L*.mx files found in {store_dir}")
    items: List[Dict[str, Any]] = []
    for p in mx_files:
        sz = os.path.getsize(p)
        if sz < 1024:
            raise ValueError(f"Invalid .mx file (size {sz} < 1024): {p}")
        with open(p, "rb") as f:
            b0 = f.read(1024)
            magic, ver, hb, layer, n_exp, n_chips, pps, pb, tpp = struct.unpack_from("<8sIIIIIIII", b0, 0)
            if magic != (b"MK41MX" + bytes([0, 1])):
                raise ValueError(f"Bad MX magic {magic!r} in {p}")
            if magic != (b"MK41MX" + bytes([0, 1])):
                raise ValueError(f"Bad MX magic {magic!r} in {p}")
            shard_bytes, record_bytes, dim, inter, J, D = struct.unpack_from("<QQIIII", b0, 40)
            layout_sha = b0[80:112].hex()
            f.seek(0)
            full_hdr = f.read(hb)
        hdr_crc = struct.unpack_from("<I", full_hdr, hb - 4)[0]
        calc_crc = zlib.crc32(full_hdr[: hb - 4]) & 0xFFFFFFFF
        if calc_crc != hdr_crc:
            raise ValueError(f"Header CRC mismatch in {p}: got 0x{calc_crc:08x} != 0x{hdr_crc:08x}")
        file_bytes = hb + n_exp * record_bytes
        if file_bytes != sz:
            raise ValueError(f"File size mismatch in {p}: stat={sz} vs header={file_bytes}")
        items.append(
            {
                "name": os.path.basename(p),
                "src_path": p,
                "src_offset": 0,
                "nbytes": sz,
                "layer": int(layer),
                "n_experts": int(n_exp),
                "layout_sha": layout_sha[:8],
                "hdr_crc": f"{hdr_crc:08x}",
            }
        )
    return items


def inspect_engram_safetensors(snap_dir: str) -> Tuple[List[int], int, int, List[Dict[str, Any]]]:
    idx_path = os.path.join(snap_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        weight_map = json.load(open(idx_path))["weight_map"]
    else:
        st_files = sorted(glob.glob(os.path.join(snap_dir, "*.safetensors")))
        if not st_files:
            raise FileNotFoundError(f"No safetensors found in {snap_dir}")
        shard_name = os.path.basename(st_files[0])
        with open(st_files[0], "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        weight_map = {k: shard_name for k in hdr.keys() if k != "__metadata__"}

    pat = re.compile(r"^layers\.(\d+)\.engram\.embed\.(weight|scale)$")
    layers_set = set()
    for k in weight_map:
        m = pat.match(k)
        if m:
            layers_set.add(int(m.group(1)))
    engram_layers = sorted(layers_set)
    if not engram_layers:
        raise ValueError(f"No layers.*.engram.embed.(weight|scale) found in {snap_dir}")

    header_cache: Dict[str, Tuple[int, Dict[str, Any]]] = {}
    items: List[Dict[str, Any]] = []
    w_row_bytes = 0
    s_row_bytes = 0

    for l in engram_layers:
        for kind in ("weight", "scale"):
            key = f"layers.{l}.engram.embed.{kind}"
            shard_rel = weight_map[key]
            shard_path = os.path.join(snap_dir, shard_rel)
            if shard_path not in header_cache:
                with open(shard_path, "rb") as f:
                    hlen = struct.unpack("<Q", f.read(8))[0]
                    hdr = json.loads(f.read(hlen))
                header_cache[shard_path] = (8 + hlen, hdr)
            data_base, hdr = header_cache[shard_path]
            meta = hdr[key]
            off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            nbytes = off1 - off0
            shape = list(meta["shape"])
            if kind == "weight":
                w_row_bytes = int(shape[1])
            else:
                s_row_bytes = int(shape[1])
            items.append(
                {
                    "name": f"L{l:02d}_{kind}.bin",
                    "tensor": key,
                    "layer": l,
                    "kind": kind,
                    "dtype": meta["dtype"],
                    "shape": shape,
                    "src_path": shard_path,
                    "src_offset": data_base + off0,
                    "nbytes": nbytes,
                }
            )
    return engram_layers, w_row_bytes, s_row_bytes, items


class RawMmap:
    def __init__(self, addr: int, sz: int):
        self.addr = addr
        self.sz = sz

    def close(self) -> None:
        if self.addr:
            _LIBC.munmap(ctypes.c_void_p(self.addr), ctypes.c_size_t(self.sz))
            self.addr = 0


def open_and_populate_mmaps(paths: List[str]) -> Tuple[List[int], List[RawMmap], int, int, int, int]:
    fds: List[int] = []
    mmaps: List[RawMmap] = []
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    pop_ok = 1
    pages_total = 0
    pages_res = 0

    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        sz = os.fstat(fd).st_size
        fds.append(fd)
        if sz == 0:
            pop_ok = 0
            continue
        addr = _LIBC.mmap(None, sz, 1, 1, fd, 0)
        if not addr or addr == (1 << 64) - 1:
            pop_ok = 0
            continue
        mmaps.append(RawMmap(int(addr), int(sz)))
        pt = ctypes.c_uint64(0)
        pr = ctypes.c_uint64(0)
        rc = get_host_ext().populate_and_verify_mmap(
            ctypes.c_void_p(addr),
            ctypes.c_uint64(sz),
            ctypes.byref(pt),
            ctypes.byref(pr),
        )
        pages_total += int(pt.value)
        pages_res += int(pr.value)
        if rc != 0:
            pop_ok = 0

    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    maj_delta = int(ru1.ru_majflt - ru0.ru_majflt)
    if maj_delta != 0:
        pop_ok = 0
    return fds, mmaps, pop_ok, maj_delta, pages_total, pages_res


def open_populate_and_mlock_parallel(
    paths: List[str], n_threads: int = 16, do_mlock: bool = True
) -> Tuple[List[int], List[RawMmap], int, int, int, int, int]:
    fds: List[int] = []
    mmaps: List[RawMmap] = []
    ru0 = resource.getrusage(resource.RUSAGE_SELF)

    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        sz = os.fstat(fd).st_size
        fds.append(fd)
        if sz == 0:
            mmaps.append(RawMmap(0, 0))
            continue
        addr = _LIBC.mmap(None, sz, 1, 1, fd, 0)
        if not addr or addr == (1 << 64) - 1:
            mmaps.append(RawMmap(0, 0))
            continue
        mmaps.append(RawMmap(int(addr), int(sz)))

    lib = get_host_ext()

    def _work(mm: RawMmap) -> Tuple[int, int, int, int]:
        if not mm.addr or mm.sz == 0:
            return (0, 0, 0, 0)
        pt = ctypes.c_uint64(0)
        pr = ctypes.c_uint64(0)
        rc = lib.populate_and_verify_mmap(
            ctypes.c_void_p(mm.addr),
            ctypes.c_uint64(mm.sz),
            ctypes.byref(pt),
            ctypes.byref(pr),
        )
        mlk_ok = 1
        if do_mlock:
            if _LIBC.mlock(ctypes.c_void_p(mm.addr), ctypes.c_size_t(mm.sz)) != 0:
                mlk_ok = 0
        return (1 if rc == 0 else 0, mlk_ok, int(pt.value), int(pr.value))

    pop_ok = 1
    mlock_all_ok = 1
    pages_total = 0
    pages_res = 0
    workers = max(1, min(int(n_threads), max(1, len(mmaps))))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ok_i, mlk_i, pt_i, pr_i in pool.map(_work, mmaps):
            if not ok_i:
                pop_ok = 0
            if not mlk_i:
                mlock_all_ok = 0
            pages_total += pt_i
            pages_res += pr_i

    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    maj_delta = int(ru1.ru_majflt - ru0.ru_majflt)
    return fds, mmaps, pop_ok, mlock_all_ok, maj_delta, pages_total, pages_res


def main() -> int:
    ap = argparse.ArgumentParser(description="mk41 /dev/shm weight + Engram store holder")
    ap.add_argument("--tiny-f03", action="store_true", help="Use tiny mx_f03 + f03/ckpt store")
    ap.add_argument("--store-src", default=os.environ.get("MK_STORE_SRC", ""))
    ap.add_argument("--snap-src", default=os.environ.get("MK_SNAP_SRC", ""))
    ap.add_argument("--shm-dir", default=os.environ.get("MK_SHM_DIR", "/dev/shm/mk41"))
    ap.add_argument("--ref-lock", default=os.environ.get("MK_REF_LOCK", ""))
    ap.add_argument("--ref-wait-s", type=float, default=float(os.environ.get("MK_REF_WAIT_S", "30.0")))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("MK_HOLDER_THREADS", "16")))
    ap.add_argument("--stripe-mb", type=int, default=16)
    ap.add_argument(
        "--engram-mode",
        choices=("auto", "nvme", "shm"),
        default=os.environ.get("MK_ENGRAM_MODE", "auto"),
        help="auto: shm for tiny_f03, nvme safetensors mmap for prod (avoids 491.5 GB > 475 GiB OOM)",
    )
    ap.add_argument("--daemon", action="store_true", help="Hold mmaps and .ref.lock until SIGTERM/SIGINT")
    ap.add_argument("--once", action="store_true", help="Load, verify, write READY, and exit")
    ap.add_argument("--hold-s", type=float, default=0.0, help="Hold for N seconds then exit")
    args = ap.parse_args()

    tiny_f03 = args.tiny_f03 or (os.environ.get("MK_TINY_F03", "0") == "1")
    engram_mode = ("shm" if tiny_f03 else "nvme") if args.engram_mode == "auto" else args.engram_mode
    def_store, def_snap, def_lock = default_paths(tiny_f03=tiny_f03)
    store_src = args.store_src or def_store
    snap_src = args.snap_src or def_snap
    ref_lock = args.ref_lock or def_lock
    shm_dir = args.shm_dir
    mode_tag = "tiny_f03" if tiny_f03 else "prod"

    print(
        f"[holder] starting mode={mode_tag} engram_mode={engram_mode} pid={os.getpid()} "
        f"store_src={store_src} snap_src={snap_src} shm_dir={shm_dir} ref_lock={ref_lock}",
        flush=True,
    )

    try:
        lock_fd = acquire_ref_lock(ref_lock, args.ref_wait_s)
    except TimeoutError as e:
        print(f"[holder] ERROR: {e}", file=sys.stderr, flush=True)
        return 75

    mx_dir = os.path.join(shm_dir, "mx")
    engram_dir = os.path.join(shm_dir, "engram")
    ready_path = os.path.join(shm_dir, "READY")
    manifest_path = os.path.join(shm_dir, "manifest.json")

    if os.path.exists(ready_path):
        os.unlink(ready_path)
    os.makedirs(mx_dir, exist_ok=True)
    os.makedirs(engram_dir, exist_ok=True)

    mx_items = inspect_mx_store(store_src)
    engram_layers, w_row_bytes, s_row_bytes, engram_items = inspect_engram_safetensors(snap_src)

    mx_bytes = sum(int(it["nbytes"]) for it in mx_items)
    engram_bytes = sum(int(it["nbytes"]) for it in engram_items)

    if engram_mode == "nvme" and not tiny_f03:
        # Zero-duplication production mode:
        # 1. Symlink /dev/shm/mk41/mx/L*.mx -> store_src/L*.mx and populate + mlock() all 40 MX files
        #    (268.95 GiB / 288.78 GB) directly in the shared kernel page cache so Track A (mk/weights/mx)
        #    and Track B (/dev/shm/mk41/mx) share ONE locked RAM copy with ~205 GiB free headroom.
        # 2. Keep Engram (188.83 GiB / 202.76 GB) mmap-backed on NVMe safetensors (only 12.67 KB/tok read).
        expected_mx = {it["name"] for it in mx_items}
        for fn in os.listdir(mx_dir):
            p = os.path.join(mx_dir, fn)
            if fn not in expected_mx or not os.path.islink(p) or os.readlink(p) != os.path.join(store_src, fn):
                os.unlink(p)
        pin_paths: List[str] = []
        for it in mx_items:
            dp = os.path.join(mx_dir, it["name"])
            it["dst_path"] = dp
            it["storage"] = "mlock_pagecache_symlink"
            if not os.path.lexists(dp):
                os.symlink(it["src_path"], dp)
            pin_paths.append(it["src_path"])

        eg_marker = "NVME_MMAP_MANIFEST.json"
        for fn in os.listdir(engram_dir):
            if fn != eg_marker:
                os.unlink(os.path.join(engram_dir, fn))
        for it in engram_items:
            it["dst_path"] = it["src_path"]
            it["storage"] = "nvme_safetensors"
        eg_marker_path = os.path.join(engram_dir, eg_marker)
        with open(eg_marker_path + ".tmp", "w") as f:
            json.dump(
                {
                    "mode": "nvme_safetensors",
                    "engram_layers": engram_layers,
                    "engram_w_row_bytes": w_row_bytes,
                    "engram_s_row_bytes": s_row_bytes,
                    "engram": engram_items,
                },
                f,
                indent=2,
            )
        os.replace(eg_marker_path + ".tmp", eg_marker_path)

        from engine import RopeTable
        rope_path = os.path.join(shm_dir, "rope_tables.bin")
        RopeTable.materialize_file(rope_path, RopeTable.MAX_SEQ_LEN)
        pin_paths.append(rope_path)

        t0 = time.monotonic()
        fds, mmaps, pop_ok, mlock_ok, maj_delta, pages_total, pages_res = open_populate_and_mlock_parallel(
            pin_paths, n_threads=int(args.threads), do_mlock=True
        )
        wall_s = time.monotonic() - t0
        if not pop_ok or pages_total == 0 or pages_res < pages_total:
            print(
                f"[holder] ERROR: MX populate/verify incomplete: pop_ok={pop_ok} res={pages_res}/{pages_total}",
                file=sys.stderr,
                flush=True,
            )
            for mm in mmaps:
                mm.close()
            for fd in fds:
                os.close(fd)
            os.close(lock_fd)
            return 1
        populate_all_ok = 1
        total_bytes = mx_bytes
        load_s = wall_s
        gbps = (total_bytes / 1e9) / max(1e-6, load_s)
        odirect_used = 0
        store_copy_s = 0.0
        store_populate_s = wall_s
        majflt_total = maj_delta
    else:
        # Remove any unexpected files or symlinks in mx_dir or engram_dir
        expected_mx = {it["name"] for it in mx_items}
        for fn in os.listdir(mx_dir):
            p = os.path.join(mx_dir, fn)
            if fn not in expected_mx or os.path.islink(p):
                os.unlink(p)
        expected_eg = {it["name"] for it in engram_items}
        for fn in os.listdir(engram_dir):
            p = os.path.join(engram_dir, fn)
            if fn not in expected_eg or os.path.islink(p):
                os.unlink(p)

        all_jobs: List[Tuple[bytes, int, int, bytes]] = []
        dst_paths: List[str] = []

        for it in mx_items:
            dp = os.path.join(mx_dir, it["name"])
            it["dst_path"] = dp
            it["storage"] = "shm_tmpfs"
            dst_paths.append(dp)
            all_jobs.append((it["src_path"].encode(), int(it["src_offset"]), int(it["nbytes"]), dp.encode()))

        for it in engram_items:
            dp = os.path.join(engram_dir, it["name"])
            it["dst_path"] = dp
            it["storage"] = "shm_tmpfs"
            dst_paths.append(dp)
            all_jobs.append((it["src_path"].encode(), int(it["src_offset"]), int(it["nbytes"]), dp.encode()))

        n_jobs = len(all_jobs)
        c_jobs = (CopyJobDesc * n_jobs)()
        for idx, (sp, soff, nb, dp) in enumerate(all_jobs):
            c_jobs[idx].src_path = sp
            c_jobs[idx].src_offset = soff
            c_jobs[idx].nbytes = nb
            c_jobs[idx].dst_path = dp

        stats = LoadBatchStats()
        lib = get_host_ext()
        t0 = time.monotonic()
        rc = lib.odirect_load_batch(
            n_jobs,
            c_jobs,
            int(args.threads),
            int(args.stripe_mb) * (1 << 20),
            ctypes.byref(stats),
        )
        wall_s = time.monotonic() - t0
        if rc != 0:
            print(
                f"[holder] ERROR: odirect_load_batch failed rc={rc} err_code={stats.err_code}",
                file=sys.stderr,
                flush=True,
            )
            os.close(lock_fd)
            return 1

        fds, mmaps, pop_ok, maj_delta, pages_total, pages_res = open_and_populate_mmaps(dst_paths)
        mlock_ok = 1
        populate_all_ok = 1 if (stats.populate_ok == 1 and pop_ok == 1) else 0
        total_bytes = mx_bytes + engram_bytes
        load_s = float(stats.load_s + stats.populate_s)
        gbps = (total_bytes / 1e9) / max(1e-6, load_s)
        odirect_used = int(stats.odirect_used)
        store_copy_s = float(stats.load_s)
        store_populate_s = float(stats.populate_s)
        majflt_total = int(stats.majflt_populate + maj_delta)

    info = {
        "mode": mode_tag,
        "engram_mode": engram_mode,
        "mx_mlocked": int(mlock_ok),
        "pid": os.getpid(),
        "timestamp": time.time(),
        "store_src": store_src,
        "snap_src": snap_src,
        "shm_dir": shm_dir,
        "ref_lock": ref_lock,
        "mx_files": len(mx_items),
        "mx_bytes": mx_bytes,
        "engram_layers": engram_layers,
        "engram_w_row_bytes": w_row_bytes,
        "engram_s_row_bytes": s_row_bytes,
        "engram_files": len(engram_items),
        "engram_bytes": engram_bytes,
        "total_bytes": total_bytes,
        "store_load_s": round(load_s, 6),
        "store_copy_s": round(store_copy_s, 6),
        "store_populate_s": round(store_populate_s, 6),
        "wall_s": round(wall_s, 6),
        "store_load_gbps": round(gbps, 4),
        "odirect_used": odirect_used,
        "store_mmap_populated": int(populate_all_ok),
        "majflt_populate": int(majflt_total),
        "pages_total": int(pages_total),
        "pages_resident": int(pages_res),
        "resident_frac": round(pages_res / max(1, pages_total), 6),
    }

    with open(manifest_path + ".tmp", "w") as f:
        json.dump({"summary": info, "mx": mx_items, "engram": engram_items}, f, indent=2)
    os.replace(manifest_path + ".tmp", manifest_path)

    with open(ready_path + ".tmp", "w") as f:
        json.dump(info, f, indent=2)
    os.replace(ready_path + ".tmp", ready_path)

    print(
        f"[holder] READY mode={mode_tag} total={total_bytes / (1024**3):.3f} GiB "
        f"load_s={load_s:.3f}s ({gbps:.2f} GB/s) populated={populate_all_ok} "
        f"res={pages_res}/{pages_total} ({info['resident_frac']:.4f})",
        flush=True,
    )

    if args.once and args.hold_s <= 0:
        for mm in mmaps:
            mm.close()
        for fd in fds:
            os.close(fd)
        os.close(lock_fd)
        return 0

    stop_evt = threading.Event()

    def _on_sig(signum: int, _frame: Any) -> None:
        print(f"[holder] received signal {signum}, shutting down...", flush=True)
        stop_evt.set()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    if args.hold_s > 0:
        stop_evt.wait(timeout=args.hold_s)
    elif args.daemon:
        while not stop_evt.is_set():
            stop_evt.wait(timeout=3600.0)

    for mm in mmaps:
        mm.close()
    for fd in fds:
        os.close(fd)
    os.close(lock_fd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
