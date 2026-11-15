"""Page-cache-free readers for the c07 single-layer replay (mk41 DESIGN 3.2, F18).

The replay runs beside the store holder with ~15 GiB of host slack, so it never maps the checkpoint wholesale and never
grows the page cache: every byte it needs is read with O_DIRECT (falls back to buffered pread + POSIX_FADV_DONTNEED on
file systems without O_DIRECT, e.g. the holder's tmpfs, whose pages are resident anyway).

  SafeTensors(snap)      one tensor by name: header of its shard + one aligned pread of its byte range
  Npz(path)              one member of an UNCOMPRESSED .npz (np.savez) by name, or a row subset of it (leading axis)
  MxStore(dir)           one expert record of mk/weights/mx/L{LL}.mx (c03 format, mk/weights/mx_format.py), CRC-checked
                         against the header and un-packed (independent index maps) to the checkpoint's own bytes
"""
import json
import mmap
import os
import struct
import zipfile
import zlib

import numpy as np

ALIGN = 4096
CHUNK = 64 << 20                       # bytes per preadv (Linux caps one read at 0x7ffff000)
STATS = {"direct_bytes": 0, "buffered_bytes": 0, "reads": 0}


def _read_into(fd, buf, a0, nbytes, direct):
    """Fill buf[0:nbytes] from file offset a0 (aligned when direct). Returns bytes actually read (short at EOF)."""
    got = 0
    mv = memoryview(buf)
    while got < nbytes:
        n = min(CHUNK, nbytes - got)
        r = os.preadv(fd, [mv[got:got + n]], a0 + got)
        STATS["reads"] += 1
        if r <= 0:
            break
        got += r
        if r < n:                          # EOF
            break
    STATS["direct_bytes" if direct else "buffered_bytes"] += got
    return got


def pread(path, off, n):
    """uint8 array of n bytes at file offset off, read without leaving pages in the page cache."""
    if n == 0:
        return np.zeros(0, np.uint8)
    a0 = off // ALIGN * ALIGN
    a1 = (off + n + ALIGN - 1) // ALIGN * ALIGN
    buf = mmap.mmap(-1, a1 - a0)             # anonymous, page aligned (O_DIRECT needs an aligned buffer)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        direct = True
    except OSError:
        fd = os.open(path, os.O_RDONLY)
        direct = False
    try:
        try:
            got = _read_into(fd, buf, a0, a1 - a0, direct)
        except OSError:                       # EINVAL: no O_DIRECT here after all
            if not direct:
                raise
            os.close(fd)
            fd = os.open(path, os.O_RDONLY)
            direct = False
            got = _read_into(fd, buf, a0, a1 - a0, direct)
        if not direct:
            try:
                os.posix_fadvise(fd, a0, a1 - a0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
    finally:
        os.close(fd)
    if got < off - a0 + n:
        raise IOError(f"short read {path} @{off} +{n}: got {got} of {a1 - a0} from {a0}")
    return np.frombuffer(buf, dtype=np.uint8, count=n, offset=off - a0)


def drop_cache(path):
    """Ask the kernel to drop any clean cached pages of a file we read with small buffered reads (headers)."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


# --------------------------------------------------------------------------------------------- safetensors
ST_DT = {"BF16": "bfloat16", "F32": "float32", "F16": "float16", "I8": "int8", "U8": "uint8",
         "F8_E4M3": "float8_e4m3fn", "F8_E8M0": "float8_e8m0fnu", "I32": "int32", "I64": "int64"}
ST_SZ = {"BF16": 2, "F32": 4, "F16": 2, "I8": 1, "U8": 1, "F8_E4M3": 1, "F8_E8M0": 1, "I32": 4, "I64": 8}


class SafeTensors:
    """Tensor-by-name reader over an HF snapshot (model.safetensors.index.json + shard headers)."""

    def __init__(self, snap):
        self.snap = snap
        self.weight_map = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"]
        self._hdr = {}
        self.bytes_read = 0

    def _header(self, fname):
        if fname not in self._hdr:
            p = os.path.join(self.snap, fname)
            raw = pread(p, 0, 8)
            n = struct.unpack("<Q", raw.tobytes())[0]
            hdr = json.loads(pread(p, 8, n).tobytes())
            hdr.pop("__metadata__", None)
            self._hdr[fname] = (p, 8 + n, hdr)
        return self._hdr[fname]

    def meta(self, name):
        p, base, hdr = self._header(self.weight_map[name])
        m = hdr[name]
        return p, base + m["data_offsets"][0], m["data_offsets"][1] - m["data_offsets"][0], m["dtype"], m["shape"]

    def raw(self, name):
        """(uint8 bytes, dtype string, shape)"""
        p, off, n, dt, shape = self.meta(name)
        self.bytes_read += n
        return pread(p, off, n), dt, shape

    def rows(self, name, row_ids):
        """uint8 [len(row_ids), row_bytes] of selected rows of a 2-D tensor (e.g. Engram table rows), one aligned
        read per 4 KiB-page run."""
        p, off, n, dt, shape = self.meta(name)
        rb = int(np.prod(shape[1:])) * ST_SZ[dt]
        row_ids = np.asarray(row_ids, dtype=np.int64)
        out = np.empty((len(row_ids), rb), np.uint8)
        order = np.argsort(row_ids, kind="stable")
        ids = row_ids[order]
        i = 0
        while i < len(ids):                      # coalesce rows whose byte ranges are within 64 KiB of each other
            j = i + 1
            while j < len(ids) and (ids[j] - ids[j - 1]) * rb <= 65536:
                j += 1
            lo, hi = int(ids[i]), int(ids[j - 1])
            blob = pread(p, off + lo * rb, (hi - lo + 1) * rb)
            self.bytes_read += (hi - lo + 1) * rb
            sel = (ids[i:j] - lo)
            out[order[i:j]] = blob.reshape(hi - lo + 1, rb)[sel]
            i = j
        return out, dt, shape

    def torch(self, name):
        """Zero-copy view of the read buffer, whose address is congruent to the tensor's FILE offset mod 4096 - the
        alignment the reference's mmap views had (dsv41/ref/load.py ck_tensor). MKL's 1-row GEMV (every decode-step
        F.linear on a weight used as stored: hc_*_fn, bf16 projections) sums in an alignment-dependent order, so a copy
        (16-B aligned) changes decode results in the last bits (c07 f1_short attempt; TRAPS)."""
        import torch
        b, dt, shape = self.raw(name)
        return torch.from_numpy(b).view(getattr(torch, ST_DT[dt])).view(shape)


# --------------------------------------------------------------------------------------------- npz members
class Npz:
    """Member reader for np.savez archives (stored, not deflated): array(key), take(key, rows), keys."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            z = zipfile.ZipFile(f)
            infos = {i.filename[:-4] if i.filename.endswith(".npy") else i.filename: i for i in z.infolist()}
        drop_cache(path)                       # the central directory read went through the page cache
        self._m = {}
        for k, zi in infos.items():
            if zi.compress_type != 0:
                raise ValueError(f"{path}:{k} is compressed; Npz reads stored members only")
            self._m[k] = zi
        self.keys = sorted(self._m)
        self._npy = {}

    def __contains__(self, k):
        return k in self._m

    def _npy_meta(self, k):
        if k not in self._npy:
            zi = self._m[k]
            lh = pread(self.path, zi.header_offset, 30).tobytes()
            assert lh[:4] == b"PK\x03\x04", (self.path, k)
            nlen, xlen = struct.unpack("<HH", lh[26:30])
            data0 = zi.header_offset + 30 + nlen + xlen
            head = pread(self.path, data0, min(4096, zi.file_size)).tobytes()
            assert head[:6] == b"\x93NUMPY", (self.path, k)
            major = head[6]
            if major == 1:
                hl = struct.unpack("<H", head[8:10])[0]; hs = 10
            else:
                hl = struct.unpack("<I", head[8:12])[0]; hs = 12
            d = eval(head[hs:hs + hl].decode("latin1"), {"__builtins__": {}}, {})   # numpy's own header dict literal
            assert not d["fortran_order"], (self.path, k)
            dt = np.dtype(d["descr"])
            self._npy[k] = (data0 + hs + hl, dt, tuple(d["shape"]))
        return self._npy[k]

    def shape(self, k):
        return self._npy_meta(k)[2]

    def array(self, k):
        off, dt, shape = self._npy_meta(k)
        n = int(np.prod(shape)) * dt.itemsize
        return pread(self.path, off, n).view(dt).reshape(shape).copy()

    def take(self, k, rows, axis=None):
        """Rows of the first axis whose size is not 1 (or `axis`), keeping the other dims: e.g. attn_in [1, S, D] ->
        [1, len(rows), D]. One read per run of consecutive rows."""
        off, dt, shape = self._npy_meta(k)
        if axis is None:
            axis = next(i for i, s in enumerate(shape) if s != 1)
        assert all(s == 1 for s in shape[:axis]), (k, shape, axis)
        row_bytes = int(np.prod(shape[axis + 1:])) * dt.itemsize
        rows = np.asarray(rows, dtype=np.int64)
        out = np.empty((len(rows), row_bytes), np.uint8)
        order = np.argsort(rows, kind="stable")
        r = rows[order]
        i = 0
        while i < len(r):
            j = i + 1
            while j < len(r) and r[j] - r[j - 1] <= max(1, 65536 // max(row_bytes, 1)):
                j += 1
            lo, hi = int(r[i]), int(r[j - 1])
            blob = pread(self.path, off + lo * row_bytes, (hi - lo + 1) * row_bytes).reshape(hi - lo + 1, row_bytes)
            out[order[i:j]] = blob[r[i:j] - lo]
            i = j
        return out.view(dt).reshape(shape[:axis] + (len(rows),) + shape[axis + 1:])


# --------------------------------------------------------------------------------------------- MX store
class MxStore:
    """Expert records of the c03 MX store (or the holder's tmpfs copy): record bytes -> checkpoint bytes. With a
    manifest (mk/weights/MANIFEST_mx.json, the c03 -> consumers contract), every file's header CRC and the layout sha
    are asserted against it (CONTRACTS.md: 'consumers assert it')."""

    def __init__(self, root, cfg, mx_format, manifest=None):
        self.root, self.cfg, self.F = root, cfg, mx_format
        self._lay, self._hdr = {}, {}
        self.records_read, self.crc_bad = 0, 0
        self.manifest = json.load(open(manifest)) if manifest else None

    def path(self, layer):
        return os.path.join(self.root, f"L{layer:02d}.mx")

    def layout(self, layer):
        if layer not in self._lay:
            p = self.path(layer)
            fixed = pread(p, 0, self.F.FIXED_HDR).tobytes()
            hb = struct.unpack_from("<I", fixed, 12)[0]          # header_bytes (mx_format.build_header: "<8sIII...")
            h = self.F.parse_header(pread(p, 0, hb).tobytes())
            lay = self.F.Layout(int(self.cfg["dim"]), int(self.cfg["moe_inter_dim"]), int(self.cfg["n_routed_experts"]),
                                int(self.cfg["n_layers"]), h["n_chips"], seq=h["tile_table"], layout_name=h["layout_name"])
            bad = self.F.header_matches_layout(h, lay, layer)
            if self.manifest is not None:
                fm = self.manifest["files"].get(os.path.basename(p), {})
                if fm.get("header_crc32") != h["header_crc"]:
                    bad.append(f"header crc {h['header_crc']} != manifest {fm.get('header_crc32')}")
                if self.manifest["layout"]["layout_sha256"] != h["layout_sha"].hex():
                    bad.append("layout sha != manifest")
            if bad:
                raise ValueError(f"{p}: header does not match its layout/manifest: {bad[:4]}")
            self._lay[layer], self._hdr[layer] = lay, h
        return self._lay[layer], self._hdr[layer]

    def record(self, layer, e):
        lay, h = self.layout(layer)
        rec = pread(self.path(layer), lay.header_bytes + e * lay.record_bytes, lay.record_bytes)
        self.records_read += 1
        if zlib.crc32(rec) != int(h["rec_crcs"][e]):
            self.crc_bad += 1
            raise IOError(f"MX L{layer:02d} expert {e}: record CRC mismatch")
        return rec

    def expert_bytes(self, layer, e):
        """({w1,w2,w3: uint8 [out, in/2]}, {w1,w2,w3: uint8 [out, in/32]}) = the checkpoint's own expert bytes."""
        lay, _ = self.layout(layer)
        return lay.unpack_record(self.record(layer, e))
