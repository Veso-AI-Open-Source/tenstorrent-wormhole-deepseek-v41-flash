"""Real MX expert phase inside the engine's decode trace (mk/kernels/mx/mx_expert.cpp built with MX_TRACED).

The kernel is the one gated on silicon by k05 and checked on real activations by real_slice_experts.py. This file gives
it what a trace needs: fixed addresses. Each slot holds one expert's MX bytes at a fixed DRAM address on all 8 chips, and
per-layer data (six slot addresses, six routing weights) lands in a small persistent L1 block before each replay.
"""
import json
import os
import queue
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np
import torch
import ttnn

from mesh import CK

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
MK = os.path.join(_ROOT, "mk")
for _p in (os.path.join(MK, "weights"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import mx_format as MXF  # noqa: E402

KERNEL = os.path.join(MK, "kernels", "mx", "mx_expert.cpp")
CTRL_KERNEL = os.path.join(MK, "kernels", "mx", "mx_ctrl_fetch.cpp")
KERNEL_V6 = os.path.join(_ROOT, "dsv41", "kernels", "mx_expert_v6.cpp")
CTRL_V6_KERNEL = os.path.join(_ROOT, "dsv41", "kernels", "mx_ctrl_fetch_v6.cpp")
STAGE_COPY_CPP = os.path.join(_ROOT, "dsv41", "kernels", "mx_stage_copy.cpp")
STAGE_COPY_SO = "/tmp/libmx_stage_copy_v5.so"
TAP_KERNEL = os.path.join(_ROOT, "dsv41", "kernels", "score_tap.cpp")
RES_CACHE = os.path.join(_ROOT, "dsv41", "weights", "residents_cache")
TAP_COORD, TAP_TILES, TAP_PAGE = 1, 12, 12 * 128     # as score_tap.py: the PCIe-attached IO chip, 384 fp32 scores per page
PRED_CORE = (7, 0)                                   # the AUX core of the c04 plan (not an MX worker); score_tap.py uses (2, 0)
_SHM_STORE = "/dev/shm/mk41/mx"
_SHM_OK = os.path.exists(os.path.join(_SHM_STORE, "L00.mx"))
STORE = os.environ.get("MK_MX_STORE") or (_SHM_STORE if _SHM_OK else os.path.join(MK, "weights", "mx"))
PLAN = os.path.join(MK, "engine", "plan", "c04_plan.json")
N_WORKERS, TOPK = 54, 6
PAGES_PER_SLOT, PAGE_U32 = 540, 1088
ARENA_BYTES = 1123840
SHARD_BYTES = PAGES_PER_SLOT * PAGE_U32 * 4      # one chip's part of an expert record
CB_SPECS = [
    (0, 0, 576, 512, "bfloat4_b", (32, 32), False),
    (1, 294912, 32, 640, "uint32", (1, 32), False),
    (2, 315392, 1088, 320, "bfloat8_b", (32, 32), False),
    (3, 663552, 32, 324, "uint32", (1, 32), False),
    (4, 673920, 1088, 324, "bfloat8_b", (32, 32), False),
    (5, 1026432, 64, 160, "bfloat16", (1, 32), False),
    (6, 1036672, 128, 4, "float32", (1, 32), True),
    (7, 1037184, 128, 2, "float32", (1, 32), True),
    (8, 1037440, 128, 2, "float32", (1, 32), True),
    (9, 1037696, 128, 2, "float32", (1, 32), False),
    (10, 1037952, 128, 2, "float32", (1, 32), False),
    (11, 1038208, 64, 2, "bfloat16", (1, 32), False),
    (12, 1038336, 64, 128, "bfloat16", (1, 32), False),
    (13, 1046528, 128, 18, "float32", (1, 32), True),
    (14, 1048832, 128, 4, "float32", (1, 32), True),
    (15, 1049344, 128, 4, "float32", (1, 32), False),
]
CB_SPECS_V6 = [
    (0, 0, 576, 512, "bfloat4_b", (32, 32), False),
    (1, 294912, 32, 640, "uint32", (1, 32), False),
    (2, 315392, 1088, 320, "bfloat8_b", (32, 32), False),
    (3, 663552, 32, 324, "uint32", (1, 32), False),
    (4, 673920, 1088, 324, "bfloat8_b", (32, 32), False),
    (5, 1058304, 64, 960, "bfloat16", (1, 32), False),
    (6, 1036672, 128, 4, "float32", (1, 32), True),
    (7, 1037184, 128, 2, "float32", (1, 32), True),
    (8, 1037440, 128, 2, "float32", (1, 32), True),
    (11, 1038208, 64, 2, "bfloat16", (1, 32), False),
    (12, 1038336, 64, 128, "bfloat16", (1, 32), False),
    (13, 1046528, 128, 18, "float32", (1, 32), True),
    (14, 1026432, 128, 32, "float32", (1, 32), True),
    (15, 1030528, 128, 24, "float32", (1, 32), False),
]
_STAGE_COPY_LIB = False


def _get_stage_lib():
    global _STAGE_COPY_LIB
    if _STAGE_COPY_LIB is not False:
        return _STAGE_COPY_LIB
    if os.environ.get("MK_MX_MMAP", "1") == "0" or not os.path.exists(STAGE_COPY_CPP):
        _STAGE_COPY_LIB = None
        return None
    try:
        import ctypes
        import subprocess
        if not os.path.exists(STAGE_COPY_SO) or os.path.getmtime(STAGE_COPY_CPP) > os.path.getmtime(STAGE_COPY_SO):
            subprocess.run(
                ["g++", "-O3", "-march=znver4", "-std=c++17", "-shared", "-fPIC", "-pthread", STAGE_COPY_CPP, "-o", STAGE_COPY_SO],
                check=True,
            )
        lib = ctypes.CDLL(STAGE_COPY_SO)
        lib.mx_stage_start_batch.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
        ]
        lib.mx_stage_start_batch.restype = None
        lib.mx_stage_wait_job.argtypes = [ctypes.c_int]
        lib.mx_stage_wait_job.restype = None
        _STAGE_COPY_LIB = lib
    except Exception:
        _STAGE_COPY_LIB = None
    return _STAGE_COPY_LIB


def _runs(refs):
    out = []
    for p, s in refs:
        if out and out[-1][0] == p and out[-1][1] + out[-1][2] == s:
            out[-1][2] += 1
        else:
            out.append([p, s, 1])
    return out


class _Stage:
    """One host tensor built once; its 8 chip shards are written IN PLACE through zero-copy dlpack views, then the whole
    tensor goes to a slot with one copy_host_to_device_tensor. ttnn.from_torch of an 18.8 MB record costs 11 to 27 ms
    (mk/probes/mx_h2d_probe.py, 2026-11-06); the H2D itself is about 1 ms."""

    def __init__(self, dev, n_chips):
        z = torch.zeros(n_chips, PAGES_PER_SLOT, PAGE_U32, dtype=torch.int32)
        self.h = ttnn.from_torch(z, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0))
        hb = self.h.host_buffer()
        self.views = [torch.from_dlpack(hb.get_shard(ttnn.MeshCoordinate(0, c))).numpy() for c in range(n_chips)]
        assert all(v.nbytes == SHARD_BYTES and v.flags.writeable for v in self.views), [v.nbytes for v in self.views]
        self.ptrs = np.array([v.ctypes.data for v in self.views], dtype=np.uint64)
        assert len(set(self.ptrs.tolist())) == n_chips, "host shards share memory: cannot stage per chip"
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6")
            libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            for v in self.views:
                base = v.ctypes.data & ~4095
                end = (v.ctypes.data + v.nbytes + 4095) & ~4095
                libc.madvise(base, end - base, 14)   # MADV_HUGEPAGE = 14
        except Exception:
            pass


def _pread_views(fd, views, off, base_idx=0):
    want = sum(v.nbytes for v in views)
    if os.preadv(fd, views, off) == want:
        return True
    for c, v in enumerate(views):
        _pread_full(fd, v, off + c * SHARD_BYTES)
    return True


class Pager:
    """MK_MX_PAGE=1: the fast miss path. Maps the 40 MX store files directly from page cache and fans the 8 per-chip
    shards across 8 C++ worker threads pipelined behind copy_host_to_device_tensor."""

    def __init__(self, mx, ring=96, threads=6):
        import ctypes
        self.mx = mx
        self.stages = [_Stage(mx.dev, mx.n_chips) for _ in range(ring)]
        self._stage_cq = [None] * ring
        self.next = 0
        self.pool = ThreadPoolExecutor(max_workers=threads)
        self.t_read = self.t_h2d = 0.0
        self.n_page = 0
        self._lib = _get_stage_lib()
        self._fd_buf = np.zeros(64, dtype=np.int32)
        self._base_buf = np.zeros(64, dtype=np.uint64)
        self._off_buf = np.zeros(64, dtype=np.uint64)
        self._dst_buf = np.zeros((64, mx.n_chips), dtype=np.uint64)
        self._fd_ptr = self._fd_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if self._lib is not None else None
        self._base_ptr = self._base_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if self._lib is not None else None
        self._off_ptr = self._off_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if self._lib is not None else None
        self._dst_ptr = self._dst_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if self._lib is not None else None
        self._mmap_bases = np.zeros(64, dtype=np.uint64)
        if self._lib is not None and os.environ.get("MK_MX_MMAP_DIRECT", "1") != "0":
            try:
                libc = ctypes.CDLL("libc.so.6", use_errno=True)
                libc.mmap.restype = ctypes.c_void_p
                libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
                libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                spans = []
                for L_i in range(40):
                    fd_l = mx._fd(L_i)
                    sz_l = os.fstat(fd_l).st_size
                    addr_l = libc.mmap(None, sz_l, 1, 1, fd_l, 0)
                    if addr_l is not None and addr_l != ctypes.c_void_p(-1).value:
                        self._mmap_bases[L_i] = int(addr_l)
                        spans.append((int(addr_l), int(sz_l)))
                if spans and os.environ.get("MK_MX_MMAP_POPULATE", "1") != "0":
                    for chunk_sp in (spans[k::4] for k in range(4)):
                        threading.Thread(
                            target=lambda sub=chunk_sp: [libc.madvise(a_i, s_i, 22) for a_i, s_i in sub],
                            name="mx-pte-warm",
                            daemon=True,
                        ).start()
            except Exception:
                pass
        lp = os.environ.get("MK_MX_LOG")                 # dev: append "layer expert" per paged record (store warm lists)
        self.log = open(lp, "a", buffering=1) if lp else None

    def page_many(self, jobs, cq_id=0):
        """jobs: [(layer, expert, slot_id)] -> the slots hold those records once the queued copies run."""
        mx = self.mx
        cap = len(self.stages)
        lib = self._lib
        step = min(cap, 64) if lib is not None else cap
        for g0 in range(0, len(jobs), step):
            chunk = jobs[g0 : g0 + step]
            m = len(chunk)
            busy_cqs = {self._stage_cq[(self.next + k) % cap] for k in range(m)}
            busy_cqs.discard(None)
            for bcq in sorted(busy_cqs):
                ttnn.synchronize_device(mx.dev, cq_id=bcq)
                for i in range(cap):
                    if self._stage_cq[i] == bcq:
                        self._stage_cq[i] = None
            if lib is not None and m <= 64:
                t1 = time.perf_counter()
                h = mx.hdr
                hb, rb = h["header_bytes"], h["record_bytes"]
                staged = []
                for idx_j, (layer, e, sid) in enumerate(chunk):
                    if self.log is not None:
                        self.log.write(f"{layer} {e}\n")
                    s_idx = self.next
                    st = self.stages[s_idx]
                    self.next = (s_idx + 1) % cap
                    self._fd_buf[idx_j] = mx._fd(layer)
                    self._base_buf[idx_j] = self._mmap_bases[layer] if layer < 64 else 0
                    self._off_buf[idx_j] = hb + e * rb
                    self._dst_buf[idx_j] = st.ptrs
                    staged.append((s_idx, st, sid))
                lib.mx_stage_start_batch(len(staged), self._fd_ptr, self._base_ptr, self._off_ptr, self._dst_ptr, SHARD_BYTES)
                for idx_j, (s_idx, st, sid) in enumerate(staged):
                    lib.mx_stage_wait_job(idx_j)
                    t2 = time.perf_counter()
                    self.t_read += t2 - t1
                    ttnn.copy_host_to_device_tensor(st.h, mx.slots[sid], cq_id=cq_id)
                    self._stage_cq[s_idx] = cq_id
                    t1 = time.perf_counter()
                    self.t_h2d += t1 - t2
                self.n_page += len(staged)
                continue
            t1 = time.perf_counter()
            if m == 1:
                layer, e, sid = chunk[0]
                if self.log is not None:
                    self.log.write(f"{layer} {e}\n")
                s_idx = self.next
                st = self.stages[s_idx]; self.next = (s_idx + 1) % cap
                fd, h = mx._fd(layer), mx.hdr
                off = h["header_bytes"] + e * h["record_bytes"]
                _pread_record(fd, st.views, off)
                t2 = time.perf_counter(); self.t_read += t2 - t1
                ttnn.copy_host_to_device_tensor(st.h, mx.slots[sid], cq_id=cq_id)
                self._stage_cq[s_idx] = cq_id
                self.t_h2d += time.perf_counter() - t2
            else:
                pend = []
                for idx_j, (layer, e, sid) in enumerate(chunk):
                    if self.log is not None:
                        self.log.write(f"{layer} {e}\n")
                    s_idx = self.next
                    st = self.stages[s_idx]; self.next = (s_idx + 1) % cap
                    fd, h = mx._fd(layer), mx.hdr
                    off = h["header_bytes"] + e * h["record_bytes"]
                    fut = None if idx_j == 0 else self.pool.submit(_pread_record, fd, st.views, off)
                    pend.append((s_idx, st, sid, fd, off, fut))
                s_idx0, st0, sid0, fd0, off0, _ = pend[0]
                _pread_record(fd0, st0.views, off0)
                t2 = time.perf_counter(); self.t_read += t2 - t1
                ttnn.copy_host_to_device_tensor(st0.h, mx.slots[sid0], cq_id=cq_id)
                self._stage_cq[s_idx0] = cq_id
                t1 = time.perf_counter(); self.t_h2d += t1 - t2
                for s_idx, st, sid, _, _, fut in pend[1:]:
                    fut.result()
                    t2 = time.perf_counter(); self.t_read += t2 - t1
                    ttnn.copy_host_to_device_tensor(st.h, mx.slots[sid], cq_id=cq_id)
                    self._stage_cq[s_idx] = cq_id
                    t1 = time.perf_counter(); self.t_h2d += t1 - t2
            self.n_page += m


class _Job:
    __slots__ = ("seq", "layer", "keys", "enq", "ev")

    def __init__(self, seq, layer):
        self.seq, self.layer, self.keys, self.enq, self.ev = seq, layer, [], threading.Event(), None


class Prefetch:
    """MK_MX_PF=1 (needs MK_MX_PAGE=1): next-layer expert prefetch. The expert trace of layer L also scores layer L+1's
    gate on layer L's FFN input (a bfp8 copy of that gate) and sends the 384 scores to the host over its own D2H socket
    (mk/probes/route_log.py pred1: 69% of the next layer's picks; host replay of routes_4096: 54 -> 27 misses/token at
    2600 slots). A worker thread reads the page, takes slots for the predicted experts that are not resident, reads their
    records and copies them on cq 1 while the device finishes layer L and runs layer L+1's attention half. route(L+1)
    makes cq 0 wait for that copy (wait_for_event) before the expert trace that reads the slots."""

    def __init__(self, mx, n_layers=40, threads=6, ring=12):
        dev = mx.dev
        self.mx, self.n_layers = mx, n_layers
        self.ahead = int(os.environ.get("MK_MX_PF_AHEAD", "1"))   # 2: layer L's trace predicts layer L+2 (more lead, 61% vs 69%)
        self.w, self.bias = [None] * n_layers, [None] * n_layers
        for L in range(self.ahead, n_layers):
            w32 = ttnn.load_tensor(os.path.join(RES_CACHE, f"layers_{L}_ffn_gate_weight_rep_fp32.tensorbin"), device=dev)
            self.w[L] = ttnn.typecast(w32, ttnn.bfloat8_b)
            ttnn.deallocate(w32)
            self.bias[L] = torch.load(os.path.join(RES_CACHE, f"host_layers_{L}_ffn_gate_bias.pt"), weights_only=True).float()
        self.coord, self.core = ttnn.MeshCoordinate(0, TAP_COORD), ttnn.CoreCoord(*PRED_CORE)
        self.sock = ttnn.D2HSocket(dev, ttnn.MeshCoreCoord(self.coord, self.core), 64 * TAP_PAGE)
        self.sock.set_page_size(TAP_PAGE)
        self.cfg = int(self.sock.get_config_buffer_address())
        self.buf = torch.zeros(384, dtype=torch.float32)
        self.stages = [_Stage(dev, mx.n_chips) for _ in range(ring)]
        self.next = 0
        self.pool = ThreadPoolExecutor(max_workers=threads)
        self.q = queue.Queue()
        self.pending = {}
        self.n_pred = self.n_load = self.n_used = self.n_stale = 0
        self.t_wait = self.t_enq = self.t_wfe = 0.0                  # main: total wait, of it the worker, of it wait_for_event
        self.t_sock = self.t_rd = self.t_cp = self.t_ev = 0.0        # worker: socket wait, record reads, cq 1 copies, record_event
        self.active = True
        self.single_read = False
        self.warm_only = os.environ.get("MK_MX_PF_WARM", "0" if _SHM_OK else "1") == "1"
        self.res = _Resident(mx.fds) if self.warm_only else None
        self.n_cold = 0
        self.err = None
        self.sync = os.environ.get("MK_MX_PF_SYNC", "1") == "1"      # 1: main-thread step() avoids worker/main ttnn CQ race
        self.thread = threading.Thread(target=self._loop, name="mx-prefetch", daemon=True)
        if not self.sync:
            self.thread.start()

    def emit(self, x, L1):
        """Inside the expert trace of layer L1-1: layer L1's gate scores of x -> one socket page."""
        p = ttnn.matmul(x, self.w[L1], dtype=ttnn.float32, compute_kernel_config=CK)
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.core, self.core)])
        rt = ttnn.RuntimeArgs()
        rt[PRED_CORE[0]][PRED_CORE[1]] = [int(p.buffer_address()), self.cfg, TAP_TILES]
        k = ttnn.KernelDescriptor(kernel_source=TAP_KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                  compile_time_args=list(ttnn.TensorAccessorArgs(p).get_compile_time_args()), defines=[], runtime_args=rt,
                                  config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0))
        cb = ttnn.CBDescriptor(total_size=TAP_PAGE, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=TAP_PAGE)])
        mpd = ttnn.MeshProgramDescriptor()
        mpd[ttnn.MeshCoordinateRange(self.coord, self.coord)] = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])
        ttnn.generic_op([p, p], mpd)

    def _loop(self):
        mx = self.mx
        try:
            while True:
                item = self.q.get()
                if item is None:
                    return
                self._one(*item)
        except BaseException as ex:  # noqa: BLE001  main must not wait forever on a dead worker
            self.err = ex
            for j in list(self.pending.values()):
                j.enq.set()

    def _one(self, seq, L1):
        """Read the page layer L1-ahead's expert trace sent, take slots for the predicted experts not resident, load them.
        warm_only (MK_MX_PF_WARM=1, default): a record not in the page cache (mincore) is not prefetched;
        it gets a WILLNEED hint instead, so a later demand read finds it in RAM. A cold prefetch costs NVMe bandwidth the
        demand path needs (probe B: 58 prefetch loads/token, 31 used)."""
        mx = self.mx
        t = time.perf_counter()
        self.sock.read_tensor(self.buf)
        self.t_sock += time.perf_counter() - t
        self.n_pred += 1
        if not self.active:                                # drain the page, prefetch nothing (A/B within one process)
            return
        sc = torch.nn.functional.softplus(self.buf).sqrt()
        idx = (sc + self.bias[L1]).topk(TOPK).indices.tolist()
        with mx.lock:
            if mx.seq >= seq:                              # route() of that layer already ran: too late to help
                self.n_stale += 1
                return
            cand = []
            for e in idx:
                k = (L1, int(e))
                if k in mx.where:
                    mx.lru.move_to_end(k)
                else:
                    cand.append(k)
        staged = self._read(cand) if cand else []
        job, loads = _Job(seq, L1), []
        with mx.lock:
            if mx.seq >= seq:
                self.n_stale += 1
                return
            for k, st in staged:
                if k in mx.where:
                    continue
                sid = mx._take_slot(mx.pinned)
                if sid is None:
                    break
                mx.where[k] = sid
                mx.lru[k] = None
                job.keys.append(k)
                loads.append((st, sid))
            self.pending[seq] = job
        if loads:
            job.ev = self._copy(loads)
            self.n_load += len(loads)
        job.enq.set()

    def step(self):
        """MK_MX_PF_SYNC=1: the same work on the MAIN thread, called by the decode loop right after layer L+1's attention
        trace is enqueued and before it blocks on the score tap: the device is busy with layer L's expert trace and layer
        L+1's attention half, so no ttnn call of the main thread waits behind a cq 1 copy (B probe: with the worker
        thread a token took 2-5x longer)."""
        try:
            item = self.q.get_nowait()
        except queue.Empty:
            return
        self._one(*item)

    def _read(self, keys):
        """Records of `keys` into stages -> [(key, stage)] of the ones now fully in host memory."""
        mx, h, cand, out = self.mx, self.mx.hdr, [], []
        for k in keys:
            i = self.next                                  # a stage is free again once its copy call returned: the
            self.next = (i + 1) % len(self.stages)         # mesh write waits for its shard copies into the issue queues
            st, fd = self.stages[i], mx.fds[k[0]]
            off = h["header_bytes"] + k[1] * h["record_bytes"]
            if self.warm_only and not self.res.all_in(k[0], off, h["record_bytes"]):
                os.posix_fadvise(fd, off, h["record_bytes"], os.POSIX_FADV_WILLNEED)
                self.n_cold += 1
                continue
            cand.append((k, st, fd, off))
        if not cand:
            return out
        t0 = time.perf_counter()
        if len(cand) == 1:
            k, st, fd, off = cand[0]
            _pread_record(fd, st.views, off)
            out.append((k, st))
        else:
            futs = [None if (idx_c == 0 or self.single_read) else self.pool.submit(_pread_record, fd, st.views, off)
                    for idx_c, (_, st, fd, off) in enumerate(cand)]
            for idx_c, (k, st, fd, off) in enumerate(cand):
                if futs[idx_c] is None:
                    _pread_record(fd, st.views, off)
                else:
                    futs[idx_c].result()
                out.append((k, st))
        self.t_rd += time.perf_counter() - t0
        return out

    def _copy(self, loads):
        t0 = time.perf_counter()
        for st, sid in loads:
            ttnn.copy_host_to_device_tensor(st.h, self.mx.slots[sid], cq_id=1)
        t1 = time.perf_counter(); self.t_cp += t1 - t0
        ev = ttnn.record_event(self.mx.dev, cq_id=1)
        self.t_ev += time.perf_counter() - t1
        return ev

    def inflight(self):
        """Keys of registered jobs main has not waited for yet (their slots may be mid-write on cq 1). Under mx.lock."""
        return {k for j in self.pending.values() for k in j.keys}

    def take(self, seq, need):
        """route() of route-number seq, under mx.lock: this layer's prefetch job (or None)."""
        return self.pending.pop(seq, None)

    def wait(self, job, need):
        t = time.perf_counter()
        while not job.enq.wait(5.0):
            if self.err is not None or not self.thread.is_alive():
                break
        if self.err is not None:
            raise RuntimeError(f"mx prefetch worker died: {self.err!r}")
        t1 = time.perf_counter(); self.t_enq += t1 - t
        if job.ev is not None:
            ttnn.wait_for_event(0, job.ev)
        self.t_wfe += time.perf_counter() - t1
        self.n_used += sum(1 for k in job.keys if k in need)
        self.t_wait += time.perf_counter() - t

    def close(self):
        self.active = False
        self.q.put(None)
        if getattr(self, "pool", None) is not None:
            self.pool.shutdown(wait=False)
            self.pool = None
        if getattr(self, "res", None) is not None:
            self.res.close()
            self.res = None
        for i, w in enumerate(getattr(self, "w", ())):
            if w is not None:
                try:
                    ttnn.deallocate(w)
                except Exception:
                    pass
                self.w[i] = None
        if hasattr(self, "stages"):
            self.stages.clear()


def _done(v):
    f = Future()
    f.set_result(v)
    return f


def _pread_record(fd, views, off):
    """All 8 shards of one record with one preadv (they are contiguous in the file)."""
    want = sum(v.nbytes for v in views)
    if os.preadv(fd, views, off) == want:
        return True
    for c, v in enumerate(views):
        _pread_full(fd, v, off + c * SHARD_BYTES)
    return True


class _Resident:
    """Page-cache residency of byte ranges of the MX store files (mincore on a read-only shared mapping). The engine's
    Python 3.10 build has no preadv2 flags, so RWF_NOWAIT is not available."""
    PAGE = 4096

    def __init__(self, fds):
        import ctypes
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.munmap.restype = ctypes.c_int
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mincore.restype = ctypes.c_int
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        self.libc, self.base, self.sizes, self._vec = libc, {}, {}, np.zeros(1, np.uint8)
        for L, fd in fds.items():
            size = os.fstat(fd).st_size
            a = libc.mmap(None, size, 1, 1, fd, 0)                 # PROT_READ, MAP_SHARED
            if a is None or a == ctypes.c_void_p(-1).value:
                raise OSError(ctypes.get_errno(), f"mmap of MX store layer {L} failed")
            self.base[L] = a
            self.sizes[L] = size

    def close(self):
        for L, a in list(self.base.items()):
            try:
                self.libc.munmap(a, self.sizes[L])
            except Exception:
                pass
        self.base.clear()
        self.sizes.clear()

    def all_in(self, layer, off, n, samples=16):
        """Sampled: `samples` pages spread over the range (a whole-record mincore costs 0.3 ms; records are read whole, so
        they enter and leave the cache mostly whole)."""
        vec = self._vec
        base = self.base[layer]
        for i in range(samples):
            a = off + (n - 1) * i // (samples - 1)
            a -= a % self.PAGE
            if self.libc.mincore(base + a, self.PAGE, vec.ctypes.data) != 0 or not (vec[0] & 1):
                return False
        return True


def _pread_full(fd, view, off):
    mv = memoryview(view).cast("B")
    got = 0
    while got < len(mv):
        n = os.preadv(fd, [mv[got:]], off + got)
        if n <= 0:
            raise IOError(f"short read at {off + got}")
        got += n
    return got


class MxExperts:
    def __init__(self, dev, n_slots=2000):
        self.dev, self.n_slots = dev, n_slots
        self.extra_slots = n_slots - 2600 if n_slots > 2600 else None    # units.json mxslots probe
        plan = json.load(open(PLAN))
        self.chips = plan["chips"]
        self.n_chips = len(self.chips)
        coords = sorted(tuple(int(v) for v in k.split(",")) for k in self.chips[0]["mx_workers"])
        assert len(coords) == N_WORKERS
        self.coords = coords
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in coords])
        self.vxy = []
        for x, y in coords:
            v = dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            self.vxy.append((int(v.x), int(v.y)))
        self.xy_packed = [vx | (vy << 16) for vx, vy in self.vxy]
        # The NoC each core's BRISC used in k05, taken from chip 0: W cores from their pair, the rest split as k05 did
        w_noc = {}
        for wp in self.chips[0]["w_pairs"]:
            for role in ("reader", "partner"):
                rx, ry = wp[role]
                w_noc[(int(rx), int(ry))] = int(wp[f"{role}_noc"])
        nw = 0
        noc_by_coord = {}
        for k in self.chips[0]["mx_workers"]:
            c = tuple(int(v) for v in k.split(","))
            if c in w_noc:
                noc_by_coord[c] = w_noc[c]
            else:
                noc_by_coord[c] = 0 if nw < 19 else 1
                nw += 1
        self.br_noc = [noc_by_coord[c] for c in coords]
        self.shard_h = (ARENA_BYTES + 1023) // 1024
        self.mem_arena = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                           ttnn.ShardSpec(self.crs, [self.shard_h, 256], ttnn.ShardOrientation.ROW_MAJOR))
        self.sched_t = self._l1(128)
        self.ctrl_t = self._l1(16)
        self.sync_t = self._l1(64)
        self._rep = ttnn.ReplicateTensorToMesh(dev)
        self._zero(self.sync_t, 64)
        self._ctrl = np.zeros((N_WORKERS, 16), np.uint32)
        self._zero(self.ctrl_t, 16)
        self.hdr = None
        self.fds = {}
        self._load_sched()
        z = torch.zeros(1, 1, 1, 5120)
        self.y = ttnn.from_torch(z, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=self._rep)
        self.slots = [ttnn.allocate_tensor_on_device(ttnn.Shape([1, PAGES_PER_SLOT, PAGE_U32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                                     dev, ttnn.DRAM_MEMORY_CONFIG) for _ in range(n_slots)]
        self.slot_addr = [int(t.buffer_address()) for t in self.slots]
        self.where, self.lru = {}, OrderedDict()
        self.hits = self.misses = 0
        self._ct = None
        self.t_ensure = self.t_ctrl = 0.0
        self.pager = Pager(self) if os.environ.get("MK_MX_PAGE", "0") == "1" else None
        if self.pager is not None:                       # the per-layer ctrl block, written in place (no from_torch)
            self._ctrl_h = ttnn.from_torch(torch.zeros((N_WORKERS, 16), dtype=torch.int32), dtype=ttnn.uint32,
                                           layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep)
            hb = self._ctrl_h.host_buffer()
            self._ctrl_views = []
            for c in range(self.n_chips):
                v = torch.from_dlpack(hb.get_shard(ttnn.MeshCoordinate(0, c))).numpy().view(np.uint32).reshape(N_WORKERS, 16)
                if not any(v.ctypes.data == u.ctypes.data for u in self._ctrl_views):
                    self._ctrl_views.append(v)
        self.ctrl_d = None                               # MK_MX_CTRL=1: the ctrl block goes to one DRAM page, copied to L1 in-trace
        if os.environ.get("MK_MX_CTRL", "0") == "1":
            self.ctrl_d = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev,
                                                         ttnn.DRAM_MEMORY_CONFIG)
            self._ctrl_d_hosts = []
            self._ctrl_d_views = []
            for _ in range(64):
                th = ttnn.from_torch(torch.zeros((1, 16), dtype=torch.int32), dtype=ttnn.uint32,
                                     layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep)
                hb = th.host_buffer()
                vs = []
                for c in range(self.n_chips):
                    v = torch.from_dlpack(hb.get_shard(ttnn.MeshCoordinate(0, c))).numpy().view(np.uint32).reshape(1, 16)
                    if not any(v.ctypes.data == u.ctypes.data for u in vs):
                        vs.append(v)
                self._ctrl_d_hosts.append(th)
                self._ctrl_d_views.append(vs)
            self._ctrl_d_idx = 0
            self._ctrl_dh = self._ctrl_d_hosts[0]
            self._ctrl_dviews = self._ctrl_d_views[0]
            ttnn.copy_host_to_device_tensor(self._ctrl_dh, self.ctrl_d)
        self.ar_small = True if os.environ.get("MK_MX_AR", "0") == "1" else None    # None when off: units.json probe
        self.ar_s1 = os.environ.get("MK_MX_AR_S1", "0") == "1"
        self.page_cq = int(os.environ.get("MK_MX_PAGE_CQ", "0"))
        self._verify_tid = None
        self._verify_ag_keep = None
        self._verify_out = None
        self._vx_row = None
        self._vsh_row = None
        self.lock = threading.Lock()
        self.seq, self.pinned = 0, set()
        self._vpred_ev = None
        self._pre_v6_ev = None
        self._vpred_keys = set()
        self._tap_ref = None
        self.vpred_loads = self.vpred_used = 0
        self.t_vpred = 0.0
        self._vpred_max = int(os.environ.get("MK_MX_VPRED_MAX", "14"))
        self._vpred_min_imp = float(os.environ.get("MK_MX_VPRED_MIN_IMP", "0.02"))
        self._vpred_decay = torch.tensor([[1.0], [0.92], [0.85], [0.78], [0.70], [0.62], [0.55]], dtype=torch.float32)
        self.ctrl_v6_t = None
        self.sync_v6_t = None
        self.ctrl_v6_d = None
        self._ctrl_v6_hosts = None
        self._ctrl_v6_views = None
        self._ctrl_v6_idx = 0
        self._ct_v6 = None
        self._v6_tid = None
        self._v6_buf_addrs = None
        if self.ctrl_d is not None:
            self.init_v6()
        if self.pager is not None:
            for L in range(40):
                self._fd(L)
        from collections import deque
        self._pin_hist = deque(maxlen=max(4, int(os.environ.get("MK_MX_PF_AHEAD", "1"))))
        self.pf = None
        dspark_on = os.environ.get("MK_DSPARK", "0") == "1" or os.environ.get("DSV41_DSPARK", "0") == "1"
        if self.pager is not None and os.environ.get("MK_MX_PF", "0") == "1" and not dspark_on:
            for L in range(40):
                self._fd(L)                                  # the worker reads self.fds without the lock
            self.pf = Prefetch(self)

    def shrink_slots(self, target_slots: int):
        target_slots = int(target_slots)
        if target_slots >= self.n_slots:
            return self.n_slots
        with self.lock:
            if self.pf is not None:
                self.pf.pending.clear()
            self._vpred_ev = None
            self._pre_v6_ev = None
            self._vpred_keys.clear()
            self.where.clear()
            self.lru.clear()
            self.pinned.clear()
            self._pin_hist.clear()
            for t in self.slots[target_slots:]:
                ttnn.deallocate(t)
            del self.slots[target_slots:]
            del self.slot_addr[target_slots:]
            self.n_slots = len(self.slots)
            self.extra_slots = self.n_slots - 2600 if self.n_slots > 2600 else None
        return self.n_slots

    def _l1(self, words):
        mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(self.crs, [1, words], ttnn.ShardOrientation.ROW_MAJOR))
        return ttnn.allocate_tensor_on_device(ttnn.Shape([N_WORKERS, words]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.dev, mem)

    def _zero(self, t, words):
        h = ttnn.from_torch(torch.zeros((N_WORKERS, words), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=self._rep)
        ttnn.copy_host_to_device_tensor(h, t)

    def _fd(self, layer):
        fd = self.fds.get(layer)
        if fd is None:
            fd = self.fds[layer] = os.open(os.path.join(STORE, f"L{layer:02d}.mx"), os.O_RDONLY)
            if self.hdr is None:
                hb = int(np.frombuffer(os.pread(fd, 16, 0), np.uint32)[3])
                self.hdr = MXF.parse_header(os.pread(fd, hb, 0))
        return fd

    def _load_sched(self):
        """Per-chip schedule of every core: its (expert pick, w1/w3 tile pair), its w2 output tiles, and its run tables with
        pages relative to one slot. All experts share one tile table, so the tables never change after this."""
        self._fd(0)
        seq = self.hdr["tile_table"]
        tm = {tuple(int(v) for v in t): (i // MXF.TILES_PER_PAGE, i % MXF.TILES_PER_PAGE) for i, t in enumerate(seq)}
        dev_ids = [int(self.dev.get_device_id(ttnn.MeshCoordinate(0, c))) for c in range(self.n_chips)]
        addr = int(self.sched_t.buffer_address())
        bad = 0
        for ci, chip in enumerate(self.chips):
            for w_idx, (x, y) in enumerate(self.coords):
                wk = chip["mx_workers"][f"{x},{y}"]
                k_pick, j_pair = int(wk["w13"]["pick"]), int(wk["w13"]["pair"])
                w2_ns = [int(n) for n in wk["w2"]]
                sw = np.zeros(128, np.uint32)
                sw[0], sw[1], sw[3], sw[11] = k_pick, j_pair, len(w2_ns), 1
                for j, n in enumerate(w2_ns):
                    sw[5 + j] = n
                for u in range(8):
                    mat, u_sub = (0 if u < 4 else 1), u % 4
                    rs = _runs([tm[(mat, j_pair, u_sub * 40 + kt)] for kt in range(40)])
                    assert 1 + len(rs) <= 8
                    off = 16 + u * 8
                    sw[off] = len(rs)
                    for r, (p, s0, cnt) in enumerate(rs):
                        sw[off + 1 + r] = (p << 8) | (s0 << 4) | cnt
                rs2 = _runs([tm[(2, n, kt)] for n in w2_ns for kt in range(9)])
                assert 1 + len(rs2) <= 8
                for e in range(TOPK):
                    off = 80 + e * 8
                    sw[off] = len(rs2)
                    for r, (p, s0, cnt) in enumerate(rs2):
                        sw[off + 1 + r] = (p << 8) | (s0 << 4) | cnt
                vx, vy = self.vxy[w_idx]
                ttnn.cluster.write_to_core(dev_ids[ci], vx, vy, addr, sw.tobytes())
                got = bytes(ttnn.cluster.read_from_core(dev_ids[ci], vx, vy, addr, 512))
                bad += int(got != sw.tobytes())
        assert bad == 0, f"schedule write check failed on {bad} cores"

    # ---- paging: LRU over (layer, expert)
    def _page_in(self, layer, e, sid):
        fd = self._fd(layer)
        h = self.hdr
        buf = np.frombuffer(os.pread(fd, h["record_bytes"], h["header_bytes"] + e * h["record_bytes"]), np.uint32)
        arr = buf.reshape(self.n_chips, PAGES_PER_SLOT, PAGE_U32).view(np.int32).copy()
        t = ttnn.from_torch(torch.from_numpy(arr), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ShardTensorToMesh(self.dev, dim=0))
        ttnn.copy_host_to_device_tensor(t, self.slots[sid])

    def _take_slot(self, avoid):
        """A free slot, else the least recently used one whose key is not in `avoid` (None if every slot is avoided)."""
        if len(self.where) < self.n_slots:
            return len(self.where)
        for o in self.lru:
            if o not in avoid:
                break
        else:
            return None
        del self.lru[o]
        return self.where.pop(o)

    def vpred_prefetch(self, layer_next: int, pred_scores: torch.Tensor, bias: torch.Tensor):
        """Main-thread high-precision L+1 lookahead prefetch on CQ1 while CQ0 runs layer L MX + layer L+1 A-trace."""
        if self.pager is None or pred_scores.numel() == 0 or self._vpred_max <= 0:
            return
        t0 = time.perf_counter()
        s = int(pred_scores.shape[0])
        sc = torch.nn.functional.softplus(pred_scores).sqrt()
        top_idx = (sc + bias).topk(TOPK, dim=-1).indices
        top_sc = sc.gather(-1, top_idx)
        top_wt = top_sc / (top_sc.sum(-1, keepdim=True) + 1e-20)
        imp = torch.zeros(384, dtype=torch.float32)
        imp.scatter_add_(0, top_idx.reshape(-1), (top_wt * self._vpred_decay[:s]).reshape(-1))
        uniq_e = sorted(set(top_idx.flatten().tolist()))
        L1 = int(layer_next)
        jobs = []
        ev0 = None
        with self.lock:
            ev0 = self._pre_v6_ev
            self._pre_v6_ev = None
            avoid = self.pinned | {(L1, e) for e in uniq_e}
            if self._vpred_keys:
                avoid = avoid | self._vpred_keys
            miss_cand = []
            for e in uniq_e:
                k = (L1, int(e))
                if k in self.where:
                    self.lru.move_to_end(k)
                elif float(imp[e]) >= self._vpred_min_imp:
                    miss_cand.append((float(imp[e]), k))
            miss_cand.sort(key=lambda pair: pair[0], reverse=True)
            evicting = False
            for _, k in miss_cand[: self._vpred_max]:
                if len(self.where) >= self.n_slots:
                    evicting = True
                sid = self._take_slot(avoid)
                if sid is None:
                    break
                jobs.append((k[0], k[1], sid))
                self.where[k] = sid
                self.lru[k] = None
                self.lru.move_to_end(k)
                avoid.add(k)
            self._vpred_keys = {(j[0], j[1]) for j in jobs}
        if jobs:
            if evicting:
                ttnn.wait_for_event(1, ev0 if ev0 is not None else ttnn.record_event(self.dev, cq_id=0))
            self.pager.page_many(jobs, cq_id=1)
            self._vpred_ev = ttnn.record_event(self.dev, cq_id=1)
            self.vpred_loads += len(jobs)
        self.t_vpred += time.perf_counter() - t0

    def _ensure(self, keys):
        t0 = time.perf_counter()
        out = []
        need = set(keys)
        jobs = []
        vpred_ev = None
        evicting = False
        with self.lock:
            self.seq += 1
            self._pre_v6_ev = None
            if self._vpred_ev is not None:
                vpred_ev = self._vpred_ev
                self._vpred_ev = None
            if self._vpred_keys:
                self.vpred_used += sum(1 for k in need if k in self._vpred_keys)
                self._vpred_keys.clear()
            pf_job = self.pf.take(self.seq, need) if self.pf is not None else None
            avoid = (need | self.pinned) if self.pf is None or not self.pf.pending else (need | self.pinned | self.pf.inflight())
            for k in keys:
                sid = self.where.get(k)
                if sid is None:
                    self.misses += 1
                    if len(self.where) >= self.n_slots:
                        evicting = True
                    sid = self._take_slot(avoid)
                    if self.pager is None:
                        self._page_in(k[0], k[1], sid)
                    else:
                        jobs.append((k[0], k[1], sid))
                    self.where[k] = sid
                    self.lru[k] = None
                else:
                    self.hits += 1
                    self.lru.move_to_end(k)
                out.append(self.slot_addr[sid])
            self._pin_hist.append(need)                      # slots the device may still read: the last `ahead` layers'
            self.pinned = need if len(self._pin_hist) == 1 else set().union(*self._pin_hist)
        if vpred_ev is not None:
            ttnn.wait_for_event(0, vpred_ev)
        a = self.pf.ahead if (self.pf is not None and not getattr(self, "_suppress_pf", False)) else 0
        if a and keys[0][0] + a < 40:
            self.pf.q.put((self.seq + a, keys[0][0] + a))    # the page this layer's expert trace sends
        if pf_job is not None:                               # cq 0 waits for the cq 1 copies before any slot is rewritten
            self.pf.wait(pf_job, need)
        if jobs:
            if self.page_cq == 1:                            # MK_MX_PAGE_CQ=1: demand uploads on cq 1, cq 0 waits on their event
                if evicting:
                    ttnn.wait_for_event(1, ttnn.record_event(self.dev, cq_id=0))
                self.pager.page_many(jobs, cq_id=1)
                ttnn.wait_for_event(0, ttnn.record_event(self.dev, cq_id=1))
            else:
                self.pager.page_many(jobs)
        tap = self._tap_ref
        if tap is not None and tap._next_pred is not None and keys and keys[0][0] + 1 == tap._next_pred[0]:
            tap._armed_vpred = True
            self._pre_v6_ev = ttnn.record_event(self.dev, cq_id=0)
        self.t_ensure += time.perf_counter() - t0
        return out

    def ensure_async(self, layer, experts):
        """Paging for a caller that routes on the device (MK_MX_PAGE=1, not with MK_MX_PF): returns (slot DRAM address per
        expert in `experts` order, event). Missing records are uploaded on cq 1 into self.slots[sid] (a [1, 540, 1088]
        uint32 DRAM tensor at the same address on all 8 chips); event = ttnn.record_event(dev, cq_id=1) after them, None
        when all hit. Nothing is enqueued on cq 0: put ttnn.wait_for_event(0, event) before the program that reads them."""
        assert self.pager is not None and self.pf is None
        keys = [(int(layer), int(e)) for e in experts]
        need, jobs, out = set(keys), [], []
        evicting = False
        with self.lock:
            self.seq += 1
            avoid = need | self.pinned
            for k in keys:
                sid = self.where.get(k)
                if sid is None:
                    self.misses += 1
                    if len(self.where) >= self.n_slots:
                        evicting = True
                    sid = self._take_slot(avoid)
                    jobs.append((k[0], k[1], sid))
                    self.where[k] = sid
                    avoid.add(k)
                else:
                    self.hits += 1
                self.lru[k] = None
                self.lru.move_to_end(k)
                out.append(self.slot_addr[sid])
            self.pinned = need
        if not jobs:
            return out, None
        if evicting:
            ttnn.wait_for_event(1, ttnn.record_event(self.dev, cq_id=0))
        self.pager.page_many(jobs, cq_id=1)
        return out, ttnn.record_event(self.dev, cq_id=1)

    def route(self, layer, idx, wt):
        """Pick order is ascending expert id: that is the reduction order the reference uses."""
        idx_l = [int(e) for e in idx]
        order = sorted(range(TOPK), key=lambda i: idx_l[i])
        req = [(layer, idx_l[i]) for i in order]
        if (
            getattr(self, "_suppress_pf", False)
            and self._vpred_ev is None
            and getattr(self._ensure, "__func__", None) is MxExperts._ensure
            and all(k in self.where for k in req)
        ):
            addrs = [self.slot_addr[self.where[k]] for k in req]
        else:
            addrs = self._ensure(req)
        wt_f = np.array([float(wt[i]) for i in order], dtype=np.float32)
        u = wt_f.view(np.uint32)
        u_rne = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
        if self.ctrl_d is not None:
            r0 = self._ctrl[0]
            r0[:TOPK] = addrs
            r0[TOPK:2 * TOPK] = u_rne
            slot = self._ctrl_d_idx & 63
            self._ctrl_d_idx = (self._ctrl_d_idx + 1) & 0x7FFFFFFF
            for v in self._ctrl_d_views[slot]:
                v[0, :2 * TOPK] = r0[:2 * TOPK]
            t = time.perf_counter()
            ttnn.copy_host_to_device_tensor(self._ctrl_d_hosts[slot], self.ctrl_d)
            self.t_ctrl += time.perf_counter() - t
            return
        self._ctrl[:, :TOPK] = addrs
        self._ctrl[:, TOPK:2 * TOPK] = u_rne
        if self.pager is not None:
            for v in self._ctrl_views:
                v[:] = self._ctrl
            ttnn.copy_host_to_device_tensor(self._ctrl_h, self.ctrl_t)
            return
        h = ttnn.from_torch(torch.from_numpy(self._ctrl.view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=self._rep)
        ttnn.copy_host_to_device_tensor(h, self.ctrl_t)

    # ---- the traced program
    def _fetch_ctrl(self):
        """MK_MX_CTRL: every worker core copies the 64 B DRAM ctrl page into its persistent L1 ctrl block."""
        rt = ttnn.RuntimeArgs()
        args = [int(self.ctrl_d.buffer_address()), int(self.ctrl_t.buffer_address())]
        for cx, cy in self.coords:
            rt[cx][cy] = list(args)
        k = ttnn.KernelDescriptor(kernel_source=CTRL_KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
                                  compile_time_args=[], defines=[], runtime_args=rt,
                                  config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0))
        ttnn.generic_op([self.ctrl_d, self.ctrl_t], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[]))

    def run(self, x):
        """x [1,1,1,5120] bf16 tiles in DRAM -> self.y [1,1,1,5120] fp32 tiles in DRAM, routed experts only, per chip partial."""
        if self.ctrl_d is not None:
            self._fetch_ctrl()
        arena = ttnn.allocate_tensor_on_device(ttnn.Shape([N_WORKERS * self.shard_h, 256]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                               self.dev, self.mem_arena)
        base = int(arena.buffer_address())
        cbs, modes = [], [ttnn.UnpackToDestMode.Default] * 64
        for cb_id, off, pg, npg, dt, tile_hw, u2d in CB_SPECS:
            d = ttnn.cb_descriptor_from_sharded_tensor(cb_id, arena, address_offset=off, total_size=pg * npg, core_ranges=self.crs)
            d.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=getattr(ttnn, dt), page_size=pg,
                                                            tile=ttnn.TileDescriptor(ttnn.Tile(list(tile_hw))))]
            cbs.append(d)
            if u2d:
                modes[cb_id] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if self._ct is None:
            self._ct = list(ttnn.TensorAccessorArgs(x).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(self.y).get_compile_time_args())
        args = [[w, base, int(self.ctrl_t.buffer_address()), int(x.buffer_address()), int(self.sched_t.buffer_address()),
                 int(self.y.buffer_address()), int(self.sync_t.buffer_address()), 0, 200_000_000] + self.xy_packed
                for w in range(N_WORKERS)]

        def rt_for(idxs):
            rt = ttnn.RuntimeArgs()
            for i in idxs:
                cx, cy = self.coords[i]
                rt[cx][cy] = list(args[i])
            return rt

        defines = [("MK_U2D", "0"), ("MX_TRACED", "1")]
        nocs = {0: ttnn.NOC.NOC_0, 1: ttnn.NOC.NOC_1}
        ks = []
        for br in (0, 1):
            ii = [i for i in range(N_WORKERS) if self.br_noc[i] == br]
            if not ii:
                continue
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*self.coords[i]), ttnn.CoreCoord(*self.coords[i])) for i in ii])
            ks.append(ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                            compile_time_args=self._ct, defines=defines, runtime_args=rt_for(ii),
                                            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=nocs[br])))
            ks.append(ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                            compile_time_args=self._ct, defines=defines, runtime_args=rt_for(ii),
                                            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=nocs[1 - br])))
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False, fp32_dest_acc_en=True,
                                          dst_full_sync_en=False)
        cc.unpack_to_dest_mode = modes
        ks.append(ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
                                        compile_time_args=[], defines=defines, runtime_args=rt_for(range(N_WORKERS)), config=cc))
        pd = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)
        ttnn.generic_op([x, self.sched_t, self.ctrl_t, self.sync_t, self.y, arena], pd)
        ttnn.deallocate(arena)
        return self.y

    def moe(self, x, shared_partial, L=None):
        """Routed + shared partial of this chip -> sum over the 8 chips -> bf16 row for the mHC post step.
        L: this layer, needed only by MK_MX_PF (the trace also sends layer L+1's predicted scores)."""
        if self.pf is not None and not getattr(self, "_suppress_pf", False):
            if L is None:
                raise RuntimeError("MK_MX_PF=1 needs the layer index: DecodeTrace._run_b must call mx.moe(h, shared, L)")
            if L + self.pf.ahead < 40:
                self.pf.emit(x, L + self.pf.ahead)
        y = self.run(x)
        if self.ar_s1:
            from rope_cache_op import fold_add_f32, sum8_unfold_bf16
            return sum8_unfold_bf16(ttnn.all_gather(fold_add_f32(y, shared_partial), dim=1))
        total = ttnn.add(ttnn.typecast(shared_partial, ttnn.float32), y)
        s = ttnn.sum(ttnn.all_gather(total, dim=1), dim=1, keepdim=True, compute_kernel_config=CK)
        return ttnn.typecast(s, ttnn.bfloat16)

    # ---- 6-token multi-group batched verify program (mx_expert_v6.cpp)
    def init_v6(self):
        if self.ctrl_v6_t is not None:
            return
        self.ctrl_v6_t = self._l1(256)
        self.sync_v6_t = self._l1(64)
        self._zero(self.ctrl_v6_t, 256)
        self._zero(self.sync_v6_t, 64)
        self.ctrl_v6_d = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 256]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG
        )
        self._ctrl_v6_hosts = []
        self._ctrl_v6_views = []
        for _ in range(64):
            th = ttnn.from_torch(
                torch.zeros((1, 256), dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=self._rep,
            )
            hb = th.host_buffer()
            vs = []
            for c in range(self.n_chips):
                v = torch.from_dlpack(hb.get_shard(ttnn.MeshCoordinate(0, c))).numpy().view(np.uint32).reshape(1, 256)
                if not any(v.ctypes.data == u.ctypes.data for u in vs):
                    vs.append(v)
            self._ctrl_v6_hosts.append(th)
            self._ctrl_v6_views.append(vs)
        self._ctrl_v6_stage = np.zeros(256, dtype=np.uint32)
        ttnn.copy_host_to_device_tensor(self._ctrl_v6_hosts[0], self.ctrl_v6_d)

    def _fetch_ctrl_v6(self):
        rt = ttnn.RuntimeArgs()
        args = [int(self.ctrl_v6_d.buffer_address()), int(self.ctrl_v6_t.buffer_address()), 1024]
        for cx, cy in self.coords:
            rt[cx][cy] = list(args)
        k = ttnn.KernelDescriptor(
            kernel_source=CTRL_V6_KERNEL,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[],
            defines=[],
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        ttnn.generic_op([self.ctrl_v6_d, self.ctrl_v6_t], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[]))

    def run_v6(self, x6, fold_dst):
        """x6 [1,1,6,5120] bf16 TILE -> fold_dst [1,1,32,1024] fp32 TILE for one 6-expert group."""
        self.init_v6()
        self._fetch_ctrl_v6()
        arena = ttnn.allocate_tensor_on_device(
            ttnn.Shape([N_WORKERS * self.shard_h, 256]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.dev, self.mem_arena
        )
        base = int(arena.buffer_address())
        cbs, modes = [], [ttnn.UnpackToDestMode.Default] * 64
        for cb_id, off, pg, npg, dt, tile_hw, u2d in CB_SPECS_V6:
            d = ttnn.cb_descriptor_from_sharded_tensor(
                cb_id, arena, address_offset=off, total_size=pg * npg, core_ranges=self.crs
            )
            d.format_descriptors = [
                ttnn.CBFormatDescriptor(
                    buffer_index=cb_id,
                    data_format=getattr(ttnn, dt),
                    page_size=pg,
                    tile=ttnn.TileDescriptor(ttnn.Tile(list(tile_hw))),
                )
            ]
            cbs.append(d)
            if u2d:
                modes[cb_id] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if self._ct_v6 is None:
            self._ct_v6 = list(ttnn.TensorAccessorArgs(x6).get_compile_time_args()) + list(
                ttnn.TensorAccessorArgs(fold_dst).get_compile_time_args()
            )
        args = [
            [
                w,
                base,
                int(self.ctrl_v6_t.buffer_address()),
                int(x6.buffer_address()),
                int(self.sched_t.buffer_address()),
                int(fold_dst.buffer_address()),
                int(self.sync_v6_t.buffer_address()),
                0,
                200_000_000,
            ]
            + self.xy_packed
            for w in range(N_WORKERS)
        ]

        def rt_for(idxs):
            rt = ttnn.RuntimeArgs()
            for i in idxs:
                cx, cy = self.coords[i]
                rt[cx][cy] = list(args[i])
            return rt

        defines = [("MK_U2D", "0")]
        nocs = {0: ttnn.NOC.NOC_0, 1: ttnn.NOC.NOC_1}
        ks = []
        for br in (0, 1):
            ii = [i for i in range(N_WORKERS) if self.br_noc[i] == br]
            if not ii:
                continue
            crs = ttnn.CoreRangeSet(
                [ttnn.CoreRange(ttnn.CoreCoord(*self.coords[i]), ttnn.CoreCoord(*self.coords[i])) for i in ii]
            )
            ks.append(
                ttnn.KernelDescriptor(
                    kernel_source=KERNEL_V6,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=self._ct_v6,
                    defines=defines,
                    runtime_args=rt_for(ii),
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=nocs[br]
                    ),
                )
            )
            ks.append(
                ttnn.KernelDescriptor(
                    kernel_source=KERNEL_V6,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=self._ct_v6,
                    defines=defines,
                    runtime_args=rt_for(ii),
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1, noc=nocs[1 - br]
                    ),
                )
            )
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False
        )
        cc.unpack_to_dest_mode = modes
        ks.append(
            ttnn.KernelDescriptor(
                kernel_source=KERNEL_V6,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=[],
                defines=defines,
                runtime_args=rt_for(range(N_WORKERS)),
                config=cc,
            )
        )
        pd = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)
        ttnn.generic_op([x6, self.sched_t, self.ctrl_v6_t, self.sync_v6_t, fold_dst, arena], pd)
        ttnn.deallocate(arena)
        return fold_dst

    def release_v6_trace(self):
        if self._v6_tid is not None:
            try:
                ttnn.release_trace(self.dev, self._v6_tid)
            except Exception:
                pass
            self._v6_tid = None
        self._v6_buf_addrs = None

    def _push_ctrl_v6(self, n_words: int):
        cr = self._ctrl_v6_stage
        slot = self._ctrl_v6_idx & 63
        self._ctrl_v6_idx = (self._ctrl_v6_idx + 1) & 0x7FFFFFFF
        for v in self._ctrl_v6_views[slot]:
            v[0, :n_words] = cr[:n_words]
        t0 = time.perf_counter()
        ttnn.copy_host_to_device_tensor(self._ctrl_v6_hosts[slot], self.ctrl_v6_d)
        self.t_ctrl += time.perf_counter() - t0

    def _stage_ctrl_v6(self, addrs6, w_u32_36, acc_prev: int = 0):
        cr = self._ctrl_v6_stage
        cr[0] = 1
        cr[1:4] = 0
        cr[4:10] = addrs6
        cr[10:46] = w_u32_36
        self._push_ctrl_v6(46)

    def capture_v6_trace(self, x6, fold_dst):
        self.init_v6()
        want_addrs = (int(x6.buffer_address()), int(fold_dst.buffer_address()))
        if self._v6_tid is not None:
            if self._v6_buf_addrs is None or self._v6_buf_addrs == want_addrs:
                self._v6_buf_addrs = want_addrs
                return self._v6_tid
            self.release_v6_trace()
        a0 = [self.slot_addr[i % len(self.slot_addr)] for i in range(6)]
        cr = self._ctrl_v6_stage
        if self._ct_v6 is None:
            cr.fill(0)
            cr[0] = 2
            cr[4:10] = a0
            cr[10] = 0x3F800000
            cr[46:52] = a0
            cr[52] = 0x3F800000
            self._push_ctrl_v6(88)
            self.run_v6(x6, fold_dst)
            cr.fill(0)
            cr[0] = 1
            cr[4:10] = a0
            self._push_ctrl_v6(46)
            self.run_v6(x6, fold_dst)
        else:
            cr.fill(0)
            cr[0] = 1
            cr[4:10] = a0
            self._push_ctrl_v6(46)
        ttnn.synchronize_device(self.dev)
        self._zero(self.sync_v6_t, 64)
        ttnn.synchronize_device(self.dev)
        tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self.run_v6(x6, fold_dst)
        ttnn.end_trace_capture(self.dev, tid, cq_id=0)
        self._v6_tid = tid
        self._v6_buf_addrs = want_addrs
        return tid

    def exec_v6_groups(self, layer: int, idx_l, wt_l, addr_map: dict, x6=None, fold_dst=None):
        """Partition all unique experts across s<=6 tokens in ascending expert ID order into ceil(U/6) groups
        and execute all groups in ONE L1-pipelined 6-token trace launch directly into v_moe_fold32."""
        s = len(idx_l)
        used_e = sorted({int(e) for row in idx_l for e in row})
        n_u = len(used_e)
        n_groups = (n_u + 5) // 6
        e_loc = {e: (i // 6, i % 6) for i, e in enumerate(used_e)}
        w_groups = np.zeros((n_groups, 6, 6), dtype=np.uint32)
        wt_arr = np.asarray(wt_l, dtype=np.float32)
        u_all = wt_arr.view(np.uint32)
        u_rne_all = (u_all + np.uint32(0x7FFF) + ((u_all >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
        for r in range(s):
            row_e = idx_l[r]
            row_u = u_rne_all[r]
            for k_i in range(TOPK):
                gi, pi = e_loc[int(row_e[k_i])]
                w_groups[gi, r, pi] = row_u[k_i]
        L_i = int(layer)
        cr = self._ctrl_v6_stage
        cr[0] = n_groups
        cr[1:4] = 0
        for gi in range(n_groups):
            ge = used_e[gi * 6 : (gi + 1) * 6]
            addrs = [addr_map[(L_i, e)] for e in ge]
            if len(addrs) < 6:
                addrs.extend([addrs[0]] * (6 - len(addrs)))
            off = 4 + gi * 42
            cr[off : off + 6] = addrs
            cr[off + 6 : off + 42] = w_groups[gi].reshape(36)
        self._push_ctrl_v6(4 + n_groups * 42)
        if self._v6_tid is not None:
            ttnn.execute_trace(self.dev, self._v6_tid, cq_id=0, blocking=False)
        else:
            self.run_v6(x6, fold_dst)
        return n_groups

    def release_verify_traces(self):
        self.release_v6_trace()
        if self._verify_tid is not None:
            try:
                ttnn.release_trace(self.dev, self._verify_tid)
            except Exception:
                pass
            self._verify_tid = None
        if self._verify_ag_keep is not None:
            try:
                ttnn.deallocate(self._verify_ag_keep)
            except Exception:
                pass
            self._verify_ag_keep = None
        self._verify_out = None

    def capture_verify_traces(self):
        if not self.ar_small or self.ctrl_d is None or self._verify_tid is not None:
            return
        from rope_cache_op import fold_add_f32, sum8_unfold_bf16
        if self._vx_row is None:
            self._vx_row = ttnn.from_torch(torch.zeros(1, 1, 1, 5120, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                           layout=ttnn.TILE_LAYOUT, device=self.dev, mesh_mapper=self._rep)
            self._vsh_row = ttnn.from_torch(torch.zeros(1, 1, 1, 5120, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                            layout=ttnn.TILE_LAYOUT, device=self.dev, mesh_mapper=self._rep)
        self._suppress_pf = True
        try:
            self.route(0, [0, 1, 2, 3, 4, 5], [0.2, 0.2, 0.2, 0.2, 0.1, 0.1])
            _ = self.moe(self._vx_row, self._vsh_row, 0)
            ttnn.synchronize_device(self.dev)
            tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
            y = self.run(self._vx_row)
            folded = fold_add_f32(y, self._vsh_row)
            self._verify_ag_keep = ttnn.all_gather(folded, dim=1)
            self._verify_out = sum8_unfold_bf16(self._verify_ag_keep)
            ttnn.end_trace_capture(self.dev, tid, cq_id=0)
            self._verify_tid = tid
        finally:
            self._suppress_pf = False

    def verify_moe(self, x, layer_moe, L, idx, wt, prof=None):
        """Multi-token continuation (DSpark verify, s <= 8) on the exact MXFP4 expert pool."""
        from rope_cache_op import cache_write_multi
        s = int(x.shape[2])
        if self.pf is not None and self.pf.sync:
            while not self.pf.q.empty():
                self.pf.step()
            for seq_k in list(self.pf.pending):
                self.pf.wait(self.pf.pending.pop(seq_k), set())
        bufs = self.__dict__.setdefault("_verify_out_bufs", {})
        out_s = bufs.get(s)
        if out_s is None:
            out_s = bufs[s] = ttnn.from_torch(
                torch.zeros(1, 1, s, 5120, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.dev,
                mesh_mapper=self._rep,
            )
        if self._vx_row is None:
            self._vx_row = ttnn.from_torch(torch.zeros(1, 1, 1, 5120, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                           layout=ttnn.TILE_LAYOUT, device=self.dev, mesh_mapper=self._rep)
            self._vsh_row = ttnn.from_torch(torch.zeros(1, 1, 1, 5120, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                            layout=ttnn.TILE_LAYOUT, device=self.dev, mesh_mapper=self._rep)
        idx_l = idx.tolist()
        wt_l = wt.tolist() if hasattr(wt, "tolist") else wt
        used = [(int(L), int(e)) for e in sorted({int(v) for row in idx_l for v in row})]
        self._suppress_pf = True
        try:
            if prof is not None:
                ttnn.synchronize_device(self.dev); t0 = time.perf_counter(); m0 = self.misses
            self._ensure(used)
            if prof is not None:
                ttnn.synchronize_device(self.dev)
                prof["moe ensure"] += time.perf_counter() - t0
                prof["misses"] += self.misses - m0
                prof["unique"] += len(used)
            sh_all = layer_moe.shared(x)
            for r in range(s):
                if s == 1:
                    ttnn.copy(x, self._vx_row)
                    ttnn.copy(sh_all, self._vsh_row)
                else:
                    cache_write_multi(self._vx_row, x, 0, 1, src_row=r)
                    cache_write_multi(self._vsh_row, sh_all, 0, 1, src_row=r)
                self.route(L, idx_l[r], wt_l[r])
                if self._verify_tid is not None:
                    ttnn.execute_trace(self.dev, self._verify_tid, cq_id=0, blocking=False)
                    out_r = self._verify_out
                else:
                    out_r = self.moe(self._vx_row, self._vsh_row, L)
                cache_write_multi(out_s, out_r, r, 1)
            ttnn.deallocate(sh_all)
        finally:
            self._suppress_pf = False
        return out_s

    def diag(self):
        """Sync words of every core on one chip, for debugging a stall."""
        dev0 = int(self.dev.get_device_id(ttnn.MeshCoordinate(0, 0)))
        a = int(self.sync_t.buffer_address())
        return np.stack([np.frombuffer(bytes(ttnn.cluster.read_from_core(dev0, vx, vy, a, 256)), np.uint32) for vx, vy in self.vxy])
