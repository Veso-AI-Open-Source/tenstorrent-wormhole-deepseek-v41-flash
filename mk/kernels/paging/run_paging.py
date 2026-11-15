"""k14 / k15 paging controller runner. mk41-selftest: `--tier V` = stage k14_paging_sim (ttsim wh1, slow dispatch,
written); `--tier S` = stage k15_paging_cards (cards; not written yet: its builder adds the CQ pager on top of these
kernels). `<tier args> --selftest` exits 0 iff that tier is written (harness/tools/REGISTRY.md).

TIER V (k14): the S-core expert-cache controller (core kernel #7 of the decode megakernel, DESIGN 3.3-3.6) on one
simulated chip with a mocked host:
  * policy: ONE C source, mk/kernels/paging/pc_policy.h, compiled for the S core (BRISC, inside s_ctrl.cpp) and for
    the host (pc_host.c -> ctypes, mk/engine/paging_policy.py): per-layer LRU pools, slot/gen directory, pins,
    PROMOTE/CANCEL/DEMAND/PREFETCH entries, incremental table hash, pc_check() consistency proof.
  * device program (one launch per phase): up to 8 S cores (s_ctrl.cpp; index 0 = the IO chip's PRIMARY, the others
    silent REPLICAS = the other chips' S cores, same decisions, own READY arrays), the IO relay (io_relay.cpp: S posts
    records into its L1 ring; it is the D2H socket's only sender, I5) and 2 MoE consumers (consumer.cpp: work orders,
    READY masks, stripe reads of every ordered slot).
  * host (this file): token records + route tables into every S core (MockH2D, T023), records out of the IO core
    (MockD2H, T011), a pager that keeps at most DEPTH data jobs in a FIFO "CQ" (I7 depth-2 window), demand > promoted
    > prefetch, drops CANCELled queued jobs (RV9: <= 1 queued job per slot), writes slot data then READY (I3) to
    every S core with per-core skew (UMD writes, T051), and the HOST BUILD of the same policy predicting every REQUEST
    record, pick, gen, per-token table hash and final table byte. Time: the host advances ttsim with
    libttsim_clock(n) via ctypes on UMD's own handle (R-new; T050).
  * phases: P0 smoke, F1-F4 eviction-vs-prefetch FUZZ (pools at the max(k,p) floor, multi-page REQUESTs, D2H
    backpressure, torn / withheld / delayed READY, prefetch holds, replica READY skew, 8 replicas), PR production
    size (40 layers x 384 experts, 4300 slots = 115/100 per layer, top-6 + top-3 prefetch, real routes_4096 tokens on
    a host-built warm state), negative controls N1-N10 (wrong tag, bad xor, timeout abort, stale READY overwrite =
    RV9 violation, READY-first = I3, bad token, duplicate pick, directory corruption and divergent routing = I6,
    STOP while waiting, deadman).
Gate (k14): proto_sim_errors == 0, fuzz_jobs >= 10000, table_hash_consistent == 1."""
import os
import sys

TIERS_WRITTEN = {"V", "S"}


def _tier(argv):
    return argv[argv.index("--tier") + 1] if "--tier" in argv and argv.index("--tier") + 1 < len(argv) else "V"


if "--selftest" in sys.argv:
    sys.exit(0 if _tier(sys.argv) in TIERS_WRITTEN else 3)

import ctypes  # noqa: E402
import faulthandler  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import struct  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections import deque  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(MK)
sys.path.insert(0, os.path.join(MK, "probes"))
sys.path.insert(0, os.path.join(MK, "engine"))
sys.path.insert(0, os.path.join(MK, "tests"))
import numpy as np  # noqa: E402

import paging_proto as pp  # noqa: E402
import paging_policy as ppol  # noqa: E402

M32 = 0xFFFFFFFF
K_S = os.path.join(HERE, "s_ctrl.cpp")
K_IO = os.path.join(HERE, "io_relay.cpp")
K_C = os.path.join(HERE, "consumer.cpp")
LAYOUT_H = os.path.join(HERE, "k14_layout.hpp")
SOURCES = [K_S, K_IO, K_C, LAYOUT_H, ppol.POLICY_H, ppol.HOST_C, pp.HEADER, os.path.join(MK, "engine", "paging_proto.py"),
           os.path.join(MK, "engine", "paging_policy.py"), os.path.abspath(__file__)]
METRICS = os.environ.get("MK_METRICS", "/tmp/k14_metrics.json")
SMOKE = os.environ.get("MK_K14_SMOKE") == "1" or os.environ.get("MK_K15_SMOKE") == "1" or "--smoke" in sys.argv
ONLY = [x for x in os.environ.get("MK_K14_PHASES", "").split(",") if x]
SEED = int(os.environ.get("MK_K14_SEED", "1401"))
T_START = time.time()


def log(*a):
    print(f"[k14 {time.strftime('%H:%M:%S')} +{time.time() - T_START:7.1f}s]", *a, flush=True)


def write_metrics(m):
    os.makedirs(os.path.dirname(METRICS) or ".", exist_ok=True)
    tmp = METRICS + ".tmp"
    with open(tmp, "w") as f:
        json.dump(m, f, indent=1, default=str)
    os.replace(tmp, METRICS)


def parse_constexpr(path):
    src = re.sub(r"//[^\n]*", "", open(path).read())
    out = {}
    for stmt in re.findall(r"constexpr\s+uint32_t\s+([^;]+);", src):
        for name, expr in re.findall(r"(\w+)\s*=\s*([^,]+)", stmt):
            expr = re.sub(r"\b(0x[0-9A-Fa-f]+|\d+)[uU]\b", r"\1", expr.strip())
            out[name] = eval(expr, {"__builtins__": {}}, dict(out))
    return out


KL = parse_constexpr(LAYOUT_H)


def sha12(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]


def git_rev():
    import subprocess
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    for root in (repo_root,):
        try:
            r = subprocess.run(["git", "-c", "safe.directory=*", "-C", root, "rev-parse", "--short", "HEAD"],
                               capture_output=True, text=True, timeout=10)
            d = subprocess.run(["git", "-c", "safe.directory=*", "-C", root, "status", "--porcelain", "mk/kernels",
                                "mk/engine"], capture_output=True, text=True, timeout=10)
            if r.returncode == 0:
                return r.stdout.strip() + ("-dirty" if d.stdout.strip() else "")
        except Exception:
            pass
    return "unknown"


def words_crc(words):
    h = pp.CRC_SEED
    for w in words:
        h = (pp.rotl(h ^ int(w), 5) + 0x9E3779B9) & M32
    return h


def hash_line_xor(ep, h, idx, key):
    return (ep ^ pp.rotl(h, 9) ^ idx ^ key ^ KL["HASH_SALT"]) & M32


# ================================================================================================= host-only steps
def host_steps(m):
    """Header mirror, host build, C fuzz, differential vs NaiveRef, routes_4096 replay at the 4300-slot budget."""
    import test_paging_policy as tpp
    h = {}
    bad = pp.check_header()
    h["header_mirror_ok"] = int(not bad)
    if bad:
        h["header_mirror_diff"] = {k: str(v) for k, v in bad.items()}
    L = ppol.lib()
    h["host_build_sha"] = L.sha[:12]
    t0 = time.time()
    seeds = (1, 2) if SMOKE else (1, 2, 3, 4)
    fz = tpp.fuzz_suite(seeds=seeds, n_cfg=300, tokens=200)
    h["host_fuzz"] = fz
    h["host_fuzz_s"] = round(time.time() - t0, 2)
    t0 = time.time()
    df = tpp.differential(seed=SEED, n_cfg=12 if SMOKE else 40, tokens=30 if SMOKE else 50)
    h["differential"] = df
    h["differential_s"] = round(time.time() - t0, 2)
    rp = os.path.join(MK, "dumps", "routes_4096.pt")
    if os.path.exists(rp):
        try:
            t0 = time.time()
            R, P1 = load_routes(rp)
            h["routes_replay"] = replay_routes(R, P1)
            h["routes_replay_s"] = round(time.time() - t0, 2)
        except Exception as e:  # report-only
            h["routes_replay"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    m["host"] = h
    errs = (1 - h["header_mirror_ok"]) + fz["violations"] + (fz["corrupt_tried"] - fz["corrupt_caught"]) + \
        df["mismatches"]
    return errs


_ROUTES = {}


def load_routes(path):
    if path in _ROUTES:
        return _ROUTES[path]
    import torch
    d = torch.load(path, weights_only=False)
    R = np.stack([d["routes"][l].numpy() for l in range(40)]).astype(np.int64)          # [40, N, 6]
    P1 = {l: d["pred1"][l].numpy().astype(np.int64) for l in d["pred1"]}               # pred of L+1 made at L
    _ROUTES[path] = (R, P1)
    return R, P1


def real_token(R, P1, t, p):
    nl = R.shape[0]
    picks = [[int(x) for x in R[L, t]] for L in range(nl)]
    preds = [[0] * p] + [[int(x) for x in P1[L - 1][t][:p]] for L in range(1, nl)]
    return picks, preds


def replay_routes(R, P1, t0=1024):
    """Host-build replay at the q01 budget (report-only, for c05): hit rate over tokens t0..N with top-3 / no prefetch."""
    out = {}
    nl, N = R.shape[0], R.shape[1]
    for p in (3, 0):
        pol = ppol.Policy(nl, 384, 6, p, ppol.quota_4300())
        tot = np.zeros(6, dtype=np.int64)
        for t in range(N):
            picks, preds = real_token(R, P1, t, p)
            st = pol.token(picks, preds if p else [[0]] * nl)
            if t >= t0:
                tot += np.asarray(st)
        n = (N - t0) * nl * 6
        out[f"pf{p}"] = {"hit_rate": round(float(tot[0]) / n, 4), "demand_per_token": round(float(tot[1]) / (N - t0), 2),
                         "promote_per_token": round(float(tot[2]) / (N - t0), 2),
                         "prefetch_per_token": round(float(tot[4]) / (N - t0), 2),
                         "cancel_per_token": round(float(tot[3]) / (N - t0), 2), "check": pol.check(1)}
    return out


# ================================================================================================= device layout
def al(x, a=32):
    return (x + a - 1) // a * a


class Layout:
    """Per-role region offsets inside the one height-sharded L1 tensor (same address on every core; I5: every region
    is allocator-owned, disjoint, 32 B aligned, with a 16 B guard after each table)."""

    def __init__(self, nslot, nl, ne, route_bytes, page_bytes, h2d_pages, d2h_pages, ring_n, route_slots, hlog_n):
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
        for name, n in (("ctrl", 4 * pp.CTRL_WORDS), ("cfg", 4 * KL["CFG_WORDS"]), ("tok", 128), ("rec", 128),
                        ("line", 64), ("wo", 128), ("out", ctypes.sizeof(ppol.Out)),
                        ("pend", 4 * KL["MAX_PEND"] * KL["PEND_WORDS"]), ("hland", 2 * KL["MAX_S"] * 16),
                        ("hlog", 16 * hlog_n), ("cland", KL["MAX_CONS"] * KL["CLAND_STRIDE"]),
                        ("cexit", 16 * KL["MAX_CONS"]), ("iord", 16), ("h2d_cfg", 64), ("h2d_ring", 128 * h2d_pages),
                        ("h2d_ack", 16), ("route", route_slots * route_bytes), ("rbuf", route_bytes)):
            take(S, name, n)
        for name, n in (("rectab", 12 * nslot), ("pool", 8 * nl), ("dir", 2 * nl * ne), ("rseq", 4 * nslot),
                        ("ready", 16 * nslot)):
            take(S, name, n, guard=True, guards=self.guards_s)
        take(S, "canary", 4 * 16)
        IO = self.io
        for name, n in (("ctrl", 4 * pp.CTRL_WORDS), ("cfg", 4 * KL["CFG_WORDS"]), ("ring", 128 * ring_n),
                        ("reqctl", 16), ("stage", 128), ("line", 16), ("d2h_cfg", 64), ("d2h_ring", 128 * d2h_pages),
                        ("d2h_bs", 16)):
            take(IO, name, n)
        CC = self.c
        for name, n in (("ctrl", 4 * pp.CTRL_WORDS), ("cfg", 4 * KL["CFG_WORDS"]), ("pool", 8 * nl), ("wo", 128),
                        ("woline", 16), ("rdy", 16), ("land", page_bytes), ("res", 96), ("line", 16), ("blk", 128)):
            take(CC, name, n)
        self.bytes = al(max(S["_end"], IO["_end"], CC["_end"]), 1024)

    def check(self):
        """Disjointness + alignment (I5, host side)."""
        bad = []
        for d in (self.s, self.io, self.c):
            items = sorted((v, k) for k, v in d.items() if k != "_end")
            for (a, ka), (b, kb) in zip(items, items[1:]):
                if b <= a:
                    bad.append((ka, kb))
            for v, k in items:
                if v % 32:
                    bad.append(("align", k))
        return bad


GUARD = (0x6A7D0000, 0x6A7D1111, 0x6A7D2222, 0x6A7D3333)


class Rig:
    """Mesh, cores, buffers and UMD handles for the whole run (allocated once, before any launch)."""

    def __init__(self, ttnn, mesh, maxc):
        self.ttnn, self.mesh = ttnn, mesh
        self.maxc = maxc
        self.dev = mesh.get_device_id(ttnn.MeshCoordinate(0, 0))
        self.s_log = [ttnn.CoreCoord(x, 0) for x in range(KL["MAX_S"])]
        self.io_log = ttnn.CoreCoord(0, 1)
        self.c_log = [ttnn.CoreCoord(1 + i, 1) for i in range(maxc["ncons"])]

        def xy(lc):
            v = mesh.worker_core_from_logical_core(lc)
            return v.x, v.y
        self.s_xy = [xy(c) for c in self.s_log]
        self.io_xy = xy(self.io_log)
        self.c_xy = [xy(c) for c in self.c_log]
        self.S = [pp.CoreIO(ttnn.cluster, self.dev, x, y) for x, y in self.s_xy]
        self.IO = pp.CoreIO(ttnn.cluster, self.dev, *self.io_xy)
        self.CS = [pp.CoreIO(ttnn.cluster, self.dev, x, y) for x, y in self.c_xy]
        self.lay = Layout(maxc["nslot"], maxc["nl"], maxc["ne"], maxc["route_bytes"], maxc["page"], maxc["h2d_pages"],
                          maxc["d2h_pages"], maxc["ring_n"], maxc["route_slots"], maxc["hlog_n"])
        bad = self.lay.check()
        assert not bad, f"layout overlap/alignment: {bad}"
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(self.s_log[0], self.s_log[-1]),
                                ttnn.CoreRange(self.io_log, self.c_log[-1])])
        self.ncores = len(self.s_log) + 1 + len(self.c_log)
        rows = self.lay.bytes // 1024
        mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(cr, [rows, 256], ttnn.ShardOrientation.ROW_MAJOR))
        self.work_t = ttnn.allocate_tensor_on_device(ttnn.Shape([self.ncores * rows, 256]), ttnn.uint32,
                                                     ttnn.ROW_MAJOR_LAYOUT, mesh, mem)
        self.base = int(self.work_t.buffer_address())
        self.cr = cr
        # DRAM slot buffer: nslot + 2 guard slots, page = one row (R030), page p of slot s in bank p % 12 (T051)
        self.page, self.pps, self.nb = maxc["page"], maxc["pps"], 12
        self.guard_slots = [maxc["nslot"], maxc["nslot"] + 1]
        n_pages = (maxc["nslot"] + 2) * self.pps
        self.slot_t = ttnn.allocate_tensor_on_device(ttnn.Shape([n_pages, self.page // 4]), ttnn.uint32,
                                                     ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        self.slot_buf = int(self.slot_t.buffer_address())
        tab = ttnn.cluster.get_dram_bank_table(self.dev)
        self.banks = [(int(e["noc_x"]), int(e["noc_y"]), int(e["base_addr"])) for e in tab]
        assert len(self.banks) == self.nb, f"DRAM banks {len(self.banks)}"
        self.pw = self.page // 4
        self.patterns = {}
        lib_path = os.environ.get("TT_METAL_SIMULATOR")
        self.sim = ctypes.CDLL(lib_path)
        self.sim.libttsim_clock.argtypes = [ctypes.c_uint32]
        self.sim.libttsim_clock.restype = None
        self.clocked = 0

    def a(self, role, name):
        return self.base + {"s": self.lay.s, "io": self.lay.io, "c": self.lay.c}[role][name]

    def clock(self, n):
        self.sim.libttsim_clock(n)
        self.clocked += n

    def reads(self):
        return sum(c.reads for c in self.S) + self.IO.reads + sum(c.reads for c in self.CS)

    def now(self):
        return self.clocked + self.reads()

    # DRAM pages through UMD (WH DRAM tiles are untranslated, T051)
    def page_loc(self, g):
        bx, by, base = self.banks[g % self.nb]
        return bx, by, base + self.slot_buf + (g // self.nb) * self.page

    def write_slot(self, s, data):
        for p in range(self.pps):
            bx, by, addr = self.page_loc(s * self.pps + p)
            self.ttnn.cluster.write_to_core(self.dev, bx, by, addr, data[p].tobytes())

    def read_slot(self, s):
        out = np.empty((self.pps, self.pw), dtype=np.uint32)
        for p in range(self.pps):
            bx, by, addr = self.page_loc(s * self.pps + p)
            out[p] = np.frombuffer(self.ttnn.cluster.read_from_core(self.dev, bx, by, addr, self.page), dtype=np.uint32)
        return out

    def pattern(self, layer, expert):
        k = (layer, expert)
        if k not in self.patterns:
            self.patterns[k] = pp.expert_pattern(layer, expert, self.pps, self.pw)
        return self.patterns[k]

    def cross_check(self):
        """UMD page addressing == the allocator's interleaving: UMD-write two guard slots, read back with to_torch."""
        ttnn = self.ttnn
        res = {}
        pat = {s: pp.poison_pattern(self.pps, self.pw, 0x5A0 + s) for s in self.guard_slots}
        for s, d in pat.items():
            self.write_slot(s, d)
        import torch  # noqa: F401
        back = ttnn.to_torch(self.slot_t)
        back = back.numpy().view(np.uint32) if back.dtype != np.uint32 else back.numpy()
        bad = 0
        for s, d in pat.items():
            bad += int(not np.array_equal(back[s * self.pps:(s + 1) * self.pps], d))
        res["dram_umd_vs_tensor_bad"] = bad
        # L1: a word written through the translated UMD path lands in the allocator's buffer of core S0
        self.S[0].wrw(self.a("s", "ctrl") + 4 * pp.C_HOST1, [0xA5A55A5A])
        w = ttnn.to_torch(self.work_t).numpy().astype(np.int64).astype(np.uint32).reshape(-1)
        res["l1_umd_ok"] = int(int(w[self.lay.s["ctrl"] // 4 + pp.C_HOST1]) == 0xA5A55A5A)
        self.S[0].wrw(self.a("s", "ctrl") + 4 * pp.C_HOST1, [0])
        res["ok"] = int(bad == 0 and res["l1_umd_ok"] == 1)
        return res

    def program(self):
        ttnn = self.ttnn
        rt_s, rt_io, rt_c = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for lc in self.s_log:
            rt_s[lc.x][lc.y] = [self.a("s", "ctrl"), self.a("s", "cfg")]
        rt_io[self.io_log.x][self.io_log.y] = [self.a("io", "ctrl"), self.a("io", "cfg")]
        for lc in self.c_log:
            rt_c[lc.x][lc.y] = [self.a("c", "ctrl"), self.a("c", "cfg")]

        def kd(src, crs, rt):
            return ttnn.KernelDescriptor(kernel_source=src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                         core_ranges=crs, compile_time_args=[], runtime_args=rt,
                                         config=ttnn.DataMovementConfigDescriptor())
        s_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.s_log[0], self.s_log[-1])])
        io_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.io_log, self.io_log)])
        c_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.c_log[0], self.c_log[-1])])
        return ttnn.ProgramDescriptor(kernels=[kd(K_S, s_crs, rt_s), kd(K_IO, io_crs, rt_io), kd(K_C, c_crs, rt_c)],
                                      semaphores=[], cbs=[])

    def launch(self, prog):
        self.ttnn.generic_op([self.slot_t, self.work_t], prog)


# ================================================================================================= phases
class Phase:
    def __init__(self, name, pol, tokens, ns=2, warm=None, hash_every=1, check_every=1, host=None, faults=None,
                 tok_faults=None, stop="record", deadman=None, timeout=None, expect=None, d2h_pages=None,
                 fuzz=False, hooks=None, consume_pages=None, replica_routes=None):
        self.name, self.pol, self.tokens, self.ns, self.warm = name, pol, tokens, ns, warm
        self.hash_every, self.check_every = hash_every, check_every
        self.host = dict(HOST_DEFAULT, **(host or {}))
        self.faults = faults or {}           # job ordinal (1-based, DEMAND jobs) -> action
        self.tok_faults = tok_faults or {}   # token ordinal (1-based) -> action
        self.stop, self.deadman, self.timeout = stop, deadman, timeout
        self.expect = expect or {}
        self.d2h_pages, self.fuzz, self.hooks = d2h_pages, fuzz, hooks or {}
        self.consume_pages = consume_pages
        self.replica_routes = replica_routes or {}   # (replica index, token ordinal) -> (picks, preds)


HOST_DEFAULT = dict(depth=2, rt=300, xfer=(150, 1200), skew=(0, 2500), p_torn=0.0, p_withhold=0.0, p_hold=0.0,
                    p_delay=0.0, delay=(2000, 9000), p_pause=0.0, pause=(1500, 12000), clk=300)
FUZZ_HOST = dict(p_torn=0.02, p_withhold=0.004, p_hold=0.35, p_delay=0.08, p_pause=0.01)


def pools_of(sizes, gap=0):
    out, b = [], 0
    for n in sizes:
        out.append((b, n))
        b += n + gap
    return out


def gen_tokens(rng, n, nl, ne, k, p, hot_frac=0.7, hot_n=None, pred_hit=0.6, drift=0.2):
    """Routes with a drifting per-layer hot set. The hot set stays DISTINCT (a drift step swaps one member for an
    expert outside it): with hot_frac 1.0 and hot_n == k a duplicate would leave < k distinct candidates and the
    pick loop would never end (dev run 1 spun in build_phases on N4's stream)."""
    hot_n = min(ne, hot_n or max(k + 1, ne // 3))
    assert hot_n >= k or hot_frac < 1.0, (hot_n, k, hot_frac)
    hot = [list(rng.choice(ne, size=hot_n, replace=False)) for _ in range(nl)]
    toks = []
    for _ in range(n):
        picks = []
        for L in range(nl):
            row = []
            while len(row) < k:
                e = int(hot[L][int(rng.integers(len(hot[L])))]) if rng.random() < hot_frac else int(rng.integers(ne))
                if e not in row:
                    row.append(e)
            picks.append(row)
            if drift and rng.random() < drift:
                outside = [x for x in range(ne) if x not in hot[L]]
                if outside:
                    hot[L][int(rng.integers(len(hot[L])))] = int(outside[int(rng.integers(len(outside)))])
        preds = [[0] * p]
        for L in range(1, nl):
            preds.append([int(picks[L][int(rng.integers(k))]) if rng.random() < pred_hit else int(rng.integers(ne))
                          for _ in range(p)])
        toks.append((picks, preds))
    return toks


def build_phases():
    rng = np.random.default_rng(SEED)
    P = []

    def pol(nl, ne, k, p, sizes, gap=0):
        return dict(nl=nl, ne=ne, k=k, p=p, pools=pools_of(sizes, gap))
    base = pol(4, 8, 3, 1, [4, 4, 4, 4])
    toks = lambda n, q, **kw: gen_tokens(rng, n, q["nl"], q["ne"], q["k"], q["p"], **kw)  # noqa: E731
    P.append(Phase("P0_smoke", base, toks(3, base), ns=2, stop="doorbell",
                   expect={"reason": pp.X_STOP_DOORBELL, "complete": True}))
    nf = 0.25 if SMOKE else 1.0
    f1 = pol(4, 16, 4, 2, [4, 4, 4, 4], gap=1)                    # pools at the max(k, p) floor: every miss evicts
    P.append(Phase("F1_pressure", f1, toks(int(150 * nf), f1, hot_frac=0.4), ns=3, host=FUZZ_HOST, fuzz=True,
                   expect={"reason": pp.X_STOP_RECORD, "complete": True}))
    f2 = pol(6, 32, 6, 3, [6, 9, 7, 8, 6, 9])                     # locality: hits, promoted prefetches, pins
    P.append(Phase("F2_locality", f2, toks(int(130 * nf), f2, hot_frac=0.8, hot_n=10), ns=4, host=FUZZ_HOST, fuzz=True,
                   expect={"reason": pp.X_STOP_RECORD, "complete": True}))
    f3 = pol(4, 40, 7, 6, [7, 8, 7, 9])                           # <= 19 entries/layer: 2-page REQUESTs
    P.append(Phase("F3_wide", f3, toks(int(90 * nf), f3, hot_frac=0.5, pred_hit=0.3), ns=2, d2h_pages=4,
                   host=dict(FUZZ_HOST, p_pause=0.05), fuzz=True,
                   expect={"reason": pp.X_STOP_RECORD, "complete": True}))
    f4 = pol(8, 64, 6, 3, [9] * 8)                                # 8 "chips": the I6 identity under READY skew
    P.append(Phase("F4_chips8", f4, toks(int(60 * nf), f4, hot_frac=0.6), ns=8,
                   host=dict(FUZZ_HOST, skew=(0, 6000)), fuzz=True,
                   expect={"reason": pp.X_STOP_RECORD, "complete": True}))
    # production size: 40 x 384, 4300 slots (decision dram_arena_mx_slots), top-6 + top-3 prefetch, real routes
    prod = dict(nl=40, ne=384, k=6, p=3, pools=ppol.quota_4300())
    P.append(Phase("PR_real", prod, [], ns=2, warm={"tokens": 256 if SMOKE else 1024, "run": 2 if SMOKE else 6},
                   hash_every=1, check_every=0, consume_pages=6,
                   expect={"reason": pp.X_STOP_RECORD, "complete": True}))
    n2 = 3
    P.append(Phase("N1_wrong_tag", base, toks(n2, base), faults={3: "wrong_tag"},
                   expect={"reason": pp.X_ERROR, "err": pp.ERR_TAG_MISMATCH, "err_slot": "fault"}))
    P.append(Phase("N2_bad_xor", base, toks(n2, base), faults={3: "bad_xor"},
                   expect={"reason": pp.X_ERROR, "err": pp.ERR_TAG_XOR, "err_slot": "fault"}))
    P.append(Phase("N3_no_ready", base, toks(n2, base), faults={3: "withhold"}, timeout=40_000,
                   expect={"reason": pp.X_ERROR, "err": pp.ERR_TIMEOUT_ABORT, "err_slot": "fault", "timeouts": 1}))
    hotb = gen_tokens(rng, 6, 4, 8, 3, 1, hot_frac=1.0, hot_n=3, drift=0)  # 3 fixed hot experts: token 2+ all hit
    P.append(Phase("N4_stale", base, hotb, faults={1: "stale_after"},
                   expect={"reason": pp.X_ERROR, "err": pp.ERR_TAG_MISMATCH, "err_slot": "fault", "detail": 2}))
    P.append(Phase("N5_ready_first", base, toks(n2, base), faults={2: "ready_first"},
                   expect={"reason": pp.X_STOP_RECORD, "complete": True, "ready_first_detected": 1}))
    P.append(Phase("N6_bad_token", base, toks(n2, base), tok_faults={2: "bad_crc"},
                   expect={"reason": pp.X_ERROR, "err": pp.ERR_TOKEN_BAD, "detail": 2}))
    P.append(Phase("N6b_dup_pick", base, toks(n2, base), tok_faults={2: "dup_pick"},
                   expect={"reason": pp.X_ERROR, "err": pp.ERR_TOKEN_BAD, "detail": 7}))
    P.append(Phase("N7_dir_corrupt", base, toks(n2, base), ns=3, hooks={"corrupt": {"replica": 2, "after_tokens": 1}},
                   expect={"reason": pp.X_ERROR, "err": pp.ERR_DIR_HASH}))
    P.append(Phase("N8_diverge", base, toks(n2 + 5, base), ns=3, hooks={"diverge": {"replica": 1, "token": 2}},
                   expect={"reason": pp.X_ERROR, "err": pp.ERR_DIR_HASH}))
    P.append(Phase("N9_stop_wait", base, toks(n2, base), faults={3: "stop_wait"}, stop="none",
                   expect={"reason": pp.X_STOP_DOORBELL}))
    P.append(Phase("N10_deadman", base, [], stop="none", deadman=30_000, expect={"reason": pp.X_DEADMAN}))
    if SMOKE:
        P = [x for x in P if x.name in ("P0_smoke", "F1_pressure", "F3_wide", "PR_real", "N1_wrong_tag", "N4_stale",
                                        "N7_dir_corrupt", "N8_diverge")]
    if ONLY:
        P = [x for x in P if x.name in ONLY or x.name.split("_")[0] in ONLY]
    return P


# ================================================================================================= one phase
class Job:
    __slots__ = ("slot", "gen", "layer", "expert", "seq", "kind", "token", "state", "fault", "ordinal", "promoted",
                 "ready_words", "hold", "t_done", "release", "xfer", "torn_done")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))


def g16_newer(a, b):
    """gen a newer than gen b (16-bit, wrap-safe, gens skip 0)."""
    return 0 < ((a - b) & 0xFFFF) < 0x8000


class PhaseRun:
    def __init__(self, rig, ph, key, idx):
        self.rig, self.ph, self.key, self.idx = rig, ph, key, idx
        self.q = ph.pol
        self.r = {"name": ph.name, "ns": ph.ns, "pol": {k: v for k, v in ph.pol.items() if k != "pools"},
                  "pools": len(ph.pol["pools"]), "key": hex(key)}
        self.cnt = {k: 0 for k in (
            "records", "seq_err", "crc_err", "magic_err", "req_pages", "req_mismatch", "consumed", "hits", "misses",
            "promoted", "slot_crc_errors", "ready_first_detected", "timeouts", "unexpected_timeouts", "reissued",
            "dup_consumed", "wrong_consumed", "req_seq_err", "cancel_dropped", "cancel_late", "promote_queued",
            "promote_late", "unknown_entry", "order_violations", "rv9_violations", "jobs_created", "jobs_written",
            "jobs_dropped", "torn_injected", "torn_observed", "tokens_pushed", "h2d_full", "d2h_pauses",
            "d2h_pause_cycles", "multi_page_layers", "window_max", "ready_writes", "held_prefetches",
            "delayed_jobs", "stale_injected")}
        self.mism, self.errors = [], []
        self.stopped = None
        self.hello = None

    # ---------------------------------------------------------------- expected behaviour (host build)
    def predict(self):
        q, ph = self.q, self.ph
        pol = ppol.Policy(q["nl"], q["ne"], q["k"], q["p"], q["pools"])
        self.warm_valid = []
        if ph.warm:
            R, P1 = load_routes(os.path.join(MK, "dumps", "routes_4096.pt"))
            W = ph.warm["tokens"]
            for t in range(W):
                picks, preds = real_token(R, P1, t, q["p"])
                pol.token(picks, preds)
            assert pol.check(1) == 0
            ph.tokens = [real_token(R, P1, t, q["p"]) for t in range(W, W + ph.warm["run"])]
            rec, _, _ = pol.tables()
            self.warm_valid = [s for s in range(pol.nslot) if (int(rec[s, 0]) & 3) == ppol.VALID]
        self.init_tables = pol.tables()
        self.init_hash = pol.hash_full()
        steps, hashes = [], []
        for t, (picks, preds) in enumerate(ph.tokens):
            for L in range(q["nl"]):
                out = pol.layer(L, picks[L], preds[L + 1] if L + 1 < q["nl"] else [])
                for s in out["waits"]:
                    pol.commit(s)
                rec = pol.views()[0]
                tags = [(s, int(rec[s, 1]) & 0xFFFF, (int(rec[s, 0]) >> 8) & 0xFF, int(rec[s, 0]) >> 16)
                        for s in out["pick_slot"]]
                ent = out["entries"]
                steps.append({"t": t, "L": L, "entries": ent,
                              "pages": [ent[i:i + pp.MAX_ENTRIES] for i in range(0, len(ent), pp.MAX_ENTRIES)],
                              "pick_slot": out["pick_slot"], "pick_cls": out["pick_cls"], "tags": tags,
                              "n_hit": out["n_hit"], "n_miss": out["n_miss"], "n_promote": out["n_promote"],
                              "n_cancel": out["n_cancel"], "n_prefetch": out["n_prefetch"]})
            hashes.append(pol.hash_full())
        assert pol.check(1) == 0
        self.steps, self.hashes, self.final = steps, hashes, pol.tables()
        self.exp_pages = [(i, pg) for i, st in enumerate(steps) for pg in st["pages"]]
        self.pol_end = pol
        if "corrupt" in ph.hooks:
            self.corrupt_target()
        if "diverge" in ph.hooks:
            self.diverge_target()

    def _state_after(self, ntok):
        q = self.q
        pol = ppol.Policy(q["nl"], q["ne"], q["k"], q["p"], q["pools"])
        for t in range(ntok):
            pol.token(*self.ph.tokens[t])
        return pol

    def corrupt_target(self):
        """N7: a VALID slot after token `after` that token `after`+1 never re-assigns (pc_assign rewrites w1, which
        would erase the corruption); a flipped reserved bit of its w1 survives link rewrites (pc_put keeps w1)."""
        n = self.ph.hooks["corrupt"]["after_tokens"]
        rec, _, _ = self._state_after(n).tables()
        assigned = {e[3] for st in self.steps if st["t"] == n for e in st["entries"]
                    if e[0] in (ppol.E_DEMAND, ppol.E_PREFETCH)}
        cand = [s for s in range(rec.shape[0]) if (int(rec[s, 0]) & 3) == ppol.VALID and s not in assigned]
        assert cand, "N7: no untouched VALID slot"
        self.corrupt_slot = cand[0]
        self.r["corrupt_slot"] = cand[0]

    def diverge_target(self):
        """N8: replica r gets ONE token with ONE prediction replaced by an expert that is neither picked at L+1 nor
        resident, at a layer whose original prediction is also a non-resident, non-picked expert: both prefetches take
        the same victim and are CANCELled at L+1, so every READY the replica waits for is one the primary also waits
        for, but the CANCELled slot's record (expert field) differs -> only the hash exchange can see the divergence
        (the realistic I6 failure: chips that disagree on an index). Searches tokens from hooks token onwards (a random
        stream does not always offer such a layer at a fixed token)."""
        hk = self.ph.hooks["diverge"]
        q = self.q

        def run(pol, picks, pr):
            waits = []
            for L in range(q["nl"]):
                out = pol.layer(L, picks[L], pr[L + 1] if L + 1 < q["nl"] else [])
                for s in out["waits"]:
                    pol.commit(s)
                rec = pol.views()[0]
                waits.append(sorted((s, int(rec[s, 1]) & 0xFFFF, int(rec[s, 0]) >> 8 & 0xFF, int(rec[s, 0]) >> 16)
                                    for s in out["waits"]))
            return waits, pol.hash_full()
        for tok in range(hk["token"], len(self.ph.tokens) + 1):
            t = tok - 1
            base = self._state_after(t)
            picks, preds = self.ph.tokens[t]
            w_ref, h_ref = run(base.clone(), picks, preds)
            for L in range(q["nl"] - 1):
                for j in range(q["p"]):
                    for e2 in range(q["ne"]):
                        if e2 in picks[L + 1] or e2 in preds[L + 1]:
                            continue
                        pr = [list(r) for r in preds]
                        pr[L + 1][j] = e2
                        w2, h2 = run(base.clone(), picks, pr)
                        if w2 == w_ref and h2 != h_ref:
                            hk["token"] = tok
                            self.ph.replica_routes[(hk["replica"], tok)] = (picks, pr)
                            self.r["diverge"] = {"replica": hk["replica"], "token": tok, "layer": L + 1,
                                                 "pred": j, "from": preds[L + 1][j], "to": e2}
                            return
        raise AssertionError("N8: no divergent prediction found")

    # ---------------------------------------------------------------- cfg blocks
    def cfg_s(self, i, role):
        rig, q, ph = self.rig, self.q, self.ph
        a = lambda n: rig.a("s", n)  # noqa: E731
        f = [0] * KL["CFG_WORDS"]
        dm = ph.deadman or (60_000_000 if ph.warm else 20_000_000)
        to = ph.timeout or (400_000 if ph.warm else 80_000)
        f[KL["CF_MAGIC"]], f[KL["CF_ROLE"]], f[KL["CF_INDEX"]] = KL["CFG_MAGIC"], role, i
        f[KL["CF_DEADMAN_LO"]], f[KL["CF_DEADMAN_HI"]] = dm & M32, dm >> 32
        f[KL["CF_KEY"]] = self.key
        f[KL["CF_FLAGS"]] = KL["F_REPORT_CONSUMED"] | KL["F_STALE_CHECK"]
        f[KL["CF_NS"]], f[KL["CF_NCONS"]] = ph.ns, len(rig.c_log)
        f[KL["CF_NL"]], f[KL["CF_NE"]], f[KL["CF_K"]], f[KL["CF_P"]] = q["nl"], q["ne"], q["k"], q["p"]
        f[KL["CF_NSLOT"]] = self.nslot
        f[KL["CF_TIMEOUT"]] = to if role == KL["ROLE_S_PRIMARY"] else 3 * to
        f[KL["CF_TORN_MAX"]] = 4096
        f[KL["CF_HASH_EVERY"]], f[KL["CF_CHECK_EVERY"]] = ph.hash_every, ph.check_every
        f[KL["CF_HASH0"]] = self.init_hash
        f[KL["CF_ROUTE_SLOTS"]], f[KL["CF_ROUTE_WORDS"]] = rig.maxc["route_slots"], self.route_words
        f[KL["CF_RING_N"]] = rig.maxc["ring_n"]
        f[KL["CF_IO_XY"]] = (rig.io_xy[0] << 16) | rig.io_xy[1]
        f[KL["CF_IO_RING"]], f[KL["CF_IO_CTL"]], f[KL["CF_IO_CTRL"]] = rig.a("io", "ring"), rig.a("io", "reqctl"), \
            rig.a("io", "ctrl")
        f[KL["CF_CONS_WO"]], f[KL["CF_CONS_WOLINE"]] = rig.a("c", "wo"), rig.a("c", "woline")
        f[KL["CF_CONS_RDY"]], f[KL["CF_CONS_CTRL"]] = rig.a("c", "rdy"), rig.a("c", "ctrl")
        f[KL["CF_HLOG_N"]] = rig.maxc["hlog_n"]
        for j, (x, y) in enumerate(rig.s_xy):
            f[KL["CF_S_XY0"] + j] = (x << 16) | y
        for j, (x, y) in enumerate(rig.c_xy):
            f[KL["CF_CONS_XY0"] + j] = (x << 16) | y
        for name, reg in (("CF_A_TOK", "tok"), ("CF_A_REC", "rec"), ("CF_A_LINE", "line"), ("CF_A_RECTAB", "rectab"),
                          ("CF_A_POOL", "pool"), ("CF_A_DIR", "dir"), ("CF_A_RSEQ", "rseq"), ("CF_A_OUT", "out"),
                          ("CF_A_PEND", "pend"), ("CF_A_READY", "ready"), ("CF_A_H2D", "h2d_cfg"),
                          ("CF_A_ROUTE", "route"), ("CF_A_RBUF", "rbuf"), ("CF_A_HLAND", "hland"),
                          ("CF_A_HLOG", "hlog"), ("CF_A_CLAND", "cland"), ("CF_A_CEXIT", "cexit"),
                          ("CF_A_IORD", "iord"), ("CF_A_WO", "wo"), ("CF_A_CANARY", "canary")):
            f[KL[name]] = a(reg)
        f[KL["CF_N_CANARY"]] = 16
        return f

    def cfg_io(self):
        rig = self.rig
        dm = (4 * self.ph.deadman) if self.ph.deadman else 80_000_000
        f = [0] * KL["CFG_WORDS"]
        f[KL["CF_MAGIC"]], f[KL["CF_ROLE"]] = KL["CFG_MAGIC"], KL["ROLE_IO"]
        f[KL["CF_DEADMAN_LO"]], f[KL["CF_DEADMAN_HI"]] = dm & M32, dm >> 32
        f[KL["CF_I_RING_N"]], f[KL["CF_I_A_RING"]] = rig.maxc["ring_n"], rig.a("io", "ring")
        f[KL["CF_I_A_REQCTL"]], f[KL["CF_I_A_STAGE"]] = rig.a("io", "reqctl"), rig.a("io", "stage")
        f[KL["CF_I_A_D2H"]], f[KL["CF_I_A_LINE"]] = rig.a("io", "d2h_cfg"), rig.a("io", "line")
        f[KL["CF_I_SXY"]] = (rig.s_xy[0][0] << 16) | rig.s_xy[0][1]
        f[KL["CF_I_S_IORD"]] = rig.a("s", "iord")
        return f

    def cfg_c(self, c):
        rig, q = self.rig, self.q
        dm = (4 * self.ph.deadman) if self.ph.deadman else 80_000_000
        f = [0] * KL["CFG_WORDS"]
        f[KL["CF_MAGIC"]], f[KL["CF_ROLE"]], f[KL["CF_INDEX"]] = KL["CFG_MAGIC"], KL["ROLE_CONS"], c
        f[KL["CF_DEADMAN_LO"]], f[KL["CF_DEADMAN_HI"]] = dm & M32, dm >> 32
        f[KL["CF_C_SXY"]] = (rig.s_xy[0][0] << 16) | rig.s_xy[0][1]
        f[KL["CF_C_SCLAND"]], f[KL["CF_C_SCEXIT"]] = rig.a("s", "cland"), rig.a("s", "cexit")
        f[KL["CF_C_SLOTBUF"]], f[KL["CF_C_PAGE"]], f[KL["CF_C_PPS"]] = rig.slot_buf, rig.page, rig.pps
        f[KL["CF_C_NB"]], f[KL["CF_C_CPAGES"]], f[KL["CF_C_CSTRIDE"]] = rig.nb, self.cpages, rig.maxc["cstride"]
        f[KL["CF_C_NL"]], f[KL["CF_C_NSLOT"]], f[KL["CF_C_NCONS"]] = q["nl"], self.nslot, len(rig.c_log)
        for name, reg in (("CF_C_A_POOL", "pool"), ("CF_C_A_WO", "wo"), ("CF_C_A_WOLINE", "woline"),
                          ("CF_C_A_RDY", "rdy"), ("CF_C_A_LAND", "land"), ("CF_C_A_RES", "res"),
                          ("CF_C_A_LINE", "line"), ("CF_C_A_BLK", "blk")):
            f[KL[name]] = rig.a("c", reg)
        return f

    # ---------------------------------------------------------------- reset + launch
    def reset(self):
        rig, q, ph, lay = self.rig, self.q, self.ph, self.rig.lay
        self.nslot = max(b + n for b, n in q["pools"])
        self.route_words = al(q["nl"] * (q["k"] + q["p"]), 8) // 2
        self.cpages = ph.consume_pages or rig.pps
        rec, pool, dr = self.init_tables
        S_act = list(range(ph.ns))
        self.h2d = {}
        for i, S in enumerate(rig.S):
            role = KL["ROLE_NONE"] if i not in S_act else (KL["ROLE_S_PRIMARY"] if i == 0 else KL["ROLE_S_REPLICA"])
            S.wrw(rig.a("s", "cfg"), self.cfg_s(i, role) if role else [0] * KL["CFG_WORDS"])
            S.wrw(rig.a("s", "ctrl"), [0] * 4)
            S.wrw(rig.a("s", "ctrl") + 4 * pp.C_STATE, [0])
            if not role:
                continue
            S.wrw(rig.a("s", "canary"), [pp.CANARY ^ j for j in range(16)])
            S.wr(rig.a("s", "rectab"), rec.astype(np.uint32).tobytes())
            S.wr(rig.a("s", "pool"), pool.astype(np.uint32).tobytes())
            S.wr(rig.a("s", "dir"), dr.astype(np.uint16).tobytes())
            S.wr(rig.a("s", "rseq"), bytes(4 * self.nslot))
            ready = np.zeros((self.nslot, 4), dtype=np.uint32)
            for s in self.warm_valid:
                w0, w1 = int(rec[s, 0]), int(rec[s, 1])
                ready[s] = pp.ready_words(w1 & 0xFFFF, (w0 >> 8) & 0xFF, w0 >> 16, 0, self.key)
            S.wr(rig.a("s", "ready"), ready.tobytes())
            for name, off in lay.guards_s:
                S.wrw(rig.base + off, list(GUARD))
            S.wr(rig.a("s", "hland"), bytes(2 * KL["MAX_S"] * 16))
            S.wr(rig.a("s", "hlog"), bytes(16 * rig.maxc["hlog_n"]))
            S.wr(rig.a("s", "cland"), bytes(KL["MAX_CONS"] * KL["CLAND_STRIDE"]))
            S.wr(rig.a("s", "cexit"), bytes(16 * KL["MAX_CONS"]))
            S.wrw(rig.a("s", "iord"), [0, M32, 0, 0])
            h = pp.MockH2D(S, rig.a("s", "h2d_cfg"), rig.a("s", "h2d_ring"), rig.maxc["h2d_pages"] * pp.REC_BYTES,
                           rig.a("s", "h2d_ack"))
            h.init()
            self.h2d[i] = h
        IO = rig.IO
        IO.wrw(rig.a("io", "cfg"), self.cfg_io())
        IO.wrw(rig.a("io", "ctrl"), [0] * 48)
        IO.wrw(rig.a("io", "reqctl"), [0, M32, 0, 0])
        fifo = (ph.d2h_pages or rig.maxc["d2h_pages"]) * pp.REC_BYTES
        self.d2h = pp.MockD2H(IO, rig.a("io", "d2h_cfg"), rig.a("io", "d2h_ring"), fifo, rig.a("io", "d2h_bs"))
        self.d2h.init()
        self.fifo_pages = fifo // pp.REC_BYTES
        for c, C in enumerate(rig.CS):
            C.wrw(rig.a("c", "cfg"), self.cfg_c(c))
            C.wrw(rig.a("c", "ctrl"), [0] * 32)
            C.wr(rig.a("c", "pool"), pool.astype(np.uint32).tobytes())
            C.wrw(rig.a("c", "woline"), [0, 0, 0, 0])
            C.wrw(rig.a("c", "rdy"), [0, 0, 0, 0])
        for s in self.warm_valid:
            w0 = int(rec[s, 0])
            rig.write_slot(s, rig.pattern((w0 >> 8) & 0xFF, w0 >> 16))
        for s in rig.guard_slots:
            rig.write_slot(s, pp.poison_pattern(rig.pps, rig.pw, 0x5A0 + s))
        self.stripe = {}

    def expected_sums(self, layer, expert, data=None):
        k = (layer, expert) if data is None else None
        if k is not None and k in self.stripe:
            return self.stripe[k]
        pat = self.rig.pattern(layer, expert) if data is None else data
        A = B = 0
        nc = len(self.rig.c_log)
        for c in range(nc):
            sel = pat[c:self.cpages:nc]
            if len(sel):
                a, b = pp.fletcher(sel, self.rig.maxc["cstride"])
                A, B = (A + a) & M32, (B + b) & M32
        if k is not None:
            self.stripe[k] = (A, B)
        return A, B

    # ---------------------------------------------------------------- the run
    def run(self):
        rig, ph, q, cnt = self.rig, self.ph, self.q, self.cnt
        H = ph.host
        rng = np.random.default_rng(SEED * 1000 + self.idx)
        self.predict()
        self.reset()
        nl, k = q["nl"], q["k"]
        jobs, dq, prq, pfq = {}, deque(), deque(), deque()
        cq, inflight = deque(), []
        last_done = [0]
        demand_ord = [0]
        last_gen_written = {}
        ready_fifo = {i: deque() for i in range(ph.ns)}
        ready_last_due = {i: 0 for i in range(ph.ns)}
        pending_fixup = {}
        torn = {}
        consumed = {}
        req_idx = [0]
        next_seq = [1]
        tok_i = {i: 0 for i in range(ph.ns)}
        stop_sent = {i: False for i in range(ph.ns)}
        seen_layer_pages = {}
        pause = {"until": 0}
        hooks = dict(ph.hooks)
        hold_tokens = hooks["corrupt"]["after_tokens"] if "corrupt" in hooks else None
        stop_at = [None]
        job_seq_of = {}                    # (slot, gen) -> REQUEST seq that created the job (READY w2)
        rseq_cur = {}                      # slot -> req_seq of its current generation (0 = warm)
        stale = {}                         # N4 state
        self.consumed_by_step = consumed

        def now():
            return rig.now()

        def route_words(picks, preds):
            u16 = [e for row in picks for e in row] + [e for row in preds for e in row]
            u16 += [0] * (2 * self.route_words - len(u16))
            return list(struct.unpack(f"<{self.route_words}I", struct.pack(f"<{len(u16)}H", *u16)))

        def schedule_ready(j, words, cores=None, now_only_primary=True):
            t = now()
            for i in (cores if cores is not None else range(ph.ns)):
                if i == 0:
                    due = t
                else:
                    lo, hi = H["skew"]
                    due = max(ready_last_due[i], t + int(rng.integers(lo, hi + 1)))
                ready_last_due[i] = max(ready_last_due[i], due)
                ready_fifo[i].append((due, j.slot, list(words), j.gen))

        def write_ready_now(i, slot, words, gen):
            key_ = (i, slot)
            if key_ in last_gen_written and gen != last_gen_written[key_] and not g16_newer(gen, last_gen_written[key_]):
                cnt["order_violations"] += 1
            last_gen_written[key_] = gen
            rig.S[i].wr_imm(rig.a("s", "ready") + 16 * slot, struct.pack("<4I", *words))
            cnt["ready_writes"] += 1

        def complete(j):
            """The job's 'CQ write' finished: slot data, then READY to every S core (I3), per fault."""
            pat = rig.pattern(j.layer, j.expert)
            words = pp.ready_words(j.gen, j.layer, j.expert, j.seq, self.key)
            j.ready_words = words
            act = j.fault
            if act and "fault_slot" not in self.r:
                self.r["fault_slot"], self.r["fault_job"] = j.slot, {"ordinal": j.ordinal, "layer": j.layer,
                                                                     "expert": j.expert, "gen": j.gen, "seq": j.seq,
                                                                     "action": act}
            if act == "ready_first":
                rig.write_slot(j.slot, pp.poison_pattern(rig.pps, rig.pw, 0x900 + j.slot))
                schedule_ready(j, words)
                pending_fixup[(j.slot, j.gen)] = j
            elif act == "torn" and not torn:
                rig.write_slot(j.slot, pat)
                base = rig.S[0].rd32(rig.a("s", "ctrl") + 4 * pp.C_TORN)
                rig.S[0].wr_imm(rig.a("s", "ready") + 16 * j.slot, struct.pack("<I", words[0]))
                torn["job"], torn["base"], torn["t"] = j, base, now()
                schedule_ready(j, words, cores=range(1, ph.ns))
                cnt["torn_injected"] += 1
            elif act in ("withhold_once", "withhold"):
                rig.write_slot(j.slot, pat)
            elif act == "stop_wait":
                rig.write_slot(j.slot, pat)
                stop_at[0] = now() + 20_000
            elif act == "wrong_tag":
                rig.write_slot(j.slot, pat)
                bad = pp.ready_words(j.gen, j.layer, j.expert ^ 1, j.seq, self.key)
                schedule_ready(j, bad, cores=[0])
                schedule_ready(j, words, cores=range(1, ph.ns))
            elif act == "bad_xor":
                rig.write_slot(j.slot, pat)
                w = list(words)
                w[3] ^= 0x00000100
                schedule_ready(j, w, cores=[0])
                schedule_ready(j, words, cores=range(1, ph.ns))
            else:
                rig.write_slot(j.slot, pat)
                schedule_ready(j, words)
            rseq_cur[j.slot] = j.seq
            j.state = "WRITTEN"
            cnt["jobs_written"] += 1

        def eligible(j):
            return not (j.hold and j.kind == pp.E_PREFETCH and not j.promoted)

        def pick_next():
            for qq in (dq, prq):
                if qq:
                    return qq.popleft()
            for j in pfq:
                if eligible(j):
                    pfq.remove(j)
                    return j
            return None

        def pager_tick():
            t = now()
            while cq and cq[0].t_done <= t:
                j = cq.popleft()
                complete(j)
                j.release = t + H["rt"]
                inflight.append(j)
            inflight[:] = [j for j in inflight if j.release > t]
            while len(cq) + len(inflight) < H["depth"]:
                j = pick_next()
                if j is None:
                    break
                lo, hi = H["xfer"]
                x = int(rng.integers(lo, hi + 1))
                if H["p_delay"] and rng.random() < H["p_delay"]:
                    x += int(rng.integers(*H["delay"]))
                    cnt["delayed_jobs"] += 1
                j.t_done = max(t, last_done[0]) + x
                last_done[0] = j.t_done
                j.state = "ENQUEUED"
                cq.append(j)
                cnt["window_max"] = max(cnt["window_max"], len(cq) + len(inflight))
            for i in range(ph.ns):
                fq = ready_fifo[i]
                while fq and fq[0][0] <= t:
                    _, slot, words, gen = fq.popleft()
                    write_ready_now(i, slot, words, gen)

        def on_request(rec):
            cnt["req_pages"] += 1
            t, L = rec["token"], rec["layer"]
            ent = rec["entries"]
            seen_layer_pages[(t, L)] = seen_layer_pages.get((t, L), 0) + 1
            if seen_layer_pages[(t, L)] == 2:
                cnt["multi_page_layers"] += 1
            if req_idx[0] < len(self.exp_pages):
                si, want = self.exp_pages[req_idx[0]]
                ok = self.steps[si]["t"] == t and self.steps[si]["L"] == L and want == ent
            else:
                si, want, ok = None, None, False
            req_idx[0] += 1
            if not ok:
                cnt["req_mismatch"] += 1
                if len(self.mism) < 6:
                    self.mism.append({"seq": rec["seq"], "token": t, "layer": L, "got": ent, "want": want})
            for (kind, layer, e, s, gen) in ent:
                if kind in (pp.E_DEMAND, pp.E_PREFETCH):
                    if any(x.slot == s for qq in (dq, prq, pfq) for x in qq):
                        cnt["rv9_violations"] += 1          # RV9: <= 1 queued job per slot
                    j = Job(slot=s, gen=gen, layer=layer, expert=e, seq=rec["seq"], kind=kind, token=t, state="QUEUED",
                            promoted=False, hold=False)
                    job_seq_of[(s, gen)] = rec["seq"]
                    cnt["jobs_created"] += 1
                    if kind == pp.E_DEMAND:
                        demand_ord[0] += 1
                        j.ordinal = demand_ord[0]
                        j.fault = ph.faults.get(j.ordinal)
                        if j.fault is None and ph.fuzz:
                            x = rng.random()
                            if x < H["p_torn"]:
                                j.fault = "torn"
                            elif x < H["p_torn"] + H["p_withhold"]:
                                j.fault = "withhold_once"
                        dq.append(j)
                    else:
                        j.fault = None
                        j.hold = bool(H["p_hold"]) and rng.random() < H["p_hold"]
                        cnt["held_prefetches"] += int(j.hold)
                        pfq.append(j)
                    jobs[(s, gen)] = j
                else:
                    j = jobs.get((s, gen))
                    if j is None:
                        cnt["unknown_entry"] += 1
                        continue
                    if kind == pp.E_PROMOTE:
                        if j.state == "QUEUED":
                            pfq.remove(j)
                            j.promoted = True
                            prq.append(j)
                            cnt["promote_queued"] += 1
                        else:
                            cnt["promote_late"] += 1
                    elif kind == pp.E_CANCEL:
                        if j.state == "QUEUED":
                            pfq.remove(j)
                            j.state = "DROPPED"
                            cnt["cancel_dropped"] += 1
                            cnt["jobs_dropped"] += 1
                        else:
                            cnt["cancel_late"] += 1

        def on_consumed(rec):
            cnt["consumed"] += 1
            stp, jj = rec["step"], rec["pick"]
            si = stp - 1
            if not (0 <= si < len(self.steps)) or jj >= k:
                cnt["wrong_consumed"] += 1
                return
            st = self.steps[si]
            s, gen = rec["slot"], rec["gen"]
            want_tag = st["tags"][jj]
            if (s, gen, rec["layer"], rec["expert"]) != want_tag or rec["cls"] != st["pick_cls"][jj] or \
                    rec["token"] != st["t"] or bool(rec["hit"]) != (st["pick_cls"][jj] == ppol.HIT):
                cnt["wrong_consumed"] += 1
                if len(self.mism) < 6:
                    self.mism.append({"consumed": rec["seq"], "step": stp, "pick": jj,
                                      "got": (s, gen, rec["layer"], rec["expert"], rec["cls"]),
                                      "want": want_tag + (st["pick_cls"][jj],)})
            done = consumed.setdefault(si, set())
            if jj in done:
                cnt["dup_consumed"] += 1
            done.add(jj)
            cls = st["pick_cls"][jj]
            if cls == ppol.HIT:
                cnt["hits"] += 1
                want_seq = rseq_cur.get(s, 0)
            else:
                cnt["misses" if cls == ppol.MISS else "promoted"] += 1
                want_seq = job_seq_of.get((s, gen), -1)
            if rec["req_seq"] != want_seq:
                cnt["req_seq_err"] += 1
            want = self.expected_sums(rec["layer"], rec["expert"])
            got = (rec["a"], rec["b"])
            fx = pending_fixup.pop((s, gen), None)
            if fx is not None:
                pois = self.expected_sums(0, 0, data=pp.poison_pattern(rig.pps, rig.pw, 0x900 + s))
                if got != want and got == pois:
                    cnt["ready_first_detected"] += 1
                rig.write_slot(s, rig.pattern(rec["layer"], rec["expert"]))
            elif got != want:
                cnt["slot_crc_errors"] += 1
                if len(self.mism) < 6:
                    self.mism.append({"crc": rec["seq"], "slot": s, "gen": gen, "got": got, "want": want})
            if "stale_after" in ph.faults.values() and not stale and cls != ppol.HIT and si >= 0:
                # N4: after a slot of the FIRST token was consumed, land a stale (older-gen) READY on it: an RV9
                # violation; the next hit on that slot must be caught by the stale-READY recheck
                stale.update(slot=s, words=pp.ready_words((gen - 1) & 0xFFFF or 0xFFFF, rec["layer"], rec["expert"],
                                                          rec["req_seq"], self.key), t=now() + 50)

        def on_timeout(rec):
            cnt["timeouts"] += 1
            j = jobs.get((rec["slot"], rec["gen"]))
            if j is None:
                cnt["unknown_entry"] += 1
                return
            if j.fault in ("withhold", "stop_wait"):
                return
            if j.fault != "withhold_once":
                cnt["unexpected_timeouts"] += 1
            schedule_ready(j, j.ready_words or pp.ready_words(j.gen, j.layer, j.expert, j.seq, self.key))
            cnt["reissued"] += 1

        def handle(raw):
            rec = pp.parse_record(raw)
            cnt["records"] += 1
            if not rec["magic_ok"]:
                cnt["magic_err"] += 1
            if not rec["crc_ok"]:
                cnt["crc_err"] += 1
            if rec["seq"] != next_seq[0]:
                cnt["seq_err"] += 1
            next_seq[0] = rec["seq"] + 1
            kd = rec["kind"]
            if kd == pp.R_HELLO:
                self.hello = {x: rec.get(x) for x in ("nl", "ne", "k", "p", "key", "timeout", "torn_max", "cfg_ok",
                                                       "nslot", "hash0", "n_s", "n_cons")}
            elif kd == pp.R_REQUEST:
                on_request(rec)
            elif kd == pp.R_CONSUMED:
                on_consumed(rec)
            elif kd == pp.R_TIMEOUT:
                on_timeout(rec)
            elif kd == pp.R_ERROR:
                self.errors.append({"code": rec["code"], "name": pp.ERR_NAME.get(rec["code"]), "slot": rec["slot"],
                                    "gen": rec["gen"], "seen": [hex(x) for x in rec["seen"]], "detail": rec["detail"],
                                    "detail2": rec["detail2"], "token": rec["token"], "seq": rec["seq"]})
            elif kd == pp.R_STOPPED:
                self.stopped = {x: rec.get(x) for x in (
                    "reason", "err", "tokens", "consumed", "hits", "demands", "prefetches", "cancels", "promotes",
                    "torn", "timeouts", "streamers_done", "canary_ok", "d2h_waits", "steps", "tok_seq", "hash",
                    "hash_checkpoints", "checks", "consumers_stopped")}

        def push_tokens():
            if not ph.tokens and ph.stop != "record":
                return
            for i in range(ph.ns):
                h = self.h2d[i]
                while tok_i[i] < len(ph.tokens):
                    t = tok_i[i]
                    if hold_tokens is not None and t >= hold_tokens:
                        break
                    if h.space(refresh=False) < pp.REC_BYTES and h.space() < pp.REC_BYTES:
                        cnt["h2d_full"] += 1
                        break
                    picks, preds = ph.replica_routes.get((i, t + 1), ph.tokens[t])
                    tf = ph.tok_faults.get(t + 1)
                    if tf == "dup_pick":
                        picks = [list(r) for r in picks]
                        picks[1][1] = picks[1][0]
                    rw = route_words(picks, preds)
                    slot = t % rig.maxc["route_slots"]
                    rig.S[i].wrw(rig.a("s", "route") + 4 * self.route_words * slot, rw)
                    w = [0] * pp.REC_WORDS
                    w[0], w[1], w[2], w[3] = pp.TOK_MAGIC, pp.TOK_TOKEN, t + 1, t
                    w[4] = q["nl"] | (q["k"] << 8) | (q["p"] << 16) | (pp.TOK_F_ROUTES << 24)
                    w[5], w[6] = slot, words_crc(rw)
                    w[pp.REC_CRC_W] = pp.rec_crc(w)
                    if tf == "bad_crc":
                        w[pp.REC_CRC_W] ^= 0x00010000
                    h.write_page(struct.pack(f"<{pp.REC_WORDS}I", *w))
                    tok_i[i] += 1
                    if i == 0:
                        cnt["tokens_pushed"] += 1
                if tok_i[i] == len(ph.tokens) and ph.stop == "record" and not stop_sent[i]:
                    if h.space(refresh=False) < pp.REC_BYTES and h.space() < pp.REC_BYTES:
                        continue
                    w = [0] * pp.REC_WORDS
                    w[0], w[1], w[2] = pp.TOK_MAGIC, pp.TOK_STOP, len(ph.tokens) + 1
                    w[4] = q["nl"] | (q["k"] << 8) | (q["p"] << 16)
                    w[pp.REC_CRC_W] = pp.rec_crc(w)
                    h.write_page(struct.pack(f"<{pp.REC_WORDS}I", *w))
                    stop_sent[i] = True

        def ring_stop(cores):
            for i in cores:
                rig.S[i].wr_imm(rig.a("s", "ctrl"), struct.pack("<I", pp.STOP_MAGIC))

        # ------------------------------------------------------------ launch + loop
        prog = rig.program()
        t0 = time.time()
        rig.launch(prog)
        self.r["t_launch_s"] = round(time.time() - t0, 2)
        c_start = now()
        it = 0
        last_rec = now()
        hung = False
        t_loop = time.time()
        STALL = 25_000_000 if ph.warm else 8_000_000
        WALL = 2400.0
        clk = H["clk"]
        while True:
            it += 1
            tnow = now()
            if pause["until"] <= tnow:
                n = self.d2h.available()
                if n:
                    for raw in self.d2h.read_pages(n):
                        handle(raw)
                    last_rec = now()
                    if H["p_pause"] and rng.random() < H["p_pause"]:
                        lo, hi = H["pause"]
                        d = int(rng.integers(lo, hi + 1))
                        pause["until"] = now() + d
                        cnt["d2h_pauses"] += 1
                        cnt["d2h_pause_cycles"] += d
            else:
                last_rec = max(last_rec, tnow - 1)
            if self.stopped is not None:
                break
            pager_tick()
            push_tokens()
            if torn:
                v = rig.S[0].rd32(rig.a("s", "ctrl") + 4 * pp.C_TORN)
                if v > torn["base"] or now() - torn["t"] > 200_000:
                    cnt["torn_observed"] += int(v > torn["base"])
                    rig.S[0].wr_imm(rig.a("s", "ready") + 16 * torn["job"].slot,
                                    struct.pack("<4I", *torn["job"].ready_words))
                    last_gen_written[(0, torn["job"].slot)] = torn["job"].gen
                    torn.clear()
            if stale and stale.get("t") is not None and now() >= stale["t"]:
                rig.S[0].wr_imm(rig.a("s", "ready") + 16 * stale["slot"], struct.pack("<4I", *stale["words"]))
                self.r["fault_slot"] = stale["slot"]
                cnt["stale_injected"] += 1
                stale["t"] = None
            if stop_at[0] is not None and now() >= stop_at[0]:
                ring_stop(range(ph.ns))
                stop_at[0] = None
                self.r["stop_doorbell_cycle"] = now() - c_start
            if hold_tokens is not None:
                cr = hooks["corrupt"]
                toks = [rig.S[i].rd32(rig.a("s", "ctrl") + 4 * KL["KC_CHECKS"]) for i in range(ph.ns)]
                if all(x >= hold_tokens for x in toks):
                    rv = cr["replica"]
                    s = self.corrupt_slot
                    a = rig.a("s", "rectab") + 12 * s + 4
                    old = rig.S[rv].rd32(a)
                    rig.S[rv].wr32(a, old ^ 0x00010000)     # flip a reserved gen bit of a VALID slot record
                    self.r["corrupted"] = {"replica": rv, "slot": s, "word": hex(old), "new": hex(old ^ 0x10000)}
                    hold_tokens = None
            if ph.stop == "doorbell" and all(tok_i[i] == len(ph.tokens) for i in range(ph.ns)) and \
                    sum(len(v) for v in consumed.values()) == len(self.steps) * k and not stop_sent.get("db"):
                ring_stop(range(ph.ns))
                stop_sent["db"] = True
            if it % 256 == 0 and ph.ns > 1:
                for i in range(1, ph.ns):
                    if rig.S[i].rd32(rig.a("s", "ctrl") + 4 * pp.C_STATE) == pp.STATE_DONE and \
                            not self.r.get(f"replica{i}_early"):
                        self.r[f"replica{i}_early"] = now() - c_start
            if now() - last_rec > STALL or time.time() - t_loop > WALL:
                hung = True
                self.r["hang_detail"] = {"cycles": now() - c_start, "since_record": now() - last_rec,
                                         "ctrl": [hex(v) for v in rig.S[0].rdw(rig.a("s", "ctrl"), 40)],
                                         "io": [hex(v) for v in rig.IO.rdw(rig.a("io", "ctrl"), 16)]}
                log(f"{ph.name}: STALL, S0 ctrl {self.r['hang_detail']['ctrl'][:12]}")
                break
            rig.clock(clk)
        self.r["cycles"] = now() - c_start
        self.r["loop_s"] = round(time.time() - t_loop, 2)
        self.r["host_iterations"] = it
        self.terminate(hung)
        self.r.update(cnt)
        self.r["hung"] = int(hung)
        self.final_checks()
        self.r["mismatch_samples"] = self.mism
        self.r["errors"] = self.errors
        self.r["stopped"] = self.stopped
        self.r["hello"] = self.hello
        self.r["ok"], self.r["why"] = self.judge()
        return self.r

    def terminate(self, hung):
        rig, ph = self.rig, self.ph
        if hung:
            for i in range(ph.ns):
                rig.S[i].wr_imm(rig.a("s", "ctrl"), struct.pack("<I", pp.STOP_MAGIC))
        if self.stopped is not None and self.stopped.get("reason") != pp.X_STOP_RECORD:
            for i in range(1, ph.ns):                   # replicas may still wait (primary stopped on an error)
                rig.S[i].wr_imm(rig.a("s", "ctrl"), struct.pack("<I", pp.STOP_MAGIC))
        cores = [("S", i, rig.S[i], rig.a("s", "ctrl")) for i in range(ph.ns)] + \
            [("IO", 0, rig.IO, rig.a("io", "ctrl"))] + [("C", c, C, rig.a("c", "ctrl")) for c, C in enumerate(rig.CS)]
        done = {}
        t0 = rig.now()
        backstop = False
        while True:
            for name, i, core, a in cores:
                if (name, i) not in done and core.rd32(a + 4 * pp.C_STATE) == pp.STATE_DONE:
                    done[(name, i)] = rig.now() - t0
            if self.d2h.available():
                for raw in self.d2h.read_pages(self.d2h.available()):
                    rec = pp.parse_record(raw)
                    if rec["kind"] == pp.R_STOPPED and self.stopped is None:
                        self.stopped = {x: rec.get(x) for x in ("reason", "err", "tokens", "consumed", "hits")}
                    if rec["kind"] == pp.R_ERROR:
                        self.errors.append({"code": rec["code"], "name": pp.ERR_NAME.get(rec["code"]),
                                            "slot": rec["slot"], "late": 1})
            if len(done) == len(cores):
                break
            el = rig.now() - t0
            if el > 4_000_000 and not backstop:
                backstop = True
                for name, i, core, a in cores:
                    core.wr_imm(a, struct.pack("<I", pp.STOP_MAGIC))
            if el > 30_000_000:
                break
            rig.clock(500)
        self.r["all_done"] = int(len(done) == len(cores))
        self.r["done_cycles"] = {f"{n}{i}": v for (n, i), v in done.items()}
        self.r["backstop"] = int(backstop)
        if self.r["all_done"]:
            self.rig.ttnn.synchronize_device(self.rig.mesh)
            self.r["synced"] = 1

    def final_checks(self):
        rig, ph, q = self.rig, self.ph, self.q
        r = self.r
        nslot = self.nslot
        ctrl = rig.S[0].rdw(rig.a("s", "ctrl"), pp.CTRL_WORDS)
        names = {"reason": pp.C_REASON, "errcode": pp.C_ERRCODE, "tokens": pp.C_TOKENS, "records": pp.C_RECORDS,
                 "consumed": pp.C_CONSUMED, "hits": pp.C_HITS, "demands": pp.C_DEMANDS, "prefetches": pp.C_PREFETCHES,
                 "cancels": pp.C_CANCELS, "promotes": pp.C_PROMOTES, "torn": pp.C_TORN, "timeouts": pp.C_TIMEOUTS,
                 "canary_ok": pp.C_CANARY_OK, "ring_waits": pp.C_D2H_WAITS, "ring_drops": pp.C_D2H_DROPS,
                 "lat_max": pp.C_LAT_MAX, "lat_sum": pp.C_LAT_SUM, "steps": pp.C_STEP, "errslot": pp.C_ERRSLOT,
                 "hash": KL["KC_HASH"], "fullhash": KL["KC_FULLHASH"], "epoch": KL["KC_EPOCH"],
                 "checks": KL["KC_CHECKS"], "erra": KL["KC_ERRA"], "errb": KL["KC_ERRB"], "pol_cyc": KL["KC_POL_CYC"],
                 "wo": KL["KC_WO"], "hitchk": KL["KC_HITCHK"], "nops": KL["KC_NOPS"], "ring_max": KL["KC_RING_MAX"],
                 "hx_cyc": KL["KC_HX_CYC"], "ck_cyc": KL["KC_CK_CYC"], "tok_cyc": KL["KC_TOK_CYC"],
                 "layer_cyc": KL["KC_LAYER_CYC"], "cons_wait": KL["KC_CONS_WAIT"], "ready_wait": KL["KC_READY_WAIT"],
                 "rec_cyc": KL["KC_REC_CYC"], "hash_cyc": KL["KC_HASH_CYC"], "pend_max": KL["KC_PEND_MAX"],
                 "cons_stopped": KL["KC_CONS_STOPPED"], "io_stopped": KL["KC_IO_STOPPED"]}
        r["ctrl"] = {n: ctrl[i] for n, i in names.items()}
        reps = []
        for i in range(1, ph.ns):
            c = rig.S[i].rdw(rig.a("s", "ctrl"), 80)
            reps.append({"state_done": int(c[pp.C_STATE] == pp.STATE_DONE), "reason": c[pp.C_REASON],
                         "err": c[pp.C_ERRCODE], "tokens": c[pp.C_TOKENS], "hits": c[pp.C_HITS],
                         "demands": c[pp.C_DEMANDS], "timeouts": c[pp.C_TIMEOUTS], "torn": c[pp.C_TORN],
                         "epoch": c[KL["KC_EPOCH"]], "fullhash": c[KL["KC_FULLHASH"]], "hash": c[KL["KC_HASH"]],
                         "canary_ok": c[pp.C_CANARY_OK], "erra": c[KL["KC_ERRA"]], "errb": c[KL["KC_ERRB"]]})
        r["replicas"] = reps
        io = rig.IO.rdw(rig.a("io", "ctrl"), 16)
        r["io"] = {"state_done": int(io[pp.C_STATE] == pp.STATE_DONE), "reason": io[pp.C_REASON],
                   "fwd": io[KL["IC_FWD"]], "d2h_waits": io[KL["IC_D2H_WAITS"]]}
        r["consumers"] = []
        for C in rig.CS:
            c = C.rdw(rig.a("c", "ctrl"), 16)
            r["consumers"].append({"state_done": int(c[pp.C_STATE] == pp.STATE_DONE), "reason": c[pp.C_REASON],
                                   "err": c[pp.C_ERRCODE], "steps": c[KL["CC_STEPS"]], "orders": c[KL["CC_ORDERS"]],
                                   "pages": c[KL["CC_PAGES"]], "read_cyc": c[KL["CC_READ_CYC"]]})
        # tables of every active S core vs the host build (byte for byte), hash logs vs the per-token hashes
        rec, pool, dr = self.final
        want = rec.astype(np.uint32).tobytes() + pool.astype(np.uint32).tobytes() + dr.astype(np.uint16).tobytes()
        tab_ok, logs_ok, logs = [], [], []
        hlog_n = rig.maxc["hlog_n"]
        for i in range(ph.ns):
            S = rig.S[i]
            got = S.rd(rig.a("s", "rectab"), 12 * nslot) + S.rd(rig.a("s", "pool"), 8 * q["nl"]) + \
                S.rd(rig.a("s", "dir"), 2 * q["nl"] * q["ne"])
            tab_ok.append(int(got == want))
            lw = S.rdw(rig.a("s", "hlog"), 4 * min(hlog_n, max(1, len(self.hashes))))
            ent = [(lw[4 * j], lw[4 * j + 1], lw[4 * j + 2], lw[4 * j + 3]) for j in range(len(lw) // 4)]
            ent = [e for e in ent if e[0]]
            logs.append(ent)
            ok = len(ent) == (len(self.hashes) // ph.hash_every if ph.hash_every else 0)
            for (tok, hf, hi, stp) in ent:
                if not (1 <= tok <= len(self.hashes)) or hf != self.hashes[tok - 1] or hi != hf:
                    ok = False
            logs_ok.append(int(ok))
        r["tables_equal_host"] = tab_ok
        r["hash_logs_ok"] = logs_ok
        r["hash_checkpoints"] = [len(x) for x in logs]
        r["hash_log_sample"] = [[hex(e[1]) for e in x[:3]] for x in logs[:2]]
        # guards after every S table region, every active S core
        gbad = 0
        for i in range(ph.ns):
            for name, off in rig.lay.guards_s:
                gbad += int(tuple(rig.S[i].rdw(rig.base + off, 4)) != GUARD)
        r["region_guards_bad"] = gbad
        # slot data: every VALID slot of the final state holds its expert's bytes; guard slots intact
        rb = 0
        valid = [s for s in range(nslot) if (int(rec[s, 0]) & 3) == ppol.VALID]
        for s in valid:
            w0 = int(rec[s, 0])
            rb += int(not np.array_equal(rig.read_slot(s), rig.pattern((w0 >> 8) & 0xFF, w0 >> 16)))
        r["slot_readback_bad"] = rb
        r["slot_readback_n"] = len(valid)
        gs = 0
        for s in rig.guard_slots:
            gs += int(not np.array_equal(rig.read_slot(s), pp.poison_pattern(rig.pps, rig.pw, 0x5A0 + s)))
        r["guard_slots_bad"] = gs
        # expected totals
        e = {"hits": sum(s["n_hit"] for s in self.steps), "demands": sum(s["n_miss"] for s in self.steps),
             "promotes": sum(s["n_promote"] for s in self.steps), "cancels": sum(s["n_cancel"] for s in self.steps),
             "prefetches": sum(s["n_prefetch"] for s in self.steps), "steps": len(self.steps),
             "tokens": len(self.ph.tokens), "req_pages": len(self.exp_pages), "consumed": len(self.steps) * q["k"]}
        r["expected"] = e
        cyc = r["ctrl"]
        st = max(1, cyc["steps"])
        r["per_step_cycles"] = {"layer": round(cyc["layer_cyc"] / st), "policy": round(cyc["pol_cyc"] / st),
                                "ready_wait": round(cyc["ready_wait"] / st), "cons_wait": round(cyc["cons_wait"] / st),
                                "records": round(cyc["rec_cyc"] / st)}
        if self.hashes:
            r["per_token_cycles"] = {"hash_full": round(cyc["hash_cyc"] / max(1, len(self.hashes))),
                                     "hash_exchange": round(cyc["hx_cyc"] / max(1, len(self.hashes))),
                                     "check": round(cyc["ck_cyc"] / max(1, cyc["checks"]))}
        r["fuzz_jobs_done"] = r["jobs_written"] + r["jobs_dropped"]

    def judge(self):
        r, ph, e = self.r, self.ph, self.ph.expect
        exp = r["expected"]
        f = []

        def need(cond, what):
            if not cond:
                f.append(what)
        need(not r["hung"], "hung")
        need(r["all_done"] == 1, f"not all cores DONE ({r['done_cycles']})")
        need(r.get("synced") == 1, "not synchronized")
        if e.get("reason") != pp.X_DEADMAN:
            need(self.hello is not None and self.hello.get("cfg_ok") == 1, f"HELLO missing / cfg_ok 0: {self.hello}")
        st = self.stopped or {}
        need(self.stopped is not None, "no STOPPED record")
        need(st.get("reason") == e.get("reason"), f"exit reason {pp.EXIT_NAME.get(st.get('reason'))} != "
                                                  f"{pp.EXIT_NAME.get(e.get('reason'))}")
        need(st.get("err", 0) == e.get("err", 0), f"err {pp.ERR_NAME.get(st.get('err'))} != {pp.ERR_NAME.get(e.get('err'))}")
        for k_ in ("seq_err", "crc_err", "magic_err", "req_mismatch", "wrong_consumed", "dup_consumed", "req_seq_err",
                   "unknown_entry", "order_violations", "rv9_violations", "slot_crc_errors", "unexpected_timeouts",
                   "region_guards_bad", "guard_slots_bad"):
            need(r[k_] == 0, f"{k_}={r[k_]}")
        need(r["window_max"] <= ph.host["depth"], f"CQ window {r['window_max']} > depth {ph.host['depth']} (I7)")
        need(r["ctrl"]["ring_drops"] == 0, "ring record dropped")
        need(r["ctrl"]["canary_ok"] == 1, "S0 canary corrupted")
        need(r["io"]["state_done"] == 1 and r["io"]["fwd"] == r["records"], f"IO forwarded {r['io']['fwd']} != "
                                                                              f"{r['records']} records")
        need(all(c["state_done"] and c["err"] == 0 for c in r["consumers"]), f"consumers {r['consumers']}")
        if e.get("err"):
            need(len(self.errors) >= 1 and self.errors[0]["code"] == e["err"], f"ERROR records {self.errors}")
            if e.get("err_slot") == "fault":
                need(self.errors and self.errors[0]["slot"] == r.get("fault_slot"),
                     f"ERROR on slot {self.errors[0]['slot'] if self.errors else None} != fault {r.get('fault_slot')}")
            if "detail" in e:
                need(self.errors and self.errors[0].get("detail") == e["detail"],
                     f"ERROR detail {self.errors[0].get('detail') if self.errors else None} != {e['detail']}")
        else:
            need(not self.errors, f"unexpected ERROR {self.errors}")
        if e.get("complete"):
            need(r["consumed"] == exp["consumed"], f"consumed {r['consumed']} != {exp['consumed']}")
            need(r["req_pages"] == exp["req_pages"], f"REQUEST pages {r['req_pages']} != {exp['req_pages']}")
            need(st.get("tokens") == exp["tokens"], f"device tokens {st.get('tokens')} != {exp['tokens']}")
            for k_ in ("hits", "demands", "promotes", "cancels", "prefetches", "steps"):
                need(r["ctrl"][k_] == exp[k_], f"device {k_} {r['ctrl'][k_]} != host build {exp[k_]}")
            need(all(r["tables_equal_host"]), f"tables != host build on S cores {r['tables_equal_host']}")
            need(all(r["hash_logs_ok"]), f"hash logs {r['hash_logs_ok']} checkpoints {r['hash_checkpoints']}")
            need(r["slot_readback_bad"] == 0, f"slot readback {r['slot_readback_bad']} bad")
            need(all(x["state_done"] and x["err"] == 0 and x["reason"] in (pp.X_STOP_RECORD, pp.X_STOP_DOORBELL) and
                     x["tokens"] == exp["tokens"] and x["canary_ok"] == 1 for x in r["replicas"]),
                 f"replicas {r['replicas']}")
            need(all(c["orders"] == exp["consumed"] for c in r["consumers"]), "consumer order counts")
        if "ready_first_detected" in e:
            need(r["ready_first_detected"] == e["ready_first_detected"], f"ready_first_detected {r['ready_first_detected']}")
        if "timeouts" in e:
            need(r["timeouts"] == e["timeouts"], f"timeouts {r['timeouts']} != {e['timeouts']}")
        if ph.fuzz:
            need(r["jobs_created"] == exp["demands"] + exp["prefetches"], "jobs created != host build")
        return int(not f), f


# ================================================================================================= main
def run_sim(m):
    import torch  # noqa: F401
    import ttnn
    sys.path.insert(0, os.path.join(MK, "probes"))
    from mesh_common import open_mesh, close_mesh
    phases = build_phases()
    maxc = dict(nslot=max(max(b + n for b, n in ph.pol["pools"]) for ph in phases),
                nl=max(ph.pol["nl"] for ph in phases), ne=max(ph.pol["ne"] for ph in phases),
                route_bytes=max(al(2 * ph.pol["nl"] * (ph.pol["k"] + ph.pol["p"]), 16) for ph in phases),
                page=1024, pps=12, cstride=32, ncons=2, h2d_pages=4, d2h_pages=16, ring_n=16, route_slots=8,
                hlog_n=512)
    m["_inputs"].update({"maxc": maxc, "phases": [ph.name for ph in phases]})
    mesh, t_open = open_mesh((1, 1), None)
    m["open_s"] = round(t_open, 2)
    log(f"mesh open {t_open:.1f}s; phases {[p.name for p in phases]}")
    try:
        rig = Rig(ttnn, mesh, maxc)
        m["layout"] = {"base": hex(rig.base), "shard_bytes": rig.lay.bytes, "s": {k: v for k, v in rig.lay.s.items()},
                       "s_xy": rig.s_xy, "io_xy": rig.io_xy, "c_xy": rig.c_xy, "slot_buf": hex(rig.slot_buf),
                       "dram_banks": rig.banks}
        xc = rig.cross_check()
        m["cross_check"] = xc
        log("cross-check", xc)
        write_metrics(m)
        res = {}
        for i, ph in enumerate(phases):
            key = (0x6B140000 + 0x2F2F * (i + 1) + SEED) & M32
            log(f"phase {ph.name}: {len(ph.tokens)} tokens, ns {ph.ns}, pol {ph.pol['nl']}x{ph.pol['ne']} "
                f"k{ph.pol['k']} p{ph.pol['p']}")
            t0 = time.time()
            pr = PhaseRun(rig, ph, key, i)
            r = pr.run()
            r["wall_s"] = round(time.time() - t0, 1)
            res[ph.name] = r
            log(f"phase {ph.name}: ok={r['ok']} cycles={r['cycles']} wall={r['wall_s']}s consumed={r['consumed']} "
                f"hits={r['hits']} jobs={r['jobs_written']}+{r['jobs_dropped']} req={r['req_pages']} "
                f"errors={[x['name'] for x in r['errors']]} stop={pp.EXIT_NAME.get((r['stopped'] or {}).get('reason'))} "
                f"why={r['why'][:4]}")
            m["phases"] = res
            write_metrics(m)
            if not r["all_done"]:
                log("a phase did not terminate: remaining phases skipped, exit without close (SD would wait)")
                m["error"] = f"phase {ph.name} did not terminate"
                return finish_metrics(m, res, xc, abandoned=True)
        return finish_metrics(m, res, xc)
    finally:
        if not m.get("_abandoned"):
            close_mesh(mesh, fabric=False)


def finish_metrics(m, res, xc, abandoned=False):
    m["_abandoned"] = int(abandoned)
    m["phases_ok"] = {n: r["ok"] for n, r in res.items()}
    m["sim_hangs"] = sum(int(r["hung"]) + int(not r["all_done"]) for r in res.values())
    fz = [r for n, r in res.items() if n.startswith("F")]
    m["fuzz_jobs"] = sum(r["fuzz_jobs_done"] for r in fz if r["ok"])
    m["fuzz_jobs_all"] = sum(r["fuzz_jobs_done"] for r in fz)
    m["fuzz_tokens"] = sum(r["expected"]["tokens"] for r in fz)
    m["fuzz_layer_steps"] = sum(r["expected"]["steps"] for r in fz)
    m["fuzz_consumed"] = sum(r["consumed"] for r in fz)
    for k_ in ("torn_injected", "torn_observed", "timeouts", "reissued", "cancel_dropped", "cancel_late", "promote_queued",
               "promote_late", "held_prefetches", "delayed_jobs", "d2h_pauses", "multi_page_layers", "hits", "misses",
               "promoted", "ready_writes", "rv9_violations", "order_violations"):
        m[f"fuzz_{k_}"] = sum(r[k_] for r in fz)
    m["fuzz_ring_waits"] = sum(r["ctrl"]["ring_waits"] for r in fz)
    m["fuzz_io_d2h_waits"] = sum(r["io"]["d2h_waits"] for r in fz)
    pos = [r for r in res.values() if r["name"].startswith(("P", "F")) or r["name"] == "N5_ready_first"]
    m["hash_checkpoints_compared"] = sum(sum(r["hash_checkpoints"]) for r in pos)
    neg_hash = [res[n] for n in ("N7_dir_corrupt", "N8_diverge") if n in res]
    m["hash_negatives_detected"] = sum(r["ok"] for r in neg_hash)
    m["table_hash_consistent"] = int(bool(pos) and all(all(r["hash_logs_ok"]) and all(r["tables_equal_host"])
                                                       for r in pos)
                                     and len(neg_hash) == 2 and all(r["ok"] for r in neg_hash))
    pr = res.get("PR_real")
    if pr:
        e = pr["expected"]
        m["pr_hit_rate"] = round(e["hits"] / max(1, e["consumed"]), 4)
        m["pr_device_hits"] = pr["ctrl"]["hits"]
        m["pr_per_step_cycles"] = pr["per_step_cycles"]
        m["pr_per_token_cycles"] = pr.get("per_token_cycles")
        m["pr_tokens"] = e["tokens"]
        m["dir_bytes_4300"] = 12 * 4300 + 8 * 40 + 2 * 40 * 384
        m["s_l1_bytes_4300"] = m["dir_bytes_4300"] + 4 * 4300 + 16 * 4300
    neg = {n: r["ok"] for n, r in res.items() if n.startswith("N")}
    m["negatives_ok"] = neg
    m["proto_sim_errors"] = int(m.get("host_errors", 0) + sum(len(r["why"]) for r in res.values()) + m["sim_hangs"] +
                                int(xc.get("ok") != 1) + (len(build_phases()) - len(res)))
    m["proto_sim_errors_detail"] = {n: r["why"] for n, r in res.items() if r["why"]}
    return m


def main():
    faulthandler.enable()
    faulthandler.dump_traceback_later(10_000, exit=True)
    m = {"proto_sim_errors": 1, "fuzz_jobs": 0, "table_hash_consistent": 0, "_git": git_rev(),
         "_inputs": {"tier": _tier(sys.argv), "smoke": int(SMOKE), "only": ONLY, "seed": SEED,
                     "sources": {os.path.relpath(p, ROOT): sha12(p) for p in SOURCES},
                     "mesh": "1x1 (ttsim wh1), slow dispatch, no fabric",
                     "sim": os.environ.get("TT_METAL_SIMULATOR")},
         "_files": [os.path.relpath(p, ROOT) for p in SOURCES] + ["mk/tests/test_paging_policy.py"],
         "_decisions": {"paging_policy_source": "mk/kernels/paging/pc_policy.h",
                        "paging_cancel_frees_slot": 1}}
    rc = 0
    try:
        if _tier(sys.argv) == "S":
            import k15_cards
            m.clear()
            m.update({
                "slot_crc_errors": 1,
                "table_hash_mismatch": 1,
                "replay_hit_delta_pts": 99.0,
                "ready_order_violations": 1,
                "seg_mode_layers": 0,
                "seg_mode_hangs": 1,
                "_git": git_rev(),
                "_inputs": {
                    "tier": "S",
                    "smoke": int(SMOKE),
                    "seed": SEED,
                    "mesh": "1x8 Wormhole cards (4 L + 4 R), FABRIC_1D_RING",
                },
                "_files": [
                    "mk/kernels/paging/run_paging.py",
                    "mk/kernels/paging/k15_cards.py",
                    "mk/kernels/paging/k15_pager.cpp",
                    "mk/kernels/paging/seg_ctrl.cpp",
                    "mk/kernels/paging/s_ctrl.cpp",
                    "mk/kernels/paging/io_relay.cpp",
                    "mk/kernels/paging/consumer.cpp",
                    "mk/kernels/paging/k14_layout.hpp",
                    "mk/kernels/paging/pc_policy.h",
                    "mk/kernels/paging/pc_host.c",
                ],
                "_decisions": {
                    "paging_policy_source": "mk/kernels/paging/pc_policy.h",
                    "paging_cancel_frees_slot": 1,
                },
            })
            k15_cards.run_cards(
                m, KL, Layout, GUARD, gen_tokens, pools_of, load_routes, real_token,
                SEED, SMOKE, log, write_metrics
            )
            if (
                m.get("slot_crc_errors", 1) != 0
                or m.get("table_hash_mismatch", 1) != 0
                or m.get("ready_order_violations", 1) != 0
                or m.get("seg_mode_hangs", 1) != 0
                or m.get("seg_mode_layers", 0) < 10000
                or m.get("replay_hit_delta_pts", 99.0) > 1.0
            ):
                rc = 1
        elif _tier(sys.argv) != "V":
            m["error"] = f"unknown tier {_tier(sys.argv)}"
            rc = 1
        elif os.environ.get("MK_SIM") != "1":
            m["error"] = "--tier V needs MK_SIM=1 (tools/sim_run.sh)"
            m["_infra"] = 1
            rc = 1
        else:
            m["host_errors"] = host_steps(m)
            log(f"host steps: errors {m['host_errors']} fuzz {m['host']['host_fuzz']['steps']} steps "
                f"diff {m['host']['differential']} replay {m['host'].get('routes_replay')}")
            write_metrics(m)
            run_sim(m)
    except KeyboardInterrupt:
        m["error"] = "KeyboardInterrupt"
        rc = 1
    except Exception as e:
        m["error"] = f"{type(e).__name__}: {e}"[:800]
        traceback.print_exc()
        if "phases" not in m:
            rc = 1
    finally:
        faulthandler.cancel_dump_traceback_later()
        m["t_total_s"] = round(time.time() - T_START, 1)
        if _tier(sys.argv) == "S":
            m["_notes"] = (
                "1x8 Wormhole cards (4 L + 4 R): C++ host pager (libk15_pager.so, I7 depth-2 CQ window) + "
                "s_ctrl/io_relay/consumer/q02_dram_stream across all 8 chips; route-log replay vs c05 & DES; "
                "segment-mode traced segments (seg_p19, seg_p20) >= 10^4 layers under DESIGN 4.10 schedule + "
                "deliberate violation caught by deadman."
            )
        else:
            m["_notes"] = ("ttsim wh1 (1 chip, slow dispatch): S cores = the 8 chips' S cores (index 0 = the IO chip's "
                           "primary), IO relay, 2 consumers; data + READY via UMD writes (T051), H2D/D2H via L1-loopback "
                           "socket mocks (T011/T023); time advanced by libttsim_clock(n) via ctypes plus host reads; "
                           "cycles are simulated, speed belongs to k15/kperf_decode")
        write_metrics(m)
    sys.exit(rc)


if __name__ == "__main__":
    main()
