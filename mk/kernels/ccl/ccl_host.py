"""mk41 k06 CCL host side: protocol mirror, generators, goldens, program builders, expected-L1 model.

* Protocol constants are PARSED from ccl_proto.hpp (single source of truth), the c04 core cells from mk41_plan.h.
* Generators / FNV mirror ccl_dm.hpp bit for bit (selftest() cross-checks them against a host g++ build of the header).
* Golden of the all-reduce: whemu.sfpu (SFPMAD bit model, R026) chained in chip order 0..7 -- loaded from the COMMITTED
  mk/tests/whemu.py (T093/T114; only the hand-ported sfpu.mad path is used, which reads no data file).
* Program builders (ttnn passed in): PREP (poison + counter bases) and TEST (C + H0/H1 + SUM TRISCs + G) per chip.
* Model: the expected content of every L1 word of every CCL core after each launch (poison everywhere untouched), with
  a mask for words that are timing-dependent (cycle stamps, spin counts, fabric packet headers). Checked bit for bit:
  full blocks on the L (PCIe) chips, the control / record / result windows on the R chips (T085: R-chip host IO is
  ~4.6 KB/s in ttsim x8; their landings are verified by the in-kernel FNV hashes instead).
"""
import hashlib
import importlib.util
import os
import re
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(MK)
PROTO_H = os.path.join(HERE, "ccl_proto.hpp")
DM_H = os.path.join(HERE, "ccl_dm.hpp")
PLAN_H = os.path.join(MK, "engine", "plan", "mk41_plan.h")
U2D_H = os.path.join(MK, "kernels", "dmk", "u2d_fp32.hpp")
K_C = os.path.join(HERE, "ccl_c.cpp")
K_P = os.path.join(HERE, "ccl_p.cpp")
K_SUM = os.path.join(HERE, "ccl_sum.cpp")
K_PREP = os.path.join(HERE, "ccl_prep.cpp")
SRC_FILES = [K_C, K_P, K_SUM, K_PREP, DM_H, PROTO_H, U2D_H, PLAN_H]
M32 = 0xFFFFFFFF

_CONST_RE = re.compile(r"\b([A-Z][A-Z0-9_]*)\s*=\s*(0x[0-9A-Fa-f]+|\d+)u?\b")


def _parse(path, start=None, end=None):
    out, on = {}, start is None
    for line in open(path):
        if start and start in line:
            on = True
            continue
        if end and on and end in line:
            break
        if on and "constexpr uint32_t" in line:
            for name, val in _CONST_RE.findall(line.split("//")[0]):
                out[name] = int(val, 0)
    return out


class _NS(dict):
    __getattr__ = dict.__getitem__


P = _NS(_parse(PROTO_H))
CELL = _NS(_parse(PLAN_H, "namespace cell {", "}  // namespace cell"))
CELLS = {"C": (CELL.C_X, CELL.C_Y), "H0": (CELL.R0_X, CELL.R0_Y), "H1": (CELL.R1_X, CELL.R1_Y),
         "G": (CELL.S_X, CELL.S_Y)}
ORDER = ["C", "H0", "H1", "G"]
PROD = ["H0", "H1", "G"]                       # producer class p = index (C's RING / WR / RD / STAGE order)
ROLE = {"C": P.ROLE_C, "H0": P.ROLE_H, "H1": P.ROLE_H, "G": P.ROLE_G}
STAGE_OFF = {"H0": P.OFF_STAGE_H0, "H1": P.OFF_STAGE_H1, "G": P.OFF_STAGE_G}
STAGE_SLOT = {"H0": P.STAGE_H, "H1": P.STAGE_H, "G": P.STAGE_G}
SLOT = {"H0": P.SLOT_H, "H1": P.SLOT_H, "G": P.SLOT_G}
BLK_W = P.BLK_BYTES // 4
G_SIZES = [16, 480, 1280, 3072, 4800]           # DESIGN 4.6: argmax / router / embed / top-512 merge / multi-chunk
assert P.STAGE_G >= max(G_SIZES) and P.SLOT_G >= max(G_SIZES) and all(s % 16 == 0 for s in G_SIZES)
assert P.OFF_STAGE_G + 2 * P.STAGE_G == P.C_END and P.OFF_LAND + 2 * 8 * P.SLOT_G == P.G_END
assert P.OFF_LAND + 2 * 8 * P.SLOT_H == P.OFF_OUT and P.H_END <= P.BLK_BYTES


def src_sha():
    h = hashlib.sha256()
    for f in SRC_FILES:
        h.update(open(f, "rb").read())
    return h.hexdigest()[:12]


def file_shas():
    return {os.path.relpath(f, ROOT): hashlib.sha256(open(f, "rb").read()).hexdigest()[:12] for f in SRC_FILES}


# ============================================================================================= generators (mirror)
def seed_of(region, k, src, p):
    s = (P.SEED_GOLD ^ ((region << 28) & M32) ^ ((k << 12) & M32) ^ ((src << 4) & M32) ^ p) & M32
    return s or 1


def xs_words(seeds, nwords):
    """xorshift32 streams: seeds (S,) -> (S, nwords) uint32 (word i = state after i+1 steps)."""
    x = np.array(seeds, dtype=np.uint32).reshape(-1).copy()
    out = np.empty((x.size, nwords), np.uint32)
    s13, s17, s5 = np.uint32(13), np.uint32(17), np.uint32(5)
    for i in range(nwords):
        x ^= x << s13
        x ^= x >> s17
        x ^= x << s5
        out[:, i] = x
    return out


def f32_word(x):
    x = np.asarray(x, np.uint32)
    sel = (x >> np.uint32(26)) & np.uint32(63)
    normal = (x & np.uint32(0x807FFFFF)) | ((np.uint32(112) + ((x >> np.uint32(21)) & np.uint32(31))) << np.uint32(23))
    return np.where(sel == 0, x & np.uint32(0x807FFFFF),
                    np.where(sel == 1, x & np.uint32(0x80000000), normal)).astype(np.uint32)


def h_seed_sign(k, src, p, kind):
    if kind == P.KIND_CANCEL and src >= 4:
        return seed_of(P.RG_H, k, src - 4, p), 0x80000000
    return seed_of(P.RG_H, k, src, p), 0


def gen_h_many(keys):
    """keys: list of (k, src, p, kind) -> (len, 1024) uint32 fp32 partial tiles."""
    ss = [h_seed_sign(*key) for key in keys]
    w = f32_word(xs_words([s for s, _ in ss], P.SLOT_H // 4))
    return w ^ np.array([g for _, g in ss], np.uint32)[:, None]


def gen_g(k, src, p, nbytes):
    return xs_words([seed_of(P.RG_G, k, src, p)], nbytes // 4)[0]


def fnv_rows(words2d):
    w = np.asarray(words2d, np.uint32)
    if w.ndim == 1:
        w = w[None, :]
    h = np.full(w.shape[0], P.FNV_BASIS, np.uint32)
    prime = np.uint32(P.FNV_PRIME)
    for i in range(w.shape[1]):
        h ^= w[:, i]
        h *= prime
    return h


# ============================================================================================= golden
_W = {"mod": None, "info": None}


def whemu():
    """mk/tests/whemu.py AS COMMITTED at HEAD (T093), loaded into a temp module; falls back to the working tree (recorded)."""
    if _W["mod"] is not None:
        return _W["mod"], _W["info"]
    info = {}
    src = subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "show", "HEAD:mk/tests/whemu.py"],
                         capture_output=True, timeout=60)
    if src.returncode == 0:
        tdir = tempfile.mkdtemp(prefix="k06_whemu_")
        path = os.path.join(tdir, "whemu_committed.py")
        open(path, "wb").write(src.stdout)
        info["source"] = "git HEAD"
        info["rev"] = subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                                     capture_output=True, text=True, timeout=60).stdout.strip()
    else:
        path = os.path.join(MK, "tests", "whemu.py")
        info["source"] = "working tree (git show failed)"
        info["git_error"] = src.stderr.decode()[:200]
    info["sha"] = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location("whemu_k06", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _W["mod"], _W["info"] = mod, info
    return mod, info


def sfpu_sum(slots_bits):
    """Fixed chip-order SFPU fp32 sum of (8, n) uint32 bit patterns -> (n,) uint32: Dst0 = s0; Dst0 = Dst0 + s_i."""
    W, _ = whemu()
    acc = np.asarray(slots_bits[0], np.uint32)
    one = np.full(acc.shape, 0x3F800000, np.uint32)
    for i in range(1, slots_bits.shape[0]):
        acc = W.sfpu.mad_bits(one, np.asarray(slots_bits[i], np.uint32), acc)
    return acc.astype(np.uint32)


def ieee_ftz_sum(slots_bits):
    """Report-only cross-check: sequential IEEE fp32 RNE adds with FTZ inputs/outputs and +0 for zero results."""
    def ftz(u):
        u = np.asarray(u, np.uint32).copy()
        den = (u & 0x7F800000) == 0
        u[den] = 0
        return u
    acc = ftz(slots_bits[0]).view(np.float32)
    for i in range(1, slots_bits.shape[0]):
        acc = (acc + ftz(slots_bits[i]).view(np.float32)).astype(np.float32)
        acc = ftz(acc.view(np.uint32)).view(np.float32)
    return acc.view(np.uint32)


# ============================================================================================= launch bookkeeping
class Bases:
    """Free-running counter values (identical on every chip). PREP writes them; each launch advances them."""

    def __init__(self, go, done, ldone, cmd, cnt):
        self.go, self.done, self.ldone = go & M32, done & M32, ldone & M32
        self.cmd = [c & M32 for c in cmd]            # per producer p: WR = RD (C) = CREDIT (producer)
        self.cnt = [[a & M32, b & M32] for a, b in cnt]   # per producer p: CNT0, CNT1

    def copy(self):
        return Bases(self.go, self.done, self.ldone, list(self.cmd), [list(c) for c in self.cnt])

    def as_dict(self):
        return {"go": self.go, "done": self.done, "ldone": self.ldone, "cmd": list(self.cmd),
                "cnt": [list(c) for c in self.cnt]}


def prep_sets(name, b):
    """(offset, value) pairs ccl_prep.cpp writes after the poison + header zeroing."""
    s = [(P.OFF_GO, b.go)]
    if name == "C":
        s += [(P.OFF_DONE, b.done), (P.OFF_LDONE, b.ldone)]
        for p in range(P.N_PROD):
            s += [(P.OFF_WR + 16 * p, b.cmd[p]), (P.OFF_RD + 16 * p, b.cmd[p])]
    else:
        p = PROD.index(name)
        s += [(P.OFF_CREDIT, b.cmd[p]), (P.OFF_CNT0, b.cnt[p][0]), (P.OFF_CNT1, b.cnt[p][1])]
    assert len(s) <= P.PREP_NSET
    return s


class Launch:
    """One TEST launch: n iterations from global iteration iter0, fixed per-producer kinds, optional fault injection."""

    def __init__(self, n, iter0, bases, n_chips, loopback, kinds=(P.KIND_RANDOM, P.KIND_CANCEL), drop=None,
                 chunk=P.CHUNK_MAX, sizes=G_SIZES):
        assert 1 <= n <= P.NITER_MAX and n % 2 == 0, "even n: the CB pointers restart at parity 0 every launch"
        self.n, self.iter0, self.b, self.n_chips, self.loopback = n, iter0, bases.copy(), n_chips, loopback
        self.kinds, self.drop, self.chunk, self.sizes = list(kinds), drop, chunk, list(sizes)   # drop = (chip, p, i)
        self.go_target = (self.b.go + 1) & M32
        self.done_target = (self.b.done + n_chips) & M32
        self.ldone_target = (self.b.ldone + P.N_PROD) & M32

    def size(self, name, i):
        return P.SLOT_H if name != "G" else self.sizes[(self.iter0 + i) % len(self.sizes)]

    def nch(self, name, i):
        return (self.size(name, i) + self.chunk - 1) // self.chunk

    def dropped(self, c, p, i):
        return self.drop is not None and self.drop == (c, p, i)

    def drop_global(self, c, p):
        if self.drop is not None and self.drop[0] == c and self.drop[1] == p:
            return self.iter0 + self.drop[2]
        return P.NONE

    def targets(self, name):
        """per iteration i: the counter target of its parity (u32)."""
        p = PROD.index(name)
        t, out = list(self.b.cnt[p]), []
        for i in range(self.n):
            par = i & 1
            t[par] = (t[par] + P.N_REMOTE * self.nch(name, i)) & M32
            out.append(t[par])
        return out

    def after(self, iters_done=None):
        """bases for the next launch (all iterations complete on every chip unless iters_done is given)."""
        nb = self.b.copy()
        nb.go, nb.done, nb.ldone = self.go_target, self.done_target, self.ldone_target
        for p, name in enumerate(PROD):
            n = self.n if iters_done is None else iters_done[p]
            for i in range(n):
                nb.cnt[p][i & 1] = (nb.cnt[p][i & 1] + P.N_REMOTE * self.nch(name, i)) & M32
            posts = sum(1 for i in range(n) if not self.dropped(0, p, i))   # bookkeeping only for complete launches
            nb.cmd[p] = (nb.cmd[p] + posts * (P.N_REMOTE if self.loopback else 1)) & M32
        return nb


# ============================================================================================= program builders (ttnn)
def _crs(ttnn, names):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*CELLS[n]), ttnn.CoreCoord(*CELLS[n])) for n in names])


def alloc_block(ttnn, mesh):
    rows = P.BLK_BYTES // 1024
    crs = _crs(ttnn, ORDER)
    mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                            ttnn.ShardSpec(crs, [rows, 256], ttnn.ShardOrientation.ROW_MAJOR))
    blk = ttnn.allocate_tensor_on_device(ttnn.Shape([rows * len(ORDER), 256]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mem)
    base = int(blk.buffer_address())
    assert base % 64 == 0, f"CCL block base {base:#x} not 64-B aligned"
    return blk, base


def virt_xy(mesh):
    out = {}
    for n in ORDER:
        v = mesh.worker_core_from_logical_core(__import__("ttnn").CoreCoord(*CELLS[n]))
        out[n] = (int(v.x), int(v.y))
    return out


def xy16(v):
    return (v[0] & 0xFF) | ((v[1] & 0xFF) << 8)


def prep_program(ttnn, base, bases):
    rt = ttnn.RuntimeArgs()
    for n in ORDER:
        sets = prep_sets(n, bases)
        args = [base, P.BLK_BYTES, len(sets)]
        for off, val in sets:
            args += [off, val]
        args += [0] * (P.PREP_RT_COUNT - len(args))
        rt[CELLS[n][0]][CELLS[n][1]] = args
    k = ttnn.KernelDescriptor(kernel_source=K_PREP, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                              core_ranges=_crs(ttnn, ORDER), compile_time_args=[], defines=[("CCL_SRC_SHA", src_sha())],
                              runtime_args=rt, config=ttnn.DataMovementConfigDescriptor())
    return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])


def test_program(ttnn, blk, base, vxy, c, K, L, deadman, flavour="sim", fabric=None):
    """fabric = (east_args, west_args, semaphores) or None (loopback)."""
    loop = fabric is None
    sha = src_sha()
    dm = ttnn.DataMovementConfigDescriptor()
    common = [("CCL_MODE", "1" if loop else "0"), ("CCL_SRC_SHA", sha)]
    # ---- C
    ca = [0] * P.C_RT_FABRIC
    ca[P.CA_BASE], ca[P.CA_ME], ca[P.CA_K] = base, c, K
    ca[P.CA_GO], ca[P.CA_DONE], ca[P.CA_LDONE] = L.go_target, L.done_target, L.ldone_target
    ca[P.CA_NPROD] = P.N_PROD
    for p, n in enumerate(PROD):
        ca[P.CA_PXY0 + p] = xy16(vxy[n])
    ca[P.CA_DEAD_LO], ca[P.CA_DEAD_HI] = deadman & M32, deadman >> 32
    ca[P.CA_CHUNK], ca[P.CA_MYXY] = L.chunk, xy16(vxy["C"])
    if not loop:
        ca += [1] + list(fabric[0]) + [1] + list(fabric[1])
    rt_c = ttnn.RuntimeArgs()
    rt_c[CELLS["C"][0]][CELLS["C"][1]] = ca
    kern = [ttnn.KernelDescriptor(kernel_source=K_C, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=_crs(ttnn, ["C"]), compile_time_args=[1 if loop else 0], defines=common,
                                  runtime_args=rt_c, config=dm)]

    # ---- producers
    def pargs(name):
        p = PROD.index(name)
        a = [0] * P.P_RT_COUNT
        a[P.PA_BASE], a[P.PA_ME], a[P.PA_P] = base, c, p
        a[P.PA_CXY], a[P.PA_MYXY] = xy16(vxy["C"]), xy16(vxy[name])
        a[P.PA_NITER], a[P.PA_ITER0], a[P.PA_GO] = getattr(L, "n_of", {}).get(name, L.n), L.iter0, L.go_target
        a[P.PA_WR], a[P.PA_CNT0], a[P.PA_CNT1] = L.b.cmd[p], L.b.cnt[p][0], L.b.cnt[p][1]
        a[P.PA_DEAD_LO], a[P.PA_DEAD_HI] = deadman & M32, deadman >> 32
        a[P.PA_DROP] = L.drop_global(c, p)
        a[P.PA_KIND] = L.kinds[p] if p < 2 else 0
        a[P.PA_CHUNK], a[P.PA_NSIZES] = L.chunk, len(L.sizes)
        for j, s in enumerate(L.sizes[:5]):
            a[P.PA_SIZE0 + j] = s
        a[P.PA_SLOT], a[P.PA_STAGE], a[P.PA_STAGE_SLOT] = SLOT[name], STAGE_OFF[name], STAGE_SLOT[name]
        return a

    for role, names in (("0", ["H0", "H1"]), ("1", ["G"])):
        rt = ttnn.RuntimeArgs()
        for n in names:
            rt[CELLS[n][0]][CELLS[n][1]] = pargs(n)
        kern.append(ttnn.KernelDescriptor(kernel_source=K_P, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                          core_ranges=_crs(ttnn, names), compile_time_args=[int(role), 1 if loop else 0],
                                          defines=common + [("CCL_ROLE", role)], runtime_args=rt, config=dm))
    # ---- TRISC sum on the hubs
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
                                      fp32_dest_acc_en=True, dst_full_sync_en=False)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[P.CB_LAND] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    kern.append(ttnn.KernelDescriptor(kernel_source=K_SUM, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                      core_ranges=_crs(ttnn, ["H0", "H1"]), compile_time_args=[],
                                      defines=[("MK_U2D", "2" if flavour == "sim" else "0"), ("CCL_SRC_SHA", sha)],
                                      runtime_args=ttnn.RuntimeArgs(), config=cc))
    hubs = _crs(ttnn, ["H0", "H1"])
    cbs = []
    for cb, off, npages, page, dt, tile in ((P.CB_LAND, P.OFF_LAND, 16, P.SLOT_H, ttnn.float32, (32, 32)),
                                            (P.CB_CTRL, P.OFF_CTRL, P.CTRL_PAGES, P.CTRL_PAGE, ttnn.uint32, (1, 32)),
                                            (P.CB_OUT, P.OFF_OUT, P.OUT_PAGES, P.SLOT_H, ttnn.float32, (32, 32))):
        d = ttnn.cb_descriptor_from_sharded_tensor(cb, blk, address_offset=off, total_size=npages * page,
                                                   core_ranges=hubs)
        d.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=cb, data_format=dt, page_size=page,
                                                        tile=ttnn.TileDescriptor(*tile))]
        cbs.append(d)
    return ttnn.ProgramDescriptor(kernels=kern, semaphores=list(fabric[2]) if fabric else [], cbs=cbs)


# ============================================================================================= expected-L1 model
def poison_image():
    return (np.uint32(P.POISON) ^ np.arange(BLK_W, dtype=np.uint32)).astype(np.uint32)


class CoreModel:
    def __init__(self, name):
        self.name = name
        self.exp = poison_image()
        self.mask = np.ones(BLK_W, bool)
        self.prep(None)

    def prep(self, bases):
        self.exp = poison_image()
        self.mask[:] = True
        self.exp[:P.HDR_ZERO_BYTES // 4] = 0
        if bases is not None:
            for off, val in prep_sets(self.name, bases):
                self.exp[off // 4] = val

    def put(self, off, words):
        w = np.asarray(words, np.uint32).reshape(-1)
        self.exp[off // 4: off // 4 + w.size] = w
        self.mask[off // 4: off // 4 + w.size] = True

    def word(self, off, val, known=True):
        self.exp[off // 4] = np.uint32(val & M32)
        self.mask[off // 4] = known

    def unknown(self, off, nbytes):
        self.mask[off // 4: off // 4 + nbytes // 4] = False


class ChipModel:
    def __init__(self):
        self.cores = {n: CoreModel(n) for n in ORDER}

    def prep(self, bases):
        for m in self.cores.values():
            m.prep(bases)


def landing_payloads(L, name, i, c_of_core=None):
    """(8, words) payload words of iteration i for producer `name` (source chips 0..7)."""
    p = PROD.index(name)
    k = L.iter0 + i
    if name == "G":
        nb = L.size(name, i)
        return np.stack([gen_g(k, s, p, nb) for s in range(P.N_CHIPS)])
    return gen_h_many([(k, s, p, L.kinds[p]) for s in range(P.N_CHIPS)])


class Expect:
    """All deterministic expectations of one launch (shared by every chip; per-chip deltas in apply())."""

    def __init__(self, L):
        self.L = L
        self.pay = {}      # (name, i) -> (8, words)
        self.res = {}      # (name, i) -> (1024,) result bits (hubs)
        self.hash = {}     # (name, i) -> (8,) slot hashes
        self.rhash = {}    # (name, i) -> result hash
        self.tgt = {n: L.targets(n) for n in PROD}
        for name in PROD:
            for i in range(L.n):
                pw = landing_payloads(L, name, i)
                self.pay[(name, i)] = pw
                self.hash[(name, i)] = fnv_rows(pw)
                if name != "G":
                    r = sfpu_sum(pw)
                    self.res[(name, i)] = r
                    self.rhash[(name, i)] = int(fnv_rows(r)[0])

    def commands(self, c, name):
        """per command posted by producer `name` on chip c: (w, i, vsrc, size, par)."""
        L, p = self.L, PROD.index(name)
        out, w = [], L.b.cmd[p]
        for i in range(L.n):
            if L.dropped(c, p, i):
                continue
            srcs = [v for v in range(L.n_chips if not L.loopback else P.N_CHIPS) if v != c] if L.loopback else [c]
            for v in srcs:
                out.append((w, i, v, L.size(name, i), i & 1))
                w = (w + 1) & M32
        return out


def apply_launch(cm, E, c, K, base, vxy, *, done=None, term=False, rec_status=None):
    """Advance chip c's model by one launch. done: {name: iterations completed} (default: all); term: the launch was
    terminated (TERM words 1, unknown counters for unfinished producers)."""
    L = E.L
    nfull = getattr(L, "n_of", None) or {n: L.n for n in PROD}
    done = done or dict(nfull)
    for name in PROD:
        m, p = cm.cores[name], PROD.index(name)
        nd = done[name]
        complete = nd == nfull[name]
        land0 = P.OFF_LAND
        sb = SLOT[name]
        m.word(P.OFF_GO, L.go_target)
        m.word(P.OFF_TERM, 1 if term else 0)
        cmds = [x for x in E.commands(c, name) if x[1] < nd or (not complete and x[1] == nd)]
        wr_final = (L.b.cmd[p] + len(cmds)) & M32
        m.word(P.OFF_CREDIT, wr_final)
        for par in (0, 1):
            off = P.OFF_CNT0 if par == 0 else P.OFF_CNT1
            its = [i for i in range(nd) if i & 1 == par]
            if complete or not term:
                m.word(off, E.tgt[name][its[-1]] if its else L.b.cnt[p][par])
            else:
                m.word(off, 0, known=False)
        # landing replay (completed iterations); the stuck iteration's parity buffer is unknown
        for i in range(nd):
            par = i & 1
            pw = E.pay[(name, i)]
            for s in range(P.N_CHIPS):
                m.put(land0 + (par * P.N_CHIPS + s) * sb, pw[s])
        if not complete:
            m.unknown(land0 + (nd & 1) * P.N_CHIPS * sb, P.N_CHIPS * sb)
        # scratch (loopback: every virtual payload is generated there in turn; sizes vary, so replay them all)
        if L.loopback:
            for (w, i, v, size, par) in cmds:
                k = L.iter0 + i
                if name == "G":
                    m.put(P.OFF_SCR, gen_g(k, v, p, size))
                else:
                    m.put(P.OFF_SCR, gen_h_many([(k, v, p, L.kinds[p])])[0])
        # command scratch = last command posted
        if cmds:
            w, i, v, size, par = cmds[-1]
            m.put(P.OFF_CMD, ccmd_words(L, name, vxy, base, w, i, v, size, par))
        # rows
        for i in range(min(nfull[name], nd + (0 if complete else 1))):
            r = P.OFF_ROWS + i * P.ROW_WORDS * 4
            stuck = (i == nd)
            fl = 0
            if not L.dropped(c, p, i):
                fl |= P.F_POSTED
            else:
                fl |= P.F_DROPPED
            if not stuck:
                fl |= P.F_WAITED | (P.F_SUMMED if name != "G" else 0)
                m.put(r, E.hash[(name, i)])
                m.word(r + 32, E.rhash[(name, i)] if name != "G" else L.size(name, i))
                m.word(r + 4 * P.W_RELEASE, E.tgt[name][i])
            else:
                fl |= P.F_TERM
                m.word(r + 4 * P.W_RELEASE, 0, known=False)
            m.word(r + 4 * P.W_TARGET, E.tgt[name][i])
            for wi in (P.W_CNT0, P.W_SPINS, P.W_T, P.W_CSPINS):
                m.word(r + 4 * wi, 0, known=False)
            m.word(r + 4 * P.W_FLAGS, fl)
        if name != "G":
            # control CB pages (word 0 of record j at page j % 4): SUM per completed iteration, then STOP
            ops = [P.CTRL_SUM] * nd + [P.CTRL_STOP]
            for j, op in enumerate(ops):
                m.word(P.OFF_CTRL + (j % P.CTRL_PAGES) * P.CTRL_PAGE, op)
            for i in range(nd):
                m.put(P.OFF_OUT + (i % P.OUT_PAGES) * P.SLOT_H, E.res[(name, i)])
                m.put(P.OFF_RES + (i & 1) * P.SLOT_H, E.res[(name, i)])
        # record
        rb = P.OFF_REC
        for wi in range(P.R_STAGE, P.REC_WORDS):
            m.word(rb + 4 * wi, 0)
        m.word(rb + 4 * P.R_MAGIC, P.REC_MAGIC)
        m.word(rb + 4 * P.R_CHIP, c)
        m.word(rb + 4 * P.R_ROLE, ROLE[name])
        m.word(rb + 4 * P.R_MODE, 1 if L.loopback else 0)
        m.word(rb + 4 * P.R_STAGE, P.ST_CLOSED)
        m.word(rb + 4 * P.R_STATUS, P.STATUS_OK if complete else P.STATUS_TERM)
        m.word(rb + 4 * P.R_ITERS, nd)
        if not complete:
            m.word(rb + 4 * P.R_TERM_AT, P.ST_WAIT_LAND)
        m.word(rb + 4 * P.R_WR, wr_final)
        m.word(rb + 4 * P.R_CREDIT, wr_final)
        m.word(rb + 4 * P.R_DONE, P.DONE_MAGIC)
        for wi in (P.R_T0, P.R_T_GO, P.R_T_END, P.R_GO_SPINS, P.R_CREDIT_SPINS, P.R_OUT_SPINS):
            m.word(rb + 4 * wi, 0, known=False)

    # ---- C core
    m = cm.cores["C"]
    m.word(P.OFF_GO, L.go_target)
    m.word(P.OFF_TERM, 1 if term else 0)
    if c == K:
        m.word(P.OFF_DONE, L.done_target)
    if term:
        m.word(P.OFF_LDONE, 0, known=False)
    else:
        m.word(P.OFF_LDONE, L.ldone_target)
    pkts = 0
    ncmd = []
    for p, name in enumerate(PROD):
        nd = done[name]
        complete = nd == nfull[name]
        cmds = [x for x in E.commands(c, name) if x[1] < nd or (not complete and x[1] == nd)]
        ncmd.append(len(cmds))
        for (w, i, v, size, par) in cmds:
            slot = p * P.RING_SLOTS + (w & (P.RING_SLOTS - 1))
            m.put(P.OFF_RING + slot * P.CMD_BYTES, ccmd_words(L, name, vxy, base, w, i, v, size, par))
            st = STAGE_OFF[name] + (w & 1) * STAGE_SLOT[name]
            k = L.iter0 + i
            if name == "G":
                m.put(st, gen_g(k, v, p, size))
            else:
                m.put(st, gen_h_many([(k, v, p, L.kinds[p])])[0])
            nch = (size + L.chunk - 1) // L.chunk
            pkts += nch * (1 if L.loopback else 2)
        wr_final = (L.b.cmd[p] + len(cmds)) & M32
        m.word(P.OFF_WR + 16 * p, wr_final)
        m.word(P.OFF_RD + 16 * p, wr_final)
    if not L.loopback:
        m.unknown(P.OFF_PKT_HDR, 7 * P.PKT_HDR_SLOT)
    rb = P.OFF_REC
    for wi in range(P.R_STAGE, P.REC_WORDS):
        m.word(rb + 4 * wi, 0)
    m.word(rb + 4 * P.R_MAGIC, P.REC_MAGIC)
    m.word(rb + 4 * P.R_CHIP, c)
    m.word(rb + 4 * P.R_ROLE, P.ROLE_C)
    m.word(rb + 4 * P.R_MODE, 1 if L.loopback else 0)
    m.word(rb + 4 * P.R_STAGE, P.ST_CLOSED)
    m.word(rb + 4 * P.R_STATUS, P.STATUS_TERM if term else P.STATUS_OK)
    if term:
        m.word(rb + 4 * P.R_TERM_AT, 0, known=False)   # ST_RUN, or ST_DONE_WAIT on the collector if it was done first
    for p in range(P.N_PROD):
        m.word(rb + 4 * (P.R_CMDS0 + p), ncmd[p])
    m.word(rb + 4 * P.R_PKTS, pkts)
    relay = 0
    if c == K and not L.loopback:
        relay |= 1
    if term:
        relay |= 4 | (2 if (c == K and not L.loopback) else 0)
    m.word(rb + 4 * P.R_RELAY, relay)
    if not L.loopback:
        m.word(rb + 4 * P.R_CONN, 3)
        m.word(rb + 4 * P.R_HDR_B, 48, known=False)
        if c == K:
            m.word(rb + 4 * P.R_DONE_HOPS, 0)
        else:
            eh, wh = (K - c) % P.N_CHIPS, (c - K) % P.N_CHIPS
            m.word(rb + 4 * P.R_DONE_HOPS, eh if eh <= wh else (0x100 | wh))
    m.word(rb + 4 * P.R_DONE, P.DONE_MAGIC)
    for wi in (P.R_T0, P.R_T_GO, P.R_T_END, P.R_GO_SPINS, P.R_LOOPS, P.R_DONE_SPINS):
        m.word(rb + 4 * wi, 0, known=False)


def ccmd_words(L, name, vxy, base, w, i, v, size, par):
    """the 8 u32 words of the mk41::CCmd a producer writes (mk41_plan.h struct CCmd, packed)."""
    p = PROD.index(name)
    re_, rw = (0, 0) if L.loopback else (P.RANGE_E, P.RANGE_W)
    x, y = vxy[name]
    w0 = 1 | (3 << 8) | (re_ << 16) | (rw << 24)
    w1 = (x & 0xFF) | ((y & 0xFF) << 8) | ((v & 0xFFFF) << 16)
    dst = base + P.OFF_LAND + (par * P.N_CHIPS + v) * SLOT[name]
    stage = base + STAGE_OFF[name] + (w & 1) * STAGE_SLOT[name]
    sem = base + (P.OFF_CNT1 if par else P.OFF_CNT0)
    return np.array([w0, w1, dst, stage, size, sem, 1, w], np.uint32)


def compare(model_core, got_words, off=0):
    """words read at byte offset `off` vs the model: (n_compared, n_bad, first problems)."""
    g = np.asarray(got_words, np.uint32)
    lo = off // 4
    e = model_core.exp[lo: lo + g.size]
    mk = model_core.mask[lo: lo + g.size]
    bad = np.nonzero(mk & (g != e))[0]
    probs = [f"{model_core.name}+{(lo + j) * 4:#07x}: got {int(g[j]):#010x} exp {int(e[j]):#010x}" for j in bad[:6]]
    return int(mk.sum()), int(bad.size), probs


def region_name(off):
    """human name of a byte offset (for problem reports)."""
    for nm in ("TERM", "GO", "DONE", "LDONE", "CREDIT"):
        if off == P["OFF_" + nm]:
            return nm
    if P.OFF_REC <= off < P.OFF_REC + 128:
        return f"REC[{(off - P.OFF_REC) // 4}]"
    return f"{off:#x}"


# ============================================================================================= host selftest
def selftest():
    """Cross-check the numpy generator / FNV / f32 mapping against a g++ build of ccl_proto.hpp + an FNV mirror."""
    import shutil
    if not shutil.which("g++"):
        return {"selftest": "skipped (no g++)"}
    tdir = tempfile.mkdtemp(prefix="k06_st_")
    src = os.path.join(tdir, "t.cpp")
    open(src, "w").write(f'''#include <cstdio>
#include "{PROTO_H}"
using namespace ccl;
int main() {{
  for (unsigned k = 0; k < 3; ++k) for (unsigned s = 0; s < 8; ++s) {{
    unsigned x = seed_of(RG_H, k * 37 + 1, s, 1), h = FNV_BASIS, raw = seed_of(RG_G, k, s, 2), hr = FNV_BASIS;
    for (int i = 0; i < 64; ++i) {{ x = xs32(x); h = (h ^ f32_word(x)) * FNV_PRIME; raw = xs32(raw); hr = (hr ^ raw) * FNV_PRIME; }}
    printf("%u %u %u\\n", seed_of(RG_H, k * 37 + 1, s, 1), h, hr);
  }}
  return 0;
}}
''')
    exe = os.path.join(tdir, "t")
    r = subprocess.run(["g++", "-O1", "-std=c++17", src, "-o", exe], capture_output=True, text=True)
    if r.returncode:
        return {"selftest": "compile failed", "err": r.stderr[-400:]}
    lines = subprocess.run([exe], capture_output=True, text=True).stdout.split("\n")
    bad = 0
    j = 0
    for k in range(3):
        for s in range(8):
            sd, h, hr = (int(t) for t in lines[j].split())
            j += 1
            w = f32_word(xs_words([seed_of(P.RG_H, k * 37 + 1, s, 1)], 64))[0]
            rw = xs_words([seed_of(P.RG_G, k, s, 2)], 64)[0]
            bad += int(sd != seed_of(P.RG_H, k * 37 + 1, s, 1)) + int(h != int(fnv_rows(w)[0])) + \
                int(hr != int(fnv_rows(rw)[0]))
    return {"selftest": "ok" if bad == 0 else "MISMATCH", "mismatches": bad, "cases": 24}


# ============================================================================================= tier S (k07_ccl_cards)
CELLS_S = {
    "C": (CELL.C_X, CELL.C_Y),
    "R0": (CELL.R0_X, CELL.R0_Y),
    "R1": (CELL.R1_X, CELL.R1_Y),
    "R2": (CELL.R2_X, CELL.R2_Y),
    "R3": (CELL.R3_X, CELL.R3_Y),
    "R4": (CELL.R4_X, CELL.R4_Y),
    "G": (CELL.S_X, CELL.S_Y),
}
ORDER_S = ["C", "R0", "R1", "R2", "R3", "R4", "G"]
HUBS_S = ["R0", "R1", "R2", "R3", "R4"]
BLK_W_S = P.BLK_BYTES_S // 4


def _crs_s(ttnn, names):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*CELLS_S[n]), ttnn.CoreCoord(*CELLS_S[n])) for n in names])


def alloc_block_s(ttnn, mesh):
    rows = P.BLK_BYTES_S // 1024
    crs = _crs_s(ttnn, ORDER_S)
    mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                            ttnn.ShardSpec(crs, [rows, 256], ttnn.ShardOrientation.ROW_MAJOR))
    blk = ttnn.allocate_tensor_on_device(ttnn.Shape([rows * len(ORDER_S), 256]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mem)
    base = int(blk.buffer_address())
    assert base % 64 == 0, f"CCL tier-S block base {base:#x} not 64-B aligned"
    return blk, base


def virt_xy_s(mesh):
    out = {}
    for n in ORDER_S:
        v = mesh.worker_core_from_logical_core(__import__("ttnn").CoreCoord(*CELLS_S[n]))
        out[n] = (int(v.x), int(v.y))
    return out


def prep_program_s(ttnn, base, prods=None, go0=0, done0=0, ldone0=0, wr0=None, cnt0=None):
    prods = prods or []
    wr0 = wr0 or [0] * len(prods)
    cnt0 = cnt0 or [[0, 0] for _ in prods]
    rt = ttnn.RuntimeArgs()
    for n in ORDER_S:
        if n == "C":
            sets = [(P.OFF_GO, go0), (P.OFF_DONE, done0), (P.OFF_READY, done0), (P.OFF_LDONE, ldone0)]
            for p in range(len(prods)):
                sets += [(P.OFF_WR_S + 16 * p, wr0[p]), (P.OFF_RD_S + 16 * p, wr0[p])]
        elif n in prods:
            p = prods.index(n)
            sets = [(P.OFF_GO, go0), (P.OFF_CREDIT, wr0[p]), (P.OFF_CNT0, cnt0[p][0]), (P.OFF_CNT1, cnt0[p][1])]
        else:
            sets = []
        args = [base, P.BLK_BYTES_S, len(sets)]
        for off, val in sets:
            args += [off, val & M32]
        args += [0] * (P.PREP_RT_COUNT - len(args))
        rt[CELLS_S[n][0]][CELLS_S[n][1]] = args
    k = ttnn.KernelDescriptor(kernel_source=K_PREP, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                              core_ranges=_crs_s(ttnn, ORDER_S), compile_time_args=[],
                              defines=[("CCL_SRC_SHA", src_sha())], runtime_args=rt,
                              config=ttnn.DataMovementConfigDescriptor())
    return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])


def bench_program_s(ttnn, blk_s, base, vxy_s, c, K, spec, deadman, fabric):
    sha = src_sha()
    dm = ttnn.DataMovementConfigDescriptor()
    common = [("CCL_MODE", "0"), ("CCL_TIER_S", "1"), ("CCL_SRC_SHA", sha)]
    prods = spec["prods"]
    ca = [0] * P.C_RT_FABRIC
    ca[P.CA_BASE], ca[P.CA_ME], ca[P.CA_K] = base, c, K
    ca[P.CA_GO], ca[P.CA_DONE], ca[P.CA_LDONE] = spec["go_target"], spec["done_target"], spec["ldone_target"]
    ca[P.CA_NPROD] = len(prods)
    for p, n in enumerate(prods):
        idx = (P.CA_PXY0 + p) if p < 3 else (P.CA_PXY3 + (p - 3))
        ca[idx] = xy16(vxy_s[n])
    ca[P.CA_DEAD_LO], ca[P.CA_DEAD_HI] = deadman & M32, deadman >> 32
    ca[P.CA_CHUNK], ca[P.CA_MYXY] = spec["chunk"], xy16(vxy_s["C"])
    ca += [1] + list(fabric[0]) + [1] + list(fabric[1])
    rt_c = ttnn.RuntimeArgs()
    rt_c[CELLS_S["C"][0]][CELLS_S["C"][1]] = ca
    kern = [ttnn.KernelDescriptor(kernel_source=K_C, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=_crs_s(ttnn, ["C"]), compile_time_args=[0, 1], defines=common,
                                  runtime_args=rt_c, config=dm)]

    def pargs(n):
        p = prods.index(n)
        slot_b = P.SLOT_H if n != "G" else P.SLOT_G_S
        stage_off = P.OFF_STAGE_S + p * P.STAGE_STRIDE_S
        a = [0] * P.P_RT_COUNT
        a[P.PA_BASE], a[P.PA_ME], a[P.PA_P] = base, c, p
        a[P.PA_CXY], a[P.PA_MYXY] = xy16(vxy_s["C"]), xy16(vxy_s[n])
        a[P.PA_NITER], a[P.PA_ITER0], a[P.PA_GO] = spec["niter"], spec["iter0"], spec["go_target"]
        a[P.PA_WR], a[P.PA_CNT0], a[P.PA_CNT1] = spec["wr0"][p], spec["cnt0"][p][0], spec["cnt0"][p][1]
        a[P.PA_DEAD_LO], a[P.PA_DEAD_HI] = deadman & M32, deadman >> 32
        a[P.PA_DROP] = P.NONE
        a[P.PA_KIND] = spec["kinds"][p]
        a[P.PA_CHUNK], a[P.PA_NSIZES] = spec["chunk"], len(spec["sizes"])
        for j, s in enumerate(spec["sizes"][:5]):
            a[P.PA_SIZE0 + j] = s
        a[P.PA_SLOT], a[P.PA_STAGE], a[P.PA_STAGE_SLOT] = slot_b, stage_off, P.STAGE_SLOT_S
        return a

    hubs = [n for n in prods if n != "G"]
    g_list = [n for n in prods if n == "G"]
    for role, names in (("0", hubs), ("1", g_list)):
        if not names:
            continue
        rt = ttnn.RuntimeArgs()
        for n in names:
            rt[CELLS_S[n][0]][CELLS_S[n][1]] = pargs(n)
        kern.append(ttnn.KernelDescriptor(kernel_source=K_P, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                          core_ranges=_crs_s(ttnn, names), compile_time_args=[int(role), 0, 1],
                                          defines=common + [("CCL_ROLE", role)], runtime_args=rt, config=dm))
    cbs = []
    if hubs:
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
                                          fp32_dest_acc_en=True, dst_full_sync_en=False)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[P.CB_LAND] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = modes
        hcrs = _crs_s(ttnn, hubs)
        kern.append(ttnn.KernelDescriptor(kernel_source=K_SUM, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                          core_ranges=hcrs, compile_time_args=[],
                                          defines=[("MK_U2D", "0"), ("CCL_SRC_SHA", sha)],
                                          runtime_args=ttnn.RuntimeArgs(), config=cc))
        for cb, off, npages, page, dt, tile in ((P.CB_LAND, P.OFF_LAND, 16, P.SLOT_H, ttnn.float32, (32, 32)),
                                                (P.CB_CTRL, P.OFF_CTRL, P.CTRL_PAGES, P.CTRL_PAGE, ttnn.uint32, (1, 32)),
                                                (P.CB_OUT, P.OFF_OUT, P.OUT_PAGES, P.SLOT_H, ttnn.float32, (32, 32))):
            d = ttnn.cb_descriptor_from_sharded_tensor(cb, blk_s, address_offset=off, total_size=npages * page,
                                                       core_ranges=hcrs)
            d.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=cb, data_format=dt, page_size=page,
                                                            tile=ttnn.TileDescriptor(*tile))]
            cbs.append(d)
    return ttnn.ProgramDescriptor(kernels=kern, semaphores=list(fabric[2]), cbs=cbs)


if __name__ == "__main__":
    import json
    print(json.dumps(selftest()))
    W, info = whemu()
    pw = gen_h_many([(0, s, 0, 0) for s in range(8)])
    a, b = sfpu_sum(pw), ieee_ftz_sum(pw)
    print(json.dumps({"whemu": info, "sfpu_vs_ieee_ftz_bitident": float((a == b).mean()),
                      "cancel_zero_frac": float((sfpu_sum(gen_h_many([(0, s, 1, 1) for s in range(8)])) == 0).mean())}))
