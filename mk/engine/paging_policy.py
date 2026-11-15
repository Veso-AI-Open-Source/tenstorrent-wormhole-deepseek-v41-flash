"""mk41 HOST build of the S-core expert-cache policy (stage k14_paging_sim). One C source, two builds:
mk/kernels/paging/pc_policy.h is #included by the S-core kernel (mk/kernels/paging/s_ctrl.cpp) and, through
mk/kernels/paging/pc_host.c, compiled here into a shared library for the host. Users: the k14/k15 runners (the replica
that predicts every REQUEST record and every table byte of the device), c05 (route-log replay at the q01 slot budget),
host unit tests (mk/tests/test_paging_policy.py).

    pol = Policy(nl, ne, k, p, pools=quota_pools(...))   # cold tables (pc_init)
    out = pol.layer(L, picks, preds_next)                 # entries [(kind, layer, expert, slot, gen)], waits, picks
    for s in out["waits"]: pol.commit(s)                  # after each READY
    pol.hash(), pol.hash_full(), pol.check(idle=1), pol.tables()

Pool table: one (base, size) per layer; production = decision dram_arena_mx_slots 4300 split encoder 115 / decoder 100
(quota_4300(); the DESIGN 3.3 proportion 106/92 scaled to 4300 slots). No ttnn import: host-only."""
import ctypes
import hashlib
import os
import re
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(HERE)
SRC_DIR = os.path.join(MK, "kernels", "paging")
POLICY_H = os.path.join(SRC_DIR, "pc_policy.h")
HOST_C = os.path.join(SRC_DIR, "pc_host.c")
CFLAGS = ["-O2", "-std=c11", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror"]

M32 = 0xFFFFFFFF


def _defines(path=POLICY_H):
    """#define PC_NAME value constants of the policy header (single source for Python)."""
    out = {}
    for name, val in re.findall(r"^#define\s+(PC_\w+)\s+\(?([0-9xXa-fA-F]+)u?\)?\s*(?:/\*.*)?$", open(path).read(), re.M):
        out[name] = int(val, 0)
    return out


C = _defines()
NONE = C["PC_NONE"]
MAX_K, MAX_P, MAX_ENT = C["PC_MAX_K"], C["PC_MAX_P"], C["PC_MAX_ENT"]
FREE, LOADING, VALID = C["PC_FREE"], C["PC_LOADING"], C["PC_VALID"]
K_NONE, K_DEMAND, K_PREFETCH = C["PC_K_NONE"], C["PC_K_DEMAND"], C["PC_K_PREFETCH"]
E_DEMAND, E_PREFETCH, E_PROMOTE, E_CANCEL = C["PC_E_DEMAND"], C["PC_E_PREFETCH"], C["PC_E_PROMOTE"], C["PC_E_CANCEL"]
HIT, MISS, PROMOTED = C["PC_HIT"], C["PC_MISS"], C["PC_PROMOTED"]
ERR_NAME = {C["PC_ERR_NO_VICTIM"]: "NO_VICTIM", C["PC_ERR_INVARIANT"]: "INVARIANT", C["PC_ERR_CONFIG"]: "CONFIG",
            C["PC_ERR_ARG"]: "ARG"}
INV_NAME = {v: k[3:] for k, v in C.items() if k.startswith(("PC_INV_", "PC_ARG_", "PC_CFG_"))}


class Out(ctypes.Structure):
    _fields_ = [("n_ent", ctypes.c_uint32), ("ent", ctypes.c_uint32 * (2 * MAX_ENT)), ("n_wait", ctypes.c_uint32),
                ("wait", ctypes.c_uint32 * MAX_K), ("pick_slot", ctypes.c_uint32 * MAX_K),
                ("pick_cls", ctypes.c_uint32 * MAX_K), ("n_hit", ctypes.c_uint32), ("n_miss", ctypes.c_uint32),
                ("n_promote", ctypes.c_uint32), ("n_cancel", ctypes.c_uint32), ("n_prefetch", ctypes.c_uint32)]


def source_sha():
    h = hashlib.sha256()
    for p in (POLICY_H, HOST_C):
        h.update(open(p, "rb").read())
    h.update(" ".join(CFLAGS).encode())
    return h.hexdigest()


_LIB = {}


def lib():
    """Compile (once per process, into a private temp dir) and load the host build."""
    sha = source_sha()
    if sha in _LIB:
        return _LIB[sha]
    d = tempfile.mkdtemp(prefix="mk41pc_")
    so = os.path.join(d, f"libpc_host_{sha[:12]}.so")
    r = subprocess.run(["gcc"] + CFLAGS + ["-I", SRC_DIR, HOST_C, "-o", so], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"pc_host.c build failed:\n{r.stdout}{r.stderr}")
    L = ctypes.CDLL(so)
    u32, u64, vp = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p
    P32, P16 = ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint16)
    for name, res, args in (("pc_h_sizeof_pc", u32, []), ("pc_h_sizeof_out", u32, []),
                            ("pc_h_new", vp, [u32, u32, u32, u32, u32, P32]), ("pc_h_free", None, [vp]),
                            ("pc_h_clone", vp, [vp]), ("pc_h_init", u32, [vp]), ("pc_h_rebind", u32, [vp]),
                            ("pc_h_layer", u32, [vp, u32, P16, P16, u32, ctypes.POINTER(Out)]),
                            ("pc_h_commit", u32, [vp, u32]), ("pc_h_hash", u32, [vp]), ("pc_h_hash_full", u32, [vp]),
                            ("pc_h_check", u32, [vp, u32]), ("pc_h_err", None, [vp, P32]), ("pc_h_rec", P32, [vp]),
                            ("pc_h_pool", P32, [vp]), ("pc_h_dir", P16, [vp]),
                            ("pc_h_token", u32, [vp, P16, P16, u32, P32]), ("pc_h_fuzz", u32, [u64, u32, u32, P32])):
        f = getattr(L, name)
        f.restype = res
        f.argtypes = args
    assert L.pc_h_sizeof_out() == ctypes.sizeof(Out), (L.pc_h_sizeof_out(), ctypes.sizeof(Out))
    L.sha = sha
    L.path = so
    _LIB[sha] = L
    return L


def contiguous_pools(sizes, base=0):
    """[(base, size)] for consecutive pools."""
    out, b = [], base
    for n in sizes:
        out.append((b, n))
        b += n
    return out


def quota_4300(nl=40, enc=115, dec=100):
    """Decision dram_arena_mx_slots = 4300 (q01): encoder layers 0..19 x 115 + decoder 20..39 x 100 = 4300 slots."""
    sizes = [enc if L < nl // 2 else dec for L in range(nl)]
    assert sum(sizes) == 4300 or nl != 40
    return contiguous_pools(sizes)


class Policy:
    """One table set + the policy (host build). Deterministic: same inputs -> same entries and bytes as the device."""

    def __init__(self, nl, ne, k, p, pools, nslot=None, init=True, _handle=None):
        self.L = lib()
        self.nl, self.ne, self.k, self.p = nl, ne, k, p
        self.pools = [(int(b), int(n)) for b, n in pools]
        assert len(self.pools) == nl
        self.nslot = nslot if nslot is not None else max(b + n for b, n in self.pools)
        if _handle is not None:
            self.h = _handle
        else:
            p0 = (ctypes.c_uint32 * nl)(*[(b | (n << 16)) for b, n in self.pools])
            self.h = self.L.pc_h_new(nl, ne, self.nslot, k, p, p0)
            if not self.h:
                raise MemoryError("pc_h_new")
            if init:
                e = self.L.pc_h_init(self.h)
                if e:
                    raise ValueError(f"pc_init: {self.err()}")
        self._out = Out()

    def __del__(self):
        try:
            if getattr(self, "h", None):
                self.L.pc_h_free(self.h)
                self.h = None
        except Exception:
            pass

    def clone(self):
        return Policy(self.nl, self.ne, self.k, self.p, self.pools, self.nslot, _handle=self.L.pc_h_clone(self.h))

    # ---- policy calls
    def layer(self, L, picks, preds=()):
        picks = np.ascontiguousarray(np.asarray(picks, dtype=np.uint16))
        has_preds = len(preds) > 0
        preds = np.ascontiguousarray(np.asarray(list(preds) if has_preds else [0], dtype=np.uint16))
        npred = len(preds) if (L + 1 < self.nl and has_preds) else 0
        o = self._out
        P16 = ctypes.POINTER(ctypes.c_uint16)
        e = self.L.pc_h_layer(self.h, L, picks.ctypes.data_as(P16), preds.ctypes.data_as(P16), npred, ctypes.byref(o))
        if e:
            raise PolicyError(self.err())
        ent = []
        for i in range(o.n_ent):
            e0, e1 = o.ent[2 * i], o.ent[2 * i + 1]
            ent.append((e0 & 0xFF, (e0 >> 8) & 0xFF, e0 >> 16, e1 & 0xFFFF, e1 >> 16))
        return {"entries": ent, "ent_words": [o.ent[i] for i in range(2 * o.n_ent)],
                "waits": [o.wait[i] for i in range(o.n_wait)],
                "pick_slot": [o.pick_slot[j] for j in range(self.k)], "pick_cls": [o.pick_cls[j] for j in range(self.k)],
                "n_hit": o.n_hit, "n_miss": o.n_miss, "n_promote": o.n_promote, "n_cancel": o.n_cancel,
                "n_prefetch": o.n_prefetch}

    def commit(self, s):
        e = self.L.pc_h_commit(self.h, s)
        if e:
            raise PolicyError(self.err())

    def token(self, picks, preds):
        """Whole token (all layers, every wait committed). picks [nl][k]; preds [nl][p] (row L = predictions OF
        layer L, row 0 unused). Returns (hits, misses, promotes, cancels, prefetches, entries)."""
        P16 = ctypes.POINTER(ctypes.c_uint16)
        pk = np.ascontiguousarray(np.asarray(picks, dtype=np.uint16).reshape(-1))
        pr = np.ascontiguousarray(np.asarray(preds, dtype=np.uint16).reshape(-1)) if self.p else np.zeros(1, np.uint16)
        st = (ctypes.c_uint32 * 6)()
        e = self.L.pc_h_token(self.h, pk.ctypes.data_as(P16), pr.ctypes.data_as(P16), self.p, st)
        if e:
            raise PolicyError(self.err())
        return list(st)

    def hash(self):
        return self.L.pc_h_hash(self.h)

    def hash_full(self):
        return self.L.pc_h_hash_full(self.h)

    def check(self, idle=1):
        e = self.L.pc_h_check(self.h, idle)
        return 0 if not e else self.err()

    def rebind(self):
        e = self.L.pc_h_rebind(self.h)
        if e:
            raise PolicyError(self.err())

    def err(self):
        o = (ctypes.c_uint32 * 6)()
        self.L.pc_h_err(self.h, o)
        return {"code": o[0], "name": ERR_NAME.get(o[0], str(o[0])), "a": o[1], "a_name": INV_NAME.get(o[1], ""),
                "b": o[2], "pfq_n": o[3], "pfq_layer": o[4], "n_ops": o[5]}

    # ---- tables (copies; little-endian, the device's byte layout)
    def tables(self):
        rec = np.ctypeslib.as_array(self.L.pc_h_rec(self.h), shape=(self.nslot * 3,)).copy().reshape(self.nslot, 3)
        pool = np.ctypeslib.as_array(self.L.pc_h_pool(self.h), shape=(self.nl * 2,)).copy().reshape(self.nl, 2)
        dr = np.ctypeslib.as_array(self.L.pc_h_dir(self.h), shape=(self.nl * self.ne,)).copy()
        return rec, pool, dr

    def views(self):
        """ZERO-COPY numpy views (rec [nslot,3], pool [nl,2], dir [nl*ne]) valid while this handle lives."""
        v = getattr(self, "_views", None)
        if v is None:
            v = (np.ctypeslib.as_array(self.L.pc_h_rec(self.h), shape=(self.nslot, 3)),
                 np.ctypeslib.as_array(self.L.pc_h_pool(self.h), shape=(self.nl, 2)),
                 np.ctypeslib.as_array(self.L.pc_h_dir(self.h), shape=(self.nl * self.ne,)))
            self._views = v
        return v

    def set_tables(self, rec, pool, dr):
        np.ctypeslib.as_array(self.L.pc_h_rec(self.h), shape=(self.nslot * 3,))[:] = np.asarray(rec, np.uint32).reshape(-1)
        np.ctypeslib.as_array(self.L.pc_h_pool(self.h), shape=(self.nl * 2,))[:] = np.asarray(pool, np.uint32).reshape(-1)
        np.ctypeslib.as_array(self.L.pc_h_dir(self.h), shape=(self.nl * self.ne,))[:] = np.asarray(dr, np.uint16).reshape(-1)
        self.rebind()

    def lru_order(self, L):
        """Pool L's slots from MRU head to LRU tail."""
        rec, pool, _ = self.tables()
        out, s = [], int(pool[L, 1]) & 0xFFFF
        while s != NONE and len(out) <= self.pools[L][1]:
            out.append(s)
            s = int(rec[s, 2]) >> 16
        return out

    def stats(self):
        rec, _, _ = self.tables()
        st = rec[:, 0] & 3
        return {"free": int((st == FREE).sum()), "loading": int((st == LOADING).sum()), "valid": int((st == VALID).sum())}


class PolicyError(RuntimeError):
    def __init__(self, err):
        super().__init__(f"policy error {err['name']} ({err['a_name'] or err['a']}, {err['b']})")
        self.info = err


def fuzz(seed, n_cfg, tokens_per_cfg):
    """The C fuzz (pc_h_fuzz): random configs/routes, pc_check after every step, corruption self-test."""
    st = (ctypes.c_uint32 * 16)()
    lib().pc_h_fuzz(seed, n_cfg, tokens_per_cfg, st)
    names = ("configs tokens steps entries hits misses promotes cancels prefetches checks violations corrupt_tried "
             "corrupt_caught first_violation first_detail no_victim").split()
    return dict(zip(names, list(st)))


# ------------------------------------------------------------------------------------------------- naive reference
class NaiveRef:
    """INDEPENDENT reimplementation of the policy rules (recency stamps instead of linked lists; Python dicts): the
    differential reference for the C source (mk/tests/test_paging_policy.py, k14 runner). LRU order = ascending stamp
    (smallest = tail); touch = new max stamp, insert at tail = new min stamp; init: slot base has the smallest stamp."""

    def __init__(self, nl, ne, k, p, pools):
        self.nl, self.ne, self.k, self.p, self.pools = nl, ne, k, p, [tuple(x) for x in pools]
        self.state, self.kind, self.layer_of, self.expert_of, self.gen, self.stamp = {}, {}, {}, {}, {}, {}
        self.dir = {}
        self.hi, self.lo = 0, 0
        for L, (b, n) in enumerate(self.pools):
            for i, s in enumerate(range(b, b + n)):
                self.state[s], self.kind[s], self.layer_of[s], self.expert_of[s], self.gen[s] = FREE, K_NONE, L, 0, 0
                self.stamp[s] = i
            self.hi = max(self.hi, n)
        self.pfq, self.pfq_layer = [], None

    def _touch(self, s):
        self.hi += 1
        self.stamp[s] = self.hi

    def _tail(self, s):
        self.lo -= 1
        self.stamp[s] = self.lo

    def _victim(self, L, pins):
        b, n = self.pools[L]
        for s in sorted(range(b, b + n), key=lambda x: self.stamp[x]):
            if self.state[s] != LOADING and s not in pins:
                return s
        raise RuntimeError("no victim")

    def _assign(self, v, L, e, kind):
        if self.state[v] == VALID:
            del self.dir[(L, self.expert_of[v])]
        g = (self.gen[v] + 1) & 0xFFFF or 1
        self.state[v], self.kind[v], self.layer_of[v], self.expert_of[v], self.gen[v] = LOADING, kind, L, e, g
        self.dir[(L, e)] = v
        return g

    def layer(self, L, picks, preds):
        ent, waits, pick_slot, pick_cls = [], [], [], []
        if self.pfq:
            assert self.pfq_layer == L
            for s in self.pfq:
                e = self.expert_of[s]
                if e in picks:
                    ent.append((E_PROMOTE, L, e, s, self.gen[s]))
                    self.kind[s] = K_DEMAND
                    waits.append(s)
                else:
                    ent.append((E_CANCEL, L, e, s, self.gen[s]))
                    del self.dir[(L, e)]
                    self.state[s], self.kind[s] = FREE, K_NONE
                    self._tail(s)
            self.pfq = []
        pins = {self.dir[(L, e)] for e in picks if (L, e) in self.dir and self.state[self.dir[(L, e)]] == VALID}
        for e in picks:
            s = self.dir.get((L, e))
            if s is not None:
                pick_cls.append(HIT if self.state[s] == VALID else PROMOTED)
            else:
                s = self._victim(L, pins)
                g = self._assign(s, L, e, K_DEMAND)
                ent.append((E_DEMAND, L, e, s, g))
                waits.append(s)
                pick_cls.append(MISS)
            pick_slot.append(s)
        for s in pick_slot:
            self._touch(s)
        if L + 1 < self.nl:
            for e in preds:
                if (L + 1, e) in self.dir:
                    continue
                s = self._victim(L + 1, set())
                g = self._assign(s, L + 1, e, K_PREFETCH)
                self._tail(s)
                ent.append((E_PREFETCH, L + 1, e, s, g))
                self.pfq.append(s)
                self.pfq_layer = L + 1
        for s in waits:
            self.state[s], self.kind[s] = VALID, K_NONE
        return {"entries": ent, "waits": waits, "pick_slot": pick_slot, "pick_cls": pick_cls}

    def lru_order(self, L):
        b, n = self.pools[L]
        return sorted(range(b, b + n), key=lambda x: -self.stamp[x])

    def records(self):
        """{slot: (state, kind, layer, expert, gen)} for pooled slots."""
        return {s: (self.state[s], self.kind[s], self.layer_of[s], self.expert_of[s], self.gen[s]) for s in self.state}


def decode_records(rec):
    """Device/host table rows -> {slot: (state, kind, layer, expert, gen)}."""
    out = {}
    for s in range(rec.shape[0]):
        w0, w1 = int(rec[s, 0]), int(rec[s, 1])
        out[s] = (w0 & 3, (w0 >> 2) & 3, (w0 >> 8) & 0xFF, w0 >> 16, w1 & 0xFFFF)
    return out
