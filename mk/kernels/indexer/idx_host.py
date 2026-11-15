"""mk41 decode indexer + compressor (stages k12_indexer_sim, k13_indexer_cards): host builder and golden/reference harness.

  * consts()              parses mk/kernels/indexer/idx_common.hpp (single source of truth for CBs, offsets, sync, RT)
  * cells() / c_cell()    the 10 indexer/compressor cores of c04_plan.json (chip coord 1): W0..W7 (0..7), Q (8), S (9), plus C (0,6)
  * make_inputs(case)     loads fixture cases (f1, f5, f03 query + compressor + ik append) or builds synthetic edge cases
  * golden(inp)           bit-exact whemu golden (mk/kernels/indexer/idx_golden.py) of every device output & intermediate
  * IdxRig                1x1 ttnn host rig: sharded L1 arena + DRAM ik/out tensors + 10-core ProgramDescriptor
  * IdxRig8               1x8 FABRIC_1D_RING ttnn host rig: distributed shard scoring + C-core in-kernel AG + S-core merge
"""
import hashlib
import json
import os
import re
import struct
import time

import numpy as np

import idx_golden as G

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
HDR = os.path.join(HERE, "idx_common.hpp")
KERNEL = os.path.join(HERE, "idx_kernel.cpp")
KERNEL_C = os.path.join(HERE, "idx_c_ag.cpp")
PLAN = os.path.join(MK, "engine", "plan", "c04_plan.json")
DATA = os.path.join(HERE, "data")


def consts(path=HDR):
    out = {}
    src = re.sub(r"//[^\n]*", "", open(path).read())
    for m in re.finditer(r"constexpr uint32_t ([A-Za-z_][A-Za-z_0-9]* = [^;]+);", src):
        for part in m.group(1).split(","):
            name, val = (s.strip() for s in part.split("="))
            val = re.sub(r"\b(0x[0-9A-Fa-f]+|\d+)[uU]\b", r"\1", val)
            out[name] = int(eval(val, {"__builtins__": {}}, dict(out)))
    return out


C = consts()
N_W, CORE_Q, CORE_S, N = C["N_W"], C["CORE_Q"], C["CORE_S"], C["N_CORES"]
D_IDX, DT_IDX, H_IDX = C["D_IDX"], C["DT_IDX"], C["H_IDX"]
POISON32 = 0x7FC07FC0
ARENA_BYTES = (C["ARENA_BYTES"] + 1023) // 1024 * 1024

U2D = ("CMP_IN",)
CBS = {
    "KVR": ("bf16", 32, 32),
    "K": ("bf16", 32, 32),
    "QEXP": ("bf16", 32, 32),
    "W": ("bf16", 32, 32),
    "S": ("fp32", 32, 32),
    "HEAD": ("fp32", 32, 32),
    "PROD": ("fp32", 32, 32),
    "SCORE": ("fp32", 32, 32),
    "CMP_IN": ("fp32", 32, 32),
    "CMP_OUT": ("fp32", 32, 32),
}


def cb_layout():
    rows = []
    for name, (fmt, th, tw) in CBS.items():
        cb, off, pg, npg = C["CB_" + name], C["OFF_" + name], C["PG_" + name], C["NP_" + name]
        assert pg == th * tw * (2 if fmt == "bf16" else 4), (name, pg)
        rows.append(dict(name=name, cb=cb, off=off, page=pg, pages=npg, fmt=fmt, tile=(th, tw), u2d=name in U2D))
    rows.sort(key=lambda r: r["off"])
    end = 0
    for r in rows:
        assert r["off"] >= end and r["off"] % 64 == 0, r
        end = r["off"] + r["page"] * r["pages"]
    assert end <= C["OFF_QEXP_BUILD"], (end, C["OFF_QEXP_BUILD"])
    assert C["OFF_SYNC"] + C["SZ_SYNC"] <= C["ARENA_BYTES"] <= ARENA_BYTES
    return rows


def cells():
    plan = json.load(open(PLAN))
    roles = plan["chips"][1]["roles"]
    w_cells = {}
    q_cell = s_cell = None
    for xy, name in roles.items():
        x, y = (int(v) for v in xy.split(","))
        m = re.fullmatch(r"W(\d+)r", name)
        if m and int(m.group(1)) < N_W:
            w_cells[int(m.group(1))] = (x, y)
        elif name == "Q":
            q_cell = (x, y)
        elif name == "S":
            s_cell = (x, y)
    assert sorted(w_cells) == list(range(N_W)) and q_cell is not None and s_cell is not None
    return [w_cells[i] for i in range(N_W)] + [q_cell, s_cell]


def c_cell():
    plan = json.load(open(PLAN))
    cx, cy = plan["landing"]["C"]
    return (int(cx), int(cy))


def role_of(c):
    if c < N_W:
        return C["ROLE_W"]
    return C["ROLE_Q"] if c == CORE_Q else C["ROLE_S"]


def f32_bits_scalar(val):
    return int(np.ascontiguousarray(np.asarray(val, np.float32)).view(np.uint32).ravel()[0])


# ----------------------------------------------------------------------------------------------- tile layout helpers
def _tile32_idx():
    r = np.arange(32)[:, None]
    c = np.arange(32)[None, :]
    return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15)


_T32_IDX = _tile32_idx()


def from_f32_tile(words_1024):
    w = np.asarray(words_1024, np.uint32).reshape(-1)
    return w[_T32_IDX].view(np.float32).copy()


def to_f32_tile_bytes(arr32x32):
    a = np.ascontiguousarray(arr32x32, np.float32).view(np.uint32)
    out = np.zeros(1024, np.uint32)
    out[_T32_IDX] = a
    return out.tobytes()


# ----------------------------------------------------------------------------------------------- fixture cache
_FX_CACHE = {}


def _get_fx(set_name):
    if set_name not in _FX_CACHE:
        jpath = os.path.join(DATA, f"idx_fx_{set_name}.json")
        zpath = os.path.join(DATA, f"idx_fx_{set_name}.npz")
        _FX_CACHE[set_name] = (json.load(open(jpath)), np.load(zpath))
    return _FX_CACHE[set_name]


def _fx_arrays(z, prefix):
    p = prefix + "/"
    return {k[len(p):]: z[k] for k in z.files if k.startswith(p)}


# ----------------------------------------------------------------------------------------------- input construction
def make_inputs(case):
    """Build host input dict for one test case (fixture or synthetic)."""
    kind = case["kind"]
    op = 0
    inp = dict(
        id=case["id"],
        kind=kind,
        poison_invalid=bool(case.get("poison_invalid", False)),
        n_c=0,
        k=0,
        topk_blocks=0,
        H=H_IDX,
        q16=np.zeros((H_IDX, D_IDX), np.uint16),
        w16=np.zeros(H_IDX, np.uint16),
        ik16=np.zeros((32, D_IDX), np.uint16),
        cand_in=None,
        cmp_meta=None,
        cmp_arrs=None,
        ik_meta=None,
        ik_arrs=None,
        fx_meta=None,
        fx_arrs=None,
    )

    if kind == "fx":
        s = case["set"]
        cid = case["cid"]
        jmeta, z = _get_fx(s)
        m = dict(jmeta[cid])
        arrs = _fx_arrays(z, cid)
        op |= C["FLAG_SCORE"]
        if case.get("dump_dram", True):
            op |= C["FLAG_DUMP_DRAM"]
        if m.get("cand_source"):
            op |= C["FLAG_CAND_SRC"]
        if m.get("uses_cand") or (case.get("cand_in_override") is not None):
            op |= C["FLAG_USE_CAND"]
        H = int(m["H"])
        q16 = np.zeros((H_IDX, D_IDX), np.uint16)
        w16 = np.zeros(H_IDX, np.uint16)
        q16[:H] = arrs["q"].astype(np.uint16)
        w16[:H] = arrs["w"].astype(np.uint16)
        ik16 = arrs["ik"].astype(np.uint16).copy()
        if case.get("cand_in_override") is not None:
            cand_in = np.asarray(case["cand_in_override"], dtype=np.uint8).copy()
        elif m.get("uses_cand"):
            cand_in = arrs["cand"].astype(np.uint8)[::8].copy()
        else:
            cand_in = None
        inp.update(
            n_c=int(m["n_c"]),
            k=int(m["k"]),
            topk_blocks=int(m.get("topk_blocks", 0)),
            H=H,
            q16=q16,
            w16=w16,
            ik16=ik16,
            cand_in=cand_in,
            fx_meta=m,
            fx_arrs=arrs,
        )
        if case.get("cmp_cid"):
            ccid = case["cmp_cid"]
            cm = dict(jmeta[ccid])
            carrs = _fx_arrays(z, ccid)
            op |= C["FLAG_COMPRESS"]
            inp.update(cmp_meta=cm, cmp_arrs=carrs)
        if case.get("ik_cid"):
            icid = case["ik_cid"]
            im = dict(jmeta[icid])
            iarrs = _fx_arrays(z, icid)
            op |= C["FLAG_APPEND_IK"]
            inp.update(ik_meta=im, ik_arrs=iarrs)
    elif kind == "cmp_only":
        op |= C["FLAG_COMPRESS"]
        inp.update(cmp_meta=dict(case["cmp_meta"]), cmp_arrs=dict(case["cmp_arrs"]))
    else:
        # Synthetic cases
        rng = np.random.default_rng(case.get("seed", 42))
        op |= C["FLAG_SCORE"]
        if case.get("dump_dram", True):
            op |= C["FLAG_DUMP_DRAM"]
        if case.get("synth_1m"):
            op |= C["FLAG_SYNTH_1M"]
        if case.get("base_cid"):
            s = case["set"]
            cid = case["base_cid"]
            jmeta, z = _get_fx(s)
            m = dict(jmeta[cid])
            arrs = _fx_arrays(z, cid)
            if m.get("cand_source"):
                op |= C["FLAG_CAND_SRC"]
            if m.get("uses_cand"):
                op |= C["FLAG_USE_CAND"]
            H = int(m["H"])
            q16 = np.zeros((H_IDX, D_IDX), np.uint16)
            w16 = np.zeros(H_IDX, np.uint16)
            q16[:H] = arrs["q"].astype(np.uint16)
            w16[:H] = arrs["w"].astype(np.uint16)
            ik16 = arrs["ik"].astype(np.uint16).copy()
            cand_in = arrs["cand"].astype(np.uint8)[::8].copy() if m.get("uses_cand") else None
            inp.update(
                n_c=int(m["n_c"]), k=int(m["k"]), topk_blocks=int(m.get("topk_blocks", 0)),
                H=H, q16=q16, w16=w16, ik16=ik16, cand_in=cand_in, fx_meta=m, fx_arrs=arrs,
            )
        else:
            n_c = int(case.get("n_c", 96))
            k = int(case.get("k", 32))
            topk_blocks = int(case.get("topk_blocks", 8))
            if case.get("is_cand_src"):
                op |= C["FLAG_CAND_SRC"]
            H = int(case.get("H", 32))
            q_f = rng.standard_normal((H_IDX, D_IDX)).astype(np.float32) * 0.5
            w_f = (rng.uniform(0.1, 1.5, size=H_IDX)).astype(np.float32)
            n_ik_rows = int(case.get("dram_rows", min(n_c, N_W * C["MAX_LOCAL"])))
            ik_f = rng.standard_normal((n_ik_rows, D_IDX)).astype(np.float32) * 0.5
            if case.get("zero_q"):
                q_f[:] = 0.0
            if case.get("neg_zero"):
                q_f[:16] = -1.0
                q_f[16:] = 0.0
                ik_f[:] = 1.0
                w_f[:] = 1.0
            q16 = G.rne_bf16_bits(q_f)
            w16 = G.rne_bf16_bits(w_f)
            ik16 = G.rne_bf16_bits(ik_f)
            if case.get("all_ties"):
                base_row = ik16[0].copy()
                for j in range(0, min(n_ik_rows, 64)):
                    ik16[j] = base_row
            inp.update(n_c=n_c, k=k, topk_blocks=topk_blocks, H=H, q16=q16, w16=w16, ik16=ik16, cand_in=None)

    inp["op"] = op
    # Compute per-shard local counts and tile counts
    n_c = inp["n_c"]
    if op & C["FLAG_SYNTH_1M"]:
        nl_each = int(case.get("n_local_per_w", 16384))
        nt_each = (nl_each + 31) // 32
        inp["n_locals"] = [nl_each] * N_W
        inp["n_tiles"] = [nt_each] * N_W
        inp["max_local"] = int(case.get("dram_max_local", 512))
        inp["max_tiles"] = inp["max_local"] // 32
        return inp

    n_locals = []
    n_tiles = []
    for c in range(N_W):
        full_blocks = n_c >> 6
        rem = n_c & 63
        in_rem = min(max(rem - (c << 3), 0), 8)
        nl = (full_blocks << 3) + in_rem
        n_locals.append(nl)
        nt = max(1, (nl + 31) // 32)
        n_tiles.append(nt)
    max_tiles = max(n_tiles)
    max_local = max_tiles * 32
    inp["n_locals"] = n_locals
    inp["n_tiles"] = n_tiles
    inp["max_tiles"] = max_tiles
    inp["max_local"] = max_local
    return inp


# ----------------------------------------------------------------------------------------------- whemu golden
def golden(inp):
    n_c = inp["n_c"]
    k = inp["k"]
    q16, w16, ik16 = inp["q16"], inp["w16"], inp["ik16"]
    cand_in = inp["cand_in"]
    use_cand = bool(inp["op"] & C["FLAG_USE_CAND"])
    is_cand_src = bool(inp["op"] & C["FLAG_CAND_SRC"])

    out = {}
    if inp["op"] & C["FLAG_SCORE"]:
        shard_S = []
        shard_head = []
        shard_prod = []
        shard_score = []
        shard_key = []
        shard_local_topk = []
        shard_local_btopk = []

        global_scores = np.zeros(n_c, np.uint16)
        global_keys = np.zeros(n_c, np.uint16)

        ik_masked = ik16.copy()
        if use_cand:
            ok_entry = cand_in[np.arange(n_c) >> 3] != 0
            ik_masked[~ok_entry] = 0
        ds_all = G.device_scores(q16, w16, ik_masked, H=H_IDX, nc=8)
        global_scores[:] = ds_all["score"]
        global_keys[:] = ds_all["key"]
        for c in range(N_W):
            nt = inp["n_tiles"][c]
            nl = nt * 32
            s_c = np.zeros((H_IDX, nl), np.float32)
            h_c = np.zeros((H_IDX, nl), np.uint16)
            p_c = np.zeros((H_IDX, nl), np.uint16)
            sc_c = np.zeros(nl, np.uint16)
            ky_c = np.full(nl, 0x8000, np.uint16)
            ls = np.arange(inp["n_locals"][c])
            js = G.global_index(c, ls)
            m = js < n_c
            ls_v, js_v = ls[m], js[m]
            s_c[:, ls_v] = ds_all["S"][:, js_v]
            h_c[:, ls_v] = ds_all["head"][:, js_v]
            p_c[:, ls_v] = ds_all["prod"][:, js_v]
            sc_c[ls_v] = ds_all["score"][js_v]
            ky_c[ls_v] = ds_all["key"][js_v]
            shard_S.append(s_c)
            shard_head.append(h_c)
            shard_prod.append(p_c)
            shard_score.append(sc_c)
            shard_key.append(ky_c)

        for c in range(N_W):
            lsel = G.local_select(global_keys, n_c, c, k, cand_blocks=cand_in.astype(bool) if use_cand else None)
            shard_local_topk.append(lsel)
            if is_cand_src:
                bk = G.block_keys(global_keys, n_c)
                nb = bk.size
                c_blks = np.arange(c, nb, 8)
                k_blk = min(inp["topk_blocks"], c_blks.size, C["MAX_TOPK"])
                kept_b = np.sort(G.topk_keys(bk[c_blks], c_blks, k_blk)) if k_blk > 0 else np.zeros(0, np.int64)
                shard_local_btopk.append(kept_b)

        global_sel = G.select(global_keys, n_c, k, cand_blocks=cand_in.astype(bool) if use_cand else None)
        cand_out = G.candidate_blocks(global_keys, n_c, inp["topk_blocks"]).astype(np.uint8) if is_cand_src else None

        out.update(
            shard_S=shard_S,
            shard_head=shard_head,
            shard_prod=shard_prod,
            shard_score=shard_score,
            shard_key=shard_key,
            shard_local_topk=shard_local_topk,
            shard_local_btopk=shard_local_btopk,
            global_scores=global_scores,
            global_keys=global_keys,
            global_sel=global_sel,
            cand_out=cand_out,
        )
    if inp["op"] & C["FLAG_COMPRESS"]:
        out["cmp"] = G.device_compressor(inp["cmp_meta"], inp["cmp_arrs"])
    if inp["op"] & C["FLAG_APPEND_IK"]:
        entry = int(inp["ik_meta"]["entry"])
        out["append"] = dict(
            owner=int(G.owner(entry)),
            local_slot=int(G.local_index(entry)),
            entry=entry,
            row=inp["ik_arrs"]["row"].astype(np.uint16),
        )
    return out


# ----------------------------------------------------------------------------------------------- DRAM image builders
def ik_dram_image(inp):
    """[N_W * max_local, D_IDX] uint16 (viewed as float32 via u16_to_f32 for ttnn.bfloat16 upload).
    When poison_invalid is True, every slot that is invalid (j >= n_c or excluded by cand_in) is filled with NaN/Inf/1e4."""
    max_local = inp["max_local"]
    if inp["op"] & C["FLAG_SYNTH_1M"]:
        ik_u16 = np.zeros((N_W * max_local, D_IDX), np.uint16)
        src = inp["ik16"]
        n_copy = min(len(ik_u16), len(src))
        ik_u16[:n_copy] = src[:n_copy]
        return ik_u16
    n_c = inp["n_c"]
    use_cand = bool(inp["op"] & C["FLAG_USE_CAND"])
    cand_in = inp["cand_in"]
    ik_u16 = np.zeros((N_W * max_local, D_IDX), np.uint16)
    pats = np.array([0x7FC0, 0x7F80, 0xFF80, 0x461C], dtype=np.uint16)
    for c in range(N_W):
        ls = np.arange(max_local)
        js = G.global_index(c, ls)
        m = js < n_c
        rows_c = c * max_local + ls[m]
        ik_u16[rows_c] = inp["ik16"][js[m]]
        if inp["poison_invalid"]:
            valid = m.copy()
            if use_cand:
                valid[m] &= (cand_in[js[m] >> 3] != 0)
            inv = ls[~valid]
            if inv.size > 0:
                ik_u16[c * max_local + inv] = pats[((c + inv) & 3)][:, None]
    return ik_u16


# ----------------------------------------------------------------------------------------------- IdxRig (1x1)
class IdxRig:
    """One 1x1 mesh (ttsim or 1-chip card): the 10-core indexer+compressor program, sharded L1 arena, and DRAM tensors."""

    def __init__(self, ttnn, mesh, flavour=None, deadman=None):
        self.ttnn, self.mesh = ttnn, mesh
        self.dev = int(mesh.get_device_ids()[0])
        self.cells = cells()
        self.vxy = []
        for x, y in self.cells:
            v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            self.vxy.append((int(v.x), int(v.y)))
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y))
                                      for x, y in self.cells])
        mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(self.crs, [ARENA_BYTES // 1024, 256], ttnn.ShardOrientation.ROW_MAJOR))
        self.arena = ttnn.allocate_tensor_on_device(ttnn.Shape([N * ARENA_BYTES // 1024, 256]), ttnn.uint32,
                                                    ttnn.ROW_MAJOR_LAYOUT, mesh, mem)
        self.base = int(self.arena.buffer_address())
        if flavour is None:
            flavour = "sim" if os.environ.get("MK_SIM") == "1" else "cards"
        self.flavour = flavour
        self.deadman = (8_000_000 if flavour == "sim" else 200_000_000) if deadman is None else deadman
        self.epoch = 0
        self.score_epoch = 0
        self.append_epochs = [0] * N_W
        self.layout = cb_layout()
        for c in range(N):
            self.wr(c, C["OFF_SYNC"], b"\0" * C["SZ_SYNC"])

    def wr(self, c, off, data):
        x, y = self.vxy[c]
        self.ttnn.cluster.write_to_core(self.dev, x, y, self.base + off, bytes(data))

    def rd(self, c, off, n):
        x, y = self.vxy[c]
        return bytes(self.ttnn.cluster.read_from_core(self.dev, x, y, self.base + off, n))

    def make_dram_tensors(self, inp):
        import torch
        if inp["op"] & C["FLAG_SCORE"]:
            ik_u16 = ik_dram_image(inp)
        else:
            ik_u16 = np.zeros((N_W * 32, D_IDX), np.uint16)
        ik_t_cpu = torch.from_numpy(ik_u16.view(np.int16)).view(torch.bfloat16)
        ik_t = self.ttnn.from_torch(ik_t_cpu, dtype=self.ttnn.bfloat16, layout=self.ttnn.ROW_MAJOR_LAYOUT,
                                    device=self.mesh, memory_config=self.ttnn.DRAM_MEMORY_CONFIG)
        n_out_pages = N_W * max(1, inp["max_tiles"]) * 4 if (inp["op"] & C["FLAG_DUMP_DRAM"]) else 4
        out_t_cpu = torch.zeros((n_out_pages, 1024), dtype=torch.float32)
        out_t = self.ttnn.from_torch(out_t_cpu, dtype=self.ttnn.float32, layout=self.ttnn.ROW_MAJOR_LAYOUT,
                                     device=self.mesh, memory_config=self.ttnn.DRAM_MEMORY_CONFIG)
        return ik_t, out_t

    def upload(self, inp, keep_cmp_state=False):
        op = inp["op"]
        poison = struct.pack("<I", POISON32)
        if op & C["FLAG_SCORE"]:
            self.wr(CORE_Q, C["OFF_Q_RAW"], inp["q16"].astype(np.uint16).tobytes())
            self.wr(CORE_Q, C["OFF_W_RAW"], inp["w16"].astype(np.uint16).tobytes())
            for c in range(N_W):
                if op & C["FLAG_USE_CAND"]:
                    cbuf = np.zeros(C["SZ_CAND_BITS"], np.uint8)
                    cb_in = inp["cand_in"]
                    cbuf[:cb_in.size] = cb_in
                    self.wr(c, C["OFF_CAND_BITS"], cbuf.tobytes())
                elif inp["poison_invalid"]:
                    self.wr(c, C["OFF_CAND_BITS"], b"\xff" * C["SZ_CAND_BITS"])

        if op & C["FLAG_COMPRESS"]:
            cm = inp["cmp_meta"]
            ca = inp["cmp_arrs"]
            D = int(cm["D"])
            if cm["emits"]:
                self.wr(CORE_Q, C["OFF_CMP_NORM_W"], ca["norm_w"].astype(np.float32).tobytes())
            if int(cm["ratio"]) == 2:
                if not keep_cmp_state:
                    kv0 = np.zeros((2, D), np.float32)
                    sc0 = np.zeros((2, D), np.float32)
                    kv0[:] = ca["kv_state0"].astype(np.float32)
                    sc0[:] = ca["sc_state0"].astype(np.float32)
                    self.wr(CORE_Q, C["OFF_CMP_KV_STATE"], kv0.tobytes())
                    self.wr(CORE_Q, C["OFF_CMP_SC_STATE"], sc0.tobytes())
                self.wr(CORE_Q, C["OFF_CMP_KC"], ca["kc"].astype(np.float32).tobytes())
                self.wr(CORE_Q, C["OFF_CMP_SC"], ca["sc"].astype(np.float32).tobytes())
            else:
                self.wr(CORE_Q, C["OFF_CMP_KV_BF16"], ca["kv_bf16"].astype(np.uint16).tobytes())
            if cm["emits"]:
                self.wr(CORE_Q, C["OFF_CMP_POOLED"], poison * (C["SZ_CMP_POOLED"] // 4))
                self.wr(CORE_Q, C["OFF_CMP_POOLED_BF16"], poison * (C["SZ_CMP_POOLED_BF16"] // 4))
                self.wr(CORE_Q, C["OFF_CMP_LATENT"], poison * (C["SZ_CMP_LATENT"] // 4))

        if op & C["FLAG_APPEND_IK"]:
            row = inp["ik_arrs"]["row"].astype(np.uint16)
            self.wr(CORE_Q, C["OFF_APPEND_ROW"], row.tobytes())
            self.wr(CORE_Q, C["OFF_APPEND_META"], poison * (C["SZ_APPEND_META"] // 4))
            for c in range(N_W):
                self.wr(c, C["OFF_APPEND_LAND"], poison * (C["SZ_APPEND_LAND"] // 4))

        self.epoch += 1
        if op & C["FLAG_SCORE"]:
            self.score_epoch += 1
        if op & C["FLAG_APPEND_IK"]:
            own = int(G.owner(int(inp["ik_meta"]["entry"])))
            self.append_epochs[own] += 1

        for c in range(N):
            meta = np.zeros(C["SZ_META"] // 4, np.uint32)
            meta[C["M_OP"]] = op
            meta[C["M_NC"]] = inp["n_c"]
            meta[C["M_K"]] = inp["k"]
            meta[C["M_TOPK_BLOCKS"]] = inp["topk_blocks"]
            meta[C["M_NTILES"]] = inp["n_tiles"][c] if c < N_W else 0
            meta[C["M_NLOCAL"]] = inp["n_locals"][c] if c < N_W else 0
            meta[C["M_MAX_LOCAL"]] = inp["max_local"]
            meta[C["M_MAX_TILES"]] = inp["max_tiles"]
            meta[C["M_SCORE_EPOCH"]] = self.score_epoch
            meta[C["M_APPEND_EPOCH"]] = self.append_epochs[c] if c < N_W else 0
            if op & C["FLAG_COMPRESS"]:
                cm = inp["cmp_meta"]
                D = int(cm["D"])
                meta[C["M_CMP_RATIO"]] = int(cm["ratio"])
                meta[C["M_CMP_D"]] = D
                meta[C["M_CMP_EMITS"]] = int(bool(cm["emits"]))
                meta[C["M_START_POS"]] = int(cm["start_pos"])
                meta[C["M_CMP_INV_D"]] = f32_bits_scalar(1.0 / D)
                meta[C["M_CMP_EPS"]] = f32_bits_scalar(1e-20)
            if op & C["FLAG_APPEND_IK"]:
                im = inp["ik_meta"]
                meta[C["M_APPEND_ENTRY"]] = int(im["entry"])
                meta[C["M_APPEND_D"]] = int(inp["ik_arrs"]["row"].size)
            self.wr(c, C["OFF_META"], meta.tobytes())
            self.wr(c, C["OFF_SYNC"] + 4 * C["W_DIAG"], b"\0" * 16)
            self.wr(c, C["OFF_SYNC"] + 4 * C["W_ECHO"], b"\0" * 32)

    def program(self, ik_t, out_t):
        ttnn = self.ttnn
        cbs = []
        for r in self.layout:
            d = ttnn.cb_descriptor_from_sharded_tensor(r["cb"], self.arena, address_offset=r["off"],
                                                       total_size=r["page"] * r["pages"], core_ranges=self.crs)
            dt = ttnn.bfloat16 if r["fmt"] == "bf16" else ttnn.float32
            d.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=r["cb"], data_format=dt, page_size=r["page"],
                                                            tile=ttnn.TileDescriptor(*r["tile"]))]
            cbs.append(d)
        cc_modes = [ttnn.UnpackToDestMode.Default] * 64
        for r in self.layout:
            if r["u2d"]:
                cc_modes[r["cb"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        defines = [("MK_U2D", "2" if self.flavour == "sim" else "0")]
        ik_addr = int(ik_t.buffer_address())
        out_addr = int(out_t.buffer_address())
        rts = []
        for c, (x, y) in enumerate(self.cells):
            a = [0] * C["RT_COUNT"]
            a[C["RT_C"]] = c
            a[C["RT_ROLE"]] = role_of(c)
            a[C["RT_EPOCH"]] = self.epoch
            a[C["RT_ARENA"]] = self.base
            a[C["RT_IK_ADDR"]] = ik_addr
            a[C["RT_OUT_ADDR"]] = out_addr
            a[C["RT_DEADMAN"]] = self.deadman
            for i, (vx, vy) in enumerate(self.vxy):
                a[C["RT_XY0"] + i] = vx | (vy << 16)
            rts.append(((x, y), a))

        def rt_obj():
            rt = ttnn.RuntimeArgs()
            for (x, y), a in rts:
                rt[x][y] = list(a)
            return rt

        ks = [
            ttnn.KernelDescriptor(
                kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=list(ttnn.TensorAccessorArgs(out_t).get_compile_time_args()),
                defines=defines, runtime_args=rt_obj(),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=list(ttnn.TensorAccessorArgs(ik_t).get_compile_time_args()),
                defines=defines, runtime_args=rt_obj(),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)),
        ]
        groups = {}
        for c, xy in enumerate(self.cells):
            groups.setdefault(role_of(c), []).append(xy)
        for role, xys in sorted(groups.items()):
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in xys])
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                                              fp32_dest_acc_en=True, dst_full_sync_en=False)
            cc.unpack_to_dest_mode = cc_modes
            ks.append(ttnn.KernelDescriptor(
                kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs, compile_time_args=[role, self.base], defines=defines,
                runtime_args=[], config=cc))
        return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)

    def run(self, inp, read_all=True, keep_cmp_state=False):
        ttnn = self.ttnn
        ik_t, out_t = self.make_dram_tensors(inp)
        self.upload(inp, keep_cmp_state=keep_cmp_state)
        pd = self.program(ik_t, out_t)
        t0 = time.time()
        ttnn.generic_op([ik_t, out_t, self.arena], pd)
        ttnn.synchronize_device(self.mesh)
        t_run = time.time() - t0

        op = inp["op"]
        res = {"t_run_s": round(t_run, 3), "epoch": self.epoch}
        res["sync"] = np.stack([np.frombuffer(self.rd(c, C["OFF_SYNC"], C["SZ_SYNC"]), np.uint32) for c in range(N)])

        if op & C["FLAG_SCORE"]:
            n_sel = int(res["sync"][CORE_S, C["W_NSEL_OUT"]])
            g_topk = np.frombuffer(self.rd(CORE_S, C["OFF_GLOBAL_TOPK"], C["SZ_GLOBAL_TOPK"]), np.uint32)
            res["global_sel"] = g_topk[:n_sel].copy()
            if read_all:
                local_sels = []
                scores_u16 = []
                keys_u16 = []
                for c in range(N_W):
                    kl = int(res["sync"][c, C["W_LOCAL_K"]])
                    lt_idx = (np.frombuffer(self.rd(c, C["OFF_LOCAL_TOPK"] + 1024, 4 * kl), np.uint32)
                              if kl > 0 else np.zeros(0, np.uint32))
                    local_sels.append(lt_idx.copy())
                    nl = inp["n_tiles"][c] * 32
                    scores_u16.append(np.frombuffer(self.rd(c, C["OFF_SCORES_U16"], 2 * nl), np.uint16).copy())
                    keys_u16.append(np.frombuffer(self.rd(c, C["OFF_KEYS_U16"], 2 * nl), np.uint16).copy())
                res["local_sel"] = local_sels
                res["scores_u16"] = scores_u16
                res["keys_u16"] = keys_u16

            if op & C["FLAG_CAND_SRC"]:
                nb = (inp["n_c"] + 7) // 8
                res["cand_out"] = np.frombuffer(self.rd(CORE_S, C["OFF_CAND_OUT"], nb), np.uint8).copy()

            if read_all and (op & C["FLAG_DUMP_DRAM"]):
                out_pages = ttnn.to_torch(out_t).numpy().view(np.uint32).reshape(N_W, inp["max_tiles"], 4, 1024)
                S_list, H_list, P_list = [], [], []
                for c in range(N_W):
                    nt = inp["n_tiles"][c]
                    S_c = np.concatenate([from_f32_tile(out_pages[c, t, 0]) for t in range(nt)], axis=1)
                    H_c = np.concatenate(
                        [(from_f32_tile(out_pages[c, t, 1]).view(np.uint32) >> 16).astype(np.uint16) for t in range(nt)],
                        axis=1)
                    P_c = np.concatenate(
                        [(from_f32_tile(out_pages[c, t, 2]).view(np.uint32) >> 16).astype(np.uint16) for t in range(nt)],
                        axis=1)
                    S_list.append(S_c)
                    H_list.append(H_c)
                    P_list.append(P_c)
                res["shard_S"] = S_list
                res["shard_head"] = H_list
                res["shard_prod"] = P_list

        if op & C["FLAG_COMPRESS"]:
            cm = inp["cmp_meta"]
            D = int(cm["D"])
            if int(cm["ratio"]) == 2:
                res["cmp_kv_state1"] = np.frombuffer(
                    self.rd(CORE_Q, C["OFF_CMP_KV_STATE"], 8 * D), np.float32).reshape(2, D).copy()
                res["cmp_sc_state1"] = np.frombuffer(
                    self.rd(CORE_Q, C["OFF_CMP_SC_STATE"], 8 * D), np.float32).reshape(2, D).copy()
                if cm["emits"]:
                    res["cmp_pooled"] = np.frombuffer(
                        self.rd(CORE_Q, C["OFF_CMP_POOLED"], 4 * D), np.float32).copy()
                    res["cmp_pooled_bf16"] = np.frombuffer(
                        self.rd(CORE_Q, C["OFF_CMP_POOLED_BF16"], 2 * D), np.uint16).copy()
                    res["cmp_latent"] = np.frombuffer(
                        self.rd(CORE_Q, C["OFF_CMP_LATENT"], 2 * D), np.uint16).copy()
            elif cm["emits"]:
                res["cmp_latent"] = np.frombuffer(
                    self.rd(CORE_Q, C["OFF_CMP_LATENT"], 2 * D), np.uint16).copy()

        if op & C["FLAG_APPEND_IK"]:
            am = np.frombuffer(self.rd(CORE_Q, C["OFF_APPEND_META"], 12), np.uint32)
            own = int(am[0])
            D = int(inp["ik_arrs"]["row"].size)
            res["append_meta"] = am.copy()
            res["append_row"] = np.frombuffer(self.rd(own, C["OFF_APPEND_LAND"], 2 * D), np.uint16).copy()

        try:
            ttnn.deallocate(ik_t)
            ttnn.deallocate(out_t)
        except Exception:
            pass
        return res


# ----------------------------------------------------------------------------------------------- IdxRig8 (1x8 ring AG)
class IdxRig8:
    """8-chip 1x8 FABRIC_1D_RING rig: distributed per-chip shard scoring + C-core in-kernel AG + S-core 8-list merge."""

    def __init__(self, ttnn, mesh, deadman=500_000_000):
        self.ttnn, self.mesh = ttnn, mesh
        self.n_chips = 8
        self.coords = [ttnn.MeshCoordinate(0, c) for c in range(self.n_chips)]
        self.devs = [int(mesh.get_device_ids()[c]) for c in range(self.n_chips)]
        self.fn = [mesh.get_fabric_node_id(coord) for coord in self.coords]
        self.cells10 = cells()
        self.cell_c = c_cell()
        self.cells11 = self.cells10 + [self.cell_c]
        self.vxy11 = []
        for x, y in self.cells11:
            v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            self.vxy11.append((int(v.x), int(v.y)))
        self.crs10 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y))
                                        for x, y in self.cells10])
        self.crs_c = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*self.cell_c), ttnn.CoreCoord(*self.cell_c))])
        self.crs11 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y))
                                        for x, y in self.cells11])
        mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(self.crs11, [ARENA_BYTES // 1024, 256], ttnn.ShardOrientation.ROW_MAJOR))
        self.arena = ttnn.allocate_tensor_on_device(
            ttnn.Shape([len(self.cells11) * ARENA_BYTES // 1024, 256]),
            ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, mem)
        self.base = int(self.arena.buffer_address())
        self.deadman = deadman
        self.epoch = 0
        self.score_epoch = 0
        self.synth_epoch = 0
        self.ag_cnt_target = 0
        self.w_score_epochs = [[0] * N_W for _ in range(self.n_chips)]
        self.layout = cb_layout()
        for chip in range(self.n_chips):
            for c in range(len(self.cells11)):
                self.wr(chip, c, C["OFF_SYNC"], b"\0" * C["SZ_SYNC"])
        ttnn.synchronize_device(mesh)

    def wr(self, chip, c, off, data):
        x, y = self.vxy11[c]
        self.ttnn.cluster.write_to_core(self.devs[chip], x, y, self.base + off, bytes(data))

    def rd(self, chip, c, off, n):
        x, y = self.vxy11[c]
        na = (n + 3) & ~3
        return bytes(self.ttnn.cluster.read_from_core(self.devs[chip], x, y, self.base + off, na))[:n]

    def make_dram_tensors(self, inp):
        import torch
        ik_u16 = ik_dram_image(inp)
        ik_t_cpu = torch.from_numpy(ik_u16.view(np.int16)).view(torch.bfloat16)
        ik_t = self.ttnn.from_torch(ik_t_cpu, dtype=self.ttnn.bfloat16, layout=self.ttnn.ROW_MAJOR_LAYOUT,
                                    device=self.mesh, memory_config=self.ttnn.DRAM_MEMORY_CONFIG)
        out_t_cpu = torch.zeros((4, 1024), dtype=torch.float32)
        out_t = self.ttnn.from_torch(out_t_cpu, dtype=self.ttnn.float32, layout=self.ttnn.ROW_MAJOR_LAYOUT,
                                     device=self.mesh, memory_config=self.ttnn.DRAM_MEMORY_CONFIG)
        return ik_t, out_t

    def _fabric_args(self, chip, scratch):
        ttnn = self.ttnn
        core = ttnn.CoreCoord(*self.cell_c)
        out = []
        for nb in ((chip + 1) % self.n_chips, (chip + self.n_chips - 1) % self.n_chips):
            links = [int(x) for x in ttnn.get_forwarding_link_indices(self.fn[chip], self.fn[nb])]
            out.append(list(ttnn.setup_fabric_connection(self.fn[chip], self.fn[nb], links[0], scratch, core)))
        return out[0], out[1], list(scratch.semaphores)

    def upload(self, inp):
        op = (inp["op"] | C["FLAG_AG8"]) & ~C["FLAG_DUMP_DRAM"]
        synth_1m = bool(op & C["FLAG_SYNTH_1M"])
        is_cand_src = bool(op & C["FLAG_CAND_SRC"])
        poison = struct.pack("<I", POISON32)

        self.epoch += 1
        self.score_epoch += 1
        if synth_1m:
            self.synth_epoch += 1
        self.ag_cnt_target += 16 if is_cand_src else 8

        c_vx, c_vy = self.vxy11[10]
        c_xy_u32 = c_vx | (c_vy << 16)

        for chip in range(self.n_chips):
            self.wr(chip, CORE_Q, C["OFF_Q_RAW"], inp["q16"].astype(np.uint16).tobytes())
            self.wr(chip, CORE_Q, C["OFF_W_RAW"], inp["w16"].astype(np.uint16).tobytes())
            if not synth_1m:
                # Poison S core landing lists so remote slots can only be filled via C-core fabric mc_fused
                self.wr(chip, CORE_S, C["OFF_S_LISTS"], poison * (C["SZ_S_LISTS"] // 4))
                if is_cand_src:
                    self.wr(chip, CORE_S, C["OFF_S_BLISTS"], poison * (C["SZ_S_BLISTS"] // 4))

            if op & C["FLAG_USE_CAND"]:
                cbuf = np.zeros(C["SZ_CAND_BITS"], np.uint8)
                cb_in = inp["cand_in"]
                cbuf[:cb_in.size] = cb_in
                self.wr(chip, chip, C["OFF_CAND_BITS"], cbuf.tobytes())

            for c in range(N):
                active_w = synth_1m or (c == chip)
                core_op = op if (c >= N_W or active_w) else 0
                if c < N_W and active_w:
                    self.w_score_epochs[chip][c] += 1
                meta = np.zeros(C["SZ_META"] // 4, np.uint32)
                meta[C["M_OP"]] = core_op
                meta[C["M_NC"]] = inp["n_c"]
                meta[C["M_K"]] = inp["k"]
                meta[C["M_TOPK_BLOCKS"]] = inp["topk_blocks"]
                meta[C["M_NTILES"]] = inp["n_tiles"][c] if (c < N_W and active_w) else 0
                meta[C["M_NLOCAL"]] = inp["n_locals"][c] if (c < N_W and active_w) else 0
                meta[C["M_MAX_LOCAL"]] = inp["max_local"]
                meta[C["M_MAX_TILES"]] = inp["max_tiles"]
                meta[C["M_SCORE_EPOCH"]] = self.w_score_epochs[chip][c] if c < N_W else self.score_epoch
                meta[C["M_CHIP_ID"]] = chip
                meta[C["M_C_XY"]] = c_xy_u32
                meta[C["M_SYNTH_EPOCH"]] = self.synth_epoch
                meta[C["M_AG_TARGET"]] = self.ag_cnt_target
                self.wr(chip, c, C["OFF_META"], meta.tobytes())
                self.wr(chip, c, C["OFF_SYNC"] + 4 * C["W_DIAG"], b"\0" * 16)
            self.wr(chip, 10, C["OFF_SYNC"] + 4 * C["W_DIAG"], b"\0" * 16)

    def mesh_program(self, inp, ik_t, out_t):
        ttnn = self.ttnn
        op = (inp["op"] | C["FLAG_AG8"]) & ~C["FLAG_DUMP_DRAM"]
        is_cand_src = 1 if (op & C["FLAG_CAND_SRC"]) else 0

        cbs = []
        for r in self.layout:
            d = ttnn.cb_descriptor_from_sharded_tensor(r["cb"], self.arena, address_offset=r["off"],
                                                       total_size=r["page"] * r["pages"], core_ranges=self.crs10)
            dt = ttnn.bfloat16 if r["fmt"] == "bf16" else ttnn.float32
            d.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=r["cb"], data_format=dt, page_size=r["page"],
                                                            tile=ttnn.TileDescriptor(*r["tile"]))]
            cbs.append(d)
        cc_modes = [ttnn.UnpackToDestMode.Default] * 64
        for r in self.layout:
            if r["u2d"]:
                cc_modes[r["cb"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        defines = [("MK_U2D", "0")]
        ik_addr = int(ik_t.buffer_address())
        out_addr = int(out_t.buffer_address())

        rts10 = []
        for c, (x, y) in enumerate(self.cells10):
            a = [0] * C["RT_COUNT"]
            a[C["RT_C"]] = c
            a[C["RT_ROLE"]] = role_of(c)
            a[C["RT_EPOCH"]] = self.epoch
            a[C["RT_ARENA"]] = self.base
            a[C["RT_IK_ADDR"]] = ik_addr
            a[C["RT_OUT_ADDR"]] = out_addr
            a[C["RT_DEADMAN"]] = self.deadman
            for i in range(N):
                vx, vy = self.vxy11[i]
                a[C["RT_XY0"] + i] = vx | (vy << 16)
            rts10.append(((x, y), a))

        def rt10_obj():
            rt = ttnn.RuntimeArgs()
            for (x, y), a in rts10:
                rt[x][y] = list(a)
            return rt

        c_vx, c_vy = self.vxy11[10]
        q_vx, q_vy = self.vxy11[CORE_Q]
        s_vx, s_vy = self.vxy11[CORE_S]
        c_xy_u32 = c_vx | (c_vy << 16)
        q_xy_u32 = q_vx | (q_vy << 16)
        s_xy_u32 = s_vx | (s_vy << 16)

        mpd = ttnn.MeshProgramDescriptor()
        for chip in range(self.n_chips):
            scratch = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
            east_args, west_args, sems = self._fabric_args(chip, scratch)
            rt_c = ttnn.RuntimeArgs()
            cx, cy = self.cell_c
            rt_c[cx][cy] = (
                [self.base, chip, self.score_epoch, self.deadman, c_xy_u32, q_xy_u32, s_xy_u32, is_cand_src]
                + [1] + list(east_args) + [1] + list(west_args)
            )
            ks = [
                ttnn.KernelDescriptor(
                    kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.crs10,
                    compile_time_args=list(ttnn.TensorAccessorArgs(out_t).get_compile_time_args()),
                    defines=defines, runtime_args=rt10_obj(),
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)),
                ttnn.KernelDescriptor(
                    kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.crs10,
                    compile_time_args=list(ttnn.TensorAccessorArgs(ik_t).get_compile_time_args()),
                    defines=defines, runtime_args=rt10_obj(),
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)),
                ttnn.KernelDescriptor(
                    kernel_source=KERNEL_C, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.crs_c,
                    compile_time_args=[],
                    defines=defines, runtime_args=rt_c,
                    config=ttnn.DataMovementConfigDescriptor()),
            ]
            groups = {}
            for c, xy in enumerate(self.cells10):
                groups.setdefault(role_of(c), []).append(xy)
            for role, xys in sorted(groups.items()):
                crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in xys])
                cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                                                  fp32_dest_acc_en=True, dst_full_sync_en=False)
                cc.unpack_to_dest_mode = cc_modes
                ks.append(ttnn.KernelDescriptor(
                    kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs, compile_time_args=[role, self.base], defines=defines,
                    runtime_args=[], config=cc))
            pd = ttnn.ProgramDescriptor(kernels=ks, semaphores=sems, cbs=cbs)
            mpd[ttnn.MeshCoordinateRange(self.coords[chip], self.coords[chip])] = pd
        return mpd

    def run(self, inp, ik_t=None, out_t=None):
        ttnn = self.ttnn
        own_tensors = ik_t is None
        if own_tensors:
            ik_t, out_t = self.make_dram_tensors(inp)
        self.upload(inp)
        mpd = self.mesh_program(inp, ik_t, out_t)
        ttnn.synchronize_device(self.mesh)
        t0 = time.time()
        ttnn.generic_op([ik_t, out_t, self.arena], mpd)
        ttnn.synchronize_device(self.mesh)
        t_run = time.time() - t0

        op = inp["op"] | C["FLAG_AG8"]
        sync_s = []
        sync_c = []
        global_sels = []
        cand_outs = []
        cycles = []
        nb = (inp["n_c"] + 7) // 8
        for chip in range(self.n_chips):
            ss = np.frombuffer(self.rd(chip, CORE_S, C["OFF_SYNC"], C["SZ_SYNC"]), np.uint32).copy()
            sc = np.frombuffer(self.rd(chip, 10, C["OFF_SYNC"], C["SZ_SYNC"]), np.uint32).copy()
            sync_s.append(ss)
            sync_c.append(sc)
            n_sel = int(ss[C["W_NSEL_OUT"]])
            gt = np.frombuffer(self.rd(chip, CORE_S, C["OFF_GLOBAL_TOPK"], C["SZ_GLOBAL_TOPK"]), np.uint32)
            global_sels.append(gt[:n_sel].copy())
            if op & C["FLAG_CAND_SRC"]:
                cand_outs.append(np.frombuffer(self.rd(chip, CORE_S, C["OFF_CAND_OUT"], nb), np.uint8).copy())
            cyc = int((int(ss[C["W_STAMP"] + 5]) - int(ss[C["W_STAMP"] + 4])) & 0xFFFFFFFF)
            cycles.append(cyc)

        if own_tensors:
            try:
                ttnn.deallocate(ik_t)
                ttnn.deallocate(out_t)
            except Exception:
                pass

        return dict(
            t_run_s=round(t_run, 4),
            epoch=self.epoch,
            score_epoch=self.score_epoch,
            sync_s=np.stack(sync_s),
            sync_c=np.stack(sync_c),
            global_sels=global_sels,
            cand_outs=cand_outs if (op & C["FLAG_CAND_SRC"]) else None,
            cycles_per_chip=cycles,
        )


def run_synth_bench(rig8, n_c=1048576, n_local_per_w=5472, k=512, topk_blocks=2048,
                    aiclk_mhz=1000.0, n_iters=4, label="1m_24w_5472_per_w"):
    scase = dict(
        id=f"syn_{label}", kind="syn", synth_1m=True, dump_dram=False,
        n_c=n_c, k=k, topk_blocks=topk_blocks, n_local_per_w=n_local_per_w,
        dram_max_local=512, dram_rows=8 * 512, seed=2026,
    )
    sinp = make_inputs(scase)
    ik_t, out_t = rig8.make_dram_tensors(sinp)
    cyc_runs = []
    dm_runs_ok = 1
    n_sel_ok = 1
    for it in range(n_iters):
        sres = rig8.run(sinp, ik_t=ik_t, out_t=out_t)
        dm_it = int(
            np.all((sres["sync_s"][:, C["W_DIAG"]] >> 16) != 0xDEAD)
            and np.all((sres["sync_c"][:, C["W_DIAG"]] >> 16) != 0xDEAD)
        )
        dm_runs_ok &= dm_it
        n_sel_ok &= int(all(len(s) == k for s in sres["global_sels"])
                        and all(np.array_equal(s, sres["global_sels"][0]) for s in sres["global_sels"]))
        if it >= 1:
            cyc_runs.append(int(max(sres["cycles_per_chip"])))
    try:
        rig8.ttnn.deallocate(ik_t)
        rig8.ttnn.deallocate(out_t)
    except Exception:
        pass
    med_cyc = float(np.median(cyc_runs))
    ms = round(med_cyc / (aiclk_mhz * 1000.0), 4)
    sw0 = np.frombuffer(rig8.rd(0, 0, C["OFF_SYNC"], C["SZ_SYNC"]), np.uint32)
    sq0 = np.frombuffer(rig8.rd(0, CORE_Q, C["OFF_SYNC"], C["SZ_SYNC"]), np.uint32)
    ss0 = sres["sync_s"][0]
    sc0 = sres["sync_c"][0]
    st = C["W_STAMP"]
    u32 = lambda x: int(x) & 0xFFFFFFFF
    bd = dict(
        q_brisc=u32(sq0[st+3] - sq0[st+2]),
        w0_ncrisc=u32(sw0[st+1] - sw0[st+0]),
        w0_tiles_brisc=u32(sw0[st+4] - sw0[st+2]),
        w0_select_brisc=u32(sw0[st+5] - sw0[st+4]),
        w0_wait_peers=u32(sw0[st+6] - sw0[st+5]),
        c_go_to_w0_done=u32(sc0[st+2] - sc0[st+1]),
        s_wait_ag=u32(ss0[st+6] - ss0[st+4]),
        s_merge=u32(ss0[st+7] - ss0[st+6]),
        s_sort=u32(ss0[st+5] - ss0[st+7]),
        s_total=u32(ss0[st+5] - ss0[st+4]),
    )
    return dict(
        breakdown_chip0=bd,
        n_c=n_c, n_local_per_w=n_local_per_w, n_tiles_per_w=(n_local_per_w + 31) // 32,
        cycles_runs=cyc_runs, median_cycles=med_cyc, aiclk_mhz=aiclk_mhz,
        time_ms=ms, dm_ok=dm_runs_ok, n_sel_ok=n_sel_ok,
    )


def run_1m_synth_bench(rig8, aiclk_mhz=1000.0, n_iters=4):
    return run_synth_bench(rig8, n_c=1048576, n_local_per_w=5472, aiclk_mhz=aiclk_mhz,
                           n_iters=n_iters, label="1m_24w_5472_per_w")


def run_128k_synth_bench(rig8, aiclk_mhz=1000.0, n_iters=4):
    return run_synth_bench(rig8, n_c=131072, n_local_per_w=683, aiclk_mhz=aiclk_mhz,
                           n_iters=n_iters, label="128k_24w_683_per_w")
