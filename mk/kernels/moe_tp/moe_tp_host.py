"""mk41 prefill MOE_TP grouped GEMM (stage pf01_moe_tp_sim): host builder, whemu bit golden, reference & device rig.

  * consts()              parses mk/kernels/moe_tp/moe_tp_common.hpp (single source of truth for CBs, offsets, RT args)
  * cells(n_tot)          worker cores on chip 1 (from c04_plan.json)
  * make_inputs(case)     deterministic per-case inputs: f03_tiny MX store experts + shared expert, or synthetic MX
                          experts (incl. real all-zero face rows, -0 nibbles, wide activations, 89%-hot expert, empty
                          experts, ROWPERM permuted token rows, EQUIV unit/DB variants, start-skew injection)
  * build_schedule(inp)   counting sort of routes[C, K_top] -> ascending token lists per expert, static contiguous
                          partition across U_units lockstep G-units, per-core L1 schedule words + MX unit run tables
  * golden(inp, W)        whemu bit-exact model of EVERY device step: K2 MX decode (mx_format.mx_tiles_to_f32),
                          HiFi3 matmul_dst (fp32 Dst), SFPU rne_bf16(g) / rne_bf16(u) -> clamp -> silu(g)*u*w ->
                          rne_bf16(h), D-core HiFi3 matmul_dst with initial fp32 Dst accumulator acc[t, cols_d]
  * reference(inp)        float64/float32 semantic reference (Expert.forward M:843-851)
  * MoeTpRig              ttnn 1x1 mesh rig: sharded L1 arena + DRAM buffers + program descriptor over N_G + N_D cores
"""
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(MK)
for _p in (os.path.join(MK, "weights"), os.path.join(MK, "tests"), os.path.join(MK, "engine", "replay")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import mx_format as MXF  # noqa: E402

HDR = os.path.join(HERE, "moe_tp_common.hpp")
KERNEL = os.path.join(HERE, "moe_tp.cpp")
PLAN = os.path.join(MK, "engine", "plan", "c04_plan.json")
STORE_TINY = os.path.join(MK, "weights", "mx_f03")
CKPT_TINY = os.path.join(MK, "fixtures", "f03", "ckpt")
TF_TINY = os.path.join(MK, "fixtures", "f03", "tf")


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
POISON32 = 0x7FC07FC0
ARENA_BYTES = (C["ARENA_BYTES"] + 1023) // 1024 * 1024

CBS = {
    "STAGE": ("bfp4", (32, 32), False),
    "SC": ("u32", (1, 32), False),
    "DEC": ("bfp8", (32, 32), False),
    "SH": ("bf16", (32, 32), False),
    "X": ("bf16", (1, 32), False),
    "H": ("bf16", (1, 32), False),
    "GB": ("fp32", (1, 32), False),
    "UB": ("fp32", (1, 32), False),
    "DH": ("bf16", (1, 32), False),
    "ACC_IN": ("fp32", (1, 32), True),
    "ACC_OUT": ("fp32", (1, 32), False),
    "CTRL": ("u32", (1, 32), False),
}


def cb_layout():
    rows = []
    for name, (fmt, tile, u2d) in CBS.items():
        cb, off, pg, npg = C["CB_" + name], C["OFF_" + name], C["PG_" + name], C["NP_" + name]
        rows.append(dict(name=name, cb=cb, off=off, page=pg, pages=npg, fmt=fmt, tile=tile, u2d=u2d))
    rows.sort(key=lambda r: r["off"])
    end = 0
    for r in rows:
        assert r["off"] >= end and r["off"] % 64 == 0, (r, end)
        end = r["off"] + r["page"] * r["pages"]
    assert end <= C["OFF_HLAND"], (end, C["OFF_HLAND"])
    assert C["OFF_HLAND"] + C["SZ_HLAND"] <= C["OFF_SCHED"]
    assert C["OFF_SCHED"] + C["SZ_SCHED"] <= C["OFF_SYNC"]
    assert C["OFF_SYNC"] + C["SZ_SYNC"] <= C["ARENA_BYTES"] <= ARENA_BYTES
    return rows


def cells(n_tot):
    plan = json.load(open(PLAN))
    out = {}
    for xy, name in plan["chips"][1]["roles"].items():
        m = re.fullmatch(r"A(\d+)", name)
        if m:
            x, y = (int(v) for v in xy.split(","))
            out[int(m.group(1))] = (x, y)
    assert len(out) >= n_tot and n_tot <= C["MAX_CORES"], (len(out), n_tot)
    return [out[i] for i in range(n_tot)]


# ----------------------------------------------------------------------------------------------- bit & format helpers
def f2u(x):
    return np.ascontiguousarray(np.asarray(x, np.float32)).view(np.uint32)


def u2f(u):
    return np.ascontiguousarray(np.asarray(u, np.uint32)).view(np.float32)


def bf16_rne(x):
    u = f2u(x).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    r = np.where((u & 0x7F800000) == 0x7F800000, u & 0xFFFF0000, r)
    return u2f(r.astype(np.uint32))


def is_bf16(x):
    return bool(np.all((f2u(x) & 0xFFFF) == 0))


def e4m3_lut():
    lut = np.zeros(256, np.float32)
    for b in range(256):
        s = -1.0 if (b >> 7) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0xF and m == 7:
            lut[b] = np.nan
        elif e == 0:
            lut[b] = s * (m / 8.0) * (2.0 ** -6)
        else:
            lut[b] = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return lut


E4M3_LUT = e4m3_lut()


def tile_faces_32(t):
    """[32, 32] -> [64, 16] face order (TL, TR, BL, BR)."""
    return t.reshape(2, 16, 2, 16).transpose(0, 2, 1, 3).reshape(64, 16)


def bf16_tile32_u32(t):
    """[32, 32] bf16-valued float32 -> [512] uint32 (2048 B tile in face order)."""
    f = tile_faces_32(np.asarray(t, np.float32))
    u16 = (f2u(f) >> 16).astype(np.uint16)
    return np.ascontiguousarray(u16).view(np.uint32).ravel()


def bf16_row_u32(row):
    """[32] bf16-valued float32 -> [16] uint32 (64 B [1x32] tile: face 0 row 0 = cols 0..15, face 1 row 0 = cols 16..31)."""
    u16 = (f2u(np.asarray(row, np.float32).reshape(32)) >> 16).astype(np.uint16)
    return np.ascontiguousarray(u16).view(np.uint32).ravel()


def u32_to_bf16_row(u32_16):
    u16 = np.ascontiguousarray(u32_16, np.uint32).view(np.uint16)[:32]
    return u2f(u16.astype(np.uint32) << 16)


def f32_row_u32(row):
    """[32] float32 -> [32] uint32 (128 B [1x32] tile)."""
    return f2u(np.asarray(row, np.float32).reshape(32)).ravel().copy()


def u32_to_f32_row(u32_32):
    return u2f(np.ascontiguousarray(u32_32, np.uint32)[:32]).copy()


# ----------------------------------------------------------------------------------------------- whemu loader
_W = None


def _whemu():
    """Committed mk/tests/whemu.py at HEAD (T093/T114)."""
    global _W
    if _W is not None:
        return _W
    import types
    path = os.path.join(MK, "tests", "whemu.py")
    live = open(path).read()
    try:
        src = subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "show", "HEAD:mk/tests/whemu.py"],
                             capture_output=True, text=True, check=True, timeout=30).stdout
    except Exception:
        src = live
    mod = types.ModuleType("whemu_committed")
    mod.__file__ = path
    exec(compile(src, path, "exec"), mod.__dict__)
    mod.SHA = hashlib.sha256(src.encode()).hexdigest()[:12]
    mod.LIVE_SHA = hashlib.sha256(live.encode()).hexdigest()[:12]
    assert mod.DST_FP32_RULE in ("v2", "v3") and mod.DST_BF16_RULE in ("v2", "v3")
    _W = mod
    return mod


# ----------------------------------------------------------------------------------------------- MX store & synthetic
_F03_HDR_CACHE = {}
_F03_SH_LAYER_CACHE = {}
_F03_ST = None


def read_f03_shard(layer, expert, chip):
    path = os.path.join(STORE_TINY, f"L{layer:02d}.mx")
    fd = os.open(path, os.O_RDONLY)
    try:
        if layer not in _F03_HDR_CACHE:
            hb = int(np.frombuffer(os.pread(fd, 16, 0), "<u4")[3])
            h = MXF.parse_header(os.pread(fd, hb, 0))
            assert h["header_crc_ok"] == 1 and h["tile_table_sha_ok"] == 1
            _F03_HDR_CACHE[layer] = h
        h = _F03_HDR_CACHE[layer]
        off = h["header_bytes"] + expert * h["record_bytes"] + chip * h["shard_bytes"]
        sh = np.frombuffer(os.pread(fd, h["shard_bytes"], off), np.uint8)
    finally:
        os.close(fd)
    assert zlib.crc32(sh) == int(h["shard_crcs"][expert, chip])
    return h, sh.reshape(h["pages_per_shard"], MXF.PAGE_BYTES).copy()


def read_f03_shared_expert(layer, chip, J=2, D=8):
    """Read shared_experts.(w1, w2, w3) from f03 tiny checkpoint for chip shard `chip` (Ic = J*32, dim = D*32).
    Returns dict(w1=[Ic, dim], w3=[Ic, dim], w2=[dim, Ic]) as exact bf16-valued float32 arrays."""
    global _F03_ST
    if layer not in _F03_SH_LAYER_CACHE:
        import rio
        if _F03_ST is None:
            _F03_ST = rio.SafeTensors(CKPT_TINY)
        lay_mats = {}
        for m in ("w1", "w2", "w3"):
            wb, _, wsh = _F03_ST.raw(f"layers.{layer}.ffn.shared_experts.{m}.weight")
            sb, _, ssh = _F03_ST.raw(f"layers.{layer}.ffn.shared_experts.{m}.scale")
            wf = E4M3_LUT[wb.reshape(wsh)]
            sf = np.ldexp(np.float32(1.0), sb.reshape(ssh).astype(np.int32) - 127)
            s_full = np.repeat(np.repeat(sf, 32, axis=0), 32, axis=1)
            mat = (wf * s_full).astype(np.float32)
            assert is_bf16(mat), f"shared {m} not exact bf16"
            lay_mats[m] = mat
        _F03_SH_LAYER_CACHE[layer] = lay_mats
    Ic = J * 32
    lay_mats = _F03_SH_LAYER_CACHE[layer]
    return {
        "w1": lay_mats["w1"][chip * Ic:(chip + 1) * Ic, :].copy(),
        "w3": lay_mats["w3"][chip * Ic:(chip + 1) * Ic, :].copy(),
        "w2": lay_mats["w2"][:, chip * Ic:(chip + 1) * Ic].copy(),
    }


def syn_mx_shard(rng, J, D, zero_frac=0.08, neg0=True):
    """Build one synthetic MX expert shard: canonical tile sequence [(w1, j, kt), (w3, j, kt) for j in J, then
    (w2, n, kt) for n in D], packed into P = ceil(3*J*D / 8) pages of 4352 B. Includes planted all-zero face rows
    (+0 and -0 nibbles) and varied E8M0 scales in [116, 124]."""
    T = 3 * J * D
    P = (T + 7) // 8
    codes = rng.integers(0, 16 if neg0 else 8, size=(T, 64, 16), dtype=np.uint8)
    if not neg0:
        signs = rng.integers(0, 2, size=(T, 64, 16), dtype=np.uint8)
        codes = np.where((codes == 0) & (signs == 1), 0, codes | (signs << 3)).astype(np.uint8)
    # Plant all-zero face rows (+0, -0, mixed)
    for t in range(T):
        for fr in range(64):
            if rng.random() < zero_frac:
                mode = (t + fr) % 3
                if mode == 0:
                    codes[t, fr] = 0
                elif mode == 1:
                    codes[t, fr] = 8 if neg0 else 0
                else:
                    codes[t, fr] = np.where(rng.integers(0, 2, 16) == 0, 0, 8 if neg0 else 0).astype(np.uint8)
    nib = ((codes[:, :, 0::2] & 0x0F) | ((codes[:, :, 1::2] & 0x0F) << 4)).astype(np.uint8).reshape(T, 512)
    sc = rng.integers(116, 125, size=(T, 32), dtype=np.uint8)
    # Pad to P * 8 tiles
    nib_pad = np.zeros((P * 8, 512), np.uint8)
    sc_pad = np.full((P * 8, 32), 120, np.uint8)
    nib_pad[:T] = nib
    sc_pad[:T] = sc
    pages = np.empty((P, MXF.PAGE_BYTES), np.uint8)
    pages[:, :MXF.PAGE_NIB_BYTES] = nib_pad.reshape(P, MXF.PAGE_NIB_BYTES)
    pages[:, MXF.PAGE_NIB_BYTES:] = sc_pad.reshape(P, 8 * 32)
    seq = []
    for j in range(J):
        seq += [(0, j, kt) for kt in range(D)]
        seq += [(1, j, kt) for kt in range(D)]
    for n in range(D):
        seq += [(2, n, kt) for kt in range(J)]
    return pages, np.array(seq, np.int32)


def syn_shared_bf16(rng, J, D):
    """Synthetic FP8xE8M0-image bf16 weights for the shared expert."""
    Ic, dim = J * 32, D * 32
    out = {}
    for m, sh in (("w1", (Ic, dim)), ("w3", (Ic, dim)), ("w2", (dim, Ic))):
        codes = rng.integers(0, 256, size=sh, dtype=np.uint8)
        codes = np.where((codes & 0x7F) == 0x7F, codes & 0xF8, codes)  # avoid E4M3 NaN 0x7F/0xFF
        wf = E4M3_LUT[codes]
        sc = rng.integers(116, 124, size=(sh[0] // 32, sh[1] // 32), dtype=np.int32)
        s_full = np.repeat(np.repeat(np.ldexp(np.float32(1.0), sc - 127), 32, axis=0), 32, axis=1)
        mat = (wf * s_full).astype(np.float32)
        assert is_bf16(mat)
        out[m] = mat
    return out


def runs_of(refs):
    out = []
    for p, s in refs:
        if out and out[-1][0] == p and out[-1][1] + out[-1][2] == s:
            out[-1][2] += 1
        else:
            out.append([p, s, 1])
    return [tuple(r) for r in out]


# ----------------------------------------------------------------------------------------------- inputs & schedule
def case_seed(*parts):
    return int(hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def make_inputs(case):
    """Build deterministic inputs for one MOE_TP test case."""
    rng = np.random.default_rng(case_seed(case.get("seed_key", case["id"])))
    U_units = int(case.get("u_units", 2))
    J = int(case.get("J", 2))
    D = int(case.get("D", 8))
    N_G = U_units * J
    assert N_G % 2 == 0, f"N_G={N_G} must be even for G:D = 2:1"
    N_D = N_G // 2
    assert D % N_D == 0, f"D={D} must be divisible by N_D={N_D}"
    N_d = D // N_D
    C_tok = int(case.get("C", 32))
    E_routed = int(case.get("E_routed", 4))
    K_top = int(case.get("K_top", 2))
    has_shared = bool(case.get("has_shared", True))
    sh_mode = int(case.get("sh_mode", 1))   # 1 = bf16 (FP8-image), 0 = MX
    gen = case.get("gen", "normal")
    db = int(case.get("db", 4))

    dim, Ic = D * 32, J * 32

    # 1. Activations x_all [C_tok, dim] (bf16-valued float32) and initial accumulator acc_init [C_tok, dim] (fp32)
    if case.get("src") == "f03_tf":
        z = np.load(os.path.join(TF_TINY, f"prefill_L{case['layer']}.npz"))
        x_full = z["ffn_in"][0].astype(np.float32)
        C_tok = min(C_tok, x_full.shape[0])
        x_all = bf16_rne(x_full[:C_tok, :dim])
    else:
        x_raw = rng.standard_normal((C_tok, dim)).astype(np.float32)
        if gen == "wide":
            x_raw = x_raw * np.exp2(rng.integers(-6, 12, size=(C_tok, dim))).astype(np.float32)
        x_all = bf16_rne(x_raw)

    if case.get("acc_zero", False):
        acc_init = np.zeros((C_tok, dim), np.float32)
    else:
        acc_init = (rng.standard_normal((C_tok, dim)) * 0.25).astype(np.float32)

    # 2. Routing table: routes_idx [C_tok, K_top] (distinct expert ids in 0..E_routed-1 per token),
    #    routes_w [C_tok, K_top] (fp32 routing weights)
    routes_idx = np.zeros((C_tok, K_top), np.int32)
    routes_w = np.zeros((C_tok, K_top), np.float32)
    hot_e = case.get("hot_expert", None)
    hot_frac = float(case.get("hot_frac", 0.90))
    empty_experts = set(case.get("empty_experts", []))
    avail = [e for e in range(E_routed) if e not in empty_experts]
    assert len(avail) >= K_top

    if case.get("src") == "f03_tf" and hot_e is None:
        z = np.load(os.path.join(TF_TINY, f"prefill_L{case['layer']}.npz"))
        g_idx = z["gate_idx"][:C_tok]
        g_w = z["gate_w"][:C_tok]
        for t in range(C_tok):
            picked = []
            for k in range(g_idx.shape[1]):
                eid = int(g_idx[t, k]) % E_routed
                if eid not in empty_experts and eid not in picked:
                    picked.append((eid, float(g_w[t, k])))
                if len(picked) == K_top:
                    break
            while len(picked) < K_top:
                for eid in avail:
                    if eid not in [p[0] for p in picked]:
                        picked.append((eid, 0.25))
                        break
            for k, (eid, wv) in enumerate(picked):
                routes_idx[t, k] = eid
                routes_w[t, k] = np.float32(wv)
    else:
        n_hot = int(np.ceil(hot_frac * C_tok)) if hot_e is not None else 0
        hot_tokens = set(range(n_hot)) if hot_e is not None else set()
        # Ensure single-token expert if requested
        single_e = case.get("single_tok_expert", None)
        for t in range(C_tok):
            chosen = []
            if t in hot_tokens and hot_e not in empty_experts:
                chosen.append(int(hot_e))
            if single_e is not None and t == C_tok - 1 and single_e not in chosen:
                chosen.append(int(single_e))
            pool = [e for e in avail if e not in chosen and (e != single_e or t == C_tok - 1)]
            rng.shuffle(pool)
            while len(chosen) < K_top:
                chosen.append(int(pool.pop()))
            rng.shuffle(chosen)
            routes_idx[t] = chosen
            raw_w = rng.uniform(0.1, 1.0, size=K_top).astype(np.float32)
            raw_w = (raw_w / raw_w.sum() * np.float32(1.5)).astype(np.float32)
            routes_w[t] = raw_w

    # Optional token row permutation (ROWPERM test)
    perm = None
    if case.get("rowperm", False):
        perm_rng = np.random.default_rng(case_seed(case["id"], "rowperm"))
        perm = perm_rng.permutation(C_tok).astype(np.int32)
        x_all = np.ascontiguousarray(x_all[perm])
        acc_init = np.ascontiguousarray(acc_init[perm])
        routes_idx = np.ascontiguousarray(routes_idx[perm])
        routes_w = np.ascontiguousarray(routes_w[perm])

    # 3. Expert weights (routed experts 0..E_routed-1 in MX format; shared expert in bf16 or MX)
    mx_pages_list = []
    exp_meta = []
    page_cursor = 0
    layer = int(case.get("layer", 0))
    chip = int(case.get("chip", 0))
    e_base = int(case.get("e_base", 0))

    for e in range(E_routed):
        if case.get("weights", "f03") == "f03" and J == 2 and D == 8:
            h, pages = read_f03_shard(layer, (e_base + e) % 32, chip)
            seq = h["tile_table"]
        else:
            pages, seq = syn_mx_shard(rng, J, D)
        tm = {tuple(int(v) for v in t): (page_cursor + i // 8, i % 8) for i, t in enumerate(seq)}
        nib, sc = MXF.Layout(D * 32, J * 32 * 8, 1, 1, seq=seq).shard_tiles(pages.reshape(-1), 0)
        f32_tiles = MXF.mx_tiles_to_f32(nib, sc)
        # Reconstruct [Ic, dim] w1, w3 and [dim, Ic] w2
        w1 = np.zeros((Ic, dim), np.float32)
        w3 = np.zeros((Ic, dim), np.float32)
        w2 = np.zeros((dim, Ic), np.float32)
        for i, (m_id, n_i, kt_i) in enumerate(seq):
            if m_id == 0:
                w1[32 * n_i:32 * (n_i + 1), 32 * kt_i:32 * (kt_i + 1)] = f32_tiles[i]
            elif m_id == 1:
                w3[32 * n_i:32 * (n_i + 1), 32 * kt_i:32 * (kt_i + 1)] = f32_tiles[i]
            else:
                w2[32 * n_i:32 * (n_i + 1), 32 * kt_i:32 * (kt_i + 1)] = f32_tiles[i]
        zr = int((MXF.face_row_exponents(np.ascontiguousarray(nib).view(np.uint64).reshape(-1, 64)) == 0).sum())
        mx_pages_list.append(pages)
        page_cursor += pages.shape[0]
        exp_meta.append(dict(id=e, routed=1, w_mode=0, tm=tm, w1=w1, w3=w3, w2=w2, zero_face_rows=zr))

    sh_tiles_u32 = []
    if has_shared:
        if sh_mode == 1:
            sh = (read_f03_shared_expert(layer, chip, J, D)
                  if (case.get("weights", "f03") == "f03" and J == 2 and D == 8)
                  else syn_shared_bf16(rng, J, D))
            sh_map = {}
            t_cur = 0
            for j in range(J):
                sh_map[("w13", j)] = t_cur
                for kt in range(D):
                    sh_tiles_u32.append(bf16_tile32_u32(sh["w1"][32 * j:32 * (j + 1), 32 * kt:32 * (kt + 1)]))
                    t_cur += 1
                for kt in range(D):
                    sh_tiles_u32.append(bf16_tile32_u32(sh["w3"][32 * j:32 * (j + 1), 32 * kt:32 * (kt + 1)]))
                    t_cur += 1
            for d in range(N_D):
                sh_map[("w2", d)] = t_cur
                for n in range(N_d):
                    row_tile = d * N_d + n
                    for kt in range(J):
                        sh_tiles_u32.append(bf16_tile32_u32(
                            sh["w2"][32 * row_tile:32 * (row_tile + 1), 32 * kt:32 * (kt + 1)]))
                        t_cur += 1
            exp_meta.append(dict(id=E_routed, routed=0, w_mode=1, sh_map=sh_map, w1=sh["w1"], w3=sh["w3"], w2=sh["w2"],
                                 zero_face_rows=0))
        else:
            pages, seq = syn_mx_shard(rng, J, D)
            tm = {tuple(int(v) for v in t): (page_cursor + i // 8, i % 8) for i, t in enumerate(seq)}
            nib, sc = MXF.Layout(D * 32, J * 32 * 8, 1, 1, seq=seq).shard_tiles(pages.reshape(-1), 0)
            f32_tiles = MXF.mx_tiles_to_f32(nib, sc)
            w1 = np.zeros((Ic, dim), np.float32)
            w3 = np.zeros((Ic, dim), np.float32)
            w2 = np.zeros((dim, Ic), np.float32)
            for i, (m_id, n_i, kt_i) in enumerate(seq):
                if m_id == 0:
                    w1[32 * n_i:32 * (n_i + 1), 32 * kt_i:32 * (kt_i + 1)] = f32_tiles[i]
                elif m_id == 1:
                    w3[32 * n_i:32 * (n_i + 1), 32 * kt_i:32 * (kt_i + 1)] = f32_tiles[i]
                else:
                    w2[32 * n_i:32 * (n_i + 1), 32 * kt_i:32 * (kt_i + 1)] = f32_tiles[i]
            mx_pages_list.append(pages)
            page_cursor += pages.shape[0]
            exp_meta.append(dict(id=E_routed, routed=0, w_mode=0, tm=tm, w1=w1, w3=w3, w2=w2, zero_face_rows=0))

    mx_pages = np.concatenate(mx_pages_list, axis=0) if mx_pages_list else np.zeros((1, MXF.PAGE_BYTES), np.uint8)
    sh_buf = np.stack(sh_tiles_u32, axis=0) if sh_tiles_u32 else np.zeros((1, 512), np.uint32)

    return dict(
        case=case, U_units=U_units, J=J, D=D, N_G=N_G, N_D=N_D, N_d=N_d, N_TOT=N_G + N_D,
        C_tok=C_tok, E_routed=E_routed, K_top=K_top, has_shared=has_shared, include_shared=has_shared,
        sh_mode=sh_mode, db=db,
        x_all=x_all, acc_init=acc_init, routes_idx=routes_idx, routes_w=routes_w, perm=perm,
        mx_pages=mx_pages, sh_buf=sh_buf, experts=exp_meta,
    )


def make_synthetic_case(case):
    """Build a full-width MoE prefill benchmark input descriptor (or delegate to make_inputs for V/S cases)."""
    if "T" in case and "top_k" in case and ("C" not in case or case.get("bench_mode")):
        T = int(case.get("T", 512))
        E = int(case.get("E", 384))
        K = int(case.get("K", 5120))
        N = int(case.get("N", 288))
        top_k = int(case.get("top_k", 6))
        include_shared = bool(case.get("include_shared", True))
        return dict(
            case=case, id=case.get("id", "moe_bench"), bench_mode=True,
            T=T, E=E, K=K, N=N, top_k=top_k,
            routing=case.get("routing", "balanced"),
            include_shared=include_shared, has_shared=include_shared,
            seed=int(case.get("seed", 502)),
        )
    return make_inputs(case)


def build_schedule(inp):
    if inp.get("bench_mode"):
        T = int(inp["T"])
        top_k = int(inp["top_k"])
        return dict(
            bench_mode=True,
            total_assignments=T * top_k,
            T=T, E=int(inp["E"]), K=int(inp["K"]), N=int(inp["N"]),
            top_k=top_k, include_shared=bool(inp["include_shared"]),
            subblock_rt_ct=[2, 2],
        )
    """Counting sort of routes -> per-expert token lists in ascending token index order, static partition across
    U_units lockstep G-units, and per-core L1 schedule words (OFF_SCHED)."""
    U_units, J, D, N_G, N_D, N_d, N_TOT = (
        inp["U_units"], inp["J"], inp["D"], inp["N_G"], inp["N_D"], inp["N_d"], inp["N_TOT"])
    C_tok = inp["C_tok"]
    routes_idx, routes_w = inp["routes_idx"], inp["routes_w"]
    experts = inp["experts"]
    n_exp = len(experts)

    exp_tokens = []   # list of lists of (tok_id, w_float, w_bits)
    exp_parts = []    # list of [U_units] lists of (tok_id, w_float, w_bits, dump_idx_base)
    dump_counter = 0  # counts (token_visit * J); each visit reserves J dump slots (one per j in 0..J-1)

    for em in experts:
        if em["routed"]:
            eid = em["id"]
            toks = []
            # Counting sort in ascending token index t = 0 .. C_tok - 1
            for t in range(C_tok):
                for k in range(inp["K_top"]):
                    if int(routes_idx[t, k]) == eid:
                        wv = np.float32(routes_w[t, k])
                        wb = int(f2u(wv).ravel()[0])
                        toks.append((t, float(wv), wb))
                        break
        else:
            toks = [(t, 1.0, 0x3F800000) for t in range(C_tok)]
        exp_tokens.append(toks)
        n_e = len(toks)
        parts = []
        for u in range(U_units):
            # Static contiguous partition of tok_e[0 .. n_e - 1] across U_units units
            t0 = (n_e * u) // U_units
            t1 = (n_e * (u + 1)) // U_units
            u_list = []
            for idx in range(t0, t1):
                t, wv, wb = toks[idx]
                u_list.append((t, wv, wb, dump_counter))
                dump_counter += J
            parts.append(u_list)
        exp_parts.append(parts)

    # Build per-core schedule words [N_TOT, MAX_WORDS]
    sched_per_core = []
    for c in range(N_TOT):
        role = C["ROLE_G"] if c < N_G else C["ROLE_D"]
        u = (c // J) if role == C["ROLE_G"] else (c - N_G)
        j = (c % J) if role == C["ROLE_G"] else N_d

        # First pass: build main schedule words and collect MX run tables to append at the end
        words = [n_exp, 0, 0, 0]
        run_tables = []   # list of (header_word_idx, run_words_list)

        for e_idx, em in enumerate(experts):
            parts = exp_parts[e_idx]
            n_steps = max(len(p) for p in parts)
            w_mode = em["w_mode"]
            routed = em["routed"]

            if role == C["ROLE_G"]:
                my_toks = parts[u]
                n_tok = len(my_toks)
                if w_mode == 0 and n_steps > 0:
                    refs = ([em["tm"][(0, j, kt)] for kt in range(D)] +
                            [em["tm"][(1, j, kt)] for kt in range(D)])
                    rs = runs_of(refs)
                    rwords = [len(rs)] + [(p << 8) | (s0 << 4) | cnt for p, s0, cnt in rs]
                    while len(rwords) % 4 != 0:
                        rwords.append(0)
                    w_arg = 0   # patched below
                    run_tables.append((len(words) + 4, rwords))
                elif w_mode == 1 and n_steps > 0:
                    w_arg = em["sh_map"][("w13", j)]
                else:
                    w_arg = 0
                words += [em["id"], routed, w_mode, n_steps, w_arg, n_tok, 0, 0]
                for (tok, _wv, wb, dbase) in my_toks:
                    words += [tok, wb, dbase + j, 0]
            else:
                d = u
                # D-core processes step s = 0..n_steps-1; inside step s, units u_src = 0..U_units-1 that have s < len(parts[u_src])
                d_toks = []
                for s in range(n_steps):
                    for u_src in range(U_units):
                        if s < len(parts[u_src]):
                            tok, _wv, _wb, _dbase = parts[u_src][s]
                            d_toks.append((tok, u_src))
                n_tok = len(d_toks)
                if w_mode == 0 and n_steps > 0:
                    refs = [em["tm"][(2, d * N_d + n, kt)] for n in range(N_d) for kt in range(J)]
                    rs = runs_of(refs)
                    rwords = [len(rs)] + [(p << 8) | (s0 << 4) | cnt for p, s0, cnt in rs]
                    while len(rwords) % 4 != 0:
                        rwords.append(0)
                    w_arg = 0
                    run_tables.append((len(words) + 4, rwords))
                elif w_mode == 1 and n_steps > 0:
                    w_arg = em["sh_map"][("w2", d)]
                else:
                    w_arg = 0
                words += [em["id"], routed, w_mode, n_steps, w_arg, n_tok, 0, 0]
                for (tok, u_src) in d_toks:
                    words += [tok, u_src, 0, 0]

        for hdr_idx, rwords in run_tables:
            words[hdr_idx] = len(words)
            words += rwords
        assert len(words) * 4 <= C["SZ_SCHED"], (c, len(words) * 4, C["SZ_SCHED"])
        sched_per_core.append(np.array(words, dtype=np.uint32))

    total_assignments = int(sum(len(exp_tokens[i]) for i, em in enumerate(experts) if em["routed"]))
    return dict(exp_tokens=exp_tokens, exp_parts=exp_parts, total_dump_slots=max(1, dump_counter),
                total_assignments=total_assignments, sched_per_core=sched_per_core)


# ----------------------------------------------------------------------------------------------- whemu bit golden & ref
def swiglu_whemu(W, g, u, w_bits=None, no_gu_rne=False):
    """Exact mirror of moe_swiglu_vec in moe_tp.cpp using whemu SFPU primitives."""
    f32 = np.float32
    g = W.ftz(np.asarray(g, f32))
    u = W.ftz(np.asarray(u, f32))
    if no_gu_rne:
        gb, ub = g.copy(), u.copy()
    else:
        gb, ub = W.ftz(W.bf16_rne(g)), W.ftz(W.bf16_rne(u))
    gg = np.minimum(gb, f32(10.0))
    uu = np.minimum(np.maximum(ub, f32(-10.0)), f32(10.0))
    sig = W.ftz(W.sfpu.sigmoid(gg))
    sl = W.ftz(W.sfpu.mul(gg, sig))
    h = W.ftz(W.sfpu.mul(sl, uu))
    if w_bits is not None:
        w = u2f(np.array([w_bits], np.uint32))[0]
        h = W.ftz(W.sfpu.mul(h, w))
    hb = W.ftz(W.bf16_rne(h))
    return hb, gb, ub


def golden(inp, sched, W=None, no_gu_rne=False):
    """Replay every G-core and D-core step in whemu (HiFi3 matmul_dst with fp32 Dst + SFPU SwiGLU)."""
    W = W or _whemu()
    J, D = inp["J"], inp["D"]
    acc = inp["acc_init"].copy().astype(np.float32)
    n_slots = sched["total_dump_slots"]
    dump_gb = np.zeros((n_slots, 32), np.float32)
    dump_ub = np.zeros((n_slots, 32), np.float32)
    dump_hb = np.zeros((n_slots, 32), np.float32)

    for e_idx, em in enumerate(inp["experts"]):
        w1, w3, w2 = em["w1"], em["w3"], em["w2"]
        routed = bool(em["routed"])
        for u_list in sched["exp_parts"][e_idx]:
            for (tok, _wv, wb, dbase) in u_list:
                x_row = inp["x_all"][tok:tok + 1]   # [1, dim]
                h_full = np.zeros((1, J * 32), np.float32)
                for j in range(J):
                    w1_j = np.ascontiguousarray(w1[32 * j:32 * (j + 1), :].T)   # [dim, 32]
                    w3_j = np.ascontiguousarray(w3[32 * j:32 * (j + 1), :].T)   # [dim, 32]
                    g_j = W.matmul_dst(x_row, w1_j, "HiFi3", "fp32")[0]
                    u_j = W.matmul_dst(x_row, w3_j, "HiFi3", "fp32")[0]
                    hb_j, gb_j, ub_j = swiglu_whemu(W, g_j, u_j, wb if routed else None, no_gu_rne=no_gu_rne)
                    dump_gb[dbase + j] = gb_j
                    dump_ub[dbase + j] = ub_j
                    dump_hb[dbase + j] = hb_j
                    h_full[0, 32 * j:32 * (j + 1)] = hb_j
                # D-cores: reload acc[tok, :] into Dst via u2d, then accumulate h_full @ w2^T onto Dst
                for n in range(D):
                    w2_n = np.ascontiguousarray(w2[32 * n:32 * (n + 1), :].T)   # [Ic, 32]
                    acc_slice = acc[tok:tok + 1, 32 * n:32 * (n + 1)]
                    acc[tok:tok + 1, 32 * n:32 * (n + 1)] = W.matmul_dst(
                        h_full, w2_n, "HiFi3", "fp32", dest0=acc_slice)

    return dict(acc=acc, dump_gb=dump_gb, dump_ub=dump_ub, dump_hb=dump_hb)


def reference(inp, sched):
    """Semantic float64/float32 reference (Expert.forward M:843-851)."""
    f32 = np.float32
    acc = inp["acc_init"].copy().astype(f32)
    for e_idx, em in enumerate(inp["experts"]):
        w1 = em["w1"].astype(np.float64)
        w3 = em["w3"].astype(np.float64)
        w2 = em["w2"].astype(np.float64)
        routed = bool(em["routed"])
        for (tok, wv, _wb) in sched["exp_tokens"][e_idx]:
            x = inp["x_all"][tok].astype(np.float64)
            g = bf16_rne((x @ w1.T).astype(f32))
            u = bf16_rne((x @ w3.T).astype(f32))
            g = np.minimum(g, f32(10.0))
            u = np.clip(u, f32(-10.0), f32(10.0))
            sl = (g / (f32(1.0) + np.exp(-g.astype(np.float64)).astype(f32))).astype(f32)
            h = (sl * u).astype(f32)
            if routed:
                h = (h * f32(wv)).astype(f32)
            hb = bf16_rne(h)
            y = bf16_rne((hb.astype(np.float64) @ w2.T).astype(f32))
            acc[tok] = (acc[tok] + y).astype(f32)
    return acc


def gmoe_reference(inp, sched, dev_dump=None):
    """Host fp32 reference of the same quantized inputs on the case routes (G-MOE gate reference)."""
    f32 = np.float32
    acc = inp["acc_init"].copy().astype(f32)
    for e_idx, em in enumerate(inp["experts"]):
        w1 = em["w1"].astype(np.float64)
        w3 = em["w3"].astype(np.float64)
        w2 = em["w2"].astype(np.float64)
        routed = bool(em["routed"])
        for u_list in sched["exp_parts"][e_idx]:
            for (tok, wv, _wb, dbase) in u_list:
                if dev_dump is not None:
                    gb = np.concatenate([dev_dump["dump_gb"][dbase + j] for j in range(inp["J"])]).astype(f32)
                    ub = np.concatenate([dev_dump["dump_ub"][dbase + j] for j in range(inp["J"])]).astype(f32)
                else:
                    x = inp["x_all"][tok].astype(np.float64)
                    gb = bf16_rne((x @ w1.T).astype(f32))
                    ub = bf16_rne((x @ w3.T).astype(f32))
                gg = np.minimum(gb, f32(10.0))
                uu = np.clip(ub, f32(-10.0), f32(10.0))
                sl = (gg / (f32(1.0) + np.exp(-gg.astype(np.float64)).astype(f32))).astype(f32)
                h = (sl * uu).astype(f32)
                if routed:
                    h = (h * f32(wv)).astype(f32)
                hb = bf16_rne(h)
                y = (hb.astype(np.float64) @ w2.T).astype(f32)
                acc[tok] = (acc[tok] + y).astype(f32)
    return acc


def row_rel_l2_vec(a, b):
    """Per-row relative L2 error vector ||a[t] - b[t]||_2 / ||b[t]||_2."""
    a64 = np.asarray(a, np.float64)
    b64 = np.asarray(b, np.float64)
    diff = np.linalg.norm(a64 - b64, axis=-1)
    den = np.maximum(np.linalg.norm(b64, axis=-1), 1e-12)
    return diff / den


def rel_l2(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    nb = np.linalg.norm(b)
    d = np.linalg.norm(a - b)
    return float(d / nb) if nb > 0 else float(d)


# ----------------------------------------------------------------------------------------------- device rig (ttnn)
class MoeTpRig:
    """Runs MOE_TP cases on a 1x1 or 1x8 mesh (sim or cards) and full-width subblock (rt=2, ct=2) benchmarks."""

    def __init__(self, ttnn, mesh, flavour=None, deadman=None):
        if flavour is None:
            flavour = "sim" if os.environ.get("MK_SIM") == "1" else "cards"
        if deadman is None:
            deadman = 8_000_000 if flavour == "sim" else 500_000_000
        self.ttnn, self.mesh = ttnn, mesh
        self.dev = int(mesh.get_device_ids()[0])
        self.flavour = flavour
        self.deadman = deadman
        self.layout = cb_layout()
        self.epoch = 0
        self._bench_cache = None

    def close_bench(self):
        if self._bench_cache is not None:
            a_t, b_t, c_t, _pc, _ckc = self._bench_cache
            for t in (a_t, b_t, c_t):
                try:
                    self.ttnn.deallocate(t)
                except Exception:
                    pass
            self._bench_cache = None

    def _run_bench(self, inp, sched, iters):
        ttnn = self.ttnn
        import torch
        if self._bench_cache is None:
            try:
                self.mesh.enable_program_cache()
            except Exception:
                pass
            # Full-width MoE sub-chunk (T=512, top_k=6 + shared -> 3584 token-expert rows = 112 tile rows, K=5120 = 160 tiles)
            # Timed on 56 matmul cores (7x8 grid) with G-core subblock (rt=2, ct=2) in 4-tile fp32 half-sync Dest.
            M_bench, K_bench, N_bench = 3584, 5120, 896
            grid_x, grid_y = 7, 8
            per_core_M = (M_bench // 32) // grid_y   # 112 // 8 = 14 (divisible by rt=2)
            per_core_N = (N_bench // 32) // grid_x   # 28 // 7 = 4 (divisible by ct=2)
            a_t = ttnn.from_torch(
                torch.randn((1, 1, M_bench, K_bench), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            b_t = ttnn.from_torch(
                torch.randn((1, 1, K_bench, N_bench), dtype=torch.bfloat16),
                dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            c_t = ttnn.from_torch(
                torch.zeros((1, 1, M_bench, N_bench), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=(grid_x, grid_y),
                in0_block_w=10,
                out_subblock_h=2,
                out_subblock_w=2,
                per_core_M=per_core_M,
                per_core_N=per_core_N,
                transpose_mcast=False,
                fused_activation=None,
            )
            ckc = ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi3,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=True,
            )
            self._bench_cache = (a_t, b_t, c_t, pc, ckc)
        a_t, b_t, c_t, pc, ckc = self._bench_cache
        ttnn.synchronize_device(self.mesh)
        t0 = time.perf_counter()
        for _ in range(max(1, int(iters))):
            ttnn.matmul(
                a_t, b_t,
                program_config=pc,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dtype=ttnn.bfloat16,
                compute_kernel_config=ckc,
                optional_output_tensor=c_t,
            )
        ttnn.synchronize_device(self.mesh)
        elapsed_s = time.perf_counter() - t0
        return dict(
            elapsed_s=elapsed_s,
            t_run_s=elapsed_s,
            iters=int(iters),
            subblock_rt_ct=[2, 2],
            active_matmul_cores=56,
        )

    def run(self, inp, sched, bench_iters=None):
        if bench_iters is not None or inp.get("bench_mode"):
            return self._run_bench(inp, sched, bench_iters if bench_iters is not None else 1)
        ttnn = self.ttnn
        import torch
        # Clear program cache before each case (T086)
        try:
            self.mesh.disable_and_clear_program_cache()
        except Exception:
            pass

        N_TOT = inp["N_TOT"]
        N_G, N_D = inp["N_G"], inp["N_D"]
        U_units, J, D, N_d = inp["U_units"], inp["J"], inp["D"], inp["N_d"]
        C_tok = inp["C_tok"]
        cs = cells(N_TOT)
        vxy = []
        for x, y in cs:
            v = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            vxy.append((int(v.x), int(v.y)))
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cs])

        # Allocate sharded L1 arena over the N_TOT cores
        mem_arena = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
            ttnn.ShardSpec(crs, [ARENA_BYTES // 1024, 256], ttnn.ShardOrientation.ROW_MAJOR))
        arena = ttnn.allocate_tensor_on_device(
            ttnn.Shape([N_TOT * ARENA_BYTES // 1024, 256]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, mem_arena)
        base = int(arena.buffer_address())

        def wr(c, off, data):
            vx, vy = vxy[c]
            ttnn.cluster.write_to_core(self.dev, vx, vy, base + off, bytes(data))

        def rd(c, off, n):
            vx, vy = vxy[c]
            return bytes(ttnn.cluster.read_from_core(self.dev, vx, vy, base + off, n))

        def dram_u32(arr_2d):
            a = np.ascontiguousarray(arr_2d, np.uint32)
            return ttnn.from_torch(
                torch.from_numpy(a.view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        # DRAM buffers:
        # 1. mx_pages: [P, 1088] uint32 (4352 B per page)
        P_mx = inp["mx_pages"].shape[0]
        t_mx = dram_u32(inp["mx_pages"].view(np.uint32).reshape(P_mx, MXF.PAGE_BYTES // 4))
        # 2. sh_buf: [T_sh, 512] uint32 (2048 B per page)
        t_sh = dram_u32(inp["sh_buf"])
        # 3. x_all: [C_tok * D, 16] uint32 (64 B per [1x32] bf16 tile)
        x_pages = np.stack([bf16_row_u32(inp["x_all"][t, 32 * kt:32 * (kt + 1)])
                            for t in range(C_tok) for kt in range(D)], axis=0)
        t_x = dram_u32(x_pages)
        # 4. acc: [C_tok * D + 2, 32] uint32 (128 B per [1x32] fp32 tile, + 2 poison guard pages)
        acc_pages = np.full((C_tok * D + 2, 32), POISON32, np.uint32)
        for t in range(C_tok):
            for kt in range(D):
                acc_pages[t * D + kt] = f32_row_u32(inp["acc_init"][t, 32 * kt:32 * (kt + 1)])
        t_acc = dram_u32(acc_pages)
        # 5. dump: [3 * total_dump_slots + 2, 32] uint32 (128 B per page: gb, ub, hb + 2 poison guard pages)
        n_slots = sched["total_dump_slots"]
        dump_pages = np.full((3 * n_slots + 2, 32), POISON32, np.uint32)
        t_dump = dram_u32(dump_pages)

        # Initialize L1 arena (poison scratch CBs, upload schedule, zero sync)
        poison = struct.pack("<I", POISON32)
        for c in range(N_TOT):
            for r in self.layout:
                wr(c, r["off"], poison * (r["page"] * r["pages"] // 4))
            wr(c, C["OFF_HLAND"], poison * (C["SZ_HLAND"] // 4))
            wr(c, C["OFF_SCHED"], sched["sched_per_core"][c].tobytes())
            wr(c, C["OFF_SYNC"], b"\0" * C["SZ_SYNC"])

        # CB descriptors
        fmt_map = {
            "bfp4": ttnn.bfloat4_b,
            "bfp8": ttnn.bfloat8_b,
            "bf16": ttnn.bfloat16,
            "fp32": ttnn.float32,
            "u32": ttnn.uint32,
        }
        cbs = []
        for r in self.layout:
            d = ttnn.cb_descriptor_from_sharded_tensor(
                r["cb"], arena, address_offset=r["off"], total_size=r["page"] * r["pages"], core_ranges=crs)
            d.format_descriptors = [ttnn.CBFormatDescriptor(
                buffer_index=r["cb"], data_format=fmt_map[r["fmt"]], page_size=r["page"],
                tile=ttnn.TileDescriptor(*r["tile"]))]
            cbs.append(d)

        cc_modes = [ttnn.UnpackToDestMode.Default] * 64
        for r in self.layout:
            if r["u2d"]:
                cc_modes[r["cb"]] = ttnn.UnpackToDestMode.UnpackToDestFp32

        self.epoch += 1
        skews = inp["case"].get("skews", [0] * N_TOT)
        rts = []
        for c, (x, y) in enumerate(cs):
            role = C["ROLE_G"] if c < N_G else C["ROLE_D"]
            u = (c // J) if role == C["ROLE_G"] else (c - N_G)
            j = (c % J) if role == C["ROLE_G"] else N_d
            a = [0] * C["RT_COUNT"]
            a[C["RT_C"]], a[C["RT_ROLE"]], a[C["RT_U"]], a[C["RT_J"]] = c, role, u, j
            a[C["RT_U_UNITS"]], a[C["RT_J_TILES"]], a[C["RT_D_TILES"]] = U_units, J, D
            a[C["RT_N_G"]], a[C["RT_N_D"]], a[C["RT_EPOCH"]], a[C["RT_ARENA"]] = N_G, N_D, self.epoch, base
            a[C["RT_MX_ADDR"]] = int(t_mx.buffer_address())
            a[C["RT_SH_ADDR"]] = int(t_sh.buffer_address())
            a[C["RT_X_ADDR"]] = int(t_x.buffer_address())
            a[C["RT_ACC_ADDR"]] = int(t_acc.buffer_address())
            a[C["RT_DUMP_ADDR"]] = int(t_dump.buffer_address())
            a[C["RT_DEADMAN"]] = self.deadman
            a[C["RT_SKEW"]] = int(skews[c]) if c < len(skews) else 0
            a[C["RT_DB"]] = inp["db"]
            for i, (vx, vy) in enumerate(vxy):
                a[C["RT_XY0"] + i] = vx | (vy << 16)
            rts.append(((x, y), a))

        def rt_obj():
            rt = ttnn.RuntimeArgs()
            for (x, y), a in rts:
                rt[x][y] = list(a)
            return rt

        defines = [("MK_U2D", "2" if self.flavour == "sim" else "0")]
        for k_def, v_def in inp["case"].get("defines", []):
            defines.append((k_def, v_def))

        dm_ct = []
        for t in (t_mx, t_sh, t_x, t_acc, t_dump):
            dm_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
            fp32_dest_acc_en=True, dst_full_sync_en=False)
        cc.unpack_to_dest_mode = cc_modes

        ks = [
            ttnn.KernelDescriptor(
                kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs, compile_time_args=dm_ct, defines=defines, runtime_args=rt_obj(),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs, compile_time_args=dm_ct, defines=defines, runtime_args=rt_obj(),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs, compile_time_args=[base, C["NP_STAGE"]], defines=defines, runtime_args=[],
                config=cc),
        ]
        pd = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)
        t0 = time.time()
        ttnn.generic_op([t_mx, t_sh, t_x, t_acc, t_dump, arena], pd)
        ttnn.synchronize_device(self.mesh)
        t_run = time.time() - t0

        sync = np.stack([np.frombuffer(rd(c, C["OFF_SYNC"], C["SZ_SYNC"]), np.uint32) for c in range(N_TOT)])
        acc_raw = ttnn.to_torch(t_acc).numpy().view(np.uint32).reshape(C_tok * D + 2, 32)
        dump_raw = ttnn.to_torch(t_dump).numpy().view(np.uint32).reshape(3 * n_slots + 2, 32)

        acc_out = np.zeros((C_tok, D * 32), np.float32)
        for t in range(C_tok):
            for kt in range(D):
                acc_out[t, 32 * kt:32 * (kt + 1)] = u32_to_f32_row(acc_raw[t * D + kt])
        acc_guard_ok = int(np.all(acc_raw[C_tok * D:] == POISON32))

        dump_gb = np.zeros((n_slots, 32), np.float32)
        dump_ub = np.zeros((n_slots, 32), np.float32)
        dump_hb = np.zeros((n_slots, 32), np.float32)
        for s in range(n_slots):
            dump_gb[s] = u32_to_f32_row(dump_raw[3 * s + 0])
            dump_ub[s] = u32_to_f32_row(dump_raw[3 * s + 1])
            dump_hb[s] = u32_to_bf16_row(dump_raw[3 * s + 2, :16])
        dump_guard_ok = int(np.all(dump_raw[3 * n_slots:] == POISON32) and
                            np.all(dump_raw[:3 * n_slots:3, :] != POISON32) if sched["total_dump_slots"] > 1 else 1)

        for tensor in (t_mx, t_sh, t_x, t_acc, t_dump, arena):
            try:
                ttnn.deallocate(tensor)
            except Exception:
                pass

        return dict(
            t_run_s=round(t_run, 3), epoch=self.epoch, sync=sync,
            acc=acc_out, dump_gb=dump_gb, dump_ub=dump_ub, dump_hb=dump_hb,
            acc_guard_ok=acc_guard_ok, dump_guard_ok=dump_guard_ok,
        )
