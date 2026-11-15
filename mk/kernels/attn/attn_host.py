"""mk41 decode attention block (stage k10_attn_sim): host side.

  * consts()              parses mk/kernels/attn/attn_common.hpp (single source of truth for CB ids, arena offsets,
                          sync words, runtime-arg slots)
  * cells()               the 20 A cells of the c04 plan (chip coord 1, as k01) in core-index order
  * make_inputs(case)     deterministic per-case inputs (F1 fixture slices or synthetic), host-side float32 arrays that
                          hold bf16 values where the device sees bf16
  * golden(inp)           whemu bit model of EVERY device step (mk/tests/whemu.py: matmul_dst = the measured FPU
                          datapath, sfpu.* = bit-perfect SFPMAD / the extracted exp program, packer RNA), returning the
                          same intermediates the device leaves in L1
  * reference(inp)        the semantic function in float64/float32 (F9a of mk/fixtures/c02_shims.py: two-pass global
                          max, P -> bf16 ties-away, fp32 denominator incl. sink, o -> bf16 RNE, inverse RoPE in fp32 with
                          torch's non-fused complex multiply, -> bf16 RNE): tolerance checks only, never bit gates
  * AttnRig               the ttnn side: arena tensor + program descriptor on the 20 cells, per-case upload, launch,
                          readback (runs inside the sim container; imports ttnn lazily)
"""
import json
import os
import re
import struct
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
HDR = os.path.join(HERE, "attn_common.hpp")
KERNEL = os.path.join(HERE, "attn_block.cpp")
PLAN = os.path.join(MK, "engine", "plan", "c04_plan.json")
F1 = os.path.join(MK, "fixtures")


def consts(path=HDR):
    out = {}
    src = re.sub(r"//[^\n]*", "", open(path).read())
    for m in re.finditer(r"constexpr uint32_t ([A-Za-z_][A-Za-z_0-9]* = [^;]+);", src):
        for part in m.group(1).split(","):
            name, val = (s.strip() for s in part.split("="))
            val = re.sub(r"\b(0x[0-9A-Fa-f]+|\d+)[uU]\b", r"\1", val)
            out[name] = int(eval(val, {"__builtins__": {}}, dict(out)))   # literals or earlier names
    return out


C = consts()
N, ROWS, D = C["N_CORES"], C["ROWS"], 512
NH = 8                                   # heads per chip


def scale_bits(d=D):
    return int(np.ascontiguousarray(np.asarray(d ** -0.5, np.float32)).view(np.uint32).ravel()[0])


SCALE_BITS = scale_bits(D)
U2D = ("MASK", "S", "GMAX", "LG", "SINK", "M", "COMB", "RB", "CS")
# CB name -> (format, tile_h, tile_w)
CBS = {"KVR": ("bf16", 32, 32), "K": ("bf16", 32, 32), "QT": ("bf16", 32, 32), "MASK": ("fp32", 32, 32),
       "S": ("fp32", 32, 32), "LMAX": ("fp32", 32, 32), "GMAX": ("fp32", 32, 32), "PT": ("bf16", 32, 32),
       "L": ("fp32", 32, 32), "P": ("bf16", 16, 32), "O": ("fp32", 16, 32), "LG": ("fp32", 32, 32),
       "SINK": ("fp32", 32, 32), "M": ("fp32", 32, 32), "R": ("fp32", 32, 32), "COMB": ("fp32", 16, 32),
       "RB": ("fp32", 16, 32), "OB": ("bf16", 16, 32), "CS": ("fp32", 32, 32), "OUT": ("bf16", 16, 32)}
POISON32 = 0x7FC07FC0                    # NaN as fp32 and as both bf16 halves
ARENA_BYTES = (C["ARENA_BYTES"] + 1023) // 1024 * 1024


def cb_layout():
    rows = []
    for name, (fmt, th, tw) in CBS.items():
        cb, off, pg, npg = C["CB_" + name], C["OFF_" + name], C["PG_" + name], C["NP_" + name]
        assert pg == th * tw * (2 if fmt == "bf16" else 4), (name, pg)
        rows.append(dict(name=name, cb=cb, off=off, page=pg, pages=npg, fmt=fmt, tile=(th, tw), u2d=name in U2D))
    rows.sort(key=lambda r: r["off"])
    end = 0
    for r in rows:                       # no overlaps, inside the arena
        assert r["off"] >= end and r["off"] % 64 == 0, r
        end = r["off"] + r["page"] * r["pages"]
    assert end <= C["OFF_RBUILD"] and C["OFF_RBUILD"] + C["SZ_RBUILD"] <= C["OFF_SYNC"], end
    assert C["OFF_SYNC"] + C["SZ_SYNC"] <= C["ARENA_BYTES"] <= ARENA_BYTES
    assert len({r["cb"] for r in rows}) == len(rows) and max(r["cb"] for r in rows) < 32
    return rows


def cells():
    plan = json.load(open(PLAN))
    out = {}
    for xy, name in plan["chips"][1]["roles"].items():
        m = re.fullmatch(r"A(\d+)", name)
        if m:
            x, y = (int(v) for v in xy.split(","))
            out[int(m.group(1))] = (x, y)
    assert sorted(out) == list(range(N)), out
    return [out[i] for i in range(N)]


def role_of(c, dt=16):
    r = 0
    if c < C["N_WIN"]:
        r |= C["ROLE_WINDOW"]
    else:
        j = c - C["N_WIN"]
        if j < dt:
            r |= C["ROLE_COMB"]
            if j >= dt - 2:
                r |= C["ROLE_ROPE"]
    if c == 0:
        r |= C["ROLE_RED"]
    return r


# ----------------------------------------------------------------------------------------------- bit / tile helpers
def f2u(x):
    return np.ascontiguousarray(np.asarray(x, np.float32)).view(np.uint32)


def u2f(u):
    return np.ascontiguousarray(np.asarray(u, np.uint32)).view(np.float32)


def bf16_rne(x):
    u = f2u(x).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    r = np.where((u & 0x7F800000) == 0x7F800000, u & 0xFFFF0000, r)   # inf/nan: truncate
    return u2f(r.astype(np.uint32))


def is_bf16(x):
    return bool(np.all((f2u(x) & 0xFFFF) == 0))


def tile_faces(a):
    """[th, tw] (tw = 32) -> tile memory order: faces (rows 0-15 | 16-31) x (cols 0-15 | 16-31), row-major in a face"""
    th = a.shape[0]
    fr = 16 if th >= 16 else th
    out = []
    for r0 in range(0, th, fr):
        for c0 in (0, 16):
            out.append(a[r0:r0 + fr, c0:c0 + 16].ravel())
    return np.concatenate(out)


def untile_faces(v, th):
    fr = 16 if th >= 16 else th
    a = np.empty((th, 32), v.dtype)
    i = 0
    for r0 in range(0, th, fr):
        for c0 in (0, 16):
            a[r0:r0 + fr, c0:c0 + 16] = v[i:i + fr * 16].reshape(fr, 16)
            i += fr * 16
    return a


def img_f32(a):
    return f2u(tile_faces(np.asarray(a, np.float32))).tobytes()


def img_bf16(a):
    assert is_bf16(a)
    return (f2u(tile_faces(np.asarray(a, np.float32))) >> 16).astype(np.uint16).tobytes()


def from_f32_bytes(b, th):
    return untile_faces(np.frombuffer(b, np.uint32).view(np.float32).copy(), th)


def from_bf16_bytes(b, th):
    u = np.frombuffer(b, np.uint16).astype(np.uint32) << 16
    return untile_faces(u.view(np.float32).copy(), th)


# ----------------------------------------------------------------------------------------------- validity rule
def valid_rows(c, p, floor, n_sel):
    """the device's rule (attn_block.cpp NCRISC step 1) on the 32 rows of core c"""
    v = np.zeros(ROWS, bool)
    for k in range(ROWS):
        if c < C["N_WIN"]:
            s = c * ROWS + k
            d = ((p & 127) + 128 - s) & 127
            v[k] = (p - d) >= floor
        else:
            v[k] = (c - C["N_WIN"]) * ROWS + k < n_sel
    return v


# ----------------------------------------------------------------------------------------------- RoPE tables
def rope_freqs(layer):
    """the reference's fp32 frequencies (model.py precompute_freqs_cis): theta 1e4 for window-only layers 0/1 (no
    YaRN), 160000 + YaRN (factor 16, original 65536, beta 32/1) for every other layer (MODEL_SPEC 1.3)"""
    import math
    dim = 64
    if layer in (0, 1):
        base, orig = 10000.0, 0
    else:
        base, orig, factor, bfast, bslow = 160000.0, 65536, 16.0, 32, 1
    ar = np.arange(0, dim, 2, dtype=np.float32)
    freqs = (np.float32(1.0) / (np.float32(base) ** (ar / np.float32(dim)))).astype(np.float32)
    if orig > 0:
        def cdim(rot):
            return dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(cdim(bfast)), 0)
        high = min(math.ceil(cdim(bslow)), dim - 1)
        ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - np.float32(low)) / np.float32(max(high - low, 1e-3)),
                       0, 1).astype(np.float32)
        smooth = (np.float32(1) - ramp).astype(np.float32)
        freqs = (freqs / np.float32(factor) * (np.float32(1) - smooth) + freqs * smooth).astype(np.float32)
    return freqs


def rope_cos_sin(layer, pos):
    """cos/sin [32] fp32 at position pos: torch.polar(ones, outer(arange, freqs)) row pos, via torch when available
    (bit-identical to the reference's table) else numpy float32"""
    f = rope_freqs(layer)
    try:
        import torch
        ang = torch.outer(torch.arange(pos, pos + 1), torch.from_numpy(f))
        z = torch.polar(torch.ones_like(ang), ang)[0]
        return z.real.numpy().astype(np.float32).copy(), z.imag.numpy().astype(np.float32).copy(), "torch"
    except Exception:
        ang = (np.float32(pos) * f).astype(np.float32)
        return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32), "numpy"


# ----------------------------------------------------------------------------------------------- inputs
def _bf(x):
    return bf16_rne(np.asarray(x, np.float32))


def make_inputs(case):
    """{q [8,d], win [128,d], comp [512,d] (gathered, first n_sel valid), sink [8], cos/sin [32], p, floor,
    n_sel, layer, d, dt, nh, poison_invalid, meta}. bf16-valued float32 arrays (heads >= nh have q = 0, sink = 0)."""
    rng = np.random.default_rng(case.get("seed", 0))
    kind = case["kind"]
    d = int(case.get("d", D))
    dt = d // 32
    nh = int(case.get("nh", NH if d == D else 2))
    meta = {}
    win = np.zeros((128, d), np.float32)
    comp = np.zeros((512, d), np.float32)
    if kind == "fixture":
        z = np.load(os.path.join(F1, case["set"], case["file"]))
        g = case["group"]
        r = int(case.get("row", 0))
        S = int(z["sa_q"].shape[1])
        q = z["sa_q"][0, r, NH * g:NH * (g + 1)].astype(np.float32)
        kv = z["sa_kv"][0].astype(np.float32)
        idx = z["sa_idxs"][0, r].ravel().astype(np.int64)
        sink = z["sa_sink"][NH * g:NH * (g + 1)].astype(np.float32)
        p = int(z["start_pos"]) + r
        layer = case["layer"]
        wv = np.zeros(128, bool)
        if S == 1:
            win[:] = kv[:128]
            ci = idx[128:]
            assert np.all(ci >= 128) and np.all(np.diff(ci) > 0), "compressed idxs not ascending"
            wv[idx[:128][idx[:128] >= 0]] = True
        else:
            wn = min(S, 128)
            for pos in idx[:wn]:
                if pos >= 0:
                    win[int(pos) & 127] = kv[int(pos)]
                    wv[int(pos) & 127] = True
            ci = idx[wn:][idx[wn:] >= 0]
            assert np.all(ci >= S) and np.all(np.diff(ci) > 0), "compressed idxs not ascending"
        n_sel = len(ci)
        if n_sel:
            comp[:n_sel] = kv[ci]
        meta["fixture_window_valid"] = int(wv.sum())
        dev_wv = np.concatenate([valid_rows(c, p, 0, 0) for c in range(4)])
        meta["window_rule_matches_reference"] = int(np.array_equal(wv, dev_wv))
        meta["sa_out"] = z["sa_out"][0, r, NH * g:NH * (g + 1)].astype(np.float32)
        floor = 0
        for a in (q, win, comp):
            assert is_bf16(a), "fixture operand not bf16-valued"
    else:
        p, floor, n_sel, layer = case["p"], case.get("floor", 0), case["n_sel"], case.get("layer", 20)
        sc = case.get("qscale", 1.0)
        q = rng.standard_normal((NH, d)).astype(np.float32) * sc
        win = rng.standard_normal((128, d)).astype(np.float32)
        comp = rng.standard_normal((512, d)).astype(np.float32)
        # RMS-normalised rows (attention inputs are RMS-normed latents, WT H29) with planted peaks
        for a in (win, comp):
            a /= np.sqrt(np.mean(a * a, axis=1, keepdims=True))
        for h in range(nh):
            for t in range(case.get("peaks", 3)):
                tgt = rng.integers(0, 2)
                arr = win if tgt == 0 else comp
                lim = 128 if tgt == 0 else max(1, n_sel)
                r = int(rng.integers(0, lim))
                arr[r] = arr[r] * 0.3 + q[h] / max(np.sqrt(np.mean(q[h] * q[h])), 1e-6) * case.get("peak", 1.5)
        if case.get("zero_q"):
            q[:] = 0
        if case.get("ties"):          # exact duplicate keys across window and compressed slices
            for i in range(0, 64, 2):
                comp[i] = win[(i * 7) % 128]
        if case.get("far"):           # a few keys far below the max: e = exp(<-88) = 0 exactly (no denormal band)
            for h in range(nh):
                r = int(rng.integers(0, 128))
                win[r] = -q[h] / max(np.sqrt(np.mean(q[h] * q[h])), 1e-6) * 40.0
        sink = (rng.standard_normal(NH) * case.get("sink_sd", 1.0) + case.get("sink_mu", 0.0)).astype(np.float32)
        q[nh:] = 0
        sink[nh:] = 0
        q, win, comp = _bf(q), _bf(win), _bf(comp)
    cos, sin, src = rope_cos_sin(layer, p)
    meta["rope_src"] = src
    return dict(q=q, win=win, comp=comp, sink=sink, cos=cos, sin=sin, p=p, floor=floor, n_sel=n_sel, layer=layer,
                d=d, dt=dt, nh=nh, poison_invalid=bool(case.get("poison_invalid")), meta=meta)


def core_rows(inp, c):
    """the 32 kv rows core c computes with (invalid rows zeroed, as the device's loader does)"""
    rows = inp["win"][32 * c:32 * c + 32] if c < C["N_WIN"] else inp["comp"][32 * (c - 4):32 * (c - 4) + 32]
    v = valid_rows(c, inp["p"], inp["floor"], inp["n_sel"])
    return np.where(v[:, None], rows, np.float32(0)).astype(np.float32), v


def kv_dram_image(inp):
    """[640, 512] bf16-valued rows as the DRAM tensor holds them: ring slots 0..127, then gathered entries 0..511.
    poison_invalid: every row the device must NOT read holds NaN / Inf / 1e4 patterns (pad-trap test)."""
    kv = np.concatenate([inp["win"], inp["comp"]], 0).astype(np.float32).copy()
    if inp.get("poison_invalid", False):
        pats = [np.float32(np.nan), np.float32(np.inf), np.float32(-np.inf), np.float32(1e4)]
        for c in range(N):
            v = valid_rows(c, inp["p"], inp["floor"], inp["n_sel"])
            base = 32 * c
            for k in np.where(~v)[0]:
                kv[base + k] = pats[(c + k) % 4]
        kv = np.where(np.isnan(kv), np.float32(np.nan), kv)
    return kv


# ----------------------------------------------------------------------------------------------- whemu golden
_W = None


def _whemu():
    """Committed mk/tests/whemu.py at HEAD (T093/T114), with __file__ pointing at mk/tests/whemu.py for sfpu_progs.json."""
    global _W
    if _W is not None:
        return _W
    import hashlib
    import subprocess
    import types
    root = os.path.dirname(MK)
    path = os.path.join(MK, "tests", "whemu.py")
    live = open(path).read()
    try:
        src = subprocess.run(["git", "-c", "safe.directory=*", "-C", root, "show", "HEAD:mk/tests/whemu.py"],
                             capture_output=True, text=True, check=True, timeout=30).stdout
    except Exception:
        src = live
    mod = types.ModuleType("whemu_committed")
    mod.__file__ = path
    exec(compile(src, path, "exec"), mod.__dict__)
    mod.SHA = hashlib.sha256(src.encode()).hexdigest()[:12]
    mod.LIVE_SHA = hashlib.sha256(live.encode()).hexdigest()[:12]
    assert mod.DST_FP32_RULE in ("v2", "v3") and mod.DST_BF16_RULE in ("v2", "v3"), (mod.DST_FP32_RULE, mod.DST_BF16_RULE)
    _W = mod
    return mod


def colsum_stock(W, T):
    """v81 sfpu_reduce<SUM, Float32, REDUCE_COL> row-0 result, op order of ckernel_sfpu_reduce.h
    (perform_reduce_col_sum_avg + init_reduce_sum_avg's replay buffers): per column, X_i = (T[i] + (T[4+i] + (T[8+i] +
    T[12+i]))) + (T[16+i] + (T[20+i] + (T[24+i] + T[28+i]))), i = 0..3 (the row inside a 4-row group), then SFPTRANSP
    and (X0 + X1) + (X2 + X3). Every '+' is one SFPADD (whemu.sfpu.add)."""
    a = W.sfpu.add
    T = W.ftz(np.asarray(T, np.float32))
    X = []
    for i in range(4):
        U = a(T[i], a(T[4 + i], a(T[8 + i], T[12 + i])))
        L = a(T[16 + i], a(T[20 + i], a(T[24 + i], T[28 + i])))
        X.append(a(U, L))
    return W.ftz(a(a(X[0], X[1]), a(X[2], X[3])))


def colmax_exact(T):
    return np.max(np.asarray(T, np.float32), axis=0)


def golden(inp, W=None):
    W = W or _whemu()
    f32 = np.float32
    d = inp.get("d", D)
    dt = d // 32
    rc0 = d - 64
    scale = u2f(np.array([scale_bits(d)], np.uint32))[0]
    qT = np.zeros((d, 32), f32)
    qT[:, :NH] = inp["q"].T
    out = {"S": [], "LMAX": [], "PT": [], "L": [], "P": [], "O": [], "valid": []}
    neg_inf = f32(-np.inf)
    for c in range(N):
        Kc, v = core_rows(inp, c)
        ST = W.matmul_dst(Kc, qT, "HiFi3", "fp32")                       # [32 keys, 32]
        mask = np.where(v[:, None], f32(0), neg_inf) * np.ones((1, 32), f32)
        s2 = W.sfpu.add(W.sfpu.mul(ST, scale), mask.astype(f32))          # mul_unary_tile, add_binary_tile
        out["S"].append(s2)
        out["LMAX"].append(colmax_exact(W.ftz(s2)))
        out["valid"].append(v)
    G = np.zeros((32, 32), f32)
    G[20:] = u2f(np.array([C["F32_NEG_1E30"]], np.uint32))[0]
    for c in range(N):
        G[c, :NH] = out["LMAX"][c][:NH]
    M = colmax_exact(G)
    out["G"], out["M"] = G, M
    for c in range(N):
        Kc, _ = core_rows(inp, c)
        x = W.sfpu.add(out["S"][c], (-M)[None, :] * np.ones((32, 1), f32))   # SFPADD(x, 1, -M)
        e = W.ftz(W.sfpu.exp(x))
        out["L"].append(colsum_stock(W, e))
        pt = W.pack_fp32_to_bf16(e, "rna")
        out["PT"].append(pt)
        P = np.ascontiguousarray(pt.T[:16])                                  # [16 heads, 32 keys]
        out["P"].append(P)
        out["O"].append(W.matmul_dst(P, Kc, "HiFi3", "fp32"))               # [16, 512] = 16 partial tiles
    LG = np.zeros((32, 32), f32)
    for c in range(N):
        LG[c, :NH] = out["L"][c][:NH]
    Lsum = colsum_stock(W, LG)
    sink_row = np.zeros(32, f32)
    sink_row[:NH] = inp["sink"]
    st = W.ftz(W.sfpu.add(sink_row, -M))                                     # sub_binary_tile(sink, M)
    den = W.ftz(W.sfpu.add(Lsum, W.ftz(W.sfpu.exp(st))))
    r = W.ftz(W.sfpu.reciprocal(den))
    out.update(LG=LG, Lsum=Lsum, den=den, r=r)
    Rt = np.zeros((16, 32), f32)
    Rt[:NH] = r[:NH, None]
    acc = out["O"][0].copy()
    for c in range(1, N):
        acc = W.ftz(W.sfpu.add(acc, out["O"][c]))
    o = W.ftz(W.sfpu.mul(acc, np.tile(Rt, (1, dt))))                         # [16, d]
    ob = W.pack_fp32_to_bf16(o, "rna")
    final = ob.copy()
    a, b = ob[:, rc0::2], ob[:, rc0 + 1::2]                                  # rope pairs k = 0..31
    cs, sn = inp["cos"][None, :], inp["sin"][None, :]
    mul, add = W.sfpu.mul, W.sfpu.add
    re_ = W.ftz(add(W.ftz(mul(a, cs)), W.ftz(mul(b, sn))))
    im_ = W.ftz(add(W.ftz(mul(b, cs)), -W.ftz(mul(a, sn))))
    y = ob.copy()
    y[:, rc0::2], y[:, rc0 + 1::2] = re_, im_
    final[:, rc0:] = W.pack_fp32_to_bf16(y[:, rc0:], "rna")
    out.update(o_acc=acc, o=o, OB=ob, OUT=final)
    return out


# ----------------------------------------------------------------------------------------------- fp32 reference
def reference(inp):
    """F9a semantics in float64/float32 (no device arithmetic): o_bf16 [nh,d] after inverse RoPE + pre-RoPE o"""
    f32 = np.float32
    d, nh = inp.get("d", D), inp.get("nh", NH)
    rc0 = d - 64
    K = np.concatenate([core_rows(inp, c)[0] for c in range(N)], 0).astype(np.float64)
    valid = np.concatenate([valid_rows(c, inp["p"], inp["floor"], inp["n_sel"]) for c in range(N)])
    scale = float(u2f(np.array([scale_bits(d)], np.uint32))[0])
    s = (inp["q"][:nh].astype(np.float64) @ K.T).astype(f32) * f32(scale)
    s = np.where(valid[None, :], s, f32(-np.inf))
    m = np.maximum(s.max(axis=1, keepdims=True), f32(-1e30))
    with np.errstate(over="ignore"):
        e = np.exp((s - m).astype(f32)).astype(f32)
        den = e.astype(np.float64).sum(axis=1, keepdims=True) + np.exp(inp["sink"][:nh].astype(np.float64)[:, None] - m)
    P = _whemu().bf16_rna(e)
    o = ((P.astype(np.float64) @ K) / den).astype(f32)
    o_bf = bf16_rne(o)
    a, b = o_bf[:, rc0::2], o_bf[:, rc0 + 1::2]
    cs, sn = inp["cos"][None, :], inp["sin"][None, :]
    y = o_bf.copy()
    y[:, rc0::2] = (a * cs).astype(f32) + (b * sn).astype(f32)
    y[:, rc0 + 1::2] = (b * cs).astype(f32) - (a * sn).astype(f32)
    final = o_bf.copy()
    final[:, rc0:] = bf16_rne(y[:, rc0:])
    return dict(o_pre=o_bf, out=final, o_f32=o)


def rel_rows(a, b):
    """per-row relative L2 error ||a - b|| / ||b|| (rows = heads); an all-zero reference row scores ||a||"""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    nb = np.linalg.norm(b, axis=-1)
    d = np.linalg.norm(a - b, axis=-1)
    return np.where(nb > 0, d / np.where(nb > 0, nb, 1), d)


# ----------------------------------------------------------------------------------------------- device rig (ttnn)
class AttnRig:
    """One 1x1 ttsim mesh: the 20-core attention program, its arena and helpers. Buffers are allocated once, so
    every case reuses the same L1 addresses (the CT args stay constant; program cache hits refresh only RT args)."""

    def __init__(self, ttnn, mesh, flavour="sim", deadman=4_000_000):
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
        self.flavour = flavour
        self.deadman = deadman
        self.epoch = 0
        self.layout = cb_layout()
        self.kv = None
        self._prog_kv = None
        self._last_dt = None
        self.reset_sync()

    def reset_sync(self):
        self.epoch = 0
        for c in range(N):    # sync words start at 0 (free-running counters)
            self.wr(c, C["OFF_SYNC"], b"\0" * C["SZ_SYNC"])

    # -- L1 I/O through UMD (wh1 = PCIe chip: direct) --
    def wr(self, c, off, data):
        x, y = self.vxy[c]
        self.ttnn.cluster.write_to_core(self.dev, x, y, self.base + off, bytes(data))

    def rd(self, c, off, n):
        x, y = self.vxy[c]
        return bytes(self.ttnn.cluster.read_from_core(self.dev, x, y, self.base + off, n))

    def kv_tensor(self, kv):
        import torch
        t = torch.from_numpy(np.ascontiguousarray(kv, np.float32)).bfloat16()
        return self.ttnn.from_torch(t, dtype=self.ttnn.bfloat16, layout=self.ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                                    memory_config=self.ttnn.DRAM_MEMORY_CONFIG)

    def program(self, kv_t, inp):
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
        d_dim = inp.get("d", D)
        dt_tiles = d_dim // 32
        sbits = scale_bits(d_dim)
        defines = [("MK_U2D", "2" if self.flavour == "sim" else "0")]
        kv_addr = int(kv_t.buffer_address())
        red = self.vxy[0]
        rts = []
        for c, (x, y) in enumerate(self.cells):
            row0 = 32 * c if c < C["N_WIN"] else 128 + 32 * (c - C["N_WIN"])
            a = [0] * C["RT_COUNT"]
            a[C["RT_C"]], a[C["RT_ROLE"]], a[C["RT_EPOCH"]], a[C["RT_ARENA"]] = c, role_of(c, dt_tiles), self.epoch, self.base
            a[C["RT_KV_ADDR"]], a[C["RT_KV_ROW0"]], a[C["RT_POS"]] = kv_addr, row0, inp["p"]
            a[C["RT_FLOOR"]], a[C["RT_NSEL"]], a[C["RT_DEADMAN"]] = inp["floor"], inp["n_sel"], self.deadman
            a[C["RT_RED_XY"]] = red[0] | (red[1] << 16)
            a[C["RT_DT"]] = dt_tiles
            for i, (vx, vy) in enumerate(self.vxy):
                a[C["RT_XY0"] + i] = vx | (vy << 16)
            rts.append(((x, y), a))

        def rt_obj():
            rt = ttnn.RuntimeArgs()
            for (x, y), a in rts:
                rt[x][y] = list(a)
            return rt
        ks = [ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                    core_ranges=self.crs, compile_time_args=[], defines=defines, runtime_args=rt_obj(),
                                    config=ttnn.DataMovementConfigDescriptor(
                                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)),
              ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                    core_ranges=self.crs,
                                    compile_time_args=list(ttnn.TensorAccessorArgs(kv_t).get_compile_time_args()),
                                    defines=defines, runtime_args=rt_obj(),
                                    config=ttnn.DataMovementConfigDescriptor(
                                        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0))]
        groups = {}
        for c, xy in enumerate(self.cells):
            groups.setdefault(role_of(c, dt_tiles), []).append(xy)
        for role, xys in sorted(groups.items()):
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
                                              fp32_dest_acc_en=True, dst_full_sync_en=False)
            cc.unpack_to_dest_mode = cc_modes
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in xys])
            ks.append(ttnn.KernelDescriptor(kernel_source=KERNEL,
                                            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                            compile_time_args=[role, self.base, dt_tiles, sbits], defines=defines,
                                            runtime_args=[], config=cc))
        return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)

    def upload(self, inp, poison=True, write_cs=True):
        """inputs + prefills + poison into every core's arena"""
        f32 = np.float32
        d_dim = inp.get("d", D)
        dt = d_dim // 32
        p_bytes = struct.pack("<I", POISON32)
        qT = np.zeros((d_dim, 32), f32)
        qT[:, :NH] = inp["q"].T
        qimg = b"".join(img_bf16(qT[32 * t:32 * t + 32]) for t in range(dt)) + p_bytes * ((16 - dt) * 512)
        G = np.zeros((32, 32), f32)
        G[20:] = u2f(np.array([C["F32_NEG_1E30"]], np.uint32))[0]
        Gimg = bytearray(img_f32(G))
        LGimg = bytearray(img_f32(np.zeros((32, 32), f32)))
        for img in (Gimg, LGimg):                 # cols 0..7 of rows 0..19 = poison until the senders land
            for r in range(20):
                for col in range(NH):
                    off = f32_tile_off(r, col)
                    img[off:off + 4] = p_bytes
        sink = np.zeros((32, 32), f32)
        sink[0, :NH] = inp["sink"]
        cs_tiles = {}
        if write_cs or poison:
            for j in (dt - 2, dt - 1):
                t = np.zeros((32, 32), f32)
                k0 = (j - (dt - 2)) * 16
                for f in range(2):
                    for cc in range(8):
                        t[:, 16 * f + 2 * cc] = inp["cos"][k0 + 8 * f + cc]
                        t[:, 16 * f + 2 * cc + 1] = inp["sin"][k0 + 8 * f + cc]
                cs_tiles[j] = img_f32(t)
        for c in range(N):
            role = role_of(c, dt)
            if poison:
                # poison every region the program must write before reading (catches unwritten / uninitialised reads)
                for r in self.layout:
                    if r["name"] in ("QT", "SINK", "CS", "GMAX", "LG"):
                        continue
                    self.wr(c, r["off"], p_bytes * (r["page"] * r["pages"] // 4))
                self.wr(c, C["OFF_RBUILD"], p_bytes * (C["SZ_RBUILD"] // 4))
            self.wr(c, C["OFF_QT"], qimg)
            self.wr(c, C["OFF_GMAX"], bytes(Gimg))
            if poison or (role & C["ROLE_RED"]):
                self.wr(c, C["OFF_LG"], bytes(LGimg))
                self.wr(c, C["OFF_SINK"], img_f32(sink) if role & C["ROLE_RED"] else p_bytes * 1024)
            j = c - C["N_WIN"]
            if poison or (write_cs and (role & C["ROLE_ROPE"])):
                self.wr(c, C["OFF_CS"], cs_tiles[j] if role & C["ROLE_ROPE"] else p_bytes * 1024)
            self.wr(c, C["OFF_SYNC"] + 4 * C["W_DIAG"], b"\0" * 16)
            self.wr(c, C["OFF_SYNC"] + 4 * C["W_ECHO"], b"\0" * 64)

    def run(self, inp, read_all=True, poison=True):
        ttnn = self.ttnn
        dt = inp.get("d", D) // 32
        if self._last_dt is not None and self._last_dt != dt:
            self.reset_sync()
        self._last_dt = dt
        kv = kv_dram_image(inp)
        kv_t = self.kv_tensor(kv)
        self.upload(inp, poison=poison)
        self.epoch += 1
        pd = self.program(kv_t, inp)
        t0 = time.time()
        ttnn.generic_op([kv_t, self.arena], pd)
        ttnn.synchronize_device(self.mesh)
        t_run = time.time() - t0
        dt = inp.get("d", D) // 32
        res = {"t_run_s": round(t_run, 3), "epoch": self.epoch}
        res["sync"] = np.stack([np.frombuffer(self.rd(c, C["OFF_SYNC"], C["SZ_SYNC"]), np.uint32) for c in range(N)])
        res["OUT"] = np.stack([from_bf16_bytes(self.rd(c, C["OFF_OUT"], C["PG_OUT"]), 16)
                               for c in range(C["N_WIN"], C["N_WIN"] + dt)])
        res["OB"] = np.stack([from_bf16_bytes(self.rd(c, C["OFF_OB"], 1024), 16)
                              for c in (C["N_WIN"] + dt - 2, C["N_WIN"] + dt - 1)])
        if read_all:
            res["S"] = np.stack([from_f32_bytes(self.rd(c, C["OFF_S"], 4096), 32) for c in range(N)])
            res["LMAX"] = np.stack([from_f32_bytes(self.rd(c, C["OFF_LMAX"], 4096), 32)[0] for c in range(N)])
            res["G"] = np.stack([from_f32_bytes(self.rd(c, C["OFF_GMAX"], 4096), 32) for c in range(N)])
            res["PT"] = np.stack([from_bf16_bytes(self.rd(c, C["OFF_PT"], 2048), 32) for c in range(N)])
            res["L"] = np.stack([from_f32_bytes(self.rd(c, C["OFF_L"], 4096), 32)[0] for c in range(N)])
            res["P"] = np.stack([from_bf16_bytes(self.rd(c, C["OFF_P"], 1024), 16) for c in range(N)])
            res["O"] = np.stack([np.concatenate([from_f32_bytes(b[i * 2048:(i + 1) * 2048], 16) for i in range(dt)], 1)
                                 for b in (self.rd(c, C["OFF_O"], dt * 2048) for c in range(N))])
            res["LG"] = from_f32_bytes(self.rd(0, C["OFF_LG"], 4096), 32)
            res["Mt"] = from_f32_bytes(self.rd(0, C["OFF_M"], 4096), 32)[0]
            res["R"] = from_f32_bytes(self.rd(0, C["OFF_R"], 4096), 32)[0]
            res["RB"] = np.stack([from_f32_bytes(self.rd(c, C["OFF_RB"], 2048), 16)
                                  for c in range(C["N_WIN"], C["N_WIN"] + dt)])
        try:
            ttnn.deallocate(kv_t)
        except Exception:
            pass
        return res

    def run_row_groups(self, base_inp, q_all, sink_all):
        """Run all 8 head groups (64 heads) of one query row against a single DRAM kv_t allocation."""
        ttnn = self.ttnn
        d_dim = base_inp.get("d", D)
        dt = d_dim // 32
        if self._last_dt is not None and self._last_dt != dt:
            self.reset_sync()
        self._last_dt = dt
        rc0 = d_dim - 64
        kv_t = self.kv_tensor(kv_dram_image(base_inp))
        pre_rope = np.empty((64, d_dim), np.float32)
        post_rope = np.empty((64, d_dim), np.float32)
        dm_ok = True
        roles = np.array([role_of(i, dt) for i in range(N)])
        vm = np.array([int(sum(int(b) << k for k, b in enumerate(valid_rows(c, base_inp["p"], base_inp["floor"],
                                                                            base_inp["n_sel"]))))
                       for c in range(N)], np.uint32)
        t_dev = 0.0
        try:
            for g in range(8):
                inp_g = dict(base_inp, q=q_all[NH * g:NH * (g + 1)], sink=sink_all[NH * g:NH * (g + 1)])
                self.upload(inp_g, poison=False, write_cs=(g == 0))
                self.epoch += 1
                pd = self.program(kv_t, inp_g)
                t0 = time.time()
                ttnn.generic_op([kv_t, self.arena], pd)
                ttnn.synchronize_device(self.mesh)
                t_dev += time.time() - t0
                sync = np.stack([np.frombuffer(self.rd(c, C["OFF_SYNC"], C["SZ_SYNC"]), np.uint32) for c in range(N)])
                done = sync[:, [C["W_DONE_BR"], C["W_DONE_NC"], C["W_DONE_TR0"], C["W_DONE_TR1"], C["W_DONE_TR2"]]]
                ok_g = (bool(np.all(done == self.epoch)) and bool(np.all((sync[:, C["W_DIAG"]] >> 16) != 0xDEAD))
                        and bool(np.all(sync[:, C["W_ECHO"]] == roles))
                        and bool(np.all(sync[:, C["W_ECHO"] + 2] == roles))
                        and bool(np.all(sync[:, C["W_ECHO"] + 3] == dt))
                        and bool(np.array_equal(sync[:, C["W_ECHO"] + 1].astype(np.uint32), vm)))
                dm_ok = dm_ok and ok_g
                out_t = [from_bf16_bytes(self.rd(c, C["OFF_OUT"], C["PG_OUT"]), 16)
                         for c in range(C["N_WIN"], C["N_WIN"] + dt)]
                ob_t = [from_bf16_bytes(self.rd(c, C["OFF_OB"], 1024), 16)
                        for c in (C["N_WIN"] + dt - 2, C["N_WIN"] + dt - 1)]
                po = np.concatenate([out_t[j][:NH] for j in range(dt)], axis=1)
                pr = po.copy()
                pr[:, rc0:] = np.concatenate([ob_t[0][:NH], ob_t[1][:NH]], axis=1)
                post_rope[NH * g:NH * (g + 1)] = po
                pre_rope[NH * g:NH * (g + 1)] = pr
        finally:
            try:
                ttnn.deallocate(kv_t)
            except Exception:
                pass
        return {"pre_rope": pre_rope, "post_rope": post_rope, "dm_ok": int(dm_ok), "t_dev_s": round(t_dev, 4)}


def f32_tile_off(r, c):
    return (((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15)) * 4


# ----------------------------------------------------------------------------------------------- tier-S (k11) helpers
def _build_e4m3_lut():
    u = np.arange(256, dtype=np.uint32)
    sgn = np.where((u >> 7) != 0, np.float32(-1.0), np.float32(1.0))
    exp = (u >> 3) & 0xF
    man = (u & 0x7).astype(np.float32)
    val = np.where(exp == 0, sgn * man * np.float32(2.0 ** -9),
                   sgn * (np.float32(1.0) + man * np.float32(0.125)) *
                   (np.float32(2.0) ** (exp.astype(np.int32) - 7)).astype(np.float32))
    val[(u & 0x7F) == 0x7F] = np.nan
    return val.astype(np.float32)


E4M3_LUT = _build_e4m3_lut()


def find_snapshot():
    import glob
    for pat in ("/host_home/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*",
                os.path.expanduser("~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*")):
        m = sorted(glob.glob(pat))
        if m:
            return m[-1]
    raise FileNotFoundError("DeepSeek-V4.1-Flash snapshot not found in /host_home/.cache or ~/.cache")


class AttnWeights:
    """Page-cache-free O_DIRECT reader for attention weights via mk/engine/replay/rio.py."""

    def __init__(self, snap=None):
        import sys
        if os.path.join(MK, "engine") not in sys.path:
            sys.path.insert(0, os.path.join(MK, "engine"))
        from replay import rio
        self.rio = rio
        self.snap = snap or find_snapshot()
        self.st = rio.SafeTensors(self.snap)

    def fp8_bf16(self, L, name):
        wb, _, wsh = self.st.raw(f"layers.{L}.attn.{name}.weight")
        sb, _, ssh = self.st.raw(f"layers.{L}.attn.{name}.scale")
        w = E4M3_LUT[wb].reshape(wsh)
        s = (sb.astype(np.uint32) << 23).view(np.float32).reshape(ssh)
        ob, ib = wsh[0] // ssh[0], wsh[1] // ssh[1]
        deq = (w.reshape(ssh[0], ob, ssh[1], ib) * s[:, None, :, None]).reshape(wsh)
        return _bf(deq)

    def bf16(self, L, name):
        b, dt, sh = self.st.raw(f"layers.{L}.attn.{name}")
        assert dt == "BF16", (L, name, dt)
        return (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(sh).copy()

    def f32(self, L, name):
        b, dt, sh = self.st.raw(f"layers.{L}.attn.{name}")
        assert dt == "F32", (L, name, dt)
        return b.view(np.float32).reshape(sh).copy()

    def npz(self, path):
        return self.rio.Npz(path)


def rmsnorm_f32(x, w, eps=1e-20):
    x32 = np.asarray(x, np.float32)
    ms = np.mean(x32 * x32, axis=-1, keepdims=True)
    y = x32 * (np.float32(1.0) / np.sqrt(ms + np.float32(eps)))
    return _bf(y * np.asarray(w, np.float32))


def rope_apply_rows(x, layer, positions, inverse=False):
    out = np.asarray(x, np.float32).copy()
    rc0 = out.shape[-1] - 64
    for i, pos in enumerate(positions):
        cos, sin, _ = rope_cos_sin(layer, int(pos))
        e = out[i, ..., rc0::2].copy()
        od = out[i, ..., rc0 + 1::2].copy()
        if inverse:
            out[i, ..., rc0::2] = _bf(e * cos + od * sin)
            out[i, ..., rc0 + 1::2] = _bf(od * cos - e * sin)
        else:
            out[i, ..., rc0::2] = _bf(e * cos - od * sin)
            out[i, ..., rc0 + 1::2] = _bf(od * cos + e * sin)
    return out


def dev_matmul(ttnn, mesh, a_np, b_np, out_f32=False):
    """Device matmul a_np [M, K] @ b_np [K, N] at HiFi3 + fp32 Dst, returning numpy float32 [M, N]."""
    import torch
    M, K = a_np.shape
    K2, N_out = b_np.shape
    assert K == K2 and K % 32 == 0 and N_out % 32 == 0, (a_np.shape, b_np.shape)
    Mp = max(32, ((M + 31) // 32) * 32)
    a_pad = np.zeros((1, 1, Mp, K), np.float32)
    a_pad[0, 0, :M] = a_np
    ta = torch.from_numpy(a_pad).bfloat16()
    tb = torch.from_numpy(np.ascontiguousarray(b_np, np.float32).reshape(1, 1, K, N_out)).bfloat16()
    ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
                                           fp32_dest_acc_en=True, packer_l1_acc=True)
    out_dt = ttnn.float32 if out_f32 else ttnn.bfloat16
    da = db = dy = None
    try:
        da = ttnn.from_torch(ta, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
        db = ttnn.from_torch(tb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
        dy = ttnn.matmul(da, db, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=out_dt, compute_kernel_config=ckc)
        ttnn.synchronize_device(mesh)
        y = ttnn.to_torch(dy).float().numpy().reshape(Mp, N_out)[:M].copy()
        return y if out_f32 else _bf(y)
    finally:
        for t in (dy, db, da):
            if t is not None:
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass


def dev_s8_project(ttnn, mesh, o_post_rope, wo_a, wo_b):
    """Device S8 output projection: 8 groups of wo_a (HiFi3+fp32 Dst -> bf16) + wo_b (HiFi3+fp32 Dst -> fp32)
    + fixed-order 0..7 fp32 SFPU sum -> bf16 [M, 5120]."""
    import torch
    M = o_post_rope.shape[0]
    Mp = max(32, ((M + 31) // 32) * 32)
    ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
                                           fp32_dest_acc_en=True, packer_l1_acc=True)
    acc_t = None
    try:
        for g in range(8):
            og_pad = np.zeros((1, 1, Mp, 4096), np.float32)
            og_pad[0, 0, :M] = o_post_rope[:, g * 8:(g + 1) * 8, :].reshape(M, 4096)
            wag = np.ascontiguousarray(wo_a[g * 1024:(g + 1) * 1024].T, np.float32).reshape(1, 1, 4096, 1024)
            wbg = np.ascontiguousarray(wo_b[:, g * 1024:(g + 1) * 1024].T, np.float32).reshape(1, 1, 1024, 5120)
            dog = dwag = dwbg = dmid = dyg = None
            try:
                dog = ttnn.from_torch(torch.from_numpy(og_pad).bfloat16(), dtype=ttnn.bfloat16,
                                      layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                dwag = ttnn.from_torch(torch.from_numpy(wag).bfloat16(), dtype=ttnn.bfloat16,
                                       layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                dmid = ttnn.matmul(dog, dwag, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16,
                                   compute_kernel_config=ckc)
                dwbg = ttnn.from_torch(torch.from_numpy(wbg).bfloat16(), dtype=ttnn.bfloat16,
                                       layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                dyg = ttnn.matmul(dmid, dwbg, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.float32,
                                  compute_kernel_config=ckc)
                if acc_t is None:
                    acc_t, dyg = dyg, None
                else:
                    nxt = ttnn.add(acc_t, dyg, dtype=ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    ttnn.deallocate(acc_t)
                    acc_t = nxt
                ttnn.synchronize_device(mesh)
            finally:
                for t in (dyg, dmid, dwbg, dwag, dog):
                    if t is not None:
                        try:
                            ttnn.deallocate(t)
                        except Exception:
                            pass
        y_f32 = ttnn.to_torch(acc_t).float().numpy().reshape(Mp, 5120)[:M].copy()
        return _bf(y_f32)
    finally:
        if acc_t is not None:
            try:
                ttnn.deallocate(acc_t)
            except Exception:
                pass


def dev_s4_q_kv(ttnn, mesh, attn_in, layer, positions, wts):
    """Device S4 front-end: attn_in [M, 5120] -> (q [M, 64, 512] bf16, kv [M, 512] bf16)."""
    qr0 = dev_matmul(ttnn, mesh, attn_in, wts["wq_a"].T, out_f32=False)
    qr = rmsnorm_f32(qr0, wts["q_norm"])
    q0 = dev_matmul(ttnn, mesh, qr, wts["wq_b"].T, out_f32=False).reshape(len(positions), 64, 512)
    q = rope_apply_rows(q0, layer, positions, inverse=False)
    kv0 = rmsnorm_f32(dev_matmul(ttnn, mesh, attn_in, wts["wkv"].T, out_f32=False), wts["kv_norm"])
    kv = rope_apply_rows(kv0, layer, positions, inverse=False)
    return q, kv
