"""mk41 pf05_pgemm_ccl_sim / pf06_pgemm_ccl_cards: host model, whemu goldens, program descriptors, and L1 verifier.

Parses mk/kernels/pgemm/pgemm_proto.hpp as single source of truth so C++ kernels and Python host never drift.
Loads whemu from committed HEAD:mk/tests/whemu.py (with mod.__file__ set to the repo path per T093/T114).
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTO_H = HERE / "pgemm_proto.hpp"
PLAN_H = ROOT / "mk" / "engine" / "plan" / "mk41_plan.h"


def _parse_headers() -> dict[str, int]:
    ns: dict[str, int] = {}
    pat = re.compile(r"constexpr\s+uint32_t\s+(\w+)\s*=\s*([^;]+);")
    for path in (PLAN_H, PROTO_H):
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            line_clean = line.split("//", 1)[0]
            m = pat.search(line_clean)
            if not m:
                continue
            name, expr = m.group(1), m.group(2).strip()
            expr = re.sub(r"\b(0x[0-9A-Fa-f]+|\d+)[uUlL]+\b", r"\1", expr)
            try:
                ns[name] = int(eval(expr, {"__builtins__": {}}, ns)) & 0xFFFFFFFF
            except Exception:
                pass
    return ns


C = _parse_headers()
globals().update(C)

# 7 core roles per chip in ORDER; (1,1) is intentionally left idle so TT_METAL_DPRINT_CORES="(1,1)" (T084) sits on an idle core.
ORDER = ["C", "RS", "AG", "EMB", "L20", "G0", "G1"]
CORES: dict[str, tuple[int, int]] = {
    "C": (0, 6),
    "RS": (1, 2),
    "AG": (1, 7),
    "EMB": (0, 1),
    "L20": (1, 6),
    "G0": (1, 3),
    "G1": (1, 4),
}
ROLE_OF = {
    "C": ROLE_C,
    "RS": ROLE_RS,
    "AG": ROLE_AG,
    "EMB": ROLE_EMB,
    "L20": ROLE_L20,
    "G0": ROLE_G0,
    "G1": ROLE_G1,
}
PROD_OF = {
    "RS": PROD_RS,
    "AG": PROD_AG,
    "EMB": PROD_EMB,
    "L20": PROD_L20,
    "G0": 0,
    "G1": 1,
}
CCL_NAMES = ["RS", "AG", "EMB", "L20"]
G_NAMES = ["G0", "G1"]
LOCAL_NAMES = ["RS", "AG", "EMB", "L20", "G0", "G1"]

KERNEL_FILES = [
    "pgemm_proto.hpp",
    "pgemm_prep.cpp",
    "pgemm_c.cpp",
    "pgemm_ccl.cpp",
    "pgemm_sum.cpp",
    "pgemm_g_dm.cpp",
    "pgemm_g_tr.cpp",
]

_WHEMU_MOD: Any = None
_WHEMU_SHA: str = ""


def load_whemu():
    """Load committed HEAD:mk/tests/whemu.py with mod.__file__ pointing at repo path so sfpu_progs.json resolves (T093/T114)."""
    global _WHEMU_MOD, _WHEMU_SHA
    if _WHEMU_MOD is not None:
        return _WHEMU_MOD, _WHEMU_SHA
    repo_whemu = ROOT / "mk" / "tests" / "whemu.py"
    try:
        src = subprocess.check_output(
            ["git", "-C", str(ROOT), "show", "HEAD:mk/tests/whemu.py"], stderr=subprocess.DEVNULL
        )
    except Exception:
        src = repo_whemu.read_bytes()
    _WHEMU_SHA = hashlib.sha256(src).hexdigest()[:16]
    spec = importlib.util.spec_from_loader("whemu_head", loader=None, origin=str(repo_whemu))
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = str(repo_whemu)
    exec(compile(src, str(repo_whemu), "exec"), mod.__dict__)
    _WHEMU_MOD = mod
    return _WHEMU_MOD, _WHEMU_SHA


def kernel_src_sha() -> tuple[str, int]:
    h = hashlib.sha256()
    for fn in KERNEL_FILES:
        h.update((HERE / fn).read_bytes())
    hex16 = h.hexdigest()[:16]
    return hex16, int(hex16[:8], 16)


# =====================================================================================================================
# Deterministic generators & FNV-1a (exact bit-for-bit match to pgemm_proto.hpp)
# =====================================================================================================================
def u32(x: int) -> int:
    return int(x) & 0xFFFFFFFF


def xs32_scalar(x: int) -> int:
    x = u32(x)
    x ^= u32(x << 13)
    x ^= x >> 17
    x ^= u32(x << 5)
    return u32(x)


def xs32_seq(seed: int, n: int) -> np.ndarray:
    out = np.empty(n, dtype=np.uint32)
    s = u32(seed)
    for i in range(n):
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        out[i] = s
    return out


def seed_of(rg: int, a: int, b: int, c: int) -> int:
    s = (
        u32(SEED_GOLD)
        ^ u32(u32(rg) << 26)
        ^ u32(u32(a) * 0x9E3779B1)
        ^ u32(u32(b) * 0x85EBCA77)
        ^ u32(u32(c) * 0xC2B2AE3D)
    )
    return s if s != 0 else 1


def f32_word_vec(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.uint32)
    sel = (x >> np.uint32(26)) & np.uint32(63)
    exp = np.uint32(112) + ((x >> np.uint32(21)) & np.uint32(31))
    norm = (x & np.uint32(0x807FFFFF)) | (exp << np.uint32(23))
    res = np.where(sel == 0, x & np.uint32(0x807FFFFF), np.where(sel == 1, x & np.uint32(0x80000000), norm))
    return res.astype(np.uint32)


def bf16_act_one_vec(h: np.ndarray, gen: int) -> np.ndarray:
    h = np.asarray(h, dtype=np.uint32) & np.uint32(0xFFFF)
    s = h & np.uint32(0x8000)
    m = h & np.uint32(0x007F)
    hi = h >> np.uint32(8)
    if gen == GEN_WIDE:
        e = np.uint32(119) + (hi % np.uint32(27))
    elif gen == GEN_TINY:
        e = np.uint32(113) + (hi & np.uint32(7))
    else:
        e = np.uint32(123) + (hi & np.uint32(7))
    val = s | (e << np.uint32(7)) | m
    return np.where((h & np.uint32(0x7F00)) == 0, s, val).astype(np.uint32)


def bf16_act_pair_vec(x: np.ndarray, gen: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.uint32)
    lo = bf16_act_one_vec(x & np.uint32(0xFFFF), gen)
    hi = bf16_act_one_vec(x >> np.uint32(16), gen)
    return (lo | (hi << np.uint32(16))).astype(np.uint32)


def bf16_w_one_vec(h: np.ndarray, wkind: int) -> np.ndarray:
    h = np.asarray(h, dtype=np.uint32) & np.uint32(0xFFFF)
    s = h & np.uint32(0x8000)
    e = np.uint32(120) + ((h >> np.uint32(8)) & np.uint32(7))
    if wkind in (WK_FP8IMG, WK_FP8IMG_PADGARB):
        m = h & np.uint32(0x0070)
    else:
        m = h & np.uint32(0x007F)
    if wkind == WK_MHC_FL:
        e = e - np.uint32(8)
    val = s | (e << np.uint32(7)) | m
    return np.where((h & np.uint32(0x7F00)) == 0, s, val).astype(np.uint32)


def bf16_w_pair_vec(x: np.ndarray, wkind: int, tile_j: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.uint32)
    lo = bf16_w_one_vec(x & np.uint32(0xFFFF), wkind)
    hi = bf16_w_one_vec(x >> np.uint32(16), wkind)
    res = (lo | (hi << np.uint32(16))).astype(np.uint32)
    if wkind == WK_FP8IMG_PADGARB and tile_j == 1:
        idx = np.arange(x.size, dtype=np.uint32)
        mask = ((idx & np.uint32(128)) != 0) & ((idx & np.uint32(7)) >= np.uint32(4))
        res = np.where(mask, np.uint32(0x6000E000), res).astype(np.uint32)
    return res


def bf16_lo_one_vec(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.uint32) & np.uint32(0xFFFF)
    e = (v >> np.uint32(7)) & np.uint32(0xFF)
    s = v & np.uint32(0x8000)
    ge8 = s | ((np.maximum(e, np.uint32(8)) - np.uint32(7)) << np.uint32(7))
    ge1 = s | (np.uint32(1) << (np.maximum(e, np.uint32(1)) - np.uint32(1)))
    res = np.where(e >= 8, ge8, np.where(e >= 1, ge1, s | np.uint32(1)))
    res = np.where((v & np.uint32(1)) == 0, np.uint32(0), np.where(e == 0xFF, np.uint32(0), res))
    return res.astype(np.uint32)


def bf16_lo_pair_vec(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.uint32)
    lo = bf16_lo_one_vec(w & np.uint32(0xFFFF))
    hi = bf16_lo_one_vec(w >> np.uint32(16))
    return (lo | (hi << np.uint32(16))).astype(np.uint32)


def l20_pos_j(it: int, src_chip: int, dst_owner: int, m: int) -> int:
    off = ((src_chip + 3 * dst_owner + 1) & 7) if (it & 1) else ((src_chip + dst_owner) & 7)
    return ((m & 1) << 6) | ((dst_owner & 7) << 3) | off


def l20_owner_of(j: int) -> int:
    return (j >> 3) & 7


def l20_slot_of(j: int) -> int:
    return ((j >> 6) << 3) | (j & 7)


def l20_tag_word(it: int, j: int) -> int:
    return u32(0x52300000 | ((it & 0xFF) << 16) | ((j & 0xFF) << 8) | (l20_owner_of(j) << 4) | l20_slot_of(j))


def g_th(g: int) -> int:
    return 32 if g == 0 else 16 if g == 1 else 2 if g == 2 else 1


@dataclass(frozen=True)
class GUnitSpec:
    g: int
    op: int
    Kt: int
    gen: int
    wkind: int
    out_bf16: int
    combine: int
    out_tiles: int


def g_unit_spec(gi: int, u: int) -> GUnitSpec:
    g = u // 6
    k = u % 6
    kt_hi = 9 if g == 3 else 4
    if gi == 0:
        if k == 0:
            return GUnitSpec(g, OP_G_STD, 1, GEN_RAND, WK_FP8IMG, 0, 1, 2)
        if k == 1:
            return GUnitSpec(g, OP_G_STD, 2, GEN_WIDE, WK_FP8IMG_PADGARB if g == 0 else WK_FP8IMG, 0, 1, 2)
        if k == 2:
            return GUnitSpec(g, OP_G_STD, kt_hi, GEN_TINY, WK_FP8IMG, 0, 1, 2)
        if k == 3:
            return GUnitSpec(g, OP_G_STD, 1, GEN_TINY, WK_FP8IMG, 1, 1, 2)
        if k == 4:
            return GUnitSpec(g, OP_G_STD, 2, GEN_RAND, WK_FP8IMG_PADGARB if g == 0 else WK_FP8IMG, 1, 1, 2)
        return GUnitSpec(g, OP_G_STD, kt_hi, GEN_WIDE, WK_FP8IMG, 1, 1, 2)
    else:
        if k == 0:
            return GUnitSpec(g, OP_G_SPLIT, 1, GEN_TINY, WK_BF16, 0, 0, 4)
        if k == 1:
            return GUnitSpec(g, OP_G_SPLIT, 2, GEN_RAND, WK_BF16, 0, 1, 2)
        if k == 2:
            return GUnitSpec(g, OP_G_SPLIT, kt_hi, GEN_WIDE, WK_BF16, 0, 1, 2)
        if k == 3:
            return GUnitSpec(g, OP_G_MHC, 1, GEN_RAND, WK_BF16, 0, 1, 2)
        if k == 4:
            return GUnitSpec(g, OP_G_MHC, 2, GEN_WIDE, WK_BF16, 0, 1, 2)
        return GUnitSpec(g, OP_G_SPLIT, kt_hi, GEN_RAND, WK_BF16, 1, 1, 2)


def g_unit_bytes(s: GUnitSpec) -> int:
    th = g_th(s.g)
    b_per_elem = 2 if s.out_bf16 else 4
    return s.out_tiles * th * 32 * b_per_elem


def g_unit_out_off(gi: int, u: int) -> int:
    off = G_GUARD_BYTES
    for i in range(u):
        off += g_unit_bytes(g_unit_spec(gi, i)) + G_GUARD_BYTES
    return off


def fnv1a(words: np.ndarray, basis: int = FNV_BASIS) -> int:
    h = np.uint64(basis & 0xFFFFFFFF)
    prime = np.uint64(FNV_PRIME)
    mask = np.uint64(0xFFFFFFFF)
    for w in np.asarray(words, dtype=np.uint32):
        h = ((h ^ np.uint64(w)) * prime) & mask
    return int(h)


def poison_block(n_words: int = BLK_BYTES // 4) -> np.ndarray:
    return np.uint32(POISON) ^ np.arange(n_words, dtype=np.uint32)


# =====================================================================================================================
# Slice & tile generators + whemu golden models
# =====================================================================================================================
def fill_slice_words(role: int, it: int, src_chip: int, dst_chip: int, chunk: int, n_words: int) -> np.ndarray:
    if role == ROLE_RS:
        base_c = (src_chip & 3) if (it & 1) else src_chip
        neg = bool((it & 1) and (src_chip >= 4))
        dtag = 0 if (it == 1 and chunk == 1) else dst_chip
        s = seed_of(RG_RS, it, (base_c << 8) | dtag, chunk)
        seq = xs32_seq(s, n_words)
        w = f32_word_vec(seq)
        if neg:
            w = w ^ np.uint32(0x80000000)
        return w
    if role == ROLE_AG:
        s = seed_of(RG_AG, it, src_chip, chunk)
        seq = xs32_seq(s, n_words)
        w = bf16_act_pair_vec(seq, GEN_RAND)
        if n_words > 0:
            w[0] = np.uint32(0x41470000 | (it << 12) | (src_chip << 8) | chunk)
        return w
    if role == ROLE_EMB:
        s = seed_of(RG_EMB, it, src_chip, dst_chip)
        seq = xs32_seq(s, n_words)
        w = bf16_act_pair_vec(seq, GEN_RAND)
        idx = np.arange(n_words, dtype=np.uint32)
        tok = idx >> np.uint32(4)
        col_w = idx & np.uint32(15)
        tag = np.uint32(0x454D0000 | (it << 12) | (dst_chip << 9) | (src_chip << 3)) | (tok << np.uint32(6))
        return np.where(col_w == 0, tag, w).astype(np.uint32)
    # ROLE_L20
    out = np.empty(128, dtype=np.uint32)
    for m in range(2):
        j = l20_pos_j(it, src_chip, dst_chip, m)
        s = seed_of(RG_L20, it, j, m)
        seq = xs32_seq(s, 62)
        e = out[m * 64 : (m + 1) * 64]
        e[0] = np.uint32(l20_tag_word(it, j))
        e[1] = np.uint32((src_chip << 24) | (dst_chip << 16) | (m << 8) | j)
        e[2:] = bf16_act_pair_vec(seq, GEN_RAND)
    return out[:n_words]


def rs_golden_step(it: int, dst_chip: int, chunk: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (landed_bank[8, 1024] u32, canonical_sum[1024] u32, reversed_sum[1024] u32) via whemu.sfpu.mad_bits."""
    W, _ = load_whemu()
    landed = np.stack(
        [fill_slice_words(ROLE_RS, it, src_c, dst_chip, chunk, TILE_WORDS) for src_c in range(N_CHIPS)], axis=0
    )
    one = np.full(TILE_WORDS, 0x3F800000, dtype=np.uint32)
    acc_fwd = landed[0].copy()
    for c in range(1, N_CHIPS):
        acc_fwd = W.sfpu.mad_bits(acc_fwd, one, landed[c])
    acc_rev = landed[N_CHIPS - 1].copy()
    for c in range(N_CHIPS - 2, -1, -1):
        acc_rev = W.sfpu.mad_bits(acc_rev, one, landed[c])
    return landed, acc_fwd, acc_rev


def _bf16_words_to_2d_f32(words: np.ndarray, th: int) -> np.ndarray:
    u16 = np.asarray(words, dtype=np.uint32).view(np.uint16)
    f32 = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    fh = 16 if th >= 16 else th
    nrf = th // fh
    return f32.reshape(nrf, 2, fh, 16).transpose(0, 2, 1, 3).reshape(th, 32)


def _2d_u32_to_face_words(mat2d_u32: np.ndarray, th: int) -> np.ndarray:
    fh = 16 if th >= 16 else th
    nrf = th // fh
    return mat2d_u32.reshape(nrf, fh, 2, 16).transpose(0, 2, 1, 3).reshape(-1).astype(np.uint32)


def _2d_f32_to_bf16_face_words(mat2d_f32: np.ndarray, th: int) -> np.ndarray:
    W, _ = load_whemu()
    fh = 16 if th >= 16 else th
    nrf = th // fh
    flat_f32 = mat2d_f32.reshape(nrf, fh, 2, 16).transpose(0, 2, 1, 3).reshape(-1)
    packed_f32 = W.pack_fp32_to_bf16(flat_f32)
    u16 = (packed_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    return u16.view(np.uint32).copy()


def g_unit_golden(me: int, gi: int, u: int, it: int = 0, wkind_override: int | None = None) -> dict[str, Any]:
    """Compute exact whemu golden and input/output hashes for DENSE_GEMM unit (me, gi, u)."""
    W, _ = load_whemu()
    s = g_unit_spec(gi, u)
    wkind = s.wkind if wkind_override is None else wkind_override
    g = s.g
    th = g_th(g)
    x_words = th * 16
    w_words = 512
    tag = (it << 12) | (me << 8) | (gi << 4) | g

    x_hash = FNV_BASIS
    xlo_hash = 0 if s.op == OP_G_STD else FNV_BASIS
    w_hash = FNV_BASIS

    x_tiles = []
    xlo_tiles = []
    w0_tiles = []
    w1_tiles = []

    for kt in range(s.Kt):
        sx = seed_of(RG_GX, tag, u, kt)
        seq_x = xs32_seq(sx, x_words)
        xp = bf16_act_pair_vec(seq_x, s.gen)
        x_hash = fnv1a(xp, x_hash)
        x_tiles.append(_bf16_words_to_2d_f32(xp, th))
        if s.op != OP_G_STD:
            xlop = bf16_lo_pair_vec(xp)
            xlo_hash = fnv1a(xlop, xlo_hash)
            xlo_tiles.append(_bf16_words_to_2d_f32(xlop, th))

        wp_both = np.empty(2 * w_words, dtype=np.uint32)
        for j in range(2):
            wk = WK_MHC_FL if (s.op == OP_G_MHC and j == 1) else wkind
            sw = seed_of(RG_GW, tag, u, (kt << 2) | j)
            seq_w = xs32_seq(sw, w_words)
            wj = bf16_w_pair_vec(seq_w, wk, j)
            wp_both[j * w_words : (j + 1) * w_words] = wj
            if j == 0:
                w0_tiles.append(_bf16_words_to_2d_f32(wj, 32))
            else:
                w1_tiles.append(_bf16_words_to_2d_f32(wj, 32))
        w_hash = fnv1a(wp_both, w_hash)

    X_full = np.hstack(x_tiles)
    W0_full = np.vstack(w0_tiles)
    W1_full = np.vstack(w1_tiles)
    one = np.full((th, 32), 0x3F800000, dtype=np.uint32)

    if s.op == OP_G_STD:
        d0 = W.matmul_dst(X_full, W0_full, "HiFi3")
        d1 = W.matmul_dst(X_full, W1_full, "HiFi3")
        dst_tiles = [d0, d1]
    elif s.op == OP_G_SPLIT:
        Xlo_full = np.hstack(xlo_tiles)
        d0 = W.matmul_dst(X_full, W0_full, "HiFi2")
        d1 = W.matmul_dst(X_full, W1_full, "HiFi2")
        d2 = W.matmul_dst(Xlo_full, W0_full, "HiFi2")
        d3 = W.matmul_dst(Xlo_full, W1_full, "HiFi2")
        if s.combine:
            c0 = W.sfpu.mad_bits(d0.view(np.uint32), one, d2.view(np.uint32)).view(np.float32)
            c1 = W.sfpu.mad_bits(d1.view(np.uint32), one, d3.view(np.uint32)).view(np.float32)
            dst_tiles = [c0, c1]
        else:
            dst_tiles = [d0, d1, d2, d3]
    else:
        # OP_G_MHC
        Xlo_full = np.hstack(xlo_tiles)
        d0 = W.matmul_dst(X_full, W0_full, "HiFi2")
        d1 = W.matmul_dst(Xlo_full, W0_full, "HiFi2")
        d2 = W.matmul_dst(X_full, W1_full, "HiFi2")
        d3 = W.matmul_dst(Xlo_full, W1_full, "HiFi2")
        s_fh = W.sfpu.mad_bits(d0.view(np.uint32), one, d1.view(np.uint32))
        s_fl = W.sfpu.mad_bits(d2.view(np.uint32), one, d3.view(np.uint32))
        s_tot = W.sfpu.mad_bits(s_fh, one, s_fl).view(np.float32)
        dst_tiles = [s_tot, s_fl.view(np.float32)]

    out_words_list = []
    for t2d in dst_tiles[: s.out_tiles]:
        if s.out_bf16:
            out_words_list.append(_2d_f32_to_bf16_face_words(t2d, th))
        else:
            out_words_list.append(_2d_u32_to_face_words(t2d.view(np.uint32), th))
    out_words = np.concatenate(out_words_list)
    out_hash = fnv1a(out_words)
    out_off = g_unit_out_off(gi, u)
    meta = u | (g << 8) | (s.op << 12) | (s.Kt << 16) | (s.gen << 24) | (s.out_bf16 << 28) | (s.combine << 30)

    return {
        "spec": s,
        "meta": u32(meta),
        "out_off": out_off,
        "out_bytes": out_words.size * 4,
        "x_hash": x_hash,
        "xlo_hash": xlo_hash,
        "w_hash": w_hash,
        "out_hash": out_hash,
        "out_words": out_words,
        "dst_tiles_2d": dst_tiles[: s.out_tiles],
    }


# =====================================================================================================================
# Expected L1 state model & ProgramDescriptor builders
# =====================================================================================================================
def build_expected_g_out(me: int, gi: int, it: int = 0) -> tuple[np.ndarray, list[dict[str, Any]], int, int]:
    """Build expected OFF_G_OUT words (with 64 B poison guards around every unit) and unit records."""
    g_out_words = (BLK_BYTES - OFF_G_OUT) // 4
    buf = poison_block(BLK_BYTES // 4)[OFF_G_OUT // 4 :].copy()
    units = []
    hash_out = FNV_BASIS
    hash_in = FNV_BASIS
    for u in range(N_G_UNITS):
        ug = g_unit_golden(me, gi, u, it=it)
        w0 = ug["out_off"] // 4
        wn = ug["out_words"].size
        buf[w0 : w0 + wn] = ug["out_words"]
        hash_out = fnv1a(np.array([ug["out_hash"]], dtype=np.uint32), hash_out)
        hash_in ^= ug["x_hash"] ^ ug["xlo_hash"] ^ ug["w_hash"]
        units.append(ug)
    assert buf.size == g_out_words
    return buf, units, u32(hash_out), u32(hash_in)


def build_expected_ccl(me: int, role: int, n_iters: int, iter0: int, base_cnt0: int, base_cnt1: int) -> dict[str, Any]:
    """Compute expected rows, OFF_RES slots, and rolling hashes for a CCL role on chip `me`."""
    n_sub = N_RS_CHUNKS if role == ROLE_RS else 1
    cnt = [u32(base_cnt0), u32(base_cnt1)]
    res_buf = poison_block(BLK_BYTES // 4)[OFF_RES // 4 : (OFF_RES + 8 * SLOT_CCL) // 4].copy()
    rows = []
    hash_out = FNV_BASIS
    hash_in = FNV_BASIS
    rs_rev_diff_steps = 0

    for local_i in range(n_iters):
        it = iter0 + local_i
        for sub in range(n_sub):
            step = len(rows)
            g_step = iter0 * n_sub + step
            par = g_step & 1
            if role == ROLE_AG:
                ag_idx = it & 3
                total_size = (AG_SIZE0, AG_SIZE1, AG_SIZE2, AG_SIZE3)[ag_idx]
                n_chunks = (total_size + CHUNK_MAX - 1) // CHUNK_MAX
                n_rem = N_REMOTE * n_chunks
            elif role == ROLE_RS:
                total_size = SLOT_CCL
                n_rem = N_REMOTE
            elif role == ROLE_EMB:
                total_size = EMB_SLICE_BYTES
                n_rem = N_REMOTE
            else:
                total_size = L20_SLICE_BYTES
                n_rem = N_REMOTE

            target = u32(cnt[par] + n_rem)
            cnt[par] = target

            # Build landed slices for all 8 source chips
            land_h = FNV_BASIS
            landed_chips = []
            for c in range(N_CHIPS):
                if role == ROLE_AG:
                    n_chunks = (total_size + CHUNK_MAX - 1) // CHUNK_MAX
                    parts = []
                    for ch in range(n_chunks):
                        ch_off = ch * CHUNK_MAX
                        ch_sz = min(CHUNK_MAX, total_size - ch_off)
                        parts.append(fill_slice_words(role, it, c, c, ch, ch_sz >> 2))
                    sl = np.concatenate(parts)
                else:
                    sl = fill_slice_words(role, it, c, me, sub, total_size >> 2)
                landed_chips.append(sl)
                land_h = fnv1a(sl, land_h)
            hash_in ^= land_h

            slot_idx = (step & 7) * TILE_WORDS
            if role == ROLE_RS:
                _, fwd, rev = rs_golden_step(it, me, sub)
                res_words_arr = fwd
                if not np.array_equal(fwd, rev):
                    rs_rev_diff_steps += 1
                res_buf[slot_idx : slot_idx + TILE_WORDS] = res_words_arr
            elif role == ROLE_AG:
                res_words_arr = np.empty(256, dtype=np.uint32)
                tail_base = (total_size >> 2) - 16
                for c in range(N_CHIPS):
                    res_words_arr[c * 16 : (c + 1) * 16] = landed_chips[c][:16]
                    res_words_arr[128 + c * 16 : 128 + (c + 1) * 16] = landed_chips[c][tail_base : tail_base + 16]
                res_buf[slot_idx : slot_idx + 256] = res_words_arr
            elif role == ROLE_EMB:
                # [T_own=8, D=256 bf16] assembled from 8 chips x [8, 16 words]
                mat = np.stack([landed_chips[c].reshape(EMB_T_OWN, 16) for c in range(N_CHIPS)], axis=1)
                res_words_arr = mat.reshape(TILE_WORDS)
                res_buf[slot_idx : slot_idx + TILE_WORDS] = res_words_arr
            else:
                # ROLE_L20: 16 entries of 64 words placed at l20_slot_of(j)
                res_words_arr = np.empty(TILE_WORDS, dtype=np.uint32)
                for c in range(N_CHIPS):
                    for m in range(2):
                        j = l20_pos_j(it, c, me, m)
                        assert l20_owner_of(j) == me
                        slot = l20_slot_of(j)
                        res_words_arr[slot * 64 : (slot + 1) * 64] = landed_chips[c][m * 64 : (m + 1) * 64]
                res_buf[slot_idx : slot_idx + TILE_WORDS] = res_words_arr

            res_h = fnv1a(res_words_arr)
            hash_out = fnv1a(np.array([res_h], dtype=np.uint32), hash_out)
            rows.append(
                {
                    "iter": u32(g_step),
                    "size": u32(total_size),
                    "target": target,
                    "cnt0": cnt[0],
                    "cnt1": cnt[1],
                    "land_hash": land_h,
                    "res_hash": res_h,
                    "res_words": res_words_arr,
                }
            )

    return {
        "rows": rows,
        "res_buf": res_buf,
        "hash_out": u32(hash_out),
        "hash_in": u32(hash_in),
        "cnt0": cnt[0],
        "cnt1": cnt[1],
        "rs_rev_diff_steps": rs_rev_diff_steps,
    }


def selftest_cpp_cross_check() -> bool:
    """Compile pgemm_proto.hpp with host g++ and cross-check every generator & GUnitSpec offset against Python."""
    cpp = r"""
    #include <cstdio>
    #include <cstdint>
    #include "pgemm_proto.hpp"
    int main() {
        using namespace pgemm;
        uint32_t h = FNV_BASIS;
        for (uint32_t i = 0; i < 64; ++i) {
            uint32_t s = xs32(seed_of(RG_RS, i, i + 3, i ^ 7));
            uint32_t v0 = f32_word(s);
            uint32_t v1 = bf16_act_pair(s, i % 3);
            uint32_t v2 = bf16_lo_pair(v1);
            uint32_t v3 = bf16_w_pair(s, i % 4, i * 5, i & 1);
            uint32_t j = l20_pos_j(i & 1, i & 7, (i >> 3) & 7, (i >> 1) & 1);
            uint32_t v4 = l20_tag_word(i & 1, j);
            uint32_t arr[5] = {v0, v1, v2, v3, v4};
            h = ccl::fnv1a_words(arr, 5, h);
        }
        uint32_t off0 = g_unit_out_off(0, 23) + g_unit_bytes(g_unit_spec(0, 23));
        uint32_t off1 = g_unit_out_off(1, 23) + g_unit_bytes(g_unit_spec(1, 23));
        std::printf("%08x %u %u\n", h, off0, off1);
        return 0;
    }
    """
    with tempfile.TemporaryDirectory() as td:
        src_p = Path(td) / "check.cpp"
        bin_p = Path(td) / "check"
        src_p.write_text(cpp)
        subprocess.check_call(["g++", "-std=c++17", "-O2", f"-I{HERE}", str(src_p), "-o", str(bin_p)])
        out = subprocess.check_output([str(bin_p)], text=True).strip().split()
    cpp_h = int(out[0], 16)
    cpp_off0 = int(out[1])
    cpp_off1 = int(out[2])

    h = FNV_BASIS
    for i in range(64):
        s = int(xs32_seq(seed_of(RG_RS, i, i + 3, i ^ 7), 1)[0])
        v0 = int(f32_word_vec(np.array([s], dtype=np.uint32))[0])
        v1 = int(bf16_act_pair_vec(np.array([s], dtype=np.uint32), i % 3)[0])
        v2 = int(bf16_lo_pair_vec(np.array([v1], dtype=np.uint32))[0])
        wkind = i % 4
        tile_j = i & 1
        word_idx = i * 5
        if wkind == WK_FP8IMG_PADGARB and tile_j == 1 and ((word_idx & 128) != 0) and (word_idx & 7) >= 4:
            v3 = 0x6000E000
        else:
            v3 = int(bf16_w_pair_vec(np.array([s], dtype=np.uint32), wkind if wkind != WK_FP8IMG_PADGARB else WK_FP8IMG, 0)[0])
        j = l20_pos_j(i & 1, i & 7, (i >> 3) & 7, (i >> 1) & 1)
        v4 = l20_tag_word(i & 1, j)
        h = fnv1a(np.array([v0, v1, v2, v3, v4], dtype=np.uint32), h)

    py_off0 = g_unit_out_off(0, 23) + g_unit_bytes(g_unit_spec(0, 23))
    py_off1 = g_unit_out_off(1, 23) + g_unit_bytes(g_unit_spec(1, 23))
    assert cpp_h == h, f"C++ vs Python generator hash mismatch: {cpp_h:#x} != {h:#x}"
    assert cpp_off0 == py_off0 and cpp_off1 == py_off1
    assert py_off0 + G_GUARD_BYTES <= BLK_BYTES - OFF_G_OUT
    assert py_off1 + G_GUARD_BYTES <= BLK_BYTES - OFF_G_OUT

    # Verify PADGARB immunity in golden model: valid columns 0..55 of u=1 and u=4 on G0 match clean WK_FP8IMG bit-for-bit
    for u_idx in (1, 4):
        g_pad = g_unit_golden(0, 0, u_idx, it=0, wkind_override=WK_FP8IMG_PADGARB)
        g_cln = g_unit_golden(0, 0, u_idx, it=0, wkind_override=WK_FP8IMG)
        t0_pad, t1_pad = g_pad["dst_tiles_2d"]
        t0_cln, t1_cln = g_cln["dst_tiles_2d"]
        assert np.array_equal(t0_pad.view(np.uint32), t0_cln.view(np.uint32))
        assert np.array_equal(t1_pad[:, :24].view(np.uint32), t1_cln[:, :24].view(np.uint32))
        assert np.all(np.abs(t1_pad[:, 24:]) > 1e18)

    # Verify RS cancellation iter 1 order sensitivity (0..7 != 7..0)
    _, fwd1, rev1 = rs_golden_step(1, 0, 0)
    assert not np.array_equal(fwd1, rev1)
    return True


# =====================================================================================================================
# Launch parameters & ProgramDescriptor builders
# =====================================================================================================================
@dataclass
class CounterBases:
    go: int = 0
    done: int = 0
    ldone: int = 0
    wr: tuple[int, int, int, int] = (0, 0, 0, 0)
    cnt: tuple[tuple[int, int], ...] = ((0, 0), (0, 0), (0, 0), (0, 0))


@dataclass
class LaunchSpec:
    name: str
    iter0: int
    n_rs: int
    n_ag: int
    n_emb: int
    n_l20: int
    n_g: int
    bases: CounterBases
    drop_chip: int = -1
    drop_role: int = -1
    drop_step: int = NONE
    n_chips: int = N_CHIPS
    loopback: bool = False

    @property
    def go_target(self) -> int:
        return u32(self.bases.go + 1)

    @property
    def done_target(self) -> int:
        return u32(self.bases.done + self.n_chips)

    @property
    def ldone_target(self) -> int:
        return u32(self.bases.ldone + N_LOCAL)

    def n_iters_of(self, name: str) -> int:
        return {
            "RS": self.n_rs,
            "AG": self.n_ag,
            "EMB": self.n_emb,
            "L20": self.n_l20,
            "G0": self.n_g,
            "G1": self.n_g,
        }[name]

    def drop_for(self, me: int, role: int) -> int:
        if me == self.drop_chip and role == self.drop_role:
            return u32(self.drop_step)
        return NONE


def xy16(xy: tuple[int, int]) -> int:
    return (int(xy[0]) & 0xFF) | ((int(xy[1]) & 0xFF) << 8)


def _crs(ttnn, names: list[str]):
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(*CORES[n]), ttnn.CoreCoord(*CORES[n])) for n in names]
    )


def alloc_blocks(ttnn, mesh) -> tuple[Any, int, dict[str, tuple[int, int]]]:
    """Allocate one 256 KB height-sharded L1 block per core in ORDER across the mesh."""
    crs = _crs(ttnn, ORDER)
    shard = ttnn.ShardSpec(crs, [BLK_BYTES // 1024, 256], ttnn.ShardOrientation.ROW_MAJOR)
    mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
    blk = ttnn.allocate_tensor_on_device(
        ttnn.Shape([len(ORDER) * (BLK_BYTES // 1024), 256]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, mem
    )
    base = int(blk.buffer_address())
    vxy = {}
    for n, (x, y) in CORES.items():
        vc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        vxy[n] = (int(vc.x), int(vc.y))
    return blk, base, vxy


def prep_sets(name: str, b: CounterBases) -> list[tuple[int, int]]:
    if name == "C":
        s = [
            (OFF_GO, u32(b.go)),
            (OFF_DONE, u32(b.done)),
            (OFF_LDONE, u32(b.ldone)),
        ]
        for p in range(N_PROD):
            s.append((OFF_WR + 16 * p, u32(b.wr[p])))
            s.append((OFF_RD + 16 * p, u32(b.wr[p])))
        return s
    if name in CCL_NAMES:
        p = PROD_OF[name]
        return [
            (OFF_GO, u32(b.go)),
            (OFF_CNT0, u32(b.cnt[p][0])),
            (OFF_CNT1, u32(b.cnt[p][1])),
            (OFF_CREDIT, u32(b.wr[p])),
        ]
    return [(OFF_GO, u32(b.go))]


def prep_program(ttnn, base: int, b: CounterBases):
    _, sha_int = kernel_src_sha()
    rt = ttnn.RuntimeArgs()
    for n in ORDER:
        sets = prep_sets(n, b)
        args = [u32(base), u32(BLK_BYTES), u32(len(sets))]
        for off, val in sets:
            args += [u32(off), u32(val)]
        args += [0] * (PREP_RT_COUNT - len(args))
        x, y = CORES[n]
        rt[x][y] = args
    kd = ttnn.KernelDescriptor(
        kernel_source=str(HERE / "pgemm_prep.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=_crs(ttnn, ORDER),
        compile_time_args=[],
        defines=[("PGEMM_SRC_SHA", str(sha_int))],
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=[])


def _make_cb(ttnn, blk, cb_id: int, off: int, npages: int, page: int, dt, tile_hw: tuple[int, int], crs):
    d = ttnn.cb_descriptor_from_sharded_tensor(cb_id, blk, address_offset=off, total_size=npages * page, core_ranges=crs)
    d.format_descriptors = [
        ttnn.CBFormatDescriptor(
            buffer_index=cb_id, data_format=dt, page_size=page, tile=ttnn.TileDescriptor(*tile_hw)
        )
    ]
    return d


def test_program(
    ttnn,
    blk,
    base: int,
    vxy: dict[str, tuple[int, int]],
    me: int,
    K: int,
    L: LaunchSpec,
    deadman: int,
    flavour: str = "sim",
    fabric: tuple[list[int], list[int], list[Any]] | None = None,
):
    loop = fabric is None
    _, sha_int = kernel_src_sha()
    dm = ttnn.DataMovementConfigDescriptor()
    common_defs = [("PGEMM_MODE", "1" if loop else "0"), ("PGEMM_SRC_SHA", str(sha_int))]
    dead_lo = u32(deadman)
    dead_hi = u32(deadman >> 32)

    # 1. C core (BRISC)
    ca = [0] * C_RT_FABRIC
    ca[CA_BASE] = u32(base)
    ca[CA_ME] = u32(me)
    ca[CA_K] = u32(K)
    ca[CA_GO] = L.go_target
    ca[CA_DONE] = L.done_target
    ca[CA_LDONE] = L.ldone_target
    ca[CA_NPROD] = N_PROD
    ca[CA_NLOCAL] = N_LOCAL
    for i, n in enumerate(LOCAL_NAMES):
        ca[CA_XY0 + i] = xy16(vxy[n])
    ca[CA_DEAD_LO] = dead_lo
    ca[CA_DEAD_HI] = dead_hi
    ca[CA_CHUNK] = STAGE_BYTES
    ca[CA_MYXY] = xy16(vxy["C"])
    if not loop:
        ca += [1] + [u32(v) for v in fabric[0]] + [1] + [u32(v) for v in fabric[1]]
    rt_c = ttnn.RuntimeArgs()
    rt_c[CORES["C"][0]][CORES["C"][1]] = ca
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(HERE / "pgemm_c.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=_crs(ttnn, ["C"]),
            compile_time_args=[],
            defines=common_defs,
            runtime_args=rt_c,
            config=dm,
        )
    ]

    # 2. CCL producer/reducer cores (RS, AG, EMB, L20) on BRISC
    def worker_args(name: str) -> list[int]:
        role = ROLE_OF[name]
        p = PROD_OF[name]
        a = [0] * P_RT_COUNT
        a[PA_BASE] = u32(base)
        a[PA_ME] = u32(me)
        a[PA_ROLE] = u32(role)
        a[PA_P] = u32(p)
        a[PA_CXY] = xy16(vxy["C"])
        a[PA_MYXY] = xy16(vxy[name])
        a[PA_NITER] = u32(L.n_iters_of(name))
        a[PA_ITER0] = u32(L.iter0)
        a[PA_GO] = L.go_target
        if name in CCL_NAMES:
            a[PA_WR] = u32(L.bases.wr[p])
            a[PA_CNT0] = u32(L.bases.cnt[p][0])
            a[PA_CNT1] = u32(L.bases.cnt[p][1])
        a[PA_DEAD_LO] = dead_lo
        a[PA_DEAD_HI] = dead_hi
        a[PA_DROP] = L.drop_for(me, role)
        a[PA_CHUNK] = CHUNK_MAX
        return a

    rt_ccl = ttnn.RuntimeArgs()
    for n in CCL_NAMES:
        x, y = CORES[n]
        rt_ccl[x][y] = worker_args(n)
    kernels.append(
        ttnn.KernelDescriptor(
            kernel_source=str(HERE / "pgemm_ccl.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=_crs(ttnn, CCL_NAMES),
            compile_time_args=[],
            defines=common_defs,
            runtime_args=rt_ccl,
            config=dm,
        )
    )

    # 3. RS TRISC reducer (pgemm_sum.cpp) on RS core
    cc_rs = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CB_LAND] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc_rs.unpack_to_dest_mode = modes
    kernels.append(
        ttnn.KernelDescriptor(
            kernel_source=str(HERE / "pgemm_sum.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=_crs(ttnn, ["RS"]),
            compile_time_args=[u32(base)],
            defines=[("MK_U2D", "2" if flavour == "sim" else "0"), ("PGEMM_SRC_SHA", str(sha_int))],
            runtime_args=ttnn.RuntimeArgs(),
            config=cc_rs,
        )
    )

    # 4. DENSE_GEMM data-movement (pgemm_g_dm.cpp) on G0 and G1 (BRISC)
    rt_g = ttnn.RuntimeArgs()
    for n in G_NAMES:
        x, y = CORES[n]
        rt_g[x][y] = worker_args(n)
    kernels.append(
        ttnn.KernelDescriptor(
            kernel_source=str(HERE / "pgemm_g_dm.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=_crs(ttnn, G_NAMES),
            compile_time_args=[],
            defines=[("PGEMM_SRC_SHA", str(sha_int))],
            runtime_args=rt_g,
            config=dm,
        )
    )

    # 5. DENSE_GEMM compute (pgemm_g_tr.cpp) on G0 (HiFi3) and G1 (HiFi2)
    for n, fid in (("G0", ttnn.MathFidelity.HiFi3), ("G1", ttnn.MathFidelity.HiFi2)):
        cc_g = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(HERE / "pgemm_g_tr.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=_crs(ttnn, [n]),
                compile_time_args=[u32(base)],
                defines=[("PGEMM_SRC_SHA", str(sha_int))],
                runtime_args=ttnn.RuntimeArgs(),
                config=cc_g,
            )
        )

    # 6. Circular Buffers
    rs_crs = _crs(ttnn, ["RS"])
    g_crs = _crs(ttnn, G_NAMES)
    cbs = [
        _make_cb(ttnn, blk, CB_LAND, OFF_LAND, 16, SLOT_CCL, ttnn.float32, (32, 32), rs_crs),
        _make_cb(ttnn, blk, CB_CTRL, OFF_CTRL, CTRL_PAGES, CTRL_PAGE, ttnn.uint32, (1, 32), rs_crs),
        _make_cb(ttnn, blk, CB_OUT, OFF_OUT, OUT_PAGES, SLOT_CCL, ttnn.float32, (32, 32), rs_crs),
        _make_cb(ttnn, blk, CB_W, OFF_GW, 8, 2048, ttnn.bfloat16, (32, 32), g_crs),
        _make_cb(ttnn, blk, CB_CTRL, OFF_GCTRL, CTRL_PAGES, CTRL_PAGE, ttnn.uint32, (1, 32), g_crs),
    ]
    gx_offs = (OFF_GX0, OFF_GX1, OFF_GX2, OFF_GX3)
    gxlo_offs = (OFF_GXLO0, OFF_GXLO1, OFF_GXLO2, OFF_GXLO3)
    go32_offs = (OFF_GO32_0, OFF_GO32_1, OFF_GO32_2, OFF_GO32_3)
    go16_offs = (OFF_GO16_0, OFF_GO16_1, OFF_GO16_2, OFF_GO16_3)
    for g in range(4):
        th = g_th(g)
        p16 = th * 64
        p32 = th * 128
        cbs.append(_make_cb(ttnn, blk, CB_X_BASE + g, gx_offs[g], 4, p16, ttnn.bfloat16, (th, 32), g_crs))
        cbs.append(_make_cb(ttnn, blk, CB_XLO_BASE + g, gxlo_offs[g], 4, p16, ttnn.bfloat16, (th, 32), g_crs))
        cbs.append(_make_cb(ttnn, blk, CB_O32_BASE + g, go32_offs[g], 4, p32, ttnn.float32, (th, 32), g_crs))
        cbs.append(_make_cb(ttnn, blk, CB_O16_BASE + g, go16_offs[g], 4, p16, ttnn.bfloat16, (th, 32), g_crs))

    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=list(fabric[2]) if fabric else [], cbs=cbs)


# =====================================================================================================================
# Readback & Verification
# =====================================================================================================================
def read_core_full(ttnn, dev_id: int, vxy: dict[str, tuple[int, int]], base: int, name: str) -> np.ndarray:
    vx, vy = vxy[name]
    raw = bytes(ttnn.cluster.read_from_core(dev_id, vx, vy, base, BLK_BYTES))
    return np.frombuffer(raw, dtype=np.uint32).copy()


def read_core_header(ttnn, dev_id: int, vxy: dict[str, tuple[int, int]], base: int, name: str) -> np.ndarray:
    vx, vy = vxy[name]
    raw = bytes(ttnn.cluster.read_from_core(dev_id, vx, vy, base, WIN_HEADER))
    return np.frombuffer(raw, dtype=np.uint32).copy()


def verify_chip(
    me: int,
    L: LaunchSpec,
    core_data: dict[str, np.ndarray],
    full_l1: bool,
    expect_term: bool = False,
) -> dict[str, Any]:
    """Verify a chip readback (either full 256 KB per core or 2 KB header window on R chips)."""
    p_img = poison_block(BLK_BYTES // 4)
    res: dict[str, Any] = {
        "chip": me,
        "full_l1": full_l1,
        "ok": 1,
        "g_ok": 1,
        "rs_ok": 1,
        "ag_ok": 1,
        "emb_ok": 1,
        "l20_ok": 1,
        "c_ok": 1,
        "poison_ok": 1,
        "pad_immunity_ok": 1,
        "rs_order_sensitive": 1,
        "errors": [],
        "cores": {},
    }

    def err(msg: str, role_key: str | None = None):
        res["ok"] = 0
        if role_key:
            res[role_key] = 0
        res["errors"].append(f"chip {me}: {msg}")

    for name in ORDER:
        w = core_data[name]
        rec = w[OFF_REC // 4 : OFF_REC // 4 + 32]
        rows = w[OFF_ROWS // 4 : OFF_ROWS // 4 + MAX_ROWS * ROW_WORDS].reshape(MAX_ROWS, ROW_WORDS)
        magic = int(rec[R_MAGIC])
        done = int(rec[R_DONE])
        status = int(rec[R_STATUS])
        stage = int(rec[R_STAGE])
        iters = int(rec[R_ITERS])
        hash0 = int(rec[R_HASH0])
        hash1 = int(rec[R_HASH1])
        bad = int(rec[R_BAD])
        res["cores"][name] = {
            "status": status,
            "stage": stage,
            "iters": iters,
            "hash0": f"{hash0:08x}",
            "hash1": f"{hash1:08x}",
            "bad": bad,
            "done": f"{done:08x}",
        }

        if magic != REC_MAGIC or done != DONE_MAGIC or stage != ST_CLOSED:
            err(f"{name} incomplete: magic={magic:#x} done={done:#x} stage={stage} status={status:#x}")
            continue
        if bad != 0:
            err(f"{name} in-kernel bad={bad}")

        if name in ("RS", "G0", "G1"):
            for tr_i, idx in enumerate((R_TR0_DONE, R_TR1_DONE, R_TR2_DONE)):
                if int(rec[idx]) != DONE_MAGIC:
                    err(f"{name} TRISC{tr_i} not done: {int(rec[idx]):#x}")

        if name == "C":
            exp_st = (STATUS_OK, STATUS_TERM) if expect_term else (STATUS_OK,)
            if status not in exp_st:
                err(f"C status={status:#x}", "c_ok")
            if int(w[OFF_GO // 4]) != L.go_target:
                err(f"C OFF_GO={int(w[OFF_GO // 4]):#x} != {L.go_target:#x}", "c_ok")
            if int(w[OFF_LDONE // 4]) != L.ldone_target:
                err(f"C OFF_LDONE={int(w[OFF_LDONE // 4]):#x} != {L.ldone_target:#x}", "c_ok")
            if full_l1:
                tail = w[C_END // 4 :]
                if not np.array_equal(tail, p_img[C_END // 4 :]):
                    err("C tail poison corrupted", "poison_ok")

        elif name in CCL_NAMES:
            role = ROLE_OF[name]
            rk = f"{name.lower()}_ok"
            p = PROD_OF[name]
            n_it = L.n_iters_of(name)
            exp_ccl = build_expected_ccl(me, role, n_it, L.iter0, L.bases.cnt[p][0], L.bases.cnt[p][1])

            if expect_term and role == ROLE_RS:
                if L.loopback or me != L.drop_chip:
                    if status != STATUS_TERM:
                        err(f"RS expected STATUS_TERM, got {status:#x}", rk)
                    if int(rec[R_TERM_AT]) != u32(L.drop_step):
                        err(f"RS R_TERM_AT={int(rec[R_TERM_AT])} != {u32(L.drop_step)}", rk)
                else:
                    if status not in (STATUS_OK, STATUS_TERM):
                        err(f"RS drop_chip expected STATUS_OK or STATUS_TERM, got {status:#x}", rk)
                done_steps = min(iters, len(exp_ccl["rows"]))
                for s_i in range(done_steps):
                    er = exp_ccl["rows"][s_i]
                    ar = rows[s_i]
                    if int(ar[W_LAND_HASH]) != er["land_hash"] or int(ar[W_RES_HASH]) != er["res_hash"]:
                        err(f"RS pre-TERM step {s_i} hash mismatch", rk)
            else:
                if status != STATUS_OK:
                    err(f"{name} status={status:#x} != STATUS_OK", rk)
                if iters != len(exp_ccl["rows"]):
                    err(f"{name} iters={iters} != {len(exp_ccl['rows'])}", rk)
                if hash0 != exp_ccl["hash_out"] or hash1 != exp_ccl["hash_in"]:
                    err(
                        f"{name} hash mismatch: out={hash0:#x}/{exp_ccl['hash_out']:#x} in={hash1:#x}/{exp_ccl['hash_in']:#x}",
                        rk,
                    )
                for s_i, er in enumerate(exp_ccl["rows"]):
                    ar = rows[s_i]
                    if (
                        int(ar[W_ITER]) != er["iter"]
                        or int(ar[W_SIZE]) != er["size"]
                        or int(ar[W_TARGET]) != er["target"]
                        or int(ar[W_LAND_HASH]) != er["land_hash"]
                        or int(ar[W_RES_HASH]) != er["res_hash"]
                    ):
                        err(f"{name} row {s_i} mismatch: got {ar.tolist()} vs {er}", rk)
                if role == ROLE_RS and n_it >= 2 and exp_ccl["rs_rev_diff_steps"] == 0:
                    err("RS cancellation step did not distinguish 0..7 from 7..0", "rs_order_sensitive")

                if full_l1:
                    res_actual = w[OFF_RES // 4 : (OFF_RES + 8 * SLOT_CCL) // 4]
                    if not np.array_equal(res_actual, exp_ccl["res_buf"]):
                        err(f"{name} OFF_RES buffer mismatch vs golden", rk)
                    tail = w[CCL_END // 4 :]
                    if not np.array_equal(tail, p_img[CCL_END // 4 :]):
                        err(f"{name} tail poison corrupted", "poison_ok")

        elif name in G_NAMES:
            gi = PROD_OF[name]
            exp_g_buf, exp_units, exp_hout, exp_hin = build_expected_g_out(me, gi, it=L.iter0 + L.n_g - 1)
            if expect_term and status == STATUS_TERM:
                if not (0 <= iters <= N_G_UNITS):
                    err(f"{name} TERM iters={iters} out of range", "g_ok")
                for u_i in range(min(iters, N_G_UNITS)):
                    ug = exp_units[u_i]
                    ar = rows[u_i]
                    if (
                        int(ar[GW_META]) != ug["meta"]
                        or int(ar[GW_OUT_OFF]) != ug["out_off"]
                        or int(ar[GW_OUT_BYTES]) != ug["out_bytes"]
                        or int(ar[GW_X_HASH]) != ug["x_hash"]
                        or int(ar[GW_XLO_HASH]) != ug["xlo_hash"]
                        or int(ar[GW_W_HASH]) != ug["w_hash"]
                        or int(ar[GW_OUT_HASH]) != ug["out_hash"]
                    ):
                        err(f"{name} pre-TERM unit {u_i} row mismatch", "g_ok")
                continue
            if status != STATUS_OK:
                err(f"{name} status={status:#x}", "g_ok")
            if L.n_g == 1:
                if hash0 != exp_hout or hash1 != exp_hin:
                    err(f"{name} rolling hash mismatch: out={hash0:#x}/{exp_hout:#x} in={hash1:#x}/{exp_hin:#x}", "g_ok")
            if iters != N_G_UNITS:
                err(f"{name} iters={iters} != {N_G_UNITS}", "g_ok")
            for u_i, ug in enumerate(exp_units):
                ar = rows[u_i]
                if (
                    int(ar[GW_META]) != ug["meta"]
                    or int(ar[GW_OUT_OFF]) != ug["out_off"]
                    or int(ar[GW_OUT_BYTES]) != ug["out_bytes"]
                    or int(ar[GW_X_HASH]) != ug["x_hash"]
                    or int(ar[GW_XLO_HASH]) != ug["xlo_hash"]
                    or int(ar[GW_W_HASH]) != ug["w_hash"]
                    or int(ar[GW_OUT_HASH]) != ug["out_hash"]
                ):
                    err(
                        f"{name} unit {u_i} row mismatch: got {[ hex(int(x)) for x in ar[:7] ]} vs "
                        f"{[ hex(ug[k]) for k in ('meta','out_off','out_bytes','x_hash','xlo_hash','w_hash','out_hash') ]}",
                        "g_ok",
                    )
            if full_l1:
                g_actual = w[OFF_G_OUT // 4 :]
                if not np.array_equal(g_actual, exp_g_buf):
                    for u_i, ug in enumerate(exp_units):
                        w0 = ug["out_off"] // 4
                        wn = ug["out_words"].size
                        if not np.array_equal(g_actual[w0 : w0 + wn], ug["out_words"]):
                            err(f"{name} unit {u_i} OFF_G_OUT payload mismatch", "g_ok")
                    err(f"{name} OFF_G_OUT buffer/guard mismatch", "poison_ok")
                if gi == 0:
                    for u_idx in (1, 4):
                        ug_pad = exp_units[u_idx]
                        ug_cln = g_unit_golden(me, 0, u_idx, it=L.iter0 + L.n_g - 1, wkind_override=WK_FP8IMG)
                        w0 = ug_pad["out_off"] // 4
                        wn = ug_pad["out_words"].size
                        act_w = g_actual[w0 : w0 + wn]
                        half = wn // 2
                        if not np.array_equal(act_w[:half], ug_cln["out_words"][:half]):
                            err(f"G0 unit {u_idx} pad-garbage contaminated tile 0", "pad_immunity_ok")

    return res
