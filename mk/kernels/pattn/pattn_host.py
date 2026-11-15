"""mk41 prefill attention block (stages pf03_pattn_sim / pf04_pattn_cards): host builder, whemu goldens, and rigs.

Single source of truth for constants: mk/kernels/pattn/pattn_common.hpp (parsed by consts()).
Provides:
  1. Bit-exact whemu goldens for all 11 operations in pattn_ops.cpp:
       - OP_IDX_STREAM: residue-8 split-HiFi2 scoring + newest-first streaming top-512 filter
         (1024-entry survivor buffer, compactions, tie-storm guard -> 2-pass 16-bit radix) + L20 candidate blocks
       - OP_COMPRESS: Full r2 stateful pair softmax + RMSNorm across pass boundaries, L20KV r1 RMSNorm + owner sharding
       - OP_SINKHORN: token-parallel quad-plane 4x4 Sinkhorn (256 tokens per 6-tile block, 20 iters) + fp64 reference
       - OP_RMSNORM, OP_HC_PRE, OP_HC_POST, OP_ROPE, OP_ROUTER, OP_ENGRAM (dequant + image mask + 2-phase gate),
         OP_DENSE_MM (HiFi3 standard + residue-8 split-HiFi2 mv_rs8), OP_WIN_HALO
  2. PattnOpsRig: ttnn host rig for pattn_ops.cpp (1 core for unit/fixture tests, or multi-core for chip throughput).
  3. SattRig + satt_golden + satt_reference: 20-core ttnn host rig and bit-exact whemu / fp64 reference for pattn_satt.cpp
     (supporting ring window, SATT_HALO_FLAG contiguous halo window, contiguous slice, and SATT_GATHER_FLAG gather).
"""
import hashlib
import json
import os
import re
import subprocess
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(MK)
HDR = os.path.join(HERE, "pattn_common.hpp")
SATT_KERNEL = os.path.join(HERE, "pattn_satt.cpp")
OPS_KERNEL = os.path.join(HERE, "pattn_ops.cpp")
PLAN = os.path.join(MK, "engine", "plan", "c04_plan.json")
DATA = os.path.join(HERE, "_data")

POISON32 = 0x7FC07FC0
F32 = np.float32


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
SATT_ARENA_BYTES = (C["SATT_ARENA_BYTES"] + 1023) // 1024 * 1024
OP_ARENA_BYTES = (C["OP_ARENA_BYTES"] + 1023) // 1024 * 1024

_W = None


def whemu():
    """Load the COMMITTED mk/tests/whemu.py (T093) as a private module and record its SHA."""
    global _W
    if _W is not None:
        return _W
    src = None
    try:
        src = subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "show", "HEAD:mk/tests/whemu.py"],
                             capture_output=True, text=True, check=True).stdout
    except Exception:
        src = None
    path = os.path.join(MK, "tests", "whemu.py")
    live = open(path).read()
    if not src:
        src = live
    mod = types.ModuleType("whemu_committed")
    mod.__file__ = path
    exec(compile(src, path, "exec"), mod.__dict__)
    mod.SHA = hashlib.sha256(src.encode()).hexdigest()[:16]
    mod.LIVE_SHA = hashlib.sha256(live.encode()).hexdigest()[:16]
    assert mod.DST_FP32_RULE in ("v2", "v3") and mod.DST_BF16_RULE in ("v2", "v3"), (mod.DST_FP32_RULE, mod.DST_BF16_RULE)
    _W = mod
    return mod


# =====================================================================================================================
# 1. Bit, Tile, and SFPU Primitives
# =====================================================================================================================
def f32(x):
    return np.asarray(x, F32)


def f32_bits(x):
    return np.ascontiguousarray(np.asarray(x, F32)).view(np.uint32)


def f32_bits_scalar(val):
    return int(np.ascontiguousarray(np.asarray(val, F32)).view(np.uint32).ravel()[0])


def u16_to_f32(u):
    return (np.asarray(u, np.uint16).astype(np.uint32) << 16).view(F32)


def b2f(bits):
    W = whemu()
    return W.u2f(np.asarray(bits, np.uint32))


def f2b(x):
    W = whemu()
    return W.f2u(f32(x))


def store(x):
    W = whemu()
    return W.ftz(f32(x))


def rne_bf16_bits(x):
    b = f32_bits(x).astype(np.uint64)
    r = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return (r >> 16).astype(np.uint16)


def rne_bf16(x):
    return u16_to_f32(rne_bf16_bits(x))


def key16(score_u16):
    b = np.asarray(score_u16, np.uint16).copy()
    b[b == 0x8000] = 0
    neg = (b & 0x8000) != 0
    return np.where(neg, (~b) & 0xFFFF, b | 0x8000).astype(np.uint16)


def mad(a, b, c):
    return whemu().sfpu.mad(f32(a), f32(b), f32(c))


def add(a, b):
    return whemu().sfpu.add(f32(a), f32(b))


def mul(a, b):
    return whemu().sfpu.mul(f32(a), f32(b))


def sub(a, b):
    return whemu().sfpu.add(f32(a), -f32(b))


def _swap_key(x):
    s = f2b(x).view(np.int32).astype(np.int64)
    return np.where(s < 0, -(s & 0x7FFFFFFF) - 1, s)


def vmax(a, b):
    a, b = np.broadcast_arrays(f32(a), f32(b))
    return np.where(_swap_key(a) >= _swap_key(b), a, b).astype(F32)


def vmin(a, b):
    a, b = np.broadcast_arrays(f32(a), f32(b))
    return np.where(_swap_key(a) <= _swap_key(b), a, b).astype(F32)


def recip(x):
    return whemu().sfpu.reciprocal(f32(x), 2)


def rsqrt(x):
    return whemu().sfpu.rsqrt(f32(x))


def sqrt(x):
    return whemu().sfpu.sqrt(f32(x))


def exp(x):
    return whemu().sfpu_run("exp", f32(x))


def sigmoid(x):
    return whemu().sfpu_run("sigmoid", f32(x))


def softplus(x):
    return whemu().sfpu_run("softplus", f32(x), params=[0x3F800000, 0x3F800000, 0x41A00000])


def copysgn(a, s):
    return b2f((f2b(a) & np.uint32(0x7FFFFFFF)) | (f2b(s) & np.uint32(0x80000000)))


def vabs(x):
    return b2f(f2b(x) & np.uint32(0x7FFFFFFF))


def _tile32_idx():
    r = np.arange(32)[:, None]
    c = np.arange(32)[None, :]
    return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15)


def _tile16_idx():
    r = np.arange(16)[:, None]
    c = np.arange(32)[None, :]
    return (c >> 4) * 256 + (r & 15) * 16 + (c & 15)


_T32_IDX = _tile32_idx()
_T16_IDX = _tile16_idx()


def from_f32_tile(words_1024):
    w = np.asarray(words_1024, np.uint32).reshape(-1)
    return w[_T32_IDX].view(F32).copy()


def to_f32_tile_words(arr32x32):
    a = np.ascontiguousarray(arr32x32, F32).view(np.uint32)
    out = np.zeros(1024, np.uint32)
    out[_T32_IDX] = a
    return out


def to_f32_tile_bytes(arr32x32):
    return to_f32_tile_words(arr32x32).tobytes()


def from_t16_tile(words_512):
    w = np.asarray(words_512, np.uint32).reshape(-1)
    return w[_T16_IDX].view(F32).copy()


def to_t16_tile_bytes(arr16x32):
    a = np.ascontiguousarray(arr16x32, F32).view(np.uint32)
    out = np.zeros(512, np.uint32)
    out[_T16_IDX] = a
    return out.tobytes()


def from_bf16_tile(u16_array, rows=32):
    idx = _T32_IDX if rows == 32 else _T16_IDX
    u = np.asarray(u16_array, np.uint16).reshape(-1)
    return u[idx].copy()


def to_bf16_tile_u16(arr, rows=32):
    idx = _T32_IDX if rows == 32 else _T16_IDX
    a = np.ascontiguousarray(arr, np.uint16)
    out = np.zeros(rows * 32, np.uint16)
    out[idx] = a
    return out


def to_bf16_tile_bytes(arr, rows=32):
    return to_bf16_tile_u16(arr, rows=rows).tobytes()


def _vec_elems():
    idx = np.zeros((32, 32), np.int64)
    for k in range(32):
        f, kk = divmod(k, 8)
        rg, par = divmod(kk, 2)
        for L in range(32):
            r = (f // 2) * 16 + 4 * rg + L // 8
            c = (f % 2) * 16 + 2 * (L % 8) + par
            idx[k, L] = 32 * r + c
    return idx


VEC = _vec_elems()


def tile_vecs(tile):
    return f32(np.asarray(tile, F32).reshape(-1)[VEC])


def vecs_tile(v):
    out = np.zeros(1024, F32)
    out[VEC.reshape(-1)] = f32(v).reshape(-1)
    return out.reshape(32, 32)


def rot1(v):
    v = f32(v)
    s = v.reshape(v.shape[:-1] + (4, 8))
    return np.roll(s, 1, axis=-1).reshape(v.shape)


def transp_bcast(v):
    v = f32(v)
    s = v.reshape(v.shape[:-1] + (4, 8))
    return [np.repeat(s[..., i:i + 1, :], 4, axis=-2).reshape(v.shape) for i in range(4)]


def lanes_allsum(v):
    r = rot1(rot1(rot1(rot1(v))))
    v = add(v, r)
    r = rot1(rot1(v))
    v = add(v, r)
    r = rot1(v)
    v = add(v, r)
    a, b, c, d = transp_bcast(v)
    out = add(add(a, b), add(c, d))
    return out


def tile_sumsq(tile):
    V = tile_vecs(tile)
    acc = np.zeros(32, F32)
    for k in range(32):
        acc = mad(V[k], V[k], acc)
    return lanes_allsum(acc)[0]


def tile_sum3(ta, tw, tb):
    A, Wt, B = tile_vecs(ta), tile_vecs(tw), tile_vecs(tb)
    acc = np.zeros(32, F32)
    for k in range(32):
        aw = mul(A[k], Wt[k])
        acc = mad(aw, B[k], acc)
    return lanes_allsum(acc)[0]


# =====================================================================================================================
# 2. Goldens for pattn_ops.cpp (OP 1..11)
# =====================================================================================================================
def split_q(q16):
    q = u16_to_f32(q16)
    hi = (f32_bits(q) & np.uint32(0xFFFE0000)).view(F32)
    lo = (q - hi).astype(F32)
    return hi, lo


def device_S(q16, ik16, H_pad=32, nc=8):
    W = whemu()
    H, D = q16.shape
    n = ik16.shape[0]
    qp = np.zeros((H_pad, D), np.uint16)
    qp[:H] = q16
    hi, lo = split_q(qp)
    kt = u16_to_f32(ik16).T.copy()
    d = np.zeros((H_pad, n), F32)
    idx32 = np.arange(32)
    for t in range(D // 32):
        sl = slice(32 * t, 32 * t + 32)
        hi_t, lo_t, kt_t = hi[:, sl], lo[:, sl], kt[sl]
        for r in range(nc):
            m = ((idx32 % nc) == r)[None, :]
            d = W.matmul_dst(np.where(m, hi_t, F32(0)), kt_t, "HiFi2", "fp32", dest0=d)
            d = W.matmul_dst(np.where(m, lo_t, F32(0)), kt_t, "HiFi2", "fp32", dest0=d)
    return d


def device_scores(q16, w16, ik16, H=None, nc=8):
    W = whemu()
    sf = W.sfpu
    H = q16.shape[0] if H is None else H
    S = device_S(q16, ik16, nc=nc)
    head = rne_bf16_bits(S)
    e = u16_to_f32(head)
    r = np.where(e < 0, F32(0), e).astype(F32)
    r = np.where(f32_bits(r) == 0x80000000, F32(0), r)
    wp = np.zeros(32, F32)
    wp[:H] = u16_to_f32(w16)
    prod_f = np.stack([sf.mul(r[h], np.full_like(r[h], wp[h])) for h in range(32)])
    prod = rne_bf16_bits(prod_f)
    p = u16_to_f32(prod)
    n = S.shape[1]
    top = np.zeros(n, F32)
    for h in range(16):
        top = sf.add(top, p[h])
    bot = np.zeros(n, F32)
    for h in range(16, 32):
        bot = sf.add(bot, p[h])
    tot = sf.add(top, bot)
    score = rne_bf16_bits(tot)
    return dict(S=S, head=head, prod=prod, score=score, key=key16(score))


def ref_scores_fp32(q16, w16, ik16):
    """Host fp32 reference scores for G-IDX (same q/k inputs in fp32 -> ReLU * w -> sum -> bf16 score)."""
    qf = u16_to_f32(q16).astype(np.float64)
    kf = u16_to_f32(ik16).astype(np.float64)
    wf = u16_to_f32(w16).astype(np.float64)[:, None]
    s = (qf @ kf.T).astype(F32)
    e = rne_bf16(s)
    r = np.maximum(e, F32(0))
    prod = rne_bf16((r * wf.astype(F32)).astype(F32))
    H = prod.shape[0]
    accs = []
    for c0 in range(0, H, 16):
        a = np.zeros(prod.shape[1], F32)
        for h in range(c0, min(H, c0 + 16)):
            a = (a + prod[h]).astype(F32)
        accs.append(a)
    tot = accs[0]
    for a in accs[1:]:
        tot = (tot + a).astype(F32)
    sc_u16 = rne_bf16_bits(tot)
    return u16_to_f32(sc_u16), sc_u16


def golden_streaming_topk_filter(scores_u16, n_c, k_target=512, surv_cap=1024, tie_storm_limit=2048, cand_bits=None):
    """Bit-exact golden of pattn_ops.cpp run_streaming_topk_filter (newest-first scan, survivor buffer, tie-storm guard)."""
    keys = key16(scores_u16[:n_c]).astype(np.int64)
    if surv_cap <= k_target or surv_cap > C["MAX_SURV_CAP"]:
        surv_cap = C["MAX_SURV_CAP"]
    if tie_storm_limit == 0:
        tie_storm_limit = C["DEFAULT_TIE_STORM_LIMIT"]
    use_cand = cand_bits is not None
    if use_cand:
        cand = np.asarray(cand_bits, np.uint8)

    theta = 0
    surv = []
    n_valid = 0
    compactions = 0
    ties_at_theta = 0
    tie_storm_trig = 0
    total_surv = 0

    for j in range(n_c - 1, -1, -1):
        if use_cand and cand[j >> 3] == 0:
            continue
        n_valid += 1
        kv = int(keys[j])
        if kv < theta:
            continue
        if compactions > 0 and kv == theta:
            ties_at_theta += 1
            if ties_at_theta > tie_storm_limit:
                tie_storm_trig = 1
                break
        surv.append((-kv, j))
        total_surv += 1
        if len(surv) == surv_cap:
            surv.sort()
            new_theta = -surv[k_target - 1][0]
            if compactions == 0 or new_theta != theta:
                theta = new_theta
                ties_at_theta = sum(1 for neg_k, _ in surv if -neg_k == theta)
            surv = surv[:k_target]
            compactions += 1
            if ties_at_theta > tie_storm_limit:
                tie_storm_trig = 1
                break

    if tie_storm_trig:
        valid_j = [j for j in range(n_c) if (not use_cand or cand[j >> 3] != 0)]
        n_valid = len(valid_j)
        k_sel = min(k_target, n_valid)
        if k_sel == 0:
            theta = 0
            sel_idx = np.zeros(0, np.uint32)
        else:
            pairs = [(-int(keys[j]), j) for j in valid_j]
            pairs.sort()
            theta = -pairs[k_sel - 1][0]
            sel_idx = np.sort(np.array([j for _, j in pairs[:k_sel]], dtype=np.uint32))
    else:
        surv.sort()
        k_sel = min(k_target, len(surv))
        if k_sel > 0:
            theta = -surv[k_sel - 1][0]
            if compactions == 0:
                ties_at_theta = sum(1 for neg_k, _ in surv[:k_sel] if -neg_k == theta)
            sel_idx = np.sort(np.array([j for _, j in surv[:k_sel]], dtype=np.uint32))
        else:
            sel_idx = np.zeros(0, np.uint32)

    padded = np.full(C["MAX_TOPK"], C["INVALID_IDX"], dtype=np.uint32)
    padded[:k_sel] = sel_idx
    return dict(
        topk_idx=sel_idx,
        topk_padded=padded,
        n_valid=n_valid,
        k_sel=k_sel,
        theta=theta,
        compactions=compactions,
        ties_at_theta=ties_at_theta,
        tie_storm_trig=tie_storm_trig,
        total_surv=total_surv,
    )


def exact_offline_topk(scores_u16, n_c, k_target=512, cand_bits=None):
    """Direct offline top-k by (key16 desc, index asc) over all valid entries 0..n_c-1."""
    keys = key16(scores_u16[:n_c]).astype(np.int64)
    if cand_bits is not None:
        cand = np.asarray(cand_bits, np.uint8)
        valid_j = np.array([j for j in range(n_c) if cand[j >> 3] != 0], dtype=np.int64)
    else:
        valid_j = np.arange(n_c, dtype=np.int64)
    if valid_j.size == 0 or k_target == 0:
        return np.zeros(0, np.uint32)
    vk = keys[valid_j]
    order = np.lexsort((valid_j, -vk))
    k_sel = min(k_target, valid_j.size)
    return np.sort(valid_j[order[:k_sel]].astype(np.uint32))


def golden_candidate_blocks(scores_u16, n_c, topk_blocks):
    keys = key16(scores_u16[:n_c]).astype(np.uint32)
    nb = (n_c + 7) // 8
    pinned_b = (n_c - 1) >> 3 if n_c > 0 else -1
    bkeys = np.zeros(nb, np.uint32)
    for b in range(nb):
        if b == pinned_b:
            bkeys[b] = C["PINNED_BLOCK_KEY"]
        else:
            sl = keys[8 * b:min(n_c, 8 * b + 8)]
            bkeys[b] = int(sl.max()) if sl.size else 0
    k_blk = min(topk_blocks, nb)
    cand_out = np.zeros(nb, np.uint8)
    if k_blk > 0:
        order = np.lexsort((np.arange(nb), -bkeys.astype(np.int64)))
        kept = order[:k_blk]
        cand_out[kept] = 1
    return dict(cand_out=cand_out, bkeys=bkeys, n_blk=k_blk)


def check_selection(ref_scores, dev_idx, k, cand_mask=None):
    """Adjudicate device top-k index set against reference scores with boundary tie excusal (T113)."""
    s = np.asarray(ref_scores, F32).copy()
    if cand_mask is not None:
        s = np.where(cand_mask, s, F32(-np.inf))
    n_valid = int(np.sum(np.isfinite(s))) if cand_mask is not None else s.size
    k_eff = min(k, n_valid)
    dev = np.asarray(dev_idx, np.int64)
    dev = dev[(dev >= 0) & (dev < s.size)]
    if k_eff == 0:
        return dict(ok=(dev.size == 0), n_above_miss=0, n_below_picked=0, n_tie=0, v_star=0.0, exact_frac=1.0)
    vstar = np.sort(s)[::-1][k_eff - 1]
    above = set(np.flatnonzero(s > vstar).tolist())
    tie = set(np.flatnonzero(s == vstar).tolist())
    picked = set(dev.tolist())
    miss_above = len(above - picked)
    picked_below = len(picked - (above | tie))
    ok = ( len(picked) == k_eff and miss_above == 0 and picked_below == 0 )
    # Tie-adjusted overlap fraction
    n_good = len(picked & above) + min(len(picked & tie), k_eff - len(above))
    return dict(
        ok=ok,
        n_above_miss=miss_above,
        n_below_picked=picked_below,
        n_tie=len(tie),
        v_star=float(vstar),
        exact_frac=float(n_good) / float(k_eff),
    )


def _pack_tile_vecs(v_f32):
    t = np.zeros(1024, F32)
    v = np.asarray(v_f32, F32).reshape(-1)
    t[:v.size] = v
    return t[VEC]


def _unpack_tile_vecs(vecs, D):
    out = np.zeros(1024, F32)
    out[VEC.reshape(-1)] = np.asarray(vecs, F32).reshape(-1)
    return out[:D].copy()


def golden_compressor(meta, arrays, eps=1e-20):
    """Bit-exact whemu model of OP_COMPRESS (r2 pair-state softmax pool + RMSNorm; r1 RMSNorm + owner sharding)."""
    W = whemu()
    sf = W.sfpu
    D = int(meta["D"])
    ratio = int(meta["ratio"])
    entry = int(meta.get("entry", 0))
    emits = bool(meta.get("emits", True))
    out = dict(
        ratio=ratio,
        emits=emits,
        owner=(entry >> 3) & 7,
        lslot=((entry >> 6) << 3) | (entry & 7),
        entry=entry,
    )
    if ratio == 2:
        slot = int(meta["start_pos"]) & 1
        kv1 = np.asarray(arrays["kv_state0"], F32).copy()
        sc1 = np.asarray(arrays["sc_state0"], F32).copy()
        kv1[slot] = np.asarray(arrays["kc"], F32)
        sc1[slot] = np.asarray(arrays["sc"], F32)
        out.update(kv_state1=kv1, sc_state1=sc1)
        if not emits:
            return out
        Vs0 = _pack_tile_vecs(sc1[0])[:16]
        Vs1 = _pack_tile_vecs(sc1[1])[:16]
        V0 = _pack_tile_vecs(kv1[0])[:16]
        V1 = _pack_tile_vecs(kv1[1])[:16]
        mx = vmax(Vs0, Vs1)
        e0 = store(exp(sub(Vs0, mx)))
        e1 = store(exp(sub(Vs1, mx)))
        inv = recip(add(e0, e1))
        w0 = mul(e0, inv)
        w1 = mul(e1, inv)
        p = store(mad(V1, w1, mul(V0, w0)))
        Vp = np.zeros((32, 32), F32)
        Vx = np.zeros((32, 32), F32)
        Vp[:16] = p
        Vx[:16] = store(rne_bf16(p))
        pooled_f32 = _unpack_tile_vecs(Vp, D)
        pooled_bf16 = rne_bf16_bits(_unpack_tile_vecs(Vx, D))
        out.update(pooled=pooled_f32, pooled_bf16=pooled_bf16)
    else:
        if not emits:
            return out
        Vx = _pack_tile_vecs(u16_to_f32(arrays["kv_bf16"]))
    Vw = _pack_tile_vecs(np.asarray(arrays["norm_w"], F32))
    acc = np.zeros(32, F32)
    for k in range(16):
        acc = sf.mad(Vx[k], Vx[k], acc)
    tot = lanes_allsum(acc)[0]
    r = sf.rsqrt(sf.mad(tot, F32(1.0 / D), F32(eps)))
    Vy = np.zeros((32, 32), F32)
    for k in range(16):
        xr = sf.mul(Vx[k], r)
        Vy[k] = store(rne_bf16(sf.mul(Vw[k], xr)))
    out["latent"] = rne_bf16_bits(_unpack_tile_vecs(Vy, D))
    return out


def pack_sinkhorn_m(m24_by_256n):
    nb = m24_by_256n.shape[1] // 256
    tiles = []
    for b in range(nb):
        mb = m24_by_256n[:, 256 * b:256 * (b + 1)].reshape(6, 32, 32)
        for t in range(6):
            tiles.append(vecs_tile(mb[t]))
    return np.stack(tiles, axis=0).astype(F32)


def unpack_sinkhorn_m(tiles):
    nb = tiles.shape[0] // 6
    blocks = []
    for b in range(nb):
        vecs = np.stack([tile_vecs(tiles[6 * b + t]) for t in range(6)], axis=0).reshape(24, 256)
        blocks.append(vecs)
    return np.concatenate(blocks, axis=1).astype(F32)


def golden_sinkhorn_tokens(m, scale, base, eps, iters=20):
    m = f32(m)
    pre = np.stack([store(add(sigmoid(mad(m[f], scale[0], base[f])), eps)) for f in range(4)])
    post = []
    for f in range(4):
        sy = sigmoid(mad(m[4 + f], scale[1], base[4 + f]))
        post.append(store(add(sy, sy)))
    post = np.stack(post)
    Cm = np.zeros((4, 4) + m.shape[1:], F32)
    for j in range(4):
        cs = [store(mad(m[8 + 4 * j + k], scale[2], base[8 + 4 * j + k])) for k in range(4)]
        mx = cs[0]
        for k in range(1, 4):
            mx = vmax(mx, cs[k])
        es = [store(exp(sub(cs[k], mx))) for k in range(4)]
        s = es[0]
        for k in range(1, 4):
            s = add(s, es[k])
        r = recip(s)
        for k in range(4):
            Cm[j, k] = store(mad(es[k], r, eps))

    def cols(Cm):
        for k in range(4):
            s = add(add(add(Cm[0, k], Cm[1, k]), Cm[2, k]), Cm[3, k])
            r = recip(add(s, eps))
            for j in range(4):
                Cm[j, k] = store(mul(Cm[j, k], r))

    def rows(Cm):
        for j in range(4):
            s = add(add(add(Cm[j, 0], Cm[j, 1]), Cm[j, 2]), Cm[j, 3])
            r = recip(add(s, eps))
            for k in range(4):
                Cm[j, k] = store(mul(Cm[j, k], r))

    cols(Cm)
    for _ in range(iters - 1):
        rows(Cm)
        cols(Cm)
    return pre, post, Cm


def fp64_sinkhorn(m24_by_n, scale, base, eps, iters=20):
    m = np.asarray(m24_by_n, dtype=np.float64)
    sc = np.asarray(scale, dtype=np.float64)
    bs = np.asarray(base, dtype=np.float64)
    ep = float(eps)
    pre = 1.0 / (1.0 + np.exp(-(m[0:4] * sc[0] + bs[0:4, None]))) + ep
    post = 2.0 / (1.0 + np.exp(-(m[4:8] * sc[1] + bs[4:8, None])))
    c = (m[8:24] * sc[2] + bs[8:24, None]).reshape(4, 4, -1)
    c_max = np.max(c, axis=1, keepdims=True)
    e = np.exp(c - c_max)
    comb = e / np.sum(e, axis=1, keepdims=True) + ep
    comb = comb / (np.sum(comb, axis=0, keepdims=True) + ep)
    for _ in range(iters - 1):
        comb = comb / (np.sum(comb, axis=1, keepdims=True) + ep)
        comb = comb / (np.sum(comb, axis=0, keepdims=True) + ep)
    return pre.astype(F32), post.astype(F32), comb.astype(F32)


def golden_rmsnorm(x_tiles, w_tiles, inv_n, eps):
    tot = F32(tile_sumsq(x_tiles[0]))
    for t in range(1, len(x_tiles)):
        tot = add(tot, tile_sumsq(x_tiles[t]))
    r = rsqrt(mad(tot, inv_n, eps))
    y = np.stack([store(rne_bf16(mul(w_tiles[t], mul(x_tiles[t], r)))) for t in range(len(x_tiles))])
    return y, F32(tot), F32(r)


def golden_hc_pre(X, p):
    y = mul(X[0], p[0])
    y = mad(X[1], p[1], y)
    y = mad(X[2], p[2], y)
    y = mad(X[3], p[3], y)
    return store(rne_bf16(y))


def golden_hc_post(x, R, post, comb):
    out = []
    for j in range(4):
        s = mul(R[0], comb[0][j])
        s = mad(R[1], comb[1][j], s)
        s = mad(R[2], comb[2][j], s)
        s = mad(R[3], comb[3][j], s)
        out.append(store(rne_bf16(mad(x, post[j], s))))
    return np.stack(out)


def golden_rope(x, c, s, inverse=False):
    x, c, s = f32(x), f32(c), f32(s)
    re_part, im_part = x[..., 0::2], x[..., 1::2]
    cc, ss = c[..., 0::2], s[..., 0::2]
    t = mul(im_part, ss)
    u = mul(re_part, ss)
    if not inverse:
        re2, im2 = mad(re_part, cc, -t), mad(im_part, cc, u)
    else:
        re2, im2 = mad(re_part, cc, t), mad(im_part, cc, -u)
    y = np.empty_like(x)
    y[..., 0::2] = store(rne_bf16(re2))
    y[..., 1::2] = store(rne_bf16(im2))
    return y


def order_key_u32(bits):
    u = np.asarray(bits, np.uint32).copy()
    u[u == np.uint32(0x80000000)] = 0
    return np.where(u >> 31, ~u, u | np.uint32(0x80000000)).astype(np.uint32)


def golden_router(logits_tile, bias_tile, n_valid, eps, rscale):
    s = store(sqrt(store(softplus(logits_tile))))
    key = store(add(s, bias_tile))
    k_flat = order_key_u32(f2b(key.reshape(-1)[:n_valid])).astype(np.int64)
    idx_top6 = np.lexsort((np.arange(n_valid), -k_flat))[:6].astype(np.uint32)
    sv = s.reshape(-1)[idx_top6]
    sm = add(add(add(add(add(sv[0], sv[1]), sv[2]), sv[3]), sv[4]), sv[5])
    r = recip(add(sm, eps))
    w = np.array([store(mul(mul(sv[k], r), rscale)) for k in range(6)], F32).reshape(-1)
    return dict(s=s, key=key, idx_top6=idx_top6, w=w)


def e4m3_e8m0_to_bf16_bits(b, sc):
    b = np.asarray(b, np.int64)
    sc = np.asarray(sc, np.int64)
    b, sc = np.broadcast_arrays(b, sc)
    sign = (b & 0x80) << 8
    e = (b >> 3) & 0xF
    m = b & 7
    M = np.where(e > 0, 8 + m, m)
    E = np.where(e > 0, e - 10, -9) + sc - 127
    p = np.where(M >= 8, 3, np.where(M >= 4, 2, np.where(M >= 2, 1, 0)))
    ebf = E + p + 127
    normal = sign | (np.clip(ebf, 0, 255) << 7) | ((M << np.clip(7 - p, 0, 7)) & 0x7F)

    def rne_shift(x, s):
        s = np.asarray(s, np.int64)
        big = s >= 31
        s1 = np.clip(s, 1, 30)
        q = x >> s1
        rem = x & ((1 << s1) - 1)
        half = 1 << (s1 - 1)
        q = np.where((rem > half) | ((rem == half) & ((q & 1) == 1)), q + 1, q)
        return np.where(big, 0, q)

    s149 = E + 149
    v149 = np.where(s149 >= 0, M << np.clip(s149, 0, 40), rne_shift(M, -s149))
    sub_v = sign | rne_shift(v149, np.full_like(v149, 16))
    out = np.where(ebf >= 255, sign | 0x7F80, np.where(ebf >= 1, normal, sub_v))
    out = np.where((e == 0) & (m == 0), sign, out)
    out = np.where((sc == 255) | ((e == 15) & (m == 7)), 0x7FC0, out)
    return out.astype(np.uint16)


def golden_engram_dequant(raw_rows_u8, img_mask=0, use_img_mask=False):
    raw = np.asarray(raw_rows_u8, np.uint8)
    nrows = raw.shape[0]
    b = raw[:, :256]
    sc = np.repeat(raw[:, 256:264], 32, axis=1)
    out = e4m3_e8m0_to_bf16_bits(b, sc)
    if use_img_mask:
        for r in range(nrows):
            if (img_mask >> r) & 1:
                out[r, :] = 0
    return out


def golden_engram_gate(h_tiles, k_tiles, w_tiles, v_tiles, inv_n, eps, sdim, clampv):
    nc, nt = h_tiles.shape[0], h_tiles.shape[1]
    gates = []
    dots = []
    out_tiles = np.zeros_like(h_tiles)
    for c in range(nc):
        hh = kk = hwk = None
        for t in range(nt):
            a = tile_sumsq(h_tiles[c, t])
            b = tile_sumsq(k_tiles[c, t])
            cw = tile_sum3(h_tiles[c, t], w_tiles[c, t], k_tiles[c, t])
            hh = F32(a) if hh is None else add(hh, a)
            kk = F32(b) if kk is None else add(kk, b)
            hwk = F32(cw) if hwk is None else add(hwk, cw)
        r1 = rsqrt(mad(hh, inv_n, eps))
        r2 = rsqrt(mad(kk, inv_n, eps))
        rstd = mul(r1, r2)
        dot = mul(mul(hwk, rstd), sdim)
        m = vmax(vabs(dot), clampv)
        sq = copysgn(sqrt(m), dot)
        g = F32(store(sigmoid(sq)))
        d = F32(store(dot))
        gates.append(g)
        dots.append(d)
        for t in range(nt):
            out_tiles[c, t] = store(rne_bf16(mad(v_tiles[t], g, h_tiles[c, t])))
    return dict(out=out_tiles, gates=np.array(gates, F32).reshape(-1), dots=np.array(dots, F32).reshape(-1))


def golden_dense_mm_hifi3(A_u16, B_u16, round_bf16=False):
    """A_u16 [32, K] bf16, B_u16 [K, N] bf16 -> [Nt, 32, 32] fp32 (or bf16-rounded fp32 if round_bf16)."""
    W = whemu()
    A = u16_to_f32(A_u16)
    B = u16_to_f32(B_u16)
    Nt = B.shape[1] // 32
    D = W.matmul_dst(A, B, "HiFi3", "fp32")
    if round_bf16:
        D = store(rne_bf16(D))
    return np.stack([D[:, 32 * nt:32 * (nt + 1)] for nt in range(Nt)])


def rs8_rows(x_f32):
    W = whemu()
    x = f32(x_f32)
    hi = W.u2f(W.f2u(x) & np.uint32(0xFFFE0000))
    lo = (x - hi).astype(F32)
    rows = np.zeros((16, x.size), F32)
    for r in range(8):
        rows[r, r::8] = hi[r::8]
        rows[8 + r, r::8] = lo[r::8]
    return rows


def golden_mv_rs8(x_u16, W_u16, X_mhc_tiles=None, inv_n=None, eps=1e-20):
    """Residue-8 split-row HiFi2 mv_rs8: x_u16 [K] bf16, W_u16 [K, N] bf16 -> [N] fp32."""
    W = whemu()
    x_f = u16_to_f32(x_u16)
    W_f = u16_to_f32(W_u16)
    rinv = None
    tot_mhc = None
    if X_mhc_tiles is not None:
        tot_mhc = F32(tile_sumsq(X_mhc_tiles[0]))
        for t in range(1, len(X_mhc_tiles)):
            tot_mhc = add(tot_mhc, tile_sumsq(X_mhc_tiles[t]))
        rinv = F32(rsqrt(mad(tot_mhc, inv_n, eps)))
    D = W.matmul_dst(rs8_rows(x_f), W_f, "HiFi2", "fp32")
    T = [add(add(D[i], D[4 + i]), add(D[8 + i], D[12 + i])) for i in range(4)]
    tot = add(add(T[0], T[1]), add(T[2], T[3]))
    if rinv is not None:
        tot = mul(tot, rinv)
    return dict(y=store(tot), rinv=rinv, tot_mhc=tot_mhc)


def golden_win_halo(p, floor_pos, base_pos, halo_mode, dram_rows_u16=None):
    w_start = (p - 127) if p >= floor_pos + 127 else floor_pos
    w_len = (p - w_start + 1) if p >= w_start else 0
    desc = np.zeros((128, 3), np.uint32)
    rows_out = np.zeros((128, dram_rows_u16.shape[1]), np.uint16) if dram_rows_u16 is not None else None
    for s in range(128):
        if halo_mode:
            ok = s < w_len
            abs_pos = (w_start + s) if ok else C["INVALID_IDX"]
            page_id = (abs_pos - base_pos) if ok else C["INVALID_IDX"]
        else:
            d = ((p & 127) + 128 - s) & 127
            ok = (p - d) >= floor_pos
            abs_pos = (p - d) if ok else C["INVALID_IDX"]
            page_id = s if ok else C["INVALID_IDX"]
        desc[s, 0] = 1 if ok else 0
        desc[s, 1] = abs_pos
        desc[s, 2] = page_id
        if rows_out is not None and ok:
            rows_out[s] = dram_rows_u16[page_id]
    return dict(desc=desc, rows=rows_out, w_start=w_start, w_len=w_len)


# =====================================================================================================================
# 3. PattnOpsRig (ttnn host rig for pattn_ops.cpp)
# =====================================================================================================================
OP_U2D = ("S", "FIN0", "FIN1", "FIN2")
OP_CBS = {
    "KVR": ("bf16", 32, 32),
    "K": ("bf16", 32, 32),
    "QEXP": ("bf16", 32, 32),
    "W": ("bf16", 32, 32),
    "S": ("fp32", 32, 32),
    "HEAD": ("fp32", 32, 32),
    "PROD": ("fp32", 32, 32),
    "SCORE": ("fp32", 32, 32),
    "FIN0": ("fp32", 32, 32),
    "FIN1": ("fp32", 32, 32),
    "FIN2": ("fp32", 32, 32),
    "FOUT": ("fp32", 32, 32),
    "GATES": ("fp32", 32, 32),
}


def op_cb_layout():
    rows = []
    for name, (fmt, th, tw) in OP_CBS.items():
        cb = C["CB_OP_" + name]
        off = C["OFF_OP_" + name]
        pg = C["PG_OP_" + name]
        npg = C["NP_OP_" + name]
        assert pg == th * tw * (2 if fmt == "bf16" else 4), (name, pg)
        rows.append(dict(name=name, cb=cb, off=off, page=pg, pages=npg, fmt=fmt, tile=(th, tw), u2d=name in OP_U2D))
    rows.sort(key=lambda r: r["off"])
    end = 0
    for r in rows:
        assert r["off"] >= end and r["off"] % 64 == 0, r
        end = r["off"] + r["page"] * r["pages"]
    assert end <= C["OFF_OP_Q_RAW"], (end, C["OFF_OP_Q_RAW"])
    assert C["OFF_OP_SYNC"] + C["SZ_OP_SYNC"] <= C["OP_ARENA_BYTES"] <= OP_ARENA_BYTES
    return rows


class PattnOpsRig:
    """Single-core or multi-core ttnn host rig for pattn_ops.cpp."""

    def __init__(self, dev, max_ik_pages=512, max_out_pages=64, deadman=2_000_000_000, cells_list=None):
        import torch
        import ttnn

        self.ttnn = ttnn
        self.torch = torch
        self.dev = dev
        self.cbs = op_cb_layout()
        self.cells = cells_list if cells_list is not None else [(1, 1)]
        self.ncores = len(self.cells)
        self.max_ik_pages = max(max_ik_pages, 16)
        self.max_out_pages = max(max_out_pages, 16)
        self.deadman = deadman
        self.epoch = 0

        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in self.cells])
        self.crs = crs
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs, [1, OP_ARENA_BYTES // 4], ttnn.ShardOrientation.ROW_MAJOR),
        )
        init = torch.full((self.ncores, OP_ARENA_BYTES // 4), POISON32, dtype=torch.int32)
        for c in range(self.ncores):
            init[c, C["OFF_OP_SYNC"] // 4:(C["OFF_OP_SYNC"] + C["SZ_OP_SYNC"]) // 4] = 0
        self.arena_t = ttnn.from_torch(init, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mem)
        self.arena_addr = self.arena_t.buffer_address()
        assert self.arena_addr % 64 == 0, hex(self.arena_addr)

        ik_host = torch.zeros((self.max_ik_pages, C["D_IDX"]), dtype=torch.bfloat16)
        self.ik_t = ttnn.from_torch(ik_host, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.ik_addr = self.ik_t.buffer_address()

        out_host = torch.full((self.max_out_pages, 1024), POISON32, dtype=torch.int32)
        self.out_t = ttnn.from_torch(out_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                                     memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.out_addr = self.out_t.buffer_address()
        self.ik_ct = list(ttnn.TensorAccessorArgs(self.ik_t).get_compile_time_args())
        self.out_ct = list(ttnn.TensorAccessorArgs(self.out_t).get_compile_time_args())

    def load_ik_dram(self, rows_u16):
        import torch
        import ttnn
        buf = np.zeros((self.max_ik_pages, C["D_IDX"]), np.uint16)
        n = min(len(rows_u16), self.max_ik_pages)
        buf[:n] = np.asarray(rows_u16[:n], np.uint16)
        src = ttnn.from_torch(torch.from_numpy(buf.view(np.int16)).view(torch.bfloat16),
                              dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(src, self.ik_t)

    def run_arena(self, arena_u32_per_core):
        import torch
        import ttnn
        self.epoch += 1
        src = ttnn.from_torch(torch.from_numpy(arena_u32_per_core.view(np.int32)),
                              dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(src, self.arena_t)

        cb_descs = []
        for r in self.cbs:
            d = ttnn.cb_descriptor_from_sharded_tensor(
                r["cb"], self.arena_t, address_offset=r["off"],
                total_size=r["page"] * r["pages"], core_ranges=self.crs
            )
            dt_fmt = ttnn.bfloat16 if r["fmt"] == "bf16" else ttnn.float32
            d.format_descriptors = [ttnn.CBFormatDescriptor(
                buffer_index=r["cb"], data_format=dt_fmt, page_size=r["page"],
                tile=ttnn.TileDescriptor(*r["tile"])
            )]
            cb_descs.append(d)

        rt_common = [self.epoch, self.arena_addr, self.ik_addr, self.out_addr, self.deadman]
        u2d = "2" if os.environ.get("TT_METAL_SIMULATOR") else "0"
        defines = [("MK_U2D", u2d), ("INP_FLOAT32", "1")]
        cc_modes = [ttnn.UnpackToDestMode.Default] * 64
        for r in self.cbs:
            if r["u2d"]:
                cc_modes[r["cb"]] = ttnn.UnpackToDestMode.UnpackToDestFp32

        def make_rt():
            rt = ttnn.RuntimeArgs()
            for x, y in self.cells:
                rt[x][y] = list(rt_common)
            return rt

        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
        )
        cc.unpack_to_dest_mode = cc_modes

        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=OPS_KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=self.out_ct,
                defines=defines,
                runtime_args=make_rt(),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                ),
            ),
            ttnn.KernelDescriptor(
                kernel_source=OPS_KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=self.ik_ct,
                defines=defines,
                runtime_args=make_rt(),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0
                ),
            ),
            ttnn.KernelDescriptor(
                kernel_source=OPS_KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=[self.arena_addr],
                defines=defines,
                runtime_args=[],
                config=cc,
            ),
        ]
        prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cb_descs)
        t0 = time.perf_counter()
        ttnn.generic_op([self.arena_t, self.ik_t, self.out_t], prog)
        ttnn.synchronize_device(self.dev)
        dt_s = time.perf_counter() - t0
        raw = ttnn.to_torch(self.arena_t).numpy().view(np.uint32)
        return raw, dt_s

    def make_empty_arena(self):
        ar = np.full((self.ncores, OP_ARENA_BYTES // 4), POISON32, dtype=np.uint32)
        ar[:, C["OFF_OP_SYNC"] // 4:(C["OFF_OP_SYNC"] + C["SZ_OP_SYNC"]) // 4] = 0
        return ar

    def check_done(self, raw):
        s_off = C["OFF_OP_SYNC"] // 4
        sync = raw[:, s_off:s_off + C["SZ_OP_SYNC"] // 4]
        diag = [int(sync[c, C["W_OP_DIAG"]]) for c in range(self.ncores)]
        dead = [(c, hex(d)) for c, d in enumerate(diag) if (d >> 16) == 0xDEAD]
        done = {}
        for k in ("W_OP_DONE_BR", "W_OP_DONE_NC", "W_OP_DONE_TR0", "W_OP_DONE_TR1", "W_OP_DONE_TR2"):
            done[k] = [int(sync[c, C[k]]) for c in range(self.ncores)]
        ok = (not dead) and all(v == 1 for vals in done.values() for v in vals)
        return ok, sync, dead, done


# =====================================================================================================================
# 4. SATT 20-core Rig (pattn_satt.cpp) and Goldens
# =====================================================================================================================
SATT_N = C["N_SATT_CORES"]
SATT_N_WIN = C["N_WIN"]
SATT_ROWS = C["ROWS"]
SATT_U2D = ("MASK", "S", "GMAX", "LG", "SINK", "M", "COMB", "RB", "CS")
SATT_CBS = {
    "KVR": ("bf16", 32, 32), "K": ("bf16", 32, 32), "QT": ("bf16", 32, 32),
    "MASK": ("fp32", 32, 32), "S": ("fp32", 32, 32), "LMAX": ("fp32", 32, 32),
    "GMAX": ("fp32", 32, 32), "PT": ("bf16", 32, 32), "L": ("fp32", 32, 32),
    "P": ("bf16", 16, 32), "O": ("fp32", 16, 32), "LG": ("fp32", 32, 32),
    "SINK": ("fp32", 32, 32), "M": ("fp32", 32, 32), "R": ("fp32", 32, 32),
    "COMB": ("fp32", 16, 32), "RB": ("fp32", 16, 32), "OB": ("bf16", 16, 32),
    "CS": ("fp32", 32, 32), "OUT": ("bf16", 16, 32),
}


def satt_cb_layout():
    rows = []
    for name, (fmt, th, tw) in SATT_CBS.items():
        cb, off, pg, npg = C["CB_" + name], C["OFF_" + name], C["PG_" + name], C["NP_" + name]
        assert pg == th * tw * (2 if fmt == "bf16" else 4), (name, pg)
        rows.append(dict(name=name, cb=cb, off=off, page=pg, pages=npg, fmt=fmt, tile=(th, tw), u2d=name in SATT_U2D))
    rows.sort(key=lambda r: r["off"])
    end = 0
    for r in rows:
        assert r["off"] >= end and r["off"] % 64 == 0, r
        end = r["off"] + r["page"] * r["pages"]
    assert end <= C["OFF_RBUILD"], (end, C["OFF_RBUILD"])
    assert C["OFF_SYNC"] + C["SZ_SYNC"] <= C["SATT_ARENA_BYTES"] <= SATT_ARENA_BYTES
    return rows


def satt_cells():
    plan = json.load(open(PLAN))
    roles = plan["chips"][1]["roles"]
    by_idx = {}
    for xy, name in roles.items():
        m = re.fullmatch(r"A(\d+)", name)
        if m and int(m.group(1)) < SATT_N:
            x, y = (int(v) for v in xy.split(","))
            by_idx[int(m.group(1))] = (x, y)
    assert sorted(by_idx) == list(range(SATT_N)), sorted(by_idx)
    return [by_idx[i] for i in range(SATT_N)]


def satt_role_of(c, dt):
    r = C["ROLE_WINDOW"] if c < SATT_N_WIN else 0
    if c == SATT_N_WIN:
        r |= C["ROLE_RED"]
    if SATT_N_WIN <= c < SATT_N_WIN + dt:
        r |= C["ROLE_COMB"]
        if c >= SATT_N_WIN + dt - 2:
            r |= C["ROLE_ROPE"]
    return r


def satt_valid_mask(pos, floor_pos, n_sel, halo_mode=False):
    val = np.zeros((SATT_N, SATT_ROWS), dtype=bool)
    w_start = (pos - 127) if pos >= floor_pos + 127 else floor_pos
    w_len = (pos - w_start + 1) if pos >= w_start else 0
    for c in range(SATT_N_WIN):
        for k in range(SATT_ROWS):
            s = c * SATT_ROWS + k
            if halo_mode:
                val[c, k] = s < w_len
            else:
                d = ((pos & 127) + 128 - s) & 127
                val[c, k] = (pos - d) >= floor_pos
    for c in range(SATT_N_WIN, SATT_N):
        for k in range(SATT_ROWS):
            val[c, k] = (c - SATT_N_WIN) * SATT_ROWS + k < n_sel
    return val


def _colsum_stock(W, T):
    a = W.sfpu.add
    T = W.ftz(np.asarray(T, F32))
    X = []
    for i in range(4):
        U = a(T[i], a(T[4 + i], a(T[8 + i], T[12 + i])))
        L = a(T[16 + i], a(T[20 + i], a(T[24 + i], T[28 + i])))
        X.append(a(U, L))
    return W.ftz(a(a(X[0], X[1]), a(X[2], X[3])))


def _colmax_exact(T):
    return np.max(np.asarray(T, F32), axis=0)


def satt_golden(inp):
    """Bit-exact whemu model of pattn_satt.cpp across all 20 A-cores."""
    W = whemu()
    sf = W.sfpu
    dt = inp["dt"]
    D = dt * 32
    pos, floor_pos, n_sel = int(inp["pos"]), int(inp["floor_pos"]), int(inp["n_sel"])
    halo_mode = bool(inp.get("halo_mode", False))
    scale = F32(inp["scale"])
    val = satt_valid_mask(pos, floor_pos, n_sel, halo_mode=halo_mode)

    qT = np.zeros((D, 32), F32)
    qT[:, :8] = u16_to_f32(inp["q_u16"]).T

    kv_f32 = u16_to_f32(inp["kv_u16"])
    kv_masked = np.where(val[:, :, None], kv_f32, F32(0.0))

    s_prime = np.zeros((SATT_N, 32, 32), F32)
    local_max = np.zeros((SATT_N, 32), F32)
    neg_inf = np.uint32(C["F32_NEG_INF"]).view(F32)
    neg_1e30 = np.uint32(C["F32_NEG_1E30"]).view(F32)

    for c in range(SATT_N):
        ST = W.matmul_dst(kv_masked[c], qT, "HiFi3", "fp32")
        mask = np.where(val[c][:, None], F32(0.0), neg_inf) * np.ones((1, 32), F32)
        s2 = sf.add(sf.mul(ST, scale), mask.astype(F32))
        s_prime[c] = s2
        local_max[c] = _colmax_exact(W.ftz(s2))

    G = np.zeros((32, 32), F32)
    G[20:] = neg_1e30
    for c in range(SATT_N):
        G[c, :8] = local_max[c, :8]
    M_vec = _colmax_exact(G)

    l_rows = np.zeros((SATT_N, 32), F32)
    P_all = np.zeros((SATT_N, 16, 32), F32)
    O_part = np.zeros((SATT_N, dt, 16, 32), F32)

    for c in range(SATT_N):
        x = sf.add(s_prime[c], (-M_vec)[None, :] * np.ones((32, 1), F32))
        e = W.ftz(sf.exp(x))
        l_rows[c] = _colsum_stock(W, e)
        pt = W.pack_fp32_to_bf16(e, "rna")
        P = np.ascontiguousarray(pt.T[:16])
        P_all[c] = P
        o_c = W.matmul_dst(P, kv_masked[c], "HiFi3", "fp32")
        for j in range(dt):
            O_part[c, j] = o_c[:, 32 * j:32 * (j + 1)]

    LG = np.zeros((32, 32), F32)
    for c in range(SATT_N):
        LG[c, :8] = l_rows[c, :8]
    Lsum = _colsum_stock(W, LG)
    sink_row = np.zeros(32, F32)
    sink_row[:8] = np.asarray(inp["sink_f32"], F32)[:8]
    st = W.ftz(sf.add(sink_row, -M_vec))
    den = W.ftz(sf.add(Lsum, W.ftz(sf.exp(st))))
    r_vec = W.ftz(sf.reciprocal(den))

    Rt = np.zeros((16, 32), F32)
    Rt[:8] = r_vec[:8, None]
    out_pre_u16 = np.zeros((8, D), np.uint16)
    out_u16 = np.zeros((8, D), np.uint16)

    for j in range(dt):
        acc = O_part[0, j].copy()
        for c in range(1, SATT_N):
            acc = W.ftz(sf.add(acc, O_part[c, j]))
        o_j = W.ftz(sf.mul(acc, Rt))
        ob_j = W.pack_fp32_to_bf16(o_j, "rna")
        ob_u16 = (f32_bits(ob_j[:8]) >> 16).astype(np.uint16)
        out_pre_u16[:, 32 * j:32 * (j + 1)] = ob_u16
        if j < dt - 2:
            out_u16[:, 32 * j:32 * (j + 1)] = ob_u16
        else:
            rj = j - (dt - 2)
            cs = np.asarray(inp["cos_f32"], F32)[16 * rj:16 * (rj + 1)][None, :]
            sn = np.asarray(inp["sin_f32"], F32)[16 * rj:16 * (rj + 1)][None, :]
            a, b = ob_j[:8, 0::2], ob_j[:8, 1::2]
            re_ = W.ftz(sf.add(W.ftz(sf.mul(a, cs)), W.ftz(sf.mul(b, sn))))
            im_ = W.ftz(sf.add(W.ftz(sf.mul(b, cs)), -W.ftz(sf.mul(a, sn))))
            y = np.empty_like(ob_j[:8])
            y[:, 0::2], y[:, 1::2] = re_, im_
            rot_bf = W.pack_fp32_to_bf16(y, "rna")
            out_u16[:, 32 * j:32 * (j + 1)] = (f32_bits(rot_bf) >> 16).astype(np.uint16)

    return dict(
        valid_mask=val,
        s_prime=s_prime[:, :, :8],
        local_max=local_max[:, :8],
        M=M_vec[:8],
        P=P_all[:, :8, :],
        l_row=l_rows[:, :8],
        o_partial=O_part[:, :, :8, :],
        den=den[:8],
        r=r_vec[:8],
        out_pre_u16=out_pre_u16,
        out_u16=out_u16,
        out_pre=u16_to_f32(out_pre_u16),
        out=u16_to_f32(out_u16),
    )


def satt_reference(inp):
    dt = inp["dt"]
    D = dt * 32
    pos, floor_pos, n_sel = int(inp["pos"]), int(inp["floor_pos"]), int(inp["n_sel"])
    halo_mode = bool(inp.get("halo_mode", False))
    val = satt_valid_mask(pos, floor_pos, n_sel, halo_mode=halo_mode).reshape(-1)
    q = u16_to_f32(inp["q_u16"]).astype(np.float64)
    kv = u16_to_f32(inp["kv_u16"]).reshape(-1, D).astype(np.float64)
    scale = float(np.float32(inp["scale"]))
    sink = np.asarray(inp["sink_f32"], np.float64)[:8]

    if not np.any(val):
        z = np.zeros((8, D), F32)
        return dict(out=z, out_pre=z, M=np.full(8, -1e30, F32), den=np.exp(sink + 1e30).astype(F32))

    kv_v = kv[val]
    scores = (kv_v @ q.T) * scale
    M = np.maximum(scores.max(axis=0), -1e30)
    e = np.exp(scores - M[None, :])
    den = e.sum(axis=0) + np.exp(sink - M)
    w = e / den[None, :]
    out_pre = (w.T @ kv_v).astype(F32)
    out = out_pre.copy()
    cos = np.asarray(inp["cos_f32"], np.float64)
    sin = np.asarray(inp["sin_f32"], np.float64)
    rope_slice = out[:, D - 64:].astype(np.float64)
    re_in, im_in = rope_slice[:, 0::2], rope_slice[:, 1::2]
    re_out = re_in * cos[None, :] + im_in * sin[None, :]
    im_out = im_in * cos[None, :] - re_in * sin[None, :]
    rot = np.empty_like(rope_slice)
    rot[:, 0::2] = re_out
    rot[:, 1::2] = im_out
    out[:, D - 64:] = rot.astype(F32)
    return dict(out=out, out_pre=out_pre, M=M.astype(F32), den=den.astype(F32))


def satt_rel_fro(a, b, floor=1e-6):
    af = np.asarray(a, np.float64)
    bf = np.asarray(b, np.float64)
    return float(np.linalg.norm(af - bf) / max(np.linalg.norm(bf), floor))


def satt_row_head_rels(dev_out, ref_out, floor=1e-6):
    d = np.asarray(dev_out, np.float64)
    r = np.asarray(ref_out, np.float64)
    diff = np.linalg.norm(d - r, axis=-1)
    denom = np.maximum(np.linalg.norm(r, axis=-1), floor)
    return (diff / denom).ravel()


class SattRig:
    """20-core ttnn host rig for pattn_satt.cpp (supports ring window, SATT_HALO_FLAG, contiguous slice, SATT_GATHER_FLAG)."""

    def __init__(self, dev, dt, scale, deadman=2_000_000_000):
        import torch
        import ttnn

        self.ttnn = ttnn
        self.torch = torch
        self.dev = dev
        self.dt = dt
        self.D = dt * 32
        self.scale_bits = f32_bits_scalar(scale)
        self.deadman = deadman
        self.epoch = 0
        self.cells = satt_cells()
        self.cbs = satt_cb_layout()

        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in self.cells])
        self.crs = crs
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs, [1, SATT_ARENA_BYTES // 4], ttnn.ShardOrientation.ROW_MAJOR),
        )
        init = torch.full((SATT_N, SATT_ARENA_BYTES // 4), POISON32, dtype=torch.int32)
        for c in range(SATT_N):
            init[c, C["OFF_SYNC"] // 4:(C["OFF_SYNC"] + C["SZ_SYNC"]) // 4] = 0
        self.arena_t = ttnn.from_torch(init, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mem)
        self.arena_addr = self.arena_t.buffer_address()

        kv_host = torch.zeros((SATT_N * SATT_ROWS * 2, self.D), dtype=torch.bfloat16)
        self.kv_t = ttnn.from_torch(kv_host, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.kv_addr = self.kv_t.buffer_address()
        self.noc = [dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x, y in self.cells]
        self.xy_packed = [(nc.x & 0xFFFF) | ((nc.y & 0xFFFF) << 16) for nc in self.noc]
        self.red_xy = self.xy_packed[SATT_N_WIN]
        self.kv_ct = list(ttnn.TensorAccessorArgs(self.kv_t).get_compile_time_args())

    def run(self, inp, prev_sync=None):
        import torch
        import ttnn

        dt = self.dt
        D = self.D
        assert inp["dt"] == dt
        self.epoch += 1
        halo_mode = bool(inp.get("halo_mode", False))
        gather_mode = bool(inp.get("gather_mode", False))

        # Build DRAM KV table:
        # - In gather_mode, place compressed core rows at scrambled DRAM pages sel_pages[c, k] in [128, 1280)
        # - In halo_mode, place window rows at contiguous DRAM pages (w_start + s) - base_pos
        if inp.get("poison_invalid", True):
            pat = np.array([0x7FC0, 0x7F80, 0xFF80, 0x461C], np.uint16)
            dram_rows = pat[np.arange(SATT_N * SATT_ROWS * 2 * D).reshape(SATT_N * SATT_ROWS * 2, D) % 4].copy()
        else:
            dram_rows = np.zeros((SATT_N * SATT_ROWS * 2, D), np.uint16)
        val = satt_valid_mask(int(inp["pos"]), int(inp["floor_pos"]), int(inp["n_sel"]), halo_mode=halo_mode)
        kv_u16 = np.asarray(inp["kv_u16"], np.uint16)
        sel_pages = np.zeros((SATT_N, SATT_ROWS), np.uint32)
        base_pos = int(inp.get("base_pos", int(inp["floor_pos"])))
        pos = int(inp["pos"])
        floor_pos = int(inp["floor_pos"])
        w_start = (pos - 127) if pos >= floor_pos + 127 else floor_pos

        for c in range(SATT_N):
            for k in range(SATT_ROWS):
                if c < SATT_N_WIN:
                    if halo_mode:
                        s = c * SATT_ROWS + k
                        page = (w_start + s) - base_pos
                    else:
                        page = c * SATT_ROWS + k
                else:
                    if gather_mode:
                        # Scrambled page mapping in [128, 1152) to test OFF_SATT_SEL gather
                        idx_c = (c - SATT_N_WIN) * SATT_ROWS + k
                        page = 128 + ((idx_c * 73 + 19) % 512)
                        sel_pages[c, k] = page
                    else:
                        page = c * SATT_ROWS + k
                if val[c, k]:
                    dram_rows[page] = kv_u16[c, k]

        kv_src = ttnn.from_torch(torch.from_numpy(dram_rows.view(np.int16)).view(torch.bfloat16),
                                 dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(kv_src, self.kv_t)

        ar = np.full((SATT_N, SATT_ARENA_BYTES // 4), POISON32, dtype=np.uint32)
        s_off = C["OFF_SYNC"] // 4
        if prev_sync is None:
            ar[:, s_off:s_off + C["SZ_SYNC"] // 4] = 0
        else:
            ar[:, s_off:s_off + C["SZ_SYNC"] // 4] = prev_sync

        q_pad = np.zeros((32, D), np.uint16)
        q_pad[:8] = inp["q_u16"]
        qt_bytes = b"".join(to_bf16_tile_bytes(q_pad[:, 32 * t:32 * (t + 1)].T) for t in range(dt))
        qt_u32 = np.frombuffer(qt_bytes, dtype=np.uint32)
        qt_off = C["OFF_QT"] // 4
        for c in range(SATT_N):
            ar[c, qt_off:qt_off + qt_u32.size] = qt_u32
            if gather_mode and c >= SATT_N_WIN:
                sel_off = C["OFF_SATT_SEL"] // 4
                ar[c, sel_off:sel_off + SATT_ROWS] = sel_pages[c]

        gmax_tile = np.full((32, 32), np.uint32(C["F32_NEG_1E30"]).view(F32), F32)
        gmax_u32 = np.frombuffer(to_f32_tile_bytes(gmax_tile), dtype=np.uint32)
        gmax_off = C["OFF_GMAX"] // 4
        for c in range(SATT_N):
            ar[c, gmax_off:gmax_off + 1024] = gmax_u32

        lg_u32 = np.frombuffer(to_f32_tile_bytes(np.zeros((32, 32), F32)), dtype=np.uint32)
        ar[SATT_N_WIN, C["OFF_LG"] // 4:C["OFF_LG"] // 4 + 1024] = lg_u32

        sink_tile = np.zeros((32, 32), F32)
        sink_tile[0, :8] = np.asarray(inp["sink_f32"], F32)[:8]
        ar[SATT_N_WIN, C["OFF_SINK"] // 4:C["OFF_SINK"] // 4 + 1024] = np.frombuffer(to_f32_tile_bytes(sink_tile), dtype=np.uint32)

        for rj, c in enumerate((SATT_N_WIN + dt - 2, SATT_N_WIN + dt - 1)):
            cs_tile = np.zeros((32, 32), F32)
            cos = np.asarray(inp["cos_f32"], F32)[16 * rj:16 * (rj + 1)]
            sin = np.asarray(inp["sin_f32"], F32)[16 * rj:16 * (rj + 1)]
            cs_tile[:, 0::2] = cos[None, :]
            cs_tile[:, 1::2] = sin[None, :]
            ar[c, C["OFF_CS"] // 4:C["OFF_CS"] // 4 + 1024] = np.frombuffer(to_f32_tile_bytes(cs_tile), dtype=np.uint32)

        ar_src = ttnn.from_torch(torch.from_numpy(ar.view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(ar_src, self.arena_t)

        cb_descs = []
        for r in self.cbs:
            d = ttnn.cb_descriptor_from_sharded_tensor(
                r["cb"], self.arena_t, address_offset=r["off"],
                total_size=r["page"] * r["pages"], core_ranges=self.crs
            )
            dt_fmt = ttnn.bfloat16 if r["fmt"] == "bf16" else ttnn.float32
            d.format_descriptors = [ttnn.CBFormatDescriptor(
                buffer_index=r["cb"], data_format=dt_fmt, page_size=r["page"],
                tile=ttnn.TileDescriptor(*r["tile"])
            )]
            cb_descs.append(d)

        by_role = {}
        for c, xy in enumerate(self.cells):
            by_role.setdefault(satt_role_of(c, dt), []).append((c, xy))

        u2d = "2" if os.environ.get("TT_METAL_SIMULATOR") else "0"
        defines = [("MK_U2D", u2d)]
        cc_modes = [ttnn.UnpackToDestMode.Default] * 64
        for r in self.cbs:
            if r["u2d"]:
                cc_modes[r["cb"]] = ttnn.UnpackToDestMode.UnpackToDestFp32

        if prev_sync is None:
            self.epoch = 1

        rts = []
        for c, (x, y) in enumerate(self.cells):
            role = satt_role_of(c, dt)
            if c < SATT_N_WIN and halo_mode:
                row0 = (base_pos & C["SATT_ROW0_MASK"]) | C["SATT_HALO_FLAG"]
            elif c >= SATT_N_WIN and gather_mode:
                row0 = (c * SATT_ROWS) | C["SATT_GATHER_FLAG"]
            else:
                row0 = c * SATT_ROWS
            rt = [c, role, self.epoch, self.arena_addr, self.kv_addr, row0,
                  int(inp["pos"]), int(inp["floor_pos"]), int(inp["n_sel"]),
                  self.deadman, self.red_xy, dt] + self.xy_packed
            assert len(rt) == C["SATT_RT_COUNT"]
            rts.append(((x, y), rt))

        def make_rt():
            rt_obj = ttnn.RuntimeArgs()
            for (x, y), a in rts:
                rt_obj[x][y] = list(a)
            return rt_obj

        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=SATT_KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=[],
                defines=defines,
                runtime_args=make_rt(),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                ),
            ),
            ttnn.KernelDescriptor(
                kernel_source=SATT_KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=self.kv_ct,
                defines=defines,
                runtime_args=make_rt(),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0
                ),
            ),
        ]
        for role, group in sorted(by_role.items()):
            crs_g = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for _, (x, y) in group])
            cc = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi3,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                dst_full_sync_en=False,
            )
            cc.unpack_to_dest_mode = cc_modes
            kernels.append(ttnn.KernelDescriptor(
                kernel_source=SATT_KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs_g,
                compile_time_args=[role, self.arena_addr, dt, self.scale_bits],
                defines=defines,
                runtime_args=[],
                config=cc,
            ))

        prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cb_descs)
        ttnn.generic_op([self.arena_t, self.kv_t], prog)
        ttnn.synchronize_device(self.dev)
        raw = ttnn.to_torch(self.arena_t).numpy().view(np.uint32)
        return self._unpack(raw)

    def _unpack(self, raw):
        dt = self.dt
        D = self.D
        s_off = C["OFF_SYNC"] // 4
        sync = raw[:, s_off:s_off + C["SZ_SYNC"] // 4].copy()
        diag = [int(sync[c, C["W_DIAG"]]) for c in range(SATT_N)]
        dead = [(c, hex(d)) for c, d in enumerate(diag) if (d >> 16) == 0xDEAD]
        done = {}
        for k in ("W_DONE_BR", "W_DONE_NC", "W_DONE_TR0", "W_DONE_TR1", "W_DONE_TR2"):
            done[k] = [int(sync[c, C[k]]) for c in range(SATT_N)]
        valid_bits = [int(sync[c, C["W_ECHO"] + 1]) for c in range(SATT_N)]
        valid_mask = np.array([[(valid_bits[c] >> k) & 1 for k in range(SATT_ROWS)] for c in range(SATT_N)], dtype=bool)

        s_prime = np.stack([from_f32_tile(raw[c, C["OFF_S"] // 4:C["OFF_S"] // 4 + 1024])[:, :8] for c in range(SATT_N)])
        local_max = np.stack([from_f32_tile(raw[c, C["OFF_LMAX"] // 4:C["OFF_LMAX"] // 4 + 1024])[0, :8] for c in range(SATT_N)])
        l_row = np.stack([from_f32_tile(raw[c, C["OFF_L"] // 4:C["OFF_L"] // 4 + 1024])[0, :8] for c in range(SATT_N)])
        P = np.stack([u16_to_f32(from_bf16_tile(raw[c, C["OFF_P"] // 4:C["OFF_P"] // 4 + 256].view(np.uint16), rows=16))[:8]
                      for c in range(SATT_N)])

        O_part = np.zeros((SATT_N, dt, 8, 32), F32)
        o_off = C["OFF_O"] // 4
        for c in range(SATT_N):
            for j in range(dt):
                O_part[c, j] = from_t16_tile(raw[c, o_off + j * 512:o_off + (j + 1) * 512])[:8]

        M = from_f32_tile(raw[SATT_N_WIN, C["OFF_M"] // 4:C["OFF_M"] // 4 + 1024])[0, :8]
        r = from_f32_tile(raw[SATT_N_WIN, C["OFF_R"] // 4:C["OFF_R"] // 4 + 1024])[0, :8]

        out_pre_u16 = np.zeros((8, D), np.uint16)
        out_u16 = np.zeros((8, D), np.uint16)
        for j in range(dt):
            c = SATT_N_WIN + j
            out_tile = from_bf16_tile(raw[c, C["OFF_OUT"] // 4:C["OFF_OUT"] // 4 + 256].view(np.uint16), rows=16)[:8]
            out_u16[:, 32 * j:32 * (j + 1)] = out_tile
            if j < dt - 2:
                out_pre_u16[:, 32 * j:32 * (j + 1)] = out_tile
            else:
                ob_tile = from_bf16_tile(raw[c, C["OFF_OB"] // 4:C["OFF_OB"] // 4 + 256].view(np.uint16), rows=16)[:8]
                out_pre_u16[:, 32 * j:32 * (j + 1)] = ob_tile

        return dict(
            sync=sync, dead=dead, done=done, valid_mask=valid_mask,
            s_prime=s_prime, local_max=local_max, M=M, P=P, l_row=l_row,
            o_partial=O_part, r=r, out_pre_u16=out_pre_u16, out_u16=out_u16,
            out_pre=u16_to_f32(out_pre_u16), out=u16_to_f32(out_u16),
        )

    def exec_and_verify(self, case, inp):
        """Execute one pattn_ops.cpp case on core 0 and verify bit-exactness against whemu golden."""
        op = int(case["op"])
        flags = int(case.get("flags", 0))
        ar = self.make_empty_arena()
        m_off = C["OFF_OP_META"] // 4
        ar[0, m_off + C["M_OP"]] = op
        ar[0, m_off + C["M_FLAGS"]] = flags

        if op == C["OP_IDX_STREAM"]:
            n_tiles = int(case.get("n_tiles", 0))
            n_c = int(case["n_c"])
            k_target = int(case.get("k_target", 512))
            surv_cap = int(case.get("surv_cap", 1024))
            tie_storm_limit = int(case.get("tie_storm_limit", 2048))
            topk_blocks = int(case.get("topk_blocks", 64))
            page_base = int(case.get("page_base", 0))
            ar[0, m_off + C["M_ARG0"]] = n_tiles
            ar[0, m_off + C["M_ARG1"]] = n_c
            ar[0, m_off + C["M_ARG2"]] = k_target
            ar[0, m_off + C["M_ARG3"]] = surv_cap
            ar[0, m_off + C["M_ARG4"]] = tie_storm_limit
            ar[0, m_off + C["M_ARG5"]] = topk_blocks
            ar[0, m_off + C["M_ARG6"]] = page_base

            use_cand = (flags & C["FLAG_IDX_USE_CAND"]) != 0
            cand_bits = inp.get("cand_bits") if use_cand else None
            if use_cand:
                cb_arr = np.asarray(cand_bits, np.uint8)
                pad_cb = np.zeros(((cb_arr.size + 3) // 4) * 4, np.uint8)
                pad_cb[:cb_arr.size] = cb_arr
                c_off = C["OFF_OP_CAND_BITS"] // 4
                ar[0, c_off:c_off + pad_cb.size // 4] = pad_cb.view(np.uint32)

            if flags & C["FLAG_IDX_SCORE"]:
                q_u16 = np.asarray(inp["q_u16"], np.uint16)
                w_u16 = np.asarray(inp["w_u16"], np.uint16)
                ik_u16 = np.asarray(inp["ik_u16"], np.uint16)
                q_off = C["OFF_OP_Q_RAW"] // 4
                w_off = C["OFF_OP_W_RAW"] // 4
                q_pad = np.zeros((32, C["D_IDX"]), np.uint16)
                q_pad[:len(q_u16)] = q_u16
                ar[0, q_off:q_off + q_pad.size // 2] = q_pad.reshape(-1).view(np.uint32)
                w_pad = np.zeros(32, np.uint16)
                w_pad[:w_u16.size] = w_u16
                ar[0, w_off:w_off + 16] = w_pad.view(np.uint32)
                if case.get("poison_invalid", True):
                    pat = np.array([0x7FC0, 0x7F80, 0xFF80, 0x461C], np.uint16)
                    dram_ik = pat[np.arange(self.max_ik_pages * C["D_IDX"]).reshape(self.max_ik_pages, C["D_IDX"]) % 4].copy()
                else:
                    dram_ik = np.zeros((self.max_ik_pages, C["D_IDX"]), np.uint16)
                for j in range(min(n_c, len(ik_u16))):
                    if not use_cand or cand_bits[j >> 3] != 0 or not case.get("poison_invalid", False):
                        dram_ik[page_base + j] = ik_u16[j]
                self.load_ik_dram(dram_ik)
            else:
                sc_u16 = np.asarray(inp["scores_u16"], np.uint16)
                pad_sc = np.zeros(((sc_u16.size + 1) // 2) * 2, np.uint16)
                pad_sc[:sc_u16.size] = sc_u16
                sc_off = C["OFF_OP_SCORES_U16"] // 4
                ar[0, sc_off:sc_off + pad_sc.size // 2] = pad_sc.view(np.uint32)

            raw, dt_s = self.run_arena(ar)
            done_ok, sync, dead, done = self.check_done(raw)
            res = dict(done_ok=done_ok, dead=dead, dt_s=dt_s)
            all_ok = done_ok

            if flags & C["FLAG_IDX_SCORE"]:
                ik_masked = np.zeros((32 * n_tiles, C["D_IDX"]), np.uint16)
                for j in range(min(n_c, 32 * n_tiles)):
                    if not use_cand or cand_bits[j >> 3] != 0:
                        ik_masked[j] = ik_u16[j]
                g_sc = device_scores(q_u16, w_u16, ik_masked)
                sc_off = C["OFF_OP_SCORES_U16"] // 4
                ky_off = C["OFF_OP_KEYS_U16"] // 4
                dev_scores = raw[0, sc_off:sc_off + (32 * n_tiles) // 2].view(np.uint16).copy()
                dev_keys = raw[0, ky_off:ky_off + (32 * n_tiles) // 2].view(np.uint16).copy()
                score_bitexact = bool(np.array_equal(dev_scores, g_sc["score"]))
                key_bitexact = bool(np.array_equal(dev_keys, g_sc["key"]))
                tiles_bitexact = True
                if flags & C["FLAG_IDX_DUMP_TILES"]:
                    out_raw = self.ttnn.to_torch(self.out_t).numpy().view(np.uint32)
                    for t in range(n_tiles):
                        s_t = from_f32_tile(out_raw[4 * t + 0])
                        h_t = rne_bf16_bits(from_f32_tile(out_raw[4 * t + 1]))
                        p_t = rne_bf16_bits(from_f32_tile(out_raw[4 * t + 2]))
                        sc_t = rne_bf16_bits(from_f32_tile(out_raw[4 * t + 3]))[0]
                        sl = slice(32 * t, 32 * (t + 1))
                        if not (np.array_equal(f32_bits(s_t), f32_bits(g_sc["S"][:, sl]))
                                and np.array_equal(h_t, g_sc["head"][:, sl])
                                and np.array_equal(p_t, g_sc["prod"][:, sl])
                                and np.array_equal(sc_t, g_sc["score"][sl])):
                            tiles_bitexact = False
                res.update(score_bitexact=score_bitexact, key_bitexact=key_bitexact,
                           tiles_bitexact=tiles_bitexact, dev_scores=dev_scores)
                all_ok = all_ok and score_bitexact and key_bitexact and tiles_bitexact
                scores_for_filt = dev_scores
            else:
                scores_for_filt = np.asarray(inp["scores_u16"], np.uint16)

            if flags & C["FLAG_IDX_FILTER"]:
                g_f = golden_streaming_topk_filter(
                    scores_for_filt, n_c, k_target=k_target, surv_cap=surv_cap,
                    tie_storm_limit=tie_storm_limit, cand_bits=cand_bits
                )
                off_ref = exact_offline_topk(scores_for_filt, n_c, k_target=k_target, cand_bits=cand_bits)
                tk_off = C["OFF_OP_TOPK_OUT"] // 4
                dev_topk_padded = raw[0, tk_off:tk_off + C["MAX_TOPK"]].copy()
                dev_n_valid = int(sync[0, C["W_FILT_N_VALID"]])
                dev_k_sel = int(sync[0, C["W_FILT_K_SEL"]])
                dev_theta = int(sync[0, C["W_FILT_THETA"]])
                dev_comp = int(sync[0, C["W_FILT_COMPACTIONS"]])
                dev_ties = int(sync[0, C["W_FILT_TIES_AT_THETA"]])
                dev_trig = int(sync[0, C["W_FILT_TIE_STORM_TRIG"]])
                dev_tsurv = int(sync[0, C["W_FILT_TOTAL_SURV"]])

                topk_bitexact = bool(np.array_equal(dev_topk_padded, g_f["topk_padded"]))
                offline_exact = bool(np.array_equal(dev_topk_padded[:dev_k_sel], off_ref))
                meta_exact = (
                    dev_n_valid == g_f["n_valid"]
                    and dev_k_sel == g_f["k_sel"]
                    and dev_theta == g_f["theta"]
                    and dev_comp == g_f["compactions"]
                    and dev_ties == g_f["ties_at_theta"]
                    and dev_trig == g_f["tie_storm_trig"]
                    and dev_tsurv == g_f["total_surv"]
                )
                res.update(
                    topk_bitexact=topk_bitexact,
                    offline_exact=offline_exact,
                    filt_meta_exact=meta_exact,
                    n_valid=dev_n_valid,
                    k_sel=dev_k_sel,
                    theta=dev_theta,
                    compactions=dev_comp,
                    ties_at_theta=dev_ties,
                    tie_storm_trig=dev_trig,
                    total_surv=dev_tsurv,
                    dev_topk=dev_topk_padded[:dev_k_sel].copy(),
                )
                all_ok = all_ok and topk_bitexact and offline_exact and meta_exact

            if flags & C["FLAG_IDX_CAND_SRC"]:
                g_cb = golden_candidate_blocks(scores_for_filt, n_c, topk_blocks)
                nb = (n_c + 7) // 8
                cb_off = (C["OFF_OP_TOPK_OUT"] + 2048) // 4
                dev_cand = raw[0, cb_off:cb_off + (nb + 3) // 4].view(np.uint8)[:nb].copy()
                bk_off = C["OFF_OP_BKEYS_U32"] // 4
                dev_bkeys = raw[0, bk_off:bk_off + nb].copy()
                dev_nblk = int(sync[0, C["W_FILT_N_BLK"]])
                cand_bitexact = bool(
                    np.array_equal(dev_cand, g_cb["cand_out"])
                    and np.array_equal(dev_bkeys, g_cb["bkeys"])
                    and dev_nblk == g_cb["n_blk"]
                )
                res.update(cand_bitexact=cand_bitexact, n_blk=dev_nblk, dev_cand=dev_cand)
                all_ok = all_ok and cand_bitexact

            h = hashlib.sha256()
            if "dev_scores" in res:
                h.update(res["dev_scores"].tobytes())
            if "dev_topk" in res:
                h.update(res["dev_topk"].tobytes())
            if "dev_cand" in res:
                h.update(res["dev_cand"].tobytes())
            res["dev_out_sha"] = h.hexdigest()[:16]
            res["ok"] = all_ok
            return res

        elif op == C["OP_COMPRESS"]:
            ratio = int(case["ratio"])
            D = int(case["D"])
            start_pos = int(case.get("start_pos", 0))
            entry = int(case.get("entry", 0))
            eps = float(case.get("eps", 1e-20))
            emits = (flags & C["FLAG_CMP_EMITS"]) != 0
            ar[0, m_off + C["M_ARG0"]] = ratio
            ar[0, m_off + C["M_ARG1"]] = D
            ar[0, m_off + C["M_ARG2"]] = start_pos
            ar[0, m_off + C["M_ARG3"]] = f32_bits_scalar(1.0 / D)
            ar[0, m_off + C["M_ARG4"]] = f32_bits_scalar(eps)
            ar[0, m_off + C["M_ARG5"]] = entry

            c_base = C["OFF_OP_CMP_STATE"] // 4
            if "norm_w" in inp and inp["norm_w"] is not None:
                nw_u32 = f32_bits(inp["norm_w"])
                ar[0, c_base + C["SUB_CMP_NORM_W"] // 4:c_base + C["SUB_CMP_NORM_W"] // 4 + D] = nw_u32
            if ratio == 2:
                kv0_u32 = f32_bits(inp["kv_state0"]).reshape(-1)
                sc0_u32 = f32_bits(inp["sc_state0"]).reshape(-1)
                kc_u32 = f32_bits(inp["kc"])
                sc_u32 = f32_bits(inp["sc"])
                ar[0, c_base + C["SUB_CMP_KV_STATE"] // 4:c_base + C["SUB_CMP_KV_STATE"] // 4 + 2 * D] = kv0_u32
                ar[0, c_base + C["SUB_CMP_SC_STATE"] // 4:c_base + C["SUB_CMP_SC_STATE"] // 4 + 2 * D] = sc0_u32
                ar[0, c_base + C["SUB_CMP_KC"] // 4:c_base + C["SUB_CMP_KC"] // 4 + D] = kc_u32
                ar[0, c_base + C["SUB_CMP_SC"] // 4:c_base + C["SUB_CMP_SC"] // 4 + D] = sc_u32
            else:
                kv16 = np.asarray(inp["kv_bf16"], np.uint16)
                ar[0, c_base + C["SUB_CMP_KC"] // 4:c_base + C["SUB_CMP_KC"] // 4 + D // 2] = kv16.view(np.uint32)

            raw, dt_s = self.run_arena(ar)
            done_ok, sync, dead, done = self.check_done(raw)
            g = golden_compressor(dict(ratio=ratio, D=D, start_pos=start_pos, emits=emits, entry=entry), inp, eps=eps)

            owner_ok = (
                int(sync[0, C["W_CMP_OWNER"]]) == g["owner"]
                and int(sync[0, C["W_CMP_LSLOT"]]) == g["lslot"]
                and int(sync[0, C["W_CMP_ENTRY"]]) == g["entry"]
            )
            state_ok = True
            latent_ok = True
            if ratio == 2:
                dev_kv1 = raw[0, c_base + C["SUB_CMP_KV_STATE"] // 4:c_base + C["SUB_CMP_KV_STATE"] // 4 + 2 * D].reshape(2, D)
                dev_sc1 = raw[0, c_base + C["SUB_CMP_SC_STATE"] // 4:c_base + C["SUB_CMP_SC_STATE"] // 4 + 2 * D].reshape(2, D)
                state_ok = bool(
                    np.array_equal(dev_kv1, f32_bits(g["kv_state1"]))
                    and np.array_equal(dev_sc1, f32_bits(g["sc_state1"]))
                )
            if emits:
                dev_lat = raw[0, c_base + C["SUB_CMP_LATENT"] // 4:c_base + C["SUB_CMP_LATENT"] // 4 + D // 2].view(np.uint16).copy()
                latent_ok = bool(np.array_equal(dev_lat, g["latent"]))
                if ratio == 2:
                    dev_pool = raw[0, c_base + C["SUB_CMP_KC"] // 4:c_base + C["SUB_CMP_KC"] // 4 + D].copy()
                    dev_p16 = raw[0, c_base + C["SUB_CMP_POOLED_BF16"] // 4:c_base + C["SUB_CMP_POOLED_BF16"] // 4 + D // 2].view(np.uint16).copy()
                    latent_ok = latent_ok and bool(
                        np.array_equal(dev_pool, f32_bits(g["pooled"]))
                        and np.array_equal(dev_p16, g["pooled_bf16"])
                    )
            ok = done_ok and owner_ok and state_ok and latent_ok
            return dict(
                ok=ok, done_ok=done_ok, owner_ok=owner_ok, state_ok=state_ok, latent_ok=latent_ok,
                kv_state1=g.get("kv_state1"), sc_state1=g.get("sc_state1"), latent=g.get("latent"), dt_s=dt_s
            )

        elif op == C["OP_SINKHORN"]:
            m24 = np.asarray(inp["m24"], F32)
            scale = np.asarray(inp["scale"], F32)
            base = np.asarray(inp["base"], F32)
            eps = float(case.get("eps", 1e-6))
            iters = int(case.get("iters", 20))
            nv = int(case.get("nv", 8))
            nb = m24.shape[1] // 256
            ar[0, m_off + C["M_ARG0"]] = nb
            ar[0, m_off + C["M_ARG1"]] = nv
            ar[0, m_off + C["M_ARG2"]] = iters

            P = np.zeros(28, np.uint32)
            P[0:3] = f32_bits(scale)
            P[3:27] = f32_bits(base)
            P[27] = f32_bits_scalar(eps)
            p_off = C["OFF_OP_PARAMS"] // 4
            ar[0, p_off:p_off + 28] = P

            in_tiles = pack_sinkhorn_m(m24)
            fin0_off = C["OFF_OP_FIN0"] // 4
            for t in range(6 * nb):
                ar[0, fin0_off + t * 1024:fin0_off + (t + 1) * 1024] = to_f32_tile_words(in_tiles[t])

            raw, dt_s = self.run_arena(ar)
            done_ok, sync, dead, done = self.check_done(raw)
            fout_off = C["OFF_OP_FOUT"] // 4
            out_tiles = np.stack([from_f32_tile(raw[0, fout_off + t * 1024:fout_off + (t + 1) * 1024]) for t in range(6 * nb)])
            n_tok = int(case.get("n_tok", nb * nv * 32))
            dev_m24 = unpack_sinkhorn_m(out_tiles)[:, :n_tok]
            dev_pre, dev_post, dev_comb = dev_m24[0:4], dev_m24[4:8], dev_m24[8:24].reshape(4, 4, n_tok)

            m_sub = m24[:, :n_tok]
            g_pre, g_post, g_comb = golden_sinkhorn_tokens(m_sub, scale, base, eps, iters=iters)
            r_pre, r_post, r_comb = fp64_sinkhorn(m_sub, scale, base, eps, iters=iters)

            bitexact = bool(
                np.array_equal(f32_bits(dev_pre), f32_bits(g_pre))
                and np.array_equal(f32_bits(dev_post), f32_bits(g_post))
                and np.array_equal(f32_bits(dev_comb), f32_bits(g_comb))
            )
            comb_maxabs = float(np.max(np.abs(dev_comb.astype(np.float64) - r_comb.astype(np.float64))))
            prepost_maxabs = float(max(
                np.max(np.abs(dev_pre.astype(np.float64) - r_pre.astype(np.float64))),
                np.max(np.abs(dev_post.astype(np.float64) - r_post.astype(np.float64))),
            ))
            ok = done_ok and bitexact and (comb_maxabs <= 5e-5) and (prepost_maxabs <= 1e-5)
            return dict(ok=ok, done_ok=done_ok, bitexact=bitexact, comb_maxabs=comb_maxabs,
                        prepost_maxabs=prepost_maxabs, dt_s=dt_s)

        elif op == C["OP_RMSNORM"]:
            x_tiles = np.asarray(inp["x_tiles"], F32)
            w_tiles = np.asarray(inp["w_tiles"], F32)
            nt = x_tiles.shape[0]
            inv_n = F32(case.get("inv_n", 1.0 / (nt * 1024)))
            eps = F32(case.get("eps", 1e-20))
            ar[0, m_off + C["M_ARG0"]] = nt
            ar[0, m_off + C["M_ARG1"]] = f32_bits_scalar(inv_n)
            ar[0, m_off + C["M_ARG2"]] = f32_bits_scalar(eps)
            fin0_off = C["OFF_OP_FIN0"] // 4
            fin1_off = C["OFF_OP_FIN1"] // 4
            for t in range(nt):
                ar[0, fin0_off + t * 1024:fin0_off + (t + 1) * 1024] = to_f32_tile_words(x_tiles[t])
                ar[0, fin1_off + t * 1024:fin1_off + (t + 1) * 1024] = to_f32_tile_words(w_tiles[t])

            raw, dt_s = self.run_arena(ar)
            done_ok, sync, dead, done = self.check_done(raw)
            fout_off = C["OFF_OP_FOUT"] // 4
            dev_y = np.stack([from_f32_tile(raw[0, fout_off + t * 1024:fout_off + (t + 1) * 1024]) for t in range(nt)])
            g_y, g_tot, g_r = golden_rmsnorm(x_tiles, w_tiles, inv_n, eps)
            bitexact = bool(np.array_equal(f32_bits(dev_y), f32_bits(g_y)))
            return dict(ok=done_ok and bitexact, done_ok=done_ok, bitexact=bitexact, dev_y=dev_y, dt_s=dt_s)

        elif op == C["OP_HC_PRE"]:
            X_tiles = np.asarray(inp["X_tiles"], F32)
            p = np.asarray(inp["p"], F32)
            nt = X_tiles.shape[1]
            ar[0, m_off + C["M_ARG0"]] = nt
            for i in range(4):
                ar[0, m_off + C["M_ARG1"] + i] = f32_bits_scalar(p[i])
            fin0_off = C["OFF_OP_FIN0"] // 4
            for c in range(4):
                for t in range(nt):
                    idx = c * nt + t
                    ar[0, fin0_off + idx * 1024:fin0_off + (idx + 1) * 1024] = to_f32_tile_words(X_tiles[c, t])
            raw, dt_s = self.run_arena(ar)
            done_ok, sync, dead, done = self.check_done(raw)
            fout_off = C["OFF_OP_FOUT"] // 4
            dev_y = np.stack([from_f32_tile(raw[0, fout_off + t * 1024:fout_off + (t + 1) * 1024]) for t in range(nt)])
            g_y = golden_hc_pre(X_tiles, p)
            bitexact = bool(np.array_equal(f32_bits(dev_y), f32_bits(g_y)))
            return dict(ok=done_ok and bitexact, done_ok=done_ok, bitexact=bitexact, dev_y=dev_y, dt_s=dt_s)

        elif op == C["OP_HC_POST"]:
            x_tiles = np.asarray(inp["x_tiles"], F32)
            R_tiles = np.asarray(inp["R_tiles"], F32)
            post = np.asarray(inp["post"], F32)
            comb = np.asarray(inp["comb"], F32).reshape(4, 4)
            nt = x_tiles.shape[0]
            ar[0, m_off + C["M_ARG0"]] = nt
            p_off = C["OFF_OP_PARAMS"] // 4
            ar[0, p_off:p_off + 4] = f32_bits(post)
            ar[0, p_off + 4:p_off + 20] = f32_bits(comb.reshape(-1))
            fin0_off = C["OFF_OP_FIN0"] // 4
            fin1_off = C["OFF_OP_FIN1"] // 4
            for t in range(nt):
                ar[0, fin0_off + t * 1024:fin0_off + (t + 1) * 1024] = to_f32_tile_words(x_tiles[t])
                for c in range(4):
                    idx = c * nt + t
                    ar[0, fin1_off + idx * 1024:fin1_off + (idx + 1) * 1024] = to_f32_tile_words(R_tiles[c, t])
            raw, dt_s = self.run_arena(ar)
            done_ok, sync, dead, done = self.check_done(raw)
            fout_off = C["OFF_OP_FOUT"] // 4
            dev_out = np.zeros((4, nt, 32, 32), F32)
            for c in range(4):
                for t in range(nt):
                    idx = c * nt + t
                    dev_out[c, t] = from_f32_tile(raw[0, fout_off + idx * 1024:fout_off + (idx + 1) * 1024])
            g_out = golden_hc_post(x_tiles, R_tiles, post, comb)
            bitexact = bool(np.array_equal(f32_bits(dev_out), f32_bits(g_out)))
            return dict(ok=done_ok and bitexact, done_ok=done_ok, bitexact=bitexact, dev_out=dev_out, dt_s=dt_s)

        elif op == C["OP_ROPE"]:
            x_tiles = np.asarray(inp["x_tiles"], F32)
            cos_tiles = np.asarray(inp["cos_tiles"], F32)
            sin_tiles = np.asarray(inp["sin_tiles"], F32)
            inv = bool(case.get("inverse", False))
            nt = x_tiles.shape[0]
            ar[0, m_off + C["M_ARG0"]] = nt
            ar[0, m_off + C["M_ARG1"]] = 1 if inv else 0
            fin0_off = C["OFF_OP_FIN0"] // 4
            fin1_off = C["OFF_OP_FIN1"] // 4
            fin2_off = C["OFF_OP_FIN2"] // 4
            for t in range(nt):
                ar[0, fin0_off + t * 1024:fin0_off + (t + 1) * 1024] = to_f32_tile_words(x_tiles[t])
                ar[0, fin1_off + t * 1024:fin1_off + (t + 1) * 1024] = to_f32_tile_words(cos_tiles[t])
                ar[0, fin2_off + t * 1024:fin2_off + (t + 1) * 1024] = to_f32_tile_words(sin_tiles[t])
            raw, dt_s = self.run_arena(ar)
            done_ok, sync, dead, done = self.check_done(raw)
            fout_off = C["OFF_OP_FOUT"] // 4
            dev_y = np.stack([from_f32_tile(raw[0, fout_off + t * 1024:fout_off + (t + 1) * 1024]) for t in range(nt)])
            g_y = golden_rope(x_tiles, cos_tiles, sin_tiles, inverse=inv)
            bitexact = bool(np.array_equal(f32_bits(dev_y), f32_bits(g_y)))
            return dict(ok=done_ok and bitexact, done_ok=done_ok, bitexact=bitexact, dev_y=dev_y, dt_s=dt_s)

        elif op == C["OP_ROUTER"]:
            logits_tile = np.asarray(inp["logits_tile"], F32)
            bias_tile = np.asarray(inp["bias_tile"], F32)
            n_valid = int(case.get("n_valid", 64))
            eps = F32(case.get("eps", 1e-20))
            rscale = F32(case.get("rscale", 2.5))
            ar[0, m_off + C["M_ARG0"]] = n_valid
            ar[0, m_off + C["M_ARG1"]] = f32_bits_scalar(eps)
            ar[0, m_off + C["M_ARG2"]] = f32_bits_scalar(rscale)
            ar[0, C["OFF_OP_FIN0"] // 4:C["OFF_OP_FIN0"] // 4 + 1024] = to_f32_tile_words(logits_tile)
            ar[0, C["OFF_OP_FIN1"] // 4:C["OFF_OP_FIN1"] // 4 + 1024] = to_f32_tile_words(bias_tile)

            raw, dt_s = self.run_arena(ar)
            done_ok, sync, dead, done = self.check_done(raw)
            fout_off = C["OFF_OP_FOUT"] // 4
            dev_s = from_f32_tile(raw[0, fout_off:fout_off + 1024])
            dev_key = from_f32_tile(raw[0, fout_off + 1024:fout_off + 2048])
            tk_off = C["OFF_OP_TOPK_OUT"] // 4
            dev_idx = raw[0, tk_off:tk_off + 6].copy()
            dev_mark = int(raw[0, tk_off + 12])
            gates_tile = from_f32_tile(raw[0, C["OFF_OP_GATES"] // 4:C["OFF_OP_GATES"] // 4 + 1024])
            dev_w = tile_vecs(gates_tile)[:6, 0]

            g = golden_router(logits_tile, bias_tile, n_valid, eps, rscale)
            bitexact = bool(
                np.array_equal(f32_bits(dev_s), f32_bits(g["s"]))
                and np.array_equal(f32_bits(dev_key), f32_bits(g["key"]))
                and np.array_equal(dev_idx, g["idx_top6"])
                and np.array_equal(f32_bits(dev_w), f32_bits(g["w"]))
                and dev_mark == 0x544F5036
            )
            return dict(ok=done_ok and bitexact, done_ok=done_ok, bitexact=bitexact,
                        idx_top6=dev_idx, dev_w=dev_w, dt_s=dt_s)

        elif op == C["OP_ENGRAM"]:
            deq_ok = True
            gate_ok = True
            if flags & C["FLAG_ENG_DEQUANT"]:
                raw_rows = np.asarray(inp["raw_rows_u8"], np.uint8)
                nrows = raw_rows.shape[0]
                img_mask = int(case.get("img_mask", 0))
                ar[0, m_off + C["M_ARG0"]] = nrows
                ar[0, m_off + C["M_ARG5"]] = img_mask
                ar[0, m_off + C["M_ARG6"]] = ((img_mask & 0xFFFF) << 16) | (nrows & 0xFFFF)
                raw_flat = raw_rows.reshape(-1)
                pad_raw = np.zeros(((raw_flat.size + 3) // 4) * 4, np.uint8)
                pad_raw[:raw_flat.size] = raw_flat
                e_off = C["OFF_OP_ENG_RAW"] // 4
                ar[0, e_off:e_off + pad_raw.size // 4] = pad_raw.view(np.uint32)

            if flags & C["FLAG_ENG_GATE"]:
                h_tiles = np.asarray(inp["h_tiles"], F32)
                k_tiles = np.asarray(inp["k_tiles"], F32)
                w_tiles = np.asarray(inp["w_tiles"], F32)
                v_tiles = np.asarray(inp["v_tiles"], F32)
                nc, nt = h_tiles.shape[0], h_tiles.shape[1]
                inv_n = F32(case.get("inv_n", 1.0 / (nt * 1024)))
                eps = F32(case.get("eps", 1e-20))
                sdim = F32(case.get("sdim", 0.0883883476))
                clampv = F32(case.get("clampv", 1e-4))
                ar[0, m_off + C["M_ARG0"]] = nt
                ar[0, m_off + C["M_ARG1"]] = nc
                ar[0, m_off + C["M_ARG2"]] = f32_bits_scalar(inv_n)
                ar[0, m_off + C["M_ARG3"]] = f32_bits_scalar(eps)
                ar[0, m_off + C["M_ARG4"]] = f32_bits_scalar(sdim)
                ar[0, m_off + C["M_ARG5"]] = f32_bits_scalar(clampv)
                fin0_off = C["OFF_OP_FIN0"] // 4
                fin1_off = C["OFF_OP_FIN1"] // 4
                fin2_off = C["OFF_OP_FIN2"] // 4
                s_off = C["OFF_OP_S"] // 4
                for c in range(nc):
                    for t in range(nt):
                        idx = c * nt + t
                        ar[0, fin0_off + idx * 1024:fin0_off + (idx + 1) * 1024] = to_f32_tile_words(h_tiles[c, t])
                        ar[0, fin1_off + idx * 1024:fin1_off + (idx + 1) * 1024] = to_f32_tile_words(k_tiles[c, t])
                        ar[0, fin2_off + idx * 1024:fin2_off + (idx + 1) * 1024] = to_f32_tile_words(w_tiles[c, t])
                for t in range(nt):
                    ar[0, s_off + t * 1024:s_off + (t + 1) * 1024] = to_f32_tile_words(v_tiles[t])

            raw, dt_s = self.run_arena(ar)
            done_ok, sync, dead, done = self.check_done(raw)

            if flags & C["FLAG_ENG_DEQUANT"]:
                use_img_mask = (flags & C["FLAG_ENG_IMG_MASK"]) != 0
                g_deq = golden_engram_dequant(raw_rows, img_mask=img_mask, use_img_mask=use_img_mask)
                bf_off = C["OFF_OP_ENG_BF16"] // 4
                dev_deq = raw[0, bf_off:bf_off + (nrows * 256) // 2].view(np.uint16).reshape(nrows, 256).copy()
                deq_ok = bool(np.array_equal(dev_deq, g_deq))

            if flags & C["FLAG_ENG_GATE"]:
                g_gt = golden_engram_gate(h_tiles, k_tiles, w_tiles, v_tiles, inv_n, eps, sdim, clampv)
                fout_off = C["OFF_OP_FOUT"] // 4
                dev_out = np.zeros_like(h_tiles)
                for c in range(nc):
                    for t in range(nt):
                        idx = c * nt + t
                        dev_out[c, t] = from_f32_tile(raw[0, fout_off + idx * 1024:fout_off + (idx + 1) * 1024])
                gt_tile = from_f32_tile(raw[0, C["OFF_OP_GATES"] // 4:C["OFF_OP_GATES"] // 4 + 1024])
                gt_vecs = tile_vecs(gt_tile)
                dev_gates = np.array([gt_vecs[2 * c, 0] for c in range(nc)], F32)
                dev_dots = np.array([gt_vecs[2 * c + 1, 0] for c in range(nc)], F32)
                gate_ok = bool(
                    np.array_equal(f32_bits(dev_out), f32_bits(g_gt["out"]))
                    and np.array_equal(f32_bits(dev_gates), f32_bits(g_gt["gates"]))
                    and np.array_equal(f32_bits(dev_dots), f32_bits(g_gt["dots"]))
                )

            ok = done_ok and deq_ok and gate_ok
            return dict(ok=ok, done_ok=done_ok, deq_ok=deq_ok, gate_ok=gate_ok, dt_s=dt_s)

        elif op == C["OP_DENSE_MM"]:
            if (flags & 2) == 0:
                A_u16 = np.asarray(inp["A_u16"], np.uint16)
                B_u16 = np.asarray(inp["B_u16"], np.uint16)
                Kt = A_u16.shape[1] // 32
                Nt = B_u16.shape[1] // 32
                round_bf16 = (flags & 1) != 0
                ar[0, m_off + C["M_ARG0"]] = Kt
                ar[0, m_off + C["M_ARG1"]] = Nt
                k_off = C["OFF_OP_K"] // 4
                q_off = C["OFF_OP_QEXP"] // 4
                for kt in range(Kt):
                    t_u16 = to_bf16_tile_u16(A_u16[:, 32 * kt:32 * (kt + 1)])
                    ar[0, k_off + kt * 512:k_off + (kt + 1) * 512] = t_u16.view(np.uint32)
                    for nt in range(Nt):
                        b_u16 = to_bf16_tile_u16(B_u16[32 * kt:32 * (kt + 1), 32 * nt:32 * (nt + 1)])
                        idx = kt * Nt + nt
                        ar[0, q_off + idx * 512:q_off + (idx + 1) * 512] = b_u16.view(np.uint32)
                raw, dt_s = self.run_arena(ar)
                done_ok, sync, dead, done = self.check_done(raw)
                fout_off = C["OFF_OP_FOUT"] // 4
                dev_out = np.stack([from_f32_tile(raw[0, fout_off + nt * 1024:fout_off + (nt + 1) * 1024]) for nt in range(Nt)])
                g_out = golden_dense_mm_hifi3(A_u16, B_u16, round_bf16=round_bf16)
                bitexact = bool(np.array_equal(f32_bits(dev_out), f32_bits(g_out)))
                return dict(ok=done_ok and bitexact, done_ok=done_ok, bitexact=bitexact, dev_out=dev_out, dt_s=dt_s)
            else:
                x_u16 = np.asarray(inp["x_u16"], np.uint16)
                W_u16 = np.asarray(inp["W_u16"], np.uint16)
                Kt = x_u16.size // 32
                Nt = W_u16.shape[1] // 32
                bct = int(case.get("bct", Nt))
                X_mhc = inp.get("X_mhc_tiles")
                nxt = 0 if X_mhc is None else len(X_mhc)
                inv_n = F32(case.get("inv_n", 1.0 / max(nxt * 1024, 1)))
                eps = F32(case.get("eps", 1e-20))
                ar[0, m_off + C["M_ARG0"]] = Kt
                ar[0, m_off + C["M_ARG1"]] = Nt
                ar[0, m_off + C["M_ARG2"]] = bct
                ar[0, m_off + C["M_ARG3"]] = nxt
                ar[0, m_off + C["M_ARG4"]] = f32_bits_scalar(inv_n)
                ar[0, m_off + C["M_ARG5"]] = f32_bits_scalar(eps)

                rows16_f32 = rs8_rows(u16_to_f32(x_u16))
                rows16_u16 = (f32_bits(rows16_f32) >> 16).astype(np.uint16)
                k_off = C["OFF_OP_K"] // 4
                q_off = C["OFF_OP_QEXP"] // 4
                for kt in range(Kt):
                    pad32 = np.zeros((32, 32), np.uint16)
                    pad32[:16] = rows16_u16[:, 32 * kt:32 * (kt + 1)]
                    t_u16 = to_bf16_tile_u16(pad32)
                    ar[0, k_off + kt * 512:k_off + (kt + 1) * 512] = t_u16.view(np.uint32)
                    for nt in range(Nt):
                        b_u16 = to_bf16_tile_u16(W_u16[32 * kt:32 * (kt + 1), 32 * nt:32 * (nt + 1)])
                        idx = kt * Nt + nt
                        ar[0, q_off + idx * 512:q_off + (idx + 1) * 512] = b_u16.view(np.uint32)
                if nxt > 0:
                    fin0_off = C["OFF_OP_FIN0"] // 4
                    for t in range(nxt):
                        ar[0, fin0_off + t * 1024:fin0_off + (t + 1) * 1024] = to_f32_tile_words(X_mhc[t])

                raw, dt_s = self.run_arena(ar)
                done_ok, sync, dead, done = self.check_done(raw)
                fout_off = C["OFF_OP_FOUT"] // 4
                dev_tiles = [from_f32_tile(raw[0, fout_off + nt * 1024:fout_off + (nt + 1) * 1024]) for nt in range(Nt)]
                dev_y = np.concatenate([t[0] for t in dev_tiles])
                rows_uniform = all(np.array_equal(f32_bits(t[:16]), np.broadcast_to(f32_bits(t[0:1]), (16, 32))) for t in dev_tiles)
                g = golden_mv_rs8(x_u16, W_u16, X_mhc_tiles=X_mhc, inv_n=inv_n, eps=eps)
                bitexact = bool(rows_uniform and np.array_equal(f32_bits(dev_y), f32_bits(g["y"])))
                if nxt > 0:
                    gt_tile = from_f32_tile(raw[0, C["OFF_OP_GATES"] // 4:C["OFF_OP_GATES"] // 4 + 1024])
                    gt_vecs = tile_vecs(gt_tile)
                    bitexact = bitexact and bool(
                        np.array_equal(f32_bits(gt_vecs[0, 0]), f32_bits(g["tot_mhc"]))
                        and np.array_equal(f32_bits(gt_vecs[1, 0]), f32_bits(g["rinv"]))
                    )
                return dict(ok=done_ok and bitexact, done_ok=done_ok, bitexact=bitexact, dev_y=dev_y, dt_s=dt_s)

        elif op == C["OP_WIN_HALO"]:
            p = int(case["p"])
            floor_pos = int(case["floor_pos"])
            base_pos = int(case.get("base_pos", floor_pos))
            halo_mode = int(case.get("halo_mode", 1))
            dram_rows = np.asarray(inp["dram_rows_u16"], np.uint16)
            self.load_ik_dram(dram_rows)
            ar[0, m_off + C["M_ARG0"]] = p
            ar[0, m_off + C["M_ARG1"]] = floor_pos
            ar[0, m_off + C["M_ARG2"]] = base_pos
            ar[0, m_off + C["M_ARG3"]] = halo_mode
            ar[0, m_off + C["M_ARG4"]] = 256

            raw, dt_s = self.run_arena(ar)
            done_ok, sync, dead, done = self.check_done(raw)
            tk_off = C["OFF_OP_TOPK_OUT"] // 4
            dev_desc = raw[0, tk_off:tk_off + 384].reshape(128, 3).copy()
            bf_off = C["OFF_OP_ENG_BF16"] // 4
            dev_rows = raw[0, bf_off:bf_off + (128 * 128) // 2].view(np.uint16).reshape(128, 128).copy()
            g = golden_win_halo(p, floor_pos, base_pos, halo_mode, dram_rows_u16=dram_rows)
            bitexact = bool(
                np.array_equal(dev_desc, g["desc"])
                and np.array_equal(dev_rows, g["rows"])
            )
            return dict(ok=done_ok and bitexact, done_ok=done_ok, bitexact=bitexact,
                        w_start=g["w_start"], w_len=g["w_len"], dt_s=dt_s)


PattnOpsRig.exec_and_verify = SattRig.exec_and_verify
delattr(SattRig, "exec_and_verify")


def _satt_verify(self, dev, inp):
    g = satt_golden(inp)
    ref = satt_reference(inp)
    done_ok = (not dev["dead"]) and all(v == self.epoch for vals in dev["done"].values() for v in vals)
    val = g["valid_mask"]
    chk = {
        "done_ok": int(done_ok),
        "valid_mask": int(np.array_equal(dev["valid_mask"], val)),
        "s_prime": int(np.array_equal(f32_bits(dev["s_prime"][val]), f32_bits(g["s_prime"][val]))),
        "local_max": int(np.array_equal(f32_bits(dev["local_max"]), f32_bits(g["local_max"]))),
        "M": int(np.array_equal(f32_bits(dev["M"]), f32_bits(g["M"]))),
        "P": int(np.array_equal(f32_bits(dev["P"]), f32_bits(g["P"]))),
        "l_row": int(np.array_equal(f32_bits(dev["l_row"]), f32_bits(g["l_row"]))),
        "o_partial": int(np.array_equal(f32_bits(dev["o_partial"]), f32_bits(g["o_partial"]))),
        "r": int(np.array_equal(f32_bits(dev["r"]), f32_bits(g["r"]))),
        "out_pre_u16": int(np.array_equal(dev["out_pre_u16"], g["out_pre_u16"])),
        "out_u16": int(np.array_equal(dev["out_u16"], g["out_u16"])),
    }
    bitexact = all(v == 1 for v in chk.values())
    rels = satt_row_head_rels(dev["out"], ref["out"]).tolist()
    res = dict(
        ok=bool(done_ok and bitexact),
        done_ok=bool(done_ok),
        bitexact=bool(bitexact),
        checks=chk,
        bad=[k for k, v in chk.items() if v != 1],
        dev_out_sha=hashlib.sha256(dev["out_u16"].tobytes()).hexdigest()[:16],
        rel_vs_ref=rels,
        rel_vs_ref_max=float(max(rels)) if rels else 0.0,
    )
    if not np.any(val):
        res["allinvalid_exact0"] = int(np.all(dev["out_u16"] == 0) and np.all(dev["out_pre_u16"] == 0))
    return res


SattRig.verify = _satt_verify
