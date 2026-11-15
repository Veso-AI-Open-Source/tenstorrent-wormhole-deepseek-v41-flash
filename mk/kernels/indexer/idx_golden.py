"""k12 decode indexer: host golden (numpy + whemu) of EXACTLY the arithmetic and selection rules the device runs
(mk/kernels/indexer/*.cpp), plus the reference-side checks (tie adjudication against the official scores).

Device arithmetic per 32-key tile (idx_kernel.cpp, rule V1 golden = whemu, class mm/split/HiFi2/bf16/h32/k32-128/fp32dst):
  S[h, j]  = for kt in 0..D/32-1, r in 0..7:
               Dst += Qhi_r[:, kt] @ K[kt]^T ; Dst += Qlo_r[:, kt] @ K[kt]^T
             (16 matmul_block calls per kt, HiFi2, fp32 Dst; Qhi = q with the last bf16 mantissa bit cleared,
              Qlo = q - Qhi, residue-masked col % 8 == r so each 8-term MVMUL group has at most 1 nonzero product)
  e        = rne_bf16(S)                     mirror of the einsum's bf16 output (M:556; torch rounds RNE)
  r        = relu(e)                         (SFPU: negative or -0.0 -> +0.0)
  p        = rne_bf16(r * w_h)               SFPMUL (exact bf16 x bf16 product) + RNE   (M:557 bf16 multiply)
  acc_top  = ((0 + p_0) + p_1) ... + p_15    SFPADD fp32, heads 0..15 in order
  acc_bot  = ((0 + p_16) + ...) + p_31       heads 16..31 in order
  score    = rne_bf16(acc_top + acc_bot)     torch's bf16 sum over 32 heads (M:557) = two sequential fp32 16-head chunks
                                             (aten multi_row_sum, level_step 16), measured on the oracle venv: 100% on
                                             2^18 adversarial columns (sequential 0..31: 10 misses)
  key      = order-preserving u16 of the bf16 score (-0 -> +0 first): neg -> ~bits, else bits | 0x8000
Selection: exact top-k by (key desc, global index asc) (DESIGN P8, SEM-7); candidate pool (M:583-610): block key = max of
the 8 entry keys of a block, the block holding entry n_c-1 pinned above everything, top-min(2048, B) blocks by (key desc,
block index asc); Reindex layers score only entries of kept blocks.
Entry sharding (DESIGN 2.3): owner(j) = (j >> 3) & 7; chip c's local index l = 8 * (j >> 6) + (j & 7).
"""
import hashlib
import os
import subprocess
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(MK)

_W = None


def whemu():
    """The COMMITTED mk/tests/whemu.py (T093), loaded as a private module; records its sha."""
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


# ------------------------------------------------------------------------------------------------- bit helpers
def u16_to_f32(u):
    return (np.asarray(u, np.uint16).astype(np.uint32) << 16).view(np.float32)


def f32_bits(x):
    return np.ascontiguousarray(np.asarray(x, np.float32)).view(np.uint32)


def rne_bf16_bits(x):
    """fp32 -> bf16 RNE exactly as the device's SFPU integer sequence (and v81 typecast fp32->fp16b):
    (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000, returned as u16 (finite inputs)."""
    b = f32_bits(x).astype(np.uint64)
    r = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return (r >> 16).astype(np.uint16)


def rne_bf16(x):
    return u16_to_f32(rne_bf16_bits(x))


def key16(score_u16):
    """Order-preserving 16-bit key of a bf16 score: -0 -> +0, negative -> ~bits, non-negative -> bits | 0x8000."""
    b = np.asarray(score_u16, np.uint16).copy()
    b[b == 0x8000] = 0
    neg = (b & 0x8000) != 0
    return np.where(neg, (~b) & 0xFFFF, b | 0x8000).astype(np.uint16)


def split_q(q16):
    """bf16 q -> (hi, lo) fp32 arrays: hi = top 1+6 mantissa bits (SrcB's phase-0/1 field), lo = the last bf16 bit."""
    q = u16_to_f32(q16)
    hi = (f32_bits(q) & np.uint32(0xFFFE0000)).view(np.float32)
    lo = (q - hi).astype(np.float32)
    assert np.array_equal((hi + lo).astype(np.float32), q)
    return hi, lo


# ------------------------------------------------------------------------------------------------- device scoring
def device_S(q16, ik16, H_pad=32, nc=8):
    """fp32 Dst S [H_pad, n] of the device's residue-expanded split-HiFi2 q . k^T (whemu matmul_dst), per 32-key tile.
    q16 [H, D] u16 (rows >= H are zero), ik16 [n, D] u16. Columns are independent, so all tiles at once."""
    W = whemu()
    H, D = q16.shape
    n = ik16.shape[0]
    qp = np.zeros((H_pad, D), np.uint16)
    qp[:H] = q16
    hi, lo = split_q(qp)
    kt = u16_to_f32(ik16).T.copy()           # [D, n] = in1 (SrcA), K x N
    d = np.zeros((H_pad, n), np.float32)
    idx32 = np.arange(32)
    for t in range(D // 32):
        sl = slice(32 * t, 32 * t + 32)
        hi_t, lo_t, kt_t = hi[:, sl], lo[:, sl], kt[sl]
        for r in range(nc):
            m = ((idx32 % nc) == r)[None, :]
            d = W.matmul_dst(np.where(m, hi_t, np.float32(0)), kt_t, "HiFi2", "fp32", dest0=d)
            d = W.matmul_dst(np.where(m, lo_t, np.float32(0)), kt_t, "HiFi2", "fp32", dest0=d)
    return d


def device_scores(q16, w16, ik16, H=None, nc=8):
    """Full device pipeline -> dict(S fp32 [32,n], head u16 [32,n], prod u16 [32,n], score u16 [n], key u16 [n])."""
    W = whemu()
    sf = W.sfpu
    H = q16.shape[0] if H is None else H
    S = device_S(q16, ik16, nc=nc)
    head = rne_bf16_bits(S)
    e = u16_to_f32(head)
    r = np.where(e < 0, np.float32(0), e).astype(np.float32)          # relu; -0.0 < 0 is False -> handled below
    r = np.where(f32_bits(r) == 0x80000000, np.float32(0), r)         # SFPU relu writes +0 for the sign-set lanes
    wp = np.zeros(32, np.float32)
    wp[:H] = u16_to_f32(w16)
    prod_f = np.stack([sf.mul(r[h], np.full_like(r[h], wp[h])) for h in range(32)])
    prod = rne_bf16_bits(prod_f)
    p = u16_to_f32(prod)
    n = S.shape[1]
    top = np.zeros(n, np.float32)
    for h in range(16):
        top = sf.add(top, p[h])
    bot = np.zeros(n, np.float32)
    for h in range(16, 32):
        bot = sf.add(bot, p[h])
    tot = sf.add(top, bot)
    score = rne_bf16_bits(tot)
    return dict(S=S, head=head, prod=prod, score=score, key=key16(score))


def ref_pipeline_from_head(head16, w16):
    """The reference's arithmetic after the einsum, in numpy (for cross-checking fixture intermediates): bf16 relu*w,
    two sequential fp32 16-head chunks, RNE bf16. Returns (prod u16, score u16)."""
    e = u16_to_f32(head16)
    r = np.maximum(e, np.float32(0))
    w = u16_to_f32(w16)[:, None]
    prod = rne_bf16_bits((r * w).astype(np.float32))
    p = u16_to_f32(prod)
    H = p.shape[0]
    accs = []
    for c0 in range(0, H, 16):
        a = np.zeros(p.shape[1], np.float32)
        for h in range(c0, min(H, c0 + 16)):
            a = (a + p[h]).astype(np.float32)
        accs.append(a)
    tot = accs[0]
    for a in accs[1:]:
        tot = (tot + a).astype(np.float32)
    return prod, rne_bf16_bits(tot)


# ------------------------------------------------------------------------------------------------- compressor golden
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


_VEC = _vec_elems()


def _pack_tile_vecs(v_f32):
    t = np.zeros(1024, np.float32)
    v = np.asarray(v_f32, np.float32).reshape(-1)
    t[:v.size] = v
    return t[_VEC]


def _unpack_tile_vecs(vecs, D):
    out = np.zeros(1024, np.float32)
    out[_VEC.reshape(-1)] = np.asarray(vecs, np.float32).reshape(-1)
    return out[:D].copy()


def _swap_key(W, x):
    s = W.f2u(np.asarray(x, np.float32)).view(np.int32).astype(np.int64)
    return np.where(s < 0, -(s & 0x7FFFFFFF) - 1, s)


def _lanes_allsum(sf, v):
    v = np.asarray(v, np.float32)
    for sh in (4, 2, 1):
        r = np.roll(v.reshape(v.shape[:-1] + (4, 8)), sh, axis=-1).reshape(v.shape)
        v = sf.add(v, r)
    s = v.reshape(v.shape[:-1] + (4, 8))
    rows = [np.repeat(s[..., i:i + 1, :], 4, axis=-2).reshape(v.shape) for i in range(4)]
    return sf.add(sf.add(rows[0], rows[1]), sf.add(rows[2], rows[3]))


def device_compressor(meta, arrays, eps=1e-20):
    """Exact whemu model of the Q-core compressor (r2 pair-state update + 2-entry softmax pool + RMSNorm; r1 RMSNorm)."""
    W = whemu()
    sf = W.sfpu
    D = int(meta["D"])
    ratio = int(meta["ratio"])
    out = dict(ratio=ratio, emits=bool(meta["emits"]))
    if ratio == 2:
        slot = int(meta["start_pos"]) & 1
        kv1 = np.asarray(arrays["kv_state0"], np.float32).copy()
        sc1 = np.asarray(arrays["sc_state0"], np.float32).copy()
        kv1[slot] = np.asarray(arrays["kc"], np.float32)
        sc1[slot] = np.asarray(arrays["sc"], np.float32)
        out.update(kv_state1=kv1, sc_state1=sc1)
        if not meta["emits"]:
            return out
        Vs0 = _pack_tile_vecs(sc1[0])[:16]
        Vs1 = _pack_tile_vecs(sc1[1])[:16]
        V0 = _pack_tile_vecs(kv1[0])[:16]
        V1 = _pack_tile_vecs(kv1[1])[:16]
        mx = np.where(_swap_key(W, Vs0) >= _swap_key(W, Vs1), Vs0, Vs1).astype(np.float32)
        e0 = W.ftz(W.sfpu_run("exp", sf.add(Vs0, -mx)))
        e1 = W.ftz(W.sfpu_run("exp", sf.add(Vs1, -mx)))
        inv = sf.reciprocal(sf.add(e0, e1), 2)
        w0 = sf.mul(e0, inv)
        w1 = sf.mul(e1, inv)
        p = W.ftz(sf.mad(V1, w1, sf.mul(V0, w0)))
        Vp = np.zeros((32, 32), np.float32)
        Vx = np.zeros((32, 32), np.float32)
        Vp[:16] = p
        Vx[:16] = W.ftz(rne_bf16(p))
        pooled_f32 = _unpack_tile_vecs(Vp, D)
        pooled_bf16 = rne_bf16_bits(_unpack_tile_vecs(Vx, D))
        out.update(pooled=pooled_f32, pooled_bf16=pooled_bf16)
    else:
        Vx = _pack_tile_vecs(u16_to_f32(arrays["kv_bf16"]))
    Vw = _pack_tile_vecs(np.asarray(arrays["norm_w"], np.float32))
    acc = np.zeros(32, np.float32)
    for k in range(16):
        acc = sf.mad(Vx[k], Vx[k], acc)
    tot = _lanes_allsum(sf, acc)[0]
    r = sf.rsqrt(sf.mad(tot, np.float32(1.0 / D), np.float32(eps)))
    Vout = np.zeros((32, 32), np.float32)
    Vout[:16] = W.ftz(rne_bf16(sf.mul(Vw[:16], sf.mul(Vx[:16], r))))
    out["latent"] = rne_bf16_bits(_unpack_tile_vecs(Vout, D))
    return out


# ------------------------------------------------------------------------------------------------- selection rules
def topk_keys(keys, idx, k):
    """Indices (from idx) of the k largest keys, ties -> lower idx first; returned in (key desc, idx asc) order."""
    keys = np.asarray(keys, np.int64)
    idx = np.asarray(idx, np.int64)
    order = np.lexsort((idx, -keys))
    return idx[order[:k]]


def block_keys(keys, n_c, bs=8):
    """Block key = max entry key of each 8-entry block; the block holding entry n_c - 1 pinned (0x10000)."""
    nb = (n_c + bs - 1) // bs
    kk = np.zeros(nb * bs, np.int64)
    kk[:n_c] = keys[:n_c]
    bk = kk.reshape(nb, bs).max(axis=1)
    bk[(n_c - 1) // bs] = 0x10000
    return bk


def candidate_blocks(keys, n_c, topk_blocks, bs=8):
    """Kept blocks (bool [nb]) under the device rule."""
    bk = block_keys(keys, n_c, bs)
    nb = bk.size
    kept = topk_keys(bk, np.arange(nb), min(topk_blocks, nb))
    m = np.zeros(nb, bool)
    m[kept] = True
    return m


def select(keys, n_c, k, cand_blocks=None, bs=8):
    """Device top-k (sorted ascending by position) over entries < n_c, restricted to kept blocks when given."""
    idx = np.arange(n_c)
    kk = np.asarray(keys[:n_c], np.int64)
    if cand_blocks is not None:
        ok = cand_blocks[idx // bs]
        idx, kk = idx[ok], kk[ok]
    return np.sort(topk_keys(kk, idx, min(k, idx.size)))


# ------------------------------------------------------------------------------------------------- sharding
NCHIP = 8


def owner(j):
    return (np.asarray(j) >> 3) & 7


def local_index(j):
    j = np.asarray(j)
    return ((j >> 6) << 3) | (j & 7)


def global_index(chip, l):
    l = np.asarray(l)
    return ((l >> 3) << 6) | (chip << 3) | (l & 7)


def shard_entries(n_c, chip):
    """Global entries < n_c owned by `chip`, ascending (= local order)."""
    j = np.arange(n_c)
    return j[owner(j) == chip]


def local_select(keys, n_c, chip, k, cand_blocks=None, bs=8):
    """Chip-local exact top-k: (global idx asc) of the chip's k_local = min(k, n_local) best (key desc, idx asc)."""
    j = shard_entries(n_c, chip)
    if cand_blocks is not None:
        j = j[cand_blocks[j // bs]]
    kk = np.asarray(keys, np.int64)[j]
    return np.sort(topk_keys(kk, j, min(k, j.size)))


# ------------------------------------------------------------------------------------------------- reference checks
def check_selection(scores, sel, k):
    """c07 replay/topk.check_selection in numpy: is `sel` a valid top-k of `scores` (fp32, -inf = masked)?"""
    s = np.asarray(scores, np.float64)
    k = min(k, s.size)
    sel = np.asarray(sel, np.int64)
    if k == 0:
        return dict(ok=int(sel.size == 0), missing_above=0, below=0, n_tie=0)
    vstar = np.sort(s)[::-1][k - 1]
    above, tie = s > vstar, s == vstar
    insel = np.zeros(s.size, bool)
    insel[sel] = True
    missing_above = int((above & ~insel).sum())
    below = int((insel & ~above & ~tie).sum())
    need = k - int(above.sum())
    tie_ok = int((insel & tie).sum()) == need
    ok = int(missing_above == 0 and below == 0 and tie_ok and sel.size == k and np.unique(sel).size == sel.size)
    return dict(ok=ok, missing_above=missing_above, below=below, n_tie=int(tie.sum()), v_star=float(vstar))


def tieadj_overlap(scores, a, b, k):
    """|a & b| + swaps inside the boundary tie class of `scores`, over |b| (c07 topk.tieadj_overlap)."""
    s = np.asarray(scores, np.float64)
    k = min(k, s.size)
    if k == 0:
        return dict(raw=1.0, tieadj=1.0, n_diff=0)
    vstar = np.sort(s)[::-1][k - 1]
    A, B = set(int(x) for x in a), set(int(x) for x in b)
    inter = len(A & B)
    ao = [x for x in A - B if s[x] == vstar]
    bo = [x for x in B - A if s[x] == vstar]
    nb = max(len(B), 1)
    return dict(raw=inter / nb, tieadj=(inter + min(len(ao), len(bo))) / nb, n_diff=len(A ^ B))
