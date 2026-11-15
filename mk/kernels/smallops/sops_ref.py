"""k08 small ops: numpy DEVICE MODEL of mk/kernels/smallops/sops_sfpu.hpp + k08_brisc.cpp (the V-tier golden), and the
torch/fp64 SEMANTIC references of the official model (M = inference/model.py, K = dsv41/ref/kernel.py).

Device model = the exact SFPU instruction dataflow of each op, built on mk/tests/whemu.py:
  SFPMAD a*b+c        whemu.sfpu.mad   (bit-perfect vs the ISA C model, c01); a + b = mad(1, a, b), a * b = mad(a, b, 0)
  the compiler FUSES  x*y + z into one SFPMAD (sfpi-gcc; checked by the probe case: tile 4 = x*y - round(y*x))
  exp / sigmoid       whemu.sfpu.exp / sigmoid (SfpuExec of the extracted v81 programs = _sfpu_exp_accurate_<true>,
                      _sfpu_sigmoid_<true>); softplus / sqrt = the stock tile ops (whemu.sfpu.softplus / sqrt)
  reciprocal          whemu.sfpu.reciprocal(x, 2) (sfpu_reciprocal_iter<2> port); rsqrt / sqrt = the LLK body ports
  min / max           SFPSWAP VEC_MIN_MAX (sign-magnitude integer order: -0 < +0)
  rne_bf16            float32_to_bf16_rne (integer RNE); every SFPSTORE flushes fp32 denormals to signed zero
  lanes / SFPSHFT2 / SFPTRANSP  exact data movement (see sops_sfpu.hpp header for the canonical reduction trees)
Lane layout: vector k (0..31) of a 32x32 tile = face k//8, row group (k%8)//2, column parity k%2; lane L = row L//8,
column L%8 of that 4x8 group (ISA SFPLOAD.md).
"""
import numpy as np

import whemu as W

S = W.sfpu
F32 = np.float32


def f32(x):
    return np.asarray(x, F32)


def b2f(bits):
    return W.u2f(np.asarray(bits, np.uint32))


def f2b(x):
    return W.f2u(f32(x))


# ------------------------------------------------------------------------------------------------ primitives
def mad(a, b, c):
    return S.mad(f32(a), f32(b), f32(c))


def add(a, b):
    return S.add(f32(a), f32(b))


def mul(a, b):
    return S.mul(f32(a), f32(b))


def sub(a, b):
    return S.add(f32(a), -f32(b))


def store(x):
    """SFPSTORE (fp32 Dst): denormals -> signed zero."""
    return W.ftz(f32(x))


def rne_bf16(x):
    u = f2b(x).astype(np.uint64)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return b2f((u & 0xFFFFFFFF).astype(np.uint32))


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
    return S.reciprocal(f32(x), 2)


def rsqrt(x):
    return S.rsqrt(f32(x))


def sqrt(x):
    return S.sqrt(f32(x))


def exp(x):
    return W.sfpu_run("exp", f32(x))


def sigmoid(x):
    return W.sfpu_run("sigmoid", f32(x))


def softplus(x):
    return W.sfpu_run("softplus", f32(x), params=[0x3F800000, 0x3F800000, 0x41A00000])


def copysgn(a, s):
    return b2f((f2b(a) & np.uint32(0x7FFFFFFF)) | (f2b(s) & np.uint32(0x80000000)))


def vabs(x):
    return b2f(f2b(x) & np.uint32(0x7FFFFFFF))


# ------------------------------------------------------------------------------------------------ tile <-> vectors
def _vec_elems():
    """[32 vectors, 32 lanes] -> row-major element index (32 r + c) of a 32x32 tile."""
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
    """dense 32x32 (or 1024-vector) tile -> [32, 32] float32 vectors."""
    return f32(np.asarray(tile, F32).reshape(-1)[VEC])


def vecs_tile(v):
    out = np.zeros(1024, F32)
    out[VEC.reshape(-1)] = f32(v).reshape(-1)
    return out.reshape(32, 32)


# ------------------------------------------------------------------------------------------------ reductions
def rot1(v):
    """SFPSHFT2 SUBVEC_SHFLROR1 on a [..., 32] lane array: inside each 8-lane row, lane i <- lane i-1."""
    v = f32(v)
    s = v.reshape(v.shape[:-1] + (4, 8))
    return np.roll(s, 1, axis=-1).reshape(v.shape)


def transp_bcast(v):
    """SFPTRANSP with v in all four registers: register i = row i of v broadcast to all 4 rows -> list of 4 arrays."""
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
    assert np.all(out.view(np.uint32) == out[..., :1].view(np.uint32)), "lanes_allsum not lane-uniform"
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


# ------------------------------------------------------------------------------------------------ ops (device model)
def rmsnorm(x_tiles, w_tiles, inv_n, eps):
    """x_tiles, w_tiles: [NT, 32, 32] dense fp32 (bf16-valued). -> (y [NT,32,32] f32 bf16-valued, total, r)"""
    tot = F32(tile_sumsq(x_tiles[0]))
    for t in range(1, len(x_tiles)):
        tot = add(tot, tile_sumsq(x_tiles[t]))
    r = rsqrt(mad(tot, inv_n, eps))      # the compiler fuses ms = tot * inv_n into ms + eps
    y = np.stack([store(rne_bf16(mul(w_tiles[t], mul(x_tiles[t], r)))) for t in range(len(x_tiles))])
    return y, F32(tot), F32(r)


def hc_pre(X, p):
    """X [4, ...] fp32 copies, p[4] fp32 -> rne_bf16(((X0*p0 + X1*p1) + X2*p2) + X3*p3) (fused mads)."""
    y = mul(X[0], p[0])
    y = mad(X[1], p[1], y)
    y = mad(X[2], p[2], y)
    y = mad(X[3], p[3], y)
    return store(rne_bf16(y))


def hc_post(x, R, post, comb):
    """x [...], R [4, ...], post[4], comb[4][4] (comb[i][j]: source i -> destination j) -> [4, ...]"""
    out = []
    for j in range(4):
        s = mul(R[0], comb[0][j])
        s = mad(R[1], comb[1][j], s)
        s = mad(R[2], comb[2][j], s)
        s = mad(R[3], comb[3][j], s)
        out.append(store(rne_bf16(mad(x, post[j], s))))
    return np.stack(out)


def sinkhorn_tokens(m, scale, base, eps, iters=20):
    """m [24, T] fp32 (entry-major, any number of tokens: lanewise) -> pre [4,T], post [4,T], comb [4,4,T]"""
    m = f32(m)
    pre = np.stack([store(add(sigmoid(mad(m[f], scale[0], base[f])), eps)) for f in range(4)])
    post = []
    for f in range(4):
        sy = sigmoid(mad(m[4 + f], scale[1], base[4 + f]))
        post.append(store(add(sy, sy)))
    post = np.stack(post)
    C = np.zeros((4, 4) + m.shape[1:], F32)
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
            C[j, k] = store(mad(es[k], r, eps))

    def cols(C):
        for k in range(4):
            s = add(add(add(C[0, k], C[1, k]), C[2, k]), C[3, k])
            r = recip(add(s, eps))
            for j in range(4):
                C[j, k] = store(mul(C[j, k], r))

    def rows(C):
        for j in range(4):
            s = add(add(add(C[j, 0], C[j, 1]), C[j, 2]), C[j, 3])
            r = recip(add(s, eps))
            for k in range(4):
                C[j, k] = store(mul(C[j, k], r))

    cols(C)
    for _ in range(iters - 1):
        rows(C)
        cols(C)
    return pre, post, C


def router_score(logits, bias):
    """stock softplus_tile (beta 1, threshold 20, INP_FLOAT32) -> sqrt_tile -> key = s + bias (SFPU binary add)"""
    s = store(sqrt(store(softplus(logits))))
    key = store(add(s, bias))
    return s, key


def order_key(bits):
    u = np.asarray(bits, np.uint32).copy()
    u[u == np.uint32(0x80000000)] = 0
    return np.where(u >> 31, ~u, u | np.uint32(0x80000000)).astype(np.uint32)


def top6(key):
    """(order-preserving key desc, index asc) -- k08_brisc.cpp MODE 1"""
    k = order_key(f2b(key)).astype(np.int64)
    o = np.lexsort((np.arange(k.size), -k))
    return o[:6]


def router_renorm(sv, eps, rscale):
    s = add(add(add(add(add(sv[0], sv[1]), sv[2]), sv[3]), sv[4]), sv[5])
    r = recip(add(s, eps))
    return np.array([store(mul(mul(sv[k], r), rscale)) for k in range(6)], F32)


def rope(x, c, s, inverse=False):
    """x, c, s [..., D] with pairs (2j, 2j+1); c / s hold the pair's value at both columns. -> rne_bf16 result."""
    x, c, s = f32(x), f32(c), f32(s)
    re, im = x[..., 0::2], x[..., 1::2]
    cc, ss = c[..., 0::2], s[..., 0::2]
    t = mul(im, ss)
    u = mul(re, ss)
    if not inverse:
        re2, im2 = mad(re, cc, -t), mad(im, cc, u)
    else:
        re2, im2 = mad(re, cc, t), mad(im, cc, -u)
    y = np.empty_like(x)
    y[..., 0::2] = store(rne_bf16(re2))
    y[..., 1::2] = store(rne_bf16(im2))
    return y


def swiglu(g, u, w=None):
    """-> (h, gb, ub) f32 arrays (h, gb, ub bf16-valued)"""
    gb, ub = store(rne_bf16(g)), store(rne_bf16(u))
    gg = vmin(gb, F32(10.0))
    uu = vmin(vmax(ub, F32(-10.0)), F32(10.0))
    sl = mul(gg, sigmoid(gg))
    h = mul(sl, uu)
    if w is not None:
        h = mul(h, w)
    return store(rne_bf16(h)), gb, ub


def rs8_rows(x):
    """residue-spread split rows of a bf16 vector x [K]: 16 rows, rows 0-7 = x_hi at k = r mod 8, rows 8-15 = x_lo."""
    x = f32(x)
    hi = W.u2f(W.f2u(x) & np.uint32(0xFFFE0000))
    lo = (x - hi).astype(F32)
    assert np.array_equal((hi + lo).astype(F32), x)
    rows = np.zeros((16, x.size), F32)
    for r in range(8):
        rows[r, r::8] = hi[r::8]
        rows[8 + r, r::8] = lo[r::8]
    return rows


def rs8_rowsum(D, scale=None):
    """D [16, N] Dst rows -> [N] column totals ((T0+T1)+(T2+T3)), T_i = (r_i + r_{4+i}) + (r_{8+i} + r_{12+i})."""
    D = f32(D)
    T = [add(add(D[i], D[4 + i]), add(D[8 + i], D[12 + i])) for i in range(4)]
    tot = add(add(T[0], T[1]), add(T[2], T[3]))
    if scale is not None:
        tot = mul(tot, scale)
    return store(tot)


def mv_rs8(x, Wkn, scale=None):
    """residue-spread split-HiFi2 matvec: x [K] bf16, Wkn [K, N] bf16 -> [N] (whemu matmul_dst, then rs8_rowsum)"""
    D = W.matmul_dst(rs8_rows(x), f32(Wkn), "HiFi2", "fp32")
    return rs8_rowsum(D, scale), D


def mix_stats_rinv(X_tiles, inv_n, eps):
    tot = F32(tile_sumsq(X_tiles[0]))
    for t in range(1, len(X_tiles)):
        tot = add(tot, tile_sumsq(X_tiles[t]))
    return F32(rsqrt(mad(tot, inv_n, eps))), F32(tot)


def engram_gate(h_tiles, k_tiles, w_tiles, inv_n, eps, sdim, clampv):
    """per copy: tiles [NT,32,32] -> (gate, dot, hh, kk, hwk)"""
    hh = kk = hwk = None
    for t in range(len(h_tiles)):
        a, b, c = tile_sumsq(h_tiles[t]), tile_sumsq(k_tiles[t]), tile_sum3(h_tiles[t], w_tiles[t], k_tiles[t])
        hh = F32(a) if hh is None else add(hh, a)
        kk = F32(b) if kk is None else add(kk, b)
        hwk = F32(c) if hwk is None else add(hwk, c)
    r1 = rsqrt(mad(hh, inv_n, eps))
    r2 = rsqrt(mad(kk, inv_n, eps))
    rstd = mul(r1, r2)
    dot = mul(mul(hwk, rstd), sdim)
    m = vmax(vabs(dot), clampv)
    sq = copysgn(sqrt(m), dot)
    return F32(store(sigmoid(sq))), F32(store(dot)), F32(hh), F32(kk), F32(hwk)


def engram_apply(h, v, gate):
    return store(rne_bf16(mad(v, gate, h)))


# ------------------------------------------------------------------------------------------------ Engram dequant (DM)
def e4m3_e8m0_to_bf16_bits(b, sc):
    """k08_brisc.cpp MODE 2, integer model (vectorised)."""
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
    sub = sign | rne_shift(v149, np.full_like(v149, 16))
    out = np.where(ebf >= 255, sign | 0x7F80, np.where(ebf >= 1, normal, sub))
    out = np.where((e == 0) & (m == 0), sign, out)
    out = np.where((sc == 255) | ((e == 15) & (m == 7)), 0x7FC0, out)
    return out.astype(np.uint16)
