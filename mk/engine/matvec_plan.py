"""k02 matvec contract (stage k02_matvec_sim): K-split, W-core unit plans, the bank resident-stream layout, the
dense-row partial landing, the control records of the W cores and the gang reducers, and the whemu replay of the
exact device op sequence. Pure numpy; no ttnn. Consumers: mk/kernels/matvec/run_matvec.py (k02 V tier, k03 S tier),
c04b_packer (stream image order), e01 (integration into the DMK W / A roles).

CONTRACT (also written as mk/engine/plan/k02_matvec_contract.json by contract_json()):
  * K-split: a matvec with Kt K-tiles over S slices: slice s covers tiles [k0(s), k0(s) + nk(s)), nk(s) = Kt // S + 1
    for s < Kt % S, else Kt // S; k0 cumulative (contiguous, balanced, the first slices one tile longer).
  * Slice -> W core: slice s runs on bank b = s // 2 (c04 w_pairs order), member m = s % 2 (0 reader, 1 partner).
  * Bank stream: one contiguous span of tiles per bank in BANK ORDER: for each matvec in phase order, the reader's unit
    then the partner's unit (members without a slice skip). A member streams its unit only after every earlier unit of
    the bank finished (ring token: wait own token >= #partner units before it, pass one token after it).
  * Tiles inside a unit (consumption order): STD / SPLIT: for each group of bct n-tiles (j0 = 0, bct, ...): for k in the
    slice: the group's ct = min(bct, J - j0) tiles W[k][j0 .. j0+ct); MHC (fn = Fh + Fl, Fh = bf16_rne(fn),
    Fl = bf16_rne(fn - Fh)): for each n-tile j: for k: Fh[k][j], Fl[k][j].
  * Partial landing (per reducer of n-tiles [j0, j0 + JR)): S dense fp32 tiles [RH x 32] (RH = 8 in the engine:
    JR <= 8, S <= 24 -> 24 KiB inside c04's 36 KiB red_land); tile s = slice s; row j - j0 = slice s's [1x32] partial
    of n-tile j (face-left row at (2*(r//16))*fr*64 + (r%16)*64, face-right row + fr*64, fr = min(RH, 16)).
  * Reduce: y = T0; y += T1; ...; y += T(S-1) (SFPU fp32, slice order), one [RH x 32] result tile.
  * Activation split: x_lo = x - x_hi, x_hi = x with the bf16 mantissa LSB cleared; the hi pass reads x itself (HiFi2
    SrcB reads only x's top 1+6 bits), the lo pass reads the x_lo tiles the W BRISC builds.
  * Ring chunk rule (L1 only, the DRAM stream has no pads): the TRISC consumes the ring in chunks (one K step of one
    n-tile group: ct pages for STD / SPLIT, 2 for MHC) that must be L1-contiguous; when a chunk would straddle the ring
    end, the producer pushes the remaining slots as pad pages and the consumer pops them (ring_pads() predicts them).
"""
from __future__ import annotations

import json
import os
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN_PATH = os.path.join(HERE, "plan", "c04_plan.json")
CONTRACT_PATH = os.path.join(HERE, "plan", "k02_matvec_contract.json")

# op codes / record words (mk/kernels/matvec/mv_common.hpp + mk/kernels/dmk/rs8_mv.hpp)
OP = dict(NOP=0, STOP=1, RECONFIG=2, MV_STD=3, MV_SPLIT=4, MV_MHC=5, ACT=6, ACT_END=7, REDUCE=8, MV_RS8=9)
FL_OP = {"std": OP["MV_STD"], "split": OP["MV_SPLIT"], "mhc": OP["MV_MHC"], "rs8": OP["MV_RS8"]}
CR_WORDS, CL_HDR_BYTES = 32, 16
W_EPOCH, W_EPOCH_WORD, W_LAND, W_SLICE, W_GEOM, W_RCNT, W_RXY, W_SOFF, W_TOK = 20, 21, 22, 23, 24, 25, 26, 30, 31
R_TARGET, R_CNT, R_RES, R_RES_BYTES, R_DONE = 20, 21, 22, 23, 24
TOK_PASS = 0x80000000
CNT = dict(SYNC=0, PROG_BR=8, PROG_NC=9, PROG_TR0=10, PROG_TR1=11, PROG_TR2=12, TERM=16, OPS_BR=20, OPS_NC=21,
           OPS_TR0=22, OPS_TR1=23, OPS_TR2=24, DEADMAN=27, FAIL_BR=28, FAIL_NC=29, T0_BR=30, T1_BR=31, T0_NC=32,
           T1_NC=33, PADS_NC=34, PADS_TR0=35, TOKEN=40, TOK_SEEN=41, UNITS=42, TILES=43, CSUM=44)
CSUM_MAX_UNITS = 10
DONE_MAGIC = 0x444F4E45
RT_COUNT = 16
FLAG_VERIFY = 16
PAGE = {"bf16": 2048, "bfp8": 1088, "bfp4": 576}
# trust-map weight class of each stream format / unit pass (c01b key format)
DST_HALF_SYNC_FP32_TILES = 4


def load_plan(path=PLAN_PATH):
    return json.load(open(path))


# ---------------------------------------------------------------------------------------------------------------------
# K-split, slices, units
# ---------------------------------------------------------------------------------------------------------------------
def ksplit(Kt, S):
    """[(k0, nk)] for s in 0..S-1: contiguous balanced slices, the first Kt % S one tile longer."""
    assert 1 <= S <= Kt, (Kt, S)
    q, r = divmod(Kt, S)
    out, k0 = [], 0
    for s in range(S):
        nk = q + (1 if s < r else 0)
        out.append((k0, nk))
        k0 += nk
    return out


def slice_core(s):
    """slice s -> (bank index in w_pairs order, member 0 reader / 1 partner)"""
    return s // 2, s % 2


def unit_tile_order(fl, k0, nk, J, bct):
    """[(which, k, j)] of one unit in consumption order; which = 'w' (STD/SPLIT) or 'fh' / 'fl' (MHC)."""
    out = []
    if fl == "mhc":
        for j in range(J):
            for k in range(k0, k0 + nk):
                out += [("fh", k, j), ("fl", k, j)]
        return out
    for j0 in range(0, J, bct):
        ct = min(bct, J - j0)
        for k in range(k0, k0 + nk):
            out += [("w", k, j0 + jj) for jj in range(ct)]
    return out


def max_bct(fl):
    return {"std": 4, "split": 2, "mhc": 1, "rs8": 4}[fl]


def unit_chunks(fl, J, nk, bct):
    """consumption chunk sizes (ring pages) of one unit in order (mv_dm.hpp Chunks / mv_ops.hpp ring_align)"""
    if fl == "mhc":
        return [2] * (J * nk)
    out = []
    for j0 in range(0, J, bct):
        out += [min(bct, J - j0)] * nk
    return out


def ring_pads(units, cap):
    """pad pages the ring chunk rule inserts for a core's units (in record order), ring of cap pages from its base"""
    pos = pads = 0
    for u in units:
        for cs in unit_chunks(u["fl"], u["J"], u["nk"], u["bct"]):
            assert cs <= cap, (cs, cap)
            if pos + cs > cap:
                pads += cap - pos
                pos = 0
            pos += cs
            if pos == cap:
                pos = 0
    return pads


def dense_row_offsets(RH, j):
    """byte offsets (left, right) of row j inside a dense [RH x 32] fp32 tile"""
    fr = min(RH, 16)
    left = (2 * (j // 16)) * fr * 64 + (j % 16) * 64
    return left, left + fr * 64


def dense_tile_rows(tile_bytes, RH):
    """[RH, 32] fp32 values of one dense tile from its raw bytes (tile layout: faces of min(RH,16) rows)"""
    a = np.frombuffer(tile_bytes, np.uint32)
    out = np.empty((RH, 32), np.uint32)
    for j in range(RH):
        lo, ro = dense_row_offsets(RH, j)
        out[j, :16] = a[lo // 4:lo // 4 + 16]
        out[j, 16:] = a[ro // 4:ro // 4 + 16]
    return out


def dense_tile_rows_bf16(tile_bytes, RH):
    """[RH, 32] bf16 bit patterns of one dense bf16 tile (faces of min(RH,16) rows x 16 bf16 = 32 B per face row)"""
    a = np.frombuffer(tile_bytes, np.uint16)
    fr = min(RH, 16)
    out = np.empty((RH, 32), np.uint16)
    for j in range(RH):
        g, r = j // 16, j % 16
        lo = ((2 * g) * fr * 32 + r * 32) // 2
        ro = ((2 * g + 1) * fr * 32 + r * 32) // 2
        out[j, :16] = a[lo:lo + 16]
        out[j, 16:] = a[ro:ro + 16]
    return out


class Phase:
    """One launch of the W cores + gang reducers: a list of matvecs (phase order) sharing the act_in landing.

    mats: dicts with fl ('std' | 'split' | 'mhc'), Kt, J, S (slices = W cores), bct, act0 (first act_in tile of this
    matvec's activation vector), JR (n-tiles per reducer), RH (dense tile rows), out ('fp32' | 'bf16'), wfmt
    ('bf16' | 'bfp8' | 'bfp4', the stream format; one per phase)."""

    def __init__(self, mats, wpairs, red_cells, *, n_act, wfmt="bf16", land_off, cnt_off, res_off, ring_pages):
        self.mats = [dict(m) for m in mats]
        self.wpairs = wpairs
        self.n_act = n_act
        self.wfmt = wfmt
        self.page = PAGE[wfmt]
        for m in self.mats:
            m.setdefault("bct", max_bct(m["fl"]))
            assert 1 <= m["bct"] <= max_bct(m["fl"]), m
            assert m["S"] <= 2 * len(wpairs) and m["S"] <= m["Kt"], m
            assert 1 <= m["JR"] <= m["RH"] and m["RH"] in (8, 16, 32), m
            assert m["act0"] + m["Kt"] <= n_act <= 256, (m, n_act)
            assert m["fl"] != "mhc" or wfmt == "bf16"
            m["slices"] = ksplit(m["Kt"], m["S"])
            m["nred"] = -(-m["J"] // m["JR"])
            assert m["nred"] <= 8, m
        self.S_max = max(m["S"] for m in self.mats)
        # reducers: sequential cells, one matvec per reducer
        self.reducers = []
        ri = 0
        for mi, m in enumerate(self.mats):
            m["red"] = []
            for r in range(m["nred"]):
                j0, j1 = r * m["JR"], min(m["J"], (r + 1) * m["JR"])
                self.reducers.append(dict(index=ri, mat=mi, j0=j0, j1=j1, cell=tuple(red_cells[ri]), RH=m["RH"],
                                          S=m["S"], out=m.get("out", "fp32")))
                m["red"].append(ri)
                ri += 1
        self.land_off, self.cnt_off, self.res_off = land_off, cnt_off, res_off
        self.ring_pages = ring_pages
        self._units()

    # -- W cores and their units in bank order --
    def _units(self):
        self.cores = {}     # s -> dict(bank, member, cell, noc, units=[...])
        for s in range(self.S_max):
            b, mem = slice_core(s)
            wp = self.wpairs[b]
            cell = tuple(wp["reader"] if mem == 0 else wp["partner"])
            noc = wp["reader_noc"] if mem == 0 else wp["partner_noc"]
            self.cores[s] = dict(s=s, bank=wp["bank"], bank_index=b, member=mem, cell=cell, noc=int(noc),
                                 vc=int(wp.get("reader_vc", 0)), units=[])
        self.banks = {}     # bank index -> [unit refs in bank order]
        for mi, m in enumerate(self.mats):
            for s, (k0, nk) in enumerate(m["slices"]):
                u = dict(mat=mi, s=s, k0=k0, nk=nk, J=m["J"], bct=m["bct"], fl=m["fl"],
                         tiles=unit_tile_order(m["fl"], k0, nk, m["J"], m["bct"]))
                self.cores[s]["units"].append(u)
                self.banks.setdefault(slice_core(s)[0], []).append(u)
        for b, units in self.banks.items():
            off = 0
            members = {slice_core(u["s"])[1] for u in units}
            for p, u in enumerate(units):
                mem = slice_core(u["s"])[1]
                u["soff_tiles"] = off
                off += len(u["tiles"])
                u["tok_target"] = sum(1 for q in units[:p] if slice_core(q["s"])[1] != mem)
                u["tok_pass"] = int(len(members) == 2)
            for c in self.cores.values():
                if c["bank_index"] == b:
                    c["stream_tiles"] = off
        for c in self.cores.values():
            c["pads"] = ring_pads(c["units"], self.ring_pages)
            assert sum(u["J"] for u in c["units"]) <= 92, "part_out holds 92 partial pages"
            assert sum((16 * u["nk"] if u["fl"] == "rs8" else u["nk"])
                       for u in c["units"] if u["fl"] != "std") <= 256, "act2 holds 256 split pages"
            assert len(c["units"]) <= CSUM_MAX_UNITS

    def partner_of(self, s):
        b, mem = slice_core(s)
        o = 2 * b + (1 - mem)
        return o if o in self.cores else None

    # -- stream image: per bank the tile arrays in bank order --
    def stream_tiles(self, weights):
        """weights[mi] = dict(w=[Kt*32, J*32]) or dict(fh=..., fl=...) as float32 bf16-exact values.
        Returns ({bank index: [32x32 float32 tiles]}, Lmax)."""
        out = {}
        for b, units in self.banks.items():
            tl = []
            for u in units:
                wm = weights[u["mat"]]
                for which, k, j in u["tiles"]:
                    tl.append(np.ascontiguousarray(wm[which][k * 32:(k + 1) * 32, j * 32:(j + 1) * 32], np.float32))
            out[b] = tl
        return out, max(len(v) for v in out.values())

    # -- control records --
    def w_records(self, s, xy_of):
        c = self.cores[s]
        recs = [rec(OP["RECONFIG"], k=0), rec(OP["ACT"], n=self.n_act, dm={W_EPOCH: 1, W_EPOCH_WORD: 0})]
        for u in c["units"]:
            m = self.mats[u["mat"]]
            rxy = [xy_of(self.reducers[ri]["cell"]) for ri in m["red"]]
            words = {W_EPOCH: 1, W_EPOCH_WORD: 0, W_LAND: self.land_off, W_SLICE: u["s"],
                     W_GEOM: m["RH"] | (m["JR"] << 8) | (m["nred"] << 16), W_RCNT: self.cnt_off,
                     W_SOFF: u["soff_tiles"] * self.page,
                     W_TOK: u["tok_target"] | (TOK_PASS if u["tok_pass"] else 0)}
            for i in range(0, len(rxy), 2):
                lo = rxy[i][0] | (rxy[i][1] << 8)
                hi = (rxy[i + 1][0] | (rxy[i + 1][1] << 8)) if i + 1 < len(rxy) else 0
                words[W_RXY + i // 2] = lo | (hi << 16)
            recs.append(rec(FL_OP[u["fl"]], n=u["J"], k=u["nk"], a=m["act0"] + u["k0"], b=u["bct"], dm=words))
        recs.append(rec(OP["ACT_END"], n=self.n_act))
        return recs

    def red_records(self, ri):
        r = self.reducers[ri]
        rows = r["j1"] - r["j0"]
        res_bytes = r["RH"] * (128 if r["out"] == "fp32" else 64)
        return [rec(OP["RECONFIG"], k=0),
                rec(OP["REDUCE"], n=r["S"], a=int(r["out"] == "bf16"),
                    dm={R_TARGET: r["S"] * rows, R_CNT: self.cnt_off, R_RES: self.res_off, R_RES_BYTES: res_bytes,
                        R_DONE: 0})]

    # -- expected end state (termination / protocol words) --
    def expect_w_counters(self, s):
        c = self.cores[s]
        n_rec = 3 + len(c["units"])
        p = self.partner_of(s)
        tok = 0
        if p is not None:
            tok = sum(1 for u in self.cores[p]["units"] if u["tok_pass"])
        return dict(records=n_rec, token=tok, units=len(c["units"]), tiles=sum(len(u["tiles"]) for u in c["units"]),
                    pads=c["pads"])

    def expect_red_counters(self, ri):
        r = self.reducers[ri]
        return dict(records=2, arrivals=r["S"] * (r["j1"] - r["j0"]))


def rec(op, n=0, k=0, a=0, b=0, flags=0, dm=None):
    w = [0] * CR_WORDS
    w[0], w[1], w[2], w[3], w[4], w[5] = op, n, k, a, b, flags
    for i, v in (dm or {}).items():
        w[i] = int(v) & 0xFFFFFFFF
    return w


def pack_list(records, layers=1):
    hdr = struct.pack("<4I", len(records), layers, 0, 0)
    return hdr + b"".join(struct.pack(f"<{CR_WORDS}I", *r) for r in records)


def cbcfg_table(entries, arena_addr):
    """CbCfgTable (576 B): entries {cb: (offset, total_bytes, npages, page_bytes)}; local_mask at word 136"""
    words = [0] * 144
    mask = 0
    for cb, (off, total, npages, page) in entries.items():
        words[4 * cb:4 * cb + 4] = [arena_addr + off, total, npages, page]
        mask |= 1 << cb
    words[136] = mask
    return struct.pack("<144I", *words)


# ---------------------------------------------------------------------------------------------------------------------
# activation split (host mirror of mv_dm.hpp bf16_lo) and checksums (mirror of stream_unit VERIFY)
# ---------------------------------------------------------------------------------------------------------------------
def bf16_lo_bits(v):
    """vectorised x_lo bf16 bits from x bf16 bits (uint16)"""
    v = np.asarray(v, np.uint32)
    e = (v >> 7) & 0xFF
    s = v & 0x8000
    lsb = (v & 1) != 0
    out = np.where(e >= 8, s | ((e - 7) << 7),
                   np.where(e >= 1, s | (np.uint32(1) << np.maximum(e, 1) - 1), s | 1))
    out = np.where(lsb & (e != 0xFF), out, 0)
    return out.astype(np.uint16)


def checksum_words(words):
    """(sum, Fletcher sum) mod 2^32 over u32 words, in order (mv_dm.hpp stream_unit VERIFY)"""
    w = np.asarray(words, np.uint64)
    if not len(w):
        return 0, 0
    s1 = np.cumsum(w, dtype=np.uint64) & np.uint64(0xFFFFFFFF)      # < 2^52 before the mask for <= 2^20 words
    return int(s1[-1]), int(np.sum(s1, dtype=np.uint64) & np.uint64(0xFFFFFFFF))


# ---------------------------------------------------------------------------------------------------------------------
# whemu replay of the device op sequence (every pass on the device-seen operands)
# ---------------------------------------------------------------------------------------------------------------------
def replay_unit(W, fl, x, xlo, wm, k0, nk):
    """slice partial [1, J*32] (fp32) of one unit. x / xlo: [Kt*32] values (device-seen); wm: weight dict."""
    ks = slice(k0 * 32, (k0 + nk) * 32)
    xs = x[None, ks].astype(np.float32)
    if fl == "std":
        return W.matmul_dst(xs, wm["w"][ks], "HiFi3")
    xl = xlo[None, ks].astype(np.float32)
    if fl == "split":
        hi = W.matmul_dst(xs, wm["w"][ks], "HiFi2")
        lo = W.matmul_dst(xl, wm["w"][ks], "HiFi2")
        return W.sfpu.add(hi, lo)
    if fl == "rs8":
        xh = W.u2f(W.f2u(xs) & np.uint32(0xFFFE0000))
        acc = np.zeros((1, wm["w"].shape[1]), np.float32)
        for k in range(nk):
            Wkj = wm["w"][(k0 + k) * 32:(k0 + k + 1) * 32]
            xkh = xh[0, k * 32:(k + 1) * 32]
            xkl = xl[0, k * 32:(k + 1) * 32]
            for r in range(8):
                rh = np.zeros((1, 32), np.float32); rh[0, r::8] = xkh[r::8]
                rl = np.zeros((1, 32), np.float32); rl[0, r::8] = xkl[r::8]
                acc = (acc + W.matmul_dst(rh, Wkj, "HiFi2", "fp32")).astype(np.float32)
                acc = (acc + W.matmul_dst(rl, Wkj, "HiFi2", "fp32")).astype(np.float32)
        return acc
    hh = W.matmul_dst(xs, wm["fh"][ks], "HiFi2")
    lh = W.matmul_dst(xl, wm["fh"][ks], "HiFi2")
    hl = W.matmul_dst(xs, wm["fl"][ks], "HiFi2")
    ll = W.matmul_dst(xl, wm["fl"][ks], "HiFi2")
    return W.sfpu.add(W.sfpu.add(hh, lh), W.sfpu.add(hl, ll))


def replay_reduce(W, partials):
    """fixed-order SFPU sum of [S, ...] fp32 partials (slice order)"""
    y = np.asarray(partials[0], np.float32)
    for p in partials[1:]:
        y = W.sfpu.add(y, np.asarray(p, np.float32))
    return y


def k_bucket(K):
    """c01b K bucket of a per-core Dst accumulation length K (elements)"""
    if K <= 128:
        return "k32-128"
    if K <= 1024:
        return "k129-1024"
    if K <= 5120:
        return "k1025-5120"
    return "k5121-20480"


def trust_keys(fl, wfmt, nk, gen, wgen="fp8img"):
    """c01b fine class keys of every FPU pass of a unit (tile_h 1 = the [1x32] in0 tiles, fp32 Dst, fp32 out) + the
    SFPU adds. The K bucket is the unit's per-core Dst accumulation length nk * 32. 'wide' = activations spanning many
    binades (the wide / massive / edge generators). STD with a bf16 stream of a non-FP8-image weight (the t054 bfp
    controls use bf16-origin values) keys as bf16."""
    b = k_bucket(nk * 32)
    wide = "/wide" if gen in ("wide", "massive", "edge") else ""
    if fl == "std":
        w = {"bf16": "fp8img" if wgen == "fp8img" else "bf16", "bfp8": "bfp8", "bfp4": "bfp4"}[wfmt]
        return [f"mm/std/HiFi3/{w}/h1/{b}/fp32dst/fp32out{wide if w in ('fp8img', 'bf16') else ''}"]
    return [f"mm/std/HiFi2/bf16/h1/{b}/fp32dst/fp32out{wide}", f"mm/split/HiFi2/bf16/h1/{b}/fp32dst/fp32out{wide}",
            "sfpu/add"]


def out_keys(out):
    """classes of the reducer: the fixed-order SFPU fp32 adds, and for a bf16 output the packer FP32->BF16 (ties away,
    T062), evidenced in c01b by the fp32dst/bf16out matmul classes (same packer path)"""
    return ["sfpu/add"] + (["mm/std/HiFi3/bf16/h1/k32-128/fp32dst/bf16out"] if out == "bf16" else [])


def contract_json():
    return {
        "_doc": "k02_matvec_sim contract: K-split, W-core units, bank resident-stream order, dense-row partial landing, "
                "gang reduce, activation split, control records. Producer k02_matvec_sim (mk/engine/matvec_plan.py, "
                "mk/kernels/matvec); consumers c04b_packer (stream image order), k03_matvec_cards, e01 (DMK W/A roles).",
        "ksplit": "slice s of S covers K tiles [k0, k0+nk), nk = Kt//S + (s < Kt%S), contiguous; slice s -> bank s//2 "
                  "(c04 w_pairs order), member s%2 (0 reader, 1 partner)",
        "bank_stream": "per bank one contiguous tile span in bank order: per matvec (phase order) the reader's unit, "
                       "then the partner's unit; ring token serializes the bank's units in that order",
        "unit_tiles": {"std_split": "for j0 in range(0, J, bct): for k in slice: W[k][j0 .. j0+min(bct, J-j0))",
                       "mhc": "for j: for k in slice: Fh[k][j], Fl[k][j]  (Fh = bf16_rne(fn), Fl = bf16_rne(fn - Fh))"},
        "units": {"std": "HiFi3, x bf16 [1x32] (act_in), W bf16 FP8 image; bct <= 4",
                  "split": "HiFi2, Dst hi = x.W (SrcB reads x's top 1+6 bits) + Dst lo = x_lo.W, SFPU add; bct <= 2",
                  "mhc": "HiFi2, (x.Fh + x_lo.Fh) + (x.Fl + x_lo.Fl), SFPU adds in that order; bct = 1"},
        "x_lo": "x - x_hi, x_hi = x with the bf16 mantissa LSB cleared; built by the W BRISC into act2 per unit",
        "landing": {"tile": "dense fp32 [RH x 32], RH = 8 in the engine (16 / 32 tested in k02)",
                    "index": "tile s = K-slice s; row (j - j0) = slice s's [1x32] partial of n-tile j",
                    "row_bytes": "left = (2*(r//16))*fr*64 + (r%16)*64, right = left + fr*64, fr = min(RH, 16)",
                    "arrival": "one free-running u32 per reducer (counters[40]); each W adds the rows it sent "
                               "after a write barrier",
                    "bytes": "S * RH * 128 (24 slices, RH 8: 24,576 B within c04 red_land 36,864 B)"},
        "reduce": "y = T0; y += T1 ... T(S-1), SFPU fp32 (add_binary_tile), slice order; one [RH x 32] result tile",
        "cb_ids": {"W": {"act_in": 0, "act2_xlo": 2, "res_ring": 3, "part_out": 11, "ctrl": 14},
                   "RED": {"ctrl": 14, "land": 20, "out": 21}},
        "noc": "W reader NCRISC on NOC0; a partner whose c04 w_pairs partner_noc is 1 runs NCRISC on NOC1 and BRISC "
               "on NOC0 (k03 measures it)",
        "records": {"op": OP, "w_words": dict(W_EPOCH=W_EPOCH, W_EPOCH_WORD=W_EPOCH_WORD, W_LAND=W_LAND,
                                              W_SLICE=W_SLICE, W_GEOM=W_GEOM, W_RCNT=W_RCNT, W_RXY=W_RXY,
                                              W_SOFF=W_SOFF, W_TOK=W_TOK),
                    "red_words": dict(R_TARGET=R_TARGET, R_CNT=R_CNT, R_RES=R_RES, R_RES_BYTES=R_RES_BYTES,
                                      R_DONE=R_DONE)},
        "mhc_fn_stream": "bf16 Fh/Fl tile pairs through res_ring (CB 3): the c04 fp32 res32 CB 5 is not used",
        "ring": "consumption chunk = one K step of one n-tile group (ct = min(bct, J - j0) pages STD/SPLIT, 2 pages "
                "MHC), L1-contiguous: a chunk that would straddle the ring end is preceded by pad pages up to the end "
                "(producer pushes them without data, the TRISC UNPACK pops them); L1 only, the DRAM stream has no pads",
        "counters": "zeroed by the host before a launch; targets (ring token, reducer arrivals, act epoch) are "
                    "per-launch absolute values -- a persistent loop (e01) adds a per-iteration base and needs a "
                    "reducer -> W landing-free credit before re-using red_land",
        "noc_partner": "c04 w_pairs partner_noc = 1: that partner streams on NOC1 (NCRISC) and ships partials on NOC0 "
                       "(BRISC); readers stream on NOC0 and ship on NOC1 (k03 measures both)",
    }
