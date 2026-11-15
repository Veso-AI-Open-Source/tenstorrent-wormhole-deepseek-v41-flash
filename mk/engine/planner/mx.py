"""MX expert slot page order and the page-to-consumer map (DESIGN 3.1, 4.4, review HW-m4 / F22).

A slot is 540 pages x 4352 B per chip (8 MX tiles of [out,in] FP4 + their E8M0 row scales); page p lives in DRAM bank
p % 12 at bank-local position p // 12 (0..44) because the slot pool is one bank-interleaved buffer of 4352 B pages
(540 = 45 x 12). The ORDER of tiles inside a slot is free (c03 packs it), so this module chooses it such that

  * w1/w3 (9 n-tile pairs x K = 160 k-tiles = 40 pages per pair): pair j's pages lie in the 4 banks of ONE w13 band
    (bands = groups of 4 banks by the NOC0 row of their endpoint: y 1-3, y 5-7, y 8-11), 10 pages per bank, one
    40-tile decode unit (5 pages) per (matrix, bank); 3 pairs per band -> 30 pages per bank;
  * w2 (160 n-tiles x K = 9 k-tiles): each half of the chip (6 banks, endpoint y <= 5 / y >= 7) holds 80 n-tiles as
    80 full pages (k 0..7 of one n-tile) + 10 remainder pages (k = 8 of 8 n-tiles) -> 15 pages per bank;
  * every bank holds exactly 30 w13 + 15 w2 pages of every slot, so per-phase DRAM load is equal on all 12 banks.

Consumers (54 = 24 W + 20 A + 9 spare + Q, DESIGN D18 / 4.4) get one w13 pair job each (6 picks x 9 pairs) in the
band nearest to them and <= 3 w2 n-tiles in the half nearest to them (Hungarian assignment on NoC hops per chip).
The map is slot-independent: a work order only changes the slot base address.
"""
from . import hw, place

N13, K13, N2, K2 = 9, 160, 160, 9          # per-chip tiles: w1/w3 [288 x 5120], w2 [5120 x 288]
UNIT_TILES, UNIT_PAGES = 40, 5
POS_PER_BANK = hw.MX_PAGES_PER_SLOT // hw.DRAM_BANKS      # 45
W13_POS = 30
W2_FULL = [14, 14, 13, 13, 13, 13]                         # full w2 pages per bank of a half (sum 80)
TILES_PER_EXPERT = 2 * N13 * K13 + N2 * K2                 # 4320


def bank_groups(dram_xy):
    order = sorted(range(hw.DRAM_BANKS), key=lambda b: (dram_xy[b][1], dram_xy[b][0]))
    return [order[0:4], order[4:8], order[8:12]], [order[0:6], order[6:12]]


class PageOrder:
    def __init__(self, dram_xy):
        self.bands, self.halves = bank_groups(dram_xy)
        self.band_of_bank = {b: i for i, bb in enumerate(self.bands) for b in bb}
        self.half_of_bank = {b: i for i, hh in enumerate(self.halves) for b in hh}
        self.tile2pt, self.page_tiles = {}, [[None] * hw.MX_TILES_PER_PAGE for _ in range(hw.MX_PAGES_PER_SLOT)]
        for mat in (0, 1):
            for j in range(N13):
                for k in range(K13):
                    self._put((mat, j, k), *self._w13(mat, j, k))
        for n in range(N2):
            for k in range(K2):
                self._put((2, n, k), *self._w2(n, k))

    def _w13(self, mat, j, k):
        band, jj = divmod(j, 3)
        u, r = divmod(k, UNIT_TILES)
        m, t = divmod(r, hw.MX_TILES_PER_PAGE)
        bank = self.bands[band][u]
        pos = 10 * jj + UNIT_PAGES * mat + m
        return bank, pos, t

    def w2_layout(self, half):
        """(bank, first full pos, n full, first remainder pos, n remainder) per bank of the half, bank-major."""
        out, f0, r0 = [], 0, 0
        for i, b in enumerate(self.halves[half]):
            f = W2_FULL[i]
            out.append({"bank": b, "full_lo": f0, "n_full": f, "rem_lo": r0, "n_rem": POS_PER_BANK - W13_POS - f})
            f0 += f
            r0 += POS_PER_BANK - W13_POS - f
        return out

    def _w2(self, n, k):
        half, l = divmod(n, N2 // 2)
        lay = self.w2_layout(half)
        if k < 8:
            for e in lay:
                if e["full_lo"] <= l < e["full_lo"] + e["n_full"]:
                    return e["bank"], W13_POS + (l - e["full_lo"]), k
        ri, t = divmod(l, 8)
        for e in lay:
            if e["rem_lo"] <= ri < e["rem_lo"] + e["n_rem"]:
                return e["bank"], W13_POS + e["n_full"] + (ri - e["rem_lo"]), t
        raise AssertionError((n, k))

    def _put(self, tile, bank, pos, t):
        p = hw.DRAM_BANKS * pos + bank
        self.tile2pt[tile] = (p, t)
        self.page_tiles[p][t] = tile

    def page_of(self, mat, n, k):
        return self.tile2pt[(mat, n, k)]

    def tiles_of(self, p):
        return self.page_tiles[p]

    def table(self):
        """Compact table for c03: per page index, 8 tiles as [mat, n, k]."""
        return [[list(t) for t in self.page_tiles[p]] for p in range(hw.MX_PAGES_PER_SLOT)]


def check_order(po):
    errs = []
    if len(po.tile2pt) != TILES_PER_EXPERT:
        errs.append(f"page order maps {len(po.tile2pt)} tiles, want {TILES_PER_EXPERT}")
    seen = set()
    for t, pt in po.tile2pt.items():
        if pt in seen:
            errs.append(f"page slot {pt} assigned twice")
        seen.add(pt)
    for p, ts in enumerate(po.page_tiles):
        if any(t is None for t in ts):
            errs.append(f"page {p} has empty tile slots")
            continue
        mats = {t[0] for t in ts}
        if len(mats) != 1:
            errs.append(f"page {p} mixes matrices")
        mat = ts[0][0]
        if mat in (0, 1):
            ok = len({t[1] for t in ts}) == 1 and [t[2] for t in ts] == list(range(ts[0][2], ts[0][2] + 8))
        else:
            ks = {t[2] for t in ts}
            ok = (len({t[1] for t in ts}) == 1 and [t[2] for t in ts] == list(range(8))) or \
                 (ks == {8} and len({t[1] // (N2 // 2) for t in ts}) == 1)
        if not ok:
            errs.append(f"page {p} is not a w13 8-k run, a w2 full page or a w2 remainder page")
    per_bank = [0] * hw.DRAM_BANKS
    for p in range(hw.MX_PAGES_PER_SLOT):
        per_bank[p % hw.DRAM_BANKS] += 1
    if set(per_bank) != {POS_PER_BANK}:
        errs.append(f"pages per bank {per_bank}")
    for (mat, n, k), (p, t) in po.tile2pt.items():
        b = p % hw.DRAM_BANKS
        if mat in (0, 1) and po.band_of_bank[b] != n // 3:
            errs.append(f"w13 tile {(mat, n, k)} in bank {b} outside band {n // 3}")
        if mat == 2 and po.half_of_bank[b] != n // (N2 // 2):
            errs.append(f"w2 tile {(n, k)} in bank {b} outside half {n // (N2 // 2)}")
    return errs


# ----------------------------------------------------------------------------------------------- consumers
def workers_of(chip_roles):
    return sorted(c for c, rn in chip_roles.items() if place.role_kind(rn) in ("W", "A", "SPARE") or rn == "Q")


def mean_hops(g, banks, cell):
    return sum(g.read_cost(b, cell)[0] for b in banks) / len(banks)


def assign(g, chip_roles, po, n_picks=6):
    """Per-chip consumer map: band/half by Hungarian on NoC hops, then jobs, n-tiles and the read plan."""
    W = workers_of(chip_roles)
    assert len(W) == n_picks * N13, f"{len(W)} MX workers, need {n_picks * N13}"
    per_band, per_half = len(W) // 3, len(W) // 2
    cb = [[round(1000 * mean_hops(g, po.bands[i // per_band], w)) for i in range(3 * per_band)] for w in W]
    sel = place.hungarian(cb)
    band = {w: sel[i] // per_band for i, w in enumerate(W)}
    ch = [[round(1000 * mean_hops(g, po.halves[i // per_half], w)) for i in range(2 * per_half)] for w in W]
    sel = place.hungarian(ch)
    half = {w: sel[i] // per_half for i, w in enumerate(W)}
    out = {w: {"band": band[w], "half": half[w]} for w in W}
    for bi in range(3):
        mem = sorted((w for w in W if band[w] == bi), key=lambda w: (cb[W.index(w)][bi * per_band], w))
        for i, w in enumerate(mem):
            pick, jj = divmod(i, 3)
            out[w]["w13"] = {"pick": pick, "pair": 3 * bi + jj}
    for hi in range(2):
        hb = po.halves[hi]
        mem = sorted((w for w in W if half[w] == hi),
                     key=lambda w: (min(range(6), key=lambda i: (g.read_cost(hb[i], w)[0], i)), ch[W.index(w)][hi * per_half], w))
        nl = N2 // 2
        for i, w in enumerate(mem):
            out[w]["w2"] = [hi * nl + l for l in range(3 * i, min(3 * i + 3, nl))]
            out[w]["w2_home_bank"] = hb[min(range(6), key=lambda i2: (g.read_cost(hb[i2], w)[0], i2))]
    for w in W:
        out[w]["plan"] = read_plan(po, out[w])
    return out


def read_plan(po, wk):
    """MxPlanEntry list for one worker (same for every pick; the slot base comes with the work order)."""
    ent = []
    j = wk["w13"]["pair"]
    for mat in (0, 1):
        for u in range(K13 // UNIT_TILES):
            p0, t0 = po.page_of(mat, j, u * UNIT_TILES)
            ent.append({"bank": p0 % hw.DRAM_BANKS, "pos": p0 // hw.DRAM_BANKS, "n_pages": UNIT_PAGES, "tile_lo": 0,
                        "tile_cnt": 8, "unit": 4 * mat + u, "mat": mat, "flags": ["FULL_PAGE", "W13"]})
    rem = []
    for n in wk.get("w2", []):
        p0, _ = po.page_of(2, n, 0)
        ent.append({"bank": p0 % hw.DRAM_BANKS, "pos": p0 // hw.DRAM_BANKS, "n_pages": 1, "tile_lo": 0, "tile_cnt": 8,
                    "unit": 8, "mat": 2, "flags": ["FULL_PAGE", "W2"]})
        rem.append(po.page_of(2, n, 8))
    rem.sort()
    i = 0
    while i < len(rem):                      # merge consecutive remainder tiles of one page into one partial read
        p, t = rem[i]
        c = 1
        while i + c < len(rem) and rem[i + c] == (p, t + c):
            c += 1
        ent.append({"bank": p % hw.DRAM_BANKS, "pos": p // hw.DRAM_BANKS, "n_pages": 1, "tile_lo": t, "tile_cnt": c,
                    "unit": 8, "mat": 2, "flags": ["PARTIAL", "W2"]})
        i += c
    ent[-1]["flags"] = ent[-1]["flags"] + ["LAST"]
    return ent


def entry_tiles(po, e):
    out = []
    for q in range(e["n_pages"]):
        p = hw.DRAM_BANKS * (e["pos"] + q) + e["bank"]
        ts = po.tiles_of(p)
        out += ts[e["tile_lo"]:e["tile_lo"] + e["tile_cnt"]] if e["n_pages"] == 1 else ts
    return out


def entry_bytes(e):
    if "PARTIAL" in e["flags"]:
        return e["tile_cnt"] * (hw.MX_TILE_NIBBLE_BYTES + hw.MX_TILE_SCALE_BYTES)
    return e["n_pages"] * hw.MX_PAGE_BYTES


def check_assign(g, chip_roles, po, wmap, n_picks=6, max_entries=16):
    """Coverage, locality, balance of one chip's consumer map. Returns (errors, stats)."""
    errs = []
    W = workers_of(chip_roles)
    if sorted(wmap) != W:
        errs.append("worker set != W + A + SPARE + Q")
    jobs = {}
    owner2 = {}
    for w, wk in wmap.items():
        key = (wk["w13"]["pick"], wk["w13"]["pair"])
        if key in jobs:
            errs.append(f"w13 job {key} given to {jobs[key]} and {w}")
        jobs[key] = w
        if len(wk["w2"]) > 3:
            errs.append(f"{w}: {len(wk['w2'])} w2 n-tiles > 3")
        for n in wk["w2"]:
            if n in owner2:
                errs.append(f"w2 n-tile {n} owned twice")
            owner2[n] = w
        if len(wk["plan"]) > max_entries:
            errs.append(f"{w}: {len(wk['plan'])} plan entries > {max_entries}")
    if set(jobs) != {(k, j) for k in range(n_picks) for j in range(N13)}:
        errs.append("w13 jobs do not cover 6 picks x 9 pairs")
    if set(owner2) != set(range(N2)):
        errs.append("w2 n-tiles not all owned")
    # tile coverage of the actual reads, per pick: every tile exactly once
    stats = {"bytes": 0, "band_local": 0, "half_local": 0, "home_bank": 0, "hops_bytes": 0.0,
             "bank_w13_pages": [0] * hw.DRAM_BANKS, "bank_w2_bytes": [0] * hw.DRAM_BANKS, "tiles_max": 0}
    for pick in range(n_picks):
        cnt = {}
        for w, wk in wmap.items():
            for e in wk["plan"]:
                is13 = "W13" in e["flags"]
                if is13 and wk["w13"]["pick"] != pick:
                    continue
                for t in entry_tiles(po, e):
                    cnt[t] = cnt.get(t, 0) + 1
                    if is13 and (t[0] not in (0, 1) or t[1] != wk["w13"]["pair"]):
                        errs.append(f"{w}: w13 read {t} is not its pair")
                    if not is13 and t[1] not in wk["w2"]:
                        errs.append(f"{w}: w2 read {t} is not an owned n-tile")
                b = e["bank"]
                nb = entry_bytes(e)
                stats["bytes"] += nb
                stats["hops_bytes"] += nb * g.read_cost(b, w)[0]
                if is13:
                    stats["bank_w13_pages"][b] += e["n_pages"]
                    stats["band_local"] += nb * (po.band_of_bank[b] == wk["band"])
                else:
                    stats["bank_w2_bytes"][b] += nb
                    stats["half_local"] += nb * (po.half_of_bank[b] == wk["half"])
                    stats["home_bank"] += nb * (b == wk["w2_home_bank"])
        bad = [t for t, c in cnt.items() if c != 1]
        if bad or len(cnt) != TILES_PER_EXPERT:
            errs.append(f"pick {pick}: {len(cnt)} tiles read, {len(bad)} read != once")
            break
    for w, wk in wmap.items():
        tiles = 2 * K13 + K2 * len(wk["w2"]) * n_picks
        stats["tiles_max"] = max(stats["tiles_max"], tiles)
        if po.band_of_bank[wk["plan"][0]["bank"]] != wk["band"]:
            errs.append(f"{w}: w13 band mismatch")
    if len(set(stats["bank_w13_pages"])) != 1:
        errs.append(f"w13 phase pages per bank unequal {stats['bank_w13_pages']}")
    if len(set(stats["bank_w2_bytes"])) != 1:
        errs.append(f"w2 phase bytes per bank unequal {stats['bank_w2_bytes']}")
    b13 = sum(entry_bytes(e) for wk in wmap.values() for e in wk["plan"] if "W13" in e["flags"])
    b2 = (stats["bytes"] - b13)
    if stats["band_local"] != b13:
        errs.append("w13 bytes read outside the worker's band")
    if stats["half_local"] != b2:
        errs.append("w2 bytes read outside the worker's half")
    out = {"w13_band_local_frac": round(stats["band_local"] / max(1, b13), 4),
           "w2_half_local_frac": round(stats["half_local"] / max(1, b2), 4),
           "w2_home_bank_frac": round(stats["home_bank"] / max(1, b2), 4),
           "mean_read_hops": round(stats["hops_bytes"] / max(1, stats["bytes"]), 3),
           "bytes_per_layer": stats["bytes"], "tiles_max_per_worker": stats["tiles_max"],
           "w13_pages_per_bank_layer": stats["bank_w13_pages"][0], "w2_bytes_per_bank_layer": stats["bank_w2_bytes"][0]}
    return errs, out


def naive_hops(g, chip_roles, n_picks=6):
    """Baseline: DESIGN 3.1 striping without a placement rule (pair j = 40 consecutive pages from page 40 j, w2 pages
    360.. in (n, k) order; pair (k, j) -> worker (9k + j) % 54, w2 n-tile n -> worker n % 53)."""
    W = workers_of(chip_roles)
    tot, hb = 0, 0.0
    for k in range(n_picks):
        for j in range(N13):
            w = W[(N13 * k + j) % len(W)]
            for p in range(40 * j, 40 * j + 40):
                tot += hw.MX_PAGE_BYTES
                hb += hw.MX_PAGE_BYTES * g.read_cost(p % hw.DRAM_BANKS, w)[0]
        for n in range(N2):
            w = W[n % (len(W) - 1)]
            for kk in range(K2):
                idx = n * K2 + kk
                p = 360 + idx // 8
                nb = hw.MX_TILE_NIBBLE_BYTES + hw.MX_TILE_SCALE_BYTES
                tot += nb
                hb += nb * g.read_cost(p % hw.DRAM_BANKS, w)[0]
    return round(hb / tot, 3)
