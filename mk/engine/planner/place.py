"""Per-chip core placement for the decode megakernel (DESIGN 4.2), from p05a's measured reader cores.

Geometry facts used here (all checked in code, see check_geometry()):
  * logical worker column x -> physical NOC0 column WPX[x] (WH DRAM columns are physical x = 0 and 5);
  * each chip's 8 user rows are physical rows inferred by inverting tt-metal's own reader placement
    (core_assignment.cpp reassign_dram_interface_cores_for_wormhole) against p05a's 96 measured readers:
    exactly one 8-row set per chip reproduces all 12 readers (T012: harvesting differs per chip);
  * the WH NoC is a torus: NOC0 moves +x then +y, NOC1 -x then -y (tech_reports/Saturating_DRAM_bandwidth.md);
    a DRAM read's data travels bank endpoint -> reader on the NoC the read was issued on;
  * kernels address cores by translated coords (18 + x, 18 + y), identical on all chips (p05a reader_cores_virtual).
"""
import itertools

GRID_X = GRID_Y = 8
WPX = [1, 2, 3, 4, 6, 7, 8, 9]
TENSIX_ROWS = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
NOC_W, NOC_H = 10, 12
VIRT_OFF = 18

CELLS = [(x, y) for y in range(GRID_Y) for x in range(GRID_X)]


def virt(cell):
    return (VIRT_OFF + cell[0], VIRT_OFF + cell[1])


def hops(src, dst, noc):
    """Hop count of a packet from src to dst (physical NOC0 coords) on a WH NoC ring pair."""
    if noc == 0:
        return (dst[0] - src[0]) % NOC_W + (dst[1] - src[1]) % NOC_H
    return (src[0] - dst[0]) % NOC_W + (src[1] - dst[1]) % NOC_H


# ------------------------------------------------------------------------------------- tt-metal reader placement
def tt_metal_readers(dram_xy, worker_phy_y, worker_phy_x=WPX, full_x=NOC_W, full_y=NOC_H):
    """Port of v81 tt_metal/common/core_assignment.cpp for WORMHOLE_B0 (get_optimal_dram_to_physical_worker_assignment
    + reassign_dram_interface_cores_for_wormhole). Returns logical (x, y) per bank, or None entries."""
    non_rows = [y for y in range(full_y) if y not in worker_phy_y]
    non_cols = [x for x in range(full_x) if x not in worker_phy_x]
    maxy, miny = full_y - 1, 0          # the source scans every row for min/max (core_assignment.cpp:205-210)
    workers = []
    for (dx, dy) in dram_xy:
        y = dy + 1 if dy in (0, 6) else dy
        wx = dx + 1
        while wx in non_cols and wx < full_x - 1:
            wx += 1
        while wx in non_cols and wx > 0:
            wx -= 1
        workers.append([wx, y])
    nb = len(dram_xy)
    fx = workers[0][0]
    out = {}
    for g in ([i for i in range(nb) if workers[i][0] == fx], [i for i in range(nb) if workers[i][0] != fx]):
        order = sorted(g, key=lambda i: workers[i][1])
        order = order[-1:] + order[:-1]                 # bottom-most first (std::rotate end-1)
        grp = [list(workers[i]) for i in order]
        gy = [c[1] for c in grp]
        xstep = [3]

        def shift(c, start, end, step):
            rng = range(start, end + (1 if step > 0 else -1), step)
            for pass_ in (0, 1):
                for j in rng:
                    if j in non_rows or (pass_ == 0 and gy.count(j) != 0):
                        continue
                    c[1] = j
                    c[0] += xstep[0]
                    if c[0] >= full_x:
                        c[0] = full_x - 1
                    while c[0] in non_cols and c[0] > 0:
                        c[0] -= 1
                    if xstep[0] > 0:
                        xstep[0] -= 1
                    return

        for c in grp:
            if c[1] in non_rows or gy.count(c[1]) >= 2:
                if c[1] >= nb - 1:
                    shift(c, maxy, miny, -1)
                else:
                    shift(c, miny, maxy, 1)
        for i, c in zip(order, grp):
            out[i] = tuple(c)
    res = []
    for b in range(nb):
        px, py = out[b]
        res.append((worker_phy_x.index(px), worker_phy_y.index(py)) if px in worker_phy_x and py in worker_phy_y
                   else None)
    return res


def infer_rows(dram_xy, readers):
    """All 8-row subsets of the 10 Tensix rows for which tt-metal's placement reproduces `readers` exactly."""
    want = [tuple(r) for r in readers]
    return [list(rows) for rows in itertools.combinations(TENSIX_ROWS, GRID_Y)
            if tt_metal_readers(dram_xy, list(rows)) == want]


class ChipGeom:
    def __init__(self, coord, device_id, rows, readers, dram_xy):
        self.coord, self.device_id, self.rows = coord, device_id, rows
        self.readers = [tuple(r) for r in readers]
        self.dram = [tuple(d) for d in dram_xy]

    def phys(self, cell):
        return (WPX[cell[0]], self.rows[cell[1]])

    def read_cost(self, bank, cell, nocs=(0, 1)):
        """(hops, noc) of the data path bank endpoint -> cell on the better allowed NoC (NOC0 on ties)."""
        p = self.phys(cell)
        h0 = hops(self.dram[bank], p, 0) if 0 in nocs else 10 ** 6
        h1 = hops(self.dram[bank], p, 1) if 1 in nocs else 10 ** 6
        return (h0, 0) if h0 <= h1 else (h1, 1)

    def manhattan(self, a, b):
        pa, pb = self.phys(a), self.phys(b)
        return abs(pa[0] - pb[0]) + abs(pa[1] - pb[1])


# ------------------------------------------------------------------------------------------------ assignment
def hungarian(cost):
    """Min-cost assignment for an n x m integer matrix (n <= m); returns col index per row. O(n^2 m)."""
    n, m = len(cost), len(cost[0])
    assert n <= m
    INF = float("inf")
    u, v, p, way = [0] * (n + 1), [0] * (m + 1), [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [INF] * (m + 1), [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, -1
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    ans = [None] * n
    for j in range(1, m + 1):
        if p[j]:
            ans[p[j] - 1] = j - 1
    return ans


PARTNER_NOCS = (0, 1)     # NoCs a W partner may stream on (sensitivity: (0,) = only the p05a-measured NOC0)


def partner_cost(g, bank, reader, cell, nocs=None):
    h, _ = g.read_cost(bank, cell, nocs or PARTNER_NOCS)
    return 1000 * h + 10 * g.manhattan(reader, cell)


def assign_partners(g, blocked, nocs=None):
    """W partner per bank on one chip: min total data-path hops (bank -> partner, best NoC), then reader distance."""
    nocs = nocs or PARTNER_NOCS
    readers = set(g.readers)
    free = [c for c in CELLS if c not in readers and c not in blocked]
    cost = [[partner_cost(g, b, g.readers[b], c, nocs) for c in free] for b in range(len(g.readers))]
    sel = hungarian(cost)
    out, total = [], 0
    for b, j in enumerate(sel):
        cell = free[j]
        h, noc = g.read_cost(b, cell, nocs)
        rh, rnoc = hops(g.dram[b], g.phys(g.readers[b]), 0), 0          # readers stream on NOC0 (p05a, measured)
        out.append({"bank": b, "reader": g.readers[b], "partner": cell, "reader_noc": rnoc, "reader_hops": rh,
                    "reader_hops_noc1": hops(g.dram[b], g.phys(g.readers[b]), 1), "partner_noc": noc,
                    "partner_hops": h})
        total += cost[b][j]
    return out, total


# ------------------------------------------------------------------------------------- landing cells and AUX
def never_reader_cells(geoms):
    union = {r for g in geoms for r in g.readers}
    return [c for c in CELLS if c not in union], sorted(union)


def total_partner_cost(geoms, blocked):
    return sum(assign_partners(g, blocked)[1] for g in geoms)


def runs_of(cells_ok, length):
    """Vertical and horizontal runs of `length` consecutive cells, all in cells_ok."""
    ok = set(cells_ok)
    runs = []
    for x in range(GRID_X):
        for y0 in range(GRID_Y - length + 1):
            r = [(x, y0 + i) for i in range(length)]
            if all(c in ok for c in r):
                runs.append(r)
    for y in range(GRID_Y):
        for x0 in range(GRID_X - length + 1):
            r = [(x0 + i, y) for i in range(length)]
            if all(c in ok for c in r):
                runs.append(r)
    return runs


def pcie_hops(g, cell, pcie=(0, 3)):
    """NOC0 path IO core -> PCIe tile (D2H socket writes are NOC0, T030)."""
    return hops(g.phys(cell), pcie, 0)


def choose_landing(geoms, aux, n_r=5, singles=("Q", "S", "M", "C", "IO")):
    """R cluster = a straight run of 5 never-reader cells (one multicast rectangle); 5 single landing roles.
    Objective: least damage to the W-partner assignment on all 8 chips (exact Hungarian per chip)."""
    never, _ = never_reader_cells(geoms)
    pool = [c for c in never if c != aux]
    base = total_partner_cost(geoms, {aux})
    marg = {c: total_partner_cost(geoms, {aux, c}) - base for c in pool}
    best = None
    for run in runs_of(pool, n_r):
        rest = sorted((c for c in pool if c not in run), key=lambda c: (marg[c], c[0] in (3, 7), c))
        pick = rest[:len(singles)]
        blocked = {aux, *run, *pick}
        cost = total_partner_cost(geoms, blocked)
        key = (cost, sum(marg[c] for c in run), run)
        if best is None or key < best[0]:
            best = (key, run, pick, cost)
    _, run, pick, cost = best
    # IO nearest the PCIe tile on NOC0 (chip-averaged), then the rest in a fixed order
    pick = sorted(pick, key=lambda c: (sum(pcie_hops(g, c) for g in geoms), c))
    roles = {f"R{i}": run[i] for i in range(n_r)}
    roles["IO"] = pick[0]
    for name, c in zip([s for s in singles if s != "IO"], pick[1:]):
        roles[name] = c
    return roles, {"partner_cost_total": cost, "partner_cost_free": base, "marginal_cost": {str(k): v for k, v in marg.items()}}


def choose_aux(geoms, n_rects_without):
    """AUX: a never-reader cell; fewest multicast rectangles for the 63-core MK set, then least partner damage."""
    never, _ = never_reader_cells(geoms)
    base = total_partner_cost(geoms, set())
    scored = []
    for c in never:
        dmg = total_partner_cost(geoms, {c}) - base
        scored.append((n_rects_without(c), dmg, c))
    scored.sort()
    return scored[0][2], [{"cell": s[2], "rects": s[0], "partner_damage": s[1]} for s in scored[:8]]


# --------------------------------------------------------------------------------------------- per-chip roles
def place_chip(g, landing, aux, n_a=20):
    """Per-chip role map: landing roles + AUX fixed, W = 12 readers (p05a) + 12 partners, A (20), spare (9)."""
    blocked = set(landing.values()) | {aux}
    pairs, _ = assign_partners(g, blocked)
    roles = {cell: name for name, cell in landing.items()}
    roles[aux] = "AUX"
    for p in pairs:
        roles[p["reader"]] = f"W{p['bank']}r"
        roles[p["partner"]] = f"W{p['bank']}p"
    free = [c for c in CELLS if c not in roles]
    assert len(free) == 64 - len(roles)
    # A cores: the n_a free cells nearest (physical Manhattan) to the R cluster; spare = the rest (row-major).
    rc = [landing[f"R{i}"] for i in range(5)]
    free.sort(key=lambda c: (min(g.manhattan(c, r) for r in rc), c[1], c[0]))
    a_cells, spare = free[:n_a], sorted(free[n_a:], key=lambda c: (c[1], c[0]))
    a_cells.sort(key=lambda c: (c[1], c[0]))
    for i, c in enumerate(a_cells):
        roles[c] = f"A{i}"
    for i, c in enumerate(spare):
        roles[c] = f"SP{i}"
    return roles, pairs


def role_kind(name):
    for k in ("R", "W", "A", "SP"):
        if name.startswith(k) and name[len(k):len(k) + 1].isdigit():
            return {"R": "R", "W": "W", "A": "A", "SP": "SPARE"}[k]
    return name     # Q, S, M, C, IO, AUX
