"""Grid multicasts of the decode megakernel and their decomposition into legal NoC rectangles (WT B12/B28, C17).

WH multicast rules enforced here:
  * receivers of one noc_async_write_multicast are ONE rectangle of the logical worker grid, given in translated
    coords (18+x, 18+y); on NOC1 the rectangle is given end-first (WT B12);
  * the non-loopback call may have its sender inside the rectangle; then num_dests = cells - 1 (WT B28);
  * the rectangles of one multicast are disjoint (a cell covered twice would get the data and the semaphore twice);
  * a covered cell that is not a destination must be TOLERANT: its role map holds the same named region at the same
    arena offset (a COMMON block cell) or holds nothing over [off, off + len); AUX is excluded by policy
    (DESIGN 4.2: "rectangles exclude AUX or cover it only at L1 addresses AUX never uses").
"""
from . import place

GRID = set(place.CELLS)


def greedy_rects(must, allowed):
    """Disjoint rectangles covering every cell of `must`, each contained in `allowed`. Greedy: take the first
    uncovered must-cell (row-major), extend right while allowed, then down while the whole span stays allowed."""
    must, allowed = set(must), set(allowed) | set(must)
    covered, rects = set(), []
    for (x, y) in sorted(must, key=lambda c: (c[1], c[0])):
        if (x, y) in covered:
            continue
        x1 = x
        while (x1 + 1, y) in allowed and (x1 + 1, y) not in covered:
            x1 += 1
        y1 = y
        while all((xx, y1 + 1) in allowed and (xx, y1 + 1) not in covered for xx in range(x, x1 + 1)):
            y1 += 1
        rects.append(((x, y), (x1, y1)))
        covered |= rect_cells(((x, y), (x1, y1)))
    return rects


def rect_cells(r):
    (x0, y0), (x1, y1) = r
    return {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}


def n_rects_mk(aux):
    mk = GRID - {aux}
    return len(greedy_rects(mk, mk))


def noc_forms(r, sender):
    (x0, y0), (x1, y1) = r
    s, e = place.virt((x0, y0)), place.virt((x1, y1))
    inside = sender is not None and x0 <= sender[0] <= x1 and y0 <= sender[1] <= y1
    n = (x1 - x0 + 1) * (y1 - y0 + 1)
    return {"logical": [[x0, y0], [x1, y1]], "noc0_start": list(s), "noc0_end": list(e), "noc1_start": list(e),
            "noc1_end": list(s), "cells": n, "sender_inside": int(inside), "num_dests": n - int(inside),
            "loopback": 0}


# ------------------------------------------------------------------------------------------------ the list
def multicast_list(landing, role_names):
    """Every grid multicast of the decode token loop. dest is a role-set name resolved per chip; region is the
    target arena region name (looked up in each covered cell's role map)."""
    R = [f"R{i}" for i in range(5)]
    mc = []
    for i, r in enumerate(R):
        for what, ph in (("x", "P2"), ("x_ffn", "P16"), ("x_final", "head")):
            mc.append({"name": f"bcast_{what}_{r}", "phase": ph, "sender": r, "dest": "ALL_MK", "region": "act_in",
                       "sub_off": 2048 * i, "len": 2048, "why": f"{r} owns dims [{1024*i},{1024*i+1024}) of {what}"})
    mc.append({"name": "bcast_engram_rows", "phase": "P1 (L1, L14)", "sender": "IO", "dest": "ALL_MK",
               "region": "act_in", "sub_off": 0, "len": 12288, "why": "dequantized Engram row [6144] bf16"})
    for h in range(8):
        mc.append({"name": f"bcast_og_A{h}", "phase": "P11", "sender": f"A{h}", "dest": "ALL_MK", "region": "act_in",
                   "sub_off": 1024 * h, "len": 1024, "why": f"combiner A{h}: o of local head {h} [512] bf16 -> wo_a"})
    mc.append({"name": "bcast_q_W*", "phase": "P9", "sender": "W*", "dest": "ALL_MK", "region": "q_bcast",
               "sub_off": 0, "len": 8192, "why": "each W core multicasts its wq_b n-tiles of q [8 x 512] bf16"})
    mc.append({"name": "bcast_qidx", "phase": "P7 (index layers)", "sender": "Q", "dest": "ALL_MK",
               "region": "qidx_bcast", "sub_off": 0, "len": 16512, "why": "Q_idx [32 x 128] hi/lo bf16 + w [32] fp32"})
    mc.append({"name": "bcast_h_*", "phase": "P20", "sender": "MXW*", "dest": "ALL_MK", "region": "h_bcast",
               "sub_off": 0, "len": 4032, "why": "w13 worker (pick k, pair j) multicasts h[32 j:32 j+32] (64 B)"})
    mc.append({"name": "bcast_work_orders", "phase": "P19", "sender": "S", "dest": "ALL_MK", "region": "wo_bcast",
               "sub_off": 0, "len": 128, "why": "6 picks + shared: slot, expert, gen, routing weight"})
    mc.append({"name": "bcast_ready", "phase": "P20", "sender": "S", "dest": "ALL_MK", "region": "ready_bcast",
               "sub_off": 0, "len": 64, "why": "per-pick ready epochs after READY[s] matched (I4)"})
    mc.append({"name": "bcast_phase_epochs", "phase": "all", "sender": "*", "dest": "ALL_MK", "region": "common_ctl",
               "sub_off": 0, "len": 128, "why": "phase completion epochs (free-running u32, single writer each)"})
    for r in R:
        mc.append({"name": f"rstats_{r}", "phase": "P2/P16", "sender": r, "dest": "R_CLUSTER", "region": "r_stats",
                   "sub_off": 0, "len": 128, "why": "RMSNorm 5-partial sum-of-squares exchange"})
    mc.append({"name": "mcoef_M", "phase": "P7/P19", "sender": "M", "dest": "R_CLUSTER", "region": "r_coef",
               "sub_off": 0, "len": 512, "why": "mHC pre/post/comb coefficients -> R hubs"})
    return mc


def resolve(chip_roles, name):
    """role name (or pattern) -> cells on this chip."""
    inv = {}
    for cell, rn in chip_roles.items():
        inv.setdefault(rn, []).append(cell)
    if name == "ALL_MK":
        return {c for c, rn in chip_roles.items() if rn != "AUX"}
    if name == "R_CLUSTER":
        return {c for c, rn in chip_roles.items() if place.role_kind(rn) == "R"}
    if name == "W*":
        return {c for c, rn in chip_roles.items() if place.role_kind(rn) == "W"}
    if name == "MXW*":
        return {c for c, rn in chip_roles.items() if place.role_kind(rn) in ("W", "A", "SPARE") or rn == "Q"}
    if name == "*":
        return {c for c, rn in chip_roles.items() if rn != "AUX"}
    return set(inv.get(name, []))


def decompose(chip_roles, mc, aux_policy="exclude"):
    """Rectangles for one multicast on one chip: cover dest exactly (AUX never), sender-inside allowed."""
    dest = resolve(chip_roles, mc["dest"])
    allowed = set(dest)
    if aux_policy != "exclude":
        allowed |= {c for c, rn in chip_roles.items() if rn == "AUX"}
    return greedy_rects(dest, allowed), dest


def region_at(role_map, name):
    for r in role_map["regions"]:
        if r["name"] == name:
            return r
    return None


def overlaps(role_map, lo, hi):
    return [r for r in role_map["regions"] if r["off"] < hi and lo < r["off"] + r["size"]]


def check_one(chip_roles, role_maps, mc, rects, aux_policy="exclude"):
    """Legality of one multicast's rectangles on one chip. Returns (errors, per-sender NoC forms)."""
    errs = []
    dest = resolve(chip_roles, mc["dest"])
    senders = sorted(resolve(chip_roles, mc["sender"]))
    if not dest:
        return [f"{mc['name']}: empty destination set"], []
    if not senders:
        errs.append(f"{mc['name']}: no sender cell for {mc['sender']}")
    # the target range must sit at ONE arena offset on every destination cell (same address on all cores/chips)
    offs = {}
    for cell in sorted(dest):
        rm = role_maps.get(place.role_kind(chip_roles[cell]))
        reg = region_at(rm, mc["region"]) if rm else None
        if reg is None:
            errs.append(f"{mc['name']}: destination {cell} ({chip_roles[cell]}) has no region {mc['region']}")
            continue
        if mc["sub_off"] + mc["len"] > reg["size"]:
            errs.append(f"{mc['name']}: payload {mc['sub_off']}+{mc['len']} B exceeds {mc['region']} ({reg['size']} B)")
        offs.setdefault(reg["off"], []).append(cell)
    if len(offs) != 1:
        errs.append(f"{mc['name']}: {mc['region']} offset differs across destinations {sorted(offs)}")
        return errs, []
    off = next(iter(offs))
    lo, hi = off + mc["sub_off"], off + mc["sub_off"] + mc["len"]
    cov = []
    for r in rects:
        (x0, y0), (x1, y1) = r
        if not (0 <= x0 <= x1 < place.GRID_X and 0 <= y0 <= y1 < place.GRID_Y):
            errs.append(f"{mc['name']}: rect {r} is not a rectangle inside the 8x8 user grid")
            continue
        cov.append(rect_cells(r))
    allc = set()
    for i, a in enumerate(cov):
        for b in cov[i + 1:]:
            if a & b:
                errs.append(f"{mc['name']}: rectangles overlap at {sorted(a & b)[:3]}")
        allc |= a
    missing = dest - allc
    if missing:
        errs.append(f"{mc['name']}: destination cells not covered {sorted(missing)[:4]}")
    for cell in sorted(allc - dest):
        rn = chip_roles[cell]
        if rn == "AUX" and aux_policy == "exclude":
            errs.append(f"{mc['name']}: rectangle covers AUX {cell} (policy: exclude)")
            continue
        rm = role_maps.get(place.role_kind(rn), {"regions": []})
        reg = region_at(rm, mc["region"])
        same = reg is not None and reg["off"] == off and reg["size"] >= mc["sub_off"] + mc["len"]
        if not same and overlaps(rm, lo, hi):
            errs.append(f"{mc['name']}: covered non-destination {cell} ({rn}) uses [{lo},{hi}) for "
                        f"{[r['name'] for r in overlaps(rm, lo, hi)]}")
    forms = []
    for s in senders:
        inside = [r for r in rects if s in rect_cells(r)]
        if len(inside) > 1:
            errs.append(f"{mc['name']}: sender {s} inside {len(inside)} rectangles")
        forms.append({"sender": list(s), "rects": [noc_forms(r, s) for r in rects]})
        for f in forms[-1]["rects"]:
            if f["num_dests"] != f["cells"] - f["sender_inside"] or f["num_dests"] < 1:
                errs.append(f"{mc['name']}: num_dests {f['num_dests']} inconsistent for sender {s}")
    return errs, forms
