"""Negative controls for the c04 planner: every check must catch a deliberately broken plan (the checks are only as
good as their power to fail). Each control mutates a deep copy of a clean context and names the category that must
report it; the clean context must report nothing."""
import copy

from . import core, formats, hw, l1, mcast, place


def _chip(c, i):
    return c["chips"][i]


def _reg(c, kind, name):
    for r in c["l1"]["maps"][kind]["regions"]:
        if r["name"] == name:
            return r
    raise KeyError(name)


def _rebuild_l1(c, **kw):
    p = l1.Plan(**dict(c["plan"].as_dict(), **kw))
    c["plan"], c["l1"] = p, l1.build(p, c["consts"])


def ctl_landing_on_reader(c):
    union = sorted({r for g in c["geoms"] for r in g.readers})
    c["landing"]["Q"] = union[0]


def ctl_aux_on_reader(c):
    c["aux"] = c["geoms"][0].readers[1]


def ctl_partner_on_landing(c):
    _chip(c, 3)["pairs"][0]["partner"] = c["landing"]["S"]


def ctl_l1_overlap(c):
    _reg(c, "W", "router")["off"] = _reg(c, "W", "res_ring")["off"] + 64


def ctl_common_drift(c):
    _reg(c, "S", "act_in")["off"] = c["l1"]["maps"]["S"]["extent"]       # no overlap: only the COMMON rule fires


def ctl_footprint_omits_ready(c):
    ready = [a for a in c["l1"]["lockstep"] if a["name"] == "READY"][0]
    c["l1"]["footprint"]["W"]["used_bytes"] -= ready["size"]


def ctl_margin_too_small(c):
    _rebuild_l1(c, res_ring_kib=768)


def ctl_extra_lockstep(c):
    _rebuild_l1(c, extra_lockstep=130 * 1024)


def ctl_cb_33_ids(c):
    regs = c["l1"]["maps"]["W"]["regions"]
    base = max(r["off"] + r["size"] for r in regs)
    for i in range(33):
        regs.append(dict(l1.tile_cb(f"extra{i}", 15 + i, "Float16_b", 1), off=base + 2048 * i))


def ctl_cb_bad_page(c):
    r = _reg(c, "A", "kv_tiles")
    r["page"], r["size"] = 1000, 1000 * 32


def ctl_mcast_overlap(c):
    m = _chip(c, 0)["mcast"]["bcast_x_R0"]
    m.append(m[0])


def ctl_mcast_covers_aux(c):
    _chip(c, 0)["mcast"]["bcast_x_R0"] = [((0, 0), (7, 7))]


def ctl_mcast_missing_dest(c):
    _chip(c, 5)["mcast"]["bcast_work_orders"] = _chip(c, 5)["mcast"]["bcast_work_orders"][:1]


def ctl_mcast_nontolerant(c):
    (x0, y0), (x1, y1) = _chip(c, 0)["mcast"]["rstats_R0"][0]
    _chip(c, 0)["mcast"]["rstats_R0"] = [((x0, max(0, y0 - 1)), (x1, y1))] if y0 > 0 else [((x0, y0), (x1, y1 + 1))]


def ctl_mcast_outside(c):
    _chip(c, 1)["mcast"]["bcast_ready"] = [((0, 1), (8, 7))]


def ctl_mx_dup_slot(c):
    po = c["po"]
    a, b = (0, 0, 0), (0, 0, 1)
    po.tile2pt[b] = po.tile2pt[a]


def ctl_mx_band(c):
    po = c["po"]
    b0 = po.bands[0][0]
    b1 = po.bands[1][0]
    p, q = 12 * 0 + b0, 12 * 0 + b1                # position 0 of a band-0 bank and of a band-1 bank (both w13)
    po.page_tiles[p], po.page_tiles[q] = po.page_tiles[q], po.page_tiles[p]
    for pg in (p, q):
        for s_, t in enumerate(po.page_tiles[pg]):
            po.tile2pt[t] = (pg, s_)


def ctl_mx_double_job(c):
    wm = _chip(c, 2)["mx"]
    ws = sorted(wm)
    wm[ws[1]]["w13"] = dict(wm[ws[0]]["w13"])


def ctl_mx_w2_twice(c):
    wm = _chip(c, 4)["mx"]
    ws = sorted(wm)
    wm[ws[3]]["w2"] = wm[ws[3]]["w2"][:2] + [wm[ws[4]]["w2"][0]]


def ctl_d2h_two_senders(c):
    c["d2h"]["senders"].append({"chip": 1, "cell": list(c["landing"]["S"]), "role": "S"})


def ctl_d2h_noc1(c):
    c["d2h"]["noc"] = 1


def ctl_rec_one_slot(c):
    _rebuild_l1(c, rec_slots=1)


def ctl_rows_ambiguous(c):
    c["rows_sol"][0] = c["rows_sol"][0] * 2


def ctl_lockstep_overlap(c):
    c["l1"]["lockstep"][1]["addr"] += 64


def ctl_static_cb_into_lockstep(c):
    c["l1"]["static_cb_bytes"] = c["l1"]["plan_base"] - c["l1"]["unreserved_base"] + 32


CONTROLS = [
    ("landing_on_reader", ctl_landing_on_reader, "placement", "is a bank reader"),
    ("aux_on_reader", ctl_aux_on_reader, "placement", "AUX"),
    ("partner_on_landing", ctl_partner_on_landing, "placement", "partner of bank"),
    ("l1_region_overlap", ctl_l1_overlap, "l1", "overlaps"),
    ("common_offset_drift", ctl_common_drift, "l1", "COMMON region act_in differs"),
    ("footprint_omits_READY", ctl_footprint_omits_ready, "l1", "every lockstep buffer"),
    ("margin_below_32KiB", ctl_margin_too_small, "l1", "< 32 KiB"),
    ("extra_lockstep_130KiB", ctl_extra_lockstep, "l1", "< 32 KiB"),
    ("lockstep_overlap", ctl_lockstep_overlap, "l1", "overlaps ARENA"),
    ("static_cb_into_lockstep", ctl_static_cb_into_lockstep, "l1", "static CBs reach the lockstep region"),
    ("cb_33_ids", ctl_cb_33_ids, "cb", "CB id"),
    ("cb_bad_page", ctl_cb_bad_page, "cb", "tile size"),
    ("mcast_overlap", ctl_mcast_overlap, "mcast", "rectangles overlap"),
    ("mcast_covers_aux", ctl_mcast_covers_aux, "mcast", "covers AUX"),
    ("mcast_missing_dest", ctl_mcast_missing_dest, "mcast", "not covered"),
    ("mcast_nontolerant_cover", ctl_mcast_nontolerant, "mcast", "covered non-destination"),
    ("mcast_outside_grid", ctl_mcast_outside, "mcast", "inside the 8x8"),
    ("mx_duplicate_page_slot", ctl_mx_dup_slot, "mx", "assigned twice"),
    ("mx_w13_page_outside_band", ctl_mx_band, "mx", "outside band"),
    ("mx_double_w13_job", ctl_mx_double_job, "mx", "w13 job"),
    ("mx_w2_ntile_twice", ctl_mx_w2_twice, "mx", "owned twice"),
    ("d2h_two_senders", ctl_d2h_two_senders, "d2h", "senders"),
    ("d2h_noc1", ctl_d2h_noc1, "d2h", "NOC0"),
    ("record_ring_one_slot", ctl_rec_one_slot, "d2h", ">= 2 slots"),
    ("rows_ambiguous", ctl_rows_ambiguous, "geometry", "row sets"),
]


def format_controls():
    """Formats are module constants: test check() on modified copies."""
    out = []
    f = copy.deepcopy(formats.FORMATS)
    f["Request"] = (132, f["Request"][1] + [("extra", "u32")])
    out.append(("format_request_not_128", bool([e for e in formats.check(f) if "Request" in e])))
    f = copy.deepcopy(formats.FORMATS)
    f["Ready"] = (16, [("gen", "u32"), ("layer", "u8"), ("expert", "u16"), ("req_seq", "u32"), ("xor_tag", "u32"),
                       ("pad", "u8")])
    out.append(("format_misaligned_field", bool([e for e in formats.check(f) if "aligned" in e])))
    f = copy.deepcopy(formats.FORMATS)
    f["CCmd"] = (32, f["CCmd"][1][:-1])
    out.append(("format_size_mismatch", bool([e for e in formats.check(f) if "CCmd" in e])))
    return out


def run(ctx):
    """Returns (clean_ok, results [(name, caught, detail)])."""
    base = core.checks(core.clone(ctx))
    clean = all(not v for v in base.values())
    res = []
    for name, fn, cat, want in CONTROLS:
        c = copy.deepcopy(ctx)
        try:
            fn(c)
            out = core.checks(c)
            hit = [e for e in out.get(cat, []) if want in e]
            res.append((name, bool(hit), (hit[0] if hit else f"NOT CAUGHT (wanted '{want}' in {cat}: "
                                          f"{out.get(cat, [])[:1]})")[:180]))
        except Exception as e:          # a crash is not a catch
            res.append((name, False, f"crashed: {type(e).__name__}: {e}"[:180]))
    for name, caught in format_controls():
        res.append((name, caught, "formats.check" if caught else "NOT CAUGHT"))
    return clean, res
