"""c04 role planner: build the whole plan from measured inputs, check every rule, serialize it.

build() returns a context (geometry, per-chip role maps, L1 build, MX page order + consumer maps, multicast
decompositions, D2H plan); checks(ctx) returns {category: [errors]}; negative controls in selftest.py mutate a
context copy and require that the matching category catches the defect.
"""
import copy
import json
import os

from . import formats, hw, l1, mcast, mx, place

KIB = 1024
MARGIN_MIN = 32 * KIB             # c04 gate l1_fit_margin_kb_min >= 32 (DESIGN 4.9)
PEAK_MAX_KIB = 1360               # c04 gate l1_peak_kb_max <= 1360 (default user L1, PV 9.2)
IO_CHIP = 1                       # DESIGN 3.6: D2HSocket on mesh coord 1 = device 3 (MMIO)
D2H_HUGEPAGE_BUDGET = 2 * 1024 * KIB   # <= 2 MiB of D2H FIFOs per device per process (T007, R015)


def load_inputs(metrics_dir):
    p05a = json.load(open(os.path.join(metrics_dir, "p05a_dram_bw.json")))
    p05c = json.load(open(os.path.join(metrics_dir, "p05c_mailbox.json")))
    return p05a, p05c


def mesh_info(p05a, p05c):
    dev = p05a["device_ids"]
    chips = p05c.get("chips", {})
    coord_of = {int(d): v["col"] for d, v in chips.items()}
    l_coords = sorted(coord_of[d] for d, v in ((int(k), v) for k, v in chips.items()) if not v["remote"])
    partner = {}
    for d, v in ((int(k), v) for k, v in chips.items()):
        if v["remote"]:
            partner[coord_of[v["mmio"]]] = v["col"]
    return {"device_ids": dev, "l_coords": l_coords, "r_partner_of_l": partner,
            "relay": [{"from_l": l, "to_r": r, "dir": "east" if r > l else "west"} for l, r in sorted(partner.items())]}


def decide_l1(consts, ring_kib=160):
    """DESIGN 4.9 decision procedure: 640 KiB resident ring, else 576 KiB, else HYBRID for READY."""
    trail = []
    for rr in (640, 576):
        p = l1.Plan(ring_kib=ring_kib, res_ring_kib=rr)
        b = l1.build(p, consts)
        m = min(f["margin_bytes"] for f in b["footprint"].values())
        trail.append({"res_ring_kib": rr, "allocator_mode": "LOCKSTEP", "min_margin_kib": hw.kib(m)})
        if m >= MARGIN_MIN:
            return p, b, trail
    p = l1.Plan(ring_kib=ring_kib, res_ring_kib=576, allocator_mode="HYBRID")
    b = l1.build(p, consts)
    trail.append({"res_ring_kib": 576, "allocator_mode": "HYBRID", "note": "READY per-core (S only)"})
    return p, b, trail


def build(metrics_dir, tree=hw.TREE, ring_kib=160):
    consts, prov, hw_bad = hw.load(tree)
    p05a, p05c = load_inputs(metrics_dir)
    dram = [tuple(x) for x in p05a["dram_bank_noc0_xy"]]
    readers = p05a["reader_cores_logical"]
    rows_sol = [place.infer_rows(dram, rd) for rd in readers]
    geoms = [place.ChipGeom(c, p05a["device_ids"][c], sol[0] if sol else None, rd, dram)
             for c, (rd, sol) in enumerate(zip(readers, rows_sol))]
    aux, aux_cands = place.choose_aux(geoms, mcast.n_rects_mk)
    landing, land_info = place.choose_landing(geoms, aux)
    chips = []
    for g in geoms:
        roles, pairs = place.place_chip(g, landing, aux)
        chips.append({"coord": g.coord, "device_id": g.device_id, "rows": g.rows, "roles": roles, "pairs": pairs})
    p, lb, trail = decide_l1(consts, ring_kib)
    po = mx.PageOrder(dram)
    for ch, g in zip(chips, geoms):
        ch["mx"] = mx.assign(g, ch["roles"], po)
    mlist = mcast.multicast_list(landing, None)
    for ch in chips:
        ch["mcast"] = {mc["name"]: mcast.decompose(ch["roles"], mc)[0] for mc in mlist}
    io_cell = landing["IO"]
    d2h = {"io_chip_coord": IO_CHIP, "io_chip_device": p05a["device_ids"][IO_CHIP], "sender_cell": list(io_cell),
           "sender_virt": list(place.virt(io_cell)), "noc": 0, "processor": "RISCV_0 via DataMovementConfigDescriptor()",
           "fifo_bytes": p.d2h_fifo, "page_bytes": p.d2h_page, "config_buffer_bytes": 64,
           "senders": [{"chip": IO_CHIP, "cell": list(io_cell), "role": "IO"}],
           "shares_fifo": ["Publish (64 B, 1 page)", "Request (128 B, 1 page)", "GATE-mode fp32 logits (517 KB)"],
           "s_to_io_ring": {"region": "IO.req_ring", "slots": 16, "slot_bytes": 128, "wr_counter": "IO.req_ctl",
                            "rd_mirror": "S.io_rd_mirror"}}
    return {"consts": consts, "prov": prov, "hw_bad": hw_bad, "p05a": p05a, "p05c": p05c, "dram": dram,
            "rows_sol": rows_sol, "geoms": geoms, "aux": aux, "aux_cands": aux_cands, "landing": landing,
            "land_info": land_info, "chips": chips, "plan": p, "l1": lb, "l1_trail": trail, "po": po,
            "mcast": mlist, "d2h": d2h, "mesh": mesh_info(p05a, p05c)}


# ------------------------------------------------------------------------------------------------- checks
def check_geometry(ctx):
    errs = []
    for c, sol in enumerate(ctx["rows_sol"]):
        if len(sol) != 1:
            errs.append(f"chip {c}: {len(sol)} physical row sets reproduce p05a's readers (need exactly 1)")
    for g in ctx["geoms"]:
        if g.rows and place.tt_metal_readers(g.dram, g.rows) != g.readers:
            errs.append(f"chip {g.coord}: inferred rows do not reproduce the measured readers")
    soc = [b["noc0"] for b in ctx["consts"].get("soc_dram_banks") or []]
    if soc and [tuple(s) for s in soc] != [tuple(d) for d in ctx["dram"]]:
        errs.append("soc descriptor DRAM endpoints != p05a dram_bank_noc0_xy")
    v = ctx["p05a"].get("reader_cores_virtual")
    if isinstance(v, list):
        want = [list(place.virt(tuple(r))) for r in ctx["geoms"][0].readers]
        if [list(x) for x in v] != want:
            errs.append("translated coords of chip 0 readers != (18 + x, 18 + y)")
    if ctx["hw_bad"]:
        errs += [f"hw constant mismatch: {b}" for b in ctx["hw_bad"]]
    return errs


EXPECT = {"W": 24, "A": 20, "R": 5, "Q": 1, "S": 1, "M": 1, "C": 1, "IO": 1, "SPARE": 9, "AUX": 1}


def check_placement(ctx):
    """Returns (errors, landing_free_ok, aux_never_reader_ok)."""
    errs = []
    union = {r for g in ctx["geoms"] for r in g.readers}
    landing, aux = ctx["landing"], ctx["aux"]
    land_ok, aux_ok = True, True
    if len(set(landing.values())) != len(landing):
        errs.append("two landing roles on one cell")
        land_ok = False
    for name, cell in landing.items():
        if cell in union:
            errs.append(f"landing {name} {cell} is a bank reader on some chip")
            land_ok = False
    if aux in union:
        errs.append(f"AUX {aux} is a bank reader on some chip")
        aux_ok = False
    if aux in landing.values():
        errs.append(f"AUX {aux} is also a landing cell")
        aux_ok = False
    for ch, g in zip(ctx["chips"], ctx["geoms"]):
        roles = ch["roles"]
        if sorted(roles) != sorted(place.CELLS):
            errs.append(f"chip {ch['coord']}: role map does not cover the 8x8 grid exactly")
        cnt = {}
        for rn in roles.values():
            cnt[place.role_kind(rn)] = cnt.get(place.role_kind(rn), 0) + 1
        if cnt != EXPECT:
            errs.append(f"chip {ch['coord']}: role counts {cnt} != {EXPECT}")
        for name, cell in landing.items():
            if roles.get(cell) != name:
                errs.append(f"chip {ch['coord']}: landing cell {cell} holds {roles.get(cell)}, not {name}")
                land_ok = False
        if roles.get(aux) != "AUX":
            errs.append(f"chip {ch['coord']}: AUX cell holds {roles.get(aux)}")
            aux_ok = False
        for b, r in enumerate(g.readers):
            if roles.get(r) != f"W{b}r":
                errs.append(f"chip {ch['coord']}: bank {b} reader {r} holds {roles.get(r)}")
        parts = [p["partner"] for p in ch["pairs"]]
        if len(set(parts)) != len(parts):
            errs.append(f"chip {ch['coord']}: W partners not distinct")
        for p in ch["pairs"]:
            if p["partner"] in set(g.readers) or p["partner"] in landing.values() or p["partner"] == aux:
                errs.append(f"chip {ch['coord']}: partner of bank {p['bank']} sits on {roles.get(p['partner'])}")
                land_ok = land_ok and p["partner"] not in landing.values()
    return errs, int(land_ok and not [e for e in errs if "landing" in e]), int(aux_ok)


def check_l1(ctx):
    errs = []
    lb, consts, p = ctx["l1"], ctx["consts"], ctx["plan"]
    maps = lb["maps"]
    common_names = [r["name"] for r in l1.common_block(p)]
    for kind, mp in maps.items():
        for r in mp["regions"]:
            if r["kind"] == "alias":
                t = [x for x in mp["regions"] if x["name"] == r.get("alias_of") and x["kind"] != "alias"]
                if not t or r["off"] != t[0]["off"] or r["size"] > t[0]["size"] or r["size"] < r["page"]:
                    errs.append(f"{kind}.{r['name']}: CB alias does not sit inside its target {r.get('alias_of')}")
        regs = sorted((r for r in mp["regions"] if r["kind"] != "alias"), key=lambda r: r["off"])
        names = [r["name"] for r in regs]
        if len(set(names)) != len(names):
            errs.append(f"{kind}: duplicate region names")
        for a, b in zip(regs, regs[1:]):
            if a["off"] + a["size"] > b["off"]:
                errs.append(f"{kind}: {a['name']} [{a['off']},{a['off'] + a['size']}) overlaps {b['name']}")
        for r in regs:
            if r["off"] % 32:
                errs.append(f"{kind}.{r['name']}: offset {r['off']} not 32 B aligned")
            if r["size"] <= 0:
                errs.append(f"{kind}.{r['name']}: empty region")
            if r["off"] + r["size"] > lb["arena_bytes"]:
                errs.append(f"{kind}.{r['name']}: ends past the arena ({lb['arena_bytes']} B)")
    for n in common_names:
        vals = set()
        for kind, mp in maps.items():
            if kind == "AUX":
                continue
            rr = [r for r in mp["regions"] if r["name"] == n]
            if not rr:
                errs.append(f"{kind}: COMMON region {n} missing")
                continue
            vals.add((rr[0]["off"], rr[0]["size"]))
        if len(vals) > 1:
            errs.append(f"COMMON region {n} differs across roles: {sorted(vals)}")
    locks = lb["lockstep"]
    top = consts["MEM_L1_SIZE"] - p.l1_small
    placed = [a for a in locks if a["addr"] is not None]
    for a in placed:
        if a["addr"] + a["size"] > top or a["addr"] < lb["unreserved_base"] + lb["static_cb_bytes"]:
            errs.append(f"lockstep {a['name']} [{a['addr']},{a['addr'] + a['size']}) outside the user region")
    for a, b in zip(placed, placed[1:]):
        if b["addr"] + b["size"] > a["addr"]:
            errs.append(f"lockstep {b['name']} overlaps {a['name']}")
    if p.allocator_mode not in ("LOCKSTEP", "HYBRID"):
        errs.append(f"unknown allocator mode {p.allocator_mode}")
    if lb["unreserved_base"] + lb["static_cb_bytes"] > lb["plan_base"]:
        errs.append("static CBs reach the lockstep region (program.cpp:2614 would throw)")
    if lb["unreserved_base"] % consts["MAX_ALIGNMENT"]:
        errs.append("unreserved base not aligned")
    if lb["kernel_config_ring_bytes"] != p.ring_kib * KIB:
        errs.append("kernel-config ring != decision")
    if lb["worker_l1_size"] + consts["MEM_MAP_END"] + lb["kernel_config_ring_bytes"] != consts["MEM_L1_SIZE"]:
        errs.append("worker_l1_size + ring + MEM_MAP_END != MEM_L1_SIZE")
    names = [a["name"] for a in locks]
    for need in ("ARENA", "READY", "D2H_CFG"):
        if need not in names:
            errs.append(f"lockstep buffer {need} missing")
    for k, f in lb["footprint"].items():
        others = sum(a["size"] for a in locks if a["name"] != "ARENA" and (not a["per_core"] or a["owner"] == k))
        want = lb["static_cb_bytes"] + others + maps[k]["extent"] + p.l1_small
        if f["used_bytes"] != want:
            errs.append(f"{k}: footprint {f['used_bytes']} B != static CBs + every lockstep buffer + role extent ({want} B)")
        if f["used_bytes"] > lb["worker_l1_size"]:
            errs.append(f"{k}: footprint exceeds worker_l1_size")
        if f["margin_bytes"] < MARGIN_MIN:
            errs.append(f"{k}: margin {hw.kib(f['margin_bytes'])} KiB < 32 KiB")
    return errs


def cb_table(mp):
    return sorted((r for r in mp["regions"] if r["kind"] in ("cb", "alias")), key=lambda r: r["cb"])


def check_cb(ctx):
    errs, per = [], {}
    ncb = ctx["consts"]["NUM_CIRCULAR_BUFFERS"]
    for kind, mp in ctx["l1"]["maps"].items():
        cbs = cb_table(mp) if kind in ("W", "A", "R", "Q", "S", "M", "SPARE") else []
        ids = [r["cb"] for r in cbs]
        per[kind] = len(set(ids))
        if len(set(ids)) != len(ids):
            errs.append(f"{kind}: CB id used twice {ids}")
        for r in cbs:
            if not 0 <= r["cb"] < ncb:
                errs.append(f"{kind}.{r['name']}: CB id {r['cb']} outside [0,{ncb})")
            if r["page"] * (r["size"] // r["page"]) != r["size"]:
                errs.append(f"{kind}.{r['name']}: size {r['size']} not a whole number of {r['page']} B pages")
            full = hw.TILE_BYTES.get(r["fmt"])
            tiny_ok = r["fmt"] in ("Float16_b", "Float32", "UInt32", "UInt16") and r["page"] % 64 == 0 and \
                r["page"] <= (full or 0)
            if r["page"] != full and not tiny_ok:
                errs.append(f"{kind}.{r['name']}: page {r['page']} B is not a {r['fmt']} tile size")
        for grp in mp["groups"]:
            n = len({r["cb"] for r in cbs if not r["groups"] or grp in r["groups"]})
            if n > ncb:
                errs.append(f"{kind}/{grp}: {n} CB ids > {ncb}")
        if len(set(ids)) > ncb:
            errs.append(f"{kind}: {len(set(ids))} CB ids > {ncb}")
        cfg = [r for r in mp["regions"] if r["name"] == "cbcfg"]
        if mp["groups"] and (not cfg or cfg[0]["size"] < len(mp["groups"]) * formats.FORMATS["CbCfgTable"][0]):
            errs.append(f"{kind}: cbcfg region smaller than one CbCfgTable per phase group")
    return errs, per


def check_mx(ctx):
    errs = list(mx.check_order(ctx["po"]))
    stats = []
    for ch, g in zip(ctx["chips"], ctx["geoms"]):
        e, st = mx.check_assign(g, ch["roles"], ctx["po"], ch["mx"])
        errs += [f"chip {ch['coord']}: {x}" for x in e]
        st["naive_mean_read_hops"] = mx.naive_hops(g, ch["roles"])
        stats.append(st)
    plan_reg = [r for r in ctx["l1"]["maps"]["W"]["regions"] if r["name"] == "mx_plan"]
    nmax = max(len(wk["plan"]) for ch in ctx["chips"] for wk in ch["mx"].values())
    if not plan_reg or plan_reg[0]["size"] < nmax * formats.FORMATS["MxPlanEntry"][0]:
        errs.append("mx_plan region cannot hold the longest worker plan")
    return errs, stats


def check_mcast(ctx):
    errs, n = [], 0
    maps = ctx["l1"]["maps"]
    for ch in ctx["chips"]:
        for mc in ctx["mcast"]:
            e, forms = mcast.check_one(ch["roles"], maps, mc, ch["mcast"][mc["name"]])
            errs += [f"chip {ch['coord']}: {x}" for x in e]
            n += 1
    return errs, n


def check_d2h(ctx):
    errs = []
    d, maps = ctx["d2h"], ctx["l1"]["maps"]
    if len(d["senders"]) != 1:
        errs.append(f"{len(d['senders'])} D2HSocket senders (a socket has exactly one, d2h_socket.hpp:115-119)")
    s = d["senders"][0]
    io = ctx["landing"]["IO"]
    if tuple(s["cell"]) != io or s["role"] != "IO" or s["chip"] != IO_CHIP:
        errs.append("D2HSocket sender is not the IO core of the IO chip")
    if IO_CHIP not in ctx["mesh"]["l_coords"]:
        errs.append("IO chip is not an MMIO (L) chip")
    if d["noc"] != 0:
        errs.append("D2HSocket sender must write PCIe on NOC0 (T030)")
    if d["fifo_bytes"] > D2H_HUGEPAGE_BUDGET or d["fifo_bytes"] % ctx["consts"]["PCIE_ALIGNMENT"]:
        errs.append("D2H FIFO exceeds the 2 MiB hugepage budget or is not PCIe-aligned")
    if d["page_bytes"] % ctx["consts"]["PCIE_ALIGNMENT"] or d["fifo_bytes"] % d["page_bytes"]:
        errs.append("D2H page size not PCIe-aligned / does not divide the FIFO")
    for f in ("Request", "Publish"):
        if formats.FORMATS[f][0] > d["page_bytes"]:
            errs.append(f"{f} does not fit one D2H page")
    io_regs = {r["name"]: r for r in maps["IO"]["regions"]}
    s_regs = {r["name"]: r for r in maps["S"]["regions"]}
    ring = d["s_to_io_ring"]
    if "req_ring" not in io_regs or io_regs["req_ring"]["size"] < ring["slots"] * ring["slot_bytes"]:
        errs.append("IO.req_ring missing or too small for the S -> IO REQUEST ring")
    if "req_ctl" not in io_regs or "io_rd_mirror" not in s_regs:
        errs.append("S -> IO ring counters missing")
    if ring["slot_bytes"] != formats.FORMATS["Request"][0]:
        errs.append("REQUEST ring slot != Request record size")
    locks = {a["name"]: a for a in ctx["l1"]["lockstep"]}
    if "D2H_CFG" not in locks or locks["D2H_CFG"]["size"] < d["config_buffer_bytes"]:
        errs.append("D2HSocket config buffer not counted as a lockstep buffer")
    if "rec_ring" not in io_regs or io_regs["rec_ring"]["size"] < 2 * formats.TOKEN_RECORD_BYTES:
        errs.append("token-record ring needs >= 2 slots (T010)")
    return errs


def checks(ctx):
    out = {}
    out["geometry"] = check_geometry(ctx)
    out["placement"], ctx["landing_ok"], ctx["aux_ok"] = check_placement(ctx)
    out["l1"] = check_l1(ctx)
    out["cb"], ctx["cb_per_role"] = check_cb(ctx)
    out["formats"] = formats.check()
    out["mx"], ctx["mx_stats"] = check_mx(ctx)
    out["mcast"], ctx["mcast_checked"] = check_mcast(ctx)
    out["d2h"] = check_d2h(ctx)
    return out


def clone(ctx):
    keep = {k: ctx[k] for k in ("geoms", "po", "p05a", "p05c")}
    rest = {k: v for k, v in ctx.items() if k not in keep}
    c = copy.deepcopy(rest)
    c.update(keep)
    return c
