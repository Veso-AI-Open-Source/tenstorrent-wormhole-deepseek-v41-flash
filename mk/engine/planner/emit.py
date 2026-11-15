"""Serialize the c04 plan: plan JSON (the contract for k01/c04b/c06/e01...), a C++ header for kernels (compiled on the
host with its static_asserts as a check), and ASCII per-chip maps."""
import hashlib
import json
import os
import subprocess
import tempfile

from . import formats, hw, l1, mcast, mx, place

FLAG_BITS = formats.ENUMS["MxPlanFlags"]


def _cell(c):
    return [int(c[0]), int(c[1])]


def plan_json(ctx, meta):
    lb, p, consts = ctx["l1"], ctx["plan"], ctx["consts"]
    chips = []
    for ch in ctx["chips"]:
        roles = {f"{x},{y}": rn for (x, y), rn in sorted(ch["roles"].items(), key=lambda t: (t[0][1], t[0][0]))}
        mxw = {}
        for w, wk in sorted(ch["mx"].items()):
            mxw[f"{w[0]},{w[1]}"] = {
                "role": ch["roles"][w], "band": wk["band"], "half": wk["half"], "w13": wk["w13"], "w2": wk["w2"],
                "w2_home_bank": wk["w2_home_bank"],
                "plan": [[e["bank"], e["pos"], e["n_pages"], e["tile_lo"], e["tile_cnt"], e["unit"], e["mat"],
                          sum(FLAG_BITS[f] for f in e["flags"])] for e in wk["plan"]]}
        a_sub = {f"A{i}": (["window"] if i < 4 else ["compressed"]) + (["combiner_head%d" % i] if i < 8 else []) +
                 ["gang_reduce", "mx_consumer"] for i in range(20)}
        chips.append({"coord": ch["coord"], "device_id": ch["device_id"], "phys_rows": ch["rows"], "roles": roles,
                      "a_subroles": a_sub,
                      "w_pairs": [{"bank": q["bank"], "reader": _cell(q["reader"]), "partner": _cell(q["partner"]),
                                   "reader_noc": q["reader_noc"], "reader_hops": q["reader_hops"],
                                   "reader_hops_noc1": q["reader_hops_noc1"],
                                   "partner_noc": q["partner_noc"], "partner_hops": q["partner_hops"],
                                   "reader_vc": ctx["p05a"]["vcs"][q["bank"]] if isinstance(ctx["p05a"].get("vcs"), list)
                                   else None} for q in ch["pairs"]],
                      "mx_workers": mxw})
    roles = {}
    for k, mp in lb["maps"].items():
        roles[k] = {"groups": mp["groups"], "extent": mp["extent"], "footprint": lb["footprint"][k],
                    "persistent_bytes": sum(r["size"] for r in mp["regions"] if r["life"] == "persistent"),
                    "regions": [{x: r[x] for x in ("name", "off", "size", "kind", "cb", "fmt", "page", "life", "src",
                                                   "writer", "groups")} for r in mp["regions"]],
                    "cb_table": [{"cb": r["cb"], "region": r["name"], "fmt": r["fmt"], "page_size": r["page"],
                                  "num_pages": r["size"] // r["page"], "groups": r["groups"]}
                                 for r in sorted((r for r in mp["regions"] if r["kind"] in ("cb", "alias")),
                                                 key=lambda r: r["cb"])]}
    mc = []
    ch0 = ctx["chips"][0]
    for m in ctx["mcast"]:
        rects = ch0["mcast"][m["name"]]
        same = all(ch["mcast"][m["name"]] == rects for ch in ctx["chips"])
        mc.append(dict(m, rects=[mcast.noc_forms(r, None) for r in rects], chip_independent=int(same),
                       num_dests_rule="cells - 1 for the rectangle holding the sender (non-loopback), else cells"))
    po = ctx["po"]
    return {
        "plan_version": 1, "format_version": formats.FORMAT_VERSION, "stage": "c04_planner", **meta,
        "hw": {k: v for k, v in consts.items() if k != "soc_dram_banks"}, "hw_provenance": ctx["prov"],
        "decisions": decisions(ctx),
        "mesh": dict(ctx["mesh"], io_chip_coord=ctx["d2h"]["io_chip_coord"]),
        "landing": {k: _cell(v) for k, v in ctx["landing"].items()}, "aux": _cell(ctx["aux"]),
        "aux_candidates": [{"cell": _cell(a["cell"]), "rects": a["rects"], "partner_damage": a["partner_damage"]}
                           for a in ctx["aux_cands"]],
        "l1": {"worker_l1_size": lb["worker_l1_size"], "unreserved_base": lb["unreserved_base"],
               "kernel_config_ring_bytes": lb["kernel_config_ring_bytes"], "static_cb_bytes": lb["static_cb_bytes"],
               "plan_base": lb["plan_base"], "arena_bytes": lb["arena_bytes"], "lockstep": lb["lockstep"],
               "l1_small_size": p.l1_small, "params": p.as_dict(), "decision_trail": ctx["l1_trail"],
               "arena_buffer": {"layout": "HEIGHT_SHARDED", "grid": [[0, 0], [7, 7]], "orientation": "ROW_MAJOR",
                                "page_size": 1024, "shard_bytes": lb["arena_bytes"], "replicated_on_mesh": 1},
               "ready_buffer": {"layout": "HEIGHT_SHARDED", "cell": _cell(ctx["landing"]["S"]), "page_size": 16,
                                "pages": p.nslot_max}},
        "roles": roles, "chips": chips, "mcast": mc,
        "mx": {"bands": po.bands, "halves": po.halves, "w2_layout": [po.w2_layout(h) for h in (0, 1)],
               "pos_per_bank": mx.POS_PER_BANK, "w13_positions": mx.W13_POS, "unit_tiles": mx.UNIT_TILES,
               "page_rule": "page p of a slot = bank p % 12, bank-local position p // 12; slot s page p at "
                            "bank offset (45 s + p // 12) x 4352 in a 4352 B-page bank-interleaved slot buffer",
               "page_table": po.table()},
        "d2h": ctx["d2h"],
        "formats": formats.describe(), "enums": formats.ENUMS, "magic": formats.MAGIC,
    }


def decisions(ctx):
    lb, p = ctx["l1"], ctx["plan"]
    return {"worker_l1_size": lb["worker_l1_size"], "kernel_config_ring_bytes": lb["kernel_config_ring_bytes"],
            "l1_small_size": p.l1_small, "l1_allocator_mode": p.allocator_mode, "resident_ring_kib": p.res_ring_kib,
            "act_tile_h": p.act_tile_h, "nslot_max": p.nslot_max, "aux_cell": _cell(ctx["aux"]),
            "io_chip_coord": ctx["d2h"]["io_chip_coord"], "arena_bytes": lb["arena_bytes"]}


# ------------------------------------------------------------------------------------------------- header
def header(ctx, plan_sha):
    lb, p = ctx["l1"], ctx["plan"]
    L = ["// GENERATED by mk/engine/planner (stage c04_planner). Do not edit: change the planner and re-run.",
         f"// plan sha256 {plan_sha}", "#pragma once", "#include <cstdint>", "#include <cstddef>", "",
         "namespace mk41 {", f"constexpr uint32_t PLAN_VERSION = 1;", f"constexpr uint32_t FORMAT_VERSION = {formats.FORMAT_VERSION};",
         f"constexpr uint32_t WORKER_L1_SIZE = {lb['worker_l1_size']};",
         f"constexpr uint32_t KERNEL_CONFIG_RING_BYTES = {lb['kernel_config_ring_bytes']};",
         f"constexpr uint32_t L1_UNRESERVED_BASE = {lb['unreserved_base']};",
         f"constexpr uint32_t ARENA_BYTES = {lb['arena_bytes']};"]
    for a in lb["lockstep"]:
        if a["addr"] is not None:
            L.append(f"constexpr uint32_t {a['name']}_ADDR_PREDICTED = {a['addr']};  // {a['size']} B, {a['cells']}")
    L.append("// kernels take the real ARENA / READY / D2H_CFG addresses as runtime args; the host asserts == PREDICTED")
    L.append("")
    L.append("namespace cell {")
    for k, v in sorted(ctx["landing"].items()):
        L.append(f"constexpr uint32_t {k}_X = {v[0]}, {k}_Y = {v[1]};")
    L.append(f"constexpr uint32_t AUX_X = {ctx['aux'][0]}, AUX_Y = {ctx['aux'][1]};")
    L.append(f"constexpr uint32_t VIRT_OFFSET = {place.VIRT_OFF};  // translated = logical + 18 (all chips)")
    L.append("}  // namespace cell")
    L.append("")
    for kind, mp in lb["maps"].items():
        if kind == "AUX":
            continue
        L.append(f"namespace {kind.lower()} {{  // role {kind}: arena offsets (bytes) and CB ids")
        for r in mp["regions"]:
            L.append(f"constexpr uint32_t OFF_{r['name']} = {r['off']}, SIZE_{r['name']} = {r['size']};"
                     + (f"  // CB alias over {r['alias_of']}" if r["kind"] == "alias" else ""))
            if r["kind"] in ("cb", "alias"):
                L.append(f"constexpr uint32_t CB_{r['name']} = {r['cb']}, PAGE_{r['name']} = {r['page']}, "
                         f"NPAGES_{r['name']} = {r['size'] // r['page']};")
        L.append(f"constexpr uint32_t EXTENT = {mp['extent']};")
        L.append(f"}}  // namespace {kind.lower()}")
    L.append("")
    po = ctx["po"]
    L.append("namespace mx {")
    L.append(f"constexpr uint32_t PAGE_BYTES = {hw.MX_PAGE_BYTES}, PAGES_PER_SLOT = {hw.MX_PAGES_PER_SLOT}, "
             f"POS_PER_BANK = {mx.POS_PER_BANK}, W13_POS = {mx.W13_POS}, UNIT_TILES = {mx.UNIT_TILES};")
    L.append("constexpr uint8_t BAND_BANKS[3][4] = {" + ", ".join("{" + ", ".join(map(str, b)) + "}" for b in po.bands) + "};")
    L.append("constexpr uint8_t HALF_BANKS[2][6] = {" + ", ".join("{" + ", ".join(map(str, h)) + "}" for h in po.halves) + "};")
    L.append("}  // namespace mx")
    L.append("")
    for name, vals in formats.ENUMS.items():
        L.append(f"enum class {name} : uint32_t {{ " + ", ".join(f"{k} = {v}" for k, v in vals.items()) + " };")
    for k, v in formats.MAGIC.items():
        L.append(f"constexpr uint32_t MAGIC_{k} = 0x{v:08X};")
    L.append("")
    L += formats.c_structs()
    L.append("}  // namespace mk41")
    return "\n".join(L) + "\n"


def compile_header(path):
    """Host g++ -fsyntax-only over the header: every static_assert (struct sizes/offsets) must hold."""
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "t.cpp")
        open(src, "w").write(f'#include "{path}"\nint main() {{ return 0; }}\n')
        r = subprocess.run(["g++", "-std=c++17", "-fsyntax-only", src], capture_output=True, text=True)
        return r.returncode == 0, r.stderr[-800:]


def ascii_maps(ctx):
    out = []
    for ch in ctx["chips"]:
        out.append(f"chip coord {ch['coord']} (device {ch['device_id']}), user rows phys y={ch['rows']}")
        out.append("      " + " ".join(f"x={x:<3d}" for x in range(8)))
        for y in range(8):
            out.append(f"  y={y} " + " ".join(f"{ch['roles'][(x, y)]:>5s}" for x in range(8)))
        out.append("  W pairs (bank: reader/noc/hops partner/noc/hops): " + "; ".join(
            f"{q['bank']}: {q['reader']}/{q['reader_noc']}/{q['reader_hops']} {q['partner']}/{q['partner_noc']}/"
            f"{q['partner_hops']}" for q in ch["pairs"]))
        out.append("")
    return "\n".join(out)


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()
