#!/usr/bin/env python3
"""c04_planner runner (CPU): per-chip core maps from p05a's reader cores, landing cells, AUX, kernel-config ring /
worker_l1_size, every role's L1 map with every lockstep allocator buffer, CB ids, unit-plan / record formats, the MX
page-to-consumer map, the single D2HSocket sender and the legal multicast rectangles. Writes the plan
(mk/engine/plan/c04_plan.json + mk41_plan.h + maps.txt) and the gate metrics to $MK_METRICS.

    MK_METRICS=/tmp/m.json python3 mk/engine/c04_planner.py [--selftest-only]
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(HERE)
ROOT = os.path.dirname(MK)
sys.path.insert(0, HERE)

from planner import core, emit, hw, l1, place, selftest  # noqa: E402

METRICS_DIR = os.path.join(MK, "harness", "metrics")
OUT = os.path.join(HERE, "plan")


def log(msg):
    print(f"[c04 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def git_rev(path):
    r = subprocess.run(["git", "-c", "safe.directory=*", "-C", path, "rev-parse", "--short", "HEAD"],
                       capture_output=True, text=True)
    return r.stdout.strip()


def sha12(path):
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]
    except OSError:
        return None


def sensitivities(ctx):
    consts, p = ctx["consts"], ctx["plan"]
    out = {}

    def margin(**kw):
        q = l1.Plan(**dict(p.as_dict(), **kw))
        b = l1.build(q, consts)
        return hw.kib(min(f["margin_bytes"] for f in b["footprint"].values()))

    for th in (8, 16):
        out[f"margin_kib_act_tile_h{th}"] = margin(act_tile_h=th)
    for rk in (192, 224, 256):
        out[f"margin_kib_ring{rk}"] = margin(ring_kib=rk)
    out["margin_kib_nslot3960"] = margin(nslot_max=3960)
    out["margin_kib_res_ring576"] = margin(res_ring_kib=576)
    blocked = set(ctx["landing"].values()) | {ctx["aux"]}
    h0 = [q["partner_hops"] for g in ctx["geoms"] for q in place.assign_partners(g, blocked, (0,))[0]]
    out["partner_hops_mean_noc0_only"] = round(sum(h0) / len(h0), 3)
    out["partner_hops_max_noc0_only"] = max(h0)
    out["ring_max_kib_at_margin32"] = l1.ring_max_kib(p, consts)
    out["res_ring_max_kib_at_margin32"] = l1.res_ring_max_kib(p, consts)
    # tile_h 16 remedy: the resident ring that restores a 32 KiB margin (None = no ring size does)
    best = None
    for rr in range(640, 0, -64):
        q = l1.Plan(**dict(p.as_dict(), act_tile_h=16, res_ring_kib=rr))
        b = l1.build(q, consts)
        if min(f["margin_bytes"] for f in b["footprint"].values()) >= core.MARGIN_MIN:
            best = rr
            break
    out["res_ring_kib_needed_at_tile_h16"] = best
    return out


def main():
    t0 = time.time()
    mpath = os.environ.get("MK_METRICS", os.path.join(OUT, "c04_metrics_local.json"))
    m = {"planner_ok": 0, "_git": git_rev(ROOT), "_notes": "", "sim": 0}
    try:
        log("build: hw constants from the v0.81 tree, p05a readers, p05c chip map")
        ctx = core.build(METRICS_DIR)
        log(f"hw provenance: {ctx['prov']}")
        log(f"AUX {ctx['aux']} (candidates {ctx['aux_cands'][:3]}); landing {ctx['landing']}")
        log(f"L1 decision trail: {ctx['l1_trail']}")
        res = core.checks(ctx)
        for k, v in res.items():
            log(f"check {k}: {'OK' if not v else f'{len(v)} errors: {v[:3]}'}")
        log("negative controls (each must be caught by its own check)")
        clean, ctl = selftest.run(ctx)
        for name, caught, detail in ctl:
            log(f"  control {name:28s} {'caught' if caught else 'MISSED'}: {detail}")
        caught_n = sum(1 for _, c, _ in ctl if c)
        log("unit tests (mk/tests/test_c04_planner.py, on this build's context)")
        sys.path.insert(0, os.path.join(MK, "tests"))
        import test_c04_planner as tp
        tp._CTX = ctx
        ut = {}
        for name in sorted(n for n in dir(tp) if n.startswith("test_") and n != "test_negative_controls_all_caught"):
            try:
                getattr(tp, name)()
                ut[name] = 1
            except Exception as e:      # noqa: BLE001
                ut[name] = 0
                log(f"  unit test {name} FAILED: {type(e).__name__}: {e}")
        log(f"  unit tests passed {sum(ut.values())}/{len(ut)}")

        os.makedirs(OUT, exist_ok=True)
        meta = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "git": m["_git"],
                "inputs": {"p05a_dram_bw.json": sha12(os.path.join(METRICS_DIR, "p05a_dram_bw.json")),
                           "p05c_mailbox.json": sha12(os.path.join(METRICS_DIR, "p05c_mailbox.json")),
                           "c04_alloc_sim.json": sha12(os.path.join(OUT, "c04_alloc_sim.json")),
                           "tt_metal_tree": hw.TREE, "tt_metal_rev": git_rev(hw.TREE)}}
        plan = emit.plan_json(ctx, meta)
        ppath = os.path.join(OUT, "c04_plan.json")
        json.dump(plan, open(ppath, "w"), separators=(",", ":"))      # compact: < 1 MB committed (T041)
        psha = emit.sha256(ppath)
        hpath = os.path.join(OUT, "mk41_plan.h")
        open(hpath, "w").write(emit.header(ctx, psha))
        hdr_ok, hdr_err = emit.compile_header(hpath)
        log(f"header {hpath}: {'compiles, static_asserts hold' if hdr_ok else 'FAILED: ' + hdr_err}")
        maps_txt = emit.ascii_maps(ctx)
        open(os.path.join(OUT, "maps.txt"), "w").write(maps_txt)
        print(maps_txt, flush=True)

        lb = ctx["l1"]
        foot = lb["footprint"]
        # ttsim evidence (mk/probes/c04_alloc_check.py via tools/sim_run.sh, wh1): counts only if it checked THIS
        # plan's predictions; a stale or missing file is reported, never used.
        sim = {}
        spath = os.path.join(OUT, "c04_alloc_sim.json")
        if os.path.exists(spath):
            sim = json.load(open(spath))
        predicted = {a["name"]: a["addr"] for a in lb["lockstep"]}
        sim_fresh = bool(sim) and sim.get("worker_l1_size") == lb["worker_l1_size"] and all(
            sim.get(f"{k.lower()}_addr_predicted") == v for k, v in predicted.items())
        sim_state = ("verified" if sim_fresh and sim.get("alloc_check_ok") == 1 else
                     "FAILED" if sim_fresh else "stale" if sim else "absent")
        log(f"ttsim allocator check ({spath}): {sim_state} {({k: sim.get(k) for k in ('lockstep_addrs_match', 'cb_addrs_match', 'static_cb_clash_refused')} if sim else '')}")
        sens = sensitivities(ctx)
        log(f"sensitivity: {sens}")
        partner_hops = [q["partner_hops"] for ch in ctx["chips"] for q in ch["pairs"]]
        mxs = ctx["mx_stats"]
        n_err = sum(len(v) for v in res.values())
        all_mk = ctx["chips"][0]["mcast"]["bcast_x_R0"]
        m.update({
            "planner_ok": int(n_err == 0 and clean and caught_n == len(ctl) and hdr_ok and all(ut.values())
                              and sim_state != "FAILED"),
            "alloc_sim_check": sim_state,
            "alloc_sim_lockstep_addrs_match": sim.get("lockstep_addrs_match") if sim_fresh else None,
            "alloc_sim_cb_addrs_match": sim.get("cb_addrs_match") if sim_fresh else None,
            "alloc_sim_static_cb_clash_refused": sim.get("static_cb_clash_refused") if sim_fresh else None,
            "unit_tests_ok": int(all(ut.values())), "unit_tests": ut,
            "landing_cells_free_all_chips": int(ctx["landing_ok"] and not res["placement"]),
            "aux_cell_never_reader": int(ctx["aux_ok"]),
            # conservative: the larger of the role's data and the allocator's reservation (ARENA is rounded up)
            "l1_peak_kb_max": round(max(max(f["used_bytes"], f["alloc_bytes"]) for f in foot.values()) / 1024, 2),
            "cb_ids_max": max(ctx["cb_per_role"].values()),
            "mcast_rects_legal": int(not res["mcast"]),
            "l1_fit_margin_kb_min": round(min(min(f["margin_bytes"], f["alloc_margin_bytes"])
                                              for f in foot.values()) / 1024, 2),
            "mx_page_consumer_map_ok": int(not res["mx"]),
            # decisions and plan numbers
            "worker_l1_size": lb["worker_l1_size"], "kernel_config_ring_kib": lb["kernel_config_ring_bytes"] // 1024,
            "l1_allocator_mode": ctx["plan"].allocator_mode, "resident_ring_kib": ctx["plan"].res_ring_kib,
            "arena_kib": hw.kib(lb["arena_bytes"]), "ready_kib": hw.kib(ctx["plan"].nslot_max * 16),
            "lockstep_buffers": [a["name"] for a in lb["lockstep"]],
            "plan_base": lb["plan_base"], "unreserved_base": lb["unreserved_base"],
            "l1_used_kib_by_role": {k: hw.kib(f["used_bytes"]) for k, f in foot.items()},
            "l1_margin_kib_by_role": {k: hw.kib(f["margin_bytes"]) for k, f in foot.items()},
            "l1_alloc_margin_kib": hw.kib(min(f["alloc_margin_bytes"] for f in foot.values())),
            "persistent_kib_by_role": {k: hw.kib(sum(r["size"] for r in mp["regions"] if r["life"] == "persistent"))
                                       for k, mp in lb["maps"].items()},
            "cb_ids_by_role": ctx["cb_per_role"],
            "aux_cell": list(ctx["aux"]), "aux_mk_rects": len(all_mk),
            "landing_cells": {k: list(v) for k, v in ctx["landing"].items()},
            "never_reader_cells": 64 - len({r for g in ctx["geoms"] for r in g.readers}),
            "phys_rows_unique_all_chips": int(all(len(s) == 1 for s in ctx["rows_sol"])),
            "partner_hops_mean": round(sum(partner_hops) / len(partner_hops), 3), "partner_hops_max": max(partner_hops),
            "mx_mean_read_hops": round(sum(s["mean_read_hops"] for s in mxs) / len(mxs), 3),
            "mx_naive_mean_read_hops": round(sum(s["naive_mean_read_hops"] for s in mxs) / len(mxs), 3),
            "mx_w13_band_local_frac": min(s["w13_band_local_frac"] for s in mxs),
            "mx_w2_half_local_frac": min(s["w2_half_local_frac"] for s in mxs),
            "mx_w2_home_bank_frac_min": min(s["w2_home_bank_frac"] for s in mxs),
            "mx_tiles_max_per_worker": max(s["tiles_max_per_worker"] for s in mxs),
            "mx_bytes_per_layer_chip": mxs[0]["bytes_per_layer"],
            "mcast_count": len(ctx["mcast"]), "mcast_chip_checks": ctx["mcast_checked"],
            "d2h_senders": len(ctx["d2h"]["senders"]), "d2h_fifo_kib": ctx["d2h"]["fifo_bytes"] // 1024,
            "negative_controls_caught": caught_n, "negative_controls_total": len(ctl), "selftest_clean_baseline": int(clean),
            "header_compiles": int(hdr_ok), "plan_sha256": psha[:16],
            "plan_bytes": os.path.getsize(ppath), "sensitivity": sens,
            "check_errors": {k: v[:5] for k, v in res.items() if v},
            "missed_controls": [n for n, c, _ in ctl if not c],
            "_decisions": {"worker_l1_size": lb["worker_l1_size"],
                           "kernel_config_ring_bytes": lb["kernel_config_ring_bytes"],
                           "l1_allocator_mode": ctx["plan"].allocator_mode,
                           "resident_ring_kib": ctx["plan"].res_ring_kib,
                           "aux_cell": list(ctx["aux"]), "io_chip_coord": ctx["d2h"]["io_chip_coord"]},
            "_inputs": meta["inputs"],
            "_notes": "KiB = 1024 B. Per role: used = static CBs + READY + D2H_CFG + the role's arena extent; alloc = "
                      "static CBs + every lockstep buffer incl. the whole ARENA. l1_peak_kb_max = max over roles of "
                      "max(used, alloc); l1_fit_margin_kb_min = worker_l1_size - that, min over roles (conservative: "
                      "the ARENA is rounded up to 1 KiB). Single LOCKSTEP arena holds every role's data at "
                      "planner offsets (landing buffers, token-record ring, rings) so they do not stack on every core; "
                      "READY and the D2HSocket config are their own lockstep buffers and are counted on every core. "
                      "Physical rows inferred by inverting tt-metal core_assignment.cpp against p05a's readers.",
            "t_s": round(time.time() - t0, 2),
        })
        log(f"GATE METRICS: " + json.dumps({k: m[k] for k in (
            "planner_ok", "landing_cells_free_all_chips", "aux_cell_never_reader", "l1_peak_kb_max", "cb_ids_max",
            "mcast_rects_legal", "l1_fit_margin_kb_min", "mx_page_consumer_map_ok")}))
    except Exception as e:
        m["error"] = f"{type(e).__name__}: {e}"
        m["traceback"] = traceback.format_exc()[-2000:]
        log(f"ERROR {m['error']}\n{m['traceback']}")
    json.dump(m, open(mpath, "w"), indent=1)
    log(f"metrics -> {mpath}")
    return 1 if ("error" in m and "l1_peak_kb_max" not in m) else 0     # exit 1 only if nothing was measured


if __name__ == "__main__":
    sys.exit(main())
