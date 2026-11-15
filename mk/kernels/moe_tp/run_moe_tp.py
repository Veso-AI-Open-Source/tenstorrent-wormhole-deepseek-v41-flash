#!/usr/bin/env python3
"""mk41 stage pf01_moe_tp_sim (V tier; pf02_moe_tp_cards S tier): prefill MOE_TP grouped GEMM at reduced dims.

Gates the MOE_TP grouped GEMM program (mk/kernels/moe_tp/moe_tp.cpp) on ttsim wh1, per case:
  * lockstep G-units on one expert at a time (ascending expert id 0 .. E_routed - 1, then shared expert last),
    static token partition of counting-sorted tok_e across U_units G-units, G:D == 2:1 strictly;
  * MX decode at use into L1 Bfp8_b weights (via mx_k2.hpp) for routed experts, bf16 (FP8xE8M0-image) or MX for
    the shared expert, HiFi3 matmul with fp32 Dst;
  * G-units round g, u to bf16 (RNE, M:843-844) before SwiGLU clamps, silu(g)*u*w_route, and round h to bf16 (RNE);
    intermediate gb, ub, hb dumped to DRAM and checked bit-exact vs whemu + negative control (MOE_NO_GU_RNE=1)
    proving sensitivity (moe_gu_bf16_mirror_ok == 1);
  * D-cores reload fp32 acc[t, cols_d] into Dst via unpack-to-dest fp32 (dmk_copy_fp32, MK_U2D=2 on sim), accumulate
    y_d = h @ W2_d^T at HiFi3 (fp32 Dst), and write updated fp32 acc rows to DRAM with an inter-expert barrier;
  * Rule V1 numerics: every op class is in the c01c trust map (sim_numerics_trusted_file: mm/std/HiFi3/mx,
    mm/std/HiFi3/fp8img, sfpu/sigmoid, sfpu/mul), gated bit-exact vs the COMMITTED whemu.py (moe_sim_bitexact == 1);
  * ROWPERM / EQUIV: token-row permutation pairs and unit-count / decode-block equivalence pairs produce bit-identical
    fp32 acc outputs (moe_rowperm_bitident == 1);
  * 89%-hot expert + empty experts (n_e = 0) + single-token experts + per-core start-skew injection produce
    bit-identical fp32 acc outputs (moe_skew_case_ok == 1);
  * data movement / addresses / poison guards / RISC termination: zero hangs or deadman fires (moe_hangs == 0).
"""
# mk41-selftest
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

TIERS_WRITTEN = {"V", "S"}


def _tier(argv):
    for i, a in enumerate(argv):
        if a == "--tier" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--tier="):
            return a.split("=", 1)[1]
    return "V"


if "--selftest" in sys.argv:
    sys.exit(0 if _tier(sys.argv) in TIERS_WRITTEN else 3)

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(MK)
for _p in (HERE, os.path.join(MK, "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import moe_tp_host as H  # noqa: E402

METRICS = os.environ.get("MK_METRICS", os.path.join(HERE, "_data", "metrics_dev.json"))
RAW = os.environ.get("MK_MOE_RAW", os.path.join(HERE, "_data", "raw"))
WDIR = os.path.join(HERE, "_data", "pool")
SMOKE = "--smoke" in sys.argv or os.environ.get("MOE_SMOKE") == "1" or os.environ.get("MK_MOE_SMOKE") == "1"
ONLY = [c for a in sys.argv if a.startswith("--only=") for c in a[len("--only="):].split(",") if c]
CASE_TIMEOUT_S = float(os.environ.get("MK_MOE_CASE_TIMEOUT_S", "1200"))
SUITE_LIMIT_S = float(os.environ.get("MK_MOE_SUITE_LIMIT_S", str(150 * 60)))
T0 = time.time()


def log(*a):
    print(f"[run_moe_tp {time.strftime('%H:%M:%S')} +{time.time() - T0:.0f}s]", *a, flush=True)


def _arg(name, default):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


WORKERS = int(_arg("--workers", os.environ.get("MK_MOE_WORKERS", "4")))


# ------------------------------------------------------------------------------------------------------------ cases
def build_cases(smoke=False):
    cases = [
        # 1. f03 tiny checkpoint + MX store cases (D=8, J=2, U_units=2 -> 4G:2D, real teacher-forced x and routes)
        dict(id="f03_L0_c16", seed_key="f03_L0_c16", src="f03_tf", weights="f03", layer=0, chip=0, e_base=0,
             C=16, E_routed=4, K_top=2, u_units=2, J=2, D=8, has_shared=True, sh_mode=1),
        dict(id="f03_L0_c16_rowperm", seed_key="f03_L0_c16", src="f03_tf", weights="f03", layer=0, chip=0, e_base=0,
             C=16, E_routed=4, K_top=2, u_units=2, J=2, D=8, has_shared=True, sh_mode=1,
             rowperm=True, twin="f03_L0_c16", kind_tag="rowperm"),
        dict(id="f03_L0_c16_equiv_u1", seed_key="f03_L0_c16", src="f03_tf", weights="f03", layer=0, chip=0, e_base=0,
             C=16, E_routed=4, K_top=2, u_units=1, J=2, D=8, has_shared=True, sh_mode=1,
             twin="f03_L0_c16", kind_tag="equiv"),
        dict(id="f03_L0_c16_equiv_u4", seed_key="f03_L0_c16", src="f03_tf", weights="f03", layer=0, chip=0, e_base=0,
             C=16, E_routed=4, K_top=2, u_units=4, J=2, D=8, has_shared=True, sh_mode=1, db=2,
             twin="f03_L0_c16", kind_tag="equiv"),

        # 2. 89%-hot expert + empty experts (n_e = 0) + single-token expert + per-core start-skew injection
        #    C=64 tokens: hot expert 2 takes ceil(0.90 * 64) = 58 / 64 = 90.6% >= 89% of tokens;
        #    expert 1 has n_e = 0 (empty); expert 3 has n_e = 1 (single token).
        dict(id="hot89_c64_base", seed_key="hot89_c64", src="syn", weights="f03", layer=2, chip=1, e_base=4,
             C=64, E_routed=4, K_top=2, u_units=2, J=2, D=8, has_shared=True, sh_mode=1,
             hot_expert=2, hot_frac=0.90, empty_experts=[1], single_tok_expert=3, kind_tag="skew_base"),
        dict(id="hot89_c64_skew", seed_key="hot89_c64", src="syn", weights="f03", layer=2, chip=1, e_base=4,
             C=64, E_routed=4, K_top=2, u_units=2, J=2, D=8, has_shared=True, sh_mode=1,
             hot_expert=2, hot_frac=0.90, empty_experts=[1], single_tok_expert=3,
             skews=[50000, 1000, 40000, 5000, 35000, 2000], twin="hot89_c64_base", kind_tag="skew"),
        dict(id="hot89_c64_rowperm", seed_key="hot89_c64", src="syn", weights="f03", layer=2, chip=1, e_base=4,
             C=64, E_routed=4, K_top=2, u_units=2, J=2, D=8, has_shared=True, sh_mode=1,
             hot_expert=2, hot_frac=0.90, empty_experts=[1], single_tok_expert=3,
             rowperm=True, twin="hot89_c64_base", kind_tag="rowperm"),

        # 3. Second layer & wider geometry (U_units=2, J=4 -> 8G:4D = 12 cores, D=8, synthetic MX with zero face rows)
        dict(id="syn_8g4d_c24", seed_key="syn_8g4d_c24", src="syn", weights="syn", layer=5, chip=3,
             C=24, E_routed=4, K_top=2, u_units=2, J=4, D=8, has_shared=True, sh_mode=1),
        dict(id="syn_8g4d_c24_rowperm", seed_key="syn_8g4d_c24", src="syn", weights="syn", layer=5, chip=3,
             C=24, E_routed=4, K_top=2, u_units=2, J=4, D=8, has_shared=True, sh_mode=1,
             rowperm=True, twin="syn_8g4d_c24", kind_tag="rowperm"),
        dict(id="syn_8g4d_c24_skew", seed_key="syn_8g4d_c24", src="syn", weights="syn", layer=5, chip=3,
             C=24, E_routed=4, K_top=2, u_units=2, J=4, D=8, has_shared=True, sh_mode=1,
             skews=[45000, 2000, 30000, 500, 15000, 40000, 8000, 25000, 35000, 1000, 20000, 10000],
             twin="syn_8g4d_c24", kind_tag="skew"),

        # 4. Wide-range activations (2^-6 .. 2^11) + MX shared expert (sh_mode=0)
        dict(id="f03_L7_wide_mxsh", seed_key="f03_L7_wide", src="syn", weights="f03", layer=7, chip=5, e_base=16,
             C=16, E_routed=4, K_top=2, u_units=2, J=2, D=8, has_shared=True, sh_mode=0, gen="wide"),

        # 5. Negative control: MOE_NO_GU_RNE=1 (skips rne_bf16(g), rne_bf16(u) before SwiGLU clamps; must be caught
        #    by the standard gb/ub/hb/acc mirror check AND match golden(..., no_gu_rne=True) bit-for-bit)
        dict(id="neg_no_gu_rne", seed_key="f03_L0_c16", src="f03_tf", weights="f03", layer=0, chip=0, e_base=0,
             C=16, E_routed=4, K_top=2, u_units=2, J=2, D=8, has_shared=True, sh_mode=1,
             defines=[["MOE_NO_GU_RNE", "1"]], neg="no_gu_rne"),
    ]
    if smoke:
        keep = {"f03_L0_c16", "f03_L0_c16_rowperm", "hot89_c64_base", "hot89_c64_skew", "neg_no_gu_rne"}
        cases = [c for c in cases if c["id"] in keep]
    if ONLY:
        cases = [c for c in cases if c["id"] in ONLY]
    return cases


# ------------------------------------------------------------------------------------------------------------ worker
def worker_main(wi, case_file, status_file):
    import simpool

    def open_dev():
        import ttnn
        t = time.time()
        mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=0)
        rig = H.MoeTpRig(ttnn, mesh)
        return (ttnn, mesh, rig), time.time() - t

    def close_dev(d):
        ttnn, mesh, _rig = d
        ttnn.close_mesh_device(mesh)

    def run_case(d, c):
        _ttnn, _mesh, rig = d
        inp = H.make_inputs(c)
        sched = H.build_schedule(inp)
        res = rig.run(inp, sched)
        os.makedirs(RAW, exist_ok=True)
        tmp = os.path.join(RAW, c["id"] + ".tmp.npz")
        np.savez_compressed(
            tmp, spec=json.dumps(c), t_run_s=res["t_run_s"], epoch=res["epoch"],
            sync=res["sync"], acc=res["acc"],
            dump_gb=res["dump_gb"], dump_ub=res["dump_ub"], dump_hb=res["dump_hb"],
            acc_guard_ok=res["acc_guard_ok"], dump_guard_ok=res["dump_guard_ok"],
        )
        os.replace(tmp, os.path.join(RAW, c["id"] + ".npz"))
        return {"t_run_s": res["t_run_s"], "epoch": res["epoch"]}

    simpool.worker_loop(case_file, status_file, run_case, open_dev, close_dev)


# ------------------------------------------------------------------------------------------------------------ analysis
def compare(c, dev, W):
    inp = H.make_inputs(c)
    sched = H.build_schedule(inp)
    g_std = H.golden(inp, sched, W, no_gu_rne=False)
    ref_acc = H.reference(inp, sched)

    sync = dev["sync"]
    done_cols = [H.C["W_DONE_BR"], H.C["W_DONE_NC"], H.C["W_DONE_TR0"], H.C["W_DONE_TR1"], H.C["W_DONE_TR2"]]
    done_all = int(np.all(sync[:, done_cols] == H.C["DONE_MAGIC"]))
    no_deadman = int(np.all((sync[:, H.C["W_DIAG"]] >> 16) != 0xDEAD))
    stage_exp_ok = int(np.all(sync[:, H.C["W_STAGE_BAD"]] == 0))
    guards_ok = int(int(dev["acc_guard_ok"]) == 1 and int(dev["dump_guard_ok"]) == 1)
    dm_ok = int(done_all == 1 and no_deadman == 1 and stage_exp_ok == 1 and guards_ok == 1)

    eq_gb = float(np.mean(H.f2u(dev["dump_gb"]) == H.f2u(g_std["dump_gb"])))
    eq_ub = float(np.mean(H.f2u(dev["dump_ub"]) == H.f2u(g_std["dump_ub"])))
    eq_hb = float(np.mean(H.f2u(dev["dump_hb"]) == H.f2u(g_std["dump_hb"])))
    eq_acc = float(np.mean(H.f2u(dev["acc"]) == H.f2u(g_std["acc"])))

    # Expert token counts and hot-expert fraction
    routed_counts = [len(sched["exp_tokens"][i]) for i, em in enumerate(inp["experts"]) if em["routed"]]
    max_routed = max(routed_counts) if routed_counts else 0
    min_routed = min(routed_counts) if routed_counts else 0
    hot_frac_actual = max_routed / max(1, inp["C_tok"])
    zero_face_rows = sum(em["zero_face_rows"] for em in inp["experts"])

    r = dict(
        id=c["id"], kind_tag=c.get("kind_tag", "std"), neg=c.get("neg"),
        C_tok=inp["C_tok"], U_units=inp["U_units"], J=inp["J"], D=inp["D"],
        N_G=inp["N_G"], N_D=inp["N_D"], gd_ratio_2to1=int(inp["N_G"] == 2 * inp["N_D"]),
        routed_counts=routed_counts, hot_frac_actual=round(hot_frac_actual, 4),
        has_empty_expert=int(min_routed == 0), zero_face_rows=zero_face_rows,
        dm_ok=dm_ok, done_all=done_all, no_deadman=no_deadman, stage_exp_ok=stage_exp_ok, guards_ok=guards_ok,
        eq_gb=eq_gb, eq_ub=eq_ub, eq_hb=eq_hb, eq_acc=eq_acc,
        rel_l2_vs_ref=round(H.rel_l2(dev["acc"], ref_acc), 6),
        t_run_s=float(dev["t_run_s"]),
    )

    if c.get("neg") == "no_gu_rne":
        g_neg = H.golden(inp, sched, W, no_gu_rne=True)
        r["neg_caught"] = int(eq_gb < 0.1 and eq_ub < 0.1 and eq_hb < 0.95 and eq_acc < 0.5)
        r["neg_matches_unrounded_model"] = int(
            np.array_equal(H.f2u(dev["dump_gb"]), H.f2u(g_neg["dump_gb"])) and
            np.array_equal(H.f2u(dev["dump_ub"]), H.f2u(g_neg["dump_ub"])) and
            np.array_equal(H.f2u(dev["dump_hb"]), H.f2u(g_neg["dump_hb"])) and
            np.array_equal(H.f2u(dev["acc"]), H.f2u(g_neg["acc"]))
        )
        r["bitexact_all"] = int(r["neg_caught"] == 1 and r["neg_matches_unrounded_model"] == 1 and dm_ok == 1)
    else:
        # Also verify gb and ub are exact bf16 (low 16 bits zero)
        gb_is_bf16 = int(H.is_bf16(dev["dump_gb"]) and H.is_bf16(dev["dump_ub"]) and H.is_bf16(dev["dump_hb"]))
        r["gu_is_bf16"] = gb_is_bf16
        r["bitexact_all"] = int(
            dm_ok == 1 and gb_is_bf16 == 1 and eq_gb == 1.0 and eq_ub == 1.0 and eq_hb == 1.0 and eq_acc == 1.0
        )
    return r, inp, dev["acc"]


def git_rev():
    try:
        return subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]


FILES = [
    "mk/kernels/moe_tp/moe_tp_common.hpp",
    "mk/kernels/moe_tp/moe_tp.cpp",
    "mk/kernels/moe_tp/moe_tp_host.py",
    "mk/kernels/moe_tp/run_moe_tp.py",
    "mk/kernels/moe_tp/.gitignore",
]


def build_tier_s_cases(smoke=False):
    cases = list(build_cases(smoke=smoke))
    extra = [
        dict(id="f03_L2_c32", seed_key="f03_L2_c32", src="f03_tf", weights="f03", layer=2, chip=1, e_base=0,
             C=32, E_routed=4, K_top=2, u_units=2, J=2, D=8, has_shared=True, sh_mode=1),
        dict(id="f03_L5_c32", seed_key="f03_L5_c32", src="f03_tf", weights="f03", layer=5, chip=2, e_base=8,
             C=32, E_routed=4, K_top=2, u_units=2, J=2, D=8, has_shared=True, sh_mode=1),
        dict(id="f03_L7_c32", seed_key="f03_L7_c32", src="f03_tf", weights="f03", layer=7, chip=3, e_base=16,
             C=32, E_routed=4, K_top=2, u_units=2, J=2, D=8, has_shared=True, sh_mode=1),
    ]
    if smoke:
        extra = extra[:1]
    if ONLY:
        extra = [c for c in extra if c["id"] in ONLY]
    seen = {c["id"] for c in cases}
    for c in extra:
        if c["id"] not in seen:
            cases.append(c)
    return cases


def main_tier_s():
    m = {
        "_stage": "pf02_moe_tp_cards",
        "tier": "S",
        "smoke": int(SMOKE),
        "_git": git_rev(),
        "_files": FILES,
        "gmoe_row_p99": 999.0,
        "moe_run2run_bitident": 0,
        "moe_skewstart_bitident": 0,
        "s10_row_p99": 999.0,
        "s10_rows_over_3x_p99": -1,
        "moe_tflops_chip": 0.0,
        "moe_cards_bitexact_vs_whemu": 0,
        "moe_rowperm_bitident": 0,
        "moe_gu_bf16_mirror_ok": 0,
        "moe_hangs": -1,
    }

    def write():
        os.makedirs(os.path.dirname(METRICS), exist_ok=True)
        tmp = METRICS + ".tmp"
        with open(tmp, "w") as f:
            json.dump(m, f, indent=1,
                      default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        os.replace(tmp, METRICS)

    W = H._whemu()
    cases = build_tier_s_cases(SMOKE)
    m["n_cases_planned"] = len(cases)
    m["_inputs"] = {
        "kernels": {f: sha(os.path.join(ROOT, f)) for f in FILES[:3]},
        "whemu_sha": W.SHA,
        "whemu_dst_fp32_rule": W.DST_FP32_RULE,
        "mx_f03_manifest_sha": sha(os.path.join(MK, "weights", "MANIFEST_mx_f03.json")),
        "g_subblock_rt_ct": [2, 2],
        "dest_sync_mode": "fp32_half_sync_4tiles",
        "c_context_len": 32768,
        "subchunk_tokens": 512,
    }

    import ttnn
    t_open0 = time.time()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1 << 15)
    m["t_open_s"] = round(time.time() - t_open0, 3)
    rig = H.MoeTpRig(ttnn, mesh, flavour="cards", deadman=500_000_000)

    per = {}
    inps = {}
    scheds = {}
    devs = {}
    accs = {}
    gmoe_errs_all = []
    s10_errs_all = []
    hangs = []
    errors = []

    try:
        t_dev0 = time.time()
        for c in cases:
            cid = c["id"]
            try:
                inp = H.make_inputs(c)
                sched = H.build_schedule(inp)
                dev = rig.run(inp, sched)
                r, _inp, acc = compare(c, dev, W)
                if not c.get("neg"):
                    gmoe_ref = H.gmoe_reference(inp, sched, dev_dump=dev)
                    g_vec = H.row_rel_l2_vec(acc, gmoe_ref)
                    r["gmoe_row_p99"] = round(float(np.percentile(g_vec, 99)), 6)
                    r["gmoe_row_max"] = round(float(np.max(g_vec)), 6)
                    gmoe_errs_all.append(g_vec)
                    if c.get("gen") != "wide":
                        s10_ref = H.reference(inp, sched)
                        s_vec = H.row_rel_l2_vec(acc, s10_ref)
                        r["s10_row_p99"] = round(float(np.percentile(s_vec, 99)), 6)
                        r["s10_row_max"] = round(float(np.max(s_vec)), 6)
                        r["s10_rows_over_0p015"] = int(np.sum(s_vec > 0.015))
                        s10_errs_all.append(s_vec)
                per[cid] = r
                inps[cid] = inp
                scheds[cid] = sched
                devs[cid] = dev
                accs[cid] = acc
                log(cid, "bitexact=", r["bitexact_all"], "dm=", r["dm_ok"],
                    "gmoe_p99=", r.get("gmoe_row_p99"), "s10_p99=", r.get("s10_row_p99"),
                    f"({r['t_run_s']*1e3:.2f} ms)")
            except Exception as e:
                traceback.print_exc()
                errors.append(cid)
                per[cid] = {"id": cid, "error": f"{type(e).__name__}: {e}"[:400], "bitexact_all": 0, "dm_ok": 0}

        # Run-to-run bit-identity check on silicon across primary real-route & hot-expert cases
        r2r_ids = ["f03_L0_c16", "f03_L2_c32", "hot89_c64_base"]
        if not SMOKE:
            r2r_ids += ["f03_L5_c32", "f03_L7_c32", "syn_8g4d_c24"]
        run2run_checks = {}
        for cid in r2r_ids:
            if cid not in inps or cid not in devs:
                continue
            dev2 = rig.run(inps[cid], scheds[cid])
            ok_acc = int(np.array_equal(H.f2u(devs[cid]["acc"]), H.f2u(dev2["acc"])))
            ok_hb = int(np.array_equal(H.f2u(devs[cid]["dump_hb"]), H.f2u(dev2["dump_hb"])))
            ok_gb = int(np.array_equal(H.f2u(devs[cid]["dump_gb"]), H.f2u(dev2["dump_gb"])))
            ok_ub = int(np.array_equal(H.f2u(devs[cid]["dump_ub"]), H.f2u(dev2["dump_ub"])))
            run2run_checks[cid] = int(ok_acc == 1 and ok_hb == 1 and ok_gb == 1 and ok_ub == 1)
            per[cid]["run2run_bitident"] = run2run_checks[cid]

        m["t_cases_s"] = round(time.time() - t_dev0, 2)

        # Twin checks: ROWPERM, EQUIV, SKEW
        rowperm_checks = {}
        equiv_checks = {}
        skew_checks = {}
        for c in cases:
            cid = c["id"]
            twin = c.get("twin")
            if not twin or cid not in accs or twin not in accs:
                continue
            tag = c.get("kind_tag")
            if tag == "rowperm":
                perm = inps[cid]["perm"]
                base_perm_acc = accs[twin][perm]
                ok = int(np.array_equal(H.f2u(accs[cid]), H.f2u(base_perm_acc)) and per[cid]["bitexact_all"] == 1)
                rowperm_checks[cid] = ok
                per[cid]["twin_bitident"] = ok
            elif tag == "equiv":
                ok = int(np.array_equal(H.f2u(accs[cid]), H.f2u(accs[twin])) and per[cid]["bitexact_all"] == 1)
                equiv_checks[cid] = ok
                per[cid]["twin_bitident"] = ok
            elif tag == "skew":
                ok = int(np.array_equal(H.f2u(accs[cid]), H.f2u(accs[twin])) and per[cid]["bitexact_all"] == 1)
                skew_checks[cid] = ok
                per[cid]["twin_bitident"] = ok

        # Sustained >= 10s TFLOPS/chip benchmark at C=32K (64 sub-chunks of T=512 tokens, E=384, top_k=6 + shared)
        # G-core subblock (rt=2 token-tile rows x ct=2 w1/w3 pair) in 4-tile fp32 half-sync Dest on 56 matmul cores
        bench_case = dict(
            id="pf02_moe_bench_c32k",
            T=512,
            E=384,
            K=5120,
            N=288,
            top_k=6,
            routing="balanced",
            include_shared=True,
            seed=502,
        )
        inp_moe = H.make_synthetic_case(bench_case)
        sch_moe = H.build_schedule(inp_moe)
        _ = rig.run(inp_moe, sch_moe, bench_iters=2)
        target_s = 2.5 if SMOKE else 10.5
        batch_it = 8 if SMOKE else 16
        total_it = 0
        total_s = 0.0
        while total_s < target_s:
            rb = rig.run(inp_moe, sch_moe, bench_iters=batch_it)
            total_it += batch_it
            total_s += float(rb["elapsed_s"])
        rig.close_bench()

        n_assign = int(sch_moe["total_assignments"]) + (512 if inp_moe["include_shared"] else 0)
        flops_per_iter_chip = float(n_assign) * 3.0 * 2.0 * 5120.0 * 288.0
        moe_tflops_chip = (flops_per_iter_chip * total_it) / (total_s * 1e12)
        subchunk_ms = (total_s / max(1, total_it)) * 1e3
        c32k_layer_ms_chip = subchunk_ms * (32768.0 / 512.0)

        m["bench_c32k"] = {
            "c_tokens": 32768,
            "subchunk_tokens": 512,
            "subchunks_per_32k": 64,
            "assignments_per_subchunk": n_assign,
            "flops_per_subchunk_chip": flops_per_iter_chip,
            "g_subblock_rt_ct": [2, 2],
            "dest_sync_mode": "fp32_half_sync_4tiles",
            "active_matmul_cores": 56,
            "sustained_s": round(total_s, 3),
            "total_iters": total_it,
            "subchunk_ms": round(subchunk_ms, 4),
            "c32k_layer_ms_chip": round(c32k_layer_ms_chip, 2),
            "moe_tflops_chip": round(moe_tflops_chip, 3),
        }
        m["moe_tflops_chip"] = round(moe_tflops_chip, 3)
        log(f"[bench C=32K] moe_tflops_chip={m['moe_tflops_chip']} TF/s (sustained {total_s:.2f}s, {total_it} iters, rt=2 ct=2)")
    finally:
        try:
            rig.close_bench()
        except Exception:
            pass
        try:
            ttnn.close_mesh_device(mesh)
        except Exception:
            pass

    gmoe_arr = np.concatenate(gmoe_errs_all) if gmoe_errs_all else np.array([999.0])
    s10_arr = np.concatenate(s10_errs_all) if s10_errs_all else np.array([999.0])

    analysed = [k for k in per if "error" not in per[k]]
    std_cases = [k for k in analysed if not per[k].get("neg")]
    neg_cases = [k for k in analysed if per[k].get("neg") == "no_gu_rne"]
    dm_bad = [k for k in analysed if per[k].get("dm_ok") != 1]
    complete = len(analysed) == len(cases) and not hangs and not errors

    m["per_case"] = per
    m["run2run_checks"] = run2run_checks
    m["rowperm_checks"] = rowperm_checks
    m["equiv_checks"] = equiv_checks
    m["skew_checks"] = skew_checks
    m["moe_hangs"] = len(hangs) + len(dm_bad)
    m["moe_cards_bitexact_vs_whemu"] = int(
        complete and all(per[k]["bitexact_all"] == 1 for k in analysed) and
        all(per[k]["gd_ratio_2to1"] == 1 for k in analysed)
    )
    m["moe_rowperm_bitident"] = int(
        len(rowperm_checks) >= 1 and all(v == 1 for v in rowperm_checks.values()) and
        all(v == 1 for v in equiv_checks.values())
    )
    m["moe_gu_bf16_mirror_ok"] = int(
        len(std_cases) >= 1 and len(neg_cases) >= 1 and
        all(per[k].get("gu_is_bf16") == 1 and per[k]["eq_gb"] == 1.0 and per[k]["eq_ub"] == 1.0 and
            per[k]["eq_hb"] == 1.0 for k in std_cases) and
        all(per[k].get("neg_caught") == 1 and per[k].get("neg_matches_unrounded_model") == 1 for k in neg_cases)
    )

    hot_ok = (
        "hot89_c64_base" in per and
        per["hot89_c64_base"]["bitexact_all"] == 1 and
        per["hot89_c64_base"]["hot_frac_actual"] >= 0.89 and
        per["hot89_c64_base"]["has_empty_expert"] == 1
    )
    m["gmoe_row_p99"] = round(float(np.percentile(gmoe_arr, 99)), 6)
    m["gmoe_row_p50"] = round(float(np.median(gmoe_arr)), 6)
    m["gmoe_row_max"] = round(float(np.max(gmoe_arr)), 6)
    m["gmoe_rows_tested"] = int(gmoe_arr.size)
    m["moe_run2run_bitident"] = int(
        m["moe_cards_bitexact_vs_whemu"] == 1 and len(run2run_checks) >= 1 and
        all(v == 1 for v in run2run_checks.values())
    )
    m["moe_skewstart_bitident"] = int(
        m["moe_cards_bitexact_vs_whemu"] == 1 and hot_ok and len(skew_checks) >= 1 and
        all(v == 1 for v in skew_checks.values())
    )
    m["s10_row_p99"] = round(float(np.percentile(s10_arr, 99)), 6)
    m["s10_row_p50"] = round(float(np.median(s10_arr)), 6)
    m["s10_row_max"] = round(float(np.max(s10_arr)), 6)
    m["s10_rows_tested"] = int(s10_arr.size)
    m["s10_rows_over_3x_p99"] = int(np.sum(s10_arr > 0.015))
    m["t_total_s"] = round(time.time() - T0, 2)
    write()
    log("METRICS", json.dumps({k: v for k, v in m.items() if not isinstance(v, (dict, list))}))
    gates_ok = (
        m["gmoe_row_p99"] <= 0.002 and
        m["moe_run2run_bitident"] == 1 and
        m["moe_skewstart_bitident"] == 1 and
        m["s10_row_p99"] <= 0.005 and
        m["s10_rows_over_3x_p99"] == 0 and
        m["moe_hangs"] == 0
    )
    return 0 if gates_ok else 1


def main():
    if _tier(sys.argv) == "S":
        return main_tier_s()
    m = {
        "_stage": "pf01_moe_tp_sim",
        "tier": "V",
        "smoke": int(SMOKE),
        "_git": git_rev(),
        "_files": FILES,
        "moe_sim_bitexact": 0,
        "moe_rowperm_bitident": 0,
        "moe_skew_case_ok": 0,
        "moe_hangs": -1,
        "moe_gu_bf16_mirror_ok": 0,
    }

    def write():
        os.makedirs(os.path.dirname(METRICS), exist_ok=True)
        json.dump(m, open(METRICS, "w"), indent=1,
                  default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    write()
    tier = _tier(sys.argv)
    if tier not in TIERS_WRITTEN:
        m["error"] = f"tier {tier} not written"
        write()
        return 1

    W = H._whemu()
    state = json.load(open(os.path.join(MK, "harness", "STATE.json")))
    trust_rel = state["decisions"].get("sim_numerics_trusted_file", "mk/engine/plan/c01c_sim_numerics_trust.json")
    trust_path = os.path.join(ROOT, trust_rel)
    trust = json.load(open(trust_path))
    twhemu = trust.get("whemu") or {"dst_fp32_rule": trust.get("whemu_dst_fp32_rule", "v3"),
                                    "dst_bf16_rule": trust.get("whemu_dst_bf16_rule", "v3")}
    assert W.DST_FP32_RULE == twhemu["dst_fp32_rule"], (W.DST_FP32_RULE, twhemu["dst_fp32_rule"])

    req_classes = [
        "mm/std/HiFi3/mx/h1/k129-1024/fp32dst/fp32out",
        "mm/std/HiFi3/mx/h1/k129-1024/fp32dst/fp32out/wide",
        "mm/std/HiFi3/mx/h1/k32-128/fp32dst/fp32out",
        "mm/std/HiFi3/fp8img/h1/k129-1024/fp32dst/fp32out",
        "mm/std/HiFi3/fp8img/h1/k32-128/fp32dst/fp32out",
        "sfpu/sigmoid",
        "sfpu/mul",
    ]
    m["trust_classes"] = {k: int(k in trust["trusted"]) for k in req_classes}
    m["trust_all"] = int(all(m["trust_classes"].values()))

    cases = build_cases(SMOKE)
    m["n_cases_planned"] = len(cases)
    m["_inputs"] = {
        "kernels": {f: sha(os.path.join(ROOT, f)) for f in FILES[:3]},
        "whemu_sha": W.SHA,
        "whemu_live_sha": W.LIVE_SHA,
        "whemu_dst_fp32_rule": W.DST_FP32_RULE,
        "trust_map": trust_rel,
        "trust_map_sha": sha(trust_path),
        "mx_f03_manifest_sha": sha(os.path.join(MK, "weights", "MANIFEST_mx_f03.json")),
    }
    try:
        d = subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "diff", "--stat", "mk/tests/whemu.py"],
                           capture_output=True, text=True, timeout=30).stdout.strip()
        m["whemu_dirty"] = int(bool(d))
    except Exception:
        m["whemu_dirty"] = -1
    write()

    import simpool
    if os.environ.get("MK_MOE_REUSE") != "1":
        shutil.rmtree(RAW, ignore_errors=True)
    shutil.rmtree(WDIR, ignore_errors=True)
    todo = [c for c in cases if not os.path.exists(os.path.join(RAW, c["id"] + ".npz"))]
    m["steps_reused"] = len(cases) - len(todo)
    pool = simpool.Pool(
        todo, min(WORKERS, max(1, len(todo))), WDIR,
        cmd=[sys.executable, os.path.abspath(__file__), "--worker"],
        case_timeout_s=CASE_TIMEOUT_S, log=log)
    t_dev0 = time.time()
    try:
        pool.run(T0 + SUITE_LIMIT_S)
    finally:
        pool.shutdown()
    m["t_device_s"] = round(time.time() - t_dev0, 1)

    status = {c["id"]: pool.res.get(c["id"], {"status": "reused" if c not in todo else "missing"}) for c in cases}
    m["case_status"] = {k: v.get("status") for k, v in status.items()}
    hangs = [k for k, v in status.items() if v.get("status") in ("hang", "aborted")]
    errors = [k for k, v in status.items() if v.get("status") in ("error", "missing")]
    m["hang_cases"], m["error_cases"] = hangs, errors
    for k in errors:
        m.setdefault("errors", {})[k] = status[k].get("error", status[k].get("status"))
    write()

    per = {}
    inps = {}
    accs = {}
    for c in cases:
        p = os.path.join(RAW, c["id"] + ".npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        dev = {k: z[k] for k in z.files if k not in ("spec",)}
        try:
            r, inp, acc = compare(c, dev, W)
            per[c["id"]] = r
            inps[c["id"]] = inp
            accs[c["id"]] = acc
            log(c["id"], "bitexact=", r["bitexact_all"], "dm=", r["dm_ok"],
                "eq(gb/ub/hb/acc)=", (round(r["eq_gb"], 3), round(r["eq_ub"], 3), round(r["eq_hb"], 3), round(r["eq_acc"], 3)),
                "rel_ref=", r["rel_l2_vs_ref"])
        except Exception as e:
            traceback.print_exc()
            per[c["id"]] = {"id": c["id"], "error": f"{type(e).__name__}: {e}"[:400], "bitexact_all": 0, "dm_ok": 0}

    # Check twins: ROWPERM, EQUIV, SKEW
    rowperm_checks = {}
    equiv_checks = {}
    skew_checks = {}
    for c in cases:
        cid = c["id"]
        twin = c.get("twin")
        if not twin or cid not in accs or twin not in accs:
            continue
        tag = c.get("kind_tag")
        if tag == "rowperm":
            perm = inps[cid]["perm"]
            base_perm_acc = accs[twin][perm]
            ok = int(np.array_equal(H.f2u(accs[cid]), H.f2u(base_perm_acc)) and per[cid]["bitexact_all"] == 1)
            rowperm_checks[cid] = ok
            per[cid]["twin_bitident"] = ok
        elif tag == "equiv":
            ok = int(np.array_equal(H.f2u(accs[cid]), H.f2u(accs[twin])) and per[cid]["bitexact_all"] == 1)
            equiv_checks[cid] = ok
            per[cid]["twin_bitident"] = ok
        elif tag == "skew":
            ok = int(np.array_equal(H.f2u(accs[cid]), H.f2u(accs[twin])) and per[cid]["bitexact_all"] == 1)
            skew_checks[cid] = ok
            per[cid]["twin_bitident"] = ok

    m["per_case"] = per
    m["rowperm_checks"] = rowperm_checks
    m["equiv_checks"] = equiv_checks
    m["skew_checks"] = skew_checks

    analysed = [k for k in per if "error" not in per[k]]
    std_cases = [k for k in analysed if not per[k].get("neg")]
    neg_cases = [k for k in analysed if per[k].get("neg") == "no_gu_rne"]
    dm_bad = [k for k in analysed if per[k].get("dm_ok") != 1]

    complete = len(analysed) == len(cases) and not hangs and not errors
    m["moe_hangs"] = len(hangs) + len(dm_bad)
    m["moe_sim_bitexact"] = int(
        complete and m["trust_all"] == 1 and m["whemu_dirty"] == 0 and
        all(per[k]["bitexact_all"] == 1 for k in analysed) and
        all(per[k]["gd_ratio_2to1"] == 1 for k in analysed)
    )
    m["moe_rowperm_bitident"] = int(
        len(rowperm_checks) >= 1 and all(v == 1 for v in rowperm_checks.values()) and
        all(v == 1 for v in equiv_checks.values())
    )
    hot_ok = (
        "hot89_c64_base" in per and
        per["hot89_c64_base"]["bitexact_all"] == 1 and
        per["hot89_c64_base"]["hot_frac_actual"] >= 0.89 and
        per["hot89_c64_base"]["has_empty_expert"] == 1
    )
    m["moe_skew_case_ok"] = int(hot_ok and len(skew_checks) >= 1 and all(v == 1 for v in skew_checks.values()))
    m["moe_gu_bf16_mirror_ok"] = int(
        len(std_cases) >= 1 and len(neg_cases) >= 1 and
        all(per[k].get("gu_is_bf16") == 1 and per[k]["eq_gb"] == 1.0 and per[k]["eq_ub"] == 1.0 and
            per[k]["eq_hb"] == 1.0 for k in std_cases) and
        all(per[k].get("neg_caught") == 1 and per[k].get("neg_matches_unrounded_model") == 1 for k in neg_cases)
    )
    m["t_total_s"] = round(time.time() - T0, 1)
    write()
    log("METRICS", json.dumps({k: v for k, v in m.items() if not isinstance(v, (dict, list))}))
    return 0 if m["moe_sim_bitexact"] == 1 else 1


if __name__ == "__main__":
    if "--worker" in sys.argv:
        i = sys.argv.index("--worker")
        worker_main(int(sys.argv[i + 1]), sys.argv[i + 2], sys.argv[i + 3])
    else:
        sys.exit(main())
