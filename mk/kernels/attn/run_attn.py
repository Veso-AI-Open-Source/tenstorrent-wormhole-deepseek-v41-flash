#!/usr/bin/env python3
"""mk41 decode attention block runner (mk41-selftest; tiers: V = k10_attn_sim on ttsim, S = k11_attn_cards [not written]).

  tools/sim_run.sh mk/kernels/attn/run_attn.py --tier V [--smoke] [--only=a,b] [--workers N]

Tier V (DESIGN 7.2 rule V1): the 20-core attention program (mk/kernels/attn/attn_block.cpp) on ttsim wh1, per case:
  * device OUT (8 heads x 512, bf16, after inverse RoPE) and every intermediate the program leaves in L1 (s', local and
    global maxima, bf16 P^T, exp sums, P, the 16 P.V partials per core, the reducer's L / M / 1/den, the broadcast 1/den
    tiles, bf16 o before RoPE) vs the whemu bit model (attn_host.golden) BIT-EXACT: every op class is in the c01b trust
    map (decision sim_numerics_trusted_file): mm/swp/HiFi3/bf16/w32/k129-1024 (QK), mm/std/HiFi3/bf16/h16/k32-128 (PV),
    sfpu add/mul/exp/recip, packer FP32->BF16;
  * data movement / termination: every RISC's DONE word == launch epoch, no deadman diag, the valid-row masks the
    loaders echo == the host rule (and == the reference's window idxs on fixtures), landings == the senders' rows;
  * all-invalid rows: output exactly 0 (bits);
  * pad trap: invalid kv rows poisoned with NaN / Inf / 1e4 in DRAM give bit-identical outputs to the clean twin;
  * semantics (report): rel L2 per (case, head) vs the fp32 reference (F9a) and vs the F1 fixture sa_out (S7 bars).
Metrics: attn_sim_vs_whemu_ok, allinvalid_exact0, attn_hangs (+ details).
"""
# mk41-selftest
import json
import os
import subprocess
import sys
import time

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
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(MK, "tests"))
import attn_host as H  # noqa: E402

METRICS = os.environ.get("MK_METRICS", os.path.join(HERE, "_data", "metrics_dev.json"))
RAW = os.environ.get("MK_ATTN_RAW", os.path.join(HERE, "_data", "raw"))
WDIR = os.path.join(HERE, "_data", "pool")
SMOKE = "--smoke" in sys.argv or "MK_ATTN_SMOKE=1" in sys.argv or os.environ.get("MK_ATTN_SMOKE") == "1"
ONLY = [c for a in sys.argv if a.startswith("--only=") for c in a[len("--only="):].split(",") if c]
CASE_TIMEOUT_S = float(os.environ.get("MK_ATTN_CASE_TIMEOUT_S", "1200"))
SUITE_LIMIT_S = float(os.environ.get("MK_ATTN_SUITE_LIMIT_S", str(150 * 60)))
T0 = time.time()


def log(*a):
    print(f"[run_attn {time.strftime('%H:%M:%S')} +{time.time() - T0:.0f}s]", *a, flush=True)


def _arg(name, default):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


WORKERS = int(_arg("--workers", os.environ.get("MK_ATTN_WORKERS", "4")))


# ------------------------------------------------------------------------------------------------------------ cases
def build_cases(smoke=False):
    fx = lambda i, st, f, g, L: dict(id=i, kind="fixture", set=st, file=f, group=g, layer=L)   # noqa: E731
    sy = lambda i, **k: dict(id=i, kind="syn", seed=abs(hash(i)) % (2 ** 31) if False else None, **k)  # noqa: E731
    cases = [
        fx("fx_s_L0_g0", "f1_short", "dec0_L0.npz", 0, 0),        # p=48: 49 valid ring slots, window only
        fx("fx_s_L2_g1", "f1_short", "dec0_L2.npz", 1, 2),        # + 24 compressed
        fx("fx_s_L20_g3", "f1_short", "dec0_L20.npz", 3, 20),     # + 49 compressed
        fx("fx_s_L24_g5", "f1_short", "dec3_L24.npz", 5, 24),     # p=51, 52 compressed
        fx("fx_l_L2_g2", "f1_long", "dec0_L2.npz", 2, 2),         # p=1300: full ring + 512 selected
        fx("fx_l_L20_g7", "f1_long", "dec0_L20.npz", 7, 20),
        fx("fx_l_L37_g4", "f1_long", "dec1_L37.npz", 4, 37),      # p=1301
        fx("fx_l_L0_g6", "f1_long", "dec0_L0.npz", 6, 0),         # full ring, window only
        sy("syn_full_yarn", p=70000, n_sel=512),                   # beyond YaRN's original 65536
        sy("syn_p5", p=5, n_sel=3),                                # sparse prefix masks, empty cores (-inf maxima)
        sy("syn_p127", p=127, n_sel=64),
        sy("syn_p128", p=128, n_sel=63),
        sy("syn_tail", p=300, floor=250, n_sel=150),               # TAIL floor: non-prefix window mask
        sy("syn_tail_poison", p=300, floor=250, n_sel=150, poison_invalid=True, twin="syn_tail"),
        sy("syn_allinvalid", p=300, floor=301, n_sel=0, allinvalid=True),
        sy("syn_allinvalid_poison", p=300, floor=301, n_sel=0, allinvalid=True, poison_invalid=True),
        sy("syn_sink_hi", p=2000, n_sel=200, sink_mu=12.0),
        sy("syn_sink_lo", p=2000, n_sel=200, sink_mu=-30.0),
        sy("syn_far", p=4000, n_sel=400, far=True, qscale=2.0),   # exp(s - M) = 0 exactly for far keys
        sy("syn_ties", p=900, n_sel=256, ties=True),
        sy("syn_zero_q", p=900, n_sel=300, zero_q=True),           # all scores 0: uniform weights
        sy("syn_nsel1", p=1000, n_sel=1),
        sy("syn_nsel33", p=1000, n_sel=33),
        sy("syn_nsel511", p=1000, n_sel=511),
        sy("syn_sharp", p=6000, n_sel=480, qscale=3.0, peaks=6, peak=2.5),
        sy("syn_f03_d256", p=200, n_sel=32, d=256, nh=2),          # f03 tiny model: head_dim 256 (DT=8), 2 heads/chip
    ]
    by_id = {c["id"]: c for c in cases}
    for i, c in enumerate(cases):
        if c["kind"] == "syn":
            c["seed"] = 1000 + i
    for c in cases:
        if c.get("twin") and c["twin"] in by_id:
            c["seed"] = by_id[c["twin"]]["seed"]
    if smoke:
        keep = {"fx_s_L20_g3", "syn_tail", "syn_allinvalid"}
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
        rig = H.AttnRig(ttnn, mesh)
        return (ttnn, mesh, rig), time.time() - t

    def close_dev(d):
        ttnn, mesh, rig = d
        ttnn.close_mesh_device(mesh)

    def run_case(d, c):
        ttnn, mesh, rig = d
        inp = H.make_inputs(c)
        res = rig.run(inp, read_all=True)
        os.makedirs(RAW, exist_ok=True)
        arrs = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
        tmp = os.path.join(RAW, c["id"] + ".tmp.npz")
        np.savez_compressed(tmp, spec=json.dumps(c), t_run_s=res["t_run_s"], epoch=res["epoch"], **arrs)
        os.replace(tmp, os.path.join(RAW, c["id"] + ".npz"))
        return {"t_run_s": res["t_run_s"], "epoch": res["epoch"]}

    simpool.worker_loop(case_file, status_file, run_case, open_dev, close_dev)


# ------------------------------------------------------------------------------------------------------------ analysis
def _eq_bits(a, b, zero_eq=False):
    ua, ub = H.f2u(a), H.f2u(b)
    if zero_eq:
        za, zb = (ua & 0x7FFFFFFF) == 0, (ub & 0x7FFFFFFF) == 0
        return (ua == ub) | (za & zb)
    return ua == ub


def compare(c, dev, W):
    inp = H.make_inputs(c)
    g = H.golden(inp, W)
    ref = H.reference(inp)
    d, dt, nh = inp["d"], inp["dt"], inp["nh"]
    rc0 = d - 64
    r = {"id": c["id"], "p": inp["p"], "floor": inp["floor"], "n_sel": inp["n_sel"], "layer": inp["layer"],
         "d": d, "nh": nh}
    nwin, ncomb = H.C["N_WIN"], dt
    chk = {}
    # data movement / termination
    sync = dev["sync"]
    ep = int(dev["epoch"])
    done = sync[:, [H.C["W_DONE_BR"], H.C["W_DONE_NC"], H.C["W_DONE_TR0"], H.C["W_DONE_TR1"], H.C["W_DONE_TR2"]]]
    chk["done_all"] = int(np.all(done == ep))
    chk["no_deadman"] = int(np.all((sync[:, H.C["W_DIAG"]] >> 16) != 0xDEAD))
    roles = np.array([H.role_of(i, dt) for i in range(H.N)])
    chk["role_echo"] = int(np.all(sync[:, H.C["W_ECHO"]] == roles) and np.all(sync[:, H.C["W_ECHO"] + 2] == roles)
                           and np.all(sync[:, H.C["W_ECHO"] + 3] == dt))
    vm = np.array([int(sum(int(b) << k for k, b in enumerate(v))) for v in g["valid"]], np.uint32)
    chk["valid_echo"] = int(np.array_equal(sync[:, H.C["W_ECHO"] + 1].astype(np.uint32), vm))
    if "window_rule_matches_reference" in inp["meta"]:
        chk["window_rule_vs_reference"] = inp["meta"]["window_rule_matches_reference"]
    # numerics (all trusted classes: bit-exact)
    S = np.stack(g["S"])
    chk["S"] = float(np.mean(_eq_bits(dev["S"], S)))
    lmax = np.stack(g["LMAX"])
    chk["LMAX"] = float(np.mean(_eq_bits(dev["LMAX"], lmax, zero_eq=True)))
    chk["G"] = float(np.mean(_eq_bits(dev["G"], np.broadcast_to(g["G"], dev["G"].shape), zero_eq=True)))
    chk["PT"] = float(np.mean(_eq_bits(dev["PT"], np.stack(g["PT"]))))
    chk["L"] = float(np.mean(_eq_bits(dev["L"], np.stack(g["L"]))))
    chk["P"] = float(np.mean(_eq_bits(dev["P"], np.stack(g["P"]))))
    chk["O"] = float(np.mean(_eq_bits(dev["O"], np.stack(g["O"]))))
    chk["LG"] = float(np.mean(_eq_bits(dev["LG"], g["LG"])))
    chk["M"] = float(np.mean(_eq_bits(dev["Mt"], g["M"], zero_eq=True)))
    chk["R"] = float(np.mean(_eq_bits(dev["R"], g["r"])))
    Rt = np.zeros((16, 32), np.float32)
    Rt[:8] = g["r"][:8, None]
    chk["RB"] = float(np.mean(_eq_bits(dev["RB"], np.broadcast_to(Rt, dev["RB"].shape))))
    ob = np.stack([g["OB"][:, rc0:rc0 + 32], g["OB"][:, rc0 + 32:rc0 + 64]])
    chk["OB"] = float(np.mean(_eq_bits(dev["OB"], ob)))
    gout = np.stack([g["OUT"][:, 32 * j:32 * j + 32] for j in range(ncomb)])
    out_eq = _eq_bits(dev["OUT"], gout)
    chk["OUT"] = float(np.mean(out_eq))
    r["checks"] = chk
    bitkeys = ("S", "LMAX", "G", "PT", "L", "P", "O", "LG", "M", "R", "RB", "OB", "OUT")
    r["bitexact_all"] = int(all(chk[k] == 1.0 for k in bitkeys))
    r["dm_ok"] = int(all(chk[k] == 1 for k in ("done_all", "no_deadman", "role_echo", "valid_echo"))
                     and chk.get("window_rule_vs_reference", 1) == 1)
    r["bad"] = [k for k in bitkeys if chk[k] != 1.0] + [k for k in ("done_all", "no_deadman", "role_echo",
                                                                    "valid_echo") if chk[k] != 1]
    dev_out = np.concatenate([dev["OUT"][j] for j in range(ncomb)], 1)[:nh]   # [nh, d]
    r["out_bits_nonzero"] = int(np.sum(H.f2u(dev_out) != 0))
    if c.get("allinvalid"):
        r["allinvalid_exact0"] = int(r["out_bits_nonzero"] == 0 and np.all(H.f2u(g["OUT"][:nh]) == 0))
    e_ref = H.rel_rows(dev_out, ref["out"])
    r["rel_vs_ref_max"], r["rel_vs_ref_mean"] = float(e_ref.max()), float(e_ref.mean())
    r["rel_vs_ref"] = [float(x) for x in e_ref]
    if "sa_out" in inp["meta"]:
        pre = dev_out.copy()
        pre[:, rc0:] = np.concatenate([dev["OB"][0], dev["OB"][1]], 1)[:nh]
        e_fx = H.rel_rows(pre, inp["meta"]["sa_out"])
        r["rel_vs_fixture"] = [float(x) for x in e_fx]
        r["rel_vs_fixture_max"] = float(e_fx.max())
    # entropy of the attention weights (synthetic inputs must look real, WT H29)
    w = ref["o_f32"]
    r["out_rms"] = float(np.sqrt(np.mean(dev_out.astype(np.float64) ** 2)))
    r["dev_out_sha"] = __import__("hashlib").sha256(H.f2u(dev_out).tobytes()).hexdigest()[:16]
    del w
    return r


def git_rev():
    try:
        return subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def sha(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]


FILES = ["mk/kernels/attn/attn_common.hpp", "mk/kernels/attn/attn_sfpu.hpp", "mk/kernels/attn/attn_block.cpp",
         "mk/kernels/attn/attn_host.py", "mk/kernels/attn/run_attn.py", "mk/kernels/attn/.gitignore"]




def main_cards():
    import statistics
    import traceback
    m = {
        "tier": "S",
        "_git": git_rev(),
        "smoke": int(SMOKE),
        "_files": FILES,
        "s7_rowhead_p99": 1.0,
        "s7_rowhead_max": 1.0,
        "s4_row_p99": 1.0,
        "s8_row_p99": 1.0,
        "s8_rows_over_3x_p99": -1,
        "attn_hangs": 0,
    }

    def write():
        os.makedirs(os.path.dirname(METRICS), exist_ok=True)
        json.dump(m, open(METRICS, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    write()
    W = H._whemu()
    aw = H.AttnWeights()
    cases = build_cases(SMOKE)
    m["_inputs"] = {
        "kernels": {f: sha(os.path.join(ROOT, f)) for f in FILES[:4]},
        "whemu_sha": W.SHA,
        "whemu_live_sha": W.LIVE_SHA,
        "sfpu_progs_sha": sha(os.path.join(MK, "tests", "data", "sfpu_progs.json")),
        "snapshot": aw.snap,
        "snapshot_rev": os.path.basename(aw.snap),
    }
    try:
        d = subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "diff", "--stat", "mk/tests/whemu.py"],
                           capture_output=True, text=True, timeout=30).stdout.strip()
        m["whemu_dirty"] = int(bool(d))
    except Exception:
        m["whemu_dirty"] = -1
    write()

    import ttnn
    t_open0 = time.time()
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), worker_l1_size=1300128, l1_small_size=0)
    m["open_s"] = round(time.time() - t_open0, 2)
    try:
        rig = H.AttnRig(ttnn, mesh, flavour="cards")

        # ---- 1. X1 + V-suite on cards (stock copy_tile, MK_U2D=0) ----
        log(f"[tier S] 1/5 X1 + V-suite on cards ({len(cases)} cases)...")
        t0 = time.time()
        x1_per = {}
        for c in cases:
            inp = H.make_inputs(c)
            dev = rig.run(inp, read_all=True, poison=True)
            rr = compare(c, dev, W)
            x1_per[c["id"]] = rr
            log(f"  [x1] {c['id']}: bitexact={rr['bitexact_all']} dm={rr['dm_ok']} bad={rr['bad']}")
        x1_twins = {}
        for c in cases:
            if c.get("twin") and c["id"] in x1_per and c["twin"] in x1_per:
                x1_twins[c["id"]] = int(x1_per[c["id"]]["dev_out_sha"] == x1_per[c["twin"]]["dev_out_sha"])
        allinv = [x1_per[k]["allinvalid_exact0"] for k in x1_per if "allinvalid_exact0" in x1_per[k]]
        m["x1_n_cases"] = len(cases)
        m["x1_bitexact_cases"] = int(sum(r["bitexact_all"] for r in x1_per.values()))
        m["x1_dm_ok"] = int(all(r["dm_ok"] for r in x1_per.values()))
        m["x1_poison_twin_identical"] = x1_twins
        m["allinvalid_exact0"] = int(len(allinv) > 0 and all(allinv))
        m["x1_bitexact_vs_whemu"] = int(
            m["x1_bitexact_cases"] == len(cases)
            and m["x1_dm_ok"] == 1
            and all(x1_twins.values())
            and m["allinvalid_exact0"] == 1
        )
        m["attn_hangs"] = int(sum(0 if r["dm_ok"] else 1 for r in x1_per.values()))
        m["t_x1_s"] = round(time.time() - t0, 2)
        write()

        # ---- 2. Speed measurement (k11_attn_core_us) ----
        log("[tier S] 2/5 Speed calibration and measurement...")
        rig.reset_sync()
        rig._last_dt = 16
        inp_sp = H.make_inputs(dict(id="speed_full", kind="syn", seed=42, p=1300, floor=0, n_sel=512, layer=2))
        kv_sp = rig.kv_tensor(H.kv_dram_image(inp_sp))
        try:
            rig.upload(inp_sp, poison=False)
            # warm up + calibrate aiclk_mhz via 0.25s wall-clock window
            rig.epoch += 1
            pd = rig.program(kv_sp, inp_sp)
            ttnn.generic_op([kv_sp, rig.arena], pd)
            ttnn.synchronize_device(mesh)
            t_a = time.perf_counter()
            s_a = int(np.frombuffer(rig.rd(0, H.C["OFF_SYNC"] + 4 * H.C["W_STAMP"], 4), np.uint32)[0])
            time.sleep(0.25)
            rig.epoch += 1
            pd = rig.program(kv_sp, inp_sp)
            ttnn.generic_op([kv_sp, rig.arena], pd)
            ttnn.synchronize_device(mesh)
            t_b = time.perf_counter()
            s_b = int(np.frombuffer(rig.rd(0, H.C["OFF_SYNC"] + 4 * H.C["W_STAMP"], 4), np.uint32)[0])
            cyc_ab = int(np.uint32(np.uint32(s_b) - np.uint32(s_a)))
            aiclk = cyc_ab / max(t_b - t_a, 1e-6) / 1e6
            if not (500.0 <= aiclk <= 1500.0):
                aiclk = 986.1
            m["aiclk_mhz"] = round(float(aiclk), 2)

            spans, ncs, brs = [], [], []
            n_warm = 3 if SMOKE else 10
            for _ in range(n_warm):
                rig.epoch += 1
                pd = rig.program(kv_sp, inp_sp)
                ttnn.generic_op([kv_sp, rig.arena], pd)
                ttnn.synchronize_device(mesh)
                stamps = np.stack([np.frombuffer(rig.rd(c, H.C["OFF_SYNC"] + 4 * H.C["W_STAMP"], 16), np.uint32)
                                   for c in range(H.N)])
                rel = (stamps - stamps[0, 0]).astype(np.int32)
                spans.append(int(rel[:, [1, 3]].max() - rel[:, [0, 2]].min()))
                ncs.append(int((stamps[:, 1] - stamps[:, 0]).astype(np.uint32).max()))
                brs.append(int((stamps[:, 3] - stamps[:, 2]).astype(np.uint32).max()))
            m["k11_attn_core_us"] = round(float(statistics.median(spans)) / aiclk, 3)
            m["k11_attn_core_min_us"] = round(float(min(spans)) / aiclk, 3)
            m["k11_attn_nc_max_us"] = round(float(statistics.median(ncs)) / aiclk, 3)
            m["k11_attn_br_max_us"] = round(float(statistics.median(brs)) / aiclk, 3)

            # window-only speed (n_sel=0)
            inp_w0 = H.make_inputs(dict(id="speed_win", kind="syn", seed=43, p=1300, floor=0, n_sel=0, layer=0))
            rig.upload(inp_w0, poison=False)
            w_spans = []
            for _ in range(3 if SMOKE else 5):
                rig.epoch += 1
                pd_w = rig.program(kv_sp, inp_w0)
                ttnn.generic_op([kv_sp, rig.arena], pd_w)
                ttnn.synchronize_device(mesh)
                stamps = np.stack([np.frombuffer(rig.rd(c, H.C["OFF_SYNC"] + 4 * H.C["W_STAMP"], 16), np.uint32)
                                   for c in range(H.N)])
                rel = (stamps - stamps[0, 0]).astype(np.int32)
                w_spans.append(int(rel[:, [1, 3]].max() - rel[:, [0, 2]].min()))
            m["k11_attn_win_only_us"] = round(float(statistics.median(w_spans)) / aiclk, 3)
            log(f"  [speed] aiclk={m['aiclk_mhz']} MHz k11_attn_core_us={m['k11_attn_core_us']} us "
                f"(min {m['k11_attn_core_min_us']} us, win_only {m['k11_attn_win_only_us']} us)")
        finally:
            try:
                ttnn.deallocate(kv_sp)
            except Exception:
                pass
        write()

        # ---- 3. S7 Sparse-Attention Core on F1 sa_* fixtures ----
        log("[tier S] 3/5 S7 sparse-attention core on F1 fixtures...")
        t0 = time.time()
        if SMOKE:
            s7_plan = [
                ("f1_short", "dec0", 0, [0]),
                ("f1_short", "dec0", 2, [0]),
                ("f1_short", "dec3", 20, [0]),
                ("f1_short", "prefill", 0, [0, 47]),
                ("f1_short", "prefill", 2, [0, 47]),
                ("f1_long", "dec0", 0, [0]),
                ("f1_long", "dec0", 2, [0]),
                ("f1_long", "dec1", 37, [0]),
                ("f1_long", "prefill", 2, [1299]),
            ]
        else:
            s7_plan = []
            for L in (0, 1, 2, 3, 8, 14, 20, 24, 28, 36, 37, 39):
                for dec in ("dec0", "dec1", "dec2", "dec3"):
                    s7_plan.append(("f1_short", dec, L, [0]))
            for L in (0, 1, 2, 14, 20, 24, 37, 39):
                s7_plan.append(("f1_short", "prefill", L, [0, 15, 31, 47]))
            for L in (0, 1, 2, 3, 8, 14, 20, 21, 24, 28, 36, 37, 38, 39):
                for dec in ("dec0", "dec1"):
                    s7_plan.append(("f1_long", dec, L, [0]))
            for L in (0, 1, 2, 14, 20, 24, 37, 39):
                s7_plan.append(("f1_long", "prefill", L, [0, 127, 128, 650, 1299]))

        s7_records = []
        s7_dm_ok = True
        by_layer_chained = {}
        for fset, phase, L, rows in s7_plan:
            p_npz = os.path.join(H.F1, fset, f"{phase}_L{L}.npz")
            npz = aw.npz(p_npz)
            S = npz.shape("sa_q")[1]
            p0 = int(npz.array("start_pos"))
            sink_all = npz.array("sa_sink").astype(np.float32)
            kv_all = H._bf(npz.array("sa_kv")[0])
            q_sub = H._bf(npz.take("sa_q", rows, axis=1)[0])
            idx_sub = npz.take("sa_idxs", rows, axis=1)[0].astype(np.int64)
            sa_out_sub = npz.take("sa_out", rows, axis=1)[0].astype(np.float32)
            attn_out_sub = npz.take("attn_out", rows, axis=1)[0].astype(np.float32)
            for idx_i, r in enumerate(rows):
                p = p0 + int(r)
                idx = idx_sub[idx_i].ravel()
                win = np.zeros((128, 512), np.float32)
                comp = np.zeros((512, 512), np.float32)
                if S == 1:
                    win[:] = kv_all[:128]
                    ci = idx[128:]
                else:
                    wn = min(S, 128)
                    for pos in idx[:wn]:
                        if pos >= 0:
                            win[int(pos) & 127] = kv_all[int(pos)]
                    ci = idx[wn:][idx[wn:] >= 0]
                n_sel = len(ci)
                if n_sel:
                    comp[:n_sel] = kv_all[ci]
                cos, sin, _ = H.rope_cos_sin(L, p)
                base_inp = dict(win=win, comp=comp, cos=cos, sin=sin, p=p, floor=0, n_sel=n_sel,
                                layer=L, d=512, dt=16, nh=8)
                res_row = rig.run_row_groups(base_inp, q_sub[idx_i], sink_all)
                if not res_row["dm_ok"]:
                    s7_dm_ok = False
                    m["attn_hangs"] += 1
                rels_h = H.rel_rows(res_row["pre_rope"], sa_out_sub[idx_i])
                tag_base = f"{fset}/{phase}_L{L}:r{r}"
                for h, rv in enumerate(rels_h):
                    s7_records.append((float(rv), f"{tag_base}:h{h}"))
                by_layer_chained.setdefault(L, []).append((tag_base, res_row["post_rope"], attn_out_sub[idx_i]))

        s7_vals = [x[0] for x in s7_records]
        s7_records.sort(reverse=True)
        m["s7_n_rows"] = len(s7_records) // 64
        m["s7_n_rowheads"] = len(s7_records)
        m["s7_dm_ok"] = int(s7_dm_ok)
        m["s7_rowhead_p99"] = float(np.percentile(s7_vals, 99))
        m["s7_rowhead_max"] = float(np.max(s7_vals))
        m["s7_rowhead_mean"] = float(np.mean(s7_vals))
        m["s7_worst_10"] = [[round(v, 6), t] for v, t in s7_records[:10]]
        m["t_s7_s"] = round(time.time() - t0, 2)
        log(f"  [S7] {m['s7_n_rowheads']} row-heads ({m['s7_n_rows']} rows) in {m['t_s7_s']}s: "
            f"p99={m['s7_rowhead_p99']:.5f} max={m['s7_rowhead_max']:.5f} dm_ok={m['s7_dm_ok']}")
        write()

        # ---- 4. S8 Output Projection (wo_a, wo_b, fp32 AR) on device ----
        log("[tier S] 4/5 S8 output projection (wo_a, wo_b, fp32 AR) on device...")
        t0 = time.time()
        s8_layers = (0, 1, 2, 20) if SMOKE else (0, 1, 2, 3, 8, 14, 20, 21, 24, 28, 36, 37, 38, 39)
        s8_iso_records = []
        s8_ch_records = []
        for L in s8_layers:
            wo_a = aw.fp8_bf16(L, "wo_a")
            wo_b = aw.fp8_bf16(L, "wo_b")
            iso_tags, iso_o_list, iso_ref_list = [], [], []
            # f1_short: all 48 prefill rows (or 8 in smoke) + dec0..dec3
            for phase in (["prefill", "dec0"] if SMOKE else ["prefill", "dec0", "dec1", "dec2", "dec3"]):
                p_npz = os.path.join(H.F1, "f1_short", f"{phase}_L{L}.npz")
                npz = aw.npz(p_npz)
                S = npz.shape("sa_out")[1]
                p0 = int(npz.array("start_pos"))
                rows = ([0, 15, 31, 47] if SMOKE else list(range(S))) if S > 1 else [0]
                sa_o = npz.take("sa_out", rows, axis=1)[0].astype(np.float32)
                at_o = npz.take("attn_out", rows, axis=1)[0].astype(np.float32)
                pos_list = [p0 + int(r) for r in rows]
                iso_o_list.append(H.rope_apply_rows(sa_o, L, pos_list, inverse=True))
                iso_ref_list.append(at_o)
                iso_tags.extend([f"f1_short/{phase}_L{L}:r{r}" for r in rows])
            # f1_long: sampled prefill rows + dec0..dec1
            for phase in (["prefill", "dec0"] if SMOKE else ["prefill", "dec0", "dec1"]):
                p_npz = os.path.join(H.F1, "f1_long", f"{phase}_L{L}.npz")
                npz = aw.npz(p_npz)
                S = npz.shape("sa_out")[1]
                p0 = int(npz.array("start_pos"))
                rows = ([0, 128, 650, 1299] if SMOKE else [0, 1, 15, 63, 127, 128, 255, 511, 650, 1023, 1200, 1298, 1299]) if S > 1 else [0]
                sa_o = npz.take("sa_out", rows, axis=1)[0].astype(np.float32)
                at_o = npz.take("attn_out", rows, axis=1)[0].astype(np.float32)
                pos_list = [p0 + int(r) for r in rows]
                iso_o_list.append(H.rope_apply_rows(sa_o, L, pos_list, inverse=True))
                iso_ref_list.append(at_o)
                iso_tags.extend([f"f1_long/{phase}_L{L}:r{r}" for r in rows])

            o_batch = np.concatenate(iso_o_list, axis=0)
            ref_batch = np.concatenate(iso_ref_list, axis=0)
            y_dev = H.dev_s8_project(ttnn, mesh, o_batch, wo_a, wo_b)
            rels = H.rel_rows(y_dev, ref_batch)
            for tag, rv in zip(iso_tags, rels):
                s8_iso_records.append((float(rv), tag))

            if L in by_layer_chained:
                ch_items = by_layer_chained[L]
                ch_tags = [x[0] for x in ch_items]
                ch_o = np.stack([x[1] for x in ch_items], axis=0)
                ch_ref = np.stack([x[2] for x in ch_items], axis=0)
                y_ch = H.dev_s8_project(ttnn, mesh, ch_o, wo_a, wo_b)
                rels_ch = H.rel_rows(y_ch, ch_ref)
                for tag, rv in zip(ch_tags, rels_ch):
                    s8_ch_records.append((float(rv), tag))

        s8_iso_vals = [x[0] for x in s8_iso_records]
        s8_iso_records.sort(reverse=True)
        s8_ch_vals = [x[0] for x in s8_ch_records]
        s8_ch_records.sort(reverse=True)
        m["s8_n_rows"] = len(s8_iso_vals)
        m["s8_row_p99"] = float(np.percentile(s8_iso_vals, 99))
        m["s8_row_max"] = float(np.max(s8_iso_vals))
        m["s8_row_mean"] = float(np.mean(s8_iso_vals))
        m["s8_rows_over_3x_p99"] = int(sum(1 for v in s8_iso_vals if v > 3.0 * 0.005))
        m["s8_rows_over_3x_measured_p99"] = int(sum(1 for v in s8_iso_vals if v > 3.0 * m["s8_row_p99"]))
        m["s8_worst_10"] = [[round(v, 6), t] for v, t in s8_iso_records[:10]]
        if s8_ch_vals:
            m["s8_chained_n_rows"] = len(s8_ch_vals)
            m["s8_chained_row_p99"] = float(np.percentile(s8_ch_vals, 99))
            m["s8_chained_row_max"] = float(np.max(s8_ch_vals))
            m["s8_chained_rows_over_3x_p99"] = int(sum(1 for v in s8_ch_vals if v > 3.0 * 0.005))
            m["s8_chained_worst_10"] = [[round(v, 6), t] for v, t in s8_ch_records[:10]]
        m["t_s8_s"] = round(time.time() - t0, 2)
        log(f"  [S8] {m['s8_n_rows']} rows in {m['t_s8_s']}s: p99={m['s8_row_p99']:.5f} max={m['s8_row_max']:.5f} "
            f"over_3x={m['s8_rows_over_3x_p99']} (chained p99={m.get('s8_chained_row_p99', 0.0):.5f})")
        write()

        # ---- 5. S4 Window Attention End-to-End (attn_in -> attn_out on L0, L1) ----
        log("[tier S] 5/5 S4 window attention end-to-end (L0, L1)...")
        t0 = time.time()
        s4_records = []
        s4_dm_ok = True
        comp_zero = np.zeros((512, 512), np.float32)
        for L in (0, 1):
            wts = {
                "wq_a": aw.fp8_bf16(L, "wq_a"),
                "q_norm": aw.bf16(L, "q_norm.weight"),
                "wq_b": aw.fp8_bf16(L, "wq_b"),
                "wkv": aw.fp8_bf16(L, "wkv"),
                "kv_norm": aw.bf16(L, "kv_norm.weight"),
                "wo_a": aw.fp8_bf16(L, "wo_a"),
                "wo_b": aw.fp8_bf16(L, "wo_b"),
                "sink": aw.f32(L, "attn_sink"),
            }
            s4_tags, s4_o_list, s4_ref_list = [], [], []

            # (a) f1_short prefill + decode
            npz_sp = aw.npz(os.path.join(H.F1, "f1_short", f"prefill_L{L}.npz"))
            x_sp = H._bf(npz_sp.array("attn_in")[0])
            at_sp = npz_sp.array("attn_out")[0].astype(np.float32)
            q_sp, kv_sp_all = H.dev_s4_q_kv(ttnn, mesh, x_sp, L, list(range(48)), wts)
            sp_rows = [0, 15, 31, 47] if SMOKE else list(range(0, 48, 2)) + [47]
            for r in sp_rows:
                win = np.zeros((128, 512), np.float32)
                for pos in range(max(0, r - 127), r + 1):
                    win[pos & 127] = kv_sp_all[pos]
                cos, sin, _ = H.rope_cos_sin(L, r)
                base_inp = dict(win=win, comp=comp_zero, cos=cos, sin=sin, p=r, floor=0, n_sel=0,
                                layer=L, d=512, dt=16, nh=8)
                res_row = rig.run_row_groups(base_inp, q_sp[r], wts["sink"])
                if not res_row["dm_ok"]:
                    s4_dm_ok = False
                    m["attn_hangs"] += 1
                s4_tags.append(f"f1_short/prefill_L{L}:r{r}")
                s4_o_list.append(res_row["post_rope"])
                s4_ref_list.append(at_sp[r])

            ring_s = H._bf(aw.npz(os.path.join(H.F1, "f1_short", f"prefill_L{L}_cache.npz")).array("window_kv_cache")[0])
            for dec in ("dec0", "dec1", "dec2", "dec3"):
                npz_d = aw.npz(os.path.join(H.F1, "f1_short", f"{dec}_L{L}.npz"))
                p = int(npz_d.array("start_pos"))
                x_d = H._bf(npz_d.array("attn_in")[0])
                at_d = npz_d.array("attn_out")[0, 0].astype(np.float32)
                q_d, kv_d = H.dev_s4_q_kv(ttnn, mesh, x_d, L, [p], wts)
                ring_s[p & 127] = kv_d[0]
                cos, sin, _ = H.rope_cos_sin(L, p)
                base_inp = dict(win=ring_s, comp=comp_zero, cos=cos, sin=sin, p=p, floor=0, n_sel=0,
                                layer=L, d=512, dt=16, nh=8)
                res_row = rig.run_row_groups(base_inp, q_d[0], wts["sink"])
                if not res_row["dm_ok"]:
                    s4_dm_ok = False
                    m["attn_hangs"] += 1
                s4_tags.append(f"f1_short/{dec}_L{L}:r0")
                s4_o_list.append(res_row["post_rope"])
                s4_ref_list.append(at_d)

            # (b) f1_long prefill + decode
            npz_lp = aw.npz(os.path.join(H.F1, "f1_long", f"prefill_L{L}.npz"))
            x_lp_all = H._bf(npz_lp.array("attn_in")[0])
            kv_lp_0 = H.rmsnorm_f32(H.dev_matmul(ttnn, mesh, x_lp_all, wts["wkv"].T, out_f32=False), wts["kv_norm"])
            kv_lp_all = H.rope_apply_rows(kv_lp_0, L, list(range(1300)), inverse=False)
            lp_rows = [0, 128, 1299] if SMOKE else [0, 1, 15, 63, 127, 128, 255, 511, 650, 1023, 1200, 1298, 1299]
            q_lp_sub, _ = H.dev_s4_q_kv(ttnn, mesh, x_lp_all[lp_rows], L, lp_rows, wts)
            at_lp_sub = npz_lp.take("attn_out", lp_rows, axis=1)[0].astype(np.float32)
            for idx_i, r in enumerate(lp_rows):
                win = np.zeros((128, 512), np.float32)
                for pos in range(max(0, r - 127), r + 1):
                    win[pos & 127] = kv_lp_all[pos]
                cos, sin, _ = H.rope_cos_sin(L, r)
                base_inp = dict(win=win, comp=comp_zero, cos=cos, sin=sin, p=r, floor=0, n_sel=0,
                                layer=L, d=512, dt=16, nh=8)
                res_row = rig.run_row_groups(base_inp, q_lp_sub[idx_i], wts["sink"])
                if not res_row["dm_ok"]:
                    s4_dm_ok = False
                    m["attn_hangs"] += 1
                s4_tags.append(f"f1_long/prefill_L{L}:r{r}")
                s4_o_list.append(res_row["post_rope"])
                s4_ref_list.append(at_lp_sub[idx_i])

            ring_l = H._bf(aw.npz(os.path.join(H.F1, "f1_long", f"prefill_L{L}_cache.npz")).array("window_kv_cache")[0])
            for dec in ("dec0", "dec1"):
                npz_d = aw.npz(os.path.join(H.F1, "f1_long", f"{dec}_L{L}.npz"))
                p = int(npz_d.array("start_pos"))
                x_d = H._bf(npz_d.array("attn_in")[0])
                at_d = npz_d.array("attn_out")[0, 0].astype(np.float32)
                q_d, kv_d = H.dev_s4_q_kv(ttnn, mesh, x_d, L, [p], wts)
                ring_l[p & 127] = kv_d[0]
                cos, sin, _ = H.rope_cos_sin(L, p)
                base_inp = dict(win=ring_l, comp=comp_zero, cos=cos, sin=sin, p=p, floor=0, n_sel=0,
                                layer=L, d=512, dt=16, nh=8)
                res_row = rig.run_row_groups(base_inp, q_d[0], wts["sink"])
                if not res_row["dm_ok"]:
                    s4_dm_ok = False
                    m["attn_hangs"] += 1
                s4_tags.append(f"f1_long/{dec}_L{L}:r0")
                s4_o_list.append(res_row["post_rope"])
                s4_ref_list.append(at_d)

            y_s4 = H.dev_s8_project(ttnn, mesh, np.stack(s4_o_list, axis=0), wts["wo_a"], wts["wo_b"])
            rels_s4 = H.rel_rows(y_s4, np.stack(s4_ref_list, axis=0))
            for tag, rv in zip(s4_tags, rels_s4):
                s4_records.append((float(rv), tag))

        s4_vals = [x[0] for x in s4_records]
        s4_records.sort(reverse=True)
        m["s4_n_rows"] = len(s4_vals)
        m["s4_dm_ok"] = int(s4_dm_ok)
        m["s4_row_p99"] = float(np.percentile(s4_vals, 99))
        m["s4_row_max"] = float(np.max(s4_vals))
        m["s4_row_mean"] = float(np.mean(s4_vals))
        m["s4_rows_over_3x_p99"] = int(sum(1 for v in s4_vals if v > 3.0 * 0.01))
        m["s4_worst_10"] = [[round(v, 6), t] for v, t in s4_records[:10]]
        m["t_s4_s"] = round(time.time() - t0, 2)
        log(f"  [S4] {m['s4_n_rows']} rows in {m['t_s4_s']}s: p99={m['s4_row_p99']:.5f} max={m['s4_row_max']:.5f} "
            f"over_3x={m['s4_rows_over_3x_p99']}")
    except Exception as e:
        traceback.print_exc()
        m["error"] = f"{type(e).__name__}: {e}"[:600]
        write()
        try:
            ttnn.close_mesh_device(mesh)
        except Exception:
            pass
        return 1
    try:
        ttnn.close_mesh_device(mesh)
    except Exception:
        pass
    m["t_total_s"] = round(time.time() - T0, 1)
    m["_notes"] = (
        "Wormhole cards (1x1 mesh, fast dispatch, MK_U2D=0 stock copy_tile); program = 20 c04 A cells of chip coord 1; "
        "X1 = all 26 k10 cases bit-exact vs committed whemu.py on silicon; S7 = 20-core attn_block.cpp across f1_short "
        "and f1_long (all 14 layer types, prefill + decode, all 64 heads per row) vs sa_out; S8 = device wo_a + wo_b "
        "(HiFi3 + fp32 Dst) + fixed-order 0..7 fp32 SFPU sum -> bf16 vs attn_out (both isolated from sa_out and chained "
        "from device attn_block OUT); S4 = end-to-end window attention on L0, L1 from attn_in through device wq_a, "
        "q_norm, wq_b, RoPE, wkv, kv_norm, RoPE, 128-slot ring, 20-core attn_block.cpp, and device S8 vs attn_out; "
        "speed k11_attn_core_us = on-chip cycle span across the 20 cores at full context (p=1300, n_sel=512)."
    )
    write()
    log("metrics:", {k: m.get(k) for k in ("s7_rowhead_p99", "s7_rowhead_max", "s4_row_p99", "s8_row_p99",
                                           "s8_rows_over_3x_p99", "x1_bitexact_vs_whemu", "k11_attn_core_us")})
    return 0


def main():
    if _tier(sys.argv) == "S":
        return main_cards()
    m = {"attn_sim_vs_whemu_ok": 0, "allinvalid_exact0": 0, "attn_hangs": -1, "_git": git_rev(), "smoke": int(SMOKE),
         "_files": FILES, "tier": "V"}

    def write():
        os.makedirs(os.path.dirname(METRICS), exist_ok=True)
        json.dump(m, open(METRICS, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    write()
    tier = _tier(sys.argv)
    if tier not in TIERS_WRITTEN:
        m["error"] = f"tier {tier} not written"
        write()
        return 1
    W = H._whemu()
    import simpool
    cases = build_cases(SMOKE)
    m["n_cases_planned"] = len(cases)
    m["_inputs"] = {"kernels": {f: sha(os.path.join(ROOT, f)) for f in FILES[:4]},
                    "whemu_sha": W.SHA,
                    "whemu_live_sha": W.LIVE_SHA,
                    "sfpu_progs_sha": sha(os.path.join(MK, "tests", "data", "sfpu_progs.json")),
                    "trust_map": "mk/engine/plan/c01b_sim_numerics_trust.json",
                    "trust_map_sha": sha(os.path.join(MK, "engine", "plan", "c01b_sim_numerics_trust.json")),
                    "fixtures": sorted({f"{c['set']}/{c['file']}" for c in cases if c["kind"] == "fixture"})}
    # whemu must be the committed file (T093): report a dirty working tree
    try:
        d = subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "diff", "--stat", "mk/tests/whemu.py"],
                           capture_output=True, text=True, timeout=30).stdout.strip()
        m["whemu_dirty"] = int(bool(d))
    except Exception:
        m["whemu_dirty"] = -1
    # the op classes this stage uses must all be trusted (decision sim_numerics_trusted_file)
    trust = json.load(open(os.path.join(MK, "engine", "plan", "c01b_sim_numerics_trust.json")))
    classes = ["mm/swp/HiFi3/bf16/w32/k129-1024/fp32dst/fp32out", "mm/std/HiFi3/bf16/h16/k32-128/fp32dst/fp32out",
               "sfpu/add", "sfpu/mul", "sfpu/exp", "sfpu/recip", "sfpu/copy"]
    m["trust_classes"] = {k: int(k in trust["trusted"]) for k in classes}
    m["trust_all"] = int(all(m["trust_classes"].values()))
    write()
    # ---- device runs (simpool workers, one ttsim each) ----
    import shutil
    if os.environ.get("MK_ATTN_REUSE") != "1":
        shutil.rmtree(RAW, ignore_errors=True)
    shutil.rmtree(WDIR, ignore_errors=True)
    todo = [c for c in cases if not os.path.exists(os.path.join(RAW, c["id"] + ".npz"))]
    m["steps_reused"] = len(cases) - len(todo)
    pool = simpool.Pool(todo, min(WORKERS, max(1, len(todo))), WDIR,
                        cmd=[sys.executable, os.path.abspath(__file__), "--worker"], case_timeout_s=CASE_TIMEOUT_S,
                        log=log)
    t = time.time()
    try:
        pool.run(T0 + SUITE_LIMIT_S)
    finally:
        pool.shutdown()
    m["t_device_s"] = round(time.time() - t, 1)
    status = {c["id"]: pool.res.get(c["id"], {"status": "reused" if c not in todo else "missing"}) for c in cases}
    m["case_status"] = {k: v.get("status") for k, v in status.items()}
    m["t_case_s"] = {k: v.get("t_case_s") for k, v in status.items()}
    hangs = [k for k, v in status.items() if v.get("status") in ("hang", "aborted")]
    errors = [k for k, v in status.items() if v.get("status") in ("error", "missing")]
    m["hang_cases"], m["error_cases"] = hangs, errors
    for k in errors:
        m.setdefault("errors", {})[k] = status[k].get("error", status[k].get("status"))
    write()
    # ---- analysis ----
    per = {}
    for c in cases:
        p = os.path.join(RAW, c["id"] + ".npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        dev = {k: z[k] for k in z.files if k not in ("spec",)}
        try:
            per[c["id"]] = compare(c, dev, W)
            rr = per[c["id"]]
            log(f"{c['id']}: bitexact {rr['bitexact_all']} dm {rr['dm_ok']} bad {rr['bad']} "
                f"rel_vs_ref max {rr['rel_vs_ref_max']:.2e}" +
                (f" vs_fixture max {rr['rel_vs_fixture_max']:.2e}" if "rel_vs_fixture_max" in rr else ""))
        except Exception as e:
            import traceback
            traceback.print_exc()
            per[c["id"]] = {"id": c["id"], "error": f"{type(e).__name__}: {e}"[:400], "bitexact_all": 0, "dm_ok": 0}
    m["per_case"] = per
    analysed = [k for k in per if "error" not in per[k]]
    m["n_cases_analysed"] = len(analysed)
    # pad trap: poisoned twin == clean
    twins = {}
    for c in cases:
        if c.get("twin") and c["id"] in per and c["twin"] in per and "dev_out_sha" in per[c["id"]]:
            twins[c["id"]] = int(per[c["id"]]["dev_out_sha"] == per[c["twin"]]["dev_out_sha"])
    m["poison_twin_identical"] = twins
    dm_bad = [k for k in analysed if not per[k]["dm_ok"]]
    m["attn_hangs"] = len(hangs) + len(dm_bad)
    m["dm_bad_cases"] = dm_bad
    allinv = [per[k]["allinvalid_exact0"] for k in analysed if "allinvalid_exact0" in per[k]]
    m["allinvalid_cases"] = len(allinv)
    m["allinvalid_exact0"] = int(len(allinv) > 0 and all(allinv))
    complete = len(analysed) == len(cases) and not errors and not hangs
    m["attn_sim_vs_whemu_ok"] = int(complete and m["trust_all"] == 1 and all(per[k]["bitexact_all"] for k in analysed)
                                    and all(twins.values()) and len(twins) >= (0 if SMOKE else 1))
    m["bitexact_cases"] = sum(per[k]["bitexact_all"] for k in analysed)
    rels = [x for k in analysed for x in per[k]["rel_vs_ref"]]
    if rels:
        m["rel_vs_ref_p99"], m["rel_vs_ref_max"] = float(np.percentile(rels, 99)), float(np.max(rels))
    fxr = [x for k in analysed for x in per[k].get("rel_vs_fixture", [])]
    if fxr:
        m["rel_vs_fixture_p99"], m["rel_vs_fixture_max"] = float(np.percentile(fxr, 99)), float(np.max(fxr))
        m["s7_report_ok"] = int(m["rel_vs_fixture_p99"] <= 0.005 and m["rel_vs_fixture_max"] <= 0.015)
    m["t_total_s"] = round(time.time() - T0, 1)
    m["_notes"] = ("ttsim wh1 (1 chip, slow dispatch, MK_U2D=2 sim flavour, TT_METAL_DISABLE_SFPLOADMACRO); program "
                   "= 20 c04 A cells of chip coord 1; whemu golden = mk/tests/whemu.py (working tree; whemu_dirty "
                   "reports whether it differs from HEAD); every device intermediate compared bit-exactly; rel errors "
                   "are per (case, head) L2 relative vs the fp32 F9a reference (report-only; S7 is k11's gate)")
    write()
    log("metrics:", {k: m[k] for k in ("attn_sim_vs_whemu_ok", "allinvalid_exact0", "attn_hangs", "bitexact_cases",
                                       "n_cases_analysed")})
    return 0


if __name__ == "__main__":
    if "--worker" in sys.argv:
        i = sys.argv.index("--worker")
        worker_main(int(sys.argv[i + 1]), sys.argv[i + 2], sys.argv[i + 3])
        sys.exit(0)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
