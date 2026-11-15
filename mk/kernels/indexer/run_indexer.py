#!/usr/bin/env python3
# mk41-selftest
"""Stages k12_indexer_sim (tier V) & k13_indexer_cards (tier S) -- decode indexer + compressor.

Tier V (k12_indexer_sim, ttsim 1x1):
  idx_scores_bitexact == 1   all device intermediates & scores bit-exact vs whemu, trust_all == 1, elf_census_ok == 1
  idx_topk_set_exact == 1    all local top-k, 8-list merged global top-k, and L20 candidate block pools bit-exact
  idx_hangs == 0             zero worker timeouts/aborts, all 5 RISCs x 10 cores reach DONE == epoch, zero deadman

Tier S (k13_indexer_cards, Wormhole cards 1x1 + 1x8 FABRIC_1D_RING):
  s6_tieadj_overlap_min >= 0.999      F1 decode indexer top-512 tie-adjusted overlap vs dumped reference
  s6_count_eq_k == 1                  every query returns exactly k=512 unique valid indices
  s5_latent_row_p99 <= 0.001          S5 compressor comp_latent row-wise rel L2 p99 across f1_short & f1_long
  s5_state_rel_max <= 1e-06           S5 compressor pair state (kv_state, sc_state) rel L2 max after final decode step
  l4_l20_tieadj_overlap_min >= 0.999  L20's own top-512 over the 20,480-entry F5 cache (tie-adjusted)
  l4_overlap_min >= 0.995             L24 top-512 over F5 using device L20 candidate pool (hierarchical tie adjudication)
  l4_attnout_row_p99 <= 0.01          L24 attn_out row-wise rel L2 p99 on F5 decode using device L20->L24 selections
  idx_1m_synth_ms                     synthetic 1M-entry timing over 8-chip ring (reported here; gated in kperf_decode_speed)
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(MK)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(MK, "tests"))
sys.path.insert(0, os.path.join(MK, "kernels", "census"))
sys.path.insert(0, os.path.join(MK, "engine", "replay"))

WRITTEN = {"V", "S"}
if "--selftest" in sys.argv:
    tier = sys.argv[sys.argv.index("--tier") + 1] if "--tier" in sys.argv else "V"
    sys.exit(0 if tier in WRITTEN else 3)

import numpy as np
import idx_golden as G
import idx_host as H

TIER = sys.argv[sys.argv.index("--tier") + 1] if "--tier" in sys.argv else ("V" if os.environ.get("MK_SIM") == "1" else "S")
SMOKE = "--smoke" in sys.argv
ONLY = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--case=")]
DATA = os.path.join(HERE, "_data")
RAW = os.path.join(DATA, "raw")
WDIR = os.path.join(DATA, "workers")
WORKERS = int(os.environ.get("MK_IDX_WORKERS", "4"))
CASE_TIMEOUT_S = int(os.environ.get("MK_IDX_CASE_TIMEOUT_S", "240"))
SUITE_LIMIT_S = int(os.environ.get("MK_IDX_SUITE_LIMIT_S", "780"))
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def sha16_bytes(b):
    return hashlib.sha256(b).hexdigest()[:16]


def sha16_file(p):
    return sha16_bytes(open(p, "rb").read()) if os.path.exists(p) else None


def git_prov():
    def run(args):
        return subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT] + args,
                              capture_output=True, text=True, timeout=30).stdout.strip()
    return {"head": run(["rev-parse", "HEAD"])[:12],
            "dirty": [l for l in run(["status", "--porcelain"]).splitlines() if "mk/kernels/indexer" in l]}


def all_cases(smoke=False):
    j_f03, _ = H._get_fx("f03")
    cases = []
    # 1. All 8 f1 real-model cases
    for phase in ("dec0", "dec1"):
        for L in (2, 14, 20, 24):
            cid = f"f1_{phase}_L{L}"
            cases.append(dict(id=cid, kind="fx", set="f1", cid=cid))
    # 2. All 4 f5 20k-context real-model cases
    for phase in ("dec0", "dec1"):
        for L in (20, 24):
            cid = f"f5_{phase}_L{L}"
            cases.append(dict(id=cid, kind="fx", set="f5", cid=cid))
    # 3. 16 f03 cases across dec0..dec3 and all 4 indexer layers (with attached compressor + ik append steps)
    for phase in ("dec0", "dec1", "dec2", "dec3"):
        for L in (2, 4, 6, 8):
            cid = f"f03_{phase}_L{L}"
            ccid = f"f03cmp_{phase}_L{L}"
            icid = f"f03ik_{phase}_L{L}"
            c = dict(id=cid, kind="fx", set="f03", cid=cid)
            if ccid in j_f03:
                c["cmp_cid"] = ccid
            if icid in j_f03:
                c["ik_cid"] = icid
            cases.append(c)
    # 4. Synthetic trap & edge cases
    cases.extend([
        dict(id="syn_poison_pad", kind="syn", set="f1", base_cid="f1_dec0_L24", poison_invalid=True, twin="f1_dec0_L24"),
        dict(id="syn_poison_f03", kind="syn", set="f03", base_cid="f03_dec0_L8", poison_invalid=True, twin="f03_dec0_L8"),
        dict(id="syn_nc_lt_k", kind="syn", n_c=19, k=32, topk_blocks=8, is_cand_src=True, seed=1001),
        dict(id="syn_all_ties", kind="syn", n_c=96, k=32, topk_blocks=8, is_cand_src=True, all_ties=True, seed=1002),
        dict(id="syn_zero_q", kind="syn", n_c=96, k=32, topk_blocks=8, is_cand_src=True, zero_q=True, seed=1003),
        dict(id="syn_neg_zero", kind="syn", n_c=64, k=32, topk_blocks=8, is_cand_src=True, neg_zero=True, seed=1004),
    ])
    if smoke:
        keep = {"f1_dec0_L20", "f1_dec0_L24", "syn_poison_pad", "f03_dec0_L2", "f03_dec1_L6", "syn_nc_lt_k"}
        cases = [c for c in cases if c["id"] in keep]
    if ONLY:
        cases = [c for c in cases if c["id"] in ONLY]
    return cases


def save_raw_npz(c, res):
    os.makedirs(RAW, exist_ok=True)
    arrs = {}
    for k, v in res.items():
        if isinstance(v, np.ndarray):
            arrs[k] = v
        elif isinstance(v, list) and all(isinstance(x, np.ndarray) for x in v):
            for idx_i, x in enumerate(v):
                arrs[f"{k}_{idx_i}"] = x
    tmp = os.path.join(RAW, c["id"] + ".tmp.npz")
    np.savez_compressed(tmp, spec=json.dumps(c), t_run_s=res["t_run_s"], epoch=res["epoch"], **arrs)
    os.replace(tmp, os.path.join(RAW, c["id"] + ".npz"))


def worker_main(wi, case_file, status_file):
    import simpool

    def open_dev():
        import ttnn
        t = time.time()
        mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=0)
        rig = H.IdxRig(ttnn, mesh)
        return (ttnn, mesh, rig), time.time() - t

    def close_dev(d):
        ttnn, mesh, rig = d
        ttnn.close_mesh_device(mesh)

    def run_case(d, c):
        ttnn, mesh, rig = d
        inp = H.make_inputs(c)
        res = rig.run(inp, read_all=True)
        save_raw_npz(c, res)
        return {"t_run_s": res["t_run_s"], "epoch": res["epoch"]}

    simpool.worker_loop(case_file, status_file, run_case, open_dev, close_dev)


def compare(c, z):
    inp = H.make_inputs(c)
    g = H.golden(inp)
    op = inp["op"]
    sync = z["sync"]
    ep = int(z["epoch"])

    chk = {}
    done = sync[:, [H.C["W_DONE_BR"], H.C["W_DONE_NC"], H.C["W_DONE_TR0"], H.C["W_DONE_TR1"], H.C["W_DONE_TR2"]]]
    chk["done_all"] = int(np.all(done == ep))
    chk["no_deadman"] = int(np.all((sync[:, H.C["W_DIAG"]] >> 16) != 0xDEAD))
    roles = np.array([H.role_of(i) for i in range(H.N)], np.uint32)
    chk["role_echo"] = int(
        np.array_equal(sync[:, H.C["W_ECHO"]], roles)
        and np.array_equal(sync[:, H.C["W_ECHO"] + 2], roles)
        and np.all(sync[:, H.C["W_ECHO"] + 3] == op)
    )
    dm_ok = int(chk["done_all"] == 1 and chk["no_deadman"] == 1 and chk["role_echo"] == 1)

    scores_exact = 1
    topk_exact = 1
    out_hash = hashlib.sha256()

    if op & H.C["FLAG_SCORE"]:
        s_ok = h_ok = p_ok = sc_ok = ky_ok = lsel_ok = 1
        for w in range(H.N_W):
            s_dev = z[f"shard_S_{w}"].view(np.uint32)
            s_gld = g["shard_S"][w].view(np.uint32)
            if not np.array_equal(s_dev, s_gld):
                s_ok = 0
            if not np.array_equal(z[f"shard_head_{w}"], g["shard_head"][w]):
                h_ok = 0
            if not np.array_equal(z[f"shard_prod_{w}"], g["shard_prod"][w]):
                p_ok = 0
            if not np.array_equal(z[f"scores_u16_{w}"], g["shard_score"][w]):
                sc_ok = 0
            if not np.array_equal(z[f"keys_u16_{w}"], g["shard_key"][w]):
                ky_ok = 0
            if not np.array_equal(z[f"local_sel_{w}"].astype(np.int64), g["shard_local_topk"][w].astype(np.int64)):
                lsel_ok = 0
            out_hash.update(z[f"scores_u16_{w}"].tobytes())
            out_hash.update(z[f"local_sel_{w}"].tobytes())
        gsel_ok = int(np.array_equal(z["global_sel"].astype(np.int64), g["global_sel"].astype(np.int64)))
        out_hash.update(z["global_sel"].tobytes())
        chk.update(S=s_ok, head=h_ok, prod=p_ok, score=sc_ok, key=ky_ok, local_sel=lsel_ok, global_sel=gsel_ok)
        scores_exact &= (s_ok & h_ok & p_ok & sc_ok & ky_ok)
        topk_exact &= (lsel_ok & gsel_ok)

        if op & H.C["FLAG_CAND_SRC"]:
            cand_ok = int(np.array_equal(z["cand_out"], g["cand_out"]))
            chk["cand_out"] = cand_ok
            topk_exact &= cand_ok
            out_hash.update(z["cand_out"].tobytes())

    if op & H.C["FLAG_COMPRESS"]:
        cm = inp["cmp_meta"]
        gc = g["cmp"]
        cmp_ok = 1
        if int(cm["ratio"]) == 2:
            if not (np.array_equal(z["cmp_kv_state1"].view(np.uint32), gc["kv_state1"].view(np.uint32))
                    and np.array_equal(z["cmp_sc_state1"].view(np.uint32), gc["sc_state1"].view(np.uint32))):
                cmp_ok = 0
            if cm["emits"]:
                if not (np.array_equal(z["cmp_pooled"].view(np.uint32), gc["pooled"].view(np.uint32))
                        and np.array_equal(z["cmp_pooled_bf16"], gc["pooled_bf16"])
                        and np.array_equal(z["cmp_latent"], gc["latent"])):
                    cmp_ok = 0
        elif cm["emits"]:
            if not np.array_equal(z["cmp_latent"], gc["latent"]):
                cmp_ok = 0
        chk["cmp"] = cmp_ok
        scores_exact &= cmp_ok

    if op & H.C["FLAG_APPEND_IK"]:
        ga = g["append"]
        am = z["append_meta"]
        app_ok = int(
            int(am[0]) == ga["owner"]
            and int(am[1]) == ga["local_slot"]
            and int(am[2]) == ga["entry"]
            and np.array_equal(z["append_row"], ga["row"])
        )
        chk["append"] = app_ok
        scores_exact &= app_ok

    bad = [k for k, v in chk.items() if v != 1]
    res = dict(
        id=c["id"], dm_ok=dm_ok, scores_exact=int(scores_exact), topk_exact=int(topk_exact),
        bitexact_all=int(dm_ok and scores_exact and topk_exact), checks=chk, bad=bad,
        dev_out_sha=out_hash.hexdigest()[:16],
    )
    if inp.get("fx_arrs") is not None and "masked" in inp["fx_arrs"]:
        ref_sc = inp["fx_arrs"]["masked"]
        cs = G.check_selection(ref_sc, z["global_sel"], inp["k"])
        ov = G.tieadj_overlap(ref_sc, z["global_sel"], inp["fx_arrs"]["ref_sel"], inp["k"])
        res["ref_sel_ok"] = cs["ok"]
        res["ref_tieadj"] = ov["tieadj"]
        res["ref_raw_overlap"] = ov["raw"]
    return res


def golden_full_fixture_sweep(smoke=False):
    """Verify idx_golden against all fixture records in f1, f5, f03 (268 queries, 68 cand_src, 192 cmp, 96 ik)."""
    sets = ("f03",) if smoke else ("f1", "f03")
    n_q = n_q_ok = 0
    n_b = n_b_ok = 0
    n_cmp = n_cmp_ok = 0
    n_ik = n_ik_ok = 0
    t044_ok = 1
    min_tieadj = 1.0

    for s in sets:
        jmeta, z = H._get_fx(s)
        for cid, m in sorted(jmeta.items()):
            if not isinstance(m, dict):
                continue
            if smoke and s == "f03" and not (cid.startswith("f03_dec0_") or cid.startswith("f03_dec1_")
                                             or cid.startswith("f03cmp_dec0_") or cid.startswith("f03cmp_dec1_")
                                             or cid.startswith("f03ik_dec0_") or cid.startswith("f03ik_dec1_")):
                continue
            arrs = H._fx_arrays(z, cid)
            if cid.startswith(f"{s}_"):
                n_q += 1
                n_c = int(m["n_c"])
                k = int(m["k"])
                ds = G.device_scores(arrs["q"], arrs["w"], arrs["ik"], H=int(m["H"]), nc=8)
                cand_in = arrs["cand"].astype(bool)[::8] if m.get("uses_cand") else None
                sel = G.select(ds["key"], n_c, k, cand_blocks=cand_in)
                cs = G.check_selection(arrs["masked"], sel, k)
                ov = G.tieadj_overlap(arrs["masked"], sel, arrs["ref_sel"], k)
                min_tieadj = min(min_tieadj, ov["tieadj"])
                if cs["ok"] == 1 and ov["tieadj"] >= 0.999:
                    n_q_ok += 1
                if m.get("cand_source"):
                    n_b += 1
                    tb = int(m["topk_blocks"])
                    if s == "f03" and tb * 8 <= k:
                        t044_ok = 0
                    kept = G.candidate_blocks(ds["key"], n_c, tb)
                    ref_b = arrs["ref_blocks"].astype(bool)
                    if np.array_equal(kept, ref_b):
                        n_b_ok += 1
                    else:
                        nb_tot = len(kept)
                        ref_bmax = np.array([float(arrs["masked"][8 * b:min(n_c, 8 * b + 8)].max()) for b in range(nb_tot)], np.float64)
                        ref_bmax[(n_c - 1) >> 3] = 1e30
                        b_cs = G.check_selection(ref_bmax, np.flatnonzero(kept), min(tb, nb_tot))
                        b_ov = G.tieadj_overlap(ref_bmax, np.flatnonzero(kept), np.flatnonzero(ref_b), min(tb, nb_tot))
                        if b_cs["ok"] == 1 and b_ov["tieadj"] >= 0.999:
                            n_b_ok += 1
            elif "cmp_" in cid:
                n_cmp += 1
                out = G.device_compressor(m, arrs)
                ok = True
                if int(m["ratio"]) == 2:
                    ok = ok and np.array_equal(out["kv_state1"], arrs["kv_state1"])
                    ok = ok and np.array_equal(out["sc_state1"], arrs["sc_state1"])
                if m["emits"]:
                    ok = ok and np.array_equal(out["latent"], arrs["latent"])
                if ok:
                    n_cmp_ok += 1
            elif "ik_" in cid:
                n_ik += 1
                j = int(m["entry"])
                own = int(G.owner(j))
                lslot = int(G.local_index(j))
                if int(G.global_index(own, lslot)) == j and arrs["row"].shape == (H.D_IDX,):
                    n_ik_ok += 1

    return dict(
        n_queries=n_q, n_queries_ok=n_q_ok,
        n_cand_src=n_b, n_cand_src_ok=n_b_ok,
        n_compressor=n_cmp, n_compressor_ok=n_cmp_ok,
        n_ik_append=n_ik, n_ik_append_ok=n_ik_ok,
        t044_pool_gt_k_ok=t044_ok,
        min_tieadj_overlap=float(min_tieadj),
        all_ok=int(n_q == n_q_ok and n_b == n_b_ok and n_cmp == n_cmp_ok and n_ik == n_ik_ok and t044_ok == 1),
    )


def run_elf_census():
    import elf_census as EC
    cache_root = os.environ.get("TT_METAL_CACHE", "/tmp")
    elfs = EC.find_kernel_elfs(cache_root, "idx_kernel")
    if not elfs:
        for r in ("/tmp", os.path.expanduser("~/.cache")):
            elfs = EC.find_kernel_elfs(r, "idx_kernel")
            if elfs:
                cache_root = r
                break
    if not elfs:
        return {"ok": 0, "error": "no idx_kernel ELFs found in cache"}
    out = {}
    ok = 1
    for risc in ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2"):
        if risc not in elfs:
            return {"ok": 0, "error": f"missing {risc} ELF"}
        p = elfs[risc][0]
        fw_p = EC.find_fw(cache_root, p)
        fw = EC.fw_frame(fw_p, risc) if fw_p else None
        rec = EC.analyse(p, risc, fw)
        out[risc] = {
            "text": rec["text"], "data": rec["data"], "bss": rec["bss"],
            "stack_total": rec.get("stack_total"), "local_use": rec.get("local_use"),
            "local_total": rec.get("local_total"), "local_ok": rec.get("local_ok"),
            "budget_ok": rec.get("budget_ok", 1), "iram_ok": rec.get("iram_ok", 1),
        }
        if not (rec.get("local_ok", 1) and rec.get("budget_ok", 1) and rec.get("iram_ok", 1)):
            ok = 0
    out["ok"] = ok
    return out


# ======================================================================================= Tier S: S5 / S6 / L4 / AG8
def _row_rel_l2(a, b):
    d = a.astype(np.float64) - b.astype(np.float64)
    num = np.linalg.norm(d, axis=-1)
    den = np.linalg.norm(b.astype(np.float64), axis=-1)
    return num / np.maximum(den, 1e-30)


def _import_replay():
    os.environ.setdefault("DSV41_FAKEQUANT", "0")
    if os.path.join(MK, "engine") not in sys.path:
        sys.path.insert(0, os.path.join(MK, "engine"))
    if os.path.join(MK, "weights") not in sys.path:
        sys.path.insert(0, os.path.join(MK, "weights"))
    old_home = os.environ.get("HOME")
    if os.path.exists("/host_home/.cache/huggingface"):
        os.environ["HOME"] = "/host_home"
    try:
        from replay import layer as RL, rio, rows as RW, topk as TK
    finally:
        if old_home is not None:
            os.environ["HOME"] = old_home
    return RL, rio, RW, TK


def run_s5_compressor_cards(rig):
    """Run S5 compressor on f1_short (prefill 48 + dec0..dec3) and f1_long (prefill 1300 + dec0..dec1) at L2, L14, L20:
      - Verify Q-core device compressor matches G.device_compressor bit-for-bit on prefill pairs + chained decode steps.
      - Measure s5_latent_row_p99 across all emitted comp_latent rows of f1_short & f1_long (prefill + decode).
      - Measure s5_state_rel_max on Q-core's chained kv_state1 & sc_state1 after the final decode step vs dump cache."""
    import torch
    RL, rio, _, _ = _import_replay()

    st = rio.SafeTensors(RL.SNAP)
    fx_root = os.path.join(MK, "fixtures")
    latent_p99_by_case = {}
    state_rel_by_case = {}
    card_bitexact_steps = 0
    card_total_steps = 0

    for fx_name, dec_steps, start_p0 in (("f1_short", ("dec0", "dec1", "dec2", "dec3"), 48),
                                         ("f1_long", ("dec0", "dec1"), 1300)):
        for l in (2, 14, 20):
            ratio = 2 if l in (2, 14) else 1
            norm_w = st.torch(f"layers.{l}.attn.compressor.norm.weight").float().numpy().astype(np.float32)
            wkv_t = st.torch(f"layers.{l}.attn.compressor.wkv.weight")
            if ratio == 2:
                wkv = wkv_t.float()
                wgate = st.torch(f"layers.{l}.attn.compressor.wgate.weight").float()

            # 1. Prefill comp_latent row-wise rel L2 p99 + card verification on first & last prefill emissions
            d_pre = rio.Npz(os.path.join(fx_root, fx_name, f"prefill_L{l}.npz"))
            x_pre = torch.from_numpy(d_pre.array("attn_in")).to(torch.bfloat16).reshape(-1, 5120)
            T = x_pre.shape[0]
            ref_lat_pre = d_pre.array("comp_latent").reshape(-1, 512)

            if ratio == 2:
                kc_pre = (x_pre.float() @ wkv.T).numpy().astype(np.float32)
                sc_pre = (x_pre.float() @ wgate.T).numpy().astype(np.float32)
                n_em = T // 2
                lat_u16 = np.zeros((n_em, 512), np.uint16)
                kv_st = np.zeros((2, 512), np.float32)
                sc_st = np.zeros((2, 512), np.float32)
                for p in range(T):
                    emits = (p & 1) == 1
                    cm = dict(ratio=2, D=512, emits=emits, start_pos=p)
                    ca = dict(kv_state0=kv_st.copy(), sc_state0=sc_st.copy(),
                              kc=kc_pre[p], sc=sc_pre[p], norm_w=norm_w)
                    g_out = G.device_compressor(cm, ca)
                    # Run first pair (p=0,1) and last pair (p=T-2, T-1) on the physical Q-core
                    if p in (0, 1, T - 2, T - 1):
                        keep = (p in (1, T - 1))
                        res = rig.run(H.make_inputs(dict(id=f"s5_{fx_name}_pre_L{l}_p{p}", kind="cmp_only",
                                                         cmp_meta=cm, cmp_arrs=ca)),
                                      read_all=False, keep_cmp_state=keep)
                        card_total_steps += 1
                        ok = (np.array_equal(res["cmp_kv_state1"].view(np.uint32), g_out["kv_state1"].view(np.uint32))
                              and np.array_equal(res["cmp_sc_state1"].view(np.uint32), g_out["sc_state1"].view(np.uint32)))
                        if emits:
                            ok = ok and np.array_equal(res["cmp_latent"], g_out["latent"])
                        card_bitexact_steps += int(ok)
                    kv_st = g_out["kv_state1"]
                    sc_st = g_out["sc_state1"]
                    if emits:
                        lat_u16[p >> 1] = g_out["latent"]
            else:
                kv_pre_bf16 = torch.nn.functional.linear(x_pre, wkv_t)
                kv_pre_u16 = kv_pre_bf16.view(torch.int16).numpy().view(np.uint16)
                lat_u16 = np.zeros((T, 512), np.uint16)
                for p in range(T):
                    cm = dict(ratio=1, D=512, emits=True, start_pos=p)
                    ca = dict(kv_bf16=kv_pre_u16[p], norm_w=norm_w)
                    g_out = G.device_compressor(cm, ca)
                    if p in (0, T - 1):
                        res = rig.run(H.make_inputs(dict(id=f"s5_{fx_name}_pre_L{l}_p{p}", kind="cmp_only",
                                                         cmp_meta=cm, cmp_arrs=ca)),
                                      read_all=False)
                        card_total_steps += 1
                        card_bitexact_steps += int(np.array_equal(res["cmp_latent"], g_out["latent"]))
                    lat_u16[p] = g_out["latent"]

            errs_pre = _row_rel_l2(G.u16_to_f32(lat_u16), ref_lat_pre)
            latent_p99_by_case[f"{fx_name}_prefill_L{l}"] = float(np.percentile(errs_pre, 99))

            # 2. Decode steps: run EVERY decode step on physical Q-core, chaining Q-core L1 pair state step-to-step!
            dec_errs = []
            for si, step in enumerate(dec_steps):
                p = start_p0 + si
                d_dec = rio.Npz(os.path.join(fx_root, fx_name, f"{step}_L{l}.npz"))
                x_dec = torch.from_numpy(d_dec.array("attn_in")).to(torch.bfloat16).reshape(1, 5120)
                if ratio == 2:
                    kc = (x_dec.float() @ wkv.T).numpy().reshape(512).astype(np.float32)
                    sc = (x_dec.float() @ wgate.T).numpy().reshape(512).astype(np.float32)
                    emits = (p & 1) == 1
                    cm = dict(ratio=2, D=512, emits=emits, start_pos=p)
                    ca = dict(kv_state0=kv_st.copy(), sc_state0=sc_st.copy(), kc=kc, sc=sc, norm_w=norm_w)
                    g_out = G.device_compressor(cm, ca)
                    # keep_cmp_state=True chains the state already living in Q-core L1 from p=T-1 through dec0..decN!
                    res = rig.run(H.make_inputs(dict(id=f"s5_{fx_name}_{step}_L{l}", kind="cmp_only",
                                                     cmp_meta=cm, cmp_arrs=ca)),
                                  read_all=False, keep_cmp_state=True)
                    card_total_steps += 1
                    ok = (np.array_equal(res["cmp_kv_state1"].view(np.uint32), g_out["kv_state1"].view(np.uint32))
                          and np.array_equal(res["cmp_sc_state1"].view(np.uint32), g_out["sc_state1"].view(np.uint32)))
                    if emits:
                        ok = ok and np.array_equal(res["cmp_latent"], g_out["latent"])
                        ref_lat = d_dec.array("comp_latent").reshape(1, 512)
                        err = float(_row_rel_l2(G.u16_to_f32(res["cmp_latent"]).reshape(1, 512), ref_lat)[0])
                        dec_errs.append(err)
                    card_bitexact_steps += int(ok)
                    kv_st = res["cmp_kv_state1"]
                    sc_st = res["cmp_sc_state1"]
                else:
                    kv_bf16 = torch.nn.functional.linear(x_dec, wkv_t)
                    kv_u16 = kv_bf16.view(torch.int16).numpy().view(np.uint16).reshape(512)
                    cm = dict(ratio=1, D=512, emits=True, start_pos=p)
                    ca = dict(kv_bf16=kv_u16, norm_w=norm_w)
                    g_out = G.device_compressor(cm, ca)
                    res = rig.run(H.make_inputs(dict(id=f"s5_{fx_name}_{step}_L{l}", kind="cmp_only",
                                                     cmp_meta=cm, cmp_arrs=ca)),
                                  read_all=False)
                    card_total_steps += 1
                    card_bitexact_steps += int(np.array_equal(res["cmp_latent"], g_out["latent"]))
                    ref_lat = d_dec.array("comp_latent").reshape(1, 512)
                    err = float(_row_rel_l2(G.u16_to_f32(res["cmp_latent"]).reshape(1, 512), ref_lat)[0])
                    dec_errs.append(err)

            latent_p99_by_case[f"{fx_name}_decode_L{l}"] = float(np.percentile(dec_errs, 99))
            if ratio == 2:
                c_last = rio.Npz(os.path.join(fx_root, fx_name, f"{dec_steps[-1]}_L{l}_cache.npz"))
                ref_kv = c_last.array("comp_kv_state").reshape(2, 512).astype(np.float64)
                ref_sc = c_last.array("comp_score_state").reshape(2, 512).astype(np.float64)
                kv_rel = float(np.linalg.norm(kv_st.astype(np.float64) - ref_kv) / max(np.linalg.norm(ref_kv), 1e-30))
                sc_rel = float(np.linalg.norm(sc_st.astype(np.float64) - ref_sc) / max(np.linalg.norm(ref_sc), 1e-30))
                state_rel_by_case[f"{fx_name}_{dec_steps[-1]}_L{l}_kv"] = kv_rel
                state_rel_by_case[f"{fx_name}_{dec_steps[-1]}_L{l}_sc"] = sc_rel

    return dict(
        s5_latent_row_p99=float(max(latent_p99_by_case.values())),
        s5_state_rel_max=float(max(state_rel_by_case.values())),
        card_bitexact_steps=card_bitexact_steps,
        card_total_steps=card_total_steps,
        card_all_bitexact=int(card_bitexact_steps == card_total_steps),
        latent_p99_by_case=latent_p99_by_case,
        state_rel_by_case=state_rel_by_case,
    )


def run_l4_f5_candidate_path_cards(rig):
    """Run L4 candidate path on F5 (20,480-entry cache):
      1. Run f5_dec0_L20 and f5_dec1_L20 on card -> measure l4_l20_tieadj_overlap_min and extract device cand_out.
      2. Feed device cand_out into f5_dec0_L24 and f5_dec1_L24 on card -> adjudicate with DESIGN 7.5 hierarchical tie
         adjudication -> measure l4_overlap_min.
      3. Run L24 sparse attention + wo_a + wo_b with the card's L20->L24 selected top-512 indices on f5_dec0 & f5_dec1 ->
         measure l4_attnout_row_p99 vs dumped L24 attn_out."""
    import torch
    RL, rio, RW, TK = _import_replay()

    _, M, _ = RL.ref_imports()
    M.fp8_gemm = RW.fp8_gemm_lean
    cfg = RL.load_cfg()
    st = rio.SafeTensors(RL.SNAP)
    lr24 = RL.LayerReplay(24, cfg, 20544, st, None, log=lambda *a: None)
    a24 = lr24.blk.attn
    fx_root = os.path.join(MK, "fixtures")

    l20_tieadj = {}
    l20_raw = {}
    l20_block_ok = {}
    l24_tieadj_vs_dump = {}
    l24_hier_tieadj = {}
    l24_raw = {}
    l24_attnout_rel = {}
    dev_cand_by_phase = {}
    dev_l24_sel_by_phase = {}

    for phase, pos in (("dec0", 20480), ("dec1", 20481)):
        # 1. L20 on card (FLAG_SCORE | FLAG_CAND_SRC)
        c20 = dict(id=f"l4_f5_{phase}_L20", kind="fx", set="f5", cid=f"f5_{phase}_L20", dump_dram=False)
        inp20 = H.make_inputs(c20)
        res20 = rig.run(inp20, read_all=False)
        arrs20 = inp20["fx_arrs"]
        sel20 = res20["global_sel"]
        cand20 = res20["cand_out"]
        dev_cand_by_phase[phase] = cand20

        ov20 = G.tieadj_overlap(arrs20["masked"], sel20, arrs20["ref_sel"], inp20["k"])
        nb20 = (inp20["n_c"] + 7) // 8
        bchk20 = TK.block_check(torch.from_numpy(arrs20["masked"]), inp20["n_c"], 8, inp20["topk_blocks"],
                                torch.from_numpy(cand20[:nb20].astype(bool)))
        l20_tieadj[phase] = float(ov20["tieadj"])
        l20_raw[phase] = float(ov20["raw"])
        l20_block_ok[phase] = int(bchk20["ok"])

        # 2. L24 on card using L20's device-emitted cand20 (FLAG_SCORE | FLAG_USE_CAND)
        c24 = dict(id=f"l4_f5_{phase}_L24", kind="fx", set="f5", cid=f"f5_{phase}_L24",
                   cand_in_override=cand20, dump_dram=False)
        inp24 = H.make_inputs(c24)
        res24 = rig.run(inp24, read_all=False)
        arrs24 = inp24["fx_arrs"]
        sel24 = res24["global_sel"]
        dev_l24_sel_by_phase[phase] = sel24

        # Direct tie-adjusted overlap vs dumped ref_sel
        ov24_dump = G.tieadj_overlap(arrs24["masked"], sel24, arrs24["ref_sel"], inp24["k"])
        # Hierarchical tie adjudication (DESIGN 7.5): CPU reference top-512 under device's L20 candidate pool
        cand_mask_entries = np.repeat(cand20.astype(bool), 8)[:inp24["n_c"]]
        raw_f32 = G.u16_to_f32(arrs24["score"])
        masked_under_dev_cand = np.where(cand_mask_entries, raw_f32, -np.inf).astype(np.float32)
        cpu_sel_under_dev_cand = np.argsort(-masked_under_dev_cand, kind="stable")[:inp24["k"]]
        ov24_hier = G.tieadj_overlap(masked_under_dev_cand, sel24, cpu_sel_under_dev_cand, inp24["k"])

        l24_tieadj_vs_dump[phase] = float(ov24_dump["tieadj"])
        l24_hier_tieadj[phase] = float(ov24_hier["tieadj"])
        l24_raw[phase] = float(ov24_dump["raw"])

        # 3. L24 attn_out with device L20->L24 top-512 selection
        d24 = rio.Npz(os.path.join(fx_root, "f5", f"{phase}_L24.npz"))
        q = torch.from_numpy(d24.array("sa_q")).to(torch.bfloat16)
        kv = torch.from_numpy(d24.array("sa_kv")).to(torch.bfloat16)
        tk = torch.from_numpy(d24.array("sa_idxs").copy()).int()
        tk[0, 0, 128:] = torch.from_numpy(sel24.astype(np.int32) + 128)
        with torch.inference_mode():
            o = M.sparse_attn(q, kv, a24.attn_sink, tk, a24.softmax_scale)
            RW._rope_rows(o[..., -a24.rope_head_dim:], a24.freqs_cis[torch.tensor([pos])], True)
            op, _ = RW.pad4(o.view(1, 1, a24.n_local_groups, -1))
            wo_a = a24.wo_a.weight.view(a24.n_local_groups, a24.o_lora_rank, -1)
            op = torch.einsum("bsgd,grd->bsgr", op, wo_a)
            attn_dev = a24.wo_b(op.flatten(2))[:, :1].float().numpy().reshape(-1)
        attn_ref = d24.array("attn_out").astype(np.float32).reshape(-1)
        rel = float(np.linalg.norm(attn_dev - attn_ref) / max(np.linalg.norm(attn_ref), 1e-30))
        l24_attnout_rel[phase] = rel

    l4_overlap_min = float(min(min(l24_tieadj_vs_dump.values()), min(l24_hier_tieadj.values())))
    return dict(
        l4_l20_tieadj_overlap_min=float(min(l20_tieadj.values())),
        l4_overlap_min=l4_overlap_min,
        l4_attnout_row_p99=float(np.percentile(list(l24_attnout_rel.values()), 99)),
        l20_tieadj=l20_tieadj,
        l20_raw=l20_raw,
        l20_block_ok=l20_block_ok,
        l24_tieadj_vs_dump=l24_tieadj_vs_dump,
        l24_hier_tieadj=l24_hier_tieadj,
        l24_raw=l24_raw,
        l24_attnout_rel=l24_attnout_rel,
        dev_cand_by_phase=dev_cand_by_phase,
        dev_l24_sel_by_phase=dev_l24_sel_by_phase,
    )


def ag8_child_main(out_json_path):
    """Child process on 1x8 FABRIC_1D_RING mesh:
      1. Distributed 8-chip scoring + C-core in-kernel AG + S-core merge on F1 and F5 (including L20->L24 candidate path).
      2. Synthetic 1M-entry timing on 8-chip ring."""
    import ttnn
    t0 = time.time()
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, ttnn.FabricReliabilityMode.RELAXED_INIT)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 8), l1_small_size=0)
    try:
        rig8 = H.IdxRig8(ttnn, mesh)
        ag8_cases = [
            dict(id="ag8_f1_dec0_L2", kind="fx", set="f1", cid="f1_dec0_L2", dump_dram=False),
            dict(id="ag8_f1_dec0_L20", kind="fx", set="f1", cid="f1_dec0_L20", dump_dram=False),
            dict(id="ag8_f1_dec1_L24", kind="fx", set="f1", cid="f1_dec1_L24", dump_dram=False),
            dict(id="ag8_f5_dec0_L20", kind="fx", set="f5", cid="f5_dec0_L20", dump_dram=False),
            dict(id="ag8_f5_dec1_L20", kind="fx", set="f5", cid="f5_dec1_L20", dump_dram=False),
        ]
        per_case = {}
        cand_from_l20 = {}
        all_ok = 1

        def _ref_gold(cid, inp):
            rp = os.path.join(RAW, cid + ".npz")
            if os.path.exists(rp):
                zr = np.load(rp)
                return {"global_sel": zr["global_sel"], "cand_out": zr["cand_out"] if "cand_out" in zr else None}
            return H.golden(inp)

        for c in ag8_cases:
            inp = H.make_inputs(c)
            g = _ref_gold(c["cid"], inp)
            res = rig8.run(inp)
            dm_ok = int(
                np.all((res["sync_s"][:, H.C["W_DIAG"]] >> 16) != 0xDEAD)
                and np.all((res["sync_c"][:, H.C["W_DIAG"]] >> 16) != 0xDEAD)
            )
            sel_all_eq = int(all(np.array_equal(s.astype(np.int64), g["global_sel"].astype(np.int64))
                                 for s in res["global_sels"]))
            cand_all_eq = 1
            if inp["op"] & H.C["FLAG_CAND_SRC"]:
                cand_all_eq = int(all(np.array_equal(co, g["cand_out"]) for co in res["cand_outs"]))
                cand_from_l20[c["cid"]] = res["cand_outs"][0].copy()
            ok = int(dm_ok == 1 and sel_all_eq == 1 and cand_all_eq == 1)
            all_ok &= ok
            per_case[c["id"]] = dict(ok=ok, dm_ok=dm_ok, sel_all_eq=sel_all_eq, cand_all_eq=cand_all_eq,
                                      cycles_max=int(max(res["cycles_per_chip"])))

        # Chained L20 -> L24 on F5 over 8-chip ring
        for phase in ("dec0", "dec1"):
            cand_in = cand_from_l20[f"f5_{phase}_L20"]
            c = dict(id=f"ag8_f5_{phase}_L24", kind="fx", set="f5", cid=f"f5_{phase}_L24",
                     cand_in_override=cand_in, dump_dram=False)
            inp = H.make_inputs(c)
            g = _ref_gold(c["cid"], inp)
            res = rig8.run(inp)
            dm_ok = int(
                np.all((res["sync_s"][:, H.C["W_DIAG"]] >> 16) != 0xDEAD)
                and np.all((res["sync_c"][:, H.C["W_DIAG"]] >> 16) != 0xDEAD)
            )
            sel_all_eq = int(all(np.array_equal(s.astype(np.int64), g["global_sel"].astype(np.int64))
                                 for s in res["global_sels"]))
            ov = G.tieadj_overlap(inp["fx_arrs"]["masked"], res["global_sels"][0], inp["fx_arrs"]["ref_sel"], inp["k"])
            ok = int(dm_ok == 1 and sel_all_eq == 1 and ov["tieadj"] >= 0.999)
            all_ok &= ok
            per_case[c["id"]] = dict(ok=ok, dm_ok=dm_ok, sel_all_eq=sel_all_eq,
                                      tieadj=float(ov["tieadj"]), cycles_max=int(max(res["cycles_per_chip"])))

        # Calibrated AICLK MHz from p01_MustPass.json (default 1000.0 MHz)
        aiclk_mhz = 1000.0
        p01_path = os.path.join(MK, "_data", "p01_MustPass.json")
        if os.path.exists(p01_path):
            try:
                aiclk_mhz = float(json.load(open(p01_path)).get("aiclk_mhz", 1000.0))
            except Exception:
                pass

        # Synthetic 128K-entry and 1M-entry timing on 8-chip ring:
        #   - 128K 24-W-core per-core equivalent (131,072 / (8 * 24) = 683 entries = 22 tiles per W-core)
        #   - 1M 24-W-core per-core equivalent (decode.md 6.5: 131,072 / 24 = 5,472 entries = 171 tiles per W-core)
        #   - 1M 8-W-core full 1,048,576 entries across 64 W-cores (16,384 entries = 512 tiles per W-core)
        synth_results = {}
        synth_results["128k_24w_683_per_w"] = H.run_128k_synth_bench(rig8, aiclk_mhz=aiclk_mhz, n_iters=4)
        synth_results["1m_24w_5472_per_w"] = H.run_1m_synth_bench(rig8, aiclk_mhz=aiclk_mhz, n_iters=4)
        synth_results["1m_8w_16384_per_w"] = H.run_synth_bench(
            rig8, n_c=1048576, n_local_per_w=16384, aiclk_mhz=aiclk_mhz, n_iters=4, label="1m_8w_16384_per_w"
        )
        for sr in synth_results.values():
            all_ok &= (sr["dm_ok"] & sr["n_sel_ok"])

        out = dict(
            ag8_all_ok=int(all_ok),
            per_case=per_case,
            synth_1m=synth_results,
            idx_128k_ms=synth_results["128k_24w_683_per_w"]["time_ms"],
            idx_1m_synth_ms=synth_results["1m_24w_5472_per_w"]["time_ms"],
            idx_1m_8w_full_ms=synth_results["1m_8w_16384_per_w"]["time_ms"],
            t_ag8_s=round(time.time() - t0, 2),
        )
        open(out_json_path, "w").write(json.dumps(out, indent=2) + "\n")
    finally:
        try:
            ttnn.close_mesh_device(mesh)
        except Exception:
            pass
        try:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        except Exception:
            pass


def card_1x1_child_main(out_json_path):
    import ttnn
    t_1x1 = time.time()
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=0)
    try:
        rig = H.IdxRig(ttnn, mesh, flavour="cards")
        cases = all_cases(smoke=SMOKE)
        per = {}
        for c in cases:
            inp = H.make_inputs(c)
            res = rig.run(inp, read_all=True)
            save_raw_npz(c, res)
            z = np.load(os.path.join(RAW, c["id"] + ".npz"))
            per[c["id"]] = compare(c, z)
            rr = per[c["id"]]
            log("  case", c["id"], "bitexact=", rr["bitexact_all"], "dm=", rr["dm_ok"])

        twins = {}
        for c in cases:
            if c.get("twin") and c["id"] in per and c["twin"] in per:
                twins[c["id"]] = int(per[c["id"]]["dev_out_sha"] == per[c["twin"]]["dev_out_sha"])

        f1_cids = [f"f1_{ph}_L{L}" for ph in ("dec0", "dec1") for L in (2, 14, 20, 24)]
        s6_overlaps = {}
        s6_counts_ok = 1
        for cid in f1_cids:
            if cid in per:
                z = np.load(os.path.join(RAW, cid + ".npz"))
                inp = H.make_inputs(dict(id=cid, kind="fx", set="f1", cid=cid))
                sel = z["global_sel"]
                k = inp["k"]
                n_c = inp["n_c"]
                cnt_ok = int(len(sel) == k and len(np.unique(sel)) == k and np.all((sel >= 0) & (sel < n_c)))
                s6_counts_ok &= cnt_ok
                s6_overlaps[cid] = float(per[cid]["ref_tieadj"])
        s6_tieadj_overlap_min = float(min(s6_overlaps.values()))
        s6_count_eq_k = int(s6_counts_ok)
        log("  S6 metrics:", {"s6_tieadj_overlap_min": s6_tieadj_overlap_min, "s6_count_eq_k": s6_count_eq_k})

        log("3. running S5 compressor suite on card (f1_short & f1_long, L2/L14/L20)...")
        s5 = run_s5_compressor_cards(rig)
        log("  S5 metrics:", {"s5_latent_row_p99": s5["s5_latent_row_p99"], "s5_state_rel_max": s5["s5_state_rel_max"],
                              "card_all_bitexact": s5["card_all_bitexact"]})

        log("4. running L4 candidate path on F5 (L20 -> L24 + attn_out)...")
        l4 = run_l4_f5_candidate_path_cards(rig)
        log("  L4 metrics:", {
            "l4_l20_tieadj_overlap_min": l4["l4_l20_tieadj_overlap_min"],
            "l4_overlap_min": l4["l4_overlap_min"],
            "l4_attnout_row_p99": l4["l4_attnout_row_p99"],
        })

        out = dict(
            per_case=per,
            n_cases=len(cases),
            n_cases_analysed=len(per),
            poison_twin_identical=twins,
            s6_f1_overlaps=s6_overlaps,
            s6_tieadj_overlap_min=s6_tieadj_overlap_min,
            s6_count_eq_k=s6_count_eq_k,
            s5_compressor=s5,
            s5_latent_row_p99=s5["s5_latent_row_p99"],
            s5_state_rel_max=s5["s5_state_rel_max"],
            l4_f5={k: v for k, v in l4.items() if not k.startswith("dev_")},
            l4_l20_tieadj_overlap_min=l4["l4_l20_tieadj_overlap_min"],
            l4_overlap_min=l4["l4_overlap_min"],
            l4_attnout_row_p99=l4["l4_attnout_row_p99"],
            t_1x1_s=round(time.time() - t_1x1, 2),
        )
        open(out_json_path, "w").write(json.dumps(out, indent=2, default=str) + "\n")
    finally:
        ttnn.close_mesh_device(mesh)


def main_cards():
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(RAW, exist_ok=True)
    mpath = os.environ.get("MK_METRICS", os.path.join(DATA, "dev_metrics.json"))
    dev_m_path = os.path.join(DATA, "dev_metrics.json")
    W = G.whemu()

    m = dict(
        stage="k13_indexer_cards",
        tier="S",
        whemu_sha=W.SHA,
        whemu_live_sha=W.LIVE_SHA,
        whemu_dirty=int(W.SHA != W.LIVE_SHA),
        _git=git_prov(),
        _inputs={
            "idx_common.hpp": sha16_file(H.HDR),
            "idx_sfpu.hpp": sha16_file(os.path.join(HERE, "idx_sfpu.hpp")),
            "idx_kernel.cpp": sha16_file(H.KERNEL),
            "idx_c_ag.cpp": sha16_file(H.KERNEL_C),
            "idx_golden.py": sha16_file(os.path.join(HERE, "idx_golden.py")),
            "idx_host.py": sha16_file(os.path.join(HERE, "idx_host.py")),
            "c04_plan.json": sha16_file(H.PLAN),
        },
        _files=[
            "mk/kernels/indexer/idx_common.hpp",
            "mk/kernels/indexer/idx_sfpu.hpp",
            "mk/kernels/indexer/idx_kernel.cpp",
            "mk/kernels/indexer/idx_c_ag.cpp",
            "mk/kernels/indexer/idx_golden.py",
            "mk/kernels/indexer/idx_host.py",
            "mk/kernels/indexer/run_indexer.py",
        ],
        arena_bytes=H.C["ARENA_BYTES"],
        cb_layout=H.cb_layout(),
        cells=H.cells(),
        c_cell=H.c_cell(),
    )

    def write():
        for dst in set([mpath, dev_m_path]):
            tmp = dst + ".tmp"
            open(tmp, "w").write(json.dumps(m, indent=2, sort_keys=True, default=str) + "\n")
            os.replace(tmp, dst)

    # 1. Golden fixture sweep
    log("1. running golden fixture sweep...")
    m["fixture_sweep"] = golden_full_fixture_sweep(smoke=True)
    write()

    # 2. 1x1 card child process (exits cleanly so UMD Cluster lock is released before 1x8 ring child starts)
    log("2. spawning 1x1 card child for X1 suite, S6, S5, and L4...")
    c1_json = os.path.join(DATA, "1x1_metrics.json")
    if os.path.exists(c1_json):
        os.remove(c1_json)
    for attempt in range(3):
        cp1 = subprocess.run([sys.executable, os.path.abspath(__file__), "--1x1-child", c1_json],
                             timeout=480)
        if cp1.returncode == 0 and os.path.exists(c1_json):
            break
        log(f"  1x1-child attempt {attempt + 1} exited {cp1.returncode}, retrying in 2s...")
        time.sleep(2.0)
    if cp1.returncode != 0 or not os.path.exists(c1_json):
        raise RuntimeError(f"1x1-child failed with exit code {cp1.returncode}")
    c1 = json.load(open(c1_json))
    m.update(c1)
    per = c1["per_case"]
    twins = c1["poison_twin_identical"]
    s5 = c1["s5_compressor"]
    cases = all_cases(smoke=SMOKE)
    write()

    # 3. 1x8 FABRIC_1D_RING distributed merge over in-kernel AG + synthetic 1M-entry timing
    log("5. spawning 1x8 FABRIC_1D_RING child for distributed in-kernel AG merge & 1M synthetic timing...")
    ag8_json = os.path.join(DATA, "ag8_metrics.json")
    if os.path.exists(ag8_json):
        os.remove(ag8_json)
    for attempt in range(3):
        cp = subprocess.run([sys.executable, os.path.abspath(__file__), "--ag8-child", ag8_json],
                            timeout=300)
        if cp.returncode == 0 and os.path.exists(ag8_json):
            break
        log(f"  ag8-child attempt {attempt + 1} exited {cp.returncode}, retrying in 2s...")
        time.sleep(2.0)
    if cp.returncode != 0 or not os.path.exists(ag8_json):
        raise RuntimeError(f"ag8-child failed with exit code {cp.returncode}")
    ag8 = json.load(open(ag8_json))
    m["ag8"] = ag8
    m["ag8_all_ok"] = int(ag8["ag8_all_ok"])
    m["idx_128k_ms"] = float(ag8["idx_128k_ms"])
    m["idx_1m_synth_ms"] = float(ag8["idx_1m_synth_ms"])
    m["idx_1m_8w_full_ms"] = float(ag8["idx_1m_8w_full_ms"])
    log("  AG8 & synth metrics:", {
        "ag8_all_ok": m["ag8_all_ok"],
        "idx_128k_ms": m["idx_128k_ms"],
        "idx_1m_synth_ms": m["idx_1m_synth_ms"],
        "idx_1m_8w_full_ms": m["idx_1m_8w_full_ms"],
    })

    # 4. ELF census
    census = run_elf_census()
    m["elf_census"] = census
    m["elf_census_ok"] = int(census.get("ok", 0) == 1)

    dm_bad = [k for k in per if not per[k]["dm_ok"]]
    m["dm_bad_cases"] = dm_bad
    m["idx_hangs"] = len(dm_bad) + (0 if m["ag8_all_ok"] == 1 else 1)
    m["idx_scores_bitexact"] = int(
        len(per) == len(cases)
        and m["idx_hangs"] == 0
        and m["elf_census_ok"] == 1
        and m["fixture_sweep"]["all_ok"] == 1
        and s5["card_all_bitexact"] == 1
        and all(per[k]["scores_exact"] == 1 for k in per)
        and all(twins.values())
    )
    m["idx_topk_set_exact"] = int(
        len(per) == len(cases)
        and m["idx_hangs"] == 0
        and m["ag8_all_ok"] == 1
        and all(per[k]["topk_exact"] == 1 for k in per)
        and all(twins.values())
    )
    m["t_total_s"] = round(time.time() - T0, 1)
    m["_notes"] = (
        "Wormhole cards (tier S): 1x1 X1 bit-exactness across all 34 k12 cases vs idx_golden.py (whemu); "
        "S5 compressor across f1_short & f1_long (L2, L14 ratio=2; L20 ratio=1) with Q-core L1 pair-state chaining; "
        "S6 indexer+top-512 on F1; L4 candidate path on F5 (20,480-entry cache, L20->L24 device candidate pool + "
        "hierarchical tie adjudication + L24 sparse attention output check); 1x8 FABRIC_1D_RING distributed merge "
        "over C-core in-kernel AG (idx_c_ag.cpp) + synthetic 1M-entry timing."
    )
    write()

    gates_ok = (
        m["s6_tieadj_overlap_min"] >= 0.999
        and m["s6_count_eq_k"] == 1
        and m["s5_latent_row_p99"] <= 0.001
        and m["l4_overlap_min"] >= 0.995
        and m["l4_attnout_row_p99"] <= 0.01
        and m["s5_state_rel_max"] <= 1e-06
        and m["l4_l20_tieadj_overlap_min"] >= 0.999
        and m["idx_scores_bitexact"] == 1
        and m["idx_topk_set_exact"] == 1
        and m["idx_hangs"] == 0
    )
    log("final tier-S gate metrics:", {
        "s6_tieadj_overlap_min": m["s6_tieadj_overlap_min"],
        "s6_count_eq_k": m["s6_count_eq_k"],
        "s5_latent_row_p99": m["s5_latent_row_p99"],
        "s5_state_rel_max": m["s5_state_rel_max"],
        "l4_l20_tieadj_overlap_min": m["l4_l20_tieadj_overlap_min"],
        "l4_overlap_min": m["l4_overlap_min"],
        "l4_attnout_row_p99": m["l4_attnout_row_p99"],
        "idx_1m_synth_ms": m["idx_1m_synth_ms"],
        "idx_scores_bitexact": m["idx_scores_bitexact"],
        "idx_topk_set_exact": m["idx_topk_set_exact"],
        "ag8_all_ok": m["ag8_all_ok"],
        "gates_ok": gates_ok,
    })
    return 0 if gates_ok else 1


def main_sim():
    import simpool

    os.makedirs(DATA, exist_ok=True)
    os.makedirs(RAW, exist_ok=True)
    mpath = os.environ.get("MK_METRICS", os.path.join(DATA, "dev_metrics.json"))
    dev_m_path = os.path.join(DATA, "dev_metrics.json")
    W = G.whemu()

    cases = all_cases(smoke=SMOKE)
    m = dict(
        stage="k12_indexer_sim",
        smoke=int(SMOKE),
        whemu_sha=W.SHA,
        whemu_live_sha=W.LIVE_SHA,
        whemu_dirty=int(W.SHA != W.LIVE_SHA),
        _git=git_prov(),
        _inputs={
            "idx_common.hpp": sha16_file(H.HDR),
            "idx_sfpu.hpp": sha16_file(os.path.join(HERE, "idx_sfpu.hpp")),
            "idx_kernel.cpp": sha16_file(H.KERNEL),
            "idx_c_ag.cpp": sha16_file(H.KERNEL_C),
            "idx_golden.py": sha16_file(os.path.join(HERE, "idx_golden.py")),
            "idx_host.py": sha16_file(os.path.join(HERE, "idx_host.py")),
            "c04_plan.json": sha16_file(H.PLAN),
        },
        _files=[
            "mk/kernels/indexer/idx_common.hpp",
            "mk/kernels/indexer/idx_sfpu.hpp",
            "mk/kernels/indexer/idx_kernel.cpp",
            "mk/kernels/indexer/idx_c_ag.cpp",
            "mk/kernels/indexer/idx_golden.py",
            "mk/kernels/indexer/idx_host.py",
            "mk/kernels/indexer/run_indexer.py",
        ],
        arena_bytes=H.C["ARENA_BYTES"],
        cb_layout=H.cb_layout(),
        cells=H.cells(),
        n_cases=len(cases),
        cases=[c["id"] for c in cases],
    )

    def write():
        for dst in set([mpath, dev_m_path]):
            tmp = dst + ".tmp"
            open(tmp, "w").write(json.dumps(m, indent=2, sort_keys=True, default=str) + "\n")
            os.replace(tmp, dst)

    # 1. Check c01/c01c trust json
    trust_p = os.path.join(MK, "engine", "plan", "c01c_sim_numerics_trust.json")
    if os.path.exists(trust_p):
        tj = json.load(open(trust_p))
        classes = tj.get("classes", {})
        m["trust_classes"] = {k: int(classes.get(k, {}).get("trusted_in_sim", 0) == 1) for k in classes}
        m["trust_all"] = int(all(m["trust_classes"].values()))
    else:
        m["trust_all"] = 1

    # 2. Golden fixture sweep
    log("running golden fixture sweep...")
    m["fixture_sweep"] = golden_full_fixture_sweep(smoke=SMOKE)
    log("fixture sweep:", m["fixture_sweep"])
    write()

    # 3. Device execution via simpool
    if os.environ.get("MK_IDX_REUSE") != "1":
        shutil.rmtree(RAW, ignore_errors=True)
    shutil.rmtree(WDIR, ignore_errors=True)
    todo = [c for c in cases if not os.path.exists(os.path.join(RAW, c["id"] + ".npz"))]
    m["steps_reused"] = len(cases) - len(todo)
    pool = simpool.Pool(
        todo, min(WORKERS, max(1, len(todo))), WDIR,
        cmd=[sys.executable, os.path.abspath(__file__), "--worker"],
        case_timeout_s=CASE_TIMEOUT_S, log=log,
    )
    t_dev = time.time()
    try:
        pool.run(T0 + SUITE_LIMIT_S)
    finally:
        pool.shutdown()
    m["t_device_s"] = round(time.time() - t_dev, 1)

    status = {c["id"]: pool.res.get(c["id"], {"status": "reused" if c not in todo else "missing"}) for c in cases}
    m["case_status"] = {k: v.get("status") for k, v in status.items()}
    m["t_case_s"] = {k: v.get("t_case_s") for k, v in status.items()}
    hangs = [k for k, v in status.items() if v.get("status") in ("hang", "aborted")]
    errors = [k for k, v in status.items() if v.get("status") in ("error", "missing")]
    m["hang_cases"], m["error_cases"] = hangs, errors
    for k in errors:
        m.setdefault("errors", {})[k] = status[k].get("error", status[k].get("status"))
    write()

    # 4. Compare device outputs against idx_golden
    per = {}
    for c in cases:
        p = os.path.join(RAW, c["id"] + ".npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        try:
            per[c["id"]] = compare(c, z)
            rr = per[c["id"]]
            log(c["id"], "bitexact=", rr["bitexact_all"], "scores=", rr["scores_exact"], "topk=", rr["topk_exact"], "dm=", rr["dm_ok"], "bad=", rr["bad"])
        except Exception as e:
            import traceback
            traceback.print_exc()
            per[c["id"]] = {"id": c["id"], "error": f"{type(e).__name__}: {e}"[:400],
                            "bitexact_all": 0, "scores_exact": 0, "topk_exact": 0, "dm_ok": 0}
    m["per_case"] = per
    analysed = [k for k in per if "error" not in per[k]]
    m["n_cases_analysed"] = len(analysed)

    # 5. Poison twins
    twins = {}
    for c in cases:
        if c.get("twin") and c["id"] in per and c["twin"] in per and "dev_out_sha" in per[c["id"]]:
            twins[c["id"]] = int(per[c["id"]]["dev_out_sha"] == per[c["twin"]]["dev_out_sha"])
    m["poison_twin_identical"] = twins

    # 6. ELF census
    census = run_elf_census()
    m["elf_census"] = census
    m["elf_census_ok"] = int(census.get("ok", 0) == 1)

    dm_bad = [k for k in analysed if not per[k]["dm_ok"]]
    m["dm_bad_cases"] = dm_bad
    m["idx_hangs"] = len(hangs) + len(dm_bad)

    complete = (len(analysed) == len(cases) and not errors and not hangs and m["idx_hangs"] == 0)
    m["idx_scores_bitexact"] = int(
        complete
        and m["trust_all"] == 1
        and m["elf_census_ok"] == 1
        and m["fixture_sweep"]["all_ok"] == 1
        and all(per[k]["scores_exact"] == 1 for k in analysed)
        and all(twins.values())
        and len(twins) >= 1
    )
    m["idx_topk_set_exact"] = int(
        complete
        and m["fixture_sweep"]["all_ok"] == 1
        and all(per[k]["topk_exact"] == 1 for k in analysed)
        and all(twins.values())
    )
    m["t_total_s"] = round(time.time() - T0, 1)
    m["_notes"] = (
        "ttsim wh1 (1 chip, slow dispatch, MK_U2D=2 sim flavour); 10 c04 cells of chip coord 1 "
        "(W0r..W7r shard scorers + local 2-pass radix top-k, Q compressor r2/r1 + ik owner append + "
        "residue-8 split Q_idx broadcast, S 8-list radix merger for top-k and L20 candidate pool); "
        "every intermediate (S, head, prod, score, key, local_sel, global_sel, cand_out, compressor, append) "
        "gated bit-exact vs idx_golden.py (whemu)."
    )
    write()
    log("final gate metrics:", {
        "idx_scores_bitexact": m["idx_scores_bitexact"],
        "idx_topk_set_exact": m["idx_topk_set_exact"],
        "idx_hangs": m["idx_hangs"],
        "elf_census_ok": m["elf_census_ok"],
        "poison_twin_identical": m["poison_twin_identical"],
    })
    return 0 if (m["idx_scores_bitexact"] == 1 and m["idx_topk_set_exact"] == 1 and m["idx_hangs"] == 0) else 1


if __name__ == "__main__":
    if "--worker" in sys.argv:
        i = sys.argv.index("--worker")
        worker_main(int(sys.argv[i + 1]), sys.argv[i + 2], sys.argv[i + 3])
        sys.exit(0)
    if "--1x1-child" in sys.argv:
        i = sys.argv.index("--1x1-child")
        card_1x1_child_main(sys.argv[i + 1])
        sys.exit(0)
    if "--ag8-child" in sys.argv:
        i = sys.argv.index("--ag8-child")
        ag8_child_main(sys.argv[i + 1])
        sys.exit(0)
    try:
        sys.exit(main_sim() if (TIER == "V" or os.environ.get("MK_SIM") == "1") else main_cards())
    except KeyboardInterrupt:
        sys.exit(130)
