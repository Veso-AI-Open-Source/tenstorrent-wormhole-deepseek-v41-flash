#!/usr/bin/env python3
"""Real-data slice 3b (route B): every dense resident matvec of a real layer, from the real store, on all 8 chips.

The k03 W and reducer kernels stream the raw store bytes. The host stands in for two things only: the collectives (it
gathers or sums the chip results) and SwiGLU on the shared expert. Everything else is the card.

Recorded gates:
  attn_out:   k11 output (slice 3a) -> wo_a -> wo_b -> sum over chips, rel <= 1% (S8 row bound is 0.5% p99)
  shared_out: ffn_in -> shared w1, w3 -> SwiGLU -> shared w2 -> sum over chips, rel <= 5e-3
Host gates, every matvec: rel vs an fp64 product of the same store weights <= 1e-3.

Widths over 64 output tiles run as several launches because the k03 Phase holds at most 8 reducers. Their spans are
summed, so those numbers carry extra launch-to-launch stream restarts. The fused megakernel would not.

Run: mk/harness/tools/tt_run.sh --dev mk/engine/decode/real_slice_dense.py --cases 0:dec0,3:dec0,20:dec0,39:dec0
"""
import argparse
import json
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import real_slice_router as RR  # noqa: E402

K, MP, RF = RR.K, RR.MP, RR.RF
MK, FX, RES = RR.MK, RR.FX, RR.RES
TMP = os.path.join(MK, "tmp", "real")
AICLK_MHZ = 985.37
JMAX = 64
LIMIT = 10.0
POST = {}


def log(*a):
    print("[real_dense]", *a, flush=True)


class Lay:
    def __init__(self, store, geom, layer):
        self.store, self.layer = store, layer
        self.bp = geom.layer_bank_plan(layer)
        self.by_name = {m["name"]: i for i, m in enumerate(self.bp["matvecs"])}
        self.res_off = []
        for ci in range(K.N_CHIPS):
            ldt = open(os.path.join(RES, f"chip{ci}", "ldt.bin"), "rb").read()
            self.res_off.append(list(RF.unpack_ldt_row(ldt[layer * 256:(layer + 1) * 256], verify_crc=False)["res_off"]))
        self.cache = {}

    def weights(self, name, ci):
        """fp64 [Kt*32, J*32] host copy of one chip's matvec, read from the same bytes the cards hold."""
        if (name, ci) in self.cache:
            return self.cache[(name, ci)]
        o = self.by_name[name]
        m = self.bp["matvecs"][o]
        mhc = m["fl"] == "mhc"
        a = np.zeros((m["Kt"], m["J"], 1024), np.uint16)
        b2 = np.zeros((m["Kt"], m["J"], 1024), np.uint16) if mhc else None
        for b in range(12):
            pb = int(K.CHIP_WPAIRS[ci][b]["bank"])
            t0 = self.res_off[ci][b] // 2048
            for u in self.bp["banks"][b]:
                if u["matvec_ord"] != o:
                    continue
                src = self.store.img[ci, pb::12][t0 + u["bank_tile_off"]:t0 + u["bank_tile_off"] + u["n_tiles"]]
                if mhc:
                    a[u["ks_idx"], u["js_idx"]] = src[0::2]
                    b2[u["ks_idx"], u["js_idx"]] = src[1::2]
                else:
                    a[u["ks_idx"], u["js_idx"]] = src
        w = RF.from_bf16_bits(RF.untilize_bf16(a)).astype(np.float64)
        if mhc:
            w = w + RF.from_bf16_bits(RF.untilize_bf16(b2)).astype(np.float64)
        self.cache[(name, ci)] = w
        return w


def run_mats(mdev, lay, specs, acts):
    """One launch. specs: [(name, j0, J)]. acts[ci]: [n_act*32] bf16-exact values for that chip. Returns (results, span_us)."""
    ttnn = mdev.ttnn
    mats, ords = [], []
    for name, j0, J in specs:
        o = lay.by_name[name]
        m = lay.bp["matvecs"][o]
        ords.append((o, m, j0))
        mats.append(K.M(m["fl"], m["Kt"], J, min(24, m["Kt"]), bct=m["bct"], act0=0, JR=min(J, 8), RH=8))
    n_act = max(m["Kt"] for _, m, _ in ords)
    case = K.C(f"real_{lay.layer}_{specs[0][0]}_{specs[0][1]}", mats, [K.A_(0, n_act)], wfmt="bf16", out="fp32")
    phases = []
    for ci in range(K.N_CHIPS):
        ph = K.make_phase_chip(case, ci)
        for b, units in ph.banks.items():
            for u in units:
                o, m, j0 = ords[u["mat"]]
                v = next(q for q in lay.bp["banks"][b] if q["matvec_ord"] == o and q["s"] == u["s"])
                assert (u["k0"], u["nk"]) == (v["k0"], v["nk"]), (u["k0"], u["nk"], v["k0"], v["nk"])
                assert j0 % m["bct"] == 0, (j0, m["bct"])
                u["soff_tiles"] = lay.res_off[ci][b] // 2048 + v["bank_tile_off"] + j0 * u["nk"]
        phases.append(ph)
    # Same as K.setup_l1_mesh, with activations per chip
    mdev.reset_dirty()
    w_tab = MP.cbcfg_table({cb: e[:4] for cb, e in K.w_cb_entries(case).items()}, mdev.A)
    r_tab = MP.cbcfg_table({cb: e[:4] for cb, e in K.red_cb_entries(case).items()}, mdev.A)
    p32 = struct.pack("<I", K.POISON32)
    land_off, land_bytes, out_off, out_page = K.red_geom(case["RH"], case["out"])
    for ci, ph in enumerate(phases):
        act_bytes = K.bf16_bits(acts[ci].reshape(n_act, 32)).tobytes()
        for s, c in ph.cores.items():
            cell = c["cell"]
            blob = MP.pack_list(ph.w_records(s, mdev.vxy))
            mdev.w_host(ci, cell, K.WOFF["counters"], b"\0" * 256)
            mdev.w_host(ci, cell, K.WOFF["diag"], b"\0" * 64)
            mdev.w_host(ci, cell, K.WOFF["cbcfg"], w_tab)
            mdev.w_host(ci, cell, K.WOFF["unit_plan"], blob)
            mdev.w_host(ci, cell, K.WOFF["common_ctl"], struct.pack("<I", 1) + b"\0" * 124)
            mdev.w_host(ci, cell, K.WOFF["act_in"], act_bytes)
        for r in ph.reducers:
            cell = r["cell"]
            mdev.w_host(ci, cell, K.AOFF["counters"], b"\0" * 256)
            mdev.w_host(ci, cell, K.AOFF["diag"], b"\0" * 64)
            mdev.w_host(ci, cell, K.AOFF["cbcfg"], r_tab)
            mdev.w_host(ci, cell, K.AOFF["unit_plan"], MP.pack_list(ph.red_records(r["index"])))
            mdev.w_host(ci, cell, land_off, p32 * (land_bytes // 4))
            mdev.w_host(ci, cell, out_off, p32 * (out_page // 4))
            mdev.w_host(ci, cell, K.A_RESULT, p32 * (case["RH"] * 32))
    mdev.flush_host_arena()
    mpd = K.build_mesh_program(ttnn, case, phases, mdev.A, lay.store.addr, mdev.vxy, "cards", mdev.arena, mdev.coords, flags=0)
    ttnn.generic_op([mdev.arena, lay.store.t, mdev.arena], mpd)
    ttnn.synchronize_device(mdev.mesh)
    arenas = mdev.read_device_arenas()

    def rd(a, cell, off, n):
        idx = cell[1] * 8 + cell[0]
        return a[idx, off >> 2:(off + n + 3) >> 2].tobytes()[:n]

    out = [[np.zeros(m["J"] * 32 if False else J * 32, np.float32) for (_, _, J), (_, m, _) in zip(specs, ords)]
           for _ in range(K.N_CHIPS)]
    spans, bad = [], 0
    for ci, ph in enumerate(phases):
        a = arenas[ci]
        t0s, t1s = [], []
        for s, c in ph.cores.items():
            cnt = np.frombuffer(rd(a, c["cell"], K.WOFF["counters"], 256), np.uint32)
            dg = np.frombuffer(rd(a, c["cell"], K.WOFF["diag"], 64), np.uint32)
            if cnt[MP.CNT["PROG_BR"]] != MP.DONE_MAGIC or cnt[MP.CNT["PROG_NC"]] != MP.DONE_MAGIC or dg.any():
                bad += 1
            t0s.append(int(cnt[MP.CNT["T0_BR"]]))
            t1s.append(int(cnt[MP.CNT["T1_BR"]]))
        for r in ph.reducers:
            cnt = np.frombuffer(rd(a, r["cell"], K.AOFF["counters"], 256), np.uint32)
            if cnt[MP.CNT["PROG_BR"]] != MP.DONE_MAGIC:
                bad += 1
            t1s.append(int(cnt[MP.CNT["T1_BR"]]))
            rows = MP.dense_tile_rows(rd(a, r["cell"], K.A_RESULT, r["RH"] * 128), r["RH"])
            n = r["j1"] - r["j0"]
            out[ci][r["mat"]][r["j0"] * 32:r["j1"] * 32] = rows[:n].reshape(-1).astype(np.uint32).view(np.float32)
        spans.append((max(t1s) - min(t0s)) & 0xFFFFFFFF)
    assert bad == 0, f"{bad} cores or reducers did not finish cleanly in {specs}"
    return out, max(spans) / AICLK_MHZ


def wide(mdev, lay, name, acts):
    """A matvec of any width: as many launches as the reducer limit needs."""
    m = lay.bp["matvecs"][lay.by_name[name]]
    parts = [[] for _ in range(K.N_CHIPS)]
    us = 0.0
    for j0 in range(0, m["J"], JMAX):
        J = min(JMAX, m["J"] - j0)
        o, s = run_mats(mdev, lay, [(name, j0, J)], acts)
        us += s
        for ci in range(K.N_CHIPS):
            parts[ci].append(o[ci][0])
    return [np.concatenate(p) for p in parts], us


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a, np.float64) - b) / max(np.linalg.norm(b), 1e-30))


def chk(lay, name, acts, got):
    """rel of the device result vs an fp64 product, over all chips."""
    r = []
    for ci in range(K.N_CHIPS):
        ref = acts[ci].astype(np.float64) @ lay.weights(name, ci)
        r.append(rel(got[ci], ref))
    return max(r)


def run_case(mdev, store, geom, layer, step):
    lay = Lay(store, geom, layer)
    z = np.load(os.path.join(FX, f"{step}_L{layer}.npz"))
    rne = K.bf16_rne
    us, hrel, rec = {}, {}, {}
    n = K.N_CHIPS

    # P3-P5: wq_a + wkv on the attention input (one launch, as in the design)
    x = rne(z["attn_in"].reshape(-1).astype(np.float32))
    acts = [x] * n
    o, us["wq_a+wkv"] = run_mats(mdev, lay, [("attn.wq_a", 0, lay.bp["matvecs"][lay.by_name["attn.wq_a"]]["J"]),
                                            ("attn.wkv", 0, lay.bp["matvecs"][lay.by_name["attn.wkv"]]["J"])], acts)
    hrel["attn.wq_a"] = chk(lay, "attn.wq_a", acts, [o[c][0] for c in range(n)])
    hrel["attn.wkv"] = chk(lay, "attn.wkv", acts, [o[c][1] for c in range(n)])

    # P8-P9: wq_b on the gathered q latent (the valid 160 columns of each chip, rounded once, as AG1 would carry them)
    ql = rne(np.concatenate([o[c][0][:160] for c in range(n)]))
    acts = [ql] * n
    o2, us["wq_b"] = wide(mdev, lay, "attn.wq_b", acts)
    hrel["attn.wq_b"] = chk(lay, "attn.wq_b", acts, o2)

    # P12-P15: wo_a then wo_b from the real attention kernel output, summed over chips
    post = np.load(os.path.join(TMP, f"post_rope_L{layer}_{step}.npy")).astype(np.float32)
    acts = [rne(post[c * 8:(c + 1) * 8].reshape(-1)) for c in range(n)]
    o3, us["wo_a"] = wide(mdev, lay, "attn.wo_a", acts)
    hrel["attn.wo_a"] = chk(lay, "attn.wo_a", acts, o3)
    acts = [rne(o3[c][:1024]) for c in range(n)]
    o4, us["wo_b"] = wide(mdev, lay, "attn.wo_b", acts)
    hrel["attn.wo_b"] = chk(lay, "attn.wo_b", acts, o4)
    attn = np.sum([o4[c][:5120].astype(np.float64) for c in range(n)], axis=0)
    rec["attn_out"] = rel(attn, z["attn_out"].reshape(-1).astype(np.float64))

    # P17-P18: shared expert from the real ffn_in, SwiGLU on the host, summed over chips
    xf = rne(z["ffn_in"].reshape(-1).astype(np.float32))
    acts = [xf] * n
    o5, us["sh_w1+w3"] = run_mats(mdev, lay, [("ffn.shared_experts.w1", 0, 9), ("ffn.shared_experts.w3", 0, 9)], acts)
    hrel["ffn.shared_experts.w1"] = chk(lay, "ffn.shared_experts.w1", acts, [o5[c][0] for c in range(n)])
    hrel["ffn.shared_experts.w3"] = chk(lay, "ffn.shared_experts.w3", acts, [o5[c][1] for c in range(n)])
    hs = []
    for c in range(n):
        g = np.minimum(rne(o5[c][0][:288]).astype(np.float64), LIMIT)
        u = np.clip(rne(o5[c][1][:288]).astype(np.float64), -LIMIT, LIMIT)
        hs.append(rne(((g / (1.0 + np.exp(-g))) * u).astype(np.float32)))
    o6, us["sh_w2"] = wide(mdev, lay, "ffn.shared_experts.w2", hs)
    hrel["ffn.shared_experts.w2"] = chk(lay, "ffn.shared_experts.w2", hs, o6)
    sh = np.sum([o6[c][:5120].astype(np.float64) for c in range(n)], axis=0)
    rec["shared_out"] = rel(sh, z["shared_out"].reshape(-1).astype(np.float64))

    # mHC mix matvecs, per chip K-shard of the 4 residual copies, host check only
    X = z["blk_in"].reshape(4, 5120).astype(np.float32)
    acts = [rne(np.concatenate([X[b, c * 640:(c + 1) * 640] for b in range(4)])) for c in range(n)]
    for name in ("hc_attn_fn", "hc_ffn_fn"):
        o7, us[name] = run_mats(mdev, lay, [(name, 0, 1)], acts)
        v = lay.bp["matvecs"][lay.by_name[name]]["N_valid"]
        hrel[name] = max(rel(o7[c][0][:v], (acts[c].astype(np.float64) @ lay.weights(name, c))[:v]) for c in range(n))

    covered = {"attn.wq_a", "attn.wkv", "attn.wq_b", "attn.wo_a", "attn.wo_b", "ffn.shared_experts.w1", "ffn.shared_experts.w3",
               "ffn.shared_experts.w2", "hc_attn_fn", "hc_ffn_fn", "ffn.gate"}
    missing = [m["name"] for m in lay.bp["matvecs"] if m["name"] not in covered]
    return dict(layer=layer, step=step, us=us, us_total=sum(us.values()), host_rel=hrel, recorded_rel=rec, not_run=missing,
                layer_mb_per_chip=lay.bp["total_bytes"] / 1e6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="0:dec0,3:dec0,20:dec0,39:dec0")
    ap.add_argument("--out", default=os.path.join(MK, "harness", "metrics", "real_slice_dense.json"))
    ns, _ = ap.parse_known_args()
    schema = json.load(open(os.path.join(RES, "schema.json")))
    ckpt_dir = schema["ckpt_dir"]
    if not os.path.exists(ckpt_dir) and ckpt_dir.startswith(os.path.expanduser("~") + "/"):
        ckpt_dir = "/host_home/" + ckpt_dir[len(os.path.expanduser("~")) + 1 :]
    geom = RF.ResidentGeom(ckpt_dir)
    import ttnn
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, ttnn.FabricReliabilityMode.RELAXED_INIT)
    mdev = K.MeshDev()
    rows = []
    try:
        store = RR.Store(mdev, geom)
        for c in ns.cases.split(","):
            layer, step = c.split(":")
            t0 = time.time()
            r = run_case(mdev, store, geom, int(layer), step)
            r["wall_s"] = round(time.time() - t0, 1)
            rows.append(r)
            log(json.dumps(r))
        ttnn.deallocate(store.t)
    finally:
        mdev.close()
    ok = int(bool(rows) and all(max(r["host_rel"].values()) <= 1e-3 and r["recorded_rel"]["attn_out"] <= 1e-2
                                and r["recorded_rel"]["shared_out"] <= 5e-3 for r in rows))
    json.dump(dict(ok=ok, source="real store on 8 chips, recorded inputs, k03 kernels, k11 output chained, host collectives and shared SwiGLU",
                   aiclk_mhz=AICLK_MHZ, rows=rows), open(ns.out, "w"), indent=1)
    log(f"RESULT ok={ok} rows={len(rows)} wrote {ns.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
