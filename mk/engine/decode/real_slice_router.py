#!/usr/bin/env python3
"""Real-data slice 1 (route B): the router of a real layer, on real weights, on all 8 chips.

No fixture shortcuts on the device path. Raw tile bytes from mk/weights/residents go to the DRAM banks the plan names.
The silicon-gated k03 W and reducer kernels stream them and multiply by the fixture's real ffn_in. The scores come
back from L1. The host applies sqrt(softplus) + bias + top-6 and compares with the reference recording in F1.

Gates: same expert set, gate_w rel <= 5e-4 by expert id (DESIGN S9), every core reports DONE with 0 failed waits.
Reported, not gated: exact order of the six, and raw score rel vs an fp64 host product.

Run: mk/harness/tools/tt_run.sh --dev mk/engine/decode/real_slice_router.py --layers 0 --steps dec0,dec1,dec2,dec3
"""
import argparse
import json
import os
import struct
import sys
import time

if "--tier" not in sys.argv:
    sys.argv += ["--tier", "S"]
HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
for p in (os.path.join(MK, "kernels", "matvec"), os.path.join(MK, "weights"), os.path.join(MK, "engine")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

import matvec_plan as MP  # noqa: E402
import resident_format as RF  # noqa: E402
import run_matvec as K  # noqa: E402

K.K_W = os.path.join(MK, "kernels", "dmk", "mv_router_rs8_w.cpp")

RES = os.path.join(MK, "weights", "residents")
FX = os.path.join(MK, "fixtures", "f1_short")
TOPK, ROUTE_SCALE = 6, 1.5
AICLK_MHZ = 1000.0


def log(*a):
    print("[real_router]", *a, flush=True)


def small_entry(chip, layer, name):
    b = open(os.path.join(RES, f"chip{chip}", "small.bin"), "rb").read()
    off = 0
    while off + 16 <= len(b):
        mg, lay, ml, pl = struct.unpack_from("<IIII", b, off)
        assert mg == RF.SMALL_MAGIC, hex(mg)
        meta = json.loads(b[off + 16:off + 16 + ml].rstrip().decode())
        if meta.get("layer") == layer:
            p = off + 16 + ml
            for e in meta["entries"]:
                if e["name"] == name:
                    assert e["dtype"] == "f32", e
                    return np.frombuffer(b, np.float32, count=int(np.prod(e["shape"])), offset=p).copy()
                p += e["nbytes"] + (-e["nbytes"] % 16)
            raise KeyError(name)
        off += 16 + ml + pl + 4
    raise KeyError((layer, name))


def softplus(x):
    return np.logaddexp(0.0, x)


def pick(scores, bias):
    sc = np.sqrt(softplus(scores.astype(np.float64)))
    keyed = sc + bias.astype(np.float64)
    idx = np.argsort(-keyed, kind="stable")[:TOPK]
    w = sc[idx]
    return idx, w / (w.sum() + 1e-20) * ROUTE_SCALE


class Store:
    """The whole real resident stream on the DRAM banks of all 8 chips, raw bytes, over the fast dispatch path.

    One uint16 ROW_MAJOR interleaved buffer with a 2048 B page, so page p is stream tile p // 12 of bank p % 12 and no
    tilize or format conversion touches the bytes. Per-chip data goes through ShardTensorToMesh."""

    def __init__(self, mdev, geom):
        import torch
        ttnn = mdev.ttnn
        self.geom = geom
        t0 = time.perf_counter()
        sizes = [os.path.getsize(os.path.join(RES, "chip0", f"residents_bank{b:02d}.bin")) for b in range(12)]
        self.max_tiles = max(sizes) // 2048
        img = np.zeros((K.N_CHIPS, 12 * self.max_tiles, 1024), np.uint16)
        for ci in range(K.N_CHIPS):
            for b in range(12):
                slab = np.fromfile(os.path.join(RES, f"chip{ci}", f"residents_bank{b:02d}.bin"), np.uint16).reshape(-1, 1024)
                pb = int(K.CHIP_WPAIRS[ci][b]["bank"])
                img[ci, pb::12][:len(slab)] = slab
        self.read_s = time.perf_counter() - t0
        self.img = img
        t1 = time.perf_counter()
        h = ttnn.from_torch(torch.from_numpy(img), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ShardTensorToMesh(mdev.mesh, dim=0))
        self.host_s = time.perf_counter() - t1
        t2 = time.perf_counter()
        self.t = ttnn.to_device(h, mdev.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.synchronize_device(mdev.mesh)
        self.h2d_s = time.perf_counter() - t2
        self.addr = int(self.t.buffer_address())
        self.bytes = int(img.size) * 2
        log(f"store: {sum(sizes) * K.N_CHIPS / 1e9:.2f} GB payload, image {self.bytes / 1e9:.2f} GB. disk {self.read_s:.1f} s, "
            f"host tensor {self.host_s:.1f} s, H2D {self.h2d_s:.2f} s = {self.bytes / 1e9 / self.h2d_s:.1f} GB/s, at {self.addr}")
        # Prove the address map with raw UMD reads: first and last tile of every bank on every chip
        bad = 0
        for ci in range(K.N_CHIPS):
            dev = mdev.dev_ids[ci]
            tab = ttnn.cluster.get_dram_bank_table(dev)
            banks = {int(i): (int(e["noc_x"]), int(e["noc_y"]), int(e["base_addr"])) for i, e in enumerate(tab)}
            for b in range(12):
                pb = int(K.CHIP_WPAIRS[ci][b]["bank"])
                bx, by, base = banks[pb]
                for ti in (0, sizes[b] // 2048 - 1):
                    got = bytes(ttnn.cluster.read_from_core(dev, bx, by, base + self.addr + ti * 2048, 2048))
                    bad += int(got != img[ci, ti * 12 + pb].tobytes())
        assert bad == 0, f"{bad} probe tiles differ"
        log(f"store: address map proved on {K.N_CHIPS * 12 * 2} raw probes")


class Layer:
    """The gate weights of one layer on the store, plus the host copy of them for the fp64 reference."""

    def __init__(self, store, geom, layer):
        self.layer = layer
        self.t, self.addr = store.t, store.addr
        self.bp = geom.layer_bank_plan(layer)
        self.gi = next(i for i, m in enumerate(self.bp["matvecs"]) if m["name"] == "ffn.gate")
        self.m = self.bp["matvecs"][self.gi]
        self.w_host, self.res_off = [], []
        for ci in range(K.N_CHIPS):
            ldt = open(os.path.join(RES, f"chip{ci}", "ldt.bin"), "rb").read()
            row = RF.unpack_ldt_row(ldt[layer * 256:(layer + 1) * 256], verify_crc=False)
            self.res_off.append(list(row["res_off"]))
            chip_w = np.zeros((self.m["Kt"], self.m["J"], 1024), np.uint16)
            for b in range(12):
                pb = int(K.CHIP_WPAIRS[ci][b]["bank"])
                t0 = row["res_off"][b] // 2048
                for u in self.bp["banks"][b]:
                    if u["matvec_ord"] == self.gi:
                        o = t0 + u["bank_tile_off"]
                        chip_w[u["ks_idx"], u["js_idx"]] = store.img[ci, pb::12][o:o + u["n_tiles"]]
            self.w_host.append(RF.from_bf16_bits(RF.untilize_bf16(chip_w)).astype(np.float64))
        self.bias = small_entry(0, layer, "ffn.gate.bias")
        assert self.bias.shape == (geom.n_routed_experts,), self.bias.shape

    def phases(self, case):
        out = []
        for ci in range(K.N_CHIPS):
            ph = K.make_phase_chip(case, ci)
            for b, units in ph.banks.items():
                store = [u for u in self.bp["banks"][b] if u["matvec_ord"] == self.gi]
                assert len(store) == len(units), (b, len(store), len(units))
                for u, v in zip(units, store):
                    assert (u["s"], u["k0"], u["nk"], len(u["tiles"])) == (v["s"], v["k0"], v["nk"], v["n_tiles"]), (u, v)
                    assert self.res_off[ci][b] % 2048 == 0
                    u["soff_tiles"] = self.res_off[ci][b] // 2048 + v["bank_tile_off"]
            out.append(ph)
        return out


def run_once(mdev, lay, case, phases, x, mpd, inited, new_layer):
    ttnn = mdev.ttnn
    torch = mdev.torch
    if not inited:
        K.setup_l1_mesh(mdev, case, phases, {"act": x.reshape(-1, 32)})
    else:
        act_bytes = K.bf16_bits(x.reshape(-1, 32)).tobytes()
        z320 = b"\0" * 320
        p32 = struct.pack("<I", K.POISON32)
        land_off, land_bytes, out_off, out_page = K.red_geom(case["RH"], case["out"])
        p_land = p32 * (land_bytes // 4)
        p_out = p32 * (out_page // 4)
        p_res = p32 * (case["RH"] * 32)
        for ci, ph in enumerate(phases):
            for s, c in ph.cores.items():
                cell = c["cell"]
                mdev.w_host(ci, cell, K.WOFF["counters"], z320)
                mdev.w_host(ci, cell, K.WOFF["act_in"], act_bytes)
                if new_layer:
                    mdev.w_host(ci, cell, K.WOFF["unit_plan"], MP.pack_list(ph.w_records(s, mdev.vxy)))
            r = ph.reducers[0]
            rcell = r["cell"]
            mdev.w_host(ci, rcell, K.AOFF["counters"], z320)
            mdev.w_host(ci, rcell, land_off, p_land)
            mdev.w_host(ci, rcell, out_off, p_out)
            mdev.w_host(ci, rcell, K.A_RESULT, p_res)
            if new_layer:
                mdev.w_host(ci, rcell, K.AOFF["unit_plan"], MP.pack_list(ph.red_records(r["index"])))
        mdev.flush_host_arena()
    t0 = time.perf_counter()
    ttnn.generic_op([mdev.arena, lay.t, mdev.arena], mpd)
    ttnn.synchronize_device(mdev.mesh)
    wall = time.perf_counter() - t0
    raw = ttnn.to_torch(mdev.arena, mesh_composer=ttnn.ConcatMeshToTensor(mdev.mesh, dim=0))
    arenas = raw.contiguous().view(torch.int32).numpy().view(np.uint32).reshape(K.N_CHIPS, 64, K.ARENA_BYTES // 4)

    scores, spans, nc_spans, bad = [], [], [], []
    J, valid = lay.m["J"], lay.m["N_valid"]
    for ci, ph in enumerate(phases):
        ar = arenas[ci]
        t0s, t1s = [], []
        for s, c in ph.cores.items():
            idx = c["cell"][1] * 8 + c["cell"][0]
            cnt = ar[idx, K.WOFF["counters"] >> 2:(K.WOFF["counters"] >> 2) + 64]
            dg = ar[idx, K.WOFF["diag"] >> 2:(K.WOFF["diag"] >> 2) + 16]
            ok = cnt[MP.CNT["PROG_BR"]] == MP.DONE_MAGIC and cnt[MP.CNT["PROG_NC"]] == MP.DONE_MAGIC
            if not ok or cnt[MP.CNT["FAIL_BR"]] or cnt[MP.CNT["FAIL_NC"]] or dg.any():
                bad.append(dict(chip=ci, s=s, br=hex(int(cnt[MP.CNT["PROG_BR"]])), nc=hex(int(cnt[MP.CNT["PROG_NC"]])),
                                fail=[int(cnt[MP.CNT["FAIL_BR"]]), int(cnt[MP.CNT["FAIL_NC"]])],
                                diag=[hex(int(v)) for v in dg[:8]]))
            nc_spans.append((int(cnt[MP.CNT["T1_NC"]]) - int(cnt[MP.CNT["T0_NC"]])) & 0xFFFFFFFF)
            t0s.append(int(cnt[MP.CNT["T0_BR"]]))
            t1s.append(int(cnt[MP.CNT["T1_BR"]]))
        r = ph.reducers[0]
        ridx = r["cell"][1] * 8 + r["cell"][0]
        rcnt = ar[ridx, K.AOFF["counters"] >> 2:(K.AOFF["counters"] >> 2) + 64]
        if rcnt[MP.CNT["PROG_BR"]] != MP.DONE_MAGIC or rcnt[MP.CNT["FAIL_BR"]]:
            bad.append(dict(chip=ci, reducer=r["index"], br=hex(int(rcnt[MP.CNT["PROG_BR"]]))))
        t1s.append(int(rcnt[MP.CNT["T1_BR"]]))
        spans.append((max(t1s) - min(t0s)) & 0xFFFFFFFF)
        rres = ar[ridx, K.A_RESULT >> 2:(K.A_RESULT >> 2) + r["RH"] * 32].tobytes()
        rows = MP.dense_tile_rows(rres, r["RH"])
        scores.append(rows[:J].reshape(-1)[:valid].astype(np.uint32).view(np.float32).copy())
    return np.concatenate(scores), dict(wall_s=wall, span_max=max(spans), span_min=min(spans), nc_max=max(nc_spans), bad=bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0")
    ap.add_argument("--steps", default="dec0,dec1,dec2,dec3")
    ap.add_argument("--out", default=os.path.join(MK, "harness", "metrics", "real_slice_router.json"))
    ns, _ = ap.parse_known_args()
    schema = json.load(open(os.path.join(RES, "schema.json")))
    ckpt_dir = schema["ckpt_dir"]
    if not os.path.exists(ckpt_dir) and ckpt_dir.startswith(os.path.expanduser("~") + "/"):
        ckpt_dir = "/host_home/" + ckpt_dir[len(os.path.expanduser("~")) + 1 :]
    geom = RF.ResidentGeom(ckpt_dir)
    import ttnn
    # The 1x8 mesh only maps onto this board as a ring. Without this the topology mapper rejects the 2x4 graph.
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, ttnn.FabricReliabilityMode.RELAXED_INIT)
    K.WSZ["res_ring"] = 16 * 2048
    K.WOFF["part_out"] = 106496
    K.WOFF["ctrl_cb"] = 118784
    K.AOFF["ctrl_cb"] = 233472
    K.A_RESULT = 230400
    K.ARENA_BYTES = 245760
    mdev = K.MeshDev()
    log(f"mesh open in {mdev.t_open:.1f} s, arena_ok={mdev.arena_ok}, device ids {mdev.dev_ids}")
    res = []
    try:
        store = Store(mdev, geom)
        layers = list(range(geom.n_layers)) if ns.layers == "all" else [int(v) for v in ns.layers.split(",")]
        mpd_v = mpd_0 = None
        inited = False
        for layer in layers:
            lay = Layer(store, geom, layer)
            m = lay.m
            mats = [K.M("rs8", m["Kt"], m["J"], 24, bct=m["bct"], act0=0, JR=m["J"], RH=8, wgen="bf16", valid=m["N_valid"])]
            case = K.C(f"real_gate_L{layer}", mats, [K.A_(0, m["Kt"])], wfmt="bf16", out="fp32", ring=16)
            phases = lay.phases(case)
            if mpd_v is None:
                mpd_v = K.build_mesh_program(ttnn, case, phases, mdev.A, lay.addr, mdev.vxy, "cards", mdev.arena, mdev.coords, flags=MP.FLAG_VERIFY)
                mpd_0 = K.build_mesh_program(ttnn, case, phases, mdev.A, lay.addr, mdev.vxy, "cards", mdev.arena, mdev.coords, flags=0)
            new_layer = True
            for step in ns.steps.split(","):
                zp = os.path.join(FX, f"{step}_L{layer}.npz")
                if not os.path.exists(zp):
                    log(f"no fixture {zp}")
                    continue
                z = np.load(zp)
                x = z["ffn_in"].reshape(-1).astype(np.float32)
                assert x.size == m["Kt"] * 32
                dev, st = run_once(mdev, lay, case, phases, x, mpd_v, inited, new_layer)
                inited = True
                new_layer = False
                dev2, st2 = run_once(mdev, lay, case, phases, x, mpd_0, inited, False)
                ref = np.concatenate([(x.astype(np.float64) @ w)[:m["N_valid"]] for w in lay.w_host])
                idx, w = pick(dev, lay.bias)
                ridx, rw = z["gate_idx"].reshape(-1), z["gate_w"].reshape(-1).astype(np.float64)
                hidx, hw = pick(ref, lay.bias)
                rel = float(np.linalg.norm(dev - ref) / max(np.linalg.norm(ref), 1e-30))
                row = dict(layer=layer, step=step, idx_equal=int(np.array_equal(idx, ridx)),
                           host_idx_equal=int(np.array_equal(hidx, ridx)), dev_idx=idx.tolist(), ref_idx=ridx.tolist(),
                           w_rel_max=float(np.max(np.abs(w[np.argsort(idx)] - rw[np.argsort(ridx)])
                                                  / np.maximum(np.abs(rw[np.argsort(ridx)]), 1e-30))) if set(idx.tolist()) == set(ridx.tolist()) else 1.0,
                           score_rel_vs_fp64=rel, bit_identical_runs=int(np.array_equal(dev, dev2)),
                           set_equal=int(set(idx.tolist()) == set(ridx.tolist())),
                           phase_us_max=st2["span_max"] / AICLK_MHZ, phase_us_min=st2["span_min"] / AICLK_MHZ,
                           nc_us_max=st2["nc_max"] / AICLK_MHZ, launch_wall_s=st2["wall_s"],
                           bad_cores=len(st["bad"]) + len(st2["bad"]), bad_sample=(st["bad"] + st2["bad"])[:3])
                res.append(row)
                log(json.dumps({k: v for k, v in row.items() if k != "bad_sample"}))
                if row["bad_cores"]:
                    log("BAD", json.dumps(row["bad_sample"]))
        mdev.ttnn.deallocate(store.t)
    finally:
        mdev.close()
    # DESIGN S9: same expert set, gate_w rel max <= 5e-4 by expert id. A near tie may swap order inside the set.
    ok = int(bool(res) and all(r["set_equal"] and r["w_rel_max"] <= 5e-4 and not r["bad_cores"] for r in res))
    json.dump(dict(ok=ok, source="real resident store, F1 ffn_in, k03 kernels on 8 chips", rows=res,
                   store=dict(bytes=store.bytes, disk_s=store.read_s, host_s=store.host_s, h2d_s=store.h2d_s)),
              open(ns.out, "w"), indent=1)
    ph = [r["phase_us_max"] for r in res]
    log(f"SUMMARY rows={len(res)} idx_equal={sum(r['idx_equal'] for r in res)} set_equal={sum(r['set_equal'] for r in res)} "
        f"w_rel_max={max(r['w_rel_max'] for r in res):.2e} score_rel_max={max(r['score_rel_vs_fp64'] for r in res):.2e} "
        f"bad_cores={sum(r['bad_cores'] for r in res)} phase_us median={np.median(ph):.1f} max={max(ph):.1f}")
    log(f"RESULT ok={ok} rows={len(res)} wrote {ns.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
