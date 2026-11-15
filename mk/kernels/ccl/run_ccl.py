#!/usr/bin/env python3
"""k06_ccl_sim (tier V, ttsim) / k07_ccl_cards (tier S, NOT written yet) runner.   mk41-selftest

Tier V = the in-kernel CCL of DESIGN 4.6 / D19 on the simulator (protocol: ccl_proto.hpp; kernels ccl_c / ccl_p /
ccl_sum / ccl_prep; host mirror + model: ccl_host.py). Default: ttsim x8 (MK_SIM_DIR=.../wh8), 1x8 FABRIC_1D_RING,
transport = real fabric (decision ccl_sim_mode = fabric, q05s). `--loopback`: the 1-chip simulator (wh1), every fabric
send becomes a local NoC write + atomic inc of 7 virtual source chips (dev smoke of everything but the fabric).

One mesh open, then (each TEST launch = one generic_op per chip, ring order, async slow dispatch; GO to the collector
L chip only after all launches; the host polls only the collector's DONE word, T085/T050):
  A1  PREP (poison every CCL block, counters at bases just below 2^32) + TEST 6 iterations: per iteration every chip
      all-gathers its two 4 KB fp32 partial tiles (H0 random, H1 cancellation: chip c+4 = -chip c) and one
      variable payload (G: 16 / 480 / 1280 / 3072 / 4800 B, the last = 2 chunks), the hubs sum the 8 tiles in chip
      order on the SFPU. Every free-running counter wraps through 2^32 during A1/A2.
  A2  TEST 4 iterations, NO re-init: counters continue across launches (free-running).
  B   PREP + TEST with fault injection: one R chip skips one H0 post -> every H0 waits; the host sees the collector's H0
      stalled, writes TERM to the collector, which relays it over the fabric; every core leaves its wait cleanly
      (TRISC STOP, connections closed, DONE 8/8) -- the termination-aware waits.
  C   PREP + TEST 2 iterations after the termination: the endpoint state recovers.
Checks per launch: the expected value of every L1 word of every CCL core (ccl_host model; poison = never written),
bit for bit on the L chips (full blocks) and the record / row / result / guard windows on the R chips (their landings
are checked through the in-kernel FNV hashes in the rows); AR results == whemu SFPU chain (committed golden) and
identical on all 8 chips; every wait released exactly at its target; wrap witnesses (a first counter sample at which a
naive unsigned compare would have released early); the ELF census of the builds of THIS source sha (T085 sizes,
fabric symbols only in ccl_c).
Gate metrics: ccl_sim_bitexact, ccl_sim_hangs, counter_wrap_test_ok, single_fabric_endpoint.
Env: K06_SMOKE=1 (A1 + B only, 2 iterations), K06_PHASES=A1,A2,B,C, K06_STALL_S / K06_BUDGET_S (parent watchdog),
K06_DONE_POLL_S (host DONE poll budget per launch), K06_DEADMAN (device cycles per wait).
"""
import json
import os
import signal
import struct
import subprocess
import sys
import threading
import time
import traceback

WRITTEN = {"V", "S"}


def _tier():
    a = sys.argv
    return a[a.index("--tier") + 1] if "--tier" in a and a.index("--tier") + 1 < len(a) else "V"


if "--selftest" in sys.argv:
    sys.exit(0 if _tier() in WRITTEN else 3)

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(MK, "probes"))
sys.path.insert(0, os.path.join(MK, "kernels", "census"))
import numpy as np  # noqa: E402
import ccl_host as H  # noqa: E402
from ccl_host import P, M32  # noqa: E402

LOOPBACK = "--loopback" in sys.argv or os.environ.get("K06_LOOPBACK") == "1"
SMOKE = os.environ.get("K06_SMOKE") == "1"
PHASES = [p for p in os.environ.get("K06_PHASES", "A1,B" if SMOKE else "A1,A2,B,C").split(",") if p]
STALL_S = int(os.environ.get("K06_STALL_S", str(45 * 60)))
BUDGET_S = int(os.environ.get("K06_BUDGET_S", str(220 * 60)))
DONE_POLL_S = int(os.environ.get("K06_DONE_POLL_S", str(25 * 60)))
DEADMAN = int(os.environ.get("K06_DEADMAN", str(64_000_000)))
# host loops (3 L-chip reads = ~3 sim cycles each, T050) the collector's H0 must sit at the stuck iteration before the
# host sends TERM: >= ~100K cycles, so every chip but X has posted the stuck iteration and its C executed it
TERM_STALL_POLLS = int(os.environ.get("K06_TERM_STALL_POLLS", "40000"))
PROGRESS = os.environ.get("K06_PROGRESS", "/tmp/k06_ccl_child.json")
MESH_SHAPE = (1, 1) if LOOPBACK else (1, 8)
N_CHIPS = MESH_SHAPE[1]
SIM_CHILD_ENV = {"TT_METAL_DPRINT_CORES": "(1,1)", "TT_METAL_DPRINT_CHIPS": "0", "TT_METAL_DPRINT_RISCVS": "BR",
                 "TT_METAL_DPRINT_FILE": "/tmp/k06_dprint.txt", "TT_METAL_FABRIC_ROUTER_SYNC_TIMEOUT_MS": "900000"}
W32 = 2 ** 32


def phase_plan(n_chips, loopback, X):
    """the launches (see the module docstring); bases chosen so every free-running counter wraps in A1/A2."""
    n1, n2 = (2, 2) if SMOKE else (6, 4)
    wrap = H.Bases(go=W32 - 1, done=W32 - (1 if loopback else 5), ldone=W32 - 2,
                   cmd=[W32 - 2, W32 - 3, W32 - 4],
                   cnt=[[W32 - 13, W32 - 7], [W32 - 1, W32 - 20], [W32 - 10, W32 - 14]])
    fresh_b = H.Bases(go=1000, done=2000, ldone=3000, cmd=[10, 20, 30], cnt=[[100, 200], [300, 400], [500, 600]])
    fresh_c = H.Bases(go=0x7FFFFFF0, done=0x80000000, ldone=5, cmd=[0xFFFF0000, 7, 0x12345678],
                      cnt=[[0x40000000, 0xBFFFFFFF], [1, 2], [0xFFFFFF00, 77]])
    return [dict(name="A1", prep=wrap, n=n1, iter0=0, wrapset=True),
            dict(name="A2", prep=None, n=n2, iter0=n1, wrapset=True),
            dict(name="B", prep=fresh_b, n={"H0": 4, "H1": 0, "G": 0}, iter0=100, drop=(X, 0, 1), term=True),
            dict(name="C", prep=fresh_c, n=2, iter0=200)]


# ============================================================================================== the session body
class Sess:
    pass


def _save(res, cur):
    res["current"], res["t"] = cur, time.time()
    tmp = PROGRESS + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1, default=str)
    os.replace(tmp, PROGRESS)


def setup(ttnn, mesh, res):
    S = Sess()
    S.ttnn, S.mesh = ttnn, mesh
    S.n = mesh.get_num_devices()
    S.dev_ids = [int(i) for i in mesh.get_device_ids()]
    S.coords = [ttnn.MeshCoordinate(0, c) for c in range(S.n)]
    S.loop = (S.n == 1)
    mmio = []
    for c, d in enumerate(S.dev_ids):
        try:
            is_l = int(ttnn.GetPCIeDeviceID(d)) == d
        except Exception:
            is_l = d < 4
        if is_l:
            mmio.append(c)
    S.mmio = mmio if mmio else [0]
    S.K = S.mmio[0]
    S.X = next((c for c in range(S.n) if c not in S.mmio and c != S.K), S.K)
    S.blk, S.base = H.alloc_block(ttnn, mesh)
    S.vxy = H.virt_xy(mesh)
    S.fn = [mesh.get_fabric_node_id(c) for c in S.coords] if not S.loop else []
    res["setup"] = {"n_chips": S.n, "device_ids": S.dev_ids, "mmio_ring_positions": S.mmio, "collector": S.K,
                    "fault_chip": S.X, "base": S.base, "vxy": S.vxy, "cells": H.CELLS,
                    "fabric_nodes": [str(f) for f in S.fn]}
    for k, f in (("packet_payload_B", lambda: ttnn.get_tt_fabric_max_payload_size_bytes()),
                 ("packet_header_B", lambda: ttnn.get_tt_fabric_packet_header_size_bytes()),
                 ("fabric_config", lambda: str(ttnn.get_fabric_config()))):
        try:
            res["setup"][k] = f()
        except Exception as e:
            res["setup"][k] = f"ERR {type(e).__name__}: {e}"[:160]
    if not S.loop:
        assert int(res["setup"].get("packet_payload_B", P.CHUNK_MAX) or P.CHUNK_MAX) >= P.CHUNK_MAX, \
            f"fabric payload {res['setup'].get('packet_payload_B')} < CHUNK {P.CHUNK_MAX}"
    # async slow dispatch: generic_op returns once the program is written and started (the kernels wait for the host's
    # GO, so a blocking launch would deadlock) and the per-chip launches do not wait for each other (T085)
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") == "1":
        ttnn.enable_asynchronous_slow_dispatch(mesh)
        try:
            res["setup"]["async_sd"] = int(ttnn._ttnn.device.is_asynchronous_slow_dispatch_enabled(mesh))
        except Exception as e:
            res["setup"]["async_sd"] = "? " + type(e).__name__
    else:
        res["setup"]["async_sd"] = 0
    print(f"[k06] setup {json.dumps(res['setup'], default=str)}", flush=True)
    return S


def fabric_args(S, c, scratch):
    ttnn = S.ttnn
    core = ttnn.CoreCoord(*H.CELLS["C"])
    info, out = {}, []
    for name, nb in (("east", (c + 1) % S.n), ("west", (c + S.n - 1) % S.n)):
        try:
            links = [int(x) for x in ttnn.get_forwarding_link_indices(S.fn[c], S.fn[nb])]
        except Exception as e:
            links, info[f"{name}_err"] = [], f"{type(e).__name__}: {e}"[:160]
        info[f"{name}_links"] = links
        out.append(list(ttnn.setup_fabric_connection(S.fn[c], S.fn[nb], links[0] if links else 0, scratch, core)))
    return out[0], out[1], info


def launch_all(S, pds, blk=None):
    ttnn = S.ttnn
    b = S.blk if blk is None else blk
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") == "1":
        for c in range(S.n):
            mpd = ttnn.MeshProgramDescriptor()
            mpd[ttnn.MeshCoordinateRange(S.coords[c], S.coords[c])] = pds[c]
            ttnn.generic_op([b, b], mpd)
    else:
        mpd = ttnn.MeshProgramDescriptor()
        for c in range(S.n):
            mpd[ttnn.MeshCoordinateRange(S.coords[c], S.coords[c])] = pds[c]
        ttnn.generic_op([b, b], mpd)


def run_prep(S, bases, res, tag):
    t0 = time.time()
    pd = H.prep_program(S.ttnn, S.base, bases)
    launch_all(S, {c: pd for c in range(S.n)})
    S.ttnn.synchronize_device(S.mesh)
    res["steps"][f"prep_{tag}"] = round(time.time() - t0, 2)
    print(f"[k06] PREP {tag}: {res['steps'][f'prep_{tag}']} s", flush=True)


def read_core(S, c, name, off, nbytes):
    v = S.vxy[name]
    b = S.ttnn.cluster.read_from_core(S.dev_ids[c], v[0], v[1], S.base + off, nbytes)
    return np.frombuffer(bytes(b), dtype=np.uint32).copy()


def windows(S, c, name):
    if c in S.mmio:
        return [(0, P.BLK_BYTES)]
    w = [(0, 0x800)]
    if name in ("H0", "H1"):
        w.append((P.OFF_RES, P.BLK_BYTES - P.OFF_RES))
    elif name == "G":
        w.append((P.G_END, 0x400))
    else:
        w.append((P.C_END, 0x400))
    return w


def run_test(S, L, E, models, ph, res):
    """one TEST launch + host GO / DONE / TERM handshake + readback + model compare."""
    ttnn = S.ttnn
    rec = {"name": ph["name"], "n": L.n_of, "iter0": L.iter0, "bases": L.b.as_dict(), "drop": L.drop,
           "go_target": L.go_target, "done_target": L.done_target}
    res["phases"].append(rec)
    t0 = time.time()
    pds, conn = {}, []
    for c in range(S.n):
        fab = None
        if not S.loop:
            scratch = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
            east, west, info = fabric_args(S, c, scratch)
            fab = (east, west, list(scratch.semaphores))
            info["n_sems"] = len(fab[2])
            conn.append(info)
        flav = "sim" if os.environ.get("MK_SIM") == "1" else "cards"
        dm_cyc = DEADMAN if flav == "sim" else int(os.environ.get("K07_DEADMAN", str(10_000_000_000)))
        pds[c] = H.test_program(ttnn, S.blk, S.base, S.vxy, c, S.K, L, dm_cyc, flav, fab)
    rec["conn"] = conn
    rec["fabric_kernels_per_chip"] = [sum(1 for k in pds[c].kernels if "ccl_c.cpp" in str(k.kernel_source)) for c in pds]
    _save(res, f"launch_{ph['name']}")
    launch_all(S, pds)
    rec["t_enqueue_s"] = round(time.time() - t0, 2)
    print(f"[k06] {ph['name']}: {S.n} programs launched in {rec['t_enqueue_s']} s", flush=True)
    kd = S.dev_ids[S.K]
    cx, cy = S.vxy["C"]
    hx, hy = S.vxy["H0"]
    ttnn.cluster.write_to_core_immediate(kd, cx, cy, S.base + P.OFF_GO, struct.pack("<I", L.go_target))
    t1, polls, done, last_save = time.time(), 0, None, time.time()
    term_sent, stall, rescue = None, 0, None
    want_term = bool(ph.get("term"))
    stuck_i = L.drop[2] if L.drop else None
    while True:
        done = int(ttnn.cluster.read_reg(kd, cx, cy, S.base + P.OFF_DONE))
        polls += 1
        if ((done - L.done_target) & M32) < 0x80000000:
            break
        if want_term and term_sent is None:
            stg = int(ttnn.cluster.read_reg(kd, hx, hy, S.base + P.OFF_REC + 4 * P.R_STAGE))
            its = int(ttnn.cluster.read_reg(kd, hx, hy, S.base + P.OFF_REC + 4 * P.R_ITERS))
            polls += 2
            stall = stall + 1 if (stg == P.ST_WAIT_LAND and its == stuck_i) else 0
            stall_lim = TERM_STALL_POLLS if os.environ.get("MK_SIM") == "1" else 500
            if stall >= stall_lim:
                ttnn.cluster.write_to_core_immediate(kd, cx, cy, S.base + P.OFF_TERM, struct.pack("<I", 1))
                term_sent = {"polls": polls, "t_s": round(time.time() - t1, 2)}
                print(f"[k06] {ph['name']}: collector H0 stalled at iteration {stuck_i} for {stall} polls -> TERM",
                      flush=True)
        if time.time() - t1 > DONE_POLL_S and rescue is None:
            ttnn.cluster.write_to_core_immediate(kd, cx, cy, S.base + P.OFF_TERM, struct.pack("<I", 1))
            rescue = {"polls": polls, "t_s": round(time.time() - t1, 2), "done_seen": done}
            print(f"[k06] {ph['name']}: DONE {done} != {L.done_target} after {DONE_POLL_S} s -> RESCUE TERM", flush=True)
        if rescue is not None and time.time() - t1 > DONE_POLL_S + 600:
            rec["done_reached"] = 0
            rec["hang"] = f"DONE {done} != {L.done_target} even after the rescue TERM"
            res["hangs"] = res.get("hangs", 0) + 1
            print(f"[k06] {ph['name']}: HANG: {rec['hang']}", flush=True)
            _save(res, f"hang_{ph['name']}")
            return rec   # cannot synchronize: the child stops here (the parent records the hang)
        if time.time() - last_save > 30:
            rec["done_seen"], rec["polls"] = done, polls
            _save(res, f"poll_{ph['name']}")
            last_save = time.time()
    rec["done_reached"] = 1
    rec["done_seen"], rec["polls"], rec["t_traffic_s"] = done, polls, round(time.time() - t1, 2)
    rec["term_sent"], rec["rescue_term"] = term_sent, rescue
    if rescue is not None:
        res["hangs"] = res.get("hangs", 0) + 1
    _save(res, f"sync_{ph['name']}")
    ttnn.synchronize_device(S.mesh)
    rec["t_launch_s"] = round(time.time() - t0, 2)
    print(f"[k06] {ph['name']}: DONE {done} after {polls} polls / {rec['t_traffic_s']} s, launch {rec['t_launch_s']} s",
          flush=True)
    # ---- readback + model
    t2 = time.time()
    done_map = None
    if want_term:
        nd_h0 = {c: (stuck_i + 1 if (c == S.X and not S.loop) else stuck_i) for c in range(S.n)}
    reads = {}
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") == "1":
        for c in range(S.n):
            reads[c] = {nm: [(off, read_core(S, c, nm, off, nb)) for off, nb in windows(S, c, nm)] for nm in H.ORDER}
    else:
        import torch
        dts = ttnn.get_device_tensors(S.blk)
        for c in range(S.n):
            full = (ttnn.to_torch(dts[c]).to(torch.int64).numpy() & M32).astype(np.uint32).reshape(len(H.ORDER), -1)
            reads[c] = {nm: [(0, full[i].copy())] for i, nm in enumerate(H.ORDER)}
    rec["t_readback_s"] = round(time.time() - t2, 2)
    chips = []
    for c in range(S.n):
        cm = models[c]
        if want_term:
            done_map = {"H0": nd_h0[c], "H1": L.n_of["H1"], "G": L.n_of["G"]}
        H.apply_launch(cm, E, c, S.K, S.base, S.vxy, done=done_map, term=want_term)
        if want_term and not S.loop:
            # the dropping chip's post of its next iteration lands in the OTHER parity of the waiting chips' H0
            if c != S.X:
                par = (nd_h0[c] + 1) & 1
                cm.cores["H0"].unknown(P.OFF_LAND + (par * P.N_CHIPS + S.X) * P.SLOT_H, P.SLOT_H)
            else:
                # chip X completes the dropped iteration (the 7 others posted it) and posts the next one while TERM
                # is on its way: whether X's C still executed that last command before it saw TERM is timing, so
                # C's RD[H0] / command + packet counts and H0's CREDIT are one of two values (everything else is
                # the same either way: the producer always writes the stage slot, the ring slot and WR)
                for off in (P.OFF_RD, P.OFF_REC + 4 * P.R_CMDS0, P.OFF_REC + 4 * P.R_PKTS):
                    cm.cores["C"].unknown(off, 4)
                for off in (P.OFF_CREDIT, P.OFF_REC + 4 * P.R_CREDIT):
                    cm.cores["H0"].unknown(off, 4)
        ck = {"chip": c, "compared": 0, "bad": 0, "problems": []}
        for nm in H.ORDER:
            for off, words in reads[c][nm]:
                ncmp, nbad, probs = H.compare(cm.cores[nm], words, off)
                ck["compared"] += ncmp
                ck["bad"] += nbad
                ck["problems"] += probs
        # semantic extracts from the reads (rows / records start at 0 in every window list)
        w0 = {nm: dict(reads[c][nm])[0] for nm in H.ORDER}
        ck["status"] = {nm: int(w0[nm][P.OFF_REC // 4 + P.R_STATUS]) for nm in H.ORDER}
        ck["iters"] = {nm: int(w0[nm][P.OFF_REC // 4 + P.R_ITERS]) for nm in H.PROD}
        ck["dead_tag"] = {nm: int(w0[nm][P.OFF_REC // 4 + P.R_DEAD_TAG]) for nm in H.ORDER}
        ck["term_at"] = {nm: int(w0[nm][P.OFF_REC // 4 + P.R_TERM_AT]) for nm in H.ORDER}
        crec = w0["C"][P.OFF_REC // 4: P.OFF_REC // 4 + P.REC_WORDS]
        ck["c_rec"] = {k: int(crec[getattr(P, k)]) for k in ("R_CMDS0", "R_CMDS1", "R_CMDS2", "R_PKTS", "R_RELAY",
                                                            "R_CONN", "R_HDR_B", "R_DONE_HOPS", "R_GO_SPINS",
                                                            "R_LOOPS", "R_DONE_SPINS")}
        rows = {}
        for nm in H.PROD:
            rw = []
            for i in range(min(L.n_of[nm], ck["iters"][nm])):   # completed iterations only (the rest: poison/stale)
                r = w0[nm][P.OFF_ROWS // 4 + i * P.ROW_WORDS: P.OFF_ROWS // 4 + (i + 1) * P.ROW_WORDS]
                rw.append([int(x) for x in r])
            rows[nm] = rw
        ck["rows"] = rows
        chips.append(ck)
    rec["chips"] = [{k: v for k, v in ck.items() if k != "rows"} | {"problems": ck["problems"][:10]} for ck in chips]
    rec["bad_words"] = sum(ck["bad"] for ck in chips)
    rec["compared_words"] = sum(ck["compared"] for ck in chips)
    rec["dead"] = sum(1 for ck in chips for v in ck["status"].values() if v == P.STATUS_DEAD)
    # AR results identical on all chips (row word 8 = FNV of the result tile) and equal to the golden
    ident = 1
    for nm in ("H0", "H1"):
        for i in range(L.n_of[nm]):
            hs = {ck["rows"][nm][i][8] for ck in chips if i < len(ck["rows"][nm]) and
                  ck["rows"][nm][i][P.W_FLAGS] & P.F_SUMMED}
            exp = E.rhash.get((nm, i))
            if hs and (len(hs) != 1 or exp not in hs):
                ident = 0
    rec["ar_identical_chips"] = ident
    rec["ar_words"] = sum(P.SLOT_H // 4 for nm in ("H0", "H1") for i in range(L.n_of[nm]))
    rec["ar_reverse_order_diff_words"] = sum(E.rev_diff.values())
    rec["ar_ieee_ftz_diff_words"] = sum(E.ieee_diff.values())
    rec["ar_zero_words"] = sum(int((E.res[k] & 0x7FFFFFFF == 0).sum()) for k in E.res)
    # wait release == target, wrap witnesses (first sample at which a naive unsigned compare would have released)
    wit, rel_bad, waits = 0, 0, 0
    wit_list = []
    for ck in chips:
        for nm in H.PROD:
            for i, r in enumerate(ck["rows"][nm]):
                if not r[P.W_FLAGS] & P.F_WAITED:
                    continue
                waits += 1
                t, c0, rl = r[P.W_TARGET], r[P.W_CNT0], r[P.W_RELEASE]
                if rl != t:
                    rel_bad += 1
                if c0 >= t and ((c0 - t) & M32) >= 0x80000000:
                    wit += 1
                    wit_list.append((ck["chip"], nm, i, c0, t))
    rec["waits"], rec["release_ne_target"], rec["wrap_witnesses"] = waits, rel_bad, wit
    rec["wrap_witness_examples"] = wit_list[:8]
    # device cycles per iteration (sim timing: meaningless for speed, recorded for the ledger)
    cyc = []
    for ck in chips:
        r = ck["rows"]["H0"]
        if len(r) >= 2:
            cyc.append(int(np.median([((r[i][P.W_T] - r[i - 1][P.W_T]) & M32) for i in range(1, len(r))])))
    rec["dev_cycles_per_iter_h0_median"] = cyc
    if want_term:
        st_ok = all(ck["status"]["H0"] == P.STATUS_TERM and ck["term_at"]["H0"] == P.ST_WAIT_LAND and
                    ck["iters"]["H0"] == nd_h0[ck["chip"]] and ck["status"]["C"] == P.STATUS_TERM and
                    ck["status"]["H1"] == P.STATUS_OK and ck["status"]["G"] == P.STATUS_OK for ck in chips)
        rec["termination_ok"] = int(st_ok and term_sent is not None and rescue is None and rec["bad_words"] == 0
                                    and rec["dead"] == 0)
    else:
        rec["status_ok"] = int(all(v == P.STATUS_OK for ck in chips for v in ck["status"].values()))
    rec["ok"] = int(rec["bad_words"] == 0 and rec["dead"] == 0 and ident == 1 and rel_bad == 0 and
                    (rec.get("termination_ok", 1) == 1) and rec.get("status_ok", 1) == 1 and rescue is None)
    print(f"[k06] {ph['name']}: ok={rec['ok']} bad={rec['bad_words']}/{rec['compared_words']} words, AR identical "
          f"{ident}, waits {waits} (release!=target {rel_bad}), wrap witnesses {wit}, readback {rec['t_readback_s']} s",
          flush=True)
    for ck in chips:
        if ck["problems"]:
            print(f"[k06]   chip{ck['chip']} status {ck['status']}: {ck['problems'][:5]}", flush=True)
    return rec


class Launch2(H.Launch):
    """Launch with per-producer iteration counts (n: int or {name: n})."""

    def __init__(self, n, *a, **kw):
        n_of = n if isinstance(n, dict) else {nm: n for nm in H.PROD}
        super().__init__(max(n_of.values()), *a, **kw)
        self.n_of = n_of

    # targets / commands / after use per-producer counts
    def targets(self, name):
        p = H.PROD.index(name)
        t, out = list(self.b.cnt[p]), []
        for i in range(self.n_of[name]):
            t[i & 1] = (t[i & 1] + P.N_REMOTE * self.nch(name, i)) & M32
            out.append(t[i & 1])
        return out

    def after(self, iters_done=None):
        nb = self.b.copy()
        nb.go, nb.done, nb.ldone = self.go_target, self.done_target, self.ldone_target
        for p, name in enumerate(H.PROD):
            for i in range(self.n_of[name]):
                nb.cnt[p][i & 1] = (nb.cnt[p][i & 1] + P.N_REMOTE * self.nch(name, i)) & M32
            nb.cmd[p] = (nb.cmd[p] + self.n_of[name] * (P.N_REMOTE if self.loopback else 1)) & M32
        return nb


class Expect2(H.Expect):
    def __init__(self, L):
        self.L = L
        self.pay, self.res, self.hash, self.rhash = {}, {}, {}, {}
        self.rev_diff, self.ieee_diff = {}, {}
        self.tgt = {n: L.targets(n) for n in H.PROD}
        for name in H.PROD:
            for i in range(L.n_of[name]):
                pw = H.landing_payloads(L, name, i)
                self.pay[(name, i)] = pw
                self.hash[(name, i)] = H.fnv_rows(pw)
                if name != "G":
                    r = H.sfpu_sum(pw)
                    self.res[(name, i)] = r
                    self.rhash[(name, i)] = int(H.fnv_rows(r)[0])
                    # order control: the same 8 tiles summed in REVERSED chip order (must differ somewhere, so a
                    # bit-exact match with the forward golden proves the fixed chip order) and the IEEE+FTZ chain
                    self.rev_diff[(name, i)] = int((H.sfpu_sum(pw[::-1]) != r).sum())
                    self.ieee_diff[(name, i)] = int((H.ieee_ftz_sum(pw) != r).sum())

    def commands(self, c, name):
        L, p = self.L, H.PROD.index(name)
        out, w = [], L.b.cmd[p]
        for i in range(L.n_of[name]):
            if L.dropped(c, p, i):
                continue
            srcs = [v for v in range(P.N_CHIPS) if v != c] if L.loopback else [c]
            for v in srcs:
                out.append((w, i, v, L.size(name, i), i & 1))
                w = (w + 1) & M32
        return out


def elf_census(src_sha):
    """builds of THIS source sha in the JIT cache (tag symbol ccl_tag_<sha>): per kernel/risc text bytes + fabric
    symbols. single_fabric_endpoint needs fabric symbols in ccl_c (fabric mode) and in no other CCL binary."""
    import re as _re
    import elf_census as EC
    root = os.environ.get("TT_METAL_CACHE", "")
    out = {"root": root, "builds": [], "error": None}
    tag = f"ccl_tag_{src_sha}"
    fab_re = _re.compile(r"(?i)fabric|edm|mc_fused|mc_inc|uc_inc")
    try:
        for kname in ("ccl_c", "ccl_p", "ccl_sum", "ccl_prep"):
            for risc, paths in EC.find_kernel_elfs(root, kname).items():
                for pth in paths:
                    e = EC.parse_elf(pth)
                    names = [s["name"] for s in e["symbols"]]
                    if tag not in names:
                        continue
                    fsyms = sorted({n for n in names if fab_re.search(n)})
                    out["builds"].append({"kernel": kname, "risc": risc, "text": EC.sizes(e)["text"],
                                          "hash_dir": pth.split(os.sep)[-3], "fabric_syms": len(fsyms),
                                          "fabric_sym_examples": fsyms[:4]})
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    return out




# ============================================================================================== tier S (k07_ccl_cards)
def run_one_s(S, spec, res):
    import torch
    ttnn = S.ttnn
    name = spec["name"]
    prods = spec["prods"]
    niter = spec["niter"]
    iter0 = spec["iter0"]
    kinds = spec["kinds"]
    sizes = spec["sizes"]
    chunk = spec["chunk"]
    is_bench = kinds[0] >= P.KIND_BENCH
    rec = {"name": name, "prods": prods, "niter": niter, "iter0": iter0, "sizes": sizes, "chunk": chunk,
           "bench": int(is_bench)}
    res.setdefault("tier_s", []).append(rec)

    # 1. PREP on blk_s
    t_prep0 = time.time()
    pd_prep = H.prep_program_s(ttnn, S.base_s, prods=prods, go0=0, done0=0, ldone0=0,
                               wr0=spec["wr0"], cnt0=spec["cnt0"])
    launch_all(S, {c: pd_prep for c in range(S.n)}, blk=S.blk_s)
    ttnn.synchronize_device(S.mesh)
    rec["t_prep_s"] = round(time.time() - t_prep0, 3)

    # 2. Build and launch bench_program_s across all 8 chips
    dm_cyc = int(os.environ.get("K07_DEADMAN", str(15_000_000_000)))
    t_enq0 = time.time()
    pds = {}
    for c in range(S.n):
        scratch = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
        core_c = ttnn.CoreCoord(*H.CELLS_S["C"])
        east = list(ttnn.setup_fabric_connection(S.fn[c], S.fn[(c + 1) % S.n],
                    int(ttnn.get_forwarding_link_indices(S.fn[c], S.fn[(c + 1) % S.n])[0]), scratch, core_c))
        west = list(ttnn.setup_fabric_connection(S.fn[c], S.fn[(c + S.n - 1) % S.n],
                    int(ttnn.get_forwarding_link_indices(S.fn[c], S.fn[(c + S.n - 1) % S.n])[0]), scratch, core_c))
        pds[c] = H.bench_program_s(ttnn, S.blk_s, S.base_s, S.vxy_s, c, S.K, spec, dm_cyc,
                                   (east, west, list(scratch.semaphores)))
    _save(res, f"s_launch_{name}")
    launch_all(S, pds, blk=S.blk_s)
    rec["t_enqueue_s"] = round(time.time() - t_enq0, 3)

    # 3. Wait for all 8 chips to open fabric connections and report OFF_READY == done_target on collector S.K
    kd = S.dev_ids[S.K]
    cx, cy = S.vxy_s["C"]
    t_rdy0 = time.time()
    rdy_polls = 0
    while True:
        rdy = int(ttnn.cluster.read_reg(kd, cx, cy, S.base_s + P.OFF_READY))
        rdy_polls += 1
        if ((rdy - spec["done_target"]) & M32) < 0x80000000:
            break
        if time.time() - t_rdy0 > 60:
            rec["hang"] = f"READY {rdy} != {spec['done_target']} after 60 s"
            res["hangs"] = res.get("hangs", 0) + 1
            return rec
    rec["t_ready_s"] = round(time.time() - t_rdy0, 4)
    rec["ready_polls"] = rdy_polls

    # 4. Release GO on collector S.K and time until DONE == done_target
    t_go = time.perf_counter()
    ttnn.cluster.write_to_core_immediate(kd, cx, cy, S.base_s + P.OFF_GO, struct.pack("<I", spec["go_target"]))
    polls = 0
    done = 0
    while True:
        done = int(ttnn.cluster.read_reg(kd, cx, cy, S.base_s + P.OFF_DONE))
        polls += 1
        if ((done - spec["done_target"]) & M32) < 0x80000000:
            break
        if time.perf_counter() - t_go > 120:
            ttnn.cluster.write_to_core_immediate(kd, cx, cy, S.base_s + P.OFF_TERM, struct.pack("<I", 1))
            rec["hang"] = f"DONE {done} != {spec['done_target']} after 120 s"
            res["hangs"] = res.get("hangs", 0) + 1
            return rec
    t_wall = time.perf_counter() - t_go
    ttnn.synchronize_device(S.mesh)
    rec["done_reached"] = 1
    rec["polls"] = polls
    rec["t_wall_s"] = round(t_wall, 6)
    rec["wall_us_per_iter"] = round(t_wall * 1e6 / max(niter, 1), 4)

    # 5. Read back full blk_s from all 8 chips via fast-dispatch CQ
    t_rb0 = time.time()
    dts = ttnn.get_device_tensors(S.blk_s)
    chips_w = [(ttnn.to_torch(dt).to(torch.int64).numpy() & M32).astype(np.uint32).reshape(len(H.ORDER_S), -1)
               for dt in dts]
    rec["t_readback_s"] = round(time.time() - t_rb0, 3)

    # 6. Verify status, iterations, 8-chip bit-identity, and golden bit-exactness
    idx_of = {nm: i for i, nm in enumerate(H.ORDER_S)}
    problems = []
    status_ok = 1
    iters_ok = 1
    for c in range(S.n):
        cw = chips_w[c][idx_of["C"]]
        cst = int(cw[P.OFF_REC // 4 + P.R_STATUS])
        if cst != P.STATUS_OK:
            status_ok = 0
            problems.append(f"chip{c}/C status={cst}")
        for nm in prods:
            pw = chips_w[c][idx_of[nm]]
            pst = int(pw[P.OFF_REC // 4 + P.R_STATUS])
            pit = int(pw[P.OFF_REC // 4 + P.R_ITERS])
            if pst != P.STATUS_OK:
                status_ok = 0
                problems.append(f"chip{c}/{nm} status={pst} dead={pw[P.OFF_REC // 4 + P.R_DEAD_TAG]}")
            if pit != niter:
                iters_ok = 0
                problems.append(f"chip{c}/{nm} iters={pit} != {niter}")

    bitident = 1
    golden_ok = 1
    cyc_by_prod = {}
    samps_by_prod = {}
    rhash_by_prod = {}

    for p, nm in enumerate(prods):
        is_hub = (nm != "G")
        slot_b = P.SLOT_H if is_hub else P.SLOT_G_S
        slot_w = slot_b // 4
        cyc_list = []
        samps_all = []
        rhashes = []
        for c in range(S.n):
            pw = chips_w[c][idx_of[nm]]
            rb = P.OFF_REC // 4
            t_go64 = (int(pw[rb + P.R_T_GO_HI]) << 32) | int(pw[rb + P.R_T_GO])
            t_end64 = (int(pw[rb + P.R_T_END_HI]) << 32) | int(pw[rb + P.R_T_END])
            cyc_list.append(t_end64 - t_go64)
            ns = min(int(pw[rb + P.R_NSAMP]), P.NSAMP_MAX)
            soff = (P.OFF_SAMPLES_H if is_hub else P.OFF_SAMPLES_G) // 4
            if ns > 0:
                samps_all.append(pw[soff: soff + ns].astype(np.float64))
            rhashes.append(int(pw[rb + P.R_HASH]))
        cyc_by_prod[nm] = cyc_list
        rhash_by_prod[nm] = rhashes
        if samps_all:
            samps_by_prod[nm] = np.concatenate(samps_all)

        if is_bench:
            # Check both parities (par=0 and par=1) of OFF_LAND and OFF_RES across all 8 chips + vs golden
            if is_hub and len(set(rhashes)) != 1:
                bitident = 0
                problems.append(f"{nm} R_HASH not identical across 8 chips: {[hex(x) for x in rhashes]}")
            for par in (0, 1):
                nb = P.SLOT_H if is_hub else sizes[0]
                nw = nb // 4
                if is_hub:
                    cancel = (par == 1) or (kinds[p] == P.KIND_BENCH_CANCEL)
                    k_kind = P.KIND_CANCEL if cancel else P.KIND_RANDOM
                    exp_pay = H.gen_h_many([(iter0 + par, s, p, k_kind) for s in range(P.N_CHIPS)])
                    exp_res = H.sfpu_sum(exp_pay)
                else:
                    exp_pay = np.stack([H.gen_g(iter0 + par, s, p, nb) for s in range(P.N_CHIPS)])
                    exp_res = None
                exp_shash = H.fnv_rows(exp_pay)
                exp_rhash = int(H.fnv_rows(exp_res)[0]) if is_hub else nb

                ref_land = None
                ref_res = None
                for c in range(S.n):
                    pw = chips_w[c][idx_of[nm]]
                    lo = (P.OFF_LAND + par * P.N_CHIPS * slot_b) // 4
                    got_land = np.stack([pw[lo + s * slot_w: lo + s * slot_w + nw] for s in range(P.N_CHIPS)])
                    if ref_land is None:
                        ref_land = got_land
                    elif not np.array_equal(got_land, ref_land):
                        bitident = 0
                        problems.append(f"{nm} par{par} chip{c} LAND != chip0")
                    if not np.array_equal(got_land, exp_pay):
                        golden_ok = 0
                        problems.append(f"{nm} par{par} chip{c} LAND != golden")
                    row = pw[P.OFF_ROWS // 4 + par * P.ROW_WORDS: P.OFF_ROWS // 4 + (par + 1) * P.ROW_WORDS]
                    if not np.array_equal(row[:8], exp_shash) or int(row[8]) != exp_rhash:
                        golden_ok = 0
                        problems.append(f"{nm} par{par} chip{c} row hash mismatch")
                    if is_hub:
                        ro = (P.OFF_RES + par * P.SLOT_H) // 4
                        got_res = pw[ro: ro + nw]
                        if ref_res is None:
                            ref_res = got_res
                        elif not np.array_equal(got_res, ref_res):
                            bitident = 0
                            problems.append(f"{nm} par{par} chip{c} RES != chip0")
                        if not np.array_equal(got_res, exp_res):
                            golden_ok = 0
                            problems.append(f"{nm} par{par} chip{c} RES != whemu.sfpu_sum")
        else:
            # Verify-mode (niter=16): check per-iteration row hashes on all 8 chips + final 2 parities of LAND/RES
            for i in range(niter):
                k = iter0 + i
                par = i & 1
                nb = P.SLOT_H if is_hub else sizes[k % len(sizes)]
                nw = nb // 4
                if is_hub:
                    exp_pay = H.gen_h_many([(k, s, p, kinds[p]) for s in range(P.N_CHIPS)])
                    exp_res = H.sfpu_sum(exp_pay)
                else:
                    exp_pay = np.stack([H.gen_g(k, s, p, nb) for s in range(P.N_CHIPS)])
                    exp_res = None
                exp_shash = H.fnv_rows(exp_pay)
                exp_rhash = int(H.fnv_rows(exp_res)[0]) if is_hub else nb
                ref_row = None
                for c in range(S.n):
                    pw = chips_w[c][idx_of[nm]]
                    row = pw[P.OFF_ROWS // 4 + i * P.ROW_WORDS: P.OFF_ROWS // 4 + (i + 1) * P.ROW_WORDS]
                    if ref_row is None:
                        ref_row = row[:9]
                    elif not np.array_equal(row[:9], ref_row):
                        bitident = 0
                        problems.append(f"{nm} iter{i} chip{c} row[:9] != chip0")
                    if not np.array_equal(row[:8], exp_shash) or int(row[8]) != exp_rhash:
                        golden_ok = 0
                        problems.append(f"{nm} iter{i} chip{c} row hash != golden")
                    if i >= niter - 2:
                        lo = (P.OFF_LAND + par * P.N_CHIPS * slot_b) // 4
                        got_land = np.stack([pw[lo + s * slot_w: lo + s * slot_w + nw] for s in range(P.N_CHIPS)])
                        if not np.array_equal(got_land, exp_pay):
                            golden_ok = 0
                            problems.append(f"{nm} iter{i} chip{c} LAND != golden")
                        if is_hub:
                            ro = (P.OFF_RES + par * P.SLOT_H) // 4
                            got_res = pw[ro: ro + nw]
                            if not np.array_equal(got_res, exp_res):
                                golden_ok = 0
                                problems.append(f"{nm} iter{i} chip{c} RES != whemu.sfpu_sum")

    rec["status_ok"] = status_ok
    rec["iters_ok"] = iters_ok
    rec["bitident_8chips"] = bitident
    rec["golden_ok"] = golden_ok
    rec["ok"] = int(status_ok == 1 and iters_ok == 1 and bitident == 1 and golden_ok == 1 and not problems)
    rec["problems"] = problems[:10]
    rec["cycles_by_prod"] = {k: [int(x) for x in v] for k, v in cyc_by_prod.items()}
    rec["cycles_per_iter_med"] = {k: round(float(np.median(v)) / max(niter, 1), 2) for k, v in cyc_by_prod.items()}
    rec["rhash_by_prod"] = {k: [hex(x) for x in v] for k, v in rhash_by_prod.items()}
    rec["_raw_samples"] = samps_by_prod
    print(f"[k07] {name}: ok={rec['ok']} bitident={bitident} golden={golden_ok} niter={niter} "
          f"wall={rec['t_wall_s']}s ({rec['wall_us_per_iter']} us/iter) cyc/iter={rec['cycles_per_iter_med']}",
          flush=True)
    if problems:
        print(f"[k07]   PROBLEMS: {problems[:6]}", flush=True)
    return rec


def run_tier_s(S, res):
    ttnn = S.ttnn
    try:
        ttnn.deallocate(S.blk)
    except Exception:
        pass
    S.blk_s, S.base_s = H.alloc_block_s(ttnn, S.mesh)
    S.vxy_s = H.virt_xy_s(S.mesh)
    res["setup_s"] = {"base_s": S.base_s, "vxy_s": S.vxy_s, "cells_s": H.CELLS_S, "blk_bytes_s": P.BLK_BYTES_S}
    n_bench = int(os.environ.get("K07_NITER", "2500" if SMOKE else "250000"))
    n_cal = int(os.environ.get("K07_NCAL", "1000" if SMOKE else "50000"))
    n_ver = 4 if SMOKE else 16

    specs = [
        dict(name="ag_verify", prods=["G"], niter=n_ver, iter0=0, kinds=[P.KIND_RANDOM],
             sizes=[256, 1024, 10240], chunk=P.CHUNK_S, go_target=1, done_target=8, ldone_target=1,
             wr0=[0], cnt0=[[0, 0]]),
        dict(name="ar_verify", prods=["R0", "R1", "R2", "R3", "R4"], niter=n_ver, iter0=0,
             kinds=[P.KIND_RANDOM, P.KIND_CANCEL, P.KIND_RANDOM, P.KIND_CANCEL, P.KIND_RANDOM],
             sizes=[4096], chunk=P.CHUNK_S, go_target=1, done_target=8, ldone_target=5,
             wr0=[0] * 5, cnt0=[[0, 0] for _ in range(5)]),
        dict(name="ag_1k_cal", prods=["G"], niter=n_cal, iter0=100, kinds=[P.KIND_BENCH],
             sizes=[1024], chunk=P.CHUNK_S, go_target=1, done_target=8, ldone_target=1,
             wr0=[0], cnt0=[[0, 0]]),
        dict(name="ag_0p25k", prods=["G"], niter=n_bench, iter0=200, kinds=[P.KIND_BENCH],
             sizes=[256], chunk=P.CHUNK_S, go_target=1, done_target=8, ldone_target=1,
             wr0=[0], cnt0=[[0, 0]]),
        dict(name="ag_1k", prods=["G"], niter=n_bench, iter0=300, kinds=[P.KIND_BENCH],
             sizes=[1024], chunk=P.CHUNK_S, go_target=1, done_target=8, ldone_target=1,
             wr0=[0], cnt0=[[0, 0]]),
        dict(name="ag_10k", prods=["G"], niter=n_bench, iter0=400, kinds=[P.KIND_BENCH],
             sizes=[10240], chunk=P.CHUNK_S, go_target=1, done_target=8, ldone_target=1,
             wr0=[0], cnt0=[[0, 0]]),
        dict(name="ar_20k_fp32", prods=["R0", "R1", "R2", "R3", "R4"], niter=n_bench, iter0=500,
             kinds=[P.KIND_BENCH] * 5, sizes=[4096], chunk=P.CHUNK_S, go_target=1, done_target=8, ldone_target=5,
             wr0=[0] * 5, cnt0=[[0, 0] for _ in range(5)]),
    ]
    by_name = {}
    for sp in specs:
        r = run_one_s(S, sp, res)
        by_name[sp["name"]] = r
        if r.get("done_reached") != 1:
            res["aborted_at_s"] = sp["name"]
            break

    # Calibrate AICLK (MHz = cycles / us) from (ag_1k - ag_1k_cal) two-point delta and long-run ratios
    f_mhz = 1000.0
    f_note = "nominal 1000 MHz"
    if "ag_1k" in by_name and "ag_1k_cal" in by_name:
        r2, r1 = by_name["ag_1k"], by_name["ag_1k_cal"]
        if r2.get("done_reached") == 1 and r1.get("done_reached") == 1:
            c2 = float(np.median(r2["cycles_by_prod"]["G"]))
            c1 = float(np.median(r1["cycles_by_prod"]["G"]))
            dt_s = r2["t_wall_s"] - r1["t_wall_s"]
            if dt_s > 0.01:
                est = (c2 - c1) / (dt_s * 1e6)
                if 500.0 <= est <= 1500.0:
                    f_mhz = est
                    f_note = f"two-point calibrated (ag_1k {r2['niter']} - {r1['niter']} iters): {est:.2f} MHz"
    res["aiclk_mhz"] = round(f_mhz, 2)
    res["aiclk_note"] = f_note

    # Compute latency percentiles in microseconds for each benchmark collective
    bench_summary = {}
    for bname, key_prod in (("ag_0p25k", "G"), ("ag_1k", "G"), ("ag_10k", "G"), ("ar_20k_fp32", "R4")):
        r = by_name.get(bname)
        if not r or r.get("done_reached") != 1:
            continue
        samps = r.get("_raw_samples", {}).get(key_prod)
        cyc_med = r["cycles_per_iter_med"].get(key_prod, 0.0)
        mean_us = cyc_med / f_mhz
        if samps is not None and samps.size > 0:
            us_arr = samps / f_mhz
            p50 = float(np.percentile(us_arr, 50))
            p90 = float(np.percentile(us_arr, 90))
            p99 = float(np.percentile(us_arr, 99))
            n_samples = int(samps.size)
        else:
            p50 = p90 = p99 = mean_us
            n_samples = 0
        r.pop("_raw_samples", None)
        r["latency_us"] = {
            "p50": round(p50, 3),
            "p90": round(p90, 3),
            "p99": round(p99, 3),
            "mean_from_cycles": round(mean_us, 3),
            "wall_us_per_iter": r["wall_us_per_iter"],
            "n_samples": n_samples,
            "key_prod": key_prod,
        }
        bench_summary[bname] = r["latency_us"]
    for r in res.get("tier_s", []):
        r.pop("_raw_samples", None)
    res["bench_summary"] = bench_summary
    _save(res, "tier_s_done")


def session_body(ttnn, mesh, res=None, phases=None):
    """everything after the mesh open: also the body of a sim_session job (returns res)."""
    res = res if res is not None else {"steps": {}, "phases": [], "t_start": time.time()}
    res.setdefault("steps", {})
    res.setdefault("phases", [])
    _save(res, "setup")
    S = setup(ttnn, mesh, res)
    _W, winfo = H.whemu()
    res["whemu"] = winfo
    res["src_sha"] = H.src_sha()
    res["file_shas"] = H.file_shas()
    plan = phase_plan(S.n, S.loop, S.X)
    want = phases or PHASES
    models = {c: H.ChipModel() for c in range(S.n)}
    bases = None
    wrap0 = None
    for ph in plan:
        if ph["name"] not in want:
            continue
        if ph["prep"] is not None:
            bases = ph["prep"]
            _save(res, f"prep_{ph['name']}")
            run_prep(S, bases, res, ph["name"])
            for c in range(S.n):
                models[c].prep(bases)
            if ph.get("wrapset"):
                wrap0 = bases.copy()
        elif bases is None:
            continue
        drop = ph.get("drop")
        if drop is not None and S.loop:
            drop = (0, drop[1], drop[2])
        L = Launch2(ph["n"], ph["iter0"], bases, S.n, S.loop, drop=drop)
        _save(res, f"expect_{ph['name']}")
        E = Expect2(L)
        rec = run_test(S, L, E, models, ph, res)
        _save(res, f"done_{ph['name']}")
        if rec.get("done_reached") != 1:
            res["aborted_at"] = ph["name"]
            break
        bases = L.after() if not ph.get("term") else None
        if ph.get("wrapset") and bases is not None:
            res["wrap_final"] = bases.as_dict()
    if wrap0 is not None and "wrap_final" in res:
        res["wrap_initial"] = wrap0.as_dict()
    if _tier() == "S" and not res.get("aborted_at"):
        run_tier_s(S, res)
    res["elf"] = elf_census(res["src_sha"])
    _save(res, "census")
    return res


# ============================================================================================== child / parent
def child():
    if os.environ.get("MK_SIM") == "1" and not LOOPBACK:
        for k, v in SIM_CHILD_ENV.items():
            os.environ.setdefault(k, v)
    import ttnn
    res = {"steps": {}, "phases": [], "t_start": time.time()}
    _save(res, "open")
    t0 = time.time()
    if not LOOPBACK:
        if _tier() == "S":
            rc = ttnn.FabricRouterConfig()
            rc.max_packet_payload_size_bytes = 6144
            ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, router_config=rc)
        else:
            ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    kw = {"l1_small_size": 1 << 15} if _tier() == "S" else {}
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*MESH_SHAPE), **kw)
    res["steps"]["open"] = round(time.time() - t0, 2)
    res["opened"] = 1
    print(f"[k06] mesh {MESH_SHAPE} open in {res['steps']['open']} s", flush=True)
    try:
        session_body(ttnn, mesh, res)
    finally:
        _save(res, "close")
        t1 = time.time()
        ttnn.close_mesh_device(mesh)
        if not LOOPBACK:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        res["steps"]["close"] = round(time.time() - t1, 2)
        res["closed"] = 1
        _save(res, "done")
    print("[k06] child done", flush=True)


def run_child():
    for p in (PROGRESS, PROGRESS + ".tmp"):
        if os.path.exists(p):
            os.remove(p)
    t0 = time.time()
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--child"] + [a for a in sys.argv[1:]
                         if a != "--child"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    sim_lines = []

    def pump():
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            s = line.strip()
            if s.startswith("[") and "KHz" in s and "seconds" in s:
                sim_lines.append(s)
    th = threading.Thread(target=pump, daemon=True)
    th.start()
    last, hang, rc = t0, None, None
    try:
        while True:
            try:
                rc = p.wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                pass
            if os.path.exists(PROGRESS):
                last = max(last, os.path.getmtime(PROGRESS))
            now = time.time()
            if now - last > STALL_S or now - t0 > BUDGET_S:
                cur = None
                try:
                    cur = json.load(open(PROGRESS)).get("current")
                except Exception:
                    pass
                hang = f"stalled at '{cur}' ({now - last:.0f} s without progress, {now - t0:.0f} s total)"
                print(f"[k06] WATCHDOG: {hang} -> SIGINT, then SIGKILL", flush=True)
                p.send_signal(signal.SIGINT)
                try:
                    rc = p.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    p.kill()
                    rc = p.wait()
                break
    except KeyboardInterrupt:
        p.send_signal(signal.SIGINT)
        try:
            rc = p.wait(timeout=90)
        except subprocess.TimeoutExpired:
            p.kill()
            rc = p.wait()
        hang = "interrupted (KeyboardInterrupt in the parent)"
    th.join(timeout=10)
    res = {}
    if os.path.exists(PROGRESS):
        try:
            res = json.load(open(PROGRESS))
        except Exception as e:
            res = {"error": f"unreadable progress file: {e}"}
    res["rc"], res["wall_s"] = rc, round(time.time() - t0, 1)
    res["sim_exit_lines"] = sim_lines[-4:]
    if hang:
        res["hang"] = hang
    return res


def summarize(m, res):
    """gate metrics from the child's record."""
    phases = {ph["name"]: ph for ph in res.get("phases", [])}
    m["child"] = {k: v for k, v in res.items() if k not in ("phases", "elf")}
    m["phases"] = [{k: v for k, v in ph.items() if k != "chips"} |
                   {"chips": [{k: ck[k] for k in ("chip", "compared", "bad", "status", "iters", "dead_tag", "term_at",
                                                  "c_rec") if k in ck} | {"problems": ck.get("problems", [])[:4]}
                              for ck in ph.get("chips", [])]} for ph in res.get("phases", [])]
    want = PHASES
    complete = [n for n in want if n in phases and phases[n].get("done_reached") == 1 and "chips" in phases[n]]
    hangs = (1 if res.get("hang") else 0) + int(res.get("hangs", 0)) + \
        sum(int(phases[n].get("dead", 0)) for n in complete) + (len(want) - len(complete))
    m["ccl_sim_hangs"] = hangs
    pos = [n for n in want if n != "B"]
    m["ccl_sim_bitexact"] = int(len(complete) == len(want) and all(phases[n]["ok"] == 1 for n in complete) and
                                not res.get("hang"))
    # wrap: every wrap-designated counter crossed 2^32 between the A1 PREP bases and the end of A2 (exact values are
    # model-checked words), every wait released at its target, >= 1 naive-compare witness, A phases clean
    wi, wf = res.get("wrap_initial"), res.get("wrap_final")
    crossed, total = 0, 0
    if wi and wf:
        pairs = [(wi["go"], wf["go"]), (wi["done"], wf["done"]), (wi["ldone"], wf["ldone"])]
        pairs += list(zip(wi["cmd"], wf["cmd"]))
        for a, b in zip(wi["cnt"], wf["cnt"]):
            pairs += list(zip(a, b))
        total = len(pairs)
        crossed = sum(1 for a, b in pairs if b < a)
    m["wrap_counters_crossed"] = f"{crossed}/{total}"
    a_ph = [phases[n] for n in ("A1", "A2") if n in phases and n in want]
    witnesses = sum(int(ph.get("wrap_witnesses", 0)) for ph in a_ph)
    m["wrap_witnesses"] = witnesses
    m["counter_wrap_test_ok"] = int(total > 0 and crossed == total and witnesses >= 1 and len(a_ph) >= 1 and
                                    all(ph.get("ok") == 1 and ph.get("release_ne_target", 1) == 0 for ph in a_ph))
    # single fabric endpoint: (a) only the C kernel got fabric args / semaphores (host descriptors), (b) the ELF census
    # of this source sha: fabric symbols in ccl_c, none in any other CCL binary, (c) C's per-producer command counts
    # and every landing matched the model (bit-exact phases), (d) C held both connections (R_CONN = 3, model word)
    elf = res.get("elf", {})
    builds = elf.get("builds", [])
    m["elf_builds"] = [{k: b[k] for k in ("kernel", "risc", "text", "fabric_syms")} for b in builds]
    c_fab = [b for b in builds if b["kernel"] == "ccl_c" and b["fabric_syms"] > 0]
    others_fab = [b for b in builds if b["kernel"] != "ccl_c" and b["fabric_syms"] > 0]
    kinds = {b["kernel"] for b in builds}
    one_kernel = all(all(x == 1 for x in ph.get("fabric_kernels_per_chip", [0])) for ph in res.get("phases", []))
    m["single_fabric_endpoint"] = int(LOOPBACK is False and len(c_fab) >= 1 and not others_fab and
                                      {"ccl_c", "ccl_p", "ccl_sum", "ccl_prep"} <= kinds and one_kernel and
                                      m["ccl_sim_bitexact"] == 1)
    m["c_brisc_text_bytes"] = max([b["text"] for b in builds if b["kernel"] == "ccl_c" and b["risc"] == "brisc"],
                                  default=None)
    m["max_text_bytes"] = max([b["text"] for b in builds], default=None)
    m["termination_ok"] = phases.get("B", {}).get("termination_ok")
    m["t_open_s"] = res.get("steps", {}).get("open")
    m["sim_cycles"], m["sim_khz"] = None, None
    for line in res.get("sim_exit_lines", []):
        try:
            m["sim_cycles"] = int(line.split("]")[0].strip("["))
            m["sim_khz"] = float(line.split("(")[1].split()[0])
        except Exception:
            pass
    lines = [f"mode {'loopback 1x1' if LOOPBACK else 'fabric 1x8'}; phases {want}; open {m['t_open_s']} s; rc "
             f"{res.get('rc')}; wall {res.get('wall_s')} s" + (f"; HANG {res['hang']}" if res.get("hang") else "")]
    for ph in res.get("phases", []):
        lines.append(f"{ph['name']}: ok {ph.get('ok')} bad {ph.get('bad_words')}/{ph.get('compared_words')} words, "
                     f"AR identical {ph.get('ar_identical_chips')}, waits {ph.get('waits')} release!=target "
                     f"{ph.get('release_ne_target')}, witnesses {ph.get('wrap_witnesses')}, AR words "
                     f"{ph.get('ar_words')} (reverse-order golden differs on {ph.get('ar_reverse_order_diff_words')}, "
                     f"exact zeros {ph.get('ar_zero_words')}), term "
                     f"{ph.get('termination_ok')}, enqueue {ph.get('t_enqueue_s')} s, traffic {ph.get('t_traffic_s')} "
                     f"s, readback {ph.get('t_readback_s')} s, polls {ph.get('polls')}")
        for ck in ph.get("chips", []):
            if ck.get("problems"):
                lines.append(f"  chip{ck['chip']}: {'; '.join(ck['problems'][:4])}")
    lines.append(f"wrap crossed {m['wrap_counters_crossed']}, witnesses {witnesses}; ELF ccl_c brisc text "
                 f"{m['c_brisc_text_bytes']} B, max {m['max_text_bytes']} B, fabric-symbol binaries other than ccl_c: "
                 f"{len(others_fab)}; elf error {elf.get('error')}")
    if _tier() == "S":
        ts = res.get("tier_s", [])
        bs = res.get("bench_summary", {})
        m["aiclk_mhz"] = res.get("aiclk_mhz")
        m["aiclk_note"] = res.get("aiclk_note")
        m["tier_s_launches"] = ts
        m["bench_summary"] = bs
        s_hangs = sum(1 for r in ts if r.get("done_reached") != 1 or r.get("hang"))
        m["ccl_hangs"] = int(hangs + s_hangs)
        v_iters = sum(sum(ck.get("iters", {}).values()) for ph in res.get("phases", []) for ck in ph.get("chips", [])[:1])
        s_iters = sum(int(r.get("niter", 0)) for r in ts if r.get("done_reached") == 1 and r.get("ok") == 1)
        m["ccl_iters"] = int(s_iters + v_iters)
        s_ok = (len(ts) == 7 and all(r.get("ok") == 1 and r.get("bitident_8chips") == 1 for r in ts))
        m["ccl_bitident_8chips"] = int(m["ccl_sim_bitexact"] == 1 and s_ok and m["ccl_hangs"] == 0)
        for bname, prefix in (("ag_0p25k", "ccl_ag025k_us"), ("ag_0p25k", "ccl_ag256b_us"),
                              ("ag_1k", "ccl_ag1k_us"), ("ag_10k", "ccl_ag10k_us"),
                              ("ar_20k_fp32", "ccl_ar20k_fp32_us")):
            if bname in bs:
                m[f"{prefix}_p50"] = bs[bname]["p50"]
                m[f"{prefix}_p99"] = bs[bname]["p99"]
                m[f"{prefix}_mean"] = bs[bname]["mean_from_cycles"]
        lines.append(f"tier S: aiclk {m.get('aiclk_mhz')} MHz ({m.get('aiclk_note')}), ccl_iters={m['ccl_iters']}, "
                     f"ccl_bitident_8chips={m['ccl_bitident_8chips']}, ccl_hangs={m['ccl_hangs']}")
        for bname in ("ag_0p25k", "ag_1k", "ag_10k", "ar_20k_fp32"):
            if bname in bs:
                b = bs[bname]
                lines.append(f"  {bname}: p50={b['p50']} us, p90={b['p90']} us, p99={b['p99']} us, "
                             f"mean={b['mean_from_cycles']} us, wall={b['wall_us_per_iter']} us/iter "
                             f"({b['n_samples']} samples)")
    if res.get("error"):
        lines.append(f"child error: {str(res['error'])[-600:]}")
    m["_notes"] = "\n".join(lines)[:8000]


def parent(m):
    import mesh_common as MC
    m.update(ccl_sim_bitexact=0, ccl_sim_hangs=1, counter_wrap_test_ok=0, single_fabric_endpoint=0)
    if _tier() == "S":
        m.update(ccl_bitident_8chips=0, ccl_hangs=1, ccl_iters=0)
    m["_git"] = {"overhang": MC.git_rev()}
    try:
        m["_git"]["tt_metal"] = subprocess.run(["git", "-c", "safe.directory=*", "-C",
                                                os.environ.get("TT_METAL_HOME", "/tt-metal"), "rev-parse", "--short",
                                                "HEAD"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        pass
    m["_files"] = ["mk/kernels/ccl/run_ccl.py", "mk/kernels/ccl/ccl_host.py", "mk/kernels/ccl/ccl_proto.hpp",
                   "mk/kernels/ccl/ccl_dm.hpp", "mk/kernels/ccl/ccl_c.cpp", "mk/kernels/ccl/ccl_p.cpp",
                   "mk/kernels/ccl/ccl_sum.cpp", "mk/kernels/ccl/ccl_prep.cpp", "mk/harness/tools/sim_session.py",
                   "mk/LEDGER.md"]
    m["_inputs"] = {"tier": _tier(), "mode": "loopback" if LOOPBACK else "fabric", "mesh": list(MESH_SHAPE),
                    "sim": int(MC.SIM), "sim_dir": os.environ.get("TT_METAL_SIMULATOR_HOME"), "smoke": int(SMOKE),
                    "phases": PHASES, "deadman_cycles": DEADMAN, "done_poll_s": DONE_POLL_S,
                    "term_stall_polls": TERM_STALL_POLLS, "src_sha": H.src_sha(), "file_shas": H.file_shas(),
                    "ccl_sim_mode": "fabric (decision, q05s)" if not LOOPBACK else "loopback (dev smoke)",
                    "g_sizes": H.G_SIZES, "chunk": P.CHUNK_MAX, "cells": H.CELLS,
                    "sim_child_env": SIM_CHILD_ENV if not LOOPBACK else {}}
    MC.write_metrics(m)
    res = run_child()
    try:
        m["_inputs"]["whemu"] = res.get("whemu")
        summarize(m, res)
    except Exception:
        m["error"] = "summarize: " + traceback.format_exc()[-1500:]
    if res.get("rc") not in (0, None) and not res.get("hang"):
        m["error"] = (m.get("error", "") + f" child rc {res.get('rc')} at '{res.get('current')}'").strip()
    if not res.get("opened") and res.get("rc") not in (0, None) and not res.get("hang"):
        m["_infra"] = 1          # died before the mesh open: environment
    if not LOOPBACK and m.get("ccl_sim_bitexact") == 1:
        m["_decisions"] = {"ccl_protocol": "k06 v1 (mk/kernels/ccl/ccl_proto.hpp)"}
    print("[k06] SUMMARY\n" + m.get("_notes", ""), flush=True)


if __name__ == "__main__":
    if "--child" in sys.argv:
        try:
            child()
        except Exception:
            traceback.print_exc()
            try:
                r = json.load(open(PROGRESS))
            except Exception:
                r = {}
            r["error"] = traceback.format_exc()[-3000:]
            with open(PROGRESS, "w") as f:
                json.dump(r, f, indent=1, default=str)
            sys.exit(3)
        sys.exit(0)
    import mesh_common as MC
    metrics = {}
    MC.guarded(parent, metrics)
    measured = bool(metrics.get("child", {}).get("steps"))
    sys.exit(0 if measured else 1)
