#!/usr/bin/env python3
"""Where the wall time of a traced decode token goes, host side and device side, without adding syncs to the token.

Part 1, host timeline: teacher-forced decode of a dev-set text through a copy of DecodeTrace.step with perf_counter
checkpoints only (no syncs). The blocking points are the router read (pick) and the logits read (head).
Part 2, device floor: every A and B trace of one token replayed back to back with no host work in between, one sync.
Part 3, glue ops of layer 3, each in its own trace replayed N times (like bench_layer.py), split finer.

Run: mk/harness/tools/tt_run.sh --dev mk/engine/decode/prof_host.py [--units landed] [--ingest 64] [--steps 64]
"""
import argparse
import collections
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(MK, "engine"))
sys.path.insert(0, os.path.join(MK, "regress"))
sys.path.insert(0, MK)
import units  # noqa: E402


def log(*a):
    print("[prof_host]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default="landed")
    ap.add_argument("--set", default="mk/regress/golden/heldout_prose_en.pt")
    ap.add_argument("--ingest", type=int, default=64)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--micro", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(MK, "harness", "metrics", "prof_host.json"))
    args = ap.parse_args()
    uinfo = units.apply(args.units)
    log("units", json.dumps(uinfo["states"]))
    import torch
    d = torch.load(os.path.join(os.path.dirname(MK), args.set), map_location="cpu")
    ids = [int(x) for x in d["ids"]]
    del d
    import ttnn
    from live_model import Live40LEngine
    eng = Live40LEngine(max_ctx=1024)
    m, dev = eng.model, eng.dev
    import model as M
    eng._reset_state_keep_trace(0)
    for t in ids[: args.ingest]:
        eng.step_decode(t)
    tr = m._trace
    log(f"ingested {args.ingest}, pos {m.pos}, pools", {f: (p.hits, p.misses) for f, p in m.pools.items()})

    # ---- part 1: the engine's own step with its perf_counter hook (DecodeTrace.timing), no syncs added
    miss0 = sum(p.misses for p in m.pools.values())
    m.dt_timing = {}                       # on the model: the trace object is replaced every 64 positions (ckv buckets)
    walls = []
    for i in range(args.ingest, args.ingest + args.steps):
        t = time.perf_counter()
        eng.step_decode(ids[i])
        walls.append(time.perf_counter() - t)
    tm = m.dt_timing
    m.dt_timing = None
    tr = m._trace
    n = max(1, tm.pop("n", 1))
    res = {"host_ms_mean": {k: round(v / n * 1e3, 3) for k, v in tm.items()},
           "wall_ms_median": round(statistics.median(walls) * 1e3, 2),
           "misses_per_token_mean": (sum(p.misses for p in m.pools.values()) - miss0) / max(1, args.steps)}
    for k, v in res["host_ms_mean"].items():
        log(f"{k:40s} {v:9.3f} ms/token mean")
    log("wall median", res["wall_ms_median"], "ms; misses/token", res["misses_per_token_mean"])

    # ---- part 2: device floor of the traced graph (A + B of every layer, no host work in between). Not with the
    # score tap: every A replay sends a socket page that nobody would read (the tap kernel then waits out its deadman).
    if m.tap is not None:
        json.dump(res, open(args.out, "w"), indent=1)
        log("wrote", args.out, "(tap on: no device-floor replay)")
        eng.close()
        return 0
    pos = m.pos
    keys = [tr._key(L, pos) for L in range(len(m.layers))]
    ttnn.synchronize_device(dev)
    reps = []
    for _ in range(5):
        ttnn.synchronize_device(dev)
        t = time.perf_counter()
        for L in range(len(m.layers)):
            ttnn.execute_trace(dev, tr.tid[keys[L]], cq_id=0, blocking=False)
            ttnn.execute_trace(dev, tr.tid[("B", L)], cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        reps.append(time.perf_counter() - t)
    res["device_floor_ms_AB_all_layers"] = round(statistics.median(reps) * 1e3, 2)
    log(f"device floor, A+B traces of 40 layers back to back: {res['device_floor_ms_AB_all_layers']} ms")
    reps = []
    for _ in range(5):
        ttnn.synchronize_device(dev)
        t = time.perf_counter()
        for L in range(len(m.layers)):
            ttnn.execute_trace(dev, tr.tid[keys[L]], cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        reps.append(time.perf_counter() - t)
    res["device_floor_ms_A_only"] = round(statistics.median(reps) * 1e3, 2)
    reps = []
    for _ in range(5):
        ttnn.synchronize_device(dev)
        t = time.perf_counter()
        m.head.logits(tr.x_in, tr.pre_in)
        reps.append(time.perf_counter() - t)
    res["head_logits_ms_isolated"] = round(statistics.median(reps) * 1e3, 2)
    log(f"A only {res['device_floor_ms_A_only']} ms, head logits isolated {res['head_logits_ms_isolated']} ms")

    # ---- part 3: glue ops of one layer, finer than bench_layer
    if args.micro:
        from mesh import rms_norm, mm
        N = 50
        mres = {}

        def measure(label, fn):
            ttnn.synchronize_device(dev)
            fn()
            ttnn.synchronize_device(dev)
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            try:
                fn()
            finally:
                ttnn.end_trace_capture(dev, tid, cq_id=0)
            ts = []
            for _ in range(3):
                ttnn.synchronize_device(dev)
                t = time.perf_counter()
                for _ in range(N):
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                ts.append((time.perf_counter() - t) / N)
            v = round(statistics.median(ts) * 1e6, 1)
            ttnn.release_trace(dev, tid)
            mres[label] = v
            log(f"[op] {label:44s} {v:8.1f} us")

        sink = m.sink_op
        L = 3
        l = m.layers[L]
        w = l.w
        x, pre = tr.x_in, tr.pre_in
        h_pre, ms = sink.pre_ms(x, pre)
        mm4 = mm(x, l.hc_attn.fn4)
        h = rms_norm(h_pre, w["attn_norm"])
        measure("empty: one copy of a 1-tile tensor", lambda: ttnn.copy(tr.pre_in, tr.bufs[0]["f_pre"]))
        measure("pre_ms", lambda: sink.pre_ms(x, pre))
        measure("mm(x, fn4) batched 4x[1,5120]x[5120,24]", lambda: mm(x, l.hc_attn.fn4))
        measure("mixes_1 kernel (sigmoid, softmax, Sinkhorn)", lambda: sink.mixes_1(mm4, ms, l.hc_attn.scale, l.hc_attn.base))
        measure("rms_norm [1,1,1,5120]", lambda: rms_norm(h_pre, w["attn_norm"]))
        measure("typecast h -> f32", lambda: ttnn.typecast(h, ttnn.float32))
        h32 = ttnn.typecast(h, ttnn.float32)
        measure("mm(h32, gate_w32) [5120x384] f32", lambda: mm(h32, l.moe.w["gate_w32"]))
        measure("post_only", lambda: sink.post_only(h, x, sink.mix_outs[0][1], sink.mix_outs[0][2]))
        measure("post_pre_ms", lambda: sink.post_pre_ms(h, x, sink.mix_outs[0][1], sink.mix_outs[0][2], sink.mix_outs[0][0]))
        measure("copy h [1,1,1,5120]", lambda: ttnn.copy(h, tr.bufs[L]["h"]))
        res["micro_us"] = mres
    json.dump(res, open(args.out, "w"), indent=1)
    log("wrote", args.out)
    eng.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
