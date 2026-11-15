#!/usr/bin/env python3
"""Per-op device time of one real token. Runs the token eagerly with every ttnn op wrapped in device syncs, so each op's
time is its own. An empty sync pair is measured first and subtracted. Eager dispatch costs more host time than a trace
replay, so read this for where device time goes, not as a token total.
"""
import collections
import json
import os
import statistics
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(MK, "engine"))
sys.path.insert(0, MK)
GOLD = [11111, 16, 660, 270, 3584, 294, 3980, 14, 270, 5214, 6102, 769, 1047, 295, 1623, 12525]
PROMPT = [0, 671, 6102, 294, 8760, 344]
OPS = ["matmul", "add", "mul", "multiply", "subtract", "sub", "concat", "typecast", "all_gather", "sum", "rms_norm", "copy", "softmax", "clamp",
       "silu", "generic_op", "reshape", "permute", "slice", "transpose", "mean", "sqrt", "rsqrt", "softplus", "where", "to_layout",
       "tilize", "untilize", "sharded_to_interleaved", "interleaved_to_sharded", "to_memory_config", "experimental_all_gather",
       "copy_host_to_device_tensor", "from_device", "neg", "div", "exp"]


def main():
    import ttnn
    from live_model import Live40LEngine
    eng = Live40LEngine(max_ctx=1024)
    m, dev = eng.model, eng.dev
    first, _, _ = eng.prefill_or_extend(list(PROMPT), reset=True)
    out = [int(first)]
    for _ in range(4):
        out.append(int(eng.step_decode()))
    print("[prof] warm tokens ok", out == GOLD[:5], flush=True)
    syncs = []
    for _ in range(50):
        t = time.perf_counter(); ttnn.synchronize_device(dev); ttnn.synchronize_device(dev); syncs.append(time.perf_counter() - t)
    empty = statistics.median(syncs)
    print(f"[prof] empty sync pair {empty * 1e6:.0f} us", flush=True)
    tr = m._trace
    saved = dict(tr.tid)
    tr.tid = {"__keep__": 0}
    stats = collections.defaultdict(lambda: [0, 0.0])
    orig = {}

    def where():
        for fr in reversed(traceback.extract_stack(limit=9)[:-2]):
            if "/tt/" in fr.filename or "/kernels/" in fr.filename:
                return f"{os.path.basename(fr.filename)}:{fr.lineno}"
        return "?"

    depth = [0]

    def wrap(name, fn):
        def w(*a, **k):
            if depth[0]:
                return fn(*a, **k)
            depth[0] += 1
            ttnn.synchronize_device(dev)
            t = time.perf_counter()
            r = fn(*a, **k)
            ttnn.synchronize_device(dev)
            dt = time.perf_counter() - t - empty / 2
            depth[0] -= 1
            s = stats[(name, where())]
            s[0] += 1
            s[1] += dt
            return r
        return w

    for n in OPS:
        f = getattr(ttnn, n, None)
        if callable(f):
            orig[n] = f
            setattr(ttnn, n, wrap(n, f))
    t0 = time.perf_counter()
    nxt = int(eng.step_decode())
    wall = time.perf_counter() - t0
    for n, f in orig.items():
        setattr(ttnn, n, f)
    tr.tid = saved
    rows = sorted(((v[1] * 1e3, v[0], k[0], k[1]) for k, v in stats.items()), reverse=True)
    total = sum(r[0] for r in rows)
    print(f"[prof] token {nxt} expect {GOLD[5]}. eager wall {wall * 1e3:.1f} ms, sum of op times {total:.1f} ms, {sum(r[1] for r in rows)} ops", flush=True)
    for ms, n, op, loc in rows[:32]:
        print(f"[prof] {ms:8.2f} ms  n={n:4d}  {ms / n * 1e3:8.0f} us each  {op:22s} {loc}", flush=True)
    by = collections.defaultdict(float)
    for ms, n, op, loc in rows:
        by[op] += ms
    print("[prof] by op:", json.dumps({k: round(v, 1) for k, v in sorted(by.items(), key=lambda kv: -kv[1])}), flush=True)
    eng.close()


if __name__ == "__main__":
    sys.exit(main())
