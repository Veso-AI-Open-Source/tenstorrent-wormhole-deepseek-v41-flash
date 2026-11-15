#!/usr/bin/env python3
"""Real generation speed on the working engine. Tokens come from the cards, and time is the host wall clock per token.

Gate: the 16 reference tokens for "The capital of France is". Reports first run and repeat run, plus a profiled pass that
adds device syncs, so its per-part times are real but its total is slower than the unprofiled runs.

Run: MK_MX=1 mk/harness/tools/tt_run.sh --dev mk/engine/decode/bench_real.py
"""
import collections
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(MK, "engine"))
sys.path.insert(0, MK)

GOLD = [11111, 16, 660, 270, 3584, 294, 3980, 14, 270, 5214, 6102, 769, 1047, 295, 1623, 12525]
PROMPT = [0, 671, 6102, 294, 8760, 344]


def log(*a):
    print("[bench]", *a, flush=True)


def gen(eng, ids, n):
    """Prefill, then one host-timed step per token, using the engine's own calls."""
    t0 = time.perf_counter()
    first, _, _ = eng.prefill_or_extend(list(ids), reset=True)
    t_pre = time.perf_counter() - t0
    out, steps = [int(first)], []
    for _ in range(n - 1):
        t = time.perf_counter()
        out.append(int(eng.step_decode()))
        steps.append(time.perf_counter() - t)
    return out, t_pre, steps


def main():
    from live_model import Live40LEngine
    n = int(os.environ.get("BENCH_TOKENS", "16"))
    t0 = time.perf_counter()
    eng = Live40LEngine(max_ctx=1024)
    log(f"engine up in {time.perf_counter() - t0:.1f} s, MK_MX={os.environ.get('MK_MX', '0')}")
    m = eng.model
    res = {}
    try:
        for label in ("first", "repeat", "repeat2"):
            mx0 = (m.mx.hits, m.mx.misses) if m.mx is not None else None
            out, t_pre, steps = gen(eng, PROMPT, n)
            ok = int(out == GOLD[:n])
            med = statistics.median(steps) if steps else 0.0
            r = dict(tokens_ok=ok, out=out, prefill_s=round(t_pre, 3), ms_per_tok_median=round(med * 1e3, 2),
                     ms_per_tok_mean=round(sum(steps) / max(1, len(steps)) * 1e3, 2), tok_s_median=round(1.0 / med, 2) if med else 0)
            if mx0 is not None:
                r["mx_hits"], r["mx_misses"] = m.mx.hits - mx0[0], m.mx.misses - mx0[1]
            res[label] = r
            log(label, json.dumps({k: v for k, v in r.items() if k != "out"}))
            if not ok:
                log("TOKENS DIFFER", out)
        tr = m._trace
        tr.prof = collections.defaultdict(float)
        out, _, steps = gen(eng, PROMPT, n)
        tr.prof = dict(tr.prof)
        per = {k: round(v / max(1, len(steps)) * 1e3, 2) for k, v in tr.prof.items()}
        res["profiled_ms_per_token"] = per
        log("profile ms/token (with syncs)", json.dumps(per))
        tr.prof = None
        if m.mx is not None:
            d = m.mx.diag()
            log("mx diag words", sorted({hex(int(v)) for v in d[:, 20]}))
            log("mx kernel br us", round(float(((d[:, 27] - d[:, 26]) & 0xFFFFFFFF).max()) / 985.37, 1),
                "tr2 us", round(float(d[:, 30].max()) / 985.37, 1), "nc us", round(float(((d[:, 25] - d[:, 24]) & 0xFFFFFFFF).max()) / 985.37, 1))
    finally:
        eng.close()
    out_path = os.environ.get("BENCH_OUT", os.path.join(MK, "harness", "metrics", "bench_real.json"))
    json.dump(res, open(out_path, "w"), indent=1)
    log("wrote", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
