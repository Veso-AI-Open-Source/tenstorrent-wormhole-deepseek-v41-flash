#!/usr/bin/env python3
"""G2 (tokens) + G3 (speed) in one pass, and G4 (sabotage). The gate owns prompts, timing and comparison.

Per set: prefill ids[:cut] with the engine, then teacher-force every remaining position through the traced decode
path (Live40LEngine.step_decode(tok)). Each step is timed HERE with perf_counter around the engine call (the logits
fetch included). Device logits are compared with the reference by dsv41/ref/evalmetrics.compare.
G2 passes when every set AND the pool have top1_decisive >= 0.98 and kl_mean <= 0.05, the engine ran traced, the
unit probes match the requested switches, and every returned token is the argmax of the logits the engine exposes.
G3 numbers (ms/token median/p90) are reported; land.py applies the ratchet.
G4: --sabotage weights|slots|routes corrupts the engine from the gate side after prefill (device write / monkeypatch),
then runs the same G2 on --positions (default 64). The sabotage must FAIL G2; if it passes, the gate is broken.

Run (cards):  mk/harness/tools/tt_run.sh --dev mk/regress/gate_tokens.py [--units landed|none|a,b] [--dev-set F.pt --cut 256]
              [--positions N] [--sabotage MODE] [--json OUT]
Exit: 0 = G2 pass (sabotage mode: sabotage detected), 1 = G2 fail (sabotage mode: NOT detected), 2 = bad inputs.
"""
import argparse
import bisect
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MK, "engine"))
sys.path.insert(0, HERE)
import units  # noqa: E402

LIMITS = {"top1_decisive_min": 0.98, "kl_mean_max": 0.05}
GOLDEN = os.path.join(HERE, "golden")
SETS = "code,prose_en,prose_zh,chat"
CHUNK = 128


def log(*a):
    print("[gate_tokens]", *a, flush=True)


def die(msg):
    log("BAD INPUT:", msg)
    sys.exit(2)


def manifest_sha(man, name, fname):
    for c in (man, man.get("files"), man.get("sets")):
        if isinstance(c, dict):
            for k in (name, fname, f"golden/{fname}"):
                v = c.get(k)
                if isinstance(v, str):
                    return v
                if isinstance(v, dict) and "sha256" in v:
                    return v["sha256"]
        if isinstance(c, list):
            for e in c:
                if isinstance(e, dict) and os.path.basename(str(e.get("file") or e.get("path") or "")) == fname:
                    return e.get("sha256")
    return None


def load_sets(args):
    import torch
    out = []
    if args.dev_set:
        todo = [(os.path.splitext(os.path.basename(p))[0], p, None) for p in args.dev_set]
    else:
        mp = os.path.join(GOLDEN, "MANIFEST.json")
        if not os.path.exists(mp):
            die(f"{mp} missing (golden sets not built)")
        man = json.load(open(mp))
        todo = []
        for name in args.sets.split(","):
            fname = f"heldout_{name}.pt"
            want = manifest_sha(man, name, fname)
            if not want:
                die(f"no sha256 for {name} in MANIFEST")
            todo.append((name, os.path.join(GOLDEN, fname), want))
    for name, path, want in todo:
        if os.sep + "sealed" + os.sep in os.path.abspath(path):
            die("sealed sets are not for this gate")
        raw = open(path, "rb").read()                      # hash the exact bytes we load
        got = hashlib.sha256(raw).hexdigest()
        if want is not None and got != want:
            die(f"{name}: sha256 {got} != MANIFEST {want}")
        d = torch.load(io.BytesIO(raw), map_location="cpu")
        del raw
        ids = [int(x) for x in d["ids"]]
        cut = int(args.cut if (args.dev_set and args.cut) else d.get("cut", args.cut or 256))
        if d["logits"].shape[0] != len(ids) or not 2 <= cut < len(ids):
            die(f"{name}: logits {tuple(d['logits'].shape)} vs {len(ids)} ids, cut {cut}")
        n = len(ids) - cut if not args.positions else min(args.positions, len(ids) - cut)
        out.append(dict(name=name, path=os.path.relpath(path, os.path.dirname(MK)), sha256=got, verified=want is not None,
                        ids=ids, cut=cut, n=n, logits=d["logits"], src=d.get("src")))
        log(f"set {name}: {len(ids)} ids, cut {cut}, {n} decode positions, sha256 {got[:16]} "
            f"{'verified against MANIFEST' if want else '(dev set, no MANIFEST)'}")
    return out


# ---------------------------------------------------------------------------------------------- G4 sabotage
def sabotage(mode, eng, seed=1234):
    """Corrupt the loaded engine from outside. Never through engine flags."""
    import torch
    import ttnn
    m, g = eng.model, torch.Generator().manual_seed(seed)
    if mode == "weights":                          # device write: one resident attention weight of a middle layer
        from mesh import chip
        L, key = len(m.layers) // 2, "wq_a"
        w = m.layers[L].w[key]
        before = chip(w)
        junk = torch.randn(tuple(before.shape), generator=g) * float(before.std())
        how = "copy_host_to_device_tensor"
        try:
            host = ttnn.from_torch(junk, dtype=w.dtype, layout=w.layout, mesh_mapper=ttnn.ReplicateTensorToMesh(m.dev))
            ttnn.copy_host_to_device_tensor(host, w)
        except Exception as e:                     # a device temp: drop the live traces first (allocation-after-capture TRAP)
            how = f"ttnn.copy (h2d write refused: {str(e)[:120]})"
            if m._trace is not None:
                m._trace.release()
                m._trace = None
            src = ttnn.from_torch(junk, dtype=w.dtype, layout=w.layout, device=m.dev,
                                  mesh_mapper=ttnn.ReplicateTensorToMesh(m.dev), memory_config=w.memory_config())
            ttnn.copy(src, w)
            ttnn.deallocate(src)
        ttnn.synchronize_device(m.dev)
        changed = float((chip(w) != before).float().mean())
        if changed < 0.5:
            die(f"weights sabotage did not land ({changed:.3f} of elements changed)")
        return {"mode": mode, "layer": L, "tensor": key, "shape": list(before.shape), "how": how, "changed_frac": round(changed, 4)}
    if mode == "slots":                            # the slot directory lies: each pick is served another resident record
        stats = {"served_wrong": 0}

        def other(where, sid):
            filled = sorted(set(where.values()))
            if len(filled) < 2:
                return sid
            return filled[(bisect.bisect_left(filled, sid) + len(filled) // 2) % len(filled)]

        if m.mx is not None:
            mx, orig = m.mx, m.mx._ensure

            def bad_mx(keys):
                orig(keys)
                out = [mx.slot_addr[other(mx.where, mx.where[k])] for k in keys]
                stats["served_wrong"] += len(keys)
                return out
            mx._ensure = bad_mx
            target = "MxExperts._ensure"
        else:
            for pool in m.pools.values():
                def bad_pool(keys, get_host, _p=pool, _o=pool.ensure):
                    _o(keys, get_host)
                    stats["served_wrong"] += len(keys)
                    return [_p.slot[other(_p.where, _p.where[k])] for k in keys]
                pool.ensure = bad_pool
            target = f"ExpertPool.ensure x{len(m.pools)}"
        return {"mode": mode, "target": target, "stats": stats}
    if mode == "routes":                           # random experts instead of the router's picks (weights kept)
        stats = {"picks": 0}
        for layer in m.layers:
            for fname in ("pick", "pick_scores"):
                def bad(*a, _o=getattr(layer.moe, fname), **k):
                    idx, wt, sc = _o(*a, **k)
                    stats["picks"] += idx.shape[0]
                    rnd = torch.stack([torch.randperm(sc.shape[-1], generator=g)[: idx.shape[-1]] for _ in range(idx.shape[0])])
                    return rnd.to(idx.dtype), wt, sc
                setattr(layer.moe, fname, bad)
        return {"mode": mode, "target": "MoE.pick/pick_scores (all layers)", "stats": stats}
    die(f"unknown sabotage {mode}")


def ingest(eng, prompt, mode):
    """Put the prompt into the engine through its own API.
    extend (default): the serving path for short prompts: the same state reset prefill_or_extend's short path uses
      (_reset_state_keep_trace(0)), then one traced decode step per prompt token.
    prefill: prefill_or_extend(prompt, reset=True); above 126 tokens (or once the trace has gone stale, i.e. after
      the first 64 positions of a previous set) that is Model.prefill, which on 2026-11-06 runs out of DRAM at 256
      tokens with the serving pools (950 bfp8 + 1500 bfp4) resident."""
    if mode == "prefill":
        eng.prefill_or_extend(prompt, reset=True)
        return
    eng._reset_state_keep_trace(0)
    for t in prompt:
        eng.step_decode(t)
    if eng.model.pos != len(prompt) or list(eng.model.ids) != list(prompt):
        die(f"ingest left the engine at pos {eng.model.pos} with {len(eng.model.ids)} ids, want {len(prompt)}")


# ---------------------------------------------------------------------------------------------- scoring
def score(ref, dev):
    """evalmetrics.compare over chunks, pooled exactly (counts summed, kl_mean weighted by tokens)."""
    from evalmetrics import compare
    acc = {"n_tokens": 0, "n_decisive": 0, "agree_decisive": 0, "agree_raw": 0, "kl_sum": 0.0, "kl_max": 0.0}
    for i in range(0, len(dev), CHUNK):
        c = compare(ref[i:i + CHUNK], dev[i:i + CHUNK])
        add(acc, {"n_tokens": c["n_tokens"], "n_decisive": c["n_decisive"],
                  "agree_decisive": round(c["top1_decisive"] * c["n_decisive"]) if c["n_decisive"] else 0,
                  "agree_raw": round(c["top1_agree"] * c["n_tokens"]), "kl_sum": c["kl_mean"] * c["n_tokens"], "kl_max": c["kl_max"]})
    return acc


def add(acc, c):
    for k in ("n_tokens", "n_decisive", "agree_decisive", "agree_raw", "kl_sum"):
        acc[k] += c[k]
    acc["kl_max"] = max(acc["kl_max"], c["kl_max"]) if math.isfinite(c["kl_max"]) else float("nan")


def verdict(acc):
    dec = acc["agree_decisive"] / acc["n_decisive"] if acc["n_decisive"] else 1.0
    kl = acc["kl_sum"] / max(1, acc["n_tokens"])
    ok = math.isfinite(kl) and dec >= LIMITS["top1_decisive_min"] and kl <= LIMITS["kl_mean_max"]
    return {"top1_decisive": round(dec, 5), "flips": acc["n_decisive"] - acc["agree_decisive"], "n_decisive": acc["n_decisive"],
            "kl_mean": round(kl, 5) if math.isfinite(kl) else str(kl), "kl_max": round(acc["kl_max"], 4) if math.isfinite(acc["kl_max"]) else "nan",
            "top1_agree": round(acc["agree_raw"] / max(1, acc["n_tokens"]), 5), "n_tokens": acc["n_tokens"], "pass": bool(ok)}


def timing(ts):
    s = sorted(ts)
    if not s:
        return {}
    med = s[len(s) // 2] if len(s) % 2 else 0.5 * (s[len(s) // 2 - 1] + s[len(s) // 2])
    return {"ms_median": round(med * 1e3, 2), "ms_p90": round(s[max(0, math.ceil(0.9 * len(s)) - 1)] * 1e3, 2),
            "ms_mean": round(sum(s) / len(s) * 1e3, 2), "ms_max": round(s[-1] * 1e3, 2), "tok_s_median": round(1.0 / med, 3)}


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default="landed", help="landed | none | comma list of units to turn on (rest off)")
    ap.add_argument("--sets", default=SETS)
    ap.add_argument("--dev-set", action="append", default=[], help="dev .pt {ids, logits} instead of the golden sets")
    ap.add_argument("--cut", type=int, default=0, help="prefill length for --dev-set (golden sets carry their own)")
    ap.add_argument("--positions", type=int, default=0, help="decode at most N positions per set (0 = all)")
    ap.add_argument("--sabotage", choices=("weights", "slots", "routes"), default=None)
    ap.add_argument("--ingest", choices=("extend", "prefill"), default="extend", help="how the prompt enters (see ingest())")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if args.sabotage and not args.positions:
        args.positions = 64
    uinfo = units.apply(args.units)                         # env first: nothing from the engine is imported yet
    log("units", json.dumps(uinfo["states"]), "env", json.dumps(uinfo["env"]))
    sets = load_sets(args)

    import torch
    from live_model import Live40LEngine
    need = max(len(s["ids"]) for s in sets)
    t0 = time.perf_counter()
    eng = Live40LEngine(max_ctx=max(1024, -(-need // 512) * 512))
    load_s = time.perf_counter() - t0
    m = eng.model
    probe_bad = units.verify(uinfo["states"], m, sys.modules["mesh"])
    log(f"engine up in {load_s:.1f} s; traced={m.traced}; unit probes {'OK' if not probe_bad else probe_bad}")
    bos = int(eng.tok.bos_token_id or 0)

    res = {"gate": "G2G3" if not args.sabotage else "G4", "units": uinfo, "unit_probe_mismatch": probe_bad,
           "limits": LIMITS, "sabotage": None, "engine_load_s": round(load_s, 1), "sets": {}}
    pool_acc = {"n_tokens": 0, "n_decisive": 0, "agree_decisive": 0, "agree_raw": 0, "kl_sum": 0.0, "kl_max": 0.0}
    all_ts, traces, mism_total, bad_inputs = [], {}, 0, []
    try:
        for s in sets:
            ids, cut, n = s["ids"], s["cut"], s["n"]
            if ids[0] != bos:
                bad_inputs.append(f"{s['name']}: ids[0]={ids[0]} is not BOS {bos} (the engine would shift positions)")
                continue
            tp = time.perf_counter()
            ingest(eng, ids[:cut], args.ingest)
            prefill_s = time.perf_counter() - tp
            if args.sabotage and res["sabotage"] is None:
                res["sabotage"] = sabotage(args.sabotage, eng)
                log("SABOTAGE applied:", json.dumps(res["sabotage"]))
            rows, ts, top1, mism = [], [], [], 0
            for i in range(cut, cut + n):
                t = time.perf_counter()
                nxt = eng.step_decode(ids[i])                 # forced token: position i, predicts ids[i+1]
                lg = eng._last_logits
                ts.append(time.perf_counter() - t)
                row = torch.as_tensor(lg)[-1].float().clone()
                a = int(row.argmax())
                top1.append(a)
                mism += int(a != int(nxt))
                rows.append(row)
                tr = m._trace
                if tr is not None:
                    traces[id(tr)] = (tr.n_eager, tr.n_capture, tr.n_replay)
                if (i - cut) % 64 == 63:
                    log(f"{s['name']} {i - cut + 1}/{n} median {timing(ts)['ms_median']} ms")
            acc = score(s["logits"][cut:cut + n], torch.stack(rows))
            del rows
            add(pool_acc, acc)
            all_ts += ts
            mism_total += mism
            v = verdict(acc)
            v.update(timing(ts))
            v.update({"file": s["path"], "sha256": s["sha256"], "verified": s["verified"], "cut": cut, "positions": n,
                      "prefill_s": round(prefill_s, 2), "engine_argmax_mismatch": mism, "top1_ids": top1})
            res["sets"][s["name"]] = v
            log(f"{s['name']}: decisive {v['top1_decisive']:.4f} ({v['flips']} flips of {v['n_decisive']}) KL {v['kl_mean']} "
                f"raw {v['top1_agree']:.3f} | {v['ms_median']} ms median, {v['ms_p90']} p90 | {'PASS' if v['pass'] else 'FAIL'}")
    finally:
        try:
            eng.close()
        except Exception as e:
            log("close failed:", e)
    pooled = verdict(pool_acc)
    pooled.update(timing(all_ts))
    ne, nc, nr = (sum(t[k] for t in traces.values()) for k in range(3))
    res["pooled"] = pooled
    res["trace"] = {"traced": bool(m.traced), "n_eager": ne, "n_capture": nc, "n_replay": nr,
                    "replay_frac": round(nr / max(1, nr + ne), 4)}
    res["engine_argmax_mismatch"] = mism_total
    res["bad_inputs"] = bad_inputs
    reasons = ([] if pooled["pass"] else ["pooled limits"]) + [f"set {k}" for k, v in res["sets"].items() if not v["pass"]]
    reasons += ["engine not traced"] if not m.traced else []
    reasons += [f"unit probes {probe_bad}"] if probe_bad else []
    reasons += [f"{mism_total} engine tokens differ from the argmax of its own logits"] if mism_total else []
    reasons += bad_inputs
    reasons += ["no positions scored"] if not pool_acc["n_tokens"] else []
    res["g2_pass"] = not reasons
    res["g2_fail_reasons"] = reasons
    if args.sabotage:
        res["sabotage_detected"] = not res["g2_pass"]
    try:
        res["commit"] = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    except Exception:
        res["commit"] = None
    log(f"POOLED: decisive {pooled['top1_decisive']:.4f} ({pooled['flips']} flips of {pooled['n_decisive']}) KL {pooled['kl_mean']} | "
        f"{pooled.get('ms_median')} ms median, {pooled.get('ms_p90')} p90 | trace replay {res['trace']['replay_frac']} | "
        f"G2 {'PASS' if res['g2_pass'] else 'FAIL ' + str(reasons)}")
    if args.sabotage:
        log(f"G4 {args.sabotage}: {'DETECTED (good)' if res['sabotage_detected'] else 'NOT DETECTED: THE GATE IS BROKEN'}")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        json.dump(res, open(args.json, "w"), indent=1)
        log("wrote", args.json)
    if bad_inputs:
        return 2
    if args.sabotage:
        return 0 if res["sabotage_detected"] else 1
    return 0 if res["g2_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
