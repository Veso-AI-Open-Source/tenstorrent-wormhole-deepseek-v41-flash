#!/usr/bin/env python3
"""Land a change (host). Runs every gate on the committed tree with the units.json 'state' switches, writes
mk/regress/results/<shortsha>_<utc>.json and applies the speed ratchet against mk/regress/best.json.

  lint (host) -> G0/G1 gate_layers.py -> G2/G3 gate_tokens.py (golden sets) -> G4 gate_tokens.py --sabotage x3
Stops at the first red gate (card time is shared). Pass = all green AND median ms/token <= best * 1.074.
It becomes the new best only when best / median > 1.074. Never commits or tags: it prints the tag command.
Exit: 0 pass, 1 fail, 2 refused (dirty tree, missing golden), 75 infra (a card run was refused by tt_run.sh).
"""
import datetime
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = subprocess.run(["git", "-C", HERE, "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
sys.path.insert(0, HERE)
import units  # noqa: E402

REL = os.path.relpath(HERE, REPO)                       # mk/regress
ENGINE_PATHS = ["dsv41/tt", "dsv41/ref", "dsv41/kernels", "mk/engine", "mk/kernels", "mk/sitecustomize.py", REL]
NOT_ENGINE = [f"{REL}/results", f"{REL}/best.json", f"{REL}/golden"]
SPREAD = 1.074                                          # identical code settles at ~162 or ~174 ms/token
TT_RUN = "mk/harness/tools/tt_run.sh"
SETS = ("code", "prose_en", "prose_zh", "chat")
SABOTAGE = ("weights", "slots", "routes")


def log(*a):
    print("[land]", *a, flush=True)


def git(*a):
    return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True).stdout.strip()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def card(script, args, out_json):
    """One card run through the shared flock queue; the gate writes its own JSON."""
    rc = subprocess.run([os.path.join(REPO, TT_RUN), "--dev", f"{REL}/{script}", *args, "--json", out_json], cwd=REPO).returncode
    try:
        res = json.load(open(os.path.join(REPO, out_json)))
    except Exception:
        res = None
    return rc, res


def main():
    dirty = git("status", "--porcelain", "--untracked-files=all", "--", *ENGINE_PATHS, *[f":(exclude){p}" for p in NOT_ENGINE])
    if dirty:
        log("REFUSED: engine dirs are not clean (commit or stash first; results must name the code that made them):")
        print(dirty)
        return 2
    sha, short = git("rev-parse", "HEAD"), git("rev-parse", "--short", "HEAD")
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = f"{short}_{utc}"
    tmp = f"{REL}/results/tmp/{tag}"
    os.makedirs(os.path.join(REPO, tmp), exist_ok=True)

    reg = units.load()
    states = units.resolve("landed", reg)
    env = units.env_for(states, reg)
    man_path = os.path.join(HERE, "golden", "MANIFEST.json")
    if not os.path.exists(man_path):
        log(f"REFUSED: {man_path} missing")
        return 2
    man = json.load(open(man_path))
    golden = {}
    for s in SETS:
        p = os.path.join(HERE, "golden", f"heldout_{s}.pt")
        want = (man.get(s) or {}).get("sha256") if isinstance(man.get(s), dict) else man.get(s)
        got = sha256(p) if os.path.exists(p) else None
        golden[s] = {"file": os.path.relpath(p, REPO), "sha256": got, "manifest_sha256": want, "ok": bool(got) and got == want}
    if not all(g["ok"] for g in golden.values()):
        log("REFUSED: golden sets missing or not matching MANIFEST", json.dumps(golden))
        return 2

    res = {"commit": sha, "short": short, "utc": utc, "units_json": reg, "units_sha256": sha256(units.PATH),
           "unit_states": states, "unit_env": env, "golden": golden, "manifest_sha256": sha256(man_path), "gates": {}}
    gates, green, infra = res["gates"], True, False

    rc = subprocess.run([sys.executable, os.path.join(HERE, "lint.py")], cwd=REPO).returncode
    gates["lint"] = {"rc": rc, "pass": rc == 0}
    green = rc == 0

    if green:
        sets = [a for k, v in sorted(env.items()) for a in ("--set", f"{k}={v}")]
        rc, out = card("gate_layers.py", sets, f"{tmp}/g01.json")
        gates["G0G1"] = {"rc": rc, "pass": rc == 0, "result": out}
        green, infra = rc == 0, rc == 75

    if green:
        rc, out = card("gate_tokens.py", ["--units", "landed"], f"{tmp}/g23.json")
        gates["G2G3"] = {"rc": rc, "pass": rc == 0 and bool(out and out.get("g2_pass")), "result": out}
        green, infra = gates["G2G3"]["pass"], rc == 75

    for mode in SABOTAGE if green else ():
        rc, out = card("gate_tokens.py", ["--units", "landed", "--sabotage", mode], f"{tmp}/g4_{mode}.json")
        ok = rc == 0 and bool(out and out.get("sabotage_detected"))
        gates[f"G4_{mode}"] = {"rc": rc, "pass": ok, "result": out}
        green, infra = green and ok, infra or rc == 75
        if not ok:
            break

    best_path = os.path.join(HERE, "best.json")
    best = json.load(open(best_path)) if os.path.exists(best_path) else None
    med = (gates.get("G2G3", {}).get("result") or {}).get("pooled", {}).get("ms_median")
    rat = {"ms_median": med, "best": best, "spread": SPREAD}
    if green and med:
        ratio = med / best["ms_median"] if best else None
        rat.update(ratio=round(ratio, 4) if ratio else None, speed_ok=ratio is None or ratio <= SPREAD,
                   new_best=ratio is None or ratio < 1 / SPREAD)
    else:
        rat.update(speed_ok=False, new_best=False)
    res["ratchet"] = rat
    res["pass"] = bool(green and rat["speed_ok"])
    out_path = os.path.join(HERE, "results", f"{tag}.json")
    json.dump(res, open(out_path, "w"), indent=1)
    log("wrote", os.path.relpath(out_path, REPO))
    for k, g in gates.items():
        log(f"{k:10s} {'GREEN' if g['pass'] else 'RED'} (rc {g['rc']})")
    if infra:
        log("INFRA: a card run was refused for an environment reason; not an attempt")
        return 75
    if not res["pass"]:
        why = "a gate is red" if not green else f"{med} ms/token is more than {SPREAD:.3f}x best {best['ms_median']}"
        log(f"FAIL: {why}")
        return 1
    log(f"PASS: {med} ms/token" + (f" vs best {best['ms_median']} (x{rat['ratio']})" if best else " (first landing)"))
    if rat["new_best"]:
        json.dump({"commit": sha, "short": short, "utc": utc, "ms_median": med, "result": os.path.relpath(out_path, REPO),
                   "unit_states": states}, open(best_path, "w"), indent=1)
        log(f"NEW BEST written to {os.path.relpath(best_path, REPO)}")
    log("tag command (not run):")
    print(f"  git tag -a regress/{short} {sha} -m 'regress pass {med} ms/token{' NEW BEST' if rat['new_best'] else ''} ({tag})'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
