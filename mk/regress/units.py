"""Engine switch registry (units.json). The gate, not the engine, decides which pieces are on.

    import units; info = units.apply("landed")      # before ANY engine import; returns {"states", "env"}
    spec: "landed" (units.json 'state'), "none" (every unit off), or "a,b,c" (exactly these on, the rest off)
    CLI:  python3 units.py [SPEC]   prints the KEY=VALUE lines that SPEC sets
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "units.json")
ENGINE_MODULES = ("model", "live_model", "mesh", "mx_moe", "score_tap", "sinkhorn_op")


def load(path=PATH):
    with open(path) as f:
        return json.load(f)


def resolve(spec="landed", reg=None):
    reg = reg or load()
    units = reg["units"]
    if spec == "landed":
        states = {n: u["state"] == "on" for n, u in units.items()}
    elif spec in ("none", "off", ""):
        states = {n: False for n in units}
    else:
        want = [s.strip() for s in spec.split(",") if s.strip()]
        bad = [w for w in want if w not in units]
        if bad:
            raise ValueError(f"unknown unit(s) {bad}; known: {sorted(units)}")
        states = {n: n in want for n in units}
    for n, on in states.items():
        for r in units[n].get("requires", []) if on else []:
            if not states.get(r):
                raise ValueError(f"unit '{n}' requires '{r}' on")
    return states


def env_for(states, reg=None):
    reg = reg or load()
    env = dict(reg.get("fixed_env", {}))
    for n, on in states.items():
        u = reg["units"][n]
        for var, (off_v, on_v) in u["env"].items():
            env[var] = on_v if on else off_v
        if on:
            env.update(u.get("params", {}))
    return env


def apply(spec="landed", path=PATH):
    loaded = [m for m in ENGINE_MODULES if m in sys.modules]
    if loaded:
        raise RuntimeError(f"units.apply() after engine import ({loaded}): switches would not take effect")
    reg = load(path)
    states = resolve(spec, reg)
    env = env_for(states, reg)
    for n, on in states.items():                      # params of an OFF unit must not leak in from the shell
        if not on:
            for var in reg["units"][n].get("params", {}):
                os.environ.pop(var, None)
    os.environ.update(env)
    return {"spec": spec, "states": states, "env": env}


def verify(states, model, mesh_mod, reg=None):
    """Probe the built engine: each unit's object must exist exactly when the unit is on. Returns mismatch strings."""
    reg = reg or load()
    roots, bad = {"model": model, "mesh": mesh_mod}, []
    for n, on in states.items():
        probe = reg["units"][n].get("probe")
        if not probe:
            continue
        obj = roots[probe.split(".")[0]]
        for a in probe.split(".")[1:]:
            obj = getattr(obj, a, None)
        if (obj is not None) != on:
            bad.append(f"{n}: want {'on' if on else 'off'}, {probe} is {'set' if obj is not None else 'None'}")
    return bad


if __name__ == "__main__":
    for k, v in sorted(env_for(resolve(sys.argv[1] if len(sys.argv) > 1 else "landed")).items()):
        print(f"{k}={v}")
