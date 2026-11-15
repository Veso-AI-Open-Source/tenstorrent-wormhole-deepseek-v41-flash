#!/usr/bin/env python3
"""sim_session: ONE ttsim mesh open (wh8 + fabric = 622-994 s, CONSTANTS ttsim_wh8_fabric_open_s) reused for many test
bodies (q05s retro; REGISTRY row 'planned, k06'; built by k06_ccl_sim).

  serve (inside a sim container):
      MK_SIM_DIR=/host_home/tt-stack/ttsim/wh8 nohup mk/harness/tools/sim_run.sh mk/harness/tools/sim_session.py \
          serve --dir mk/tmp/sess/NAME [--shape 1x8] [--fabric FABRIC_1D_RING|none] [--idle-min 120] > LOG 2>&1 &
  submit (host python, no ttnn):   python3 mk/harness/tools/sim_session.py submit --dir mk/tmp/sess/NAME JOB.py [--wait S]
  status / stop:                   python3 mk/harness/tools/sim_session.py status|stop --dir mk/tmp/sess/NAME

A JOB file defines `run(ctx) -> dict` and runs IN the session process with the open mesh. ctx: mesh, ttnn, dir, info
(device ids, fabric nodes, open time), log(msg). Its return value lands in <dir>/done/<job>.json and its stdout/stderr in
<dir>/done/<job>.log; an exception is recorded there and the session keeps serving. Before each job every module
loaded from the mk/ tree is purged from sys.modules, so edited host code is re-imported. KERNEL edits need a define that
changes with the source (tt-metal builds each kernel hash ONCE per process: JitBuildCache), e.g. the sha of the sources,
and generic_op caches programs by descriptor hash (defines included): clear it with mesh.clear_program_cache() if needed.

Rules it inherits: fabric opens only with the T084 env (DPRINT on one idle core + router sync timeout; set here before
`import ttnn` unless --no-t084); ttsim clocks only on host reads (T050): jobs must poll the device, never sleep on it;
a job that hangs the device hangs the session (kill the container: docker ps --filter name=mk41sim).
Paths: --dir is relative to the repo root (container cwd matches the repo mount).
"""
import argparse
import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
import time
import traceback

T084_ENV = {"TT_METAL_DPRINT_CORES": "(1,1)", "TT_METAL_DPRINT_CHIPS": "0", "TT_METAL_DPRINT_RISCVS": "BR",
            "TT_METAL_DPRINT_FILE": "/tmp/sim_session_dprint.txt", "TT_METAL_FABRIC_ROUTER_SYNC_TIMEOUT_MS": "900000"}


def _paths(d):
    return {k: os.path.join(d, k) for k in ("queue", "running", "done")}


def _wj(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


class _Tee(io.TextIOBase):
    def __init__(self, *s):
        self.s = s

    def write(self, x):
        for s in self.s:
            s.write(x)
            s.flush()
        return len(x)

    def flush(self):
        for s in self.s:
            s.flush()


def serve(a):
    d = os.path.abspath(a.dir)
    P = _paths(d)
    for p in P.values():
        os.makedirs(p, exist_ok=True)
    for f in ("stop", "ready.json", "closed.json"):
        if os.path.exists(os.path.join(d, f)):
            os.remove(os.path.join(d, f))
    fabric = a.fabric if a.fabric != "none" else None
    if fabric and os.environ.get("MK_SIM") == "1" and not a.no_t084:
        for k, v in T084_ENV.items():
            os.environ.setdefault(k, v)
    import ttnn
    shape = tuple(int(x) for x in a.shape.split("x"))
    t0 = time.time()
    print(f"[sim_session] opening {shape} fabric={fabric} ...", flush=True)
    if fabric:
        ttnn.set_fabric_config(getattr(ttnn.FabricConfig, fabric))
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*shape))
    info = {"pid": os.getpid(), "t_open_s": round(time.time() - t0, 1), "shape": list(shape), "fabric": fabric,
            "device_ids": [int(i) for i in mesh.get_device_ids()], "t_ready": time.time()}
    try:
        info["fabric_nodes"] = [str(mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, c))) for c in range(shape[1])] \
            if fabric else []
    except Exception as e:
        info["fabric_nodes"] = f"ERR {e}"[:200]
    _wj(os.path.join(d, "ready.json"), info)
    print(f"[sim_session] ready in {info['t_open_s']} s: {info}", flush=True)
    ctx = {"mesh": mesh, "ttnn": ttnn, "dir": d, "info": info}
    last_job, last_hb = time.time(), 0.0
    njobs = 0
    try:
        while not os.path.exists(os.path.join(d, "stop")):
            jobs = sorted(f for f in os.listdir(P["queue"]) if f.endswith(".py"))
            now = time.time()
            if not jobs:
                if now - last_hb > 10:
                    _wj(os.path.join(d, "heartbeat.json"), {"t": now, "jobs": njobs, "idle_s": round(now - last_job)})
                    last_hb = now
                if now - last_job > a.idle_min * 60:
                    print("[sim_session] idle timeout", flush=True)
                    break
                time.sleep(1.0)
                continue
            name = jobs[0]
            src = os.path.join(P["running"], name)
            shutil.move(os.path.join(P["queue"], name), src)
            stem = name[:-3]
            for m in [k for k, v in list(sys.modules.items())
                      if getattr(v, "__file__", None) and "/overhang/mk/" in str(v.__file__)
                      and "sim_session" not in str(v.__file__)]:
                del sys.modules[m]
            rec = {"job": name, "t_start": time.time(), "status": "running"}
            _wj(os.path.join(P["done"], stem + ".json"), rec)
            logf = open(os.path.join(P["done"], stem + ".log"), "w")
            ctx["log"] = lambda msg, _f=logf: (_f.write(str(msg) + "\n"), _f.flush())
            print(f"[sim_session] job {name} start", flush=True)
            try:
                with contextlib.redirect_stdout(_Tee(sys.__stdout__, logf)), \
                        contextlib.redirect_stderr(_Tee(sys.__stderr__, logf)):
                    spec = importlib.util.spec_from_file_location(f"sim_job_{stem}", src)
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    result = mod.run(ctx)
                rec.update(status="ok", result=result)
            except KeyboardInterrupt:
                rec.update(status="interrupted")
                raise
            except BaseException as e:   # noqa: BLE001 -- a job failure must not end the session
                rec.update(status="error", error=f"{type(e).__name__}: {e}"[:2000], tb=traceback.format_exc()[-6000:])
            finally:
                rec["elapsed_s"] = round(time.time() - rec["t_start"], 2)
                _wj(os.path.join(P["done"], stem + ".json"), rec)
                logf.close()
                os.remove(src)
                njobs += 1
                last_job = time.time()
                print(f"[sim_session] job {name} {rec['status']} in {rec['elapsed_s']} s", flush=True)
    finally:
        t1 = time.time()
        try:
            ttnn.close_mesh_device(mesh)
            if fabric:
                ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        finally:
            _wj(os.path.join(d, "closed.json"), {"t": time.time(), "close_s": round(time.time() - t1, 2), "jobs": njobs})
            print("[sim_session] closed", flush=True)


def submit(a):
    d = os.path.abspath(a.dir)
    P = _paths(d)
    if not os.path.exists(os.path.join(d, "ready.json")):
        print(f"session {d} not ready (no ready.json)", file=sys.stderr)
    os.makedirs(P["queue"], exist_ok=True)
    stem = time.strftime("%H%M%S") + "_" + os.path.basename(a.job)[:-3]
    shutil.copy(a.job, os.path.join(P["queue"], stem + ".py.part"))
    os.replace(os.path.join(P["queue"], stem + ".py.part"), os.path.join(P["queue"], stem + ".py"))
    print(f"submitted {stem}", flush=True)
    if not a.wait:
        return 0
    t0 = time.time()
    out = os.path.join(P["done"], stem + ".json")
    while time.time() - t0 < a.wait:
        if os.path.exists(out):
            try:
                r = json.load(open(out))
            except Exception:
                r = {}
            if r.get("status") not in (None, "running"):
                print(json.dumps(r, default=str)[:20000])
                return 0 if r.get("status") == "ok" else 1
        if os.path.exists(os.path.join(d, "closed.json")):
            print("session closed", file=sys.stderr)
            return 2
        time.sleep(2.0)
    print(f"still running after {a.wait} s: {stem}", file=sys.stderr)
    return 3


def status(a):
    d = os.path.abspath(a.dir)
    out = {}
    for f in ("ready.json", "heartbeat.json", "closed.json"):
        p = os.path.join(d, f)
        if os.path.exists(p):
            try:
                out[f] = json.load(open(p))
            except Exception as e:
                out[f] = f"unreadable {e}"
    P = _paths(d)
    out["queue"] = sorted(os.listdir(P["queue"])) if os.path.isdir(P["queue"]) else []
    out["running"] = sorted(os.listdir(P["running"])) if os.path.isdir(P["running"]) else []
    print(json.dumps(out, indent=1, default=str))
    return 0


def stop(a):
    open(os.path.join(os.path.abspath(a.dir), "stop"), "w").write(str(time.time()))
    print("stop requested")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--dir", required=True)
    s.add_argument("--shape", default="1x8")
    s.add_argument("--fabric", default="FABRIC_1D_RING")
    s.add_argument("--idle-min", type=float, default=120.0)
    s.add_argument("--no-t084", action="store_true")
    j = sub.add_parser("submit")
    j.add_argument("--dir", required=True)
    j.add_argument("job")
    j.add_argument("--wait", type=float, default=0.0)
    for nm in ("status", "stop"):
        x = sub.add_parser(nm)
        x.add_argument("--dir", required=True)
    a = ap.parse_args()
    return {"serve": serve, "submit": submit, "status": status, "stop": stop}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
