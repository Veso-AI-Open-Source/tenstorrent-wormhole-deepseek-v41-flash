#!/usr/bin/env python3
"""Real-data slice 2 (route B): the decode expert phase of a real layer, on real MX weights and real activations.

The silicon-gated k05 fused kernel (mx_expert.cpp, 54 cores) runs the 6 experts the reference picked, on the real ffn_in,
with the real routing weights. Each TP slice runs in turn on one chip. The host sums the 8 slice partials in place of the
AR2 collective, adds the recording's shared_out, and compares with the recording's ffn_out.

Not covered yet: the shared expert on the W streams, the collective on the fabric, and paging. All 6 experts are already
in DRAM, so this is the all-hits case. The resident prefetch the kernel runs alongside uses stand-in bytes as load only.

Gates: y rel vs ffn_out <= 5e-3 (DESIGN S10), every core DONE, no deadman, no stage errors.

Run: mk/harness/tools/tt_run.sh --dev mk/engine/decode/real_slice_experts.py --cases 0:dec0,0:dec1,20:dec0,39:dec0
"""
import argparse
import json
import os
import sys
import time

if "--tier" not in sys.argv:
    sys.argv += ["--tier", "S"]
HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
for p in (os.path.join(MK, "kernels", "mx"), os.path.join(MK, "weights"), os.path.join(MK, "engine"), os.path.join(MK, "probes")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

import run_mx as K5  # noqa: E402

FX = os.path.join(MK, "fixtures", "f1_short")
N_ITERS = 9
AICLK_MHZ = 1000.0
LIMIT = 10.0
DONE = 0x600DF00D


def log(*a):
    print("[real_experts]", *a, flush=True)


def host_y(ec, x64):
    """fp64 reference for one slice: silu(min(g, 10)) * clamp(u, -10, 10) * w, then w2, summed over the 6 experts."""
    y = np.zeros(5120, np.float64)
    for e in range(6):
        g = np.minimum(x64 @ ec["w1_all"][e].T.astype(np.float64), LIMIT)
        u = np.clip(x64 @ ec["w3_all"][e].T.astype(np.float64), -LIMIT, LIMIT)
        h = (g / (1.0 + np.exp(-g))) * u * float(ec["w_routes"][e])
        y += h @ ec["w2_all"][e].T.astype(np.float64)
    return y


def run_case(ttnn, torch, mesh, layer, step):
    z = np.load(os.path.join(FX, f"{step}_L{layer}.npz"))
    x = z["ffn_in"].reshape(-1).astype(np.float32)
    idx, w = z["gate_idx"].reshape(-1), z["gate_w"].reshape(-1)
    order = np.argsort(idx, kind="stable")
    exps = [int(idx[i]) for i in order]
    wk = w[order].astype(np.float32)
    y_dev, y_host, us, bad = np.zeros(5120, np.float64), np.zeros(5120, np.float64), [], []
    t0 = time.time()
    for shard in range(8):
        ec = K5.build_expert_case(f"real_L{layer}_{step}_s{shard}", layer, 0, exps, has_shared=False, n_iters=N_ITERS, shard=shard)
        ec["x_in"] = x
        ec["w_routes"] = K5.bf16v(wk)
        ec["w_bits"] = K5.f32_to_u32(ec["w_routes"])
        sw = ec["sched_per_worker"]
        sw[:, 2] = ec["w_bits"][sw[:, 0].astype(int)]
        raw = K5.run_expert_case_cards(ttnn, torch, mesh, ec)
        sync = raw["sync"]
        done = bool(np.all(sync[:, 10:15] == DONE))
        diag = bool(np.any((sync[:, 20] >> 16) == 0xDEAD))
        stage = int(sync[:, 17].sum())
        if not done or diag or stage:
            bad.append(dict(shard=shard, done=done, diag=diag, stage=stage))
        y_dev += K5.u32_to_f32(raw["y_raw"][:160].reshape(5120)).astype(np.float64)
        y_host += host_y(ec, x.astype(np.float64))
        cyc = np.maximum(sync[:, 30].astype(np.float64), sync[:, 31].astype(np.float64)) / max(1, N_ITERS - 1)
        us.append(float(cyc.max()) / AICLK_MHZ)
    ref = z["ffn_out"].reshape(-1).astype(np.float64)
    sh = z["shared_out"].reshape(-1).astype(np.float64)
    nref = max(np.linalg.norm(ref), 1e-30)
    row_err = float(np.linalg.norm(y_dev + sh - ref) / nref)
    host_err = float(np.linalg.norm(y_host + sh - ref) / nref)
    dev_vs_host = float(np.linalg.norm(y_dev - y_host) / max(np.linalg.norm(y_host), 1e-30))
    return dict(layer=layer, step=step, experts=exps, rel_vs_ffn_out=row_err, host_rel_vs_ffn_out=host_err,
                dev_rel_vs_host=dev_vs_host, us_per_iter_max=max(us), us_per_iter_min=min(us), bad=bad,
                wall_s=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="0:dec0,0:dec1,20:dec0,39:dec0")
    ap.add_argument("--out", default=os.path.join(MK, "harness", "metrics", "real_slice_experts.json"))
    ns, _ = ap.parse_known_args()
    assert not K5.SIM, "this slice runs on the cards"
    import torch
    import ttnn
    from mesh_common import open_mesh, close_mesh
    # This board only opens with the ring fabric set, even for 1x1. L1 size is the one the on-card sublayer suite uses.
    mesh, t_open = open_mesh((1, 1), "FABRIC_1D_RING", worker_l1_size=1300128, l1_small_size=0)
    log(f"1x1 mesh open in {t_open:.1f} s")
    rows = []
    try:
        for c in ns.cases.split(","):
            layer, step = c.split(":")
            r = run_case(ttnn, torch, mesh, int(layer), step)
            rows.append(r)
            log(json.dumps(r))
    finally:
        close_mesh(mesh, fabric=True)
    ok = int(bool(rows) and all(r["rel_vs_ffn_out"] <= 5e-3 and not r["bad"] for r in rows))
    json.dump(dict(ok=ok, source="real MX store, F1 ffn_in and picks, k05 kernel, slices run in turn on 1 chip, all hits",
                   rows=rows), open(ns.out, "w"), indent=1)
    log(f"RESULT ok={ok} rows={len(rows)} rel_max={max(r['rel_vs_ffn_out'] for r in rows):.2e} "
        f"us_per_iter_max={max(r['us_per_iter_max'] for r in rows):.1f} wrote {ns.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
