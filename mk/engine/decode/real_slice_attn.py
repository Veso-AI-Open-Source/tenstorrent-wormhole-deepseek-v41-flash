#!/usr/bin/env python3
"""Real-data slice 3a (route B): the k11 attention kernel on recorded real queries, keys, and sink logits.

The 8 head groups run in turn on one chip. The output goes to mk/tmp/real/ for slice 3b, which projects it through the
real wo_a and wo_b streams and compares with the recorded attn_out.

Gate: (row, head) rel vs the recorded sa_out p99 <= 0.5%, max <= 1.5% (DESIGN S7), no deadman.
These recordings are short-context, so timing here is NOT the long-context number.

Run: mk/harness/tools/tt_run.sh --dev mk/engine/decode/real_slice_attn.py --cases 0:dec0,3:dec0,20:dec0,39:dec0
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
for p in (os.path.join(MK, "kernels", "attn"), os.path.join(MK, "engine"), os.path.join(MK, "probes")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

import attn_host as AH  # noqa: E402

FX = os.path.join(MK, "fixtures", "f1_short")
OUT = os.path.join(MK, "tmp", "real")
AICLK_MHZ = 985.37


def log(*a):
    print("[real_attn]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="0:dec0,3:dec0,20:dec0,39:dec0")
    ap.add_argument("--out", default=os.path.join(MK, "harness", "metrics", "real_slice_attn.json"))
    ns, _ = ap.parse_known_args()
    os.makedirs(OUT, exist_ok=True)
    import ttnn
    from mesh_common import open_mesh, close_mesh
    mesh, t_open = open_mesh((1, 1), "FABRIC_1D_RING", worker_l1_size=1300128, l1_small_size=0)
    log(f"1x1 mesh open in {t_open:.1f} s")
    rows = []
    try:
        rig = AH.AttnRig(ttnn, mesh, flavour="cards")
        C = AH.C
        for c in ns.cases.split(","):
            layer, step = c.split(":")
            layer = int(layer)
            z = np.load(os.path.join(FX, f"{step}_L{layer}.npz"))
            p0 = int(z["start_pos"])
            sink = z["sa_sink"].astype(np.float32)
            kv_all = AH._bf(z["sa_kv"][0])
            q = AH._bf(z["sa_q"][0, 0])
            idx = z["sa_idxs"][0, 0].astype(np.int64).ravel()
            win = kv_all[:128].copy()
            comp = np.zeros((512, 512), np.float32)
            ci = idx[128:]
            n_sel = len(ci)
            if n_sel:
                comp[:n_sel] = kv_all[ci]
            cos, sin, _ = AH.rope_cos_sin(layer, p0)
            base = dict(win=win, comp=comp, cos=cos, sin=sin, p=p0, floor=0, n_sel=n_sel, layer=layer, d=512, dt=16, nh=8)
            res = rig.run_row_groups(base, q, sink)
            # Stamps of the last group: first start to last end across the 20 cores, on the chip's own clock
            stamps = np.stack([np.frombuffer(rig.rd(k, C["OFF_SYNC"] + 4 * C["W_STAMP"], 16), np.uint32) for k in range(AH.N)])
            rel = (stamps - stamps[0, 0]).astype(np.int32)
            span_us = int(rel[:, [1, 3]].max() - rel[:, [0, 2]].min()) / AICLK_MHZ
            ref = z["sa_out"][0, 0].astype(np.float64)
            pre = res["pre_rope"].astype(np.float64)
            head_rel = np.linalg.norm(pre - ref, axis=-1) / np.maximum(np.linalg.norm(ref, axis=-1), 1e-30)
            np.save(os.path.join(OUT, f"post_rope_L{layer}_{step}.npy"), res["post_rope"])
            row = dict(layer=layer, step=step, p=p0, n_sel=n_sel, dm_ok=int(res["dm_ok"]),
                       head_rel_p99=float(np.percentile(head_rel, 99)), head_rel_max=float(head_rel.max()),
                       group_span_us=span_us, wall_8_groups_s=res["t_dev_s"])
            rows.append(row)
            log(json.dumps(row))
    finally:
        close_mesh(mesh, fabric=True)
    ok = int(bool(rows) and all(r["dm_ok"] and r["head_rel_p99"] <= 5e-3 and r["head_rel_max"] <= 1.5e-2 for r in rows))
    json.dump(dict(ok=ok, source="recorded q, kv, sink; k11 kernel; short context; 8 groups in turn on 1 chip", rows=rows),
              open(ns.out, "w"), indent=1)
    log(f"RESULT ok={ok} rows={len(rows)} wrote {ns.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
