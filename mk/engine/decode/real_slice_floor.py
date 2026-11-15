#!/usr/bin/env python3
"""Launch overhead floor for the real slices: the smallest k03 launch on the real store, repeated.

Timing only. A one-column read of a two-column stream gives meaningless values, so results are not compared. The span of
this launch estimates how much of each slice's span is program start and reducer overhead rather than matvec work.
"""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import real_slice_dense as D  # noqa: E402

K, RF, RR = D.K, D.RF, D.RR


def main():
    schema = json.load(open(os.path.join(RR.RES, "schema.json")))
    ckpt_dir = schema["ckpt_dir"]
    if not os.path.exists(ckpt_dir) and ckpt_dir.startswith(os.path.expanduser("~") + "/"):
        ckpt_dir = "/host_home/" + ckpt_dir[len(os.path.expanduser("~")) + 1 :]
    geom = RF.ResidentGeom(ckpt_dir)
    import ttnn
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, ttnn.FabricReliabilityMode.RELAXED_INIT)
    mdev = K.MeshDev()
    try:
        store = RR.Store(mdev, geom)
        lay = D.Lay(store, geom, 0)
        z = np.load(os.path.join(RR.FX, "dec0_L0.npz"))
        x = K.bf16_rne(z["attn_in"].reshape(-1).astype(np.float32))
        acts = [x] * K.N_CHIPS
        out = {}
        for label, spec in (("160_tiles_1_reducer", [("attn.wkv", 0, 1)]), ("320_tiles_1_reducer", [("attn.wkv", 0, 2)]),
                            ("800_tiles_1_reducer", [("attn.wq_a", 0, 5)])):
            spans = [D.run_mats(mdev, lay, spec, acts)[1] for _ in range(7)]
            out[label] = dict(median_us=statistics.median(spans), min_us=min(spans), max_us=max(spans))
            print("[real_floor]", label, json.dumps(out[label]), flush=True)
        json.dump(out, open(os.path.join(RR.MK, "harness", "metrics", "real_slice_floor.json"), "w"), indent=1)
        ttnn.deallocate(store.t)
    finally:
        mdev.close()


if __name__ == "__main__":
    sys.exit(main())
