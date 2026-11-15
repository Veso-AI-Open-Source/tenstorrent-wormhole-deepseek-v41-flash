#!/usr/bin/env python3
"""Host-side costs of the per-layer decode handoff, on the mesh alone (no model): ctrl upload variants, score readback
variants, trace enqueue. Run: mk/harness/tools/tt_run.sh --dev mk/engine/decode/bench_host.py"""
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(MK, "engine"))


def log(*a):
    print("[bench_host]", *a, flush=True)


def tm(fn, n=200):
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e6, 1)


def main():
    from live_model import _ensure_paths
    _ensure_paths()
    import torch
    import ttnn
    from mesh import open_mesh, close_mesh, to_dev
    dev = open_mesh(trace_region_mb=8)
    rep = ttnn.ReplicateTensorToMesh(dev)
    try:
        ctrl = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 128]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        t = torch.zeros(1, 1, 1, 128, dtype=torch.bfloat16)

        def cur():
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), ctrl)
        log("ctrl: from_torch(rep)+copy", tm(cur), "us")
        ht = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        log("ctrl: from_torch(rep) only", tm(lambda: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)), "us")
        log("ctrl: copy prebuilt", tm(lambda: ttnn.copy_host_to_device_tensor(ht, ctrl)), "us")
        ttnn.synchronize_device(dev)
        log("ctrl: copy prebuilt + sync", tm(lambda: (ttnn.copy_host_to_device_tensor(ht, ctrl), ttnn.synchronize_device(dev))), "us")
        log("sync alone", tm(lambda: ttnn.synchronize_device(dev)), "us")
        # does a host tensor borrow the torch memory?
        t2 = torch.zeros(1, 1, 1, 128, dtype=torch.bfloat16)
        hb = ttnn.from_torch(t2, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        t2[0, 0, 0, 5] = 7.0
        ttnn.copy_host_to_device_tensor(hb, ctrl)
        back = ttnn.to_torch(ttnn.get_device_tensors(ttnn.from_device(ctrl))[3])
        log("borrow (replicated):", float(back[0, 0, 0, 5]) == 7.0)
        t3 = torch.zeros(1, 1, 1, 128, dtype=torch.bfloat16)
        try:
            hs = ttnn.from_torch(t3, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            t3[0, 0, 0, 6] = 9.0
            ttnn.copy_host_to_device_tensor(hs, ctrl)
            dts = ttnn.get_device_tensors(ttnn.from_device(ctrl))
            log("single host tensor -> mesh copy ok; borrow:", float(ttnn.to_torch(dts[0])[0, 0, 0, 6]) == 9.0,
                "chip7 sees it:", float(ttnn.to_torch(dts[7])[0, 0, 0, 6]) == 9.0)
            log("ctrl: copy single prebuilt", tm(lambda: ttnn.copy_host_to_device_tensor(hs, ctrl)), "us")
        except Exception as e:
            log("single host tensor -> mesh copy failed:", str(e)[:200])
        log("host tensor attrs:", [a for a in dir(ht) if not a.startswith("_")][:80])
        # score readback
        sc = to_dev(dev, torch.randn(1, 1, 1, 384), dtype=ttnn.float32)
        log("scores: from_device", tm(lambda: ttnn.from_device(sc)), "us")
        h = ttnn.from_device(sc)
        log("scores: get_device_tensors[0]+to_torch", tm(lambda: ttnn.to_torch(ttnn.get_device_tensors(h)[0])), "us")
        log("scores: full current pick read", tm(lambda: ttnn.to_torch(ttnn.get_device_tensors(ttnn.from_device(sc))[0])), "us")
        scr = ttnn.to_layout(sc, ttnn.ROW_MAJOR_LAYOUT)
        log("scores RM: from_device+to_torch chip0", tm(lambda: ttnn.to_torch(ttnn.get_device_tensors(ttnn.from_device(scr))[0])), "us")
        hr = ttnn.from_device(scr)
        log("scores RM: to_torch chip0 only", tm(lambda: ttnn.to_torch(ttnn.get_device_tensors(hr)[0])), "us")
        import numpy as np
        raw = np.random.randn(384).astype(np.float32)
        bias = np.random.randn(384).astype(np.float32) * 0.01
        traw = torch.from_numpy(raw).view(1, -1)
        tb = torch.from_numpy(bias)

        def pick_torch():
            s = torch.nn.functional.softplus(traw).sqrt()
            idx = (s + tb).topk(6, dim=-1).indices
            w = s.gather(1, idx)
            return idx, w / (w.sum(-1, keepdim=True) + 1e-20) * 1.5

        def pick_np():
            s = np.sqrt(np.logaddexp(np.float32(0), raw)).astype(np.float32)
            k = s + bias
            idx = np.argpartition(-k, 6)[:6]
            idx = idx[np.argsort(-k[idx], kind="stable")]
            w = s[idx]
            return idx, w / (w.sum() + np.float32(1e-20)) * np.float32(1.5)
        log("pick torch", tm(pick_torch, 1000), "us; pick numpy", tm(pick_np, 1000), "us")
        # trace enqueue cost
        a = to_dev(dev, torch.zeros(1, 1, 32, 32))
        b = to_dev(dev, torch.zeros(1, 1, 32, 32))
        ttnn.copy(a, b)
        ttnn.synchronize_device(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        try:
            ttnn.copy(a, b)
        finally:
            ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.synchronize_device(dev)
        log("execute_trace enqueue (1 op)", tm(lambda: ttnn.execute_trace(dev, tid, cq_id=0, blocking=False), 200), "us")
        ttnn.synchronize_device(dev)
        log("execute_trace + sync (1 op)", tm(lambda: (ttnn.execute_trace(dev, tid, cq_id=0, blocking=False), ttnn.synchronize_device(dev)), 100), "us")
    finally:
        close_mesh(dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
