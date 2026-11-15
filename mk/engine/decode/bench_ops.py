#!/usr/bin/env python3
"""Cost of one op inside a replayed trace, on the 8-chip mesh. Each op gets its own trace, replayed many times with a
device sync around each replay. An empty sync pair is subtracted. Real weight shapes, random bf16 values, timing only.
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(MK)
sys.path.insert(0, os.path.join(ROOT, "dsv41", "tt"))
sys.path.insert(0, os.path.join(MK, "probes"))
import torch  # noqa: E402
import ttnn  # noqa: E402
from mesh import open_mesh, close_mesh, CK, mm  # noqa: E402
import mv_op  # noqa: E402

N = 200


def main():
    dev = open_mesh(trace_region_mb=64)
    rep = ttnn.ReplicateTensorToMesh(dev)
    z = lambda *s, dt=ttnn.bfloat16: ttnn.from_torch(torch.randn(*s), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=rep)
    syncs = []
    for _ in range(100):
        t = time.perf_counter(); ttnn.synchronize_device(dev); ttnn.synchronize_device(dev); syncs.append(time.perf_counter() - t)
    empty = statistics.median(syncs)
    print(f"[ops] empty sync pair {empty * 1e6:.0f} us", flush=True)
    mv = mv_op.MvOp(dev)
    z_small, z_small2 = z(1, 1, 1, 32), z(1, 1, 1, 32)
    res = {}

    def measure(label, fn):
        fn()   # one eager run: compile and create lazily allocated state
        ttnn.synchronize_device(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        fn()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ts = []
        for _ in range(4):
            ttnn.synchronize_device(dev)
            t = time.perf_counter()
            for _ in range(N):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            ts.append((time.perf_counter() - t) / N)
        med = statistics.median(ts) * 1e6
        res[label] = round(med, 1)
        print(f"[ops] {label:42s} {med:8.1f} us  (spread {min(ts) * 1e6:.1f} to {max(ts) * 1e6:.1f})", flush=True)
        ttnn.release_trace(dev, tid)

    for name, k, j in (("wq_a 5120->1280", 5120, 1280), ("wkv 5120->512", 5120, 512), ("wq_b 1280->4096", 1280, 4096),
                       ("wo_b 1024->5120", 1024, 5120), ("sh_w2 288->5120", 288, 5120)):
        x, W = z(1, 1, 1, k), z(1, 1, k, j)
        y = mv.out(name, j // 32, ttnn.bfloat16)
        measure(f"stock matmul {name}", lambda: mm(x, W))
        measure(f"mv_n kernel  {name}", lambda: mv.run(x, W, y))
    x = z(1, 1, 1, 5120)
    measure("stock typecast", lambda: ttnn.typecast(x, ttnn.float32))
    a = z(1, 1, 1, 5120)
    measure("stock add", lambda: ttnn.add(x, a))
    measure("stock rms_norm", lambda: ttnn.rms_norm(x, weight=a, epsilon=1e-20, compute_kernel_config=CK))
    measure("stock all_gather + sum", lambda: ttnn.sum(ttnn.all_gather(x, dim=1), dim=1, keepdim=True))
    measure("stock copy", lambda: ttnn.copy(x, a))
    measure("empty trace (one stock copy of 1 tile row)", lambda: ttnn.copy(z_small, z_small2))
    json.dump(res, open(os.path.join(MK, "harness", "metrics", "bench_ops.json"), "w"), indent=1)
    close_mesh(dev)


if __name__ == "__main__":
    sys.exit(main())
