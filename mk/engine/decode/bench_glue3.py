#!/usr/bin/env python3
"""Mesh-only timing of the fused glue launches (glue_op.py PT path) on random data shaped like the stream, per variant
(hub on one RISC or two, row-0 I/O, TRISC router), each warmed, captured in its own trace and replayed N times; plus
the phase stamps of one launch (GLUE_TS builds). Run: mk/harness/tools/tt_run.sh --dev mk/engine/decode/bench_glue3.py"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(MK, "engine"))


def log(*a):
    print("[bench_glue3]", *a, flush=True)


class FakeMHC:
    def __init__(self, host, g):
        import torch
        self.fn4 = host(torch.randn(1, 4, 5120, 24, generator=g) * 0.02)
        self.scale = host(torch.rand(1, 1, 1, 24, generator=g) * 0.5 + 0.1)
        self.base = host(torch.randn(1, 1, 1, 24, generator=g))
        self.iters = 20


def main():
    from live_model import _ensure_paths
    _ensure_paths()
    import numpy as np
    import torch
    import ttnn
    from mesh import open_mesh, close_mesh
    from sinkhorn_op import SinkhornOp
    from glue_op import GlueOp
    dev = open_mesh(trace_region_mb=16)
    res = {}
    N = 100
    try:
        rep = ttnn.ReplicateTensorToMesh(dev)
        host = lambda t, dt=ttnn.bfloat16: ttnn.to_device(ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep), dev)
        g = torch.Generator().manual_seed(3)
        sink = SinkhornOp(dev)
        glue = GlueOp(dev, sink)
        mhc = FakeMHC(host, g)
        xs = torch.randn(1, 4, 1, 5120, generator=g)
        xs[..., 17] = 300.0
        x, x2 = host(xs), host(xs)
        pre = host(torch.rand(1, 4, 1, 1, generator=g) + 0.2)
        post = host(torch.rand(1, 4, 1, 1, generator=g) + 0.5)
        comb = host(torch.rand(1, 1, 4, 4, generator=g) * 0.5)
        w = host(torch.rand(1, 1, 1, 5120, generator=g) + 0.5)
        y = host(torch.randn(1, 1, 1, 5120, generator=g))
        h = host(torch.zeros(1, 1, 1, 5120))
        Wg = host(torch.randn(1, 1, 5120, 384, generator=g) * 0.02, ttnn.float32)
        rp = host(torch.zeros(1, 40, 1, 384), ttnn.float32)
        mix = tuple(host(torch.zeros(*s)) for s in ((1, 4, 1, 1), (1, 4, 1, 1), (1, 1, 4, 4)))

        def measure(label, fn):
            fn()
            ttnn.synchronize_device(dev)
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            try:
                fn()
            finally:
                ttnn.end_trace_capture(dev, tid, cq_id=0)
            ts = []
            for _ in range(3):
                ttnn.synchronize_device(dev)
                t = time.perf_counter()
                for _ in range(N):
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                ts.append((time.perf_counter() - t) / N)
            ttnn.release_trace(dev, tid)
            v = round(statistics.median(ts) * 1e6, 1)
            res[label] = v
            log(f"{label:56s} {v:8.1f} us")

        def stamps(label, fn):
            os.environ["MK_GLUE_TS"] = "1"
            fn()
            os.environ["MK_GLUE_TS"] = "0"
            ttnn.synchronize_device(dev)
            ms_raw = ttnn.get_device_tensors(ttnn.from_device(sink.ms_buf))[0].to_torch_with_padded_shape()
            cb_raw = ttnn.get_device_tensors(ttnn.from_device(mix[2]))[0].to_torch_with_padded_shape()
            wk = ms_raw.reshape(80, 32, 32)[:, 2, :16].contiguous().view(torch.int32).reshape(80, 8).numpy().astype(np.int64) & 0xFFFFFFFF
            hb = cb_raw.reshape(32, 32)[6, :16].contiguous().view(torch.int32).numpy().astype(np.int64) & 0xFFFFFFFF
            res["stamps:" + label] = {"workers_median": np.median(wk, 0).tolist(), "workers_max": wk.max(0).tolist(), "hub": hb.tolist()}
            log(f"[ts] {label} workers median {np.median(wk, 0).astype(int).tolist()} max {wk.max(0).tolist()}")
            log(f"[ts] {label} hub {hb.tolist()}")

        pre_pt = lambda: glue.pre_norm_pt(x, pre, w, h, mhc, mix)
        post_pt = lambda: glue.post_pre_norm_pt(y, x, post, comb, pre, w, h, mhc, mix, h32_out=glue.h32, x_out=x2)
        post_rt = lambda: glue.post_pre_norm_pt(y, x, post, comb, pre, w, h, mhc, mix, h32_out=glue.h32, x_out=x2, router=(Wg, rp))
        for hub2, row0, tpost in ((False, None, None), (True, None, None), (True, True, None), (True, None, True), (True, True, True)):
                glue.hub2, glue.row0, glue.tpost = hub2, row0, tpost
                tag = f"hub2={int(hub2)} row0={int(bool(row0))} tpost={int(bool(tpost))}"
                measure(f"pre_norm_pt       {tag}", pre_pt)
                measure(f"post_pre_norm_pt  {tag}", post_pt)
                measure(f"post_pre_norm_pt+router {tag}", post_rt)
                stamps(f"post_pre {tag}", post_pt)
        glue.hub2, glue.row0, glue.tpost = False, None, None
        measure("stock router matmul fp32 (reference)", lambda: ttnn.matmul(glue.h32, Wg))
        from mesh import rms_norm
        for wd in (5120, 1280, 512, 128):
            xr = host(torch.randn(1, 1, 1, wd, generator=g))
            wr = host(torch.rand(1, 1, 1, wd, generator=g) + 0.5)
            measure(f"stock rms_norm [1,1,1,{wd}] (mesh.rms_norm)", lambda: rms_norm(xr, wr))
            if wd <= 2560:
                from glue_op import RowNorm
                rn = RowNorm(dev)
                measure(f"RowNorm [1,1,1,{wd}]", lambda: rn(xr, wr))
    finally:
        close_mesh(dev)
    json.dump(res, open(os.path.join(MK, "harness", "metrics", "bench_glue3.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
