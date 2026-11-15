#!/usr/bin/env python3
"""Mesh-only timing experiments for the glue workstream (random data, no model): generic_op launch floors, the post_only
stream kernel with and without its math, router matmul K-splits. Each candidate is warmed, captured in its own trace and
replayed N times with one sync. Run: mk/harness/tools/tt_run.sh --dev mk/engine/decode/bench_glue2.py"""
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(MK, "engine"))


def log(*a):
    print("[bench_glue2]", *a, flush=True)


def main():
    from live_model import _ensure_paths
    _ensure_paths()
    import torch
    import ttnn
    from mesh import open_mesh, close_mesh, to_dev, CK
    dev = open_mesh(trace_region_mb=16)
    log("grid", dev.compute_with_storage_grid_size())
    N = 100
    res = {}

    def measure(label, fn):
        try:
            fn()
        except Exception as e:                       # not captured: nothing to unwind
            log(f"{label:52s} FAILED {str(e)[:160]}")
            return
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
        log(f"{label:52s} {v:8.1f} us")

    try:
        KD = os.path.join(os.environ["DSV41_ROOT"], "kernels")
        empty = os.path.join(KD, "empty_dm.cpp")
        stream = os.path.join(KD, "mhc_fused.cpp")
        z = lambda *s, dt=ttnn.bfloat16: to_dev(dev, torch.randn(*s) * 0.1, dtype=dt)
        t1 = z(1, 1, 32, 32)

        def gen(cores, n_k=2, src=empty, defines=(), tensors=None, args=None):
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores[0] - 1, cores[1] - 1))])
            rt = ttnn.RuntimeArgs()
            for y in range(cores[1]):
                for x in range(cores[0]):
                    rt[x][y] = list(args(x + y * cores[0])) if args else [0]
            tensors = tensors or [t1]
            ct = []
            for t in tensors:
                ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            ks = [ttnn.KernelDescriptor(kernel_source=src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                        compile_time_args=ct, defines=list(defines), runtime_args=rt, config=ttnn.ReaderConfigDescriptor())]
            if n_k == 2:
                ks.append(ttnn.KernelDescriptor(kernel_source=src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                                compile_time_args=ct, defines=list(defines) + [("IS_WRITER", "1")], runtime_args=rt,
                                                config=ttnn.WriterConfigDescriptor()))
            cbs = [ttnn.CBDescriptor(total_size=16 * 2048, core_ranges=crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)]) for i in (0, 1)]
            return lambda: ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))

        z1 = z(1, 1, 32, 32)
        measure("stock copy 1 tile", lambda: ttnn.copy(t1, z1))
        measure("empty generic_op 1 core 1 RISC", gen((1, 1), 1))
        measure("empty generic_op 40 cores 2 RISC", gen((8, 5), 2))
        measure("empty generic_op 64 cores 2 RISC", gen((8, 8), 2))
        two = [gen((8, 5), 2), gen((8, 5), 2)]
        measure("2 x empty generic_op 40 cores", lambda: [f() for f in two])
        # post_only with / without math
        y, res_x, post, comb, xo = z(1, 1, 1, 5120), z(1, 4, 1, 5120), z(1, 4, 1, 1), z(1, 1, 4, 4), z(1, 4, 1, 5120)
        tens = [y, res_x, post, comb, xo]
        addrs = [int(t.buffer_address()) for t in tens]
        measure("post_only (stream kernel)", gen((8, 5), 2, stream, [("MODE_POST_ONLY", "1")], tens, lambda c: addrs + [c, 1]))
        measure("post_only NO_MATH (I/O + launch)", gen((8, 5), 2, stream, [("MODE_POST_ONLY", "1"), ("NO_MATH", "1")], tens, lambda c: addrs + [c, 1]))
        x4, pre, hp, ms = z(1, 4, 1, 5120), z(1, 4, 1, 1), z(1, 1, 1, 5120), z(1, 80, 1, 1)
        tens = [x4, pre, hp, ms]
        addrs2 = [int(t.buffer_address()) for t in tens]
        measure("pre_ms (stream kernel)", gen((8, 5), 2, stream, [("MODE_PRE_MS", "1")], tens, lambda c: addrs2 + [c, 1]))
        measure("pre_ms +HSQ", gen((8, 5), 2, stream, [("MODE_PRE_MS", "1"), ("HSQ", "1")], tens, lambda c: addrs2 + [c, 1]))
        # router: x32 [1,1,1,5120] @ W32 [5120,384]
        x32 = z(1, 1, 1, 5120, dt=ttnn.float32)
        W = z(1, 1, 5120, 384, dt=ttnn.float32)
        measure("router mm fp32 (stock)", lambda: ttnn.matmul(x32, W, compute_kernel_config=CK))
        for ks in (10, 20, 40):
            xv = ttnn.experimental.view(x32, [1, ks, 1, 5120 // ks])
            Wv = ttnn.experimental.view(W, [1, ks, 5120 // ks, 384])
            measure(f"router mm fp32 K-split {ks} (partials)", lambda: ttnn.matmul(xv, Wv, compute_kernel_config=CK))
            pp = ttnn.matmul(xv, Wv, compute_kernel_config=CK)
            measure(f"  sum over {ks} partials (dim 1)", lambda: ttnn.sum(pp, dim=1, keepdim=True))
        # projection
        xh = z(1, 4, 1, 5120)
        fn4 = z(1, 4, 5120, 24)
        measure("mm(x, fn4) stock", lambda: ttnn.matmul(xh, fn4, compute_kernel_config=CK))
        for np_ in (80, 40, 20):
            xv = ttnn.experimental.view(xh, [1, np_, 1, 20480 // np_])
            fv = ttnn.experimental.view(fn4, [1, np_, 20480 // np_, 24])
            measure(f"projection view{np_} fp32", lambda: ttnn.matmul(xv, fv, compute_kernel_config=CK, dtype=ttnn.float32))
        # host readback variants of a small per-chip tensor (router scores / logits pattern)
        def tm(fn, n=30):
            ts = []
            for _ in range(n):
                t = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t)
            return round(statistics.median(ts) * 1e6, 1)
        sc = z(1, 1, 1, 384, dt=ttnn.float32)
        lg = z(1, 1, 1, 16160, dt=ttnn.float32)
        lg_rm = ttnn.to_layout(lg, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.synchronize_device(dev)
        for name, t in (("scores 384 f32 TILE", sc), ("logits 16160 f32 TILE", lg), ("logits 16160 f32 RM", lg_rm)):
            res[f"read {name}: from_device blocking"] = v = tm(lambda: ttnn.from_device(t))
            log(f"read {name}: from_device blocking {v} us")
            def nb():
                h = ttnn.from_device(t, blocking=False)
                ttnn.synchronize_device(dev)
                return h
            res[f"read {name}: from_device nonblocking + sync"] = v = tm(nb)
            log(f"read {name}: from_device nonblocking + sync {v} us")
            def ev():
                h = ttnn.from_device(t, blocking=False)
                e = ttnn.record_event(dev, 0)
                ttnn.event_synchronize(e)
                return h
            try:
                res[f"read {name}: from_device nonblocking + event"] = v = tm(ev)
                log(f"read {name}: from_device nonblocking + event {v} us")
            except Exception as e:
                log("event variant failed", str(e)[:200])
            hh = ttnn.from_device(t)
            res[f"read {name}: to_torch all 8 shards"] = v = tm(lambda: [ttnn.to_torch(x) for x in ttnn.get_device_tensors(hh)])
            log(f"read {name}: to_torch all 8 shards {v} us")
        res["sync idle"] = v = tm(lambda: ttnn.synchronize_device(dev))
        log(f"sync idle {v} us")
    finally:
        close_mesh(dev)
    import json
    json.dump(res, open(os.path.join(MK, "harness", "metrics", "bench_glue2.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
