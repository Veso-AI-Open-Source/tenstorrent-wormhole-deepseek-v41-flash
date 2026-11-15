"""ttnn.generic_op wrapper for kernels/sinkhorn.cpp and kernels/mhc_fused.cpp."""
import os
import ttnn

_HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL = os.path.join(os.path.dirname(_HERE), "kernels", "sinkhorn.cpp")
if not os.path.exists(KERNEL):
    KERNEL = os.path.join(os.environ.get("DSV41_ROOT", os.path.dirname(_HERE)), "kernels", "sinkhorn.cpp")
KERNEL_STREAM = os.path.join(os.path.dirname(_HERE), "kernels", "mhc_fused.cpp")
if not os.path.exists(KERNEL_STREAM):
    KERNEL_STREAM = os.path.join(os.environ.get("DSV41_ROOT", os.path.dirname(_HERE)), "kernels", "mhc_fused.cpp")
PAGE = 4096
PAGE16 = 2048


class SinkhornOp:
    def __init__(self, dev, iters=20):
        self.dev, self.iters = dev, iters
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        self.cores40 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 4))])
        self.coords40 = [(x, y) for y in range(5) for x in range(8)]
        self.cores64 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        self.coords64 = [(x, y) for y in range(8) for x in range(8)]
        self.cbs = [ttnn.CBDescriptor(total_size=PAGE, core_ranges=self.cores, format_descriptors=[
                        ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=PAGE)]) for i in (0, 16)]
        self.cbs16 = [
            ttnn.CBDescriptor(total_size=96 * PAGE16, core_ranges=self.cores, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE16)]),
            ttnn.CBDescriptor(total_size=PAGE16, core_ranges=self.cores, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.bfloat16, page_size=PAGE16)]),
        ]
        self.cbs_stream = [
            ttnn.CBDescriptor(total_size=16 * PAGE16, core_ranges=self.cores40, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=PAGE16)])
            for i in (0, 1)
        ]
        self.cbs_stream64 = [
            ttnn.CBDescriptor(total_size=16 * PAGE16, core_ranges=self.cores64, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=PAGE16)])
            for i in (0, 1)
        ]
        self.outs = {}                                          # n -> persistent [1,n,4,4] fp32 output (fixed address)
        self.out = self._out(1)
        self._slot = 0
        # Zero-filled stream/mix buffers: partial-row writers (MK_GLUE_ROW0 / SROWS_IO / multi-core mixes_1) only write active rows
        import torch
        self._zt = lambda *shp: ttnn.to_device(
            ttnn.from_torch(
                torch.zeros(*shp), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.dev)
            ),
            self.dev,
        )
        zt = self._zt
        self.mix_outs = [(zt(1, 4, 1, 1), zt(1, 4, 1, 1), zt(1, 1, 4, 4)) for _ in range(2)]
        self.h_pre = zt(1, 1, 1, 5120)
        self.ms_buf = zt(1, 80, 1, 1)
        self.x_mid = zt(1, 4, 1, 5120)
        self.x_post = zt(1, 4, 1, 5120)
        self._s_bufs = {}
        self._ct_cache = {}
        self._mix_grids = {}
        for s_pre in range(2, 7):
            self._get_s_bufs(s_pre)

    def _get_s_bufs(self, s: int):
        if s not in self._s_bufs:
            zt = self._zt
            self._s_bufs[s] = {
                "mix": [(zt(1, 4, s, 1), zt(1, 4, s, 1), zt(1, 1, 4, 4)) for _ in range(2)],
                "h_pre": zt(1, 1, s, 5120),
                "x_mid": zt(1, 4, s, 5120),
                "x_post": zt(1, 4, s, 5120),
            }
        return self._s_bufs[s]

    def _get_mix_grid(self, n_cores: int):
        g = self._mix_grids.get(n_cores)
        if g is None:
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(n_cores - 1, 0))])
            xy = []
            for cid in range(n_cores):
                v = self.dev.worker_core_from_logical_core(ttnn.CoreCoord(cid, 0))
                xy.append(int(v.x) | (int(v.y) << 16))
            cbs = [
                ttnn.CBDescriptor(
                    total_size=4 * PAGE16,
                    core_ranges=crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE16)],
                ),
                ttnn.CBDescriptor(
                    total_size=PAGE16,
                    core_ranges=crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.bfloat16, page_size=PAGE16)],
                ),
            ]
            sems = [
                ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
            ]
            g = self._mix_grids[n_cores] = (crs, cbs, sems, xy)
        return g

    def _out(self, n):
        if n not in self.outs:
            self.outs[n] = ttnn.allocate_tensor_on_device(ttnn.Shape([1, n, 4, 4]), ttnn.float32, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG)
        return self.outs[n]

    def mixes_1(self, mm4, ms, scale, base, out=None):
        """Fused s<=8 decode mHC sum(mm4) + rsqrt(ms+eps) + scale/base + sigmoids + softmax + 20-iter Sinkhorn + transpose:
        mm4 [1,4,s,24] bf16, ms [1,1..80,s,1] bf16, scale [1,1,1,24] bf16, base [1,1,1,24] bf16
        -> (pre [1,4,s,1] bf16, post [1,4,s,1] bf16, comb_t [1,1,4,4] bf16)."""
        s = int(mm4.shape[2])
        if out is not None:
            pre, post, comb_t = out
        else:
            if s == 1:
                pre, post, comb_t = self.mix_outs[self._slot]
            else:
                pre, post, comb_t = self._get_s_bufs(s)["mix"][self._slot]
            self._slot ^= 1
        ms_pages = 128 if (s > 1 and int(ms.shape[1]) == 80) else int(ms.shape[1])
        n_cores = max(1, min(s, 8))
        crs, cbs, sems, xy = self._get_mix_grid(n_cores)
        dual_mix = 1 <= s <= 8
        rt_base = [
            mm4.buffer_address(),
            ms.buffer_address(),
            scale.buffer_address(),
            base.buffer_address(),
            pre.buffer_address(),
            post.buffer_address(),
            comb_t.buffer_address(),
            self.iters,
            ms_pages,
            s,
        ]
        rt = ttnn.RuntimeArgs()
        for cid in range(n_cores):
            rt[cid][0] = rt_base + ([cid, n_cores, xy[cid]] if dual_mix else [cid, n_cores])
        ct = self._ct_cache.get(("mixes_1", ms_pages))
        if ct is None:
            ct = (
                list(ttnn.TensorAccessorArgs(mm4).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(ms).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(scale).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(base).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(pre).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(post).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(comb_t).get_compile_time_args())
            )
            self._ct_cache[("mixes_1", ms_pages)] = ct
        if dual_mix:
            rdefs = [("MHC_FUSED", "1"), ("DUAL_MIX", "1")]
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=KERNEL,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=ct,
                    defines=rdefs,
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=KERNEL,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=ct,
                    defines=rdefs + [("IS_WRITER", "1")],
                    runtime_args=rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ]
            prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        else:
            prog = ttnn.ProgramDescriptor(
                kernels=[ttnn.KernelDescriptor(
                    kernel_source=KERNEL,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=ct,
                    defines=[("MHC_FUSED", "1")],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                )],
                semaphores=[],
                cbs=cbs,
            )
        ttnn.generic_op([mm4, ms, scale, base, pre, post, comb_t], prog)
        return pre, post, comb_t

    def _run_stream(self, mode_define: str, ct_key: str, tensors: list, s_rows: int = 1):
        use64 = int(s_rows) > 1
        coords = self.coords64 if use64 else self.coords40
        crs = self.cores64 if use64 else self.cores40
        cbs = self.cbs_stream64 if use64 else self.cbs_stream
        rt = ttnn.RuntimeArgs()
        base_args = [int(t.buffer_address()) for t in tensors]
        for cid, (cx, cy) in enumerate(coords):
            rt[cx][cy] = base_args + [cid, int(s_rows)]
        ckey = (ct_key, use64)
        ct = self._ct_cache.get(ckey)
        if ct is None:
            ct = []
            for t in tensors:
                ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            self._ct_cache[ckey] = ct
        base_defs = [(mode_define, "1"), ("FAST_CLZ", "1"), ("FAST_RND", "1"), ("SROWS_IO", "1")]
        if use64:
            base_defs.append(("MULTI_GRID64", "1"))
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=KERNEL_STREAM,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=ct,
                    defines=base_defs,
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=KERNEL_STREAM,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=ct,
                    defines=base_defs + [("IS_WRITER", "1")],
                    runtime_args=rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        ttnn.generic_op(tensors, prog)

    def pre_ms(self, x, pre):
        """Fused s<=8 MHC.pre(x, pre) + partial sum(x^2) across 40 cores x 2 RISCs (2 col tiles/worker).
        Returns (h_pre [1,1,s,5120], ms_buf [1,80,1,1])."""
        s = int(x.shape[2])
        h_pre = self.h_pre if s == 1 else self._get_s_bufs(s)["h_pre"]
        self._run_stream("MODE_PRE_MS", "pre_ms", [x, pre, h_pre, self.ms_buf], s_rows=s)
        return h_pre, self.ms_buf

    def post_pre_ms(self, y, res, post, comb_t, pre, x_out=None):
        """Fused s<=8 MHC.post(y, res, post, comb_t) + MHC.pre(x_out, pre) + partial sum(x_out^2) across 80 workers.
        Returns (x_out [1,4,s,5120], h_pre [1,1,s,5120], ms_buf [1,80,1,1])."""
        s = int(res.shape[2])
        if x_out is None:
            x_out = self.x_mid if s == 1 else self._get_s_bufs(s)["x_mid"]
        h_pre = self.h_pre if s == 1 else self._get_s_bufs(s)["h_pre"]
        self._run_stream("MODE_POST_PRE_MS", "post_pre_ms", [y, res, post, comb_t, pre, x_out, h_pre, self.ms_buf], s_rows=s)
        return x_out, h_pre, self.ms_buf

    def post_only(self, y, res, post, comb_t, x_out=None):
        """Fused s<=8 MHC.post(y, res, post, comb_t) across 40 cores x 2 RISCs (2 col tiles/worker).
        Returns x_out [1,4,s,5120]."""
        s = int(res.shape[2])
        if x_out is None:
            x_out = self.x_post if s == 1 else self._get_s_bufs(s)["x_post"]
        self._run_stream("MODE_POST_ONLY", "post_only", [y, res, post, comb_t, x_out], s_rows=s)
        return x_out

    def __call__(self, comb_bf16):
        """comb [1,n,4,4] bf16 (= softmax + eps), one tile per matrix -> doubly stochastic [1,n,4,4] bf16.
        One launch for all n (a serial fixed-point loop on one RISC: 39 x 16 divides per matrix)."""
        n = comb_bf16.shape[1]; out = self._out(n)
        x = ttnn.typecast(comb_bf16, ttnn.float32)
        rt = ttnn.RuntimeArgs(); rt[0][0] = [x.buffer_address(), out.buffer_address(), self.iters, n]
        ct = list(ttnn.TensorAccessorArgs(x).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        prog = ttnn.ProgramDescriptor(kernels=[ttnn.KernelDescriptor(
            kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.cores,
            compile_time_args=ct, runtime_args=rt, config=ttnn.ReaderConfigDescriptor())], semaphores=[], cbs=self.cbs)
        ttnn.generic_op([x, out], prog)
        return ttnn.typecast(out, ttnn.bfloat16)
