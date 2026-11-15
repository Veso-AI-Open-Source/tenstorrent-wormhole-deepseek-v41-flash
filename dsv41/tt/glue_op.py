"""MK_GLUE: the s=1 traced-decode mHC glue in fewer launches (kernels/mhc_glue.cpp + mhc_fused.cpp built with HSQ).

Stock path per sublayer:  pre_ms | mm(x, fn4) [4 cores x 160 K tiles] | mixes_1 [1 RISC] | rms_norm [1 core]   (4 launches)
Glue path per sublayer:   pre_ms+HSQ | mm(view80(x), view80(fn4)) [80 x 8 K tiles, fp32 out] | mix_norm          (3 launches)
  * the projection reads the stream and fn4 through free views: [1,4,1,5120] and [1,80,1,256] are the same tiles in
    the same order (tile (copy i, column tile k) is page i*160+k either way), so 80 short matmuls replace 4 long ones
    (the view keeps the logical volume, or ttnn rejects it; tile padding restores the 32-row pages);
  * mix_norm: one core sums the 80 fp32 projection partials and the 80 stream partials (Q32) and runs the mix
    (sigmoid, softmax, Sinkhorn) exactly as sinkhorn.cpp MHC_FUSED; 40 cores apply rms_norm(h_pre) from the 80
    h_pre^2 partials the stream kernel left in word 8 of its partial pages, and can also emit float(h) for the router.
Outputs land in caller-owned fixed buffers (trace-safe, no copies): the FFN pre-mix goes straight into the next layer's
pre-mix input, h into the layer's B-half buffer, float(h) into the router input.
"""
import os
import ttnn
from mesh import CK

_HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(os.path.dirname(_HERE), "kernels")
K_GLUE = os.path.join(KDIR, "mhc_glue.cpp")
K_STREAM = os.path.join(KDIR, "mhc_fused.cpp")
K_PROJ = os.path.join(KDIR, "mhc_proj.cpp")
PAGE16 = 2048
NP = int(os.environ.get("MK_GLUE_NP", "80"))          # projection K slices (80 x 256 | 40 x 512 | 20 x 1024)
D, HC = 5120, 4


def _alloc(dev, shape, dt=ttnn.bfloat16):
    """Zero-filled (pad rows stay zero), tilized on the host then moved (no device-side fp32 tilize)."""
    import torch
    t = ttnn.from_torch(torch.zeros(*shape), dtype=dt, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
    return ttnn.to_device(t, dev)


class GlueOp:
    def __init__(self, dev, sink_op):
        self.dev, self.sink = dev, sink_op
        self.cores40 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 4))])
        self.coords40 = [(x, y) for y in range(5) for x in range(8)]
        self.mix_xy = (0, 5)
        self.core_mix = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*self.mix_xy), ttnn.CoreCoord(*self.mix_xy))])
        self.cores41 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 4)),
                                          ttnn.CoreRange(ttnn.CoreCoord(*self.mix_xy), ttnn.CoreCoord(*self.mix_xy))])
        self.cbs_stream = [ttnn.CBDescriptor(total_size=16 * PAGE16, core_ranges=self.cores40, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=PAGE16)]) for i in (0, 1)]
        self.cbs_mixnorm = [
            ttnn.CBDescriptor(total_size=16 * PAGE16, core_ranges=self.cores41, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE16)]),
            ttnn.CBDescriptor(total_size=4 * PAGE16, core_ranges=self.cores40, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=PAGE16)]),
        ]
        # fixed buffers (allocated before any trace capture)
        self.proj = _alloc(dev, (1, NP, 1, 24), ttnn.float32)
        self.a_mix = tuple(_alloc(dev, s) for s in ((1, HC, 1, 1), (1, HC, 1, 1), (1, 1, HC, HC)))   # pre, post, comb_t
        self.f_mix = tuple(_alloc(dev, s) for s in ((1, HC, 1, 1), (1, HC, 1, 1), (1, 1, HC, HC)))
        self.h_attn = _alloc(dev, (1, 1, 1, D))
        self.h32 = _alloc(dev, (1, 1, 1, D), ttnn.float32)
        self.h_head = _alloc(dev, (1, 1, 1, D))
        self._fnv = {}
        self._ct = {}
        self.xl = True if os.environ.get("MK_GLUE_XL", "0") == "1" else None   # B half of layer L also runs layer L+1's pre (None: unit probe)
        # MK_GLUE_NS: rms_norm inside the stream launch (workers <-> hub core over semaphores), mix as its own 1-core launch
        self.ns = True if os.environ.get("MK_GLUE_NS", "0") == "1" else None
        pk = lambda c: (lambda v: int(v.x) | (int(v.y) << 16))(dev.worker_core_from_logical_core(ttnn.CoreCoord(*c)))
        self.hub_xy = pk(self.mix_xy)
        self.xy40 = [pk(c) for c in self.coords40]
        self.cbs_ns = self.cbs_stream + [ttnn.CBDescriptor(total_size=2 * PAGE16, core_ranges=self.cores41, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=PAGE16)])]
        self.sems_ns = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.core_mix, initial_value=0),
                        ttnn.SemaphoreDescriptor(id=1, core_ranges=self.cores40, initial_value=0)]
        # MK_GLUE_PROJ: the projection on the TRISCs of the stream launch, the mix on its hub core (needs NS)
        self.pt = True if (self.ns and os.environ.get("MK_GLUE_PROJ", "0") == "1") else None
        bfcb = lambda i, n, cores: ttnn.CBDescriptor(total_size=n * PAGE16, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=PAGE16)])
        self.cbs_pt = [bfcb(0, 16, self.cores40), bfcb(1, 16, self.cores40), bfcb(2, 6, self.cores41)] + \
            [bfcb(i, 8, self.cores40) for i in (3, 4, 5, 6)] + \
            [ttnn.CBDescriptor(total_size=4096, core_ranges=self.cores40, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.float32, page_size=4096)])]
        self.sems_pt = self.sems_ns + [ttnn.SemaphoreDescriptor(id=2, core_ranges=self.core_mix, initial_value=0)]
        # MK_GLUE_HUB2: the mix split over the hub core's two data-movement RISCs (phase barriers on semaphores 3, 4)
        self.hub2 = os.environ.get("MK_GLUE_HUB2", "0") == "1"
        self.hub2_on = True if self.hub2 else None                  # unit probe
        # MK_GLUE_ROW0: the fused launch moves only row 0 (64 B) of every stream tile instead of the 2 KB page
        self.row0 = True if os.environ.get("MK_GLUE_ROW0", "0") == "1" else None
        # MK_GLUE_TPOST: the post + pre of the post_pre launches as two TRISC matmuls per column tile (M S, P X)
        self.tpost = True if os.environ.get("MK_GLUE_TPOST", "0") == "1" else None
        # MK_GLUE_ROUTER: the router scores as 40 per-core partial rows from the TRISCs of the FFN fused launch (the score
        # tap carries all 40 rows to the host, which sums them); no separate router matmul
        self.rt = bool(self.pt) and os.environ.get("MK_GLUE_ROUTER", "0") == "1" and os.environ.get("MK_TAP", "0") == "1"
        self.rt_on = True if self.rt else None                      # unit probe
        # MK_GLUE_TAPFOLD: the hub core of the IO chip sends the 40 router partial rows over its own D2H socket at the end
        # of the FFN launch (no DRAM partials, no separate tap launch); model.tap becomes this reader
        self.fold = TapFold(dev) if (self.rt and os.environ.get("MK_GLUE_TAPFOLD", "0") == "1") else None
        self.sems_hub2 = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.core_mix, initial_value=0) for i in (3, 4)]
        self.cc_pt = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                  fp32_dest_acc_en=True, dst_full_sync_en=False)
        self.cbs_mix = [ttnn.CBDescriptor(total_size=16 * PAGE16, core_ranges=self.core_mix, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE16)])]

    # ---- views
    def fn_view(self, mhc):
        v = self._fnv.get(id(mhc))
        if v is None:
            v = self._fnv[id(mhc)] = ttnn.experimental.view(mhc.fn4, [1, NP, HC * D // NP, 24])
        return v

    @staticmethod
    def x_view(x):
        return ttnn.experimental.view(x, [1, NP, 1, HC * D // NP])   # same logical volume; tiles pad rows to 32

    # ---- launches
    def _stream(self, mode, tensors):
        rt = ttnn.RuntimeArgs()
        base = [int(t.buffer_address()) for t in tensors]
        for cid, (cx, cy) in enumerate(self.coords40):
            rt[cx][cy] = base + [cid, 1]
        ct = self._ct.get(mode)
        if ct is None:
            ct = []
            for t in tensors:
                ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            self._ct[mode] = ct
        defs = [(mode, "1"), ("HSQ", "1")]
        prog = ttnn.ProgramDescriptor(kernels=[
            ttnn.KernelDescriptor(kernel_source=K_STREAM, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=self.cores40, compile_time_args=ct, defines=defs, runtime_args=rt,
                                  config=ttnn.ReaderConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=K_STREAM, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=self.cores40, compile_time_args=ct, defines=defs + [("IS_WRITER", "1")],
                                  runtime_args=rt, config=ttnn.WriterConfigDescriptor()),
        ], semaphores=[], cbs=self.cbs_stream)
        ttnn.generic_op(tensors, prog)

    def pre(self, x, pre_mix):
        """MHC.pre(x, pre_mix) + the stream and h_pre partials. -> (h_pre, partials) (the sink op's fixed buffers)."""
        s = self.sink
        self._stream("MODE_PRE_MS", [x, pre_mix, s.h_pre, s.ms_buf])
        return s.h_pre, s.ms_buf

    def post_pre(self, y, res, post, comb_t, pre, x_out=None):
        """MHC.post(y, res) -> x_out (default the sink's x_mid), MHC.pre(x_out, pre) -> h_pre, + partials."""
        s = self.sink
        x_out = s.x_mid if x_out is None else x_out
        self._stream("MODE_POST_PRE_MS", [y, res, post, comb_t, pre, x_out, s.h_pre, s.ms_buf])
        return x_out, s.h_pre, s.ms_buf

    def project(self, x, mhc):
        """x [1,4,1,5120] @ fn -> NP fp32 partial rows (row 0 of each [32,32] tile, 24 valid columns)."""
        return ttnn.matmul(self.x_view(x), self.fn_view(mhc), compute_kernel_config=CK, dtype=ttnn.float32,
                           optional_output_tensor=self.proj)

    def mix_norm(self, mhc, part, proj, h_pre, norm_w, mix_out, h_out, h32_out=None):
        """mix_out = (pre, post, comb_t) buffers; h_out = rms_norm(h_pre, norm_w) bf16; h32_out = float(h_out) or None."""
        pre, post, comb = mix_out
        rt_n, rt_m = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        h32 = h32_out if h32_out is not None else h_out
        nb = [int(part.buffer_address()), int(h_pre.buffer_address()), int(norm_w.buffer_address()), int(h_out.buffer_address()),
              int(h32_out.buffer_address()) if h32_out is not None else 0]
        for cid, (cx, cy) in enumerate(self.coords40):
            rt_n[cx][cy] = nb + [cid, 80]
        rt_m[self.mix_xy[0]][self.mix_xy[1]] = [int(part.buffer_address()), int(proj.buffer_address()), int(mhc.scale.buffer_address()),
                                                int(mhc.base.buffer_address()), int(pre.buffer_address()), int(post.buffer_address()),
                                                int(comb.buffer_address()), int(mhc.iters), 80, int(proj.shape[1])]
        ct_n = self._ct.get("norm")
        if ct_n is None:
            ct_n = []
            for t in (part, h_pre, norm_w, h_out, h32):
                ct_n.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            self._ct["norm"] = ct_n
        ct_m = self._ct.get("mix")
        if ct_m is None:
            ct_m = []
            for t in (part, proj, mhc.scale, mhc.base, pre, post, comb):
                ct_m.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            self._ct["mix"] = ct_m
        kd = lambda cores, ct, defs, rt, cfg: ttnn.KernelDescriptor(
            kernel_source=K_GLUE, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
            compile_time_args=ct, defines=defs, runtime_args=rt, config=cfg)
        prog = ttnn.ProgramDescriptor(kernels=[
            kd(self.cores40, ct_n, [("MODE_NORM", "1")], rt_n, ttnn.ReaderConfigDescriptor()),
            kd(self.cores40, ct_n, [("MODE_NORM", "1"), ("IS_WRITER", "1")], rt_n, ttnn.WriterConfigDescriptor()),
            kd(self.core_mix, ct_m, [("MODE_MIX", "1")], rt_m, ttnn.ReaderConfigDescriptor()),
        ], semaphores=[], cbs=self.cbs_mixnorm)
        tensors = [part, proj, mhc.scale, mhc.base, h_pre, norm_w, pre, post, comb] + ([h32_out] if h32_out is not None else []) + [h_out]
        ttnn.generic_op(tensors, prog)
        return pre, post, comb, h_out

    def _stream_ns(self, mode, tensors, norm_w, h_out, h32_out):
        """A stream launch with NORM_SYNC: its h_pre is normalized in place of being written; h (+ float(h)) out."""
        rt, rt_h = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        base = [int(t.buffer_address()) for t in tensors]
        extra = [self.hub_xy, int(norm_w.buffer_address()), int(h_out.buffer_address()),
                 int(h32_out.buffer_address()) if h32_out is not None else 0]
        for cid, (cx, cy) in enumerate(self.coords40):
            rt[cx][cy] = base + [cid, 1] + extra
        rt_h[self.mix_xy[0]][self.mix_xy[1]] = [80, 40] + self.xy40
        key = mode + ":ns"
        ct = self._ct.get(key)
        if ct is None:
            ct = []
            for t in list(tensors) + [norm_w, h_out, h32_out if h32_out is not None else h_out]:
                ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            self._ct[key] = ct
        defs = [(mode, "1"), ("HSQ", "1"), ("NORM_SYNC", "1"), ("FAST_CLZ", "1"), ("FAST_RND", "1"), ("FAST_NORM", "1")]
        kd = lambda src, cores, ct_, d, r, cfg: ttnn.KernelDescriptor(
            kernel_source=src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
            compile_time_args=ct_, defines=d, runtime_args=r, config=cfg)
        prog = ttnn.ProgramDescriptor(kernels=[
            kd(K_STREAM, self.cores40, ct, defs, rt, ttnn.ReaderConfigDescriptor()),
            kd(K_STREAM, self.cores40, ct, defs + [("IS_WRITER", "1")], rt, ttnn.WriterConfigDescriptor()),
            kd(K_GLUE, self.core_mix, [], [("MODE_HUB", "1")], rt_h, ttnn.ReaderConfigDescriptor()),
        ], semaphores=self.sems_ns, cbs=self.cbs_ns)
        outs = [norm_w] + ([h32_out] if h32_out is not None else []) + [h_out]
        ttnn.generic_op(list(tensors) + outs, prog)

    def _stream_pt(self, mode, tensors, norm_w, h_out, h32_out, mhc, mix_out, router=None):
        """NORM_SYNC + PROJ_TRISC: one launch = mHC post/pre of the stream, rms_norm of h_pre, the projection of the
        stream (TRISCs) and the mix (hub core) -> h (+ float(h)) and mix_out = (pre, post, comb_t)."""
        rt, rt_h, rt_c = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        base = [int(t.buffer_address()) for t in tensors]
        extra = [self.hub_xy, int(norm_w.buffer_address()), int(h_out.buffer_address()),
                 int(h32_out.buffer_address()) if h32_out is not None else 0, int(mhc.fn4.buffer_address())]
        if router is not None:
            extra += [int(router[0].buffer_address()), int(router[1].buffer_address())]
        for cid, (cx, cy) in enumerate(self.coords40):
            rt[cx][cy] = base + [cid, 1] + extra
            rt_c[cx][cy] = []
        pre, post, comb = mix_out
        hub_args = [80, 40] + self.xy40 + [int(t.buffer_address()) for t in (mhc.scale, mhc.base, pre, post, comb)] + [int(mhc.iters)]
        rt_h[self.mix_xy[0]][self.mix_xy[1]] = hub_args
        key = mode + (":pt+rt" if router is not None else ":pt")
        ct = self._ct.get(key)
        if ct is None:
            ct = []
            for t in list(tensors) + [norm_w, h_out, h32_out if h32_out is not None else h_out, mhc.fn4] + (list(router) if router is not None else []):
                ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            self._ct[key] = ct
        ct_h = self._ct.get("hub_mix")
        if ct_h is None:
            ct_h = []
            for t in (mhc.scale, mhc.base, pre, post, comb):
                ct_h.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            self._ct["hub_mix"] = ct_h
        ts = [("GLUE_TS", "1")] if os.environ.get("MK_GLUE_TS", "0") == "1" else []    # timing experiments only
        defs = [(mode, "1"), ("HSQ", "1"), ("NORM_SYNC", "1"), ("PROJ_TRISC", "1"), ("FAST_CLZ", "1"), ("FAST_RND", "1"), ("FAST_NORM", "1")] + ts + \
            ([("ROW0_IO", "1")] if self.row0 else [])
        cbs, cdefs = self.cbs_pt, []
        if self.tpost and mode == "MODE_POST_PRE_MS":              # MK_GLUE_TPOST: post + pre on the TRISCs
            defs = defs + [("TPOST", "1")]
            cdefs = cdefs + [("TPOST", "1")]
            cb = lambda i, n: ttnn.CBDescriptor(total_size=n * PAGE16, core_ranges=self.cores40, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=PAGE16)])
            cbs = cbs + [cb(11, 2), cb(12, 2), cb(13, 1), cb(14, 1), cb(15, 4), cb(18, 4)]
        if router is not None:
            wdt = router[0].dtype
            rw_page = 4096 if wdt == ttnn.float32 else 2048
            defs = defs + [("ROUTER_TRISC", "1"), ("RW_PAGE", str(rw_page))]
            cdefs = cdefs + [("ROUTER_TRISC", "1")]
            cb = lambda i, n, dt, pg: ttnn.CBDescriptor(total_size=n * pg, core_ranges=self.cores40, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=pg)])
            cbs = cbs + [cb(7, 2, ttnn.bfloat16, 2048), cb(8, 2, ttnn.bfloat16, 2048), cb(9, 24, wdt, rw_page), cb(10, 24, wdt, rw_page),
                         cb(17, 12, ttnn.float32, 4096)]
        kd = lambda src, cores, ct_, d, r, cfg: ttnn.KernelDescriptor(
            kernel_source=src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
            compile_time_args=ct_, defines=d, runtime_args=r, config=cfg)
        fold = router is not None and self.fold is not None               # MK_GLUE_TAPFOLD
        sems = self.sems_pt + (self.sems_hub2 if self.hub2 else [])
        hdefs = ts + [("FAST_CLZ", "1"), ("FAST_RECIP", "1")]
        if fold:
            defs = defs + [("TAP_FOLD", "1")]
            hdefs = hdefs + [("TAP_FOLD", "1")]
            sems = sems + [ttnn.SemaphoreDescriptor(id=5, core_ranges=self.core_mix, initial_value=0)]
            cbs = cbs + [ttnn.CBDescriptor(total_size=40 * 1536, core_ranges=self.cores41, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=19, data_format=ttnn.float32, page_size=40 * 1536)])]

        def program(hub_rt):
            return ttnn.ProgramDescriptor(kernels=[
                kd(K_STREAM, self.cores40, ct, defs, rt, ttnn.ReaderConfigDescriptor()),
                kd(K_STREAM, self.cores40, ct, defs + [("IS_WRITER", "1")], rt, ttnn.WriterConfigDescriptor()),
                kd(K_PROJ, self.cores40, [], cdefs, rt_c, self.cc_pt),
            ] + ([
                kd(K_GLUE, self.core_mix, ct_h, [("MODE_HUB2", "1")] + hdefs, hub_rt, ttnn.ReaderConfigDescriptor()),
                kd(K_GLUE, self.core_mix, ct_h, [("MODE_HUB2", "1"), ("IS_WRITER", "1")] + hdefs, hub_rt, ttnn.WriterConfigDescriptor()),
            ] if self.hub2 else [
                kd(K_GLUE, self.core_mix, ct_h, [("MODE_HUB", "1"), ("HUB_MIX", "1")] + hdefs, hub_rt, ttnn.ReaderConfigDescriptor()),
            ]), semaphores=sems, cbs=cbs)
        outs = [norm_w, mhc.fn4, mhc.scale, mhc.base, pre, post] + ([h32_out] if h32_out is not None else []) + \
            ([router[0], router[1]] if router is not None else []) + [comb, h_out]
        if not fold:
            ttnn.generic_op(list(tensors) + outs, program(rt_h))
            return
        progs = {}
        for send in (0, 1):
            r = ttnn.RuntimeArgs()
            r[self.mix_xy[0]][self.mix_xy[1]] = hub_args + [send, self.fold.cfg if send else 0]
            progs[send] = program(r)
        mpd = ttnn.MeshProgramDescriptor()
        n = int(self.dev.get_num_devices())
        io = self.fold.io
        for c0, c1, send in ((0, io - 1, 0), (io, io, 1), (io + 1, n - 1, 0)):
            if c0 <= c1:
                mpd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, c0), ttnn.MeshCoordinate(0, c1))] = progs[send]
        ttnn.generic_op(list(tensors) + outs, mpd)

    def pre_norm_pt(self, x, pre_mix, norm_w, h_out, mhc, mix_out, h32_out=None):
        s = self.sink
        self._stream_pt("MODE_PRE_MS", [x, pre_mix, s.h_pre, s.ms_buf], norm_w, h_out, h32_out, mhc, mix_out)
        return h_out

    def post_pre_norm_pt(self, y, res, post, comb_t, pre, norm_w, h_out, mhc, mix_out, h32_out=None, x_out=None, router=None):
        """router = (Wg, partials [1,40,1,384] fp32): also the 40 per-core router partial rows (ROUTER_TRISC)."""
        s = self.sink
        x_out = s.x_mid if x_out is None else x_out
        self._stream_pt("MODE_POST_PRE_MS", [y, res, post, comb_t, pre, x_out, s.h_pre, s.ms_buf], norm_w, h_out, h32_out, mhc, mix_out,
                        router=router)
        return x_out

    def pre_norm(self, x, pre_mix, norm_w, h_out, h32_out=None):
        s = self.sink
        self._stream_ns("MODE_PRE_MS", [x, pre_mix, s.h_pre, s.ms_buf], norm_w, h_out, h32_out)
        return h_out, s.ms_buf

    def post_pre_norm(self, y, res, post, comb_t, pre, norm_w, h_out, h32_out=None, x_out=None):
        s = self.sink
        x_out = s.x_mid if x_out is None else x_out
        self._stream_ns("MODE_POST_PRE_MS", [y, res, post, comb_t, pre, x_out, s.h_pre, s.ms_buf], norm_w, h_out, h32_out)
        return x_out, h_out, s.ms_buf

    def mix(self, mhc, part, proj, mix_out):
        """The mHC mix alone (one core): (pre, post, comb_t) into mix_out."""
        pre, post, comb = mix_out
        rt = ttnn.RuntimeArgs()
        rt[self.mix_xy[0]][self.mix_xy[1]] = [int(part.buffer_address()), int(proj.buffer_address()), int(mhc.scale.buffer_address()),
                                              int(mhc.base.buffer_address()), int(pre.buffer_address()), int(post.buffer_address()),
                                              int(comb.buffer_address()), int(mhc.iters), 80, int(proj.shape[1])]
        ct = self._ct.get("mix")
        if ct is None:
            ct = []
            for t in (part, proj, mhc.scale, mhc.base, pre, post, comb):
                ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            self._ct["mix"] = ct
        prog = ttnn.ProgramDescriptor(kernels=[ttnn.KernelDescriptor(
            kernel_source=K_GLUE, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.core_mix,
            compile_time_args=ct, defines=[("MODE_MIX", "1")], runtime_args=rt, config=ttnn.ReaderConfigDescriptor())],
            semaphores=[], cbs=self.cbs_mix)
        ttnn.generic_op([part, proj, mhc.scale, mhc.base, pre, post, comb], prog)
        return mix_out

    # ---- one decode layer, s = 1 (the A half up to the router scores, and the B tail)
    def layer_a(self, layer, x, pre_mix, attn_fn, h_ffn, sc_out, f_pre_out, have_pre=False):
        """x [1,4,1,5120] layer input, pre_mix [1,4,1,1]. attn_fn(h) -> y [1,1,1,5120] (the layer's attention).
        Writes h_ffn (bf16 B-half input), sc_out (router scores, fp32), f_pre_out (next layer's pre-mix);
        returns x_mid (the sink op's buffer) for the B half; the FFN post/comb mix stays in self.f_mix.
        have_pre: the previous layer's B half already ran post_pre into x (MK_GLUE_XL), so h_pre and the partials
        are in the sink op's buffers."""
        w = layer.w
        s = self.sink
        if self.pt:
            if not have_pre:
                self.pre_norm_pt(x, pre_mix, w["attn_norm"], self.h_attn, layer.hc_attn, self.a_mix)
            a_pre, a_post, a_comb = self.a_mix
            y = attn_fn(self.h_attn)
            x_mid = self.post_pre_norm_pt(y, x, a_post, a_comb, a_pre, w["ffn_norm"], h_ffn, layer.hc_ffn,
                                          (f_pre_out, self.f_mix[1], self.f_mix[2]), h32_out=self.h32,
                                          router=(w["gate_w32"], sc_out) if self.rt else None)
            if not self.rt:
                self.router(w, sc_out)
            return x_mid
        if self.ns:
            if not have_pre:
                self.pre_norm(x, pre_mix, w["attn_norm"], self.h_attn)
            a_pre, a_post, a_comb = self.mix(layer.hc_attn, s.ms_buf, self.project(x, layer.hc_attn), self.a_mix)
            y = attn_fn(self.h_attn)
            x_mid, _, part = self.post_pre_norm(y, x, a_post, a_comb, a_pre, w["ffn_norm"], h_ffn, self.h32)
            self.mix(layer.hc_ffn, part, self.project(x_mid, layer.hc_ffn), (f_pre_out, self.f_mix[1], self.f_mix[2]))
            self.router(w, sc_out)
            return x_mid
        h_pre, part = (s.h_pre, s.ms_buf) if have_pre else self.pre(x, pre_mix)
        proj = self.project(x, layer.hc_attn)
        a_pre, a_post, a_comb, h = self.mix_norm(layer.hc_attn, part, proj, h_pre, w["attn_norm"], self.a_mix, self.h_attn)
        y = attn_fn(h)
        x_mid, h_pre, part = self.post_pre(y, x, a_post, a_comb, a_pre)
        proj = self.project(x_mid, layer.hc_ffn)
        self.mix_norm(layer.hc_ffn, part, proj, h_pre, w["ffn_norm"], (f_pre_out, self.f_mix[1], self.f_mix[2]), h_ffn, self.h32)
        self.router(w, sc_out)
        return x_mid

    def router(self, w, sc_out):
        """Router scores x @ Wg in fp32 from self.h32. Matches MoE.scores exact tf32 matmul when ks == 1."""
        ks = int(sc_out.shape[1])
        if ks == 1:
            sc = ttnn.matmul(self.h32, w["gate_w32"], compute_kernel_config=CK)
            ttnn.copy(sc, sc_out)
            ttnn.deallocate(sc)
            return
        key = ("gate", id(w["gate_w32"]), ks)
        wv = self._fnv.get(key)
        if wv is None:
            wv = self._fnv[key] = ttnn.experimental.view(w["gate_w32"], [1, ks, D // ks, 384])
        ttnn.matmul(ttnn.experimental.view(self.h32, [1, ks, 1, D // ks]), wv, compute_kernel_config=CK, optional_output_tensor=sc_out)


class TapFold:
    """Host end of the folded score tap: one 61,440 B socket page per layer (40 cores x 12 tiles x row 0) from the hub
    core of the IO chip; read() returns the 384 summed router scores (the reduction the cards no longer do).
    Also owns a lightweight `multi_only` ScoreTap on CORE_M=(1, 1) so multi-row DSpark verify (`s <= 8`) gets the
    same 1-page PCIe D2H router tap + CQ1 L+1 lookahead prefetch (`vpred_on`) when `glue_tapfold` is active."""

    def __init__(self, dev, n_cores=40):
        import torch
        n = int(dev.get_num_devices())
        self.io = 1 if n > 1 else 0                                   # score_tap.py's IO chip (PCIe attached)
        self.n_cores, self.page = n_cores, n_cores * 1536
        from score_tap import ScoreTap, fifo_pages
        self.sock = ttnn.D2HSocket(dev, ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, self.io), ttnn.CoreCoord(0, 5)),
                                   fifo_pages(self.page) * self.page)
        self.sock.set_page_size(self.page)
        self.cfg = int(self.sock.get_config_buffer_address())
        self.buf = torch.zeros(n_cores * 384, dtype=torch.float32)
        self.ks_on = None                                             # router_ks (MK_ROUTER_KS) is not in play here
        self._mtap = ScoreTap(dev, ks=1, multi_only=True)

    @property
    def vpred_on(self):
        return self._mtap.vpred_on

    @vpred_on.setter
    def vpred_on(self, val):
        self._mtap.vpred_on = bool(val)

    @property
    def vpred_active(self):
        return self._mtap.vpred_active

    @vpred_active.setter
    def vpred_active(self, val):
        self._mtap.vpred_active = bool(val)

    @property
    def _next_pred(self):
        return self._mtap._next_pred

    @_next_pred.setter
    def _next_pred(self, val):
        self._mtap._next_pred = val

    @property
    def _armed_vpred(self):
        return self._mtap._armed_vpred

    @_armed_vpred.setter
    def _armed_vpred(self, val):
        self._mtap._armed_vpred = bool(val)

    def _set_pred(self, sc, pred_layer: int, pred_t):
        self._mtap._set_pred(sc, pred_layer, pred_t)

    def _clear_pred(self):
        self._mtap._clear_pred()

    def attach_mx(self, mx, biases):
        self._mtap.attach_mx(mx, biases)

    def run_multi(self, sc, s: int):
        self._mtap.run_multi(sc, s)

    def read_multi(self, s: int):
        return self._mtap.read_multi(s)

    def run(self, sc):
        """The fused FFN launch already sent this layer's page: nothing to launch."""
        return None

    def read(self):
        self.sock.read_tensor(self.buf)
        return self.buf.view(self.n_cores, 384).double().sum(0).float()


class RowNorm:
    """MK_ROWNORM: rms_norm of one bf16 row [1,1,1,W] (W = 128 .. 2560, W/32 even) over W/32 data-movement RISCs on
    W/64 cores plus a hub core (kernels/mhc_glue.cpp MODE_ROWNORM), instead of the stock one-core rms_norm. Whole output
    tiles: row 0 the result, rows 1..31 zero (the output is a fresh allocation; its padding must not be stale memory)."""

    def __init__(self, dev):
        self.dev = dev
        self.hub = (0, 5)
        pk = lambda c: (lambda v: int(v.x) | (int(v.y) << 16))(dev.worker_core_from_logical_core(ttnn.CoreCoord(*c)))
        self.hub_xy = pk(self.hub)
        self.core_hub = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*self.hub), ttnn.CoreCoord(*self.hub))])
        self._xy = {}
        self._ct = {}

    @staticmethod
    def fits_width(x, w: int) -> bool:
        if len(x.shape) != 4 or x.shape[1] != 1 or not (1 <= int(x.shape[2]) <= 8) or x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
            return False
        if x.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            return False
        if w <= 2560:
            return w % 64 == 0 and w >= 128
        return int(x.shape[2]) > 1 and w <= 5120 and w % 128 == 0

    @staticmethod
    def fits(x):
        return RowNorm.fits_width(x, int(x.shape[3]))

    def __call__(self, x, weight, out=None, t_off: int = 0, w_cols: int = None, cos=None, sin=None):
        s_rows = int(x.shape[2])
        w = int(w_cols) if w_cols is not None else int(x.shape[3])
        kt = 1 if w <= 2560 else 2
        nw = w // (32 * kt)
        nc = nw // 2
        rope_fused = cos is not None and sin is not None and kt == 1
        meta_key = (nc, rope_fused)
        meta = self._xy.get(meta_key)
        if meta is None:
            coords = [(c % 8, c // 8) for c in range(nc)]
            cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy)) for cx, cy in coords])
            allc = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy)) for cx, cy in coords + [self.hub]])
            pk = lambda c: (lambda v: int(v.x) | (int(v.y) << 16))(self.dev.worker_core_from_logical_core(ttnn.CoreCoord(*c)))
            xy = [pk(c) for c in coords]
            cb = lambda i, cr, n: ttnn.CBDescriptor(total_size=n * PAGE16, core_ranges=cr, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=PAGE16)])
            sems = [
                ttnn.SemaphoreDescriptor(id=0, core_ranges=self.core_hub, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_ranges=cores, initial_value=0),
                ttnn.SemaphoreDescriptor(id=2, core_ranges=cores, initial_value=0),
            ]
            n_cb = 4 if rope_fused else 3
            cbs = [cb(0, allc, n_cb), cb(1, allc, n_cb), cb(2, allc, 2)]
            meta = self._xy[meta_key] = (coords, cores, xy, sems, cbs)
        coords, cores, xy, sems, cbs = meta
        if out is None:
            out_shape = ttnn.Shape([int(x.shape[0]), int(x.shape[1]), s_rows, w])
            out = ttnn.allocate_tensor_on_device(out_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, x.memory_config())
        key = (
            str(x.memory_config()),
            str(weight.memory_config()),
            str(out.memory_config()),
            str(cos.memory_config()) if rope_fused else None,
        )
        ct = self._ct.get(key)
        if ct is None:
            ct = []
            for t in ((x, weight, out, cos, sin) if rope_fused else (x, weight, out)):
                ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            self._ct[key] = ct
        rt, rt_h = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        xa, wa, oa = int(x.buffer_address()), int(weight.buffer_address()), int(out.buffer_address())
        extra_rt = [int(cos.buffer_address()), int(sin.buffer_address()), nw - 2] if rope_fused else []
        for cid, (cx, cy) in enumerate(coords):
            rt[cx][cy] = [xa, wa, oa, cid, self.hub_xy, s_rows, kt, int(t_off)] + extra_rt
        import struct
        inv_n = struct.unpack("<I", struct.pack("<f", 1.0 / w))[0]
        rt_h[self.hub[0]][self.hub[1]] = [nw, nc, inv_n, s_rows] + xy
        wdefs = [("MODE_ROWNORM", "1"), ("FAST_CLZ", "1")] + ([("ROPE_FUSED", "1")] if rope_fused else [])
        kd = lambda cr, ct_a, defs, r, cfg: ttnn.KernelDescriptor(
            kernel_source=K_GLUE, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cr,
            compile_time_args=ct_a, defines=defs, runtime_args=r, config=cfg)
        prog = ttnn.ProgramDescriptor(kernels=[
            kd(cores, ct, wdefs, rt, ttnn.ReaderConfigDescriptor()),
            kd(cores, ct, wdefs + [("IS_WRITER", "1")], rt, ttnn.WriterConfigDescriptor()),
            kd(self.core_hub, [], [("MODE_ROWNORM", "1"), ("FAST_CLZ", "1"), ("IS_HUB", "1")], rt_h, ttnn.ReaderConfigDescriptor()),
        ], semaphores=sems, cbs=cbs)
        tensors = [x, weight, out, cos, sin] if rope_fused else [x, weight, out]
        ttnn.generic_op(tensors, prog)
        return out
