"""N-split matvec for one row (mk/kernels/matvec/mv_n.cpp): replaces stock ttnn.matmul where x is [1,1,1,K*32].

Outputs land in persistent zero-filled tile tensors, one per call site, so rows other than row 0 stay defined and every
address is fixed before any trace capture.
"""
import os
import torch
import ttnn

_HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "mk", "kernels", "matvec", "mv_n.cpp")
CB_X, CB_W, CB_O = 0, 3, 11
RING_PAGES = 64


class MvOp:
    def __init__(self, dev):
        self.dev = dev
        self.coords = [(x, y) for y in range(8) for x in range(8)]
        self.outs = {}
        self.rep = ttnn.ReplicateTensorToMesh(dev)

    def out(self, tag, jt, dtype):
        t = self.outs.get((tag, jt, dtype))
        if t is None:
            t = self.outs[(tag, jt, dtype)] = ttnn.from_torch(torch.zeros(1, 1, 1, jt * 32), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                                                              device=self.dev, mesh_mapper=self.rep)
        return t

    def run(self, x, W, y):
        K, Jt = int(W.shape[2]) // 32, int(W.shape[3]) // 32
        assert int(x.shape[3]) == K * 32 and int(y.shape[3]) == Jt * 32, (x.shape, W.shape, y.shape)
        outpg = 128 if y.dtype == ttnn.float32 else 64
        n = min(len(self.coords), Jt)
        q, r = divmod(Jt, n)
        rows, j = [], 0
        for i in range(n):
            nj = q + (1 if i < r else 0)
            rows.append((self.coords[i], j, nj))
            j += nj
        args = [int(x.buffer_address()), int(W.buffer_address()), int(y.buffer_address()), K, Jt]
        groups = {0: [c for c in rows if c[0][1] % 2 == 0], 1: [c for c in rows if c[0][1] % 2 == 1]}

        def crs(rs):
            return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c[0]), ttnn.CoreCoord(*c[0])) for c in rs])

        def rt(rs):
            a = ttnn.RuntimeArgs()
            for (cx, cy), j0, nj in rs:
                a[cx][cy] = args + [j0, nj, min(nj, 4), outpg]
            return a

        ct = (list(ttnn.TensorAccessorArgs(x).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(W).get_compile_time_args())
              + list(ttnn.TensorAccessorArgs(y).get_compile_time_args()))
        src = ttnn.KernelDescriptor.SourceType.FILE_PATH
        ks = []
        for noc, rs in groups.items():
            if not rs:
                continue
            read, write = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1) if noc == 0 else (ttnn.NOC.NOC_1, ttnn.NOC.NOC_0)
            ks.append(ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=src, core_ranges=crs(rs), compile_time_args=ct, defines=[],
                                            runtime_args=rt(rs), config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=read)))
            ks.append(ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=src, core_ranges=crs(rs), compile_time_args=ct, defines=[],
                                            runtime_args=rt(rs), config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=write)))
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False)
        ks.append(ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=src, core_ranges=crs(rows), compile_time_args=[], defines=[],
                                        runtime_args=rt(rows), config=cc))

        def cb(i, total, page, dt, tile):
            return ttnn.CBDescriptor(total_size=total, core_ranges=crs(rows), format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page, tile=ttnn.TileDescriptor(ttnn.Tile(list(tile))))])

        cbs = [cb(CB_X, K * 64, 64, ttnn.bfloat16, (1, 32)), cb(CB_W, RING_PAGES * 2048, 2048, ttnn.bfloat16, (32, 32)),
               cb(CB_O, 8 * outpg, outpg, ttnn.float32 if outpg == 128 else ttnn.bfloat16, (1, 32))]
        ttnn.generic_op([x, W, y], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
        return y
