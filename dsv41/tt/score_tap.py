"""Router scores over the D2H socket: replaces a blocking read of all 8 chips per layer with one PCIe page per layer."""
import os
import torch
import ttnn

_HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL = os.path.join(os.path.dirname(_HERE), "kernels", "score_tap.cpp")
COORD, CORE = 1, (2, 0)    # the IO chip and core of the c04 plan, a PCIe-attached chip
CORE_M, MAX_M = (1, 1), 8  # dedicated non-MX core on chip 1 for multi-row verify router tap (s <= 8)
TILES, PAGE = 12, 12 * 128
PAGE_M = 2 * MAX_M * PAGE  # rows 0..7: exact layer L scores; rows 8..14: predicted layer L+1 scores; row 15[0]: L+1 tag


def fifo_pages(page):
    """D2H socket FIFO depth in pages: 64 for small pages, 8 above 4 KB (the hugepage auxiliary region is 2.1 MB and is
    shared by every socket of the process)."""
    return 64 if page <= 4096 else 8


class ScoreTap:
    def __init__(self, dev, ks=1, multi_only=False):
        """ks > 1 (MK_ROUTER_KS): the scores arrive as ks K-split partial rows [1,ks,1,384]; one page carries all of them
        and read() returns their sum (the reduction the device no longer does)."""
        self.dev, self.ks = dev, ks
        # unit probe of router_ks (MK_ROUTER_KS) only: the glue_router's 40 rows are its own unit (probe model.glue.rt_on)
        self.ks_on = True if ks > 1 and int(os.environ.get("MK_ROUTER_KS", "0") or 0) > 1 else None
        self.tiles, self.page = TILES * ks, PAGE * ks
        self.coord = ttnn.MeshCoordinate(0, COORD)
        self.core = ttnn.CoreCoord(*CORE)
        if not multi_only:
            # FIFO depth: the host drains one page per layer before the next is sent, so a few pages suffice; 64 pages of a
            # ks=40 page (3.9 MB) overflow the 2.1 MB hugepage auxiliary region (TT_FATAL at socket creation)
            self.sock = ttnn.D2HSocket(dev, ttnn.MeshCoreCoord(self.coord, self.core), fifo_pages(self.page) * self.page)
            self.sock.set_page_size(self.page)
            self.cfg = int(self.sock.get_config_buffer_address())
            self.buf = torch.zeros(384 * ks, dtype=torch.float32)
        else:
            self.sock, self.cfg, self.buf = None, 0, None

        # Dedicated multi-row socket (1 <= s <= 8) for Layer.decode_multi / SpecDecoder.verify + optional CQ1 L+1 lookahead
        self.vpred_on = os.environ.get("MK_MX_VPRED", "0") == "1"
        self.vpred_active = self.vpred_on
        self.page_rows_m = (2 * MAX_M) if self.vpred_on else MAX_M
        self.page_m = self.page_rows_m * PAGE
        self.core_m = ttnn.CoreCoord(*CORE_M)
        self.crs_m = ttnn.CoreRangeSet([ttnn.CoreRange(self.core_m, self.core_m)])
        self.sock_m = ttnn.D2HSocket(dev, ttnn.MeshCoreCoord(self.coord, self.core_m), fifo_pages(self.page_m) * self.page_m)
        self.sock_m.set_page_size(self.page_m)
        self.cfg_m = int(self.sock_m.get_config_buffer_address())
        self.buf_m = torch.zeros(self.page_rows_m * 384, dtype=torch.float32)
        self.cb_m = ttnn.CBDescriptor(
            total_size=self.page_m,
            core_ranges=self.crs_m,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=self.page_m)],
        )
        self._ct_m = None
        self._emit_sc_addr = 0
        self._emit_pred_layer = 0
        self._emit_pred_t = None
        self._next_pred = None
        self._armed_vpred = False
        self.mx = None
        self.biases = None

    def _set_pred(self, sc, pred_layer: int, pred_t):
        self._emit_sc_addr = int(sc.buffer_address())
        self._emit_pred_layer = int(pred_layer)
        self._emit_pred_t = pred_t

    def _clear_pred(self):
        self._emit_sc_addr = 0
        self._emit_pred_layer = 0
        self._emit_pred_t = None

    def attach_mx(self, mx, biases):
        self.mx = mx
        self.biases = biases
        mx._tap_ref = self

    def run(self, sc):
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.core, self.core)])
        rt = ttnn.RuntimeArgs()
        rt[CORE[0]][CORE[1]] = [int(sc.buffer_address()), self.cfg, self.tiles]
        k = ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                  compile_time_args=list(ttnn.TensorAccessorArgs(sc).get_compile_time_args()), defines=[], runtime_args=rt,
                                  config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0))
        cb = ttnn.CBDescriptor(total_size=self.page, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=self.page)])
        mpd = ttnn.MeshProgramDescriptor()
        mpd[ttnn.MeshCoordinateRange(self.coord, self.coord)] = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])
        ttnn.generic_op([sc, sc], mpd)

    def run_multi(self, sc, s: int):
        assert 1 <= s <= MAX_M, s
        if self._ct_m is None:
            self._ct_m = list(ttnn.TensorAccessorArgs(sc).get_compile_time_args())
        sc_addr = int(sc.buffer_address())
        if s <= 7 and self.vpred_on and self._emit_pred_t is not None and self._emit_sc_addr == sc_addr:
            pred_l = int(self._emit_pred_layer)
            pred_t = self._emit_pred_t
        else:
            pred_l = 0
            pred_t = sc
        self._clear_pred()
        pred_addr = int(pred_t.buffer_address()) if pred_l > 0 else 0
        rt = ttnn.RuntimeArgs()
        rt[CORE_M[0]][CORE_M[1]] = [sc_addr, self.cfg_m, TILES, int(s), pred_addr, pred_l, self.page_rows_m]
        k = ttnn.KernelDescriptor(
            kernel_source=KERNEL,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs_m,
            compile_time_args=self._ct_m,
            defines=[("MULTI_ROWS", "1")],
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        mpd = ttnn.MeshProgramDescriptor()
        mpd[ttnn.MeshCoordinateRange(self.coord, self.coord)] = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[self.cb_m])
        ttnn.generic_op([sc, pred_t], mpd)

    def read_multi(self, s: int):
        if self._armed_vpred and self._next_pred is not None and self.vpred_active and self.mx is not None:
            p_layer, p_scores = self._next_pred
            self._next_pred = None
            self._armed_vpred = False
            self.mx.vpred_prefetch(p_layer, p_scores[:s], self.biases[p_layer])
        else:
            self._next_pred = None
            self._armed_vpred = False
        self.sock_m.read_tensor(self.buf_m)
        if self.page_rows_m >= 2 * MAX_M:
            pred_l = int(self.buf_m.view(torch.int32)[15 * 384].item())
            if pred_l > 0 and s <= 7 and self.vpred_active and self.mx is not None:
                self._next_pred = (pred_l, self.buf_m.view(2 * MAX_M, 384)[MAX_M : MAX_M + s].clone())
        return self.buf_m.view(self.page_rows_m, 384)[:s]

    def read(self):
        self.sock.read_tensor(self.buf)
        if self.ks == 1:
            return self.buf
        return self.buf.view(self.ks, 384).double().sum(0).float()
