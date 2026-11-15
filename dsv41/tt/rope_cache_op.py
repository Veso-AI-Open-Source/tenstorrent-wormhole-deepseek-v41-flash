"""Fast s=1 decode wrappers for kernels/rope_cache.cpp:
  - rope_1(x, cos, sin, inverse=False): in-place RoPE rotation of last 64 dims of x [1, H, 1, D] (1 launch vs 4-5).
  - rope_reshape_q1(q, cos, sin) / rope_reshape_o1(pv, cos, sin): fused reshape ([1,1,1,4096] <-> [1,8,1,512]) + RoPE.
  - cache_write_1(cache, row, pos_buf, slot_idx, cos=None, sin=None): in-place single-row write with optional fused RoPE.
  - attn_softmax_1(sc_raw, sink1, pos_buf, mode_slot): in-place scale + mask + sink + softmax on [1, 8, 1, k].
  - tilize_row0_1(rm_src, tile_dst, pre_dst=None): 64-worker tilizer from ROW_MAJOR [1,1,1,D] -> TILE [1,HC,1,D].
  - untilize_row0_1(tile_src, rm_dst): 64-worker untilizer from TILE [1,1,1,D] -> ROW_MAJOR [1,1,1,D].
"""
import os
import ttnn
import mesh as _mesh

_HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL = os.path.join(os.path.dirname(_HERE), "kernels", "rope_cache.cpp")
if not os.path.exists(KERNEL):
    KERNEL = os.path.join(os.environ.get("DSV41_ROOT", os.path.dirname(_HERE)), "kernels", "rope_cache.cpp")

PAGE = 2048
_GRID_CACHE = {}
_DEV_BUFS = {}


def _grid(n_cores: int):
    if n_cores not in _GRID_CACHE:
        if n_cores <= 8:
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(n_cores - 1, 0))])
            coords = [(x, 0) for x in range(n_cores)]
        else:
            rows = n_cores // 8
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, rows - 1))])
            coords = [(x, y) for y in range(rows) for x in range(8)]
        cb6 = [
            ttnn.CBDescriptor(
                total_size=6 * PAGE,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE)],
            )
        ]
        cb9_both = [
            ttnn.CBDescriptor(
                total_size=9 * PAGE,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=PAGE)],
            )
            for i in (0, 1)
        ]
        cb_sm = [
            ttnn.CBDescriptor(
                total_size=38 * PAGE,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE)],
            ),
            ttnn.CBDescriptor(
                total_size=2 * PAGE,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=PAGE)],
            ),
        ]
        _GRID_CACHE[n_cores] = (crs, coords, cb6, cb9_both, cb_sm)
    return _GRID_CACHE[n_cores]


def _dev_bufs(dev, s: int = 1):
    ep = _mesh.MESH_EPOCH
    did = ep if s == 1 else (ep, int(s))
    if did not in _DEV_BUFS:
        import torch
        rep = ttnn.ReplicateTensorToMesh(dev)
        _DEV_BUFS[did] = (
            ttnn.from_torch(torch.zeros(1, 8, int(s), 512), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=rep),
            ttnn.from_torch(torch.zeros(1, 1, int(s), 4096), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=rep),
            ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, s, 16160]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            if s <= 8
            else None,
        )
        if 1 < s <= 8 and getattr(_mesh, "ATTN_AR_FOLD", None):
            widths = (1024, 2048, 4096, 5120, 8192) if s == 6 else (4096, 5120, 8192)
            for w in widths:
                fc = -(-(s * (w // 32)) // 32)
                _fold_buf(dev, (1, 1, 32, fc * 32), ttnn.bfloat16)
                _fold_buf(dev, (1, 1, s, w), ttnn.bfloat16)
        if s == 1:
            for w in (1024, 2048, 4096, 8192):
                _idx_sc_buf(dev, 1, w)
        elif s == 6:
            _pool_buf(dev, 3)
            _hc_s4_buf(dev, 6)
            _swi_buf(dev, 6)
            _fa6_buf(dev)
            for w in (1024, 2048, 4096, 8192):
                _idx_sc_buf(dev, 6, w)
    return _DEV_BUFS[did]


def rope_1(x, cos, sin, inverse: bool = False):
    """In-place s<=32 RoPE on the last 64 dims (2 tiles) of each head in x [1, H, s, D]."""
    h = int(x.shape[1])
    s_rows = int(x.shape[2])
    wt = int(x.shape[3]) // 32
    crs, coords, cb6, _, _ = _grid(h)
    inv_s = (1 if inverse else 0) | (s_rows << 1)
    base_args = [int(x.buffer_address()), int(cos.buffer_address()), int(sin.buffer_address()), wt, inv_s]
    rt = ttnn.RuntimeArgs()
    for cid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base_args + [cid]
    ct = (
        list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(cos).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(sin).get_compile_time_args())
    )
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            )
        ],
        semaphores=[],
        cbs=cb6,
    )
    ttnn.generic_op([x, cos, sin], prog)
    return x


def _rope_copy(src, cos, sin, dst, inverse: bool, rows=None):
    """rows: None (page copy), "q" (flat -> heads-as-rows [1,1,8,512]), "o" (heads-as-rows -> flat)."""
    crs, coords, _, cb9_both, _ = _grid(32)
    extra = [] if rows is None else [("ROWS_Q" if rows == "q" else "ROWS_O", "1")]
    if src.dtype == ttnn.float32:
        extra.append(("SRC_F32", "1"))
    s_rows = int(src.shape[2])
    inv_s = (1 if inverse else 0) | (s_rows << 1)
    base_args = [
        int(src.buffer_address()),
        int(cos.buffer_address()),
        int(sin.buffer_address()),
        int(dst.buffer_address()),
        inv_s,
    ]
    rt = ttnn.RuntimeArgs()
    for cid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base_args + [cid]
    ct = (
        list(ttnn.TensorAccessorArgs(src).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(cos).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(sin).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(dst).get_compile_time_args())
    )
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=[("MODE_ROPE_COPY", "1")] + extra,
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=[("MODE_ROPE_COPY", "1"), ("IS_WRITER", "1")] + extra,
                runtime_args=rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ],
        semaphores=[],
        cbs=cb9_both,
    )
    ttnn.generic_op([src, cos, sin, dst], prog)
    return dst


_ROWS = {}


def _rows_buf(dev, k: int, dtype=ttnn.bfloat16):
    key = (_mesh.MESH_EPOCH, int(k), str(dtype))
    if key not in _ROWS:
        import torch
        _ROWS[key] = ttnn.from_torch(torch.zeros(1, 1, 8, int(k)), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev,
                                     mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
    return _ROWS[key]


def rope_rows_q1(dev, q, cos, sin):
    """s=1: q [1,1,1,4096] -> heads-as-rows [1,1,8,512] (persistent, padding rows zero) + forward RoPE."""
    return _rope_copy(q, cos, sin, _rows_buf(dev, 512), False, rows="q")


def rope_rows_o1(dev, pv, cos, sin):
    """s=1: heads-as-rows pv [1,1,8,512] -> [1,1,1,4096] + inverse RoPE."""
    _, o1_buf, _ = _dev_bufs(dev, 1)
    return _rope_copy(pv, cos, sin, o1_buf, True, rows="o")


def p32_rows_buf(dev, k: int):
    """Persistent zero-initialised fp32 [1,1,8,k] probability buffer (heads as rows)."""
    return _rows_buf(dev, k, ttnn.float32)


def rope_reshape_q1(dev, q, cos, sin):
    """Fused s<=32 reshape([1,1,s,4096] -> [1,8,s,512]) + forward RoPE."""
    q8_buf, _, _ = _dev_bufs(dev, int(q.shape[2]))
    return _rope_copy(q, cos, sin, q8_buf, False)


def rope_reshape_o1(dev, pv, cos, sin):
    """Fused s<=32 inverse RoPE + reshape([1,8,s,512] -> [1,1,s,4096])."""
    _, o1_buf, _ = _dev_bufs(dev, int(pv.shape[2]))
    return _rope_copy(pv, cos, sin, o1_buf, True)


def tilize_row0_1(rm_src, tile_dst, pre_dst=None):
    """Fused 64-worker tilizer from 1-page ROW_MAJOR [1,1,1,D] -> TILE [1,HC,1,D] (+ optional pre0)."""
    crs, coords, _, cb9_both, _ = _grid(32)
    n_tiles = int(tile_dst.shape[3]) // 32
    hc = int(tile_dst.shape[1])
    pre_addr = int(pre_dst.buffer_address()) if pre_dst is not None else 0
    base_args = [
        int(rm_src.buffer_address()),
        int(tile_dst.buffer_address()),
        pre_addr,
        n_tiles,
        hc,
    ]
    rt = ttnn.RuntimeArgs()
    for cid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base_args + [cid]
    ct = (
        list(ttnn.TensorAccessorArgs(rm_src).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(tile_dst).get_compile_time_args())
    )
    tensors = [rm_src, tile_dst]
    if pre_dst is not None:
        tensors.append(pre_dst)
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=[("MODE_TILIZE_ROW0", "1")],
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=[("MODE_TILIZE_ROW0", "1"), ("IS_WRITER", "1")],
                runtime_args=rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ],
        semaphores=[],
        cbs=cb9_both,
    )
    ttnn.generic_op(tensors, prog)
    return tile_dst


_UNTILIZE_CACHE = {}


def _pack_row_xy(dev, s_rows: int):
    row_packs = []
    for r in range(int(s_rows)):
        row_xy = []
        for p in range(8):
            v = dev.worker_core_from_logical_core(ttnn.CoreCoord(p, r))
            row_xy.append((int(v.x) & 0xFF) | ((int(v.y) & 0xFF) << 8))
        row_packs.append([row_xy[2 * k] | (row_xy[2 * k + 1] << 16) for k in range(4)])
    return row_packs


def untilize_head_1(dev, lg_tile, s_rows: int = None):
    """Fused 128-worker untilizer of rows 0..s_rows-1 from TILE [1,1,s,16160] -> ROW_MAJOR [1,1,s_rows,16160]."""
    if s_rows is None:
        s_rows = int(lg_tile.shape[2])
    _, _, lg_rm = _dev_bufs(dev, s_rows)
    crs, coords, _, cb9_both, _ = _grid(64)
    n_tiles = int(lg_tile.shape[3]) // 32
    nt_pack = n_tiles | (int(s_rows) << 16)
    base_args = [
        int(lg_tile.buffer_address()),
        int(lg_rm.buffer_address()),
        nt_pack,
    ]
    rt = ttnn.RuntimeArgs()
    for cid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base_args + [cid]
    ckey = (_mesh.MESH_EPOCH, str(lg_tile.memory_config()), str(lg_rm.memory_config()))
    ct = _UNTILIZE_CACHE.get(ckey)
    if ct is None:
        ct = (
            list(ttnn.TensorAccessorArgs(lg_tile).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(lg_rm).get_compile_time_args())
        )
        _UNTILIZE_CACHE[ckey] = ct
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=[("MODE_UNTILIZE_ROW0", "1")],
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=[("MODE_UNTILIZE_ROW0", "1"), ("IS_WRITER", "1")],
                runtime_args=rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ],
        semaphores=[],
        cbs=cb9_both,
    )
    ttnn.generic_op([lg_tile, lg_rm], prog)
    return lg_rm


def _cache_write_cores(wt: int) -> int:
    if wt >= 64:
        return 64
    return wt if wt <= 8 else (wt // 8) * 8


def cache_write_1(cache, row, pos_buf, slot_idx: int, cos=None, sin=None):
    """In-place s=1 cache row write: cache[0, 0, pos_buf[slot_idx], :] = row[0, 0, 0, :], with optional fused RoPE."""
    max_rows = int(cache.shape[2])
    wt = int(cache.shape[3]) // 32
    n_cores = _cache_write_cores(wt)
    crs, coords, cb6, _, _ = _grid(n_cores)
    cos_addr = int(cos.buffer_address()) if cos is not None else 0
    sin_addr = int(sin.buffer_address()) if sin is not None else 0
    base_args = [
        int(cache.buffer_address()),
        int(row.buffer_address()),
        int(pos_buf.buffer_address()),
        int(slot_idx),
        max_rows,
        wt,
        cos_addr,
        sin_addr,
        n_cores,
    ]
    rt = ttnn.RuntimeArgs()
    for cid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base_args + [cid]
    ct = (
        list(ttnn.TensorAccessorArgs(cache).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(row).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(pos_buf).get_compile_time_args())
    )
    tensors = [cache, row, pos_buf]
    if cos is not None and sin is not None:
        tensors.extend([cos, sin])
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=[("MODE_CACHE_WRITE", "1")],
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            )
        ],
        semaphores=[],
        cbs=cb6,
    )
    ttnn.generic_op(tensors, prog)
    return cache


def cache_write_multi(cache, row, start_idx: int, s_rows: int = 1, is_ring: bool = False, cos=None, sin=None, src_row: int = 0):
    """In-place multi-row cache write: cache[0, 0, j, :] = row[0, 0, src_row + r, :] for r in 0..s_rows-1, with optional fused RoPE."""
    if s_rows <= 0:
        return cache
    max_rows = int(cache.shape[2])
    wt = int(cache.shape[3]) // 32
    n_cores = _cache_write_cores(wt)
    crs, coords, cb6, _, _ = _grid(n_cores)
    cos_addr = int(cos.buffer_address()) if cos is not None else 0
    sin_addr = int(sin.buffer_address()) if sin is not None else 0
    packed = (
        (int(start_idx) & 0xFFFF)
        | ((int(s_rows) & 0xFF) << 16)
        | ((1 if is_ring else 0) << 24)
        | ((int(src_row) & 0x3F) << 25)
    )
    base_args = [
        int(cache.buffer_address()),
        int(row.buffer_address()),
        0,
        packed,
        max_rows,
        wt,
        cos_addr,
        sin_addr,
        n_cores,
    ]
    rt = ttnn.RuntimeArgs()
    for cid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base_args + [cid]
    row_ct = list(ttnn.TensorAccessorArgs(row).get_compile_time_args())
    ct = list(ttnn.TensorAccessorArgs(cache).get_compile_time_args()) + row_ct + row_ct
    tensors = [cache, row]
    if cos is not None and sin is not None:
        tensors.extend([cos, sin])
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=[("MODE_CACHE_WRITE", "1")],
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            )
        ],
        semaphores=[],
        cbs=cb6,
    )
    ttnn.generic_op(tensors, prog)
    return cache


_CB_SM = {}
SM_FAST = os.environ.get("MK_ATTN_SMFAST", "0") == "1"      # cached-value softmax loops (same numerics, ~3x fewer ops)


_P32 = {}


def p32_buf(dev, k: int):
    """Persistent zero-initialised fp32 [1,8,1,k] probability buffer (one per width, shared by every layer like q8_buf)."""
    key = (_mesh.MESH_EPOCH, int(k))
    if key not in _P32:
        import torch
        _P32[key] = ttnn.from_torch(torch.zeros(1, 8, 1, int(k)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
    return _P32[key]


SPLIT4 = os.environ.get("MK_ATTN_SPLIT4", "0") == "1"     # several cores per head, max/sum combined over semaphores
NPART = int(os.environ.get("MK_ATTN_NPART", "4"))         # cores per head when split (4 or 8)
_HUBXY = {}


def attn_softmax_1(sc_raw, sink1, pos_buf, mode_slot: int, mask=None, out=None, rows=False):
    """Fused s=1 scale (512^-0.5) + causal/reach mask + sink logit + softmax in-place on sc_raw [1, 8, 1, k].
    mask: optional additive selection mask [1,1,1,k-128] (0 keep / -1e9 drop) over the compressed part (sparse top-k layers);
    k <= 128 + 1024 (36 score tiles per head in L1)."""
    kt = int(sc_raw.shape[3]) // 32
    assert kt <= 36, f"attn_softmax_1 holds at most 36 score tiles per head, got {kt}"
    split = SPLIT4
    npart = NPART if split else 1
    assert npart in (1, 4, 8), npart
    crs, coords, _, _, cb_sm = _grid(8 * npart)
    defines = [("MODE_ATTN_SOFTMAX", "1")]
    if split:
        defines += [("SPLIT4", "1"), ("NPART", f"{npart}u")]
    if mask is not None:
        assert int(mask.shape[3]) >= (kt - 4) * 32, (tuple(mask.shape), kt)
        defines.append(("ATTN_MASKED", "1"))
    if SM_FAST or out is not None or rows or split:
        defines.append(("SM_FAST", "1"))
    if rows:                                               # scores [1,1,8,k]: head h = row h of every tile
        assert int(sc_raw.shape[1]) == 1 and int(sc_raw.shape[2]) == 8, tuple(sc_raw.shape)
        defines.append(("ROWS", "1"))
    if out is not None:                                    # fp32 probabilities into `out` (p32_buf), not in place
        assert out.dtype == ttnn.float32 and int(out.shape[3]) == int(sc_raw.shape[3]), (out.dtype, tuple(out.shape))
        defines.append(("P_F32", "1"))
    pages = (70 if mask is not None else 38) + (6 if out is not None else 3 if (SM_FAST or rows or split) else 0)
    wpages = 3 if out is not None else 2
    if (pages, wpages, npart) != (38, 2, 1):
        if (pages, wpages, npart) not in _CB_SM:
            _CB_SM[(pages, wpages, npart)] = [
                ttnn.CBDescriptor(total_size=pages * PAGE, core_ranges=crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE)]),
                ttnn.CBDescriptor(total_size=wpages * PAGE, core_ranges=crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=PAGE)]),
            ]
        cb_sm = _CB_SM[(pages, wpages, npart)]
    base_args = [
        int(sc_raw.buffer_address()),
        int(sink1.buffer_address()),
        int(pos_buf.buffer_address()),
        kt,
        int(mode_slot),
        int(mask.buffer_address()) if mask is not None else 0,
    ]
    rt = ttnn.RuntimeArgs()
    if split:
        dev = sc_raw.device()
        ep = _mesh.MESH_EPOCH
        if ep not in _HUBXY:
            pk = lambda x, y: (lambda v: int(v.x) | (int(v.y) << 16))(dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y)))
            _HUBXY[ep] = {(x, y): pk(x, y) for x in range(8) for y in range(8)}
        xy = _HUBXY[ep]
    for cid, (cx, cy) in enumerate(coords):
        if split:                                          # core (h, part): h = x, part = y; hub = (h, 0)
            rt[cx][cy] = base_args + [cx, int(out.buffer_address()) if out is not None else 0, cy, xy[(cx, 0)]] + \
                         [xy[(cx, j)] for j in range(1, npart)]
        else:
            rt[cx][cy] = base_args + [cid] + ([int(out.buffer_address())] if out is not None else [])
    ct = (
        list(ttnn.TensorAccessorArgs(sc_raw).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(sink1).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(pos_buf).get_compile_time_args())
    )
    if mask is not None:
        ct += list(ttnn.TensorAccessorArgs(mask).get_compile_time_args())
    if out is not None:
        ct += list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=defines,
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=defines + [("IS_WRITER", "1")],
                runtime_args=rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0) for i in range(4)] if split else [],
        cbs=cb_sm,
    )
    ttnn.generic_op([sc_raw, sink1, pos_buf] + ([mask] if mask is not None else []) + ([out] if out is not None else []), prog)
    return sc_raw if out is None else out


_TK = {}


def topk_mask_1(scores, pos_buf, slot: int, mask_out, topk: int = 512):
    """One-core top-k selection mask (kernels/rope_cache.cpp MODE_TOPK_MASK), written in place into mask_out [1,1,1,W]:
    0 on every reachable entry (j < pos_buf[slot]) whose score is >= the topk-th largest reachable score, -1e9 elsewhere.
    Same function as add(reach) + ttnn.topk + ge + sub/mul/add + copy, in one launch. scores [1,1,1,W] bf16, W <= 1024."""
    wt = int(scores.shape[3]) // 32
    assert wt <= 32 and int(mask_out.shape[3]) == int(scores.shape[3]), (tuple(scores.shape), tuple(mask_out.shape))
    if "grid" not in _TK:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        cb = [ttnn.CBDescriptor(total_size=34 * PAGE, core_ranges=crs,
                                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE)])]
        _TK["grid"] = (crs, cb)
    crs, cb = _TK["grid"]
    rt = ttnn.RuntimeArgs()
    rt[0][0] = [int(scores.buffer_address()), int(pos_buf.buffer_address()), int(mask_out.buffer_address()), wt, int(slot), int(topk)]
    ct = (
        list(ttnn.TensorAccessorArgs(scores).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(pos_buf).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(mask_out).get_compile_time_args())
    )
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=[("MODE_TOPK_MASK", "1")],
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            )
        ],
        semaphores=[],
        cbs=cb,
    )
    ttnn.generic_op([scores, pos_buf, mask_out], prog)
    return mask_out


_TKR_CACHE = {}


def topk_mask_rows(dev, scores, lim, mask_out, s_rows: int = 6, topk: int = 512):
    """Multi-row (s_rows <= 8, W <= 65536) top-k selection mask across 8*s_rows cores (MODE_TOPK_MASK_ROWS).
    Replaces lt + typecast + sub + mul + add + ttnn.topk(k=512) + slice + ge + sub + mul + add + copy in 1 launch."""
    s_rows = int(s_rows)
    wt = int(scores.shape[3]) // 32
    assert 1 <= s_rows <= 8 and wt <= 2048, (s_rows, wt)
    use_split8 = wt >= 16 and (wt & 7) == 0
    key = (_mesh.MESH_EPOCH, s_rows, use_split8)
    meta = _TKR_CACHE.get(key)
    if meta is None:
        if use_split8:
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, s_rows - 1))])
            coords = [(p, r) for r in range(s_rows) for p in range(8)]
            xy = _pack_row_xy(dev, s_rows)
            cbs = [
                ttnn.CBDescriptor(
                    total_size=16 * PAGE,
                    core_ranges=crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE)],
                )
            ]
            sems = [
                ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
                ttnn.SemaphoreDescriptor(id=2, core_ranges=crs, initial_value=0),
            ]
        else:
            coords = [(r % 8, r // 8) for r in range(s_rows)]
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy)) for cx, cy in coords])
            xy = []
            for cx, cy in coords:
                v = dev.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
                xy.append(int(v.x) | (int(v.y) << 16))
            cbs = [
                ttnn.CBDescriptor(
                    total_size=68 * PAGE,
                    core_ranges=crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE)],
                )
            ]
            sems = [
                ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
            ]
        ct = (
            list(ttnn.TensorAccessorArgs(scores).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(lim).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(mask_out).get_compile_time_args())
        )
        meta = _TKR_CACHE[key] = (coords, crs, xy, cbs, sems, ct)
    coords, crs, xy, cbs, sems, ct = meta
    rt = ttnn.RuntimeArgs()
    sa, la, ma = int(scores.buffer_address()), int(lim.buffer_address()), int(mask_out.buffer_address())
    if use_split8:
        for p, r in coords:
            rt[p][r] = [sa, la, ma, wt, r, int(topk), p] + xy[r]
        defs = [("MODE_TOPK_MASK_ROWS", "1"), ("SPLIT8_TKR", "1")]
    else:
        for r, (cx, cy) in enumerate(coords):
            rt[cx][cy] = [sa, la, ma, wt, r, int(topk), xy[r]]
        defs = [("MODE_TOPK_MASK_ROWS", "1")]
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=defs,
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=defs + [("IS_WRITER", "1")],
                runtime_args=rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ],
        semaphores=sems,
        cbs=cbs,
    )
    ttnn.generic_op([scores, lim, mask_out], prog)
    return mask_out


_FOLD_BUFS = {}
_FOLD_ADD_CACHE = {}
_SUM8_CACHE = {}
_TKG_CACHE = {}
_CPT_CACHE = {}
PAGE32 = 4096


def _fold_buf(dev, shape, dtype=ttnn.bfloat16):
    key = (_mesh.MESH_EPOCH, tuple(int(v) for v in shape), str(dtype))
    if key not in _FOLD_BUFS:
        import torch
        dt_torch = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
        _FOLD_BUFS[key] = ttnn.from_torch(
            torch.zeros(*shape, dtype=dt_torch),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
        )
    return _FOLD_BUFS[key]


def _fold_prog(src, dst, tc: int, n_cores: int, unfold: bool):
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(min(n_cores, 8) - 1, max(1, n_cores // 8) - 1))])
    coords = [(x, y) for y in range(max(1, n_cores // 8)) for x in range(min(n_cores, 8))]
    rt = ttnn.RuntimeArgs()
    for wid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = [int(src.buffer_address()), int(dst.buffer_address()), tc, len(coords), wid]
    ct = list(ttnn.TensorAccessorArgs(src).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(dst).get_compile_time_args())
    cb = [ttnn.CBDescriptor(total_size=2 * PAGE, core_ranges=crs,
                            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE)])]
    prog = ttnn.ProgramDescriptor(
        kernels=[ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                       compile_time_args=ct, defines=[("MODE_FOLD_ROW", "1")] + ([("UNFOLD", "1")] if unfold else []),
                                       runtime_args=rt, config=ttnn.ReaderConfigDescriptor())],
        semaphores=[], cbs=cb)
    ttnn.generic_op([src, dst], prog)
    return dst


def fold_row(x):
    """[1,1,1,W] bf16 -> persistent [1,1,32,W/32] (W a multiple of 1024): same values, row-major; one launch."""
    w = int(x.shape[3]); assert w % 1024 == 0, w
    dst = _fold_buf(x.device(), (1, 1, 32, w // 32), ttnn.bfloat16)
    return _fold_prog(x, dst, w // 1024, 8, False)


def unfold_row(y):
    """[1,1,32,C] bf16 -> persistent [1,1,1,32*C] (C a multiple of 32), the inverse of fold_row; padding rows zero."""
    c = int(y.shape[3]); assert c % 32 == 0 and int(y.shape[2]) == 32, tuple(y.shape)
    dst = _fold_buf(y.device(), (1, 1, 1, 32 * c), ttnn.bfloat16)
    return _fold_prog(y, dst, c // 32, 32, True)


def fold_add_f32(y_f32, sh_bf16):
    """Fused row-0 fp32+bf16 add + fold: y_f32 [1,1,1,W] fp32 + sh_bf16 [1,1,1,W] bf16 -> [1,1,32,W/32] fp32 (exact IEEE fp32)."""
    w = int(y_f32.shape[3]); assert w % 1024 == 0, w
    tc = w // 1024
    dev = y_f32.device()
    dst = _fold_buf(dev, (1, 1, 32, w // 32), ttnn.float32)
    n_cores = min(tc, 8) if tc < 8 else 8
    if n_cores not in _FOLD_ADD_CACHE:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(n_cores - 1, 0))])
        coords = [(x, 0) for x in range(n_cores)]
        cbs = [
            ttnn.CBDescriptor(total_size=4 * PAGE, core_ranges=crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=PAGE)])
            for i in (0, 1)
        ]
        _FOLD_ADD_CACHE[n_cores] = (crs, coords, cbs)
    crs, coords, cbs = _FOLD_ADD_CACHE[n_cores]
    base = [int(y_f32.buffer_address()), int(sh_bf16.buffer_address()), int(dst.buffer_address()), tc, len(coords)]
    rt = ttnn.RuntimeArgs()
    for cid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base + [cid]
    ct = (
        list(ttnn.TensorAccessorArgs(y_f32).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(sh_bf16).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(dst).get_compile_time_args())
    )
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                  compile_time_args=ct, defines=[("MODE_FOLD_ADD_F32", "1")], runtime_args=rt,
                                  config=ttnn.ReaderConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                  compile_time_args=ct, defines=[("MODE_FOLD_ADD_F32", "1"), ("IS_WRITER", "1")], runtime_args=rt,
                                  config=ttnn.WriterConfigDescriptor()),
        ],
        semaphores=[], cbs=cbs,
    )
    ttnn.generic_op([y_f32, sh_bf16, dst], prog)
    return dst


def sum8_unfold_bf16(gathered):
    """Fused 8-chip fp32 sum + unfold + RNE bf16 cast: gathered [1,8,32,C] (fp32 or bf16) -> persistent [1,1,1,32*C] bf16."""
    c = int(gathered.shape[3])
    assert int(gathered.shape[1]) == 8 and int(gathered.shape[2]) == 32 and c % 32 == 0, tuple(gathered.shape)
    tc = c // 32
    dev = gathered.device()
    dst = _fold_buf(dev, (1, 1, 1, 32 * c), ttnn.bfloat16)
    if "grid" not in _SUM8_CACHE:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))])
        coords = [(x, y) for y in range(4) for x in range(8)]
        cbs = [
            ttnn.CBDescriptor(total_size=3 * PAGE, core_ranges=crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=PAGE)])
            for i in (0, 1)
        ]
        _SUM8_CACHE["grid"] = (crs, coords, cbs)
    crs, coords, cbs = _SUM8_CACHE["grid"]
    base = [int(gathered.buffer_address()), int(dst.buffer_address()), tc, len(coords)]
    rt = ttnn.RuntimeArgs()
    for cid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base + [cid]
    ct = list(ttnn.TensorAccessorArgs(gathered).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(dst).get_compile_time_args())
    defs = [("MODE_SUM8_UNFOLD", "1")] + ([("IN_BF16", "1")] if gathered.dtype == ttnn.bfloat16 else [])
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                  compile_time_args=ct, defines=defs, runtime_args=rt,
                                  config=ttnn.ReaderConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                  compile_time_args=ct, defines=defs + [("IS_WRITER", "1")], runtime_args=rt,
                                  config=ttnn.WriterConfigDescriptor()),
        ],
        semaphores=[], cbs=cbs,
    )
    ttnn.generic_op([gathered, dst], prog)
    return dst


def fold_rows_bf16(x):
    """Multi-row fold [1,1,s,W] bf16 -> persistent [1,1,32,fc*32] bf16 (1 < s <= 8, W % 32 == 0)."""
    s = int(x.shape[2])
    w = int(x.shape[3])
    nt = w // 32
    fc = -(-(s * nt) // 32)
    dst = _fold_buf(x.device(), (1, 1, 32, fc * 32), ttnn.bfloat16)
    crs, coords, _, cb9_both, _ = _grid(64)
    base = [int(x.buffer_address()), int(dst.buffer_address()), nt, s, fc, len(coords)]
    rt = ttnn.RuntimeArgs()
    for cid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base + [cid]
    ct = list(ttnn.TensorAccessorArgs(x).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(dst).get_compile_time_args())
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                  compile_time_args=ct, defines=[("MODE_FOLD_ROWS", "1")], runtime_args=rt,
                                  config=ttnn.ReaderConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                  compile_time_args=ct, defines=[("MODE_FOLD_ROWS", "1"), ("IS_WRITER", "1")], runtime_args=rt,
                                  config=ttnn.WriterConfigDescriptor()),
        ],
        semaphores=[], cbs=cb9_both,
    )
    ttnn.generic_op([x, dst], prog)
    return dst


def sum8_unfold_rows_bf16(gathered, s: int, w: int):
    """Fused 8-chip fp32 sum + multi-row unfold [1,8,32,fc*32] bf16 -> persistent [1,1,s,W] bf16 (1 < s <= 8)."""
    nt = int(w) // 32
    fc = int(gathered.shape[3]) // 32
    dst = _fold_buf(gathered.device(), (1, 1, int(s), int(w)), ttnn.bfloat16)
    crs, coords, _, cb9_both, _ = _grid(64)
    base = [int(gathered.buffer_address()), int(dst.buffer_address()), nt, int(s), fc, len(coords)]
    rt = ttnn.RuntimeArgs()
    for cid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base + [cid]
    ct = list(ttnn.TensorAccessorArgs(gathered).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(dst).get_compile_time_args())
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                  compile_time_args=ct, defines=[("MODE_SUM8_UNFOLD_ROWS", "1")], runtime_args=rt,
                                  config=ttnn.ReaderConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                  compile_time_args=ct, defines=[("MODE_SUM8_UNFOLD_ROWS", "1"), ("IS_WRITER", "1")], runtime_args=rt,
                                  config=ttnn.WriterConfigDescriptor()),
        ],
        semaphores=[], cbs=cb9_both,
    )
    ttnn.generic_op([gathered, dst], prog)
    return dst


def topk_gather_ckv_1(scores, pos_buf, slot: int, ckv, ckv_sel_out, topk: int = 512):
    """Long-context (W <= 65536) top-512 index selection + compressed KV gather into ckv_sel_out [1,1,512,512]."""
    wt_sc = int(scores.shape[3]) // 32
    assert wt_sc <= 2048 and int(ckv.shape[3]) == 512 and int(ckv_sel_out.shape[2]) == topk, (
        tuple(scores.shape), tuple(ckv.shape), tuple(ckv_sel_out.shape)
    )
    dev = scores.device()
    did = _mesh.MESH_EPOCH
    if did not in _TKG_CACHE:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 1))])
        coords = [(x, y) for y in range(2) for x in range(8)]
        pk = lambda x, y: (lambda v: int(v.x) | (int(v.y) << 16))(dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y)))
        xy_all = [pk(x, y) for x, y in coords]
        cbs = [
            ttnn.CBDescriptor(total_size=70 * PAGE, core_ranges=crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE)]),
            ttnn.CBDescriptor(total_size=4 * PAGE, core_ranges=crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=PAGE)]),
            ttnn.CBDescriptor(total_size=4 * PAGE, core_ranges=crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=PAGE)]),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0) for i in range(3)]
        _TKG_CACHE[did] = (crs, coords, xy_all, cbs, sems)
    crs, coords, xy_all, cbs, sems = _TKG_CACHE[did]
    base = [
        int(scores.buffer_address()),
        int(pos_buf.buffer_address()),
        int(ckv.buffer_address()),
        int(ckv_sel_out.buffer_address()),
        wt_sc,
        int(slot),
        int(topk),
    ]
    rt = ttnn.RuntimeArgs()
    for cid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base + [cid] + xy_all
    ct = (
        list(ttnn.TensorAccessorArgs(scores).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(pos_buf).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(ckv).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(ckv_sel_out).get_compile_time_args())
    )
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                  compile_time_args=ct, defines=[("MODE_TOPK_GATHER", "1")], runtime_args=rt,
                                  config=ttnn.ReaderConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                  compile_time_args=ct, defines=[("MODE_TOPK_GATHER", "1"), ("IS_WRITER", "1")], runtime_args=rt,
                                  config=ttnn.WriterConfigDescriptor()),
        ],
        semaphores=sems, cbs=cbs,
    )
    ttnn.generic_op([scores, pos_buf, ckv, ckv_sel_out], prog)
    return ckv_sel_out


def copy_rows_inplace(cache, rows, start_row: int):
    """Write `rows` [1,1,s,D] into `cache` [1,1,Nmax,D] at row offset `start_row` in place without reallocating `cache`."""
    s = int(rows.shape[2])
    if s <= 0:
        return cache
    wt = int(cache.shape[3]) // 32
    if start_row % 32 == 0 and s >= 32:
        n_full_tr = s // 32
        n_pages = n_full_tr * wt
        dst_off = (start_row // 32) * wt
        crs, coords, _, cb9_both, _ = _grid(32)
        base = [int(rows.buffer_address()), int(cache.buffer_address()), dst_off, n_pages]
        rt = ttnn.RuntimeArgs()
        for cid, (cx, cy) in enumerate(coords):
            rt[cx][cy] = base + [cid]
        ct = list(ttnn.TensorAccessorArgs(rows).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(cache).get_compile_time_args())
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                      compile_time_args=ct, defines=[("MODE_COPY_TILES", "1")], runtime_args=rt,
                                      config=ttnn.ReaderConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=KERNEL, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                      compile_time_args=ct, defines=[("MODE_COPY_TILES", "1"), ("IS_WRITER", "1")], runtime_args=rt,
                                      config=ttnn.WriterConfigDescriptor()),
            ],
            semaphores=[], cbs=cb9_both,
        )
        ttnn.generic_op([rows, cache], prog)
        rem = s - n_full_tr * 32
        if rem > 0:
            tail = rows[:, :, n_full_tr * 32 :, :]
            cache_write_multi(cache, tail, start_row + n_full_tr * 32, rem)
            ttnn.deallocate(tail)
        return cache
    for r0 in range(0, s, 32):
        cnt = min(32, s - r0)
        sl = rows if (r0 == 0 and s <= 32) else rows[:, :, r0 : r0 + cnt, :]
        cache_write_multi(cache, sl, start_row + r0, cnt)
        if sl is not rows:
            ttnn.deallocate(sl)
    return cache


_POOL2_CACHE = {}
_IDX_SUM4_CACHE = {}
_SUM_B1_CACHE = {}
_SWIGLU_CACHE = {}
_FA6_CACHE = {}
_S8U6_CACHE = {}
_SMR_CACHE = {}


def _pool_buf(dev, n: int):
    return _fold_buf(dev, (1, 1, int(n), 512), ttnn.bfloat16)


def _idx_sc_buf(dev, s: int, w: int):
    return _fold_buf(dev, (1, 1, int(s), int(w)), ttnn.bfloat16)


def _hc_s4_buf(dev, s: int):
    return _fold_buf(dev, (1, 4, int(s), 24), ttnn.bfloat16)


def _swi_buf(dev, s: int):
    return _fold_buf(dev, (1, 1, int(s), 288), ttnn.bfloat16)


def _fa6_buf(dev):
    return _fold_buf(dev, (1, 1, 32, 1024), ttnn.float32)


def pool2_rows(dev, kv, sc, n: int):
    """Softmax-gated ratio=2 pooling across 16 cores: kv/sc [1,1,>=2*n,512] bf16 -> persistent [1,1,n,512] bf16 (1 <= n <= 4)."""
    assert 1 <= n <= 4 and int(kv.shape[3]) == 512, (n, tuple(kv.shape))
    dst = _pool_buf(dev, n)
    key = _mesh.MESH_EPOCH
    meta = _POOL2_CACHE.get(key)
    if meta is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 1))])
        coords = [(x, y) for y in range(2) for x in range(8)]
        cbs = [
            ttnn.CBDescriptor(
                total_size=2 * PAGE,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=PAGE)],
            )
            for i in (0, 1)
        ]
        ct = (
            list(ttnn.TensorAccessorArgs(kv).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(sc).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(dst).get_compile_time_args())
        )
        meta = _POOL2_CACHE[key] = (crs, coords, cbs, ct)
    crs, coords, cbs, ct = meta
    rt = ttnn.RuntimeArgs()
    base = [int(kv.buffer_address()), int(sc.buffer_address()), int(dst.buffer_address()), int(n)]
    for cid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base + [cid]
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=[("MODE_POOL2_ROWS", "1")],
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=[("MODE_POOL2_ROWS", "1"), ("IS_WRITER", "1")],
                runtime_args=rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ],
        semaphores=[],
        cbs=cbs,
    )
    ttnn.generic_op([kv, sc, dst], prog)
    return dst


def idx_score_sum4_rows(dev, raw, wt_raw, s_rows: int):
    """Fused CSA index score head-sum across 128 workers: raw [1,4,s,n_c] bf16, wt_raw [1,1,s,4] bf16 -> [1,1,s,n_c] bf16."""
    n_c = int(raw.shape[3])
    wt_nc = n_c // 32
    assert 1 <= s_rows <= 8 and n_c % 32 == 0, (s_rows, n_c)
    dst = _idx_sc_buf(dev, s_rows, n_c)
    key = _mesh.MESH_EPOCH
    meta = _IDX_SUM4_CACHE.get(key)
    if meta is None:
        crs, coords, _, _, _ = _grid(64)
        cbs = [
            ttnn.CBDescriptor(
                total_size=4 * PAGE,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=PAGE)],
            )
            for i in (0, 1)
        ]
        ct = (
            list(ttnn.TensorAccessorArgs(raw).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(wt_raw).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(dst).get_compile_time_args())
        )
        meta = _IDX_SUM4_CACHE[key] = (crs, coords, cbs, ct)
    crs, coords, cbs, ct = meta
    rt = ttnn.RuntimeArgs()
    base = [int(raw.buffer_address()), int(wt_raw.buffer_address()), int(dst.buffer_address()), wt_nc, int(s_rows)]
    for cid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base + [cid]
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=[("MODE_IDX_SCORE_SUM4", "1")],
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=[("MODE_IDX_SCORE_SUM4", "1"), ("IS_WRITER", "1")],
                runtime_args=rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ],
        semaphores=[],
        cbs=cbs,
    )
    ttnn.generic_op([raw, wt_raw, dst], prog)
    return dst


def sum_b1_rows(dev, src, groups: int, per_group: int, s_rows: int = 6, dst=None, out_bf16: bool = False):
    """Fast dim=1 partial reduction across up to 64 cores: src [1, groups*per_group, s_rows, W] fp32 -> dst [1, groups, s_rows, W]."""
    w = int(src.shape[3])
    wt = max(1, (w + 31) // 32)
    n_out = int(groups) * wt
    s_i = int(s_rows)
    if dst is None:
        assert groups == 4 and wt == 1 and out_bf16
        dst = _hc_s4_buf(dev, s_i)
    if 1 <= s_i <= 16 and n_out * s_i <= 64:
        split_mode = "face"
        n_tasks = n_out * s_i
    elif 1 <= s_i <= 16 and n_out * ((s_i + 1) // 2) <= 64:
        split_mode = "pair"
        n_tasks = n_out * ((s_i + 1) // 2)
    else:
        split_mode = "tile"
        n_tasks = n_out
    n_grid = n_tasks if n_tasks <= 8 else ((n_tasks + 7) // 8) * 8
    key = (_mesh.MESH_EPOCH, n_grid, bool(out_bf16), split_mode)
    meta = _SUM_B1_CACHE.get(key)
    if meta is None:
        crs, coords, _, cb9_both, _ = _grid(n_grid)
        ct = (
            list(ttnn.TensorAccessorArgs(src).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(dst).get_compile_time_args())
        )
        defs = [("MODE_SUM_B1_ROWS", "1")] + ([("OUT_BF16", "1")] if out_bf16 else [])
        if split_mode == "face":
            defs.append(("SPLIT_ROW_FACE", "1"))
        elif split_mode == "pair":
            defs.append(("SPLIT_ROW_PAIR", "1"))
        meta = _SUM_B1_CACHE[key] = (crs, coords, cb9_both, ct, defs)
    crs, coords, cb9_both, ct, defs = meta
    rt = ttnn.RuntimeArgs()
    base = [int(src.buffer_address()), int(dst.buffer_address()), int(per_group), wt, s_i, n_out]
    for tid_i, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base + [tid_i]
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=defs,
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=defs + [("IS_WRITER", "1")],
                runtime_args=rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ],
        semaphores=[],
        cbs=cb9_both,
    )
    ttnn.generic_op([src, dst], prog)
    return dst


def swiglu_sum4_rows(dev, p4, s_rows: int = 6, dst=None):
    """Fused shared-expert K-split sum + clamp + SwiGLU across up to 54 cores: p4 [1,4,s_rows,576] fp32 -> dst [1,1,s_rows,288] bf16."""
    s_i = int(s_rows)
    if dst is None:
        dst = _swi_buf(dev, s_i)
    split_face = 1 <= s_i <= 7
    key = (_mesh.MESH_EPOCH, s_i)
    meta = _SWIGLU_CACHE.get(key)
    if meta is None:
        n_tasks = 9 * s_i if split_face else 9
        n_grid = n_tasks if n_tasks <= 8 else ((n_tasks + 7) // 8) * 8
        crs, coords, _, _, _ = _grid(n_grid)
        cbs = [
            ttnn.CBDescriptor(
                total_size=6 * PAGE,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=PAGE)],
            )
            for i in (0, 1)
        ]
        ct = (
            list(ttnn.TensorAccessorArgs(p4).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(dst).get_compile_time_args())
        )
        defs = [("MODE_SWIGLU_SUM4_ROWS", "1")] + ([("SPLIT_ROW_FACE", "1")] if split_face else [])
        meta = _SWIGLU_CACHE[key] = (crs, coords, cbs, ct, defs)
    crs, coords, cbs, ct, defs = meta
    rt = ttnn.RuntimeArgs()
    base = [int(p4.buffer_address()), int(dst.buffer_address()), s_i]
    for cid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base + [cid]
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=defs,
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=defs + [("IS_WRITER", "1")],
                runtime_args=rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ],
        semaphores=[],
        cbs=cbs,
    )
    ttnn.generic_op([p4, dst], prog)
    return dst


def fold_add6_f32(moe_fold32, sh_bf16, dst_fold32=None):
    """Fused 6-row shared-expert fold + fp32 MX add across 64 cores: moe_fold32 [1,1,32,1024] fp32 + sh_bf16 [1,1,6,5120] bf16."""
    dev = moe_fold32.device()
    if dst_fold32 is None:
        dst_fold32 = _fa6_buf(dev)
    key = _mesh.MESH_EPOCH
    meta = _FA6_CACHE.get(key)
    if meta is None:
        crs, coords, _, _, _ = _grid(64)
        cbs = [
            ttnn.CBDescriptor(
                total_size=2 * PAGE,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=PAGE)],
            )
            for i in (0, 1)
        ]
        ct = (
            list(ttnn.TensorAccessorArgs(moe_fold32).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(sh_bf16).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(dst_fold32).get_compile_time_args())
        )
        meta = _FA6_CACHE[key] = (crs, coords, cbs, ct)
    crs, coords, cbs, ct = meta
    rt = ttnn.RuntimeArgs()
    base = [int(moe_fold32.buffer_address()), int(sh_bf16.buffer_address()), int(dst_fold32.buffer_address())]
    for cid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base + [cid]
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=[("MODE_FOLD_ADD6_F32", "1")],
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=[("MODE_FOLD_ADD6_F32", "1"), ("IS_WRITER", "1")],
                runtime_args=rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ],
        semaphores=[],
        cbs=cbs,
    )
    ttnn.generic_op([moe_fold32, sh_bf16, dst_fold32], prog)
    return dst_fold32


def sum8_unfold6_bf16(gathered, dst_bf16):
    """Fused 8-chip sum + 6-row unfold across 64 cores: gathered [1,8,32,1024] (bf16 or fp32) -> dst_bf16 [1,1,6,5120] bf16."""
    in_bf16 = gathered.dtype == ttnn.bfloat16
    key = (_mesh.MESH_EPOCH, in_bf16)
    meta = _S8U6_CACHE.get(key)
    if meta is None:
        crs, coords, _, _, _ = _grid(64)
        cbs = [
            ttnn.CBDescriptor(
                total_size=8 * PAGE,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE)],
            ),
            ttnn.CBDescriptor(
                total_size=10 * PAGE,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=PAGE)],
            ),
        ]
        ct = (
            list(ttnn.TensorAccessorArgs(gathered).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(dst_bf16).get_compile_time_args())
        )
        defs = [("MODE_SUM8_UNFOLD6", "1")] + ([("IN_BF16", "1")] if in_bf16 else [])
        meta = _S8U6_CACHE[key] = (crs, coords, cbs, ct, defs)
    crs, coords, cbs, ct, defs = meta
    rt = ttnn.RuntimeArgs()
    base = [int(gathered.buffer_address()), int(dst_bf16.buffer_address())]
    for cid, (cx, cy) in enumerate(coords):
        rt[cx][cy] = base + [cid]
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=defs,
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=defs + [("IS_WRITER", "1")],
                runtime_args=rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ],
        semaphores=[],
        cbs=cbs,
    )
    ttnn.generic_op([gathered, dst_bf16], prog)
    return dst_bf16


_P32_MULTI = {}


def p32_multi_buf(dev, s_rows: int, k: int):
    """Persistent zero-initialised fp32 [1, 8, s_rows, k] probability buffer for multi-row verify softmax."""
    key = (_mesh.MESH_EPOCH, int(s_rows), int(k))
    if key not in _P32_MULTI:
        import torch
        _P32_MULTI[key] = ttnn.from_torch(
            torch.zeros(1, 8, int(s_rows), int(k), dtype=torch.float32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
        )
    return _P32_MULTI[key]


def attn_softmax_rows(sc, sink1, win_mask, ckv_mask=None, ckv_mask_tile_off: int = 0, ckv_w: int = 0, s_rows: int = 6, out=None):
    """Fused multi-row scale + causal/selection mask + sink + Q20 softmax on sc [1,8,s_rows,k] (1 <= s_rows <= 8)."""
    wt_ckv = int(ckv_w) // 32
    kt = 5 + wt_ckv
    assert 1 <= s_rows <= 8 and int(sc.shape[1]) == 8 and kt <= 1248, (s_rows, tuple(sc.shape), kt)
    cm_use = win_mask if ckv_mask is None else ckv_mask
    dev = sc.device()
    if out is None and os.environ.get("MK_ATTN_P32", "0") == "1":
        out = p32_multi_buf(dev, int(s_rows), int(sc.shape[3]))
    use_p32 = out is not None
    key = (_mesh.MESH_EPOCH, int(s_rows), kt, ckv_mask is None, use_p32)
    meta = _SMR_CACHE.get(key)
    if meta is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, int(s_rows) - 1))])
        coords = [(h, r) for r in range(int(s_rows)) for h in range(8)]
        xy = {}
        for h, r in coords:
            v = dev.worker_core_from_logical_core(ttnn.CoreCoord(h, r))
            xy[(h, r)] = int(v.x) | (int(v.y) << 16)
        cbs = [
            ttnn.CBDescriptor(
                total_size=96 * PAGE,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PAGE)],
            )
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
        ]
        ct = (
            list(ttnn.TensorAccessorArgs(sc).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(sink1).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(win_mask).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(cm_use).get_compile_time_args())
        )
        if use_p32:
            ct += list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        defs = [("MODE_ATTN_SOFTMAX_ROWS", "1")] + ([("P_F32", "1")] if use_p32 else [])
        meta = _SMR_CACHE[key] = (crs, coords, xy, cbs, sems, ct, defs)
    crs, coords, xy, cbs, sems, ct, defs = meta
    rt = ttnn.RuntimeArgs()
    sa, ska, wma, cma = (
        int(sc.buffer_address()),
        int(sink1.buffer_address()),
        int(win_mask.buffer_address()),
        int(cm_use.buffer_address()),
    )
    tail = [int(out.buffer_address())] if use_p32 else []
    for h, r in coords:
        rt[h][r] = [sa, ska, wma, cma, kt, wt_ckv, int(ckv_mask_tile_off), h, r, xy[(h, r)]] + tail
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=defs,
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                compile_time_args=ct,
                defines=defs + [("IS_WRITER", "1")],
                runtime_args=rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ],
        semaphores=sems,
        cbs=cbs,
    )
    tensors = [sc, sink1, win_mask, cm_use] + ([out] if use_p32 else [])
    ttnn.generic_op(tensors, prog)
    return out if use_p32 else sc


_QKV_BUFS = {}
_QKV_CACHE = {}


def _qkv_bufs(dev, s: int, q_lora: int = 2048):
    key = (_mesh.MESH_EPOCH, int(s), int(q_lora))
    if key not in _QKV_BUFS:
        import torch
        rep = ttnn.ReplicateTensorToMesh(dev)
        _QKV_BUFS[key] = (
            ttnn.from_torch(torch.zeros(1, 1, int(s), int(q_lora)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=rep),
            ttnn.from_torch(torch.zeros(1, 1, int(s), 512), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=rep),
        )
    return _QKV_BUFS[key]


def qkv_norm_rope(dev, y, q_norm, kv_norm, q_lora: int = 2048, cos=None, sin=None):
    """Fused split + q_norm + kv_norm (+ optional RoPE on kv) across 8*s cores (1 <= s <= 8)."""
    import struct
    s = int(y.shape[2])
    qt = int(q_lora) // 32
    qr_out, kv_out = _qkv_bufs(dev, s, q_lora)
    rope_kv = cos is not None and sin is not None
    use_split8 = 1 <= s <= 8 and (qt & 7) == 0
    inv_qn_bits = struct.unpack("<I", struct.pack("<f", 1.0 / float(q_lora)))[0]
    ckey = (
        _mesh.MESH_EPOCH,
        s,
        qt,
        rope_kv,
        use_split8,
        str(y.memory_config()),
        str(q_norm.memory_config()),
        str(kv_norm.memory_config()),
        str(cos.memory_config()) if rope_kv else None,
    )
    meta = _QKV_CACHE.get(ckey)
    if meta is None:
        ct = []
        for t in ((y, q_norm, kv_norm, qr_out, kv_out, cos, sin) if rope_kv else (y, q_norm, kv_norm, qr_out, kv_out)):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        if use_split8:
            crs, coords, _, cb9_both, _ = _grid(8 * s)
            xy = _pack_row_xy(dev, s)
            sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0) for i in range(4)]
        else:
            crs, coords, _, cb9_both, _ = _grid(s)
            xy = None
            sems = []
        meta = _QKV_CACHE[ckey] = (crs, coords, cb9_both, sems, xy, ct)
    crs, coords, cb9_both, sems, xy, ct = meta
    base_args = [
        int(y.buffer_address()),
        int(q_norm.buffer_address()),
        int(kv_norm.buffer_address()),
        int(qr_out.buffer_address()),
        int(kv_out.buffer_address()),
        qt,
        inv_qn_bits,
    ]
    extra_rt = [int(cos.buffer_address()), int(sin.buffer_address())] if rope_kv else []
    rt = ttnn.RuntimeArgs()
    if use_split8:
        for p, r in coords:
            rt[p][r] = base_args + [r, p] + xy[r] + extra_rt
        rdefs = [("MODE_QKV_NORM_ROPE", "1"), ("SPLIT8_QKV", "1")]
    else:
        for r, (cx, cy) in enumerate(coords):
            rt[cx][cy] = base_args + [r] + extra_rt
        rdefs = [("MODE_QKV_NORM_ROPE", "1")]
    wdefs = rdefs + [("IS_WRITER", "1")] + ([("ROPE_KV", "1")] if rope_kv else [])
    prog = ttnn.ProgramDescriptor(
        kernels=[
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
                defines=wdefs,
                runtime_args=rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ],
        semaphores=sems,
        cbs=cb9_both,
    )
    tensors = [y, q_norm, kv_norm, qr_out, kv_out, cos, sin] if rope_kv else [y, q_norm, kv_norm, qr_out, kv_out]
    ttnn.generic_op(tensors, prog)
    return qr_out, kv_out


def prewarm_fold_bufs(dev, layers, sv: int = 6):
    """Pre-allocate all s=1, s=5, and s=sv folded/unfolded/attn persistent buffers before MxExperts slot sizing or trace capture."""
    _dev_bufs(dev, 1)
    _dev_bufs(dev, 5)
    _dev_bufs(dev, int(sv))
    _rows_buf(dev, 512)
    if os.environ.get("MK_ATTN_P32", "0") == "1":
        for k_p in (128, 640):
            p32_buf(dev, k_p)
            p32_rows_buf(dev, k_p)
    for s_q in sorted({1, 5, int(sv)}):
        for ql in (1536, 2048):
            _qkv_bufs(dev, s_q, ql)
    _fold_buf(dev, (1, 1, 32, 160), ttnn.bfloat16)
    _fold_buf(dev, (1, 1, 32, 160), ttnn.float32)
    _fold_buf(dev, (1, 1, 1, 5120), ttnn.bfloat16)
    fc_h = -(-(int(sv) * 160) // 32)
    _fold_buf(dev, (1, 1, 32, fc_h * 32), ttnn.bfloat16)
    _fold_buf(dev, (1, 1, int(sv), 5120), ttnn.bfloat16)
    nmax_set = sorted({int(l.attn.nmax) for l in layers if getattr(l, "mode", None) is not None})
    for nmax in nmax_set:
        if nmax % 1024 == 0:
            _fold_buf(dev, (1, 1, 32, nmax // 32), ttnn.bfloat16)
            _fold_buf(dev, (1, 1, 1, nmax), ttnn.bfloat16)
        w_cands = {512, 1024, 2048, 4096, 8192, 16384, 32768, nmax}
        for w_c in sorted(w for w in w_cands if 0 < w <= nmax and w % 32 == 0):
            nt = w_c // 32
            fc = -(-(int(sv) * nt) // 32)
            _fold_buf(dev, (1, 1, 32, fc * 32), ttnn.bfloat16)
            _fold_buf(dev, (1, 1, int(sv), w_c), ttnn.bfloat16)
            _idx_sc_buf(dev, 1, w_c)
            _idx_sc_buf(dev, int(sv), w_c)


def _clear_dev_caches():
    _DEV_BUFS.clear()
    _UNTILIZE_CACHE.clear()
    _QKV_BUFS.clear()
    _QKV_CACHE.clear()
    _ROWS.clear()
    _P32.clear()
    _P32_MULTI.clear()
    _HUBXY.clear()
    _FOLD_BUFS.clear()
    _TKG_CACHE.clear()
    _TKR_CACHE.clear()
    _POOL2_CACHE.clear()
    _IDX_SUM4_CACHE.clear()
    _SUM_B1_CACHE.clear()
    _SWIGLU_CACHE.clear()
    _FA6_CACHE.clear()
    _S8U6_CACHE.clear()
    _SMR_CACHE.clear()


_mesh._CLOSE_HOOKS.append(_clear_dev_caches)
