"""k01_census_sim runner: compile census of every decode-megakernel role binary on ttsim wh1 (stage k01_census_sim).

    mk/harness/tools/sim_run.sh mk/kernels/census/run_census.py [--smoke]

WHAT IS MEASURED (DESIGN 4.7 / 4.9, gate in design/stages_proposed.json):
  * every role binary (W, A, R, Q, S, M, C, IO, SPARE; mk/kernels/dmk) and the vendored deepseek_v3_b1 pieces
    (mk/kernels/vendor/b1) build for WH, in BOTH build flavours: SIM (ttsim env: TT_METAL_DISABLE_SFPLOADMACRO,
    MK_U2D=2 = the q04 sim-legal fp32 unpack-to-dest) and CARDS (no DISABLE_SFPLOADMACRO, stock copy_tile, MK_U2D=0);
    the CARDS flavour is compiled only (prepare_generic_op never launches);
  * per binary (static ELF analysis, elf_census.py): NCRISC .text (IRAM <= 16 KiB), TRISC0/TRISC2 kernel data + bss +
    stack incl. the firmware frames <= 0.95 KiB and TRISC1 <= 2 KiB (2 KiB local memory, firmware cb_interface[32]
    1 KiB on TRISC0/2), no AMO instruction and no __atomic/__sync symbol, no soft-float libcalls (report);
  * per-role and whole-chip program_config bytes = the TT_FATAL breakdown of program.cpp finalize_offsets (binaries +
    RTAs + semaphores + CB configs) measured by preparing each program against a 1 KiB kernel-config ring, then the fit
    against the ring c04 chose (worker_l1_size 1,300,128 -> 163,840 B), with a bracket control (ring = measured - 32 B
    must be refused, ring = measured must be accepted);
  * data-dependent loop bounds on all 3 TRISCs through read_tile_value: census/dynb.cpp (the DMK control loop, three
    ops, two different control lists on the same binary, every output tile bit-exact, poisoned tails, equal record
    counts on TRISC0/1/2) plus the SMOKE of every role binary (every TRISC op of every role runs its real LLK sequence
    with run-time bounds from the control CB, self-fed, phase groups separated by CB reconfigs) on its c04 cells;
  * the fp32-Dst smoke of OUR matvec op (dynb OP_MV_HIFI3, fp32 Dst, exact integer inputs) decides the sim build
    flavour (decision sim_build_flavour);
  * negative controls: upstream B1 __atomic helpers must fail to link, a 1 KiB-stack TRISC kernel must exceed the stack
    budget, an 18 KiB NCRISC kernel must be refused by the loader, a ring 32 B below the measured program must refuse it.
Device runs happen in CHILD processes (one ttsim each, sequential): a ttsim abort or hang costs one child, the parent
restarts with the offending item skipped and records it. Metrics: $MK_METRICS. Timeout 120 min (stage), budget ~20 min.
"""
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(MK, "engine"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(MK, "probes"))

STAGE = "k01_census_sim"
CACHE_BASE = os.environ.get("MK_K01_CACHE", "/host_home/.cache/mk41-k01-census")
MEM_L1_SIZE, MEM_MAP_END = 1499136, 35168
RING_C04 = 163840
TINY_RING = 1024
CENSUS_KERNELS = ["vendor_b1", "dynb"]
NEG = {"neg_amo": ("br",), "neg_ncrisc_big": ("nc",), "neg_stack": ("tr",)}
SMOKE = "--smoke" in sys.argv


def log(*a):
    print(f"[k01 {time.strftime('%H:%M:%S')}]", *a, flush=True)


def wl1_for_ring(ring):
    return MEM_L1_SIZE - MEM_MAP_END - ring


# =====================================================================================================================
# CHILD side (one ttsim per process)
# =====================================================================================================================
def _open(ttnn, ring):
    return ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), worker_l1_size=wl1_for_ring(ring), l1_small_size=0)


def _sharded(ttnn, mesh, cells, rows, width):
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cells]) \
        if isinstance(cells, list) else cells
    n = crs.num_cores()
    mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                            ttnn.ShardSpec(crs, [rows, width], ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.allocate_tensor_on_device(ttnn.Shape([n * rows, width]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, mem)


def _lockstep(ttnn, mesh, plan):
    """ARENA (64 cells), READY (S cell), D2H config stand-in (IO cell), in c04 order; addresses vs the plan."""
    import dmk_program as D
    full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
    lp = plan["l1"]
    arena = _sharded(ttnn, mesh, full, lp["arena_bytes"] // 1024, 256)
    S, IO = tuple(plan["landing"]["S"]), tuple(plan["landing"]["IO"])
    ready = _sharded(ttnn, mesh, [S], lp["ready_buffer"]["pages"], 4)
    cfg = _sharded(ttnn, mesh, [IO], 1, 16)
    pred = {a["name"]: a["addr"] for a in lp["lockstep"]}
    got = {"ARENA": int(arena.buffer_address()), "READY": int(ready.buffer_address()), "D2H_CFG": int(cfg.buffer_address())}
    return arena, ready, cfg, got, int(all(got[k] == pred[k] for k in got))


def _err_lines(msg, n=12):
    keep = []
    for l in msg.split("\n"):
        if ("error:" in l or "undefined reference" in l or "overflows" in l or "Program size" in l
                or "too large" in l) and l not in keep:
            keep.append(l.strip()[:400])
    return keep[:n] or [msg.strip().split("\n")[0][:400]]


_PS = re.compile(r"Program size \((\d+)\) too large for kernel config buffer \((\d+)\)")
_ROW = re.compile(r"^\s{2,}(runtime args|semaphores|circular buffers|dataflow buffers|other|kernel text|brisc|ncrisc|"
                  r"trisc0|trisc1|trisc2)\s+(\d+) B\s*$")


def parse_overflow(msg):
    m = _PS.search(msg)
    if not m:
        return None
    out = {"program_bytes": int(m.group(1)), "ring_bytes": int(m.group(2))}
    for line in msg[m.end():].split("\n"):
        r = _ROW.match(line)
        if r:
            out[r.group(1).replace(" ", "_")] = int(r.group(2))
        elif "text-sizing group, kernels" in line:
            out["sizing_kernels"] = line.split("kernels", 1)[1].strip()
            break
    return out


def _census_kernel_program(ttnn, name, kinds, t, flavour, cbs=None, cc=None, rt=None):
    path = os.path.join(HERE, f"{name}.cpp")
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    defines = [("MK_U2D", "2" if flavour == "sim" else "0")]
    args = rt if rt is not None else [int(t.buffer_address()), 1, 0, 0] + [0] * 12
    ks = []
    for kd in kinds:
        if kd == "br":
            cfg = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)
        elif kd == "nc":
            cfg = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)
        else:
            cfg = cc or ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi3, fp32_dest_acc_en=True)
        ks.append(ttnn.KernelDescriptor(kernel_source=path, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                        core_ranges=core, compile_time_args=[], defines=defines,
                                        runtime_args=[(ttnn.CoreCoord(0, 0), list(args))], config=cfg))
    return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs or [])


def child_prepare(mode, flavour, out_path, ring=None):
    """mode 'sizes' (1 KiB ring: parse the overflow breakdown), 'fit' (c04 ring: must prepare), 'bracket' (given ring:
    prepare the whole-chip program only)."""
    import ttnn
    import dmk_program as D
    plan = D.load_plan()
    ring = ring if ring is not None else (TINY_RING if mode == "sizes" else RING_C04)
    res = {"mode": mode, "flavour": flavour, "ring": ring, "programs": {}, "neg": {}}
    t0 = time.time()
    mesh = _open(ttnn, ring)
    try:
        arena, ready, cfg, got, ok = _lockstep(ttnn, mesh, plan)
        res["lockstep_addrs"] = got
        res["lockstep_addrs_match"] = ok
        cells = D.role_cells(plan, plan["d2h"]["io_chip_coord"])
        cxy = {r: [(x, y) for x, y, _ in v] for r, v in cells.items()}
        res["cells"] = {r: len(v) for r, v in cxy.items()}
        kw = dict(flavour=flavour, flags=D.FLAG_SMOKE, maxit=1, ready_addr=got["READY"], d2h_addr=got["D2H_CFG"])
        io = [arena, ready, cfg, arena]

        def run(name, build):
            t1 = time.time()
            r = {}
            try:
                pd = build()
                ttnn.experimental.prepare_generic_op(io, pd)
                r["ok"] = 1
            except Exception as e:   # noqa: BLE001
                msg = str(e)
                ov = parse_overflow(msg)
                if ov:
                    r.update(ov)
                    r["ok"] = 0
                    r["overflow"] = 1
                else:
                    r["ok"] = 0
                    r["error"] = _err_lines(msg)
            r["t_s"] = round(time.time() - t1, 1)
            res["programs"][name] = r
            log(f"{mode}/{flavour} {name}: {'OK' if r['ok'] else ('overflow ' + str(r.get('program_bytes')) if r.get('overflow') else 'FAIL ' + str(r.get('error', ''))[:300])}")
            json.dump(res, open(out_path, "w"))

        roles = [r for r in D.ROLES if r in cells]
        if mode != "bracket":
            for role in roles:
                run(f"role_{role}", lambda role=role: D.build_role_program(ttnn, plan, role, cells[role], arena, **kw)[0])
        run("chip", lambda: D.build_chip_program(ttnn, plan, cells, arena, **kw)[0])
        if mode != "bracket":
            scratch = _sharded(ttnn, mesh, [(0, 0)], 64, 64)
            for name in CENSUS_KERNELS:
                kinds = ("br", "nc", "tr")
                if name == "dynb" and mode == "fit":
                    continue   # test kernel: its CB backing (165 KiB) does not fit beside the arena; sizes mode has room
                if name == "dynb":
                    keep = dynb_program(ttnn, mesh, flavour, scratch, prepare_only=True)   # keeps the CB backing alive
                    run(name, lambda keep=keep: keep[0])
                else:
                    run(name, lambda name=name, kinds=kinds: _census_kernel_program(ttnn, name, kinds, scratch, flavour))
            if mode == "sizes":   # negative controls build (or must fail to build) on the same toolchain
                for name, kinds in NEG.items():
                    r = {}
                    try:
                        ttnn.experimental.prepare_generic_op([scratch, scratch], _census_kernel_program(
                            ttnn, name, kinds, scratch, flavour))
                        r["built"] = 1
                    except Exception as e:   # noqa: BLE001
                        r["built"] = 0
                        msg = str(e)
                        ov = parse_overflow(msg)
                        r["overflow_ring"] = int(bool(ov))
                        r["error"] = _err_lines(msg, 6)
                    res["neg"][name] = r
                    log(f"neg {name}: built={r['built']} {r.get('error', '')}")
                    json.dump(res, open(out_path, "w"))
    finally:
        ttnn.close_mesh_device(mesh)
    res["t_s"] = round(time.time() - t0, 1)
    res["done"] = 1
    json.dump(res, open(out_path, "w"))


# ---------------------------------------------------------------------------------------------------------------------
# dynamic-bounds test (census/dynb.cpp)
# ---------------------------------------------------------------------------------------------------------------------
DYNB = dict(OFF_COUNTERS=0x0000, OFF_CBCFG=0x0100, OFF_DIAG=0x0340, OFF_LIST=0x0400, BLOCK=0x2000)
DYNB_CBS = {0: ("bfloat16", 2048, 16, (32, 32)), 1: ("float32", 4096, 8, (32, 32)), 2: ("bfloat16", 64, 32, (1, 32)),
            3: ("bfloat16", 2048, 16, (32, 32)), 14: ("uint32", 128, 8, (1, 32)), 16: ("bfloat16", 2048, 16, (32, 32)),
            17: ("float32", 4096, 8, (32, 32)), 18: ("float32", 128, 16, (1, 32))}
POISON32 = 0x7FBADBAD


def dynb_program(ttnn, mesh, flavour, block, prepare_only=False):
    """ProgramDescriptor of the dyn-bounds test on core (0,0): CBs on one backing tensor (one region per CB)."""
    import dmk_program as D
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    total = sum(p * n for _, p, n, _ in DYNB_CBS.values())
    backing = _sharded(ttnn, mesh, [(0, 0)], (total + 1023) // 1024, 256)
    cbs, layout, off = [], {}, 0
    for cb, (dt, page, n, tile) in sorted(DYNB_CBS.items()):
        d = ttnn.cb_descriptor_from_sharded_tensor(cb, backing, address_offset=off, total_size=page * n, core_ranges=core)
        d.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=cb, data_format=getattr(ttnn, dt), page_size=page,
                                                        tile=ttnn.TileDescriptor(*tile))]
        cbs.append(d)
        layout[cb] = (int(backing.buffer_address()) + off, page, n)
        off += page * n
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
                                      fp32_dest_acc_en=True, dst_full_sync_en=False)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    base = int(block.buffer_address())
    rt = [base, 0, 0, D.FLAG_SMOKE, 1, 0, 0, 0, 2_000_000_000, 0, base + DYNB["OFF_LIST"], 0, 0, 0, 0, 0]
    pd = _census_kernel_program(ttnn, "dynb", ("br", "nc", "tr"), block, flavour, cbs=cbs, cc=cc, rt=rt)
    return pd, layout, backing


def _bf16_bits(x):
    import numpy as np
    return (np.asarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _tilize32(a):
    """[32,32] -> tile memory order (4 faces of 16x16, row-major inside a face)"""
    import numpy as np
    return np.concatenate([a[:16, :16].ravel(), a[:16, 16:].ravel(), a[16:, :16].ravel(), a[16:, 16:].ravel()])


def child_dynb(flavour, out_path):
    import numpy as np
    import ttnn
    import dmk_program as D
    res = {"mode": "dynb", "flavour": flavour, "lists": {}}
    rng = np.random.default_rng(20261021)
    mesh = _open(ttnn, RING_C04)
    try:
        dev = int(mesh.get_device_ids()[0])
        block = _sharded(ttnn, mesh, [(0, 0)], 8, 1024)   # 32 KiB test block
        pd, layout, backing = dynb_program(ttnn, mesh, flavour, block)
        vc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        base = int(block.buffer_address())
        W = lambda addr, data: ttnn.cluster.write_to_core(dev, vc.x, vc.y, addr, bytes(data))
        Rd = lambda addr, n: bytes(ttnn.cluster.read_from_core(dev, vc.x, vc.y, addr, n))
        # CB reconfig table 0 = the program's own CB layout (the reconfig resets pointers + counters to the base)
        words = [0] * 144
        mask = 0
        for cb, (addr, page, n) in layout.items():
            words[4 * cb:4 * cb + 4] = [addr, page * n, n, page]
            mask |= 1 << cb
        words[136] = mask
        lists = {
            "A": [("RECONFIG", 0, 0, 0), ("COPY", 3, 0, 0), ("ADD_SCALAR", 0, 0, 1.5), ("ADD_SCALAR", 5, 0, 1.5),
                  ("MV_HIFI3", 2, 3, 0), ("COPY", 1, 0, 0), ("ADD_SCALAR", 2, 0, -0.75)],
            "B": [("RECONFIG", 0, 0, 0), ("MV_HIFI3", 1, 4, 0), ("COPY", 0, 0, 0), ("COPY", 7, 0, 0),
                  ("ADD_SCALAR", 1, 0, 3.0), ("MV_HIFI3", 3, 2, 0), ("COPY", 2, 0, 0), ("ADD_SCALAR", 3, 0, 0.5)],
        }
        for lname, ops in lists.items():
            # inputs in consumption order, outputs poisoned
            n_copy = sum(n for o, n, k, a in ops if o == "COPY")
            n_add = sum(n for o, n, k, a in ops if o == "ADD_SCALAR")
            mv_ops = [(n, k) for o, n, k, a in ops if o == "MV_HIFI3"]
            n_act = sum(k for n, k in mv_ops)
            n_w = sum(n * k for n, k in mv_ops)
            n_mv = sum(n for n, k in mv_ops)
            assert n_copy <= 16 and n_add <= 8 and n_act <= 32 and n_w <= 16 and n_mv <= 16
            x_bf = (rng.integers(-60000, 60000, size=(16, 1024)) / 512.0).astype(np.float32)   # exact in bf16
            x_bf_bits = _bf16_bits(x_bf)
            x_f = (rng.integers(-8000, 8000, size=(8, 1024)) / 8.0).astype(np.float32)
            act = rng.integers(-3, 4, size=(32, 32)).astype(np.float32)        # 32 [1x32] tiles
            wts = rng.integers(-3, 4, size=(16, 32, 32)).astype(np.float32)
            W(layout[0][0], x_bf_bits.tobytes())
            W(layout[1][0], x_f.tobytes())
            W(layout[2][0], _bf16_bits(act).tobytes())
            W(layout[3][0], b"".join(_bf16_bits(_tilize32(wts[i])).tobytes() for i in range(16)))
            for cb in (16, 17, 18):
                a, page, n = layout[cb]
                W(a, struct.pack("<I", POISON32) * (page * n // 4))
            # control list (self-feed fields: the controller pushes exactly the pages the op consumes)
            recs = []
            for o, n, k, a in ops:
                if o == "RECONFIG":
                    recs.append(D._rec("RECONFIG", k=0))
                elif o == "COPY":
                    recs.append(D._rec("COPY", n=n, feed_in=[(0, n)], feed_out=[(16, n)]))
                elif o == "ADD_SCALAR":
                    recs.append(D._rec("ADD_SCALAR", n=n, a=D._f32(a), feed_in=[(1, n)], feed_out=[(17, n)]))
                else:
                    recs.append(D._rec("MV_HIFI3", n=n, k=k, feed_in=[(2, k), (3, n * k)], feed_out=[(18, n)]))
            W(base + DYNB["OFF_COUNTERS"], b"\0" * 256)
            W(base + DYNB["OFF_CBCFG"], struct.pack("<144I", *words))
            W(base + DYNB["OFF_LIST"], D.pack_list(recs))
            t1 = time.time()
            ttnn.generic_op([block, backing, block], pd)
            ttnn.synchronize_device(mesh)
            r = {"t_run_s": round(time.time() - t1, 2), "records": len(recs)}
            cnt = struct.unpack("<64I", Rd(base + DYNB["OFF_COUNTERS"], 256))
            C = D.CNT
            r["done"] = [int(cnt[C[k]] == D.DONE_MAGIC) for k in ("PROG_BR", "PROG_NC", "PROG_TR0", "PROG_TR1", "PROG_TR2")]
            r["ops"] = [cnt[C[k]] for k in ("OPS_BR", "OPS_NC", "OPS_TR0", "OPS_TR1", "OPS_TR2")]
            r["feed"] = [cnt[C["FEED_IN"]], cnt[C["FEED_OUT"]]]
            want_in = n_copy + n_add + n_act + n_w
            want_out = n_copy + n_add + n_mv
            r["feed_ok"] = int(r["feed"] == [want_in, want_out])
            r["counts_ok"] = int(all(r["done"]) and len(set(r["ops"])) == 1 and r["ops"][0] == len(recs))
            # outputs
            out_bf = np.frombuffer(Rd(layout[16][0], 2048 * 16), np.uint16).reshape(16, 1024)
            r["copy_bitexact"] = int(np.array_equal(out_bf[:n_copy], x_bf_bits[:n_copy]))
            if not r["copy_bitexact"]:
                bad = np.argwhere(out_bf[:n_copy] != x_bf_bits[:n_copy])
                r["copy_bad"] = int(len(bad))
                r["copy_first"] = [[int(i), int(j), int(out_bf[i, j]), int(x_bf_bits[i, j])] for i, j in bad[:4]]
            r["copy_tail_poisoned"] = int(np.all(out_bf[n_copy:].view(np.uint32) == POISON32)) if n_copy < 16 else 1
            out_f = np.frombuffer(Rd(layout[17][0], 4096 * 8), np.float32).reshape(8, 1024)
            cs = []
            for o, n, k, a in ops:
                if o == "ADD_SCALAR":
                    cs += [a] * n
            exp_f = x_f[:n_add] + np.asarray(cs, np.float32)[:, None]
            r["add_bitexact"] = int(np.array_equal(out_f[:n_add].view(np.uint32), exp_f.view(np.uint32)))
            if not r["add_bitexact"]:
                bad = np.argwhere(out_f[:n_add] != exp_f)
                r["add_bad"] = int(len(bad))
                r["add_first"] = [[int(i), int(j), float(out_f[i, j]), float(exp_f[i, j]), float(x_f[i, j])]
                                  for i, j in bad[:4]]
            r["add_tail_poisoned"] = int(np.all(out_f[n_add:].view(np.uint32) == POISON32)) if n_add < 8 else 1
            out_mv = np.frombuffer(Rd(layout[18][0], 128 * 16), np.float32).reshape(16, 32)
            exp_mv, ai, wi = [], 0, 0
            for n, k in mv_ops:
                a = act[ai:ai + k]                    # k [1x32] tiles = a row of k*32
                for j in range(n):
                    w = wts[wi + j * k: wi + (j + 1) * k]   # k weight tiles [32 x 32] of output tile j
                    exp_mv.append(sum(a[t] @ w[t] for t in range(k)))
                ai += k
                wi += n * k
            exp_mv = np.asarray(exp_mv, np.float32)
            r["mv_bitexact"] = int(np.array_equal(out_mv[:n_mv].view(np.uint32), exp_mv.view(np.uint32)))
            r["mv_tail_poisoned"] = int(np.all(out_mv[n_mv:].view(np.uint32) == POISON32)) if n_mv < 16 else 1
            if not r["mv_bitexact"]:
                d = np.abs(out_mv[:n_mv] - exp_mv)
                r["mv_maxabs"] = float(d.max())
                r["mv_first"] = [out_mv[0, :4].tolist(), exp_mv[0, :4].tolist()]
            r["ok"] = int(r["counts_ok"] and r["feed_ok"] and r["copy_bitexact"] and r["add_bitexact"] and
                          r["mv_bitexact"] and r["copy_tail_poisoned"] and r["add_tail_poisoned"] and r["mv_tail_poisoned"])
            res["lists"][lname] = r
            log(f"dynb list {lname}: {json.dumps(r)}")
            json.dump(res, open(out_path, "w"))
    finally:
        ttnn.close_mesh_device(mesh)
    res["done"] = 1
    json.dump(res, open(out_path, "w"))


# ---------------------------------------------------------------------------------------------------------------------
# role smoke: every TRISC op of every role binary, self-fed, on the role's c04 cells (sim flavour)
# ---------------------------------------------------------------------------------------------------------------------
def child_smoke(out_path, skip):
    import ttnn
    import dmk_program as D
    plan = D.load_plan()
    res = json.load(open(out_path)) if os.path.exists(out_path) else {"mode": "smoke", "runs": {}}
    mesh = _open(ttnn, RING_C04)
    try:
        dev = int(mesh.get_device_ids()[0])
        arena, ready, cfg, got, ok = _lockstep(ttnn, mesh, plan)
        res["lockstep_addrs_match"] = ok
        cells = D.role_cells(plan, plan["d2h"]["io_chip_coord"])
        lists = D.smoke_lists()
        res["feed_check_errors"] = D.check_smoke_feeds(plan, lists)
        A = got["ARENA"]
        kw = dict(flavour="sim", flags=D.FLAG_SMOKE, maxit=1, ready_addr=got["READY"], d2h_addr=got["D2H_CFG"])
        io = [arena, ready, cfg, arena]
        vcs = {}

        def vc(x, y):
            if (x, y) not in vcs:
                c = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                vcs[(x, y)] = (c.x, c.y)
            return vcs[(x, y)]

        def setup(role, recs):
            rp = plan["roles"][role]
            off_cnt = D.region_off(plan, role, "counters")[0]
            off_cfg = D.region_off(plan, role, "cbcfg")[0]
            lo, cap = D.ctrl_list_addr_off(plan, role)
            blob = D.pack_list(recs)
            assert len(blob) <= cap, (role, len(blob), cap)
            tab = D.cbcfg_table(plan, role, A) if role in D.TRISC_ROLES else b""
            # reduce scaler tiles hold 1.0 (ttsim: 'tensix_gmpool: src_b_val must be 1.0f' for a MAX reduce)
            scal = [(off, total) for cb, off, total, fmt, page, npg, extra, why in
                    (D.cb_table(plan, role)[0] if role in D.TRISC_ROLES else []) if cb == 17]
            for x, y, _ in cells[role]:
                X, Y = vc(x, y)
                ttnn.cluster.write_to_core(dev, X, Y, A + off_cnt, b"\0" * 256)
                if tab:
                    ttnn.cluster.write_to_core(dev, X, Y, A + off_cfg, tab)
                for off, total in scal:
                    ttnn.cluster.write_to_core(dev, X, Y, A + off, struct.pack("<H", 0x3F80) * (total // 2))
                ttnn.cluster.write_to_core(dev, X, Y, A + lo, blob)
            return off_cnt

        def check(role, recs, off_cnt):
            C = D.CNT
            n = len(recs)
            want_in = sum(r[D.CR_FEED + 2 * i + 1] for r in recs for i in range(3) if r[D.CR_FEED + 2 * i] != D.FEED_NONE)
            want_out = sum(r[D.CR_FEED + 7 + 2 * i] for r in recs for i in range(2) if r[D.CR_FEED + 6 + 2 * i] != D.FEED_NONE)
            bad = []
            for x, y, name in cells[role]:
                X, Y = vc(x, y)
                cnt = struct.unpack("<64I", bytes(ttnn.cluster.read_from_core(dev, X, Y, A + off_cnt, 256)))
                progs = ["PROG_BR", "PROG_NC"] + (["PROG_TR0", "PROG_TR1", "PROG_TR2"] if role in D.TRISC_ROLES else [])
                opsk = ["OPS_BR", "OPS_NC"] + (["OPS_TR0", "OPS_TR1", "OPS_TR2"] if role in D.TRISC_ROLES else [])
                done = all(cnt[C[k]] == D.DONE_MAGIC for k in progs)
                ops = [cnt[C[k]] for k in opsk]
                feed = [cnt[C["FEED_IN"]], cnt[C["FEED_OUT"]]]
                if not done or any(o != n for o in ops) or (role in D.TRISC_ROLES and feed != [want_in, want_out]):
                    bad.append(dict(cell=name, done=int(done), ops=ops, feed=feed, want=[n, want_in, want_out]))
            return bad

        def launch(key, build, role_set, recs_by_role):
            if key in skip or (key in res["runs"] and res["runs"][key].get("ok")):
                return
            res["inflight"] = key
            json.dump(res, open(out_path, "w"))
            t1 = time.time()
            offs = {r: setup(r, recs_by_role[r]) for r in role_set}
            pd = build()
            ttnn.generic_op(io, pd)
            ttnn.synchronize_device(mesh)
            bad = []
            for r in role_set:
                bad += check(r, recs_by_role[r], offs[r])
            res["runs"][key] = {"ok": int(not bad), "bad": bad[:4], "t_s": round(time.time() - t1, 2),
                                "records": {r: len(recs_by_role[r]) for r in role_set}}
            res["inflight"] = None
            log(f"smoke {key}: {'ok' if not bad else 'BAD ' + json.dumps(bad[:2])} ({res['runs'][key]['t_s']} s)")
            json.dump(res, open(out_path, "w"))

        # 1) per op, per role: [RECONFIG, op] -> attributes a sim abort / hang to one op
        for role in [r for r in D.ROLES if r in cells]:
            recs = lists[role]
            ops = [i for i, r in enumerate(recs) if r[0] != D.OP["RECONFIG"]]
            for i in ops:
                one = [D._rec("RECONFIG", k=0), recs[i]] if role in D.TRISC_ROLES else [recs[i]]
                name = [k for k, v in D.OP.items() if v == recs[i][0]][0]
                key = f"op/{role}/{i}/{name}"
                launch(key, lambda role=role: D.build_role_program(ttnn, plan, role, cells[role], arena, **kw)[0],
                       [role], {role: one})
        # 2) the whole list of every role (phase groups separated by CB reconfigs)
        for role in [r for r in D.ROLES if r in cells]:
            launch(f"role/{role}", lambda role=role: D.build_role_program(ttnn, plan, role, cells[role], arena, **kw)[0],
                   [role], {role: lists[role]})
        # 3) the whole chip: every role group in ONE program (the megakernel's program config), every list at once
        roles = [r for r in D.ROLES if r in cells]
        launch("chip", lambda: D.build_chip_program(ttnn, plan, cells, arena, **kw)[0], roles, lists)
    finally:
        ttnn.close_mesh_device(mesh)
    res["done"] = 1
    json.dump(res, open(out_path, "w"))


# =====================================================================================================================
# PARENT side
# =====================================================================================================================
def child_env(flavour, watcher=False):
    env = dict(os.environ)
    env["TT_METAL_CACHE"] = os.path.join(CACHE_BASE, "watch" if watcher else flavour)
    env["TT_METAL_LOGS_PATH"] = os.path.join(CACHE_BASE, "logs_watch" if watcher else f"logs_{flavour}")
    if watcher:   # runtime stack painting (stack_usage.h): cross-check of the static stack analysis
        env["TT_METAL_WATCHER"] = "5"
        env["TT_METAL_WATCHER_APPEND"] = "0"
    if flavour == "cards":
        env.pop("TT_METAL_DISABLE_SFPLOADMACRO", None)   # the cards build key (SFPLOADMACRO enabled)
    else:
        env["TT_METAL_DISABLE_SFPLOADMACRO"] = "1"
    return env


def run_child(args, flavour, timeout_s, tag, watcher=False):
    out = os.path.join(CACHE_BASE, f"{tag}.json")
    cmd = [sys.executable, os.path.abspath(__file__), "--child"] + args + ["--out", out]
    log(f"child {tag}: {' '.join(args)} (timeout {timeout_s} s)")
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=child_env(flavour, watcher), capture_output=True, text=True, timeout=timeout_s)
        rc, tail = p.returncode, (p.stdout + p.stderr)[-6000:]
        hung = 0
    except subprocess.TimeoutExpired as e:
        rc, hung = -9, 1
        tail = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))[-4000:]
    for line in tail.split("\n"):
        if line.startswith("[k01"):
            print("   " + line, flush=True)
    res = json.load(open(out)) if os.path.exists(out) else {}
    res["_rc"], res["_hung"], res["_t_s"] = rc, hung, round(time.time() - t0, 1)
    if rc != 0:
        res["_tail"] = [l for l in tail.split("\n") if "ERROR" in l or "error" in l or "Error" in l][-8:] or \
            tail.split("\n")[-8:]
    return res, out


def git_rev():
    try:
        from mesh_common import git_rev as g
        return g()
    except Exception:   # noqa: BLE001
        return ""


def sha12(p):
    import hashlib
    try:
        return hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]
    except OSError:
        return None


def elf_records(flavour, names):
    import elf_census as E
    root = os.path.join(CACHE_BASE, flavour)
    recs = {}
    fw_cache = {}
    for name in names:
        el = E.find_kernel_elfs(root, name)
        for risc, paths in el.items():
            p = paths[0]
            fwp = E.find_fw(root, p)
            if fwp not in fw_cache:
                fw_cache[fwp] = E.fw_frame(fwp, risc) if fwp else None
            r = E.analyse(p, risc, fw_cache[fwp])
            r["n_builds"] = len(paths)
            r["elf"] = os.path.relpath(p, root)
            recs[f"{name}/{risc}"] = r
    return recs


_WLINE = re.compile(r"(BRISC|NCRISC|TRISC0|TRISC1|TRISC2) highest stack usage: (\d+) bytes free")


def watcher_vs_static(dynw):
    """parse the watcher's last 'Stack usage summary' for the dynb run and compare every RISC with the static
    prediction on the SAME (watcher-built) ELFs: predicted free = (initial sp - firmware frames) - __stack_base -
    static kernel depth must be <= the measured free bytes (static analysis = an upper bound of the real usage)."""
    import elf_census as E
    out = {"dynb_ok": int(all(v.get("ok") for v in dynw.get("lists", {}).values()) and len(dynw.get("lists", {})) == 2)}
    log_p = os.path.join(CACHE_BASE, "logs_watch", "generated", "watcher", "watcher.log")
    if not os.path.exists(log_p):
        out["error"] = f"no watcher log at {log_p}"
        return out
    txt = open(log_p, errors="replace").read()
    last = txt.rsplit("Stack usage summary:", 1)[-1]
    free = {m.group(1).lower(): int(m.group(2)) for m in _WLINE.finditer(last)}
    root = os.path.join(CACHE_BASE, "watch")
    el = E.find_kernel_elfs(root, "dynb")
    rows = {}
    for risc, paths in el.items():
        p = paths[0]
        elf = E.parse_elf(p)
        sb = next((s["value"] for s in elf["symbols"] if s["name"] == "__stack_base"), None)
        fwp = E.find_fw(root, p)
        fw = E.fw_frame(fwp, risc) if fwp else {"fw_frames": 0}
        st = E.stack_analysis(elf, E.disasm(p))
        top = E.LOCAL_BASE + E.LOCAL_SIZE[risc]
        pred = (top - fw["fw_frames"]) - sb - st["depth"] if sb and st.get("depth") is not None else None
        meas = free.get(risc)
        rows[risc] = dict(static_depth=st.get("depth"), fw_frames=fw["fw_frames"], predicted_free=pred,
                          watcher_free=meas, ok=int(pred is not None and meas is not None and pred <= meas))
    out["rows"] = rows
    return out


def main():
    import dmk_program as D
    m = {"role_kernels_compiled_frac": 0.0, "ncrisc_text_kib_max": 99.0, "trisc_stack_ok": 0, "no_amo_symbols": 0,
         "trisc_dynamic_bounds_ok": 0, "kernel_config_ring_fit": 0}
    metrics_path = os.environ.get("MK_METRICS", os.path.join(CACHE_BASE, "metrics.json"))

    def write():
        os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
        json.dump(m, open(metrics_path, "w"), indent=1)

    t0 = time.time()
    plan = D.load_plan()
    kfiles = sorted(os.path.join("mk/kernels/dmk", f) for f in os.listdir(os.path.join(MK, "kernels", "dmk")))
    m.update(_git=git_rev(), _inputs={"plan_sha": sha12(D.PLAN_PATH), "plan_git": plan.get("git"),
                                      "tt_metal_rev": plan["inputs"].get("tt_metal_rev"),
                                      "kernels": {f: sha12(os.path.join(os.path.dirname(MK), f)) for f in kfiles}},
             _notes="", smoke=int(SMOKE))
    write()
    if os.path.isdir(CACHE_BASE):
        shutil.rmtree(CACHE_BASE, ignore_errors=True)   # fresh JIT caches: every binary is built by THIS run
    os.makedirs(CACHE_BASE, exist_ok=True)
    try:
        # ---- 1) build + sizes (1 KiB ring) and fit (c04 ring), both flavours --------------------------------------
        sizes, fits = {}, {}
        for fl in ("sim", "cards"):
            sizes[fl], _ = run_child(["sizes", fl], fl, 1800, f"sizes_{fl}")
            fits[fl], _ = run_child(["fit", fl], fl, 1200, f"fit_{fl}")
            m[f"t_build_{fl}_s"] = sizes[fl].get("_t_s")
            write()
        # ---- 2) bracket control on the measured whole-chip program -------------------------------------------------
        brackets = {}
        for fl in ("sim", "cards"):
            chip = sizes[fl].get("programs", {}).get("chip", {})
            pb = chip.get("program_bytes")
            if pb:
                r_fit = (pb + 31) // 32 * 32
                lo, _ = run_child(["bracket", fl, str(r_fit - 32)], fl, 900, f"bracket_lo_{fl}")
                hi, _ = run_child(["bracket", fl, str(r_fit)], fl, 900, f"bracket_hi_{fl}")
                brackets[fl] = dict(program_bytes=pb, ring_lo=r_fit - 32, ring_hi=r_fit,
                                    lo_refused=int(lo.get("programs", {}).get("chip", {}).get("ok") == 0 and
                                                   lo.get("programs", {}).get("chip", {}).get("overflow") == 1),
                                    hi_accepted=int(hi.get("programs", {}).get("chip", {}).get("ok") == 1))
        # ---- 3) dynamic bounds + fp32-Dst smoke (sim flavour) --------------------------------------------------------
        dyn, _ = run_child(["dynb", "sim"], "sim", 900, "dynb_sim")
        # ---- 3b) the same test under the watcher: runtime stack usage of every RISC vs the static analysis --------
        dynw, _ = run_child(["dynb", "sim"], "sim", 1200, "dynb_watch", watcher=True)
        # ---- 4) role smoke (sim flavour), with restarts past aborted / hung items ----------------------------------
        smoke_out = os.path.join(CACHE_BASE, "smoke_sim.json")
        skipped = []
        smoke = {}
        for attempt in range(6):
            args = ["smoke", "sim"] + (["--skip", ",".join(skipped)] if skipped else [])
            smoke, _ = run_child(args, "sim", 2400, "smoke_sim")
            if smoke.get("done"):
                break
            bad = smoke.get("inflight")
            if not bad:
                break
            skipped.append(bad)
            smoke.setdefault("aborted", {})[bad] = {"rc": smoke.get("_rc"), "hung": smoke.get("_hung"),
                                                    "tail": smoke.get("_tail")}
            json.dump(smoke, open(smoke_out, "w"))
            log(f"smoke item {bad} {'hung' if smoke.get('_hung') else 'aborted'} -> restart without it")
        smoke["skipped"] = skipped
        # ---- 5) static ELF census of every binary of both flavours -------------------------------------------------
        role_names = [f"dmk_{r.lower()}" for r in D.ROLES]
        elfs = {fl: elf_records(fl, role_names + CENSUS_KERNELS + ["neg_stack"]) for fl in ("sim", "cards")}
        watch = watcher_vs_static(dynw)
        # ======================================================================================================
        # metrics
        # ======================================================================================================
        exp = {f"dmk_{r.lower()}": (["brisc", "ncrisc", "trisc0", "trisc1", "trisc2"] if r in D.TRISC_ROLES
                                    else ["brisc", "ncrisc"]) for r in D.ROLES}
        exp["vendor_b1"] = ["brisc", "ncrisc", "trisc0", "trisc1", "trisc2"]
        n_exp = n_ok = 0
        missing = []
        for fl in ("sim", "cards"):
            for kname, riscs in exp.items():
                prog = (sizes[fl].get("programs", {}).get(f"role_{kname[4:].upper()}") if kname.startswith("dmk_")
                        else sizes[fl].get("programs", {}).get(kname)) or {}
                built = bool(prog.get("ok") or prog.get("overflow"))   # an overflow report = compiled + linked
                for risc in riscs:
                    n_exp += 1
                    if built and f"{kname}/{risc}" in elfs[fl]:
                        n_ok += 1
                    else:
                        missing.append(f"{fl}:{kname}/{risc}")
        m["role_kernels_compiled_frac"] = round(n_ok / n_exp, 4) if n_exp else 0.0
        m["binaries_expected"], m["binaries_built"], m["binaries_missing"] = n_exp, n_ok, missing[:20]
        # NCRISC text
        nc = {f"{fl}:{k}": r["text"] for fl in elfs for k, r in elfs[fl].items()
              if r["risc"] == "ncrisc" and not k.startswith("neg_")}
        m["ncrisc_text_bytes"] = nc
        m["ncrisc_text_kib_max"] = round(max(nc.values()) / 1024, 3) if nc else 99.0
        # TRISC local memory (budget) + negative control
        tr = {}
        trisc_ok = bool(elfs["sim"]) and bool(elfs["cards"])
        for fl in elfs:
            for k, r in elfs[fl].items():
                if not r["risc"].startswith("trisc") or k.startswith("neg_"):
                    continue
                tr[f"{fl}:{k}"] = dict(data_bss=r["data"] + r["bss"], stack=r["stack"].get("depth"),
                                       fw_frames=r["fw_frames"], use=r.get("local_use"), total=r.get("local_total"),
                                       budget=r.get("budget"), ok=r.get("budget_ok", 0),
                                       indirect=r["stack"].get("indirect_calls"), recursion=r["stack"].get("recursion"))
                trisc_ok = trisc_ok and bool(r.get("budget_ok"))
        neg_stack = elfs["sim"].get("neg_stack/trisc0", {})
        m["neg_stack_flagged"] = int(neg_stack.get("budget_ok") == 0 and (neg_stack.get("local_use") or 0) > 1000)
        m["trisc_local"] = tr
        for rk in ("trisc0", "trisc1", "trisc2"):
            vals = [v["use"] for k, v in tr.items() if k.endswith(rk) and v["use"] is not None]
            m[f"{rk}_use_bytes_max"] = max(vals) if vals else None
        m["stack_watcher"] = watch
        m["stack_static_covers_runtime"] = int(bool(watch.get("rows")) and all(v["ok"] for v in watch["rows"].values()))
        m["trisc_stack_ok"] = int(trisc_ok and m["neg_stack_flagged"] == 1 and m["stack_static_covers_runtime"] == 1)
        # DM local memory (report)
        m["dm_local_total_bytes_max"] = max((r.get("local_total") or 0) for fl in elfs for k, r in elfs[fl].items()
                                            if r["risc"] in ("brisc", "ncrisc") and not k.startswith("neg_"))
        m["dm_local_ok"] = int(all(r.get("local_ok", 0) for fl in elfs for k, r in elfs[fl].items()
                                   if r["risc"] in ("brisc", "ncrisc") and not k.startswith("neg_")))
        # AMO / atomics / soft-float
        amo = sum(r["amo_insns"] for fl in elfs for r in elfs[fl].values())
        atom = sorted({s for fl in elfs for r in elfs[fl].values() for s in r["atomic_syms"]})
        soft = {f"{fl}:{k}": r["softfloat_syms"] for fl in elfs for k, r in elfs[fl].items() if r["softfloat_syms"]}
        neg_amo = sizes["sim"].get("neg", {}).get("neg_amo", {})
        m["neg_amo_link_refused"] = int(neg_amo.get("built") == 0 and any("__atomic" in e for e in neg_amo.get("error", [])))
        m["amo_insns_total"], m["atomic_symbols"], m["softfloat_symbols"] = amo, atom, soft
        m["no_amo_symbols"] = int(amo == 0 and not atom and m["neg_amo_link_refused"] == 1)
        neg_nc = sizes["sim"].get("neg", {}).get("neg_ncrisc_big", {})
        m["neg_ncrisc_iram_refused"] = int(neg_nc.get("built") == 0 and any("overflows" in e for e in neg_nc.get("error", [])))
        # dynamic bounds
        lists = dyn.get("lists", {})
        m["dynb"] = lists
        m["dynb_ok"] = int(len(lists) == 2 and all(v.get("ok") for v in lists.values()))
        runs = smoke.get("runs", {})
        m["smoke_runs"] = {k: {kk: v.get(kk) for kk in ("ok", "t_s", "bad")} for k, v in runs.items()}
        m["smoke_aborted"] = smoke.get("aborted", {})
        m["smoke_skipped"] = skipped
        role_ok = {r: int(runs.get(f"role/{r}", {}).get("ok", 0)) for r in D.ROLES}
        m["smoke_role_ok"] = role_ok
        m["smoke_chip_ok"] = int(runs.get("chip", {}).get("ok", 0))
        m["smoke_ops_ok"] = sum(1 for k, v in runs.items() if k.startswith("op/") and v.get("ok"))
        m["smoke_ops_total"] = sum(1 for k in runs if k.startswith("op/")) + len(skipped)
        m["smoke_feed_check_errors"] = smoke.get("feed_check_errors")
        m["trisc_dynamic_bounds_ok"] = int(m["dynb_ok"] and all(role_ok.values()) and m["smoke_chip_ok"])
        # fp32-Dst smoke -> sim build flavour
        mv_ok = int(m["dynb_ok"] and all(v.get("mv_bitexact") for v in lists.values()))
        add_ok = int(all(v.get("add_bitexact") for v in lists.values()) if lists else 0)
        m["sim_fp32_dest_smoke_ok"] = mv_ok
        m["sim_u2d_q04_variant_ok"] = add_ok
        flavour = "fp32_dest+u2d_q04" if (mv_ok and add_ok) else ("fp16_dest" if not mv_ok else "fp32_dest_no_u2d")
        m["sim_build_flavour"] = flavour
        # kernel-config ring
        ring = {}
        fit_ok = True
        for fl in ("sim", "cards"):
            for name, r in sizes[fl].get("programs", {}).items():
                f = fits[fl].get("programs", {}).get(name, {})
                ring[f"{fl}:{name}"] = dict(bytes=r.get("program_bytes"), rta=r.get("runtime_args"),
                                            sem=r.get("semaphores"), cb=r.get("circular_buffers"),
                                            text=r.get("kernel_text"), brisc=r.get("brisc"), ncrisc=r.get("ncrisc"),
                                            trisc0=r.get("trisc0"), trisc1=r.get("trisc1"), trisc2=r.get("trisc2"),
                                            fit_c04=f.get("ok", 0))
                if name.startswith("role_") or name == "chip":
                    fit_ok = fit_ok and bool(f.get("ok")) and (r.get("program_bytes") or 1 << 30) <= RING_C04
        m["kernel_config"] = ring
        m["kernel_config_bracket"] = brackets
        bracket_ok = len(brackets) == 2 and all(b["lo_refused"] and b["hi_accepted"] for b in brackets.values())
        chip_bytes = [r["bytes"] for k, r in ring.items() if k.endswith(":chip") and r["bytes"]]
        m["kernel_config_chip_bytes_max"] = max(chip_bytes) if chip_bytes else None
        m["kernel_config_ring_bytes"] = RING_C04
        if chip_bytes:
            m["kernel_config_margin_bytes"] = RING_C04 - max(chip_bytes)
            m["kernel_config_ring_kib_needed_25pct"] = round(max(chip_bytes) * 1.25 / 1024, 1)
        m["kernel_config_ring_fit"] = int(fit_ok and bracket_ok and len(chip_bytes) == 2)
        # CBs (32 per core on WH) + plan gaps
        cbmax, extras = 0, {}
        for r in D.ROLES:
            if r in D.TRISC_ROLES:
                tab, _ = D.cb_table(plan, r)
                cbmax = max(cbmax, max(e[0] for e in tab) + 1)
                ex = [f"CB{e[0]} {e[7]}" for e in tab if e[6]]
                if ex:
                    extras[r] = ex
        m["cb_ids_max"] = cbmax
        m["cb_limit_ok"] = int(cbmax <= 32)
        m["plan_gap_extra_cbs"] = extras
        m["lockstep_addrs_match"] = int(sizes["sim"].get("lockstep_addrs_match", 0) and smoke.get("lockstep_addrs_match", 0))
        m["vendor_b1_ok"] = int(all(sizes[fl].get("programs", {}).get("vendor_b1", {}).get("ok") is not None and
                                    (sizes[fl]["programs"]["vendor_b1"].get("overflow") or
                                     sizes[fl]["programs"]["vendor_b1"].get("ok")) for fl in sizes))
        m["children"] = {k: {"rc": v.get("_rc"), "hung": v.get("_hung"), "t_s": v.get("_t_s"), "tail": v.get("_tail")}
                         for k, v in [("sizes_sim", sizes["sim"]), ("sizes_cards", sizes["cards"]),
                                      ("fit_sim", fits["sim"]), ("fit_cards", fits["cards"]), ("dynb", dyn),
                                      ("smoke", smoke)]}
        m["elf"] = {fl: {k: {kk: r.get(kk) for kk in ("text", "data", "bss", "fw_data", "fw_frames", "local_use",
                                                      "local_total", "amo_insns", "n_builds")} | {
            "stack": r["stack"].get("depth"), "frames": r["stack"].get("biggest_frames")} for k, r in elfs[fl].items()}
                    for fl in elfs}
        m["_decisions"] = {"sim_build_flavour": flavour,
                           "kernel_config_ring_bytes_measured_max": m.get("kernel_config_chip_bytes_max")}
        m["_files"] = sorted(set(kfiles + [
            "mk/kernels/vendor/b1/" + f for f in os.listdir(os.path.join(MK, "kernels", "vendor", "b1"))] + [
            "mk/kernels/census/" + f for f in os.listdir(HERE) if f.endswith((".py", ".cpp"))] + [
            "mk/engine/dmk_program.py"]))
        m["_notes"] = ("ttsim wh1 (1 chip, slow dispatch), c04 plan chip coord %d role map (63 cells). KiB = 1024 B. "
                       "Binaries: both flavours (sim: DISABLE_SFPLOADMACRO + MK_U2D=2; cards: stock, compile only). "
                       "Ring bytes = program.cpp finalize_offsets total (binaries + RTAs + semaphores + CB configs, "
                       "TT_FATAL breakdown against a 1 KiB ring); fit = prepare_generic_op under worker_l1_size "
                       "1,300,128 (163,840 B ring). TRISC budget = kernel .data+.bss + static max stack (call graph) "
                       "+ firmware frames (main -> kernel _start); limits 972 B (TRISC0/2), 2048 B (TRISC1), physical "
                       "2048 B incl. firmware data. Role ops are the real LLK sequences; numerics belong to the "
                       "k-stages (SIZE-PROXY: MX LUT table)." % plan["d2h"]["io_chip_coord"])
    except Exception as e:   # noqa: BLE001
        m["error"] = f"{type(e).__name__}: {e}"[:800]
        traceback.print_exc()
    m["t_total_s"] = round(time.time() - t0, 1)
    write()
    log("METRICS " + json.dumps({k: m[k] for k in ("role_kernels_compiled_frac", "ncrisc_text_kib_max",
                                                    "trisc_stack_ok", "no_amo_symbols", "trisc_dynamic_bounds_ok",
                                                    "kernel_config_ring_fit")}))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0)
    if "--child" in sys.argv:
        a = sys.argv[sys.argv.index("--child") + 1:]
        out = a[a.index("--out") + 1]
        mode = a[0]
        try:
            if mode in ("sizes", "fit"):
                child_prepare(mode, a[1], out)
            elif mode == "bracket":
                child_prepare("bracket", a[1], out, ring=int(a[2]))
            elif mode == "dynb":
                child_dynb(a[1], out)
            elif mode == "smoke":
                skip = a[a.index("--skip") + 1].split(",") if "--skip" in a else []
                child_smoke(out, set(skip))
            sys.exit(0)
        except SystemExit:
            raise
        except BaseException:   # noqa: BLE001
            traceback.print_exc()
            sys.exit(1)
    main()
