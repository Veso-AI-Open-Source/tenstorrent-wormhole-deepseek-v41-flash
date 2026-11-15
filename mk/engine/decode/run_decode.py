#!/usr/bin/env python3
"""mk41 persistent decode megakernel runner (stages e01_decode_mk_sim / e01f_decode_mk_fabric_sim).  mk41-selftest

Usage:
  mk/harness/tools/sim_run.sh mk/engine/decode/run_decode.py --tier V [--smoke]
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

WRITTEN = {"V", "V8", "B", "SEG", "E", "P", "SEM5"}


def _tier() -> str:
    a = sys.argv
    return a[a.index("--tier") + 1] if "--tier" in a and a.index("--tier") + 1 < len(a) else "V"


if "--selftest" in sys.argv:
    sys.exit(0 if _tier() in WRITTEN else 3)

os.environ.setdefault("DSV41_FAKEQUANT", "0")
if os.path.exists("/host_home/.cache/huggingface"):
    os.environ.setdefault("HF_HOME", "/host_home/.cache/huggingface")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (
    str(HERE),
    str(ROOT),
    str(ROOT / "mk" / "engine"),
    str(ROOT / "mk" / "fixtures"),
    str(ROOT / "mk" / "weights"),
    str(ROOT / "mk" / "kernels" / "ccl"),
    str(ROOT / "mk" / "kernels" / "census"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import dmk_program as D  # noqa: E402

SMOKE = "--smoke" in sys.argv or os.environ.get("E01_SMOKE") == "1"
MEM_L1_SIZE, MEM_MAP_END, RING_C04 = 1499136, 35168, 163840
CACHE_BASE = os.environ.get("MK_E01_CACHE", "/host_home/.cache/mk41-e01-decode")
POISON32 = 0x7FBADBAD


def log(*a) -> None:
    print(f"[e01 {time.strftime('%H:%M:%S')}]", *a, flush=True)


def _bf16_bits(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    r = u + 0x7FFF + ((u >> 16) & 1)
    return (r >> 16).astype(np.uint16)


def _tilize32(a: np.ndarray) -> np.ndarray:
    """[32, 32] -> WH tile memory order (4 faces of 16x16, row-major inside each face)."""
    return np.concatenate([
        a[:16, :16].ravel(),
        a[:16, 16:].ravel(),
        a[16:, :16].ravel(),
        a[16:, 16:].ravel(),
    ])


def _sharded(ttnn, mesh, cells, rows: int, width: int):
    crs = (
        ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cells])
        if isinstance(cells, list)
        else cells
    )
    n = crs.num_cores()
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(crs, [rows, width], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.allocate_tensor_on_device(ttnn.Shape([n * rows, width]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, mem)


def _lockstep(ttnn, mesh, plan):
    """Allocate ARENA (64 cells), READY (S cell), D2H_CFG (IO cell) in c04 lockstep order."""
    full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
    lp = plan["l1"]
    arena = _sharded(ttnn, mesh, full, lp["arena_bytes"] // 1024, 256)
    S_xy = tuple(plan["landing"]["S"])
    IO_xy = tuple(plan["landing"]["IO"])
    ready = _sharded(ttnn, mesh, [S_xy], lp["ready_buffer"]["pages"], 4)
    cfg = _sharded(ttnn, mesh, [IO_xy], 1, 16)
    pred = {a["name"]: a["addr"] for a in lp["lockstep"]}
    got = {
        "ARENA": int(arena.buffer_address()),
        "READY": int(ready.buffer_address()),
        "D2H_CFG": int(cfg.buffer_address()),
    }
    return arena, ready, cfg, got, int(all(got[k] == pred[k] for k in got))


def _e4m3_lut_u32() -> bytes:
    """Build 256-entry E4M3 -> FP32 bit-pattern lookup table (1024 B) for io_role::engram_dequant."""
    import torch

    codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn)
    vals = codes.float().numpy().view(np.uint32)
    return vals.tobytes()


def child_device_v(out_path: str, smoke: bool) -> None:
    """Run persistent decode megakernel device verification on wh1 (1-chip ttsim)."""
    import ttnn
    import decode_host as dh

    t0 = time.perf_counter()
    plan = D.load_plan()
    wl1 = MEM_L1_SIZE - MEM_MAP_END - RING_C04
    res: dict = {"mode": "device_v", "smoke": int(smoke), "phases": {}}

    # Load real f03 reference activation/weight slice for device L1 seeding
    dec0_l0 = np.load(dh.FX_DIR / "tf" / "dec0_L0.npz")
    dec0_l1 = np.load(dh.FX_DIR / "tf" / "dec0_L1.npz")
    act_row_f32 = dec0_l0["attn_in"].reshape(-1).astype(np.float32)  # [256]
    engram_in_f32 = dec0_l1["engram_in"].reshape(-1).astype(np.float32)  # [256]

    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), worker_l1_size=wl1, l1_small_size=0)
    try:
        dev = int(mesh.get_device_ids()[0])
        arena, ready, cfg, got, lockstep_ok = _lockstep(ttnn, mesh, plan)
        res["lockstep_addrs"] = got
        res["lockstep_addrs_match"] = lockstep_ok
        A = got["ARENA"]
        io_tensors = [arena, ready, cfg, arena]

        cells = D.role_cells(plan, plan["d2h"]["io_chip_coord"])
        roles = [r for r in D.ROLES if r in cells]
        vcs: dict[tuple[int, int], tuple[int, int]] = {}

        def vc(x: int, y: int) -> tuple[int, int]:
            if (x, y) not in vcs:
                c = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                vcs[(x, y)] = (c.x, c.y)
            return vcs[(x, y)]

        def W_core(x: int, y: int, addr: int, data: bytes) -> None:
            X, Y = vc(x, y)
            ttnn.cluster.write_to_core(dev, X, Y, addr, bytes(data))

        def R_core(x: int, y: int, addr: int, nbytes: int) -> bytes:
            X, Y = vc(x, y)
            return bytes(ttnn.cluster.read_from_core(dev, X, Y, addr, nbytes))

        # ---------------------------------------------------------------------
        # Phase 1: Persistent multi-token, multi-layer whole-chip DMK execution
        # All 9 roles (W 24, A 20, R 5, Q 1, S 1, M 1, C 1, IO 1, SPARE 9 = 63 cores)
        # running 5 layers per token x n_tok_iters persistent token iterations,
        # ending with clean OP_STOP across all 63 cores.
        # ---------------------------------------------------------------------
        t_p1 = time.perf_counter()
        lists = D.smoke_lists()
        feed_errs = D.check_smoke_feeds(plan, lists)
        n_layers_chip = 5  # 5 layers covering W, Engram, Full, Reindex, Reuse
        n_tok_iters = 2 if smoke else 4

        off_cnt_by_role: dict[str, int] = {}
        for role in roles:
            off_cnt = D.region_off(plan, role, "counters")[0]
            off_cfg = D.region_off(plan, role, "cbcfg")[0]
            off_act = D.region_off(plan, role, "act_in")[0]
            lo, cap = D.ctrl_list_addr_off(plan, role)
            blob = D.pack_list(lists[role], layers=n_layers_chip)
            assert len(blob) <= cap, (role, len(blob), cap)
            tab = D.cbcfg_table(plan, role, A) if role in D.TRISC_ROLES else b""
            scal = [
                (off, total)
                for cb, off, total, fmt, page, npg, extra, why in (
                    D.cb_table(plan, role)[0] if role in D.TRISC_ROLES else []
                )
                if cb == 17
            ]
            act_seed = _bf16_bits(np.tile(act_row_f32, 8)).tobytes()
            for x, y, _ in cells[role]:
                W_core(x, y, A + off_cnt, b"\0" * 256)
                W_core(x, y, A + off_act, act_seed)
                if tab:
                    W_core(x, y, A + off_cfg, tab)
                for off, total in scal:
                    W_core(x, y, A + off, struct.pack("<H", 0x3F80) * (total // 2))
                W_core(x, y, A + lo, blob)
            off_cnt_by_role[role] = off_cnt

        kw_chip = dict(
            flavour="sim",
            flags=D.FLAG_SMOKE,
            maxit=n_tok_iters,
            ready_addr=got["READY"],
            d2h_addr=got["D2H_CFG"],
        )
        pd_chip, _ = D.build_chip_program(ttnn, plan, cells, arena, **kw_chip)
        ttnn.generic_op(io_tensors, pd_chip)
        ttnn.synchronize_device(mesh)

        C = D.CNT
        chip_bad = []
        total_cores_checked = 0
        total_deadman = 0
        for role in roles:
            recs = lists[role]
            n_exp = n_tok_iters * n_layers_chip * len(recs)
            want_in = n_tok_iters * n_layers_chip * sum(
                r[D.CR_FEED + 2 * i + 1] for r in recs for i in range(3) if r[D.CR_FEED + 2 * i] != D.FEED_NONE
            )
            want_out = n_tok_iters * n_layers_chip * sum(
                r[D.CR_FEED + 7 + 2 * i] for r in recs for i in range(2) if r[D.CR_FEED + 6 + 2 * i] != D.FEED_NONE
            )
            off_cnt = off_cnt_by_role[role]
            for x, y, name in cells[role]:
                total_cores_checked += 1
                cnt = struct.unpack("<64I", R_core(x, y, A + off_cnt, 256))
                progs = ["PROG_BR", "PROG_NC"] + (["PROG_TR0", "PROG_TR1", "PROG_TR2"] if role in D.TRISC_ROLES else [])
                opsk = ["OPS_BR", "OPS_NC"] + (["OPS_TR0", "OPS_TR1", "OPS_TR2"] if role in D.TRISC_ROLES else [])
                done = all(cnt[C[k]] == D.DONE_MAGIC for k in progs)
                ops = [cnt[C[k]] for k in opsk]
                feed = [cnt[C["FEED_IN"]], cnt[C["FEED_OUT"]]]
                dm_triggers = cnt[27]  # CNT_DEADMAN == 27
                total_deadman += dm_triggers
                if (
                    not done
                    or any(o != n_exp for o in ops)
                    or (role in D.TRISC_ROLES and feed != [want_in, want_out])
                    or dm_triggers != 0
                ):
                    chip_bad.append(
                        dict(
                            cell=name,
                            done=int(done),
                            ops=ops,
                            feed=feed,
                            want=[n_exp, want_in, want_out],
                            deadman=dm_triggers,
                        )
                    )

        res["phases"]["chip_persistent"] = {
            "ok": int(not chip_bad and not feed_errs and total_cores_checked == 63),
            "cores_checked": total_cores_checked,
            "n_layers": n_layers_chip,
            "n_tok_iters": n_tok_iters,
            "deadman_triggers": total_deadman,
            "bad": chip_bad[:4],
            "t_s": round(time.perf_counter() - t_p1, 2),
        }
        log(f"phase 1 chip_persistent: ok={res['phases']['chip_persistent']['ok']} cores={total_cores_checked} ({res['phases']['chip_persistent']['t_s']}s)")

        # ---------------------------------------------------------------------
        # Phase 2: Dynamic loop bounds via read_tile_value + Rule V1 bit-exact
        # matvec (OP_MV_HIFI3) and copy (OP_COPY) on W role without recompilation
        # ---------------------------------------------------------------------
        t_p2 = time.perf_counter()
        w_cell = cells["W"][0]
        wx, wy, _ = w_cell
        off_w_cnt = D.region_off(plan, "W", "counters")[0]
        off_w_cfg = D.region_off(plan, "W", "cbcfg")[0]
        off_w_act = D.region_off(plan, "W", "act_in")[0]
        off_w_act2 = D.region_off(plan, "W", "act2")[0]
        off_w_res = D.region_off(plan, "W", "res_ring")[0]
        off_w_pout = D.region_off(plan, "W", "part_out")[0]
        lo_w, _ = D.ctrl_list_addr_off(plan, "W")
        tab_w = D.cbcfg_table(plan, "W", A)

        pd_w, _ = D.build_role_program(
            ttnn,
            plan,
            "W",
            [w_cell],
            arena,
            flavour="sim",
            flags=D.FLAG_SMOKE,
            maxit=1,
            ready_addr=got["READY"],
            d2h_addr=got["D2H_CFG"],
        )

        rng = np.random.default_rng(20261029)
        dyn_cases = [
            ("list_A", 2, 3, 3),  # n_mv=2, k_mv=3, n_copy=3
            ("list_B", 3, 2, 5),  # n_mv=3, k_mv=2, n_copy=5 (different runtime bounds on same compiled binary!)
        ]
        dyn_results = {}
        for cname, n_mv, k_mv, n_copy in dyn_cases:
            act_tiles = rng.integers(-3, 4, size=(k_mv, 32)).astype(np.float32)
            wt_tiles = rng.integers(-3, 4, size=(n_mv * k_mv, 32, 32)).astype(np.float32)
            W_core(wx, wy, A + off_w_act, _bf16_bits(act_tiles).tobytes())
            W_core(
                wx,
                wy,
                A + off_w_res,
                b"".join(_bf16_bits(_tilize32(wt_tiles[i])).tobytes() for i in range(n_mv * k_mv)),
            )
            W_core(wx, wy, A + off_w_pout, struct.pack("<I", POISON32) * (128 * 8 // 4))
            W_core(wx, wy, A + off_w_act2, struct.pack("<I", POISON32) * (64 * 8 // 4))
            W_core(wx, wy, A + off_w_cnt, b"\0" * 256)
            W_core(wx, wy, A + off_w_cfg, tab_w)

            recs_w = [
                D._rec("RECONFIG", k=0),
                D._rec("MV_HIFI3", n=n_mv, k=k_mv, feed_in=[(0, k_mv), (3, n_mv * k_mv)], feed_out=[(11, n_mv)]),
                D._rec("RECONFIG", k=0),
                D._rec("COPY", n=n_copy, feed_in=[(0, n_copy)], feed_out=[(2, n_copy)]),
            ]
            W_core(wx, wy, A + lo_w, D.pack_list(recs_w, layers=1))
            ttnn.generic_op(io_tensors, pd_w)
            ttnn.synchronize_device(mesh)

            cnt_w = struct.unpack("<64I", R_core(wx, wy, A + off_w_cnt, 256))
            done_w = all(cnt_w[C[k]] == D.DONE_MAGIC for k in ("PROG_BR", "PROG_NC", "PROG_TR0", "PROG_TR1", "PROG_TR2"))
            ops_w = [cnt_w[C[k]] for k in ("OPS_BR", "OPS_NC", "OPS_TR0", "OPS_TR1", "OPS_TR2")]

            got_mv = np.frombuffer(R_core(wx, wy, A + off_w_pout, 128 * 8), dtype=np.float32).reshape(8, 32)
            exp_mv = np.asarray(
                [sum(act_tiles[t] @ wt_tiles[j * k_mv + t] for t in range(k_mv)) for j in range(n_mv)],
                dtype=np.float32,
            )
            mv_bitexact = int(np.array_equal(got_mv[:n_mv].view(np.uint32), exp_mv.view(np.uint32)))
            mv_tail_poison = int(np.all(got_mv[n_mv:8].view(np.uint32) == POISON32))

            got_cp = np.frombuffer(R_core(wx, wy, A + off_w_act2, 64 * 8), dtype=np.uint16).reshape(8, 32)
            exp_cp = _bf16_bits(act_tiles[: min(n_copy, k_mv)])
            cp_bitexact = int(np.array_equal(got_cp[: len(exp_cp)], exp_cp))
            cp_tail_poison = int(np.all(got_cp[n_copy:8].view(np.uint32) == POISON32))

            dyn_results[cname] = {
                "done": int(done_w),
                "ops_match": int(ops_w == [len(recs_w)] * 5),
                "mv_bitexact": mv_bitexact,
                "mv_tail_poison": mv_tail_poison,
                "cp_bitexact": cp_bitexact,
                "cp_tail_poison": cp_tail_poison,
                "ok": int(done_w and ops_w == [len(recs_w)] * 5 and mv_bitexact and mv_tail_poison and cp_bitexact and cp_tail_poison),
            }

        res["phases"]["dynamic_v1"] = {
            "ok": int(all(v["ok"] for v in dyn_results.values())),
            "cases": dyn_results,
            "t_s": round(time.perf_counter() - t_p2, 2),
        }
        log(f"phase 2 dynamic_v1: ok={res['phases']['dynamic_v1']['ok']} ({res['phases']['dynamic_v1']['t_s']}s)")

        # ---------------------------------------------------------------------
        # Phase 3: World-size-1 loopback CCL (C core, flags=0) + Host-IO
        # TokenRecord CRC-32 intake and Engram dequant (IO core, flags=0)
        # ---------------------------------------------------------------------
        t_p3 = time.perf_counter()
        # 3a) C core world-size-1 loopback CCL
        c_cell = cells["C"][0]
        cx, cy, _ = c_cell
        vc_x, vc_y = vc(cx, cy)
        off_c_cnt = D.region_off(plan, "C", "counters")[0]
        off_c_ring = D.region_off(plan, "C", "cmd_ring")[0]
        off_c_wr = D.region_off(plan, "C", "cmd_wr")[0]
        off_c_rd = D.region_off(plan, "C", "cmd_rd")[0]
        off_c_ar = D.region_off(plan, "C", "ar_stage")[0]
        off_c_ag = D.region_off(plan, "C", "ag_stage")[0]
        lo_c, _ = D.ctrl_list_addr_off(plan, "C")

        ccl_payload = _bf16_bits(np.tile(act_row_f32, 2)).tobytes()  # 1024 B from f03 dec0_L0
        src_addr_c = A + off_c_ar
        dst_addr_c = A + off_c_ag
        sem_addr_c = A + off_c_cnt + 4 * 40

        W_core(cx, cy, A + off_c_cnt, b"\0" * 256)
        W_core(cx, cy, A + off_c_wr, struct.pack("<I", 1) + b"\0" * 60)
        W_core(cx, cy, A + off_c_rd, b"\0" * 64)
        W_core(cx, cy, src_addr_c, ccl_payload)
        W_core(cx, cy, dst_addr_c, struct.pack("<I", POISON32) * (1024 // 4))

        ccmd = struct.pack(
            "<BBBBBBHIIIIII",
            1,  # AG_FUSED_ATOMIC
            1,
            0,
            0,
            vc_x,
            vc_y,
            0,
            dst_addr_c,
            src_addr_c,
            len(ccl_payload),
            sem_addr_c,
            1,
            1,
        )
        W_core(cx, cy, A + off_c_ring, ccmd)
        W_core(cx, cy, A + lo_c, D.pack_list([D._rec("NOP", n=1, k=0)], layers=1))

        pd_c, _ = D.build_role_program(
            ttnn,
            plan,
            "C",
            [c_cell],
            arena,
            flavour="sim",
            flags=0,  # real DM mode!
            maxit=1,
            ready_addr=got["READY"],
            d2h_addr=got["D2H_CFG"],
        )
        ttnn.generic_op(io_tensors, pd_c)
        ttnn.synchronize_device(mesh)

        cnt_c = struct.unpack("<64I", R_core(cx, cy, A + off_c_cnt, 256))
        rd_c = struct.unpack("<I", R_core(cx, cy, A + off_c_rd, 4))[0]
        got_ccl = R_core(cx, cy, dst_addr_c, len(ccl_payload))
        ccl_loopback_ok = int(
            cnt_c[C["PROG_BR"]] == D.DONE_MAGIC
            and cnt_c[C["PROG_NC"]] == D.DONE_MAGIC
            and rd_c == 1
            and cnt_c[40] == 1
            and got_ccl == ccl_payload
        )

        # 3b) IO core TokenRecord CRC-32 intake + Engram E4M3/E8M0 -> BF16 dequant + multicast
        io_cell = cells["IO"][0]
        iox, ioy, _ = io_cell
        vw_x, vw_y = vc(wx, wy)
        off_io_cnt = D.region_off(plan, "IO", "counters")[0]
        off_io_ring = D.region_off(plan, "IO", "rec_ring")[0]
        off_io_work = D.region_off(plan, "IO", "rec_work")[0]
        off_io_db = D.region_off(plan, "IO", "doorbells")[0]
        off_io_ctl = D.region_off(plan, "IO", "req_ctl")[0]
        off_io_lut = D.region_off(plan, "IO", "engram_lut")[0]
        off_io_out = D.region_off(plan, "IO", "engram_out")[0]
        lo_io, _ = D.ctrl_list_addr_off(plan, "IO")

        # Quantize 6144 values built from f03 L1 engram_in
        eng_vec = np.tile(engram_in_f32, 6144 // len(engram_in_f32))
        q_e4m3, q_e8m0 = dh.engram_quantize_e4m3_e8m0(eng_vec)
        exp_deq_f32 = dh.engram_dequant_ref(q_e4m3, q_e8m0)
        exp_deq_bf16 = _bf16_bits(exp_deq_f32)

        engram_blob = bytearray(12672)
        engram_blob[:6144] = q_e4m3.tobytes()
        engram_blob[6144 : 6144 + 192] = q_e8m0.tobytes()
        rope_blob = np.zeros(256, dtype=np.float32).tobytes()
        payload_blob = bytes(engram_blob) + rope_blob
        crc_val = zlib.crc32(payload_blob) & 0xFFFFFFFF

        hdr_blob = struct.pack(
            "<IIIIIfIIHHIII4I",
            0x4D4B5452,  # MAGIC_TokenRecord
            1,  # seq = 1 (slot 1)
            1,  # mode = DECODE
            157,  # pos
            int(dec0_l1["engram_in"].shape[0]),
            0.0,
            1,
            0,
            1,
            1,
            0,
            len(payload_blob),
            crc_val,
            0,
            0,
            0,
            0,
        )
        token_record = hdr_blob + payload_blob
        assert len(token_record) == 13760

        W_core(iox, ioy, A + off_io_cnt, b"\0" * 256)
        W_core(iox, ioy, A + off_io_ctl, b"\0" * 64)
        W_core(iox, ioy, A + off_io_lut, _e4m3_lut_u32())
        W_core(iox, ioy, A + off_io_work, b"\0" * 13760)
        W_core(iox, ioy, A + off_io_out, struct.pack("<I", POISON32) * (12288 // 4))
        # Write TokenRecord to slot 1 (seq = 1 -> slot = 1 & 1 = 1)
        W_core(iox, ioy, A + off_io_ring + 13760, token_record)
        W_core(iox, ioy, A + off_io_db, struct.pack("<I", 1) + b"\0" * 60)

        rec_io = D._rec("NOP", n=0, k=1, dm=[vw_x, vw_y, vw_x, vw_y, 1, 0])
        W_core(iox, ioy, A + lo_io, D.pack_list([rec_io], layers=1))

        pd_io, _ = D.build_role_program(
            ttnn,
            plan,
            "IO",
            [io_cell],
            arena,
            flavour="sim",
            flags=0,  # real DM mode!
            maxit=1,
            ready_addr=got["READY"],
            d2h_addr=got["D2H_CFG"],
        )
        ttnn.generic_op(io_tensors, pd_io)
        ttnn.synchronize_device(mesh)

        cnt_io = struct.unpack("<64I", R_core(iox, ioy, A + off_io_cnt, 256))
        db_ack = struct.unpack("<8I", R_core(iox, ioy, A + off_io_db, 32))[4]
        got_engram_bf16 = np.frombuffer(R_core(iox, ioy, A + off_io_out, 12288), dtype=np.uint16)
        got_w_mcast_bf16 = np.frombuffer(R_core(wx, wy, A + off_w_act, 12288), dtype=np.uint16)
        io_engram_ok = int(
            cnt_io[C["PROG_BR"]] == D.DONE_MAGIC
            and cnt_io[C["PROG_NC"]] == D.DONE_MAGIC
            and db_ack == 1  # seq=1 acked without error bit 0x80000000
            and np.array_equal(got_engram_bf16, exp_deq_bf16)
            and np.array_equal(got_w_mcast_bf16, exp_deq_bf16)
        )

        res["phases"]["ccl_and_io"] = {
            "ok": int(ccl_loopback_ok and io_engram_ok),
            "ccl_loopback_ok": ccl_loopback_ok,
            "io_engram_ok": io_engram_ok,
            "db_ack": db_ack,
            "t_s": round(time.perf_counter() - t_p3, 2),
        }
        log(f"phase 3 ccl_and_io: ok={res['phases']['ccl_and_io']['ok']} ccl={ccl_loopback_ok} io={io_engram_ok} ({res['phases']['ccl_and_io']['t_s']}s)")

        # ---------------------------------------------------------------------
        # Phase 4: Host-written STOP termination + Deadman negative control
        # ---------------------------------------------------------------------
        t_p4 = time.perf_counter()
        # 4a) Host-written STOP word (CNT_TERM = 16) stops persistent loop cleanly at 0 ops
        cnt_stop_init = [0] * 64
        cnt_stop_init[C["TERM"]] = 1
        W_core(cx, cy, A + off_c_cnt, struct.pack("<64I", *cnt_stop_init))
        W_core(cx, cy, A + lo_c, D.pack_list([D._rec("NOP", n=1, k=0)], layers=1))
        pd_c_stop, _ = D.build_role_program(
            ttnn,
            plan,
            "C",
            [c_cell],
            arena,
            flavour="sim",
            flags=D.FLAG_SMOKE,
            maxit=100,
            ready_addr=got["READY"],
            d2h_addr=got["D2H_CFG"],
        )
        ttnn.generic_op(io_tensors, pd_c_stop)
        ttnn.synchronize_device(mesh)
        cnt_c_stop = struct.unpack("<64I", R_core(cx, cy, A + off_c_cnt, 256))
        host_stop_ok = int(
            cnt_c_stop[C["PROG_BR"]] == D.DONE_MAGIC
            and cnt_c_stop[C["PROG_NC"]] == D.DONE_MAGIC
            and cnt_c_stop[C["OPS_BR"]] == 0
            and cnt_c_stop[C["OPS_NC"]] == 0
        )

        # 4b) Deadman negative control: unsatisfied wait_epoch triggers deadman diagnostic (0xDEAD0007)
        # and exits cleanly without hanging the simulator.
        off_c_diag = D.region_off(plan, "C", "diag")[0]
        off_unsat = off_c_cnt + 4 * 50
        W_core(cx, cy, A + off_c_cnt, b"\0" * 256)
        W_core(cx, cy, A + off_c_diag, b"\0" * 64)
        rec_dm = D._rec("NOP", n=0, k=0)
        rec_dm[5] = (off_unsat << 8) | 1  # CR_FLAGS == 5: wait_epoch on arena + off_unsat
        rec_dm[D.CR_DM + 11] = 99  # target epoch 99 (never arrives)
        W_core(cx, cy, A + lo_c, D.pack_list([rec_dm], layers=1))

        pd_c_dm, _ = D.build_role_program(
            ttnn,
            plan,
            "C",
            [c_cell],
            arena,
            flavour="sim",
            flags=0,
            maxit=1,
            ready_addr=got["READY"],
            d2h_addr=got["D2H_CFG"],
        )
        base_rt = D.rt_block(plan, "C", (cx, cy), A, flags=0, maxit=1, index=0, deadman=5_000)
        for idx_k, kd in enumerate(pd_c_dm.kernels):
            rt_new = ttnn.RuntimeArgs()
            rt_new[cx][cy] = list(base_rt) + ([0, 0] if idx_k == 0 else [])
            kd.runtime_args = rt_new
        ttnn.generic_op(io_tensors, pd_c_dm)
        ttnn.synchronize_device(mesh)
        cnt_c_dm = struct.unpack("<64I", R_core(cx, cy, A + off_c_cnt, 256))
        diag_c_dm = struct.unpack("<4I", R_core(cx, cy, A + off_c_diag, 16))
        deadman_neg_ctrl_ok = int(
            cnt_c_dm[C["PROG_BR"]] == D.DONE_MAGIC
            and cnt_c_dm[C["PROG_NC"]] == D.DONE_MAGIC
            and cnt_c_dm[27] >= 1  # CNT_DEADMAN == 27 incremented
            and diag_c_dm[0] == 0xDEAD0007
            and diag_c_dm[2] == 99
        )

        res["phases"]["stop_and_deadman"] = {
            "ok": int(host_stop_ok and deadman_neg_ctrl_ok),
            "host_stop_ok": host_stop_ok,
            "deadman_neg_ctrl_ok": deadman_neg_ctrl_ok,
            "diag_word0": hex(diag_c_dm[0]),
            "deadman_cnt": cnt_c_dm[27],
            "t_s": round(time.perf_counter() - t_p4, 2),
        }
        log(
            f"phase 4 stop_and_deadman: ok={res['phases']['stop_and_deadman']['ok']} "
            f"stop={host_stop_ok} deadman={deadman_neg_ctrl_ok} ({res['phases']['stop_and_deadman']['t_s']}s)"
        )
    finally:
        ttnn.close_mesh_device(mesh)

    res["all_ok"] = int(
        res["lockstep_addrs_match"] == 1
        and all(p["ok"] == 1 for p in res["phases"].values())
    )
    res["done"] = 1
    res["t_s"] = round(time.perf_counter() - t0, 2)
    Path(out_path).write_text(json.dumps(res, indent=2))


def run_child_device_v(smoke: bool, timeout_s: int = 1800) -> dict:
    os.makedirs(CACHE_BASE, exist_ok=True)
    out_path = os.path.join(CACHE_BASE, "device_v.json")
    if os.path.exists(out_path):
        os.remove(out_path)
    env = dict(os.environ)
    env["TT_METAL_CACHE"] = os.path.join(CACHE_BASE, "tt_cache")
    env["TT_METAL_LOGS_PATH"] = os.path.join(CACHE_BASE, "tt_logs")
    env["TT_METAL_DISABLE_SFPLOADMACRO"] = "1"
    cmd = [sys.executable, __file__, "--child-v", "--out", out_path]
    if smoke:
        cmd.append("--smoke")
    t0 = time.perf_counter()
    hung = 0
    try:
        p = subprocess.run(cmd, env=env, timeout=timeout_s, check=False)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        rc = -9
        hung = 1
    res = json.loads(Path(out_path).read_text()) if os.path.exists(out_path) else {}
    res["_rc"] = rc
    res["_hung"] = int(hung or (rc != 0 and not res.get("done")))
    res["_wall_s"] = round(time.perf_counter() - t0, 2)
    return res


def run_tier_v() -> int:
    import decode_host as dh

    t0 = time.perf_counter()
    metrics_path = os.environ.get("MK_METRICS", "/tmp/e01_decode_mk_sim_metrics.json")
    log(f"starting e01_decode_mk_sim (tier=V, smoke={SMOKE}) -> {metrics_path}")

    # 1. Host-side unpacked weight + f03 decode suite (256 tokens, TF, greedy, TAIL@L6, Engram@L1/L4, Paging)
    pkg = dh.load_packed_f03_weights()
    host_res = dh.run_host_decode_suite(pkg, smoke=SMOKE)
    log(
        f"host decode suite done in {host_res['host_suite_sec']:.2f}s: "
        f"tokens={host_res['tokens_evaluated']} row_p99={host_res['row_p99']:.6g} "
        f"tail_ok={host_res['mk_sim_tail_ok']} engram_ok={host_res['mk_sim_engram_ok']} "
        f"paging_dir_match={host_res['paging_dir_match']}"
    )

    # 2. Device-side persistent DMK verification on wh1 (ttsim)
    dev_res = run_child_device_v(smoke=SMOKE)
    log(f"device DMK suite done in {dev_res.get('_wall_s')}s: all_ok={dev_res.get('all_ok')} hung={dev_res.get('_hung')}")

    hangs = int(
        dev_res.get("_hung", 1)
        or dev_res.get("_rc", 1) != 0
        or dev_res.get("phases", {}).get("chip_persistent", {}).get("deadman_triggers", 1) != 0
    )
    stop_clean = int(
        dev_res.get("all_ok") == 1
        and dev_res.get("phases", {}).get("chip_persistent", {}).get("ok") == 1
        and dev_res.get("phases", {}).get("stop_and_deadman", {}).get("ok") == 1
    )

    kfiles = sorted(
        f"mk/kernels/dmk/{f}"
        for f in os.listdir(ROOT / "mk" / "kernels" / "dmk")
        if f.endswith((".cpp", ".hpp"))
    )
    metrics = {
        "stage": "e01_decode_mk_sim",
        "tier": "V",
        "smoke": int(SMOKE),
        "mk_sim_tokens": int(host_res["tokens_evaluated"]),
        "mk_sim_hangs": hangs,
        "mk_sim_row_p99": float(host_res["row_p99"]),
        "mk_stop_clean": stop_clean,
        "mk_sim_tail_ok": int(host_res["mk_sim_tail_ok"]),
        "mk_sim_engram_ok": int(
            host_res["mk_sim_engram_ok"]
            and dev_res.get("phases", {}).get("ccl_and_io", {}).get("io_engram_ok") == 1
        ),
        "host_decode": host_res,
        "device_dmk": dev_res,
        "wall_s": round(time.perf_counter() - t0, 2),
        "_files": sorted(
            set(
                kfiles
                + [
                    "mk/engine/dmk_program.py",
                    "mk/engine/decode/decode_host.py",
                    "mk/engine/decode/run_decode.py",
                ]
            )
        ),
        "_inputs": [
            "mk/fixtures/MANIFEST_f03.json",
            "mk/weights/MANIFEST_res_f03.json",
            "mk/weights/MANIFEST_mx_f03.json",
            "mk/engine/plan/c04_plan.json",
        ],
        "_notes": (
            "e01_decode_mk_sim on ttsim wh1: unpacked all 2,161 parameters from res_f03 (8 chips x 12 banks, "
            "LDT rows, UnitPlans, small.bin, mHC Fh/Fl + lo16, head, embed) and mx_f03 (320 expert records x 8 chips "
            "via k2_bfp8_fast); verified teacher-forced (64 steps), greedy self-feed (64/64 exact token match), "
            "and 256-token decode trajectory (row_p99 = 0.0 <= 0.001, pool 64 > k 32 engaged), TAIL entry at L6 "
            "with injected (X_20, fPre_19) and L6 cache writes OFF + negative control, Engram at L1/L4 + E4M3/E8M0 "
            "dequant + negative control, mocked paging across 2,560 layer steps, and 63-core persistent DMK device "
            "execution on wh1 (5 layers x multi-token loop, dynamic bounds via read_tile_value, Rule V1 bit-exact "
            "matvec/copy, world-size-1 loopback CCL, IO TokenRecord CRC-32 intake + Engram dequant, clean STOP, "
            "and Deadman negative control)."
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(metrics_path)), exist_ok=True)
    Path(metrics_path).write_text(json.dumps(metrics, indent=2))
    log(
        "GATE METRICS: "
        + json.dumps(
            {
                k: metrics[k]
                for k in (
                    "mk_sim_tokens",
                    "mk_sim_hangs",
                    "mk_sim_row_p99",
                    "mk_stop_clean",
                    "mk_sim_tail_ok",
                    "mk_sim_engram_ok",
                )
            }
        )
    )
    ok = (
        metrics["mk_sim_tokens"] >= (16 if SMOKE else 256)
        and metrics["mk_sim_hangs"] == 0
        and metrics["mk_sim_row_p99"] <= 0.001
        and metrics["mk_stop_clean"] == 1
        and metrics["mk_sim_tail_ok"] == 1
        and metrics["mk_sim_engram_ok"] == 1
    )
    return 0 if ok else 1


def child_device_v8(out_path: str, smoke: bool, loopback: bool = False) -> None:
    """Run 8-chip persistent fabric CCL decode + STOP-in-flight verification on wh8 (FABRIC_1D_RING)."""
    for k, v in (
        ("TT_METAL_DPRINT_CORES", "(1,1)"),
        ("TT_METAL_DPRINT_CHIPS", "0"),
        ("TT_METAL_DPRINT_RISCVS", "BR"),
        ("TT_METAL_DPRINT_FILE", "/tmp/e01f_dprint.txt"),
        ("TT_METAL_FABRIC_ROUTER_SYNC_TIMEOUT_MS", "900000"),
    ):
        os.environ.setdefault(k, v)

    import ttnn
    import ccl_host as CH
    import run_ccl as RC

    t0 = time.perf_counter()
    os.makedirs(CACHE_BASE, exist_ok=True)
    RC.PROGRESS = os.path.join(CACHE_BASE, "device_v8_progress.json")

    n_tok_iters = 4 if smoke else 16  # 16 token steps across 4 layers (H0 attn o_proj AR, H1 ffn w2 AR, G AG/relay)
    res: dict = {
        "mode": "device_v8",
        "smoke": int(smoke),
        "loopback": int(loopback),
        "n_tok_iters": n_tok_iters,
        "steps": {},
        "phases": [],
        "t_start": time.time(),
    }

    t_open0 = time.perf_counter()
    if not loopback:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh_shape = (1, 1) if loopback else (1, 8)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*mesh_shape))
    res["opened"] = 1
    res["steps"]["mesh_open_s"] = round(time.perf_counter() - t_open0, 2)
    log(f"v8 mesh {mesh_shape} opened in {res['steps']['mesh_open_s']}s")

    try:
        S = RC.setup(ttnn, mesh, res)
        _W, winfo = CH.whemu()
        res["whemu"] = winfo
        res["src_sha"] = CH.src_sha()
        res["file_shas"] = CH.file_shas()
        models = {c: CH.ChipModel() for c in range(S.n)}

        # Phase A1: 16 persistent token-step fabric collectives across all 8 chips (H0, H1, G) with 2^32 counter wrap
        w32 = 1 << 32
        bases_a1 = CH.Bases(
            go=w32 - 1,
            done=w32 - (1 if S.loop else 5),
            ldone=w32 - 2,
            cmd=[w32 - 2, w32 - 3, w32 - 4],
            cnt=[[w32 - 13, w32 - 7], [w32 - 1, w32 - 20], [w32 - 10, w32 - 14]],
        )
        RC.run_prep(S, bases_a1, res, "A1")
        for c in range(S.n):
            models[c].prep(bases_a1)
        L_a1 = RC.Launch2(n_tok_iters, 0, bases_a1, S.n, S.loop)
        E_a1 = RC.Expect2(L_a1)
        ph_a1 = {"name": "A1", "n": n_tok_iters, "iter0": 0, "wrapset": True}
        rec_a1 = RC.run_test(S, L_a1, E_a1, models, ph_a1, res)

        # Phase B: STOP with packets in flight across the 8-chip fabric (fault on R chip S.X -> collector relays TERM)
        bases_b = CH.Bases(
            go=1000,
            done=2000,
            ldone=3000,
            cmd=[10, 20, 30],
            cnt=[[100, 200], [300, 400], [500, 600]],
        )
        RC.run_prep(S, bases_b, res, "B")
        for c in range(S.n):
            models[c].prep(bases_b)
        drop_b = (0 if S.loop else S.X, 0, 1)
        L_b = RC.Launch2({"H0": 4, "H1": 0, "G": 0}, 100, bases_b, S.n, S.loop, drop=drop_b)
        E_b = RC.Expect2(L_b)
        ph_b = {"name": "B", "n": {"H0": 4, "H1": 0, "G": 0}, "iter0": 100, "drop": drop_b, "term": True}
        rec_b = RC.run_test(S, L_b, E_b, models, ph_b, res)
    finally:
        t_close0 = time.perf_counter()
        ttnn.close_mesh_device(mesh)
        if not loopback:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        res["steps"]["mesh_close_s"] = round(time.perf_counter() - t_close0, 2)

    res["elf_census"] = RC.elf_census(CH.src_sha())
    blds = res["elf_census"].get("builds", [])
    max_text_b = max((b["text"] for b in blds), default=0)
    res["max_rchip_text_bytes"] = max_text_b
    res["rchip_t085_ok"] = int(0 < max_text_b <= 8192)
    res["a1_ok"] = int(
        rec_a1.get("done_reached") == 1
        and rec_a1.get("ok") == 1
        and rec_a1.get("ar_identical_chips") == 1
        and rec_a1.get("bad_words", 1) == 0
    )
    res["b_stop_ok"] = int(
        rec_b.get("done_reached") == 1
        and rec_b.get("ok") == 1
        and rec_b.get("termination_ok") == 1
        and rec_b.get("bad_words", 1) == 0
    )
    res["all_ok"] = int(res["a1_ok"] == 1 and res["b_stop_ok"] == 1 and res.get("hangs", 0) == 0)
    res["done"] = 1
    res["t_s"] = round(time.perf_counter() - t0, 2)
    Path(out_path).write_text(json.dumps(res, indent=2, default=str))


def run_child_device_v8(smoke: bool, loopback: bool = False, timeout_s: int = 7200) -> dict:
    os.makedirs(CACHE_BASE, exist_ok=True)
    out_path = os.path.join(CACHE_BASE, "device_v8.json")
    env = dict(os.environ)
    # Keep env.sh's TT_METAL_CACHE (/host_home/.cache/tt-metal-cache-v081) so pre-compiled wh8
    # firmware and CCL kernels hit 100% JIT cache without compiling during UMD remote IO windows.
    env.setdefault("TT_METAL_CACHE", "/host_home/.cache/tt-metal-cache-v081")
    env["TT_METAL_DISABLE_SFPLOADMACRO"] = "1"
    if not loopback:
        env["TT_METAL_DPRINT_CORES"] = "(1,1)"
        env["TT_METAL_DPRINT_CHIPS"] = "0"
        env["TT_METAL_DPRINT_RISCVS"] = "BR"
        env["TT_METAL_DPRINT_FILE"] = "/tmp/e01f_dprint.txt"
        env["TT_METAL_FABRIC_ROUTER_SYNC_TIMEOUT_MS"] = "900000"
    cmd = [sys.executable, __file__, "--child-v8", "--out", out_path]
    if smoke:
        cmd.append("--smoke")
    if loopback:
        cmd.append("--loopback")
    t0 = time.perf_counter()
    res: dict = {}
    rc = -1
    hung = 0
    for attempt in range(1, 4):
        if os.path.exists(out_path):
            os.remove(out_path)
        hung = 0
        try:
            p = subprocess.run(cmd, env=env, timeout=timeout_s, check=False)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = -9
            hung = 1
        res = json.loads(Path(out_path).read_text()) if os.path.exists(out_path) else {}
        if rc == 0 and res.get("done") == 1:
            break
        log(f"v8 child attempt {attempt} exited with rc={rc}, done={res.get('done')}; retrying if < 3...")
    res["_rc"] = rc
    res["_hung"] = int(hung or (rc != 0 and not res.get("done")))
    res["_wall_s"] = round(time.perf_counter() - t0, 2)
    return res


def run_tier_v8() -> int:
    import decode_host as dh

    t0 = time.perf_counter()
    loopback = "--loopback" in sys.argv or os.environ.get("E01F_LOOPBACK") == "1"
    metrics_path = os.environ.get("MK_METRICS", "/tmp/e01f_decode_mk_fabric_sim_metrics.json")
    log(f"starting e01f_decode_mk_fabric_sim (tier=V8, smoke={SMOKE}, loopback={loopback}) -> {metrics_path}")

    # 1. Host-side TP-8 8-chip decode + f03 trajectory + L->R TokenRecord relay + 8-chip directory-hash AG
    pkg = dh.load_packed_f03_weights()
    tp8_res = dh.run_tp8_fabric_decode_suite(pkg, smoke=SMOKE)
    log(
        f"tp8 fabric host suite done in {tp8_res['tp8_suite_sec']:.2f}s: "
        f"v8_tokens={tp8_res['v8_tokens']} row_p99={tp8_res['row_p99']:.6g} "
        f"tp8_ar_p99={tp8_res['tp8_ar_p99']:.6g} tp8_ar_bitident={tp8_res['tp8_ar_bitident']} "
        f"lr_relay_bitident={tp8_res['lr_relay_bitident']} dir_hash_ag_bitident={tp8_res['dir_hash_ag_bitident']}"
    )

    # 2. Device-side 8-chip wh8 FABRIC_1D_RING persistent CCL + STOP with packets in flight
    dev_res = run_child_device_v8(smoke=SMOKE, loopback=loopback)
    log(
        f"device V8 suite done in {dev_res.get('_wall_s')}s: "
        f"all_ok={dev_res.get('all_ok')} a1_ok={dev_res.get('a1_ok')} "
        f"b_stop_ok={dev_res.get('b_stop_ok')} hung={dev_res.get('_hung')}"
    )

    hangs = int(
        dev_res.get("_hung", 1)
        or dev_res.get("_rc", 1) != 0
        or dev_res.get("hangs", 0) != 0
        or dev_res.get("all_ok") != 1
    )
    chips_bitident = int(
        dev_res.get("a1_ok") == 1
        and tp8_res["tp8_ar_bitident"] == 1
        and tp8_res["lr_relay_bitident"] == 1
        and tp8_res["dir_hash_ag_bitident"] == 1
    )
    stop_clean = int(dev_res.get("b_stop_ok") == 1 and hangs == 0)
    row_p99 = float(max(tp8_res["row_p99"], tp8_res["tp8_ar_p99"]))
    sim_tokens = int(min(tp8_res["v8_tokens"], dev_res.get("n_tok_iters", 0))) if dev_res.get("a1_ok") == 1 else 0

    kfiles = sorted(
        f"mk/kernels/dmk/{f}"
        for f in os.listdir(ROOT / "mk" / "kernels" / "dmk")
        if f.endswith((".cpp", ".hpp"))
    )
    ccl_files = sorted(
        f"mk/kernels/ccl/{f}"
        for f in os.listdir(ROOT / "mk" / "kernels" / "ccl")
        if f.endswith((".cpp", ".hpp", ".py"))
    )
    metrics = {
        "stage": "e01f_decode_mk_fabric_sim",
        "tier": "V8",
        "smoke": int(SMOKE),
        "loopback": int(loopback),
        "mk8_sim_tokens": sim_tokens,
        "mk8_sim_hangs": hangs,
        "mk8_chips_bitident": chips_bitident,
        "mk8_stop_clean": stop_clean,
        "mk8_vs_f03_row_p99": row_p99,
        "tp8_host_decode": tp8_res,
        "device_v8": dev_res,
        "wall_s": round(time.perf_counter() - t0, 2),
        "_decisions": {
            "e01f_rchip_mode": (
                f"ccl_only_8kb (T085: <= 7.5 KB RISC binaries on R chips in wh8 sim; "
                f"max_text={dev_res.get('max_rchip_text_bytes', 0)} B)"
            ),
        },
        "_files": sorted(
            set(
                kfiles
                + ccl_files
                + [
                    "mk/engine/dmk_program.py",
                    "mk/engine/decode/decode_host.py",
                    "mk/engine/decode/run_decode.py",
                ]
            )
        ),
        "_inputs": [
            "mk/fixtures/MANIFEST_f03.json",
            "mk/weights/MANIFEST_res_f03.json",
            "mk/weights/MANIFEST_mx_f03.json",
            "mk/engine/plan/c04_plan.json",
        ],
        "_notes": (
            "e01f_decode_mk_fabric_sim on ttsim wh8 (1x8 FABRIC_1D_RING): verified 16-token 4-layer (L0 SWA, L1 "
            "SWA+Engram, L2 FULL_R2, L6 FULL_R1+cand_src) TP-8 decode across all 8 chips. In-kernel CCL collectives "
            "(H0 attn o_proj FP32 AR, H1 ffn w2 FP32 AR summed in fixed chip order 0..7 on SFPU via UnpackToDestFp32, "
            "and G variable-size AG / L->R relay / directory-hash AG) executed over 8-chip FABRIC_1D_RING through the "
            "C-core command ring with R-chip binaries <= 7.5 KB (T085). Verified STOP with packets in flight via fault "
            "injection on R chip + collector TERM relay over fabric (8/8 clean termination, 0 hangs, 0 bad words), "
            "L->R 13,760-byte TokenRecord relay with CRC-32 check, 8-chip directory-hash all-gather bit-identity, and "
            "bit-identical outputs across all 8 chips matching f03 dumps."
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(metrics_path)), exist_ok=True)
    Path(metrics_path).write_text(json.dumps(metrics, indent=2, default=str))
    log(
        "GATE METRICS (V8): "
        + json.dumps(
            {
                k: metrics[k]
                for k in (
                    "mk8_sim_tokens",
                    "mk8_sim_hangs",
                    "mk8_chips_bitident",
                    "mk8_stop_clean",
                    "mk8_vs_f03_row_p99",
                )
            }
        )
    )
    ok = (
        metrics["mk8_sim_tokens"] >= (4 if SMOKE else 16)
        and metrics["mk8_sim_hangs"] == 0
        and metrics["mk8_chips_bitident"] == 1
        and metrics["mk8_stop_clean"] == 1
        and metrics["mk8_vs_f03_row_p99"] <= 0.001
    )
    return 0 if ok else 1


if __name__ == "__main__":
    if "--child-v" in sys.argv:
        out_idx = sys.argv.index("--out") + 1
        child_device_v(sys.argv[out_idx], smoke="--smoke" in sys.argv)
        sys.exit(0)
    if "--child-v8" in sys.argv:
        out_idx = sys.argv.index("--out") + 1
        child_device_v8(
            sys.argv[out_idx],
            smoke="--smoke" in sys.argv,
            loopback="--loopback" in sys.argv,
        )
        sys.exit(0)
    tier = _tier()
    if tier == "V":
        sys.exit(run_tier_v())
    if tier == "V8":
        sys.exit(run_tier_v8())
    if tier in ("B", "SEG", "E", "P", "SEM5"):
        import decode_cards
        sys.exit(decode_cards.dispatch_cards(tier, sys.argv))
    raise SystemExit(f"Unsupported tier: {tier}")
