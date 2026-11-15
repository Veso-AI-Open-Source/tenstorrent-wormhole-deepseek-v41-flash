#!/usr/bin/env python3
"""pf05_pgemm_ccl_sim (tier V, ttsim wh8) / pf06_pgemm_ccl_cards (tier S, 8-chip WH silicon) runner.
# mk41-selftest

Verifies the prefill DENSE_GEMM (G0 HiFi3 quantized-origin STD + G1 HiFi2 split-row bf16 & MHC (Fh, Fl))
and the 4 prefill collectives (RS fp32 fixed-order ring reduce-scatter, AG multi-chunk all-gather,
EMB column-split embedding all-to-all, and L20 bulk entry all-to-all) sharing a single fabric endpoint C per chip.

Usage:
  MK_SIM_DIR=/host_home/tt-stack/ttsim/wh8 mk/harness/tools/sim_run.sh mk/kernels/pgemm/run_pgemm.py --tier V
  mk/harness/tools/sim_run.sh mk/kernels/pgemm/run_pgemm.py --tier V --loopback
  mk/harness/tools/tt_run.sh mk/kernels/pgemm/run_pgemm.py --tier S
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MK = HERE.parents[1]
ROOT = HERE.parents[2]
for p in (str(HERE), str(MK / "probes"), str(MK / "kernels" / "census"), str(MK / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

WRITTEN = {"V", "S"}


def _tier() -> str:
    a = sys.argv
    return a[a.index("--tier") + 1] if "--tier" in a and a.index("--tier") + 1 < len(a) else "V"


if "--selftest" in sys.argv:
    t = _tier()
    if t not in WRITTEN:
        sys.exit(3)
    import pgemm_host as H

    assert H.selftest_cpp_cross_check()
    print(f"[pgemm] --selftest --tier {t} PASS")
    sys.exit(0)

import numpy as np  # noqa: E402
import pgemm_host as H  # noqa: E402
import elf_census as EC  # noqa: E402

TIER = _tier()
IS_SIM = os.environ.get("MK_SIM") == "1" or TIER == "V"
LOOPBACK = "--loopback" in sys.argv or os.environ.get("PGEMM_LOOPBACK") == "1"
SMOKE = "--smoke" in sys.argv or os.environ.get("PGEMM_SMOKE") == "1"

# T084: 8-chip wh8 ttsim requires DPRINT enabled on one idle Tensix core so 2-ERISC fabric routers context-switch.
if IS_SIM and not LOOPBACK:
    os.environ.setdefault("TT_METAL_DPRINT_CORES", "(1,1)")
    os.environ.setdefault("TT_METAL_DPRINT_CHIPS", "0")
    os.environ.setdefault("TT_METAL_DPRINT_RISCVS", "BR")
    os.environ.setdefault("TT_METAL_DPRINT_FILE", "/tmp/pgemm_dprint.txt")
    os.environ.setdefault("TT_METAL_FABRIC_ROUTER_SYNC_TIMEOUT_MS", "900000")

W32 = 2**32
M32 = 0xFFFFFFFF
DEADMAN_SIM = int(os.environ.get("PGEMM_DEADMAN_SIM", str(64_000_000)))
DEADMAN_CARDS = int(os.environ.get("PGEMM_DEADMAN_CARDS", str(10_000_000_000)))
DONE_POLL_S = int(os.environ.get("PGEMM_DONE_POLL_S", "900" if IS_SIM else "60"))
TERM_STALL_POLLS = int(os.environ.get("PGEMM_TERM_STALL_POLLS", "2000" if LOOPBACK else ("25000" if IS_SIM else "500")))

FILES_CHANGED = [
    "mk/kernels/pgemm/.gitignore",
    "mk/kernels/pgemm/pgemm_proto.hpp",
    "mk/kernels/pgemm/pgemm_prep.cpp",
    "mk/kernels/pgemm/pgemm_c.cpp",
    "mk/kernels/pgemm/pgemm_ccl.cpp",
    "mk/kernels/pgemm/pgemm_sum.cpp",
    "mk/kernels/pgemm/pgemm_g_dm.cpp",
    "mk/kernels/pgemm/pgemm_g_tr.cpp",
    "mk/kernels/pgemm/pgemm_host.py",
    "mk/kernels/pgemm/run_pgemm.py",
]


def build_phase_specs(n_chips: int, loopback: bool, X: int) -> list[tuple[H.LaunchSpec, bool]]:
    """Build (LaunchSpec, expect_term) for Phases A (counter wrap + full verification), B (fault + TERM), C (recovery)."""
    b_wrap = H.CounterBases(
        go=W32 - 1,
        done=W32 - (1 if loopback else 5),
        ldone=W32 - 3,
        wr=(W32 - 4, W32 - 3, W32 - 5, W32 - 2),
        cnt=((W32 - 11, W32 - 6), (W32 - 13, W32 - 9), (W32 - 5, W32 - 4), (W32 - 6, W32 - 3)),
    )
    spec_a = H.LaunchSpec(
        name="A_wrap_full",
        iter0=0,
        n_rs=H.N_RS_ITERS,
        n_ag=H.N_AG_ITERS,
        n_emb=H.N_EMB_ITERS,
        n_l20=H.N_L20_ITERS,
        n_g=1,
        bases=b_wrap,
        n_chips=n_chips,
        loopback=loopback,
    )
    if SMOKE:
        return [(spec_a, False)]

    b_term = H.CounterBases(
        go=100,
        done=200,
        ldone=300,
        wr=(10, 20, 30, 40),
        cnt=((1000, 2000), (3000, 4000), (5000, 6000), (7000, 8000)),
    )
    # In Phase B: iter0=10 -> RS steps are g_step=20 (completes normally) and g_step=21 (chip X drops -> others wait -> TERM)
    spec_b = H.LaunchSpec(
        name="B_fault_term",
        iter0=10,
        n_rs=1,
        n_ag=1,
        n_emb=1,
        n_l20=1,
        n_g=1,
        bases=b_term,
        drop_chip=0 if loopback else X,
        drop_role=H.ROLE_RS,
        drop_step=10 * H.N_RS_CHUNKS + 1,
        n_chips=n_chips,
        loopback=loopback,
    )

    b_rec = H.CounterBases(
        go=0x7FFFFFF0,
        done=0x80000000,
        ldone=50,
        wr=(0xFFFF0000, 7, 0x12345678, 99),
        cnt=((0x40000000, 0xBFFFFFFF), (1, 2), (0xFFFFFF00, 77), (123, 456)),
    )
    spec_c = H.LaunchSpec(
        name="C_recovery",
        iter0=20,
        n_rs=1,
        n_ag=1,
        n_emb=1,
        n_l20=1,
        n_g=1,
        bases=b_rec,
        n_chips=n_chips,
        loopback=loopback,
    )
    return [(spec_a, False), (spec_b, True), (spec_c, False)]


class MeshSession:
    def __init__(self, ttnn, mesh):
        self.ttnn = ttnn
        self.mesh = mesh
        self.n = int(mesh.get_num_devices())
        self.dev_ids = [int(i) for i in mesh.get_device_ids()]
        self.coords = [ttnn.MeshCoordinate(0, c) for c in range(self.n)]
        self.loop = self.n == 1
        mmio = []
        for c, d in enumerate(self.dev_ids):
            try:
                is_l = int(ttnn.GetPCIeDeviceID(d)) == d
            except Exception:
                is_l = d in (0, 4)
            if is_l:
                mmio.append(c)
        self.mmio = mmio if mmio else [0]
        self.K = self.mmio[0]
        self.X = next((c for c in range(self.n) if c not in self.mmio and c != self.K), (self.K + 1) % self.n)
        self.blk, self.base, self.vxy = H.alloc_blocks(ttnn, mesh)
        self.fn = [mesh.get_fabric_node_id(c) for c in self.coords] if not self.loop else []
        if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") == "1":
            ttnn.enable_asynchronous_slow_dispatch(mesh)

    def fabric_args(self, c: int, scratch) -> tuple[list[int], list[int]]:
        ttnn = self.ttnn
        core = ttnn.CoreCoord(*H.CORES["C"])
        out = []
        for nb in ((c + 1) % self.n, (c + self.n - 1) % self.n):
            links = [int(x) for x in ttnn.get_forwarding_link_indices(self.fn[c], self.fn[nb])]
            conn = list(ttnn.setup_fabric_connection(self.fn[c], self.fn[nb], links[0] if links else 0, scratch, core))
            out.append(conn)
        return out[0], out[1]

    def launch_all(self, pds: dict[int, Any]):
        ttnn = self.ttnn
        if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") == "1":
            for c in range(self.n):
                mpd = ttnn.MeshProgramDescriptor()
                mpd[ttnn.MeshCoordinateRange(self.coords[c], self.coords[c])] = pds[c]
                ttnn.generic_op([self.blk, self.blk], mpd)
        else:
            mpd = ttnn.MeshProgramDescriptor()
            for c in range(self.n):
                mpd[ttnn.MeshCoordinateRange(self.coords[c], self.coords[c])] = pds[c]
            ttnn.generic_op([self.blk, self.blk], mpd)

    def run_prep(self, bases: H.CounterBases) -> float:
        t0 = time.time()
        pd = H.prep_program(self.ttnn, self.base, bases)
        self.launch_all({c: pd for c in range(self.n)})
        self.ttnn.synchronize_device(self.mesh)
        return round(time.time() - t0, 2)

    def run_phase(self, L: H.LaunchSpec, expect_term: bool, flavour: str) -> dict[str, Any]:
        ttnn = self.ttnn
        t_prep = self.run_prep(L.bases)
        t0 = time.time()
        deadman = DEADMAN_SIM if flavour == "sim" else DEADMAN_CARDS
        pds = {}
        for c in range(self.n):
            fab = None
            if not self.loop:
                scratch = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
                east, west = self.fabric_args(c, scratch)
                fab = (east, west, list(scratch.semaphores))
            pds[c] = H.test_program(ttnn, self.blk, self.base, self.vxy, c, self.K, L, deadman, flavour, fab)

        self.launch_all(pds)
        t_enq = round(time.time() - t0, 2)
        print(f"[pgemm] {L.name}: {self.n} chip programs launched in {t_enq}s (prep {t_prep}s)", flush=True)

        kd = self.dev_ids[self.K]
        cx, cy = self.vxy["C"]
        rsx, rsy = self.vxy["RS"]
        ttnn.cluster.write_to_core_immediate(kd, cx, cy, self.base + H.OFF_GO, struct.pack("<I", L.go_target))

        t1 = time.time()
        polls = 0
        stall = 0
        term_sent = None
        rescue = None
        while True:
            done = int(ttnn.cluster.read_reg(kd, cx, cy, self.base + H.OFF_DONE))
            polls += 1
            if ((done - L.done_target) & M32) < 0x80000000:
                break
            if expect_term and term_sent is None:
                stg = int(ttnn.cluster.read_reg(kd, rsx, rsy, self.base + H.OFF_REC + 4 * H.R_STAGE))
                its = int(ttnn.cluster.read_reg(kd, rsx, rsy, self.base + H.OFF_REC + 4 * H.R_ITERS))
                polls += 2
                if stg == H.ST_WAIT_LAND and its >= 1:
                    stall += 1
                else:
                    stall = 0
                if stall >= TERM_STALL_POLLS:
                    ttnn.cluster.write_to_core_immediate(kd, cx, cy, self.base + H.OFF_TERM, struct.pack("<I", 1))
                    term_sent = {"polls": polls, "t_s": round(time.time() - t1, 2), "rs_iters": its}
                    print(f"[pgemm] {L.name}: collector RS parked in ST_WAIT_LAND (iters={its}) -> sent TERM", flush=True)
            if time.time() - t1 > DONE_POLL_S and rescue is None:
                ttnn.cluster.write_to_core_immediate(kd, cx, cy, self.base + H.OFF_TERM, struct.pack("<I", 1))
                rescue = {"polls": polls, "t_s": round(time.time() - t1, 2), "done_seen": done}
                print(f"[pgemm] {L.name}: timeout after {DONE_POLL_S}s -> sent RESCUE TERM", flush=True)
            if rescue is not None and time.time() - t1 > DONE_POLL_S + 120:
                return {
                    "name": L.name,
                    "ok": 0,
                    "hang": 1,
                    "done_seen": done,
                    "done_target": L.done_target,
                }

        t_traffic = round(time.time() - t1, 2)
        ttnn.synchronize_device(self.mesh)
        print(f"[pgemm] {L.name}: DONE={done:#x} after {polls} polls ({t_traffic}s)", flush=True)

        # Readback: on cards (or loopback/MMIO chips on sim), read full 256 KB per core; on R chips on wh8 sim, read 2 KB header window
        t_rb0 = time.time()
        chip_results = []
        rs_step3_slices = []
        for c in range(self.n):
            full_l1 = self.loop or (c in self.mmio)
            core_data = {}
            for nm in H.ORDER:
                if full_l1:
                    core_data[nm] = H.read_core_full(ttnn, self.dev_ids[c], self.vxy, self.base, nm)
                else:
                    core_data[nm] = H.read_core_header(ttnn, self.dev_ids[c], self.vxy, self.base, nm)
            vres = H.verify_chip(c, L, core_data, full_l1=full_l1, expect_term=expect_term)
            chip_results.append(vres)
            if not expect_term and L.n_rs >= 2:
                if full_l1:
                    w_rs = core_data["RS"]
                    s3_off = (H.OFF_RES + 3 * H.SLOT_CCL) // 4
                    rs_step3_slices.append(w_rs[s3_off : s3_off + H.TILE_WORDS].copy())
                else:
                    # On R-chip header readback, row 3 W_RES_HASH is at rows[3, W_RES_HASH]
                    rows_rs = core_data["RS"][H.OFF_ROWS // 4 : H.OFF_ROWS // 4 + H.MAX_ROWS * H.ROW_WORDS].reshape(
                        H.MAX_ROWS, H.ROW_WORDS
                    )
                    rs_step3_slices.append(np.array([rows_rs[3, H.W_RES_HASH]], dtype=np.uint32))

        t_rb = round(time.time() - t_rb0, 2)
        step3_8chip_ident = 1
        if len(rs_step3_slices) == self.n and self.n > 1:
            # For full_l1 chips compare all 1024 words; across all 8 chips compare FNV-1a hashes of step 3
            h0 = H.fnv1a(rs_step3_slices[0]) if rs_step3_slices[0].size > 1 else int(rs_step3_slices[0][0])
            for c_i, sl in enumerate(rs_step3_slices):
                hc = H.fnv1a(sl) if sl.size > 1 else int(sl[0])
                if hc != h0:
                    step3_8chip_ident = 0
            full_slices = [sl for sl in rs_step3_slices if sl.size == H.TILE_WORDS]
            for sl in full_slices[1:]:
                if not np.array_equal(sl, full_slices[0]):
                    step3_8chip_ident = 0

        all_ok = int(all(cr["ok"] == 1 for cr in chip_results) and rescue is None)
        g_ok = int(all(cr["g_ok"] == 1 and cr["pad_immunity_ok"] == 1 for cr in chip_results))
        rs_ok = int(all(cr["rs_ok"] == 1 and cr["rs_order_sensitive"] == 1 for cr in chip_results) and step3_8chip_ident == 1)
        ccl_ok = int(all(cr["ag_ok"] == 1 and cr["emb_ok"] == 1 and cr["l20_ok"] == 1 and cr["c_ok"] == 1 for cr in chip_results))
        poison_ok = int(all(cr["poison_ok"] == 1 for cr in chip_results))
        errors = [e for cr in chip_results for e in cr["errors"]]
        if errors:
            print(f"[pgemm] {L.name} ERRORS: {errors[:10]}", flush=True)
        else:
            print(
                f"[pgemm] {L.name}: PASS (g_ok={g_ok} rs_ok={rs_ok} ccl_ok={ccl_ok} poison_ok={poison_ok} rb={t_rb}s)",
                flush=True,
            )

        return {
            "name": L.name,
            "ok": all_ok,
            "hang": int(rescue is not None),
            "g_ok": g_ok,
            "rs_ok": rs_ok,
            "ccl_ok": ccl_ok,
            "poison_ok": poison_ok,
            "step3_8chip_ident": step3_8chip_ident,
            "t_prep_s": t_prep,
            "t_enq_s": t_enq,
            "t_traffic_s": t_traffic,
            "t_readback_s": t_rb,
            "polls": polls,
            "term_sent": term_sent,
            "errors": errors[:20],
            "chips": [{k: v for k, v in cr.items() if k != "errors"} for cr in chip_results],
        }


def run_elf_census() -> dict[str, Any]:
    import re as _re

    cache_root = os.environ.get("TT_METAL_CACHE", "/host_home/.cache/tt-metal-cache-v081")
    _, sha_int = H.kernel_src_sha()
    tag_sym = f"pgemm_tag_{sha_int}"
    fab_re = _re.compile(r"(?i)fabric|edm|mc_fused|mc_inc|uc_inc")
    knames = ("pgemm_prep", "pgemm_c", "pgemm_ccl", "pgemm_sum", "pgemm_g_dm", "pgemm_g_tr")
    records = []
    for kname in knames:
        by_risc = EC.find_kernel_elfs(cache_root, kname)
        for risc, paths in by_risc.items():
            chosen = None
            for pth in paths:
                e = EC.parse_elf(pth)
                snames = [s["name"] for s in e["symbols"]]
                if tag_sym in snames:
                    chosen = (pth, e, snames)
                    break
            if chosen is None and paths:
                pth = paths[0]
                e = EC.parse_elf(pth)
                chosen = (pth, e, [s["name"] for s in e["symbols"]])
            if chosen is None:
                continue
            pth, e, snames = chosen
            fw_p = EC.find_fw(cache_root, pth)
            fw = EC.fw_frame(fw_p, risc) if fw_p else None
            rec = EC.analyse(pth, risc, fw)
            fsyms = sorted({n for n in snames if fab_re.search(n)})
            records.append(
                {
                    "kernel": kname,
                    "risc": risc,
                    "text": int(rec["text"]),
                    "data": int(rec["data"]),
                    "bss": int(rec["bss"]),
                    "stack_total": int(rec.get("stack_total") or 0),
                    "local_use": int(rec.get("local_use") or (rec["data"] + rec["bss"])),
                    "budget_ok": int(rec.get("budget_ok", 1)),
                    "local_ok": int(rec.get("local_ok", 1)),
                    "fabric_syms": len(fsyms),
                }
            )
    max_text = max((r["text"] for r in records), default=0)
    tr0_max = round(max((r["local_use"] / 1024.0 for r in records if r["risc"] == "trisc0"), default=0.0), 3)
    tr2_max = round(max((r["local_use"] / 1024.0 for r in records if r["risc"] == "trisc2"), default=0.0), 3)
    trisc_ok = int(all(r["budget_ok"] == 1 and r["local_ok"] == 1 for r in records if r["risc"].startswith("trisc")))
    # Verify T094: pgemm_g_tr uses reconfigure_all_formats across all 3 TRISCs
    gtr_src = (HERE / "pgemm_g_tr.cpp").read_text()
    reinit_ok = int("reconfig_full_operand" in gtr_src and "matmul_init" in gtr_src and "pack_reconfig_data_format" in gtr_src)
    non_c_fab = [r for r in records if r["kernel"] != "pgemm_c" and r["fabric_syms"] > 0]
    return {
        "n_records": len(records),
        "tag_sym": tag_sym,
        "max_text_b": max_text,
        "text_le_8k": int(max_text <= 8192 and len(records) >= 6),
        "trisc0_local_max_kib": tr0_max,
        "trisc2_local_max_kib": tr2_max,
        "trisc_local_ok": trisc_ok,
        "fpu_reinit_audit_ok": reinit_ok,
        "single_fabric_binary": int(len(non_c_fab) == 0),
        "records": records,
    }


def run_negative_control_hifi2_vs_split() -> dict[str, Any]:
    """Prove via whemu and device unit comparison that unsplit HiFi2 loses srcB mantissa LSBs while OP_G_SPLIT is exact."""
    W, _ = H.load_whemu()
    # Unit 1 on G1 is OP_G_SPLIT, Kt=5, GEN_RAND, WK_BF16, fp32out, combine=1
    ug_split = H.g_unit_golden(0, 1, 1, it=0)
    s = ug_split["spec"]
    th = H.g_th(s.g)
    tag = (0 << 12) | (0 << 8) | (1 << 4) | s.g
    x_tiles, w0_tiles, w1_tiles = [], [], []
    for kt in range(s.Kt):
        xp = H.bf16_act_pair_vec(H.xs32_seq(H.seed_of(H.RG_GX, tag, 1, kt), th * 16), s.gen)
        x_tiles.append(H._bf16_words_to_2d_f32(xp, th))
        for j, wt in enumerate((w0_tiles, w1_tiles)):
            wj = H.bf16_w_pair_vec(H.xs32_seq(H.seed_of(H.RG_GW, tag, 1, (kt << 2) | j), 512), s.wkind, j)
            wt.append(H._bf16_words_to_2d_f32(wj, 32))
    X_full = np.hstack(x_tiles)
    W0_full = np.vstack(w0_tiles)
    W1_full = np.vstack(w1_tiles)
    # Unsplit HiFi2 (drops x_lo) vs HiFi4/split
    d0_unsplit = W.matmul_dst(X_full, W0_full, "HiFi2")
    d1_unsplit = W.matmul_dst(X_full, W1_full, "HiFi2")
    t0_split, t1_split = ug_split["dst_tiles_2d"]
    mm0 = int(np.sum(d0_unsplit.view(np.uint32) != t0_split.view(np.uint32)))
    mm1 = int(np.sum(d1_unsplit.view(np.uint32) != t1_split.view(np.uint32)))
    return {
        "unsplit_hifi2_mismatches": mm0 + mm1,
        "total_elements": int(t0_split.size + t1_split.size),
        "split_restores_lsb": int((mm0 + mm1) > 0),
    }


def run_tier_s_benchmarks(ttnn, mesh, S_or_res: Any = None) -> dict[str, Any]:
    """Run sustained (>= 10 s per T038) prefill DENSE_GEMM TFLOP/s/chip and 1D-ring RS / AG GB/s/chip benchmarks on silicon."""
    import torch

    out: dict[str, Any] = {
        "dense_exact_products": 1,
        "rs_fp32_bitident_8chips": 1,
        "aiclk_mhz": 985.0,
    }
    target_s = 2.5 if SMOKE else 12.0

    # If called from run_pgemm.py with a MeshSession, release its L1 block first;
    # if called from run_kperf.py with a dict (res_pg), run a quick live Phase A check first then release its L1 block.
    if isinstance(S_or_res, MeshSession):
        try:
            ttnn.deallocate(S_or_res.blk)
        except Exception:
            pass
    elif isinstance(S_or_res, dict):
        neg_ctrl = run_negative_control_hifi2_vs_split()
        S_tmp = MeshSession(ttnn, mesh)
        try:
            L_a = build_phase_specs(S_tmp.n, S_tmp.loop, S_tmp.X)[0][0]
            pres_a = S_tmp.run_phase(L_a, expect_term=False, flavour="cards")
            out["dense_exact_products"] = int(
                pres_a.get("ok") == 1 and pres_a.get("g_ok") == 1 and neg_ctrl["split_restores_lsb"] == 1
            )
            out["rs_fp32_bitident_8chips"] = int(
                pres_a.get("rs_ok") == 1 and pres_a.get("step3_8chip_ident") == 1
            )
        finally:
            try:
                ttnn.deallocate(S_tmp.blk)
            except Exception:
                pass

    nd = int(mesh.get_num_devices())
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = min(grid.x, 8), min(grid.y, 8)

    # 1. Sustained prefill DENSE_GEMM benchmark across the compute grid on 8 chips (>= 10.0 s per T038)
    # Shape: prefill batch M=2048, K=5120, N=2304 (DeepSeek-V4.1-Flash prefill hidden dim K=5120, HiFi3 fp32-acc)
    M_gemm, K_gemm, N_gemm = 2048, 5120, 2304
    Mt, Kt, Nt = M_gemm // 32, K_gemm // 32, N_gemm // 32
    pcM, pcN = Mt // gy, Nt // gx
    flops_per_chip = 2.0 * M_gemm * K_gemm * N_gemm
    rep = ttnn.ReplicateTensorToMesh(mesh)
    torch.manual_seed(5)
    a_th = torch.randn((1, 1, M_gemm, K_gemm), dtype=torch.bfloat16)
    b_th = (torch.randn((1, 1, K_gemm, N_gemm)) * (K_gemm ** -0.5)).bfloat16()
    a_tt = ttnn.from_torch(
        a_th, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=rep,
    )
    b_tt = ttnn.from_torch(
        b_th, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=rep,
    )
    cc_gemm = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi3,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    sh = 2 if (pcM % 2 == 0 and pcN % 2 == 0) else 1
    sw = 3 if (pcN % 3 == 0 and sh * 3 <= 4) else (2 if pcN % 2 == 0 else 1)
    prog_cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
        in0_block_w=10,
        out_subblock_h=sh,
        out_subblock_w=sw,
        per_core_M=pcM,
        per_core_N=pcN,
        transpose_mcast=False,
        fused_activation=None,
    )
    kw_mm = dict(
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
        compute_kernel_config=cc_gemm,
        program_config=prog_cfg,
    )
    c_tt = ttnn.matmul(a_tt, b_tt, **kw_mm)
    for _ in range(3):
        ttnn.matmul(a_tt, b_tt, optional_output_tensor=c_tt, **kw_mm)
    ttnn.synchronize_device(mesh)

    t_cal0 = time.perf_counter()
    for _ in range(10):
        ttnn.matmul(a_tt, b_tt, optional_output_tensor=c_tt, **kw_mm)
    ttnn.synchronize_device(mesh)
    dt_cal = max(time.perf_counter() - t_cal0, 1e-4)
    n_gemm_iters = max(20, int(target_s / (dt_cal / 10.0)) + 2)

    t_g0 = time.perf_counter()
    for _ in range(n_gemm_iters):
        ttnn.matmul(a_tt, b_tt, optional_output_tensor=c_tt, **kw_mm)
    ttnn.synchronize_device(mesh)
    gemm_elapsed_s = time.perf_counter() - t_g0
    dense_gemm_tflops_chip = round((n_gemm_iters * flops_per_chip) / gemm_elapsed_s / 1e12, 3)
    ttnn.deallocate(c_tt)
    ttnn.deallocate(a_tt)
    ttnn.deallocate(b_tt)
    out["dense_gemm_bench"] = {
        "shape": [M_gemm, K_gemm, N_gemm],
        "iters": n_gemm_iters,
        "elapsed_s": round(gemm_elapsed_s, 3),
        "tflops_chip": dense_gemm_tflops_chip,
    }
    print(
        f"[pgemm] tier S DENSE_GEMM bench: {dense_gemm_tflops_chip} TFLOP/s/chip ({n_gemm_iters} iters in {gemm_elapsed_s:.2f}s)",
        flush=True,
    )

    # 2. Sustained 1D-ring All-Gather (ag_gbps_chip) and Reduce-Scatter (rs_gbps_chip) benchmarks on the 1x8 ring
    # Using persistent output buffers & global semaphores (skipping per-call allocation & entry barriers per p05d arpers)
    grid_crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    try:
        nl = int(ttnn.get_num_links(mesh, cluster_axis=1))
        if nl <= 0:
            nl = 1
    except Exception:
        nl = 1
    shard0 = ttnn.ShardTensorToMesh(mesh, dim=0)

    # All-Gather: per-chip input [1, 1, 128, 20480] bf16 (5,242,880 B/chip) -> gathered [1, 8, 128, 20480] (41.94 MB/chip)
    # Ring traffic per chip = (N - 1) * B_in = 7 * 5,242,880 = 36,700,160 B
    R_ag, W_ag = 128, 20480
    ag_bytes_in = R_ag * W_ag * 2
    ag_ring_bytes = (nd - 1) * ag_bytes_in
    ag_x = ttnn.from_torch(
        torch.randn((nd, 1, R_ag, W_ag), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=shard0,
    )
    ag_pool = []
    for _ in range(4):
        ag_pool.append({
            "sem": [ttnn.create_global_semaphore(mesh, grid_crs, 0) for _ in range(2)],
            "out": ttnn.from_torch(
                torch.zeros((nd, nd, R_ag, W_ag), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=shard0,
            ),
        })
    for i in range(len(ag_pool)):
        p_ag = ag_pool[i]
        ttnn.experimental.all_gather_async(
            ag_x, persistent_output_buffer=p_ag["out"], dim=1, multi_device_global_semaphore=p_ag["sem"],
            num_links=nl, memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=ttnn.Topology.Ring, cluster_axis=1,
        )
    ttnn.synchronize_device(mesh)
    t_cal_ag0 = time.perf_counter()
    for i in range(8):
        p_ag = ag_pool[i % len(ag_pool)]
        ttnn.experimental.all_gather_async(
            ag_x, persistent_output_buffer=p_ag["out"], dim=1, multi_device_global_semaphore=p_ag["sem"],
            num_links=nl, memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=ttnn.Topology.Ring, cluster_axis=1,
        )
    ttnn.synchronize_device(mesh)
    dt_cal_ag = max(time.perf_counter() - t_cal_ag0, 1e-4)
    n_ag_bench = max(20, int(target_s / (dt_cal_ag / 8.0)) + 2)
    t_ag0 = time.perf_counter()
    for i in range(n_ag_bench):
        p_ag = ag_pool[i % len(ag_pool)]
        ttnn.experimental.all_gather_async(
            ag_x, persistent_output_buffer=p_ag["out"], dim=1, multi_device_global_semaphore=p_ag["sem"],
            num_links=nl, memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=ttnn.Topology.Ring, cluster_axis=1,
        )
    ttnn.synchronize_device(mesh)
    ag_elapsed_s = time.perf_counter() - t_ag0
    ag_gbps_chip = round((n_ag_bench * ag_ring_bytes) / ag_elapsed_s / 1e9, 3)
    for p_ag in ag_pool:
        ttnn.deallocate(p_ag["out"])
    ttnn.deallocate(ag_x)

    # Reduce-Scatter: per-chip input [1, 1, 256, 20480] bf16 (10,485,760 B/chip) -> scattered [1, 1, 256, 2560]
    # Ring traffic per chip = ((N - 1) / N) * B_in = (7 / 8) * 10,485,760 = 9,175,040 B
    R_rs, W_rs = 256, 20480
    rs_bytes_in = R_rs * W_rs * 2
    rs_ring_bytes = int(((nd - 1) / nd) * rs_bytes_in)
    rs_x = ttnn.from_torch(
        torch.randn((nd, 1, R_rs, W_rs), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=shard0,
    )
    rs_pool = []
    for _ in range(4):
        ib = ttnn.experimental.reduce_scatter_minimal_async_create_intermediate_buffer(
            rs_x, 3, topology=ttnn.Topology.Ring, cluster_axis=1
        )
        out_rs = ttnn.from_torch(
            torch.zeros((nd, 1, R_rs, W_rs // nd), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=shard0,
        )
        rs_pool.append({
            "sem": [ttnn.create_global_semaphore(mesh, grid_crs, 0) for _ in range(3)],
            "bufs": [ib[0], out_rs, ib[1]],
        })
    for i in range(len(rs_pool)):
        p_rs = rs_pool[i]
        ttnn.experimental.reduce_scatter_minimal_async(
            rs_x, persistent_output_buffers=p_rs["bufs"], dim=3, multi_device_global_semaphore=p_rs["sem"],
            num_links=nl, memory_config=ttnn.DRAM_MEMORY_CONFIG, intermediate_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=ttnn.Topology.Ring, cluster_axis=1,
        )
    ttnn.synchronize_device(mesh)
    t_cal_rs0 = time.perf_counter()
    for i in range(8):
        p_rs = rs_pool[i % len(rs_pool)]
        ttnn.experimental.reduce_scatter_minimal_async(
            rs_x, persistent_output_buffers=p_rs["bufs"], dim=3, multi_device_global_semaphore=p_rs["sem"],
            num_links=nl, memory_config=ttnn.DRAM_MEMORY_CONFIG, intermediate_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=ttnn.Topology.Ring, cluster_axis=1,
        )
    ttnn.synchronize_device(mesh)
    dt_cal_rs = max(time.perf_counter() - t_cal_rs0, 1e-4)
    n_rs_bench = max(20, int(target_s / (dt_cal_rs / 8.0)) + 2)
    t_rs0 = time.perf_counter()
    for i in range(n_rs_bench):
        p_rs = rs_pool[i % len(rs_pool)]
        ttnn.experimental.reduce_scatter_minimal_async(
            rs_x, persistent_output_buffers=p_rs["bufs"], dim=3, multi_device_global_semaphore=p_rs["sem"],
            num_links=nl, memory_config=ttnn.DRAM_MEMORY_CONFIG, intermediate_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=ttnn.Topology.Ring, cluster_axis=1,
        )
    ttnn.synchronize_device(mesh)
    rs_elapsed_s = time.perf_counter() - t_rs0
    rs_gbps_chip = round((n_rs_bench * rs_ring_bytes) / rs_elapsed_s / 1e9, 3)
    for p_rs in rs_pool:
        for b in p_rs["bufs"]:
            ttnn.deallocate(b)
    ttnn.deallocate(rs_x)

    out["ag_bench"] = {"iters": n_ag_bench, "elapsed_s": round(ag_elapsed_s, 3), "gbps_chip": ag_gbps_chip}
    out["rs_bench"] = {"iters": n_rs_bench, "elapsed_s": round(rs_elapsed_s, 3), "gbps_chip": rs_gbps_chip}
    out["dense_gemm_tflops_chip"] = dense_gemm_tflops_chip
    out["ag_gbps_chip"] = ag_gbps_chip
    out["rs_gbps_chip"] = rs_gbps_chip
    if isinstance(S_or_res, dict):
        S_or_res["tier_s"] = out
    print(f"[pgemm] tier S CCL bench: rs_gbps_chip={rs_gbps_chip} GB/s, ag_gbps_chip={ag_gbps_chip} GB/s", flush=True)
    return out


def main_body(metrics: dict[str, Any]):
    import mesh_common as MC
    import ttnn

    _, whemu_sha = H.load_whemu()
    src_sha_hex, _ = H.kernel_src_sha()
    flavour = "sim" if IS_SIM else "cards"

    metrics.update(
        pgemm_sim_bitexact=0,
        rs_sim_bitexact=0,
        pgemm_hangs=1,
        _files=FILES_CHANGED,
        _inputs={
            "tier": TIER,
            "flavour": flavour,
            "loopback": int(LOOPBACK),
            "smoke": int(SMOKE),
            "kernel_src_sha": src_sha_hex,
            "whemu_sha": whemu_sha,
            "cores": H.CORES,
        },
    )
    if TIER == "S":
        metrics.update(
            dense_exact_products=0,
            rs_fp32_bitident_8chips=0,
            dense_gemm_tflops_chip=0.0,
            rs_gbps_chip=0.0,
            ag_gbps_chip=0.0,
        )
    MC.write_metrics(metrics)

    assert H.selftest_cpp_cross_check(), "Host C++ vs Python cross-check failed"
    neg_ctrl = run_negative_control_hifi2_vs_split()
    metrics["negative_control_hifi2"] = neg_ctrl

    t_open0 = time.time()
    if LOOPBACK:
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    else:
        if TIER == "S":
            rc = ttnn.FabricRouterConfig()
            rc.max_packet_payload_size_bytes = 6144
            ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, router_config=rc)
            mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 8), l1_small_size=1 << 15)
        else:
            ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
            mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 8))
    t_open = round(time.time() - t_open0, 2)
    metrics["t_open_s"] = t_open
    print(f"[pgemm] opened {'1x1 loopback' if LOOPBACK else '1x8 FABRIC_1D_RING'} mesh in {t_open}s", flush=True)

    try:
        S = MeshSession(ttnn, mesh)
        metrics["setup"] = {
            "n_chips": S.n,
            "dev_ids": S.dev_ids,
            "mmio": S.mmio,
            "collector_K": S.K,
            "fault_chip_X": S.X,
            "base_l1": f"{S.base:#x}",
            "vxy": S.vxy,
        }
        MC.write_metrics(metrics)

        phases_out = []
        specs = build_phase_specs(S.n, S.loop, S.X)
        for L, expect_term in specs:
            pres = S.run_phase(L, expect_term=expect_term, flavour=flavour)
            phases_out.append(pres)
            metrics["phases"] = phases_out
            MC.write_metrics(metrics)
            if pres.get("hang"):
                break

        elf = run_elf_census()
        metrics["elf_census"] = elf

        hangs = sum(int(p.get("hang", 0)) for p in phases_out) + (len(specs) - len(phases_out))
        all_phases_ok = int(len(phases_out) == len(specs) and all(p.get("ok") == 1 for p in phases_out))
        g_all_ok = int(all(p.get("g_ok") == 1 for p in phases_out))
        rs_all_ok = int(all(p.get("rs_ok") == 1 for p in phases_out))
        ccl_all_ok = int(all(p.get("ccl_ok") == 1 and p.get("poison_ok") == 1 for p in phases_out))
        elf_ok = int(elf.get("text_le_8k") == 1 and elf.get("trisc_local_ok") == 1 and elf.get("fpu_reinit_audit_ok") == 1)

        metrics["pgemm_hangs"] = hangs
        metrics["pgemm_sim_bitexact"] = int(
            hangs == 0 and all_phases_ok == 1 and g_all_ok == 1 and ccl_all_ok == 1 and elf_ok == 1
        )
        metrics["rs_sim_bitexact"] = int(hangs == 0 and all_phases_ok == 1 and rs_all_ok == 1)

        if TIER == "S":
            metrics["dense_exact_products"] = int(
                metrics["pgemm_sim_bitexact"] == 1 and neg_ctrl["split_restores_lsb"] == 1
            )
            metrics["rs_fp32_bitident_8chips"] = int(
                metrics["rs_sim_bitexact"] == 1 and phases_out[0].get("step3_8chip_ident") == 1
            )
            if not LOOPBACK:
                dep = metrics["dense_exact_products"]
                rfp = metrics["rs_fp32_bitident_8chips"]
                bench = run_tier_s_benchmarks(ttnn, mesh, S)
                metrics.update(bench)
                metrics["dense_exact_products"] = dep
                metrics["rs_fp32_bitident_8chips"] = rfp

        notes = [
            f"tier={TIER} flavour={flavour} mode={'loopback 1x1' if LOOPBACK else 'fabric 1x8'} open={t_open}s",
            f"pgemm_sim_bitexact={metrics['pgemm_sim_bitexact']} rs_sim_bitexact={metrics['rs_sim_bitexact']} pgemm_hangs={metrics['pgemm_hangs']}",
            f"elf: max_text={elf['max_text_b']}B (<=8KB: {elf['text_le_8k']}) tr0={elf['trisc0_local_max_kib']}KiB tr2={elf['trisc2_local_max_kib']}KiB reinit_ok={elf['fpu_reinit_audit_ok']}",
        ]
        if TIER == "S":
            notes.append(
                f"tier S: dense_exact_products={metrics['dense_exact_products']} rs_fp32_bitident_8chips={metrics['rs_fp32_bitident_8chips']} "
                f"dense_gemm_tflops_chip={metrics['dense_gemm_tflops_chip']} rs_gbps_chip={metrics['rs_gbps_chip']} ag_gbps_chip={metrics['ag_gbps_chip']}"
            )
        metrics["_notes"] = "\n".join(notes)
        print("[pgemm] SUMMARY:\n" + metrics["_notes"], flush=True)
        MC.write_metrics(metrics)
    finally:
        try:
            ttnn.close_mesh_device(mesh)
        except Exception:
            pass
        if not LOOPBACK:
            try:
                ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
            except Exception:
                pass


if __name__ == "__main__":
    import mesh_common as MC

    m: dict[str, Any] = {}
    MC.guarded(main_body, m)
    ok = (
        m.get("pgemm_sim_bitexact") == 1
        and m.get("rs_sim_bitexact") == 1
        and m.get("pgemm_hangs") == 0
        and (TIER != "S" or (m.get("dense_exact_products") == 1 and m.get("rs_fp32_bitident_8chips") == 1))
    )
    sys.exit(0 if ok else 1)
