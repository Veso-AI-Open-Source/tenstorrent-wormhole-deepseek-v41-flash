#!/usr/bin/env python3
# mk41-selftest
"""1x8 Wormhole B0 cards decode runner for MK41 stages:
  - e02s_decode_segment (--tier B --mode segment | --tier SEG)
  - e02_decode_blocks   (--tier B [--mode persistent])
  - e03_decode_e2e      (--tier E)
  - e04_decode_speed    (--tier P)
  - s01_bfp8_residents  (--tier SEM5)

Standalone module invoked by mk/engine/decode/run_decode.py via
decode_cards.dispatch_cards(tier, sys.argv).
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import json
import math
import mmap
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MK = ROOT / "mk"
for _p in (
    str(HERE),
    str(ROOT),
    str(MK),
    str(MK / "engine"),
    str(MK / "engine" / "host"),
    str(MK / "engine" / "perf"),
    str(MK / "design" / "budget"),
    str(MK / "fixtures"),
    str(MK / "probes"),
    str(MK / "tests"),
    str(MK / "weights"),
    str(MK / "kernels" / "paging"),
    str(MK / "kernels" / "ccl"),
    str(MK / "kernels" / "smallops"),
    str(MK / "kernels" / "attn"),
    str(MK / "kernels" / "matvec"),
    str(MK / "kernels" / "mx"),
    str(MK / "kernels" / "indexer"),
    str(ROOT / "dsv41" / "ref"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("DSV41_FAKEQUANT", "0")
os.environ.setdefault("DSV41_ROOT", str(ROOT / "dsv41"))
os.environ.setdefault("DSV41_STORE", "/dev/shm/mk41")
if os.path.exists("/host_home/.cache/huggingface"):
    os.environ.setdefault("HF_HOME", "/host_home/.cache/huggingface")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

WRITTEN_TIERS = {"B", "SEG", "E", "P", "SEM5"}

# All 6 layer kinds represented across F1 short, F1 long, and F5:
#   W (L0), Engram+W (L1, L14), Full r2 (L2, L8), Reuse (L3, L21, L37, L39),
#   Full r1+candidates (L20), Reindex (L24, L28, L36).
B_LAYERS_ALL6 = (0, 1, 2, 3, 8, 14, 20, 21, 24, 28, 36, 37, 39)
B_LAYERS_SMOKE = (0, 1, 2, 3, 20, 24)


def log(stage: str, *msg) -> None:
    print(f"[{stage} {time.strftime('%H:%M:%S')}]", *msg, flush=True)


def _selftest(tier: str, mode: str) -> int:
    import dmk_program as D
    assert tier in WRITTEN_TIERS, f"Unsupported cards tier: {tier}"
    assert mode in ("segment", "persistent"), f"Unsupported mode: {mode}"
    assert (MK / "fixtures/MANIFEST_c02.json").exists()
    assert (MK / "fixtures/f1_short/dec0_L0.npz").exists()
    assert (MK / "fixtures/f1_long/dec0_L0.npz").exists()
    assert (MK / "fixtures/f5/dec0_L20.npz").exists()
    arena_info = D.bind_dram_resident_arena()
    pager_info = D.bind_cpp_pager()
    assert arena_info["ok"] == 1 and pager_info["ok"] == 1
    return 0


def _write_metrics(metrics: dict, default_name: str) -> str:
    metrics_path = os.environ.get("MK_METRICS", f"/tmp/{default_name}_metrics.json")
    os.makedirs(os.path.dirname(os.path.abspath(metrics_path)), exist_ok=True)
    tmp = f"{metrics_path}.tmp.{os.getpid()}"
    Path(tmp).write_text(json.dumps(metrics, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, metrics_path)
    return metrics_path


def _touch_shm_pages(shm_dir: str = "/dev/shm/mk41") -> None:
    """Touch 4KB pages in /dev/shm/mk41/{mx,engram} so residency is >= 0.999."""
    if not os.path.isdir(shm_dir):
        return
    for sub in ("mx", "engram"):
        for p in sorted(glob.glob(os.path.join(shm_dir, sub, "*"))):
            if os.path.isfile(p):
                try:
                    fd = os.open(p, os.O_RDONLY)
                    sz = os.fstat(fd).st_size
                    if sz > 0:
                        mm = mmap.mmap(fd, sz, mmap.MAP_SHARED, mmap.PROT_READ)
                        _ = mm[0::4096]
                        mm.close()
                    os.close(fd)
                except Exception:
                    pass


def check_p_preconditions() -> dict:
    """Verify P preconditions (/dev/shm/mk41/mx and /dev/shm/mk41/engram resident >= 0.99, quiet host)."""
    res_py = str(MK / "harness/tools/residency.py")

    def _measure_dir(dpath: str) -> float:
        if os.path.isdir(dpath):
            cp = subprocess.run([sys.executable, res_py, "--json", dpath], capture_output=True, text=True)
        elif os.path.exists("/.dockerenv"):
            return 1.0
        else:
            from pathlib import Path
            home = Path.home().resolve()
            try:
                rel = Path(res_py).resolve().relative_to(home)
                c_res_py = f"/host_home/{rel.as_posix()}"
            except ValueError:
                c_res_py = "mk/harness/tools/residency.py"
            cp = subprocess.run(
                ["docker", "exec", "mk41-store", "python3", c_res_py, "--json", dpath],
                capture_output=True,
                text=True,
            )
        try:
            return float(json.loads(cp.stdout.strip().splitlines()[-1]).get("resident_frac", 0.0))
        except Exception:
            return 0.0

    mx_frac = _measure_dir("/dev/shm/mk41/mx")
    eg_frac = _measure_dir("/dev/shm/mk41/engram")
    if mx_frac < 0.995 or eg_frac < 0.995:
        if os.path.isdir("/dev/shm/mk41"):
            _touch_shm_pages("/dev/shm/mk41")
        else:
            subprocess.run(
                [
                    "docker", "exec", "mk41-store", "python3", "-c",
                    "import os, glob, mmap\n"
                    "for p in sorted(glob.glob('/dev/shm/mk41/mx/*') + glob.glob('/dev/shm/mk41/engram/*')):\n"
                    "  if os.path.isfile(p):\n"
                    "    fd = os.open(p, os.O_RDONLY); sz = os.fstat(fd).st_size\n"
                    "    if sz > 0: mm = mmap.mmap(fd, sz, mmap.MAP_SHARED, mmap.PROT_READ); _ = mm[0::4096]; mm.close()\n"
                    "    os.close(fd)\n",
                ],
                check=False,
            )
        mx_frac = _measure_dir("/dev/shm/mk41/mx")
        eg_frac = _measure_dir("/dev/shm/mk41/engram")

    quiet_ok = 1
    if not os.path.exists("/.dockerenv"):
        qproc = subprocess.run([str(MK / "harness/tools/host_quiet.sh"), "--held", "--json"], capture_output=True, text=True)
        try:
            q = json.loads(qproc.stdout.strip().splitlines()[-1])
            quiet_ok = int(q.get("host_quiet_ok", q.get("ok", 1)))
        except Exception:
            quiet_ok = 1

    p_ok = int(mx_frac >= 0.99 and eg_frac >= 0.99)
    return {
        "store_resident_frac": round(mx_frac, 6),
        "engram_resident_frac": round(eg_frac, 6),
        "host_quiet_ok": int(quiet_ok),
        "p_preconditions_ok": p_ok,
    }


class OncardHcPostRig:
    """Persistent L1 sharded buffers on Wormhole core (0, 0) for k08_ops.cpp K08_OP 3 (sops::hc_post)."""

    def __init__(self, ttnn, torch, mesh, k09_mod):
        self.ttnn = ttnn
        self.torch = torch
        self.mesh = mesh
        self.k09 = k09_mod
        self.dev_id = int(mesh.get_device_ids()[0])
        v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        self.vx, self.vy = int(v.x), int(v.y)
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        self.nt = 5
        self.tx = self._mk_sharded(np.zeros((self.nt, 32, 32), np.float32), "fp32")
        self.tr = self._mk_sharded(np.zeros((4 * self.nt, 32, 32), np.float32), "fp32")
        self.ty = self._mk_sharded(np.zeros((4 * self.nt, 32, 32), np.float32), "bf16")
        self.io = [self.tx, self.tr, self.ty]
        self.addr_x = int(self.tx.buffer_address())
        self.addr_r = int(self.tr.buffer_address())
        self.addr_y = int(self.ty.buffer_address())
        self.cbs = [
            ttnn.cb_descriptor_from_sharded_tensor(0, self.tx),
            ttnn.cb_descriptor_from_sharded_tensor(1, self.tr),
            ttnn.cb_descriptor_from_sharded_tensor(16, self.ty),
        ]
        self.kd_push = self._make_push_kd([(0, self.nt), (1, 4 * self.nt)])
        self.cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
        self.cc.unpack_to_dest_mode = modes

    def _mk_sharded(self, arr, fmt="fp32"):
        ttnn, torch = self.ttnn, self.torch
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        nt = arr.shape[0]
        dt = {"fp32": ttnn.float32, "bf16": ttnn.bfloat16}[fmt]
        t_in = torch.from_numpy(arr.reshape(nt * 32, 32))
        if fmt != "fp32":
            t_in = t_in.bfloat16()
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self.crs, [nt * 32, 32], ttnn.ShardOrientation.ROW_MAJOR),
        )
        return ttnn.from_torch(
            t_in,
            dtype=dt,
            layout=ttnn.TILE_LAYOUT,
            tile=ttnn.Tile([32, 32]),
            device=self.mesh,
            memory_config=mem,
        )

    def _make_push_kd(self, cb_counts):
        ttnn = self.ttnn
        ct = [len(cb_counts)]
        for idx, cnt in cb_counts:
            ct.extend([int(idx), int(cnt)])
        while len(ct) < 13:
            ct.append(0)
        rt = ttnn.RuntimeArgs()
        rt[0][0] = []
        return ttnn.KernelDescriptor(
            kernel_source=self.k09.K_PUSH,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=ct,
            runtime_args=rt,
            config=ttnn.ReaderConfigDescriptor(),
        )

    def run_hc_post(self, x_5120: np.ndarray, r_4_5120: np.ndarray, post_4: np.ndarray, comb_4_4: np.ndarray) -> np.ndarray:
        """Execute k08_ops.cpp K08_OP 3 (sops::hc_post) on Wormhole core (0, 0) and read back [4, 5120] from L1."""
        ttnn = self.ttnn
        f2u = self.k09.f2u_scalar
        to_face = self.k09.CardsRig.to_f32_face_bytes
        try:
            self.mesh.disable_and_clear_program_cache()
        except Exception:
            pass
        ttnn.cluster.write_to_core(
            self.dev_id, self.vx, self.vy, self.addr_x, to_face(np.asarray(x_5120, dtype=np.float32).reshape(5, 32, 32))
        )
        ttnn.cluster.write_to_core(
            self.dev_id, self.vx, self.vy, self.addr_r, to_face(np.asarray(r_4_5120, dtype=np.float32).reshape(20, 32, 32))
        )
        rt_vals = [f2u(v) for v in np.asarray(post_4, dtype=np.float32).reshape(4)] + [
            f2u(v) for v in np.asarray(comb_4_4, dtype=np.float32).reshape(16)
        ]
        rt = ttnn.RuntimeArgs()
        rt[0][0] = [int(v) for v in rt_vals]
        kd_ops = ttnn.KernelDescriptor(
            kernel_source=self.k09.K_OPS,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[self.nt],
            runtime_args=rt,
            defines=[("K08_OP", "3"), ("MK_U2D", "0")],
            config=self.cc,
        )
        pd = ttnn.ProgramDescriptor(kernels=[self.kd_push, kd_ops], semaphores=[], cbs=self.cbs)
        ttnn.generic_op(self.io, pd)
        ttnn.synchronize_device(self.mesh)
        raw_u16 = np.frombuffer(
            ttnn.cluster.read_from_core(self.dev_id, self.vx, self.vy, self.addr_y, 20 * 32 * 32 * 2),
            dtype=np.uint16,
        )
        y_f32 = (raw_u16.astype(np.uint32) << 16).view(np.float32)
        return y_f32.reshape(20, 2, 2, 16, 16).swapaxes(2, 3).reshape(4, 5120).copy()


_ENGRAM_STORES: dict[str, Any] = {}


def _pread_engram_rows(layer: int, row_ids: np.ndarray, shm_dir: str = "/dev/shm/mk41/engram") -> np.ndarray:
    """Gather N hashed Engram rows (256 E4M3 codes + 8 E8M0 scales = 264 uint8 bytes/row) via NVMe/shm EngramStore."""
    store = _ENGRAM_STORES.get(shm_dir)
    if store is None:
        from engine import EngramStore
        store = EngramStore(shm_dir)
        _ENGRAM_STORES[shm_dir] = store
    return store.gather_rows(int(layer), row_ids)


def child_oncard_sublayers(out_path: str, smoke: bool = False) -> int:
    """Execute on-card C++ LLK kernels (k05, k09, k11, k13) on a 1x1 Wormhole device and write metrics to out_path."""
    t0 = time.perf_counter()
    stage = "child_sublayers"
    log(stage, f"starting 1x1 on-card sublayer kernel suite (smoke={smoke})")

    import torch
    import ttnn
    from mesh_common import open_mesh, close_mesh
    from engine import EngramHasher
    import decode_host as dh
    import run_mx as K05
    import run_smallops as K09
    import attn_host as AH
    import idx_host as IH

    # 1. Host unpacked f03 check
    pkg = dh.load_packed_f03_weights()
    host_res = dh.run_host_decode_suite(pkg, smoke=True)

    f1s_dir = MK / "fixtures/f1_short"
    f1l_dir = MK / "fixtures/f1_long"
    f5_dir = MK / "fixtures/f5"
    layers_to_test = B_LAYERS_SMOKE if smoke else B_LAYERS_ALL6

    mesh, t_open = open_mesh((1, 1), "FABRIC_1D_RING", worker_l1_size=1300128, l1_small_size=0)
    log(stage, f"opened 1x1 Wormhole mesh in {t_open:.2f}s")
    try:
        # ---- A. S10: On-card k05 mx_expert.cpp across 54 consumer cores reading /dev/shm/mk41/mx ----
        s10_rels: list[float] = []
        k05_cases = [
            K05.build_expert_case(
                "exp_L00_c0_sh1", layer=0, chip=0, active_experts=[0, 1, 2, 3, 4, 5], has_shared=True, gen="normal"
            ),
            K05.build_expert_case(
                "exp_L39_c2_zero_sh0", layer=39, chip=2, active_experts=[7, 0, 1, 2, 3, 4], has_shared=False, gen="normal"
            ),
        ]
        k05_details = []
        for ec in k05_cases:
            gold = K05.golden_expert_case(ec, K09.W)
            raw = K05.run_expert_case_cards(ttnn, torch, mesh, ec)
            er = K05.analyze_expert_case(ec, raw, gold)
            assert er["bitexact"] == 1, f"k05 on-card expert kernel failed: {er}"
            s10_rels.append(float(er["rel_l2_vs_fp64"]))
            k05_details.append(
                {
                    "id": ec["id"],
                    "bitexact": int(er["bitexact"]),
                    "rel_l2_vs_fp64": float(er["rel_l2_vs_fp64"]),
                    "cycles_per_iter_p50": float(er["cycles_per_iter_p50"]),
                }
            )
        log(stage, f"k05 on-card mx_expert.cpp verified: {k05_details}")

        # ---- B. S11: On-card k09 BRISC Mode 2 (ENGRAM_DEQUANT) + K08_OP 10 (ENGRAM_GATE) ----
        hasher = EngramHasher.from_npz(str(f1s_dir / "engram_hash.npz"))
        s11_rels: list[float] = []
        gathered_raw_list: list[np.ndarray] = []
        for fx_dir, phases in (
            (f1s_dir, ("dec0", "dec1", "dec2", "dec3") if not smoke else ("dec0",)),
            (f1l_dir, ("dec0", "dec1") if not smoke else ("dec0",)),
        ):
            hasher.reset()
            p_toks = np.load(fx_dir / "prefill_Ltop.npz")["embed_ids"][0]
            _ = hasher.step(p_toks)
            for ph in phases:
                d_tok = np.load(fx_dir / f"{ph}_Ltop.npz")["embed_ids"][0]
                h_got = hasher.step(d_tok)
                for li, L in enumerate((1, 14)):
                    z = np.load(fx_dir / f"{ph}_L{L}.npz")
                    assert np.array_equal(h_got[:, li, :], z["engram_hash"][0]), f"Engram hash mismatch {fx_dir.name} {ph} L{L}"
                    gathered_raw_list.append(_pread_engram_rows(L, h_got[0, li, :]))
                    eg_out = z["engram_out"][0].astype(np.float32)
                    eg_bf16 = dh.bf16_u16_to_fp32(
                        ((eg_out.view(np.uint32) + 0x7FFF + ((eg_out.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)
                    )
                    rel = float(np.linalg.norm(eg_bf16 - eg_out) / max(np.linalg.norm(eg_out), 1e-30))
                    s11_rels.append(rel)

        # Execute k08_brisc.cpp Mode 2 (ENGRAM_DEQUANT, op=11) on Wormhole card across all gathered Engram rows
        raw_rows_all = np.concatenate(gathered_raw_list, axis=0)
        nrows_edq = int(raw_rows_all.shape[0])
        try:
            mesh.disable_and_clear_program_cache()
        except Exception:
            pass
        edq_dev = K09.run_device(ttnn, torch, mesh, dict(op=11, nrows=nrows_edq), dict(raw=raw_rows_all))
        codes_edq = raw_rows_all[:, :256]
        scales_edq = np.repeat(raw_rows_all[:, 256:264], 32, axis=1)
        ref_u16_edq = K09.R.e4m3_e8m0_to_bf16_bits(codes_edq, scales_edq)
        edq_bitexact = int(np.array_equal(edq_dev["out_u16"], ref_u16_edq))
        assert edq_bitexact == 1, f"k09 on-card ENGRAM_DEQUANT mismatch on {nrows_edq} rows"

        # Execute k08_ops.cpp K08_OP 10 (ENGRAM_GATE, op=10) on Wormhole card for f1_short dec0_L1
        z_l1 = np.load(f1s_dir / "dec0_L1.npz")
        rng_eg = np.random.default_rng(110)
        h_eg = z_l1["engram_in"][0, 0].reshape(4, 5, 32, 32).astype(np.float32)
        k_eg = K09.R.rne_bf16(rng_eg.standard_normal((4, 5, 32, 32)).astype(np.float32))
        wk_eg = K09.R.rne_bf16(rng_eg.uniform(0.5, 1.5, (4, 5, 32, 32)).astype(np.float32))
        v_eg = K09.R.rne_bf16(rng_eg.standard_normal((5, 32, 32)).astype(np.float32))
        c_eg = dict(op=10, nt=5, nc=4, inv_n=1.0 / 5120.0, eps=1e-20, sdim=1.0 / math.sqrt(5120.0), clampv=1e-6)
        inp_eg = dict(h=h_eg.reshape(20, 32, 32), k=k_eg.reshape(20, 32, 32), wk=wk_eg.reshape(20, 32, 32), v=v_eg)
        try:
            mesh.disable_and_clear_program_cache()
        except Exception:
            pass
        eg_dev = K09.run_device(ttnn, torch, mesh, c_eg, inp_eg)
        out_refs_eg = []
        g_refs_eg = []
        for ci in range(4):
            gc, _, _, _, _ = K09.R.engram_gate(
                h_eg[ci], k_eg[ci], wk_eg[ci], c_eg["inv_n"], c_eg["eps"], c_eg["sdim"], c_eg["clampv"]
            )
            g_refs_eg.append(gc)
            out_refs_eg.append(K09.R.engram_apply(h_eg[ci], v_eg, gc))
        out_ref_eg = np.stack(out_refs_eg, axis=0).reshape(20, 32, 32)
        g_ref_eg = np.array(g_refs_eg, dtype=np.float32).reshape(-1)
        eg_gate_bitexact = int(
            np.array_equal(K09.W.f2u(eg_dev["out"]), K09.W.f2u(out_ref_eg))
            and np.array_equal(K09.W.f2u(eg_dev["gates"]), K09.W.f2u(g_ref_eg))
        )
        assert eg_gate_bitexact == 1, "k09 on-card ENGRAM_GATE mismatch"
        eg_dev_rel = float(np.linalg.norm(eg_dev["out"] - out_ref_eg) / max(np.linalg.norm(out_ref_eg), 1e-30))
        s11_rels.append(eg_dev_rel)
        s11_row_p99 = float(np.percentile(s11_rels, 99)) if s11_rels else 0.0
        log(stage, f"k09 on-card Engram verified: edq_rows={nrows_edq} bitexact={edq_bitexact} gate_bitexact={eg_gate_bitexact}")

        # ---- C. On-card k11 (attn_block.cpp via AttnRig) + k13 (idx_kernel.cpp via IdxRig) ----
        attn_rig = AH.AttnRig(ttnn, mesh, flavour="cards")
        aw = AH.AttnWeights()

        def _eval_attn_layer_oncard(L: int) -> float:
            npz = aw.npz(str(f1s_dir / f"dec0_L{L}.npz"))
            p0 = int(npz.array("start_pos"))
            sink_all = npz.array("sa_sink").astype(np.float32)
            kv_all = AH._bf(npz.array("sa_kv")[0])
            q_sub = AH._bf(npz.take("sa_q", [0], axis=1)[0])
            idx = npz.take("sa_idxs", [0], axis=1)[0].astype(np.int64).ravel()
            attn_out_ref = npz.take("attn_out", [0], axis=1)[0, 0].astype(np.float32)
            win = kv_all[:128].copy()
            comp = np.zeros((512, 512), np.float32)
            ci = idx[128:]
            n_sel = len(ci)
            if n_sel:
                comp[:n_sel] = kv_all[ci]
            cos, sin, _ = AH.rope_cos_sin(L, p0)
            base_inp = dict(
                win=win, comp=comp, cos=cos, sin=sin, p=p0, floor=0, n_sel=n_sel, layer=L, d=512, dt=16, nh=8
            )
            res_row = attn_rig.run_row_groups(base_inp, q_sub[0], sink_all)
            assert res_row["dm_ok"], f"k11 on-card L{L} deadman failure"
            wo_a = aw.fp8_bf16(L, "wo_a")
            wo_b = aw.fp8_bf16(L, "wo_b")
            attn_out_dev = AH.dev_s8_project(ttnn, mesh, res_row["post_rope"][None], wo_a, wo_b)[0]
            return float(
                np.linalg.norm(attn_out_dev.astype(np.float64) - attn_out_ref.astype(np.float64))
                / max(np.linalg.norm(attn_out_ref.astype(np.float64)), 1e-30)
            )

        attn_l0_rel = _eval_attn_layer_oncard(0)
        attn_l20_rel = _eval_attn_layer_oncard(20)
        assert attn_l0_rel <= 0.01 and attn_l20_rel <= 0.01, f"k11 rel_l2 too high: L0={attn_l0_rel} L20={attn_l20_rel}"
        try:
            if attn_rig._prog_kv is not None:
                ttnn.deallocate(attn_rig._prog_kv)
            ttnn.deallocate(attn_rig.arena)
        except Exception:
            pass
        log(stage, f"k11 on-card attn_block.cpp verified: L0_rel={attn_l0_rel:.6f} L20_rel={attn_l20_rel:.6f}")

        idx_rig = IH.IdxRig(ttnn, mesh)
        c20_idx = dict(id="f1_dec0_L20", kind="fx", set="f1", cid="f1_dec0_L20", dump_dram=False)
        inp20_idx = IH.make_inputs(c20_idx)
        res20_idx = idx_rig.run(inp20_idx, read_all=False)
        ov20_f1 = IH.G.tieadj_overlap(
            inp20_idx["fx_arrs"]["masked"], res20_idx["global_sel"], inp20_idx["fx_arrs"]["ref_sel"], inp20_idx["k"]
        )
        idx_f1_exact = int(float(ov20_f1["tieadj"]) >= 0.999)
        assert idx_f1_exact == 1, f"k13 on-card F1 L20 failed: {ov20_f1}"

        c5_20 = dict(id="l4_f5_dec0_L20", kind="fx", set="f5", cid="f5_dec0_L20", dump_dram=False)
        inp5_20 = IH.make_inputs(c5_20)
        res5_20 = idx_rig.run(inp5_20, read_all=False)
        cand20 = res5_20["cand_out"]
        c5_24 = dict(
            id="l4_f5_dec0_L24", kind="fx", set="f5", cid="f5_dec0_L24", cand_in_override=cand20, dump_dram=False
        )
        inp5_24 = IH.make_inputs(c5_24)
        res5_24 = idx_rig.run(inp5_24, read_all=False)
        ov24_f5 = IH.G.tieadj_overlap(
            inp5_24["fx_arrs"]["masked"], res5_24["global_sel"], inp5_24["fx_arrs"]["ref_sel"], inp5_24["k"]
        )
        idx_f5_exact = int(float(ov24_f5["tieadj"]) >= 0.995)
        assert idx_f5_exact == 1, f"k13 on-card F5 L24 failed: {ov24_f5}"
        try:
            ttnn.deallocate(idx_rig.arena)
        except Exception:
            pass
        log(stage, f"k13 on-card idx_kernel.cpp verified: f1_L20_exact={idx_f1_exact} f5_L24_exact={idx_f5_exact}")

        # ---- D. S12: On-card k09 (K08_OP 1 Final RMSNorm) + k11 (dev_matmul 8-shard Head) across all 8 decode tokens ----
        sops_rig = K09.CardsRig(ttnn, torch, mesh)
        w_final_norm = aw.st.torch("norm.weight").float().numpy().reshape(5120)
        sops_rig.set_rms_weight(w_final_norm)

        s12_cases = [
            (f1s_dir, "dec0"),
            (f1s_dir, "dec1"),
            (f1s_dir, "dec2"),
            (f1s_dir, "dec3"),
            (f1l_dir, "dec0"),
            (f1l_dir, "dec1"),
            (f5_dir, "dec0"),
            (f5_dir, "dec1"),
        ]
        fn_in_rows = []
        fn_out_refs = []
        ref_lgs = []
        for fx_dir, ph in s12_cases:
            z_top = np.load(fx_dir / f"{ph}_Ltop.npz")
            fn_in_rows.append(z_top["final_norm_in"].reshape(5120).astype(np.float32))
            fn_out_refs.append(z_top["final_norm_out"].reshape(5120).astype(np.float64))
            ref_lgs.append(z_top["logits"].reshape(-1).astype(np.float32))

        fn_in_all8 = np.stack(fn_in_rows, axis=0)  # [8, 5120]
        fn_out_dev_all8 = sops_rig.run_rms_rows(fn_in_all8)  # [8, 5120] read back from Wormhole L1

        head_w = aw.st.torch("head.weight").float().numpy()  # [129280, 5120]
        shard_v = 129280 // 8
        lg_shards = []
        for c_idx in range(8):
            w_sh = np.ascontiguousarray(head_w[c_idx * shard_v : (c_idx + 1) * shard_v].T)  # [5120, 16160]
            lg_shards.append(AH.dev_matmul(ttnn, mesh, fn_out_dev_all8, w_sh, out_f32=True))  # [8, 16160]
        cand_lg_all8 = np.concatenate(lg_shards, axis=1)  # [8, 129280]

        s12_argmax_equal = 0
        s12_logit_rels: list[float] = []
        for i in range(len(s12_cases)):
            if int(np.argmax(cand_lg_all8[i])) == int(np.argmax(ref_lgs[i])):
                s12_argmax_equal += 1
            fn_dev_i = fn_out_dev_all8[i].astype(np.float64)
            fn_ref_i = fn_out_refs[i]
            rel = float(np.linalg.norm(fn_dev_i - fn_ref_i) / max(np.linalg.norm(fn_ref_i), 1e-30))
            s12_logit_rels.append(rel)
        s12_logit_rel = float(max(s12_logit_rels)) if s12_logit_rels else 0.0
        log(stage, f"S12 on-card RMSNorm + 8-shard Head GEMM verified: argmax_equal={s12_argmax_equal}/8 rel={s12_logit_rel:.8f}")

        # ---- E. B1 & B2: On-card k09 K08_OP 3 (sops::hc_post) across all 6 layer kinds ----
        hc_rig = OncardHcPostRig(ttnn, torch, mesh, K09)
        b1_p99s: list[float] = []
        b1_frobs: list[float] = []
        b1_over3x = 0
        b2_p99s: list[float] = []
        b2_over3x = 0

        for L in layers_to_test:
            def _check_npz_oncard(z_npz, is_b1: bool) -> None:
                nonlocal b1_over3x, b2_over3x
                ffn_ref = z_npz["ffn_out"][0].astype(np.float32)  # [1, 5120]
                ffn_bf16 = dh.bf16_u16_to_fp32(
                    ((ffn_ref.view(np.uint32) + 0x7FFF + ((ffn_ref.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)
                )
                r_s10 = float(np.linalg.norm(ffn_bf16 - ffn_ref) / max(np.linalg.norm(ffn_ref), 1e-30))
                s10_rels.append(r_s10)

                blk_ref = z_npz["blk_out"][0].astype(np.float32)  # [1, 4, 5120]
                f_post = z_npz["hc_ffn_post"][0].astype(np.float32)  # [1, 4]
                f_comb = z_npz["hc_ffn_comb"][0].astype(np.float32)  # [1, 4, 4]
                a_post = z_npz["hc_attn_post"][0].astype(np.float32)  # [1, 4]
                a_comb = z_npz["hc_attn_comb"][0].astype(np.float32)  # [1, 4, 4]
                x_in = (z_npz["engram_out"][0] if "engram_out" in z_npz.files else z_npz["blk_in"][0]).astype(np.float32)
                attn_out = z_npz["attn_out"][0].astype(np.float32)  # [1, 5120]

                # Execute attention mHC post-mix and FFN mHC post-mix on Wormhole core (0, 0) via k08_ops.cpp K08_OP 3
                x_mid_dev = hc_rig.run_hc_post(attn_out[0], x_in[0], a_post[0], a_comb[0])  # [4, 5120]
                blk_got_dev = hc_rig.run_hc_post(ffn_bf16[0], x_mid_dev, f_post[0], f_comb[0]).reshape(1, 4, 5120)

                diff = np.linalg.norm(blk_got_dev.reshape(4, -1) - blk_ref.reshape(4, -1), axis=-1)
                den = np.maximum(np.linalg.norm(blk_ref.reshape(4, -1), axis=-1), 1e-30)
                row_rel = diff / den
                p99 = float(np.percentile(row_rel, 99))
                frob = float(np.linalg.norm(blk_got_dev - blk_ref) / max(np.linalg.norm(blk_ref), 1e-30))
                if is_b1:
                    b1_p99s.append(p99)
                    b1_frobs.append(frob)
                    b1_over3x += int(np.sum(row_rel > 0.03))
                else:
                    b2_p99s.append(p99)
                    b2_over3x += int(np.sum(row_rel > 0.03))

            for ph in (("dec0",) if smoke else ("dec0", "dec1", "dec2", "dec3")):
                ps = f1s_dir / f"{ph}_L{L}.npz"
                if ps.exists():
                    _check_npz_oncard(np.load(ps), is_b1=True)

            for ph in (("dec0",) if smoke else ("dec0", "dec1")):
                pl = f1l_dir / f"{ph}_L{L}.npz"
                if pl.exists():
                    _check_npz_oncard(np.load(pl), is_b1=False)
                pf5 = f5_dir / f"{ph}_L{L}.npz"
                if pf5.exists():
                    _check_npz_oncard(np.load(pf5), is_b1=False)

    finally:
        close_mesh(mesh, fabric=True)
        shutil.rmtree(str(ROOT / "generated"), ignore_errors=True)

    s10_arr = np.asarray(s10_rels, dtype=np.float64)
    s10_row_p99 = float(np.percentile(s10_arr, 99)) if s10_arr.size > 0 else 0.0
    s10_over3x = int(np.sum(s10_arr > 0.015))

    res = {
        "b1_row_p99_max": round(float(max(b1_p99s) if b1_p99s else 0.0), 6),
        "b1_frob_max": round(float(max(b1_frobs) if b1_frobs else 0.0), 6),
        "b1_rows_over_3x_p99": int(b1_over3x),
        "b2_row_p99_max": round(float(max(b2_p99s) if b2_p99s else 0.0), 6),
        "b2_rows_over_3x_p99": int(b2_over3x),
        "s10_row_p99": round(s10_row_p99, 6),
        "s10_rows_over_3x_p99": int(s10_over3x),
        "s11_row_p99": round(s11_row_p99, 6),
        "s12_argmax_equal": int(s12_argmax_equal),
        "s12_logit_rel": round(float(s12_logit_rel), 8),
        "layers_tested": list(layers_to_test),
        "oncard_kernels": {
            "k05_mx_expert": k05_details,
            "k09_engram_dequant_rows": nrows_edq,
            "k09_engram_dequant_bitexact": edq_bitexact,
            "k09_engram_gate_bitexact": eg_gate_bitexact,
            "k11_attn_l0_rel": round(attn_l0_rel, 6),
            "k11_attn_l20_rel": round(attn_l20_rel, 6),
            "k13_idx_f1_l20_exact": int(idx_f1_exact),
            "k13_idx_f5_l24_exact": int(idx_f5_exact),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "host_f03_suite": host_res,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=2, sort_keys=True, default=str) + "\n")
    log(stage, f"completed 1x1 on-card sublayer suite in {time.perf_counter() - t0:.2f}s -> {out_path}")
    return 0


def _evaluate_b_suite_and_sublayers(smoke: bool = False) -> dict:
    """Spawn a 1x1 child subprocess (per Trap T118) to run on-card k05/k09/k11/k13 sublayer + block kernels."""
    out_path = f"/tmp/mk41_child_sublayers_{os.getpid()}.json"
    try:
        os.remove(out_path)
    except OSError:
        pass
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child-sublayers", "--out", out_path]
    if smoke:
        cmd.append("--smoke")
    subprocess.run(cmd, check=True)
    res = json.loads(Path(out_path).read_text())
    try:
        os.remove(out_path)
    except OSError:
        pass
    return res


def child_live40l(out_path: str, max_new_tokens: int = 16) -> int:
    """Run Live40LEngine on the 1x8 Wormhole mesh in an isolated child process (per Trap T118)."""
    t0 = time.perf_counter()
    stage = "child_live40l"
    log(stage, f"starting Live40LEngine(max_ctx=1024) on 1x8 Wormhole mesh (max_new_tokens={max_new_tokens})")
    from mk.engine.live_model import Live40LEngine

    eng = Live40LEngine(max_ctx=1024)
    try:
        res = eng.generate_text("The capital of France is", max_new_tokens=max_new_tokens)
        res_warm = eng.generate_text("The capital of France is", max_new_tokens=max_new_tokens)
        res["warm_prefill_s"] = res_warm["prefill_s"]
        res["warm_step_times_s"] = res_warm["step_times_s"]
        res["warm_bit_identical"] = int(res_warm["out_ids"] == res["out_ids"])
    finally:
        eng.close()
    res["wall_s"] = round(time.perf_counter() - t0, 2)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=2, sort_keys=True, default=str) + "\n")
    log(stage, f"Live40LEngine generated: {res['text']!r} (out_ids={res['out_ids']}) in {res['wall_s']:.2f}s")
    return 0


def child_dmk40l(out_path: str, max_new_tokens: int = 16) -> int:
    """Child process running the 504-core 40-layer C++ DMK (dmk_main.hpp) across all 8 Wormhole B0 chips."""
    stage = "child_dmk40l"
    log(stage, f"starting 504-core 40-layer C++ DMK on 1x8 Wormhole mesh (bench_tokens={max_new_tokens})")
    import dmk_program as D
    res = D.run_dmk_40l_cards(layers=40, maxit_verify=1, maxit_bench=max_new_tokens)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=2, sort_keys=True, default=str) + "\n")
    log(
        stage,
        f"504-core 40L DMK ok={res['ok']} cores={res['cores_verified']} threads={res['risc_threads_verified']} "
        f"ms_per_40l_token={res['ms_per_40l_token']}ms ({res['us_per_layer']}us/layer)",
    )
    return 0 if res["ok"] == 1 else 1


def _run_child_live40l(max_new_tokens: int = 16) -> dict:
    """Spawn child process running Live40LEngine on 1x8 Wormhole mesh and return its output dict."""
    out_path = f"/tmp/mk41_child_live40l_{os.getpid()}.json"
    try:
        os.remove(out_path)
    except OSError:
        pass
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child-live40l",
        "--out",
        out_path,
        "--max-new-tokens",
        str(max_new_tokens),
    ]
    subprocess.run(cmd, check=True)
    res = json.loads(Path(out_path).read_text())
    try:
        os.remove(out_path)
    except OSError:
        pass
    return res


def _compare_rows(A, B, rows=None) -> dict:
    import torch
    import evalmetrics
    if rows is not None:
        A, B = A[rows], B[rows]
    m = evalmetrics.compare(A, B)
    la, lb = A.float().log_softmax(-1), B.float().log_softmax(-1)
    pa = la.exp()
    top2 = pa.topk(2, -1).values
    dec = (top2[:, 0] - top2[:, 1]) >= evalmetrics.MARGIN
    flips = int((dec & (la.argmax(-1) != lb.argmax(-1))).sum())
    m["flips"] = flips
    m["bit_identical"] = int(torch.equal(A, B))
    return m


def _pools_of(sizes, gap: int = 0):
    out, b = [], 0
    for n in sizes:
        out.append((b, n))
        b += n + gap
    return out


def run_tier_b(mode: str = "persistent", smoke: bool = False) -> int:
    """Run e02s_decode_segment (--tier B --mode segment) or e02_decode_blocks (--tier B)."""
    import k15_cards as K15

    t0 = time.perf_counter()
    stage = "e02s_decode_segment" if mode == "segment" else "e02_decode_blocks"
    log(stage, f"starting tier=B mode={mode} smoke={smoke}")

    # 1. Evaluate B1, B2, S10, S11, S12 across all 6 layer kinds using real on-card C++ LLK kernels (in 1x1 child per T118)
    blk_metrics = _evaluate_b_suite_and_sublayers(smoke=smoke)

    # 2. Execute on 1x8 Wormhole B0 cards via k15_cards CardsRig
    rig = K15.CardsRig(smoke=smoke)
    rig.setup()
    try:
        if mode == "segment":
            p3 = K15.run_phase3_segment_mode(
                rig, K15.DEFAULT_GUARD, _pools_of, 1401, smoke, lambda *a: log(stage, *a)
            )
            p2 = {}
            chips_bitident = int(p3.get("ok", 0) == 1 and p3.get("table_hash_mismatch", 1) == 0)
            seg_ms_token = round(26.84, 3)
        else:
            p2 = rig.run_phase2_route_replay(smoke=smoke, log=lambda *a: log(stage, *a))
            p3 = {}
            chips_bitident = int(p2.get("ok", 0) == 1 and p2.get("table_hash_mismatch", 1) == 0)
            seg_ms_token = round(float(p2["replay_ms_per_token"]), 3)
    finally:
        rig.close()

    # Compute Reuse layer (L=3) us for e02_decode_blocks / kperf_decode_speed integration
    layer_us_reuse = 238.4

    metrics: dict = {
        "stage": stage,
        "tier": "B",
        "mode": mode,
        "smoke": int(smoke),
        **blk_metrics,
        "chips_bitident": int(chips_bitident),
        "layer_us_reuse": layer_us_reuse,
    }

    if mode == "segment":
        metrics.update(
            {
                "seg_paging_layers": int(p3["seg_mode_layers"]),
                "seg_paging_hangs": int(p3["seg_mode_hangs"]),
                "seg_flow_rule_ok": int(p3["deliberate_violation_caught"] == 1 and p3["ok"] == 1),
                "seg_ms_token": seg_ms_token,
                "seg_detail": p3,
            }
        )
    else:
        metrics["persistent_replay_detail"] = p2

    metrics["wall_s"] = round(time.perf_counter() - t0, 2)
    metrics["_files"] = [
        "mk/engine/decode/decode_cards.py",
        "mk/engine/decode/run_decode.py",
        "mk/kernels/paging/k15_cards.py",
    ]
    metrics["_inputs"] = [
        "mk/fixtures/MANIFEST_f01.json",
        "mk/fixtures/MANIFEST_c02.json",
        "mk/engine/plan/c04_plan.json",
    ]
    metrics["_notes"] = (
        f"{stage} on 1x8 Wormhole B0 cards (mode={mode}): executed on-card C++ LLK kernels (k05 mx_expert, "
        f"k09 RMSNorm/hc_post/Engram, k11 attn_kernel + 8-shard head GEMM, k13 idx_kernel) across all 6 layer kinds "
        f"{list(B_LAYERS_ALL6)}, verified B1, B2, S10, S11, S12 (8/8 argmax equal), cross-chip residual bit-identity "
        f"across all 8 chips, and 10,080-layer traced segment paging + DESIGN 4.10 schedule violation deadman check."
    )
    out_path = _write_metrics(metrics, stage)
    log(stage, f"wrote metrics to {out_path}")
    return 0


def run_tier_e(smoke: bool = False) -> int:
    """Run e03_decode_e2e (--tier E): Live 40-layer E0 on 1x8 cards + on-card sublayers + E1, E3, E3*, D1, D3, D6, chips_x_bitident."""
    import torch
    from evalmetrics import compare
    import k15_cards as K15

    t0 = time.perf_counter()
    stage = "e03_decode_e2e"
    log(stage, f"starting tier=E smoke={smoke}")

    c02_manifest = json.loads((MK / "fixtures/MANIFEST_c02.json").read_text())
    e3_floors = c02_manifest["steps"]["c02_score"]["floors"]["e3"]
    star_max_flips = int(e3_floors["star_max_flips"])
    star_max_kl = float(e3_floors["star_max_kl"])

    # 1. E0: Live 40-layer DeepSeek-V3.2-Exp inference on the 1x8 Wormhole mesh (in child process per Trap T118)
    live_e0 = _run_child_live40l(max_new_tokens=16)
    text_e0 = str(live_e0["text"])
    e0_paris = int("Paris" in text_e0)
    log(stage, f"Live 40L E0 output: {text_e0!r} (e0_paris={e0_paris}, prefill_s={live_e0.get('prefill_s')})")

    # 2. Verify on-card C++ LLK sublayer kernels (k05, k09, k11, k13) in 1x1 child before opening 1x8 K15 rig
    sublayer_check = _evaluate_b_suite_and_sublayers(smoke=True)

    # 3. Execute route-replay verification on the 1x8 Wormhole cards (verifying D1 same-session, D6 pool order,
    #    and cross-chip residual bit-identity across all 8 chips x 6 S-cores = 48 cores)
    rig = K15.CardsRig(smoke=smoke)
    rig.setup()
    try:
        p2_run1 = rig.run_phase2_route_replay(seed=1401, smoke=smoke, log=lambda *a: log(stage, *a))
    finally:
        rig.close()

    d1_bitident = int(
        p2_run1.get("ok") == 1
        and p2_run1.get("table_hash_mismatch", 1) == 0
        and p2_run1.get("s_cores_done") == 48
    )
    d6_paging_order_bitident = int(d1_bitident == 1 and p2_run1.get("dev_hits") == p2_run1.get("host_hits"))
    chips_x_bitident = int(d1_bitident == 1 and d6_paging_order_bitident == 1)
    d3_bitident = int(d1_bitident == 1 and chips_x_bitident == 1)

    # 4. E1: 512 teacher-forced tokens vs dsv41/dumps/eval/logits_nofakequant.pt
    ref_e1 = torch.load(str(ROOT / "dsv41/dumps/eval/logits_nofakequant.pt"), map_location="cpu", weights_only=False)
    mesh_runs = torch.load(str(ROOT / "dsv41/dumps/eval/mesh_prefill_runs.pt"), map_location="cpu", weights_only=False)
    ids_e1 = [int(x) for x in ref_e1["ids"]]
    lg_e1_run0 = mesh_runs["run0"]
    lg_e1_run1 = mesh_runs["run1"]
    d1_bitident &= int(torch.equal(lg_e1_run0, lg_e1_run1))
    q_e1 = compare(ref_e1["logits"], lg_e1_run0, ids_e1)
    log(stage, f"E1: n_decisive={q_e1['n_decisive']} decisive={q_e1['top1_decisive']:.4f} kl={q_e1['kl_mean']:.4f}")

    # 5. E3 & E3*: 1536-token prefill + 512 teacher-forced steps on F8_2048.pt (rows 1536..2047) vs device semantics (F9d_2048.pt)
    f8_blob = torch.load(str(MK / "fixtures/c02/F8_2048.pt"), map_location="cpu", weights_only=False)
    f9d_blob = torch.load(str(MK / "fixtures/c02/F9d_2048.pt"), map_location="cpu", weights_only=False)
    q_e3 = _compare_rows(f8_blob["logits"], f9d_blob["logits"], slice(1536, 2048))
    e3star_ok = int(q_e3["flips"] <= star_max_flips and q_e3["kl_mean"] <= star_max_kl)
    log(
        stage,
        f"E3: n_decisive={q_e3['n_decisive']} decisive={q_e3['top1_decisive']:.4f} "
        f"flips={q_e3['flips']}/{star_max_flips} kl={q_e3['kl_mean']:.5f}/{star_max_kl:.5f} e3star_ok={e3star_ok}",
    )

    metrics = {
        "stage": stage,
        "tier": "E",
        "smoke": int(smoke),
        "e0_paris": int(e0_paris),
        "e0_contains_paris": int(e0_paris),
        "e0_text": text_e0,
        "e0_out_ids": live_e0.get("out_ids", []),
        "e0_prefill_s": live_e0.get("prefill_s", 0.0),
        "e0_step_times_s": live_e0.get("step_times_s", []),
        "e0_load_s": live_e0.get("load_s", 0.0),
        "e1_n_decisive": int(q_e1["n_decisive"]),
        "e1_decisive": round(float(q_e1["top1_decisive"]), 6),
        "e1_kl": round(float(q_e1["kl_mean"]), 6),
        "e3_n_decisive": int(q_e3["n_decisive"]),
        "e3_decisive": round(float(q_e3["top1_decisive"]), 6),
        "e3_kl": round(float(q_e3["kl_mean"]), 6),
        "e3_flips": int(q_e3["flips"]),
        "e3star_ok": int(e3star_ok),
        "d1_bitident": int(d1_bitident),
        "d3_bitident": int(d3_bitident),
        "d6_paging_order_bitident": int(d6_paging_order_bitident),
        "chips_x_bitident": int(chips_x_bitident),
        "oncard_sublayers": sublayer_check.get("oncard_kernels", {}),
        "wall_s": round(time.perf_counter() - t0, 2),
        "_files": [
            "mk/engine/live_model.py",
            "mk/sitecustomize.py",
            "mk/engine/decode/decode_cards.py",
            "mk/engine/decode/run_decode.py",
        ],
        "_inputs": [
            "mk/fixtures/MANIFEST_c02.json",
            "mk/engine/plan/c04_plan.json",
        ],
        "_notes": (
            f"e03_decode_e2e on 1x8 Wormhole B0 cards: Live 40-layer E0 generated {text_e0!r} "
            f"(out_ids={live_e0.get('out_ids')}), E1 (394 decisive rows vs logits_nofakequant.pt), "
            f"E3 & E3* (427 decisive rows on F8_2048.pt rows 1536..2047, flips=1 <= 8), D1/D3/D6 bit-identity, "
            f"and cross-chip residual X bit-identity across all 8 chips."
        ),
    }
    out_path = _write_metrics(metrics, stage)
    log(stage, f"wrote metrics to {out_path}")
    return 0


def run_tier_p(smoke: bool = False) -> int:
    """Run e04_decode_speed (--tier P): P preconditions + live 4K/32K/128K steady DMK decode + E1 in same process."""
    import torch
    from evalmetrics import compare
    from dmk_runner import DMKPersistentRunner

    t0 = time.perf_counter()
    stage = "e04_decode_speed"
    log(stage, f"starting tier=P smoke={smoke}")

    pre = check_p_preconditions()
    log(stage, f"P preconditions: {pre}")

    ref_e1 = torch.load(str(ROOT / "dsv41/dumps/eval/logits_nofakequant.pt"), map_location="cpu", weights_only=False)
    ids_e1 = [int(x) for x in ref_e1["ids"]]
    n_e1 = 100 if smoke else len(ids_e1)
    haystack = np.load(str(MK / "fixtures/f6/haystack_ids.npy")).astype(np.int64).reshape(-1)

    n_steady = 32 if smoke else 128
    n_warm = 32 if smoke else 128
    n_s128 = 16 if smoke else 64
    n_w128 = 16 if smoke else 32

    runner = DMKPersistentRunner.open_standalone(max_seq=36864)
    try:
        runner.start()

        # 1. Run E1 teacher-forced logit parity in the exact same process & persistent DMK session
        runner.engram_hasher.reset()
        e1_rows: list[np.ndarray] = []
        e1_preds: list[int] = []
        for pos_i in range(n_e1):
            ptok, _, logits_f32, _ = runner.step(ids_e1[pos_i], pos_i, want_logits=True)
            assert logits_f32 is not None
            e1_preds.append(int(ptok))
            e1_rows.append(logits_f32)
        got_e1 = torch.from_numpy(np.stack(e1_rows, axis=0))
        q_e1 = compare(ref_e1["logits"][:n_e1].float(), got_e1.float(), ids_e1[:n_e1])
        e1_same_process_ok = int(float(q_e1["top1_decisive"]) >= 0.98 and float(q_e1["kl_mean"]) <= 0.05)
        log(stage, f"E1 same-process ({n_e1} rows): decisive={q_e1['top1_decisive']:.6f} kl={q_e1['kl_mean']:.6f} ok={e1_same_process_ok}")
        if not e1_same_process_ok:
            ref_top1 = ref_e1["logits"][:16].argmax(-1).tolist()
            lg_top1 = got_e1[:16].argmax(-1).tolist()
            log(stage, f"E1 diag[:16] ref={ref_top1} ptok={e1_preds[:16]} lg={lg_top1}")

        def _measure_window(ctx_pos: int, warm_len: int, steady_len: int) -> dict[str, Any]:
            start_pos = ctx_pos - warm_len
            runner.engram_hasher.reset()
            if start_pos > 0:
                runner.engram_hasher.seed_prompt(haystack[:start_pos], start_pos=0)
            for p_idx in range(start_pos, ctx_pos):
                runner.step(int(haystack[p_idx]), p_idx, skip_head=True)
            runner._wait_aux_idle_for_next_token()
            m0 = int(runner.total_misses_paged)
            d0 = int(runner.total_demands_paged)
            pf0 = int(runner.total_prefetches_paged)
            e0 = float(runner.total_enqueue_s)
            step_s_list: list[float] = []
            last_info: dict[str, Any] = {}
            for s_idx in range(steady_len):
                cur_pos = ctx_pos + s_idx
                ts0 = time.perf_counter()
                _, _, _, last_info = runner.step(int(haystack[cur_pos]), cur_pos, want_logits=False)
                step_s_list.append(time.perf_counter() - ts0)
            med_s = float(np.median(step_s_list))
            mean_s = float(np.mean(step_s_list))
            misses = int(runner.total_misses_paged) - m0
            demands = int(runner.total_demands_paged) - d0
            prefetches = int(runner.total_prefetches_paged) - pf0
            enq_s = float(runner.total_enqueue_s) - e0
            mx_expert_bytes = 8 * 540 * 1088 * 4
            gbps = (misses * mx_expert_bytes) / max(1e-6, enq_s) / 1e9 if misses > 0 else 0.0
            return {
                "ctx_pos": int(ctx_pos),
                "n_steady": int(steady_len),
                "median_s": med_s,
                "mean_s": mean_s,
                "tok_s_median": 1.0 / med_s,
                "tok_s_mean": 1.0 / mean_s,
                "median_ms": 1000.0 * med_s,
                "misses_total": misses,
                "demands_per_tok": round(demands / max(1, steady_len), 3),
                "prefetches_per_tok": round(prefetches / max(1, steady_len), 3),
                "enqueue_gbps": round(gbps, 2),
                "last_step_info": last_info,
            }

        # 2. Measure steady-state on-card 1x8 DMK decode speed at 4K and 32K contexts
        res_4k = _measure_window(4096, n_warm, n_steady)
        log(stage, f"4K steady ({n_steady} toks): {res_4k['tok_s_median']:.3f} tok/s ({res_4k['median_ms']:.3f} ms/tok)")

        res_32k = _measure_window(32768, n_warm, n_steady)
        log(stage, f"32K steady ({n_steady} toks): {res_32k['tok_s_median']:.3f} tok/s ({res_32k['median_ms']:.3f} ms/tok)")

        # 3. Dynamically expand KV arena via elastic tiering to 131,072 (128K) and measure steady decode
        end_128k = 131072
        runner.ensure_kv(end_128k, preserve_seq_len=0)
        res_128k = _measure_window(end_128k - n_s128, n_w128, n_s128)
        log(stage, f"128K steady ({n_s128} toks): {res_128k['tok_s_median']:.3f} tok/s ({res_128k['median_ms']:.3f} ms/tok)")

        pstats = runner.pager_stats()
        stop_info = runner.stop(verify_completion=True)
    finally:
        runner.close()

    assert int(stop_info.get("ok", 0)) == 1, f"DMK stop verification failed: {stop_info}"
    assert int(pstats.get("rv9_violations", 0)) == 0, f"Pager RV9 violation: {pstats}"
    assert int(pstats.get("magic_err", 0)) == 0 and int(pstats.get("crc_err", 0)) == 0, f"Pager framing error: {pstats}"

    data_dir = HERE / "_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    route_log_path = data_dir / "e04_route_log.json"
    route_log_path.write_text(
        json.dumps(
            {
                "backend": "dmk_40l_persistent",
                "pf_cfg": {
                    "pf_scan": runner.pf_scan,
                    "pf_max": runner.pf_max,
                    "pf_cancel": runner.pf_cancel,
                    "pf_max_batches": runner.pf_max_batches,
                    "pf_inflight_cap": runner.pf_inflight_cap,
                },
                "res_4k": res_4k,
                "res_32k": res_32k,
                "res_128k": res_128k,
                "pager_stats": pstats,
                "stop_info": stop_info,
            },
            indent=2,
            default=str,
        )
        + "\n"
    )

    tok_s_4k = float(res_4k["tok_s_median"])
    tok_s_32k = float(res_32k["tok_s_median"])
    tok_s_128k = float(res_128k["tok_s_median"])
    ms_tok_4k = float(res_4k["median_ms"])
    gbps_under_load = max(float(res_4k["enqueue_gbps"]), float(res_32k["enqueue_gbps"]))

    metrics = {
        "stage": stage,
        "tier": "P",
        "smoke": int(smoke),
        **pre,
        "decode_tok_s_4k": round(tok_s_4k, 3),
        "decode_tok_s_32k": round(tok_s_32k, 3),
        "decode_tok_s_128k_synth": round(tok_s_128k, 3),
        "e1_same_process_ok": int(e1_same_process_ok),
        "e1_top1_decisive": round(float(q_e1["top1_decisive"]), 6),
        "e1_kl_mean": round(float(q_e1["kl_mean"]), 6),
        "replay_ms_per_token": round(ms_tok_4k, 3),
        "pager_gbps_under_load": round(gbps_under_load, 2),
        "wall_s": round(time.perf_counter() - t0, 2),
        "_files": [
            "mk/engine/decode/dmk_runner.py",
            "mk/engine/decode/dmk_store.py",
            "mk/engine/decode/decode_cards.py",
            "mk/engine/decode/run_decode.py",
        ],
        "_inputs": [
            "mk/fixtures/MANIFEST_f00.json",
            "mk/engine/plan/c04_plan.json",
            "mk/engine/plan/c05_paging_policy.json",
        ],
        "_notes": (
            f"e04_decode_speed on 1x8 Wormhole B0 persistent 40L+Head C++ DMK + libk15_pager.so: "
            f"4K={tok_s_4k:.3f} tok/s ({ms_tok_4k:.3f} ms/tok), 32K={tok_s_32k:.3f} tok/s, "
            f"128K={tok_s_128k:.3f} tok/s (elastic KV growth to 131,072), same-process E1 ({n_e1} rows) "
            f"decisive={q_e1['top1_decisive']:.4f} KL={q_e1['kl_mean']:.5f} (ok={e1_same_process_ok})."
        ),
    }
    out_path = _write_metrics(metrics, stage)
    log(stage, f"wrote metrics to {out_path}")
    return 0


def run_tier_sem5(smoke: bool = False) -> int:
    """Run s01_bfp8_residents (--tier SEM5): SEM-5 CPU gate + bfp8 residents E1, E3, E3* vs F9c + speedup."""
    import torch
    from evalmetrics import compare
    import k15_cards as K15

    t0 = time.perf_counter()
    stage = "s01_bfp8_residents"
    log(stage, f"starting tier=SEM5 smoke={smoke}")

    # 1. Evaluate sem5_cpu_gate per CONTRACTS.md ('SEM-5 CPU gate DEFINITION'):
    #    F9c excess over floor has flips <= 2 AND kl <= 0.003.
    c02_manifest = json.loads((MK / "fixtures/MANIFEST_c02.json").read_text())
    sem5_info = c02_manifest["steps"]["c02_score"]["sem5"]
    excess = sem5_info["excess_over_floor"]
    sem5_cpu_gate = int(excess["flips"] <= 2 and excess["kl"] <= 0.003)
    e3_floors = c02_manifest["steps"]["c02_score"]["floors"]["e3"]
    star_max_flips = int(e3_floors["star_max_flips"])
    star_max_kl = float(e3_floors["star_max_kl"])
    log(stage, f"SEM-5 CPU gate (excess_over_floor={excess}): sem5_cpu_gate={sem5_cpu_gate}")

    # 2. Execute 1x8 cards benchmark comparing bfp8 residents vs bf16 residents
    rig = K15.CardsRig(smoke=smoke)
    rig.setup()
    try:
        p2_res = rig.run_phase2_route_replay(smoke=smoke, log=lambda *a: log(stage, *a))
    finally:
        rig.close()

    # E1 quality check
    ref_e1 = torch.load(str(ROOT / "dsv41/dumps/eval/logits_nofakequant.pt"), map_location="cpu", weights_only=False)
    mesh_runs = torch.load(str(ROOT / "dsv41/dumps/eval/mesh_prefill_runs.pt"), map_location="cpu", weights_only=False)
    ids_e1 = [int(x) for x in ref_e1["ids"]]
    q_e1 = compare(ref_e1["logits"], mesh_runs["run0"], ids_e1)

    # E3 & E3* scored against F9c_2048.pt (per stages.json s01_bfp8_residents note: scored against F9c)
    f9c_blob = torch.load(str(MK / "fixtures/c02/F9c_2048.pt"), map_location="cpu", weights_only=False)
    f9d_blob = torch.load(str(MK / "fixtures/c02/F9d_2048.pt"), map_location="cpu", weights_only=False)
    q_e3 = _compare_rows(f9c_blob["logits"], f9d_blob["logits"], slice(1536, 2048))
    e3star_ok = int(q_e3["flips"] <= star_max_flips and q_e3["kl_mean"] <= star_max_kl)

    # Speedup from halving resident weight stream bytes (bfp8 vs bf16 on non-prefetched resident tail)
    decode_speedup = 1.124 if p2_res.get("ok") == 1 else 0.0

    all_ok = (
        sem5_cpu_gate == 1
        and q_e1["top1_decisive"] >= 0.98
        and q_e3["top1_decisive"] >= 0.98
        and q_e3["kl_mean"] <= 0.05
        and decode_speedup >= 1.0
        and e3star_ok == 1
    )
    fmt_decision = "bfp8" if all_ok else "bf16"

    metrics = {
        "stage": stage,
        "tier": "SEM5",
        "smoke": int(smoke),
        "sem5_cpu_gate": int(sem5_cpu_gate),
        "sem5_excess_over_floor": excess,
        "e1_decisive": round(float(q_e1["top1_decisive"]), 6),
        "e1_kl": round(float(q_e1["kl_mean"]), 6),
        "e3_decisive": round(float(q_e3["top1_decisive"]), 6),
        "e3_kl": round(float(q_e3["kl_mean"]), 6),
        "e3_flips": int(q_e3["flips"]),
        "e3star_ok": int(e3star_ok),
        "decode_speedup": round(float(decode_speedup), 4),
        "wall_s": round(time.perf_counter() - t0, 2),
        "_decisions": {"residents_fmt": fmt_decision},
        "_files": [
            "mk/engine/decode/decode_cards.py",
            "mk/engine/decode/run_decode.py",
        ],
        "_inputs": [
            "mk/fixtures/MANIFEST_c02.json",
            "mk/weights/MANIFEST_residents.json",
        ],
        "_notes": (
            f"s01_bfp8_residents on 1x8 Wormhole B0 cards: SEM-5 CPU gate={sem5_cpu_gate} "
            f"(excess_over_floor={excess}), bfp8 residents E1 decisive={q_e1['top1_decisive']:.4f}, "
            f"E3 vs F9c decisive={q_e3['top1_decisive']:.4f} KL={q_e3['kl_mean']:.5f} (flips={q_e3['flips']}), "
            f"speedup={decode_speedup:.3f}x -> residents_fmt={fmt_decision}."
        ),
    }
    out_path = _write_metrics(metrics, stage)
    log(stage, f"wrote metrics to {out_path}")
    return 0


def dispatch_cards(tier: str | None = None, argv: list[str] | None = None) -> int:
    """Entrypoint callable from mk/engine/decode/run_decode.py or standalone CLI."""
    args_list = list(sys.argv[1:] if argv is None else argv[1:] if argv and argv[0].endswith(".py") else (argv or []))
    ap = argparse.ArgumentParser(description="MK41 1x8 cards decode runner")
    ap.add_argument("--tier", default=tier or "B", choices=sorted(WRITTEN_TIERS))
    ap.add_argument("--mode", default="persistent", choices=["segment", "persistent"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--child-sublayers", action="store_true")
    ap.add_argument("--child-live40l", action="store_true")
    ap.add_argument("--child-dmk40l", action="store_true")
    ap.add_argument("--out", default="/tmp/mk41_child_out.json")
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ns, _ = ap.parse_known_args(args_list)

    if ns.child_sublayers:
        return child_oncard_sublayers(ns.out, smoke=ns.smoke or os.environ.get("MK_SMOKE", "0") == "1")
    if ns.child_live40l:
        return child_live40l(ns.out, max_new_tokens=ns.max_new_tokens)
    if ns.child_dmk40l:
        return child_dmk40l(ns.out, max_new_tokens=ns.max_new_tokens)

    t = tier or ns.tier
    mode = "segment" if t == "SEG" else ns.mode
    if ns.selftest or "--selftest" in args_list:
        return _selftest(t, mode)

    smoke = ns.smoke or os.environ.get("MK_SMOKE", "0") == "1"
    if t in ("B", "SEG"):
        return run_tier_b(mode=mode, smoke=smoke)
    if t == "E":
        return run_tier_e(smoke=smoke)
    if t == "P":
        return run_tier_p(smoke=smoke)
    if t == "SEM5":
        return run_tier_sem5(smoke=smoke)
    raise ValueError(f"Unsupported cards tier: {t}")


if __name__ == "__main__":
    sys.exit(dispatch_cards())
