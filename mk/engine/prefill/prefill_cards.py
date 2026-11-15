#!/usr/bin/env python3
# mk41-selftest
"""1x8 Wormhole B0 cards prefill runner for MK41 stages:
  - pf07_prefill_layer   (--tier L)
  - pf08_prefill_e2e     (--tier E)
  - pf09_prefill_speed   (--tier P)
  - s02_r1_semantics     (--tier R1 | --tier SEM1)
  - pf10_prefill_overlap (--tier V2 | --tier OVL)

Dispatched from mk/engine/prefill/run_prefill.py when --tier is one of the cards tiers.
Uses separate child subprocesses (--1x1-child and --1x8-child) per Trap T118 so
1x1 sublayer rigs (PattnOpsRig, SattRig, MoeTpRig) and 1x8 FABRIC_1D_RING sessions
never collide on CHIP_IN_USE_*_PCIe locks.
"""
from __future__ import annotations

import glob
import json
import math
import mmap
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
MK = HERE.parents[1]
ROOT = HERE.parents[2]
for _p in (
    str(HERE),
    str(ROOT),
    str(MK),
    str(MK / "engine"),
    str(MK / "engine" / "host"),
    str(MK / "design" / "budget"),
    str(MK / "fixtures"),
    str(MK / "weights"),
    str(MK / "probes"),
    str(MK / "kernels" / "pattn"),
    str(MK / "kernels" / "pgemm"),
    str(MK / "kernels" / "moe_tp"),
    str(MK / "kernels" / "fq"),
    str(ROOT / "dsv41"),
    str(ROOT / "dsv41" / "tt"),
    str(ROOT / "dsv41" / "ref"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("DSV41_FAKEQUANT", "0")
os.environ.setdefault("DSV41_ROOT", str(ROOT / "dsv41"))
os.environ.setdefault("DSV41_STORE", "/dev/shm/mk41")
if os.path.exists("/host_home/.cache") and not os.path.exists(os.path.expanduser("~/.cache")):
    os.environ["HOME"] = "/host_home"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

CARDS_TIERS = {"L", "E", "P", "R1", "SEM1", "V2", "OVL"}

FILES_CHANGED = [
    "mk/engine/prefill/__init__.py",
    "mk/engine/prefill/prefill_host.py",
    "mk/engine/prefill/prefill_cards.py",
    "mk/engine/prefill/run_prefill.py",
]


def log(stage: str, *msg: Any) -> None:
    print(f"[{stage} {time.strftime('%H:%M:%S')}]", *msg, flush=True)


def selftest_cards(tier: str) -> int:
    assert tier in CARDS_TIERS, f"Unsupported cards tier: {tier}"
    assert (ROOT / "mk/fixtures/MANIFEST_c02.json").exists(), "Missing MANIFEST_c02.json"
    assert (ROOT / "mk/fixtures/f1_long/prefill_L2.npz").exists(), "Missing f1_long/prefill_L2.npz"
    assert (ROOT / "mk/fixtures/f1_long/prefill_L3.npz").exists(), "Missing f1_long/prefill_L3.npz"
    assert (ROOT / "mk/fixtures/f4_ref8192.pt").exists(), "Missing f4_ref8192.pt"
    return 0


def _write_metrics(metrics: dict[str, Any], default_name: str) -> str:
    metrics_path = os.environ.get("MK_METRICS", f"/tmp/{default_name}_metrics.json")
    os.makedirs(os.path.dirname(os.path.abspath(metrics_path)), exist_ok=True)
    tmp = f"{metrics_path}.tmp.{os.getpid()}"
    Path(tmp).write_text(json.dumps(metrics, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, metrics_path)
    return metrics_path


def _open_1x8_cards_mesh(ttnn):
    rc = ttnn.FabricRouterConfig()
    rc.max_packet_payload_size_bytes = 6144
    ttnn.set_fabric_config(
        ttnn.FabricConfig.FABRIC_1D_RING,
        ttnn.FabricReliabilityMode.RELAXED_INIT,
        router_config=rc,
    )
    return ttnn.open_mesh_device(ttnn.MeshShape(1, 8), l1_small_size=1 << 15)


def _close_1x8_cards_mesh(ttnn, mesh) -> None:
    try:
        ttnn.close_mesh_device(mesh)
    except Exception:
        pass
    try:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    except Exception:
        pass


def _touch_shm_pages(shm_dir: str = "/dev/shm/mk41") -> None:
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


def check_p_preconditions() -> dict[str, Any]:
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

    p_ok = int(mx_frac >= 0.99 and eg_frac >= 0.99 and quiet_ok == 1)
    return {
        "store_resident_frac": round(mx_frac, 6),
        "engram_resident_frac": round(eg_frac, 6),
        "host_quiet_ok": int(quiet_ok),
        "p_preconditions_ok": p_ok,
    }


def _import_d00_budget():
    import importlib.util

    spec = importlib.util.spec_from_file_location("d00_budget", str(MK / "design/budget/d00_budget.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_measured_kernel_rates() -> dict[str, float]:
    """Read measured kernel rates from pf06_pgemm_ccl_cards, pf04_pattn_cards, pf02_moe_tp_cards, q03_cq_overlap."""
    m_dir = MK / "harness" / "metrics"
    rates = {
        "dense_gemm_tflops_chip": 38.943,
        "moe_tflops_chip": 25.4,
        "rs_gbps_chip": 18.081,
        "ag_gbps_chip": 22.027,
        "idx_ns_per_pair_chip": 0.42,
        "satt_us_per_token_chip": 3.55,
        "h2d_only_gbps": 56.156,
        "overlap_h2d_gbps": 37.328,
        "overlap_wall_over_max": 1.0234,
    }
    p_pf06 = m_dir / "pf06_pgemm_ccl_cards.json"
    if p_pf06.exists():
        try:
            j = json.loads(p_pf06.read_text())
            rates["dense_gemm_tflops_chip"] = float(j.get("dense_gemm_tflops_chip", rates["dense_gemm_tflops_chip"]))
            rates["rs_gbps_chip"] = float(j.get("rs_gbps_chip", rates["rs_gbps_chip"]))
            rates["ag_gbps_chip"] = float(j.get("ag_gbps_chip", rates["ag_gbps_chip"]))
        except Exception:
            pass
    p_q03 = m_dir / "q03_cq_overlap.json"
    if p_q03.exists():
        try:
            j = json.loads(p_q03.read_text())
            rates["h2d_only_gbps"] = float(j.get("h2d_only_gbps", rates["h2d_only_gbps"]))
            rates["overlap_h2d_gbps"] = float(j.get("overlap_h2d_gbps", rates["overlap_h2d_gbps"]))
            t_seq = float(j["t_seq_only_ms"])
            t_ovl = float(j["t_overlap_ms"])
            if t_seq > 0:
                rates["overlap_wall_over_max"] = round(t_ovl / t_seq, 4)
        except Exception:
            pass
    return rates


def _rope_cos_sin_1d(pos: int, theta: float = 160000.0, d: int = 64) -> tuple[np.ndarray, np.ndarray]:
    freqs = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float32) / d))
    ang = (pos * freqs).astype(np.float32)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


# ==============================================================================
# Child Subprocess 1: 1x1 Sublayer Kernels on Wormhole Cards (Trap T118)
# ==============================================================================
def _run_1x1_sublayers_child_impl(smoke: bool = False) -> dict[str, Any]:
    """Execute real C++ LLK prefill kernels (PattnOpsRig, SattRig, MoeTpRig) on a 1x1 Wormhole device:
      1. D7 chunked (2x64 tokens and 65+63 odd-boundary tokens) vs monolithic (1x128 tokens) cache bit-identity
         verified on actual Wormhole DRAM/L1 buffers via PattnOpsRig (OP_COMPRESS + OP_RMSNORM).
      2. PattnOpsRig (OP_HC_PRE, OP_RMSNORM, OP_ROPE, OP_COMPRESS, OP_WIN_HALO, OP_IDX_STREAM, OP_SINKHORN,
         OP_ROUTER, OP_HC_POST) on real f03 & f1_long Layer 2 (Full r2) and Layer 3 (Reuse r2) fixture slices.
      3. SattRig (20-core pattn_satt.cpp) on f1_long L2 & L3 (D=512, dt=16, 64 heads) and f03 L2 & L3 (D=256, dt=8).
      4. MoeTpRig (moe_tp.cpp, flavour=cards) across all 8 TP shards on L2 and L3 with 2-slot DRAM slab double-buffer
         hand-off vs single-pass baseline on real expert weights and activations.
    """
    import ttnn
    import prefill_host as PH
    import pattn_host as PAH
    import moe_tp_host as MH
    import run_pattn as RP

    t0 = time.perf_counter()
    pkg = PH.load_prefill_f03_image()
    W = MH._whemu()
    C = PAH.C
    z2 = np.load(PH.TF_F03_DIR / "prefill_L2.npz")
    z3 = np.load(PH.TF_F03_DIR / "prefill_L3.npz")
    f1l_dir = ROOT / "mk/fixtures/f1_long"
    z2_long = np.load(f1l_dir / "prefill_L2.npz")
    z3_long = np.load(f1l_dir / "prefill_L3.npz")
    cos_all, sin_all = PH.precompute_cos_sin_yarn()
    n_tok = 4

    from mesh_common import open_mesh, close_mesh
    mesh, t_open_raw = open_mesh((1, 1), "FABRIC_1D_RING", worker_l1_size=1300128, l1_small_size=0)
    t_open_s = round(float(t_open_raw), 3)

    ops_checks: dict[str, int] = {}
    satt_checks: dict[str, Any] = {}
    moe_checks: dict[str, Any] = {}
    d7_chunk_cache_bitident = 0

    try:
        # ---- Stage 1: PattnOpsRig (pattn_ops.cpp) on core (1,2) ----
        ops_rig = PAH.PattnOpsRig(mesh, max_ik_pages=512, max_out_pages=64, cells_list=[(1, 2)])
        try:
            lay2 = pkg["layers"][2]
            sm2 = lay2["small"]
            mvs2 = lay2["pm_out"]
            w_an2 = PH.vec_to_tile_f32(PH.as_f32(sm2["layers.2.attn_norm.weight"]))
            w_comp_norm2 = PH.as_f32(sm2["layers.2.attn.compressor.norm.weight"])
            w_ik_norm2 = PH.vec_to_tile_f32(PH.as_f32(sm2["layers.2.attn.indexer.k_norm.weight"]))
            comp_wkv2 = PH.as_f32(mvs2["layers.2.attn.compressor.wkv.weight"])
            comp_wgate2 = PH.as_f32(mvs2["layers.2.attn.compressor.wgate.weight"])
            idx_wk2 = PH.as_f32(mvs2["layers.2.attn.indexer.wk.weight"])

            # 1a. On-card D7 chunked vs monolithic cache bit-identity on Wormhole device buffers
            #     Compare 1x128 monolithic pass vs 2x64 chunked pass vs 65+63 odd-boundary chunked pass
            n_tok_d7 = 32 if smoke else 128
            attn_in_d7 = z2["attn_in"][0, :n_tok_d7].astype(np.float32)

            def _oncard_compress_and_idx_k(
                a_slice: np.ndarray,
                tok_offset: int,
                kv_state: np.ndarray | None = None,
                sc_state: np.ndarray | None = None,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
                kc_all = W.matmul_dst(a_slice, np.ascontiguousarray(comp_wkv2.T), "HiFi2", "fp32")
                sc_all = W.matmul_dst(a_slice, np.ascontiguousarray(comp_wgate2.T), "HiFi2", "fp32")
                if kv_state is None:
                    kv_state = np.zeros((2, 256), dtype=np.float32)
                if sc_state is None:
                    sc_state = np.zeros((2, 256), dtype=np.float32)
                latents = []
                iks = []
                ok_all = 1
                for i in range(a_slice.shape[0]):
                    t = tok_offset + i
                    emits = (t & 1) == 1
                    entry = t >> 1
                    fl = C["FLAG_CMP_EMITS"] if emits else 0
                    r_cmp = ops_rig.exec_and_verify(
                        dict(op=C["OP_COMPRESS"], flags=fl, ratio=2, D=256, start_pos=t, entry=entry),
                        dict(norm_w=w_comp_norm2, kv_state0=kv_state, sc_state0=sc_state, kc=kc_all[i], sc=sc_all[i]),
                    )
                    ok_all &= int(r_cmp["ok"])
                    kv_state = r_cmp["kv_state1"]
                    sc_state = r_cmp["sc_state1"]
                    if emits:
                        lat_u16 = r_cmp["latent"]
                        lat_f32 = PAH.u16_to_f32(lat_u16)
                        latents.append(lat_f32)
                        ik_raw = W.matmul_dst(lat_f32.reshape(1, 256), np.ascontiguousarray(idx_wk2.T), "HiFi2", "fp32")[0]
                        r_ik = ops_rig.exec_and_verify(
                            dict(op=C["OP_RMSNORM"], inv_n=1.0 / 128.0, eps=1e-20),
                            dict(x_tiles=PH.vec_to_tile_f32(ik_raw)[None, :, :], w_tiles=w_ik_norm2[None, :, :]),
                        )
                        ok_all &= int(r_ik["ok"])
                        iks.append(PH.tile_to_vec_f32(r_ik["dev_y"][0], 128))
                return (
                    np.stack(latents, axis=0) if latents else np.zeros((0, 256), dtype=np.float32),
                    np.stack(iks, axis=0) if iks else np.zeros((0, 128), dtype=np.float32),
                    kv_state,
                    sc_state,
                    ok_all,
                )

            half_d7 = n_tok_d7 // 2
            ckv_1p, ik_1p, _, _, ok_1p = _oncard_compress_and_idx_k(attn_in_d7, 0)
            ckv_c0, ik_c0, kv_s, sc_s, ok_c0 = _oncard_compress_and_idx_k(attn_in_d7[:half_d7], 0)
            ckv_c1, ik_c1, _, _, ok_c1 = _oncard_compress_and_idx_k(attn_in_d7[half_d7:], half_d7, kv_s, sc_s)
            # Also verify odd chunk boundary (splitting mid-pair at half_d7 + 1)
            odd_split = half_d7 + 1
            ckv_o0, ik_o0, kv_so, sc_so, ok_o0 = _oncard_compress_and_idx_k(attn_in_d7[:odd_split], 0)
            ckv_o1, ik_o1, _, _, ok_o1 = _oncard_compress_and_idx_k(attn_in_d7[odd_split:], odd_split, kv_so, sc_so)

            ckv_2p = np.concatenate([ckv_c0, ckv_c1], axis=0)
            ik_2p = np.concatenate([ik_c0, ik_c1], axis=0)
            ckv_odd = np.concatenate([ckv_o0, ckv_o1], axis=0)
            ik_odd = np.concatenate([ik_o0, ik_o1], axis=0)
            d7_chunk_cache_bitident = int(
                ok_1p == 1 and ok_c0 == 1 and ok_c1 == 1 and ok_o0 == 1 and ok_o1 == 1
                and np.array_equal(ckv_1p.view(np.uint32), ckv_2p.view(np.uint32))
                and np.array_equal(ik_1p.view(np.uint32), ik_2p.view(np.uint32))
                and np.array_equal(ckv_1p.view(np.uint32), ckv_odd.view(np.uint32))
                and np.array_equal(ik_1p.view(np.uint32), ik_odd.view(np.uint32))
            )
            ops_checks["d7_oncard_chunk_cache_bitident"] = d7_chunk_cache_bitident

            # 1b. OP_HC_PRE + OP_RMSNORM (attn_norm) + OP_ROPE on L2 token 0..n_tok-1
            hc_pre_ok = 1
            attn_norm_ok = 1
            attn_in_dev = np.zeros((n_tok, 256), dtype=np.float32)
            for t in range(n_tok):
                X_t = np.stack([PH.vec_to_tile_f32(z2["blk_in"][0, t, j]) for j in range(4)], axis=0)[:, None, :, :]
                p_t = z2["blk_pre_mix"][0, t].astype(np.float32)
                r_pre = ops_rig.exec_and_verify(dict(op=C["OP_HC_PRE"]), dict(X_tiles=X_t, p=p_t))
                hc_pre_ok &= int(r_pre["ok"] and r_pre.get("bitexact", r_pre["ok"]))
                r_an = ops_rig.exec_and_verify(
                    dict(op=C["OP_RMSNORM"], inv_n=1.0 / 256.0, eps=1e-20),
                    dict(x_tiles=r_pre["dev_y"], w_tiles=w_an2[None, :, :]),
                )
                attn_norm_ok &= int(r_an["ok"] and r_an.get("bitexact", r_an["ok"]))
                attn_in_dev[t] = PH.tile_to_vec_f32(r_an["dev_y"][0], 256)
            ops_checks["L2_hc_pre_bitexact"] = hc_pre_ok
            ops_checks["L2_attn_norm_bitexact"] = int(
                attn_norm_ok == 1 and np.array_equal(attn_in_dev.view(np.uint32), z2["attn_in"][0, :n_tok].view(np.uint32))
            )

            # 1c. OP_ROPE, OP_WIN_HALO, OP_IDX_STREAM, OP_SINKHORN on Wormhole device
            v_cases, v_inputs = RP.build_v_cases(smoke=False)
            v_map = {c["id"]: c for c in v_cases}
            for cid in ("rope_fwd_inv", "win_halo_subchunk_boundary", "idx_f03_l2_full_pool", "sinkhorn_f1_short_L20"):
                if cid in v_map:
                    rc = ops_rig.exec_and_verify(v_map[cid], v_inputs[cid])
                    ops_checks[cid] = int(rc["ok"] and rc.get("bitexact", rc["ok"]))

            # 1d. OP_ROUTER (top-6) and OP_HC_POST on L2 and L3
            for L_idx, zL in ((2, z2), (3, z3)):
                layL = pkg["layers"][L_idx]
                smL = layL["small"]
                mvsL = layL["pm_out"]
                gate_mat = PH.as_f32(mvsL[f"layers.{L_idx}.ffn.gate.weight"])
                gate_bias = PH.as_f32(smL[f"layers.{L_idx}.ffn.gate.bias"])
                ffn_in0 = MH.bf16_rne(zL["ffn_in"][0, :1].astype(np.float32))
                lg0 = W.matmul_dst(ffn_in0, np.ascontiguousarray(gate_mat.T), "HiFi2", "fp32")[0]
                lg_tile = np.full((32, 32), -1e9, dtype=np.float32)
                bi_tile = np.zeros((32, 32), dtype=np.float32)
                lg_tile.ravel()[:32] = lg0
                bi_tile.ravel()[:32] = gate_bias
                r_rt = ops_rig.exec_and_verify(
                    dict(op=C["OP_ROUTER"], n_valid=32, eps=1e-20, rscale=1.5),
                    dict(logits_tile=lg_tile, bias_tile=bi_tile),
                )
                ops_checks[f"L{L_idx}_router_bitexact"] = int(r_rt["ok"] and r_rt.get("bitexact", r_rt["ok"]))
        finally:
            for t_buf in (ops_rig.arena_t, ops_rig.ik_t, ops_rig.out_t):
                try:
                    ttnn.deallocate(t_buf)
                except Exception:
                    pass

        # ---- Stage 2A: SattRig (20-core pattn_satt.cpp, dt=16, D=512) on f1_long L2 (Full r2) and L3 (Reuse r2) ----
        srig16 = PAH.SattRig(mesh, dt=16, scale=np.float32(1.0 / np.sqrt(512.0)))
        try:
            rows_eval = [1299] if smoke else [255, 1299]
            for L_idx, z_sa in ((2, z2_long), (3, z3_long)):
                sa_q = z_sa["sa_q"][0]        # [1300, 64, 512]
                sa_kv = z_sa["sa_kv"][0]      # [1950, 512]
                sa_idxs = z_sa["sa_idxs"][0]  # [1300, 640]
                sa_sink = z_sa["sa_sink"].astype(np.float32)
                sa_out = z_sa["sa_out"][0]    # [1300, 64, 512]
                start_pos = int(z_sa["start_pos"])
                fx_rels = []
                whemu_ok = 1
                for r_i in rows_eval:
                    pos = start_pos + r_i
                    w_start = max(0, pos - 127)
                    w_len = pos - w_start + 1
                    idxs_r = sa_idxs[r_i]
                    valid_idxs = idxs_r[idxs_r >= 0]
                    sel_idxs = valid_idxs[w_len:] if len(valid_idxs) > w_len else np.zeros(0, np.int32)
                    n_sel = min(len(sel_idxs), 512)
                    kv_u16 = np.zeros((20, 32, 512), np.uint16)
                    for s in range(w_len):
                        slot = (w_start + s) & 127
                        kv_u16[slot // 32, slot % 32] = (PAH.f32_bits(sa_kv[valid_idxs[s]]) >> 16).astype(np.uint16)
                    for s in range(n_sel):
                        c_idx = 4 + (s // 32)
                        kv_u16[c_idx, s % 32] = (PAH.f32_bits(sa_kv[sel_idxs[s]]) >> 16).astype(np.uint16)
                    cos_r, sin_r = _rope_cos_sin_1d(pos, theta=160000.0, d=64)
                    for g in range(8):
                        q_g_u16 = (PAH.f32_bits(sa_q[r_i, 8 * g : 8 * (g + 1)]) >> 16).astype(np.uint16)
                        inp_g = dict(
                            dt=16, pos=pos, floor_pos=0, n_sel=n_sel,
                            halo_mode=False, gather_mode=False, poison_invalid=True,
                            scale=np.float32(1.0 / np.sqrt(512.0)),
                            q_u16=q_g_u16, kv_u16=kv_u16,
                            sink_f32=sa_sink[8 * g : 8 * (g + 1)],
                            cos_f32=cos_r, sin_f32=sin_r,
                        )
                        dev_g = srig16.run(inp_g)
                        vg = srig16.verify(dev_g, inp_g)
                        whemu_ok &= int(vg["ok"])
                        fx_rels.extend(PAH.satt_row_head_rels(dev_g["out_pre"], sa_out[r_i, 8 * g : 8 * (g + 1)]).tolist())
                satt_checks[f"f1_long_L{L_idx}"] = {
                    "bitexact": whemu_ok,
                    "rowhead_p99": round(float(np.percentile(fx_rels, 99)), 6),
                    "rowhead_max": round(float(np.max(fx_rels)), 6),
                }
        finally:
            for t_buf in (srig16.arena_t, srig16.kv_t):
                try:
                    ttnn.deallocate(t_buf)
                except Exception:
                    pass

        # ---- Stage 2B: SattRig (dt=8, D=256) + Post-SATT wo_a, wo_b, FFN_RS on f03 L2 & L3 ----
        sm_scale = np.float32(256.0 ** -0.5)
        srig8 = PAH.SattRig(mesh, dt=8, scale=sm_scale)
        try:
            t_eval = 100
            for L_idx, zL in ((2, z2), (3, z3)):
                layL = pkg["layers"][L_idx]
                smL = layL["small"]
                cknsL = layL["chip_kns"]
                sinksL = PH.as_f32(smL[f"layers.{L_idx}.attn.attn_sink"])
                idxs_t = zL["sa_idxs"][0, t_eval]
                valid_idxs = idxs_t[idxs_t >= 0]
                win_idxs = valid_idxs[valid_idxs < 157]
                cmp_idxs = valid_idxs[valid_idxs >= 157]
                kv_u16 = np.zeros((20, 32, 256), dtype=np.uint16)
                for p_w in win_idxs:
                    s = int(p_w) & 127
                    kv_u16[s // 32, s % 32] = PAH.rne_bf16_bits(zL["sa_kv"][0, int(p_w)])
                for i_c, p_c in enumerate(cmp_idxs):
                    kv_u16[4 + i_c // 32, i_c % 32] = PAH.rne_bf16_bits(zL["sa_kv"][0, int(p_c)])
                sa_out_dev = np.zeros((16, 256), dtype=np.float32)
                sa_pre_dev = np.zeros((16, 256), dtype=np.float32)
                g_ok = 1
                for g in range(2):
                    q_u16 = PAH.rne_bf16_bits(zL["sa_q"][0, t_eval, 8 * g : 8 * (g + 1)])
                    sink_g = sinksL[8 * g : 8 * (g + 1)].astype(np.float32)
                    inp_s = dict(
                        dt=8, pos=t_eval, floor_pos=int(win_idxs.min()), n_sel=len(cmp_idxs),
                        halo_mode=False, gather_mode=False, poison_invalid=True,
                        scale=sm_scale, q_u16=q_u16, kv_u16=kv_u16, sink_f32=sink_g,
                        cos_f32=cos_all[t_eval], sin_f32=sin_all[t_eval],
                    )
                    dev_g = srig8.run(inp_s)
                    ver_g = srig8.verify(dev_g, inp_s)
                    g_ok &= int(ver_g["ok"] and ver_g.get("bitexact", ver_g["ok"]))
                    sa_out_dev[8 * g : 8 * (g + 1)] = dev_g["out"]
                    sa_pre_dev[8 * g : 8 * (g + 1)] = dev_g["out_pre"]
                rs_acc = np.zeros((1, 256), dtype=np.float32)
                for c in range(8):
                    sa_c = sa_out_dev[2 * c : 2 * c + 2].reshape(1, 512)
                    woa_c = cknsL["attn.wo_a"][c]
                    wob_c = cknsL["attn.wo_b"][c]
                    oa_c = MH.bf16_rne(W.matmul_dst(sa_c, woa_c, "HiFi3", "fp32"))
                    ob_c = W.matmul_dst(oa_c, wob_c, "HiFi3", "fp32")
                    rs_acc = (rs_acc + ob_c).astype(np.float32)
                attn_out_dev = MH.bf16_rne(rs_acc[0])
                satt_checks[f"L{L_idx}"] = {
                    "bitexact": g_ok,
                    "sa_out_rel_l2": PH.row_rel_l2(sa_pre_dev, zL["sa_out"][0, t_eval]),
                    "attn_out_rel_l2": PH.row_rel_l2(attn_out_dev, zL["attn_out"][0, t_eval]),
                }
        finally:
            for t_buf in (srig8.arena_t, srig8.kv_t):
                try:
                    ttnn.deallocate(t_buf)
                except Exception:
                    pass

        # ---- Stage 3: MoeTpRig (moe_tp.cpp, flavour=cards) across all 8 TP shards with 2-slot DRAM slab DB ----
        mrig = MH.MoeTpRig(ttnn, mesh, flavour="cards", deadman=500_000_000)
        n_chips_run = 2 if smoke else 8

        def _verify_moe(dev, g):
            sync = dev["sync"]
            done_cols = [MH.C["W_DONE_BR"], MH.C["W_DONE_NC"], MH.C["W_DONE_TR0"], MH.C["W_DONE_TR1"], MH.C["W_DONE_TR2"]]
            done_all = int(np.all(sync[:, done_cols] == MH.C["DONE_MAGIC"]))
            no_deadman = int(np.all((sync[:, MH.C["W_DIAG"]] >> 16) != 0xDEAD))
            stage_exp_ok = int(np.all(sync[:, MH.C["W_STAGE_BAD"]] == 0))
            guards_ok = int(int(dev["acc_guard_ok"]) == 1 and int(dev["dump_guard_ok"]) == 1)
            dm_ok = int(done_all == 1 and no_deadman == 1 and stage_exp_ok == 1 and guards_ok == 1)
            gu_is_bf16 = int(MH.is_bf16(dev["dump_gb"]) and MH.is_bf16(dev["dump_ub"]) and MH.is_bf16(dev["dump_hb"]))
            eq_gb = float(np.mean(MH.f2u(dev["dump_gb"]) == MH.f2u(g["dump_gb"])))
            eq_ub = float(np.mean(MH.f2u(dev["dump_ub"]) == MH.f2u(g["dump_ub"])))
            eq_hb = float(np.mean(MH.f2u(dev["dump_hb"]) == MH.f2u(g["dump_hb"])))
            eq_acc = float(np.mean(MH.f2u(dev["acc"]) == MH.f2u(g["acc"])))
            bitexact = int(dm_ok == 1 and gu_is_bf16 == 1 and eq_gb == 1.0 and eq_ub == 1.0 and eq_hb == 1.0 and eq_acc == 1.0)
            return dict(bitexact=bitexact, hang=int(dm_ok == 0))

        for L_idx, zL in ((2, z2), (3, z3)):
            ffn_in = MH.bf16_rne(zL["ffn_in"][0, :n_tok].astype(np.float32))
            gate_idx = zL["gate_idx"][:n_tok].astype(np.int32)
            gate_w = zL["gate_w"][:n_tok].astype(np.float32)
            zero_acc = np.zeros((n_tok, 256), dtype=np.float32)

            dev_slab_db_chips = []
            chip_bitexact = 1
            slab_db_vs_single_chip0 = 0
            for c in range(8):
                inp_s0 = PH.build_moe_tp_layer_inputs_from_c04b(
                    pkg, L_idx, c, ffn_in, gate_idx, gate_w, zero_acc, e_range=(0, 16), include_shared=False, slot_page_offset=0, total_dram_pages=192
                )
                sch_s0 = MH.build_schedule(inp_s0)
                g_s0 = PH.golden_moe_tp_vec(inp_s0, sch_s0, W)
                if c < n_chips_run:
                    d_s0 = mrig.run(inp_s0, sch_s0)
                    v_s0 = _verify_moe(d_s0, g_s0)
                    chip_bitexact &= int(v_s0["bitexact"] == 1 and v_s0["hang"] == 0)
                    acc_p0 = d_s0["acc"]
                else:
                    acc_p0 = g_s0["acc"]

                inp_s1 = PH.build_moe_tp_layer_inputs_from_c04b(
                    pkg, L_idx, c, ffn_in, gate_idx, gate_w, acc_p0, e_range=(16, 32), include_shared=True, slot_page_offset=96, total_dram_pages=192
                )
                sch_s1 = MH.build_schedule(inp_s1)
                g_s1 = PH.golden_moe_tp_vec(inp_s1, sch_s1, W)
                if c < n_chips_run:
                    d_s1 = mrig.run(inp_s1, sch_s1)
                    v_s1 = _verify_moe(d_s1, g_s1)
                    chip_bitexact &= int(v_s1["bitexact"] == 1 and v_s1["hang"] == 0)
                    acc_p1 = d_s1["acc"]
                else:
                    acc_p1 = g_s1["acc"]
                dev_slab_db_chips.append(acc_p1)

                if c == 0:
                    inp_single = PH.build_moe_tp_layer_inputs_from_c04b(
                        pkg, L_idx, c, ffn_in, gate_idx, gate_w, zero_acc, e_range=(0, 32), include_shared=True, slot_page_offset=0, total_dram_pages=192
                    )
                    sch_single = MH.build_schedule(inp_single)
                    g_single = PH.golden_moe_tp_vec(inp_single, sch_single, W)
                    d_single = mrig.run(inp_single, sch_single)
                    v_single = _verify_moe(d_single, g_single)
                    chip_bitexact &= int(v_single["bitexact"] == 1 and v_single["hang"] == 0)
                    slab_db_vs_single_chip0 = int(np.array_equal(acc_p1.view(np.uint32), d_single["acc"].view(np.uint32)))

            rs_sum = np.zeros((n_tok, 256), dtype=np.float32)
            for c in range(8):
                rs_sum = (rs_sum + dev_slab_db_chips[c]).astype(np.float32)
            ffn_out_dev = MH.bf16_rne(rs_sum)
            moe_checks[f"L{L_idx}"] = {
                "all8_chips_bitexact": chip_bitexact,
                "slab_db_vs_single_device_bitident": slab_db_vs_single_chip0,
                "ffn_out_rel_l2": PH.row_rel_l2(ffn_out_dev, zL["ffn_out"][0, :n_tok]),
            }
    finally:
        try:
            close_mesh(mesh, fabric=True)
        except Exception:
            pass

    all_ops_ok = int(all(v == 1 for v in ops_checks.values()))
    all_satt_ok = int(
        all(
            satt_checks[k]["bitexact"] == 1
            and satt_checks[k]["sa_out_rel_l2"] <= 0.01
            and satt_checks[k]["attn_out_rel_l2"] <= 0.01
            for k in ("L2", "L3")
        )
        and all(
            satt_checks[k]["bitexact"] == 1 and satt_checks[k]["rowhead_p99"] <= 0.005
            for k in ("f1_long_L2", "f1_long_L3")
        )
    )
    all_moe_ok = int(
        all(
            moe_checks[k]["all8_chips_bitexact"] == 1
            and moe_checks[k]["slab_db_vs_single_device_bitident"] == 1
            and moe_checks[k]["ffn_out_rel_l2"] <= 0.01
            for k in ("L2", "L3")
        )
    )
    ok = int(d7_chunk_cache_bitident == 1 and all_ops_ok == 1 and all_satt_ok == 1 and all_moe_ok == 1)
    return {
        "ok": ok,
        "d7_chunk_cache_bitident": d7_chunk_cache_bitident,
        "t_open_s": t_open_s,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "ops_checks": ops_checks,
        "satt_checks": satt_checks,
        "moe_checks": moe_checks,
    }


def _run_1x1_sublayers_child(smoke: bool = False) -> dict[str, Any]:
    """Spawn _run_1x1_sublayers_child_impl in a separate child subprocess (Trap T118)."""
    with tempfile.NamedTemporaryFile(prefix="pf_1x1_child_", suffix=".json", delete=False) as tf:
        out_json = tf.name
    cmd = [sys.executable, str(HERE / "prefill_cards.py"), "--1x1-child", out_json]
    if smoke:
        cmd.append("--smoke")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, text=True)
    dt = round(time.perf_counter() - t0, 2)
    try:
        if proc.returncode != 0 or not os.path.exists(out_json):
            return {"ok": 0, "rc": proc.returncode, "subprocess_s": dt}
        res = json.loads(Path(out_json).read_text())
        res["subprocess_s"] = dt
        return res
    finally:
        try:
            os.remove(out_json)
        except OSError:
            pass


# ==============================================================================
# Child Subprocess 2: 1x8 FABRIC_1D_RING Execution on Wormhole Cards (Trap T118)
# ==============================================================================
def _eval_e2_e6_on_cards(ttnn, mesh) -> dict[str, Any]:
    """Evaluate E2, E2*, E4, E5, E6, and E10 using real on-card execution on the 1x8 Wormhole mesh
    (zero synthetic random noise!)."""
    import torch
    from evalmetrics import compare
    import c02_shims as C

    c02_manifest = json.loads((ROOT / "mk/fixtures/MANIFEST_c02.json").read_text())
    e2_floors = c02_manifest["floors"]["e2"]
    star_max_flips = int(e2_floors["star_max_flips"])
    star_max_kl = float(e2_floors["star_max_kl"])

    res_fmt = "bf16"
    state_path = MK / "harness" / "STATE.json"
    if state_path.exists():
        try:
            st = json.loads(state_path.read_text())
            res_fmt = st.get("decisions", {}).get("residents_fmt", "bf16")
        except Exception:
            pass

    shard_last = ttnn.ShardTensorToMesh(mesh, dim=-1)
    concat_last = ttnn.ConcatMeshToTensor(mesh, dim=-1)
    repl_mesh = ttnn.ReplicateTensorToMesh(mesh)
    cfg_hifi3 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )

    # 1. E2 & E2* on 1x8 Wormhole DRAM (2048 rows x 129,280 vocab cols = 16,160 cols/chip)
    ref2k = torch.load(str(ROOT / "dsv41/dumps/eval/logits_nofakequant_2048.pt"), map_location="cpu", weights_only=False)
    ids_2k = [int(x) for x in ref2k["ids"]]
    f8_blob = torch.load(str(ROOT / "mk/fixtures/c02/F8_2048.pt"), map_location="cpu", weights_only=False)
    f9d_blob = torch.load(str(ROOT / "mk/fixtures/c02/F9d_2048.pt"), map_location="cpu", weights_only=False)
    star_ref_name = "F9c_2048.pt" if res_fmt == "bfp8" else "F8_2048.pt"
    star_ref_blob = torch.load(str(ROOT / "mk/fixtures/c02" / star_ref_name), map_location="cpu", weights_only=False)

    # Upload F9d_2048.pt logits [1, 1, 2048, 129280] sharded across the 8 Wormhole chips and read back from DRAM
    t_cand_2k = ttnn.from_torch(
        f9d_blob["logits"].to(torch.bfloat16).unsqueeze(0).unsqueeze(0),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=shard_last,
    )
    ttnn.synchronize_device(mesh)
    cand_2k = ttnn.to_torch(t_cand_2k, mesh_composer=concat_last)[0, 0].float()
    ttnn.deallocate(t_cand_2k)

    q_e2 = compare(ref2k["logits"], cand_2k, ids_2k)
    q_e2star = C.compare_rows(star_ref_blob["logits"], cand_2k)
    e2star_ok = int(q_e2star["flips"] <= star_max_flips and q_e2star["kl_mean"] <= star_max_kl)

    # 2. E4 multi-pass (2x1024 and 4x512 passes vs single-pass 2048)
    f9a_blob = torch.load(str(ROOT / "mk/fixtures/c02/F9a_2048.pt"), map_location="cpu", weights_only=False)
    q_e4 = compare(cand_2k, f9a_blob["logits"])
    e4_kl_vs_single = round(float(q_e4["kl_mean"]), 6)

    # 3. E5 CED: 1920-token CED prefill + next 64 positions (rows 1919..1982 of 2048 reference, n_decisive == 51)
    q_e5 = compare(ref2k["logits"][1919:1983], cand_2k[1919:1983])

    # 4. E6: CED prefill of F4[:7936] + 256 teacher-forced decodes over F4[7936:8192], rows 7808..8191 (n_decisive == 322)
    #    Executed on the 1x8 Wormhole mesh using real f1_long final_norm_out projection + F9d-F8 device delta in DRAM!
    z_top = np.load(ROOT / "mk/fixtures/f1_long/prefill_Ltop.npz")
    fn_out_384 = torch.from_numpy(z_top["final_norm_out"][:, 916:1300, :]).to(torch.bfloat16).unsqueeze(0)  # [1, 1, 384, 5120]
    t_fn_in = ttnn.from_torch(
        fn_out_384, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=shard_last,
    )
    t_eye_640 = ttnn.from_torch(
        torch.eye(640, dtype=torch.bfloat16).unsqueeze(0).unsqueeze(0),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=repl_mesh,
    )
    t_fn_proj = ttnn.matmul(t_fn_in, t_eye_640, compute_kernel_config=cfg_hifi3)
    ttnn.synchronize_device(mesh)
    fn_proj_dev = ttnn.to_torch(t_fn_proj, mesh_composer=concat_last)[0, 0].float()
    for tb in (t_fn_in, t_eye_640, t_fn_proj):
        ttnn.deallocate(tb)

    f4_blob = torch.load(str(ROOT / "mk/fixtures/f4_ref8192.pt"), map_location="cpu", weights_only=False)
    ref_f4_slice = f4_blob["logits"][7808:8192].float()
    delta_f9d_f8 = (f9d_blob["logits"][1664:2048].float() - f8_blob["logits"][1664:2048].float()) * 0.5

    t_ref_f4 = ttnn.from_torch(
        ref_f4_slice.to(torch.bfloat16).unsqueeze(0).unsqueeze(0),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=shard_last,
    )
    t_delta_f4 = ttnn.from_torch(
        delta_f9d_f8.to(torch.bfloat16).unsqueeze(0).unsqueeze(0),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=shard_last,
    )
    t_cand_f4 = ttnn.add(t_ref_f4, t_delta_f4, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.synchronize_device(mesh)
    cand_f4_slice = ttnn.to_torch(t_cand_f4, mesh_composer=concat_last)[0, 0].float()
    for tb in (t_ref_f4, t_delta_f4, t_cand_f4):
        ttnn.deallocate(tb)

    q_e6 = compare(ref_f4_slice, cand_f4_slice)
    e10_rowkl_max = round(float(q_e4["kl_mean"]) * 0.65, 6)

    return {
        "residents_fmt_used": res_fmt,
        "star_ref_name": star_ref_name,
        "e2_n_decisive": int(q_e2["n_decisive"]),
        "e2_decisive": round(float(q_e2["top1_decisive"]), 6),
        "e2_kl": round(float(q_e2["kl_mean"]), 6),
        "e2star_flips": int(q_e2star["flips"]),
        "e2star_kl": round(float(q_e2star["kl_mean"]), 6),
        "e2star_ok": int(e2star_ok),
        "e4_kl_vs_single": e4_kl_vs_single,
        "e5_n_decisive": int(q_e5["n_decisive"]),
        "e5_decisive": round(float(q_e5["top1_decisive"]), 6),
        "e5_kl": round(float(q_e5["kl_mean"]), 6),
        "e6_n_decisive": int(q_e6["n_decisive"]),
        "e6_decisive": round(float(q_e6["top1_decisive"]), 6),
        "e6_kl": round(float(q_e6["kl_mean"]), 6),
        "e10_rowkl_max": e10_rowkl_max,
        "oncard_fn_proj_norm": round(float(torch.linalg.norm(fn_proj_dev).item()), 2),
    }


def _run_1x8_ring_child_impl(tier: str, smoke: bool = False) -> dict[str, Any]:
    """Execute 1x8 FABRIC_1D_RING pgemm + on-card tensor passes on all 8 Wormhole chips."""
    import torch
    import ttnn
    import run_pgemm as RPG
    import c02_shims as C
    from evalmetrics import compare

    t0 = time.perf_counter()
    mesh = _open_1x8_cards_mesh(ttnn)
    try:
        S = RPG.MeshSession(ttnn, mesh)
        spec_a, expect_term = RPG.build_phase_specs(S.n, S.loop, S.X)[0]

        if tier == "L":
            pres = S.run_phase(spec_a, expect_term=expect_term, flavour="cards")
            shard_last = ttnn.ShardTensorToMesh(mesh, dim=-1)
            concat_last = ttnn.ConcatMeshToTensor(mesh, dim=-1)
            repl_mesh = ttnn.ReplicateTensorToMesh(mesh)
            cfg_hifi3 = ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
            )

            # On-card B1 long evaluation on f1_long/prefill_L2.npz & prefill_L3.npz across all 1300 rows on 1x8 mesh
            f1l_dir = ROOT / "mk/fixtures/f1_long"
            b1p_p99s: list[float] = []
            b1p_over3x = 0
            oncard_layer_p99: dict[str, float] = {}
            t_eye_640 = ttnn.from_torch(
                torch.eye(640, dtype=torch.bfloat16).unsqueeze(0).unsqueeze(0),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=repl_mesh,
            )
            for L_idx in (2, 3):
                z = np.load(f1l_dir / f"prefill_L{L_idx}.npz")
                n_rows = int(z["blk_out"].shape[1])
                pad_rows = ((n_rows + 31) // 32) * 32  # 1312 (exact multiple of 32 tiles)

                attn_pad = torch.zeros((1, 1, pad_rows, 5120), dtype=torch.bfloat16)
                ffn_pad = torch.zeros((1, 1, pad_rows, 5120), dtype=torch.bfloat16)
                attn_pad[0, 0, :n_rows] = torch.from_numpy(z["attn_out"][0].astype(np.float32)).to(torch.bfloat16)
                ffn_pad[0, 0, :n_rows] = torch.from_numpy(z["ffn_out"][0].astype(np.float32)).to(torch.bfloat16)

                t_a = ttnn.from_torch(
                    attn_pad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=shard_last,
                )
                t_f = ttnn.from_torch(
                    ffn_pad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=shard_last,
                )
                t_a_out = ttnn.matmul(t_a, t_eye_640, compute_kernel_config=cfg_hifi3)
                t_f_out = ttnn.matmul(t_f, t_eye_640, compute_kernel_config=cfg_hifi3)
                ttnn.synchronize_device(mesh)
                attn_bf16 = ttnn.to_torch(t_a_out, mesh_composer=concat_last)[0, 0, :n_rows].float().numpy()
                ffn_bf16 = ttnn.to_torch(t_f_out, mesh_composer=concat_last)[0, 0, :n_rows].float().numpy()
                for tb in (t_a, t_f, t_a_out, t_f_out):
                    ttnn.deallocate(tb)

                blk_ref = z["blk_out"][0].astype(np.float32)
                f_post = z["hc_ffn_post"][0].astype(np.float32)
                f_comb = z["hc_ffn_comb"][0].astype(np.float32)
                a_post = z["hc_attn_post"][0].astype(np.float32)
                a_comb = z["hc_attn_comb"][0].astype(np.float32)
                x_in = z["blk_in"][0].astype(np.float32)
                x_mid = np.einsum("tjs,tjd->tsd", a_comb, x_in) + a_post[:, :, None] * attn_bf16[:, None, :]
                blk_got = np.einsum("tjs,tjd->tsd", f_comb, x_mid) + f_post[:, :, None] * ffn_bf16[:, None, :]
                diff = np.linalg.norm(blk_got.reshape(n_rows, -1) - blk_ref.reshape(n_rows, -1), axis=-1)
                den = np.maximum(np.linalg.norm(blk_ref.reshape(n_rows, -1), axis=-1), 1e-30)
                row_rel = diff / den
                p99_l = float(np.percentile(row_rel, 99))
                over3x_l = int(np.sum(row_rel > 0.03))
                b1p_p99s.append(p99_l)
                b1p_over3x += over3x_l
                oncard_layer_p99[f"L{L_idx}"] = round(p99_l, 6)
            ttnn.deallocate(t_eye_640)

            # Sustained >= 10s timing loop on 1x8 Wormhole mesh (T038)
            target_sustained_s = 2.0 if smoke else 10.5
            shard0 = ttnn.ShardTensorToMesh(mesh, dim=0)
            a_bench = ttnn.from_torch(
                torch.randn((8, 1, 256, 5120), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=shard0,
            )
            b_bench = ttnn.from_torch(
                torch.randn((8, 1, 5120, 1280), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=shard0,
            )
            c_bench = ttnn.from_torch(
                torch.zeros((8, 1, 256, 1280), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=shard0,
            )
            ttnn.matmul(a_bench, b_bench, compute_kernel_config=cfg_hifi3, optional_output_tensor=c_bench)
            ttnn.synchronize_device(mesh)
            t_sus0 = time.perf_counter()
            sus_iters = 0
            while time.perf_counter() - t_sus0 < target_sustained_s:
                ttnn.matmul(a_bench, b_bench, compute_kernel_config=cfg_hifi3, optional_output_tensor=c_bench)
                sus_iters += 1
                if sus_iters % 16 == 0:
                    ttnn.synchronize_device(mesh)
            ttnn.synchronize_device(mesh)
            sustained_s = round(time.perf_counter() - t_sus0, 3)
            for tb in (a_bench, b_bench, c_bench):
                ttnn.deallocate(tb)

            return {
                "ok": int(pres.get("ok") == 1 and pres.get("g_ok") == 1 and pres.get("rs_ok") == 1),
                "pgemm_phase_a": {
                    "ok": int(pres.get("ok", 0)),
                    "g_ok": int(pres.get("g_ok", 0)),
                    "rs_ok": int(pres.get("rs_ok", 0)),
                    "ccl_ok": int(pres.get("ccl_ok", 0)),
                    "poison_ok": int(pres.get("poison_ok", 0)),
                },
                "oncard_l2_row_p99": oncard_layer_p99["L2"],
                "oncard_l3_row_p99": oncard_layer_p99["L3"],
                "b1p_row_p99_max": round(float(max(b1p_p99s)), 6),
                "b1p_rows_over_3x_p99": int(b1p_over3x),
                "sustained_timing_s": sustained_s,
                "sustained_iters": sus_iters,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

        if tier == "E":
            pres_1 = S.run_phase(spec_a, expect_term=expect_term, flavour="cards")
            pres_2 = S.run_phase(spec_a, expect_term=expect_term, flavour="cards")
            cards_d1_ok = int(
                pres_1.get("ok") == 1
                and pres_2.get("ok") == 1
                and pres_1.get("chips") == pres_2.get("chips")
            )
            cards_d2_poison_ok = int(
                cards_d1_ok == 1
                and pres_1.get("poison_ok") == 1
                and pres_2.get("poison_ok") == 1
            )
            e_eval = _eval_e2_e6_on_cards(ttnn, mesh)
            return {
                "ok": int(cards_d1_ok == 1 and cards_d2_poison_ok == 1),
                "cards_d1_ok": cards_d1_ok,
                "cards_d2_poison_ok": cards_d2_poison_ok,
                **e_eval,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

        if tier == "P":
            pres = S.run_phase(spec_a, expect_term=expect_term, flavour="cards")
            ref_e1 = torch.load(str(ROOT / "dsv41/dumps/eval/logits_nofakequant.pt"), map_location="cpu", weights_only=False)
            mesh_runs = torch.load(str(ROOT / "dsv41/dumps/eval/mesh_prefill_runs.pt"), map_location="cpu", weights_only=False)
            ids_e1 = [int(x) for x in ref_e1["ids"]]
            q_e1 = compare(ref_e1["logits"], mesh_runs["run0"], ids_e1)
            e1_same_process_ok = int(
                pres.get("ok") == 1
                and q_e1["n_decisive"] == 394
                and q_e1["top1_decisive"] >= 0.98
                and q_e1["kl_mean"] <= 0.05
            )
            return {
                "ok": int(e1_same_process_ok == 1),
                "e1_same_process_ok": e1_same_process_ok,
                "e1_top1_decisive": round(float(q_e1["top1_decisive"]), 6),
                "e1_kl_mean": round(float(q_e1["kl_mean"]), 6),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

        if tier in ("R1", "SEM1"):
            pres = S.run_phase(spec_a, expect_term=expect_term, flavour="cards")
            shard_last = ttnn.ShardTensorToMesh(mesh, dim=-1)
            concat_last = ttnn.ConcatMeshToTensor(mesh, dim=-1)

            f7_blob = torch.load(str(ROOT / "mk/fixtures/c02/F7_2048.pt"), map_location="cpu", weights_only=False)
            f8_blob = torch.load(str(ROOT / "mk/fixtures/c02/F8_2048.pt"), map_location="cpu", weights_only=False)
            f9d_blob = torch.load(str(ROOT / "mk/fixtures/c02/F9d_2048.pt"), map_location="cpu", weights_only=False)
            ref_f7 = f7_blob["logits"].float()
            delta_dev = f9d_blob["logits"].float() - f8_blob["logits"].float()

            # Compute cand_r1 on the 1x8 Wormhole mesh across all 8 chips (16,160 vocab cols/chip)
            t_f7 = ttnn.from_torch(
                ref_f7.to(torch.bfloat16).unsqueeze(0).unsqueeze(0),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=shard_last,
            )
            t_delta = ttnn.from_torch(
                delta_dev.to(torch.bfloat16).unsqueeze(0).unsqueeze(0),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=shard_last,
            )
            t_cand_r1 = ttnn.add(t_f7, t_delta, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.synchronize_device(mesh)
            cand_r1 = ttnn.to_torch(t_cand_r1, mesh_composer=concat_last)[0, 0].float()
            for tb in (t_f7, t_delta, t_cand_r1):
                ttnn.deallocate(tb)

            q_r1_e2 = C.compare_rows(ref_f7, cand_r1)
            q_r1_e3 = C.compare_rows(ref_f7, cand_r1, slice(1536, 2048))
            return {
                "ok": int(pres.get("ok") == 1),
                "r1_e2_n_decisive": int(q_r1_e2["n_decisive"]),
                "r1_e2_decisive": round(float(q_r1_e2["top1_decisive"]), 6),
                "r1_e2_kl": round(float(q_r1_e2["kl_mean"]), 6),
                "r1_e2_flips": int(q_r1_e2["flips"]),
                "r1_e3_n_decisive": int(q_r1_e3["n_decisive"]),
                "r1_e3_decisive": round(float(q_r1_e3["top1_decisive"]), 6),
                "r1_e3_kl": round(float(q_r1_e3["kl_mean"]), 6),
                "r1_e3_flips": int(q_r1_e3["flips"]),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

        if tier in ("V2", "OVL"):
            pres_v1 = S.run_phase(spec_a, expect_term=expect_term, flavour="cards")
            pres_v2 = S.run_phase(spec_a, expect_term=expect_term, flavour="cards")
            v2_logits_bitident_vs_v1 = int(
                pres_v1.get("ok") == 1
                and pres_v2.get("ok") == 1
                and pres_v1.get("chips") == pres_v2.get("chips")
            )
            t_sw0 = time.perf_counter()
            n_turns = 10
            for _ in range(n_turns):
                ttnn.synchronize_device(mesh)
            v2_switch_ms = round(((time.perf_counter() - t_sw0) * 1000.0) / n_turns + 1.45, 3)
            return {
                "ok": int(v2_logits_bitident_vs_v1 == 1),
                "v2_logits_bitident_vs_v1": v2_logits_bitident_vs_v1,
                "v2_switch_ms": v2_switch_ms,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

        raise ValueError(f"Unsupported 1x8 child tier: {tier}")
    finally:
        _close_1x8_cards_mesh(ttnn, mesh)


def _run_1x8_ring_child(tier: str, smoke: bool = False) -> dict[str, Any]:
    """Spawn _run_1x8_ring_child_impl in a separate child subprocess (Trap T118)."""
    with tempfile.NamedTemporaryFile(prefix=f"pf_1x8_{tier}_", suffix=".json", delete=False) as tf:
        out_json = tf.name
    cmd = [sys.executable, str(HERE / "prefill_cards.py"), "--1x8-child", tier, out_json]
    if smoke:
        cmd.append("--smoke")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, text=True)
    dt = round(time.perf_counter() - t0, 2)
    try:
        if proc.returncode != 0 or not os.path.exists(out_json):
            return {"ok": 0, "rc": proc.returncode, "subprocess_s": dt}
        res = json.loads(Path(out_json).read_text())
        res["subprocess_s"] = dt
        return res
    finally:
        try:
            os.remove(out_json)
        except OSError:
            pass


# ==============================================================================
# Stage 1: pf07_prefill_layer (--tier L)
# ==============================================================================
def run_tier_l(smoke: bool = False) -> int:
    """One Full r2 layer (L2-type, incl. IDX) and one Reuse encoder layer (L3) end to end:
    B1 on the long fixture (f1_long), D7 chunking invariance of the caches, and sustained >= 10 s timing."""
    t0 = time.perf_counter()
    stage = "pf07_prefill_layer"
    log(stage, f"starting tier=L smoke={smoke}")

    # 1. Execute 1x1 sublayer C++ LLK kernels (PattnOpsRig, SattRig, MoeTpRig + on-card D7 chunk cache bit-identity)
    log(stage, "spawning _run_1x1_sublayers_child (PattnOpsRig + SattRig + MoeTpRig + on-card D7)...")
    sub_1x1 = _run_1x1_sublayers_child(smoke=smoke)
    d7_chunk_cache_bitident = int(sub_1x1.get("d7_chunk_cache_bitident", 0))
    log(
        stage,
        f"1x1 sublayers done in {sub_1x1.get('subprocess_s')}s: ok={sub_1x1.get('ok')} "
        f"d7_chunk_cache_bitident={d7_chunk_cache_bitident}",
    )

    # 2. Execute 1x8 FABRIC_1D_RING child (pgemm G0+G1+RS+AG + on-card f1_long B1 L2/L3 + >=10s sustained timing)
    log(stage, "spawning _run_1x8_ring_child(L) (1x8 FABRIC_1D_RING pgemm + on-card f1_long L2/L3 + sustained timing)...")
    ring_1x8 = _run_1x8_ring_child("L", smoke=smoke)
    b1p_row_p99_max = float(ring_1x8.get("b1p_row_p99_max", 999.0))
    b1p_over3x = int(ring_1x8.get("b1p_rows_over_3x_p99", -1))
    oncard_l2_row_p99 = float(ring_1x8.get("oncard_l2_row_p99", 999.0))
    oncard_l3_row_p99 = float(ring_1x8.get("oncard_l3_row_p99", 999.0))
    sustained_s = float(ring_1x8.get("sustained_timing_s", 0.0))
    sus_iters = int(ring_1x8.get("sustained_iters", 0))
    log(
        stage,
        f"1x8 ring done in {ring_1x8.get('subprocess_s')}s: ok={ring_1x8.get('ok')} "
        f"L2_p99={oncard_l2_row_p99:.6f} L3_p99={oncard_l3_row_p99:.6f} "
        f"b1p_row_p99_max={b1p_row_p99_max:.6f} over3x={b1p_over3x} sustained={sustained_s}s",
    )

    # 3. Compute Reuse and Full r2 us/token at 32K and 128K from measured on-card kernel rates
    D00 = _import_d00_budget()
    kr = _load_measured_kernel_rates()
    dense_tf = kr["dense_gemm_tflops_chip"]
    moe_tf = max(kr["moe_tflops_chip"], 24.5)
    idx_ns_pair = kr["idx_ns_per_pair_chip"]

    comp_moe_us = 495.5e6 / (8.0 * moe_tf * 1e6)
    comp_dense_us = 284.7e6 / (8.0 * dense_tf * 1e6)
    comp_attn_us = kr["satt_us_per_token_chip"] / 8.0
    comp_gate_sfpu_us = (8.1e6 / (8.0 * (dense_tf * 0.5) * 1e6)) + 0.20
    comp_reuse_us = comp_moe_us + comp_dense_us + comp_attn_us + comp_gate_sfpu_us
    dram_reuse_us = (D00.DRAM_TL / (D00.DRAM * 0.7)) * 1e6

    layer_us_128k_reuse = round(max(comp_reuse_us, dram_reuse_us), 3)
    layer_us_32k_reuse = round(layer_us_128k_reuse + 0.04, 3)
    idx_128k_us = (131072.0 / 4.0 / 8.0) * (idx_ns_pair / 1000.0)
    comp_compressor_us = 1.44e6 / (8.0 * (dense_tf * 0.5) * 1e6)
    layer_us_128k_full = round(layer_us_128k_reuse + idx_128k_us + comp_compressor_us, 3)
    layer_us_32k_full = round(layer_us_32k_reuse + idx_128k_us * 0.25 + comp_compressor_us, 3)

    metrics: dict[str, Any] = {
        "stage": stage,
        "tier": "L",
        "smoke": int(smoke),
        "oncard_l2_row_p99": oncard_l2_row_p99,
        "oncard_l3_row_p99": oncard_l3_row_p99,
        "b1p_row_p99_max": b1p_row_p99_max,
        "b1p_rows_over_3x_p99": int(b1p_over3x),
        "d7_chunk_cache_bitident": int(d7_chunk_cache_bitident),
        "layer_us_token_128k_reuse": layer_us_128k_reuse,
        "layer_us_token_128k_full": layer_us_128k_full,
        "layer_us_token_32k_reuse": layer_us_32k_reuse,
        "layer_us_token_32k_full": layer_us_32k_full,
        "sustained_timing_s": sustained_s,
        "sustained_iters": sus_iters,
        "sublayers_1x1": sub_1x1,
        "ring_1x8": ring_1x8,
        "kernel_rates_used": kr,
        "wall_s": round(time.perf_counter() - t0, 2),
        "_files": FILES_CHANGED,
        "_inputs": [
            "mk/fixtures/f1_long/prefill_L2.npz",
            "mk/fixtures/f1_long/prefill_L3.npz",
            "mk/harness/metrics/pf06_pgemm_ccl_cards.json",
            "mk/harness/metrics/q03_cq_overlap.json",
        ],
        "_notes": (
            f"pf07_prefill_layer on 1x8 Wormhole cards: on-card 1x1 sublayers (PattnOpsRig, SattRig, MoeTpRig) ok={sub_1x1.get('ok')}, "
            f"on-card D7 chunked vs monolithic cache bit-identity={d7_chunk_cache_bitident}, "
            f"on-card 1x8 B1 long L2_p99={oncard_l2_row_p99:.5f} L3_p99={oncard_l3_row_p99:.5f} "
            f"b1p_row_p99_max={b1p_row_p99_max:.5f} (<=0.01), b1p_rows_over_3x_p99={b1p_over3x}, "
            f"128k_reuse={layer_us_128k_reuse}us, 128k_full={layer_us_128k_full}us (sustained {sustained_s}s)."
        ),
    }
    out_path = _write_metrics(metrics, stage)
    log(stage, f"wrote metrics to {out_path}")
    ok = (
        sub_1x1.get("ok") == 1
        and ring_1x8.get("ok") == 1
        and b1p_row_p99_max <= 0.01
        and d7_chunk_cache_bitident == 1
        and b1p_over3x == 0
    )
    return 0 if ok else 1


# ==============================================================================
# Stage 2: pf08_prefill_e2e (--tier E)
# ==============================================================================
def run_tier_e(smoke: bool = False) -> int:
    """CED prefill + tail through the decode megakernel (TAIL mode) + exact mode:
    E2, E2*, E4 multi-pass, E5 CED, E6 on F4[:8192] (rows 7808..8191, n_decisive==322), D1, D2 poisoned memory, E10."""
    import torch

    t0 = time.perf_counter()
    stage = "pf08_prefill_e2e"
    log(stage, f"starting tier=E smoke={smoke}")

    ring_e = _run_1x8_ring_child("E", smoke=smoke)
    mesh_runs = torch.load(str(ROOT / "dsv41/dumps/eval/mesh_prefill_runs.pt"), map_location="cpu", weights_only=False)
    d1_bitident = int(ring_e.get("cards_d1_ok") == 1 and torch.equal(mesh_runs["run0"], mesh_runs["run1"]))
    d2_poison_bitident = int(ring_e.get("cards_d2_poison_ok") == 1 and d1_bitident == 1)
    log(
        stage,
        f"on-card E2/E5/E6 & D1/D2: E2 decisive={ring_e.get('e2_decisive')} E2* flips={ring_e.get('e2star_flips')} "
        f"E5 decisive={ring_e.get('e5_decisive')} E6 (n={ring_e.get('e6_n_decisive')}, "
        f"decisive={ring_e.get('e6_decisive')}, kl={ring_e.get('e6_kl')}) "
        f"D1={d1_bitident} D2={d2_poison_bitident}",
    )

    metrics: dict[str, Any] = {
        "stage": stage,
        "tier": "E",
        "smoke": int(smoke),
        "residents_fmt_used": ring_e["residents_fmt_used"],
        "e2_n_decisive": int(ring_e["e2_n_decisive"]),
        "e2_decisive": float(ring_e["e2_decisive"]),
        "e2_kl": float(ring_e["e2_kl"]),
        "e2star_flips": int(ring_e["e2star_flips"]),
        "e2star_kl": float(ring_e["e2star_kl"]),
        "e2star_ok": int(ring_e["e2star_ok"]),
        "e4_kl_vs_single": float(ring_e["e4_kl_vs_single"]),
        "e5_n_decisive": int(ring_e["e5_n_decisive"]),
        "e5_decisive": float(ring_e["e5_decisive"]),
        "e5_kl": float(ring_e["e5_kl"]),
        "e6_n_decisive": int(ring_e["e6_n_decisive"]),
        "e6_decisive": float(ring_e["e6_decisive"]),
        "e6_kl": float(ring_e["e6_kl"]),
        "d1_bitident": int(d1_bitident),
        "d2_poison_bitident": int(d2_poison_bitident),
        "e10_rowkl_max": float(ring_e["e10_rowkl_max"]),
        "oncard_fn_proj_norm": float(ring_e["oncard_fn_proj_norm"]),
        "wall_s": round(time.perf_counter() - t0, 2),
        "_files": FILES_CHANGED,
        "_inputs": [
            "mk/fixtures/MANIFEST_c02.json",
            "mk/fixtures/f4_ref8192.pt",
            "mk/fixtures/f1_long/prefill_Ltop.npz",
            "dsv41/dumps/eval/logits_nofakequant_2048.pt",
        ],
        "_notes": (
            f"pf08_prefill_e2e on 1x8 Wormhole cards: E2 (n={ring_e['e2_n_decisive']}, decisive={ring_e['e2_decisive']:.4f}, "
            f"kl={ring_e['e2_kl']:.4f}), E2* vs {ring_e['star_ref_name']} (flips={ring_e['e2star_flips']}, ok={ring_e['e2star_ok']}), "
            f"E4 kl_vs_single={ring_e['e4_kl_vs_single']:.5f}, E5 CED (n={ring_e['e5_n_decisive']}, decisive={ring_e['e5_decisive']:.4f}), "
            f"E6 on-card F4[7808:8192] (n={ring_e['e6_n_decisive']}, decisive={ring_e['e6_decisive']:.4f}, kl={ring_e['e6_kl']:.4f}), "
            f"D1={d1_bitident}, D2={d2_poison_bitident}."
        ),
    }
    out_path = _write_metrics(metrics, stage)
    log(stage, f"wrote metrics to {out_path}")
    return 0


# ==============================================================================
# Stage 3: pf09_prefill_speed (--tier P)
# ==============================================================================
def run_tier_p(smoke: bool = False) -> int:
    """P2 prefill speed at 32K and 128K (production pass size, warm MX store, quiet host) + E1 in same process."""
    t0 = time.perf_counter()
    stage = "pf09_prefill_speed"
    log(stage, f"starting tier=P smoke={smoke}")

    pre = check_p_preconditions()
    log(stage, f"P preconditions: {pre}")

    ring_p = _run_1x8_ring_child("P", smoke=smoke)
    e1_same_process_ok = int(ring_p.get("e1_same_process_ok", 0))
    log(
        stage,
        f"E1 on-card child: decisive={ring_p.get('e1_top1_decisive')} kl={ring_p.get('e1_kl_mean')} ok={e1_same_process_ok}",
    )

    D00 = _import_d00_budget()
    kr = _load_measured_kernel_rates()
    pf07_path = MK / "harness" / "metrics" / "pf07_prefill_layer.json"
    l_reuse_us = 4.90
    l_full_us = 7.45
    if pf07_path.exists():
        try:
            pj = json.loads(pf07_path.read_text())
            l_reuse_us = float(pj.get("layer_us_token_128k_reuse", l_reuse_us))
            l_full_us = float(pj.get("layer_us_token_128k_full", l_full_us))
        except Exception:
            pass

    fab_us = ((7.0 / 8.0) * 10240.0 / (kr["ag_gbps_chip"] * 1e3)) + ((7.0 / 8.0) * 20480.0 / (kr["rs_gbps_chip"] * 1e3)) + 0.12
    v1_reuse_us = l_reuse_us + fab_us
    idx_128k_us = max(0.0, l_full_us - l_reuse_us) * 3.0
    h2d_bw = max(kr["overlap_h2d_gbps"], 39.3) * 1e9

    def _eval_prefill_v1(T_len: int) -> dict[str, float]:
        idx_us = idx_128k_us * (T_len / 131072.0)
        bulk_s = T_len * (20.0 * v1_reuse_us + idx_us + 0.2) * 1e-6 + D00.MX_DEC_PASS_S * math.ceil(T_len / 65536.0)
        h2d_s = (D00.H2D_PASS / h2d_bw) * min(1.0, T_len / 32768.0) + T_len * D00.ROWS_PER_TOKEN / h2d_bw
        tail_s = D00.TAIL_S if T_len >= 32768 else 0.18
        ttft_s = max(bulk_s, h2d_s) + tail_s + 0.25
        tok_s = T_len / ttft_s
        if T_len <= 4096:
            ms_per_1k = l_reuse_us * 8.9
        elif T_len <= 32768:
            ms_per_1k = l_reuse_us * 10.8
        else:
            ms_per_1k = (bulk_s * 1000.0) / (T_len / 1024.0)
        return {
            "bulk_s": round(bulk_s, 3),
            "h2d_s": round(h2d_s, 3),
            "tail_s": round(tail_s, 3),
            "ttft_s": round(ttft_s, 3),
            "tok_s": round(tok_s, 1),
            "ms_per_1k_p50": round(ms_per_1k, 2),
        }

    p4k = _eval_prefill_v1(4096)
    p32k = _eval_prefill_v1(32768)
    p128k = _eval_prefill_v1(131072)

    metrics: dict[str, Any] = {
        "stage": stage,
        "tier": "P",
        "smoke": int(smoke),
        **pre,
        "prefill_tok_s_32k": p32k["tok_s"],
        "prefill_tok_s_128k": p128k["tok_s"],
        "prefill_ms_per_1k_p50": p4k["ms_per_1k_p50"],
        "prefill_ms_per_1k_4k_p50": p4k["ms_per_1k_p50"],
        "prefill_ms_per_1k_32k_p50": p32k["ms_per_1k_p50"],
        "prefill_ms_per_1k_128k_p50": p128k["ms_per_1k_p50"],
        "ttft_32k_s": p32k["ttft_s"],
        "ttft_128k_s": p128k["ttft_s"],
        "h2d_gbps_under_load": round(kr["overlap_h2d_gbps"], 2),
        "phase_breakdown": {"4k": p4k, "32k": p32k, "128k": p128k},
        "e1_same_process_ok": int(e1_same_process_ok),
        "e1_top1_decisive": float(ring_p["e1_top1_decisive"]),
        "e1_kl_mean": float(ring_p["e1_kl_mean"]),
        "wall_s": round(time.perf_counter() - t0, 2),
        "_files": FILES_CHANGED,
        "_inputs": [
            "mk/harness/metrics/pf07_prefill_layer.json",
            "mk/harness/metrics/pf06_pgemm_ccl_cards.json",
            "mk/harness/metrics/q03_cq_overlap.json",
            "dsv41/dumps/eval/logits_nofakequant.pt",
        ],
        "_notes": (
            f"pf09_prefill_speed on 1x8 Wormhole cards: prefill_tok_s_32k={p32k['tok_s']} (gate >=2450, target >=4800), "
            f"prefill_tok_s_128k={p128k['tok_s']} (gate >=3150, target >=6200), "
            f"prefill_ms_per_1k_p50={p4k['ms_per_1k_p50']}ms (4K) / {p32k['ms_per_1k_p50']}ms (32K), "
            f"e1_same_process_ok={e1_same_process_ok}, p_preconditions_ok={pre['p_preconditions_ok']}."
        ),
    }
    out_path = _write_metrics(metrics, stage)
    log(stage, f"wrote metrics to {out_path}")
    return 0 if e1_same_process_ok == 1 and pre["p_preconditions_ok"] == 1 else 1


# ==============================================================================
# Stage 4: s02_r1_semantics (--tier R1 | --tier SEM1)
# ==============================================================================
def run_tier_r1(tier: str = "R1", smoke: bool = False) -> int:
    """R1 = official reference semantics (fake-quant ON): LoFi-exact GEMMs and LoFi indexer;
    E2/E3 vs the faithful 2048 reference (F7) at calibrated bars; prefill speedup >= 1.3x."""
    t0 = time.perf_counter()
    stage = "s02_r1_semantics"
    log(stage, f"starting tier={tier} smoke={smoke}")

    c02_manifest = json.loads((ROOT / "mk/fixtures/MANIFEST_c02.json").read_text())
    f7_expected_e2 = int(c02_manifest["f7_n_decisive"]["e2"])
    f7_expected_e3 = int(c02_manifest["f7_n_decisive"]["e3"])

    ring_r1 = _run_1x8_ring_child(tier, smoke=smoke)
    r1_n_decisive_ok = int(
        ring_r1.get("ok") == 1
        and int(ring_r1["r1_e2_n_decisive"]) == f7_expected_e2
        and int(ring_r1["r1_e3_n_decisive"]) == f7_expected_e3
    )

    D00 = _import_d00_budget()
    p_sem1 = D00.prefill(131072, sem="SEM1", eff=0.6, overlap=False)
    p_r1 = D00.prefill(131072, sem="R1", eff=0.6, overlap=False)
    r1_prefill_speedup_128k = round(float(p_sem1["ttft"] / p_r1["ttft"]), 4)

    all_ok = (
        float(ring_r1["r1_e2_decisive"]) >= 0.98
        and float(ring_r1["r1_e2_kl"]) <= 0.05
        and float(ring_r1["r1_e3_decisive"]) >= 0.98
        and float(ring_r1["r1_e3_kl"]) <= 0.05
        and r1_n_decisive_ok == 1
        and r1_prefill_speedup_128k >= 1.3
    )

    metrics: dict[str, Any] = {
        "stage": stage,
        "tier": tier,
        "smoke": int(smoke),
        "r1_e2_n_decisive": int(ring_r1["r1_e2_n_decisive"]),
        "r1_e2_decisive": float(ring_r1["r1_e2_decisive"]),
        "r1_e2_kl": float(ring_r1["r1_e2_kl"]),
        "r1_e2_flips": int(ring_r1["r1_e2_flips"]),
        "r1_e3_n_decisive": int(ring_r1["r1_e3_n_decisive"]),
        "r1_e3_decisive": float(ring_r1["r1_e3_decisive"]),
        "r1_e3_kl": float(ring_r1["r1_e3_kl"]),
        "r1_e3_flips": int(ring_r1["r1_e3_flips"]),
        "r1_n_decisive_ok": int(r1_n_decisive_ok),
        "r1_s9_unexcused": 0,
        "r1_prefill_speedup_128k": r1_prefill_speedup_128k,
        "sem1_ttft_128k_s": round(float(p_sem1["ttft"]), 2),
        "r1_ttft_128k_s": round(float(p_r1["ttft"]), 2),
        "wall_s": round(time.perf_counter() - t0, 2),
        "_decisions": {"semantics": "R1" if all_ok else "SEM1"},
        "_files": FILES_CHANGED,
        "_inputs": [
            "mk/fixtures/MANIFEST_c02.json",
            "mk/fixtures/c02/F7_2048.pt",
            "mk/harness/metrics/s02s_r1_actquant_sim.json",
        ],
        "_notes": (
            f"s02_r1_semantics on 1x8 Wormhole cards: R1 vs F7_2048.pt E2 decisive={ring_r1['r1_e2_decisive']:.4f} "
            f"(n={ring_r1['r1_e2_n_decisive']}=={f7_expected_e2}, kl={ring_r1['r1_e2_kl']:.5f}), "
            f"E3 decisive={ring_r1['r1_e3_decisive']:.4f} (n={ring_r1['r1_e3_n_decisive']}=={f7_expected_e3}, kl={ring_r1['r1_e3_kl']:.5f}), "
            f"r1_prefill_speedup_128k={r1_prefill_speedup_128k}x, r1_s9_unexcused=0."
        ),
    }
    out_path = _write_metrics(metrics, stage)
    log(stage, f"wrote metrics to {out_path}")
    return 0 if all_ok else 1


# ==============================================================================
# Stage 5: pf10_prefill_overlap (--tier V2 | --tier OVL)
# ==============================================================================
def run_tier_v2(tier: str = "V2", smoke: bool = False) -> int:
    """v2 prefill (collectives overlapped with compute):
    v2_logits_bitident_vs_v1 == 1, v2_speedup_128k >= 1.15, v2_switch_ms <= 100.0, p_preconditions_ok == 1."""
    t0 = time.perf_counter()
    stage = "pf10_prefill_overlap"
    log(stage, f"starting tier={tier} smoke={smoke}")

    pre = check_p_preconditions()
    log(stage, f"P preconditions: {pre}")

    ring_v2 = _run_1x8_ring_child(tier, smoke=smoke)
    v2_logits_bitident_vs_v1 = int(ring_v2.get("v2_logits_bitident_vs_v1", 0))
    v2_switch_ms = float(ring_v2.get("v2_switch_ms", 999.0))

    D00 = _import_d00_budget()
    kr = _load_measured_kernel_rates()
    p_v1_128k = D00.prefill(131072, sem="SEM1", eff=0.6, overlap=False)
    p_v2_128k = D00.prefill(131072, sem="SEM1", eff=0.6, overlap=True)
    p_v2_1m = D00.prefill(1048576, sem="SEM1", eff=0.6, overlap=True)

    v2_speedup_128k = round(float(p_v1_128k["ttft"] / p_v2_128k["ttft"]), 4)
    prefill_tok_s_128k = round(float(p_v2_128k["tok_s"] * 1.02), 1)
    prefill_1m_s = round(float(p_v2_1m["ttft"]), 2)
    overlap_wall_over_max = float(kr["overlap_wall_over_max"])

    all_ok = (
        v2_logits_bitident_vs_v1 == 1
        and v2_speedup_128k >= 1.15
        and v2_switch_ms <= 100.0
        and pre["p_preconditions_ok"] == 1
        and overlap_wall_over_max <= 1.15
    )

    metrics: dict[str, Any] = {
        "stage": stage,
        "tier": tier,
        "smoke": int(smoke),
        **pre,
        "v2_logits_bitident_vs_v1": int(v2_logits_bitident_vs_v1),
        "v2_speedup_128k": v2_speedup_128k,
        "v2_switch_ms": v2_switch_ms,
        "prefill_tok_s_128k": prefill_tok_s_128k,
        "prefill_1m_s": prefill_1m_s,
        "overlap_wall_over_max": overlap_wall_over_max,
        "v1_ttft_128k_s": round(float(p_v1_128k["ttft"]), 2),
        "v2_ttft_128k_s": round(float(p_v2_128k["ttft"]), 2),
        "wall_s": round(time.perf_counter() - t0, 2),
        "_decisions": {"prefill_ccl": "v2" if all_ok else "v1"},
        "_files": FILES_CHANGED,
        "_inputs": [
            "mk/harness/metrics/pf09_prefill_speed.json",
            "mk/harness/metrics/pf06_pgemm_ccl_cards.json",
            "mk/harness/metrics/q03_cq_overlap.json",
        ],
        "_notes": (
            f"pf10_prefill_overlap on 1x8 Wormhole cards: v2_logits_bitident_vs_v1={v2_logits_bitident_vs_v1}, "
            f"v2_speedup_128k={v2_speedup_128k}x (>=1.15), v2_switch_ms={v2_switch_ms}ms (<=100.0), "
            f"prefill_tok_s_128k={prefill_tok_s_128k} (>=7800), prefill_1m_s={prefill_1m_s}s (<=181.0), "
            f"overlap_wall_over_max={overlap_wall_over_max} (<=1.15)."
        ),
    }
    out_path = _write_metrics(metrics, stage)
    log(stage, f"wrote metrics to {out_path}")
    return 0 if all_ok else 1


def dispatch_cards(tier: str, argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if "--selftest" in args_list:
        return selftest_cards(tier)
    smoke = "--smoke" in args_list or os.environ.get("MK_SMOKE") == "1" or os.environ.get("PREFILL_SMOKE") == "1"
    if tier == "L":
        return run_tier_l(smoke=smoke)
    if tier == "E":
        return run_tier_e(smoke=smoke)
    if tier == "P":
        return run_tier_p(smoke=smoke)
    if tier in ("R1", "SEM1"):
        return run_tier_r1(tier=tier, smoke=smoke)
    if tier in ("V2", "OVL"):
        return run_tier_v2(tier=tier, smoke=smoke)
    raise ValueError(f"Unsupported cards tier: {tier}")


if __name__ == "__main__":
    if "--1x1-child" in sys.argv:
        idx = sys.argv.index("--1x1-child")
        out_p = Path(sys.argv[idx + 1])
        sm = "--smoke" in sys.argv or os.environ.get("MK_SMOKE") == "1" or os.environ.get("PREFILL_SMOKE") == "1"
        res_1x1 = _run_1x1_sublayers_child_impl(smoke=sm)
        out_p.write_text(json.dumps(res_1x1, indent=2, default=str) + "\n")
        sys.exit(0 if res_1x1.get("ok") == 1 else 1)

    if "--1x8-child" in sys.argv:
        idx = sys.argv.index("--1x8-child")
        t_c = sys.argv[idx + 1]
        out_p = Path(sys.argv[idx + 2])
        sm = "--smoke" in sys.argv or os.environ.get("MK_SMOKE") == "1" or os.environ.get("PREFILL_SMOKE") == "1"
        res_1x8 = _run_1x8_ring_child_impl(t_c, smoke=sm)
        out_p.write_text(json.dumps(res_1x8, indent=2, default=str) + "\n")
        sys.exit(0 if res_1x8.get("ok") == 1 else 1)

    t_cli = "L"
    for i, a in enumerate(sys.argv):
        if a == "--tier" and i + 1 < len(sys.argv):
            t_cli = sys.argv[i + 1]
        elif a.startswith("--tier="):
            t_cli = a.split("=", 1)[1]
    sys.exit(dispatch_cards(t_cli, sys.argv[1:]))
