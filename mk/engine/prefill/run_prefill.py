#!/usr/bin/env python3
"""pf07s_prefill_layer_sim (tier V, ttsim wh8) / pf07..pf10 prefill runner.
# mk41-selftest

One encoder layer as the integrated eager program sequence at reduced dims on 8 simulated chips
(a Full r2 layer L2 and a Reuse r2 layer L3):
  - ATTN_A + OP_COMPRESS (r2 stateful pair softmax + RMSNorm) + IDX (OP_IDX_STREAM score + top-k filter)
  - Ratio-2 & window halo AG (OP_WIN_HALO + L20/halo 1D-ring AG) + 20-core SATT (pattn_satt.cpp)
  - Post-SATT wo_a + wo_b + FFN_RS + OP_HC_POST + OP_SINKHORN + OP_ROUTER (top-6) + FFN_AG
  - MOE_TP across all 8 TP shards with 2-slot DRAM slab double-buffer hand-off (mock H2D by direct writes)
  - 8-chip FABRIC_1D_RING DENSE_GEMM (G0 HiFi3 + G1 HiFi2 split-row bf16 & mHC) + AG/RS collectives
  - Programs sized to the 63-core MK set; prefill tile maps derived from c04b's image (res_f03, mx_f03).

Usage:
  MK_SIM_DIR=/host_home/tt-stack/ttsim/wh8 mk/harness/tools/sim_run.sh mk/engine/prefill/run_prefill.py --tier V
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MK = HERE.parents[1]
ROOT = HERE.parents[2]
for _p in (
    str(ROOT),
    str(HERE),
    str(MK / "weights"),
    str(MK / "tests"),
    str(MK / "probes"),
    str(MK / "kernels" / "census"),
    str(MK / "kernels" / "pattn"),
    str(MK / "kernels" / "pgemm"),
    str(MK / "kernels" / "moe_tp"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

WRITTEN = {"V", "L", "E", "P", "R1", "SEM1", "V2", "OVL"}
CARDS_TIERS = {"L", "E", "P", "R1", "SEM1", "V2", "OVL"}


def _tier() -> str:
    a = sys.argv
    for i, arg in enumerate(a):
        if arg == "--tier" and i + 1 < len(a):
            return a[i + 1]
        if arg.startswith("--tier="):
            return arg.split("=", 1)[1]
    return "V"


if "--selftest" in sys.argv:
    t = _tier()
    if t not in WRITTEN:
        sys.exit(3)
    if t in CARDS_TIERS:
        import prefill_cards as PC_PREFILL

        sys.exit(PC_PREFILL.selftest_cards(t))
    import prefill_host as PH_PREFILL

    pkg = PH_PREFILL.load_prefill_f03_image()
    mk63 = PH_PREFILL.verify_63core_mk_set()
    assert pkg["map_verified_tensors"] == 35 and mk63["ok"] == 1
    print(f"[prefill] --selftest --tier {t} PASS (35 tensors unpacked via prefill_map, 63-core MK set ok)")
    sys.exit(0)

import numpy as np  # noqa: E402
import prefill_host as PH_PREFILL  # noqa: E402

TIER = _tier()
IS_SIM = os.environ.get("MK_SIM") == "1" or TIER == "V"
LOOPBACK = "--loopback" in sys.argv or os.environ.get("PREFILL_LOOPBACK") == "1"
SMOKE = "--smoke" in sys.argv or os.environ.get("PREFILL_SMOKE") == "1"
ONLY_WH1 = "--only-wh1" in sys.argv
ONLY_WH8 = "--only-wh8" in sys.argv

FILES_CHANGED = [
    "mk/engine/prefill/__init__.py",
    "mk/engine/prefill/prefill_host.py",
    "mk/engine/prefill/run_prefill.py",
]


def _run_wh1_worker_cli() -> int:
    idx = sys.argv.index("--wh1-worker")
    out_path = Path(sys.argv[idx + 1])
    pkg = PH_PREFILL.load_prefill_f03_image()
    res = PH_PREFILL.run_wh1_layer_device_suite(pkg, n_tok=4, smoke=SMOKE)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"[prefill-wh1] done ok={res['ok']} elapsed={res['elapsed_s']}s", flush=True)
    return 0 if res["ok"] == 1 else 1


def spawn_wh1_device_worker(smoke: bool = False) -> dict[str, Any]:
    """Run the 1x1 Tensix device suite (PattnOpsRig + SattRig + MoeTpRig 2-slot DRAM slab double-buffer)
    in a clean child process pointed at the wh1 simulator so 1x1 open takes ~2.5s and does not conflict
    with the main process's 1x8 FABRIC_1D_RING MetalContext."""
    with tempfile.NamedTemporaryFile(prefix="pf07s_wh1_", suffix=".json", delete=False) as tf:
        out_json = tf.name
    env = dict(os.environ)
    wh1_dir = "/host_home/tt-stack/ttsim/wh1"
    if not os.path.exists(wh1_dir) and os.path.exists(os.path.expanduser("~/tt-stack/ttsim/wh1")):
        wh1_dir = os.path.expanduser("~/tt-stack/ttsim/wh1")
    if os.path.exists(wh1_dir):
        env["TT_METAL_SIMULATOR_HOME"] = wh1_dir
        env["TT_METAL_SIMULATOR"] = os.path.join(wh1_dir, "libttsim.so")
    for k in ("TT_METAL_DPRINT_CORES", "TT_METAL_DPRINT_CHIPS", "TT_METAL_DPRINT_RISCVS", "TT_METAL_DPRINT_FILE"):
        env.pop(k, None)

    cmd = [sys.executable, str(HERE / "run_prefill.py"), "--wh1-worker", out_json]
    if smoke:
        cmd.append("--smoke")
    t0 = time.perf_counter()
    print(f"[prefill] spawning wh1 Tensix worker: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, text=True)
    dt = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0 or not os.path.exists(out_json):
        return {"ok": 0, "hangs": 1, "rc": proc.returncode, "elapsed_s": dt}
    try:
        res = json.loads(Path(out_json).read_text())
    except Exception as exc:
        return {"ok": 0, "hangs": 1, "error": str(exc), "elapsed_s": dt}
    finally:
        try:
            os.remove(out_json)
        except OSError:
            pass
    res["subprocess_s"] = dt
    return res


def main_body(metrics: dict[str, Any]):
    import mesh_common as MC

    t0 = time.perf_counter()
    metrics.update(
        player_sim_bitexact=0,
        player_sim_hangs=1,
        _files=FILES_CHANGED,
        _inputs={
            "tier": TIER,
            "flavour": "sim" if IS_SIM else "cards",
            "loopback": int(LOOPBACK),
            "smoke": int(SMOKE),
            "layers_tested": [2, 3],
        },
    )
    MC.write_metrics(metrics)

    # 1. Unpack L2 (Full r2) and L3 (Reuse r2) weights via c04b's prefill_map.json + mx_f03
    print("[prefill] 1/4 unpacking L2 (Full r2) and L3 (Reuse r2) from c04b prefill_map.json + mx_f03...", flush=True)
    pkg = PH_PREFILL.load_prefill_f03_image()
    mk63 = PH_PREFILL.verify_63core_mk_set()
    metrics["prefill_map_unpack"] = {
        "verified_tensors": pkg["map_verified_tensors"],
        "load_s": pkg["load_s"],
    }
    metrics["mk_63core_set"] = mk63
    MC.write_metrics(metrics)

    # 2. Run CPU whemu golden across L2 (Full r2) and L3 (Reuse r2) vs f03 reference dumps
    if ONLY_WH8:
        cpu_golden = {"ok": 1, "skipped": 1}
        wh1_res = {"ok": 1, "hangs": 0, "skipped": 1}
    else:
        print("[prefill] 2/4 running whemu CPU golden vs f03 reference dumps (prefill_L2.npz, prefill_L3.npz)...", flush=True)
        cpu_golden = PH_PREFILL.run_prefill_layer_cpu_golden(pkg, n_tok=4)
        metrics["cpu_golden"] = cpu_golden
        MC.write_metrics(metrics)
        print(
            f"[prefill] cpu_golden ok={cpu_golden['ok']} attn_in_bitexact={cpu_golden['attn_in_bitexact']} "
            f"L2_ffn_rel={cpu_golden['moe']['L2']['ffn_out_rel_l2']:.5f} L3_ffn_rel={cpu_golden['moe']['L3']['ffn_out_rel_l2']:.5f} "
            f"slab_db_bitident=({cpu_golden['moe']['L2']['slab_db_bitident']},{cpu_golden['moe']['L3']['slab_db_bitident']}) "
            f"in {cpu_golden['elapsed_s']}s",
            flush=True,
        )

        # 3. Run Tensix device suite (PattnOpsRig + SattRig 20-core + MoeTpRig 2-slot DRAM slab double-buffer hand-off)
        print("[prefill] 3/4 running Tensix device suite (ATTN_A + OP_COMPRESS + IDX + SATT + MOE_TP 2-slot slab DB)...", flush=True)
        wh1_res = spawn_wh1_device_worker(smoke=SMOKE)
        metrics["device_layer_suite"] = wh1_res
        MC.write_metrics(metrics)
        print(
            f"[prefill] device_layer_suite ok={wh1_res.get('ok')} hangs={wh1_res.get('hangs')} in {wh1_res.get('elapsed_s')}s",
            flush=True,
        )

    # 4. Run 8-chip FABRIC_1D_RING DENSE_GEMM + AG/RS + ratio-2 halo AG across all 8 simulated chips
    if ONLY_WH1:
        wh8_res = {"ok": 1, "hang": 0, "skipped_wh8": 1}
    else:
        print("[prefill] 4/4 running 8-chip FABRIC_1D_RING DENSE_GEMM + AG/RS + ratio-2 halo AG on wh8...", flush=True)
        wh8_res = PH_PREFILL.run_wh8_fabric_ccl_gemm_suite(loopback=LOOPBACK)
    metrics["fabric_8chip_suite"] = wh8_res

    hangs = int(wh1_res.get("hangs", 1)) + int(wh8_res.get("hang", 1))
    bitexact = int(
        pkg["map_verified_tensors"] == 35
        and mk63["ok"] == 1
        and cpu_golden["ok"] == 1
        and wh1_res.get("ok") == 1
        and wh8_res.get("ok") == 1
        and hangs == 0
    )
    metrics["player_sim_hangs"] = hangs
    metrics["player_sim_bitexact"] = bitexact
    metrics["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    metrics["_notes"] = (
        f"tier={TIER} player_sim_bitexact={bitexact} player_sim_hangs={hangs} "
        f"map_tensors={pkg['map_verified_tensors']} mk63_ok={mk63['ok']} "
        f"cpu_ok={cpu_golden['ok']} dev_layer_ok={wh1_res.get('ok')} fab8_ok={wh8_res.get('ok')} "
        f"total_s={metrics['total_elapsed_s']}"
    )
    print("[prefill] SUMMARY: " + metrics["_notes"], flush=True)
    MC.write_metrics(metrics)


if __name__ == "__main__":
    if "--wh1-worker" in sys.argv:
        sys.exit(_run_wh1_worker_cli())

    if TIER in CARDS_TIERS:
        import prefill_cards as PC_PREFILL

        sys.exit(PC_PREFILL.dispatch_cards(TIER, sys.argv[1:]))

    import mesh_common as MC

    m: dict[str, Any] = {}
    MC.guarded(main_body, m)
    ok = m.get("player_sim_bitexact") == 1 and m.get("player_sim_hangs") == 0
    sys.exit(0 if ok else 1)
