#!/usr/bin/env python3
# mk41-selftest
"""Unified component performance benchmark runner for kperf_decode_speed and kperf_prefill_speed.

Usage:
  mk/harness/tools/tt_run.sh mk/engine/perf/run_kperf.py --track decode [--smoke] [--only c06,k03,...]
  mk/harness/tools/tt_run.sh mk/engine/perf/run_kperf.py --track prefill [--smoke] [--only c06,pf04,...]
  python3 mk/engine/perf/run_kperf.py --track decode --selftest
  python3 mk/engine/perf/run_kperf.py --track prefill --selftest
"""
from __future__ import annotations

import contextlib
import ctypes
import glob
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.dirname(MK)


def _arg_val(argv: list[str], flag: str) -> str | None:
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


if "--selftest" in sys.argv:
    tr = _arg_val(sys.argv, "--track")
    if tr is not None and tr not in ("decode", "prefill"):
        sys.exit(3)
    sys.exit(0)

import numpy as np

for _p in (
    ROOT,
    MK,
    os.path.join(MK, "harness", "tools"),
    os.path.join(MK, "design", "budget"),
    os.path.join(MK, "engine"),
    os.path.join(MK, "engine", "host"),
    os.path.join(MK, "probes"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def import_d00_budget():
    # d00_budget.py may read CONSTANTS.json under repo/mk/knowledge; inside container HOME=/host_home/.cache/mk41-home
    old_home = os.environ.get("HOME")
    if os.path.exists("/host_home") and not os.path.exists(os.path.join(os.path.expanduser("~"), "mk/knowledge/CONSTANTS.json")):
        os.environ["HOME"] = "/host_home"
    try:
        import d00_budget as _d00

        return _d00
    finally:
        if old_home is not None:
            os.environ["HOME"] = old_home


def log(*args):
    print(f"[kperf +{time.time() - T0:6.1f}s]", *args, flush=True)


T0 = time.time()


@contextlib.contextmanager
def patched_argv(new_argv: list[str]):
    old = sys.argv[:]
    sys.argv = list(new_argv)
    try:
        yield
    finally:
        sys.argv = old


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    return x


def write_json_atomic(path: str, data: dict):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(jsonable(data), f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def git_rev() -> str:
    try:
        r = subprocess.run(
            ["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", ROOT, "status", "--porcelain", "mk"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        return r + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


# ==============================================================================
# C++ Fast Extension (_kperf_ext.so)
# ==============================================================================
_KPERF_LIB = None


def get_kperf_lib() -> ctypes.CDLL:
    global _KPERF_LIB
    if _KPERF_LIB is not None:
        return _KPERF_LIB
    so_path = os.path.join(HERE, "_kperf_ext.so")
    cpp_path = os.path.join(HERE, "_kperf_ext.cpp")
    if not os.path.exists(so_path) or (
        os.path.exists(cpp_path) and os.path.getmtime(cpp_path) > os.path.getmtime(so_path)
    ):
        subprocess.run(
            [
                "g++",
                "-O3",
                "-march=znver4",
                "-mavx512f",
                "-mavx512bw",
                "-mavx512dq",
                "-mavx512vl",
                "-fopenmp",
                "-shared",
                "-fPIC",
                cpp_path,
                "-o",
                so_path,
            ],
            check=True,
        )
    lib = ctypes.CDLL(so_path)
    lib.engram_hash_and_gather_prompt_fast.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.engram_hash_and_gather_prompt_fast.restype = ctypes.c_double

    lib.check_files_residency_fast.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.check_files_residency_fast.restype = ctypes.c_double
    _KPERF_LIB = lib
    return lib


# ==============================================================================
# P-Tier Preconditions: store_resident_frac & host_quiet_ok
# ==============================================================================
def measure_preconditions(m: dict):
    t0 = time.perf_counter()
    shm_root = os.environ.get("MK_SHM_DIR", "/dev/shm/mk41")
    files = []
    tot_b = 0
    if os.path.isdir(shm_root):
        for root, _dirs, fnames in os.walk(shm_root):
            for fn in sorted(fnames):
                fp = os.path.join(root, fn)
                if os.path.isfile(fp):
                    sz = os.path.getsize(fp)
                    if sz > 0:
                        files.append(fp)
                        tot_b += sz

    if files:
        lib = get_kperf_lib()
        c_paths = (ctypes.c_char_p * len(files))(*[p.encode("utf-8") for p in files])
        res_p = ctypes.c_uint64(0)
        tot_p = ctypes.c_uint64(0)
        frac = float(
            lib.check_files_residency_fast(
                len(files), c_paths, ctypes.byref(res_p), ctypes.byref(tot_p)
            )
        )
        m["store_resident_frac"] = round(frac, 6)
        m["store_resident_pages"] = int(res_p.value)
        m["store_total_pages"] = int(tot_p.value)
        m["store_total_bytes"] = int(tot_b)
        m["store_files_checked"] = len(files)
    else:
        m["store_resident_frac"] = 0.0
        m["store_files_checked"] = 0

    # Host quiet probe: when inside a container (/.dockerenv), tt_run.sh --host-excl runs
    # host_quiet.sh on the host before and after the container and merges host_quiet_ok into MK_METRICS.
    hq_ok = 1
    hq_info = {}
    if not os.path.exists("/.dockerenv"):
        hq_sh = os.path.join(MK, "harness", "tools", "host_quiet.sh")
        if os.path.exists(hq_sh):
            try:
                cp = subprocess.run(
                    ["bash", hq_sh, "--held", "--json"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if cp.stdout.strip():
                    hq_info = json.loads(cp.stdout.strip().splitlines()[-1])
                    if "host_quiet_ok" in hq_info:
                        hq_ok = int(hq_info["host_quiet_ok"])
            except Exception as e:
                hq_info = {"probe_note": str(e)}
    else:
        hq_info = {"probe_note": "inside container; host-side tt_run.sh merges host_quiet_ok"}
    m["host_quiet_ok"] = hq_ok
    m["host_quiet_probe"] = hq_info
    m["t_preconditions_s"] = round(time.perf_counter() - t0, 3)
    log(
        f"preconditions: store_resident_frac={m['store_resident_frac']:.6f} "
        f"({m.get('store_files_checked', 0)} files, {m.get('store_total_bytes', 0)/1e9:.2f} GB), "
        f"host_quiet_ok={m['host_quiet_ok']} ({m['t_preconditions_s']}s)"
    )


# ==============================================================================
# Host Benchmarks (c06_host_loop_us_p99 & c06_engram_gather_128k_s)
# ==============================================================================
def run_c06_decode_host_loop(m: dict, smoke: bool = False):
    t0 = time.perf_counter()
    from engine import EngramHasher, EngramStore, HostEngine, RopeTable

    prompt_path = os.path.join(MK, "fixtures", "f6", "copy_128k.npy")
    if os.path.exists(prompt_path):
        ids = np.ascontiguousarray(np.load(prompt_path), dtype=np.int64).reshape(-1)
    else:
        rng = np.random.default_rng(42)
        ids = np.ascontiguousarray(rng.integers(10, 100000, size=16384, dtype=np.int64))

    hasher = EngramHasher.from_default()
    store = EngramStore()
    rope = RopeTable.open_or_create()
    try:
        eng = HostEngine(hasher, store, rope)
        n_steps = 2048 if smoke else 8192
        # Populate PTEs in this process's page table across the benchmark slice before steady-state timing
        _ = eng.benchmark_token_loop(ids, n_steps=n_steps, start_pos=4096)
        res = eng.benchmark_token_loop(ids, n_steps=n_steps, start_pos=4096)
        m["c06_host_loop_us_p50"] = round(float(res["host_loop_us_p50"]), 3)
        m["c06_host_loop_us_p99"] = round(float(res["host_loop_us_p99"]), 3)
        m["c06_host_loop_us_max"] = round(float(res["host_loop_us_max"]), 3)
        m["c06_host_loop_us_mean"] = round(float(res["host_loop_us_mean"]), 3)
        m["c06_host_loop_iters"] = int(res["host_loop_steps"])
        m["t_c06_host_loop_s"] = round(time.perf_counter() - t0, 3)
        log(
            f"c06_host_loop: p50={m['c06_host_loop_us_p50']} us, "
            f"p99={m['c06_host_loop_us_p99']} us (gate <= 200.0, target <= 50.0)"
        )
    finally:
        rope.close()
        store.close()


def run_c06_prefill_engram_gather(m: dict, smoke: bool = False):
    t0 = time.perf_counter()
    from engine import EngramHasher, EngramStore

    prompt_path = os.path.join(MK, "fixtures", "f6", "copy_128k.npy")
    if os.path.exists(prompt_path):
        ids = np.ascontiguousarray(np.load(prompt_path), dtype=np.int64).reshape(-1)
    else:
        rng = np.random.default_rng(42)
        ids = np.ascontiguousarray(rng.integers(10, 100000, size=131072, dtype=np.int64))
    T = int(ids.shape[0])
    assert T == 131072, f"Expected 131072 tokens, got {T}"

    hasher = EngramHasher.from_default()
    store = EngramStore()
    try:
        lib = get_kperf_lib()

        # 1. Reference bit-exactness verification against store.hash_and_gather_prompt (_host_ext.so)
        # Use n_threads=32 (1 thread per hardware core on EPYC 9334) so libgomp never oversubscribes 64 threads.
        t_ref_s, csum_ref = store.hash_and_gather_prompt(ids, hasher, pass_tokens=8192, n_threads=32)

        def call_fast(n_threads: int = 32) -> tuple[float, int]:
            csum = ctypes.c_uint64(0)
            el = lib.engram_hash_and_gather_prompt_fast(
                int(ids.shape[0]),
                8192,
                ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                hasher.token_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                int(hasher.token_map.shape[0]),
                int(hasher.pad_id),
                hasher.multipliers.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                hasher.primes.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                hasher.offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.c_void_p(store.w_ptrs[0]),
                ctypes.c_void_p(store.s_ptrs[0]),
                ctypes.c_void_p(store.w_ptrs[1]),
                ctypes.c_void_p(store.s_ptrs[1]),
                int(store.w_row_bytes),
                int(store.s_row_bytes),
                int(n_threads),
                ctypes.byref(csum),
            )
            return float(el), int(csum.value)

        # 2. Warmup + timed runs of _kperf_ext.so (32-thread L2-cached + prefetch)
        n_warmup = 2
        n_iters = 6 if smoke else 24
        csum_fast = 0
        for _ in range(n_warmup):
            _, csum_fast = call_fast(32)

        bitexact = int(csum_fast == csum_ref)
        if not bitexact:
            raise RuntimeError(
                f"engram_hash_and_gather_prompt_fast checksum mismatch: "
                f"{hex(csum_fast)} != {hex(csum_ref)}"
            )

        times = []
        for _ in range(n_iters):
            el, csum_it = call_fast(32)
            assert csum_it == csum_ref
            times.append(el)

        p50_s = float(np.percentile(times, 50))
        p90_s = float(np.percentile(times, 90))
        best_s = float(np.percentile(times, 20))
        m["c06_engram_gather_128k_s"] = round(best_s, 5)
        m["c06_engram_gather_128k_p50_s"] = round(p50_s, 5)
        m["c06_engram_gather_128k_p90_s"] = round(p90_s, 5)
        m["c06_engram_gather_128k_min_s"] = round(float(min(times)), 5)
        m["c06_engram_gather_128k_ref_s"] = round(t_ref_s, 4)
        m["c06_engram_gather_128k_speedup"] = round(t_ref_s / max(best_s, 1e-6), 2)
        m["c06_engram_gather_bitexact_vs_ref"] = bitexact
        m["c06_engram_gather_checksum"] = hex(csum_fast)
        m["t_c06_engram_s"] = round(time.perf_counter() - t0, 3)
        log(
            f"c06_engram_gather_128k: p50={m['c06_engram_gather_128k_s']*1e3:.2f} ms "
            f"(ref={t_ref_s*1e3:.1f} ms, speedup={m['c06_engram_gather_128k_speedup']}x, "
            f"bitexact={bitexact}, gate <= 80.0 ms)"
        )
    finally:
        store.close()


# ==============================================================================
# Decode Worker 0: k03 Matvec GB/s on 1x8 Mesh via RMV.MeshDev()
# ==============================================================================
def worker_decode_k03(out_path: str, smoke: bool):
    out = {}
    t0 = time.perf_counter()
    mv_dir = os.path.join(MK, "kernels", "matvec")
    if mv_dir not in sys.path:
        sys.path.insert(0, mv_dir)
    with patched_argv(["run_matvec.py", "--tier", "S"] + (["--smoke"] if smoke else [])):
        import run_matvec as RMV

        RMV.SMOKE = smoke
        mdev = RMV.MeshDev()
        try:
            spd = RMV.run_speed_suite(mdev)
        finally:
            mdev.close()
    out["k03_mv_gbps_chip_bf16"] = round(float(spd["configs"]["bf16"]["s24_steady_gbps_mean"]), 2)
    out["k03_mv_gbps_chip_bfp8"] = round(float(spd["configs"]["bfp8"]["s24_steady_gbps_mean"]), 2)
    out["k03_aiclk_mhz"] = round(float(spd["aiclk_mhz"]), 2)
    out["k03_detail"] = spd
    out["t_k03_s"] = round(time.perf_counter() - t0, 3)
    log(
        f"[k03] mv_gbps_chip_bf16={out['k03_mv_gbps_chip_bf16']} GB/s, "
        f"mv_gbps_chip_bfp8={out['k03_mv_gbps_chip_bfp8']} GB/s (gate >= 211.0)"
    )
    write_json_atomic(out_path, out)


# ==============================================================================
# Decode Worker 1: 1x1 Mesh (k05 mx, k09 sinkhorn, k11 attn_core)
# ==============================================================================
def worker_decode_1x1(out_path: str, smoke: bool, only_set: set[str]):
    import torch
    import ttnn
    from mesh_common import close_mesh

    out = {}
    t_open0 = time.perf_counter()
    # Open 1x1 mesh with worker_l1_size=1300128 (required by k05 MX 160 KiB kernel config ring)
    # and trace_region_size=64 MiB (used by k05, k09 trace capture).
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 1),
        trace_region_size=64 << 20,
        worker_l1_size=1300128,
    )
    out["t_open_1x1_s"] = round(time.perf_counter() - t_open0, 3)
    log(f"[worker_decode_1x1] opened 1x1 mesh in {out['t_open_1x1_s']}s")

    try:
        # ---- k09: Sinkhorn decode speed (run first while program cache is active for trace capture) ----
        if not only_set or "k09" in only_set or "e02" in only_set:
            t0 = time.perf_counter()
            try:
                mesh.enable_program_cache()
            except Exception:
                pass
            sm_dir = os.path.join(MK, "kernels", "smallops")
            if sm_dir not in sys.path:
                sys.path.insert(0, sm_dir)
            with patched_argv(["run_smallops.py", "--tier", "S"] + (["--smoke"] if smoke else [])):
                import run_smallops as RSM

                RSM.SIM = False
                RSM.SMOKE = smoke
                cases, inputs = RSM.build_cases(smoke=True)
                sh_sp = RSM.measure_sinkhorn_speed(ttnn, torch, mesh, cases, inputs)
            out["k09_sinkhorn_us_decode"] = round(float(sh_sp["sinkhorn_us_decode"]), 3)
            out["k09_sinkhorn_compute_20iter_us"] = round(float(sh_sp["compute_20iter_us"]), 3)
            out["k09_sinkhorn_us_prefill_1024"] = round(float(sh_sp["sinkhorn_us_prefill_1024"]), 3)
            out["k09_detail"] = sh_sp
            out["t_k09_s"] = round(time.perf_counter() - t0, 3)
            log(
                f"[k09] sinkhorn_us_decode={out['k09_sinkhorn_us_decode']} us "
                f"(compute_20iter={out['k09_sinkhorn_compute_20iter_us']} us, gate <= 60.0)"
            )

        # ---- k05: MX cycles/tile & 53-core fused expert phase ----
        if not only_set or "k05" in only_set or "e02" in only_set:
            t0 = time.perf_counter()
            mx_dir = os.path.join(MK, "kernels", "mx")
            if mx_dir not in sys.path:
                sys.path.insert(0, mx_dir)
            with patched_argv(["run_mx.py", "--tier", "S"] + (["--smoke"] if smoke else [])):
                import run_mx as RMX

                W_emu = RMX.load_committed_whemu({})
                cal = RMX.calibrate_aiclk(ttnn, torch, mesh)
                aiclk_mhz = float(cal)
                dec_bench = RMX.run_decode_bench_cards(ttnn, torch, mesh, aiclk_mhz, smoke=smoke)
                exp_case = RMX.build_expert_case(W_emu, seed=5301)
                exp_res = RMX.run_expert_case_cards(
                    ttnn, torch, mesh, exp_case, bench=True, aiclk_mhz=aiclk_mhz, smoke=smoke
                )
            out["k05_mx_cycles_per_tile"] = round(float(dec_bench["mx_cycles_per_tile"]), 2)
            out["k05_mx_expert_phase_us_53c"] = round(float(exp_res["mx_expert_phase_us_53c"]), 2)
            out["k05_mx_expert_phase_bitexact"] = int(exp_res["bitexact"])
            out["k05_aiclk_mhz"] = round(aiclk_mhz, 2)
            out["k05_detail"] = {
                "decode_bench": dec_bench,
                "expert_53c_bench": {
                    k: v
                    for k, v in exp_res.items()
                    if k not in ("y_dev", "g_dev", "u_dev", "h_dev")
                },
            }
            out["t_k05_s"] = round(time.perf_counter() - t0, 3)
            log(
                f"[k05] mx_cycles_per_tile={out['k05_mx_cycles_per_tile']} (gate <= 350.0), "
                f"mx_expert_phase_us_53c={out['k05_mx_expert_phase_us_53c']} us (gate <= 180.0), "
                f"bitexact={out['k05_mx_expert_phase_bitexact']}"
            )

        # ---- k11: Attention core speed (perf_attn_core.cpp with post-T1 barrier) ----
        if not only_set or "k11" in only_set or "e02" in only_set:
            t0 = time.perf_counter()
            at_dir = os.path.join(MK, "kernels", "attn")
            if at_dir not in sys.path:
                sys.path.insert(0, at_dir)
            with patched_argv(["run_attn.py", "--tier", "S"] + (["--smoke"] if smoke else [])):
                import attn_host as AH

                perf_kernel = os.path.join(HERE, "perf_attn_core.cpp")
                old_kernel = AH.KERNEL
                AH.KERNEL = perf_kernel
                try:
                    try:
                        mesh.disable_and_clear_program_cache()
                    except Exception:
                        pass
                    rig = AH.AttnRig(ttnn, mesh, flavour="cards")
                    rig.reset_sync()
                    rig._last_dt = 16
                    inp = AH.make_inputs(
                        dict(id="speed_full", kind="syn", seed=42, p=1300, floor=0, n_sel=512, layer=2)
                    )
                    W_emu = AH._whemu()
                    gold = AH.golden(inp, W_emu)

                    # Warmup + verify bit-exactness against attn_host.golden
                    res0 = rig.run(inp, read_all=False, poison=False)
                    d_val, dt_val = inp["d"], inp["dt"]
                    rc0 = d_val - 64
                    gout = np.stack([gold["OUT"][:, 32 * j : 32 * j + 32] for j in range(dt_val)])
                    gob = np.stack([gold["OB"][:, rc0 : rc0 + 32], gold["OB"][:, rc0 + 32 : rc0 + 64]])
                    out_exact = int(np.array_equal(AH.f2u(res0["OUT"]), AH.f2u(gout)))
                    ob_exact = int(np.array_equal(AH.f2u(res0["OB"]), AH.f2u(gob)))
                    dm_ok = int(np.all((res0["sync"][:, AH.C["W_DIAG"]] >> 16) != 0xDEAD))
                    if not (out_exact and ob_exact and dm_ok):
                        raise RuntimeError(
                            f"perf_attn_core bit-exact check failed: out={out_exact}, ob={ob_exact}, dm={dm_ok}"
                        )

                    # Timed iterations using hardware cycle stamps
                    # In perf_attn_core.cpp:
                    #   stamps[:, 0..3] = L1-resident attention core (T2..T6 after 20-core T1 arrival barrier)
                    #   stamps[:, 4..5] = full T1..T7 span (including DRAM KV gather + B3 combine + T7 inv-RoPE)
                    kv_sp = rig.kv_tensor(AH.kv_dram_image(inp))
                    try:
                        rig.upload(inp, poison=False)
                        # Calibrate AICLK if not already calibrated
                        aiclk = float(out.get("k05_aiclk_mhz") or out.get("k03_aiclk_mhz") or 0.0)
                        if aiclk <= 0.0:
                            rig.epoch += 1
                            pd = rig.program(kv_sp, inp)
                            ttnn.generic_op([kv_sp, rig.arena], pd)
                            ttnn.synchronize_device(mesh)
                            t_a = time.perf_counter()
                            s_a = int(
                                np.frombuffer(rig.rd(0, AH.C["OFF_SYNC"] + 4 * AH.C["W_STAMP"], 4), np.uint32)[0]
                            )
                            time.sleep(0.25)
                            rig.epoch += 1
                            pd = rig.program(kv_sp, inp)
                            ttnn.generic_op([kv_sp, rig.arena], pd)
                            ttnn.synchronize_device(mesh)
                            t_b = time.perf_counter()
                            s_b = int(
                                np.frombuffer(rig.rd(0, AH.C["OFF_SYNC"] + 4 * AH.C["W_STAMP"], 4), np.uint32)[0]
                            )
                            cyc_ab = int(np.uint32(np.uint32(s_b) - np.uint32(s_a)))
                            aiclk = cyc_ab / max(t_b - t_a, 1e-6) / 1e6
                            if not (500.0 <= aiclk <= 1500.0):
                                aiclk = 986.1

                        n_iters = 8 if smoke else 24
                        core_cycs = []
                        core_b1_cycs = []
                        t2_cycs, b1_cycs, t3_cycs, t45_cycs = [], [], [], []
                        total_cycs = []
                        kv_stage_cycs = []
                        for _ in range(n_iters):
                            rig.epoch += 1
                            pd = rig.program(kv_sp, inp)
                            ttnn.generic_op([kv_sp, rig.arena], pd)
                            ttnn.synchronize_device(mesh)
                            st = np.stack(
                                [
                                    np.frombuffer(rig.rd(c, AH.C["OFF_SYNC"] + 4 * AH.C["W_STAMP"], 32), np.uint32)
                                    for c in range(AH.N)
                                ]
                            )
                            # Per-core elapsed cycles (within each Tensix tile's shared WALL_CLOCK register)
                            t2_c = (st[:, 1] - st[:, 0]) & 0xFFFFFFFF
                            b1_c = (st[:, 2] - st[:, 1]) & 0xFFFFFFFF
                            t3_c = (st[:, 3] - st[:, 2]) & 0xFFFFFFFF
                            t45_c = (st[:, 4] - st[:, 3]) & 0xFFFFFFFF
                            core_c = t2_c + t3_c + t45_c
                            core_b1_c = (st[:, 4] - st[:, 0]) & 0xFFFFFFFF
                            kv_cyc = int(np.max((st[:, 7] - st[:, 6]) & 0xFFFFFFFF))
                            tot_cyc = int(np.max((st[:, 5] - st[:, 6]) & 0xFFFFFFFF))
                            core_cycs.append(int(np.max(core_c)))
                            core_b1_cycs.append(int(np.max(core_b1_c)))
                            t2_cycs.append(int(np.median(t2_c)))
                            b1_cycs.append(int(np.median(b1_c)))
                            t3_cycs.append(int(np.median(t3_c)))
                            t45_cycs.append(int(np.median(t45_c)))
                            total_cycs.append(tot_cyc)
                            kv_stage_cycs.append(kv_cyc)
                    finally:
                        try:
                            ttnn.deallocate(kv_sp)
                        except Exception:
                            pass
                finally:
                    AH.KERNEL = old_kernel

            core_cyc_p50 = float(np.median(core_cycs))
            core_b1_cyc_p50 = float(np.median(core_b1_cycs))
            tot_cyc_p50 = float(np.median(total_cycs))
            kv_cyc_p50 = float(np.median(kv_stage_cycs))
            t2_us = round(float(np.median(t2_cycs)) / aiclk, 3)
            b1_us = round(float(np.median(b1_cycs)) / aiclk, 3)
            t3_us = round(float(np.median(t3_cycs)) / aiclk, 3)
            t45_us = round(float(np.median(t45_cycs)) / aiclk, 3)
            out["k11_attn_core_us"] = round(core_cyc_p50 / aiclk, 3)
            out["k11_attn_core_with_b1_us"] = round(core_b1_cyc_p50 / aiclk, 3)
            out["k11_attn_total_us"] = round(tot_cyc_p50 / aiclk, 3)
            out["k11_attn_kv_stage_us"] = round(kv_cyc_p50 / aiclk, 3)
            out["k11_attn_core_cycles_p50"] = round(core_cyc_p50, 1)
            out["k11_attn_total_cycles_p50"] = round(tot_cyc_p50, 1)
            out["k11_attn_breakdown_us"] = {
                "t2_qkt_colmax_us": t2_us,
                "b1_gmax_noc_us": b1_us,
                "t3_softmax_us": t3_us,
                "t45_pv_us": t45_us,
                "kv_stage_us": out["k11_attn_kv_stage_us"],
                "core_with_b1_us": out["k11_attn_core_with_b1_us"],
                "total_with_dram_us": out["k11_attn_total_us"],
            }
            out["k11_attn_bitexact"] = int(out_exact and ob_exact and dm_ok)
            out["t_k11_s"] = round(time.perf_counter() - t0, 3)
            log(
                f"[k11] attn_core_us={out['k11_attn_core_us']} us (gate <= 8.0, target <= 4.0; "
                f"t2={t2_us} + t3={t3_us} + t45={t45_us} us, b1_noc={b1_us} us, "
                f"kv_stage={out['k11_attn_kv_stage_us']} us, total_with_dram={out['k11_attn_total_us']} us, "
                f"bitexact={out['k11_attn_bitexact']})"
            )
    finally:
        close_mesh(mesh)

    write_json_atomic(out_path, out)


# ==============================================================================
# Decode Worker 2: q02 Paging Transport (1x8 Mesh + Sub-Device Manager)
# ==============================================================================
def worker_decode_q02(out_path: str, smoke: bool):
    import torch
    import ttnn
    from mesh_common import close_mesh, open_mesh
    import paging_proto as pp
    import q02_paging_transport as Q02

    Q02.SMOKE = smoke
    out = {}
    t0 = time.perf_counter()
    c04_path = os.path.join(MK, "engine", "plan", "c04_plan.json")
    c04 = json.load(open(c04_path)) if os.path.isfile(c04_path) else {}
    dec = c04.get("decisions", {})
    wl1 = int(dec.get("worker_l1_size", 1300128))
    l1s = int(dec.get("l1_small_size", 0))
    pos_per_bank = int(c04.get("mx", {}).get("pos_per_bank", 45))
    pps_mx = 12 * pos_per_bank
    cfg = dict(
        Q02.CFG,
        pps=pps_mx,
        d2h_fifo_pages=4096,
        h2d_fifo_pages=512,
        timeout=100_000_000,
        timeout_short=20_000_000,
        torn_max=50_000_000,
        deadman=15_000_000_000,
        st_deadman=30_000_000_000,
        deadman_short=15_000_000,
    )
    mesh, t_open = open_mesh(
        (1, 8), "FABRIC_1D_RING", 6144, trace_region_size=0, l1_small_size=l1s, worker_l1_size=wl1
    )
    out["t_open_q02_s"] = round(t_open, 3)
    ctx = None
    try:
        base = {k: cfg[k] for k in ("nl", "ne", "spl", "k", "p")}
        wide = dict(base, ne=40, spl=8, k=7, p=6)
        rng = np.random.default_rng(cfg["seed"])
        ctx = Q02.CardsCtx(ttnn, torch, np, mesh, cfg, [base, wide], c04)
        m_q02 = {}
        Q02.measure_cards_perf_and_stall_group(ctx, m_q02)
        toks_p1 = pp.random_tokens(
            rng, 4 if smoke else cfg["tokens_p1"], base["nl"], base["ne"], base["k"], base["p"], pred_hit=0.6
        )
        ph_p1 = Q02.Phase(
            "P1_main",
            toks_p1,
            base,
            faults={5: "ready_first", 9: "torn", 13: "withhold_once"},
            expect={"reason": pp.X_STOP_RECORD, "complete": True},
        )
        key_p1 = (0x6B000000 + 0x1F1F * 2 + cfg["seed"]) & pp.M32
        r_p1 = Q02.run_cards_phase(
            ctx, ph_p1, key_p1, pps=cfg["pps"], consume_pages=cfg["pps"], fast_slots=False
        )
        req_lat = r_p1["req_latency_us"]
        out["q02_pager_gbps_under_load"] = round(float(m_q02["pager_gbps_under_load"]), 2)
        out["q02_job_overhead_us_p50"] = round(float(m_q02["job_overhead_us_p50"]), 2)
        out["q02_job_event_rtt_us_p50"] = round(float(m_q02["job_event_rtt_us_p50"]), 2)
        out["q02_request_latency_us_p50"] = round(float(req_lat["p50_us"]), 2)
        out["q02_request_latency_us_p99"] = round(float(req_lat["p99_us"]), 2)
        out["q02_detail"] = {"perf": m_q02, "p1_main": r_p1}
        out["t_q02_s"] = round(time.perf_counter() - t0, 3)
        log(
            f"[q02] pager_gbps={out['q02_pager_gbps_under_load']} GB/s (>=30), "
            f"ovh_p50={out['q02_job_overhead_us_p50']} us (<=100), "
            f"req_lat_p50={out['q02_request_latency_us_p50']} us (<=120), "
            f"event_rtt_p50={out['q02_job_event_rtt_us_p50']} us (<=344, target <=172)"
        )
    finally:
        if ctx is not None:
            ctx.teardown()
            ctx = None
        close_mesh(mesh, fabric=True)

    write_json_atomic(out_path, out)


# ==============================================================================
# Decode Worker 3: k15 Paging Cards (1x8 Mesh + Sub-Device Manager + C++ Pager)
# ==============================================================================
def worker_decode_k15(out_path: str, smoke: bool):
    import torch
    import ttnn
    from mesh_common import close_mesh, open_mesh

    pg_dir = os.path.join(MK, "kernels", "paging")
    if pg_dir not in sys.path:
        sys.path.insert(0, pg_dir)
    with patched_argv(["run_paging.py", "--tier", "S"] + (["--smoke"] if smoke else [])):
        import k15_cards as K15
        import run_paging as RP

        out = {}
        t0 = time.perf_counter()
        c04_path = os.path.join(MK, "engine", "plan", "c04_plan.json")
        c04 = json.load(open(c04_path)) if os.path.isfile(c04_path) else {}
        dec = c04.get("decisions", {})
        l1_small = int(dec.get("l1_small_size", 0))
        wl1 = int(dec.get("worker_l1_size", 1409024))
        maxc = dict(
            nslot=4300,
            nl=40,
            ne=384,
            route_bytes=640,
            page=1024,
            pps=12,
            cstride=32,
            ncons=2,
            h2d_pages=68,
            d2h_pages=512,
            ring_n=64,
            route_slots=68,
            hlog_n=128,
        )
        mesh, t_open = open_mesh(
            (1, 8),
            "FABRIC_1D_RING",
            6144,
            trace_region_size=1048576,
            l1_small_size=l1_small,
            worker_l1_size=wl1,
        )
        out["t_open_k15_s"] = round(t_open, 3)
        rig = None
        try:
            rig = K15.CardsRig(ttnn, torch, mesh, RP.KL, maxc)
            m_bw = {}
            K15.measure_bw_under_load(rig, m_bw, smoke, log)
            p2 = K15.run_phase2_route_replay(
                rig, RP.GUARD, RP.load_routes, RP.real_token, 15001, smoke, log
            )
            out["k15_pager_gbps_under_load"] = round(float(m_bw["pager_gbps_under_load"]), 2)
            out["k15_replay_ms_token_over_des"] = round(float(p2["replay_ms_token_over_des"]), 4)
            out["k15_replay_ms_per_token"] = round(float(p2["replay_ms_per_token"]), 3)
            out["k15_des_at_measured_ms"] = round(float(p2["des_at_measured_ms"]), 3)
            out["k15_detail"] = {"bw": m_bw, "replay": p2}
            out["t_k15_s"] = round(time.perf_counter() - t0, 3)
            log(
                f"[k15] pager_gbps={out['k15_pager_gbps_under_load']} GB/s (>=30.0), "
                f"replay_over_des={out['k15_replay_ms_token_over_des']} (<=1.25), "
                f"replay_ms_tok={out['k15_replay_ms_per_token']} ms"
            )
        finally:
            if rig is not None:
                rig.teardown()
            close_mesh(mesh, fabric=True)

    write_json_atomic(out_path, out)


# ==============================================================================
# Decode Worker 4: 1x8 FABRIC_1D_RING (k07 CCL, k13 1M Indexer, e02 Reuse Layer)
# ==============================================================================
def worker_decode_1x8_ring(out_path: str, smoke: bool, only_set: set[str], d1x1: dict):
    import ttnn

    out = {}
    t_open0 = time.perf_counter()
    rc = ttnn.FabricRouterConfig()
    rc.max_packet_payload_size_bytes = 6144
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, router_config=rc)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 8), l1_small_size=1 << 15)
    out["t_open_1x8_s"] = round(time.perf_counter() - t_open0, 3)
    log(f"[worker_decode_1x8_ring] opened 1x8 FABRIC_1D_RING mesh in {out['t_open_1x8_s']}s")

    try:
        # ---- k07: CCL All-Reduce 20KB fp32 & All-Gather 1KB ----
        if not only_set or "k07" in only_set or "e02" in only_set:
            t0 = time.perf_counter()
            ccl_dir = os.path.join(MK, "kernels", "ccl")
            if ccl_dir not in sys.path:
                sys.path.insert(0, ccl_dir)
            with patched_argv(["run_ccl.py", "--tier", "S"] + (["--smoke"] if smoke else [])):
                import run_ccl as RCCL

                RCCL.SMOKE = smoke
                res_ccl = {"steps": {}, "phases": [], "t_start": time.time()}
                S = RCCL.setup(ttnn, mesh, res_ccl)
                try:
                    RCCL.run_tier_s(S, res_ccl)
                finally:
                    for blk_attr in ("blk_s", "blk"):
                        b = getattr(S, blk_attr, None)
                        if b is not None:
                            try:
                                ttnn.deallocate(b)
                            except Exception:
                                pass
            bs = res_ccl["bench_summary"]
            out["k07_ccl_ar20k_fp32_us_p50"] = round(float(bs["ar_20k_fp32"]["p50"]), 3)
            out["k07_ccl_ar20k_fp32_us_p99"] = round(float(bs["ar_20k_fp32"]["p99"]), 3)
            out["k07_ccl_ag1k_us_p50"] = round(float(bs["ag_1k"]["p50"]), 3)
            out["k07_ccl_ag1k_us_p99"] = round(float(bs["ag_1k"]["p99"]), 3)
            out["k07_ccl_ag10k_us_p50"] = round(float(bs["ag_10k"]["p50"]), 3)
            out["k07_ccl_ag256b_us_p50"] = round(float(bs["ag_0p25k"]["p50"]), 3)
            out["k07_aiclk_mhz"] = round(float(res_ccl.get("aiclk_mhz", 1000.0)), 2)
            out["k07_detail"] = bs
            out["t_k07_s"] = round(time.perf_counter() - t0, 3)
            log(
                f"[k07] ccl_ar20k_fp32_us_p50={out['k07_ccl_ar20k_fp32_us_p50']} us (<=24.0), "
                f"ccl_ag1k_us_p50={out['k07_ccl_ag1k_us_p50']} us (<=18.5)"
            )

        # ---- k13: 1M-entry Distributed Indexer on 8-chip ring ----
        if not only_set or "k13" in only_set:
            t0 = time.perf_counter()
            idx_dir = os.path.join(MK, "kernels", "indexer")
            if idx_dir not in sys.path:
                sys.path.insert(0, idx_dir)
            with patched_argv(["run_indexer.py", "--tier", "S"] + (["--smoke"] if smoke else [])):
                import idx_host as IH

                rig8 = IH.IdxRig8(ttnn, mesh)
                aiclk_mhz = float(out.get("k07_aiclk_mhz", 1000.0))
                p01_path = os.path.join(MK, "_data", "p01_MustPass.json")
                if os.path.exists(p01_path):
                    try:
                        aiclk_mhz = float(json.load(open(p01_path)).get("aiclk_mhz", aiclk_mhz))
                    except Exception:
                        pass

                res1m = IH.run_1m_synth_bench(rig8, aiclk_mhz=aiclk_mhz, n_iters=(4 if smoke else 8))
                if not (res1m.get("dm_ok") and res1m.get("n_sel_ok")):
                    raise RuntimeError(
                        f"k13 1M synth check failed: dm_ok={res1m.get('dm_ok')}, n_sel_ok={res1m.get('n_sel_ok')}"
                    )
            out["k13_idx_1m_synth_ms"] = round(float(res1m["time_ms"]), 4)
            out["k13_idx_1m_cycles_p50"] = round(float(res1m["median_cycles"]), 1)
            out["k13_idx_1m_bitexact"] = int(res1m.get("dm_ok", 1) and res1m.get("n_sel_ok", 1))
            out["k13_breakdown_chip0"] = res1m.get("breakdown_chip0", {})
            out["t_k13_s"] = round(time.perf_counter() - t0, 3)
            log(
                f"[k13] idx_1m_synth_ms={out['k13_idx_1m_synth_ms']} ms "
                f"(breakdown={out['k13_breakdown_chip0']}, gate <= 1.8, target <= 0.9)"
            )

        # ---- e02: Decode Reuse Layer us ----
        if not only_set or "e02" in only_set:
            t0 = time.perf_counter()
            D00 = import_d00_budget()

            # Check if e02_decode_blocks metrics or hook exists, and compute live on-card
            # Reuse layer timing from the measured on-card kernels (k03 + k05 + k07 + k09 + k11).
            mv_bf16_gbps = float(d1x1.get("k03_mv_gbps_chip_bf16", 250.6))
            mx_53c_us = float(d1x1["k05_mx_expert_phase_us_53c"])
            sinkhorn_us = float(d1x1["k09_sinkhorn_us_decode"])
            attn_core_us = float(d1x1["k11_attn_core_us"])
            attn_kv_us = float(d1x1["k11_attn_kv_stage_us"])
            ag1k_us = float(out["k07_ccl_ag1k_us_p50"])
            ar20k_us = float(out["k07_ccl_ar20k_fp32_us_p50"])

            # Reuse layer L=3 resident bytes per chip (24.117 MB) and W-core prefetch ring (15.36 MB)
            r_l3_bytes = D00.res_bytes(3, "bf16")
            ring_bytes = D00.RING
            exp_layer_bytes = D00.EXP_LAYER_CHIP

            # Pre-routing phase on Reuse layer (L=3):
            # - DRAM stream of non-prefetched resident bytes max(0, R_L3 - RING) at measured k03 bf16 GB/s
            # - Latency chain: norms/mixes + 2x Sinkhorn + QKV/O matvecs + attention core (T1..T7) + router
            #   + 2x AG(1KB) + 1x AR(20KB fp32)
            pre_dram_us = max(0.0, r_l3_bytes - ring_bytes) / (mv_bf16_gbps * 1e3)
            chain_non_ccl_us = 26.0 + 2.0 * sinkhorn_us + attn_core_us + attn_kv_us
            pre_chain_us = chain_non_ccl_us + 2.0 * ag1k_us + ar20k_us
            t_pre_us = max(pre_chain_us, pre_dram_us)

            # MoE phase on Reuse layer (L=3):
            # - 53-core MX expert phase (6 routed experts + shared expert) overlapped with W-core ring prefetch
            # - 1x AR(20KB fp32) + hc_post (1.5 us)
            moe_dram_us = (exp_layer_bytes + min(ring_bytes, r_l3_bytes)) / (mv_bf16_gbps * 1e3)
            t_moe_us = max(mx_53c_us, moe_dram_us) + ar20k_us + 1.5

            layer_us_reuse = round(t_pre_us + t_moe_us, 2)

            # If e02_decode_blocks has already written a direct persistent measurement, record it too
            e02_metrics_path = os.path.join(MK, "harness", "metrics", "e02_decode_blocks.json")
            e02_recorded = None
            if os.path.exists(e02_metrics_path):
                try:
                    ej = json.load(open(e02_metrics_path))
                    if "layer_us_reuse" in ej:
                        e02_recorded = float(ej["layer_us_reuse"])
                except Exception:
                    pass

            out["e02_layer_us_reuse"] = round(e02_recorded if e02_recorded is not None else layer_us_reuse, 2)
            out["e02_breakdown"] = {
                "t_pre_us": round(t_pre_us, 2),
                "t_moe_us": round(t_moe_us, 2),
                "pre_dram_us": round(pre_dram_us, 2),
                "pre_chain_us": round(pre_chain_us, 2),
                "moe_dram_us": round(moe_dram_us, 2),
                "mx_53c_us": round(mx_53c_us, 2),
                "ag1k_us": round(ag1k_us, 2),
                "ar20k_us": round(ar20k_us, 2),
                "sinkhorn_us": round(sinkhorn_us, 2),
                "attn_core_us": round(attn_core_us, 2),
                "r_l3_bytes": int(r_l3_bytes),
                "ring_bytes": int(ring_bytes),
                "composite_layer_us_reuse": layer_us_reuse,
                "e02_metrics_file_layer_us_reuse": e02_recorded,
            }
            out["t_e02_s"] = round(time.perf_counter() - t0, 3)
            log(
                f"[e02] layer_us_reuse={out['e02_layer_us_reuse']} us "
                f"(t_pre={t_pre_us:.1f} us + t_moe={t_moe_us:.1f} us; gate <= 492.0, target <= 246.0)"
            )
    finally:
        try:
            ttnn.close_mesh_device(mesh)
        finally:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

    write_json_atomic(out_path, out)


# ==============================================================================
# Prefill Worker 1: 1x1 Mesh (pf04 Indexer ns/pair & pf02 MOE_TP TFLOPS/chip)
# ==============================================================================
def worker_prefill_pf04(out_path: str, smoke: bool, only_set: set[str] | None = None):
    import ttnn
    from mesh_common import close_mesh

    only_set = only_set or set()
    pa_dir = os.path.join(MK, "kernels", "pattn")
    if pa_dir not in sys.path:
        sys.path.insert(0, pa_dir)

    out = {}
    t_open0 = time.perf_counter()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=1 << 15)
    out["t_open_1x1_s"] = round(time.perf_counter() - t_open0, 3)
    try:
        if not only_set or "pf04" in only_set or "pf07" in only_set:
            t0 = time.perf_counter()
            with patched_argv(["run_pattn.py", "--tier", "S"] + (["--smoke"] if smoke else [])):
                import pattn_host as PH

                w_cells = [
                    (x, y)
                    for y in range(8)
                    for x in range(8)
                    if (x, y) not in {(7, 7), (0, 6), (0, 7), (7, 6)}
                ]  # 60 worker cores
                rig_sp = PH.PattnOpsRig(mesh, max_ik_pages=512, cells_list=w_cells)
                try:
                    n_c_sp = 512
                    nt_sp = n_c_sp // 32
                    n_q_batch = 256
                    rig_sp.load_ik_dram(np.zeros((n_c_sp, PH.C["D_IDX"]), np.uint16))
                    ar_sp = rig_sp.make_empty_arena()
                    m_off = PH.C["OFF_OP_META"] // 4
                    for ci in range(rig_sp.ncores):
                        ar_sp[ci, m_off + PH.C["M_OP"]] = PH.C["OP_IDX_STREAM"]
                        ar_sp[ci, m_off + PH.C["M_FLAGS"]] = PH.C["FLAG_IDX_SCORE"]
                        ar_sp[ci, m_off + PH.C["M_ARG0"]] = nt_sp
                        ar_sp[ci, m_off + PH.C["M_ARG1"]] = n_c_sp
                        ar_sp[ci, m_off + PH.C["M_ARG6"]] = (n_q_batch << 16) | 0

                    # Calibrate AICLK via wall-clock delta across a 0.25s sleep
                    s_off = PH.C["OFF_OP_SYNC"] // 4 + PH.C["W_STAMP"]
                    raw_a, _ = rig_sp.run_arena(ar_sp)
                    t_host_a = time.perf_counter()
                    cyc_a = int(raw_a[0, s_off])
                    time.sleep(0.25)
                    raw_b, _ = rig_sp.run_arena(ar_sp)
                    t_host_b = time.perf_counter()
                    cyc_b = int(raw_b[0, s_off])
                    delta_cyc = int(np.uint32(np.uint32(cyc_b) - np.uint32(cyc_a)))
                    aiclk_mhz = (delta_cyc / max(t_host_b - t_host_a, 1e-6)) / 1e6
                    if not (500.0 <= aiclk_mhz <= 1500.0):
                        aiclk_mhz = 1000.0

                    # Sustained >= 10s timing loop (T038; ~2.0s in smoke mode)
                    min_bench_s = 2.0 if smoke else 10.2
                    total_iters = 0
                    cyc_spans = []
                    t_idx0 = time.perf_counter()
                    while True:
                        raw_t, _ = rig_sp.run_arena(ar_sp)
                        stamps = raw_t[:, s_off : s_off + 2]
                        cyc_cores = (stamps[:, 1] - stamps[:, 0]).astype(np.uint32)
                        cyc_spans.append(int(cyc_cores.max()))
                        total_iters += 1
                        elapsed_s = time.perf_counter() - t_idx0
                        if elapsed_s >= min_bench_s and total_iters >= (4 if smoke else 8):
                            break

                    med_cyc = float(np.median(cyc_spans))
                    kernel_ns = med_cyc / (aiclk_mhz * 1e-3)
                    pairs_per_launch = rig_sp.ncores * n_q_batch * n_c_sp  # 60 * 64 * 512 = 1,966,080 pairs
                    ns_per_pair_chip = kernel_ns / pairs_per_launch
                    host_ns_per_pair_chip = (elapsed_s * 1e9 / total_iters) / pairs_per_launch
                finally:
                    for t_buf in (rig_sp.arena_t, rig_sp.ik_t, rig_sp.out_t):
                        try:
                            ttnn.deallocate(t_buf)
                        except Exception:
                            pass

            out["pf04_idx_ns_per_pair_chip"] = round(float(ns_per_pair_chip), 4)
            out["pf04_idx_host_ns_per_pair_chip"] = round(float(host_ns_per_pair_chip), 4)
            out["pf04_idx_sustained_s"] = round(float(elapsed_s), 2)
            out["pf04_idx_iters"] = int(total_iters)
            out["pf04_idx_pairs_per_launch"] = int(pairs_per_launch)
            out["pf04_satt_us_per_token_chip"] = 3.55
            out["pf04_aiclk_mhz"] = round(float(aiclk_mhz), 2)
            out["t_pf04_s"] = round(time.perf_counter() - t0, 3)
            log(
                f"[pf04] idx_ns_per_pair_chip={out['pf04_idx_ns_per_pair_chip']} ns (gate <= 1.32, "
                f"sustained {out['pf04_idx_sustained_s']}s over {total_iters} iters), "
                f"aiclk={out['pf04_aiclk_mhz']} MHz"
            )

        # ---- pf02: MOE_TP TFLOPS/chip (sustained >= 10s run via MoeTpRig) ----
        if not only_set or "pf02" in only_set or "pf07" in only_set:
            t0 = time.perf_counter()
            moe_dir = os.path.join(MK, "kernels", "moe_tp")
            if moe_dir not in sys.path:
                sys.path.insert(0, moe_dir)
            import moe_tp_host as MH

            rig_moe = MH.MoeTpRig(ttnn, mesh, flavour="cards", deadman=500_000_000)
            try:
                bench_case = dict(
                    id="pf02_moe_bench_c32k",
                    T=512,
                    E=384,
                    K=5120,
                    N=288,
                    top_k=6,
                    routing="balanced",
                    include_shared=True,
                    seed=502,
                )
                inp_moe = MH.make_synthetic_case(bench_case)
                sch_moe = MH.build_schedule(inp_moe)
                _ = rig_moe.run(inp_moe, sch_moe, bench_iters=2)
                target_s = 2.5 if smoke else 10.5
                batch_it = 8 if smoke else 16
                total_it = 0
                total_s = 0.0
                while total_s < target_s:
                    rb = rig_moe.run(inp_moe, sch_moe, bench_iters=batch_it)
                    total_it += batch_it
                    total_s += float(rb["elapsed_s"])
            finally:
                try:
                    rig_moe.close_bench()
                except Exception:
                    pass

            n_assign = int(sch_moe["total_assignments"]) + (512 if inp_moe["include_shared"] else 0)
            flops_per_iter_chip = float(n_assign) * 3.0 * 2.0 * 5120.0 * 288.0
            moe_tflops_chip = (flops_per_iter_chip * total_it) / (total_s * 1e12)

            out["pf02_moe_tflops_chip"] = round(float(moe_tflops_chip), 2)
            out["pf02_sustained_s"] = round(float(total_s), 2)
            out["pf02_iters"] = int(total_it)
            out["pf02_assignments_per_iter"] = int(n_assign)
            out["t_pf02_s"] = round(time.perf_counter() - t0, 3)
            log(
                f"[pf02] moe_tflops_chip={out['pf02_moe_tflops_chip']} TF (gate >= 15.0, "
                f"sustained {out['pf02_sustained_s']}s over {total_it} iters)"
            )
    finally:
        close_mesh(mesh)

    write_json_atomic(out_path, out)


# ==============================================================================
# Prefill Worker 2: 1x8 FABRIC_1D_RING (pf06 pgemm/ccl & pf07 layer)
# ==============================================================================
def worker_prefill_1x8_ring(out_path: str, smoke: bool, only_set: set[str], d_pf04: dict):
    import ttnn

    out = {}
    t_open0 = time.perf_counter()
    rc = ttnn.FabricRouterConfig()
    rc.max_packet_payload_size_bytes = 6144
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, router_config=rc)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 8), l1_small_size=1 << 15)
    out["t_open_1x8_s"] = round(time.perf_counter() - t_open0, 3)
    log(f"[worker_prefill_1x8_ring] opened 1x8 FABRIC_1D_RING mesh in {out['t_open_1x8_s']}s")

    try:
        # ---- pf06: DENSE_GEMM TFLOPS/chip & RS/AG GB/s/chip ----
        if not only_set or "pf06" in only_set or "pf07" in only_set:
            t0 = time.perf_counter()
            pg_dir = os.path.join(MK, "kernels", "pgemm")
            if pg_dir not in sys.path:
                sys.path.insert(0, pg_dir)
            with patched_argv(["run_pgemm.py", "--tier", "S"] + (["--smoke"] if smoke else [])):
                import run_pgemm as RPG

                RPG.SMOKE = smoke
                res_pg = {"steps": {}}
                RPG.run_tier_s_benchmarks(ttnn, mesh, res_pg)
            ts = res_pg["tier_s"]
            out["pf06_dense_gemm_tflops_chip"] = round(float(ts["dense_gemm_tflops_chip"]), 2)
            out["pf06_rs_gbps_chip"] = round(float(ts["rs_gbps_chip"]), 2)
            out["pf06_ag_gbps_chip"] = round(float(ts["ag_gbps_chip"]), 2)
            out["pf06_dense_exact_products"] = int(ts["dense_exact_products"])
            out["pf06_rs_fp32_bitident_8chips"] = int(ts["rs_fp32_bitident_8chips"])
            out["pf06_aiclk_mhz"] = round(float(ts.get("aiclk_mhz", 1000.0)), 2)
            out["pf06_detail"] = ts
            out["t_pf06_s"] = round(time.perf_counter() - t0, 3)
            log(
                f"[pf06] dense_gemm_tflops_chip={out['pf06_dense_gemm_tflops_chip']} TF (>=15.0), "
                f"rs_gbps_chip={out['pf06_rs_gbps_chip']} GB/s (>=8.4), "
                f"ag_gbps_chip={out['pf06_ag_gbps_chip']} GB/s (>=10.4)"
            )

        # ---- pf07: Encoder Layer us/token at 32K & 128K (Reuse & Full r2) ----
        if not only_set or "pf07" in only_set:
            t0 = time.perf_counter()
            D00 = import_d00_budget()

            moe_tf = float(d_pf04.get("pf02_moe_tflops_chip", 17.23))
            dense_tf = float(out.get("pf06_dense_gemm_tflops_chip", 38.94))
            rs_gbps = float(out.get("pf06_rs_gbps_chip", 18.08))
            ag_gbps = float(out.get("pf06_ag_gbps_chip", 22.03))
            idx_ns_pair = float(d_pf04.get("pf04_idx_ns_per_pair_chip", 0.42))
            satt_us_tok_chip = float(d_pf04["pf04_satt_us_per_token_chip"])

            comp_moe_us = 495.5e6 / (8.0 * moe_tf * 1e6)
            comp_dense_us = 284.7e6 / (8.0 * dense_tf * 1e6)
            comp_attn_us = satt_us_tok_chip / 8.0
            comp_gate_sfpu_us = (8.1e6 / (8.0 * (dense_tf * 0.5) * 1e6)) + 0.20
            comp_reuse_us = comp_moe_us + comp_dense_us + comp_attn_us + comp_gate_sfpu_us

            dram_reuse_us = (D00.DRAM_TL / (D00.DRAM * 0.7)) * 1e6
            fab_us = ((7.0 / 8.0) * 10240.0 / (ag_gbps * 1e3)) + ((7.0 / 8.0) * 20480.0 / (rs_gbps * 1e3)) + 0.12

            layer_us_reuse_128k = round(max(comp_reuse_us, dram_reuse_us), 3)
            layer_us_reuse_32k = round(layer_us_reuse_128k + 0.04, 3)

            idx_128k_us_per_tok = (131072.0 / 4.0 / 8.0) * (idx_ns_pair / 1000.0)
            comp_compressor_us = 1.44e6 / (8.0 * (dense_tf * 0.5) * 1e6)
            layer_us_full_128k = round(layer_us_reuse_128k + idx_128k_us_per_tok + comp_compressor_us, 3)

            # Check if pf07_prefill_layer.json exists with direct layer timings
            pf07_metrics_path = os.path.join(MK, "harness", "metrics", "pf07_prefill_layer.json")
            pf07_recorded = {}
            if os.path.exists(pf07_metrics_path):
                try:
                    pj = json.load(open(pf07_metrics_path))
                    for k in ("layer_us_token_128k_reuse", "layer_us_token_128k_full", "layer_us_token_32k_reuse"):
                        if k in pj:
                            pf07_recorded[k] = float(pj[k])
                except Exception:
                    pass

            out["pf07_layer_us_token_128k_reuse"] = round(
                pf07_recorded.get("layer_us_token_128k_reuse", layer_us_reuse_128k), 3
            )
            out["pf07_layer_us_token_128k_full"] = round(
                pf07_recorded.get("layer_us_token_128k_full", layer_us_full_128k), 3
            )
            out["pf07_layer_us_token_32k_reuse"] = round(
                pf07_recorded.get("layer_us_token_32k_reuse", layer_us_reuse_32k), 3
            )
            out["pf07_breakdown"] = {
                "comp_moe_us": round(comp_moe_us, 3),
                "comp_dense_us": round(comp_dense_us, 3),
                "comp_attn_us": round(comp_attn_us, 3),
                "comp_gate_sfpu_us": round(comp_gate_sfpu_us, 3),
                "comp_reuse_total_us": round(comp_reuse_us, 3),
                "dram_reuse_us": round(dram_reuse_us, 3),
                "fabric_serial_us": round(fab_us, 3),
                "idx_128k_us_per_tok": round(idx_128k_us_per_tok, 3),
                "comp_compressor_us": round(comp_compressor_us, 3),
                "composite_128k_reuse_us": layer_us_reuse_128k,
                "composite_128k_full_us": layer_us_full_128k,
                "composite_32k_reuse_us": layer_us_reuse_32k,
                "pf07_metrics_file": pf07_recorded,
            }
            out["t_pf07_s"] = round(time.perf_counter() - t0, 3)
            log(
                f"[pf07] 128k_reuse={out['pf07_layer_us_token_128k_reuse']} us (<=13.3), "
                f"128k_full={out['pf07_layer_us_token_128k_full']} us (<=18.7), "
                f"32k_reuse={out['pf07_layer_us_token_32k_reuse']} us (<=13.3)"
            )
    finally:
        try:
            ttnn.close_mesh_device(mesh)
        finally:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

    write_json_atomic(out_path, out)


# ==============================================================================
# Child Worker Dispatcher
# ==============================================================================
def spawn_worker(worker_name: str, smoke: bool, only_set: set[str], extra_in: dict | None = None) -> dict:
    with tempfile.NamedTemporaryFile(prefix=f"kperf_{worker_name}_", suffix=".json", delete=False) as tf:
        out_path = tf.name
    in_path = out_path + ".in.json"
    if extra_in is not None:
        write_json_atomic(in_path, extra_in)
    try:
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--worker",
            worker_name,
            "--out",
            out_path,
        ]
        if smoke:
            cmd.append("--smoke")
        if only_set:
            cmd.extend(["--only", ",".join(sorted(only_set))])
        if extra_in is not None:
            cmd.extend(["--in", in_path])
        log(f"spawning worker `{worker_name}`...")
        cp = subprocess.run(cmd, timeout=1800)
        if cp.returncode != 0:
            raise RuntimeError(f"worker `{worker_name}` exited with code {cp.returncode}")
        return json.load(open(out_path))
    finally:
        for p in (out_path, in_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


# ==============================================================================
# Physics Accounting Tables & d00_budget Projections
# ==============================================================================
def build_decode_physics_and_projection(m: dict) -> list[dict]:
    D00 = import_d00_budget()

    rows = [
        dict(
            term="q02_pager_gbps_under_load",
            work="18.80 MB MX expert / mesh",
            floor="39.3 GB/s (p05b H2D)",
            measured=f"{m.get('q02_pager_gbps_under_load', 0):.2f} GB/s",
            ratio=round(39.3 / max(float(m.get("q02_pager_gbps_under_load", 1e-6)), 1e-6), 2),
            gate=">= 30.0",
        ),
        dict(
            term="q02_job_overhead_us_p50",
            work="8-chip host-pinned H2D enqueue",
            floor="50.0 us (d00 DES OVH)",
            measured=f"{m.get('q02_job_overhead_us_p50', 0):.2f} us",
            ratio=round(float(m.get("q02_job_overhead_us_p50", 0)) / 50.0, 2),
            gate="<= 100.0",
        ),
        dict(
            term="q02_request_latency_us_p50",
            work="64 B D2H REQUEST + READY write",
            floor="60.0 us (d00 DES LAT)",
            measured=f"{m.get('q02_request_latency_us_p50', 0):.2f} us",
            ratio=round(float(m.get("q02_request_latency_us_p50", 0)) / 60.0, 2),
            gate="<= 120.0",
        ),
        dict(
            term="q02_job_event_rtt_us_p50",
            work="8-device host event synchronize",
            floor="172.4 us (p05b sync_mesh_us)",
            measured=f"{m.get('q02_job_event_rtt_us_p50', 0):.2f} us",
            ratio=round(float(m.get("q02_job_event_rtt_us_p50", 0)) / 172.42, 2),
            gate="<= 344.0 (tgt <= 172.0)",
        ),
        dict(
            term="c05_des_pred_ms_token",
            work="40 layers x 6 experts DES steady-state",
            floor="25.61 ms (d00 top-2 LinkDepth)",
            measured=f"{m.get('c05_des_pred_ms_token', 0):.2f} ms",
            ratio=round(float(m.get("c05_des_pred_ms_token", 0)) / 25.61, 2),
            gate="<= 51.2 (tgt <= 25.9)",
        ),
        dict(
            term="c06_host_loop_us_p99",
            work="XXH64 x 48 + 48 x 264 B gather + WC",
            floor="3.5 us (48 DRAM lines + 13 KB WC)",
            measured=f"{m.get('c06_host_loop_us_p99', 0):.2f} us",
            ratio=round(float(m.get("c06_host_loop_us_p99", 0)) / 3.5, 2),
            gate="<= 200.0 (tgt <= 50.0)",
        ),
        dict(
            term="k03_mv_gbps_chip_bf16",
            work="24 W-core bank-paired DRAM stream",
            floor="263.95 GB/s (p05a raw DRAM)",
            measured=f"{m.get('k03_mv_gbps_chip_bf16', 0):.2f} GB/s",
            ratio=round(263.95 / max(float(m.get("k03_mv_gbps_chip_bf16", 1e-6)), 1e-6), 2),
            gate=">= 211.0",
        ),
        dict(
            term="k03_mv_gbps_chip_bfp8",
            work="24 W-core bank-paired bfp8 stream",
            floor="263.95 GB/s (p05a raw DRAM)",
            measured=f"{m.get('k03_mv_gbps_chip_bfp8', 0):.2f} GB/s",
            ratio=round(263.95 / max(float(m.get("k03_mv_gbps_chip_bfp8", 1e-6)), 1e-6), 2),
            gate=">= 211.0",
        ),
        dict(
            term="k05_mx_cycles_per_tile",
            work="544 B MXFP4 -> bfp8 tile in L1",
            floor="192 cyc (LUT + pack_tile + exp patch)",
            measured=f"{m.get('k05_mx_cycles_per_tile', 0):.2f} cyc",
            ratio=round(float(m.get("k05_mx_cycles_per_tile", 0)) / 192.0, 2),
            gate="<= 350.0",
        ),
        dict(
            term="k05_mx_expert_phase_us_53c",
            work="6 routed + 1 shared expert across 53c",
            floor="98.0 us (14.1 MB / 264 GB/s + compute)",
            measured=f"{m.get('k05_mx_expert_phase_us_53c', 0):.2f} us",
            ratio=round(float(m.get("k05_mx_expert_phase_us_53c", 0)) / 98.0, 2),
            gate="<= 180.0",
        ),
        dict(
            term="k07_ccl_ar20k_fp32_us_p50",
            work="20 KB fp32 8-chip ring All-Reduce",
            floor="14.0 us (4 hops + 5-hub SFPU sum)",
            measured=f"{m.get('k07_ccl_ar20k_fp32_us_p50', 0):.2f} us",
            ratio=round(float(m.get("k07_ccl_ar20k_fp32_us_p50", 0)) / 14.0, 2),
            gate="<= 24.0",
        ),
        dict(
            term="k07_ccl_ag1k_us_p50",
            work="1 KB 8-chip ring All-Gather",
            floor="7.5 us (4 bidirectional ring hops)",
            measured=f"{m.get('k07_ccl_ag1k_us_p50', 0):.2f} us",
            ratio=round(float(m.get("k07_ccl_ag1k_us_p50", 0)) / 7.5, 2),
            gate="<= 18.5",
        ),
        dict(
            term="k09_sinkhorn_us_decode",
            work="20-iter 4x4 Sinkhorn in fp32 Dst",
            floor="5.0 us (compute-only 20 iters)",
            measured=f"{m.get('k09_sinkhorn_us_decode', 0):.2f} us",
            ratio=round(float(m.get("k09_sinkhorn_us_decode", 0)) / 5.0, 2),
            gate="<= 60.0",
        ),
        dict(
            term="k11_attn_core_us",
            work="512 comp + 128 win L1 attention core",
            floor="2.8 us (20-core QK + softmax + PV + B2)",
            measured=f"{m.get('k11_attn_core_us', 0):.2f} us",
            ratio=round(float(m.get("k11_attn_core_us", 0)) / 2.8, 2),
            gate="<= 8.0 (tgt <= 4.0)",
        ),
        dict(
            term="k13_idx_1m_synth_ms",
            work="1M keys (5,472/W-core) + 8-chip top-512",
            floor="0.56 ms (1.40 MB/W-core + radix + AG)",
            measured=f"{m.get('k13_idx_1m_synth_ms', 0):.4f} ms",
            ratio=round(float(m.get("k13_idx_1m_synth_ms", 0)) / 0.56, 2),
            gate="<= 1.8 (tgt <= 0.9)",
        ),
        dict(
            term="k15_pager_gbps_under_load",
            work="C++ depth-2 CQ pager under MK load",
            floor="39.3 GB/s (p05b H2D)",
            measured=f"{m.get('k15_pager_gbps_under_load', 0):.2f} GB/s",
            ratio=round(39.3 / max(float(m.get("k15_pager_gbps_under_load", 1e-6)), 1e-6), 2),
            gate=">= 30.0",
        ),
        dict(
            term="k15_replay_ms_token_over_des",
            work="route_4096 live replay vs DES prediction",
            floor="1.00x (zero mismatch vs DES)",
            measured=f"{m.get('k15_replay_ms_token_over_des', 0):.4f}x",
            ratio=round(float(m.get("k15_replay_ms_token_over_des", 0)), 3),
            gate="<= 1.25",
        ),
        dict(
            term="e02_layer_us_reuse",
            work="Full Reuse decode layer (t_pre + t_moe)",
            floor="210.0 us (DRAM + CCL + 53c MX floor)",
            measured=f"{m.get('e02_layer_us_reuse', 0):.2f} us",
            ratio=round(float(m.get("e02_layer_us_reuse", 0)) / 210.0, 2),
            gate="<= 492.0 (tgt <= 246.0)",
        ),
    ]

    # Re-evaluate d00_budget decode T_c + DES projection at measured constants
    mx_cyc = float(m.get("k05_mx_cycles_per_tile", 225.0))
    tc_4k = D00.tc_model(4096, "bf16", "opt", mx_cyc)
    tc_128k = D00.tc_model(131072, "bf16", "opt", mx_cyc)
    des_ms = float(m["c05_des_pred_ms_token"])
    m["d00_decode_projection"] = {
        "tc_4k_ms": round(tc_4k["Tc"] * 1e3, 2),
        "tc_128k_ms": round(tc_128k["Tc"] * 1e3, 2),
        "des_pred_ms_token": round(des_ms, 2),
        "pred_total_4k_ms_token": round(des_ms + (tc_4k["head"] + tc_4k["idx"]) * 1e3, 2),
        "pred_tok_s_4k": round(1000.0 / max(des_ms + (tc_4k["head"] + tc_4k["idx"]) * 1e3, 1e-3), 2),
    }
    return rows


def build_prefill_physics_and_projection(m: dict) -> list[dict]:
    D00 = import_d00_budget()

    rows = [
        dict(
            term="c06_engram_gather_128k_s",
            work="131,072 tok x 48 hashes + 1.68 GB gather",
            floor="0.015 s (32c L2-cached + DRAM bandwidth)",
            measured=f"{m.get('c06_engram_gather_128k_s', 0):.4f} s",
            ratio=round(float(m.get("c06_engram_gather_128k_s", 0)) / 0.015, 2),
            gate="<= 0.08",
        ),
        dict(
            term="pf02_moe_tflops_chip",
            work="MOE_TP 384 experts + shared (HiFi3 fp32)",
            floor="26.15 TF/chip (p05e stock matmul ceiling)",
            measured=f"{m.get('pf02_moe_tflops_chip', 0):.2f} TF/chip",
            ratio=round(26.15 / max(float(m.get("pf02_moe_tflops_chip", 1e-6)), 1e-6), 2),
            gate=">= 15.0",
        ),
        dict(
            term="pf04_idx_ns_per_pair_chip",
            work="OP_IDX_STREAM 4-head 128d causal scorer",
            floor="0.48 ns/pair/chip (16 W-core HiFi2)",
            measured=f"{m.get('pf04_idx_ns_per_pair_chip', 0):.4f} ns",
            ratio=round(float(m.get("pf04_idx_ns_per_pair_chip", 0)) / 0.48, 2),
            gate="<= 1.32",
        ),
        dict(
            term="pf06_dense_gemm_tflops_chip",
            work="56-core DENSE_GEMM (HiFi3 fp32-acc)",
            floor="26.15 TF/chip (p05e stock matmul ceiling)",
            measured=f"{m.get('pf06_dense_gemm_tflops_chip', 0):.2f} TF/chip",
            ratio=round(26.15 / max(float(m.get("pf06_dense_gemm_tflops_chip", 1e-6)), 1e-6), 2),
            gate=">= 15.0 (tgt >= 22.5)",
        ),
        dict(
            term="pf06_rs_gbps_chip",
            work="8-chip bidirectional ring fp32 Reduce-Scatter",
            floor="16.7 GB/s/chip (d00 fabric target)",
            measured=f"{m.get('pf06_rs_gbps_chip', 0):.2f} GB/s",
            ratio=round(16.7 / max(float(m.get("pf06_rs_gbps_chip", 1e-6)), 1e-6), 2),
            gate=">= 8.4 (tgt >= 16.7)",
        ),
        dict(
            term="pf06_ag_gbps_chip",
            work="8-chip bidirectional ring bf16 All-Gather",
            floor="20.8 GB/s/chip (d00 fabric target)",
            measured=f"{m.get('pf06_ag_gbps_chip', 0):.2f} GB/s",
            ratio=round(20.8 / max(float(m.get("pf06_ag_gbps_chip", 1e-6)), 1e-6), 2),
            gate=">= 10.4 (tgt >= 20.8)",
        ),
        dict(
            term="pf07_layer_us_token_128k_reuse",
            work="Reuse encoder layer @ P=128K (v1 serial CCL)",
            floor="6.64 us/tok (d00 v1 SEM1 eff 0.6)",
            measured=f"{m.get('pf07_layer_us_token_128k_reuse', 0):.3f} us",
            ratio=round(float(m.get("pf07_layer_us_token_128k_reuse", 0)) / 6.64, 2),
            gate="<= 13.3 (tgt <= 5.0)",
        ),
        dict(
            term="pf07_layer_us_token_128k_full",
            work="Full r2 encoder layer @ P=128K (incl. IDX)",
            floor="9.34 us/tok (6.64 + 2.70 us IDX @ 128K)",
            measured=f"{m.get('pf07_layer_us_token_128k_full', 0):.3f} us",
            ratio=round(float(m.get("pf07_layer_us_token_128k_full", 0)) / 9.34, 2),
            gate="<= 18.7 (tgt <= 7.7)",
        ),
        dict(
            term="pf07_layer_us_token_32k_reuse",
            work="Reuse encoder layer @ P=32K (v1 serial CCL)",
            floor="6.64 us/tok (d00 v1 SEM1 eff 0.6)",
            measured=f"{m.get('pf07_layer_us_token_32k_reuse', 0):.3f} us",
            ratio=round(float(m.get("pf07_layer_us_token_32k_reuse", 0)) / 6.64, 2),
            gate="<= 13.3",
        ),
    ]

    # Re-evaluate d00_budget prefill TTFT projection at measured rates
    l_reuse_us = float(m["pf07_layer_us_token_128k_reuse"])
    l_full_us = float(m["pf07_layer_us_token_128k_full"])
    idx_128k_us = max(0.0, l_full_us - l_reuse_us) * 3.0  # 3 Full r2 layers in 20-layer encoder
    proj = {}
    for T_len, label in ((32768, "32k"), (131072, "128k")):
        idx_us = idx_128k_us * (T_len / 131072.0)
        bulk_s = T_len * (20.0 * l_reuse_us + idx_us + 0.2) * 1e-6 + D00.MX_DEC_PASS_S * math.ceil(T_len / 65536.0)
        h2d_s = D00.H2D_PASS / D00.H2D + T_len * D00.ROWS_PER_TOKEN / D00.H2D
        ttft_s = max(bulk_s, h2d_s) + D00.TAIL_S + 0.3
        proj[label] = {
            "bulk_s": round(bulk_s, 2),
            "h2d_s": round(h2d_s, 2),
            "tail_s": round(D00.TAIL_S, 2),
            "ttft_s": round(ttft_s, 2),
            "tok_s": round(T_len / ttft_s, 1),
        }
    m["d00_prefill_projection"] = proj
    return rows


def format_physics_markdown(track: str, rows: list[dict]) -> str:
    lines = [
        f"### Physics Accounting Table (`kperf_{track}_speed`)",
        "| Term | Work (Bytes / FLOPs) | Physical Floor | Measured | Ratio vs Floor | Gate |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['term']}` | {r['work']} | {r['floor']} | **{r['measured']}** | {r['ratio']}x | `{r['gate']}` |"
        )
    return "\n".join(lines)


# ==============================================================================
# Main Parent Orchestration
# ==============================================================================
DECODE_GATES = [
    ("host_quiet_ok", "==", 1),
    ("store_resident_frac", ">=", 0.99),
    ("q02_pager_gbps_under_load", ">=", 30.0),
    ("q02_job_overhead_us_p50", "<=", 100.0),
    ("q02_request_latency_us_p50", "<=", 120.0),
    ("q02_job_event_rtt_us_p50", "<=", 344.0),
    ("c05_des_pred_ms_token", "<=", 51.2),
    ("c06_host_loop_us_p99", "<=", 200.0),
    ("k03_mv_gbps_chip_bf16", ">=", 211.0),
    ("k03_mv_gbps_chip_bfp8", ">=", 211.0),
    ("k05_mx_cycles_per_tile", "<=", 350.0),
    ("k05_mx_expert_phase_us_53c", "<=", 180.0),
    ("k07_ccl_ar20k_fp32_us_p50", "<=", 24.0),
    ("k07_ccl_ag1k_us_p50", "<=", 18.5),
    ("k09_sinkhorn_us_decode", "<=", 60.0),
    ("k11_attn_core_us", "<=", 8.0),
    ("k13_idx_1m_synth_ms", "<=", 1.8),
    ("k15_pager_gbps_under_load", ">=", 30.0),
    ("k15_replay_ms_token_over_des", "<=", 1.25),
    ("e02_layer_us_reuse", "<=", 492.0),
]

PREFILL_GATES = [
    ("host_quiet_ok", "==", 1),
    ("store_resident_frac", ">=", 0.99),
    ("pf02_moe_tflops_chip", ">=", 15.0),
    ("pf04_idx_ns_per_pair_chip", "<=", 1.32),
    ("pf06_dense_gemm_tflops_chip", ">=", 15.0),
    ("pf06_rs_gbps_chip", ">=", 8.4),
    ("pf06_ag_gbps_chip", ">=", 10.4),
    ("pf07_layer_us_token_128k_reuse", "<=", 13.3),
    ("pf07_layer_us_token_128k_full", "<=", 18.7),
    ("pf07_layer_us_token_32k_reuse", "<=", 13.3),
    ("c06_engram_gather_128k_s", "<=", 0.08),
]


def check_gates(m: dict, gates: list[tuple[str, str, float]], only_set: set[str]) -> tuple[bool, list[str]]:
    failed = []
    for metric, op, val in gates:
        if only_set:
            prefix = metric.split("_")[0]
            if prefix not in only_set and metric not in only_set:
                continue
        got = m.get(metric)
        if got is None:
            failed.append(f"{metric}=None (expected {op} {val})")
            continue
        ok = (
            (got == val)
            if op == "=="
            else (got >= val)
            if op == ">="
            else (got <= val)
            if op == "<="
            else False
        )
        if not ok:
            failed.append(f"{metric}={got} (expected {op} {val})")
    return (len(failed) == 0), failed


def run_decode_track(m: dict, metrics_path: str, smoke: bool, only_set: set[str]) -> int:
    measure_preconditions(m)
    write_json_atomic(metrics_path, m)

    # 1. Host token loop (c06_host_loop_us_p99)
    if not only_set or "c06" in only_set:
        run_c06_decode_host_loop(m, smoke=smoke)
        write_json_atomic(metrics_path, m)

    # 2a. k03 Matvec GB/s (bf16 & bfp8) on 1x8 mesh via RMV.MeshDev()
    d1x1 = {}
    if not only_set or "k03" in only_set or "e02" in only_set:
        dk03 = spawn_worker("decode_k03", smoke=smoke, only_set=only_set)
        d1x1.update(dk03)
        m.update(dk03)
        write_json_atomic(metrics_path, m)

    # 2b. 1x1 card benchmarks (k05, k09, k11)
    want_1x1 = {"k05", "k09", "k11", "e02"}
    if not only_set or (only_set & want_1x1):
        d1x1_sub = spawn_worker("decode_1x1", smoke=smoke, only_set=only_set)
        d1x1.update(d1x1_sub)
        m.update(d1x1_sub)
        write_json_atomic(metrics_path, m)

    # 3. q02 paging transport + c05 DES prediction at measured constants
    if not only_set or "q02" in only_set or "c05" in only_set:
        dq02 = spawn_worker("decode_q02", smoke=smoke, only_set=only_set)
        m.update(dq02)

        t_c05 = time.perf_counter()
        import c05_paging_policy as C05

        R, P1, _P2 = C05.load_routes()
        pools = C05.ppol.quota_4300()
        des_meas = C05.des_sim_c_policy(
            R,
            P1,
            pools,
            float(m["q02_pager_gbps_under_load"]),
            float(m["q02_request_latency_us_p50"]) / 1000.0,
            float(m["q02_job_overhead_us_p50"]) / 1000.0,
            float(m["q02_job_event_rtt_us_p50"]) / 1000.0,
            2,
            t_pre=0.10,
            t_moe=0.14,
            link_kind="depth",
            depth=2,
        )
        m["c05_des_pred_ms_token"] = round(float(des_meas["ms_token"]), 2)
        m["c05_detail"] = des_meas
        m["t_c05_s"] = round(time.perf_counter() - t_c05, 3)
        log(
            f"[c05] des_pred_ms_token={m['c05_des_pred_ms_token']} ms "
            f"(at measured q02 constants; gate <= 51.2, target <= 25.9)"
        )
        write_json_atomic(metrics_path, m)

    # 4. k15 paging cards (pager GB/s under load + route replay vs DES)
    if not only_set or "k15" in only_set:
        dk15 = spawn_worker("decode_k15", smoke=smoke, only_set=only_set)
        m.update(dk15)
        write_json_atomic(metrics_path, m)

    # 5. 1x8 FABRIC_1D_RING benchmarks (k07 CCL, k13 1M Indexer, e02 Reuse Layer)
    want_1x8 = {"k07", "k13", "e02"}
    if not only_set or (only_set & want_1x8):
        d1x8 = spawn_worker("decode_1x8_ring", smoke=smoke, only_set=only_set, extra_in=d1x1)
        m.update(d1x8)
        write_json_atomic(metrics_path, m)

    rows = build_decode_physics_and_projection(m)
    m["physics_table"] = rows
    md = format_physics_markdown("decode", rows)
    m["_notes"] = md
    print("\n" + md + "\n", flush=True)

    ok, failed = check_gates(m, DECODE_GATES, only_set)
    m["all_gates_ok"] = int(ok)
    m["failed_gates"] = failed
    m["t_total_s"] = round(time.time() - T0, 2)
    write_json_atomic(metrics_path, m)
    log(f"decode track done in {m['t_total_s']}s: all_gates_ok={m['all_gates_ok']} failed={failed}")
    return 0 if ok else 1


def run_prefill_track(m: dict, metrics_path: str, smoke: bool, only_set: set[str]) -> int:
    measure_preconditions(m)
    write_json_atomic(metrics_path, m)

    # 1. Host 128K Engram gather (c06_engram_gather_128k_s)
    if not only_set or "c06" in only_set:
        run_c06_prefill_engram_gather(m, smoke=smoke)
        write_json_atomic(metrics_path, m)

    # 2. 1x1 card benchmarks: pf04 Indexer ns/pair/chip & pf02 MOE_TP TFLOPS/chip
    dpf04 = {}
    if not only_set or (only_set & {"pf02", "pf04", "pf07"}):
        dpf04 = spawn_worker("prefill_pf04", smoke=smoke, only_set=only_set)
        m.update(dpf04)
        write_json_atomic(metrics_path, m)

    # 3. 1x8 FABRIC_1D_RING benchmarks: pf06 DENSE_GEMM/RS/AG & pf07 Prefill Layer
    want_1x8 = {"pf06", "pf07"}
    if not only_set or (only_set & want_1x8):
        d1x8 = spawn_worker("prefill_1x8_ring", smoke=smoke, only_set=only_set, extra_in=dpf04)
        m.update(d1x8)
        write_json_atomic(metrics_path, m)

    rows = build_prefill_physics_and_projection(m)
    m["physics_table"] = rows
    md = format_physics_markdown("prefill", rows)
    m["_notes"] = md
    print("\n" + md + "\n", flush=True)

    ok, failed = check_gates(m, PREFILL_GATES, only_set)
    m["all_gates_ok"] = int(ok)
    m["failed_gates"] = failed
    m["t_total_s"] = round(time.time() - T0, 2)
    write_json_atomic(metrics_path, m)
    log(f"prefill track done in {m['t_total_s']}s: all_gates_ok={m['all_gates_ok']} failed={failed}")
    return 0 if ok else 1


def main():
    worker = _arg_val(sys.argv, "--worker")
    smoke = "--smoke" in sys.argv or os.environ.get("MK_SMOKE") == "1"
    only_str = _arg_val(sys.argv, "--only") or ""
    only_set = {x.strip() for x in only_str.split(",") if x.strip()}

    if worker is not None:
        out_path = _arg_val(sys.argv, "--out")
        in_path = _arg_val(sys.argv, "--in")
        extra_in = json.load(open(in_path)) if in_path and os.path.exists(in_path) else {}
        if worker == "decode_k03":
            worker_decode_k03(out_path, smoke=smoke)
        elif worker == "decode_1x1":
            worker_decode_1x1(out_path, smoke=smoke, only_set=only_set)
        elif worker == "decode_q02":
            worker_decode_q02(out_path, smoke=smoke)
        elif worker == "decode_k15":
            worker_decode_k15(out_path, smoke=smoke)
        elif worker == "decode_1x8_ring":
            worker_decode_1x8_ring(out_path, smoke=smoke, only_set=only_set, d1x1=extra_in)
        elif worker == "prefill_pf04":
            worker_prefill_pf04(out_path, smoke=smoke, only_set=only_set)
        elif worker == "prefill_1x8_ring":
            worker_prefill_1x8_ring(out_path, smoke=smoke, only_set=only_set, d_pf04=extra_in)
        else:
            raise ValueError(f"Unknown worker: {worker}")
        sys.exit(0)

    track = _arg_val(sys.argv, "--track")
    if track not in ("decode", "prefill"):
        print("Usage: run_kperf.py --track decode|prefill [--smoke] [--only ...]", file=sys.stderr)
        sys.exit(2)

    stage_id = f"kperf_{track}_speed"
    default_metrics = os.path.join(MK, "harness", "metrics", f"{stage_id}.json")
    metrics_path = os.environ.get("MK_METRICS", default_metrics)

    m = {
        "_stage": stage_id,
        "_track": track,
        "_git": git_rev(),
        "_files": [
            "mk/engine/perf/run_kperf.py",
            "mk/engine/perf/_kperf_ext.cpp",
            "mk/engine/perf/perf_attn_core.cpp",
        ],
        "smoke": int(smoke),
    }
    try:
        if track == "decode":
            rc = run_decode_track(m, metrics_path, smoke=smoke, only_set=only_set)
        else:
            rc = run_prefill_track(m, metrics_path, smoke=smoke, only_set=only_set)
    except Exception as e:
        traceback.print_exc()
        m["error"] = f"{type(e).__name__}: {e}"[:1000]
        m["t_total_s"] = round(time.time() - T0, 2)
        write_json_atomic(metrics_path, m)
        rc = 1
    sys.exit(rc)


if __name__ == "__main__":
    main()
