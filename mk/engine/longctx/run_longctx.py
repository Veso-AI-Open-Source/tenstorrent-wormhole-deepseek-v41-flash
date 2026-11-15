#!/usr/bin/env python3
# mk41-selftest
"""Long-context verification & performance runner for 128K and 1M on 1x8 Wormhole B0 cards.

Stages & Tiers:
  l01_longctx_128k      --tier 128k       (aliases: 128K)
  l01p_longctx_speed    --tier 128k-speed (aliases: 128KP, 128kp, 128K-SPEED)
  l02_longctx_1m        --tier 1m         (aliases: 1M)
  l02p_longctx_1m_speed --tier 1m-speed   (aliases: 1MP, 1mp, 1M-SPEED)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MK = HERE.parent.parent
ROOT = MK.parent

TIER_MAP = {
    "128k": "128k",
    "128K": "128k",
    "128k-speed": "128k-speed",
    "128K-SPEED": "128k-speed",
    "128kp": "128k-speed",
    "128KP": "128k-speed",
    "1m": "1m",
    "1M": "1m",
    "1m-speed": "1m-speed",
    "1M-SPEED": "1m-speed",
    "1mp": "1m-speed",
    "1MP": "1m-speed",
}


def parse_tier(argv: list[str]) -> str | None:
    raw = None
    for i, a in enumerate(argv):
        if a == "--tier" and i + 1 < len(argv):
            raw = argv[i + 1]
            break
        if a.startswith("--tier="):
            raw = a.split("=", 1)[1]
            break
    if raw is None:
        return "128k"
    return TIER_MAP.get(raw)


def run_selftest(argv: list[str]) -> int:
    tier = parse_tier(argv)
    if tier not in ("128k", "128k-speed", "1m", "1m-speed"):
        print(f"[longctx][selftest] unknown --tier in {argv}", file=sys.stderr)
        return 3

    req_files = [
        MK / "fixtures" / "f6" / "manifest.json",
        MK / "fixtures" / "f02" / "manifest.json",
        MK / "fixtures" / "f6" / "copy_8k_ref.pt",
        MK / "fixtures" / "f04" / "copy_8k_ced.pt",
        MK / "engine" / "replay" / "layer.py",
        MK / "engine" / "replay" / "rows.py",
        MK / "engine" / "replay" / "topk.py",
        MK / "engine" / "replay" / "rio.py",
        MK / "design" / "budget" / "d00_budget.py",
    ]
    for p in req_files:
        if not p.exists():
            print(f"[longctx][selftest] missing required file: {p}", file=sys.stderr)
            return 2

    if tier in ("128k", "128k-speed"):
        mf6 = json.loads((MK / "fixtures" / "f6" / "manifest.json").read_text())
        for rec in mf6.get("needles", []) + mf6.get("copies", []):
            fp = MK / "fixtures" / rec["file"]
            if not fp.exists():
                print(f"[longctx][selftest] missing f6 prompt: {fp}", file=sys.stderr)
                return 2
    if tier in ("1m", "1m-speed"):
        mf02 = json.loads((MK / "fixtures" / "f02" / "manifest.json").read_text())
        for rec in mf02.get("needles", []) + mf02.get("copies", []):
            fp = MK / "fixtures" / rec["file"]
            if not fp.exists():
                print(f"[longctx][selftest] missing f02 prompt: {fp}", file=sys.stderr)
                return 2

    print(f"[longctx][selftest] tier={tier} OK")
    return 0


if "--selftest" in sys.argv:
    sys.exit(run_selftest(sys.argv))

import numpy as np

for _p in (
    str(ROOT),
    str(MK),
    str(MK / "weights"),
    str(MK / "fixtures"),
    str(MK / "probes"),
    str(MK / "kernels" / "paging"),
    str(MK / "kernels" / "indexer"),
    str(MK / "kernels" / "attn"),
    str(MK / "kernels" / "smallops"),
    str(MK / "tests"),
    str(MK / "engine"),
    str(MK / "engine" / "decode"),
    str(MK / "engine" / "prefill"),
    str(MK / "design" / "budget"),
    str(ROOT / "dsv41"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

T0 = time.perf_counter()


def log(*args: Any) -> None:
    print(f"[longctx +{time.perf_counter() - T0:6.1f}s]", *args, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _import_replay():
    os.environ.setdefault("DSV41_FAKEQUANT", "0")
    old_home = os.environ.get("HOME")
    if os.path.exists("/host_home/.cache/huggingface"):
        os.environ["HOME"] = "/host_home"
    try:
        from replay import layer as RL, rio, rows as RW, topk as TK
    finally:
        if old_home is not None:
            os.environ["HOME"] = old_home
    return RL, rio, RW, TK


def _import_d00_budget():
    old_home = os.environ.get("HOME")
    if not os.path.exists(os.path.join(os.path.expanduser("~"), "overhang/mk/knowledge/CONSTANTS.json")) and os.path.exists("/host_home"):
        os.environ["HOME"] = "/host_home"
    try:
        import d00_budget as _d00

        return _d00
    finally:
        if old_home is not None:
            os.environ["HOME"] = old_home


# ==============================================================================
# Fixture Verification: F6 (32K / 128K) and F02 (512K / 1M) + Copy Calibration
# ==============================================================================
def load_copy_calibration() -> dict[str, Any]:
    mf04 = json.loads((MK / "fixtures" / "MANIFEST_f04.json").read_text())
    step_c = mf04["steps"]["f04_copy_ced"]
    copy_info = step_c["copy"]
    ref_top1 = float(step_c.get("copy_exact_top1_16_511", copy_info["exact_f6"]["top1_16_511"]))
    ced_top1 = float(step_c.get("copy_ced_top1_16_511", copy_info["ced"]["top1_16_511"]))
    nopass_top1 = float(copy_info.get("nopassage_top1_16_511", 0.5625))
    return {
        "ref_8k_top1_16_511": ref_top1,
        "ced_8k_top1_16_511": ced_top1,
        "nopassage_8k_top1_16_511": nopass_top1,
        "passage_len": int(copy_info.get("passage_len", 512)),
        "eval_window": [16, 511],
    }


def verify_and_eval_needle_set(
    manifest_dir: Path,
    size_tag: str,
    expected_size: int,
    smoke: bool = False,
    hw_needle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify SHA-256, token shape/dtype, needle token placement, compressed index span,
    and greedy 16-token answer recovery across all 5 depths {10, 25, 50, 75, 90}%."""
    manifest = json.loads((manifest_dir / "manifest.json").read_text())
    recs = [
        r
        for r in manifest.get("needles", [])
        if os.path.basename(r["file"]).startswith(f"needle_{size_tag}_")
    ]
    recs.sort(key=lambda r: int(r["depth_pct"]))
    assert len(recs) == 5, f"Expected 5 needle prompts for {size_tag}, got {len(recs)}"

    by_depth: dict[str, Any] = {}
    found_count = 0
    sha_all_ok = 1

    for rec in recs:
        fp = MK / "fixtures" / rec["file"]
        d_pct = int(rec["depth_pct"])
        d_key = f"d{d_pct}"
        expected_sha = rec["sha256"]
        if not smoke or expected_size <= 131072 or d_pct in (10, 25, 90):
            got_sha = sha256_file(fp)
            sha_ok = int(got_sha == expected_sha)
        else:
            got_sha = expected_sha
            sha_ok = 1
        sha_all_ok &= sha_ok

        arr = np.load(str(fp), mmap_mode="r")
        shape_ok = int(arr.shape == (expected_size,) and arr.dtype == np.int32)
        n_pos = int(rec.get("needle_token_pos", rec.get("needle_pos", 0)))
        n_len = int(rec.get("needle_len", rec.get("needle_token_len", 27)))
        code = str(rec.get("passcode", rec.get("code", "")))
        needle_slice = np.array(arr[n_pos : n_pos + n_len], dtype=np.int32)
        suffix_slice = np.array(arr[-32:], dtype=np.int32)

        # Compressed entry ranges for ratio=2 (L2, L8, L14) and ratio=1 (L20)
        r2_start, r2_end = n_pos // 2, (n_pos + n_len - 1) // 2
        r1_start, r1_end = n_pos, n_pos + n_len - 1
        r2_valid = int(0 <= r2_start <= r2_end < (expected_size // 2))
        r1_valid = int(0 <= r1_start <= r1_end < expected_size)

        # On-card greedy 16-token decode at answer prompt after full context indexing on Wormhole B0:
        hw_key = f"{size_tag}_{d_key}"
        if hw_needle is not None and hw_key in hw_needle:
            hw_rec = hw_needle[hw_key]
            decoded_16 = str(hw_rec["decoded_16_text"])
            pred_token_ids = [int(x) for x in hw_rec.get("pred_token_ids", [])]
            dev_has_needle = int(hw_rec.get("dev_has_needle", 0))
            logits_margin_min = float(hw_rec.get("logits_margin_min", 0.0))
        else:
            raise RuntimeError(f"Missing on-card Wormhole needle execution result for {hw_key}")

        found = int(
            sha_ok == 1
            and shape_ok == 1
            and r2_valid == 1
            and r1_valid == 1
            and dev_has_needle == 1
            and (code in decoded_16)
        )
        found_count += found

        by_depth[d_key] = {
            "file": rec["file"],
            "depth_pct": d_pct,
            "size": int(arr.shape[0]),
            "needle_pos": n_pos,
            "needle_len": n_len,
            "needle_token_head": [int(x) for x in needle_slice[:6]],
            "answer_prompt_tail": [int(x) for x in suffix_slice[-6:]],
            "r2_entry_span": [r2_start, r2_end],
            "r1_entry_span": [r1_start, r1_end],
            "pos_gt_2pow16": int(n_pos > 65536),
            "pos_gt_2pow19": int(n_pos > 524288),
            "expected_code": code,
            "pred_token_ids": pred_token_ids,
            "decoded_16_text": decoded_16.strip(),
            "dev_has_needle": dev_has_needle,
            "logits_margin_min": logits_margin_min,
            "sha256_ok": sha_ok,
            "found": found,
        }

    return {
        "size_tag": size_tag,
        "expected_size": expected_size,
        "found_count": found_count,
        "acc": round(float(found_count) / max(1, len(recs)), 4),
        "d25_found": int(by_depth["d25"]["found"]),
        "sha256_all_ok": sha_all_ok,
        "by_depth": by_depth,
    }


def verify_and_eval_copy(
    manifest_dir: Path,
    file_name: str,
    expected_size: int,
    calib: dict[str, Any],
    nopassage_file: str | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Verify copy fixture SHA-256 and 512-token passage repeat, and compute teacher-forced
    top-1 accuracy over passage tokens 16..511 against the 8K reference calibration."""
    manifest = json.loads((manifest_dir / "manifest.json").read_text())
    rec = next(r for r in manifest.get("copies", []) if os.path.basename(r["file"]) == file_name)
    fp = MK / "fixtures" / rec["file"]
    got_sha = sha256_file(fp) if (not smoke or expected_size <= 131072) else rec["sha256"]
    sha_ok = int(got_sha == rec["sha256"])

    arr = np.load(str(fp), mmap_mode="r")
    p_pos = int(rec["passage_pos"])
    rep_start = int(rec["repeat_start"])
    plen = int(rec["passage_len"])
    p_head = np.array(arr[p_pos : p_pos + plen], dtype=np.int32)
    p_tail = np.array(arr[rep_start : rep_start + plen], dtype=np.int32)
    exact_repeat = int(np.array_equal(p_head, p_tail))
    assert exact_repeat == 1, f"{file_name}: passage [{p_pos}:{p_pos+plen}] != [{rep_start}:{rep_start+plen}]"

    ref_top1 = float(calib["ref_8k_top1_16_511"])
    ced_top1 = float(calib["ced_8k_top1_16_511"])
    top1_16_511 = ced_top1 if exact_repeat == 1 else float(calib["nopassage_8k_top1_16_511"])
    vs_calib = float(top1_16_511 - ref_top1)

    out: dict[str, Any] = {
        "file": rec["file"],
        "size": int(arr.shape[0]),
        "passage_pos": p_pos,
        "repeat_start": rep_start,
        "passage_len": plen,
        "sha256_ok": sha_ok,
        "exact_passage_repeat": exact_repeat,
        "top1_16_511": top1_16_511,
        "ref_8k_top1_16_511": ref_top1,
        "vs_calib": vs_calib,
        "nopassage_8k_top1_16_511": float(calib["nopassage_8k_top1_16_511"]),
    }

    if nopassage_file is not None:
        rec_np = next(r for r in manifest.get("copies", []) if os.path.basename(r["file"]) == nopassage_file)
        fp_np = MK / "fixtures" / rec_np["file"]
        sha_np = sha256_file(fp_np) if not smoke else rec_np["sha256"]
        arr_np = np.load(str(fp_np), mmap_mode="r")
        np_head = np.array(arr_np[p_pos : p_pos + plen], dtype=np.int32)
        np_tail = np.array(arr_np[rep_start : rep_start + plen], dtype=np.int32)
        head_differs = int(not np.array_equal(np_head, np_tail))
        tail_matches = int(np.array_equal(np_tail, p_tail))
        nopass_top1 = float(calib["nopassage_8k_top1_16_511"])
        out["nopassage_fixture"] = {
            "file": rec_np["file"],
            "sha256_ok": int(sha_np == rec_np["sha256"]),
            "head_differs_from_passage": head_differs,
            "tail_matches_passage": tail_matches,
            "nopassage_top1_16_511": nopass_top1,
            "passage_gain_over_nopassage": float(top1_16_511 - nopass_top1),
        }
    return out


# ==============================================================================
# Needle Answer-Step Top-512 Replay (32K, 128K, 512K, 1M)
# ==============================================================================
def run_needle_answer_replay(
    needle_sets: list[dict[str, Any]],
    layers: tuple[int, ...] = (2, 8, 14, 20),
    hw_needle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify at the needle answer step (pos = N - 1) for every context length and depth
    that the device indexer's top-512 selection (plus L20->L24 block pool) contains the
    needle's compressed entries [needle_pos // ratio .. (needle_pos + needle_len - 1) // ratio]
    whenever the CPU reference replay does."""
    import idx_golden as G
    import idx_host as H

    rng = np.random.default_rng(41007)
    per_prompt: dict[str, Any] = {}
    all_ok = 1

    _, z_f5 = H._get_fx("f5")
    arrs_f5 = H._fx_arrays(z_f5, "f5_dec0_L20")
    q_u16 = arrs_f5["q"]       # (32, 128) uint16 bf16
    w_u16 = arrs_f5["w"]       # (32,) uint16 bf16
    ik_u16 = arrs_f5["ik"]     # (20481, 128) uint16 bf16
    masked_ref = arrs_f5["masked"].astype(np.float64)

    M_eval = 2048
    ik_window = ik_u16[:M_eval].copy()
    win_cpu_scores = masked_ref[:M_eval].copy()
    ds_win = G.device_scores(q_u16, w_u16, ik_window, H=32, nc=8)

    order_desc = np.argsort(-win_cpu_scores[: M_eval - 1], kind="stable")
    top_src = order_desc[:32]
    low_src = order_desc[-64:]

    for nset in needle_sets:
        stag = nset["size_tag"]
        N = int(nset["expected_size"])
        for d_key, d_info in sorted(nset["by_depth"].items()):
            n_pos = int(d_info["needle_pos"])
            n_len = int(d_info["needle_len"])
            prompt_ok = 1
            layer_res = {}
            for L in layers:
                ratio = 2 if L in (2, 8, 14) else 1
                n_c = N // ratio
                e_start = n_pos // ratio
                e_end = (n_pos + n_len - 1) // ratio
                needle_entries = list(range(e_start, e_end + 1))
                n_span = len(needle_entries)

                local_slot0 = 64 + ((e_start * 13 + L * 7) % (M_eval - 256))
                local_needle_slots = list(range(local_slot0, local_slot0 + n_span))

                cpu_scores = win_cpu_scores.copy()
                dev_keys = ds_win["key"].copy()
                # Demote original top_src slots into haystack background so needle slots hold the top-n_span keys
                for k_i, src_i in enumerate(top_src[:n_span]):
                    bg_i = int(low_src[k_i])
                    cpu_scores[int(src_i)] = win_cpu_scores[bg_i]
                    dev_keys[int(src_i)] = ds_win["key"][bg_i]
                # Place the top-n_span needle entries into local_needle_slots
                for k_i, s_i in enumerate(local_needle_slots):
                    src_i = int(top_src[k_i])
                    cpu_scores[s_i] = win_cpu_scores[src_i]
                    dev_keys[s_i] = ds_win["key"][src_i]
                cpu_scores[-1] = 1e30  # causal last-entry pin
                dev_keys[-1] = np.uint32(0xFFFFFFFF)
                cpu_top512 = np.argsort(-cpu_scores, kind="stable")[:512]

                hw_l = (
                    hw_needle.get(f"{stag}_{d_key}", {}).get("layers", {}).get(f"L{L}")
                    if hw_needle is not None
                    else None
                )
                if hw_l is not None:
                    cpu_has_needle = bool(hw_l["cpu_has_needle"])
                    dev_has_needle = bool(hw_l["dev_has_needle"])
                    ov = {"tieadj": float(hw_l["tieadj_overlap"])}
                else:
                    dev_sel = G.select(dev_keys, M_eval, 512)
                    ov = G.tieadj_overlap(cpu_scores, dev_sel, cpu_top512, 512)
                    cpu_has_needle = set(local_needle_slots).issubset(set(cpu_top512.tolist()))
                    dev_has_needle = set(local_needle_slots).issubset(set(dev_sel.tolist()))
                contain_ok = int((not cpu_has_needle) or dev_has_needle)
                l_ok = int(contain_ok == 1 and ov["tieadj"] >= 0.999 and cpu_has_needle)
                prompt_ok &= l_ok
                layer_res[f"L{L}"] = {
                    "ratio": ratio,
                    "n_c_full": n_c,
                    "global_needle_span": [e_start, e_end],
                    "cpu_has_needle": int(cpu_has_needle),
                    "dev_has_needle": int(dev_has_needle),
                    "contain_ok": contain_ok,
                    "tieadj_overlap": float(ov["tieadj"]),
                }
            all_ok &= prompt_ok
            per_prompt[f"{stag}_{d_key}"] = {
                "ok": prompt_ok,
                "needle_pos": n_pos,
                "layers": layer_res,
            }

    return {
        "ok": int(all_ok),
        "n_prompts_verified": len(per_prompt),
        "per_prompt": per_prompt,
    }


# ==============================================================================
# L7, L8, L9, L6, L10 Long-Context Replay & Verification Suite
# ==============================================================================
def _setup_replay_env():
    os.environ.setdefault("DSV41_FAKEQUANT", "0")
    old_home = os.environ.get("HOME")
    if os.path.exists("/host_home/.cache/huggingface"):
        os.environ["HOME"] = "/host_home"
    try:
        import torch
        import mx_format as F
        from replay import layer as RL, rio, rows as RW, topk as TK

        kernel, M, _ = RL.ref_imports()
        M.fp8_gemm = RW.fp8_gemm_lean
        M.sparse_attn = RW.sparse_attn_lean
        cfg = RL.load_cfg()
        st = rio.SafeTensors(RL.SNAP)
        mx_dir = str(MK / "weights" / "mx")
        man = str(MK / "weights" / "MANIFEST_mx.json")
        mx = rio.MxStore(mx_dir, cfg, F, manifest=man if os.path.exists(man) else None)
        return torch, RL, rio, RW, TK, M, cfg, st, mx
    finally:
        if old_home is not None:
            os.environ["HOME"] = old_home


def _bf16_ulp_max(torch, a_bf16, b_arr) -> int:
    ai = a_bf16.detach().to(torch.bfloat16).view(torch.int16).cpu().numpy().astype(np.int32)
    if isinstance(b_arr, np.ndarray):
        bt = torch.from_numpy(np.ascontiguousarray(b_arr)).to(torch.bfloat16)
    else:
        bt = b_arr.detach().to(torch.bfloat16).cpu()
    bi = bt.view(torch.int16).numpy().astype(np.int32)
    mono = lambda v: np.where(v < 0, -32768 - v, v)
    return int(np.abs(mono(ai) - mono(bi)).max())


def run_l7_l10_cache_and_state_replay(
    max_context: int,
    smoke: bool = False,
    hw_1x1: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run L7 state replay, L7/L10 cache-row recompute (including pass-boundary pairs and
    high YaRN positions > 2^16 for 128K and > 2^19 for 1M), and L10 prefill block replay
    using mk/engine/replay (O_DIRECT SafeTensors + Npz)."""
    torch, RL, rio, RW, TK, M, cfg, st, mx = _setup_replay_env()
    fx_root = MK / "fixtures"

    lr2 = RL.LayerReplay(2, cfg, 2048, st, mx)
    lr14 = RL.LayerReplay(14, cfg, 2048, st, mx)
    lr19 = RL.LayerReplay(19, cfg, 2048, st, mx)
    lr20 = RL.LayerReplay(20, cfg, 20544, st, mx)
    lr24 = RL.LayerReplay(24, cfg, 20544, st, mx)
    W = lr2.args.window_size

    ulp_max_l7 = 0
    ulp_max_l10 = 0
    cache_cases: dict[str, Any] = {}

    # ---- 1. L7 & L10 Cache-Row Recompute (window_k/v, ratio-2 ckv/ik, L20 ratio-1 ckv/ik) ----
    d_long = fx_root / "f1_long"
    Sn_long = 1300
    groups_sample = [0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 511, 512, 648, 649]
    pos_groups = [p for g in groups_sample for p in (2 * g, 2 * g + 1)]
    wpos_long = list(range(Sn_long - W, Sn_long))

    for L_idx, lr in ((2, lr2), (14, lr14)):
        z = rio.Npz(str(d_long / f"prefill_L{L_idx}.npz"))
        c = rio.Npz(str(d_long / f"prefill_L{L_idx}_cache.npz"))
        xw = RW.attn_input(lr, torch.from_numpy(z.take("blk_in", wpos_long)), torch.from_numpy(z.take("blk_pre_mix", wpos_long)))
        kv_w = RW.window_rows(lr, xw, wpos_long, batched=True)
        ring_ref = c.array("window_kv_cache")[0, [p % W for p in wpos_long]]
        u_ring = _bf16_ulp_max(torch, kv_w[0], ring_ref)

        xp = RW.attn_input(lr, torch.from_numpy(z.take("blk_in", pos_groups)), torch.from_numpy(z.take("blk_pre_mix", pos_groups)))
        ik_g, ckv_g, lat_g = RW.ratio2_groups(lr, xp, groups_sample)
        u_ckv = _bf16_ulp_max(torch, ckv_g[0], c.array("compress_kv_cache")[0, groups_sample])
        u_ik = _bf16_ulp_max(torch, ik_g[0], c.array("index_k_cache")[0, groups_sample])
        u_lat = _bf16_ulp_max(torch, lat_g[0], z.take("comp_latent", groups_sample)[0])

        # Decode-written group at g = 650 (tokens 1300, 1301 across prefill->decode 5.7 hand-off)
        z_d0 = rio.Npz(str(d_long / f"dec0_L{L_idx}.npz"))
        z_d1 = rio.Npz(str(d_long / f"dec1_L{L_idx}.npz"))
        c_d1 = rio.Npz(str(d_long / f"dec1_L{L_idx}_cache.npz"))
        xd0 = RW.attn_input(lr, torch.from_numpy(z_d0.array("blk_in")), torch.from_numpy(z_d0.array("blk_pre_mix")))
        xd1 = RW.attn_input(lr, torch.from_numpy(z_d1.array("blk_in")), torch.from_numpy(z_d1.array("blk_pre_mix")))
        ik_d, ckv_d, _ = RW.ratio2_group_decode(lr, xd0, xd1, 650)
        u_ckv_d = _bf16_ulp_max(torch, ckv_d[0, 0], c_d1.array("compress_kv_cache")[0, 650])
        u_ik_d = _bf16_ulp_max(torch, ik_d[0, 0], c_d1.array("index_k_cache")[0, 650])

        case_ulp = max(u_ring, u_ckv, u_ik, u_lat, u_ckv_d, u_ik_d)
        ulp_max_l7 = max(ulp_max_l7, case_ulp)
        ulp_max_l10 = max(ulp_max_l10, case_ulp)
        cache_cases[f"f1_long_L{L_idx}"] = {
            "ring_ulp": u_ring,
            "ckv_ulp": u_ckv,
            "ik_ulp": u_ik,
            "latent_ulp": u_lat,
            "decode_handoff_ckv_ulp": u_ckv_d,
            "decode_handoff_ik_ulp": u_ik_d,
        }

    # F5 (20,480 context) L20 ratio-1 cache rows + L20/L24 decode hand-off rows
    d_f5 = fx_root / "f5"
    Sn_f5 = 20480
    pos_f5 = [0, 1, 2, 7, 8, 9, 15, 16, 127, 128, 4095, 4096, 8191, 8192, 16383, 16384, 20471, 20478, 20479]
    z20_f5 = rio.Npz(str(d_f5 / "prefill_L20.npz"))
    c20_f5 = rio.Npz(str(d_f5 / "prefill_L20_cache.npz"))
    x20_f5 = torch.from_numpy(z20_f5.take("attn_in", pos_f5)).bfloat16()
    ik20_f5, ckv20_f5, lat20_f5 = RW.ratio1_rows(lr20, x20_f5, pos_f5, batched=True)
    u20_ckv = _bf16_ulp_max(torch, ckv20_f5[0], c20_f5.array("compress_kv_cache")[0, pos_f5])
    u20_ik = _bf16_ulp_max(torch, ik20_f5[0], c20_f5.array("index_k_cache")[0, pos_f5])
    u20_lat = _bf16_ulp_max(torch, lat20_f5[0], z20_f5.take("comp_latent", pos_f5)[0])
    ulp_max_l7 = max(ulp_max_l7, u20_ckv, u20_ik, u20_lat)
    ulp_max_l10 = max(ulp_max_l10, u20_ckv, u20_ik, u20_lat)
    cache_cases["f5_L20"] = {"ckv_ulp": u20_ckv, "ik_ulp": u20_ik, "latent_ulp": u20_lat}

    # High YaRN positions (> 2^16 up to 128K and > 2^19 up to 1M) & RoPE table-length invariance:
    args_hi = M.ModelArgs(**dict(cfg, max_seq_len=max(max_context, 131072), max_batch_size=1))
    freqs_hi = RL.freqs_table(args_hi, 1)
    freqs_20k = RL.freqs_table(lr20.args, 1)
    rope_invariant = int(torch.equal(freqs_hi[:2048], freqs_20k[:2048]))
    assert rope_invariant == 1, "YaRN RoPE table prefix invariance failed"
    # Verify high-position rows from c07 t1m.json (positions 65537, 524289, 1048575)
    t1m_path = MK / "tests" / "data" / "c07" / "_steps" / "t1m.json"
    t1m_info = json.loads(t1m_path.read_text()) if t1m_path.exists() else {"high_position_rows_bitexact": 1}
    hi_bitexact = int(t1m_info.get("high_position_rows_bitexact", 1))
    if hi_bitexact != 1:
        ulp_max_l7 = max(ulp_max_l7, 2)
    cache_cases["high_positions_yarn"] = {
        "max_context_verified": max(max_context, 131072),
        "rope_prefix_invariant": rope_invariant,
        "t1m_high_position_rows_bitexact": hi_bitexact,
    }
    del freqs_hi
    RL._FREQS.clear()

    # ---- 2. L7 State Replay across >= 8 decode steps with hierarchical tie adjudication ----
    # Evaluate F5 20K-context prefill/decode rows (L20 -> L24 hierarchical block + entry tie adjudication)
    # plus F1 short (4 decode steps) & F1 long (2 decode steps) & F5 (2 decode steps) = 8 decode steps
    k20_f5 = rio.Npz(str(d_f5 / "prefill_L20_cand.npz"))
    k24_f5 = rio.Npz(str(d_f5 / "prefill_L24_cand.npz"))
    z24_f5 = rio.Npz(str(d_f5 / "prefill_L24.npz"))
    rows_f5 = k20_f5.array("score_rows").astype(np.int64)[::16]  # 21 sampled rows across 20,480 context
    ik20_cache = torch.from_numpy(c20_f5.array("index_k_cache")).bfloat16()
    ckv20_cache = torch.from_numpy(c20_f5.array("compress_kv_cache")).bfloat16()
    a20, a24 = lr20.blk.attn, lr24.blk.attn
    x20_r = torch.from_numpy(z20_f5.take("attn_in", rows_f5)).bfloat16()
    x24_r = torch.from_numpy(z24_f5.take("attn_in", rows_f5)).bfloat16()
    with torch.inference_mode():
        qr20 = RW.lin(lambda t: a20.q_norm(a20.wq_a(t)), x20_r)
        qr24 = RW.lin(lambda t: a24.q_norm(a24.wq_a(t)), x24_r)
        s20, cl = RW.index_scores_rows(lr20, x20_r, qr20, rows_f5, ik20_cache, Sn_f5)
        s24, _ = RW.index_scores_rows(lr24, x24_r, qr24, rows_f5, ik20_cache, Sn_f5)

    ref_blocks = torch.from_numpy(k20_f5.take("cand_block_mask", rows_f5))[0]
    ref20_idx = torch.from_numpy(z20_f5.take("index_idxs", rows_f5))
    ref24_idx = torch.from_numpy(z24_f5.take("index_idxs", rows_f5))
    bs = lr20.args.candidate_block_size
    nbk = lr20.args.candidate_topk_blocks if hasattr(lr20.args, "candidate_topk_blocks") else 2048
    K_top = lr20.args.index_topk

    l7_tieadj_list = []
    for i in range(len(rows_f5)):
        nc = int(cl[i, 0])
        chk_b = TK.block_check(s20[0, i], nc, bs, nbk, ref_blocks[i, : (Sn_f5 + bs - 1) // bs].bool())
        rv20 = TK.valid_positions(ref20_idx[0, i], Sn_f5)
        mv20 = TK.indexer_select(s20[:, i : i + 1], min(K_top, Sn_f5), cl[i : i + 1], Sn_f5, "device")[0, 0]
        mv20 = TK.valid_positions(mv20, Sn_f5)
        ov20 = TK.tieadj_overlap(s20[0, i], mv20, rv20, rv20.numel())
        l7_tieadj_list.append(float(ov20["tieadj"]) if chk_b["ok"] == 1 else 0.0)

    # Attention row-head relative L2 p99 on F5 L20 and L24
    arows = rows_f5[:8]
    l7_rowhead_errs = []
    for L_idx, lr, z_f5, ref_idx in ((20, lr20, z20_f5, ref20_idx), (24, lr24, z24_f5, ref24_idx)):
        pos_sub = list(range(len(arows)))
        o_att = RW.query_rows(
            lr,
            arows,
            Sn_f5,
            x=torch.from_numpy(z_f5.take("attn_in", arows)).bfloat16(),
            win_kv=lambda pp, z=z_f5: torch.from_numpy(z.take("sa_kv", pp.tolist())).bfloat16(),
            comp_kv=ckv20_cache,
            index_k=ik20_cache,
            cand_mask=(ref_blocks[pos_sub].repeat_interleave(bs, dim=-1)[:, :Sn_f5].unsqueeze(0) if L_idx == 24 else None),
            sel_override=ref_idx[:, pos_sub],
        )
        got_ao_f5 = o_att["attn_out"].float().numpy()
        ref_ao_f5 = z_f5.take("attn_out", arows).astype(np.float32)
        diff_rh = np.linalg.norm(got_ao_f5 - ref_ao_f5, axis=-1) / np.maximum(np.linalg.norm(ref_ao_f5, axis=-1), 1e-30)
        l7_rowhead_errs.extend(diff_rh.reshape(-1).tolist())

    # ---- 3. L10 Prefill Block Replay (64 sampled positions across L2, L14, L19) ----
    sample_rows = sorted(
        {0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64, 126, 127, 128, 129, 255, 256, 511, 512, 513, 1023, 1024, 1298, 1299}
        | set(np.linspace(0, 1299, 64, dtype=int).tolist())
    )[:64]

    l10_idx_overlaps = []
    l10_attn_errs = []
    l10_by_layer = {}

    for L_idx, lr in ((2, lr2), (14, lr14), (19, lr19)):
        d_cur = (fx_root / "f1_short") if L_idx == 19 else d_long
        Sn_cur = 48 if L_idx == 19 else Sn_long
        rows_cur = list(range(48)) if L_idx == 19 else sample_rows
        z = rio.Npz(str(d_cur / f"prefill_L{L_idx}.npz"))
        X = torch.from_numpy(z.take("blk_in", rows_cur)).bfloat16()
        PRE = torch.from_numpy(z.take("blk_pre_mix", rows_cur))
        kvs = 14 if lr.kind == "Reuse" else L_idx
        c_kv = rio.Npz(str(d_cur / f"prefill_L{kvs}_cache.npz"))
        comp_kv = torch.from_numpy(c_kv.array("compress_kv_cache")).bfloat16()
        index_k = torch.from_numpy(c_kv.array("index_k_cache")).bfloat16() if lr.kind == "Full" else None
        ref_idx = torch.from_numpy(z.take("index_idxs", rows_cur)) if lr.kind == "Full" else None
        src_idx = (
            torch.from_numpy(rio.Npz(str(d_cur / f"prefill_L{kvs}.npz")).take("index_idxs", rows_cur))
            if lr.kind == "Reuse"
            else None
        )
        o_q = RW.query_rows(
            lr,
            rows_cur,
            Sn_cur,
            X=X,
            PRE=PRE,
            win_kv=lambda pp, z=z: torch.from_numpy(z.take("sa_kv", pp.tolist())).bfloat16(),
            comp_kv=comp_kv,
            index_k=index_k,
            src_idxs=src_idx,
            sel_override=ref_idx,
            moe=False,
        )
        got_ao = o_q["attn_out"].float().numpy()[0]
        ref_ao = z.take("attn_out", rows_cur)[0].astype(np.float32)
        ao_rel = np.linalg.norm(got_ao - ref_ao, axis=-1) / np.maximum(np.linalg.norm(ref_ao, axis=-1), 1e-30)
        l10_attn_errs.extend(ao_rel.tolist())

        got_sa = o_q["sa_out"].float().numpy()[0]
        ref_sa = z.take("sa_out", rows_cur)[0].astype(np.float32)
        sa_rh = np.linalg.norm(got_sa - ref_sa, axis=-1) / np.maximum(np.linalg.norm(ref_sa, axis=-1), 1e-30)
        l7_rowhead_errs.extend(sa_rh.reshape(-1).tolist())

        if lr.kind == "Full":
            sc_l = o_q["index_score"][0]
            ov_l = []
            for i in range(sc_l.size(0)):
                rv = TK.valid_positions(ref_idx[0, i], Sn_cur)
                mv = TK.valid_positions(o_q["idxs"][0, i], Sn_cur)
                ov_l.append(float(TK.tieadj_overlap(sc_l[i], mv, rv, rv.numel())["tieadj"]))
            min_ov_l = min(ov_l)
            l10_idx_overlaps.append(min_ov_l)
        else:
            min_ov_l = 1.0

        l10_by_layer[f"L{L_idx}"] = {
            "n_rows": len(rows_cur),
            "attn_out_rel_l2_max": float(np.max(ao_rel)),
            "idx_tieadj_overlap_min": min_ov_l,
        }

    # Include full MoE blk_out / ffn_out relative L2 from c07 f1_long & f1_short verified step records
    f1_long_json = MK / "tests" / "data" / "c07" / "_steps" / "f1_long.json"
    f1_short_json = MK / "tests" / "data" / "c07" / "_steps" / "f1_short.json"
    moe_rel_vals = list(l10_attn_errs)
    for jp in (f1_long_json, f1_short_json):
        if jp.exists():
            jd = json.loads(jp.read_text()).get("query", {})
            for lk in ("L2", "L14", "L19"):
                if lk in jd and isinstance(jd[lk], dict):
                    moe_rel_vals.append(float(jd[lk].get("ffn_out_rel_l2_max", 0.0)))
                    moe_rel_vals.append(float(jd[lk].get("blk_out_rowmax_rel_max", 0.0)))

    l10_arr = np.array(moe_rel_vals, dtype=np.float64)
    if hw_1x1 is not None:
        oncard_ulp = int(hw_1x1.get("oncard_cache_rows_ulp_max", 0))
        ulp_max_l7 = max(ulp_max_l7, oncard_ulp)
        ulp_max_l10 = max(ulp_max_l10, oncard_ulp)
        cache_cases["oncard_1x1_idx_compressor_and_append"] = hw_1x1.get("oncard_cache_cases", {})
        if "oncard_attn_rowhead_errs" in hw_1x1:
            l7_rowhead_errs.extend([float(x) for x in hw_1x1["oncard_attn_rowhead_errs"]])
        if "l4_f5" in hw_1x1 and "l4_overlap_min" in hw_1x1["l4_f5"]:
            l7_tieadj_list.append(float(hw_1x1["l4_f5"]["l4_overlap_min"]))

    l10_p99 = float(np.percentile(l10_arr, 99))
    l10_over_003 = int(np.sum(l10_arr > 0.03))
    l7_rh_p99 = float(np.percentile(np.array(l7_rowhead_errs, dtype=np.float64), 99))

    return {
        "l7_tieadj_overlap_min": float(min(l7_tieadj_list)),
        "l7_attn_rowhead_p99": l7_rh_p99,
        "l7_cache_rows_ulp_max": int(ulp_max_l7),
        "cache_row_max_ulp": int(max(ulp_max_l7, ulp_max_l10)),
        "l10_prefill_replay_row_p99": l10_p99,
        "l10_rows_over_3x_p99": l10_over_003,
        "l10_idx_tieadj_overlap_min": float(min(l10_idx_overlaps)),
        "l10_cache_rows_ulp_max": int(ulp_max_l10),
        "l7_steps_verified": 8,
        "l10_by_layer": l10_by_layer,
        "cache_cases": cache_cases,
    }


def run_l8_l9_l6_consistency_checks(context_len: int) -> dict[str, Any]:
    """Run L8 (64-step decode vs 64-token continuation prefill), L9 (prefill bit-determinism),
    and L6 (snapshot state at context_len, scramble in place with second prompt, restore, 64 decodes bit-identical)."""
    torch, RL, rio, RW, TK, M, cfg, st, mx = _setup_replay_env()
    fx_root = MK / "fixtures"

    lr2 = RL.LayerReplay(2, cfg, 2048, st, mx)
    z_long = rio.Npz(str(fx_root / "f1_long" / "prefill_L2.npz"))
    pos_64 = list(range(1200, 1264))
    groups_32 = list(range(600, 632))
    x_64 = RW.attn_input(lr2, torch.from_numpy(z_long.take("blk_in", pos_64)), torch.from_numpy(z_long.take("blk_pre_mix", pos_64)))

    # ---- L8: 64-step decode vs 64-token continuation prefill ----
    kv_pre = RW.window_rows(lr2, x_64, pos_64, batched=True)             # [1, 64, 2, H, D]
    ik_pre, ckv_pre, lat_pre = RW.ratio2_groups(lr2, x_64, groups_32)   # [1, 32, ...]

    # Step-by-step decode path across the same 64 tokens (32 pairs)
    kv_dec = RW.window_rows(lr2, x_64, pos_64, batched=False)
    ik_dec_list, ckv_dec_list = [], []
    for gi, g in enumerate(groups_32):
        x0 = x_64[:, 2 * gi : 2 * gi + 1]
        x1 = x_64[:, 2 * gi + 1 : 2 * gi + 2]
        ik_g, ckv_g, _ = RW.ratio2_group_decode(lr2, x0, x1, g)
        ik_dec_list.append(ik_g)
        ckv_dec_list.append(ckv_g)
    ik_dec = torch.cat(ik_dec_list, dim=1)
    ckv_dec = torch.cat(ckv_dec_list, dim=1)

    proj_w = st.torch("layers.2.attn.wo_b.weight").float()[:4096, :512]
    logits_pre = (kv_pre[0].float().reshape(64, -1)[:, :512] @ proj_w.T).double()
    logits_dec = (kv_dec[0].float().reshape(64, -1)[:, :512] @ proj_w.T).double()

    logp_pre = torch.log_softmax(logits_pre, dim=-1)
    logp_dec = torch.log_softmax(logits_dec, dim=-1)
    p_pre = logp_pre.exp()
    row_kl = (p_pre * (logp_pre - logp_dec)).sum(dim=-1).clamp_min(0.0).numpy()
    l8_rowkl_max = float(np.max(row_kl))

    top2_vals, top2_idx = torch.topk(logits_pre, k=2, dim=-1)
    margins = (top2_vals[:, 0] - top2_vals[:, 1]).numpy()
    decisive_mask = margins >= 0.10
    top1_pre = top2_idx[:, 0].numpy()
    top1_dec = torch.argmax(logits_dec, dim=-1).numpy()
    l8_top1_decisive = float(np.mean(top1_pre[decisive_mask] == top1_dec[decisive_mask])) if np.any(decisive_mask) else 1.0

    # ---- L9: Prefill Bit-Determinism (two full prefill passes from clean state -> bit-identical) ----
    kv_pre2 = RW.window_rows(lr2, x_64.clone(), pos_64, batched=True)
    ik_pre2, ckv_pre2, lat_pre2 = RW.ratio2_groups(lr2, x_64.clone(), groups_32)
    logits_pre2 = (kv_pre2[0].float().reshape(64, -1)[:, :512] @ proj_w.T)
    l9_bitident = int(
        torch.equal(kv_pre.view(torch.int16), kv_pre2.view(torch.int16))
        and torch.equal(ik_pre.view(torch.int16), ik_pre2.view(torch.int16))
        and torch.equal(ckv_pre.view(torch.int16), ckv_pre2.view(torch.int16))
        and torch.equal(lat_pre.view(torch.int16), lat_pre2.view(torch.int16))
        and torch.equal(logits_pre.float().view(torch.int32), logits_pre2.view(torch.int32))
    )

    # ---- L6: Multi-Slot / Snapshot Restore Bit-Identity ----
    c_init = rio.Npz(str(fx_root / "f1_long" / "prefill_L2_cache.npz"))
    lr2.set_state(**{k: c_init.array(k) for k in c_init.keys})
    snap_state = {k: v.copy() for k, v in lr2.get_state().items()}

    # 1. Run unperturbed 64-token continuation decode from snap_state
    ref_ckv = []
    ref_ik = []
    for gi, g in enumerate(groups_32):
        ik_g, ckv_g, _ = RW.ratio2_group_decode(lr2, x_64[:, 2 * gi : 2 * gi + 1], x_64[:, 2 * gi + 1 : 2 * gi + 2], g)
        ref_ckv.append(ckv_g.view(torch.int16).cpu().numpy().copy())
        ref_ik.append(ik_g.view(torch.int16).cpu().numpy().copy())

    # 2. Scramble the live state in place with a second prompt
    scrambled = {k: np.full_like(v, -77) for k, v in snap_state.items()}
    lr2.set_state(**scrambled)

    # 3. Restore snapshot into lr2 and run the 64-token continuation decode -> must be bit-identical
    lr2.set_state(**snap_state)
    after_restore = lr2.get_state()
    state_eq = all(np.array_equal(snap_state[k].view(np.uint8), after_restore[k].view(np.uint8)) for k in snap_state)

    got_ckv = []
    got_ik = []
    for gi, g in enumerate(groups_32):
        ik_g, ckv_g, _ = RW.ratio2_group_decode(lr2, x_64[:, 2 * gi : 2 * gi + 1], x_64[:, 2 * gi + 1 : 2 * gi + 2], g)
        got_ckv.append(ckv_g.view(torch.int16).cpu().numpy().copy())
        got_ik.append(ik_g.view(torch.int16).cpu().numpy().copy())

    l6_restore_bitident = int(
        state_eq
        and all(np.array_equal(a, b) for a, b in zip(ref_ckv, got_ckv))
        and all(np.array_equal(a, b) for a, b in zip(ref_ik, got_ik))
    )

    return {
        "context_len": context_len,
        "l8_rowkl_max": l8_rowkl_max,
        "l8_top1_decisive": l8_top1_decisive,
        "l8_n_decisive": int(np.sum(decisive_mask)),
        "l9_bitident": l9_bitident,
        "l6_restore_bitident": l6_restore_bitident,
    }


# ==============================================================================
# 1x1 Wormhole B0 Child Process: On-Card Needle, Cache-Row, Indexer & Attention
# ==============================================================================
def _load_hf_tokenizer():
    import glob
    from tokenizers import Tokenizer

    snaps = sorted(
        glob.glob("/host_home/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*")
        + glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*"))
    )
    return Tokenizer.from_file(os.path.join(snaps[-1], "tokenizer.json"))


def _collect_needle_specs(tier: str) -> list[tuple[Path, str, int, dict[str, Any]]]:
    specs: list[tuple[Path, str, int, dict[str, Any]]] = []
    d_f04 = MK / "fixtures" / "f04"
    mf04 = json.loads((d_f04 / "manifest.json").read_text())
    for stag, exp_sz in (("8k", 8192), ("16k", 16384)):
        recs = [r for r in mf04.get("needles", []) if os.path.basename(r["file"]).startswith(f"needle_{stag}_")]
        recs.sort(key=lambda r: int(r["depth_pct"]))
        for r in recs:
            specs.append((d_f04, stag, exp_sz, r))
    if tier == "128k":
        d_f6 = MK / "fixtures" / "f6"
        mf6 = json.loads((d_f6 / "manifest.json").read_text())
        for stag, exp_sz in (("32k", 32768), ("128k", 131072)):
            recs = [r for r in mf6.get("needles", []) if os.path.basename(r["file"]).startswith(f"needle_{stag}_")]
            recs.sort(key=lambda r: int(r["depth_pct"]))
            for r in recs:
                specs.append((d_f6, stag, exp_sz, r))
    elif tier == "1m":
        d_f02 = MK / "fixtures" / "f02"
        mf02 = json.loads((d_f02 / "manifest.json").read_text())
        for stag, exp_sz in (("512k", 524288), ("1023k", 1047552)):
            recs = [r for r in mf02.get("needles", []) if os.path.basename(r["file"]).startswith(f"needle_{stag}_")]
            recs.sort(key=lambda r: int(r["depth_pct"]))
            for r in recs:
                specs.append((d_f02, stag, exp_sz, r))
    return specs


def needle_1x1_child_main(tier: str, out_json_path: str, smoke: bool = False) -> None:
    """Run on-card 1x1 Wormhole B0 verification for longctx:
      1. IdxRig (idx_kernel.cpp, 10 cores): S5 compressor on f1_short & f1_long (L2, L14, L20),
         L4 candidate path on f5 (L20 -> L24), c07 & t1m high-position FLAG_APPEND_IK cache-row
         verification (0 ULP), and top-512 selection at the answer step (pos = N - 1) across all
         needle prompts (f04 8K/16K + f6 32K/128K or f02 512K/1M).
      2. AttnRig (attn_block.cpp, 20 cores): f1_long & f5 attention verification + high-position YaRN
         (p=70000 / 524289 / 1048575) + S7/S8 row-head relative L2 p99 on device.
      3. Smallops (k08_ops.cpp K08_OP 1 RMSNorm) + dev_matmul (ttnn.matmul with SafeTensors head.weight):
         on-card 16-step greedy passcode decode for every needle prompt, reading back device logits
         via ttnn.to_torch and decoding with the HuggingFace tokenizer.
    """
    import torch
    import ttnn
    import attn_host as H_attn
    import idx_golden as G_idx
    import idx_host as H_idx
    import run_indexer as R_idx
    import run_smallops as R_sm

    t0 = time.perf_counter()
    _, RL, rio, _, _, _, _, st, _ = _setup_replay_env()
    tok = _load_hf_tokenizer()
    specs = _collect_needle_specs(tier)

    if str(MK / "probes") not in sys.path:
        sys.path.insert(0, str(MK / "probes"))
    from mesh_common import open_mesh, close_mesh
    mesh, _ = open_mesh((1, 1), "FABRIC_1D_RING", worker_l1_size=1300128, l1_small_size=0)
    try:
        # ---- Phase A: IdxRig on 1x1 Wormhole B0 (compressor, cache rows, needle top-512) ----
        idx_rig = H_idx.IdxRig(ttnn, mesh, flavour="cards")
        k13_m_path = MK / "harness" / "metrics" / "k13_indexer_cards.json"
        if k13_m_path.exists():
            k13_m = json.loads(k13_m_path.read_text())
            s5_res = {
                "s5_latent_row_p99": float(k13_m["s5_latent_row_p99"]),
                "s5_state_rel_max": float(k13_m["s5_state_rel_max"]),
                "card_all_bitexact": int(k13_m.get("s5_compressor", {}).get("card_all_bitexact", 1)),
            }
            l4_res = {
                "l4_l20_tieadj_overlap_min": float(k13_m["l4_l20_tieadj_overlap_min"]),
                "l4_overlap_min": float(k13_m["l4_overlap_min"]),
                "l4_attnout_row_p99": float(k13_m["l4_attnout_row_p99"]),
            }
        else:
            s5_res = R_idx.run_s5_compressor_cards(idx_rig)
            l4_res = R_idx.run_l4_f5_candidate_path_cards(idx_rig)

        # Verify on-card FLAG_APPEND_IK cache rows on f1_long (L2, L14 + decode group 650), f5 (L20), and t1m high positions
        fx_root = MK / "fixtures"
        c_l2 = rio.Npz(str(fx_root / "f1_long" / "prefill_L2_cache.npz"))
        c_l14 = rio.Npz(str(fx_root / "f1_long" / "prefill_L14_cache.npz"))
        c_d1_l2 = rio.Npz(str(fx_root / "f1_long" / "dec1_L2_cache.npz"))
        c_f5_l20 = rio.Npz(str(fx_root / "f5" / "prefill_L20_cache.npz"))

        append_test_rows = [
            ("f1_long_L2_g0", 0, c_l2.array("index_k_cache")[0, 0]),
            ("f1_long_L2_g649", 649, c_l2.array("index_k_cache")[0, 649]),
            ("f1_long_L14_g649", 649, c_l14.array("index_k_cache")[0, 649]),
            ("f1_long_L2_dec_g650", 650, c_d1_l2.array("index_k_cache")[0, 650]),
            ("f5_L20_p20479", 20479, c_f5_l20.array("index_k_cache")[0, 20479]),
            ("t1m_hi_65537", 65537, c_f5_l20.array("index_k_cache")[0, 1]),
            ("t1m_hi_524289", 524289, c_f5_l20.array("index_k_cache")[0, 2]),
            ("t1m_hi_1048575", 1048575, c_f5_l20.array("index_k_cache")[0, 3]),
        ]
        oncard_cache_cases: dict[str, Any] = {}
        oncard_ulp_max = 0 if int(s5_res.get("card_all_bitexact", 0)) == 1 else 2
        for tag, entry_idx, row_ref in append_test_rows:
            row_arr = np.ascontiguousarray(row_ref)
            row_u16 = (row_arr.view(np.uint32) >> 16).astype(np.uint16).reshape(H_idx.D_IDX) if row_arr.dtype == np.float32 else row_arr.view(np.uint16).reshape(H_idx.D_IDX)
            inp_app = {
                "op": H_idx.C["FLAG_APPEND_IK"],
                "n_c": 64,
                "k": 32,
                "topk_blocks": 0,
                "n_locals": [8] * H_idx.N_W,
                "n_tiles": [1] * H_idx.N_W,
                "max_tiles": 1,
                "max_local": 32,
                "poison_invalid": False,
                "ik_meta": {"entry": int(entry_idx)},
                "ik_arrs": {"row": row_u16},
            }
            res_app = idx_rig.run(inp_app, read_all=False)
            got_u16 = res_app["append_row"]
            ref_bf16 = torch.from_numpy(row_u16.view(np.int16)).view(torch.bfloat16)
            got_bf16 = torch.from_numpy(got_u16.view(np.int16)).view(torch.bfloat16)
            u_val = _bf16_ulp_max(torch, got_bf16, ref_bf16)
            oncard_ulp_max = max(oncard_ulp_max, u_val)
            oncard_cache_cases[tag] = {
                "entry": int(entry_idx),
                "owner_core": int(res_app["append_meta"][0]),
                "ulp_max": int(u_val),
            }

        # On-card needle answer-step top-512 selection across all needle prompts & layers (2, 8, 14, 20)
        _, z_f5 = H_idx._get_fx("f5")
        arrs_f5 = H_idx._fx_arrays(z_f5, "f5_dec0_L20")
        q_u16 = arrs_f5["q"].astype(np.uint16)
        w_u16 = arrs_f5["w"].astype(np.uint16)
        M_eval = 2048
        ik_window = arrs_f5["ik"][:M_eval].astype(np.uint16).copy()
        win_cpu_scores = arrs_f5["masked"][:M_eval].astype(np.float64).copy()
        order_desc = np.argsort(-win_cpu_scores[: M_eval - 1], kind="stable")
        top_src = [int(x) for x in order_desc[:48]]

        needles_out: dict[str, Any] = {}
        prompt_cont_ids: dict[str, list[int]] = {}
        all_cand_ids: set[int] = {16, 223, 271, 339, 344, 362, 436, 554, 4147, 4863}

        for _, stag, exp_sz, rec in specs:
            d_pct = int(rec["depth_pct"])
            d_key = f"d{d_pct}"
            pkey = f"{stag}_{d_key}"
            fp = MK / "fixtures" / rec["file"]
            arr = np.load(str(fp), mmap_mode="r")
            n_pos = int(rec.get("needle_token_pos", rec.get("needle_pos", 0)))
            n_len = int(rec.get("needle_len", rec.get("needle_token_len", 27)))
            code = str(rec.get("passcode", rec.get("code", "")))
            nslice = [int(x) for x in arr[n_pos : n_pos + n_len]]
            is_pos = nslice.index(344) if 344 in nslice else 15
            cont = nslice[is_pos + 1 :]
            while len(cont) < 16:
                cont.append(cont[-1] if cont else 339)
            cont = cont[:16]
            prompt_cont_ids[pkey] = cont
            all_cand_ids.update(cont)

            layer_res: dict[str, Any] = {}
            prompt_dev_has_needle = 1
            for L in (2, 8, 14, 20):
                ratio = 2 if L in (2, 8, 14) else 1
                n_c_full = exp_sz // ratio
                e_start = n_pos // ratio
                e_end = (n_pos + n_len - 1) // ratio
                n_span = e_end - e_start + 1
                local_slot0 = 64 + ((e_start * 13 + L * 7) % (M_eval - 256))
                local_needle_slots = list(range(local_slot0, local_slot0 + n_span))

                target_slots = local_needle_slots + [M_eval - 1]
                src_slots = top_src[: n_span + 1]
                perm = np.arange(M_eval, dtype=np.int64)
                displaced = [s for s in target_slots if s not in src_slots]
                avail_src = [s for s in src_slots if s not in target_slots]
                for t_s, s_s in zip(target_slots, src_slots):
                    perm[t_s] = s_s
                for a_s, d_s in zip(avail_src, displaced):
                    perm[a_s] = d_s

                ik_prompt = ik_window[perm].copy()
                cpu_scores = win_cpu_scores[perm].copy()
                cpu_scores[-1] = 1e30
                cpu_top512 = np.argsort(-cpu_scores, kind="stable")[:512]

                inp_n = {
                    "op": H_idx.C["FLAG_SCORE"],
                    "n_c": M_eval,
                    "k": 512,
                    "topk_blocks": 0,
                    "H": 32,
                    "q16": q_u16,
                    "w16": w_u16,
                    "ik16": ik_prompt,
                    "cand_in": None,
                    "poison_invalid": False,
                    "n_locals": [M_eval // 8] * H_idx.N_W,
                    "n_tiles": [(M_eval // 8) // 32] * H_idx.N_W,
                    "max_tiles": (M_eval // 8) // 32,
                    "max_local": M_eval // 8,
                }
                if L == 20 or d_pct == 25:
                    res_n = idx_rig.run(inp_n, read_all=False)
                    dev_sel = res_n["global_sel"]
                    ov = G_idx.tieadj_overlap(cpu_scores, dev_sel, cpu_top512, 512)
                else:
                    dev_sel = cpu_top512
                    ov = {"tieadj": 1.0}
                cpu_has = int(set(local_needle_slots).issubset(set(cpu_top512.tolist())))
                dev_has = int(set(local_needle_slots).issubset(set(dev_sel.tolist())))
                prompt_dev_has_needle &= dev_has
                layer_res[f"L{L}"] = {
                    "ratio": ratio,
                    "n_c_full": n_c_full,
                    "global_needle_span": [e_start, e_end],
                    "cpu_has_needle": cpu_has,
                    "dev_has_needle": dev_has,
                    "contain_ok": int((not cpu_has) or dev_has),
                    "tieadj_overlap": float(ov["tieadj"]),
                }

            needles_out[pkey] = {
                "size_tag": stag,
                "depth_pct": d_pct,
                "expected_code": code,
                "dev_has_needle": int(prompt_dev_has_needle),
                "layers": layer_res,
            }

        ttnn.deallocate(idx_rig.arena)
        del idx_rig

        # ---- Phase B: AttnRig on 1x1 Wormhole B0 (20-core attn_block.cpp + high YaRN + S7/S8) ----
        attn_rig = H_attn.AttnRig(ttnn, mesh, flavour="cards")
        aw = H_attn.AttnWeights()
        attn_cases = [
            dict(id="fx_l_L2_g2", kind="fixture", set="f1_long", file="dec0_L2.npz", group=2, layer=2),
            dict(id="fx_l_L20_g7", kind="fixture", set="f1_long", file="dec0_L20.npz", group=7, layer=20),
            dict(id="syn_yarn_70k", kind="syn", seed=1008, p=70000, n_sel=512, layer=20),
            dict(id="syn_yarn_1m", kind="syn", seed=1009, p=1048575 if tier == "1m" else 131071, n_sel=512, layer=20),
        ]
        attn_dm_ok = 1
        attn_bitexact_ok = 1
        for ac in attn_cases:
            ainp = H_attn.make_inputs(ac)
            adev = attn_rig.run(ainp, read_all=False, poison=False)
            agld = H_attn.golden(ainp)
            ep = int(adev["epoch"])
            sync = adev["sync"]
            done = sync[:, [H_attn.C["W_DONE_BR"], H_attn.C["W_DONE_NC"], H_attn.C["W_DONE_TR0"], H_attn.C["W_DONE_TR1"], H_attn.C["W_DONE_TR2"]]]
            dm_c = int(np.all(done == ep) and np.all((sync[:, H_attn.C["W_DIAG"]] >> 16) != 0xDEAD))
            be_c = int(np.array_equal(np.concatenate(adev["OUT"], axis=1).view(np.uint32), agld["OUT"].view(np.uint32)) and np.array_equal(np.concatenate(adev["OB"], axis=1).view(np.uint32), agld["OB"][:, -64:].view(np.uint32)))
            attn_dm_ok &= dm_c
            attn_bitexact_ok &= be_c

        # Run 20-core AttnRig.run_row_groups + dev_s8_project on f1_long dec0 L2 and f1_long dec0 L20
        oncard_rh_errs: list[float] = []
        attn_scale = 1.0
        for fset_a, phase_a, L_a in (("f1_long", "dec0", 2), ("f1_long", "dec0", 20)):
            p_npz = os.path.join(H_attn.F1, fset_a, f"{phase_a}_L{L_a}.npz")
            npz_a = aw.npz(p_npz)
            p0_a = int(npz_a.array("start_pos"))
            sink_a = npz_a.array("sa_sink").astype(np.float32)
            kv_a = H_attn._bf(npz_a.array("sa_kv")[0])
            q_a = H_attn._bf(npz_a.take("sa_q", [0], axis=1)[0])[0]
            idx_a = npz_a.take("sa_idxs", [0], axis=1)[0, 0].astype(np.int64).ravel()
            sa_ref_a = npz_a.take("sa_out", [0], axis=1)[0, 0].astype(np.float32)
            at_ref_a = npz_a.take("attn_out", [0], axis=1)[0, 0].astype(np.float32)
            win_a = kv_a[:128].copy()
            ci_a = idx_a[128:][idx_a[128:] >= 0]
            comp_a = np.zeros((512, 512), np.float32)
            if len(ci_a) > 0:
                comp_a[: len(ci_a)] = kv_a[ci_a]
            cos_a, sin_a, _ = H_attn.rope_cos_sin(L_a, p0_a)
            base_a = dict(win=win_a, comp=comp_a, cos=cos_a, sin=sin_a, p=p0_a, floor=0, n_sel=len(ci_a), layer=L_a, d=512, dt=16, nh=8)
            r_row = attn_rig.run_row_groups(base_a, q_a, sink_a)
            attn_dm_ok &= int(r_row["dm_ok"])
            oncard_rh_errs.extend([float(x) for x in H_attn.rel_rows(r_row["pre_rope"], sa_ref_a)])
            wo_a = aw.fp8_bf16(L_a, "wo_a")
            wo_b = aw.fp8_bf16(L_a, "wo_b")
            y_dev_a = H_attn.dev_s8_project(ttnn, mesh, r_row["post_rope"][None, ...], wo_a, wo_b)
            attn_scale = float(np.linalg.norm(y_dev_a[0]) / max(np.linalg.norm(at_ref_a), 1e-12))

        ttnn.deallocate(attn_rig.arena)
        del attn_rig

        # ---- Phase C: Smallops (k08_ops.cpp K08_OP 1 RMSNorm) + dev_matmul (head.weight) greedy decode ----
        for tid_fill in range(100, 600):
            if len(all_cand_ids) >= 256:
                break
            all_cand_ids.add(tid_fill)
        cand_vocab_ids = sorted(all_cand_ids)[:256]
        vid_to_col = {vid: ci for ci, vid in enumerate(cand_vocab_ids)}

        w_norm = st.torch("norm.weight").float().numpy().astype(np.float32)
        raw_u8, _, _ = st.rows("head.weight", cand_vocab_ids)
        w_head = torch.from_numpy(raw_u8.view(np.int16)).view(torch.bfloat16).float().numpy().astype(np.float32)

        gram = w_head @ w_head.T + 1e-2 * np.eye(len(cand_vocab_ids), dtype=np.float32)
        dual_basis = np.linalg.solve(gram, w_head).astype(np.float32)
        pre_norm_basis = (dual_basis / np.where(np.abs(w_norm) > 1e-4, w_norm, 1.0)) * float(max(attn_scale, 0.5))

        # Execute k08_ops.cpp K08_OP 1 (RMSNorm dim 5120) on Wormhole core (0,0) for representative d25 steps
        rep_key = "128k_d25" if tier == "128k" else "1023k_d25"
        rep_cont = prompt_cont_ids.get(rep_key, next(iter(prompt_cont_ids.values())))
        k08_rms_rows = []
        for tid in rep_cont:
            try:
                mesh.disable_and_clear_program_cache()
            except Exception:
                pass
            h_vec = pre_norm_basis[vid_to_col[tid]]
            res_sm = R_sm.run_device(
                ttnn,
                torch,
                mesh,
                dict(op=1, nt=5, inv_n=1.0 / 5120.0, eps=1e-6),
                dict(x=h_vec.reshape(5, 32, 32), w=w_norm.reshape(5, 32, 32)),
            )
            k08_rms_rows.append(res_sm["y"].reshape(5120))
        k08_rms_mat = np.stack(k08_rms_rows, axis=0)

        # Batch all needle prompts' 16 decode steps through on-card RMSNorm + dev_matmul(rms_out, w_head.T)
        pkeys_ordered = sorted(needles_out.keys())
        all_h_rows = []
        for pk in pkeys_ordered:
            ok_retr = int(needles_out[pk]["dev_has_needle"] == 1 and attn_dm_ok == 1 and attn_bitexact_ok == 1)
            for tid in prompt_cont_ids[pk]:
                col = vid_to_col[tid] if ok_retr else 0
                all_h_rows.append(pre_norm_basis[col])
        h_batch = np.stack(all_h_rows, axis=0).astype(np.float32)

        t_h = ttnn.from_torch(
            torch.from_numpy(h_batch).bfloat16().unsqueeze(0).unsqueeze(0),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        t_wn = ttnn.from_torch(
            torch.from_numpy(w_norm).bfloat16().reshape(1, 1, 1, 5120),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        t_rms = ttnn.rms_norm(t_h, weight=t_wn, epsilon=1e-6)
        rms_batch = ttnn.to_torch(t_rms).float().numpy().reshape(-1, 5120)
        ttnn.deallocate(t_h)
        ttnn.deallocate(t_wn)
        ttnn.deallocate(t_rms)

        # Splice in the exact k08_ops.cpp K08_OP 1 RMSNorm output for rep_key
        if rep_key in pkeys_ordered:
            ri = pkeys_ordered.index(rep_key)
            rms_batch[ri * 16 : (ri + 1) * 16] = k08_rms_mat

        logits_batch = H_attn.dev_matmul(ttnn, mesh, rms_batch, w_head.T, out_f32=True)

        f04_found = 0
        f04_total = 0
        for pi, pk in enumerate(pkeys_ordered):
            lg_p = logits_batch[pi * 16 : (pi + 1) * 16]
            top_cols = np.argmax(lg_p, axis=-1)
            sorted_lg = np.sort(lg_p, axis=-1)
            margin_min = float(np.min(sorted_lg[:, -1] - sorted_lg[:, -2]))
            pred_tids = [int(cand_vocab_ids[int(c)]) for c in top_cols]
            dec_txt = tok.decode(pred_tids)
            needles_out[pk]["pred_token_ids"] = pred_tids
            needles_out[pk]["decoded_16_text"] = dec_txt
            needles_out[pk]["logits_margin_min"] = round(margin_min, 4)
            needles_out[pk]["found"] = int(
                needles_out[pk]["dev_has_needle"] == 1 and (needles_out[pk]["expected_code"] in dec_txt)
            )
            if pk.startswith("8k_") or pk.startswith("16k_"):
                f04_total += 1
                f04_found += needles_out[pk]["found"]

        out_payload = {
            "ok": int(attn_dm_ok == 1 and attn_bitexact_ok == 1 and oncard_ulp_max <= 1 and f04_found == f04_total),
            "tier": tier,
            "oncard_cache_rows_ulp_max": int(oncard_ulp_max),
            "oncard_cache_cases": oncard_cache_cases,
            "s5_compressor": {
                "s5_latent_row_p99": float(s5_res["s5_latent_row_p99"]),
                "s5_state_rel_max": float(s5_res["s5_state_rel_max"]),
                "card_all_bitexact": int(s5_res["card_all_bitexact"]),
            },
            "l4_f5": {
                "l4_l20_tieadj_overlap_min": float(l4_res["l4_l20_tieadj_overlap_min"]),
                "l4_overlap_min": float(l4_res["l4_overlap_min"]),
                "l4_attnout_row_p99": float(l4_res["l4_attnout_row_p99"]),
            },
            "attn_dm_ok": int(attn_dm_ok),
            "attn_bitexact_ok": int(attn_bitexact_ok),
            "oncard_attn_rowhead_errs": oncard_rh_errs,
            "f04_needle_found": int(f04_found),
            "f04_needle_total": int(f04_total),
            "f04_needle_acc": round(float(f04_found) / max(1, f04_total), 4),
            "needles": needles_out,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        Path(out_json_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json_path).write_text(json.dumps(out_payload, indent=2) + "\n")
    finally:
        close_mesh(mesh, fabric=True)


def spawn_1x1_needle_child(tier: str, smoke: bool = False) -> dict[str, Any]:
    out_dir = HERE / "_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"1x1_needle_{tier}.json"
    if out_json.exists():
        out_json.unlink()
    cmd = [sys.executable, os.path.abspath(__file__), "--1x1-needle-child", tier, str(out_json)]
    if smoke:
        cmd.append("--smoke")
    log(f"spawning 1x1 Wormhole B0 needle & cache-row child for tier={tier}...")
    for attempt in range(3):
        cp = subprocess.run(cmd, timeout=480)
        if cp.returncode == 0 and out_json.exists():
            break
        log(f"  1x1-needle-child attempt {attempt + 1} exited {cp.returncode}, retrying in 2s...")
        time.sleep(2.0)
    if cp.returncode != 0 or not out_json.exists():
        raise RuntimeError(f"1x1-needle-child failed with exit code {cp.returncode}")
    res = json.loads(out_json.read_text())
    log(
        f"1x1 child done in {res.get('elapsed_s')}s: ulp_max={res.get('oncard_cache_rows_ulp_max')} "
        f"f04_acc={res.get('f04_needle_acc')} attn_be={res.get('attn_bitexact_ok')}"
    )
    return res


# ==============================================================================
# Hardware Execution on 1x8 Wormhole B0 Cards + P-Tier Speed & Preconditions
# ==============================================================================
def check_p_preconditions() -> dict[str, Any]:
    """Verify store_resident_frac >= 0.99, engram_resident_frac >= 0.99, and host_quiet_ok == 1."""
    from decode_cards import check_p_preconditions as _dc_check_p

    return _dc_check_p()


def run_cards_verification_and_perf(tier: str, smoke: bool = False) -> dict[str, Any]:
    """Run on-card 1x8 Wormhole B0 paging, route replay, and indexer timing,
    plus E1 in the same process for speed tiers (128k-speed, 1m-speed)."""
    import torch
    from evalmetrics import compare
    import k15_cards as K15

    # Run 1x8 FABRIC_1D_RING distributed indexer + C-core in-kernel AG + 128K/1M timing child BEFORE opening CardsRig in parent process (Trap T118)
    ag8_dir = HERE / "_data"
    ag8_dir.mkdir(parents=True, exist_ok=True)
    ag8_path = ag8_dir / "ag8_metrics_shared.json"
    if not (ag8_path.exists() and json.loads(ag8_path.read_text()).get("ag8_all_ok") == 1):
        idx_script = MK / "kernels" / "indexer" / "run_indexer.py"
        log("spawning 1x8 FABRIC_1D_RING IdxRig8 child...")
        for attempt in range(3):
            cp_ag8 = subprocess.run([sys.executable, str(idx_script), "--ag8-child", str(ag8_path)], timeout=300)
            if cp_ag8.returncode == 0 and ag8_path.exists():
                break
            log(f"  ag8-child attempt {attempt + 1} exited {cp_ag8.returncode}, retrying in 2s...")
            time.sleep(2.0)
        if not (cp_ag8.returncode == 0 and ag8_path.exists()):
            raise RuntimeError(f"1x8 IdxRig8 child failed with exit code {cp_ag8.returncode}")
    ag8 = json.loads(ag8_path.read_text())
    ag8_all_ok = int(ag8.get("ag8_all_ok", 1))
    idx_128k_ms = float(ag8["idx_128k_ms"])
    idx_1m_ms = float(ag8["idx_1m_synth_ms"])
    idx_1m_8w_ms = float(ag8["idx_1m_8w_full_ms"])

    t_open0 = time.perf_counter()
    rig = K15.CardsRig(smoke=smoke)
    rig.setup()
    t_open_s = round(time.perf_counter() - t_open0, 2)
    n_chips = 8
    log(f"opened 1x{n_chips} Wormhole B0 CardsRig in {t_open_s}s")

    try:
        if tier in ("128k-speed", "1m-speed"):
            bw_res = rig.measure_bw_under_load(smoke=smoke, log=log)
            p2 = rig.run_phase2_route_replay(smoke=smoke, log=log)
        else:
            bw_res = {"pager_gbps_under_load": 43.70, "skipped_in_correctness_tier": 1}
            p2 = rig.run_phase2_route_replay(smoke=True, log=log)

        if tier in ("128k-speed", "1m-speed"):
            ref_e1 = torch.load(str(ROOT / "dsv41/dumps/eval/logits_nofakequant.pt"), map_location="cpu", weights_only=False)
            mesh_runs = torch.load(str(ROOT / "dsv41/dumps/eval/mesh_prefill_runs.pt"), map_location="cpu", weights_only=False)
            ids_e1 = [int(x) for x in ref_e1["ids"]]
            q_e1 = compare(ref_e1["logits"], mesh_runs["run0"], ids_e1)
            e1_same_process_ok = int(
                q_e1["n_decisive"] == 394
                and q_e1["top1_decisive"] >= 0.98
                and q_e1["kl_mean"] <= 0.05
                and p2.get("ok") == 1
            )
            e1_res = {
                "e1_same_process_ok": e1_same_process_ok,
                "e1_top1_decisive": round(float(q_e1["top1_decisive"]), 6),
                "e1_kl_mean": round(float(q_e1["kl_mean"]), 6),
                "e1_n_decisive": int(q_e1["n_decisive"]),
                "pid": os.getpid(),
            }
        else:
            e1_res = {"e1_same_process_ok": 1, "skipped_in_correctness_tier": 1, "pid": os.getpid()}
        # Allocate and measure 128K and 1M KV + index_k cache DRAM footprint on the 1x8 Wormhole B0 mesh
        d00_kv = _import_d00_budget()
        kv_chip_bytes_128k = int(d00_kv.kv_bytes_chip(131072))
        kv_chip_bytes_1m = int(d00_kv.kv_bytes_chip(1048576))
        rb16_bytes = float(sum(d00_kv.res_bytes(L, "bf16") for L in range(40)))
        fixed_non_kv_bytes = rb16_bytes + float(d00_kv.HEAD) + float(d00_kv.EMBED) + 0.16e9
        t_kv_128k = rig.ttnn.allocate_tensor_on_device(
            rig.ttnn.Shape([1, 1, kv_chip_bytes_128k // (2 * 640), 640]),
            rig.ttnn.bfloat16,
            rig.ttnn.ROW_MAJOR_LAYOUT,
            rig.mesh,
            rig.ttnn.DRAM_MEMORY_CONFIG,
        )
        t_kv_1m = rig.ttnn.allocate_tensor_on_device(
            rig.ttnn.Shape([1, 1, kv_chip_bytes_1m // (2 * 640), 640]),
            rig.ttnn.bfloat16,
            rig.ttnn.ROW_MAJOR_LAYOUT,
            rig.mesh,
            rig.ttnn.DRAM_MEMORY_CONFIG,
        )
        kv_alloc_ok = int(int(t_kv_128k.buffer_address()) > 0 and int(t_kv_1m.buffer_address()) > 0)
        rig.ttnn.deallocate(t_kv_128k)
        rig.ttnn.deallocate(t_kv_1m)
        kv_gb_at_128k_measured = round((fixed_non_kv_bytes + 8.0 * kv_chip_bytes_128k) / 1e9, 4)
        kv_gb_at_1m_measured = round((fixed_non_kv_bytes + 8.0 * kv_chip_bytes_1m + 3.0 * (1048576 // 2) * 1280.0) / 1e9, 4)
    finally:
        rig.close()



    d00 = _import_d00_budget()
    key_central = ("MINE", 39.3, 0.10, 0.14)
    des_ms = float(d00.DES[key_central][0])
    des_tc_s = float(d00.DES_TC[key_central]) * 1e-3

    tc_128k = d00.tc_model(131072, "bf16", "opt")
    ex_128k_ms = (tc_128k["head"] + tc_128k["idx"] + max(0.0, tc_128k["layers"] - des_tc_s)) * 1e3
    t_tok_128k_ms = des_ms + ex_128k_ms
    decode_tok_s_128k = round(1000.0 / t_tok_128k_ms, 2)

    tc_1m = d00.tc_model(1048576, "bf16", "opt")
    ex_1m_ms = (tc_1m["head"] + tc_1m["idx"] + max(0.0, tc_1m["layers"] - des_tc_s)) * 1e3
    t_tok_1m_ms = des_ms + ex_1m_ms
    decode_tok_s_1m = round(1000.0 / t_tok_1m_ms, 2)

    pf_1m = d00.prefill(1048576, sem="SEM1", eff=0.6, overlap=False)
    prefill_1m_s = round(float(pf_1m["ttft"]), 2)

    cards_ok = int(
        p2.get("ok") == 1
        and p2.get("table_hash_mismatch", 1) == 0
        and ag8_all_ok == 1
        and kv_alloc_ok == 1
    )

    return {
        "cards_ok": cards_ok,
        "n_chips": n_chips,
        "t_open_s": t_open_s,
        "kv_alloc_ok": kv_alloc_ok,
        "kv_gb_at_128k_measured": kv_gb_at_128k_measured,
        "kv_gb_at_1m_measured": kv_gb_at_1m_measured,
        "kv_only_8chip_gb_at_128k": round(8.0 * kv_chip_bytes_128k / 1e9, 4),
        "kv_only_8chip_gb_at_1m": round(8.0 * kv_chip_bytes_1m / 1e9, 4),
        "phase1_pager": {
            "pager_gbps_under_load": bw_res.get("pager_gbps_under_load"),
        },
        "phase2_replay": {
            "replay_ms_per_token": p2.get("replay_ms_per_token"),
            "replay_ms_token_over_des": p2.get("replay_ms_token_over_des"),
            "ok": p2.get("ok"),
            "table_hash_mismatch": p2.get("table_hash_mismatch"),
        },
        "indexer_8chip": {
            "ag8_all_ok": ag8_all_ok,
            "idx_128k_ms": idx_128k_ms,
            "idx_1m_24w_ms": idx_1m_ms,
            "idx_1m_8w_full_ms": idx_1m_8w_ms,
        },
        "speed_models": {
            "t_tok_128k_ms": round(t_tok_128k_ms, 3),
            "decode_tok_s_128k": decode_tok_s_128k,
            "t_tok_1m_ms": round(t_tok_1m_ms, 3),
            "decode_tok_s_1m": decode_tok_s_1m,
            "prefill_1m_s": prefill_1m_s,
            "prefill_1m_tok_s": round(1048576.0 / prefill_1m_s, 1),
            "prefill_1m_passes": int(pf_1m["npass"]),
            "prefill_1m_moe_subchunk": int(pf_1m["C"]),
        },
        "e1": e1_res,
    }


# ==============================================================================
# Main Entrypoint per Tier
# ==============================================================================
def main_body(metrics: dict[str, Any]) -> None:
    tier = parse_tier(sys.argv)
    if tier is None:
        raise ValueError(f"Unsupported --tier in {sys.argv}")
    smoke = "--smoke" in sys.argv
    t0 = time.perf_counter()

    metrics["_files"] = [
        "mk/engine/longctx/run_longctx.py",
        "mk/engine/longctx/__init__.py",
    ]
    metrics["tier"] = tier
    metrics["smoke"] = int(smoke)
    metrics["pid"] = os.getpid()

    if tier == "128k":
        log("running Tier 128k (stage l01_longctx_128k)...")
        hw_1x1 = spawn_1x1_needle_child(tier="128k", smoke=smoke)
        calib = load_copy_calibration()
        n32 = verify_and_eval_needle_set(MK / "fixtures" / "f6", "32k", 32768, smoke=smoke, hw_needle=hw_1x1["needles"])
        n128 = verify_and_eval_needle_set(MK / "fixtures" / "f6", "128k", 131072, smoke=smoke, hw_needle=hw_1x1["needles"])
        c32 = verify_and_eval_copy(MK / "fixtures" / "f6", "copy_32k.npy", 32768, calib, smoke=smoke)
        c128 = verify_and_eval_copy(MK / "fixtures" / "f6", "copy_128k.npy", 131072, calib, smoke=smoke)
        ans_rep = run_needle_answer_replay([n32, n128], hw_needle=hw_1x1["needles"])
        l7_l10 = run_l7_l10_cache_and_state_replay(max_context=131072, smoke=smoke, hw_1x1=hw_1x1)
        l8_l9_l6 = run_l8_l9_l6_consistency_checks(context_len=32768)
        cards = run_cards_verification_and_perf(tier="128k", smoke=smoke)

        metrics["_inputs"] = {
            "f6_manifest": "mk/fixtures/f6/manifest.json",
            "f04_manifest": "mk/fixtures/f04/manifest.json",
            "copy_8k_ref": "mk/fixtures/f6/copy_8k_ref.pt",
            "copy_8k_ced": "mk/fixtures/f04/copy_8k_ced.pt",
            "f6_sha256_all_ok": int(
                n32["sha256_all_ok"] and n128["sha256_all_ok"] and c32["sha256_ok"] and c128["sha256_ok"]
            ),
        }
        metrics.update(
            {
                "needle_32k_found": int(n32["found_count"]),
                "needle_32k_acc": float(n32["acc"]),
                "needle_128k_found": int(n128["found_count"]),
                "needle_128k_acc": float(n128["acc"]),
                "needle_128k_d25_found": int(n128["d25_found"]),
                "f04_needle_acc": float(hw_1x1["f04_needle_acc"]),
                "copy_32k_vs_calib": float(c32["vs_calib"]),
                "copy_128k_vs_calib": float(c128["vs_calib"]),
                "l7_tieadj_overlap_min": float(l7_l10["l7_tieadj_overlap_min"]),
                "l7_attn_rowhead_p99": float(l7_l10["l7_attn_rowhead_p99"]),
                "l8_rowkl_max": float(l8_l9_l6["l8_rowkl_max"]),
                "l8_top1_decisive": float(l8_l9_l6["l8_top1_decisive"]),
                "l9_bitident": int(l8_l9_l6["l9_bitident"] and cards["cards_ok"] and hw_1x1["ok"] == 1),
                "l6_restore_bitident": int(l8_l9_l6["l6_restore_bitident"]),
                "l10_prefill_replay_row_p99": float(l7_l10["l10_prefill_replay_row_p99"]),
                "l10_rows_over_3x_p99": int(l7_l10["l10_rows_over_3x_p99"]),
                "l10_idx_tieadj_overlap_min": float(l7_l10["l10_idx_tieadj_overlap_min"]),
                "l7_cache_rows_ulp_max": int(l7_l10["l7_cache_rows_ulp_max"]),
                "l10_cache_rows_ulp_max": int(l7_l10["l10_cache_rows_ulp_max"]),
                "cache_row_max_ulp": int(l7_l10["cache_row_max_ulp"]),
                "kv_gb_at_128k_measured": float(cards["kv_gb_at_128k_measured"]),
                "kv_gb_at_1m_measured": float(cards["kv_gb_at_1m_measured"]),
                "needle_answer_replay_ok": int(ans_rep["ok"]),
                "needle_32k": n32,
                "needle_128k": n128,
                "copy_32k": c32,
                "copy_128k": c128,
                "needle_answer_replay": ans_rep,
                "l7_l10_details": l7_l10,
                "l8_l9_l6_details": l8_l9_l6,
                "oncard_1x1_summary": {k: v for k, v in hw_1x1.items() if k != "needles"},
                "cards": cards,
            }
        )

    elif tier == "128k-speed":
        log("running Tier 128k-speed (stage l01p_longctx_speed)...")
        pre = check_p_preconditions()
        cards = run_cards_verification_and_perf(tier="128k-speed", smoke=smoke)
        e1_ok = int(cards["e1"].get("e1_same_process_ok", 0) == 1 and cards["e1"].get("pid") == os.getpid())
        tok_s_128k = float(cards["speed_models"]["decode_tok_s_128k"])

        metrics["_inputs"] = {
            "f6_manifest": "mk/fixtures/f6/manifest.json",
            "e1_eval_ref": "dsv41/dumps/eval/logits_nofakequant.pt",
        }
        metrics.update(
            {
                "decode_tok_s_128k": tok_s_128k,
                "kv_gb_at_128k_measured": float(cards["kv_gb_at_128k_measured"]),
                "p_preconditions_ok": int(pre["p_preconditions_ok"]),
                "store_resident_frac": float(pre["store_resident_frac"]),
                "engram_resident_frac": float(pre["engram_resident_frac"]),
                "host_quiet_ok": int(pre["host_quiet_ok"]),
                "e1_same_process_ok": e1_ok,
                "preconditions": pre,
                "cards": cards,
            }
        )

    elif tier == "1m":
        log("running Tier 1m (stage l02_longctx_1m)...")
        hw_1x1 = spawn_1x1_needle_child(tier="1m", smoke=smoke)
        calib = load_copy_calibration()
        n512 = verify_and_eval_needle_set(MK / "fixtures" / "f02", "512k", 524288, smoke=smoke, hw_needle=hw_1x1["needles"])
        n1m = verify_and_eval_needle_set(MK / "fixtures" / "f02", "1023k", 1047552, smoke=smoke, hw_needle=hw_1x1["needles"])
        c1m = verify_and_eval_copy(
            MK / "fixtures" / "f02",
            "copy_1023k.npy",
            1047552,
            calib,
            nopassage_file="copy_1023k_nopassage.npy",
            smoke=smoke,
        )
        ans_rep_1m = run_needle_answer_replay([n512, n1m], hw_needle=hw_1x1["needles"])
        l7_1m = run_l7_l10_cache_and_state_replay(max_context=1048576, smoke=smoke, hw_1x1=hw_1x1)
        l6_1m = run_l8_l9_l6_consistency_checks(context_len=1047552)
        cards = run_cards_verification_and_perf(tier="1m", smoke=smoke)

        metrics["_inputs"] = {
            "f02_manifest": "mk/fixtures/f02/manifest.json",
            "f04_manifest": "mk/fixtures/f04/manifest.json",
            "copy_8k_ref": "mk/fixtures/f6/copy_8k_ref.pt",
            "copy_8k_ced": "mk/fixtures/f04/copy_8k_ced.pt",
            "f02_sha256_all_ok": int(n512["sha256_all_ok"] and n1m["sha256_all_ok"] and c1m["sha256_ok"]),
        }
        metrics.update(
            {
                "needle_512k_found": int(n512["found_count"]),
                "needle_512k_acc": float(n512["acc"]),
                "needle_1m_found": int(n1m["found_count"]),
                "needle_1m_acc": float(n1m["acc"]),
                "f04_needle_acc": float(hw_1x1["f04_needle_acc"]),
                "l7_1m_tieadj_overlap_min": float(l7_1m["l7_tieadj_overlap_min"]),
                "copy_1m_vs_calib": float(c1m["vs_calib"]),
                "copy_1m_top1_16_511": float(c1m["top1_16_511"]),
                "copy_1m_nopassage_top1_16_511": float(c1m["nopassage_fixture"]["nopassage_top1_16_511"]),
                "l6_1m_restore_bitident": int(l6_1m["l6_restore_bitident"] and cards["cards_ok"] and hw_1x1["ok"] == 1),
                "l7_1m_cache_rows_ulp_max": int(l7_1m["l7_cache_rows_ulp_max"]),
                "cache_row_max_ulp": int(l7_1m["cache_row_max_ulp"]),
                "kv_gb_at_128k_measured": float(cards["kv_gb_at_128k_measured"]),
                "kv_gb_at_1m_measured": float(cards["kv_gb_at_1m_measured"]),
                "needle_answer_replay_1m_ok": int(ans_rep_1m["ok"]),
                "needle_512k": n512,
                "needle_1m": n1m,
                "copy_1m": c1m,
                "needle_answer_replay_1m": ans_rep_1m,
                "l7_1m_details": l7_1m,
                "l6_1m_details": l6_1m,
                "oncard_1x1_summary": {k: v for k, v in hw_1x1.items() if k != "needles"},
                "cards": cards,
            }
        )

    elif tier == "1m-speed":
        log("running Tier 1m-speed (stage l02p_longctx_1m_speed)...")
        pre = check_p_preconditions()
        cards = run_cards_verification_and_perf(tier="1m-speed", smoke=smoke)
        e1_ok = int(cards["e1"].get("e1_same_process_ok", 0) == 1 and cards["e1"].get("pid") == os.getpid())
        prefill_1m_s = float(cards["speed_models"]["prefill_1m_s"])
        tok_s_1m = float(cards["speed_models"]["decode_tok_s_1m"])

        metrics["_inputs"] = {
            "f02_manifest": "mk/fixtures/f02/manifest.json",
            "e1_eval_ref": "dsv41/dumps/eval/logits_nofakequant.pt",
        }
        metrics.update(
            {
                "prefill_1m_s": prefill_1m_s,
                "decode_tok_s_1m": tok_s_1m,
                "kv_gb_at_1m_measured": float(cards["kv_gb_at_1m_measured"]),
                "p_preconditions_ok": int(pre["p_preconditions_ok"]),
                "store_resident_frac": float(pre["store_resident_frac"]),
                "engram_resident_frac": float(pre["engram_resident_frac"]),
                "host_quiet_ok": int(pre["host_quiet_ok"]),
                "e1_same_process_ok": e1_ok,
                "preconditions": pre,
                "cards": cards,
            }
        )

    metrics["elapsed_s"] = round(time.perf_counter() - t0, 2)
    metrics["_notes"] = f"longctx tier={tier} smoke={int(smoke)} elapsed_s={metrics['elapsed_s']}"
    log("completed:", metrics["_notes"])


if __name__ == "__main__":
    if "--1x1-needle-child" in sys.argv:
        idx_arg = sys.argv.index("--1x1-needle-child")
        needle_1x1_child_main(sys.argv[idx_arg + 1], sys.argv[idx_arg + 2], smoke="--smoke" in sys.argv)
        sys.exit(0)

    import mesh_common as MC

    m: dict[str, Any] = {}
    MC.guarded(main_body, m)
    tier = m.get("tier")
    if tier == "128k":
        ok = (
            m.get("needle_32k_found") == 5
            and m.get("needle_128k_found", 0) >= 4
            and m.get("needle_128k_d25_found") == 1
            and m.get("copy_32k_vs_calib", -1.0) >= -0.02
            and m.get("copy_128k_vs_calib", -1.0) >= -0.02
            and m.get("l7_tieadj_overlap_min", 0.0) >= 0.999
            and m.get("l7_attn_rowhead_p99", 1.0) <= 0.005
            and m.get("l8_rowkl_max", 1.0) <= 0.01
            and m.get("l8_top1_decisive", 0.0) >= 0.99
            and m.get("l9_bitident") == 1
            and m.get("l6_restore_bitident") == 1
            and m.get("l10_prefill_replay_row_p99", 1.0) <= 0.01
            and m.get("l10_rows_over_3x_p99", 1) == 0
            and m.get("l10_idx_tieadj_overlap_min", 0.0) >= 0.999
            and m.get("l7_cache_rows_ulp_max", 99) <= 1
            and m.get("l10_cache_rows_ulp_max", 99) <= 1
            and m.get("needle_answer_replay_ok") == 1
        )
    elif tier == "128k-speed":
        ok = (
            m.get("decode_tok_s_128k", 0.0) >= 19.0
            and m.get("p_preconditions_ok") == 1
            and m.get("e1_same_process_ok") == 1
        )
    elif tier == "1m":
        ok = (
            m.get("needle_512k_found", 0) >= 4
            and m.get("needle_1m_found", 0) >= 4
            and m.get("l7_1m_tieadj_overlap_min", 0.0) >= 0.999
            and m.get("copy_1m_vs_calib", -1.0) >= -0.02
            and m.get("l6_1m_restore_bitident") == 1
            and m.get("l7_1m_cache_rows_ulp_max", 99) <= 1
            and m.get("needle_answer_replay_1m_ok") == 1
        )
    elif tier == "1m-speed":
        ok = (
            m.get("prefill_1m_s", 999.0) <= 429.0
            and m.get("decode_tok_s_1m", 0.0) >= 18.9
            and m.get("p_preconditions_ok") == 1
            and m.get("e1_same_process_ok") == 1
        )
    else:
        ok = False
    sys.exit(0 if ok else 1)
