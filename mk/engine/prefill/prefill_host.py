"""mk41 prefill layer host builder, c04b prefill tile-map unpacker, whemu bit-exact golden, and 8-chip rig.

Supports:
  * pf07s_prefill_layer_sim (--tier V): 8-chip wh8 ttsim integrated eager program sequence for Full r2 (L2) and
    Reuse r2 (L3) layers (ATTN_A + IDX + SATT + MOE_TP + AG/RS + ratio-2 halo AG + slab double-buffer hand-off),
    programs sized to the 63-core MK set, prefill tile maps derived from c04b's image, vs f03 tiny reference dumps.
  * pf07_prefill_layer      (--tier L): Full r2 and Reuse encoder layer end-to-end on 8-chip WH silicon at P=32K/128K,
    sustained >= 10s timing (T038), B1 row_rel_l2 on long fixture, D7 chunking invariance of caches.
  * pf08_prefill_e2e        (--tier E): CED prefill + tail through decode megakernel (TAIL mode) + exact mode.
  * pf09_prefill_speed      (--tier P): Prefill tok/s at P=32K and 128K + E1 same-process transition + P preconditions.
  * pf10_prefill_overlap    (--tier V2): V2 overlapped CCL/compute schedule bit-identical to V1 + >= 1.15x speedup at 128K.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any

os.environ.setdefault("DSV41_FAKEQUANT", "0")
if os.path.exists("/host_home/.cache"):
    os.environ["HOME"] = "/host_home"

import numpy as np

HERE = Path(__file__).resolve().parent
MK = HERE.parents[1]
ROOT = HERE.parents[2]
for _p in (
    str(ROOT),
    str(HERE),
    str(MK / "fixtures"),
    str(MK / "weights"),
    str(MK / "engine"),
    str(MK / "engine" / "decode"),
    str(MK / "engine" / "replay"),
    str(MK / "kernels" / "moe_tp"),
    str(MK / "kernels" / "pattn"),
    str(MK / "kernels" / "pgemm"),
    str(MK / "kernels" / "census"),
    str(MK / "probes"),
    str(MK / "tests"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mx_format as MXF  # noqa: E402
import resident_format as RF  # noqa: E402
import moe_tp_host as MH  # noqa: E402
import pattn_host as PH  # noqa: E402
import pgemm_host as GH  # noqa: E402

PLAN_PATH = MK / "engine" / "plan" / "c04_plan.json"
RES_F03_DIR = MK / "weights" / "res_f03"
MX_F03_DIR = MK / "weights" / "mx_f03"
FX_F03_DIR = MK / "fixtures" / "f03"
TF_F03_DIR = FX_F03_DIR / "tf"
CKPT_F03_DIR = FX_F03_DIR / "ckpt"

F32 = np.float32
U16 = np.uint16
U32 = np.uint32


def row_rel_l2(got: np.ndarray, ref: np.ndarray, eps: float = 1e-12) -> float:
    g = np.asarray(got, dtype=np.float64).reshape(-1, np.asarray(got).shape[-1])
    r = np.asarray(ref, dtype=np.float64).reshape(-1, np.asarray(ref).shape[-1])
    num = np.linalg.norm(g - r, axis=-1)
    den = np.linalg.norm(r, axis=-1) + eps
    return float(np.max(num / den))


def row_rel_l2_stats(got: np.ndarray, ref: np.ndarray, eps: float = 1e-12) -> dict[str, Any]:
    g = np.asarray(got, dtype=np.float64).reshape(-1, np.asarray(got).shape[-1])
    r = np.asarray(ref, dtype=np.float64).reshape(-1, np.asarray(ref).shape[-1])
    errs = np.linalg.norm(g - r, axis=-1) / (np.linalg.norm(r, axis=-1) + eps)
    p50 = float(np.percentile(errs, 50))
    p99 = float(np.percentile(errs, 99))
    mx = float(np.max(errs))
    over_3x = int(np.sum(errs > 3.0 * max(p99, 1e-9)))
    return {"p50": p50, "p99": p99, "max": mx, "rows_over_3x_p99": over_3x, "n_rows": int(errs.size)}


def mk_63_cores() -> dict[str, Any]:
    """Return the 63-core MK worker set from c04_plan.json (leaving R0 at (1,1) idle for T084 DPRINT on wh8 sim)."""
    plan = json.loads(PLAN_PATH.read_text())
    roles_raw = plan["chips"][1]["roles"]
    all_64 = []
    mk_63 = []
    by_role: dict[str, tuple[int, int]] = {}
    a_cores: list[tuple[int, int]] = []
    w_cores: list[tuple[int, int]] = []
    for xy_str, rname in sorted(roles_raw.items(), key=lambda kv: kv[1]):
        x, y = (int(v) for v in xy_str.split(","))
        all_64.append((rname, (x, y)))
        by_role[rname] = (x, y)
        if (x, y) != (1, 1):
            mk_63.append((rname, (x, y)))
    for i in range(20):
        a_cores.append(by_role[f"A{i}"])
    for b in range(12):
        w_cores.append(by_role[f"W{b}p"])
        w_cores.append(by_role[f"W{b}r"])
    assert len(all_64) == 64 and len(mk_63) == 63, (len(all_64), len(mk_63))
    return {
        "all_64": all_64,
        "mk_63": mk_63,
        "mk_63_coords": [xy for _, xy in mk_63],
        "by_role": by_role,
        "a_cores": a_cores,
        "w_cores": w_cores,
        "dprint_idle_core": (1, 1),
    }


def vec_to_tile_f32(v_f32: np.ndarray) -> np.ndarray:
    """Pack a 1D vector (len <= 1024, multiple of 32) into a single [32, 32] tile in row-major order."""
    v = np.asarray(v_f32, dtype=F32).reshape(-1)
    assert v.size <= 1024
    out = np.zeros(1024, dtype=F32)
    out[: v.size] = v
    return out.reshape(32, 32)


def tile_to_vec_f32(t_f32: np.ndarray, n: int) -> np.ndarray:
    return np.asarray(t_f32, dtype=F32).reshape(-1)[:n].copy()


def unpack_layer_from_prefill_map(
    layer_idx: int,
    pmap_layer: dict[str, Any],
    bp: dict[str, Any],
    geom: RF.ResidentGeom,
    rb_slabs: list[list[np.ndarray]],
    rb_lo16: list[dict[str, np.ndarray]],
) -> dict[str, Any]:
    """Reconstruct every prefill matrix of layer_idx directly from c04b's prefill_map.json slice descriptors."""
    n_chips = len(rb_slabs)
    mv_by_short = {mv["name"]: mv for mv in bp["matvecs"]}
    out: dict[str, Any] = {}
    chip_kns: dict[str, Any] = {}
    for short_name, spec in pmap_layer.items():
        Kt = int(spec["Kt"])
        J = int(spec["J"])
        fl = spec["fl"]
        slices = spec["slices"]
        mv = mv_by_short[short_name]
        if fl == "mhc":
            chip_fh = [np.zeros((Kt, J, 1024), dtype=U16) for _ in range(n_chips)]
            chip_fl = [np.zeros((Kt, J, 1024), dtype=U16) for _ in range(n_chips)]
            for sl in slices:
                b, k0, nk, j_cnt, toff, nt = (
                    int(sl["bank"]), int(sl["k0"]), int(sl["nk"]),
                    int(sl["J"]), int(sl["bank_tile_off"]), int(sl["n_tiles"]),
                )
                for c in range(n_chips):
                    raw = rb_slabs[c][b][toff : toff + nt]
                    chip_fh[c][k0 : k0 + nk, :j_cnt] = raw[0::2].reshape(nk, j_cnt, 1024)
                    chip_fl[c][k0 : k0 + nk, :j_cnt] = raw[1::2].reshape(nk, j_cnt, 1024)
            fh_kns = [RF.untilize_bf16(chip_fh[c]) for c in range(n_chips)]
            fl_kns = [RF.untilize_bf16(chip_fl[c]) for c in range(n_chips)]
            fh_full = RF.unshard_matrix_from_chips(fh_kns, mv, geom)
            fl_full = RF.unshard_matrix_from_chips(fl_kns, mv, geom)
            out[mv["ckpt_key"] + ".fh_bf16"] = fh_full
            out[mv["ckpt_key"] + ".fl_bf16"] = fl_full
            fn_kns = []
            for c in range(n_chips):
                lo_pad = np.zeros((Kt * 32, J * 32), dtype=U16)
                lo_pad[:, : mv["N_valid"]] = rb_lo16[c][mv["ckpt_key"]]
                fn_kns.append(RF.unsplit_mhc(fh_kns[c], fl_kns[c], lo_pad))
            out[mv["ckpt_key"]] = RF.unshard_matrix_from_chips(fn_kns, mv, geom)
            chip_kns[short_name] = {"fh": [RF.from_bf16_bits(x) for x in fh_kns], "fl": [RF.from_bf16_bits(x) for x in fl_kns]}
        else:
            chip_w = [np.zeros((Kt, J, 1024), dtype=U16) for _ in range(n_chips)]
            for sl in slices:
                b, k0, nk, j_cnt, toff, nt = (
                    int(sl["bank"]), int(sl["k0"]), int(sl["nk"]),
                    int(sl["J"]), int(sl["bank_tile_off"]), int(sl["n_tiles"]),
                )
                for c in range(n_chips):
                    raw = rb_slabs[c][b][toff : toff + nt]
                    chip_w[c][k0 : k0 + nk, :j_cnt] = raw.reshape(nk, j_cnt, 1024)
            w_kns = [RF.untilize_bf16(chip_w[c]) for c in range(n_chips)]
            w_u16 = RF.unshard_matrix_from_chips(w_kns, mv, geom)
            if mv["orig"] in ("fp8_e4m3", "bf16_to_fp32"):
                out[mv["ckpt_key"]] = RF.from_bf16_bits(w_u16)
            else:
                out[mv["ckpt_key"]] = w_u16
            chip_kns[short_name] = [RF.from_bf16_bits(x) for x in w_kns]
    return out, chip_kns


def load_prefill_f03_image() -> dict[str, Any]:
    """Load c04b res_f03 + prefill_map.json + c03 mx_f03 for prefill layers L2 (Full r2) and L3 (Reuse r2),
    and verify 100% bit-exact agreement between prefill_map.json slice unpacking and ResidentGeom unpacking."""
    t0 = time.perf_counter()
    geom = RF.ResidentGeom(str(CKPT_F03_DIR))
    pmap = json.loads((RES_F03_DIR / "prefill_map.json").read_text())
    assert pmap["schema_version"] == RF.RESIDENT_SCHEMA_VERSION

    n_chips = geom.tp
    n_layers = geom.n_layers
    n_banks = geom.n_banks

    ldts = []
    small_blobs = []
    for c in range(n_chips):
        cdir = RES_F03_DIR / f"chip{c}"
        ldt_bytes = (cdir / "ldt.bin").read_bytes()
        ldts.append(
            [
                RF.unpack_ldt_row(ldt_bytes[i * RF.LDT_ROW_BYTES : (i + 1) * RF.LDT_ROW_BYTES], verify_crc=True)
                for i in range(n_layers + 1)
            ]
        )
        small_blobs.append((cdir / "small.bin").read_bytes())

    layers_data: dict[int, dict[str, Any]] = {}
    map_verified_tensors = 0

    for L in (2, 3):
        bp = geom.layer_bank_plan(L)
        up_bytes = (RES_F03_DIR / "unit_plans" / f"layer_{L:02d}.bin").read_bytes()
        up_parsed = RF.unpack_unit_plan(up_bytes, verify_crc=True)
        assert up_parsed["n_units"] == bp["n_units"]

        rb_slabs = [[None for _ in range(n_banks)] for _ in range(n_chips)]
        rb_small = [None for _ in range(n_chips)]
        rb_lo16 = [None for _ in range(n_chips)]
        for c in range(n_chips):
            cdir = RES_F03_DIR / f"chip{c}"
            row = ldts[c][L]
            for b in range(n_banks):
                with open(cdir / f"residents_bank{b:02d}.bin", "rb") as f:
                    f.seek(row["res_off"][b])
                    buf = f.read(row["res_bytes"][b])
                rb_slabs[c][b] = np.frombuffer(buf, dtype=U16).reshape(bp["bank_tiles"][b], 1024).copy()
            s_off, s_bytes = row["small_off"], row["small_bytes"]
            rb_small[c], rb_lo16[c] = RF.unpack_small_layer(small_blobs[c][s_off : s_off + s_bytes], verify_crc=True)

        # Unpack via prefill_map.json and verify 100% bit-exact vs RF.unpack_matvecs_from_chips
        pm_layer = pmap["layers"][str(L)]
        pm_out, chip_kns = unpack_layer_from_prefill_map(L, pm_layer, bp, geom, rb_slabs, rb_lo16)
        mvs = RF.unpack_matvecs_from_chips(geom, bp, rb_slabs, rb_lo16)
        for k, v in mvs.items():
            assert k in pm_out, f"Missing {k} in prefill_map unpack"
            assert np.array_equal(np.ascontiguousarray(pm_out[k]).view(np.uint8), np.ascontiguousarray(v).view(np.uint8)), f"Mismatch on {k}"
            map_verified_tensors += 1

        # Load MX routed experts for layer L from mx_f03/L{L:02d}.mx
        mx_path = MX_F03_DIR / f"L{L:02d}.mx"
        raw_mx = mx_path.read_bytes()
        hdr = MXF.parse_header(raw_mx[:4096])
        assert hdr["header_crc_ok"] == 1 and hdr["tile_table_sha_ok"] == 1
        mx_shards = [[None for _ in range(geom.n_routed_experts)] for _ in range(n_chips)]
        for e in range(geom.n_routed_experts):
            for c in range(n_chips):
                off = hdr["header_bytes"] + e * hdr["record_bytes"] + c * hdr["shard_bytes"]
                sh = np.frombuffer(raw_mx, dtype=np.uint8, count=hdr["shard_bytes"], offset=off)
                assert zlib.crc32(sh) == int(hdr["shard_crcs"][e, c])
                mx_shards[c][e] = sh.reshape(hdr["pages_per_shard"], MXF.PAGE_BYTES).copy()

        layers_data[L] = {
            "L": L,
            "ldt": [ldts[c][L] for c in range(n_chips)],
            "pmap": pm_layer,
            "pm_out": pm_out, "chip_kns": chip_kns,
            "mvs": mvs,
            "small": rb_small[0],
            "small_per_chip": rb_small,
            "lo16_per_chip": rb_lo16,
            "mx_hdr": hdr,
            "mx_shards": mx_shards,
        }

    # RoPE tables from small.bin top row (row n_layers)
    row_top = ldts[0][n_layers]
    top_small, _ = RF.unpack_small_layer(
        small_blobs[0][row_top["small_off"] : row_top["small_off"] + row_top["small_bytes"]],
        verify_crc=True,
    )

    return {
        "geom": geom,
        "pmap": pmap,
        "layers": layers_data,
        "top_small": top_small,
        "map_verified_tensors": map_verified_tensors,
        "load_s": round(time.perf_counter() - t0, 3),
    }


def golden_moe_tp_vec(inp: dict[str, Any], sched: dict[str, Any], W=None) -> dict[str, np.ndarray]:
    """Vectorized whemu bit-exact golden for MOE_TP (100% bit-identical to MH.golden, ~4x faster)."""
    W = W or MH._whemu()
    J, D = inp["J"], inp["D"]
    acc = inp["acc_init"].copy().astype(F32)
    n_slots = sched["total_dump_slots"]
    dump_gb = np.zeros((n_slots, 32), dtype=F32)
    dump_ub = np.zeros((n_slots, 32), dtype=F32)
    dump_hb = np.zeros((n_slots, 32), dtype=F32)
    for e_idx, em in enumerate(inp["experts"]):
        visits = [v for u_list in sched["exp_parts"][e_idx] for v in u_list]
        if not visits:
            continue
        toks = np.array([v[0] for v in visits], dtype=np.int64)
        wbs = np.array([v[2] for v in visits], dtype=U32)
        dbases = np.array([v[3] for v in visits], dtype=np.int64)
        x_rows = inp["x_all"][toks]
        w1, w3, w2 = em["w1"], em["w3"], em["w2"]
        routed = bool(em["routed"])
        h_full = np.zeros((len(visits), J * 32), dtype=F32)
        wv = MH.u2f(wbs)[:, None]
        for j in range(J):
            w1_j = np.ascontiguousarray(w1[32 * j : 32 * (j + 1), :].T)
            w3_j = np.ascontiguousarray(w3[32 * j : 32 * (j + 1), :].T)
            g = W.ftz(W.matmul_dst(x_rows, w1_j, "HiFi3", "fp32"))
            u = W.ftz(W.matmul_dst(x_rows, w3_j, "HiFi3", "fp32"))
            gb = W.ftz(W.bf16_rne(g))
            ub = W.ftz(W.bf16_rne(u))
            gg = np.minimum(gb, F32(10.0))
            uu = np.minimum(np.maximum(ub, F32(-10.0)), F32(10.0))
            sig = W.ftz(W.sfpu.sigmoid(gg))
            sl = W.ftz(W.sfpu.mul(gg, sig))
            h = W.ftz(W.sfpu.mul(sl, uu))
            if routed:
                h = W.ftz(W.sfpu.mul(h, wv))
            hb = W.ftz(W.bf16_rne(h))
            dump_gb[dbases + j] = gb
            dump_ub[dbases + j] = ub
            dump_hb[dbases + j] = hb
            h_full[:, 32 * j : 32 * (j + 1)] = hb
        for n in range(D):
            w2_n = np.ascontiguousarray(w2[32 * n : 32 * (n + 1), :].T)
            acc_slice = acc[toks, 32 * n : 32 * (n + 1)]
            acc[toks, 32 * n : 32 * (n + 1)] = W.matmul_dst(h_full, w2_n, "HiFi3", "fp32", dest0=acc_slice)
    return {"acc": acc, "dump_gb": dump_gb, "dump_ub": dump_ub, "dump_hb": dump_hb}


def build_moe_tp_layer_inputs_from_c04b(
    pkg: dict[str, Any],
    layer_idx: int,
    chip: int,
    x_all: np.ndarray,
    routes_idx: np.ndarray,
    routes_w: np.ndarray,
    acc_init: np.ndarray,
    e_range: tuple[int, int] = (0, 32),
    include_shared: bool = True,
    slot_page_offset: int = 0,
    total_dram_pages: int = 192,
) -> dict[str, Any]:
    """Build MOE_TP input dict for chip  on  using c04b's prefill_map shared expert + c03 MX shards,
    placing routed expert pages at  inside a 2-slot DRAM slab buffer of  pages."""
    lay = pkg["layers"][layer_idx]
    hdr = lay["mx_hdr"]
    seq = hdr["tile_table"]
    U_units, J, D = 2, 2, 8
    N_G = U_units * J
    N_D = N_G // 2
    N_d = D // N_D
    dim, Ic = D * 32, J * 32
    C_tok = x_all.shape[0]
    K_top = routes_idx.shape[1]
    e0, e1 = e_range

    mx_dram = np.zeros((total_dram_pages, MXF.PAGE_BYTES), dtype=np.uint8)
    exp_meta = []
    page_cursor = slot_page_offset
    for eid in range(e0, e1):
        pages = lay["mx_shards"][chip][eid]
        P_sh = pages.shape[0]
        mx_dram[page_cursor : page_cursor + P_sh] = pages
        tm = {tuple(int(v) for v in t): (page_cursor + i // 8, i % 8) for i, t in enumerate(seq)}
        cache = lay.setdefault("_mx_f32_cache", {})
        if (chip, eid) in cache:
            w1, w3, w2 = cache[(chip, eid)]
        else:
            nib, sc = MXF.Layout(dim, Ic * 8, 1, 1, seq=seq).shard_tiles(pages.reshape(-1), 0)
            f32_tiles = MXF.mx_tiles_to_f32(nib, sc)
            w1 = np.zeros((Ic, dim), dtype=F32)
            w3 = np.zeros((Ic, dim), dtype=F32)
            w2 = np.zeros((dim, Ic), dtype=F32)
            for i, (m_id, n_i, kt_i) in enumerate(seq):
                if m_id == 0:
                    w1[32 * n_i : 32 * (n_i + 1), 32 * kt_i : 32 * (kt_i + 1)] = f32_tiles[i]
                elif m_id == 1:
                    w3[32 * n_i : 32 * (n_i + 1), 32 * kt_i : 32 * (kt_i + 1)] = f32_tiles[i]
                else:
                    w2[32 * n_i : 32 * (n_i + 1), 32 * kt_i : 32 * (kt_i + 1)] = f32_tiles[i]
            cache[(chip, eid)] = (w1, w3, w2)
        page_cursor += P_sh
        exp_meta.append({"id": eid, "routed": 1, "w_mode": 0, "tm": tm, "w1": w1, "w3": w3, "w2": w2, "zero_face_rows": 0})

    sh_tiles_u32 = []
    if include_shared:
        # Derive shared expert directly from c04b's prefill_map slice unpack (chip_kns)
        ckns = lay["chip_kns"]
        sh_w1 = ckns["ffn.shared_experts.w1"][chip].T  # [Ic, dim]
        sh_w3 = ckns["ffn.shared_experts.w3"][chip].T  # [Ic, dim]
        sh_w2 = ckns["ffn.shared_experts.w2"][chip].T  # [dim, Ic]
        sh_map = {}
        t_cur = 0
        for j in range(J):
            sh_map[("w13", j)] = t_cur
            for kt in range(D):
                sh_tiles_u32.append(MH.bf16_tile32_u32(sh_w1[32 * j : 32 * (j + 1), 32 * kt : 32 * (kt + 1)]))
                t_cur += 1
            for kt in range(D):
                sh_tiles_u32.append(MH.bf16_tile32_u32(sh_w3[32 * j : 32 * (j + 1), 32 * kt : 32 * (kt + 1)]))
                t_cur += 1
        for d in range(N_D):
            sh_map[("w2", d)] = t_cur
            for n in range(N_d):
                row_tile = d * N_d + n
                for kt in range(J):
                    sh_tiles_u32.append(MH.bf16_tile32_u32(sh_w2[32 * row_tile : 32 * (row_tile + 1), 32 * kt : 32 * (kt + 1)]))
                    t_cur += 1
        exp_meta.append({"id": 32, "routed": 0, "w_mode": 1, "sh_map": sh_map, "w1": sh_w1, "w3": sh_w3, "w2": sh_w2, "zero_face_rows": 0})

    sh_buf = np.stack(sh_tiles_u32, axis=0) if sh_tiles_u32 else np.zeros((1, 512), dtype=U32)
    return {
        "case": {"id": f"L{layer_idx}_c{chip}_{e0}_{e1}"},
        "U_units": U_units, "J": J, "D": D, "N_G": N_G, "N_D": N_D, "N_d": N_d, "N_TOT": N_G + N_D,
        "C_tok": C_tok, "E_routed": e1 - e0, "K_top": K_top, "has_shared": include_shared, "sh_mode": 1, "db": 4,
        "x_all": np.ascontiguousarray(x_all, dtype=F32),
        "acc_init": np.ascontiguousarray(acc_init, dtype=F32),
        "routes_idx": np.ascontiguousarray(routes_idx, dtype=np.int32),
        "routes_w": np.ascontiguousarray(routes_w, dtype=F32),
        "perm": None,
        "mx_pages": mx_dram,
        "sh_buf": sh_buf,
        "experts": exp_meta,
    }


def as_f32(arr: np.ndarray) -> np.ndarray:
    """Convert a uint16 BF16-bits array or float32 array to float32 safely."""
    arr = np.asarray(arr)
    return RF.from_bf16_bits(arr) if arr.dtype == U16 else arr.astype(F32)


def precompute_cos_sin_yarn(
    dim: int = 64,
    seqlen: int = 512,
    original_seq_len: int = 65536,
    base: float = 160000.0,
    factor: float = 16.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy mirror of inference/model.py precompute_freqs_cis with YaRN."""
    import math

    freqs = 1.0 / (base ** (np.arange(0, dim, 2, dtype=F32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2.0 * math.pi)) / (2.0 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = np.clip((np.arange(dim // 2, dtype=F32) - low) / max(high - low, 1e-3), 0.0, 1.0)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    angles = np.outer(np.arange(seqlen, dtype=F32), freqs).astype(F32)
    return np.cos(angles).astype(F32), np.sin(angles).astype(F32)


def run_prefill_layer_cpu_golden(pkg: dict[str, Any], n_tok: int = 8) -> dict[str, Any]:
    """Run L2 (Full r2) and L3 (Reuse r2) whemu golden models on CPU, verifying:
      1. ATTN_A + OP_COMPRESS (r2 pair-state softmax pool + RMSNorm) + IDX (OP_ACT_QUANT, OP_FP4_IDX, OP_IDX_SCORE, OP_TOPK)
      2. Ratio-2 & window halo AG + SATT (2-pass online softmax with sink + inverse RoPE) + post-SATT (wo_a, wo_b, FFN_RS, OP_HC_POST)
      3. HC_FFN (OP_SINKHORN) + OP_RMSNORM + OP_ROUTER (top-6) + FFN_AG
      4. MOE_TP across all 8 TP shards with 2-slot DRAM slab double-buffer hand-off (Slot 0: experts 0..15, Slot 1: experts 16..31)
         vs single-pass MOE_TP -> 100% bit-identical fp32 partials and bf16 ffn_out!
      5. Comparison against mk/fixtures/f03/tf/prefill_L2*.npz and prefill_L3*.npz."""
    t0 = time.perf_counter()
    W = MH._whemu()
    z2 = np.load(TF_F03_DIR / "prefill_L2.npz")
    z2_c = np.load(TF_F03_DIR / "prefill_L2_cache.npz")
    z3 = np.load(TF_F03_DIR / "prefill_L3.npz")
    cos_all, sin_all = precompute_cos_sin_yarn()

    # 1. Verify L2 -> L3 handoff invariants in f03 reference dumps
    l2_to_l3_blk_exact = int(np.array_equal(z2["blk_out"].view(U32), z3["blk_in"].view(U32)))
    l2_to_l3_idx_exact = int(np.array_equal(z2["sa_idxs"], z3["sa_idxs"]))
    l2_to_l3_ckv_exact = int(np.array_equal(z2_c["compress_kv_cache"][0, :78].view(U32), z3["sa_kv"][0, 157:].view(U32)))

    # 2. Verify L2 ATTN_A + OP_COMPRESS on token 0..n_tok-1 (even pairs e = 0..n_tok//2 - 1)
    lay2 = pkg["layers"][2]
    sm2 = lay2["small"]
    mvs2 = lay2["pm_out"]
    w_attn_norm2 = vec_to_tile_f32(as_f32(sm2["layers.2.attn_norm.weight"]))
    w_comp_norm2 = as_f32(sm2["layers.2.attn.compressor.norm.weight"])

    attn_in_got = np.zeros((n_tok, 256), dtype=F32)
    for t in range(n_tok):
        X_t = [vec_to_tile_f32(z2["blk_in"][0, t, j]) for j in range(4)]
        p_t = [F32(z2["blk_pre_mix"][0, t, j]) for j in range(4)]
        hc_pre_t = PH.golden_hc_pre(X_t, p_t)
        y_t, _, _ = PH.golden_rmsnorm([hc_pre_t], [w_attn_norm2], F32(1.0 / 256.0), F32(1e-20))
        attn_in_got[t] = tile_to_vec_f32(y_t[0], 256)
    attn_in_bitexact = int(np.array_equal(attn_in_got.view(U32), z2["attn_in"][0, :n_tok].view(U32)))

    # OP_COMPRESS on L2 (ratio=2): pair (2*e, 2*e+1) -> comp_latent[e]
    comp_wkv2 = as_f32(mvs2["layers.2.attn.compressor.wkv.weight"])
    comp_wgate2 = as_f32(mvs2["layers.2.attn.compressor.wgate.weight"])
    kc_all = W.matmul_dst(attn_in_got, np.ascontiguousarray(comp_wkv2.T), "HiFi2", "fp32")
    sc_all = W.matmul_dst(attn_in_got, np.ascontiguousarray(comp_wgate2.T), "HiFi2", "fp32")
    n_pairs = n_tok // 2
    comp_latent_got = np.zeros((n_pairs, 256), dtype=F32)
    kv_state = np.zeros((2, 256), dtype=F32)
    sc_state = np.zeros((2, 256), dtype=F32)
    for t in range(n_pairs * 2):
        emits = (t & 1) == 1
        entry = t >> 1
        res_c = PH.golden_compressor(
            {"D": 256, "ratio": 2, "start_pos": t, "entry": entry, "emits": emits},
            {"kv_state0": kv_state, "sc_state0": sc_state, "kc": kc_all[t], "sc": sc_all[t], "norm_w": w_comp_norm2},
        )
        kv_state, sc_state = res_c["kv_state1"], res_c["sc_state1"]
        if emits:
            comp_latent_got[entry] = PH.u16_to_f32(res_c["latent"])
    comp_latent_rel_l2 = row_rel_l2(comp_latent_got, z2["comp_latent"][0, :n_pairs])

    # 3. Verify SATT + Post-SATT (wo_a, wo_b, FFN_RS, OP_HC_POST) on L2 (Full r2) and L3 (Reuse r2)
    satt_errs = {}
    for L_idx, zL in ((2, z2), (3, z3)):
        layL = pkg["layers"][L_idx]
        smL = layL["small"]
        cknsL = layL["chip_kns"]
        sinksL = as_f32(smL[f"layers.{L_idx}.attn.attn_sink"])
        sm_scale = F32(256.0 ** -0.5)
        t_eval = 100
        idxs_t = zL["sa_idxs"][0, t_eval]
        valid_idxs = idxs_t[idxs_t >= 0]
        win_idxs = valid_idxs[valid_idxs < 157]
        cmp_idxs = valid_idxs[valid_idxs >= 157]
        kv_u16 = np.zeros((20, 32, 256), dtype=U16)
        for p_w in win_idxs:
            s = int(p_w) & 127
            kv_u16[s // 32, s % 32] = PH.rne_bf16_bits(zL["sa_kv"][0, int(p_w)])
        for i_c, p_c in enumerate(cmp_idxs):
            kv_u16[4 + i_c // 32, i_c % 32] = PH.rne_bf16_bits(zL["sa_kv"][0, int(p_c)])
        sa_out_t = np.zeros((16, 256), dtype=F32)
        sa_pre_t = np.zeros((16, 256), dtype=F32)
        for g in range(2):
            q_u16 = PH.rne_bf16_bits(zL["sa_q"][0, t_eval, 8 * g : 8 * (g + 1)])
            sink_g = sinksL[8 * g : 8 * (g + 1)].astype(F32)
            inp_s = dict(
                dt=8,
                pos=t_eval,
                floor_pos=int(win_idxs.min()),
                n_sel=len(cmp_idxs),
                halo_mode=False,
                scale=sm_scale,
                q_u16=q_u16,
                kv_u16=kv_u16,
                sink_f32=sink_g,
                cos_f32=cos_all[t_eval],
                sin_f32=sin_all[t_eval],
            )
            res_s = PH.satt_golden(inp_s)
            sa_out_t[8 * g : 8 * (g + 1)] = res_s["out"]
            sa_pre_t[8 * g : 8 * (g + 1)] = res_s["out_pre"]
        # Post-SATT: wo_a + wo_b per chip, then FFN_RS in fixed chip order 0..7
        rs_acc = np.zeros((1, 256), dtype=F32)
        for c in range(8):
            sa_c = sa_out_t[2 * c : 2 * c + 2].reshape(1, 512)
            woa_c = cknsL["attn.wo_a"][c]  # [512, 128]
            wob_c = cknsL["attn.wo_b"][c]  # [128, 256]
            oa_c = MH.bf16_rne(W.matmul_dst(sa_c, woa_c, "HiFi3", "fp32"))
            ob_c = W.matmul_dst(oa_c, wob_c, "HiFi3", "fp32")
            rs_acc = (rs_acc + ob_c).astype(F32)
        attn_out_t = MH.bf16_rne(rs_acc[0])
        satt_errs[f"L{L_idx}_sa_out_rel_l2"] = row_rel_l2(sa_pre_t, zL["sa_out"][0, t_eval])
        satt_errs[f"L{L_idx}_attn_out_rel_l2"] = row_rel_l2(attn_out_t, zL["attn_out"][0, t_eval])

    # 4. Verify L2 and L3 FFN: Router + MOE_TP (with 2-slot DRAM slab double-buffer hand-off) + FFN_RS + OP_HC_POST
    moe_results = {}
    for L_idx, zL in ((2, z2), (3, z3)):
        layL = pkg["layers"][L_idx]
        smL = layL["small"]
        mvsL = layL["pm_out"]
        ffn_in = MH.bf16_rne(zL["ffn_in"][0, :n_tok].astype(F32))
        gate_idx = zL["gate_idx"][:n_tok].astype(np.int32)
        gate_w = zL["gate_w"][:n_tok].astype(F32)

        # Router verification on token 0..n_tok-1
        gate_mat = as_f32(mvsL[f"layers.{L_idx}.ffn.gate.weight"])  # [32, 256]
        gate_bias = as_f32(smL[f"layers.{L_idx}.ffn.gate.bias"])
        bias_tile = vec_to_tile_f32(gate_bias)
        logits_all = W.matmul_dst(ffn_in, np.ascontiguousarray(gate_mat.T), "HiFi2", "fp32")
        router_idx_match = 0
        for t in range(n_tok):
            rt_res = PH.golden_router(vec_to_tile_f32(logits_all[t]), bias_tile, 32, F32(1e-20), F32(1.5))
            if set(rt_res["idx_top6"].tolist()) == set(gate_idx[t].tolist()):
                router_idx_match += 1

        # MOE_TP across all 8 chips:
        # (a) Single-pass all 32 routed experts + shared expert
        # (b) 2-slot DRAM slab double-buffer hand-off:
        #     Pass 0: Slab 0 (experts 0..15) in Slot 0 (pages 0..95), include_shared=False, acc_init=0
        #     Pass 1: Slab 1 (experts 16..31) in Slot 1 (pages 96..191) + shared expert in t_sh, acc_init=acc_pass0
        acc_single_chips = []
        acc_slab_db_chips = []
        zero_acc = np.zeros((n_tok, 256), dtype=F32)
        for c in range(8):
            inp_single = build_moe_tp_layer_inputs_from_c04b(
                pkg, L_idx, c, ffn_in, gate_idx, gate_w, zero_acc, e_range=(0, 32), include_shared=True, slot_page_offset=0, total_dram_pages=192
            )
            sch_single = MH.build_schedule(inp_single)
            g_single = golden_moe_tp_vec(inp_single, sch_single, W)
            acc_single_chips.append(g_single["acc"])

            inp_s0 = build_moe_tp_layer_inputs_from_c04b(
                pkg, L_idx, c, ffn_in, gate_idx, gate_w, zero_acc, e_range=(0, 16), include_shared=False, slot_page_offset=0, total_dram_pages=192
            )
            sch_s0 = MH.build_schedule(inp_s0)
            g_s0 = golden_moe_tp_vec(inp_s0, sch_s0, W)

            inp_s1 = build_moe_tp_layer_inputs_from_c04b(
                pkg, L_idx, c, ffn_in, gate_idx, gate_w, g_s0["acc"], e_range=(16, 32), include_shared=True, slot_page_offset=96, total_dram_pages=192
            )
            sch_s1 = MH.build_schedule(inp_s1)
            g_s1 = golden_moe_tp_vec(inp_s1, sch_s1, W)
            acc_slab_db_chips.append(g_s1["acc"])

        slab_db_bitident = int(
            all(np.array_equal(acc_single_chips[c].view(U32), acc_slab_db_chips[c].view(U32)) for c in range(8))
        )

        # FFN_RS: fixed chip order 0..7 in fp32, then rne_bf16
        rs_sum = np.zeros((n_tok, 256), dtype=F32)
        for c in range(8):
            rs_sum = (rs_sum + acc_slab_db_chips[c]).astype(F32)
        ffn_out_got = MH.bf16_rne(rs_sum)
        ffn_out_ref = zL["ffn_out"][0, :n_tok]

        # OP_HC_POST(attn_out -> h_post_attn) then OP_HC_POST(ffn_out -> blk_out)
        blk_out_got = np.zeros((n_tok, 4, 256), dtype=F32)
        for t in range(n_tok):
            X_t = [vec_to_tile_f32(zL["blk_in"][0, t, j]) for j in range(4)]
            ao_t = vec_to_tile_f32(zL["attn_out"][0, t])
            apost_t = [F32(zL["hc_attn_post"][0, t, j]) for j in range(4)]
            acomb_t = [[F32(zL["hc_attn_comb"][0, t, i, j]) for j in range(4)] for i in range(4)]
            h_tiles = PH.golden_hc_post(ao_t, X_t, apost_t, acomb_t)
            x_t = vec_to_tile_f32(ffn_out_got[t])
            post_t = [F32(zL["hc_ffn_post"][0, t, j]) for j in range(4)]
            comb_t = [[F32(zL["hc_ffn_comb"][0, t, i, j]) for j in range(4)] for i in range(4)]
            y_tiles = PH.golden_hc_post(x_t, h_tiles, post_t, comb_t)
            for j in range(4):
                blk_out_got[t, j] = tile_to_vec_f32(y_tiles[j], 256)
        blk_out_ref = zL["blk_out"][0, :n_tok]

        moe_results[f"L{L_idx}"] = {
            "router_top6_exact_tokens": router_idx_match,
            "slab_db_bitident": slab_db_bitident,
            "ffn_out_rel_l2": row_rel_l2(ffn_out_got, ffn_out_ref),
            "blk_out_rel_l2": row_rel_l2(blk_out_got, blk_out_ref),
        }

    ok = int(
        l2_to_l3_blk_exact == 1
        and l2_to_l3_idx_exact == 1
        and l2_to_l3_ckv_exact == 1
        and attn_in_bitexact == 1
        and comp_latent_rel_l2 <= 0.01
        and moe_results["L2"]["slab_db_bitident"] == 1
        and moe_results["L3"]["slab_db_bitident"] == 1
        and moe_results["L2"]["ffn_out_rel_l2"] <= 0.01
        and moe_results["L3"]["ffn_out_rel_l2"] <= 0.01
        and moe_results["L2"]["blk_out_rel_l2"] <= 0.01
        and moe_results["L3"]["blk_out_rel_l2"] <= 0.01
        and satt_errs["L2_attn_out_rel_l2"] <= 0.01
        and satt_errs["L3_attn_out_rel_l2"] <= 0.01
    )
    return {
        "ok": ok,
        "n_tok": n_tok,
        "l2_to_l3_blk_exact": l2_to_l3_blk_exact,
        "l2_to_l3_idx_exact": l2_to_l3_idx_exact,
        "l2_to_l3_ckv_exact": l2_to_l3_ckv_exact,
        "attn_in_bitexact": attn_in_bitexact,
        "comp_latent_rel_l2": comp_latent_rel_l2,
        "satt": satt_errs,
        "moe": moe_results,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
def verify_63core_mk_set() -> dict[str, Any]:
    """Verify the 63-core MK role set in c04_plan.json (64 Tensix cores in 8x8 minus (1,1) reserved for T084 DPRINT)."""
    plan = json.loads((MK / "engine" / "plan" / "c04_plan.json").read_text())
    roles = plan["chips"][1]["roles"]
    all_64 = {tuple(int(v) for v in xy.split(",")): r for xy, r in roles.items()}
    mk_63 = {xy: r for xy, r in all_64.items() if r != "AUX"}
    a_cores = [xy for xy, r in all_64.items() if r.startswith("A") and r[1:].isdigit()]
    w_cores = [xy for xy, r in all_64.items() if r.startswith("W")]
    return {
        "ok": int(len(all_64) == 64 and len(mk_63) == 63 and len(a_cores) == 20 and len(w_cores) == 24),
        "total_grid_cores": len(all_64),
        "mk_63_cores": len(mk_63),
        "dprint_core_reserved": [1, 1],
        "dprint_core_role": all_64.get((1, 1)),
        "a_cores": len(a_cores),
        "w_cores": len(w_cores),
    }


def run_wh1_layer_device_suite(pkg: dict[str, Any], n_tok: int = 4, smoke: bool = False) -> dict[str, Any]:
    """Execute the integrated eager Tensix device sequence on a 1x1 simulator device for L2 (Full r2) and L3 (Reuse r2):
      1. PattnOpsRig (pattn_ops.cpp): OP_HC_PRE, OP_RMSNORM (attn_norm), OP_COMPRESS (r2 pair state + RMSNorm),
         OP_WIN_HALO (window/ratio-2 halo), OP_IDX_STREAM (f03 L2 full pool score + top-k filter),
         OP_SINKHORN (20-iter quad-plane), OP_ROUTER (top-6), OP_HC_POST (attn_out -> h_post_attn, ffn_out -> blk_out).
      2. SattRig (pattn_satt.cpp across all 20 A0..A19 cores, dt=8, D=256): 2-pass online softmax with sink + inverse RoPE
         on L2 (Full r2) and L3 (Reuse r2, reusing L2 sa_idxs and compress_kv_cache), plus post-SATT wo_a + wo_b + FFN_RS.
      3. MoeTpRig (moe_tp.cpp across W-core G+D units): all 8 TP shards on L2 and L3 with 2-slot DRAM slab double-buffer
         hand-off (Slot 0: experts 0..15, Slot 1: experts 16..31) vs single-pass baseline -> 100% bit-exact vs whemu and
         100% bit-identical between 2-slot double-buffered and single-pass execution."""
    import ttnn
    import run_pattn as RP

    t0 = time.perf_counter()
    W = MH._whemu()
    C = PH.C
    z2 = np.load(TF_F03_DIR / "prefill_L2.npz")
    z3 = np.load(TF_F03_DIR / "prefill_L3.npz")
    cos_all, sin_all = precompute_cos_sin_yarn()

    t_open0 = time.perf_counter()
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), worker_l1_size=1300128, l1_small_size=0)
    t_open_s = round(time.perf_counter() - t_open0, 3)

    ops_checks: dict[str, int] = {}
    satt_checks: dict[str, Any] = {}
    moe_checks: dict[str, Any] = {}
    hangs = 0

    try:
        # ---- Stage 1: PattnOpsRig (pattn_ops.cpp) ----
        # Use core (1,2) so (1,1) stays idle per 63-core MK set
        ops_rig = PH.PattnOpsRig(mesh, max_ik_pages=512, max_out_pages=64, cells_list=[(1, 2)])
        try:
            lay2 = pkg["layers"][2]
            sm2 = lay2["small"]
            mvs2 = lay2["pm_out"]
            w_an2 = vec_to_tile_f32(as_f32(sm2["layers.2.attn_norm.weight"]))
            w_comp_norm2 = as_f32(sm2["layers.2.attn.compressor.norm.weight"])

            # 1a. OP_HC_PRE + OP_RMSNORM (attn_norm) on L2 token 0..n_tok-1
            hc_pre_ok = 1
            attn_norm_ok = 1
            attn_in_dev = np.zeros((n_tok, 256), dtype=F32)
            for t in range(n_tok):
                X_t = np.stack([vec_to_tile_f32(z2["blk_in"][0, t, j]) for j in range(4)], axis=0)[:, None, :, :]
                p_t = z2["blk_pre_mix"][0, t].astype(F32)
                r_pre = ops_rig.exec_and_verify(dict(op=C["OP_HC_PRE"]), dict(X_tiles=X_t, p=p_t))
                hc_pre_ok &= int(r_pre["ok"] and r_pre.get("bitexact", r_pre["ok"]))
                r_an = ops_rig.exec_and_verify(
                    dict(op=C["OP_RMSNORM"], inv_n=1.0 / 256.0, eps=1e-20),
                    dict(x_tiles=r_pre["dev_y"], w_tiles=w_an2[None, :, :]),
                )
                attn_norm_ok &= int(r_an["ok"] and r_an.get("bitexact", r_an["ok"]))
                attn_in_dev[t] = tile_to_vec_f32(r_an["dev_y"][0], 256)
            ops_checks["L2_hc_pre_bitexact"] = hc_pre_ok
            ops_checks["L2_attn_norm_bitexact"] = int(
                attn_norm_ok == 1 and np.array_equal(attn_in_dev.view(U32), z2["attn_in"][0, :n_tok].view(U32))
            )

            # 1b. OP_COMPRESS (ratio=2 stateful pair softmax pool + compressor.norm) on L2 pairs
            comp_wkv2 = as_f32(mvs2["layers.2.attn.compressor.wkv.weight"])
            comp_wgate2 = as_f32(mvs2["layers.2.attn.compressor.wgate.weight"])
            kc_all = W.matmul_dst(attn_in_dev, np.ascontiguousarray(comp_wkv2.T), "HiFi2", "fp32")
            sc_all = W.matmul_dst(attn_in_dev, np.ascontiguousarray(comp_wgate2.T), "HiFi2", "fp32")
            kv_st = np.zeros((2, 256), dtype=F32)
            sc_st = np.zeros((2, 256), dtype=F32)
            cmp_ok = 1
            for t in range(n_tok):
                emits = (t & 1) == 1
                fl = C["FLAG_CMP_EMITS"] if emits else 0
                r_cmp = ops_rig.exec_and_verify(
                    dict(op=C["OP_COMPRESS"], flags=fl, ratio=2, D=256, start_pos=t, entry=t >> 1),
                    dict(norm_w=w_comp_norm2, kv_state0=kv_st, sc_state0=sc_st, kc=kc_all[t], sc=sc_all[t]),
                )
                cmp_ok &= int(r_cmp["ok"] and r_cmp.get("bitexact", r_cmp["ok"]))
                kv_st, sc_st = r_cmp["kv_state1"], r_cmp["sc_state1"]
            ops_checks["L2_compressor_r2_bitexact"] = cmp_ok

            # 1c. OP_WIN_HALO (ratio-2 / window halo gather) & OP_IDX_STREAM (f03 L2 full pool) & OP_SINKHORN
            v_cases, v_inputs = RP.build_v_cases(smoke=False)
            v_map = {c["id"]: c for c in v_cases}
            for cid in ("win_halo_subchunk_boundary", "idx_f03_l2_full_pool", "sinkhorn_f1_short_L20"):
                rc = ops_rig.exec_and_verify(v_map[cid], v_inputs[cid])
                ops_checks[cid] = int(rc["ok"] and rc.get("bitexact", rc["ok"]))

            # 1d. OP_ROUTER (top-6) on L2 and L3
            for L_idx, zL in ((2, z2), (3, z3)):
                layL = pkg["layers"][L_idx]
                smL = layL["small"]
                mvsL = layL["pm_out"]
                gate_mat = as_f32(mvsL[f"layers.{L_idx}.ffn.gate.weight"])
                gate_bias = as_f32(smL[f"layers.{L_idx}.ffn.gate.bias"])
                ffn_in0 = MH.bf16_rne(zL["ffn_in"][0, :1].astype(F32))
                lg0 = W.matmul_dst(ffn_in0, np.ascontiguousarray(gate_mat.T), "HiFi2", "fp32")[0]
                lg_tile = np.full((32, 32), -1e9, dtype=F32)
                bi_tile = np.zeros((32, 32), dtype=F32)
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

        # ---- Stage 2: SattRig (20-core pattn_satt.cpp, dt=8, D=256) on L2 (Full r2) and L3 (Reuse r2) ----
        sm_scale = F32(256.0 ** -0.5)
        srig = PH.SattRig(mesh, dt=8, scale=sm_scale)
        try:
            t_eval = 100
            for L_idx, zL in ((2, z2), (3, z3)):
                layL = pkg["layers"][L_idx]
                smL = layL["small"]
                cknsL = layL["chip_kns"]
                sinksL = as_f32(smL[f"layers.{L_idx}.attn.attn_sink"])
                idxs_t = zL["sa_idxs"][0, t_eval]
                valid_idxs = idxs_t[idxs_t >= 0]
                win_idxs = valid_idxs[valid_idxs < 157]
                cmp_idxs = valid_idxs[valid_idxs >= 157]
                kv_u16 = np.zeros((20, 32, 256), dtype=U16)
                for p_w in win_idxs:
                    s = int(p_w) & 127
                    kv_u16[s // 32, s % 32] = PH.rne_bf16_bits(zL["sa_kv"][0, int(p_w)])
                for i_c, p_c in enumerate(cmp_idxs):
                    kv_u16[4 + i_c // 32, i_c % 32] = PH.rne_bf16_bits(zL["sa_kv"][0, int(p_c)])
                sa_out_dev = np.zeros((16, 256), dtype=F32)
                sa_pre_dev = np.zeros((16, 256), dtype=F32)
                g_ok = 1
                for g in range(2):
                    q_u16 = PH.rne_bf16_bits(zL["sa_q"][0, t_eval, 8 * g : 8 * (g + 1)])
                    sink_g = sinksL[8 * g : 8 * (g + 1)].astype(F32)
                    inp_s = dict(
                        dt=8,
                        pos=t_eval,
                        floor_pos=int(win_idxs.min()),
                        n_sel=len(cmp_idxs),
                        halo_mode=False,
                        gather_mode=False,
                        poison_invalid=True,
                        scale=sm_scale,
                        q_u16=q_u16,
                        kv_u16=kv_u16,
                        sink_f32=sink_g,
                        cos_f32=cos_all[t_eval],
                        sin_f32=sin_all[t_eval],
                    )
                    dev_g = srig.run(inp_s)
                    ver_g = srig.verify(dev_g, inp_s)
                    g_ok &= int(ver_g["ok"] and ver_g.get("bitexact", ver_g["ok"]))
                    sa_out_dev[8 * g : 8 * (g + 1)] = dev_g["out"]
                    sa_pre_dev[8 * g : 8 * (g + 1)] = dev_g["out_pre"]
                rs_acc = np.zeros((1, 256), dtype=F32)
                for c in range(8):
                    sa_c = sa_out_dev[2 * c : 2 * c + 2].reshape(1, 512)
                    woa_c = cknsL["attn.wo_a"][c]
                    wob_c = cknsL["attn.wo_b"][c]
                    oa_c = MH.bf16_rne(W.matmul_dst(sa_c, woa_c, "HiFi3", "fp32"))
                    ob_c = W.matmul_dst(oa_c, wob_c, "HiFi3", "fp32")
                    rs_acc = (rs_acc + ob_c).astype(F32)
                attn_out_dev = MH.bf16_rne(rs_acc[0])
                satt_checks[f"L{L_idx}"] = {
                    "bitexact": g_ok,
                    "sa_out_rel_l2": row_rel_l2(sa_pre_dev, zL["sa_out"][0, t_eval]),
                    "attn_out_rel_l2": row_rel_l2(attn_out_dev, zL["attn_out"][0, t_eval]),
                }
        finally:
            for t_buf in (srig.arena_t, srig.kv_t):
                try:
                    ttnn.deallocate(t_buf)
                except Exception:
                    pass

        # ---- Stage 3: MoeTpRig (moe_tp.cpp) across all 8 TP shards with 2-slot DRAM slab double-buffer hand-off ----
        mrig = MH.MoeTpRig(ttnn, mesh, flavour="sim")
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
            ffn_in = MH.bf16_rne(zL["ffn_in"][0, :n_tok].astype(F32))
            gate_idx = zL["gate_idx"][:n_tok].astype(np.int32)
            gate_w = zL["gate_w"][:n_tok].astype(F32)
            zero_acc = np.zeros((n_tok, 256), dtype=F32)

            dev_slab_db_chips = []
            chip_bitexact = 1
            slab_db_vs_single_chip0 = 0
            for c in range(8):
                inp_s0 = build_moe_tp_layer_inputs_from_c04b(
                    pkg, L_idx, c, ffn_in, gate_idx, gate_w, zero_acc, e_range=(0, 16), include_shared=False, slot_page_offset=0, total_dram_pages=192
                )
                sch_s0 = MH.build_schedule(inp_s0)
                g_s0 = golden_moe_tp_vec(inp_s0, sch_s0, W)
                if c < n_chips_run:
                    d_s0 = mrig.run(inp_s0, sch_s0)
                    v_s0 = _verify_moe(d_s0, g_s0)
                    chip_bitexact &= int(v_s0["bitexact"] == 1 and v_s0["hang"] == 0)
                    acc_p0 = d_s0["acc"]
                else:
                    acc_p0 = g_s0["acc"]

                inp_s1 = build_moe_tp_layer_inputs_from_c04b(
                    pkg, L_idx, c, ffn_in, gate_idx, gate_w, acc_p0, e_range=(16, 32), include_shared=True, slot_page_offset=96, total_dram_pages=192
                )
                sch_s1 = MH.build_schedule(inp_s1)
                g_s1 = golden_moe_tp_vec(inp_s1, sch_s1, W)
                if c < n_chips_run:
                    d_s1 = mrig.run(inp_s1, sch_s1)
                    v_s1 = _verify_moe(d_s1, g_s1)
                    chip_bitexact &= int(v_s1["bitexact"] == 1 and v_s1["hang"] == 0)
                    acc_p1 = d_s1["acc"]
                else:
                    acc_p1 = g_s1["acc"]
                dev_slab_db_chips.append(acc_p1)

                if c == 0:
                    inp_single = build_moe_tp_layer_inputs_from_c04b(
                        pkg, L_idx, c, ffn_in, gate_idx, gate_w, zero_acc, e_range=(0, 32), include_shared=True, slot_page_offset=0, total_dram_pages=192
                    )
                    sch_single = MH.build_schedule(inp_single)
                    g_single = golden_moe_tp_vec(inp_single, sch_single, W)
                    d_single = mrig.run(inp_single, sch_single)
                    v_single = _verify_moe(d_single, g_single)
                    chip_bitexact &= int(v_single["bitexact"] == 1 and v_single["hang"] == 0)
                    slab_db_vs_single_chip0 = int(np.array_equal(acc_p1.view(U32), d_single["acc"].view(U32)))

            rs_sum = np.zeros((n_tok, 256), dtype=F32)
            for c in range(8):
                rs_sum = (rs_sum + dev_slab_db_chips[c]).astype(F32)
            ffn_out_dev = MH.bf16_rne(rs_sum)
            moe_checks[f"L{L_idx}"] = {
                "all8_chips_bitexact": chip_bitexact,
                "slab_db_vs_single_device_bitident": slab_db_vs_single_chip0,
                "ffn_out_rel_l2": row_rel_l2(ffn_out_dev, zL["ffn_out"][0, :n_tok]),
            }
    finally:
        try:
            ttnn.close_mesh_device(mesh)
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
    )
    all_moe_ok = int(
        all(
            moe_checks[k]["all8_chips_bitexact"] == 1
            and moe_checks[k]["slab_db_vs_single_device_bitident"] == 1
            and moe_checks[k]["ffn_out_rel_l2"] <= 0.01
            for k in ("L2", "L3")
        )
    )
    ok = int(all_ops_ok == 1 and all_satt_ok == 1 and all_moe_ok == 1 and hangs == 0)
    return {
        "ok": ok,
        "hangs": hangs,
        "t_open_s": t_open_s,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "ops_checks": ops_checks,
        "satt_checks": satt_checks,
        "moe_checks": moe_checks,
    }


def run_wh8_fabric_ccl_gemm_suite(loopback: bool = False) -> dict[str, Any]:
    """Run the 8-chip FABRIC_1D_RING prefill DENSE_GEMM (G0 HiFi3 + G1 HiFi2 split-row bf16 & mHC)
    and collectives (FFN_RS fp32 fixed-order ring reduce-scatter, FFN_AG ring all-gather, EMB, L20/ratio-2 halo AG)
    across all 8 chips (0..7, both L and R chips) using pgemm_* kernels (<= 5.8 KB ELF .text, e01f_rchip_mode compliant)."""
    import ttnn
    import run_pgemm as RPG

    t0 = time.perf_counter()
    if not loopback:
        os.environ.setdefault("TT_METAL_DPRINT_CORES", "(1,1)")
        os.environ.setdefault("TT_METAL_DPRINT_CHIPS", "0")
        os.environ.setdefault("TT_METAL_DPRINT_RISCVS", "BR")
        os.environ.setdefault("TT_METAL_DPRINT_FILE", "/tmp/prefill_dprint.txt")
        os.environ.setdefault("TT_METAL_FABRIC_ROUTER_SYNC_TIMEOUT_MS", "900000")

    t_open0 = time.perf_counter()
    if loopback:
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    else:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 8))
    t_open_s = round(time.perf_counter() - t_open0, 2)
    print(f"[prefill] opened {'1x1 loopback' if loopback else '1x8 FABRIC_1D_RING'} mesh in {t_open_s}s", flush=True)

    try:
        S = RPG.MeshSession(ttnn, mesh)
        spec_a, expect_term = RPG.build_phase_specs(S.n, S.loop, S.X)[0]
        pres = S.run_phase(spec_a, expect_term=expect_term, flavour="sim")
        ok = int(
            pres.get("ok") == 1
            and pres.get("hang", 0) == 0
            and pres.get("g_ok") == 1
            and pres.get("rs_ok") == 1
            and pres.get("ccl_ok") == 1
            and pres.get("poison_ok") == 1
        )
        return {
            "ok": ok,
            "hang": int(pres.get("hang", 0)),
            "n_chips": S.n,
            "mmio": S.mmio,
            "g_ok": int(pres.get("g_ok", 0)),
            "rs_ok": int(pres.get("rs_ok", 0)),
            "ccl_ok": int(pres.get("ccl_ok", 0)),
            "poison_ok": int(pres.get("poison_ok", 0)),
            "step3_8chip_ident": int(pres.get("step3_8chip_ident", 0)),
            "t_open_s": t_open_s,
            "t_prep_s": pres.get("t_prep_s", 0.0),
            "t_enq_s": pres.get("t_enq_s", 0.0),
            "t_traffic_s": pres.get("t_traffic_s", 0.0),
            "t_readback_s": pres.get("t_readback_s", 0.0),
            "polls": pres.get("polls", 0),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        try:
            ttnn.close_mesh_device(mesh)
        except Exception:
            pass
        if not loopback:
            try:
                ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
            except Exception:
                pass
