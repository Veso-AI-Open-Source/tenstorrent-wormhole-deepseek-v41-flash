#!/usr/bin/env python3
# mk41-selftest
"""Stages pf03_pattn_sim (--tier V) and pf04_pattn_cards (--tier S) -- prefill attention, indexer, compressor, Sinkhorn, Engram.

Gates:
  pf03_pattn_sim (--tier V, ttsim wh1):
    pattn_sim_bitexact == 1   all prefill-side ops & 20-core sparse attention bit-exact vs whemu, poison twins identical,
                              allinvalid_exact0 == 1, d7 pass-boundary invariance == 1, elf_census_ok == 1, trust_all == 1
    topk_filter_exact  == 1   streaming top-512 filter bit-exact vs whemu and 100% exact vs offline sort across all cases
    tie_storm_guard_ok == 1   exact tie counter across compactions; untriggered at <= limit, triggered at limit + 1 switching
                              to 2-pass 16-bit radix histogram select with 100% exact top-k output
    pattn_hangs        == 0   zero worker timeouts/aborts, all 5 RISCs reach DONE, zero deadman triggers

  pf04_pattn_cards (--tier S, Wormhole cards 1x1):
    gidx_exact_set_frac    >= 0.999   device streaming top-k set adjudicated against fp32 reference scores across f1/f5/f03
    s7_rowhead_p99         <= 0.005   20-core D=512 sparse attention per-(row, head) rel L2 p99 vs fp64 F9a reference
    s2_prefill_comb_maxabs <= 5e-05   token-parallel Sinkhorn comb maxabs vs fp64 reference across f1_short & f1_long (incl. L39)
    Target (reported): idx_ns_per_pair_chip <= 0.66
"""
import sys

TIERS_WRITTEN = {"V", "S"}


def _tier(argv):
    for i, a in enumerate(argv):
        if a == "--tier" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--tier="):
            return a.split("=", 1)[1]
    return "V"


if "--selftest" in sys.argv:
    sys.exit(0 if _tier(sys.argv) in TIERS_WRITTEN else 3)

import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = os.path.dirname(HERE)
MK = os.path.dirname(KERNELS)
ROOT = os.path.dirname(MK)
for _p in (HERE, os.path.join(MK, "engine"), os.path.join(MK, "tests"), os.path.join(KERNELS, "census")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pattn_host as H  # noqa: E402
from replay.rio import SafeTensors  # noqa: E402

C = H.C
F32 = np.float32
SMOKE = "--smoke" in sys.argv or os.environ.get("MK_PATTN_SMOKE") == "1"
ONLY = [c for a in sys.argv if a.startswith("--only=") for c in a[len("--only="):].split(",") if c]
WORKERS = int(os.environ.get("MK_PATTN_WORKERS", "1"))
CASE_TIMEOUT_S = float(os.environ.get("MK_PATTN_CASE_TIMEOUT_S", "600"))
SUITE_LIMIT_S = float(os.environ.get("MK_PATTN_SUITE_LIMIT_S", "3600"))

DATA = os.path.join(HERE, "_data")
RAW = os.path.join(DATA, "raw")
WDIR = os.path.join(DATA, "workers")
METRICS = os.environ.get("MK_METRICS", os.path.join(DATA, "metrics_dev.json"))

FILES = [
    "mk/kernels/pattn/pattn_common.hpp",
    "mk/kernels/pattn/pattn_sfpu.hpp",
    "mk/kernels/pattn/pattn_ops.cpp",
    "mk/kernels/pattn/pattn_satt.cpp",
    "mk/kernels/pattn/pattn_host.py",
    "mk/kernels/pattn/run_pattn.py",
    "mk/kernels/pattn/.gitignore",
]

T0 = time.time()


def log(*a):
    print(f"[run_pattn +{time.time() - T0:6.1f}s]", *a, flush=True)


def sha16_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] if os.path.exists(p) else None


def git_prov():
    def run(args):
        return subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT] + args,
                              capture_output=True, text=True, timeout=30).stdout.strip()
    return {
        "head": run(["rev-parse", "HEAD"])[:12],
        "dirty": run(["status", "--porcelain", "mk/kernels/pattn"]).splitlines(),
    }


def jsonable(o):
    if isinstance(o, np.generic):
        return jsonable(o.item())
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, float) and not np.isfinite(o):
        return None if np.isnan(o) else ("+inf" if o > 0 else "-inf")
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    return o


_SNAP = None
_ST = None
_IDX_FX = {}


def get_safetensors():
    global _SNAP, _ST
    if _ST is None:
        snaps = sorted(
            glob.glob("/host_home/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*")
            + glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*"))
        )
        _SNAP = snaps[-1]
        _ST = SafeTensors(_SNAP)
    return _SNAP, _ST


def load_st(name):
    _, st = get_safetensors()
    b, dt, sh = st.raw(name)
    if dt == "F32":
        return np.frombuffer(b, dtype=np.float32).reshape(sh).copy()
    elif dt == "BF16":
        u16 = np.frombuffer(b, dtype=np.uint16).reshape(sh)
        return (u16.astype(np.uint32) << 16).view(np.float32).copy()
    raise ValueError(dt)


def load_st_u16(name):
    _, st = get_safetensors()
    b, dt, sh = st.raw(name)
    if dt == "BF16":
        return np.frombuffer(b, dtype=np.uint16).reshape(sh).copy()
    elif dt == "F32":
        f = np.frombuffer(b, dtype=np.float32).reshape(sh)
        return (H.f32_bits(f) >> 16).astype(np.uint16).copy()
    raise ValueError(dt)


def get_idx_fx(set_name):
    if set_name not in _IDX_FX:
        d = os.path.join(KERNELS, "indexer", "data")
        j = json.load(open(os.path.join(d, f"idx_fx_{set_name}.json")))
        z = np.load(os.path.join(d, f"idx_fx_{set_name}.npz"))
        _IDX_FX[set_name] = (j, z)
    return _IDX_FX[set_name]


def idx_fx_arrays(z, cid):
    p = cid + "/"
    return {k[len(p):]: z[k] for k in z.files if k.startswith(p)}


def rope_cos_sin_1d(pos, theta=10000.0, d=64):
    idx = np.arange(0, d, 2, dtype=np.float32)
    freqs = np.float32(pos) / (np.float32(theta) ** (idx / np.float32(d)))
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def rope_cos_sin_tiles(pos, theta=10000.0, d=64):
    c1, s1 = rope_cos_sin_1d(pos, theta=theta, d=d)
    c_row = np.repeat(c1, 2)
    s_row = np.repeat(s1, 2)
    c_tiles = np.stack([np.broadcast_to(c_row[:32], (32, 32)).copy(),
                        np.broadcast_to(c_row[32:], (32, 32)).copy()])
    s_tiles = np.stack([np.broadcast_to(s_row[:32], (32, 32)).copy(),
                        np.broadcast_to(s_row[32:], (32, 32)).copy()])
    return c_tiles, s_tiles


def w_shard_cells():
    plan = json.load(open(H.PLAN))
    roles = plan["chips"][1]["roles"]
    by_idx = {}
    for xy, name in roles.items():
        m = re.fullmatch(r"W(\d+)r?", name)
        if m and int(m.group(1)) < 8:
            x, y = (int(v) for v in xy.split(","))
            by_idx[int(m.group(1))] = (x, y)
    if len(by_idx) == 8:
        return [by_idx[i] for i in range(8)]
    return H.satt_cells()[:8]


# =====================================================================================================================
# 1. V-Tier Case Suite Builder (used by pf03_pattn_sim and pf04_pattn_cards X1)
# =====================================================================================================================
def build_v_cases(smoke=False):
    cases = []
    inputs = {}
    rng = np.random.default_rng(20261029)

    def add(cid, kind, spec, inp):
        c = dict(id=cid, kind=kind, **spec)
        cases.append(c)
        inputs[cid] = inp

    f1_p2 = np.load(os.path.join(MK, "fixtures", "f1_short", "prefill_L2.npz"))
    f1_p20 = np.load(os.path.join(MK, "fixtures", "f1_short", "prefill_L20.npz"))
    f1_l39 = np.load(os.path.join(MK, "fixtures", "f1_long", "prefill_L39.npz"))
    j_f1, z_f1 = get_idx_fx("f1")
    j_f5, z_f5 = get_idx_fx("f5")
    j_f03, z_f03 = get_idx_fx("f03")

    # 1. ATTN_A SP all-64-heads chain at reduced dims (mixes mv_rs8 + Sinkhorn + hc_pre + attn_norm +
    #    wq_a + q_norm + wq_b (8 head groups = 64 heads) + RoPE + wkv + kv_norm + RoPE + r2 compressor)
    blk2_0 = f1_p2["blk_in"][0, 0, :, :1024].reshape(4, 1, 32, 32).astype(F32)
    x_rs8_u16 = (H.f32_bits(blk2_0.reshape(-1)[:128]) >> 16).astype(np.uint16)
    W_mix_u16 = load_st_u16("layers.2.hc_attn_fn")[:24, :128].T.copy()
    W_mix_pad = np.zeros((128, 32), np.uint16)
    W_mix_pad[:, :24] = W_mix_u16
    sc2 = load_st("layers.2.hc_attn_scale")
    base2 = load_st("layers.2.hc_attn_base")
    w_an2 = load_st("layers.2.attn_norm.weight")[:1024].reshape(1, 32, 32)
    wq_a_u16 = (H.f32_bits(rng.standard_normal((128, 128)).astype(F32) * 0.1) >> 16).astype(np.uint16)
    wkv_u16 = (H.f32_bits(rng.standard_normal((128, 128)).astype(F32) * 0.1) >> 16).astype(np.uint16)
    wq_b_groups_u16 = [
        (H.f32_bits(rng.standard_normal((128, 128)).astype(F32) * 0.1) >> 16).astype(np.uint16)
        for _ in range(8)
    ]
    w_qn2 = np.ones((1, 32, 32), F32)
    w_kvn2 = np.ones((1, 32, 32), F32)
    c_tiles_p0, s_tiles_p0 = rope_cos_sin_tiles(0, theta=10000.0, d=64)
    cmp_arr0 = idx_fx_arrays(z_f03, "f03cmp_dec1_L2")
    cmp_arr1 = idx_fx_arrays(z_f03, "f03cmp_dec2_L2")

    add("attn_a_sp_all64_heads_chain", "chain_attn_a", dict(rig="ops"), dict(
        X_mhc_tiles=[blk2_0[c, 0] for c in range(4)],
        X_pre_tiles=blk2_0,
        x_rs8_u16=x_rs8_u16,
        W_mix_u16=W_mix_pad,
        sc2=sc2,
        base2=base2,
        w_an2=w_an2,
        wq_a_u16=wq_a_u16,
        wkv_u16=wkv_u16,
        wq_b_groups_u16=wq_b_groups_u16,
        w_qn2=w_qn2,
        w_kvn2=w_kvn2,
        c_tiles=c_tiles_p0,
        s_tiles=s_tiles_p0,
        cmp_arr0=cmp_arr0,
        cmp_arr1=cmp_arr1,
    ))

    # 2. OP_WIN_HALO window ring & 127-row sub-chunk/pass-boundary halo assembly
    dram_win = (np.arange(384 * 128, dtype=np.uint16).reshape(384, 128) * np.uint16(13) + np.uint16(7)) & np.uint16(0x7BFF)
    add("win_halo_subchunk0", "ops",
        dict(rig="ops", op=C["OP_WIN_HALO"], p=47, floor_pos=0, base_pos=0, halo_mode=1),
        dict(dram_rows_u16=dram_win))
    add("win_halo_subchunk_boundary", "ops",
        dict(rig="ops", op=C["OP_WIN_HALO"], p=300, floor_pos=0, base_pos=173, halo_mode=1),
        dict(dram_rows_u16=dram_win))
    add("win_halo_pass_boundary", "ops",
        dict(rig="ops", op=C["OP_WIN_HALO"], p=220, floor_pos=0, base_pos=93, halo_mode=0),
        dict(dram_rows_u16=dram_win))
    add("win_halo_tail_swa_floor", "ops",
        dict(rig="ops", op=C["OP_WIN_HALO"], p=540, floor_pos=512, base_pos=512, halo_mode=1),
        dict(dram_rows_u16=dram_win))

    # 3. OP_IDX_STREAM scoring + streaming top-512 filter + compaction + tie-storm guard + cand blocks + poison twin
    a_f1 = idx_fx_arrays(z_f1, "f1_dec0_L2")
    add("idx_f1_l2_score_filter", "ops",
        dict(rig="ops", op=C["OP_IDX_STREAM"],
             flags=C["FLAG_IDX_SCORE"] | C["FLAG_IDX_FILTER"] | C["FLAG_IDX_DUMP_TILES"],
             n_tiles=2, n_c=64, k_target=32, surv_cap=128, tie_storm_limit=2048),
        dict(q_u16=a_f1["q"], w_u16=a_f1["w"], ik_u16=a_f1["ik"][:64]))

    a_f03 = idx_fx_arrays(z_f03, "f03_dec3_L2")
    m_f03 = j_f03["f03_dec3_L2"]
    n_c_f03 = int(m_f03["n_c"])
    nt_f03 = (n_c_f03 + 31) // 32
    ik_f03_pad = np.zeros((nt_f03 * 32, C["D_IDX"]), np.uint16)
    ik_f03_pad[:n_c_f03] = a_f03["ik"][:n_c_f03]
    add("idx_f03_l2_full_pool", "ops",
        dict(rig="ops", op=C["OP_IDX_STREAM"],
             flags=C["FLAG_IDX_SCORE"] | C["FLAG_IDX_FILTER"] | C["FLAG_IDX_CAND_SRC"] | C["FLAG_IDX_DUMP_TILES"],
             n_tiles=nt_f03, n_c=n_c_f03, k_target=int(m_f03["k"]), surv_cap=128,
             tie_storm_limit=2048, topk_blocks=int(m_f03["topk_blocks"])),
        dict(q_u16=a_f03["q"], w_u16=a_f03["w"], ik_u16=ik_f03_pad))

    a_f5_20 = idx_fx_arrays(z_f5, "f5_dec0_L20")
    add("idx_f5_l20_cand_src", "ops",
        dict(rig="ops", op=C["OP_IDX_STREAM"],
             flags=C["FLAG_IDX_SCORE"] | C["FLAG_IDX_FILTER"] | C["FLAG_IDX_CAND_SRC"],
             n_tiles=8, n_c=256, k_target=64, surv_cap=128, tie_storm_limit=2048, topk_blocks=16),
        dict(q_u16=a_f5_20["q"], w_u16=a_f5_20["w"], ik_u16=a_f5_20["ik"][:256]))

    a_f5_24 = idx_fx_arrays(z_f5, "f5_dec0_L24")
    cand_24 = a_f5_24["cand"].astype(np.uint8)[::8][:32].copy()
    cand_24[-1] = 1
    add("idx_f5_l24_reindex_cand", "ops",
        dict(rig="ops", op=C["OP_IDX_STREAM"],
             flags=C["FLAG_IDX_SCORE"] | C["FLAG_IDX_FILTER"] | C["FLAG_IDX_USE_CAND"],
             n_tiles=8, n_c=256, k_target=64, surv_cap=128, tie_storm_limit=2048, poison_invalid=False),
        dict(q_u16=a_f5_24["q"], w_u16=a_f5_24["w"], ik_u16=a_f5_24["ik"][:256], cand_bits=cand_24))

    add("idx_f5_l24_poison_twin", "ops",
        dict(rig="ops", op=C["OP_IDX_STREAM"],
             flags=C["FLAG_IDX_SCORE"] | C["FLAG_IDX_FILTER"] | C["FLAG_IDX_USE_CAND"],
             n_tiles=8, n_c=256, k_target=64, surv_cap=128, tie_storm_limit=2048,
             poison_invalid=True, twin="idx_f5_l24_reindex_cand"),
        dict(q_u16=a_f5_24["q"], w_u16=a_f5_24["w"], ik_u16=a_f5_24["ik"][:256], cand_bits=cand_24))

    sc_comp = (H.f32_bits(np.linspace(20.0, 1.0, 3500, dtype=F32)) >> 16).astype(np.uint16)
    add("idx_stream_compaction_heavy", "ops",
        dict(rig="ops", op=C["OP_IDX_STREAM"], flags=C["FLAG_IDX_FILTER"],
             n_c=3500, k_target=512, surv_cap=1024, tie_storm_limit=2048),
        dict(scores_u16=sc_comp))

    sc_untrig = np.full(2600, 0x3F00, dtype=np.uint16)
    sc_untrig[:2048] = 0x3F80
    sc_untrig[2048:2548] = 0x4000
    add("idx_tie_storm_untriggered", "ops",
        dict(rig="ops", op=C["OP_IDX_STREAM"], flags=C["FLAG_IDX_FILTER"],
             n_c=2600, k_target=512, surv_cap=1024, tie_storm_limit=2048,
             expect_ties=2048, expect_trig=0),
        dict(scores_u16=sc_untrig))

    sc_zero = np.zeros(2600, dtype=np.uint16)
    add("idx_tie_storm_triggered_zero_relu", "ops",
        dict(rig="ops", op=C["OP_IDX_STREAM"], flags=C["FLAG_IDX_FILTER"],
             n_c=2600, k_target=512, surv_cap=1024, tie_storm_limit=2048,
             expect_ties=2049, expect_trig=1),
        dict(scores_u16=sc_zero))

    sc_const = np.full(3000, 0x3F00, dtype=np.uint16)
    sc_const[200:2300] = 0x3F80
    sc_const[2300:2700] = 0x4000
    add("idx_tie_storm_triggered_const_score", "ops",
        dict(rig="ops", op=C["OP_IDX_STREAM"], flags=C["FLAG_IDX_FILTER"],
             n_c=3000, k_target=512, surv_cap=1024, tie_storm_limit=2048,
             expect_ties=2049, expect_trig=1),
        dict(scores_u16=sc_const))

    # 4. OP_COMPRESS r2 odd-length pass boundary invariance (d7) + L20KV r1 owner sharding
    add("cmp_r2_pass_boundary_odd", "cmp_pass_boundary", dict(rig="ops"),
        dict(arr0=cmp_arr0, arr1=cmp_arr1, meta0=j_f03["f03cmp_dec1_L2"], meta1=j_f03["f03cmp_dec2_L2"]))

    cmp_r1_arr = idx_fx_arrays(z_f03, "f03cmp_dec0_L6")
    cmp_r1_meta = j_f03["f03cmp_dec0_L6"]
    add("cmp_r1_l20kv_owner_sharding", "ops",
        dict(rig="ops", op=C["OP_COMPRESS"], flags=C["FLAG_CMP_EMITS"],
             ratio=1, D=int(cmp_r1_arr["norm_w"].size), start_pos=int(cmp_r1_meta["start_pos"]), entry=25),
        dict(norm_w=cmp_r1_arr["norm_w"], kv_bf16=cmp_r1_arr["kv_bf16"]))

    # 5. OP_SINKHORN token-parallel planes (f1_short L20 + f1_long L39 1024 tokens with 31 colsum < 1e-3 tokens)
    fn20 = load_st("layers.20.hc_attn_fn")
    sc20 = load_st("layers.20.hc_attn_scale")
    base20 = load_st("layers.20.hc_attn_base")
    blk20_48 = f1_p20["blk_in"][0, :48].reshape(48, 20480)
    rinv20_48 = 1.0 / np.sqrt(np.mean(blk20_48 ** 2, axis=1) + 1e-20)
    m_p20_48 = ((blk20_48 @ fn20.T).T * rinv20_48[None, :]).astype(F32)
    m_p20_256 = np.broadcast_to(m_p20_48[:, :1], (24, 256)).copy()
    m_p20_256[:, :48] = m_p20_48
    add("sinkhorn_f1_short_L20", "ops",
        dict(rig="ops", op=C["OP_SINKHORN"], nb=1, nv=8, iters=20, eps=1e-6),
        dict(m24=m_p20_256, scale=sc20, base=base20))

    fn39 = load_st("layers.39.hc_attn_fn")
    sc39 = load_st("layers.39.hc_attn_scale")
    base39 = load_st("layers.39.hc_attn_base")
    blk39_all = f1_l39["blk_in"][0, :1024].reshape(1024, 20480)
    rinv39_all = 1.0 / np.sqrt(np.mean(blk39_all ** 2, axis=1) + 1e-20)
    m_l39 = ((blk39_all @ fn39.T).T * rinv39_all[None, :]).astype(F32)
    add("sinkhorn_f1_long_L39_1024tok", "ops",
        dict(rig="ops", op=C["OP_SINKHORN"], nb=4, nv=8, iters=20, eps=1e-6),
        dict(m24=m_l39, scale=sc39, base=base39))

    # 6. OP_ENGRAM (dequant + image mask + 2-phase 4-head gate) and OP_ROUTER (top-6)
    raw_eng = rng.integers(0, 256, size=(16, 264), dtype=np.uint8)
    h_eng = H.rne_bf16(rng.standard_normal((4, 2, 32, 32)).astype(F32))
    k_eng = H.rne_bf16(rng.standard_normal((4, 2, 32, 32)).astype(F32))
    w_eng = H.rne_bf16(rng.uniform(0.5, 1.5, (4, 2, 32, 32)).astype(F32))
    v_eng = H.rne_bf16(rng.standard_normal((2, 32, 32)).astype(F32))
    add("engram_dequant_imgmask_and_gate", "ops",
        dict(rig="ops", op=C["OP_ENGRAM"],
             flags=C["FLAG_ENG_DEQUANT"] | C["FLAG_ENG_IMG_MASK"] | C["FLAG_ENG_GATE"],
             nrows=16, img_mask=0x5533, nt=2, nc=4, inv_n=1.0 / 2048.0, eps=1e-20, sdim=1.0 / np.sqrt(128.0), clampv=1e-4),
        dict(raw_rows_u8=raw_eng, h_tiles=h_eng, k_tiles=k_eng, w_tiles=w_eng, v_tiles=v_eng))

    gw20 = load_st("layers.20.ffn.gate.weight")
    gb20 = load_st("layers.20.ffn.gate.bias")
    lg20_raw = f1_p20["ffn_in"][0, 0] @ gw20.T
    lg_tile = np.full((32, 32), -1e9, F32)
    bi_tile = np.zeros((32, 32), F32)
    lg_tile.ravel()[:384] = lg20_raw
    bi_tile.ravel()[:384] = gb20
    add("router_f1_prefill_L20_top6", "ops",
        dict(rig="ops", op=C["OP_ROUTER"], n_valid=384, eps=1e-20, rscale=1.5),
        dict(logits_tile=lg_tile, bias_tile=bi_tile))

    # 7. SattRig 20-core pattn_satt.cpp cases (dt = 4, D = 128)
    # Slice f1_short prefill_L2 row 47 to D = 128 (first 64 nope cols + last 64 rope cols)
    sa_q_full = f1_p2["sa_q"][0, 47]  # [64, 512]
    sa_kv_full = f1_p2["sa_kv"][0]    # [72, 512]
    sa_sink_full = f1_p2["sa_sink"]   # [64]
    cols_128 = np.concatenate([np.arange(0, 64), np.arange(448, 512)])
    q_all64_u16 = (H.f32_bits(sa_q_full[:, cols_128]) >> 16).astype(np.uint16)  # [64, 128]
    kv_72_u16 = (H.f32_bits(sa_kv_full[:, cols_128]) >> 16).astype(np.uint16)   # [72, 128]
    kv_satt_l2 = np.zeros((20, 32, 128), np.uint16)
    for s in range(48):
        kv_satt_l2[s // 32, s % 32] = kv_72_u16[s]
    for s in range(24):
        kv_satt_l2[4 + s // 32, s % 32] = kv_72_u16[48 + s]
    cos47, sin47 = rope_cos_sin_1d(47, theta=10000.0, d=64)
    wo_a_u16 = (H.f32_bits(rng.standard_normal((128, 128)).astype(F32) * 0.1) >> 16).astype(np.uint16)
    wo_b_u16 = (H.f32_bits(rng.standard_normal((128, 128)).astype(F32) * 0.1) >> 16).astype(np.uint16)

    add("satt_f1_l2_all64_heads", "satt_all64", dict(rig="satt", dt=4, pos=47, floor_pos=0, n_sel=24), dict(
        q_all64_u16=q_all64_u16,
        kv_u16=kv_satt_l2,
        sink_all64=sa_sink_full.astype(F32),
        cos_f32=cos47,
        sin_f32=sin47,
        wo_a_u16=wo_a_u16,
        wo_b_u16=wo_b_u16,
        R_tiles=blk2_0,
        post=f1_p2["hc_attn_post"][0, 47].astype(F32),
        comb=f1_p2["hc_attn_comb"][0, 47].astype(F32),
    ))

    def make_syn_satt_inp(seed, pos, floor_pos, n_sel, base_pos=None, halo_mode=False, gather_mode=False, poison_invalid=False):
        r_s = np.random.default_rng(seed)
        q_u16 = (H.f32_bits(r_s.standard_normal((8, 128)).astype(F32) * 0.25) >> 16).astype(np.uint16)
        kv_u16 = (H.f32_bits(r_s.standard_normal((20, 32, 128)).astype(F32) * 0.25) >> 16).astype(np.uint16)
        sink_f32 = r_s.uniform(-2.0, 1.0, 8).astype(F32)
        cos_f, sin_f = rope_cos_sin_1d(max(pos, 0), theta=10000.0, d=64)
        return dict(
            dt=4, pos=pos, floor_pos=floor_pos, n_sel=n_sel,
            base_pos=floor_pos if base_pos is None else base_pos,
            halo_mode=halo_mode, gather_mode=gather_mode, poison_invalid=poison_invalid,
            scale=F32(1.0 / np.sqrt(128.0)),
            q_u16=q_u16, kv_u16=kv_u16, sink_f32=sink_f32, cos_f32=cos_f, sin_f32=sin_f,
        )

    add("satt_halo_subchunk_boundary", "satt", dict(rig="satt"),
        make_syn_satt_inp(701, pos=300, floor_pos=0, n_sel=64, base_pos=173, halo_mode=True, poison_invalid=True))

    add("satt_gather_scrambled_pages", "satt", dict(rig="satt"),
        make_syn_satt_inp(702, pos=200, floor_pos=0, n_sel=120, gather_mode=True, poison_invalid=False))

    add("satt_gather_poison_twin", "satt", dict(rig="satt", twin="satt_gather_scrambled_pages"),
        make_syn_satt_inp(702, pos=200, floor_pos=0, n_sel=120, gather_mode=True, poison_invalid=True))

    add("satt_all_invalid_exact_zero", "satt", dict(rig="satt"),
        make_syn_satt_inp(703, pos=0, floor_pos=10, n_sel=0, poison_invalid=True))

    add("satt_tail_swa_floor", "satt", dict(rig="satt"),
        make_syn_satt_inp(704, pos=540, floor_pos=512, n_sel=32, poison_invalid=False))

    add("satt_tail_poison_twin", "satt", dict(rig="satt", twin="satt_tail_swa_floor"),
        make_syn_satt_inp(704, pos=540, floor_pos=512, n_sel=32, poison_invalid=True))

    if smoke:
        keep = {
            "win_halo_subchunk_boundary",
            "idx_f03_l2_full_pool",
            "idx_f5_l24_reindex_cand",
            "idx_f5_l24_poison_twin",
            "idx_tie_storm_untriggered",
            "idx_tie_storm_triggered_zero_relu",
            "idx_tie_storm_triggered_const_score",
            "cmp_r2_pass_boundary_odd",
            "sinkhorn_f1_short_L20",
            "engram_dequant_imgmask_and_gate",
            "satt_halo_subchunk_boundary",
            "satt_all_invalid_exact_zero",
        }
        cases = [c for c in cases if c["id"] in keep]
    if ONLY:
        cases = [c for c in cases if c["id"] in ONLY]
    return cases, inputs


def execute_v_case(c, inp, get_ops_rig, get_satt_rig):
    kind = c["kind"]
    if kind == "ops":
        rig = get_ops_rig()
        r = rig.exec_and_verify(c, inp)
        out = dict(
            id=c["id"], kind=kind, ok=int(r["ok"]), done_ok=int(r["done_ok"]),
            bitexact=int(r.get("bitexact", r["ok"])), dt_s=round(float(r.get("dt_s", 0.0)), 4),
        )
        for k in ("score_bitexact", "key_bitexact", "tiles_bitexact", "topk_bitexact", "offline_exact",
                  "filt_meta_exact", "cand_bitexact", "n_valid", "k_sel", "theta", "compactions",
                  "ties_at_theta", "tie_storm_trig", "total_surv", "comb_maxabs", "prepost_maxabs",
                  "dev_out_sha", "w_start", "w_len"):
            if k in r:
                out[k] = r[k]
        return out

    elif kind == "cmp_pass_boundary":
        rig = get_ops_rig()
        arr0, arr1 = inp["arr0"], inp["arr1"]
        # Pass 1: odd position (start_pos=0, emits=False) -> updates kv_state1, sc_state1
        r0 = rig.exec_and_verify(
            dict(op=C["OP_COMPRESS"], flags=0, ratio=2, D=int(arr1["norm_w"].size), start_pos=int(inp.get("meta0", {}).get("start_pos", 23)), entry=0),
            dict(kv_state0=arr0["kv_state0"], sc_state0=arr0["sc_state0"], kc=arr0["kc"], sc=arr0["sc"]),
        )
        # Pass 2: even position (start_pos=1, emits=True) -> consumes kv_state1, sc_state1 from Pass 1
        r1 = rig.exec_and_verify(
            dict(op=C["OP_COMPRESS"], flags=C["FLAG_CMP_EMITS"], ratio=2, D=int(arr1["norm_w"].size), start_pos=int(inp.get("meta1", {}).get("start_pos", 24)), entry=12),
            dict(norm_w=arr1["norm_w"], kv_state0=r0["kv_state1"], sc_state0=r0["sc_state1"],
                 kc=arr1["kc"], sc=arr1["sc"]),
        )
        # Contiguous reference using fixture's own kv_state0, sc_state0 for step 1
        r1_contig = rig.exec_and_verify(
            dict(op=C["OP_COMPRESS"], flags=C["FLAG_CMP_EMITS"], ratio=2, D=int(arr1["norm_w"].size), start_pos=int(inp.get("meta1", {}).get("start_pos", 24)), entry=12),
            dict(norm_w=arr1["norm_w"], kv_state0=arr1["kv_state0"], sc_state0=arr1["sc_state0"],
                 kc=arr1["kc"], sc=arr1["sc"]),
        )
        d7_inv = int(np.array_equal(r1["latent"], r1_contig["latent"]) and np.array_equal(r1["latent"], arr1["latent"]))
        ok = int(r0["ok"] and r1["ok"] and r1_contig["ok"] and d7_inv == 1)
        return dict(
            id=c["id"], kind=kind, ok=ok, done_ok=int(r0["done_ok"] and r1["done_ok"]),
            bitexact=ok, d7_pass_boundary_invariant=d7_inv,
            dt_s=round(float(r0["dt_s"] + r1["dt_s"]), 4),
        )

    elif kind == "chain_attn_a":
        rig = get_ops_rig()
        steps = {}
        t0 = time.perf_counter()
        # Step 1: mv_rs8 + mHC stream rinv
        s1 = rig.exec_and_verify(
            dict(op=C["OP_DENSE_MM"], flags=2, bct=1, inv_n=1.0 / 4096.0, eps=1e-20),
            dict(x_u16=inp["x_rs8_u16"], W_u16=inp["W_mix_u16"], X_mhc_tiles=inp["X_mhc_tiles"]),
        )
        steps["mv_rs8_mix"] = int(s1["ok"])
        m24 = np.broadcast_to(s1["dev_y"][:24, None], (24, 256)).copy()
        # Step 2: Sinkhorn
        s2 = rig.exec_and_verify(
            dict(op=C["OP_SINKHORN"], nb=1, nv=1, iters=20, eps=1e-6),
            dict(m24=m24, scale=inp["sc2"], base=inp["base2"]),
        )
        steps["sinkhorn"] = int(s2["ok"])
        g_pre, _, _ = H.golden_sinkhorn_tokens(m24, inp["sc2"], inp["base2"], 1e-6, iters=20)
        # Step 3: hc_pre
        s3 = rig.exec_and_verify(
            dict(op=C["OP_HC_PRE"]),
            dict(X_tiles=inp["X_pre_tiles"], p=g_pre[:, 0]),
        )
        steps["hc_pre"] = int(s3["ok"])
        # Step 4: attn_norm
        s4 = rig.exec_and_verify(
            dict(op=C["OP_RMSNORM"], inv_n=1.0 / 1024.0, eps=1e-20),
            dict(x_tiles=s3["dev_y"], w_tiles=inp["w_an2"]),
        )
        steps["attn_norm"] = int(s4["ok"])
        a_in_u16 = H.rne_bf16_bits(s4["dev_y"][0])  # [32, 32]
        a_128_u16 = np.tile(a_in_u16, (1, 4))         # [32, 128]
        # Step 5: wq_a & wkv (HiFi3)
        s5_q = rig.exec_and_verify(
            dict(op=C["OP_DENSE_MM"], flags=1),
            dict(A_u16=a_128_u16, B_u16=inp["wq_a_u16"]),
        )
        s5_kv = rig.exec_and_verify(
            dict(op=C["OP_DENSE_MM"], flags=1),
            dict(A_u16=a_128_u16, B_u16=inp["wkv_u16"]),
        )
        steps["wq_a_wkv"] = int(s5_q["ok"] and s5_kv["ok"])
        # Step 6: q_norm & kv_norm
        s6_q = rig.exec_and_verify(
            dict(op=C["OP_RMSNORM"], inv_n=1.0 / 1024.0, eps=1e-20),
            dict(x_tiles=s5_q["dev_out"][:1], w_tiles=inp["w_qn2"]),
        )
        s6_kv = rig.exec_and_verify(
            dict(op=C["OP_RMSNORM"], inv_n=1.0 / 1024.0, eps=1e-20),
            dict(x_tiles=s5_kv["dev_out"][:1], w_tiles=inp["w_kvn2"]),
        )
        steps["q_kv_norm"] = int(s6_q["ok"] and s6_kv["ok"])
        qn_128_u16 = np.tile(H.rne_bf16_bits(s6_q["dev_y"][0]), (1, 4))
        # Step 7: wq_b across all 8 head groups (64 heads)
        wqb_ok = 1
        last_q = None
        for g in range(8):
            sg = rig.exec_and_verify(
                dict(op=C["OP_DENSE_MM"], flags=1),
                dict(A_u16=qn_128_u16, B_u16=inp["wq_b_groups_u16"][g]),
            )
            wqb_ok &= int(sg["ok"])
            last_q = sg["dev_out"]
        steps["wq_b_all8_groups"] = wqb_ok
        # Step 8: forward RoPE on q and kv rope slices
        s8_q = rig.exec_and_verify(
            dict(op=C["OP_ROPE"], inverse=False),
            dict(x_tiles=last_q[2:4], cos_tiles=inp["c_tiles"], sin_tiles=inp["s_tiles"]),
        )
        s8_kv = rig.exec_and_verify(
            dict(op=C["OP_ROPE"], inverse=False),
            dict(x_tiles=s5_kv["dev_out"][2:4], cos_tiles=inp["c_tiles"], sin_tiles=inp["s_tiles"]),
        )
        steps["rope_q_kv"] = int(s8_q["ok"] and s8_kv["ok"])
        # Step 9: r2 compressor pair
        arr0, arr1 = inp["cmp_arr0"], inp["cmp_arr1"]
        s9_0 = rig.exec_and_verify(
            dict(op=C["OP_COMPRESS"], flags=0, ratio=2, D=int(arr1["norm_w"].size), start_pos=int(inp.get("meta0", {}).get("start_pos", 23)), entry=0),
            dict(kv_state0=arr0["kv_state0"], sc_state0=arr0["sc_state0"], kc=arr0["kc"], sc=arr0["sc"]),
        )
        s9_1 = rig.exec_and_verify(
            dict(op=C["OP_COMPRESS"], flags=C["FLAG_CMP_EMITS"], ratio=2, D=int(arr1["norm_w"].size), start_pos=int(inp.get("meta1", {}).get("start_pos", 24)), entry=12),
            dict(norm_w=arr1["norm_w"], kv_state0=s9_0["kv_state1"], sc_state0=s9_0["sc_state1"],
                 kc=arr1["kc"], sc=arr1["sc"]),
        )
        steps["compressor_r2"] = int(s9_0["ok"] and s9_1["ok"])
        all_ok = int(all(v == 1 for v in steps.values()))
        return dict(
            id=c["id"], kind=kind, ok=all_ok, done_ok=all_ok, bitexact=all_ok,
            steps=steps, dt_s=round(time.perf_counter() - t0, 4),
        )

    elif kind == "satt":
        srig = get_satt_rig()
        t0 = time.perf_counter()
        dev = srig.run(inp)
        v = srig.verify(dev, inp)
        return dict(
            id=c["id"], kind=kind, ok=int(v["ok"]), done_ok=int(v["done_ok"]),
            bitexact=int(v["bitexact"]), bad=v["bad"], dev_out_sha=v["dev_out_sha"],
            rel_vs_ref=v["rel_vs_ref"], rel_vs_ref_max=v["rel_vs_ref_max"],
            dt_s=round(time.perf_counter() - t0, 4),
            **({"allinvalid_exact0": v["allinvalid_exact0"]} if "allinvalid_exact0" in v else {}),
        )

    elif kind == "satt_all64":
        srig = get_satt_rig()
        t0 = time.perf_counter()
        g_ok = 1
        rels = []
        last_out_u16 = None
        for g in range(8):
            inp_g = dict(
                dt=4, pos=int(c["pos"]), floor_pos=int(c["floor_pos"]), n_sel=int(c["n_sel"]),
                halo_mode=False, gather_mode=False, poison_invalid=True,
                scale=F32(1.0 / np.sqrt(128.0)),
                q_u16=inp["q_all64_u16"][8 * g:8 * (g + 1)],
                kv_u16=inp["kv_u16"],
                sink_f32=inp["sink_all64"][8 * g:8 * (g + 1)],
                cos_f32=inp["cos_f32"],
                sin_f32=inp["sin_f32"],
            )
            dev_g = srig.run(inp_g)
            vg = srig.verify(dev_g, inp_g)
            g_ok &= int(vg["ok"])
            rels.extend(vg["rel_vs_ref"])
            last_out_u16 = dev_g["out_u16"]
        # Epilogue on ops_rig: wo_a -> wo_b -> hc_post
        rig = get_ops_rig()
        a_pad = np.zeros((32, 128), np.uint16)
        a_pad[:8] = last_out_u16
        ep1 = rig.exec_and_verify(
            dict(op=C["OP_DENSE_MM"], flags=1),
            dict(A_u16=a_pad, B_u16=inp["wo_a_u16"]),
        )
        woa_u16 = np.concatenate([H.rne_bf16_bits(ep1["dev_out"][t]) for t in range(4)], axis=1)
        ep2 = rig.exec_and_verify(
            dict(op=C["OP_DENSE_MM"], flags=1),
            dict(A_u16=woa_u16, B_u16=inp["wo_b_u16"]),
        )
        ep3 = rig.exec_and_verify(
            dict(op=C["OP_HC_POST"]),
            dict(x_tiles=ep2["dev_out"][:1], R_tiles=inp["R_tiles"], post=inp["post"], comb=inp["comb"]),
        )
        ep_ok = int(ep1["ok"] and ep2["ok"] and ep3["ok"])
        all_ok = int(g_ok == 1 and ep_ok == 1)
        return dict(
            id=c["id"], kind=kind, ok=all_ok, done_ok=all_ok, bitexact=all_ok,
            all8_groups_ok=g_ok, epilogue_ok=ep_ok, rel_vs_ref=rels,
            rel_vs_ref_max=float(max(rels)) if rels else 0.0,
            dt_s=round(time.perf_counter() - t0, 4),
        )
    raise ValueError(f"Unknown case kind: {kind}")


# =====================================================================================================================
# 2. Sim Worker & V-Tier Main (pf03_pattn_sim)
# =====================================================================================================================
def worker_main(wi, case_file, status_file):
    import simpool

    _, inputs = build_v_cases(smoke=False)
    state = {"ttnn": None, "mesh": None, "ops_rig": None, "satt_rig": None}

    def open_dev():
        import ttnn
        t = time.time()
        mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), worker_l1_size=1300128, l1_small_size=0)
        state["ttnn"] = ttnn
        state["mesh"] = mesh
        return state, time.time() - t

    def get_ops_rig():
        if state["ops_rig"] is None:
            if state["satt_rig"] is not None:
                try:
                    state["ttnn"].deallocate(state["satt_rig"].arena_t)
                    state["ttnn"].deallocate(state["satt_rig"].kv_t)
                except Exception:
                    pass
                state["satt_rig"] = None
            state["ops_rig"] = H.PattnOpsRig(state["mesh"], max_ik_pages=512, max_out_pages=64)
        return state["ops_rig"]

    def get_satt_rig():
        if state["satt_rig"] is None:
            if state["ops_rig"] is not None:
                try:
                    state["ttnn"].deallocate(state["ops_rig"].arena_t)
                    state["ttnn"].deallocate(state["ops_rig"].ik_t)
                    state["ttnn"].deallocate(state["ops_rig"].out_t)
                except Exception:
                    pass
                state["ops_rig"] = None
            state["satt_rig"] = H.SattRig(state["mesh"], dt=4, scale=F32(1.0 / np.sqrt(128.0)))
        return state["satt_rig"]

    def close_dev(st):
        if st["mesh"] is not None:
            st["ttnn"].close_mesh_device(st["mesh"])

    def run_case(st, c):
        inp = inputs[c["id"]]
        res = execute_v_case(c, inp, get_ops_rig, get_satt_rig)
        os.makedirs(RAW, exist_ok=True)
        p = os.path.join(RAW, c["id"] + ".json")
        json.dump(jsonable(res), open(p, "w"), indent=1)
        return {"ok": res["ok"], "dt_s": res.get("dt_s", 0.0)}

    simpool.worker_loop(case_file, status_file, run_case, open_dev, close_dev)


def run_elf_census():
    import elf_census as EC
    roots = []
    if os.environ.get("TT_METAL_CACHE"):
        roots.append(os.environ["TT_METAL_CACHE"])
    roots.extend(["/tmp", os.path.expanduser("~/.cache")])

    out = {}
    all_ok = 1
    for kname in ("pattn_ops", "pattn_satt"):
        elfs = {}
        used_root = None
        for r in roots:
            elfs = EC.find_kernel_elfs(r, kname)
            if elfs:
                used_root = r
                break
        if not elfs:
            return {"ok": 0, "error": f"no {kname} ELFs found in {roots}"}
        k_out = {}
        for risc in ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2"):
            if risc not in elfs:
                return {"ok": 0, "error": f"missing {kname}/{risc} ELF"}
            p = elfs[risc][0]
            fw_p = EC.find_fw(used_root, p)
            fw = EC.fw_frame(fw_p, risc) if fw_p else None
            rec = EC.analyse(p, risc, fw)
            k_out[risc] = {
                "text": rec["text"], "data": rec["data"], "bss": rec["bss"],
                "stack_total": rec.get("stack_total"), "local_use": rec.get("local_use"),
                "local_total": rec.get("local_total"), "local_ok": rec.get("local_ok"),
                "budget_ok": rec.get("budget_ok", 1), "iram_ok": rec.get("iram_ok", 1),
                "amo_insns": rec["amo_insns"], "softfloat_syms": rec["softfloat_syms"],
            }
            if not (rec.get("local_ok") == 1 and rec.get("budget_ok", 1) == 1 and rec.get("iram_ok", 1) == 1
                    and rec["amo_insns"] == 0 and len(rec["softfloat_syms"]) == 0):
                all_ok = 0
        out[kname] = k_out
    out["ok"] = all_ok
    return out


def summarize_v_results(cases, per):
    analysed = [k for k in per if "error" not in per[k]]
    twins = {}
    for c in cases:
        if c.get("twin") and c["id"] in per and c["twin"] in per and "dev_out_sha" in per[c["id"]]:
            twins[c["id"]] = int(per[c["id"]]["dev_out_sha"] == per[c["twin"]]["dev_out_sha"])

    allinv = [per[k]["allinvalid_exact0"] for k in analysed if "allinvalid_exact0" in per[k]]
    d7_list = [per[k]["d7_pass_boundary_invariant"] for k in analysed if "d7_pass_boundary_invariant" in per[k]]

    filt_cases = [c["id"] for c in cases if c.get("op") == C["OP_IDX_STREAM"] and (c.get("flags", 0) & C["FLAG_IDX_FILTER"])]
    topk_exact = int(
        len(filt_cases) > 0
        and all(
            k in per
            and per[k].get("topk_bitexact") == 1
            and per[k].get("offline_exact") == 1
            and per[k].get("filt_meta_exact") == 1
            for k in filt_cases
        )
    )

    ts_cases = [c for c in cases if "expect_trig" in c]
    tie_guard_ok = int(
        len(ts_cases) >= 3
        and all(
            c["id"] in per
            and per[c["id"]].get("tie_storm_trig") == c["expect_trig"]
            and per[c["id"]].get("ties_at_theta") == c["expect_ties"]
            and per[c["id"]].get("offline_exact") == 1
            for c in ts_cases
        )
    )
    return dict(
        analysed=analysed,
        twins=twins,
        allinvalid_exact0=int(len(allinv) > 0 and all(v == 1 for v in allinv)),
        d7_pass_boundary_invariant=int(len(d7_list) > 0 and all(v == 1 for v in d7_list)),
        topk_filter_exact=topk_exact,
        tie_storm_guard_ok=tie_guard_ok,
    )


def main_sim():
    import simpool
    W = H.whemu()
    cases, _ = build_v_cases(SMOKE)
    m = {
        "tier": "V",
        "smoke": int(SMOKE),
        "_git": git_prov(),
        "_files": FILES,
        "pattn_sim_bitexact": 0,
        "topk_filter_exact": 0,
        "tie_storm_guard_ok": 0,
        "pattn_hangs": -1,
        "n_cases_planned": len(cases),
    }

    def write():
        os.makedirs(os.path.dirname(METRICS), exist_ok=True)
        json.dump(jsonable(m), open(METRICS, "w"), indent=1)

    trust_p = (os.path.join(MK, "engine", "plan", "c01c_sim_numerics_trust.json")
               if os.path.exists(os.path.join(MK, "engine", "plan", "c01c_sim_numerics_trust.json"))
               else os.path.join(MK, "engine", "plan", "c01b_sim_numerics_trust.json"))
    trust = json.load(open(trust_p))
    req_classes = [
        "mm/std/HiFi2/bf16/h32/k32-128/fp32dst/fp32out",
        "mm/swp/HiFi3/bf16/w32/k129-1024/fp32dst/fp32out",
        "mm/std/HiFi3/bf16/h16/k32-128/fp32dst/fp32out",
        "sfpu/add", "sfpu/mul", "sfpu/exp", "sfpu/recip", "sfpu/rsqrt", "sfpu/sigmoid", "sfpu/softplus", "sfpu/sqrt",
    ]
    m["trust_classes"] = {k: int(k in trust.get("trusted", {})) for k in req_classes}
    m["trust_all"] = int(all(m["trust_classes"].values()))
    m["_inputs"] = {
        "kernels": {f: sha16_file(os.path.join(ROOT, f)) for f in FILES[:5]},
        "whemu_sha": W.SHA,
        "whemu_live_sha": W.LIVE_SHA,
        "sfpu_progs_sha": sha16_file(os.path.join(MK, "tests", "data", "sfpu_progs.json")),
        "trust_map": os.path.relpath(trust_p, ROOT),
        "trust_map_sha": sha16_file(trust_p),
    }
    write()

    if os.environ.get("MK_PATTN_REUSE") != "1":
        shutil.rmtree(RAW, ignore_errors=True)
    shutil.rmtree(WDIR, ignore_errors=True)
    todo = [c for c in cases if not os.path.exists(os.path.join(RAW, c["id"] + ".json"))]
    m["steps_reused"] = len(cases) - len(todo)
    log(f"[tier V] running {len(todo)}/{len(cases)} cases on {WORKERS} worker(s)...")

    pool = simpool.Pool(
        todo, min(WORKERS, max(1, len(todo))), WDIR,
        cmd=[sys.executable, os.path.abspath(__file__), "--worker"],
        case_timeout_s=CASE_TIMEOUT_S, log=log,
    )
    t_dev = time.time()
    try:
        pool.run(T0 + SUITE_LIMIT_S)
    finally:
        pool.shutdown()
    m["t_device_s"] = round(time.time() - t_dev, 2)

    status = {c["id"]: pool.res.get(c["id"], {"status": "reused" if c not in todo else "missing"}) for c in cases}
    m["case_status"] = {k: v.get("status") for k, v in status.items()}
    hangs = [k for k, v in status.items() if v.get("status") in ("hang", "aborted")]
    errors = [k for k, v in status.items() if v.get("status") in ("error", "missing")]
    m["hang_cases"], m["error_cases"] = hangs, errors

    per = {}
    for c in cases:
        p = os.path.join(RAW, c["id"] + ".json")
        if os.path.exists(p):
            per[c["id"]] = json.load(open(p))
            rr = per[c["id"]]
            log(f"  [case] {c['id']:38s} ok={rr.get('ok')} bitexact={rr.get('bitexact')} dt_s={rr.get('dt_s')}")

    m["per_case"] = per
    s = summarize_v_results(cases, per)
    m["n_cases_analysed"] = len(s["analysed"])
    m["poison_twin_identical"] = s["twins"]
    m["allinvalid_exact0"] = s["allinvalid_exact0"]
    m["d7_pass_boundary_invariant"] = s["d7_pass_boundary_invariant"]

    census = run_elf_census()
    m["elf_census"] = census
    m["elf_census_ok"] = int(census.get("ok", 0) == 1)

    dm_bad = [k for k in s["analysed"] if per[k].get("done_ok") != 1]
    m["dm_bad_cases"] = dm_bad
    m["pattn_hangs"] = len(hangs) + len(dm_bad)

    complete = (len(s["analysed"]) == len(cases) and not errors and not hangs and m["pattn_hangs"] == 0)
    m["topk_filter_exact"] = int(complete and s["topk_filter_exact"] == 1)
    m["tie_storm_guard_ok"] = int(complete and s["tie_storm_guard_ok"] == 1)
    m["pattn_sim_bitexact"] = int(
        complete
        and m["trust_all"] == 1
        and m["elf_census_ok"] == 1
        and m["topk_filter_exact"] == 1
        and m["tie_storm_guard_ok"] == 1
        and m["allinvalid_exact0"] == 1
        and m["d7_pass_boundary_invariant"] == 1
        and all(per[k].get("ok") == 1 and per[k].get("bitexact") == 1 for k in s["analysed"])
        and all(v == 1 for v in s["twins"].values())
        and len(s["twins"]) >= 1
    )
    m["t_total_s"] = round(time.time() - T0, 2)
    m["_notes"] = (
        "ttsim wh1 (1 chip, slow dispatch, MK_U2D=2 sim flavour); pattn_ops.cpp (11 ops: OP_IDX_STREAM with "
        "exact newest-first streaming top-512 filter & tie-storm guard, OP_COMPRESS r2/r1, OP_SINKHORN quad-plane, "
        "OP_RMSNORM, OP_HC_PRE, OP_HC_POST, OP_ROPE, OP_ROUTER, OP_ENGRAM dequant+imgmask+gate, OP_DENSE_MM HiFi3 & "
        "mv_rs8, OP_WIN_HALO) + 20-core pattn_satt.cpp (ring window, SATT_HALO_FLAG, contiguous slice, SATT_GATHER_FLAG, "
        "TAIL SWA floor); all outputs & intermediates gated bit-exact vs whemu.py."
    )
    write()
    log("[tier V] gates:", {
        "pattn_sim_bitexact": m["pattn_sim_bitexact"],
        "topk_filter_exact": m["topk_filter_exact"],
        "tie_storm_guard_ok": m["tie_storm_guard_ok"],
        "pattn_hangs": m["pattn_hangs"],
        "elf_census_ok": m["elf_census_ok"],
    })
    return 0 if (m["pattn_sim_bitexact"] == 1 and m["topk_filter_exact"] == 1
                 and m["tie_storm_guard_ok"] == 1 and m["pattn_hangs"] == 0) else 1


# =====================================================================================================================
# 3. S-Tier Main on Wormhole Cards (pf04_pattn_cards)
# =====================================================================================================================
def main_cards():
    import ttnn
    W = H.whemu()
    snap_path, _ = get_safetensors()
    v_cases, v_inputs = build_v_cases(SMOKE)

    m = {
        "tier": "S",
        "smoke": int(SMOKE),
        "_git": git_prov(),
        "_files": FILES,
        "gidx_exact_set_frac": 0.0,
        "s7_rowhead_p99": 1.0,
        "s7_rowhead_max": 1.0,
        "s2_prefill_comb_maxabs": 1.0,
        "s2_prefill_prepost_maxabs": 1.0,
        "idx_ns_per_pair_chip": 99.0,
        "x1_v_suite_bitexact": 0,
        "pattn_hangs": 0,
        "_inputs": {
            "kernels": {f: sha16_file(os.path.join(ROOT, f)) for f in FILES[:5]},
            "whemu_sha": W.SHA,
            "whemu_live_sha": W.LIVE_SHA,
            "sfpu_progs_sha": sha16_file(os.path.join(MK, "tests", "data", "sfpu_progs.json")),
            "snapshot": snap_path,
            "snapshot_rev": os.path.basename(snap_path),
        },
    }

    def write():
        os.makedirs(os.path.dirname(METRICS), exist_ok=True)
        json.dump(jsonable(m), open(METRICS, "w"), indent=1)

    write()
    t_open0 = time.time()
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), worker_l1_size=1300128, l1_small_size=0)
    m["open_s"] = round(time.time() - t_open0, 2)

    state = {"ops_rig": None, "satt_rig": None}

    def free_rigs():
        if state["ops_rig"] is not None:
            try:
                ttnn.deallocate(state["ops_rig"].arena_t)
                ttnn.deallocate(state["ops_rig"].ik_t)
                ttnn.deallocate(state["ops_rig"].out_t)
            except Exception:
                pass
            state["ops_rig"] = None
        if state["satt_rig"] is not None:
            try:
                ttnn.deallocate(state["satt_rig"].arena_t)
                ttnn.deallocate(state["satt_rig"].kv_t)
            except Exception:
                pass
            state["satt_rig"] = None

    def get_ops_rig(max_ik_pages=512, cells_list=None):
        if state["ops_rig"] is None or state["ops_rig"].max_ik_pages < max_ik_pages or (
            cells_list is not None and state["ops_rig"].cells != cells_list
        ):
            free_rigs()
            state["ops_rig"] = H.PattnOpsRig(mesh, max_ik_pages=max_ik_pages, max_out_pages=64, cells_list=cells_list)
        return state["ops_rig"]

    def get_satt_rig(dt=4, scale=None):
        if scale is None:
            scale = F32(1.0 / np.sqrt(dt * 32.0))
        if state["satt_rig"] is None or state["satt_rig"].dt != dt:
            free_rigs()
            state["satt_rig"] = H.SattRig(mesh, dt=dt, scale=scale)
        return state["satt_rig"]

    try:
        # ---- 1. X1: Run V-tier suite on silicon and verify 100% bit-exact agreement with whemu ----
        log(f"[tier S] 1/5 X1 V-suite on cards ({len(v_cases)} cases)...")
        t0 = time.time()
        x1_per = {}
        for c in v_cases:
            rr = execute_v_case(c, v_inputs[c["id"]], lambda: get_ops_rig(512), lambda: get_satt_rig(4))
            x1_per[c["id"]] = rr
            log(f"  [x1] {c['id']:38s} ok={rr['ok']} bitexact={rr['bitexact']} dt_s={rr['dt_s']}")
        s_x1 = summarize_v_results(v_cases, x1_per)
        m["x1_n_cases"] = len(v_cases)
        m["x1_bitexact_cases"] = sum(1 for k in s_x1["analysed"] if x1_per[k].get("bitexact") == 1)
        m["x1_poison_twin_identical"] = s_x1["twins"]
        m["allinvalid_exact0"] = s_x1["allinvalid_exact0"]
        m["d7_pass_boundary_invariant"] = s_x1["d7_pass_boundary_invariant"]
        m["topk_filter_exact"] = s_x1["topk_filter_exact"]
        m["tie_storm_guard_ok"] = s_x1["tie_storm_guard_ok"]
        m["x1_v_suite_bitexact"] = int(
            m["x1_bitexact_cases"] == len(v_cases)
            and m["topk_filter_exact"] == 1
            and m["tie_storm_guard_ok"] == 1
            and m["allinvalid_exact0"] == 1
            and m["d7_pass_boundary_invariant"] == 1
            and all(v == 1 for v in s_x1["twins"].values())
        )
        m["t_x1_s"] = round(time.time() - t0, 2)
        write()

        # ---- 2. G-IDX: Device OP_IDX_STREAM scoring + streaming top-k filter across f1, f5 (20k), f03 ----
        log("[tier S] 2/5 G-IDX streaming top-k filter across real fixtures (f1, f5 20k, f03)...")
        t0 = time.time()
        rig_gidx = get_ops_rig(max_ik_pages=20600)
        gidx_queries = []
        for s_name in ("f1", "f5", "f03"):
            jm, zz = get_idx_fx(s_name)
            for cid, meta in sorted(jm.items()):
                if not isinstance(meta, dict) or not cid.startswith(f"{s_name}_"):
                    continue
                if SMOKE and s_name == "f03" and not cid.startswith("f03_dec0_"):
                    continue
                if not SMOKE and s_name == "f03" and not any(
                    cid.startswith(f"f03_{ph}_") for ph in ("dec0", "dec1", "dec2", "dec3")
                ):
                    continue
                gidx_queries.append((s_name, cid, meta, zz))

        n_q_tot = 0
        n_q_exact = 0
        n_q_whemu = 0
        n_cand_tot = 0
        n_cand_exact = 0
        surv_counts = []
        comp_counts = []
        tie_trigs = 0

        for s_name, cid, meta, zz in gidx_queries:
            arrs = idx_fx_arrays(zz, cid)
            n_c = int(meta["n_c"])
            k_t = int(meta["k"])
            nt = (n_c + 31) // 32
            flags = C["FLAG_IDX_SCORE"] | C["FLAG_IDX_FILTER"]
            use_cand = bool(meta.get("uses_cand", False))
            cand_src = bool(meta.get("cand_source", False))
            if use_cand:
                flags |= C["FLAG_IDX_USE_CAND"]
            if cand_src:
                flags |= C["FLAG_IDX_CAND_SRC"]
            ik_pad = np.zeros((nt * 32, C["D_IDX"]), np.uint16)
            ik_pad[:n_c] = arrs["ik"][:n_c]
            inp_q = dict(q_u16=arrs["q"], w_u16=arrs["w"], ik_u16=ik_pad)
            cand_mask = None
            if use_cand:
                cand_bits = arrs["cand"].astype(np.uint8)[::8]
                inp_q["cand_bits"] = cand_bits
                cand_mask = arrs["cand"].astype(bool)[:n_c]

            c_spec = dict(
                op=C["OP_IDX_STREAM"], flags=flags, n_tiles=nt, n_c=n_c, k_target=k_t,
                surv_cap=1024 if k_t >= 512 else 128, tie_storm_limit=2048,
                topk_blocks=int(meta.get("topk_blocks", 64)), poison_invalid=False,
            )
            res = rig_gidx.exec_and_verify(c_spec, inp_q)
            n_q_tot += 1
            if res["ok"]:
                n_q_whemu += 1
            cs = H.check_selection(arrs["masked"][:n_c], res["dev_topk"], k_t, cand_mask=cand_mask)
            if cs["ok"] == 1 and res["offline_exact"]:
                n_q_exact += 1
            surv_counts.append(int(res.get("total_surv", 0)))
            comp_counts.append(int(res.get("compactions", 0)))
            tie_trigs += int(res.get("tie_storm_trig", 0))
            if cand_src:
                n_cand_tot += 1
                if res.get("cand_bitexact"):
                    n_cand_exact += 1

        m["gidx_n_queries"] = n_q_tot
        m["gidx_n_whemu_bitexact"] = n_q_whemu
        m["gidx_n_exact_set"] = n_q_exact
        m["gidx_exact_set_frac"] = round(float(n_q_exact) / max(n_q_tot, 1), 6)
        m["gidx_cand_src_ok"] = f"{n_cand_exact}/{n_cand_tot}"
        m["gidx_survivor_stats"] = {
            "total_surv_mean": round(float(np.mean(surv_counts)), 1) if surv_counts else 0.0,
            "total_surv_p99": round(float(np.percentile(surv_counts, 99)), 1) if surv_counts else 0.0,
            "total_surv_max": int(max(surv_counts)) if surv_counts else 0,
            "compactions_max": int(max(comp_counts)) if comp_counts else 0,
            "tie_storm_triggers": int(tie_trigs),
        }
        m["t_gidx_s"] = round(time.time() - t0, 2)
        log(f"  [gidx] {n_q_exact}/{n_q_tot} exact (frac={m['gidx_exact_set_frac']}), "
            f"whemu={n_q_whemu}/{n_q_tot}, stats={m['gidx_survivor_stats']}")
        write()

        # ---- 3. S2: Token-parallel OP_SINKHORN across f1_short & f1_long prefill layers ----
        log("[tier S] 3/5 S2 token-parallel OP_SINKHORN across prefill layers...")
        t0 = time.time()
        rig_s2 = get_ops_rig(max_ik_pages=512)
        s2_comb_Errs = []
        s2_pp_Errs = []
        s2_bitexact_cnt = 0
        s2_tot_cnt = 0

        s2_plan = [
            ("f1_short", 0, 48), ("f1_short", 2, 48), ("f1_short", 20, 48), ("f1_short", 39, 48),
            ("f1_long", 0, 1024), ("f1_long", 20, 1024), ("f1_long", 39, 1024),
        ] if SMOKE else [
            ("f1_short", 0, 48), ("f1_short", 1, 48), ("f1_short", 2, 48), ("f1_short", 14, 48),
            ("f1_short", 20, 48), ("f1_short", 24, 48), ("f1_short", 37, 48), ("f1_short", 39, 48),
            ("f1_long", 0, 1024), ("f1_long", 2, 1024), ("f1_long", 14, 1024), ("f1_long", 20, 1024),
            ("f1_long", 24, 1024), ("f1_long", 37, 1024), ("f1_long", 39, 1024),
        ]

        for fset, L, n_tok in s2_plan:
            z_pf = np.load(os.path.join(MK, "fixtures", fset, f"prefill_L{L}.npz"))
            fn_a = load_st(f"layers.{L}.hc_attn_fn")
            sc_a = load_st(f"layers.{L}.hc_attn_scale")
            bs_a = load_st(f"layers.{L}.hc_attn_base")
            blk_in = z_pf["blk_in"][0, :n_tok].reshape(n_tok, 20480)
            rinv = 1.0 / np.sqrt(np.mean(blk_in ** 2, axis=1) + 1e-20)
            m_raw = ((blk_in @ fn_a.T).T * rinv[None, :]).astype(F32)
            nb = (n_tok + 255) // 256
            nv = 8
            m_pad = np.broadcast_to(m_raw[:, :1], (24, 256 * nb)).copy()
            m_pad[:, :n_tok] = m_raw
            r_sh = rig_s2.exec_and_verify(
                dict(op=C["OP_SINKHORN"], nb=nb, nv=nv, n_tok=n_tok, iters=20, eps=1e-6),
                dict(m24=m_pad, scale=sc_a, base=bs_a),
            )
            s2_tot_cnt += 1
            s2_bitexact_cnt += int(r_sh["bitexact"])
            s2_comb_Errs.append(float(r_sh["comb_maxabs"]))
            s2_pp_Errs.append(float(r_sh["prepost_maxabs"]))

        m["s2_n_layers_tested"] = s2_tot_cnt
        m["s2_bitexact_vs_whemu"] = int(s2_bitexact_cnt == s2_tot_cnt)
        m["s2_prefill_comb_maxabs"] = round(float(max(s2_comb_Errs)), 8)
        m["s2_prefill_prepost_maxabs"] = round(float(max(s2_pp_Errs)), 8)
        m["t_s2_s"] = round(time.time() - t0, 2)
        log(f"  [s2] layers={s2_tot_cnt} bitexact={m['s2_bitexact_vs_whemu']} "
            f"comb_maxabs={m['s2_prefill_comb_maxabs']:.2e} prepost_maxabs={m['s2_prefill_prepost_maxabs']:.2e}")
        write()

        # ---- 4. S7: 20-core full-width (D=512, dt=16) Sparse Attention on F1 sa_* fixtures ----
        log("[tier S] 4/5 S7 20-core D=512 sparse attention on F1 prefill & decode fixtures...")
        t0 = time.time()
        srig16 = get_satt_rig(dt=16, scale=F32(1.0 / np.sqrt(512.0)))

        s7_plan = [
            ("f1_short", "prefill", 0, [0, 47]),
            ("f1_short", "prefill", 2, [0, 47]),
            ("f1_short", "prefill", 20, [47]),
            ("f1_long", "prefill", 2, [1299]),
            ("f1_long", "prefill", 20, [1299]),
        ] if SMOKE else [
            ("f1_short", "prefill", 0, [0, 15, 31, 47]),
            ("f1_short", "prefill", 1, [0, 47]),
            ("f1_short", "prefill", 2, [0, 15, 31, 47]),
            ("f1_short", "prefill", 14, [0, 47]),
            ("f1_short", "prefill", 20, [0, 15, 31, 47]),
            ("f1_short", "prefill", 24, [0, 47]),
            ("f1_short", "prefill", 37, [0, 47]),
            ("f1_short", "prefill", 39, [0, 47]),
            ("f1_long", "prefill", 0, [255, 1299]),
            ("f1_long", "prefill", 2, [255, 1299]),
            ("f1_long", "prefill", 20, [255, 1299]),
            ("f1_long", "prefill", 24, [1299]),
            ("f1_long", "prefill", 37, [1299]),
            ("f1_long", "prefill", 39, [1299]),
        ]

        s7_rels_ref = []
        s7_rels_fx = []
        s7_whemu_ok = 1
        s7_row_groups = 0

        for fset, phase, L, rows in s7_plan:
            z_sa = np.load(os.path.join(MK, "fixtures", fset, f"{phase}_L{L}.npz"))
            sa_q = z_sa["sa_q"][0]       # [T, 64, 512]
            sa_kv = z_sa["sa_kv"][0]     # [N_kv, 512]
            sa_idxs = z_sa["sa_idxs"][0] # [T, K_tot]
            sa_sink = z_sa["sa_sink"].astype(F32)
            sa_out = z_sa["sa_out"][0]   # [T, 64, 512]
            start_pos = int(z_sa["start_pos"])
            theta = 10000.0 if (L in (0, 1, 38, 39)) else 160000.0

            for r_i in rows:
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
                    kv_u16[slot // 32, slot % 32] = (H.f32_bits(sa_kv[valid_idxs[s]]) >> 16).astype(np.uint16)
                for s in range(n_sel):
                    c_idx = 4 + (s // 32)
                    kv_u16[c_idx, s % 32] = (H.f32_bits(sa_kv[sel_idxs[s]]) >> 16).astype(np.uint16)

                cos_r, sin_r = rope_cos_sin_1d(pos, theta=theta, d=64)
                use_gather = (n_sel > 0 and (r_i % 2 == 1))

                for g in range(8):
                    q_g_u16 = (H.f32_bits(sa_q[r_i, 8 * g:8 * (g + 1)]) >> 16).astype(np.uint16)
                    inp_g = dict(
                        dt=16, pos=pos, floor_pos=0, n_sel=n_sel,
                        halo_mode=False, gather_mode=use_gather, poison_invalid=True,
                        scale=F32(1.0 / np.sqrt(512.0)),
                        q_u16=q_g_u16, kv_u16=kv_u16,
                        sink_f32=sa_sink[8 * g:8 * (g + 1)],
                        cos_f32=cos_r, sin_f32=sin_r,
                    )
                    dev_g = srig16.run(inp_g)
                    vg = srig16.verify(dev_g, inp_g)
                    s7_whemu_ok &= int(vg["ok"])
                    s7_rels_ref.extend(vg["rel_vs_ref"])
                    fx_rels = H.satt_row_head_rels(dev_g["out_pre"], sa_out[r_i, 8 * g:8 * (g + 1)]).tolist()
                    s7_rels_fx.extend(fx_rels)
                    s7_row_groups += 1

        m["s7_n_row_groups"] = s7_row_groups
        m["s7_n_row_heads"] = len(s7_rels_ref)
        m["s7_bitexact_vs_whemu"] = s7_whemu_ok
        m["s7_rowhead_p99"] = round(float(np.percentile(s7_rels_ref, 99)), 6)
        m["s7_rowhead_max"] = round(float(np.max(s7_rels_ref)), 6)
        m["s7_vs_fixture_p99"] = round(float(np.percentile(s7_rels_fx, 99)), 6)
        m["s7_vs_fixture_max"] = round(float(np.max(s7_rels_fx)), 6)
        m["t_s7_s"] = round(time.time() - t0, 2)
        log(f"  [s7] row_heads={m['s7_n_row_heads']} whemu_exact={s7_whemu_ok} "
            f"p99={m['s7_rowhead_p99']:.5f} max={m['s7_rowhead_max']:.5f} (vs_fx p99={m['s7_vs_fixture_p99']:.5f})")
        write()

        # ---- 5. Speed: Calibrate AICLK & measure chip-wide batched OP_IDX_STREAM (idx_ns_per_pair_chip) ----
        log("[tier S] 5/5 Speed calibration and idx_ns_per_pair_chip measurement...")
        t0 = time.time()
        w_cells = [(x, y) for y in range(8) for x in range(8) if (x, y) not in {(7, 7), (0, 6), (0, 7), (7, 6)}]  # 60 worker cores
        rig_sp = get_ops_rig(max_ik_pages=512, cells_list=w_cells)
        n_c_sp = 512
        nt_sp = n_c_sp // 32  # 16 tiles of 32 keys
        n_q_batch = 64        # 64 queries x 32 heads = 2048 stationary Q rows per core (DESIGN 5.5)
        rig_sp.load_ik_dram(np.zeros((n_c_sp, C["D_IDX"]), np.uint16))

        ar_sp = rig_sp.make_empty_arena()
        m_off = C["OFF_OP_META"] // 4
        for c_i in range(rig_sp.ncores):
            ar_sp[c_i, m_off + C["M_OP"]] = C["OP_IDX_STREAM"]
            ar_sp[c_i, m_off + C["M_FLAGS"]] = C["FLAG_IDX_SCORE"]
            ar_sp[c_i, m_off + C["M_ARG0"]] = nt_sp
            ar_sp[c_i, m_off + C["M_ARG1"]] = n_c_sp
            ar_sp[c_i, m_off + C["M_ARG6"]] = (n_q_batch << 16) | 0

        # Warm-up + 0.25s AICLK calibration window
        raw_a, _ = rig_sp.run_arena(ar_sp)
        t_a = time.perf_counter()
        s_a = int(raw_a[0, C["OFF_OP_SYNC"] // 4 + C["W_STAMP"]])
        time.sleep(0.25)
        raw_b, _ = rig_sp.run_arena(ar_sp)
        t_b = time.perf_counter()
        s_b = int(raw_b[0, C["OFF_OP_SYNC"] // 4 + C["W_STAMP"]])
        cyc_ab = int(np.uint32(np.uint32(s_b) - np.uint32(s_a)))
        aiclk = cyc_ab / max(t_b - t_a, 1e-6) / 1e6
        if not (500.0 <= aiclk <= 1500.0):
            aiclk = 1000.0
        m["aiclk_mhz"] = round(float(aiclk), 2)

        spans = []
        n_trials = 3 if SMOKE else 7
        for _ in range(n_trials):
            raw_t, _ = rig_sp.run_arena(ar_sp)
            s_off = C["OFF_OP_SYNC"] // 4 + C["W_STAMP"]
            stamps = raw_t[:, s_off:s_off + 2]
            cyc_cores = (stamps[:, 1] - stamps[:, 0]).astype(np.uint32)
            spans.append(int(cyc_cores.max()))

        med_cyc = float(statistics.median(spans))
        kernel_ns = med_cyc / (aiclk * 1e-3)
        pairs_per_launch = rig_sp.ncores * n_q_batch * n_c_sp  # 8 cores * 8 queries * 4096 keys = 262,144 pairs
        m["idx_kernel_us"] = round(kernel_ns / 1e3, 3)
        m["idx_pairs_per_launch"] = int(pairs_per_launch)
        m["idx_ns_per_pair_chip"] = round(kernel_ns / pairs_per_launch, 4)
        m["idx_ns_per_pair_single_core"] = round(kernel_ns / (n_q_batch * n_c_sp), 4)
        m["t_speed_s"] = round(time.time() - t0, 2)
        log(f"  [speed] aiclk={m['aiclk_mhz']} MHz kernel_us={m['idx_kernel_us']} us "
            f"idx_ns_per_pair_chip={m['idx_ns_per_pair_chip']} ns (1-core {m['idx_ns_per_pair_single_core']} ns)")

        census = run_elf_census()
        m["elf_census"] = census
        m["elf_census_ok"] = int(census.get("ok", 0) == 1)
        m["t_total_s"] = round(time.time() - T0, 2)
        m["_notes"] = (
            "Wormhole cards (1x1 mesh, MK_U2D=0 stock copy_tile); X1 = all 27 V-suite cases bit-exact vs whemu on "
            "silicon; G-IDX = device OP_IDX_STREAM scoring + streaming top-k filter adjudicated against fp32 reference "
            "scores across f1, f5 (20k context), and f03; S7 = 20-core D=512 pattn_satt.cpp across f1_short & f1_long "
            "prefill rows (all 8 head groups = 64 heads per row) vs fp64 F9a reference; S2 = token-parallel OP_SINKHORN "
            "across f1_short & f1_long prefill layers (incl. L39 1024-token plane) vs fp64 reference; speed = 8-core "
            "batched multi-query OP_IDX_STREAM on-chip cycle span."
        )
        write()
        log("[tier S] final gates:", {
            "gidx_exact_set_frac": m["gidx_exact_set_frac"],
            "s7_rowhead_p99": m["s7_rowhead_p99"],
            "s2_prefill_comb_maxabs": m["s2_prefill_comb_maxabs"],
            "idx_ns_per_pair_chip": m["idx_ns_per_pair_chip"],
            "x1_v_suite_bitexact": m["x1_v_suite_bitexact"],
        })
        ok = (
            m["gidx_exact_set_frac"] >= 0.999
            and m["s7_rowhead_p99"] <= 0.005
            and m["s2_prefill_comb_maxabs"] <= 5e-5
            and m["x1_v_suite_bitexact"] == 1
        )
        return 0 if ok else 1
    finally:
        free_rigs()
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        i = sys.argv.index("--worker")
        worker_main(int(sys.argv[i + 1]), sys.argv[i + 2], sys.argv[i + 3])
        sys.exit(0)
    try:
        sys.exit(main_cards() if _tier(sys.argv) == "S" else main_sim())
    except KeyboardInterrupt:
        sys.exit(130)
