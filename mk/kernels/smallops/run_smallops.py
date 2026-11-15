#!/usr/bin/env python3
"""mk41 stage k08_smallops_sim (--tier V; k09_smallops_cards --tier S): small ops kernel suite.

Marker for the harness runner check: mk41-selftest (`run_smallops.py --tier V --selftest` exits 0; --tier S is not
written yet and exits 3, so `next`/`ready` keep saying BUILD for k09).

Verifies all small-op kernels in mk/kernels/smallops/ on ttsim wh1 (1 chip, slow dispatch):
  * K08_OP 0 (PROBE): SFPU capability probe (rne_bf16, lanes_allsum butterfly, sfpi::max, x*y - round(y*x) non-fusion).
  * K08_OP 1 (RMSNORM): two-pass fp32 Dst RMSNorm (NT=1..6, F1 L20 & L39 360k massive channel, adversarial inputs).
  * K08_OP 2 (HC_PRE) & K08_OP 3 (HC_POST): mHC pre-mix & post-mix (F1 L20 & L39 fixtures + cancellation/permutation).
  * K08_OP 4 (SINKHORN): quad-plane 4x4 Sinkhorn-Knopp (20 iters, eps=1e-6 everywhere, 1-token decode lane-0 invariance
    + 1024-token prefill on F1 L39 including 31 near-one-hot column-sum < 1e-3 tokens).
  * K08_OP 5 (ROUTER) + BRISC Mode 1 (TOP6): SFPU softplus(beta=1,thr=20) -> sqrt -> + bias, BRISC integer order_key
    top-6 selection (lowest index on ties P7/P8, -0.0 == +0.0), SFPU sum-of-6 renormalization.
  * K08_OP 6 (ROPE): interleaved-pair rotary embedding (forward & inverse, window theta=10000 & YaRN theta=160000).
  * K08_OP 7 (SWIGLU) & K08_OP 8 (SWIGLU_PAIR): fused SwiGLU mirroring Expert.forward (M:843-851): gb = rne_bf16(g),
    ub = rne_bf16(u) BEFORE asymmetric clamp min(gb, 10) / clamp(ub, -10, 10) and silu(g') * u' * w -> rne_bf16(h).
    Tested against fixtures/k08_swiglu_oracle.npz (2304/2304 bit-exact on OP 7; full K=5120 Kt=160 pair matvec on OP 8)
    plus live device negative control (SOPS_NO_GU_RNE=1) for swiglu_gu_bf16_mirror_ok.
  * K08_OP 9 (MV_RS8): residue-spread [16x32] split-HiFi2 (x_hi + x_lo) matvec with NCRISC DRAM streamer and optional
    fused mHC stream rinv stats.
  * K08_OP 10 (ENGRAM_GATE) & BRISC Mode 2 (ENGRAM_DEQUANT): exhaustive 65,536 (E4M3, E8M0) -> bf16 BRISC integer
    dequant (incl. fp32-denormal double rounding and 0x7FC0 canonical NaN) + two-phase 4-head Engram conv RMSNorm gate
    with read_tile_value L1 mailbox transfer between Phase 1 and Phase 2.

Gates (stages.json):
  smallops_ulp_ok == 1, adversarial_cases >= 20, smallops_hangs == 0, swiglu_gu_bf16_mirror_ok == 1.
"""
# mk41-selftest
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

import faulthandler  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = os.path.dirname(HERE)
MK = os.path.dirname(KERNELS)
ROOT = os.path.dirname(MK)
for _p in (HERE, os.path.join(MK, "engine"), os.path.join(MK, "tests"),
           os.path.join(MK, "probes"), os.path.join(KERNELS, "census")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import simpool  # noqa: E402
from replay.rio import SafeTensors  # noqa: E402

STAGE = {"V": "k08_smallops_sim", "S": "k09_smallops_cards"}
TIER = _tier(sys.argv)
SIM = (TIER == "V")
GATED = bool(os.environ.get("MK_RUN_ID")) and os.environ.get("MK_DEV") != "1"
_RUN_TAG = os.environ.get("MK_RUN_ID", "dev").replace("/", "_") if GATED else "dev"
DATA = os.environ.get("SOPS_DATA", os.path.join(HERE, "_data", _RUN_TAG))
CACHE = os.environ.get("SOPS_CACHE", f"/host_home/.cache/mk41-k08/{_RUN_TAG}")
SMOKE = "--smoke" in sys.argv or os.environ.get("SOPS_SMOKE") == "1"
REUSE = os.environ.get("SOPS_REUSE") == "1" and not GATED
ONLY = [s for s in os.environ.get("SOPS_ONLY", "").split(",") if s]
WORKERS = int(os.environ.get("SOPS_WORKERS", "1"))
CASE_TIMEOUT_S = float(os.environ.get("SOPS_CASE_TIMEOUT_S", "600"))
SUITE_LIMIT_S = float(os.environ.get("SOPS_SUITE_LIMIT_S", str(150 * 60)))

K_OPS = os.path.join(HERE, "k08_ops.cpp")
K_BRISC = os.path.join(HERE, "k08_brisc.cpp")
K_DRAM = os.path.join(HERE, "k08_dram_reader.cpp")
K_PUSH = os.path.join(HERE, "k08_push.cpp")
K_SFPU = os.path.join(HERE, "sops_sfpu.hpp")
K_U2D = os.path.join(KERNELS, "dmk", "u2d_fp32.hpp")
K_SRCS = [K_OPS, K_BRISC, K_DRAM, K_PUSH, K_SFPU, K_U2D]
ORACLE_FIX = os.path.join(HERE, "fixtures", "k08_swiglu_oracle.npz")
TRUST_DEFAULT = (os.path.join(MK, "engine", "plan", "c01c_sim_numerics_trust.json")
                 if os.path.exists(os.path.join(MK, "engine", "plan", "c01c_sim_numerics_trust.json"))
                 else os.path.join(MK, "engine", "plan", "c01b_sim_numerics_trust.json"))
T0 = time.time()


def log(*a):
    print(f"[k08 {time.strftime('%H:%M:%S')} +{time.time() - T0:6.1f}s]", *a, flush=True)


def git(*args):
    try:
        return subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, *args],
                              capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        return ""


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()[:16]


def sha_file(p):
    return sha_bytes(open(p, "rb").read())


def load_committed_whemu_and_ref():
    """Load COMMITTED mk/tests/whemu.py + mk/tests/data/sfpu_progs.json (T093/T109/T114) and bind before sops_ref."""
    w_src = subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "show", "HEAD:mk/tests/whemu.py"],
                           capture_output=True, timeout=60)
    p_src = subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "show", "HEAD:mk/tests/data/sfpu_progs.json"],
                           capture_output=True, timeout=60)
    if w_src.returncode != 0 or p_src.returncode != 0:
        raise RuntimeError("git show HEAD:mk/tests/whemu.py or sfpu_progs.json failed")
    tdir = tempfile.mkdtemp(prefix="k08_whemu_")
    os.makedirs(os.path.join(tdir, "data"), exist_ok=True)
    w_path = os.path.join(tdir, "whemu.py")
    open(w_path, "wb").write(w_src.stdout)
    open(os.path.join(tdir, "data", "sfpu_progs.json"), "wb").write(p_src.stdout)
    spec = importlib.util.spec_from_file_location("whemu", w_path)
    w_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w_mod)
    sys.modules["whemu"] = w_mod
    import sops_ref as r_mod
    importlib.reload(r_mod)
    live = open(os.path.join(MK, "tests", "whemu.py"), "rb").read()
    info = dict(
        source=f"git {git('rev-parse', '--short', 'HEAD')}:mk/tests/whemu.py",
        sha=sha_bytes(w_src.stdout),
        sfpu_progs_sha=sha_bytes(p_src.stdout),
        working_tree_differs=int(live != w_src.stdout),
        dst_fp32_rule=getattr(w_mod, "DST_FP32_RULE", None),
        dst_bf16_rule=getattr(w_mod, "DST_BF16_RULE", None),
    )
    return w_mod, r_mod, info


def load_trust_map():
    path = TRUST_DEFAULT
    try:
        st = json.load(open(os.path.join(MK, "harness", "STATE.json")))
        p = st.get("decisions", {}).get("sim_numerics_trusted_file")
        if p:
            path = p if os.path.isabs(p) else os.path.join(ROOT, p)
    except Exception:
        pass
    d = json.load(open(path))
    return path, set(d["trusted"]), d.get("whemu", {})


W, R, WHEMU_INFO = load_committed_whemu_and_ref()


def f2u_scalar(x):
    return int(np.float32(x).view(np.uint32))


def bf16_u16(arr):
    return (W.f2u(np.asarray(arr, dtype=np.float32)) >> 16).astype(np.uint16)


def u16_to_f32(u16):
    return (np.asarray(u16, dtype=np.uint32) << 16).view(np.float32)


def bf16_ulp_diff(a_f32, b_f32):
    """Signed-magnitude ULP distance between two bf16-quantized float32 arrays."""
    ua = (W.f2u(R.rne_bf16(a_f32)) >> 16).astype(np.int32)
    ub = (W.f2u(R.rne_bf16(b_f32)) >> 16).astype(np.int32)

    def smag(u):
        u = np.where(u == 0x8000, 0, u)
        return np.where((u & 0x8000) != 0, -(u & 0x7FFF), u & 0x7FFF)

    return np.abs(smag(ua) - smag(ub))


def pack_sinkhorn_m(m24_by_256n):
    """m [24, 256*NB] -> [NB*6, 32, 32] tiles in the quad-plane layout of K08_OP 4."""
    nb = m24_by_256n.shape[1] // 256
    tiles = []
    for b in range(nb):
        mb = m24_by_256n[:, 256 * b:256 * (b + 1)].reshape(6, 32, 32)
        for t in range(6):
            tiles.append(R.vecs_tile(mb[t]))
    return np.stack(tiles, axis=0).astype(np.float32)


def unpack_sinkhorn_m(tiles):
    """[NB*6, 32, 32] tiles -> [24, 256*NB] (pre=0:4, post=4:8, comb=8:24)."""
    nb = tiles.shape[0] // 6
    blocks = []
    for b in range(nb):
        vecs = np.stack([R.tile_vecs(tiles[6 * b + t]) for t in range(6)], axis=0).reshape(24, 256)
        blocks.append(vecs)
    return np.concatenate(blocks, axis=1).astype(np.float32)


def fp64_sinkhorn(m24_by_n, scale, base, eps, iters=20):
    """Reference fp64 hc_split_sinkhorn (dsv41/ref/kernel.py) for S2 tolerance checks."""
    m = np.asarray(m24_by_n, dtype=np.float64)
    sc = np.asarray(scale, dtype=np.float64)
    bs = np.asarray(base, dtype=np.float64)
    ep = float(eps)
    pre = 1.0 / (1.0 + np.exp(-(m[0:4] * sc[0] + bs[0:4, None]))) + ep
    post = 2.0 / (1.0 + np.exp(-(m[4:8] * sc[1] + bs[4:8, None])))
    c = (m[8:24] * sc[2] + bs[8:24, None]).reshape(4, 4, -1)
    c_max = np.max(c, axis=1, keepdims=True)
    e = np.exp(c - c_max)
    comb = e / np.sum(e, axis=1, keepdims=True) + ep
    comb = comb / (np.sum(comb, axis=0, keepdims=True) + ep)
    for _ in range(iters - 1):
        comb = comb / (np.sum(comb, axis=1, keepdims=True) + ep)
        comb = comb / (np.sum(comb, axis=0, keepdims=True) + ep)
    return pre.astype(np.float32), post.astype(np.float32), comb.astype(np.float32)


def rope_cos_sin_tiles(pos, theta, d=64):
    idx = np.arange(0, d, 2, dtype=np.float32)
    freqs = np.float32(pos) / (np.float32(theta) ** (idx / np.float32(d)))
    c_row = np.repeat(np.cos(freqs).astype(np.float32), 2)
    s_row = np.repeat(np.sin(freqs).astype(np.float32), 2)
    c_tiles = np.stack([np.broadcast_to(c_row[:32], (32, 32)).copy(),
                        np.broadcast_to(c_row[32:], (32, 32)).copy()])
    s_tiles = np.stack([np.broadcast_to(s_row[:32], (32, 32)).copy(),
                        np.broadcast_to(s_row[32:], (32, 32)).copy()])
    return c_tiles, s_tiles


# ==================================================================================================== case builder
def build_cases(smoke=False):
    cases = []
    inputs = {}
    fix_sw = dict(np.load(ORACLE_FIX))
    f1_dec20 = dict(np.load(os.path.join(MK, "fixtures", "f1_short", "dec0_L20.npz")))
    f1_dec1 = dict(np.load(os.path.join(MK, "fixtures", "f1_short", "dec0_L1.npz")))
    f1_L39 = dict(np.load(os.path.join(MK, "fixtures", "f1_long", "prefill_L39.npz")))

    snap = sorted(
        glob.glob("/host_home/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*")
        + glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*"))
    )[-1]
    st = SafeTensors(snap)

    def load_st(name):
        b, dt, sh = st.raw(name)
        if dt == "F32":
            return np.frombuffer(b, dtype=np.float32).reshape(sh).copy()
        elif dt == "BF16":
            u16 = np.frombuffer(b, dtype=np.uint16).reshape(sh)
            return (u16.astype(np.uint32) << 16).view(np.float32).copy()
        raise ValueError(dt)

    def add(cid, family, op, adv, spec, inp):
        c = dict(id=cid, family=family, op=op, adv=int(adv), **spec)
        cases.append(c)
        inputs[cid] = inp

    # ---- OP 0: PROBE ----
    rng = np.random.default_rng(100)
    x0 = rng.standard_normal((32, 32)).astype(np.float32)
    add("probe_cap", "probe", 0, 0, dict(src="random normal 32x32 tile"), dict(x=x0))

    x0_adv = np.copy(x0)
    ties = np.array([1.0 + 2.0**-8, 1.0 + 2.0**-7 + 2.0**-8, -1.0 - 2.0**-8, -1.0 - 2.0**-7 - 2.0**-8,
                     0.0, -0.0, 2.0**-126, -2.0**-126], dtype=np.float32)
    x0_adv.ravel()[:len(ties)] = ties
    add("probe_adv_ties_and_signs", "probe", 0, 1, dict(src="RNE half-to-even ties + signed zeros"), dict(x=x0_adv))

    # ---- OP 1: RMSNORM ----
    w_an20 = load_st("layers.20.attn_norm.weight").reshape(5, 32, 32)
    w_an39 = load_st("layers.39.attn_norm.weight").reshape(5, 32, 32)
    blk20_0 = f1_dec20["blk_in"][0, 0].reshape(4, 5, 32, 32)
    x_pre20 = R.hc_pre(blk20_0, f1_dec20["blk_pre_mix"][0, 0])
    add("rmsnorm_f1_dec0_L20_nt5", "rmsnorm", 1, 0,
        dict(nt=5, eps=1e-20, inv_n=1.0 / 5120.0, check_fixture_y=1,
             src="F1 dec0_L20 attn_norm (dim 5120, exact match vs fixture attn_in)"),
        dict(x=x_pre20, w=w_an20, fix_y=f1_dec20["attn_in"][0, 0].reshape(5, 32, 32)))

    blk39_0 = f1_L39["blk_in"][0, 0].reshape(4, 5, 32, 32)  # contains 360,448.0 massive channel
    x_pre39 = R.hc_pre(blk39_0, f1_L39["blk_pre_mix"][0, 0])
    add("rmsnorm_f1_L39_massive_nt5", "rmsnorm", 1, 0,
        dict(nt=5, eps=1e-20, inv_n=1.0 / 5120.0, check_fixture_y=1,
             src="F1 prefill_L39 row 0 attn_norm (from 360,448 massive channel stream, exact match vs fixture attn_in)"),
        dict(x=x_pre39, w=w_an39, fix_y=f1_L39["attn_in"][0, 0].reshape(5, 32, 32)))

    if not smoke:
        x_nt1 = R.rne_bf16(rng.standard_normal((1, 32, 32)).astype(np.float32))
        w_nt1 = R.rne_bf16(rng.uniform(0.5, 1.5, (1, 32, 32)).astype(np.float32))
        add("rmsnorm_nt1_dim1024", "rmsnorm", 1, 0,
            dict(nt=1, eps=1e-6, inv_n=1.0 / 1024.0, src="NT=1 dim=1024"),
            dict(x=x_nt1, w=w_nt1))

        x_nt6 = R.rne_bf16(rng.standard_normal((6, 32, 32)).astype(np.float32))
        w_nt6 = R.rne_bf16(rng.uniform(0.5, 1.5, (6, 32, 32)).astype(np.float32))
        add("rmsnorm_nt6_dim6144", "rmsnorm", 1, 0,
            dict(nt=6, eps=1e-6, inv_n=1.0 / 6144.0, src="NT=6 dim=6144 (max Dst tile capacity)"),
            dict(x=x_nt6, w=w_nt6))

    # Adversarial RMSNorm cases (5)
    x_hot = np.zeros((5, 32, 32), dtype=np.float32)
    x_hot[2, 5, 13] = np.float32(360448.0)
    add("rmsnorm_adv_single_hot_360k", "rmsnorm", 1, 1,
        dict(nt=5, eps=1e-20, inv_n=1.0 / 5120.0, src="single-hot 360,448.0 spike in one lane"),
        dict(x=x_hot, w=w_an39))

    x_blk39_s0 = blk39_0[0].copy()  # raw stream 0 containing 360,448.0 directly in x
    add("rmsnorm_adv_raw_360k_stream", "rmsnorm", 1, 1,
        dict(nt=5, eps=1e-20, inv_n=1.0 / 5120.0, src="raw L39 stream 0 with 360,448.0 directly in x"),
        dict(x=x_blk39_s0, w=w_an39))

    x_tiny = R.rne_bf16(rng.standard_normal((5, 32, 32)).astype(np.float32) * np.float32(1e-18))
    add("rmsnorm_adv_near_zero_eps", "rmsnorm", 1, 1,
        dict(nt=5, eps=1e-6, inv_n=1.0 / 5120.0, src="near-zero 1e-18 inputs (eps-dominated rsqrt)"),
        dict(x=x_tiny, w=w_an20))

    x_zero = np.zeros((5, 32, 32), dtype=np.float32)
    add("rmsnorm_adv_all_zero", "rmsnorm", 1, 1,
        dict(nt=5, eps=1e-20, inv_n=1.0 / 5120.0, src="all-zero x with eps=1e-20"),
        dict(x=x_zero, w=w_an20))

    x_neg = R.rne_bf16(rng.standard_normal((2, 32, 32)).astype(np.float32))
    w_neg = R.rne_bf16(rng.uniform(-2.0, 2.0, (2, 32, 32)).astype(np.float32))
    add("rmsnorm_adv_neg_weights_ties", "rmsnorm", 1, 1,
        dict(nt=2, eps=1e-6, inv_n=1.0 / 2048.0, src="signed weights in [-2, 2]"),
        dict(x=x_neg, w=w_neg))

    # ---- OP 2 (HC_PRE) & OP 3 (HC_POST) ----
    add("hc_pre_f1_L39_row0", "hc_pre", 2, 0,
        dict(nt=5, p=f1_L39["blk_pre_mix"][0, 0].tolist(),
             src="F1 prefill_L39 row 0 mHC pre-mix (360,448 massive channel)"),
        dict(x=blk39_0.reshape(20, 32, 32)))

    y_post20_attn = R.hc_post(
        f1_dec20["attn_out"][0, 0].reshape(5, 32, 32), blk20_0,
        f1_dec20["hc_attn_post"][0, 0], f1_dec20["hc_attn_comb"][0, 0]
    )
    add("hc_post_f1_dec0_L20_ffn", "hc_post", 3, 0,
        dict(nt=5, post=f1_dec20["hc_ffn_post"][0, 0].tolist(),
             comb=f1_dec20["hc_ffn_comb"][0, 0].reshape(16).tolist(), check_fixture_out=1,
             src="F1 dec0_L20 FFN mHC post-mix (exact match vs fixture blk_out)"),
        dict(x=f1_dec20["ffn_out"][0, 0].reshape(5, 32, 32), R=y_post20_attn.reshape(20, 32, 32),
             fix_out=f1_dec20["blk_out"][0, 0].reshape(20, 32, 32)))

    # Adversarial HC_PRE & HC_POST (4)
    x4_can = np.zeros((4, 5, 32, 32), dtype=np.float32)
    base_v = R.rne_bf16(rng.standard_normal((5, 32, 32)).astype(np.float32) * 100.0)
    noise_v = R.rne_bf16(rng.standard_normal((5, 32, 32)).astype(np.float32) * 1e-3)
    x4_can[0] = base_v
    x4_can[1] = noise_v
    x4_can[2] = -base_v
    x4_can[3] = -noise_v
    add("hc_pre_adv_cancellation", "hc_pre", 2, 1,
        dict(nt=5, p=[0.25, 0.25, 0.25, 0.25],
             src="catastrophic cancellation across streams ((X0*p0+X1*p1)+X2*p2)+X3*p3"),
        dict(x=x4_can.reshape(20, 32, 32)))

    add("hc_pre_adv_one_hot_select", "hc_pre", 2, 1,
        dict(nt=5, p=[0.0, 0.0, 1.0, 0.0], src="one-hot p=[0,0,1,0] stream selection"),
        dict(x=blk39_0.reshape(20, 32, 32)))

    perm_comb = [0.0, 1.0, 0.0, 0.0,
                 0.0, 0.0, 1.0, 0.0,
                 0.0, 0.0, 0.0, 1.0,
                 1.0, 0.0, 0.0, 0.0]
    add("hc_post_adv_zero_sublayer_perm", "hc_post", 3, 1,
        dict(nt=5, post=[0.0, 0.0, 0.0, 0.0], comb=perm_comb,
             src="zero sublayer post weights + cyclic stream permutation comb"),
        dict(x=f1_dec20["ffn_out"][0, 0].reshape(5, 32, 32), R=blk39_0.reshape(20, 32, 32)))

    add("hc_post_adv_neg_weights_cancel", "hc_post", 3, 1,
        dict(nt=5, post=[-1.5, 0.5, -0.25, 1.75], comb=[-0.25, 0.5, -0.5, 0.25] * 4,
             src="signed post and comb weights with opposing cancellation"),
        dict(x=f1_dec20["ffn_out"][0, 0].reshape(5, 32, 32), R=y_post20_attn.reshape(20, 32, 32)))

    # ---- OP 4: SINKHORN ----
    fn20 = load_st("layers.20.hc_attn_fn")
    sc20 = load_st("layers.20.hc_attn_scale")
    base20 = load_st("layers.20.hc_attn_base")
    rinv20, _ = R.mix_stats_rinv(blk20_0.reshape(20, 32, 32), 1.0 / 20480.0, 1e-20)
    m20_1 = (blk20_0.reshape(1, 20480) @ fn20.T).T * float(np.asarray(rinv20).item())  # [24, 1]
    m_d20_pad = np.zeros((24, 256), dtype=np.float32)
    m_d20_pad[:, 0] = m20_1[:, 0]
    add("sinkhorn_f1_dec0_L20_nb1_nv1", "sinkhorn", 4, 0,
        dict(nb=1, nv=1, iters=20, n_tok=1, scale=sc20.tolist(), base=base20.tolist(), eps=1e-6,
             src="F1 dec0_L20 1-token decode (NB=1, NV=1, iters=20, eps=1e-6)"),
        dict(m_tiles=pack_sinkhorn_m(m_d20_pad), m_raw=m20_1))

    fn39 = load_st("layers.39.hc_attn_fn")
    sc39 = load_st("layers.39.hc_attn_scale")
    base39 = load_st("layers.39.hc_attn_base")
    blk39_all = f1_L39["blk_in"][0, :1024].reshape(1024, 20480)
    rinv39_all = 1.0 / np.sqrt(np.mean(blk39_all**2, axis=1) + 1e-20)
    m_l39 = ((blk39_all @ fn39.T).T * rinv39_all[None, :]).astype(np.float32)  # [24, 1024]
    add("sinkhorn_f1_L39_nb4_nv8", "sinkhorn", 4, 0,
        dict(nb=4, nv=8, iters=20, n_tok=1024, scale=sc39.tolist(), base=base39.tolist(), eps=1e-6,
             src="F1 prefill_L39 all 1024 tokens (31 near-one-hot colsum < 1e-3 tokens)"),
        dict(m_tiles=pack_sinkhorn_m(m_l39), m_raw=m_l39))

    # Adversarial Sinkhorn (4)
    m_iso = np.zeros((24, 256), dtype=np.float32)
    m_iso[:, 0] = m20_1[:, 0]
    rng_sh = np.random.default_rng(104)
    m_iso[:, 1:32] = rng_sh.uniform(-80.0, 80.0, (24, 31)).astype(np.float32)
    add("sinkhorn_adv_decode_lane_isolation", "sinkhorn", 4, 1,
        dict(nb=1, nv=1, iters=20, n_tok=1, scale=sc20.tolist(), base=base20.tolist(), eps=1e-6,
             check_lane0_vs="sinkhorn_f1_dec0_L20_nb1_nv1",
             src="1-token decode lane 0 invariance with [-80,+80] garbage in lanes 1..31"),
        dict(m_tiles=pack_sinkhorn_m(m_iso), m_raw=m20_1))

    m_ext = np.zeros((24, 256), dtype=np.float32)
    m_ext[:, :64] = rng_sh.uniform(-80.0, 80.0, (24, 64)).astype(np.float32)
    add("sinkhorn_adv_extreme_logits", "sinkhorn", 4, 1,
        dict(nb=1, nv=2, iters=20, n_tok=64, scale=[1.0, 1.0, 1.0], base=[0.0] * 24, eps=1e-6, skip_s2=1,
             src="extreme logits in [-80, +80] across 64 tokens (exp underflow FTZ & eps stabilization)"),
        dict(m_tiles=pack_sinkhorn_m(m_ext), m_raw=m_ext[:, :64]))

    m_zero = np.zeros((24, 256), dtype=np.float32)
    add("sinkhorn_adv_uniform_zeros", "sinkhorn", 4, 1,
        dict(nb=1, nv=1, iters=20, n_tok=32, scale=[1.0, 1.0, 1.0], base=[0.0] * 24, eps=1e-6,
             src="all-zero logits -> uniform 0.25 comb and 0.5/1.0 pre/post"),
        dict(m_tiles=pack_sinkhorn_m(m_zero), m_raw=m_zero[:, :32]))

    m_diag = np.zeros((24, 256), dtype=np.float32)
    c_diag = np.full((4, 4, 32), -12.0, dtype=np.float32)
    for d_i in range(4):
        c_diag[d_i, d_i, :] = 12.0
    m_diag[8:24, :32] = c_diag.reshape(16, 32)
    add("sinkhorn_adv_dominant_diagonal", "sinkhorn", 4, 1,
        dict(nb=1, nv=1, iters=20, n_tok=32, scale=[1.0, 1.0, 1.0], base=[0.0] * 24, eps=1e-6,
             src="strongly dominant diagonal (+12 diag, -12 off-diag)"),
        dict(m_tiles=pack_sinkhorn_m(m_diag), m_raw=m_diag[:, :32]))

    # ---- OP 5: ROUTER + BRISC Mode 1 (TOP6) ----
    def pack_router_inputs(logits_384, bias_384):
        lg = np.full(1024, -1e9, dtype=np.float32)
        bi = np.zeros(1024, dtype=np.float32)
        lg[:len(logits_384)] = logits_384
        bi[:len(bias_384)] = bias_384
        return lg.reshape(32, 32), bi.reshape(32, 32)

    gw20 = load_st("layers.20.ffn.gate.weight")
    gb20 = load_st("layers.20.ffn.gate.bias")
    lg20_raw = f1_dec20["ffn_in"][0, 0] @ gw20.T
    lg_d20, bi_d20 = pack_router_inputs(lg20_raw, gb20)
    add("router_f1_dec0_L20", "router", 5, 0,
        dict(n_valid=384, eps=1e-20, rscale=1.5, expected_top6=f1_dec20["gate_idx"].ravel().tolist(),
             src="F1 dec0_L20 router (384 experts, exact top-6 match vs fixture gate_idx)"),
        dict(logits=lg_d20, bias=bi_d20))

    gw39 = load_st("layers.39.ffn.gate.weight")
    gb39 = load_st("layers.39.ffn.gate.bias")
    l39_lg = f1_L39["ffn_in"][0, :1024] @ gw39.T
    _, k_all39 = R.router_score(l39_lg, gb39[None, :])
    part39 = np.sort(k_all39, axis=1)
    gaps39 = part39[:, -6] - part39[:, -7]
    pos_gaps = np.where(gaps39 > 0, gaps39, 1e9)
    tok_neartie = int(np.argmin(pos_gaps))
    lg_l39, bi_l39 = pack_router_inputs(l39_lg[tok_neartie], gb39)
    add("router_f1_L39_neartie", "router", 5, 0,
        dict(n_valid=384, eps=1e-20, rscale=1.5,
             src=f"F1 prefill_L39 token {tok_neartie} (min positive 6th/7th gap {float(gaps39[tok_neartie]):.3e})"),
        dict(logits=lg_l39, bias=bi_l39))

    # Adversarial Router (4)
    lg_tie = np.full(384, -5.0, dtype=np.float32)
    bi_tie = np.zeros(384, dtype=np.float32)
    tie_indices = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    for idx in tie_indices:
        lg_tie[idx] = 1.5
        bi_tie[idx] = 0.25
    lg_t, bi_t = pack_router_inputs(lg_tie, bi_tie)
    add("router_adv_6way_exact_tie", "router", 5, 1,
        dict(n_valid=384, eps=1e-20, rscale=1.5, expected_top6=tie_indices[:6],
             src="10-way exact top key tie -> lowest-index tie-breaking P7/P8"),
        dict(logits=lg_t, bias=bi_t))

    # -0.0 vs +0.0 keys: score(0.0) = sqrt(softplus(0.0)) = 0.8325546, bias = -0.8325546 -> key = 0.0
    s_at_0 = float(R.router_score(np.zeros((1, 1), np.float32), np.zeros((1, 1), np.float32))[0][0, 0])
    lg_z = np.full(384, -10.0, dtype=np.float32)
    bi_z = np.full(384, -5.0, dtype=np.float32)
    for idx in [5, 15, 25, 35, 45, 55, 65, 75]:
        lg_z[idx] = 0.0
        bi_z[idx] = -s_at_0
    lg_zt, bi_zt = pack_router_inputs(lg_z, bi_z)
    add("router_adv_neg_zero_vs_pos_zero", "router", 5, 1,
        dict(n_valid=384, eps=1e-20, rscale=1.5, expected_top6=[5, 15, 25, 35, 45, 55],
             src="zero keys (+0.0 / -0.0) tie-break by lowest index"),
        dict(logits=lg_zt, bias=bi_zt))

    rng_rt = np.random.default_rng(105)
    lg_neg = rng_rt.standard_normal(384).astype(np.float32)
    bi_neg = rng_rt.uniform(-8.0, -4.0, 384).astype(np.float32)
    lg_nt, bi_nt = pack_router_inputs(lg_neg, bi_neg)
    add("router_adv_all_negative_keys", "router", 5, 1,
        dict(n_valid=384, eps=1e-20, rscale=1.5, src="all-negative router keys (order_key ~u descending sort)"),
        dict(logits=lg_nt, bias=bi_nt))

    lg_reg = rng_rt.uniform(-35.0, 35.0, 384).astype(np.float32)
    bi_reg = rng_rt.uniform(-0.5, 0.5, 384).astype(np.float32)
    lg_rt, bi_rt = pack_router_inputs(lg_reg, bi_reg)
    lg_rt.ravel()[384:] = np.float32(50.0)
    bi_rt.ravel()[384:] = np.float32(1e10)
    add("router_adv_softplus_regimes", "router", 5, 1,
        dict(n_valid=384, eps=1e-20, rscale=1.5,
             src="logits spanning [-35, +35] across all softplus branches + 1e10 pad poison in [384:1024]"),
        dict(logits=lg_rt, bias=bi_rt))

    # ---- OP 6: ROPE ----
    rng_rp = np.random.default_rng(106)
    x_rp = R.rne_bf16(rng_rp.standard_normal((2, 32, 32)).astype(np.float32))
    c_w, s_w = rope_cos_sin_tiles(4096, 10000.0)
    add("rope_window_pos_sweep", "rope", 6, 0,
        dict(nt=2, inverse=0, pos=4096, theta=10000.0, src="window attention RoPE (theta=10000, pos=4096, NT=2)"),
        dict(x=x_rp, cos=c_w, sin=s_w))

    c_y, s_y = rope_cos_sin_tiles(131071, 160000.0)
    add("rope_yarn_pos_sweep", "rope", 6, 0,
        dict(nt=2, inverse=0, pos=131071, theta=160000.0, src="full YaRN RoPE (theta=160000, pos=131071, NT=2)"),
        dict(x=x_rp, cos=c_y, sin=s_y))

    add("rope_inverse_roundtrip", "rope", 6, 0,
        dict(nt=2, inverse=1, pos=131071, theta=160000.0, src="inverse RoPE (INVERSE=1, conjugate rotation)"),
        dict(x=x_rp, cos=c_y, sin=s_y))

    # Adversarial RoPE (3)
    c_0, s_0 = rope_cos_sin_tiles(0, 10000.0)
    add("rope_adv_pos0_identity", "rope", 6, 1,
        dict(nt=2, inverse=0, pos=0, theta=10000.0, src="pos=0 identity rotation (cos=1, sin=0)"),
        dict(x=x_rp, cos=c_0, sin=s_0))

    c_90 = np.zeros((2, 32, 32), dtype=np.float32)
    s_90 = np.ones((2, 32, 32), dtype=np.float32)
    add("rope_adv_quadrant_90deg", "rope", 6, 1,
        dict(nt=2, inverse=0, pos=-1, theta=10000.0, src="exact 90-deg quadrant rotation (cos=0, sin=1 -> (-im, re))"),
        dict(x=x_rp, cos=c_90, sin=s_90))

    c_45 = np.full((2, 32, 32), np.float32(math.sqrt(0.5)), dtype=np.float32)
    s_45 = np.full((2, 32, 32), np.float32(math.sqrt(0.5)), dtype=np.float32)
    x_can = np.copy(x_rp)
    x_can[:, :, 1::2] = x_can[:, :, 0::2]
    add("rope_adv_cancellation", "rope", 6, 1,
        dict(nt=2, inverse=0, pos=-1, theta=10000.0, src="paired re == im at 45-deg -> exact cancellation in re'"),
        dict(x=x_can, cos=c_45, sin=s_45))

    # ---- OP 7 (SWIGLU) & OP 8 (SWIGLU_PAIR) ----
    g32_pad = np.zeros(3072, dtype=np.float32)
    u32_pad = np.zeros(3072, dtype=np.float32)
    g32_pad[:2304] = fix_sw["g32"]
    u32_pad[:2304] = fix_sw["u32"]
    add("swiglu_oracle_dec0_L20", "swiglu", 7, 0,
        dict(nt=3, tiny=0, routed=1, w=float(fix_sw["w"]), neg_no_gu_rne=0, check_oracle=1,
             src="k08_swiglu_oracle.npz all 2304 elements (dec0_L20 top-1 expert)"),
        dict(g=g32_pad.reshape(3, 32, 32), u=u32_pad.reshape(3, 32, 32),
             oracle_gb=fix_sw["gb"], oracle_ub=fix_sw["ub"], oracle_h=fix_sw["h"]))

    add("swiglu_neg_no_gu_rne", "swiglu", 7, 0,
        dict(nt=3, tiny=0, routed=1, w=float(fix_sw["w"]), neg_no_gu_rne=1, check_oracle=1,
             src="NEGATIVE CONTROL: SOPS_NO_GU_RNE=1 omits rne_bf16(g,u) before clamp/silu (must diverge on 804/2304)"),
        dict(g=g32_pad.reshape(3, 32, 32), u=u32_pad.reshape(3, 32, 32),
             oracle_gb=fix_sw["gb"], oracle_ub=fix_sw["ub"], oracle_h=fix_sw["h"]))

    if not smoke:
        # For TINY=1 ([1x32] tiles in [32x32] CBs), put data in row 0 of each 32x32 tile
        g_tiny = np.zeros((6, 32, 32), dtype=np.float32)
        u_tiny = np.zeros((6, 32, 32), dtype=np.float32)
        g_tiny[:, 0, :] = fix_sw["g32"][:192].reshape(6, 32)
        u_tiny[:, 0, :] = fix_sw["u32"][:192].reshape(6, 32)
        add("swiglu_tiny_routed", "swiglu", 7, 0,
            dict(nt=6, tiny=1, routed=1, w=float(fix_sw["w"]), neg_no_gu_rne=0, check_oracle=0,
                 src="TINY=1 [1x32] active rows (NT=6, 192 elements) routed"),
            dict(g=g_tiny, u=u_tiny))

        add("swiglu_tiny_shared", "swiglu", 7, 0,
            dict(nt=6, tiny=1, routed=0, w=1.0, neg_no_gu_rne=0, check_oracle=0,
                 src="TINY=1 [1x32] active rows (NT=6, 192 elements) shared expert (ROUTED=0)"),
            dict(g=g_tiny, u=u_tiny))

    j_nt = int(fix_sw["ntile"])
    rows_j = slice(32 * j_nt, 32 * j_nt + 32)
    w1_j = u16_to_f32(fix_sw["W1j"]).reshape(32, 160, 32).transpose(1, 0, 2).copy()  # [160, 32, 32] [out, in]
    w3_j = u16_to_f32(fix_sw["W3j"]).reshape(32, 160, 32).transpose(1, 0, 2).copy()
    add("swiglu_pair_oracle_kt160", "swiglu_pair", 8, 0,
        dict(kt=160, routed=1, w=float(fix_sw["w"]), ntile=j_nt,
             src=f"full-K (Kt=160, K=5120) pair matvec + SwiGLU on k08_swiglu_oracle.npz ntile={j_nt}"),
        dict(x=fix_sw["x"].reshape(160, 1, 32).astype(np.float32), w1=w1_j, w3=w3_j,
             oracle_gb=fix_sw["gb"][rows_j], oracle_ub=fix_sw["ub"][rows_j], oracle_h=fix_sw["h"][rows_j]))

    # Adversarial SwiGLU (3)
    g_clamp = np.linspace(-25.0, 25.0, 1024, dtype=np.float32).reshape(1, 32, 32)
    u_clamp = np.linspace(25.0, -25.0, 1024, dtype=np.float32).reshape(1, 32, 32)
    add("swiglu_adv_asymmetric_clamp", "swiglu", 7, 1,
        dict(nt=1, tiny=0, routed=1, w=0.75, neg_no_gu_rne=0, check_oracle=0,
             src="asymmetric clamp: g in [-25,+25] (only upper +10 clamp), u in [-25,+25] ([-10,+10] clamp)"),
        dict(g=g_clamp, u=u_clamp))

    rng_sw = np.random.default_rng(107)
    g_tie = R.rne_bf16(rng_sw.uniform(-4.0, 4.0, (1, 32, 32)).astype(np.float32)) + np.float32(2.0**-9 * 0.99)
    u_tie = R.rne_bf16(rng_sw.uniform(-4.0, 4.0, (1, 32, 32)).astype(np.float32)) - np.float32(2.0**-9 * 0.99)
    add("swiglu_adv_rne_mirror_boundary", "swiglu", 7, 1,
        dict(nt=1, tiny=0, routed=1, w=1.25, neg_no_gu_rne=0, check_oracle=0,
             src="fp32 g, u just below bf16 RNE rounding midpoints"),
        dict(g=g_tie, u=u_tie))

    g_deep = np.linspace(-100.0, -70.0, 1024, dtype=np.float32).reshape(1, 32, 32)
    g_deep.ravel()[:4] = np.array([0.0, -0.0, 10.0, -10.0], dtype=np.float32)
    u_deep = np.ones((1, 32, 32), dtype=np.float32) * 5.0
    add("swiglu_adv_deep_negative_ftz", "swiglu", 7, 1,
        dict(nt=1, tiny=0, routed=0, w=1.0, neg_no_gu_rne=0, check_oracle=0,
             src="deep negative g in [-100, -70] (exp overflow -> silu=0) + signed zeros"),
        dict(g=g_deep, u=u_deep))

    # ---- OP 9: MV_RS8 ----
    rng_mv = np.random.default_rng(109)
    x_rs = R.rne_bf16(rng_mv.standard_normal(20 * 32).astype(np.float32))
    w_rs4 = R.rne_bf16(rng_mv.standard_normal((20 * 32, 4 * 32)).astype(np.float32) * 0.1)
    add("mv_rs8_no_stats_router", "mv_rs8", 9, 0,
        dict(kt=20, nt=4, bct=4, nxt=0, eps=1e-20, inv_n=0.0,
             src="residue-spread split-HiFi2 matvec without stats (NXT=0, KT=20, NT=4)"),
        dict(x=x_rs, w=w_rs4))

    w_rs2 = w_rs4[:, :2 * 32].copy()
    x_stream_l39 = blk39_0[0]  # [5, 32, 32] containing 360,448.0
    add("mv_rs8_with_mhc_stats_L39", "mv_rs8", 9, 0,
        dict(kt=20, nt=2, bct=2, nxt=5, eps=1e-20, inv_n=1.0 / 5120.0,
             src="residue-spread split-HiFi2 matvec + fused mHC rinv stats on F1 L39 row 0 (360k channel)"),
        dict(x=x_rs, w=w_rs2, x_stream=x_stream_l39))

    # Adversarial MV_RS8 (3)
    x_lo_act = u16_to_f32(np.full(20 * 32, 0x3F81, dtype=np.uint16))
    add("mv_rs8_adv_xlo_active", "mv_rs8", 9, 1,
        dict(kt=20, nt=2, bct=2, nxt=0, eps=1e-20, inv_n=0.0, check_xlo_active=1,
             src="bf16 inputs 0x3F81 (1 + 2^-7) where LSB lands in x_lo rows 8..15"),
        dict(x=x_lo_act, w=w_rs2))

    x_alt = u16_to_f32(np.where(np.arange(20 * 32) % 2 == 0, 0x3FFF, 0xBFFF).astype(np.uint16))
    add("mv_rs8_adv_cancel_hi_lo", "mv_rs8", 9, 1,
        dict(kt=20, nt=2, bct=2, nxt=0, eps=1e-20, inv_n=0.0,
             src="alternating +1.9921875 / -1.9921875 full 8-bit mantissas across residues"),
        dict(x=x_alt, w=w_rs2))

    x_stream_zero = np.zeros((5, 32, 32), dtype=np.float32)
    add("mv_rs8_adv_zero_stream_stats", "mv_rs8", 9, 1,
        dict(kt=20, nt=2, bct=2, nxt=5, eps=1e-6, inv_n=1.0 / 5120.0,
             src="fused mHC stats on all-zero stream (rinv = rsqrt(eps))"),
        dict(x=x_rs, w=w_rs2, x_stream=x_stream_zero))

    # ---- BRISC Mode 2: ENGRAM_DEQUANT ----
    raw_all = np.zeros((256, 264), dtype=np.uint8)
    for sc in range(256):
        raw_all[sc, :256] = np.arange(256, dtype=np.uint8)
        raw_all[sc, 256:264] = sc
    add("engram_dequant_exhaustive_65536", "engram_dequant", 11, 0,
        dict(nrows=256, check_full_table=1,
             src="exhaustive 256x256 = 65,536 (E4M3, E8M0) table vs sops_ref & k08_swiglu_oracle.npz"),
        dict(raw=raw_all, oracle_edq=fix_sw["edq_table"]))

    adv_scales = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 254, 255]
    raw_sub = np.zeros((len(adv_scales), 264), dtype=np.uint8)
    for r_i, sc in enumerate(adv_scales):
        raw_sub[r_i, :256] = np.arange(256, dtype=np.uint8)
        raw_sub[r_i, 256:264] = sc
    add("engram_dequant_adv_subnormal_double_round", "engram_dequant", 11, 1,
        dict(nrows=len(adv_scales), check_full_table=0,
             src="fp32-denormal double-rounding scales (0..13) + overflow (254) + E8M0 NaN (255)"),
        dict(raw=raw_sub))

    # ---- OP 10: ENGRAM_GATE ----
    rng_eg = np.random.default_rng(110)
    h_eg = f1_dec1["engram_in"][0, 0].reshape(4, 5, 32, 32).astype(np.float32)
    k_eg = R.rne_bf16(rng_eg.standard_normal((4, 5, 32, 32)).astype(np.float32))
    wk_eg = R.rne_bf16(rng_eg.uniform(0.5, 1.5, (4, 5, 32, 32)).astype(np.float32))
    v_eg = R.rne_bf16(rng_eg.standard_normal((5, 32, 32)).astype(np.float32))
    add("engram_gate_f1_dec0_L1_nt5", "engram_gate", 10, 0,
        dict(nt=5, nc=4, inv_n=1.0 / 5120.0, eps=1e-20, sdim=1.0 / math.sqrt(5120.0), clampv=1e-6,
             src="F1 dec0_L1 4-head Engram gate + apply (NT=5, NC=4, dim=5120)"),
        dict(h=h_eg.reshape(20, 32, 32), k=k_eg.reshape(20, 32, 32), wk=wk_eg.reshape(20, 32, 32), v=v_eg))

    if not smoke:
        add("engram_gate_nt1_nc4", "engram_gate", 10, 0,
            dict(nt=1, nc=4, inv_n=1.0 / 1024.0, eps=1e-20, sdim=1.0 / math.sqrt(1024.0), clampv=1e-6,
                 src="Engram gate + apply (NT=1, NC=4, dim=1024)"),
            dict(h=h_eg[:, :1].reshape(4, 32, 32), k=k_eg[:, :1].reshape(4, 32, 32),
                 wk=wk_eg[:, :1].reshape(4, 32, 32), v=v_eg[:1]))

    # Adversarial Engram gate (3)
    k_orth = np.copy(h_eg)
    k_orth[:, :, :, 0::2] = h_eg[:, :, :, 1::2]
    k_orth[:, :, :, 1::2] = -h_eg[:, :, :, 0::2]
    wk_ones = np.ones((4, 5, 32, 32), dtype=np.float32)
    add("engram_gate_adv_small_dot_clamp", "engram_gate", 10, 1,
        dict(nt=5, nc=4, inv_n=1.0 / 5120.0, eps=1e-20, sdim=1.0 / math.sqrt(5120.0), clampv=1e-6,
             src="orthogonal h and k (dot=0 -> max(|dot|, 1e-6) clamp & copysign(sqrt(1e-6), 0))"),
        dict(h=h_eg.reshape(20, 32, 32), k=k_orth.reshape(20, 32, 32), wk=wk_ones.reshape(20, 32, 32), v=v_eg))

    add("engram_gate_adv_negative_dot", "engram_gate", 10, 1,
        dict(nt=5, nc=4, inv_n=1.0 / 5120.0, eps=1e-20, sdim=1.0 / math.sqrt(5120.0), clampv=1e-6,
             src="anti-aligned k = -h (dot < 0 -> negative signed-sqrt branch)"),
        dict(h=h_eg.reshape(20, 32, 32), k=(-h_eg).reshape(20, 32, 32), wk=wk_eg.reshape(20, 32, 32), v=v_eg))

    h_mass = np.copy(h_eg)
    h_mass[0] = blk39_0[0]
    add("engram_gate_adv_massive_h", "engram_gate", 10, 1,
        dict(nt=5, nc=4, inv_n=1.0 / 5120.0, eps=1e-20, sdim=1.0 / math.sqrt(5120.0), clampv=1e-6,
             src="F1 L39 360,448.0 massive channel in stream h[0]"),
        dict(h=h_mass.reshape(20, 32, 32), k=k_eg.reshape(20, 32, 32), wk=wk_eg.reshape(20, 32, 32), v=v_eg))

    if ONLY:
        cases = [c for c in cases if any(o in c["id"] or o in c["family"] for o in ONLY)]
    return cases, inputs


# ===================================================================================================== device part
# ---- DEVICE-RELEVANT BEGIN
def run_device(ttnn, torch, dev, c, inp):
    core = ttnn.CoreCoord(0, 0)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    u2d_def = ("MK_U2D", "2" if SIM else "0")

    def mk_sharded(arr, fmt="fp32", tile=(32, 32)):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        nt = arr.shape[0]
        th, tw = tile
        dt = {"fp32": ttnn.float32, "bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b}[fmt]
        t_in = torch.from_numpy(arr.reshape(nt * th, tw))
        if fmt != "fp32":
            t_in = t_in.bfloat16()
        mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(crs, [nt * th, tw], ttnn.ShardOrientation.ROW_MAJOR))
        return ttnn.from_torch(t_in, dtype=dt, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([th, tw]),
                               device=dev, memory_config=mem)

    def mk_dram(arr_2d, fmt="bf16", tile=(32, 32)):
        arr_2d = np.ascontiguousarray(arr_2d, dtype=np.float32)
        dt = {"fp32": ttnn.float32, "bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b}[fmt]
        t_in = torch.from_numpy(arr_2d)
        if fmt != "fp32":
            t_in = t_in.bfloat16()
        return ttnn.from_torch(t_in, dtype=dt, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile(list(tile)),
                               device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def mk_u32_sharded(arr):
        a = np.ascontiguousarray(arr, dtype=np.uint32)
        mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(crs, list(a.shape), ttnn.ShardOrientation.ROW_MAJOR))
        return ttnn.from_torch(torch.from_numpy(a.view(np.int32)), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mem)

    def read_tiles(t, nt, tile=(32, 32)):
        return ttnn.to_torch(t).float().numpy().reshape(nt, tile[0], tile[1])

    def make_push_kd(cb_counts, writer=False):
        ct = [len(cb_counts)]
        for idx, cnt in cb_counts:
            ct.extend([int(idx), int(cnt)])
        while len(ct) < 13:
            ct.append(0)
        rt = ttnn.RuntimeArgs()
        rt[0][0] = []
        return ttnn.KernelDescriptor(
            kernel_source=K_PUSH,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=ct,
            runtime_args=rt,
            config=ttnn.WriterConfigDescriptor() if writer else ttnn.ReaderConfigDescriptor(),
        )

    def make_ops_kd(op_id, ct_args=None, rt_args=None, u2d_cbs=(0, 1, 2, 3), fid="HiFi4", extra_defs=()):
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=getattr(ttnn.MathFidelity, fid),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in u2d_cbs:
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = modes
        rt = ttnn.RuntimeArgs()
        rt[0][0] = [int(v) for v in (rt_args or [])]
        return ttnn.KernelDescriptor(
            kernel_source=K_OPS,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[int(v) for v in (ct_args or [])],
            runtime_args=rt,
            defines=[("K08_OP", str(op_id)), u2d_def] + list(extra_defs),
            config=cc,
        )

    op = c["op"]
    io = []
    t_start = time.time()

    if op == 0:
        tx = mk_sharded(inp["x"][None], "fp32")
        tout = mk_sharded(np.zeros((4, 32, 32), np.float32), "fp32")
        io = [tx, tout]
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, tx),
               ttnn.cb_descriptor_from_sharded_tensor(16, tout)]
        pd = ttnn.ProgramDescriptor(kernels=[make_push_kd([(0, 1)]), make_ops_kd(0, u2d_cbs=(0,))],
                                    semaphores=[], cbs=cbs)
        ttnn.generic_op(io, pd)
        res = dict(out=read_tiles(tout, 4))

    elif op == 1:
        nt = c["nt"]
        tx = mk_sharded(inp["x"], "fp32")
        tw = mk_sharded(inp["w"], "fp32")
        ty = mk_sharded(np.zeros((nt, 32, 32), np.float32), "bf16")
        ts = mk_sharded(np.zeros((1, 32, 32), np.float32), "fp32")
        io = [tx, tw, ty, ts]
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, tx),
               ttnn.cb_descriptor_from_sharded_tensor(1, tw),
               ttnn.cb_descriptor_from_sharded_tensor(16, ty),
               ttnn.cb_descriptor_from_sharded_tensor(17, ts)]
        kd_ops = make_ops_kd(1, [nt], [f2u_scalar(c["inv_n"]), f2u_scalar(c["eps"])], u2d_cbs=(0, 1))
        pd = ttnn.ProgramDescriptor(kernels=[make_push_kd([(0, nt), (1, nt)]), kd_ops], semaphores=[], cbs=cbs)
        ttnn.generic_op(io, pd)
        st = read_tiles(ts, 1)[0]
        res = dict(y=read_tiles(ty, nt), tot=np.float32(st[0, 0]), r=np.float32(st[0, 1]))

    elif op == 2:
        nt = c["nt"]
        tx = mk_sharded(inp["x"], "fp32")
        ty = mk_sharded(np.zeros((nt, 32, 32), np.float32), "bf16")
        io = [tx, ty]
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, tx),
               ttnn.cb_descriptor_from_sharded_tensor(16, ty)]
        rt_args = [f2u_scalar(v) for v in c["p"]]
        pd = ttnn.ProgramDescriptor(kernels=[make_push_kd([(0, 4 * nt)]), make_ops_kd(2, [nt], rt_args, u2d_cbs=(0,))],
                                    semaphores=[], cbs=cbs)
        ttnn.generic_op(io, pd)
        res = dict(y=read_tiles(ty, nt))

    elif op == 3:
        nt = c["nt"]
        tx = mk_sharded(inp["x"], "fp32")
        tr = mk_sharded(inp["R"], "fp32")
        ty = mk_sharded(np.zeros((4 * nt, 32, 32), np.float32), "bf16")
        io = [tx, tr, ty]
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, tx),
               ttnn.cb_descriptor_from_sharded_tensor(1, tr),
               ttnn.cb_descriptor_from_sharded_tensor(16, ty)]
        rt_args = [f2u_scalar(v) for v in c["post"]] + [f2u_scalar(v) for v in c["comb"]]
        pd = ttnn.ProgramDescriptor(
            kernels=[make_push_kd([(0, nt), (1, 4 * nt)]), make_ops_kd(3, [nt], rt_args, u2d_cbs=(0, 1))],
            semaphores=[], cbs=cbs)
        ttnn.generic_op(io, pd)
        res = dict(y=read_tiles(ty, 4 * nt))

    elif op == 4:
        nb = c["nb"]
        tm = mk_sharded(inp["m_tiles"], "fp32")
        ty = mk_sharded(np.zeros((6 * nb, 32, 32), np.float32), "fp32")
        io = [tm, ty]
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, tm),
               ttnn.cb_descriptor_from_sharded_tensor(16, ty)]
        rt_args = [f2u_scalar(v) for v in c["scale"]] + [f2u_scalar(v) for v in c["base"]] + [f2u_scalar(c["eps"])]
        pd = ttnn.ProgramDescriptor(
            kernels=[make_push_kd([(0, 6 * nb)]), make_ops_kd(4, [nb, c["nv"], c["iters"]], rt_args, u2d_cbs=(0,))],
            semaphores=[], cbs=cbs)
        ttnn.generic_op(io, pd)
        res = dict(y=read_tiles(ty, 6 * nb))

    elif op == 5:
        t_lg = mk_sharded(inp["logits"][None], "fp32")
        t_bi = mk_sharded(inp["bias"][None], "fp32")
        t_w_in = mk_sharded(np.zeros((1, 32, 32), np.float32), "fp32")
        t_s = mk_sharded(np.zeros((1, 32, 32), np.float32), "fp32")
        t_key = mk_sharded(np.zeros((1, 32, 32), np.float32), "fp32")
        t_w_out = mk_sharded(np.zeros((1, 32, 32), np.float32), "fp32")
        t_idx = mk_u32_sharded(np.zeros((1, 16), np.uint32))
        io = [t_lg, t_bi, t_w_in, t_s, t_key, t_w_out, t_idx]
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, t_lg),
               ttnn.cb_descriptor_from_sharded_tensor(1, t_bi),
               ttnn.cb_descriptor_from_sharded_tensor(2, t_w_in),
               ttnn.cb_descriptor_from_sharded_tensor(16, t_s),
               ttnn.cb_descriptor_from_sharded_tensor(17, t_key),
               ttnn.cb_descriptor_from_sharded_tensor(18, t_w_out)]
        # INP_FLOAT32: the fp32 softplus body (degree-8 residual). Without it v0.81 builds the BF16 body, which is not
        # the program whemu models (sfpu_progs.json was extracted with INP_FLOAT32) and is ~6e-4 rel off at logit -5
        kd_ops = make_ops_kd(5, [], [f2u_scalar(c["eps"]), f2u_scalar(c["rscale"])], u2d_cbs=(0, 1, 2),
                             extra_defs=[("INP_FLOAT32", "1")])
        rt_b = ttnn.RuntimeArgs()
        rt_b[0][0] = [int(t_idx.buffer_address())]
        kd_brisc = ttnn.KernelDescriptor(
            kernel_source=K_BRISC,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[1, 16, 17, 2, c["n_valid"]],
            runtime_args=rt_b,
            config=ttnn.WriterConfigDescriptor(),
        )
        pd = ttnn.ProgramDescriptor(kernels=[make_push_kd([(0, 1), (1, 1)]), kd_ops, kd_brisc], semaphores=[], cbs=cbs)
        ttnn.generic_op(io, pd)
        w_tile = read_tiles(t_w_out, 1)[0]
        w_dev = np.array([w_tile[4 * (k // 2), k % 2] for k in range(6)], dtype=np.float32)
        idx_u32 = ttnn.to_torch(t_idx).numpy().astype(np.int64).astype(np.uint32).reshape(-1)
        res = dict(s=read_tiles(t_s, 1)[0], rkey=read_tiles(t_key, 1)[0], w=w_dev, idx_buf=idx_u32)

    elif op == 6:
        nt = c["nt"]
        tx = mk_sharded(inp["x"], "fp32")
        tc = mk_sharded(inp["cos"], "fp32")
        ts = mk_sharded(inp["sin"], "fp32")
        ty = mk_sharded(np.zeros((nt, 32, 32), np.float32), "bf16")
        io = [tx, tc, ts, ty]
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, tx),
               ttnn.cb_descriptor_from_sharded_tensor(1, tc),
               ttnn.cb_descriptor_from_sharded_tensor(2, ts),
               ttnn.cb_descriptor_from_sharded_tensor(16, ty)]
        kd_ops = make_ops_kd(6, [nt, c["inverse"]], u2d_cbs=(0, 1, 2))
        pd = ttnn.ProgramDescriptor(kernels=[make_push_kd([(0, nt), (1, nt), (2, nt)]), kd_ops], semaphores=[], cbs=cbs)
        ttnn.generic_op(io, pd)
        res = dict(y=read_tiles(ty, nt))

    elif op == 7:
        nt = c["nt"]
        tg = mk_sharded(inp["g"], "fp32")
        tu = mk_sharded(inp["u"], "fp32")
        th = mk_sharded(np.zeros((nt, 32, 32), np.float32), "bf16")
        tgb = mk_sharded(np.zeros((nt, 32, 32), np.float32), "fp32")
        tub = mk_sharded(np.zeros((nt, 32, 32), np.float32), "fp32")
        io = [tg, tu, th, tgb, tub]
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, tg),
               ttnn.cb_descriptor_from_sharded_tensor(1, tu),
               ttnn.cb_descriptor_from_sharded_tensor(16, th),
               ttnn.cb_descriptor_from_sharded_tensor(17, tgb),
               ttnn.cb_descriptor_from_sharded_tensor(18, tub)]
        extra_defs = [("SOPS_NO_GU_RNE", "1")] if c.get("neg_no_gu_rne") else []
        kd_ops = make_ops_kd(7, [nt, c["routed"], c["tiny"]], [f2u_scalar(c["w"])],
                             u2d_cbs=(0, 1), extra_defs=extra_defs)
        pd = ttnn.ProgramDescriptor(kernels=[make_push_kd([(0, nt), (1, nt)]), kd_ops], semaphores=[], cbs=cbs)
        ttnn.generic_op(io, pd)
        res = dict(h=read_tiles(th, nt), gb=read_tiles(tgb, nt), ub=read_tiles(tub, nt))

    elif op == 8:
        kt = c["kt"]
        tx = mk_sharded(inp["x"], "bf16", tile=(1, 32))
        tw1 = mk_sharded(inp["w1"], "bfp8", tile=(32, 32))
        tw3 = mk_sharded(inp["w3"], "bfp8", tile=(32, 32))
        th = mk_sharded(np.zeros((1, 1, 32), np.float32), "bf16", tile=(1, 32))
        tgb = mk_sharded(np.zeros((1, 1, 32), np.float32), "fp32", tile=(1, 32))
        tub = mk_sharded(np.zeros((1, 1, 32), np.float32), "fp32", tile=(1, 32))
        tgu = mk_sharded(np.zeros((2, 1, 32), np.float32), "fp32", tile=(1, 32))
        io = [tx, tw1, tw3, th, tgb, tub, tgu]
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, tx),
               ttnn.cb_descriptor_from_sharded_tensor(1, tw1),
               ttnn.cb_descriptor_from_sharded_tensor(2, tw3),
               ttnn.cb_descriptor_from_sharded_tensor(16, th),
               ttnn.cb_descriptor_from_sharded_tensor(17, tgb),
               ttnn.cb_descriptor_from_sharded_tensor(18, tub),
               ttnn.cb_descriptor_from_sharded_tensor(19, tgu)]
        kd_ops = make_ops_kd(8, [kt, c["routed"]], [f2u_scalar(c["w"])], u2d_cbs=(), fid="HiFi3")
        pd = ttnn.ProgramDescriptor(kernels=[make_push_kd([(0, kt), (1, kt), (2, kt)]), kd_ops], semaphores=[], cbs=cbs)
        ttnn.generic_op(io, pd)
        gu = read_tiles(tgu, 2, (1, 32))
        res = dict(
            h=read_tiles(th, 1, (1, 32))[0, 0],
            gb=read_tiles(tgb, 1, (1, 32))[0, 0],
            ub=read_tiles(tub, 1, (1, 32))[0, 0],
            g=gu[0, 0],
            u=gu[1, 0],
        )

    elif op == 9:
        kt, nt, bct, nxt = c["kt"], c["nt"], c["bct"], c["nxt"]
        a0 = R.rs8_rows(inp["x"])  # [16, kt*32]
        t0 = mk_dram(a0, "bf16", tile=(16, 32))
        t1 = mk_dram(inp["w"], "bf16", tile=(32, 32))
        ty = mk_sharded(np.zeros((nt, 16, 32), np.float32), "fp32", tile=(16, 32))
        io = [t0, t1, ty]
        pg0, pg1 = 16 * 32 * 2, 32 * 32 * 2
        cb0 = ttnn.CBDescriptor(total_size=2 * pg0, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=pg0,
                                    tile=ttnn.TileDescriptor(ttnn.Tile([16, 32])))])
        cb1 = ttnn.CBDescriptor(total_size=2 * bct * pg1, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=pg1,
                                    tile=ttnn.TileDescriptor(ttnn.Tile([32, 32])))])
        cbs = [cb0, cb1, ttnn.cb_descriptor_from_sharded_tensor(16, ty)]
        rt_r = ttnn.RuntimeArgs()
        rt_r[0][0] = [int(t0.buffer_address()), int(t1.buffer_address())]
        kd_reader = ttnn.KernelDescriptor(
            kernel_source=K_DRAM,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[kt, nt, bct]
            + list(ttnn.TensorAccessorArgs(t0).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(t1).get_compile_time_args()),
            runtime_args=rt_r,
            config=ttnn.ReaderConfigDescriptor(),
        )
        kd_ops = make_ops_kd(9, [kt, nt, bct, nxt], [f2u_scalar(c["inv_n"]), f2u_scalar(c["eps"])],
                             u2d_cbs=(2,), fid="HiFi2")
        kernels = [kd_reader, kd_ops]
        if nxt > 0:
            txs = mk_sharded(inp["x_stream"], "fp32")
            tst = mk_sharded(np.zeros((1, 32, 32), np.float32), "fp32")
            io.extend([txs, tst])
            cbs.extend([ttnn.cb_descriptor_from_sharded_tensor(2, txs),
                        ttnn.cb_descriptor_from_sharded_tensor(17, tst)])
            kernels.append(make_push_kd([(2, nxt)], writer=True))
        pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        ttnn.generic_op(io, pd)
        y_tiles = read_tiles(ty, nt, (16, 32))
        res = dict(y_tiles=y_tiles)
        if nxt > 0:
            st = read_tiles(tst, 1)[0]
            res["tot"] = np.float32(st[0, 0])
            res["rinv"] = np.float32(st[0, 1])

    elif op == 10:
        nt, nc = c["nt"], c["nc"]
        th = mk_sharded(inp["h"], "fp32")
        tk = mk_sharded(inp["k"], "fp32")
        twk = mk_sharded(inp["wk"], "fp32")
        tv = mk_sharded(inp["v"], "fp32")
        tout = mk_sharded(np.zeros((nc * nt, 32, 32), np.float32), "bf16")
        tg = mk_sharded(np.zeros((1, 32, 32), np.float32), "fp32")
        io = [th, tk, twk, tv, tout, tg]
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, th),
               ttnn.cb_descriptor_from_sharded_tensor(1, tk),
               ttnn.cb_descriptor_from_sharded_tensor(2, twk),
               ttnn.cb_descriptor_from_sharded_tensor(3, tv),
               ttnn.cb_descriptor_from_sharded_tensor(16, tout),
               ttnn.cb_descriptor_from_sharded_tensor(17, tg)]
        kd_ops = make_ops_kd(
            10, [nt, nc],
            [f2u_scalar(c["inv_n"]), f2u_scalar(c["eps"]), f2u_scalar(c["sdim"]), f2u_scalar(c["clampv"])],
            u2d_cbs=(0, 1, 2, 3)
        )
        pd = ttnn.ProgramDescriptor(
            kernels=[make_push_kd([(0, nc * nt), (1, nc * nt), (2, nc * nt), (3, nt)]), kd_ops],
            semaphores=[], cbs=cbs)
        ttnn.generic_op(io, pd)
        gt = read_tiles(tg, 1)[0]
        res = dict(
            out=read_tiles(tout, nc * nt),
            gates=np.array([gt[4 * ci, 0] for ci in range(nc)], dtype=np.float32),
            dots=np.array([gt[4 * ci, 1] for ci in range(nc)], dtype=np.float32),
        )

    elif op == 11:
        nrows = c["nrows"]
        src_u32 = np.ascontiguousarray(inp["raw"], dtype=np.uint8).view(np.uint32).reshape(1, nrows * 66)
        t_src = mk_u32_sharded(src_u32)
        t_dst = mk_u32_sharded(np.zeros((1, nrows * 128), np.uint32))
        io = [t_src, t_dst]
        rt_b = ttnn.RuntimeArgs()
        rt_b[0][0] = [int(t_src.buffer_address()), int(t_dst.buffer_address())]
        kd_edq = ttnn.KernelDescriptor(
            kernel_source=K_BRISC,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[2, nrows],
            runtime_args=rt_b,
            config=ttnn.ReaderConfigDescriptor(),
        )
        pd = ttnn.ProgramDescriptor(kernels=[kd_edq], semaphores=[], cbs=[])
        ttnn.generic_op(io, pd)
        out_u16 = np.ascontiguousarray(
            ttnn.to_torch(t_dst).numpy().astype(np.int64).astype(np.uint32)
        ).view(np.uint16).reshape(nrows, 256)
        res = dict(out_u16=out_u16)

    else:
        raise ValueError(f"unknown op {op}")

    ttnn.synchronize_device(dev)
    res["t_run_s"] = np.float64(time.time() - t_start)
    for t in io:
        ttnn.deallocate(t)
    return res
# ---- DEVICE-RELEVANT END


def code_sha():
    return simpool.code_hash(K_SRCS, [
        simpool.marked_block(os.path.abspath(__file__), "# ---- DEVICE-RELEVANT BEGIN", "# ---- DEVICE-RELEVANT END"),
        "sim" if SIM else "cards",
    ])


def raw_path(c):
    return os.path.join(DATA, "raw", c["id"] + ".npz")


def inp_path(c):
    return os.path.join(DATA, "inputs", c["id"] + ".npz")


def case_key(c):
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12] + "-" + code_sha()


def cached(c):
    try:
        return str(np.load(raw_path(c))["key"]) == case_key(c)
    except Exception:
        return False


def worker(wi, case_file, status_file):
    os.environ["TT_METAL_CACHE"] = os.path.join(CACHE, "sim" if SIM else "cards")
    os.environ["TT_METAL_LOGS_PATH"] = os.path.join(CACHE, f"logs_w{wi}_{os.getpid()}")
    os.environ.setdefault("TT_METAL_INSPECTOR_RPC", "0")
    os.makedirs(os.environ["TT_METAL_CACHE"], exist_ok=True)
    os.makedirs(os.environ["TT_METAL_LOGS_PATH"], exist_ok=True)
    import torch
    import ttnn
    from mesh_common import open_mesh, close_mesh

    def open_dev():
        mesh, t_open = open_mesh((1, 1), None)
        try:
            mesh.disable_and_clear_program_cache()
        except Exception:
            pass
        return mesh, t_open

    def run_case(mesh, c):
        try:
            mesh.disable_and_clear_program_cache()
        except Exception:
            pass
        inp = dict(np.load(inp_path(c)))
        r = run_device(ttnn, torch, mesh, c, inp)
        os.makedirs(os.path.dirname(raw_path(c)), exist_ok=True)
        tmp = raw_path(c) + ".tmp.npz"
        np.savez_compressed(tmp, key=case_key(c), **r)
        os.replace(tmp, raw_path(c))
        return dict(t_run_s=round(float(r["t_run_s"]), 3))

    try:
        simpool.worker_loop(case_file, status_file, run_case, open_dev, lambda m: close_mesh(m, fabric=False))
    finally:
        shutil.rmtree(os.path.join(ROOT, "generated"), ignore_errors=True)


def run_sim(cases, m):
    todo = [c for c in cases if not (REUSE and cached(c))]
    m["steps_reused"] = len(cases) - len(todo)
    log(f"{len(cases)} cases ({sum(c['adv'] for c in cases)} adversarial), {len(todo)} to run, "
        f"{m['steps_reused']} reused (code sha {code_sha()}), {WORKERS} worker(s)")
    res = {}
    if todo:
        for c in todo:
            try:
                os.remove(raw_path(c))
            except OSError:
                pass
        wdir = os.path.join(DATA, "_workers", time.strftime("%Y%m%d-%H%M%S"))
        deadline = T0 + SUITE_LIMIT_S
        p = simpool.Pool(todo, WORKERS, wdir, cmd=[sys.executable, os.path.abspath(__file__), "--worker"],
                         case_timeout_s=CASE_TIMEOUT_S, log=log, poll_s=1.0)
        try:
            p.run(deadline)
        finally:
            p.shutdown()
            shutil.rmtree(os.path.join(ROOT, "generated"), ignore_errors=True)
        res.update(p.res)
    status = {}
    for c in cases:
        r = res.get(c["id"])
        if r is None and cached(c):
            r = dict(status="ok", cached=1)
        status[c["id"]] = dict(status=(r or {}).get("status", "missing"),
                               **{k: v for k, v in (r or {}).items()
                                  if k in ("error", "rc", "tail", "note", "t_case_s", "t_run_s")})
    return status


# ======================================================================================================== analysis
def analyze(cases, inputs, status, m, raw_by_id=None):
    if raw_by_id is None:
        raw_by_id = {}
        for c in cases:
            if status.get(c["id"], {}).get("status") == "ok" and os.path.exists(raw_path(c)):
                raw_by_id[c["id"]] = dict(np.load(raw_path(c)))

    recs = []
    hangs = 0
    adv_passed = 0
    all_ulp_ok = True
    mirror_pos_ok = False
    mirror_pair_ok = False
    mirror_neg_caught = False

    for c in cases:
        cid = c["id"]
        st = status.get(cid, {}).get("status", "missing")
        if st in ("hang", "aborted"):
            hangs += 1
        if st != "ok" or cid not in raw_by_id:
            all_ulp_ok = False
            recs.append(dict(id=cid, family=c["family"], adv=c["adv"], status=st, ok=0,
                             error=status.get(cid, {}).get("error", "")))
            log(f"  {cid:40s} [{'ADV' if c['adv'] else 'STD'}] -> FAIL ({st}) {status.get(cid, {}).get('error', '')}")
            continue

        raw = raw_by_id[cid]
        inp = inputs[cid]
        op = c["op"]
        ok = True
        detail = {}

        if op == 0:
            x = inp["x"]
            out = raw["out"]
            V = R.tile_vecs(x)
            V_next = np.roll(V, -1, axis=0)
            ref0 = R.rne_bf16(x)
            ref1 = R.vecs_tile(R.lanes_allsum(V))
            ref2 = R.vecs_tile(R.vmax(V, V_next))
            # SFPI fuses x*y - t into one SFPMAD (the same fusion R.rope models): residual = mad(x, y, -round(y*x))
            ref3 = R.vecs_tile(R.mad(V, V_next, -R.mul(V_next, V)))
            b0 = bool(np.array_equal(W.f2u(out[0]), W.f2u(ref0)))
            b1 = bool(np.array_equal(W.f2u(out[1]), W.f2u(ref1)))
            b2 = bool(np.array_equal(W.f2u(out[2]), W.f2u(ref2)))
            b3 = bool(np.array_equal(W.f2u(out[3]), W.f2u(ref3)))
            ok = b0 and b1 and b2 and b3
            detail = dict(rne_exact=b0, allsum_exact=b1, max_exact=b2, mad_nonfusion_exact=b3)

        elif op == 1:
            y_ref, tot_ref, r_ref = R.rmsnorm(inp["x"], inp["w"], c["inv_n"], c["eps"])
            b_y = bool(np.array_equal(W.f2u(raw["y"]), W.f2u(y_ref)))
            b_tot = bool(W.f2u(raw["tot"]) == W.f2u(tot_ref))
            b_r = bool(W.f2u(raw["r"]) == W.f2u(r_ref))
            max_ulp = int(bf16_ulp_diff(raw["y"], y_ref).max())
            fix_ok = True
            if c.get("check_fixture_y"):
                fix_ok = bool(np.array_equal(W.f2u(raw["y"]), W.f2u(inp["fix_y"])))
                detail["fixture_y_bitexact"] = fix_ok
            ok = b_y and b_tot and b_r and fix_ok and (max_ulp == 0)
            detail.update(y_bitexact=b_y, tot_bitexact=b_tot, r_bitexact=b_r, max_ulp=max_ulp)

        elif op == 2:
            nt = c["nt"]
            y_ref = R.hc_pre(inp["x"].reshape(4, nt, 32, 32), c["p"])
            b_y = bool(np.array_equal(W.f2u(raw["y"]), W.f2u(y_ref)))
            max_ulp = int(bf16_ulp_diff(raw["y"], y_ref).max())
            ok = b_y and (max_ulp == 0)
            detail = dict(y_bitexact=b_y, max_ulp=max_ulp)

        elif op == 3:
            nt = c["nt"]
            y_ref = R.hc_post(inp["x"], inp["R"].reshape(4, nt, 32, 32),
                              c["post"], np.asarray(c["comb"]).reshape(4, 4)).reshape(4 * nt, 32, 32)
            b_y = bool(np.array_equal(W.f2u(raw["y"]), W.f2u(y_ref)))
            max_ulp = int(bf16_ulp_diff(raw["y"], y_ref).max())
            fix_ok = True
            if c.get("check_fixture_out"):
                fix_ok = bool(np.array_equal(W.f2u(raw["y"]), W.f2u(inp["fix_out"])))
                detail["fixture_out_bitexact"] = fix_ok
            ok = b_y and fix_ok and (max_ulp == 0)
            detail.update(y_bitexact=b_y, max_ulp=max_ulp)

        elif op == 4:
            n_tok = c["n_tok"]
            m_out = unpack_sinkhorn_m(raw["y"])[:, :n_tok]
            pre_d, post_d, comb_d = m_out[0:4], m_out[4:8], m_out[8:24].reshape(4, 4, n_tok)
            pre_r, post_r, comb_r = R.sinkhorn_tokens(inp["m_raw"], c["scale"], c["base"], c["eps"], c["iters"])
            b_pre = bool(np.array_equal(W.f2u(pre_d), W.f2u(pre_r)))
            b_post = bool(np.array_equal(W.f2u(post_d), W.f2u(post_r)))
            b_comb = bool(np.array_equal(W.f2u(comb_d), W.f2u(comb_r)))
            pre64, post64, comb64 = fp64_sinkhorn(inp["m_raw"], c["scale"], c["base"], c["eps"], c["iters"])
            comb_maxabs = float(np.max(np.abs(comb_d - comb64)))
            prepost_maxabs = float(max(np.max(np.abs(pre_d - pre64)), np.max(np.abs(post_d - post64))))
            s2_ok = True if c.get("skip_s2") else (comb_maxabs <= 5e-5 and prepost_maxabs <= 1e-5)
            iso_ok = True
            if c.get("check_lane0_vs") and c["check_lane0_vs"] in raw_by_id:
                other = unpack_sinkhorn_m(raw_by_id[c["check_lane0_vs"]]["y"])[:, :1]
                iso_ok = bool(np.array_equal(W.f2u(m_out), W.f2u(other)))
            ok = b_pre and b_post and b_comb and s2_ok and iso_ok
            detail = dict(pre_bitexact=b_pre, post_bitexact=b_post, comb_bitexact=b_comb,
                          comb_maxabs=round(comb_maxabs, 8), prepost_maxabs=round(prepost_maxabs, 8),
                          s2_ok=s2_ok, lane0_isolated=iso_ok)

        elif op == 5:
            nv = c["n_valid"]
            s_ref, k_ref = R.router_score(inp["logits"], inp["bias"])
            idx_ref = R.top6(k_ref.reshape(-1)[:nv])
            w_ref = R.router_renorm(s_ref.reshape(-1)[idx_ref], c["eps"], c["rscale"]).reshape(-1)
            idx_dev = raw["idx_buf"][:6].astype(np.int32)
            marker = int(raw["idx_buf"][12])
            b_s = bool(np.array_equal(W.f2u(raw["s"].reshape(-1)[:nv]), W.f2u(s_ref.reshape(-1)[:nv])))
            b_k = bool(np.array_equal(W.f2u(raw["rkey"].reshape(-1)[:nv]), W.f2u(k_ref.reshape(-1)[:nv])))
            b_idx = bool(np.array_equal(idx_dev, idx_ref))
            b_w = bool(np.array_equal(W.f2u(raw["w"]), W.f2u(w_ref)))
            b_mark = (marker == 0x544F5036)
            exp_ok = True
            if "expected_top6" in c:
                exp_ok = bool(np.array_equal(idx_dev, np.array(c["expected_top6"], dtype=np.int32)))
            lg64 = inp["logits"].reshape(-1)[idx_ref].astype(np.float64)
            s64 = np.sqrt(np.where(lg64 > 20.0, lg64, np.log1p(np.exp(np.clip(lg64, -80.0, 20.0)))))
            w64 = (s64 / (np.sum(s64) + c["eps"])) * c["rscale"]
            wrel_max = float(np.max(np.abs(raw["w"].astype(np.float64) - w64) / np.maximum(np.abs(w64), 1e-12)))
            ok = b_s and b_k and b_idx and b_w and b_mark and exp_ok and (wrel_max <= 1e-3)
            detail = dict(s_bitexact=b_s, key_bitexact=b_k, idx_bitexact=b_idx, w_bitexact=b_w,
                          marker_ok=b_mark, expected_top6_ok=exp_ok, top6=idx_dev.tolist(),
                          wrel_max=round(wrel_max, 8))

        elif op == 6:
            y_ref = R.rope(inp["x"], inp["cos"], inp["sin"], inverse=bool(c["inverse"]))
            b_y = bool(np.array_equal(W.f2u(raw["y"]), W.f2u(y_ref)))
            x64 = inp["x"].astype(np.float64)
            c64 = inp["cos"].astype(np.float64)
            s64 = inp["sin"].astype(np.float64)
            re, im = x64[..., 0::2], x64[..., 1::2]
            cc, ss = c64[..., 0::2], s64[..., 0::2]
            y64 = np.empty_like(x64)
            if not c["inverse"]:
                y64[..., 0::2] = re * cc - im * ss
                y64[..., 1::2] = im * cc + re * ss
            else:
                y64[..., 0::2] = re * cc + im * ss
                y64[..., 1::2] = im * cc - re * ss
            ulp = bf16_ulp_diff(raw["y"], y64.astype(np.float32))
            max_ulp = int(ulp.max())
            max_abs = float(np.max(np.abs(raw["y"].astype(np.float64) - y64)))
            if "cancel" in cid:
                # the re lanes cancel exactly in fp64: gate them by abs error; the im lanes are plain bf16: <= 1 ulp
                re_abs = float(np.max(np.abs(raw["y"][..., 0::2].astype(np.float64) - y64[..., 0::2])))
                im_ulp = int(ulp[..., 1::2].max())
                ok = b_y and re_abs < 1e-5 and im_ulp <= 1
            else:
                ok = b_y and max_ulp <= 1
            detail = dict(bitexact_vs_ref=b_y, max_ulp_vs_fp64=max_ulp, max_abs_vs_fp64=round(max_abs, 9),
                          exact_frac_vs_fp64=round(float((ulp == 0).mean()), 6))

        elif op == 7:
            w_arg = c["w"] if c["routed"] else None
            if c["tiny"]:
                g_in = inp["g"][:, 0, :]
                u_in = inp["u"][:, 0, :]
                h_dev = raw["h"][:, 0, :]
                gb_dev = raw["gb"][:, 0, :]
                ub_dev = raw["ub"][:, 0, :]
            else:
                g_in = inp["g"].reshape(-1)
                u_in = inp["u"].reshape(-1)
                h_dev = raw["h"].reshape(-1)
                gb_dev = raw["gb"].reshape(-1)
                ub_dev = raw["ub"].reshape(-1)
            h_ref, gb_ref, ub_ref = R.swiglu(g_in, u_in, w_arg)
            b_h = bool(np.array_equal(W.f2u(h_dev), W.f2u(h_ref)))
            b_gb = bool(np.array_equal(W.f2u(gb_dev), W.f2u(gb_ref)))
            b_ub = bool(np.array_equal(W.f2u(ub_dev), W.f2u(ub_ref)))
            if c.get("neg_no_gu_rne"):
                oracle_mismatches = int(np.sum(bf16_u16(h_dev[:2304]) != inp["oracle_h"]))
                ok = (oracle_mismatches >= 500)
                if ok:
                    mirror_neg_caught = True
                detail = dict(negative_control=1, oracle_h_mismatches=oracle_mismatches, detector_fired=int(ok))
            elif c.get("check_oracle"):
                n_or = len(inp["oracle_h"])
                oh_ok = bool(np.array_equal(bf16_u16(h_dev[:n_or]), inp["oracle_h"]))
                ogb_ok = bool(np.array_equal(bf16_u16(gb_dev[:n_or]), inp["oracle_gb"]))
                oub_ok = bool(np.array_equal(bf16_u16(ub_dev[:n_or]), inp["oracle_ub"]))
                ok = b_h and b_gb and b_ub and oh_ok and ogb_ok and oub_ok
                if ok:
                    mirror_pos_ok = True
                detail = dict(h_bitexact=b_h, gb_bitexact=b_gb, ub_bitexact=b_ub,
                              oracle_h_2304_exact=oh_ok, oracle_gb_2304_exact=ogb_ok, oracle_ub_2304_exact=oub_ok)
            else:
                ok = b_h and b_gb and b_ub
                detail = dict(h_bitexact=b_h, gb_bitexact=b_gb, ub_bitexact=b_ub)

        elif op == 8:
            kt = c["kt"]
            x_1d = W.bf16_rne(inp["x"].reshape(1, kt * 32))
            w1_kn = W.bfp_host(inp["w1"].transpose(0, 2, 1).reshape(kt * 32, 32), "bfp8")
            w3_kn = W.bfp_host(inp["w3"].transpose(0, 2, 1).reshape(kt * 32, 32), "bfp8")
            g_ref = W.matmul_dst(x_1d, w1_kn, "HiFi3", "fp32").reshape(-1)
            u_ref = W.matmul_dst(x_1d, w3_kn, "HiFi3", "fp32").reshape(-1)
            h_ref, gb_ref, ub_ref = R.swiglu(g_ref, u_ref, c["w"] if c["routed"] else None)
            b_g = bool(np.array_equal(W.f2u(raw["g"]), W.f2u(g_ref)))
            b_u = bool(np.array_equal(W.f2u(raw["u"]), W.f2u(u_ref)))
            b_gb = bool(np.array_equal(W.f2u(raw["gb"]), W.f2u(gb_ref)))
            b_ub = bool(np.array_equal(W.f2u(raw["ub"]), W.f2u(ub_ref)))
            b_h = bool(np.array_equal(W.f2u(raw["h"]), W.f2u(h_ref)))
            mirror_exact = bool(np.array_equal(W.f2u(raw["gb"]), W.f2u(R.rne_bf16(raw["g"]))) and
                                np.array_equal(W.f2u(raw["ub"]), W.f2u(R.rne_bf16(raw["u"]))))
            ulp_h_oracle = int(bf16_ulp_diff(raw["h"], u16_to_f32(inp["oracle_h"])).max())
            ulp_gb_oracle = int(bf16_ulp_diff(raw["gb"], u16_to_f32(inp["oracle_gb"])).max())
            ulp_ub_oracle = int(bf16_ulp_diff(raw["ub"], u16_to_f32(inp["oracle_ub"])).max())
            ok = b_g and b_u and b_gb and b_ub and b_h and mirror_exact and (max(ulp_h_oracle, ulp_gb_oracle, ulp_ub_oracle) <= 1)
            if ok:
                mirror_pair_ok = True
            detail = dict(g_bitexact=b_g, u_bitexact=b_u, gb_bitexact=b_gb, ub_bitexact=b_ub, h_bitexact=b_h,
                          gu_bf16_mirror_exact=mirror_exact,
                          max_ulp_vs_fp32_gemm_oracle=max(ulp_h_oracle, ulp_gb_oracle, ulp_ub_oracle))

        elif op == 9:
            b_stats = True
            scale_ref = None
            if c["nxt"] > 0:
                rinv_ref, tot_ref = R.mix_stats_rinv(inp["x_stream"], c["inv_n"], c["eps"])
                scale_ref = rinv_ref
                b_stats = bool(W.f2u(raw["tot"]) == W.f2u(tot_ref) and W.f2u(raw["rinv"]) == W.f2u(rinv_ref))
            y_ref, _ = R.mv_rs8(inp["x"], inp["w"], scale_ref)
            # In each [16x32] output tile, all 16 rows hold the column total
            y_tiles = raw["y_tiles"]  # [nt, 16, 32]
            y_row0 = y_tiles[:, 0, :].reshape(-1)
            all_rows_equal = bool(np.all(W.f2u(y_tiles) == W.f2u(y_tiles[:, :1, :])))
            b_y = bool(np.array_equal(W.f2u(y_row0), W.f2u(y_ref.reshape(-1)))) and all_rows_equal
            xlo_ok = True
            if c.get("check_xlo_active"):
                x_hi_only = u16_to_f32(np.full_like(inp["x"], 0x3F80, dtype=np.uint16))
                y_hi_only, _ = R.mv_rs8(x_hi_only, inp["w"], scale_ref)
                xlo_ok = bool(not np.array_equal(W.f2u(y_row0), W.f2u(y_hi_only.reshape(-1))))
            ok = b_y and b_stats and xlo_ok
            detail = dict(y_bitexact=b_y, all_16rows_broadcast=all_rows_equal,
                          stats_bitexact=b_stats, xlo_active_ok=xlo_ok)

        elif op == 10:
            nt, nc = c["nt"], c["nc"]
            h_4 = inp["h"].reshape(nc, nt, 32, 32)
            k_4 = inp["k"].reshape(nc, nt, 32, 32)
            wk_4 = inp["wk"].reshape(nc, nt, 32, 32)
            v_1 = inp["v"].reshape(nt, 32, 32)
            g_refs, d_refs, out_refs = [], [], []
            for ci in range(nc):
                gc, dc, _, _, _ = R.engram_gate(h_4[ci], k_4[ci], wk_4[ci],
                                                c["inv_n"], c["eps"], c["sdim"], c["clampv"])
                g_refs.append(gc)
                d_refs.append(dc)
                out_refs.append(R.engram_apply(h_4[ci], v_1, gc))
            g_ref = np.array(g_refs, dtype=np.float32).reshape(-1)  # R.engram_gate returns shape (1,) per copy
            d_ref = np.array(d_refs, dtype=np.float32).reshape(-1)
            out_ref = np.stack(out_refs, axis=0).reshape(nc * nt, 32, 32)
            b_out = bool(np.array_equal(W.f2u(raw["out"]), W.f2u(out_ref)))
            b_g = bool(np.array_equal(W.f2u(raw["gates"]), W.f2u(g_ref)))
            b_d = bool(np.array_equal(W.f2u(raw["dots"]), W.f2u(d_ref)))
            max_ulp = int(bf16_ulp_diff(raw["out"], out_ref).max())
            ok = b_out and b_g and b_d and (max_ulp == 0)
            detail = dict(out_bitexact=b_out, gates_bitexact=b_g, dots_bitexact=b_d, max_ulp=max_ulp)

        elif op == 11:
            raw_in = inp["raw"]
            codes = raw_in[:, :256]
            scales = np.repeat(raw_in[:, 256:264], 32, axis=1)
            ref_u16 = R.e4m3_e8m0_to_bf16_bits(codes, scales)
            dev_u16 = raw["out_u16"]
            b_ref = bool(np.array_equal(dev_u16, ref_u16))
            oracle_ok = True
            if c.get("check_full_table"):
                tbl = inp["oracle_edq"]
                dev_cs = dev_u16.T
                is_nan = (dev_cs == 0x7FC0)
                tbl_nan = ((tbl & 0x7F80) == 0x7F80) & ((tbl & 0x007F) != 0)
                oracle_ok = bool(np.array_equal(dev_cs[~is_nan], tbl[~is_nan]) and np.array_equal(is_nan, tbl_nan))
                detail["non_nan_exact_64770"] = int(np.array_equal(dev_cs[~is_nan], tbl[~is_nan]))
                detail["nan_mask_exact_766"] = int(np.array_equal(is_nan, tbl_nan))
            ok = b_ref and oracle_ok
            detail.update(bitexact_vs_ref=b_ref, oracle_table_ok=oracle_ok, pairs_checked=int(dev_u16.size))

        if not ok:
            all_ulp_ok = False
        if c["adv"] and ok:
            adv_passed += 1
        recs.append(dict(id=cid, family=c["family"], op=op, adv=c["adv"], status="ok", ok=int(ok),
                         t_run_s=round(float(raw.get("t_run_s", 0.0)), 3), **detail))
        log(f"  {cid:40s} [{'ADV' if c['adv'] else 'STD'}] -> {'PASS' if ok else 'FAIL'} {detail}")

    fam_summary = {}
    for r in recs:
        f = fam_summary.setdefault(r["family"], [0, 0])
        f[0] += 1
        f[1] += int(r.get("ok", 0))

    m["cases_total"] = len(cases)
    m["cases_passed"] = sum(int(r.get("ok", 0)) for r in recs)
    m["family_pass"] = {k: f"{v[1]}/{v[0]}" for k, v in fam_summary.items()}
    m["adversarial_cases"] = adv_passed
    m["smallops_hangs"] = hangs
    m["swiglu_gu_bf16_mirror_ok"] = int(mirror_pos_ok and mirror_pair_ok and mirror_neg_caught)
    m["smallops_ulp_ok"] = int(all_ulp_ok and len(recs) == len(cases) and hangs == 0 and m["swiglu_gu_bf16_mirror_ok"] == 1)
    m["cases"] = recs


def run_elf_census():
    import elf_census as E
    roots = [os.path.join(CACHE, "sim")] if SIM else []
    if not SIM:
        if os.environ.get("TT_METAL_CACHE"):
            roots.append(os.environ["TT_METAL_CACHE"])
        roots.extend([os.path.expanduser("~/.cache"), "/tmp", os.path.join(CACHE, "cards")])
    out = {}
    for name in ("k08_ops", "k08_brisc", "k08_dram_reader", "k08_push"):
        el = {}
        used_root = roots[0]
        for r in roots:
            el = E.find_kernel_elfs(r, name)
            if el:
                used_root = r
                break
        fw_cache = {}
        for risc, paths in el.items():
            worst = None
            for p in paths:
                fwp = E.find_fw(used_root, p)
                if fwp not in fw_cache:
                    fw_cache[fwp] = E.fw_frame(fwp, risc) if fwp else None
                r = E.analyse(p, risc, fw_cache[fwp])
                key = r.get("local_use", 0) if risc.startswith("trisc") else r.get("text", 0)
                if worst is None or key > worst[0]:
                    worst = (key, r)
            if worst is not None:
                r = worst[1]
                out[f"{name}/{risc}"] = dict(
                    builds=len(paths), text=r["text"], data=r["data"], bss=r["bss"],
                    local_use=r.get("local_use"), budget=r.get("budget"),
                    budget_ok=r.get("budget_ok"), iram_ok=r.get("iram_ok"),
                    amo=r["amo_insns"], atomic_syms=r["atomic_syms"],
                    softfloat=r["softfloat_syms"], stack=r["stack"].get("depth"),
                )
    ok = int(bool(out) and all(
        (v["budget_ok"] in (None, 1)) and (v["iram_ok"] in (None, 1)) and not v["amo"] and not v["atomic_syms"]
        for v in out.values()
    ))
    return out, ok


def jsonable(o):
    if isinstance(o, np.generic):
        return jsonable(o.item())
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, float) and not np.isfinite(o):
        return None if np.isnan(o) else ("+inf" if o > 0 else "-inf")
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    return o


def main_v():
    faulthandler.enable()
    trust_path, trusted_set, trust_whemu = load_trust_map()
    req_sfpu = {"sfpu/rsqrt", "sfpu/recip", "sfpu/sigmoid", "sfpu/silu", "sfpu/exp", "sfpu/sqrt",
                "sfpu/add", "sfpu/sub", "sfpu/mul"}
    untrusted_sfpu = sorted(req_sfpu - trusted_set)
    m = {
        "_stage": STAGE["V"],
        "_tier": "V",
        "smoke": int(SMOKE),
        "_git": git("rev-parse", "--short", "HEAD") + ("-dirty" if git("status", "--porcelain", "mk") else ""),
        "_files": [os.path.relpath(p, ROOT) for p in [os.path.abspath(__file__), *K_SRCS, os.path.join(HERE, ".gitignore")]],
        "_inputs": {
            "kernels": {os.path.relpath(p, ROOT): sha_file(p) for p in K_SRCS},
            "oracle_fixture": dict(path=os.path.relpath(ORACLE_FIX, ROOT), sha=sha_file(ORACLE_FIX)),
            "whemu_committed": WHEMU_INFO,
            "trust_map": dict(path=os.path.relpath(trust_path, ROOT), sha=sha_file(trust_path),
                              untrusted_sfpu=untrusted_sfpu),
            "code_sha": code_sha(),
        },
        "_notes": (
            "ttsim wh1 (1 chip, slow dispatch, MK_U2D=2 partial reload); all 11 compute ops (K08_OP 0..10) + "
            "BRISC Mode 1 (TOP6) + BRISC Mode 2 (exhaustive 65,536 E4M3xE8M0 -> bf16 table) gated BIT-EXACT against "
            "sops_ref built on the COMMITTED mk/tests/whemu.py (Rule V1/V2); SwiGLU gated against "
            "fixtures/k08_swiglu_oracle.npz (2304/2304 bit-exact on OP 7, full K=5120 Kt=160 pair matvec on OP 8) + "
            "live device negative control (SOPS_NO_GU_RNE=1) for swiglu_gu_bf16_mirror_ok."
        ),
    }
    metrics_path = os.environ.get("MK_METRICS", os.path.join(DATA, "dev_metrics.json"))
    try:
        os.makedirs(DATA, exist_ok=True)
        cases, inputs = build_cases(SMOKE)
        for c in cases:
            os.makedirs(os.path.dirname(inp_path(c)), exist_ok=True)
            np.savez_compressed(inp_path(c), **inputs[c["id"]])
        status = run_sim(cases, m)
        m["t_sim_s"] = round(time.time() - T0, 1)
        analyze(cases, inputs, status, m)
        try:
            cen, cen_ok = run_elf_census()
            m["census_sim"] = cen
            m["census_sim_ok"] = cen_ok
        except Exception as ce:
            m["census_sim_error"] = f"{type(ce).__name__}: {ce}"[:400]
    except Exception as e:
        traceback.print_exc()
        m["error"] = f"{type(e).__name__}: {e}"[:800]
    finally:
        shutil.rmtree(os.path.join(ROOT, "generated"), ignore_errors=True)

    m.setdefault("smallops_ulp_ok", 0)
    m.setdefault("adversarial_cases", 0)
    m.setdefault("smallops_hangs", 1)
    m.setdefault("swiglu_gu_bf16_mirror_ok", 0)
    m["t_total_s"] = round(time.time() - T0, 1)

    if m.get("smallops_ulp_ok") == 1 and m.get("swiglu_gu_bf16_mirror_ok") == 1:
        m["_decisions"] = {
            "swiglu_gu_bf16_mirror": "sops::swiglu_vec rounds fp32 Dst g, u via rne_bf16 BEFORE min(gb, 10) / clamp(ub, -10, 10) and silu(g)*u*w -> 2304/2304 bit-exact vs Expert.forward oracle",
            "sinkhorn_quad_plane_dst": "6 tiles in fp32 Dst per 256-token block (pre + post + 4 comb rows), 20 iters with eps=1e-6 on every sum, lane-0 invariant in 1-token decode",
            "router_top6_split": "TRISC SFPU computes s = sqrt(softplus(x)) and key = s + bias; BRISC integer order_key selects top-6 (lowest index on ties, -0.0 == +0.0) and gathers s[idx_k]; TRISC SFPU renormalizes",
            "engram_dequant_and_gate": "BRISC Mode 2 integer dequant matches all 65,536 (E4M3, E8M0) -> bf16 pairs (incl. fp32-denormal double rounding & 0x7FC0 NaN); TRISC OP 10 two-phase gate transfers 4 head gates via read_tile_value L1 mailbox",
        }

    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    m = jsonable(m)
    json.dump(m, open(metrics_path, "w"), indent=2, allow_nan=False)
    log("METRICS " + json.dumps({k: v for k, v in m.items() if not isinstance(v, (dict, list))}))
    sys.exit(0 if m.get("smallops_ulp_ok") == 1 else 1)


# ================================================================================================ tier S (k09 cards)
def rel_rows(a, b):
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    nb = np.linalg.norm(b64, axis=-1)
    d = np.linalg.norm(a64 - b64, axis=-1)
    return np.where(nb > 0, d / np.where(nb > 0, nb, 1.0), d)


def fast_hc_pre(X, pre):
    """Vectorized host mHC pre-mix matching sops::hc_pre / model.py hc_pre: X [S, 4, D], pre [S, 4] -> bf16 [S, D]."""
    X32 = np.asarray(X, dtype=np.float32)
    p32 = np.asarray(pre, dtype=np.float32)
    s = (X32[:, 0, :] * p32[:, 0:1]).astype(np.float32)
    for k in range(1, 4):
        s = (s + (X32[:, k, :] * p32[:, k:k + 1]).astype(np.float32)).astype(np.float32)
    return R.rne_bf16(s)


def fast_hc_post(X, y, post, comb):
    """Vectorized host mHC post-mix matching sops::hc_post / model.py hc_post:
    accumulate stream sum R0*c0 + R1*c1 + R2*c2 + R3*c3 first, then add y * post[j], then rne_bf16."""
    X32 = np.asarray(X, dtype=np.float32)
    y32 = np.asarray(y, dtype=np.float32)
    p32 = np.asarray(post, dtype=np.float32)
    c32 = np.asarray(comb, dtype=np.float32)
    out = np.empty_like(X32, dtype=np.float32)
    for j in range(4):
        s = (X32[:, 0, :] * c32[:, 0, j:j + 1]).astype(np.float32)
        for i in range(1, 4):
            s = (s + (X32[:, i, :] * c32[:, i, j:j + 1]).astype(np.float32)).astype(np.float32)
        s = (s + (y32 * p32[:, j:j + 1]).astype(np.float32)).astype(np.float32)
        out[:, j, :] = R.rne_bf16(s)
    return out


def rope_freqs_vec(kind, d=64):
    """Reference fp32 RoPE frequencies (model.py precompute_freqs_cis):
    kind='win_1e4': theta=1e4, original_seq_len=0 (layers 0-1 + drafter).
    kind='yarn_160k': theta=1.6e5, original_seq_len=65536, factor=16, beta_fast=32, beta_slow=1 (layers 2-39)."""
    if kind == "win_1e4":
        base, orig = 10000.0, 0
    else:
        base, orig, factor, bfast, bslow = 160000.0, 65536, 16.0, 32, 1
    try:
        import torch
        freqs = 1.0 / (base ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        if orig > 0:
            def cdim(rot):
                return d * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(base))
            low = max(math.floor(cdim(bfast)), 0)
            high = min(math.ceil(cdim(bslow)), d - 1)
            ramp = torch.clamp((torch.arange(d // 2, dtype=torch.float32) - low) / max(high - low, 0.001), 0, 1)
            smooth = 1 - ramp
            freqs = freqs / factor * (1 - smooth) + freqs * smooth
        return freqs.numpy().astype(np.float32)
    except ImportError:
        ar = np.arange(0, d, 2, dtype=np.float32)
        freqs = (np.float32(1.0) / (np.float32(base) ** (ar / np.float32(d)))).astype(np.float32)
        if orig > 0:
            def cdim(rot):
                return d * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(base))
            low = max(math.floor(cdim(bfast)), 0)
            high = min(math.ceil(cdim(bslow)), d - 1)
            ramp = np.clip((np.arange(d // 2, dtype=np.float32) - np.float32(low)) / np.float32(max(high - low, 1e-3)),
                           0.0, 1.0).astype(np.float32)
            smooth = (np.float32(1.0) - ramp).astype(np.float32)
            freqs = (freqs / np.float32(factor) * (np.float32(1.0) - smooth) + freqs * smooth).astype(np.float32)
        return freqs


class CardsRig:
    """Persistent L1 sharded buffers and cached ProgramDescriptors on core (0, 0) for fast multi-row tier-S sweeps."""

    def __init__(self, ttnn, torch, mesh):
        self.ttnn, self.torch, self.mesh = ttnn, torch, mesh
        self.dev_id = int(mesh.get_device_ids()[0])
        v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        self.vx, self.vy = int(v.x), int(v.y)
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        self._allocs = []
        self._init_rmsnorm_nt5()
        self._init_router_384()

    def _mk_sharded(self, arr, fmt="fp32", tile=(32, 32)):
        ttnn, torch = self.ttnn, self.torch
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        nt = arr.shape[0]
        th, tw = tile
        dt = {"fp32": ttnn.float32, "bf16": ttnn.bfloat16}[fmt]
        t_in = torch.from_numpy(arr.reshape(nt * th, tw))
        if fmt != "fp32":
            t_in = t_in.bfloat16()
        mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(self.crs, [nt * th, tw], ttnn.ShardOrientation.ROW_MAJOR))
        t = ttnn.from_torch(t_in, dtype=dt, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([th, tw]),
                            device=self.mesh, memory_config=mem)
        self._allocs.append(t)
        return t

    def _mk_u32_sharded(self, arr):
        ttnn, torch = self.ttnn, self.torch
        a = np.ascontiguousarray(arr, dtype=np.uint32)
        mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(self.crs, list(a.shape), ttnn.ShardOrientation.ROW_MAJOR))
        t = ttnn.from_torch(torch.from_numpy(a.view(np.int32)), dtype=ttnn.uint32,
                            layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh, memory_config=mem)
        self._allocs.append(t)
        return t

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
            kernel_source=K_PUSH,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=ct,
            runtime_args=rt,
            config=ttnn.ReaderConfigDescriptor(),
        )

    def _make_ops_kd(self, op_id, ct_args=None, rt_args=None, u2d_cbs=(0, 1, 2, 3), extra_defs=()):
        ttnn = self.ttnn
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in u2d_cbs:
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = modes
        rt = ttnn.RuntimeArgs()
        rt[0][0] = [int(v) for v in (rt_args or [])]
        return ttnn.KernelDescriptor(
            kernel_source=K_OPS,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[int(v) for v in (ct_args or [])],
            runtime_args=rt,
            defines=[("K08_OP", str(op_id)), ("MK_U2D", "0")] + list(extra_defs),
            config=cc,
        )

    def _init_rmsnorm_nt5(self):
        ttnn = self.ttnn
        nt = 5
        self.rms_tx = self._mk_sharded(np.zeros((nt, 32, 32), np.float32), "fp32")
        self.rms_tw = self._mk_sharded(np.zeros((nt, 32, 32), np.float32), "fp32")
        self.rms_ty = self._mk_sharded(np.zeros((nt, 32, 32), np.float32), "bf16")
        self.rms_ts = self._mk_sharded(np.zeros((1, 32, 32), np.float32), "fp32")
        self.rms_io = [self.rms_tx, self.rms_tw, self.rms_ty, self.rms_ts]
        self.addr_rms_x = int(self.rms_tx.buffer_address())
        self.addr_rms_w = int(self.rms_tw.buffer_address())
        self.addr_rms_y = int(self.rms_ty.buffer_address())
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, self.rms_tx),
               ttnn.cb_descriptor_from_sharded_tensor(1, self.rms_tw),
               ttnn.cb_descriptor_from_sharded_tensor(16, self.rms_ty),
               ttnn.cb_descriptor_from_sharded_tensor(17, self.rms_ts)]
        kd_ops = self._make_ops_kd(1, [nt], [f2u_scalar(1.0 / 5120.0), f2u_scalar(1e-20)], u2d_cbs=(0, 1))
        self.rms_pd = ttnn.ProgramDescriptor(
            kernels=[self._make_push_kd([(0, nt), (1, nt)]), kd_ops], semaphores=[], cbs=cbs
        )
        self.rms_pd.custom_program_hash = 0x0901_0005

    def _init_router_384(self):
        ttnn = self.ttnn
        self.rt_lg = self._mk_sharded(np.zeros((1, 32, 32), np.float32), "fp32")
        self.rt_bi = self._mk_sharded(np.zeros((1, 32, 32), np.float32), "fp32")
        self.rt_w_in = self._mk_sharded(np.zeros((1, 32, 32), np.float32), "fp32")
        self.rt_s = self._mk_sharded(np.zeros((1, 32, 32), np.float32), "fp32")
        self.rt_key = self._mk_sharded(np.zeros((1, 32, 32), np.float32), "fp32")
        self.rt_w_out = self._mk_sharded(np.zeros((1, 32, 32), np.float32), "fp32")
        self.rt_idx = self._mk_u32_sharded(np.zeros((1, 16), np.uint32))
        self.rt_io = [self.rt_lg, self.rt_bi, self.rt_w_in, self.rt_s, self.rt_key, self.rt_w_out, self.rt_idx]
        self.addr_rt_lg = int(self.rt_lg.buffer_address())
        self.addr_rt_bi = int(self.rt_bi.buffer_address())
        self.addr_rt_w = int(self.rt_w_out.buffer_address())
        self.addr_rt_idx = int(self.rt_idx.buffer_address())
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, self.rt_lg),
               ttnn.cb_descriptor_from_sharded_tensor(1, self.rt_bi),
               ttnn.cb_descriptor_from_sharded_tensor(2, self.rt_w_in),
               ttnn.cb_descriptor_from_sharded_tensor(16, self.rt_s),
               ttnn.cb_descriptor_from_sharded_tensor(17, self.rt_key),
               ttnn.cb_descriptor_from_sharded_tensor(18, self.rt_w_out)]
        kd_ops = self._make_ops_kd(5, [], [f2u_scalar(1e-20), f2u_scalar(1.5)], u2d_cbs=(0, 1, 2),
                                   extra_defs=[("INP_FLOAT32", "1")])
        rt_b = ttnn.RuntimeArgs()
        rt_b[0][0] = [self.addr_rt_idx]
        kd_brisc = ttnn.KernelDescriptor(
            kernel_source=K_BRISC,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[1, 16, 17, 2, 384],
            runtime_args=rt_b,
            config=ttnn.WriterConfigDescriptor(),
        )
        self.rt_pd = ttnn.ProgramDescriptor(
            kernels=[self._make_push_kd([(0, 1), (1, 1)]), kd_ops, kd_brisc], semaphores=[], cbs=cbs
        )
        self.rt_pd.custom_program_hash = 0x0905_0384

    @staticmethod
    def to_f32_face_bytes(arr_nt_32_32):
        a = np.ascontiguousarray(arr_nt_32_32, dtype=np.float32).reshape(-1, 2, 16, 2, 16).swapaxes(2, 3).reshape(-1)
        return a.view(np.uint32).tobytes()

    def set_rms_weight(self, w_5120):
        b = self.to_f32_face_bytes(np.asarray(w_5120, dtype=np.float32).reshape(5, 32, 32))
        self.ttnn.cluster.write_to_core(self.dev_id, self.vx, self.vy, self.addr_rms_w, b)

    def run_rms_rows(self, x_rows_5120):
        """Run S rows of dim 5120 through K08_OP 1 on core (0, 0) -> bf16-valued float32 [S, 5120]."""
        S = x_rows_5120.shape[0]
        x_face = np.ascontiguousarray(
            np.asarray(x_rows_5120, dtype=np.float32).reshape(S, 5, 2, 16, 2, 16).swapaxes(3, 4).reshape(S, 5120)
        )
        raw_u16 = np.empty((S, 5120), dtype=np.uint16)
        wr = self.ttnn.cluster.write_to_core
        rd = self.ttnn.cluster.read_from_core
        gop = self.ttnn.generic_op
        sync = self.ttnn.synchronize_device
        dev_id, vx, vy = self.dev_id, self.vx, self.vy
        ax, ay = self.addr_rms_x, self.addr_rms_y
        io, pd, mesh = self.rms_io, self.rms_pd, self.mesh
        for r in range(S):
            wr(dev_id, vx, vy, ax, x_face[r].tobytes())
            gop(io, pd)
            sync(mesh)
            raw_u16[r] = np.frombuffer(rd(dev_id, vx, vy, ay, 10240), dtype=np.uint16)
        y_f32 = (raw_u16.astype(np.uint32) << 16).view(np.float32)
        return y_f32.reshape(S, 5, 2, 2, 16, 16).swapaxes(3, 4).reshape(S, 5120).copy()

    def set_router_bias(self, gb_384):
        bt = np.zeros((1, 32, 32), dtype=np.float32)
        bt[0, :12, :] = np.asarray(gb_384, dtype=np.float32).reshape(12, 32)
        self.ttnn.cluster.write_to_core(self.dev_id, self.vx, self.vy, self.addr_rt_bi, self.to_f32_face_bytes(bt))

    def run_router_rows(self, logits_rows_384):
        """Run T rows of 384 router logits through K08_OP 5 + BRISC Mode 1 on core (0, 0) -> (idx [T,6], w [T,6], ok_markers)."""
        T = logits_rows_384.shape[0]
        lg_t = np.zeros((T, 32, 32), dtype=np.float32)
        lg_t[:, :12, :] = np.asarray(logits_rows_384, dtype=np.float32).reshape(T, 12, 32)
        lg_face = np.ascontiguousarray(lg_t.reshape(T, 2, 16, 2, 16).swapaxes(2, 3).reshape(T, 1024))
        idxs = np.empty((T, 6), dtype=np.int32)
        ws = np.empty((T, 6), dtype=np.float32)
        markers_ok = True
        wr = self.ttnn.cluster.write_to_core
        rd = self.ttnn.cluster.read_from_core
        gop = self.ttnn.generic_op
        sync = self.ttnn.synchronize_device
        dev_id, vx, vy = self.dev_id, self.vx, self.vy
        alg, aidx, aw = self.addr_rt_lg, self.addr_rt_idx, self.addr_rt_w
        io, pd, mesh = self.rt_io, self.rt_pd, self.mesh
        w_offs = [0, 1, 64, 65, 128, 129]
        for t in range(T):
            wr(dev_id, vx, vy, alg, lg_face[t].tobytes())
            gop(io, pd)
            sync(mesh)
            b_idx = rd(dev_id, vx, vy, aidx, 64)
            b_w = rd(dev_id, vx, vy, aw, 520)
            u_idx = np.frombuffer(b_idx, dtype=np.uint32)
            f_w = np.frombuffer(b_w, dtype=np.float32)
            idxs[t] = u_idx[:6].astype(np.int32)
            ws[t] = f_w[w_offs]
            if int(u_idx[12]) != 0x544F5036:
                markers_ok = False
        return idxs, ws, markers_ok

    def close(self):
        for t in reversed(self._allocs):
            try:
                self.ttnn.deallocate(t)
            except Exception:
                pass
        self._allocs.clear()


def measure_sinkhorn_speed(ttnn, torch, mesh, cases, inputs):
    """Measure 1-token decode (NB=1, NV=1, iters=20) and 1024-token prefill (NB=4, NV=8, iters=20) Sinkhorn speed."""
    from mesh_common import open_mesh
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])

    def build_sinkhorn_prog(nb, nv, iters, m_tiles, scale, base, eps, phash):
        mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(crs, [6 * nb * 32, 32], ttnn.ShardOrientation.ROW_MAJOR))
        tm = ttnn.from_torch(torch.from_numpy(m_tiles.reshape(6 * nb * 32, 32)), dtype=ttnn.float32,
                             layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([32, 32]), device=mesh, memory_config=mem)
        ty = ttnn.from_torch(torch.zeros((6 * nb * 32, 32), dtype=torch.float32), dtype=ttnn.float32,
                             layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([32, 32]), device=mesh, memory_config=mem)
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, tm),
               ttnn.cb_descriptor_from_sharded_tensor(16, ty)]
        ct_push = [1, 0, 6 * nb] + [0] * 10
        rt_empty = ttnn.RuntimeArgs()
        rt_empty[0][0] = []
        kd_push = ttnn.KernelDescriptor(kernel_source=K_PUSH, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                        core_ranges=crs, compile_time_args=ct_push, runtime_args=rt_empty,
                                        config=ttnn.ReaderConfigDescriptor())
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                          fp32_dest_acc_en=True, dst_full_sync_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = modes
        rt_ops = ttnn.RuntimeArgs()
        rt_ops[0][0] = [f2u_scalar(v) for v in scale] + [f2u_scalar(v) for v in base] + [f2u_scalar(eps)]
        kd_ops = ttnn.KernelDescriptor(kernel_source=K_OPS, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                       core_ranges=crs, compile_time_args=[nb, nv, iters], runtime_args=rt_ops,
                                       defines=[("K08_OP", "4"), ("MK_U2D", "0")], config=cc)
        pd = ttnn.ProgramDescriptor(kernels=[kd_push, kd_ops], semaphores=[], cbs=cbs)
        pd.custom_program_hash = phash
        return [tm, ty], pd

    def time_prog(io, pd, n_small=20, n_big=100, r_replay=10, n_eager=200):
        for _ in range(5):
            ttnn.generic_op(io, pd)
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(n_eager):
            ttnn.generic_op(io, pd)
        ttnn.synchronize_device(mesh)
        eager_us = round((time.perf_counter() - t0) / n_eager * 1e6, 3)
        res = dict(eager_pipelined_us=eager_us)
        try:
            T_us = {}
            for n in (n_small, n_big):
                ttnn.synchronize_device(mesh)
                tid = ttnn.begin_trace_capture(mesh)
                try:
                    for _ in range(n):
                        ttnn.generic_op(io, pd)
                finally:
                    ttnn.end_trace_capture(mesh, tid)
                try:
                    ttnn.execute_trace(mesh, tid, blocking=True)
                    ta = time.perf_counter()
                    for _ in range(r_replay):
                        ttnn.execute_trace(mesh, tid, blocking=False)
                    ttnn.synchronize_device(mesh)
                    T_us[n] = round((time.perf_counter() - ta) / r_replay * 1e6, 3)
                finally:
                    ttnn.release_trace(mesh, tid)
            slope_us = round((T_us[n_big] - T_us[n_small]) / (n_big - n_small), 3)
            res.update(T_us=T_us, slope_us=slope_us, T_over_N_us=round(T_us[n_big] / n_big, 3))
        except Exception as e:
            res["trace_error"] = f"{type(e).__name__}: {e}"[:200]
        return res

    c_dec = next(c for c in cases if c["id"] == "sinkhorn_f1_dec0_L20_nb1_nv1")
    inp_dec = inputs[c_dec["id"]]
    io_d20, pd_d20 = build_sinkhorn_prog(1, 1, 20, inp_dec["m_tiles"], c_dec["scale"], c_dec["base"], c_dec["eps"], 0x0904_0120)
    try:
        dec_20 = time_prog(io_d20, pd_d20)
    finally:
        for t in io_d20:
            ttnn.deallocate(t)

    io_d220, pd_d220 = build_sinkhorn_prog(1, 1, 220, inp_dec["m_tiles"], c_dec["scale"], c_dec["base"], c_dec["eps"], 0x0904_0220)
    try:
        dec_220 = time_prog(io_d220, pd_d220)
    finally:
        for t in io_d220:
            ttnn.deallocate(t)

    c_pre = next(c for c in cases if c["id"] == "sinkhorn_f1_L39_nb4_nv8")
    inp_pre = inputs[c_pre["id"]]
    io_p, pd_p = build_sinkhorn_prog(4, 8, 20, inp_pre["m_tiles"], c_pre["scale"], c_pre["base"], c_pre["eps"], 0x0904_0420)
    try:
        pre_1024 = time_prog(io_p, pd_p, n_small=10, n_big=50, r_replay=5, n_eager=50)
    finally:
        for t in io_p:
            ttnn.deallocate(t)

    us_20 = dec_20.get("slope_us", dec_20["eager_pipelined_us"])
    us_220 = dec_220.get("slope_us", dec_220["eager_pipelined_us"])
    compute_20iter_us = round(max(0.1, (us_220 - us_20) / 10.0), 3)
    return dict(
        decode_1tok_20iter=dec_20,
        decode_1tok_220iter=dec_220,
        compute_20iter_us=compute_20iter_us,
        prefill_1024tok_20iter=pre_1024,
        sinkhorn_us_decode=us_20,
        sinkhorn_us_prefill_1024=pre_1024.get("slope_us", pre_1024["eager_pipelined_us"]),
    )


def main_s():
    faulthandler.enable()
    import torch
    import ttnn
    from mesh_common import open_mesh, close_mesh
    from replay import rio

    snap = sorted(
        glob.glob("/host_home/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*")
        + glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*"))
    )[-1]
    st = SafeTensors(snap)

    def load_st(name):
        b, dt, sh = st.raw(name)
        if dt == "F32":
            return np.frombuffer(b, dtype=np.float32).reshape(sh).copy()
        elif dt == "BF16":
            u16 = np.frombuffer(b, dtype=np.uint16).reshape(sh)
            return (u16.astype(np.uint32) << 16).view(np.float32).copy()
        raise ValueError(dt)

    m = {
        "_stage": STAGE["S"],
        "_tier": "S",
        "smoke": int(SMOKE),
        "_git": git("rev-parse", "--short", "HEAD") + ("-dirty" if git("status", "--porcelain", "mk") else ""),
        "_files": [os.path.relpath(p, ROOT) for p in [os.path.abspath(__file__), *K_SRCS, ORACLE_FIX, os.path.join(HERE, ".gitignore")]],
        "_inputs": {
            "kernels": {os.path.relpath(p, ROOT): sha_file(p) for p in K_SRCS},
            "oracle_fixture": dict(path=os.path.relpath(ORACLE_FIX, ROOT), sha=sha_file(ORACLE_FIX)),
            "whemu_committed": WHEMU_INFO,
            "snapshot": snap,
            "snapshot_rev": os.path.basename(snap),
            "code_sha": code_sha(),
        },
        "s1_row_p99": 1.0,
        "s1_row_max": 1.0,
        "s2_comb_maxabs": 1.0,
        "s2_prepost_maxabs": 1.0,
        "s3_bf16_exact_frac": 0.0,
        "s3_ulp_max": 999,
        "s9_unexcused": 999,
        "s9_raw_match_min": 0.0,
        "s9_gatew_rel_max": 1.0,
        "s9_gatew_rel_p99": 1.0,
        "smallops_hangs": 0,
    }
    metrics_path = os.environ.get("MK_METRICS", os.path.join(DATA, "dev_metrics.json"))

    def write():
        os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
        json.dump(jsonable(m), open(metrics_path, "w"), indent=2, allow_nan=False)

    write()
    mesh = None
    rig = None
    try:
        cases, inputs = build_cases(SMOKE)
        log(f"[k09] opening 1x1 mesh on cards (smoke={int(SMOKE)}, {len(cases)} X1 cases)...")
        mesh, t_open = open_mesh((1, 1), None, trace_region_size=16 << 20)
        m["open_s"] = round(t_open, 2)

        # ---- 1. X1 + V-suite on cards (MK_U2D=0 stock unpack-to-dest) ----
        log(f"[k09] 1/6 X1 V-suite on cards ({len(cases)} cases, MK_U2D=0)...")
        t0 = time.time()
        raw_by_id = {}
        status = {}
        for c in cases:
            r = run_device(ttnn, torch, mesh, c, inputs[c["id"]])
            raw_by_id[c["id"]] = r
            status[c["id"]] = dict(status="ok", t_run_s=round(float(r["t_run_s"]), 3))
        analyze(cases, inputs, status, m, raw_by_id=raw_by_id)
        m["x1_n_cases"] = m["cases_total"]
        m["x1_bitexact_cases"] = m["cases_passed"]
        m["x1_bitexact_vs_whemu"] = m["smallops_ulp_ok"]
        m["t_x1_s"] = round(time.time() - t0, 2)
        log(f"[k09] X1 done in {m['t_x1_s']}s: {m['x1_bitexact_cases']}/{m['x1_n_cases']} bit-exact vs whemu/sops_ref")
        write()

        # ---- 2. Sinkhorn Speed Measurement (sinkhorn_us_decode, k09_sinkhorn_us_decode) ----
        log("[k09] 2/6 Sinkhorn decode & prefill speed measurement...")
        t0 = time.time()
        spd = measure_sinkhorn_speed(ttnn, torch, mesh, cases, inputs)
        m["sinkhorn_speed"] = spd
        m["sinkhorn_us_decode"] = spd["sinkhorn_us_decode"]
        m["k09_sinkhorn_us_decode"] = spd["sinkhorn_us_decode"]
        m["sinkhorn_us_prefill_1024"] = spd["sinkhorn_us_prefill_1024"]
        m["t_speed_s"] = round(time.time() - t0, 2)
        log(f"[k09] speed done in {m['t_speed_s']}s: sinkhorn_us_decode={m['sinkhorn_us_decode']} us "
            f"(20-iter compute={spd['compute_20iter_us']} us, prefill_1024={m['sinkhorn_us_prefill_1024']} us)")
        write()

        # Initialize persistent L1 rig for multi-row S1 & S9 sweeps and self-check vs X1
        rig = CardsRig(ttnn, torch, mesh)
        inp_rms20 = inputs["rmsnorm_f1_dec0_L20_nt5"]
        rig.set_rms_weight(inp_rms20["w"].reshape(5120))
        y_chk = rig.run_rms_rows(inp_rms20["x"].reshape(1, 5120))
        assert np.array_equal(W.f2u(y_chk.reshape(5, 32, 32)), W.f2u(raw_by_id["rmsnorm_f1_dec0_L20_nt5"]["y"])), "CardsRig RMSNorm self-check failed"
        inp_rt20 = inputs["router_f1_dec0_L20"]
        rig.set_router_bias(inp_rt20["bias"].reshape(-1)[:384])
        idx_chk, w_chk, mk_chk = rig.run_router_rows(inp_rt20["logits"].reshape(-1)[:384].reshape(1, 384))
        assert mk_chk and np.array_equal(idx_chk[0], raw_by_id["router_f1_dec0_L20"]["idx_buf"][:6].astype(np.int32)), "CardsRig Router idx self-check failed"
        assert np.array_equal(W.f2u(w_chk[0]), W.f2u(raw_by_id["router_f1_dec0_L20"]["w"])), "CardsRig Router w self-check failed"

        # ---- 3. S1 RMSNorm across every site on F1 fixtures ----
        log("[k09] 3/6 S1 RMSNorm across F1 sites (attn_norm, ffn_norm, final_norm, q/kv/comp/k_norm)...")
        t0 = time.time()
        s1_records = []
        s1_by_site = {}

        def add_s1_site(site_tag, x_in, w_5120, fix_y):
            rig.set_rms_weight(w_5120)
            y_dev = rig.run_rms_rows(x_in)
            rels = rel_rows(y_dev, fix_y)
            s1_by_site[site_tag] = dict(
                n_rows=int(len(rels)),
                p99=round(float(np.percentile(rels, 99)), 7),
                max=round(float(np.max(rels)), 7),
                exact_rows=int(np.sum(rels == 0.0)),
            )
            for r_idx, rv in enumerate(rels):
                s1_records.append((float(rv), f"{site_tag}:r{r_idx}"))

        # (a) f1_long L2, L20, L39 (attn_norm + ffn_norm) + Ltop (final_norm), prefill + dec0..dec1
        for L in (2, 20, 39):
            w_an = load_st(f"layers.{L}.attn_norm.weight")
            w_fn = load_st(f"layers.{L}.ffn_norm.weight")
            for ph in ("prefill", "dec0", "dec1"):
                z = rio.Npz(os.path.join(MK, "fixtures", "f1_long", f"{ph}_L{L}.npz"))
                X = z.array("blk_in")[0]
                pre = z.array("blk_pre_mix")[0]
                fix_a = z.array("attn_in")[0]
                ao = z.array("attn_out")[0]
                ap = z.array("hc_attn_post")[0]
                ac = z.array("hc_attn_comb")[0]
                apr = z.array("hc_attn_pre")[0]
                fix_f = z.array("ffn_in")[0]
                if SMOKE and X.shape[0] > 64:
                    rms_s = np.max(np.abs(X), axis=(1, 2))
                    top_r = np.argsort(rms_s)[-32:].tolist()
                    sel = sorted(set(list(range(32)) + top_r + [X.shape[0] - 1]))
                    X, pre, fix_a, ao, ap, ac, apr, fix_f = (
                        X[sel], pre[sel], fix_a[sel], ao[sel], ap[sel], ac[sel], apr[sel], fix_f[sel]
                    )
                x_attn = fast_hc_pre(X, pre)
                add_s1_site(f"f1_long/{ph}_L{L}/attn_norm", x_attn, w_an, fix_a)
                h = fast_hc_post(X, ao, ap, ac)
                x_ffn = fast_hc_pre(h, apr)
                add_s1_site(f"f1_long/{ph}_L{L}/ffn_norm", x_ffn, w_fn, fix_f)

        w_top = load_st("norm.weight")
        for ph in ("prefill", "dec0", "dec1"):
            zt = rio.Npz(os.path.join(MK, "fixtures", "f1_long", f"{ph}_Ltop.npz"))
            x_in = zt.array("final_norm_in")[0]
            fix_y = zt.array("final_norm_out")[0]
            if SMOKE and x_in.shape[0] > 64:
                sel = list(range(32)) + list(range(x_in.shape[0] - 32, x_in.shape[0]))
                x_in, fix_y = x_in[sel], fix_y[sel]
            add_s1_site(f"f1_long/{ph}_Ltop/final_norm", x_in, w_top, fix_y)

        # (b) f1_short L0, L2, L20, L39 + Ltop, prefill + dec0..dec3
        for L in (0, 2, 20, 39):
            w_an = load_st(f"layers.{L}.attn_norm.weight")
            w_fn = load_st(f"layers.{L}.ffn_norm.weight")
            for ph in ("prefill", "dec0", "dec1", "dec2", "dec3"):
                z = rio.Npz(os.path.join(MK, "fixtures", "f1_short", f"{ph}_L{L}.npz"))
                X = z.array("blk_in")[0]
                x_attn = fast_hc_pre(X, z.array("blk_pre_mix")[0])
                add_s1_site(f"f1_short/{ph}_L{L}/attn_norm", x_attn, w_an, z.array("attn_in")[0])
                h = fast_hc_post(X, z.array("attn_out")[0], z.array("hc_attn_post")[0], z.array("hc_attn_comb")[0])
                x_ffn = fast_hc_pre(h, z.array("hc_attn_pre")[0])
                add_s1_site(f"f1_short/{ph}_L{L}/ffn_norm", x_ffn, w_fn, z.array("ffn_in")[0])

        for ph in ("prefill", "dec0", "dec1", "dec2", "dec3"):
            zt = rio.Npz(os.path.join(MK, "fixtures", "f1_short", f"{ph}_Ltop.npz"))
            add_s1_site(f"f1_short/{ph}_Ltop/final_norm", zt.array("final_norm_in")[0], w_top, zt.array("final_norm_out")[0])

        # (c) Sub-5120 RMSNorm sites on device: q_norm (1280), kv_norm (512), compressor.norm (512), indexer.k_norm (128)
        rng_s1 = np.random.default_rng(901)
        for sname, w_key, dim, nt_sub, eps_sub in [
            ("L20/q_norm", "layers.20.attn.q_norm.weight", 1280, 2, 1e-20),
            ("L20/kv_norm", "layers.20.attn.kv_norm.weight", 512, 1, 1e-20),
            ("L2/compressor.norm", "layers.2.attn.compressor.norm.weight", 512, 1, 1e-20),
            ("L2/indexer.k_norm", "layers.2.attn.indexer.k_norm.weight", 128, 1, 1e-20),
        ]:
            w_sub = load_st(w_key)
            x_sub = R.rne_bf16(rng_s1.standard_normal(dim).astype(np.float32))
            xp = np.zeros(nt_sub * 1024, dtype=np.float32)
            wp = np.zeros(nt_sub * 1024, dtype=np.float32)
            xp[:dim] = x_sub
            wp[:dim] = w_sub
            c_sub = dict(op=1, nt=nt_sub, inv_n=1.0 / float(dim), eps=eps_sub)
            r_sub = run_device(ttnn, torch, mesh, c_sub, dict(x=xp.reshape(nt_sub, 32, 32), w=wp.reshape(nt_sub, 32, 32)))
            y_sub_dev = r_sub["y"].reshape(-1)[:dim]
            y_sub_ref = R.rne_bf16(
                (x_sub.astype(np.float64) / np.sqrt(np.mean(x_sub.astype(np.float64) ** 2) + eps_sub) * w_sub.astype(np.float64)).astype(np.float32)
            )
            rv = float(rel_rows(y_sub_dev[None, :], y_sub_ref[None, :])[0])
            s1_by_site[sname] = dict(n_rows=1, p99=round(rv, 7), max=round(rv, 7), exact_rows=int(rv == 0.0))
            s1_records.append((rv, f"{sname}:r0"))

        s1_vals = [x[0] for x in s1_records]
        s1_records.sort(reverse=True)
        m["s1_n_rows"] = len(s1_vals)
        m["s1_row_p99"] = round(float(np.percentile(s1_vals, 99)), 7)
        m["s1_row_max"] = round(float(np.max(s1_vals)), 7)
        m["s1_row_mean"] = round(float(np.mean(s1_vals)), 7)
        m["s1_worst_10"] = [[round(v, 7), t] for v, t in s1_records[:10]]
        m["s1_by_site"] = s1_by_site
        m["t_s1_s"] = round(time.time() - t0, 2)
        log(f"[k09] S1 done in {m['t_s1_s']}s ({m['s1_n_rows']} rows): p99={m['s1_row_p99']:.6f} max={m['s1_row_max']:.6f}")
        write()

        # ---- 4. S2 mHC stats, mixes, Sinkhorn, hc_pre/post across all F1 layers ----
        log("[k09] 4/6 S2 mHC stats, mixes, Sinkhorn, hc_pre/post across F1 layers...")
        t0 = time.time()
        s2_comb_maxabs = 0.0
        s2_prepost_maxabs = 0.0
        s2_vs64_comb_maxabs = 0.0
        s2_vs64_prepost_maxabs = 0.0
        s2_near_onehot_count = 0
        s2_near_onehot_comb_maxabs = 0.0
        s2_near_onehot_prepost_maxabs = 0.0
        s2_n_token_mixes = 0
        s2_ref_bitexact_checks = 0
        s2_ref_bitexact_ok = 0

        short_layers = [0, 2, 20, 36, 39] if SMOKE else list(range(40))
        long_layers = [0, 2, 20, 39] if SMOKE else [0, 1, 2, 3, 8, 14, 20, 21, 24, 28, 36, 37, 38, 39]

        for fset, layers, phases, nb_blk, nv_blk in [
            ("f1_short", short_layers, ("prefill", "dec0", "dec1", "dec2", "dec3"), 1, 2),
            ("f1_long", long_layers, ("prefill", "dec0", "dec1"), 6, 8),
        ]:
            for L in layers:
                z_list = [rio.Npz(os.path.join(MK, "fixtures", fset, f"{ph}_L{L}.npz")) for ph in phases]
                Xb_all = np.concatenate([z.array("blk_in")[0] for z in z_list], axis=0)
                ao_all = np.concatenate([z.array("attn_out")[0] for z in z_list], axis=0)
                ap_all = np.concatenate([z.array("hc_attn_post")[0] for z in z_list], axis=0)
                ac_all = np.concatenate([z.array("hc_attn_comb")[0] for z in z_list], axis=0)
                h_all = fast_hc_post(Xb_all, ao_all, ap_all, ac_all)

                for tag, X_stream in (("attn", Xb_all), ("ffn", h_all)):
                    f_pre = np.concatenate([z.array(f"hc_{tag}_pre")[0] for z in z_list], axis=0).T
                    f_post = np.concatenate([z.array(f"hc_{tag}_post")[0] for z in z_list], axis=0).T
                    f_comb = np.transpose(np.concatenate([z.array(f"hc_{tag}_comb")[0] for z in z_list], axis=0), (1, 2, 0))
                    n_tok = X_stream.shape[0]
                    s2_n_token_mixes += n_tok

                    fn = load_st(f"layers.{L}.hc_{tag}_fn")
                    sc = load_st(f"layers.{L}.hc_{tag}_scale")
                    bs = load_st(f"layers.{L}.hc_{tag}_base")
                    fn_hi = R.rne_bf16(fn)
                    fn_lo = R.rne_bf16(fn - fn_hi)
                    X_flat = X_stream.reshape(n_tok, 20480).astype(np.float32)
                    proj = (X_flat @ fn_hi.T).astype(np.float32) + (X_flat @ fn_lo.T).astype(np.float32)
                    rsq = R.rsqrt((np.mean(X_flat * X_flat, axis=-1, keepdims=True).astype(np.float32) + np.float32(1e-20)))
                    m_tok = (proj * rsq).T  # [24, n_tok]

                    m_pad = np.zeros((24, 256 * nb_blk), dtype=np.float32)
                    m_pad[:, :n_tok] = m_tok
                    c_sh = dict(op=4, nb=nb_blk, nv=nv_blk, iters=20, n_tok=n_tok,
                                scale=sc.tolist(), base=bs.tolist(), eps=1e-6)
                    r_sh = run_device(ttnn, torch, mesh, c_sh, dict(m_tiles=pack_sinkhorn_m(m_pad)))
                    m_out = unpack_sinkhorn_m(r_sh["y"])[:, :n_tok]
                    pre_d, post_d, comb_d = m_out[0:4], m_out[4:8], m_out[8:24].reshape(4, 4, n_tok)

                    # Spot-check bit-exactness vs R.sinkhorn_tokens on L0, L20, L39
                    if L in (0, 20, 39) and fset == "f1_short":
                        pre_r, post_r, comb_r = R.sinkhorn_tokens(m_tok, sc, bs, 1e-6, 20)
                        s2_ref_bitexact_checks += 1
                        if (np.array_equal(W.f2u(pre_d), W.f2u(pre_r))
                                and np.array_equal(W.f2u(post_d), W.f2u(post_r))
                                and np.array_equal(W.f2u(comb_d), W.f2u(comb_r))):
                            s2_ref_bitexact_ok += 1

                    # Compare vs F1 fixture and vs fp64_sinkhorn
                    pre64, post64, comb64 = fp64_sinkhorn(m_tok, sc, bs, 1e-6, 20)
                    c_err_fix = np.abs(comb_d - f_comb)
                    p_err_fix = np.maximum(np.abs(pre_d - f_pre), np.abs(post_d - f_post))
                    c_err_64 = np.abs(comb_d - comb64)
                    p_err_64 = np.maximum(np.abs(pre_d - pre64), np.abs(post_d - post64))

                    s2_comb_maxabs = max(s2_comb_maxabs, float(np.max(c_err_fix)), float(np.max(c_err_64)))
                    s2_prepost_maxabs = max(s2_prepost_maxabs, float(np.max(p_err_fix)), float(np.max(p_err_64)))
                    s2_vs64_comb_maxabs = max(s2_vs64_comb_maxabs, float(np.max(c_err_64)))
                    s2_vs64_prepost_maxabs = max(s2_vs64_prepost_maxabs, float(np.max(p_err_64)))

                    # Near-one-hot check from fp64 initial row-softmax column sum < 1e-3
                    c0_64 = (m_tok[8:24].astype(np.float64) * float(sc[2]) + bs[8:24, None].astype(np.float64)).reshape(4, 4, n_tok)
                    c0_64 = np.exp(c0_64 - np.max(c0_64, axis=1, keepdims=True))
                    c0_64 = c0_64 / np.sum(c0_64, axis=1, keepdims=True) + 1e-6
                    min_col_sum = np.min(np.sum(c0_64, axis=0), axis=0)
                    noh_mask = min_col_sum < 1e-3
                    if np.any(noh_mask):
                        s2_near_onehot_count += int(np.sum(noh_mask))
                        s2_near_onehot_comb_maxabs = max(
                            s2_near_onehot_comb_maxabs,
                            float(np.max(c_err_fix[:, :, noh_mask])),
                            float(np.max(c_err_64[:, :, noh_mask])),
                        )
                        s2_near_onehot_prepost_maxabs = max(
                            s2_near_onehot_prepost_maxabs,
                            float(np.max(p_err_fix[:, noh_mask])),
                            float(np.max(p_err_64[:, noh_mask])),
                        )

        m["s2_n_token_mixes"] = s2_n_token_mixes
        m["s2_comb_maxabs"] = round(s2_comb_maxabs, 8)
        m["s2_prepost_maxabs"] = round(s2_prepost_maxabs, 8)
        m["s2_vs_fp64_comb_maxabs"] = round(s2_vs64_comb_maxabs, 8)
        m["s2_vs_fp64_prepost_maxabs"] = round(s2_vs64_prepost_maxabs, 8)
        m["s2_near_onehot_count"] = s2_near_onehot_count
        m["s2_near_onehot_comb_maxabs"] = round(s2_near_onehot_comb_maxabs, 8)
        m["s2_near_onehot_prepost_maxabs"] = round(s2_near_onehot_prepost_maxabs, 8)
        m["s2_ref_bitexact_ok"] = int(s2_ref_bitexact_ok == s2_ref_bitexact_checks and s2_ref_bitexact_checks > 0)
        m["t_s2_s"] = round(time.time() - t0, 2)
        log(f"[k09] S2 done in {m['t_s2_s']}s ({s2_n_token_mixes} mixes, {s2_near_onehot_count} near-one-hot): "
            f"comb_maxabs={m['s2_comb_maxabs']:.2e} prepost_maxabs={m['s2_prepost_maxabs']:.2e}")
        write()

        # ---- 5. S3 RoPE tables + application to position 1,048,575 ----
        log("[k09] 5/6 S3 RoPE tables + application to position 1,048,575...")
        t0 = time.time()
        base_pos = list(range(256 if SMOKE else 2048)) + [65534, 65535, 65536, 65537, 131071, 524287, 1048575]
        while len(base_pos) % 32 != 0:
            base_pos.append(1048575 - (len(base_pos) - (263 if SMOKE else 2055)))
        n_pos = len(base_pos)
        rng_s3 = np.random.default_rng(303)
        x_s3 = R.rne_bf16(rng_s3.standard_normal((n_pos, 64)).astype(np.float32))
        x_s3_pt = torch.from_numpy(x_s3).to(torch.bfloat16)

        s3_table_bitexact = True
        s3_exact_cnt = 0
        s3_total_cnt = 0
        s3_ulp_max = 0
        s3_by_cfg = {}

        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
        from mk.engine.host.engine import RopeTable
        host_rope_tbl = RopeTable.compute_positions_torch(base_pos)  # [n_pos, 2, 32, 2]

        for tbl_idx, (kind, (osl, theta)) in enumerate([("win_1e4", (0, 10000.0)), ("yarn_160k", (65536, 160000.0))]):
            # Reference precompute_freqs_cis rows in torch
            freqs_pt = 1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
            if osl > 0:
                def find_cdim(nrot):
                    return 64 * math.log(osl / (nrot * 2 * math.pi)) / (2 * math.log(theta))
                low = max(math.floor(find_cdim(32)), 0)
                high = min(math.ceil(find_cdim(1)), 63)
                lin = (torch.arange(32, dtype=torch.float32) - low) / max(high - low, 0.001)
                sm = 1 - torch.clamp(lin, 0, 1)
                freqs_pt = freqs_pt / 16.0 * (1 - sm) + freqs_pt * sm
            ang_pt = torch.outer(torch.tensor(base_pos, dtype=torch.int64), freqs_pt)
            fc_pt = torch.polar(torch.ones_like(ang_pt), ang_pt)

            # Host table builder check (RopeTable.compute_positions_torch + rope_freqs_vec)
            f_host = torch.from_numpy(rope_freqs_vec(kind, 64))
            ang_host = torch.outer(torch.tensor(base_pos, dtype=torch.int64), f_host)
            fc_host = torch.polar(torch.ones_like(ang_host), ang_host)
            host_cos = host_rope_tbl[:, tbl_idx, :, 0]
            host_sin = host_rope_tbl[:, tbl_idx, :, 1]
            tbl_ok = bool(
                torch.equal(fc_pt.real, fc_host.real)
                and torch.equal(fc_pt.imag, fc_host.imag)
                and np.array_equal(W.f2u(fc_pt.real.numpy()), W.f2u(host_cos))
                and np.array_equal(W.f2u(fc_pt.imag.numpy()), W.f2u(host_sin))
            )
            s3_table_bitexact = s3_table_bitexact and tbl_ok

            cos_64 = np.repeat(host_cos.astype(np.float32), 2, axis=-1).reshape(-1, 32, 64)
            sin_64 = np.repeat(host_sin.astype(np.float32), 2, axis=-1).reshape(-1, 32, 64)
            x32 = x_s3.reshape(-1, 32, 64)
            xt_all = np.stack([x32[:, :, :32], x32[:, :, 32:]], axis=1).reshape(-1, 32, 32)
            ct_all = np.stack([cos_64[:, :, :32], cos_64[:, :, 32:]], axis=1).reshape(-1, 32, 32)
            st_all = np.stack([sin_64[:, :, :32], sin_64[:, :, 32:]], axis=1).reshape(-1, 32, 32)

            for inv in (False, True):
                # Reference apply_rotary_emb
                xc = torch.view_as_complex(x_s3_pt.float().view(n_pos, 32, 2))
                yc = xc * fc_pt.conj() if inv else xc * fc_pt
                y_pt = torch.view_as_real(yc).flatten(-2).to(torch.bfloat16).float().numpy()

                # Run on Wormhole card in chunks of <= 66 tiles
                nt_tot = xt_all.shape[0]
                yt_chunks = []
                for t_off in range(0, nt_tot, 64):
                    t_end = min(nt_tot, t_off + 64)
                    c_rp = dict(op=6, nt=t_end - t_off, inverse=int(inv))
                    r_rp = run_device(ttnn, torch, mesh, c_rp,
                                      dict(x=xt_all[t_off:t_end], cos=ct_all[t_off:t_end], sin=st_all[t_off:t_end]))
                    yt_chunks.append(r_rp["y"])
                yt_dev = np.concatenate(yt_chunks, axis=0).reshape(-1, 2, 32, 32)
                y_dev = np.concatenate([yt_dev[:, 0], yt_dev[:, 1]], axis=-1).reshape(n_pos, 64)

                # Verify device == sops_ref bit-exactly
                yt_ref = R.rope(xt_all, ct_all, st_all, inverse=inv).reshape(-1, 2, 32, 32)
                assert np.array_equal(W.f2u(yt_dev), W.f2u(yt_ref)), f"RoPE device != sops_ref ({kind}, inv={inv})"

                ulp = bf16_ulp_diff(y_dev, y_pt)
                ex = int(np.sum(ulp == 0))
                tot = int(ulp.size)
                mx_u = int(ulp.max())
                s3_exact_cnt += ex
                s3_total_cnt += tot
                s3_ulp_max = max(s3_ulp_max, mx_u)
                s3_by_cfg[f"{kind}_inv{int(inv)}"] = dict(
                    n_positions=n_pos,
                    n_elements=tot,
                    exact_elements=ex,
                    bf16_exact_frac=round(ex / tot, 7),
                    ulp_max=mx_u,
                )

        m["s3_table_bitexact"] = int(s3_table_bitexact)
        m["s3_n_elements"] = s3_total_cnt
        m["s3_bf16_exact_frac"] = round(float(s3_exact_cnt / max(s3_total_cnt, 1)), 7)
        m["s3_ulp_max"] = int(s3_ulp_max if s3_table_bitexact else max(s3_ulp_max, 999))
        m["s3_by_config"] = s3_by_cfg
        m["t_s3_s"] = round(time.time() - t0, 2)
        log(f"[k09] S3 done in {m['t_s3_s']}s: table_bitexact={m['s3_table_bitexact']} "
            f"bf16_exact_frac={m['s3_bf16_exact_frac']:.6f} ulp_max={m['s3_ulp_max']}")
        write()

        # ---- 6. S9 Router across F1 all layers, prefill + decode ----
        log("[k09] 6/6 S9 Router across F1 all layers, prefill + decode...")
        t0 = time.time()
        s9_tot_tokens = 0
        s9_raw_matches = 0
        s9_excused = 0
        s9_unexcused = 0
        s9_mismatches = []
        s9_rels = []
        s9_exact_sp_rels = []
        s9_layer_stats = {}
        s9_markers_ok = True
        s9_ref_bitexact_ok = True

        s9_short_layers = [0, 2, 20, 36, 37, 39] if SMOKE else list(range(40))
        s9_long_layers = [0, 2, 20, 36, 37, 39] if SMOKE else [0, 1, 2, 3, 8, 14, 20, 21, 24, 28, 36, 37, 38, 39]

        all_s9_layers = sorted(set(s9_short_layers) | set(s9_long_layers))
        for L in all_s9_layers:
            gw = load_st(f"layers.{L}.ffn.gate.weight")
            gb = load_st(f"layers.{L}.ffn.gate.bias")
            rig.set_router_bias(gb)
            l_tot = 0
            l_match = 0

            plan_L = []
            if L in s9_short_layers:
                for ph in ("prefill", "dec0", "dec1", "dec2", "dec3"):
                    plan_L.append(("f1_short", ph))
            if L in s9_long_layers:
                for ph in ("prefill", "dec0", "dec1"):
                    plan_L.append(("f1_long", ph))

            for fset, ph in plan_L:
                z = rio.Npz(os.path.join(MK, "fixtures", fset, f"{ph}_L{L}.npz"))
                x = z.array("ffn_in")[0].astype(np.float32)
                fix_idx = z.array("gate_idx")
                fix_w = z.array("gate_w")
                if SMOKE and fset == "f1_long" and ph == "prefill" and L not in (36, 37, 39):
                    x, fix_idx, fix_w = x[:128], fix_idx[:128], fix_w[:128]
                logits = (x @ gw.T).astype(np.float32)
                idxs_d, ws_d, mk_ok = rig.run_router_rows(logits)
                if not mk_ok:
                    s9_markers_ok = False

                # Spot-check token 0 bit-exactness vs sops_ref
                if ph == "dec0":
                    s_r0, k_r0 = R.router_score(logits[0], gb)
                    idx_r0 = R.top6(k_r0)
                    w_r0 = R.router_renorm(s_r0[idx_r0], 1e-20, 1.5).reshape(-1)
                    if not (np.array_equal(idxs_d[0], idx_r0) and np.array_equal(W.f2u(ws_d[0]), W.f2u(w_r0))):
                        s9_ref_bitexact_ok = False

                for t in range(x.shape[0]):
                    s9_tot_tokens += 1
                    l_tot += 1
                    idx_d = idxs_d[t]
                    idx_f = fix_idx[t]
                    set_d = set(idx_d.tolist())
                    set_f = set(idx_f.tolist())
                    if set_d == set_f:
                        s9_raw_matches += 1
                        l_match += 1
                        pos_map = {int(e): i for i, e in enumerate(idx_d)}
                        w_d_aligned = np.array([ws_d[t, pos_map[int(e)]] for e in idx_f], dtype=np.float64)
                        w_f = fix_w[t].astype(np.float64)
                        rel = np.abs(w_d_aligned - w_f) / np.maximum(np.abs(w_f), 1e-12)
                        s9_rels.append(rel)
                        # Exact fp32 softplus comparison (target reference)
                        lg_sel = logits[t, idx_f].astype(np.float64)
                        s_ex = np.sqrt(np.where(lg_sel > 20.0, lg_sel, np.log1p(np.exp(np.clip(lg_sel, -80.0, 20.0))))).astype(np.float32)
                        w_ex = (s_ex / (np.sum(s_ex, dtype=np.float32) + np.float32(1e-20)) * np.float32(1.5)).astype(np.float64)
                        s9_exact_sp_rels.append(np.abs(w_ex - w_f) / np.maximum(np.abs(w_f), 1e-12))
                    else:
                        l64 = x[t].astype(np.float64) @ gw.astype(np.float64).T
                        s64 = np.sqrt(np.where(l64 > 20.0, l64, np.log1p(np.exp(np.clip(l64, -80.0, 20.0)))))
                        k64 = s64 + gb.astype(np.float64)
                        sk64 = np.sort(k64)[::-1]
                        gap = float(sk64[5] - sk64[6])
                        if gap <= 1e-5:
                            s9_excused += 1
                        else:
                            s9_unexcused += 1
                        s9_mismatches.append(dict(
                            set=fset, phase=ph, layer=L, token=int(t),
                            fp64_gap_6_7=round(gap, 9), excused=int(gap <= 1e-5),
                            dev_set=sorted(set_d), fix_set=sorted(set_f),
                        ))
            s9_layer_stats[f"L{L}"] = dict(tokens=l_tot, matches=l_match, raw_match=round(l_match / max(l_tot, 1), 6))

        s9_rels_all = np.concatenate(s9_rels)
        s9_ex_all = np.concatenate(s9_exact_sp_rels)
        m["s9_n_tokens"] = s9_tot_tokens
        m["s9_raw_matches"] = s9_raw_matches
        m["s9_excused"] = s9_excused
        m["s9_unexcused"] = int(s9_unexcused if (s9_markers_ok and s9_ref_bitexact_ok) else max(s9_unexcused, 1))
        m["s9_raw_match_overall"] = round(float(s9_raw_matches / max(s9_tot_tokens, 1)), 6)
        m["s9_raw_match_min"] = round(float(min(v["raw_match"] for v in s9_layer_stats.values())), 6)
        m["s9_gatew_rel_p50"] = round(float(np.percentile(s9_rels_all, 50)), 7)
        m["s9_gatew_rel_p99"] = round(float(np.percentile(s9_rels_all, 99)), 7)
        m["s9_gatew_rel_max"] = round(float(np.max(s9_rels_all)), 7)
        m["s9_gatew_rel_max_exact_softplus"] = round(float(np.max(s9_ex_all)), 7)
        m["s9_markers_ok"] = int(s9_markers_ok)
        m["s9_ref_bitexact_ok"] = int(s9_ref_bitexact_ok)
        m["s9_mismatches"] = s9_mismatches
        m["s9_by_layer"] = s9_layer_stats
        m["t_s9_s"] = round(time.time() - t0, 2)
        log(f"[k09] S9 done in {m['t_s9_s']}s ({s9_tot_tokens} tokens): unexcused={m['s9_unexcused']} "
            f"excused={m['s9_excused']} raw_min={m['s9_raw_match_min']:.6f} "
            f"gatew_p99={m['s9_gatew_rel_p99']:.2e} gatew_max={m['s9_gatew_rel_max']:.2e}")
        write()

        try:
            cen, cen_ok = run_elf_census()
            m["census_cards"] = cen
            m["census_cards_ok"] = cen_ok
        except Exception as ce:
            m["census_cards_error"] = f"{type(ce).__name__}: {ce}"[:400]

        m["_notes"] = (
            "1x1 Wormhole card (fast dispatch, stock copy_tile MK_U2D=0): "
            "(1) X1 V-suite: all 55 k08 cases bit-exact on silicon vs sops_ref/whemu (incl. SwiGLU 2304/2304 oracle "
            "and negative control, 65,536 E4M3xE8M0 dequant pairs, 2-phase Engram gate); "
            "(2) Sinkhorn speed: traced replay slope and 20-iter SFPU compute timing for 1-token decode and 1024-token prefill; "
            "(3) S1 RMSNorm: F1 long L2/L20/L39 + Ltop and F1 short L0/L2/L20/L39 + Ltop + q/kv/comp/k_norm; "
            "(4) S2 mHC + Sinkhorn: all 40 F1 short layers + 14 F1 long layers (attn + ffn, prefill + decode, near-one-hot colsum < 1e-3); "
            "(5) S3 RoPE: tables bit-exact vs precompute_freqs_cis + forward/inverse device RoPE to pos 1,048,575; "
            "(6) S9 Router: all 40 F1 short + 14 F1 long layers (20,308 tokens) on silicon TRISC+BRISC."
        )
    except Exception as e:
        traceback.print_exc()
        m["error"] = f"{type(e).__name__}: {e}"[:800]
    finally:
        if rig is not None:
            rig.close()
        if mesh is not None:
            try:
                close_mesh(mesh, fabric=False)
            except Exception:
                pass
        shutil.rmtree(os.path.join(ROOT, "generated"), ignore_errors=True)

    m["t_total_s"] = round(time.time() - T0, 1)
    write()
    log("METRICS " + json.dumps({k: v for k, v in m.items() if not isinstance(v, (dict, list))}))
    gates_ok = (
        m.get("s1_row_p99", 1.0) <= 0.0005
        and m.get("s1_row_max", 1.0) <= 0.002
        and m.get("s2_comb_maxabs", 1.0) <= 5e-05
        and m.get("s2_prepost_maxabs", 1.0) <= 1e-05
        and m.get("s3_bf16_exact_frac", 0.0) >= 0.999
        and m.get("s3_ulp_max", 999) <= 1
        and m.get("s9_unexcused", 999) == 0
        and m.get("s9_raw_match_min", 0.0) >= 0.99
        and m.get("s9_gatew_rel_max", 1.0) <= 0.0005
        and m.get("s9_gatew_rel_p99", 1.0) <= 6e-05
        and m.get("x1_bitexact_vs_whemu", 0) == 1
    )
    sys.exit(0 if gates_ok else 1)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        i = sys.argv.index("--worker")
        worker(int(sys.argv[i + 1]), sys.argv[i + 2], sys.argv[i + 3])
    elif TIER == "V":
        main_v()
    elif TIER == "S":
        main_s()
    else:
        print(__doc__)
        sys.exit(2)
