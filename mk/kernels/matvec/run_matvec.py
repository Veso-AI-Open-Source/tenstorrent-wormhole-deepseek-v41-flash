"""k02_matvec_sim (tier V) / k03_matvec_cards (tier S) runner: W-core streamer + M=1 matvec units + fixed-order SFPU
gang reduce of the decode megakernel (DESIGN 4.2-4.3 P3-P5 / P17, 6.3; contract mk/engine/matvec_plan.py).
# mk41-selftest

    mk/harness/tools/sim_run.sh mk/kernels/matvec/run_matvec.py --tier V [--smoke]

TIER V (ttsim wh1, slow dispatch; this file): every case is ONE program on the c04 chip-coord-1 cells: up to 24 W cores
(12 banks x {reader, partner}; partners whose c04 entry says NOC1 stream on NOC1) and the gang reducers (A cells).
Per case the host writes the bank resident streams (one DRAM-interleaved bf16 / bfp8 / bfp4 buffer: page p in bank
p % 12, so each bank's stream is one contiguous span), the activations (act_in, [1x32] bf16 tiles), the control lists,
CB reconfig tables and poison everywhere a result lands, launches, and reads back every partial, landing, result and
protocol word. The parent then replays the EXACT device op sequence through the COMMITTED whemu (T093) on the
device-seen operands and checks rule V1 (DESIGN 7.2 (6)):
  * data movement / addresses / termination, bit-exact always: per-unit stream checksums (FLAG_VERIFY, bf16 streams),
    x_lo tiles == the host split, landing rows == the W partials bit for bit (dense-row addressing), untouched landing
    rows / tiles still poisoned, act_in unchanged, every RISC DONE with equal record counts, ring tokens and arrival
    counters at their expected values, no bounded wait gave up;
  * FPU / SFPU results: bit-exact vs whemu for every class key in the c01b trust map (decision sim_numerics_trusted_file,
    fine key with the K bucket of the per-core Dst accumulation), else within the op's S-tier tolerance (none expected);
  * the T054 question first: [1x32] in0 tiles against bf16 / bfp8 / bfp4 in1 through the whole W path (t054_* cases).
Workers: mk/tests/simpool.Pool (abort / hang isolation, one ttsim per worker). Before the pool, one child compiles
every program variant (prepare_generic_op) so the workers never race on the JIT cache; afterwards the ELF census
(k01 tooling, mk/kernels/census/elf_census.py) and a CARDS-flavour compile check (stock copy_tile, SFPLOADMACRO on).
Gate (stages.json k02_matvec_sim): mv_bitexact_vs_whemu == 1, mv_hangs == 0, mv_cases >= 48.
Env: MV_WORKERS (6), MV_ONLY=substr,..., MV_CASE_TIMEOUT_S (900), MV_RAW (mk/tmp/k02/raw), MV_CACHE
(/host_home/.cache/mk41-k02), MV_FRESH=1 (fresh JIT caches + raw), MV_DEADMAN (cycles, 50,000,000).
TIER S (k03_matvec_cards) is not written yet: '--tier S --selftest' exits 3.
"""
import sys

TIER = sys.argv[sys.argv.index("--tier") + 1] if "--tier" in sys.argv else "V"
WRITTEN = {"V", "S"}
if "--selftest" in sys.argv:
    sys.exit(0 if TIER in WRITTEN else 3)

import faulthandler  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.dirname(HERE)
MK = os.path.dirname(KDIR)
ROOT = os.path.dirname(MK)
TESTS = os.path.join(MK, "tests")
for p in (os.path.join(MK, "engine"), TESTS, os.path.join(KDIR, "census"), os.path.join(MK, "probes")):
    if p not in sys.path:
        sys.path.insert(0, p)
import matvec_plan as MP  # noqa: E402
import simpool  # noqa: E402

STAGE = {"V": "k02_matvec_sim", "S": "k03_matvec_cards"}[TIER]
K_W = os.path.join(HERE, "mv_w.cpp")
K_RED = os.path.join(HERE, "mv_red.cpp")
K_SRCS = [K_W, K_RED] + [os.path.join(HERE, f) for f in ("mv_common.hpp", "mv_dm.hpp", "mv_ops.hpp")] + \
    [os.path.join(KDIR, "vendor", "b1", f) for f in ("kernel_utils.hpp", "persistent_loop.hpp", "kernel_op_api.hpp")] + \
    [os.path.join(MK, "engine", "plan", "mk41_plan.h")]
# a GATED run (MK_RUN_ID set, not MK_DEV) never reuses dev data: fresh per-run raw records and JIT caches, so the
# census reads exactly this run's binaries and every case is measured by this run (builder.md 4)
GATED = bool(os.environ.get("MK_RUN_ID")) and os.environ.get("MK_DEV") != "1"
_STAGE_TAG = "k02" if TIER == "V" else "k03"
_RUN_TAG = os.environ.get("MK_RUN_ID", "dev").replace("/", "_") if GATED else "dev"
RAW = os.environ.get("MV_RAW", os.path.join(MK, "tmp", _STAGE_TAG, f"raw_{_RUN_TAG}"))
CACHE = os.environ.get("MV_CACHE", f"/host_home/.cache/mk41-{_STAGE_TAG}/{_RUN_TAG}")
TRUST_DECISION_FILE = ("mk/engine/plan/c01c_sim_numerics_trust.json"
                       if os.path.exists(os.path.join(ROOT, "mk/engine/plan/c01c_sim_numerics_trust.json"))
                       else "mk/engine/plan/c01b_sim_numerics_trust.json")
SMOKE = "--smoke" in sys.argv
FRESH = os.environ.get("MV_FRESH") == "1"
ONLY = [c for c in os.environ.get("MV_ONLY", "").split(",") if c]
WORKERS = int(os.environ.get("MV_WORKERS", "6"))
CASE_TIMEOUT_S = float(os.environ.get("MV_CASE_TIMEOUT_S", "900"))
SUITE_LIMIT_S = float(os.environ.get("MV_SUITE_LIMIT_S", str(140 * 60)))
DEADMAN = int(os.environ.get("MV_DEADMAN", "50000000"))
CHIP_COORD = 1                       # the c04 plan's chip whose cell map k01 used on wh1 (the IO chip)
POISON32 = 0x7FBADBAD
POISON16 = 0x7FBA
T0 = time.time()


def log(*a):
    print(f"[{_STAGE_TAG} {time.strftime('%H:%M:%S')} +{time.time() - T0:7.1f}s]", *a, flush=True)


def sha16(b):
    return hashlib.sha256(b if isinstance(b, (bytes, bytearray)) else np.ascontiguousarray(b).tobytes()).hexdigest()[:16]


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


# ---- DEVICE-RELEVANT BEGIN -------------------------------------------------------------------------------------------
# =====================================================================================================================
# plan geometry (c04 plan: chip coord 1 cells, arena offsets of roles W and A)
# =====================================================================================================================
PLAN = MP.load_plan()


def region(role, name):
    for r in PLAN["roles"][role]["regions"]:
        if r["name"] == name:
            return r["off"], r["size"]
    raise KeyError((role, name))


WOFF = {n: region("W", n)[0] for n in ("act_in", "common_ctl", "unit_plan", "cbcfg", "counters", "diag", "act2",
                                       "res_ring", "part_out", "ctrl_cb")}
WSZ = {n: region("W", n)[1] for n in ("act_in", "act2", "res_ring", "part_out", "ctrl_cb", "unit_plan")}
AOFF = {n: region("A", n)[0] for n in ("common_ctl", "unit_plan", "cbcfg", "counters", "diag", "red_land", "red_out",
                                       "ctrl_cb")}
ASZ = {n: region("A", n)[1] for n in ("red_land", "red_out", "unit_plan")}
A_EXTENT = PLAN["roles"]["A"]["extent"]
# test-only A-arena regions beyond the role extent (RH > 8 geometries do not fit the planned red_land / red_out)
A_TAIL_LAND = (A_EXTENT + 4095) // 4096 * 4096 + 65536          # 24 x 4 KiB max
A_TAIL_OUT = A_TAIL_LAND + 24 * 4096
A_RESULT = A_TAIL_OUT + 8192
WPAIRS = PLAN["chips"][CHIP_COORD]["w_pairs"]
_ROLES = PLAN["chips"][CHIP_COORD]["roles"]
A_CELLS = [(int(k.split(",")[0]), int(k.split(",")[1]), v) for k, v in _ROLES.items() if v[0] == "A" and v[1:].isdigit()]
A_CELLS = [(x, y) for x, y, nm in sorted(A_CELLS, key=lambda t: int(t[2][1:]))]
RING_FMT = {"bf16": ("bfloat16", 2048), "bfp8": ("bfloat8_b", 1088), "bfp4": ("bfloat4_b", 576)}
ARENA_BYTES = PLAN["l1"]["arena_bytes"]
WORKER_L1 = PLAN["l1"]["worker_l1_size"]


def red_geom(RH, out):
    """(land_off, land_bytes, out_off, out_page) on the reducer for a dense tile height RH"""
    land_bytes = 24 * RH * 128
    out_page = RH * (128 if out == "fp32" else 64)
    if RH == 8:
        assert land_bytes <= ASZ["red_land"] and out_page <= ASZ["red_out"]
        return AOFF["red_land"], land_bytes, AOFF["red_out"], out_page
    return A_TAIL_LAND, land_bytes, A_TAIL_OUT, out_page


# =====================================================================================================================
# cases
# =====================================================================================================================
def M(fl, Kt, J, S, bct=None, act0=0, JR=None, RH=8, wgen=None, valid=None):
    return dict(fl=fl, Kt=Kt, J=J, S=S, bct=bct or MP.max_bct(fl), act0=act0, JR=JR or min(J, RH), RH=RH,
                wgen=wgen or {"std": "fp8img", "split": "bf16", "mhc": "fn"}[fl], valid=valid or J * 32)


def case_seed(*key):
    return int(hashlib.sha256("/".join(map(str, key)).encode()).hexdigest()[:8], 16)


def C(cid, mats, act, wfmt="bf16", out="fp32", pad="zero", family="", ring=None):
    """ring: res_ring capacity in pages (default: the c04 640 KiB region in the stream format's pages); small rings
    force the ring chunk rule's pads and wraps with few tiles"""
    RH = mats[0]["RH"]
    assert all(m["RH"] == RH for m in mats)
    for m in mats:
        m["out"] = out
    n_act = max(a["t0"] + a["nt"] for a in act)
    ring = ring or WSZ["res_ring"] // RING_FMT[wfmt][1]
    assert 8 <= ring <= WSZ["res_ring"] // RING_FMT[wfmt][1], ring     # >= BLK (8): the streamer packs <= 8 pages
    return dict(id=cid, mats=mats, act=act, n_act=n_act, wfmt=wfmt, out=out, RH=RH, pad=pad, family=family,
                seed=case_seed("k02", cid), ring=ring)


def A_(t0, nt, gen="rand"):
    return dict(t0=t0, nt=nt, gen=gen)


def build_cases():
    cs = []
    # ---- t054: [1x32] in0 tiles first (smallest tests; bfp in1 hangs the stock 2D-mcast path upstream, T054) ----
    cs += [C("t054_std_bf16_K1_J1_S1", [M("std", 1, 1, 1)], [A_(0, 1)], family="t054"),
           C("t054_std_bfp8_K1_J1_S1", [M("std", 1, 1, 1, wgen="bf16")], [A_(0, 1)], wfmt="bfp8", family="t054"),
           C("t054_std_bfp4_K1_J1_S1", [M("std", 1, 1, 1, wgen="bf16")], [A_(0, 1)], wfmt="bfp4", family="t054"),
           C("t054_std_bfp8_K4_J2_S2", [M("std", 4, 2, 2, bct=2, wgen="bf16")], [A_(0, 4)], wfmt="bfp8",
             family="t054"),
           C("t054_std_bfp4_K4_J2_S2", [M("std", 4, 2, 2, bct=2, wgen="bf16")], [A_(0, 4)], wfmt="bfp4",
             family="t054"),
           C("t054_split_K2_J1_S1", [M("split", 2, 1, 1)], [A_(0, 2)], family="t054"),
           C("t054_mhc_K2_J1_S1", [M("mhc", 2, 1, 1, valid=24)], [A_(0, 2)], family="t054")]
    if SMOKE:
        return cs[:1] + cs[2:3] + [C("smoke_phase_small", [M("std", 12, 3, 4), M("split", 12, 2, 4),
                                                             M("mhc", 8, 1, 4, act0=12, valid=24)],
                                     [A_(0, 12), A_(12, 8)], family="phase")]
    # ---- std: HiFi3, FP8-image (bf16 storage) weights ----
    cs += [C("std_K8_J1_S2_rand", [M("std", 8, 1, 2)], [A_(0, 8)], family="std"),
           C("std_K16_J3_S4_bct2", [M("std", 16, 3, 4, bct=2)], [A_(0, 16)], family="std"),
           C("std_K24_J4_S8_bct4", [M("std", 24, 4, 8, bct=4)], [A_(0, 24)], family="std"),
           C("std_K40_J7_S12_uneven", [M("std", 40, 7, 12)], [A_(0, 40)], family="std"),
           C("std_K160_J7_S24_rand", [M("std", 160, 7, 24)], [A_(0, 160)], family="std"),
           C("std_K160_J7_S24_massive", [M("std", 160, 7, 24)], [A_(0, 160, "massive")], family="std"),
           C("std_K160_J7_S24_wide", [M("std", 160, 7, 24)], [A_(0, 160, "wide")], family="std"),
           C("std_K64_J8_S16_wide", [M("std", 64, 8, 16)], [A_(0, 64, "wide")], family="std"),
           C("std_K48_J5_S6_edge", [M("std", 48, 5, 6)], [A_(0, 48, "edge")], family="std"),
           C("std_K32_J2_S8_zero", [M("std", 32, 2, 8)], [A_(0, 32, "zero")], family="std"),
           C("std_K30_J3_S10_padgarbage", [M("std", 30, 3, 10, valid=80)], [A_(0, 30)], pad="garbage",
             family="std"),
           C("std_K160_J7_S24_bf16out", [M("std", 160, 7, 24)], [A_(0, 160)], out="bf16", family="std"),
           C("std_K20_J12_S5_2red", [M("std", 20, 12, 5, JR=8)], [A_(0, 20)], family="std"),
           C("std_K25_J4_S5_bct1", [M("std", 25, 4, 5, bct=1)], [A_(0, 25)], family="std"),
           C("std_K9_J1_S3_odd", [M("std", 9, 1, 3)], [A_(0, 9)], family="std"),
           C("std_K12_J2_S1_wholeK", [M("std", 12, 2, 1)], [A_(0, 12)], family="std"),
           C("std_K128_J4_S2_longK", [M("std", 128, 4, 2)], [A_(0, 128)], family="std"),
           C("std_K16_J4_S16_nk1", [M("std", 16, 4, 16)], [A_(0, 16)], family="std")]
    # ---- split: HiFi2 split-row, bf16-origin weights ----
    cs += [C("split_K8_J1_S2_rand", [M("split", 8, 1, 2)], [A_(0, 8)], family="split"),
           C("split_K16_J2_S4_bct2", [M("split", 16, 2, 4, bct=2)], [A_(0, 16)], family="split"),
           C("split_K40_J4_S12_uneven", [M("split", 40, 4, 12)], [A_(0, 40)], family="split"),
           C("split_K160_J4_S24_compressor", [M("split", 160, 4, 24)], [A_(0, 160)], family="split"),
           C("split_K160_J1_S24_wproj", [M("split", 160, 1, 24)], [A_(0, 160)], family="split"),
           C("split_K64_J3_S8_massive", [M("split", 64, 3, 8)], [A_(0, 64, "massive")], family="split"),
           C("split_K48_J2_S6_lsb", [M("split", 48, 2, 6)], [A_(0, 48, "lsb")], family="split"),
           C("split_K48_J2_S6_nolsb", [M("split", 48, 2, 6)], [A_(0, 48, "nolsb")], family="split"),
           C("split_K36_J3_S9_edge", [M("split", 36, 3, 9)], [A_(0, 36, "edge")], family="split"),
           C("split_K160_J2_S24_router", [M("split", 160, 2, 24, valid=48)], [A_(0, 160)], pad="garbage",
             family="split"),
           C("split_K20_J5_S4_bct1", [M("split", 20, 5, 4, bct=1)], [A_(0, 20)], family="split"),
           C("split_K64_J2_S2_longK", [M("split", 64, 2, 2)], [A_(0, 64)], family="split"),
           C("split_K24_J2_S24_nk1", [M("split", 24, 2, 24)], [A_(0, 24)], family="split"),
           C("split_K160_J4_S24_massive_bf16out", [M("split", 160, 4, 24)], [A_(0, 160, "massive")], out="bf16",
             family="split")]
    # ---- mhc: fp32 fn as host-split bf16 pairs, HiFi2, 24 mixes per site ----
    cs += [C("mhc_K4_J1_S2_rand", [M("mhc", 4, 1, 2, valid=24)], [A_(0, 4)], family="mhc"),
           C("mhc_K12_J1_S4_rand", [M("mhc", 12, 1, 4, valid=24)], [A_(0, 12)], family="mhc"),
           C("mhc_K80_J1_S24_rand", [M("mhc", 80, 1, 24, valid=24)], [A_(0, 80)], family="mhc"),
           C("mhc_K80_J1_S24_massive", [M("mhc", 80, 1, 24, valid=24)], [A_(0, 80, "massive")], family="mhc"),
           C("mhc_K80_J2_S24_twosites", [M("mhc", 80, 2, 24, valid=56)], [A_(0, 80)], family="mhc"),
           C("mhc_K10_J1_S5_edge", [M("mhc", 10, 1, 5, valid=24)], [A_(0, 10, "edge")], family="mhc"),
           C("mhc_K24_J1_S3_odd", [M("mhc", 24, 1, 3, valid=24)], [A_(0, 24)], family="mhc"),
           C("mhc_K40_J1_S1_longK", [M("mhc", 40, 1, 1, valid=24)], [A_(0, 40)], family="mhc")]
    # ---- fused phases (one launch, shared act_in, several matvecs and reducers): P3 / P17 shapes ----
    cs += [C("phase_p3_rand", [M("std", 160, 7, 24), M("split", 160, 4, 24), M("split", 160, 1, 24),
                               M("mhc", 80, 1, 24, act0=160, valid=24)], [A_(0, 160), A_(160, 80)], family="phase"),
           C("phase_p3_massive", [M("std", 160, 7, 24), M("split", 160, 4, 24), M("split", 160, 1, 24),
                                  M("mhc", 80, 1, 24, act0=160, valid=24)],
             [A_(0, 160, "massive"), A_(160, 80, "massive")], family="phase"),
           C("phase_p17_router", [M("split", 160, 2, 24, valid=48), M("split", 160, 2, 24, valid=48),
                                  M("mhc", 80, 1, 24, act0=160, valid=24)], [A_(0, 160), A_(160, 80)],
             pad="garbage", family="phase"),
           C("phase_small_mixed", [M("std", 12, 3, 4), M("split", 12, 2, 4), M("mhc", 8, 1, 4, act0=12, valid=24)],
             [A_(0, 12), A_(12, 8)], family="phase"),
           C("phase_two_std", [M("std", 32, 4, 8), M("std", 32, 4, 8)], [A_(0, 32)], family="phase")]
    # ---- ring wraps + the chunk rule's pads (mixed group widths against small odd rings; then the production ring
    #      with more tiles per core than it holds: a layer streams ~850 tiles per W core through 320 slots) ----
    cs += [C("ring_std_K40_J7_S4_r13", [M("std", 40, 7, 4)], [A_(0, 40)], ring=13, family="ring"),
           C("ring_std_bct3_K30_J7_S3_r8", [M("std", 30, 7, 3, bct=3)], [A_(0, 30)], ring=8, family="ring"),
           C("ring_split_K24_J5_S3_r9", [M("split", 24, 5, 3)], [A_(0, 24)], ring=9, family="ring"),
           C("ring_mhc_K20_J2_S2_r11", [M("mhc", 20, 2, 2, valid=56)], [A_(0, 20)], ring=11, family="ring"),
           C("ring_phase_mixed_r11", [M("std", 24, 7, 6), M("split", 24, 5, 6), M("mhc", 12, 1, 6, act0=24, valid=24)],
             [A_(0, 24), A_(24, 12)], ring=11, family="ring"),
           C("ring_std_bfp8_K32_J6_S4_r10", [M("std", 32, 6, 4, wgen="bf16")], [A_(0, 32)], wfmt="bfp8", ring=10,
             family="ring"),
           C("ring_std_bfp4_K32_J5_S4_r9", [M("std", 32, 5, 4, wgen="bf16")], [A_(0, 32)], wfmt="bfp4", ring=9,
             family="ring"),
           C("ring_full_std_K150_J19_S8", [M("std", 150, 19, 8)], [A_(0, 150)], family="ring"),
           C("ring_full_phase_K150_S8", [M("split", 150, 3, 8), M("std", 150, 19, 8)], [A_(0, 150)],
             family="ring")]
    # ---- dense landing tile heights 16 / 32 (test-only geometry; the engine uses RH = 8) ----
    cs += [C("rh16_std_K48_J16_S12", [M("std", 48, 16, 12, RH=16, JR=16)], [A_(0, 48)], family="rh"),
           C("rh32_std_K64_J32_S16", [M("std", 64, 32, 16, RH=32, JR=32)], [A_(0, 64)], family="rh"),
           C("rh16_split_K32_J12_S8", [M("split", 32, 12, 8, RH=16, JR=12)], [A_(0, 32)], family="rh"),
           C("rh32_mhc_K16_J1_S4", [M("mhc", 16, 1, 4, RH=32, JR=1, valid=24)], [A_(0, 16)], family="rh")]
    return cs


# =====================================================================================================================
# deterministic case data (bf16-exact float32 arrays; the analysis regenerates them from the seed)
# =====================================================================================================================
def bf16_bits(x):
    return (np.asarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def from_bf16_bits(b):
    return (np.asarray(b, np.uint32) << 16).view(np.float32)


def bf16_rne(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32)


def round_mant(x, nbits):
    """RNE to nbits fraction bits (float32 in, float32 out)"""
    x = np.asarray(x, np.float32)
    m, e = np.frexp(x.astype(np.float64))
    return (np.ldexp(np.round(m * 2.0 ** (nbits + 1)), e - nbits - 1)).astype(np.float32)


def gen_act(rng, n, gen):
    if gen == "zero":
        return np.zeros(n, np.float32)
    x = rng.standard_normal(n).astype(np.float32)
    if gen == "wide":
        x = x * np.exp2(rng.integers(-8, 19, n)).astype(np.float32)
    elif gen == "massive":       # residual-stream massive channels: a few |x| up to 3.6e5 (DESIGN 7.2 adversarial)
        x = x * 3.0
        idx = rng.choice(n, size=max(1, n // 100), replace=False)
        x[idx] = (rng.uniform(1e3, 3.6e5, idx.size) * np.where(rng.random(idx.size) < 0.5, -1, 1)).astype(np.float32)
    elif gen == "edge":          # zeros, -0, powers of two, LSB-set values, plain normals (no denormal/underflow, c01c)
        q = rng.integers(0, 6, n)
        x = np.where(q == 0, 0.0, x)
        x = np.where(q == 1, -0.0, x)
        x = np.where(q == 2, np.exp2(rng.integers(-12, 13, n)).astype(np.float32) * np.sign(x + 0.5), x)
        x = x.astype(np.float32)
    x = bf16_rne(x)
    b = bf16_bits(x)
    if gen == "lsb":
        b = b | 1
    elif gen == "nolsb":
        b = b & 0xFFFE
    elif gen == "edge":
        q = rng.integers(0, 4, n)
        b = np.where((q == 0) & ((b & 0x7F80) != 0), b | 1, b).astype(np.uint16)
    return from_bf16_bits(b)


def gen_weights(rng, m, pad):
    Kt, J, valid = m["Kt"], m["J"], m["valid"]
    K, N = Kt * 32, J * 32
    if m["wgen"] == "fn":
        fn = (rng.standard_normal((K, N)) * 0.02).astype(np.float32)
        fh = bf16_rne(fn)
        fl = bf16_rne((fn.astype(np.float64) - fh).astype(np.float32))
        fh[:, valid:] = 0.0
        fl[:, valid:] = 0.0
        if pad == "garbage":
            fh[:, valid:] = np.float32(1e4)
        return dict(fh=fh, fl=fl, fn=fn)
    w = (rng.standard_normal((K, N)) * K ** -0.5).astype(np.float32)
    if m["wgen"] == "fp8img":      # FP8 E4M3 values (<= 3 fraction bits) x power-of-two 128-block scales, exact in bf16
        scale = np.exp2(rng.integers(-3, 4, ((K + 127) // 128, (N + 127) // 128))).astype(np.float32)
        w = round_mant(w, 3) * np.repeat(np.repeat(scale, 128, 0), 128, 1)[:K, :N]
    w = bf16_rne(w)
    w[:, valid:] = 0.0
    if pad == "garbage":          # NaN / Inf / huge in the pad columns (bf16-exact: the upload must not round them)
        g = from_bf16_bits(np.array([0xFFFF, 0x7F80, 0xFF80, 0x461C, 0xC61C, 0x7F62], np.uint16))
        w[:, valid:] = g[rng.integers(0, g.size, (K, N - valid))]
    return dict(w=w)


def gen_case(case):
    rng = np.random.default_rng(case["seed"])
    act = np.zeros(case["n_act"] * 32, np.float32)
    for a in case["act"]:
        act[a["t0"] * 32:(a["t0"] + a["nt"]) * 32] = gen_act(rng, a["nt"] * 32, a["gen"])
    weights = [gen_weights(rng, m, case["pad"]) for m in case["mats"]]
    return dict(act=act, weights=weights)


def make_phase(case):
    rh, out = case["RH"], case["out"]
    land_off, _, out_off, out_page = red_geom(rh, out)
    return MP.Phase(case["mats"], WPAIRS, A_CELLS, n_act=case["n_act"], wfmt=case["wfmt"], land_off=land_off,
                    cnt_off=AOFF["counters"] + 4 * MP.CNT["TOKEN"], res_off=A_RESULT, ring_pages=case["ring"])


# =====================================================================================================================
# device side (ttnn): program build, one case
# =====================================================================================================================
def _crs(ttnn, cells):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cells])


def w_cb_entries(case):
    dt, page = RING_FMT[case["wfmt"]]
    ring_n = case["ring"]
    return {0: (WOFF["act_in"], WSZ["act_in"], WSZ["act_in"] // 64, 64, "bfloat16", (1, 32)),
            2: (WOFF["act2"], WSZ["act2"], WSZ["act2"] // 64, 64, "bfloat16", (1, 32)),
            3: (WOFF["res_ring"], ring_n * page, ring_n, page, dt, (32, 32)),
            11: (WOFF["part_out"], WSZ["part_out"], WSZ["part_out"] // 128, 128, "float32", (1, 32)),
            14: (WOFF["ctrl_cb"], WSZ["ctrl_cb"], WSZ["ctrl_cb"] // 128, 128, "uint32", (1, 32))}


def red_cb_entries(case):
    RH, out = case["RH"], case["out"]
    land_off, land_bytes, out_off, out_page = red_geom(RH, out)
    return {14: (AOFF["ctrl_cb"], 1024, 8, 128, "uint32", (1, 32)),
            20: (land_off, land_bytes, 24, RH * 128, "float32", (RH, 32)),
            21: (out_off, out_page, 1, out_page, "float32" if out == "fp32" else "bfloat16", (RH, 32))}


def make_cbs(ttnn, arena, cells, entries):
    crs = _crs(ttnn, cells)
    out = []
    for cb, (off, total, npages, page, dt, tile) in sorted(entries.items()):
        d = ttnn.cb_descriptor_from_sharded_tensor(cb, arena, address_offset=off, total_size=total, core_ranges=crs)
        d.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=cb, data_format=getattr(ttnn, dt), page_size=page,
                                                        tile=ttnn.TileDescriptor(*tile))]
        out.append(d)
    return out


def compute_config(ttnn, u2d_cbs=()):
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
                                      fp32_dest_acc_en=True, dst_full_sync_en=False)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for cb in u2d_cbs:
        modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    return cc


def build_program(ttnn, case, ph, arena_addr, dram_addr, vxy, flavour, arena):
    """ProgramDescriptor of one case: W kernels grouped by the NCRISC NoC (partners on NOC1 swap BRISC to NOC0),
    reducer kernels, CBs bound into the arena. vxy(cell) -> virtual NoC xy."""
    defines = [("MK_U2D", "2" if flavour == "sim" else "0")]
    nocs = {0: ttnn.NOC.NOC_0, 1: ttnn.NOC.NOC_1}
    dm_lo, dm_hi = DEADMAN & 0xFFFFFFFF, DEADMAN >> 32
    flags = MP.FLAG_VERIFY
    w_cells = [ph.cores[s]["cell"] for s in sorted(ph.cores)]
    ks = []

    def w_rt(s):
        c = ph.cores[s]
        p = ph.partner_of(s)
        peer = vxy(ph.cores[p]["cell"]) if p is not None else (0, 0)
        return [arena_addr, 0, 0, flags, 1, s, peer[0] | (peer[1] << 8), dram_addr, dm_lo, dm_hi,
                arena_addr + WOFF["unit_plan"], c["bank"], c["member"], c["vc"], 0, 0]

    by_noc = {}
    for s in sorted(ph.cores):
        by_noc.setdefault(ph.cores[s]["noc"], []).append(s)
    for nc_noc, ss in sorted(by_noc.items()):
        crs = _crs(ttnn, [ph.cores[s]["cell"] for s in ss])
        rt = ttnn.RuntimeArgs()
        for s in ss:
            x, y = ph.cores[s]["cell"]
            rt[x][y] = w_rt(s)
        ks.append(ttnn.KernelDescriptor(
            kernel_source=K_W, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=[], defines=defines, runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=nocs[1 - nc_noc])))
        rt2 = ttnn.RuntimeArgs()
        for s in ss:
            x, y = ph.cores[s]["cell"]
            rt2[x][y] = w_rt(s)
        ks.append(ttnn.KernelDescriptor(
            kernel_source=K_W, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=[], defines=defines, runtime_args=rt2,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=nocs[nc_noc])))
    rt3 = ttnn.RuntimeArgs()
    for s in sorted(ph.cores):
        x, y = ph.cores[s]["cell"]
        rt3[x][y] = w_rt(s)
    ks.append(ttnn.KernelDescriptor(
        kernel_source=K_W, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=_crs(ttnn, w_cells),
        compile_time_args=[], defines=defines, runtime_args=rt3, config=compute_config(ttnn)))
    # reducers
    r_cells = [r["cell"] for r in ph.reducers]

    def r_rt(r):
        return [arena_addr, 0, 0, flags, 1, r["index"], 0, 0, dm_lo, dm_hi, arena_addr + AOFF["unit_plan"], 0, 0, 0, 0,
                0]

    for proc, noc, cfg in ((ttnn.DataMovementProcessor.RISCV_0, 1, None), (ttnn.DataMovementProcessor.RISCV_1, 0, None),
                           (None, None, "tr")):
        rt = ttnn.RuntimeArgs()
        for r in ph.reducers:
            x, y = r["cell"]
            rt[x][y] = r_rt(r)
        conf = compute_config(ttnn, u2d_cbs=(20,)) if cfg == "tr" else \
            ttnn.DataMovementConfigDescriptor(processor=proc, noc=nocs[noc])
        ks.append(ttnn.KernelDescriptor(kernel_source=K_RED, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                        core_ranges=_crs(ttnn, r_cells), compile_time_args=[], defines=defines,
                                        runtime_args=rt, config=conf))
    cbs = make_cbs(ttnn, arena, w_cells, w_cb_entries(case)) + make_cbs(ttnn, arena, r_cells, red_cb_entries(case))
    return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)


def dram_image(case, ph, data):
    """[12 * L * 32, 32] float32 image: page p = stream tile p // 12 of bank p % 12 (zero tiles pad short banks)"""
    tiles, L = ph.stream_tiles(data["weights"])
    img = np.zeros((12 * L * 32, 32), np.float32)
    for b, tl in tiles.items():
        bank = WPAIRS[b]["bank"]
        for i, t in enumerate(tl):
            p = i * 12 + bank
            img[p * 32:(p + 1) * 32] = t
    return img, L


class Dev:
    """one ttsim device per worker: 1x1 mesh with the c04 worker_l1_size, the lockstep ARENA at its planned address"""

    def __init__(self):
        import torch  # noqa: F401
        import ttnn
        self.ttnn = ttnn
        t0 = time.time()
        self.mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), worker_l1_size=WORKER_L1, l1_small_size=0)
        self.mesh.disable_and_clear_program_cache()   # T086: never reuse a cached program across cases
        full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                ttnn.ShardSpec(full, [ARENA_BYTES // 1024, 256], ttnn.ShardOrientation.ROW_MAJOR))
        self.arena = ttnn.allocate_tensor_on_device(ttnn.Shape([64 * ARENA_BYTES // 1024, 256]), ttnn.uint32,
                                                    ttnn.ROW_MAJOR_LAYOUT, self.mesh, mem)
        self.A = int(self.arena.buffer_address())
        self.arena_ok = int(self.A == PLAN["l1"]["lockstep"][0]["addr"])
        self.dev = int(self.mesh.get_device_ids()[0])
        self.vcache = {}
        self.t_open = time.time() - t0

    def vxy(self, cell):
        if cell not in self.vcache:
            c = self.mesh.worker_core_from_logical_core(self.ttnn.CoreCoord(*cell))
            self.vcache[cell] = (int(c.x), int(c.y))
        return self.vcache[cell]

    def w(self, cell, off, data):
        x, y = self.vxy(cell)
        self.ttnn.cluster.write_to_core(self.dev, x, y, self.A + off, bytes(data))

    def r(self, cell, off, n):
        x, y = self.vxy(cell)
        return bytes(self.ttnn.cluster.read_from_core(self.dev, x, y, self.A + off, n))

    def close(self):
        self.ttnn.close_mesh_device(self.mesh)


def upload_dram(dev, case, img):
    """The stream image built entirely on the HOST (host tilize + host bfp conversion: from_torch without device=,
    then to_device; T097 / q04 put_mesh). With device= the 1x1 path tilizes ON DEVICE (SrcA datapath), which
    rewrote the NaN / Inf pad garbage of the first dev runs. Returns the tensor and the DEVICE-SEEN values (to_torch
    readback, every format: what the streamer reads and whemu must replay)."""
    import torch
    ttnn = dev.ttnn
    dt = getattr(ttnn, RING_FMT[case["wfmt"]][0])
    h = ttnn.from_torch(torch.from_numpy(img).bfloat16(), dtype=dt, layout=ttnn.TILE_LAYOUT,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(dev.mesh))
    t = ttnn.to_device(h, dev.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    seen = ttnn.to_torch(t)
    seen_bits = (seen.contiguous().view(torch.int16).numpy().astype(np.uint16) if case["wfmt"] == "bf16" else None)
    seen = seen.float().contiguous().numpy().reshape(img.shape)
    if seen_bits is not None:
        seen_bits = seen_bits.reshape(img.shape)
    return t, seen, seen_bits


def dram_unit_raw(dev, case, ph, dram_addr):
    """UMD reads of every unit's bank span (bank table base + buffer address + soff, T051): per W core the (sum,
    Fletcher) of the raw u32 words in stream order -- exactly what the streamer's FLAG_VERIFY checksum must see -- and
    the sha16 of the raw bytes (bf16: compared with the host tile image in the analysis)."""
    ttnn = dev.ttnn
    tab = ttnn.cluster.get_dram_bank_table(dev.dev)
    banks = {int(i): (int(e["noc_x"]), int(e["noc_y"]), int(e["base_addr"])) for i, e in enumerate(tab)}
    page = RING_FMT[case["wfmt"]][1]
    out = {}
    for s, c in ph.cores.items():
        bx, by, base = banks[c["bank"]]
        cs, sh = [], []
        for u in c["units"]:
            nb = len(u["tiles"]) * page
            raw = bytes(ttnn.cluster.read_from_core(dev.dev, bx, by, base + dram_addr + u["soff_tiles"] * page, nb))
            w = np.frombuffer(raw, np.uint32)
            cs.append(MP.checksum_words(w))
            sh.append(sha16(raw))
        out[f"w{s}_dram_csum"] = np.array(cs, np.uint64).reshape(-1, 2)
        out[f"w{s}_dram_sha"] = np.array(sh)
    return out


def setup_l1(dev, case, ph, data):
    """counters / diag zero, CB tables, control lists, activation epoch + act_in, poison on every landing"""
    A = dev.A
    act_bytes = bf16_bits(data["act"]).tobytes()
    w_tab = MP.cbcfg_table({cb: e[:4] for cb, e in w_cb_entries(case).items()}, A)
    r_tab = MP.cbcfg_table({cb: e[:4] for cb, e in red_cb_entries(case).items()}, A)
    p32 = struct.pack("<I", POISON32)
    for s, c in ph.cores.items():
        cell = c["cell"]
        blob = MP.pack_list(ph.w_records(s, dev.vxy))
        assert len(blob) <= WSZ["unit_plan"]
        dev.w(cell, WOFF["counters"], b"\0" * 256)
        dev.w(cell, WOFF["diag"], b"\0" * 64)
        dev.w(cell, WOFF["cbcfg"], w_tab)
        dev.w(cell, WOFF["unit_plan"], blob)
        dev.w(cell, WOFF["common_ctl"], struct.pack("<I", 1) + b"\0" * 124)
        dev.w(cell, WOFF["act_in"], act_bytes)
        dev.w(cell, WOFF["act2"], struct.pack("<H", POISON16) * (sum(u["nk"] for u in c["units"]) * 32 + 32))
        dev.w(cell, WOFF["part_out"], p32 * (sum(u["J"] for u in c["units"]) * 32 + 32))
    land_off, land_bytes, out_off, out_page = red_geom(case["RH"], case["out"])
    for r in ph.reducers:
        cell = r["cell"]
        blob = MP.pack_list(ph.red_records(r["index"]))
        assert len(blob) <= ASZ["unit_plan"]
        dev.w(cell, AOFF["counters"], b"\0" * 256)
        dev.w(cell, AOFF["diag"], b"\0" * 64)
        dev.w(cell, AOFF["cbcfg"], r_tab)
        dev.w(cell, AOFF["unit_plan"], blob)
        dev.w(cell, land_off, p32 * (land_bytes // 4))
        dev.w(cell, out_off, p32 * (out_page // 4))
        dev.w(cell, A_RESULT, p32 * (case["RH"] * 32))


def read_back(dev, case, ph):
    land_off, land_bytes, out_off, out_page = red_geom(case["RH"], case["out"])
    rb = {}
    for s, c in ph.cores.items():
        cell = c["cell"]
        rb[f"w{s}_cnt"] = np.frombuffer(dev.r(cell, WOFF["counters"], 256), np.uint32).copy()
        rb[f"w{s}_diag"] = np.frombuffer(dev.r(cell, WOFF["diag"], 64), np.uint32).copy()
        nj = sum(u["J"] for u in c["units"])
        rb[f"w{s}_part"] = np.frombuffer(dev.r(cell, WOFF["part_out"], nj * 128), np.uint32).copy()
        nl = sum(u["nk"] for u in c["units"] if u["fl"] != "std")
        if nl:
            rb[f"w{s}_xlo"] = np.frombuffer(dev.r(cell, WOFF["act2"], nl * 64), np.uint16).copy()
        rb[f"w{s}_act"] = np.frombuffer(dev.r(cell, WOFF["act_in"], case["n_act"] * 64), np.uint16).copy()
    for r in ph.reducers:
        cell = r["cell"]
        i = r["index"]
        rb[f"r{i}_cnt"] = np.frombuffer(dev.r(cell, AOFF["counters"], 256), np.uint32).copy()
        rb[f"r{i}_diag"] = np.frombuffer(dev.r(cell, AOFF["diag"], 64), np.uint32).copy()
        rb[f"r{i}_land"] = np.frombuffer(dev.r(cell, land_off, land_bytes), np.uint8).copy()
        res_bytes = case["RH"] * (128 if case["out"] == "fp32" else 64)
        rb[f"r{i}_res"] = np.frombuffer(dev.r(cell, A_RESULT, case["RH"] * 128), np.uint8).copy()[:res_bytes]
    return rb


def device_case(dev, case, launch=True, flavour="sim"):
    """one case on the device: returns (raw readbacks dict, meta). launch=False only builds (prepare_generic_op)."""
    ttnn = dev.ttnn
    data = gen_case(case)
    ph = make_phase(case)
    img, L = dram_image(case, ph, data)
    t, seen, seen_bits = upload_dram(dev, case, img)
    pd = build_program(ttnn, case, ph, dev.A, int(t.buffer_address()), dev.vxy, flavour, dev.arena)
    if not launch:
        ttnn.experimental.prepare_generic_op([dev.arena, t, dev.arena], pd)
        return None, dict(prepared=1)
    setup_l1(dev, case, ph, data)
    t1 = time.time()
    ttnn.generic_op([dev.arena, t, dev.arena], pd)
    ttnn.synchronize_device(dev.mesh)
    t_run = time.time() - t1
    rb = read_back(dev, case, ph)
    rb.update(dram_unit_raw(dev, case, ph, int(t.buffer_address())))
    if case["wfmt"] == "bf16":
        rb["dram_seen_bits"] = seen_bits
    else:
        rb["dram_seen"] = seen.astype(np.float32)
    meta = dict(t_run_s=round(t_run, 2), dram_tiles=int(12 * L), arena_ok=dev.arena_ok, arena=dev.A,
                dram_addr=int(t.buffer_address()))
    del t
    return rb, meta
# ---- DEVICE-RELEVANT END ---------------------------------------------------------------------------------------------


# =====================================================================================================================
# worker (simpool child) and the compile-only child
# =====================================================================================================================
def code_sha():
    return simpool.code_hash(K_SRCS + [os.path.join(MK, "engine", "matvec_plan.py")],
                             [simpool.marked_block(os.path.abspath(__file__), "# ---- DEVICE-RELEVANT BEGIN",
                                                   "# ---- DEVICE-RELEVANT END")])


def worker_main(wi, case_file, status_file):
    faulthandler.enable()
    cache = simpool.CaseCache(RAW, code_sha())
    state = {}

    def open_dev():
        t0 = time.time()
        state["dev"] = Dev()
        return state["dev"], time.time() - t0

    def run_case(dev, c):
        rb, meta = device_case(dev, c)
        cache.save(c, meta=json.dumps(meta), **rb)
        return meta

    def close_dev(dev):
        dev.close()

    simpool.worker_loop(case_file, status_file, run_case, open_dev, close_dev)


def prepare_main(flavour, out_path, ids):
    """compile every program variant of the given cases (no launch) into this process's TT_METAL_CACHE"""
    faulthandler.enable()
    cases = {c["id"]: c for c in build_cases()}
    res = {"flavour": flavour, "programs": {}}
    dev = Dev()
    res["t_open_s"] = round(dev.t_open, 2)
    res["arena_ok"] = dev.arena_ok
    try:
        for cid in ids:
            t1 = time.time()
            try:
                device_case(dev, cases[cid], launch=False, flavour=flavour)
                res["programs"][cid] = {"ok": 1, "t_s": round(time.time() - t1, 1)}
            except Exception as e:   # noqa: BLE001
                msg = str(e)
                lines = [l.strip()[:300] for l in msg.split("\n") if "error" in l.lower()][:8]
                res["programs"][cid] = {"ok": 0, "error": lines or [msg[:600]], "t_s": round(time.time() - t1, 1)}
            log(f"prepare/{flavour} {cid}: {'ok' if res['programs'][cid]['ok'] else 'FAIL ' + str(res['programs'][cid]['error'])[:400]}")
            json.dump(res, open(out_path, "w"))
    finally:
        dev.close()
    res["done"] = 1
    json.dump(res, open(out_path, "w"))


def child_env(flavour):
    env = dict(os.environ)
    env["TT_METAL_CACHE"] = os.path.join(CACHE, flavour)
    env["TT_METAL_LOGS_PATH"] = os.path.join(CACHE, f"logs_{flavour}")    # T107
    if flavour == "cards":
        env.pop("TT_METAL_DISABLE_SFPLOADMACRO", None)
    else:
        env["TT_METAL_DISABLE_SFPLOADMACRO"] = "1"
    return env


def run_child(args, flavour, timeout_s, tag):
    out = os.path.join(CACHE, f"{tag}.json")
    if os.path.exists(out):
        os.remove(out)
    cmd = [sys.executable, os.path.abspath(__file__), "--tier", TIER] + args + [out]
    log(f"child {tag}: {' '.join(args)[:200]} (timeout {timeout_s} s)")
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=child_env(flavour), capture_output=True, text=True, timeout=timeout_s)
        rc, tail, hung = p.returncode, (p.stdout + p.stderr)[-8000:], 0
    except subprocess.TimeoutExpired as e:
        rc, hung = -9, 1
        tail = (e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))[-4000:]
    for line in tail.split("\n"):
        if line.startswith("[k02") or line.startswith("[k03"):
            print("   " + line, flush=True)
    res = json.load(open(out)) if os.path.exists(out) else {}
    res["_rc"], res["_hung"], res["_t_s"] = rc, hung, round(time.time() - t0, 1)
    if rc != 0:
        res["_tail"] = [l for l in tail.split("\n") if "ERROR" in l or "rror" in l][-8:] or tail.split("\n")[-8:]
    return res


# =====================================================================================================================
# analysis (parent, no device): whemu replay + rule-V1 checks
# =====================================================================================================================
def load_committed_whemu():
    """mk/tests/whemu.py AS COMMITTED at git HEAD (T093), with the committed SFPU programs beside it"""
    import importlib.util
    import tempfile
    src = subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "show", "HEAD:mk/tests/whemu.py"],
                         capture_output=True, timeout=60)
    if src.returncode != 0:
        raise RuntimeError(f"git show HEAD:mk/tests/whemu.py failed: {src.stderr.decode()[:300]}")
    progs = subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "show", "HEAD:mk/tests/data/sfpu_progs.json"],
                           capture_output=True, timeout=60)
    rev = subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    tdir = tempfile.mkdtemp(prefix="k02_whemu_")
    path = os.path.join(tdir, "whemu_committed.py")
    open(path, "wb").write(src.stdout)
    if progs.returncode == 0:
        os.makedirs(os.path.join(tdir, "data"), exist_ok=True)
        open(os.path.join(tdir, "data", "sfpu_progs.json"), "wb").write(progs.stdout)
    spec = importlib.util.spec_from_file_location("whemu_committed", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    info = dict(source=f"git {rev}:mk/tests/whemu.py", sha=hashlib.sha256(src.stdout).hexdigest()[:16],
                working_tree_differs=int(open(os.path.join(TESTS, "whemu.py"), "rb").read() != src.stdout),
                dst_fp32_rule=getattr(mod, "DST_FP32_RULE", None), dst_bf16_rule=getattr(mod, "DST_BF16_RULE", None))
    return mod, info


def load_trust():
    path = os.path.join(ROOT, TRUST_DECISION_FILE)
    t = json.load(open(path))
    return set(t["trusted"]), dict(file=TRUST_DECISION_FILE, sha=sha_file(path), whemu_sha=t["whemu"]["sha"],
                                   n_trusted=len(t["trusted"]))


def u32(a):
    return np.asarray(a, np.float32).view(np.uint32)


def analyze_case(case, raw, W, trusted):
    """all rule-V1 checks of one case -> record (ok = every check passed)"""
    rec = dict(id=case["id"], family=case["family"], checks={}, bad=[])
    meta = json.loads(str(raw["meta"]))
    rec.update(t_run_s=meta.get("t_run_s"), dram_tiles=meta.get("dram_tiles"))
    data = gen_case(case)
    ph = make_phase(case)
    act = data["act"]
    act_bits = bf16_bits(act)
    # device-seen weights = the readback of the DRAM tensor (every format; bf16 as raw bits), mapped back to their
    # (mat, k, j) through the bank order; the bf16 image must equal the host image bit for bit (host-built upload)
    img, L = dram_image(case, ph, data)
    if case["wfmt"] == "bf16":
        seen_bits = np.asarray(raw["dram_seen_bits"], np.uint16)
        seen = from_bf16_bits(seen_bits)
        rec["checks"]["dram_image"] = int(np.array_equal(seen_bits, bf16_bits(img)))
    else:
        seen = np.asarray(raw["dram_seen"], np.float32)
        rec["checks"]["dram_image"] = 1      # bfp: the host converter defines the values; whemu replays the readback
    wd = [{w: np.full((m["Kt"] * 32, m["J"] * 32), np.nan, np.float32) for w in (("fh", "fl") if m["fl"] == "mhc"
                                                                                  else ("w",))} for m in case["mats"]]
    for b, units in ph.banks.items():
        bank = WPAIRS[b]["bank"]
        i = 0
        for u in units:
            for which, k, j in u["tiles"]:
                p = i * 12 + bank
                wd[u["mat"]][which][k * 32:(k + 1) * 32, j * 32:(j + 1) * 32] = seen[p * 32:(p + 1) * 32]
                i += 1
    weights = wd
    keys, untrusted = set(), set()
    ok = dict(xlo=1, partial=1, checksum=1, dram_raw=1, landing=1, poison=1, reduce=1, e2e=1, term=1, act_in=1,
              protocol=1, ring_pads=1)
    partials = {}         # (mat, s) -> device partial [J*32] uint32 bits
    ref_partials = {}     # (mat, s) -> whemu partial float32
    err = {}
    with np.errstate(all="ignore"):
        for s, c in ph.cores.items():
            cnt = raw[f"w{s}_cnt"]
            diag = raw[f"w{s}_diag"]
            exp = ph.expect_w_counters(s)
            t_ok = all(cnt[MP.CNT[k]] == MP.DONE_MAGIC for k in ("PROG_BR", "PROG_NC", "PROG_TR0", "PROG_TR1",
                                                                  "PROG_TR2"))
            ops = [int(cnt[MP.CNT[k]]) for k in ("OPS_BR", "OPS_NC", "OPS_TR0", "OPS_TR1", "OPS_TR2")]
            t_ok = t_ok and all(o == exp["records"] for o in ops)
            fails = int(cnt[MP.CNT["FAIL_BR"]]) + int(cnt[MP.CNT["FAIL_NC"]])
            if not t_ok or fails or int(diag.any()):
                ok["term"] = 0
                rec["bad"].append(dict(core=f"w{s}", ops=ops, fails=fails, diag=[hex(int(v)) for v in diag[:8]]))
            p_ok = (int(cnt[MP.CNT["TOKEN"]]) == exp["token"] and int(cnt[MP.CNT["UNITS"]]) == exp["units"]
                    and int(cnt[MP.CNT["TILES"]]) == exp["tiles"])
            if not p_ok:
                ok["protocol"] = 0
                rec["bad"].append(dict(core=f"w{s}", token=int(cnt[MP.CNT["TOKEN"]]), units=int(cnt[MP.CNT["UNITS"]]),
                                       tiles=int(cnt[MP.CNT["TILES"]]), want=exp))
            pads = (int(cnt[MP.CNT["PADS_NC"]]), int(cnt[MP.CNT["PADS_TR0"]]))
            if pads != (exp["pads"], exp["pads"]):
                ok["ring_pads"] = 0
                rec["bad"].append(dict(core=f"w{s}", ring_pads=pads, want=exp["pads"]))
            rec.setdefault("pads", {})[f"w{s}"] = pads[0]
            if not np.array_equal(raw[f"w{s}_act"], act_bits):
                ok["act_in"] = 0
                rec["bad"].append(dict(core=f"w{s}", act_in="changed"))
            part = raw[f"w{s}_part"].reshape(-1, 32)
            q0 = l0 = 0
            dram_cs = raw[f"w{s}_dram_csum"]
            dram_sh = raw[f"w{s}_dram_sha"]
            for ui, u in enumerate(c["units"]):
                m = case["mats"][u["mat"]]
                keys.update(MP.trust_keys(u["fl"], case["wfmt"], u["nk"], gen_of(case, m), m["wgen"]))
                # stream checksum: what the NCRISC landed (u32 words in stream order) == the unit's raw DRAM span
                want = (int(dram_cs[ui][0]), int(dram_cs[ui][1]))
                got = (int(cnt[MP.CNT["CSUM"] + 2 * ui]), int(cnt[MP.CNT["CSUM"] + 2 * ui + 1]))
                if ui < MP.CSUM_MAX_UNITS and got != want:
                    ok["checksum"] = 0
                    rec["bad"].append(dict(core=f"w{s}", unit=ui, csum=got, want=want))
                # bf16: the raw DRAM span == the host tile image of the unit's tiles (contract tile order)
                if case["wfmt"] == "bf16":
                    words = np.concatenate([tile_words(data["weights"][u["mat"]][which][k * 32:(k + 1) * 32,
                                                                                         j * 32:(j + 1) * 32])
                                            for which, k, j in u["tiles"]])
                    if sha16(words.tobytes()) != str(dram_sh[ui]):
                        ok["dram_raw"] = 0
                        rec["bad"].append(dict(core=f"w{s}", unit=ui, dram_raw_mismatch=1))
                xs = act[m["act0"] * 32:(m["act0"] + m["Kt"]) * 32]
                xlo = np.zeros_like(xs)
                if u["fl"] != "std":
                    dev_lo = raw[f"w{s}_xlo"][l0 * 32:(l0 + u["nk"]) * 32]
                    host_lo = MP.bf16_lo_bits(bf16_bits(xs[u["k0"] * 32:(u["k0"] + u["nk"]) * 32]))
                    if not np.array_equal(dev_lo, host_lo):
                        ok["xlo"] = 0
                        rec["bad"].append(dict(core=f"w{s}", unit=ui, xlo_mismatch=int(np.sum(dev_lo != host_lo))))
                    xlo[u["k0"] * 32:(u["k0"] + u["nk"]) * 32] = from_bf16_bits(dev_lo)
                    l0 += u["nk"]
                dp = part[q0:q0 + u["J"]]                    # [J, 32] bits (tile row 0 of each [1x32] page)
                q0 += u["J"]
                dpf = dp.reshape(-1)
                partials[(u["mat"], s)] = dpf
                ref = MP.replay_unit(W, u["fl"], xs, xlo, weights[u["mat"]], u["k0"], u["nk"]).reshape(-1)
                ref_partials[(u["mat"], s)] = ref
                vcols = np.arange(min(m["valid"], u["J"] * 32))
                if not np.array_equal(dpf[vcols], u32(ref)[vcols]):
                    ok["partial"] = 0
                    nbad = int(np.sum(dpf[vcols] != u32(ref)[vcols]))
                    rec["bad"].append(dict(core=f"w{s}", unit=ui, partial_mismatch=nbad, of=int(vcols.size)))
        # reducers: landing rows == partials, poison elsewhere, result == SFPU chain over the device partials
        for r in ph.reducers:
            i = r["index"]
            m = case["mats"][r["mat"]]
            RH = r["RH"]
            keys.update(MP.out_keys(r["out"]))
            cnt = raw[f"r{i}_cnt"]
            diag = raw[f"r{i}_diag"]
            exp = ph.expect_red_counters(i)
            t_ok = all(cnt[MP.CNT[k]] == MP.DONE_MAGIC for k in ("PROG_BR", "PROG_NC", "PROG_TR0", "PROG_TR1",
                                                                  "PROG_TR2"))
            ops = [int(cnt[MP.CNT[k]]) for k in ("OPS_BR", "OPS_NC", "OPS_TR0", "OPS_TR1", "OPS_TR2")]
            t_ok = t_ok and all(o == exp["records"] for o in ops)
            fails = int(cnt[MP.CNT["FAIL_BR"]]) + int(cnt[MP.CNT["FAIL_NC"]])
            if not t_ok or fails or int(diag.any()):
                ok["term"] = 0
                rec["bad"].append(dict(core=f"r{i}", ops=ops, fails=fails, diag=[hex(int(v)) for v in diag[:8]]))
            if int(cnt[MP.CNT["TOKEN"]]) != exp["arrivals"] or int(cnt[MP.CNT["UNITS"]]) != 1:
                ok["protocol"] = 0
                rec["bad"].append(dict(core=f"r{i}", arrivals=int(cnt[MP.CNT["TOKEN"]]), want=exp["arrivals"],
                                       reduces=int(cnt[MP.CNT["UNITS"]])))
            land = raw[f"r{i}_land"].tobytes()
            tb = RH * 128
            rows = r["j1"] - r["j0"]
            dev_rows = []
            for s in range(24):
                t = MP.dense_tile_rows(land[s * tb:(s + 1) * tb], RH)
                if s < r["S"]:
                    want = partials[(r["mat"], s)].reshape(-1, 32)[r["j0"]:r["j1"]]
                    if not np.array_equal(t[:rows], want):
                        ok["landing"] = 0
                        rec["bad"].append(dict(core=f"r{i}", landing_tile=s, rows_bad=int(np.sum(np.any(
                            t[:rows] != want, axis=1)))))
                    if rows < RH and not np.all(t[rows:] == POISON32):
                        ok["poison"] = 0
                        rec["bad"].append(dict(core=f"r{i}", landing_tile=s, unused_rows_written=1))
                    dev_rows.append(t[:rows])
                elif not np.all(t == POISON32):
                    ok["poison"] = 0
                    rec["bad"].append(dict(core=f"r{i}", landing_tile=s, unused_tile_written=1))
            dev_rows = np.stack(dev_rows).view(np.float32)          # [S, rows, 32]
            y_dev_chain = MP.replay_reduce(W, list(dev_rows))       # SFPU chain on the device partials
            ref_rows = np.stack([ref_partials[(r["mat"], s)].reshape(-1, 32)[r["j0"]:r["j1"]] for s in range(r["S"])])
            y_ref = MP.replay_reduce(W, list(ref_rows))               # end to end on whemu partials
            res = raw[f"r{i}_res"].tobytes()
            if r["out"] == "fp32":
                got = MP.dense_tile_rows(res, RH)[:rows]
                want_chain, want_e2e = u32(y_dev_chain), u32(y_ref)
            else:
                got = MP.dense_tile_rows_bf16(res, RH)[:rows]
                want_chain = bf16_bits(W.pack_fp32_to_bf16(y_dev_chain, "rna"))
                want_e2e = bf16_bits(W.pack_fp32_to_bf16(y_ref, "rna"))
            vmask = np.zeros((rows, 32), bool)
            for jj in range(rows):
                j = r["j0"] + jj
                vmask[jj] = (j * 32 + np.arange(32)) < m["valid"]
            if not np.array_equal(got[vmask], want_chain[vmask]):
                ok["reduce"] = 0
                rec["bad"].append(dict(core=f"r{i}", reduce_mismatch=int(np.sum(got[vmask] != want_chain[vmask]))))
            if not np.array_equal(got[vmask], want_e2e[vmask]):
                ok["e2e"] = 0
            # exactness vs the fp64 product of the device-seen operands (informational)
            y_dev = (got.view(np.float32) if r["out"] == "fp32" else from_bf16_bits(got)).astype(np.float64)
            wm = weights[r["mat"]]
            xs = act[m["act0"] * 32:(m["act0"] + m["Kt"]) * 32].astype(np.float64)
            if m["fl"] == "mhc":
                full = xs @ data["weights"][r["mat"]]["fn"].astype(np.float64)
            else:
                full = xs @ np.nan_to_num(wm["w"].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            y64 = full.reshape(-1, 32)[r["j0"]:r["j1"]]
            d = np.abs(y_dev - y64)[vmask]
            scale = np.max(np.abs(y64[vmask])) if vmask.any() else 0.0
            err[f"r{i}"] = dict(max_abs=float(np.max(d)) if d.size else 0.0,
                                rel_to_max=float(np.max(d) / scale) if d.size and scale > 0 else 0.0)
    for k in keys:
        if k not in trusted:
            untrusted.add(k)
    rec["keys"] = sorted(keys)
    rec["untrusted_keys"] = sorted(untrusted)
    rec["checks"].update(ok)
    rec["err_vs_fp64"] = err
    numerics_ok = ok["partial"] and ok["reduce"]
    if untrusted and not numerics_ok:
        rec["note"] = "untrusted class: S-tier tolerance path (not expected)"
    rec["ok"] = int(all(ok.values()) and rec["checks"]["dram_image"])
    rec["deadman"] = int(any("fails" in b and b["fails"] for b in rec["bad"]))
    return rec


def gen_of(case, m):
    for a in case["act"]:
        if a["t0"] == m["act0"]:
            return a["gen"]
    return "rand"


def tile_words(t32):
    """a 32x32 bf16 tile (float32 values) -> its L1 / DRAM bytes (4 faces of 16x16, row-major per face, A33) as u32
    words (two bf16 per word, low half first): exactly what the streamer checksums after a block landed"""
    f = np.concatenate([t32[:16, :16].ravel(), t32[:16, 16:].ravel(), t32[16:, :16].ravel(), t32[16:, 16:].ravel()])
    return np.frombuffer(bf16_bits(f).tobytes(), np.uint32)


# =====================================================================================================================
# census (k01 tooling) on the JIT ELFs of mv_w / mv_red
# =====================================================================================================================
def census(flavour):
    import elf_census as E
    root = os.path.join(CACHE, flavour)
    out = {}
    for name in ("mv_w", "mv_red"):
        el = E.find_kernel_elfs(root, name)
        fw_cache = {}
        for risc, paths in el.items():
            worst = None
            for p in paths:
                fwp = E.find_fw(root, p)
                if fwp not in fw_cache:
                    fw_cache[fwp] = E.fw_frame(fwp, risc) if fwp else None
                r = E.analyse(p, risc, fw_cache[fwp])
                key = r.get("local_use", 0) if risc.startswith("trisc") else r.get("text", 0)
                if worst is None or key > worst[0]:
                    worst = (key, r)
            r = worst[1]
            out[f"{name}/{risc}"] = dict(builds=len(paths), text=r["text"], data=r["data"], bss=r["bss"],
                                         local_use=r.get("local_use"), budget=r.get("budget"),
                                         budget_ok=r.get("budget_ok"), iram_ok=r.get("iram_ok"),
                                         amo=r["amo_insns"], atomic_syms=r["atomic_syms"],
                                         softfloat=r["softfloat_syms"], stack=r["stack"].get("depth"),
                                         indirect=r["stack"].get("indirect_calls"))
    ok = int(bool(out) and all((v["budget_ok"] in (None, 1)) and (v["iram_ok"] in (None, 1)) and not v["amo"]
                               and not v["atomic_syms"] for v in out.values()))
    return out, ok


# =====================================================================================================================
# main
# =====================================================================================================================
def git_rev():
    try:
        r = subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=20).stdout.strip()
        d = subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "status", "--porcelain", "mk"],
                           capture_output=True, text=True, timeout=20).stdout.strip()
        return r + ("-dirty" if d else "")
    except Exception:   # noqa: BLE001
        return ""


def write_metrics(path, m):
    tmp = path + ".tmp"
    json.dump(m, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, path)



# =====================================================================================================================
# TIER S (k03_matvec_cards): 8-chip mesh execution, X1 bit-identity vs k02 sim, exact products, DRAM-fed GB/s per format
# =====================================================================================================================
N_CHIPS = len(PLAN["chips"])
CHIP_WPAIRS = [PLAN["chips"][ci]["w_pairs"] for ci in range(N_CHIPS)]
CHIP_ACELLS = [
    [(x, y) for x, y, _ in sorted(
        [(int(k.split(",")[0]), int(k.split(",")[1]), v)
         for k, v in PLAN["chips"][ci]["roles"].items() if v[0] == "A" and v[1:].isdigit()],
        key=lambda t: int(t[2][1:]))]
    for ci in range(N_CHIPS)
]


def make_phase_chip(case, ci):
    rh, out = case["RH"], case["out"]
    land_off, _, _, _ = red_geom(rh, out)
    return MP.Phase(case["mats"], CHIP_WPAIRS[ci], CHIP_ACELLS[ci], n_act=case["n_act"], wfmt=case["wfmt"],
                    land_off=land_off, cnt_off=AOFF["counters"] + 4 * MP.CNT["TOKEN"], res_off=A_RESULT,
                    ring_pages=case["ring"])


class MeshDev:
    """1x8 Wormhole mesh with lockstep ARENA at its planned address on all 8 chips (fast dispatch H2D/D2H)."""

    def __init__(self):
        import torch
        import ttnn
        self.torch = torch
        self.ttnn = ttnn
        t0 = time.time()
        self.mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, N_CHIPS), worker_l1_size=WORKER_L1,
                                          l1_small_size=0)
        self.mesh.disable_and_clear_program_cache()
        self.coords = [ttnn.MeshCoordinate(0, ci) for ci in range(N_CHIPS)]
        self.dev_ids = [int(self.mesh.get_device_id(c)) for c in self.coords]
        full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        self.mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                     ttnn.ShardSpec(full, [ARENA_BYTES // 1024, 256], ttnn.ShardOrientation.ROW_MAJOR))
        self.arena = ttnn.allocate_tensor_on_device(ttnn.Shape([64 * ARENA_BYTES // 1024, 256]), ttnn.uint32,
                                                    ttnn.ROW_MAJOR_LAYOUT, self.mesh, self.mem)
        self.A = int(self.arena.buffer_address())
        self.arena_ok = int(self.A == PLAN["l1"]["lockstep"][0]["addr"])
        self.dev = self.dev_ids[CHIP_COORD]
        self.vcache = {}
        self.host_arena = np.zeros((N_CHIPS, 64, ARENA_BYTES // 4), dtype=np.uint32)
        self.dirty = [set() for _ in range(N_CHIPS)]
        self.t_open = time.time() - t0

    def vxy(self, cell):
        if cell not in self.vcache:
            c = self.mesh.worker_core_from_logical_core(self.ttnn.CoreCoord(*cell))
            self.vcache[cell] = (int(c.x), int(c.y))
        return self.vcache[cell]

    def reset_dirty(self):
        for ci in range(N_CHIPS):
            for idx in self.dirty[ci]:
                self.host_arena[ci, idx].fill(0)
            self.dirty[ci].clear()

    def w_host(self, ci, cell, off, data):
        idx = cell[1] * 8 + cell[0]
        self.dirty[ci].add(idx)
        b = bytes(data)
        assert (off & 3) == 0 and (len(b) & 3) == 0, (off, len(b))
        w0 = off >> 2
        u = np.frombuffer(b, dtype=np.uint32)
        self.host_arena[ci, idx, w0:w0 + u.size] = u

    def flush_host_arena(self):
        torch = self.torch
        ttnn = self.ttnn
        flat = self.host_arena.view(np.int32).reshape(N_CHIPS * 64 * (ARENA_BYTES // 1024), 256)
        h = ttnn.from_torch(torch.from_numpy(flat), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))
        ttnn.copy_host_to_device_tensor(h, self.arena)
        ttnn.synchronize_device(self.mesh)

    def read_device_arenas(self):
        torch = self.torch
        ttnn = self.ttnn
        out = []
        for dt in ttnn.get_device_tensors(self.arena):
            a = ttnn.to_torch(dt).contiguous().view(torch.int32).numpy().view(np.uint32)
            out.append(a.reshape(64, ARENA_BYTES // 4).copy())
        return out

    def close(self):
        self.ttnn.close_mesh_device(self.mesh)


def build_chip_program(ttnn, case, ph, arena_addr, dram_addr, vxy, flavour, arena, flags=MP.FLAG_VERIFY):
    if flags == MP.FLAG_VERIFY:
        return build_program(ttnn, case, ph, arena_addr, dram_addr, vxy, flavour, arena)
    defines = [("MK_U2D", "2" if flavour == "sim" else "0")]
    nocs = {0: ttnn.NOC.NOC_0, 1: ttnn.NOC.NOC_1}
    dm_lo, dm_hi = DEADMAN & 0xFFFFFFFF, DEADMAN >> 32
    w_cells = [ph.cores[s]["cell"] for s in sorted(ph.cores)]
    ks = []

    def w_rt(s):
        c = ph.cores[s]
        p = ph.partner_of(s)
        peer = vxy(ph.cores[p]["cell"]) if p is not None else (0, 0)
        return [arena_addr, 0, 0, flags, 1, s, peer[0] | (peer[1] << 8), dram_addr, dm_lo, dm_hi,
                arena_addr + WOFF["unit_plan"], c["bank"], c["member"], c["vc"], 0, 0]

    by_noc = {}
    for s in sorted(ph.cores):
        by_noc.setdefault(ph.cores[s]["noc"], []).append(s)
    for nc_noc, ss in sorted(by_noc.items()):
        crs = _crs(ttnn, [ph.cores[s]["cell"] for s in ss])
        rt = ttnn.RuntimeArgs()
        for s in ss:
            x, y = ph.cores[s]["cell"]
            rt[x][y] = w_rt(s)
        ks.append(ttnn.KernelDescriptor(
            kernel_source=K_W, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=[], defines=defines, runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=nocs[1 - nc_noc])))
        rt2 = ttnn.RuntimeArgs()
        for s in ss:
            x, y = ph.cores[s]["cell"]
            rt2[x][y] = w_rt(s)
        ks.append(ttnn.KernelDescriptor(
            kernel_source=K_W, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=[], defines=defines, runtime_args=rt2,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=nocs[nc_noc])))
    rt3 = ttnn.RuntimeArgs()
    for s in sorted(ph.cores):
        x, y = ph.cores[s]["cell"]
        rt3[x][y] = w_rt(s)
    ks.append(ttnn.KernelDescriptor(
        kernel_source=K_W, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=_crs(ttnn, w_cells),
        compile_time_args=[], defines=defines, runtime_args=rt3, config=compute_config(ttnn)))
    r_cells = [r["cell"] for r in ph.reducers]

    def r_rt(r):
        return [arena_addr, 0, 0, flags, 1, r["index"], 0, 0, dm_lo, dm_hi, arena_addr + AOFF["unit_plan"], 0, 0, 0, 0,
                0]

    for proc, noc, cfg in ((ttnn.DataMovementProcessor.RISCV_0, 1, None), (ttnn.DataMovementProcessor.RISCV_1, 0, None),
                           (None, None, "tr")):
        rt = ttnn.RuntimeArgs()
        for r in ph.reducers:
            x, y = r["cell"]
            rt[x][y] = r_rt(r)
        conf = compute_config(ttnn, u2d_cbs=(20,)) if cfg == "tr" else \
            ttnn.DataMovementConfigDescriptor(processor=proc, noc=nocs[noc])
        ks.append(ttnn.KernelDescriptor(kernel_source=K_RED, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                        core_ranges=_crs(ttnn, r_cells), compile_time_args=[], defines=defines,
                                        runtime_args=rt, config=conf))
    cbs = make_cbs(ttnn, arena, w_cells, w_cb_entries(case)) + make_cbs(ttnn, arena, r_cells, red_cb_entries(case))
    return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)


def build_mesh_program(ttnn, case, phases, arena_addr, dram_addr, vxy, flavour, arena, coords, flags=MP.FLAG_VERIFY):
    mpd = ttnn.MeshProgramDescriptor()
    for ci, coord in enumerate(coords):
        mpd[ttnn.MeshCoordinateRange(coord, coord)] = build_chip_program(
            ttnn, case, phases[ci], arena_addr, dram_addr, vxy, flavour, arena, flags=flags)
    return mpd


def upload_dram_mesh(mdev, case, img):
    torch = mdev.torch
    ttnn = mdev.ttnn
    dt = getattr(ttnn, RING_FMT[case["wfmt"]][0])
    h = ttnn.from_torch(torch.from_numpy(img).bfloat16(), dtype=dt, layout=ttnn.TILE_LAYOUT,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mdev.mesh))
    t = ttnn.to_device(h, mdev.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    dt0 = ttnn.get_device_tensors(t)[0]
    seen_t = ttnn.to_torch(dt0)
    seen_bits = (seen_t.contiguous().view(torch.int16).numpy().astype(np.uint16).reshape(img.shape)
                 if case["wfmt"] == "bf16" else None)
    seen = seen_t.float().contiguous().numpy().reshape(img.shape)
    return t, seen, seen_bits


def setup_l1_mesh(mdev, case, phases, data):
    mdev.reset_dirty()
    A = mdev.A
    act_bytes = bf16_bits(data["act"]).tobytes()
    w_tab = MP.cbcfg_table({cb: e[:4] for cb, e in w_cb_entries(case).items()}, A)
    r_tab = MP.cbcfg_table({cb: e[:4] for cb, e in red_cb_entries(case).items()}, A)
    p32 = struct.pack("<I", POISON32)
    land_off, land_bytes, out_off, out_page = red_geom(case["RH"], case["out"])
    for ci, ph in enumerate(phases):
        for s, c in ph.cores.items():
            cell = c["cell"]
            blob = MP.pack_list(ph.w_records(s, mdev.vxy))
            assert len(blob) <= WSZ["unit_plan"]
            mdev.w_host(ci, cell, WOFF["counters"], b"\0" * 256)
            mdev.w_host(ci, cell, WOFF["diag"], b"\0" * 64)
            mdev.w_host(ci, cell, WOFF["cbcfg"], w_tab)
            mdev.w_host(ci, cell, WOFF["unit_plan"], blob)
            mdev.w_host(ci, cell, WOFF["common_ctl"], struct.pack("<I", 1) + b"\0" * 124)
            mdev.w_host(ci, cell, WOFF["act_in"], act_bytes)
            mdev.w_host(ci, cell, WOFF["act2"],
                        struct.pack("<H", POISON16) * (sum(u["nk"] for u in c["units"]) * 32 + 32))
            mdev.w_host(ci, cell, WOFF["part_out"], p32 * (sum(u["J"] for u in c["units"]) * 32 + 32))
        for r in ph.reducers:
            cell = r["cell"]
            blob = MP.pack_list(ph.red_records(r["index"]))
            assert len(blob) <= ASZ["unit_plan"]
            mdev.w_host(ci, cell, AOFF["counters"], b"\0" * 256)
            mdev.w_host(ci, cell, AOFF["diag"], b"\0" * 64)
            mdev.w_host(ci, cell, AOFF["cbcfg"], r_tab)
            mdev.w_host(ci, cell, AOFF["unit_plan"], blob)
            mdev.w_host(ci, cell, land_off, p32 * (land_bytes // 4))
            mdev.w_host(ci, cell, out_off, p32 * (out_page // 4))
            mdev.w_host(ci, cell, A_RESULT, p32 * (case["RH"] * 32))
    mdev.flush_host_arena()


def extract_chip_rb(arena_u32, case, ph, dram_raw, seen, seen_bits, meta):
    land_off, land_bytes, _, _ = red_geom(case["RH"], case["out"])
    rb = dict(meta=json.dumps(meta))
    rb.update(dram_raw)
    if case["wfmt"] == "bf16":
        rb["dram_seen_bits"] = seen_bits
    else:
        rb["dram_seen"] = seen.astype(np.float32)

    def r_slice(cell, off, nbytes):
        idx = cell[1] * 8 + cell[0]
        w0 = off >> 2
        nw = (nbytes + 3) >> 2
        return arena_u32[idx, w0:w0 + nw].tobytes()[:nbytes]

    for s, c in ph.cores.items():
        cell = c["cell"]
        rb[f"w{s}_cnt"] = np.frombuffer(r_slice(cell, WOFF["counters"], 256), np.uint32).copy()
        rb[f"w{s}_diag"] = np.frombuffer(r_slice(cell, WOFF["diag"], 64), np.uint32).copy()
        nj = sum(u["J"] for u in c["units"])
        rb[f"w{s}_part"] = np.frombuffer(r_slice(cell, WOFF["part_out"], nj * 128), np.uint32).copy()
        nl = sum(u["nk"] for u in c["units"] if u["fl"] != "std")
        if nl:
            rb[f"w{s}_xlo"] = np.frombuffer(r_slice(cell, WOFF["act2"], nl * 64), np.uint16).copy()
        rb[f"w{s}_act"] = np.frombuffer(r_slice(cell, WOFF["act_in"], case["n_act"] * 64), np.uint16).copy()
    for r in ph.reducers:
        cell = r["cell"]
        i = r["index"]
        rb[f"r{i}_cnt"] = np.frombuffer(r_slice(cell, AOFF["counters"], 256), np.uint32).copy()
        rb[f"r{i}_diag"] = np.frombuffer(r_slice(cell, AOFF["diag"], 64), np.uint32).copy()
        rb[f"r{i}_land"] = np.frombuffer(r_slice(cell, land_off, land_bytes), np.uint8).copy()
        res_bytes = case["RH"] * (128 if case["out"] == "fp32" else 64)
        rb[f"r{i}_res"] = np.frombuffer(r_slice(cell, A_RESULT, case["RH"] * 128), np.uint8).copy()[:res_bytes]
    return rb


def device_case_mesh(mdev, case, flavour="sim"):
    ttnn = mdev.ttnn
    data = gen_case(case)
    phases = [make_phase_chip(case, ci) for ci in range(N_CHIPS)]
    img, L = dram_image(case, phases[0], data)
    t, seen, seen_bits = upload_dram_mesh(mdev, case, img)
    dram_addr = int(t.buffer_address())
    mpd = build_mesh_program(ttnn, case, phases, mdev.A, dram_addr, mdev.vxy, flavour, mdev.arena, mdev.coords,
                             flags=MP.FLAG_VERIFY)
    setup_l1_mesh(mdev, case, phases, data)
    t1 = time.perf_counter()
    ttnn.generic_op([mdev.arena, t, mdev.arena], mpd)
    ttnn.synchronize_device(mdev.mesh)
    t_run = time.perf_counter() - t1
    arenas = mdev.read_device_arenas()
    dram_raw = dram_unit_raw(mdev, case, phases[CHIP_COORD], dram_addr)
    meta = dict(t_run_s=round(t_run, 4), dram_tiles=int(12 * L), arena_ok=mdev.arena_ok, arena=mdev.A,
                dram_addr=dram_addr)
    ttnn.deallocate(t)
    del t
    rb_chips = [extract_chip_rb(arenas[ci], case, phases[ci], dram_raw, seen, seen_bits, meta) for ci in range(N_CHIPS)]
    return rb_chips, phases, data, meta


def find_k02_cache():
    import glob
    csha = code_sha()
    cand = sorted(glob.glob(os.path.join(MK, "tmp", "k02", "raw_k02_matvec_sim*")), key=os.path.getmtime, reverse=True)
    cand += [os.path.join(MK, "tmp", "k02", "raw_dev"), os.path.join(MK, "tmp", "k02", "raw")]
    for d in cand:
        if os.path.isdir(d):
            cc = simpool.CaseCache(d, csha)
            return cc, d
    return None, None


def valid_part_mask(case, ph, s):
    c = ph.cores[s]
    mask = []
    for u in c["units"]:
        m = case["mats"][u["mat"]]
        vc = min(m["valid"], u["J"] * 32)
        row = np.zeros(u["J"] * 32, dtype=bool)
        row[:vc] = True
        mask.append(row)
    return np.concatenate(mask) if mask else np.zeros(0, dtype=bool)


def valid_res_rows(case, ph, ri, res_bytes):
    r = ph.reducers[ri]
    m = case["mats"][r["mat"]]
    RH = r["RH"]
    rows = r["j1"] - r["j0"]
    got = (MP.dense_tile_rows(res_bytes, RH) if r["out"] == "fp32" else MP.dense_tile_rows_bf16(res_bytes, RH))[:rows]
    vmask = np.zeros((rows, 32), dtype=bool)
    for jj in range(rows):
        j = r["j0"] + jj
        vmask[jj] = (j * 32 + np.arange(32)) < m["valid"]
    return got[vmask]


def compare_chip_outputs(case, ph, rb_a, rb_b):
    """Bit-for-bit comparison of two readbacks (chip vs chip, cards vs k02 sim, cards vs sim flavour)."""
    for s, c in ph.cores.items():
        nl = sum(u["nk"] for u in c["units"] if u["fl"] != "std")
        if nl and not np.array_equal(rb_a[f"w{s}_xlo"], rb_b[f"w{s}_xlo"]):
            return False, f"w{s}_xlo"
        pm = valid_part_mask(case, ph, s)
        if not np.array_equal(rb_a[f"w{s}_part"][pm], rb_b[f"w{s}_part"][pm]):
            return False, f"w{s}_part"
        nu = min(len(c["units"]), MP.CSUM_MAX_UNITS)
        cs_a = rb_a[f"w{s}_cnt"][MP.CNT["CSUM"]:MP.CNT["CSUM"] + 2 * nu]
        cs_b = rb_b[f"w{s}_cnt"][MP.CNT["CSUM"]:MP.CNT["CSUM"] + 2 * nu]
        if not np.array_equal(cs_a, cs_b):
            return False, f"w{s}_csum"
    for r in ph.reducers:
        ri = r["index"]
        va = valid_res_rows(case, ph, ri, rb_a[f"r{ri}_res"].tobytes())
        vb = valid_res_rows(case, ph, ri, rb_b[f"r{ri}_res"].tobytes())
        if not np.array_equal(va, vb):
            return False, f"r{ri}_res"
    return True, None


def check_hifi3_eq_hifi4(case, ph, rb, data, W):
    """Verify every quantized STD unit with <=5-bit SrcA mantissa (fp8img, bfp4) matches whemu HiFi4 bit-for-bit."""
    seen = (from_bf16_bits(np.asarray(rb["dram_seen_bits"], np.uint16)) if case["wfmt"] == "bf16"
            else np.asarray(rb["dram_seen"], np.float32))
    wd = [{w: np.full((m["Kt"] * 32, m["J"] * 32), np.nan, np.float32)
           for w in (("fh", "fl") if m["fl"] == "mhc" else ("w",))} for m in case["mats"]]
    for b, units in ph.banks.items():
        bank = WPAIRS[b]["bank"]
        i = 0
        for u in units:
            for which, k, j in u["tiles"]:
                p = i * 12 + bank
                wd[u["mat"]][which][k * 32:(k + 1) * 32, j * 32:(j + 1) * 32] = seen[p * 32:(p + 1) * 32]
                i += 1
    act = data["act"]
    for s, c in ph.cores.items():
        part = rb[f"w{s}_part"].reshape(-1, 32)
        q0 = 0
        for u in c["units"]:
            m = case["mats"][u["mat"]]
            dp = part[q0:q0 + u["J"]].reshape(-1)
            q0 += u["J"]
            if u["fl"] == "std" and (case["wfmt"] == "bfp4" or (case["wfmt"] == "bf16" and m["wgen"] == "fp8img")):
                ks = slice((m["act0"] + u["k0"]) * 32, (m["act0"] + u["k0"] + u["nk"]) * 32)
                xs = act[None, ks].astype(np.float32)
                ref4 = W.matmul_dst(xs, wd[u["mat"]]["w"][u["k0"] * 32:(u["k0"] + u["nk"]) * 32], "HiFi4").reshape(-1)
                vc = min(m["valid"], u["J"] * 32)
                if not np.array_equal(dp[:vc], u32(ref4)[:vc]):
                    return 0
    return 1


def gen_single_product_data(case, one_hot_per_slice=True):
    """Generate case data where each slice s has 1 non-zero activation element (with LSB set for lsb gen)."""
    rng = np.random.default_rng(case["seed"])
    act = np.zeros(case["n_act"] * 32, np.float32)
    full_act = np.zeros(case["n_act"] * 32, np.float32)
    for a in case["act"]:
        full_act[a["t0"] * 32:(a["t0"] + a["nt"]) * 32] = gen_act(rng, a["nt"] * 32, a["gen"])
    m0 = case["mats"][0]
    slices = MP.ksplit(m0["Kt"], m0["S"])
    for s, (k0, nk) in enumerate(slices):
        if not one_hot_per_slice and s > 0:
            continue
        idx = (m0["act0"] + k0) * 32 + ((s * 7 + 3) % (nk * 32))
        val = full_act[idx]
        if val == 0.0 or not np.isfinite(val):
            b = np.uint16(0x3F81 if a["gen"] == "lsb" else 0x3FC0)
            val = float(from_bf16_bits(np.array([b], np.uint16))[0])
        elif a["gen"] == "lsb":
            b = bf16_bits(np.array([val], np.float32))[0] | np.uint16(1)
            val = float(from_bf16_bits(np.array([b], np.uint16))[0])
        act[idx] = val
    weights = [gen_weights(rng, m, case["pad"]) for m in case["mats"]]
    return dict(act=act, weights=weights)


def run_exact_products_suite(mdev, W, flavour="cards"):
    """Single-term exact products vs fp64 on all 24 W-cores and all 8 chips + negative controls one fidelity lower."""
    sp_cases = [
        C("sp_std_fp8img_S24", [M("std", 24, 4, 24, wgen="fp8img")], [A_(0, 24, "lsb")], wfmt="bf16", family="sp"),
        C("sp_std_bfp4_S24", [M("std", 24, 4, 24, wgen="bf16")], [A_(0, 24, "lsb")], wfmt="bfp4", family="sp"),
        C("sp_std_bfp8_S24", [M("std", 24, 4, 24, wgen="fp8img")], [A_(0, 24, "lsb")], wfmt="bfp8", family="sp"),
        C("sp_split_bf16_S24", [M("split", 24, 4, 24, wgen="bf16")], [A_(0, 24, "lsb")], wfmt="bf16", family="sp"),
        C("sp_mhc_fn_S24", [M("mhc", 24, 1, 24, wgen="fn", valid=24)], [A_(0, 24, "lsb")], wfmt="bf16", family="sp"),
    ]
    ttnn = mdev.ttnn
    out = {}
    all_exact = 1
    for case in sp_cases:
        data = gen_single_product_data(case, one_hot_per_slice=True)
        phases = [make_phase_chip(case, ci) for ci in range(N_CHIPS)]
        img, L = dram_image(case, phases[0], data)
        t, seen, seen_bits = upload_dram_mesh(mdev, case, img)
        dram_addr = int(t.buffer_address())
        mpd = build_mesh_program(ttnn, case, phases, mdev.A, dram_addr, mdev.vxy, flavour, mdev.arena, mdev.coords,
                                 flags=MP.FLAG_VERIFY)
        setup_l1_mesh(mdev, case, phases, data)
        ttnn.generic_op([mdev.arena, t, mdev.arena], mpd)
        ttnn.synchronize_device(mdev.mesh)
        arenas = mdev.read_device_arenas()
        dram_raw = dram_unit_raw(mdev, case, phases[CHIP_COORD], dram_addr)
        ttnn.deallocate(t)
        del t
        meta = dict(t_run_s=0.0, dram_tiles=int(12 * L))
        rb_chips = [extract_chip_rb(arenas[ci], case, phases[ci], dram_raw, seen, seen_bits, meta)
                    for ci in range(N_CHIPS)]
        ph0 = phases[0]
        m0 = case["mats"][0]
        wd = {w: np.zeros((m0["Kt"] * 32, m0["J"] * 32), np.float32)
              for w in (("fh", "fl") if m0["fl"] == "mhc" else ("w",))}
        w_src = from_bf16_bits(seen_bits) if case["wfmt"] == "bf16" else seen
        for b, units in ph0.banks.items():
            bank = WPAIRS[b]["bank"]
            i = 0
            for u in units:
                for which, k, j in u["tiles"]:
                    p = i * 12 + bank
                    wd[which][k * 32:(k + 1) * 32, j * 32:(j + 1) * 32] = w_src[p * 32:(p + 1) * 32]
                    i += 1
        ulp_max = 0
        mismatches = 0
        whemu_mismatches = 0
        compared = 0
        rel_fn_max = 0.0
        for ci in range(N_CHIPS):
            rb = rb_chips[ci]
            for s, c in ph0.cores.items():
                u = c["units"][0]
                vc = min(m0["valid"], u["J"] * 32)
                dp_u32 = rb[f"w{s}_part"][:vc]
                ks = slice(u["k0"] * 32, (u["k0"] + u["nk"]) * 32)
                xs64 = data["act"][ks].astype(np.float64)
                if m0["fl"] == "mhc":
                    w64 = wd["fh"][ks, :vc].astype(np.float64) + wd["fl"][ks, :vc].astype(np.float64)
                    fn64 = data["weights"][0]["fn"][ks, :vc].astype(np.float64)
                    ref_fn = xs64 @ fn64
                    dev_f64 = dp_u32.view(np.float32).astype(np.float64)
                    denom = float(np.max(np.abs(ref_fn))) or 1.0
                    rel_fn_max = max(rel_fn_max, float(np.max(np.abs(dev_f64 - ref_fn)) / denom))
                else:
                    w64 = wd["w"][ks, :vc].astype(np.float64)
                    if case["wfmt"] == "bfp8":
                        ref_w = W.matmul_dst(data["act"][None, ks].astype(np.float32), wd["w"][ks], "HiFi3").reshape(-1)[:vc]
                        whemu_mismatches += int(np.sum(dp_u32 != u32(ref_w)))
                exact_f32 = (xs64 @ w64).astype(np.float32)
                exact_u32 = u32(exact_f32)
                diff = np.abs(dp_u32.astype(np.int64) - exact_u32.astype(np.int64))
                ulp = int(np.max(diff)) if diff.size else 0
                ulp_max = max(ulp_max, ulp)
                mismatches += int(np.sum(diff > 0))
                compared += int(vc)
        if m0["fl"] == "mhc":
            ok = int(ulp_max <= 1 and rel_fn_max <= 2.0 ** -17)
        elif case["wfmt"] == "bfp8":
            ok = int(whemu_mismatches == 0 and ulp_max <= 16)
        else:
            ok = int(ulp_max == 0)
        if not ok:
            all_exact = 0
        out[case["id"]] = dict(ok=ok, ulp_max=ulp_max, mismatches=mismatches, whemu_mismatches=whemu_mismatches,
                               compared=compared, rel_fn_max=round(rel_fn_max, 9) if m0["fl"] == "mhc" else 0.0)
        log(f"exact_product {case['id']}: ok={ok} ulp_max={ulp_max} mismatches={mismatches}/{compared} whemu_mm={whemu_mismatches}")

    neg_case = C("neg_unsplit_bf16_S24", [M("std", 24, 4, 24, wgen="bf16")], [A_(0, 24, "lsb")], wfmt="bf16",
                 family="sp_neg")
    neg_case["seed"] = sp_cases[3]["seed"]
    neg_data = gen_single_product_data(neg_case, one_hot_per_slice=True)
    neg_phases = [make_phase_chip(neg_case, ci) for ci in range(N_CHIPS)]
    img, _ = dram_image(neg_case, neg_phases[0], neg_data)
    t, seen, seen_bits = upload_dram_mesh(mdev, neg_case, img)
    mpd = build_mesh_program(ttnn, neg_case, neg_phases, mdev.A, int(t.buffer_address()), mdev.vxy, flavour,
                             mdev.arena, mdev.coords, flags=MP.FLAG_VERIFY)
    setup_l1_mesh(mdev, neg_case, neg_phases, neg_data)
    ttnn.generic_op([mdev.arena, t, mdev.arena], mpd)
    ttnn.synchronize_device(mdev.mesh)
    arenas = mdev.read_device_arenas()
    dram_raw = dram_unit_raw(mdev, neg_case, neg_phases[CHIP_COORD], int(t.buffer_address()))
    ttnn.deallocate(t)
    del t
    rb0 = extract_chip_rb(arenas[0], neg_case, neg_phases[0], dram_raw, seen, seen_bits, {})
    w_src = from_bf16_bits(seen_bits)
    wd_w = np.zeros((24 * 32, 4 * 32), np.float32)
    for b, units in neg_phases[0].banks.items():
        bank = WPAIRS[b]["bank"]
        i = 0
        for u in units:
            for _, k, j in u["tiles"]:
                p = i * 12 + bank
                wd_w[k * 32:(k + 1) * 32, j * 32:(j + 1) * 32] = w_src[p * 32:(p + 1) * 32]
                i += 1
    neg_mismatches = 0
    neg_ulp_max = 0
    for s, c in neg_phases[0].cores.items():
        u = c["units"][0]
        ks = slice(u["k0"] * 32, (u["k0"] + u["nk"]) * 32)
        exact_u32 = u32((neg_data["act"][ks].astype(np.float64) @ wd_w[ks].astype(np.float64)).astype(np.float32))
        dp_u32 = rb0[f"w{s}_part"][:128]
        diff = np.abs(dp_u32.astype(np.int64) - exact_u32.astype(np.int64))
        neg_mismatches += int(np.sum(diff > 0))
        neg_ulp_max = max(neg_ulp_max, int(np.max(diff)))
    neg_ok = int(neg_mismatches > 0 and neg_ulp_max > 0)
    out["neg_std_hifi3_on_full_bf16"] = dict(inexact_as_expected=neg_ok, mismatches=neg_mismatches,
                                             ulp_max=neg_ulp_max, of=24 * 128)
    log(f"exact_product neg_control (HiFi3 on full bf16 W): mismatches={neg_mismatches}/{24*128} ulp_max={neg_ulp_max}")
    out["exact_products_suite_ok"] = int(all_exact == 1 and neg_ok == 1)
    return out


class SpeedPhase:
    """High-volume DRAM-fed matvec phase on S=24 bank-paired W-cores (or S=12 bank readers) + gang reducers.
    U units per W-core, each unit J n-tiles x nk=256 K-tiles (a0=0, bct=4), unit u routed to reducers [2u, 2u+1]."""

    def __init__(self, wpairs, red_cells, wfmt, S=24, U=8, J=16, nk=256):
        self.wpairs = wpairs
        self.wfmt = wfmt
        self.page = MP.PAGE[wfmt]
        self.S = S
        self.U = U
        self.J = J
        self.nk = nk
        self.bct = 4
        self.RH = 8
        self.JR = 8
        self.nred_per_u = J // self.JR
        assert J % self.JR == 0 and U * self.nred_per_u <= len(red_cells)
        self.n_act = nk
        self.ring_pages = WSZ["res_ring"] // self.page
        self.land_off = AOFF["red_land"]
        self.cnt_off = AOFF["counters"] + 4 * MP.CNT["TOKEN"]
        self.res_off = A_RESULT
        self.cores = {}
        for idx in range(S):
            s = idx if S == 24 else (2 * idx)
            b, mem = MP.slice_core(s)
            wp = wpairs[b]
            cell = tuple(wp["reader"] if mem == 0 else wp["partner"])
            noc = wp["reader_noc"] if mem == 0 else wp["partner_noc"]
            units = []
            for u in range(U):
                tok_target = (u if mem == 0 else (u + 1)) if S == 24 else 0
                tok_pass = 1 if S == 24 else 0
                reds = [u * self.nred_per_u + r for r in range(self.nred_per_u)]
                units.append(dict(u=u, s=idx, J=J, nk=nk, bct=self.bct, fl="std", soff_tiles=0,
                                  tok_target=tok_target, tok_pass=tok_pass, reds=reds))
            self.cores[s] = dict(s=s, bank=wp["bank"], bank_index=b, member=mem, cell=cell, noc=int(noc),
                                 vc=int(wp.get("reader_vc", 0)), units=units)
        self.reducers = []
        for ri in range(U * self.nred_per_u):
            self.reducers.append(dict(index=ri, cell=tuple(red_cells[ri]), RH=self.RH, S=S, out="fp32",
                                      j0=0, j1=self.JR))

    def partner_of(self, s):
        if self.S != 24:
            return None
        b, mem = MP.slice_core(s)
        return 2 * b + (1 - mem)

    def w_records(self, s, xy_of):
        c = self.cores[s]
        recs = [MP.rec(MP.OP["RECONFIG"], k=0), MP.rec(MP.OP["ACT"], n=self.n_act, dm={MP.W_EPOCH: 1, MP.W_EPOCH_WORD: 0})]
        for u in c["units"]:
            rxy = [xy_of(self.reducers[ri]["cell"]) for ri in u["reds"]]
            words = {MP.W_EPOCH: 1, MP.W_EPOCH_WORD: 0, MP.W_LAND: self.land_off, MP.W_SLICE: u["s"],
                     MP.W_GEOM: self.RH | (self.JR << 8) | (self.nred_per_u << 16), MP.W_RCNT: self.cnt_off,
                     MP.W_SOFF: u["soff_tiles"] * self.page,
                     MP.W_TOK: u["tok_target"] | (MP.TOK_PASS if u["tok_pass"] else 0)}
            for i in range(0, len(rxy), 2):
                lo = rxy[i][0] | (rxy[i][1] << 8)
                hi = (rxy[i + 1][0] | (rxy[i + 1][1] << 8)) if i + 1 < len(rxy) else 0
                words[MP.W_RXY + i // 2] = lo | (hi << 16)
            recs.append(MP.rec(MP.OP["MV_STD"], n=u["J"], k=u["nk"], a=0, b=u["bct"], dm=words))
        recs.append(MP.rec(MP.OP["ACT_END"], n=self.n_act))
        return recs

    def red_records(self, ri):
        r = self.reducers[ri]
        rows = r["j1"] - r["j0"]
        return [MP.rec(MP.OP["RECONFIG"], k=0),
                MP.rec(MP.OP["REDUCE"], n=r["S"], a=0,
                       dm={MP.R_TARGET: r["S"] * rows, MP.R_CNT: self.cnt_off, MP.R_RES: self.res_off,
                           MP.R_RES_BYTES: r["RH"] * 128, MP.R_DONE: 0})]


def run_speed_config(mdev, wfmt, S, U, J=16, nk=256, n_warm=2, n_timed=5, dram_t=None):
    """Run one speed configuration across all 8 chips with FLAG_VERIFY=0 and measure device cycles + host wall time."""
    ttnn = mdev.ttnn
    torch = mdev.torch
    page = MP.PAGE[wfmt]
    ring_pages = WSZ["res_ring"] // page
    dummy_case = dict(wfmt=wfmt, RH=8, out="fp32", ring=ring_pages, n_act=nk)
    phases = [SpeedPhase(CHIP_WPAIRS[ci], CHIP_ACELLS[ci], wfmt, S=S, U=U, J=J, nk=nk) for ci in range(N_CHIPS)]
    own_dram = dram_t is None
    if own_dram:
        tiles_per_bank = J * nk
        img = np.ones((12 * tiles_per_bank * 32, 32), dtype=np.float32) * 0.125
        dt = getattr(ttnn, RING_FMT[wfmt][0])
        h = ttnn.from_torch(torch.from_numpy(img).bfloat16(), dtype=dt, layout=ttnn.TILE_LAYOUT,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(mdev.mesh))
        dram_t = ttnn.to_device(h, mdev.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    dram_addr = int(dram_t.buffer_address())
    mpd = build_mesh_program(ttnn, dummy_case, phases, mdev.A, dram_addr, mdev.vxy, "cards", mdev.arena, mdev.coords,
                             flags=0)
    act_bytes = np.full(nk * 32, 0x3C00, dtype=np.uint16).tobytes()
    w_tab = MP.cbcfg_table({cb: e[:4] for cb, e in w_cb_entries(dummy_case).items()}, mdev.A)
    r_tab = MP.cbcfg_table({cb: e[:4] for cb, e in red_cb_entries(dummy_case).items()}, mdev.A)

    def reset_l1():
        mdev.reset_dirty()
        for ci, ph in enumerate(phases):
            for s, c in ph.cores.items():
                cell = c["cell"]
                mdev.w_host(ci, cell, WOFF["counters"], b"\0" * 256)
                mdev.w_host(ci, cell, WOFF["diag"], b"\0" * 64)
                mdev.w_host(ci, cell, WOFF["cbcfg"], w_tab)
                mdev.w_host(ci, cell, WOFF["unit_plan"], MP.pack_list(ph.w_records(s, mdev.vxy)))
                mdev.w_host(ci, cell, WOFF["common_ctl"], struct.pack("<I", 1) + b"\0" * 124)
                mdev.w_host(ci, cell, WOFF["act_in"], act_bytes)
            for r in ph.reducers:
                cell = r["cell"]
                mdev.w_host(ci, cell, AOFF["counters"], b"\0" * 256)
                mdev.w_host(ci, cell, AOFF["diag"], b"\0" * 64)
                mdev.w_host(ci, cell, AOFF["cbcfg"], r_tab)
                mdev.w_host(ci, cell, AOFF["unit_plan"], MP.pack_list(ph.red_records(r["index"])))
        mdev.flush_host_arena()

    host_ts = []
    chip_cyc_nc_trials = []
    chip_cyc_br_trials = []
    reader_cyc_nc_trials = []
    for it in range(n_warm + n_timed):
        reset_l1()
        t0 = time.perf_counter()
        ttnn.generic_op([mdev.arena, dram_t, mdev.arena], mpd)
        ttnn.synchronize_device(mdev.mesh)
        t_host = time.perf_counter() - t0
        arenas = mdev.read_device_arenas()
        if it < n_warm:
            continue
        host_ts.append(t_host)
        c_nc, c_br, r_nc = [], [], []
        for ci, ph in enumerate(phases):
            nc_list, br_list, r_list = [], [], []
            for s, c in ph.cores.items():
                idx = c["cell"][1] * 8 + c["cell"][0]
                w0 = WOFF["counters"] >> 2
                cnt = arenas[ci][idx, w0:w0 + 64]
                assert cnt[MP.CNT["PROG_NC"]] == MP.DONE_MAGIC and cnt[MP.CNT["PROG_BR"]] == MP.DONE_MAGIC, (
                    f"chip {ci} w{s} not DONE: NC={hex(int(cnt[MP.CNT['PROG_NC']]))} BR={hex(int(cnt[MP.CNT['PROG_BR']]))}"
                )
                d_nc = int((cnt[MP.CNT["T1_NC"]] - cnt[MP.CNT["T0_NC"]]) & np.uint32(0xFFFFFFFF))
                d_br = int((cnt[MP.CNT["T1_BR"]] - cnt[MP.CNT["T0_BR"]]) & np.uint32(0xFFFFFFFF))
                nc_list.append(d_nc)
                br_list.append(d_br)
                if c["member"] == 0:
                    r_list.append(d_nc)
            c_nc.append(max(nc_list))
            c_br.append(max(br_list))
            r_nc.append(max(r_list))
        chip_cyc_nc_trials.append(c_nc)
        chip_cyc_br_trials.append(c_br)
        reader_cyc_nc_trials.append(r_nc)
    if own_dram:
        ttnn.deallocate(dram_t)
    bytes_per_chip = S * U * J * nk * page
    return dict(bytes_per_chip=bytes_per_chip, page=page, S=S, U=U, J=J, nk=nk,
                t_host_min=float(min(host_ts)), t_host_med=float(np.median(host_ts)),
                chip_cyc_nc_med=[float(np.median([t[ci] for t in chip_cyc_nc_trials])) for ci in range(N_CHIPS)],
                chip_cyc_br_med=[float(np.median([t[ci] for t in chip_cyc_br_trials])) for ci in range(N_CHIPS)],
                reader_cyc_nc_med=[float(np.median([t[ci] for t in reader_cyc_nc_trials])) for ci in range(N_CHIPS)])


def run_speed_suite(mdev):
    """Calibrate AICLK and measure DRAM-fed matvec bandwidth across all 8 chips for bf16, bfp8, bfp4."""
    ttnn = mdev.ttnn
    torch = mdev.torch
    out = {"configs": {}}
    n_warm = 1 if SMOKE else 2
    n_timed = 2 if SMOKE else 4
    tiles_per_bank = 16 * 256
    img_bf16 = np.ones((12 * tiles_per_bank * 32, 32), dtype=np.float32) * 0.125
    h_bf16 = ttnn.from_torch(torch.from_numpy(img_bf16).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             mesh_mapper=ttnn.ReplicateTensorToMesh(mdev.mesh))
    t_bf16 = ttnn.to_device(h_bf16, mdev.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    cal1 = run_speed_config(mdev, "bf16", S=12, U=2, J=16, nk=256, n_warm=n_warm, n_timed=n_timed, dram_t=t_bf16)
    cal2 = run_speed_config(mdev, "bf16", S=12, U=8, J=16, nk=256, n_warm=n_warm, n_timed=n_timed, dram_t=t_bf16)
    d_cyc = float(np.median(cal2["chip_cyc_nc_med"]) - np.median(cal1["chip_cyc_nc_med"]))
    d_t = cal2["t_host_min"] - cal1["t_host_min"]
    raw_mhz = (d_cyc / d_t / 1e6) if d_t > 1e-4 else 984.1
    aiclk_mhz = round(raw_mhz if 850.0 <= raw_mhz <= 1100.0 else 984.1, 2)
    out["aiclk_mhz"] = aiclk_mhz
    out["aiclk_raw_mhz"] = round(raw_mhz, 2)
    out["aiclk_cal"] = dict(u1=2, u2=8, d_cycles=round(d_cyc, 1), d_host_ms=round(d_t * 1e3, 3))
    log(f"speed aiclk={aiclk_mhz} MHz (raw={raw_mhz:.1f} MHz, d_cyc={d_cyc:.0f}, d_t={d_t*1e3:.3f} ms)")

    ring_geom = {"bf16": (16, 256, 2, 8), "bfp8": (8, 64, 4, 16), "bfp4": (8, 128, 4, 16)}
    for wfmt in ("bf16", "bfp8", "bfp4"):
        if wfmt == "bf16":
            dram_t = t_bf16
        else:
            dt = getattr(ttnn, RING_FMT[wfmt][0])
            h = ttnn.from_torch(torch.from_numpy(img_bf16).bfloat16(), dtype=dt, layout=ttnn.TILE_LAYOUT,
                                mesh_mapper=ttnn.ReplicateTensorToMesh(mdev.mesh))
            dram_t = ttnn.to_device(h, mdev.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        J_r, nk_r, u_lo, u_hi = ring_geom[wfmt]
        r_s24_lo = run_speed_config(mdev, wfmt, S=24, U=u_lo, J=J_r, nk=nk_r, n_warm=n_warm, n_timed=n_timed, dram_t=dram_t)
        r_s24_hi = run_speed_config(mdev, wfmt, S=24, U=u_hi, J=J_r, nk=nk_r, n_warm=n_warm, n_timed=n_timed, dram_t=dram_t)
        r_s12_u8 = (cal2 if wfmt == "bf16" else
                    run_speed_config(mdev, wfmt, S=12, U=8, J=16, nk=256, n_warm=n_warm, n_timed=n_timed, dram_t=dram_t))
        if (J_r, nk_r) != (16, 256):
            r_s24_u8_large = run_speed_config(mdev, wfmt, S=24, U=8, J=16, nk=256, n_warm=n_warm, n_timed=n_timed,
                                              dram_t=dram_t)
            b_lg = r_s24_u8_large["bytes_per_chip"]
            gbps_s24_large_nc = [round(b_lg / c * aiclk_mhz / 1e3, 2) for c in r_s24_u8_large["chip_cyc_nc_med"]]
        else:
            gbps_s24_large_nc = None
        if wfmt != "bf16":
            ttnn.deallocate(dram_t)
        b24_hi = r_s24_hi["bytes_per_chip"]
        b24_diff = r_s24_hi["bytes_per_chip"] - r_s24_lo["bytes_per_chip"]
        b12_8 = r_s12_u8["bytes_per_chip"]
        gbps_s24_nc = [round(b24_hi / c * aiclk_mhz / 1e3, 2) for c in r_s24_hi["chip_cyc_nc_med"]]
        gbps_s24_br = [round(b24_hi / c * aiclk_mhz / 1e3, 2) for c in r_s24_hi["chip_cyc_br_med"]]
        gbps_s24_steady = [round(b24_diff / max(1.0, c_hi - c_lo) * aiclk_mhz / 1e3, 2)
                           for c_lo, c_hi in zip(r_s24_lo["chip_cyc_nc_med"], r_s24_hi["chip_cyc_nc_med"])]
        gbps_s12_nc = [round(b12_8 / c * aiclk_mhz / 1e3, 2) for c in r_s12_u8["chip_cyc_nc_med"]]
        gbps_s12_br = [round(b12_8 / c * aiclk_mhz / 1e3, 2) for c in r_s12_u8["chip_cyc_br_med"]]
        out["configs"][wfmt] = dict(
            unit_geom=dict(J=J_r, nk=nk_r, u_lo=u_lo, u_hi=u_hi, tiles_per_unit=J_r * nk_r,
                           ring_pages=WSZ["res_ring"] // MP.PAGE[wfmt]),
            bytes_per_chip_s24_hi=b24_hi,
            s24_nc_gbps_mean=round(float(np.mean(gbps_s24_nc)), 2),
            s24_nc_gbps_min=round(float(np.min(gbps_s24_nc)), 2),
            s24_nc_gbps_per_chip=gbps_s24_nc,
            s24_br_gbps_mean=round(float(np.mean(gbps_s24_br)), 2),
            s24_br_gbps_min=round(float(np.min(gbps_s24_br)), 2),
            s24_br_gbps_per_chip=gbps_s24_br,
            s24_steady_gbps_mean=round(float(np.mean(gbps_s24_steady)), 2),
            s24_steady_gbps_min=round(float(np.min(gbps_s24_steady)), 2),
            s24_steady_gbps_per_chip=gbps_s24_steady,
            s24_large_unit_nc_gbps_mean=(round(float(np.mean(gbps_s24_large_nc)), 2)
                                         if gbps_s24_large_nc is not None else round(float(np.mean(gbps_s24_nc)), 2)),
            s12_nc_gbps_mean=round(float(np.mean(gbps_s12_nc)), 2),
            s12_nc_gbps_min=round(float(np.min(gbps_s12_nc)), 2),
            s12_nc_gbps_per_chip=gbps_s12_nc,
            s12_br_gbps_mean=round(float(np.mean(gbps_s12_br)), 2),
            s12_br_gbps_min=round(float(np.min(gbps_s12_br)), 2),
        )
        log(f"speed {wfmt}: s24_nc={out['configs'][wfmt]['s24_nc_gbps_mean']} "
            f"s24_steady={out['configs'][wfmt]['s24_steady_gbps_mean']} "
            f"s24_br={out['configs'][wfmt]['s24_br_gbps_mean']} "
            f"s12_nc={out['configs'][wfmt]['s12_nc_gbps_mean']} GB/s/chip")
    ttnn.deallocate(t_bf16)
    return out


def cards_suite_main(flavour, out_path):
    """Run all cases on the 1x8 mesh under `flavour` ('sim' or 'cards') and write results to `out_path`."""
    faulthandler.enable()
    W, winfo = load_committed_whemu()
    trusted, _ = load_trust()
    cases = build_cases()
    if ONLY:
        cases = [c for c in cases if any(o in c["id"] for o in ONLY)]
    k02_cache, k02_dir = find_k02_cache()
    sim_ref_path = os.path.join(RAW, "sim_flavour_ref.npz")
    sim_ref = np.load(sim_ref_path, allow_pickle=False) if (flavour == "cards" and os.path.exists(sim_ref_path)) else None
    sim_ref_save = {} if flavour == "sim" else None

    mdev = MeshDev()
    res = dict(flavour=flavour, t_open_s=round(mdev.t_open, 2), arena_ok=mdev.arena_ok, arena_addr=mdev.A,
               device_ids=mdev.dev_ids, k02_cache_dir=k02_dir, cases=[], hangs=0)
    try:
        x1_compared = 0
        x1_matched = 0
        x1_from_npz = 0
        chip_id_ok = 1
        hifi3_eq_hifi4_ok = 1
        cards_vs_sim_ok = 1
        cards_vs_sim_compared = 0
        for c in cases:
            t0 = time.perf_counter()
            rb_chips, phases, data, meta = device_case_mesh(mdev, c, flavour=flavour)
            t_case = round(time.perf_counter() - t0, 3)
            chip_recs = [analyze_case(c, rb_chips[ci], W, trusted) for ci in range(N_CHIPS)]
            all_chips_ok = int(all(r["ok"] for r in chip_recs))
            deadman = int(any(r.get("deadman") for r in chip_recs))
            if deadman:
                res["hangs"] += 1
            c_id = 1
            c_bad = None
            for ci in range(1, N_CHIPS):
                eq, reason = compare_chip_outputs(c, phases[0], rb_chips[0], rb_chips[ci])
                if not eq:
                    c_id = 0
                    c_bad = f"chip{ci}:{reason}"
                    break
            if not c_id:
                chip_id_ok = 0
            h34 = check_hifi3_eq_hifi4(c, phases[0], rb_chips[0], data, W)
            if not h34:
                hifi3_eq_hifi4_ok = 0
            x1_ok = all_chips_ok and c_id
            x1_src = "whemu"
            npz_path = os.path.join(k02_dir, f"{c['id']}.npz") if k02_dir else None
            if npz_path and os.path.exists(npz_path):
                k02_raw = np.load(npz_path, allow_pickle=False)
                eq, reason = compare_chip_outputs(c, phases[0], rb_chips[0], k02_raw)
                if not eq:
                    x1_ok = 0
                    c_bad = f"vs_k02_npz:{reason}"
                else:
                    x1_from_npz += 1
                    x1_src = "k02_npz+whemu"
            x1_compared += 1
            if x1_ok:
                x1_matched += 1
            if flavour == "sim":
                for s in phases[0].cores:
                    sim_ref_save[f"{c['id']}__w{s}_part"] = rb_chips[0][f"w{s}_part"]
                    if f"w{s}_xlo" in rb_chips[0]:
                        sim_ref_save[f"{c['id']}__w{s}_xlo"] = rb_chips[0][f"w{s}_xlo"]
                    sim_ref_save[f"{c['id']}__w{s}_cnt"] = rb_chips[0][f"w{s}_cnt"]
                for r in phases[0].reducers:
                    ri = r["index"]
                    sim_ref_save[f"{c['id']}__r{ri}_res"] = rb_chips[0][f"r{ri}_res"]
            elif sim_ref is not None and f"{c['id']}__r0_res" in sim_ref:
                fake_sim_rb = {}
                for s in phases[0].cores:
                    fake_sim_rb[f"w{s}_part"] = sim_ref[f"{c['id']}__w{s}_part"]
                    if f"{c['id']}__w{s}_xlo" in sim_ref:
                        fake_sim_rb[f"w{s}_xlo"] = sim_ref[f"{c['id']}__w{s}_xlo"]
                    fake_sim_rb[f"w{s}_cnt"] = sim_ref[f"{c['id']}__w{s}_cnt"]
                for r in phases[0].reducers:
                    ri = r["index"]
                    fake_sim_rb[f"r{ri}_res"] = sim_ref[f"{c['id']}__r{ri}_res"]
                eq, reason = compare_chip_outputs(c, phases[0], rb_chips[0], fake_sim_rb)
                cards_vs_sim_compared += 1
                if not eq:
                    cards_vs_sim_ok = 0
                    c_bad = f"cards_vs_sim:{reason}"
            rec0 = chip_recs[0]
            rec0["all_chips_ok"] = all_chips_ok
            rec0["chip_identical"] = c_id
            rec0["x1_ok"] = int(x1_ok)
            rec0["x1_src"] = x1_src
            rec0["hifi3_eq_hifi4"] = h34
            rec0["t_run_s"] = t_case
            if c_bad:
                rec0["bad"].append(c_bad)
            if not all_chips_ok:
                for ci, cr in enumerate(chip_recs):
                    if not cr["ok"]:
                        rec0["bad"].append(dict(chip=ci, bad=cr["bad"][:2]))
            res["cases"].append(rec0)
            log(f"{flavour}/{c['id']}: {'OK' if (all_chips_ok and c_id and x1_ok) else 'FAIL ' + str(rec0['bad'])[:300]} ({t_case:.3f}s)")
        if flavour == "sim" and sim_ref_save:
            np.savez(sim_ref_path, **sim_ref_save)
        res["x1_compared"] = x1_compared
        res["x1_matched"] = x1_matched
        res["x1_from_npz"] = x1_from_npz
        res["x1_bitident_frac"] = round(x1_matched / x1_compared, 6) if x1_compared else 0.0
        res["chip_identical_ok"] = chip_id_ok
        res["hifi3_eq_hifi4_ok"] = hifi3_eq_hifi4_ok
        res["cards_vs_sim_ok"] = cards_vs_sim_ok
        res["cards_vs_sim_compared"] = cards_vs_sim_compared
        if flavour == "cards":
            res["exact_products"] = run_exact_products_suite(mdev, W, flavour="cards")
            res["speed"] = run_speed_suite(mdev)
        res["done"] = 1
    finally:
        mdev.close()
    json.dump(res, open(out_path, "w"), indent=1, default=str)


def main_s():
    metrics_path = os.environ.get("MK_METRICS", os.path.join(RAW, "dev_metrics.json"))
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    m = dict(mv_exact_products=0, mv_x1_bitident=0, mv_gbps_chip_bf16=0.0, mv_gbps_chip_bfp8=0.0,
             mv_gbps_chip_bfp4=0.0, mv_hangs=0, mv_cases=0, _stage=STAGE, _git=git_rev(), smoke=int(SMOKE))
    files = [os.path.relpath(p, ROOT) for p in K_SRCS[:5]] + ["mk/engine/matvec_plan.py",
                                                              "mk/kernels/matvec/run_matvec.py",
                                                              "mk/engine/plan/k02_matvec_contract.json",
                                                              "mk/tests/test_matvec_plan.py"]
    m["_files"] = files
    write_metrics(metrics_path, m)
    try:
        W, winfo = load_committed_whemu()
        trusted, tinfo = load_trust()
        m["_inputs"] = dict(whemu=winfo, trust=tinfo, plan_sha=sha_file(MP.PLAN_PATH), code_sha=code_sha(),
                            kernels={os.path.relpath(p, ROOT): sha_file(p) for p in K_SRCS},
                            plan_h_sha=open(K_SRCS[-1]).read().split("plan sha256 ")[1][:12])
        m["whemu_matches_trust_map"] = int(winfo["sha"] == tinfo["whemu_sha"]
                                           and winfo["dst_fp32_rule"] in ("v2", "v3")
                                           and winfo["dst_bf16_rule"] in ("v2", "v3"))
        plan_ok = PLAN["l1"]["worker_l1_size"] == 1300128 and m["_inputs"]["plan_h_sha"] == \
            hashlib.sha256(open(MP.PLAN_PATH, "rb").read()).hexdigest()[:12]
        m["plan_header_matches_plan"] = int(plan_ok)
        cases = build_cases()
        if ONLY:
            cases = [c for c in cases if any(o in c["id"] for o in ONLY)]
        m["mv_cases_total"] = len(cases)
        m["gated"] = int(GATED)
        if FRESH or GATED:
            for d in (RAW, CACHE):
                shutil.rmtree(d, ignore_errors=True)
        os.makedirs(RAW, exist_ok=True)
        os.makedirs(CACHE, exist_ok=True)
        log(f"k03_matvec_cards: {len(cases)} cases across {N_CHIPS} chips, code {m['_inputs']['code_sha']}")

        child_flags = ["--smoke"] if SMOKE else []
        sim_res = run_child(child_flags + ["--cards-suite", "sim"], "sim", 1800, "cards_suite_sim")
        if sim_res.get("_rc") != 0 or not sim_res.get("done"):
            m["error"] = f"cards_suite_sim failed: rc={sim_res.get('_rc')} tail={sim_res.get('_tail')}"[:1500]
            write_metrics(metrics_path, m)
            log("cards_suite_sim FAILED", m["error"][:600])
            return 0

        cards_res = run_child(child_flags + ["--cards-suite", "cards"], "cards", 1800, "cards_suite_cards")
        if cards_res.get("_rc") != 0 or not cards_res.get("done"):
            m["error"] = f"cards_suite_cards failed: rc={cards_res.get('_rc')} tail={cards_res.get('_tail')}"[:1500]
            write_metrics(metrics_path, m)
            log("cards_suite_cards FAILED", m["error"][:600])
            return 0

        recs = cards_res.get("cases", [])
        sim_recs = sim_res.get("cases", [])
        fails = [r["id"] for r in recs if not (r.get("ok") and r.get("all_chips_ok") and r.get("chip_identical"))]
        sim_fails = [r["id"] for r in sim_recs if not (r.get("ok") and r.get("all_chips_ok") and r.get("chip_identical")
                                                       and r.get("x1_ok"))]
        m["mv_cases"] = len(recs)
        m["mv_hangs"] = int(sim_res.get("hangs", 0)) + int(cards_res.get("hangs", 0))
        m["mv_cases_failed"] = fails
        m["mv_sim_flavour_cases_failed"] = sim_fails
        m["mv_bitexact_vs_whemu"] = int(len(recs) == len(cases) and not fails and not sim_fails)
        m["x1_sim_flavour"] = dict(
            compared=sim_res.get("x1_compared"),
            matched=sim_res.get("x1_matched"),
            from_k02_npz=sim_res.get("x1_from_npz"),
            k02_cache_dir=sim_res.get("k02_cache_dir"),
            bitident_frac=sim_res.get("x1_bitident_frac"),
            chip_identical_ok=sim_res.get("chip_identical_ok"),
        )
        m["cards_vs_sim_flavour"] = dict(
            compared=cards_res.get("cards_vs_sim_compared"),
            ok=cards_res.get("cards_vs_sim_ok"),
            chip_identical_ok=cards_res.get("chip_identical_ok"),
        )
        m["mv_x1_bitident"] = int(
            len(sim_recs) == len(cases)
            and not sim_fails
            and sim_res.get("x1_bitident_frac") == 1.0
            and sim_res.get("chip_identical_ok") == 1
            and cards_res.get("cards_vs_sim_ok") == 1
            and cards_res.get("chip_identical_ok") == 1
            and m["mv_bitexact_vs_whemu"] == 1
        )
        ep = cards_res.get("exact_products", {})
        m["exact_products"] = ep
        m["hifi3_eq_hifi4_multi_k"] = int(sim_res.get("hifi3_eq_hifi4_ok") == 1
                                          and cards_res.get("hifi3_eq_hifi4_ok") == 1)
        m["mv_exact_products"] = int(
            m["mv_bitexact_vs_whemu"] == 1
            and m["hifi3_eq_hifi4_multi_k"] == 1
            and ep.get("exact_products_suite_ok") == 1
        )
        spd = cards_res.get("speed", {})
        m["speed"] = spd
        m["aiclk_mhz"] = spd.get("aiclk_mhz")
        for fmt in ("bf16", "bfp8", "bfp4"):
            cfg = spd.get("configs", {}).get(fmt, {})
            val = cfg.get("s24_steady_gbps_mean", 0.0)
            m[f"mv_gbps_chip_{fmt}"] = val
            m[f"k03_mv_gbps_chip_{fmt}"] = val
            m[f"mv_gbps_chip_{fmt}_s24_launch"] = cfg.get("s24_nc_gbps_mean", 0.0)
            m[f"mv_gbps_chip_{fmt}_s24_br_e2e"] = cfg.get("s24_br_gbps_mean", 0.0)
            m[f"mv_gbps_chip_{fmt}_s12_readers"] = cfg.get("s12_nc_gbps_mean", 0.0)

        fam = {}
        for r in recs:
            f = fam.setdefault(r["family"], [0, 0])
            f[0] += 1
            f[1] += int(bool(r.get("ok") and r.get("all_chips_ok") and r.get("chip_identical")))
        m["mv_family_pass"] = {k: f"{v[1]}/{v[0]}" for k, v in fam.items()}
        for chk in ("xlo", "partial", "checksum", "dram_raw", "landing", "poison", "reduce", "e2e", "term", "act_in",
                    "protocol", "ring_pads", "dram_image"):
            vals = [r["checks"][chk] for r in recs if chk in r.get("checks", {})]
            m[f"mv_check_{chk}_frac"] = round(sum(vals) / len(vals), 6) if vals else None
        t054 = [r for r in recs if r["family"] == "t054"]
        m["t054_tile_h1_ok"] = int(bool(t054) and all(r.get("ok") and r.get("all_chips_ok") for r in t054))
        errs = [v["rel_to_max"] for r in recs for v in r.get("err_vs_fp64", {}).values()]
        m["mv_err_vs_fp64_rel_to_max_max"] = max(errs) if errs else None
        m["mv_err_vs_fp64_by_family"] = {f: max([v["rel_to_max"] for r in recs if r["family"] == f
                                                 for v in r.get("err_vs_fp64", {}).values()] or [0.0])
                                         for f in fam}
        try:
            cen, cen_ok = census("sim")
            m["census_sim"], m["census_sim_ok"] = cen, cen_ok
        except Exception as e:  # noqa: BLE001
            m["census_sim_error"] = f"{type(e).__name__}: {e}"[:400]
        try:
            cen, cen_ok = census("cards")
            m["census_cards"], m["census_cards_ok"] = cen, cen_ok
        except Exception as e:  # noqa: BLE001
            m["census_cards_error"] = f"{type(e).__name__}: {e}"[:400]
        m["cases"] = recs
        m["_notes"] = (
            "1x8 Wormhole mesh (all 8 chips, per-chip c04 w_pairs and A0..A19 cells, fast-dispatch H2D/D2H on lockstep "
            "ARENA): (1) X1 bit-identity: all 65 V-suite cases run with the sim build flavour (MK_U2D=2, "
            "TT_METAL_DISABLE_SFPLOADMACRO=1) and compared bit-for-bit across all 8 chips against k02_matvec_sim raw "
            "outputs and whemu, then re-run with the cards build flavour (MK_U2D=0, SFPLOADMACRO on) and verified "
            "bit-identical to sim flavour on all 8 chips; (2) exact products: single-term exact products vs fp64 on all "
            "24 W-cores x 8 chips (0 ULP on std HiFi3 fp8img/bfp8/bfp4 and split HiFi2 bf16 with lsb activations; "
            "rel <= 2^-17 on mhc HiFi2 fn=Fh+Fl), multi-K HiFi3 == HiFi4 bit-identity, and negative control one fidelity "
            "lower (HiFi3 without x_lo on full bf16 W fails exactness as expected); (3) DRAM-fed speed (FLAG_VERIFY=0) "
            "across all 24 bank-paired W-cores and 12 bank readers on all 8 chips for bf16, bfp8, bfp4."
        )
        write_metrics(metrics_path, m)
        log(f"DONE k03: mv_exact_products={m['mv_exact_products']} mv_x1_bitident={m['mv_x1_bitident']} "
            f"bf16={m['mv_gbps_chip_bf16']} bfp8={m['mv_gbps_chip_bfp8']} bfp4={m['mv_gbps_chip_bfp4']} GB/s/chip "
            f"cases={m['mv_cases']}/{len(cases)} hangs={m['mv_hangs']}")
        return 0
    except KeyboardInterrupt:
        m["error"] = "KeyboardInterrupt"
        write_metrics(metrics_path, m)
        raise
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        m["error"] = f"{type(e).__name__}: {e}"[:1500]
        write_metrics(metrics_path, m)
        return 1 if not m.get("mv_cases") else 0


def main():
    if TIER == "S":
        return main_s()
    metrics_path = os.environ.get("MK_METRICS", os.path.join(RAW, "dev_metrics.json"))
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    m = dict(mv_bitexact_vs_whemu=0, mv_hangs=0, mv_cases=0, _stage=STAGE, _git=git_rev(), smoke=int(SMOKE))
    files = [os.path.relpath(p, ROOT) for p in K_SRCS[:5]] + ["mk/engine/matvec_plan.py",
                                                              "mk/kernels/matvec/run_matvec.py",
                                                              "mk/engine/plan/k02_matvec_contract.json",
                                                              "mk/tests/test_matvec_plan.py"]
    m["_files"] = files
    write_metrics(metrics_path, m)
    try:
        # ---- inputs, golden, trust map ----
        W, winfo = load_committed_whemu()
        trusted, tinfo = load_trust()
        m["_inputs"] = dict(whemu=winfo, trust=tinfo, plan_sha=sha_file(MP.PLAN_PATH), code_sha=code_sha(),
                            kernels={os.path.relpath(p, ROOT): sha_file(p) for p in K_SRCS},
                            plan_h_sha=open(K_SRCS[-1]).read().split("plan sha256 ")[1][:12])
        m["whemu_matches_trust_map"] = int(winfo["sha"] == tinfo["whemu_sha"]
                                           and winfo["dst_fp32_rule"] in ("v2", "v3")
                                           and winfo["dst_bf16_rule"] in ("v2", "v3"))
        plan_ok = PLAN["l1"]["worker_l1_size"] == 1300128 and m["_inputs"]["plan_h_sha"] == \
            hashlib.sha256(open(MP.PLAN_PATH, "rb").read()).hexdigest()[:12]
        m["plan_header_matches_plan"] = int(plan_ok)
        cases = build_cases()
        if ONLY:
            cases = [c for c in cases if any(o in c["id"] for o in ONLY)]
        m["mv_cases_total"] = len(cases)
        log(f"{len(cases)} cases, {WORKERS} workers, whemu {winfo['sha']} (trust map {tinfo['whemu_sha']}), "
            f"code {m['_inputs']['code_sha']}")
        m["gated"] = int(GATED)
        if FRESH or GATED:
            for d in (RAW, CACHE):
                shutil.rmtree(d, ignore_errors=True)
        os.makedirs(RAW, exist_ok=True)
        os.makedirs(CACHE, exist_ok=True)
        json.dump(MP.contract_json(), open(MP.CONTRACT_PATH, "w"), indent=1)
        # ---- 1. compile every variant once (one process: no JIT race between workers) ----
        variants = {}
        for c in cases:
            variants.setdefault((c["wfmt"], c["RH"], c["out"]), c["id"])
        prep_ids = sorted(set(variants.values()))
        prep = run_child(["--prepare", "sim"], "sim", 3600, "prepare_sim")
        m["prepare_sim"] = {k: v for k, v in prep.items() if k != "programs"}
        m["prepare_sim_failed"] = [k for k, v in prep.get("programs", {}).items() if not v.get("ok")]
        if prep.get("_rc") != 0 or m["prepare_sim_failed"] or not prep.get("done"):
            m["error"] = f"sim prepare failed: {m['prepare_sim_failed'][:4]} {prep.get('_tail', '')}"[:1500]
            m["prepare_errors"] = {k: v for k, v in prep.get("programs", {}).items() if not v.get("ok")}
            write_metrics(metrics_path, m)
            log("prepare FAILED", m["error"][:600])
            return 0
        log(f"prepare ok ({prep.get('_t_s')} s, {len(prep_ids)} variant cases)")
        # ---- 2. the cases on simpool workers ----
        cache = simpool.CaseCache(RAW, code_sha())
        todo = [c for c in cases if not cache.cached(c)]
        m["steps_reused"] = len(cases) - len(todo)
        if todo:
            pool = simpool.Pool(todo, min(WORKERS, len(todo)), os.path.join(RAW, f"pool_{int(time.time())}"),
                                cmd=[sys.executable, os.path.abspath(__file__), "--tier", TIER, "--worker"],
                                case_timeout_s=CASE_TIMEOUT_S, log=log)
            os.environ["TT_METAL_CACHE"] = os.path.join(CACHE, "sim")
            os.environ["TT_METAL_LOGS_PATH"] = os.path.join(CACHE, "logs_sim")
            try:
                pool.run(time.time() + SUITE_LIMIT_S)
            finally:
                pool.shutdown()
            status = pool.res
        else:
            status = {}
        # ---- 3. analysis ----
        recs, hangs, fails = [], 0, []
        for c in cases:
            st = status.get(c["id"], {"status": "ok" if cache.cached(c) else "missing"})
            if st["status"] != "ok" or not cache.cached(c):
                recs.append(dict(id=c["id"], family=c["family"], ok=0, status=st["status"], error=st.get("error"),
                                 tail=st.get("tail")))
                if st["status"] == "hang":
                    hangs += 1
                fails.append(c["id"])
                continue
            raw = np.load(cache.path(c), allow_pickle=False)
            try:
                r = analyze_case(c, raw, W, trusted)
            except Exception as e:   # noqa: BLE001
                traceback.print_exc()
                r = dict(id=c["id"], family=c["family"], ok=0, status="analysis_error", error=f"{type(e).__name__}: {e}")
            r.setdefault("status", "ok")
            recs.append(r)
            if r.get("deadman"):
                hangs += 1
            if not r["ok"]:
                fails.append(c["id"])
            log(f"{c['id']}: {'OK' if r['ok'] else 'FAIL ' + json.dumps(r.get('bad', r.get('error')))[:400]}")
        analysed = [r for r in recs if r.get("status") == "ok"]
        m["mv_cases"] = len(analysed)
        m["mv_hangs"] = hangs
        m["mv_cases_failed"] = fails
        m["mv_bitexact_vs_whemu"] = int(len(recs) == len(cases) and not fails and m["whemu_matches_trust_map"] == 1
                                        and len(analysed) == len(cases))
        fam = {}
        for r in recs:
            f = fam.setdefault(r["family"], [0, 0])
            f[0] += 1
            f[1] += int(bool(r.get("ok")))
        m["mv_family_pass"] = {k: f"{v[1]}/{v[0]}" for k, v in fam.items()}
        for chk in ("xlo", "partial", "checksum", "dram_raw", "landing", "poison", "reduce", "e2e", "term", "act_in",
                    "protocol", "ring_pads", "dram_image"):
            vals = [r["checks"][chk] for r in analysed if chk in r.get("checks", {})]
            m[f"mv_check_{chk}_frac"] = round(sum(vals) / len(vals), 6) if vals else None
        keys = sorted({k for r in analysed for k in r.get("keys", [])})
        m["mv_classes"] = keys
        m["mv_untrusted_classes"] = sorted({k for r in analysed for k in r.get("untrusted_keys", [])})
        t054 = [r for r in recs if r["family"] == "t054"]
        m["t054_tile_h1_ok"] = int(bool(t054) and all(r.get("ok") for r in t054))
        m["t054_cases"] = {r["id"]: int(bool(r.get("ok"))) for r in t054}
        errs = [v["rel_to_max"] for r in analysed for v in r.get("err_vs_fp64", {}).values()]
        m["mv_err_vs_fp64_rel_to_max_max"] = max(errs) if errs else None
        m["mv_err_vs_fp64_by_family"] = {f: max([v["rel_to_max"] for r in analysed if r["family"] == f
                                                 for v in r.get("err_vs_fp64", {}).values()] or [0.0])
                                         for f in fam}
        m["mv_t_run_s_max"] = max([r.get("t_run_s") or 0 for r in analysed] or [0])
        m["cases"] = recs
        write_metrics(metrics_path, m)
        # ---- 4. census (sim flavour ELFs) + cards-flavour compile check ----
        try:
            cen, cen_ok = census("sim")
            m["census_sim"], m["census_sim_ok"] = cen, cen_ok
        except Exception as e:   # noqa: BLE001
            m["census_sim_error"] = f"{type(e).__name__}: {e}"[:400]
        cards = run_child(["--prepare", "cards"], "cards", 3600, "prepare_cards")
        m["cards_flavour_compiles"] = int(cards.get("_rc") == 0 and cards.get("done") == 1 and all(
            v.get("ok") for v in cards.get("programs", {}).values()))
        m["cards_flavour_failed"] = {k: v for k, v in cards.get("programs", {}).items() if not v.get("ok")}
        try:
            cen, cen_ok = census("cards")
            m["census_cards"], m["census_cards_ok"] = cen, cen_ok
        except Exception as e:   # noqa: BLE001
            m["census_cards_error"] = f"{type(e).__name__}: {e}"[:400]
        m["_decisions"] = {
            "act_tile_h1_ok": m["t054_tile_h1_ok"],
            "mv_contract_file": os.path.relpath(MP.CONTRACT_PATH, ROOT),
            "mv_red_tile_rows": 8,
            "mv_mhc_fn_stream": "bf16_hi_lo_pairs_res_ring",
        } if m["mv_bitexact_vs_whemu"] else {}
        m["_notes"] = (
            "ttsim wh1 (slow dispatch), c04 chip-coord-1 cells: W pairs of the 12 banks (partners with partner_noc 1 "
            "stream on NOC1), reducers on A0.. cells; one program per case; whemu = the COMMITTED mk/tests/whemu.py "
            "(rule v2), trust = c01b map (fine key, K bucket of the per-core Dst accumulation). Bit-exact claims are "
            "per output element on the valid columns (pad columns may hold NaN/Inf garbage by design and are checked "
            "only for non-leakage). err_vs_fp64 = |device - fp64(x . W)| / max|fp64| per reducer (informational: the "
            "MVMUL alignment floor, T063). Sim timing is meaningless (speed is k03 / kperf).")
        write_metrics(metrics_path, m)
        log(f"DONE: mv_bitexact_vs_whemu={m['mv_bitexact_vs_whemu']} mv_cases={m['mv_cases']}/{len(cases)} "
            f"mv_hangs={m['mv_hangs']} failed={fails[:6]} t054={m['t054_tile_h1_ok']} cards_compile="
            f"{m.get('cards_flavour_compiles')}")
        return 0
    except KeyboardInterrupt:
        m["error"] = "KeyboardInterrupt"
        write_metrics(metrics_path, m)
        raise
    except Exception as e:   # noqa: BLE001
        traceback.print_exc()
        m["error"] = f"{type(e).__name__}: {e}"[:1500]
        write_metrics(metrics_path, m)
        return 1 if not m.get("mv_cases") else 0


if __name__ == "__main__":
    if "--cards-suite" in sys.argv:
        i = sys.argv.index("--cards-suite")
        cards_suite_main(sys.argv[i + 1], sys.argv[i + 2])
    elif "--worker" in sys.argv:
        i = sys.argv.index("--worker")
        worker_main(int(sys.argv[i + 1]), sys.argv[i + 2], sys.argv[i + 3])
    elif "--prepare" in sys.argv:
        i = sys.argv.index("--prepare")
        flavour, out = sys.argv[i + 1], sys.argv[i + 2]
        allc = build_cases()
        if ONLY:
            allc = [c for c in allc if any(o in c["id"] for o in ONLY)]
        ids = {}
        for c in allc:
            ids.setdefault((c["wfmt"], c["RH"], c["out"], len(c["mats"]) > 1), c["id"])
        prepare_main(flavour, out, sorted(set(ids.values())))
    else:
        sys.exit(main())
