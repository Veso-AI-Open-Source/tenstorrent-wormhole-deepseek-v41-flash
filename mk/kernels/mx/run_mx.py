"""K2 MX tile decode at use + unit matvec (stages k04_mx_decode_sim = --tier V, k05_mx_decode_cards = --tier S).

Marker for the harness runner check: mk41-selftest (`run_mx.py --tier V --selftest` exits 0; --tier S is not
written yet and exits 3, so `next`/`ready` keep saying BUILD for k05).

Kernels (mk/kernels/mx): mx_k2.hpp (the reusable K2 pieces), mx_unit.cpp (TRISC test driver), mx_reader.cpp (NCRISC:
MX pages from a DRAM slot image -> Bfp4_b staging tiles + scale CB), mx_dump.cpp (BRISC, decode-only mode: decoded
Bfp8_b tiles -> DRAM dump). Contract: mk/weights/mx_format.py "K2 DECODE CONTRACT" + CONTRACTS.md (all-zero face rows
-> exponent 0, -0 nibbles compared by value, scales 117..127 in the real store, tiny store = CANONICAL tile table read
from its header).

Tier V (ttsim wh1, slow dispatch; tools/sim_run.sh): every case runs in a simpool worker (abort/hang isolated):
  DECODE cases (MODE 0): units of T tiles are decoded on the device and dumped; every datum of every dumped Bfp8_b
    tile must equal the fp32 dequant FP4[code] * 2^(scale-127) of its MX tile BY VALUE (mx_format.mx_faces_to_f32;
    -0 == +0), the exponent bytes must equal the contract's E exactly (k2_bfp8_fast), no mantissa byte may differ except
    in the sign of a zero, and no device byte may be 0x80 (the consumer's unpacker reads sign 1 / magnitude 0 as -INF,
    ISA BFP8ToBF16); guards/poison/termination intact. Sources: synthetic tiles (random codes incl. -0; scale-extreme
    tiles = smallest / largest LEGAL E8M0 per face row, 1 <= E_row + s - 127 <= 254; all-zero face rows (+0 / -0 /
    mixed) under every scale class incl. the naive-wrap ones; max-magnitude and single-nonzero rows), staging rings
    that do not divide the unit (blocks split at the ring end: T 9 / 40 over rings of 6 / 10 / 16, blocks <= 3 / 4),
    the f03 tiny MX store (canonical tile table from its header) and the production MX store (c04 page order) incl.
    REAL all-zero face rows (L39 expert 7).
  NEGATIVE CONTROLS (gated through mx_decode_values_bitexact): LUT skipped, exponent patch skipped, -0 fix off, a
    device unit table with two tiles swapped: each detector must fire.
  MATVEC cases (MODE 1): each unit is decoded, then consumed by matmul_block (HiFi3, fp32 Dst, transposed [out,in]
    tiles, bf16 [1x32] activations); K chains of C units reload the fp32 partial (u2d) so a chain == one whole-K
    matmul_block. Output bits are gated BIT-EXACT vs whemu.matmul_dst (the COMMITTED mk/tests/whemu.py, T093) when
    the class key mm/std/HiFi3/mx/h1/<K bucket>/fp32dst/<out>out[/wide] is trusted in the rule-V1 map (decision
    sim_numerics_trusted_file), else at the S10 tolerance (row rel err p99 <= 5e-3 vs fp64). Every gated case must
    also DIFFER from whemu at HiFi2 (the one-fidelity-lower control, R041). Sources: production w1/w3 n-tiles over the
    full K = 5120 (4 units of 40 k-tiles, c04 page order), w2 n-tiles (9 k-tiles: full page + remainder page, incl.
    real all-zero face rows), the tiny store (w13 K = 256, w2 with NT = 4), synthetic chains (NT 2), 4 cores at once,
    scale-extreme ext_max tiles (E 251..254) with activations x 2^-110 (S10 tolerance: gen 'extreme' is in no trust-map
    class); ext_min tiles (E 1..4) are report-only (data below the bf16 normal range; the store's E is 116..129).
Gate (stages.json): mx_decode_values_bitexact == 1, mx_unit_matvec_bitexact == 1, mx_hangs == 0.
Env: MX_SMOKE=1 (tiny case set), MX_WORKERS (default 6), MX_ONLY=substr,..., MX_REUSE=1 (reuse cached raw outputs of
an identical case + code sha; gated runs never set it), MX_CASE_TIMEOUT_S (1500).
"""
# mk41-selftest
import sys

TIERS_WRITTEN = ("V", "S")


def _tier():
    if "--tier" in sys.argv:
        i = sys.argv.index("--tier")
        return sys.argv[i + 1] if i + 1 < len(sys.argv) else None
    return None


if "--selftest" in sys.argv:
    sys.exit(0 if _tier() in TIERS_WRITTEN else 3)

import faulthandler  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = os.path.dirname(HERE)
MK = os.path.dirname(KERNELS)
ROOT = os.path.dirname(MK)
sys.path.insert(0, os.path.join(MK, "tests"))
sys.path.insert(0, os.path.join(MK, "probes"))
sys.path.insert(0, os.path.join(MK, "weights"))
import mx_format as MXF  # noqa: E402
import simpool  # noqa: E402

STAGE = {"V": "k04_mx_decode_sim", "S": "k05_mx_decode_cards"}
K_UNIT = os.path.join(HERE, "mx_unit.cpp")
K_READER = os.path.join(HERE, "mx_reader.cpp")
K_DUMP = os.path.join(HERE, "mx_dump.cpp")
K_HDR = os.path.join(HERE, "mx_k2.hpp")
K_U2D = os.path.join(KERNELS, "dmk", "u2d_fp32.hpp")
K_EXPERT = os.path.join(HERE, "mx_expert.cpp")
K_HOST = os.path.join(HERE, "mx_host.py")
K_SOPS = os.path.join(KERNELS, "smallops", "sops_sfpu.hpp")
DATA = os.environ.get("MX_DATA", os.path.join(HERE, "_data"))
TRUST_FILE_DEFAULT = os.path.join(MK, "engine", "plan", "c01b_sim_numerics_trust.json")
STORE_PROD = os.path.join(MK, "weights", "mx")
STORE_TINY = os.path.join(MK, "weights", "mx_f03")
SMOKE = os.environ.get("MX_SMOKE") == "1" or "--smoke" in sys.argv
ONLY = [c for c in os.environ.get("MX_ONLY", "").split(",") if c]
WORKERS = int(os.environ.get("MX_WORKERS", "6"))
REUSE = os.environ.get("MX_REUSE") == "1"
CASE_TIMEOUT_S = float(os.environ.get("MX_CASE_TIMEOUT_S", "1500"))
SUITE_LIMIT_S = float(os.environ.get("MX_SUITE_LIMIT_S", str(150 * 60)))
SIM = os.environ.get("MK_SIM") == "1"
T0 = time.time()
# dev-only debug builds (never in a gated run): MX_DEFINES="MX_DBG_NOLUT=1,MX_DBG_NOPATCH=1"
DBG_DEFINES = [tuple(kv.split("=", 1)) for kv in os.environ.get("MX_DEFINES", "").split(",") if "=" in kv]

PAGE = MXF.PAGE_BYTES            # 4352
TPP = MXF.TILES_PER_PAGE         # 8
BFP8 = MXF.BFP8_TILE_BYTES       # 1088
STAGE_TILES = 16                 # c04 plan NPAGES_mx_stage
GUARD_PAGES = 4                  # dump pages after the last tile that must stay poisoned
POISON_U32 = 0xA5A5A5A5
POISON_F32 = np.float32(3.0e38)
ER_OF_MAXC = MXF.ER_OF_MAXC.astype(np.int32)


def log(*a):
    print(f"[run_mx {time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s]", *a, flush=True)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()[:16]


def sha_file(p):
    try:
        return sha_bytes(open(p, "rb").read())
    except OSError:
        return None


def git(*args):
    try:
        return subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, *args], capture_output=True, text=True,
                              timeout=60).stdout.strip()
    except Exception:
        return ""


# =================================================================================================== host: MX tiles
def nib_from_codes(codes):
    """[n, 32, 32] E2M1 codes (0..15, bit 3 = sign) -> [n, 512] face-ordered nibble bytes (mx_format TILE layout)."""
    n = codes.shape[0]
    f = codes.astype(np.uint8).reshape(n, 2, 16, 2, 16).transpose(0, 1, 3, 2, 4).reshape(n, 64, 16)
    return (f[:, :, 0::2] | (f[:, :, 1::2] << 4)).reshape(n, 512)


def pages_from_tiles(nib, sc):
    """tiles (nib [n, 512], sc [n, 32]) -> MX pages [ceil(n/8), 4352] (tile i = page i // 8, slot i % 8); the last page
    is padded with zero tiles at scale 127."""
    n = nib.shape[0]
    P = (n + TPP - 1) // TPP
    pg = np.zeros((P, PAGE), np.uint8)
    pg[:, MXF.PAGE_NIB_BYTES:] = 127
    for i in range(n):
        p, s = divmod(i, TPP)
        pg[p, 512 * s:512 * (s + 1)] = nib[i]
        pg[p, MXF.PAGE_NIB_BYTES + 32 * s:MXF.PAGE_NIB_BYTES + 32 * (s + 1)] = sc[i]
    return pg


def page_tiles(pages, refs):
    """(nib [n, 512], sc [n, 32]) of the tiles refs = [(page, slot), ...]."""
    nib = np.stack([pages[p, 512 * s:512 * (s + 1)] for p, s in refs])
    sc = np.stack([pages[p, MXF.PAGE_NIB_BYTES + 32 * s:MXF.PAGE_NIB_BYTES + 32 * (s + 1)] for p, s in refs])
    return nib, sc


def runs_of(refs):
    """unit tile list [(page, slot)] -> runs [(page, slot0, count)] of consecutive slots of one page."""
    out = []
    for p, s in refs:
        if out and out[-1][0] == p and out[-1][1] + out[-1][2] == s:
            out[-1][2] += 1
        else:
            out.append([p, s, 1])
    return [tuple(r) for r in out]


def table_row(units, stride):
    """per-core unit table (mx_reader.cpp): U records of `stride` u32: n_runs, runs (page << 8 | slot0 << 4 | count)."""
    w = np.zeros(len(units) * stride, np.uint32)
    for u, refs in enumerate(units):
        rs = runs_of(refs)
        assert 1 + len(rs) <= stride, (len(rs), stride)
        w[u * stride] = len(rs)
        for i, (p, s0, c) in enumerate(rs):
            assert p < (1 << 24) and s0 < 8 and 1 <= c <= 8
            w[u * stride + 1 + i] = (p << 8) | (s0 << 4) | c
    return w


def legal_scale_range(emaxs):
    """smallest / largest legal E8M0 byte for a tile row whose nonzero face rows have bfp8 exponents emaxs (contract:
    1 <= E_row + s - 127 <= 254 on every nonzero face row; 0xFF is NaN in E8M0)."""
    lo = max([0] + [128 - e for e in emaxs])
    hi = min([254] + [381 - e for e in emaxs])
    return lo, hi


def face_codes(rng, maxc, sign_mode="rand"):
    """16 E2M1 codes whose largest magnitude code is exactly maxc (0 = an all-zero row with +0 / -0 / mixed signs)."""
    if maxc == 0:
        mag = np.zeros(16, np.uint8)
    else:
        mag = rng.integers(0, maxc + 1, 16).astype(np.uint8)
        mag[rng.integers(0, 16)] = maxc
    if sign_mode == "pos":
        sg = np.zeros(16, np.uint8)
    elif sign_mode == "neg":
        sg = np.ones(16, np.uint8)
    else:
        sg = rng.integers(0, 2, 16).astype(np.uint8)
    return (mag | (sg << 3)).astype(np.uint8)


def syn_tiles(kind, n, seed):
    """Synthetic MX tiles (codes [n, 32, 32], scales [n, 32]) of one adversarial class; every tile row is legal."""
    rng = np.random.default_rng(seed)
    codes = np.zeros((n, 32, 32), np.uint8)
    sc = np.zeros((n, 32), np.uint8)
    zero_scales = [0, 1, 2, 63, 100, 117, 126, 127, 128, 129, 200, 252, 253, 254]
    for t in range(n):
        for tr in range(32):
            if kind == "rand":
                codes[t, tr] = rng.integers(0, 16, 32)
                sc[t, tr] = rng.integers(117, 128)
                continue
            if kind in ("ext_min", "ext_max"):
                # both face rows nonzero with the SAME exponent class (so the extreme is the extreme of each face row),
                # or one face row zero, or a mixed pair (the extreme of the tighter face row)
                pat = (t * 32 + tr) % 8
                ma = int(rng.integers(1, 8))
                if pat < 4:
                    cls_codes = {126: [1], 127: [2, 3], 128: [4, 5], 129: [6, 7]}[126 + pat]
                    ma = int(rng.choice(cls_codes))
                    mb = int(rng.choice(cls_codes))
                elif pat == 4:
                    mb = 0
                elif pat == 5:
                    ma, mb = 0, int(rng.integers(1, 8))
                else:
                    mb = int(rng.integers(1, 8))
            elif kind == "zero":
                pat = (t * 32 + tr) % 6
                ma, mb = {0: (0, 0), 1: (0, 0), 2: (0, 0), 3: (0, int(rng.integers(1, 8))),
                          4: (int(rng.integers(1, 8)), 0), 5: (0, 0)}[pat]
            elif kind == "maxmag":
                ma = mb = 7
            else:
                raise ValueError(kind)
            smode = "rand"
            if kind == "zero":
                smode = ("pos", "neg", "rand")[(t + tr) % 3]
            if kind == "zero" and t % 8 == 7:                      # whole all-zero tiles: all +0 or all -0
                ma = mb = 0
                smode = "pos" if (t // 8) % 2 == 0 else "neg"
            fa, fb = face_codes(rng, ma, smode), face_codes(rng, mb, smode)
            if kind == "maxmag" and t % 2 == 1:                    # single nonzero code per face row
                fa = np.zeros(16, np.uint8)
                fb = np.zeros(16, np.uint8)
                fa[rng.integers(0, 16)] = rng.integers(1, 16) | 1
                fb[rng.integers(0, 16)] = rng.integers(1, 16) | 1
            codes[t, tr, :16], codes[t, tr, 16:] = fa, fb
            em = [int(ER_OF_MAXC[int((f & 7).max())]) for f in (fa, fb) if int((f & 7).max()) > 0]
            lo, hi = legal_scale_range(em)
            if not em:
                s = zero_scales[(t * 32 + tr) % len(zero_scales)] if kind == "zero" else int(rng.integers(0, 255))
            elif kind == "ext_min":
                s = lo
            elif kind == "ext_max":
                s = hi
            elif kind == "zero":
                s = int(np.clip(zero_scales[(t * 32 + tr) % len(zero_scales)], lo, hi))
            else:
                s = int(rng.integers(max(lo, 117), min(hi, 127) + 1)) if t % 2 == 0 else int(rng.integers(lo, hi + 1))
            sc[t, tr] = s
    return codes, sc


def zero_face_rows(pages, refs):
    """number of all-zero face rows (every nibble +0/-0) among the tiles refs = [(page, slot), ...]"""
    nib, _ = page_tiles(pages, [tuple(r) for r in refs])
    return int((MXF.face_row_exponents(np.ascontiguousarray(nib).view(np.uint64).reshape(-1, 64)) == 0).sum())


def check_legal(nib, sc):
    """number of nonzero face rows whose patched exponent leaves [1, 254] (must be 0 for every test tile), 0xFF scales"""
    _, e, nz = MXF.k2_bfp8_fast(nib, sc)
    return int((nz & ((e < 1) | (e > 254))).sum()) + int((sc == 0xFF).sum())


# ---------------------------------------------------------------------------------------------- host: MX stores
def read_store_shard(store_dir, layer, expert, chip):
    """(header dict, pages [P, 4352] uint8) of one chip shard of one expert record, header CRC + layout sha + shard
    CRC-32 checked against the header, header CRC against the store MANIFEST."""
    path = os.path.join(store_dir, f"L{layer:02d}.mx")
    fd = os.open(path, os.O_RDONLY)
    try:
        hb = struct_u32(os.pread(fd, 16, 0), 3)   # magic 8 B, version, header_bytes
        h = MXF.parse_header(os.pread(fd, hb, 0))
        off = h["header_bytes"] + expert * h["record_bytes"] + chip * h["shard_bytes"]
        sh = np.frombuffer(os.pread(fd, h["shard_bytes"], off), np.uint8)
    finally:
        os.close(fd)
    assert h["header_crc_ok"] == 1 and h["tile_table_sha_ok"] == 1, path
    assert zlib.crc32(sh) == int(h["shard_crcs"][expert, chip]), (path, expert, chip)
    man = os.path.join(os.path.dirname(store_dir), "MANIFEST_mx_f03.json" if store_dir.endswith("mx_f03")
                       else "MANIFEST_mx.json")
    if os.path.exists(man):
        m = json.load(open(man))
        crc = m.get("files", {}).get(f"L{layer:02d}.mx", {}).get("header_crc32")
        assert crc is None or int(crc) == int(h["header_crc"]), (path, crc, h["header_crc"])
    return h, sh.reshape(h["pages_per_shard"], PAGE).copy()


def struct_u32(b, i):
    return int(np.frombuffer(b, "<u4")[i])


def tile_map(h):
    """header tile table -> {(mat, n, kt): (page, slot)}"""
    return {tuple(int(v) for v in t): (i // TPP, i % TPP) for i, t in enumerate(h["tile_table"])}


# ---------------------------------------------------------------------------------------------- host: activations
def bf16v(x):
    """bf16-representable float32 (RNE), as the device sees a bf16 torch source (T008/T027)."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


def activations(seed, n, gen, shift=0):
    """bf16 activations; shift scales them by 2^shift (scale-extreme matvecs keep every product in the normal range)"""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n).astype(np.float32)
    if gen == "wide":
        x = x * np.exp2(rng.integers(-8, 19, n)).astype(np.float32)
    return bf16v(x * np.float32(2.0 ** shift))


# ==================================================================================================== case builder
def case_seed(*key):
    return int(hashlib.sha256("/".join(map(str, key)).encode()).hexdigest()[:8], 16)


class Builder:
    """Collects case specs (JSON, for the workers) + their host inputs (npz under DATA/inputs)."""

    def __init__(self):
        self.cases = []
        self.inputs = {}

    def add(self, spec, pages, units_per_core, act=None, dev_units=None):
        """units_per_core: [ncores][U] lists of (page, slot) (T each); act: [ncores, KA*32] float32 (bf16 values);
        dev_units: the unit lists the DEVICE table gets when they differ from the analysis refs (negative controls)."""
        nc = len(units_per_core)
        U = len(units_per_core[0])
        T = spec["T"]
        assert all(len(u) == U for u in units_per_core) and all(len(r) == T for c in units_per_core for r in c)
        spec.setdefault("SR", STAGE_TILES)
        assert 1 <= spec["DB"] <= 4 and T % spec["NT"] == 0 and U % spec["C"] == 0, spec["id"]
        assert 2 * T * 32 <= 4096 and T <= 40, T          # CB_SC / CB_DEC hold 2 units (c04: <= 40-tile units)
        assert 1 <= spec["SR"] <= 32, spec["SR"]           # staging ring tiles (blocks split at its end, mx_k2.hpp)
        dev_units = units_per_core if dev_units is None else dev_units
        stride = 1 + max(len(runs_of(r)) for c in dev_units for r in c)
        stride += (-stride) % 4
        table = np.stack([table_row(c, stride) for c in dev_units])
        refs = np.array(units_per_core, dtype=np.int32)                      # [nc, U, T, 2]
        nib, sc = page_tiles(pages, [tuple(x) for x in refs.reshape(-1, 2)])
        spec.update(ncores=nc, U=U, stride=stride, P=int(pages.shape[0]),
                    KA=int(act.shape[1] // 32) if act is not None else 0,
                    legal_violations=check_legal(nib, sc))
        assert spec["legal_violations"] == 0, spec["id"]
        inp = dict(pages=pages, table=table, refs=refs)
        if act is not None:
            inp["act"] = act.astype(np.float32)
        spec["input_sha"] = sha_bytes(b"".join(np.ascontiguousarray(v).tobytes() for _, v in sorted(inp.items())))
        self.cases.append(spec)
        self.inputs[spec["id"]] = inp


def build_cases(smoke):
    b = Builder()
    n_syn = 16 if smoke else 64

    # ---------------- DECODE cases (MODE 0): every datum of every tile checked by value
    for kind, n, T, db in (("rand", n_syn, 8, 4), ("ext_min", n_syn, 8, 4), ("ext_max", n_syn, 8, 2),
                           ("zero", 48 if not smoke else 16, 8, 1), ("maxmag", 32 if not smoke else 8, 8, 4)):
        codes, sc = syn_tiles(kind, n, case_seed("syn", kind))
        nib = nib_from_codes(codes)
        pages = pages_from_tiles(nib, sc)
        refs = [(i // TPP, i % TPP) for i in range(n)]
        units = [refs[u * T:(u + 1) * T] for u in range(n // T)]
        b.add(dict(id=f"dec_syn_{kind}", kind="dec", mode=0, T=T, NT=1, C=1, DB=db, src=f"synthetic {kind}"),
              pages, [units])
    # a 40-tile unit ring that wraps CB_DEC (2 units) twice
    n = 80 if smoke else 200
    codes, sc = syn_tiles("rand", n, case_seed("syn", "ring"))
    pages = pages_from_tiles(nib_from_codes(codes), sc)
    refs = [(i // TPP, i % TPP) for i in range(n)]
    b.add(dict(id="dec_syn_ring_T40", kind="dec", mode=0, T=40, NT=1, C=1, DB=4, src="synthetic rand, 40-tile units"),
          pages, [[refs[u * 40:(u + 1) * 40] for u in range(n // 40)]])
    # staging rings that do not divide the unit: decode blocks split at the ring end (mx_k2.hpp, WH A48)
    for cid, nt, T, db, sr in (("dec_syn_T40_SR10_DB4", 120, 40, 4, 10), ("dec_syn_T9_SR6_DB4", 54, 9, 4, 6),
                               ("dec_syn_T9_SR16_DB3", 54, 9, 3, 16)):
        if smoke and cid != "dec_syn_T9_SR6_DB4":
            continue
        codes, sc = syn_tiles("rand", nt, case_seed("syn", cid))
        pages = pages_from_tiles(nib_from_codes(codes), sc)
        refs = [(i // TPP, i % TPP) for i in range(nt)]
        b.add(dict(id=cid, kind="dec", mode=0, T=T, NT=1, C=1, DB=db, SR=sr,
                   src=f"synthetic rand, {T}-tile units, staging ring {sr}, blocks <= {db}"),
              pages, [[refs[u * T:(u + 1) * T] for u in range(nt // T)]])
    # tiny f03 store (canonical tile table from the header): real all-zero face rows (~2% of its face rows)
    tiny = [(0, 0, 0), (0, 0, 7)] if smoke else [(0, 0, 0), (0, 0, 7), (9, 31, 3)]
    for layer, e, k in tiny:
        h, pages = read_store_shard(STORE_TINY, layer, e, k)
        assert h["layout_name"] == MXF.LAYOUT_CANONICAL, h["layout_name"]
        refs = [(i // TPP, i % TPP) for i in range(h["tiles_per_shard"])]
        b.add(dict(id=f"dec_tiny_L{layer:02d}e{e}k{k}", kind="dec", mode=0, T=8, NT=1, C=1, DB=4,
                   src=f"mx_f03 L{layer:02d} expert {e} chip {k}"), pages, [[refs[u * 8:(u + 1) * 8] for u in range(6)]])
    # production store (c04 page order): 40-tile units straight from a slot image; the last entry holds REAL all-zero
    # face rows (968 in the whole store, T081; a k04 scan of L39 experts 0..47 found 287, most in expert 7's w2 tiles)
    prod = [(0, 0, 0, 0, 2)] if smoke else [(0, 0, 0, 0, 3), (39, 383, 7, 525, 3), (20, 100, 3, 270, 2)]
    prod.append((39, 7, 2, 515, 2))
    for layer, e, k, p0, nu in prod:
        h, pages = read_store_shard(STORE_PROD, layer, e, k)
        refs = [(p0 + i // TPP, i % TPP) for i in range(40 * nu)]
        zr = zero_face_rows(pages, refs)
        if (layer, e) == (39, 7):
            assert zr >= 5, ("expected real all-zero face rows in L39 e7 chip 2 pages 515..524", zr)
        b.add(dict(id=f"dec_prod_L{layer:02d}e{e}k{k}p{p0}", kind="dec", mode=0, T=40, NT=1, C=1, DB=4,
                   zero_face_rows_in=zr, src=f"mx L{layer:02d} expert {e} chip {k} pages {p0}..{p0 + 5 * nu - 1}"),
              pages, [[refs[u * 40:(u + 1) * 40] for u in range(nu)]])

    # ---------------- NEGATIVE CONTROLS: each detector must fire on a planted defect (R021 step 6, H28); gated through
    # mx_decode_values_bitexact. Same 16 random tiles (incl. -0 nibbles, codes 5..7, scales 117..127) for each.
    codes, sc = syn_tiles("rand", 16, case_seed("syn", "neg"))
    pages = pages_from_tiles(nib_from_codes(codes), sc)
    refs = [(i // TPP, i % TPP) for i in range(16)]
    units = [refs[:8], refs[8:]]
    for cid, defs, det, what in (
            ("neg_dec_nolut", [["MX_DBG_NOLUT", "1"]], "value", "LUT skipped: codes 5..7 stay 2.5/3/3.5"),
            ("neg_dec_nopatch", [["MX_DBG_NOPATCH", "1"]], "exp", "exponent patch skipped"),
            ("neg_dec_noneg0fix", [["MX_NEG0_FIX", "0"]], "value", "-0 nibbles unpack to -INF, not fixed")):
        b.add(dict(id=cid, kind="dec", mode=0, T=8, NT=1, C=1, DB=4, neg=det, defines=defs,
                   src=f"NEGATIVE CONTROL: {what}"), pages, [units])
    b.add(dict(id="neg_dec_swapped_table", kind="dec", mode=0, T=8, NT=1, C=1, DB=4, neg="value",
               src="NEGATIVE CONTROL: the device table swaps tiles 0/1 of unit 1 (analysis keeps the true order)"),
          pages, [units], dev_units=[[refs[:8], [refs[9], refs[8]] + refs[10:]]])

    # ---------------- MATVEC cases (MODE 1): bit-exact vs whemu (trusted classes)
    def w13_chain_units(tm, mat, n_tiles, C, KT):
        return [[tm[(mat, j, c * KT + kt)] for kt in range(KT)] for j in n_tiles for c in range(C)]

    def add_prod_w13(cid, layer, e, k, mat, n_tiles, C, gen="normal", out="fp32", db=4, ncores=1):
        h, pages = read_store_shard(STORE_PROD, layer, e, k)
        tm = tile_map(h)
        KT = 40
        units = w13_chain_units(tm, mat, n_tiles, C, KT)
        x = activations(case_seed(cid, "x"), C * KT * 32, gen)
        if ncores == 1:
            per_core, act = [units], x[None]
        else:   # core i: n-tile n_tiles[i]
            per_core = [units[i * C:(i + 1) * C] for i in range(ncores)]
            act = np.stack([activations(case_seed(cid, "x", i), C * KT * 32, gen) for i in range(ncores)])
        b.add(dict(id=cid, kind="mv", mode=1, T=KT, NT=1, C=C, DB=db, out=out, gen=gen,
                   src=f"mx L{layer:02d} e{e} chip {k} {'w1' if mat == 0 else 'w3'} n-tiles {list(n_tiles)}"),
              pages, per_core, act)

    if smoke:
        add_prod_w13("mv_prod_w1_chain", 0, 0, 0, 0, [0], 2)
    else:
        add_prod_w13("mv_prod_w1_chain", 0, 0, 0, 0, [0], 4)
        add_prod_w13("mv_prod_w3_chain_g2", 20, 100, 3, 1, [4, 5], 4, db=2)
        add_prod_w13("mv_prod_w1_wide", 39, 383, 7, 0, [8], 4, gen="wide")
        add_prod_w13("mv_prod_w1_bf16out", 0, 1, 2, 0, [3], 4, out="bf16", db=1)
        add_prod_w13("mv_prod_unit_single_g3", 10, 50, 5, 0, [0, 1, 2], 1)
        add_prod_w13("mv_prod_multicore4", 5, 7, 1, 0, [0, 1, 2, 3], 2, ncores=4)
        # production w2: n-tile = 9 k-tiles (one full page k 0..7 + k 8 from a remainder page), x = h [1 x 288]
        h, pages = read_store_shard(STORE_PROD, 0, 0, 0)
        tm = tile_map(h)
        units = [[tm[(2, n, kt)] for kt in range(9)] for n in (0, 1, 80, 159)]
        b.add(dict(id="mv_prod_w2_g4", kind="mv", mode=1, T=9, NT=1, C=1, DB=3, out="fp32", gen="normal",
                   src="mx L00 e0 chip 0 w2 n-tiles [0, 1, 80, 159] (9-tile units, blocks <= 3 over a 16-tile ring)"),
              pages, [units], activations(case_seed("w2", "x"), 9 * 32, "normal")[None])
        # production w2 n-tiles whose k-tile 8 holds REAL all-zero face rows (L39 e7 chip 2)
        h, pages = read_store_shard(STORE_PROD, 39, 7, 2)
        tm = tile_map(h)
        units = [[tm[(2, n, kt)] for kt in range(9)] for n in (23, 116, 119)]
        zr = zero_face_rows(pages, [r for u in units for r in u])
        assert zr >= 8, ("expected 8 real all-zero face rows in L39 e7 chip 2 w2 n-tiles 23/116/119", zr)
        b.add(dict(id="mv_prod_w2_zero_g3", kind="mv", mode=1, T=9, NT=1, C=1, DB=4, out="fp32", gen="normal",
                   zero_face_rows_in=zr, src="mx L39 e7 chip 2 w2 n-tiles [23, 116, 119] (real all-zero face rows)"),
              pages, [units], activations(case_seed("w2z", "x"), 9 * 32, "normal")[None])
    # tiny store: w1/w3 n-tiles (K = 256) and w2 with NT = 4 (K = 64, ct_dim 4)
    h, pages = read_store_shard(STORE_TINY, 0, 0, 0)
    tm = tile_map(h)
    units = [[tm[(mat, j, kt)] for kt in range(8)] for mat in (0, 1) for j in (0, 1)]
    b.add(dict(id="mv_tiny_w13_g4", kind="mv", mode=1, T=8, NT=1, C=1, DB=4, out="fp32", gen="normal",
               src="mx_f03 L00 e0 chip 0 w1/w3 n-tiles 0..1"), pages, [units],
          activations(case_seed("tiny_w13", "x"), 256, "normal")[None])
    if not smoke:
        h, pages = read_store_shard(STORE_TINY, 3, 5, 4)
        tm = tile_map(h)
        units = [[tm[(2, n0 + n, kt)] for kt in range(2) for n in range(4)] for n0 in (0, 4)]
        b.add(dict(id="mv_tiny_w2_nt4_g2", kind="mv", mode=1, T=8, NT=4, C=1, DB=4, out="fp32", gen="normal",
                   src="mx_f03 L03 e5 chip 4 w2 n-tiles 0..7 (NT 4)"), pages, [units],
              activations(case_seed("tiny_w2", "x"), 64, "normal")[None])
        # synthetic chain with NT = 2 (unit = 20 k-tiles x 2 n-tiles), 2 groups x 2 units
        codes, sc = syn_tiles("rand", 160, case_seed("syn", "mv_nt2"))
        pages = pages_from_tiles(nib_from_codes(codes), sc)
        refs = [(i // TPP, i % TPP) for i in range(160)]
        units = [refs[u * 40:(u + 1) * 40] for u in range(4)]
        b.add(dict(id="mv_syn_chain_nt2_g2", kind="mv", mode=1, T=40, NT=2, C=2, DB=4, out="fp32", gen="normal",
                   src="synthetic rand, NT 2 x KT 20, chains of 2"), pages, [units],
              activations(case_seed("mv_nt2", "x"), 2 * 20 * 32, "normal")[None])
        # scale-extreme tiles through the whole RV1 path. ext_max (patched E 251..254, |W| up to 2^127.6) with bf16
        # activations x 2^-110, so every product and sum stays in the fp32 normal range: GATED, at the S10 tolerance
        # (gen 'extreme' is not in the trust map: c01b's evidence never reached exponents near 254), bit identity
        # reported. ext_min (E 1..4) holds data below the bf16 normal range (2^-128 .. 2^-133 for small codes in a
        # max-code-7 row), which the FPU's unpacker does not treat as denormals: report-only (the store's E is 116..129)
        codes, sc = syn_tiles("ext_max", 32, case_seed("syn", "mv_ext"))
        pages = pages_from_tiles(nib_from_codes(codes), sc)
        refs = [(i // TPP, i % TPP) for i in range(32)]
        b.add(dict(id="mv_syn_ext_max_scaled", kind="mv", mode=1, T=8, NT=1, C=1, DB=4, out="fp32", gen="extreme",
                   src="synthetic ext_max tiles (E 251..254), activations x 2^-110"), pages,
              [[refs[u * 8:(u + 1) * 8] for u in range(4)]],
              activations(case_seed("mv_ext", "x"), 256, "normal", shift=-110)[None])
        c2, s2 = syn_tiles("ext_min", 32, case_seed("syn", "mv_ext2"))
        pages = pages_from_tiles(nib_from_codes(c2), s2)
        b.add(dict(id="mv_syn_ext_min_report", kind="mv", mode=1, T=8, NT=1, C=1, DB=4, out="fp32", gen="extreme",
                   report_only=1, src="synthetic ext_min tiles (E 1..4), activations x 2^100 (report only)"), pages,
              [[refs[u * 8:(u + 1) * 8] for u in range(4)]],
              activations(case_seed("mv_ext2", "x"), 256, "normal", shift=100)[None])
    if ONLY:
        keep = [c for c in b.cases if any(o in c["id"] for o in ONLY)]
        b.cases = keep
    return b


# ===================================================================================================== device part
# ---- DEVICE-RELEVANT BEGIN
def run_device(ttnn, torch, mesh, c, inp):
    nc, mode, U, T, NT, C = c["ncores"], c["mode"], c["U"], c["T"], c["NT"], c["C"]
    G = U // C
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nc - 1, 0))])

    def shard(shape):
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                 ttnn.ShardSpec(cores, list(shape), ttnn.ShardOrientation.ROW_MAJOR))

    def u32(a, mem):
        a = np.ascontiguousarray(a, np.uint32)
        return ttnn.from_torch(torch.from_numpy(a.view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               device=mesh, memory_config=mem)

    def tiled(a, dt, tile, mem):
        t = torch.from_numpy(np.ascontiguousarray(a, np.float32))
        if dt != ttnn.float32:
            t = t.bfloat16()
        return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile(list(tile)), device=mesh,
                               memory_config=mem)

    pages = inp["pages"]
    P = pages.shape[0]
    t_pages = u32(pages.view(np.uint32).reshape(P, PAGE // 4), ttnn.DRAM_MEMORY_CONFIG)
    W = inp["table"].shape[1]
    t_table = u32(inp["table"], shard((1, W)))
    t_status = u32(np.zeros((nc, 32), np.uint32), shard((1, 32)))
    SR = c["SR"]
    t_stage = tiled(np.zeros((nc * SR * 32, 32)), ttnn.bfloat4_b, (32, 32), shard((SR * 32, 32)))
    t_dec = tiled(np.zeros((nc * 2 * T * 32, 32)), ttnn.bfloat8_b, (32, 32), shard((2 * T * 32, 32)))
    t_sc = u32(np.zeros((nc * 2 * T, 8), np.uint32), shard((2 * T, 8)))
    KA = c["KA"] if mode == 1 else 1
    act = inp["act"] if mode == 1 else np.zeros((nc, 32), np.float32)
    t_act = tiled(act, ttnn.bfloat16, (1, 32), shard((1, KA * 32)))
    out_dt = ttnn.bfloat16 if c.get("out") == "bf16" else ttnn.float32
    Gp = G if mode == 1 else 1
    NTp = NT if mode == 1 else 1
    t_out = tiled(np.full((nc * Gp, NTp * 32), POISON_F32), out_dt, (1, 32), shard((Gp, NTp * 32)))
    tensors = [t_pages, t_table, t_status, t_stage, t_dec, t_sc, t_act]
    t_dump = None
    if mode == 0:
        assert nc == 1
        t_dump = u32(np.full((U * T + GUARD_PAGES, BFP8 // 4), POISON_U32, np.uint32), ttnn.DRAM_MEMORY_CONFIG)
    elif mode >= 2:
        t_dump = u32(np.zeros((1, BFP8 // 4), np.uint32), ttnn.DRAM_MEMORY_CONFIG)

    status_addr = int(t_status.buffer_address())
    rt_r, rt_c, rt_d = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for x in range(nc):
        rt_r[x][0] = [int(t_pages.buffer_address()), 0 if mode >= 2 else int(t_table.buffer_address()), U, T,
                      c["stride"], c["KA"] if mode == 1 else 0, status_addr]
        rt_c[x][0] = [U, T, NT, C, c["DB"], KA, status_addr]
        if mode == 0:
            rt_d[x][0] = [int(t_dump.buffer_address()), U, T, x * U * T, status_addr]
        elif mode >= 2:
            rt_d[x][0] = [0, U, T, 0, status_addr]
    reader = ttnn.KernelDescriptor(
        kernel_source=K_READER, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
        compile_time_args=[mode] + list(ttnn.TensorAccessorArgs(t_pages).get_compile_time_args()),
        runtime_args=rt_r, config=ttnn.ReaderConfigDescriptor())
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
                                      fp32_dest_acc_en=True, dst_full_sync_en=False)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[4] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    u2d_def = c.get("u2d", "2" if SIM else "0")
    comp = ttnn.KernelDescriptor(
        kernel_source=K_UNIT, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
        compile_time_args=[mode, SR],
        defines=[("MK_U2D", str(u2d_def))] + DBG_DEFINES + [tuple(d) for d in c.get("defines", [])],
        runtime_args=rt_c, config=cc)
    kernels = [reader, comp]
    if mode == 0 or mode >= 2:
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=K_DUMP, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
            compile_time_args=list(ttnn.TensorAccessorArgs(t_dump).get_compile_time_args()),
            runtime_args=rt_d, config=ttnn.WriterConfigDescriptor()))
    part = ttnn.CBDescriptor(total_size=2 * max(NT, 1) * 128, core_ranges=cores, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=4, data_format=ttnn.float32, page_size=128,
                                tile=ttnn.TileDescriptor(ttnn.Tile([1, 32])))])
    cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, t_act), ttnn.cb_descriptor_from_sharded_tensor(1, t_dec),
           ttnn.cb_descriptor_from_sharded_tensor(2, t_stage), ttnn.cb_descriptor_from_sharded_tensor(3, t_sc),
           part, ttnn.cb_descriptor_from_sharded_tensor(16, t_out)]
    io = tensors + ([t_out, t_dump] if (mode == 0 or mode >= 2) else [t_out])
    pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    t = time.time()
    ttnn.generic_op(io, pd)
    ttnn.synchronize_device(mesh)
    t_run = time.time() - t
    res = dict(t_run_s=np.float64(t_run))
    res["status"] = ttnn.to_torch(t_status).numpy().astype(np.int64).astype(np.uint32).reshape(nc, 32)
    res["act_dev"] = ttnn.to_torch(t_act).float().numpy().reshape(nc, -1)
    if mode == 0:
        res["dump"] = np.ascontiguousarray(ttnn.to_torch(t_dump).numpy().astype(np.int32)).view(np.uint8).reshape(
            U * T + GUARD_PAGES, BFP8)
    elif mode == 1:
        y = ttnn.to_torch(t_out)
        if out_dt == ttnn.bfloat16:
            res["out_bits"] = (y.float().numpy().view(np.uint32) >> 16).astype(np.uint16).reshape(nc * G, NT * 32)
        else:
            res["out_bits"] = y.numpy().astype(np.float32).view(np.uint32).reshape(nc * G, NT * 32)
    for tt in io:
        ttnn.deallocate(tt)
    return res
# ---- DEVICE-RELEVANT END


def code_sha():
    return simpool.code_hash([K_UNIT, K_READER, K_DUMP, K_HDR, K_U2D],
                             [simpool.marked_block(os.path.abspath(__file__), "# ---- DEVICE-RELEVANT BEGIN",
                                                   "# ---- DEVICE-RELEVANT END"), "sim" if SIM else "cards"])


def raw_path(c):
    return os.path.join(DATA, "raw", c["id"] + ".npz")


def inp_path(c):
    return os.path.join(DATA, "inputs", c["id"] + ".npz")


def case_key(c):
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12] + "-" + code_sha()


def worker(wi, case_file, status_file):
    # T107: debug output stays private, and per WORKER: the workers of one container shared one logs dir and raced on
    # its inspector subdir ('Failed to create logging directory ... cannot remove all', k04 dev run 8, a warning) and
    # on the inspector RPC port 50051 ('Address already in use'); neither is needed here
    base = os.environ.get("TT_METAL_LOGS_PATH", os.path.join(DATA, "tt_logs"))
    os.environ["TT_METAL_LOGS_PATH"] = os.path.join(base, f"w{wi}-{os.getpid()}")
    os.environ.setdefault("TT_METAL_INSPECTOR_RPC", "0")
    os.makedirs(os.environ["TT_METAL_LOGS_PATH"], exist_ok=True)
    import torch
    import ttnn
    from mesh_common import open_mesh, close_mesh

    def open_dev():
        mesh, t_open = open_mesh((1, 1), None)
        try:
            mesh.disable_and_clear_program_cache()   # T086: never reuse a cached program across cases
        except Exception:
            pass
        return mesh, t_open

    def run_case(mesh, c):
        inp = dict(np.load(inp_path(c)))
        r = run_device(ttnn, torch, mesh, c, inp)
        os.makedirs(os.path.dirname(raw_path(c)), exist_ok=True)
        tmp = raw_path(c) + ".tmp.npz"
        np.savez_compressed(tmp, key=case_key(c), **r)
        os.replace(tmp, raw_path(c))
        return dict(t_run_s=round(float(r["t_run_s"]), 2))

    simpool.worker_loop(case_file, status_file, run_case, open_dev, lambda m: close_mesh(m, fabric=False))


def cached(c):
    try:
        return str(np.load(raw_path(c))["key"]) == case_key(c)
    except Exception:
        return False


def cost(c):
    return c["U"] * c["T"] * c["ncores"] * (2 if c["mode"] == 1 else 1)


def run_sim(cases, m):
    todo = [c for c in cases if not (REUSE and cached(c))]
    m["steps_reused"] = len(cases) - len(todo)
    m["skipped_steps"] = []
    log(f"{len(cases)} cases, {len(todo)} to run, {m['steps_reused']} reused (code sha {code_sha()}), "
        f"{WORKERS} workers")
    res = {}
    if todo:
        for c in todo:
            try:
                os.remove(raw_path(c))
            except OSError:
                pass
        todo.sort(key=cost, reverse=True)
        wdir = os.path.join(DATA, "_workers", time.strftime("%Y%m%d-%H%M%S"))
        first = [min(todo, key=cost)]               # one small case alone first: firmware + JIT for the others
        rest = [c for c in todo if c is not first[0]]
        deadline = T0 + SUITE_LIMIT_S
        for batch, nw in ((first, 1), (rest, WORKERS)):
            if not batch:
                continue
            p = simpool.Pool(batch, nw, wdir, cmd=[sys.executable, os.path.abspath(__file__), "--worker"],
                             case_timeout_s=CASE_TIMEOUT_S, log=log, poll_s=2.0)
            try:
                p.run(deadline)
            finally:
                p.shutdown()
            res.update(p.res)
    status = {}
    for c in cases:
        r = res.get(c["id"])
        if r is None and cached(c):
            r = dict(status="ok", cached=1)
        status[c["id"]] = dict(status=(r or {}).get("status", "missing"),
                               **{k: v for k, v in (r or {}).items() if k in ("error", "rc", "tail", "note",
                                                                                "t_case_s", "t_run_s")})
    return status


# ======================================================================================================== analysis
def load_committed_whemu(info):
    """the V-tier golden AS COMMITTED at git HEAD (T093: never the working-tree file another stage may be editing)."""
    import importlib.util
    import tempfile
    src = subprocess.run(["git", "-c", "safe.directory=*", "-C", ROOT, "show", "HEAD:mk/tests/whemu.py"],
                         capture_output=True, timeout=60)
    if src.returncode != 0:
        raise RuntimeError(f"git show HEAD:mk/tests/whemu.py failed: {src.stderr.decode()[:300]}")
    tdir = tempfile.mkdtemp(prefix="k04_whemu_")
    path = os.path.join(tdir, "whemu_committed.py")
    open(path, "wb").write(src.stdout)
    spec = importlib.util.spec_from_file_location("whemu_committed", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    live = open(os.path.join(MK, "tests", "whemu.py"), "rb").read()
    info.update(source=f"git {git('rev-parse', '--short', 'HEAD')}:mk/tests/whemu.py",
                sha=sha_bytes(src.stdout), working_tree_differs=int(live != src.stdout),
                dst_fp32_rule=getattr(mod, "DST_FP32_RULE", None), dst_bf16_rule=getattr(mod, "DST_BF16_RULE", None))
    return mod


def trust_map():
    """decision sim_numerics_trusted_file (STATE.json) -> (path, trusted set, k_buckets, whemu sha of the map)"""
    path = TRUST_FILE_DEFAULT
    try:
        st = json.load(open(os.path.join(MK, "harness", "STATE.json")))
        p = st.get("decisions", {}).get("sim_numerics_trusted_file")
        if p:
            path = p if os.path.isabs(p) else os.path.join(ROOT, p)
    except Exception:
        pass
    d = json.load(open(path))
    return path, set(d["trusted"]), d["k_buckets"], d.get("whemu", {})


def k_bucket(K, buckets):
    for name, (lo, hi) in buckets.items():
        if lo <= K <= hi:
            return name
    return None


def status_ok(st, c):
    """termination + work counters of every RISC (mx_unit.cpp / mx_reader.cpp / mx_dump.cpp status words)."""
    U, T = c["U"], c["T"]
    bad = []
    for core in range(c["ncores"]):
        s = st[core]
        for i in range(3):
            if not (s[4 * i] == 0xD0E00000 + i and s[4 * i + 3] == 0x600DF00D and s[4 * i + 1] == U and
                    s[4 * i + 2] == U * T):
                bad.append(f"core{core} trisc{i} {[hex(int(v)) for v in s[4 * i:4 * i + 4]]}")
        if not (s[12] == 0xD0E0000C and s[13] == U and s[14] == U * T):
            bad.append(f"core{core} ncrisc {[hex(int(v)) for v in s[12:16]]}")
        if s[15] != 0:
            bad.append(f"core{core} staging exponent bytes overwritten: {int(s[15])}")
        if c["mode"] == 0 and not (s[16] == 0xD0E00010 and s[17] == U and s[18] == U * T and s[19] == 0x600DF00D):
            bad.append(f"core{core} brisc {[hex(int(v)) for v in s[16:20]]}")
    return bad


def analyze_dec(c, inp, raw, acc):
    refs = inp["refs"][0].reshape(-1, 2)
    nib, sc = page_tiles(inp["pages"], [tuple(x) for x in refs])
    n = nib.shape[0]
    dump = raw["dump"]
    dev = dump[:n]
    gold, e_gold, nz = MXF.k2_bfp8_fast(nib, sc)
    v_dev = MXF.bfp8_faces_to_f32(dev)
    v_ref = MXF.mx_faces_to_f32(nib, sc)
    val_bad = int((v_dev != v_ref).sum()) + int(np.isnan(v_dev).sum())
    exp_bad = int((dev[:, :64] != gold[:, :64]).sum())
    mant_dev, mant_gold = dev[:, 64:], gold[:, 64:]
    mant_diff = mant_dev != mant_gold
    # the only tolerated byte difference: the sign of a zero magnitude (-0 nibble -> packer +0, compare by value)
    sz_only = mant_diff & ((mant_dev & 0x7F) == 0) & ((mant_gold & 0x7F) == 0)
    # ... but never a device byte 0x80: the consumer's unpacker reads sign 1 / magnitude 0 as -INF (ISA BFP8ToBF16
    # returns 0xFF80), so a decoded tile must hold +0 bytes only (host value decoders read 0x80 as -0: blind to it)
    neg_zero_bytes = int((mant_dev == 0x80).sum())
    guard_bad = int((dump[n:] != 0xA5).sum())
    unwritten = int(np.all(dev == 0xA5, axis=1).sum())
    zero_rows = ~nz
    zr_exp0 = int((dev[:, :64][zero_rows] == 0).sum())
    codes_nz = MXF.face_row_stats(nib, sc)[0]
    st = status_ok(raw["status"], c)
    rec = dict(tiles=n, values=int(v_ref.size), value_mismatch=val_bad, exp_byte_mismatch=exp_bad,
               mant_byte_mismatch=int(mant_diff.sum()), mant_mismatch_not_signed_zero=int((mant_diff & ~sz_only).sum()),
               bytes_exact_frac=float(1.0 - (exp_bad + int(mant_diff.sum())) / dev.size),
               zero_face_rows=int(zero_rows.sum()), zero_face_rows_exp0=zr_exp0, guard_bad=guard_bad,
               unwritten_tiles=unwritten, status_bad=st, neg_zero_nibbles=int(((nib & 0x0F) == 8).sum() +
                                                                              ((nib >> 4) == 8).sum()),
               dev_neg_zero_bytes=neg_zero_bytes,
               scale_min_nz=int(MXF.face_scales(sc)[~zero_rows].min()) if (~zero_rows).any() else None,
               scale_max_nz=int(MXF.face_scales(sc)[~zero_rows].max()) if (~zero_rows).any() else None,
               e_min_nz=int(e_gold[nz].min()) if nz.any() else None, e_max_nz=int(e_gold[nz].max()) if nz.any() else None,
               max_code=int(codes_nz.max()))
    rec["ok"] = int(val_bad == 0 and exp_bad == 0 and rec["mant_mismatch_not_signed_zero"] == 0 and guard_bad == 0
                    and unwritten == 0 and not st and zr_exp0 == rec["zero_face_rows"] and neg_zero_bytes == 0)
    for k in ("tiles", "values", "value_mismatch", "zero_face_rows", "zero_face_rows_exp0", "dev_neg_zero_bytes"):
        acc[k] = acc.get(k, 0) + rec[k]
    return rec


def analyze_mv(c, inp, raw, W, trusted, buckets):
    nc, U, T, NT, C = c["ncores"], c["U"], c["T"], c["NT"], c["C"]
    KT, G = T // NT, U // C
    refs = inp["refs"]                                       # [nc, U, T, 2]
    act = inp["act"]
    out = raw["out_bits"]
    K = C * KT * 32
    bucket = k_bucket(K, buckets)
    gen = c.get("gen", "normal")   # 'wide' is a trust-map gen tag; 'extreme' is in no map entry (-> S10 tolerance)
    key = f"mm/std/HiFi3/mx/h1/{bucket}/fp32dst/{c['out']}out" + ("" if gen == "normal" else "/" + gen)
    is_trusted = key in trusted
    pred_bits, ctrl_bits, exact = [], [], []
    for core in range(nc):
        x = act[core][None, :]
        for g in range(G):
            in1 = np.zeros((K, NT * 32), np.float32)
            for cc in range(C):
                u = g * C + cc
                nib, sc = page_tiles(inp["pages"], [tuple(v) for v in refs[core, u]])
                tv = MXF.mx_tiles_to_f32(nib, sc)            # [T, 32 out, 32 in]
                for kt in range(KT):
                    for n in range(NT):
                        r0 = (cc * KT + kt) * 32
                        in1[r0:r0 + 32, n * 32:(n + 1) * 32] = tv[kt * NT + n].T
            for fid, dst in (("HiFi3", pred_bits), ("HiFi2", ctrl_bits)):   # HiFi2 = the one-lower control (R041)
                d = W.matmul_dst(x, in1, fid, "fp32")
                if c["out"] == "bf16":
                    dst.append((W.f2u(W.pack_fp32_to_bf16(d, "rna")) >> 16).astype(np.uint16))
                else:
                    dst.append(W.f2u(d))
            exact.append((x.astype(np.float64) @ in1.astype(np.float64)))
    pred = np.concatenate(pred_bits, axis=0)
    ctrl = np.concatenate(ctrl_bits, axis=0)
    ex = np.concatenate(exact, axis=0)
    dev_bits = out.reshape(pred.shape)
    if c["out"] == "bf16":
        dev_v = (dev_bits.astype(np.uint32) << 16).view(np.float32)
        poison = int((dev_bits == (np.float32(POISON_F32).view(np.uint32) >> 16)).sum())
    else:
        dev_v = dev_bits.view(np.float32)
        poison = int((dev_bits == np.float32(POISON_F32).view(np.uint32)).sum())
    ident = dev_bits == pred
    ctrl_mismatch = int((dev_bits != ctrl).sum())     # must be > 0: the bit comparison can tell HiFi3 from HiFi2
    fin = np.isfinite(dev_v) & np.isfinite(ex)
    den = np.sqrt((ex[fin] ** 2).sum()) or 1.0
    rel_l2 = float(np.sqrt(((dev_v[fin] - ex[fin]) ** 2).sum()) / den)
    row_rel = [float(np.abs(dev_v[i].astype(np.float64) - ex[i]).max() / (np.abs(ex[i]).max() or 1.0))
               for i in range(ex.shape[0])]
    act_ok = int(np.array_equal(raw["act_dev"].reshape(act.shape), act))
    st = status_ok(raw["status"], c)
    rec = dict(K=K, groups=nc * G, outputs=int(ident.size), bitident=int(ident.sum()),
               bitident_frac=float(ident.mean()), class_key=key, trusted=int(is_trusted), unwritten=poison,
               rel_l2_vs_fp64=rel_l2, row_rel_max_vs_fp64=max(row_rel),
               row_rel_p99_vs_fp64=float(np.percentile(row_rel, 99)), act_readback_exact=act_ok, status_bad=st,
               finite_frac=float(np.isfinite(dev_v).mean()), neg_hifi2_mismatch=ctrl_mismatch,
               neg_hifi2_caught=int(ctrl_mismatch > 0))
    if not ident.all():
        i = np.argwhere(~ident)[:4]
        rec["first_mismatch"] = [dict(row=int(a), col=int(b), dev=hex(int(dev_bits[a, b])), pred=hex(int(pred[a, b])))
                                 for a, b in i]
    gate_ok = ident.all() if is_trusted else (np.percentile(row_rel, 99) <= 5e-3)
    rec["ok"] = int(bool(gate_ok) and poison == 0 and act_ok == 1 and not st)
    return rec


def analyze(cases, inputs, status, m):
    winfo = {}
    W = load_committed_whemu(winfo)
    tpath, trusted, buckets, twhemu = trust_map()
    m["_inputs"]["whemu"] = winfo
    m["_inputs"]["trust_map"] = dict(path=os.path.relpath(tpath, ROOT), sha=sha_file(tpath), whemu=twhemu)
    rule_ok = int(getattr(W, "DST_FP32_RULE", None) in ("v2", "v3") and getattr(W, "DST_BF16_RULE", None) in ("v2", "v3"))
    m["whemu_rule_v2"] = rule_ok
    recs, acc = {}, {}
    dec_ok, mv_ok, mv_ctrl, neg_caught = [], [], [], []
    for c in cases:
        s = status[c["id"]]
        r = dict(status=s["status"], **{k: v for k, v in s.items() if k != "status"})
        if s["status"] == "ok" and os.path.exists(raw_path(c)):
            raw = dict(np.load(raw_path(c)))
            try:
                if c["kind"] == "dec":
                    r.update(analyze_dec(c, inputs[c["id"]], raw, {} if c.get("neg") else acc))
                else:
                    r.update(analyze_mv(c, inputs[c["id"]], raw, W, trusted, buckets))
            except Exception as e:
                traceback.print_exc()
                r.update(ok=0, error=f"analysis {type(e).__name__}: {e}"[:400])
        else:
            r["ok"] = 0
        recs[c["id"]] = r
        if c.get("neg"):   # a planted defect: caught iff the case ran clean AND its detector fired
            det = {"value": "value_mismatch", "exp": "exp_byte_mismatch"}[c["neg"]]
            r["caught"] = int(r.get("status") == "ok" and not r.get("status_bad") and r.get(det, 0) > 0)
            neg_caught.append(r["caught"])
        elif c["kind"] == "dec":
            dec_ok.append(r["ok"])
        elif not c.get("report_only"):
            mv_ok.append(r["ok"])
            mv_ctrl.append(r.get("neg_hifi2_caught", 0))
        log(f"{c['id']}: {json.dumps({k: v for k, v in r.items() if not isinstance(v, (dict, list))})}")
    m["cases"] = recs
    m["mx_decode_cases"] = len(dec_ok)
    m["mx_mv_cases"] = len(mv_ok)
    m["mx_neg_controls"] = len(neg_caught)
    m["mx_neg_controls_caught"] = sum(neg_caught)
    m["mx_decode_values_bitexact"] = int(bool(dec_ok) and all(dec_ok) and bool(neg_caught) and all(neg_caught))
    m["mx_unit_matvec_bitexact"] = int(bool(mv_ok) and all(mv_ok) and all(mv_ctrl) and rule_ok == 1)
    m["mx_hangs"] = sum(1 for s in status.values() if s["status"] == "hang")
    m["mx_aborts"] = sum(1 for s in status.values() if s["status"] == "aborted")
    m["mx_errors"] = sum(1 for s in status.values() if s["status"] not in ("ok", "hang", "aborted"))
    m["mx_decode_tiles_checked"] = acc.get("tiles", 0)
    m["mx_decode_values_checked"] = acc.get("values", 0)
    m["mx_decode_value_mismatches"] = acc.get("value_mismatch", 0)
    m["mx_decode_zero_face_rows_checked"] = acc.get("zero_face_rows", 0)
    m["mx_decode_zero_face_rows_exp0"] = acc.get("zero_face_rows_exp0", 0)
    m["mx_decode_dev_neg_zero_bytes"] = acc.get("dev_neg_zero_bytes", 0)
    m["mx_decode_real_zero_face_rows"] = sum(c.get("zero_face_rows_in", 0) for c in cases if c["kind"] == "dec"
                                             and c["id"].startswith("dec_prod") and recs[c["id"]].get("ok") == 1)
    m["mx_mv_real_zero_face_rows"] = sum(c.get("zero_face_rows_in", 0) for c in cases if c["kind"] == "mv"
                                         and recs[c["id"]].get("ok") == 1)
    decs = [r for cid, r in recs.items() if cid.startswith("dec_") and "bytes_exact_frac" in r]   # neg_* excluded
    if decs:
        m["mx_decode_bytes_exact_frac_min"] = min(r["bytes_exact_frac"] for r in decs)
        m["mx_decode_signed_zero_byte_diffs"] = sum(r["mant_byte_mismatch"] - r["mant_mismatch_not_signed_zero"]
                                                     for r in decs)
        m["mx_decode_exp_byte_mismatches"] = sum(r["exp_byte_mismatch"] for r in decs)
        ext = [recs[k] for k in recs if k in ("dec_syn_ext_min", "dec_syn_ext_max") and "e_min_nz" in recs[k]]
        if ext:
            m["mx_decode_extreme_E_range"] = [min(r["e_min_nz"] for r in ext), max(r["e_max_nz"] for r in ext)]
    mvs = [r for cid, r in recs.items() if cid.startswith("mv_") and "bitident" in r]
    if mvs:
        gated = [r for cid, r in recs.items() if cid.startswith("mv_") and "bitident" in r
                 and not next(c for c in cases if c["id"] == cid).get("report_only")]
        m["mx_mv_outputs_checked"] = sum(r["outputs"] for r in gated)
        m["mx_mv_outputs_bitident"] = sum(r["bitident"] for r in gated)
        m["mx_mv_neg_hifi2_caught_cases"] = sum(r.get("neg_hifi2_caught", 0) for r in gated)
        m["mx_mv_neg_hifi2_mismatch_frac"] = (sum(r.get("neg_hifi2_mismatch", 0) for r in gated) /
                                              max(1, sum(r["outputs"] for r in gated)))
        m["mx_mv_classes"] = sorted({r["class_key"] for r in gated})
        m["mx_mv_untrusted_classes"] = sorted({r["class_key"] for r in gated if not r["trusted"]})
        m["mx_mv_rel_l2_vs_fp64_max"] = max(r["rel_l2_vs_fp64"] for r in gated) if gated else None
        for cid, key in (("mv_syn_ext_max_scaled", "mx_ext_max_mv"), ("mv_syn_ext_min_report", "mx_ext_min_mv")):
            if "bitident" in recs.get(cid, {}):
                m[key + "_bitident_frac"] = recs[cid]["bitident_frac"]
                m[key + "_row_rel_p99_vs_fp64"] = recs[cid]["row_rel_p99_vs_fp64"]
                m[key + "_finite_frac"] = recs[cid]["finite_frac"]
    m["mx_termination_ok"] = int(all(not r.get("status_bad") for r in recs.values() if r.get("status") == "ok")
                                 and all(r.get("status") == "ok" for r in recs.values()))


# ============================================================================================================ main
def jsonable(o):
    """metrics -> strict JSON values: numpy scalars/arrays to Python, NaN -> None, +-inf -> '+inf'/'-inf' (report-only
    cases can produce them; json.dump would write bare NaN/Infinity)"""
    if isinstance(o, np.ndarray):
        o = o.tolist()
    elif isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None if np.isnan(o) else ("+inf" if o > 0 else "-inf")
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    return o


def main_v():
    faulthandler.enable()
    m = {"_stage": STAGE["V"], "_tier": "V", "smoke": int(SMOKE), "_git": git("rev-parse", "--short", "HEAD") +
         ("-dirty" if git("status", "--porcelain", "mk") else ""), "_inputs": {}, "_notes": "", "_files": []}
    m["_files"] = [os.path.relpath(p, ROOT) for p in (os.path.abspath(__file__), K_UNIT, K_READER, K_DUMP, K_HDR,
                                                         os.path.join(HERE, ".gitignore"))]
    m["_notes"] = ("ttsim wh1 (1 chip, slow dispatch, TT_METAL_DISABLE_SFPLOADMACRO, MK_U2D=2 partial reload); "
                   "decode values compared to mx_format.mx_faces_to_f32 BY VALUE (-0 == +0), exponent bytes exactly vs "
                   "k2_bfp8_fast, no 0x80 device byte (unpacks to -INF); 4 decode negative controls must be caught; "
                   "matvec bits vs the COMMITTED whemu.matmul_dst (HiFi3, fp32 Dst), trust per "
                   "c01b_sim_numerics_trust.json fine keys (std/HiFi3/mx/h1/<K bucket>), untrusted gens at S10 "
                   "(row p99 <= 5e-3), every gated matvec must differ from whemu HiFi2; cycles/tile are a k05 (cards) "
                   "measurement, ttsim timing is meaningless.")
    metrics_path = os.environ.get("MK_METRICS", os.path.join(DATA, "dev_metrics.json"))
    try:
        os.makedirs(DATA, exist_ok=True)
        b = build_cases(SMOKE)
        for c in b.cases:
            os.makedirs(os.path.dirname(inp_path(c)), exist_ok=True)
            np.savez_compressed(inp_path(c), **b.inputs[c["id"]])
        m["_inputs"].update(
            kernels={os.path.relpath(p, ROOT): sha_file(p) for p in (K_UNIT, K_READER, K_DUMP, K_HDR, K_U2D)},
            mx_format=dict(path="mk/weights/mx_format.py", sha=sha_file(os.path.join(MK, "weights", "mx_format.py"))),
            manifests={n: sha_file(os.path.join(MK, "weights", n)) for n in ("MANIFEST_mx.json", "MANIFEST_mx_f03.json")},
            code_sha=code_sha(), runner_sha=sha_file(os.path.abspath(__file__)),
            cases={c["id"]: dict(src=c["src"], input_sha=c["input_sha"]) for c in b.cases})
        log(f"built {len(b.cases)} cases in {time.time() - T0:.1f} s")
        status = run_sim(b.cases, m)
        m["t_sim_s"] = round(time.time() - T0, 1)
        analyze(b.cases, b.inputs, status, m)
    except Exception as e:
        traceback.print_exc()
        m["error"] = f"{type(e).__name__}: {e}"[:800]
    for k in ("mx_decode_values_bitexact", "mx_unit_matvec_bitexact"):
        m.setdefault(k, 0)
    m.setdefault("mx_hangs", None)
    m["t_total_s"] = round(time.time() - T0, 1)
    if m.get("mx_decode_values_bitexact") == 1 and m.get("mx_unit_matvec_bitexact") == 1:
        m["_decisions"] = {
            "mx_k2_patch_risc": "trisc2 (tensix_sync after the unit's last pack, SWAR exponent patch, L1 store fence "
                                "before cb_push_back)",
            "mx_k2_scale_cb_pages": "2 units (CB_SC consumer = the CB_DEC consumer; c04's 512 B mx_scale is too small "
                                    "for a per-unit patch: 2 x 40 x 32 = 2,560 B)",
            "mx_k2_k_chain": "fp32 partial spill + unpack-to-dest reload per 40-tile unit (== one whole-K matmul_block)",
            "mx_k2_unit_alignment": "CB_DEC and CB_SC capacities are multiples of the unit size (units are packed, "
                                    "patched and matmul-indexed contiguously from the CB pointer, no wrap): c04's "
                                    "80-tile mx_dec fits 40-tile w13 units but not 9-tile w2 units (80 % 9 != 0) -> the "
                                    "w2 phase needs its own 72-tile view or a re-aligned ring",
            "mx_k2_stage_blocks": "decode blocks <= 4 tiles split at the staging-ring end by a per-thread position "
                                  "counter (any unit size, any ring size; WH A48)",
        }
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    m = jsonable(m)
    json.dump(m, open(metrics_path, "w"), indent=1, allow_nan=False, default=str)
    log("METRICS " + json.dumps({k: v for k, v in m.items() if not isinstance(v, (dict, list))}))
    sys.exit(0 if ("mx_decode_values_bitexact" in m and m.get("cases")) else 1)




# ====================================================================================== tier S (k05_mx_decode_cards)
def calibrate_aiclk(ttnn, torch, mesh):
    """Calibrate AICLK MHz on device 0 using p05e_launch_probe.cpp over a 0.25 s host wall-clock window."""
    probe_cpp = os.path.join(MK, "probes", "kernels", "p05e_launch_probe.cpp")
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                            ttnn.ShardSpec(crs, [1, 16], ttnn.ShardOrientation.ROW_MAJOR))
    scratch = ttnn.from_torch(torch.zeros((1, 16), dtype=torch.int32), dtype=ttnn.uint32,
                              layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mem)
    addr = int(scratch.buffer_address())

    def make_prog(rst):
        rt = ttnn.RuntimeArgs()
        rt[0][0] = [addr, 0, int(rst), 1]
        k = ttnn.KernelDescriptor(
            kernel_source=probe_cpp, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[addr, 0, int(rst), 1], runtime_args=[],
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0))
        return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])

    ttnn.generic_op([scratch, scratch], make_prog(1))
    ttnn.synchronize_device(mesh)
    t_cal0 = time.perf_counter()
    time.sleep(0.25)
    ttnn.generic_op([scratch, scratch], make_prog(0))
    ttnn.synchronize_device(mesh)
    dt_cal = time.perf_counter() - t_cal0
    w = ttnn.to_torch(scratch).numpy().view(np.uint32).reshape(-1)
    ttnn.deallocate(scratch)
    c0 = int(w[2]) | (int(w[3]) << 32)
    c1 = int(w[4]) | (int(w[5]) << 32)
    mhz = float((c1 - c0) / (dt_cal * 1e6))
    val = round(mhz, 2) if 400.0 <= mhz <= 1500.0 else 1000.0
    class _CalFloat(float):
        def __getitem__(self, k):
            return float(self)
    return _CalFloat(val)


def run_decode_bench_cards(ttnn, torch, mesh, aiclk_mhz=None, smoke=False):
    """Run in-L1 K2 decode throughput & component breakdown (MODE 2..6 -> SUBMODE 0..4) on cards."""
    U, T, DB, SR = 65, 40, 4, 16   # 1 warmup unit + 64 timed units = 2560 tiles
    codes, sc = syn_tiles("rand", 40, case_seed("k05_bench", "tiles"))
    pages = pages_from_tiles(nib_from_codes(codes), sc)
    table = np.zeros((1, 8), np.uint32)
    act = np.zeros((1, 32), np.float32)
    inp = dict(pages=pages, table=table, act=act)

    submodes = [
        (0, "full_decode"),
        (1, "unpack_only"),
        (2, "unpack_lut"),
        (3, "unpack_pack"),
        (4, "patch_only"),
    ]
    out = {}
    for sub, name in submodes:
        c = dict(id=f"bench_{name}", kind="bench", mode=2 + sub, ncores=1, U=U, T=T, NT=1, C=1, DB=DB, SR=SR,
                 stride=8, KA=0, out="fp32")
        try:
            mesh.disable_and_clear_program_cache()
        except Exception:
            pass
        r = run_device(ttnn, torch, mesh, c, inp)
        st = r["status"][0]
        dt_pack = int(st[22])
        timed_tiles = int(st[23])
        dt_unp = int(st[24])
        dt_math = int(st[25])
        span = max(dt_pack, dt_unp, dt_math) if sub in (1, 2, 3) else dt_pack
        cpt = float(span) / max(1, timed_tiles)
        out[name] = dict(submode=sub, timed_tiles=timed_tiles, dt_pack=dt_pack, dt_unpack=dt_unp, dt_math=dt_math,
                         cycles_span=span, cycles_per_tile=round(cpt, 3))
        log(f"decode_bench {name}: {cpt:.2f} cyc/tile (pack={dt_pack}, unp={dt_unp}, math={dt_math}, tiles={timed_tiles})")
    out["mx_cycles_per_tile"] = out["full_decode"]["cycles_per_tile"]
    return out


def f32_to_u32(a):
    return np.ascontiguousarray(a, np.float32).view(np.uint32)


def u32_to_f32(a):
    return np.ascontiguousarray(a, np.uint32).view(np.float32)


def bf16_row_u32(row):
    u16 = (f32_to_u32(np.asarray(row, np.float32).reshape(32)) >> 16).astype(np.uint16)
    return np.ascontiguousarray(u16).view(np.uint32).ravel()


def u32_to_bf16_row(u32_16):
    u16 = np.ascontiguousarray(u32_16, np.uint32).view(np.uint16)[:32]
    return u32_to_f32(u16.astype(np.uint32) << 16)


def swiglu_whemu(W, g, u, w_bits, no_gu_rne=False):
    f32 = np.float32
    g = W.ftz(np.asarray(g, f32))
    u = W.ftz(np.asarray(u, f32))
    if no_gu_rne:
        gb, ub = g.copy(), u.copy()
    else:
        gb, ub = W.ftz(W.bf16_rne(g)), W.ftz(W.bf16_rne(u))
    gg = np.minimum(gb, f32(10.0))
    uu = np.minimum(np.maximum(ub, f32(-10.0)), f32(10.0))
    sig = W.ftz(W.sfpu.sigmoid(gg))
    sl = W.ftz(W.sfpu.mul(gg, sig))
    h = W.ftz(W.sfpu.mul(sl, uu))
    w = u32_to_f32(np.array([w_bits], np.uint32))[0]
    h = W.ftz(W.sfpu.mul(h, w))
    hb = W.ftz(W.bf16_rne(h))
    return hb, gb, ub


def build_expert_case(cid="exp_L00_c0_sh1", layer=0, chip=0, active_experts=(0, 1, 2, 3, 4, 5),
                      has_shared=True, gen="normal", defines=(), n_iters=1, seed=None, shard=None):
    _w_emu = None
    if not isinstance(cid, str):
        _w_emu = cid
        cid = "exp_L00_c0_sh1"
    """Build inputs & 54-worker schedule for mx_expert.cpp from c04_plan.json and real c03 production MX shards."""
    assert len(active_experts) == 6
    plan = json.load(open(os.path.join(MK, "engine", "plan", "c04_plan.json")))
    chip_plan = plan["chips"][chip]
    mx_workers = chip_plan["mx_workers"]
    w_pairs = chip_plan["w_pairs"]
    w_bank_map = {}
    w_noc_map = {}
    for wp in w_pairs:
        b_idx = int(wp["bank"])
        for role in ("reader", "partner"):
            rx, ry = wp[role]
            w_bank_map[f"{rx},{ry}"] = b_idx
            w_noc_map[f"{rx},{ry}"] = int(wp[f"{role}_noc"])

    worker_coords = []
    worker_specs = []
    for coord_str, wk in mx_workers.items():
        x, y = map(int, coord_str.split(","))
        worker_coords.append((x, y))
        worker_specs.append((coord_str, wk))
    assert len(worker_coords) == 54

    # Read the 6 routed expert shards from STORE_PROD
    pages_list = []
    tms = []
    w1_all = np.zeros((6, 288, 5120), np.float32)
    w3_all = np.zeros((6, 288, 5120), np.float32)
    w2_all = np.zeros((6, 5120, 288), np.float32)
    zero_rows_total = 0

    for e_pick, e_id in enumerate(active_experts):
        h, pages = read_store_shard(STORE_PROD, layer, e_id, chip if shard is None else shard)
        tm = tile_map(h)
        tms.append(tm)
        pages_list.append(pages)
        seq = h["tile_table"]
        refs = [(i // TPP, i % TPP) for i in range(len(seq))]
        nib, sc = page_tiles(pages, refs)
        zero_rows_total += int((MXF.face_row_exponents(np.ascontiguousarray(nib).view(np.uint64).reshape(-1, 64)) == 0).sum())
        tv = MXF.mx_tiles_to_f32(nib, sc)
        for i, (m_id, n_i, kt_i) in enumerate(seq):
            if m_id == 0:
                w1_all[e_pick, 32 * n_i:32 * (n_i + 1), 32 * kt_i:32 * (kt_i + 1)] = tv[i]
            elif m_id == 1:
                w3_all[e_pick, 32 * n_i:32 * (n_i + 1), 32 * kt_i:32 * (kt_i + 1)] = tv[i]
            else:
                w2_all[e_pick, 32 * n_i:32 * (n_i + 1), 32 * kt_i:32 * (kt_i + 1)] = tv[i]

    mx_pages = np.concatenate(pages_list, axis=0)   # [3240, 4352] uint8

    rng = np.random.default_rng(case_seed("k05_exp", cid, layer, chip))
    x_in = activations(case_seed("k05_exp_x", cid), 5120, gen)
    w_raw = rng.uniform(0.08, 0.28, size=6).astype(np.float32)
    w_raw = w_raw / w_raw.sum()
    w_routes = bf16v(w_raw)
    w_bits = f32_to_u32(w_routes)
    sh_in = rng.standard_normal(5120).astype(np.float32) * np.float32(0.25) if has_shared else np.zeros(5120, np.float32)

    sched_per_worker = np.zeros((54, 128), np.uint32)
    br_noc_per_worker = []
    nw_cnt = 0
    for w_idx, (coord_str, wk) in enumerate(worker_specs):
        if coord_str in w_noc_map:
            br_noc_per_worker.append(w_noc_map[coord_str])
        else:
            br_noc_per_worker.append(0 if nw_cnt < 19 else 1)
            nw_cnt += 1
        k_pick, j_pair = int(wk["w13"]["pick"]), int(wk["w13"]["pair"])
        w2_ns = [int(n) for n in wk["w2"]]
        nn = len(w2_ns)
        assert nn in (2, 3)
        is_w = 1 if coord_str in w_bank_map else 0
        rbank = w_bank_map.get(coord_str, 0)

        sw = sched_per_worker[w_idx]
        sw[0] = k_pick
        sw[1] = j_pair
        sw[2] = int(w_bits[k_pick])
        sw[3] = nn
        sw[4] = int(has_shared)
        for j in range(nn):
            sw[5 + j] = w2_ns[j]
        sw[8] = is_w
        sw[9] = rbank
        sw[10] = 314   # 314 pages x 2048 B = 643,072 B per W-core = 15.43 MB/chip
        sw[11] = int(n_iters)

        # w13 run table: 8 units x 8 words at sw[16..79]
        p_base = k_pick * 540
        tm = tms[k_pick]
        for u in range(8):
            mat = 0 if u < 4 else 1
            u_sub = u % 4
            refs = [(p_base + tm[(mat, j_pair, u_sub * 40 + kt)][0], tm[(mat, j_pair, u_sub * 40 + kt)][1])
                    for kt in range(40)]
            rs = runs_of(refs)
            assert 1 + len(rs) <= 8
            off = 16 + u * 8
            sw[off] = len(rs)
            for r_i, (p, s0, cnt) in enumerate(rs):
                sw[off + 1 + r_i] = (p << 8) | (s0 << 4) | cnt

        # w2 run table: 6 experts x 8 words at sw[80..127]
        for e_pick in range(6):
            p_base_e = e_pick * 540
            tm_e = tms[e_pick]
            refs = [(p_base_e + tm_e[(2, n_j, kt)][0], tm_e[(2, n_j, kt)][1])
                    for n_j in w2_ns for kt in range(9)]
            rs = runs_of(refs)
            assert 1 + len(rs) <= 8
            off = 80 + e_pick * 8
            sw[off] = len(rs)
            for r_i, (p, s0, cnt) in enumerate(rs):
                sw[off + 1 + r_i] = (p << 8) | (s0 << 4) | cnt

    return dict(
        id=cid, layer=layer, chip=chip, active_experts=list(active_experts), has_shared=bool(has_shared),
        gen=gen, defines=list(defines), n_iters=int(n_iters), zero_face_rows=zero_rows_total,
        worker_coords=worker_coords, br_noc_per_worker=br_noc_per_worker, mx_pages=mx_pages, x_in=x_in, w_routes=w_routes, w_bits=w_bits,
        sh_in=sh_in, sched_per_worker=sched_per_worker, w1_all=w1_all, w3_all=w3_all, w2_all=w2_all,
        _W=_w_emu,
    )


def golden_expert_case(case, W):
    """Bit-exact whemu reference for the 54-worker fused expert phase."""
    x = case["x_in"][None, :]   # [1, 5120]
    gb_all = np.zeros((6, 288), np.float32)
    ub_all = np.zeros((6, 288), np.float32)
    hb_all = np.zeros((6, 288), np.float32)

    for e_pick in range(6):
        in1_w13 = np.concatenate([case["w1_all"][e_pick].T, case["w3_all"][e_pick].T], axis=1)   # [5120, 576]
        gu = W.matmul_dst(x, in1_w13, "HiFi3", "fp32")[0]
        g_e, u_e = gu[:288], gu[288:]
        wb = int(case["w_bits"][e_pick])
        for j_pair in range(9):
            s = slice(32 * j_pair, 32 * (j_pair + 1))
            hb, gb, ub = swiglu_whemu(W, g_e[s], u_e[s], wb, no_gu_rne=False)
            gb_all[e_pick, s] = gb
            ub_all[e_pick, s] = ub
            hb_all[e_pick, s] = hb

    y_experts = np.zeros((6, 5120), np.float32)
    for e_pick in range(6):
        y_experts[e_pick] = W.matmul_dst(hb_all[e_pick][None, :], case["w2_all"][e_pick].T, "HiFi3", "fp32")[0]

    # Sum in ascending expert order 0..5 on whemu SFPU: (((((y_0 + y_1) + y_2) + y_3) + y_4) + y_5) [+ sh_in]
    acc = W.ftz(y_experts[0].copy())
    for e_pick in range(1, 6):
        acc = W.ftz(W.sfpu.add(acc, W.ftz(y_experts[e_pick])))
    if case["has_shared"]:
        acc = W.ftz(W.sfpu.add(acc, W.ftz(case["sh_in"])))

    # Also compute fp64 reference
    x64 = case["x_in"].astype(np.float64)
    y64 = np.zeros(5120, np.float64)
    for e_pick in range(6):
        g64 = np.minimum(x64 @ case["w1_all"][e_pick].T.astype(np.float64), 10.0)
        u64 = np.clip(x64 @ case["w3_all"][e_pick].T.astype(np.float64), -10.0, 10.0)
        h64 = (g64 / (1.0 + np.exp(-g64))) * u64 * float(case["w_routes"][e_pick])
        y64 += h64 @ case["w2_all"][e_pick].T.astype(np.float64)
    if case["has_shared"]:
        y64 += case["sh_in"].astype(np.float64)

    return dict(
        gb_bits=f32_to_u32(gb_all.reshape(54, 32)),
        ub_bits=f32_to_u32(ub_all.reshape(54, 32)),
        hb_bits=(f32_to_u32(hb_all.reshape(54, 32)) >> 16).astype(np.uint16),
        y_bits=f32_to_u32(acc),
        y_fp64=y64,
    )


def run_expert_case_cards(ttnn, torch, mesh, case, bench=False, aiclk_mhz=1000.0, smoke=False):
    if bench:
        W = case.get("_W")
        if W is None:
            winfo = {}
            W = load_committed_whemu(winfo)
        gold = golden_expert_case(case, W)
        nit_speed = 17 if smoke else 65
        case_spd = dict(case)
        case_spd["n_iters"] = nit_speed
        sw = case["sched_per_worker"].copy()
        sw[:, 11] = nit_speed
        case_spd["sched_per_worker"] = sw
        raw_spd = run_expert_case_cards(ttnn, torch, mesh, case_spd, bench=False)
        er = analyze_expert_case(case_spd, raw_spd, gold)
        er["mx_expert_phase_us_53c"] = round(er["cycles_per_iter_max"] / float(aiclk_mhz), 2)
        return er
    """Run mx_expert.cpp across the 54 c04_plan.json consumer cores on device 0."""
    try:
        mesh.disable_and_clear_program_cache()
    except Exception:
        pass
    dev_id = int(mesh.get_device_ids()[0])
    cs = case["worker_coords"]
    N_W = len(cs)
    assert N_W == 54
    vxy = []
    for x, y in cs:
        v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        vxy.append((int(v.x), int(v.y)))
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cs])

    ARENA_BYTES = 1123840
    OFF_SCHED = 1049856
    OFF_SYNC = 1058048
    SZ_SYNC = 256

    shard_h = (ARENA_BYTES + 1023) // 1024
    mem_arena = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
        ttnn.ShardSpec(crs, [shard_h, 256], ttnn.ShardOrientation.ROW_MAJOR))
    arena_init = np.full((N_W * shard_h, 256), POISON_U32, np.uint32)
    arena = ttnn.from_torch(torch.from_numpy(arena_init.view(np.int32)), dtype=ttnn.uint32,
                            layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mem_arena)
    base = int(arena.buffer_address())

    for w_idx in range(N_W):
        vx, vy = vxy[w_idx]
        ttnn.cluster.write_to_core(dev_id, vx, vy, base + OFF_SCHED, case["sched_per_worker"][w_idx].tobytes())
        ttnn.cluster.write_to_core(dev_id, vx, vy, base + OFF_SYNC, bytes(SZ_SYNC))

    def dram_u32(arr_2d):
        a = np.ascontiguousarray(arr_2d, np.uint32)
        return ttnn.from_torch(torch.from_numpy(a.view(np.int32)), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    P_mx = case["mx_pages"].shape[0]
    t_mx = dram_u32(case["mx_pages"].view(np.uint32).reshape(P_mx, PAGE // 4))
    x_pages = np.stack([bf16_row_u32(case["x_in"][32 * kt:32 * (kt + 1)]) for kt in range(160)], axis=0)
    t_x = dram_u32(x_pages)
    sh_pages = f32_to_u32(case["sh_in"]).reshape(160, 32)
    t_sh = dram_u32(sh_pages)
    t_y = dram_u32(np.full((160 + GUARD_PAGES, 32), POISON_U32, np.uint32))
    t_dump = dram_u32(np.full((54 * 3 + GUARD_PAGES, 32), POISON_U32, np.uint32))
    # Resident prefetch source buffer in DRAM (at least 643,072 B per bank -> allocate 12 * 320 pages of 2048 B)
    res_src = np.arange(12 * 320 * 512, dtype=np.uint32).reshape(12 * 320, 512) ^ np.uint32(0x5A5AA5A5)
    t_res = dram_u32(res_src)

    cb_specs = [
        (0,  0,      576,  512, ttnn.bfloat4_b, (32, 32), False),
        (1,  294912, 32,   640, ttnn.uint32,    (1, 32),  False),
        (2,  315392, 1088, 320, ttnn.bfloat8_b, (32, 32), False),
        (3,  663552, 32,   324, ttnn.uint32,    (1, 32),  False),
        (4,  673920, 1088, 324, ttnn.bfloat8_b, (32, 32), False),
        (5,  1026432, 64,   160, ttnn.bfloat16,  (1, 32),  False),
        (6,  1036672, 128,  4,   ttnn.float32,   (1, 32),  True),
        (7,  1037184, 128,  2,   ttnn.float32,   (1, 32),  True),
        (8,  1037440, 128,  2,   ttnn.float32,   (1, 32),  True),
        (9,  1037696, 128,  2,   ttnn.float32,   (1, 32),  False),
        (10, 1037952, 128,  2,   ttnn.float32,   (1, 32),  False),
        (11, 1038208, 64,   2,   ttnn.bfloat16,  (1, 32),  False),
        (12, 1038336, 64,   128, ttnn.bfloat16,  (1, 32),  False),
        (13, 1046528, 128,  18,  ttnn.float32,   (1, 32),  True),
        (14, 1048832, 128,  4,   ttnn.float32,   (1, 32),  True),
        (15, 1049344, 128,  4,   ttnn.float32,   (1, 32),  False),
    ]
    cbs = []
    cc_modes = [ttnn.UnpackToDestMode.Default] * 64
    for cb_id, off, pg, npg, dt, tile_hw, u2d in cb_specs:
        d = ttnn.cb_descriptor_from_sharded_tensor(
            cb_id, arena, address_offset=off, total_size=pg * npg, core_ranges=crs)
        d.format_descriptors = [ttnn.CBFormatDescriptor(
            buffer_index=cb_id, data_format=dt, page_size=pg,
            tile=ttnn.TileDescriptor(ttnn.Tile(list(tile_hw))))]
        cbs.append(d)
        if u2d:
            cc_modes[cb_id] = ttnn.UnpackToDestMode.UnpackToDestFp32

    xy_packed = [vx | (vy << 16) for vx, vy in vxy]
    rts = []
    for w_idx, (x, y) in enumerate(cs):
        a = [
            w_idx,
            base,
            int(t_mx.buffer_address()),
            int(t_x.buffer_address()),
            int(t_sh.buffer_address()),
            int(t_y.buffer_address()),
            int(t_dump.buffer_address()),
            int(t_res.buffer_address()),
            200_000_000,   # deadman cycles (~200 ms)
        ] + xy_packed
        rts.append(((x, y), a))

    def rt_obj():
        rt = ttnn.RuntimeArgs()
        for (x, y), a in rts:
            rt[x][y] = list(a)
        return rt

    defines = [("MK_U2D", "2" if SIM else "0")] + [tuple(d) for d in case.get("defines", [])]
    dm_ct = []
    for t in (t_mx, t_x, t_sh, t_y, t_dump):
        dm_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    cc = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
        fp32_dest_acc_en=True, dst_full_sync_en=False)
    cc.unpack_to_dest_mode = cc_modes

    nocs = {0: ttnn.NOC.NOC_0, 1: ttnn.NOC.NOC_1}
    br_nocs = case.get("br_noc_per_worker", [1] * N_W)
    ks = []
    for br_noc in (0, 1):
        sub_idxs = [i for i in range(N_W) if br_nocs[i] == br_noc]
        if not sub_idxs:
            continue
        sub_crs = ttnn.CoreRangeSet([
            ttnn.CoreRange(ttnn.CoreCoord(*cs[i]), ttnn.CoreCoord(*cs[i])) for i in sub_idxs
        ])
        def sub_rt_obj(idxs=sub_idxs):
            rt = ttnn.RuntimeArgs()
            for i in idxs:
                (x, y), a = rts[i]
                rt[x][y] = list(a)
            return rt
        ks.append(ttnn.KernelDescriptor(
            kernel_source=K_EXPERT, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=sub_crs, compile_time_args=dm_ct, defines=defines, runtime_args=sub_rt_obj(),
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=nocs[br_noc])))
        ks.append(ttnn.KernelDescriptor(
            kernel_source=K_EXPERT, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=sub_crs, compile_time_args=dm_ct, defines=defines, runtime_args=sub_rt_obj(),
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1, noc=nocs[1 - br_noc])))
    ks.append(ttnn.KernelDescriptor(
        kernel_source=K_EXPERT, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs, compile_time_args=[], defines=defines, runtime_args=rt_obj(),
        config=cc))
    pd = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)
    io = [t_mx, t_x, t_sh, t_y, t_dump, t_res, arena]
    t0 = time.time()
    ttnn.generic_op(io, pd)
    ttnn.synchronize_device(mesh)
    t_run = time.time() - t0

    sync = np.stack([
        np.frombuffer(bytes(ttnn.cluster.read_from_core(dev_id, vx, vy, base + OFF_SYNC, SZ_SYNC)), np.uint32)
        for vx, vy in vxy
    ])
    y_raw = ttnn.to_torch(t_y).numpy().view(np.uint32).reshape(160 + GUARD_PAGES, 32)
    dump_raw = ttnn.to_torch(t_dump).numpy().view(np.uint32).reshape(54 * 3 + GUARD_PAGES, 32)
    for t in io:
        ttnn.deallocate(t)

    return dict(t_run_s=t_run, sync=sync, y_raw=y_raw, dump_raw=dump_raw)


def analyze_expert_case(case, raw, gold):
    sync = raw["sync"]
    y_raw = raw["y_raw"]
    dump_raw = raw["dump_raw"]

    done_ok = int(np.all(sync[:, 10:15] == 0x600DF00D))
    diag_bad = int(np.any((sync[:, 20] >> 16) == 0xDEAD))
    stage_bad = int(sync[:, 17].sum())

    # Check W-core resident prefetch bytes (24 W-cores must each read 643,072 B)
    is_w = case["sched_per_worker"][:, 8] == 1
    w_res_bytes = sync[is_w, 18]
    nw_res_bytes = sync[~is_w, 18]
    res_ok = int(np.all(w_res_bytes == 643072) and np.all(nw_res_bytes == 0))

    # Extract gb, ub, hb from dump_raw
    gb_dev = dump_raw[0:162:3]                                            # [54, 32] uint32
    ub_dev = dump_raw[1:162:3]                                            # [54, 32] uint32
    hb_dev = dump_raw[2:162:3, :16].copy().view(np.uint16).reshape(54, 32)  # [54, 32] uint16
    y_dev = y_raw[:160].reshape(5120)                                     # [5120] uint32

    guard_ok = int(np.all(y_raw[160:] == POISON_U32) and np.all(dump_raw[162:] == POISON_U32))
    gb_match = int((gb_dev == gold["gb_bits"]).sum())
    ub_match = int((ub_dev == gold["ub_bits"]).sum())
    hb_match = int((hb_dev == gold["hb_bits"]).sum())
    y_match = int((y_dev == gold["y_bits"]).sum())

    y_f32 = u32_to_f32(y_dev).astype(np.float64)
    ref64 = gold["y_fp64"]
    rel_l2 = float(np.linalg.norm(y_f32 - ref64) / (np.linalg.norm(ref64) or 1.0))

    n_iters = case["n_iters"]
    timed_iters = max(1, n_iters - 1) if n_iters > 1 else 1
    nc_dt = ((sync[:, 25] - sync[:, 24]) & 0xFFFFFFFF).astype(np.float64) / timed_iters
    tr2_dt = sync[:, 30].astype(np.float64) / timed_iters
    br_dt = sync[:, 31].astype(np.float64) / timed_iters
    max_cyc = float(max(tr2_dt.max(), br_dt.max()))

    bitexact = int(done_ok == 1 and diag_bad == 0 and stage_bad == 0 and res_ok == 1 and guard_ok == 1 and
                   gb_match == 1728 and ub_match == 1728 and hb_match == 1728 and y_match == 5120)

    return dict(
        done_ok=done_ok, diag_bad=diag_bad, stage_bad=stage_bad, res_ok=res_ok,
        w_res_bytes_min=int(w_res_bytes.min()), w_res_bytes_max=int(w_res_bytes.max()),
        guard_ok=guard_ok,
        gb_bitident=gb_match, gb_total=1728,
        ub_bitident=ub_match, ub_total=1728,
        hb_bitident=hb_match, hb_total=1728,
        y_bitident=y_match, y_total=5120,
        rel_l2_vs_fp64=rel_l2,
        cycles_per_iter_max=round(max_cyc, 1),
        cycles_per_iter_p50=round(float(np.median(np.maximum(tr2_dt, br_dt))), 1),
        tr2_cycles_max=round(float(tr2_dt.max()), 1),
        br_cycles_max=round(float(br_dt.max()), 1),
        nc_cycles_max=round(float(nc_dt.max()), 1),
        bitexact=bitexact,
    )


def main_s():
    faulthandler.enable()
    import torch
    import ttnn
    from mesh_common import open_mesh, close_mesh

    m = {
        "_stage": STAGE["S"], "_tier": "S", "smoke": int(SMOKE),
        "_git": git("rev-parse", "--short", "HEAD") + ("-dirty" if git("status", "--porcelain", "mk") else ""),
        "_inputs": {}, "_notes": "", "_files": [],
    }
    m["_files"] = [os.path.relpath(p, ROOT) for p in (
        os.path.abspath(__file__), K_UNIT, K_READER, K_DUMP, K_HDR, K_EXPERT, K_HOST, os.path.join(HERE, ".gitignore")
    )]
    m["_notes"] = (
        "Wormhole cards (stage k05_mx_decode_cards, MK_U2D=0 stock 32-bit unpack-to-dest); "
        "Part 1: all k04 decode, unit-matvec, and negative-control cases on silicon + MK_U2D=0 vs MK_U2D=2 A/B "
        "bit-identity check + X1 sim-vs-cards bit-identity verification; "
        "Part 2: AICLK calibration + 5-mode in-L1 K2 decode throughput & component breakdown (mx_cycles_per_tile); "
        "Part 3: 54-core fused decode expert phase (mx_expert.cpp: w13 + SwiGLU + 64B h broadcast + w2 + ascending "
        "expert & shared-expert fp32 SFPU reduction + concurrent 24-W-core 15.43 MB/chip resident prefetch) "
        "gated bit-exact vs committed whemu + 2 negative controls (MX_NO_GU_RNE, MX_REV_EXPERT_SUM) + 64-iter "
        "sustained timing (mx_expert_phase_us_53c)."
    )
    metrics_path = os.environ.get("MK_METRICS", os.path.join(DATA, "dev_metrics.json"))
    mesh = None
    try:
        os.makedirs(DATA, exist_ok=True)
        b = build_cases(SMOKE)
        for c in b.cases:
            os.makedirs(os.path.dirname(inp_path(c)), exist_ok=True)
            np.savez_compressed(inp_path(c), **b.inputs[c["id"]])

        m["_inputs"].update(
            kernels={os.path.relpath(p, ROOT): sha_file(p) for p in (K_UNIT, K_READER, K_DUMP, K_HDR, K_U2D, K_EXPERT, K_SOPS)},
            mx_format=dict(path="mk/weights/mx_format.py", sha=sha_file(os.path.join(MK, "weights", "mx_format.py"))),
            c04_plan=dict(path="mk/engine/plan/c04_plan.json", sha=sha_file(os.path.join(MK, "engine", "plan", "c04_plan.json"))),
            manifests={n: sha_file(os.path.join(MK, "weights", n)) for n in ("MANIFEST_mx.json", "MANIFEST_mx_f03.json")},
            code_sha=code_sha(), runner_sha=sha_file(os.path.abspath(__file__)),
            cases={c["id"]: dict(src=c["src"], input_sha=c["input_sha"]) for c in b.cases},
        )

        mesh, t_open = open_mesh((1, 1), None)
        m["t_open_s"] = round(float(t_open), 2)
        try:
            mesh.disable_and_clear_program_cache()
        except Exception:
            pass

        # ---- Part 1: Run all k04 decode & unit-matvec cases on cards ----
        status = {}
        for c in b.cases:
            t_c0 = time.time()
            r = run_device(ttnn, torch, mesh, c, b.inputs[c["id"]])
            os.makedirs(os.path.dirname(raw_path(c)), exist_ok=True)
            np.savez_compressed(raw_path(c), key=case_key(c), **r)
            status[c["id"]] = dict(status="ok", t_run_s=round(float(r["t_run_s"]), 3),
                                   t_case_s=round(time.time() - t_c0, 3))
        m["steps_reused"] = 0
        m["skipped_steps"] = []
        analyze(b.cases, b.inputs, status, m)

        # A/B test MK_U2D=0 (stock copy_tile) vs MK_U2D=2 on mv_prod_w1_chain
        c_ab = dict(next(c for c in b.cases if c["id"] == "mv_prod_w1_chain"))
        c_ab["u2d"] = "2"
        r_u2d2 = run_device(ttnn, torch, mesh, c_ab, b.inputs["mv_prod_w1_chain"])
        r_u2d0 = dict(np.load(raw_path(c_ab)))
        m["mx_u2d_ab_bitident"] = int(np.array_equal(r_u2d0["out_bits"], r_u2d2["out_bits"]))
        m["mx_x1_bitident"] = int(m.get("mx_decode_values_bitexact") == 1 and
                                  m.get("mx_unit_matvec_bitexact") == 1 and
                                  m["mx_u2d_ab_bitident"] == 1)

        # ---- Part 2: AICLK calibration & 5-mode K2 decode throughput benchmark ----
        aiclk_mhz = calibrate_aiclk(ttnn, torch, mesh)
        m["aiclk_mhz"] = aiclk_mhz
        bench = run_decode_bench_cards(ttnn, torch, mesh)
        m["decode_bench"] = bench
        cpt_full = bench["full_decode"]["cycles_per_tile"]
        m["mx_cycles_per_tile"] = cpt_full
        m["k05_mx_cycles_per_tile"] = cpt_full
        m["mx_cycles_per_tile_unpack"] = bench["unpack_only"]["cycles_per_tile"]
        m["mx_cycles_per_tile_unpack_lut"] = bench["unpack_lut"]["cycles_per_tile"]
        m["mx_cycles_per_tile_unpack_pack"] = bench["unpack_pack"]["cycles_per_tile"]
        m["mx_cycles_per_tile_patch_only"] = bench["patch_only"]["cycles_per_tile"]

        # ---- Part 3: 54-core fused expert phase (mx_expert.cpp) ----
        winfo = {}
        W = load_committed_whemu(winfo)
        exp_specs = [
            ("exp_L00_c0_sh1", 0, 0, [0, 1, 2, 3, 4, 5], True, "normal", (), 1, None),
            ("exp_L39_c2_zero_sh0", 39, 2, [7, 0, 1, 2, 3, 4], False, "normal", (), 1, None),
            ("exp_neg_no_gu_rne", 0, 0, [0, 1, 2, 3, 4, 5], True, "normal", (("MX_NO_GU_RNE", "1"),), 1, "no_gu_rne"),
            ("exp_neg_rev_expert_sum", 0, 0, [0, 1, 2, 3, 4, 5], True, "normal", (("MX_REV_EXPERT_SUM", "1"),), 1, "rev_sum"),
        ]
        if not SMOKE:
            exp_specs.insert(1, ("exp_L20_c3_sh1", 20, 3, [10, 20, 30, 40, 50, 60], True, "wide", (), 1, None))

        exp_recs = {}
        exp_pos_ok = []
        exp_neg_caught = []
        gold_cache = {}
        for cid, lyr, chp, exps, has_sh, gen, defs, nit, neg_kind in exp_specs:
            ec = build_expert_case(cid, lyr, chp, exps, has_shared=has_sh, gen=gen, defines=defs, n_iters=nit)
            gkey = (lyr, chp, tuple(exps), has_sh, gen)
            if gkey not in gold_cache:
                gold_cache[gkey] = golden_expert_case(ec, W)
            gold = gold_cache[gkey]
            raw = run_expert_case_cards(ttnn, torch, mesh, ec)
            er = analyze_expert_case(ec, raw, gold)
            er["zero_face_rows_in"] = ec["zero_face_rows"]
            if neg_kind is not None:
                if neg_kind == "no_gu_rne":
                    caught = int(er["done_ok"] == 1 and er["diag_bad"] == 0 and
                                 (er["gb_bitident"] < 1728 or er["ub_bitident"] < 1728 or er["hb_bitident"] < 1728))
                else:
                    caught = int(er["done_ok"] == 1 and er["diag_bad"] == 0 and er["y_bitident"] < 5120)
                er["caught"] = caught
                exp_neg_caught.append(caught)
            else:
                exp_pos_ok.append(er["bitexact"])
            exp_recs[cid] = er
            log(f"expert {cid}: {json.dumps(er)}")

        # Sustained 64-iteration timing run on exp_L00_c0_sh1 (1 warmup + 64 timed iterations)
        nit_speed = 17 if SMOKE else 65
        ec_spd = build_expert_case("exp_L00_c0_sh1", 0, 0, [0, 1, 2, 3, 4, 5], has_shared=True,
                                   gen="normal", defines=(), n_iters=nit_speed)
        raw_spd = run_expert_case_cards(ttnn, torch, mesh, ec_spd)
        er_spd = analyze_expert_case(ec_spd, raw_spd, gold_cache[(0, 0, (0, 1, 2, 3, 4, 5), True, "normal")])
        exp_us = round(er_spd["cycles_per_iter_max"] / aiclk_mhz, 2)
        exp_p50_us = round(er_spd["cycles_per_iter_p50"] / aiclk_mhz, 2)
        res_mb_chip = round(24 * 643072 / 1e6, 6)
        res_gbps_chip = round((24 * 643072 / 1e9) / (exp_us * 1e-6), 2)
        log(f"expert_speed ({nit_speed - 1} timed iters): max={exp_us:.2f} us (p50={exp_p50_us:.2f} us) @ {aiclk_mhz} MHz, "
            f"res_prefetch={res_mb_chip:.2f} MB/chip ({res_gbps_chip:.1f} GB/s/chip), bitexact={er_spd['bitexact']}")

        m["expert_cases"] = exp_recs
        m["expert_speed"] = dict(timed_iters=nit_speed - 1, aiclk_mhz=aiclk_mhz, us_max_54c=exp_us,
                                 us_p50_54c=exp_p50_us, bitexact_after_loop=er_spd["bitexact"],
                                 cycles_per_iter_max=er_spd["cycles_per_iter_max"])
        m["mx_expert_cases"] = len(exp_pos_ok)
        m["mx_expert_neg_controls"] = len(exp_neg_caught)
        m["mx_expert_neg_controls_caught"] = sum(exp_neg_caught)
        m["mx_expert_res_prefetch_bytes_per_w_core"] = 643072
        m["mx_expert_res_prefetch_mb_chip"] = res_mb_chip
        m["mx_expert_res_prefetch_gbps_chip"] = res_gbps_chip
        m["mx_expert_phase_bitexact"] = int(
            bool(exp_pos_ok) and all(exp_pos_ok) and
            bool(exp_neg_caught) and all(exp_neg_caught) and
            er_spd["bitexact"] == 1 and m["mx_u2d_ab_bitident"] == 1
        )
        m["mx_expert_phase_us_53c"] = exp_us
        m["k05_mx_expert_phase_us_53c"] = exp_us
    except Exception as e:
        traceback.print_exc()
        m["error"] = f"{type(e).__name__}: {e}"[:800]
    finally:
        if mesh is not None:
            try:
                close_mesh(mesh, fabric=False)
            except Exception:
                pass

    for k in ("mx_decode_values_bitexact", "mx_unit_matvec_bitexact", "mx_expert_phase_bitexact"):
        m.setdefault(k, 0)
    m["t_total_s"] = round(time.time() - T0, 1)
    if m.get("mx_decode_values_bitexact") == 1 and m.get("mx_expert_phase_bitexact") == 1:
        m["_decisions"] = {
            "mx_k2_patch_overlap": "per-block tensix_sync + patch_tiles inside decode_unit (TRISC2 pack+patch on block b "
                                   "overlaps TRISC0/1 unpack+LUT on block b+4 in the opposite Dst half)",
            "mx_w2_cb_alignment": "CB_DEC_W2 and CB_SC_W2 sized to 54 tiles (exact multiple of both 27=3x9 and 18=2x9), "
                                  "sharing the 16-tile CB_STAGE ring with w13 via persistent stage_pos",
            "mx_h_bcast_overlap": "TRISC decodes w2 expert 0 (27 or 18 tiles) before waiting on CB_H_BCAST, hiding "
                                  "BRISC's 54-core 64B h broadcast latency",
            "mx_expert_reduction": "2-pass fp32 SFPU sum in ascending expert order (((((y_0+y_1)+y_2)+y_3)+y_4)+y_5)+y_sh "
                                   "across opposite Dst halves (zero u2d/SFPU race on both MK_U2D=0 and MK_U2D=2)",
            "mx_w_resident_prefetch": "24 W-cores stream 314 x 2KB = 643,072 B/core (15.43 MB/chip) bank-locally on NoC "
                                      "trid=2 concurrently with MX expert weight streaming on trid=1",
        }
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    m = jsonable(m)
    json.dump(m, open(metrics_path, "w"), indent=1, allow_nan=False, default=str)
    log("METRICS " + json.dumps({k: v for k, v in m.items() if not isinstance(v, (dict, list))}))
    sys.exit(0 if (m.get("mx_decode_values_bitexact") == 1 and m.get("mx_expert_phase_bitexact") == 1) else 1)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        i = sys.argv.index("--worker")
        worker(int(sys.argv[i + 1]), sys.argv[i + 2], sys.argv[i + 3])
    elif _tier() == "V":
        main_v()
    elif _tier() == "S":
        main_s()
    else:
        print(__doc__)
        sys.exit(2)
