"""mk41 decode megakernel (DMK) host program builder. Stage k01_census_sim (reused by e01/e02).

Builds, for one chip, the ProgramDescriptor of the persistent decode program from the c04 plan:
  * every role group (W 24, A 20, R 5, Q, S, M, C, IO, SPARE 9) on its plan cells (chip coord's role map; AUX excluded),
    one kernel source per role (mk/kernels/dmk/dmk_<role>.cpp) compiled for BRISC (RISCV_0), NCRISC (RISCV_1) and,
    for roles with TRISC work, the compute TRISCs (fp32 Dst, HiFi3 default, per-CB unpack-to-dest modes);
  * every CB of the role bound into the ONE lockstep ARENA at its planner offset (cb_descriptor_from_sharded_tensor +
    address_offset, R022), with the plan's data format / page size / tile shape; CENSUS EXTRA CBs (ids 17..21, kernels
    dmk_main.hpp CBX_*) the plan lacks go into the arena tail beyond the role extent and are reported as plan gaps;
  * the fixed 16-word runtime-arg block of every RISC (dmk_common.hpp RT_*), C's fabric args appended at RT_FABRIC.
The census uses build_role_program() (one role alone: per-role program_config bytes) and build_chip_program() (the
whole megakernel: the program the kernel-config ring must hold), plus the smoke CtrlLists (smoke_lists()).
"""
import hashlib
import json
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(HERE)
PLAN_PATH = os.path.join(HERE, "plan", "c04_plan.json")
KDIR = os.path.join(MK, "kernels", "dmk")


def _dmk_header_hash() -> str:
    """Return an 8-char SHA-256 digest of DMK/common C++ headers for JIT cache invalidation."""
    h = hashlib.sha256()
    hdr_files: list[str] = []
    for sub in ("dmk", "smallops", "indexer", "attn"):
        root = os.path.join(MK, "kernels", sub)
        if not os.path.isdir(root):
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            for fn in filenames:
                if fn.endswith((".h", ".hpp")):
                    hdr_files.append(os.path.join(dirpath, fn))
    plan_h = os.path.join(HERE, "plan", "mk41_plan.h")
    if os.path.isfile(plan_h):
        hdr_files.append(plan_h)
    for path in sorted(hdr_files):
        h.update(os.path.relpath(path, MK).encode("utf-8"))
        h.update(b"\0")
        with open(path, "rb") as f:
            h.update(f.read())
        h.update(b"\0")
    return h.hexdigest()[:8]

ROLES = ["W", "A", "R", "Q", "S", "M", "C", "IO", "SPARE"]
ROLE_ID = {r: i for i, r in enumerate(ROLES)}
TRISC_ROLES = {"W", "A", "R", "Q", "S", "M", "SPARE"}
PLAN_KEY = {"W": "W", "A": "A", "R": "R", "Q": "Q", "S": "S", "M": "M", "C": "C", "IO": "IO", "SPARE": "SPARE"}

# op codes (dmk_common.hpp Op)
OP = dict(NOP=0, STOP=1, RECONFIG=2, MV_HIFI3=3, MV_SPLIT_HIFI2=4, MV_FP32W=5, MV_MX=6, MV_W2=7, HEAD_LOGITS=8,
          MX_DECODE=9, SWIGLU=10, REDUCE_PARTS=11, ATTN_QK=12, ATTN_SOFTMAX=13, ATTN_PV=14, COMBINE=15, ROPE=16,
          HC_MIX=17, RMSNORM=18, AR_SUM=19, TYPECAST=20, SINKHORN=21, ROUTER_SCORE=22, INDEX_SCORE=23,
          PAIR_SOFTMAX=24, COPY=25, ADD_SCALAR=26)
LF = dict(ENGRAM=1 << 0, PAIR_R2=1 << 1, COMPRESS=1 << 2, INDEX=1 << 3, CSA=1 << 4, HEAD=1 << 5)
CR_WORDS, CR_FLAGS, CR_FEED, CR_DM, FEED_NONE = 32, 5, 8, 20, 0xFF
RT_COUNT, RT_FABRIC = 16, 16
RT_DRAM = 7
RT_DRAM_BASE = 2968640
LDT_DRAM_BASE = 212949312
SHARED_DRAM_BASE = 226285888
ARENA_TOP = 1068406592
OFF_LDT_ROWS, SIZE_LDT_ROWS = 45440, 512
OFF_WO_BCAST, SIZE_WO_BCAST = 45120, 128
ARENA_ADDR_PREDICTED, READY_ADDR_PREDICTED, D2H_CFG_ADDR_PREDICTED = 427008, 356192, 356128
Q01_ARENA_PATH = os.path.join(HERE, "plan", "q01_dram_arena.json")
RESIDENTS_DIR = os.environ.get("MK_RESIDENTS_DIR", os.path.join(MK, "weights", "residents"))
PAGER_SO_PATH = os.path.join(MK, "kernels", "paging", "libk15_pager.so")
FLAG_SMOKE, FLAG_HAS_FABRIC, FLAG_HAS_SOCKET, FLAG_PERSISTENT, FLAG_HOST_SEEDED_X, FLAG_PRIMARY_IO = 1, 2, 4, 8, 16, 32
OFF_CHIP_MAP, OFF_TOK_BCAST, OFF_MCAST_EPOCHS = 1071872, 1072000, 1072064
UNIT_PLAN_OFF = 45952
DMK_PLAN_MAGIC = 0x31344B4D
MAGIC_REQUEST = 0x4D4B5251
MAGIC_PUBLISH = 0x4D4B5055
MAGIC_TOKEN_RECORD = 0x4D4B5452
TOK_FLAG_SEEDED_X = 1 << 0
TOK_FLAG_DUMP_LOGITS = 1 << 1
TOK_FLAG_IMAGE = 1 << 2
TOK_FLAG_SKIP_HEAD = 1 << 3
TOK_FLAG_STOP = 1 << 4
CNT = dict(SYNC=0, PROG_BR=8, PROG_NC=9, PROG_TR0=10, PROG_TR1=11, PROG_TR2=12, TERM=16, OPS_BR=20, OPS_NC=21,
           OPS_TR0=22, OPS_TR1=23, OPS_TR2=24, FEED_IN=25, FEED_OUT=26, DEADMAN=27)
DONE_MAGIC = 0x444F4E45
CBCFG_BYTES = 576

# plan format name -> (ttnn dtype name, bytes per element or tile rule)
FMT_DT = {"Float16_b": "bfloat16", "Float32": "float32", "Bfp4_b": "bfloat4_b", "Bfp8_b": "bfloat8_b", "UInt32": "uint32"}
# (fmt, page bytes) -> tile [h, w]
TILE_OF = {
    ("Float16_b", 64): (1, 32), ("Float16_b", 1024): (16, 32), ("Float16_b", 2048): (32, 32),
    ("Float32", 128): (1, 32), ("Float32", 2048): (16, 32), ("Float32", 4096): (32, 32),
    ("Bfp4_b", 576): (32, 32), ("Bfp8_b", 1088): (32, 32),
    ("UInt32", 128): (1, 32), ("UInt32", 4096): (32, 32),
}

# fp32 CBs a role copies into Dst with the unpack-to-dest path (u2d_fp32.hpp); FPU-consumed fp32 CBs must NOT be here
U2D_CBS = {"W": {9, 11}, "A": {9, 19, 20}, "R": {3, 5, 19, 20}, "Q": {2, 9, 19}, "S": {2}, "M": {2, 20},
           "SPARE": {9}}
PROD_U2D_CBS = {
    "W": {9},
    "A": {3, 5, 9, 12, 15, 20, 21, 22, 23, 25, 26, 28},
    "R": {3, 5, 19, 20, 22},
    "Q": {2, 9, 22, 23, 25, 28, 29},
    "S": {2, 22},
    "M": {20, 22},
    "SPARE": {9, 20},
}
PROD_DST_FULL_SYNC = {"R", "Q", "S", "M"}

# census-extra CBs (cb id -> (fmt, page, npages, why)); placed in the arena tail beyond the role extent
EXTRA_CBS = {
    "A": {17: ("Float16_b", 2048, 1, "reduce scaler tile (softmax row max)"),
          18: ("Float32", 4096, 1, "row-stat tile (s - m bcast)"),
          19: ("Float32", 4096, 4, "P.V partial out / RoPE cos-sin rows"),
          20: ("Float32", 4096, 4, "combine / gang-reduce landing view")},
    "R": {17: ("Float16_b", 2048, 1, "RMSNorm reduce scaler"),
          18: ("Float32", 128, 4, "RMSNorm lane partials + rsqrt"),
          19: ("Float32", 128, 40, "norm weight CB view of norm_w"),
          20: ("Float32", 128, 64, "AR landing CB view of ar1/ar2_land")},
    "Q": {17: ("Float16_b", 2048, 1, "norm reduce scaler"),
          18: ("Float32", 128, 4, "norm partials + rsqrt"),
          19: ("Float32", 128, 40, "norm weights / RoPE cos-sin"),
          20: ("Float32", 128, 16, "RoPE / pair-softmax out (ring row, ckv)"),
          21: ("Float16_b", 64, 64, "normed q / Q_idx out")},
    "S": {21: ("Float32", 128, 16, "router score out (s, s + bias)")},
    "M": {17: ("Float16_b", 2048, 1, "Sinkhorn reduce scaler"),
          18: ("Float32", 4096, 1, "row/col sum tile"),
          19: ("Float32", 128, 8, "mix out"),
          20: ("Float32", 128, 32, "mix-partial landing view"),
          21: ("Float32", 4096, 2, "Sinkhorn working tile")},
}

# NoC per RISC (BRISC, NCRISC). IO's BRISC (D2H sender, T030) and C's BRISC (tt-fabric EDM sender) MUST use NOC0;
# everybody else B1-style NC=NOC0 / BR=NOC1.
NOCS = {r: (1, 0) for r in ROLES}
NOCS["IO"] = (0, 1)
NOCS["C"] = (0, 1)

# Authoritative Physical NOC1 Multicast Rectangles from c04_plan.json["mcast"]
# ALL_MK (63 Tensix cores, excluding AUX [7,0]):
#   Rect 0: logical [[0,0],[6,7]], noc1_start=[24,25], noc1_end=[18,18], num_dests=56
#   Rect 1: logical [[7,1],[7,7]], noc1_start=[25,25], noc1_end=[25,19], num_dests=7
MCAST_ALL_R0 = [24, 25, 18, 18, 56]
MCAST_ALL_R1 = [25, 25, 25, 19, 7]
MCAST_ALL_BOTH = MCAST_ALL_R0 + MCAST_ALL_R1

# R_CLUSTER (5 Hubs R0..R4: logical [[1,1],[1,5]]):
#   Rect 0: noc1_start=[19,23], noc1_end=[19,19], num_dests=5
MCAST_R_CLUSTER = [19, 23, 19, 19, 5]


def to_noc_coord(x: int, y: int) -> int:
    """Encode logical Tensix core (x, y) into Wormhole B0 physical NoC coordinate: (x+18) | ((y+18) << 8)."""
    return (int(x) + 18) | ((int(y) + 18) << 8)


def load_plan(path=PLAN_PATH):
    return json.load(open(path))


def role_of(name):
    if name == "AUX":
        return "AUX"
    if name.startswith("SP"):
        return "SPARE"
    if name.startswith("IO"):
        return "IO"
    return name.rstrip("0123456789rp") or name


def _prod_cell_key(role, tup):
    x, y, name = tup
    if role == "W":
        return (int(name[1:-1]), 0 if name.endswith("r") else 1)
    if role in ("A", "R"):
        return (int(name[1:]), 0)
    if role == "SPARE":
        return (int(name[2:]), 0)
    return (y, x)


def role_cells(plan, chip_index=0, prod=False):
    """{role: [(x, y, name), ...]} for one chip; canonical role-index order when prod=True, row-major otherwise."""
    roles = {}
    for xy, name in plan["chips"][chip_index]["roles"].items():
        x, y = (int(v) for v in xy.split(","))
        roles.setdefault(role_of(name), []).append((x, y, name))
    for r in roles:
        if prod:
            roles[r].sort(key=lambda t, rr=r: _prod_cell_key(rr, t))
        else:
            roles[r].sort(key=lambda t: (t[1], t[0]))
    return roles


def prod_cb_table(plan, role):
    """Production CB table matching mk/kernels/dmk/dmk_common.hpp (*_ext + CB_MX_SC=30 + CB_SWIG_O=31)."""
    rp = plan["roles"][PLAN_KEY[role]]
    regions = {r["name"]: r for r in rp["regions"]}
    by_id = {}
    for e in rp["cb_table"]:
        reg = regions[e["region"]]
        by_id[e["cb"]] = (e["cb"], reg["off"], e["fmt"], e["page_size"], e["num_pages"], 0, e["region"])

    if role in ("W", "A", "Q", "SPARE"):
        mx_sc_off = regions["mx_scale"]["off"]
        by_id[30] = (30, mx_sc_off, "UInt32", 128, 20, 1, "mx_scale")
        by_id[31] = (31, 15872, "Float16_b", 64, 4, 1, "swig_scratch")

    if role == "W":
        for cb, off, fmt, pg, npg, why in (
            (17, 728192, "Float16_b", 2048, 8, "w_ext_qexp0"),
            (18, 945920, "Float16_b", 64, 256, "w_ext_pred_act"),
            (19, 744576, "Float16_b", 2048, 32, "w_ext_ik_til"),
            (20, 962304, "Float16_b", 2048, 1, "w_ext_w_idx"),
            (21, 964352, "Float32", 4096, 8, "w_ext_idx_sc"),
        ):
            by_id[cb] = (cb, off, fmt, pg, npg, 1, why)
    elif role == "A":
        red_land_off = regions["red_land"]["off"]
        comb_land_off = regions["comb_land"]["off"]
        for cb, off, fmt, pg, npg, why in (
            (1, 774144, "Float16_b", 2048, 16, "a_ext_qr"),
            (4, 513856, "Float16_b", 2048, 2, "a_ext_pt2"),
            (10, 373568, "Float16_b", 2048, 16, "a_ext_k"),
            (11, 406336, "Float16_b", 2048, 16, "a_ext_qt"),
            (12, 439104, "Float32", 4096, 1, "a_ext_mask"),
            (13, 443200, "Float32", 4096, 1, "a_ext_lmax"),
            (15, 447296, "Float32", 4096, 1, "a_ext_gmax"),
            (17, 451392, "Float32", 4096, 1, "a_ext_l"),
            (18, 517952, "Float16_b", 1024, 2, "a_ext_p"),
            (19, 456512, "Float32", 2048, 16, "a_ext_o"),
            (20, 524288, "Float32", 128, 1152, "a_ext_land"),
            (21, 489280, "Float32", 4096, 1, "a_ext_lg"),
            (22, 493376, "Float32", 4096, 1, "a_ext_sink"),
            (23, 497472, "Float32", 4096, 1, "a_ext_m"),
            (24, 501568, "Float32", 4096, 1, "a_ext_r"),
            (25, comb_land_off, "Float32", 2048, 20, "a_ext_comb"),
            (26, 505664, "Float32", 2048, 1, "a_ext_rb"),
            (27, 507712, "Float16_b", 1024, 1, "a_ext_ob"),
            (28, 508736, "Float32", 4096, 1, "a_ext_cs"),
            (29, 512832, "Float16_b", 1024, 1, "a_ext_out"),
        ):
            by_id[cb] = (cb, off, fmt, pg, npg, 1, why)
    elif role == "R":
        by_id.pop(17, None)
        for cb, off, fmt, pg, npg, why in (
            (2, 47872, "Float16_b", 2048, 4, "r_ext_x_res"),
            (3, 56064, "Float32", 4096, 4, "r_ext_x_f32"),
            (4, 72448, "Float16_b", 2048, 4, "r_ext_x_post"),
            (5, 175744, "Float32", 4096, 1, "r_ext_sfpu_tmp"),
            (18, 256128, "Float32", 4096, 1, "r_ext_stat"),
            (19, 183424, "Float32", 4096, 2, "r_ext_norm_w"),
            (20, 196736, "Float32", 4096, 8, "r_ext_ar8"),
            (21, 229504, "Float16_b", 2048, 5, "r_ext_eg_kv"),
            (22, 239744, "Float32", 4096, 4, "r_ext_eg_qk"),
            (23, 260224, "Float16_b", 2048, 4, "r_ext_h_mid"),
            (24, 268416, "Float16_b", 2048, 4, "r_ext_rn_out"),
            (25, 280576, "Float16_b", 2048, 32, "r_ext_ar_bf16"),
        ):
            by_id[cb] = (cb, off, fmt, pg, npg, 1, why)
    elif role == "Q":
        for drop_cb in (17, 18, 19, 20, 21):
            by_id.pop(drop_cb, None)
        for cb, off, fmt, pg, npg, why in (
            (22, 279552, "Float32", 4096, 4, "q_ext_dn_in"),
            (23, 295936, "Float32", 4096, 2, "q_ext_dn_w"),
            (24, 304128, "Float16_b", 2048, 2, "q_ext_dn_out"),
            (25, 308224, "Float32", 4096, 5, "q_ext_cmp_in"),
            (26, 328704, "Float16_b", 2048, 3, "q_ext_cmp_o"),
            (27, 334848, "Float16_b", 64, 64, "q_ext_rp_o"),
            (28, 338944, "Float32", 128, 16, "q_ext_q_scal"),
            (29, 340992, "Float32", 128, 256, "q_ext_rp_cs"),
        ):
            by_id[cb] = (cb, off, fmt, pg, npg, 1, why)
    elif role == "S":
        by_id[2] = (2, 622592, "Float32", 128, 24, 1, "sfpu_io_24")
        by_id[21] = (21, 625664, "Float32", 128, 24, 1, "router_out_24")
        by_id[22] = (22, 765952, "Float32", 4096, 2, 1, "s_ext_rtr_in32")
        by_id[23] = (23, 774144, "Float32", 4096, 2, 1, "s_ext_rtr_out32")
    elif role == "M":
        for drop_cb in (2, 17, 18, 21):
            by_id.pop(drop_cb, None)
        by_id[19] = (19, 73760, "Float32", 128, 8, 1, "mix_out")
        by_id[20] = (20, 74784, "Float32", 128, 32, 1, "mix_land_cb")
        by_id[22] = (22, 87072, "Float32", 4096, 6, 1, "m_ext_sk_in")
        by_id[23] = (23, 111648, "Float32", 4096, 6, 1, "m_ext_sk_out")
    elif role == "SPARE":
        by_id[20] = (20, 256000, "Float32", 128, 96, 1, "spare_ext_pred_land")

    out = []
    max_end = rp["extent"]
    for cb in sorted(by_id):
        cid, off, fmt, pg, npg, extra, why = by_id[cb]
        tot = pg * npg
        out.append((cid, off, tot, fmt, pg, npg, extra, why))
        if off + tot > max_end:
            max_end = off + tot
    return out, (max_end + 63) // 64 * 64


def cb_table(plan, role, prod=False):
    """[(cb, offset, total_bytes, fmt, page, npages, is_extra, why)] for a role."""
    if prod:
        return prod_cb_table(plan, role)
    rp = plan["roles"][PLAN_KEY[role]]
    regions = {r["name"]: r for r in rp["regions"]}
    out, have = [], set()
    for e in rp["cb_table"]:
        reg = regions[e["region"]]
        out.append((e["cb"], reg["off"], e["page_size"] * e["num_pages"], e["fmt"], e["page_size"], e["num_pages"], 0,
                    e["region"]))
        have.add(e["cb"])
    cur = (rp["extent"] + 63) // 64 * 64
    for cb, (fmt, page, n, why) in sorted(EXTRA_CBS.get(role, {}).items()):
        if cb in have:
            continue
        out.append((cb, cur, page * n, fmt, page, n, 1, why))
        cur += (page * n + 63) // 64 * 64
    return out, cur


def tail_after_extras(plan, role):
    return cb_table(plan, role)[1]


def ctrl_list_addr_off(plan, role, prod=False):
    """Arena offset of the role's static plan / CtrlList: unit_plan (45952) in prod; W->unit_plan / tail in smoke."""
    rp = plan["roles"][PLAN_KEY[role]]
    if prod or role == "W":
        r = next(r for r in rp["regions"] if r["name"] == "unit_plan")
        return r["off"], r["size"]
    off = tail_after_extras(plan, role)
    return off, plan["l1"]["arena_bytes"] - off


def region_off(plan, role, name):
    for r in plan["roles"][PLAN_KEY[role]]["regions"]:
        if r["name"] == name:
            return r["off"], r["size"]
    raise KeyError((role, name))


def kernel_path(role):
    return os.path.join(KDIR, f"dmk_{role.lower()}.cpp")


def _crs(ttnn, cells):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y, *_ in cells])


def make_cbs(ttnn, plan, role, cells, arena, prod=False):
    crs = _crs(ttnn, cells)
    descs, rows = [], []
    table, end = cb_table(plan, role, prod=prod)
    assert end <= plan["l1"]["arena_bytes"], (role, end)
    for cb, off, total, fmt, page, npages, extra, why in table:
        d = ttnn.cb_descriptor_from_sharded_tensor(cb, arena, address_offset=off, total_size=total, core_ranges=crs)
        th, tw = TILE_OF[(fmt, page)]
        d.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=cb, data_format=getattr(ttnn, FMT_DT[fmt]),
                                                        page_size=page, tile=ttnn.TileDescriptor(th, tw))]
        descs.append(d)
        rows.append(dict(cb=cb, off=off, bytes=total, fmt=fmt, page=page, npages=npages, extra=extra, why=why))
    return descs, rows


def compute_config(ttnn, role, fp32_dest=True, prod=False):
    full_sync = bool(prod and role in PROD_DST_FULL_SYNC)
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
                                      fp32_dest_acc_en=fp32_dest, dst_full_sync_en=full_sync)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    u2d = PROD_U2D_CBS.get(role, ()) if prod else U2D_CBS.get(role, ())
    for cb in u2d:
        modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    return cc


def rt_block(plan, role, cell, arena_addr, *, flags, maxit, index, peer_xy=0, dram=2968640, deadman=2_000_000_000,
             ready_addr=0, d2h_addr=0, extra=()):
    """the 16-word runtime-arg block (dmk_common.hpp RT_*) for one core"""
    prod = (int(flags) & FLAG_SMOKE) == 0
    list_off, _ = ctrl_list_addr_off(plan, role, prod=prod)
    args = [arena_addr, ready_addr, d2h_addr, flags, maxit, index, peer_xy, dram, deadman & 0xFFFFFFFF, deadman >> 32,
            arena_addr + list_off]
    args += list(extra)[:5]
    args += [0] * (RT_COUNT - len(args))
    return args


def role_kernels(ttnn, plan, role, cells, arena_addr, *, flavour, flags, maxit, fp32_dest=True, opt_dm=None,
                 ready_addr=0, d2h_addr=0, fabric_args=None, defines_extra=(), dram=RT_DRAM_BASE,
                 deadman=2_000_000_000, ldt_base=0, kv_base=0, shared_base=0, head_base=0, chip_index=0):
    """KernelDescriptors (BRISC, NCRISC[, TRISC]) of one role on its cells."""
    prod = (int(flags) & FLAG_SMOKE) == 0
    crs = _crs(ttnn, cells)
    defines = [
        ("MK_U2D", "2" if flavour == "sim" else "0"),
        ("MK_DMK_HDR_HASH", f"0x{_dmk_header_hash()}u"),
    ] + ([("DMK_PROD_ONLY", "1")] if prod else []) + list(defines_extra)
    rts = []
    if prod:
        extra = (int(ldt_base), int(kv_base), int(shared_base), int(head_base), int(chip_index))
    else:
        reducer_xy = to_noc_coord(5, 0)
        comb_xy = to_noc_coord(5, 0)
        hub_xy0 = to_noc_coord(1, 1)
        io_xy = to_noc_coord(2, 0)
        c_xy = to_noc_coord(0, 6)
        s_xy = to_noc_coord(1, 7)
        io_chip = plan.get("mesh", {}).get("io_chip_coord", 1)
        is_l = 1 if io_chip in plan.get("mesh", {}).get("l_coords", [1, 2, 5, 6]) else 0
        role_extras = {
            "W": (reducer_xy, s_xy),
            "A": (comb_xy, 0),
            "R": (hub_xy0, 0),
            "S": (io_xy, 0),
            "IO": (c_xy, is_l),
            "SPARE": (reducer_xy, 0),
        }
        extra = role_extras.get(role, ())

    for i, (x, y, name) in enumerate(cells):
        peer = 0
        if prod and role == "W" and (i ^ 1) < len(cells):
            px, py, _ = cells[i ^ 1]
            peer = to_noc_coord(px, py)
        rts.append((x, y, rt_block(plan, role, (x, y), arena_addr, flags=flags, maxit=maxit, index=i, peer_xy=peer,
                                   dram=dram, deadman=deadman,
                                   ready_addr=ready_addr if role == "S" else 0,
                                   d2h_addr=d2h_addr if role == "IO" else 0,
                                   extra=extra)))

    def rt_obj(append=None):
        rt = ttnn.RuntimeArgs()
        for x, y, a in rts:
            rt[x][y] = list(a) + (list(append) if append else [])
        return rt

    br_noc, nc_noc = NOCS[role]
    nocs = {0: ttnn.NOC.NOC_0, 1: ttnn.NOC.NOC_1}
    kw = {}
    if opt_dm is not None:
        from ttnn._experimental.fabric_mux import KernelBuildOptLevel
        kw["opt_level"] = getattr(KernelBuildOptLevel, opt_dm)
    ks = []
    br_append = None
    if role == "C":
        br_append = fabric_args if fabric_args is not None else [0, 0]   # has_fwd = 0, has_bwd = 0 (no fabric on wh1)
    ks.append(ttnn.KernelDescriptor(
        kernel_source=kernel_path(role), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
        compile_time_args=[], defines=defines, runtime_args=rt_obj(br_append),
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=nocs[br_noc]), **kw))
    ks.append(ttnn.KernelDescriptor(
        kernel_source=kernel_path(role), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
        compile_time_args=[], defines=defines, runtime_args=rt_obj(),
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=nocs[nc_noc]), **kw))
    if role in TRISC_ROLES:
        ks.append(ttnn.KernelDescriptor(
            kernel_source=kernel_path(role), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=[], defines=defines, runtime_args=rt_obj(),
            config=compute_config(ttnn, role, fp32_dest, prod=prod)))
    return ks


def build_role_program(ttnn, plan, role, cells, arena, semaphores=(), **kw):
    prod = (int(kw.get("flags", 0)) & FLAG_SMOKE) == 0
    ks = role_kernels(ttnn, plan, role, cells, int(arena.buffer_address()), **kw)
    cbs, rows = make_cbs(ttnn, plan, role, cells, arena, prod=prod) if role in TRISC_ROLES else ([], [])
    return ttnn.ProgramDescriptor(kernels=ks, semaphores=list(semaphores), cbs=cbs), rows


def build_chip_program(ttnn, plan, cells_by_role, arena, roles=None, semaphores=(), **kw):
    prod = (int(kw.get("flags", 0)) & FLAG_SMOKE) == 0
    ks, cbs, rows = [], [], {}
    for role in roles or ROLES:
        if role not in cells_by_role:
            continue
        ks += role_kernels(ttnn, plan, role, cells_by_role[role], int(arena.buffer_address()), **kw)
        if role in TRISC_ROLES:
            c, r = make_cbs(ttnn, plan, role, cells_by_role[role], arena, prod=prod)
            cbs += c
            rows[role] = r
    return ttnn.ProgramDescriptor(kernels=ks, semaphores=list(semaphores), cbs=cbs), rows


# ---------------------------------------------------------------------------------------------------------------------
# CB reconfig tables (c04 formats.CbCfgTable, 576 B): entries[32] {addr, size, num_pages, page_size}, local_mask
# ---------------------------------------------------------------------------------------------------------------------
def cbcfg_table(plan, role, arena_addr, prod=False):
    table, _ = cb_table(plan, role, prod=prod)
    words = [0] * (CBCFG_BYTES // 4)
    mask = 0
    for cb, off, total, fmt, page, npages, extra, why in table:
        words[4 * cb:4 * cb + 4] = [arena_addr + off, total, npages, page]
        mask |= 1 << cb
    words[136] = mask
    return struct.pack(f"<{len(words)}I", *words)


# ---------------------------------------------------------------------------------------------------------------------
# smoke CtrlLists: every TRISC op of the role once with small bounds and its self-feed, phase groups separated by
# OP_RECONFIG (one producer per CB inside a group: WT A12). Returns {role: [record words...]}.
# ---------------------------------------------------------------------------------------------------------------------
def _rec(op, n=0, k=0, a=0, b=0, feed_in=(), feed_out=(), dm=(), flags=0, lreq=0):
    w = [0] * CR_WORDS
    w[0], w[1], w[2], w[3], w[4] = OP[op], n, k, a, b
    w[CR_FLAGS] = int(flags) | ((int(lreq) & 0x3F) << 2)
    fi = list(feed_in) + [(FEED_NONE, 0)] * (3 - len(feed_in))
    fo = list(feed_out) + [(FEED_NONE, 0)] * (2 - len(feed_out))
    for i, (cb, p) in enumerate(fi):
        w[CR_FEED + 2 * i], w[CR_FEED + 2 * i + 1] = cb, p
    for i, (cb, p) in enumerate(fo):
        w[CR_FEED + 6 + 2 * i], w[CR_FEED + 7 + 2 * i] = cb, p
    for i, v in enumerate(dm):
        w[CR_DM + i] = v
    return w


def layer_feats(layer: int, layers: int = 40) -> int:
    """Exact bit-mask match to dmk::layer_feats(layer, layers) in mk/kernels/dmk/dops.hpp."""
    f = 0
    if layer in (1, 14):
        f |= LF["ENGRAM"]
    if layer in (2, 8, 14):
        f |= LF["PAIR_R2"] | LF["COMPRESS"] | LF["INDEX"]
    if layer == 20:
        f |= LF["COMPRESS"] | LF["INDEX"]
    if layer in (24, 28, 32, 36):
        f |= LF["INDEX"]
    if layer >= 2:
        f |= LF["CSA"]
    if layer + 1 == layers:
        f |= LF["HEAD"]
    return f


def _f32(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def smoke_lists(scale=1):
    """One small instance of every TRISC op per role. n/k chosen so inputs fit the CBs and outputs fit their CB."""
    rc = lambda: _rec("RECONFIG", k=0)
    L = {}
    W = dict(act=0, act2=2, ring=3, r16=4, r32=5, mxs=6, mxd=7, acc=8, part=9, router=10, pout=11, ik=12, logits=13,
             qidx=15, h=16)
    L["W"] = [rc(),
              _rec("MV_HIFI3", n=2, k=4, feed_in=[(W["act"], 4), (W["ring"], 8)], feed_out=[(W["pout"], 2)]),
              _rec("MV_HIFI3", n=1, k=2, a=1, feed_in=[(W["act"], 2), (W["r16"], 2)], feed_out=[(W["pout"], 1)]),
              _rec("MV_SPLIT_HIFI2", n=2, k=3, feed_in=[(W["act"], 6), (W["ring"], 6)], feed_out=[(W["pout"], 2)]),
              _rec("MV_SPLIT_HIFI2", n=1, k=2, a=2, feed_in=[(W["act"], 4), (W["router"], 2)], feed_out=[(W["pout"], 1)]),
              _rec("MV_FP32W", n=1, k=3, feed_in=[(W["act2"], 3), (W["r32"], 3)], feed_out=[(W["pout"], 1)]),
              _rec("HEAD_LOGITS", n=2, k=2, feed_in=[(W["act"], 2), (W["ring"], 4)], feed_out=[(W["logits"], 2)]),
              _rec("COPY", n=3, feed_in=[(W["act"], 3)], feed_out=[(W["act2"], 3)]),
              rc(),   # experts group
              _rec("MX_DECODE", n=3, feed_in=[(W["mxs"], 3)], feed_out=[(W["mxd"], 3)]),
              rc(),
              _rec("MV_MX", n=2, k=2, feed_in=[(W["act"], 2), (W["mxd"], 4)], feed_out=[(W["part"], 2)]),
              rc(),
              _rec("SWIGLU", n=2, a=_f32(0.25), feed_in=[(W["part"], 4)], feed_out=[(W["h"], 2)]),
              rc(),
              _rec("MV_W2", n=2, k=2, feed_in=[(W["h"], 2), (W["mxd"], 4)], feed_out=[(W["part"], 2)]),
              rc(),
              _rec("REDUCE_PARTS", n=2, k=3, feed_in=[(W["part"], 6)], feed_out=[(W["acc"], 2)]),
              rc(),   # index group
              _rec("INDEX_SCORE", n=1, k=2, feed_in=[(W["qidx"], 16), (W["ik"], 4)], feed_out=[(W["logits"], 1)]),
              ]
    A = dict(act=0, q=1, kv=2, sc=3, p=4, red=5, mxs=6, mxd=7, acc=8, part=9, h=16, scal=17, stat=18, aux=19, land=20)
    L["A"] = [rc(),
              _rec("ATTN_QK", n=2, k=2, feed_in=[(A["q"], 2), (A["kv"], 4)], feed_out=[(A["sc"], 1)]),
              rc(),
              _rec("ATTN_SOFTMAX", n=1, feed_in=[(A["sc"], 1), (A["scal"], 1)], feed_out=[(A["p"], 1)]),
              rc(),
              _rec("ATTN_PV", n=2, k=1, feed_in=[(A["p"], 1), (A["kv"], 2)], feed_out=[(A["aux"], 2)]),
              rc(),
              _rec("COMBINE", n=1, k=2, feed_in=[(A["land"], 4)], feed_out=[(A["red"], 1)]),
              rc(),
              _rec("ROPE", n=1, feed_in=[(A["land"], 2), (A["aux"], 2)], feed_out=[(A["red"], 1)]),
              rc(),
              _rec("REDUCE_PARTS", n=1, k=3, a=1, feed_in=[(A["land"], 3)], feed_out=[(A["red"], 1)]),
              rc(),
              _rec("MX_DECODE", n=2, feed_in=[(A["mxs"], 2)], feed_out=[(A["mxd"], 2)]),
              rc(),
              _rec("MV_MX", n=1, k=2, feed_in=[(A["act"], 2), (A["mxd"], 2)], feed_out=[(A["part"], 1)]),
              rc(),
              _rec("SWIGLU", n=1, a=_f32(0.5), feed_in=[(A["part"], 2)], feed_out=[(A["h"], 1)]),
              rc(),
              _rec("REDUCE_PARTS", n=1, k=2, feed_in=[(A["part"], 2)], feed_out=[(A["acc"], 1)]),
              ]
    R = dict(xr=2, xf=3, xp=4, tmp=5, scal=17, stat=18, aux=19, land=20)
    L["R"] = [rc(),
              _rec("HC_MIX", n=2, k=4, feed_in=[(R["xf"], 8)], feed_out=[(R["tmp"], 2)],
                   dm=[_f32(0.25), _f32(0.5), _f32(-1.0), _f32(2.0)]),
              rc(),
              _rec("RMSNORM", n=3, a=_f32(1.0 / 96), feed_in=[(R["tmp"], 3), (R["aux"], 3), (R["scal"], 1)],
                   feed_out=[(R["xr"], 3)]),
              rc(),
              _rec("AR_SUM", n=2, k=4, feed_in=[(R["land"], 8)], feed_out=[(R["xf"], 2)]),
              rc(),
              _rec("TYPECAST", n=2, feed_in=[(R["xf"], 2)], feed_out=[(R["xp"], 2)]),
              rc(),
              _rec("COPY", n=2, feed_in=[(R["xr"], 2)], feed_out=[(R["xp"], 2)]),
              ]
    Q = dict(act=0, q=1, qkv=2, mxs=6, mxd=7, acc=8, part=9, h=16, scal=17, stat=18, aux=19, land=20, out=21)
    L["Q"] = [rc(),
              _rec("RMSNORM", n=2, a=_f32(1.0 / 64), feed_in=[(Q["qkv"], 2), (Q["aux"], 2), (Q["scal"], 1)],
                   feed_out=[(Q["out"], 2)]),
              rc(),
              _rec("ROPE", n=1, feed_in=[(Q["qkv"], 2), (Q["aux"], 2)], feed_out=[(Q["land"], 1)]),
              rc(),
              _rec("PAIR_SOFTMAX", n=1, feed_in=[(Q["qkv"], 4)], feed_out=[(Q["land"], 1)]),
              rc(),
              _rec("MX_DECODE", n=2, feed_in=[(Q["mxs"], 2)], feed_out=[(Q["mxd"], 2)]),
              rc(),
              _rec("MV_MX", n=1, k=2, feed_in=[(Q["act"], 2), (Q["mxd"], 2)], feed_out=[(Q["part"], 1)]),
              rc(),
              _rec("SWIGLU", n=1, a=_f32(0.5), feed_in=[(Q["part"], 2)], feed_out=[(Q["h"], 1)]),
              ]
    L["S"] = [rc(),
              _rec("ROUTER_SCORE", n=2, feed_in=[(2, 4)], feed_out=[(21, 4)]),
              rc(),
              _rec("COPY", n=2, feed_in=[(0, 2)], feed_out=[(1, 2)]),
              ]
    M = dict(act=0, q=1, sk=2, scal=17, stat=18, aux=19, land=20, out=21)
    L["M"] = [rc(),
              _rec("SINKHORN", n=1, k=2, feed_in=[(M["sk"], 1), (M["scal"], 1)], feed_out=[(M["out"], 1)]),
              rc(),
              _rec("HC_MIX", n=2, k=3, feed_in=[(M["land"], 6)], feed_out=[(M["aux"], 2)],
                   dm=[_f32(1.0), _f32(0.5), _f32(0.25)]),
              ]
    SP = dict(act=0, mxs=6, mxd=7, acc=8, part=9, h=16)
    L["SPARE"] = [rc(),
                  _rec("MX_DECODE", n=2, feed_in=[(SP["mxs"], 2)], feed_out=[(SP["mxd"], 2)]),
                  rc(),
                  _rec("MV_MX", n=1, k=2, feed_in=[(SP["act"], 2), (SP["mxd"], 2)], feed_out=[(SP["part"], 1)]),
                  rc(),
                  _rec("SWIGLU", n=1, a=_f32(0.5), feed_in=[(SP["part"], 2)], feed_out=[(SP["h"], 1)]),
                  rc(),
                  _rec("MV_W2", n=1, k=1, feed_in=[(SP["h"], 1), (SP["mxd"], 1)], feed_out=[(SP["part"], 1)]),
                  rc(),
                  _rec("REDUCE_PARTS", n=1, k=2, feed_in=[(SP["part"], 2)], feed_out=[(SP["acc"], 1)]),
                  ]
    # C and IO have no TRISC work: one NOP record each (their DM halves are not executed in SMOKE)
    L["C"] = [_rec("NOP")]
    L["IO"] = [_rec("NOP")]
    return L


def pack_list(records, layers=1):
    hdr = struct.pack("<4I", len(records), layers, 0, 0)
    body = b"".join(struct.pack(f"<{CR_WORDS}I", *r) for r in records)
    return hdr + body


def check_smoke_feeds(plan, lists):
    """host-side guard: every fed CB exists on the role and no feed exceeds its CB capacity (deadlock-free smoke)"""
    errs = []
    for role, recs in lists.items():
        if role not in TRISC_ROLES:
            continue
        caps = {cb: npages for cb, off, total, fmt, page, npages, extra, why in cb_table(plan, role)[0]}
        for r in recs:
            for i in range(5):
                cb, p = r[CR_FEED + 2 * i], r[CR_FEED + 2 * i + 1]
                if cb == FEED_NONE or not p:
                    continue
                if cb not in caps:
                    errs.append(f"{role}: op {r[0]} feeds CB {cb} the role does not have")
                elif p > caps[cb]:
                    errs.append(f"{role}: op {r[0]} feeds {p} pages into CB {cb} of {caps[cb]} pages")
    return errs


def build_40l_lists():
    """Compact per-role CtrlLists that execute all 40 layers with exact per-layer-kind op filtering in dm_main:
      - L0:                 W (window-only)
      - L1:                 Engram + W (LF_ENGRAM)
      - L2, L8, L14:        Full r2 (LF_PAIR_R2 | LF_COMPRESS | LF_INDEX; L14 also LF_ENGRAM)
      - L3..7, 9..13, 15..19, 21..23, 25..27, 29..31, 33..35, 37..39: Reuse (LF_CSA)
      - L20:                Full r1 + cand (LF_COMPRESS | LF_INDEX)
      - L24, L28, L32, L36: Reindex (LF_INDEX)
      - L39:                LM Head (LF_HEAD)
    Fits inside W's 6 KiB unit_plan (21 records = 2,704 B <= 6,144 B)."""
    rc = lambda lreq=0: _rec("RECONFIG", k=0, lreq=lreq)
    L = {}
    W = dict(act=0, act2=2, ring=3, r16=4, r32=5, mxs=6, mxd=7, acc=8, part=9, router=10, pout=11, ik=12, logits=13,
             qidx=15, h=16)
    L["W"] = [
        rc(),
        _rec("MV_HIFI3", n=2, k=4, feed_in=[(W["act"], 4), (W["ring"], 8)], feed_out=[(W["pout"], 2)]),
        _rec("MV_HIFI3", n=1, k=2, a=1, feed_in=[(W["act"], 2), (W["r16"], 2)], feed_out=[(W["pout"], 1)], lreq=LF["ENGRAM"]),
        _rec("MV_HIFI3", n=1, k=2, a=1, feed_in=[(W["act"], 2), (W["r16"], 2)], feed_out=[(W["pout"], 1)], lreq=LF["COMPRESS"]),
        _rec("MV_SPLIT_HIFI2", n=2, k=3, feed_in=[(W["act"], 6), (W["ring"], 6)], feed_out=[(W["pout"], 2)]),
        _rec("MV_SPLIT_HIFI2", n=1, k=2, a=2, feed_in=[(W["act"], 4), (W["router"], 2)], feed_out=[(W["pout"], 1)]),
        _rec("MV_FP32W", n=1, k=3, feed_in=[(W["act2"], 3), (W["r32"], 3)], feed_out=[(W["pout"], 1)]),
        _rec("HEAD_LOGITS", n=2, k=2, feed_in=[(W["act"], 2), (W["ring"], 4)], feed_out=[(W["logits"], 2)], lreq=LF["HEAD"]),
        _rec("COPY", n=3, feed_in=[(W["act"], 3)], feed_out=[(W["act2"], 3)]),
        rc(),   # experts group (every layer)
        _rec("MX_DECODE", n=3, feed_in=[(W["mxs"], 3)], feed_out=[(W["mxd"], 3)]),
        rc(),
        _rec("MV_MX", n=2, k=2, feed_in=[(W["act"], 2), (W["mxd"], 4)], feed_out=[(W["part"], 2)]),
        rc(),
        _rec("SWIGLU", n=2, a=_f32(0.25), feed_in=[(W["part"], 4)], feed_out=[(W["h"], 2)], dm=MCAST_ALL_R0),
        rc(),
        _rec("MV_W2", n=2, k=2, feed_in=[(W["h"], 2), (W["mxd"], 4)], feed_out=[(W["part"], 2)]),
        rc(),
        _rec("REDUCE_PARTS", n=2, k=3, feed_in=[(W["part"], 6)], feed_out=[(W["acc"], 2)]),
        rc(lreq=LF["INDEX"]),   # index group (L2, L8, L14, L20, L24, L28, L32, L36)
        _rec("INDEX_SCORE", n=1, k=2, feed_in=[(W["qidx"], 16), (W["ik"], 4)], feed_out=[(W["logits"], 1)], lreq=LF["INDEX"]),
    ]
    A = dict(act=0, q=1, kv=2, sc=3, p=4, red=5, mxs=6, mxd=7, acc=8, part=9, h=16, scal=17, stat=18, aux=19, land=20)
    L["A"] = [
        rc(),
        _rec("ATTN_QK", n=2, k=2, feed_in=[(A["q"], 2), (A["kv"], 4)], feed_out=[(A["sc"], 1)]),
        rc(),
        _rec("ATTN_SOFTMAX", n=1, feed_in=[(A["sc"], 1), (A["scal"], 1)], feed_out=[(A["p"], 1)]),
        rc(),
        _rec("ATTN_PV", n=2, k=1, feed_in=[(A["p"], 1), (A["kv"], 2)], feed_out=[(A["aux"], 2)]),
        rc(lreq=LF["CSA"]),
        _rec("COMBINE", n=1, k=2, feed_in=[(A["land"], 4)], feed_out=[(A["red"], 1)], dm=MCAST_ALL_R0, lreq=LF["CSA"]),
        rc(),
        _rec("ROPE", n=1, feed_in=[(A["land"], 2), (A["aux"], 2)], feed_out=[(A["red"], 1)], dm=MCAST_ALL_R0),
        rc(),
        _rec("REDUCE_PARTS", n=1, k=3, a=1, feed_in=[(A["land"], 3)], feed_out=[(A["red"], 1)]),
        rc(lreq=LF["ENGRAM"]),
        _rec("REDUCE_PARTS", n=1, k=2, a=1, feed_in=[(A["land"], 2)], feed_out=[(A["red"], 1)], lreq=LF["ENGRAM"]),
        rc(lreq=LF["COMPRESS"]),
        _rec("REDUCE_PARTS", n=1, k=2, a=1, feed_in=[(A["land"], 2)], feed_out=[(A["red"], 1)], lreq=LF["COMPRESS"]),
        rc(),   # experts group (every layer)
        _rec("MX_DECODE", n=2, feed_in=[(A["mxs"], 2)], feed_out=[(A["mxd"], 2)]),
        rc(),
        _rec("MV_MX", n=1, k=2, feed_in=[(A["act"], 2), (A["mxd"], 2)], feed_out=[(A["part"], 1)]),
        rc(),
        _rec("SWIGLU", n=1, a=_f32(0.5), feed_in=[(A["part"], 2)], feed_out=[(A["h"], 1)], dm=MCAST_ALL_R0),
        rc(),
        _rec("MV_W2", n=1, k=1, feed_in=[(A["h"], 1), (A["mxd"], 1)], feed_out=[(A["part"], 1)]),
        rc(),
        _rec("REDUCE_PARTS", n=1, k=2, feed_in=[(A["part"], 2)], feed_out=[(A["acc"], 1)]),
    ]
    R = dict(xr=2, xf=3, xp=4, tmp=5, scal=17, stat=18, aux=19, land=20)
    L["R"] = [
        rc(),
        _rec("HC_MIX", n=2, k=4, feed_in=[(R["xf"], 8)], feed_out=[(R["tmp"], 2)],
             dm=[_f32(0.25), _f32(0.5), _f32(-1.0), _f32(2.0)]),
        rc(),
        _rec("RMSNORM", n=3, a=_f32(1.0 / 96), feed_in=[(R["tmp"], 3), (R["aux"], 3), (R["scal"], 1)],
             feed_out=[(R["xr"], 3)], dm=MCAST_ALL_BOTH),
        rc(),
        _rec("AR_SUM", n=2, k=4, feed_in=[(R["land"], 8)], feed_out=[(R["xf"], 2)]),
        rc(lreq=LF["ENGRAM"]),
        _rec("AR_SUM", n=1, k=2, feed_in=[(R["land"], 4)], feed_out=[(R["xf"], 1)], lreq=LF["ENGRAM"]),
        rc(),
        _rec("TYPECAST", n=2, feed_in=[(R["xf"], 2)], feed_out=[(R["xp"], 2)]),
        rc(),
        _rec("COPY", n=2, feed_in=[(R["xr"], 2)], feed_out=[(R["xp"], 2)]),
        rc(lreq=LF["HEAD"]),
        _rec("RMSNORM", n=3, a=_f32(1.0 / 96), feed_in=[(R["tmp"], 3), (R["aux"], 3), (R["scal"], 1)],
             feed_out=[(R["xr"], 3)], dm=MCAST_ALL_BOTH, lreq=LF["HEAD"]),
    ]
    Q = dict(act=0, q=1, qkv=2, mxs=6, mxd=7, acc=8, part=9, h=16, scal=17, stat=18, aux=19, land=20, out=21)
    L["Q"] = [
        rc(),
        _rec("RMSNORM", n=2, a=_f32(1.0 / 64), feed_in=[(Q["qkv"], 2), (Q["aux"], 2), (Q["scal"], 1)],
             feed_out=[(Q["out"], 2)], dm=MCAST_ALL_R0),
        rc(),
        _rec("ROPE", n=1, feed_in=[(Q["qkv"], 2), (Q["aux"], 2)], feed_out=[(Q["land"], 1)]),
        rc(lreq=LF["PAIR_R2"]),   # ratio-2 pair softmax (L2, L8, L14)
        _rec("PAIR_SOFTMAX", n=1, feed_in=[(Q["qkv"], 4)], feed_out=[(Q["land"], 1)], lreq=LF["PAIR_R2"]),
        rc(),
        _rec("MX_DECODE", n=2, feed_in=[(Q["mxs"], 2)], feed_out=[(Q["mxd"], 2)]),
        rc(),
        _rec("MV_MX", n=1, k=2, feed_in=[(Q["act"], 2), (Q["mxd"], 2)], feed_out=[(Q["part"], 1)]),
        rc(),
        _rec("SWIGLU", n=1, a=_f32(0.5), feed_in=[(Q["part"], 2)], feed_out=[(Q["h"], 1)], dm=MCAST_ALL_R0),
        rc(),
        _rec("MV_W2", n=1, k=1, feed_in=[(Q["h"], 1), (Q["mxd"], 1)], feed_out=[(Q["part"], 1)]),
        rc(),
        _rec("REDUCE_PARTS", n=1, k=2, feed_in=[(Q["part"], 2)], feed_out=[(Q["acc"], 1)]),
    ]
    L["S"] = [
        rc(),
        _rec("ROUTER_SCORE", n=2, feed_in=[(2, 4)], feed_out=[(21, 4)], dm=[0] + MCAST_ALL_BOTH),
        rc(lreq=LF["INDEX"]),
        _rec("ROUTER_SCORE", n=2, feed_in=[(2, 4)], feed_out=[(21, 4)], dm=[0] + MCAST_ALL_R0 + [0, 0, 1, 1], lreq=LF["INDEX"]),
        rc(),
        _rec("COPY", n=2, feed_in=[(0, 2)], feed_out=[(1, 2)]),
    ]
    M = dict(act=0, q=1, sk=2, scal=17, stat=18, aux=19, land=20, out=21)
    L["M"] = [
        rc(),
        _rec("SINKHORN", n=1, k=2, feed_in=[(M["sk"], 1), (M["scal"], 1)], feed_out=[(M["out"], 1)], dm=MCAST_R_CLUSTER),
        rc(),
        _rec("HC_MIX", n=2, k=3, feed_in=[(M["land"], 6)], feed_out=[(M["aux"], 2)],
             dm=[_f32(1.0), _f32(0.5), _f32(0.25)]),
    ]
    SP = dict(act=0, mxs=6, mxd=7, acc=8, part=9, h=16)
    L["SPARE"] = [
        rc(),
        _rec("MX_DECODE", n=2, feed_in=[(SP["mxs"], 2)], feed_out=[(SP["mxd"], 2)]),
        rc(),
        _rec("MV_MX", n=1, k=2, feed_in=[(SP["act"], 2), (SP["mxd"], 2)], feed_out=[(SP["part"], 1)]),
        rc(),
        _rec("SWIGLU", n=1, a=_f32(0.5), feed_in=[(SP["part"], 2)], feed_out=[(SP["h"], 1)], dm=MCAST_ALL_R0),
        rc(),
        _rec("MV_W2", n=1, k=1, feed_in=[(SP["h"], 1), (SP["mxd"], 1)], feed_out=[(SP["part"], 1)]),
        rc(),
        _rec("REDUCE_PARTS", n=1, k=2, feed_in=[(SP["part"], 2)], feed_out=[(SP["acc"], 1)]),
    ]
    L["C"] = [
        _rec("NOP"),
        _rec("NOP", k=1, lreq=LF["CSA"]),
    ]
    L["IO"] = [
        _rec("NOP"),
        _rec("NOP", k=1, dm=MCAST_ALL_R0, lreq=LF["ENGRAM"]),
        _rec("NOP", n=1, lreq=LF["HEAD"]),
    ]
    return L


def expected_40l_counts(lists, layers: int = 40, maxit: int = 1) -> dict[str, int]:
    """Exact number of CtrlRecords executed per role across `layers` layers and `maxit` token iterations."""
    out = {}
    for role, recs in lists.items():
        per_tok = 0
        for layer in range(layers):
            lf = layer_feats(layer, layers)
            for r in recs:
                lreq = (r[CR_FLAGS] >> 2) & 0x3F
                if lreq == 0 or (lf & lreq) == lreq:
                    per_tok += 1
        out[role] = per_tok * maxit
    return out


def expected_40l_feeds(lists, layers: int = 40, maxit: int = 1) -> dict[str, tuple[int, int]]:
    """Exact (feed_in, feed_out) page counts per role across `layers` layers and `maxit` token iterations."""
    out = {}
    for role, recs in lists.items():
        fin, fout = 0, 0
        for layer in range(layers):
            lf = layer_feats(layer, layers)
            for r in recs:
                lreq = (r[CR_FLAGS] >> 2) & 0x3F
                if lreq == 0 or (lf & lreq) == lreq:
                    fin += sum(r[CR_FEED + 2 * i + 1] for i in range(3) if r[CR_FEED + 2 * i] != FEED_NONE)
                    fout += sum(r[CR_FEED + 7 + 2 * i] for i in range(2) if r[CR_FEED + 6 + 2 * i] != FEED_NONE)
        out[role] = (fin * maxit, fout * maxit)
    return out


def load_dram_arena_plan(path=Q01_ARENA_PATH) -> dict:
    """Load and verify the 8-chip DRAM arena layout (q01_dram_arena.json) starting at RT_DRAM_BASE = 2968640."""
    arena_plan = json.load(open(path))
    assert int(arena_plan["dram_unreserved_base"]) == RT_DRAM_BASE, arena_plan["dram_unreserved_base"]
    prev_end = 0
    for r in arena_plan["layout"]:
        addr = int(r["addr"])
        assert addr >= prev_end and addr % 64 == 0, r
        if "pages_per_bank" in r and "page_bytes" in r:
            prev_end = addr + int(r["pages_per_bank"]) * int(r["page_bytes"])
        elif "bytes_per_bank" in r:
            prev_end = addr + int(r["bytes_per_bank"])
    return arena_plan


def shared_slot_dram_addr(slot: int, page: int) -> tuple[int, int]:
    """Compute (bank, dram_addr) for shared MX expert slot `s` (0..4299) and page `p` (0..539)."""
    if slot < 0 or slot > 4299:
        raise ValueError(f"slot {slot} out of bounds [0, 4299]")
    if page < 0 or page > 539:
        raise ValueError(f"page {page} out of bounds [0, 539]")
    bank = int(page) % 12
    addr = SHARED_DRAM_BASE + (45 * int(slot) + (int(page) // 12)) * 4352
    assert addr + 4352 <= ARENA_TOP, (slot, page, addr)
    return bank, addr


def bind_dram_resident_arena(residents_dir=RESIDENTS_DIR, q01_path=Q01_ARENA_PATH, ttnn=None, mesh=None,
                             arena_addr: int = ARENA_ADDR_PREDICTED) -> dict:
    """Bind the 8-chip DRAM Resident Arena at RT_DRAM = 2968640 and stage LDT[0..1] into L1 OFF_ldt_rows (45440)."""
    import zlib
    q01 = load_dram_arena_plan(q01_path)
    schema_path = os.path.join(residents_dir, "schema.json")
    schema = json.load(open(schema_path))
    assert int(schema["n_layers"]) == 40 and int(schema["n_banks"]) == 12
    assert int(schema["residents_bytes_per_chip"]) == 1769340928

    chip_manifests = []
    ldt_blobs = []
    for c in range(8):
        cdir = os.path.join(residents_dir, f"chip{c}")
        ldt_p = os.path.join(cdir, "ldt.bin")
        ldt_bytes = open(ldt_p, "rb").read()
        assert len(ldt_bytes) == 10496, (c, len(ldt_bytes))
        magic = struct.unpack_from("<H", ldt_bytes, 0)[0]
        assert magic == 0x4C44, (c, hex(magic))
        crc = zlib.crc32(ldt_bytes) & 0xFFFFFFFF
        assert crc == int(schema["ldt_chip_crc32"][c]), (c, crc)
        ldt_blobs.append(ldt_bytes)
        banks = []
        for b in range(12):
            bp = os.path.join(cdir, f"residents_bank{b:02d}.bin")
            bsz = os.path.getsize(bp) if os.path.exists(bp) else int(schema["residents_bank_bytes"][b])
            assert bsz == int(schema["residents_bank_bytes"][b]), (c, b, bsz)
            banks.append({"bank": b, "path": bp, "bytes": bsz, "dram_addr": RT_DRAM_BASE})
        chip_manifests.append({"chip": c, "ldt_crc32": crc, "ldt_bytes": len(ldt_bytes), "banks": banks})

    # If live ttnn mesh is supplied, stage LDT[0..1] (512 bytes) into L1 OFF_ldt_rows (45440) across all 8 chips
    ldt_staged_cores = 0
    if ttnn is not None and mesh is not None:
        plan = load_plan()
        dev_ids = [int(d) for d in mesh.get_device_ids()]
        for chip_idx, dev_id in enumerate(dev_ids):
            ldt_pair = ldt_blobs[chip_idx][:SIZE_LDT_ROWS]
            cells = role_cells(plan, chip_idx)
            for role in ("W", "A", "Q", "SPARE"):
                for x, y, _ in cells.get(role, ()):
                    vc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                    ttnn.cluster.write_to_core(dev_id, int(vc.x), int(vc.y), arena_addr + OFF_LDT_ROWS, ldt_pair)
                    ldt_staged_cores += 1

    return {
        "ok": 1,
        "rt_dram_arg": RT_DRAM,
        "rt_dram_base": RT_DRAM_BASE,
        "ldt_dram_base": LDT_DRAM_BASE,
        "shared_dram_base": SHARED_DRAM_BASE,
        "arena_top": ARENA_TOP,
        "off_ldt_rows": OFF_LDT_ROWS,
        "size_ldt_rows": SIZE_LDT_ROWS,
        "off_wo_bcast": OFF_WO_BCAST,
        "size_wo_bcast": SIZE_WO_BCAST,
        "chips": len(chip_manifests),
        "residents_bytes_per_chip": int(schema["residents_bytes_per_chip"]),
        "ldt_staged_cores": ldt_staged_cores,
        "layout_regions": [r["name"] for r in q01["layout"]],
    }


def bind_cpp_pager(nslot: int = 4300, key: int = 0x5EA71401, depth: int = 2,
                   ready_addr: int = READY_ADDR_PREDICTED, d2h_addr: int = D2H_CFG_ADDR_PREDICTED,
                   shm_dir: str = "/dev/shm/mk41", keep_alive: bool = False) -> dict:
    """Attach libk15_pager.so (HostPager) to S-role READY (0x56F60/356192) and IO-role D2H_CFG (0x56F20/356128)."""
    import ctypes
    import subprocess
    pager_cpp = os.path.join(MK, "kernels", "paging", "k15_pager.cpp")
    if not os.path.exists(PAGER_SO_PATH) or (os.path.exists(pager_cpp) and os.path.getmtime(pager_cpp) > os.path.getmtime(PAGER_SO_PATH)):
        subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-pthread", pager_cpp, "-o", PAGER_SO_PATH], check=True)
    assert os.path.exists(PAGER_SO_PATH), f"Missing {PAGER_SO_PATH}"
    assert ready_addr - d2h_addr == 64, (ready_addr, d2h_addr)
    assert depth == 2, depth
    lib = ctypes.CDLL(PAGER_SO_PATH)
    lib.pager_new.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib.pager_new.restype = ctypes.c_void_p
    lib.pager_free.argtypes = [ctypes.c_void_p]
    lib.pager_free.restype = None
    lib.pager_inflight_count.argtypes = [ctypes.c_void_p]
    lib.pager_inflight_count.restype = ctypes.c_uint32
    ptr = lib.pager_new(int(nslot), int(key) & 0xFFFFFFFF, int(depth))
    assert ptr is not None and ptr != 0
    try:
        inflight = int(lib.pager_inflight_count(ptr))
    finally:
        if not keep_alive:
            lib.pager_free(ptr)
    out = {
        "ok": 1,
        "pager_so": PAGER_SO_PATH,
        "nslot": int(nslot),
        "cq_depth": int(depth),
        "initial_inflight": inflight,
        "ready_addr": int(ready_addr),
        "d2h_cfg_addr": int(d2h_addr),
        "shm_mx_dir": os.path.join(shm_dir, "mx"),
        "shm_engram_dir": os.path.join(shm_dir, "engram"),
    }
    if keep_alive:
        out["pager_ptr"] = int(ptr)
    return out


def pack_chip_map(cells: dict, my_x: int, my_y: int) -> bytes:
    """Pack the 128-byte ChipMap struct (dmk_common.hpp) for core (my_x, my_y) using canonical prod role_cells."""
    w_xy = [to_noc_coord(x, y) for x, y, _ in cells["W"]]
    a_xy = [to_noc_coord(x, y) for x, y, _ in cells["A"]]
    sp_xy = [to_noc_coord(x, y) for x, y, _ in cells["SPARE"]]
    r_xy = [to_noc_coord(x, y) for x, y, _ in cells["R"]]
    assert len(w_xy) == 24 and len(a_xy) == 20 and len(sp_xy) == 9 and len(r_xy) == 5
    c_xy = to_noc_coord(*cells["C"][0][:2])
    io_xy = to_noc_coord(*cells["IO"][0][:2])
    m_xy = to_noc_coord(*cells["M"][0][:2])
    q_xy = to_noc_coord(*cells["Q"][0][:2])
    s_xy = to_noc_coord(*cells["S"][0][:2])
    my_xy = to_noc_coord(my_x, my_y)
    blob = struct.pack("<24H20H9H5H6H", *w_xy, *a_xy, *sp_xy, *r_xy, c_xy, io_xy, m_xy, q_xy, s_xy, my_xy)
    assert len(blob) == 128
    return blob


def pack_mx_worker_blob(mw: dict | None) -> bytes:
    """Pack MxWorkerHdr (16 B) + column-interleaved MxPlanEntry[] (8 B each) for one of the 54 MX workers."""
    if not mw:
        return struct.pack("<8B2I", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    pick = int(mw["w13"]["pick"])
    pair = int(mw["w13"]["pair"])
    w2_cols = [int(c) for c in mw["w2"]]
    w2_n0 = w2_cols[0]
    w2_nn = len(w2_cols)
    assert w2_cols == list(range(w2_n0, w2_n0 + w2_nn)), w2_cols
    raw = mw["plan"]
    w13_e = [list(e) for e in raw if int(e[6]) in (0, 1)]
    assert len(w13_e) == 8, len(w13_e)
    w2_raw = [list(e) for e in raw if int(e[6]) == 2]
    full_e = [e for e in w2_raw if int(e[4]) == 8]
    rem_by_slot: dict[int, list[int]] = {}
    for e in w2_raw:
        if int(e[4]) < 8:
            for k in range(int(e[4])):
                slot = int(e[3]) + k
                assert slot not in rem_by_slot, (w2_cols, slot)
                rem_by_slot[slot] = [e[0], e[1], 1, slot, 1, e[5], e[6], e[7]]
    assert len(full_e) == w2_nn and len(rem_by_slot) == w2_nn, (w2_nn, len(full_e), len(rem_by_slot))
    w2_interleaved = []
    for j in range(w2_nn):
        w2_interleaved.append(full_e[j])
        w2_interleaved.append(rem_by_slot[(w2_n0 + j) % 8])
    hdr = struct.pack("<8B2I", 1, pick, pair, w2_n0, w2_nn, 8, 2 * w2_nn, 0, 0, 0)
    body = b"".join(struct.pack("<8B", *(int(v) for v in e)) for e in (w13_e + w2_interleaved))
    return hdr + body


def build_w_unit_tables(geom) -> list[tuple[bytes, list[int], list[int], int]]:
    """Build deduplicated WUnitDesc[] tables across L=0..40 (40 body layers + L40 head) for W slices s=0..23."""
    WU_HAS_PARTNER = 1 << 0
    WU_FL_SPLIT = 1 << 1
    WU_FL_MHC = 1 << 2
    WU_FL_RS8 = 1 << 3
    WU_ACT_H = 1 << 4
    WU_HEAD = 1 << 5
    WU_COMP_ODD = 1 << 6
    WU_Q_BCAST = 1 << 7
    raw_extra_rs8 = os.environ.get("MK_DMK_EXTRA_RS8_MVS", os.environ.get("DMK_EXTRA_RS8_MVS", "")).strip()
    extra_rs8 = (
        set()
        if raw_extra_rs8.lower() in ("", "none", "off")
        else {int(x.strip()) for x in raw_extra_rs8.split(",") if x.strip()}
    )
    raw_rs8_mvs = os.environ.get("MK_DMK_RS8_MVS", "").strip()
    if raw_rs8_mvs.lower() in ("", "default"):
        rs8_mvs: set[int] | None = {12, 0, 2, 5} | extra_rs8
    elif raw_rs8_mvs.lower() == "all":
        rs8_mvs = None
    elif raw_rs8_mvs.lower() in ("none", "off"):
        rs8_mvs = {12} | extra_rs8
    else:
        rs8_mvs = {int(x.strip()) for x in raw_rs8_mvs.split(",") if x.strip()} | {12} | extra_rs8

    bps = [geom.layer_bank_plan(L) for L in range(40)] + [geom.head_bank_plan()]
    out = []
    for s in range(24):
        b = s // 2
        seq_map: dict[tuple[bytes, ...], tuple[int, int]] = {}
        flat_units: list[bytes] = []
        layer_u0 = [0] * 41
        layer_un = [0] * 41
        for L, bp in enumerate(bps):
            bank_units = bp["banks"][b]
            ul = bp["core_units"][s]
            if L < 40:
                ul = (
                    [u for u in ul if int(u["matvec_id"]) < 7]
                    + [u for u in ul if int(u["matvec_id"]) in (8, 9)]
                    + [u for u in ul if int(u["matvec_id"]) == 7]
                    + [u for u in ul if int(u["matvec_id"]) in (10, 11)]
                    + [u for u in ul if int(u["matvec_id"]) == 12]
                    + [u for u in ul if int(u["matvec_id"]) in (13, 14, 15)]
                    + [u for u in ul if int(u["matvec_id"]) > 15]
                )
            packed_list: list[bytes] = []
            for u in ul:
                mv_id = int(u["matvec_id"])
                fl_str = u["fl"]
                fl = 0
                if int(u["member"]) == 0 and any(
                    int(u2["matvec_ord"]) == int(u["matvec_ord"]) and int(u2["member"]) == 1 for u2 in bank_units
                ):
                    fl |= WU_HAS_PARTNER
                if fl_str == "mhc":
                    fl |= WU_FL_MHC
                elif int(u["nk"]) <= 16 and (
                    (mv_id not in (7, 11)) if rs8_mvs is None else (mv_id in rs8_mvs)
                ):
                    fl |= WU_FL_RS8
                elif fl_str == "split":
                    fl |= WU_FL_SPLIT
                if mv_id == 16:
                    fl |= WU_ACT_H
                if mv_id == 17:
                    fl |= WU_HEAD
                if mv_id == 9 and L in (2, 8, 14):
                    fl |= WU_COMP_ODD
                if mv_id in (7, 8, 9):
                    fl |= WU_Q_BCAST

                k0 = int(u["k0"])
                if mv_id in (6, 15):
                    a0 = 160 + k0
                elif mv_id == 9:
                    a0 = 64 + k0
                else:
                    a0 = k0

                packed_list.append(
                    struct.pack(
                        "<4BH2B2H",
                        mv_id,
                        fl,
                        int(u["nk"]),
                        a0,
                        int(u["J"]),
                        int(u["bct"]),
                        int(u["s"]),
                        int(u["bank_tile_off"]),
                        int(u["n_tiles"]),
                    )
                )
            key = tuple(packed_list)
            if key not in seq_map:
                u0 = len(flat_units)
                flat_units.extend(packed_list)
                seq_map[key] = (u0, len(packed_list))
            layer_u0[L], layer_un[L] = seq_map[key]
        out.append((b"".join(flat_units), layer_u0, layer_un, len(flat_units)))
    return out


def pack_dmk_plan_hdr(
    *,
    layer_start: int,
    layer_count: int,
    n_w_units: int,
    mx_plan_off: int,
    phys_banks: list[int],
    d2h_dram_base: int = 0,
    engram_dram_base: int = 0,
    rope_dram_base: int = 0,
    tok_in_dram_base: int = 0,
    layer_u0: list[int] | None = None,
    layer_un: list[int] | None = None,
) -> bytes:
    """Pack the 208-byte DmkPlanHdr struct (dmk_common.hpp)."""
    u0 = list(layer_u0) if layer_u0 is not None else [0] * 41
    un = list(layer_un) if layer_un is not None else [0] * 41
    assert len(phys_banks) == 12 and len(u0) == 41 and len(un) == 41
    blob = struct.pack(
        "<I4H12B4I41H41HI",
        DMK_PLAN_MAGIC,
        int(layer_start),
        int(layer_count),
        int(n_w_units),
        int(mx_plan_off),
        *(int(b) for b in phys_banks),
        int(d2h_dram_base) & 0xFFFFFFFF,
        int(engram_dram_base) & 0xFFFFFFFF,
        int(rope_dram_base) & 0xFFFFFFFF,
        int(tok_in_dram_base) & 0xFFFFFFFF,
        *(int(v) for v in u0),
        *(int(v) for v in un),
        0,
    )
    assert len(blob) == 208
    return blob


def build_prod_core_plans(
    plan: dict,
    geom,
    chip_idx: int,
    *,
    layer_start: int = 0,
    layer_count: int = 41,
    d2h_dram_base: int = 0,
    engram_dram_base: int = 0,
    rope_dram_base: int = 0,
    tok_in_dram_base: int = 0,
    w_tables: list | None = None,
) -> dict[tuple[int, int], bytes]:
    """Build UNIT_PLAN_OFF L1 blobs for all 63 MK cores on `chip_idx`."""
    if w_tables is None:
        w_tables = build_w_unit_tables(geom)
    cells = role_cells(plan, chip_idx, prod=True)
    phys_banks = [int(plan["chips"][chip_idx]["w_pairs"][b]["bank"]) for b in range(12)]
    mx_map = plan["chips"][chip_idx]["mx_workers"]
    core_blobs: dict[tuple[int, int], bytes] = {}

    for role, rcells in cells.items():
        if role == "AUX":
            continue
        _, cap = ctrl_list_addr_off(plan, role, prod=True)
        for idx, (x, y, _) in enumerate(rcells):
            mw = mx_map.get(f"{x},{y}")
            if role == "W":
                w_blob, u0, un, n_u = w_tables[idx]
                raw_len = 208 + len(w_blob)
                pad_len = ((raw_len + 15) & ~15) - raw_len
                mx_off = raw_len + pad_len
                mx_blob = pack_mx_worker_blob(mw)
                hdr = pack_dmk_plan_hdr(
                    layer_start=layer_start,
                    layer_count=layer_count,
                    n_w_units=n_u,
                    mx_plan_off=mx_off,
                    phys_banks=phys_banks,
                    d2h_dram_base=d2h_dram_base,
                    engram_dram_base=engram_dram_base,
                    rope_dram_base=rope_dram_base,
                    tok_in_dram_base=tok_in_dram_base,
                    layer_u0=u0,
                    layer_un=un,
                )
                blob = hdr + w_blob + (b"\0" * pad_len) + mx_blob
            elif role in ("A", "Q", "SPARE"):
                mx_off = 208
                mx_blob = pack_mx_worker_blob(mw)
                hdr = pack_dmk_plan_hdr(
                    layer_start=layer_start,
                    layer_count=layer_count,
                    n_w_units=0,
                    mx_plan_off=mx_off,
                    phys_banks=phys_banks,
                    d2h_dram_base=d2h_dram_base,
                    engram_dram_base=engram_dram_base,
                    rope_dram_base=rope_dram_base,
                    tok_in_dram_base=tok_in_dram_base,
                )
                blob = hdr + mx_blob
            else:
                blob = pack_dmk_plan_hdr(
                    layer_start=layer_start,
                    layer_count=layer_count,
                    n_w_units=0,
                    mx_plan_off=0,
                    phys_banks=phys_banks,
                    d2h_dram_base=d2h_dram_base,
                    engram_dram_base=engram_dram_base,
                    rope_dram_base=rope_dram_base,
                    tok_in_dram_base=tok_in_dram_base,
                )
            assert len(blob) <= cap, (role, idx, len(blob), cap)
            core_blobs[(x, y)] = blob
    return core_blobs


def setup_fabric_args_1x8(ttnn, mesh, plan: dict) -> list[tuple[list[int], list]]:
    """Build 1x8 ring east+west fabric connection args & semaphores for Role C across all chips."""
    n_chips = len(mesh.get_device_ids())
    fn = [mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, c)) for c in range(n_chips)]
    out = []
    for c in range(n_chips):
        cells = role_cells(plan, c, prod=True)
        cx, cy, _ = cells["C"][0]
        core_c = ttnn.CoreCoord(cx, cy)
        scratch = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
        links_e = [int(v) for v in ttnn.get_forwarding_link_indices(fn[c], fn[(c + 1) % n_chips])]
        east = [int(v) for v in ttnn.setup_fabric_connection(
            fn[c], fn[(c + 1) % n_chips], links_e[0] if links_e else 0, scratch, core_c
        )]
        links_w = [int(v) for v in ttnn.get_forwarding_link_indices(fn[c], fn[(c - 1) % n_chips])]
        west = [int(v) for v in ttnn.setup_fabric_connection(
            fn[c], fn[(c - 1) % n_chips], links_w[0] if links_w else 0, scratch, core_c
        )]
        out.append(([1] + east + [1] + west, list(scratch.semaphores)))
    return out


def pack_tok_bcast(
    *,
    seq: int = 1,
    mode: int = 1,
    pos: int = 0,
    tok: int = 0,
    flags: int = 0,
    temperature: float = 0.0,
    embed_base: int = 0,
    mx_slot_stride: int = 0,
    n_mx_slots: int = 0,
    is_io_chip: int = 0,
    logits_dram_base: int = 0,
    kv_cand_blocks_addr: int = 0,
    max_seq: int = 8192,
) -> bytes:
    """Pack the 64-byte TokBcast struct (dmk_common.hpp) at OFF_TOK_BCAST (1072000)."""
    temp_bits = struct.unpack("<I", struct.pack("<f", float(temperature)))[0]
    blob = struct.pack(
        "<16I",
        int(seq) & 0xFFFFFFFF,
        int(mode) & 0xFFFFFFFF,
        int(pos) & 0xFFFFFFFF,
        int(tok) & 0xFFFFFFFF,
        int(flags) & 0xFFFFFFFF,
        temp_bits,
        int(embed_base) & 0xFFFFFFFF,
        int(mx_slot_stride) & 0xFFFFFFFF,
        int(n_mx_slots) & 0xFFFFFFFF,
        int(is_io_chip) & 0xFFFFFFFF,
        int(logits_dram_base) & 0xFFFFFFFF,
        int(kv_cand_blocks_addr) & 0xFFFFFFFF,
        int(max_seq) & 0xFFFFFFFF,
        0,
        0,
        0,
    )
    assert len(blob) == 64
    return blob


def pack_token_record(
    *,
    seq: int,
    pos: int,
    host_token: int,
    mode: int = 1,
    temperature: float = 0.0,
    flags: int = 0,
    engram_bytes: bytes = b"",
    rope_f32: list[float] | None = None,
    embed_base: int = 0,
    mx_slot_stride: int = 0,
    n_mx_slots: int = 0,
    floor_pos: int = 0,
    logits_dram_base: int = 0,
    max_seq: int = 8192,
) -> bytes:
    """Pack a 13,760-byte mk41::TokenRecord with IEEE CRC-32 matching host_io.hpp::intake."""
    import zlib

    eg = bytearray(12672)
    n_eg_rows = 0
    if engram_bytes:
        assert len(engram_bytes) <= 12672
        eg[: len(engram_bytes)] = engram_bytes
        n_eg_rows = len(engram_bytes) // 264

    rope_words = [0] * 256
    n_rope_pos = 0
    if rope_f32 is not None:
        assert len(rope_f32) <= 192
        for i, fv in enumerate(rope_f32):
            rope_words[i] = struct.unpack("<I", struct.pack("<f", float(fv)))[0]
        n_rope_pos = 1
    rope_words[192] = int(embed_base) & 0xFFFFFFFF
    rope_words[193] = int(mx_slot_stride) & 0xFFFFFFFF
    rope_words[194] = int(n_mx_slots) & 0xFFFFFFFF
    rope_words[195] = int(floor_pos) & 0xFFFFFFFF
    rope_words[196] = int(logits_dram_base) & 0xFFFFFFFF
    rope_words[197] = int(max_seq) & 0xFFFFFFFF

    payload = bytes(eg) + struct.pack("<256I", *rope_words)
    assert len(payload) == 13696
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    hdr = struct.pack(
        "<5If2I2H3I4I",
        MAGIC_TOKEN_RECORD,
        int(seq) & 0xFFFFFFFF,
        int(mode) & 0xFFFFFFFF,
        int(pos) & 0xFFFFFFFF,
        int(host_token) & 0xFFFFFFFF,
        float(temperature),
        0,
        0,
        int(n_eg_rows),
        int(n_rope_pos),
        int(flags) & 0xFFFFFFFF,
        len(payload),
        crc,
        0,
        0,
        0,
        0,
    )
    assert len(hdr) == 64
    return hdr + payload


def stage_prod_chip_l1(
    ttnn,
    mesh,
    plan: dict,
    arena_addr: int,
    store,
    *,
    layer_start: int = 0,
    layer_count: int = 41,
    d2h_dram_base: int = 0,
    tok_in_dram_base: int = 0,
    io_chip: int = 0,
    reset_s_dir: bool = True,
) -> dict:
    """Zero control/epoch/ring L1 regions and upload ChipMap + DmkPlanHdr/WUnitDesc/MxWorkerHdr across all 8 chips."""
    dev_ids = [int(d) for d in mesh.get_device_ids()]
    w_tables = getattr(store, "_w_tables", None)
    if w_tables is None:
        w_tables = build_w_unit_tables(store.geom)
        store._w_tables = w_tables
    vcs: dict[tuple[int, int], tuple[int, int]] = {}

    def vc(x: int, y: int) -> tuple[int, int]:
        if (x, y) not in vcs:
            c = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            vcs[(x, y)] = (int(c.x), int(c.y))
        return vcs[(x, y)]

    z192 = b"\0" * 192
    z320 = b"\0" * 320
    z_c = b"\0" * (320 + 2176)
    w_plan_bytes = 0

    for chip_idx, dev_id in enumerate(dev_ids):
        cells = role_cells(plan, chip_idx, prod=True)
        plans = build_prod_core_plans(
            plan,
            store.geom,
            chip_idx,
            layer_start=layer_start,
            layer_count=layer_count,
            d2h_dram_base=d2h_dram_base,
            engram_dram_base=store.dram_engram_base,
            rope_dram_base=store.dram_rope_base,
            tok_in_dram_base=tok_in_dram_base,
            w_tables=w_tables,
        )
        tb_default = pack_tok_bcast(
            seq=1,
            mode=1,
            pos=0,
            tok=0,
            flags=0,
            embed_base=store.dram_embed_base,
            mx_slot_stride=store.mx_slot_stride,
            n_mx_slots=len(store.mx_slot_ts),
            is_io_chip=1 if chip_idx == io_chip else 0,
            logits_dram_base=store.dram_logits_base,
            kv_cand_blocks_addr=store.kv_layout.cand_blocks_addr(),
            max_seq=int(store.kv_layout.max_seq),
        )
        for role, rcells in cells.items():
            if role == "AUX":
                continue
            for idx, (x, y, _) in enumerate(rcells):
                X, Y = vc(x, y)
                off_cnt = region_off(plan, role, "counters")[0]
                # Zero ready_bcast (45248, 64 B) + common_ctl (45312, 128 B)
                ttnn.cluster.write_to_core(dev_id, X, Y, arena_addr + 45248, z192)
                # Zero counters (off_cnt, 256 B) + diag (off_cnt + 256, 64 B) (+ C cmd_ring/wr/rd on C)
                if role == "C":
                    ttnn.cluster.write_to_core(dev_id, X, Y, arena_addr + off_cnt, z_c)
                else:
                    ttnn.cluster.write_to_core(dev_id, X, Y, arena_addr + off_cnt, z320)
                if role == "IO":
                    # Zero rec_work hdr (75392, 64 B), doorbells (89152, 64 B), req_ring + req_ctl (89216, 2112 B)
                    ttnn.cluster.write_to_core(dev_id, X, Y, arena_addr + 75392, b"\0" * 64)
                    ttnn.cluster.write_to_core(dev_id, X, Y, arena_addr + 89152, b"\0" * 2176)
                elif role == "S" and reset_s_dir:
                    # Zero slots[0] (78592, 64 B) + dir_pools (114016, 320 B) so ensure_dir_init runs cleanly
                    ttnn.cluster.write_to_core(dev_id, X, Y, arena_addr + 78592, b"\0" * 64)
                    ttnn.cluster.write_to_core(dev_id, X, Y, arena_addr + 114016, z320)

                # Write ChipMap (128 B) + default TokBcast (64 B) + zeroed MCAST_EPOCHS (64 B) at 1071872
                tail_blob = pack_chip_map(cells, x, y) + tb_default + (b"\0" * 64)
                ttnn.cluster.write_to_core(dev_id, X, Y, arena_addr + OFF_CHIP_MAP, tail_blob)

                p_blob = plans[(x, y)]
                if role == "W" and chip_idx == 0 and idx == 0:
                    w_plan_bytes = len(p_blob)
                ttnn.cluster.write_to_core(dev_id, X, Y, arena_addr + UNIT_PLAN_OFF, p_blob)

    return {"w_unit_plan_bytes": w_plan_bytes, "n_w_units_core0": w_tables[0][3]}


def mk_ordered_cores(plan: dict) -> list[tuple[int, int]]:
    """Return the 63 non-AUX worker cores in strict (y, x) row-major order matching ShardOrientation.ROW_MAJOR."""
    aux_xy = tuple(role_cells(plan, 0, prod=True)["AUX"][0][:2])
    return [(x, y) for y in range(8) for x in range(8) if (x, y) != aux_xy]


def make_mk_corerangeset(ttnn, plan: dict):
    """Build CoreRangeSet over the 63 non-AUX cores in strict (y, x) row-major order."""
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in mk_ordered_cores(plan)]
    )


def build_prod_arena_u8(
    plan: dict,
    store,
    *,
    n_chips: int = 8,
    layer_start: int = 0,
    layer_count: int = 41,
    d2h_dram_base: int = 0,
    tok_in_dram_base: int = 0,
    io_chip: int = 0,
    pos: int = 0,
    tok: int = 0,
    tok_flags: int = 0,
    s_dir_blobs: tuple | None = None,
) -> tuple[object, dict[tuple[int, int], int]]:
    """Build full [n_chips, 63, arena_bytes] uint8 L1 image in host RAM (zero slow UMD Ethernet writes)."""
    import numpy as np

    w_tables = getattr(store, "_w_tables", None)
    if w_tables is None:
        w_tables = build_w_unit_tables(store.geom)
        store._w_tables = w_tables

    ordered = mk_ordered_cores(plan)
    xy_to_idx = {xy: i for i, xy in enumerate(ordered)}
    arena_bytes = int(plan["l1"]["arena_bytes"])
    img = np.zeros((n_chips, len(ordered), arena_bytes), dtype=np.uint8)

    for chip_idx in range(n_chips):
        cells = role_cells(plan, chip_idx, prod=True)
        plans = build_prod_core_plans(
            plan,
            store.geom,
            chip_idx,
            layer_start=layer_start,
            layer_count=layer_count,
            d2h_dram_base=d2h_dram_base,
            engram_dram_base=store.dram_engram_base,
            rope_dram_base=store.dram_rope_base,
            tok_in_dram_base=tok_in_dram_base,
            w_tables=w_tables,
        )
        tb = pack_tok_bcast(
            seq=1,
            mode=1,
            pos=pos,
            tok=tok,
            flags=tok_flags,
            embed_base=store.dram_embed_base,
            mx_slot_stride=store.mx_slot_stride,
            n_mx_slots=len(store.mx_slot_ts),
            is_io_chip=1 if chip_idx == io_chip else 0,
            logits_dram_base=store.dram_logits_base,
            kv_cand_blocks_addr=store.kv_layout.cand_blocks_addr(),
            max_seq=int(store.kv_layout.max_seq),
        )
        for role, rcells in cells.items():
            if role == "AUX":
                continue
            for x, y, _ in rcells:
                si = xy_to_idx[(x, y)]
                tail_blob = pack_chip_map(cells, x, y) + tb + (b"\0" * 64)
                img[chip_idx, si, OFF_CHIP_MAP : OFF_CHIP_MAP + len(tail_blob)] = np.frombuffer(tail_blob, np.uint8)
                p_blob = plans[(x, y)]
                img[chip_idx, si, UNIT_PLAN_OFF : UNIT_PLAN_OFF + len(p_blob)] = np.frombuffer(p_blob, np.uint8)
                if role == "S" and s_dir_blobs is not None:
                    slot_of_u8, dir_slots_u8, dir_pools_u8 = s_dir_blobs
                    img[chip_idx, si, 47872 : 47872 + slot_of_u8.size] = slot_of_u8
                    img[chip_idx, si, 78592 : 78592 + dir_slots_u8.size] = dir_slots_u8
                    img[chip_idx, si, 114016 : 114016 + dir_pools_u8.size] = dir_pools_u8

    return img, xy_to_idx


def upload_prod_arena_u8(ttnn, torch, mesh, arena_tensor, img_u8) -> None:
    """Fast-Dispatch H2D upload of [n_chips, 63, arena_bytes] uint8 image into HEIGHT_SHARDED `arena_tensor`."""
    import numpy as np

    n_chips, n_cores, arena_bytes = img_u8.shape
    rows = n_cores * (arena_bytes // 1024)
    arr_i32 = np.ascontiguousarray(img_u8).view(np.int32).reshape(n_chips, rows, 256)
    ht = ttnn.from_torch(
        torch.from_numpy(arr_i32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=arena_tensor.memory_config(),
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )
    ttnn.copy_host_to_device_tensor(ht, arena_tensor)


def stage_prod_arena_tensor(
    ttnn,
    torch,
    mesh,
    plan: dict,
    arena_tensor,
    store,
    *,
    layer_start: int = 0,
    layer_count: int = 41,
    d2h_dram_base: int = 0,
    tok_in_dram_base: int = 0,
    io_chip: int = 0,
    pos: int = 0,
    tok: int = 0,
    tok_flags: int = 0,
    s_dir_blobs: tuple | None = None,
) -> dict[tuple[int, int], int]:
    """Build and Fast-Dispatch upload the full 504-core L1 arena image across all 8 chips."""
    n_chips = len(mesh.get_device_ids())
    img, xy_to_idx = build_prod_arena_u8(
        plan,
        store,
        n_chips=n_chips,
        layer_start=layer_start,
        layer_count=layer_count,
        d2h_dram_base=d2h_dram_base,
        tok_in_dram_base=tok_in_dram_base,
        io_chip=io_chip,
        pos=pos,
        tok=tok,
        tok_flags=tok_flags,
        s_dir_blobs=s_dir_blobs,
    )
    upload_prod_arena_u8(ttnn, torch, mesh, arena_tensor, img)
    return xy_to_idx


def build_prod_mesh_program(
    ttnn,
    mesh,
    plan: dict,
    arena,
    store,
    *,
    flags: int,
    maxit: int,
    ready_addr: int = 0,
    d2h_addr: int = 0,
    deadman: int = 2_000_000_000,
    io_chip: int = 0,
    defines_extra=(),
):
    """Build the 8-chip production MeshProgramDescriptor with 1x8 ring fabric on Role C."""
    assert (int(flags) & FLAG_SMOKE) == 0, "FLAG_SMOKE forbidden in build_prod_mesh_program"
    n_chips = len(mesh.get_device_ids())
    fab_per_chip = setup_fabric_args_1x8(ttnn, mesh, plan) if (flags & FLAG_HAS_FABRIC) else [([], [])] * n_chips
    mpd = ttnn.MeshProgramDescriptor()
    meta_chips = []
    for chip_idx in range(n_chips):
        cells = role_cells(plan, chip_idx, prod=True)
        roles = [r for r in ROLES if r in cells]
        chip_flags = int(flags) | (FLAG_PRIMARY_IO if chip_idx == io_chip else 0)
        fab_args, fab_sems = fab_per_chip[chip_idx]
        pd, meta = build_chip_program(
            ttnn,
            plan,
            cells,
            arena,
            roles=roles,
            flavour="cards",
            flags=chip_flags,
            maxit=maxit,
            ready_addr=ready_addr,
            d2h_addr=d2h_addr if chip_idx == io_chip else 0,
            fabric_args=fab_args if fab_args else None,
            semaphores=fab_sems,
            defines_extra=defines_extra,
            opt_dm=os.environ.get("MK_DMK_OPT_DM", "O3") or None,
            dram=store.dram_residents_base,
            deadman=deadman,
            ldt_base=store.dram_ldt_base,
            kv_base=store.dram_kv_base,
            shared_base=store.shared_dram_base,
            head_base=store.dram_head_base,
            chip_index=chip_idx,
        )
        coord = ttnn.MeshCoordinate(0, chip_idx)
        mpd[ttnn.MeshCoordinateRange(coord, coord)] = pd
        meta_chips.append(meta)
    return mpd, meta_chips


def check_prod_completion(ttnn, mesh, plan: dict, arena_addr: int) -> tuple[int, int, list[dict]]:
    """Read CNT_PROG_* and CNT_DEADMAN across all 504 cores on 8 chips; return (total_cores, total_threads, bad)."""
    dev_ids = [int(d) for d in mesh.get_device_ids()]
    vcs: dict[tuple[int, int], tuple[int, int]] = {}
    total_cores = 0
    total_threads = 0
    bad: list[dict] = []

    for chip_idx, dev_id in enumerate(dev_ids):
        cells = role_cells(plan, chip_idx, prod=True)
        for role, rcells in cells.items():
            if role == "AUX":
                continue
            off_cnt = region_off(plan, role, "counters")[0]
            off_diag = region_off(plan, role, "diag")[0]
            progs = ["PROG_BR", "PROG_NC"] + (["PROG_TR0", "PROG_TR1", "PROG_TR2"] if role in TRISC_ROLES else [])
            for x, y, name in rcells:
                if (x, y) not in vcs:
                    c = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                    vcs[(x, y)] = (int(c.x), int(c.y))
                X, Y = vcs[(x, y)]
                total_cores += 1
                total_threads += len(progs)
                cnt = struct.unpack("<64I", bytes(ttnn.cluster.read_from_core(dev_id, X, Y, arena_addr + off_cnt, 256)))
                done = all(cnt[CNT[k]] == DONE_MAGIC for k in progs)
                deadman = cnt[CNT["DEADMAN"]]
                if not done or deadman != 0:
                    diag = struct.unpack("<16I", bytes(ttnn.cluster.read_from_core(dev_id, X, Y, arena_addr + off_diag, 64)))
                    ent = {
                        "chip": chip_idx,
                        "role": role,
                        "cell": name,
                        "done": int(done),
                        "progs": [hex(cnt[CNT[k]]) for k in progs],
                        "ops": [hex(cnt[CNT[k]]) for k in ("OPS_BR", "OPS_NC", "OPS_TR0", "OPS_TR1", "OPS_TR2")],
                        "deadman": deadman,
                        "diag": [hex(v) for v in diag[:6]],
                    }
                    if role in ("R", "C", "Q", "S", "M", "IO"):
                        # Full arrival-semaphore block counters[32..63] for hang forensics
                        ent["cnt32_63"] = [int(v) for v in cnt[32:64]]
                    if role == "C":
                        try:
                            ow = region_off(plan, "C", "cmd_wr")[0]
                            orr = region_off(plan, "C", "cmd_rd")[0]
                            wr = struct.unpack("<8I", bytes(ttnn.cluster.read_from_core(dev_id, X, Y, arena_addr + ow, 32)))
                            rd = struct.unpack("<8I", bytes(ttnn.cluster.read_from_core(dev_id, X, Y, arena_addr + orr, 32)))
                            ent["cmd_wr"] = [int(v) for v in wr]
                            ent["cmd_rd"] = [int(v) for v in rd]
                        except KeyError:
                            pass
                    bad.append(ent)
    return total_cores, total_threads, bad


def run_dmk_40l_cards(layers: int = 41, maxit_verify: int = 1, maxit_bench: int = 4, pos: int = 0, tok: int = 1) -> dict:
    """Execute the production 504-core C++ DMK (L0..L39 + Head) across all 8 Wormhole B0 chips."""
    import time
    import ttnn
    from decode.dmk_store import DMKStore

    plan = load_plan()
    wl1 = int(plan["l1"]["worker_l1_size"])
    t0 = time.perf_counter()
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, ttnn.FabricReliabilityMode.RELAXED_INIT)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 8), worker_l1_size=wl1, l1_small_size=0)
    try:
        full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        lp = plan["l1"]

        def _sharded(crs, rows, width):
            if isinstance(crs, list):
                crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in crs])
            n = crs.num_cores()
            mem = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(crs, [rows, width], ttnn.ShardOrientation.ROW_MAJOR),
            )
            return ttnn.allocate_tensor_on_device(ttnn.Shape([1, n * rows, width]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, mem)

        arena = _sharded(full, lp["arena_bytes"] // 1024, 256)
        S_xy, IO_xy = tuple(plan["landing"]["S"]), tuple(plan["landing"]["IO"])
        ready = _sharded([S_xy], lp["ready_buffer"]["pages"], 4)
        cfg = _sharded([IO_xy], 1, 16)
        pred = {a["name"]: a["addr"] for a in lp["lockstep"]}
        got = {"ARENA": int(arena.buffer_address()), "READY": int(ready.buffer_address()), "D2H_CFG": int(cfg.buffer_address())}
        lockstep_ok = int(all(got[k] == pred[k] for k in got))
        A = got["ARENA"]
        io_tensors = [arena, ready, cfg, arena]

        store = DMKStore(mesh, plan_path=PLAN_PATH, max_seq=4096, n_mx_slots=240, load_head=(layers > 40), load_embed=True)
        pager_info = bind_cpp_pager(ready_addr=got["READY"], d2h_addr=got["D2H_CFG"])

        stage_info = stage_prod_chip_l1(ttnn, mesh, plan, A, store, layer_start=0, layer_count=layers)
        mpd_1, _ = build_prod_mesh_program(
            ttnn, mesh, plan, arena, store, flags=FLAG_HAS_FABRIC, maxit=maxit_verify,
            ready_addr=got["READY"], d2h_addr=got["D2H_CFG"],
        )
        t_comp0 = time.perf_counter()
        ttnn.generic_op(io_tensors, mpd_1)
        ttnn.synchronize_device(mesh)
        compile_and_first_s = time.perf_counter() - t_comp0
        total_cores, total_threads, bad_1 = check_prod_completion(ttnn, mesh, plan, A)

        stage_prod_chip_l1(ttnn, mesh, plan, A, store, layer_start=0, layer_count=layers)
        mpd_b, _ = build_prod_mesh_program(
            ttnn, mesh, plan, arena, store, flags=FLAG_HAS_FABRIC, maxit=maxit_bench,
            ready_addr=got["READY"], d2h_addr=got["D2H_CFG"],
        )
        ttnn.generic_op(io_tensors, mpd_b)
        ttnn.synchronize_device(mesh)
        stage_prod_chip_l1(ttnn, mesh, plan, A, store, layer_start=0, layer_count=layers)
        t_b0 = time.perf_counter()
        ttnn.generic_op(io_tensors, mpd_b)
        ttnn.synchronize_device(mesh)
        bench_s = time.perf_counter() - t_b0
        _, _, bad_b = check_prod_completion(ttnn, mesh, plan, A)

        ms_per_40l_tok = (bench_s * 1000.0) / max(1, maxit_bench)
        us_per_layer = (ms_per_40l_tok * 1000.0) / max(1, layers)
        ok = int(lockstep_ok == 1 and not bad_1 and not bad_b)
        return {
            "ok": ok,
            "smoke_lists": 0,
            "cores_completed_ok": ok,
            "flavour": "cards",
            "chips": len(mesh.get_device_ids()),
            "cores_verified": total_cores,
            "risc_threads_verified": total_threads,
            "layers_per_token": layers,
            "lockstep_addrs_match": lockstep_ok,
            "lockstep_addrs": got,
            "dram_residents_base": store.dram_residents_base,
            "dram_ldt_base": store.dram_ldt_base,
            "dram_kv_base": store.dram_kv_base,
            "dram_shared_base": store.shared_dram_base,
            "dram_head_base": store.dram_head_base,
            "cpp_pager_binding": pager_info,
            "w_unit_plan_bytes": stage_info["w_unit_plan_bytes"],
            "w_unit_plan_cap_bytes": 6144,
            "bench_tokens": maxit_bench,
            "bench_layers_total": maxit_bench * layers,
            "compile_and_first_s": round(compile_and_first_s, 3),
            "bench_total_ms": round(bench_s * 1000.0, 3),
            "ms_per_40l_token": round(ms_per_40l_tok, 4),
            "us_per_layer": round(us_per_layer, 2),
            "bad_verify": bad_1[:4],
            "bad_bench": bad_b[:4],
            "wall_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        ttnn.close_mesh_device(mesh)
