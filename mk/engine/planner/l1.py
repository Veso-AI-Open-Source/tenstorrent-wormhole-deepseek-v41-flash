"""Per-role L1 maps of the decode megakernel (DESIGN 4.9, I5, F05) on the chosen kernel-config ring.

Address-space model of one Tensix core (v0.81, LOCKSTEP allocator; device.cpp:570-590, l1_banking_allocator.cpp:
119-160, free_list_opt.cpp:99-170, program.cpp:2313-2420/2556-2624, persistent_l1_arena.hpp:22-44):

  [0, MEM_MAP_END)                          firmware, mailboxes, fabric tables, packet-header pool
  [MEM_MAP_END, unreserved_base)            kernel-config ring (binaries + RTAs + semaphores + CB configs)
  [unreserved_base, + static_cb)            program-local static CBs (B1-style dummies, page 1: <= 32 x 32 B)
  ... free ...                              margin
  [plan_base, MEM_L1_SIZE - l1_small)       lockstep allocator buffers, allocated top-down in this order at engine
                                            start (before the sub-device manager loads, PV 7.3):
                                              1. ARENA   HEIGHT_SHARDED over the full 8x8 grid, every chip
                                              2. READY   NSLOT_MAX x 16 B, sharded on the S cell, every chip
                                              3. D2H_CFG 64 B, the D2HSocket config (ttnn.D2HSocket ctor, IO cell)
Every lockstep buffer reserves its range on EVERY core (bank_manager.cpp:484-499), so every role's footprint below
counts all three. Role data (CB fifos via in-kernel CB reconfig tables, landing buffers, rings, scratch) lives at
planner offsets inside ARENA; only the COMMON block (multicast targets) has the same offset on every role. Fabric
landing buffers are ARENA sub-regions of their landing role, so their address is identical on all 8 chips without
one allocator buffer each (which would stack on every core, the d00 "150-250 KB" estimate).
"""
from . import hw

KIB = 1024

# ------------------------------------------------------------------------------------------- model constants
MODEL = {
    "dim": 5120, "tp": 8, "n_layers": 40, "n_heads": 64, "head_dim": 512, "q_lora": 1280, "kv_dim": 512,
    "o_groups": 8, "o_lora": 1024, "idx_heads": 32, "idx_dim": 128, "inter": 2304, "experts": 384, "topk": 6,
    "vocab": 129280, "window": 128, "engram_rows": 24, "engram_row_dim": 256, "engram_row_bytes": 264,
    "hc_mult": 4, "mixes": 24, "w_cores": 24, "a_cores": 20, "r_cores": 5, "mx_workers": 54,
    "kv_sources": 4, "pair_state_layers": 3, "ctx_max": 1048576, "index_topk": 512,
}


def tiles(n, tile_w=32):
    return (n + tile_w - 1) // tile_w


class Plan:
    """Parameters that change the maps (the c04 decision variables and the sensitivity knobs)."""
    def __init__(self, ring_kib=160, res_ring_kib=640, act_tile_h=1, nslot_max=4425, l1_small=0,
                 d2h_fifo=256 * KIB, d2h_page=128, rec_slots=2, extra_lockstep=0, allocator_mode="LOCKSTEP"):
        self.ring_kib, self.res_ring_kib, self.act_tile_h = ring_kib, res_ring_kib, act_tile_h
        self.nslot_max, self.l1_small, self.d2h_fifo, self.d2h_page = nslot_max, l1_small, d2h_fifo, d2h_page
        self.rec_slots, self.extra_lockstep, self.allocator_mode = rec_slots, extra_lockstep, allocator_mode

    def as_dict(self):
        return dict(self.__dict__)


def R(name, size, kind="buf", cb=None, fmt=None, page=None, life="decode", src="", writer="", groups=()):
    """One L1 region. kind: cb (a CB fifo bound through the in-kernel reconfig table), land (NoC/fabric landing),
    ring (host- or core-written ring), ctrl (control words/tables), buf (scratch)."""
    return {"name": name, "size": int(size), "kind": kind, "cb": cb, "fmt": fmt, "page": page, "life": life,
            "src": src, "writer": writer, "groups": list(groups)}


def cb_alias(name, cb, target, fmt, tile_h=1, groups=(), src=""):
    """A CB bound (through the reconfig table) onto an existing region, e.g. a COMMON multicast landing: no bytes."""
    r = R(name, 0, kind="alias", cb=cb, fmt=fmt, page=hw.tiny_tile_bytes(fmt, tile_h), groups=groups,
          src=src or f"CB over {target}")
    r["alias_of"] = target
    return r


def tile_cb(name, cb, fmt, n_pages, page=None, **kw):
    page = page or hw.TILE_BYTES[fmt]
    return R(name, page * n_pages, kind="cb", cb=cb, fmt=fmt, page=page, **kw)


def tiny_cb(name, cb, fmt, n_pages, tile_h, **kw):
    page = hw.tiny_tile_bytes(fmt, tile_h)
    return R(name, page * n_pages, kind="cb", cb=cb, fmt=fmt, page=page, **kw)


# --------------------------------------------------------------------------------------------- COMMON block
def common_block(p):
    """Multicast targets: identical arena offsets on all 63 MK cores (AUX holds the range but never uses it)."""
    m, th = MODEL, p.act_tile_h
    act_tiles = max(tiles(m["engram_rows"] * m["engram_row_dim"]), tiles(m["dim"]), tiles(m["o_groups"] * 512))
    act_design = 16 * KIB // hw.tiny_tile_bytes("Float16_b", 1)        # DESIGN 4.9 act_in 16 KB at [1x32] tiles
    q_tiles = tiles(m["n_heads"] // m["tp"] * m["head_dim"])           # 8 heads x 512 per chip
    qidx_tiles = 2 * tiles(m["idx_heads"] * m["idx_dim"])              # hi + lo rows (split HiFi2, DESIGN 4.5)
    h_tiles = (m["topk"] + 1) * tiles(m["inter"] // m["tp"])           # 6 routed + shared, 9 n-tiles each
    return [
        tiny_cb("act_in", 0, "Float16_b", max(act_tiles, act_design), th, life="decode",
                src=f"x/x_ffn/x_final {tiles(m['dim'])} tiles, o_g 128, Engram row 6144 = {act_tiles} [1x32] tiles; "
                    f"DESIGN 4.9 16 KB (larger kept)", writer="R0-R4, A0-A7 (o_g), IO (Engram)"),
        tiny_cb("q_bcast", 1, "Float16_b", q_tiles, th, src="q [8 heads x 512] bf16 per chip (P9, W -> A)",
                writer="W*"),
        R("qidx_bcast", qidx_tiles * hw.tiny_tile_bytes("Float16_b", th) + 128, kind="land",
          src="Q_idx [32 x 128] bf16 hi+lo rows + w [32] fp32 (index layers, Q -> W)", writer="Q"),
        R("h_bcast", h_tiles * hw.tiny_tile_bytes("Float16_b", th), kind="land",
          src="h [288] bf16 per expert (6 routed + shared) as 9 [1x32] tiles, w13 worker -> all", writer="MX workers"),
        R("wo_bcast", 128, kind="land", src="work-order block: 16 B header + 7 x 16 B (formats.WorkOrder)", writer="S"),
        R("ready_bcast", 64, kind="land", src="per-pick ready epochs (u32 x 8)", writer="S"),
        R("common_ctl", 128, kind="ctrl", src="phase-completion epochs, 32 x u32 free-running (DESIGN 4.7)",
          writer="one writer per word"),
    ]


def private_common(p, n_groups, unit_plan_bytes):
    return [
        R("ldt_rows", 2 * 256, kind="ctrl", src="LDT rows of layer L and L+1 (256 B, schema c04b)"),
        R("unit_plan", 2 * unit_plan_bytes, kind="ctrl", src="unit-plan double buffer (formats.UnitPlan, per layer)"),
        R("cbcfg", n_groups * 576, kind="ctrl", src=f"{n_groups} CB reconfig tables x 576 B (formats.CbCfgTable)"),
        R("counters", 256, kind="ctrl", src="64 free-running u32 counters (wrap-safe compares, never reset)"),
        R("diag", 64, kind="ctrl", src="deadman diagnostic word + cycle stamps"),
    ]


MX_REGIONS_DOC = "K2 MX decode: 2 staged pages (Bfp4_b, exponents pre-set 0x80), 2 units x 40 tiles Bfp8_b (72 tiles for w2)"


def mx_block(base_cb):
    """MX consumer buffers (W, A, spare, Q): DESIGN 3.1 K2 unit decode."""
    return [
        tile_cb("mx_stage", base_cb, "Bfp4_b", 2 * hw.MX_TILES_PER_PAGE, src="2 pages x 8 Bfp4_b tiles (576 B)",
                groups=("experts",)),
        R("mx_scale", 2 * 40 * hw.MX_TILE_SCALE_BYTES,
          src="E8M0 row scales of the 2 x 40-tile units (2,560 B; k04 mx_k2_scale_cb_pages)",
          groups=("experts",)),
        tile_cb("mx_dec", base_cb + 1, "Bfp8_b", 2 * 40,
                src="2 units x 40 decoded Bfp8_b tiles for w13 (87,040 B); cbcfg sizes w2 to 8 x 9 = 72 tiles (78,336 B) "
                    "so 9-tile units never wrap mid-unit (k04 mx_k2_unit_alignment)",
                groups=("experts",)),
        tiny_cb("mx_acc", base_cb + 2, "Float32", 4, 1, src="w13 g/u fp32 accumulators + SwiGLU scratch",
                groups=("experts",)),
        tiny_cb("mx_part", base_cb + 3, "Float32", (MODEL["topk"] + 1) * 4, 1,
                src="fp32 partial slot per expert (6 + shared) x <= 4 owned w2 n-tiles (summed in expert order, R6)",
                groups=("experts",)),
        R("mx_plan", 16 * 8, kind="ctrl", src="static MX read plan, 16 x formats.MxPlanEntry"),
    ]


# ------------------------------------------------------------------------------------------------ the roles
def role_regions(kind, p):
    m, th = MODEL, p.act_tile_h
    if kind == "W":
        groups = ["attn_in", "q_proj", "attn_out", "ffn_in", "experts", "index", "head"]
        n_ik = m["ctx_max"] // m["tp"] // m["w_cores"]                       # own-bank index keys per W core at 1M
        regs = [
            tiny_cb("act2", 2, "Float16_b", max(tiles(m["q_lora"]) + tiles(m["inter"] // m["tp"]) +
                                                tiles(m["hc_mult"] * m["dim"] // m["tp"]), 256), th,
                    src="qr [1280], shared-expert h [288], X[:,D_c] slice [2560] (mHC fn K-shard); DESIGN 16 KB",
                    groups=("attn_in", "q_proj", "experts")),
            tile_cb("res_ring", 3, "Float16_b", p.res_ring_kib * KIB // 2048,
                    src="bf16 resident stream ring (DESIGN 4.9: 640 KB, 24 x = 15.4 MB/chip prefetch; shrink 576)",
                    groups=groups),
            tile_cb("res16", 4, "Float16_b", 32, src="router / compressor / weights_proj stream (DESIGN 64 KB)",
                    groups=("attn_in", "ffn_in")),
            tile_cb("res32", 5, "Float32", 12, src="mHC fn fp32-split stream (DESIGN 48 KB)", groups=("attn_in", "ffn_in")),
            *mx_block(6),
            tile_cb("router", 10, "Float16_b", 40, src="router(L) + router(L+1) weights: 2 x [48 x 5120]/24 bf16 = 40 KiB "
                    "derived; 80 KiB kept (fp32 copy)", groups=("ffn_in",)),
            tiny_cb("part_out", 11, "Float32", 92, 1, src="K/N-split fp32 partials (P3-P5 380 outs, wo_b 7 n-tiles), "
                    "DESIGN partial staging 15 KB incl. mx_part", groups=("attn_in", "attn_out", "ffn_in")),
            tile_cb("ik_stage", 12, "Float16_b", 8, src="2 x 8 KB index-key groups [32 x 128] (own bank)",
                    groups=("index",)),
            R("idx_keys", 2 * n_ik, src=f"16-bit order-preserving score keys, {n_ik} own-bank entries at 1M ctx",
              groups=("index",)),
            R("idx_hist", 256 * 4, src="high-byte histogram (radix pass 1)", groups=("index",)),
            tiny_cb("logits", 13, "Float32", tiles(m["vocab"] // m["tp"] // m["w_cores"] + 1), 1,
                    src="head logits of this W core (~673 fp32), argmax local", groups=("head",)),
            R("argmax", 64, src="(value, index) of the local argmax / Gumbel max", groups=("head",)),
            tiny_cb("ctrl_cb", 14, "UInt32", 8, 1, src="control CB: data-dependent loop bounds for read_tile_value "
                    "(DESIGN 4.7, WT A21)", groups=groups),
            cb_alias("cb_qidx", 15, "qidx_bcast", "Float16_b", th, groups=("index",), src="Q_idx hi/lo rows as in0"),
            cb_alias("cb_h", 16, "h_bcast", "Float16_b", th, groups=("experts",), src="h of the 7 experts as w2 in0"),
        ]
        return groups, regs, 3 * KIB
    if kind == "A":
        groups = ["reduce", "attention", "combine", "experts"]
        regs = [
            tile_cb("kv_tiles", 2, "Float16_b", 2 * 16, src="32 keys x 512 bf16 = 16 tiles, double-buffered "
                    "(window ring rows or gathered compressed rows)", groups=("attention",)),
            R("q_stack", 16 * 512, src="q relayout into [8 x 32]-stacked bf16 tiles (16 x 512 B)", groups=("attention",)),
            tile_cb("scores", 3, "Float32", 1, src="QK^T [8 heads x 32 keys] fp32", groups=("attention",)),
            tile_cb("p_bf16", 4, "Float16_b", 1, src="P rounded to bf16 vs the global row max (D20)",
                    groups=("attention",)),
            R("pv_out", 16 * 1024, src="PV [8 x 512] fp32 as [8x32] tiles", groups=("attention",)),
            R("row_stats", 1024, src="m, l per head + sink", groups=("attention",)),
            R("gmax_land", 1024, kind="land", src="global-max exchange: 20 A cores x 8 heads fp32", groups=("attention",),
              writer="A*"),
            R("comb_land", 20 * (2048 + 64), kind="land", src="combiner landing: 20 partials o[512] fp32 + (m, l)",
              groups=("combine",), writer="A*"),
            R("red_land", m["w_cores"] * 12 * 128, kind="land", src="gang-reduce landing: 24 W partials x <= 12 "
              "[1x32] fp32 n-tiles", groups=("reduce",), writer="W*"),
            tiny_cb("red_out", 5, "Float32", 12, 1, src="fixed-order sum of the 24 partials", groups=("reduce",)),
            R("rope_rows", 1024, src="cos/sin rows of the query position (inverse RoPE on o)", groups=("combine",)),
            *mx_block(6),
            tiny_cb("ctrl_cb", 14, "UInt32", 8, 1, src="control CB (read_tile_value bounds)", groups=groups),
            cb_alias("cb_h", 16, "h_bcast", "Float16_b", th, groups=("experts",), src="h of the 7 experts as w2 in0"),
            tile_cb("bcast_scal", 17, "Float16_b", 1, src="reduce scaler tile (softmax row max, k01 EXTRA_CBS)",
                    groups=("attention",)),
            tile_cb("row_stat", 18, "Float32", 1, src="row-stat tile (s - m bcast, k01 EXTRA_CBS)",
                    groups=("attention",)),
            tile_cb("pv_rope_out", 19, "Float32", 4, src="P.V partial out / RoPE cos-sin rows (k01 EXTRA_CBS)",
                    groups=("attention", "combine")),
            tile_cb("land_view", 20, "Float32", 4, src="combine / gang-reduce landing view (k01 EXTRA_CBS)",
                    groups=("reduce", "combine")),
        ]
        return groups, regs, 1 * KIB
    if kind == "R":
        groups = ["residual"]
        sl = m["dim"] // m["r_cores"]                                            # 1024 dims per R hub
        regs = [
            tiny_cb("x_res", 2, "Float16_b", m["hc_mult"] * tiles(sl), th, life="decode",
                    src="X residual slice: 4 copies x 1024 dims bf16", groups=groups),
            tiny_cb("x_f32", 3, "Float32", m["hc_mult"] * tiles(sl), 1, src="fp32 working copy (hc_pre/hc_post, SFPU)",
                    groups=groups),
            tiny_cb("x_post", 4, "Float16_b", m["hc_mult"] * tiles(sl), th, src="X' after hc_post (bf16)", groups=groups),
            R("ar1_land", m["tp"] * sl * 4, kind="land", src="AR1 (wo_b) landing: 8 chips x 1024 fp32", writer="C (fabric)"),
            R("ar2_land", m["tp"] * sl * 4, kind="land", src="AR2 (MoE) landing: 8 chips x 1024 fp32", writer="C (fabric)"),
            R("e0_land", m["tp"] * (m["dim"] // m["tp"]) * 2, kind="land", src="E0 embed AG: 8 x 640 bf16",
              writer="C (fabric)"),
            R("engram_land", m["tp"] * (32 + (m["dim"] // m["tp"]) * 2), kind="land",
              src="Engram AG: 8 x (32 B fp32 + 640 bf16)", writer="C (fabric)"),
            R("r_stats", 128, kind="land", src="RMSNorm partial sums of the 5 hubs (R cluster multicast)", writer="R*"),
            R("r_coef", 512, kind="land", src="mHC coefficients pre/post/comb, both sites (M -> R)", writer="M"),
            R("norm_w", 3 * sl * 2, src="attn/ffn/final norm weight slices (bf16)"),
            R("embed_row", 2048, src="own embed slice (640 bf16) read from DRAM"),
            tiny_cb("sfpu_tmp", 5, "Float32", 32, 1, src="SFPU fp32 scratch", groups=groups),
            tiny_cb("ctrl_cb", 14, "UInt32", 8, 1, src="control CB", groups=groups),
            tile_cb("bcast_scal", 17, "Float16_b", 1, src="RMSNorm reduce scaler (k01 EXTRA_CBS)", groups=groups),
            tiny_cb("rmsnorm_part", 18, "Float32", 4, 1, src="RMSNorm lane partials + rsqrt (k01 EXTRA_CBS)",
                    groups=groups),
            tiny_cb("norm_w_cb", 19, "Float32", 40, 1, src="norm weight CB view of norm_w (k01 EXTRA_CBS)",
                    groups=groups),
            tiny_cb("ar_land_cb", 20, "Float32", 64, 1, src="AR landing CB view of ar1/ar2_land (k01 EXTRA_CBS)",
                    groups=groups),
        ]
        return groups, regs, 512
    if kind == "Q":
        groups = ["qkv", "compressor", "experts"]
        regs = [
            R("ag1_land", m["tp"] * (1024 + 128), kind="land",
              src="AG1: 8 x (q/kv latents <= 1 KB + mix partials 96 B)", writer="C (fabric)"),
            R("agqi_land", m["tp"] * (4 * m["idx_dim"] * 2 + 16), kind="land", src="AG_qi: 8 x (4 idx heads x 128 bf16 + w)",
              writer="C (fabric)"),
            R("norm_w", (m["q_lora"] + m["kv_dim"] + m["kv_dim"] + m["idx_dim"]) * 2,
              src="q_norm, kv_norm, comp_norm, k_norm weights (bf16)"),
            tiny_cb("qkv_f32", 2, "Float32", tiles(m["q_lora"]) + tiles(m["kv_dim"]) + 2 * tiles(m["kv_dim"]), 1,
                    src="qr [1280], kv [512], kc/sc [512] fp32", groups=("qkv", "compressor")),
            R("rope_rows", 1024, src="cos/sin rows of position p (theta 1e4 and YaRN tables)"),
            R("pair_state", m["pair_state_layers"] * 2 * 2 * m["kv_dim"] * 4, life="decode",
              src="compressor pair state [2,512] fp32 x (kv, gate) for L2/8/14 (reloaded from DRAM after prefill)"),
            R("ik_open", m["kv_sources"] * 8 * KIB, src="open 32-entry index-key group per source (whole 8 KB rewrite, WT B23)"),
            R("ckv_stage", 2 * KIB, src="ckv row append staging (1 KB rows)"),
            R("ring_row", 1 * KIB, src="window ring row [512] bf16 -> DRAM ring + 4 window A cores"),
            R("qidx_stage", 16 * KIB + 128, src="Q_idx tilize + hi/lo split before the multicast"),
            *mx_block(6),
            tiny_cb("ctrl_cb", 14, "UInt32", 8, 1, src="control CB", groups=groups),
            cb_alias("cb_h", 16, "h_bcast", "Float16_b", th, groups=("experts",), src="h of the 7 experts as w2 in0"),
            tile_cb("bcast_scal", 17, "Float16_b", 1, src="norm reduce scaler (k01 EXTRA_CBS)",
                    groups=("qkv", "compressor")),
            tiny_cb("norm_part", 18, "Float32", 4, 1, src="norm partials + rsqrt (k01 EXTRA_CBS)",
                    groups=("qkv", "compressor")),
            tiny_cb("norm_rope_cb", 19, "Float32", 40, 1, src="norm weights / RoPE cos-sin (k01 EXTRA_CBS)",
                    groups=("qkv", "compressor")),
            tiny_cb("rope_pair_out", 20, "Float32", 16, 1,
                    src="RoPE / pair-softmax out (ring row, ckv, k01 EXTRA_CBS)", groups=("qkv", "compressor")),
            tiny_cb("norm_q_out", 21, "Float16_b", 64, th, src="normed q / Q_idx out (k01 EXTRA_CBS)",
                    groups=("qkv",)),
        ]
        return groups, regs, 1 * KIB
    if kind == "S":
        groups = ["router"]
        nsl = p.nslot_max
        regs = [
            R("dir_slot_of", m["n_layers"] * m["experts"] * 2, life="persistent",
              src="slot_of[40][384] u16 (DESIGN 3.3)"),
            R("dir_slots", nsl * 8, life="persistent", src=f"{nsl} slot records x 8 B {{layer, state|pin, gen, lru prev/next}}"),
            R("dir_pools", m["n_layers"] * 8, life="persistent", src="per-layer pool heads/tails/quota"),
            R("agrouter_land", m["tp"] * 384, kind="land", src="AG_router: 8 x (48 logits fp32 + 48 prediction fp32)",
              writer="C (fabric)"),
            R("top512_land", m["tp"] * m["index_topk"] * 6, kind="land", src="local top-512 lists: 8 x 512 x (u16 key + u32 idx)",
              writer="C (fabric)"),
            R("small_land", 256, kind="land", src="argmax AG (8 x 8 B) + directory hash AG (8 x 4 B)", writer="C (fabric)"),
            R("hist_land", m["w_cores"] * 1024, kind="land", src="24 W-core score histograms (256 x u32)", writer="W*"),
            R("cand_land", 8 * KIB, kind="land", src="threshold-bin candidates from W cores (key, idx)", writer="W*"),
            R("router_scores", 4 * m["experts"] * 4, src="s, s + bias, gate bias, prediction (fp32 x 384)"),
            R("merge_out", m["index_topk"] * 4 + 8 * KIB, src="merged global top-512 (u32) + merge scratch"),
            R("req_stage", 2 * 128, src="REQUEST record staging before the S -> IO ring write"),
            R("io_rd_mirror", 64, kind="land", src="IO ring consumed counter mirror (IO -> S)", writer="IO"),
            R("pf_state", 1 * KIB, src="prefetch / cancel / promote bookkeeping"),
            tiny_cb("sfpu_io", 2, "Float32", tiles(m["experts"] // m["tp"]) * 4, 1,
                    src="sqrt(softplus) fp32 on the SFPU (48 local + 384 gathered)", groups=groups),
            tiny_cb("ctrl_cb", 14, "UInt32", 8, 1, src="control CB", groups=groups),
            tiny_cb("router_out", 21, "Float32", 16, 1, src="router score out (s, s + bias, k01 EXTRA_CBS)",
                    groups=groups),
        ]
        return groups, regs, 512
    if kind == "M":
        groups = ["sinkhorn"]
        regs = [
            R("mix_land", 2 * m["tp"] * m["mixes"] * 4, kind="land", src="mix partials, both sites: 2 x 8 x 24 fp32",
              writer="C (fabric)"),
            R("hc_params", 2 * (24 + 3) * 4 + 64, src="hc base/scale both sites (fp32)"),
            tile_cb("sk_f32", 2, "Float32", 4, src="Sinkhorn fp32 planes (SFPU, 20 iterations)", groups=groups),
            R("coef_out", 512, src="pre/post/comb coefficients -> R hubs"),
            tiny_cb("ctrl_cb", 14, "UInt32", 8, 1, src="control CB", groups=groups),
            tile_cb("bcast_scal", 17, "Float16_b", 1, src="Sinkhorn reduce scaler (k01 EXTRA_CBS)", groups=groups),
            tile_cb("sum_tile", 18, "Float32", 1, src="row/col sum tile (k01 EXTRA_CBS)", groups=groups),
            tiny_cb("mix_out", 19, "Float32", 8, 1, src="mix out (k01 EXTRA_CBS)", groups=groups),
            tiny_cb("mix_land_cb", 20, "Float32", 32, 1, src="mix-partial landing view (k01 EXTRA_CBS)", groups=groups),
            tile_cb("sk_work", 21, "Float32", 2, src="Sinkhorn working tile (k01 EXTRA_CBS)", groups=groups),
        ]
        return groups, regs, 512
    if kind == "C":
        groups = []
        regs = [
            R("cmd_ring", 64 * 32, kind="ring", src="command ring: 64 x formats.CCmd (32 B)", writer="any core"),
            R("cmd_wr", 16 * 4, kind="land", src="per-producer-class write counters (single writer each)", writer="producers"),
            R("cmd_rd", 64, src="consumed counter (mirrored to producers)"),
            R("ar_stage", 2 * m["dim"] * 4, src="AR1/AR2 fp32 partial staging [5120] x 2"),
            R("ag_stage", 8 * KIB, src="small AG payload staging (AG1, AG_router, AG_qi, top-512, Engram, argmax)"),
            R("kv_stage", 2 * 16 * KIB, src="KV gather: selected ckv rows read from DRAM, then multicast to DRAM landing"),
            R("rec_relay", 14 * KIB, src="token record relay staging (L chip -> R partner IO core)"),
            R("pkt_hdr", 1 * KIB, src="extra packet headers beyond the firmware pool"),
        ]
        return groups, regs, 512
    if kind == "IO":
        groups = []
        from .formats import TOKEN_RECORD_BYTES
        regs = [
            R("rec_ring", p.rec_slots * TOKEN_RECORD_BYTES, kind="ring", life="decode",
              src=f"{p.rec_slots}-slot token-record ring (host WC TLB / C relay), seq+CRC (T010 sample-before-ack)",
              writer="host (L chips) / C relay (R chips)"),
            R("rec_work", TOKEN_RECORD_BYTES, src="working copy of the current record (copied out before the ack)"),
            R("doorbells", 64, kind="land", src="record seq doorbell, STOP, heartbeat (UC TLB, L chips)",
              writer="host"),
            R("req_ring", 16 * 128, kind="ring", src="S -> IO REQUEST ring: 16 x 128 B (formats.Request)", writer="S"),
            R("req_ctl", 64, kind="land", src="ring write counter (S) + flags", writer="S"),
            R("d2h_stage", 2 * 128 + 2 * 8 * KIB, src="PUBLISH/REQUEST page staging + GATE-mode logits 2 x 8 KiB"),
            R("engram_lut", 256 * 4, src="E4M3 -> fp32 LUT for Engram row dequant"),
            R("engram_out", m["engram_rows"] * m["engram_row_dim"] * 2, src="dequantized Engram row [6144] bf16 -> act_in"),
        ]
        return groups, regs, 512
    if kind == "SPARE":
        groups = ["experts"]
        regs = [*mx_block(6), tiny_cb("ctrl_cb", 14, "UInt32", 8, 1, src="control CB", groups=groups),
                cb_alias("cb_h", 16, "h_bcast", "Float16_b", th, groups=("experts",), src="h as w2 in0")]
        return groups, regs, 512
    if kind == "AUX":
        return [], [], 0
    raise KeyError(kind)


ROLE_KINDS = ["W", "A", "R", "Q", "S", "M", "C", "IO", "SPARE", "AUX"]
MK_KINDS = [k for k in ROLE_KINDS if k != "AUX"]


def layout(kind, p, align=32):
    """Assign arena offsets: COMMON (identical everywhere), then private control, then role regions."""
    groups, regs, up_bytes = role_regions(kind, p)
    if kind == "AUX":
        return {"kind": kind, "groups": [], "regions": [], "extent": 0}
    seq = common_block(p) + private_common(p, max(1, len(groups)), up_bytes) + regs
    off, out = 0, []
    for r in seq:
        if r["kind"] == "alias":
            continue
        off = hw.align_up(off, align)
        r = dict(r, off=off)
        out.append(r)
        off += r["size"]
    by = {r["name"]: r for r in out}
    for r in seq:
        if r["kind"] == "alias":
            t = by.get(r["alias_of"])
            out.append(dict(r, off=t["off"] if t else -1, size=(t["size"] // r["page"]) * r["page"] if t else 0))
    return {"kind": kind, "groups": groups, "regions": out,
            "extent": hw.align_up(max([0] + [r["off"] + r["size"] for r in out if r["kind"] != "alias"]), align)}


def lockstep_buffers(p, arena_bytes, mem_l1_size, alloc_align=32):
    """The allocator objects, top-down in allocation order, with predicted addresses (l1_small at the very top).
    owner = the only role that uses the range; per_core = 1 when HYBRID per-core allocation reserves it on the owner
    cell only (TT_METAL_ALLOCATOR_MODE_HYBRID=1 + MemoryConfig per_core_allocation; conftest.py:883-887)."""
    top = mem_l1_size - p.l1_small
    bufs = []
    hybrid = p.allocator_mode == "HYBRID"
    for name, size, owner, cells, why in (
            ("ARENA", arena_bytes, None, "all 64 cells", "planner arena: every role's data at planner offsets"),
            ("READY", p.nslot_max * 16, "S", "S cell", "READY[s] 16 B entries written only by the CQ (I3/I4)"),
            ("D2H_CFG", 64, "IO", "IO cell", "D2HSocket config (sender_socket_md 32 + ack 16 + enc 16; "
                                             "d2h_socket.cpp:188-220; the ctor allocates it lockstep)"),
            ("EXTRA", p.extra_lockstep, None, "all", "sensitivity / negative-control knob")):
        if size <= 0:
            continue
        size = hw.align_up(size, alloc_align)   # the L1 free list rounds to the DRAM alignment (bank_manager.cpp:176-177)
        per_core = int(hybrid and name == "READY")
        if not per_core:
            top -= size
        bufs.append({"name": name, "size": size, "addr": top if not per_core else None, "cells": cells, "why": why,
                     "owner": owner, "per_core": per_core})
    return bufs


def reserved_on(locks, kind):
    """Bytes of allocator buffers reserved on a core of role `kind` (lockstep everywhere, per-core on the owner)."""
    return sum(a["size"] for a in locks if not a["per_core"] or a["owner"] == kind)


def static_cb_bytes(p):
    """B1-style dummy program CBs (page_size 1 -> 32 B-aligned slots, program.cpp:2395-2412), at most 32 ids."""
    return 32 * 32


def build(p, consts):
    """All role maps + lockstep buffers + footprints and margins for one Plan."""
    maps = {k: layout(k, p) for k in ROLE_KINDS}
    arena = hw.align_up(max(mp["extent"] for mp in maps.values()), KIB)
    worker_l1 = consts["MEM_L1_SIZE"] - (consts["MEM_MAP_END"] + p.ring_kib * KIB)
    unreserved = consts["MEM_L1_SIZE"] - worker_l1
    assert unreserved % consts["MAX_ALIGNMENT"] == 0, "worker_l1_size must give an aligned unreserved base"
    locks = lockstep_buffers(p, arena, consts["MEM_L1_SIZE"], consts["DRAM_ALIGNMENT"])
    lock_bytes = sum(b["size"] for b in locks if not b["per_core"])
    plan_base = min(b["addr"] for b in locks if b["addr"] is not None)
    scb = static_cb_bytes(p)
    foot = {}
    for k, mp in maps.items():
        res = reserved_on(locks, k)
        used = scb + res - arena + mp["extent"] + p.l1_small    # data actually used by this role
        alloc = scb + res + p.l1_small                           # what the allocator reserves on this core
        foot[k] = {"role_extent": mp["extent"], "used_bytes": used, "alloc_bytes": alloc,
                   "margin_bytes": worker_l1 - used, "alloc_margin_bytes": worker_l1 - alloc}
    return {"maps": maps, "arena_bytes": arena, "lockstep": locks, "lockstep_bytes": lock_bytes,
            "plan_base": plan_base, "worker_l1_size": worker_l1, "unreserved_base": unreserved,
            "kernel_config_ring_bytes": unreserved - consts["MEM_MAP_END"], "static_cb_bytes": scb, "footprint": foot}


def ring_max_kib(p, consts, margin=32 * KIB):
    """Largest kernel-config ring (KiB, 1 KiB steps) that keeps every role's margin >= `margin`."""
    b = build(p, consts)
    worst = max(f["used_bytes"] for f in b["footprint"].values())
    free = consts["MEM_L1_SIZE"] - consts["MEM_MAP_END"] - worst - margin
    return free // KIB


def res_ring_max_kib(p, consts, margin=32 * KIB):
    """Largest resident ring (KiB, 64 KiB steps) at the chosen kernel-config ring with margin >= `margin`."""
    best = None
    for rr in range(64, 2048, 64):
        q = Plan(**dict(p.as_dict(), res_ring_kib=rr))
        b = build(q, consts)
        if min(f["margin_bytes"] for f in b["footprint"].values()) >= margin:
            best = rr
        else:
            break
    return best
