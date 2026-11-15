"""Binary formats shared by the decode megakernel roles, the host engine and the packers (format version 1).

Sizes that other documents fix are asserted: REQUEST 128 B with <= 14 entries and READY 16 B (DESIGN 3.6, pag.md 8.3),
PUBLISH one 64 B page (DESIGN 4.8), CB reconfig entry = B1's [addr, size, num_pages, page_size] words
(UPSTREAM_B1 3.2, 32-entry variant for WH). The LDT row schema belongs to c04b (only its 256 B slot is reserved here).
"""
TYPES = {"u8": 1, "u16": 2, "u32": 4, "i32": 4, "f32": 4, "u64": 8}
FORMAT_VERSION = 1

ENGRAM_ROWS_PER_RECORD = 48          # 2 Engram layers x 24 hash rows (MODEL_SPEC 1.7)
ENGRAM_ROW_BYTES = 264               # 256 FP8 + 8 E8M0
ROPE_FLOATS_PER_RECORD = 2 * 2 * 32 * 2   # positions p, p+1 x tables (1e4, YaRN) x 32 freqs x (cos, sin)
TOKEN_RECORD_BYTES = 64 + ENGRAM_ROWS_PER_RECORD * ENGRAM_ROW_BYTES + 4 * ROPE_FLOATS_PER_RECORD

ENUMS = {
    "Mode": {"DECODE": 1, "TEACHER": 2, "TAIL": 3, "GATE": 4},
    "ReqKind": {"DEMAND": 1, "PREFETCH": 2, "PROMOTE": 3, "CANCEL": 4},
    "WoKind": {"ROUTED": 0, "SHARED": 1},
    "MxMat": {"W1": 0, "W3": 1, "W2": 2},
    "MxPlanFlags": {"FULL_PAGE": 1, "PARTIAL": 2, "W13": 4, "W2": 8, "LAST": 16},
    "LayerType": {"SWA": 0, "FULL_R2": 1, "FULL_R1": 2, "REINDEX": 3, "REUSE": 4, "HEAD": 5},
    "LdtFlags": {"HAS_ENGRAM": 1, "IS_KV_SRC": 2, "IS_COMPRESSED": 4, "IS_INDEX_SRC": 8, "HAS_PAIR_STATE": 16, "IS_HEAD": 32},
    "UnitFmt": {"BF16": 0, "FP32SPLIT": 1, "BFP8": 2, "MX": 3, "BF16SPLIT": 4, "BFP4": 5},
    "UnitQueue": {"RES": 0, "RES16": 1, "RES32": 2},
    "CCmdOp": {"AG_FUSED_ATOMIC": 1, "UNICAST_WRITE": 2, "ATOMIC_INC": 3, "RELAY_RECORD": 4, "KV_GATHER": 5},
    "SlotState": {"FREE": 0, "LOADING": 1, "VALID": 2},
}
MAGIC = {"Request": 0x4D4B5251, "Publish": 0x4D4B5055, "TokenRecord": 0x4D4B5452, "UnitPlan": 0x5550, "LayerDesc": 0x4C44}

FORMATS = {
    # decode.md 9.3 / c04b: 256 B Layer Descriptor Table (LDT) row, identical arena offset across all 63 MK roles
    "LayerDesc": (256, [("magic", "u16"), ("version", "u8"), ("layer", "u8"), ("type", "u8"), ("flags", "u8"),
                        ("kv_src", "u8"), ("topk_src", "u8"), ("cand_src", "u8"), ("compress_ratio", "u8"),
                        ("rope_tab", "u8"), ("res_fmt", "u8"), ("exp_fmt", "u8"), ("unit_plan_id", "u8"),
                        ("pair_state_slot", "u8"), ("engram_slot", "u8"),
                        ("res_off", "u32", 12), ("res_bytes", "u32", 12), ("res16_off", "u32", 12),
                        ("router_off", "u32"), ("small_off", "u32"), ("small_bytes", "u32"),
                        ("ring_addr", "u32"), ("ckv_addr", "u32"), ("ik_addr", "u32"), ("n_shard_cap", "u32"),
                        ("pair_state_addr", "u32"), ("cand_addr", "u32"),
                        ("dir_base", "u16"), ("n_units", "u16"), ("phase_mask", "u32"),
                        ("w_pads", "u16", 24), ("crc32", "u32")]),
    # pag.md 8.3: entry 8 B {kind, layer, expert, slot, gen}
    "RequestEntry": (8, [("kind", "u8"), ("layer", "u8"), ("expert", "u16"), ("slot", "u16"), ("gen", "u16")]),
    "Request": (128, [("magic_ver", "u32"), ("seq", "u32"), ("token", "u32"), ("layer", "u16"), ("n", "u8"),
                      ("flags", "u8"), ("entries", "RequestEntry", 14)]),
    # DESIGN 3.6: READY[s] = {gen, layer, expert, req_seq, xor}, written only by the CQ
    "Ready": (16, [("gen", "u32"), ("layer", "u16"), ("expert", "u16"), ("req_seq", "u32"), ("xor_tag", "u32")]),
    "WorkOrder": (16, [("seq", "u32"), ("layer", "u8"), ("pick", "u8"), ("kind", "u8"), ("fmt", "u8"),
                       ("slot", "u16"), ("expert", "u16"), ("weight", "f32")]),
    "WorkOrderBlock": (128, [("seq", "u32"), ("layer", "u16"), ("n", "u8"), ("flags", "u8"), ("token", "u32"),
                             ("dir_hash", "u32"), ("orders", "WorkOrder", 7)]),
    # one MX read of a worker: bank-local page run or a partial (tile range) read of one page
    "MxPlanEntry": (8, [("bank", "u8"), ("pos", "u8"), ("n_pages", "u8"), ("tile_lo", "u8"), ("tile_cnt", "u8"),
                        ("unit", "u8"), ("mat", "u8"), ("flags", "u8")]),
    "UnitPlanHeader": (16, [("magic", "u16"), ("version", "u8"), ("layer_type", "u8"), ("n_units", "u16"),
                            ("n_queues", "u8"), ("flags", "u8"), ("total_tiles", "u32"), ("crc32", "u32")]),
    # decode.md 9.1: unit = {matvec id, k0, nk, n0, nn, fmt, reducer slot}; owner = which core of the W pair
    "UnitEntry": (16, [("matvec", "u8"), ("fmt", "u8"), ("queue", "u8"), ("owner", "u8"), ("k0", "u16"),
                       ("nk", "u16"), ("n0", "u16"), ("nn", "u16"), ("reducer_slot", "u16"), ("flags", "u16")]),
    "CbCfgEntry": (16, [("addr", "u32"), ("size", "u32"), ("num_pages", "u32"), ("page_size", "u32")]),
    "CbCfgTable": (576, [("entries", "CbCfgEntry", 32), ("data_format", "u8", 32), ("local_mask", "u32"),
                         ("remote_mask", "u32"), ("sync_word", "u32"), ("table_epoch", "u32"), ("pad", "u8", 16)]),
    "CCmd": (32, [("op", "u8"), ("dirs", "u8"), ("range_e", "u8"), ("range_w", "u8"), ("dst_x", "u8"),
                  ("dst_y", "u8"), ("flags", "u16"), ("dst_addr", "u32"), ("src_addr", "u32"), ("len", "u32"),
                  ("sem_addr", "u32"), ("sem_inc", "u32"), ("seq", "u32")]),
    "Publish": (64, [("magic", "u32"), ("seq", "u32"), ("token", "u32"), ("pos", "u32"), ("top_logit", "f32"),
                     ("mode", "u32"), ("t_lo", "u32"), ("t_hi", "u32"), ("n_req", "u32"), ("stats", "u32", 7)]),
    "TokenRecordHeader": (64, [("magic", "u32"), ("seq", "u32"), ("mode", "u32"), ("pos", "u32"),
                               ("host_token", "u32"), ("temperature", "f32"), ("seed_lo", "u32"), ("seed_hi", "u32"),
                               ("n_engram_rows", "u16"), ("n_rope_pos", "u16"), ("flags", "u32"),
                               ("payload_bytes", "u32"), ("crc32", "u32"), ("pad", "u32", 4)]),
    "TokenRecord": (TOKEN_RECORD_BYTES, [("hdr", "TokenRecordHeader"),
                                         ("engram", "u8", ENGRAM_ROWS_PER_RECORD * ENGRAM_ROW_BYTES),
                                         ("rope", "f32", ROPE_FLOATS_PER_RECORD)]),
}


def field_size(t, count=1, fmts=None):
    fmts = fmts or FORMATS
    if t in TYPES:
        return TYPES[t] * count
    return fmts[t][0] * count


def field_align(t, fmts=None):
    fmts = fmts or FORMATS
    if t in TYPES:
        return TYPES[t]
    return max(field_align(f[1], fmts) for f in fmts[t][1])


def offsets(name, fmts=None):
    """[(field, type, count, offset, size)] for one format, packed in declaration order."""
    fmts = fmts or FORMATS
    off, out = 0, []
    for f in fmts[name][1]:
        fname, t = f[0], f[1]
        cnt = f[2] if len(f) > 2 else 1
        sz = field_size(t, cnt, fmts)
        out.append((fname, t, cnt, off, sz))
        off += sz
    return out, off


def check(fmts=None):
    """Every format: fields packed without overlap, each naturally aligned, total == declared size."""
    fmts = fmts or FORMATS
    errs = []
    for name, (decl, _) in fmts.items():
        fields, total = offsets(name, fmts)
        if total != decl:
            errs.append(f"{name}: fields total {total} B != declared {decl} B")
        last = 0
        for fname, t, cnt, off, sz in fields:
            if off < last:
                errs.append(f"{name}.{fname}: overlaps the previous field")
            if off % field_align(t, fmts):
                errs.append(f"{name}.{fname}: offset {off} not aligned to {field_align(t, fmts)}")
            last = off + sz
    fields, _ = offsets("Request", fmts)
    n_entries = [f for f in fields if f[0] == "entries"][0][2]
    if n_entries != 14 or fmts["Request"][0] != 128:
        errs.append("Request must be one 128 B page with 14 entries (DESIGN 3.6)")
    if fmts["Ready"][0] != 16:
        errs.append("Ready must be 16 B (DESIGN 3.6)")
    if fmts["CbCfgEntry"][0] != 16:
        errs.append("CbCfgEntry must be 4 words (B1 reconfig table layout)")
    if fmts.get("LayerDesc", (0,))[0] != 256:
        errs.append("LayerDesc must be 256 B (DESIGN 4.9, c04b)")
    return errs


def describe(fmts=None):
    fmts = fmts or FORMATS
    out = {}
    for name in fmts:
        fields, total = offsets(name, fmts)
        out[name] = {"size": total, "fields": [{"name": f, "type": t, "count": c, "off": o, "size": s}
                                                for f, t, c, o, s in fields]}
    return out


C_TYPES = {"u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t", "i32": "int32_t", "f32": "float", "u64": "uint64_t"}


def c_structs(fmts=None):
    fmts = fmts or FORMATS
    lines = []
    for name in fmts:
        fields, total = offsets(name, fmts)
        lines.append(f"struct {name} {{")
        for f, t, c, o, s in fields:
            ct = C_TYPES.get(t, t)
            lines.append(f"    {ct} {f}{f'[{c}]' if c > 1 else ''};  // @{o}")
        lines.append("} __attribute__((packed));")
        lines.append(f"static_assert(sizeof({name}) == {total}, \"{name} size\");")
        for f, t, c, o, s in fields:
            lines.append(f"static_assert(offsetof({name}, {f}) == {o}, \"{name}.{f}\");")
        lines.append("")
    return lines
