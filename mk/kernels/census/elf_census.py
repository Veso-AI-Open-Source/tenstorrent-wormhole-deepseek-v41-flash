"""k01 census: static analysis of JIT-built RISC-V ELFs (tt-metal v0.81, Wormhole b0). Host or container, no device.

Per ELF: .text / .data / .bss sizes, the local-memory data placement (kernel data starts where the firmware's ends:
__fw_export_ldm_end, main.ld), the static worst-case STACK depth (call graph from the entry over FUNC symbols, frame =
the function's sp decrements, `jal` = call, `j` into another function = tail call counted as a call, any indirect call
`jalr <reg>` with link = UNKNOWN -> reported), AMO instructions (amo*/lr/sc) and atomic / soft-float libcall symbols.

TRISC local-memory rule (DESIGN 4.7, stage k01 title): the 2 KiB local memory of each TRISC holds the firmware data
(TRISC0/TRISC2: cb_interface[32] = 1 KiB + ~32 B; TRISC1 ~32 B), the kernel's .data/.bss, and ONE stack shared by
the firmware frames (main -> kernel _start, called through a function pointer) and the kernel's frames. The census
budget: TRISC0/TRISC2 kernel data + bss + stack (incl. the firmware frames) <= 0.95 KiB, TRISC1 the same <= 2 KiB, and
for every TRISC firmware data + kernel use <= MEM_TRISC_LOCAL_SIZE (2048 B).
"""
import os
import re
import struct
import subprocess

SFPI_BIN = os.environ.get("MK_SFPI_BIN", "/opt/tenstorrent/sfpi/compiler/bin")
OBJDUMP = os.path.join(SFPI_BIN, "riscv-tt-elf-objdump")
LOCAL_BASE = 0xFFB00000
LOCAL_SIZE = {"brisc": 4096, "ncrisc": 4096, "trisc0": 2048, "trisc1": 2048, "trisc2": 2048}
TRISC_BUDGET = {"trisc0": int(0.95 * 1024), "trisc1": 2048, "trisc2": int(0.95 * 1024)}
NCRISC_IRAM = 16 * 1024
AMO_RE = re.compile(r"^(amo\w*|lr\.\w+|sc\.\w+)$")
ATOMIC_SYM_RE = re.compile(r"^(__atomic_|__sync_)")
SOFTFLOAT = {"__addsf3", "__subsf3", "__mulsf3", "__divsf3", "__floatsisf", "__floatunsisf", "__fixsfsi",
             "__fixunssfsi", "__eqsf2", "__nesf2", "__ltsf2", "__lesf2", "__gtsf2", "__gesf2", "__unordsf2",
             "__adddf3", "__subdf3", "__muldf3", "__divdf3", "__extendsfdf2", "__truncdfsf2", "__floatsidf",
             "__fixdfsi", "__eqdf2", "__ltdf2", "__gtdf2", "__ledf2", "__gedf2", "__nedf2"}


def parse_elf(path):
    b = open(path, "rb").read()
    assert b[:4] == b"\x7fELF" and b[4] == 1, f"{path}: not ELF32"
    (e_shoff,) = struct.unpack_from("<I", b, 0x20)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", b, 0x2E)
    secs = []
    for i in range(e_shnum):
        nm, typ, flg, addr, off, size, link, info, align, ent = struct.unpack_from("<10I", b, e_shoff + i * e_shentsize)
        secs.append(dict(name_off=nm, type=typ, flags=flg, addr=addr, off=off, size=size, link=link, entsize=ent))
    strtab = secs[e_shstrndx]
    for s in secs:
        end = b.index(b"\0", strtab["off"] + s["name_off"])
        s["name"] = b[strtab["off"] + s["name_off"]:end].decode()
    syms = []
    for s in secs:
        if s["type"] != 2:   # SHT_SYMTAB
            continue
        st = secs[s["link"]]
        for i in range(s["size"] // 16):
            nm, val, sz, info, oth, shn = struct.unpack_from("<IIIBBH", b, s["off"] + 16 * i)
            end = b.index(b"\0", st["off"] + nm)
            syms.append(dict(name=b[st["off"] + nm:end].decode(errors="replace"), value=val, size=sz,
                             type=info & 15, bind=info >> 4, shndx=shn))
    return dict(path=path, sections={s["name"]: s for s in secs if s["name"]}, symbols=syms)


def sizes(elf):
    S = elf["sections"]
    g = lambda n: S[n]["size"] if n in S else 0
    data_addr = S[".data"]["addr"] if ".data" in S else (S[".bss"]["addr"] if ".bss" in S else 0)
    return dict(text=g(".text"), data=g(".data"), bss=g(".bss"), text_addr=S[".text"]["addr"] if ".text" in S else 0,
                data_addr=data_addr)


_INSN = re.compile(r"^\s*([0-9a-f]+):\s+(\S+)\s*(.*)$")
_TARGET = re.compile(r"([0-9a-f]+)\s+<([^>]+)>")


def disasm(path):
    out = subprocess.run([OBJDUMP, "-d", "--no-show-raw-insn", path], capture_output=True, text=True, timeout=300).stdout
    insns = []
    for line in out.split("\n"):
        m = _INSN.match(line)
        if m:
            ops = m.group(3)
            # keep the '<sym>' annotation objdump prints for branch targets, drop '# comment' tails of other insns
            if "#" in ops and m.group(2) not in ("jal", "j", "call", "tail", "jalr"):
                ops = ops.split("#")[0]
            insns.append((int(m.group(1), 16), m.group(2), ops.strip()))
    return insns


def functions(elf):
    text = elf["sections"].get(".text")
    if not text:
        return []
    lo, hi = text["addr"], text["addr"] + text["size"]
    fs = {}
    for s in elf["symbols"]:
        if s["type"] == 2 and lo <= s["value"] < hi:   # STT_FUNC
            if s["value"] not in fs or s["size"] > fs[s["value"]]["size"]:
                fs[s["value"]] = dict(name=s["name"], start=s["value"], size=s["size"])
    out = sorted(fs.values(), key=lambda f: f["start"])
    for i, f in enumerate(out):   # sizeless symbols run to the next function
        if not f["size"]:
            f["size"] = (out[i + 1]["start"] if i + 1 < len(out) else hi) - f["start"]
    return out


def stack_analysis(elf, insns, entry="_start"):
    fs = functions(elf)
    starts = {f["start"]: f for f in fs}

    def owner(addr):
        for f in fs:
            if f["start"] <= addr < f["start"] + f["size"]:
                return f
        return None

    info = {f["start"]: dict(frame=0, calls=set(), indirect=0, name=f["name"]) for f in fs}
    for addr, mn, ops in insns:
        f = owner(addr)
        if f is None:
            continue
        rec = info[f["start"]]
        if mn == "addi" and ops.replace(" ", "").startswith("sp,sp,-"):
            rec["frame"] += int(ops.replace(" ", "").split(",")[2].lstrip("-"))
        elif mn in ("jal", "j", "call", "tail"):
            m = _TARGET.search(ops)
            if m:
                t = int(m.group(1), 16)
                if t in starts and t != f["start"]:
                    rec["calls"].add(t)
        elif mn == "jalr":
            # 'jalr rX' / 'jalr ra,0(rX)' links ra -> an indirect CALL; 'jr' is an indirect jump (switch tables)
            rec["indirect"] += 1
    memo, cycle = {}, []

    def depth(a, stack):
        if a in memo:
            return memo[a]
        if a in stack:
            cycle.append(info[a]["name"])
            return 0
        stack.add(a)
        d = info[a]["frame"] + max([depth(c, stack) for c in info[a]["calls"]] or [0])
        stack.discard(a)
        memo[a] = d
        return d

    ent = next((f["start"] for f in fs if f["name"] == entry), None)
    if ent is None:
        return dict(depth=None, error=f"no {entry}")
    d = depth(ent, set())
    # functions reachable from the entry
    reach, todo = set(), [ent]
    while todo:
        a = todo.pop()
        if a in reach:
            continue
        reach.add(a)
        todo += list(info[a]["calls"])
    indirect = sum(info[a]["indirect"] for a in reach)
    deepest = sorted(((info[a]["frame"], info[a]["name"]) for a in reach), reverse=True)[:4]
    return dict(depth=d, entry_frame=info[ent]["frame"], n_funcs=len(reach), indirect_calls=indirect,
                recursion=sorted(set(cycle)), biggest_frames=[[fr, nm[:80]] for fr, nm in deepest])


def scan_amo(elf, insns):
    amo = [(hex(a), mn) for a, mn, _ in insns if AMO_RE.match(mn)]
    atomic_syms = sorted({s["name"] for s in elf["symbols"] if ATOMIC_SYM_RE.match(s["name"])})
    soft = sorted({s["name"] for s in elf["symbols"] if s["name"] in SOFTFLOAT})
    return dict(amo_insns=len(amo), amo_first=amo[:3], atomic_syms=atomic_syms, softfloat_syms=soft)


def fw_frame(fw_elf_path, risc=None):
    """stack bytes the firmware holds while the kernel runs: the bytes above the initial sp (crt0 sets
    sp = __stack_top - 16 on WH and keeps argc/argv words there) + the frames of firmware _start and main.
    Cross-checked against the watcher's runtime stack painting on ttsim (k01: dynb, all 5 RISCs within 1 B)."""
    elf = parse_elf(fw_elf_path)
    insns = disasm(fw_elf_path)
    fs = {f["name"]: f for f in functions(elf)}
    risc = risc or os.path.basename(os.path.dirname(fw_elf_path))
    tot, sp_hi, sp_init = 0, None, None
    for name in ("_start", "main"):
        f = fs.get(name)
        if not f:
            continue
        for a, mn, ops in insns:
            if not (f["start"] <= a < f["start"] + f["size"]):
                continue
            o = ops.replace(" ", "")
            if name == "_start" and mn == "lui" and o.startswith("sp,"):
                sp_hi = int(o.split(",")[1], 16) << 12
            elif name == "_start" and mn == "addi" and o.startswith("sp,sp,") and sp_hi is not None and sp_init is None:
                sp_init = (sp_hi + int(o.split(",")[2])) & 0xFFFFFFFF
            elif mn == "addi" and o.startswith("sp,sp,-"):
                tot += int(o.split(",")[2].lstrip("-"))
    top = LOCAL_BASE + LOCAL_SIZE.get(risc, 0)
    above = (top - sp_init) if (sp_init is not None and LOCAL_SIZE.get(risc) and LOCAL_BASE <= sp_init <= top) else 0
    ldm_end = next((s["value"] for s in elf["symbols"] if s["name"] == "__fw_export_ldm_end"), None)
    return dict(fw_frames=tot + above, fw_above_sp=above, fw_sp_init=sp_init, fw_ldm_end=ldm_end,
                fw_data=(ldm_end - LOCAL_BASE) if ldm_end else None)


def analyse(path, risc, fw=None):
    """full census record of one kernel ELF. risc in brisc|ncrisc|trisc0|trisc1|trisc2; fw = fw_frame() of that RISC"""
    elf = parse_elf(path)
    insns = disasm(path)
    r = dict(risc=risc, elf=path, **sizes(elf))
    r.update(scan_amo(elf, insns))
    st = stack_analysis(elf, insns)
    r["stack"] = st
    fwf = fw or {}
    r["fw_frames"] = fwf.get("fw_frames")
    r["fw_data"] = fwf.get("fw_data") if fwf.get("fw_data") is not None else max(0, r["data_addr"] - LOCAL_BASE)
    if st.get("depth") is not None:
        r["stack_total"] = st["depth"] + (fwf.get("fw_frames") or 0)
        r["local_use"] = r["data"] + r["bss"] + r["stack_total"]         # kernel data + bss + stack (incl. fw frames)
        r["local_total"] = r["fw_data"] + r["local_use"]                  # + the firmware's own data
        r["local_limit"] = LOCAL_SIZE.get(risc)
        r["local_ok"] = int(r["local_total"] <= LOCAL_SIZE.get(risc, 1 << 30) and not st["indirect_calls"]
                            and not st["recursion"])
        if risc in TRISC_BUDGET:
            r["budget"] = TRISC_BUDGET[risc]
            r["budget_ok"] = int(r["local_use"] <= TRISC_BUDGET[risc] and r["local_ok"])
    if risc == "ncrisc":
        r["iram_ok"] = int(r["text"] <= NCRISC_IRAM)
    return r


def find_kernel_elfs(cache_root, kernel_name):
    """{risc: [elf paths, newest first]} for every build of kernel_name under a TT_METAL_CACHE root"""
    out = {}
    for d in sorted(os.listdir(cache_root)) if os.path.isdir(cache_root) else []:
        kd = os.path.join(cache_root, d, "kernels", kernel_name)
        if not d.startswith("tt-metal-cache") or not os.path.isdir(kd):
            continue
        for h in os.listdir(kd):
            for risc in ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2"):
                p = os.path.join(kd, h, risc, f"{risc}.elf")
                if os.path.exists(p):
                    out.setdefault(risc, []).append(p)
    for k in out:
        out[k].sort(key=os.path.getmtime, reverse=True)
    return out


def find_fw(cache_root, kernel_elf):
    """firmware ELF of the same build key as kernel_elf: <root>/tt-metal-cache<key>/firmware/<risc>/<risc>.elf"""
    parts = kernel_elf.split(os.sep)
    i = parts.index("kernels")
    base = os.sep.join(parts[:i])
    risc = parts[-2]
    p = os.path.join(base, "firmware", risc, f"{risc}.elf")
    return p if os.path.exists(p) else None
