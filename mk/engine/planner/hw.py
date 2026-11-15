"""Wormhole / tt-metal v0.81 constants for the c04 role planner.

Every value is read from the v0.81 source tree when possible (host-compiled probe of dev_mem_map.h, regex over the HAL
and CB headers, the WH soc descriptor) and cross-checked against the recorded value in knowledge/PLATFORM_V081.md.
A mismatch is a planner failure, not a silent fallback.
"""
import hashlib
import os
import re
import subprocess
import tempfile

TREE = os.environ.get("MK_TT_TREE", os.path.expanduser("~/tt-stack/tt-metal-up"))

# Recorded values (PLATFORM_V081.md 9.2 / 7.1, TRAPS T030, PLAYBOOK R004). Used to cross-check the source probe.
RECORDED = {
    "MEM_L1_BASE": 0,
    "MEM_L1_SIZE": 1499136,          # 1464 KiB
    "MEM_MAP_END": 35168,            # 0x8960: firmware, mailboxes, fabric tables, packet-header pool
    "MEM_NCRISC_IRAM_SIZE": 16384,
    "MEM_TRISC_LOCAL_SIZE": 2048,
    "MEM_BRISC_LOCAL_SIZE": 4096,
    "MEM_NCRISC_LOCAL_SIZE": 4096,
    "L1_ALIGNMENT": 16,
    "DRAM_ALIGNMENT": 32,
    "PCIE_ALIGNMENT": 32,
    "NOC_MAX_BURST_SIZE": 8192,
    "DEFAULT_KERNEL_CONFIG_BYTES": 69 * 1024,
    "NUM_CIRCULAR_BUFFERS": 32,      # WH device build (TRISC local memory holds cb_interface[32])
}

_PROBE_SRC = r"""
#include <cstdint>
#include <cstdio>
#include "core_config.h"
#include "dev_mem_map.h"
#include "noc/noc_parameters.h"
int main() {
  printf("MEM_L1_BASE %d\n", (int)MEM_L1_BASE);
  printf("MEM_L1_SIZE %d\n", (int)MEM_L1_SIZE);
  printf("MEM_MAP_END %d\n", (int)(MEM_MAP_END));
  printf("MEM_NCRISC_IRAM_SIZE %d\n", (int)MEM_NCRISC_IRAM_SIZE);
  printf("MEM_TRISC_LOCAL_SIZE %d\n", (int)MEM_TRISC_LOCAL_SIZE);
  printf("MEM_BRISC_LOCAL_SIZE %d\n", (int)MEM_BRISC_LOCAL_SIZE);
  printf("MEM_NCRISC_LOCAL_SIZE %d\n", (int)MEM_NCRISC_LOCAL_SIZE);
  printf("L1_ALIGNMENT %d\n", (int)L1_ALIGNMENT);
  printf("DRAM_ALIGNMENT %d\n", (int)DRAM_ALIGNMENT);
  printf("PCIE_ALIGNMENT %d\n", (int)PCIE_ALIGNMENT);
  printf("NOC_MAX_BURST_SIZE %d\n", (int)NOC_MAX_BURST_SIZE);
  return 0;
}
"""


def _sha(path):
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]
    except OSError:
        return None


def probe_mem_map(tree=TREE):
    """Compile a tiny host program against the WH dev_mem_map.h and print the constants (no device needed)."""
    inc = [f"{tree}/tt_metal/hw/inc/internal/tt-1xx/wormhole", f"{tree}/tt_metal/hw/inc/internal/tt-1xx",
           f"{tree}/tt_metal/hw/inc", f"{tree}/tt_metal/hw/inc/internal", f"{tree}/tt_metal/api", f"{tree}/tt_metal",
           tree]
    with tempfile.TemporaryDirectory() as d:
        src, exe = os.path.join(d, "mm.cpp"), os.path.join(d, "mm")
        open(src, "w").write(_PROBE_SRC)
        cmd = ["g++", "-std=c++17", *[f"-I{i}" for i in inc], src, "-o", exe]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            return None, f"g++ failed: {r.stderr[-400:]}"
        out = subprocess.run([exe], capture_output=True, text=True).stdout
    vals = {}
    for line in out.splitlines():
        k, v = line.split()
        vals[k] = int(v)
    return vals, "host-compiled dev_mem_map.h + noc_parameters.h"


def default_kernel_config_bytes(tree=TREE):
    p = f"{tree}/tt_metal/llrt/hal/tt-1xx/wormhole/wh_hal_tensix.cpp"
    try:
        m = re.search(r"default_l1_kernel_config_size\s*=\s*(\d+)\s*\*\s*1024", open(p).read())
        return (int(m.group(1)) * 1024 if m else None), p
    except OSError:
        return None, p


def num_circular_buffers_wh(tree=TREE):
    p = f"{tree}/tt_metal/api/tt-metalium/circular_buffer_constants.h"
    try:
        t = open(p).read()
        m = re.search(r"#if defined\(ARCH_WORMHOLE\).*?NUM_CIRCULAR_BUFFERS\s*=\s*(\d+)", t, re.S)
        return (int(m.group(1)) if m else None), p
    except OSError:
        return None, p


def soc_dram_endpoints(tree=TREE):
    """bank -> (x, y) NOC endpoint for NOC0 and NOC1 from the WH soc descriptor dram + dram_views (worker_endpoint)."""
    p = f"{tree}/tt_metal/soc_descriptors/wormhole_b0_80_arch.yaml"
    try:
        t = open(p).read()
    except OSError:
        return None, p
    dm = re.search(r"^dram:\s*\[(.*?)\]\s*\n\s*\n", t, re.S | re.M)
    chans = re.findall(r"\[([^\[\]]+)\]", dm.group(1)) if dm else []
    channels = [[tuple(int(v) for v in e.strip().split("-")) for e in c.split(",")] for c in chans]
    views = re.findall(r"channel:\s*(\d+),\s*eth_endpoint:\s*\[(\d+),\s*(\d+)\],\s*worker_endpoint:\s*\[(\d+),\s*(\d+)\],"
                       r"\s*address_offset:\s*(\d+)", t)
    banks = []
    for ch, _e0, _e1, w0, w1, off in views:
        ch, w0, w1 = int(ch), int(w0), int(w1)
        banks.append({"channel": ch, "noc0": channels[ch][w0], "noc1": channels[ch][w1], "offset": int(off)})
    return banks, p


def load(tree=TREE):
    """Return (constants dict, provenance dict, list of mismatch strings)."""
    prov, bad = {}, []
    probe, how = probe_mem_map(tree)
    c = dict(RECORDED)
    if probe:
        for k, v in probe.items():
            if k in RECORDED and RECORDED[k] != v:
                bad.append(f"{k}: source {v} != recorded {RECORDED[k]}")
            c[k] = v
        prov["mem_map"] = how
    else:
        prov["mem_map"] = f"RECORDED (probe failed: {how})"
    ring, src = default_kernel_config_bytes(tree)
    if ring is not None:
        if ring != RECORDED["DEFAULT_KERNEL_CONFIG_BYTES"]:
            bad.append(f"default kernel-config ring {ring} != recorded")
        c["DEFAULT_KERNEL_CONFIG_BYTES"] = ring
        prov["kernel_config_default"] = f"{src}#{_sha(src)}"
    ncb, src = num_circular_buffers_wh(tree)
    if ncb is not None:
        if ncb != RECORDED["NUM_CIRCULAR_BUFFERS"]:
            bad.append(f"NUM_CIRCULAR_BUFFERS {ncb} != recorded")
        c["NUM_CIRCULAR_BUFFERS"] = ncb
        prov["num_cbs"] = f"{src}#{_sha(src)}"
    banks, src = soc_dram_endpoints(tree)
    c["soc_dram_banks"] = banks
    prov["soc"] = f"{src}#{_sha(src)}"
    # Derived (wh_hal_tensix.cpp:67-68): DEFAULT_UNRESERVED = align_up(MEM_MAP_END + ring, max(DRAM, L1) alignment)
    amax = max(c["DRAM_ALIGNMENT"], c["L1_ALIGNMENT"])
    c["MAX_ALIGNMENT"] = amax
    c["DEFAULT_UNRESERVED_BASE"] = ((c["MEM_MAP_END"] + c["DEFAULT_KERNEL_CONFIG_BYTES"] - 1) | (amax - 1)) + 1
    c["DEFAULT_WORKER_L1_SIZE"] = c["MEM_L1_SIZE"] - c["DEFAULT_UNRESERVED_BASE"]
    prov["tree"] = tree
    return c, prov, bad


# ---------------------------------------------------------------------------------------------- tile / page sizes
TILE_BYTES = {  # 32x32 tiles as tt-metal sizes them (tile_size(DataFormat))
    "Float16_b": 2048, "Float32": 4096, "Bfp8_b": 1088, "Bfp4_b": 576, "UInt16": 2048, "UInt32": 4096,
}
MX_TILE_NIBBLE_BYTES = 512        # 32x32 FP4 nibbles (DESIGN 3.1)
MX_TILE_SCALE_BYTES = 32          # one E8M0 per 32-wide [out,in] row
MX_TILES_PER_PAGE = 8
MX_PAGE_BYTES = MX_TILES_PER_PAGE * (MX_TILE_NIBBLE_BYTES + MX_TILE_SCALE_BYTES)   # 4352
MX_PAGES_PER_SLOT = 540
DRAM_BANKS = 12


def tiny_tile_bytes(fmt, tile_h):
    """[tile_h x 32] tile (tiny tiles for M=1 activations): bf16 64 B/row, fp32 128 B/row."""
    per_row = {"Float16_b": 64, "Float32": 128, "UInt32": 128, "UInt16": 64}[fmt]
    return per_row * tile_h


def align_up(x, a):
    return (x + a - 1) // a * a


def kib(x):
    return round(x / 1024.0, 2)
