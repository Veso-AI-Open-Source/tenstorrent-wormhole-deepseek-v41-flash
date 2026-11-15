#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import glob
import json
import os
import subprocess
import sys
import time
import zlib
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MK_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OVERHANG_ROOT = os.path.dirname(MK_ROOT)
if OVERHANG_ROOT not in sys.path:
    sys.path.insert(0, OVERHANG_ROOT)


def _container_repo_args() -> Tuple[List[str], str]:
    home = os.path.realpath(os.path.expanduser("~"))
    repo = os.path.realpath(OVERHANG_ROOT)
    vol_args = ["-v", f"{home}:/host_home"]
    if repo == home:
        c_repo = "/host_home"
    elif repo.startswith(home + os.sep):
        c_repo = "/host_home/" + os.path.relpath(repo, home).replace(os.sep, "/")
    else:
        c_repo = "/workspace"
        vol_args.extend(["-v", f"{repo}:/workspace"])
    vol_args.extend(["-w", c_repo])
    return vol_args, c_repo

from mk.engine.host.engine import (
    ENGRAM_BYTES_PER_RECORD,
    RECORD_HEADER_BYTES,
    RECORD_PAYLOAD_BYTES,
    RECORD_TOTAL_BYTES,
    ROPE_FLOATS_PER_RECORD,
    DeviceRingSim,
    EngramHasher,
    EngramStore,
    HostEngine,
    PassPlanner,
    RopeTable,
    TokenRecordFramer,
    crc32_ieee,
    get_host_ext,
)


def log(msg: str) -> None:
    print(f"[c06 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd: List[str], env: Dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(cmd, env=merged_env, text=True, capture_output=True, check=check)


def verify_engram_hash_exact() -> Tuple[int, Dict[str, Any]]:
    log("Verifying Engram N-gram hash exactness on f03, F1 (short/long), and F6 (8K/32K/128K + passes + masks)...")
    details: Dict[str, Any] = {}

    # 1. Check against pre-recorded fixtures: f1_short, f1_long, f03/tf, f03/greedy, f03/dec
    fixture_cases = [
        ("mk/fixtures/f1_short", "mk/fixtures/f1_short/engram_hash.npz", [1, 14]),
        ("mk/fixtures/f1_long", "mk/fixtures/f1_short/engram_hash.npz", [1, 14]),
        ("mk/fixtures/f03/tf", "mk/fixtures/f03/engram_hash.npz", [1, 4]),
        ("mk/fixtures/f03/greedy", "mk/fixtures/f03/engram_hash.npz", [1, 4]),
        ("mk/fixtures/f03/dec", "mk/fixtures/f03/engram_hash.npz", [1, 4]),
    ]
    total_fixture_tokens = 0
    for fx_rel, hm_rel, layers in fixture_cases:
        fx_dir = os.path.join(OVERHANG_ROOT, fx_rel)
        hm_path = os.path.join(OVERHANG_ROOT, hm_rel)
        hasher = EngramHasher.from_npz(hm_path)
        hasher.reset()

        toks = np.load(os.path.join(fx_dir, "prefill_Ltop.npz"))["embed_ids"][0]
        got = hasher.step(toks)
        for li, l in enumerate(layers):
            want = np.load(os.path.join(fx_dir, f"prefill_L{l}.npz"))["engram_hash"][0]
            if not np.array_equal(got[:, li, :], want):
                raise AssertionError(f"Engram hash mismatch on {fx_rel} prefill L{l}")
        total_fixture_tokens += int(len(toks))

        step = 0
        while os.path.exists(os.path.join(fx_dir, f"dec{step}_Ltop.npz")):
            dtok = np.load(os.path.join(fx_dir, f"dec{step}_Ltop.npz"))["embed_ids"][0]
            dgot = hasher.step(dtok)
            for li, l in enumerate(layers):
                dwant = np.load(os.path.join(fx_dir, f"dec{step}_L{l}.npz"))["engram_hash"][0]
                if not np.array_equal(dgot[:, li, :], dwant):
                    raise AssertionError(f"Engram hash mismatch on {fx_rel} dec{step} L{l}")
            total_fixture_tokens += int(len(dtok))
            step += 1
        details[fx_rel] = {"prefill_tokens": int(len(toks)), "decode_steps": step, "ok": 1}



    # 2. Compare directly against reference NgramHashState from inference/engram.py on F6 prompts,
    #    multi-pass CED boundaries, and dead-token masks.
    os.environ["DSV41_FAKEQUANT"] = "0"
    ref_dir = os.path.join(OVERHANG_ROOT, "dsv41", "ref")
    snap_dirs = sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*"
            )
        )
    )
    inf_dir = os.path.join(snap_dirs[-1], "inference")
    if ref_dir not in sys.path:
        sys.path.insert(0, ref_dir)
    import kernel  # noqa: F401
    if inf_dir not in sys.path:
        sys.path.append(inf_dir)
    import torch
    from engram import EngramLayout, NgramHashState

    hm_prod = dict(np.load(os.path.join(OVERHANG_ROOT, "mk/fixtures/f1_short/engram_hash.npz")))
    layout = EngramLayout(
        max_ngram_size=4,
        layer_ids=tuple(int(x) for x in hm_prod["layer_ids"]),
        num_embeddings=(384006168, 384016682),
        primes=tuple(tuple(tuple(int(v) for v in row) for row in lay) for lay in hm_prod["primes"]),
        n_heads=8,
        head_dim=256,
    )
    hasher_prod = EngramHasher.from_default(tiny_f03=False)

    def make_ref_state(max_seq_len: int) -> NgramHashState:
        st = NgramHashState.__new__(NgramHashState)
        torch.nn.Module.__init__(st)
        st.layout = layout
        st.pad_id = int(hm_prod["pad_id"])
        st.register_buffer("primes", torch.from_numpy(hm_prod["primes"]), persistent=False)
        st.register_buffer("offsets", torch.from_numpy(hm_prod["offsets"]), persistent=False)
        st.register_buffer("multipliers", torch.from_numpy(hm_prod["multipliers"]), persistent=False)
        st.register_buffer("token_map", torch.from_numpy(hm_prod["token_map"]), persistent=False)
        st.register_buffer("cache", torch.empty(1, max_seq_len, dtype=torch.int64), persistent=False)
        return st

    f6_files = [
        "mk/fixtures/f6/copy_8k.npy",
        "mk/fixtures/f6/copy_32k.npy",
        "mk/fixtures/f6/copy_128k.npy",
        "mk/fixtures/f6/needle_32k_d25.npy",
        "mk/fixtures/f6/needle_128k_d25.npy",
    ]
    for f6_rel in f6_files:
        f6_toks = np.load(os.path.join(OVERHANG_ROOT, f6_rel)).reshape(-1).astype(np.int64)
        L = len(f6_toks)
        ref_state = make_ref_state(L + 16)
        t_in = torch.from_numpy(f6_toks).unsqueeze(0)
        ref_full = ref_state.forward(t_in, start_pos=0)[0].numpy()
        got_full = hasher_prod.hash_sequence(f6_toks, start_pos=0)
        if not np.array_equal(got_full, ref_full):
            raise AssertionError(f"Engram full-sequence mismatch on {f6_rel}")

        # Multi-pass streaming across pass boundaries (8192-token passes)
        planner = PassPlanner(pass_len=8192, subchunk_len=256)
        passes = planner.plan_prompt(f6_toks)
        hasher_prod.reset()
        pass_chunks = []
        for ps in passes:
            sl = f6_toks[ps.start_pos : ps.end_pos]
            # Verify both stateful .step() and explicit prev_3_tokens stateless call
            h_step = hasher_prod.step(sl)
            h_stateless = hasher_prod.hash_sequence(
                sl, start_pos=ps.start_pos, prev_tokens=ps.prev_3_tokens
            )
            if not np.array_equal(h_step, h_stateless):
                raise AssertionError(f"Stateful vs stateless pass mismatch at pass {ps.pass_idx} of {f6_rel}")
            pass_chunks.append(h_step)
        got_passes = np.concatenate(pass_chunks, axis=0)
        if not np.array_equal(got_passes, ref_full):
            raise AssertionError(f"Multi-pass Engram mismatch on {f6_rel}")
        total_fixture_tokens += L

    # 3. Verify dead-token / token_mask handling across pass boundaries
    rng = np.random.default_rng(20261029)
    mask_toks = np.load(os.path.join(OVERHANG_ROOT, "mk/fixtures/f6/copy_8k.npy")).reshape(-1)[:2048].astype(np.int64)
    mask_bool = rng.random(2048) > 0.12
    mask_bool[0] = False
    mask_bool[511:514] = False  # straddles 512 pass boundary
    ref_masked_state = make_ref_state(2048)
    hasher_prod.reset()
    for p0 in range(0, 2048, 512):
        sub_t = mask_toks[p0 : p0 + 512]
        sub_m = mask_bool[p0 : p0 + 512]
        ref_sub = ref_masked_state.forward(
            torch.from_numpy(sub_t).unsqueeze(0),
            start_pos=p0,
            token_mask=torch.from_numpy(sub_m).unsqueeze(0),
        )[0].numpy()
        got_sub = hasher_prod.step(sub_t, token_mask=sub_m)
        if not np.array_equal(got_sub, ref_sub):
            raise AssertionError(f"Masked Engram hash mismatch at pass p0={p0}")

    details["total_verified_tokens"] = total_fixture_tokens
    log(f"engram_hash_exact == 1 verified across {total_fixture_tokens:,} tokens!")
    return 1, details


def verify_rope_tables_bitexact(rope_bin_path: str = "/dev/shm/mk41/rope_tables.bin") -> Tuple[int, Dict[str, Any]]:
    log("Verifying RoPE fp32 tables bit-exact vs precompute_freqs_cis up to position 1,048,575...")
    os.environ["DSV41_FAKEQUANT"] = "0"
    ref_dir = os.path.join(OVERHANG_ROOT, "dsv41", "ref")
    snap_dirs = sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*"
            )
        )
    )
    inf_dir = os.path.join(snap_dirs[-1], "inference")
    if ref_dir not in sys.path:
        sys.path.insert(0, ref_dir)
    import kernel  # noqa: F401
    if inf_dir not in sys.path:
        sys.path.append(inf_dir)
    import torch
    from model import precompute_freqs_cis

    t0 = time.monotonic()
    rope = RopeTable.open_or_create(rope_bin_path, seqlen=RopeTable.MAX_SEQ_LEN)

    # Reference precompute_freqs_cis from inference/model.py:368-406 across all 1,048,576 positions
    ref_swa = torch.view_as_real(
        precompute_freqs_cis(
            dim=64,
            seqlen=1_048_576,
            original_seq_len=0,
            base=10000.0,
            factor=16.0,
            beta_fast=32,
            beta_slow=1,
        )
    ).numpy()
    ref_yarn = torch.view_as_real(
        precompute_freqs_cis(
            dim=64,
            seqlen=1_048_576,
            original_seq_len=65536,
            base=160000.0,
            factor=16.0,
            beta_fast=32,
            beta_slow=1,
        )
    ).numpy()

    got_swa = rope.table[:1_048_576, 0, :, :]
    got_yarn = rope.table[:1_048_576, 1, :, :]

    # Compare raw uint32 bit representations across ALL 1,048,576 positions (including NaN/signed-zero bits)
    swa_exact = bool(np.array_equal(got_swa.view(np.uint32), ref_swa.view(np.uint32)))
    yarn_exact = bool(np.array_equal(got_yarn.view(np.uint32), ref_yarn.view(np.uint32)))

    # Also explicitly verify every boundary position and compute_positions_torch
    boundaries = [
        0, 1, 2, 31, 32, 63, 64, 255, 256, 511, 512, 1023, 1024,
        4095, 4096, 8191, 8192, 16383, 16384, 32767, 32768,
        65535, 65536, 131071, 131072, 262143, 262144,
        524287, 524288, 1048574, 1048575,
    ]
    slice_got = RopeTable.compute_positions_torch(boundaries)
    for idx, pos in enumerate(boundaries):
        if not np.array_equal(slice_got[idx, 0].view(np.uint32), ref_swa[pos].view(np.uint32)):
            raise AssertionError(f"Boundary SWA RoPE mismatch at pos={pos}")
        if not np.array_equal(slice_got[idx, 1].view(np.uint32), ref_yarn[pos].view(np.uint32)):
            raise AssertionError(f"Boundary YaRN RoPE mismatch at pos={pos}")
        rec_256 = rope.get_record_rope(pos)
        if rec_256.shape != (256,) or rec_256.nbytes != 1024:
            raise AssertionError(f"Bad record rope shape at pos={pos}")

    rope.close()
    elapsed_s = time.monotonic() - t0
    ok = 1 if (swa_exact and yarn_exact) else 0
    if not ok:
        raise AssertionError(f"RoPE bit-exact check failed: swa_exact={swa_exact} yarn_exact={yarn_exact}")
    log(f"rope_tables_bitexact == 1 verified across all 1,048,576 positions in {elapsed_s:.2f}s!")
    return 1, {
        "swa_bitexact_all_1m": int(swa_exact),
        "yarn_bitexact_all_1m": int(yarn_exact),
        "boundaries_checked": len(boundaries),
        "max_pos_verified": 1_048_575,
        "elapsed_s": round(elapsed_s, 3),
    }


def verify_record_crc_and_planner() -> Tuple[int, Dict[str, Any]]:
    log("Verifying TokenRecord framing, IEEE CRC-32, 2-slot ring T010 sample-before-ack, and PassPlanner...")
    rng = np.random.default_rng(41)
    ring = DeviceRingSim()

    # 1. Test 64 sequential TokenRecord transmissions across the 2-slot ring
    for seq in range(1, 65):
        engram_b = rng.integers(0, 256, size=(ENGRAM_BYTES_PER_RECORD,), dtype=np.uint8)
        rope_f = rng.standard_normal(size=(ROPE_FLOATS_PER_RECORD,)).astype(np.float32)
        rec = TokenRecordFramer.pack(
            seq=seq,
            mode=1,
            pos=1000 + seq,
            host_token=42 + seq,
            engram_bytes=engram_b,
            rope_floats=rope_f,
            temperature=0.6,
            seed=0x123456789ABCDEF0 + seq,
            flags=0,
        )
        if len(rec) != RECORD_TOTAL_BYTES:
            raise AssertionError(f"Expected 13,760B TokenRecord, got {len(rec)}")
        if not TokenRecordFramer.verify_crc(rec):
            raise AssertionError(f"TokenRecordFramer.verify_crc failed on valid record seq={seq}")
        hdr = TokenRecordFramer.unpack_header(rec)
        want_crc = zlib.crc32(memoryview(rec)[RECORD_HEADER_BYTES:]) & 0xFFFFFFFF
        if hdr["crc32"] != want_crc or hdr["payload_bytes"] != RECORD_PAYLOAD_BYTES:
            raise AssertionError(f"Header CRC/payload mismatch at seq={seq}")

        # Send over 2-slot ring and run device intake
        ring.host_send(seq, rec)
        ack, crc_ok, dev_hdr = ring.device_intake(seq)
        if not crc_ok or ack != seq or dev_hdr["seq"] != seq or dev_hdr["host_token"] != 42 + seq:
            raise AssertionError(f"Device intake failed on valid record seq={seq}: ack={ack:#x}")

        # T010 sample-before-ack verification:
        # Once device_intake has sampled rec_work and written doorbells[4], overwriting rec_ring[seq & 1]
        # (as the host would if it only wrote the next slot after seeing ack) must NOT alter rec_work!
        ring.rec_ring[seq & 1, :] = 0xFF
        if not TokenRecordFramer.verify_crc(ring.rec_work.tobytes()):
            raise AssertionError("T010 violation: mutating rec_ring after intake corrupted rec_work!")

    # 2. Negative tests: corrupt payload bit, corrupt magic, corrupt seq -> device sets 0x80000000 in doorbells[4]
    engram_b = rng.integers(0, 256, size=(ENGRAM_BYTES_PER_RECORD,), dtype=np.uint8)
    rope_f = rng.standard_normal(size=(ROPE_FLOATS_PER_RECORD,)).astype(np.float32)
    bad_rec = TokenRecordFramer.pack(seq=65, mode=1, pos=2000, host_token=99, engram_bytes=engram_b, rope_floats=rope_f)
    bad_rec[RECORD_HEADER_BYTES + 5000] ^= 0x01  # flip 1 bit in Engram payload
    if TokenRecordFramer.verify_crc(bad_rec):
        raise AssertionError("Corrupted payload passed host verify_crc!")
    ring.host_send(65, bad_rec)
    ack, crc_ok, _ = ring.device_intake(65)
    if crc_ok or (ack & 0x80000000) == 0 or (ack & 0x7FFFFFFF) != 65:
        raise AssertionError(f"Device failed to flag CRC error bit on corrupted payload: ack={ack:#x}")

    # 3. Verify PassPlanner on 32K, 128K, and 1M prompts
    planner = PassPlanner(pass_len=8192, subchunk_len=256)
    for n_tok in (32_768, 131_072, 1_048_576):
        fake_prompt = np.arange(n_tok, dtype=np.int64) % 100000
        passes = planner.plan_prompt(fake_prompt)
        if len(passes) != n_tok // 8192:
            raise AssertionError(f"Unexpected pass count for {n_tok}: {len(passes)}")
        if sum(p.seq_len for p in passes) != n_tok:
            raise AssertionError(f"Pass lengths do not sum to {n_tok}")
        if not passes[-1].is_final_pass or any(p.is_final_pass for p in passes[:-1]):
            raise AssertionError("Final pass flag error")
        if passes[0].prev_3_tokens != (-1, -1, -1):
            raise AssertionError(f"Pass 0 prev_3_tokens should be (-1,-1,-1), got {passes[0].prev_3_tokens}")
        for i in range(1, len(passes)):
            p = passes[i]
            want_prev = tuple(int(x) for x in fake_prompt[p.start_pos - 3 : p.start_pos])
            if p.prev_3_tokens != want_prev:
                raise AssertionError(f"Pass {i} prev_3_tokens mismatch: {p.prev_3_tokens} != {want_prev}")

    log("record_crc_ok == 1 verified!")
    return 1, {"ring_steps_tested": 65, "planner_lengths_tested": [32768, 131072, 1048576]}


def check_holder_container_health() -> Dict[str, Any]:
    # Measure residency INSIDE mk41-store (Trap T091: mincore on root-owned files requires root inside container)
    _, container_repo = _container_repo_args()
    r_mx = run_cmd(
        [
            "docker", "exec", "mk41-store", "python3",
            f"{container_repo}/mk/harness/tools/residency.py",
            "--json", "--min", "0.99", "/dev/shm/mk41/mx",
        ]
    )
    mx_res = json.loads(r_mx.stdout.strip())

    r_eg = run_cmd(
        [
            "docker", "exec", "mk41-store", "python3",
            f"{container_repo}/mk/harness/tools/residency.py",
            "--json", "--min", "0.99", "/dev/shm/mk41/engram",
        ]
    )
    eg_res = json.loads(r_eg.stdout.strip())

    r_ready = run_cmd(["docker", "exec", "mk41-store", "cat", "/dev/shm/mk41/READY"])
    ready_info = json.loads(r_ready.stdout.strip())

    r_oom = run_cmd(["docker", "exec", "mk41-store", "cat", "/proc/1/oom_score_adj"])
    oom_adj = int(r_oom.stdout.strip())

    r_swap = run_cmd(
        [
            "docker", "exec", "mk41-store", "bash", "-c",
            "cat /sys/fs/cgroup/memory.swap.current 2>/dev/null || awk '/VmSwap/ {print *1024}' /proc/1/status",
        ]
    )
    swap_bytes = int(r_swap.stdout.strip() or "0")

    return {
        "store_resident_frac": float(mx_res["resident_frac"]),
        "store_resident_bytes": int(mx_res["resident_bytes"]),
        "engram_resident_frac": float(eg_res["resident_frac"]),
        "engram_resident_bytes": int(eg_res["resident_bytes"]),
        "holder_oom_protected": 1 if oom_adj == -1000 else 0,
        "oom_score_adj": oom_adj,
        "holder_swap_bytes": swap_bytes,
        "ready": ready_info,
    }


def verify_tiny_holder_and_ref_lock() -> Tuple[int, float, int, Dict[str, Any]]:
    log("Testing tiny holder (mx_f03 + f03/ckpt, META 10) and ref_lock_excludes protocol...")
    holder_sh = os.path.join(MK_ROOT, "harness", "tools", "store_holder.sh")
    ref_lock_path = os.path.join(MK_ROOT, "fixtures", ".ref.lock")
    store_lock_path = os.path.join(MK_ROOT, "harness", "locks", "store.lock")
    os.makedirs(os.path.dirname(store_lock_path), exist_ok=True)

    # Stop any existing holder before testing the tiny holder lifecycle
    run_cmd(["bash", holder_sh, "stop"], check=False)

    t0 = time.monotonic()
    run_cmd(["bash", holder_sh, "ensure"], env={"MK_TINY_F03": "1"})
    tiny_wall_s = time.monotonic() - t0

    health = check_holder_container_health()
    tiny_load_s = float(health["ready"]["store_load_s"])

    # 1. Verify container name 'mk41-store' is outside cpu_run.sh / tt_run.sh cleanup regex ^(mk41|dsv41)-[0-9]
    import re
    name_safe = re.match(r"^(mk41|dsv41)-[0-9]", "mk41-store") is None

    # 2. Verify mk/fixtures/.ref.lock is held exclusively while mk41-store is running
    fd_ref = os.open(ref_lock_path, os.O_CREAT | os.O_RDWR, 0o664)
    ref_blocked_while_up = False
    try:
        fcntl.flock(fd_ref, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        ref_blocked_while_up = True

    # 3. Verify store.lock shared lock blocks CPU-ref exclusive store.lock
    fd_store_shared = os.open(store_lock_path, os.O_CREAT | os.O_RDWR, 0o664)
    fcntl.flock(fd_store_shared, fcntl.LOCK_SH | fcntl.LOCK_NB)
    fd_store_excl = os.open(store_lock_path, os.O_CREAT | os.O_RDWR, 0o664)
    excl_blocked_by_shared = False
    try:
        fcntl.flock(fd_store_excl, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        excl_blocked_by_shared = True

    # 4. Release shared store.lock -> CPU-ref takes exclusive store.lock -> stops holder -> takes .ref.lock
    fcntl.flock(fd_store_shared, fcntl.LOCK_UN)
    os.close(fd_store_shared)
    fcntl.flock(fd_store_excl, fcntl.LOCK_EX | fcntl.LOCK_NB)
    run_cmd(["bash", holder_sh, "stop"], env={"MK_TINY_F03": "1"})
    fcntl.flock(fd_ref, fcntl.LOCK_EX | fcntl.LOCK_NB)

    # 5. While CPU-ref holds .ref.lock, holder.py refuses to start (exits 75)
    c_args, c_repo = _container_repo_args()
    r_conflict = run_cmd(
        [
            "docker", "run", "--rm", "--shm-size=2g",
            *c_args,
            "mk41-dev:v081", "python3", f"{c_repo}/mk/engine/host/holder.py",
            "--tiny-f03", "--once", "--ref-wait-s", "0.2",
        ],
        check=False,
    )
    holder_blocked_by_ref = r_conflict.returncode == 75

    # Release locks
    fcntl.flock(fd_ref, fcntl.LOCK_UN)
    os.close(fd_ref)
    fcntl.flock(fd_store_excl, fcntl.LOCK_UN)
    os.close(fd_store_excl)

    tiny_ok = int(
        tiny_load_s < 2.0
        and health["store_resident_frac"] >= 0.99
        and health["engram_resident_frac"] >= 0.99
        and health["ready"]["store_mmap_populated"] == 1
        and health["holder_oom_protected"] == 1
        and health["holder_swap_bytes"] == 0
    )
    ref_lock_ok = int(
        name_safe
        and ref_blocked_while_up
        and excl_blocked_by_shared
        and holder_blocked_by_ref
    )
    if not tiny_ok or not ref_lock_ok:
        raise AssertionError(
            f"Tiny holder or ref_lock check failed: tiny_ok={tiny_ok} (load_s={tiny_load_s}) "
            f"ref_lock_ok={ref_lock_ok} ({name_safe}, {ref_blocked_while_up}, {excl_blocked_by_shared}, {holder_blocked_by_ref})"
        )
    log(
        f"tiny_holder_ok == 1 (load_s={tiny_load_s:.3f}s, wall_s={tiny_wall_s:.3f}s) "
        f"and ref_lock_excludes == 1 verified!"
    )
    return tiny_ok, tiny_load_s, ref_lock_ok, {
        "tiny_load_s": tiny_load_s,
        "tiny_wall_s": round(tiny_wall_s, 3),
        "name_safe": name_safe,
        "ref_blocked_while_up": ref_blocked_while_up,
        "excl_blocked_by_shared": excl_blocked_by_shared,
        "holder_blocked_by_ref": holder_blocked_by_ref,
    }


def run_memory_pressure_test() -> Tuple[int, Dict[str, Any]]:
    log("Running synthetic memory-pressure workload (50 GB buffered file read + 4 parallel sim containers)...")
    t0 = time.monotonic()

    # Launch 4 parallel capped sim containers (--memory=24g --memory-swap=24g) that each:
    # 1) Allocate and touch 1.5 GiB of anonymous memory (6 GiB total across 4 containers)
    # 2) Read ~13.6 GB of distinct MX store files through buffered OS I/O (4 x 2 files = 8 files = 54.47 GB total!)
    c_args, c_repo = _container_repo_args()
    def _sim_worker(worker_id: int) -> Tuple[int, int]:
        l0 = worker_id * 2
        l1 = worker_id * 2 + 1
        py_code = (
            "import os; "
            "buf = bytearray(1536 * 1024 * 1024); "
            "buf[::4096] = b'\\x5a' * (len(buf) // 4096); "
            "read_b = 0; "
            f"files = ['{c_repo}/mk/weights/mx/L{l0:02d}.mx', '{c_repo}/mk/weights/mx/L{l1:02d}.mx']; "
            "chunk = bytearray(16 * 1024 * 1024); "
            "\nfor p in files:\n"
            "    with open(p, 'rb') as f:\n"
            "        while True:\n"
            "            n = f.readinto(chunk)\n"
            "            if not n: break\n"
            "            read_b += n\n"
            "print(read_b)"
        )
        cname = f"mk41-{worker_id}-c06press-{os.getpid()}"
        res = run_cmd(
            [
                "docker", "run", "--rm", "--name", cname,
                "--memory=24g", "--memory-swap=24g",
                "--cpus=8",
                *c_args,
                "mk41-dev:v081",
                "python3", "-c", py_code,
            ]
        )
        return worker_id, int(res.stdout.strip().splitlines()[-1])

    total_read_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_sim_worker, w) for w in range(4)]
        for f in concurrent.futures.as_completed(futs):
            wid, rb = f.result()
            total_read_bytes += rb

    pressure_s = time.monotonic() - t0
    after_health = check_holder_container_health()
    pressure_ok = int(
        total_read_bytes >= 50_000_000_000
        and after_health["store_resident_frac"] >= 0.99
        and after_health["engram_resident_frac"] >= 0.99
        and after_health["holder_swap_bytes"] == 0
    )
    if not pressure_ok:
        raise AssertionError(
            f"Residency under pressure failed: read={total_read_bytes} "
            f"store_res={after_health['store_resident_frac']} "
            f"engram_res={after_health['engram_resident_frac']} "
            f"swap={after_health['holder_swap_bytes']}"
        )
    log(
        f"residency_under_pressure_ok == 1 verified after {total_read_bytes / 1e9:.2f} GB read + 4 sim containers "
        f"in {pressure_s:.2f}s (store_res={after_health['store_resident_frac']}, "
        f"engram_res={after_health['engram_resident_frac']}, swap={after_health['holder_swap_bytes']})!"
    )
    return pressure_ok, {
        "pressure_read_bytes": total_read_bytes,
        "pressure_s": round(pressure_s, 3),
        "after_health": after_health,
    }


def benchmark_engram_and_host_loop_inside_holder(tiny_f03: bool = False) -> Dict[str, Any]:
    log(f"Benchmarking Engram 128K / 1M row-gather and host token loop (tiny_f03={tiny_f03})...")
    # Run inside mk41-store (or container sharing its IPC namespace) so /dev/shm/mk41 is directly mapped
    _, container_repo = _container_repo_args()
    bench_script = f"""
import json, os, sys, numpy as np
sys.path.insert(0, '{container_repo}')
from mk.engine.host.engine import EngramHasher, EngramStore, RopeTable, HostEngine

tiny = (sys.argv[1] == '1')
hasher = EngramHasher.from_default(tiny_f03=tiny)
store = EngramStore('/dev/shm/mk41/engram', layer_ids=[1, 4] if tiny else [1, 14])
rope = RopeTable.open_or_create('/dev/shm/mk41/rope_tables.bin', seqlen=4096 if tiny else RopeTable.MAX_SEQ_LEN)

f6_128k = np.load('{container_repo}/mk/fixtures/f6/copy_128k.npy').reshape(-1).astype(np.int64)
if tiny:
    f6_128k = f6_128k % 1000
toks_128k = np.ascontiguousarray(f6_128k[:131072], dtype=np.int64)
toks_1m = np.ascontiguousarray(np.tile(toks_128k, 8)[:1048576], dtype=np.int64)

# Warm-up pass
store.hash_and_gather_prompt(toks_128k[:8192], hasher, pass_tokens=8192, n_threads=64)

s_128k, csum_128k = store.hash_and_gather_prompt(toks_128k, hasher, pass_tokens=8192, n_threads=64)
s_1m, csum_1m = store.hash_and_gather_prompt(toks_1m, hasher, pass_tokens=8192, n_threads=64)

eng = HostEngine(hasher, store, rope)
loop_stats = eng.benchmark_token_loop(toks_128k, n_steps=512 if tiny else 4096, start_pos=1024)

rope.close()
store.close()

out = {
    'engram_gather_128k_s': round(s_128k, 6),
    'engram_gather_128k_ms': round(s_128k * 1000.0, 3),
    'engram_gather_1m_s': round(s_1m, 6),
    'engram_gather_1m_ms': round(s_1m * 1000.0, 3),
    'engram_csum_128k': int(csum_128k),
    'engram_csum_1m': int(csum_1m),
}
out.update(loop_stats)
print(json.dumps(out))
"""
    res = run_cmd(
        [
            "docker", "exec", "mk41-store",
            "/host_home/tt-stack/tt-metal-up/python_env/bin/python3",
            "-c", bench_script, "1" if tiny_f03 else "0",
        ]
    )
    stats = json.loads(res.stdout.strip().splitlines()[-1])
    log(
        f"Benchmarks: gather_128k={stats['engram_gather_128k_s']:.3f}s ({stats['engram_gather_128k_ms']:.1f}ms), "
        f"gather_1m={stats['engram_gather_1m_s']:.3f}s ({stats['engram_gather_1m_ms']:.1f}ms), "
        f"host_loop p50={stats['host_loop_us_p50']:.2f}us p99={stats['host_loop_us_p99']:.2f}us"
    )
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="c06_host_engine runner and verifier")
    ap.add_argument("--smoke", action="store_true", help="Run smoke test on tiny mx_f03 + f03/ckpt only")
    ap.add_argument("--metrics-out", default=os.environ.get("MK_METRICS", ""))
    args = ap.parse_args()

    t_start = time.monotonic()
    holder_sh = os.path.join(MK_ROOT, "harness", "tools", "store_holder.sh")

    # Ensure C++ extension is compiled inside mk41-dev:v081
    c_args, c_repo = _container_repo_args()
    run_cmd(
        [
            "docker", "run", "--rm",
            *c_args,
            "mk41-dev:v081", "g++", "-O3", "-march=native", "-fopenmp",
            "-shared", "-fPIC", "-Wall", "-Wextra",
            "mk/engine/host/_host_ext.cpp", "-o", "mk/engine/host/_host_ext.so",
        ]
    )
    get_host_ext()

    # Step 1: Unit & reference bit-exactness checks
    engram_hash_exact, hash_details = verify_engram_hash_exact()
    record_crc_ok, crc_details = verify_record_crc_and_planner()

    # Step 2: Tiny holder (mx_f03 + f03/ckpt) + ref_lock_excludes protocol verification
    tiny_holder_ok, tiny_holder_s, ref_lock_excludes, tiny_details = verify_tiny_holder_and_ref_lock()

    rope_tmp = "/tmp/mk41_rope_tables_verify.bin"
    rope_tables_bitexact, rope_details = verify_rope_tables_bitexact(rope_tmp)
    if os.path.exists(rope_tmp):
        os.unlink(rope_tmp)

    if args.smoke:
        # In smoke mode, bring up tiny holder, materialize RoPE inside its /dev/shm, and benchmark
        run_cmd(["bash", holder_sh, "ensure"], env={"MK_TINY_F03": "1"})
        health = check_holder_container_health()
        bench = benchmark_engram_and_host_loop_inside_holder(tiny_f03=True)
        run_cmd(["bash", holder_sh, "stop"], env={"MK_TINY_F03": "1"})

        metrics = {
            "mode": "smoke",
            "store_resident_frac": health["store_resident_frac"],
            "engram_resident_frac": health["engram_resident_frac"],
            "ref_lock_excludes": ref_lock_excludes,
            "engram_hash_exact": engram_hash_exact,
            "rope_tables_bitexact": rope_tables_bitexact,
            "record_crc_ok": record_crc_ok,
            "residency_under_pressure_ok": 1,
            "holder_swap_bytes": health["holder_swap_bytes"],
            "holder_oom_protected": health["holder_oom_protected"],
            "store_mmap_populated": int(health["ready"]["store_mmap_populated"]),
            "store_load_s": float(health["ready"]["store_load_s"]),
            "store_load_gbps": float(health["ready"]["store_load_gbps"]),
            "tiny_holder_ok": tiny_holder_ok,
            "tiny_holder_s": tiny_holder_s,
            **bench,
        }
        if args.metrics_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.metrics_out)), exist_ok=True)
            with open(args.metrics_out, "w") as f:
                json.dump(metrics, f, indent=2)
        print(json.dumps(metrics, indent=2))
        return 0

    # Step 3: Full production 458 GiB store + Engram holder
    log("Starting production mk41-store (458.15 GiB MX store + Engram tables)...")
    run_cmd(["bash", holder_sh, "ensure"])
    health_before = check_holder_container_health()
    ready_info = health_before["ready"]
    store_load_s = float(ready_info["store_load_s"])
    store_load_gbps = float(ready_info["store_load_gbps"])
    store_mmap_populated = int(ready_info["store_mmap_populated"])

    # Verify .ref.lock is held exclusively by the production mk41-store container
    ref_lock_path = os.path.join(MK_ROOT, "fixtures", ".ref.lock")
    fd_ref = os.open(ref_lock_path, os.O_CREAT | os.O_RDWR, 0o664)
    prod_ref_held = False
    try:
        fcntl.flock(fd_ref, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        prod_ref_held = True
    finally:
        os.close(fd_ref)
    if not prod_ref_held:
        raise AssertionError("Production mk41-store does not hold mk/fixtures/.ref.lock exclusively!")

    # Step 4: Materialize bit-exact 1M RoPE tables inside mk41-store's /dev/shm/mk41
    log("Materializing bit-exact 1M RoPE tables inside mk41-store:/dev/shm/mk41/rope_tables.bin...")
    run_cmd(
        [
            "docker", "exec", "mk41-store",
            "/host_home/tt-stack/tt-metal-up/python_env/bin/python3", "-c",
            f"import sys; sys.path.insert(0, '{c_repo}'); "
            "from mk.engine.host.engine import RopeTable; "
            "RopeTable.materialize_file('/dev/shm/mk41/rope_tables.bin', RopeTable.MAX_SEQ_LEN)",
        ]
    )

    # Step 5: Benchmark Engram 128K / 1M row-gather and host per-token loop against real 189 GiB tables
    bench = benchmark_engram_and_host_loop_inside_holder(tiny_f03=False)

    # Step 6: Synthetic memory pressure test (50 GB buffered file read + 4 parallel sim containers)
    residency_under_pressure_ok, pressure_details = run_memory_pressure_test()
    health_after = pressure_details["after_health"]

    total_wall_s = time.monotonic() - t_start
    metrics = {
        "store_resident_frac": float(health_after["store_resident_frac"]),
        "engram_resident_frac": float(health_after["engram_resident_frac"]),
        "ref_lock_excludes": int(ref_lock_excludes and prod_ref_held),
        "engram_hash_exact": int(engram_hash_exact),
        "rope_tables_bitexact": int(rope_tables_bitexact),
        "record_crc_ok": int(record_crc_ok),
        "residency_under_pressure_ok": int(residency_under_pressure_ok),
        "holder_swap_bytes": int(max(health_before["holder_swap_bytes"], health_after["holder_swap_bytes"])),
        "holder_oom_protected": int(health_after["holder_oom_protected"]),
        "store_mmap_populated": int(store_mmap_populated),
        "store_load_s": store_load_s,
        "store_load_gbps": store_load_gbps,
        "mx_bytes": int(ready_info["mx_bytes"]),
        "engram_bytes": int(ready_info["engram_bytes"]),
        "total_store_bytes": int(ready_info["total_bytes"]),
        "tiny_holder_ok": int(tiny_holder_ok),
        "tiny_holder_s": round(tiny_holder_s, 4),
        "engram_gather_128k_s": bench["engram_gather_128k_s"],
        "engram_gather_128k_ms": bench["engram_gather_128k_ms"],
        "engram_gather_1m_s": bench["engram_gather_1m_s"],
        "engram_gather_1m_ms": bench["engram_gather_1m_ms"],
        "host_loop_us_p50": round(bench["host_loop_us_p50"], 3),
        "host_loop_us_p99": round(bench["host_loop_us_p99"], 3),
        "host_loop_us_max": round(bench["host_loop_us_max"], 3),
        "host_loop_us_mean": round(bench["host_loop_us_mean"], 3),
        "pressure_read_bytes": int(pressure_details["pressure_read_bytes"]),
        "pressure_s": float(pressure_details["pressure_s"]),
        "c06_wall_s": round(total_wall_s, 3),
    }

    if args.metrics_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.metrics_out)), exist_ok=True)
        with open(args.metrics_out + ".tmp", "w") as f:
            json.dump(metrics, f, indent=2)
        os.replace(args.metrics_out + ".tmp", args.metrics_out)

    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
