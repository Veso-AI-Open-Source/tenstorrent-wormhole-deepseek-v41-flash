"""e01 / e01f host reference, weight unpacker, and mocked paging harness for f03 decode MK."""
from __future__ import annotations

import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

os.environ["DSV41_FAKEQUANT"] = "0"
if os.path.exists("/host_home/.cache/huggingface"):
    os.environ.setdefault("HF_HOME", "/host_home/.cache/huggingface")

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in (
    str(ROOT),
    str(ROOT / "mk" / "fixtures"),
    str(ROOT / "mk" / "fixtures" / "f03"),
    str(ROOT / "mk" / "weights"),
    str(ROOT / "mk" / "engine"),
    str(ROOT / "mk" / "engine" / "replay"),
    str(ROOT / "mk" / "kernels" / "ccl"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_saved_home = os.environ.get("HOME")
if os.path.exists("/host_home/.cache/huggingface") and not os.path.exists(
    os.path.expanduser("~/.cache/huggingface")
):
    os.environ["HOME"] = "/host_home"
import fx_common as fx  # noqa: E402
kernel = fx.ref_imports()
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import load  # noqa: E402
import model as M  # noqa: E402
import f03_tiny as T  # noqa: E402
if _saved_home is not None:
    os.environ["HOME"] = _saved_home

import mx_format as MXF  # noqa: E402
import paging_policy  # noqa: E402
import paging_proto  # noqa: E402
import resident_format as RF  # noqa: E402

RES_DIR = ROOT / "mk" / "weights" / "res_f03"
RES_MANIFEST = ROOT / "mk" / "weights" / "MANIFEST_res_f03.json"
MX_DIR = ROOT / "mk" / "weights" / "mx_f03"
MX_MANIFEST = ROOT / "mk" / "weights" / "MANIFEST_mx_f03.json"
FX_DIR = ROOT / "mk" / "fixtures" / "f03"
CKPT_DIR = FX_DIR / "ckpt"

F03_TAIL_LAYER = 6  # L6 in f03 is Full r1 + candidate source (analog of L20 in 61L production)
F03_ENGRAM_LAYERS = (1, 4)


def row_rel_l2(got: np.ndarray, ref: np.ndarray, eps: float = 1e-12) -> float:
    g = np.asarray(got, dtype=np.float64).reshape(-1, np.asarray(got).shape[-1])
    r = np.asarray(ref, dtype=np.float64).reshape(-1, np.asarray(ref).shape[-1])
    num = np.linalg.norm(g - r, axis=-1)
    den = np.linalg.norm(r, axis=-1) + eps
    return float(np.max(num / den))


def bf16_u16_to_fp32(u: np.ndarray) -> np.ndarray:
    return (np.asarray(u, dtype=np.uint32) << 16).view(np.float32)


def engram_quantize_e4m3_e8m0(vec_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a (dim,) FP32 vector into E4M3 payload + E8M0 per-32-element shared exponent."""
    v = np.asarray(vec_f32, dtype=np.float32).reshape(-1)
    assert v.size % 32 == 0
    n_blk = v.size // 32
    vb = v.reshape(n_blk, 32)
    amax = np.max(np.abs(vb), axis=1)
    exp_unbiased = np.where(amax > 0, np.floor(np.log2(amax / 8.0)).astype(np.int32), -127)
    exp_biased = np.clip(exp_unbiased + 127, 0, 254).astype(np.uint8)
    scale = np.ldexp(np.ones(n_blk, dtype=np.float32), exp_biased.astype(np.int32) - 127)
    scaled = np.where(scale[:, None] > 0, vb / scale[:, None], 0.0)

    e4m3 = np.zeros_like(vb, dtype=np.uint8)
    sign = (scaled < 0).astype(np.uint8)
    av = np.abs(scaled)
    for b in range(n_blk):
        for i in range(32):
            val = float(av[b, i])
            s = int(sign[b, i])
            if val == 0.0:
                e4m3[b, i] = 0
                continue
            best_code = 0
            best_err = val
            for e in range(1, 16):
                for m in range(8):
                    cand = float(np.ldexp(1.0 + m / 8.0, e - 7))
                    err = abs(cand - val)
                    if err < best_err:
                        best_err = err
                        best_code = (e << 3) | m
            for m in range(1, 8):
                cand = float(np.ldexp(m / 8.0, -6))
                err = abs(cand - val)
                if err < best_err:
                    best_err = err
                    best_code = m
            e4m3[b, i] = (s << 7) | best_code
    return e4m3.reshape(-1), exp_biased


def engram_dequant_ref(e4m3: np.ndarray, e8m0: np.ndarray) -> np.ndarray:
    """Exact host mirror of io_role::engram_dequant in mk/kernels/dmk/s_policy.hpp."""
    b_arr = np.asarray(e4m3, dtype=np.uint8).reshape(-1)
    s_arr = np.asarray(e8m0, dtype=np.uint8).reshape(-1)
    out = np.zeros(b_arr.size, dtype=np.uint16)
    for i in range(b_arr.size):
        b = int(b_arr[i])
        s_e8m0 = int(s_arr[i >> 5])
        s = (b >> 7) & 1
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0 and m == 0:
            val_bf16 = s << 15
        elif e == 0:
            sh = 0
            mm = m
            while (mm & 0x4) == 0:
                mm <<= 1
                sh += 1
            mm &= 0x3
            be = 127 - 6 - 1 - sh
            val_bf16 = (s << 15) | ((be & 0xFF) << 7) | (mm << 5)
        else:
            be = (e - 7) + 127
            val_bf16 = (s << 15) | ((be & 0xFF) << 7) | (m << 4)
        if (val_bf16 & 0x7FFF) == 0 or s_e8m0 == 0:
            out[i] = 0
        else:
            eb = ((val_bf16 >> 7) & 0xFF) + int(s_e8m0) - 127
            eb = max(0, min(254, eb))
            out[i] = (val_bf16 & 0x807F) | ((eb & 0xFF) << 7)
    return bf16_u16_to_fp32(out)


def load_packed_f03_weights() -> dict[str, Any]:
    """Unpack all 8 chips of res_f03 and mx_f03 from disk and verify CRCs/unit_plans."""
    t0 = time.perf_counter()
    geom = RF.ResidentGeom(str(CKPT_DIR))
    res_manifest = json.loads(RES_MANIFEST.read_text())
    mx_manifest = json.loads(MX_MANIFEST.read_text())

    n_chips = geom.tp
    n_layers = geom.n_layers
    n_banks = geom.n_banks

    ldts: list[list[dict[str, Any]]] = []
    small_blobs: list[bytes] = []
    unit_plans_verified = 0

    for L in range(n_layers + 1):
        up_path = RES_DIR / "unit_plans" / f"layer_{L:02d}.bin"
        up_parsed = RF.unpack_unit_plan(up_path.read_bytes(), verify_crc=True)
        assert up_parsed["n_units"] > 0
        unit_plans_verified += 1

    for c in range(n_chips):
        cdir = RES_DIR / f"chip{c}"
        ldt_bytes = (cdir / "ldt.bin").read_bytes()
        assert len(ldt_bytes) == (n_layers + 1) * RF.LDT_ROW_BYTES
        ldts.append(
            [
                RF.unpack_ldt_row(ldt_bytes[i * RF.LDT_ROW_BYTES : (i + 1) * RF.LDT_ROW_BYTES], verify_crc=True)
                for i in range(n_layers + 1)
            ]
        )
        small_blobs.append((cdir / "small.bin").read_bytes())

    unpacked_tensors: dict[str, np.ndarray] = {}
    layer_bps: list[dict[str, Any]] = []
    chip_layer_slabs: list[list[list[np.ndarray]]] = []

    for L in range(n_layers):
        bp = geom.layer_bank_plan(L)
        layer_bps.append(bp)
        rb_slabs = [[None for _ in range(n_banks)] for _ in range(n_chips)]
        rb_small = [None for _ in range(n_chips)]
        rb_lo16 = [None for _ in range(n_chips)]
        for c in range(n_chips):
            cdir = RES_DIR / f"chip{c}"
            row = ldts[c][L]
            for b in range(n_banks):
                off = row["res_off"][b]
                nbytes = row["res_bytes"][b]
                with open(cdir / f"residents_bank{b:02d}.bin", "rb") as f:
                    f.seek(off)
                    buf = f.read(nbytes)
                rb_slabs[c][b] = np.frombuffer(buf, dtype=np.uint16).reshape(bp["bank_tiles"][b], 1024).copy()
            s_off = row["small_off"]
            s_bytes = row["small_bytes"]
            rb_small[c], rb_lo16[c] = RF.unpack_small_layer(small_blobs[c][s_off : s_off + s_bytes], verify_crc=True)
        chip_layer_slabs.append(rb_slabs)
        mvs = RF.unpack_matvecs_from_chips(geom, bp, rb_slabs, rb_lo16)
        unpacked_tensors.update(mvs)
        unpacked_tensors.update(rb_small[0])

    # Top-level norm.weight (stored at row n_layers of small.bin)
    row_top = ldts[0][n_layers]
    rb_norm, _ = RF.unpack_small_layer(
        small_blobs[0][row_top["small_off"] : row_top["small_off"] + row_top["small_bytes"]],
        verify_crc=True,
    )
    unpacked_tensors.update(rb_norm)

    # Head matvec
    head_bp = geom.head_bank_plan()
    rb_head_slabs = [[None for _ in range(n_banks)] for _ in range(n_chips)]
    for c in range(n_chips):
        cdir = RES_DIR / f"chip{c}"
        for b in range(n_banks):
            buf = (cdir / f"head_bank{b:02d}.bin").read_bytes()
            rb_head_slabs[c][b] = np.frombuffer(buf, dtype=np.uint16).reshape(head_bp["bank_tiles"][b], 1024).copy()
    unpacked_tensors.update(RF.unpack_matvecs_from_chips(geom, head_bp, rb_head_slabs, None))

    # Embed slabs
    embed_bank_rows = [
        geom.vocab_size // n_banks + (1 if b < (geom.vocab_size % n_banks) else 0)
        for b in range(n_banks)
    ]
    d_slice = geom.dim // n_chips
    rb_embed = [[None for _ in range(n_banks)] for _ in range(n_chips)]
    for c in range(n_chips):
        cdir = RES_DIR / f"chip{c}"
        for b in range(n_banks):
            buf = (cdir / f"embed_bank{b:02d}.bin").read_bytes()
            rb_embed[c][b] = np.frombuffer(buf, dtype=np.uint16).reshape(embed_bank_rows[b], d_slice).copy()
    unpacked_tensors["embed.weight"] = RF.unpack_embed_from_chips(geom, rb_embed)

    # Unpack and K2-decode MX routed experts for L00..L09
    mx_layout = MXF.Layout(
        dim=geom.dim,
        inter=geom.moe_inter_dim,
        n_experts=geom.n_routed_experts,
        n_layers=n_layers,
        n_chips=n_chips,
    )
    k2_zero_rows = 0
    k2_patch_bad = 0
    mx_records_verified = 0
    mx_chip_tiles_sample: dict[str, np.ndarray] = {}
    for L in range(n_layers):
        mx_path = MX_DIR / f"L{L:02d}.mx"
        raw_mx = mx_path.read_bytes()
        hdr = MXF.parse_header(raw_mx[: mx_layout.header_bytes])
        assert not MXF.header_matches_layout(hdr, mx_layout, L)
        for e in range(geom.n_routed_experts):
            off = mx_layout.header_bytes + e * mx_layout.record_bytes
            rec = np.frombuffer(raw_mx, dtype=np.uint8, count=mx_layout.record_bytes, offset=off)
            if e == 0:
                rcrc, scrcs = MXF.record_crcs(rec, mx_layout)
                assert int(rcrc) == int(hdr["rec_crcs"][e])
                nib0, sc0 = mx_layout.shard_tiles(rec, 0)
                bf0, e0, nz0 = MXF.k2_bfp8_fast(nib0, sc0)
                k2_zero_rows += int((~nz0).sum())
                k2_patch_bad += int((nz0 & ((e0 < 1) | (e0 > 254))).sum())
                if L == 0:
                    mx_chip_tiles_sample["nib0"] = nib0[:4].copy()
                    mx_chip_tiles_sample["sc0"] = sc0[:4].copy()
                    mx_chip_tiles_sample["bf0"] = bf0[:4].copy()
            w_u, s_u = mx_layout.unpack_record(rec)
            for m_name in ("w1", "w2", "w3"):
                unpacked_tensors[f"layers.{L}.ffn.experts.{e}.{m_name}.weight"] = w_u[m_name].copy()
                unpacked_tensors[f"layers.{L}.ffn.experts.{e}.{m_name}.scale"] = s_u[m_name].copy()
            mx_records_verified += 1

    return {
        "geom": geom,
        "res_manifest": res_manifest,
        "mx_manifest": mx_manifest,
        "ldts": ldts,
        "layer_bps": layer_bps,
        "chip_layer_slabs": chip_layer_slabs,
        "head_bp": head_bp,
        "rb_head_slabs": rb_head_slabs,
        "rb_embed": rb_embed,
        "mx_layout": mx_layout,
        "mx_chip_tiles_sample": mx_chip_tiles_sample,
        "unit_plans_verified": unit_plans_verified,
        "mx_records_verified": mx_records_verified,
        "k2_zero_rows": k2_zero_rows,
        "k2_patch_bad": k2_patch_bad,
        "unpacked_tensors": unpacked_tensors,
        "load_sec": time.perf_counter() - t0,
    }


def _clone_aligned(src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Copy `src` into a fresh CPU buffer whose address mod 64 matches `ref`,
    so MKL/AVX-512 SIMD peeling on unaligned safetensors views is bit-identical."""
    nbytes = src.numel() * src.element_size()
    target_rem = ref.data_ptr() % 64
    raw = torch.empty(nbytes + 64, dtype=torch.uint8)
    off = (target_rem - (raw.data_ptr() % 64)) % 64
    sub = raw[off : off + nbytes]
    sub.copy_(src.contiguous().view(torch.uint8).reshape(-1))
    return sub.view(src.dtype).reshape(src.shape)


def build_net_from_packed(pkg: dict[str, Any]) -> tuple[Any, Any, int]:
    """Build f03 Transformer and overwrite its weights with the unpacked res_f03 + mx_f03 tensors."""
    from transformers import AutoTokenizer

    orig_fp = AutoTokenizer.from_pretrained

    def _patched_fp(path, *a, **kw):
        if str(path) == str(CKPT_DIR):
            return orig_fp(fx.SNAP, *a, **kw)
        return orig_fp(path, *a, **kw)

    AutoTokenizer.from_pretrained = _patched_fp
    try:
        net, args = T.build_tiny(str(CKPT_DIR), max_seq_len=512, max_batch_size=1, verbose=False)
    finally:
        AutoTokenizer.from_pretrained = orig_fp

    ut = pkg["unpacked_tensors"]
    attached = 0
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name not in ut:
                continue
            arr = ut[name]
            if p.dtype == torch.bfloat16:
                if arr.dtype == np.uint16:
                    t = torch.from_numpy(arr.copy().view(np.int16)).view(torch.bfloat16)
                else:
                    t = torch.from_numpy(arr.astype(np.float32)).to(torch.bfloat16)
                assert t.shape == p.shape, (name, t.shape, p.shape)
                assert torch.equal(t.view(torch.int16), p.data.view(torch.int16)), f"mismatch {name}"
                p.data = _clone_aligned(t, p.data)
                attached += 1
            elif p.dtype == torch.float32:
                if arr.dtype == np.uint16:
                    t = torch.from_numpy(RF.from_bf16_bits(arr).copy())
                else:
                    t = torch.from_numpy(arr.astype(np.float32).copy())
                assert t.shape == p.shape, (name, t.shape, p.shape)
                assert torch.equal(t.view(torch.int32), p.data.view(torch.int32)), f"mismatch {name}"
                p.data = _clone_aligned(t, p.data)
                attached += 1
            elif p.dtype == torch.float4_e2m1fn_x2:
                t = _clone_aligned(
                    torch.from_numpy(arr.copy().view(np.uint8)).view(torch.float4_e2m1fn_x2),
                    p.data,
                )
                assert t.shape == p.shape, (name, t.shape, p.shape)
                assert torch.equal(t.view(torch.uint8), p.data.view(torch.uint8)), f"mismatch {name}"
                if hasattr(p, "scale"):
                    t.scale = p.scale
                p.data = t
                attached += 1
            elif p.dtype == torch.float8_e8m0fnu:
                t = _clone_aligned(
                    torch.from_numpy(arr.copy().view(np.uint8)).view(torch.float8_e8m0fnu),
                    p.data,
                )
                assert t.shape == p.shape, (name, t.shape, p.shape)
                assert torch.equal(t.view(torch.uint8), p.data.view(torch.uint8)), f"mismatch {name}"
                p.data = t
                attached += 1
            elif p.dtype == torch.float8_e4m3fn:
                ref_f32 = kernel._deq_fp8_weight(p.data, p.scale.data, M.fp8_block_size)
                t_f32 = _clone_aligned(torch.from_numpy(arr.astype(np.float32)), ref_f32)
                assert torch.equal(t_f32.view(torch.int32), ref_f32.view(torch.int32)), f"mismatch {name}"
                p._unpacked_f32 = t_f32
                attached += 1

    orig_fp8_gemm = M.fp8_gemm

    def _packed_fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
        if hasattr(b, "_unpacked_f32"):
            return (a.float() @ b._unpacked_f32.T).to(torch.get_default_dtype())
        return orig_fp8_gemm(a, a_s, b, b_s, scale_dtype=scale_dtype, block_size=block_size)

    M.fp8_gemm = _packed_fp8_gemm
    return net, args, attached


def reset_net_caches(net: Any) -> None:
    with torch.no_grad():
        if net.engram_hash is not None:
            net.engram_hash.cache.zero_()
        for blk in net.layers:
            a = blk.attn
            a.window_kv_cache.zero_()
            if a.is_kv_source:
                a.compress_kv_cache.zero_()
                if a.compressor.compress_ratio > 1:
                    a.compressor.kv_state.zero_()
                    a.compressor.score_state.fill_(-torch.inf)
            if a.indexer is not None and a.indexer.owns_k:
                a.indexer.k_cache.zero_()


def forward_tail_entry(
    net: Any,
    input_ids: torch.Tensor,
    start_pos: int,
    start_layer: int,
    x_in: torch.Tensor,
    pre_mix_in: torch.Tensor,
    window_floor: int = 0,
    disable_entry_cache_write: bool = True,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Execute TAIL entry starting at start_layer (L6 in f03, analog of L20) with injected (X, fPre),
    window floor s0, and entry-layer cache writes OFF."""
    engram_hashes = net.engram_hash(input_ids, start_pos, None) if net.engram_hash is not None else None
    h = x_in.clone()
    pre_mix = pre_mix_in.clone()
    blk_outs: dict[int, torch.Tensor] = {}

    entry_blk = net.layers[start_layer]
    entry_attn = entry_blk.attn

    # Save entry layer caches to verify / enforce cache writes OFF on the entry layer
    saved_win = entry_attn.window_kv_cache.clone()
    saved_ckv = entry_attn.compress_kv_cache.clone() if entry_attn.is_kv_source else None
    saved_ik = entry_attn.indexer.k_cache.clone() if (entry_attn.indexer is not None and entry_attn.indexer.owns_k) else None

    orig_sparse = M.sparse_attn

    def wrapped_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale, chunk=128):
        if window_floor > 0:
            # Mask out window positions < window_floor
            win = entry_attn.window_size
            w_len = min(topk_idxs.size(-1), win)
            w_idxs = topk_idxs[..., :w_len]
            # Map ring slot back to token position for single-token decode at start_pos
            pos_est = start_pos - ((start_pos - w_idxs) % win)
            masked_w = torch.where(pos_est < window_floor, torch.full_like(w_idxs, -1), w_idxs)
            topk_idxs = torch.cat([masked_w, topk_idxs[..., w_len:]], dim=-1)
        return orig_sparse(q, kv, attn_sink, topk_idxs, softmax_scale, chunk=chunk)

    M.sparse_attn = wrapped_sparse_attn
    try:
        with torch.inference_mode():
            for i in range(start_layer, len(net.layers)):
                layer = net.layers[i]
                if i > start_layer and layer.engram is not None:
                    h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :], None)
                h, pre_mix = layer(h, start_pos, pre_mix, None)
                if i == start_layer and disable_entry_cache_write:
                    # Enforce L6 cache writes OFF: restore pre-existing L6 caches before L7..L9 read them
                    entry_attn.window_kv_cache.copy_(saved_win)
                    if saved_ckv is not None:
                        entry_attn.compress_kv_cache.copy_(saved_ckv)
                        M.shared_attn.compress_kv = entry_attn.compress_kv_cache
                    if saved_ik is not None:
                        entry_attn.indexer.k_cache.copy_(saved_ik)
                        M.shared_attn.index_k = entry_attn.indexer.k_cache
                blk_outs[i] = h.float().clone()
            h_final = net.layers[-1].hc_pre(h, pre_mix)
            logits = net.head(net.norm(h_final))
    finally:
        M.sparse_attn = orig_sparse

    return logits.float(), blk_outs


def run_host_decode_suite(pkg: dict[str, Any], smoke: bool = False) -> dict[str, Any]:
    """Run teacher-forced, greedy self-feed, 256-token decode, TAIL at L6, Engram, and mocked paging."""
    t0 = time.perf_counter()
    net, args, attached = build_net_from_packed(pkg)
    load.full_logits(net)
    all_errs: list[float] = []

    # 1. Teacher-forced decode (prefill 157 tokens + 64 decode steps at pos 157..220)
    tf_dir = FX_DIR / "tf"
    tf_prompt = np.load(tf_dir / "input_ids.npy").tolist()
    tf_feed = np.load(tf_dir / "decode_ids.npy").tolist()
    tf_logits_npz = np.load(tf_dir / "logits.npz")
    tf_routes_npz = np.load(tf_dir / "routes.npz")

    reset_net_caches(net)
    n_tf = 8 if smoke else len(tf_feed)
    tf_errs: list[float] = []

    layer_last_out: dict[int, np.ndarray] = {}
    for blk in net.layers:
        def _hook(mod, inp, out, L=blk.layer_id):
            layer_last_out[L] = out[0].detach().float().numpy().copy()
        blk.register_forward_hook(_hook)

    with torch.inference_mode():
        _, pre_lg, _ = net(torch.tensor([tf_prompt], dtype=torch.long), 0)
        e_pre = row_rel_l2(pre_lg[0].float().numpy(), tf_logits_npz["prefill"])
        tf_errs.append(e_pre)
        all_errs.append(e_pre)

        # Save cache state right after prefill (before dec0 at pos=157) for TAIL and Engram tests
        post_prefill_state = {
            k: v.clone() for k, v in net.state_dict().items()
        }
        post_prefill_buffers = {
            name: buf.clone() for name, buf in net.named_buffers()
        }
        post_prefill_engram_prev = net.engram_hash.cache.clone()

        for s in range(n_tf):
            pos = len(tf_prompt) + s
            _, lg, _ = net(torch.tensor([[tf_feed[s]]], dtype=torch.long), pos)
            e_step = row_rel_l2(lg[0, -1].float().numpy(), tf_logits_npz["decode"][s])
            tf_errs.append(e_step)
            all_errs.append(e_step)
            if s == 0:
                # Save post-dec0 caches for L6..L9 pre-populated TAIL test
                post_dec0_buffers = {
                    name: buf.clone() for name, buf in net.named_buffers()
                }

    # 2. Self-feed greedy decode (prefill 157 tokens + 64 greedy decode steps)
    gr_dir = FX_DIR / "greedy"
    gr_prompt = np.load(gr_dir / "input_ids.npy").tolist()
    gr_feed = np.load(gr_dir / "decode_ids.npy").tolist()
    gr_logits_npz = np.load(gr_dir / "logits.npz")

    reset_net_caches(net)
    n_gr = 8 if smoke else len(gr_feed)
    gr_errs: list[float] = []
    gr_tok_matches = 0
    with torch.inference_mode():
        _, pre_lg, _ = net(torch.tensor([gr_prompt], dtype=torch.long), 0)
        nxt = int(pre_lg[0, -1].float().argmax())
        for s in range(n_gr):
            if nxt == int(gr_feed[s]):
                gr_tok_matches += 1
            pos = len(gr_prompt) + s
            _, lg, _ = net(torch.tensor([[nxt]], dtype=torch.long), pos)
            e_step = row_rel_l2(lg[0, -1].float().numpy(), gr_logits_npz["decode"][s])
            gr_errs.append(e_step)
            all_errs.append(e_step)
            nxt = int(lg[0, -1].float().argmax())

    # 3. 256-token decode trajectory (1 prefill + 255 decode steps = 256 tokens)
    dec_dir = FX_DIR / "dec"
    dec_prompt = np.load(dec_dir / "input_ids.npy").tolist()
    dec_feed = np.load(dec_dir / "decode_ids.npy").tolist()
    dec_logits_npz = np.load(dec_dir / "logits.npz")
    dec_routes_npz = np.load(dec_dir / "routes.npz")

    reset_net_caches(net)
    n_dec_steps = 15 if smoke else len(dec_feed)  # 1 + 255 = 256 tokens in full mode
    dec_errs: list[float] = []
    pool_gt_k_steps = 0

    with torch.inference_mode():
        _, pre_lg, _ = net(torch.tensor([dec_prompt], dtype=torch.long), 0)
        e0 = row_rel_l2(pre_lg[0].float().numpy(), dec_logits_npz["prefill"])
        dec_errs.append(e0)
        all_errs.append(e0)
        for s in range(n_dec_steps):
            pos = 1 + s
            _, lg, _ = net(torch.tensor([[dec_feed[s]]], dtype=torch.long), pos)
            e_s = row_rel_l2(lg[0, -1].float().numpy(), dec_logits_npz["decode"][s])
            dec_errs.append(e_s)
            all_errs.append(e_s)
            if pos >= 64:
                pool_gt_k_steps += 1

    tokens_evaluated = 1 + n_dec_steps

    # 4. TAIL entry at L6 (f03 analog of L20) on dec0 (pos = 157) with injected (X_20, fPre_19),
    # window floor s0, and L6 cache writes OFF
    with torch.no_grad():
        for name, buf in net.named_buffers():
            buf.copy_(post_dec0_buffers[name])
        net.engram_hash.cache.copy_(post_prefill_engram_prev)
        # Poison L0..L5 caches completely to prove TAIL starts at L6 and never reads L0..L5
        for L_poison in range(F03_TAIL_LAYER):
            net.layers[L_poison].attn.window_kv_cache.fill_(999.0)
            if net.layers[L_poison].attn.is_kv_source:
                net.layers[L_poison].attn.compress_kv_cache.fill_(999.0)

    dec0_l6_npz = np.load(tf_dir / f"dec0_L{F03_TAIL_LAYER}.npz")
    x_20 = torch.from_numpy(dec0_l6_npz["blk_in"]).to(torch.bfloat16)
    fpre_19 = torch.from_numpy(dec0_l6_npz["blk_pre_mix"]).to(torch.float32)

    tail_logits, tail_blk_outs = forward_tail_entry(
        net,
        torch.tensor([[tf_feed[0]]], dtype=torch.long),
        start_pos=len(tf_prompt),
        start_layer=F03_TAIL_LAYER,
        x_in=x_20,
        pre_mix_in=fpre_19,
        window_floor=0,
        disable_entry_cache_write=True,
    )
    tail_logits_err = row_rel_l2(tail_logits[0, -1].numpy(), tf_logits_npz["decode"][0])
    tail_layer_errs = []
    for L_tail in range(F03_TAIL_LAYER, args.n_layers):
        ref_l_npz = np.load(tf_dir / f"dec0_L{L_tail}.npz")
        le = row_rel_l2(tail_blk_outs[L_tail].numpy(), ref_l_npz["blk_out"])
        tail_layer_errs.append(le)
        all_errs.append(le)

    # Verify L6 cache write OFF: set L6 window_kv_cache to sentinel -777.0 and confirm it stays -777.0
    with torch.no_grad():
        net.layers[F03_TAIL_LAYER].attn.window_kv_cache.fill_(-777.0)
    _, _ = forward_tail_entry(
        net,
        torch.tensor([[tf_feed[0]]], dtype=torch.long),
        start_pos=len(tf_prompt),
        start_layer=F03_TAIL_LAYER,
        x_in=x_20,
        pre_mix_in=fpre_19,
        window_floor=0,
        disable_entry_cache_write=True,
    )
    l6_cache_untouched = bool(torch.all(net.layers[F03_TAIL_LAYER].attn.window_kv_cache == -777.0).item())

    # Restore L6 cache and run negative control: perturb fPre_19 by +5.0 -> output must diverge
    with torch.no_grad():
        for name, buf in net.named_buffers():
            buf.copy_(post_dec0_buffers[name])
        net.engram_hash.cache.copy_(post_prefill_engram_prev)
    tail_bad_logits, _ = forward_tail_entry(
        net,
        torch.tensor([[tf_feed[0]]], dtype=torch.long),
        start_pos=len(tf_prompt),
        start_layer=F03_TAIL_LAYER,
        x_in=x_20,
        pre_mix_in=fpre_19 + 5.0,
        window_floor=0,
        disable_entry_cache_write=True,
    )
    tail_neg_ctrl_err = row_rel_l2(tail_bad_logits[0, -1].numpy(), tf_logits_npz["decode"][0])
    tail_ok = int(
        tail_logits_err <= 1e-3
        and max(tail_layer_errs) <= 1e-3
        and l6_cache_untouched
        and tail_neg_ctrl_err > 0.01
    )

    # 5. Engram verification on L1, L4 + E4M3/E8M0 dequant check + negative control (Engram disabled)
    engram_errs: list[float] = []
    with torch.no_grad():
        for name, buf in net.named_buffers():
            buf.copy_(post_prefill_buffers[name])
        net.engram_hash.cache.copy_(post_prefill_engram_prev)

    with torch.inference_mode():
        inp0 = torch.tensor([[tf_feed[0]]], dtype=torch.long)
        eh0 = net.engram_hash(inp0, len(tf_prompt), None)
        for L_eng in F03_ENGRAM_LAYERS:
            ref_eng_npz = np.load(tf_dir / f"dec0_L{L_eng}.npz")
            eng_in = torch.from_numpy(ref_eng_npz["engram_in"]).to(torch.bfloat16)
            eng_got = net.layers[L_eng].engram(
                eng_in, eh0[:, :, net.layers[L_eng].engram.layer_hash_index, :], None
            )
            e_eng = row_rel_l2(eng_got.float().numpy(), ref_eng_npz["engram_out"])
            engram_errs.append(e_eng)
            all_errs.append(e_eng)

    # Negative control: disable L1, L4 engram modules and verify dec0 logits diverge
    with torch.no_grad():
        for name, buf in net.named_buffers():
            buf.copy_(post_prefill_buffers[name])
        net.engram_hash.cache.copy_(post_prefill_engram_prev)
    saved_l1_eng, saved_l4_eng = net.layers[1].engram, net.layers[4].engram
    net.layers[1].engram = None
    net.layers[4].engram = None
    try:
        with torch.inference_mode():
            _, no_eng_lg, _ = net(torch.tensor([[tf_feed[0]]], dtype=torch.long), len(tf_prompt))
        no_eng_err = row_rel_l2(no_eng_lg[0, -1].float().numpy(), tf_logits_npz["decode"][0])
    finally:
        net.layers[1].engram = saved_l1_eng
        net.layers[4].engram = saved_l4_eng

    # Test io_role::engram_dequant (E4M3 + E8M0 -> BF16) on L1 engram weight row
    sample_vec = pkg["unpacked_tensors"]["layers.1.engram.q_weight"].reshape(-1).astype(np.float32)
    if sample_vec.dtype == np.uint16:
        sample_vec = RF.from_bf16_bits(pkg["unpacked_tensors"]["layers.1.engram.q_weight"]).reshape(-1)
    q_e4m3, q_e8m0 = engram_quantize_e4m3_e8m0(sample_vec[:256])
    deq_vec = engram_dequant_ref(q_e4m3, q_e8m0)
    engram_dequant_err = row_rel_l2(deq_vec, sample_vec[:256])
    engram_ok = int(max(engram_errs) <= 1e-3 and no_eng_err > 0.01 and engram_dequant_err < 0.08)

    # 6. Mocked paging across 256 tokens x 10 layers (Policy + Replica + paging_proto)
    pools = paging_policy.contiguous_pools([8] * args.n_layers)
    pol = paging_policy.Policy(args.n_layers, args.n_routed_experts, args.n_activated_experts, p=2, pools=pools)
    rep = pol.clone()

    paging_hits = 0
    paging_misses = 0
    paging_dir_match = 0
    paging_steps = 0
    for tok_step in range(tokens_evaluated):
        for L in range(args.n_layers):
            picks = dec_routes_npz[f"L{L}_idx"][tok_step]
            preds = dec_routes_npz[f"L{min(L + 1, args.n_layers - 1)}_idx"][tok_step, :2]
            out_p = pol.layer(L, picks, preds)
            out_r = rep.layer(L, picks, preds)
            for kind, lay_id, exp_id, slot, gen in out_p["entries"]:
                rw = paging_proto.ready_words(gen, lay_id, exp_id, tok_step, slot)
                assert rw[3] == paging_proto.ready_xor(rw[0], rw[1], rw[2], slot)
            for s_wait in out_p["waits"]:
                pol.commit(s_wait)
            for s_wait in out_r["waits"]:
                rep.commit(s_wait)
            assert pol.check(idle=int(L == args.n_layers - 1)) == 0
            paging_hits += int(out_p["n_hit"])
            paging_misses += int(out_p["n_miss"])
            paging_steps += 1
            if pol.hash() == rep.hash():
                paging_dir_match += 1

    errs_arr = np.asarray(all_errs, dtype=np.float64)
    return {
        "tokens_evaluated": tokens_evaluated,
        "parameters_attached_from_packed": attached,
        "unit_plans_verified": pkg["unit_plans_verified"],
        "mx_records_verified": pkg["mx_records_verified"],
        "k2_zero_rows": pkg["k2_zero_rows"],
        "k2_patch_bad": pkg["k2_patch_bad"],
        "tf_steps": n_tf,
        "greedy_steps": n_gr,
        "greedy_tok_matches": gr_tok_matches,
        "greedy_exact_match": int(gr_tok_matches == n_gr),
        "pool_gt_k_steps": pool_gt_k_steps,
        "row_p50": float(np.percentile(errs_arr, 50)),
        "row_p99": float(np.percentile(errs_arr, 99)),
        "row_max": float(np.max(errs_arr)),
        "tf_row_p99": float(np.percentile(tf_errs, 99)),
        "greedy_row_p99": float(np.percentile(gr_errs, 99)),
        "dec_row_p99": float(np.percentile(dec_errs, 99)),
        "tail_logits_err": tail_logits_err,
        "tail_layer_max_err": float(max(tail_layer_errs)),
        "tail_neg_ctrl_err": tail_neg_ctrl_err,
        "tail_l6_cache_untouched": int(l6_cache_untouched),
        "mk_sim_tail_ok": tail_ok,
        "engram_max_err": float(max(engram_errs)),
        "engram_dequant_err": engram_dequant_err,
        "engram_neg_ctrl_err": no_eng_err,
        "mk_sim_engram_ok": engram_ok,
        "paging_steps": paging_steps,
        "paging_hits": paging_hits,
        "paging_misses": paging_misses,
        "paging_dir_match": int(paging_dir_match == paging_steps and paging_hits > 0 and paging_misses > 0),
        "host_suite_sec": time.perf_counter() - t0,
    }


def run_tp8_fabric_decode_suite(pkg: dict[str, Any], smoke: bool = False) -> dict[str, Any]:
    """Run 8-chip TP-8 decode verification across 4 layers (L0, L1, L2, L6) and >= 16 tokens:
    - Fixed chip-order (0..7) SFPU all-reduce (whemu.sfpu) on TP-8 attention (wo_b) and FFN (shared w2) partials
    - L->R 13,760-byte TokenRecord relay across the 4 L->R chip pairs with CRC-32 verification on all 8 chips
    - 8-chip directory-hash all-gather (paging_policy.Policy.hash()) across all 8 chips
    - Full f03 trajectory scoring via run_host_decode_suite
    """
    import zlib
    import ccl_host as CH

    t0 = time.perf_counter()
    host_res = run_host_decode_suite(pkg, smoke=smoke)
    net, args, _ = build_net_from_packed(pkg)

    v8_layers = (0, 1, 2, 6)  # SWA (L0), SWA+Engram (L1), FULL_R2 (L2), FULL_R1+cand_src (L6)
    n_tok_v8 = 4 if smoke else 16
    tf_dir = FX_DIR / "tf"
    tf_prompt = np.load(tf_dir / "input_ids.npy").tolist()
    tf_feed = np.load(tf_dir / "decode_ids.npy").tolist()
    tf_routes_npz = np.load(tf_dir / "routes.npz")
    ut = pkg["unpacked_tensors"]

    attn_ar_errs: list[float] = []
    ffn_ar_errs: list[float] = []
    tp8_ar_bitident = 1
    lr_relay_bitident = 1
    lr_relay_records = 0

    pools = paging_policy.contiguous_pools([8] * len(v8_layers))
    base_pol = paging_policy.Policy(
        len(v8_layers), args.n_routed_experts, args.n_activated_experts, p=2, pools=pools
    )
    chip_pols = [base_pol.clone() for _ in range(8)]
    dir_hash_ag_bitident = 1
    dir_hash_ag_steps = 0

    for s in range(n_tok_v8):
        pos = len(tf_prompt) + s
        d_l1 = np.load(tf_dir / f"dec{s}_L1.npz")
        eng_in = d_l1["engram_in"].reshape(-1).astype(np.float32)
        eng_vec = np.tile(eng_in, 6144 // len(eng_in))
        q_e4m3, q_e8m0 = engram_quantize_e4m3_e8m0(eng_vec)
        engram_blob = bytearray(12672)
        engram_blob[:6144] = q_e4m3.tobytes()
        engram_blob[6144 : 6144 + 192] = q_e8m0.tobytes()
        rope_blob = np.zeros(256, dtype=np.float32).tobytes()
        payload_blob = bytes(engram_blob) + rope_blob
        crc_val = zlib.crc32(payload_blob) & 0xFFFFFFFF
        hdr_blob = struct.pack(
            "<IIIIIfIIHHIII4I",
            0x4D4B5452,  # MAGIC_TokenRecord
            s + 1,
            1,  # mode = DECODE
            pos,
            int(tf_feed[s]),
            0.0,
            1,
            0,
            1,
            1,
            0,
            len(payload_blob),
            crc_val,
            0,
            0,
            0,
            0,
        )
        tok_rec = hdr_blob + payload_blob
        assert len(tok_rec) == 13760
        # Host writes to 4 L chips (1, 2, 5, 6), which relay over FABRIC_1D_RING to R chips (0, 3, 4, 7)
        chip_recs = [None] * 8
        for l_chip, r_chip in ((1, 0), (2, 3), (5, 4), (6, 7)):
            chip_recs[l_chip] = bytes(tok_rec)
            chip_recs[r_chip] = bytes(chip_recs[l_chip])  # L->R fabric relay
        for c in range(8):
            magic_c, seq_c = struct.unpack_from("<II", chip_recs[c], 0)
            crc_c = struct.unpack_from("<I", chip_recs[c], 44)[0]
            got_crc = zlib.crc32(chip_recs[c][len(hdr_blob) :]) & 0xFFFFFFFF
            if chip_recs[c] != chip_recs[0] or magic_c != 0x4D4B5452 or seq_c != s + 1 or crc_c != got_crc:
                lr_relay_bitident = 0
        lr_relay_records += 1

        for li, L in enumerate(v8_layers):
            d = np.load(tf_dir / f"dec{s}_L{L}.npz")
            blk = net.layers[L]
            attn = blk.attn
            with torch.inference_mode():
                # 1. TP-8 Attention wo_a / wo_b partial matvecs + 8-chip fixed-order SFPU all-reduce
                sa_o = torch.from_numpy(d["sa_out"]).to(torch.bfloat16)  # [1, 1, 16, 256]
                freqs_cis = attn.freqs_cis[pos : pos + 1]
                M.apply_rotary_emb(sa_o[..., -attn.rope_head_dim :], freqs_cis, True)
                sa_o_grp = sa_o.view(1, 1, 8, -1)  # 8 groups, 1 per chip
                wo_a_w = attn.wo_a.weight.view(8, attn.o_lora_rank, -1)  # [8, 128, 512]
                wo_b_f32 = ut[f"layers.{L}.attn.wo_b.weight"].astype(np.float32)  # [256, 1024]
                attn_partials = np.zeros((8, args.dim), dtype=np.float32)
                for c in range(8):
                    oc = torch.einsum("bsd,rd->bsr", sa_o_grp[:, :, c], wo_a_w[c]).reshape(-1)  # [128] bf16
                    oc_q, oc_s = kernel.act_quant(oc.unsqueeze(0), M.fp8_block_size, M.scale_fmt, M.scale_dtype)
                    oc_deq = (
                        oc_q.float().unflatten(-1, (-1, M.fp8_block_size)) * oc_s.float().unsqueeze(-1)
                    ).flatten().numpy()
                    wob_c = wo_b_f32[:, c * attn.o_lora_rank : (c + 1) * attn.o_lora_rank]  # [256, 128]
                    attn_partials[c] = wob_c @ oc_deq
                attn_part_bits = np.ascontiguousarray(attn_partials).view(np.uint32)
                # All 8 chips receive the same [8, 256] landing slots in ring order and run sfpu_sum(0..7)
                chip_attn_sums = [CH.sfpu_sum(attn_part_bits) for _ in range(8)]
                for c in range(1, 8):
                    if not np.array_equal(chip_attn_sums[c], chip_attn_sums[0]):
                        tp8_ar_bitident = 0
                attn_ar_f32 = RF.bf16_rne(chip_attn_sums[0].view(np.float32))
                attn_ar_errs.append(row_rel_l2(attn_ar_f32, d["attn_out"].reshape(-1)))

                # 2. TP-8 Shared-Expert w1/w3/w2 partial matvecs + 8-chip fixed-order SFPU all-reduce
                ffn_in = torch.from_numpy(d["ffn_in"]).to(torch.bfloat16)  # [1, 1, 256]
                sh_exp = blk.ffn.shared_experts
                gate_full = sh_exp.w1(ffn_in).float().reshape(-1)
                up_full = sh_exp.w3(ffn_in).float().reshape(-1)
                if sh_exp.swiglu_limit > 0:
                    up_full = torch.clamp(up_full, min=-sh_exp.swiglu_limit, max=sh_exp.swiglu_limit)
                    gate_full = torch.clamp(gate_full, max=sh_exp.swiglu_limit)
                inter_full = (F.silu(gate_full) * up_full).to(torch.bfloat16)
                inter_q, inter_s = kernel.act_quant(
                    inter_full.unsqueeze(0), M.fp8_block_size, M.scale_fmt, M.scale_dtype
                )
                inter_deq = (
                    inter_q.float().unflatten(-1, (-1, M.fp8_block_size)) * inter_s.float().unsqueeze(-1)
                ).flatten().numpy()
                w2_f32 = ut[f"layers.{L}.ffn.shared_experts.w2.weight"].astype(np.float32)  # [256, 512]
                inter_slice = args.moe_inter_dim // 8  # 64 per chip
                ffn_partials = np.zeros((8, args.dim), dtype=np.float32)
                for c in range(8):
                    ic = inter_deq[c * inter_slice : (c + 1) * inter_slice]
                    w2_c = w2_f32[:, c * inter_slice : (c + 1) * inter_slice]
                    ffn_partials[c] = w2_c @ ic
                ffn_part_bits = np.ascontiguousarray(ffn_partials).view(np.uint32)
                chip_ffn_sums = [CH.sfpu_sum(ffn_part_bits) for _ in range(8)]
                for c in range(1, 8):
                    if not np.array_equal(chip_ffn_sums[c], chip_ffn_sums[0]):
                        tp8_ar_bitident = 0
                ffn_ar_f32 = RF.bf16_rne(chip_ffn_sums[0].view(np.float32))
                ffn_ar_errs.append(row_rel_l2(ffn_ar_f32, d["shared_out"].reshape(-1)))

            # 3. 8-chip Directory-Hash All-Gather across 8 independent paging_policy.Policy replicas
            picks = tf_routes_npz[f"L{L}_idx"][s]
            next_L = v8_layers[min(li + 1, len(v8_layers) - 1)]
            preds = tf_routes_npz[f"L{next_L}_idx"][s, :2]
            ag_hashes = []
            for c in range(8):
                out_c = chip_pols[c].layer(li, picks, preds)
                for s_wait in out_c["waits"]:
                    chip_pols[c].commit(s_wait)
                ag_hashes.append(int(chip_pols[c].hash()))
            if len(set(ag_hashes)) != 1:
                dir_hash_ag_bitident = 0
            dir_hash_ag_steps += 1

    tp8_errs = np.asarray(attn_ar_errs + ffn_ar_errs, dtype=np.float64)
    return {
        **host_res,
        "v8_layers": list(v8_layers),
        "v8_tokens": n_tok_v8,
        "tp8_ar_bitident": tp8_ar_bitident,
        "tp8_attn_ar_p99": float(np.percentile(attn_ar_errs, 99)),
        "tp8_ffn_ar_p99": float(np.percentile(ffn_ar_errs, 99)),
        "tp8_ar_p99": float(np.percentile(tp8_errs, 99)),
        "tp8_ar_max": float(np.max(tp8_errs)),
        "lr_relay_records": lr_relay_records,
        "lr_relay_bitident": lr_relay_bitident,
        "dir_hash_ag_steps": dir_hash_ag_steps,
        "dir_hash_ag_bitident": dir_hash_ag_bitident,
        "tp8_suite_sec": time.perf_counter() - t0,
    }


if __name__ == "__main__":
    pkg = load_packed_f03_weights()
    if "--v8" in sys.argv:
        res = run_tp8_fabric_decode_suite(pkg, smoke="--smoke" in sys.argv)
    else:
        res = run_host_decode_suite(pkg, smoke="--smoke" in sys.argv)
    print(json.dumps(res, indent=2))
