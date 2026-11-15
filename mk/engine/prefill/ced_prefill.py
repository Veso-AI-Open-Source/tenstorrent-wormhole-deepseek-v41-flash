"""Swift Maximum-Context Layer-Major Streamed CED Prefill + Persistent Prefix KV Driver.

Drives Tenstorrent 8-chip Wormhole (`1x8` ring) `dsv41/tt/model.py` (`Model`) with:
  1. Zero-cost Live On-Device Continuation when `model.ids[:model.pos]` already matches a prefix
     of the incoming prompt (works for both stateful `reset=False` and stateless OpenAI `reset=True`).
  2. Persistent 2-Tier Prefix KV Cache (`PrefixKVCache`, RAM + NVMe, `bf16` or `fp4_890b` 890 B/tok)
     matching the longest 128-token-aligned prefix `P` across multi-turn sessions (even when `<think>`
     blocks are stripped on subsequent turns).
  3. True Layer-Major Streamed Causal Encoder-Decoder (CED) fast prefill (DSV41_PLAN.md Sections D2 & D4):
       - Encoder layers `0..19` + `L20` (`kv_only=True`) run ONLY on uncached tokens `P .. M` in
         **Layer-Major order** (`for L in 0..19`: causal attention + route across passes `0..K-1`, then
         ONE shared `ExpertPool` sweep across all `K` passes — `O(1)` single expert load per layer even
         at 32K–36K+ context, keeping all `x_list[0..K-1]` 100% on Wormhole DRAM with zero D2H/H2D!).
       - Decoder layers `20..39` run ONLY on the 128-aligned bounded SWA tail `t0 .. M` (`128..254` tokens,
         `kv_ready=True`), split at `p_full = (M // 128) * 128` when `t0 < p_full < M` so EVERY prompt
         `> 128` tokens captures a full 40-ring (`has_full_rings=True`) checkpoint within `<= 128` tokens
         of the prompt end.
       - 8-thread background `.tensorbin` page-cache lookahead warmer overlaps NVMe reads with Wormhole
         compute + PCIe H2D, while bypassing `store.live` (`max_live=8192`) so host RAM stays 100% free
         for the Linux page cache (zero swap pressure alongside `mlock`ed `/dev/shm/mk41/mx`).
"""
from __future__ import annotations

import concurrent.futures
import gc
import os
import sys
import threading
import time
from typing import Any

import numpy as np

from mk.engine.longctx.prefix_kv import (
    BLOCK_TOKENS,
    CKV_DIM,
    IK_DIM,
    KV_SOURCE_LAYERS,
    KV_SOURCE_RATIOS,
    NATIVE_MAX_CTX,
    WIN_SIZE,
    PrefixKVCache,
    _select_longest_constant_stride_run,
    clear_s1_p32_caches_in_place,
    compute_prefix_hashes,
    ensure_dmk_kv_capacity,
    ensure_model_kv_capacity,
    reset_model_zero_keep_traces,
)

ENC_LAYERS = 20
TOTAL_LAYERS = 40
NEXP = 384
TOPK = 6
LIMIT = 10.0


class _AsyncExpertChunkWarmer:
    """8-thread background `.tensorbin` page-cache warmer using zero-alloc thread-local 4 MiB buffers."""

    def __init__(self, max_workers: int = 8) -> None:
        self._max_workers = max(1, int(max_workers))
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._max_workers, thread_name_prefix="ced-nvme"
        )
        self._tls = threading.local()

    def _read_files(self, paths: list[str]) -> int:
        buf = getattr(self._tls, "buf", None)
        if buf is None:
            buf = bytearray(4 << 20)
            self._tls.buf = buf
            self._tls.mv = memoryview(buf)
        mv = self._tls.mv
        tot = 0
        for p in paths:
            try:
                with open(p, "rb", buffering=0) as fp:
                    while True:
                        n = fp.readinto(mv)
                        if not n:
                            break
                        tot += n
            except OSError:
                continue
        return tot

    def warm_experts(self, experts_dir: str, layer_idx: int, expert_ids: list[int]) -> list[concurrent.futures.Future]:
        if not experts_dir or not expert_ids:
            return []
        layer_sub = os.path.join(experts_dir, f"L{layer_idx:02d}")
        if not os.path.isdir(layer_sub):
            return []
        files = [
            os.path.join(layer_sub, f"e{int(e):03d}.{pj}.tensorbin")
            for e in expert_ids
            for pj in ("w1", "w2", "w3")
        ]
        n_w = min(self._max_workers, len(files))
        return [self._pool.submit(self._read_files, files[i::n_w]) for i in range(n_w)]

    def load_experts_async(self, store: Any, layer_idx: int, expert_ids: list[int]) -> list[concurrent.futures.Future]:
        if not expert_ids:
            return []
        n_w = min(self._max_workers, len(expert_ids))

        def _load_slice(es: list[int]) -> dict[int, dict[str, Any]]:
            return {int(e): _direct_get_expert(store, layer_idx, int(e)) for e in es}

        return [self._pool.submit(_load_slice, expert_ids[i::n_w]) for i in range(n_w)]

    @staticmethod
    def collect_loaded_experts(futs: list[concurrent.futures.Future]) -> dict[int, dict[str, Any]]:
        merged: dict[int, dict[str, Any]] = {}
        for f in futs:
            merged.update(f.result())
        return merged

    def load_experts(self, store: Any, layer_idx: int, expert_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not expert_ids:
            return {}
        n_w = min(self._max_workers, len(expert_ids))
        if n_w <= 1:
            return {int(e): _direct_get_expert(store, layer_idx, int(e)) for e in expert_ids}
        return self.collect_loaded_experts(self.load_experts_async(store, layer_idx, expert_ids))


_GLOBAL_WARMER: _AsyncExpertChunkWarmer | None = None
_WARMER_LOCK = threading.Lock()


def _get_warmer() -> _AsyncExpertChunkWarmer:
    global _GLOBAL_WARMER
    if _GLOBAL_WARMER is None:
        with _WARMER_LOCK:
            if _GLOBAL_WARMER is None:
                n_w = int(os.environ.get("OVERHANG_PREFETCH_THREADS", "8"))
                _GLOBAL_WARMER = _AsyncExpertChunkWarmer(max_workers=n_w)
    return _GLOBAL_WARMER


def _wait_futs(futs: list[concurrent.futures.Future] | None) -> None:
    if not futs:
        return
    for f in futs:
        try:
            f.result()
        except Exception:
            pass


def _direct_get_expert(store: Any, layer_idx: int, e: int) -> dict[str, Any]:
    """Load `(layer_idx, e)` `.tensorbin`s without retaining them in `store.live` (`max_live=8192` would pin
    up to 280 GB of C++ HostBuffers across 20 layers). Each tensor is unmapped immediately after H2D copy."""
    if hasattr(store, "_ensure_packed"):
        import ttnn

        d = store._ensure_packed(layer_idx, int(e))
        return {pj: ttnn.load_tensor(f"{d}/e{int(e):03d}.{pj}.tensorbin") for pj in ("w1", "w2", "w3")}
    return store.get(layer_idx, int(e))


_EVICT_POOL: concurrent.futures.ThreadPoolExecutor | None = None


def _drop_expert_file_page_cache_async(experts_dir: str, layer_idx: int, fmt: str) -> None:
    global _EVICT_POOL
    if _EVICT_POOL is None:
        with _WARMER_LOCK:
            if _EVICT_POOL is None:
                _EVICT_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ced-evict")
    _EVICT_POOL.submit(_drop_expert_file_page_cache, experts_dir, layer_idx, fmt)
def _drop_expert_file_page_cache(experts_dir: str, layer_idx: int, fmt: str) -> None:
    """Scan-resistant `POSIX_FADV_DONTNEED` helper keeping `residents_cache` + `L00..L10` pinned in RAM."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    if not os.path.isdir(experts_dir):
        return
    layer_sub = os.path.join(experts_dir, f"L{layer_idx:02d}")
    if os.path.isdir(layer_sub):
        try:
            for fn in os.listdir(layer_sub):
                if fn.endswith(".tensorbin"):
                    fpath = os.path.join(layer_sub, fn)
                    try:
                        fd = os.open(fpath, os.O_RDONLY)
                        try:
                            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                        finally:
                            os.close(fd)
                    except OSError:
                        pass
        except OSError:
            pass


def _dram_free_bytes_per_bank(dev: Any) -> int | None:
    """Query conservative free DRAM bytes per bank on Wormhole."""
    try:
        import ttnn

        mv = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
        if hasattr(mv, "total_bytes_free_per_bank"):
            free_b = max(0, int(mv.total_bytes_free_per_bank))
            largest_b = int(getattr(mv, "largest_contiguous_bytes_free_per_bank", free_b))
            return min(free_b, max(largest_b, 0) * 2) if largest_b > 0 else free_b
        alloc = int(mv.total_bytes_allocated_per_bank)
        total_per_bank = getattr(mv, "total_bytes_per_bank", 1024 * 1024 * 1024)
        return max(0, int(total_per_bank) - alloc)
    except Exception:
        return None


def _dealloc_transient_pool(pool: Any) -> None:
    if pool is None:
        return
    try:
        if hasattr(pool, "close"):
            pool.close()
            return
        import ttnn

        for sl in getattr(pool, "slot", getattr(pool, "slots", [])):
            for k in ("w1", "w3", "w2"):
                t = sl.get(k) if isinstance(sl, dict) else None
                if t is not None:
                    try:
                        ttnn.deallocate(t)
                    except Exception:
                        pass
        if hasattr(pool, "slot"):
            pool.slot.clear()
        if hasattr(pool, "where"):
            pool.where.clear()
        if hasattr(pool, "lru"):
            pool.lru.clear()
    except Exception:
        pass


def _reset_shared_in_place(sh: Any) -> Any:
    if hasattr(sh, "reset_prefill"):
        return sh.reset_prefill()
    sh.compress_kv = None
    sh.index_k = None
    sh.mask_c = None
    sh.masks = None
    sh.__dict__.pop("cache", None)
    return sh


def _persistent_kv_addrs(model: Any) -> set[int]:
    addrs: set[int] = set()
    for L in KV_SOURCE_LAYERS:
        if L < len(getattr(model, "layers", ())):
            attn = model.layers[L].attn
            for attr in ("ckv", "ckv_512", "ik"):
                t = getattr(attn, attr, None)
                if t is not None and hasattr(t, "buffer_address"):
                    try:
                        addrs.add(int(t.buffer_address()))
                    except Exception:
                        pass
    return addrs


def _dealloc_shared_pass(sh: Any, persist_addrs: set[int] | None = None) -> None:
    """Explicitly release per-pass cached mask/index/slice device tensors in `Shared` without ever touching
    persistent `attn.ckv` / `attn.ik` buffers."""
    if sh is None:
        return
    try:
        import ttnn

        protected = persist_addrs or set()
        cache = sh.__dict__.pop("cache", None)
        if isinstance(cache, dict):
            for v in cache.values():
                try:
                    if hasattr(v, "buffer_address") and int(v.buffer_address()) not in protected:
                        ttnn.deallocate(v)
                except Exception:
                    pass
        masks = getattr(sh, "masks", None)
        mask_c = getattr(sh, "mask_c", None)
        if mask_c is not None:
            is_alias = isinstance(masks, list) and any(mask_c is m for m in masks)
            if not is_alias:
                try:
                    if int(mask_c.buffer_address()) not in protected:
                        ttnn.deallocate(mask_c)
                except Exception:
                    pass
        if isinstance(masks, list):
            for m in masks:
                if m is not None:
                    try:
                        if int(m.buffer_address()) not in protected:
                            ttnn.deallocate(m)
                    except Exception:
                        pass
        for attr in ("compress_kv", "index_k"):
            t = getattr(sh, attr, None)
            if t is not None:
                try:
                    if int(t.buffer_address()) not in protected:
                        ttnn.deallocate(t)
                except Exception:
                    pass
        sh.masks = None
        sh.mask_c = None
        sh.compress_kv = None
        sh.index_k = None
    except Exception:
        pass


def _compact_shared_masks_bfp4(sh: Any, persist_addrs: set[int] | None = None) -> None:
    """Compact `0.0 / -1e9` selection masks in `sh.masks` to `bfloat4_b` (bit-exact for `0` and `-1e9`,
    cutting 32K multi-pass mask DRAM by 4x from 48 MiB/bank to 12 MiB/bank)."""
    if sh is None:
        return
    try:
        import ttnn

        protected = persist_addrs or set()
        masks = getattr(sh, "masks", None)
        mask_c = getattr(sh, "mask_c", None)
        if mask_c is not None:
            is_alias = isinstance(masks, list) and any(mask_c is m for m in masks)
            if not is_alias and int(mask_c.buffer_address()) not in protected:
                try:
                    ttnn.deallocate(mask_c)
                except Exception:
                    pass
            sh.mask_c = None
        if isinstance(masks, list):
            for i, m in enumerate(masks):
                if m is not None and m.dtype != ttnn.bfloat4_b:
                    m4 = ttnn.typecast(m, ttnn.bfloat4_b)
                    if int(m.buffer_address()) not in protected:
                        ttnn.deallocate(m)
                    masks[i] = m4
    except Exception:
        pass


def _snap_ring_u16(layer: Any) -> np.ndarray:
    import torch
    from mesh import chip

    t_bf16 = chip(layer.attn.win)[0, 0].to(torch.bfloat16).contiguous()
    return np.frombuffer(t_bf16.view(torch.uint16).numpy().tobytes(), dtype=np.uint16).reshape(WIN_SIZE, CKV_DIM).copy()


def _read_global_kv_u16(model: Any, pos: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    import torch
    import ttnn
    from mesh import chip, gather

    src_u16: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for L in KV_SOURCE_LAYERS:
        a = model.layers[L].attn
        n_c = pos // KV_SOURCE_RATIOS[L]
        ckv_dev = a.ckv if (n_c == a.nmax or n_c % 32 != 0) else a.ckv[:, :, :n_c, :]
        ik_dev = a.ik if (n_c == a.nmax or n_c % 32 != 0) else a.ik[:, :, :n_c, :]
        if n_c >= 256 and (n_c % 256) == 0 and int(ckv_dev.shape[2]) == n_c:
            ckv_p = ttnn.mesh_partition(ckv_dev, dim=2)
            ik_p = ttnn.mesh_partition(ik_dev, dim=2)
            ckv_t = gather(model.dev, ckv_p, dim=2)[0, 0, :n_c].to(torch.bfloat16).contiguous()
            ik_t = gather(model.dev, ik_p, dim=2)[0, 0, :n_c].to(torch.bfloat16).contiguous()
            ttnn.deallocate(ckv_p)
            ttnn.deallocate(ik_p)
        else:
            ckv_t = chip(ckv_dev)[0, 0, :n_c].to(torch.bfloat16).contiguous()
            ik_t = chip(ik_dev)[0, 0, :n_c].to(torch.bfloat16).contiguous()
        if ckv_dev is not a.ckv:
            ttnn.deallocate(ckv_dev)
        if ik_dev is not a.ik:
            ttnn.deallocate(ik_dev)
        ckv_arr = np.frombuffer(ckv_t.view(torch.uint16).numpy().tobytes(), dtype=np.uint16).reshape(n_c, CKV_DIM).copy()
        ik_arr = np.frombuffer(ik_t.view(torch.uint16).numpy().tobytes(), dtype=np.uint16).reshape(n_c, IK_DIM).copy()
        src_u16[L] = (ckv_arr, ik_arr)
    return src_u16


class CEDPrefillManager:
    """Backend-agnostic prefill & prefix-KV manager for 40L DeepSeek-V4.1-Flash on Tenstorrent."""

    def __init__(
        self,
        kv_cache: PrefixKVCache | None = None,
        pass_size: int | None = None,
        short_decode_max: int | None = None,
    ) -> None:
        self.kv_cache = kv_cache if kv_cache is not None else PrefixKVCache()
        ps = int(pass_size if pass_size is not None else int(os.environ.get("OVERHANG_CED_PASS_SIZE", "2048")))
        assert ps >= 256 and ps % BLOCK_TOKENS == 0, f"pass_size={ps} must be a multiple of 128 >= 256"
        self.pass_size = ps
        self.short_decode_max = int(
            short_decode_max
            if short_decode_max is not None
            else int(os.environ.get("OVERHANG_SHORT_DECODE_MAX", "128"))
        )
        self.ced_tail = max(
            BLOCK_TOKENS,
            (int(os.environ.get("OVERHANG_CED_TAIL", str(BLOCK_TOKENS))) // BLOCK_TOKENS) * BLOCK_TOKENS,
        )
        self.enable_kv_cache = os.environ.get("OVERHANG_PREFIX_KV", "1") != "0"

    def _effective_pass_size(self, model: Any) -> int:
        ps = self.pass_size
        if not getattr(model, "pools", None) and ps > 2048:
            ps = 2048
        try:
            import ttnn

            mv = ttnn.get_memory_view(model.dev, ttnn.BufferType.DRAM)
            largest = int(getattr(mv, "largest_contiguous_bytes_free_per_bank", 256 << 20))
            if largest < (64 << 20):
                ps = min(ps, 1024)
            elif largest < (120 << 20):
                ps = min(ps, 2048)
        except Exception:
            pass
        return ps

    def _alloc_transient_pool_if_needed(
        self, model: Any, fmt: str, total_tokens: int = 2048
    ) -> tuple[Any, bool]:
        """Return `(pool, is_transient)` with an adaptive transient `ExpertPool` sized to fit Wormhole DRAM
        alongside resident MX slots + `total_tokens` multi-pass activations (`192` slots = 2 chunks/layer at 4K,
        `96` slots = 4 chunks/layer at 32K, `384` slots = 1 chunk/layer for bfp4 decoder)."""
        existing = model.pools.get(fmt) if hasattr(model, "pools") else None
        if existing is not None and getattr(existing, "n", 0) >= 48:
            return existing, False
        if os.environ.get("OVERHANG_TRANSIENT_POOL", "1") == "0":
            return existing, False
        try:
            import ttnn
            from moe import ExpertPool

            dt = ttnn.bfloat8_b if fmt == "bfp8" else ttnn.bfloat4_b
            bytes_per_slot_pb = 400 * 1024 if fmt == "bfp8" else 215 * 1024
            reserve_pb = 44 * 1024 * 1024
            free_pb = _dram_free_bytes_per_bank(model.dev)
            env_slots = os.environ.get("OVERHANG_TRANSIENT_POOL_SLOTS")
            if env_slots:
                pref = int(env_slots)
                candidates = [pref] + [c for c in (128, 96, 64) if c < pref]
            elif fmt == "bfp4" and free_pb is not None and free_pb >= 96 * 1024 * 1024:
                candidates = [128, 96, 64]
            else:
                candidates = [64]
            for n_cand in candidates:
                if free_pb is None or free_pb >= reserve_pb + n_cand * bytes_per_slot_pb:
                    try:
                        return ExpertPool(model.dev, dt, n_cand), True
                    except Exception:
                        continue
            return existing, False
        except Exception:
            return existing, False

    def _step_decode_token(self, model: Any, tok_id: int, want_logits: bool) -> Any:
        lg = model.decode(int(tok_id), want_logits=want_logits)
        if getattr(model, "drafter", None) is not None:
            tr = getattr(model, "_trace", None)
            targets = getattr(model, "spark_targets", ())
            if tr is not None and targets and all("mh" in tr.bufs[L] for L in targets):
                if hasattr(model.drafter, "append_trace_mh"):
                    model.drafter.append_trace_mh(
                        [tr.bufs[L]["mh"] for L in targets],
                        model.pos - 1,
                    )
                else:
                    import ttnn

                    model.drafter.append(
                        ttnn.concat([tr.bufs[L]["mh"] for L in targets], dim=3),
                        model.pos - 1,
                    )
            elif getattr(model, "_last_mh", None) is not None:
                model.drafter.append(model._last_mh, model.pos - 1)
        return lg

    def _run_short_continuation(self, model: Any, rem_ids: list[int]) -> Any:
        """Advance `rem_ids` (`len >= 1`) when all 40 window rings at `model.pos` are already valid."""
        assert len(rem_ids) >= 1
        spec = getattr(model, "_spec_decoder", None)
        use_short_verify = (
            spec is not None
            and getattr(model, "traced", False)
            and getattr(model, "n_layers", 0) == TOTAL_LAYERS
            and len(rem_ids) >= 4
            and os.environ.get("OVERHANG_SHORT_VERIFY", "1") != "0"
        )
        if use_short_verify:
            idx = 0
            lg = None
            # Ensure DecodeTrace is warm & captured first (<= 2 eager s=1 steps) before S_VERIFY=6 traced batches
            while idx < len(rem_ids):
                tr_cur = getattr(model, "_trace", None)
                if tr_cur is not None and not tr_cur.stale() and bool(tr_cur.tid):
                    break
                if tr_cur is not None and not tr_cur.stale() and tr_cur.n_warm >= tr_cur.WARM:
                    tr_cur._capture_all(model.pos)
                    break
                lg = self._step_decode_token(model, int(rem_ids[idx]), want_logits=(idx + 1 == len(rem_ids) or idx < 2))
                idx += 1

            tr_cur = getattr(model, "_trace", None)
            if idx < len(rem_ids) and tr_cur is not None and bool(tr_cur.tid):
                from mk.engine.serve.protocol_v1 import ensure_spec_traces_at_pos

                ensure_spec_traces_at_pos(model, int(model.pos))
                sv_max = int(spec.S_VERIFY)
                while idx < len(rem_ids):
                    step = min(sv_max, len(rem_ids) - idx)
                    chunk = [int(x) for x in rem_ids[idx : idx + step]]
                    if step >= 2 and spec._can_use_traced_verify(int(model.pos), step, None):
                        ensure_spec_traces_at_pos(model, int(model.pos))
                        p0 = int(model.pos)
                        v_lg, mh, _ = model.verify(chunk)
                        lg = v_lg[-1:]
                        tr_cur._ctx_ready = None
                        if getattr(tr_cur, "ctx", None) is not None:
                            tr_cur.ctx.pos = None
                        if getattr(model, "drafter", None) is not None and mh is not None:
                            model.drafter.append(mh, p0, step)
                    else:
                        for j, t_c in enumerate(chunk):
                            lg = self._step_decode_token(model, t_c, want_logits=(idx + j + 1 == len(rem_ids)))
                    idx += step
                return lg
            while idx < len(rem_ids):
                lg = self._step_decode_token(model, int(rem_ids[idx]), want_logits=(idx + 1 == len(rem_ids)))
                idx += 1
            return lg

        lg = None
        last_i = len(rem_ids) - 1
        tr = getattr(model, "_trace", None)
        need_trace_warm = bool(
            getattr(model, "traced", False)
            and (tr is None or tr.stale() or not getattr(tr, "tid", None))
        )
        for i, t in enumerate(rem_ids):
            lg = self._step_decode_token(model, int(t), want_logits=(i == last_i or (need_trace_warm and i < 2)))
        return lg

    def _can_use_mx_v6_moe(self, model: Any, total_tokens: int) -> bool:
        if os.environ.get("OVERHANG_CED_MX_TAIL", "1") == "0":
            return False
        if os.environ.get("MK_MX_V6", "1") == "0":
            return False
        max_mx_tok = int(os.environ.get("OVERHANG_CED_MX_MAX_TOK", "512"))
        if total_tokens <= 0 or total_tokens > max_mx_tok:
            return False
        mx = getattr(model, "mx", None)
        return bool(
            mx is not None
            and getattr(mx, "ctrl_d", None) is not None
            and hasattr(mx, "exec_v6_groups")
            and hasattr(mx, "capture_v6_trace")
        )

    def _run_layers_streamed(
        self,
        model: Any,
        layer_range: range,
        passes: list[tuple[int, int, bool]],
        x_list: list[Any],
        pre_list: list[Any],
        hid_list: list[Any] | None,
        pool: Any,
        pool_fmt: str,
        kv_ready: bool,
        ckpt_rings: dict[int, dict[int, np.ndarray]],
        persist_addrs: set[int],
        experts_dir: str,
        drop_page_cache: bool,
        mh_parts: list[Any] | None = None,
        next_stage_first_layer: int | None = None,
        page_x_to_host: bool = False,
        shard_x_on_mesh: bool = False,
    ) -> tuple[list[Any], list[Any]]:
        """Execute `layer_range` in **Layer-Major order** across causal `passes = [(p_start, p_end, history), ...]`:
          - Keeps `x_list[0..K-1]` and `pre_list[0..K-1]` 100% resident on Wormhole DRAM (zero D2H/H2D).
          - Within each layer `L`, runs causal attention + FFN norm + routing across `k = 0..K-1`, then either:
            * executes 6-row traced `mx_expert_v6` directly from `/dev/shm/mk41/mx` RAMDISK when `total_stage_tok <= 512`
              (zero NVMe I/O, zero transient `ExpertPool` DRAM, pre-warming `model.mx` slots before decode), or
            * streams each 64-expert `u_chunk` into `pool` **ONCE** across all `K` passes, overlapping 8-thread NVMe
              `.tensorbin` page-cache warmup of chunk `c+1` / layer `L+1` with Wormhole compute + PCIe H2D.
        """
        import torch
        import ttnn
        import csa as _csa_mod
        from attn import all_reduce_sum
        from csa import Shared
        from layer import layer_mode
        from mesh import mm, rep, to_dev
        from mhc import MHC

        _csa_mod.SCORE_BYTES = int(os.environ.get("DSV41_SCORE_MB", "96")) << 20
        max_p_end = max((pe for _, pe, _ in passes), default=0)
        base_bucket = int(os.environ.get("DSV41_BUCKET", "16384"))
        _csa_mod.BUCKET = max(base_bucket, 65536) if max_p_end > 262144 else base_bucket

        K = len(passes)
        warmer = _get_warmer()
        shared_list = [Shared() for _ in range(K)]
        fast_get = lambda lyr, e: _direct_get_expert(model.store, lyr, e)
        u32 = lambda t: ttnn.from_torch(
            t.view(1, -1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=model.dev, mesh_mapper=rep(model.dev)
        )

        total_stage_tok = sum(pe - ps for ps, pe, _ in passes)
        use_mx_v6_stage = self._can_use_mx_v6_moe(model, total_stage_tok)
        mx = getattr(model, "mx", None) if use_mx_v6_stage else None
        stage_d_dim = int(x_list[0].shape[3]) * (8 if shard_x_on_mesh else 1)
        mx_x6_buf: Any = None
        mx_sh6_buf: Any = None
        mx_fold32_buf: Any = None
        mx_out6_buf: Any = None
        mx_prev_suppress_pf = False
        if use_mx_v6_stage and mx is not None:
            from rope_cache_op import cache_write_multi, fold_add6_f32, sum8_unfold6_bf16

            if getattr(mx, "pf", None) is not None and getattr(mx.pf, "sync", False):
                while not mx.pf.q.empty():
                    mx.pf.step()
                for seq_k in list(mx.pf.pending):
                    mx.pf.wait(mx.pf.pending.pop(seq_k), set())
            mx_prev_suppress_pf = bool(getattr(mx, "_suppress_pf", False))
            mx._suppress_pf = True
            mx_x6_buf = ttnn.from_torch(
                torch.zeros(1, 1, 6, stage_d_dim, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=model.dev,
                mesh_mapper=rep(model.dev),
            )
            mx_sh6_buf = ttnn.from_torch(
                torch.zeros(1, 1, 6, stage_d_dim, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=model.dev,
                mesh_mapper=rep(model.dev),
            )
            mx_fold32_buf = ttnn.from_torch(
                torch.zeros(1, 1, 32, 1024, dtype=torch.float32),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=model.dev,
                mesh_mapper=rep(model.dev),
            )
            mx_out6_buf = ttnn.from_torch(
                torch.zeros(1, 1, 6, stage_d_dim, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=model.dev,
                mesh_mapper=rep(model.dev),
            )
            mx.release_v6_trace()
            mx.capture_v6_trace(mx_x6_buf, mx_fold32_buf)

        pin_enc_layers = int(os.environ.get("OVERHANG_PIN_ENC_LAYERS", "20"))
        first_L = layer_range.start
        p0_n = int(getattr(pool, "n", 0) or 64)
        prefetched_L: int | None = (
            first_L if (not use_mx_v6_stage and p0_n >= 48 and total_stage_tok >= 512) else None
        )
        cur_load_futs: list[concurrent.futures.Future] = (
            warmer.load_experts_async(model.store, first_L, list(range(min(p0_n, NEXP))))
            if prefetched_L is not None
            else []
        )
        lookahead_futs: list[concurrent.futures.Future] = []
        cur_kv_src_attn: Any = None

        try:
            for L in layer_range:
                layer = model._acquire_layer(L) if hasattr(model, "_acquire_layer") else model.layers[L]
                try:
                    if not kv_ready and layer.mode == "full":
                        cur_kv_src_attn = layer.attn
                    use_pool = pool if model.store.fmt(L) == pool_fmt else model.pools.get(model.store.fmt(L))

                    # Drafter hidden-state hook (`spark_targets`, only in decoder range when DSpark is enabled)
                    if mh_parts is not None and L in getattr(model, "spark_targets", ()):
                        if K == 1:
                            if shard_x_on_mesh:
                                x0_d = ttnn.all_gather(x_list[0], dim=3)
                            elif page_x_to_host:
                                x0_d = ttnn.to_device(x_list[0], model.dev)
                            else:
                                x0_d = x_list[0]
                            model._mh_take(L, x0_d, passes[0][1] - passes[0][0], mh_parts)
                            if shard_x_on_mesh or page_x_to_host:
                                ttnn.deallocate(x0_d)
                        else:
                            total_dec_s = sum(pe - ps for ps, pe, _ in passes)
                            if shard_x_on_mesh:
                                xs_d = [ttnn.all_gather(xt, dim=3) for xt in x_list]
                            elif page_x_to_host:
                                xs_d = [ttnn.to_device(xt, model.dev) for xt in x_list]
                            else:
                                xs_d = x_list
                            x_cat = ttnn.concat(xs_d, dim=2)
                            model._mh_take(L, x_cat, total_dec_s, mh_parts)
                            ttnn.deallocate(x_cat)
                            if shard_x_on_mesh or page_x_to_host:
                                for xt_d in xs_d:
                                    ttnn.deallocate(xt_d)

                    # ---- Substep A: Causal Attention + FFN Norm + Route across k = 0 .. K-1 ----
                    f_pre_list: list[Any] = []
                    f_post_list: list[Any] = []
                    f_comb_list: list[Any] = []
                    h_f_list: list[Any] = []
                    idx_flat_list: list[Any] = []
                    wt_flat_list: list[Any] = []
                    counts_list: list[Any] = []
                    s_list: list[int] = []
                    d_dim = int(x_list[0].shape[3]) * (8 if shard_x_on_mesh else 1)

                    for k, (p_start, p_end, hist_flag) in enumerate(passes):
                        s_k = p_end - p_start
                        s_list.append(s_k)
                        model.where = f"ced L{L} attn pass@{p_start} s={s_k}"

                        if shard_x_on_mesh:
                            x_k = ttnn.all_gather(x_list[k], dim=3)
                            ttnn.deallocate(x_list[k])
                            x_list[k] = None
                        elif page_x_to_host:
                            x_k = ttnn.to_device(x_list[k], model.dev)
                            x_list[k] = None
                        else:
                            x_k = x_list[k]

                        if hid_list is not None and L in model.engram:
                            x_eg = model.engram[L].forward(
                                x_k, model.engram_host.rows(L, hid_list[k][:, (1, 14).index(L)])
                            )
                            ttnn.deallocate(x_k)
                            x_k = x_eg

                        sh_k = shared_list[k]
                        if layer.mode == "full":
                            _dealloc_shared_pass(sh_k, persist_addrs)
                            _reset_shared_in_place(sh_k)
                        elif layer.mode == "reindex":
                            # Release previous index source's selection masks while keeping compress_kv / index_k
                            old_masks = getattr(sh_k, "masks", None)
                            old_mc = getattr(sh_k, "mask_c", None)
                            if old_mc is not None and (not isinstance(old_masks, list) or all(old_mc is not m for m in old_masks)):
                                try:
                                    ttnn.deallocate(old_mc)
                                except Exception:
                                    pass
                            if isinstance(old_masks, list):
                                for m in old_masks:
                                    if m is not None:
                                        try:
                                            ttnn.deallocate(m)
                                        except Exception:
                                            pass
                            sh_k.masks = None
                            sh_k.mask_c = None

                        a_pre, a_post, a_comb = layer.hc_attn.mixes(x_k)
                        h_a = layer._sub(x_k, pre_list[k], layer.w["attn_norm"])
                        ttnn.deallocate(pre_list[k])
                        pre_list[k] = None

                        if layer.mode is None:
                            y_a = layer.attn.prefill_window(
                                h_a, start_pos=p_start, cache=sh_k.__dict__.setdefault("cache", {})
                            )
                        else:
                            if (
                                not kv_ready
                                and K > 1
                                and layer.mode in ("reuse", "reindex")
                                and getattr(sh_k, "compress_kv", None) is None
                                and cur_kv_src_attn is not None
                            ):
                                w_sh = int(sh_k.width)
                                sh_k.compress_kv = (
                                    cur_kv_src_attn.ckv
                                    if w_sh == cur_kv_src_attn.nmax
                                    else cur_kv_src_attn.ckv[:, :, :w_sh, :]
                                )
                            y_a = layer.attn.prefill(
                                h_a, sh_k, start_pos=p_start, kv_ready=kv_ready, history=hist_flag
                            )
                            if K > 1 and layer.mode in ("full", "reindex"):
                                _compact_shared_masks_bfp4(sh_k, persist_addrs)
                            if not kv_ready and K > 1:
                                for attr_s in ("compress_kv", "index_k"):
                                    if attr_s == "index_k" and layer.mode != "full":
                                        continue
                                    t_s = getattr(sh_k, attr_s, None)
                                    if t_s is not None and hasattr(t_s, "buffer_address"):
                                        try:
                                            if int(t_s.buffer_address()) not in persist_addrs:
                                                ttnn.deallocate(t_s)
                                                setattr(sh_k, attr_s, None)
                                        except Exception:
                                            pass
                        if K > 1:
                            p_cache = sh_k.__dict__.pop("cache", None)
                            if isinstance(p_cache, dict):
                                for cv in p_cache.values():
                                    try:
                                        if hasattr(cv, "buffer_address") and int(cv.buffer_address()) not in persist_addrs:
                                            ttnn.deallocate(cv)
                                    except Exception:
                                        pass
                        ttnn.deallocate(h_a)

                        if p_end in ckpt_rings:
                            ckpt_rings[p_end][L] = _snap_ring_u16(layer)

                        x_mid = MHC.post(y_a, x_k, a_post, a_comb)
                        ttnn.deallocate(y_a)
                        ttnn.deallocate(a_post)
                        ttnn.deallocate(a_comb)
                        ttnn.deallocate(x_k)

                        f_pre, f_post, f_comb = layer.hc_ffn.mixes(x_mid)
                        h_f = layer._sub(x_mid, a_pre, layer.w["ffn_norm"])
                        ttnn.deallocate(a_pre)
                        if shard_x_on_mesh:
                            x_list[k] = ttnn.mesh_partition(x_mid, dim=3)
                            ttnn.deallocate(x_mid)
                        elif page_x_to_host:
                            x_list[k] = ttnn.from_device(x_mid)
                            ttnn.deallocate(x_mid)
                        else:
                            x_list[k] = x_mid

                        sc_dev = layer.moe.scores(h_f)
                        idx_k, wt_k, _ = layer.moe.pick(sc_dev, None)
                        ttnn.deallocate(sc_dev)
                        idx_f = idx_k.flatten().to(torch.long)
                        wt_f = wt_k.float().flatten()
                        cnt_k = torch.bincount(idx_f, minlength=NEXP)

                        f_pre_list.append(f_pre)
                        f_post_list.append(f_post)
                        f_comb_list.append(f_comb)
                        h_f_list.append(h_f)
                        idx_flat_list.append(idx_f)
                        wt_flat_list.append(wt_f)
                        counts_list.append(cnt_k)

                    # Free `shared_list` BEFORE MoE when the next layer starts a fresh `full` group or ends the stage!
                    nxt_mode = layer_mode(L + 1)[1] if (L + 1) < TOTAL_LAYERS else None
                    if (L + 1) >= layer_range.stop or nxt_mode == "full":
                        for sh_k in shared_list:
                            _dealloc_shared_pass(sh_k, persist_addrs)
                            _reset_shared_in_place(sh_k)

                    # ---- Group consecutive passes into <= 2176-token MoE super-batches (C_g=64, NB=64 warm JIT) ----
                    max_moe_grp = int(os.environ.get("OVERHANG_CED_MOE_GROUP", "2176"))
                    grp_ranges: list[tuple[int, int]] = []
                    g_k0 = 0
                    while g_k0 < K:
                        g_k1 = g_k0 + 1
                        g_tok = s_list[g_k0]
                        while g_k1 < K and g_tok + s_list[g_k1] <= max_moe_grp:
                            g_tok += s_list[g_k1]
                            g_k1 += 1
                        grp_ranges.append((g_k0, g_k1))
                        g_k0 = g_k1

                    G = len(grp_ranges)
                    grp_s_list: list[int] = []
                    grp_x_2d: list[Any] = []
                    grp_acc: list[Any] = []
                    grp_idx_flat: list[Any] = []
                    wt_tmp_list: list[Any] = []
                    grp_counts: list[Any] = []

                    use_pooled_moe = (not use_mx_v6_stage) and use_pool is not None and getattr(use_pool, "n", 0) >= 48
                    for g_start, g_end in grp_ranges:
                        s_g = sum(s_list[g_start:g_end])
                        grp_s_list.append(s_g)
                        if g_end - g_start == 1:
                            h_g_4d = h_f_list[g_start]
                            idx_g = idx_flat_list[g_start]
                            wt_g = wt_flat_list[g_start]
                            cnt_g = counts_list[g_start]
                        else:
                            h_g_4d = ttnn.concat(h_f_list[g_start:g_end], dim=2)
                            for k_sub in range(g_start, g_end):
                                ttnn.deallocate(h_f_list[k_sub])
                                h_f_list[k_sub] = None
                            idx_g = torch.cat(idx_flat_list[g_start:g_end], dim=0)
                            wt_g = torch.cat(wt_flat_list[g_start:g_end], dim=0)
                            cnt_g = counts_list[g_start].clone()
                            for k_sub in range(g_start + 1, g_end):
                                cnt_g += counts_list[k_sub]

                        if use_pooled_moe:
                            acc_g = layer.moe.shared(h_g_4d)
                            x_2d_g = ttnn.reshape(h_g_4d, (s_g, d_dim))
                            if x_2d_g is not h_g_4d:
                                try:
                                    if x_2d_g.buffer_address() != h_g_4d.buffer_address():
                                        ttnn.deallocate(h_g_4d)
                                except Exception:
                                    pass
                            grp_x_2d.append(x_2d_g)
                            grp_acc.append(acc_g)
                        else:
                            grp_x_2d.append(h_g_4d)
                            grp_acc.append(None)
                        grp_idx_flat.append(idx_g)
                        wt_tmp_list.append(wt_g)
                        grp_counts.append(cnt_g)
                    grp_wt_flat = wt_tmp_list

                    # ---- Substep B: Single Shared ExpertPool Sweep Across All G Super-Groups ----
                    total_counts = grp_counts[0].clone()
                    for g_i in range(1, G):
                        total_counts += grp_counts[g_i]
                    used_union = torch.nonzero(total_counts).flatten().tolist()

                    _wait_futs(lookahead_futs)
                    lookahead_futs = []

                    if use_pooled_moe and used_union:
                        p_n = int(use_pool.n)
                        u_chunks = [used_union[g0 : g0 + p_n] for g0 in range(0, len(used_union), p_n)]
                        pre_map: dict[int, dict[str, Any]] = {}
                        if cur_load_futs:
                            if prefetched_L == L:
                                pre_map = warmer.collect_loaded_experts(cur_load_futs)
                            else:
                                _wait_futs(cur_load_futs)
                            cur_load_futs = []
                        prefetched_L = None

                        need_first = [e for e in u_chunks[0] if (L, e) not in use_pool.where and e not in pre_map]
                        if need_first:
                            cur_load_futs = warmer.load_experts_async(model.store, L, need_first)

                        for ci, u_chunk_all in enumerate(u_chunks):
                            model.where = f"ced L{L} moe chunk {ci + 1}/{len(u_chunks)}"
                            if ci == 0:
                                preloaded = pre_map
                                pre_map = {}
                                if cur_load_futs:
                                    preloaded.update(warmer.collect_loaded_experts(cur_load_futs))
                                    cur_load_futs = []
                            else:
                                preloaded = warmer.collect_loaded_experts(cur_load_futs) if cur_load_futs else {}
                                cur_load_futs = []

                            # Overlap C++ ttnn.load_tensor of chunk ci+1 (or L+1 chunk 0 across Substep C + Attn!) with Wormhole MoE!
                            if ci + 1 < len(u_chunks):
                                cur_set = set(u_chunk_all)
                                need_next = [
                                    e for e in u_chunks[ci + 1]
                                    if (L, e) not in use_pool.where and e not in cur_set
                                ]
                                if need_next:
                                    cur_load_futs = warmer.load_experts_async(model.store, L, need_next)
                            elif (L + 1) < layer_range.stop and total_stage_tok >= 512:
                                nxt_L = L + 1
                                nxt_pool = pool if model.store.fmt(nxt_L) == pool_fmt else model.pools.get(model.store.fmt(nxt_L))
                                nxt_pn = int(getattr(nxt_pool, "n", 0) or p_n)
                                need_l1 = [e for e in range(min(nxt_pn, NEXP)) if (nxt_L, e) not in getattr(nxt_pool, "where", {})]
                                if need_l1:
                                    prefetched_L = nxt_L
                                    cur_load_futs = warmer.load_experts_async(model.store, nxt_L, need_l1)
                            elif experts_dir and next_stage_first_layer is not None:
                                lookahead_futs = warmer.warm_experts(
                                    experts_dir, next_stage_first_layer, list(range(min(64, NEXP)))
                                )

                            slots_all = dict(
                                zip(
                                    u_chunk_all,
                                    use_pool.ensure(
                                        [(L, e) for e in u_chunk_all],
                                        lambda lyr, ex: preloaded[ex] if ex in preloaded else fast_get(lyr, ex),
                                    ),
                                )
                            )
                            preloaded.clear()

                            cat = lambda ow, pj: ttnn.concat([sl[pj] for sl in ow], dim=1)
                            sh_nb = int(-(-max(1, len(u_chunk_all)) // 64) * 64)
                            sh_in_chunk: Any = None
                            sh_loc_map: Any = None
                            sh_w1: Any = None
                            sh_w3: Any = None
                            sh_w2: Any = None
                            n_sh_elig = 0
                            sh_free_pb = _dram_free_bytes_per_bank(model.dev) if G > 1 else 0
                            if G > 1 and sh_free_pb is not None and sh_free_pb >= 96 * 1024 * 1024:
                                for g_chk in range(G):
                                    s_chk = grp_s_list[g_chk]
                                    c_chk = 32 if s_chk <= 1024 else (64 if s_chk <= 2048 else 128)
                                    while c_chk * 68 < s_chk:
                                        c_chk *= 2
                                    cnt_chk = grp_counts[g_chk]
                                    mc_chk = max((int(cnt_chk[e]) for e in u_chunk_all), default=0)
                                    if 0 < mc_chk <= c_chk:
                                        n_sh_elig += 1
                                if n_sh_elig >= 2:
                                    sh_in_chunk = torch.zeros(NEXP, dtype=torch.bool)
                                    sh_in_chunk[u_chunk_all] = True
                                    sh_loc_map = torch.zeros(NEXP, dtype=torch.long)
                                    sh_loc_map[u_chunk_all] = torch.arange(len(u_chunk_all))
                                    u_pad = list(u_chunk_all) + [u_chunk_all[-1]] * (sh_nb - len(u_chunk_all))
                                    sh_owner = [slots_all[e] for e in u_pad]
                                    sh_w1 = cat(sh_owner, "w1")
                                    sh_w3 = cat(sh_owner, "w3")
                                    sh_w2 = cat(sh_owner, "w2")

                            try:
                                for g_i in range(G):
                                    cnt_g = grp_counts[g_i]
                                    max_c = max((int(cnt_g[e]) for e in u_chunk_all), default=0)
                                    if max_c == 0:
                                        continue
                                    s_g = grp_s_list[g_i]
                                    C_g = 32 if s_g <= 1024 else (64 if s_g <= 2048 else 128)
                                    while C_g * 68 < s_g:
                                        C_g *= 2
                                    idx_f = grp_idx_flat[g_i]
                                    wt_f = grp_wt_flat[g_i]

                                    use_sh_w = (
                                        sh_w1 is not None
                                        and max_c <= C_g
                                        and int(cnt_g[u_chunk_all].sum()) < sh_nb * C_g
                                    )
                                    if use_sh_w:
                                        sel_p = torch.nonzero(sh_in_chunk[idx_f]).flatten()
                                        exp_sel = idx_f[sel_p]
                                        ord_sel = torch.argsort(exp_sel, stable=True)
                                        p_sorted = sel_p[ord_sel]
                                        e_sorted = exp_sel[ord_sel]
                                        loc_e = sh_loc_map[e_sorted]
                                        c_loc = torch.bincount(loc_e, minlength=len(u_chunk_all))
                                        rank = torch.arange(len(p_sorted)) - torch.repeat_interleave(
                                            torch.cumsum(c_loc, 0) - c_loc, c_loc
                                        )
                                        row = loc_e * C_g + rank
                                        NB = sh_nb
                                        owner = None
                                    else:
                                        u_chunk = [e for e in u_chunk_all if int(cnt_g[e]) > 0]
                                        in_chunk = torch.zeros(NEXP, dtype=torch.bool)
                                        in_chunk[u_chunk] = True
                                        sel_p = torch.nonzero(in_chunk[idx_f]).flatten()
                                        exp_sel = idx_f[sel_p]
                                        ord_sel = torch.argsort(exp_sel, stable=True)
                                        p_sorted = sel_p[ord_sel]
                                        e_sorted = exp_sel[ord_sel]

                                        loc_map = torch.zeros(NEXP, dtype=torch.long)
                                        loc_map[u_chunk] = torch.arange(len(u_chunk))
                                        loc_e = loc_map[e_sorted]
                                        c_loc = torch.bincount(loc_e, minlength=len(u_chunk))
                                        nb = (c_loc + C_g - 1) // C_g
                                        first = torch.cumsum(nb, 0) - nb
                                        NB = int(-(-max(1, int(nb.sum())) // 64) * 64)
                                        if NB * C_g <= len(p_sorted):
                                            NB += 64
                                        owner_idx = torch.repeat_interleave(torch.arange(len(u_chunk)), nb).tolist()
                                        owner_idx += [owner_idx[-1]] * (NB - len(owner_idx))
                                        owner = [slots_all[u_chunk[i]] for i in owner_idx]
                                        rank = torch.arange(len(p_sorted)) - torch.repeat_interleave(
                                            torch.cumsum(c_loc, 0) - c_loc, c_loc
                                        )
                                        row = first[loc_e] * C_g + rank

                                    used_row_mask = torch.zeros(NB * C_g, dtype=torch.bool)
                                    used_row_mask[row] = True
                                    zero_row = int((~used_row_mask).nonzero()[0])
                                    bucket = torch.zeros(NB * C_g, dtype=torch.int32)
                                    bucket[row] = (p_sorted // TOPK).to(torch.int32)
                                    w_b = torch.zeros(NB * C_g, dtype=torch.float32)
                                    w_b[row] = wt_f[p_sorted]
                                    back = torch.full((s_g * TOPK,), zero_row, dtype=torch.int32)
                                    back[p_sorted] = row.to(torch.int32)

                                    b_dev = u32(bucket)
                                    xe = ttnn.reshape(ttnn.embedding(b_dev, grp_x_2d[g_i]), (1, NB, C_g, d_dim))
                                    ttnn.deallocate(b_dev)
                                    W = sh_w1 if use_sh_w else cat(owner, "w1")
                                    mm1_o = mm(xe, W)
                                    if not use_sh_w:
                                        ttnn.deallocate(W)
                                    g = ttnn.clamp(mm1_o, max=LIMIT)
                                    ttnn.deallocate(mm1_o)

                                    W = sh_w3 if use_sh_w else cat(owner, "w3")
                                    mm3_o = mm(xe, W)
                                    if not use_sh_w:
                                        ttnn.deallocate(W)
                                    ttnn.deallocate(xe)
                                    u = ttnn.clamp(mm3_o, min=-LIMIT, max=LIMIT)
                                    ttnn.deallocate(mm3_o)

                                    gu = ttnn.mul(ttnn.silu(g), u)
                                    ttnn.deallocate(g)
                                    ttnn.deallocate(u)
                                    w_b_dev = to_dev(model.dev, w_b.view(1, NB, C_g, 1))
                                    gu_w = ttnn.mul(gu, w_b_dev)
                                    ttnn.deallocate(gu)
                                    ttnn.deallocate(w_b_dev)
                                    W2 = sh_w2 if use_sh_w else cat(owner, "w2")
                                    y = mm(gu_w, W2)
                                    ttnn.deallocate(gu_w)
                                    if not use_sh_w:
                                        ttnn.deallocate(W2)

                                    y_2d = ttnn.reshape(y, (NB * C_g, d_dim))
                                    back_2d = back.view(s_g, TOPK)
                                    for k_slot in range(TOPK):
                                        col_k = back_2d[:, k_slot].contiguous()
                                        if bool((col_k == zero_row).all()):
                                            continue
                                        bk_dev = u32(col_k)
                                        yk = ttnn.reshape(ttnn.embedding(bk_dev, y_2d), (1, 1, s_g, d_dim))
                                        ttnn.deallocate(bk_dev)
                                        acc_next = ttnn.add(grp_acc[g_i], yk)
                                        ttnn.deallocate(grp_acc[g_i])
                                        ttnn.deallocate(yk)
                                        grp_acc[g_i] = acc_next
                                    if y_2d is not y:
                                        try:
                                            if y_2d.buffer_address() != y.buffer_address():
                                                ttnn.deallocate(y_2d)
                                        except Exception:
                                            pass
                                    ttnn.deallocate(y)
                            finally:
                                for w_tmp in (sh_w1, sh_w3, sh_w2):
                                    if w_tmp is not None:
                                        ttnn.deallocate(w_tmp)
                    elif use_mx_v6_stage and mx is not None:
                        model.where = f"ced L{L} mx_v6 s={total_stage_tok} u={len(used_union)}"
                        req_keys = [(int(L), int(e)) for e in used_union]
                        addr_map = dict(zip(req_keys, mx._ensure(req_keys))) if req_keys else {}
                        for g_i in range(G):
                            s_g = grp_s_list[g_i]
                            h_g_4d = grp_x_2d[g_i]
                            sh_all = layer.moe.shared(h_g_4d)
                            x_2d = ttnn.reshape(h_g_4d, (s_g, d_dim))
                            sh_2d = ttnn.reshape(sh_all, (s_g, d_dim))
                            out_g = ttnn.from_torch(
                                torch.zeros(1, 1, s_g, d_dim, dtype=torch.bfloat16),
                                dtype=ttnn.bfloat16,
                                layout=ttnn.TILE_LAYOUT,
                                device=model.dev,
                                mesh_mapper=rep(model.dev),
                            )
                            idx_2d = grp_idx_flat[g_i].view(s_g, TOPK).tolist()
                            wt_2d = grp_wt_flat[g_i].view(s_g, TOPK).numpy()
                            for bi, r0 in enumerate(range(0, s_g, 6)):
                                s_b = min(6, s_g - r0)
                                rows6 = [min(r0 + j, s_g - 1) for j in range(6)]
                                b_dev = u32(torch.tensor(rows6, dtype=torch.int32))
                                xe6 = ttnn.reshape(ttnn.embedding(b_dev, x_2d), (1, 1, 6, d_dim))
                                se6 = ttnn.reshape(ttnn.embedding(b_dev, sh_2d), (1, 1, 6, d_dim))
                                ttnn.deallocate(b_dev)
                                ttnn.copy(xe6, mx_x6_buf)
                                ttnn.deallocate(xe6)
                                ttnn.copy(se6, mx_sh6_buf)
                                ttnn.deallocate(se6)
                                mx.exec_v6_groups(
                                    L,
                                    idx_2d[r0 : r0 + s_b],
                                    wt_2d[r0 : r0 + s_b],
                                    addr_map,
                                    mx_x6_buf,
                                    mx_fold32_buf,
                                )
                                tot32 = fold_add6_f32(mx_fold32_buf, mx_sh6_buf)
                                ag = ttnn.all_gather(tot32, dim=1)
                                sum8_unfold6_bf16(ag, mx_out6_buf)
                                ttnn.deallocate(ag)
                                cache_write_multi(out_g, mx_out6_buf, r0, s_b, src_row=0)
                                if (bi + 1) % 24 == 0:
                                    ttnn.synchronize_device(model.dev)
                            if x_2d is not h_g_4d:
                                try:
                                    if x_2d.buffer_address() != h_g_4d.buffer_address():
                                        ttnn.deallocate(x_2d)
                                except Exception:
                                    pass
                            ttnn.deallocate(h_g_4d)
                            if sh_2d is not sh_all:
                                try:
                                    if sh_2d.buffer_address() != sh_all.buffer_address():
                                        ttnn.deallocate(sh_2d)
                                except Exception:
                                    pass
                            ttnn.deallocate(sh_all)
                            grp_x_2d[g_i] = None
                            grp_acc[g_i] = out_g
                        ttnn.synchronize_device(model.dev)
                    elif not use_pooled_moe:
                        # Fallback when transient pool is disabled
                        for g_i in range(G):
                            s_g = grp_s_list[g_i]
                            idx_g = grp_idx_flat[g_i].view(s_g, TOPK)
                            wt_g = grp_wt_flat[g_i].view(s_g, TOPK)
                            h_g_4d = grp_x_2d[g_i]
                            grp_acc[g_i] = layer.moe.prefill(h_g_4d, idx_g, wt_g, lambda e: fast_get(L, e))
                            ttnn.deallocate(h_g_4d)
                            grp_x_2d[g_i] = None

                    # ---- Substep C: All-Reduce per group + MHC.post per pass k ----
                    for g_i, (g_start, g_end) in enumerate(grp_ranges):
                        if grp_x_2d[g_i] is not None:
                            ttnn.deallocate(grp_x_2d[g_i])
                        if use_pooled_moe:
                            h_moe_grp = all_reduce_sum(grp_acc[g_i])
                            ttnn.deallocate(grp_acc[g_i])
                        else:
                            h_moe_grp = grp_acc[g_i]

                        if g_end - g_start == 1:
                            k = g_start
                            if shard_x_on_mesh:
                                x_k = ttnn.all_gather(x_list[k], dim=3)
                                ttnn.deallocate(x_list[k])
                            elif page_x_to_host:
                                x_k = ttnn.to_device(x_list[k], model.dev)
                            else:
                                x_k = x_list[k]
                            x_out = MHC.post(h_moe_grp, x_k, f_post_list[k], f_comb_list[k])
                            ttnn.deallocate(h_moe_grp)
                            ttnn.deallocate(f_post_list[k])
                            ttnn.deallocate(f_comb_list[k])
                            ttnn.deallocate(x_k)
                            if shard_x_on_mesh:
                                x_list[k] = ttnn.mesh_partition(x_out, dim=3)
                                ttnn.deallocate(x_out)
                            elif page_x_to_host:
                                x_list[k] = ttnn.from_device(x_out)
                                ttnn.deallocate(x_out)
                            else:
                                x_list[k] = x_out
                            pre_list[k] = f_pre_list[k]
                        else:
                            off = 0
                            for k in range(g_start, g_end):
                                s_k = s_list[k]
                                h_moe_k = h_moe_grp[:, :, off : off + s_k, :]
                                off += s_k
                                if shard_x_on_mesh:
                                    x_k = ttnn.all_gather(x_list[k], dim=3)
                                    ttnn.deallocate(x_list[k])
                                elif page_x_to_host:
                                    x_k = ttnn.to_device(x_list[k], model.dev)
                                else:
                                    x_k = x_list[k]
                                x_out = MHC.post(h_moe_k, x_k, f_post_list[k], f_comb_list[k])
                                ttnn.deallocate(h_moe_k)
                                ttnn.deallocate(f_post_list[k])
                                ttnn.deallocate(f_comb_list[k])
                                ttnn.deallocate(x_k)
                                if shard_x_on_mesh:
                                    x_list[k] = ttnn.mesh_partition(x_out, dim=3)
                                    ttnn.deallocate(x_out)
                                elif page_x_to_host:
                                    x_list[k] = ttnn.from_device(x_out)
                                    ttnn.deallocate(x_out)
                                else:
                                    x_list[k] = x_out
                                pre_list[k] = f_pre_list[k]
                            ttnn.deallocate(h_moe_grp)

                    if not use_mx_v6_stage and experts_dir and (drop_page_cache or L >= pin_enc_layers):
                        _drop_expert_file_page_cache_async(experts_dir, L, model.store.fmt(L))
                finally:
                    if hasattr(model, "_release_layer"):
                        model._release_layer(L)
        finally:
            _wait_futs(cur_load_futs)
            _wait_futs(lookahead_futs)
            if use_mx_v6_stage and mx is not None:
                try:
                    ttnn.synchronize_device(model.dev)
                except Exception:
                    pass
                try:
                    mx.release_v6_trace()
                except Exception:
                    pass
                mx._suppress_pf = mx_prev_suppress_pf
                for b_tmp in (mx_x6_buf, mx_sh6_buf, mx_fold32_buf, mx_out6_buf):
                    if b_tmp is not None:
                        try:
                            ttnn.deallocate(b_tmp)
                        except Exception:
                            pass
            for sh_k in shared_list:
                _dealloc_shared_pass(sh_k, persist_addrs)

        return x_list, pre_list

    def ingest(
        self,
        model: Any,
        ids: list[int],
        reset: bool = True,
        pending_tok: int | None = None,
        *,
        max_ctx: int | None = None,
        required_seq: int | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Ingest prompt `ids` (or delta `ids` when `reset=False`) and return `(logits, stats)`."""
        t0_wall = time.perf_counter()
        raw_ids = [int(t) for t in ids]
        if not raw_ids:
            raw_ids = [0]

        if not reset:
            prefix_live = list(getattr(model, "ids", []))
            if pending_tok is not None:
                prefix_live.append(int(pending_tok))
            full_ids = prefix_live + raw_ids
        else:
            full_ids = raw_ids

        total_len = len(full_ids)
        cur_model_max_pos = int(model.layers[0].attn.angles.shape[0])
        eff_max_ctx = int(max_ctx) if max_ctx is not None else cur_model_max_pos
        if total_len > eff_max_ctx:
            raise ValueError(
                f"Prompt length {total_len} exceeds engine max_ctx={eff_max_ctx}; "
                f"increase DSV41_MAX_CTX / MK_SERVE_MAX_CTX"
            )
        eff_req_seq = min(
            eff_max_ctx,
            max(total_len, int(required_seq) if required_seq is not None else total_len),
        )

        # 1. Check live on-device exact prefix match (all 40 rings valid at `model.pos`)
        live_ids = list(getattr(model, "ids", []))
        live_pos = int(getattr(model, "pos", 0))
        has_live_match = (
            live_pos > 0
            and len(live_ids) == live_pos
            and total_len > live_pos
            and full_ids[:live_pos] == live_ids
        )

        cur_pos = 0
        cur_has_full_rings = False
        cache_source = "cold"

        if has_live_match:
            cur_pos = live_pos
            cur_has_full_rings = True
            cache_source = "device_live"

        # 2. Check Persistent Prefix KV Cache (RAM + NVMe) using 128-aligned CED boundary `M`
        M = ((total_len - 1) // BLOCK_TOKENS) * BLOCK_TOKENS if total_len > BLOCK_TOKENS else 0
        t0_ced = max(0, M - BLOCK_TOKENS)
        cand = None

        if self.enable_kv_cache and total_len > BLOCK_TOKENS:
            cand = self.kv_cache.lookup_longest(full_ids, max_pos=M if M > 0 else total_len - 1)
            if cand is not None and not cand.has_full_rings and cand.pos > t0_ced:
                cand = self.kv_cache.lookup_longest(full_ids, max_pos=t0_ced)

        if max_ctx is not None and eff_req_seq > cur_model_max_pos:
            preserve_live = cur_pos if (cand is None or cand.pos <= cur_pos) else 0
            ensure_model_kv_capacity(
                model,
                eff_req_seq,
                preserve_pos=preserve_live,
                max_native_ctx=eff_max_ctx,
            )

        if cand is not None and cand.pos > cur_pos:
            tr = getattr(model, "_trace", None)
            if tr is not None:
                cur_p = int(getattr(model, "pos", 0))
                if tr.stale() or ((cur_p + 1) > 512, (cur_p + 1) > 1024) != ((cand.pos + 1) > 512, (cand.pos + 1) > 1024):
                    try:
                        tr.release()
                    except Exception:
                        pass
                    model._trace = None
                    gc.collect()
            self.kv_cache.restore_to_model(model, cand, require_full_rings=False)
            if getattr(model, "_trace", None) is not None and model._trace.stale():
                try:
                    model._trace.release()
                except Exception:
                    pass
                model._trace = None
                gc.collect()
            cur_pos = cand.pos
            cur_has_full_rings = cand.has_full_rings
            cache_source = "kv_cache"

        rem_total = total_len - cur_pos

        # 3. Fast path: short continuation when all 40 rings at `cur_pos` are valid (keeps DecodeTrace hot!)
        if cur_has_full_rings and rem_total <= max(1, self.short_decode_max):
            lg = self._run_short_continuation(model, full_ids[cur_pos:])
            elapsed = time.perf_counter() - t0_wall
            return lg, {
                "mode": "short_continue",
                "cache_source": cache_source,
                "prompt_tokens": total_len,
                "cached_tokens": cur_pos,
                "hit": round(cur_pos / max(1, total_len), 4),
                "encoded_tokens": 0,
                "decoded_tail_tokens": rem_total,
                "prefill_s": elapsed,
            }

        if M == 0:
            reset_model_zero_keep_traces(model)
            had_valid_trace = getattr(model, "_trace", None) is not None
            lg = self._run_short_continuation(model, full_ids)
            elapsed = time.perf_counter() - t0_wall
            return lg, {
                "mode": "short_traced" if had_valid_trace else "tiny_decode",
                "cache_source": "cold",
                "prompt_tokens": total_len,
                "cached_tokens": 0,
                "hit": 0.0,
                "encoded_tokens": 0,
                "decoded_tail_tokens": total_len,
                "prefill_s": elapsed,
            }

        # 4. Align non-128 live_device `cur_pos` if needed before Layer-Major CED prefill
        if cur_pos > 0 and (cur_pos % BLOCK_TOKENS) != 0:
            gap_to_128 = BLOCK_TOKENS - (cur_pos % BLOCK_TOKENS)
            if cur_has_full_rings and gap_to_128 <= self.short_decode_max and cur_pos + gap_to_128 <= M:
                self._run_short_continuation(model, full_ids[cur_pos : cur_pos + gap_to_128])
                cur_pos += gap_to_128
                if self.enable_kv_cache:
                    self.kv_cache.capture_from_model(model, cur_pos, full_ids[:cur_pos], full_rings=True)
            else:
                cur_pos = 0
                cur_has_full_rings = False
                cache_source = "cold"

        import ttnn

        if cur_pos == 0:
            reset_model_zero_keep_traces(model)
        elif len(getattr(model.engram_host, "hist", ())) != cur_pos:
            model.engram_host.hist = (
                model.engram_host.token_map[np.asarray(full_ids[:cur_pos])].astype(np.int64).tolist()
            )

        is_40l_ced = getattr(model, "n_layers", 0) == TOTAL_LAYERS
        drop_page_cache = os.environ.get("OVERHANG_DROP_PREFILL_CACHE", "0") == "1"
        experts_dir = getattr(getattr(model, "store", None), "dir", "")
        eff_pass_size = self._effective_pass_size(model)

        if not is_40l_ced:
            if getattr(model, "_trace", None) is not None and (
                os.environ.get("OVERHANG_RELEASE_TRACE_ON_CED", "1") != "0" or model._trace.stale()
            ):
                try:
                    model._trace.release()
                except Exception:
                    pass
                model._trace = None
                gc.collect()
            lg_pre = model.prefill(full_ids[:M]) if M > 0 else None
            rem_tail = full_ids[M:]
            lg = self._run_short_continuation(model, rem_tail) if rem_tail else lg_pre
            elapsed = time.perf_counter() - t0_wall
            return lg, {
                "mode": "plain_prefill",
                "cache_source": cache_source,
                "prompt_tokens": total_len,
                "cached_tokens": cur_pos,
                "hit": round(cur_pos / max(1, total_len), 4),
                "encoded_tokens": M - cur_pos,
                "decoded_tail_tokens": len(rem_tail),
                "prefill_s": elapsed,
            }

        p_full = (M // BLOCK_TOKENS) * BLOCK_TOKENS
        if cur_pos == M and cur_has_full_rings:
            enc_passes: list[tuple[int, int, bool]] = []
            dec_passes: list[tuple[int, int, bool]] = []
            dec_start = M
        elif cur_pos <= t0_ced:
            enc_passes = []
            canon_steps = [s for s in (4096, 2048, 1024, 512, 256, 128) if s <= eff_pass_size]
            if not canon_steps or canon_steps[0] != eff_pass_size:
                canon_steps = [eff_pass_size] + [s for s in canon_steps if s < eff_pass_size]
            p = cur_pos
            while p < M:
                rem_span = M - p
                step_s = next((s for s in canon_steps if s <= rem_span), BLOCK_TOKENS)
                p_end = min(p + step_s, M)
                enc_passes.append((p, p_end, True))
                p = p_end
            if t0_ced < p_full < M:
                dec_passes = [(t0_ced, p_full, False), (p_full, M, True)]
            elif t0_ced < M:
                dec_passes = [(t0_ced, M, False)]
            else:
                dec_passes = []
            dec_start = t0_ced
        else:
            assert cur_has_full_rings, "cur_pos > t0_ced requires full 40-layer window rings"
            enc_passes = [(cur_pos, M, True)]
            dec_passes = [(cur_pos, M, True)]
            dec_start = cur_pos

        need_ced_release = bool(enc_passes or dec_passes) and os.environ.get("OVERHANG_RELEASE_TRACE_ON_CED", "1") != "0"
        if need_ced_release:
            if getattr(model, "_spec_decoder", None) is not None and hasattr(
                model._spec_decoder, "release_mx_moe_trace"
            ):
                try:
                    model._spec_decoder.release_mx_moe_trace()
                except Exception:
                    pass
            if getattr(model, "drafter", None) is not None and hasattr(model.drafter, "release_traces"):
                try:
                    model.drafter.release_traces()
                except Exception:
                    pass
        if getattr(model, "_trace", None) is not None and (need_ced_release or model._trace.stale()):
            try:
                model._trace.release()
            except Exception:
                pass
            model._trace = None
            gc.collect()

        persist_addrs = _persistent_kv_addrs(model)
        # Track 128-aligned intermediate checkpoints (`p_full` gets all 40 rings; stride points get 20 encoder rings)
        ckpt_rings: dict[int, dict[int, np.ndarray]] = {}
        if self.enable_kv_cache:
            eff_stride = (
                self.kv_cache.checkpoint_stride
                if ("OVERHANG_KV_STRIDE" in os.environ or (M - cur_pos) <= 8192)
                else max(self.kv_cache.checkpoint_stride, 16384)
            )
            for _, pe, _ in enc_passes:
                if pe >= BLOCK_TOKENS and pe % BLOCK_TOKENS == 0:
                    if pe == p_full or pe % eff_stride == 0:
                        ckpt_rings[pe] = {}

        tail_x_list: list[Any] = []
        tail_pre_list: list[Any] = []

        # ---- Phase 1: Layer-Major Encoder L0..19 + L20 (kv_only=True) in <= 8.7K on-DRAM windows ----
        t_enc0 = time.perf_counter()
        if enc_passes:
            if "OVERHANG_CED_ENC_WINDOW" in os.environ:
                max_enc_win = int(os.environ["OVERHANG_CED_ENC_WINDOW"])
            else:
                max_enc_win = 2048 if M > 262144 else (4096 if M > 131072 else 8704)
            enc_windows: list[list[tuple[int, int, bool]]] = []
            w_idx = 0
            while w_idx < len(enc_passes):
                w_end = w_idx + 1
                w_tok = enc_passes[w_idx][1] - enc_passes[w_idx][0]
                while w_end < len(enc_passes) and w_tok + (enc_passes[w_end][1] - enc_passes[w_end][0]) <= max_enc_win:
                    w_tok += enc_passes[w_end][1] - enc_passes[w_end][0]
                    w_end += 1
                enc_windows.append(enc_passes[w_idx:w_end])
                w_idx = w_end

            enc_fmt = model.store.fmt(0)
            enc_total_tok = M - cur_pos
            use_mx_enc = self._can_use_mx_v6_moe(model, enc_total_tok)
            use_mx_dec_next = bool(dec_passes) and self._can_use_mx_v6_moe(model, M - dec_start)
            if use_mx_enc:
                enc_pool, enc_pool_transient = None, False
                enc_pool_n: Any = "mx_v6"
            else:
                enc_pool, enc_pool_transient = self._alloc_transient_pool_if_needed(
                    model, enc_fmt, total_tokens=min(max_enc_win, max(128, enc_total_tok))
                )
                enc_pool_n = getattr(enc_pool, "n", 0)
            try:
                for wi, win_passes in enumerate(enc_windows):
                    win_tok = sum(pe - ps for ps, pe, _ in win_passes)
                    page_x_to_host = win_tok > 36864
                    shard_x_on_mesh = (win_tok >= 1024) and not page_x_to_host
                    x_list = []
                    pre_list = []
                    hid_list = []
                    for p_start, p_end, _ in win_passes:
                        chunk_ids = full_ids[p_start:p_end]
                        x_dev = model._embed(chunk_ids)
                        if shard_x_on_mesh:
                            x_sh = ttnn.mesh_partition(x_dev, dim=3)
                            ttnn.deallocate(x_dev)
                            x_list.append(x_sh)
                        elif page_x_to_host:
                            x_list.append(ttnn.from_device(x_dev))
                            ttnn.deallocate(x_dev)
                        else:
                            x_list.append(x_dev)
                        pre_list.append(model._pre0(len(chunk_ids)))
                        hid_list.append(model.engram_host.hash_ids(chunk_ids, p_start))

                    is_last_win = wi == len(enc_windows) - 1
                    next_first_L = (
                        (ENC_LAYERS if (dec_passes and not use_mx_dec_next) else None)
                        if is_last_win
                        else (None if use_mx_enc else 0)
                    )
                    x_list, pre_list = self._run_layers_streamed(
                        model=model,
                        layer_range=range(0, ENC_LAYERS),
                        passes=win_passes,
                        x_list=x_list,
                        pre_list=pre_list,
                        hid_list=hid_list,
                        pool=enc_pool,
                        pool_fmt=enc_fmt,
                        kv_ready=False,
                        ckpt_rings=ckpt_rings,
                        persist_addrs=persist_addrs,
                        experts_dir=experts_dir,
                        drop_page_cache=drop_page_cache,
                        mh_parts=None,
                        next_stage_first_layer=next_first_L,
                        page_x_to_host=page_x_to_host,
                        shard_x_on_mesh=shard_x_on_mesh,
                    )

                    # Feed L20's global KV source (`kv_only=True`) in causal pass order and free non-tail activations
                    sh_kv = _reset_shared_in_place(model.shared)
                    for k, (p_start, p_end, _) in enumerate(win_passes):
                        model.where = f"ced kv-source pass@{p_start} s={p_end - p_start}"
                        if shard_x_on_mesh:
                            x_k = ttnn.all_gather(x_list[k], dim=3)
                            ttnn.deallocate(x_list[k])
                        elif page_x_to_host:
                            x_k = ttnn.to_device(x_list[k], model.dev)
                        else:
                            x_k = x_list[k]
                        x_list[k] = None
                        model.layers[ENC_LAYERS].prefill(
                            x_k, pre_list[k], sh_kv, model.store.get, None, start_pos=p_start, kv_only=True
                        )
                        _dealloc_shared_pass(sh_kv, persist_addrs)
                        if p_end > dec_start:
                            rel = max(0, dec_start - p_start)
                            if rel:
                                tx = x_k[:, :, rel:, :]
                                tp = pre_list[k][:, :, rel:, :]
                                ttnn.deallocate(x_k)
                                ttnn.deallocate(pre_list[k])
                                tail_x_list.append(tx)
                                tail_pre_list.append(tp)
                            else:
                                tail_x_list.append(x_k)
                                tail_pre_list.append(pre_list[k])
                        else:
                            ttnn.deallocate(x_k)
                            ttnn.deallocate(pre_list[k])
                    x_list.clear()
                    pre_list.clear()
            finally:
                if enc_pool_transient:
                    _dealloc_transient_pool(enc_pool)
                if hasattr(getattr(model, "store", None), "live"):
                    model.store.live.clear()
                gc.collect()
            print(
                f"[ced] encoder L0..19+kv20 windows={len(enc_windows)} passes={len(enc_passes)} pool={enc_pool_n} tok={M - cur_pos} in {time.perf_counter() - t_enc0:.2f}s",
                file=sys.stderr,
                flush=True,
            )

        # ---- Phase 2: Layer-Major Decoder L20..39 on `[dec_start .. M]` (`128` tokens) ----
        dec_tokens = M - dec_start
        t_dec0 = time.perf_counter()
        if dec_passes:
            assert len(tail_x_list) == len(dec_passes)
            dec_fmt = model.store.fmt(ENC_LAYERS)
            use_mx_dec = self._can_use_mx_v6_moe(model, dec_tokens)
            if use_mx_dec:
                dec_pool, dec_pool_transient = None, False
            else:
                dec_pool, dec_pool_transient = self._alloc_transient_pool_if_needed(
                    model, dec_fmt, total_tokens=max(128, dec_tokens)
                )
            mh_parts: list[Any] = []
            try:
                tail_x_list, tail_pre_list = self._run_layers_streamed(
                    model=model,
                    layer_range=range(ENC_LAYERS, TOTAL_LAYERS),
                    passes=dec_passes,
                    x_list=tail_x_list,
                    pre_list=tail_pre_list,
                    hid_list=None,
                    pool=dec_pool,
                    pool_fmt=dec_fmt,
                    kv_ready=True,
                    ckpt_rings=ckpt_rings,
                    persist_addrs=persist_addrs,
                    experts_dir=experts_dir,
                    drop_page_cache=drop_page_cache,
                    mh_parts=mh_parts,
                    next_stage_first_layer=None,
                )
                dec_pool_n: Any = "mx_v6" if use_mx_dec else getattr(dec_pool, "n", 0)
                model._seed_drafter(mh_parts, max(dec_start, M - 128))
                for tx, tp in zip(tail_x_list, tail_pre_list):
                    ttnn.deallocate(tx)
                    ttnn.deallocate(tp)
                tail_x_list.clear()
                tail_pre_list.clear()
            finally:
                if dec_pool_transient:
                    _dealloc_transient_pool(dec_pool)
                if hasattr(getattr(model, "store", None), "live"):
                    model.store.live.clear()
                gc.collect()
            print(
                f"[ced] decoder L20..39 passes={len(dec_passes)} pool={dec_pool_n} tok={dec_tokens} in {time.perf_counter() - t_dec0:.2f}s",
                file=sys.stderr,
                flush=True,
            )

        model.pos = M
        model.ids = list(full_ids[:M])

        # Persist captured 128-aligned checkpoints (`p_full` with 40 full rings + stride points with 20 encoder rings)
        if self.enable_kv_cache and ckpt_rings:
            hash_map = dict(compute_prefix_hashes(full_ids[:M], BLOCK_TOKENS))
            pending_ckpts: list[tuple[int, str, int, dict[int, np.ndarray]]] = []
            for c_pos in sorted(ckpt_rings.keys()):
                r_dict = ckpt_rings[c_pos]
                n_r = TOTAL_LAYERS if len(r_dict) >= TOTAL_LAYERS else (ENC_LAYERS if len(r_dict) >= ENC_LAYERS else 0)
                if n_r == 0:
                    continue
                c_key = hash_map.get(c_pos)
                if c_key is None or self.kv_cache.has_key(c_key, c_pos):
                    continue
                pending_ckpts.append((c_pos, c_key, n_r, r_dict))
            if pending_ckpts:
                from mk.engine.longctx.prefix_kv import PrefixKVEntry

                max_c_pos, max_c_key, max_n_r, max_r_dict = pending_ckpts[-1]
                src_max = _read_global_kv_u16(model, max_c_pos)
                max_ring_list = [max_r_dict[L] for L in range(max_n_r)]
                if max_n_r == TOTAL_LAYERS and max_c_pos == p_full and getattr(model, "drafter", None) is not None:
                    import torch
                    from mesh import chip

                    for dblk in getattr(model.drafter, "blocks", ()):
                        t_bf16 = chip(dblk.attn.win)[0, 0].to(torch.bfloat16).contiguous()
                        max_ring_list.append(
                            np.frombuffer(t_bf16.view(torch.uint16).numpy().tobytes(), dtype=np.uint16).reshape(128, 512).copy()
                        )
                max_rings_u16 = np.stack(max_ring_list, axis=0)
                max_entry = self.kv_cache.build_entry_from_numpy(
                    full_ids[:max_c_pos], src_max, max_rings_u16, key=max_c_key
                )
                for c_pos, c_key, n_r, r_dict in pending_ckpts[:-1]:
                    rings_u16 = np.stack([r_dict[L] for L in range(n_r)], axis=0)
                    sub_src: dict[int, tuple[Any, Any]] = {}
                    for L in KV_SOURCE_LAYERS:
                        sub_nc = c_pos // KV_SOURCE_RATIOS[L]
                        ckv_m, ik_m = max_entry.src_kv[L]
                        if max_entry.codec == "fp4_890b":
                            sub_src[L] = (ckv_m[: sub_nc * 272], ik_m[: sub_nc * 84])
                        else:
                            sub_src[L] = (ckv_m[:sub_nc].copy(), ik_m[:sub_nc].copy())
                    sub_entry = PrefixKVEntry(
                        key=c_key,
                        pos=c_pos,
                        ids=list(full_ids[:c_pos]),
                        codec=max_entry.codec,
                        src_kv=sub_src,
                        rings_u16=np.ascontiguousarray(rings_u16, dtype=np.uint16).copy(),
                        created_at=max_entry.created_at,
                    )
                    self.kv_cache.put(sub_entry, persist_disk=False)
                self.kv_cache.put(max_entry, persist_disk=False)

        # ---- Phase 3: Final 1 or 2 prompt tokens (`full_ids[M:]`) through decode -> exact logits ----
        clear_s1_p32_caches_in_place(model.dev)
        if getattr(model, "tap", None) is not None:
            model.tap._next_pred = None
            model.tap._armed_vpred = False
            if hasattr(model.tap, "_clear_pred"):
                model.tap._clear_pred()
        rem_final = full_ids[M:]
        lg = self._run_short_continuation(model, rem_final)

        if self.enable_kv_cache and model.pos >= BLOCK_TOKENS and (model.pos % BLOCK_TOKENS) == 0:
            key_p = compute_prefix_hashes(model.ids[: model.pos], BLOCK_TOKENS)[-1][1]
            if not self.kv_cache.has_key(key_p, model.pos):
                self.kv_cache.capture_from_model(
                    model, model.pos, list(model.ids[: model.pos]), full_rings=True, key=key_p
                )

        elapsed = time.perf_counter() - t0_wall
        return lg, {
            "mode": "ced_prefill",
            "cache_source": cache_source,
            "prompt_tokens": total_len,
            "cached_tokens": cur_pos,
            "hit": round(cur_pos / max(1, total_len), 4),
            "encoded_tokens": M - cur_pos,
            "decoded_tail_tokens": dec_tokens + len(rem_final),
            "prefill_s": elapsed,
        }

    def ingest_dmk(
        self,
        dmk: Any,
        live_dmk_ids: list[int],
        ids: list[int],
        *,
        max_ctx: int = NATIVE_MAX_CTX,
        required_seq: int | None = None,
    ) -> tuple[int, list[int], dict[str, Any]]:
        """Ingest full prompt `ids` into `DMKPersistentRunner`, returning `(first_tok, committed_ids, stats)`.

        Implements a 4-tier hierarchy for `MK_DMK=1` workstation serving:
          1. Live on-card `dmk.store.kv_t` prefix match (`live_dmk_ids` exact extension at any `pos <= max_ctx`
             or short `<= 128` ring-valid even LCP) — `0 ms` restore, zero kernel restart.
          2. Persistent 2-tier RAM+NVMe `PrefixKVCache` restore into `dmk.store.kv_t` via `{AUX}` CQ.
          3. Direct persistent C++ DMK walk (`dmk.prefill_walk`) when uncached delta `<= dmk_walk_max`
             (capturing 128-aligned `PrefixKVCache` checkpoints at `M_128` along the way).
          4. Batched 1-layer-at-a-time streamed CED prefill (`L0..19 + kv20` + bounded `128`-tok `L20..39` tail)
             on `dmk.mesh` -> `dmk.store.kv_t` handoff + short tail walk for cold `4K`..`1M` prompts,
             elastically expanding `dmk.store.kv_t` on demand when `required_seq > dmk.store.max_seq`.
        """
        t0_wall = time.perf_counter()
        full_ids = [int(t) for t in ids]
        if not full_ids:
            full_ids = [0]
        eff_max_ctx = int(max_ctx)
        if len(full_ids) > eff_max_ctx:
            raise ValueError(f"Prompt length {len(full_ids)} exceeds max_ctx={eff_max_ctx}")

        total_len = len(full_ids)
        eff_req_seq = min(
            eff_max_ctx,
            max(total_len, int(required_seq) if required_seq is not None else total_len),
        )
        dmk_walk_max = int(os.environ.get("OVERHANG_DMK_WALK_MAX", "768"))
        use_dmk_ced = os.environ.get("OVERHANG_DMK_CED", "1") != "0"

        cur_pos = 0
        cache_source = "cold"
        live_len = len(live_dmk_ids)

        # Tier 1: Live on-card `dmk.store.kv_t` prefix match
        if 0 < live_len < total_len and full_ids[:live_len] == live_dmk_ids:
            cur_pos = live_len
            cache_source = "device_live"
            if len(getattr(dmk.engram_hasher, "hist", ())) != cur_pos:
                dmk.engram_hasher.seed_prompt(full_ids[:cur_pos], start_pos=0)
        elif 0 < live_len <= BLOCK_TOKENS:
            lcp = 0
            lim = min(live_len, total_len - 1)
            while lcp < lim and live_dmk_ids[lcp] == full_ids[lcp]:
                lcp += 1
            lcp_even = (lcp // 2) * 2
            if lcp_even > 0:
                cur_pos = lcp_even
                cache_source = "device_live"
                dmk.engram_hasher.seed_prompt(full_ids[:cur_pos], start_pos=0)

        M_128 = ((total_len - 1) // BLOCK_TOKENS) * BLOCK_TOKENS
        cand = None
        if self.enable_kv_cache and M_128 >= BLOCK_TOKENS:
            cand = self.kv_cache.lookup_longest(full_ids, max_pos=M_128)

        # Tier 2: Persistent `PrefixKVCache` restore into `dmk.store.kv_t`
        if cand is not None and cand.pos > cur_pos:
            if cand.has_full_rings and (total_len - cand.pos <= dmk_walk_max or not use_dmk_ced):
                if eff_req_seq > int(dmk.store.max_seq):
                    ensure_dmk_kv_capacity(
                        dmk,
                        eff_req_seq,
                        preserve_seq_len=0,
                        max_native_ctx=eff_max_ctx,
                        skip_zero_if_overwritten=True,
                    )
                self.kv_cache.restore_to_dmk(dmk, cand, require_full_rings=True)
                cur_pos = int(cand.pos)
                cache_source = "kv_cache"

        # Tier 3: Direct persistent C++ DMK walk for short prompts / multi-turn deltas
        if (total_len - cur_pos) <= dmk_walk_max or M_128 < BLOCK_TOKENS or not use_dmk_ced:
            if eff_req_seq > int(dmk.store.max_seq):
                ensure_dmk_kv_capacity(
                    dmk,
                    eff_req_seq,
                    preserve_seq_len=cur_pos,
                    max_native_ctx=eff_max_ctx,
                )
            if not getattr(dmk, "_running", False):
                if int(getattr(dmk, "total_misses_paged", 0)) > int(getattr(dmk, "_upload_misses_snap", 0)):
                    dmk._mx_pool_uploaded = False
                dmk.start()
                dmk._upload_misses_snap = int(getattr(dmk, "total_misses_paged", 0))
            if cur_pos == 0:
                dmk.engram_hasher.reset()
            walk_start = cur_pos
            if self.enable_kv_cache and M_128 >= BLOCK_TOKENS and cur_pos < M_128:
                key_m = compute_prefix_hashes(full_ids[:M_128], BLOCK_TOKENS)[-1][1]
                if not self.kv_cache.has_key(key_m, M_128):
                    for idx, tid in enumerate(full_ids[cur_pos:M_128]):
                        dmk.step(int(tid), cur_pos + idx, skip_head=True, want_logits=False)
                    self.kv_cache.capture_from_dmk(dmk, M_128, list(full_ids[:M_128]), key=key_m)
                    walk_start = M_128
            first_tok, _, _, _ = dmk.prefill_walk(full_ids[walk_start:], start_pos=walk_start, want_logits=False)
            elapsed = time.perf_counter() - t0_wall
            return int(first_tok), list(full_ids), {
                "mode": "dmk_walk",
                "cache_source": cache_source,
                "prompt_tokens": total_len,
                "cached_tokens": cur_pos,
                "hit": round(cur_pos / max(1, total_len), 4),
                "encoded_tokens": 0,
                "decoded_tail_tokens": total_len - cur_pos,
                "prefill_s": elapsed,
            }

        # Tier 4: Long uncached prompt -> 1-layer-at-a-time streamed batched CED on `dmk.mesh` -> `dmk.store.kv_t`
        return self._run_dmk_streamed_ced_handoff(
            dmk,
            full_ids,
            cand,
            max_ctx=eff_max_ctx,
            required_seq=eff_req_seq,
            t0_wall=t0_wall,
        )

    def _run_dmk_streamed_ced_handoff(
        self,
        dmk: Any,
        full_ids: list[int],
        cand: Any,
        *,
        max_ctx: int,
        required_seq: int | None = None,
        t0_wall: float,
    ) -> tuple[int, list[int], dict[str, Any]]:
        """Stream 1-layer-at-a-time batched `ttnn` CED prefill on `dmk.mesh`, hand off KV to `dmk.store.kv_t`,
        re-arm persistent C++ DMK, and walk the final `1..128` tail tokens."""
        _ensure_dsv41_paths_and_env()
        import ttnn
        import mesh as _mesh
        from csa import Shared
        from mk.engine.longctx.prefix_kv import sync_kv_arrays_to_dmk_store

        _mesh.MESH_EPOCH += 1

        total_len = len(full_ids)
        M = ((total_len - 1) // BLOCK_TOKENS) * BLOCK_TOKENS
        assert M >= BLOCK_TOKENS
        t0_ced = max(0, M - int(getattr(self, "ced_tail", BLOCK_TOKENS)))

        cur_pos = 0
        cur_has_full_rings = False
        cache_source = "cold"
        init_entry = None
        if cand is not None and 0 < int(cand.pos) <= M and (int(cand.pos) % BLOCK_TOKENS) == 0:
            if int(cand.pos) <= t0_ced or bool(cand.has_full_rings):
                cur_pos = int(cand.pos)
                cur_has_full_rings = bool(cand.has_full_rings)
                cache_source = "kv_cache"
                init_entry = cand

        eff_pass_size = min(self.pass_size, 4096)
        eff_pass_size = max(BLOCK_TOKENS, (eff_pass_size // BLOCK_TOKENS) * BLOCK_TOKENS)
        if cur_pos == M and cur_has_full_rings:
            enc_passes: list[tuple[int, int, bool]] = []
            dec_passes: list[tuple[int, int, bool]] = []
            dec_start = M
        elif cur_pos <= t0_ced:
            enc_passes = []
            canon_steps = [s for s in (4096, 2048, 1024, 512, 256, 128) if s <= eff_pass_size]
            if not canon_steps or canon_steps[0] != eff_pass_size:
                canon_steps = [eff_pass_size] + [s for s in canon_steps if s < eff_pass_size]
            p = cur_pos
            while p < M:
                rem_span = M - p
                step_s = next((s for s in canon_steps if s <= rem_span), BLOCK_TOKENS)
                p_end = min(p + step_s, M)
                enc_passes.append((p, p_end, True))
                p = p_end
            dec_passes = [(t0_ced, M, False)] if t0_ced < M else []
            dec_start = t0_ced
        else:
            enc_passes = [(cur_pos, M, True)]
            dec_passes = [(cur_pos, M, True)]
            dec_start = cur_pos

        # 1. Stop persistent DMK and temporarily borrow L1 `arena_t` + `K` tail DRAM `mx_slot_ts`
        if getattr(dmk, "_running", False):
            dmk.stop(verify_completion=False)
        ttnn.synchronize_device(dmk.mesh)

        eff_req_seq = min(
            int(max_ctx),
            max(total_len, int(required_seq) if required_seq is not None else total_len),
        )
        ced_max_pos = max(1024, -(-max(M, cur_pos) // 1024) * 1024)

        store = dmk.store
        orig_n_mx = int(len(store.mx_slot_ts))
        saved_mx_spec = store.mx_slot_ts[-1].spec if orig_n_mx > 0 else None
        saved_arena_spec = dmk.arena_t.spec if getattr(dmk, "arena_t", None) is not None else None

        if getattr(dmk, "arena_t", None) is not None:
            ttnn.deallocate(dmk.arena_t)
            dmk.arena_t = None

        if "OVERHANG_DMK_CED_DRAM_MB" in os.environ:
            want_dram_mb = int(os.environ["OVERHANG_DMK_CED_DRAM_MB"])
        else:
            kv_src_mb = -(-(ced_max_pos * 3200) // (12 << 20))
            want_dram_mb = max(260, 220 + kv_src_mb)
        free_b = _dram_free_bytes_per_bank(dmk.mesh) or (8 << 20)
        need_b = max(0, (want_dram_mb << 20) - int(free_b))
        slot_stride_b = max(1, int(store.mx_slot_stride))
        borrow_k = min(max(0, orig_n_mx - 240), -(-need_b // slot_stride_b)) if orig_n_mx > 240 else 0
        if borrow_k > 0:
            keep_n = orig_n_mx - borrow_k
            for sl_t in store.mx_slot_ts[keep_n:]:
                ttnn.deallocate(sl_t)
            del store.mx_slot_ts[keep_n:]
            dmk._mx_pool_uploaded = False
        gc.collect()
        ttnn.synchronize_device(dmk.mesh)

        adapter: _OnDemandDMKModelAdapter | None = None
        src_u16: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        rings_u16: np.ndarray | None = None
        try:
            adapter = _OnDemandDMKModelAdapter(dmk.mesh, max_ctx=ced_max_pos, init_entry=init_entry)
            if cur_pos > 0:
                adapter.engram_host.hist = (
                    adapter.engram_host.token_map[np.asarray(full_ids[:cur_pos])].astype(np.int64).tolist()
                )
            else:
                adapter.engram_host.hist = []

            persist_addrs = adapter.persist_addrs
            ckpt_rings: dict[int, dict[int, np.ndarray]] = {M: {}}
            drop_page_cache = os.environ.get("OVERHANG_DROP_PREFILL_CACHE", "0") == "1"
            experts_dir = getattr(adapter.store, "dir", "")
            tail_x_list: list[Any] = []
            tail_pre_list: list[Any] = []

            t_enc0 = time.perf_counter()
            if enc_passes:
                if "OVERHANG_CED_ENC_WINDOW" in os.environ:
                    max_enc_win = int(os.environ["OVERHANG_CED_ENC_WINDOW"])
                else:
                    max_enc_win = 2048 if M > 262144 else (4096 if M > 131072 else 8704)
                enc_windows: list[list[tuple[int, int, bool]]] = []
                w_idx = 0
                while w_idx < len(enc_passes):
                    w_end = w_idx + 1
                    w_tok = enc_passes[w_idx][1] - enc_passes[w_idx][0]
                    while (
                        w_end < len(enc_passes)
                        and w_tok + (enc_passes[w_end][1] - enc_passes[w_end][0]) <= max_enc_win
                    ):
                        w_tok += enc_passes[w_end][1] - enc_passes[w_end][0]
                        w_end += 1
                    enc_windows.append(enc_passes[w_idx:w_end])
                    w_idx = w_end

                enc_fmt = adapter.store.fmt(0)
                enc_pool, enc_pool_transient = self._alloc_transient_pool_if_needed(
                    adapter, enc_fmt, total_tokens=min(max_enc_win, max(128, M - cur_pos))
                )
                try:
                    for wi, win_passes in enumerate(enc_windows):
                        win_tok = sum(pe - ps for ps, pe, _ in win_passes)
                        shard_x_on_mesh = win_tok >= 1024
                        x_list = []
                        pre_list = []
                        hid_list = []
                        for p_start, p_end, _ in win_passes:
                            chunk_ids = full_ids[p_start:p_end]
                            x_dev = adapter._embed(chunk_ids)
                            if shard_x_on_mesh:
                                x_sh = ttnn.mesh_partition(x_dev, dim=3)
                                ttnn.deallocate(x_dev)
                                x_list.append(x_sh)
                            else:
                                x_list.append(x_dev)
                            pre_list.append(adapter._pre0(len(chunk_ids)))
                            hid_list.append(adapter.engram_host.hash_ids(chunk_ids, p_start))

                        is_last_win = wi == len(enc_windows) - 1
                        next_first_L = (ENC_LAYERS if dec_passes else None) if is_last_win else 0
                        x_list, pre_list = self._run_layers_streamed(
                            model=adapter,
                            layer_range=range(0, ENC_LAYERS),
                            passes=win_passes,
                            x_list=x_list,
                            pre_list=pre_list,
                            hid_list=hid_list,
                            pool=enc_pool,
                            pool_fmt=enc_fmt,
                            kv_ready=False,
                            ckpt_rings=ckpt_rings,
                            persist_addrs=persist_addrs,
                            experts_dir=experts_dir,
                            drop_page_cache=drop_page_cache,
                            mh_parts=None,
                            next_stage_first_layer=next_first_L,
                            page_x_to_host=False,
                            shard_x_on_mesh=shard_x_on_mesh,
                        )

                        sh_kv = _reset_shared_in_place(Shared())
                        lyr20 = adapter._acquire_layer(ENC_LAYERS)
                        try:
                            for k, (p_start, p_end, _) in enumerate(win_passes):
                                adapter.where = f"dmk-ced kv-source pass@{p_start} s={p_end - p_start}"
                                if shard_x_on_mesh:
                                    x_k = ttnn.all_gather(x_list[k], dim=3)
                                    ttnn.deallocate(x_list[k])
                                else:
                                    x_k = x_list[k]
                                x_list[k] = None
                                lyr20.prefill(
                                    x_k,
                                    pre_list[k],
                                    sh_kv,
                                    adapter.store.get,
                                    None,
                                    start_pos=p_start,
                                    kv_only=True,
                                )
                                _dealloc_shared_pass(sh_kv, persist_addrs)
                                if p_end > dec_start:
                                    rel = max(0, dec_start - p_start)
                                    if rel:
                                        tx = x_k[:, :, rel:, :]
                                        tp = pre_list[k][:, :, rel:, :]
                                        ttnn.deallocate(x_k)
                                        ttnn.deallocate(pre_list[k])
                                        tail_x_list.append(tx)
                                        tail_pre_list.append(tp)
                                    else:
                                        tail_x_list.append(x_k)
                                        tail_pre_list.append(pre_list[k])
                                else:
                                    ttnn.deallocate(x_k)
                                    ttnn.deallocate(pre_list[k])
                        finally:
                            _dealloc_shared_pass(sh_kv, persist_addrs)
                            adapter._release_layer(ENC_LAYERS, snap_win=False)
                        x_list.clear()
                        pre_list.clear()
                finally:
                    if enc_pool_transient:
                        _dealloc_transient_pool(enc_pool)
                    adapter.store.live.clear()
                    gc.collect()
                print(
                    f"[dmk-ced] encoder L0..19+kv20 windows={len(enc_windows)} passes={len(enc_passes)} tok={M - cur_pos} in {time.perf_counter() - t_enc0:.2f}s",
                    file=sys.stderr,
                    flush=True,
                )

            t_dec0 = time.perf_counter()
            if dec_passes:
                dec_fmt = adapter.store.fmt(ENC_LAYERS)
                dec_pool, dec_pool_transient = self._alloc_transient_pool_if_needed(
                    adapter, dec_fmt, total_tokens=max(128, M - dec_start)
                )
                try:
                    tail_x_list, tail_pre_list = self._run_layers_streamed(
                        model=adapter,
                        layer_range=range(ENC_LAYERS, TOTAL_LAYERS),
                        passes=dec_passes,
                        x_list=tail_x_list,
                        pre_list=tail_pre_list,
                        hid_list=None,
                        pool=dec_pool,
                        pool_fmt=dec_fmt,
                        kv_ready=True,
                        ckpt_rings=ckpt_rings,
                        persist_addrs=persist_addrs,
                        experts_dir=experts_dir,
                        drop_page_cache=drop_page_cache,
                        mh_parts=None,
                        next_stage_first_layer=None,
                    )
                    for tx, tp in zip(tail_x_list, tail_pre_list):
                        ttnn.deallocate(tx)
                        ttnn.deallocate(tp)
                    tail_x_list.clear()
                    tail_pre_list.clear()
                finally:
                    if dec_pool_transient:
                        _dealloc_transient_pool(dec_pool)
                    adapter.store.live.clear()
                    gc.collect()
                print(
                    f"[dmk-ced] decoder L20..39 passes={len(dec_passes)} tok={M - dec_start} in {time.perf_counter() - t_dec0:.2f}s",
                    file=sys.stderr,
                    flush=True,
                )

            src_u16, rings_u16 = adapter.extract_kv_arrays(M, ckpt_rings.get(M, {}))
        finally:
            if adapter is not None:
                adapter.close()
                adapter = None
            _dealloc_dsv41_module_caches(dmk.mesh)
            gc.collect()
            ttnn.synchronize_device(dmk.mesh)

            # 2. Elastically expand `dmk.store.kv_t` if `eff_req_seq > store.max_seq`, else restore `store.mx_slot_ts`
            if rings_u16 is not None and eff_req_seq > int(store.max_seq):
                ensure_dmk_kv_capacity(
                    dmk,
                    eff_req_seq,
                    preserve_seq_len=0,
                    max_native_ctx=int(max_ctx),
                    skip_zero_if_overwritten=True,
                )
            elif borrow_k > 0 and saved_mx_spec is not None:
                new_slots = [ttnn.allocate_tensor_on_device(saved_mx_spec, dmk.mesh) for _ in range(borrow_k)]
                kept_slots, extra_slots, slot_stride = _select_longest_constant_stride_run(
                    list(store.mx_slot_ts) + new_slots,
                    align_mult=TOTAL_LAYERS,
                )
                for extra_t in extra_slots:
                    ttnn.deallocate(extra_t)
                if len(kept_slots) < 240:
                    raise RuntimeError(f"Insufficient contiguous MX slots after CED restore: {len(kept_slots)}")
                prev_base = int(store.shared_dram_base)
                store.mx_slot_ts = kept_slots
                store.n_mx_slots = len(kept_slots)
                store.shared_dram_base = int(kept_slots[0].buffer_address())
                store.mx_slot_stride = int(slot_stride)
                if int(store.shared_dram_base) != prev_base:
                    try:
                        from mk.engine.decode.dmk_store import build_small_ldt_bank0
                    except ImportError:
                        from decode.dmk_store import build_small_ldt_bank0  # type: ignore[no-redef]

                    bank0_payload, store.patched_ldts = build_small_ldt_bank0(
                        res_dir=store.res_dir,
                        geom=store.geom,
                        dram_small_base=store.dram_ldt_base,
                        kv_layout=store.kv_layout,
                        shared_dram_base=store.shared_dram_base,
                    )
                    small_pages_b0 = int(bank0_payload.shape[1])
                    small_img = np.zeros((8, 12 * small_pages_b0, 1024), dtype=np.uint16)
                    small_img[:, 0::12, :] = bank0_payload
                    h_small = ttnn.from_torch(
                        store.torch.from_numpy(small_img),
                        dtype=ttnn.uint16,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        mesh_mapper=ttnn.ShardTensorToMesh(store.mesh, dim=0),
                    )
                    ttnn.copy_host_to_device_tensor(h_small, store.small_ldt_t)
                    dmk._mpd = None
                    dmk._warm_dir_blobs = None
                if len(kept_slots) != orig_n_mx:
                    if isinstance(getattr(dmk, "_zc_cache", None), dict):
                        dmk._zc_cache.clear()
                    if isinstance(getattr(dmk, "_zc_list", None), list):
                        dmk._zc_list = [None] * len(dmk._zc_list)
                    if hasattr(dmk, "_zc_pager_ptr"):
                        dmk._zc_pager_ptr = 0
                    if hasattr(dmk, "_eg_pager_ptr"):
                        dmk._eg_pager_ptr = 0
                    dmk._plib.pager_free(dmk._pager_ptr)
                    dmk._pager_ptr = dmk._plib.pager_new(int(len(kept_slots)), 0x5EA71401, dmk.PAGER_WINDOW)
                    from mk.engine.longctx.prefix_kv import _resolve_mx_store_dir

                    mx_dir_b = _resolve_mx_store_dir().encode("utf-8")
                    rc_mx = int(dmk._plib.pager_open_mx_store_fast(dmk._pager_ptr, mx_dir_b, 0))
                    assert rc_mx == 0, f"pager_open_mx_store_fast after slot resize failed rc={rc_mx}"
                    if hasattr(dmk, "_sync_pager_after_reopen"):
                        dmk._sync_pager_after_reopen()
                    elif getattr(dmk, "zero_copy_mx", False) and hasattr(dmk, "_probe_zero_copy"):
                        try:
                            dmk.zero_copy_mx = bool(dmk._probe_zero_copy())
                        except Exception:
                            dmk.zero_copy_mx = False
                    dmk._mpd = None
                    dmk._warm_dir_blobs = None
                dmk._mx_pool_uploaded = False

            if getattr(dmk, "arena_t", None) is None and saved_arena_spec is not None:
                dmk.arena_t = ttnn.allocate_tensor_on_device(saved_arena_spec, dmk.mesh)
                new_arena_addr = int(dmk.arena_t.buffer_address())
                if new_arena_addr != int(dmk.arena_addr):
                    dmk.arena_addr = new_arena_addr
                    dmk._mpd = None
            ttnn.synchronize_device(dmk.mesh)

        assert rings_u16 is not None
        if self.enable_kv_cache:
            key_m = compute_prefix_hashes(full_ids[:M], BLOCK_TOKENS)[-1][1]
            if not self.kv_cache.has_key(key_m, M):
                entry_m = self.kv_cache.build_entry_from_numpy(full_ids[:M], src_u16, rings_u16, key=key_m)
                self.kv_cache.put(entry_m, persist_disk=False)

        # 3. Hand off `M` KV state into `dmk.store.kv_t`, re-launch persistent DMK, and walk `full_ids[M:]`
        sync_kv_arrays_to_dmk_store(dmk, src_u16, rings_u16, M)
        dmk.engram_hasher.seed_prompt(full_ids[:M], start_pos=0)
        dmk.start()
        dmk._upload_misses_snap = int(getattr(dmk, "total_misses_paged", 0))
        first_tok, _, _, _ = dmk.prefill_walk(full_ids[M:], start_pos=M, want_logits=False)
        elapsed = time.perf_counter() - t0_wall
        return int(first_tok), list(full_ids), {
            "mode": "dmk_ced_prefill",
            "cache_source": cache_source,
            "prompt_tokens": total_len,
            "cached_tokens": cur_pos,
            "hit": round(cur_pos / max(1, total_len), 4),
            "encoded_tokens": M - cur_pos,
            "decoded_tail_tokens": (M - dec_start) + (total_len - M),
            "prefill_s": elapsed,
        }


def _ensure_dsv41_paths_and_env() -> str:
    """Ensure `dsv41/{tt,,ref}`, `DSV41_ROOT`, and `DSV41_SNAP` are populated for standalone DMK callers."""
    import glob

    default_dsv = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "dsv41",
    )
    dsv_root = os.environ.get("DSV41_ROOT", default_dsv)
    if not os.path.isdir(dsv_root):
        dsv_root = default_dsv
    os.environ["DSV41_ROOT"] = dsv_root
    for sub in ("tt", "", "ref"):
        p = os.path.join(dsv_root, sub) if sub else dsv_root
        if p not in sys.path:
            sys.path.insert(0, p)

    snap_cur = os.environ.get("DSV41_SNAP", "")
    if not snap_cur or not glob.glob(os.path.expanduser(snap_cur)):
        for cand_glob in (
            os.path.expanduser("~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*"),
            "/host_home/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*",
        ):
            matches = sorted(glob.glob(cand_glob))
            if matches:
                os.environ["DSV41_SNAP"] = matches[-1]
                break
    return dsv_root


def _dealloc_nested_tensors(obj: Any, seen: set[int] | None = None) -> None:
    import ttnn

    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return
    seen.add(oid)
    if isinstance(obj, ttnn.Tensor):
        try:
            ttnn.deallocate(obj)
        except Exception:
            pass
    elif isinstance(obj, dict):
        for v in list(obj.values()):
            _dealloc_nested_tensors(v, seen)
    elif isinstance(obj, (list, tuple, set)):
        for v in list(obj):
            _dealloc_nested_tensors(v, seen)


def _dealloc_dsv41_module_caches(dev: Any) -> None:
    """Free any device buffers cached in `dsv41/tt/{rope,rope_cache_op,mesh}` on `dev` without closing `dev`."""
    import mesh as _mesh
    import rope as _rope
    import rope_cache_op as _rco
    from mk.engine.longctx import prefix_kv as _pkv

    for cache_dict in (
        getattr(_rope, "_T", None),
        getattr(_rco, "_DEV_BUFS", None),
        getattr(_rco, "_QKV_BUFS", None),
        getattr(_rco, "_ROWS", None),
        getattr(_rco, "_P32", None),
        getattr(_rco, "_P32_MULTI", None),
        getattr(_rco, "_HUBXY", None),
        getattr(_rco, "_FOLD_BUFS", None),
    ):
        if isinstance(cache_dict, dict) and cache_dict:
            _dealloc_nested_tensors(cache_dict)
            cache_dict.clear()
    if hasattr(_rco, "_clear_dev_caches"):
        _rco._clear_dev_caches()
    if getattr(_mesh, "MV", None) is not None:
        _dealloc_nested_tensors(getattr(_mesh.MV, "__dict__", {}))
        _mesh.MV = None
    if getattr(_mesh, "ROWNORM", None) is not None:
        _dealloc_nested_tensors(getattr(_mesh.ROWNORM, "__dict__", {}))
        _mesh.ROWNORM = None
    _pkv._HOST_ZERO_CACHE.clear()


class _OnDemandDMKModelAdapter:
    """Single-layer-resident `dsv41` adapter on `dmk.mesh` (`~4.8 MB/bank` active weights instead of `192 MB/bank`)."""

    def __init__(self, dev: Any, max_ctx: int, init_entry: Any = None) -> None:
        import torch
        import ttnn
        from ckpt import Checkpoint
        from engram import EngramHost
        from mesh import to_dev
        from moe import Slots
        from store import ExpertStore
        from weights import Residents

        self.dev = dev
        self.max_ctx = int(max_ctx)
        self.n_layers = TOTAL_LAYERS
        self.ck = Checkpoint()
        self.R = Residents(dev, self.ck)
        self.store = ExpertStore("mixed")
        fmts = {self.store.fmt(L) for L in range(TOTAL_LAYERS)}
        self.slots = {f: Slots(dev, ttnn.bfloat4_b if f == "bfp4" else ttnn.bfloat8_b) for f in fmts}
        self.pools: dict[str, Any] = {}
        self.mx = None
        self.drafter = None
        self.spark_targets = ()
        self.where = "dmk-ced-init"

        default_dsv = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
            "dsv41",
        )
        dsv_root = os.environ.get("DSV41_ROOT", default_dsv)
        if not os.path.isdir(dsv_root):
            dsv_root = default_dsv
        self.engram_host = EngramHost(self.ck, os.path.join(dsv_root, "weights", "engram_hash.npz"))
        self.engram: dict[int, Any] = {}
        eb, _, es = self.ck.raw("embed.weight")
        self.embed = torch.from_numpy(eb).view(torch.bfloat16).view(es)

        self.host_rings_u16 = np.zeros((TOTAL_LAYERS, BLOCK_TOKENS, 512), dtype=np.uint16)
        self.host_rings_valid = [False] * TOTAL_LAYERS
        self._src_kv_dev: dict[int, dict[str, Any]] = {}
        self.persist_addrs: set[int] = set()
        self._active_layers: dict[int, Any] = {}

        if init_entry is not None:
            from mk.engine.longctx.prefix_kv import bf16_bits_to_f32

            n_r = min(int(init_entry.rings_u16.shape[0]), TOTAL_LAYERS)
            for L in range(n_r):
                self.host_rings_u16[L] = init_entry.rings_u16[L].copy()
                self.host_rings_valid[L] = True
            for src in KV_SOURCE_LAYERS:
                ratio = KV_SOURCE_RATIOS[src]
                nmax = max(1024, -(-(self.max_ctx // ratio) // 1024) * 1024)
                ckv_u16, ik_u16 = init_entry.unpack_layer_bf16(src)
                n_c = int(ckv_u16.shape[0])
                ckv_full = torch.zeros((1, 1, nmax, 512), dtype=torch.float32)
                ik_full = torch.zeros((1, 1, nmax, 128), dtype=torch.float32)
                if n_c > 0:
                    ckv_full[0, 0, :n_c] = torch.from_numpy(bf16_bits_to_f32(ckv_u16))
                    ik_full[0, 0, :n_c] = torch.from_numpy(bf16_bits_to_f32(ik_u16))
                ckv_t = to_dev(dev, ckv_full)
                ckv_512 = ckv_t if nmax <= 512 else to_dev(dev, ckv_full[:, :, :512, :].contiguous())
                ik_t = to_dev(dev, ik_full)
                self._src_kv_dev[src] = {"ckv": ckv_t, "ckv_512": ckv_512, "ik": ik_t, "nmax": nmax}
                for t_p in (ckv_t, ckv_512, ik_t):
                    self.persist_addrs.add(int(t_p.buffer_address()))

    def _embed(self, ids: list[int]) -> Any:
        import torch
        import ttnn
        from mesh import to_dev

        rows = self.embed[torch.as_tensor(ids, dtype=torch.long)].float()
        one = to_dev(self.dev, rows.view(1, 1, rows.shape[0], 5120))
        return ttnn.concat([one] * 4, dim=1)

    def _pre0(self, s: int) -> Any:
        import torch
        from mesh import to_dev

        m = torch.zeros(1, 4, s, 1)
        m[:, 0] = 1.0
        return to_dev(self.dev, m)

    def _acquire_layer(self, L: int) -> Any:
        import torch
        import ttnn
        from engram import Engram
        from layer import Layer
        from mesh import rep
        from mk.engine.longctx.prefix_kv import bf16_bits_to_f32

        L = int(L)
        if L in self._active_layers:
            return self._active_layers[L]
        lyr = Layer(
            self.dev,
            self.R,
            L,
            max_pos=self.max_ctx,
            slots=self.slots[self.store.fmt(L)],
            sink_op=None,
            slot_cat=None,
            tap=None,
        )
        if self.host_rings_valid[L]:
            ring_f32 = torch.from_numpy(bf16_bits_to_f32(self.host_rings_u16[L])).view(1, 1, BLOCK_TOKENS, 512).contiguous()
            h_win = ttnn.from_torch(ring_f32, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep(self.dev))
            ttnn.copy_host_to_device_tensor(h_win, lyr.attn.win)
        if L in KV_SOURCE_LAYERS:
            a = lyr.attn
            if L in self._src_kv_dev:
                saved = self._src_kv_dev[L]
                for old_t in {getattr(a, "ckv", None), getattr(a, "ckv_512", None), getattr(a, "ik", None)}:
                    if old_t is not None and int(old_t.buffer_address()) not in self.persist_addrs:
                        ttnn.deallocate(old_t)
                a.ckv = saved["ckv"]
                a.ckv_512 = saved["ckv_512"]
                a.ik = saved["ik"]
            else:
                self._src_kv_dev[L] = {
                    "ckv": a.ckv,
                    "ckv_512": a.ckv_512,
                    "ik": a.ik,
                    "nmax": int(a.nmax),
                }
                for t_p in (a.ckv, a.ckv_512, a.ik):
                    if t_p is not None:
                        self.persist_addrs.add(int(t_p.buffer_address()))
        if L in (1, 14):
            self.engram[L] = Engram(self.dev, lyr.w)
        self._active_layers[L] = lyr
        return lyr

    def _release_layer(self, L: int, *, snap_win: bool = True) -> None:
        import ttnn

        L = int(L)
        lyr = self._active_layers.pop(L, None)
        if lyr is None:
            return
        if snap_win and getattr(lyr.attn, "win", None) is not None:
            self.host_rings_u16[L] = _snap_ring_u16(lyr)
            self.host_rings_valid[L] = True

        eg = self.engram.pop(L, None)
        if eg is not None:
            for attr_e in ("qk", "rows1", "rows1_rm"):
                t_e = getattr(eg, attr_e, None)
                if isinstance(t_e, ttnn.Tensor):
                    try:
                        ttnn.deallocate(t_e)
                    except Exception:
                        pass

        slot_addrs: set[int] = set()
        for sl_obj in self.slots.values():
            for sl_d in sl_obj.s:
                slot_addrs.update(sl_d.get("addrs", ()))
            if getattr(sl_obj, "cat", None) is not None:
                slot_addrs.update(sl_obj.cat.get("addrs", ()))

        keep = self.persist_addrs | slot_addrs

        def _free_t(t_cand: Any) -> None:
            if isinstance(t_cand, ttnn.Tensor):
                try:
                    if int(t_cand.buffer_address()) not in keep:
                        ttnn.deallocate(t_cand)
                except Exception:
                    pass

        for w_val in list(lyr.w.values()):
            _free_t(w_val)
        lyr.w.clear()

        for hc in (lyr.hc_attn, lyr.hc_ffn):
            for attr_h in ("fn4", "scale", "base"):
                _free_t(getattr(hc, attr_h, None))
                setattr(hc, attr_h, None)

        _free_t(getattr(lyr.moe, "sh_w13", None))
        lyr.moe.sh_w13 = None

        a = lyr.attn
        for attr_a in ("win", "sink1"):
            _free_t(getattr(a, attr_a, None))
            setattr(a, attr_a, None)
        if isinstance(getattr(a, "_pad1", None), dict):
            for pv in list(a._pad1.values()):
                _free_t(pv)
            a._pad1.clear()
        if isinstance(getattr(a, "_st_bufs", None), tuple):
            for sb in a._st_bufs:
                _free_t(sb)
            a._st_bufs = None
            a.st = None
        if getattr(a, "_kv_pre", None) is not None:
            for kp in a._kv_pre:
                _free_t(kp)
            a._kv_pre = None

    def extract_kv_arrays(
        self,
        pos: int,
        ckpt_m: dict[int, np.ndarray],
    ) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], np.ndarray]:
        import torch
        from mesh import chip

        for L, ring_arr in ckpt_m.items():
            self.host_rings_u16[int(L)] = ring_arr
            self.host_rings_valid[int(L)] = True

        src_u16: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for L in KV_SOURCE_LAYERS:
            n_c = pos // KV_SOURCE_RATIOS[L]
            saved = self._src_kv_dev[L]
            ckv_dev = saved["ckv"]
            ik_dev = saved["ik"]
            ckv_sl = ckv_dev[:, :, :n_c, :] if n_c < int(ckv_dev.shape[2]) else ckv_dev
            ik_sl = ik_dev[:, :, :n_c, :] if n_c < int(ik_dev.shape[2]) else ik_dev
            c_bf16 = chip(ckv_sl)[0, 0, :n_c, :].to(torch.bfloat16).contiguous()
            i_bf16 = chip(ik_sl)[0, 0, :n_c, :].to(torch.bfloat16).contiguous()
            if ckv_sl is not ckv_dev:
                import ttnn
                ttnn.deallocate(ckv_sl)
            if ik_sl is not ik_dev:
                import ttnn
                ttnn.deallocate(ik_sl)
            src_u16[L] = (
                np.frombuffer(c_bf16.view(torch.uint16).numpy().tobytes(), dtype=np.uint16).reshape(n_c, 512).copy(),
                np.frombuffer(i_bf16.view(torch.uint16).numpy().tobytes(), dtype=np.uint16).reshape(n_c, 128).copy(),
            )
        return src_u16, self.host_rings_u16.copy()

    def close(self) -> None:
        import ttnn

        for L in list(self._active_layers.keys()):
            self._release_layer(L, snap_win=False)
        for saved in self._src_kv_dev.values():
            for k in ("ckv", "ckv_512", "ik"):
                t_s = saved.get(k)
                if isinstance(t_s, ttnn.Tensor):
                    try:
                        ttnn.deallocate(t_s)
                    except Exception:
                        pass
        self._src_kv_dev.clear()
        self.persist_addrs.clear()
        for sl_obj in self.slots.values():
            for sl_d in set(id(x) for x in sl_obj.s):
                pass
            seen_s: set[int] = set()
            for sl_d in sl_obj.s:
                if id(sl_d) in seen_s:
                    continue
                seen_s.add(id(sl_d))
                for pj in ("w1", "w3", "w2"):
                    if isinstance(sl_d.get(pj), ttnn.Tensor):
                        try:
                            ttnn.deallocate(sl_d[pj])
                        except Exception:
                            pass
                        sl_d[pj] = None
            if getattr(sl_obj, "cat", None) is not None:
                for pj in ("w1", "w3", "w2"):
                    if isinstance(sl_obj.cat.get(pj), ttnn.Tensor):
                        try:
                            ttnn.deallocate(sl_obj.cat[pj])
                        except Exception:
                            pass
                        sl_obj.cat[pj] = None
        self.slots.clear()
        self.store.live.clear()
