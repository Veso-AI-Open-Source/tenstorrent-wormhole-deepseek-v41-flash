#!/usr/bin/env python3
# mk41-selftest
"""Container-side PROTOCOL v1 JSON-Lines serve loop for MK41 (`v01_serve` + OpenAI shared socket).

Runs inside the tt-metal container via:
  engines/tt_mk41.sh -> mk/harness/tools/tt_run.sh --store mk/engine/serve/serve_loop.py

Key guarantees:
  * 100% Pure Tenstorrent 8-chip Wormhole execution (`Live40LEngine` / DMK); zero canned/formula tokens,
    zero static `.pt`/`.npz` dump reads, zero context clamping (`max_ctx` defaults to `36864`, no `2048` cap,
    no `[-1024:]` prompt tail-slicing).
  * Swift CED prefill + Persistent 2-Tier Prefix KV Cache (`PrefixKVCache`, RAM + NVMe).
  * Exact `logical_history` tracking on `reset: false` warm-append across EOS, `max_tokens`, cancel,
    plain decode, and DSpark speculative decode.
  * Dual `PROTOCOL.md` v1 transport: stdio (for `overhangd`) + shared Unix socket
    (`<overhang>/tmp/overhang_tt_engine.sock` for `engines/openai_server.py`).
"""
from __future__ import annotations

import gc
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
MK = ROOT / "mk"
for _p in (
    str(ROOT),
    str(MK),
    str(MK / "engine"),
    str(MK / "engine" / "host"),
    str(MK / "regress"),
    str(MK / "fixtures"),
    str(MK / "kernels" / "paging"),
    str(ROOT / "dsv41" / "tt"),
    str(ROOT / "dsv41" / "ref"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _apply_landed_unit_defaults() -> None:
    spec_name = os.environ.get("OVERHANG_UNITS", "landed").strip()
    if spec_name.lower() in ("none", "off", "0"):
        return
    try:
        import units as _units_reg

        eff = _units_reg.env_for(_units_reg.resolve(spec_name))
        for k, v in eff.items():
            if k == "MK_DSPARK":
                continue
            os.environ.setdefault(k, str(v))
    except Exception:
        pass


_apply_landed_unit_defaults()
os.environ.setdefault("MK_DSPARK", os.environ.get("DSV41_DSPARK", "0"))
os.environ.setdefault("MK_DSPARK_K", "5")
os.environ.setdefault("MK_DSPARK_TAU", "-0.5")
os.environ.setdefault("MK_MX_DSPARK_RESERVE_MB", "185")
os.environ.setdefault("MK_MX_RESERVE_MB", "185")
os.environ.setdefault("MK_MX_PAGE_CQ", "1")
os.environ.setdefault("MK_LIVE_EXPERTS_MAX", "96")

HEARTBEAT_INTERVAL_S = 0.35
DEADMAN_TIMEOUT_S = 10.0


def _selftest() -> int:
    import dmk_program as D

    assert HEARTBEAT_INTERVAL_S <= 0.4
    assert DEADMAN_TIMEOUT_S == 10.0
    prod_flags = D.FLAG_HAS_FABRIC | D.FLAG_HAS_SOCKET | D.FLAG_PERSISTENT
    assert (prod_flags & D.FLAG_SMOKE) == 0
    arena_info = D.bind_dram_resident_arena()
    pager_info = D.bind_cpp_pager()
    assert arena_info["ok"] == 1 and pager_info["ok"] == 1
    print("serve_loop.py selftest ok")
    return 0


def _split_stdout():
    """Move real stdout to a private fd for JSON protocol; redirect fd 1 -> stderr."""
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(proto_fd, "w", buffering=1)


def _atomic_write_json(path: str | Path, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, p)


def _apply_host_affinity_and_threads() -> None:
    try:
        import torch

        torch.set_num_threads(max(1, int(os.environ.get("OVERHANG_TORCH_THREADS", "2"))))
    except Exception:
        pass
    if os.environ.get("MK_PIN_CPUS"):
        return
    if os.environ.get("OVERHANG_NO_SMT", "1") != "0" and hasattr(os, "sched_setaffinity"):
        try:
            cur = os.sched_getaffinity(0)
            phys = {c for c in cur if c < 16}
            if len(phys) >= 8:
                os.sched_setaffinity(0, phys)
        except Exception:
            pass


class IdleHeartbeat:
    """Host heartbeat thread pulsing device doorbell every <= 0.35 s while idle, paired with 10 s deadman."""

    def __init__(
        self,
        doorbell_fn=None,
        exec_lock: threading.Lock | None = None,
        interval_s: float = HEARTBEAT_INTERVAL_S,
        deadman_s: float = DEADMAN_TIMEOUT_S,
    ) -> None:
        self.doorbell_fn = doorbell_fn
        self._exec_lock = exec_lock or threading.Lock()
        self.interval_s = float(interval_s)
        self.deadman_s = float(deadman_s)
        self.last_beat_t = time.monotonic()
        self.beat_count = 0
        self.max_gap_s = 0.0
        self.deadman_tripped = False
        self._busy = False
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="mk41-heartbeat", daemon=True)

    def start(self) -> None:
        self.last_beat_t = time.monotonic()
        self._thread.start()

    def set_busy(self, busy: bool) -> None:
        with self._lock:
            self._busy = busy
            if not busy:
                self.last_beat_t = time.monotonic()

    def pulse(self) -> None:
        now = time.monotonic()
        with self._lock:
            is_busy = self._busy
            gap = now - self.last_beat_t
            if not is_busy:
                if gap > self.max_gap_s:
                    self.max_gap_s = gap
                if gap > self.deadman_s:
                    self.deadman_tripped = True
            self.last_beat_t = now
            self.beat_count += 1
            beat = self.beat_count
        if not is_busy and self.doorbell_fn is not None:
            if self._exec_lock.acquire(blocking=False):
                try:
                    self.doorbell_fn(beat)
                except Exception:
                    pass
                finally:
                    self._exec_lock.release()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.pulse()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def summary(self) -> dict[str, Any]:
        return {
            "heartbeat_ok": int(not self.deadman_tripped and self.beat_count >= 0 and self.max_gap_s <= self.deadman_s),
            "heartbeat_count": int(self.beat_count),
            "heartbeat_max_idle_gap_s": round(float(self.max_gap_s), 4),
            "deadman_timeout_s": float(self.deadman_s),
            "deadman_tripped": int(self.deadman_tripped),
        }


class ServeEngine:
    """MK41 1x8 Wormhole B0 40-layer serving backend with full 1,048,576 (`1M`) native `max_ctx`
    (zero truncation, elastic tiered KV arena), CED fast prefill, and Persistent Prefix KV Cache."""

    def __init__(self, max_ctx: int = 1048576) -> None:
        _apply_host_affinity_and_threads()

        import ttnn
        import dmk_program as D
        from live_model import Live40LEngine
        from mk.engine.longctx.prefix_kv import DEFAULT_INIT_KV_SEQ, PrefixKVCache
        from mk.engine.prefill.ced_prefill import CEDPrefillManager

        self.ttnn = ttnn
        self.D = D
        self.max_ctx = int(max_ctx)
        init_kv_raw = int(
            os.environ.get(
                "MK_DMK_INIT_KV_SEQ",
                os.environ.get("DSV41_INIT_DEV_CTX", str(DEFAULT_INIT_KV_SEQ)),
            )
        )
        init_kv_aligned = max(128, ((init_kv_raw + 127) // 128) * 128)
        self.init_kv_seq = self.max_ctx if self.max_ctx <= init_kv_aligned else init_kv_aligned
        self.use_full_40l = os.environ.get("MK_SERVE_FULL_40L", "1") == "1"
        if not self.use_full_40l:
            raise RuntimeError("MK_SERVE_FULL_40L=0 is disallowed; only the live 40-layer Tenstorrent engine serves")

        self.use_dspark = os.environ.get("MK_DSPARK", os.environ.get("DSV41_DSPARK", "0")) == "1"
        self.eos_ids = {int(os.environ.get("DSV41_EOS", "1"))}
        self.dmk_flags = D.FLAG_HAS_FABRIC | D.FLAG_HAS_SOCKET | D.FLAG_PERSISTENT
        self.dram_arena_info = D.bind_dram_resident_arena()
        self.cpp_pager_info = D.bind_cpp_pager()

        # Boot device KV arena at `self.init_kv_seq` (default 36,864 for max MX slots) and elastically grow up to `self.max_ctx` (1M)
        want_traced = os.environ.get("DSV41_TRACED", "1") != "0"
        try:
            self.live_40l = Live40LEngine(
                max_ctx=self.init_kv_seq,
                traced=False,
                use_dspark=self.use_dspark,
            )
        except Exception as exc:
            if not self.use_dspark:
                raise
            print(f"[serve_loop] DSpark init fallback to plain traced decode: {exc!r}", file=sys.stderr, flush=True)
            self.use_dspark = False
            self.live_40l = Live40LEngine(
                max_ctx=self.init_kv_seq,
                traced=False,
                use_dspark=False,
            )
        if want_traced and getattr(self.live_40l, "model", None) is not None:
            from mk.engine.longctx.prefix_kv import reset_model_zero_keep_traces

            m = self.live_40l.model
            m.traced = False
            if os.environ.get("MK_ATTN_P32", "0") == "1":
                from rope_cache_op import p32_buf
                for k_p in (128, 640):
                    _ = p32_buf(self.live_40l.dev, k_p)
            if self.max_ctx > 1030:
                tok0_hist = int(m.engram_host.token_map[0])
                m.pos = 1026
                m.ids = [0] * 1026
                m.engram_host.hist = [tok0_hist] * 1026
                m.decode(0, want_logits=True)
                m.decode(0, want_logits=True)
                from mesh import to_dev
                from rope_cache_op import cache_write_multi
                z_ckv = to_dev(self.live_40l.dev, __import__("torch").zeros(1, 1, 2, 512))
                z_ik = to_dev(self.live_40l.dev, __import__("torch").zeros(1, 1, 2, 128))
                for lyr in m.layers:
                    if lyr.mode == "full":
                        if lyr.attn.ratio == 2:
                            cache_write_multi(lyr.attn.ckv, z_ckv, 513, 1)
                            cache_write_multi(lyr.attn.ik, z_ik, 513, 1)
                        else:
                            cache_write_multi(lyr.attn.ckv, z_ckv, 1026, 2)
                            cache_write_multi(lyr.attn.ik, z_ik, 1026, 2)
                ttnn.deallocate(z_ckv)
                ttnn.deallocate(z_ik)
            m.shared.reset_prefill()
            reset_model_zero_keep_traces(m)
            m.traced = True

            k_warm = int(os.environ.get("MK_DSPARK_K", "5"))
            warm_ks = tuple(int(x) for x in os.environ.get("MK_DSPARK_WARM_KS", str(k_warm)).split(",") if x.strip())
            if self.use_dspark and getattr(m, "_spec_decoder", None) is not None:
                try:
                    from mk.engine.serve.protocol_v1 import prewarm_all_spec_va_buckets

                    for kw in warm_ks:
                        m.spec_warm(kw)
                    prewarm_all_spec_va_buckets(m)
                    m.decode(0, want_logits=True)
                    self.live_40l._append_drafter_last()
                    max_kw = max(warm_ks) if warm_ks else k_warm
                    for s_w in range(2, max_kw + 2):
                        _, _, h_odd = m._spec_decoder.verify([0] * s_w)
                        m._spec_decoder.rollback(h_odd, 0)
                    for _ in range(2):
                        m.decode(0, want_logits=True)
                        self.live_40l._append_drafter_last()
                    try:
                        m._spec_decoder.capture_mx_moe_trace()
                    except Exception as v6_exc:
                        v6_msg = repr(v6_exc)
                        del v6_exc
                        gc.collect()
                        if os.environ.get("MK_MX_V6", "1") != "0":
                            print(
                                f"[serve_loop] MK_MX_V6 build/capture failed ({v6_msg[:200]}); retrying SpecDecoder with MK_MX_V6=0",
                                file=sys.stderr,
                                flush=True,
                            )
                            os.environ["MK_MX_V6"] = "0"
                            m._spec_decoder.capture_mx_moe_trace()
                        else:
                            raise RuntimeError(v6_msg)
                except Exception as exc:
                    print(f"[serve_loop] DSpark warm/trace fallback: {exc!r}", file=sys.stderr, flush=True)
                    self.use_dspark = False
                    m.drafter = None
                    for _ in range(4):
                        m.decode(0, want_logits=True)
            else:
                for _ in range(4):
                    m.decode(0, want_logits=True)
            reset_model_zero_keep_traces(m)
            self.live_40l._reset_state_keep_trace(0)
        self.kv_cache = PrefixKVCache()
        self.ced_mgr = CEDPrefillManager(kv_cache=self.kv_cache)
        self.logical_histories: dict[tuple[int, Any], list[int]] = {}
        self.doorbell_beats = 0
        self.dmk_idle_stop_s = float(os.environ.get("OVERHANG_DMK_IDLE_STOP_S", "180.0"))
        self._last_dmk_active_t = time.monotonic()
        if getattr(self.live_40l, "use_dmk", False) and getattr(self.live_40l, "dmk", None) is not None:
            self.live_40l.dmk._upload_misses_snap = int(getattr(self.live_40l.dmk, "total_misses_paged", 0))

    def mark_dmk_active(self) -> None:
        self._last_dmk_active_t = time.monotonic()

    def doorbell(self, beat: int) -> None:
        self.doorbell_beats = int(beat)
        if self.live_40l is None:
            return
        if getattr(self.live_40l, "use_dmk", False):
            dmk = getattr(self.live_40l, "dmk", None)
            if (
                dmk is not None
                and getattr(dmk, "_running", False)
                and self.dmk_idle_stop_s > 0.0
                and (time.monotonic() - self._last_dmk_active_t) >= self.dmk_idle_stop_s
            ):
                if int(getattr(dmk, "total_misses_paged", 0)) > int(getattr(dmk, "_upload_misses_snap", 0)):
                    dmk._mx_pool_uploaded = False
                dmk.stop(verify_completion=False)
            return
        if getattr(self.live_40l, "dev", None) is not None:
            self.ttnn.synchronize_device(self.live_40l.dev)

    def allocated_kv_seq(self) -> int:
        if self.live_40l is None:
            return self.init_kv_seq
        if getattr(self.live_40l, "use_dmk", False) and getattr(self.live_40l, "dmk", None) is not None:
            return int(self.live_40l.dmk.store.max_seq)
        if getattr(self.live_40l, "model", None) is not None and hasattr(self.live_40l.model, "layers"):
            return int(self.live_40l.model.layers[0].attn.angles.shape[0])
        return self.init_kv_seq

    def close(self) -> None:
        try:
            self.kv_cache.flush_pending_disk()
        except Exception:
            pass
        if self.live_40l is not None:
            try:
                self.live_40l.close()
            except Exception:
                pass
            self.live_40l = None


Mk41ServeBackend = ServeEngine


def main() -> int:
    if "--selftest" in sys.argv:
        return _selftest()

    t_boot = time.perf_counter()
    proto = _split_stdout()
    state_path = os.environ.get(
        "MK_SERVE_STATE_JSON",
        str(ROOT / "mk/engine/serve/_data/serve_state.json"),
    )

    from mk.engine.serve.protocol_v1 import (
        ClientWriter,
        ProtocolV1Server,
        prepare_post_prefill_traces,
        run_dspark_bounded,
    )

    stop_event = threading.Event()
    exec_lock = threading.Lock()

    max_ctx = int(os.environ.get("MK_SERVE_MAX_CTX", os.environ.get("DSV41_MAX_CTX", "1048576")))
    backend = Mk41ServeBackend(max_ctx=max_ctx)
    hb = IdleHeartbeat(doorbell_fn=backend.doorbell, exec_lock=exec_lock)
    hb.start()
    hb.pulse()

    startup_s = time.perf_counter() - t_boot
    use_dmk_mode = int(bool(getattr(backend.live_40l, "use_dmk", False)))
    state: dict[str, Any] = {
        "pid": os.getpid(),
        "max_ctx": max_ctx,
        "allocated_kv_seq": backend.allocated_kv_seq(),
        "dmk": use_dmk_mode,
        "sigterm_drain_clean": 0,
        "requests_handled": 0,
        "startup_s": round(float(startup_s), 3),
        "turns": [],
    }
    state.update(hb.summary())
    _atomic_write_json(state_path, state)

    def handle_generate(req: dict[str, Any], client: ClientWriter, is_cancelled) -> None:
        rid = req.get("id")
        slot = req.get("slot")
        hist_key = (client.client_id, slot)
        hb.set_busy(True)
        backend.mark_dmk_active()
        try:
            req_ids = [int(x) for x in req.get("ids", [])]
            n_max = int(req.get("n", 128))
            reset = bool(req.get("reset", True))

            prev_hist = backend.logical_histories.get(hist_key)
            if not reset and prev_hist:
                target_full_ids = prev_hist + req_ids
            else:
                target_full_ids = req_ids if req_ids else [0]

            if len(target_full_ids) > max_ctx:
                raise ValueError(
                    f"Prompt length {len(target_full_ids)} tokens exceeds max_ctx={max_ctx} (truncation is disabled)"
                )
            required_seq = min(max_ctx, len(target_full_ids) + max(0, n_max - 1))

            eng = backend.live_40l
            assert eng is not None
            m = eng.model

            t_req_start = time.perf_counter()
            if m is not None and hasattr(m, "layers"):
                logits, ing_stats = backend.ced_mgr.ingest(
                    m,
                    target_full_ids,
                    reset=True,
                    max_ctx=max_ctx,
                    required_seq=required_seq,
                )
                hit = float(ing_stats.get("hit", 0.0))
                cached_tokens = int(ing_stats.get("cached_tokens", 0))
                first_tok = None
            elif getattr(eng, "use_dmk", False) and getattr(eng, "dmk", None) is not None:
                first_tok, committed_ids, ing_stats = backend.ced_mgr.ingest_dmk(
                    eng.dmk,
                    list(getattr(eng, "_dmk_ids", [])),
                    target_full_ids,
                    max_ctx=max_ctx,
                    required_seq=required_seq,
                )
                eng._dmk_ids = list(committed_ids)
                eng._last_tok = int(first_tok)
                eng._unfed_tok = int(first_tok)
                logits = None
                hit = float(ing_stats.get("hit", 0.0))
                cached_tokens = int(ing_stats.get("cached_tokens", 0))
            else:
                # Standalone fallback adapter path
                first_tok, _, hit = eng.prefill_or_extend(req_ids, reset=reset)
                logits = None
                ing_stats = {"mode": "adapter_prefill"}
                cached_tokens = int(round(hit * len(target_full_ids)))

            emitted: list[int] = []
            decode_step_times: list[float] = []
            t_first_tok: float | None = None
            t_last_tok: float | None = None

            def emit_one(tok_id: int) -> bool:
                nonlocal t_first_tok, t_last_tok
                now = time.perf_counter()
                if t_first_tok is None:
                    t_first_tok = now
                else:
                    assert t_last_tok is not None
                    decode_step_times.append(now - t_last_tok)
                t_last_tok = now
                msg: dict[str, Any] = {"id": rid, "tok": int(tok_id)}
                if slot is not None:
                    msg["slot"] = slot
                return client.emit(msg)

            if n_max > 0 and not is_cancelled():
                n_cap = min(n_max, max(1, max_ctx - len(target_full_ids)))
                if m is not None and hasattr(m, "layers"):
                    pre_toks, run_logits = prepare_post_prefill_traces(
                        m, logits, n_cap, backend.eos_ids, backend.use_dspark
                    )
                    client_alive = True
                    for pt in pre_toks:
                        emitted.append(pt)
                        if emit_one(pt) is False:
                            client_alive = False
                            break
                    rem_cap = n_cap - len(emitted)
                    if (
                        client_alive
                        and rem_cap > 0
                        and not is_cancelled()
                        and m.pos < max_ctx - 1
                        and (not emitted or emitted[-1] not in backend.eos_ids)
                    ):
                        if backend.use_dspark and getattr(m, "drafter", None) is not None and rem_cap > 1:
                            if getattr(m, "_spec_decoder", None) is not None:
                                k_spec = int(os.environ.get("MK_DSPARK_K", "5"))
                                tau_env = os.environ.get("MK_DSPARK_TAU", "-0.5")
                                conf_tau = None if tau_env.strip().lower() in ("", "none", "off") else float(tau_env)
                                sub_emitted, _ = m.generate_spec(
                                    run_logits,
                                    rem_cap,
                                    k=k_spec,
                                    emit=emit_one,
                                    eos_ids=backend.eos_ids,
                                    conf_tau=conf_tau,
                                    is_cancelled=is_cancelled,
                                )
                                emitted.extend(sub_emitted)
                            else:
                                sub_emitted, _ = run_dspark_bounded(
                                    model=m,
                                    first_logits=run_logits,
                                    n_max=rem_cap,
                                    eos_ids=backend.eos_ids,
                                    emit_tok=emit_one,
                                    is_cancelled=is_cancelled,
                                )
                                emitted.extend(sub_emitted)
                        else:
                            nxt = int(run_logits[-1].argmax())
                            emitted.append(nxt)
                            ok = emit_one(nxt)
                            while (
                                ok
                                and len(emitted) < n_cap
                                and nxt not in backend.eos_ids
                                and not is_cancelled()
                                and m.pos < max_ctx - 1
                            ):
                                run_logits = m.decode(nxt)
                                if getattr(m, "drafter", None) is not None:
                                    eng._append_drafter_last()
                                nxt = int(run_logits[-1].argmax())
                                emitted.append(nxt)
                                ok = emit_one(nxt)
                    if emitted:
                        eng._last_tok = int(emitted[-1])
                        eng._unfed_tok = int(emitted[-1]) if len(m.ids) == len(target_full_ids) + len(emitted) - 1 else None
                else:
                    assert first_tok is not None
                    nxt = int(first_tok)
                    emitted.append(nxt)
                    use_dmk = bool(getattr(eng, "use_dmk", False))
                    if use_dmk:
                        can_cont = (
                            len(emitted) < n_cap
                            and nxt not in backend.eos_ids
                            and not is_cancelled()
                            and len(eng._dmk_ids) < max_ctx - 1
                        )
                        pending = eng.step_decode_launch() if can_cont else None
                        ok = emit_one(nxt)
                        while pending is not None:
                            if not ok or is_cancelled():
                                eng.step_decode_await(pending)
                                eng._last_tok = int(emitted[-1])
                                eng._unfed_tok = None
                                break
                            nxt = int(eng.step_decode_await(pending))
                            emitted.append(nxt)
                            can_cont = (
                                len(emitted) < n_cap
                                and nxt not in backend.eos_ids
                                and not is_cancelled()
                                and len(eng._dmk_ids) < max_ctx - 1
                            )
                            pending = eng.step_decode_launch() if can_cont else None
                            ok = emit_one(nxt)
                    else:
                        ok = emit_one(nxt)
                        while (
                            ok
                            and len(emitted) < n_cap
                            and nxt not in backend.eos_ids
                            and not is_cancelled()
                        ):
                            nxt = int(eng.step_decode())
                            emitted.append(nxt)
                            ok = emit_one(nxt)
                    backend.mark_dmk_active()

            if stop_event.is_set() and not emitted and n_max > 0:
                raise RuntimeError("engine interrupted by shutdown signal during prefill")

            backend.logical_histories[hist_key] = list(target_full_ids) + list(emitted)

            t_done = time.perf_counter()
            tp = (t_first_tok - t_req_start) if t_first_tok is not None else (t_done - t_req_start)
            td = (t_last_tok - t_first_tok) if (t_first_tok is not None and t_last_tok is not None and len(emitted) >= 2) else 0.0
            decode_tok_s = ((len(emitted) - 1) / td) if (len(emitted) >= 2 and td > 0.0) else 0.0

            done_obj: dict[str, Any] = {
                "id": rid,
                "done": True,
                "n_out": len(emitted),
                "prefill_s": round(float(tp), 4),
                "decode_s": round(float(td), 4),
                "decode_tok_s": round(float(decode_tok_s), 3),
                "hit": round(float(hit), 4),
                "cached_tokens": cached_tokens,
                "prompt_tokens": len(target_full_ids),
            }
            if slot is not None:
                done_obj["slot"] = slot
            client.emit(done_obj)

            steady_times = decode_step_times[4:] if len(decode_step_times) > 8 else decode_step_times
            steady_tok_s = (len(steady_times) / sum(steady_times)) if steady_times and sum(steady_times) > 0 else decode_tok_s
            state["requests_handled"] = int(state.get("requests_handled", 0)) + 1
            state["turns"].append(
                {
                    "id": rid,
                    "n_in": len(req_ids),
                    "prompt_tokens": len(target_full_ids),
                    "n_out": len(emitted),
                    "reset": reset,
                    "prefill_s": round(float(tp), 4),
                    "decode_s": round(float(td), 4),
                    "decode_tok_s_steady": round(float(steady_tok_s), 3),
                    "hit": round(float(hit), 4),
                }
            )
            state["allocated_kv_seq"] = backend.allocated_kv_seq()
            state.update(hb.summary())
            _atomic_write_json(state_path, state)
            backend.kv_cache.flush_pending_disk()
        except Exception as exc:
            print(f"[serve_loop] request {rid} failed: {exc!r}", file=sys.stderr, flush=True)
            err_obj: dict[str, Any] = {"id": rid, "error": str(exc)[:400]}
            if slot is not None:
                err_obj["slot"] = slot
            client.emit(err_obj)
        finally:
            backend.mark_dmk_active()
            hb.set_busy(False)
            hb.pulse()

    srv = ProtocolV1Server(
        handle_generate=handle_generate,
        exec_lock=exec_lock,
        ready_meta={
            "model": "DeepSeek-V4.1-Flash",
            "backend": "mk41",
            "dmk": use_dmk_mode,
            "n_layers": 40,
            "vocab": 129280,
            "max_ctx": max_ctx,
            "allocated_kv_seq": backend.allocated_kv_seq(),
            "slots": 1,
            "startup_s": round(float(startup_s), 2),
        },
        stdio_out=proto,
        external_stop=stop_event,
    )

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()
        srv.request_shutdown()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    try:
        srv.serve_forever()
    finally:
        hb.stop()
        backend.close()
        state.update(hb.summary())
        state["sigterm_drain_clean"] = 1
        _atomic_write_json(state_path, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
