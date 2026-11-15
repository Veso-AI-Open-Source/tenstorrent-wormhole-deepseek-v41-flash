"""DeepSeek-V4.1-Flash Pure-TT PROTOCOL v1 Engine (`dsv41/tt/serve.py`).

Serves both `overhangd` (via JSON-Lines stdio) and `engines/openai_server.py` (via shared Unix
socket `<overhang>/tmp/overhang_tt_engine.sock` or direct stdio child):
  * Swift Causal-Encoder-Decoder (CED) prefill up to `DSV41_MAX_CTX` (default 36,864; configurable to 128K).
  * Persistent 2-Tier Prefix KV Cache (`PrefixKVCache`, RAM + NVMe, `bf16` or `890 B/tok` `fp4_890b`).
  * Exact `logical_history` tracking on `reset: false` warm-append (zero off-by-one shifts across
    EOS, `max_tokens`, cancel, plain decode, and DSpark speculative decode).
  * Idle `<= 0.35s` device doorbell (`IdleHeartbeat`) so Wormhole ETH/fabric never times out.
"""
from __future__ import annotations

import gc
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DSV41_DIR = HERE.parent
OVERHANG_ROOT = DSV41_DIR.parent
for _p in (
    str(HERE),
    str(DSV41_DIR),
    str(DSV41_DIR / "ref"),
    str(OVERHANG_ROOT),
    str(OVERHANG_ROOT / "mk"),
    str(OVERHANG_ROOT / "mk" / "engine"),
    str(OVERHANG_ROOT / "mk" / "regress"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _apply_landed_unit_defaults() -> None:
    """Inherit all gated `landed` Track-A engine optimizations from `mk/regress/units.json` before engine imports."""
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
    except Exception as exc:
        print(f"[dsv41/serve] warning: units registry load skipped ({exc!r})", file=sys.stderr, flush=True)


_apply_landed_unit_defaults()
os.environ.setdefault("DSV41_ROOT", str(DSV41_DIR))
os.environ.setdefault("DSV41_BUCKET", "4096")
os.environ.setdefault("DSV41_SCORE_MB", "96")
os.environ.setdefault("MK_DSPARK", os.environ.get("DSV41_DSPARK", "1"))
os.environ.setdefault("MK_DSPARK_K", "5")
os.environ.setdefault("MK_DSPARK_TAU", "-0.5")
os.environ.setdefault("MK_MX_DSPARK_RESERVE_MB", "185")
os.environ.setdefault("MK_MX_RESERVE_MB", "185")
os.environ.setdefault("MK_MX_PAGE_CQ", "1")
os.environ.setdefault("MK_LIVE_EXPERTS_MAX", "96")
if "DSV41_SNAP" not in os.environ:
    for _cand_hub in (os.path.expanduser("~/.cache/huggingface/hub"), "/host_home/.cache/huggingface/hub"):
        if os.path.isdir(_cand_hub):
            os.environ["DSV41_SNAP"] = f"{_cand_hub}/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*"
            break


def _split_stdout():
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(protocol_fd, "w", buffering=1)


def _apply_host_affinity_and_threads(torch_mod: Any) -> None:
    """Apply EPYC 8124P non-SMT physical core affinity (`0-15` unless `MK_PIN_CPUS` overrides)
    and cap PyTorch intra-op threads to 2 so tiny `[384]` host ops never barrier across 16+ threads."""
    try:
        n_thr = int(os.environ.get("OVERHANG_TORCH_THREADS", "2"))
        torch_mod.set_num_threads(max(1, n_thr))
    except Exception:
        pass
    if os.environ.get("MK_PIN_CPUS"):
        # `mesh.py` handles explicit MK_PIN_CPUS
        return
    if os.environ.get("OVERHANG_NO_SMT", "1") != "0" and hasattr(os, "sched_setaffinity"):
        try:
            cur = os.sched_getaffinity(0)
            phys = {c for c in cur if c < 16}
            if len(phys) >= 8:
                os.sched_setaffinity(0, phys)
        except Exception:
            pass


def _main_inner(cleanup_stack: Any) -> int:
    proto_out = _split_stdout()
    t_boot = time.perf_counter()

    import torch
    import ttnn

    _apply_host_affinity_and_threads(torch)

    from mesh import close_mesh, open_mesh
    from model import Model
    import watchdog

    from mk.engine.longctx.prefix_kv import PrefixKVCache
    from mk.engine.prefill.ced_prefill import CEDPrefillManager
    from mk.engine.serve.protocol_v1 import (
        ClientWriter,
        IdleHeartbeat,
        ProtocolV1Server,
        prepare_post_prefill_traces,
        prewarm_all_spec_va_buckets,
        run_dspark_bounded,
    )

    max_ctx = int(os.environ.get("DSV41_MAX_CTX", os.environ.get("MK_SERVE_MAX_CTX", "1048576")))
    init_dev_raw = int(os.environ.get("DSV41_INIT_DEV_CTX", os.environ.get("MK_DMK_INIT_KV_SEQ", "36864")))
    init_dev_aligned = max(1024, ((init_dev_raw + 1023) // 1024) * 1024)
    init_dev_ctx = max_ctx if max_ctx <= init_dev_aligned else init_dev_aligned
    eos_id = int(os.environ.get("DSV41_EOS", "1"))
    eos_ids = {eos_id}
    use_mx = os.environ.get("MK_MX", "1") != "0"
    use_dspark = os.environ.get("DSV41_DSPARK", os.environ.get("MK_DSPARK", "1")) == "1"

    default_p8 = "0" if use_mx else "400"
    default_p4 = "0" if use_mx else "500"
    pool_bfp8 = int(os.environ.get("MK_POOL8", os.environ.get("DSV41_POOL8", default_p8)))
    pool_bfp4 = int(os.environ.get("MK_POOL4", os.environ.get("DSV41_POOL4", default_p4)))

    stop_event = threading.Event()
    exec_lock = threading.Lock()

    trace_mb = int(os.environ.get("DSV41_TRACE_MB", "128"))
    default_l1_small = "32768" if use_dspark else "16384"
    if "DSV41_L1_SMALL_BYTES" in os.environ:
        os.environ["MK_L1_SMALL"] = os.environ["DSV41_L1_SMALL_BYTES"]
    else:
        os.environ.setdefault("MK_L1_SMALL", default_l1_small)
    dev = open_mesh(trace_region_mb=trace_mb)
    cleanup_stack.callback(close_mesh, dev)
    m = Model(
        dev,
        max_ctx=init_dev_ctx,
        pool_slots={"bfp8": pool_bfp8, "bfp4": pool_bfp4},
        log=lambda *a: print(*a, file=sys.stderr, flush=True),
    )
    m.traced = os.environ.get("DSV41_TRACED", "1") != "0"
    if use_dspark:
        try:
            m.enable_dspark()
            from spec_decode import install_spec_hooks
            install_spec_hooks(m)
        except Exception as exc:
            print(f"[dsv41/serve] DSpark init fallback to plain traced decode: {exc!r}", file=sys.stderr, flush=True)
            use_dspark = False
            m.drafter = None
    watchdog.start(m, every=120)

    kv_cache = PrefixKVCache()
    ced_mgr = CEDPrefillManager(kv_cache=kv_cache)

    if os.environ.get("DSV41_WARM", "1") != "0":
        from mk.engine.longctx.prefix_kv import reset_model_zero_keep_traces

        wt = time.perf_counter()
        want_traced = bool(m.traced)
        m.traced = False
        if os.environ.get("MK_ATTN_P32", "0") == "1":
            from rope_cache_op import p32_buf
            for k_p in (128, 640):
                _ = p32_buf(dev, k_p)
        if init_dev_ctx > 1030:
            # Pre-warm long-context decode (n_c > 512 for both r=2 and r=1, even & odd parities) with m.traced=False
            # BEFORE any trace is captured so all lazy persistent device buffers (_TKG_CACHE, _fold_buf, ckv_sel_bufs)
            # are allocated permanently at low DRAM addresses and never allocate while a trace is active.
            tok0_hist = int(m.engram_host.token_map[0])
            m.pos = 1026
            m.ids = [0] * 1026
            m.engram_host.hist = [tok0_hist] * 1026
            m.decode(0, want_logits=True)
            m.decode(0, want_logits=True)
            from mesh import to_dev
            from rope_cache_op import cache_write_multi
            z_ckv = to_dev(dev, torch.zeros(1, 1, 2, 512))
            z_ik = to_dev(dev, torch.zeros(1, 1, 2, 128))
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
        m.traced = want_traced

        k_warm = int(os.environ.get("MK_DSPARK_K", "5"))
        if use_dspark and getattr(m, "_spec_decoder", None) is not None:
            try:
                # 1. Warm even parity s=2..k+1 + preallocate + _warm_traced_verify_ops + all long-ctx CSA buckets while 0 traces exist!
                m.spec_warm(k_warm)
                prewarm_all_spec_va_buckets(m)
                # 2. Step 1 (n_warm=1 -> odd pos=1) + warm odd parity s=2..k+1 while 0 traces exist!
                m.decode(0, want_logits=True)
                if getattr(m, "drafter", None) is not None and getattr(m, "_trace", None) is not None:
                    m.drafter.append_trace_mh([m._trace.bufs[L]["mh"] for L in m.spark_targets], m.pos - 1)
                for s_w in range(2, k_warm + 2):
                    _, _, h_odd = m._spec_decoder.verify([0] * s_w)
                    m._spec_decoder.rollback(h_odd, 0)
                # 3. Step 2 (n_warm=2) + Step 3 (captures DecodeTrace FIRST with want_logits=True and 0 prior traces!)
                for _ in range(2):
                    m.decode(0, want_logits=True)
                    if getattr(m, "drafter", None) is not None and getattr(m, "_trace", None) is not None:
                        m.drafter.append_trace_mh([m._trace.bufs[L]["mh"] for L in m.spark_targets], m.pos - 1)
                # 4. Capture SpecDecoder + Drafter traces in exact guard order via capture_mx_moe_trace()!
                try:
                    m._spec_decoder.capture_mx_moe_trace()
                except Exception as v6_exc:
                    v6_msg = repr(v6_exc)
                    del v6_exc
                    gc.collect()
                    if os.environ.get("MK_MX_V6", "1") != "0":
                        print(
                            f"[dsv41/serve] MK_MX_V6 build/capture failed ({v6_msg[:200]}); retrying SpecDecoder with MK_MX_V6=0",
                            file=sys.stderr,
                            flush=True,
                        )
                        os.environ["MK_MX_V6"] = "0"
                        m._spec_decoder.capture_mx_moe_trace()
                    else:
                        raise RuntimeError(v6_msg)
            except Exception as exc:
                print(f"[dsv41/serve] DSpark warm/trace fallback to plain traced decode: {exc!r}", file=sys.stderr, flush=True)
                use_dspark = False
                m.drafter = None
                for _ in range(4):
                    m.decode(0, want_logits=True)
        else:
            for _ in range(4):
                m.decode(0, want_logits=True)

        # Reset logical position, rings, short CSA ckv_512/st_bufs, p32_buf, and tap cleanly IN-PLACE (0 allocs)!
        reset_model_zero_keep_traces(m)
        print(f"[dsv41/serve] warmed (compile + trace capture) in {time.perf_counter() - wt:.1f}s", file=sys.stderr, flush=True)

    hb = IdleHeartbeat(doorbell_fn=lambda: ttnn.synchronize_device(dev), exec_lock=exec_lock, period_s=0.35)
    hb.start()

    logical_histories: dict[tuple[int, Any], list[int]] = {}

    def handle_generate(req: dict[str, Any], client: ClientWriter, is_cancelled) -> None:
        rid = req.get("id")
        slot = req.get("slot")
        hist_key = (client.client_id, slot)
        try:
            req_ids = [int(x) for x in req.get("ids", [])]
            n_max = int(req.get("n", 128))
            reset = bool(req.get("reset", True))

            prev_hist = logical_histories.get(hist_key)
            if not reset and prev_hist:
                target_full_ids = prev_hist + req_ids
            else:
                target_full_ids = req_ids if req_ids else [0]

            if len(target_full_ids) > max_ctx:
                raise ValueError(
                    f"Prompt length {len(target_full_ids)} tokens exceeds max_ctx={max_ctx} (truncation is disabled)"
                )
            required_seq = min(max_ctx, len(target_full_ids) + max(0, n_max - 1))

            t_req_start = time.perf_counter()
            logits, ing_stats = ced_mgr.ingest(
                m,
                target_full_ids,
                reset=True,
                max_ctx=max_ctx,
                required_seq=required_seq,
            )

            emitted: list[int] = []
            t_first_tok: float | None = None
            t_last_tok: float | None = None

            def emit_one(tok_id: int) -> bool:
                nonlocal t_first_tok, t_last_tok
                now = time.perf_counter()
                if t_first_tok is None:
                    t_first_tok = now
                t_last_tok = now
                msg: dict[str, Any] = {"id": rid, "tok": int(tok_id)}
                if slot is not None:
                    msg["slot"] = slot
                return client.emit(msg)

            if n_max > 0 and not is_cancelled() and m.pos < max_ctx - 1:
                n_cap = min(n_max, max(1, max_ctx - len(target_full_ids)))
                pre_toks, run_logits = prepare_post_prefill_traces(m, logits, n_cap, eos_ids, use_dspark)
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
                    and (not emitted or emitted[-1] not in eos_ids)
                ):
                    if use_dspark and getattr(m, "drafter", None) is not None and rem_cap > 1:
                        if getattr(m, "_spec_decoder", None) is not None:
                            k_spec = int(os.environ.get("MK_DSPARK_K", "5"))
                            tau_env = os.environ.get("MK_DSPARK_TAU", "-0.5")
                            conf_tau = None if tau_env.strip().lower() in ("", "none", "off") else float(tau_env)
                            sub_emitted, _ = m.generate_spec(
                                run_logits,
                                rem_cap,
                                k=k_spec,
                                emit=emit_one,
                                eos_ids=eos_ids,
                                conf_tau=conf_tau,
                                is_cancelled=is_cancelled,
                            )
                            emitted.extend(sub_emitted)
                        else:
                            sub_emitted, _ = run_dspark_bounded(
                                model=m,
                                first_logits=run_logits,
                                n_max=rem_cap,
                                eos_ids=eos_ids,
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
                            and nxt not in eos_ids
                            and not is_cancelled()
                            and m.pos < max_ctx - 1
                        ):
                            run_logits = m.decode(nxt)
                            if getattr(m, "drafter", None) is not None:
                                tr = getattr(m, "_trace", None)
                                targets = getattr(m, "spark_targets", ())
                                if getattr(m, "traced", False) and tr is not None and targets:
                                    m.drafter.append(
                                        ttnn.concat([tr.bufs[L]["mh"] for L in targets], dim=3),
                                        m.pos - 1,
                                    )
                                elif getattr(m, "_last_mh", None) is not None:
                                    m.drafter.append(m._last_mh, m.pos - 1)
                            nxt = int(run_logits[-1].argmax())
                            emitted.append(nxt)
                            ok = emit_one(nxt)

            if stop_event.is_set() and not emitted and n_max > 0:
                raise RuntimeError("engine interrupted by shutdown signal during prefill")

            logical_histories[hist_key] = list(target_full_ids) + list(emitted)

            t_done = time.perf_counter()
            ttft_s = (t_first_tok - t_req_start) if t_first_tok is not None else (t_done - t_req_start)
            decode_s = (t_last_tok - t_first_tok) if (t_first_tok is not None and t_last_tok is not None and len(emitted) >= 2) else 0.0
            decode_tok_s = ((len(emitted) - 1) / decode_s) if (len(emitted) >= 2 and decode_s > 0.0) else 0.0

            done_obj: dict[str, Any] = {
                "id": rid,
                "done": True,
                "n_out": len(emitted),
                "prefill_s": round(ttft_s, 4),
                "decode_s": round(decode_s, 4),
                "decode_tok_s": round(decode_tok_s, 3),
                "hit": round(float(ing_stats.get("hit", 0.0)), 4),
                "cached_tokens": int(ing_stats.get("cached_tokens", 0)),
                "prompt_tokens": len(target_full_ids),
            }
            if slot is not None:
                done_obj["slot"] = slot
            client.emit(done_obj)

            # Persist any new RAM prefix checkpoints to NVMe while idle (zero PCIe contention during active turns)
            kv_cache.flush_pending_disk()
        except Exception as exc:
            print(f"[dsv41/serve] request {rid} failed: {exc!r}", file=sys.stderr, flush=True)
            err_obj: dict[str, Any] = {"id": rid, "error": str(exc)[:400]}
            if slot is not None:
                err_obj["slot"] = slot
            client.emit(err_obj)

    srv = ProtocolV1Server(
        handle_generate=handle_generate,
        exec_lock=exec_lock,
        ready_meta={
            "model": "DeepSeek-V4.1-Flash",
            "backend": "dsv41",
            "n_layers": 40,
            "vocab": 129280,
            "max_ctx": max_ctx,
            "allocated_kv_seq": int(m.layers[0].attn.angles.shape[0]),
            "slots": 1,
            "startup_s": round(time.perf_counter() - t_boot, 2),
        },
        stdio_out=proto_out,
        external_stop=stop_event,
    )

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()
        srv.request_shutdown()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    cleanup_stack.callback(kv_cache.flush_pending_disk)
    cleanup_stack.callback(hb.stop)
    srv.serve_forever()
    return 0


def main() -> int:
    import contextlib

    with contextlib.ExitStack() as cleanup_stack:
        return _main_inner(cleanup_stack)


if __name__ == "__main__":
    raise SystemExit(main())
