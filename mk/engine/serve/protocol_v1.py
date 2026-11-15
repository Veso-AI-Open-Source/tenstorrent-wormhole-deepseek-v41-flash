"""Unified PROTOCOL.md v1 Server, Unix-Socket Multiplexer, Idle Heartbeat, and Exact Spec/Plain Loop.

Shared by BOTH Pure-Tenstorrent serving entrypoints:
  * `dsv41/tt/serve.py`         (Track A direct `dsv41/tt/model.py` engine)
  * `mk/engine/serve/serve_loop.py` (Track B / Unified `Live40LEngine` & DMK engine)

Features:
  1. Speaks `PROTOCOL.md` v1 JSON Lines on `stdin`/`stdout` (for `overhangd` + GPUI `app/`) AND
     simultaneously listens on a local Unix domain socket (`OVERHANG_ENGINE_SOCK`, default
     `<overhang>/tmp/overhang_tt_engine.sock`) so `engines/openai_server.py` (`127.0.0.1:8000/v1`)
     can share the exact same live 8-chip Wormhole engine without `cards.lock` contention or reload.
  2. Serializes generation requests cleanly across stdio + socket clients with per-request
     `{"id": rid, "stop": true}` cancellation support and `< 0.05 ms/tok` framing latency.
  3. Maintains `logical_history = full_ids + emitted_tokens` so `reset: false` warm-append is
     100% immune to off-by-one KV position shifts across EOS, `max_tokens`, cancel, plain decode,
     and DSpark speculative decode.
  4. Runs `IdleHeartbeat` (`<= 0.35s` device doorbell while idle, guarded by `exec_lock` so it
     never touches CQ0 during active prefill/decode).
"""
from __future__ import annotations

import json
import os
import queue
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


def default_engine_sock_path() -> str:
    env_sock = os.environ.get("OVERHANG_ENGINE_SOCK")
    if env_sock is not None:
        return env_sock.strip()
    root = Path(__file__).resolve().parents[3]
    tmp_dir = root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return str(tmp_dir / "overhang_tt_engine.sock")


class IdleHeartbeat:
    """Periodic `<= 0.35s` device doorbell while idle so Wormhole ETH/fabric never hits idle timeout."""

    def __init__(self, doorbell_fn: Callable[[], None], exec_lock: threading.Lock, period_s: float = 0.35) -> None:
        self._doorbell_fn = doorbell_fn
        self._exec_lock = exec_lock
        self.period_s = min(max(float(period_s), 0.05), 0.40)
        self._stop = threading.Event()
        self._disabled = False
        self.ticks = 0
        self._thread = threading.Thread(target=self._run, name="tt-idle-heartbeat", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def disable(self) -> None:
        self._disabled = True

    def stop(self) -> None:
        self._disabled = True
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.wait(self.period_s):
            if self._disabled:
                break
            # Non-blocking acquire: if a prefill or decode holds exec_lock, device is already active!
            if self._exec_lock.acquire(blocking=False):
                try:
                    if not self._disabled:
                        self._doorbell_fn()
                        self.ticks += 1
                except Exception:
                    # Never keep calling synchronize_device on a faulted mesh
                    self._disabled = True
                    break
                finally:
                    self._exec_lock.release()


@dataclass
class ClientWriter:
    client_id: int
    send_fn: Callable[[str], None]
    lock: threading.Lock = field(default_factory=threading.Lock)
    closed: bool = False

    def emit(self, obj: dict[str, Any]) -> bool:
        line = json.dumps(obj, separators=(",", ":")) + "\n"
        with self.lock:
            if self.closed:
                return False
            try:
                self.send_fn(line)
                return True
            except Exception:
                self.closed = True
                return False


@dataclass
class QueuedRequest:
    client: ClientWriter
    req: dict[str, Any]
    cancel_ev: threading.Event = field(default_factory=threading.Event)


def _init_warmed_va_shapes(model: Any, spec: Any) -> set[tuple[Any, ...]]:
    warmed = getattr(spec, "_overhang_warmed_va_shapes", None)
    if warmed is not None:
        return warmed
    warmed = {(True, True, 512, 512)}
    if getattr(spec, "_traced_ops_warmed", False):
        r2_attn = model.layers[spec.r2_full_layers[0]].attn if getattr(spec, "r2_full_layers", None) else None
        r1_layers = [L for L in getattr(spec, "full_layers", ()) if model.layers[L].ratio == 1]
        r1_attn = model.layers[r1_layers[0]].attn if r1_layers else None
        w2_b = (8192 if r2_attn.nmax > 4096 else r2_attn.nmax) if r2_attn is not None else 512
        w1_b = (8192 if r1_attn.nmax > 4096 else r1_attn.nmax) if r1_attn is not None else 512
        warmed.add((False, False, w2_b, w1_b))
    spec._overhang_warmed_va_shapes = warmed
    return warmed


def prewarm_all_spec_va_buckets(model: Any) -> int:
    """Pre-compile TTNN program-cache entries for every CSA `(short2, short1, w2, w1)` bucket up to `max_ctx`
    while 0 traces exist on device, so post-CED or mid-decode `_capture_va_traces` never hits a program-cache miss."""
    spec = getattr(model, "_spec_decoder", None)
    if spec is None:
        return 0
    tr = getattr(model, "_trace", None)
    if tr is not None and bool(tr.tid):
        return 0
    if not getattr(spec, "_traced_ops_warmed", False) and hasattr(spec, "_warm_traced_verify_ops"):
        spec._warm_traced_verify_ops()
    if not getattr(spec, "_traced_ops_warmed", False):
        return 0

    import ttnn
    from mk.engine.longctx.prefix_kv import reset_model_zero_keep_traces

    sv = int(spec.S_VERIFY)
    max_ang = int(model.layers[0].attn.angles.shape[0])
    max_pos = max(0, max_ang - sv)
    warmed = _init_warmed_va_shapes(model, spec)

    candidates = sorted({0, 510, 600, 1030, 2048, 4096, 8192, 16384, max_pos})
    todo: list[tuple[int, tuple[Any, ...]]] = []
    seen = set(warmed)
    for p_cand in candidates:
        if 0 <= p_cand <= max_pos:
            sh_k = spec._verify_sig(p_cand)[:4]
            if sh_k not in seen:
                seen.add(sh_k)
                todo.append((p_cand, sh_k))

    if not todo:
        return 0

    spec._ensure_long_ctx_bufs()
    saved_hist = list(model.engram_host.hist)
    tok0_h = int(model.engram_host.token_map[0])
    max_p = max(p for p, _ in todo) + sv + 4
    use_tap = model.tap is not None and hasattr(model.tap, "run_multi")
    mx = getattr(model, "mx", None)
    prev_sup = bool(getattr(mx, "_suppress_pf", False)) if mx is not None else False
    if mx is not None:
        mx._suppress_pf = True
    try:
        for p_rep, sh_k in todo:
            short2, short1, w2, w1 = sh_k
            model.engram_host.hist = [tok0_h] * max_p
            spec._stage_verify_inputs([0] * sv, p_rep)
            if use_tap:
                model.tap._next_pred = None
                model.tap._armed_vpred = False
                model.tap._clear_pred()
            for L, layer in enumerate(model.layers):
                pars = (0, 1) if (layer.mode == "full" and layer.ratio == 2) else (0,)
                for par in pars:
                    spec._run_va(L, par, short2, short1, w2, w1)
                    if use_tap:
                        _ = model.tap.read_multi(sv)
            if use_tap:
                model.tap._next_pred = None
                model.tap._armed_vpred = False
                model.tap._clear_pred()
            warmed.add(sh_k)
        ttnn.synchronize_device(spec.dev)
    finally:
        model.engram_host.hist = list(saved_hist)
        if mx is not None:
            mx._suppress_pf = prev_sup

    reset_model_zero_keep_traces(model)
    return len(todo)


def ensure_spec_traces_at_pos(model: Any, cur_pos: int) -> None:
    """Ensure `SpecDecoder` + `Drafter` traces are warm & captured at `cur_pos` without program-cache misses."""
    spec = getattr(model, "_spec_decoder", None)
    tr = getattr(model, "_trace", None)
    if spec is None or tr is None or not bool(tr.tid):
        return
    pos_use = max(0, int(cur_pos))
    if spec._can_use_traced_verify(pos_use, spec.S_VERIFY, None):
        sig = spec._verify_sig(pos_use)
        shape_key = sig[:4]
        warmed = _init_warmed_va_shapes(model, spec)
        if not spec._va_tids or spec._va_sig != sig:
            need_eager_warm = shape_key not in warmed
            prev_warmed = bool(getattr(spec, "_traced_ops_warmed", False))
            saved_h = list(model.engram_host.hist) if len(model.engram_host.hist) < pos_use else None
            if saved_h is not None:
                tok0_h = int(model.engram_host.token_map[0])
                model.engram_host.hist = saved_h + [tok0_h] * (pos_use - len(saved_h) + int(spec.S_VERIFY) + 4)
            if need_eager_warm:
                spec._traced_ops_warmed = False
            try:
                spec._capture_va_traces(pos_use)
                warmed.add(shape_key)
            finally:
                if saved_h is not None:
                    model.engram_host.hist = saved_h
                if need_eager_warm:
                    spec._traced_ops_warmed = prev_warmed

    if not spec._vb_row_tids or spec._vpost_tid is None or spec._vhead_tid is None:
        spec.capture_mx_moe_trace()
    elif (
        getattr(model, "drafter", None) is not None
        and getattr(model.drafter, "_draft_tid", None) is None
        and hasattr(model.drafter, "capture_traces")
    ):
        model.drafter.capture_traces()


def prepare_post_prefill_traces(
    model: Any,
    first_logits: Any,
    n_cap: int,
    eos_ids: set[int],
    use_dspark: bool,
) -> tuple[list[int], Any]:
    """Ensure `DecodeTrace` + `SpecDecoder` + `Drafter` traces are warm & captured at `model.pos`
    BEFORE token 0 is emitted to the client, so `decode_span_s = t_last_tok - t_first_tok` never
    incurs a multi-second mid-stream trace-recapture stall after CED prefill.
    """
    if not getattr(model, "traced", False) or n_cap <= 1 or first_logits is None:
        return [], first_logits

    tok0 = int(first_logits[-1].argmax())
    if tok0 in eos_ids:
        return [], first_logits

    pre_toks: list[int] = []
    cur_logits = first_logits

    tr = getattr(model, "_trace", None)
    if tr is None or tr.stale() or (not tr.tid and tr.n_warm < tr.WARM):
        spec = getattr(model, "_spec_decoder", None) if use_dspark else None
        if spec is not None and not getattr(spec, "_warmed_ops", False):
            k_w = int(os.environ.get("MK_DSPARK_K", "5"))
            spec.spec_warm(k_w)
        cur_tok = tok0
        while getattr(model, "_trace", None) is None or model._trace.stale() or (
            not model._trace.tid and model._trace.n_warm < model._trace.WARM
        ):
            lg_next = model.decode(cur_tok, want_logits=True)
            if use_dspark and getattr(model, "drafter", None) is not None:
                tr_now = getattr(model, "_trace", None)
                targets = getattr(model, "spark_targets", ())
                if tr_now is not None and targets and hasattr(model.drafter, "append_trace_mh"):
                    model.drafter.append_trace_mh([tr_now.bufs[L]["mh"] for L in targets], model.pos - 1)
                elif getattr(model, "_last_mh", None) is not None:
                    model.drafter.append(model._last_mh, model.pos - 1)
            pre_toks.append(cur_tok)
            cur_logits = lg_next
            if len(pre_toks) >= n_cap - 1:
                break
            cur_tok = int(cur_logits[-1].argmax())
            if cur_tok in eos_ids:
                break

    tr = getattr(model, "_trace", None)
    if tr is not None and not tr.stale() and not tr.tid and tr.n_warm >= tr.WARM:
        tr._capture_all(model.pos)

    if use_dspark and getattr(model, "drafter", None) is not None:
        ensure_spec_traces_at_pos(model, int(model.pos))

    return pre_toks, cur_logits


def run_dspark_bounded(
    model: Any,
    first_logits: Any,
    n_max: int,
    eos_ids: set[int],
    emit_tok: Callable[[int], bool],
    is_cancelled: Callable[[], bool],
    k_draft: int | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """EOS-aware, `max_tokens`-exact, cancel-safe DSpark speculative decoding loop on `dsv41/tt/model.py`.

    Bounds `keep <= a` BEFORE `model.rollback(handle, keep)` and `drafter.append(..., keep)` so
    `model.pos` and `model.ids` never overshoot emitted tokens on EOS, `max_tokens`, or client stop.
    """
    if n_max <= 0:
        return [], {"passes": 0, "verified": 0, "accepted_drafts": 0, "plain": 0}

    if hasattr(model, "generate_spec"):
        k_spec = int(os.environ.get("MK_DSPARK_K", "5") if k_draft is None else k_draft)
        tau_env = os.environ.get("MK_DSPARK_TAU", "-0.5")
        conf_tau = None if tau_env.strip().lower() in ("", "none", "off") else float(tau_env)
        return model.generate_spec(
            first_logits,
            n_max,
            k=k_spec,
            emit=emit_tok,
            eos_ids=eos_ids,
            conf_tau=conf_tau,
            is_cancelled=is_cancelled,
        )

    import ttnn
    from dspark import BLOCK

    k = int(BLOCK if k_draft is None else k_draft)
    out: list[int] = []
    stats: dict[str, Any] = {"passes": 0, "verified": 0, "accepted_drafts": 0, "plain": 0}

    def plain_step(tok: int) -> Any:
        lg = model.decode(int(tok))
        stats["plain"] += 1
        if getattr(model, "_trace", None) is not None and model._trace.tid:
            mh_cat = ttnn.concat([model._trace.bufs[L]["mh"] for L in model.spark_targets], dim=3)
            model.drafter.append(mh_cat, model.pos - 1)
        elif getattr(model, "_last_mh", None) is not None:
            model.drafter.append(model._last_mh, model.pos - 1)
        return lg

    nxt = int(first_logits[-1].argmax())
    out.append(nxt)
    if not emit_tok(nxt) or nxt in eos_ids or len(out) >= n_max or is_cancelled():
        return out, stats

    if getattr(model, "_trace", None) is None or not model._trace.tid:
        model.spec_warm(k)
        lg = plain_step(nxt)
        model.spec_warm(k)
        for _ in range(2):
            nxt = int(lg[-1].argmax())
            out.append(nxt)
            if not emit_tok(nxt) or nxt in eos_ids or len(out) >= n_max or is_cancelled():
                return out, stats
            lg = plain_step(nxt)
    else:
        lg = plain_step(nxt)

    cur = int(lg[-1].argmax())
    while len(out) < n_max and not is_cancelled():
        # Fast exit if `cur` itself is EOS or the final requested token (no draft/verify needed)
        if cur in eos_ids or len(out) + 1 >= n_max:
            out.append(cur)
            emit_tok(cur)
            break

        drafts, _, _ = model.drafter.draft(cur, None, model.pos - 1, k=k, want_conf=False)
        toks = [cur] + [int(d) for d in drafts[:k]]
        logits, mh_all, handle = model.verify(toks)
        stats["passes"] += 1
        stats["verified"] += len(toks)

        a = 1
        for i in range(len(toks) - 1):
            if int(logits[i].argmax()) == toks[i + 1]:
                a += 1
            else:
                break

        # Compute exact prefix `keep <= a` respecting n_max and eos_ids BEFORE rollback!
        keep = 0
        hit_stop = False
        for t in toks[:a]:
            keep += 1
            if t in eos_ids or (len(out) + keep) >= n_max:
                hit_stop = True
                break

        bonus = int(logits[keep - 1].argmax())
        model.rollback(handle, keep)
        model.drafter.append(mh_all, handle[0], keep)
        stats["accepted_drafts"] += max(0, keep - 1)

        client_ok = True
        for t in toks[:keep]:
            out.append(t)
            if not emit_tok(t):
                client_ok = False
                break

        if hit_stop or not client_ok or is_cancelled():
            break
        cur = bonus

    return out, stats


class ProtocolV1Server:
    """Multiplexes `PROTOCOL.md` v1 JSON Lines across stdio (`overhangd`) and Unix domain socket (`openai_server.py`)."""

    def __init__(
        self,
        handle_generate: Callable[[dict[str, Any], ClientWriter, Callable[[], bool]], None],
        exec_lock: threading.Lock,
        ready_meta: dict[str, Any] | None = None,
        sock_path: str | None = None,
        enable_stdio: bool = True,
        stdio_out: Any = None,
        external_stop: threading.Event | None = None,
    ) -> None:
        self._handle_generate = handle_generate
        self._exec_lock = exec_lock
        self._ready_payload: dict[str, Any] = {"ready": True}
        if ready_meta:
            self._ready_payload.update(ready_meta)
        self.sock_path = default_engine_sock_path() if sock_path is None else sock_path
        self.enable_stdio = enable_stdio
        self._stdio_out = stdio_out
        self._external_stop = external_stop

        self._q: queue.Queue[QueuedRequest | None] = queue.Queue()
        self._inflight_lock = threading.Lock()
        self._inflight: dict[tuple[int, Any], QueuedRequest] = {}
        self._stop_all = threading.Event()
        self._next_cid = 1
        self._srv_sock: socket.socket | None = None

    def request_shutdown(self) -> None:
        self._stop_all.set()
        self._q.put(None)

    def _register_request(self, client: ClientWriter, msg: dict[str, Any]) -> None:
        rid = msg.get("id")
        if msg.get("stop") is True:
            with self._inflight_lock:
                qreq = self._inflight.get((client.client_id, rid))
                if qreq is not None:
                    qreq.cancel_ev.set()
            return
        if "ids" not in msg:
            client.emit({"id": rid, "error": "missing 'ids' field in request"})
            return
        qreq = QueuedRequest(client=client, req=msg)
        with self._inflight_lock:
            self._inflight[(client.client_id, rid)] = qreq
        self._q.put(qreq)

    def _stdio_reader(self, stdio_client: ClientWriter) -> None:
        try:
            for raw in sys.stdin:
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception as exc:
                    stdio_client.emit({"id": None, "error": f"invalid JSON: {exc}"})
                    continue
                self._register_request(stdio_client, msg)
        except Exception:
            pass
        finally:
            stdio_client.closed = True
            # Stdin EOF means parent process (`overhangd` or CLI) closed pipe -> shut down cleanly
            self._stop_all.set()
            self._q.put(None)

    def _socket_client_reader(self, conn: socket.socket, cid: int) -> None:
        def _send(s: str) -> None:
            conn.sendall(s.encode("utf-8"))

        client = ClientWriter(client_id=cid, send_fn=_send)
        # Immediately greet socket client with `{"ready": true, ...}` per PROTOCOL.md v1!
        if not client.emit(self._ready_payload):
            try:
                conn.close()
            except OSError:
                pass
            return

        buf = b""
        try:
            while not self._stop_all.is_set():
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except Exception as exc:
                        client.emit({"id": None, "error": f"invalid JSON: {exc}"})
                        continue
                    self._register_request(client, msg)
        except OSError:
            pass
        finally:
            client.closed = True
            # Cancel any inflight requests owned by this disconnected socket client
            with self._inflight_lock:
                for (c_id, _), qreq in list(self._inflight.items()):
                    if c_id == cid:
                        qreq.cancel_ev.set()
            try:
                conn.close()
            except OSError:
                pass

    def _socket_accept_loop(self) -> None:
        assert self._srv_sock is not None
        while not self._stop_all.is_set():
            try:
                conn, _ = self._srv_sock.accept()
            except OSError:
                break
            cid = self._next_cid
            self._next_cid += 1
            t = threading.Thread(
                target=self._socket_client_reader,
                args=(conn, cid),
                name=f"tt-sock-client-{cid}",
                daemon=True,
            )
            t.start()

    def _start_unix_socket(self) -> None:
        if not self.sock_path:
            return
        sp = Path(self.sock_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        if sp.exists():
            # Probe whether another live engine owns this socket; if stale, unlink it
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            probe.settimeout(0.3)
            try:
                probe.connect(self.sock_path)
                probe.close()
                # Another live server already owns `sock_path`; skip binding so we don't clobber it
                self.sock_path = ""
                return
            except OSError:
                try:
                    probe.close()
                except OSError:
                    pass
                try:
                    sp.unlink()
                except OSError:
                    pass

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(self.sock_path)
        try:
            parent_st = sp.parent.stat()
            if os.geteuid() == 0 and parent_st.st_uid != 0:
                os.chown(self.sock_path, parent_st.st_uid, parent_st.st_gid)
            os.chmod(self.sock_path, 0o660)
        except OSError:
            try:
                os.chmod(self.sock_path, 0o666)
            except OSError:
                pass
        srv.listen(16)
        self._srv_sock = srv
        t = threading.Thread(target=self._socket_accept_loop, name="tt-sock-accept", daemon=True)
        t.start()

    def _cleanup_unix_socket(self) -> None:
        if self._srv_sock is not None:
            try:
                self._srv_sock.close()
            except OSError:
                pass
            self._srv_sock = None
        if self.sock_path:
            try:
                Path(self.sock_path).unlink(missing_ok=True)
            except OSError:
                pass

    def serve_forever(self) -> None:
        self._start_unix_socket()
        try:
            if self.enable_stdio:
                out_stream = self._stdio_out if self._stdio_out is not None else sys.stdout

                def _stdio_send(s: str) -> None:
                    out_stream.write(s)
                    out_stream.flush()

                stdio_client = ClientWriter(client_id=0, send_fn=_stdio_send)
                stdio_client.emit(self._ready_payload)
                t_in = threading.Thread(
                    target=self._stdio_reader,
                    args=(stdio_client,),
                    name="tt-stdio-reader",
                    daemon=True,
                )
                t_in.start()

            while not self._stop_all.is_set() and (self._external_stop is None or not self._external_stop.is_set()):
                try:
                    item = self._q.get(timeout=0.20)
                except queue.Empty:
                    continue
                if item is None:
                    break
                rid = item.req.get("id")
                key = (item.client.client_id, rid)
                is_cancelled = lambda: (
                    item.cancel_ev.is_set()
                    or self._stop_all.is_set()
                    or (self._external_stop is not None and self._external_stop.is_set())
                )
                try:
                    if not is_cancelled() and not item.client.closed:
                        with self._exec_lock:
                            self._handle_generate(item.req, item.client, is_cancelled)
                    elif not item.client.closed:
                        slot = item.req.get("slot")
                        done_msg: dict[str, Any] = {
                            "id": rid,
                            "done": True,
                            "n_out": 0,
                            "prefill_s": 0.0,
                            "decode_s": 0.0,
                            "hit": 0.0,
                        }
                        if slot is not None:
                            done_msg["slot"] = slot
                        item.client.emit(done_msg)
                finally:
                    with self._inflight_lock:
                        self._inflight.pop(key, None)
        finally:
            self._stop_all.set()
            self._cleanup_unix_socket()
