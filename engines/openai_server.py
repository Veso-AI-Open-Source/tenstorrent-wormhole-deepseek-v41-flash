#!/usr/bin/env python3
"""OpenAI-Compatible Workstation HTTP + SSE Server for Pure-TT DeepSeek-V4.1-Flash (`127.0.0.1:8000/v1`).

Backend-agnostic `PROTOCOL.md` v1 client/host serving:
  * `POST /v1/chat/completions` (streaming SSE & non-streaming JSON)
  * `POST /v1/completions`      (streaming SSE & non-streaming JSON; string or token-id prompt)
  * `GET  /v1/models`           (`deepseek-v4.1-flash`, `deepseek-ai/DeepSeek-V4.1-Flash`, `DeepSeek-V4.1-Flash`)
  * `GET  /health`, `/v1/health`, `/status`

DeepSeek-V4.1 native features:
  * Exact DeepSeek-V4.1 prompt rendering via HF snapshot `encoding/encoding.py` + Rust `tokenizers`.
  * Controllable `reasoning_effort` (`1..100` integer or `"low"`=50, `"medium"`=65, `"high"`=75, `"max"`=100,
    `"none"`/`0` = direct chat mode; also accepts `enable_thinking` / `chat_template_kwargs` / `thinking`).
  * Real-time streaming `<think>...</think>` separation into `delta.reasoning_content` vs `delta.content`.
  * DSML `<｜DSML｜ calls>` tool-call encoding and parsing into OpenAI `tool_calls` (`finish_reason="tool_calls"`).
  * Hardware `usage` stats on every completion: `ttft_ms`, `prefill_s`, `decode_s`, `decode_tok_s`,
    `cache_hit_rate`, and `prompt_tokens_details.cached_tokens`.
  * Zero-buffering `asyncio` raw HTTP/1.1 + `TCP_NODELAY` SSE pipeline (`< 0.1 ms/tok` proxy overhead).
  * Seamless shared-engine multiplexing: automatically attaches to `<overhang>/tmp/overhang_tt_engine.sock`
    if `overhangd` (or another engine) is already running on the 8 Wormhole cards, or spawns the configured
    Pure-TT engine (`engines/tt_dsv41.sh` or `engines/tt_mk41.sh`) directly.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import glob

# Auto-reexec into a local tt-metal Python venv if invoked with bare system python3
# so native Rust `tokenizers` is always available without manual venv activation.
_VENV_PY = os.path.join(
    os.environ.get("TT_METAL_TREE", str(Path.home() / "tt-stack" / "tt-metal-up")),
    "python_env",
    "bin",
    "python3",
)
if os.environ.get("_OVERHANG_OAI_REEXEC") != "1":
    try:
        import tokenizers as _tok_probe  # noqa: F401
    except ImportError:
        if os.path.isfile(_VENV_PY) and os.access(_VENV_PY, os.X_OK):
            os.environ["_OVERHANG_OAI_REEXEC"] = "1"
            os.execv(_VENV_PY, [_VENV_PY, *sys.argv])

import argparse
import asyncio
import collections
import copy
import json
import shlex
import signal
import socket
import time
import urllib.parse
import uuid
from typing import Any

HERE = Path(__file__).resolve().parent
OVERHANG_ROOT = HERE.parent
DEFAULT_SOCK_PATH = str(OVERHANG_ROOT / "tmp" / "overhang_tt_engine.sock")
NATIVE_MAX_CTX = 1_048_576

MODEL_ALIASES = [
    "deepseek-v4.1-flash",
    "deepseek-ai/DeepSeek-V4.1-Flash",
    "DeepSeek-V4.1-Flash",
]

EOS_TOKEN_STR = "<｜end▁of▁sentence｜>"
BOS_TOKEN_STR = "<｜begin▁of▁sentence｜>"
THINK_START_STR = "<think>"
THINK_END_STR = "</think>"
DSML_CALLS_PREFIX = "\n\n<｜DSML｜ calls"
DSML_CALLS_ALT_PREFIX = "<｜DSML｜ calls"


def _resolve_snapshot_dir(explicit: str | None = None) -> Path:
    for raw in (
        explicit,
        os.environ.get("DSV41_SNAP"),
        os.environ.get("SNAP"),
        str(Path.home() / ".cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/dba1be0a40aa45a94ad051997016db3960a90277"),
        "/host_home/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/dba1be0a40aa45a94ad051997016db3960a90277",
    ):
        if not raw:
            continue
        expanded = os.path.expanduser(raw)
        cands = sorted(glob.glob(expanded)) if any(ch in expanded for ch in "*?[") else [expanded]
        for cand in reversed(cands):
            if cand and Path(cand, "tokenizer.json").is_file():
                return Path(cand)
    for base in (
        Path.home() / ".cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots",
        Path("/host_home/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots"),
    ):
        if base.is_dir():
            snaps = sorted(base.glob("*"))
            if snaps and (snaps[-1] / "tokenizer.json").is_file():
                return snaps[-1]
    raise FileNotFoundError("Could not locate DeepSeek-V4.1-Flash snapshot directory with tokenizer.json")


def _load_dsv41_encoding(snap_dir: Path):
    enc_dir = str(snap_dir / "encoding")
    if enc_dir not in sys.path:
        sys.path.insert(0, enc_dir)
    import encoding as dsv41_enc  # type: ignore

    return dsv41_enc


def normalize_reasoning_config(body: dict[str, Any], default_thinking: bool = False) -> tuple[str, int | str | None]:
    """Resolve `(thinking_mode, reasoning_effort)` from OpenAI / DeepSeek request parameters.

    Supports:
      * `reasoning_effort`: int `1..100`, numeric string `"1"`..`"100"`, `"low"` (50), `"medium"` (65),
        `"high"` (75), `"max"` (100), or `"none"`/`"off"`/`0` (disables thinking -> `"chat"` mode).
      * `enable_thinking` / `chat_template_kwargs.enable_thinking` / `thinking={"type": "enabled"|"disabled"}`.
    """
    raw_effort = body.get("reasoning_effort")
    ct_kwargs = body.get("chat_template_kwargs")
    if isinstance(ct_kwargs, dict) and raw_effort is None:
        raw_effort = ct_kwargs.get("reasoning_effort")

    enable_flag: bool | None = None
    if "enable_thinking" in body and body["enable_thinking"] is not None:
        enable_flag = bool(body["enable_thinking"])
    elif isinstance(ct_kwargs, dict) and "enable_thinking" in ct_kwargs and ct_kwargs["enable_thinking"] is not None:
        enable_flag = bool(ct_kwargs["enable_thinking"])
    elif isinstance(body.get("thinking"), dict):
        t_type = str(body["thinking"].get("type", "")).lower()
        if t_type in ("enabled", "true", "on"):
            enable_flag = True
            if raw_effort is None and "budget" in body["thinking"]:
                raw_effort = body["thinking"]["budget"]
        elif t_type in ("disabled", "false", "off", "none"):
            enable_flag = False

    if raw_effort is not None:
        if isinstance(raw_effort, bool):
            return ("thinking", "high") if raw_effort else ("chat", None)
        if isinstance(raw_effort, (int, float)):
            val = int(round(raw_effort))
            if val <= 0:
                return ("chat", None)
            return ("thinking", max(1, min(100, val)))
        s = str(raw_effort).strip().lower()
        if s in ("", "none", "off", "false", "0", "disable", "disabled"):
            return ("chat", None)
        if s == "low":
            return ("thinking", 50)
        if s in ("medium", "med"):
            return ("thinking", 65)
        if s == "high":
            return ("thinking", 75)
        if s == "max":
            return ("thinking", 100)
        try:
            val = int(float(s))
            if val <= 0:
                return ("chat", None)
            return ("thinking", max(1, min(100, val)))
        except ValueError:
            raise ValueError(
                f"Invalid reasoning_effort={raw_effort!r}; expected int 1..100 or 'low'|'medium'|'high'|'max'|'none'"
            )

    if enable_flag is True:
        return ("thinking", 75)
    if enable_flag is False:
        return ("chat", None)
    return ("thinking", 75) if default_thinking else ("chat", None)


def _longest_Partial_suffix_match(text: str, markers: tuple[str, ...]) -> int:
    """Return number of trailing chars of `text` that are a non-empty proper prefix of any marker in `markers`."""
    hold = 0
    t_len = len(text)
    for m in markers:
        max_k = min(t_len, len(m) - 1)
        for k in range(max_k, hold, -1):
            if text.endswith(m[:k]):
                hold = k
                break
    return hold


class IncrementalDSV41Parser:
    """Zero-buffering token-stream parser separating `<think>...</think>`, `content`, `stop` sequences,
    and DeepSeek-V4.1 `<｜DSML｜ calls>` tool calls in real time."""

    def __init__(
        self,
        dsv41_enc: Any,
        initial_in_thinking: bool,
        stop_strings: list[str] | None = None,
        allow_tools: bool = True,
    ) -> None:
        self._enc = dsv41_enc
        self.state = "thinking" if initial_in_thinking else "content"
        self.stop_strings = [s for s in (stop_strings or []) if s]
        self.allow_tools = allow_tools
        self._buf = ""
        self._tool_buf = ""
        self.reasoning_acc: list[str] = []
        self.content_acc: list[str] = []
        self.hit_stop_str = False
        self.hit_eos_str = False

        dsml_markers = [DSML_CALLS_PREFIX, DSML_CALLS_ALT_PREFIX] if allow_tools else [DSML_CALLS_ALT_PREFIX]
        self._content_markers = tuple([EOS_TOKEN_STR, *dsml_markers, THINK_START_STR] + self.stop_strings)
        self._thinking_markers = (THINK_END_STR, EOS_TOKEN_STR, DSML_CALLS_PREFIX)

    def feed_text(self, piece: str) -> list[tuple[str, str]]:
        """Feed decoded UTF-8 piece; return list of `(kind, delta_str)` where `kind` is `'reasoning'` or `'content'`."""
        if not piece or self.hit_stop_str or self.hit_eos_str:
            return []
        out: list[tuple[str, str]] = []
        if self.state == "tools":
            self._tool_buf += piece
            if EOS_TOKEN_STR in self._tool_buf:
                self._tool_buf = self._tool_buf.split(EOS_TOKEN_STR, 1)[0]
                self.hit_eos_str = True
            return out

        self._buf += piece
        while self._buf and not self.hit_stop_str and not self.hit_eos_str:
            if self.state == "thinking":
                # Strip accidental leading `<think>` if model repeats it
                if self._buf.startswith(THINK_START_STR):
                    self._buf = self._buf[len(THINK_START_STR) :]
                    continue
                idx_end = self._buf.find(THINK_END_STR)
                idx_eos = self._buf.find(EOS_TOKEN_STR)
                idx_dsml = self._buf.find(DSML_CALLS_PREFIX)

                candidates = [(p, tag) for p, tag in ((idx_end, "end"), (idx_eos, "eos"), (idx_dsml, "dsml")) if p >= 0]
                if candidates:
                    pos, tag = min(candidates, key=lambda x: x[0])
                    if pos > 0:
                        chunk = self._buf[:pos]
                        self.reasoning_acc.append(chunk)
                        out.append(("reasoning", chunk))
                    if tag == "end":
                        self._buf = self._buf[pos + len(THINK_END_STR) :]
                        self.state = "content"
                        continue
                    if tag == "eos":
                        self._buf = ""
                        self.hit_eos_str = True
                        break
                    # Transition straight from thinking to DSML tool calls
                    self._tool_buf = self._buf[pos:]
                    self._buf = ""
                    self.state = "tools"
                    break

                hold = _longest_Partial_suffix_match(self._buf, self._thinking_markers)
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    chunk = self._buf[:emit_len]
                    self._buf = self._buf[emit_len:]
                    self.reasoning_acc.append(chunk)
                    out.append(("reasoning", chunk))
                break

            # state == "content"
            if not self.content_acc and not self.reasoning_acc and self._buf.startswith(THINK_START_STR):
                self._buf = self._buf[len(THINK_START_STR) :]
                self.state = "thinking"
                continue

            # Check EOS, DSML tool calls, and user stop strings
            events: list[tuple[int, str, str]] = []
            p_eos = self._buf.find(EOS_TOKEN_STR)
            if p_eos >= 0:
                events.append((p_eos, "eos", EOS_TOKEN_STR))
            p_dsml = self._buf.find(DSML_CALLS_PREFIX)
            if p_dsml >= 0:
                events.append((p_dsml, "dsml", DSML_CALLS_PREFIX))
            elif not self.content_acc and self._buf.startswith(DSML_CALLS_ALT_PREFIX):
                events.append((0, "dsml_alt", DSML_CALLS_ALT_PREFIX))
            for st in self.stop_strings:
                p_st = self._buf.find(st)
                if p_st >= 0:
                    events.append((p_st, "stop", st))

            if events:
                pos, kind, marker = min(events, key=lambda x: x[0])
                if pos > 0:
                    chunk = self._buf[:pos]
                    self.content_acc.append(chunk)
                    out.append(("content", chunk))
                if kind == "eos":
                    self._buf = ""
                    self.hit_eos_str = True
                    break
                if kind == "stop":
                    self._buf = ""
                    self.hit_stop_str = True
                    break
                # DSML tool call block started
                rest = self._buf[pos:]
                if kind == "dsml_alt" and not rest.startswith("\n\n"):
                    rest = "\n\n" + rest
                self._tool_buf = rest
                self._buf = ""
                self.state = "tools"
                if EOS_TOKEN_STR in self._tool_buf:
                    self._tool_buf = self._tool_buf.split(EOS_TOKEN_STR, 1)[0]
                    self.hit_eos_str = True
                break

            hold = _longest_Partial_suffix_match(self._buf, self._content_markers)
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                chunk = self._buf[:emit_len]
                self._buf = self._buf[emit_len:]
                self.content_acc.append(chunk)
                out.append(("content", chunk))
            break

        return out

    def finalize(self) -> tuple[list[tuple[str, str]], list[dict[str, Any]]]:
        """Flush any held trailing bytes and parse any `<｜DSML｜ calls>` block into OpenAI `tool_calls`."""
        tail_events: list[tuple[str, str]] = []
        if self._buf and not self.hit_stop_str and not self.hit_eos_str:
            clean = self._buf.replace(EOS_TOKEN_STR, "")
            self._buf = ""
            if clean:
                if self.state == "thinking":
                    self.reasoning_acc.append(clean)
                    tail_events.append(("reasoning", clean))
                elif self.state == "content":
                    self.content_acc.append(clean)
                    tail_events.append(("content", clean))

        parsed_tools: list[dict[str, Any]] = []
        if self.state == "tools" and self._tool_buf:
            t_txt = self._tool_buf
            prefix = DSML_CALLS_PREFIX
            if t_txt.startswith(prefix):
                after_idx = len(prefix)
                try:
                    _, _, raw_calls = self._enc.parse_tool_calls(after_idx, t_txt)
                    oai_calls = self._enc.tool_calls_to_openai_format(raw_calls)
                    for idx, tc in enumerate(oai_calls):
                        tc_with_id = {
                            "index": idx,
                            "id": f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": tc["function"],
                        }
                        if "namespace" in tc:
                            tc_with_id["namespace"] = tc["namespace"]
                        parsed_tools.append(tc_with_id)
                except Exception:
                    # Fallback regex parser if generation hit max_tokens mid-DSML block
                    import re

                    for idx, m_inv in enumerate(
                        re.finditer(
                            r'<｜DSML｜ invoke\s+name="(.*?)">\n(.*?)(?:</｜DSML｜ invoke>|$)',
                            t_txt,
                            flags=re.DOTALL,
                        )
                    ):
                        t_name, body_inv = m_inv.group(1), m_inv.group(2)
                        args_dict: dict[str, Any] = {}
                        for m_p in re.finditer(
                            r'<｜DSML｜ parameter\s+name="(.*?)"\s+string="(true|false)">(.*?)</｜DSML｜ parameter>',
                            body_inv,
                            flags=re.DOTALL,
                        ):
                            pk, is_str, pv = m_p.group(1), m_p.group(2), m_p.group(3)
                            if is_str == "true":
                                args_dict[pk] = pv
                            else:
                                try:
                                    args_dict[pk] = json.loads(pv)
                                except Exception:
                                    args_dict[pk] = pv
                        parsed_tools.append(
                            {
                                "index": idx,
                                "id": f"call_{uuid.uuid4().hex[:12]}",
                                "type": "function",
                                "function": {"name": t_name, "arguments": json.dumps(args_dict, ensure_ascii=False)},
                            }
                        )
        return tail_events, parsed_tools


class IncrementalTokenDecoder:
    """Fast token-by-token UTF-8 stream decoder holding back incomplete multi-byte UTF-8 replacement chars."""

    def __init__(self, tokenizer: Any, skip_ids: set[int]) -> None:
        self._tok = tokenizer
        self._skip_ids = skip_ids
        self._tail_win: collections.deque[int] = collections.deque(maxlen=6)

    def push(self, tok_id: int) -> str:
        if tok_id in self._skip_ids:
            return ""
        tid = int(tok_id)
        prev_win = list(self._tail_win)
        self._tail_win.append(tid)
        if not prev_win:
            first = self._tok.decode([tid], skip_special_tokens=False)
            return "" if first.endswith("\ufffd") else first

        # Decode tail window [last <=6 tokens] vs [last <=6 + new token] to preserve BPE byte-level merges in O(1)
        prev_tail = self._tok.decode(prev_win, skip_special_tokens=False)
        curr_tail = self._tok.decode(prev_win + [tid], skip_special_tokens=False)
        if curr_tail.endswith("\ufffd"):
            return ""
        # Handle previously held incomplete UTF-8 sequence if prev_tail ended with \ufffd
        if prev_tail.endswith("\ufffd"):
            clean_prev = prev_tail.rstrip("\ufffd")
            if curr_tail.startswith(clean_prev):
                return curr_tail[len(clean_prev) :]
        if curr_tail.startswith(prev_tail):
            return curr_tail[len(prev_tail) :]
        return self._tok.decode([tid], skip_special_tokens=False).rstrip("\ufffd")


class EngineBridge:
    """Async `PROTOCOL.md` v1 client connecting either to an already-live shared Unix domain socket
    (e.g. `overhangd`'s engine) or spawning & managing a Pure-TT engine child process."""

    def __init__(
        self,
        engine_cmd: str,
        sock_path: str = DEFAULT_SOCK_PATH,
        prefer_shared_socket: bool = True,
        attach_only: bool = False,
    ) -> None:
        self.engine_cmd = engine_cmd
        self.sock_path = sock_path
        self.prefer_shared_socket = prefer_shared_socket or attach_only
        self.attach_only = attach_only

        self._conn_lock = asyncio.Lock()
        self._gen_lock = asyncio.Lock()
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._mode: str = "disconnected"  # "socket" | "subprocess" | "disconnected"
        self.ready_info: dict[str, Any] = {}
        self.ready_event = asyncio.Event()
        self.last_error: str | None = None

        self._req_seq = 1
        self._pending: dict[int, asyncio.Queue[dict[str, Any]]] = {}
        self._pump_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        # Tracked only in exclusive subprocess mode for compact `reset: false` delta sends
        self._slot_history: list[int] = []

    @property
    def is_ready(self) -> bool:
        return self.ready_event.is_set() and self._writer is not None and not self._writer.is_closing()

    async def ensure_connected(self) -> None:
        if self.is_ready:
            return
        async with self._conn_lock:
            if self.is_ready:
                return
            self.ready_event.clear()
            self.last_error = None

            # 1. Try attaching to an already-running shared engine Unix socket (`overhangd` or sibling server).
            # If another serving engine (`dsv41/tt/serve.py` or `serve_loop.py`) is currently booting on `cards.lock`,
            # wait briefly for its socket to appear rather than spawning a duplicate container behind it.
            if self.prefer_shared_socket and self.sock_path:
                holder_file = OVERHANG_ROOT / "mk" / "harness" / "cards.holder"
                wait_deadline = time.monotonic() + 90.0
                while not os.path.exists(self.sock_path) and time.monotonic() < wait_deadline:
                    try:
                        htxt = holder_file.read_text() if holder_file.is_file() else ""
                    except OSError:
                        htxt = ""
                    if ("dsv41/tt/serve.py" in htxt or "serve_loop.py" in htxt) and self._proc is None:
                        await asyncio.sleep(0.5)
                        continue
                    break

                if os.path.exists(self.sock_path):
                    try:
                        reader, writer = await asyncio.wait_for(
                            asyncio.open_unix_connection(self.sock_path, limit=16 * 1024 * 1024),
                            timeout=2.0,
                        )
                        raw = await asyncio.wait_for(reader.readline(), timeout=5.0)
                        if raw:
                            msg = json.loads(raw.decode("utf-8"))
                            if msg.get("ready") is True:
                                self._reader = reader
                                self._writer = writer
                                self._mode = "socket"
                                self.ready_info = msg
                                self._slot_history = []
                                self._pump_task = asyncio.create_task(self._pump_stdout(reader))
                                self.ready_event.set()
                                print(
                                    f"[openai_server] attached to live shared engine socket {self.sock_path}: {msg}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                return
                        writer.close()
                    except Exception as exc:
                        print(
                            f"[openai_server] note: socket {self.sock_path} not attachable ({exc!r}); falling back",
                            file=sys.stderr,
                            flush=True,
                        )

            if self.attach_only:
                self.last_error = f"Shared engine socket {self.sock_path} is not available (--attach-only)"
                raise RuntimeError(self.last_error)

            # 2. Spawn dedicated Pure-TT PROTOCOL v1 subprocess (`engines/tt_dsv41.sh` or `tt_mk41.sh` or custom cmd)
            argv = shlex.split(self.engine_cmd)
            child_env = os.environ.copy()
            default_dspark = "0" if "tt_mk41.sh" in self.engine_cmd else "1"
            child_env.setdefault("MK_DSPARK", child_env.get("DSV41_DSPARK", default_dspark))
            child_env.setdefault("MK_DSPARK_K", "5")
            child_env.setdefault("MK_DSPARK_TAU", "-0.5")
            child_env.setdefault("MK_VERIFY_SMFAST", "0")
            child_env.setdefault("MK_MX_DSPARK_RESERVE_MB", "220")
            child_env.setdefault("MK_MX_RESERVE_MB", "300")
            child_env.setdefault("MK_MX_PAGE_CQ", "1")
            print(f"[openai_server] spawning engine subprocess: {argv}", file=sys.stderr, flush=True)
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(OVERHANG_ROOT),
                env=child_env,
                limit=16 * 1024 * 1024,
            )
            assert proc.stdout is not None and proc.stdin is not None and proc.stderr is not None
            self._proc = proc
            self._stderr_task = asyncio.create_task(self._forward_stderr(proc.stderr))

            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    rc = await proc.wait()
                    self.last_error = f"Engine exited with code {rc} before emitting ready"
                    raise RuntimeError(self.last_error)
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception:
                    continue
                if msg.get("ready") is True:
                    self._reader = proc.stdout
                    self._writer = proc.stdin
                    self._mode = "subprocess"
                    self.ready_info = msg
                    self._slot_history = []
                    self._pump_task = asyncio.create_task(self._pump_stdout(proc.stdout))
                    self.ready_event.set()
                    print(f"[openai_server] engine ready: {msg}", file=sys.stderr, flush=True)
                    return

    async def _forward_stderr(self, stderr_stream: asyncio.StreamReader) -> None:
        try:
            while True:
                line = await stderr_stream.readline()
                if not line:
                    break
                sys.stderr.buffer.write(line)
                sys.stderr.buffer.flush()
        except Exception:
            pass

    async def _pump_stdout(self, reader: asyncio.StreamReader) -> None:
        try:
            while True:
                raw = await reader.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception:
                    continue
                rid = msg.get("id")
                if rid is not None:
                    q = self._pending.get(int(rid))
                    if q is not None:
                        q.put_nowait(msg)
        except Exception as exc:
            self.last_error = str(exc)
        finally:
            self.ready_event.clear()
            for q in list(self._pending.values()):
                q.put_nowait({"error": self.last_error or "engine connection closed"})

    async def send_stop(self, rid: int) -> None:
        w = self._writer
        if w is None or w.is_closing():
            return
        try:
            payload = (json.dumps({"id": rid, "stop": True}, separators=(",", ":")) + "\n").encode("utf-8")
            w.write(payload)
            await w.drain()
        except Exception:
            pass

    async def generate_stream(self, full_ids: list[int], max_tokens: int):
        """Async generator yielding `("tok", int)` and finally `("done", dict)` for `full_ids`."""
        await self.ensure_connected()
        async with self._gen_lock:
            if not self.is_ready:
                await self.ensure_connected()
            assert self._writer is not None

            rid = self._req_seq
            self._req_seq += 1
            q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            self._pending[rid] = q

            # Use `reset: false` delta append whenever our per-client slot history matches the prefix
            use_warm = (
                len(self._slot_history) > 0
                and len(full_ids) > len(self._slot_history)
                and full_ids[: len(self._slot_history)] == self._slot_history
            )
            send_ids = full_ids[len(self._slot_history) :] if use_warm else full_ids
            req_line = (
                json.dumps(
                    {"id": rid, "ids": send_ids, "n": int(max_tokens), "reset": not use_warm},
                    separators=(",", ":"),
                )
                + "\n"
            ).encode("utf-8")

            emitted_ids: list[int] = []
            completed_cleanly = False
            t_send = time.perf_counter()
            t_first: float | None = None
            t_last: float | None = None
            try:
                self._writer.write(req_line)
                await self._writer.drain()

                while True:
                    msg = await q.get()
                    if "error" in msg:
                        self._slot_history = []
                        raise RuntimeError(str(msg["error"]))
                    if "tok" in msg:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        t_last = now
                        t_id = int(msg["tok"])
                        emitted_ids.append(t_id)
                        yield ("tok", t_id)
                    if msg.get("done") is True:
                        completed_cleanly = True
                        self._slot_history = list(full_ids) + emitted_ids
                        n_out = int(msg.get("n_out", len(emitted_ids)))
                        prefill_s = float(
                            msg.get(
                                "prefill_s",
                                (t_first - t_send) if t_first is not None else (time.perf_counter() - t_send),
                            )
                        )
                        decode_s = float(
                            msg.get(
                                "decode_s",
                                (t_last - t_first) if (t_first is not None and t_last is not None and n_out >= 2) else 0.0,
                            )
                        )
                        decode_tok_s = float(
                            msg.get(
                                "decode_tok_s",
                                ((n_out - 1) / decode_s) if (n_out >= 2 and decode_s > 0.0) else 0.0,
                            )
                        )
                        hit = float(msg.get("hit", (len(self._slot_history) / max(1, len(full_ids))) if use_warm else 0.0))
                        cached_toks = int(
                            msg.get(
                                "cached_tokens",
                                int(round(hit * len(full_ids))),
                            )
                        )
                        yield (
                            "done",
                            {
                                "n_out": n_out,
                                "prefill_s": prefill_s,
                                "ttft_ms": round(prefill_s * 1000.0, 2),
                                "decode_s": decode_s,
                                "decode_tok_s": round(decode_tok_s, 3),
                                "hit": round(hit, 4),
                                "cached_tokens": cached_toks,
                            },
                        )
                        break
            finally:
                if not completed_cleanly:
                    await self.send_stop(rid)
                    # Drain up to 2s for engine's terminal `done` after cancel so `_slot_history` stays synced!
                    try:
                        while True:
                            rem_msg = await asyncio.wait_for(q.get(), timeout=2.0)
                            if "tok" in rem_msg:
                                emitted_ids.append(int(rem_msg["tok"]))
                            if rem_msg.get("done") is True or "error" in rem_msg:
                                if rem_msg.get("done") is True:
                                    self._slot_history = list(full_ids) + emitted_ids
                                else:
                                    self._slot_history = []
                                break
                    except Exception:
                        self._slot_history = []
                self._pending.pop(rid, None)

    async def shutdown(self) -> None:
        if self._writer is not None:
            try:
                self._writer.close()
                await self._writer.wait_closed()
            except Exception:
                pass
            self._writer = None
        if self._proc is not None and self._proc.returncode is None:
            try:
                self._proc.terminate()
                await asyncio.wait_for(self._proc.wait(), timeout=15.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


class OpenAIServer:
    """Ultra-low-overhead HTTP/1.1 + SSE server (`< 0.1 ms/tok` framing + `TCP_NODELAY`)."""

    def __init__(
        self,
        bridge: EngineBridge,
        snap_dir: Path,
        default_thinking: bool = False,
    ) -> None:
        from tokenizers import Tokenizer

        self.bridge = bridge
        self.snap_dir = snap_dir
        self.tokenizer = Tokenizer.from_file(str(snap_dir / "tokenizer.json"))
        self.enc = _load_dsv41_encoding(snap_dir)
        self.default_thinking = default_thinking
        self.t_start = time.time()

        self.bos_id = int(self.tokenizer.token_to_id(BOS_TOKEN_STR) or 0)
        self.eos_id = int(self.tokenizer.token_to_id(EOS_TOKEN_STR) or 1)
        self._skip_decode_ids = {self.eos_id}

    def encode_prompt(self, text: str) -> list[int]:
        return [int(x) for x in self.tokenizer.encode(text, add_special_tokens=False).ids]

    def effective_max_ctx(self) -> int:
        raw = self.bridge.ready_info.get("max_ctx")
        if raw is not None:
            return int(raw)
        env_raw = os.environ.get("MK_SERVE_MAX_CTX", os.environ.get("DSV41_MAX_CTX"))
        return int(env_raw) if env_raw else NATIVE_MAX_CTX

    def build_chat_prompt(self, body: dict[str, Any]) -> tuple[str, list[int], str, int | str | None]:
        raw_messages = body.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError("'messages' must be a non-empty list")

        messages = copy.deepcopy(raw_messages)
        for m in messages:
            if m.get("role") == "developer":
                m["role"] = "system"
            if m.get("content") is None:
                m["content"] = ""

        has_tools = bool(body.get("tools"))
        resp_fmt = body.get("response_format")
        has_resp_fmt = isinstance(resp_fmt, dict) and resp_fmt.get("type") in ("json_schema", "json_object")
        if (has_tools or has_resp_fmt) and messages[0].get("role") != "system":
            messages.insert(0, {"role": "system", "content": ""})

        if has_tools:
            messages[0]["tools"] = copy.deepcopy(body["tools"])

        if has_resp_fmt:
            assert isinstance(resp_fmt, dict)
            schema_obj = resp_fmt.get("json_schema", {}).get("schema") or resp_fmt.get("schema") or {"type": "object"}
            messages[0]["response_format"] = schema_obj

        thinking_mode, effort = normalize_reasoning_config(body, default_thinking=self.default_thinking)
        prompt_str = self.enc.encode_messages(
            messages,
            thinking_mode=thinking_mode,
            drop_thinking=bool(body.get("drop_thinking", True)),
            add_default_bos_token=True,
            reasoning_effort=effort,
        )
        ids = self.encode_prompt(prompt_str)
        return prompt_str, ids, thinking_mode, effort

    @staticmethod
    def _build_usage(prompt_tokens: int, completion_tokens: int, done_stats: dict[str, Any]) -> dict[str, Any]:
        cached_toks = int(done_stats.get("cached_tokens", 0))
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_toks},
            "ttft_ms": done_stats.get("ttft_ms", 0.0),
            "prefill_s": round(float(done_stats.get("prefill_s", 0.0)), 4),
            "decode_s": round(float(done_stats.get("decode_s", 0.0)), 4),
            "decode_tok_s": done_stats.get("decode_tok_s", 0.0),
            "cache_hit_rate": done_stats.get("hit", 0.0),
        }

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        sock = writer.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        try:
            while not writer.is_closing():
                req_line = await reader.readline()
                if not req_line:
                    break
                parts = req_line.decode("latin-1", errors="replace").strip().split(" ")
                if len(parts) < 2:
                    break
                method = parts[0].upper()
                raw_target = parts[1]
                path = urllib.parse.urlsplit(raw_target).path

                headers: dict[str, str] = {}
                while True:
                    hline = await reader.readline()
                    if not hline or hline in (b"\r\n", b"\n"):
                        break
                    h_str = hline.decode("latin-1", errors="replace").strip()
                    if ":" in h_str:
                        hk, hv = h_str.split(":", 1)
                        headers[hk.strip().lower()] = hv.strip()

                if headers.get("expect", "").lower() == "100-continue":
                    writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
                    await writer.drain()

                body_bytes = b""
                if headers.get("transfer-encoding", "").lower() == "chunked":
                    chunks: list[bytes] = []
                    while True:
                        sz_line = await reader.readline()
                        if not sz_line:
                            break
                        sz = int(sz_line.split(b";", 1)[0].strip(), 16)
                        if sz == 0:
                            await reader.readline()
                            break
                        chunks.append(await reader.readexactly(sz))
                        await reader.readline()
                    body_bytes = b"".join(chunks)
                elif "content-length" in headers:
                    c_len = int(headers["content-length"])
                    if c_len > 0:
                        body_bytes = await reader.readexactly(c_len)

                keep_alive = headers.get("connection", "").lower() != "close"

                if method == "OPTIONS":
                    await self._send_json(writer, 200, {"ok": True}, keep_alive=keep_alive)
                    if not keep_alive:
                        break
                    continue

                keep_conn = await self._dispatch(method, path, body_bytes, writer, keep_alive)
                if not keep_conn:
                    break
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
            pass
        except Exception as exc:
            try:
                await self._send_json(
                    writer,
                    500,
                    {"error": {"message": str(exc), "type": "internal_server_error"}},
                    keep_alive=False,
                )
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _send_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        payload: dict[str, Any],
        keep_alive: bool = True,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        reason = {
            200: "OK",
            400: "Bad Request",
            404: "Not Found",
            405: "Method Not Allowed",
            500: "Internal Server Error",
            503: "Service Unavailable",
        }.get(status, "OK")
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn_hdr = "keep-alive" if keep_alive else "close"
        hdr_lines = [
            f"HTTP/1.1 {status} {reason}",
            "Content-Type: application/json; charset=utf-8",
            f"Content-Length: {len(data)}",
            "Access-Control-Allow-Origin: *",
            "Access-Control-Allow-Headers: Content-Type, Authorization",
            "Access-Control-Allow-Methods: GET, POST, OPTIONS",
            f"Connection: {conn_hdr}",
        ]
        if extra_headers:
            for k, v in extra_headers.items():
                hdr_lines.append(f"{k}: {v}")
        hdr_bytes = ("\r\n".join(hdr_lines) + "\r\n\r\n").encode("latin-1")
        writer.write(hdr_bytes + data)
        await writer.drain()

    async def _begin_sse(self, writer: asyncio.StreamWriter) -> None:
        hdr = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache, no-transform\r\n"
            "X-Accel-Buffering: no\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n"
        ).encode("latin-1")
        writer.write(hdr)
        await writer.drain()

    @staticmethod
    async def _write_sse_obj(writer: asyncio.StreamWriter, obj: dict[str, Any]) -> None:
        line = ("data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n\n").encode("utf-8")
        writer.write(line)
        await writer.drain()

    async def _dispatch(
        self,
        method: str,
        path: str,
        body_bytes: bytes,
        writer: asyncio.StreamWriter,
        keep_alive: bool,
    ) -> bool:
        if method == "GET" and path in ("/health", "/v1/health", "/status"):
            if (
                not self.bridge.is_ready
                and self.bridge.prefer_shared_socket
                and self.bridge.sock_path
                and os.path.exists(self.bridge.sock_path)
            ):
                try:
                    await asyncio.wait_for(self.bridge.ensure_connected(), timeout=1.5)
                except Exception:
                    pass
            eff_max_ctx = self.effective_max_ctx()
            eng_info = {"max_ctx": eff_max_ctx, **self.bridge.ready_info}
            st = "ready" if self.bridge.is_ready else ("error" if self.bridge.last_error else "loading")
            await self._send_json(
                writer,
                200,
                {
                    "status": st,
                    "ok": self.bridge.last_error is None,
                    "engine_ready": self.bridge.is_ready,
                    "mode": self.bridge._mode,
                    "model": MODEL_ALIASES[0],
                    "models": MODEL_ALIASES,
                    "max_ctx": eff_max_ctx,
                    "engine_info": eng_info,
                    "slot_history_tokens": len(self.bridge._slot_history),
                    "uptime_s": round(time.time() - self.t_start, 2),
                    "last_error": self.bridge.last_error,
                },
                keep_alive=keep_alive,
            )
            return keep_alive

        if method == "GET" and path in ("/v1/models", "/models"):
            created = int(self.t_start)
            max_ctx = self.effective_max_ctx()
            data_list = [
                {
                    "id": mid,
                    "object": "model",
                    "created": created,
                    "owned_by": "deepseek-ai",
                    "max_ctx": max_ctx,
                    "context_window": max_ctx,
                    "context_length": max_ctx,
                    "max_model_len": max_ctx,
                }
                for mid in MODEL_ALIASES
            ]
            await self._send_json(
                writer,
                200,
                {"object": "list", "max_ctx": max_ctx, "data": data_list},
                keep_alive=keep_alive,
            )
            return keep_alive

        if method == "POST" and path in ("/v1/chat/completions", "/chat/completions"):
            try:
                body = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
            except Exception as exc:
                await self._send_json(
                    writer,
                    400,
                    {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}},
                    keep_alive=False,
                )
                return False
            return await self._handle_chat_completions(body, writer, keep_alive)

        if method == "POST" and path in ("/v1/completions", "/completions"):
            try:
                body = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
            except Exception as exc:
                await self._send_json(
                    writer,
                    400,
                    {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}},
                    keep_alive=False,
                )
                return False
            return await self._handle_completions(body, writer, keep_alive)

        await self._send_json(
            writer,
            404,
            {"error": {"message": f"Unknown route {method} {path}", "type": "not_found_error"}},
            keep_alive=keep_alive,
        )
        return keep_alive

    @staticmethod
    def _extract_stop_strings(body: dict[str, Any]) -> list[str]:
        raw = body.get("stop")
        if raw is None:
            return []
        if isinstance(raw, str):
            return [raw] if raw else []
        if isinstance(raw, list):
            return [str(s) for s in raw if s]
        return []

    @staticmethod
    def _extract_max_tokens(body: dict[str, Any], default: int = 512) -> int:
        val = body.get("max_completion_tokens")
        if val is None:
            val = body.get("max_tokens")
        return max(1, int(val)) if val is not None else default

    async def _handle_chat_completions(
        self,
        body: dict[str, Any],
        writer: asyncio.StreamWriter,
        keep_alive: bool,
    ) -> bool:
        try:
            _, prompt_ids, thinking_mode, _ = self.build_chat_prompt(body)
        except Exception as exc:
            await self._send_json(
                writer,
                400,
                {"error": {"message": str(exc), "type": "invalid_request_error"}},
                keep_alive=keep_alive,
            )
            return keep_alive

        max_ctx = self.effective_max_ctx()
        if len(prompt_ids) > max_ctx:
            await self._send_json(
                writer,
                400,
                {
                    "error": {
                        "message": (
                            f"Prompt length {len(prompt_ids)} tokens exceeds maximum context length "
                            f"max_ctx={max_ctx} (truncation is disabled)."
                        ),
                        "type": "invalid_request_error",
                        "param": "messages",
                        "code": "context_length_exceeded",
                    }
                },
                keep_alive=keep_alive,
            )
            return keep_alive

        model_name = str(body.get("model") or MODEL_ALIASES[0])
        max_tokens = self._extract_max_tokens(body, default=512)
        stop_strings = self._extract_stop_strings(body)
        stream = bool(body.get("stream", False))
        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        has_tools = bool(body.get("tools")) or any(
            isinstance(m, dict) and bool(m.get("tools")) for m in (body.get("messages") or [])
        )
        tok_dec = IncrementalTokenDecoder(self.tokenizer, skip_ids=self._skip_decode_ids)
        parser = IncrementalDSV41Parser(
            self.enc,
            initial_in_thinking=(thinking_mode == "thinking"),
            stop_strings=stop_strings,
            allow_tools=has_tools,
        )

        if stream:
            await self._begin_sse(writer)
            await self._write_sse_obj(
                writer,
                {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                },
            )

            n_gen = 0
            hit_eos_tok = False
            done_stats: dict[str, Any] = {}
            gen = self.bridge.generate_stream(prompt_ids, max_tokens)
            try:
                async for ev_kind, payload in gen:
                    if ev_kind == "tok":
                        tok_id = int(payload)
                        n_gen += 1
                        if tok_id == self.eos_id:
                            hit_eos_tok = True
                            continue
                        piece = tok_dec.push(tok_id)
                        if piece:
                            for p_kind, delta_txt in parser.feed_text(piece):
                                field_name = "reasoning_content" if p_kind == "reasoning" else "content"
                                await self._write_sse_obj(
                                    writer,
                                    {
                                        "id": cmpl_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [{"index": 0, "delta": {field_name: delta_txt}, "finish_reason": None}],
                                    },
                                )
                        if parser.hit_stop_str or parser.hit_eos_str:
                            break
                    elif ev_kind == "done":
                        done_stats = dict(payload)
            except Exception as exc:
                await self._write_sse_obj(
                    writer,
                    {"error": {"message": str(exc), "type": "engine_error"}},
                )
                writer.write(b"data: [DONE]\n\n")
                await writer.drain()
                return False
            finally:
                await gen.aclose()

            tail_events, parsed_tools = parser.finalize()
            for p_kind, delta_txt in tail_events:
                field_name = "reasoning_content" if p_kind == "reasoning" else "content"
                await self._write_sse_obj(
                    writer,
                    {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {field_name: delta_txt}, "finish_reason": None}],
                    },
                )

            if parsed_tools:
                await self._write_sse_obj(
                    writer,
                    {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"tool_calls": parsed_tools}, "finish_reason": None}],
                    },
                )
                finish_reason = "tool_calls"
            elif hit_eos_tok or parser.hit_eos_str or parser.hit_stop_str:
                finish_reason = "stop"
            elif n_gen >= max_tokens:
                finish_reason = "length"
            else:
                finish_reason = "stop"

            usage = self._build_usage(len(prompt_ids), n_gen, done_stats)
            await self._write_sse_obj(
                writer,
                {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "usage": usage,
                },
            )
            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
            return False

        # Non-streaming chat completion
        n_gen = 0
        hit_eos_tok = False
        done_stats = {}
        try:
            gen = self.bridge.generate_stream(prompt_ids, max_tokens)
            try:
                async for ev_kind, payload in gen:
                    if ev_kind == "tok":
                        tok_id = int(payload)
                        n_gen += 1
                        if tok_id == self.eos_id:
                            hit_eos_tok = True
                            continue
                        piece = tok_dec.push(tok_id)
                        if piece:
                            parser.feed_text(piece)
                        if parser.hit_stop_str or parser.hit_eos_str:
                            break
                    elif ev_kind == "done":
                        done_stats = dict(payload)
            finally:
                await gen.aclose()
        except Exception as exc:
            err_msg = str(exc)
            is_ctx = "exceeds max_ctx" in err_msg or "exceeds engine max_ctx" in err_msg
            await self._send_json(
                writer,
                400 if is_ctx else 500,
                {"error": {"message": err_msg, "type": "invalid_request_error" if is_ctx else "engine_error"}},
                keep_alive=False,
            )
            return False

        _, parsed_tools = parser.finalize()
        content_str = "".join(parser.content_acc)
        reasoning_str = "".join(parser.reasoning_acc)

        msg_out: dict[str, Any] = {
            "role": "assistant",
            "content": None if (parsed_tools and not content_str) else content_str,
        }
        if reasoning_str or thinking_mode == "thinking":
            msg_out["reasoning_content"] = reasoning_str
        if parsed_tools:
            # Strip streaming-only `index` key on non-streaming message.tool_calls
            msg_out["tool_calls"] = [{k: v for k, v in tc.items() if k != "index"} for tc in parsed_tools]
            finish_reason = "tool_calls"
        elif hit_eos_tok or parser.hit_eos_str or parser.hit_stop_str:
            finish_reason = "stop"
        elif n_gen >= max_tokens:
            finish_reason = "length"
        else:
            finish_reason = "stop"

        usage = self._build_usage(len(prompt_ids), n_gen, done_stats)
        await self._send_json(
            writer,
            200,
            {
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "message": msg_out, "finish_reason": finish_reason}],
                "usage": usage,
            },
            keep_alive=keep_alive,
            extra_headers={
                "X-TTFT-Ms": str(usage["ttft_ms"]),
                "X-Decode-Tok-S": str(usage["decode_tok_s"]),
            },
        )
        return keep_alive

    async def _handle_completions(
        self,
        body: dict[str, Any],
        writer: asyncio.StreamWriter,
        keep_alive: bool,
    ) -> bool:
        raw_prompt = body.get("prompt")
        if isinstance(raw_prompt, str):
            prompt_ids = self.encode_prompt(raw_prompt)
            if not prompt_ids or prompt_ids[0] != self.bos_id:
                prompt_ids = [self.bos_id] + prompt_ids
        elif isinstance(raw_prompt, list) and raw_prompt and all(isinstance(x, int) for x in raw_prompt):
            prompt_ids = [int(x) for x in raw_prompt]
        else:
            await self._send_json(
                writer,
                400,
                {"error": {"message": "'prompt' must be a string or non-empty list of token IDs", "type": "invalid_request_error"}},
                keep_alive=keep_alive,
            )
            return keep_alive

        max_ctx = self.effective_max_ctx()
        if len(prompt_ids) > max_ctx:
            await self._send_json(
                writer,
                400,
                {
                    "error": {
                        "message": (
                            f"Prompt length {len(prompt_ids)} tokens exceeds maximum context length "
                            f"max_ctx={max_ctx} (truncation is disabled)."
                        ),
                        "type": "invalid_request_error",
                        "param": "prompt",
                        "code": "context_length_exceeded",
                    }
                },
                keep_alive=keep_alive,
            )
            return keep_alive

        model_name = str(body.get("model") or MODEL_ALIASES[0])
        max_tokens = self._extract_max_tokens(body, default=256)
        stop_strings = self._extract_stop_strings(body)
        stream = bool(body.get("stream", False))
        cmpl_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        tok_dec = IncrementalTokenDecoder(self.tokenizer, skip_ids=self._skip_decode_ids)

        if stream:
            await self._begin_sse(writer)
            n_gen = 0
            hit_stop = False
            done_stats: dict[str, Any] = {}
            buf = ""
            markers = tuple([EOS_TOKEN_STR] + stop_strings)
            gen = self.bridge.generate_stream(prompt_ids, max_tokens)
            try:
                async for ev_kind, payload in gen:
                    if ev_kind == "tok":
                        tok_id = int(payload)
                        n_gen += 1
                        if tok_id == self.eos_id:
                            hit_stop = True
                            continue
                        piece = tok_dec.push(tok_id)
                        if piece:
                            buf += piece
                            stop_positions = [buf.find(m) for m in markers if buf.find(m) >= 0]
                            if stop_positions:
                                p0 = min(stop_positions)
                                if p0 > 0:
                                    await self._write_sse_obj(
                                        writer,
                                        {
                                            "id": cmpl_id,
                                            "object": "text_completion",
                                            "created": created,
                                            "model": model_name,
                                            "choices": [{"index": 0, "text": buf[:p0], "finish_reason": None}],
                                        },
                                    )
                                buf = ""
                                hit_stop = True
                                break
                            hold = _longest_Partial_suffix_match(buf, markers) if stop_strings else 0
                            emit_len = len(buf) - hold
                            if emit_len > 0:
                                chunk_txt = buf[:emit_len]
                                buf = buf[emit_len:]
                                await self._write_sse_obj(
                                    writer,
                                    {
                                        "id": cmpl_id,
                                        "object": "text_completion",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [{"index": 0, "text": chunk_txt, "finish_reason": None}],
                                    },
                                )
                    elif ev_kind == "done":
                        done_stats = dict(payload)
            except Exception as exc:
                await self._write_sse_obj(
                    writer,
                    {"error": {"message": str(exc), "type": "engine_error"}},
                )
                writer.write(b"data: [DONE]\n\n")
                await writer.drain()
                return False
            finally:
                await gen.aclose()

            if buf and not hit_stop:
                await self._write_sse_obj(
                    writer,
                    {
                        "id": cmpl_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "text": buf, "finish_reason": None}],
                    },
                )

            finish_reason = "stop" if hit_stop else ("length" if n_gen >= max_tokens else "stop")
            usage = self._build_usage(len(prompt_ids), n_gen, done_stats)
            await self._write_sse_obj(
                writer,
                {
                    "id": cmpl_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                    "usage": usage,
                },
            )
            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
            return False

        # Non-streaming /v1/completions
        n_gen = 0
        hit_stop = False
        done_stats = {}
        acc_text = ""
        try:
            gen = self.bridge.generate_stream(prompt_ids, max_tokens)
            try:
                async for ev_kind, payload in gen:
                    if ev_kind == "tok":
                        tok_id = int(payload)
                        n_gen += 1
                        if tok_id == self.eos_id:
                            hit_stop = True
                            continue
                        piece = tok_dec.push(tok_id)
                        if piece:
                            acc_text += piece
                            for m in [EOS_TOKEN_STR] + stop_strings:
                                p_m = acc_text.find(m)
                                if p_m >= 0:
                                    acc_text = acc_text[:p_m]
                                    hit_stop = True
                                    break
                        if hit_stop:
                            break
                    elif ev_kind == "done":
                        done_stats = dict(payload)
            finally:
                await gen.aclose()
        except Exception as exc:
            err_msg = str(exc)
            is_ctx = "exceeds max_ctx" in err_msg or "exceeds engine max_ctx" in err_msg
            await self._send_json(
                writer,
                400 if is_ctx else 500,
                {"error": {"message": err_msg, "type": "invalid_request_error" if is_ctx else "engine_error"}},
                keep_alive=False,
            )
            return False

        finish_reason = "stop" if hit_stop else ("length" if n_gen >= max_tokens else "stop")
        usage = self._build_usage(len(prompt_ids), n_gen, done_stats)
        await self._send_json(
            writer,
            200,
            {
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": acc_text, "finish_reason": finish_reason}],
                "usage": usage,
            },
            keep_alive=keep_alive,
        )
        return keep_alive


def _default_engine_cmd(backend: str) -> str:
    env_cmd = os.environ.get("OVERHANG_ENGINE_CMD")
    if env_cmd:
        return env_cmd
    b = backend.strip().lower()
    if b in ("mk41", "trackb", "dmk"):
        return str(HERE / "tt_mk41.sh")
    return str(HERE / "tt_dsv41.sh")


async def _async_main(args: argparse.Namespace) -> int:
    snap_dir = _resolve_snapshot_dir(args.snapshot)
    engine_cmd = args.engine_cmd or _default_engine_cmd(args.backend)
    bridge = EngineBridge(
        engine_cmd=engine_cmd,
        sock_path=args.engine_sock,
        prefer_shared_socket=not args.no_shared_socket,
        attach_only=args.attach_only,
    )
    app = OpenAIServer(
        bridge=bridge,
        snap_dir=snap_dir,
        default_thinking=args.default_thinking,
    )

    srv = await asyncio.start_server(app.handle_client, host=args.host, port=args.port, backlog=128)
    addrs = ", ".join(str(s.getsockname()) for s in (srv.sockets or []))
    print(
        f"[openai_server] listening on http://{args.host}:{args.port}/v1 ({addrs}) | backend={engine_cmd}",
        file=sys.stderr,
        flush=True,
    )

    stop_ev = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_ev.set)
        except NotImplementedError:
            pass

    preload_task: asyncio.Task[None] | None = None
    if not args.lazy:
        async def _bg_preload() -> None:
            try:
                await bridge.ensure_connected()
            except Exception as exc:
                print(f"[openai_server] preload error: {exc!r}", file=sys.stderr, flush=True)

        preload_task = asyncio.create_task(_bg_preload())

    try:
        await stop_ev.wait()
    finally:
        if preload_task is not None and not preload_task.done():
            preload_task.cancel()
        srv.close()
        await srv.wait_closed()
        await bridge.shutdown()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenAI-compatible SSE server for Pure-TT DeepSeek-V4.1-Flash")
    ap.add_argument("--host", default=os.environ.get("OVERHANG_OPENAI_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("OVERHANG_OPENAI_PORT", "8000")))
    ap.add_argument(
        "--backend",
        default=os.environ.get("OVERHANG_BACKEND", "mk41" if os.environ.get("MK_DMK", "0") == "1" else "dsv41"),
        choices=["dsv41", "mk41", "tracka", "trackb", "dmk"],
        help="Pure-TT PROTOCOL v1 engine launcher when spawning subprocess (default: mk41 when MK_DMK=1 else dsv41)",
    )
    ap.add_argument("--engine-cmd", default=None, help="Explicit PROTOCOL v1 engine command override")
    ap.add_argument("--engine-sock", "--sock", dest="engine_sock", default=os.environ.get("OVERHANG_ENGINE_SOCK", DEFAULT_SOCK_PATH))
    ap.add_argument("--no-shared-socket", action="store_true", help="Always spawn dedicated subprocess instead of attaching to live socket")
    ap.add_argument(
        "--attach-only",
        action="store_true",
        default=(os.environ.get("OVERHANG_ATTACH_ONLY", "0") == "1"),
        help="Attach exclusively to live shared Unix socket; never spawn a fallback engine subprocess",
    )
    ap.add_argument("--lazy", action="store_true", default=(os.environ.get("OVERHANG_LAZY_LOAD", "0") == "1"))
    ap.add_argument("--default-thinking", action="store_true", default=(os.environ.get("OVERHANG_DEFAULT_THINKING", "0") == "1"))
    ap.add_argument("--snapshot", default=None, help="Path to DeepSeek-V4.1-Flash HF snapshot directory")
    args = ap.parse_args()
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
