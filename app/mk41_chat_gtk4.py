#!/usr/bin/env python3
"""GTK4 / Libadwaita Frontend for DeepSeek-V4.1-Flash (MK41 / overhangd)."""
from __future__ import annotations

import http.client
import json
import os
import threading
import time
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, GLib, Gtk, Pango  # noqa: E402

DEFAULT_HOST = os.environ.get("OVERHANG_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("OVERHANG_PORT", "8000"))
SERVE_STATE_PATH = Path(__file__).resolve().parents[1] / "mk/engine/serve/_data/serve_state.json"
REASONING_MODES = [("Direct (Fast)", "none"), ("Think: Low", "low"), ("Think: Medium", "medium"), ("Think: High", "high"), ("Think: Max", "max")]

CSS = """
window {
    background-color: #1a1b26;
    color: #c0caf5;
}
headerbar {
    background-color: #16161e;
    color: #c0caf5;
    border-bottom: 1px solid #292e42;
}
.msg-user {
    background-color: #283457;
    color: #c0caf5;
    border-radius: 12px;
    padding: 12px 16px;
}
.msg-assistant {
    background-color: #24283b;
    color: #c0caf5;
    border-radius: 12px;
    padding: 12px 16px;
    border: 1px solid #292e42;
}
.msg-role {
    font-weight: 700;
    font-size: 0.85em;
    color: #7aa2f7;
    margin-bottom: 4px;
}
.msg-role-user {
    font-weight: 700;
    font-size: 0.85em;
    color: #bb9af7;
    margin-bottom: 4px;
}
.msg-meta {
    font-size: 0.80em;
    color: #565f89;
    margin-top: 6px;
    font-family: monospace;
}
.status-pill {
    background-color: #1f2335;
    color: #9ece6a;
    border-radius: 8px;
    padding: 4px 10px;
    font-family: monospace;
    font-size: 0.85em;
}
.input-box {
    background-color: #16161e;
    border-top: 1px solid #292e42;
    padding: 12px;
}
entry.chat-entry {
    background-color: #24283b;
    color: #c0caf5;
    border: 1px solid #3b4261;
    border-radius: 8px;
    padding: 8px 12px;
}
"""


class ChatBubble(Gtk.Box):
    def __init__(self, role: str, text: str = ""):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self.role = role
        is_user = role == "user"

        self.set_margin_top(6)
        self.set_margin_bottom(6)
        self.set_margin_start(48 if is_user else 12)
        self.set_margin_end(12 if is_user else 48)
        self.set_halign(Gtk.Align.END if is_user else Gtk.Align.FILL)
        self.add_css_class("msg-user" if is_user else "msg-assistant")

        role_lbl = Gtk.Label(label="You" if is_user else "DeepSeek-V4.1-Flash (MK41)")
        role_lbl.set_halign(Gtk.Align.START)
        role_lbl.add_css_class("msg-role-user" if is_user else "msg-role")
        self.append(role_lbl)

        self.body_lbl = Gtk.Label(label=text)
        self.body_lbl.set_halign(Gtk.Align.START)
        self.body_lbl.set_xalign(0.0)
        self.body_lbl.set_wrap(True)
        self.body_lbl.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self.body_lbl.set_selectable(True)
        self.append(self.body_lbl)

        self.meta_lbl = Gtk.Label(label="")
        self.meta_lbl.set_halign(Gtk.Align.START)
        self.meta_lbl.add_css_class("msg-meta")
        self.meta_lbl.set_visible(False)
        self.append(self.meta_lbl)

    def set_text(self, text: str) -> None:
        self.body_lbl.set_text(text)

    def set_meta(self, meta: str) -> None:
        self.meta_lbl.set_text(meta)
        self.meta_lbl.set_visible(bool(meta))


class Mk41ChatWindow(Adw.ApplicationWindow):
    def __init__(self, app: Adw.Application):
        super().__init__(application=app, title="DeepSeek-V4.1-Flash — MK41 Local")
        self.set_default_size(900, 720)

        self.messages: list[dict[str, str]] = []
        self.generating = False
        self._cancel_flag = threading.Event()

        root_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.set_content(root_box)

        # HeaderBar
        header = Adw.HeaderBar()
        title_widget = Adw.WindowTitle(
            title="DeepSeek-V4.1-Flash (MK41)",
            subtitle=f"1x8 Wormhole B0 • http://{DEFAULT_HOST}:{DEFAULT_PORT}",
        )
        header.set_title_widget(title_widget)
        self.title_widget = title_widget

        # Status badge on left of header
        self.status_lbl = Gtk.Label(label="● Ready")
        self.status_lbl.add_css_class("status-pill")
        header.pack_start(self.status_lbl)

        # Max tokens spinner + Reasoning selector + Clear button on right of header
        tok_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        tok_lbl = Gtk.Label(label="Max tok:")
        adj = Gtk.Adjustment(value=1024, lower=16, upper=32768, step_increment=64, page_increment=256)
        self.max_tok_spin = Gtk.SpinButton(adjustment=adj, climb_rate=1, digits=0)
        tok_box.append(tok_lbl)
        tok_box.append(self.max_tok_spin)
        header.pack_end(tok_box)

        self.reason_dd = Gtk.DropDown.new_from_strings([label for label, _ in REASONING_MODES])
        self.reason_dd.set_selected(0)
        header.pack_end(self.reason_dd)

        clear_btn = Gtk.Button(label="New Chat")
        clear_btn.connect("clicked", self._on_clear_clicked)
        header.pack_end(clear_btn)

        root_box.append(header)

        # Scrollable chat transcript
        self.scroller = Gtk.ScrolledWindow()
        self.scroller.set_vexpand(True)
        self.scroller.set_hexpand(True)
        self.scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)

        self.chat_list = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.chat_list.set_margin_top(14)
        self.chat_list.set_margin_bottom(14)
        self.chat_list.set_margin_start(14)
        self.chat_list.set_margin_end(14)
        self.scroller.set_child(self.chat_list)
        root_box.append(self.scroller)

        # Bottom input bar
        input_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        input_bar.add_css_class("input-box")

        self.entry = Gtk.Entry()
        self.entry.set_hexpand(True)
        self.entry.set_placeholder_text("Message DeepSeek-V4.1-Flash (press Enter to send)...")
        self.entry.add_css_class("chat-entry")
        self.entry.connect("activate", self._on_send)
        input_bar.append(self.entry)

        self.send_btn = Gtk.Button(label="Send")
        self.send_btn.add_css_class("suggested-action")
        self.send_btn.connect("clicked", self._on_send)
        input_bar.append(self.send_btn)

        root_box.append(input_bar)

        # Welcome bubble
        welcome = ChatBubble(
            "assistant",
            "Connected to overhangd (DeepSeek-V4.1-Flash MK41 megakernel build on 1x8 Wormhole B0).\n"
            "Type a prompt below and press Enter to stream tokens over SSE.",
        )
        self.chat_list.append(welcome)

        # Periodic telemetry refresh
        self._refresh_telemetry()
        GLib.timeout_add_seconds(3, self._refresh_telemetry)
        self.entry.grab_focus()

    def _scroll_to_bottom(self) -> bool:
        vadj = self.scroller.get_vadjustment()
        vadj.set_value(vadj.get_upper() - vadj.get_page_size())
        return False

    def _refresh_telemetry(self) -> bool:
        try:
            if SERVE_STATE_PATH.exists():
                st = json.loads(SERVE_STATE_PATH.read_text())
                hb = st.get("heartbeat_count", 0)
                turns = st.get("turns", [])
                if turns:
                    last = turns[-1]
                    tok_s = last.get("decode_tok_s_steady", 0.0)
                    hit = last.get("hit", 0.0)
                    self.status_lbl.set_text(f"● Ready • {tok_s:.1f} tok/s • hit {hit*100:.0f}% • hb {hb}")
                else:
                    self.status_lbl.set_text(f"● Ready • startup {st.get('startup_s', 0)}s • hb {hb}")
        except Exception:
            pass
        return True

    def _on_clear_clicked(self, _btn: Gtk.Button) -> None:
        if self.generating:
            self._cancel_flag.set()
        self.messages.clear()
        child = self.chat_list.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling()
            self.chat_list.remove(child)
            child = nxt
        welcome = ChatBubble("assistant", "Conversation cleared. Ready for a new prompt.")
        self.chat_list.append(welcome)

    def _on_send(self, _widget: Gtk.Widget) -> None:
        if self.generating:
            self._cancel_flag.set()
            return
        text = self.entry.get_text().strip()
        if not text:
            return
        self.entry.set_text("")

        user_bubble = ChatBubble("user", text)
        self.chat_list.append(user_bubble)
        self.messages.append({"role": "user", "content": text})

        asst_bubble = ChatBubble("assistant", "…")
        self.chat_list.append(asst_bubble)
        GLib.idle_add(self._scroll_to_bottom)

        max_tokens = int(self.max_tok_spin.get_value())
        sel_idx = int(self.reason_dd.get_selected())
        reasoning_effort = REASONING_MODES[sel_idx][1] if 0 <= sel_idx < len(REASONING_MODES) else "none"
        self.generating = True
        self._cancel_flag.clear()
        self.send_btn.set_label("Stop")
        self.status_lbl.set_text("● Generating…")

        msgs_snapshot = list(self.messages)
        threading.Thread(
            target=self._stream_worker,
            args=(msgs_snapshot, max_tokens, reasoning_effort, asst_bubble),
            daemon=True,
        ).start()

    def _stream_worker(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        reasoning_effort: str,
        bubble: ChatBubble,
    ) -> None:
        body = json.dumps(
            {
                "model": "deepseek-v4.1-flash",
                "messages": messages,
                "max_tokens": max_tokens,
                "reasoning_effort": reasoning_effort,
                "temperature": 0.0,
                "stream": True,
            }
        ).encode("utf-8")

        t0 = time.perf_counter()
        ttft: float | None = None
        tok_times: list[float] = []
        think_pieces: list[str] = []
        ans_pieces: list[str] = []
        err_msg: str | None = None

        try:
            conn = http.client.HTTPConnection(DEFAULT_HOST, DEFAULT_PORT, timeout=3600)
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=body,
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err_msg = f"HTTP {resp.status}: {resp.read().decode('utf-8', errors='replace')}"
            else:
                while not self._cancel_flag.is_set():
                    raw = resp.fp.readline()
                    if not raw:
                        break
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    now = time.perf_counter()
                    evt = json.loads(payload)
                    if "error" in evt:
                        err_msg = evt["error"].get("message", str(evt["error"]))
                        break
                    choices = evt.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    r_piece = delta.get("reasoning_content")
                    c_piece = delta.get("content")
                    if r_piece or c_piece:
                        if ttft is None:
                            ttft = now - t0
                        tok_times.append(now)
                        if r_piece:
                            think_pieces.append(r_piece)
                        if c_piece:
                            ans_pieces.append(c_piece)
                        think_str = "".join(think_pieces)
                        ans_str = "".join(ans_pieces)
                        if think_str and ans_str:
                            current_text = f"💭 [Thinking]\n{think_str}\n\n────────────────────────\n{ans_str}"
                        elif think_str:
                            current_text = f"💭 [Thinking…]\n{think_str}"
                        else:
                            current_text = ans_str
                        GLib.idle_add(bubble.set_text, current_text)
                        GLib.idle_add(self._scroll_to_bottom)
            conn.close()
        except Exception as e:
            err_msg = str(e)

        total_s = time.perf_counter() - t0
        think_full = "".join(think_pieces)
        ans_full = "".join(ans_pieces)
        if think_full and ans_full:
            full_reply = f"💭 [Thinking]\n{think_full}\n\n────────────────────────\n{ans_full}"
        else:
            full_reply = ans_full or think_full
        if err_msg and not full_reply:
            full_reply = f"[Error: {err_msg}]"

        if len(tok_times) >= 2:
            steady_s = tok_times[-1] - tok_times[0]
            tok_s = (len(tok_times) - 1) / steady_s if steady_s > 0 else 0.0
        else:
            tok_s = len(tok_times) / total_s if total_s > 0 else 0.0

        meta = f"TTFT: {(ttft or total_s)*1000:.1f} ms  |  Decode: {tok_s:.1f} tok/s  |  Events: {len(tok_times)}  |  Total: {total_s:.2f} s"

        def _finish_ui() -> bool:
            bubble.set_text(full_reply or "(empty response)")
            bubble.set_meta(meta)
            history_content = ans_full if ans_full else full_reply
            if history_content and not err_msg:
                self.messages.append({"role": "assistant", "content": history_content})
            self.generating = False
            self.send_btn.set_label("Send")
            self._refresh_telemetry()
            self._scroll_to_bottom()
            return False

        GLib.idle_add(_finish_ui)


class Mk41ChatApp(Adw.Application):
    def __init__(self):
        super().__init__(application_id="ai.overhang.mk41chat")
        self.connect("activate", self._on_activate)

    def _on_activate(self, app: Adw.Application) -> None:
        style_mgr = Adw.StyleManager.get_default()
        style_mgr.set_color_scheme(Adw.ColorScheme.FORCE_DARK)

        provider = Gtk.CssProvider()
        provider.load_from_data(CSS.encode("utf-8"))
        Gtk.StyleContext.add_provider_for_display(
            Gdk.Display.get_default(),
            provider,
            Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
        )

        win = Mk41ChatWindow(app)
        win.present()


if __name__ == "__main__":
    app = Mk41ChatApp()
    app.run(None)
