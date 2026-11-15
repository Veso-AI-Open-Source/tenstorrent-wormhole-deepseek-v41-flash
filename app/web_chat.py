#!/usr/bin/env python3
"""Zero-dependency Web Chat UI for DeepSeek-V4.1-Flash (MK41 Pure-TT on 1x8 Wormhole B0).
Serves a sleek dark-mode SSE streaming interface on http://127.0.0.1:8080 talking directly to http://127.0.0.1:8000/v1.
"""
from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOST = os.environ.get("OVERHANG_WEB_HOST", "127.0.0.1")
PORT = int(os.environ.get("OVERHANG_WEB_PORT", "8080"))
API_BASE = os.environ.get("OVERHANG_API_BASE", "http://127.0.0.1:8000/v1")
SERVE_STATE = Path(__file__).resolve().parents[1] / "mk/engine/serve/_data/serve_state.json"

HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>DeepSeek-V4.1-Flash • 8x Wormhole B0 (MK41)</title>
<style>
  :root {
    --bg: #0f111a; --panel: #161926; --card: #1e2235; --user: #273663;
    --border: #2a304d; --fg: #e2e8f0; --muted: #8b95b5; --accent: #7aa2f7; --ok: #9ece6a;
  }
  * { box-sizing: border-box; }
  body { margin: 0; height: 100vh; display: flex; flex-direction: column; background: var(--bg); color: var(--fg);
         font: 15px/1.55 system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  header { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 12px 20px;
           background: var(--panel); border-bottom: 1px solid var(--border); flex-wrap: wrap; }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand h1 { margin: 0; font-size: 16px; font-weight: 700; color: #fff; }
  .pill { font: 12px monospace; background: #1a2233; color: var(--ok); border: 1px solid #2b3b55;
          padding: 4px 10px; border-radius: 999px; }
  .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  select, input[type=number], button {
    background: var(--card); color: var(--fg); border: 1px solid var(--border); border-radius: 8px;
    padding: 6px 10px; font-size: 13px;
  }
  button { cursor: pointer; font-weight: 600; }
  button.primary { background: #3d59a1; border-color: #5475c7; color: #fff; }
  button.danger { background: #7f293a; border-color: #a63a50; color: #fff; }
  #chat { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 14px; max-width: 980px; width: 100%; margin: 0 auto; }
  .msg { padding: 14px 16px; border-radius: 12px; border: 1px solid var(--border); background: var(--card); white-space: pre-wrap; word-break: break-word; }
  .msg.user { align-self: flex-end; background: var(--user); max-width: 82%; }
  .msg.assistant { align-self: stretch; }
  .role { font-size: 12px; font-weight: 700; color: var(--accent); margin-bottom: 6px; text-transform: uppercase; letter-spacing: 0.04em; }
  .msg.user .role { color: #bb9af7; }
  details.think { margin-bottom: 10px; background: #141724; border: 1px solid #252b42; border-radius: 8px; padding: 8px 12px; color: var(--muted); font-size: 13.5px; }
  details.think summary { cursor: pointer; font-weight: 600; color: #9aa5ce; }
  .meta { margin-top: 8px; font: 12px monospace; color: var(--muted); }
  footer { background: var(--panel); border-top: 1px solid var(--border); padding: 12px 20px; }
  .composer { max-width: 980px; margin: 0 auto; display: flex; gap: 10px; }
  textarea { flex: 1; resize: none; height: 54px; background: var(--card); color: var(--fg); border: 1px solid var(--border);
             border-radius: 10px; padding: 12px 14px; font: inherit; outline: none; }
  textarea:focus { border-color: var(--accent); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>DeepSeek-V4.1-Flash (552B MoE • Pure-TT MK41)</h1>
    <span class="pill" id="statusPill">● Connecting…</span>
  </div>
  <div class="controls">
    <label>Mode:
      <select id="reasoning">
        <option value="none" selected>Direct (Fast)</option>
        <option value="low">Think: Low</option>
        <option value="medium">Think: Medium</option>
        <option value="high">Think: High</option>
        <option value="max">Think: Max</option>
      </select>
    </label>
    <label>Max tok:
      <input id="maxTokens" type="number" min="16" max="32768" step="64" value="1024" style="width:88px"/>
    </label>
    <button id="clearBtn">New Chat</button>
  </div>
</header>
<main id="chat">
  <div class="msg assistant">
    <div class="role">DeepSeek-V4.1-Flash (8× Wormhole B0)</div>
    <div>Ready on <code>127.0.0.1:8000/v1</code> (1M native context, 100% Pure Tenstorrent). Enter a prompt below — press <b>Enter</b> to send, <b>Shift+Enter</b> for newline.</div>
  </div>
</main>
<footer>
  <div class="composer">
    <textarea id="prompt" placeholder="Ask DeepSeek-V4.1-Flash anything…" autofocus></textarea>
    <button id="sendBtn" class="primary">Send</button>
  </div>
</footer>
<script>
const API_BASE = __API_BASE__;
const chatEl = document.getElementById('chat');
const promptEl = document.getElementById('prompt');
const sendBtn = document.getElementById('sendBtn');
const clearBtn = document.getElementById('clearBtn');
const statusPill = document.getElementById('statusPill');
let messages = [];
let controller = null;

async function pollStatus() {
  try {
    const r = await fetch('/telemetry');
    const st = await r.json();
    const turns = st.turns || [];
    const last = turns[turns.length - 1];
    if (last) {
      statusPill.textContent = `● Ready • ${(last.decode_tok_s_steady||0).toFixed(1)} tok/s • ctx ${(st.allocated_kv_seq||0).toLocaleString()} • hb ${st.heartbeat_count||0}`;
    } else {
      statusPill.textContent = `● Ready • ctx ${(st.allocated_kv_seq||0).toLocaleString()} • hb ${st.heartbeat_count||0}`;
    }
  } catch (e) {
    statusPill.textContent = '● Live (:8000/v1)';
  }
}
setInterval(pollStatus, 3000);
pollStatus();

function addBubble(role, text) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  const r = document.createElement('div');
  r.className = 'role';
  r.textContent = role === 'user' ? 'You' : 'DeepSeek-V4.1-Flash';
  const body = document.createElement('div');
  body.textContent = text;
  const meta = document.createElement('div');
  meta.className = 'meta';
  div.append(r, body, meta);
  chatEl.appendChild(div);
  chatEl.scrollTop = chatEl.scrollHeight;
  return { div, body, meta };
}

clearBtn.onclick = () => {
  if (controller) controller.abort();
  messages = [];
  chatEl.innerHTML = '';
  addBubble('assistant', 'Conversation cleared. Ready for a new prompt.');
};

promptEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendBtn.click();
  }
});

sendBtn.onclick = async () => {
  if (controller) { controller.abort(); return; }
  const text = promptEl.value.trim();
  if (!text) return;
  promptEl.value = '';
  addBubble('user', text);
  messages.push({ role: 'user', content: text });

  const b = addBubble('assistant', '…');
  controller = new AbortController();
  sendBtn.textContent = 'Stop';
  sendBtn.className = 'danger';

  const t0 = performance.now();
  let ttft = null;
  let tokTimes = [];
  let think = '';
  let answer = '';

  try {
    const resp = await fetch(API_BASE + '/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        model: 'deepseek-v4.1-flash',
        messages,
        max_tokens: parseInt(document.getElementById('maxTokens').value || '1024', 10),
        reasoning_effort: document.getElementById('reasoning').value,
        temperature: 0.0,
        stream: true
      })
    });
    if (!resp.ok) throw new Error('HTTP ' + resp.status + ': ' + (await resp.text()));

    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\\n');
      buf = lines.pop();
      for (const raw of lines) {
        const line = raw.trim();
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (payload === '[DONE]') break;
        const evt = JSON.parse(payload);
        if (evt.error) throw new Error(evt.error.message || JSON.stringify(evt.error));
        const d = (evt.choices && evt.choices[0] && evt.choices[0].delta) || {};
        if (d.reasoning_content || d.content) {
          const now = performance.now();
          if (ttft === null) ttft = now - t0;
          tokTimes.push(now);
          if (d.reasoning_content) think += d.reasoning_content;
          if (d.content) answer += d.content;
          b.body.innerHTML = '';
          if (think) {
            const det = document.createElement('details');
            det.className = 'think';
            det.open = !answer;
            const sum = document.createElement('summary');
            sum.textContent = answer ? 'Thought process' : 'Thinking…';
            const pre = document.createElement('div');
            pre.textContent = think;
            det.append(sum, pre);
            b.body.appendChild(det);
          }
          if (answer) {
            const ansDiv = document.createElement('div');
            ansDiv.textContent = answer;
            b.body.appendChild(ansDiv);
          }
          chatEl.scrollTop = chatEl.scrollHeight;
        }
      }
    }
    const totalS = (performance.now() - t0) / 1000;
    const steadyS = tokTimes.length >= 2 ? (tokTimes[tokTimes.length - 1] - tokTimes[0]) / 1000 : totalS;
    const tps = tokTimes.length >= 2 ? (tokTimes.length - 1) / steadyS : tokTimes.length / Math.max(0.001, totalS);
    b.meta.textContent = `TTFT: ${(ttft || totalS*1000).toFixed(0)} ms  |  Decode: ${tps.toFixed(1)} tok/s  |  Tokens: ${tokTimes.length}  |  Total: ${totalS.toFixed(2)} s`;
    if (answer || think) messages.push({ role: 'assistant', content: answer || think });
  } catch (err) {
    if (err.name !== 'AbortError') {
      b.body.textContent = (answer || think || '') + `\\n[Error: ${err.message}]`;
    } else {
      b.meta.textContent = 'Stopped by user.';
    }
  } finally {
    controller = null;
    sendBtn.textContent = 'Send';
    sendBtn.className = 'primary';
    pollStatus();
  }
};
</script>
</body>
</html>
""".replace("__API_BASE__", json.dumps(API_BASE))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            data = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path.startswith("/telemetry"):
            payload = b"{}"
            if SERVE_STATE.is_file():
                payload = SERVE_STATE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(404)
        self.end_headers()


if __name__ == "__main__":
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"[web_chat] serving http://{HOST}:{PORT} -> {API_BASE}", flush=True)
    srv.serve_forever()
