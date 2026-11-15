#!/usr/bin/env python3
"""Mock engine speaking the PROTOCOL.md engine side, for overhangd testing.

Two modes, selected by MOCK_SLOTS:

  MOCK_SLOTS unset or 1  -> v1 engine, byte-identical to the original mock:
      blocking stdin loop, no `slots` in the ready line, no `slot` key on any
      response, three fixed tokens [9906, 11, 220] per request.

  MOCK_SLOTS = N > 1     -> v2 engine: advertises N slots, reads stdin
      non-blocking so requests are admitted while generating, round-robins one
      token per active slot per pump, and interleaves the output lines.

v2 token streams are a pure deterministic function of the slot's context ids
(prompt, or history+suffix on a warm append) and the step index -- so a stream
that is contaminated by another slot is trivially detectable, and a warm
continuation must produce exactly what a cold full-prompt request would.

Env:
  MOCK_SLOTS        slots to advertise (default 1 = v1 mode)
  MOCK_NTOK         tokens per request, capped by the request's `n` (default 8)
  MOCK_DELAY        seconds per token per slot (default 0.01)
  MOCK_SLOW_TOKEN   a prompt containing this id becomes a slow slot (31337)
  MOCK_SLOW_DELAY   seconds per token for a slow slot (default 0.5)
  MOCK_VOCAB        comma-separated token ids to draw from (default: any)
  MOCK_DIE_AFTER    exit(1) after N emitted tokens, to test engine death

Stats/logs go to stderr only.
"""
import json
import os
import select
import sys
import time

FIXED_TOKENS = [9906, 11, 220]

SLOTS = int(os.environ.get("MOCK_SLOTS", "1") or "1")
NTOK = int(os.environ.get("MOCK_NTOK", "8"))
DELAY = float(os.environ.get("MOCK_DELAY", "0.01"))
SLOW_TOKEN = int(os.environ.get("MOCK_SLOW_TOKEN", "31337"))
SLOW_DELAY = float(os.environ.get("MOCK_SLOW_DELAY", "0.5"))
# Optional id whitelist so the emitted stream is decodable by a small test
# tokenizer (e.g. MOCK_VOCAB=9906,11,220). Empty = any id below 60000.
VOCAB = [int(x) for x in os.environ.get("MOCK_VOCAB", "").split(",") if x.strip()]
# Crash simulation: exit hard after this many tokens across all slots (0 = never).
DIE_AFTER = int(os.environ.get("MOCK_DIE_AFTER", "0"))


def log(msg):
    print("mock_engine: " + msg, file=sys.stderr, flush=True)


def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def stream_for(ctx, k):
    """Deterministic token stream for a context. Pure function of (ctx, i)."""
    h = 2166136261
    for t in ctx:
        h = ((h ^ (t & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    out = []
    for _ in range(k):
        h = (h * 1103515245 + 12345) & 0xFFFFFFFF
        out.append(VOCAB[h % len(VOCAB)] if VOCAB else h % 60000)
    return out


# ------------------------------------------------------------------ v1 mode

def serve_v1():
    emit({"ready": True, "model": "mock", "n_layers": 40, "vocab": 248320})
    log("ready (v1, 1 slot)")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        rid = req.get("id")
        if req.get("stop"):
            emit({"id": rid, "done": True, "n_out": 0, "prefill_s": 0.0,
                  "decode_s": 0.0, "hit": 0.0})
            continue
        log("request id=%s n_ids=%d n=%s reset=%s"
            % (rid, len(req.get("ids", [])), req.get("n"), req.get("reset")))
        for tok in FIXED_TOKENS:
            time.sleep(0.01)
            emit({"id": rid, "tok": tok})
        emit({"id": rid, "done": True, "n_out": len(FIXED_TOKENS),
              "prefill_s": 0.01, "decode_s": 0.03, "hit": 0.5})


# ------------------------------------------------------------------ v2 mode

class LineReader:
    """Non-blocking whole-line reader over fd 0."""

    def __init__(self, fd=0):
        self.fd = fd
        self.buf = b""
        self.eof = False
        os.set_blocking(fd, False)

    def poll(self, timeout):
        """Return whatever complete lines are available; blocks <= timeout."""
        if self.eof:
            return []
        r, _, _ = select.select([self.fd], [], [], timeout)
        if not r:
            return []
        try:
            chunk = os.read(self.fd, 1 << 16)
        except BlockingIOError:
            return []
        if not chunk:
            self.eof = True
            return []
        self.buf += chunk
        lines = self.buf.split(b"\n")
        self.buf = lines.pop()
        return [l.decode().strip() for l in lines if l.strip()]


class Slot:
    __slots__ = ("ctx", "id", "want", "i", "plan", "t0", "delay", "n_new",
                 "next_at")

    def __init__(self):
        self.ctx = []       # ids representing this slot's engine state
        self.id = None      # in-flight request id, None = free
        self.want = 0
        self.i = 0
        self.plan = []
        self.t0 = 0.0
        self.delay = DELAY
        self.n_new = 0
        self.next_at = 0.0


def serve_v2():
    slots = [Slot() for _ in range(SLOTS)]
    emit({"ready": True, "model": "mock", "n_layers": 40, "vocab": 248320,
          "slots": SLOTS})
    log("ready (v2, %d slots)" % SLOTS)
    reader = LineReader()
    pending = []
    emitted = [0]

    def finish(s, n_out):
        emit({"id": s.id, "slot": slots.index(s), "done": True, "n_out": n_out,
              "prefill_s": 0.01, "decode_s": round(time.monotonic() - s.t0, 4),
              "hit": 0.5})
        s.id = None

    while True:
        active = [s for s in slots if s.id is not None]
        pending.extend(reader.poll(0.0 if active else 0.05))
        while pending:
            line = pending.pop(0)
            req = json.loads(line)
            rid = req.get("id")
            si = int(req.get("slot") or 0)
            if si < 0 or si >= SLOTS:
                emit({"id": rid, "slot": si, "error": "bad slot %d" % si})
                continue
            s = slots[si]
            if req.get("stop"):
                if s.id == rid:
                    finish(s, s.n_new)
                else:
                    emit({"id": rid, "slot": si, "done": True, "n_out": 0,
                          "prefill_s": 0.0, "decode_s": 0.0, "hit": 0.0})
                continue
            if s.id is not None:
                emit({"id": rid, "slot": si, "error": "slot busy"})
                continue
            ids = req.get("ids") or []
            if req.get("reset", True):
                s.ctx = list(ids)
            else:
                s.ctx = s.ctx + list(ids)
            k = min(int(req.get("n") or 0), NTOK)
            s.id = rid
            s.want = k
            s.i = 0
            s.n_new = 0
            s.plan = stream_for(s.ctx, k)
            s.t0 = time.monotonic()
            s.delay = SLOW_DELAY if SLOW_TOKEN in s.ctx else DELAY
            s.next_at = time.monotonic() + s.delay
            log("admit id=%s slot=%d ctx=%d n=%d%s"
                % (rid, si, len(s.ctx), k, " SLOW" if s.delay != DELAY else ""))
            if k == 0:
                finish(s, 0)
        if reader.eof and not any(s.id is not None for s in slots):
            return
        # one step pump: advance every slot whose next token is due. Each slot
        # keeps its own cadence, so a slow slot cannot hold up a fast one --
        # exactly the property the daemon test asserts.
        active = [s for s in slots if s.id is not None]
        if not active:
            continue
        now = time.monotonic()
        due = min(s.next_at for s in active)
        if due > now:
            # wake early if a new request shows up meanwhile
            for line in reader.poll(min(due - now, 0.05)):
                pending.append(line)
            continue
        for s in active:
            if s.next_at > time.monotonic():
                continue
            tok = s.plan[s.i]
            s.i += 1
            s.n_new += 1
            s.next_at += s.delay
            emit({"id": s.id, "slot": slots.index(s), "tok": tok})
            emitted[0] += 1
            if DIE_AFTER and emitted[0] >= DIE_AFTER:
                log("simulated crash after %d tokens" % emitted[0])
                os._exit(1)
            if s.i >= s.want:
                s.ctx.extend(s.plan)
                finish(s, s.n_new)


def main():
    # Test hook: containers named *_bad simulate an engine that dies before
    # printing the ready line (SNAP is set by the daemon when spawning).
    if os.environ.get("SNAP", "").endswith("_bad"):
        sys.exit(1)
    if SLOTS > 1:
        serve_v2()
    else:
        serve_v1()


if __name__ == "__main__":
    main()
