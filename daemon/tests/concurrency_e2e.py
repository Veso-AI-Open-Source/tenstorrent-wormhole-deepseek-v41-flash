#!/usr/bin/env python3
"""End-to-end concurrency proof for overhangd (PROTOCOL v2).

Phase 1 runs each prompt ALONE through /v1/chat/completions and records the
answer. Phase 2 fires all of them at once. The test passes only if every
concurrent answer is byte-identical to the same prompt's solo answer -- i.e.
the slots are genuinely isolated -- and reports the speedup.

  python3 tests/concurrency_e2e.py --url http://127.0.0.1:11544 -n 8 --max-tokens 16

Options:
  -n / --concurrency   how many simultaneous conversations (default 8)
  --max-tokens         tokens per completion (default 16)
  --stream             drive the SSE path instead of the blocking one
  --skip-solo          only run the concurrent phase (timing only, no isolation
                       check) -- useful when a solo pass would be too slow
"""
import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request

PROMPTS = [
    "Name one primary colour.",
    "What is two plus two?",
    "Say the word banana.",
    "Which planet is closest to the sun?",
    "Give me a single fruit name.",
    "What comes after Monday?",
    "Spell the word cat.",
    "How many legs does a spider have?",
    "Name a big cat.",
    "What is the capital of France?",
    "Say hello in Spanish.",
    "Name an ocean.",
    "What colour is grass?",
    "Count to three.",
    "Name a musical instrument.",
    "What is the opposite of up?",
    "Name a metal.",
    "How many days in a week?",
    "Name a shape with three sides.",
    "What is ice made of?",
    "Name a farm animal.",
    "What is the first letter of the alphabet?",
    "Name a season.",
    "What is the boiling point of water in Celsius?",
    "Name a programming language.",
    "What is the square root of nine?",
    "Name a bird that cannot fly.",
    "What gas do humans breathe out?",
    "Name a continent.",
    "How many sides does a cube have?",
    "Name a citrus fruit.",
    "What is the largest mammal?",
]


def post(url, body, timeout):
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def complete(url, messages, max_tokens, stream, timeout):
    """Returns (text, seconds, n_tokens_estimate). `messages` is a prompt
    string or an OpenAI-style message list."""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    body = {
        "model": "overhang",
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": bool(stream),
    }
    t0 = time.monotonic()
    try:
        r = post(url, body, timeout)
    except urllib.error.HTTPError as e:
        return ("HTTP %d: %s" % (e.code, e.read().decode()[:200]), time.monotonic() - t0, 0)
    if not stream:
        d = json.loads(r.read().decode())
        if "error" in d:
            return ("ERROR: " + json.dumps(d["error"]), time.monotonic() - t0, 0)
        ch = d["choices"][0]["message"]["content"]
        n = d.get("usage", {}).get("completion_tokens", 0)
        return (ch, time.monotonic() - t0, n)
    text, n = "", 0
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        d = json.loads(payload)
        if "error" in d:
            return ("ERROR: " + json.dumps(d["error"]), time.monotonic() - t0, 0)
        delta = d["choices"][0].get("delta", {})
        if delta.get("content"):
            text += delta["content"]
            n += 1
    return (text, time.monotonic() - t0, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:11544")
    ap.add_argument("-n", "--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--skip-solo", action="store_true")
    ap.add_argument("--turns", type=int, default=1,
                    help="turns per conversation; >1 exercises the daemon's "
                         "per-slot history and the engine's warm append")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--pad", type=int, default=0,
                    help="prepend N filler words so the prompt is LONG enough "
                         "to exercise chunked prefill (>=32 tokens/chunk). "
                         "Keep prompt+max_tokens under the engine's KIMI_T_MAX.")
    a = ap.parse_args()

    n = a.concurrency
    filler = ("Consider the following background note carefully before you "
              "answer, and keep the answer short. ")
    pad = " ".join((filler * 40).split()[:a.pad]) + " " if a.pad else ""
    prompts = [pad + PROMPTS[i % len(PROMPTS)] + " (#%d)" % i for i in range(n)]

    def conversation(i):
        """Run `--turns` turns, returning (joined text, seconds, tokens)."""
        msgs, texts, dt, ntok = [], [], 0.0, 0
        for k in range(a.turns):
            msgs.append({"role": "user",
                         "content": prompts[i] if k == 0
                         else "And again, turn %d." % (k + 1)})
            t, d, nt = complete(a.url, msgs, a.max_tokens, a.stream, a.timeout)
            msgs.append({"role": "assistant", "content": t})
            texts.append(t)
            dt += d
            ntok += nt
        return (" | ".join(texts), dt, ntok)

    solo = {}
    solo_total = 0.0
    if not a.skip_solo:
        print("=== phase 1: %d prompts, one at a time ===" % n, flush=True)
        for i in range(n):
            text, dt, ntok = conversation(i)
            solo[i] = text
            solo_total += dt
            print("  [%2d] %6.2fs %3d tok  %r" % (i, dt, ntok, text[:60]), flush=True)
        distinct = len(set(solo.values()))
        print("  solo total: %.2fs   distinct solo answers: %d/%d" %
              (solo_total, distinct, n), flush=True)
        if distinct == 1:
            print("  WARNING: every prompt produced the same answer -- the "
                  "isolation check below is vacuous for this model", flush=True)

    print("=== phase 2: the same %d prompts, all at once ===" % n, flush=True)
    results = [None] * n
    times = [0.0] * n
    ntoks = [0] * n

    def worker(i):
        results[i], times[i], ntoks[i] = conversation(i)

    t0 = time.monotonic()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - t0

    bad = 0
    for i in range(n):
        tag = ""
        if not a.skip_solo:
            if results[i] == solo[i]:
                tag = "MATCH"
            else:
                tag = "*** DIFFERS ***"
                bad += 1
        print("  [%2d] %6.2fs %3d tok %-15s %r" % (i, times[i], ntoks[i], tag, results[i][:60]),
              flush=True)

    tot_tok = sum(ntoks)
    print()
    print("concurrent wall: %.2fs for %d requests, %d tokens" % (wall, n, tot_tok))
    print("aggregate: %.2f tok/s   per-request mean latency: %.2fs"
          % (tot_tok / wall if wall else 0.0, sum(times) / n))
    if not a.skip_solo:
        print("solo total was %.2fs -> speedup %.2fx" % (solo_total, solo_total / wall if wall else 0))
        print("ISOLATION: %s (%d/%d identical)" % ("PASS" if bad == 0 else "FAIL", n - bad, n))
    err = sum(1 for r in results if r.startswith(("ERROR", "HTTP")))
    if err:
        print("ERRORS: %d requests failed" % err)
    return 1 if (bad or err) else 0


if __name__ == "__main__":
    sys.exit(main())
