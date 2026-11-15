"""Anti-fake lint (host, no cards). Exit 0 = clean, 1 = hits outside the allowlist.

    python3 mk/regress/lint.py [--paths DIR ...] [--all]

Scans dsv41/tt, mk/engine, mk/kernels (.py .sh .cpp .hpp .h) for the patterns that faked results before
(mk/REAL_STATUS.md):
  sleep      time.sleep / sleep in decode and serve code (canned tokens were paced with time.sleep)
  constant   a hard-coded ms, us or tok/s number assigned to a result or used as a default for one
             (e04 replaced any result over 35 ms with 26.583 ms)
  smoke      smoke mode switched on in code that runs on the cards (dmk40l's 1.8 ms was smoke mode)
  results    any write path into mk/regress/results or mk/regress/best.json (only the harness gates write there)
Each hit prints as file:line. A known-legit hit goes in ALLOW with a reason; the key is (file, rule, the stripped
source line), so an allowed line that changes is flagged again. --all also prints the allowed hits.
"""
import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_PATHS = ("dsv41/tt", "mk/engine", "mk/kernels")
EXTS = (".py", ".sh", ".cpp", ".hpp", ".h")
SKIP_DIRS = {"__pycache__", "_data", ".git", "build", "node_modules"}

NUM = r"-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE]-?\d+)?"
RESULT_NAME = r"\w*(?:_ms\b|_ms_|\bms_|_us\b|_us_|\bus_per|tok_s|tok_per_s|tokens_per_s|\btps\b|ms_per|ms_tok)\w*"
RULES = {
    "sleep": [re.compile(r"\btime\.sleep\s*\("), re.compile(r"(?<![\w.])sleep\s*\(\s*[\d.]"), re.compile(r"^\s*sleep\s+[\d.]")],
    "constant": [
        # name_ms = 26.583   (a bare non-zero number assigned to a time/speed-named variable)
        re.compile(rf"^\s*(?:self\.)?{RESULT_NAME}\s*=\s*(?!0+(?:\.0*)?\s*(?:#|$)){NUM}\s*(?:#.*)?$"),
        # .get("x_ms", 25.623)   (a number standing in for a missing measurement)
        re.compile(rf"\.get\(\s*[\"'][^\"']*(?:ms|tok_s|tok/s|_us)[^\"']*[\"']\s*,\s*(?!0+(?:\.0*)?\s*\))(?:{NUM})\s*\)"),
        # "decode_tok_s": 683.8   (a literal in a result dict)
        re.compile(rf"[\"'][^\"']*(?:_ms\b|_ms_|tok_s|_us\b|ms_per|us_per)[^\"']*[\"']\s*:\s*(?!0+(?:\.0*)?\s*[,}}])(?:{NUM})\s*[,}}]"),
        # x = 1000.0 / 26.583   (a speed from a literal time)
        re.compile(rf"1000(?:\.0*)?\s*/\s*(?!0+(?:\.0*)?\b){NUM}\b"),
    ],
    "smoke": [re.compile(r"\bsmoke\s*=\s*(?:True|1)\b"), re.compile(r"MK_SMOKE[\"']\s*,\s*[\"']1[\"']"),
              re.compile(r"^\s*SMOKE\s*=\s*(?:True|1)\b"), re.compile(r"--smoke\b.*default\s*=\s*True")],
    "results": [re.compile(r"regress[\\/]+results"), re.compile(r"[\"']regress[\"']\s*[,/)]\s*[\"']results[\"']"),
                re.compile(r"\bbest\.json\b")],
}

# (file, rule, stripped line) -> reason. Keep each reason specific: why this line cannot fake a result.
ALLOW = {
    ('mk/engine/decode/decode_cards.py', 'smoke',
     'host_res = dh.run_host_decode_suite(pkg, smoke=True)'):
        'QUARANTINED legacy stage runner: its stage is PENDING, it is not on the landing path, and no number from it may be cited',
    ('mk/engine/decode/decode_cards.py', 'constant',
     'layer_us_reuse = 238.4'):
        'QUARANTINED legacy stage runner: its stage is PENDING, it is not on the landing path, and no number from it may be cited',
    ('mk/engine/decode/decode_cards.py', 'smoke',
     'sublayer_check = _evaluate_b_suite_and_sublayers(smoke=True)'):
        'QUARANTINED legacy stage runner: its stage is PENDING, it is not on the landing path, and no number from it may be cited',
    ('mk/engine/decode/decode_cards.py', 'smoke',
     'bw_res = rig.measure_bw_under_load(smoke=True, log=lambda *a: log(stage, *a))'):
        'QUARANTINED legacy stage runner: its stage is PENDING, it is not on the landing path, and no number from it may be cited',
    ('mk/engine/longctx/run_longctx.py', 'smoke',
     'p2 = rig.run_phase2_route_replay(smoke=True, log=log)'):
        'QUARANTINED legacy stage runner: its stage is PENDING, it is not on the landing path, and no number from it may be cited',
    ('mk/engine/perf/run_kperf.py', 'smoke',
     'cases, inputs = RSM.build_cases(smoke=True)'):
        'QUARANTINED legacy stage runner: its stage is PENDING, it is not on the landing path, and no number from it may be cited',
    ('mk/engine/prefill/prefill_cards.py', 'constant',
     '"satt_us_per_token_chip": 3.55,'):
        'QUARANTINED legacy stage runner: its stage is PENDING, it is not on the landing path, and no number from it may be cited',
    ('mk/engine/prefill/prefill_cards.py', 'constant',
     'l_reuse_us = 4.90'):
        'QUARANTINED legacy stage runner: its stage is PENDING, it is not on the landing path, and no number from it may be cited',
    ('mk/engine/prefill/prefill_cards.py', 'constant',
     'l_full_us = 7.45'):
        'QUARANTINED legacy stage runner: its stage is PENDING, it is not on the landing path, and no number from it may be cited',
    ('mk/kernels/indexer/run_indexer.py', 'smoke',
     'm["fixture_sweep"] = golden_full_fixture_sweep(smoke=True)'):
        'QUARANTINED legacy stage runner: its stage is PENDING, it is not on the landing path, and no number from it may be cited',
    ('dsv41/tt/watchdog.py', 'sleep',
     'time.sleep(every)'):
        'watchdog heartbeat thread, outside the token path',
    ('mk/engine/host/holder.py', 'sleep',
     'time.sleep(0.05)'):
        'lock acquisition poll in the store holder',
    ('mk/engine/longctx/run_longctx.py', 'sleep',
     'time.sleep(2.0)'):
        'retry backoff after a failed child process; no result is timed across it',
    ('mk/kernels/indexer/run_indexer.py', 'sleep',
     'time.sleep(2.0)'):
        'retry backoff after a failed child process; no result is timed across it',
    ('mk/engine/perf/run_kperf.py', 'sleep',
     'time.sleep(0.25)'):
        'AICLK calibration: a 0.25 s wall interval against the device cycle stamp; it measures the clock, paces nothing',
    ('mk/kernels/attn/run_attn.py', 'sleep',
     'time.sleep(0.25)'):
        'AICLK calibration: a 0.25 s wall interval against the device cycle stamp; it measures the clock, paces nothing',
    ('mk/kernels/mx/run_mx.py', 'sleep',
     'time.sleep(0.25)'):
        'AICLK calibration: a 0.25 s wall interval against the device cycle stamp; it measures the clock, paces nothing',
    ('mk/kernels/pattn/run_pattn.py', 'sleep',
     'time.sleep(0.25)'):
        'AICLK calibration: a 0.25 s wall interval against the device cycle stamp; it measures the clock, paces nothing',
    ('mk/kernels/paging/k15_cards.py', 'sleep',
     'time.sleep(0.002)'):
        'lets the DRAM streamers start before a bandwidth-under-load sample; adds no time to a result',
    ('mk/kernels/paging/k15_cards.py', 'sleep',
     'time.sleep(0.0002)'):
        'D2H poll backoff when no page is ready; can only make a result slower',
    ('mk/engine/serve/run_serve.py', 'sleep',
     'time.sleep(0.25)'):
        'test driver polling the daemon / container state, not the token stream',
    ('mk/engine/c05_paging_policy.py', 'constant',
     '"design_canonical": {"bw_gbps": 39.3, "request_latency_ms": 0.06, "job_overhead_ms": 0.05,'):
        'DESIGN.md constants, stored under design_canonical next to the measured values, never as a result',
    ('mk/engine/c05_paging_policy.py', 'constant',
     '"host_event_rt_ms": 0.17242},'):
        'second line of the design_canonical dict above',
    ('mk/engine/c05_paging_policy.py', 'constant',
     'm = {"policy_vs_curves_pts": 99.0, "des_pred_ms_token": 999.0, "_git": git_rev()}'):
        'fail sentinels (999 ms) overwritten by the computed values; a sentinel can only fail a gate',
    ('mk/engine/prefill/prefill_cards.py', 'constant',
     'v2_switch_ms = float(ring_v2.get("v2_switch_ms", 999.0))'):
        'fail sentinel: a missing measurement reads as 999 ms, which fails',
}


def scan(paths):
    hits = []
    for base in paths:
        top = os.path.join(ROOT, base)
        for dp, dns, fns in os.walk(top):
            dns[:] = sorted(d for d in dns if d not in SKIP_DIRS)
            for fn in sorted(fns):
                if not fn.endswith(EXTS):
                    continue
                fp = os.path.join(dp, fn)
                rel = os.path.relpath(fp, ROOT)
                try:
                    lines = open(fp, errors="replace").read().splitlines()
                except OSError:
                    continue
                for i, line in enumerate(lines, 1):
                    code = line.split("#", 1)[0] if fn.endswith((".py", ".sh")) else line.split("//", 1)[0]
                    if not code.strip():
                        continue
                    for rule, pats in RULES.items():
                        if rule == "sleep" and not fn.endswith((".py", ".sh")):
                            continue
                        if any(p.search(code) for p in pats):
                            hits.append((rel, i, rule, line.strip()))
                            break
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", nargs="*", default=list(DEFAULT_PATHS))
    ap.add_argument("--all", action="store_true", help="also print allowed hits")
    ns = ap.parse_args()
    hits = scan(ns.paths)
    bad, allowed, used = [], [], set()
    for rel, i, rule, text in hits:
        key = (rel, rule, text)
        if key in ALLOW:
            allowed.append((rel, i, rule, text, ALLOW[key])); used.add(key)
        else:
            bad.append((rel, i, rule, text))
    for rel, i, rule, text in bad:
        print(f"{rel}:{i}: [{rule}] {text}")
    if ns.all:
        for rel, i, rule, text, why in allowed:
            print(f"{rel}:{i}: [{rule}] ALLOWED ({why}) {text}")
    stale = [k for k in ALLOW if k not in used and any(k[0].startswith(p.rstrip('/') + '/') for p in ns.paths)]
    for k in stale:
        print(f"note: allowlist entry no longer matches (remove it): {k[0]} [{k[1]}] {k[2]}")
    by = {}
    for _, _, rule, _ in bad:
        by[rule] = by.get(rule, 0) + 1
    print(f"lint: {len(bad)} hits {by} ({len(allowed)} allowed) in {', '.join(ns.paths)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
