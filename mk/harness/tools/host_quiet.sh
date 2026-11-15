#!/usr/bin/env bash
# Quiet-host check for H2D-measuring runs (DESIGN 7.7, F15, T040; h01). The host is QUIET when
#   (a) no cpu_run.sh job runs: harness/host.lock is free (cpu_run.sh holds it SHARED), or the caller holds it EXCLUSIVE
#       (--held; tools/tt_run.sh --host-excl does), and
#   (b) no CPU-reference job runs (an oracle-venv python process, or mk/fixtures/.ref.lock held while no store holder is up),
#       and
#   (c) a 2 s 8-thread NT-memcpy probe (tools/ntcopy.c = tt-metal memcpy_to_device's loop, the CQ H2D staging copy)
#       reads >= 55 GB/s (quiet window measured 61.4, T040; it fell to 23.5 under 6 agent jobs).
#   tools/host_quiet.sh [--held] [--json] [--seconds S] [--threads N] [--min-gbps G]
# Prints ONE JSON line {host_quiet_ok, host_bw_gbps, host_lock_free, ref_job, reasons, ...}; exit 0 quiet, 1 not quiet,
# 2 probe error. H2D runners: tt_run.sh --host-excl calls this at start and end and merges host_quiet_ok into metrics.
set -uo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$H/env.sh"
held=0; secs="${MK_HOST_PROBE_S:-2}"; thr="${MK_HOST_PROBE_THREADS:-8}"; min="${MK_HOST_MIN_GBPS:-55}"
while [ $# -gt 0 ]; do
  case "$1" in
    --held) held=1 ;; --json) ;; --seconds) secs="$2"; shift ;; --threads) thr="$2"; shift ;; --min-gbps) min="$2"; shift ;;
    *) echo "usage: host_quiet.sh [--held] [--json] [--seconds S] [--threads N] [--min-gbps G]" >&2; exit 2 ;;
  esac
  shift
done
# (a) cpu_run.sh jobs
if [ "$held" = 1 ]; then lock_free=1
elif flock -n -x "$MK_HARNESS/host.lock" true 2>/dev/null; then lock_free=1
else lock_free=0; fi
# (b) CPU-reference jobs
ref_pat="${MK_REF_PATTERN:-[o]racle-venv/bin/python}"
ref_procs="$(pgrep -f "$ref_pat" 2>/dev/null | tr '\n' ' ')"
ref_lock=0
rl="$MK_HARNESS/../fixtures/.ref.lock"
if [ -f "$rl" ] && ! mk_holder_up && ! flock -n -s "$rl" true 2>/dev/null; then ref_lock=1; fi
ref_job=0; { [ -n "$ref_procs" ] || [ "$ref_lock" = 1 ]; } && ref_job=1
# (c) the bandwidth probe (built on first use from tools/ntcopy.c; the binary is untracked, tools/.bin/)
bin="$H/.bin/ntcopy"
if [ ! -x "$bin" ] || [ "$H/ntcopy.c" -nt "$bin" ]; then
  mkdir -p "$H/.bin"; tmp="$H/.bin/ntcopy.$$"
  if gcc -O2 -pthread -o "$tmp" "$H/ntcopy.c" 2>/dev/null; then mv -f "$tmp" "$bin"; else rm -f "$tmp"; fi
fi
probe=""; [ -x "$bin" ] && probe="$("$bin" "$thr" "$secs" 64 2>/dev/null)"
python3 - "$lock_free" "$held" "$ref_job" "$ref_procs" "$ref_lock" "$min" "$probe" <<'PY'
import json, sys
lock_free, held, ref_job, ref_procs, ref_lock, mn, probe = sys.argv[1:8]
try:
    p = json.loads(probe)
except Exception:
    p = {}
gbps = p.get("gbps")
reasons = []
if lock_free != "1":
    reasons.append("cpu_run.sh job running (harness/host.lock held)")
if ref_job == "1":
    reasons.append("CPU-reference job running (%s)" % ("pids " + ref_procs.strip() if ref_procs.strip() else ".ref.lock held"))
if gbps is None:
    reasons.append("bandwidth probe failed (tools/ntcopy.c needs gcc on the host)")
elif gbps < float(mn):
    reasons.append("host DRAM busy: NT-memcpy %.1f GB/s < %s" % (gbps, mn))
out = {"host_quiet_ok": int(not reasons), "host_bw_gbps": gbps, "host_bw_min_gbps": float(mn),
       "host_lock_free": int(lock_free == "1"), "host_lock_held_by_caller": int(held == "1"), "ref_job": int(ref_job == "1"),
       "probe": p, "reasons": reasons}
print(json.dumps(out))
sys.exit(2 if gbps is None else (0 if not reasons else 1))
PY
