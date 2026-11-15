#!/usr/bin/env bash
# Recover a wedged board ("ARC core (0, 10) failed to start", "Read unexpected run_mailbox value",
# hung START/fabric init). No sudo needed.
#   tools/board_reset.sh            health check first; reset ONLY if the check fails; then re-check
#   tools/board_reset.sh --force    reset without the first health check
# T028 (2026-10-21): the old version INT-killed every mk41-*/dsv41-* container without the lock and killed
# another agent's live job. Now everything happens UNDER cards.lock: while we hold it no tt_run.sh job can be
# running, so any card container still alive is an orphan (its docker client died) and is safe to stop.
# h01: the health check is an ad-hoc tt_run.sh run (never attributed to a stage run; its watchdog stops it after
# MK_TIMEOUT_MIN=10), and orphans get INT (forwarded to the script by containers started since h01; ignored by
# older ones), up to 20 s, then docker stop.
# Host tt-smi runs on a uv CPython 3.12 (T001); if it breaks: `uv python install 3.12` and re-point the venv.
set -uo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$H/env.sh"
unset MK_RUN_ID MK_STAGE MK_DEV MK_STORE_USER MK_HOST_EXCL
# priority 0: a health check jumps the board queue (queued stage runs would only fail on a wedged board)
alive() { [ -f "$H/../../probes/mesh_alive.py" ] && MK_PRIO=0 MK_TIMEOUT_MIN="${MK_TIMEOUT_MIN:-10}" "$H/tt_run.sh" mk/probes/mesh_alive.py 2>&1 | grep '"mesh_ok": 1' >/dev/null; }
if [ "${1:-}" != "--force" ]; then
  echo "health check (through cards.lock)..."
  if alive; then echo "board healthy: no reset"; exit 0; fi
  echo "health check FAILED: resetting"
fi
exec 9>>"$MK_HARNESS/cards.lock"
echo "waiting for cards.lock (no other job may be on the cards during a reset)..."
flock -w 1800 9 || { echo "could not get cards.lock in 30 min: someone holds the board; NOT resetting"; exit 2; }
for c in $(docker ps --format '{{.Names}}' | grep -E '^(mk41|dsv41)-[0-9]' || true); do
  echo "stopping ORPHAN card container $c (we hold the lock, so its client is gone)"
  docker kill -s INT "$c" >/dev/null 2>&1
  for i in $(seq 1 20); do docker ps --format '{{.Names}}' | grep -x "$c" >/dev/null || break; sleep 1; done
  docker stop "$c" >/dev/null 2>&1
done
echo "$(date '+%F %T') pid $$ stage board_reset acquired $(date +%s.%N)" > "$MK_HARNESS/cards.holder"
timeout 300 ~/.tenstorrent-venv/bin/tt-smi -r 2>&1 | tail -3
sleep 5
flock -u 9; exec 9>&-
if alive; then echo "board healthy after reset"; else echo "board STILL unhealthy after reset (see T-traps: may need a host reboot)"; exit 1; fi
