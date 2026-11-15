#!/usr/bin/env bash
# Run one Python script on the REAL Wormhole cards inside the upstream v0.81 container.
# SYNCHRONOUS BY CONSTRUCTION: flock on cards.lock => exactly one card job at a time, whoever starts it.
#   tools/tt_run.sh [--dev] [--store] [--host-excl] path/under/repo/script.py [args...]
# Exit code = the script's; 75 = refused for an environment reason (recorded as _infra in $MK_METRICS: not an attempt).
#   --dev        (or MK_DEV=1) UNGATED debug run (h01): same queue and lock, same timeout (the stage's timeout_min when
#                MK_STAGE is set, else MK_TIMEOUT_MIN, default 90; counted from lock acquisition; this script's watchdog
#                stops the container), output tee'd to harness/logs/dev/<stage>-<ts>-<pid>.log, metrics to the .json
#                beside it, one journal line; never gated, never an attempt, STATE.json untouched.
#   --store      (or MK_STORE_USER=1) store user (DESIGN 3.2): store.lock SHARED for the whole run, holder ensured
#                (tools/store_holder.sh ensure, serialized), refused below MemAvailable 8 GiB, --ipc=container:<holder>.
#   --host-excl  (or MK_HOST_EXCL=1; orchestrate.py sets it for every stage that gates host_quiet_ok) H2D-measuring run:
#                host.lock EXCLUSIVE (cpu_run.sh holds it SHARED) with flock -w MK_HOST_WAIT_S (default 1200; a timeout is
#                _infra), tools/host_quiet.sh before and after: host_quiet_ok + host_bw_gbps_{start,end} merged into metrics
#                after the runner exits (a host that was not quiet also sets _infra: the run is evidence, not an attempt).
# From orchestrate.py run: MK_STAGE + MK_RUN_ID attribute the run (run/<stage>.wait.<pid> while queued, run/<stage>.cards
#   = 'container t_acquired pid run_id' on the board, container labels mk41.stage/mk41.run): the reaper times out from
#   lock acquisition, gates a queue timeout _infra, and stops only this run's container (T022). An engine launcher started
#   by a stage runner (v01) must pass MK_STAGE and MK_RUN_ID through to this script.
#   MK_PRIO orders the board queue (lower first, FIFO within a priority; stage runs 50 unless stages.json sets
#   'priority', dev runs 60, ad hoc 70). MK_LOCK_WAIT_S bounds the queue wait (a timeout is _infra).
# The container is named mk41-<pid>. Board wedge -> tools/board_reset.sh.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
DEV="${MK_DEV:-0}"; STORE="${MK_STORE_USER:-0}"; HOSTX="${MK_HOST_EXCL:-0}"
while [ $# -gt 0 ]; do
  case "$1" in
    --dev) DEV=1; shift ;;
    --store) STORE=1; shift ;;
    --host-excl) HOSTX=1; shift ;;
    *) break ;;
  esac
done
[ $# -ge 1 ] || { echo "usage: tt_run.sh [--dev] [--store] [--host-excl] SCRIPT [ARGS...]" >&2; exit 2; }
script="$1"; shift
export MK_DEV="$DEV"
name="mk41-$$"
ef=""; ticket=""; MK_WATCHDOG_PID=""; docker_pid=""
cleanup() {
  [ -n "$ef" ] && rm -f "$ef"
  [ -n "$ticket" ] && rm -f "$ticket"
  mk_watchdog_cancel
  docker rm -f "mk41-$$" >/dev/null 2>&1 || true
  mk_records_on && rm -f "$MK_RUN/$MK_STAGE.wait.$$"
  # remove the board record only if it is still ours (a later run of the same stage may own the name by now)
  if mk_cards_record_on && [ -f "$MK_RUN/$MK_STAGE.cards" ] && grep -q " $$ ${MK_RUN_ID:-legacy}\$" "$MK_RUN/$MK_STAGE.cards" 2>/dev/null; then
    rm -f "$MK_RUN/$MK_STAGE.cards"
  fi
  return 0
}
on_sig() {
  local code="$1"
  trap '' INT TERM HUP
  if [ -n "$docker_pid" ]; then
    docker kill -s INT "$name" >/dev/null 2>&1 || true
    for _i in 1 2 3; do
      docker ps --format '{{.Names}}' 2>/dev/null | grep -x "$name" >/dev/null || break
      sleep 1
    done
    docker rm -f "$name" >/dev/null 2>&1 || true
    kill -TERM "$docker_pid" 2>/dev/null || true
    wait "$docker_pid" 2>/dev/null || true
  fi
  exit "$code"
}
trap cleanup EXIT
trap 'on_sig 130' INT
trap 'on_sig 143' TERM HUP

if [ "$DEV" = 1 ]; then
  unset MK_RUN_ID                                   # a dev run is never attributed to a gated run
  devdir="$MK_HARNESS/logs/dev"; mkdir -p "$devdir"
  base="$devdir/${MK_STAGE:-adhoc}-$(date +%Y%m%d-%H%M%S)-$$"
  DEVLOG="$base.log"
  export MK_METRICS="${MK_DEV_METRICS:-$base.json}"
  # tee ignores INT/TERM so a Ctrl-C / reaper INT cannot SIGPIPE the docker client off its container
  exec > >(trap '' INT TERM; exec tee -a "$DEVLOG") 2>&1
  echo "[tt_run] dev run (ungated): stage ${MK_STAGE:-adhoc} script $script $* log $DEVLOG metrics $MK_METRICS"
  mk_journal "dev run (ungated, not an attempt): $script $* -> log $DEVLOG"
fi
case "${MK_PRIO:-}" in
  ''|*[!0-9]*) if [ "$DEV" = 1 ]; then MK_PRIO=60; elif [ -n "${MK_RUN_ID:-}" ]; then MK_PRIO=50; else MK_PRIO=70; fi ;;
esac

# ---- store user: store.lock SHARED for the whole run, holder up (DESIGN 3.2)
IPC_ARGS=()
if [ "$STORE" = 1 ]; then
  mk_lock 7 "$MK_HARNESS/store.lock" -s store.lock || mk_infra_exit "store.lock wait failed"
  "$MK_HARNESS/tools/store_holder.sh" ensure >&2 || mk_infra_exit "store holder $MK_HOLDER_NAME is not running and could not be started (tools/store_holder.sh ensure)"
  IPC_ARGS=(--ipc="container:$MK_HOLDER_NAME")
  avail="$(mk_memavail_gib)"      # fail fast before queueing; checked again with the board in hand
  if awk -v a="$avail" -v m="$MK_MEMAVAIL_MIN_GIB" 'BEGIN{exit !(a < m)}'; then
    mk_infra_exit "store user refused: MemAvailable ${avail} GiB < ${MK_MEMAVAIL_MIN_GIB} GiB (F20)"
  fi
fi

# ---- the board queue: a priority turnstile in front of cards.lock (target cards_queue_priority_ok). Every waiter holds a
# ticket run/cards.queue/<prio>.<t_ns>.<pid>; only the best live ticket tries the lock. Holders that bypass the queue
# (board_reset.sh, pre-h01 tt_run.sh) still exclude through the flock itself.
exec 9>>"$MK_HARNESS/cards.lock"
mk_wait_begin cards.lock
qdir="$MK_RUN/cards.queue"; mkdir -p "$qdir"
ticket="$qdir/$(printf '%03d' "$MK_PRIO").$(date +%s%N).$$"; : > "$ticket"
t_q0=$(date +%s); said=0
while :; do
  best=""
  for t in $(ls "$qdir" 2>/dev/null | sort); do
    if kill -0 "${t##*.}" 2>/dev/null; then best="$t"; break; else rm -f "$qdir/$t"; fi
  done
  if [ "$best" = "$(basename "$ticket")" ] && flock -n 9; then break; fi
  if [ "$said" = 0 ]; then echo "[tt_run] $(date '+%F %T') waiting for the board (cards.lock; holder: $(cat "$MK_HARNESS/cards.holder" 2>/dev/null || echo '?'))" >&2; said=1; fi
  if [ -n "${MK_LOCK_WAIT_S:-}" ] && [ $(( $(date +%s) - t_q0 )) -ge "$MK_LOCK_WAIT_S" ]; then
    mk_wait_end cards.lock 0; mk_infra_exit "cards.lock not acquired within MK_LOCK_WAIT_S=${MK_LOCK_WAIT_S}s"
  fi
  sleep 1
done
rm -f "$ticket"; ticket=""
# TRAP (dsv41): the flock dies with its holder; a killed docker CLIENT leaves the container on the cards.
# So also wait for any surviving mk41-*/dsv41-* card container before touching the board (still 'waiting').
# (grep without -q: under pipefail an early-exiting grep -q can SIGPIPE docker ps and end the loop too soon)
while docker ps --format '{{.Names}}' | grep -E '^(mk41|dsv41)-[0-9]' >/dev/null; do sleep 3; done
mk_wait_end cards.lock 1
t_acq="$(date +%s.%N)"
# T022: WHICH container this run owns and WHEN it got the board; the reaper times out from here.
if mk_cards_record_on; then mkdir -p "$MK_RUN"; echo "$name $t_acq $$ ${MK_RUN_ID:-legacy}" > "$MK_RUN/$MK_STAGE.cards"; fi
echo "$(date '+%F %T') pid $$ stage ${MK_STAGE:-adhoc} run $(mk_run_label) acquired $t_acq waited ${MK_WAITED_S}s container $name$([ "$DEV" = 1 ] && echo ' DEV') $script $*" > "$MK_HARNESS/cards.holder"

# ---- store user: memory precondition, checked with the board in hand, right before the container starts
if [ "$STORE" = 1 ]; then
  avail="$(mk_memavail_gib)"
  if awk -v a="$avail" -v m="$MK_MEMAVAIL_MIN_GIB" 'BEGIN{exit !(a < m)}'; then
    mk_infra_exit "store user refused: MemAvailable ${avail} GiB < ${MK_MEMAVAIL_MIN_GIB} GiB (F20)"
  fi
elif mk_holder_up; then
  # Share mk41-store's /dev/shm/mk41 even when --store was omitted so /dev/shm/mk41 is always visible.
  IPC_ARGS=(--ipc="container:$MK_HOLDER_NAME")
fi

# ---- H2D-measuring run: host.lock EXCLUSIVE (no cpu_run.sh job may run), quiet-host probe at start (and end)
if [ "$HOSTX" = 1 ]; then
  mk_lock 8 "$MK_HARNESS/host.lock" -x host.lock "${MK_HOST_WAIT_S:-1200}" \
    || mk_infra_exit "host.lock not acquired EXCLUSIVE within ${MK_HOST_WAIT_S:-1200}s (cpu_run.sh jobs hold it shared)"
  echo "$(date '+%F %T') pid $$ stage ${MK_STAGE:-adhoc} EXCLUSIVE (H2D measurement)" > "$MK_HARNESS/host.holder"
  q0="$("$MK_HARNESS/tools/host_quiet.sh" --held --json 2>/dev/null || true)"
  echo "[tt_run] quiet-host probe at start: $q0" >&2
fi

# ---- dev and ad-hoc runs: nobody reaps them, so this script enforces the timeout (from lock acquisition)
if [ "$DEV" = 1 ] || [ -z "${MK_RUN_ID:-}" ]; then
  lim_min="${MK_TIMEOUT_MIN:-}"
  [ -z "$lim_min" ] && [ -n "${MK_STAGE:-}" ] && lim_min="$(mk_stage_field "$MK_STAGE" timeout_min 90)"
  lim_s="$(awk -v m="${lim_min:-90}" 'BEGIN{printf "%d", m*60 + 0.5}')"
  if [ "$DEV" = 1 ]; then mk_watchdog "$name" "$lim_s" "${MK_STAGE:-adhoc} dev run" "$DEVLOG" "$base.timeout"
  else mk_watchdog "$name" "$lim_s" "${MK_STAGE:-adhoc} ad-hoc run"; fi
fi

ef="$(mk_envfile)" || exit 2
mk_set_labels cards
set +e
docker run --rm -i --privileged --name "$name" --oom-score-adj=-1000 "${MK_LABELS[@]}" "${IPC_ARGS[@]}" \
  --volume=/dev/hugepages-1G:/dev/hugepages-1G --volume="$HOME":/host_home "${MK_EXTRA_VOL_ARGS[@]}" --volume="$MK_TREE":$MK_TREE_IN \
  --device=/dev/tenstorrent:/dev/tenstorrent --network=host --security-opt label=disable \
  --env-file "$ef" --workdir "$MK_REPO_IN" --entrypoint /bin/bash "$MK_IMG" -c \
  "$(mk_container_cmd "$MK_REPO_IN/mk /host_home/.cache/tt-metal-cache-v081" "$(mk_py_payload "$script" "$@")")" <&0 &
docker_pid=$!
wait "$docker_pid"
rc=$?
docker_pid=""
set -e
mk_watchdog_cancel
# META 3: board-utilization accounting (orchestrate.py board): t_board t_end stage rc script [dev]
echo "${t_acq%.*} $(date +%s) ${MK_STAGE:-adhoc} $rc $script$([ "$DEV" = 1 ] && echo ' dev')" >> "$MK_RUN/cards_usage.log"
if [ "$HOSTX" = 1 ]; then
  # merged AFTER the runner wrote its metrics (runners overwrite MK_METRICS): quiet = quiet at start AND at end
  q1="$("$MK_HARNESS/tools/host_quiet.sh" --held --json 2>/dev/null || true)"
  echo "[tt_run] quiet-host probe at end: $q1" >&2
  mk_metrics_merge "$(python3 -c 'import json,sys
def j(x):
    try:
        return json.loads(x)
    except Exception:
        return {}
q0, q1 = j(sys.argv[1]), j(sys.argv[2])
ok = int(bool(q0.get("host_quiet_ok")) and bool(q1.get("host_quiet_ok")))
out = {"host_quiet_ok": ok, "host_bw_gbps_start": q0.get("host_bw_gbps"), "host_bw_gbps_end": q1.get("host_bw_gbps"),
       "host_quiet_start": q0, "host_quiet_end": q1}
if not ok:    # a busy host is the environment, not the stage: the run is evidence, not an attempt (META 2)
    out.update(_infra=1, _infra_reason="host not quiet: start %s / end %s" % (q0.get("reasons"), q1.get("reasons")))
print(json.dumps(out))' "$q0" "$q1")"
fi
if [ "$DEV" = 1 ]; then
  to=""; [ -f "$base.timeout" ] && to=" TIMEOUT (limit ${lim_min:-90} min)"
  echo "[tt_run] dev run finished rc=$rc$to"
  mk_journal "dev run finished rc=$rc$to ($script $*) log $DEVLOG"
fi
exit $rc
