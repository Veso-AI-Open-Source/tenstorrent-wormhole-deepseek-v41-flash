# Shared configuration for every mk41 container launcher. Source it; do not execute it.
# One place to change the image / tree when the toolchain moves.
MK_IMG="${MK_IMG:-mk41-dev:v081}"                        # basic-dev + install_dependencies.sh --docker + git (~/tt-stack/mk41-image)
MK_TREE="${MK_TREE:-$HOME/tt-stack/tt-metal-up}"         # upstream tt-metal v0.81 source+build tree
MK_TREE_IN=/tt-metal                                     # where the tree is mounted inside the container
# ttsim layout (as upstream CI, .github/actions/setup-ttsim): <dir>/libttsim.so + <dir>/soc_descriptor.yaml
# (copy of tt_metal/soc_descriptors/wormhole_b0_80_arch.yaml); slow dispatch only. wh8 = 8 chips, wh1 = 1.
MK_SIM_DIR="${MK_SIM_DIR:-/host_home/tt-stack/ttsim/wh1}"   # 1 chip by default (wh8 open = 395 s, T006); set .../wh8 for fabric/multi-chip
# h01: the harness dir is the parent of this tools dir (a test sandbox copy of the tools uses its own harness dir).
MK_HARNESS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MK_REPO_ROOT="$(cd "$MK_HARNESS/../.." && pwd)"
case "$MK_REPO_ROOT" in
  "$HOME"/*)
    MK_REPO_IN="/host_home/${MK_REPO_ROOT#"$HOME/"}"
    MK_EXTRA_VOL_ARGS=()
    ;;
  "$HOME")
    MK_REPO_IN="/host_home"
    MK_EXTRA_VOL_ARGS=()
    ;;
  *)
    MK_REPO_IN="/workspace"
    MK_EXTRA_VOL_ARGS=(--volume="$MK_REPO_ROOT":/workspace)
    ;;
esac
MK_RUN="$MK_HARNESS/run"                                 # per-stage run records the reaper reads (orchestrate.py reap)

# ---- h01 memory policy (DESIGN 3.2, F20). Sim/cpu containers are capped (memory == memory-swap: a runaway job is
# OOM-killed inside its own cgroup, never by the host OOM killer) and are the preferred host-OOM victims; cards
# containers and the store holder are never capped and carry oom-score-adj -1000 (an OOM kill of the mesh holder wedges
# the board, WT G03). Caps sized from measured ttsim cgroup peaks (mk/LEDGER.md 2026-10-21 h01; override per call).
MK_SIM_MEM_WH1="${MK_SIM_MEM_WH1:-8g}"                   # CONSTANTS ttsim_wh1_peak_gib 0.86 (24 wh1 jobs) -> ~9x headroom
MK_SIM_MEM_WH8="${MK_SIM_MEM_WH8:-16g}"                  # CONSTANTS ttsim_wh8_peak_gib 3.73 (1x8 open + fabric) -> ~4x
MK_CPU_MEM="${MK_CPU_MEM:-96g}"                          # cpu_run.sh: sized for the tt-metal build (ninja -j32), not ttsim
MK_SIMCPU_OOM_ADJ="${MK_SIMCPU_OOM_ADJ:-500}"            # sim/cpu containers die first in a host-wide OOM
MK_HOLDER_NAME="${MK_HOLDER_NAME:-mk41-store}"           # c06 store holder; outside ^(mk41|dsv41)-[0-9] (T022/T028)
MK_MEMAVAIL_MIN_GIB="${MK_MEMAVAIL_MIN_GIB:-8}"          # a store user does not start below this MemAvailable (F20)
MK_KILL_GRACE_S="${MK_KILL_GRACE_S:-60}"                 # INT -> docker stop grace for a timed-out container
MK_INFRA_RC=75                                           # launcher refused for an environment reason (EX_TEMPFAIL): runs gate _infra

# Env every container gets (written to an --env-file: values with spaces/JSON are safe — the dsv41
# harness lost a stage to unquoted -e expansion, T-old "invalid reference format").
mk_envfile() {
  # q04s retro: only $HOME is mounted (/host_home): a metrics path elsewhere silently vanishes inside the container.
  if [ -n "${MK_METRICS:-}" ] && [[ "$MK_METRICS" != "$HOME"/* ]]; then
    echo "env.sh: WARNING MK_METRICS=$MK_METRICS is outside \$HOME: a real container does not mount it (metrics would be lost); use a path under $HOME" >&2
  fi
  local f; f="$(mktemp "${TMPDIR:-/tmp}/mk41env.XXXXXX")"
  {
    echo "TT_METAL_HOME=$MK_TREE_IN"
    echo "TT_METAL_RUNTIME_ROOT=$MK_TREE_IN"
    echo "ARCH_NAME=wormhole_b0"
    echo "TT_METAL_CACHE=/host_home/.cache/tt-metal-cache-v081"
    echo "PYTHONPATH=$MK_TREE_IN:$MK_TREE_IN/ttnn:$MK_REPO_IN/mk:$MK_REPO_IN/mk/engine"
    echo "PYTHONUNBUFFERED=1"
    # T107: watcher/dprint/inspector/fabric logs defaulted to <repo>/generated (root-owned, undeletable by the host
    # user); every container run gets a private, host-cleanable log dir instead.
    echo "TT_METAL_LOGS_PATH=/host_home/.cache/mk41-home/tt-logs/${MK_STAGE:-adhoc}-$$"
    # TRAP T005: uv puts interpreters in the container's ephemeral /root/.local; keep them in the mounted tree
    echo "UV_PYTHON_INSTALL_DIR=$MK_TREE_IN/.uv-python"
    echo "UV_CACHE_DIR=/host_home/.cache/uv-mk41"
    # ttnn.CONFIG cache_path and the JIT kernel cache default to $HOME/.cache: keep HOME persistent
    echo "HOME=/host_home/.cache/mk41-home"
    echo "MK_ROOT=$MK_REPO_IN/mk"
    echo "DSV41_SNAP=$(ls -d "$HOME"/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/* 2>/dev/null | tail -n 1 | sed "s#^$HOME#/host_home#")"
    echo "DSV41_ROOT=$MK_REPO_IN/dsv41"
    [ -n "${MK_METRICS:-}" ] && echo "MK_METRICS=${MK_METRICS/#$HOME//host_home}"
    [ -n "${MK_STAGE:-}" ] && echo "MK_STAGE=$MK_STAGE"
    [ -n "${MK_RUN_ID:-}" ] && echo "MK_RUN_ID=$MK_RUN_ID"
    [ "${MK_DEV:-0}" = 1 ] && echo "MK_DEV=1"
    # extra KEY=VALUE lines from the caller (one per line)
    [ -n "${MK_EXTRA_ENV:-}" ] && printf '%s\n' "$MK_EXTRA_ENV"
  } > "$f"
  echo "$f"
}

# ---- h01: the in-container command. PID 1 of our containers is bash, and PID 1 never receives a signal it has no
# handler for: `docker kill -s INT` on the old 'python3 x; chown' command did NOTHING and `docker stop` SIGKILLed the
# runner after its grace (measured 2026-10-21, h01). So start the payload as a job (set -m: its own process group,
# SIGINT not ignored), forward the FIRST INT/TERM to that group as SIGINT (Python: KeyboardInterrupt -> the runner's
# finally closes the mesh), ignore repeats (a second KeyboardInterrupt would abort the cleanup), then chown and exit
# with the payload's status.  mk_container_cmd CHOWN_PATHS PAYLOAD_SHELL_TEXT
mk_container_cmd() {
  local chown_paths="$1" payload="$2"
  cat <<EOF
source $MK_TREE_IN/python_env/bin/activate 2>/dev/null
set -m; { $payload
} & pid=\$!; set +m
sent=; trap 'if [ -z "\$sent" ]; then sent=1; kill -INT -- -\$pid 2>/dev/null || kill -INT \$pid 2>/dev/null; fi' INT TERM
wait \$pid; rc=\$?
while [ -n "\$sent" ] && [ \$rc -gt 128 ]; do wait \$pid 2>/dev/null; r=\$?; [ \$r -eq 127 ] && break; rc=\$r; done
chown -R $(id -u):$(id -g) $chown_paths 2>/dev/null
exit \$rc
EOF
}
mk_py_payload() {  # SCRIPT [ARGS...] -> "python3 SCRIPT ARGS" with bash-safe quoting (args may hold quotes/spaces).
  # (The pre-h01 printf "'%s' " passed a spurious '' argument to every script called without arguments.)
  local out="python3" a
  for a in "$@"; do out+=" $(printf '%q' "$a")"; done
  printf '%s' "$out"
}

# ---- h01: container labels, so the reaper finds exactly THIS run's containers (docker ps --filter label=mk41.run=...)
# and never another builder's (T022/T028). Dev and ad-hoc runs get run ids no stage run ever has.
mk_run_label() {
  if [ "${MK_DEV:-0}" = 1 ]; then echo "${MK_DEV_TOKEN:-dev-$$}"; elif [ -n "${MK_RUN_ID:-}" ]; then echo "$MK_RUN_ID"; else echo "adhoc-$$"; fi
}
mk_set_labels() {  # KIND -> global array MK_LABELS
  MK_LABELS=(--label "mk41.kind=$1" --label "mk41.stage=${MK_STAGE:-adhoc}" --label "mk41.run=$(mk_run_label)"
             --label "mk41.launcher_pid=$$")
}

# ---- h01: lock waits the reaper can see. While a stage run waits on a lock it has run/<stage>.wait.<pid>
# ('LOCK T0 PID RUN_ID'); the reaper never counts that time against timeout_min (it uses queue_timeout_min and gates a
# wait timeout _infra). On acquisition the waited seconds are appended to run/<stage>.waited BEFORE the wait record goes
# (the reaper may briefly subtract a wait twice, never zero times). Only gated stage runs write records.
mk_records_on() { [ -n "${MK_STAGE:-}" ] && [ -n "${MK_RUN_ID:-}" ] && [ "${MK_DEV:-0}" != 1 ]; }
# the board record is also written for a stage run of the pre-h01 orchestrator (no MK_RUN_ID: run id 'legacy')
mk_cards_record_on() { [ -n "${MK_STAGE:-}" ] && [ "${MK_DEV:-0}" != 1 ]; }
mk_wait_begin() {  # LABEL
  MK_WAIT_T0="$(date +%s.%N)"
  if mk_records_on; then
    mkdir -p "$MK_RUN"; echo "$1 $MK_WAIT_T0 $$ $MK_RUN_ID" > "$MK_RUN/$MK_STAGE.wait.$$"
  fi
}
mk_wait_end() {  # LABEL OK(1|0)
  local t1; t1="$(date +%s.%N)"
  MK_WAITED_S="$(awk -v a="$MK_WAIT_T0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}')"
  if mk_records_on; then
    [ "$2" = 1 ] && echo "$MK_WAITED_S $1 $MK_RUN_ID" >> "$MK_RUN/$MK_STAGE.waited"
    rm -f "$MK_RUN/$MK_STAGE.wait.$$"
  fi
}
mk_lock() {  # FD LOCKFILE MODE(-s|-x) LABEL [WAIT_S]  -> 0 acquired, 1 timed out (bounded wait only)
  local fd="$1" file="$2" mode="$3" label="$4" wait_s="${5:-}" ok=1
  eval "exec $fd>>\"\$file\""
  mk_wait_begin "$label"
  if ! flock -n "$mode" "$fd"; then
    echo "[$(basename "$0")] $(date '+%F %T') waiting for $label${wait_s:+ (at most ${wait_s}s)}" >&2
    if [ -n "$wait_s" ]; then flock -w "$wait_s" "$mode" "$fd" || ok=0; else flock "$mode" "$fd" || ok=0; fi
  fi
  mk_wait_end "$label" "$ok"
  [ "$ok" = 1 ]
}

# ---- h01: an environment refusal (lock-wait timeout, low MemAvailable, no holder) is merged into MK_METRICS as _infra
# so the gate does not count it as an attempt (META 2), then the launcher exits MK_INFRA_RC.
mk_metrics_merge() {  # JSON-OBJECT  (merged into $MK_METRICS; numeric host_quiet_ok keeps the minimum)
  [ -n "${MK_METRICS:-}" ] || return 0
  python3 - "$MK_METRICS" "$1" <<'PY'
import json, os, sys
path, new = sys.argv[1], json.loads(sys.argv[2])
try:
    m = json.load(open(path))
except Exception:
    m = {}
for k, v in new.items():
    if k == "host_quiet_ok" and isinstance(m.get(k), (int, float)):
        m[k] = min(m[k], v)
    else:
        m[k] = v
tmp = path + ".tmp%d" % os.getpid()
json.dump(m, open(tmp, "w"))
os.replace(tmp, path)
PY
}
mk_infra_exit() {  # REASON
  echo "[$(basename "$0")] INFRA: $1" >&2
  mk_metrics_merge "$(python3 -c 'import json,sys; print(json.dumps({"_infra": 1, "_infra_reason": sys.argv[1]}))' "$1")"
  exit "$MK_INFRA_RC"
}

mk_oom_hint() {  # RC CAP: a capped container that exits 137 was most likely OOM-killed at its --memory cap
  [ "$1" = 137 ] && echo "[$(basename "$0")] container exit 137: probably OOM-killed at its --memory cap $2 (raise MK_SIM_MEM / MK_CPU_MEM)" >&2
  return 0
}

# ---- h01: helpers shared by the launchers
mk_memavail_gib() { awk '/^MemAvailable:/{printf "%.1f", $2/1048576}' "${MK_MEMINFO:-/proc/meminfo}"; }
mk_holder_up() { docker ps --format '{{.Names}}' 2>/dev/null | grep -x "$MK_HOLDER_NAME" >/dev/null; }   # no grep -q under pipefail (SIGPIPE)
mk_journal() {  # TEXT -> journal/<MK_STAGE>.md (same line format as orchestrate.py journal())
  [ -n "${MK_STAGE:-}" ] || return 0
  mkdir -p "$MK_HARNESS/journal"; echo "- $(date '+%F %T') — $1" >> "$MK_HARNESS/journal/$MK_STAGE.md"
}
mk_stage_field() {  # STAGE FIELD DEFAULT -> stages.json value (timeout_min, priority, ...)
  python3 - "$MK_HARNESS/stages.json" "$1" "$2" "$3" <<'PY' 2>/dev/null || echo "$3"
import json, sys
p, sid, field, dflt = sys.argv[1:5]
for s in json.load(open(p))["stages"]:
    if s["id"] == sid:
        print(s.get(field, dflt)); break
else:
    print(dflt)
PY
}
# Watchdog for runs the reaper does not own (dev and ad-hoc cards runs): after LIMIT_S stop CONTAINER (INT, grace, stop).
# The subshell closes the lock fds (or it would keep cards.lock held after the launcher exits) and writes to LOG, never
# to the launcher's stdout (an inherited pipe would block whoever reads it until the sleep ends, cf. T029/T036).
mk_watchdog() {  # CONTAINER LIMIT_S WHAT [LOG] [MARKFILE]
  local c="$1" lim="$2" what="$3" log="${4:-/dev/null}" mark="${5:-}"
  ( exec 9>&- 8>&- 7>&- 6>&- </dev/null >>"$log" 2>&1; trap - EXIT INT TERM
    sleep "$lim" || exit 0
    echo "[watchdog] $(date '+%F %T') $what: timeout after ${lim}s: stopping $c"
    [ -n "$mark" ] && echo "timeout $(date +%s) $lim" > "$mark"
    docker kill -s INT "$c" >/dev/null 2>&1
    i=0; while [ "$i" -lt "$MK_KILL_GRACE_S" ]; do docker ps --format '{{.Names}}' | grep -x "$c" >/dev/null || exit 0; sleep 1; i=$((i+1)); done
    docker stop -t 10 "$c" >/dev/null 2>&1
    docker rm -f "$c" >/dev/null 2>&1 || true ) &
  MK_WATCHDOG_PID=$!
}
mk_watchdog_cancel() {
  [ -n "${MK_WATCHDOG_PID:-}" ] || return 0
  pkill -TERM -P "$MK_WATCHDOG_PID" 2>/dev/null; kill "$MK_WATCHDOG_PID" 2>/dev/null; MK_WATCHDOG_PID=""
  return 0
}
