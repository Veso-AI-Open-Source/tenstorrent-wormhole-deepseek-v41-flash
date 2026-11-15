#!/usr/bin/env bash
# Daemon & OpenAI-server launcher for DeepSeek-V4.1-Flash MK41 pure-TT engine (mk/engine/serve/serve_loop.py).
# Serializes strictly on mk/harness/cards.lock via mk/harness/tools/tt_run.sh
# inside mk41-dev:v081 (sharing /dev/shm/mk41 mlocked MX store).
# Speaks PROTOCOL.md v1 JSON Lines on stdio (stdout strictly protocol; logs on stderr).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$ROOT/mk/harness/tools/env.sh"
MK_TOOLS="$MK_HARNESS/tools"

export MK_STAGE="${MK_STAGE:-v01_serve}"
export MK_TIMEOUT_MIN="${MK_TIMEOUT_MIN:-1440}"
export MK_SERVE_FULL_40L="${MK_SERVE_FULL_40L:-1}"
export MK_DMK="${MK_DMK:-1}"
export MK_SERVE_MAX_CTX="${MK_SERVE_MAX_CTX:-${DSV41_MAX_CTX:-1048576}}"
export MK_DMK_INIT_KV_SEQ="${MK_DMK_INIT_KV_SEQ:-36864}"
export DSV41_ROOT="${DSV41_ROOT:-$ROOT/dsv41}"
export DSV41_SNAP="${DSV41_SNAP:-$HOME/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*}"
export MK_DSPARK="${MK_DSPARK:-${DSV41_DSPARK:-0}}"
export MK_DSPARK_K="${MK_DSPARK_K:-5}"
export MK_DSPARK_TAU="${MK_DSPARK_TAU:--0.5}"
export MK_MX_DSPARK_RESERVE_MB="${MK_MX_DSPARK_RESERVE_MB:-185}"
export MK_MX_RESERVE_MB="${MK_MX_RESERVE_MB:-185}"
export MK_MX_PAGE_CQ="${MK_MX_PAGE_CQ:-1}"
export MK_LIVE_EXPERTS_MAX="${MK_LIVE_EXPERTS_MAX:-96}"
export SNAP="${SNAP:-$HOME/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/dba1be0a40aa45a94ad051997016db3960a90277}"

# Forward all MK_*, DMK_*, DSV41_*, and OVERHANG_* knobs into container (--env-file), translating $HOME -> /host_home
extra_lines=()
if [ -n "${MK_EXTRA_ENV:-}" ]; then
  extra_lines+=("$MK_EXTRA_ENV")
fi
while IFS='=' read -r k v; do
  case "$k" in
    MK_EXTRA_ENV|MK_TREE|MK_TREE_IN|MK_HARNESS|MK_RUN|MK_IMG|MK_SIM_DIR|MK_DEV|MK_STAGE|MK_RUN_ID|MK_METRICS)
      ;;
    MK_*|DMK_*|DSV41_*|OVERHANG_*)
      v_mapped="${v/#$HOME/\/host_home}"
      extra_lines+=("${k}=${v_mapped}")
      ;;
  esac
done < <(env)

if [ "${#extra_lines[@]}" -gt 0 ]; then
  MK_EXTRA_ENV="$(printf '%s\n' "${extra_lines[@]}")"
  export MK_EXTRA_ENV
fi

unset MK_DEV
if [ "${OVERHANG_AUTO_BOARD_RESET:-1}" = "0" ]; then
  exec "$MK_TOOLS/tt_run.sh" --store mk/engine/serve/serve_loop.py "$@"
fi

err_tmp="$(mktemp /tmp/tt_mk41_err.XXXXXX)"
stop_req=0
child_pid=""
cleanup_err() { rm -f "$err_tmp"; }
trap cleanup_err EXIT
on_term() {
  stop_req=1
  if [ -n "$child_pid" ] && kill -0 "$child_pid" 2>/dev/null; then
    kill -TERM "$child_pid" 2>/dev/null || true
  fi
}
trap on_term INT TERM

set +e
"$MK_TOOLS/tt_run.sh" --store mk/engine/serve/serve_loop.py "$@" <&0 2> >(tee "$err_tmp" >&2) &
child_pid=$!
wait "$child_pid"
rc=$?
sleep 0.05
set -e

if [ "$rc" -ne 0 ] && [ "$stop_req" -eq 0 ] && grep -Eq 'Timed out waiting for ETH heartbeat|Firmware startup error|Read unexpected run_mailbox value|\[dmk-deadman\]' "$err_tmp" 2>/dev/null; then
  echo "[tt_mk41] pre-ready ASIC/ETH wedge detected; running board_reset.sh..." >&2
  rm -f "$err_tmp"
  trap - EXIT INT TERM
  "$MK_TOOLS/board_reset.sh" --force >&2
  exec "$MK_TOOLS/tt_run.sh" --store mk/engine/serve/serve_loop.py "$@"
fi
exit "$rc"
