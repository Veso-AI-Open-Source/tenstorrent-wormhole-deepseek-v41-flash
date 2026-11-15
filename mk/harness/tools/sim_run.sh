#!/usr/bin/env bash
# Run one Python script against ttsim (functional Wormhole simulator), NO cards, NO lock: any number of
# these may run in parallel (each is CPU-bound). Default sim = 1-chip WH (wh1); MK_SIM_DIR=/host_home/tt-stack/ttsim/wh8
# for the 8-chip sim (open ~395 s, T006). Slow dispatch only (no trace/fast CQ).
#   tools/sim_run.sh path/under/repo/script.py [args...]
# h01: memory cap --memory == --memory-swap (MK_SIM_MEM_WH1 / MK_SIM_MEM_WH8 in env.sh, sized from measured ttsim peaks;
# override MK_SIM_MEM), oom-score-adj +500 (dies before anything else in a host OOM), labels mk41.stage/mk41.run so the
# reaper stops exactly this run's container on a timeout, INT/TERM forwarded to the script (KeyboardInterrupt).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
script="$1"; shift
case "$MK_SIM_DIR" in *wh8*) cap="${MK_SIM_MEM:-$MK_SIM_MEM_WH8}" ;; *) cap="${MK_SIM_MEM:-$MK_SIM_MEM_WH1}" ;; esac
MK_EXTRA_ENV="${MK_EXTRA_ENV:-}
TT_METAL_SIMULATOR_HOME=$MK_SIM_DIR
TT_METAL_SIMULATOR=$MK_SIM_DIR/libttsim.so
TT_METAL_SLOW_DISPATCH_MODE=1
TT_METAL_DISABLE_SFPLOADMACRO=1
MK_SIM=1"
export MK_EXTRA_ENV
ef="$(mk_envfile)" || exit 2
trap 'rm -f "$ef"' EXIT
mk_set_labels sim
set +e
docker run --rm -i --name "mk41sim-$$-$RANDOM" --memory="$cap" --memory-swap="$cap" --oom-score-adj="$MK_SIMCPU_OOM_ADJ" \
  "${MK_LABELS[@]}" --volume="$HOME":/host_home "${MK_EXTRA_VOL_ARGS[@]}" \
  --volume="$MK_TREE":$MK_TREE_IN --env-file "$ef" --workdir "$MK_REPO_IN" \
  --entrypoint /bin/bash "$MK_IMG" -c "$(mk_container_cmd "$MK_REPO_IN/mk" "$(mk_py_payload "$script" "$@")")"
rc=$?
mk_oom_hint "$rc" "$cap"
exit $rc
