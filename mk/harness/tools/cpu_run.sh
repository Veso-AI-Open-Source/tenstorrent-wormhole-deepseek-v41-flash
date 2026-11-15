#!/usr/bin/env bash
# Run a command inside the upstream container WITHOUT devices (builds, unit tests, packers, kernel
# compile checks). Parallel-safe.   tools/cpu_run.sh 'shell command'   (cwd $MK_REPO_IN)
# h01: holds harness/host.lock SHARED for the whole job, so an H2D-measuring cards run (EXCLUSIVE, tt_run.sh --host-excl)
# never measures a host busy with cpu_run.sh work (DESIGN 7.7, T040); while such a measurement runs this waits (bounded by
# MK_HOST_WAIT_S if set; a timeout is _infra). Memory cap --memory == --memory-swap = MK_CPU_MEM (env.sh), oom-score-adj
# +500, labels mk41.stage/mk41.run for the reaper, INT/TERM forwarded to the command.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ef=""
trap '[ -n "$ef" ] && rm -f "$ef"' EXIT
mk_lock 8 "$MK_HARNESS/host.lock" -s host.lock "${MK_HOST_WAIT_S:-}" \
  || mk_infra_exit "host.lock not acquired SHARED within ${MK_HOST_WAIT_S}s (an H2D measurement holds it: $(cat "$MK_HARNESS/host.holder" 2>/dev/null))"
ef="$(mk_envfile)" || exit 2
mk_set_labels cpu
set +e
docker run --rm -i --name "mk41cpu-$$-$RANDOM" --memory="$MK_CPU_MEM" --memory-swap="$MK_CPU_MEM" \
  --oom-score-adj="$MK_SIMCPU_OOM_ADJ" "${MK_LABELS[@]}" --volume="$HOME":/host_home "${MK_EXTRA_VOL_ARGS[@]}" \
  --volume="$MK_TREE":$MK_TREE_IN --env-file "$ef" --workdir "$MK_REPO_IN" \
  --entrypoint /bin/bash "$MK_IMG" -c "$(mk_container_cmd "$MK_REPO_IN/mk $MK_TREE_IN" "$1")"
rc=$?
mk_oom_hint "$rc" "$MK_CPU_MEM"
exit $rc
