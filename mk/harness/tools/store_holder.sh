#!/usr/bin/env bash
# Lifecycle of the c06 store holder (DESIGN 3.2): ONE long-lived container keeps the MX store + Engram tables in its own
# tmpfs (/dev/shm, --shm-size) and shares it with engine containers (--ipc=container:<holder>, tools/tt_run.sh --store).
# h01 ships the lifecycle; c06 ships the loader and writes harness/holder.conf (sourced bash):
#   HOLDER_CMD='python3 mk/engine/host/holder.py ...'  container payload: load the store, then stay alive
#   HOLDER_SHM=470g   HOLDER_MEM=480g                  --shm-size, and --memory == --memory-swap (cgroup swap.max 0)
#   HOLDER_READY='test -f /dev/shm/mk41/READY'         run in the holder by docker exec; exit 0 = fully loaded
#   HOLDER_FILES='/dev/shm/mk41'                       what `check` measures (tools/residency.py, mincore)
#   HOLDER_START_TIMEOUT_S=900                         ready wait
# Commands:
#   ensure   start the holder if absent. Start-up is serialized under harness/holder.lock EXCLUSIVE and the starter
#            keeps the lock until the holder is READY, so a second store user waits there instead of double-loading.
#   status   prints up|down (+ whether holder.conf exists); exit 0 up, 1 down
#   check    residency of HOLDER_FILES inside the holder >= 0.99 (JSON line; exit 0 ok, 1 low, 2 holder down)
#   stop     stop the holder (CPU-reference runners do this under store.lock EXCLUSIVE, c06)
# The holder runs with --oom-score-adj=-1000 (never the OOM victim: OOM scoring counts mapped shmem, WT G03),
# --memory == --memory-swap, --ipc=shareable, no --rm, label mk41.kind=holder, and the name MK_HOLDER_NAME (mk41-store),
# outside the reaper/reset patterns ^(mk41|dsv41)-[0-9] (T022/T028).
set -uo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$H/env.sh"
CONF="${MK_HOLDER_CONF:-$MK_HARNESS/holder.conf}"
load_conf() {
  [ -f "$CONF" ] || { echo "store_holder: no $CONF (c06 writes it: HOLDER_CMD, HOLDER_SHM, HOLDER_MEM, HOLDER_READY, HOLDER_FILES)" >&2; return 1; }
  # shellcheck disable=SC1090
  source "$CONF"
  if [[ "${MK_TINY_F03:-0}" != "1" && "${MK_ENGRAM_MODE:-auto}" != "shm" ]]; then
    # Safe production RAM budget on 499 GiB host (~475 GiB MemAvailable):
    # MX (268.95 GiB / 288.78 GB) is mlock()ed in shared page cache; Engram (188.83 GiB / 202.76 GB) stays NVMe mmap-backed.
    HOLDER_SHM="${MK_PROD_HOLDER_SHM:-4g}"
    HOLDER_MEM="${MK_PROD_HOLDER_MEM:-320g}"
    HOLDER_FILES="${MK_PROD_HOLDER_FILES:-/dev/shm/mk41/mx}"
  fi
  : "${HOLDER_CMD:?}" "${HOLDER_SHM:?}" "${HOLDER_MEM:?}"
  HOLDER_READY="${HOLDER_READY:-true}"; HOLDER_START_TIMEOUT_S="${HOLDER_START_TIMEOUT_S:-900}"
}
sync_host_shm() {
  [[ "${MK_TINY_F03:-0}" == "1" ]] && return 0
  mk_holder_up || return 0
  mkdir -p /dev/shm/mk41/mx /dev/shm/mk41/engram
  docker exec "$MK_HOLDER_NAME" cat /dev/shm/mk41/manifest.json > /dev/shm/mk41/manifest.json.tmp 2>/dev/null && mv -f /dev/shm/mk41/manifest.json.tmp /dev/shm/mk41/manifest.json || true
  docker exec "$MK_HOLDER_NAME" cat /dev/shm/mk41/READY > /dev/shm/mk41/READY.tmp 2>/dev/null && mv -f /dev/shm/mk41/READY.tmp /dev/shm/mk41/READY || true
  docker exec "$MK_HOLDER_NAME" cat /dev/shm/mk41/engram/NVME_MMAP_MANIFEST.json > /dev/shm/mk41/engram/NVME_MMAP_MANIFEST.json.tmp 2>/dev/null && mv -f /dev/shm/mk41/engram/NVME_MMAP_MANIFEST.json.tmp /dev/shm/mk41/engram/NVME_MMAP_MANIFEST.json || true
  local active_mx_src="${MK_STORE_SRC:-}"
  if [ -z "$active_mx_src" ] && [ -f /dev/shm/mk41/READY ]; then
    active_mx_src="$(python3 -c "import json; print(json.load(open('/dev/shm/mk41/READY')).get('store_src',''))" 2>/dev/null || true)"
  fi
  active_mx_src="${active_mx_src/#\/host_home/$HOME}"
  [ -n "$active_mx_src" ] || active_mx_src="$MK_REPO_ROOT/mk/weights/mx"
  local f
  for f in "$active_mx_src"/L*.mx; do
    [ -f "$f" ] && ln -sfn "$f" "/dev/shm/mk41/mx/$(basename "$f")"
  done
  if [ ! -f /dev/shm/mk41/rope_tables.bin ]; then
    docker cp "$MK_HOLDER_NAME":/dev/shm/mk41/rope_tables.bin /dev/shm/mk41/rope_tables.bin.tmp >/dev/null 2>&1 && mv -f /dev/shm/mk41/rope_tables.bin.tmp /dev/shm/mk41/rope_tables.bin || true
  fi
}
wait_ready() {
  local t0; t0=$(date +%s)
  while :; do
    mk_holder_up || { echo "store_holder: $MK_HOLDER_NAME exited before it was ready" >&2; return 1; }
    docker exec "$MK_HOLDER_NAME" bash -c "$HOLDER_READY" >/dev/null 2>&1 && return 0
    [ $(( $(date +%s) - t0 )) -ge "$HOLDER_START_TIMEOUT_S" ] && { echo "store_holder: not ready in ${HOLDER_START_TIMEOUT_S}s" >&2; return 1; }
    sleep 2
  done
}
cmd="${1:-status}"
case "$cmd" in
  ensure|start)
    load_conf || exit 1
    if mk_holder_up; then sync_host_shm; exit 0; fi       # fast path, no lock
    mk_lock 6 "$MK_HARNESS/holder.lock" -x holder.lock || exit 1
    if mk_holder_up; then wait_ready && sync_host_shm; exit $?; fi
    docker ps -a --filter "name=^${MK_HOLDER_NAME}\$" --filter status=exited -q | xargs -r docker rm >/dev/null 2>&1
    ef="$(mk_envfile)"; trap 'rm -f "$ef"' EXIT
    echo "store_holder: starting $MK_HOLDER_NAME (shm $HOLDER_SHM, mem $HOLDER_MEM, mlock=unlimited, oom-score-adj -1000)" >&2
    docker run -d --name "$MK_HOLDER_NAME" --oom-score-adj=-1000 --cap-add=IPC_LOCK --ulimit memlock=-1:-1 \
      --memory="$HOLDER_MEM" --memory-swap="$HOLDER_MEM" \
      --shm-size="$HOLDER_SHM" --ipc=shareable --label mk41.kind=holder --label "mk41.started_by=${MK_STAGE:-adhoc}" \
      --volume="$HOME":/host_home "${MK_EXTRA_VOL_ARGS[@]}" --volume="$MK_TREE":$MK_TREE_IN --env-file "$ef" --workdir "$MK_REPO_IN" \
      --entrypoint /bin/bash "$MK_IMG" -c "$(mk_container_cmd "$MK_REPO_IN/mk" "$HOLDER_CMD")" >/dev/null || exit 1
    wait_ready && sync_host_shm; exit $? ;;
  status)
    if mk_holder_up; then echo "up"; [ -f "$CONF" ] || echo "(no $CONF)"; exit 0; fi
    echo "down"; [ -f "$CONF" ] || echo "(no $CONF)"; exit 1 ;;
  check)
    mk_holder_up || { echo '{"holder_up": 0, "resident_frac": 0}'; exit 2; }
    load_conf || exit 2
    docker exec "$MK_HOLDER_NAME" python3 mk/harness/tools/residency.py --json --min 0.99 ${HOLDER_FILES:-/dev/shm} ;;
  stop)
    mk_holder_up || exit 0
    exec 6>>"$MK_HARNESS/holder.lock"; flock -x 6
    docker stop -t 30 "$MK_HOLDER_NAME" >/dev/null; docker rm "$MK_HOLDER_NAME" >/dev/null 2>&1; exit 0 ;;
  *) echo "usage: store_holder.sh ensure|status|check|stop" >&2; exit 2 ;;
esac
