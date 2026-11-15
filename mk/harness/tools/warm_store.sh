#!/usr/bin/env bash
# RETIRED for mk41 speed runs (h01, DESIGN 3.2): the MX store + Engram live in the c06 store holder's tmpfs; check them
# with `tools/store_holder.sh check` (residency >= 0.99) instead of warming page cache. This script only warms the OLD
# 449 GB dsv41 store (A-rung bring-up evidence), and it REFUSES to run while the holder is up: churning ~400 GB of page
# cache would push the holder's tmpfs pages toward swap and evict the slack the engine needs.
#   tools/warm_store.sh [store_dir]      (exit 3 = refused because the holder is up)
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
if mk_holder_up; then
  echo "warm_store.sh: REFUSED — the store holder ($MK_HOLDER_NAME) is up; use tools/store_holder.sh check (residency), not page-cache warming" >&2
  exit 3
fi
D="${1:-$MK_REPO_ROOT/dsv41/weights/experts}"
t0=$(date +%s); n=$(find "$D" -type f | wc -l)
find "$D" -type f -print0 | xargs -0 -P 16 -n 64 cat > /dev/null
t1=$(date +%s); gb=$(du -s --block-size=1G "$D" | cut -f1)
echo "warmed $n files, ${gb} GB in $((t1-t0)) s"
grep -E 'Cached|MemAvailable' /proc/meminfo
