#!/usr/bin/env bash
# c05_paging_policy (kind cpu): compiles and tests the shared C policy source (mk/kernels/paging/pc_policy.h ->
# mk/kernels/paging/pc_host.c -> mk/engine/paging_policy.py), replays routes_4096 against exact stack-distance LRU
# curves (curves.py), runs the depth-2 CQ window DES (DESIGN 3.6 I7, des_d00.py LinkDepth) with q01 slots (4300 =
# 115/100 and 3960 = 106/92) and q02 link constants, evaluates the P6 post-MoE predictors on f1_short, and writes
# mk/engine/plan/c05_paging_policy.json + $MK_METRICS.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
: "${MK_METRICS:=$PWD/mk/engine/plan/c05_metrics_local.json}"
export MK_METRICS
PY="${MK_ORACLE_PY:-$HOME/colibri-src/oracle-venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="python3"
fi
exec "$PY" -I mk/engine/c05_paging_policy.py "$@"
