#!/usr/bin/env bash
# c04_planner (kind cpu): host Python only, no container, no device, no sim. Reads mk/harness/metrics/p05a + p05c and
# the v0.81 tree (~/tt-stack/tt-metal-up: dev_mem_map.h compiled with host g++, HAL/CB headers, soc descriptor).
# Writes mk/engine/plan/{c04_plan.json, mk41_plan.h, maps.txt} and the gate metrics to $MK_METRICS.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
: "${MK_METRICS:=$PWD/mk/engine/plan/c04_metrics_local.json}"
export MK_METRICS
exec python3 -I mk/engine/c04_planner.py "$@"
