#!/usr/bin/env bash
# Stage runner for c06_host_engine (host engine & /dev/shm store holder)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MK_ROOT="$(cd "$HERE/../.." && pwd)"
ROOT="$(cd "$MK_ROOT/.." && pwd)"
cd "$ROOT"

# shellcheck source=../../harness/tools/env.sh
source "$MK_ROOT/harness/tools/env.sh"

PY="${MK_ORACLE_PY:-$HOME/colibri-src/oracle-venv/bin/python}"
if [[ ! -x "$PY" ]]; then
    PY="${MK_TREE:-$HOME/tt-stack/tt-metal-up}/python_env/bin/python3"
fi
if [[ ! -x "$PY" ]]; then
    PY="python3"
fi

export DSV41_FAKEQUANT=0
export PYTHONUNBUFFERED=1

exec "$PY" "$HERE/c06_host_engine.py" "$@"
