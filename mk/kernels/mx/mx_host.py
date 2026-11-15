"""Host helper module for mk/kernels/mx (used by run_kperf.py and run_mx.py)."""
from __future__ import annotations

import run_mx as _rmx


def whemu():
    info = {}
    W = _rmx.load_committed_whemu(info)
    return W, info
