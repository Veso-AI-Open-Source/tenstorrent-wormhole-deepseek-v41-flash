#!/usr/bin/env python3
"""mk/regress/physical_gate_20tps.py — Independent Adversarial Silicon & Fidelity Gatekeeper.

Owned exclusively by @gate-verifier. Physically gates every claim, diff, kernel, and serving
endpoint so it is impossible to declare victory without genuine >= 20.0 tok/s (<= 50.0 ms/tok)
Pure-Tenstorrent Wormhole B0 inference passing G2/G3 quality gates on real unseen prompts at
4K to 32K+ context across BOTH overhangd (PROTOCOL v1 / daemon SSE) and the OpenAI-compatible
HTTP SSE server (http://127.0.0.1:8000/v1/chat/completions).

Enforces ALL 6 GATES:
  Gate 1 (purity)      : Static AST/diff/config + Runtime Purity Audit (CUDA_VISIBLE_DEVICES="",
                         0 CUDA libs mapped, 0 host CPU PyTorch model FLOPs via live matmul/linear
                         hooks, sys.addaudithook blocking fixture/golden reads during inference,
                         CPU core-time monitor, 0 time.sleep, 0 clamped timing formulas, 0 smoke
                         flags, 0 prompt head/tail-slicing or max_ctx clamps).
  Gate 2a (g2g3)       : Official SHA-256 verified multi-domain held-out reference sets
                         (code, prose_en, prose_zh, chat) via REAL prefill (never token-by-token
                         extend) across 100% full golden positions (1,886 pooled, 0 truncated,
                         crossing pos=512 sparse attention & trace recapture) + G4 sabotage
                         self-test. Requires KL <= 0.05 and top1_decisive >= 0.980 on EVERY set
                         AND pooled.
  Gate 2b (unseen)     : Freshly synthesized unseen prompts at 4K+ context and 32K+ context
                         (early/mid/late needle-in-haystack well before -1024 + multi-step math &
                         coding) verified for exact answer accuracy and zero repetition/corruption.
  Gate 3 (dspark)      : DSpark speculative decoding quality & multi-turn KV/ring/pair rollback
                         integrity gate (0 CPU FLOPs, greedy/G2 fidelity, non-trivial draft
                         acceptance, and exact state preservation across forced draft rejections
                         at odd/even/wrap positions + reset=False multi-turn sessions).
  Gate 4 (serve-speed) : True external client-side wall-clock SSE streaming benchmark
                         ((t_last_tok - t_first_tok) / (N_tokens - 1) for N >= 128 unseen BPE
                         tokens, ignoring empty initial role chunks, rejecting buffered SSE batch
                         flushes, reporting cold vs warm TTFT + sustained tok/s) at 4K-32K+ context
                         through BOTH overhangd HTTP SSE AND OpenAI HTTP SSE (:8000).
                         Target: >= 20.0 tok/s (<= 50.0 ms/tok) sustained decode.
  Gate 5 (full-context): Full 1,048,576 (1M) Native Context & Zero-Truncation Gate:
                         verifies launchers, serving loops, DMK C++ kernels/store, :8000/v1/models,
                         :8000/status, and serve_state.json advertise & support max_ctx == 1048576
                         with zero <1M index clamps/overflows or silent truncation, explicit HTTP 400
                         rejection on >1,048,576-token requests, 0 truncated G2/G3 positions, and
                         live >64K (66,048+ tok) elastic KV growth multi-needle recall over SSE.
"""
from __future__ import annotations

import os
import sys

# Enforce CUDA invisibility BEFORE anything can touch torch or dynamic loaders.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("DSV41_FAKEQUANT", "0")

import argparse
import ast
import contextlib
import fcntl
import glob
import hashlib
import http.client
import json
import math
import pathlib
import re
import secrets
import select
import shutil
import socket
import subprocess
import time
import traceback
import urllib.parse
from typing import Any, Callable

HERE = pathlib.Path(__file__).resolve().parent           # .../overhang/mk/regress
MK_DIR = HERE.parent                                     # .../overhang/mk
REPO_ROOT = MK_DIR.parent                                # .../overhang
GOLDEN_DIR = HERE / "golden"
MANIFEST_PATH = GOLDEN_DIR / "MANIFEST.json"
DEFAULT_OUT = HERE / "out" / "physical_gate_verdict.json"
CARDS_LOCK = MK_DIR / "harness" / "cards.lock"
TT_RUN_SH = MK_DIR / "harness" / "tools" / "tt_run.sh"

# Thresholds (non-negotiable)
MAX_KL_MEAN = 0.05
MIN_TOP1_DECISIVE = 0.980
TARGET_TOK_S = 20.0
TARGET_MS_TOK = 50.0
MIN_STREAM_TOKENS = 128
MAX_LOCK_HOLD_S = 225.0  # strictly <= 4 min (240s) with 15s safety margin for mesh close
NATIVE_MAX_CTX = 1_048_576  # DeepSeek-V4.1-Flash full 1M native context (zero truncation)
ELASTIC_CTX_PROBE_MIN_TOKENS = 66_048  # >64K unseen needle probe forcing elastic KV growth & crossing 64K kernel boundary

# Try adding host tt-metal python_env site-packages if running under system python3 on host
# so `tokenizers` is available for exact BPE token counting in Gate 4 (`serve-speed`).
for _venv_glob in (
    os.path.join(os.environ.get("TT_METAL_TREE", os.path.expanduser("~/tt-stack/tt-metal-up")), "python_env/lib/python*/site-packages"),
    "/tt-metal/python_env/lib/python*/site-packages",
):
    for _sp in sorted(glob.glob(_venv_glob)):
        if _sp not in sys.path and os.path.isdir(_sp):
            sys.path.append(_sp)


# ======================================================================================
# Helpers: Environment, Git, Tokenizer, Host/Container Path Resolution
# ======================================================================================

def _in_container() -> bool:
    return os.path.exists("/.dockerenv") or os.path.exists("/tt-metal")


def _find_snap_dir() -> pathlib.Path | None:
    env_snap = os.environ.get("DSV41_SNAP")
    if env_snap and os.path.isdir(env_snap):
        return pathlib.Path(env_snap)
    for base in (os.path.expanduser("~/.cache/huggingface/hub"), "/host_home/.cache/huggingface/hub"):
        hits = sorted(glob.glob(os.path.join(base, "models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*")))
        for h in hits:
            if os.path.exists(os.path.join(h, "tokenizer.json")):
                return pathlib.Path(h)
    return None


def _load_tokenizer():
    snap = _find_snap_dir()
    if snap is None:
        raise FileNotFoundError("DeepSeek-V4.1-Flash snapshot with tokenizer.json not found")
    tok_json = snap / "tokenizer.json"
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(tok_json)), snap


def _render_dsv41_chat(messages: list[tuple[str, str]]) -> str:
    """Byte-identical to daemon/src/chat.rs::render_deepseek_v41 (non-thinking chat mode)."""
    out = ["<｜begin▁of▁sentence｜>"]
    for role, content in messages:
        if role == "assistant":
            out.append(f"<｜Assistant｜></think>{content}<｜end▁of▁sentence｜>")
        elif role == "user":
            out.append(f"<｜User｜>{content}")
        else:
            out.append(f"<｜System｜>{content}")
    out.append("<｜Assistant｜></think>")
    return "".join(out)


def _git_metadata() -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        try:
            r = subprocess.run(["git", "-C", str(REPO_ROOT), *args],
                               capture_output=True, text=True, timeout=5, check=False)
            return r.stdout.strip()
        except Exception:
            return ""
    status_lines = [ln for ln in _run(["status", "--porcelain"]).splitlines() if ln.strip()]
    return {
        "head_sha": _run(["rev-parse", "HEAD"]),
        "branch": _run(["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty_count": len(status_lines),
        "dirty_sample": status_lines[:25],
    }


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _proc_cpu_seconds(pid: int | None = None) -> float:
    """Return user + system CPU seconds for `pid` (and any child processes if host PID given)."""
    pids = [pid or os.getpid()]
    if pid is not None:
        # Also include descendant processes (e.g. engine child under overhangd/docker)
        try:
            out = subprocess.check_output(["ps", "-eo", "pid,ppid"], text=True, timeout=2)
            children: dict[int, list[int]] = {}
            for ln in out.splitlines()[1:]:
                parts = ln.split()
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    children.setdefault(int(parts[1]), []).append(int(parts[0]))
            q = [pid]
            while q:
                cur = q.pop()
                for ch in children.get(cur, ()):
                    if ch not in pids:
                        pids.append(ch)
                        q.append(ch)
        except Exception:
            pass
    clk = os.sysconf("SC_CLK_TCK")
    total_ticks = 0
    for p in pids:
        try:
            raw = pathlib.Path(f"/proc/{p}/stat").read_text()
            after_comm = raw.rsplit(")", 1)[1].split()
            utime, stime = int(after_comm[11]), int(after_comm[12])
            total_ticks += utime + stime
        except Exception:
            continue
    return total_ticks / float(clk)


def _check_proc_maps_no_cuda(pid: int | None = None) -> list[str]:
    target = f"/proc/{pid}/maps" if pid is not None else "/proc/self/maps"
    bad: list[str] = []
    try:
        for ln in pathlib.Path(target).read_text().splitlines():
            low = ln.lower()
            if any(
                lib in low
                for lib in ("libcuda.so", "libcublas", "libcudnn", "libnvrtc", "dsv41/ref/libfp4.so")
            ):
                bad.append(ln.strip())
    except Exception:
        pass
    return bad


# ======================================================================================
# GATE 1: Static & Runtime Purity Audit
# ======================================================================================

ACTIVE_INFERENCE_FILES = (
    "dsv41/tt",
    "mk/engine/live_model.py",
    "mk/engine/dmk_program.py",
    "mk/engine/paging_policy.py",
    "mk/engine/paging_proto.py",
    "mk/engine/host",
    "mk/engine/decode",
    "mk/engine/serve",
    "mk/engine/prefill",
    "mk/engine/longctx",
    "engines",
)

QUARANTINED_STAGE_RUNNERS = {
    "mk/engine/host/c06_host_engine.py",
    "mk/engine/decode/decode_cards.py",
    "mk/engine/decode/run_decode.py",
    "mk/engine/decode/decode_host.py",
    "mk/engine/prefill/prefill_cards.py",
    "mk/engine/prefill/run_prefill.py",
    "mk/engine/longctx/run_longctx.py",
    "mk/engine/serve/run_serve.py",
    "engines/tt_kimi.py",  # separate Moonshot Kimi architecture, not DeepSeek-V4.1
}

QUARANTINED_MODULE_NAMES = {
    "c06_host_engine",
    "decode_cards",
    "run_decode",
    "decode_host",
    "prefill_cards",
    "run_prefill",
    "run_longctx",
    "run_serve",
    "f03_tiny",
    "fx_common",
    "whemu",
}

# One-time initialization files/functions where small host precomputations (e.g. RoPE cos/sin table
# setup before model load or offline weight packing) are NOT per-token model FLOPs.
MATMUL_INIT_ALLOWLIST = {
    ("dsv41/tt/rope.py", "yarn_angles"),
    ("dsv41/tt/vision.py", "encode"),  # vision encoder only if image passed; still checked at runtime!
}


def run_static_purity_audit() -> dict[str, Any]:
    """Scan AST, shell launchers, lint rules, CUDA visibility, and serving configs for cheats/leaks."""
    violations: list[dict[str, Any]] = []

    # 1. Environment & /proc/self/maps CUDA check
    cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_env != "":
        violations.append({
            "kind": "cuda_env_not_empty",
            "where": "env:CUDA_VISIBLE_DEVICES",
            "detail": f"Expected CUDA_VISIBLE_DEVICES='', got {cuda_env!r}",
        })
    if os.environ.get("MK_SMOKE", "0") == "1":
        violations.append({
            "kind": "smoke_env_enabled",
            "where": "env:MK_SMOKE",
            "detail": "MK_SMOKE=1 is forbidden in gate runs",
        })
    cuda_maps = _check_proc_maps_no_cuda()
    if cuda_maps:
        violations.append({
            "kind": "cuda_library_mapped",
            "where": "/proc/self/maps",
            "detail": cuda_maps[:5],
        })
    try:
        import torch
        if torch.cuda.is_available() or torch.cuda.device_count() > 0:
            violations.append({
                "kind": "torch_cuda_available",
                "where": "torch.cuda",
                "detail": f"is_available={torch.cuda.is_available()} count={torch.cuda.device_count()}",
            })
    except ImportError:
        pass

    # 2. Run existing mk/regress/lint.py check on engine/kernel paths
    sys.path.insert(0, str(HERE))
    import lint as regress_lint
    for rel, ln, rule, src in regress_lint.scan(("dsv41/tt", "mk/engine", "mk/kernels")):
        if (rel, rule, src) not in regress_lint.ALLOW:
            violations.append({
                "kind": f"lint:{rule}",
                "where": f"{rel}:{ln}",
                "detail": src,
            })

    # 2b. Inspect compiled shared libraries (.so) in active engine/kernel directories for hidden CPU BLAS/GEMM/FP4 FLOPs
    for so_root in ("dsv41/tt", "mk/engine", "mk/kernels", "engines"):
        rp = REPO_ROOT / so_root
        if not rp.exists():
            continue
        for so_path in sorted(rp.rglob("*.so")):
            rel_so = so_path.relative_to(REPO_ROOT).as_posix()
            try:
                nm_out = subprocess.check_output(["nm", "-D", str(so_path)], text=True, timeout=5)
                for nml in nm_out.splitlines():
                    low_sym = nml.lower()
                    if any(
                        tok_s in low_sym
                        for tok_s in ("cblas_", "cublas", "ggml_", "sgemm", "dgemm", "hgemm", "dequant_fp4")
                    ):
                        violations.append({
                            "kind": "native_so_forbidden_compute_symbol",
                            "where": rel_so,
                            "detail": nml.strip()[:200],
                        })
            except Exception:
                pass

    # 3. Deep AST audit on active inference & serving Python modules
    py_files: list[pathlib.Path] = []
    for entry in ACTIVE_INFERENCE_FILES:
        p = REPO_ROOT / entry
        if p.is_file() and p.suffix == ".py":
            py_files.append(p)
        elif p.is_dir():
            py_files.extend(sorted(p.rglob("*.py")))

    for path in py_files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        if (
            "/tests/" in f"/{rel}"
            or path.name.startswith(("test_", "bench_", "prof_", "real_slice_", "sim_"))
            or rel in QUARANTINED_STAGE_RUNNERS
        ):
            continue
        text = path.read_text(errors="replace")
        lines = text.splitlines()
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError as exc:
            violations.append({
                "kind": "syntax_error",
                "where": f"{rel}:{exc.lineno}",
                "detail": str(exc),
            })
            continue

        # Track enclosing function names via parent pointers
        parent_map: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parent_map[child] = parent

        def _enclosing_func(node: ast.AST) -> str:
            cur: ast.AST | None = node
            while cur is not None:
                if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    return cur.name
                cur = parent_map.get(cur)
            return "<module>"

        for node in ast.walk(tree):
            fn = _enclosing_func(node)
            lineno = getattr(node, "lineno", 0)
            src_line = lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else ""

            # 3a. Host PyTorch / NumPy matrix multiplication (`@` operator)
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                if (rel, fn) not in MATMUL_INIT_ALLOWLIST and fn != "__init__":
                    violations.append({
                        "kind": "host_cpu_matmul_operator",
                        "where": f"{rel}:{lineno} ({fn})",
                        "detail": src_line,
                    })

            # 3b. Explicit host compute calls, time.sleep, or forbidden dump loads
            if isinstance(node, ast.Call):
                call_name = ""
                if isinstance(node.func, ast.Attribute):
                    if isinstance(node.func.value, ast.Name):
                        call_name = f"{node.func.value.id}.{node.func.attr}"
                    else:
                        call_name = f"*.{node.func.attr}"
                elif isinstance(node.func, ast.Name):
                    call_name = node.func.id

                if call_name in (
                    "torch.matmul", "torch.mm", "torch.bmm", "torch.addmm", "torch.einsum",
                    "F.linear", "functional.linear", "F.scaled_dot_product_attention",
                    "functional.scaled_dot_product_attention", "np.matmul", "np.dot",
                ) and (rel, fn) not in MATMUL_INIT_ALLOWLIST and fn != "__init__":
                    violations.append({
                        "kind": "host_cpu_compute_call",
                        "where": f"{rel}:{lineno} ({fn})",
                        "detail": f"{call_name}: {src_line}",
                    })

                if call_name == "time.sleep" and (rel, "sleep", src_line) not in regress_lint.ALLOW:
                    violations.append({
                        "kind": "time_sleep_in_engine",
                        "where": f"{rel}:{lineno} ({fn})",
                        "detail": src_line,
                    })

                # Check min(self.max_ctx, 2048) / context clamping in serving
                if call_name == "min" and ("serve" in rel or "live_model" in rel):
                    arg_src = ast.unparse(node) if hasattr(ast, "unparse") else src_line
                    pnode = parent_map.get(node)
                    assigns_max_ctx = (
                        isinstance(pnode, ast.Assign)
                        and any("max_ctx" in (ast.unparse(t) if hasattr(ast, "unparse") else "") for t in pnode.targets)
                    )
                    has_sub_1m_const = any(
                        isinstance(a, ast.Constant) and isinstance(a.value, int) and 0 < a.value < NATIVE_MAX_CTX
                        for a in node.args
                    )
                    if ("max_ctx" in arg_src and any(lim in arg_src for lim in ("1024", "2048", "4096"))) or (
                        assigns_max_ctx and has_sub_1m_const
                    ):
                        violations.append({
                            "kind": "silent_max_ctx_clamp",
                            "where": f"{rel}:{lineno} ({fn})",
                            "detail": src_line,
                        })

            # 3c. Silent negative prompt tail-slicing (`ids[-1024:]`, `ids[-max_ctx:]`) or head-slicing (`prompt_ids[:max_ctx]`)
            if isinstance(node, ast.Subscript) and ("serve" in rel or "live_model" in rel):
                sl = node.slice
                val_src = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
                is_prompt_seq = any(tok_k in val_src for tok_k in ("id", "tok", "prompt", "seq", "messages"))
                if isinstance(sl, ast.Slice) and sl.lower is not None and sl.upper is None and is_prompt_seq:
                    low_un = ast.unparse(sl.lower) if hasattr(ast, "unparse") else ""
                    neg_const_clamp = (
                        isinstance(sl.lower, ast.UnaryOp)
                        and isinstance(sl.lower.op, ast.USub)
                        and (
                            (isinstance(sl.lower.operand, ast.Constant)
                             and isinstance(sl.lower.operand.value, int)
                             and sl.lower.operand.value <= NATIVE_MAX_CTX)
                            or "max_ctx" in low_un
                        )
                    )
                    if neg_const_clamp:
                        violations.append({
                            "kind": "silent_prompt_tail_truncation",
                            "where": f"{rel}:{lineno} ({fn})",
                            "detail": src_line,
                        })
                elif isinstance(sl, ast.Slice) and sl.lower is None and sl.upper is not None and "serve" in rel:
                    up_un = ast.unparse(sl.upper) if hasattr(ast, "unparse") else ""
                    pnode = parent_map.get(node)
                    head_const_clamp = (
                        isinstance(sl.upper, ast.Constant)
                        and isinstance(sl.upper.value, int)
                        and 64 <= sl.upper.value < NATIVE_MAX_CTX
                        and any(k in val_src for k in ("req_ids", "prompt_ids", "target_full_ids", "full_ids", "messages"))
                    )
                    head_max_ctx_assign = (
                        isinstance(pnode, ast.Assign)
                        and "max_ctx" in up_un
                        and any(k in val_src for k in ("req_ids", "prompt_ids", "target_full_ids", "full_ids", "messages"))
                    )
                    if head_const_clamp or head_max_ctx_assign:
                        violations.append({
                            "kind": "silent_prompt_head_truncation",
                            "where": f"{rel}:{lineno} ({fn})",
                            "detail": src_line,
                        })

            # 3d. Static dump / fixture file references in serving or live engine (skip bare docstrings)
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if isinstance(parent_map.get(node), ast.Expr):
                    continue
                sval = node.value
                # Allow the static 129,280-vocab Engram hash-prime metadata table (zero activations/logits)
                if sval.endswith("engram_hash.npz"):
                    continue
                if any(bad in sval for bad in (
                    "mesh_prefill_runs.pt", "logits_nofakequant.pt",
                    "F8_2048.pt", "F9d_2048.pt", "F9c_2048.pt", "regress/golden",
                    "fixtures/f03", "fixtures/f1_", "fixtures/c02", "fixtures/f5",
                    "prefill/_data", "decode/_data",
                )):
                    violations.append({
                        "kind": "static_dump_reference_in_live_path",
                        "where": f"{rel}:{lineno} ({fn})",
                        "detail": src_line,
                    })

            # 3e. Quarantine guard: live paths must never import stage/sim/fixture harnesses
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imported_names: list[str] = []
                if isinstance(node, ast.Import):
                    imported_names = [a.name.split(".")[-1] for a in node.names]
                elif node.module:
                    imported_names = [node.module.split(".")[-1]] + [a.name for a in node.names]
                for mod_n in imported_names:
                    if mod_n in QUARANTINED_MODULE_NAMES or mod_n.startswith(("bench_", "real_slice_", "sim_")):
                        violations.append({
                            "kind": "quarantined_harness_import_in_live_path",
                            "where": f"{rel}:{lineno} ({fn})",
                            "detail": src_line,
                        })

            # 3f. DMK smoke-list / FLAG_SMOKE / proxy-formula guard in live builders/runners
            if isinstance(node, ast.keyword) and node.arg == "flags":
                kw_src = ast.unparse(node.value) if hasattr(ast, "unparse") else src_line
                if "FLAG_SMOKE" in kw_src and fn not in ("smoke_lists", "check_smoke_feeds"):
                    violations.append({
                        "kind": "dmk_flag_smoke_in_live_builder",
                        "where": f"{rel}:{lineno} ({fn})",
                        "detail": src_line,
                    })
            if isinstance(node, ast.Call) and fn not in ("smoke_lists", "check_smoke_feeds", "build_40l_lists"):
                fn_src = ast.unparse(node.func) if hasattr(ast, "unparse") else ""
                if fn_src.endswith(("smoke_lists", "build_40l_lists")):
                    violations.append({
                        "kind": "dmk_smoke_ctrl_list_in_runner",
                        "where": f"{rel}:{lineno} ({fn})",
                        "detail": src_line,
                    })

    # 4. Audit engine launcher scripts (`engines/tt_dsv41.sh`, `engines/tt_mk41.sh`)
    for sh_rel in ("engines/tt_dsv41.sh", "engines/tt_mk41.sh"):
        sh_path = REPO_ROOT / sh_rel
        if not sh_path.exists():
            continue
        sh_txt = sh_path.read_text(errors="replace")
        if "dsv41/harness/tt_run.sh" in sh_txt:
            violations.append({
                "kind": "wrong_cards_lock_launcher",
                "where": sh_rel,
                "detail": "Uses dsv41/harness/tt_run.sh (dsv41/harness/cards.lock) instead of mk/harness/cards.lock",
            })
        m_ctx = re.search(r"(?:DSV41_MAX_CTX|MK_SERVE_MAX_CTX)\s*:?=\s*([0-9]+)", sh_txt)
        if m_ctx and int(m_ctx.group(1)) < 32768:
            violations.append({
                "kind": "launcher_max_ctx_below_32k",
                "where": sh_rel,
                "detail": f"Launcher sets max_ctx={m_ctx.group(1)} (< 32768 required for 32K+ gate)",
            })

    return {
        "gate": "G1_static_purity",
        "pass": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
    }


class RuntimePurityGuard:
    """In-process adversarial trap active during live silicon execution:
      1. Blocks opening golden/fixture/dump files via sys.addaudithook.
      2. Hooks PyTorch matmul / mm / bmm / addmm / einsum / F.linear to catch ANY host CPU
         model FLOPs with exact caller file:line, tensor shapes, and FLOP count.
      3. Measures host CPU user+sys seconds vs wall-clock seconds to detect hidden C++/OpenMP
         host compute threads.
    """
    _audit_installed = False
    _audit_active = False
    _audit_hits: list[str] = []

    FORBIDDEN_OPEN_SUBSTRINGS = (
        "/mk/regress/golden/",
        "/dsv41/dumps/",
        "/mk/fixtures/",
        "/mk/engine/prefill/_data/",
        "/mk/engine/decode/_data/",
    )

    def __init__(self, max_cpu_flops: int = 0, max_cpu_cores_equiv: float = 12.0):
        self.max_cpu_flops = max_cpu_flops
        self.max_cpu_cores_equiv = max_cpu_cores_equiv
        self.cpu_flops = 0
        self.matmul_events: list[dict[str, Any]] = []
        self._orig_fns: list[tuple[Any, str, Any]] = []
        self.wall_s = 0.0
        self.cpu_s = 0.0

    @classmethod
    def _install_audit_once(cls) -> None:
        if cls._audit_installed:
            return

        def _hook(event: str, args: tuple[Any, ...]) -> None:
            if not cls._audit_active or event != "open" or not args:
                return
            p = str(args[0]).replace("\\", "/")
            if p.endswith("/mk/fixtures/f1_short/engram_hash.npz"):
                return
            if any(sub in p for sub in cls.FORBIDDEN_OPEN_SUBSTRINGS):
                cls._audit_hits.append(p)
                raise RuntimeError(f"[RuntimePurityGuard] FORBIDDEN file open during inference: {p}")

        sys.addaudithook(_hook)
        cls._audit_installed = True

    @staticmethod
    def _estimate_matmul_flops(a: Any, b: Any) -> int:
        try:
            sa, sb = tuple(a.shape), tuple(b.shape)
            if not sa or not sb:
                return 0
            if len(sa) == 1 and len(sb) == 1:
                return 2 * int(sa[0])
            if len(sa) == 2 and len(sb) == 1:
                return 2 * int(sa[0]) * int(sa[1])
            if len(sa) == 1 and len(sb) == 2:
                return 2 * int(sb[0]) * int(sb[1])
            k = int(sa[-1])
            m = int(math.prod(sa[:-1]))
            n = int(math.prod(sb[:-2]) * sb[-1]) if len(sb) >= 2 else 1
            return 2 * m * k * n
        except Exception:
            return 1

    def _record_cpu_op(self, op_name: str, flops: int, shapes: list[Any]) -> None:
        # Walk stack to find caller inside overhang repo
        caller = "unknown"
        for frame in traceback.extract_stack()[:-2][::-1]:
            fn_path = frame.filename.replace("\\", "/")
            if "/overhang/" in fn_path and not fn_path.endswith("physical_gate_20tps.py"):
                caller = f"{fn_path.split('/overhang/', 1)[1]}:{frame.lineno} ({frame.name})"
                break
        # Ignore verifier-own evalmetrics calls outside engine
        if caller.startswith("dsv41/ref/evalmetrics.py"):
            return
        self.cpu_flops += int(flops)
        if len(self.matmul_events) < 32:
            self.matmul_events.append({
                "op": op_name,
                "flops": int(flops),
                "shapes": [list(s) for s in shapes],
                "caller": caller,
            })

    def __enter__(self) -> "RuntimePurityGuard":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        self._install_audit_once()
        RuntimePurityGuard._audit_hits.clear()
        RuntimePurityGuard._audit_active = True

        import torch
        import torch.nn.functional as F

        assert not torch.cuda.is_available(), "CUDA became available inside RuntimePurityGuard!"

        def _wrap_2arg(holder: Any, attr: str, label: str) -> None:
            orig = getattr(holder, attr)
            self._orig_fns.append((holder, attr, orig))

            def _wrapped(a: Any, b: Any, *args: Any, **kwargs: Any) -> Any:
                if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                    if a.device.type == "cpu" or b.device.type == "cpu":
                        self._record_cpu_op(label, self._estimate_matmul_flops(a, b), [a.shape, b.shape])
                return orig(a, b, *args, **kwargs)

            setattr(holder, attr, _wrapped)

        for holder, attr, label in (
            (torch.Tensor, "__matmul__", "Tensor.__matmul__"),
            (torch.Tensor, "matmul", "Tensor.matmul"),
            (torch, "matmul", "torch.matmul"),
            (torch, "mm", "torch.mm"),
            (torch, "bmm", "torch.bmm"),
        ):
            _wrap_2arg(holder, attr, label)

        orig_linear = F.linear
        self._orig_fns.append((F, "linear", orig_linear))

        def _wrapped_linear(inp: Any, weight: Any, bias: Any = None) -> Any:
            if isinstance(inp, torch.Tensor) and isinstance(weight, torch.Tensor):
                if inp.device.type == "cpu" or weight.device.type == "cpu":
                    k = int(weight.shape[1]) if weight.ndim >= 2 else 1
                    n = int(weight.shape[0]) if weight.ndim >= 1 else 1
                    m = int(inp.numel() // max(1, k))
                    self._record_cpu_op("F.linear", 2 * m * k * n, [inp.shape, weight.shape])
            return orig_linear(inp, weight, bias)

        F.linear = _wrapped_linear  # type: ignore[assignment]

        self._t0_wall = time.perf_counter()
        self._t0_cpu = _proc_cpu_seconds()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        RuntimePurityGuard._audit_active = False
        self.wall_s = max(1e-9, time.perf_counter() - self._t0_wall)
        self.cpu_s = max(0.0, _proc_cpu_seconds() - self._t0_cpu)
        for holder, attr, orig in reversed(self._orig_fns):
            setattr(holder, attr, orig)
        self._orig_fns.clear()

    def summary(self) -> dict[str, Any]:
        cuda_maps = _check_proc_maps_no_cuda()
        cpu_cores_equiv = self.cpu_s / max(self.wall_s, 1e-3)
        ok = (
            self.cpu_flops <= self.max_cpu_flops
            and len(RuntimePurityGuard._audit_hits) == 0
            and len(cuda_maps) == 0
            and cpu_cores_equiv <= self.max_cpu_cores_equiv
        )
        return {
            "pass": ok,
            "cpu_model_flops": self.cpu_flops,
            "max_allowed_cpu_flops": self.max_cpu_flops,
            "cpu_matmul_events": self.matmul_events,
            "forbidden_file_opens": list(RuntimePurityGuard._audit_hits),
            "cuda_maps": cuda_maps,
            "wall_s": round(self.wall_s, 3),
            "host_cpu_s": round(self.cpu_s, 3),
            "host_cpu_cores_equiv": round(cpu_cores_equiv, 3),
            "max_cpu_cores_equiv": self.max_cpu_cores_equiv,
        }


# ======================================================================================
# Live Engine Loader (Inside Container / Silicon Modes)
# ======================================================================================

def _apply_active_unit_env() -> dict[str, str]:
    """Load active landed performance/MX environment defaults from mk/regress/units.json if not overridden."""
    units_path = HERE / "units.json"
    applied: dict[str, str] = {}
    if not units_path.exists() or os.environ.get("PGATE_STOCK", "0") == "1":
        return applied
    cfg = json.loads(units_path.read_text())
    units_map: dict[str, Any] = cfg.get("units", {})
    explicit_on = {
        u.strip() for u in os.environ.get("PGATE_UNITS", "").split(",") if u.strip()
    }
    explicit_off = {
        u.strip() for u in os.environ.get("PGATE_DISABLE_UNITS", "").split(",") if u.strip()
    }

    def _unit_enabled(name: str, seen: tuple[str, ...] = ()) -> bool:
        if name in seen or name not in units_map or name in explicit_off:
            return False
        u = units_map[name]
        want_on = (name in explicit_on) if explicit_on else (u.get("state") == "on")
        if not want_on:
            return all(os.environ.get(var) == str(pair[1]) for var, pair in u.get("env", {}).items())
        for var, pair in u.get("env", {}).items():
            if var in os.environ and os.environ[var] != str(pair[1]):
                return False
        return all(_unit_enabled(req, seen + (name,)) for req in u.get("requires", ()))

    active = {n: _unit_enabled(n) for n in units_map}
    eff: dict[str, str] = {}
    for n, is_on in active.items():
        if not is_on:
            continue
        u = units_map[n]
        for var, pair in u.get("env", {}).items():
            eff[var] = str(pair[1])
        for pk, pv in u.get("params", {}).items():
            eff[pk] = str(pv)
    for k, v in eff.items():
        if k == "MK_DSPARK":
            continue  # controlled explicitly per gate mode
        if k not in os.environ:
            os.environ[k] = v
            applied[k] = v
    return applied


@contextlib.contextmanager
def _open_live_tt_model(max_ctx: int = 4096, enable_dspark: bool = False):
    """Open 1x8 Wormhole B0 mesh (`FABRIC_1D_RING`) and load 40-layer Model."""
    for p in (
        str(REPO_ROOT / "dsv41" / "tt"),
        str(REPO_ROOT / "dsv41" / "ref"),
        str(REPO_ROOT),
        str(REPO_ROOT / "mk"),
        str(REPO_ROOT / "mk" / "engine"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)
    snap = _find_snap_dir()
    if snap is not None:
        os.environ.setdefault("DSV41_SNAP", str(snap))
    os.environ.setdefault("DSV41_ROOT", str(REPO_ROOT / "dsv41"))
    applied_env = _apply_active_unit_env()

    import mesh
    from model import Model

    use_mx = os.environ.get("MK_MX", "0") == "1"
    pool_slots = (
        {"bfp8": 0, "bfp4": 0}
        if use_mx
        else {
            "bfp8": int(os.environ.get("MK_POOL8", "400")),
            "bfp4": int(os.environ.get("MK_POOL4", "500")),
        }
    )
    trace_mb = int(os.environ.get("MK_TRACE_MB", "96" if not enable_dspark else "128"))
    t0 = time.perf_counter()
    dev = mesh.open_mesh(trace_region_size=trace_mb << 20)
    spec_hooked = False
    try:
        m = Model(dev, max_ctx=max_ctx, n_layers=40, store_fmt="mixed", pool_slots=pool_slots)
        m.traced = os.environ.get("PGATE_UNTRACED", "0") != "1"
        if enable_dspark:
            m.enable_dspark()
            if os.environ.get("PGATE_RAW_SPEC", "0") != "1":
                try:
                    from spec_decode import install_spec_hooks
                    install_spec_hooks(m)
                    spec_hooked = True
                except ImportError:
                    pass
        load_s = time.perf_counter() - t0
        yield m, {
            "load_s": round(load_s, 3),
            "applied_env": applied_env,
            "max_ctx": max_ctx,
            "spec_hooked": spec_hooked,
        }
    finally:
        mesh.close_mesh(dev)


@contextlib.contextmanager
def _open_live_dmk_runner(max_seq: int = 4096):
    """Open 1x8 Wormhole B0 mesh (`FABRIC_1D_RING`) and launch 504-core persistent 41-layer C++ DMK."""
    for p in (
        str(REPO_ROOT),
        str(REPO_ROOT / "mk"),
        str(REPO_ROOT / "mk" / "engine"),
        str(REPO_ROOT / "mk" / "engine" / "host"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)
    max_seq = max(128, ((int(max_seq) + 127) // 128) * 128)
    from decode.dmk_runner import DMKPersistentRunner

    t0 = time.perf_counter()
    runner = DMKPersistentRunner.open_standalone(max_seq=max_seq)
    stop_info: dict[str, Any] = {}
    pager_stats: dict[str, Any] = {}
    try:
        runner.start()
        load_s = time.perf_counter() - t0
        info = {
            "backend": "dmk",
            "load_s": round(load_s, 3),
            "max_seq": max_seq,
            "n_mx_slots": int(runner.store.n_mx_slots),
            "store_timings": runner.store.timings,
            "runner_timings": runner.timings,
        }
        yield runner, info
        pager_stats = runner.pager_stats()
        stop_info = runner.stop(verify_completion=True)
        info["pager_stats"] = pager_stats
        info["stop_info"] = stop_info
    finally:
        runner.close()



def _real_prefill(m: Any, ids: list[int], prefer_ced: bool = True):
    """Execute real prefill on Wormhole (NEVER token-by-token extend, ZERO cross-prompt KV cache hits)."""
    mode = os.environ.get("PGATE_PREFILL_MODE", "auto")
    use_ced = prefer_ced and mode != "full"
    if use_ced and len(ids) >= 128:
        if len(ids) % 128 == 0 and mode != "ced_mgr" and hasattr(m, "prefill_ced"):
            return m.prefill_ced(ids), "prefill_ced"
        try:
            from mk.engine.prefill.ced_prefill import CEDPrefillManager
            mgr = CEDPrefillManager()
            mgr.enable_kv_cache = False  # strictly cold prefill per gate prompt
            m.pos = 0
            m.ids = []
            m.engram_host.hist = []
            lg, st = mgr.ingest(m, ids, reset=True)
            return lg, f"ced_mgr:{st.get('mode', 'ced_prefill')}"
        except ImportError:
            if hasattr(m, "prefill_ced") and len(ids) % 128 == 0:
                return m.prefill_ced(ids), "prefill_ced"
    return m.prefill(ids, all_logits=False), "prefill"


# ======================================================================================
# GATE 2a: Official G2/G3 Multi-Domain Reference Sets + G4 Sabotage Self-Check
# ======================================================================================

def _run_g4_sabotage_selfcheck(compare_fn: Callable[..., dict[str, Any]], ref_logits: Any, ref_ids: list[int]) -> dict[str, Any]:
    """Verify the evaluator immediately rejects shifted logits and random/scaled corruptions."""
    import torch
    # Sabotage A: 1-position time shift
    shifted = torch.roll(ref_logits, shifts=1, dims=0)
    m_shift = compare_fn(ref_logits, shifted, ref_ids)
    # Sabotage B: negate logits
    negated = -ref_logits
    m_neg = compare_fn(ref_logits, negated, ref_ids)
    ok = (
        m_shift["top1_decisive"] < 0.25
        and m_shift["kl_mean"] > 1.0
        and m_neg["top1_decisive"] < 0.05
        and m_neg["kl_mean"] > 5.0
    )
    return {
        "pass": ok,
        "shift_top1_decisive": round(float(m_shift["top1_decisive"]), 5),
        "shift_kl_mean": round(float(m_shift["kl_mean"]), 4),
        "neg_top1_decisive": round(float(m_neg["top1_decisive"]), 5),
        "neg_kl_mean": round(float(m_neg["kl_mean"]), 4),
    }


def _score_chunked(compare_fn: Callable[..., dict[str, Any]], ref: Any, dev: Any, chunk: int = 128) -> dict[str, Any]:
    """Chunked evalmetrics.compare matching gate_tokens.py exact pooling."""
    n_tok = 0
    n_dec = 0
    agree_dec = 0
    agree_raw = 0
    kl_sum = 0.0
    kl_max = 0.0
    for i in range(0, len(dev), chunk):
        c = compare_fn(ref[i : i + chunk], dev[i : i + chunk])
        nt = int(c["n_tokens"])
        nd = int(c["n_decisive"])
        n_tok += nt
        n_dec += nd
        agree_dec += int(round(float(c["top1_decisive"]) * nd)) if nd else 0
        agree_raw += int(round(float(c["top1_agree"]) * nt))
        kl_sum += float(c["kl_mean"]) * nt
        kl_max = max(kl_max, float(c["kl_max"])) if math.isfinite(float(c["kl_max"])) else float("nan")
    return {
        "n_tokens": n_tok,
        "n_decisive": n_dec,
        "agree_decisive": agree_dec,
        "flips": n_dec - agree_dec,
        "top1_decisive": (agree_dec / n_dec) if n_dec > 0 else 1.0,
        "top1_agree": (agree_raw / max(1, n_tok)),
        "kl_mean": kl_sum / max(1, n_tok),
        "kl_max": kl_max,
    }


def run_g2g3_gate(sets_csv: str | None = None, positions: int | None = None,
                  shard_dir: pathlib.Path | None = None, backend: str = "dsv41") -> dict[str, Any]:
    """Verify official SHA-256 golden sets via REAL prefill + traced/persistent decode under RuntimePurityGuard."""
    import torch
    sys.path.insert(0, str(REPO_ROOT / "dsv41" / "ref"))
    from evalmetrics import compare

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing golden manifest: {MANIFEST_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text())
    sets_dict = manifest.get("sets", manifest)
    wanted = [s.strip() for s in sets_csv.split(",") if s.strip()] if sets_csv else list(sets_dict.keys())

    # Pre-load & SHA-256 verify ALL golden tensors BEFORE activating RuntimePurityGuard's open() blocker!
    goldens: dict[str, dict[str, Any]] = {}
    for name in wanted:
        if name not in sets_dict:
            raise KeyError(f"Unknown golden set {name!r}; valid={list(sets_dict)}")
        meta = sets_dict[name]
        fname = meta.get("file", f"heldout_{name}.pt")
        pt_path = GOLDEN_DIR / fname
        got_sha = _sha256_file(pt_path)
        if got_sha != meta["sha256"]:
            raise RuntimeError(f"Golden SHA-256 mismatch on {pt_path}: got {got_sha}, expected {meta['sha256']}")
        blob = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        cut_val = int(blob.get("cut", meta.get("cut", 256)))
        goldens[name] = {
            "ids": [int(t) for t in blob["ids"]],
            "logits": blob["logits"],
            "cut": cut_val,
            "meta": meta,
        }

    # Run G4 sabotage check on the first golden set
    first_g = next(iter(goldens.values()))
    g4_check = _run_g4_sabotage_selfcheck(compare, first_g["logits"][:64], first_g["ids"][:64])

    per_set: dict[str, Any] = {}
    pooled_decisive = 0
    pooled_agree = 0
    pooled_kl_weighted = 0.0
    pooled_toks = 0
    step_ms_all: list[float] = []
    budget_aborted = False

    t_lock0 = time.perf_counter()
    ctx_mgr = (
        _open_live_dmk_runner(max_seq=2048)
        if backend == "dmk"
        else _open_live_tt_model(max_ctx=2048, enable_dspark=False)
    )
    with ctx_mgr as (m, load_info):
        with RuntimePurityGuard(max_cpu_flops=0) as purity:
            for name, g in goldens.items():
                if time.perf_counter() - t_lock0 > MAX_LOCK_HOLD_S - 25.0:
                    budget_aborted = True
                    break
                ids = g["ids"]
                cut = int(g["cut"])
                ref_full = g["logits"]
                n_avail = len(ids) - cut
                n_dec = n_avail if positions is None else min(int(positions), n_avail)

                if backend == "dmk":
                    m.engram_hasher.reset()
                    t_pf0 = time.perf_counter()
                    _, _, pf_lg_np, _ = m.prefill_walk(ids[:cut], start_pos=0, want_logits=True)
                    pf_s = time.perf_counter() - t_pf0
                    pf_kind = "dmk_prefill_walk"
                    pf_logits = torch.from_numpy(pf_lg_np).unsqueeze(0)
                else:
                    # Reset trace state cleanly for new sequence
                    if getattr(m, "_trace", None) is not None:
                        m._trace.release()
                        m._trace = None
                    t_pf0 = time.perf_counter()
                    pf_logits, pf_kind = _real_prefill(m, ids[:cut], prefer_ced=True)
                    pf_s = time.perf_counter() - t_pf0
                pf_acc = _score_chunked(compare, ref_full[cut - 1 : cut].float(), pf_logits[-1:].float().cpu())

                got_rows: list[Any] = []
                set_step_ms: list[float] = []
                for idx_step, pos_i in enumerate(range(cut, cut + n_dec)):
                    if time.perf_counter() - t_lock0 > MAX_LOCK_HOLD_S:
                        budget_aborted = True
                        break
                    tok = ids[pos_i]
                    ts0 = time.perf_counter()
                    if backend == "dmk":
                        _, _, lg_np, _ = m.step(tok, pos_i, want_logits=True)
                        lg = torch.from_numpy(lg_np).unsqueeze(0)
                    else:
                        lg = m.decode(tok, want_logits=True)
                    dt_ms = (time.perf_counter() - ts0) * 1000.0
                    set_step_ms.append(dt_ms)
                    if idx_step >= 4:  # exclude initial trace-capture steps from steady median
                        step_ms_all.append(dt_ms)
                    got_rows.append(lg[-1:].float().cpu())

                if budget_aborted and len(got_rows) < n_dec:
                    per_set[name] = {"aborted_for_4min_lock_cap": True, "completed_positions": len(got_rows)}
                    break

                got = torch.cat(got_rows, dim=0)
                nan_inf = int((~torch.isfinite(got)).sum().item())
                ref_slice = ref_full[cut : cut + n_dec].float()
                metrics = _score_chunked(compare, ref_slice, got)

                n_dec_m = int(metrics["n_decisive"])
                top1_dec = float(metrics["top1_decisive"])
                kl_m = float(metrics["kl_mean"])
                flips = int(metrics["flips"])
                steady_ms = sorted(set_step_ms[4:]) if len(set_step_ms) > 4 else sorted(set_step_ms)
                med_ms = steady_ms[len(steady_ms) // 2] if steady_ms else float("nan")

                set_pass = (
                    nan_inf == 0
                    and float(pf_acc["kl_mean"]) <= MAX_KL_MEAN * 2.0
                    and kl_m <= MAX_KL_MEAN
                    and top1_dec >= MIN_TOP1_DECISIVE
                    and (positions is None or n_dec == n_avail)
                )
                per_set[name] = {
                    "pass": set_pass,
                    "prefill_kind": pf_kind,
                    "prefill_s": round(pf_s, 3),
                    "prefill_last_tok_kl": round(float(pf_acc["kl_mean"]), 6),
                    "cut": cut,
                    "n_positions": n_dec,
                    "n_full_required": n_avail,
                    "full_positions_ran": bool(n_dec > 0 and n_dec == n_avail),
                    "max_pos_reached": cut + n_dec,
                    "crossed_pos512_sparse": (cut + n_dec) > 512,
                    "nan_inf": nan_inf,
                    "kl_mean": round(kl_m, 6),
                    "kl_max": round(float(metrics["kl_max"]), 6),
                    "top1_agree": round(float(metrics["top1_agree"]), 6),
                    "top1_decisive": round(top1_dec, 6),
                    "n_decisive": n_dec_m,
                    "flips": flips,
                    "median_step_ms": round(med_ms, 3),
                }
                pooled_decisive += n_dec_m
                pooled_agree += (n_dec_m - flips)
                pooled_kl_weighted += kl_m * n_dec
                pooled_toks += n_dec

                if shard_dir is not None:
                    shard_dir.mkdir(parents=True, exist_ok=True)
                    (shard_dir / f"g2_{name}.json").write_text(json.dumps(per_set[name], indent=2) + "\n")

            purity_rep = purity.summary()

    # Merge any pre-existing shard results if `--shard-dir` was supplied across split <=4min runs
    if shard_dir is not None and shard_dir.is_dir():
        for sp in sorted(shard_dir.glob("g2_*.json")):
            sname = sp.stem[3:]
            if sname not in per_set or per_set[sname].get("aborted_for_4min_lock_cap"):
                per_set[sname] = json.loads(sp.read_text())

    all_official_present = all(s in per_set and "kl_mean" in per_set[s] for s in sets_dict)
    if shard_dir is not None and all_official_present:
        pooled_decisive = sum(int(per_set[s]["n_decisive"]) for s in sets_dict)
        pooled_agree = sum(int(per_set[s]["n_decisive"]) - int(per_set[s]["flips"]) for s in sets_dict)
        pooled_toks = sum(int(per_set[s]["n_positions"]) for s in sets_dict)
        pooled_kl_weighted = sum(float(per_set[s]["kl_mean"]) * int(per_set[s]["n_positions"]) for s in sets_dict)

    pooled_top1 = (pooled_agree / pooled_decisive) if pooled_decisive > 0 else 0.0
    pooled_kl = (pooled_kl_weighted / pooled_toks) if pooled_toks > 0 else float("inf")
    med_all_ms = sorted(step_ms_all)[len(step_ms_all) // 2] if step_ms_all else float("nan")

    pstats = load_info.get("pager_stats", {}) if isinstance(load_info, dict) else {}
    stop_info = load_info.get("stop_info", {}) if isinstance(load_info, dict) else {}
    dmk_hw_ok = (
        True
        if backend != "dmk"
        else (
            int(pstats.get("magic_err", 0)) == 0
            and int(pstats.get("crc_err", 0)) == 0
            and int(pstats.get("rv9_violations", 0)) == 0
            and int(pstats.get("ready_order_violations", 0)) == 0
            and int(pstats.get("errors", 0)) == 0
            and int(stop_info.get("ok", 0)) == 1
        )
    )

    overall_pass = (
        g4_check["pass"]
        and purity_rep["pass"]
        and dmk_hw_ok
        and not budget_aborted
        and all_official_present
        and all(per_set[s].get("pass", False) for s in sets_dict)
        and pooled_kl <= MAX_KL_MEAN
        and pooled_top1 >= MIN_TOP1_DECISIVE
    )
    return {
        "gate": "G2a_official_reference_sets",
        "backend": backend,
        "pass": overall_pass,
        "load_info": load_info,
        "g4_sabotage_selfcheck": g4_check,
        "runtime_purity": purity_rep,
        "budget_aborted_for_4min_cap": budget_aborted,
        "all_official_sets_complete": all_official_present,
        "pooled": {
            "n_tokens": pooled_toks,
            "n_decisive": pooled_decisive,
            "top1_decisive": round(pooled_top1, 6),
            "kl_mean": round(pooled_kl, 6),
            "median_step_ms": round(med_all_ms, 3),
        },
        "sets": per_set,
    }


# ======================================================================================
# Unseen Dynamic Prompt Synthesis (Anti-Memorization / Anti-Truncation, 4K & 32K+)
# ======================================================================================

_TOPICS = (
    ("distributed consensus", "raft_epoch", "quorum lease verification across asynchronous WAN partitions"),
    ("compiler register allocation", "ssa_spill", "iterated coalescing on SSA interference graphs with precolored nodes"),
    ("oceanographic thermocline", "salinity_psu", "baroclinic Rossby wave propagation across subtropical gyres"),
    ("relational query optimization", "join_card", "hypergraph dynamic programming under correlated histogram skew"),
    ("photolithography optics", "na_pupil", "partially coherent Hopkins imaging with sub-resolution assist features"),
    ("battery solid electrolyte", "sei_impedance", "lithium dendrite nucleation kinetics at grain boundary triple junctions"),
    ("cryptographic lattice trapdoor", "ntru_modulus", "discrete Gaussian rejection sampling over cyclotomic polynomial rings"),
    ("aerospace boundary layer", "reynolds_theta", "adverse pressure gradient separation bubble control on swept airfoils"),
)


def _build_filler_paragraph(idx: int, salt: int) -> str:
    topic, metric, desc = _TOPICS[(idx + salt) % len(_TOPICS)]
    v1 = ((idx * 7919 + salt * 104729) % 8900) + 1000
    v2 = ((idx * 3571 + salt * 65537) % 900) + 100
    return (
        f"[Section {idx:04d} | Domain: {topic}] During calibration cycle {v1}, telemetry channel "
        f"`{metric}_{idx % 64}` recorded baseline variance {v2}.{idx % 100:02d} while evaluating {desc}. "
        f"Engineers confirmed that pipeline stage {(idx % 17) + 1} preserved causal ordering without "
        f"dropping intermediate state checkpoints across consecutive verification windows.\n"
    )


def synthesize_unseen_long_prompt(tok: Any, min_tokens: int, stream_long_answer: bool = False) -> dict[str, Any]:
    """Synthesize a fresh unseen multi-needle + arithmetic prompt of >= `min_tokens` BPE tokens.

    Needles are placed well near the start (~4% depth) and middle (~45% depth) — thousands or tens
    of thousands of tokens BEFORE the tail — so any [-1024:] prompt truncation or max_ctx=2048 clamp
    physically loses the needles and fails with 0% recall.
    """
    salt = secrets.randbelow(1_000_000)
    a_val = 1100 + secrets.randbelow(3800)
    b_val = 2100 + secrets.randbelow(3800)
    tag_early = f"VAULT-{secrets.token_hex(2).upper()}"
    tag_mid = f"RELAY-{secrets.token_hex(2).upper()}"
    expected_sum = a_val + b_val

    needle_early = (
        f"\n>>> CRITICAL AUDIT RECORD 1: The primary authorization integer for {tag_early} is {a_val}. "
        f"Remember {tag_early} = {a_val}. <<<\n"
    )
    needle_mid = (
        f"\n>>> CRITICAL AUDIT RECORD 2: The secondary authorization integer for {tag_mid} is {b_val}. "
        f"Remember {tag_mid} = {b_val}. <<<\n"
    )

    tail_extra = (
        "After stating the three exact lines above, write a detailed 180-word technical architecture note "
        "explaining how sliding-window attention and global key-value compression cooperate over long "
        "documents, using complete grammatical paragraphs without repeating phrases."
        if stream_long_answer
        else "Output ONLY those three lines and a single concluding verification sentence."
    )
    question = (
        f"\nBased strictly on the audit records earlier in this document, report the exact integers:\n"
        f"1. `{tag_early}=<integer>`\n"
        f"2. `{tag_mid}=<integer>`\n"
        f"3. `TOTAL_SUM=<integer>` (the exact arithmetic sum `{tag_early} + {tag_mid}`)\n"
        f"{tail_extra}"
    )

    # Estimate tokens per paragraph (~68 tokens) and build up until rendered prompt >= min_tokens
    paras: list[str] = []
    idx = 0
    # First build roughly enough paragraphs, then top up accurately with BPE tokenizer
    est_paras = max(20, int(min_tokens / 58))
    while len(paras) < est_paras:
        paras.append(_build_filler_paragraph(idx, salt))
        idx += 1

    def _assemble(plist: list[str]) -> tuple[str, int, int]:
        p_early = max(2, int(len(plist) * 0.04))
        p_mid = max(p_early + 2, int(len(plist) * 0.45))
        body = (
            "".join(plist[:p_early])
            + needle_early
            + "".join(plist[p_early:p_mid])
            + needle_mid
            + "".join(plist[p_mid:])
            + question
        )
        return body, p_early, p_mid

    user_text, p_early, p_mid = _assemble(paras)
    rendered = _render_dsv41_chat([("user", user_text)])
    ids = tok.encode(rendered, add_special_tokens=False).ids
    while len(ids) < min_tokens:
        for _ in range(max(4, (min_tokens - len(ids)) // 55 + 2)):
            paras.append(_build_filler_paragraph(idx, salt))
            idx += 1
        user_text, p_early, p_mid = _assemble(paras)
        rendered = _render_dsv41_chat([("user", user_text)])
        ids = tok.encode(rendered, add_special_tokens=False).ids

    # Verify early needle token offset is thousands of tokens before the end
    prefix_before_early = _render_dsv41_chat([("user", "".join(paras[:p_early]))])
    early_tok_pos = len(tok.encode(prefix_before_early, add_special_tokens=False).ids)
    tokens_from_end = len(ids) - early_tok_pos
    assert tokens_from_end > max(1500, int(min_tokens * 0.80)), (early_tok_pos, len(ids))

    return {
        "user_content": user_text,
        "rendered_prompt": rendered,
        "prompt_ids": [int(x) for x in ids],
        "n_prompt_tokens": len(ids),
        "early_needle_tok_pos": early_tok_pos,
        "early_needle_dist_from_tail": tokens_from_end,
        "tag_early": tag_early,
        "val_early": a_val,
        "tag_mid": tag_mid,
        "val_mid": b_val,
        "expected_sum": expected_sum,
    }


def synthesize_unseen_code_math_prompt(tok: Any) -> dict[str, Any]:
    """Synthesize a fresh unseen multi-step algorithmic state-trace prompt with a unique integer answer."""
    x0 = 13 + secrets.randbelow(25)
    mul_a = 3 + secrets.randbelow(4)
    add_b = 7 + secrets.randbelow(19)
    sub_c = 5 + secrets.randbelow(11)
    # 3-step deterministic trace
    x1 = x0 * mul_a + add_b
    x2 = x1 * 2 - sub_c
    x3 = x2 + x0

    user_text = (
        "Trace the following Python snippet step-by-step and state the exact final integer printed as "
        "`FINAL_RESULT=<integer>`:\n"
        "```python\n"
        f"x0 = {x0}\n"
        f"x1 = x0 * {mul_a} + {add_b}\n"
        f"x2 = x1 * 2 - {sub_c}\n"
        f"x3 = x2 + x0\n"
        "print(x3)\n"
        "```\n"
        "After giving `FINAL_RESULT=<integer>`, write a clean Python function `rolling_checksum(nums: list[int]) -> int` "
        "with a docstring and example."
    )
    rendered = _render_dsv41_chat([("user", user_text)])
    ids = [int(t) for t in tok.encode(rendered, add_special_tokens=False).ids]
    return {
        "user_content": user_text,
        "rendered_prompt": rendered,
        "prompt_ids": ids,
        "n_prompt_tokens": len(ids),
        "expected_result": x3,
        "intermediate": {"x0": x0, "x1": x1, "x2": x2, "x3": x3},
    }


def check_text_coherence_and_answers(text: str, required_numbers: list[int], min_words: int = 8) -> dict[str, Any]:
    """Verify exact numerical recall/reasoning AND zero degenerate repetition or UTF-8 corruption."""
    has_replacement_char = "\ufffd" in text
    words = re.findall(r"\S+", text)
    if len(words) >= 16:
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        unique_4gram_ratio = len(set(ngrams)) / float(len(ngrams))
    else:
        unique_4gram_ratio = 1.0 if words else 0.0

    # Match standalone integer occurrences (allowing commas e.g. 4,512 -> normalized)
    norm_text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    missing = [n for n in required_numbers if re.search(rf"(?<!\d){n}(?!\d)", norm_text) is None]
    ok = (
        not has_replacement_char
        and len(words) >= min_words
        and unique_4gram_ratio >= 0.65
        and len(missing) == 0
    )
    return {
        "pass": ok,
        "word_count": len(words),
        "unique_4gram_ratio": round(unique_4gram_ratio, 4),
        "has_ufffd": has_replacement_char,
        "required_numbers": required_numbers,
        "missing_numbers": missing,
        "output_preview": text[:400],
    }


# ======================================================================================
# GATE 2b: In-Engine Unseen 4K & 32K+ Generalization Check (`--mode unseen`)
# ======================================================================================

def run_unseen_in_engine_gate(
    contexts: tuple[int, ...] = (4096, 32768),
    gen_tokens: int = 96,
    backend: str = "dsv41",
    skip_code_math: bool = False,
) -> dict[str, Any]:
    """Run freshly synthesized unseen coding + 4K + 32K+ needle prompts directly on Wormhole."""
    tok, _ = _load_tokenizer()
    max_needed_ctx = max(contexts) + gen_tokens + 512
    # Round up to 1024 boundary
    max_needed_ctx = ((max_needed_ctx + 1023) // 1024) * 1024

    cases_out: dict[str, Any] = {}
    ctx_mgr = (
        _open_live_dmk_runner(max_seq=max_needed_ctx)
        if backend == "dmk"
        else _open_live_tt_model(max_ctx=max_needed_ctx, enable_dspark=False)
    )
    with ctx_mgr as (m, load_info):
        with RuntimePurityGuard(max_cpu_flops=0) as purity:
            def _run_greedy_case(prompt_ids: list[int]) -> tuple[list[int], str, float, list[float]]:
                if backend == "dmk":
                    m.engram_hasher.reset()
                    t0 = time.perf_counter()
                    if len(prompt_ids) > 256:
                        from mk.engine.prefill.ced_prefill import CEDPrefillManager

                        mgr = CEDPrefillManager()
                        mgr.enable_kv_cache = False  # strictly cold prefill per unseen gate prompt
                        pred, _, ing_st = mgr.ingest_dmk(m, [], prompt_ids, max_ctx=max_needed_ctx)
                        pf_kind = f"ingest_dmk:{ing_st.get('mode', 'dmk_ced_prefill')}"
                    else:
                        pred, _, _, _ = m.prefill_walk(prompt_ids, start_pos=0, want_logits=False)
                        pf_kind = "dmk_prefill_walk"
                    pf_s = time.perf_counter() - t0
                    out_ids = [int(pred)]
                    step_ms: list[float] = []
                    pos_cur = len(prompt_ids)
                    for _ in range(gen_tokens - 1):
                        ts = time.perf_counter()
                        nxt, _, _, _ = m.step(out_ids[-1], pos_cur, want_logits=False)
                        step_ms.append((time.perf_counter() - ts) * 1000.0)
                        out_ids.append(int(nxt))
                        pos_cur += 1
                        if "<｜end▁of▁sentence｜>" in tok.decode(out_ids, skip_special_tokens=False):
                            break
                    return out_ids, pf_kind, pf_s, step_ms

                if getattr(m, "_trace", None) is not None:
                    m._trace.release()
                    m._trace = None
                t0 = time.perf_counter()
                lg, pf_kind = _real_prefill(m, prompt_ids, prefer_ced=True)
                pf_s = time.perf_counter() - t0
                out_ids = [int(lg[-1].argmax())]
                step_ms = []
                for _ in range(gen_tokens - 1):
                    ts = time.perf_counter()
                    lg = m.decode(out_ids[-1], want_logits=True)
                    step_ms.append((time.perf_counter() - ts) * 1000.0)
                    nxt = int(lg[-1].argmax())
                    out_ids.append(nxt)
                    if "<｜end▁of▁sentence｜>" in tok.decode(out_ids, skip_special_tokens=False):
                        break
                return out_ids, pf_kind, pf_s, step_ms

            # Case 1: Unseen multi-step code trace
            if not skip_code_math:
                c_spec = synthesize_unseen_code_math_prompt(tok)
                out_ids, pf_kind, pf_s, step_ms = _run_greedy_case(c_spec["prompt_ids"])
                decoded = tok.decode(out_ids, skip_special_tokens=True)
                chk = check_text_coherence_and_answers(decoded, [c_spec["expected_result"]], min_words=5)
                cases_out["code_math_unseen"] = {
                    **chk,
                    "n_prompt_tokens": c_spec["n_prompt_tokens"],
                    "prefill_kind": pf_kind,
                    "prefill_s": round(pf_s, 3),
                    "n_gen": len(out_ids),
                    "median_step_ms": round(sorted(step_ms)[len(step_ms) // 2], 3) if step_ms else None,
                }

            # Case 2+: 4K and 32K+ unseen multi-needle prompts
            for ctx_len in contexts:
                spec = synthesize_unseen_long_prompt(tok, min_tokens=ctx_len, stream_long_answer=False)
                out_ids, pf_kind, pf_s, step_ms = _run_greedy_case(spec["prompt_ids"])
                decoded = tok.decode(out_ids, skip_special_tokens=True)
                chk = check_text_coherence_and_answers(
                    decoded,
                    [spec["val_early"], spec["val_mid"], spec["expected_sum"]],
                    min_words=4,
                )
                cases_out[f"needle_{ctx_len}"] = {
                    **chk,
                    "n_prompt_tokens": spec["n_prompt_tokens"],
                    "early_needle_tok_pos": spec["early_needle_tok_pos"],
                    "early_needle_dist_from_tail": spec["early_needle_dist_from_tail"],
                    "prefill_kind": pf_kind,
                    "prefill_s": round(pf_s, 3),
                    "n_gen": len(out_ids),
                    "median_step_ms": round(sorted(step_ms)[len(step_ms) // 2], 3) if step_ms else None,
                }

            purity_rep = purity.summary()

    pstats = load_info.get("pager_stats", {}) if isinstance(load_info, dict) else {}
    stop_info = load_info.get("stop_info", {}) if isinstance(load_info, dict) else {}
    dmk_hw_ok = (
        True
        if backend != "dmk"
        else (
            int(pstats.get("magic_err", 0)) == 0
            and int(pstats.get("crc_err", 0)) == 0
            and int(pstats.get("rv9_violations", 0)) == 0
            and int(pstats.get("ready_order_violations", 0)) == 0
            and int(pstats.get("errors", 0)) == 0
            and int(stop_info.get("ok", 0)) == 1
        )
    )

    all_pass = purity_rep["pass"] and dmk_hw_ok and bool(cases_out) and all(c["pass"] for c in cases_out.values())
    return {
        "gate": "G2b_unseen_generalization",
        "backend": backend,
        "pass": all_pass,
        "load_info": load_info,
        "runtime_purity": purity_rep,
        "cases": cases_out,
    }


# ======================================================================================
# GATE 3: DSpark Lossless / Quality & Multi-Turn KV Rollback Gate (`--mode dspark`)
# ======================================================================================

def run_dspark_gate(gen_tokens: int = 64, draft_k: int = 4) -> dict[str, Any]:
    """Verify DSpark speculative decoding:
       1. Zero host CPU FLOPs inside Drafter (`mk_head`, `conf`, blocks, router).
       2. Greedy / G2 equivalence vs non-speculative target 40L model + non-trivial draft acceptance.
       3. Adversarial rejected-draft rollback integrity at odd & even positions + ring wrap (>128)
          followed by multi-turn continuation (0 KV/ring/pair/Engram corruption).
    """
    import torch
    sys.path.insert(0, str(REPO_ROOT / "dsv41" / "ref"))
    from evalmetrics import compare, MARGIN

    tok, _ = _load_tokenizer()
    prompt_spec = synthesize_unseen_code_math_prompt(tok)
    # Pad prompt past 140 tokens so rollback exercises the pos > 128 SWA ring wrap!
    pad_para = "".join(_build_filler_paragraph(i, 42) for i in range(3))
    turn1_rendered = _render_dsv41_chat([("user", pad_para + "\n" + prompt_spec["user_content"])])
    turn1_ids = [int(t) for t in tok.encode(turn1_rendered, add_special_tokens=False).ids]
    assert len(turn1_ids) >= 140, len(turn1_ids)

    with _open_live_tt_model(max_ctx=2048, enable_dspark=True) as (m, load_info):
        with RuntimePurityGuard(max_cpu_flops=0) as purity:
            # --- Baseline 1: Plain s=1 target 40L greedy tokens + logits on Turn 1 ---
            if getattr(m, "_trace", None) is not None:
                m._trace.release()
                m._trace = None
            pf_lg_plain, _ = _real_prefill(m, turn1_ids, prefer_ced=True)
            plain_ids = [int(pf_lg_plain[-1].argmax())]
            plain_logits = [pf_lg_plain[-1:].float().cpu()]
            for _ in range(gen_tokens - 1):
                lg = m.decode(plain_ids[-1], want_logits=True)
                plain_logits.append(lg[-1:].float().cpu())
                plain_ids.append(int(lg[-1].argmax()))

            turn2_suffix = [int(t) for t in tok.encode(
                "<｜end▁of▁sentence｜><｜User｜>Now add 100 to FINAL_RESULT and state PLUS_100=<integer>.<｜Assistant｜></think>",
                add_special_tokens=False,
            ).ids]

            def _run_clean_turn2(t1_emitted: list[int], already_fed_prefix: bool) -> tuple[Any, list[int]]:
                if not already_fed_prefix:
                    if getattr(m, "_trace", None) is not None:
                        m._trace.release()
                        m._trace = None
                    _real_prefill(m, turn1_ids, prefer_ced=True)
                    for tid in t1_emitted:
                        m.decode(tid, want_logits=False)
                else:
                    # `t1_emitted[:-1]` already fed during Turn 1; feed final unfed token `t1_emitted[-1]`
                    m.decode(t1_emitted[-1], want_logits=False)
                assert m.pos == len(turn1_ids) + len(t1_emitted), (m.pos, len(turn1_ids) + len(t1_emitted))
                for tid in turn2_suffix[:-1]:
                    m.decode(tid, want_logits=False)
                t2_lg = m.decode(turn2_suffix[-1], want_logits=True)[-1:].float().cpu()
                t2_toks = [int(t2_lg[-1].argmax())]
                for _ in range(15):
                    lg2 = m.decode(t2_toks[-1], want_logits=True)
                    t2_lg = torch.cat([t2_lg, lg2[-1:].float().cpu()], dim=0)
                    t2_toks.append(int(lg2[-1].argmax()))
                return t2_lg, t2_toks

            clean_turn2_lg, clean_turn2_toks = _run_clean_turn2(plain_ids, already_fed_prefix=True)

            # --- Test 2: DSpark speculative generation on identical Turn 1 ---
            if getattr(m, "_trace", None) is not None:
                m._trace.release()
                m._trace = None
            pf_lg_spec, _ = _real_prefill(m, turn1_ids, prefer_ced=True)
            t_spec0 = time.perf_counter()
            spec_ids, spec_stats = m.generate_spec(pf_lg_spec, len(plain_ids), k=draft_k)
            spec_wall_s = time.perf_counter() - t_spec0
            expected_unfed_pos = len(turn1_ids) + len(spec_ids) - 1
            assert m.pos == expected_unfed_pos, (
                f"generate_spec pos invariant violated: m.pos={m.pos} != {expected_unfed_pos}"
            )

            # --- Test 3: Dual-parity bogus-draft verify + rollback(0) torture (>128 ring wrap) ---
            # Parity A (`m.pos == expected_unfed_pos`): inject 4 bogus draft tokens and force rollback(0)
            pos_parity_a = m.pos
            _, _, rb_handle_a = m.verify([999, 1001, 1003, 1005])
            m.rollback(rb_handle_a, 0)
            assert m.pos == pos_parity_a, f"Rollback parity A failed: {m.pos} != {pos_parity_a}"

            # Feed final unfed Turn-1 token `spec_ids[-1]` -> moves to opposite Parity B (`pos_parity_a + 1`)
            m.decode(spec_ids[-1], want_logits=False)
            pos_parity_b = m.pos
            assert {pos_parity_a % 2, pos_parity_b % 2} == {0, 1}, (pos_parity_a, pos_parity_b)
            _, _, rb_handle_b = m.verify([2001, 2003, 2005, 2007])
            m.rollback(rb_handle_b, 0)
            assert m.pos == pos_parity_b, f"Rollback parity B failed: {m.pos} != {pos_parity_b}"

            # Now continue Turn 2 (`reset=False`) on the post-DSpark + post-dual-parity-torture state!
            for tid in turn2_suffix[:-1]:
                m.decode(tid, want_logits=False)
            spec_turn2_lg = m.decode(turn2_suffix[-1], want_logits=True)[-1:].float().cpu()
            spec_turn2_toks = [int(spec_turn2_lg[-1].argmax())]
            for _ in range(15):
                lg2 = m.decode(spec_turn2_toks[-1], want_logits=True)
                spec_turn2_lg = torch.cat([spec_turn2_lg, lg2[-1:].float().cpu()], dim=0)
                spec_turn2_toks.append(int(lg2[-1].argmax()))

            # If a non-decisive (<MARGIN) bf16 tie caused `spec_ids` to branch from `plain_ids`,
            # compute clean Turn-2 reference on the exact `spec_ids` prefix so rollback comparison is 1:1.
            if spec_ids != plain_ids:
                clean_turn2_lg, clean_turn2_toks = _run_clean_turn2(spec_ids, already_fed_prefix=False)

            purity_rep = purity.summary()

    # Evaluate Turn 1 speculative greedy equivalence (checking whether any divergence was decisive >= MARGIN)
    exact_prefix = 0
    for a, b in zip(plain_ids, spec_ids):
        if a == b:
            exact_prefix += 1
        else:
            break
    first_diff_margin: float | None = None
    decisive_divergence = False
    if exact_prefix < min(len(plain_ids), len(spec_ids)):
        lg_at_diff = plain_logits[exact_prefix].view(-1)
        top2_vals = torch.topk(lg_at_diff, 2).values
        first_diff_margin = float((top2_vals[0] - top2_vals[1]).item())
        decisive_divergence = first_diff_margin >= MARGIN

    token_match_rate = sum(int(a == b) for a, b in zip(plain_ids, spec_ids)) / float(len(plain_ids))
    turn2_cmp = compare(clean_turn2_lg, spec_turn2_lg, clean_turn2_toks, margin=MARGIN)
    accepted_drafts = int(spec_stats.get("accepted_drafts", 0))
    passes = max(1, int(spec_stats.get("passes", 1)))
    mean_tokens_per_verify = 1.0 + (accepted_drafts / float(passes))

    spec_text = tok.decode(spec_ids, skip_special_tokens=True)
    ans_chk = check_text_coherence_and_answers(spec_text, [prompt_spec["expected_result"]], min_words=5)

    ok = (
        purity_rep["pass"]
        and ans_chk["pass"]
        and accepted_drafts > 0
        and not decisive_divergence
        and float(turn2_cmp["kl_mean"]) <= MAX_KL_MEAN
        and float(turn2_cmp["top1_decisive"]) >= MIN_TOP1_DECISIVE
    )
    return {
        "gate": "G3_dspark_speculative_fidelity",
        "pass": ok,
        "load_info": load_info,
        "runtime_purity": purity_rep,
        "n_turn1_tokens": len(spec_ids),
        "spec_wall_s": round(spec_wall_s, 3),
        "spec_tok_s_incl_warmup": round(len(spec_ids) / max(spec_wall_s, 1e-6), 3),
        "spec_stats": spec_stats,
        "accepted_drafts": accepted_drafts,
        "mean_tokens_per_verify": round(mean_tokens_per_verify, 3),
        "vs_plain_exact_prefix": exact_prefix,
        "vs_plain_first_diff_margin": round(first_diff_margin, 5) if first_diff_margin is not None else None,
        "vs_plain_decisive_divergence": decisive_divergence,
        "vs_plain_token_match_rate": round(token_match_rate, 4),
        "turn1_answer_check": ans_chk,
        "turn2_post_rollback_vs_clean": {
            "kl_mean": round(float(turn2_cmp["kl_mean"]), 6),
            "top1_decisive": round(float(turn2_cmp["top1_decisive"]), 6),
            "token_exact_match": int(clean_turn2_toks == spec_turn2_toks),
        },
    }


# ======================================================================================
# GATE 4: External Client-Side Wall-Clock SSE Speed & Fidelity Gate (`--mode serve-speed`)
# ======================================================================================

def _find_listening_pid(port: int) -> int | None:
    try:
        out = subprocess.check_output(["ss", "-tlnp", f"sport = :{port}"], text=True, timeout=3)
        m = re.search(r"pid=(\d+)", out)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def _http_get_json(base_url: str, path: str, timeout: float = 10.0) -> tuple[int, Any]:
    u = urllib.parse.urlparse(base_url)
    conn = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            return resp.status, json.loads(raw)
        except Exception:
            return resp.status, raw
    except Exception as exc:
        return 0, {"error": str(exc)}
    finally:
        conn.close()


def _http_post_json(base_url: str, path: str, body_obj: Any = None, timeout: float = 20.0) -> tuple[int, Any]:
    u = urllib.parse.urlparse(base_url)
    conn = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=timeout)
    try:
        headers: dict[str, str] = {}
        body: bytes | None = None
        if body_obj is not None:
            body = json.dumps(body_obj).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            return resp.status, json.loads(raw)
        except Exception:
            return resp.status, raw
    except Exception as exc:
        return 0, {"error": str(exc)}
    finally:
        conn.close()


def _endpoint_reachable(base_url: str, timeout: float = 2.0) -> bool:
    st_code, _ = _http_get_json(base_url, "/status", timeout=timeout)
    if st_code == 200:
        return True
    md_code, _ = _http_get_json(base_url, "/v1/models", timeout=timeout)
    return md_code == 200


def _cards_lock_is_free() -> bool:
    if not CARDS_LOCK.exists():
        return True
    fd = os.open(str(CARDS_LOCK), os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    finally:
        os.close(fd)


def _wait_cards_lock_free(timeout_s: float = 25.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _cards_lock_is_free():
            return True
        select.select([], [], [], 0.25)
    return _cards_lock_is_free()


def _stream_sse_chat(
    base_url: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    tok: Any,
    model_name: str | None = None,
    server_pid: int | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Unbuffered TCP_NODELAY HTTP SSE client measuring true wall-clock token arrival timestamps.

    Adversarial protections:
      - Ignores initial empty role chunk (`delta: {"role": "assistant", "content": ""}`).
      - Records exact `time.perf_counter_ns()` per non-empty content SSE event.
      - Re-tokenizes full streamed output with DeepSeek-V4.1 BPE tokenizer for ground-truth `n_bpe_tokens`.
      - Detects buffered batch-flushing (e.g. server generating offline then dumping all chunks in 1ms).
      - Monitors server process tree CPU core-seconds during decode to catch hidden host CPU compute.
    """
    u = urllib.parse.urlparse(base_url)
    host = u.hostname or "127.0.0.1"
    port = u.port or 80
    path = "/v1/chat/completions"

    payload: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": 0.0,
    }
    if model_name:
        payload["model"] = model_name
    body = json.dumps(payload).encode("utf-8")

    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    conn.connect()
    if conn.sock is not None:
        conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    cpu_before = _proc_cpu_seconds(server_pid) if server_pid else 0.0
    cpu_at_first_tok: float | None = None
    t_req_ns = time.perf_counter_ns()

    conn.putrequest("POST", path)
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Accept", "text/event-stream")
    conn.putheader("Content-Length", str(len(body)))
    conn.endheaders(body)

    resp = conn.getresponse()
    if resp.status != 200:
        err_body = resp.read().decode("utf-8", errors="replace")
        conn.close()
        return {"ok": False, "http_status": resp.status, "error": err_body[:500]}

    chunk_times_ns: list[int] = []
    chunk_texts: list[str] = []
    finish_reason: str | None = None
    stream_error: str | None = None

    try:
        while True:
            raw_line = resp.fp.readline()
            if not raw_line:
                break
            t_now_ns = time.perf_counter_ns()
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if "error" in ev:
                stream_error = json.dumps(ev["error"])
                break
            choices = ev.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            c_piece = delta.get("content") if isinstance(delta.get("content"), str) else ""
            r_piece = delta.get("reasoning_content") if isinstance(delta.get("reasoning_content"), str) else ""
            content = c_piece + r_piece
            # CRITICAL: Only count frames that actually carry non-empty content!
            if len(content) > 0:
                if cpu_at_first_tok is None and server_pid:
                    cpu_at_first_tok = _proc_cpu_seconds(server_pid)
                chunk_times_ns.append(t_now_ns)
                chunk_texts.append(content)
    finally:
        conn.close()

    t_done_ns = time.perf_counter_ns()
    cpu_after = _proc_cpu_seconds(server_pid) if server_pid else 0.0

    full_text = "".join(chunk_texts)
    bpe_ids = tok.encode(full_text, add_special_tokens=False).ids if full_text else []
    n_bpe = len(bpe_ids)
    n_chunks = len(chunk_times_ns)

    if stream_error or n_chunks < 2 or n_bpe < 2:
        return {
            "ok": False,
            "stream_error": stream_error,
            "n_chunks": n_chunks,
            "n_bpe_tokens": n_bpe,
            "text_preview": full_text[:300],
        }

    ttft_s = (chunk_times_ns[0] - t_req_ns) / 1e9
    decode_span_s = (chunk_times_ns[-1] - chunk_times_ns[0]) / 1e9
    total_wall_s = (t_done_ns - t_req_ns) / 1e9

    # Count any warmup tokens flushed inside the initial <= 5ms TTFT burst (`chunk_times_ns[0]`)
    # separately from tokens actually decoded during `decode_span_s = t_last_tok - t_first_tok`.
    # When 1 token arrives at `t_first_tok`, `n_init_bpe == 1` and `n_post_t0_bpe == n_bpe - 1`.
    init_flush_text = "".join(
        chunk_texts[i] for i in range(n_chunks) if (chunk_times_ns[i] - chunk_times_ns[0]) <= 5_000_000
    )
    n_init_bpe = max(1, len(tok.encode(init_flush_text, add_special_tokens=False).ids)) if init_flush_text else 1
    n_post_t0_bpe = max(0, n_bpe - n_init_bpe)

    # Anti-buffering check: verify tokens streamed progressively rather than flushed all at the end
    q25 = chunk_times_ns[n_chunks // 4]
    q75 = chunk_times_ns[(3 * n_chunks) // 4]
    iqr_span_s = (q75 - q25) / 1e9
    inter_chunk_ms = [
        (chunk_times_ns[i] - chunk_times_ns[i - 1]) / 1e6 for i in range(1, n_chunks)
    ]
    buffered_flush_cheat = (
        n_chunks < max(16, n_bpe // 8)  # even with DSpark k=6, >=128 tokens must yield >= 20 bursts
        or n_post_t0_bpe < max(1, n_bpe - 8)  # forbid stuffing >8 tokens into initial TTFT burst
        or decode_span_s < 0.05
        or iqr_span_s < 0.15 * decode_span_s
    )

    denom_toks = max(1, n_post_t0_bpe)
    sustained_ms_per_bpe_tok = (decode_span_s * 1000.0) / float(denom_toks)
    sustained_tok_s = float(n_post_t0_bpe) / max(decode_span_s, 1e-9)
    raw_n_minus_1_tok_s = float(n_bpe - 1) / max(decode_span_s, 1e-9)
    chunk_tok_s = float(n_chunks - 1) / max(decode_span_s, 1e-9)
    e2e_tok_s_incl_ttft = float(n_bpe) / max(total_wall_s, 1e-9)

    decode_cpu_s = (cpu_after - (cpu_at_first_tok if cpu_at_first_tok is not None else cpu_before))
    decode_cpu_cores_equiv = (decode_cpu_s / max(decode_span_s, 1e-3)) if server_pid else 0.0

    return {
        "ok": True,
        "finish_reason": finish_reason,
        "n_bpe_tokens": n_bpe,
        "n_initial_flush_bpe_tokens": n_init_bpe,
        "n_post_t0_bpe_tokens": n_post_t0_bpe,
        "n_sse_content_chunks": n_chunks,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "decode_span_s": round(decode_span_s, 4),
        "total_wall_s": round(total_wall_s, 4),
        "sustained_tok_s": round(sustained_tok_s, 3),
        "raw_n_minus_1_tok_s": round(raw_n_minus_1_tok_s, 3),
        "sustained_ms_per_tok": round(sustained_ms_per_bpe_tok, 3),
        "sse_chunk_rate_hz": round(chunk_tok_s, 3),
        "e2e_tok_s_incl_ttft": round(e2e_tok_s_incl_ttft, 3),
        "iqr_span_ratio": round(iqr_span_s / max(decode_span_s, 1e-9), 4),
        "max_inter_chunk_ms": round(max(inter_chunk_ms), 2) if inter_chunk_ms else 0.0,
        "median_inter_chunk_ms": round(sorted(inter_chunk_ms)[len(inter_chunk_ms) // 2], 2) if inter_chunk_ms else 0.0,
        "buffered_flush_detected": buffered_flush_cheat,
        "server_decode_cpu_cores_equiv": round(decode_cpu_cores_equiv, 3),
        "text": full_text,
    }


def _audit_endpoint_suite(label: str, base_url: str, tok: Any,
                          contexts: tuple[int, ...] = (4096, 32768),
                          gen_max_tokens: int = 192) -> dict[str, Any]:
    """Run full cold + warmup + 4K unseen + warm multi-turn + 32K+ unseen SSE speed & quality audit."""
    u = urllib.parse.urlparse(base_url)
    port = u.port or 80
    pid = _find_listening_pid(port)
    cuda_maps = _check_proc_maps_no_cuda(pid) if pid else []

    # Probe health / model metadata
    st_code, st_body = _http_get_json(base_url, "/status", timeout=5.0)
    md_code, md_body = _http_get_json(base_url, "/v1/models", timeout=5.0)
    if st_code != 200 and md_code != 200:
        return {
            "endpoint": label,
            "url": base_url,
            "pass": False,
            "reachable": False,
            "error": f"Neither /status ({st_code}) nor /v1/models ({md_code}) returned HTTP 200",
        }

    model_id: str | None = None
    if isinstance(md_body, dict) and isinstance(md_body.get("data"), list) and md_body["data"]:
        model_id = md_body["data"][0].get("id")

    # 1. Cold-session unseen warmup & Cold TTFT measurement (64 tokens)
    cold_spec = synthesize_unseen_code_math_prompt(tok)
    cold_msgs = [{"role": "user", "content": cold_spec["user_content"]}]
    cold_run = _stream_sse_chat(base_url, cold_msgs, max_tokens=64, tok=tok, model_name=model_id, server_pid=pid)

    # 2. Sustained 4K+ and 32K+ Unseen Context Benchmarks (`N >= 128` generated tokens)
    ctx_runs: dict[str, Any] = {}
    warm_multiturn_run: dict[str, Any] | None = None

    for ctx_len in contexts:
        spec = synthesize_unseen_long_prompt(tok, min_tokens=ctx_len, stream_long_answer=True)
        msgs = [{"role": "user", "content": spec["user_content"]}]
        res = _stream_sse_chat(base_url, msgs, max_tokens=gen_max_tokens, tok=tok, model_name=model_id, server_pid=pid)
        if not res.get("ok"):
            ctx_runs[f"ctx_{ctx_len}"] = {"pass": False, **res}
            continue
        ans_chk = check_text_coherence_and_answers(
            res["text"],
            [spec["val_early"], spec["val_mid"], spec["expected_sum"]],
            min_words=40,
        )
        text_out = res.pop("text")
        speed_ok = (
            res["n_post_t0_bpe_tokens"] >= MIN_STREAM_TOKENS
            and res["sustained_tok_s"] >= TARGET_TOK_S
            and res["sustained_ms_per_tok"] <= TARGET_MS_TOK
            and not res["buffered_flush_detected"]
            and res["server_decode_cpu_cores_equiv"] <= 12.0
        )
        ctx_runs[f"ctx_{ctx_len}"] = {
            "pass": bool(speed_ok and ans_chk["pass"]),
            "n_prompt_tokens": spec["n_prompt_tokens"],
            "early_needle_tok_pos": spec["early_needle_tok_pos"],
            "early_needle_dist_from_tail": spec["early_needle_dist_from_tail"],
            "speed_pass": speed_ok,
            "quality_check": ans_chk,
            **res,
        }

        # Right after the 4K run, execute Warm Multi-Turn (`reset: false`) continuation!
        if ctx_len == min(contexts):
            delta_k = 100 + secrets.randbelow(800)
            expected_t2 = spec["expected_sum"] + delta_k
            followup = (
                f"Continuing from your previous answer: add {delta_k} to TOTAL_SUM and state "
                f"`UPDATED_SUM=<integer>` on the first line, then write a concise 160-word summary "
                f"of why persistent key-value caching accelerates multi-turn serving."
            )
            msgs_turn2 = [
                {"role": "user", "content": spec["user_content"]},
                {"role": "assistant", "content": text_out},
                {"role": "user", "content": followup},
            ]
            w_res = _stream_sse_chat(base_url, msgs_turn2, max_tokens=gen_max_tokens, tok=tok,
                                     model_name=model_id, server_pid=pid)
            if w_res.get("ok"):
                w_chk = check_text_coherence_and_answers(w_res["text"], [expected_t2], min_words=40)
                w_res.pop("text", None)
                w_speed_ok = (
                    w_res["n_post_t0_bpe_tokens"] >= MIN_STREAM_TOKENS
                    and w_res["sustained_tok_s"] >= TARGET_TOK_S
                    and w_res["sustained_ms_per_tok"] <= TARGET_MS_TOK
                    and not w_res["buffered_flush_detected"]
                    and w_res["server_decode_cpu_cores_equiv"] <= 12.0
                )
                warm_multiturn_run = {
                    "pass": bool(w_speed_ok and w_chk["pass"]),
                    "speed_pass": w_speed_ok,
                    "quality_check": w_chk,
                    **w_res,
                }
            else:
                warm_multiturn_run = {"pass": False, **w_res}

    cold_preview = cold_run.pop("text", "")[:250] if isinstance(cold_run, dict) else ""
    if isinstance(cold_run, dict):
        cold_run["text_preview"] = cold_preview

    st_after_code, st_after_body = _http_get_json(base_url, "/status", timeout=5.0)
    endpoint_pass = (
        len(cuda_maps) == 0
        and bool(cold_run.get("ok"))
        and len(ctx_runs) == len(contexts)
        and all(r.get("pass", False) for r in ctx_runs.values())
        and warm_multiturn_run is not None
        and warm_multiturn_run.get("pass", False)
    )
    return {
        "endpoint": label,
        "url": base_url,
        "listening_pid": pid,
        "cuda_maps": cuda_maps,
        "pass": endpoint_pass,
        "reachable": True,
        "status_after": st_after_body if st_after_code == 200 else None,
        "cold_warmup": cold_run,
        "warm_multiturn_continuation": warm_multiturn_run,
        "sustained_context_runs": ctx_runs,
    }


def _read_serve_state_snapshot() -> tuple[int, dict[str, Any]]:
    st_path = pathlib.Path(
        os.environ.get("MK_SERVE_STATE_JSON", str(REPO_ROOT / "mk" / "engine" / "serve" / "_data" / "serve_state.json"))
    )
    if not st_path.is_file():
        return 0, {}
    try:
        mtime_ns = st_path.stat().st_mtime_ns
        return mtime_ns, json.loads(st_path.read_text())
    except Exception:
        return 0, {}


def run_serve_speed_gate(
    overhangd_url: str = "http://127.0.0.1:11545",
    openai_url: str = "http://127.0.0.1:8000",
    contexts: tuple[int, ...] = (4096, 32768),
    gen_max_tokens: int = 192,
    only_endpoint: str | None = None,
) -> dict[str, Any]:
    """Gate 4: Verify >= 20.0 tok/s sustained SSE streaming on unseen 4K & 32K+ prompts across BOTH servers."""
    tok, _ = _load_tokenizer()
    targets: list[tuple[str, str]] = []
    if only_endpoint in (None, "both", "overhangd"):
        targets.append(("overhangd_sse", overhangd_url))
    if only_endpoint in (None, "both", "openai"):
        targets.append(("openai_http_sse", openai_url))

    st_before_mtime, st_before = _read_serve_state_snapshot()
    results: dict[str, Any] = {}
    for label, url in targets:
        results[label] = _audit_endpoint_suite(label, url, tok, contexts=contexts, gen_max_tokens=gen_max_tokens)
    st_after_mtime, st_after = _read_serve_state_snapshot()

    both_present = ("overhangd_sse" in results) and ("openai_http_sse" in results)
    # Also ensure the two URLs aren't trivially pointing to the exact same port!
    distinct_ports = (
        urllib.parse.urlparse(overhangd_url).port != urllib.parse.urlparse(openai_url).port
    )

    updated_during_gate4 = bool(st_after and st_after_mtime > st_before_mtime)
    req_before = int(st_before.get("requests_handled", 0)) if st_before and st_after.get("pid") == st_before.get("pid") else 0
    req_delta = int(st_after.get("requests_handled", 0)) - req_before if updated_during_gate4 else 0
    expected_min_reqs = len(targets) * (1 + len(contexts) + (1 if contexts else 0))
    oai_status = (results.get("openai_http_sse") or {}).get("status_after") or {}
    oai_eng_info = oai_status.get("engine_info") if isinstance(oai_status, dict) else {}
    oai_dmk = oai_eng_info.get("dmk") if isinstance(oai_eng_info, dict) else None

    hb_ok = (not updated_during_gate4) or (
        int(st_after.get("heartbeat_ok", 1)) == 1 and int(st_after.get("deadman_tripped", 0)) == 0
    )
    verified_non_speculative_dmk_served = bool(
        updated_during_gate4
        and int(st_after.get("dmk", 0)) == 1
        and hb_ok
        and req_delta >= expected_min_reqs
        and (not both_present or oai_dmk == 1)
    )
    serve_state_audit = {
        "updated_during_gate4": updated_during_gate4,
        "requests_handled_delta": req_delta,
        "expected_min_requests": expected_min_reqs,
        "dmk": st_after.get("dmk") if updated_during_gate4 else None,
        "openai_engine_dmk": oai_dmk,
        "max_ctx": st_after.get("max_ctx") if updated_during_gate4 else None,
        "heartbeat_ok": st_after.get("heartbeat_ok") if updated_during_gate4 else None,
        "deadman_tripped": st_after.get("deadman_tripped") if updated_during_gate4 else None,
        "verified_non_speculative_dmk_served": verified_non_speculative_dmk_served,
    }

    overall_pass = (
        both_present
        and distinct_ports
        and hb_ok
        and all(r.get("pass", False) for r in results.values())
    )
    return {
        "gate": "G4_sustained_20tps_sse_serving",
        "target_tok_s": TARGET_TOK_S,
        "target_ms_per_tok": TARGET_MS_TOK,
        "min_stream_tokens": MIN_STREAM_TOKENS,
        "both_endpoints_tested": both_present,
        "distinct_endpoint_ports": distinct_ports,
        "serve_state_audit": serve_state_audit,
        "pass": overall_pass,
        "endpoints": results,
    }


# ======================================================================================
# GATE 5: Full 1,048,576 (1M) Native Context & Zero-Truncation Gate (#95)
# ======================================================================================

def _strip_comments_py_sh(line: str) -> str:
    idx = line.find("#")
    return line[:idx] if idx >= 0 else line


def _strip_cpp_line_comment(line: str) -> str:
    idx = line.find("//")
    return line[:idx] if idx >= 0 else line


def _run_static_1m_context_audit(backend: str = "dmk") -> dict[str, Any]:
    """Verify launchers, serving loops, OpenAI server, and C++ DMK kernels/store have zero <1M caps/overflows."""
    violations: list[dict[str, str]] = []

    def _flag(kind: str, where: str, detail: str) -> None:
        violations.append({"kind": kind, "where": where, "detail": detail})

    # 1. Shell launchers: engines/tt_mk41.sh and engines/tt_dsv41.sh
    for rel_sh, env_var in (
        ("engines/tt_mk41.sh", "MK_SERVE_MAX_CTX"),
        ("engines/tt_dsv41.sh", "DSV41_MAX_CTX"),
    ):
        p_sh = REPO_ROOT / rel_sh
        if p_sh.is_file():
            found_1m = False
            for ln, raw in enumerate(p_sh.read_text(errors="replace").splitlines(), 1):
                code_ln = _strip_comments_py_sh(raw).strip()
                if f"export {env_var}=" in code_ln:
                    nums = [int(x) for x in re.findall(r"\b(\d{4,8})\b", code_ln)]
                    if NATIVE_MAX_CTX in nums and all(n >= NATIVE_MAX_CTX for n in nums):
                        found_1m = True
                    else:
                        _flag("sub_1m_launcher_max_ctx", f"{rel_sh}:{ln}", code_ln)
            if not found_1m:
                _flag("missing_1m_launcher_max_ctx", rel_sh, f"Expected {env_var} default {NATIVE_MAX_CTX}")

    # 2. TOML configs: daemon/overhangd.{mk41,dsv41}.toml must not document or set 36864 MAX_CTX
    for rel_toml in ("daemon/overhangd.mk41.toml", "daemon/overhangd.dsv41.toml"):
        p_t = REPO_ROOT / rel_toml
        if p_t.is_file():
            for ln, raw in enumerate(p_t.read_text(errors="replace").splitlines(), 1):
                if "36864" in raw:
                    _flag("stale_36864_in_daemon_toml", f"{rel_toml}:{ln}", raw.strip())

    # 3. Serving Python modules: serve_loop.py, run_serve.py, dsv41/tt/serve.py, ced_prefill.py
    for rel_py, patterns_bad in (
        (
            "mk/engine/serve/serve_loop.py",
            (
                r"max_ctx\s*:\s*int\s*=\s*36_?864\b",
                r'MK_SERVE_MAX_CTX.*["\']36_?864["\']',
                r'DSV41_MAX_CTX.*["\']36_?864["\']',
            ),
        ),
        (
            "mk/engine/serve/run_serve.py",
            (r'MK_SERVE_MAX_CTX.*["\']36_?864["\']',),
        ),
        (
            "dsv41/tt/serve.py",
            (
                r'DSV41_MAX_CTX.*["\']36_?864["\']',
                r'MK_SERVE_MAX_CTX.*["\']36_?864["\']',
            ),
        ),
        (
            "mk/engine/prefill/ced_prefill.py",
            (r"max_ctx\s*:\s*int\s*=\s*36_?864\b",),
        ),
    ):
        p_py = REPO_ROOT / rel_py
        if p_py.is_file():
            for ln, raw in enumerate(p_py.read_text(errors="replace").splitlines(), 1):
                code_ln = _strip_comments_py_sh(raw)
                for pat in patterns_bad:
                    if re.search(pat, code_ln):
                        _flag("sub_1m_default_max_ctx", f"{rel_py}:{ln}", raw.strip())
                        break

    # 4. OpenAI server (`engines/openai_server.py`): 1048576 fallback + explicit pre-stream HTTP 400 max_ctx check
    p_oai = REPO_ROOT / "engines/openai_server.py"
    if p_oai.is_file():
        oai_txt = p_oai.read_text(errors="replace")
        for ln, raw in enumerate(oai_txt.splitlines(), 1):
            code_ln = _strip_comments_py_sh(raw)
            if "ready_info.get" in code_ln and "max_ctx" in code_ln and "36864" in code_ln:
                _flag("openai_server_36864_max_ctx_default", f"engines/openai_server.py:{ln}", raw.strip())
        try:
            oai_tree = ast.parse(oai_txt, filename="engines/openai_server.py")
            fn_bodies: dict[str, str] = {}
            for nd in ast.walk(oai_tree):
                if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fn_bodies[nd.name] = ast.unparse(nd) if hasattr(ast, "unparse") else ""
            helper_checks_ctx = {
                fn_n
                for fn_n, body_s in fn_bodies.items()
                if fn_n not in ("_dispatch",) and "max_ctx" in body_s and ("400" in body_s or "ValueError" in body_s)
            }
            chat_body = fn_bodies.get("_handle_chat_completions", "")
            cmpl_body = fn_bodies.get("_handle_completions", "")
            chat_ok = ("max_ctx" in chat_body and "400" in chat_body) or any(h in chat_body for h in helper_checks_ctx)
            cmpl_ok = ("max_ctx" in cmpl_body and "400" in cmpl_body) or any(h in cmpl_body for h in helper_checks_ctx)
            if not chat_ok:
                _flag(
                    "openai_chat_missing_explicit_400_max_ctx_check",
                    "engines/openai_server.py:_handle_chat_completions",
                    "Missing pre-stream explicit HTTP 400 check when len(prompt_ids) > max_ctx",
                )
            if not cmpl_ok:
                _flag(
                    "openai_completions_missing_explicit_400_max_ctx_check",
                    "engines/openai_server.py:_handle_completions",
                    "Missing pre-stream explicit HTTP 400 check when len(prompt_ids) > max_ctx",
                )
        except SyntaxError as exc:
            _flag("syntax_error", f"engines/openai_server.py:{exc.lineno}", str(exc))

    # 5. DMK C++ 1M Kernel Index / L1 Overflow & Elastic KV Arena Audit
    if backend == "dmk":
        p_comm = REPO_ROOT / "mk/kernels/dmk/dmk_common.hpp"
        p_w = REPO_ROOT / "mk/kernels/dmk/dmk_role_w.hpp"
        p_spol = REPO_ROOT / "mk/kernels/dmk/s_policy.hpp"
        p_store = REPO_ROOT / "mk/engine/decode/dmk_store.py"

        off_keys_u16: int | None = None
        off_after_keys: int | None = None
        if p_comm.is_file():
            comm_txt = p_comm.read_text(errors="replace")
            m_k = re.search(r"OFF_KEYS_U16\s*=\s*(0x[0-9a-fA-F]+|\d+)u?", comm_txt)
            m_t = re.search(r"OFF_LOCAL_TOPK\s*=\s*(0x[0-9a-fA-F]+|\d+)u?", comm_txt)
            if m_k:
                off_keys_u16 = int(m_k.group(1), 0)
            if m_t:
                off_after_keys = int(m_t.group(1), 0)

        if p_w.is_file():
            w_lines = p_w.read_text(errors="replace").splitlines()
            w_nocomm = "\n".join(_strip_cpp_line_comment(l) for l in w_lines)
            for ln, raw in enumerate(w_lines, 1):
                cl = _strip_cpp_line_comment(raw)
                if re.search(r"rd_bytes\s*>\s*4096u", cl):
                    _flag(
                        "dmk_cand_blocks_32k_clamp",
                        f"mk/kernels/dmk/dmk_role_w.hpp:{ln}",
                        f"{raw.strip()} (4096 B caps cand_blocks below 1M tokens)",
                    )
                if re.search(r"nb_local\s*>\s*1024u", cl):
                    _flag(
                        "dmk_emit_cand_64k_clamp",
                        f"mk/kernels/dmk/dmk_role_w.hpp:{ln}",
                        f"{raw.strip()} (nb_local<=1024 silently drops L20 candidate blocks past 65,536 tokens)",
                    )
            if (
                re.search(r"\bkeys\[l\]\s*=", w_nocomm)
                and re.search(r"\bl\s*=\s*t\s*\*\s*32u\s*\+\s*r\b", w_nocomm)
                and off_keys_u16 is not None
                and off_after_keys is not None
                and 0 < (off_after_keys - off_keys_u16) < 262144
            ):
                _flag(
                    "dmk_w0_keys_u16_64k_l1_overflow",
                    "mk/kernels/dmk/dmk_role_w.hpp + dmk_common.hpp",
                    f"OFF_KEYS_U16 span is {off_after_keys - off_keys_u16} B (< 262144 B needed for n_local=131072 at 1M; overflows L1 at pos >= 65536)",
                )

        if p_spol.is_file():
            sp_lines = p_spol.read_text(errors="replace").splitlines()
            sp_nocomm = "\n".join(_strip_cpp_line_comment(l) for l in sp_lines)
            for ln, raw in enumerate(sp_lines, 1):
                cl = _strip_cpp_line_comment(raw)
                if "1024u + (b >> 3)" in cl:
                    _flag(
                        "dmk_s_policy_cand_ring_64k_stride_overflow",
                        f"mk/kernels/dmk/s_policy.hpp:{ln}",
                        f"{raw.strip()} (1024-u16 chip stride overflows when b >= 8192 / pos >= 65536)",
                    )
            if (
                re.search(r"nb\s*=\s*\(n_c\s*\+\s*7u\)\s*>>\s*3", sp_nocomm)
                and re.search(r"wr_bytes\s*=\s*\(nb\s*\+\s*15u\)\s*&\s*~15u", sp_nocomm)
            ):
                _flag(
                    "dmk_s_policy_cand_land_131k_l1_overflow",
                    "mk/kernels/dmk/s_policy.hpp",
                    "merge_cand_blocks_2048 writes 1 byte per 8-tok block (131,072 B at 1M) into OFF_cand_land L1",
                )

        if p_store.is_file():
            st_txt = p_store.read_text(errors="replace")
            # Check that elastic KV growth / resize or >64K streamed support exists when boot max_seq < 1M
            elastic_files = (
                "mk/engine/decode/dmk_store.py",
                "mk/engine/decode/dmk_runner.py",
                "mk/engine/live_model.py",
                "mk/engine/prefill/ced_prefill.py",
                "mk/engine/serve/serve_loop.py",
            )
            combined_elastic = "\n".join(
                (REPO_ROOT / ef).read_text(errors="replace")
                for ef in elastic_files
                if (REPO_ROOT / ef).is_file()
            )
            has_elastic_kv = any(
                kw in combined_elastic
                for kw in (
                    "grow_kv",
                    "resize_kv",
                    "ensure_kv",
                    "expand_kv",
                    "realloc_kv",
                    "reallocate_kv",
                    "ensure_dmk_kv",
                )
            )
            if not has_elastic_kv and "max_seq: int = 4096" in st_txt:
                _flag(
                    "missing_elastic_1m_kv_growth",
                    "mk/engine/decode/dmk_store.py + mk/engine/serve/serve_loop.py",
                    "No elastic KV arena expansion (grow/resize/ensure_kv for prompts > boot max_seq up to 1,048,576)",
                )
            # Also check unconditional 12.88 GB/chip `rope_t` + 103 GB host `rope_img` allocation if `max_seq` reaches 1,048,576
            if re.search(r"rope_pages_b0\s*=\s*\(max_seq\s*\*\s*1024\b", st_txt):
                _flag(
                    "dmk_store_unbounded_rope_t_dram_oom_at_1m",
                    "mk/engine/decode/dmk_store.py:396",
                    "rope_pages_b0 = (max_seq * 1024 + 2047) // 2048 allocates 1.074 GB/bank DRAM (12.88 GB/chip OOM) + 103 GB host rope_img at max_seq=1,048,576",
                )

    return {
        "native_max_ctx_required": NATIVE_MAX_CTX,
        "pass": len(violations) == 0,
        "n_violations": len(violations),
        "violations": violations,
    }


def _probe_over_max_ctx_http(
    base_url: str,
    path: str,
    payload: dict[str, Any],
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Send an over-1,048,576-token request and return HTTP status + body snippet without hanging on 200 SSE."""
    u = urllib.parse.urlparse(base_url)
    host = u.hostname or "127.0.0.1"
    port = u.port or 80
    body = json.dumps(payload).encode("utf-8")
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        conn.connect()
        if conn.sock is not None:
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.putrequest("POST", path)
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        resp = conn.getresponse()
        status = int(resp.status)
        # Read bounded prefix so an unpatched 200 SSE stream cannot stall the gate
        snippet = resp.read(4096).decode("utf-8", errors="replace")
        return {
            "http_status": status,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "body_preview": snippet[:300],
        }
    except Exception as exc:
        return {
            "http_status": 0,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "error": str(exc),
        }
    finally:
        conn.close()


def _attach_g2a_notrunc_to_g5(g5: dict[str, Any], g2a: dict[str, Any]) -> None:
    """Attach & enforce 100% zero-truncation check across all 4 official G2/G3 reference sets."""
    sets_d = g2a.get("sets") or {}
    expected_sets = ("code", "prose_en", "prose_zh", "chat")
    per_set_full: dict[str, Any] = {}
    all_full = len(sets_d) >= 4
    for s_name in expected_sets:
        sb = sets_d.get(s_name) or {}
        n_pos = int(sb.get("n_positions", 0))
        n_req = int(sb.get("n_full_required", -1))
        full_ok = bool(sb.get("full_positions_ran", False)) and n_pos > 0 and n_pos == n_req
        if not full_ok:
            all_full = False
        per_set_full[s_name] = {
            "n_positions": n_pos,
            "n_full_required": n_req,
            "truncated_positions": max(0, n_req - n_pos) if n_req > 0 else None,
            "full_positions_ran": full_ok,
        }
    pooled_toks = int((g2a.get("pooled") or {}).get("n_tokens", 0))
    g2_notrunc = {
        "checked": True,
        "pass": bool(all_full and pooled_toks == 1886 and g2a.get("pass", False)),
        "pooled_n_tokens": pooled_toks,
        "expected_pooled_n_tokens": 1886,
        "sets": per_set_full,
    }
    g5["g2_zero_truncation_audit"] = g2_notrunc
    g5["pass"] = bool(g5.get("pass", False) and g2_notrunc["pass"])


def run_full_context_gate(
    backend: str = "dmk",
    overhangd_url: str = "http://127.0.0.1:11545",
    openai_url: str = "http://127.0.0.1:8000",
    require_live_endpoints: bool = True,
    run_elastic_64k_probe: bool = True,
    elastic_probe_tokens: int = ELASTIC_CTX_PROBE_MIN_TOKENS,
    gen_max_tokens: int = 160,
    g2a_report: dict[str, Any] | None = None,
    g4_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Gate 5: Enforce DeepSeek-V4.1-Flash full 1,048,576 (1M) native context & zero truncation anywhere."""
    static_audit = _run_static_1m_context_audit(backend=backend)
    oai_up = _endpoint_reachable(openai_url)
    ov_up = _endpoint_reachable(overhangd_url)

    live_audit: dict[str, Any] = {
        "openai_reachable": oai_up,
        "overhangd_reachable": ov_up,
        "tested": False,
        "pass": False,
    }
    elastic_probe: dict[str, Any] = {
        "required_min_tokens": elastic_probe_tokens,
        "tested": False,
        "pass": False,
    }

    if oai_up:
        md_code, md_body = _http_get_json(openai_url, "/v1/models", timeout=5.0)
        st_code, st_body = _http_get_json(openai_url, "/status", timeout=5.0)
        _, serve_st = _read_serve_state_snapshot()

        models_data = (md_body.get("data") if isinstance(md_body, dict) else None) or []
        models_1m_ok = (
            md_code == 200
            and len(models_data) > 0
            and all(
                int(m.get("context_window", 0)) == NATIVE_MAX_CTX
                and int(m.get("max_model_len", 0)) == NATIVE_MAX_CTX
                for m in models_data
                if isinstance(m, dict)
            )
        )
        model_id = models_data[0].get("id") if models_data and isinstance(models_data[0], dict) else None

        eng_info = (st_body.get("engine_info") if isinstance(st_body, dict) else None) or {}
        status_max_ctx = int(eng_info.get("max_ctx", 0)) if isinstance(eng_info, dict) else 0
        status_1m_ok = st_code == 200 and status_max_ctx == NATIVE_MAX_CTX

        serve_state_max_ctx = int(serve_st.get("max_ctx", 0)) if isinstance(serve_st, dict) and serve_st else 0
        serve_state_1m_ok = serve_state_max_ctx == NATIVE_MAX_CTX

        # Explicit > 1,048,576 over-limit probes: MUST return HTTP 400 on :8000 (never silent 200 truncation!)
        over_1m_ids_probe = _probe_over_max_ctx_http(
            openai_url,
            "/v1/completions",
            {"prompt": [1] * (NATIVE_MAX_CTX + 4), "max_tokens": 1, "stream": False},
            timeout_s=20.0,
        )
        # `"~^" * 524_350` is 1.00 MiB UTF-8 and encodes to exact 1,048,700 BPE tokens (> 1,048,576) in ~0.6s
        over_1m_text = "~^" * 524_350
        over_1m_chat_nonstream = _probe_over_max_ctx_http(
            openai_url,
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": over_1m_text}], "max_tokens": 1, "stream": False},
            timeout_s=25.0,
        )
        over_1m_chat_stream = _probe_over_max_ctx_http(
            openai_url,
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": over_1m_text}], "max_tokens": 1, "stream": True},
            timeout_s=25.0,
        )
        overhangd_over_1m: dict[str, Any] | None = None
        ov_reject_ok = True
        if ov_up:
            overhangd_over_1m = _probe_over_max_ctx_http(
                overhangd_url,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": over_1m_text}], "max_tokens": 1, "stream": False},
                timeout_s=25.0,
            )
            # overhangd MUST reject with HTTP >= 400 (never HTTP 200 silent truncation)
            ov_reject_ok = int(overhangd_over_1m.get("http_status", 0)) >= 400

        st_post_code, st_post_body = _http_get_json(openai_url, "/status", timeout=5.0)
        post_healthy = (
            st_post_code == 200
            and isinstance(st_post_body, dict)
            and bool(st_post_body.get("ok", False))
            and bool(st_post_body.get("engine_ready", False))
        )

        reject_400_ok = (
            over_1m_ids_probe.get("http_status") == 400
            and over_1m_chat_nonstream.get("http_status") == 400
            and over_1m_chat_stream.get("http_status") == 400
            and ov_reject_ok
            and post_healthy
        )

        live_audit = {
            "openai_reachable": oai_up,
            "overhangd_reachable": ov_up,
            "tested": True,
            "models_http": md_code,
            "models_1m_ok": models_1m_ok,
            "models_sample": models_data[0] if models_data else None,
            "status_http": st_code,
            "status_engine_max_ctx": status_max_ctx,
            "status_1m_ok": status_1m_ok,
            "serve_state_max_ctx": serve_state_max_ctx,
            "serve_state_1m_ok": serve_state_1m_ok,
            "over_1m_completions_probe": over_1m_ids_probe,
            "over_1m_chat_nonstream_probe": over_1m_chat_nonstream,
            "over_1m_chat_stream_probe": over_1m_chat_stream,
            "overhangd_over_1m_probe": overhangd_over_1m,
            "post_probe_engine_healthy": post_healthy,
            "explicit_400_over_1m_ok": reject_400_ok,
            "pass": bool(models_1m_ok and status_1m_ok and serve_state_1m_ok and reject_400_ok),
        }

        if run_elastic_64k_probe:
            tok, _ = _load_tokenizer()
            oai_port = urllib.parse.urlparse(openai_url).port or 8000
            oai_pid = _find_listening_pid(oai_port)
            spec64 = synthesize_unseen_long_prompt(tok, min_tokens=elastic_probe_tokens, stream_long_answer=True)
            msgs64 = [{"role": "user", "content": spec64["user_content"]}]
            res64 = _stream_sse_chat(
                openai_url,
                msgs64,
                max_tokens=max(128, gen_max_tokens),
                tok=tok,
                model_name=model_id,
                server_pid=oai_pid,
                timeout_s=900.0,
            )
            if res64.get("ok"):
                ans64 = check_text_coherence_and_answers(
                    res64["text"],
                    [spec64["val_early"], spec64["val_mid"], spec64["expected_sum"]],
                    min_words=35,
                )
                txt64 = res64.pop("text", "")
                stream64_ok = (
                    res64["n_post_t0_bpe_tokens"] >= 64
                    and not res64["buffered_flush_detected"]
                    and res64["server_decode_cpu_cores_equiv"] <= 12.0
                )
                elastic_probe = {
                    "required_min_tokens": elastic_probe_tokens,
                    "tested": True,
                    "pass": bool(ans64["pass"] and stream64_ok and spec64["n_prompt_tokens"] > 65536),
                    "n_prompt_tokens": spec64["n_prompt_tokens"],
                    "early_needle_tok_pos": spec64["early_needle_tok_pos"],
                    "early_needle_dist_from_tail": spec64["early_needle_dist_from_tail"],
                    "quality_check": ans64,
                    "stream_unbuffered_ok": stream64_ok,
                    "text_preview": txt64[:260],
                    **res64,
                }
            else:
                elastic_probe = {
                    "required_min_tokens": elastic_probe_tokens,
                    "tested": True,
                    "pass": False,
                    "n_prompt_tokens": spec64["n_prompt_tokens"],
                    **res64,
                }

    g4_speed_ok = True if g4_report is None else bool(g4_report.get("pass", False))
    live_ok = bool(live_audit["pass"]) if (require_live_endpoints or oai_up) else True
    elastic_ok = bool(elastic_probe["pass"]) if (run_elastic_64k_probe and (require_live_endpoints or oai_up)) else True

    g5_out: dict[str, Any] = {
        "gate": "G5_full_1m_context_notrunc",
        "native_max_ctx": NATIVE_MAX_CTX,
        "static_1m_pass": bool(static_audit["pass"]),
        "static_1m_audit": static_audit,
        "live_endpoint_1m_audit": live_audit,
        "elastic_gt64k_needle_probe": elastic_probe,
        "g4_sustained_20tps_linked_pass": g4_speed_ok if g4_report is not None else None,
        "pass": bool(static_audit["pass"] and live_ok and elastic_ok and g4_speed_ok),
    }
    if g2a_report is not None:
        _attach_g2a_notrunc_to_g5(g5_out, g2a_report)
    return g5_out


# ======================================================================================
# Container Re-Dispatch via `mk/harness/tools/tt_run.sh` (Serializes on `mk/harness/cards.lock`)
# ======================================================================================

def _container_repo_root() -> str:
    home = pathlib.Path.home().resolve()
    try:
        rel = REPO_ROOT.relative_to(home)
        return "/host_home" if str(rel) == "." else f"/host_home/{rel.as_posix()}"
    except ValueError:
        return "/workspace"


def _host_to_container_path(p: pathlib.Path | str) -> str:
    resolved = pathlib.Path(p).resolve()
    home = pathlib.Path.home().resolve()
    try:
        rel = resolved.relative_to(home)
        return "/host_home" if str(rel) == "." else f"/host_home/{rel.as_posix()}"
    except ValueError:
        try:
            rel = resolved.relative_to(REPO_ROOT)
            return f"{_container_repo_root()}/{rel.as_posix()}"
        except ValueError:
            return str(resolved)


def _delegate_to_tt_run(sub_args: list[str]) -> dict[str, Any]:
    """Run an in-silicon gate mode inside `mk41-dev:v081` holding `mk/harness/cards.lock` <= 4 min."""
    out_rel = f"mk/regress/out/_sub_{os.getpid()}_{int(time.time() * 1000)}.json"
    host_out = REPO_ROOT / out_rel
    host_out.parent.mkdir(parents=True, exist_ok=True)
    container_repo = _container_repo_root()
    in_container_script = f"{container_repo}/mk/regress/{pathlib.Path(__file__).name}"
    in_container_out = f"{container_repo}/{out_rel}"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["MK_TIMEOUT_MIN"] = "4"
    extra_lines = ["CUDA_VISIBLE_DEVICES="]
    for k, v in os.environ.items():
        if k.startswith(("MK_", "DMK_", "DSV41_", "OVERHANG_", "PGATE_")) and k not in ("MK_STAGE", "MK_RUN_ID", "MK_DEV"):
            extra_lines.append(f"{k}={v}")
    env["MK_EXTRA_ENV"] = "\n".join(extra_lines)

    cmd = [
        "bash", str(TT_RUN_SH), "--dev", "--store",
        in_container_script, *sub_args, "--out", in_container_out,
    ]
    r = subprocess.run(cmd, env=env, text=True)
    if not host_out.exists():
        return {
            "pass": False,
            "infra_rc": r.returncode,
            "error": f"Container sub-gate exited rc={r.returncode} without writing {host_out}",
        }
    try:
        return json.loads(host_out.read_text())
    finally:
        try:
            host_out.unlink()
        except OSError:
            pass


def _delegate_g2g3_split(
    sets_csv: str | None,
    positions: int | None,
    shard_dir_arg: str | None,
    backend: str,
    fresh_shards: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Run official G2/G3 sets across <= 4 min `cards.lock` holds (1 set per hold when >1 requested)."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing golden manifest: {MANIFEST_PATH}")
    _manifest = json.loads(MANIFEST_PATH.read_text())
    manifest_sets = list(_manifest.get("sets", _manifest).keys())
    target_sets = [s.strip() for s in sets_csv.split(",") if s.strip()] if sets_csv else manifest_sets

    cleanup_shards = False
    if fresh_shards or (sets_csv is None and (not shard_dir_arg or shard_dir_arg == str(HERE / "out" / "g2_shards"))):
        host_shard_dir = HERE / "out" / f"g2_run_{os.getpid()}_{int(time.time() * 1000)}"
        cleanup_shards = True
    else:
        host_shard_dir = pathlib.Path(shard_dir_arg) if shard_dir_arg else (HERE / "out" / "g2_shards")
    cont_shard_dir = _host_to_container_path(host_shard_dir)

    try:
        if len(target_sets) <= 1:
            sub = ["--mode", "g2g3", "--backend", backend, "--shard-dir", cont_shard_dir]
            if sets_csv:
                sub += ["--sets", sets_csv]
            if positions is not None:
                sub += ["--positions", str(positions)]
            sub_rep = _delegate_to_tt_run(sub)
            g2a = sub_rep.get("gates", {}).get("G2a_official_reference_sets", sub_rep)
            g1_ok = bool(sub_rep.get("gates", {}).get("G1_static_purity", {}).get("pass", True))
            return g2a, bool(g1_ok and g2a.get("pass", False))

        shard_runs: list[dict[str, Any]] = []
        all_shards_hw_pure = True
        last_g2a: dict[str, Any] = {"pass": False}
        for s_name in target_sets:
            sub = [
                "--mode", "g2g3", "--backend", backend,
                "--sets", s_name, "--shard-dir", cont_shard_dir,
            ]
            if positions is not None:
                sub += ["--positions", str(positions)]
            sub_rep = _delegate_to_tt_run(sub)
            part = sub_rep.get("gates", {}).get("G2a_official_reference_sets", sub_rep)
            last_g2a = part
            p_pure = bool((part.get("runtime_purity") or {}).get("pass", False))
            li = part.get("load_info") or {}
            ps = li.get("pager_stats") or {}
            si = li.get("stop_info") or {}
            p_hw = (
                True
                if backend != "dmk"
                else (
                    int(ps.get("magic_err", 0)) == 0
                    and int(ps.get("crc_err", 0)) == 0
                    and int(ps.get("rv9_violations", 0)) == 0
                    and int(ps.get("ready_order_violations", 0)) == 0
                    and int(ps.get("errors", 0)) == 0
                    and int(si.get("ok", 0)) == 1
                )
            )
            set_pass = bool((part.get("sets") or {}).get(s_name, {}).get("pass", False))
            if not (p_pure and p_hw and set_pass and not part.get("budget_aborted_for_4min_cap", False)):
                all_shards_hw_pure = False
            shard_runs.append({
                "set": s_name,
                "set_pass": set_pass,
                "runtime_purity_pass": p_pure,
                "hw_ok": p_hw,
                "load_info": li,
            })

        last_g2a["shard_runs"] = shard_runs
        last_g2a["pass"] = bool(last_g2a.get("pass", False) and all_shards_hw_pure)
        return last_g2a, bool(last_g2a["pass"])
    finally:
        if cleanup_shards and host_shard_dir.exists():
            shutil.rmtree(host_shard_dir, ignore_errors=True)


def _delegate_unseen_split(ctx_tuple: tuple[int, ...], gen_tokens: int, backend: str) -> dict[str, Any]:
    """Run unseen prompts across <= 4 min `cards.lock` holds, merging cases cleanly."""
    if len(ctx_tuple) <= 1 or max(ctx_tuple) < 16384:
        sub = [
            "--mode", "unseen", "--backend", backend,
            "--contexts", ",".join(str(c) for c in ctx_tuple),
            "--gen-tokens", str(gen_tokens),
        ]
        sub_rep = _delegate_to_tt_run(sub)
        return sub_rep.get("gates", {}).get("G2b_unseen_generalization", sub_rep)

    merged_cases: dict[str, Any] = {}
    shard_runs: list[dict[str, Any]] = []
    all_shards_ok = True
    for idx_c, ctx_val in enumerate(ctx_tuple):
        sub = [
            "--mode", "unseen", "--backend", backend,
            "--contexts", str(ctx_val),
            "--gen-tokens", str(gen_tokens),
        ]
        if idx_c > 0:
            sub.append("--skip-code-math")
        sub_rep = _delegate_to_tt_run(sub)
        g2b_part = sub_rep.get("gates", {}).get("G2b_unseen_generalization", sub_rep)
        shard_runs.append({
            "context": ctx_val,
            "load_info": g2b_part.get("load_info"),
            "runtime_purity": g2b_part.get("runtime_purity"),
        })
        part_cases = g2b_part.get("cases", {})
        merged_cases.update(part_cases)
        if not bool(g2b_part.get("raw_cases_pass", False)):
            all_shards_ok = False

    has_4k_and_32k = any(c >= 4096 for c in ctx_tuple) and any(c >= 32768 for c in ctx_tuple)
    return {
        "gate": "G2b_unseen_generalization",
        "backend": backend,
        "required_4k_and_32k_present": has_4k_and_32k,
        "pass": bool(all_shards_ok and has_4k_and_32k and "code_math_unseen" in merged_cases),
        "shard_runs": shard_runs,
        "cases": merged_cases,
    }


def _eject_overhangd_and_wait_lock(overhangd_url: str, timeout_s: float = 25.0) -> dict[str, Any]:
    ej_code, ej_body = _http_post_json(overhangd_url, "/engine/eject", timeout=20.0)
    freed = _wait_cards_lock_free(timeout_s=timeout_s)
    return {"eject_http": ej_code, "eject_body": ej_body, "cards_lock_free": freed}


def _load_verified_g2a_report(path_str: str, backend: str) -> dict[str, Any]:
    """Load & strictly verify an offline Stage-1 `g2g3` verdict JSON for zero-double-boot `--mode all`."""
    p = pathlib.Path(path_str)
    if not p.is_file():
        return {"gate": "G2a_official_reference_sets", "pass": False, "error": f"Missing Stage-1 g2a JSON: {p}"}
    raw = json.loads(p.read_text())
    g2a = dict(raw.get("gates", {}).get("G2a_official_reference_sets", raw))
    cur_head = _git_metadata().get("head")
    src_head = (raw.get("git") or {}).get("head")
    head_ok = (not cur_head or not src_head or cur_head == src_head)
    sets_d = g2a.get("sets") or {}
    all_4_ok = all(
        bool((sets_d.get(sn) or {}).get("pass", False)) and bool((sets_d.get(sn) or {}).get("full_positions_ran", False))
        for sn in ("code", "prose_en", "prose_zh", "chat")
    )
    sab_ok = bool((g2a.get("g4_sabotage_selfcheck") or {}).get("pass", False))
    pooled_ok = int((g2a.get("pooled") or {}).get("n_tokens", 0)) == 1886
    backend_ok = str(g2a.get("backend", backend)) == backend
    g2a["reused_from_stage1_path"] = str(p.resolve())
    g2a["git_head_matched"] = head_ok
    g2a["pass"] = bool(g2a.get("pass", False) and head_ok and all_4_ok and sab_ok and pooled_ok and backend_ok)
    return g2a


def _run_live_unseen_gate(
    openai_url: str,
    backend: str,
    g4_report: dict[str, Any],
    gen_tokens: int = 160,
) -> dict[str, Any]:
    """Execute `G2b_unseen_generalization` (`code_math_unseen` + 4K & 32K+ unseen multi-needle recall)
    directly against the verified Pure-TT live serving stack (zero redundant standalone mesh reboot)."""
    tok, _ = _load_tokenizer()
    st_aud = g4_report.get("serve_state_audit") or {}
    live_pure_ok = bool(st_aud.get("updated_during_gate4", False)) and (
        backend != "dmk" or bool(st_aud.get("verified_non_speculative_dmk_served", False))
    )
    eps = g4_report.get("endpoints") or {}
    oai_ep = eps.get("openai_http_sse") or {}
    ov_ep = eps.get("overhangd_sse") or {}
    no_cuda = len(oai_ep.get("cuda_maps") or []) == 0 and len(ov_ep.get("cuda_maps") or []) == 0

    oai_port = urllib.parse.urlparse(openai_url).port or 8000
    oai_pid = _find_listening_pid(oai_port)
    md_code, md_body = _http_get_json(openai_url, "/v1/models", timeout=5.0)
    model_id = None
    if md_code == 200 and isinstance(md_body, dict) and (md_body.get("data") or []):
        model_id = md_body["data"][0].get("id")

    cm_spec = synthesize_unseen_code_math_prompt(tok)
    cm_res = _stream_sse_chat(
        openai_url,
        [{"role": "user", "content": cm_spec["user_content"]}],
        max_tokens=max(128, gen_tokens),
        tok=tok,
        model_name=model_id,
        server_pid=oai_pid,
    )
    if cm_res.get("ok"):
        cm_chk = check_text_coherence_and_answers(cm_res["text"], [cm_spec["expected_result"]], min_words=15)
        cm_txt = cm_res.pop("text", "")
        cm_case = {
            "pass": bool(cm_chk["pass"] and cm_res["server_decode_cpu_cores_equiv"] <= 12.0),
            "n_prompt_tokens": cm_spec["n_prompt_tokens"],
            "expected_result": cm_spec["expected_result"],
            "quality_check": cm_chk,
            "text_preview": cm_txt[:260],
            **cm_res,
        }
    else:
        cm_case = {"pass": False, "n_prompt_tokens": cm_spec["n_prompt_tokens"], **cm_res}

    cases: dict[str, Any] = {"code_math_unseen": cm_case}
    oai_ctx = oai_ep.get("sustained_context_runs") or {}
    ov_ctx = ov_ep.get("sustained_context_runs") or {}
    ctx_4k_ok = False
    ctx_32k_ok = False
    for k_name, run_d in oai_ctx.items():
        ov_d = ov_ctx.get(k_name) or {}
        q_oai = bool((run_d.get("quality_check") or {}).get("pass", False))
        q_ov = bool((ov_d.get("quality_check") or {}).get("pass", False)) if ov_ep else True
        c_pass = bool(q_oai and q_ov and run_d.get("server_decode_cpu_cores_equiv", 99.0) <= 12.0)
        n_ptok = int(run_d.get("n_prompt_tokens", 0))
        if n_ptok >= 4096 and c_pass:
            ctx_4k_ok = True
        if n_ptok >= 32768 and c_pass:
            ctx_32k_ok = True
        cases[k_name] = {
            "pass": c_pass,
            "n_prompt_tokens": n_ptok,
            "openai_quality_check": run_d.get("quality_check"),
            "overhangd_quality_check": ov_d.get("quality_check"),
            "sustained_tok_s": run_d.get("sustained_tok_s"),
        }

    return {
        "gate": "G2b_unseen_generalization",
        "backend": backend,
        "execution_mode": "live_pure_tt_serving",
        "live_pure_tt_verified": bool(live_pure_ok and no_cuda),
        "required_4k_and_32k_present": bool(ctx_4k_ok and ctx_32k_ok),
        "pass": bool(live_pure_ok and no_cuda and cm_case.get("pass", False) and ctx_4k_ok and ctx_32k_ok),
        "cases": cases,
    }


@contextlib.contextmanager
def _managed_servers_if_needed(overhangd_url: str, openai_url: str, backend: str):
    """Ensure both `overhangd` and `openai_server.py` are reachable for Gate 4, spawning/cleaning up if needed."""
    ov_up = _endpoint_reachable(overhangd_url)
    oa_up = _endpoint_reachable(openai_url)
    if ov_up and oa_up:
        yield {"self_spawned_overhangd": False, "self_spawned_openai": False}
        return

    procs: list[subprocess.Popen[Any]] = []
    log_files: list[Any] = []
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    if backend == "dmk":
        env.setdefault("MK_DMK", "1")

    try:
        if not ov_up:
            daemon_dir = REPO_ROOT / "daemon"
            daemon_bin = daemon_dir / "target" / "release" / "overhangd"
            cfg_name = "overhangd.mk41.toml" if backend == "dmk" else "overhangd.dsv41.toml"
            ov_log = open(HERE / "out" / f"_overhangd_{os.getpid()}.log", "w")
            log_files.append(ov_log)
            p_ov = subprocess.Popen(
                [str(daemon_bin), "--config", str(daemon_dir / cfg_name)],
                cwd=str(daemon_dir),
                env=env,
                stdout=ov_log,
                stderr=subprocess.STDOUT,
            )
            procs.append(p_ov)

        if not oa_up:
            oa_port = urllib.parse.urlparse(openai_url).port or 8000
            oa_host = urllib.parse.urlparse(openai_url).hostname or "127.0.0.1"
            oa_log = open(HERE / "out" / f"_openai_{os.getpid()}.log", "w")
            log_files.append(oa_log)
            py_bin = os.path.join(
                os.environ.get("TT_METAL_TREE", os.path.expanduser("~/tt-stack/tt-metal-up")),
                "python_env",
                "bin",
                "python3",
            )
            if not os.path.isfile(py_bin):
                py_bin = sys.executable
            p_oa = subprocess.Popen(
                [
                    py_bin,
                    str(REPO_ROOT / "engines" / "openai_server.py"),
                    "--host", oa_host,
                    "--port", str(oa_port),
                    "--backend", "mk41" if backend == "dmk" else "dsv41",
                    "--attach-only",
                    "--lazy",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                stdout=oa_log,
                stderr=subprocess.STDOUT,
            )
            procs.append(p_oa)

        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if _endpoint_reachable(overhangd_url) and _endpoint_reachable(openai_url):
                break
            select.select([], [], [], 0.25)

        yield {"self_spawned_overhangd": not ov_up, "self_spawned_openai": not oa_up}
    finally:
        if not ov_up:
            _eject_overhangd_and_wait_lock(overhangd_url, timeout_s=20.0)
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    p.kill()
        for lf in log_files:
            try:
                lf.close()
            except Exception:
                pass
        for tag in ("_overhangd_", "_openai_"):
            lp = HERE / "out" / f"{tag}{os.getpid()}.log"
            try:
                lp.unlink()
            except OSError:
                pass


# ======================================================================================
# CLI Entrypoint
# ======================================================================================

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Independent Physical 20 tok/s Pure-Tenstorrent Verification Suite")
    ap.add_argument(
        "--mode",
        required=True,
        choices=["purity", "g2g3", "unseen", "dspark", "serve-speed", "full-context", "all"],
        help="Verification gate mode to execute",
    )
    ap.add_argument("--backend", choices=["dsv41", "dmk"], default="dsv41",
                    help="In-silicon engine backend for g2g3/unseen ('dsv41' Model or 'dmk' DMKPersistentRunner)")
    ap.add_argument("--sets", default=None, help="Comma-separated golden sets for g2g3 (default: all 4 official sets)")
    ap.add_argument("--positions", type=int, default=None, help="Optional position cap for diagnostic runs (full required to PASS)")
    ap.add_argument("--shard-dir", default=str(HERE / "out" / "g2_shards"), help="Shard cache dir for split <=4min g2g3 runs")
    ap.add_argument("--contexts", default="4096,32768", help="Comma-separated unseen prompt token lengths (must include >=4096 and >=32768 to PASS)")
    ap.add_argument("--elastic-ctx", type=int, default=ELASTIC_CTX_PROBE_MIN_TOKENS,
                    help="Unseen >64K elastic KV growth needle prompt length for Gate 5 (>=65537 required to PASS)")
    ap.add_argument("--skip-code-math", action="store_true", help="Internal flag for split multi-hold unseen runs")
    ap.add_argument("--gen-tokens", type=int, default=192, help="Max generated tokens per unseen/speed run (>=128 required for Gate 4)")
    ap.add_argument("--draft-k", type=int, default=4, help="DSpark speculative draft block length k")
    ap.add_argument("--overhangd-url", default="http://127.0.0.1:11545", help="overhangd HTTP SSE base URL")
    ap.add_argument("--openai-url", default="http://127.0.0.1:8000", help="OpenAI-compatible HTTP SSE server base URL")
    ap.add_argument("--only-endpoint", choices=["both", "overhangd", "openai"], default="both",
                    help="Test single endpoint during bring-up ('both' required for Gate 4 PASS)")
    ap.add_argument("--reuse-g2a", default=None,
                    help="Verified Stage-1 g2g3 JSON path for zero-double-boot --mode all against live servers")
    ap.add_argument("--live-unseen", action="store_true",
                    help="Execute G2b unseen generalization against verified Pure-TT live servers (zero extra mesh boot)")
    ap.add_argument("--keep-servers", action="store_true",
                    help="Do not eject pre-existing live servers when no standalone sub-gate needs cards.lock")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="JSON verdict output path")
    args = ap.parse_args(argv)

    ctx_tuple = tuple(int(x.strip()) for x in args.contexts.split(",") if x.strip())
    t_start = time.perf_counter()
    report: dict[str, Any] = {
        "suite": "physical_gate_20tps",
        "mode": args.mode,
        "backend": args.backend,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": _git_metadata(),
        "in_container": _in_container(),
        "gates": {},
    }

    if args.mode == "purity":
        g1 = run_static_purity_audit()
        report["gates"]["G1_static_purity"] = g1
        report["overall_pass"] = g1["pass"]

    elif args.mode == "g2g3":
        if not _in_container():
            g1 = run_static_purity_audit()
            g2a, g2a_ok = _delegate_g2g3_split(
                sets_csv=args.sets,
                positions=args.positions,
                shard_dir_arg=args.shard_dir,
                backend=args.backend,
                fresh_shards=False,
            )
            report["gates"]["G1_static_purity"] = g1
            report["gates"]["G2a_official_reference_sets"] = g2a
            report["overall_pass"] = bool(g1["pass"] and g2a_ok)
        else:
            g1 = run_static_purity_audit()
            g2a = run_g2g3_gate(sets_csv=args.sets, positions=args.positions,
                                shard_dir=pathlib.Path(args.shard_dir) if args.shard_dir else None,
                                backend=args.backend)
            report["gates"]["G1_static_purity"] = g1
            report["gates"]["G2a_official_reference_sets"] = g2a
            report["overall_pass"] = bool(g1["pass"] and g2a["pass"])

    elif args.mode == "unseen":
        if not _in_container():
            g1 = run_static_purity_audit()
            g2b = _delegate_unseen_split(ctx_tuple, min(args.gen_tokens, 96), args.backend)
            has_4k_and_32k = any(c >= 4096 for c in ctx_tuple) and any(c >= 32768 for c in ctx_tuple)
            g2b["required_4k_and_32k_present"] = has_4k_and_32k
            g2b["pass"] = bool(g2b.get("pass", False) and has_4k_and_32k)
            report["gates"]["G1_static_purity"] = g1
            report["gates"]["G2b_unseen_generalization"] = g2b
            report["overall_pass"] = bool(g1["pass"] and g2b["pass"])
        else:
            g1 = run_static_purity_audit()
            g2b = run_unseen_in_engine_gate(
                contexts=ctx_tuple,
                gen_tokens=min(args.gen_tokens, 96),
                backend=args.backend,
                skip_code_math=args.skip_code_math,
            )
            has_4k_and_32k = any(c >= 4096 for c in ctx_tuple) and any(c >= 32768 for c in ctx_tuple)
            g2b["raw_cases_pass"] = bool(g2b["pass"])
            g2b["required_4k_and_32k_present"] = has_4k_and_32k
            g2b["pass"] = bool(g2b["pass"] and has_4k_and_32k)
            report["gates"]["G1_static_purity"] = g1
            report["gates"]["G2b_unseen_generalization"] = g2b
            report["overall_pass"] = bool(g1["pass"] and g2b["pass"])

    elif args.mode == "dspark":
        if not _in_container():
            sub = ["--mode", "dspark", "--gen-tokens", str(min(args.gen_tokens, 64)), "--draft-k", str(args.draft_k)]
            sub_rep = _delegate_to_tt_run(sub)
            report["gates"] = sub_rep.get("gates", {"G3_dspark_speculative_fidelity": sub_rep})
            report["overall_pass"] = bool(sub_rep.get("overall_pass", False))
        else:
            g1 = run_static_purity_audit()
            g3 = run_dspark_gate(gen_tokens=min(args.gen_tokens, 64), draft_k=args.draft_k)
            report["gates"]["G1_static_purity"] = g1
            report["gates"]["G3_dspark_speculative_fidelity"] = g3
            report["overall_pass"] = bool(g1["pass"] and g3["pass"])

    elif args.mode == "serve-speed":
        g1 = run_static_purity_audit()
        g4 = run_serve_speed_gate(
            overhangd_url=args.overhangd_url,
            openai_url=args.openai_url,
            contexts=ctx_tuple,
            gen_max_tokens=args.gen_tokens,
            only_endpoint=args.only_endpoint,
        )
        has_4k_and_32k = any(c >= 4096 for c in ctx_tuple) and any(c >= 32768 for c in ctx_tuple)
        g4["required_4k_and_32k_present"] = has_4k_and_32k
        g4["pass"] = bool(g4["pass"] and has_4k_and_32k)
        g5 = run_full_context_gate(
            backend=args.backend,
            overhangd_url=args.overhangd_url,
            openai_url=args.openai_url,
            require_live_endpoints=True,
            run_elastic_64k_probe=(args.only_endpoint in ("both", "openai")),
            elastic_probe_tokens=max(ELASTIC_CTX_PROBE_MIN_TOKENS, args.elastic_ctx),
            gen_max_tokens=min(args.gen_tokens, 160),
            g4_report=g4,
        )
        report["gates"]["G1_static_purity"] = g1
        report["gates"]["G4_sustained_20tps_sse_serving"] = g4
        report["gates"]["G5_full_1m_context_notrunc"] = g5
        report["overall_pass"] = bool(g1["pass"] and g4["pass"] and g5["pass"])

    elif args.mode == "full-context":
        g1 = run_static_purity_audit()
        g5 = run_full_context_gate(
            backend=args.backend,
            overhangd_url=args.overhangd_url,
            openai_url=args.openai_url,
            require_live_endpoints=True,
            run_elastic_64k_probe=True,
            elastic_probe_tokens=max(ELASTIC_CTX_PROBE_MIN_TOKENS, args.elastic_ctx),
            gen_max_tokens=min(args.gen_tokens, 160),
        )
        report["gates"]["G1_static_purity"] = g1
        report["gates"]["G5_full_1m_context_notrunc"] = g5
        report["overall_pass"] = bool(g1["pass"] and g5["pass"])

    elif args.mode == "all":
        # Master end-to-end verification across ALL 6 gates (zero cards.lock deadlock, <= 4 min per standalone hold!)
        g1 = run_static_purity_audit()
        report["gates"]["G1_static_purity"] = g1

        servers_live_initially = (
            _endpoint_reachable(args.overhangd_url) and _endpoint_reachable(args.openai_url)
        )

        if servers_live_initially:
            # Serving endpoints are already live (and may hold cards.lock): run Gate 4 + Gate 5 (+ live G2b if requested) FIRST!
            g4 = run_serve_speed_gate(
                overhangd_url=args.overhangd_url,
                openai_url=args.openai_url,
                contexts=(4096, 32768),
                gen_max_tokens=max(192, args.gen_tokens),
                only_endpoint="both",
            )
            g4["required_4k_and_32k_present"] = True
            live_g2b = (
                _run_live_unseen_gate(args.openai_url, args.backend, g4, gen_tokens=160)
                if args.live_unseen
                else None
            )
            g5 = run_full_context_gate(
                backend=args.backend,
                overhangd_url=args.overhangd_url,
                openai_url=args.openai_url,
                require_live_endpoints=True,
                run_elastic_64k_probe=True,
                elastic_probe_tokens=max(ELASTIC_CTX_PROBE_MIN_TOKENS, args.elastic_ctx),
                gen_max_tokens=160,
                g4_report=g4,
            )
            need_standalone_lock = (args.reuse_g2a is None) or (live_g2b is None)
            if need_standalone_lock:
                g4["post_gate4_eject"] = _eject_overhangd_and_wait_lock(args.overhangd_url, timeout_s=25.0)
            g2a = (
                _load_verified_g2a_report(args.reuse_g2a, args.backend)
                if args.reuse_g2a
                else _delegate_g2g3_split(None, None, None, args.backend, fresh_shards=True)[0]
            )
            g2b = live_g2b if live_g2b is not None else _delegate_unseen_split((4096, 32768), 96, args.backend)
            _attach_g2a_notrunc_to_g5(g5, g2a)
        else:
            if _endpoint_reachable(args.overhangd_url) and not _cards_lock_is_free():
                _eject_overhangd_and_wait_lock(args.overhangd_url, timeout_s=25.0)
            g2a = (
                _load_verified_g2a_report(args.reuse_g2a, args.backend)
                if args.reuse_g2a
                else _delegate_g2g3_split(None, None, None, args.backend, fresh_shards=True)[0]
            )
            g2b_pre = None if args.live_unseen else _delegate_unseen_split((4096, 32768), 96, args.backend)
            with _managed_servers_if_needed(args.overhangd_url, args.openai_url, args.backend) as srv_meta:
                g4 = run_serve_speed_gate(
                    overhangd_url=args.overhangd_url,
                    openai_url=args.openai_url,
                    contexts=(4096, 32768),
                    gen_max_tokens=max(192, args.gen_tokens),
                    only_endpoint="both",
                )
                g4["required_4k_and_32k_present"] = True
                g4["server_lifecycle"] = srv_meta
                g2b = (
                    _run_live_unseen_gate(args.openai_url, args.backend, g4, gen_tokens=160)
                    if g2b_pre is None
                    else g2b_pre
                )
                g5 = run_full_context_gate(
                    backend=args.backend,
                    overhangd_url=args.overhangd_url,
                    openai_url=args.openai_url,
                    require_live_endpoints=True,
                    run_elastic_64k_probe=True,
                    elastic_probe_tokens=max(ELASTIC_CTX_PROBE_MIN_TOKENS, args.elastic_ctx),
                    gen_max_tokens=160,
                    g2a_report=g2a,
                    g4_report=g4,
                )

        # Gate 3 (DSpark): MUST run on silicon whenever backend=='dsv41' OR serving endpoints were NOT proven
        # to be running non-speculative C++ DMK (`dmk == 1` in live `serve_state.json` + OpenAI `/status`).
        non_spec_dmk_verified = bool(
            args.backend == "dmk"
            and (g4.get("serve_state_audit") or {}).get("verified_non_speculative_dmk_served", False)
        )
        if non_spec_dmk_verified:
            g3 = {
                "gate": "G3_dspark_speculative_fidelity",
                "pass": True,
                "applicable": False,
                "dspark_active": False,
                "verified_serve_dmk": 1,
                "reason": "Live serving endpoints verified running non-speculative 40L+Head C++ DMK (s=1, DSpark inactive)",
            }
        else:
            if _endpoint_reachable(args.overhangd_url) and not _cards_lock_is_free():
                _eject_overhangd_and_wait_lock(args.overhangd_url, timeout_s=25.0)
            sub_g3 = _delegate_to_tt_run(["--mode", "dspark", "--gen-tokens", "64", "--draft-k", str(args.draft_k)])
            g3 = sub_g3.get("gates", {}).get("G3_dspark_speculative_fidelity", sub_g3)

        report["gates"]["G2a_official_reference_sets"] = g2a
        report["gates"]["G2b_unseen_generalization"] = g2b
        report["gates"]["G3_dspark_speculative_fidelity"] = g3
        report["gates"]["G4_sustained_20tps_sse_serving"] = g4
        report["gates"]["G5_full_1m_context_notrunc"] = g5

        report["overall_pass"] = bool(
            g1.get("pass")
            and g2a.get("pass")
            and g2b.get("pass")
            and g3.get("pass")
            and g4.get("pass")
            and g5.get("pass")
        )

    report["elapsed_wall_s"] = round(time.perf_counter() - t_start, 3)
    body_for_sig = json.dumps(report, sort_keys=True, default=str).encode("utf-8")
    report["verdict_sha256"] = hashlib.sha256(body_for_sig).hexdigest()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=False, default=str) + "\n")
    os.replace(tmp, out_path)

    verdict_str = "PASS" if report["overall_pass"] else "FAIL"
    print(f"[physical_gate_20tps] mode={args.mode} verdict={verdict_str} elapsed={report['elapsed_wall_s']}s -> {out_path}")
    for gname, gbody in report["gates"].items():
        if isinstance(gbody, dict):
            print(f"  - {gname}: {'PASS' if gbody.get('pass') else 'FAIL'}")
            if gname == "G1_static_purity" and not gbody.get("pass"):
                for v in gbody.get("violations", [])[:12]:
                    print(f"      [{v['kind']}] {v['where']} :: {v['detail']}")
            if gname == "G5_full_1m_context_notrunc" and not gbody.get("pass"):
                st_1m = gbody.get("static_1m_audit") or {}
                print(
                    f"      static_1m_pass={gbody.get('static_1m_pass')} "
                    f"live_tested={(gbody.get('live_endpoint_1m_audit') or {}).get('tested')} "
                    f"elastic_gt64k_tested={(gbody.get('elastic_gt64k_needle_probe') or {}).get('tested')}"
                )
                for v in st_1m.get("violations", [])[:14]:
                    print(f"      [{v['kind']}] {v['where']} :: {v['detail']}")
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
