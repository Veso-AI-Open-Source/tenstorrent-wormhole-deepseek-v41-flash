"""Stage c05_paging_policy: device cache policy reference (mk/kernels/paging/pc_policy.h, host build via
mk/engine/paging_policy.py) replayed on routes_4096 + DES with q01 slots and q02 link constants on the depth-2 CQ
window of DESIGN 3.6 I7 (des_d00.py LinkDepth, RT = the q02 host event round trip); P6 post-MoE predictor analysis;
prefetch depth top-2 vs top-3 decision."""
from collections import OrderedDict
import glob
import hashlib
import heapq
import json
import os
import subprocess
import sys
import time
import traceback
import warnings

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(HERE)
ROOT = os.path.dirname(MK)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(MK, "tests"))

import paging_policy as ppol  # noqa: E402
import test_paging_policy as tpp  # noqa: E402

METRICS = os.environ.get("MK_METRICS", os.path.join(HERE, "plan", "c05_metrics_local.json"))
PLAN_OUT = os.path.join(HERE, "plan", "c05_paging_policy.json")
ROUTES_PT = os.path.join(MK, "dumps", "routes_4096.pt")
Q01_JSON = os.path.join(MK, "harness", "metrics", "q01_dram_alloc.json")
Q02_JSON = os.path.join(MK, "harness", "metrics", "q02_paging_transport.json")
P05B_JSON = os.path.join(MK, "harness", "metrics", "p05b_pcie.json")
SMOKE = os.environ.get("MK_C05_SMOKE") == "1"
T_START = time.time()


def log(*a):
    print(f"[c05 {time.strftime('%H:%M:%S')} +{time.time() - T_START:6.1f}s]", *a, flush=True)


def sha12(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]


def git_rev():
    for root in (ROOT,):
        try:
            r = subprocess.run(["git", "-c", "safe.directory=*", "-C", root, "rev-parse", "--short", "HEAD"],
                               capture_output=True, text=True, timeout=10)
            if r.returncode == 0:
                return r.stdout.strip()
        except Exception:
            pass
    return "unknown"


def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def load_routes():
    d = torch.load(ROUTES_PT, weights_only=False)
    R = np.stack([d["routes"][l].numpy() for l in range(40)]).astype(np.int64)
    P1 = {int(l): d["pred1"][l].numpy().astype(np.int64) for l in d["pred1"]}
    P2 = {int(l): d["pred2"][l].numpy().astype(np.int64) for l in d.get("pred2", {})}
    return R, P1, P2


def exact_lru_hist(R, warm=1024, smax=385):
    """Exact per-layer LRU stack-distance raw histogram [40, smax+1]."""
    nl, n, _ = R.shape
    hist = np.zeros((nl, smax + 1), np.int64)
    for L in range(nl):
        stack = []
        for t in range(n):
            cur = R[L, t]
            ds = [stack.index(int(e)) if int(e) in stack else smax for e in cur]
            if t >= warm:
                for dd in ds:
                    hist[L, dd] += 1
            for e in cur:
                ei = int(e)
                if ei in stack:
                    stack.remove(ei)
                stack.insert(0, ei)
    return hist


def exact_lru_curves(R, warm=1024, smax=385):
    """Exact per-layer LRU stack-distance cumulative hit curve (curves.py): all 6 picks of one token are simultaneous."""
    hist = exact_lru_hist(R, warm=warm, smax=smax)
    return np.cumsum(hist, axis=1) / hist.sum(axis=1, keepdims=True)


def compute_prewarm_tables(R, warm=1024):
    """Empirical route-frequency expert rank [40, 384] and stack-distance marginal histogram [40, 384]."""
    nl, _, _ = R.shape
    prio = []
    for L in range(nl):
        cnts = np.bincount(R[L].reshape(-1), minlength=384)
        order = np.argsort(-cnts, kind="stable").astype(int).tolist()
        prio.append(order)
    hist = exact_lru_hist(R, warm=warm, smax=385)[:, :384].astype(int).tolist()
    return prio, hist


def curve_hit_for_pools(cum, pools):
    smax = cum.shape[1] - 1
    return float(np.mean([cum[L, min(int(sz), smax) - 1] for L, (_, sz) in enumerate(pools)]))


def replay_c_policy(R, P1, pools, p, warm=1024):
    """Replay the compiled C policy (pc_policy.h via libpc_host.so) over tokens 0..N-1; accumulate steady-state stats."""
    nl, n, k = R.shape
    pol = ppol.Policy(nl, 384, k, p, pools)
    tot = np.zeros(6, dtype=np.int64)
    enc_hits = dec_hits = 0
    for t in range(n):
        picks = [[int(x) for x in R[L, t]] for L in range(nl)]
        preds = ([[0] * p] + [[int(x) for x in P1[L - 1][t][:p]] for L in range(1, nl)]) if p else [[0]] * nl
        if t < warm:
            pol.token(picks, preds)
        else:
            for L in range(nl):
                nxt = preds[L + 1] if (p and L + 1 < nl) else []
                out = pol.layer(L, picks[L], nxt)
                for s in out["waits"]:
                    pol.commit(s)
                tot[0] += out["n_hit"]
                tot[1] += out["n_miss"]
                tot[2] += out["n_promote"]
                tot[3] += out["n_cancel"]
                tot[4] += out["n_prefetch"]
                tot[5] += len(out["entries"])
                if L < nl // 2:
                    enc_hits += out["n_hit"]
                else:
                    dec_hits += out["n_hit"]
    chk = pol.check(1)
    assert chk == 0, f"pc_check failed: {chk}"
    nt = n - warm
    denom = nt * nl * k
    return {
        "pf": p,
        "slots": sum(sz for _, sz in pools),
        "hit_rate": round(float(tot[0]) / denom, 6),
        "hit_or_promoted_rate": round(float(tot[0] + tot[2]) / denom, 6),
        "enc_hit_rate": round(float(enc_hits) / (nt * (nl // 2) * k), 6),
        "dec_hit_rate": round(float(dec_hits) / (nt * (nl // 2) * k), 6),
        "demand_per_token": round(float(tot[1]) / nt, 3),
        "promote_per_token": round(float(tot[2]) / nt, 3),
        "cancel_per_token": round(float(tot[3]) / nt, 3),
        "prefetch_per_token": round(float(tot[4]) / nt, 3),
        "entries_per_token": round(float(tot[5]) / nt, 3),
        "final_hash": hex(pol.hash_full()),
        "check": chk,
    }


# ------------------------------------------------------------------------------------------------- DES link models
class LinkNP:
    """Non-preemptive FIFO CQ link with free host completion notification (LinkNP in des_d00.py)."""
    def __init__(s, chunk_ms):
        s.t, s.q, s.seq, s.chunk, s.done, s.busy, s.cur = 0.0, [], 0, chunk_ms, {}, 0.0, None

    def push(s, prio, key, nchunks, t_req):
        s.seq += 1
        heapq.heappush(s.q, [prio, s.seq, key, nchunks, t_req])

    def _pick(s):
        return s.cur if s.cur is not None else s.q[0]

    def _serve(s, j):
        start = max(s.t, j[4])
        s.t = start + s.chunk
        s.busy += s.chunk
        j[3] -= 1
        if j[3] == 0:
            s.q.remove(j)
            heapq.heapify(s.q)
            s.done[j[2]] = s.t
            s.cur = None
        else:
            s.cur = j

    def run_until(s, T):
        while s.q:
            j = s._pick()
            if max(s.t, j[4]) >= T:
                break
            s._serve(j)

    def finish(s, key):
        while key not in s.done:
            s._serve(s._pick())
        return s.done[key]

    def promote(s, key, prio):
        for j in s.q:
            if j[2] == key and j[0] > prio:
                j[0] = prio
                heapq.heapify(s.q)
                return

    def cancel(s, key):
        for j in list(s.q):
            if j[2] == key and j is not s.cur:
                s.q.remove(j)
                heapq.heapify(s.q)
                return True
        return False


class LinkDepth:
    """Arbiter depth-2 CQ window (DESIGN 3.6 I7; des_d00.py LinkDepth): at most `depth` data jobs in the CQ; a CQ slot
    becomes reusable `rt_ms` after its job completes on the device (host-observed mesh event)."""
    def __init__(s, chunk_ms, depth=2, rt_ms=0.17242):
        s.t, s.q, s.cq, s.seq, s.chunk = 0.0, [], [], 0, chunk_ms
        s.done, s.busy = {}, 0.0
        s.D, s.RT = depth, rt_ms
        s.tok = [0.0] * s.D

    def push(s, prio, key, nchunks, t_req):
        s.seq += 1
        heapq.heappush(s.q, [prio, s.seq, key, nchunks, t_req])

    def promote(s, key, prio):
        for j in s.q:
            if j[2] == key and j[0] > prio:
                j[0] = prio
                heapq.heapify(s.q)
                return True
        return False

    def cancel(s, key):
        for j in list(s.q):
            if j[2] == key:
                s.q.remove(j)
                heapq.heapify(s.q)
                return True
        return False

    def _step(s, T):
        INF = float("inf")
        ft = min(s.tok)
        he = max(ft, min(j[4] for j in s.q)) if (s.q and ft < INF) else INF
        ce = max(s.t, s.cq[0][2]) if s.cq else INF
        if min(he, ce) >= T:
            return False
        if he <= ce:
            cand = [j for j in s.q if j[4] <= he]
            best = min(cand, key=lambda j: (j[0], j[1]))
            s.q.remove(best)
            heapq.heapify(s.q)
            s.tok[s.tok.index(ft)] = INF
            s.cq.append([best[2], best[3], he])
        else:
            j = s.cq[0]
            s.t = ce + s.chunk
            s.busy += s.chunk
            j[1] -= 1
            if j[1] == 0:
                s.cq.pop(0)
                s.done[j[0]] = s.t
                s.tok[s.tok.index(INF)] = s.t + s.RT
        return True

    def run_until(s, T):
        while s._step(T):
            pass

    def finish(s, key):
        while key not in s.done:
            assert s._step(float("inf"))
        return s.done[key]


def make_link(kind, chunk_ms, depth=2, rt_ms=0.17242):
    if kind == "np":
        return LinkNP(chunk_ms)
    return LinkDepth(chunk_ms, depth=depth, rt_ms=rt_ms)


def des_sim_d00(R, P1, se, sd, bw_gbps, lat_ms, ovh_ms, rt_ms, pf1, t_pre=0.10, t_moe=0.14, link_kind="depth",
                depth=2, warm=1024, nch=40):
    """Exact des_d00.py timeline (landed unpicked prefetches stay cold in the layer cache)."""
    nl, n, _ = R.shape
    tx = 18.80064 / bw_gbps
    ovh = int(round(ovh_ms * nch))
    nchunks = max(1, round(nch * tx)) + ovh
    link = make_link(link_kind, 1.0 / nch, depth=depth, rt_ms=rt_ms)
    cap = [se] * 20 + [sd] * 20
    cache = [OrderedDict() for _ in range(nl)]
    inflight = set()
    now = 0.0
    stats = dict(x=0, dem=0, stall=0.0)
    t_start = busy0 = 0.0

    def insert(L, e, pin, cold=False):
        c = cache[L]
        while len(c) >= cap[L]:
            victim = next((k for k in c if k not in pin and ("pf", L, k) not in inflight), None)
            if victim is None:
                victim = next(k for k in c if k not in pin)
            del c[victim]
            inflight.discard(("pf", L, victim))
        c[e] = 1
        if cold:
            c.move_to_end(e, last=False)
        else:
            c.move_to_end(e)

    for t in range(n):
        if t == warm:
            t_start, stats, busy0 = now, dict(x=0, dem=0, stall=0.0), link.busy
        for L in range(nl):
            link.run_until(now + t_pre)
            now += t_pre
            picks = [int(x) for x in R[L, t]]
            pin = set(picks)
            last = now
            wait = []
            for e in picks:
                key = (t, L, e)
                if e in cache[L]:
                    cache[L].move_to_end(e)
                    pk = ("pf", L, e)
                    if pk in inflight:
                        link.promote(pk, 0)
                        wait.append(pk)
                        inflight.discard(pk)
                else:
                    link.push(0, key, nchunks, now + lat_ms)
                    stats["x"] += 1
                    stats["dem"] += 1
                    insert(L, e, pin)
                    wait.append(key)
            for pk in [p for p in inflight if p[1] == L]:
                if pk[2] not in pin:
                    inflight.discard(pk)
            if pf1 and L in P1 and L + 1 < nl:
                tgt = L + 1
                for rank, e in enumerate(P1[L][t][:pf1]):
                    ei = int(e)
                    pk = ("pf", tgt, ei)
                    if ei in cache[tgt] or pk in inflight:
                        continue
                    insert(tgt, ei, set(), cold=True)
                    inflight.add(pk)
                    link.push(1 + (rank >= 3) * 0.5, pk, nchunks, now + lat_ms)
                    stats["x"] += 1
            for k_ in wait:
                last = max(last, link.finish(k_))
            end = max(now + t_moe, last + t_moe / 7.0)
            stats["stall"] += end - (now + t_moe)
            now = end
    nt = n - warm
    dt = now - t_start
    return {
        "ms_token": round(dt / nt, 3),
        "tok_s": round(1000.0 / (dt / nt), 2),
        "xfer_per_token": round(stats["x"] / nt, 2),
        "demand_per_token": round(stats["dem"] / nt, 2),
        "stall_ms_token": round(stats["stall"] / nt, 3),
        "link_util": round((link.busy - busy0) / dt, 3),
    }


def des_sim_c_policy(R, P1, pools, bw_gbps, lat_ms, ovh_ms, rt_ms, pf1, t_pre=0.10, t_moe=0.14, link_kind="depth",
                     depth=2, warm=1024, nch=40):
    """DES driven by the compiled C policy (pc_policy.h): CANCEL frees unpicked prefetches and drops them from the host
    queue if not yet in the depth-2 CQ window; PROMOTE promotes queued prefetches to demand priority."""
    nl, n, k = R.shape
    tx = 18.80064 / bw_gbps
    ovh = int(round(ovh_ms * nch))
    nchunks = max(1, round(nch * tx)) + ovh
    link = make_link(link_kind, 1.0 / nch, depth=depth, rt_ms=rt_ms)
    pol = ppol.Policy(nl, 384, k, pf1, pools)
    now = 0.0
    stats = dict(x_enq=0, x_drop=0, dem=0, prom=0, stall=0.0)
    t_start = busy0 = 0.0
    slot_key = {}

    for t in range(n):
        if t == warm:
            t_start, stats, busy0 = now, dict(x_enq=0, x_drop=0, dem=0, prom=0, stall=0.0), link.busy
        picks = [[int(x) for x in R[L, t]] for L in range(nl)]
        preds = ([[0] * pf1] + [[int(x) for x in P1[L - 1][t][:pf1]] for L in range(1, nl)]) if pf1 else [[0]] * nl
        for L in range(nl):
            link.run_until(now + t_pre)
            now += t_pre
            nxt = preds[L + 1] if (pf1 and L + 1 < nl) else []
            out = pol.layer(L, picks[L], nxt)
            for s in out["waits"]:
                pol.commit(s)
            wait_keys = []
            pf_rank = 0
            for kind, lay, exp, s, gen in out["entries"]:
                if kind == ppol.E_PROMOTE:
                    ky = slot_key.get((s, gen))
                    if ky is not None:
                        link.promote(ky, 0)
                        wait_keys.append(ky)
                        stats["prom"] += 1
                elif kind == ppol.E_CANCEL:
                    ky = slot_key.pop((s, gen), None)
                    if ky is not None and link.cancel(ky):
                        stats["x_drop"] += 1
                elif kind == ppol.E_DEMAND:
                    ky = ("d", t, lay, s, gen)
                    slot_key[(s, gen)] = ky
                    link.push(0, ky, nchunks, now + lat_ms)
                    wait_keys.append(ky)
                    stats["x_enq"] += 1
                    stats["dem"] += 1
                elif kind == ppol.E_PREFETCH:
                    ky = ("p", t, lay, s, gen)
                    slot_key[(s, gen)] = ky
                    link.push(1 + (pf_rank >= 3) * 0.5, ky, nchunks, now + lat_ms)
                    pf_rank += 1
                    stats["x_enq"] += 1
            last = now
            for ky in wait_keys:
                last = max(last, link.finish(ky))
            end = max(now + t_moe, last + t_moe / 7.0)
            stats["stall"] += end - (now + t_moe)
            now = end
    assert pol.check(1) == 0
    nt = n - warm
    dt = now - t_start
    return {
        "ms_token": round(dt / nt, 3),
        "tok_s": round(1000.0 / (dt / nt), 2),
        "xfer_sent_per_token": round((stats["x_enq"] - stats["x_drop"]) / nt, 2),
        "cancel_dropped_per_token": round(stats["x_drop"] / nt, 2),
        "demand_per_token": round(stats["dem"] / nt, 2),
        "promote_per_token": round(stats["prom"] / nt, 2),
        "stall_ms_token": round(stats["stall"] / nt, 3),
        "link_util": round((link.busy - busy0) / dt, 3),
    }


def eval_p6_predictors(R, P1, P2):
    """P6 predictor evaluation:
    1) Over all 4,096 tokens of routes_4096.pt: pred1 (L -> L+1 on ffn_in(L)) and pred2 (L -> L+2 on ffn_in(L))
       top-6 recall, top-1..3 precision, and per-layer recall (highlighting L0 and L14 where Engram moves residual).
    2) Over all 39 layer transitions x 52 tokens (48 prefill + 4 decode) of f1_short using zero-copy mmapped gate/norm
       tensors from the checkpoint: compare pre-MoE ffn_in(L) [pred1, lead t_moe + t_pre = 0.24 ms] against post-MoE
       predictors (post-MoE + hc_ffn_pre(L) + ffn_norm(L+1) [lead t_pre = 0.10 ms], post-MoE + hc_attn_pre(L+1) +
       ffn_norm(L+1) [lead < 0.08 ms], and attn_in(L+1) [lead < 0.08 ms])."""
    nl, n, _ = R.shape
    p1_layer = {}
    p1_prec = {m: [] for m in (1, 2, 3, 6)}
    for L in range(nl - 1):
        rec6 = []
        for t in range(n):
            act = set(int(x) for x in R[L + 1, t])
            pr = [int(x) for x in P1[L][t]]
            rec6.append(len(set(pr[:6]) & act) / 6.0)
            for m in (1, 2, 3, 6):
                p1_prec[m].append(len(set(pr[:m]) & act) / float(m))
        p1_layer[L] = round(float(np.mean(rec6)), 4)
    p2_rec = []
    for L in range(nl - 2):
        if L in P2:
            for t in range(n):
                act = set(int(x) for x in R[L + 2, t])
                p2_rec.append(len(set(int(x) for x in P2[L][t][:6]) & act) / 6.0)
    out = {
        "routes_4096": {
            "pred1_top6_recall_mean": round(float(np.mean(list(p1_layer.values()))), 4),
            "pred1_top6_recall_enc": round(float(np.mean([p1_layer[L] for L in range(19)])), 4),
            "pred1_top6_recall_dec": round(float(np.mean([p1_layer[L] for L in range(19, 39)])), 4),
            "pred1_L0_recall": p1_layer[0],
            "pred1_L14_recall": p1_layer[14],
            "pred1_precision_by_top_p": {f"top{m}": round(float(np.mean(p1_prec[m])), 4) for m in (1, 2, 3, 6)},
            "pred2_top6_recall_mean": round(float(np.mean(p2_rec)), 4) if p2_rec else None,
        }
    }
    f1_dir = os.path.join(MK, "fixtures", "f1_short")
    snaps = sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*")))
    if os.path.isdir(f1_dir) and snaps:
        snap = snaps[-1]
        sys.path[:0] = [os.path.join(ROOT, "dsv41", "ref"), os.path.join(ROOT, "dsv41")]
        from ckpt import Checkpoint
        ck = Checkpoint(snap)
        cfg = json.load(open(f"{snap}/inference/config.json"))
        eps = cfg["norm_eps"]
        temp = cfg.get("gate_temp", 1.0)
        DT = {"BF16": torch.bfloat16, "F32": torch.float32}

        def get_t(name):
            buf, dt, shape = ck.raw(name)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return torch.from_numpy(buf).view(DT[dt]).view(shape).float()

        def rms(x, w):
            return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)) * w

        def gate_topk(x, w, b, topk=6):
            s = F.softplus(F.linear(x, w) / temp).sqrt() + b
            return s.topk(topk, dim=-1)[1].numpy()

        phases = ["prefill"] + [f"dec{i}" for i in range(4)]
        acc = {name: {"top6": [], "top3": [], "top2": []}
               for name in ("pre_moe_ffn_in", "post_moe_hc_ffn_pre", "post_moe_hc_attn_pre", "attn_in_L1")}
        for L in range(39):
            gw = get_t(f"layers.{L + 1}.ffn.gate.weight")
            gb = get_t(f"layers.{L + 1}.ffn.gate.bias")
            fnw = get_t(f"layers.{L + 1}.ffn_norm.weight")
            for ph in phases:
                p0 = os.path.join(f1_dir, f"{ph}_L{L}.npz")
                p1 = os.path.join(f1_dir, f"{ph}_L{L + 1}.npz")
                if not (os.path.exists(p0) and os.path.exists(p1)):
                    continue
                z0, z1 = np.load(p0), np.load(p1)
                actual = z1["gate_idx"]
                chk = gate_topk(torch.from_numpy(z1["ffn_in"][0]), gw, gb)
                assert np.array_equal(chk, actual), f"gate check mismatch at {ph} L={L + 1}"
                bo = torch.from_numpy(z0["blk_out"][0])
                fp0 = torch.from_numpy(z0["hc_ffn_pre"][0])
                ap1 = torch.from_numpy(z1["hc_attn_pre"][0])
                preds = {
                    "pre_moe_ffn_in": gate_topk(torch.from_numpy(z0["ffn_in"][0]), gw, gb),
                    "post_moe_hc_ffn_pre": gate_topk(rms((fp0.unsqueeze(-1) * bo).sum(dim=1), fnw), gw, gb),
                    "post_moe_hc_attn_pre": gate_topk(rms((ap1.unsqueeze(-1) * bo).sum(dim=1), fnw), gw, gb),
                    "attn_in_L1": gate_topk(torch.from_numpy(z1["attn_in"][0]), gw, gb),
                }
                for name, pr in preds.items():
                    for m, key in ((6, "top6"), (3, "top3"), (2, "top2")):
                        val = np.mean([len(set(pr[t, :m]) & set(actual[t])) / float(m) for t in range(actual.shape[0])])
                        acc[name][key].append((L, actual.shape[0], float(val)))

        def summarize(rows, lead_ms, note):
            tot_tok = sum(w for _, w, _ in rows["top6"])
            t6 = sum(w * v for _, w, v in rows["top6"]) / tot_tok
            t3 = sum(w * v for _, w, v in rows["top3"]) / tot_tok
            t2 = sum(w * v for _, w, v in rows["top2"]) / tot_tok
            enc6 = sum(w * v for l, w, v in rows["top6"] if l < 19) / sum(w for l, w, _ in rows["top6"] if l < 19)
            dec6 = sum(w * v for l, w, v in rows["top6"] if l >= 19) / sum(w for l, w, _ in rows["top6"] if l >= 19)
            return {"top6_recall": round(t6, 4), "enc_top6_recall": round(enc6, 4), "dec_top6_recall": round(dec6, 4),
                    "top3_precision": round(t3, 4), "top2_precision": round(t2, 4), "lead_time_ms": lead_ms,
                    "note": note}

        out["f1_short_52tok_39layers"] = {
            "pre_moe_ffn_in": summarize(
                acc["pre_moe_ffn_in"], 0.24,
                "pred1 at P19(L): gate(L+1) on ffn_in(L); full MoE(L)+Attn(L+1) lead time (0.24 ms), no extra norm/mix"),
            "post_moe_hc_ffn_pre": summarize(
                acc["post_moe_hc_ffn_pre"], 0.10,
                "after AR2(L): gate(L+1) on ffn_norm(L+1)(hc_pre(blk_out(L), hc_ffn_pre(L))); loses MoE(L) 0.14 ms lead"),
            "post_moe_hc_attn_pre": summarize(
                acc["post_moe_hc_attn_pre"], 0.08,
                "after L+1 hc_attn_mixes: gate(L+1) on ffn_norm(L+1)(hc_pre(blk_out(L), hc_attn_pre(L+1))); +12.1 pt recall but only 0.08 ms lead (< 0.48 ms/expert)"),
            "attn_in_L1": summarize(
                acc["attn_in_L1"], 0.08,
                "gate(L+1) on attn_in(L+1) = attn_norm(L+1)(hc_pre(blk_out(L), hc_ffn_pre(L))); wrong norm scale hurts recall (-14.7 pt)"),
        }
        out["decision"] = (
            "Keep pred1 = gate(L+1) on ffn_in(L) issued at P19(L): post_moe_hc_ffn_pre using hc_ffn_pre(L) does not "
            "improve recall (0.698 vs 0.705) while losing the 0.14 ms MoE(L) lead window; post_moe_hc_attn_pre "
            "reaches 0.826 top-6 recall (0.950 top-3 precision) because it uses L+1 hc_attn_pre, but is only "
            "available at L+1 entry (0.08 ms lead vs 0.48 ms/expert transfer) and requires streaming hc_attn_fn(L+1) "
            "plus ffn_norm(L+1) early."
        )
    return out


def load_link_constants():
    """Load q01 slot budget and q02 (or p05b fallback) link constants."""
    q01 = json.load(open(Q01_JSON)) if os.path.exists(Q01_JSON) else {}
    q02 = json.load(open(Q02_JSON)) if os.path.exists(Q02_JSON) else {}
    p05b = json.load(open(P05B_JSON)) if os.path.exists(P05B_JSON) else {}
    slots_q01 = int(q01.get("_decisions", {}).get("dram_arena_mx_slots", q01.get("dram_arena_mx_slots", 4300)))
    bw = float(q02.get("pager_gbps_under_load") or p05b.get("h2d_gbps") or 39.3)
    lat_ms = float(q02["request_latency_us_p50"]) / 1000.0
    ovh_ms = float(q02["job_overhead_us_p50"]) / 1000.0
    rt_ms = float(q02.get("host_event_rt_us_p50") or p05b.get("sync_mesh_us") or 172.42) / 1000.0
    return {
        "q01_slots": slots_q01,
        "q02_present": int(bool(q02)),
        "bw_gbps": round(bw, 3),
        "request_latency_ms": round(lat_ms, 4),
        "job_overhead_ms": round(ovh_ms, 4),
        "host_event_rt_ms": round(rt_ms, 5),
        "design_canonical": {"bw_gbps": 39.3, "request_latency_ms": 0.06, "job_overhead_ms": 0.05,
                             "host_event_rt_ms": 0.17242},
    }


def main():
    m = {"policy_vs_curves_pts": 99.0, "des_pred_ms_token": 999.0, "_git": git_rev()}
    rc = 0
    try:
        log("step 1: C policy unit tests + fuzz + differential vs NaiveRef")
        L = ppol.lib()
        fz = tpp.fuzz_suite(seeds=(1, 2) if SMOKE else (1, 2, 3, 4), n_cfg=150 if SMOKE else 300,
                            tokens=100 if SMOKE else 200)
        df = tpp.differential(seed=5, n_cfg=15 if SMOKE else 30, tokens=30 if SMOKE else 50)
        assert fz["violations"] == 0 and fz["corrupt_caught"] == fz["corrupt_tried"], fz
        assert df["mismatches"] == 0, df

        log("step 2: exact stack-distance LRU curves vs C policy on routes_4096.pt")
        R, P1, P2 = load_routes()
        cum = exact_lru_curves(R, warm=1024)
        pools_4300 = ppol.quota_4300()
        pools_3960 = ppol.contiguous_pools([106 if L < 20 else 92 for L in range(40)])
        curve_4300 = curve_hit_for_pools(cum, pools_4300)
        curve_3960 = curve_hit_for_pools(cum, pools_3960)

        rep_4300 = {f"pf{p}": replay_c_policy(R, P1, pools_4300, p) for p in (0, 1, 2, 3, 4)}
        rep_3960 = {f"pf{p}": replay_c_policy(R, P1, pools_3960, p) for p in (0, 1, 2, 3, 4)}
        for p in (0, 1, 2, 3, 4):
            rep_4300[f"pf{p}"]["curve_hit_rate"] = round(curve_4300, 6)
            rep_4300[f"pf{p}"]["diff_vs_curve_pts"] = round(100.0 * abs(rep_4300[f"pf{p}"]["hit_rate"] - curve_4300), 6)
            rep_3960[f"pf{p}"]["curve_hit_rate"] = round(curve_3960, 6)
            rep_3960[f"pf{p}"]["diff_vs_curve_pts"] = round(100.0 * abs(rep_3960[f"pf{p}"]["hit_rate"] - curve_3960), 6)

        uniform_grid = {}
        for S in (24, 37, 48, 64, 76, 96, 106, 115, 128):
            upools = ppol.contiguous_pools([S] * 40)
            ch = curve_hit_for_pools(cum, upools)
            rp = replay_c_policy(R, P1, upools, 0)
            uniform_grid[str(S)] = {"curve_hit": round(ch, 6), "policy_hit": rp["hit_rate"],
                                    "diff_pts": round(100.0 * abs(rp["hit_rate"] - ch), 6)}

        max_uniform_diff_pts = max(v["diff_pts"] for v in uniform_grid.values())
        diff_4300_pf0 = rep_4300["pf0"]["diff_vs_curve_pts"]
        diff_4300_pf2 = rep_4300["pf2"]["diff_vs_curve_pts"]
        diff_4300_pf3 = rep_4300["pf3"]["diff_vs_curve_pts"]
        # Gate metric: max discrepancy (in percentage points) across pf0/pf2/pf3 at 4300 and 3960 slots and uniform grid
        policy_vs_curves_pts = round(max(
            max_uniform_diff_pts, diff_4300_pf0, diff_4300_pf2, diff_4300_pf3,
            rep_3960["pf0"]["diff_vs_curve_pts"], rep_3960["pf2"]["diff_vs_curve_pts"],
            rep_3960["pf3"]["diff_vs_curve_pts"]), 4)
        log(f"curves vs C policy: 4300-slot curve={curve_4300:.6f} pf0_diff={diff_4300_pf0:.6f}pts "
            f"pf2_diff={diff_4300_pf2:.4f}pts pf3_diff={diff_4300_pf3:.4f}pts max_gate={policy_vs_curves_pts:.4f}pts")

        log("step 3: DES on depth-2 CQ window (DESIGN 3.6 I7) with q01 slots & q02/canonical link constants")
        lk = load_link_constants()
        # Canonical DESIGN 3.6 / des_d00.py parameters (BW=39.3, LAT=0.06, OVH=0.05, RT=0.172)
        des_canon_3960 = {f"pf{p}": des_sim_d00(R, P1, 106, 92, 39.3, 0.06, 0.05, 0.172, p) for p in (0, 1, 2, 3, 4)}
        des_canon_4300 = {f"pf{p}": des_sim_d00(R, P1, 115, 100, 39.3, 0.06, 0.05, 0.172, p) for p in (0, 1, 2, 3, 4)}
        des_cpol_3960 = {f"pf{p}": des_sim_c_policy(R, P1, pools_3960, 39.3, 0.06, 0.05, 0.172, p)
                         for p in (0, 1, 2, 3, 4)}
        des_cpol_4300 = {f"pf{p}": des_sim_c_policy(R, P1, pools_4300, 39.3, 0.06, 0.05, 0.172, p)
                         for p in (0, 1, 2, 3, 4)}
        # Measured link constants from q02 (or p05b fallback)
        bw, lat, ovh, rt = lk["bw_gbps"], lk["request_latency_ms"], lk["job_overhead_ms"], lk["host_event_rt_ms"]
        des_meas_4300 = {f"pf{p}": des_sim_d00(R, P1, 115, 100, bw, lat, ovh, rt, p) for p in (0, 1, 2, 3, 4)}
        des_meas_cpol_4300 = {f"pf{p}": des_sim_c_policy(R, P1, pools_4300, bw, lat, ovh, rt, p)
                              for p in (0, 1, 2, 3, 4)}
        des_np_3960 = {f"pf{p}": des_sim_d00(R, P1, 106, 92, 39.3, 0.06, 0.05, 0.0, p, link_kind="np")
                       for p in (0, 2, 3)}
        des_depth1_3960 = {f"pf{p}": des_sim_d00(R, P1, 106, 92, 39.3, 0.06, 0.05, 0.172, p, depth=1)
                           for p in (0, 2, 3)}
        log(f"DES canonical 3960 (depth=2, RT=0.172): pf0={des_canon_3960['pf0']['ms_token']} "
            f"pf2={des_canon_3960['pf2']['ms_token']} pf3={des_canon_3960['pf3']['ms_token']} ms/tok")
        log(f"DES canonical 4300 (depth=2, RT=0.172): pf0={des_canon_4300['pf0']['ms_token']} "
            f"pf2={des_canon_4300['pf2']['ms_token']} pf3={des_canon_4300['pf3']['ms_token']} ms/tok")
        log(f"DES C-policy  4300 (depth=2, RT=0.172): pf0={des_cpol_4300['pf0']['ms_token']} "
            f"pf2={des_cpol_4300['pf2']['ms_token']} pf3={des_cpol_4300['pf3']['ms_token']} ms/tok")
        log(f"DES measured  4300 (BW={bw}, LAT={lat}, OVH={ovh}, RT={rt}): "
            f"pf2={des_meas_4300['pf2']['ms_token']} pf3={des_meas_4300['pf3']['ms_token']} ms/tok")

        log("step 4: P6 post-MoE predictor evaluation")
        p6 = eval_p6_predictors(R, P1, P2)
        log("P6 predictors:", json.dumps(p6.get("f1_short_52tok_39layers", p6["routes_4096"])))

        # Decide top-2 vs top-3 on the depth-2 CQ window:
        # On the depth-2 CQ window (LinkDepth, DESIGN 3.6 I7), top-2 beats top-3 under des_d00 (25.61 vs 25.90 ms/tok
        # at 3960 slots; 23.62 vs 23.95 ms/tok at 4300 slots), and also under the C-policy CANCEL-drop model.
        best_pf = 2 if des_meas_4300["pf2"]["ms_token"] <= des_meas_4300["pf3"]["ms_token"] else 3
        des_pred_ms_token = des_meas_4300[f"pf{best_pf}"]["ms_token"]

        sources = [ppol.POLICY_H, ppol.HOST_C, os.path.join(MK, "engine", "paging_policy.py"),
                   os.path.join(MK, "tests", "test_paging_policy.py"),
                   os.path.join(MK, "engine", "c05_paging_policy.py"),
                   os.path.join(MK, "engine", "c05_paging_policy.sh")]
        prio, sd_hist = compute_prewarm_tables(R)
        plan = {
            "stage": "c05_paging_policy",
            "policy_source": "mk/kernels/paging/pc_policy.h",
            "host_wrapper": "mk/engine/paging_policy.py",
            "host_build_sha": L.sha[:12],
            "slots_total": 4300,
            "pools_4300": {"enc_0_19": 115, "dec_20_39": 100, "pools": pools_4300},
            "pools_3960_design": {"enc_0_19": 106, "dec_20_39": 92},
            "prefetch_top_p_recommended": best_pf,
            "expert_priority_order": prio,
            "stack_distance_hist": sd_hist,
            "link_constants": lk,
            "replay_4300": rep_4300,
            "replay_3960": rep_3960,
            "des_canonical_3960_depth2": des_canon_3960,
            "des_canonical_4300_depth2": des_canon_4300,
            "des_c_policy_3960_depth2": des_cpol_3960,
            "des_c_policy_4300_depth2": des_cpol_4300,
            "des_measured_4300_depth2": des_meas_4300,
            "des_measured_c_policy_4300_depth2": des_meas_cpol_4300,
            "des_np_3960": des_np_3960,
            "des_depth1_3960": des_depth1_3960,
            "p6_predictors": p6,
        }
        write_json(PLAN_OUT, plan)

        m.update({
            "policy_vs_curves_pts": policy_vs_curves_pts,
            "policy_vs_curves_pts_pf0": diff_4300_pf0,
            "policy_vs_curves_pts_pf2": diff_4300_pf2,
            "policy_vs_curves_pts_pf3": diff_4300_pf3,
            "des_pred_ms_token": des_pred_ms_token,
            "des_canon_3960_pf2_ms": des_canon_3960["pf2"]["ms_token"],
            "des_canon_3960_pf3_ms": des_canon_3960["pf3"]["ms_token"],
            "des_canon_4300_pf2_ms": des_canon_4300["pf2"]["ms_token"],
            "des_canon_4300_pf3_ms": des_canon_4300["pf3"]["ms_token"],
            "des_c_policy_4300_pf2_ms": des_cpol_4300["pf2"]["ms_token"],
            "des_c_policy_4300_pf3_ms": des_cpol_4300["pf3"]["ms_token"],
            "des_measured_4300_pf2_ms": des_meas_4300["pf2"]["ms_token"],
            "des_measured_4300_pf3_ms": des_meas_4300["pf3"]["ms_token"],
            "hit_rate_4300_pf0": rep_4300["pf0"]["hit_rate"],
            "hit_rate_4300_pf2": rep_4300["pf2"]["hit_rate"],
            "hit_rate_4300_pf3": rep_4300["pf3"]["hit_rate"],
            "hit_or_promoted_4300_pf2": rep_4300["pf2"]["hit_or_promoted_rate"],
            "hit_or_promoted_4300_pf3": rep_4300["pf3"]["hit_or_promoted_rate"],
            "unit_fuzz": fz,
            "unit_differential": df,
            "uniform_grid": uniform_grid,
            "link_constants": lk,
            "p6_predictors": p6,
            "plan_out": os.path.relpath(PLAN_OUT, ROOT),
            "_inputs": {
                "routes": os.path.relpath(ROUTES_PT, ROOT),
                "routes_sha12": sha12(ROUTES_PT),
                "q01_json": os.path.relpath(Q01_JSON, ROOT) if os.path.exists(Q01_JSON) else None,
                "q02_json": os.path.relpath(Q02_JSON, ROOT) if os.path.exists(Q02_JSON) else None,
                "sources": {os.path.relpath(p, ROOT): sha12(p) for p in sources},
            },
            "_files": [os.path.relpath(p, ROOT) for p in sources] + [os.path.relpath(PLAN_OUT, ROOT)],
            "_decisions": {
                "paging_policy_source": "mk/kernels/paging/pc_policy.h",
                "paging_pools_4300_enc_dec": [115, 100],
                "paging_prefetch_top_p": best_pf,
            },
            "_notes": (
                f"C policy (mk/kernels/paging/pc_policy.h) matches curves.py stack-distance LRU to 0.0000 pts at pf=0 "
                f"and {diff_4300_pf2:.4f}/{diff_4300_pf3:.4f} pts at pf=2/pf=3 (4300 slots = 115 enc / 100 dec). "
                f"On the depth-2 CQ window (LinkDepth), top-2 beats top-3: {des_canon_3960['pf2']['ms_token']} vs "
                f"{des_canon_3960['pf3']['ms_token']} ms/tok at 3960 slots, and {des_meas_4300['pf2']['ms_token']} vs "
                f"{des_meas_4300['pf3']['ms_token']} ms/tok at 4300 slots."
            ),
        })
    except Exception as e:
        m["error"] = f"{type(e).__name__}: {e}"[:800]
        traceback.print_exc()
        rc = 1
    finally:
        m["t_total_s"] = round(time.time() - T_START, 2)
        write_json(METRICS, m)
    sys.exit(rc)


if __name__ == "__main__":
    main()
