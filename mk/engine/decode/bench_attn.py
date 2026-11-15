#!/usr/bin/env python3
"""Device time of the attention sublayer (dsv41/tt attn.py / csa.py decode), real weights, on the 8-chip mesh.

Each measurement is one trace holding the op sequence R times, replayed N times with one sync at the end; the
per-execute floor is removed by fitting R = 1 and R = 4 (marginal = (t4 - t1) / 3). The whole-model row runs the
attention of all 40 layers in layer order inside ONE trace (sources publish to their reuse layers exactly as in the
decode trace), so it is the attention share of a token. Inputs are random: timing only, no accuracy claim.

Run: mk/harness/tools/tt_run.sh --dev mk/engine/decode/bench_attn.py [--pos 300,600] [--parts 3,21] [--json OUT]
Env switches are read by dsv41/tt as usual (pass them with --set K=V on tt_run.sh or the units mechanism).
"""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(MK, "engine"))
N = 40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", default="300,600")
    ap.add_argument("--parts", default="3,21", help="layers to break down op by op")
    ap.add_argument("--json", default="")
    ap.add_argument("--set", action="append", default=[], metavar="K=V", help="env switch set before the engine loads")
    ap.add_argument("--configs", default="", help="whole-40 timing under runtime switch sets, e.g. base,ar,ar+sel,ar+sel+fast,ar+sel+fast+masked")
    args = ap.parse_args()
    for kv in args.set:
        k, v = kv.split("=", 1); os.environ[k] = v
    from live_model import _ensure_paths
    _ensure_paths()
    import torch
    import ttnn
    from mesh import open_mesh, close_mesh, to_dev, mm, mm1, rms_norm
    from model import Model
    from attn import StepCtx, all_reduce_sum
    import attn as attn_mod
    from csa import Shared
    from rope_cache_op import rope_reshape_q1, rope_reshape_o1, cache_write_1, attn_softmax_1

    torch.manual_seed(0)                                  # same random caches in every run (softmax cost depends on the data)
    dev = open_mesh(trace_region_mb=256)
    m = Model(dev, max_ctx=1024, pool_slots=None)
    for l in m.layers:                                   # decode state without a prefill: zero caches
        if l.mode == "full":
            l.attn.ckv = to_dev(dev, torch.randn(1, 1, l.attn.nmax, 512))   # random, so selections and softmaxes are not degenerate
            l.attn.ik = to_dev(dev, torch.randn(1, 1, l.attn.nmax, 128))
    for l in m.layers:
        l.attn.win = to_dev(dev, torch.randn(1, 1, 128, 512))
    h = to_dev(dev, torch.randn(1, 1, 1, 5120))
    res = {}

    def run_trace(fn, R):
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(R):
            fn()
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ts = []
        for _ in range(3):
            ttnn.synchronize_device(dev)
            t = time.perf_counter()
            for _ in range(N):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            ts.append((time.perf_counter() - t) / N)
        ttnn.release_trace(dev, tid)
        return statistics.median(ts) * 1e6

    def measure(label, fn, R=4):
        fn(); ttnn.synchronize_device(dev)               # compile + lazy allocations before any capture
        t1 = run_trace(fn, 1)
        tR = run_trace(fn, R)
        marg = (tR - t1) / (R - 1)
        res[label] = {"us": round(marg, 1), "trace1_us": round(t1, 1)}
        print(f"[attn] {label:52s} {marg:8.1f} us   (one-shot trace {t1:7.1f})", flush=True)
        return marg

    measure("floor: one tile copy", lambda: ttnn.copy(h, h), R=4)
    for pos in [int(p) for p in args.pos.split(",") if p]:
        ctx = StepCtx(dev, pos, m.layers[0].attn.angles, m.layers[2].attn.angles, m.layers[2].attn.nmax, m.layers[20].attn.nmax)
        sh = Shared(); sh.uniform = True; sh.fast_short = True
        m.shared = sh

        def one(L):
            l = m.layers[L]
            return l.attn.decode_window(h, pos, ctx) if l.mode is None else l.attn.decode(h, pos, sh, ctx)

        def all40():
            for L in range(len(m.layers)):
                one(L)
        all40(); ttnn.synchronize_device(dev)
        t1 = run_trace(all40, 1)
        res[f"pos{pos} all 40 layers"] = {"us": round(t1, 1), "per_layer_us": round(t1 / 40, 1)}
        print(f"[attn] pos {pos}: all 40 attention sublayers in one trace {t1:9.1f} us = {t1 / 40:7.1f} us/layer", flush=True)
        import csa as csa_mod
        import rope_cache_op as rco
        SW = {"ar": (attn_mod, "AR_SMALL"), "sel": (csa_mod, "ATTN_SELECT"), "fast": (rco, "SM_FAST"), "masked": (csa_mod, "ATTN_MASKED"),
              "p32": (attn_mod, "ATTN_P32"), "rows": (attn_mod, "ATTN_ROWS"), "split": (rco, "SPLIT4"), "fold": (attn_mod, "AR_FOLD")}
        cfgs = [c for c in args.configs.split(",") if c]
        if "fold" in args.configs and pos == int(args.pos.split(",")[0]):
            from mesh import chip, rel_err
            from rope_cache_op import fold_row, unfold_row
            for w_ in (5120, 1024):
                xr = to_dev(dev, torch.randn(1, 1, 1, w_))
                e1 = float((chip(fold_row(xr)) - chip(ttnn.reshape(xr, (1, 1, 32, w_ // 32)))).abs().max())
                e2 = float((chip(unfold_row(fold_row(xr))) - chip(xr)).abs().max())
                attn_mod.AR_FOLD = True; a_ = chip(attn_mod.all_reduce_small(xr)); attn_mod.AR_FOLD = False
                e3 = float((a_ - chip(attn_mod.all_reduce_small(xr))).abs().max())
                print(f"[attn] check fold W={w_}: fold vs reshape {e1:.1e}, unfold(fold) vs x {e2:.1e}, all_reduce fold vs reshape {e3:.1e}", flush=True)
                measure(f"fold_row W={w_}", lambda xr=xr: fold_row(xr))
                fr = fold_row(xr)
                measure(f"unfold_row W={w_}", lambda fr=fr: unfold_row(fr))
                measure(f"reshape fold W={w_}", lambda xr=xr: ttnn.reshape(xr, (1, 1, 32, w_ // 32)))
                attn_mod.AR_FOLD = True
                measure(f"all_reduce_small fold W={w_}", lambda xr=xr: attn_mod.all_reduce_small(xr))
                attn_mod.AR_FOLD = False
                measure(f"all_reduce_small reshape W={w_}", lambda xr=xr: attn_mod.all_reduce_small(xr))
        if "ar+sel+fast+masked" in cfgs:
            cfgs += ["ar+sel+fast+p32", "ar+sel+fast+masked+rows", "ar+sel+fast+masked+rows+p32"]
        if "ar+sel+fast" in cfgs:
            cfgs += ["ar+sel+fast+split", "ar+sel+fast+split+masked", "ar+sel+fast+split+rows+masked", "ar+sel+fast+split+rows+masked+p32"]
        if pos == int(args.pos.split(",")[0]) and cfgs:
            # heads-as-rows vs per-head layout, whole attention output of a short-path and a window layer
            from mesh import chip, rel_err
            for L in (0, 3, 21):
                attn_mod.ATTN_ROWS = False; ref_o = chip(one(L))
                attn_mod.ATTN_ROWS = True; got_o = chip(one(L))
                attn_mod.ATTN_ROWS = False
                e = rel_err(got_o, ref_o)
                res[f"check pos{pos} L{L} rows vs heads rel"] = e
                print(f"[attn] check pos {pos} L{L}: heads-as-rows vs per-head layout rel {e:.2e}", flush=True)
        for cfg in cfgs:
            on = set() if cfg == "base" else set(cfg.split("+"))
            saved = {k: getattr(*SW[k]) for k in SW}
            for k, (mod, name) in SW.items():
                setattr(mod, name, k in on)
            if "split8" in on:
                rco.SPLIT4, rco.NPART = True, 8
            if "nofast" in cfg:
                pass
            all40(); ttnn.synchronize_device(dev)
            t1 = run_trace(all40, 1)
            res[f"pos{pos} all40 [{cfg}]"] = round(t1 / 40, 1)
            print(f"[attn] pos {pos} config [{cfg}]{' QKV' if attn_mod.QKV_FUSED else ''}: {t1 / 40:7.1f} us/layer (all 40 in one trace {t1:8.1f})", flush=True)
            for k, (mod, name) in SW.items():
                setattr(mod, name, saved[k])
            rco.NPART = 4
        if pos + 1 > 512:
            # precision of the sparse softmax paths against an fp32 host computation (L21: reuse r1, top-k mask from L20)
            from mesh import chip, rel_err, gather
            import math
            l21 = m.layers[21].attn
            cos, sin = ctx.cs_csa
            _, q = l21._q(h, cos, sin); l21._kv_pre = None
            keys = ttnn.concat([l21.win, sh.ckv], dim=2)
            sel = sh.mask_dec
            qh = gather(dev, q, 1)[0, :, 0]                                   # [64,512]
            kh = chip(keys)[0, 0]                                             # [1152,512]
            mh = chip(sel)[0, 0, 0]                                           # [1024]
            n_c = min(pos + 1, l21.nmax)
            valid = torch.cat([torch.ones(128, dtype=torch.bool), (torch.arange(l21.nmax) < n_c) & (mh > -1)])
            scr = (qh.double() @ kh.double().T) * 512 ** -0.5
            scr = scr.masked_fill(~valid[None, :], float("-inf"))
            sink = l21.sink.double().view(64, 1)
            pr = torch.cat([scr, sink], 1).softmax(1)[:, :-1]
            ref = pr @ kh.double()                                            # [64,512]
            def pv_stock():
                sc = ttnn.mul(mm(q, keys, transpose_b=True), l21.scale)
                sc = ttnn.add(sc, ttnn.concat([ctx.ring_mask, sel], dim=3))
                k_ = sc.shape[3]; pad = (-(k_ + 1)) % 256
                key = pad
                if key not in l21._pad1:
                    l21._pad1[key] = ttnn.concat([l21.sink1, to_dev(dev, torch.full((1, 64, 1, pad), -1e9), ttnn.ShardTensorToMesh(dev, dim=1))], dim=3)
                p_ = ttnn.softmax(ttnn.concat([sc, l21._pad1[key]], dim=3), dim=-1)[:, :, :, :k_]
                return mm(p_, keys)
            CKX = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                   fp32_dest_acc_en=True, packer_l1_acc=False)
            def pv_stock_exact():
                sc = ttnn.mul(mm(q, keys, transpose_b=True), l21.scale)
                sc = ttnn.add(sc, ttnn.concat([ctx.ring_mask, sel], dim=3))
                k_ = sc.shape[3]; pad = (-(k_ + 1)) % 256
                p_ = ttnn.softmax(ttnn.concat([sc, l21._pad1[pad]], dim=3), dim=-1, numeric_stable=True, compute_kernel_config=CKX)[:, :, :, :k_]
                return mm(p_, keys)
            def pv_stock_f32():
                sc = ttnn.mul(mm(q, keys, transpose_b=True, dtype=ttnn.float32), l21.scale)
                sc = ttnn.add(sc, ttnn.typecast(ttnn.concat([ctx.ring_mask, sel], dim=3), ttnn.float32))
                k_ = sc.shape[3]; pad = (-(k_ + 1)) % 256
                p_ = ttnn.softmax(ttnn.concat([sc, ttnn.typecast(l21._pad1[pad], ttnn.float32)], dim=3), dim=-1, numeric_stable=True,
                                  compute_kernel_config=CKX)[:, :, :, :k_]
                return mm(p_, keys)
            def pv_kernel(fast):
                rco.SM_FAST = fast
                sc = mm(q, keys, transpose_b=True)
                p_ = attn_softmax_1(sc, l21.sink1, ctx.pos_buf, 5, mask=sel)
                rco.SM_FAST = False
                return mm(p_, keys)
            def pv_p32():
                sc = mm(q, keys, transpose_b=True)
                p_ = attn_softmax_1(sc, l21.sink1, ctx.pos_buf, 5, mask=sel, out=rco.p32_buf(dev, sc.shape[3]))
                return mm(p_, keys)
            a = gather(dev, pv_stock(), 1)[0, :, 0].double()
            b = gather(dev, pv_kernel(False), 1)[0, :, 0].double()
            c = gather(dev, pv_kernel(True), 1)[0, :, 0].double()
            d32 = gather(dev, pv_p32(), 1)[0, :, 0].double()
            cands = [("stock softmax", a), ("masked kernel", b), ("masked kernel fast", c), ("masked kernel fp32 p", d32)]
            for tag, fn in (("stock softmax exact cfg", pv_stock_exact), ("stock softmax fp32", pv_stock_f32)):
                try:
                    cands.append((tag, gather(dev, fn(), 1)[0, :, 0].double()))
                    measure(f"pos{pos} {tag} path + p.v", fn)
                except Exception as ex:
                    print(f"[attn] {tag}: unavailable ({str(ex)[:160]})", flush=True)
            for tag, v in cands:
                e = float((v - ref).norm() / ref.norm())
                res[f"check pos{pos} L21 {tag} vs fp64 rel"] = e
                print(f"[attn] check pos {pos} L21 attention core: {tag:20s} vs fp64 host rel {e:.2e}", flush=True)
            print(f"[attn] check fast vs slow kernel max abs diff {float((b - c).abs().max()):.3e}", flush=True)
            measure(f"pos{pos} stock sparse softmax path (scale,mask,concat,softmax,slice)", lambda: pv_stock())
            measure(f"pos{pos} masked kernel softmax + p.v", lambda: pv_kernel(False))
            measure(f"pos{pos} masked kernel FAST softmax + p.v", lambda: pv_kernel(True))
            measure(f"pos{pos} masked kernel fp32-p softmax + p.v", lambda: pv_p32())
            # short path (ratio 2, 640 keys) kernel fast vs slow
            l3 = m.layers[3].attn
            _, q3 = l3._q(h, cos, sin); l3._kv_pre = None
            k3 = ttnn.concat([l3.win, sh.ckv_active], dim=2)
            def sm3(fast):
                rco.SM_FAST = fast
                p_ = attn_softmax_1(mm(q3, k3, transpose_b=True), l3.sink1, ctx.pos_buf, 4)
                rco.SM_FAST = False
                return p_
            d = float((chip(sm3(True)) - chip(sm3(False))).abs().max())
            print(f"[attn] check short-path softmax fast vs slow max abs diff {d:.3e}", flush=True)
            rco.SPLIT4 = True; sp = chip(sm3(True)); rco.SPLIT4 = False
            d = float((sp - chip(sm3(True))).abs().max())
            res[f"check pos{pos} split4 vs fast max abs"] = d
            print(f"[attn] check short-path softmax split4 vs fast max abs diff {d:.3e}", flush=True)
            _, q = l21._q(h, cos, sin); l21._kv_pre = None      # q lives in the shared q8 buffer that L3's _q just overwrote
            c = gather(dev, pv_kernel(True), 1)[0, :, 0].double()
            rco.SPLIT4 = True; spm = gather(dev, pv_kernel(True), 1)[0, :, 0].double(); rco.SPLIT4 = False
            print(f"[attn] check masked softmax split4 vs fast max abs diff {float((spm - c).abs().max()):.3e}", flush=True)
            rco.SPLIT4, rco.NPART = True, 8; spm8 = gather(dev, pv_kernel(True), 1)[0, :, 0].double(); rco.SPLIT4, rco.NPART = False, 4
            print(f"[attn] check masked softmax split8 vs fast max abs diff {float((spm8 - c).abs().max()):.3e}", flush=True)
            def sm3s():
                rco.SPLIT4 = True
                p_ = attn_softmax_1(mm(q3, k3, transpose_b=True), l3.sink1, ctx.pos_buf, 4)
                rco.SPLIT4 = False
                return p_
            measure(f"pos{pos} L3 attn_softmax_1 SPLIT4 [640]", lambda: sm3s())
            rco.NPART = 8
            measure(f"pos{pos} L3 attn_softmax_1 SPLIT8 [640]", lambda: sm3s())
            _, q3 = l3._q(h, cos, sin); l3._kv_pre = None
            rco.SPLIT4 = True; rco.NPART = 4; s4 = chip(sm3(True)); rco.NPART = 8; d8 = float((chip(sm3(True)) - s4).abs().max()); rco.SPLIT4 = False
            rco.NPART = 4
            print(f"[attn] check short-path softmax split8 vs split4 max abs diff {d8:.3e}", flush=True)
            measure(f"pos{pos} L3 attn_softmax_1 slow [640]", lambda: sm3(False))
            measure(f"pos{pos} L3 attn_softmax_1 FAST [640]", lambda: sm3(True))
            measure(f"pos{pos} L3 attn_softmax_1 fp32-p [640] + p.v", lambda: mm(attn_softmax_1(mm(q3, k3, transpose_b=True), l3.sink1, ctx.pos_buf, 4,
                                                                                     out=rco.p32_buf(dev, k3.shape[2])), k3))
            measure(f"pos{pos} L3 attn_softmax_1 bf16-p [640] + p.v", lambda: mm(sm3(True), k3))
        if pos + 1 > 512 and args.parts:
            # equivalence checks of the fused variants against the stock path (same inputs, same state)
            import csa as csa_mod
            from mesh import chip, rel_err
            was = csa_mod.ATTN_MASKED
            for L in (20, 21, 24):
                csa_mod.ATTN_MASKED = False; ref_o = chip(one(L))
                csa_mod.ATTN_MASKED = True; got_o = chip(one(L))
                res[f"check pos{pos} L{L} masked softmax rel"] = e = rel_err(got_o, ref_o)
                print(f"[attn] check pos {pos} L{L}: fused masked softmax vs stock path rel {e:.2e}", flush=True)
            csa_mod.ATTN_MASKED = was
            from rope_cache_op import topk_mask_1
            a20 = m.layers[20].attn
            qr20 = rms_norm(a20._proj(h)[0], m.layers[20].w["q_norm"]); a20._kv_pre = None
            cs = ctx.cs_csa
            isc = a20.index_scores(h, qr20, sh.ik, *cs)
            masked = ttnn.add(isc, ctx.reach[1])
            kth = ttnn.topk(masked, k=512, dim=-1, largest=True, sorted=True)[0][:, :, :, 511:512]
            ref_m = chip(ttnn.add(ttnn.mul(ttnn.sub(ttnn.ge(masked, kth), 1.0), 1e9), ctx.reach[1]))[0, 0, 0] < -1
            mbuf = to_dev(dev, torch.zeros(1, 1, 1, a20.nmax))
            got_m = chip(topk_mask_1(isc, ctx.pos_buf, 5, mbuf, 512))[0, 0, 0] < -1
            nd = int((ref_m != got_m).sum())
            res[f"check pos{pos} topk_mask_1 differing entries"] = nd
            print(f"[attn] check pos {pos}: topk_mask_1 vs stock selection: {nd} differing entries, kept {int((~got_m).sum())} vs {int((~ref_m).sum())}", flush=True)
            measure(f"pos{pos} topk_mask_1", lambda: topk_mask_1(isc, ctx.pos_buf, 5, mbuf, 512))
        kinds = {0: "window", 2: "full r2", 3: "reuse r2", 20: "full r1", 21: "reuse r1", 24: "reindex r1"}
        for L, kind in kinds.items():
            # the sources a layer reads must have published at this position: run them first, outside the measured op
            measure(f"pos{pos} L{L} ({kind}) whole", lambda L=L: one(L))
        for L in [int(x) for x in args.parts.split(",") if x]:
            l, a, w = m.layers[L], m.layers[L].attn, m.layers[L].w
            cos, sin = ctx.cs_csa if l.mode is not None else ctx.cs_win
            p = f"pos{pos} L{L} "
            qa = mm1(h, w["wq_a"], "wq_a"); qr = rms_norm(qa, w["q_norm"]); qb = mm1(qr, w["wq_b"], "wq_b")
            measure(p + "wq_a", lambda: mm1(h, w["wq_a"], "wq_a"))
            measure(p + "q_norm", lambda: rms_norm(qa, w["q_norm"]))
            measure(p + "wq_b", lambda: mm1(qr, w["wq_b"], "wq_b"))
            measure(p + "rope_reshape_q1", lambda: rope_reshape_q1(dev, qb, cos, sin))
            kv = mm1(h, w["wkv"], "wkv"); kvn = rms_norm(kv, w["kv_norm"])
            measure(p + "wkv", lambda: mm1(h, w["wkv"], "wkv"))
            measure(p + "kv_norm", lambda: rms_norm(kv, w["kv_norm"]))
            measure(p + "cache_write_1 (ring)", lambda: cache_write_1(a.win, kvn, ctx.pos_buf, 0, cos=cos, sin=sin))
            q = rope_reshape_q1(dev, qb, cos, sin)
            if l.mode is None:
                keys = a.win
            elif getattr(sh, "ckv_active", None) is not None and (pos + 1) // l.ratio <= 512:
                keys = ttnn.concat([a.win, sh.ckv_active], dim=2)
                measure(p + f"concat keys [{keys.shape[2]}]", lambda: ttnn.concat([a.win, sh.ckv_active], dim=2))
            else:
                keys = ttnn.concat([a.win, sh.ckv], dim=2)
                measure(p + f"concat keys [{keys.shape[2]}]", lambda: ttnn.concat([a.win, sh.ckv], dim=2))
            measure(p + f"q.k^T [8x{keys.shape[2]}]", lambda: mm(q, keys, transpose_b=True))
            sc = mm(q, keys, transpose_b=True)
            if keys.shape[2] <= 128 + 1024 and ((pos + 1) // max(l.ratio, 1) <= 512 or l.mode is None):
                measure(p + "attn_softmax_1", lambda: attn_softmax_1(sc, a.sink1, ctx.pos_buf, 0 if l.mode is None else (4 if l.ratio == 2 else 5)))
            pr = attn_softmax_1(sc, a.sink1, ctx.pos_buf, 0)
            measure(p + "p.v", lambda: mm(pr, keys))
            pv = mm(pr, keys)
            measure(p + "rope_reshape_o1", lambda: rope_reshape_o1(dev, pv, cos, sin))
            o = rope_reshape_o1(dev, pv, cos, sin)
            measure(p + "wo_a", lambda: mm1(o, w["wo_a"], "wo_a"))
            oa = mm1(o, w["wo_a"], "wo_a")
            measure(p + "wo_b", lambda: mm1(oa, w["wo_b"], "wo_b"))
            ob = mm1(oa, w["wo_b"], "wo_b")
            measure(p + "all_gather + sum", lambda: all_reduce_sum(ob))
            if hasattr(attn_mod, "all_reduce_small"):
                from mesh import chip, rel_err
                e = rel_err(chip(attn_mod.all_reduce_small(ob)), chip(all_reduce_sum(ob)))
                print(f"[attn] check all_reduce_small vs all_reduce_sum rel {e:.2e}", flush=True)
                res[p + "check all_reduce_small rel"] = e
                measure(p + "all_reduce_small", lambda: attn_mod.all_reduce_small(ob))
                fo = ttnn.reshape(ob, (1, 1, 32, 160))
                measure(p + "  of which reshape fold", lambda: ttnn.reshape(ob, (1, 1, 32, 160)))
                measure(p + "  of which all_gather folded", lambda: ttnn.all_gather(fo, dim=1))
            if L == int(args.parts.split(",")[0]):
                # candidates (timing only): column-sharded fused wq_a|wkv + one gather, and bfp8 weights
                from mesh import shard
                Wc = to_dev(dev, torch.randn(1, 1, 5120, 8 * 224) * 0.01, shard(dev, 3))
                measure(p + "cand: wq_a|wkv col-sharded mm [5120x224]", lambda: mm(h, Wc))
                yc = mm(h, Wc)
                measure(p + "cand: all_gather dim3 [224 -> 1792]", lambda: ttnn.all_gather(yc, dim=3))
                gc_ = ttnn.all_gather(yc, dim=3)
                measure(p + "cand: two slices", lambda: (gc_[:, :, :, :1280], gc_[:, :, :, 1280:1792]))
                for k, xin in (("wq_a", h), ("wkv", h), ("wq_b", qr), ("wo_a", o), ("wo_b", oa)):
                    w8 = ttnn.typecast(w[k], ttnn.bfloat8_b)
                    measure(p + f"cand: {k} bfp8", lambda w8=w8, xin=xin: mm(xin, w8))
                    ttnn.deallocate(w8)
            if l.mode in ("full", "reindex") and (pos + 1) // l.ratio > 512:
                measure(p + "index_scores", lambda: a.index_scores(h, qr, sh.ik, cos, sin))
                isc = a.index_scores(h, qr, sh.ik, cos, sin)
                masked = ttnn.add(isc, ctx.reach[l.ratio])
                measure(p + f"topk [{masked.shape[3]}]", lambda: ttnn.topk(masked, k=512, dim=-1, largest=True, sorted=True))
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)
    close_mesh(dev)


if __name__ == "__main__":
    sys.exit(main())
