#!/usr/bin/env python3
"""MK_GLUE unit check on real engine buffers: the glue ops (glue_op.py) against the stock s=1 path they replace, on a
real stream after a few real tokens, plus device time of each in its own trace (replayed N times, one sync).
Run: mk/harness/tools/tt_run.sh --dev mk/engine/decode/test_glue.py [--layers 3,0,20,39]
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
sys.path.insert(0, os.path.join(MK, "regress"))
import units  # noqa: E402

PROMPT = [0, 671, 6102, 294, 8760, 344]


def log(*a):
    print("[test_glue]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3,0,20,39")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default=os.path.join(MK, "harness", "metrics", "test_glue.json"))
    args = ap.parse_args()
    units.apply("sinkop")
    import torch
    import ttnn
    from live_model import Live40LEngine
    eng = Live40LEngine(max_ctx=1024)
    m, dev = eng.model, eng.dev
    eng.prefill_or_extend(list(PROMPT), reset=True)
    for _ in range(3):
        eng.step_decode()
    tr = m._trace
    from mesh import rms_norm, mm, chip
    from glue_op import GlueOp
    sink = m.sink_op
    glue = GlueOp(dev, sink)
    x, pre = tr.x_in, tr.pre_in
    res = {"cases": []}

    def h(t):
        return chip(t).double()

    def cmp(name, a, b, rows=None):
        a, b = h(a), h(b)
        if rows is not None:
            a, b = rows(a), rows(b)
        d = (a - b).abs()
        rel = float((a - b).norm() / b.norm().clamp_min(1e-30))
        eq = float((a == b).double().mean())
        r = {"name": name, "rel": rel, "maxabs": float(d.max()), "exact_frac": round(eq, 4)}
        log(f"  {name:12s} rel {rel:.3e}  maxabs {float(d.max()):.3e}  exact {eq:.4f}")
        return r

    row0 = lambda t: t[..., 0, :]
    first = lambda t: t[..., 0:1, 0:1]
    for L in [int(s) for s in args.layers.split(",")]:
        l = m.layers[L]
        w = l.w
        log(f"layer {L}")
        # stock
        hp_s, ms_s = sink.pre_ms(x, pre)
        hp_s = ttnn.clone(hp_s); ms_s = ttnn.clone(ms_s)
        ap_s, apo_s, ac_s = [ttnn.clone(t) for t in l.hc_attn.mixes(x, ms=ms_s)]
        h_s = rms_norm(hp_s, w["attn_norm"])
        # glue
        hp_g, part = glue.pre(x, pre)
        proj = glue.project(x, l.hc_attn)
        p_full = h(proj)[0, :, 0, :24].sum(0)
        mm4 = h(mm(x, l.hc_attn.fn4))[0, :, 0, :24].sum(0)
        log(f"  proj sum vs mm(x,fn4) summed: rel {float((p_full - mm4).norm() / mm4.norm()):.3e}")
        glue.mix_norm(l.hc_attn, part, proj, hp_g, w["attn_norm"], glue.a_mix, glue.h_attn)
        c = {"layer": L, "attn": [cmp("h_pre", hp_g, hp_s, row0), cmp("a_pre", glue.a_mix[0], ap_s, first),
                                  cmp("a_post", glue.a_mix[1], apo_s, first), cmp("a_comb", glue.a_mix[2], ac_s, lambda t: t[..., :4, :4]),
                                  cmp("h", glue.h_attn, h_s, row0)]}
        # ffn half: y = the stock h (any real-scale row will do)
        y = h_s
        x2_s, hp2_s, ms2_s = sink.post_pre_ms(y, x, apo_s, ac_s, ap_s)
        x2_s, hp2_s, ms2_s = ttnn.clone(x2_s), ttnn.clone(hp2_s), ttnn.clone(ms2_s)
        fp_s, fpo_s, fc_s = [ttnn.clone(t) for t in l.hc_ffn.mixes(x2_s, ms=ms2_s)]
        h2_s = rms_norm(hp2_s, w["ffn_norm"])
        sc_s = mm(ttnn.typecast(h2_s, ttnn.float32), w["gate_w32"])
        x2_g, hp2_g, part2 = glue.post_pre(y, x, glue.a_mix[1], glue.a_mix[2], glue.a_mix[0])
        proj2 = glue.project(x2_g, l.hc_ffn)
        f_pre = ttnn.clone(pre)
        h2_g = ttnn.clone(h_s)
        glue.mix_norm(l.hc_ffn, part2, proj2, hp2_g, w["ffn_norm"], (f_pre, glue.f_mix[1], glue.f_mix[2]), h2_g, glue.h32)
        sc_g = ttnn.matmul(glue.h32, w["gate_w32"])
        c["ffn"] = [cmp("x_mid", x2_g, x2_s, row0), cmp("h_pre2", hp2_g, hp2_s, row0), cmp("f_pre", f_pre, fp_s, first),
                    cmp("f_post", glue.f_mix[1], fpo_s, first), cmp("f_comb", glue.f_mix[2], fc_s, lambda t: t[..., :4, :4]),
                    cmp("h2", h2_g, h2_s, row0), cmp("h32", glue.h32, ttnn.typecast(h2_s, ttnn.float32), row0), cmp("scores", sc_g, sc_s, row0)]
        # NORM_SYNC variant: norm inside the stream launch, mix alone
        h_ns = ttnn.clone(h_s)
        glue.pre_norm(x, pre, w["attn_norm"], h_ns)
        glue.mix(l.hc_attn, sink.ms_buf, glue.project(x, l.hc_attn), glue.a_mix)
        c["ns_attn"] = [cmp("h(ns)", h_ns, h_s, row0), cmp("a_pre(ns)", glue.a_mix[0], ap_s, first),
                        cmp("a_post(ns)", glue.a_mix[1], apo_s, first), cmp("a_comb(ns)", glue.a_mix[2], ac_s, lambda t: t[..., :4, :4])]
        x2n, h2n = ttnn.clone(x2_s), ttnn.clone(h2_s)
        glue.post_pre_norm(y, x, glue.a_mix[1], glue.a_mix[2], glue.a_mix[0], w["ffn_norm"], h2n, glue.h32, x_out=x2n)
        f_pre2 = ttnn.clone(pre)
        glue.mix(l.hc_ffn, sink.ms_buf, glue.project(x2n, l.hc_ffn), (f_pre2, glue.f_mix[1], glue.f_mix[2]))
        c["ns_ffn"] = [cmp("x_mid(ns)", x2n, x2_s, row0), cmp("h2(ns)", h2n, h2_s, row0),
                       cmp("h32(ns)", glue.h32, ttnn.typecast(h2_s, ttnn.float32), row0), cmp("f_pre(ns)", f_pre2, fp_s, first),
                       cmp("f_post(ns)", glue.f_mix[1], fpo_s, first), cmp("f_comb(ns)", glue.f_mix[2], fc_s, lambda t: t[..., :4, :4])]
        # PROJ_TRISC variant: norm + projection + mix in the stream launch
        h_pt = ttnn.clone(h_s)
        mix_pt = tuple(ttnn.clone(t) for t in glue.a_mix)
        glue.pre_norm_pt(x, pre, w["attn_norm"], h_pt, l.hc_attn, mix_pt)
        c["pt_attn"] = [cmp("h(pt)", h_pt, h_s, row0), cmp("a_pre(pt)", mix_pt[0], ap_s, first),
                        cmp("a_post(pt)", mix_pt[1], apo_s, first), cmp("a_comb(pt)", mix_pt[2], ac_s, lambda t: t[..., :4, :4])]
        x2p, h2p = ttnn.clone(x2_s), ttnn.clone(h2_s)
        glue.post_pre_norm_pt(y, x, apo_s, ac_s, ap_s, w["ffn_norm"], h2p, l.hc_ffn, mix_pt, h32_out=glue.h32, x_out=x2p)
        # TRISC router partials (fp32 Wg, tf32 unpack on the cards) vs the stock fp32 router matmul
        rp = ttnn.to_device(ttnn.from_torch(torch.zeros(1, 40, 1, 384), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                            mesh_mapper=ttnn.ReplicateTensorToMesh(dev)), dev)
        x2q, h2q = ttnn.clone(x2_s), ttnn.clone(h2_s)
        glue.post_pre_norm_pt(y, x, apo_s, ac_s, ap_s, w["ffn_norm"], h2q, l.hc_ffn, mix_pt, h32_out=glue.h32, x_out=x2q,
                              router=(w["gate_w32"], rp))
        sc_rt = h(rp)[0, :, 0, :].sum(0)
        sc_ref = h(sc_s)[0, 0, 0]
        exact = h(h2q)[0, 0, 0] @ chip(w["gate_w32"]).double()[0, 0]
        log(f"  router (trisc) vs stock: rel {float((sc_rt - sc_ref).norm() / sc_ref.norm()):.3e}; vs fp64: trisc "
            f"{float((sc_rt - exact).norm() / exact.norm()):.3e} stock {float((sc_ref - exact).norm() / exact.norm()):.3e}")
        bias_ = l.moe.bias.double()
        six = lambda v: (torch.nn.functional.softplus(v).sqrt() + bias_).topk(6).indices.sort().values.tolist()
        log(f"  router six: trisc {six(sc_rt)} stock {six(sc_ref)} fp64 {six(exact)}")
        c["router_trisc_same_six_as_fp64"] = six(sc_rt) == six(exact)
        c["router_stock_same_six_as_fp64"] = six(sc_ref) == six(exact)
        c["pt_ffn"] = [cmp("x_mid(pt)", x2p, x2_s, row0), cmp("h2(pt)", h2p, h2_s, row0), cmp("f_pre(pt)", mix_pt[0], fp_s, first),
                       cmp("f_post(pt)", mix_pt[1], fpo_s, first), cmp("f_comb(pt)", mix_pt[2], fc_s, lambda t: t[..., :4, :4])]
        a1, a2 = h(sc_g)[0, 0, 0], h(sc_s)[0, 0, 0]
        bias = l.moe.bias.double()
        k1 = (torch.nn.functional.softplus(a1).sqrt() + bias).topk(6).indices.sort().values.tolist()
        k2 = (torch.nn.functional.softplus(a2).sqrt() + bias).topk(6).indices.sort().values.tolist()
        c["same_six"] = k1 == k2
        log(f"  router six: glue {k1} stock {k2}")
        res["cases"].append(c)

    # ---- timing, each in its own trace
    N = args.n
    tms = {}

    def measure(label, fn):
        fn()                                              # warm: every program compiled before the capture
        ttnn.synchronize_device(dev)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        try:
            fn()
        finally:                                          # never leave the mesh in capture mode (close would spin)
            ttnn.end_trace_capture(dev, tid, cq_id=0)
        ts = []
        for _ in range(3):
            ttnn.synchronize_device(dev)
            t = time.perf_counter()
            for _ in range(N):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            ts.append((time.perf_counter() - t) / N)
        v = round(statistics.median(ts) * 1e6, 1)
        ttnn.release_trace(dev, tid)
        tms[label] = v
        log(f"[op] {label:46s} {v:8.1f} us")

    l = m.layers[3]
    w = l.w
    hp_g, part = glue.pre(x, pre)
    proj = glue.project(x, l.hc_attn)
    measure("empty trace (1-tile copy)", lambda: ttnn.copy(pre, glue.f_mix[0]))
    measure("stock pre_ms", lambda: sink.pre_ms(x, pre))
    measure("glue pre (+HSQ)", lambda: glue.pre(x, pre))
    measure("stock mm(x, fn4)", lambda: mm(x, l.hc_attn.fn4))
    measure("glue project (view80 fp32)", lambda: glue.project(x, l.hc_attn))
    for np_ in (40, 20):
        xv = ttnn.experimental.view(x, [1, np_, 1, 20480 // np_])
        fv = ttnn.experimental.view(l.hc_attn.fn4, [1, np_, 20480 // np_, 24])
        measure(f"  project view{np_} fp32", lambda: ttnn.matmul(xv, fv, dtype=ttnn.float32))
    mm4 = mm(x, l.hc_attn.fn4)
    _, ms = sink.pre_ms(x, pre)
    measure("stock mixes_1", lambda: sink.mixes_1(mm4, ms, l.hc_attn.scale, l.hc_attn.base))
    measure("stock rms_norm", lambda: rms_norm(hp_g, w["attn_norm"]))
    hp_g, part = glue.pre(x, pre)
    measure("glue mix_norm (attn)", lambda: glue.mix_norm(l.hc_attn, part, proj, hp_g, w["attn_norm"], glue.a_mix, glue.h_attn))
    measure("glue mix_norm (ffn, +h32)", lambda: glue.mix_norm(l.hc_ffn, part, proj, hp_g, w["ffn_norm"], glue.f_mix, glue.h_attn, glue.h32))
    measure("stock post_pre_ms", lambda: sink.post_pre_ms(glue.h_attn, x, glue.a_mix[1], glue.a_mix[2], glue.a_mix[0]))
    measure("glue post_pre (+HSQ)", lambda: glue.post_pre(glue.h_attn, x, glue.a_mix[1], glue.a_mix[2], glue.a_mix[0]))
    measure("stock typecast+gate mm", lambda: mm(ttnn.typecast(glue.h_attn, ttnn.float32), w["gate_w32"]))
    measure("glue gate mm (h32, out buf)", lambda: ttnn.matmul(glue.h32, w["gate_w32"], optional_output_tensor=tr.bufs[3]["sc"]))

    h_ns = ttnn.clone(glue.h_attn)
    measure("NS pre_norm (stream + hub)", lambda: glue.pre_norm(x, pre, w["attn_norm"], h_ns))
    measure("NS mix alone (1 core)", lambda: glue.mix(l.hc_attn, sink.ms_buf, proj, glue.a_mix))
    x2n = ttnn.clone(x)
    measure("NS post_pre_norm (+h32)", lambda: glue.post_pre_norm(glue.h_attn, x, glue.a_mix[1], glue.a_mix[2], glue.a_mix[0], w["ffn_norm"], h_ns, glue.h32, x_out=x2n))

    mix_pt = tuple(ttnn.clone(t) for t in glue.a_mix)
    # phase stamps of one fused launch (GLUE_TS builds of the same kernels)
    os.environ["MK_GLUE_TS"] = "1"
    import numpy as np

    def stamps(label):
        ttnn.synchronize_device(dev)
        ms_raw = ttnn.get_device_tensors(ttnn.from_device(sink.ms_buf))[0].to_torch_with_padded_shape()
        cb_raw = ttnn.get_device_tensors(ttnn.from_device(mix_pt[2]))[0].to_torch_with_padded_shape()
        w = ms_raw.reshape(80, 32, 32)[:, 2, :16].contiguous().view(torch.int32).reshape(80, 8).numpy().astype(np.int64) & 0xFFFFFFFF
        hb = cb_raw.reshape(32, 32)[6, :16].contiguous().view(torch.int32).numpy().astype(np.int64) & 0xFFFFFFFF
        log(f"[ts] {label} workers (ticks from own start; stream, hsq sent, proj sent, go, end) median {np.median(w, 0).tolist()} max {w.max(0).tolist()}")
        log(f"[ts] {label} hub (sem0, scatter, sem2, proj sum, mix, end) {hb.tolist()}")
        res.setdefault("stamps", {})[label] = {"workers_median": np.median(w, 0).tolist(), "workers_max": w.max(0).tolist(), "hub": hb.tolist()}
    glue.pre_norm_pt(x, pre, w["attn_norm"], h_ns, l.hc_attn, mix_pt)
    stamps("pre_norm_pt")
    glue.post_pre_norm_pt(glue.h_attn, x, glue.a_mix[1], glue.a_mix[2], glue.a_mix[0], w["ffn_norm"], h_ns, l.hc_ffn, mix_pt,
                          h32_out=glue.h32, x_out=x2n)
    stamps("post_pre_norm_pt")
    glue.hub2 = True
    glue.pre_norm_pt(x, pre, w["attn_norm"], h_ns, l.hc_attn, mix_pt)
    stamps("pre_norm_pt hub2")
    glue.hub2 = False
    os.environ["MK_GLUE_TS"] = "0"
    measure("PT pre_norm_pt (stream+norm+proj+mix)", lambda: glue.pre_norm_pt(x, pre, w["attn_norm"], h_ns, l.hc_attn, mix_pt))
    measure("PT post_pre_norm_pt (+h32)", lambda: glue.post_pre_norm_pt(glue.h_attn, x, glue.a_mix[1], glue.a_mix[2], glue.a_mix[0],
                                                                          w["ffn_norm"], h_ns, l.hc_ffn, mix_pt, h32_out=glue.h32, x_out=x2n))

    glue.hub2 = True
    measure("PT pre_norm_pt, HUB2", lambda: glue.pre_norm_pt(x, pre, w["attn_norm"], h_ns, l.hc_attn, mix_pt))
    glue.hub2 = False

    def ns_sub():
        glue.pre_norm(x, pre, w["attn_norm"], h_ns)
        glue.mix(l.hc_attn, sink.ms_buf, glue.project(x, l.hc_attn), glue.a_mix)
    measure("NS attn-side glue (pre_norm, project, mix)", ns_sub)

    def stock_sub():
        hp, ms_ = sink.pre_ms(x, pre)
        l.hc_attn.mixes(x, ms=ms_)
        rms_norm(hp, w["attn_norm"])

    def glue_sub():
        hp, pt = glue.pre(x, pre)
        pj = glue.project(x, l.hc_attn)
        glue.mix_norm(l.hc_attn, pt, pj, hp, w["attn_norm"], glue.a_mix, glue.h_attn)
    measure("STOCK attn-side glue (pre_ms, mix, rms_norm)", stock_sub)
    measure("GLUE attn-side glue (pre, project, mix_norm)", glue_sub)
    res["us"] = tms
    json.dump(res, open(args.out, "w"), indent=1)
    log("wrote", args.out)
    eng.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
