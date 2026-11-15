#!/usr/bin/env python3
"""MK_GLUE kernels on ttsim (1 chip, slow dispatch, no cards): the glue ops against the stock s=1 ops they replace, on
random rows shaped like the real stream (a few massive channels). Functional check only; times mean nothing here.
Run: mk/harness/tools/sim_run.sh mk/engine/decode/sim_glue.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(MK, "engine"))


def log(*a):
    print("[sim_glue]", *a, flush=True)


class FakeMHC:
    def __init__(self, dev, g, to_dev):
        import torch
        self.fn4 = to_dev(dev, torch.randn(1, 4, 5120, 24, generator=g) * 0.02)
        self.scale = to_dev(dev, (torch.rand(1, 1, 1, 24, generator=g) * 0.5 + 0.1))
        self.base = to_dev(dev, torch.randn(1, 1, 1, 24, generator=g))
        self.iters = 20


def main():
    from live_model import _ensure_paths
    _ensure_paths()
    import torch
    import ttnn
    from mesh import chip

    def to_dev(dev, t, dtype=ttnn.bfloat16):          # host tilize + move: ttsim rejects the device-side fp32 tilize
        while t.dim() < 4:
            t = t.unsqueeze(0)
        return ttnn.to_device(ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                                              mesh_mapper=ttnn.ReplicateTensorToMesh(dev)), dev)
    from sinkhorn_op import SinkhornOp
    from glue_op import GlueOp
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    log("grid", dev.compute_with_storage_grid_size())
    bad = 0
    try:
        g = torch.Generator().manual_seed(7)
        sink = SinkhornOp(dev)
        glue = GlueOp(dev, sink)
        mhc = FakeMHC(dev, g, to_dev)
        xs = torch.randn(1, 4, 1, 5120, generator=g)
        xs[..., 17] = 300.0
        xs[..., 4000] = -650.0
        x = to_dev(dev, xs)
        pre = to_dev(dev, torch.rand(1, 4, 1, 1, generator=g) + 0.2)
        w = to_dev(dev, torch.rand(1, 1, 1, 5120, generator=g) + 0.5)

        def cmp(name, a, b, sl, tol):
            nonlocal bad
            a, b = sl(chip(a).double()), sl(chip(b).double())
            rel = float((a - b).norm() / b.norm().clamp_min(1e-30))
            ok = rel <= tol
            bad += not ok
            log(f"{name:14s} rel {rel:.3e} maxabs {float((a - b).abs().max()):.3e} {'ok' if ok else 'BAD'}")

        row0 = lambda t: t[..., 0, :]
        first = lambda t: t[..., 0:1, 0:1]
        comb = lambda t: t[..., :4, :4]
        bf = lambda t: t.to(torch.bfloat16).float()
        # host projection (the sim cannot run the fp32 stock matmul): mm4 per copy (bf16 like the stock mm), and the
        # NP fp32 partials the glue matmul would produce
        fn = chip(mhc.fn4).double()[0]                                       # [4, 5120, 24]
        xv = chip(x).double()[0, :, 0, :]                                    # [4, 5120]
        mm4 = torch.einsum("ik,ikn->in", xv, fn)                             # [4, 24]
        mm4_dev = to_dev(dev, bf(mm4.float()).view(1, 4, 1, 24))
        from glue_op import NP
        K = 20480 // NP
        parts = torch.zeros(1, NP, 32, 32)
        xf, ff = xv.reshape(-1), fn.reshape(-1, 24)
        for b in range(NP):
            parts[0, b, 0, :24] = (xf[b * K:(b + 1) * K] @ ff[b * K:(b + 1) * K]).float()
        host = lambda t, dt: ttnn.to_device(ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(dev)), dev)
        proj = host(parts, ttnn.float32)
        hp_s, ms_s = sink.pre_ms(x, pre)
        hp_s = ttnn.clone(hp_s)
        ap_s, apo_s, ac_s = [ttnn.clone(t) for t in sink.mixes_1(mm4_dev, ms_s, mhc.scale, mhc.base)]
        hp_h = chip(hp_s).double()[0, 0, 0]
        wv = chip(w).double()[0, 0, 0]
        h_ref = to_dev(dev, bf((hp_h * (hp_h.pow(2).mean() + 1e-20).rsqrt() * wv).float()).view(1, 1, 1, 5120))
        log("stock done")
        hp_g, part = glue.pre(x, pre)
        glue.mix_norm(mhc, part, proj, hp_g, w, glue.a_mix, glue.h_attn)
        cmp("h_pre", hp_g, hp_s, row0, 1e-6)
        cmp("a_pre", glue.a_mix[0], ap_s, first, 2e-2)
        cmp("a_post", glue.a_mix[1], apo_s, first, 2e-2)
        cmp("a_comb", glue.a_mix[2], ac_s, comb, 2e-2)
        cmp("h", glue.h_attn, h_ref, row0, 1e-2)
        # NORM_SYNC
        h_ns = ttnn.clone(h_ref)
        glue.pre_norm(x, pre, w, h_ns)
        glue.mix(mhc, sink.ms_buf, proj, glue.a_mix)
        cmp("h (ns)", h_ns, h_ref, row0, 1e-2)
        cmp("a_post (ns)", glue.a_mix[1], apo_s, first, 2e-2)
        cmp("a_comb (ns)", glue.a_mix[2], ac_s, comb, 2e-2)
        # PROJ_TRISC: norm + projection + mix in the stream launch
        h_pt = ttnn.clone(h_ref)
        mix_pt = tuple(ttnn.clone(t) for t in glue.a_mix)
        glue.pre_norm_pt(x, pre, w, h_pt, mhc, mix_pt)
        log("pt launch done")
        cmp("h (pt)", h_pt, h_ref, row0, 1e-2)
        cmp("a_pre (pt)", mix_pt[0], ap_s, first, 2e-2)
        cmp("a_post (pt)", mix_pt[1], apo_s, first, 2e-2)
        cmp("a_comb (pt)", mix_pt[2], ac_s, comb, 2e-2)
        # post_pre
        y = to_dev(dev, torch.randn(1, 1, 1, 5120, generator=g))
        x2_s, hp2_s, _ = sink.post_pre_ms(y, x, apo_s, ac_s, ap_s)
        x2_s, hp2_s = ttnn.clone(x2_s), ttnn.clone(hp2_s)
        hp2_h = chip(hp2_s).double()[0, 0, 0]
        h2 = bf((hp2_h * (hp2_h.pow(2).mean() + 1e-20).rsqrt() * wv).float())
        h2_ref = to_dev(dev, h2.view(1, 1, 1, 5120))
        h32_ref = host(h2.view(1, 1, 1, 5120), ttnn.float32)
        x2n, h2n = ttnn.clone(x2_s), ttnn.clone(h2_ref)
        glue.post_pre_norm(y, x, apo_s, ac_s, ap_s, w, h2n, glue.h32, x_out=x2n)
        cmp("x_mid (ns)", x2n, x2_s, row0, 1e-6)
        cmp("h2 (ns)", h2n, h2_ref, row0, 1e-2)
        cmp("h32 (ns)", glue.h32, h32_ref, row0, 1e-2)
        x2p, h2p = ttnn.clone(x2_s), ttnn.clone(h2_ref)
        glue.post_pre_norm_pt(y, x, apo_s, ac_s, ap_s, w, h2p, mhc, mix_pt, h32_out=glue.h32, x_out=x2p)
        cmp("x_mid (pt)", x2p, x2_s, row0, 1e-3 if glue.tpost else 1e-6)   # TPOST: fp32-accumulated, not the integer emulation
        cmp("h2 (pt)", h2p, h2_ref, row0, 1e-2)
        cmp("h32 (pt)", glue.h32, h32_ref, row0, 1e-2)
        # router partials from the fused launch's TRISCs (bf16 weights here: ttsim rejects the fp32 unpack the cards use)
        Wg = torch.randn(1, 1, 5120, 384, generator=g) * 0.02
        W_dev = to_dev(dev, Wg)
        rp = host(torch.zeros(1, 40, 1, 384), ttnn.float32)
        x2r, h2r = ttnn.clone(x2_s), ttnn.clone(h2_ref)
        glue.post_pre_norm_pt(y, x, apo_s, ac_s, ap_s, w, h2r, mhc, mix_pt, h32_out=glue.h32, x_out=x2r, router=(W_dev, rp))
        cmp("h2 (rt)", h2r, h2_ref, row0, 1e-2)
        got = chip(rp).double()[0, :, 0, :].sum(0)
        ref = chip(h2r).double()[0, 0, 0] @ chip(W_dev).double()[0, 0]
        rel = float((got - ref).norm() / ref.norm())
        log(f"router partials sum vs h @ W: rel {rel:.3e} {'ok' if rel < 1e-3 else 'BAD'}")
        hv = chip(h2r).double()[0, 0, 0]
        Wd = chip(W_dev).double()[0, 0]
        parts_ref = torch.stack([hv[c * 128:(c + 1) * 128] @ Wd[c * 128:(c + 1) * 128] for c in range(40)])
        pg = chip(rp).double()[0, :, 0, :]
        e = (pg - parts_ref).abs() / parts_ref.abs().clamp_min(1e-6)
        log(f"router per-core partials: median rel {float(e.median()):.3e} max {float(e.max()):.3e}; "
            f"bf16 ulp would be ~3.9e-3, fp32 ~1e-7; proj check below")
        bad += rel >= 1e-3
        # MK_ROWNORM: one-row rms_norm on W/32 workers + hub vs the float32 expression
        from glue_op import RowNorm
        rn = RowNorm(dev)
        for wd, big in ((128, 0), (512, 0), (1280, 0), (2560, 0), (512, 1), (1536, 2)):
            xt = torch.randn(1, 1, 1, wd, generator=g) * 3
            if big == 1:                                   # outliers: |x| up to 3e4 (int64 Q32 sum overflowed before)
                xt[..., ::37] = torch.randn(xt[..., ::37].shape, generator=g) * 3e4
            elif big == 2:                                 # a whole row at rms ~5e3 (sum of squares > 2^31)
                xt = xt * 1.7e3
            wt = torch.rand(1, 1, 1, wd, generator=g) + 0.5
            xr_, wr_ = to_dev(dev, xt), to_dev(dev, wt)
            junk = ttnn.to_device(ttnn.from_torch(torch.full((1, 1, 32, wd), float("nan")), dtype=ttnn.bfloat16,
                                                  layout=ttnn.TILE_LAYOUT), dev)
            ttnn.deallocate(junk)                         # the output allocation reuses NaN-filled memory
            out = rn(xr_, wr_)
            pad = ttnn.get_device_tensors(ttnn.from_device(out))[0].to_torch_with_padded_shape().float()[0, 0, 1:, :]
            if not bool((pad == 0).all()):
                log(f"rownorm {wd}: padding rows not zero ({int((pad != 0).sum())} nonzero, nan {bool(pad.isnan().any())}) BAD")
                bad += 1
            xb, wb = bf(xt).double(), bf(wt).double()
            inv = float((xb.pow(2).mean() + 1e-20).rsqrt())
            ref = bf(((xb.float() * inv).float() * wb.float()).float())
            cmp(f"rownorm {wd}{' big' + str(big) if big else ''}", out, to_dev(dev, ref), row0, 1e-2)
        xm = chip(x2_s).double()[0, :, 0, :]
        mm4b = torch.einsum("ik,ikn->in", xm, fn)
        f_ref = [ttnn.clone(t) for t in sink.mixes_1(to_dev(dev, bf(mm4b.float()).view(1, 4, 1, 24)), sink.ms_buf, mhc.scale, mhc.base)]
        cmp("f_pre (pt)", mix_pt[0], f_ref[0], first, 2e-2)
        cmp("f_post (pt)", mix_pt[1], f_ref[1], first, 2e-2)
        cmp("f_comb (pt)", mix_pt[2], f_ref[2], comb, 2e-2)
    finally:
        ttnn.close_mesh_device(dev)
    log("RESULT", "PASS" if not bad else f"FAIL ({bad})")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
