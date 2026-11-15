"""Host tool: checkpoint MXFP4 experts -> ttnn .tensorbin files (1x8 mesh-sharded host tensors, matmul
layout) WITHOUT the stock converter: dequant + bit-exact C tile packer + the opaque header template.
~50 ms per expert instead of ~1 s. `ttnn.load_tensor` mmaps these files, so this directory + the page
cache is the engine's host expert store.

    pack_experts.py --fmt bfp8 --from-fixtures short long --layers 2 20
    pack_experts.py --fmt bfp4 --all
Layout: weights/experts_<fmt>/L<LL>/e<EEE>.<w1|w2|w3>.tensorbin   (mtp drafter: Lm0..Lm2)
"""
import argparse, os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import fp4lib
from ckpt import Checkpoint

ROOT = os.path.join(HERE, "..")
SH = 288          # 2304 / 8


def pack_one(ck, hdr, layer, e, fmt, out_dir, prefix="layers"):
    bits = 3 if fmt == "bfp4" else 7
    for pj in ("w1", "w2", "w3"):
        q, _, qs = ck.raw(f"{prefix}.{layer}.ffn.experts.{e}.{pj}.weight"); s, _, ss = ck.raw(f"{prefix}.{layer}.ffn.experts.{e}.{pj}.scale")
        W = fp4lib.dequant_fp4(torch.from_numpy(np.ascontiguousarray(q)).view(qs), torch.from_numpy(np.ascontiguousarray(s)).view(ss))
        if pj == "w2":   # [5120,2304] -> device [2304,5120], row-parallel: shard k = rows 288k.. of W.T
            shards = [fp4lib.pack_tiles_t(W, SH * k, 0, SH, 5120, bits) for k in range(8)]
        else:            # [2304,5120] -> device [5120,2304], column-parallel: shard k = cols 288k.. of W.T
            shards = [fp4lib.pack_tiles_t(W, 0, SH * k, 5120, SH, bits) for k in range(8)]
        with open(f"{out_dir}/e{e:03d}.{pj}.tensorbin", "wb") as f:
            f.write(hdr["w2" if pj == "w2" else "w1"]); f.write(torch.cat(shards).numpy().tobytes())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", choices=["bfp4", "bfp8"], default="bfp8")
    ap.add_argument("--layers", type=int, nargs="*", default=list(range(40)))
    ap.add_argument("--from-fixtures", nargs="*", default=None, help="only experts the reference routed to in these fixture sets")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--mixed", action="store_true", help="the FINAL store: per-layer format from the s02 decision, under weights/experts/")
    a = ap.parse_args()
    ck = Checkpoint(); fmtdir = os.path.join(ROOT, "dumps", "fmt")
    HDR = {f: {p: open(f"{fmtdir}/header_{p}_{f}.bin", "rb").read() for p in ("w1", "w2")} for f in ("bfp4", "bfp8")}
    if a.mixed:
        import json
        sys.path.insert(0, ROOT); import decisions
        b8 = set(decisions.load().get("bfp8_layers", []))
        plan = [("layers", L, f"L{L:02d}", "bfp8" if L in b8 else "bfp4", 384) for L in range(40)] + [("mtp", m, f"Lm{m}", "bfp4", 128) for m in range(3)]
        base = os.path.join(ROOT, "weights", "experts"); os.makedirs(base, exist_ok=True)
        json.dump({d: f for _, _, d, f, _ in plan}, open(f"{base}/manifest.json", "w"), indent=1)
        t0, n = time.time(), 0
        for prefix, L, d, f, ne in plan:
            out_dir = f"{base}/{d}"; os.makedirs(out_dir, exist_ok=True)
            for e in range(ne):
                if not os.path.exists(f"{out_dir}/e{e:03d}.w3.tensorbin"):
                    pack_one(ck, HDR[f], L, e, f, out_dir, prefix); n += 1
            print(f"[pack] {d} ({f}): {ne} experts ready ({n} packed, {time.time()-t0:.0f}s)", flush=True)
        sys.exit(0)
    hdr = HDR[a.fmt]
    t0, n = time.time(), 0
    for L in a.layers:
        if a.from_fixtures is not None:
            want = set()
            for fx in a.from_fixtures:
                for ph in ("prefill", "dec0", "dec1", "dec2", "dec3"):
                    p = os.path.join(ROOT, "dumps", fx, f"{ph}_L{L}.npz")
                    if os.path.exists(p): want |= set(np.load(p)["gate_idx"].flatten().tolist())
            experts = sorted(want)
        else:
            experts = list(range(384))
        out_dir = os.path.join(ROOT, "weights", f"experts_{a.fmt}", f"L{L:02d}"); os.makedirs(out_dir, exist_ok=True)
        for e in experts:
            if not os.path.exists(f"{out_dir}/e{e:03d}.w3.tensorbin"):
                pack_one(ck, hdr, L, e, a.fmt, out_dir); n += 1
        print(f"[pack] L{L:02d}: {len(experts)} experts ready ({n} packed so far, {time.time()-t0:.0f}s)", flush=True)
