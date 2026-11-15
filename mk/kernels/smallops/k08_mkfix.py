"""k08_smallops_sim: build the SwiGLU ORACLE fixture with the reference's own arithmetic (host, oracle venv).

The gate `swiglu_gu_bf16_mirror_ok` checks the device SwiGLU's rounding point against THE reference: the official
Expert.forward (M:841-851) on the official kernel shim (dsv41/ref/kernel.py fp4_gemm, DSV41_FAKEQUANT=0 = SEM-1):
    g32 = x.float() @ dequant_fp4_weight(w1).T  (torch fp32 GEMM)    gb = g32.to(bf16)   (Linear output, M:843 / K:112)
    u32 likewise with w3; u = clamp(ub, -10, 10); g = clamp(gb, max=10); h = (w * (silu(g) * u)).to(bf16)  (M:844-851)
for one real decode token (F1 short dec0, layer L) and its top-1 routed expert, over the FULL K = 5120 and all 2304
outputs. It also stores one (w1, w3) n-tile pair (32 output rows each, exact MX values as bf16) for the device's own
full-K pair matvec (K08_OP 8). Needs the oracle venv (torch 2.13 CPU, the reference environment); no .ref.lock (two
expert matrices, < 100 MB RSS, no model build).
  ~/colibri-src/oracle-venv/bin/python mk/kernels/smallops/k08_mkfix.py [--layer 20] [--ntile 5]
Also: edq_table [256 codes, 256 scales] = bf16 bits of the reference Engram row dequant for every (E4M3, E8M0) pair.
-> mk/kernels/smallops/fixtures/k08_swiglu_oracle.npz (committed, ~0.4 MB)
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(MK)
os.environ["DSV41_FAKEQUANT"] = "0"
sys.path[:0] = [os.path.join(ROOT, "dsv41", "ref"), os.path.join(MK, "engine")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import kernel as K  # noqa: E402  (the shim = the reference's numerics contract)
from replay.rio import SafeTensors  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--ntile", type=int, default=5)
    ap.add_argument("--phase", default="dec0")
    ap.add_argument("--out", default=os.path.join(HERE, "fixtures", "k08_swiglu_oracle.npz"))
    a = ap.parse_args()
    assert not K.FAKEQUANT, "DSV41_FAKEQUANT must be 0 (SEM-1)"
    snap = sorted(os.listdir(os.path.expanduser(
        "~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots")))[-1]
    snap = os.path.expanduser(f"~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/{snap}")
    st = SafeTensors(snap)
    fx = os.path.join(MK, "fixtures", "f1_short", f"{a.phase}_L{a.layer}.npz")
    z = np.load(fx)
    x = torch.from_numpy(z["ffn_in"].reshape(1, -1).astype(np.float32)).to(torch.bfloat16)   # bf16 values (dump.py)
    assert torch.equal(x.float(), torch.from_numpy(z["ffn_in"].reshape(1, -1).astype(np.float32)))
    e = int(z["gate_idx"].reshape(-1)[0])
    w = float(z["gate_w"].reshape(-1)[0])
    torch.set_default_dtype(torch.bfloat16)          # model.py runs under the bf16 default (fp4_gemm's .to())

    def weight(name, dtype=torch.uint8):
        b, dt, shape = st.raw(name)
        return torch.from_numpy(b.copy()).view(torch.uint8).view(dtype).view(shape)
    out = {}
    hs = {}
    for wn in ("w1", "w3"):
        b = weight(f"layers.{a.layer}.ffn.experts.{e}.{wn}.weight")
        # E8M0 scales as the reference's dtype (a uint8 view would decode as integers on the torch fallback path)
        s = weight(f"layers.{a.layer}.ffn.experts.{e}.{wn}.scale", torch.float8_e8m0fnu)
        xq, xs = K.act_quant(x, 128)                  # FAKEQUANT=0: (x.float(), ones)
        y = K.fp4_gemm(xq, xs, b, s)                  # = _deq_act(x) @ dequant_fp4_weight(b, s).T, .to(bf16)
        Wf = K.dequant_fp4_weight(b, s)               # [2304, 5120] fp32 (exact MX values)
        y32 = (K._deq_act(xq, xs, 128) @ Wf.T)        # the SAME fp32 GEMM, before the .to(bf16)
        assert torch.equal(y32.to(torch.bfloat16), y), "fp32 pre-image does not round to the reference's bf16"
        out[wn] = (y32, y, Wf)
        hs[wn] = hashlib.sha256(b.numpy().tobytes()).hexdigest()[:16]
    gate = out["w1"][1].float()                       # M:843  gate = self.w1(x).float()
    up = out["w3"][1].float()                         # M:844
    up = torch.clamp(up, min=-10.0, max=10.0)          # M:846 (swiglu_limit 10)
    gate = torch.clamp(gate, max=10.0)                 # M:847
    xx = F.silu(gate) * up                             # M:848
    wt = torch.tensor([[w]], dtype=torch.float32)
    xx = wt * xx                                       # M:850  x = weights * x
    h = xx.to(torch.bfloat16)                          # M:851  self.w2(x.to(dtype))
    j = a.ntile
    rows = slice(32 * j, 32 * j + 32)

    def bits16(t):
        return t.contiguous().view(torch.int16).numpy().view(np.uint16)
    # Engram row dequant table with THE reference's arithmetic (ParallelEngramEmbedding.forward, M:316-318):
    # bf16((float(E4M3 code) * float(E8M0 scale))) for every (code, scale) pair, codes along axis 0
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn)
    scales = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e8m0fnu)
    edq = (codes.float().unsqueeze(1) * scales.float().unsqueeze(0)).to(torch.bfloat16)
    np.savez_compressed(
        a.out,
        x=x.float().numpy().reshape(-1), expert=np.int32(e), w=np.float32(w), layer=np.int32(a.layer),
        ntile=np.int32(j),
        g32=out["w1"][0].float().numpy().reshape(-1), u32=out["w3"][0].float().numpy().reshape(-1),
        gb=bits16(out["w1"][1].reshape(-1)), ub=bits16(out["w3"][1].reshape(-1)), h=bits16(h.reshape(-1)),
        W1j=bits16(out["w1"][2][rows].to(torch.bfloat16)), W3j=bits16(out["w3"][2][rows].to(torch.bfloat16)),
        edq_table=bits16(edq), flush_denormal=np.int32(0),
        meta=json.dumps(dict(torch=torch.__version__, snapshot=os.path.basename(snap), fixture=os.path.relpath(fx, ROOT),
                             phase=a.phase, w1_sha=hs["w1"], w3_sha=hs["w3"], threads=torch.get_num_threads(),
                             note="g32/u32 = fp32 pre-images of the reference's bf16 Linear outputs (asserted)")))
    # the MX values must be exact in bf16 (the device stores them as bfp8 [out,in] tiles; c03/c04 contract)
    assert torch.equal(out["w1"][2][rows].to(torch.bfloat16).float(), out["w1"][2][rows])
    print("wrote", a.out, "expert", e, "w", w, "h nonzero", int((h != 0).sum()),
          "g range", float(out["w1"][0].min()), float(out["w1"][0].max()))


if __name__ == "__main__":
    main()
