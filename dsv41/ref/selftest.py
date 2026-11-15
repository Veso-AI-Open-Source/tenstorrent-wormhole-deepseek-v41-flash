"""Runs the OFFICIAL model.py self-test on CPU through the kernel shim, plus shim unit checks."""
import glob, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
SNAP = sorted(glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*/inference")))[-1]
sys.path[:0] = [HERE, SNAP]          # shim `kernel` shadows the TileLang one
import torch
import kernel as K
assert K.__file__.startswith(HERE), K.__file__

# --- shim unit checks
x = torch.tensor([0.24, 0.25, 0.26, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, -2.5, -0.75])
want = torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, -2.0, -1.0])
assert torch.equal(K._to_fp4(x), want), K._to_fp4(x)
assert torch.equal(K._pow2_ceil(torch.tensor([1.0, 1.01, 0.5, 0.3, 3.0])), torch.tensor([1.0, 2.0, 0.5, 0.5, 4.0]))
w = torch.randint(0, 256, (8, 32), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
s = torch.full((8, 2), 0.25).to(torch.float8_e8m0fnu)
dq = K.dequant_fp4_weight(w, s); assert dq.shape == (8, 64) and dq.abs().max() <= 1.5
torch.manual_seed(0)
q, kv = torch.randn(2, 5, 4, 16), torch.randn(2, 9, 16); sink = torch.randn(4)
idx = torch.stack([torch.randperm(9)[:6] for _ in range(10)]).view(2, 5, 6).int(); idx[0, 0, 3:] = -1; idx[1, 2] = -1
o = K.sparse_attn(q, kv, sink, idx, 0.25, chunk=2)
for b in range(2):
    for t in range(5):
        v = idx[b, t][idx[b, t] >= 0].long(); g = kv[b, v]
        p = torch.cat([q[b, t] @ g.T * 0.25, sink[:, None]], -1).softmax(-1)[:, :-1]
        assert torch.allclose(o[b, t], p @ g, atol=1e-5)
assert o[1, 2].abs().max() == 0
print("shim unit checks: PASS")

# --- the official self-test, verbatim except device
import model as M
torch.set_default_dtype(torch.bfloat16); torch.manual_seed(0)
args = M.ModelArgs(dspark_block_size=6, dspark_target_layer_ids=(3, 4))
ids = torch.randint(0, args.vocab_size, (2, 150))
t0 = time.time(); net = M.Transformer(args)
for p in net.parameters():           # params are torch.empty: fill EVERY dtype with valid codes
    d = p.data
    if d.dtype in (torch.bfloat16, torch.float32): torch.nn.init.normal_(d, std=0.02)
    elif d.dtype == torch.float8_e4m3fn: d.copy_((torch.randn(d.shape) * 60).clamp(-448, 448))
    elif d.dtype == torch.float8_e8m0fnu: d.copy_(torch.full(d.shape, 2.0**-12))
    elif d.dtype == torch.float4_e2m1fn_x2: d.view(torch.uint8).copy_(torch.randint(0, 256, d.shape, dtype=torch.uint8))
    else: raise SystemExit(f"unhandled param dtype {d.dtype}")
out_ids, logits, hidden = net(ids[:, :128]); net.forward_spec(out_ids, hidden)
for i in range(128, 150):
    out_ids, logits, hidden = net(ids[:, i : i + 1], i)
    r = net.forward_spec(out_ids, hidden, i); assert r is not None
print(f"official self-test on CPU: PASS  logits {tuple(logits.shape)} finite={bool(torch.isfinite(logits.float()).all())}  {time.time()-t0:.1f}s")
