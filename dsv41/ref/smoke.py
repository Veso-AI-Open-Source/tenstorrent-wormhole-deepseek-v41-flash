"""Real-checkpoint smoke test of the CPU oracle: greedy-continue a prompt. Coherent text is the gate
for nibble order, scale layout, name mapping and the kernel shim, all at once."""
import sys, time, torch
from load import build, RouteLog
prompt = sys.argv[1] if len(sys.argv) > 1 else "The capital of France is"
n_new = int(sys.argv[2]) if len(sys.argv) > 2 else 8
net, args = build(max_seq_len=256)
log = RouteLog(net)
tok = net.tokenizer
ids = tok.encode(prompt); 
if tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id): ids = [tok.bos_token_id] + ids
print(f"[smoke] prompt ids {ids}", flush=True)
with torch.inference_mode():
    t0 = time.time(); _, logits, _ = net(torch.tensor([ids])); print(f"[smoke] prefill {len(ids)} tok in {time.time()-t0:.0f}s", flush=True)
    out = []
    for i in range(n_new):
        nxt = int(logits[0].float().argmax()); out.append(nxt)
        top = torch.topk(logits[0].float().softmax(-1), 3)
        print(f"[smoke] +{i}: {tok.decode([nxt])!r}  p={float(top.values[0]):.3f}  alt={[tok.decode([int(j)]) for j in top.indices[1:]]}", flush=True)
        t0 = time.time(); _, logits, _ = net(torch.tensor([[nxt]]), len(ids) + i)
        if i == 0: print(f"[smoke] decode step {time.time()-t0:.0f}s", flush=True)
print("[smoke] TEXT:", repr(prompt + tok.decode(out)))
r = {l: torch.cat(v) for l, v in log.routes.items()}
print("[smoke] routes logged:", len(r), "layers x", r[0].shape[0], "tokens; distinct experts used in layer 5:", int(r[5].unique().numel()))
