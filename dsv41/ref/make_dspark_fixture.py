"""DSpark reference fixture (host, oracle venv; run only when the cards are idle: it evicts the expert store).

The repo ships `forward_spec` (the drafter forward) but no speculative loop. This records, on the short fixture
prompt, what the drafter must produce at each of N greedy decode positions: main_hidden (the mean over hc copies
of the attention input of layers 37-39, concatenated), the drafter's 5 draft ids, its 5 x vocab logits and its 5
confidences, plus the main model's own next tokens so the engine's acceptance loop can be checked exactly.
    ~/colibri-src/oracle-venv/bin/python dsv41/ref/make_dspark_fixture.py [n_steps]
"""
import os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("DSV41_FAKEQUANT", "0")
from load import build                  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
root = os.path.join(HERE, "..", "dumps"); out = os.path.join(root, "dspark"); os.makedirs(out, exist_ok=True)
net, args = build(max_seq_len=2048)
net.temperature = 0                                                     # greedy everywhere (ModelArgs default is 1 = Gumbel sampling)
for blk in net.mtp: blk.temperature = 0
ids = np.load(os.path.join(root, "short", "input_ids.npy")).tolist()
print(f"[dspark-fixture] block {args.dspark_block_size}, noise token {args.dspark_noise_token_id}, targets {args.dspark_target_layer_ids}, "
      f"drafter experts {args.dspark_n_routed_experts} top-{args.dspark_n_activated_experts}", flush=True)
steps = []; t0 = time.time()
with torch.inference_mode():
    out_ids, logits, main_hidden = net(torch.tensor([ids]))            # prefill; greedy: temperature None -> argmax
    net.forward_spec(out_ids, main_hidden, 0)                            # seeds the drafter's window ring
    tok = int(logits[0].float().argmax()); pos = len(ids)
    for i in range(N):
        out_ids, logits, main_hidden = net(torch.tensor([[tok]]), pos)
        d_ids, d_logits, conf = net.forward_spec(out_ids, main_hidden, pos)
        nxt = int(logits[0].float().argmax())
        steps.append({"pos": pos, "token": tok, "next": nxt, "main_hidden": main_hidden[0, 0].float().numpy(),
                      "draft_ids": d_ids[0].numpy(), "draft_logits": d_logits[0].float().numpy(), "confidence": conf[0].float().numpy()})
        print(f"[dspark-fixture] pos {pos}: token {tok} -> main next {nxt}; drafts {d_ids[0].tolist()} conf {[round(float(c), 3) for c in conf[0]]}", flush=True)
        tok, pos = nxt, pos + 1
np.save(f"{out}/input_ids.npy", np.array(ids, dtype=np.int32))
np.savez(f"{out}/steps.npz", pos=np.array([s["pos"] for s in steps]), token=np.array([s["token"] for s in steps]), next=np.array([s["next"] for s in steps]),
         main_hidden=np.stack([s["main_hidden"] for s in steps]), draft_ids=np.stack([s["draft_ids"] for s in steps]),
         draft_logits=np.stack([s["draft_logits"] for s in steps]).astype(np.float16), confidence=np.stack([s["confidence"] for s in steps]))
# how good is the drafter on its own text? (greedy main continuation vs the drafts it proposed one step earlier)
main_seq = [s["token"] for s in steps] + [steps[-1]["next"]]
acc = []
for k, s in enumerate(steps):
    truth = main_seq[k + 2 : k + 2 + args.dspark_block_size]; d = s["draft_ids"][1:1 + len(truth)].tolist()   # draft_ids[0] is the input (main_seq[k+1])
    n = 0
    for a, b in zip(d, truth):
        if a != b: break
        n += 1
    acc.append(n)
print(f"[dspark-fixture] {N} steps in {time.time()-t0:.0f}s; accepted-prefix lengths per step {acc} (mean {np.mean(acc):.2f} of {args.dspark_block_size})", flush=True)
