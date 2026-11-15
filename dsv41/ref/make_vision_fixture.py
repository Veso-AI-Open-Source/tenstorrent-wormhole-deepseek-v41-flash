"""Vision fixture from the official model (device semantics: activation fake-quant off). A synthetic image
(shapes + text), the official prompt encoding and image preprocessing, then: ViT output, aligner output, logits
at every prompt position, and a 24-token greedy caption with its per-step logits."""
import glob, os, sys, time
os.environ["DSV41_FAKEQUANT"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from load import build, full_logits, SNAP          # noqa: E402  (puts inference/ on sys.path)
sys.path.insert(0, f"{SNAP}/encoding")
import torch                                        # noqa: E402
from PIL import Image, ImageDraw                    # noqa: E402
from encoding import encode_messages                # noqa: E402
from image_processor import prepare_vl_inputs       # noqa: E402

out = os.path.join(HERE, "..", "dumps", "vision"); os.makedirs(out, exist_ok=True)
img = Image.new("RGB", (448, 448), (255, 255, 255)); d = ImageDraw.Draw(img)
d.rectangle([40, 40, 200, 200], fill=(220, 30, 30)); d.ellipse([240, 60, 400, 220], fill=(30, 60, 220)); d.polygon([(120, 420), (220, 260), (320, 420)], fill=(30, 160, 60))
path = os.path.join(out, "test.png"); img.save(path)
net, args = build(max_seq_len=1024); full_logits(net); tok = net.tokenizer
msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": path}}, {"type": "text", "text": "What shapes and colors are in this image?"}]}]
prompt, media = encode_messages(msgs, thinking_mode="chat", return_multi_modal_data=True)
tokens, types, images = prepare_vl_inputs(prompt, media["images"], tok, args)
rec = {}
vf, af = net.vision.forward, net.aligner.forward
net.vision.forward = lambda *a, **k: rec.setdefault("vit_out", vf(*a, **k))
net.aligner.forward = lambda *a, **k: rec.setdefault("embeds", af(*a, **k))
t0 = time.time()
with torch.inference_mode():
    lg = net(torch.tensor([tokens]), 0, images=[images], token_types=torch.tensor([types]))[1][0].float()
    gen, steps = [], []
    for i in range(24):
        nxt = int(lg[-1].argmax()) if i == 0 else int(step[-1].argmax()); gen.append(nxt)
        step = net(torch.tensor([[nxt]]), len(tokens) + i)[1][0].float(); steps.append(step[-1])
im = images[0]
torch.save({"tokens": tokens, "types": types, "start": im.start, "patches": im.patches.float(), "n_vit_h": im.n_vit_h, "n_vit_w": im.n_vit_w, "img_types": im.types,
            "vit_out": rec["vit_out"].float(), "embeds": rec["embeds"].float(), "prompt_logits": lg, "gen": gen, "gen_logits": torch.stack(steps), "prompt": prompt}, os.path.join(out, "fixture.pt"))
print(f"VISFIX {len(tokens)} tokens ({sum(t >= 0 for t in types)} image), ViT grid {im.n_vit_h}x{im.n_vit_w}, caption: {tok.decode(gen)!r} ({time.time()-t0:.0f}s)")
