# The reference ViT in fp32 vs bf16 vs our engine output: is 19% our bug or bf16's nature on this ViT?
import os, sys, glob, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from load import SNAP
sys.path.insert(0, f"{SNAP}/inference")
import json
import model as M, vision as V
from ckpt import Checkpoint
cfg = json.load(open(f"{SNAP}/inference/config.json")); args = M.ModelArgs(**cfg)
fx = torch.load(os.path.join(HERE, "..", "dumps", "vision", "fixture.pt")); eng = torch.load(os.path.join(HERE, "..", "dumps", "vision", "engine_out.pt"))
ck = Checkpoint()
def load(mod, prefix):
    for n, p in mod.named_parameters():
        b, dt, shape = ck.raw(f"{prefix}.{n}"); assert dt == "BF16", (n, dt)
        p.data = torch.from_numpy(b.copy()).view(torch.bfloat16).view(shape).to(p.dtype)
out = {}
for dt in (torch.float32, torch.bfloat16):
    torch.set_default_dtype(dt); vit = V.ViT(args); load(vit, "vision")
    with torch.inference_mode(): out[dt] = vit(fx["patches"].to(dt), fx["n_vit_h"], fx["n_vit_w"]).float()
rel = lambda a, b: float((a - b).norm() / b.norm())
print(f"VITPREC reference bf16 vs fp32: {rel(out[torch.bfloat16], out[torch.float32]):.4f}; fixture(bf16) vs fp32: {rel(fx['vit_out'].float(), out[torch.float32]):.4f}; "
      f"engine vs fp32: {rel(eng['vit'], out[torch.float32]):.4f}; engine vs fixture: {rel(eng['vit'], fx['vit_out'].float()):.4f}")
r32 = out[torch.float32]; rows = lambda a: ((a - r32).norm(dim=-1) / r32.norm(dim=-1).clamp_min(1e-9))
print(f"VITPREC per-row vs fp32: ref-bf16 median {rows(out[torch.bfloat16]).median():.4f} p90 {rows(out[torch.bfloat16]).quantile(0.9):.4f} | engine median {rows(eng['vit']).median():.4f} p90 {rows(eng['vit']).quantile(0.9):.4f}")
# add the fp32 reference outputs to the fixture: the bf16 fixture can only be matched to ~10% by ANY bf16 implementation
torch.set_default_dtype(torch.float32); al = V.Aligner(args); load(al, "aligner")
with torch.inference_mode(): emb32 = al(out[torch.float32], fx["n_vit_h"], fx["n_vit_w"]).float()
fx["vit_out_fp32"], fx["embeds_fp32"] = out[torch.float32], emb32
fx["ref_bf16_vit_rel_err_fp32"] = rel(out[torch.bfloat16], out[torch.float32]); fx["ref_bf16_embeds_rel_err_fp32"] = rel(fx["embeds"].float(), emb32)
torch.save(fx, os.path.join(HERE, "..", "dumps", "vision", "fixture.pt"))
print(f"VITPREC fixture extended: ref bf16 embeds vs fp32 {fx['ref_bf16_embeds_rel_err_fp32']:.4f}; engine embeds vs fp32 {rel(eng['emb'], emb32):.4f}")
