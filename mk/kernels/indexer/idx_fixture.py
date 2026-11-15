"""k12 indexer fixture builder (HOST, oracle venv, DSV41_FAKEQUANT=0): the exact inputs and every intermediate of the
official decode indexer (model.py Indexer.forward M:529-580, select_candidate_blocks M:583-610, Compressor M:429-485)
for the queries the k12 sim runner replays on ttsim.

Sources (DESIGN 7.8; stage instruction 'goldens F1/F5 + f03'):
  f03  the tiny OFFICIAL model (mk/fixtures/f03_tiny.py) re-run teacher-forced on the f03 tf set (prompt 157 + 64 decode
       steps): every index layer (L2/L4 Full r2, L6 Full r1 + candidate source, L8 Reindex with candidates) at every decode
       step; taps INSIDE the reference's own call (Tensor.topk / select_candidate_blocks / Indexer / Compressor wrappers),
       and the dumped tf index_score must equal the captured top-k input bit for bit (else the fixture is refused).
  F1   f1_long dec0/dec1 (positions 1300/1301) at L2, L14 (ratio 2: own keys only when the compressor yields a latent,
       else the LAST owner's = L20's, T073 / decision decode_index_k_semantics = reference), L20 (ratio 1 + candidate
       source), L24 (Reindex on L20's keys + candidates): q/w from the dumped attn_in through the official modules of a
       c07 LayerReplay (real weights, O_DIRECT, no build()); the recomputed selection must equal the dumped index_idxs.
  F5   f5 dec0/dec1 (positions 20480/20481, n_c 20481/20482 > 16,384: the candidate pool restricts) at L20 and L24; the
       recomputed L20 scores / block mask must equal F5's score_sample / cand_block_mask and L24's unmasked scores its
       score_nocand_sample, bit for bit.
Per query it stores (bf16 as uint16 bit patterns): q [H,D] (after RoPE; fp4 fake-quant is off), w [H] (weights_proj(x) x
scale, bf16), ik [n,D] (the index keys the reference scored, n = end_pos // ratio), head [H,n] (einsum output, bf16),
prod [H,n] (relu(head) x w, bf16), score [n] (head sum, bf16), the masked score the reference's topk saw (fp32, -inf),
the candidate mask (Reindex) / kept blocks (candidate source), and the reference selection (positions, offset removed).
Compressor cases (f03 L2/L4 ratio 2, L6 ratio 1): x, kc/sc (fp32), pair state before/after, pooled fp32, latent bf16,
the index key row the owner appended and its entry index.

Usage:  DSV41_FAKEQUANT=0 ~/colibri-src/oracle-venv/bin/python mk/kernels/indexer/idx_fixture.py [f03|f1|f5|all]
Output: mk/kernels/indexer/data/idx_fx_<part>.npz (+ .json meta), mk/kernels/indexer/MANIFEST_idx_fixture.json (sha256).
"""
import hashlib, json, os, sys, time

os.environ.setdefault("DSV41_FAKEQUANT", "0")
HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(MK)
FX = os.path.join(MK, "fixtures")
DATA = os.path.join(HERE, "data")
MANIFEST = os.path.join(HERE, "MANIFEST_idx_fixture.json")
sys.path[:0] = [os.path.join(MK, "engine"), os.path.join(MK, "weights"), FX]

import numpy as np  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def bits16(t):
    """bf16 torch tensor -> uint16 numpy bit patterns (exact)."""
    import torch
    t = t.detach().contiguous()
    assert t.dtype == torch.bfloat16, t.dtype
    return t.view(torch.int16).numpy().view(np.uint16).copy()


def f32(t):
    return t.detach().float().contiguous().numpy().copy()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Sink:
    """Collects cases; each case = dict of arrays + a meta dict; written as one npz (keys '<case>/<name>')."""

    def __init__(self):
        self.arr, self.meta = {}, {}

    def add(self, cid, meta, **arrays):
        assert cid not in self.meta, cid
        self.meta[cid] = meta
        for k, v in arrays.items():
            if v is not None:
                self.arr[f"{cid}/{k}"] = np.ascontiguousarray(v)

    def write(self, part):
        os.makedirs(DATA, exist_ok=True)
        p = os.path.join(DATA, f"idx_fx_{part}.npz")
        np.savez(p, **self.arr)
        json.dump(self.meta, open(p.replace(".npz", ".json"), "w"), indent=1, sort_keys=True)
        return p


# ------------------------------------------------------------------------------------------------- common scoring
def score_parts(M, ix, q, index_k, x):
    """Indexer.forward M:554-559 on given q [1,1,H,D] (post-RoPE) and index_k [1,n,D]: returns head, prod, score, weights
    exactly as the reference computes them (same ops, same order, same dtypes)."""
    import torch
    weights = ix.weights_proj(x) * (ix.softmax_scale * ix.n_heads ** -0.5)
    head = torch.einsum("bshd,btd->bsht", q, index_k)
    prod = head.relu() * weights.unsqueeze(-1)
    score = prod.sum(dim=2)
    return weights, head, prod, score


def make_q(M, kernel, ix, qr, start_pos):
    """M:550-552: q = wq_b(qr) -> [.., H, D], RoPE on the last rope_head_dim at start_pos, fp4 fake-quant (off)."""
    rd = ix.rope_head_dim
    q = ix.wq_b(qr).unflatten(-1, (ix.n_local_heads, ix.index_head_dim))
    M.apply_rotary_emb(q[..., -rd:], ix.freqs_cis[start_pos:start_pos + 1])
    kernel.fp4_act_quant(q, M.fp4_block_size, True)
    return q


def query_case(M, ix, q, weights, head, prod, score, masked, idxs, offset, start_pos, n_c, index_k, extra=None):
    import torch
    k = min(ix.index_topk, int(n_c))
    sel = idxs.reshape(-1).long()
    sel = sel[sel >= 0] - offset
    arrays = dict(q=bits16(q[0, 0]), w=bits16(weights[0, 0]), ik=bits16(index_k[0]), head=bits16(head[0, 0]),
                  prod=bits16(prod[0, 0]), score=bits16(score[0, 0]), masked=f32(masked[0, 0]),
                  ref_sel=np.sort(sel.numpy()).astype(np.int32))
    meta = dict(start_pos=int(start_pos), n_c=int(n_c), k=k, H=int(ix.n_local_heads), D=int(ix.index_head_dim),
                ratio=int(ix.compress_ratio), offset=int(offset), owns_k=bool(ix.owns_k),
                cand_source=bool(ix.is_candidate_source), uses_cand=bool(ix.uses_candidates),
                topk_blocks=int(ix.candidate_topk_blocks), block_size=int(ix.candidate_block_size))
    if extra:
        for kk, v in extra.items():
            if isinstance(v, np.ndarray):
                arrays[kk] = v
            else:
                meta[kk] = v
    return meta, arrays


# ------------------------------------------------------------------------------------------------- f03 (tiny official)
def part_f03():
    import fx_common as fx
    kernel = fx.ref_imports()
    import torch
    import load  # noqa: F401  T042: before model
    import model as M
    import f03_tiny as T
    snap = os.path.join(FX, "f03", "ckpt")
    tfd = os.path.join(FX, "f03", "tf")
    prompt = np.load(os.path.join(tfd, "input_ids.npy")).tolist()
    dec_ids = np.load(os.path.join(tfd, "decode_ids.npy")).tolist()
    net, args = T.build_tiny(snap, max_seq_len=512, verbose=False)
    sink = Sink()
    st = {"phase": None, "topk_in": None, "blocks": None, "mode": None}
    orig_topk, orig_scb = torch.Tensor.topk, M.select_candidate_blocks
    owners = {blk.layer_id: blk.attn.indexer for blk in net.layers
              if blk.attn.indexer is not None and blk.attn.indexer.owns_k}

    def topk_tap(t, *a, **kw):
        if st["mode"] == "ix" and t.dim() == 3 and kw.get("sorted") is False:
            st["topk_in"] = t.detach().clone()
        return orig_topk(t, *a, **kw)

    def scb(logits, compress_lens, topk_blocks, block_size):
        mask = orig_scb(logits, compress_lens, topk_blocks, block_size)
        st["blocks"] = mask[..., ::block_size].detach().clone()
        return mask

    torch.Tensor.topk, M.select_candidate_blocks = topk_tap, scb
    ix_fwd, cmp_fwd = M.Indexer.forward, M.Compressor.forward
    n_bad = {"score": 0, "idx": 0, "dump": 0}

    def ix_wrap(self, x, qr, latent, start_pos, offset):
        L = st["layer"]
        st.update(mode="ix", topk_in=None, blocks=None)
        try:
            idxs = ix_fwd(self, x, qr, latent, start_pos, offset)
        finally:
            st["mode"] = None
        if st["phase"] is None or start_pos == 0:
            return idxs
        with torch.inference_mode():
            end_pos = start_pos + 1
            n_c = end_pos // self.compress_ratio
            index_k = M.shared_attn.index_k[:1, :n_c].clone()
            src = [Lo for Lo, o in owners.items() if M.shared_attn.index_k.data_ptr() == o.k_cache.data_ptr()]
            q = make_q(M, kernel, self, qr, start_pos)
            weights, head, prod, score = score_parts(M, self, q, index_k, x)
            masked = score.clone()
            cand = None
            if self.uses_candidates:
                cand = M.shared_attn.candidates[0, 0, :n_c].clone()
                masked = masked.masked_fill(~M.shared_attn.candidates[:, :, :n_c], -torch.inf)
        if not torch.equal(masked.float(), st["topk_in"].float()):
            n_bad["score"] += 1
        extra = {"key_src": int(src[0]) if src else -1, "has_latent": latent is not None}
        if cand is not None:
            extra["cand"] = cand.numpy().astype(np.uint8)
        if self.is_candidate_source:
            extra["ref_blocks"] = st["blocks"][0, 0].numpy().astype(np.uint8)
        meta, arrays = query_case(M, self, q, weights, head, prod, score, masked, idxs, offset, start_pos, n_c,
                                  index_k, extra)
        meta.update(layer=L, phase=st["phase"], set="f03")
        sink.add(f"f03_{st['phase']}_L{L}", meta, **arrays)
        return idxs

    def cmp_wrap(self, x, start_pos):
        L = st["layer"]
        rec = st["phase"] is not None and start_pos > 0
        if rec:
            pre = {}
            if self.compress_ratio > 1:
                pre = dict(kv_state0=f32(self.kv_state[0]), sc_state0=f32(self.score_state[0]))
        out = cmp_fwd(self, x, start_pos)
        if not rec:
            return out
        with torch.inference_mode():
            arrays = dict(x=bits16(x[0, 0]))
            meta = dict(layer=L, phase=st["phase"], start_pos=int(start_pos), ratio=int(self.compress_ratio),
                        D=int(self.head_dim), emits=out is not None, set="f03")
            if self.compress_ratio > 1:
                xf = x.float()
                kc, sc = self.wkv(xf), self.wgate(xf)
                arrays.update(kc=f32(kc[0, 0]), sc=f32(sc[0, 0]), kv_state1=f32(self.kv_state[0]),
                              sc_state1=f32(self.score_state[0]), **pre)
                if out is not None:
                    pooled = (self.kv_state[:1] * self.score_state[:1].softmax(dim=1)).sum(dim=1, keepdim=True)
                    lat = self.norm(pooled.to(x.dtype))
                    if not torch.equal(lat, out):
                        n_bad["score"] += 1
                    arrays.update(pooled=f32(pooled[0, 0]), pooled_bf16=bits16(pooled.to(x.dtype)[0, 0]),
                                  latent=bits16(out[0, 0]), norm_w=f32(self.norm.weight))
            else:
                kv = self.wkv(x)
                arrays.update(kv_bf16=bits16(kv[0, 0]), latent=bits16(out[0, 0]), norm_w=f32(self.norm.weight))
        sink.add(f"f03cmp_{st['phase']}_L{L}", meta, **arrays)
        return out

    M.Indexer.forward, M.Compressor.forward = ix_wrap, cmp_wrap
    blk_fwds = {}
    for blk in net.layers:
        def bwrap(*a, _f=blk.forward, _L=blk.layer_id, **kw):
            st["layer"] = _L
            return _f(*a, **kw)
        blk_fwds[blk.layer_id] = blk.forward
        blk.forward = bwrap
    try:
        with torch.inference_mode():
            st["phase"] = None
            net(torch.tensor([prompt]))
            for i, t in enumerate(dec_ids):
                st["phase"] = f"dec{i}"
                net(torch.tensor([[int(t)]]), len(prompt) + i)
                # index-key rows the owners appended at this step (entry-sharded append test)
                for Lo, o in owners.items():
                    ratio = o.compress_ratio
                    p = len(prompt) + i
                    if (p + 1) % ratio == 0:
                        j = p // ratio
                        sink.add(f"f03ik_dec{i}_L{Lo}", dict(layer=Lo, phase=f"dec{i}", entry=int(j), ratio=ratio,
                                                            set="f03"), row=bits16(o.k_cache[0, j]))
    finally:
        torch.Tensor.topk, M.select_candidate_blocks = orig_topk, orig_scb
        M.Indexer.forward, M.Compressor.forward = ix_fwd, cmp_fwd
        for blk in net.layers:
            blk.forward = blk_fwds[blk.layer_id]
    # the dumped tf set's index_score must be what we captured (same build, same inputs: bit-exact)
    nchk = 0
    for cid, m in sink.meta.items():
        if not cid.startswith("f03_"):
            continue
        d = np.load(os.path.join(tfd, f"{m['phase']}_L{m['layer']}_x.npz"))
        ref = d["index_score"][0, 0]
        mine = sink.arr[f"{cid}/masked"]
        if not np.array_equal(ref, mine):
            n_bad["dump"] += 1
        a = np.load(os.path.join(tfd, f"{m['phase']}_L{m['layer']}.npz"))
        sel = a["index_idxs"][0, 0]
        sel = np.sort(sel[sel >= 0] - m["offset"])
        if not np.array_equal(sel, sink.arr[f"{cid}/ref_sel"]):
            n_bad["idx"] += 1
        nchk += 1
    log(f"[f03] {len(sink.meta)} cases, {nchk} index queries checked vs the tf dump: bad {n_bad}")
    if any(n_bad.values()):
        raise SystemExit(f"f03 fixture refused: {n_bad}")
    return sink, {"f03_checked": nchk, "f03_bad": n_bad}


# ------------------------------------------------------------------------------------------------- F1 / F5 (real model)
def real_setup():
    from replay import layer as RL, rio, rows as RW
    kernel, M, E = RL.ref_imports()
    M.fp8_gemm = RW.fp8_gemm_lean
    cfg = RL.load_cfg()
    st = rio.SafeTensors(RL.SNAP)
    return RL, rio, kernel, M, cfg, st


def real_query(RL, kernel, M, lr, x, start_pos, index_k, offset, cand_mask=None):
    """attn_in -> qr (M:768) -> q, weights, scores (M:550-559) with the layer's own modules; masks as M:569-575."""
    import torch
    a = lr.blk.attn
    ix = a.indexer
    if ix.freqs_cis is None:
        ix.freqs_cis = a.freqs_cis
    with torch.inference_mode():
        x = torch.as_tensor(x).to(torch.bfloat16)
        qr = a.q_norm(a.wq_a(x))
        q = make_q(M, kernel, ix, qr, start_pos)
        weights, head, prod, score = score_parts(M, ix, q, index_k, x)
        masked = score.clone()
        if cand_mask is not None:
            masked = masked.masked_fill(~cand_mask.view(1, 1, -1), -torch.inf)
        n_c = (start_pos + 1) // ix.compress_ratio
        k = min(ix.index_topk, n_c)
        idxs = masked.topk(k, dim=-1, sorted=False).indices.sort(dim=-1).values
        idxs = torch.where(idxs < n_c, idxs + offset, -1).int()
    return q, weights, head, prod, score, masked, idxs


def bf16_cache(arr, n):
    import torch
    return torch.as_tensor(np.ascontiguousarray(arr[:, :n])).to(torch.bfloat16)


def part_f1():
    import torch
    RL, rio, kernel, M, cfg, st = real_setup()
    d = os.path.join(FX, "f1_long")
    Sn = len(np.load(os.path.join(d, "input_ids.npy")))
    sink, info = Sink(), {"f1_sel_equal": 0, "f1_sel_checked": 0, "f1_sel_mismatch": []}
    lrs = {L: RL.LayerReplay(L, cfg, 2048, st, None, log=log) for L in (2, 14, 20, 24)}
    c20pre = np.load(os.path.join(d, "prefill_L20_cache.npz"))["index_k_cache"]
    c20dec = np.load(os.path.join(d, "dec1_L20_cache.npz"))["index_k_cache"]
    for i in range(2):
        p = Sn + i
        cand20 = None
        for L in (2, 14, 20, 24):
            lr = lrs[L]
            ix = lr.blk.attn.indexer
            ratio = ix.compress_ratio
            n_c = (p + 1) // ratio
            dump = np.load(os.path.join(d, f"dec{i}_L{L}.npz"))
            if ratio == 2:
                if (p + 1) % 2 == 0:       # own latent this step: own keys (after this step's append)
                    own = np.load(os.path.join(d, f"dec1_L{L}_cache.npz"))["index_k_cache"]
                    ik, src = bf16_cache(own, n_c), L
                else:                       # T073: the last owner's (L20's) cache as of the previous token
                    prev = c20pre if i == 0 else c20dec
                    ik, src = bf16_cache(prev, n_c), 20
                    if i == 1:
                        raise AssertionError("dec1 is an odd position: ratio 2 has a latent")
            else:
                ik, src = bf16_cache(c20dec, n_c), 20
            cm = None
            if ix.uses_candidates:
                cm = cand20
            q, w, head, prod, score, masked, idxs = real_query(RL, kernel, M, lr, dump["attn_in"], p, ik, 128, cm)
            extra = {"key_src": src}
            if ix.is_candidate_source:
                blocks = M.select_candidate_blocks(masked, n_c, ix.candidate_topk_blocks, ix.candidate_block_size)
                cand20 = blocks[0, 0].clone()
                extra["ref_blocks"] = blocks[0, 0, ::ix.candidate_block_size].numpy().astype(np.uint8)
            if cm is not None:
                extra["cand"] = cm.numpy().astype(np.uint8)
            meta, arrays = query_case(M, ix, q, w, head, prod, score, masked, idxs, 128, p, n_c, ik, extra)
            ref = dump["index_idxs"][0, 0]
            ref = np.sort(ref[ref >= 0] - 128)
            ok = np.array_equal(ref, arrays["ref_sel"])
            info["f1_sel_checked"] += 1
            info["f1_sel_equal"] += int(ok)
            if not ok:
                info["f1_sel_mismatch"].append(f"dec{i}_L{L}")
            arrays["dump_sel"] = ref.astype(np.int32)
            meta.update(layer=L, phase=f"dec{i}", set="f1_long", sel_equals_dump=bool(ok))
            sink.add(f"f1_dec{i}_L{L}", meta, **arrays)
            log(f"[f1] dec{i} L{L}: n_c {n_c} key_src L{src} k {meta['k']} selection == dump: {ok}")
    return sink, info


def part_f5():
    import torch
    RL, rio, kernel, M, cfg, st = real_setup()
    d = os.path.join(FX, "f5")
    Sn = len(np.load(os.path.join(d, "input_ids.npy")))
    msl = Sn + 64
    lr20 = RL.LayerReplay(20, cfg, msl, st, None, log=log)
    lr24 = RL.LayerReplay(24, cfg, msl, st, None, log=log)
    c20 = np.load(os.path.join(d, "dec1_L20_cache.npz"))["index_k_cache"]
    sink, info = Sink(), {"f5_checks": {}}
    for i in range(2):
        p = Sn + i
        n_c = p + 1
        ik = bf16_cache(c20, n_c)
        d20 = np.load(os.path.join(d, f"dec{i}_L20.npz"))
        c20x = np.load(os.path.join(d, f"dec{i}_L20_cand.npz"))
        q, w, head, prod, score, masked, idxs = real_query(RL, kernel, M, lr20, d20["attn_in"], p, ik, 128)
        ix = lr20.blk.attn.indexer
        blocks = M.select_candidate_blocks(masked, n_c, ix.candidate_topk_blocks, ix.candidate_block_size)
        chk = dict(score_eq=bool(np.array_equal(c20x["score_sample"][0], f32(masked[0, 0]))),
                   blocks_eq=bool(np.array_equal(c20x["cand_block_mask"][0, 0].astype(bool),
                                                 blocks[0, 0, ::ix.candidate_block_size].numpy())))
        ref = d20["index_idxs"][0, 0]
        ref = np.sort(ref[ref >= 0] - 128)
        extra = {"key_src": 20, "ref_blocks": blocks[0, 0, ::ix.candidate_block_size].numpy().astype(np.uint8)}
        meta, arrays = query_case(M, ix, q, w, head, prod, score, masked, idxs, 128, p, n_c, ik, extra)
        chk["sel_eq"] = bool(np.array_equal(ref, arrays["ref_sel"]))
        arrays["dump_sel"] = ref.astype(np.int32)
        meta.update(layer=20, phase=f"dec{i}", set="f5", **{f"chk_{k}": v for k, v in chk.items()})
        sink.add(f"f5_dec{i}_L20", meta, **arrays)
        info["f5_checks"][f"dec{i}_L20"] = chk
        log(f"[f5] dec{i} L20 n_c {n_c}: {chk}")
        # L24: Reindex on L20's keys inside L20's candidate blocks
        cand = blocks[0, 0].clone()
        d24 = np.load(os.path.join(d, f"dec{i}_L24.npz"))
        c24x = np.load(os.path.join(d, f"dec{i}_L24_cand.npz"))
        q, w, head, prod, score, masked, idxs = real_query(RL, kernel, M, lr24, d24["attn_in"], p, ik, 128, cand)
        ix = lr24.blk.attn.indexer
        ref = d24["index_idxs"][0, 0]
        ref = np.sort(ref[ref >= 0] - 128)
        chk = dict(score_nocand_eq=bool(np.array_equal(c24x["score_nocand_sample"][0], f32(score[0, 0]))))
        extra = {"key_src": 20, "cand": cand.numpy().astype(np.uint8)}
        meta, arrays = query_case(M, ix, q, w, head, prod, score, masked, idxs, 128, p, n_c, ik, extra)
        chk["sel_eq"] = bool(np.array_equal(ref, arrays["ref_sel"]))
        arrays["dump_sel"] = ref.astype(np.int32)
        meta.update(layer=24, phase=f"dec{i}", set="f5", **{f"chk_{k}": v for k, v in chk.items()})
        sink.add(f"f5_dec{i}_L24", meta, **arrays)
        info["f5_checks"][f"dec{i}_L24"] = chk
        log(f"[f5] dec{i} L24 n_c {n_c}: {chk}")
    return sink, info


def main():
    parts = sys.argv[1:] or ["all"]
    if parts == ["all"]:
        parts = ["f03", "f1", "f5"]
    man = json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {"files": {}, "info": {}}
    for part in parts:
        t0 = time.time()
        sink, info = {"f03": part_f03, "f1": part_f1, "f5": part_f5}[part]()
        p = sink.write(part)
        man["files"][os.path.relpath(p, MK)] = sha_file(p)
        man["files"][os.path.relpath(p.replace(".npz", ".json"), MK)] = sha_file(p.replace(".npz", ".json"))
        info.update(n_cases=len(sink.meta), wall_s=round(time.time() - t0, 1), built=time.strftime("%Y-%m-%d %H:%M:%S"))
        man["info"][part] = info
        log(f"[{part}] wrote {p} ({os.path.getsize(p) / 1e6:.1f} MB) in {time.time() - t0:.1f}s")
    man["generator"] = {"path": os.path.relpath(os.path.abspath(__file__), MK), "sha256": sha_file(os.path.abspath(__file__))}
    json.dump(man, open(MANIFEST, "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
