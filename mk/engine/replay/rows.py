"""c07 row-level replay: single prefill queries and cache rows, from injected X/PRE and caches (DESIGN 7.5 L7/L10, F11).

Every function mirrors the official model.py lines it cites, called on the official module objects of a LayerReplay
(replay/layer.py), restricted to the requested rows.

Bit-exactness against a BATCHED reference (a prefill chunk of S rows) rests on one measured property of the CPU torch
2.13 / MKL build (c07 selftest, mk/knowledge/TRAPS.md): an fp32 GEMM row comes out bit-identical to the same row of an
S-row GEMM (S % 4 == 0) when it is computed inside a batch whose row count is a multiple of 4, while a 1-row GEMM (the
decode shape) takes another kernel path. bf16 GEMMs (oneDNN) are row-count invariant for M >= 2 but a 1-row bf16 GEMM
also accumulates in another order (visible only when the bf16 rounding flips, ~1 row in 5); per-row reductions and the
index-score einsum (M = 32 heads per query) are invariant. So rows recomputed from a prefill are evaluated in
zero-padded batches of 4k rows (`pad4`, `lin`), rows a decode step wrote are evaluated one at a time (M = 1), as the
reference did (a 1-row GEMV also depends on the weight's address mod 64: rio.SafeTensors.torch keeps the reference's
mmap alignment). Two things a row subset cannot reproduce, so the single-query MoE / mHC tail is a tolerance result
(measured in c07: <= 1-2 bf16 ulp): the routed-expert GEMMs see the batch composition of the reference's expert loop,
and elementwise transcendental ops (the Sinkhorn sigmoid) take the vector body or the scalar tail of a tensor depending
on the row's position in it. The attention path (q, window/compressed K, indexer scores, top-k, sparse_attn, wo_a/wo_b)
is row-position invariant and gated bit-exact.
"""
import torch

from . import topk as TK
from .layer import ref_imports


def pad4(t, dim=1):
    """Zero-pad `dim` to a multiple of 4 rows -> (padded, n)."""
    n = t.size(dim)
    p = (-n) % 4
    if p == 0:
        return t, n
    shape = list(t.shape)
    shape[dim] = p
    return torch.cat([t, t.new_zeros(shape)], dim=dim), n


def lin(mod, x, batched=True):
    """mod(x) over rows: batched = one zero-padded 4k-row call (prefill rows), else one call per row (decode rows)."""
    if batched:
        xp, n = pad4(x)
        return mod(xp)[:, :n]
    return torch.cat([mod(x[:, i:i + 1]) for i in range(x.size(1))], dim=1)


def _rope_rows(x_tail, freqs_rows, inverse=False):
    """apply_rotary_emb (M:392-406) with per-row freqs [m, 32] (x_tail [1, m, 64] or [1, m, h, 64]), in place."""
    _, M, _ = ref_imports()
    return M.apply_rotary_emb(x_tail, freqs_rows, inverse)


@torch.inference_mode()
def attn_input(lr, X, PRE):
    """x = attn_norm(hc_pre(X, PRE)) (M:983-984): X [1, m, 4, d] bf16, PRE [1, m, 4] fp32 -> [1, m, d] bf16."""
    blk = lr.blk
    return blk.attn_norm(blk.hc_pre(torch.as_tensor(X).to(torch.bfloat16), torch.as_tensor(PRE).float()))


@torch.inference_mode()
def engram_rows(lr, engram_in, engram_hash):
    """Engram.forward (M:350-365) on rows (one fp8 GEMM: padded batch)."""
    blk = lr.blk
    xin, n = pad4(torch.as_tensor(engram_in).to(torch.bfloat16))
    hh, _ = pad4(torch.as_tensor(engram_hash).long())
    return blk.engram(xin, hh, None)[:, :n]


# ----------------------------------------------------------------------------------------------- cache rows
@torch.inference_mode()
def window_rows(lr, x, positions, batched=True):
    """Window K rows (M:705-707): kv_norm(wkv(x)), RoPE at the row's position, fp8 fake-quant (a no-op in device
    semantics). x [1, m, d] bf16 -> [1, m, 512] bf16. batched=True for prefill rows, False for decode rows (M = 1 each)."""
    kernel, M, _ = ref_imports()
    a = lr.blk.attn
    pos = torch.as_tensor(positions).long()
    kv = a.kv_norm(lin(a.wkv, x, batched))
    _rope_rows(kv[..., -a.rope_head_dim:], a.freqs_cis[pos])
    kernel.act_quant(kv, M.fp8_block_size, M.scale_fmt, M.scale_dtype, True)
    return kv


def _key_and_ckv(lr, lat, first_pos, batched=True):
    """From the PRE-RoPE latent [1, m, 512] of entries whose group starts at first_pos: the index key (Indexer M:544-546,
    owners only) and the cache row (Attention._compress_kv M:758-760). Returns (ik or None, ckv, lat_pre)."""
    kernel, M, _ = ref_imports()
    a = lr.blk.attn
    rd = a.rope_head_dim
    fr = a.freqs_cis[torch.as_tensor(first_pos).long()]
    lat_pre = lat.clone()
    ik = None
    if a.indexer is not None and a.indexer.owns_k:
        ik = a.indexer.k_norm(lin(a.indexer.wk, lat, batched))
        _rope_rows(ik[..., -rd:], fr)
        kernel.fp4_act_quant(ik, M.fp4_block_size, True)
    _rope_rows(lat[..., -rd:], fr)
    kernel.fp4_act_quant(lat, 16, True, scale_dtype=torch.float8_e4m3fn)
    return ik, lat, lat_pre


@torch.inference_mode()
def ratio2_groups(lr, x_pairs, groups):
    """Compressed entries of PREFILL groups g (positions 2g, 2g+1) of a ratio-2 KV source: the official Compressor
    forward at start_pos 0 on the pairs (M:464-475, 485; an even row count, so its tail state is untouched), padded with
    zero pairs to a multiple of 4 rows. x_pairs [1, 2m, d] bf16 = rows (2g, 2g+1) per group, in order.
    Returns (ik [1, m, 128] or None, ckv [1, m, 512], lat_pre [1, m, 512])."""
    comp = lr.blk.attn.compressor
    assert comp is not None and comp.compress_ratio == 2
    m = len(groups)
    xx = x_pairs
    if m % 2:                                                   # 2m rows -> 2(m+1): a multiple of 4
        xx = torch.cat([xx, xx.new_zeros(1, 2, xx.size(-1))], dim=1)
    lat = comp(xx, 0)[:, :m]
    return _key_and_ckv(lr, lat, 2 * torch.as_tensor(groups).long())


@torch.inference_mode()
def ratio2_group_decode(lr, x_prev, x_last, g):
    """Entry g written by the DECODE step at p = 2g+1 (M:476-482): kc/sc of positions 2g and 2g+1 each from a 1-row GEMM
    (two decode steps), pooled over the 2 state slots, normed; then key + cache row at position 2g."""
    comp = lr.blk.attn.compressor
    rows = []
    for xr in (x_prev, x_last):
        xf = xr.float()
        rows.append((comp.wkv(xf), comp.wgate(xf)))
    kv_state = torch.cat([r[0] for r in rows], dim=1)            # [1, 2, 512] (slot = position % 2)
    sc_state = torch.cat([r[1] for r in rows], dim=1)
    kv = (kv_state * sc_state.softmax(dim=1)).sum(dim=1, keepdim=True)
    lat = comp.norm(kv.to(x_last.dtype))
    return _key_and_ckv(lr, lat, torch.tensor([2 * g]), batched=False)


@torch.inference_mode()
def ratio1_rows(lr, x, positions, batched=True):
    """Ratio-1 (L20) entries of the given positions: comp_norm(comp_wkv(x)) (M:461-462) then key + cache row at the
    row's own position. batched: prefill rows (padded 4k batch); else decode rows (M = 1 each)."""
    comp = lr.blk.attn.compressor
    assert comp is not None and comp.compress_ratio == 1
    lat = comp.norm(lin(comp.wkv, x, batched))
    return _key_and_ckv(lr, lat, torch.as_tensor(positions).long(), batched)


# ----------------------------------------------------------------------------------------------- one query (prefill)
@torch.inference_mode()
def index_scores_rows(lr, x, qr, rows, index_k, S, cand_mask=None):
    """Indexer.forward (M:550-575) for prefill query rows `rows` of an S-row chunk at start_pos 0: own q / weights vs
    `index_k` [1, >= S//r, 128] bf16 (the index-key owner's cache). Returns (index_score [1, m, S//r] bf16 with the
    reach mask -inf, compress_lens [m, 1]). cand_mask [1, m, S//r] bool restricts (Reindex, M:575)."""
    kernel, M, _ = ref_imports()
    a = lr.blk.attn
    ix = a.indexer
    ratio, rd = ix.compress_ratio, ix.rope_head_dim
    rows = torch.as_tensor(rows).long()
    m = rows.numel()
    qrp, _ = pad4(qr)
    q = ix.wq_b(qrp).unflatten(-1, (ix.n_local_heads, ix.index_head_dim))[:, :m]
    _rope_rows(q[..., -rd:], a.freqs_cis[rows])
    kernel.fp4_act_quant(q, M.fp4_block_size, True)
    n = S // ratio
    ik = index_k[:1, :n]
    weights = lin(ix.weights_proj, x) * (ix.softmax_scale * ix.n_heads ** -0.5)
    index_score = torch.einsum("bshd,btd->bsht", q, ik)
    index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
    compress_lens = ((rows + 1) // ratio).unsqueeze(-1)
    index_score.masked_fill_(torch.arange(n) >= compress_lens, -torch.inf)
    if cand_mask is not None:
        index_score = index_score.masked_fill(~cand_mask, -torch.inf)
    return index_score, compress_lens


@torch.inference_mode()
def query_rows(lr, rows, S, x=None, X=None, PRE=None, win_kv=None, comp_kv=None, index_k=None, src_idxs=None,
               cand_mask=None, rule="ref", moe=False, sel_override=None):
    """Single-query (row-subset) replay of a PREFILL chunk of S rows at start_pos 0 (M:765-789) for query rows `rows`.
    Inputs (all injected; rows are absolute chunk positions):
      x [1, m, d] bf16 (attention input), or X [1, m, 4, d] + PRE [1, m, 4] to build it (and to run the block tail)
      win_kv(positions) -> [1, len, 512] bf16: the chunk's window K rows (dumped or recomputed with window_rows)
      comp_kv [1, >= S//r, 512] bf16: the KV source's compressed cache after the chunk
      index_k: the index-key owner's cache (Full/Reindex);  src_idxs [1, m, k]: the source's top-k rows (Reuse)
      cand_mask [1, m, S] bool: L20's candidate mask rows (Reindex); for L20 itself it is computed and returned
      rule: 'ref' = torch.topk like model.py, 'device' = (score desc, index asc) at block and entry level
      sel_override [1, m, k]: attend over this selection instead of the recomputed one (scores the attention path
        independently of the tie order; the recomputed selection is still returned as 'idxs')
    Returns a dict of the row outputs (x, q, index_score, candidates, idxs, sa_out, attn_out[, blk_out, ffn_pre, ...])."""
    kernel, M, _ = ref_imports()
    blk, a = lr.blk, lr.blk.attn
    rows = torch.as_tensor(rows).long()
    m = rows.numel()
    if x is None:
        x = attn_input(lr, X, PRE)
    freqs = a.freqs_cis[rows]
    rd, win, ratio = a.rope_head_dim, a.window_size, a.compress_ratio
    xp, _ = pad4(x)
    qr = a.q_norm(a.wq_a(xp))
    q = a.wq_b(qr).unflatten(-1, (a.n_local_heads, a.head_dim))[:, :m]
    qr = qr[:, :m]
    _rope_rows(q[..., -rd:], freqs)
    out = {"x": x, "q": q}
    # window slots (M:417-420): query t sees chunk rows max(0, t-127) .. t
    wn = min(S, win)
    wpos = (rows.unsqueeze(1) - win + 1).clamp(0) + torch.arange(wn)
    wpos = torch.where(wpos > rows.unsqueeze(1), -1, wpos)
    need = sorted(set(wpos[wpos >= 0].tolist()) | {0})       # compact row 0 = chunk row 0 (masked slots read row 0)
    cmap = {p: i for i, p in enumerate(need)}
    kv_win = win_kv(torch.tensor(need))
    idx_win = torch.where(wpos >= 0, torch.tensor([[cmap.get(int(p), 0) for p in r] for r in wpos.clamp(min=0)]), -1)
    kv_parts, idx_parts = [kv_win], [idx_win]
    if ratio:
        n = S // ratio
        if a.is_index_source:
            score, clens = index_scores_rows(lr, x, qr, rows, index_k, S,
                                             cand_mask if a.indexer.uses_candidates else None)
            out["index_score"] = score
            if a.indexer.is_candidate_source:
                sel_blocks = M.select_candidate_blocks if rule == "ref" else TK.select_candidate_blocks_device
                out["candidates"] = sel_blocks(score, clens, a.indexer.candidate_topk_blocks, a.indexer.candidate_block_size)
            k = min(a.indexer.index_topk, n)
            idxs = TK.indexer_select(score, k, clens, S, rule)
        else:
            idxs = torch.as_tensor(src_idxs).int()
        out["idxs"] = idxs
        if sel_override is not None:
            idxs = torch.as_tensor(sel_override).int()
        # compressed rows the queries reference, compact layout after the window rows, same per-row order
        cj = idxs[idxs >= 0].long() - S
        cneed = sorted(set(cj.tolist()))
        c0 = len(need)
        cm = {j: c0 + i for i, j in enumerate(cneed)}
        if cneed:
            kv_parts.append(comp_kv[:1, torch.tensor(cneed)])
        idx_c = torch.where(idxs >= 0, torch.tensor([[cm.get(int(v) - S, 0) for v in r] for r in idxs[0].clamp(min=0)]).unsqueeze(0), -1)
        idx_parts.append(idx_c[0] if idx_c.dim() == 3 else idx_c)
    kv = torch.cat(kv_parts, dim=1)
    tk = torch.cat([p if p.dim() == 2 else p[0] for p in idx_parts], dim=-1).unsqueeze(0).int()
    o = M.sparse_attn(q, kv, a.attn_sink, tk, a.softmax_scale)
    out["sa_out"] = o.clone()
    _rope_rows(o[..., -rd:], freqs, True)
    o, _ = pad4(o.view(1, m, a.n_local_groups, -1))
    wo_a = a.wo_a.weight.view(a.n_local_groups, a.o_lora_rank, -1)
    o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
    out["attn_out"] = a.wo_b(o.flatten(2))[:, :m]
    if moe:
        assert X is not None and PRE is not None
        Xb = torch.as_tensor(X).to(torch.bfloat16)
        Xp, _ = pad4(Xb)
        apre, apost, acomb = blk.hc_mixes(Xp, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base)
        ao, _ = pad4(out["attn_out"])
        h = blk.hc_post(ao, Xp, apost, acomb)
        fpre, fpost, fcomb = blk.hc_mixes(h, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base)
        f_in = blk.ffn_norm(blk.hc_pre(h, apre))
        f_out = blk.ffn(f_in, None)
        out.update(ffn_in=f_in[:, :m], ffn_out=f_out[:, :m], blk_out=blk.hc_post(f_out, h, fpost, fcomb)[:, :m],
                   ffn_pre=fpre[:, :m], hc_attn_pre=apre[:, :m])
    return out


def sparse_attn_lean(q, kv, attn_sink, topk_idxs, softmax_scale, chunk=128):
    """dsv41/ref/kernel.py sparse_attn with the gather taken BEFORE the fp32 cast (rows of kv, then .float()): the same
    gathered values in the same order, so the same results, without materializing kv.float() (2 GiB at 1M context).
    Equivalence is gated in the c07 selftest and on F5 decode."""
    b, s, h, d = q.shape
    out = torch.empty_like(q)
    for c0 in range(0, s, chunk):
        idx = topk_idxs[:, c0: c0 + chunk].long()
        valid = idx >= 0
        ic = idx.clamp(min=0)
        g = torch.stack([kv[bi][ic[bi]] for bi in range(b)]).float()                       # [b,c,k,d]
        sc = torch.einsum("bchd,bckd->bchk", q[:, c0: c0 + chunk].float(), g) * softmax_scale
        sc = sc.masked_fill(~valid.unsqueeze(2), float("-inf"))
        sink = attn_sink.float().view(1, 1, h, 1).expand(b, idx.size(1), h, 1)
        p = torch.cat([sc, sink], dim=-1).softmax(dim=-1)[..., :-1]
        out[:, c0: c0 + chunk] = torch.einsum("bchk,bckd->bchd", p, g).to(q.dtype)
    return out


def fp8_gemm_lean(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    """dsv41/ref/kernel.py fp8_gemm with the fp32 weight built in place row block by row block: the same fp32 values
    (fp8 x 2^k products are exact), the same `deq_act(a) @ W.T` BLAS call on a fresh 64-B aligned W, so the same
    result, without the shim's three weight-sized fp32 temporaries (1.9 GB for Engram's wkv [25600, 6144]).
    Equivalence is gated in the c07 selftest on real weights."""
    kernel, _, _ = ref_imports()
    n, k = b.shape
    W = torch.empty(n, k, dtype=torch.float32)
    sf = b_s.float()
    for r0 in range(0, n, block_size):
        r1 = min(n, r0 + block_size)
        srow = sf[r0 // block_size].repeat_interleave(block_size)[:k]
        torch.mul(b[r0:r1].float(), srow, out=W[r0:r1])
    out = kernel._deq_act(a, a_s, block_size) @ W.T
    return out.to(torch.get_default_dtype())
