"""Top-k selection rules and hierarchical tie adjudication for the indexer's two-level top-k (mk41 DESIGN 7.5 L4/L7/L10,
critic F09).

The reference picks with torch.topk (model.py M:579 entry level, M:607 block level), whose order among EQUAL values is
implementation-defined; the device picks deterministically by (score desc, index asc) ("device rule", DESIGN P8). Index
scores are bf16, so ties at the k-th value are common (F09: the 2048th candidate-block max is tied on ~95% of F5 queries
with more than 16,384 compressed positions). Two selections from the SAME scores can therefore differ only inside the tie
class at the boundary value v* (the k-th largest score); anything else is a real difference ("unexcused").

  topk_device(scores, k)                       indices of the k largest, ties -> lower index first
  select_candidate_blocks_device(...)          model.select_candidate_blocks with the device rule
  indexer_select(score, k, compress_lens, offset, rule)   M:578-580 with either rule
  check_selection(scores, sel, k)              is `sel` a valid top-k of `scores`? (unexcused counts)
  tieadj_overlap(scores, a, b, k)              |a ∩ b| with tied swaps credited, over |b|
  blocks_of(score_row, nc, bs) / block_check   block-level versions (pinned newest block = +inf, M:604-605)
"""
import torch
import torch.nn.functional as F


def topk_device(scores, k, dim=-1):
    """(values, indices) of the k largest along `dim`, ties broken by LOWER index first: a stable descending sort keeps
    equal elements in ascending index order."""
    v, i = torch.sort(scores, dim=dim, descending=True, stable=True)
    return v.narrow(dim, 0, k), i.narrow(dim, 0, k)


def block_scores(logits, compress_lens, block_size):
    """M:598-605: per-block max (-inf padded), the block holding the newest position pinned to +inf."""
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    return scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)


def select_candidate_blocks_device(logits, compress_lens, topk_blocks, block_size):
    """model.select_candidate_blocks (M:583-610) with the device rule at the block level."""
    width = logits.size(-1)
    scores = block_scores(logits, compress_lens, block_size)
    num_blocks = scores.size(-1)
    top_v, top_i = topk_device(scores, min(topk_blocks, num_blocks))
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top_i, top_v > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def indexer_select(index_score, topk, compress_lens, offset, rule="ref"):
    """M:578-580: top-k by score, re-sorted into position order; unreachable -> -1, the rest shifted by offset."""
    if rule == "ref":
        idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
    else:
        idxs = topk_device(index_score, topk)[1].sort(dim=-1).values
    return torch.where(idxs < compress_lens, idxs + offset, -1).int()


# ------------------------------------------------------------------------------------------------- adjudication
def _boundary(scores, k):
    """k-th largest value (with multiplicity) of a 1-D float tensor; k <= numel."""
    return torch.topk(scores.float(), k).values[-1]


def check_selection(scores, sel, k):
    """scores: 1-D (the exact CPU scores, -inf where masked/unreachable); sel: 1-D LongTensor of selected positions.
    A valid top-k holds every position strictly above v*, none strictly below, and exactly k - |above| tied ones.
    Returns dict(n_sel, v_star, n_above, n_tie, missing_above, below, tie_count_ok, ok)."""
    s = scores.float()
    k = min(k, s.numel())
    sel = torch.as_tensor(sel, dtype=torch.long)
    if k == 0:
        return dict(n_sel=int(sel.numel()), v_star=None, n_above=0, n_tie=0, n_tie_needed=0, missing_above=0,
                    below=int(sel.numel()), tie_count_ok=int(sel.numel() == 0), dup=0, ok=int(sel.numel() == 0))
    vstar = _boundary(s, k)
    above = s > vstar
    tie = s == vstar
    insel = torch.zeros_like(above)
    insel[sel] = True
    missing_above = int((above & ~insel).sum())
    below = int((insel & ~above & ~tie).sum())
    n_tie_needed = k - int(above.sum())
    tie_count_ok = int(int((insel & tie).sum()) == n_tie_needed)
    dup = int(sel.numel() != torch.unique(sel).numel())
    ok = int(missing_above == 0 and below == 0 and tie_count_ok and sel.numel() == k and not dup)
    return dict(n_sel=int(sel.numel()), v_star=float(vstar), n_above=int(above.sum()), n_tie=int(tie.sum()),
                n_tie_needed=n_tie_needed, missing_above=missing_above, below=below, tie_count_ok=tie_count_ok,
                dup=dup, ok=ok)


def tieadj_overlap(scores, a, b, k):
    """Overlap of selection a with reference b (both from `scores`): |a ∩ b| plus swaps inside the boundary tie class
    (a tied entry of a that b left out, matched against a tied entry of b that a left out), over |b|."""
    s = scores.float()
    k = min(k, s.numel())
    if k == 0:
        return dict(raw=1.0, tieadj=1.0, n_diff=0, n_tied_swaps=0)
    vstar = _boundary(s, k)
    a = set(int(x) for x in torch.as_tensor(a).tolist())
    b = set(int(x) for x in torch.as_tensor(b).tolist())
    inter = len(a & b)
    a_only = [x for x in a - b if float(s[x]) == float(vstar)]
    b_only = [x for x in b - a if float(s[x]) == float(vstar)]
    return dict(raw=inter / max(len(b), 1), tieadj=(inter + min(len(a_only), len(b_only))) / max(len(b), 1),
                n_diff=len(a ^ b), n_tied_swaps=min(len(a_only), len(b_only)))


def valid_positions(idxs_row, offset):
    """Selected positions of one row of indexer output (M:580): entries >= 0, minus the offset."""
    r = torch.as_tensor(idxs_row).long()
    return r[r >= 0] - offset


def block_check(logits_row, nc, block_size, topk_blocks, kept_blocks):
    """Block-level validity of a candidate set for one query: logits_row = the query's index scores over all positions
    (-inf beyond reach), nc = compress_len, kept_blocks = 1-D bool [num_blocks]. Same rule as check_selection on the
    block scores, after dropping -inf blocks (M:609)."""
    bsc = block_scores(logits_row.unsqueeze(0), torch.tensor([[nc]]), block_size)[0]
    nb = bsc.numel()
    kk = min(topk_blocks, nb)
    finite = int((bsc > -torch.inf).sum())
    sel = torch.nonzero(kept_blocks.bool()).flatten()
    if finite <= kk:                         # every reachable block is kept: no boundary, no ties
        want = torch.nonzero(bsc > -torch.inf).flatten()
        ok = int(torch.equal(sel, want))
        return dict(ok=ok, n_blocks=nb, finite=finite, n_kept=int(sel.numel()), v_star=None, n_tie=0,
                    missing_above=int(len(set(want.tolist()) - set(sel.tolist()))),
                    below=int(len(set(sel.tolist()) - set(want.tolist()))), tie_count_ok=1)
    r = check_selection(bsc, sel, kk)
    r.update(n_blocks=nb, finite=finite, n_kept=int(sel.numel()))
    return r
