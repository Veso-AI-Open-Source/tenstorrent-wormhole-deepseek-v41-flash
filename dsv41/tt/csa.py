"""Compressed Sparse Attention 2 on the mesh, v0 PREFILL (stock ops).

Three layer modes (model.py Attention/Compressor/Indexer):
  full    : this layer compresses its own KV (one 512-d latent per `ratio` tokens), owns the index
            keys, and runs the indexer. Layers 2, 8, 14 (ratio 2) and 20 (ratio 1, candidate source).
  reindex : reuses the source's compressed KV and index keys, runs its OWN index query. 24, 28, 32, 36.
  reuse   : reuses compressed KV AND the selection published by the last index source.

v0 trick: the reference gathers each query's top-512 compressed entries and attends over them. Dense
attention over ALL compressed entries with an additive mask that is 0 on exactly those entries is the
same function, needs no gather/scatter, and costs O(s * s/ratio): right for bring-up (<= a few K
tokens), wrong for long context (s17 replaces it with a row gather).
"""
import torch
import ttnn
from mesh import to_dev, mm, TP, rms_norm, blend_row
from attn import Attention, StepCtx, all_reduce_sum, attn_reduce, NEG, WIN, H, D
import rope
import attn as _attn

IDX_HEADS, IDX_DIM, TOPK = 32, 128, 512
import os as _os
# env overrides exist so the long-context code paths can be exercised (and gated) on short sequences
# MK_ATTN_SELECT=1: the sparse (n_c > TOPK) decode step's top-512 selection mask comes from one one-core kernel
# (rope_cache.cpp MODE_TOPK_MASK, 116 us) instead of add/ttnn.topk/slice/ge/sub/mul/add/copy (~3.1 ms at 1024 entries)
ATTN_SELECT = _os.environ.get("MK_ATTN_SELECT", "0") == "1"
# MK_ATTN_MASKED=1: the sparse decode step's softmax runs the fused kernel with the selection mask instead of
# stock scale/add-mask/concat/softmax/slice
ATTN_MASKED = _os.environ.get("MK_ATTN_MASKED", "0") == "1"
CSA_POOL_FAST = _os.environ.get("MK_CSA_POOL_FAST", "1") == "1"
import mesh as _mesh
_mesh.ATTN_SELECT = True if ATTN_SELECT else None             # units.json probe (mesh.ATTN_SELECT)
_mesh.ATTN_MASKED = True if ATTN_MASKED else None             # units.json probe (mesh.ATTN_MASKED)
BUCKET = int(_os.environ.get("DSV41_BUCKET", 16384)); SCORE_BYTES = int(_os.environ.get("DSV41_SCORE_MB", 256)) << 20; COMPACT_BYTES = int(_os.environ.get("DSV41_COMPACT_MB", 48)) << 20


class Shared:
    """What a source layer publishes for the layers after it (model.py SharedAttentionRuntime)."""
    compress_kv = None   # [1,1,n_c,512] rotated
    index_k = None       # [1,1,n_c,128] rotated
    mask_c = None        # [1,1,s,n_c] additive selection mask (prefill, single chunk)
    masks = None         # prefill: per-query-chunk selection masks published by the last index source
    ratio = 0
    ckv = None           # decode: the source's persistent compressed-KV cache [1,1,Nmax,512]
    ik = None            # decode: the source's persistent index-key cache     [1,1,Nmax,128]
    ckv_sel = None       # decode: gathered top-512 compressed-KV entries      [1,1,512,512]
    mask_dec = None      # decode: [1,1,1,Nmax] additive selection mask (one fixed buffer per ratio, see mask_bufs)
    mask_multi = None    # verify pass: [1,1,s,Nmax] selection mask published by the last index source
    uniform = False      # decode: take the branch-free path (a trace must not depend on the position)

    def __init__(self):
        self.mask_bufs = {}
        self.ckv_sel_bufs = {}
        self._owned_ckv = False

    def _free_kv_slices(self):
        if getattr(self, "_owned_ckv", False):
            for t in (self.compress_kv, self.index_k):
                if t is not None:
                    try:
                        ttnn.deallocate(t)
                    except Exception:
                        pass
            self._owned_ckv = False
        self.compress_kv = None
        self.index_k = None

    def reset_prefill(self):
        self._free_kv_slices()
        old_masks = self.masks or ()
        if self.mask_c is not None and all(self.mask_c is not t for t in old_masks):
            try:
                ttnn.deallocate(self.mask_c)
            except Exception:
                pass
        for t in old_masks:
            try:
                ttnn.deallocate(t)
            except Exception:
                pass
        self.mask_c = None
        self.masks = None
        self.chunk = None
        self.uniform = False
        self.fast_short = False
        if "cache" in self.__dict__:
            for t in list(self.__dict__["cache"].values()):
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
            self.__dict__["cache"].clear()
        return self


class CSA(Attention):
    def __init__(self, dev, w, ratio, mode, max_pos=4096):
        super().__init__(dev, w, rope_base=160000.0, yarn=True, max_pos=max_pos)
        self.ratio, self.mode = ratio, mode
        self.nmax = max(1024, -(-(max_pos // ratio) // 1024) * 1024)
        self.st = None
        if self.mode == "full":
            self.ckv = to_dev(dev, torch.zeros(1, 1, self.nmax, D))
            self.ckv_512 = self.ckv if self.nmax <= TOPK else to_dev(dev, torch.zeros(1, 1, TOPK, D))
            self.ik = to_dev(dev, torch.zeros(1, 1, self.nmax, IDX_DIM))
            if self.ratio == 2:
                self.st_bufs()

    # ---- compressor: [1,1,s,5120] -> latent [1,1,s/ratio,512], normed, NOT yet rotated
    def _pool(self, kv, sc, n):
        """softmax-gated pooling of `ratio` consecutive tokens, per channel. kv/sc [1,1,n*r,512] -> [1,1,n,512]."""
        if CSA_POOL_FAST and self.ratio == 2 and 1 <= n <= 4 and kv.dtype == ttnn.bfloat16 and sc.dtype == ttnn.bfloat16:
            from rope_cache_op import pool2_rows
            return pool2_rows(self.dev, kv, sc, n)
        pair = lambda t: ttnn.transpose(ttnn.reshape(t, (1, n, self.ratio, D)), 2, 3)                # [1,n,512,r]
        return ttnn.reshape(ttnn.sum(ttnn.mul(pair(kv), ttnn.softmax(pair(sc), dim=-1)), dim=3, keepdim=True), (1, 1, n, D))

    def compress(self, x):
        """[1,1,s,5120] -> latent [1,1,s//ratio,512], normed, NOT yet rotated. A trailing partial group
        (ratio 2, odd s) is kept as decode state, exactly like the reference's kv_state/score_state."""
        s = x.shape[2]; n = s // self.ratio
        kv = mm(x, self.w["comp_wkv"])
        if self.ratio > 1:
            sc = mm(x, self.w["comp_wgate"])
            if s % self.ratio:
                bk, bs = self.st_bufs()
                ttnn.copy(kv[:, :, s - 1 : s, :], bk)
                ttnn.copy(sc[:, :, s - 1 : s, :], bs)
                self.st = (bk, bs)
            else:
                self.st = None
            kv = self._pool(kv[:, :, : n * self.ratio, :], sc[:, :, : n * self.ratio, :], n)
        return rms_norm(kv, self.w["comp_norm"])

    def index_keys(self, latent, cos_c, sin_c):
        k = rms_norm(mm(latent, self.w["idx_wk"]), self.w["idx_k_norm"])
        return rope.apply(k, cos_c, sin_c)                                                   # [1,1,n_c,128]

    def index_scores(self, x, qr, index_k, cos, sin):
        """sum_h relu(q_h . k) * w_h  -> [1,1,s,n_c], identical on every chip after the all-reduce."""
        s = x.shape[2]; hl = IDX_HEADS // TP
        q = mm(qr, self.w["idx_wq_b"])
        if s <= 32:
            q = rope.apply(ttnn.experimental.view(q, [1, hl, s, IDX_DIM]), cos, sin)
            if 1 <= s <= 8 and int(index_k.shape[2]) > 0 and int(index_k.shape[2]) % 32 == 0 and q.dtype == ttnn.bfloat16 and index_k.dtype == ttnn.bfloat16:
                from rope_cache_op import idx_score_sum4_rows
                return attn_reduce(idx_score_sum4_rows(self.dev, mm(q, index_k, transpose_b=True), mm(x, self.w["idx_weights_proj"]), s))
        else:
            q = ttnn.transpose(ttnn.reshape(q, (1, s, hl, IDX_DIM)), 1, 2)                       # [1,4,s,128]
            q = rope.apply(q, cos, sin)
        wt = ttnn.mul(mm(x, self.w["idx_weights_proj"]), IDX_DIM ** -0.5 * IDX_HEADS ** -0.5)    # [1,1,s,4]
        wt = ttnn.reshape(wt, (1, hl, 1, 1)) if s == 1 else ttnn.transpose(ttnn.reshape(wt, (1, s, hl, 1)), 1, 2)                                 # [1,4,s,1]
        sc = ttnn.mul(ttnn.relu(mm(q, index_k, transpose_b=True)), wt)                         # [1,4,s,n_c]
        return attn_reduce(ttnn.sum(sc, dim=1, keepdim=True))

    def select(self, scores, s, n_c, start_pos=0):
        """Additive mask [1,1,s,n_c]: 0 on each query's top-512 REACHABLE entries, NEG elsewhere."""
        t = torch.arange(start_pos, start_pos + s)
        reach = torch.arange(n_c)[None, :] < ((t + 1) // self.ratio)[:, None]
        reach_add = to_dev(self.dev, torch.where(reach, 0.0, NEG).view(1, 1, s, n_c))
        if n_c <= TOPK:
            return reach_add
        masked = ttnn.add(scores, reach_add)
        kth = ttnn.topk(masked, k=TOPK, dim=-1, largest=True, sorted=True)[0][:, :, :, TOPK - 1 : TOPK]
        keep = ttnn.ge(masked, kth)
        return ttnn.add(ttnn.mul(ttnn.sub(keep, 1.0), -NEG), reach_add)                     # keep ? 0 : NEG, then reach

    # ---- prefill, queries processed in chunks so nothing is O(s^2) in memory; start_pos > 0 continues a sequence
    def prefill(self, x, shared: Shared, chunk=1024, start_pos=0, kv_only=False, kv_ready=False, history=True):
        """Window keys for a query chunk are [q0-127, q1) (the first 127 of a continuation come from the ring);
        compressed keys are ALL entries so far with the device-computed top-512 mask. Host-built masks depend only
        on positions, so they are built once per pass and shared by every layer through `shared.cache`.
        Pass sizes are multiples of 128 (ring alignment, ratio-2 pairs never straddle a pass)."""
        s = x.shape[2]; r = self.ratio; n_prev = start_pos // r; n_new = s // r; n_c = n_prev + n_new
        cache = shared.__dict__.setdefault("cache", {})
        cos, sin = rope.tables(self.dev, self.angles[start_pos : start_pos + s])
        qr, q = self._q(x, cos, sin)
        kv_w = self._kv(x, cos, sin)
        if self.mode == "full" and kv_ready:                        # CED tail: the cache already holds every entry up to start_pos + s
            shared._free_kv_slices()
            w = min(self.nmax, -(-n_c // BUCKET) * BUCKET) if n_c > BUCKET else n_c
            shared.width, shared.ratio = w, r
            shared._owned_ckv = w != self.nmax
            shared.compress_kv = self.ckv if w == self.nmax else self.ckv[:, :, :w, :]
            shared.index_k = self.ik if w == self.nmax else self.ik[:, :, :w, :]
        elif self.mode == "full":
            shared._free_kv_slices()
            cos_c, sin_c = rope.tables(self.dev, self.angles[start_pos : start_pos + n_new * r : r])
            latent = self.compress(x)
            ik_new, ckv_new = self.index_keys(latent, cos_c, sin_c), rope.apply(latent, cos_c, sin_c)
            from rope_cache_op import copy_rows_inplace
            if getattr(self, "ckv", None) is None or int(self.ckv.shape[2]) < self.nmax:
                self.ckv = to_dev(self.dev, torch.zeros(1, 1, self.nmax, D))
            if getattr(self, "ckv_512", None) is None:
                self.ckv_512 = self.ckv if self.nmax <= TOPK else to_dev(self.dev, torch.zeros(1, 1, TOPK, D))
            if getattr(self, "ik", None) is None or int(self.ik.shape[2]) < self.nmax:
                self.ik = to_dev(self.dev, torch.zeros(1, 1, self.nmax, IDX_DIM))
            copy_rows_inplace(self.ckv, ckv_new, n_prev)
            if self.ckv_512 is not self.ckv and n_prev < TOPK:
                cnt512 = min(n_new, TOPK - n_prev)
                sl512 = ckv_new if cnt512 == n_new else ckv_new[:, :, :cnt512, :]
                copy_rows_inplace(self.ckv_512, sl512, n_prev)
                if sl512 is not ckv_new:
                    ttnn.deallocate(sl512)
            copy_rows_inplace(self.ik, ik_new, n_prev)
            ttnn.deallocate(ckv_new)
            ttnn.deallocate(ik_new)
            # Attend over a cache WIDTH rounded up to a multiple of 16K (entries beyond n_c are masked by `reach`):
            # every distinct width recompiles every attention program, and at 128K there would be 16 of them.
            shared.width = w = min(self.nmax, -(-n_c // BUCKET) * BUCKET) if n_c > BUCKET else n_c
            shared._owned_ckv = w != self.nmax
            shared.compress_kv = self.ckv if w == self.nmax else self.ckv[:, :, :w, :]
            shared.index_k = self.ik if w == self.nmax else self.ik[:, :, :w, :]
            shared.ratio = r
        if kv_only:                                                  # CED: this layer only feeds the decoder's global KV for these tokens
            return None
        if self.mode in ("full", "reindex"):
            if shared.masks:
                if shared.mask_c is not None and all(shared.mask_c is not t for t in shared.masks):
                    try:
                        ttnn.deallocate(shared.mask_c)
                    except Exception:
                        pass
                for t in shared.masks:
                    try:
                        ttnn.deallocate(t)
                    except Exception:
                        pass
                shared.mask_c = None
            shared.masks = []
        elif shared.masks is None and shared.mask_c is not None:     # a gate handed us one full [s, n_c] selection mask
            full = shared.mask_c
            shared.masks = [full if s <= chunk else full[:, :, q0 : min(s, q0 + chunk), :] for q0 in range(0, s, chunk)]
        T = WIN - 1 if (start_pos and history) else 0              # history=False: SWA truncated to this segment (bounded replay)
        keys_w = ttnn.concat([self.ring_tail(start_pos), kv_w], dim=2) if T else kv_w
        w = shared.compress_kv.shape[2]                                   # attended compressed width (>= n_c)
        while chunk > 64 and (H // TP) * chunk * (w + chunk + WIN) * 2 > SCORE_BYTES:
            chunk //= 2                                                   # keep the [8, chunk, keys] score tensor under ~600 MB
        compact = chunk * w * 2 > COMPACT_BYTES                           # big selection masks are kept as bfp4 (0 / -1e9 are exact)
        if self.mode in ("full", "reindex"): shared.chunk = chunk
        elif getattr(shared, "chunk", None): chunk = shared.chunk          # a reuse layer walks its source's chunks
        outs = []
        for ci, q0 in enumerate(range(0, s, chunk)):
            q1 = min(s, q0 + chunk); k0 = max(-T, q0 - WIN + 1); n = q1 - q0
            mask_w = self.window_mask(self.dev, cache, q0, q1, k0, start_pos)
            tab = (cos, sin) if n == s else (cos[:, :, q0:q1, :], sin[:, :, q0:q1, :])
            if self.mode in ("full", "reindex"):
                # Reach mask (entry j visible to query t iff j < (t+1)//r) is BUILT ON DEVICE per chunk from two tiny
                # float32 vectors. Caching dense [n, w] masks per chunk cost 1-2 GB at 40K context (the 128K OOM);
                # float32 because bf16 cannot hold integers above 256 exactly.
                ckey, lkey = ("cols", w), ("lim", r, start_pos, q0, q1)
                if ckey not in cache:
                    cache[ckey] = to_dev(self.dev, torch.arange(w, dtype=torch.float32).view(1, 1, 1, w), dtype=ttnn.float32)
                if lkey not in cache:
                    t = torch.arange(start_pos + q0, start_pos + q1)
                    cache[lkey] = to_dev(self.dev, ((t + 1) // r).float().view(1, 1, n, 1), dtype=ttnn.float32)
                reach = ttnn.mul(ttnn.sub(ttnn.typecast(ttnn.lt(cache[ckey], cache[lkey]), ttnn.bfloat16), 1.0), -NEG)   # 0 / -1e9
                xs, qrs = (x, qr) if n == s else (x[:, :, q0:q1, :], qr[:, :, q0:q1, :])
                sc = self.index_scores(xs, qrs, shared.index_k, *tab)
                if n_c <= TOPK:
                    m = reach
                else:
                    masked = ttnn.add(sc, reach)
                    kth = ttnn.topk(masked, k=TOPK, dim=-1, largest=True, sorted=True)[0][:, :, :, TOPK - 1 : TOPK]
                    m = ttnn.add(ttnn.mul(ttnn.sub(ttnn.ge(masked, kth), 1.0), -NEG), reach)
                    if compact: m = ttnn.typecast(m, ttnn.bfloat4_b)
                shared.masks.append(m)
            qc = q if n == s else q[:, :, q0:q1, :]
            kw = keys_w if (k0 + T == 0 and q1 + T == keys_w.shape[2]) else keys_w[:, :, k0 + T : q1 + T, :]
            mc = shared.masks[ci]
            if mc.dtype != ttnn.bfloat16: mc = ttnn.typecast(mc, ttnn.bfloat16)
            outs.append(self._attend(qc, ttnn.concat([kw, shared.compress_kv], dim=2), ttnn.concat([mask_w, mc], dim=3), *tab))
        if self.mode != "reuse":                                                        # gates read the whole selection; skip the big concat on long passes
            shared.mask_c = shared.masks[0] if len(shared.masks) == 1 else (ttnn.concat(shared.masks, dim=2) if s <= 4096 and not start_pos else None)
        self.ring_from_prefill(kv_w, s, start_pos)
        return outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)

    # ---- one decode step at absolute position `pos`
    # ---- decode. Every piece of per-layer state (ring, compressed caches, the ratio-2 pair state, the published
    # selection mask) is updated IN PLACE at a fixed address, so the whole step can be captured as a trace (s18).
    def st_bufs(self):
        if getattr(self, "_st_bufs", None) is None:
            self._st_bufs = (to_dev(self.dev, torch.zeros(1, 1, 1, D)), to_dev(self.dev, torch.zeros(1, 1, 1, D)))
        return self._st_bufs

    def adopt_state(self):
        """Move a prefill's trailing pair state into the fixed pair buffers (call once before decoding)."""
        if self.ratio == 2 and self.st is not None and self.st is not self.st_bufs():
            for src, dst in zip(self.st, self.st_bufs()):
                ttnn.copy(src, dst)
            self.st = self.st_bufs()

    def decode_multi(self, x, pos, shared: Shared, ctxm):
        """s tokens at pos..pos+s-1 through the decode semantics (DSpark verify). Compressed-cache entries are
        written in place at their absolute group index; ratio-2 pairs align to absolute positions (an odd pos
        joins the parked row of pos-1); a trailing odd row is parked. Entries beyond the accepted length after a
        rollback are never reachable before they are rewritten, so only the pair state needs restoring."""
        r, s = self.ratio, x.shape[2]
        self.adopt_state()
        cos, sin = ctxm.cs_csa
        qr, q = self._q(x, cos, sin); kv_w = self._kv(x, cos, sin)
        self.last_rows = None
        if self.mode == "full":
            kv = mm(x, self.w["comp_wkv"])
            if r == 2:
                sc = mm(x, self.w["comp_wgate"]); bk, bs = self.st_bufs()
                if pos % 2:                                        # the open pair (pos-1, pos): parked row first
                    kv, sc = ttnn.concat([bk, kv], dim=2), ttnn.concat([bs, sc], dim=2)
                g0 = pos - pos % 2; n_rows = s + pos % 2; n_new = n_rows // 2
                self.last_rows = (kv, sc, g0)                      # rollback: the parked row of the accepted length
                if n_rows % 2:
                    ttnn.copy(kv[:, :, n_rows - 1 : n_rows, :], bk); ttnn.copy(sc[:, :, n_rows - 1 : n_rows, :], bs); self.st = (bk, bs)
                else:
                    self.st = None
                latent = self._pool(kv[:, :, : 2 * n_new, :], sc[:, :, : 2 * n_new, :], n_new) if n_new else None
                n_prev = g0 // 2
            else:
                latent, n_new, n_prev, g0 = kv, s, pos, pos
            if latent is not None:
                latent = rms_norm(latent, self.w["comp_norm"])
                cos_c, sin_c = ctxm.cs_groups(g0, n_new, r)
                if n_new <= 32:
                    from rope_cache_op import cache_write_multi
                    ik_raw = rms_norm(mm(latent, self.w["idx_wk"]), self.w["idx_k_norm"])
                    cache_write_multi(self.ik, ik_raw, n_prev, n_new, cos=cos_c, sin=sin_c)
                    ckv_rot = rope.apply(latent, cos_c, sin_c)
                    cache_write_multi(self.ckv, ckv_rot, n_prev, n_new)
                    if self.ckv_512 is not self.ckv and n_prev < TOPK:
                        cnt512 = min(n_new, TOPK - n_prev)
                        sl512 = ckv_rot if cnt512 == n_new else ckv_rot[:, :, :cnt512, :]
                        cache_write_multi(self.ckv_512, sl512, n_prev, cnt512)
                        if sl512 is not ckv_rot:
                            ttnn.deallocate(sl512)
                else:
                    from rope_cache_op import copy_rows_inplace
                    P, keep = ctxm.cache_P(r, n_prev, n_new)
                    ckv_rot = rope.apply(latent, cos_c, sin_c)
                    ttnn.copy(ttnn.add(ttnn.mul(self.ik, keep), mm(P, self.index_keys(latent, cos_c, sin_c))), self.ik)
                    ttnn.copy(ttnn.add(ttnn.mul(self.ckv, keep), mm(P, ckv_rot)), self.ckv)
                    if self.ckv_512 is not self.ckv and n_prev < TOPK:
                        cnt512 = min(n_new, TOPK - n_prev)
                        sl512 = ckv_rot if cnt512 == n_new else ckv_rot[:, :, :cnt512, :]
                        copy_rows_inplace(self.ckv_512, sl512, n_prev)
                        if sl512 is not ckv_rot:
                            ttnn.deallocate(sl512)
            shared.ckv, shared.ik = self.ckv, self.ik
        n_c = (pos + s) // r
        if n_c <= TOPK:
            ckv_w = min(self.nmax, TOPK)
            if self.mode == "full":
                shared.ckv_active = self.ckv_512
            keys = ttnn.concat([self.win, shared.ckv_active, kv_w], dim=2)
            self.ring_write_multi(kv_w, ctxm)
            return self._attend(q, keys, ctxm.csa_short_mask(r, ckv_w, s), cos, sin)
        keys_w, mask_w = self.window_keys_multi(kv_w, pos, ctxm)
        self.ring_write_multi(kv_w, ctxm)
        w_c = self.nmax if self.nmax <= 4096 else min(self.nmax, 8192 if n_c + 512 <= 8192 else self.nmax)
        ik_use = shared.ik if w_c == self.nmax else shared.ik[:, :, :w_c, :]
        ckv_use = shared.ckv if w_c == self.nmax else shared.ckv[:, :, :w_c, :]
        if self.mode in ("full", "reindex"):
            reach = ctxm.reach(r, width=w_c)
            masked = ttnn.add(self.index_scores(x, qr, ik_use, cos, sin), reach)
            kth = ttnn.topk(masked, k=TOPK, dim=-1, largest=True, sorted=True)[0][:, :, :, TOPK - 1 : TOPK]
            shared.mask_multi = ttnn.add(ttnn.mul(ttnn.sub(ttnn.ge(masked, kth), 1.0), -NEG), reach)
        keys = ttnn.concat([keys_w, ckv_use], dim=2)
        return self._attend(q, keys, ttnn.concat([mask_w, shared.mask_multi], dim=3), cos, sin)

    def restore_pair(self, P):
        """After a rollback to next position P: the pair state is the row of P-1 if P is odd, else nothing."""
        if self.ratio != 2 or self.last_rows is None: return
        kv, sc, g0 = self.last_rows; bk, bs = self.st_bufs()
        if P % 2:
            j = P - 1 - g0
            ttnn.copy(kv[:, :, j : j + 1, :], bk); ttnn.copy(sc[:, :, j : j + 1, :], bs); self.st = (bk, bs)
        else:
            self.st = None

    def short_width(self, n_c, pos, shared: Shared):
        """Width of the compressed-KV slab the short decode path (n_c <= TOPK) attends over; the softmax kernel reads
        min(n_c, nmax) entries from it, so the slab must hold every n_c a captured trace will replay with.
        Eager: n_c rounded up to 64. Traced: DecodeTrace recaptures every 64 positions while pos+1 <= 512 but never
        between pos 512 and 1023, so from pos 512 the slab is the full TOPK width (fix 2026-11-06: the ratio-2 layers
        kept the 320-wide slab of pos 514, and from pos 641 they lost every new compressed entry while the kernel's
        count ran past the slab into the next head's scores)."""
        if shared.uniform and pos + 1 > TOPK:
            return min(self.nmax, TOPK)
        return min(self.nmax, max(64, -(-max(n_c, 1) // 64) * 64))

    def decode(self, x, pos, shared: Shared, ctx=None):
        r = self.ratio; n_c = (pos + 1) // r
        self.adopt_state()                                        # no-op unless a prefill just left pair state behind
        if ctx is None:
            ctx = StepCtx(self.dev, pos, self.angles, self.angles, self.nmax if r == 2 else 512, self.nmax if r == 1 else 512)
        cos, sin = ctx.cs_csa
        qr, q = self._q(x, cos, sin)
        from rope_cache_op import cache_write_1
        cache_write_1(self.win, self._kv(x, cos, sin, apply_rope=False), ctx.pos_buf, 0, cos=cos, sin=sin)
        if self.mode == "full":
            kv = mm(x, self.w["comp_wkv"]); latent = None
            if r > 1:
                sc = mm(x, self.w["comp_wgate"]); bk, bs = self.st_bufs()
                if (pos + 1) % r == 0:                                # this token completes a group
                    latent = self._pool(ttnn.concat([bk, kv], dim=2), ttnn.concat([bs, sc], dim=2), 1)
                else:                                                 # first token of a pair: park it at a fixed address
                    ttnn.copy(kv, bk); ttnn.copy(sc, bs); self.st = (bk, bs)
            else:
                latent = kv
            if latent is not None:
                latent = rms_norm(latent, self.w["comp_norm"])
                cos_c, sin_c = ctx.cs_grp2 if r == 2 else ctx.cs_csa                                 # a group sits at its FIRST token's position
                slot_idx = 1 if r == 2 else 2
                ik_raw = rms_norm(mm(latent, self.w["idx_wk"]), self.w["idx_k_norm"])
                cache_write_1(self.ik, ik_raw, ctx.pos_buf, slot_idx, cos=cos_c, sin=sin_c)
                cache_write_1(self.ckv, latent, ctx.pos_buf, slot_idx, cos=cos_c, sin=sin_c)
                if self.ckv_512 is not self.ckv and n_c <= TOPK:
                    cache_write_1(self.ckv_512, latent, ctx.pos_buf, slot_idx, cos=cos_c, sin=sin_c)
                if r > 1: self.st = None
            shared.ckv, shared.ik = self.ckv, self.ik
        if n_c <= TOPK and (not shared.uniform or getattr(shared, "fast_short", False)):
            if self.mode == "full":
                if shared.uniform:
                    shared.ckv_active = self.ckv_512
                else:
                    ckv_w = self.short_width(n_c, pos, shared)
                    shared.ckv_active = self.ckv_512 if ckv_w == TOPK else self.ckv_512[:, :, :ckv_w, :]
            keys = ttnn.concat([self.win, shared.ckv_active], dim=2)
            return self._attend(q, keys, None, cos, sin, pos_buf=ctx.pos_buf, mode_slot=4 if r == 2 else 5)
        if ATTN_SELECT and self.nmax <= 1024 and (ATTN_MASKED or _attn.ATTN_ROWS):
            if self.mode in ("full", "reindex"):
                from rope_cache_op import topk_mask_1
                buf = shared.mask_bufs.get(r)
                if buf is None:
                    buf = shared.mask_bufs[r] = to_dev(self.dev, torch.zeros(1, 1, 1, self.nmax))
                topk_mask_1(self.index_scores(x, qr, shared.ik, cos, sin), ctx.pos_buf, 4 if r == 2 else 5, buf, TOPK)
                shared.mask_dec = buf
            keys = ttnn.concat([self.win, shared.ckv], dim=2)
            return self._attend(q, keys, None, cos, sin, pos_buf=ctx.pos_buf, mode_slot=4 if r == 2 else 5, sel_mask=shared.mask_dec)
        if ATTN_SELECT and self.nmax <= 65536:
            if self.mode in ("full", "reindex"):
                from rope_cache_op import topk_gather_ckv_1
                sel_buf = shared.ckv_sel_bufs.get(r)
                if sel_buf is None:
                    sel_buf = shared.ckv_sel_bufs[r] = to_dev(self.dev, torch.zeros(1, 1, TOPK, D))
                sc_idx = self.index_scores(x, qr, shared.ik, cos, sin)
                topk_gather_ckv_1(sc_idx, ctx.pos_buf, 4 if r == 2 else 5, shared.ckv, sel_buf, TOPK)
                shared.ckv_sel = sel_buf
            keys = ttnn.concat([self.win, shared.ckv_sel], dim=2)
            return self._attend(q, keys, None, cos, sin, pos_buf=ctx.pos_buf, mode_slot=6 if r == 2 else 7)
        if self.mode in ("full", "reindex"):
            reach = ctx.reach[r]
            if n_c <= TOPK and not shared.uniform:
                mask = reach
            else:
                masked = ttnn.add(self.index_scores(x, qr, shared.ik, cos, sin), reach)
                kth = ttnn.topk(masked, k=TOPK, dim=-1, largest=True, sorted=True)[0][:, :, :, TOPK - 1 : TOPK]
                mask = ttnn.add(ttnn.mul(ttnn.sub(ttnn.ge(masked, kth), 1.0), -NEG), reach)
            buf = shared.mask_bufs.get(r)
            if buf is None:
                buf = shared.mask_bufs[r] = to_dev(self.dev, torch.zeros(1, 1, 1, self.nmax))
            ttnn.copy(mask, buf); shared.mask_dec = buf
        keys = ttnn.concat([self.win, shared.ckv], dim=2)
        if (ATTN_MASKED or _attn.ATTN_ROWS) and keys.shape[2] <= WIN + 1024:            # (heads-as-rows needs the fused path)
            return self._attend(q, keys, None, cos, sin, pos_buf=ctx.pos_buf, mode_slot=4 if r == 2 else 5, sel_mask=shared.mask_dec)
        return self._attend(q, keys, ttnn.concat([ctx.ring_mask, shared.mask_dec], dim=3), cos, sin)
