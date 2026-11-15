"""Attention on the mesh, v0: stock ops, bf16, TP-8 (8 of 64 query heads per chip = one output group
per chip, so the grouped low-rank output projection needs no intra-op communication).

K and V are the SAME single 512-d latent (one KV head). Softmax runs over the visible keys plus one
learned sink logit per head whose value is zero. The output is un-rotated with the query's own
rotation before the output projection. Reference: model.py Attention.forward + kernel.py sparse_attn.
"""
import torch
import ttnn
from mesh import to_dev, shard, TP, mm, mm1, rms_norm, blend_row, rep
import rope

H, D, WIN = 64, 512, 128
NEG = -1.0e9
import os as _os
PAD_SOFTMAX = _os.environ.get("DSV41_PAD_SOFTMAX", "1") != "0"


def all_reduce_sum(x):
    """Row-parallel combine. all_gather along dim 1 then sum: the CCL idiom proven on this box's ring."""
    return ttnn.sum(ttnn.all_gather(x, dim=1), dim=1, keepdim=True)


AR_SMALL = _os.environ.get("MK_AR_SMALL", "0") == "1"
QKV_FUSED = _os.environ.get("MK_ATTN_QKV", "0") == "1"
ATTN_BFP8 = _os.environ.get("MK_ATTN_BFP8", "0") == "1"
# MK_ATTN_P32=1: the fused decode softmax writes fp32 probabilities and p.v reads them (host emulation on the chat set:
# rounding p to bf16 alone costs KL 0.013 and ~1% decisive; scores in bf16 cost nothing measurable)
ATTN_P32 = _os.environ.get("MK_ATTN_P32", "0") == "1"
# MK_ATTN_ROWS=1: s=1 decode attention with the 8 local heads as the 8 rows of one tile row ([1,1,8,512]): q.k and p.v are
# single-batch matmuls that read the keys once instead of once per head
ATTN_ROWS = _os.environ.get("MK_ATTN_ROWS", "0") == "1"


AR_FOLD = _os.environ.get("MK_AR_FOLD", "0") == "1"


def all_reduce_small(x):
    """all_reduce_sum for one row x [1,1,1,W] (W % 32 == 0): the row is folded to [1,1,32,W/32] first, so the CCL moves
    ceil(W/1024) full tiles per chip instead of W/32 one-row tiles (31/32 of each is padding). Same eight values per element.
    MK_AR_FOLD=1 (W % 1024 == 0): fold by data-movement kernel + fused 8-chip fp32 sum + unfold instead of ttnn.reshape."""
    w = x.shape[3]
    if AR_FOLD and w % 1024 == 0 and x.dtype == ttnn.bfloat16:
        from rope_cache_op import fold_row, sum8_unfold_bf16
        return sum8_unfold_bf16(ttnn.all_gather(fold_row(x), dim=1))
    y = ttnn.sum(ttnn.all_gather(ttnn.reshape(x, (1, 1, 32, w // 32)), dim=1), dim=1, keepdim=True)
    return ttnn.reshape(y, (1, 1, 1, w))


import mesh as _mesh
_mesh.ATTN_AR_SMALL = True if AR_SMALL else None             # units.json probe (mesh.ATTN_AR_SMALL)
_mesh.ATTN_AR_FOLD = True if AR_FOLD else None                # units.json probe (mesh.ATTN_AR_FOLD)
_mesh.ATTN_QKV = True if QKV_FUSED else None                  # units.json probe (mesh.ATTN_QKV)
_mesh.ATTN_BFP8 = True if ATTN_BFP8 else None                 # units.json probe (mesh.ATTN_BFP8)
_mesh.ATTN_SMFAST = True if _os.environ.get("MK_ATTN_SMFAST", "0") == "1" else None   # read by rope_cache_op.attn_softmax_1
_mesh.ATTN_P32 = True if ATTN_P32 else None                   # units.json probe (mesh.ATTN_P32)
_mesh.ATTN_ROWS = True if ATTN_ROWS else None                 # units.json probe (mesh.ATTN_ROWS)
_mesh.ATTN_SPLIT4 = True if _os.environ.get("MK_ATTN_SPLIT4", "0") == "1" else None   # read by rope_cache_op.attn_softmax_1


def attn_reduce(x):
    """The attention output's row-parallel combine (MK_AR_SMALL=1: folded payload)."""
    if AR_SMALL and x.shape[1] == 1 and x.shape[3] % 32 == 0:
        s = int(x.shape[2])
        if s == 1:
            return all_reduce_small(x)
        if 1 < s <= 8 and AR_FOLD and x.dtype == ttnn.bfloat16:
            from rope_cache_op import fold_rows_bf16, sum8_unfold_rows_bf16
            return sum8_unfold_rows_bf16(ttnn.all_gather(fold_rows_bf16(x), dim=1), s, int(x.shape[3]))
    return all_reduce_sum(x)


class StepCtx:
    """Everything about a decode step that depends only on the POSITION, uploaded ONCE per token and
    shared by all 40 layers (the profile showed ~8 tiny host uploads per layer, ~3 ms of every layer).
    Two lives: `StepCtx(dev, pos, ...)` allocates fresh tensors (eager decode); `ctx.update(pos)` rewrites
    the SAME device buffers in place, which is what a captured decode trace reads (s18: buffer addresses
    are baked into the trace, so per-token data must land at fixed addresses)."""
    def __init__(self, dev, pos, ang_win, ang_csa, nmax2, nmax1):
        self.dev, self.ang_win, self.ang_csa, self.nmax2, self.nmax1 = dev, ang_win, ang_csa, nmax2, nmax1
        self.bufs = None
        self.update(pos)

    @staticmethod
    def _tab(ang):
        c = ang.cos().repeat_interleave(2, -1).view(1, 1, 1, -1)
        s = ang.sin().repeat_interleave(2, -1).view(1, 1, 1, -1)
        return c, s

    def _encode_pos_buf(self, pos):
        pos_u16 = torch.zeros(1, 1, 1, 32, dtype=torch.uint16)

        def put_pos(s, val):
            v = 0xFFFFFF if val is None else int(val)
            pos_u16[0, 0, 0, s] = 0x4000 | (v & 0xFFF)
            pos_u16[0, 0, 0, s + 8] = 0x4000 | ((v >> 12) & 0xFFF)

        n_c2 = min((pos + 1) // 2, self.nmax2)
        n_c1 = min(pos + 1, self.nmax1)
        put_pos(0, pos % WIN)
        put_pos(1, (pos // 2) if (pos + 1) % 2 == 0 and (pos // 2) < self.nmax2 else None)
        put_pos(2, pos if pos < self.nmax1 else None)
        put_pos(3, min(pos + 1, WIN))
        put_pos(4, n_c2)
        put_pos(5, n_c1)
        put_pos(6, min(n_c2, 512))
        put_pos(7, min(n_c1, 512))
        return pos_u16.view(torch.bfloat16)

    def _host(self, pos, fast_only=False, skip_grp2=False):
        """The step's tensors on the host, in a fixed order (same order every time: names -> torch)."""
        g2 = max(pos - 1, 0)
        h = {}
        h["cos_win"], h["sin_win"] = self._tab(self.ang_win[pos])
        h["cos_csa"], h["sin_csa"] = self._tab(self.ang_csa[pos])
        if not skip_grp2:
            h["cos_grp2"], h["sin_grp2"] = self._tab(self.ang_csa[g2])                          # a ratio-2 group sits at its first token
        if not fast_only:
            def onehot(n, j):
                hot = torch.zeros(1, 1, n, 1)
                if j is not None and j < n: hot[0, 0, j, 0] = 1.0
                return hot, 1.0 - hot
            h["ring_hot"], h["ring_keep"] = onehot(WIN, pos % WIN)
            h["ring_mask"] = torch.where(torch.arange(WIN) <= pos, 0.0, NEG).view(1, 1, 1, WIN)
            h["c2_hot"], h["c2_keep"] = onehot(self.nmax2, pos // 2 if (pos + 1) % 2 == 0 else None)
            h["c1_hot"], h["c1_keep"] = onehot(self.nmax1, pos)
            h["reach2"] = torch.where(torch.arange(self.nmax2) < (pos + 1) // 2, 0.0, NEG).view(1, 1, 1, self.nmax2)
            h["reach1"] = torch.where(torch.arange(self.nmax1) < pos + 1, 0.0, NEG).view(1, 1, 1, self.nmax1)
        h["pos_buf"] = self._encode_pos_buf(pos)
        return h

    def update(self, pos):
        prev_pos = getattr(self, "pos", None)
        self.pos = pos
        if self.bufs is None:
            h = self._host(pos, fast_only=False)
            self.bufs = {
                k: (
                    ttnn.from_torch(v.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev, mesh_mapper=rep(self.dev))
                    if k == "pos_buf"
                    else to_dev(self.dev, v)
                )
                for k, v in h.items()
            }
        else:
            skip_grp2 = (prev_pos == pos - 1) and (pos % 2 == 0)
            fast_sel = _os.environ.get("MK_ATTN_SELECT", "0") == "1" and self.nmax1 <= 65536
            if fast_sel:
                h = self._host(pos, fast_only=True, skip_grp2=skip_grp2)
                for k, v in h.items():
                    ttnn.copy_host_to_device_tensor(
                        ttnn.from_torch(v.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep(self.dev)),
                        self.bufs[k],
                    )
            else:
                h = self._host(pos, fast_only=False, skip_grp2=skip_grp2)
                skip = {"ring_hot", "ring_keep", "c2_hot", "c2_keep", "c1_hot", "c1_keep"}
                if (pos + 1) <= 512:
                    skip.update(("ring_mask", "reach2", "reach1"))
                if prev_pos == pos - 1:
                    if pos > WIN:
                        skip.add("ring_mask")
                    if pos % 2 == 0:
                        skip.add("reach2")
                for k, v in h.items():
                    if k in skip:
                        continue
                    ttnn.copy_host_to_device_tensor(
                        ttnn.from_torch(v.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep(self.dev)),
                        self.bufs[k],
                    )
        b = self.bufs
        self.cs_win, self.cs_csa, self.cs_grp2 = (b["cos_win"], b["sin_win"]), (b["cos_csa"], b["sin_csa"]), (b["cos_grp2"], b["sin_grp2"])
        self.ring_hot, self.ring_keep, self.ring_mask = b["ring_hot"], b["ring_keep"], b["ring_mask"]
        self.c2_hot, self.c2_keep, self.c1_hot, self.c1_keep = b["c2_hot"], b["c2_keep"], b["c1_hot"], b["c1_keep"]
        self.reach = {2: b["reach2"], 1: b["reach1"]}
        self.pos_buf = b["pos_buf"]
        return self

    @staticmethod
    def blend(cache, hot, keep, row):
        return ttnn.add(ttnn.mul(cache, keep), mm(hot, row))

    @staticmethod
    def blend_into(cache, hot, keep, row):
        """cache[row j] = row IN PLACE (the cache keeps its address, so a trace can carry it across tokens)."""
        ttnn.copy(StepCtx.blend(cache, hot, keep, row), cache)
        return cache


class MultiCtx:
    """Position data for a multi-token continuation of s tokens at pos..pos+s-1 (DSpark verify), uploaded once per
    pass and shared by all layers: rope tables (window / CSA / ratio-2 group starts), the ring one-hot [128,s], the
    window mask, and per-ratio reach masks for the compressed caches."""
    def __init__(self, dev, pos, s, ang_win, ang_csa, nmax2, nmax1):
        self.dev, self.pos, self.s, self.ang_csa, self.nmax = dev, pos, s, ang_csa, {2: nmax2, 1: nmax1}
        self.cs_win = rope.tables(dev, ang_win[pos : pos + s])
        self.cs_csa = rope.tables(dev, ang_csa[pos : pos + s])
        self._cache = {}

    def _ensure_ring_P(self):
        if "ring_P" not in self._cache:
            P = torch.zeros(WIN, self.s)
            for i in range(self.s): P[(self.pos + i) % WIN, i] = 1.0
            self._cache["ring_P"] = to_dev(self.dev, P.view(1, 1, WIN, self.s))
            self._cache["ring_keep"] = to_dev(self.dev, (1.0 - P.sum(1)).view(1, 1, WIN, 1))

    @property
    def ring_P(self):
        self._ensure_ring_P()
        return self._cache["ring_P"]

    @property
    def ring_keep(self):
        self._ensure_ring_P()
        return self._cache["ring_keep"]

    def window_mask(self, s):
        """[1,1,s,127+s]: query pos+i sees keys with absolute position in (pos+i-128, pos+i] AND >= 0 (a ring
        tail before position 0 holds the prefill's zero padding, which the single-token path masks via ring_mask)."""
        if ("wm", s) not in self._cache:
            qi = (torch.arange(s) + self.pos)[:, None]; ki = (torch.arange(-(WIN - 1), s) + self.pos)[None, :]
            ok = (ki <= qi) & (ki > qi - WIN) & (ki >= 0)
            self._cache[("wm", s)] = to_dev(self.dev, torch.where(ok, 0.0, NEG).view(1, 1, s, WIN - 1 + s))
        return self._cache[("wm", s)]

    def window_mask_ring(self, s):
        """[1,1,s,WIN+s]: causal window mask over tile-aligned [self.win (128), kv (s)]."""
        if ("wmr", s) not in self._cache:
            qi = (torch.arange(s) + self.pos)[:, None]
            j = torch.arange(WIN)
            p_ring = torch.where(j < self.pos, (self.pos - 1) - ((self.pos - 1 - j) % WIN), -1)[None, :]
            ok_ring = (p_ring >= 0) & (p_ring <= qi) & (p_ring > qi - WIN)
            ok_new = torch.arange(s)[None, :] <= torch.arange(s)[:, None]
            ok = torch.cat([ok_ring, ok_new], dim=1)
            self._cache[("wmr", s)] = to_dev(self.dev, torch.where(ok, 0.0, NEG).view(1, 1, s, WIN + s))
        return self._cache[("wmr", s)]

    def csa_short_mask(self, r, ckv_w, s):
        """[1,1,s,WIN+ckv_w+s]: combined mask over tile-aligned [self.win (128), ckv_active (ckv_w), kv_w (s)]."""
        key = ("csa_sm", r, ckv_w, s)
        if key not in self._cache:
            qi = (torch.arange(s) + self.pos)[:, None]
            j = torch.arange(WIN)
            p_ring = torch.where(j < self.pos, (self.pos - 1) - ((self.pos - 1 - j) % WIN), -1)[None, :]
            ok_ring = (p_ring >= 0) & (p_ring <= qi) & (p_ring > qi - WIN)
            ok_ckv = torch.arange(ckv_w)[None, :] < ((qi + 1) // r)
            ok_new = torch.arange(s)[None, :] <= torch.arange(s)[:, None]
            ok = torch.cat([ok_ring, ok_ckv, ok_new], dim=1)
            self._cache[key] = to_dev(self.dev, torch.where(ok, 0.0, NEG).view(1, 1, s, WIN + ckv_w + s))
        return self._cache[key]

    def reach(self, r, width=None):
        """[1,1,s,width] additive: entry j visible to query t = pos+i iff j < (t+1)//r."""
        w = self.nmax[r] if width is None else width
        if ("reach", r, w) not in self._cache:
            t = torch.arange(self.pos, self.pos + self.s)[:, None]; j = torch.arange(w)[None, :]
            self._cache[("reach", r, w)] = to_dev(self.dev, torch.where(j < (t + 1) // r, 0.0, NEG).view(1, 1, self.s, w))
        return self._cache[("reach", r, w)]

    def cache_P(self, r, n_prev, n_new):
        """One-hot [nmax, n_new] placing new compressed entries at rows n_prev.., and its keep column."""
        P = torch.zeros(self.nmax[r], n_new)
        for i in range(n_new): P[n_prev + i, i] = 1.0
        return to_dev(self.dev, P.view(1, 1, self.nmax[r], n_new)), to_dev(self.dev, (1.0 - P.sum(1)).view(1, 1, self.nmax[r], 1))

    def cs_groups(self, g0, n_new, r):
        if r == 1 and g0 == self.pos and n_new == self.s:
            return self.cs_csa
        key = ("cs_g", g0, n_new, r)
        if key not in self._cache:
            self._cache[key] = rope.tables(self.dev, self.ang_csa[g0 : g0 + n_new * r : r])
        return self._cache[key]


class Attention:
    def __init__(self, dev, w, rope_base=10000.0, yarn=False, max_pos=4096):
        self.dev, self.w = dev, w
        self.scale = D ** -0.5
        self.angles = rope.freqs(max_pos, rope_base, 65536 if yarn else 0)
        self.sink = w["attn_sink"].float()                                   # [64], host; uploaded per shape
        self.win = to_dev(dev, torch.zeros(1, 1, WIN, D))                    # decode ring buffer, replicated
        self.sink1 = self._sink_col(1)                                       # decode sink column, uploaded once
        self._pad1 = {}                                                      # decode softmax pad columns by width
        self.qkv_fused, self._kv_pre = False, None
        if QKV_FUSED and w.get("wkv") is not None and (int(w["wq_a"].shape[3]) + int(w["wkv"].shape[3])) % (TP * 32) == 0:
            # MK_ATTN_QKV=1: [wq_a | wkv] column-sharded, each chip reads 1/8 of the 18 MB (both were replicated) and one
            # all_gather rebuilds the row. w["wq_a"] becomes the fused shard (so the gates' weight sabotage still lands).
            self.q_lora = int(w["wq_a"].shape[3])
            cat = ttnn.concat([w["wq_a"], w["wkv"]], dim=3)
            fused = ttnn.mesh_partition(cat, dim=3)
            for t in (cat, w["wq_a"], w["wkv"]):
                ttnn.deallocate(t)
            w["wq_a"], w["wkv"] = fused, None
            self.qkv_fused = True
        if ATTN_BFP8:
            # MK_ATTN_BFP8=1: the attention projections stored as bfp8 (half the DRAM bytes per decode step). The checkpoint
            # holds them as fp8 e4m3 with power-of-two block scales; bfp8 keeps values within 2^3 of a 16-block's max exact.
            for k in ("wq_a", "wkv", "wq_b", "wo_a", "wo_b"):
                if w.get(k) is not None and w[k].dtype == ttnn.bfloat16:
                    t = ttnn.typecast(w[k], ttnn.bfloat8_b)
                    ttnn.deallocate(w[k]); w[k] = t

    # ---- shared pieces
    def _proj(self, x):
        """x @ wq_a and x @ wkv (fused: one sharded matmul + one gather; the kv half is kept for the next _kv(x))."""
        if not self.qkv_fused:
            return mm1(x, self.w["wq_a"], "wq_a"), None
        y = ttnn.all_gather(mm(x, self.w["wq_a"]), dim=3)
        qa, kv = y[:, :, :, : self.q_lora], y[:, :, :, self.q_lora :]
        self._kv_pre = (x, kv)
        return qa, kv

    def _q(self, x, cos, sin):
        s = x.shape[2]
        if self.qkv_fused and _mesh.ROWNORM is not None and 2 <= int(s) <= 8:
            y = ttnn.all_gather(mm(x, self.w["wq_a"]), dim=3)
            if _mesh.ROWNORM.fits_width(y, self.q_lora):
                self._kv_y = (x, y)
                self._kv_pre = None
                qr = _mesh.ROWNORM(y, self.w["q_norm"], t_off=0, w_cols=self.q_lora)
            else:
                self._kv_y = None
                qa, kv = y[:, :, :, : self.q_lora], y[:, :, :, self.q_lora :]
                self._kv_pre = (x, kv)
                qr = rms_norm(qa, self.w["q_norm"])
        else:
            self._kv_y = None
            qr = rms_norm(self._proj(x)[0], self.w["q_norm"])
        q = mm1(qr, self.w["wq_b"], "wq_b")                          # [1,1,s,8*512] per chip
        if s == 1 and ATTN_ROWS:
            from rope_cache_op import rope_rows_q1
            return qr, rope_rows_q1(self.dev, q, cos, sin)                    # [1,1,8,512]: heads as rows
        if s <= 32:
            from rope_cache_op import rope_reshape_q1
            return qr, rope_reshape_q1(self.dev, q, cos, sin)
        q = ttnn.transpose(ttnn.reshape(q, (1, s, H // TP, D)), 1, 2)         # [1,8,s,512]
        return qr, rope.apply(q, cos, sin)

    def _kv(self, x, cos, sin, apply_rope=True):
        if self.qkv_fused and getattr(self, "_kv_y", None) is not None and self._kv_y[0] is x:
            y = self._kv_y[1]
            self._kv_y = None
            return _mesh.ROWNORM(
                y,
                self.w["kv_norm"],
                t_off=self.q_lora // 32,
                w_cols=D,
                cos=cos if apply_rope else None,
                sin=sin if apply_rope else None,
            )
        if self.qkv_fused:
            pre = self._kv_pre if (self._kv_pre is not None and self._kv_pre[0] is x) else (x, self._proj(x)[1])
            self._kv_pre = None
            kv = rms_norm(pre[1], self.w["kv_norm"])
        else:
            kv = rms_norm(mm1(x, self.w["wkv"], "wkv"), self.w["kv_norm"])
        return rope.apply(kv, cos, sin) if apply_rope else kv                 # [1,1,s,512]

    def _sink_col(self, s):
        col = self.sink.view(1, H, 1, 1).expand(1, H, s, 1).contiguous()
        return to_dev(self.dev, col, shard(self.dev, 1))                      # [1,8,s,1] per chip

    def _attend(self, q, keys, mask, cos, sin, pos_buf=None, mode_slot=0, sel_mask=None):
        """q [1,8,s,512], keys [1,1,k,512], mask [1,1,s,k] additive or None.
        s == 1 with pos_buf: fused softmax, visible counts from pos_buf; sel_mask [1,1,1,k-128] = top-k selection (0 / NEG)."""
        s = q.shape[2]
        if ATTN_ROWS and q.shape[1] == 1 and q.shape[2] == 8:              # heads-as-rows decode (MK_ATTN_ROWS)
            from rope_cache_op import attn_softmax_1, rope_rows_o1, p32_rows_buf
            sc = mm(q, keys, transpose_b=True)                                   # [1,1,8,k]
            if pos_buf is None:
                raise RuntimeError("heads-as-rows decode needs the fused softmax (pos_buf)")
            p = attn_softmax_1(sc, self.sink1, pos_buf, mode_slot, mask=sel_mask, rows=True,
                               out=p32_rows_buf(self.dev, sc.shape[3]) if ATTN_P32 else None)
            o = rope_rows_o1(self.dev, mm(p, keys), cos, sin)
            return attn_reduce(mm1(mm1(o, self.w["wo_a"], "wo_a"), self.w["wo_b"], "wo_b"))
        if s == 1 and pos_buf is not None:
            from rope_cache_op import attn_softmax_1, rope_reshape_o1
            sc = mm(q, keys, transpose_b=True)
            if ATTN_P32:                                                     # fp32 probabilities into p.v (MK_ATTN_P32)
                from rope_cache_op import p32_buf
                p = attn_softmax_1(sc, self.sink1, pos_buf, mode_slot, mask=sel_mask, out=p32_buf(self.dev, sc.shape[3]))
            else:
                p = attn_softmax_1(sc, self.sink1, pos_buf, mode_slot, mask=sel_mask)
            o = rope_reshape_o1(self.dev, mm(p, keys), cos, sin)
            return attn_reduce(mm1(mm1(o, self.w["wo_a"], "wo_a"), self.w["wo_b"], "wo_b"))
        sc = ttnn.mul(mm(q, keys, transpose_b=True), self.scale)                 # [1,8,s,k]
        if mask is not None:
            sc = ttnn.add(sc, mask)
        k = sc.shape[3]
        pad = (-(k + 1)) % 256
        if s <= 32 and pad and PAD_SOFTMAX:
            key = pad if s == 1 else (s, pad)
            if key not in self._pad1:
                sink_s = self.sink1 if s == 1 else self._sink_col(s)
                self._pad1[key] = ttnn.concat([sink_s, to_dev(self.dev, torch.full((1, H, s, pad), NEG), shard(self.dev, 1))], dim=3)
            cols = [sc, self._pad1[key]]
        else:
            cols = [sc, self.sink1 if s == 1 else self._sink_col(s)]
            if pad and PAD_SOFTMAX:
                cols.append(to_dev(self.dev, torch.full((1, H, s, pad), NEG), shard(self.dev, 1)))
        p = ttnn.softmax(ttnn.concat(cols, dim=3), dim=-1)[:, :, :, :k]
        if s <= 32:
            from rope_cache_op import rope_reshape_o1
            o = rope_reshape_o1(self.dev, mm(p, keys), cos, sin)
        else:
            o = rope.apply(mm(p, keys), cos, sin, inverse=True)                      # [1,8,s,512]
            o = ttnn.reshape(ttnn.transpose(o, 1, 2), (1, 1, s, (H // TP) * D))      # this chip's group
        return attn_reduce(mm(mm(o, self.w["wo_a"]), self.w["wo_b"]))

    # ---- window-only layers (compress_ratio 0)
    def ring_tail(self, start_pos):
        """The previous pass's last 127 window keys in POSITION order (the ring stores slot = pos % 128)."""
        k = start_pos % WIN
        ordered = self.win if k == 0 else ttnn.concat([self.win[:, :, k:, :], self.win[:, :, :k, :]], dim=2)
        return ordered[:, :, 1:, :]                                        # drop the oldest: positions start-127 .. start-1

    @staticmethod
    def window_mask(dev, cache, q0, q1, k0, start_pos):
        """Additive [1,1,q1-q0,q1-k0] causal-window mask for LOCAL query rows [q0,q1) over LOCAL key rows [k0,q1).
        With a continuation, local key row j < 0 means the ring tail; positions are relative so one mask serves all passes."""
        key = ("win", q0, q1, k0)
        if key not in cache:
            qi, ki = torch.arange(q0, q1)[:, None], torch.arange(k0, q1)[None, :]
            cache[key] = to_dev(dev, torch.where((ki <= qi) & (ki > qi - WIN), 0.0, NEG).view(1, 1, q1 - q0, q1 - k0))
        return cache[key]

    def prefill_window(self, x, start_pos=0, chunk=1024, cache=None):
        """x [1,1,s,5120] (post-norm). Causal sliding window of 128, queries in chunks; seeds the ring.
        start_pos > 0 continues a sequence: the first 127 keys come from the ring (pass sizes are multiples of 128)."""
        s = x.shape[2]; cache = {} if cache is None else cache
        cos, sin = rope.tables(self.dev, self.angles[start_pos : start_pos + s])
        _, q = self._q(x, cos, sin); kv = self._kv(x, cos, sin); outs = []
        T = WIN - 1 if start_pos else 0
        keys_all = ttnn.concat([self.ring_tail(start_pos), kv], dim=2) if start_pos else kv          # local key row j lives at index j + T
        for q0 in range(0, s, chunk):
            q1 = min(s, q0 + chunk); k0 = max(-T, q0 - WIN + 1); n = q1 - q0
            tab = (cos, sin) if n == s else (cos[:, :, q0:q1, :], sin[:, :, q0:q1, :])
            ks = keys_all if (k0 + T == 0 and q1 + T == keys_all.shape[2]) else keys_all[:, :, k0 + T : q1 + T, :]
            outs.append(self._attend(q if n == s else q[:, :, q0:q1, :], ks, self.window_mask(self.dev, cache, q0, q1, k0, start_pos), *tab))
        self.ring_from_prefill(kv, s, start_pos)
        return outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)

    def ring_from_prefill(self, kv, s, start_pos=0):
        """Seed the decode ring from a pass's window keys kv [1,1,s,512] at positions start_pos.. IN PLACE so
        captured decode traces keep valid buffer addresses."""
        if s >= WIN:
            e = (start_pos + s) % WIN; i0 = s - e if e else s - WIN
            tmp = kv[:, :, s - WIN :, :] if e == 0 else ttnn.concat([kv[:, :, i0:s, :], kv[:, :, s - WIN : i0, :]], dim=2)
        elif start_pos == 0:
            tmp = ttnn.concat([kv, to_dev(self.dev, torch.zeros(1, 1, WIN - s, D))], dim=2)
        else:
            P = torch.zeros(WIN, s)
            for i in range(s): P[(start_pos + i) % WIN, i] = 1.0
            tmp = ttnn.add(ttnn.mul(self.win, to_dev(self.dev, (1.0 - P.sum(1)).view(1, 1, WIN, 1))), mm(to_dev(self.dev, P.view(1, 1, WIN, s)), kv))
        ttnn.copy(tmp, self.win)
        if tmp is not kv:
            ttnn.deallocate(tmp)

    def ring_mask(self, pos):
        return None if pos >= WIN - 1 else to_dev(self.dev, torch.where(torch.arange(WIN) <= pos, 0.0, NEG).view(1, 1, 1, WIN))

    def load_ring(self, ring: torch.Tensor):
        """Seed the decode ring [128,512] IN PLACE without reallocating self.win."""
        host = ttnn.from_torch(ring.float().view(1, 1, WIN, D).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep(self.dev))
        ttnn.copy_host_to_device_tensor(host, self.win)

    # ---- multi-token continuation at an arbitrary position (DSpark verify): s <= 32 tokens through the DECODE
    # semantics (full history), every piece of state updated in place so captured decode traces stay valid.
    def window_keys_multi(self, kv, pos, ctxm):
        """Keys/mask for s new window keys kv [1,1,s,512] at positions pos..pos+s-1: the ring's last 127 keys in
        position order + the new keys; query i sees local key rows i..i+127."""
        s = kv.shape[2]
        return ttnn.concat([self.ring_tail(pos), kv], dim=2), ctxm.window_mask(s)

    def ring_write_multi(self, kv, ctxm):
        """ring[(pos+i) % 128] = kv[i] for all i, in place (ctxm.ring_P [128,s] one-hot, ring_keep [128,1])."""
        if kv.shape[2] <= 32:
            from rope_cache_op import cache_write_multi
            cache_write_multi(self.win, kv, ctxm.pos, kv.shape[2], is_ring=True)
            return
        ttnn.copy(ttnn.add(ttnn.mul(self.win, ctxm.ring_keep), mm(ctxm.ring_P, kv)), self.win)

    def decode_multi(self, x, pos, ctxm):
        cos, sin = ctxm.cs_win
        _, q = self._q(x, cos, sin); kv = self._kv(x, cos, sin)
        keys = ttnn.concat([self.win, kv], dim=2)
        out = self._attend(q, keys, ctxm.window_mask_ring(kv.shape[2]), cos, sin)
        self.ring_write_multi(kv, ctxm)
        return out

    def decode_window(self, x, pos, ctx=None):
        """x [1,1,1,5120] at absolute position `pos`: write this key into slot pos % 128, attend over the ring."""
        if ctx is None:
            ctx = StepCtx(self.dev, pos, self.angles, self.angles, 512, 512)
        cos, sin = ctx.cs_win
        _, q = self._q(x, cos, sin)
        from rope_cache_op import cache_write_1
        cache_write_1(self.win, self._kv(x, cos, sin, apply_rope=False), ctx.pos_buf, 0, cos=cos, sin=sin)
        return self._attend(q, self.win, ctx.ring_mask, cos, sin, pos_buf=ctx.pos_buf, mode_slot=0)
