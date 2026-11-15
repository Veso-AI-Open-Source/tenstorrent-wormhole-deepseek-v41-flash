"""c07: ONE layer of the official DeepSeek-V4.1 reference, replayed on injected inputs (mk41 DESIGN 7.5 L7/L10, F18).

No build(): the official `model.Block(layer_id, args, engram_layout)` is constructed on the META device (no memory), then
only that layer's parameters are attached, each read by tensor name from the safetensors (rio.SafeTensors, O_DIRECT) with
exactly dsv41/ref/load.py's transformations (wo_a fp8 -> bf16 block dequant as convert.py, dtype promotions). Routed
experts come from the c03 MX store (rio.MxStore: CRC-checked record -> the checkpoint's own bytes) on first use (LRU of a
few), Engram table rows (L1/L14) by row id. Caches are real buffers sized like the reference's (max_seq_len), injected
before a step. Numerics = the official model.py + the dsv41 CPU shim (dsv41/ref/kernel.py) in device semantics
(DSV41_FAKEQUANT=0), the same code that wrote F1/F5.

  LayerReplay.step(X, PRE, start_pos, shared)   the official Block.forward on a prefill chunk (start_pos 0) or one decode
                                                token, with M.shared_attn injected (source KV, index keys, top-k, candidates)
  LayerReplay.set_state / get_state             window ring, compressor pair state, compressed KV, index-key cache
Row-level (single-query prefill, cache-row recompute) paths: replay/rows.py.
"""
import collections
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(MK)
REF = os.path.join(ROOT, "dsv41", "ref")
SNAP = sorted(glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*")))[-1]

_IMPORTED = {}


def ref_imports():
    """dsv41 CPU shim + official model.py on sys.path, device semantics. Idempotent."""
    if _IMPORTED:
        return _IMPORTED["kernel"], _IMPORTED["M"], _IMPORTED["E"]
    if os.environ.get("DSV41_FAKEQUANT") != "0":
        raise SystemExit("DSV41_FAKEQUANT must be 0 (device semantics) before the shim is imported")
    for p in (f"{SNAP}/inference", os.path.dirname(REF), REF):
        if p not in sys.path:
            sys.path.insert(0, p)
    import kernel                       # the shim (dsv41/ref/kernel.py), reads DSV41_FAKEQUANT once
    assert kernel.FAKEQUANT is False, "shim imported with fake-quant ON"
    assert os.path.dirname(os.path.abspath(kernel.__file__)) == REF, kernel.__file__
    import model as M                   # official inference/model.py (imports the shim's kernel)
    import engram as E
    import torch
    torch.set_default_dtype(torch.bfloat16)
    M.world_size, M.rank = 1, 0
    _IMPORTED.update(kernel=kernel, M=M, E=E)
    return kernel, M, E


def load_cfg(snap=SNAP):
    return json.load(open(f"{snap}/inference/config.json"))


_FREQS = {}


def freqs_table(args, ratio):
    """Attention.__init__'s freqs_cis (M:680-698) on the CPU, shared between layers with the same args (the reference's
    lru_cache(2) shares one tensor too). Rows do not depend on the table length (checked: c07 selftest)."""
    _, M, _ = ref_imports()
    if ratio:
        osl, theta = args.original_seq_len, args.compress_rope_theta
    else:
        osl, theta = 0, args.rope_theta
    key = (args.rope_head_dim, args.max_seq_len, osl, theta, args.rope_factor, args.beta_fast, args.beta_slow)
    if key not in _FREQS:
        _FREQS[key] = M.precompute_freqs_cis.__wrapped__(*key)
    return _FREQS[key]


class LazyExperts:
    """Stands in for MoE.experts (a list indexed by expert id, M:895-900): expert i is built on first access from the
    MX store record (the checkpoint's own MXFP4 bytes + E8M0 scales, viewed like load.py does)."""

    def __init__(self, layer, args, mx, cap=8):
        self.layer, self.args, self.mx, self.cap = layer, args, mx, cap
        self._c = collections.OrderedDict()
        self.loaded, self.load_s = 0, 0.0

    def __len__(self):
        return self.args.n_routed_experts

    def __getitem__(self, i):
        import torch
        from torch import nn
        _, M, _ = ref_imports()
        i = int(i)
        if i in self._c:
            self._c.move_to_end(i)
            return self._c[i]
        t0 = time.time()
        w, s = self.mx.expert_bytes(self.layer, i)
        with torch.device("meta"):
            ex = M.Expert(self.args.dim, self.args.moe_inter_dim, dtype=torch.float4_e2m1fn_x2,
                          swiglu_limit=self.args.swiglu_limit)
        for m in ("w1", "w2", "w3"):
            lin = getattr(ex, m)
            wt = torch.from_numpy(w[m]).view(torch.float4_e2m1fn_x2)           # [out, in/2], low nibble = even col
            sc = torch.from_numpy(s[m]).view(torch.float8_e8m0fnu)             # [out, in/32]
            assert tuple(wt.shape) == tuple(lin.weight.shape) and tuple(sc.shape) == tuple(lin.scale.shape), m
            lin._parameters["weight"] = nn.Parameter(wt, requires_grad=False)
            lin._parameters["scale"] = nn.Parameter(sc, requires_grad=False)
            lin.weight.scale = lin.scale
        self._c[i] = ex
        while len(self._c) > self.cap:
            self._c.popitem(last=False)
        self.loaded += 1
        self.load_s += time.time() - t0
        return ex

    def drop(self):
        self._c.clear()


def make_engram_rows(st, layer, num_embeddings, block_size):
    """ParallelEngramEmbedding.forward (M:312-325) at world_size 1, the table rows fetched by id from the checkpoint
    instead of indexing a 98 GB mapped table: same gather, same float math, same masks."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch import nn

    class EngramRows(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_embeddings = num_embeddings
            self.part_num_embeddings = num_embeddings
            self.vocab_start_idx, self.vocab_end_idx = 0, num_embeddings
            self.block_size = block_size
            self.rows_read = 0

        def forward(self, indices):
            mask = (indices < self.vocab_start_idx) | (indices >= self.vocab_end_idx)
            local_indices = (indices - self.vocab_start_idx).masked_fill(mask, 0)
            uniq, inv = torch.unique(local_indices, return_inverse=True)
            ids = uniq.numpy().astype(np.int64)
            wb, _, _ = st.rows(f"layers.{layer}.engram.embed.weight", ids)
            sb, _, _ = st.rows(f"layers.{layer}.engram.embed.scale", ids)
            self.rows_read += len(ids)
            wt = torch.from_numpy(wb).view(torch.float8_e4m3fn)                # [u, 256]
            stt = torch.from_numpy(sb).view(torch.float8_e8m0fnu)              # [u, 8]
            values = F.embedding(inv, wt)
            scales = F.embedding(inv, stt)
            values = values.float().unflatten(-1, (-1, self.block_size)) * scales.float().unsqueeze(-1)
            values = values.flatten(-2).to(torch.bfloat16)
            values = values.masked_fill(mask.unsqueeze(-1), 0)
            return values

    return EngramRows()


class LayerReplay:
    def __init__(self, layer, cfg, max_seq_len, st, mx, expert_cache=8, log=print):
        import torch
        from torch import nn
        kernel, M, E = ref_imports()
        self.L, self.st, self.mx, self.log = layer, st, mx, log
        c = dict(cfg)
        c.update(max_seq_len=max_seq_len, max_batch_size=1)
        self.args = args = M.ModelArgs(**c)
        assert args.dtype == "fp8"
        M.default_dtype = torch.float8_e4m3fn
        torch.set_default_dtype(torch.bfloat16)
        layout = E.EngramLayout.from_args(args) if layer in tuple(args.engram_layer_ids) else None
        t0 = time.time()
        with torch.device("meta"):
            blk = M.Block(layer, args, layout)
        M.precompute_freqs_cis.cache_clear()          # never hand a meta table to a later real construction
        self.blk = blk
        self.ratio = args.compress_ratios[layer]
        # ---- parameters, by tensor, as dsv41/ref/load.py build() attaches them
        n_par, n_bytes, cast = 0, 0, []
        for mname, mod in blk.named_modules():
            if mname.startswith("ffn.experts") or mname.startswith("engram.embed"):
                continue
            for pname, p in list(mod._parameters.items()):
                if p is None:
                    continue
                full = f"{mname}.{pname}" if mname else pname
                cname = f"layers.{layer}.{full}"
                t = st.torch(cname)
                n_bytes += t.numel() * t.element_size()
                if full.endswith("wo_a.weight"):          # convert.py: block-dequantize fp8 -> bf16 (load.py:44-47)
                    s = st.torch(cname.replace("weight", "scale")).float()
                    ob, ib = t.size(0) // s.size(0), t.size(1) // s.size(1)
                    t = (t.float().unflatten(0, (-1, ob)).unflatten(-1, (-1, ib)) * s[:, None, :, None]).flatten(2, 3).flatten(0, 1).bfloat16()
                elif p.dtype == torch.float4_e2m1fn_x2:
                    t = t.view(torch.float4_e2m1fn_x2)
                elif t.dtype != p.dtype:
                    cast.append((full, str(t.dtype), str(p.dtype)))
                    t = t.to(p.dtype)
                assert tuple(t.shape) == tuple(p.shape), (cname, tuple(t.shape), tuple(p.shape))
                mod._parameters[pname] = nn.Parameter(t, requires_grad=False)
                n_par += 1
        for mod in blk.modules():                        # Linear keeps weight.scale -> scale (M:222, 227)
            if isinstance(mod, M.Linear) and mod._parameters.get("scale") is not None:
                mod.weight.scale = mod.scale
        # ---- buffers: real tensors shaped like the reference's (zeros, score_state -inf, freqs_cis computed)
        for mname, mod in blk.named_modules():
            for bname, b in list(mod._buffers.items()):
                if b is None:
                    continue
                if bname == "freqs_cis":
                    nb = freqs_table(args, self.ratio)
                elif bname == "score_state":
                    nb = torch.full(tuple(b.shape), -torch.inf, dtype=b.dtype)
                else:
                    nb = torch.zeros(tuple(b.shape), dtype=b.dtype)
                mod._buffers[bname] = nb
        # ---- routed experts from the MX store, Engram rows by id
        del blk.ffn._modules["experts"]                 # a plain attribute now (MoE.forward only indexes it)
        blk.ffn.experts = LazyExperts(layer, args, mx, cap=expert_cache)
        if blk.engram is not None:
            blk.engram.embed = make_engram_rows(st, layer, blk.engram.embed.num_embeddings, blk.engram.embed.block_size)
        self.n_params, self.param_bytes, self.casts = n_par, n_bytes, cast
        self.build_s = time.time() - t0
        a = blk.attn
        self.kind = ("W" if not self.ratio else
                     "Full" if a.is_kv_source else "Reindex" if a.is_index_source else "Reuse")
        log(f"[replay] L{layer} {self.kind} r{self.ratio}: {n_par} params ({n_bytes / 1e6:.1f} MB ckpt bytes) in "
            f"{self.build_s:.1f}s; casts {len(cast)}")

    # ------------------------------------------------------------------------------------------------ state
    def buffers(self):
        a = self.blk.attn
        d = {"window_kv_cache": a.window_kv_cache}
        if a.is_kv_source:
            d["compress_kv_cache"] = a.compress_kv_cache
            if a.compressor.compress_ratio > 1:
                d["comp_kv_state"], d["comp_score_state"] = a.compressor.kv_state, a.compressor.score_state
        if a.indexer is not None and a.indexer.owns_k:
            d["index_k_cache"] = a.indexer.k_cache
        return d

    def set_state(self, **arrays):
        """Copy dumped / device arrays into the layer's buffers (names as fx_recorder's cache npz)."""
        import torch
        bufs = self.buffers()
        for k, v in arrays.items():
            if v is None:
                continue
            t = bufs[k]
            v = torch.as_tensor(v)
            assert tuple(v.shape) == tuple(t.shape), (k, tuple(v.shape), tuple(t.shape))
            t.copy_(v.to(t.dtype))

    def reset_state(self):
        import torch
        for k, t in self.buffers().items():
            t.fill_(-torch.inf if k == "comp_score_state" else 0)

    def get_state(self):
        """float32 upcasts, exactly fx_recorder._np's form."""
        return {k: v.detach().float().numpy().copy() for k, v in self.buffers().items()}

    # ------------------------------------------------------------------------------------------------ one step
    def step(self, X, PRE, start_pos, shared=None, engram_in=None, engram_hash=None):
        """Official Block.forward (M:968-994) on X [1, s, 4, d] bf16, PRE [1, s, 4] fp32, with model.shared_attn
        reset and then injected from `shared` (compress_kv, index_k, topk_idxs, candidates). For an Engram layer,
        engram_in + engram_hash run the official Engram.forward first (M:1262-1263), whose output is the block input.
        Returns (X_out, ffn_pre, published) with published = shared_attn after the step."""
        import torch
        _, M, _ = ref_imports()
        sa = M.shared_attn
        sa.compress_kv = sa.index_k = sa.topk_idxs = sa.candidates = None
        for k, v in (shared or {}).items():
            setattr(sa, k, v)
        with torch.inference_mode():
            if engram_in is not None:
                assert self.blk.engram is not None
                X = self.blk.engram(torch.as_tensor(engram_in).to(torch.bfloat16), torch.as_tensor(engram_hash).long(), None)
            X = torch.as_tensor(X).to(torch.bfloat16)
            PRE = torch.as_tensor(PRE).float()
            out, ffn_pre = self.blk(X, int(start_pos), PRE, None)
        pub = {k: getattr(sa, k) for k in ("compress_kv", "index_k", "topk_idxs", "candidates")}
        return out, ffn_pre, pub
