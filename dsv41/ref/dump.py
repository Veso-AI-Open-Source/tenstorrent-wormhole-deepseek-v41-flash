"""Per-sublayer fixtures from the official model: what every piece of the device engine is gated on.

Records, for chosen layers, the inputs and outputs of each sublayer by wrapping the live module
methods (no edits to model.py). One npz per (phase, layer); phases are "prefill", "dec0", "dec1"...
"""
import os
import numpy as np
import torch
import model as M


def _np(t):
    if t is None:
        return np.zeros(0, dtype=np.float32)
    t = t.detach()
    return t.to(torch.int32).numpy() if not t.is_floating_point() else t.float().numpy()


class Recorder:
    def __init__(self, net, layers, out_dir):
        self.net, self.layers, self.out = net, set(layers), out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.phase, self.cur, self.buf = None, None, {}
        self._orig_sparse = M.sparse_attn
        M.sparse_attn = self._sparse
        for blk in net.layers:
            if blk.layer_id in self.layers:
                self._wrap_block(blk)
            else:
                # FIXTURE BUG (found by s07): sparse_attn is a module-level function, recorded under
                # `self.cur`. If only dumped layers set `cur`, every NON-dumped layer's call is filed
                # under the last dumped layer and overwrites its sa_* fields (L3 got layer 13's, which
                # reads a different KV source). Every layer must announce itself.
                self._wrap(blk, "forward", lambda a, k, o: None, pre=lambda a, k, L=blk.layer_id: setattr(self, "cur", L))
        self._wrap(net.embed, "forward", lambda a, k, o: self._top(embed_ids=a[0], embed_out=o))
        self._wrap(net.head, "forward", lambda a, k, o: self._top(head_in=a[0], logits=o))
        self._wrap(net.norm, "forward", lambda a, k, o: self._top(final_norm_in=a[0], final_norm_out=o))

    # -- plumbing
    def _wrap(self, obj, name, rec, pre=None):
        orig = getattr(obj, name)
        def fn(*a, **k):
            if pre: pre(a, k)
            o = orig(*a, **k)
            if self.phase is not None: rec(a, k, o)
            return o
        setattr(obj, name, fn)

    def _put(self, lid, **kv):
        self.buf.setdefault(lid, {}).update({k: _np(v) for k, v in kv.items()})

    def _top(self, **kv):
        self._put("top", **kv)

    def _sparse(self, q, kv, sink, idxs, scale):
        o = self._orig_sparse(q, kv, sink, idxs, scale)
        if self.phase is not None and self.cur in self.layers:
            self._put(self.cur, sa_q=q, sa_kv=kv, sa_idxs=idxs, sa_out=o, sa_sink=sink)
        return o

    def _wrap_block(self, blk):
        L = blk.layer_id
        calls = {"n": 0}
        def pre_block(a, k): self.cur = L; calls["n"] = 0
        self._wrap(blk, "forward", lambda a, k, o: self._put(L, blk_in=a[0], blk_pre_mix=a[2], blk_out=o[0], blk_ffn_pre=o[1], start_pos=torch.tensor(a[1])), pre=pre_block)
        def rec_mix(a, k, o):
            tag = "hc_attn" if calls["n"] == 0 else "hc_ffn"; calls["n"] += 1
            self._put(L, **{f"{tag}_pre": o[0], f"{tag}_post": o[1], f"{tag}_comb": o[2]})
        self._wrap(blk, "hc_mixes", rec_mix)
        self._wrap(blk.attn, "forward", lambda a, k, o: self._put(L, attn_in=a[0], attn_out=o))
        self._wrap(blk.ffn, "forward", lambda a, k, o: self._put(L, ffn_in=a[0], ffn_out=o))
        self._wrap(blk.ffn.gate, "forward", lambda a, k, o: self._put(L, gate_w=o[0], gate_idx=o[1]))
        self._wrap(blk.ffn.shared_experts, "forward", lambda a, k, o: self._put(L, shared_out=o))
        if blk.attn.compressor is not None:
            self._wrap(blk.attn.compressor, "forward", lambda a, k, o: self._put(L, comp_latent=o))
        if blk.attn.indexer is not None:
            self._wrap(blk.attn.indexer, "forward", lambda a, k, o: self._put(L, index_idxs=o))
        if blk.engram is not None:
            self._wrap(blk.engram, "forward", lambda a, k, o: self._put(L, engram_in=a[0], engram_hash=a[1], engram_out=o))

    # -- phases
    def begin(self, phase):
        self.phase, self.buf = phase, {}

    def end(self, caches=False):
        for lid, d in self.buf.items():
            np.savez(f"{self.out}/{self.phase}_L{lid}.npz", **d)
        if caches:
            for blk in self.net.layers:
                if blk.layer_id not in self.layers: continue
                a, d = blk.attn, {"window_kv_cache": _np(blk.attn.window_kv_cache)}
                if a.is_kv_source:
                    d["compress_kv_cache"] = _np(a.compress_kv_cache)
                    if a.compressor.compress_ratio > 1:
                        d["comp_kv_state"], d["comp_score_state"] = _np(a.compressor.kv_state), _np(a.compressor.score_state)
                if a.indexer is not None and a.indexer.owns_k:
                    d["index_k_cache"] = _np(a.indexer.k_cache)
                np.savez(f"{self.out}/{self.phase}_L{blk.layer_id}_cache.npz", **d)
        n = len(self.buf); self.phase = None
        return n
