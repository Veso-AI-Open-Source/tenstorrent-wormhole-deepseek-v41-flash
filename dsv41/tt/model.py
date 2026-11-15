"""The whole model on the mesh, v0: eager stock ops, experts streamed from the packed store.

HOST does bytes and bookkeeping: embedding rows, Engram hash ids + FP8 rows, top-6 index selection,
expert paging, sampling. DEVICE does every FLOP of the forward pass.
Prefill here runs ALL 40 layers over every prompt token, like the reference (exact). The encoder-only
prefill with a decoder tail is a later, gated optimization.
"""
import gc
import os
import time
import numpy as np
import torch
import ttnn
from ckpt import Checkpoint
from mesh import to_dev, mm, rms_norm
from weights import Residents
from layer import Layer
from mhc import MHC
from csa import Shared
from attn import StepCtx, MultiCtx
from moe import Slots, ExpertPool
from store import ExpertStore
from engram import EngramHost, Engram
from head import Head
from sinkhorn_op import SinkhornOp
from slot_cat_op import SlotCatOp

N_LAYERS, HC, DIM = 40, 4, 5120


class Model:
    def __init__(self, dev, max_ctx=2048, n_layers=N_LAYERS, store_fmt="mixed", log=print, pool_slots=None):
        self.dev, self.n_layers, self.log = dev, n_layers, log
        self.ck = Checkpoint(); self.R = Residents(dev, self.ck); self.store = ExpertStore(store_fmt)
        fmts = {self.store.fmt(L) for L in range(n_layers)}
        self.slots = {f: Slots(dev, ttnn.bfloat4_b if f == "bfp4" else ttnn.bfloat8_b) for f in fmts}
        self.sink_op = None if os.environ.get("DSV41_NO_SINKOP") == "1" else SinkhornOp(dev)   # dev knob: stock-op Sinkhorn
        self.slot_cat = SlotCatOp(dev)
        # resident expert pools (decode only), one per format: {"bfp8": n, "bfp4": n}
        self.pools = {f: ExpertPool(dev, ttnn.bfloat4_b if f == "bfp4" else ttnn.bfloat8_b, n) for f, n in (pool_slots or {}).items() if n}
        if os.environ.get("MK_MV", "0") == "1":                            # one-row matvecs on the N-split kernel
            import mesh as _mesh
            from mv_op import MvOp
            _mesh.MV = MvOp(dev)
        self.tap = None                                                    # router scores over the D2H socket
        if os.environ.get("MK_TAP", "0") == "1" and not (os.environ.get("MK_GLUE_TAPFOLD", "0") == "1" and self.router_ks() == 40):
            from score_tap import ScoreTap                                 # (MK_GLUE_TAPFOLD: the glue hub's socket instead)
            self.tap = ScoreTap(dev, ks=self.router_ks())
        if os.environ.get("MK_ROWNORM", "0") == "1":                       # multi-core one-row rms_norm (mesh.rms_norm)
            import mesh as _mesh
            from glue_op import RowNorm
            _mesh.ROWNORM = RowNorm(dev)
        self.glue = None                                                   # MK_GLUE: fused s=1 mHC glue (glue_op.py)
        if os.environ.get("MK_GLUE", "0") == "1" and self.sink_op is not None:
            from glue_op import GlueOp
            self.glue = GlueOp(dev, self.sink_op)
            if self.glue.fold is not None:                                 # MK_GLUE_TAPFOLD: scores come from the hub
                self.tap = self.glue.fold
            elif self.tap is None and os.environ.get("MK_TAP", "0") == "1":
                from score_tap import ScoreTap
                self.tap = ScoreTap(dev, ks=self.router_ks())
        self.layers = [Layer(dev, self.R, L, max_pos=max_ctx, slots=self.slots[self.store.fmt(L)], sink_op=self.sink_op, slot_cat=self.slot_cat, tap=self.tap) for L in range(n_layers)]
        if os.environ.get("MK_AR_SMALL", "0") == "1" and os.environ.get("MK_AR_FOLD", "0") == "1":
            from rope_cache_op import prewarm_fold_bufs
            prewarm_fold_bufs(dev, self.layers)
        for L in range(n_layers - 1):
            self.layers[L].moe.next_gate_w32 = self.layers[L + 1].w["gate_w32"]
        self._ring_snaps = [to_dev(dev, torch.zeros(1, 1, 128, 512)) for _ in range(n_layers)]
        self.engram_host = EngramHost(self.ck, os.path.join(os.environ["DSV41_ROOT"], "weights", "engram_hash.npz"))
        self.engram = {L: Engram(dev, self.layers[L].w) for L in (1, 14) if L < n_layers}
        self.head = Head(dev, self.R.top(), sink_op=self.sink_op)
        self.head.glue = self.glue
        self.mx = None                                                     # real MX expert kernel in the decode trace (allocated AFTER attn_qkv/head8 free DRAM)
        if os.environ.get("MK_MX", "0") == "1":
            gc.collect()
            from mx_moe import MxExperts
            n_mx = self._cap_mx_slots(dev, int(os.environ.get("MK_MX_SLOTS", "2000")))
            self.mx = MxExperts(dev, n_slots=n_mx)
            if self.tap is not None and hasattr(self.tap, "attach_mx"):
                self.tap.attach_mx(self.mx, [l.moe.bias for l in self.layers])
        eb, _, es = self.ck.raw("embed.weight")
        self.embed = torch.from_numpy(eb).view(torch.bfloat16).view(es)                 # mmap: row lookup on the host
        self.shared = Shared()
        self.where = "init"                 # progress marker for the watchdog (dev/watchdog.py)
        self.traced, self._trace = False, None   # s18: decode through captured device traces (needs a trace region)
        self.spark_targets, self.drafter = (), None   # s19: set by enable_dspark()
        self.pos, self.ids = 0, []
        self._unfed_tok = None
        mx_msg = f", mx_slots {self.mx.n_slots}" if self.mx is not None else ""
        log(f"[model] {n_layers} layers on the mesh, residents {self.R.bytes/1e9:.2f} GB/chip, slot formats {sorted(fmts)}{mx_msg}")

    @staticmethod
    def _cap_mx_slots(dev, want_slots: int, reserve_mb: int = None) -> int:
        want_slots = int(want_slots)
        if os.environ.get("MK_MX_NOCAP", "0") == "1":
            return want_slots
        try:
            mv = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
            free_b = int(mv.total_bytes_free_per_bank)
        except Exception:
            return want_slots
        if reserve_mb is None:
            dspark_on = os.environ.get("MK_DSPARK", "0") == "1" or os.environ.get("DSV41_DSPARK", "0") == "1"
            reserve_mb = int(os.environ.get("MK_MX_RESERVE_MB", "115" if dspark_on else "48"))
        avail_b = max(0, free_b - (int(reserve_mb) << 20) - (6 << 20))
        cap = avail_b // 196608
        floor = 2601 if want_slots > 2600 else 2000
        return min(want_slots, max(floor, int(cap)))

    @staticmethod
    def router_ks():
        """MK_ROUTER_KS: K-split router scores (glue path + score tap only): ks short matmuls instead of one 12-core one,
        the host sums the ks partial rows it reads from the tap page."""
        e = os.environ.get
        if e("MK_GLUE_ROUTER", "0") == "1" and e("MK_TAP", "0") == "1" and e("MK_GLUE_PROJ", "0") == "1" and e("MK_GLUE_NS", "0") == "1":
            return 40                                              # MK_GLUE_ROUTER: one partial row per fused-launch core
        ks = int(e("MK_ROUTER_KS", "0") or 0)
        ok = ks > 1 and e("MK_TAP", "0") == "1" and e("MK_GLUE", "0") == "1"
        return ks if ok else 1

    def _embed(self, ids):
        rows = self.embed[torch.as_tensor(ids, dtype=torch.long)].float()              # [s, d]
        one = to_dev(self.dev, rows.view(1, 1, rows.shape[0], DIM))                     # upload once, replicate on device
        return ttnn.concat([one] * HC, dim=1)                                           # [1,4,s,d]

    def _pre0(self, s):
        m = torch.zeros(1, HC, s, 1); m[:, 0] = 1.0                                     # identity pre-mix: copy 0
        return to_dev(self.dev, m)

    def prefill_ced(self, ids, pass_size=8192, tail=256, start_pos=0):
        """Causal-Encoder-Decoder prefill, the way this model is meant to be served: every prompt token runs the 20
        ENCODER layers plus the KV-source half of layer 20 (the decoder's global KV is a projection of the encoder
        output); only the last `tail` tokens run the 20 decoder layers, with their sliding windows truncated to that
        segment (the report's bounded replay). ~half the prefill FLOPs and half the expert streaming."""
        assert pass_size % 128 == 0 and tail % 128 == 0 and start_pos % 128 == 0 and 0 <= start_pos <= len(ids) and self.n_layers == N_LAYERS
        spec = getattr(self, "_spec_decoder", None)
        keep_tr = (
            self.traced
            and getattr(self, "_trace", None) is not None
            and spec is not None
            and getattr(spec, "_decode_trace_guard", None) is not None
            and os.environ.get("MK_CED_DROP_TRACE", "0") != "1"
        )
        if not keep_tr:
            if getattr(self, "_trace", None) is not None:
                self._trace.release()
            elif spec is not None:
                spec.release_mx_moe_trace()
            if self.drafter is not None and hasattr(self.drafter, "release_traces"):
                self.drafter.release_traces()
        max_pass = 512 if (self.drafter is not None or self.mx is not None) else 2048
        if not self.pools and pass_size > max_pass:
            pass_size = max_pass
        n_tmp = 12 if (self.mx is not None or self.drafter is not None) else 64
        ENC = 20; n = len(ids); t0 = max(0, n - tail); tail_x = []
        eff_start = start_pos if (0 < start_pos <= (t0 // 128) * 128) else 0
        if eff_start > 0:
            self.engram_host.hist = self.engram_host.token_map[np.asarray(ids[:eff_start])].astype(np.int64).tolist()
        else:
            self.engram_host.hist = []
        enc_fmts = {self.store.fmt(L) for L in range(ENC) if self.store.fmt(L) not in self.pools}
        tmp_enc = {f: ExpertPool(self.dev, ttnn.bfloat4_b if f == "bfp4" else ttnn.bfloat8_b, n_tmp) for f in enc_fmts}
        try:
            for start in range(eff_start, n, pass_size):
                chunk_ids = ids[start : start + pass_size]; s = len(chunk_ids)
                x, pre = self._embed(chunk_ids), self._pre0(s); self.shared.reset_prefill()
                hid = self.engram_host.hash_ids(chunk_ids, start)
                for L in range(ENC):
                    if L in self.engram:
                        x = self.engram[L].forward(x, self.engram_host.rows(L, hid[:, (1, 14).index(L)]))
                    self.where = f"ced encoder pass@{start} L{L} s={s}"
                    x_in = x
                    fmt = self.store.fmt(L)
                    pool = self.pools.get(fmt) or tmp_enc.get(fmt)
                    x, pre = self.layers[L].prefill(x, pre, self.shared, self.store.get, pool, start_pos=start)
                    if s >= 1024: ttnn.deallocate(x_in); gc.collect()
                self.where = f"ced kv-source pass@{start}"
                self.layers[ENC].prefill(x, pre, self.shared, self.store.get, None, start_pos=start, kv_only=True)
                try: self.log(f"[ced] pass@{start} done, DRAM {ttnn.get_memory_view(self.dev, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank * 12 / 1e9:.2f} GB")
                except Exception: pass
                if start + s > t0:                                   # keep the encoder output (and pre-mix) of the tail tokens
                    a = max(0, t0 - start)
                    if a:
                        tx, tp = x[:, :, a:, :], pre[:, :, a:, :]
                        ttnn.deallocate(x); ttnn.deallocate(pre)
                        tail_x.append((tx, tp))
                    else:
                        tail_x.append((x, pre))
                else:
                    ttnn.deallocate(x); ttnn.deallocate(pre)
        finally:
            for p in tmp_enc.values():
                p.close()
            tmp_enc.clear()
            self.store.live.clear()
            gc.collect()
        x = tail_x[0][0] if len(tail_x) == 1 else ttnn.concat([t[0] for t in tail_x], dim=2)
        pre = tail_x[0][1] if len(tail_x) == 1 else ttnn.concat([t[1] for t in tail_x], dim=2)
        del tail_x
        self.shared.reset_prefill(); mh_parts = []
        dec_fmts = {self.store.fmt(L) for L in range(ENC, N_LAYERS) if self.store.fmt(L) not in self.pools}
        tmp_dec = {f: ExpertPool(self.dev, ttnn.bfloat4_b if f == "bfp4" else ttnn.bfloat8_b, n_tmp) for f in dec_fmts}
        try:
            for L in range(ENC, N_LAYERS):
                self.where = f"ced decoder tail L{L} s={n - t0}"
                self._mh_take(L, x, n - t0, mh_parts)
                fmt = self.store.fmt(L)
                pool = self.pools.get(fmt) or tmp_dec.get(fmt)
                x, pre = self.layers[L].prefill(x, pre, self.shared, self.store.get, pool, start_pos=t0, kv_ready=True, history=False)
        finally:
            self.shared.reset_prefill()
            for p in tmp_dec.values():
                p.close()
            tmp_dec.clear()
            self.store.live.clear()
            gc.collect()
        self._seed_drafter(mh_parts, max(t0, n - 128))
        for t_mh in mh_parts:
            try:
                ttnn.deallocate(t_mh)
            except Exception:
                pass
        del mh_parts
        self.pos, self.ids = n, list(ids)
        self._unfed_tok = None
        if getattr(self, "_trace", None) is not None:
            if keep_tr:
                self.shared.uniform = True
                self.shared.fast_short = True
                self._trace._ctx_ready = None
                if getattr(self._trace, "ctx", None) is not None:
                    self._trace.ctx.pos = None
            else:
                self._trace.retarget()
        out = self.head.logits(x, pre)
        for t_end in (x, pre):
            try:
                ttnn.deallocate(t_end)
            except Exception:
                pass
        del x, pre
        gc.collect()
        return out

    # ---- DSpark (s19): drafter + multi-token verify with rollback -------------------------------------------
    def enable_dspark(self):
        from dspark import Drafter, TARGETS
        os.environ.setdefault("MK_MX_V6", "1")
        self.spark_targets = TARGETS
        if "bfp4" not in self.slots:
            self.slots["bfp4"] = Slots(self.dev, ttnn.bfloat4_b)
        if self.mx is not None:
            if getattr(self.mx, "pf", None) is not None:
                try:
                    self.mx.pf.close()
                except Exception:
                    pass
                self.mx.pf = None
            try:
                gc.collect()
                free_b = int(ttnn.get_memory_view(self.dev, ttnn.BufferType.DRAM).total_bytes_free_per_bank)
                need_b = int(os.environ.get("MK_MX_DSPARK_RESERVE_MB", "115")) << 20
                if free_b < need_b:
                    drop = -(-(need_b - free_b) // 196608)
                    target = max(2000, self.mx.n_slots - drop)
                    self.mx.shrink_slots(target)
                    gc.collect()
                    self.log(f"[dspark] shrunk mx slots -> {self.mx.n_slots} for drafter headroom")
            except Exception:
                pass
        self.drafter = Drafter(
            self.dev,
            self.R,
            self.store,
            self.embed,
            self.head,
            max_pos=self.layers[0].attn.angles.shape[0],
            sink_op=self.sink_op,
            slots=self.slots["bfp4"],
            slot_cat=self.slot_cat,
        )
        from spec_decode import install_spec_hooks
        install_spec_hooks(self)
        self.log(f"[dspark] drafter up: 3 blocks, 384 resident experts, targets {TARGETS}")

    def _mh_take(self, L, x, s, mh_parts):
        """Prefill hook: keep the mean over hc of the target layers' inputs for the last 128 positions."""
        if L in self.spark_targets:
            m = ttnn.mean(x, dim=1, keepdim=True)
            if s <= 128:
                mh_parts.append(m)
            else:
                sl = m[:, :, s - 128 :, :]
                ttnn.deallocate(m)
                mh_parts.append(sl)

    def _seed_drafter(self, mh_parts, start_pos):
        if self.drafter is not None and mh_parts:
            cat = ttnn.concat(mh_parts, dim=3)
            for t_mh in mh_parts:
                try:
                    ttnn.deallocate(t_mh)
                except Exception:
                    pass
            mh_parts.clear()
            self.drafter.seed(cat, start_pos)
            try:
                ttnn.deallocate(cat)
            except Exception:
                pass

    def verify(self, tokens):
        """Run s tokens at pos.. through the decode semantics in one pass (in-place state). Returns logits [s,V],
        main_hidden [1,1,s,3d], and a rollback handle (ring snapshots); pos/ids advance by s."""
        s, pos = len(tokens), self.pos
        x, pre = self._embed(tokens), self._pre0(s)
        hid = self.engram_host.hash_ids(tokens, pos)
        ctxm = MultiCtx(self.dev, pos, s, self.layers[0].attn.angles, self.layers[2].attn.angles, self.layers[2].attn.nmax, self.layers[20].attn.nmax)
        if pos + s > 128:
            for l, snap in zip(self.layers, self._ring_snaps):
                ttnn.copy(l.attn.win, snap)
        rings = self._ring_snaps
        mh_parts = []; prof = getattr(self, "vprof", None)
        for L, layer in enumerate(self.layers):
            if L in self.engram:
                x = self.engram[L].forward(x, self.engram_host.rows(L, hid[:, (1, 14).index(L)]))
            self.where = f"verify pos={pos} s={s} L{L}"
            x, pre, mh = layer.decode_multi(
                x, pre, pos, self.shared, self.store.get, ctxm,
                self.pools.get(self.store.fmt(L)), want_mh=L in self.spark_targets, prof=prof, mx=self.mx,
            )
            if mh is not None: mh_parts.append(mh)
        if prof is not None: ttnn.synchronize_device(self.dev); t0 = time.perf_counter()
        out = self.head.logits(x, pre, last_only=False)
        if prof is not None: prof["head"] += time.perf_counter() - t0
        self.pos = pos + s; self.ids += list(tokens)
        return out, ttnn.concat(mh_parts, dim=3), (pos, s, rings)

    def rollback(self, handle, accepted):
        """Keep the first `accepted` of the verified tokens: restore the rejected ring slots from the snapshot,
        the ratio-2 pair state, and the host-side histories."""
        pos, s, rings = handle; P = pos + accepted
        if accepted < s:
            if pos + s > 128:
                rej = torch.zeros(1, 1, 128, 1)
                for i in range(accepted, s): rej[0, 0, (pos + i) % 128, 0] = 1.0
                rej, keep = to_dev(self.dev, rej), to_dev(self.dev, 1.0 - rej)
                for l, saved in zip(self.layers, rings):
                    ttnn.copy(ttnn.add(ttnn.mul(l.attn.win, keep), ttnn.mul(saved, rej)), l.attn.win)
            drop = s - accepted
            self.ids = self.ids[:-drop]; self.engram_host.hist = self.engram_host.hist[:-drop]
        for l in self.layers:
            if l.mode == "full" and l.ratio == 2: l.attn.restore_pair(P)
        self.pos = P

    def spec_warm(self, k):
        """Run the verify (s = k+1) and draft graphs once at the current parity and undo them: every program is
        compiled and every lazily allocated op state exists BEFORE the decode traces are captured (the trace
        hazard, see DecodeTrace). Rings, pair state, positions and histories are restored exactly."""
        snap = self.drafter.snapshot()
        self.drafter.draft(0, None, max(self.pos - 1, 0), k=k, want_conf=False)
        for R in (1, 32):                                                   # both main-hidden row counts the loop uses
            z_mh = to_dev(self.dev, torch.zeros(1, 1, R, 3 * DIM))
            self.drafter.append(z_mh, self.pos, 1)
            self.drafter.draft(0, z_mh, max(self.pos - 1, 0), k=k); self.drafter.restore(snap)
        _, mh_all, handle = self.verify([0] * (k + 1)); self.rollback(handle, 0)
        self.drafter.append(mh_all, self.pos, 1); self.drafter.draft(0, self.drafter.rows(mh_all, 0, 1), max(self.pos - 1, 0), k=k); self.drafter.restore(snap)

    def generate_spec(self, first_logits, n, k=None, emit=None, eos_id=None):
        """Greedy generation with DSpark drafts verified in one multi-token pass each. `first_logits` = logits of
        the prompt's last position (from prefill); yields exactly the tokens plain greedy decoding would produce
        up to bf16 path noise, leaving the final emitted token unfed (`self.pos == base_pos + len(out) - 1`)."""
        from dspark import BLOCK
        assert self.traced and self.drafter is not None
        k = BLOCK if k is None else k
        out, stats = [], {"passes": 0, "verified": 0, "accepted_drafts": 0, "plain": 0}
        T = stats.setdefault("t", {"draft": 0.0, "verify": 0.0, "rollback": 0.0, "append": 0.0})
        if n <= 0:
            self._unfed_tok = None
            return out, stats
        def plain(tok):
            lg = self.decode(tok); stats["plain"] += 1
            # the reference drafts after EVERY main step, which also files that position's main key in the drafter's
            # ring; a plain step here must file it too or the ring has holes and the drafts degrade
            self.drafter.append(ttnn.concat([self._trace.bufs[L]["mh"] for L in self.spark_targets], dim=3), self.pos - 1)
            return lg
        nxt = int(first_logits[-1].argmax()); out.append(nxt)
        if emit: emit(nxt)
        if (eos_id is not None and nxt == eos_id) or len(out) >= n:
            self._unfed_tok = nxt
            return out, stats
        if self._trace is None or not self._trace.tid:                     # first generation after a prefill: warm both parities, capture
            self._spec_warmed = True
            self.spec_warm(k); lg = plain(nxt); self.spec_warm(k)
            for _ in range(2):
                nxt = int(lg[-1].argmax()); out.append(nxt)
                if emit: emit(nxt)
                if (eos_id is not None and nxt == eos_id) or len(out) >= n:
                    self._unfed_tok = nxt
                    return out, stats
                lg = plain(nxt)
        else:
            lg = plain(nxt)                                                  # the reference drafts only after a decode step
        cur = int(lg[-1].argmax())
        while len(out) < n:
            if (eos_id is not None and cur == eos_id) or len(out) + 1 >= n:
                out.append(cur)
                if emit: emit(cur)
                self._unfed_tok = cur
                return out, stats
            t0 = time.perf_counter()
            drafts, _, _ = self.drafter.draft(cur, None, self.pos - 1, k=k, want_conf=False)
            toks = [cur] + drafts[:k]; t1 = time.perf_counter(); T["draft"] += t1 - t0
            logits, mh_all, handle = self.verify(toks); stats["passes"] += 1; stats["verified"] += len(toks)
            a = 1
            for i in range(len(toks) - 1):
                if int(logits[i].argmax()) == toks[i + 1]: a += 1
                else: break
            bonus = int(logits[a - 1].argmax()); t2 = time.perf_counter(); T["verify"] += t2 - t1
            if os.environ.get("DSV41_SPEC_TRACE"): self.log(f"[spec] pos {handle[0]} toks {toks} argmaxes {[int(logits[i].argmax()) for i in range(len(toks))]} accepted {a} bonus {bonus}")
            rem = n - len(out)
            stop_cnt = None
            if eos_id is not None:
                lim = min(a, rem)
                for idx_t in range(lim):
                    if toks[idx_t] == eos_id:
                        stop_cnt = idx_t + 1
                        break
            if stop_cnt is not None or a >= rem:
                emit_cnt = stop_cnt if stop_cnt is not None else rem
                fed_keep = max(0, emit_cnt - 1)
                self.rollback(handle, fed_keep); t3 = time.perf_counter(); T["rollback"] += t3 - t2
                if fed_keep > 0:
                    self.drafter.append(mh_all, handle[0], fed_keep)
                T["append"] += time.perf_counter() - t3
                for t in toks[:emit_cnt]:
                    out.append(t)
                    if emit: emit(t)
                stats["accepted_drafts"] += max(0, emit_cnt - 1)
                self._unfed_tok = out[-1]
                return out, stats
            self.rollback(handle, a); t3 = time.perf_counter(); T["rollback"] += t3 - t2
            self.drafter.append(mh_all, handle[0], a); T["append"] += time.perf_counter() - t3
            for t in toks[:a]:
                out.append(t)
                if emit: emit(t)
            stats["accepted_drafts"] += a - 1
            cur = bonus
        self._unfed_tok = out[-1] if out else None
        return out[:n], stats

    def _rows_with_images(self, ids, types, images):
        """Embedding rows with each image span overwritten: delimiters by their learned embeddings, IMAGE slots by the
        ViT+aligner features (computed on the mesh, merged here: bytes). types: -1 text, 0 start, 1 image, 2 newline, 3 end."""
        from vision import Vision
        if not hasattr(self, "vision"): self.vision = Vision(self.dev, self.R)
        rows = self.embed[torch.as_tensor(ids, dtype=torch.long)].float(); types = torch.as_tensor(types)
        special = {0: self.R.torch("image_start"), 2: self.R.torch("image_newline"), 3: self.R.torch("image_end")}
        for im in images:
            sl = slice(im["start"], im["start"] + len(im["types"])); t = torch.as_tensor(im["types"]); span = rows[sl]
            for k, v in special.items(): span[t == k] = v
            self.vit_out, emb = self.vision.encode(im["patches"], im["n_vit_h"], im["n_vit_w"]); span[t == 1] = emb; self.image_embeds = emb
            rows[sl] = span
        return rows, types >= 0

    def prefill(self, ids, all_logits=False, pass_size=8192, images=None, token_types=None):
        """Prefill in passes of `pass_size` tokens (a multiple of 128). Each pass streams every used expert once
        (~13 s fixed), so passes should be as large as memory allows; later passes continue from the rings and
        the compressed caches left by earlier ones."""
        assert pass_size % 128 == 0
        spec = getattr(self, "_spec_decoder", None)
        if getattr(self, "_trace", None) is not None:
            self._trace.release()
        elif spec is not None:
            spec.release_mx_moe_trace()
        self.engram_host.hist = []
        if not self.pools and not images and pass_size > 2048:
            pass_size = 2048
        out = []
        need_fmts = {self.store.fmt(L) for L in range(self.n_layers) if self.store.fmt(L) not in self.pools}
        tmp_pools = {f: ExpertPool(self.dev, ttnn.bfloat4_b if f == "bfp4" else ttnn.bfloat8_b, 64) for f in need_fmts}
        try:
            for start in range(0, len(ids), pass_size):
                chunk_ids = ids[start : start + pass_size]; s = len(chunk_ids)
                imask, mh_parts, last = None, [], start + len(chunk_ids) >= len(ids)
                if images:                                        # image spans must sit inside the first pass (as in the reference)
                    assert start == 0 and len(ids) <= pass_size
                    rows, imask = self._rows_with_images(chunk_ids, token_types, images)
                    one = to_dev(self.dev, rows.view(1, 1, s, DIM)); x, pre = ttnn.concat([one] * HC, dim=1), self._pre0(s)
                else:
                    x, pre = self._embed(chunk_ids), self._pre0(s)
                self.shared.reset_prefill()                       # masks and position caches are per pass; KV lives in the layers
                hid = self.engram_host.hash_ids(chunk_ids, start, None if imask is None else (~imask).numpy())
                for L, layer in enumerate(self.layers):
                    if L in self.engram:
                        x = self.engram[L].forward(x, self.engram_host.rows(L, hid[:, (1, 14).index(L)]), None if imask is None else ~imask)
                    self.where = f"prefill pass@{start} L{L} s={s}"
                    self._mh_take(L, x, s, mh_parts) if last else None
                    x_in = x
                    fmt = self.store.fmt(L)
                    pool = self.pools.get(fmt) or tmp_pools.get(fmt)
                    x, pre = layer.prefill(x, pre, self.shared, self.store.get, pool, start_pos=start, image_mask=imask)
                    if s > 1024: ttnn.deallocate(x_in); gc.collect()
                if all_logits or last:
                    out.append(self.head.logits(x, pre, last_only=not all_logits))
                if last: self._seed_drafter(mh_parts, start + max(0, s - 128))
                del x, pre, mh_parts
        finally:
            self.shared.reset_prefill()
            for p in tmp_pools.values():
                p.close()
            tmp_pools.clear()
            self.store.live.clear()
            gc.collect()
        self.pos, self.ids = len(ids), list(ids)
        self._unfed_tok = None
        if getattr(self, "_trace", None) is not None:
            self._trace.retarget()
        return torch.cat(out, 0) if len(out) > 1 else out[0]

    def decode(self, token_id, want_logits=True):
        self._unfed_tok = None
        if self.traced:
            if self._trace is None:
                self._trace = DecodeTrace(self)
            elif self._trace.stale():
                self._trace.retarget()
            return self._trace.step(token_id, want_logits=want_logits)
        if self._trace is not None:
            self._trace.release()
            self._trace = None
        if getattr(self, "_spec_decoder", None) is not None:
            self._spec_decoder.release_mx_moe_trace()
        pos = self.pos; x, pre = self._embed([token_id]), self._pre0(1)
        hid = self.engram_host.hash_ids([token_id], pos)
        ctx = StepCtx(self.dev, pos, self.layers[0].attn.angles, self.layers[2].attn.angles, self.layers[2].attn.nmax, self.layers[20].attn.nmax)
        for L, layer in enumerate(self.layers):
            if L in self.engram:
                x = self.engram[L].forward(x, self.engram_host.rows(L, hid[:, (1, 14).index(L)]))
            self.where = f"decode pos={pos} L{L}"
            x, pre = layer.decode(x, pre, pos, self.shared, self.store.get, ctx, self.pools.get(self.store.fmt(L)), mx=self.mx)
        self.pos = pos + 1; self.ids.append(token_id)
        return self.head.logits(x, pre) if want_logits else None


    # ---- persistent prefix state (s16) --------------------------------------------------------------------
    # What a prefix IS on this engine: 40 window rings [128,512] (5 MB total - so we simply keep them; the
    # report's SWA Bounded Replay exists because THEIR per-session SWA KV is large, ours is not), the four
    # KV-source layers' compressed-KV and index-key caches up to n_c, the ratio-2 compressors' pending pair
    # state, and the token ids (Engram hashing needs the history). Restore is exact: no replay, no approximation.
    def save_state(self, path):
        from mesh import chip
        st = {"pos": self.pos, "ids": list(self.ids), "rings": [chip(l.attn.win)[0, 0].to(torch.bfloat16) for l in self.layers], "src": {}}
        for l in self.layers:
            a = l.attn
            if l.mode == "full":
                n_c = self.pos // a.ratio
                st["src"][l.L] = {"ckv": chip(a.ckv)[0, 0, :n_c].to(torch.bfloat16), "ik": chip(a.ik)[0, 0, :n_c].to(torch.bfloat16),
                                  "st": None if a.st is None else [chip(t)[0, 0].to(torch.bfloat16) for t in a.st]}
        torch.save(st, path)
        return os.path.getsize(path)

    def load_state(self, path):
        from mesh import rep
        spec = getattr(self, "_spec_decoder", None)
        if getattr(self, "_trace", None) is not None:
            self._trace.release()
        elif spec is not None:
            spec.release_mx_moe_trace()
        st = torch.load(path); self.pos, self.ids = st["pos"], list(st["ids"])
        self._unfed_tok = None
        self.engram_host.hist = self.engram_host.token_map[torch.as_tensor(self.ids).numpy()].tolist()
        self.shared.reset_prefill()
        for l, ring in zip(self.layers, st["rings"]):
            l.attn.load_ring(ring.float())
        mr = rep(self.dev)
        for L, d in st["src"].items():
            a = self.layers[L].attn; n_c = d["ckv"].shape[0]
            pad = lambda t, w: torch.cat([t.float(), torch.zeros(a.nmax - n_c, w)], 0).view(1, 1, a.nmax, w)
            ckv_h = ttnn.from_torch(pad(d["ckv"], 512), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mr)
            ik_h = ttnn.from_torch(pad(d["ik"], 128), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mr)
            ttnn.copy_host_to_device_tensor(ckv_h, a.ckv)
            if getattr(a, "ckv_512", None) is not None and a.ckv_512 is not a.ckv:
                c512 = d["ckv"][:512].float() if n_c >= 512 else torch.cat([d["ckv"].float(), torch.zeros(512 - n_c, 512)], 0)
                ckv512_h = ttnn.from_torch(c512.view(1, 1, 512, 512), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mr)
                ttnn.copy_host_to_device_tensor(ckv512_h, a.ckv_512)
            ttnn.copy_host_to_device_tensor(ik_h, a.ik)
            if d["st"] is None:
                a.st = None
            else:
                bk, bs = a.st_bufs()
                for src_t, dst_b in zip(d["st"], (bk, bs)):
                    th = ttnn.from_torch(src_t.float().view(1, 1, 1, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mr)
                    ttnn.copy_host_to_device_tensor(th, dst_b)
                a.st = (bk, bs)
        # Reuse / Reindex layers read the source's caches through `shared`, which the source publishes on its next
        # decode step; nothing else to restore.
        if getattr(self, "_trace", None) is not None:
            self._trace.retarget()
        return self.pos


class DecodeTrace:
    """s18: the device half of every layer's decode step (Layer.decode_a: mHC, attention, mHC, router scores) is
    captured ONCE as a device trace and replayed every token; the expert half (Layer.decode_b) stays eager on
    whichever pool slots hold the six experts. What makes a trace legal here: every per-token input lands at a
    fixed address (StepCtx.update, the Engram rows buffer, the X/PRE stream buffers), every piece of layer state
    is updated in place (rings, compressed caches, pair state, the published selection mask), no op depends on
    the position (Shared.uniform), and every trace writes its results into buffers allocated BEFORE any capture.

    TRAP (cost a morning): tt-metal warns "allocating device buffers is unsafe due to the existence of an active
    trace" and means it. Anything allocated after a capture (a later trace's kept outputs, an op's lazily created
    persistent state such as a reshape mapping tensor on a graph's first eager run) can land where that trace's
    freed intermediates live; the next replay overwrites it and the next EAGER op that reads it hangs the device.
    So: two eager tokens first (every graph variant runs, both pair parities, every persistent thing exists),
    then ALL traces are captured in one go, outputs copied into pre-allocated buffers, and from then on nothing
    new is allocated for the life of the traces. Any prefill/load_state replaces state tensors -> stale()."""
    WARM = 2

    def __init__(self, m: "Model"):
        self.m, dev = m, m.dev
        if m.drafter is not None and not getattr(m, "_spec_warmed", False):
            m._spec_warmed = True
            from dspark import BLOCK
            m.spec_warm(BLOCK)
        self.x_in, self.pre_in = to_dev(dev, torch.zeros(1, HC, 1, DIM)), to_dev(dev, torch.zeros(1, HC, 1, 1))
        self.embed_rm_in = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, DIM]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        self._rep = ttnn.ReplicateTensorToMesh(dev)
        self._embed_host = ttnn.from_torch(
            torch.zeros(1, 1, 1, DIM, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep
        )
        ttnn.copy_host_to_device_tensor(self._embed_host, self.embed_rm_in)
        hb = self._embed_host.host_buffer()
        self._embed_views = []
        for c in range(8):
            v = torch.from_dlpack(hb.get_shard(ttnn.MeshCoordinate(0, c))).view(torch.bfloat16).view(DIM)
            if not any(v.data_ptr() == u.data_ptr() for u in self._embed_views):
                self._embed_views.append(v)
        self.ctx = StepCtx(dev, m.pos, m.layers[0].attn.angles, m.layers[2].attn.angles, m.layers[2].attn.nmax, m.layers[20].attn.nmax)
        for L in m.engram:
            m.engram[L].put_rows(torch.zeros(1, m.engram[L].wkv.shape[2]))
        import csa as _csa
        for l in m.layers:
            if l.mode == "full":
                r = l.attn.ratio
                if l.attn.nmax <= 1024 or not _csa.ATTN_SELECT:
                    if r not in m.shared.mask_bufs:
                        m.shared.mask_bufs[r] = to_dev(dev, torch.zeros(1, 1, 1, l.attn.nmax))
                if _csa.ATTN_SELECT and l.attn.nmax > 1024 and l.attn.nmax <= 65536:
                    if r not in m.shared.ckv_sel_bufs:
                        m.shared.ckv_sel_bufs[r] = to_dev(dev, torch.zeros(1, 1, 512, 512))
        m.shared.uniform = True
        m.shared.fast_short = True
        # one output buffer set per layer, allocated now (before any capture)
        z = lambda *shp, dt=ttnn.bfloat16: to_dev(dev, torch.zeros(*shp), dtype=dt)
        comb_shp = (1, 1, HC, HC) if (m.sink_op is not None and hasattr(m.sink_op, "mixes_1")) else (1, HC, 1, HC)
        self.bufs = [{"h": z(1, 1, 1, DIM), "sc": z(1, m.router_ks(), 1, 384, dt=ttnn.float32), "x": z(1, HC, 1, DIM),
                      "f_pre": z(1, HC, 1, 1), "f_post": z(1, HC, 1, 1), "f_comb": z(*comb_shp)} for _ in m.layers]
        for L in m.spark_targets:                                   # DSpark reads these layers' inputs (mean over hc)
            self.bufs[L]["mh"] = z(1, 1, 1, DIM)
        self.wts = z(1, 1, 1, 6 * 288)                              # this layer's six routing weights expanded across 288 cols/chip (populated by SlotCatOp)
        self.slot_cat = m.slot_cat
        self.sig = self._sig()
        self.n_warm, self.tid = 0, {}
        self._saved_drafter_traced = None
        self._lg_rm = None
        self.n_eager = self.n_capture = self.n_replay = 0
        self.trace_layers = set(range(len(m.layers)))            # dev knob: layers outside this set run decode_a eagerly
        self.fasthost = os.environ.get("MK_FASTHOST", "0") == "1"  # ctx for the next token written during this token's tail
        self.sh_buf = None                                        # MK_SHARED_EARLY: the shared expert's early output
        if m.glue is not None and os.environ.get("MK_SHARED_EARLY", "0") == "1":
            self.sh_buf = z(1, 1, 1, DIM) if m.mx is not None else z(1, 1, 1, m.layers[0].moe.sh_w13.shape[3])
        self._warmed_sigs = set()
        can_trace_head = (m.glue is not None and m.glue.ns) or (m.sink_op is not None and hasattr(m.sink_op, "pre_ms"))
        if can_trace_head:
            from rope_cache_op import untilize_head_1
            if m.glue is not None and m.glue.ns:
                h_hd_w = m.glue.pre_norm(self.x_in, self.pre_in, m.head.norm, m.glue.h_head)[0]
            else:
                h_hd_w = rms_norm(m.sink_op.pre_ms(self.x_in, self.pre_in)[0], m.head.norm)
            lg_w = mm(h_hd_w, m.head.head)
            self._lg_rm = untilize_head_1(dev, lg_w)
            ttnn.deallocate(lg_w)
            if not (m.glue is not None and m.glue.ns):
                ttnn.deallocate(h_hd_w)
            del h_hd_w, lg_w
            ttnn.synchronize_device(dev)
        self._defer_drafter_trace()

    def _defer_drafter_trace(self):
        dr = getattr(self.m, "drafter", None)
        if dr is not None and self._saved_drafter_traced is None and bool(getattr(dr, "traced", False)):
            self._saved_drafter_traced = True
            dr.traced = False

    def _restore_drafter_trace(self):
        if self._saved_drafter_traced is not None:
            dr = getattr(self.m, "drafter", None)
            if dr is not None:
                dr.traced = self._saved_drafter_traced
            self._saved_drafter_traced = None

    def _state_ids_sig(self):
        m = self.m
        return (
            (id(m.shared),)
            + tuple(id(l.attn.win) for l in m.layers)
            + tuple((id(l.attn.ckv), id(l.attn.ckv_512), id(l.attn.ik)) for l in m.layers if l.mode == "full")
        )

    def retarget(self):
        """Release trace IDs without reallocating persistent buffers; re-warm only if entering an unwarmed pos bucket."""
        m = self.m
        if self._state_ids_sig() != self.sig[:1] + self.sig[3:]:
            self._warmed_sigs.clear()
        self.release()
        m.shared.uniform = True
        m.shared.fast_short = True
        self._ctx_ready = None
        if getattr(self, "ctx", None) is not None:
            self.ctx.pos = None
        new_sig = self._sig()
        self.sig = new_sig
        self.n_warm = self.WARM if new_sig in self._warmed_sigs else 0
        self._defer_drafter_trace()

    def _sig(self):
        m = self.m
        return (
            (id(m.shared), (m.pos + 1) > 512, (m.pos + 1) > 1024)
            + tuple(id(l.attn.win) for l in m.layers)
            + tuple((id(l.attn.ckv), id(l.attn.ckv_512), id(l.attn.ik)) for l in m.layers if l.mode == "full")
        )

    def stale(self):
        return self._sig() != self.sig

    def release(self):
        for tid in self.tid.values():
            ttnn.release_trace(self.m.dev, tid)
        self.tid = {}
        self._ctx_ready = None
        self._restore_drafter_trace()
        if getattr(self.m, "mx", None) is not None and hasattr(self.m.mx, "release_verify_traces"):
            self.m.mx.release_verify_traces()
        if getattr(self.m, "_spec_decoder", None) is not None:
            self.m._spec_decoder.release_mx_moe_trace()
        if getattr(self.m, "drafter", None) is not None and hasattr(self.m.drafter, "release_traces"):
            self.m.drafter.release_traces()

    def _key(self, L, pos):
        l = self.m.layers[L]
        return (L, pos % 2 if (l.mode == "full" and l.ratio == 2) else 0)

    def _run(self, L, pos):
        m = self.m
        if L == 0:
            from rope_cache_op import tilize_row0_1
            tilize_row0_1(self.embed_rm_in, self.x_in, pre_dst=self.pre_in)
        x = m.engram[L].forward(self.x_in, m.engram[L].rows1) if L in m.engram else self.x_in
        if m.glue is not None:                                     # MK_GLUE: outputs land in bufs / pre_in directly
            layer, out = m.layers[L], {}
            if L in m.spark_targets: out["mh"] = ttnn.mean(x, dim=1, keepdim=True)
            attn = (lambda h: layer.attn.decode_window(h, pos, self.ctx)) if layer.mode is None else (lambda h: layer.attn.decode(h, pos, m.shared, self.ctx))
            m.glue.layer_a(layer, x, self.pre_in, attn, self.bufs[L]["h"], self.bufs[L]["sc"], self.pre_in, have_pre=self._xl(L - 1))
            return out
        defer = m.sink_op is not None and hasattr(m.sink_op, "post_pre_ms")
        return m.layers[L].decode_a(x, self.pre_in, pos, m.shared, self.ctx, want_mh=L in m.spark_targets, defer_ffn_mix=defer)

    def _capture_all(self, pos):
        """Every layer, both pair parities where they matter, in layer order (consumers read what sources publish
        through `shared` at capture time, exactly as in eager order). Nothing executes here."""
        m, dev = self.m, self.m.dev
        spec = getattr(m, "_spec_decoder", None)
        if (
            (spec is not None and (getattr(spec, "_va_tids", None) or getattr(spec, "_vpost_tid", None)))
            or (getattr(m, "drafter", None) is not None and getattr(m.drafter, "_draft_tid", None) is not None)
        ):
            self.release()
        self._warmed_sigs.add(self.sig)
        if spec is not None:
            spec.capture_mx_moe_trace()
        elif os.environ.get("MK_VERIFY_TRACE", "0") == "1" and getattr(m, "mx", None) is not None and hasattr(m.mx, "capture_verify_traces"):
            m.mx.capture_verify_traces()
        can_trace_head = (m.glue is not None and m.glue.ns) or (m.sink_op is not None and hasattr(m.sink_op, "pre_ms"))
        if can_trace_head and self._lg_rm is None:
            from rope_cache_op import untilize_head_1
            if m.glue is not None and m.glue.ns:
                h_hd_w = m.glue.pre_norm(self.x_in, self.pre_in, m.head.norm, m.glue.h_head)[0]
            else:
                h_hd_w = rms_norm(m.sink_op.pre_ms(self.x_in, self.pre_in)[0], m.head.norm)
            lg_w = mm(h_hd_w, m.head.head)
            self._lg_rm = untilize_head_1(dev, lg_w)
            ttnn.deallocate(lg_w)
            if not (m.glue is not None and m.glue.ns):
                ttnn.deallocate(h_hd_w)
            del h_hd_w, lg_w
            ttnn.synchronize_device(dev)
        for L in range(len(m.layers)):
            if L not in self.trace_layers: continue
            for p in ((pos, pos + 1) if self._key(L, pos) != self._key(L, pos + 1) else (pos,)):
                key = self._key(L, p)
                tid = ttnn.begin_trace_capture(dev, cq_id=0)
                a = self._run(L, p)
                for k, t in a.items():
                    ttnn.copy(t, self.bufs[L][k])
                if m.tap is not None:
                    m.tap.run(self.bufs[L]["sc"])
                self._shared_early(L)
                ttnn.end_trace_capture(dev, tid, cq_id=0)
                del a                                              # trace intermediates: free, never referenced again
                self.tid[key] = tid; self.n_capture += 1
            # the expert half: six FIXED slot tensors (the layer format's Slots) that the eager step fills by D2D copy
            if m.mx is None:
                self.slot_cat.update_ctrl(m.slots[m.store.fmt(L)].s, torch.zeros(6))
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            self._run_b(L)
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            self.tid[("B", L)] = tid; self.n_capture += 1
        if can_trace_head:
            from rope_cache_op import untilize_head_1
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            if m.glue is not None and m.glue.ns:
                h_hd = m.glue.pre_norm(self.x_in, self.pre_in, m.head.norm, m.glue.h_head)[0]
                lg_hd = mm(h_hd, m.head.head)
            else:
                h_hd = rms_norm(m.sink_op.pre_ms(self.x_in, self.pre_in)[0], m.head.norm)
                lg_hd = mm(h_hd, m.head.head)
                ttnn.deallocate(h_hd)
            self._lg_rm = untilize_head_1(dev, lg_hd)
            ttnn.deallocate(lg_hd)
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            del h_hd, lg_hd
            self.tid["head"] = tid; self.n_capture += 1
        self._restore_drafter_trace()
        if getattr(m, "_spec_decoder", None) is not None:
            m._spec_decoder.capture_mx_moe_trace()

    def _shared_early(self, L):
        """MK_SHARED_EARLY (glue path): the routing-independent shared-expert work of layer L at the end of its A half,
        after the router scores went out: the device runs it while the host picks the six experts, instead of idling.
        Slot path: gate/up of the shared expert (one matmul); MX path: the whole shared-expert partial."""
        m = self.m
        if m.glue is None or self.sh_buf is None:
            return
        layer, h = m.layers[L], self.bufs[L]["h"]
        if m.mx is not None:
            ttnn.copy(layer.moe.shared(h), self.sh_buf)
        else:
            mm(h, layer.moe.sh_w13, optional_output_tensor=self.sh_buf)

    def _xl(self, L):
        """MK_GLUE_XL: layer L's B half ends with the mHC pre of layer L+1 (none before layer 0, after the last layer,
        or before an Engram layer, whose input is changed between the layers)."""
        m = self.m
        return m.glue is not None and m.glue.xl and 0 <= L and L + 1 < len(m.layers) and (L + 1) not in m.engram

    def _run_b(self, L):
        """Experts on the concatenated 6-expert buffers + mHC post, writing the next layer's stream buffers in place."""
        m, layer, b = self.m, self.m.layers[L], self.bufs[L]
        fmt = m.store.fmt(L)
        if m.glue is not None:                                     # MK_GLUE: the FFN mix was made in the A half
            if m.mx is not None:
                h = m.mx.moe(b["h"], self.sh_buf if self.sh_buf is not None else layer.moe.shared(b["h"]), L)
            elif self.sh_buf is not None:                          # MoE.decode's cat path with the early shared gate/up
                from attn import all_reduce_sum
                cat = m.slots[fmt].cat
                self.slot_cat.run_from_ctrl(fmt, cat)
                g, u = mm(b["h"], cat["w1"]), mm(b["h"], cat["w3"])
                h_routed, h_sh = self.slot_cat.swiglu_from_ctrl(g, u, self.sh_buf)
                h = all_reduce_sum(ttnn.add(mm(h_sh, layer.moe.w["sh_w2"]), mm(h_routed, cat["w2"])))
            else:
                self.slot_cat.run_from_ctrl(fmt, m.slots[fmt].cat)
                h = layer.moe.decode(b["h"], None, None, cat=m.slots[fmt].cat, slot_cat=self.slot_cat)
            if self._xl(L) and m.glue.pt:                           # ... + its attention projection and mix (MK_GLUE_PROJ)
                nxt = m.layers[L + 1]
                m.glue.post_pre_norm_pt(h, m.sink_op.x_mid, m.glue.f_mix[1], m.glue.f_mix[2], self.pre_in, nxt.w["attn_norm"],
                                        m.glue.h_attn, nxt.hc_attn, m.glue.a_mix, x_out=self.x_in)
            elif self._xl(L) and m.glue.ns:                         # ... and its attention rms_norm (MK_GLUE_NS)
                m.glue.post_pre_norm(h, m.sink_op.x_mid, m.glue.f_mix[1], m.glue.f_mix[2], self.pre_in,
                                     m.layers[L + 1].w["attn_norm"], m.glue.h_attn, x_out=self.x_in)
            elif self._xl(L):                                       # MK_GLUE_XL: next layer's pre (+partials) here
                m.glue.post_pre(h, m.sink_op.x_mid, m.glue.f_mix[1], m.glue.f_mix[2], self.pre_in, x_out=self.x_in)
            else:
                m.sink_op.post_only(h, m.sink_op.x_mid, m.glue.f_mix[1], m.glue.f_mix[2], x_out=self.x_in)
            return
        if m.mx is not None:
            h = m.mx.moe(b["h"], layer.moe.shared(b["h"]), L)           # L: MK_MX_PF sends layer L+1 predictions
            f_pre, f_post, f_comb = layer.hc_ffn.mixes(m.sink_op.x_mid, ms=m.sink_op.ms_buf)
            m.sink_op.post_only(h, m.sink_op.x_mid, f_post, f_comb, x_out=self.x_in)
            ttnn.copy(f_pre, self.pre_in)
        elif m.sink_op is not None and hasattr(m.sink_op, "post_only"):
            self.slot_cat.run_from_ctrl(fmt, m.slots[fmt].cat)
            h = layer.moe.decode(b["h"], None, None, cat=m.slots[fmt].cat, slot_cat=self.slot_cat)
            f_pre, f_post, f_comb = layer.hc_ffn.mixes(m.sink_op.x_mid, ms=m.sink_op.ms_buf)
            m.sink_op.post_only(h, m.sink_op.x_mid, f_post, f_comb, x_out=self.x_in)
            ttnn.copy(f_pre, self.pre_in)
        else:
            self.slot_cat.run_from_ctrl(fmt, m.slots[fmt].cat, self.wts)
            h = layer.moe.decode(b["h"], None, None, cat=m.slots[fmt].cat, wts_dev=self.wts)
            ttnn.copy(MHC.post(h, b["x"], b["f_post"], b["f_comb"]), self.x_in)
            ttnn.copy(b["f_pre"], self.pre_in)

    def _b(self, L):
        m, dev, key = self.m, self.m.dev, ("B", L)
        if key in self.tid:
            ttnn.execute_trace(dev, self.tid[key], cq_id=0, blocking=False); self.n_replay += 1
        else:
            self.n_eager += 1; self._run_b(L)

    def _a(self, L, pos):
        m, dev, key = self.m, self.m.dev, self._key(L, pos)
        if key in self.tid:
            ttnn.execute_trace(dev, self.tid[key], cq_id=0, blocking=False); self.n_replay += 1
            return self.bufs[L]
        self.n_eager += 1
        a = self._run(L, pos)
        for k, t in a.items():                                     # same buffers either way: decode_b never sees a difference
            ttnn.copy(t, self.bufs[L][k])
        if m.tap is not None:
            m.tap.run(self.bufs[L]["sc"])
        self._shared_early(L)
        return self.bufs[L]

    def step(self, token_id, want_logits=True):
        m, dev, pos = self.m, self.m.dev, self.m.pos
        if not self.tid and self.n_warm >= self.WARM:
            self._capture_all(pos)
        tm = getattr(m, "dt_timing", None)                       # dev: host-side wall split, perf_counter only (no syncs)
        c = time.perf_counter
        t_0 = c()
        if getattr(self, "_ctx_ready", None) != pos:             # MK_FASTHOST writes it during the previous token's tail
            self.ctx.update(pos)
        self._ctx_ready = None
        t_ctx = c()
        row = m.embed[token_id]
        for v in self._embed_views:
            v.copy_(row)
        ttnn.copy_host_to_device_tensor(self._embed_host, self.embed_rm_in)
        def engram_rows():
            hid = m.engram_host.hash_ids([token_id], pos)
            for L in m.engram:
                m.engram[L].put_rows(m.engram_host.rows(L, hid[:, (1, 14).index(L)]))
        late_engram = self.fasthost and self.tid and m.engram and min(m.engram) > 0
        if not late_engram:
            engram_rows()
        for l in m.layers:
            if l.mode == "full" and l.ratio == 2:
                l.attn.adopt_state()
        prof = getattr(self, "prof", None)                       # dev: per-component device time (syncs added)
        t_pre = c()
        for L, layer in enumerate(m.layers):
            m.where = f"decode(traced) pos={pos} L{L}"
            if prof is not None: ttnn.synchronize_device(dev); t0 = time.perf_counter()
            a = self._a(L, pos)
            if late_engram and L == 0:                           # MK_FASTHOST: Engram hashing + row uploads while the
                engram_rows()                                    # device runs layer 0 (first reader: layer 1's A trace)
            if prof is not None: ttnn.synchronize_device(dev); t1 = time.perf_counter(); prof["a"] += t1 - t0
            if m.mx is not None and m.mx.pf is not None and m.mx.pf.sync:   # MK_MX_PF_SYNC: next-layer expert prefetch on cq 1 while the
                m.mx.pf.step()                                                # device runs this layer's attention half
            if tm is not None: u0 = c()
            idx, wt, _ = layer.moe.pick(a["sc"]) if m.tap is None else layer.moe.pick_scores(m.tap.read())
            if tm is not None: u1 = c(); tm["read+pick (waits on device)"] = tm.get("read+pick (waits on device)", 0.0) + u1 - u0
            if prof is not None: t2 = time.perf_counter(); prof["pick"] += t2 - t1
            if m.mx is not None:
                m.mx.route(L, idx[0], wt[0])
                if tm is not None: u2 = c(); tm["mx route"] = tm.get("mx route", 0.0) + u2 - u1
                if prof is not None: ttnn.synchronize_device(dev); t3 = time.perf_counter(); prof["mx route"] += t3 - t2
                self._b(L)
                if tm is not None: tm["enqueue B"] = tm.get("enqueue B", 0.0) + c() - u2
                if prof is not None: ttnn.synchronize_device(dev); prof["experts+post (B)"] += time.perf_counter() - t3
                continue
            fmt = m.store.fmt(L); pool, slot_obj = m.pools.get(fmt), m.slots[fmt]
            keys = [(L, int(e)) for e in idx[0]]
            if pool is not None:
                slots = pool.ensure(keys, m.store.get)
                if prof is not None: ttnn.synchronize_device(dev); t3 = time.perf_counter(); prof["ensure"] += t3 - t2
            else:
                for k in range(6):
                    layer.moe.stream(k, m.store.get(*keys[k]))
                slots = slot_obj.s
                if prof is not None: ttnn.synchronize_device(dev); t3 = time.perf_counter(); prof["ensure"] += t3 - t2
            if tm is not None: u2 = c(); tm["ensure"] = tm.get("ensure", 0.0) + u2 - u1
            self.slot_cat.update_ctrl(slots, wt[0])
            if prof is not None: ttnn.synchronize_device(dev); t4 = time.perf_counter(); prof["slot copies+wts"] += t4 - t3
            if tm is not None: u3 = c(); tm["ctrl"] = tm.get("ctrl", 0.0) + u3 - u2
            self._b(L)
            if prof is not None: ttnn.synchronize_device(dev); prof["experts+post (B)"] += time.perf_counter() - t4
            if tm is not None: tm["enqueue B"] = tm.get("enqueue B", 0.0) + c() - u3
        for l in m.layers:                         # Python-side view of the pair state a replay leaves behind
            if l.mode == "full" and l.ratio == 2:
                l.attn.st = l.attn.st_bufs() if pos % 2 == 0 else None
        m.pos = pos + 1; m.ids.append(token_id); self.n_warm += 1
        t_layers = c()
        if self.fasthost and self.tid:        # next token's position tensors now: the host work overlaps B(39) + the head on
            self.ctx.update(pos + 1)          # the device, and the writes queue behind every trace that reads this position
            self._ctx_ready = pos + 1
        if want_logits:
            if "head" in self.tid and self._lg_rm is not None:
                ttnn.execute_trace(dev, self.tid["head"], cq_id=0, blocking=False); self.n_replay += 1
                parts = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(ttnn.from_device(self._lg_rm))]
                out = torch.cat(parts, dim=-1)[0, 0]
            else:
                out = m.head.logits(self.x_in, self.pre_in)
        else:
            out = None
        if tm is not None:
            t_end = c()
            for k, v in (("ctx", t_ctx - t_0), ("embed+engram+adopt", t_pre - t_ctx), ("layers", t_layers - t_pre),
                         ("ctx next + head (waits on device)", t_end - t_layers), ("TOTAL", t_end - t_0)):
                tm[k] = tm.get(k, 0.0) + v
            tm["n"] = tm.get("n", 0) + 1
        return out

    def dram_gb(self):
        try: return ttnn.get_memory_view(self.m.dev, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank * 12 / 1e9
        except Exception: return float("nan")
