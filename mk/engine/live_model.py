"""Live 40-layer DeepSeek-V4.1-Flash execution helper on the 1x8 Wormhole B0 mesh.
Used by decode_cards.py (E0 live 40-layer greedy continuation) and serve_loop.py (live on-card token generation)."""
import glob
import os
import sys
import time


def _ensure_paths():
    default_dsv = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "dsv41",
    )
    dsv_root = os.environ.get("DSV41_ROOT", default_dsv)
    if not os.path.isdir(dsv_root):
        dsv_root = default_dsv
    os.environ["DSV41_ROOT"] = dsv_root
    for sub in ("tt", "", "ref"):
        p = os.path.join(dsv_root, sub) if sub else dsv_root
        if p not in sys.path:
            sys.path.insert(0, p)
    return dsv_root


def get_tokenizer():
    from transformers import AutoTokenizer
    snap_glob = os.environ.get(
        "DSV41_SNAP",
        os.path.expanduser("~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*"),
    )
    matches = sorted(glob.glob(os.path.expanduser(snap_glob)))
    if not matches:
        matches = sorted(glob.glob("/host_home/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/*"))
    return AutoTokenizer.from_pretrained(matches[-1])


class Live40LEngine:
    """Wraps the 40-layer DeepSeek-V4.1-Flash Model on the 1x8 Wormhole mesh (supporting C++ Persistent DMK via MK_DMK=1 or DSpark speculative fast path)."""

    def __init__(
        self,
        max_ctx=1024,
        trace_region_mb=64,
        pool_bfp8=None,
        pool_bfp4=None,
        traced=True,
        use_dspark=None,
        use_dmk=None,
    ):
        _ensure_paths()
        mk_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        repo_root = os.path.dirname(mk_root)
        for p in (repo_root, mk_root, os.path.join(mk_root, "engine"), os.path.join(mk_root, "engine", "decode")):
            if p not in sys.path:
                sys.path.insert(0, p)

        if use_dmk is None:
            use_dmk = os.environ.get("MK_DMK", "0") == "1"
        self.use_dmk = bool(use_dmk)

        t0 = time.perf_counter()
        pin = os.environ.get("MK_PIN_CPUS", "")
        if pin:                  # MK_PIN_CPUS: keep this process and the runtime threads it spawns on one L3 (CCD) group
            cpus = set()
            for part in pin.split(","):
                lo, _, hi = part.partition("-")
                cpus.update(range(int(lo), int(hi or lo) + 1))
            os.sched_setaffinity(0, cpus)
            self.pinned = sorted(os.sched_getaffinity(0))
        else:
            self.pinned = None
        import mesh as _mesh
        _mesh.PINNED = self.pinned               # unit probe (mk/regress/units.json pin)

        if self.use_dmk:
            from dmk_runner import DMKPersistentRunner

            self._close_mesh = None
            self.use_dspark = False
            self.dev = None
            self.model = None
            self.native_max_ctx = 1048576
            self.max_ctx = max(int(max_ctx), self.native_max_ctx) if int(max_ctx) >= 36864 else int(max_ctx)
            init_cap = int(os.environ.get("MK_DMK_INIT_KV_SEQ", "36864"))
            init_seq = min(int(max_ctx), max(128, ((init_cap + 127) // 128) * 128))
            self.dmk = DMKPersistentRunner.open_standalone(max_seq=init_seq)
            self.dmk.start()
            self.tok = get_tokenizer()
            self._dmk_ids: list[int] = []
            self._last_tok = 0
            self._unfed_tok = None
            self._last_logits = None
            self.load_s = time.perf_counter() - t0
            return

        from mesh import open_mesh, close_mesh
        from model import Model
        self.dmk = None
        self._close_mesh = close_mesh
        if use_dspark is None:
            use_dspark = os.environ.get("MK_DSPARK", "0") == "1"
        self.use_dspark = bool(use_dspark)
        if pool_bfp8 is None:
            pool_bfp8 = int(os.environ.get("MK_POOL8", 935 if self.use_dspark else 950))
        if pool_bfp4 is None:
            pool_bfp4 = int(os.environ.get("MK_POOL4", 1020 if self.use_dspark else 1500))
        self.dev = open_mesh(trace_region_mb=trace_region_mb)
        self.model = Model(
            self.dev,
            max_ctx=max_ctx,
            pool_slots={"bfp8": pool_bfp8, "bfp4": pool_bfp4},
        )
        self.model.traced = traced
        if self.use_dspark:
            self.model.enable_dspark()
        self.tok = get_tokenizer()
        self._last_tok = 0
        self._unfed_tok = None
        self._last_logits = None
        if traced:
            # Seed persistent state buffers (ckv, ik, win, shared) and capture DecodeTrace at startup
            _ = self.model.prefill([0, 0], pass_size=128)
            k_warm = int(os.environ.get("MK_DSPARK_K", 1))
            warm_ks = tuple(int(x) for x in os.environ.get("MK_DSPARK_WARM_KS", str(k_warm)).split(",") if x.strip())
            if self.use_dspark:
                for kw in warm_ks:
                    self.model.spec_warm(kw)
            _ = self.model.decode(0, want_logits=False)
            if self.use_dspark:
                for kw in warm_ks:
                    self.model.spec_warm(kw)
            for _ in range(2):
                _ = self.model.decode(0, want_logits=False)
            if self.use_dspark:
                if getattr(self.model, "drafter", None) is not None and hasattr(self.model.drafter, "capture_traces"):
                    self.model.drafter.capture_traces()
                if getattr(self.model, "_spec_decoder", None) is not None and hasattr(self.model._spec_decoder, "capture_mx_moe_trace"):
                    self.model._spec_decoder.capture_mx_moe_trace()
            self._reset_state_keep_trace(0)
            for t in (int(self.tok.bos_token_id or 0), 128803):
                _ = self.model.decode(t, want_logits=False)
                self._append_drafter_last()
        self.load_s = time.perf_counter() - t0

    def _append_drafter_last(self):
        if getattr(self.model, "drafter", None) is not None and getattr(self.model, "_trace", None) is not None:
            self.model.drafter.append_trace_mh(
                [self.model._trace.bufs[L]["mh"] for L in self.model.spark_targets],
                self.model.pos - 1,
            )

    def enable_dspark(self):
        if getattr(self.model, "drafter", None) is None:
            if getattr(self.model, "_trace", None) is not None:
                try:
                    self.model._trace.release()
                except Exception:
                    pass
                self.model._trace = None
            self.model.enable_dspark()
            self.use_dspark = True

    def _reset_state_keep_trace(self, pos: int = 0):
        self.model.pos = int(pos)
        self.model.ids = self.model.ids[:pos] if pos > 0 else []
        self.model.engram_host.hist = self.model.engram_host.hist[:pos] if pos > 0 else []
        self._unfed_tok = None
        if getattr(self.model, "_trace", None) is not None:
            self.model._trace._ctx_ready = None
        for l in self.model.layers:
            if l.mode == "full" and l.ratio == 2:
                l.attn.st = None

    def prefill_or_extend(self, ids: list[int], reset: bool = True) -> tuple[int, float, float]:
        t0 = time.perf_counter()
        prompt_ids = [int(x) for x in ids]
        bos_id = int(self.tok.bos_token_id or 0)
        if self.use_dmk:
            want_lg = os.environ.get("MK_DMK_LOGITS", "0") == "1"
            if not reset and len(self._dmk_ids) > 0:
                prev_pos = len(self._dmk_ids) + (1 if self._unfed_tok is not None else 0)
                extend_ids = ([int(self._unfed_tok)] + prompt_ids) if self._unfed_tok is not None else prompt_ids
                self._unfed_tok = None
                if not extend_ids:
                    return int(self._last_tok), time.perf_counter() - t0, 1.0
                start_pos = len(self._dmk_ids)
                req_seq = start_pos + len(extend_ids)
                if req_seq > self.native_max_ctx:
                    raise ValueError(f"Sequence length {req_seq} exceeds max_ctx={self.native_max_ctx}")
                self.dmk.ensure_kv(req_seq, preserve_seq_len=start_pos, max_ctx=self.native_max_ctx)
                nxt, _, lg_np, _ = self.dmk.prefill_walk(extend_ids, start_pos=start_pos, want_logits=want_lg)
                self._dmk_ids.extend(extend_ids)
                hit = prev_pos / max(1, prev_pos + len(prompt_ids))
            else:
                if not prompt_ids or prompt_ids[0] != bos_id:
                    prompt_ids = [bos_id] + prompt_ids
                if len(prompt_ids) > self.native_max_ctx:
                    raise ValueError(f"Prompt length {len(prompt_ids)} exceeds max_ctx={self.native_max_ctx}")
                common = 0
                if len(self._dmk_ids) <= 128:
                    max_c = min(len(self._dmk_ids), max(0, len(prompt_ids) - 1))
                    while common < max_c and self._dmk_ids[common] == prompt_ids[common]:
                        common += 1
                    common = (common // 2) * 2
                self.dmk.ensure_kv(len(prompt_ids), preserve_seq_len=common, max_ctx=self.native_max_ctx)
                if common == 0:
                    self.dmk.engram_hasher.reset()
                else:
                    self.dmk.engram_hasher.seed_prompt(prompt_ids[:common], start_pos=0)
                rem = prompt_ids[common:]
                nxt, _, lg_np, _ = self.dmk.prefill_walk(rem, start_pos=common, want_logits=want_lg)
                self._dmk_ids = list(prompt_ids)
                hit = common / max(1, len(prompt_ids))
            self._last_tok = int(nxt)
            self._unfed_tok = int(nxt)
            self._last_logits = lg_np.reshape(1, -1) if lg_np is not None else None
            return int(nxt), time.perf_counter() - t0, float(hit)
        if not reset and getattr(self.model, "pos", 0) > 0:
            prev_pos = int(self.model.pos) + (1 if self._unfed_tok is not None else 0)
            extend_ids = ([int(self._unfed_tok)] + prompt_ids) if self._unfed_tok is not None else prompt_ids
            self._unfed_tok = None
            if not extend_ids:
                return int(self._last_tok), time.perf_counter() - t0, 1.0
            lg = None
            for idx, t in enumerate(extend_ids):
                lg = self.model.decode(int(t), want_logits=(idx == len(extend_ids) - 1))
                self._append_drafter_last()
            hit = prev_pos / max(1, prev_pos + len(prompt_ids))
        elif (
            getattr(self.model, "_trace", None) is not None
            and not self.model._trace.stale()
            and len(prompt_ids) <= 126
        ):
            if not prompt_ids or prompt_ids[0] != bos_id:
                prompt_ids = [bos_id] + prompt_ids
            common = 0
            if len(self.model.ids) <= 128:
                max_c = min(len(self.model.ids), max(0, len(prompt_ids) - 1))
                while common < max_c and self.model.ids[common] == prompt_ids[common]:
                    common += 1
                common = (common // 2) * 2
            self._reset_state_keep_trace(common)
            lg = None
            rem = prompt_ids[common:]
            for idx, t in enumerate(rem):
                lg = self.model.decode(int(t), want_logits=(idx == len(rem) - 1))
                self._append_drafter_last()
            hit = common / max(1, len(prompt_ids))
        else:
            if len(prompt_ids) < 2 or prompt_ids[0] != bos_id:
                prompt_ids = [bos_id] + prompt_ids
            if getattr(self.model, "_trace", None) is not None:
                try:
                    self.model._trace.release()
                except Exception:
                    pass
                self.model._trace = None
            self.model.pos = 0
            self.model.ids = []
            self.model.engram_host.hist = []
            self.model.shared = type(self.model.shared)()
            if hasattr(self.model, "prefill_ced") and getattr(self.model, "n_layers", 0) == 40:
                lg = self.model.prefill_ced(prompt_ids)
            else:
                lg = self.model.prefill(prompt_ids)
            hit = 0.0
        nxt = int(lg[-1].argmax())
        self._last_tok = nxt
        self._unfed_tok = nxt
        self._last_logits = lg
        return nxt, time.perf_counter() - t0, float(hit)

    def step_decode_launch(self, tok=None):
        """Launch one non-blocking DMK decode step and return its pending token handle."""
        if not self.use_dmk:
            return (False, tok)
        pos = len(self._dmk_ids)
        if pos + 1 > self.native_max_ctx:
            raise ValueError(f"Decode position {pos + 1} exceeds max_ctx={self.native_max_ctx}")
        if pos + 1 > int(self.dmk.store.max_seq):
            self.dmk.ensure_kv(pos + 1, preserve_seq_len=pos, max_ctx=self.native_max_ctx)
        feed_tok = int(self._last_tok if tok is None else tok)
        want_lg = (tok is not None) or (os.environ.get("MK_DMK_LOGITS", "0") == "1")
        pending = self.dmk.step_launch(feed_tok, pos, want_logits=want_lg)
        self._dmk_ids.append(feed_tok)
        return (True, pending)

    def step_decode_await(self, pending) -> int:
        """Complete a launched decode step and return the predicted token id."""
        is_dmk, handle = pending
        if not is_dmk:
            return self.step_decode(handle)
        nxt, _, lg_np, _ = self.dmk.step_await(handle)
        self._last_tok = int(nxt)
        self._unfed_tok = int(nxt)
        self._last_logits = lg_np.reshape(1, -1) if lg_np is not None else None
        return int(nxt)

    def step_decode(self, tok=None) -> int:
        """tok: feed this token instead of the previous argmax (teacher forcing, used by mk/regress/gate_tokens.py)."""
        if self.use_dmk:
            return self.step_decode_await(self.step_decode_launch(tok))
        lg = self.model.decode(int(self._last_tok if tok is None else tok))
        self._append_drafter_last()
        nxt = int(lg[-1].argmax())
        self._last_tok = nxt
        self._unfed_tok = nxt
        self._last_logits = lg
        return nxt

    def generate_spec(self, prompt_ids: list[int], max_new_tokens: int = 16, k: int = 1, emit=None, reset: bool = True):
        """DSpark speculative multi-token generation with target verification and rollback."""
        self.enable_dspark()
        _, prefill_s, _ = self.prefill_or_extend(list(prompt_ids), reset=reset)
        base_pos = int(self.model.pos)
        t_dec = time.perf_counter()
        out_ids, stats = self.model.generate_spec(self._last_logits, max_new_tokens, k=k, emit=emit)
        decode_s = time.perf_counter() - t_dec
        if out_ids:
            self._last_tok = int(out_ids[-1])
            fed = int(self.model.pos) - base_pos
            self._unfed_tok = int(out_ids[-1]) if fed == len(out_ids) - 1 else None
        else:
            self._unfed_tok = None
        text = self.tok.decode(out_ids)
        return {
            "prompt_ids": list(prompt_ids),
            "out_ids": [int(x) for x in out_ids],
            "text": text,
            "prefill_s": round(prefill_s, 3),
            "decode_s": round(decode_s, 3),
            "spec_stats": stats,
            "load_s": round(self.load_s, 3),
        }

    def generate_text(self, prompt_text: str, max_new_tokens: int = 16, reset: bool = True):
        ids = [self.tok.bos_token_id] + self.tok.encode(prompt_text, add_special_tokens=False)
        return self.generate_ids(ids, max_new_tokens=max_new_tokens, reset=reset)

    def generate_ids(self, prompt_ids: list[int], max_new_tokens: int = 16, reset: bool = True):
        nxt, prefill_s, _ = self.prefill_or_extend(list(prompt_ids), reset=reset)
        out_ids = []
        step_times = []
        if max_new_tokens > 0:
            out_ids.append(int(nxt))
            step_times.append(0.0)
        for _ in range(1, max_new_tokens):
            ts = time.perf_counter()
            nxt = self.step_decode()
            out_ids.append(int(nxt))
            step_times.append(time.perf_counter() - ts)
        text = self.tok.decode(out_ids)
        return {
            "prompt_ids": list(prompt_ids),
            "out_ids": out_ids,
            "text": text,
            "prefill_s": round(prefill_s, 3),
            "step_times_s": [round(x, 3) for x in step_times],
            "load_s": round(self.load_s, 3),
        }

    def close(self):
        if getattr(self, "dmk", None) is not None:
            self.dmk.close()
            self.dmk = None
        if self.dev is not None:
            self._close_mesh(self.dev)
            self.dev = None
