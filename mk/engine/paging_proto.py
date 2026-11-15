"""mk41 paging transport protocol v1 — HOST side. Mirror of mk/kernels/paging_proto.hpp (device side).

Pieces (shared by the q02s sim runner, the q02 cards runner and the k14/k15 paging stages):
  * constants, record CRC, READY xor, generation counter            (== paging_proto.hpp; check_header() diffs them)
  * token records (H2D, host -> device) and device records (D2H)    pack_token / parse_record
  * expert data patterns + the device's Fletcher checksum           expert_pattern / fletcher
  * Replica: exact mirror of the q02_pager_s.cpp stand-in policy (per-layer pools, directory, deterministic LRU,
    PROMOTE / CANCEL / DEMAND / PREFETCH entries), so every REQUEST the device sends is predicted bit for bit
  * MockD2H / MockH2D: ttsim stand-ins for ttnn.D2HSocket / ttnn.H2DSocket(HOST_PUSH) (TRAPS T011, T023): the same
    socket metadata the real sockets write, with the "PCIe" target looped back into the core's own L1; the host side
    mirrors D2HSocket::read / H2DSocket::write through ttnn.cluster.read_from_core / write_to_core.
No ttnn import at module level: the pure-Python parts run in host unit tests (mk/tests/test_paging_proto.py)."""
import os
import re
import struct

import numpy as np

M32 = 0xFFFFFFFF

REC_BYTES = 128
REC_WORDS = REC_BYTES // 4
REC_PAYLOAD0 = 5
REC_CRC_W = REC_WORDS - 1
MAX_ENTRIES = 13
TOK_U16_MAX = 52

TOK_MAGIC = 0x544F4B31
REC_MAGIC = 0x4D4B5231
READY_SALT = 0x52445931
CRC_SEED = 0x6D6B3431
STOP_MAGIC = 0x53544F50
STATE_BOOT = 0x424F4F54
STATE_RUN = 0x52554E21
STATE_DONE = 0x444F4E45
CANARY = 0xC0A7C0DE
STREAM_DONE = 0x5D0E0000
DIR_NONE = 0xFFFF

TOK_TOKEN, TOK_STOP = 1, 2
TOK_F_ROUTES = 1                     # k14: picks/predictions in the S core's route ring (paging_proto.hpp)
R_HELLO, R_REQUEST, R_CONSUMED, R_ERROR, R_TIMEOUT, R_STOPPED = 1, 2, 3, 4, 5, 6
E_DEMAND, E_PREFETCH, E_PROMOTE, E_CANCEL = 1, 2, 3, 4
ERR_TAG_MISMATCH, ERR_TAG_XOR, ERR_TIMEOUT_ABORT, ERR_TOKEN_BAD, ERR_NO_VICTIM, ERR_D2H_STALL, ERR_CONFIG = 1, 2, 3, 4, 5, 6, 7
ERR_DIR_HASH, ERR_INVARIANT = 8, 9      # k14 additions
X_STOP_DOORBELL, X_STOP_RECORD, X_ERROR, X_DEADMAN = 1, 2, 3, 4
S_FREE, S_LOADING, S_VALID = 0, 1, 2
K_NONE, K_DEMAND, K_PREFETCH = 0, 1, 2

C_STOP, C_HOST1 = 0, 1
(C_STATE, C_REASON, C_ERRCODE, C_TOKENS, C_RECORDS, C_CONSUMED, C_HITS, C_DEMANDS, C_PREFETCHES, C_CANCELS,
 C_PROMOTES, C_TORN, C_TIMEOUTS, C_SPIN, C_T0_LO, C_T0_HI, C_LAST_TOKSEQ, C_STREAM_STOPPED, C_CANARY_OK, C_D2H_WAITS,
 C_LAT_MAX, C_LAT_SUM, C_CONS_CYC, C_STEP, C_T1_LO, C_T1_HI, C_ERRSLOT, C_D2H_DROPS) = range(4, 32)
C_D2H_BLOCKED = 32
C_STOPLINE = 40
C_CANARY0, N_CANARY = 48, 16
C_STREAM_DONE0, MAX_STREAMERS = 64, 16
CTRL_WORDS = 128

M_STOP = 0
M_STATE, M_REASON, M_PASSES, M_PAGES, M_BAD, M_BAD_PAGE, M_BAD_W0, M_BAD_WL, M_BLOCKS, M_T0_LO, M_T1_LO = range(4, 15)
M_DONE_LINE = 16
MBOX_WORDS = 32

KIND_NAME = {R_HELLO: "HELLO", R_REQUEST: "REQUEST", R_CONSUMED: "CONSUMED", R_ERROR: "ERROR", R_TIMEOUT: "TIMEOUT",
             R_STOPPED: "STOPPED"}
ENTRY_NAME = {E_DEMAND: "DEMAND", E_PREFETCH: "PREFETCH", E_PROMOTE: "PROMOTE", E_CANCEL: "CANCEL"}
ERR_NAME = {ERR_TAG_MISMATCH: "TAG_MISMATCH", ERR_TAG_XOR: "TAG_XOR", ERR_TIMEOUT_ABORT: "TIMEOUT_ABORT",
            ERR_TOKEN_BAD: "TOKEN_BAD", ERR_NO_VICTIM: "NO_VICTIM", ERR_D2H_STALL: "D2H_STALL", ERR_CONFIG: "CONFIG",
            ERR_DIR_HASH: "DIR_HASH", ERR_INVARIANT: "INVARIANT"}
EXIT_NAME = {0: "none", X_STOP_DOORBELL: "STOP_DOORBELL", X_STOP_RECORD: "STOP_RECORD", X_ERROR: "ERROR",
             X_DEADMAN: "DEADMAN"}

HEADER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernels", "paging_proto.hpp")


def check_header(path=HEADER):
    """Diff every `constexpr uint32_t NAME = value` of the device header against this module. Returns
    {name: (header_value, python_value)} for each mismatch or name missing here (empty = the mirrors agree)."""
    src = re.sub(r"//[^\n]*", "", open(path).read())
    hdr, bad = {}, {}
    for stmt in re.findall(r"constexpr\s+uint32_t\s+([^;]+);", src):
        for name, expr in re.findall(r"(\w+)\s*=\s*([^,]+)", stmt):
            expr = re.sub(r"\b(0x[0-9A-Fa-f]+|\d+)[uU]\b", r"\1", expr.strip()).replace("/", "//")
            try:
                hdr[name] = eval(expr, {"__builtins__": {}}, dict(hdr))
            except Exception as e:  # an expression this parser does not understand is itself a mismatch
                bad[name] = (f"unparsed: {expr} ({type(e).__name__})", globals().get(name))
                continue
            if globals().get(name) != hdr[name]:
                bad[name] = (hdr[name], globals().get(name))
    if len(hdr) < 40:
        bad["_parsed"] = (len(hdr), ">= 40 constants expected")
    return bad


def rotl(x, r):
    x &= M32
    return ((x << r) | (x >> (32 - r))) & M32


def rec_crc(words):
    h = CRC_SEED
    for i in range(REC_CRC_W):
        h = (rotl(h ^ int(words[i]), 5) + 0x9E3779B9) & M32
    return h


def ready_xor(w0, w1, w2, key):
    return (w0 ^ rotl(w1, 7) ^ rotl(w2, 19) ^ key ^ READY_SALT) & M32


def next_gen(g):
    g = (g + 1) & 0xFFFF
    return g or 1


def ready_words(gen, layer, expert, req_seq, key):
    w0, w1, w2 = gen & 0xFFFF, ((layer & 0xFFFF) << 16) | (expert & 0xFFFF), req_seq & M32
    return [w0, w1, w2, ready_xor(w0, w1, w2, key)]


def ready_bytes(gen, layer, expert, req_seq, key):
    return struct.pack("<4I", *ready_words(gen, layer, expert, req_seq, key))


# ------------------------------------------------------------------------------------------------- data + checksum
def expert_pattern(layer, expert, pages, page_words):
    """Deterministic stand-in for the expert's MX pages: distinct per (layer, expert), identical across generations
    (a re-fetched expert has the same bytes, as in the real store)."""
    p = np.arange(pages, dtype=np.uint64)[:, None]
    j = np.arange(page_words, dtype=np.uint64)[None, :]
    x = (j * 0x9E3779B1 + p * 0x85EBCA77 + ((layer * 0xC2B2AE3D + expert * 0x27D4EB2F + 0x165667B1) & M32)) & M32
    x ^= x >> 15
    x = (x * 0x2C1B3C6D) & M32
    x ^= x >> 12
    return x.astype(np.uint32)


def poison_pattern(pages, page_words, tag):
    p = np.arange(pages, dtype=np.uint64)[:, None]
    j = np.arange(page_words, dtype=np.uint64)[None, :]
    return ((0xBAD00000 + tag * 0x10001 + p * 0x1003 + j * 0x11) & M32).astype(np.uint32)


def stream_pattern(n_pages, page_words, key):
    """Streamer buffer: global page g has word 0 = g ^ key, last word = ~(g ^ key), filler in between."""
    g = np.arange(n_pages, dtype=np.uint64)
    out = np.empty((n_pages, page_words), dtype=np.uint32)
    out[:, :] = ((g[:, None] * 0x01000193 + np.arange(page_words, dtype=np.uint64)[None, :] * 0x9E3779B1) & M32)
    out[:, 0] = (g ^ key) & M32
    out[:, -1] = (~(g ^ key)) & M32
    return out


def fletcher(data, cstride, consume_pages=None):
    """The device's consume checksum: over pages [0, consume_pages) in order, every cstride-th word of each page
    (page_words % cstride == 0), a += w; b += a (mod 2^32)."""
    d = data if consume_pages is None else data[:consume_pages]
    w = np.ascontiguousarray(d).reshape(-1)[::cstride].astype(np.uint64)
    n = int(w.size)
    a = int(w.sum()) & M32
    coef = np.arange(n, 0, -1, dtype=np.uint64)
    b = int(((w * coef) & M32).sum()) & M32
    return a, b


# ------------------------------------------------------------------------------------------------- records
def pack_token(seq, token, nl, k, p, picks, preds, kind=TOK_TOKEN, flags=0, corrupt=False):
    """H2D token record. picks: nl lists of k expert ids; preds: nl lists of p ids (preds[0] unused by the device)."""
    w = [0] * REC_WORDS
    w[0], w[1], w[2], w[3] = TOK_MAGIC, kind, seq & M32, token & M32
    w[4] = (nl & 0xFF) | ((k & 0xFF) << 8) | ((p & 0xFF) << 16) | ((flags & 0xFF) << 24)
    vals = []
    if kind == TOK_TOKEN:
        assert len(picks) == nl and all(len(x) == k for x in picks) and len(preds) == nl and all(len(x) == p for x in preds)
        vals = [e for row in picks for e in row] + [e for row in preds for e in row]
        assert len(vals) <= TOK_U16_MAX
    u16 = vals + [0] * (2 * (REC_CRC_W - REC_PAYLOAD0) - len(vals))
    for i in range(REC_CRC_W - REC_PAYLOAD0):
        w[REC_PAYLOAD0 + i] = (u16[2 * i] & 0xFFFF) | ((u16[2 * i + 1] & 0xFFFF) << 16)
    w[REC_CRC_W] = rec_crc(w)
    if corrupt:
        w[REC_CRC_W] ^= 0x00010000
    return struct.pack(f"<{REC_WORDS}I", *w)


def parse_record(b):
    w = list(struct.unpack(f"<{REC_WORDS}I", b))
    r = {"words": w, "magic_ok": w[0] == REC_MAGIC, "crc_ok": rec_crc(w) == w[REC_CRC_W], "kind": w[1],
         "seq": w[2], "token": w[3], "w4": w[4], "pl": w[REC_PAYLOAD0:REC_CRC_W]}
    k = w[1]
    pl = r["pl"]
    if k == R_REQUEST:
        r["layer"], n = w[4] & 0xFFFF, w[4] >> 16
        r["n"] = n
        r["entries"] = [(pl[2 * i] & 0xFF, (pl[2 * i] >> 8) & 0xFF, pl[2 * i] >> 16, pl[2 * i + 1] & 0xFFFF,
                         pl[2 * i + 1] >> 16) for i in range(min(n, MAX_ENTRIES))]
    elif k == R_CONSUMED:
        r.update(slot=pl[0], gen=pl[1], layer=pl[2] >> 16, expert=pl[2] & 0xFFFF, a=pl[3], b=pl[4], hit=pl[5],
                 lat=pl[6], req_seq=pl[7], pick=pl[8], step=pl[9], cls=pl[10])          # pick/step/cls: k14 additions
    elif k == R_TIMEOUT:
        r.update(slot=pl[0], gen=pl[1], layer=pl[2] >> 16, expert=pl[2] & 0xFFFF, req_seq=pl[3], count=pl[4])
    elif k == R_ERROR:
        r.update(code=pl[0], slot=pl[1], gen=pl[2], want_w1=pl[3], want_w2=pl[4], seen=pl[5:9], detail=pl[9],
                 detail2=pl[10])                                                             # detail*: k14 additions
    elif k == R_STOPPED:
        names = ["reason", "err", "tokens", "consumed", "hits", "demands", "prefetches", "cancels", "promotes", "torn",
                 "timeouts", "streamers_done", "canary_ok", "d2h_waits", "steps", "tok_seq",
                 "hash", "hash_checkpoints", "checks", "consumers_stopped"]                  # last 4: k14 additions
        r.update(dict(zip(names, pl[:len(names)])))
    elif k == R_HELLO:
        names = ["t0_lo", "t0_hi", "nl", "ne", "spl", "k", "p", "key", "pps", "page_bytes", "cstride", "consume_pages",
                 "n_streamers", "timeout", "torn_max", "cfg_ok", "nslot", "hash0", "n_s", "n_cons"]  # last 4: k14
        r.update(dict(zip(names, pl[:len(names)])))
    return r


# ------------------------------------------------------------------------------------------------- replica policy
class Replica:
    """Exact mirror of the q02_pager_s.cpp stand-in policy. layer(L, picks, preds_next) returns the step's REQUEST
    entries [(kind, layer, expert, slot, gen)], the hit slots in pick order and the slots the device waits for."""

    def __init__(self, nl, ne, spl, k, p):
        self.nl, self.ne, self.spl, self.k, self.p = nl, ne, spl, k, p
        n = nl * spl
        self.state, self.kind = [S_FREE] * n, [K_NONE] * n
        self.layer_of, self.expert_of = [0] * n, [0] * n
        self.gen, self.last = [0] * n, [0] * n
        self.dir = {}
        self.stamp = 0

    def victim(self, pb, pinned):
        best, best_last = None, M32 + 1
        for i in range(self.spl):
            s = pb + i
            st = self.state[s]
            if st == S_LOADING or (pinned >> i) & 1:
                continue
            if st == S_FREE:
                return s
            if self.last[s] < best_last:
                best, best_last = s, self.last[s]
        return best

    def _assign(self, v, layer, e, kind):
        if self.state[v] == S_VALID:
            del self.dir[(layer, self.expert_of[v])]
        self.gen[v] = next_gen(self.gen[v])
        self.state[v], self.kind[v], self.layer_of[v], self.expert_of[v] = S_LOADING, kind, layer, e
        self.dir[(layer, e)] = v

    def layer(self, L, picks, preds_next):
        pb = L * self.spl
        ent, waits, hits = [], [], []
        for i in range(self.spl):                                     # (1) resolve this pool's prefetches
            s = pb + i
            if self.state[s] != S_LOADING or self.kind[s] != K_PREFETCH:
                continue
            e = self.expert_of[s]
            if e in picks:
                ent.append((E_PROMOTE, L, e, s, self.gen[s]))
                self.kind[s] = K_DEMAND
                waits.append(s)
            else:
                ent.append((E_CANCEL, L, e, s, self.gen[s]))
                self.state[s], self.kind[s], self.last[s] = S_FREE, K_NONE, 0
                del self.dir[(L, e)]
        pinned = 0                                                    # (2) the picks
        for e in picks:
            s = self.dir.get((L, e))
            if s is not None and self.state[s] == S_VALID:
                pinned |= 1 << (s - pb)
        for j, e in enumerate(picks):
            s = self.dir.get((L, e))
            if s is not None:
                if self.state[s] == S_VALID:
                    hits.append(s)
            else:
                v = self.victim(pb, pinned)
                if v is None:
                    raise RuntimeError(f"replica: no victim in pool {L}")
                self._assign(v, L, e, K_DEMAND)
                ent.append((E_DEMAND, L, e, v, self.gen[v]))
                waits.append(v)
                s = v
            self.last[s] = (self.stamp + j + 1) & M32
        if L + 1 < self.nl:                                           # (3) prefetch for L+1
            pb1 = pb + self.spl
            for e in preds_next:
                if (L + 1, e) in self.dir:
                    continue
                v = self.victim(pb1, 0)
                if v is None:
                    raise RuntimeError(f"replica: no prefetch victim in pool {L + 1}")
                self._assign(v, L + 1, e, K_PREFETCH)
                self.last[v] = 0
                ent.append((E_PREFETCH, L + 1, e, v, self.gen[v]))
        self.stamp += 64
        for s in waits:
            self.state[s], self.kind[s] = S_VALID, K_NONE
        return ent, hits, waits

    def run_tokens(self, tokens):
        """tokens: [(picks nl x k, preds nl x p)] -> per (t, L) dict(entries, pages, hits, waits, picks)."""
        out = []
        for t, (picks, preds) in enumerate(tokens):
            for L in range(self.nl):
                nxt = preds[L + 1] if L + 1 < self.nl else []
                ent, hits, waits = self.layer(L, list(picks[L]), list(nxt))
                pages = [ent[i:i + MAX_ENTRIES] for i in range(0, len(ent), MAX_ENTRIES)]
                out.append({"t": t, "L": L, "entries": ent, "pages": pages, "hits": hits, "waits": waits,
                            "picks": list(picks[L]),
                            "slot_tag": {s: (self.layer_of[s], self.expert_of[s], self.gen[s]) for s in hits + waits}})
        return out

    def snapshot(self):
        return {"state": list(self.state), "gen": list(self.gen), "layer": list(self.layer_of),
                "expert": list(self.expert_of), "last": list(self.last), "dir": dict(self.dir)}


def random_tokens(rng, n_tokens, nl, ne, k, p, pred_hit=0.6):
    """Random routes (distinct picks per layer) and next-layer predictions that hit with probability pred_hit."""
    toks = []
    for _ in range(n_tokens):
        picks = [[int(x) for x in rng.choice(ne, size=k, replace=False)] for _ in range(nl)]
        preds = []
        for L in range(nl):
            row = []
            for _ in range(p):
                if L > 0 and rng.random() < pred_hit:
                    row.append(int(picks[L][int(rng.integers(k))]))
                else:
                    row.append(int(rng.integers(ne)))
            preds.append(row)
        toks.append(([[int(x) for x in row] for row in picks], preds))
    return toks


# ------------------------------------------------------------------------------------------------- ttsim socket mocks
class CoreIO:
    """UMD access to one core (TRANSLATED NoC coords) through ttnn.cluster: bytes in, bytes out."""

    def __init__(self, cluster, dev, x, y):
        self.cl, self.dev, self.x, self.y = cluster, dev, x, y
        self.reads = 0

    def rd(self, addr, n):
        self.reads += 1
        return self.cl.read_from_core(self.dev, self.x, self.y, addr, n)

    def rd32(self, addr):
        return struct.unpack("<I", self.rd(addr, 4))[0]

    def rdw(self, addr, n):
        return list(struct.unpack(f"<{n}I", self.rd(addr, 4 * n)))

    def wr(self, addr, data):
        self.cl.write_to_core(self.dev, self.x, self.y, addr, bytes(data))

    def wr_imm(self, addr, data):
        self.cl.write_to_core_immediate(self.dev, self.x, self.y, addr, bytes(data))

    def wr32(self, addr, v):
        self.wr(addr, struct.pack("<I", v & M32))

    def wrw(self, addr, words):
        self.wr(addr, struct.pack(f"<{len(words)}I", *[w & M32 for w in words]))


class MockD2H:
    """SIM ONLY stand-in for ttnn.D2HSocket (cannot be built under slow-dispatch ttsim, TRAPS T011). Writes the
    sender_socket_md layout D2HSocket writes (hostdev/socket.h: md 32 B | bytes_acked 16 B | d2h md) with the "PCIe"
    target = a ring in the sender core's own L1 (pcie_xy_enc = own translated NoC xy << 4, addr_hi 0), so the
    kernel's D2H code runs unchanged. Host side = D2HSocket::read: poll bytes_sent, copy pages, write bytes_acked."""

    def __init__(self, core, cfg, ring, fifo, bs_addr, page=REC_BYTES):
        assert fifo % page == 0 and cfg % 16 == 0 and ring % 32 == 0 and bs_addr % 16 == 0
        self.c, self.cfg, self.ring, self.fifo, self.bs, self.page = core, cfg, ring, fifo, bs_addr, page
        self.acked, self.rp = 0, 0

    def init(self):
        enc = (self.c.y << 10) | (self.c.x << 4)
        self.c.wrw(self.cfg, [0, 1, 0, self.bs, self.ring, self.fifo, 1, 0, 0, 0, 0, 0, 0, 0, enc, 0])
        self.c.wrw(self.bs, [0, 0, 0, 0])
        self.acked, self.rp = 0, 0

    def available(self):
        return ((self.c.rd32(self.bs) - self.acked) & M32) // self.page

    def read_pages(self, n):
        out = []
        while n:
            k = min(n, (self.fifo - self.rp) // self.page)
            data = self.c.rd(self.ring + self.rp, k * self.page)
            out += [data[i * self.page:(i + 1) * self.page] for i in range(k)]
            self.rp = (self.rp + k * self.page) % self.fifo
            self.acked = (self.acked + k * self.page) & M32
            n -= k
        self.c.wr32(self.cfg + 32, self.acked)
        return out


class MockH2D:
    """SIM ONLY stand-in for ttnn.H2DSocket(HOST_PUSH): ttsim aborts on the receiver's bytes_acked PCIe write (TRAPS
    T023). Writes the receiver_socket_md H2DSocket writes for HOST_PUSH (read_ptr = fifo_addr = L1 FIFO, is_h2d = 1)
    with bytes_acked pointed at a word in the receiver core's own L1, so the kernel's H2D code runs unchanged. Host
    side = H2DSocket::write: space check on bytes_acked, page into the FIFO, then bytes_sent (UC write)."""

    def __init__(self, core, cfg, ring, fifo, ack_addr, page=REC_BYTES):
        assert fifo % page == 0 and cfg % 16 == 0 and ring % 32 == 0 and ack_addr % 16 == 0
        self.c, self.cfg, self.ring, self.fifo, self.ack, self.page = core, cfg, ring, fifo, ack_addr, page
        self.sent, self.wp, self.acked = 0, 0, 0

    def init(self):
        enc = (self.c.y << 10) | (self.c.x << 4)
        self.c.wrw(self.cfg, [0, self.ring, self.ring, self.fifo, 0, 1, self.ack, 0, 0, 0, enc, 0, 0, 0, 0, 0])
        self.c.wrw(self.ack, [0, 0, 0, 0])
        self.sent, self.wp, self.acked = 0, 0, 0

    def space(self, refresh=True):
        if refresh:
            self.acked = self.c.rd32(self.ack)
        return self.fifo - ((self.sent - self.acked) & M32)

    def write_page(self, data):
        assert len(data) == self.page
        if self.space(refresh=False) < self.page and self.space() < self.page:
            return False
        self.c.wr(self.ring + self.wp, data)
        self.wp = (self.wp + self.page) % self.fifo
        self.sent = (self.sent + self.page) & M32
        self.c.wr_imm(self.cfg, struct.pack("<I", self.sent))
        return True
