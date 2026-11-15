//! Engine child process + slot scheduler (PROTOCOL v2).
//!
//! One child process, N generation slots. The child is owned by a single
//! actor task; every other part of the daemon talks to it through
//! [`EngineHandle`], which is `Clone`/`Send` and needs no lock. That is the
//! whole point of the v2 rewrite: `generate` used to take `&mut self` and was
//! held across an entire generation, so concurrent HTTP requests serialised.
//!
//! Structure:
//!   * `reader` task  — owns the child's stdout, parses nothing, forwards
//!                      raw lines to the actor. Always draining, so the child
//!                      can never block on stdout while the actor blocks on
//!                      stdin (that would deadlock).
//!   * `actor` task   — owns the child, stdin, the slot table, the admission
//!                      queue and the in-flight map. Single-threaded, so slot
//!                      accounting needs no synchronisation at all.
//!   * `EngineHandle` — mpsc sender to the actor.
//!
//! v1 compatibility: an engine whose ready line omits `slots` (or says 1) is
//! driven with exactly one slot and no `slot` key is ever written to it, i.e.
//! byte-identical to the v1 daemon.

use crate::config::Config;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{broadcast, mpsc, oneshot};

/// Per-token event published on /events.
#[derive(Debug, Clone, Serialize)]
pub struct TokenEvent {
    /// Aggregate decode tokens/sec across every active slot, running average
    /// since the first token of the current busy period. Instantaneous 1/dt
    /// was meaningless: pipe lines arrive batched, so dt ~ 1 ms produced bogus
    /// 1000 tok/s spikes in the UI.
    pub tok_s: f64,
    /// Cache hit rate from the last known `done` line (None until first done).
    pub hit_rate: Option<f64>,
    /// Tokens generated so far by the slot that produced this token.
    pub n_out: u64,
    /// Slot that produced this token (0 for v1 engines).
    pub slot: usize,
    /// Number of slots generating right now.
    pub active: usize,
}

/// Status shared with HTTP handlers without talking to the actor.
#[derive(Default)]
pub struct SharedStatus {
    pub up: AtomicBool,
    pub model: std::sync::Mutex<Option<String>>,
    pub last_hit: std::sync::Mutex<Option<f64>>,
    /// Slots the daemon will actually use (min of engine `slots` and max_batch).
    pub slots: AtomicU64,
    /// Slots currently generating.
    pub busy: AtomicU64,
    /// Requests waiting for a free slot.
    pub queued: AtomicU64,
}

/// Error reported by the engine for one request (process stays alive).
#[derive(Debug)]
pub struct EngineRequestError(pub String);

impl std::fmt::Display for EngineRequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "engine error: {}", self.0)
    }
}

impl std::error::Error for EngineRequestError {}

#[derive(Debug, Deserialize)]
struct ReadyLine {
    ready: bool,
    model: String,
    /// v2: number of concurrent sequences. Absent or 1 == v1 engine.
    #[serde(default)]
    slots: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct RespLine {
    id: u64,
    #[serde(default)]
    slot: Option<usize>,
    #[serde(default)]
    tok: Option<u32>,
    #[serde(default)]
    done: Option<bool>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    n_out: Option<u64>,
    #[serde(default)]
    prefill_s: Option<f64>,
    #[serde(default)]
    decode_s: Option<f64>,
    #[serde(default)]
    hit: Option<f64>,
}

#[derive(Serialize)]
struct RequestLine<'a> {
    id: u64,
    /// Omitted entirely for v1 engines so their parsers see a v1 line.
    #[serde(skip_serializing_if = "Option::is_none")]
    slot: Option<usize>,
    ids: &'a [u32],
    n: u64,
    reset: bool,
}

#[derive(Serialize)]
struct StopLine {
    id: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    slot: Option<usize>,
    stop: bool,
}

#[derive(Debug, Clone)]
pub struct DoneStats {
    pub n_out: u64,
    pub prefill_s: Option<f64>,
    pub decode_s: Option<f64>,
    pub hit: Option<f64>,
}

/// One event on a request's stream. Exactly one terminal event (`Done`,
/// `Err` or `Busy`) is always sent, and it is always last.
#[derive(Debug)]
pub enum Ev {
    Tok(u32),
    Done(DoneStats),
    Err(String),
    /// No free slot and the admission queue is full (-> HTTP 503).
    Busy,
}

/// Stream of events for one request.
pub type Gen = mpsc::UnboundedReceiver<Ev>;

// ---------------------------------------------------------------- handle

enum Cmd {
    Generate {
        rid: u64,
        ids: Vec<u32>,
        n: u64,
        out: mpsc::UnboundedSender<Ev>,
    },
    Cancel(u64),
    Line(String),
    Eof,
    Eject(oneshot::Sender<bool>),
    Load {
        dir: std::path::PathBuf,
        bin: String,
        reply: oneshot::Sender<Result<String>>,
    },
    #[cfg(test)]
    Probe(oneshot::Sender<Probe>),
}

/// Lock-free handle to the engine actor.
#[derive(Clone)]
pub struct EngineHandle {
    tx: mpsc::UnboundedSender<Cmd>,
}

impl EngineHandle {
    pub fn new(
        cfg: Arc<Config>,
        status: Arc<SharedStatus>,
        events: broadcast::Sender<TokenEvent>,
    ) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        let actor = Actor {
            model_dir: cfg.model_dir.clone(),
            engine_bin: cfg.engine_bin.clone(),
            cfg,
            status,
            events,
            proc: None,
            slots: vec![Slot::default()],
            send_slot: false,
            queue: VecDeque::new(),
            inflight: HashMap::new(),
            tick: 0,
            agg_start: None,
            agg_toks: 0,
            self_tx: tx.clone(),
        };
        tokio::spawn(actor.run(rx));
        Self { tx }
    }

    /// Submit a generation. Returns immediately with the event stream; the
    /// request may sit in the admission queue first. `rid` must be unique and
    /// is used as the protocol `id`, so the caller can [`cancel`] it.
    pub fn generate(&self, rid: u64, ids: Vec<u32>, n: u64) -> Gen {
        let (out, rx) = mpsc::unbounded_channel();
        if self
            .tx
            .send(Cmd::Generate { rid, ids, n, out: out.clone() })
            .is_err()
        {
            let _ = out.send(Ev::Err("engine actor is gone".into()));
        }
        rx
    }

    /// Ask the engine to stop `rid` (or drop it from the queue). Idempotent.
    pub fn cancel(&self, rid: u64) {
        let _ = self.tx.send(Cmd::Cancel(rid));
    }

    pub async fn eject(&self) -> bool {
        let (tx, rx) = oneshot::channel();
        if self.tx.send(Cmd::Eject(tx)).is_err() {
            return false;
        }
        rx.await.unwrap_or(false)
    }

    pub async fn load(&self, dir: std::path::PathBuf, bin: String) -> Result<String> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(Cmd::Load { dir, bin, reply: tx })
            .map_err(|_| anyhow::anyhow!("engine actor is gone"))?;
        rx.await.context("engine actor dropped the load reply")?
    }

    #[cfg(test)]
    async fn probe(&self) -> Probe {
        let (tx, rx) = oneshot::channel();
        self.tx.send(Cmd::Probe(tx)).ok();
        rx.await.expect("probe")
    }
}

#[cfg(test)]
#[derive(Debug)]
struct Probe {
    histories: Vec<Vec<u32>>,
    model_dir: std::path::PathBuf,
    up: bool,
    busy: usize,
}

// ---------------------------------------------------------------- actor

struct Proc {
    child: Child,
    stdin: ChildStdin,
    reader: tokio::task::JoinHandle<()>,
}

#[derive(Default)]
struct Slot {
    /// Protocol id of the request occupying this slot.
    busy: Option<u64>,
    /// Token ids currently represented in this slot's engine state (last
    /// prompt + its output). When a new request's ids extend this exactly,
    /// only the suffix is sent with reset:false, so per-turn prefill is
    /// O(new tokens) instead of O(entire history).
    history: Vec<u32>,
    /// Monotonic stamp of the last release, for LRU slot choice.
    last_used: u64,
}

struct Pending {
    rid: u64,
    ids: Vec<u32>,
    n: u64,
    out: mpsc::UnboundedSender<Ev>,
}

struct InFlight {
    slot: usize,
    ids: Vec<u32>,
    n: u64,
    gen: Vec<u32>,
    warm: bool,
    out: mpsc::UnboundedSender<Ev>,
}

struct Actor {
    cfg: Arc<Config>,
    status: Arc<SharedStatus>,
    events: broadcast::Sender<TokenEvent>,
    proc: Option<Proc>,
    /// Currently selected container + engine binary; /engine/load swaps them.
    model_dir: std::path::PathBuf,
    engine_bin: String,
    slots: Vec<Slot>,
    /// Whether to write a `slot` key at all (false for v1 engines).
    send_slot: bool,
    queue: VecDeque<Pending>,
    inflight: HashMap<u64, InFlight>,
    tick: u64,
    agg_start: Option<Instant>,
    agg_toks: u64,
    self_tx: mpsc::UnboundedSender<Cmd>,
}

impl Actor {
    async fn run(mut self, mut rx: mpsc::UnboundedReceiver<Cmd>) {
        while let Some(cmd) = rx.recv().await {
            match cmd {
                Cmd::Generate { rid, ids, n, out } => self.on_generate(rid, ids, n, out).await,
                Cmd::Cancel(rid) => self.on_cancel(rid).await,
                Cmd::Line(l) => self.on_line(l).await,
                Cmd::Eof => self.mark_down("engine closed stdout (process died)").await,
                Cmd::Eject(reply) => {
                    let had = self.eject().await;
                    let _ = reply.send(had);
                }
                Cmd::Load { dir, bin, reply } => {
                    let r = self.load(dir, bin).await;
                    let _ = reply.send(r);
                }
                #[cfg(test)]
                Cmd::Probe(reply) => {
                    let _ = reply.send(Probe {
                        histories: self.slots.iter().map(|s| s.history.clone()).collect(),
                        model_dir: self.model_dir.clone(),
                        up: self.proc.is_some(),
                        busy: self.slots.iter().filter(|s| s.busy.is_some()).count(),
                    });
                }
            }
        }
        self.eject().await;
    }

    // ------------------------------------------------------------ requests

    async fn on_generate(
        &mut self,
        rid: u64,
        ids: Vec<u32>,
        n: u64,
        out: mpsc::UnboundedSender<Ev>,
    ) {
        if self.proc.is_none() {
            if let Err(e) = self.spawn().await {
                let _ = out.send(Ev::Err(format!("{e:#}")));
                // Anything still queued was waiting on this spawn.
                self.fail_queue(&format!("{e:#}"));
                return;
            }
        }
        let p = Pending { rid, ids, n, out };
        match self.pick_slot(&p.ids) {
            Some(slot) => self.admit(slot, p).await,
            None => {
                if self.queue.len() >= self.cfg.max_queue {
                    let _ = p.out.send(Ev::Busy);
                    return;
                }
                self.queue.push_back(p);
                self.publish_counts();
            }
        }
    }

    /// Free slot with the longest history that is an exact prefix of `ids`
    /// (so a follow-up turn lands back on the slot that already holds the
    /// conversation and warm-appends). Among non-matching slots prefer a
    /// virgin slot, then the least recently used — never evict a warm history
    /// while a cold slot is available.
    fn pick_slot(&self, ids: &[u32]) -> Option<usize> {
        // (tier, tiebreak), higher is better:
        //   2 warm match   -- longest reusable prefix wins
        //   1 virgin slot  -- costs nothing to take
        //   0 has history  -- evict the least recently used
        let mut best: Option<(usize, (u8, u64))> = None;
        for (i, s) in self.slots.iter().enumerate() {
            if s.busy.is_some() {
                continue;
            }
            let hit = !s.history.is_empty()
                && ids.len() > s.history.len()
                && ids[..s.history.len()] == s.history[..];
            let score = if hit {
                (2, s.history.len() as u64)
            } else if s.history.is_empty() {
                (1, 0)
            } else {
                (0, u64::MAX - s.last_used)
            };
            if best.map_or(true, |(_, b)| score > b) {
                best = Some((i, score));
            }
        }
        best.map(|(i, _)| i)
    }

    async fn admit(&mut self, slot: usize, p: Pending) {
        let hist_len = self.slots[slot].history.len();
        let warm = hist_len > 0 && p.ids.len() > hist_len && p.ids[..hist_len] == self.slots[slot].history[..];
        let start = if warm { hist_len } else { 0 };
        if warm {
            tracing::debug!(slot, reused = start, sent = p.ids.len() - start, "warm-append");
        }
        let line = match serde_json::to_string(&RequestLine {
            id: p.rid,
            slot: self.send_slot.then_some(slot),
            ids: &p.ids[start..],
            n: p.n,
            reset: !warm,
        }) {
            Ok(l) => l + "\n",
            Err(e) => {
                let _ = p.out.send(Ev::Err(format!("serialising request: {e}")));
                return;
            }
        };
        self.slots[slot].busy = Some(p.rid);
        self.inflight.insert(
            p.rid,
            InFlight { slot, ids: p.ids, n: p.n, gen: Vec::new(), warm, out: p.out },
        );
        self.publish_counts();
        let write = async {
            let proc = self.proc.as_mut().context("engine not running")?;
            proc.stdin.write_all(line.as_bytes()).await?;
            proc.stdin.flush().await?;
            anyhow::Ok(())
        }
        .await;
        if let Err(e) = write {
            let msg = format!("writing to engine stdin: {e:#}");
            self.finish(p.rid, Some(Ev::Err(msg.clone())));
            self.mark_down(&msg).await;
        }
    }

    async fn on_cancel(&mut self, rid: u64) {
        if let Some(i) = self.queue.iter().position(|p| p.rid == rid) {
            let p = self.queue.remove(i).expect("index from position");
            let _ = p.out.send(Ev::Err("cancelled".into()));
            self.publish_counts();
            return;
        }
        let Some(f) = self.inflight.get(&rid) else { return };
        let slot = f.slot;
        let line = serde_json::to_string(&StopLine {
            id: rid,
            slot: self.send_slot.then_some(slot),
            stop: true,
        })
        .map(|l| l + "\n");
        if let (Ok(line), Some(proc)) = (line, self.proc.as_mut()) {
            let _ = proc.stdin.write_all(line.as_bytes()).await;
            let _ = proc.stdin.flush().await;
        }
        // The engine answers with the slot's `done` line; the slot is freed
        // there. A slot whose engine ignores `stop` simply runs to `n`.
    }

    // ------------------------------------------------------------ responses

    async fn on_line(&mut self, line: String) {
        let resp: RespLine = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                // Garbage on the protocol channel means the child is unusable.
                let msg = format!("bad engine response line: {line} ({e})");
                self.mark_down(&msg).await;
                return;
            }
        };
        let Some(f) = self.inflight.get_mut(&resp.id) else {
            // Not a stale-id *discard* in the v1 sense (which required serial
            // operation): ids are unique, so this is a line for a request that
            // already finished — e.g. a token racing a `stop`.
            tracing::debug!("engine line for unknown id {}", resp.id);
            return;
        };
        if let Some(s) = resp.slot {
            if s != f.slot {
                tracing::warn!("engine reported slot {s} for id {} (expected {})", resp.id, f.slot);
            }
        }
        if let Some(err) = resp.error {
            let slot = f.slot;
            let retry = f.warm && f.gen.is_empty();
            if retry {
                // Warm continuation refused before any token (e.g. "context
                // full"): retry cold with the full ids on the same slot.
                tracing::info!(slot, "warm-append refused ({err}); retrying with full reset");
                let f = self.inflight.remove(&resp.id).expect("checked above");
                self.slots[slot].busy = None;
                self.slots[slot].history.clear();
                let p = Pending { rid: resp.id, ids: f.ids, n: f.n, out: f.out };
                self.admit(slot, p).await;
                return;
            }
            self.slots[slot].history.clear(); // state indeterminate after error
            self.finish(resp.id, Some(Ev::Err(EngineRequestError(err).to_string())));
            self.pump().await;
            return;
        }
        if let Some(t) = resp.tok {
            f.gen.push(t);
            let n_out = f.gen.len() as u64;
            let slot = f.slot;
            let alive = f.out.send(Ev::Tok(t)).is_ok();
            let active = self.inflight.len();
            if self.agg_start.is_none() {
                self.agg_start = Some(Instant::now());
                self.agg_toks = 0;
            }
            self.agg_toks += 1;
            let dt = self.agg_start.map(|s| s.elapsed().as_secs_f64()).unwrap_or(0.0);
            let _ = self.events.send(TokenEvent {
                tok_s: if self.agg_toks > 1 && dt > 0.0 {
                    (self.agg_toks - 1) as f64 / dt
                } else {
                    0.0
                },
                hit_rate: *self.status.last_hit.lock().unwrap(),
                n_out,
                slot,
                active,
            });
            if !alive {
                // Client hung up (SSE disconnect): stop paying for it.
                self.on_cancel(resp.id).await;
            }
        }
        if resp.done == Some(true) {
            let f = self.inflight.get(&resp.id).expect("checked above");
            let n_out = resp.n_out.unwrap_or(f.gen.len() as u64);
            let stats = DoneStats {
                n_out,
                prefill_s: resp.prefill_s,
                decode_s: resp.decode_s,
                hit: resp.hit,
            };
            tracing::info!(
                slot = f.slot,
                n_out = stats.n_out,
                prefill_s = stats.prefill_s,
                decode_s = stats.decode_s,
                hit = stats.hit,
                "generation done"
            );
            if let Some(h) = stats.hit {
                *self.status.last_hit.lock().unwrap() = Some(h);
            }
            let slot = f.slot;
            let mut hist = f.ids.clone();
            hist.extend_from_slice(&f.gen);
            self.slots[slot].history = hist;
            self.finish(resp.id, Some(Ev::Done(stats)));
            self.pump().await;
        }
    }

    /// Retire a request: emit its terminal event and free its slot.
    fn finish(&mut self, rid: u64, ev: Option<Ev>) {
        let Some(f) = self.inflight.remove(&rid) else { return };
        if let Some(ev) = ev {
            let _ = f.out.send(ev);
        }
        self.tick += 1;
        self.slots[f.slot].busy = None;
        self.slots[f.slot].last_used = self.tick;
        if self.inflight.is_empty() {
            self.agg_start = None;
            self.agg_toks = 0;
        }
        self.publish_counts();
    }

    /// Admit as many queued requests as there are free slots.
    async fn pump(&mut self) {
        loop {
            if self.queue.is_empty() {
                return;
            }
            // Choose the slot for the *head* of the queue (FIFO fairness),
            // but let it take the slot that warm-matches it.
            let Some(slot) = self.pick_slot(&self.queue[0].ids) else { return };
            let p = self.queue.pop_front().expect("non-empty");
            self.publish_counts();
            self.admit(slot, p).await;
        }
    }

    fn fail_queue(&mut self, msg: &str) {
        for p in self.queue.drain(..) {
            let _ = p.out.send(Ev::Err(msg.to_string()));
        }
        self.publish_counts();
    }

    fn publish_counts(&self) {
        self.status.slots.store(self.slots.len() as u64, Ordering::SeqCst);
        self.status.busy.store(self.inflight.len() as u64, Ordering::SeqCst);
        self.status.queued.store(self.queue.len() as u64, Ordering::SeqCst);
    }

    // ------------------------------------------------------------ lifecycle

    async fn spawn(&mut self) -> Result<()> {
        let mut cmd = if let Some(cmdline) = &self.cfg.engine_cmd {
            let mut parts = cmdline.split_whitespace();
            let prog = parts.next().context("empty engine_cmd")?;
            let mut c = Command::new(prog);
            c.args(parts);
            c
        } else {
            let mut c = Command::new(&self.engine_bin);
            c.arg("--serve");
            c
        };
        cmd.env("SNAP", &self.model_dir)
            .env("QCACHE", self.cfg.qcache.to_string())
            // v2 hint: how many slots the daemon is willing to drive. An
            // engine may use it to size its slot table (tt_kimi.sh maps it to
            // KIMI_SLOTS); v1 engines ignore an unknown env var.
            .env("OVERHANG_MAX_BATCH", self.cfg.max_batch.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        tracing::info!("spawning engine: {:?}", cmd.as_std());
        let mut child = cmd.spawn().context("failed to spawn engine")?;

        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");

        // Forward engine stderr (stats/logs) to tracing.
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                tracing::info!(target: "engine", "{line}");
            }
        });

        let mut lines: Lines<BufReader<ChildStdout>> = BufReader::new(stdout).lines();
        let ready_line = tokio::time::timeout(
            Duration::from_secs(self.cfg.ready_timeout_s),
            lines.next_line(),
        )
        .await
        .context("timed out waiting for engine ready line")?
        .context("reading engine ready line")?
        .context("engine exited before printing ready line")?;
        let ready: ReadyLine = serde_json::from_str(&ready_line)
            .with_context(|| format!("bad engine ready line: {ready_line}"))?;
        if !ready.ready {
            bail!("engine reported ready:false");
        }
        let adv = ready.slots.unwrap_or(1).max(1);
        let n_slots = adv.min(self.cfg.max_batch.max(1));
        self.send_slot = adv > 1;
        self.slots = (0..n_slots).map(|_| Slot::default()).collect();
        tracing::info!(
            "engine ready, model={} slots={} (engine advertises {adv}, max_batch {})",
            ready.model,
            n_slots,
            self.cfg.max_batch
        );

        // Drain stdout forever into the actor's mailbox.
        let tx = self.self_tx.clone();
        let reader = tokio::spawn(async move {
            loop {
                match lines.next_line().await {
                    Ok(Some(l)) => {
                        if l.trim().is_empty() {
                            continue;
                        }
                        if tx.send(Cmd::Line(l)).is_err() {
                            return;
                        }
                    }
                    Ok(None) | Err(_) => {
                        let _ = tx.send(Cmd::Eof);
                        return;
                    }
                }
            }
        });

        *self.status.model.lock().unwrap() = Some(ready.model);
        self.status.up.store(true, Ordering::SeqCst);
        self.proc = Some(Proc { child, stdin, reader });
        self.publish_counts();
        Ok(())
    }

    /// Kill the engine child and wait for it to exit so its memory is actually
    /// released before anything else (notably a swap-in spawn) starts
    /// allocating. The next request cold-starts it again (lazy respawn).
    async fn eject(&mut self) -> bool {
        let had = self.proc.is_some();
        self.fail_all("engine ejected");
        if let Some(mut p) = self.proc.take() {
            let _ = p.child.start_kill();
            // SIGKILL can't be caught; wait() returning is the kernel
            // confirming teardown. No timeout — one would silently
            // reintroduce the double-residency this exists to prevent.
            let _ = p.child.wait().await;
            p.reader.abort();
        }
        self.status.up.store(false, Ordering::SeqCst);
        *self.status.model.lock().unwrap() = None;
        self.reset_slots();
        if had {
            tracing::info!("engine ejected");
        }
        had
    }

    async fn mark_down(&mut self, why: &str) {
        if self.proc.is_none() {
            return;
        }
        // Drop relies on kill_on_drop; no wait needed — the child has almost
        // always already died here, and respawn is lazy (next request),
        // unlike the eject-then-spawn in load where double-residency bites.
        self.proc = None;
        self.status.up.store(false, Ordering::SeqCst);
        self.fail_all(why);
        self.reset_slots();
        tracing::warn!("engine marked down ({why}); will restart lazily on next request");
    }

    fn fail_all(&mut self, msg: &str) {
        let ids: Vec<u64> = self.inflight.keys().copied().collect();
        for id in ids {
            self.finish(id, Some(Ev::Err(msg.to_string())));
        }
        self.fail_queue(msg);
    }

    fn reset_slots(&mut self) {
        // Fresh process = empty engine state on every slot.
        self.slots = vec![Slot::default()];
        self.send_slot = false;
        self.publish_counts();
    }

    /// Switch to another container: eject the current engine, spawn eagerly on
    /// the new one so failures surface here (not on the next chat). On spawn
    /// failure the previous container selection is restored, so the next
    /// request lazily respawns the previous model.
    async fn load(&mut self, model_dir: std::path::PathBuf, engine_bin: String) -> Result<String> {
        let prev = (self.model_dir.clone(), self.engine_bin.clone());
        self.eject().await;
        self.model_dir = model_dir;
        self.engine_bin = engine_bin;
        if let Err(e) = self.spawn().await {
            (self.model_dir, self.engine_bin) = prev;
            tracing::warn!("load failed, reverted to previous container: {e:#}");
            return Err(e);
        }
        Ok(self.status.model.lock().unwrap().clone().unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use std::path::PathBuf;

    const GOOD: &str = "tests/fixtures/models/mock";

    /// Engine driven by the python mock (cwd during `cargo test` is daemon/).
    /// The mock exits before the ready line for containers named *_bad.
    fn test_engine_cfg(cmd: &str, max_batch: usize, max_queue: usize) -> Config {
        Config {
            engine_bin: "unused".into(),
            engine_cmd: Some(cmd.into()),
            model_dir: PathBuf::from(GOOD),
            qcache: 96,
            port: 0,
            tokenizer: PathBuf::from("tests/fixtures/tokenizer.json"),
            engines: Default::default(),
            max_batch,
            max_queue,
            request_timeout_s: 60,
            ready_timeout_s: 60,
        }
    }

    fn engine(cmd: &str, max_batch: usize, max_queue: usize) -> (EngineHandle, Arc<SharedStatus>) {
        let cfg = Arc::new(test_engine_cfg(cmd, max_batch, max_queue));
        let status = Arc::new(SharedStatus::default());
        let (events, _rx) = broadcast::channel(1024);
        (EngineHandle::new(cfg, status.clone(), events), status)
    }

    fn v1() -> (EngineHandle, Arc<SharedStatus>) {
        engine("python3 tests/mock_engine.py", 32, 8)
    }

    /// v2 mock: N slots, `delay` seconds per token per slot.
    fn v2(slots: usize, delay: &str, max_batch: usize, max_queue: usize)
        -> (EngineHandle, Arc<SharedStatus>)
    {
        let cmd = format!(
            "env MOCK_SLOTS={slots} MOCK_DELAY={delay} MOCK_NTOK=8 python3 tests/mock_engine.py"
        );
        engine(&cmd, max_batch, max_queue)
    }

    /// Drain one request to completion, returning its tokens.
    async fn run(e: &EngineHandle, rid: u64, ids: Vec<u32>, n: u64) -> Result<Vec<u32>, String> {
        let mut rx = e.generate(rid, ids, n);
        let mut out = Vec::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                Ev::Tok(t) => out.push(t),
                Ev::Done(_) => return Ok(out),
                Ev::Err(e) => return Err(e),
                Ev::Busy => return Err("busy".into()),
            }
        }
        Err("stream ended without a terminal event".into())
    }

    #[tokio::test]
    async fn v1_engine_still_works() {
        let (e, status) = v1();
        assert_eq!(run(&e, 1, vec![1, 2, 3], 4).await.unwrap(), vec![9906, 11, 220]);
        assert_eq!(status.slots.load(Ordering::SeqCst), 1, "v1 engine = one slot");
        assert_eq!(status.model.lock().unwrap().as_deref(), Some("mock"));
    }

    #[tokio::test]
    async fn load_failure_rolls_back_container() {
        let (e, status) = v1();
        assert_eq!(e.load(PathBuf::from(GOOD), "unused".into()).await.unwrap(), "mock");
        assert!(e.load(PathBuf::from("container_bad"), "unused".into()).await.is_err());
        assert_eq!(e.probe().await.model_dir, PathBuf::from(GOOD), "selection must revert");
        assert!(!status.up.load(Ordering::SeqCst));
        // Lazy respawn on the rolled-back container serves the next request.
        assert_eq!(run(&e, 1, vec![1, 2, 3], 4).await.unwrap().len(), 3);
        assert_eq!(status.model.lock().unwrap().as_deref(), Some("mock"));
    }

    #[tokio::test]
    async fn load_failure_with_no_prior_engine() {
        let (e, _s) = v1();
        assert!(e.load(PathBuf::from("container_bad"), "unused".into()).await.is_err());
        assert_eq!(e.probe().await.model_dir, PathBuf::from(GOOD), "reverts to config default");
        assert_eq!(e.load(PathBuf::from(GOOD), "unused".into()).await.unwrap(), "mock");
    }

    #[tokio::test]
    async fn warm_append_reuses_prefix() {
        let (e, _s) = v1();
        run(&e, 1, vec![1, 2, 3], 4).await.unwrap();
        assert_eq!(e.probe().await.histories[0], vec![1, 2, 3, 9906, 11, 220]);
        // extending the history exactly -> warm append of just the suffix
        let mut ids = e.probe().await.histories[0].clone();
        ids.extend([7, 8]);
        assert_eq!(run(&e, 2, ids.clone(), 4).await.unwrap().len(), 3);
        let h = e.probe().await.histories[0].clone();
        assert_eq!(h.len(), ids.len() + 3);
        assert_eq!(&h[..ids.len()], &ids[..]);
        // unrelated ids -> cold reset, history rebuilt from scratch
        run(&e, 3, vec![42], 4).await.unwrap();
        assert_eq!(e.probe().await.histories[0], vec![42, 9906, 11, 220]);
        // eject clears engine state tracking
        e.eject().await;
        assert!(e.probe().await.histories[0].is_empty());
    }

    #[tokio::test]
    async fn eject_waits_for_exit() {
        let (e, status) = v1();
        e.load(PathBuf::from(GOOD), "unused".into()).await.unwrap();
        assert!(e.eject().await);
        assert!(!e.probe().await.up);
        assert!(!status.up.load(Ordering::SeqCst));
        assert!(!e.eject().await, "second eject is a no-op");
    }

    // ------------------------------------------------------------ v2 slots

    #[tokio::test]
    async fn v2_engine_advertises_slots() {
        let (e, status) = v2(8, "0.001", 32, 8);
        run(&e, 1, vec![5, 5, 5], 8).await.unwrap();
        assert_eq!(status.slots.load(Ordering::SeqCst), 8);
        assert_eq!(e.probe().await.histories.len(), 8);
    }

    #[tokio::test]
    async fn max_batch_caps_engine_slots() {
        let (e, status) = v2(8, "0.001", 3, 8);
        run(&e, 1, vec![5, 5, 5], 8).await.unwrap();
        assert_eq!(status.slots.load(Ordering::SeqCst), 3, "min(engine slots, max_batch)");
    }

    /// (a) N concurrent completions each return exactly what they return
    /// alone. The mock's tokens are a pure function of the slot context, so
    /// any cross-slot contamination changes the output.
    #[tokio::test]
    async fn concurrent_completions_are_isolated() {
        let prompts: Vec<Vec<u32>> = (0..8u32).map(|i| vec![100 + i, 7, 42, i * 31]).collect();

        // phase 1: one at a time
        let (e1, _s) = v2(8, "0.001", 8, 32);
        let mut alone = Vec::new();
        for (i, p) in prompts.iter().enumerate() {
            alone.push(run(&e1, i as u64 + 1, p.clone(), 8).await.unwrap());
        }
        for a in &alone {
            assert_eq!(a.len(), 8);
        }
        assert!(alone.windows(2).all(|w| w[0] != w[1]), "prompts must differ in output");

        // phase 2: all at once
        let (e2, _s) = v2(8, "0.02", 8, 32);
        let mut tasks = Vec::new();
        for (i, p) in prompts.iter().enumerate() {
            let e = e2.clone();
            let p = p.clone();
            tasks.push(tokio::spawn(async move { run(&e, i as u64 + 1, p, 8).await }));
        }
        for (i, t) in tasks.into_iter().enumerate() {
            let got = t.await.unwrap().unwrap();
            assert_eq!(got, alone[i], "slot {i} contaminated by its neighbours");
        }
    }

    /// Concurrent means concurrent: 8 requests of 8 tokens at 50 ms/token must
    /// finish in roughly one request's time, not eight.
    #[tokio::test]
    async fn concurrent_requests_do_not_serialise() {
        let (e, _s) = v2(8, "0.05", 8, 32);
        // warm the spawn out of the measurement
        run(&e, 999, vec![1, 1, 1], 8).await.unwrap();
        let t0 = Instant::now();
        let mut tasks = Vec::new();
        for i in 0..8u64 {
            let e = e.clone();
            tasks.push(tokio::spawn(async move {
                run(&e, i + 1, vec![200 + i as u32, 3], 8).await
            }));
        }
        for t in tasks {
            t.await.unwrap().unwrap();
        }
        let el = t0.elapsed();
        assert!(el < Duration::from_millis(1600), "8x8 tokens took {el:?}; serial would be ~3.2 s");
    }

    /// (c) a slow slot must not hold up the others.
    #[tokio::test]
    async fn slow_slot_does_not_block_others() {
        let (e, _s) = v2(8, "0.02", 8, 32);
        let slow = {
            let e = e.clone();
            // 31337 in the prompt makes the mock run that slot at 0.5 s/token
            tokio::spawn(async move { run(&e, 1, vec![31337, 1], 8).await })
        };
        tokio::time::sleep(Duration::from_millis(50)).await;
        let t0 = Instant::now();
        let mut fast = Vec::new();
        for i in 0..4u64 {
            let e = e.clone();
            fast.push(tokio::spawn(async move { run(&e, 10 + i, vec![300 + i as u32, 9], 8).await }));
        }
        for f in fast {
            f.await.unwrap().unwrap();
        }
        let el = t0.elapsed();
        assert!(!slow.is_finished(), "slow request should still be running");
        assert!(el < Duration::from_millis(1500), "fast requests waited on the slow slot ({el:?})");
        assert_eq!(slow.await.unwrap().unwrap().len(), 8);
    }

    /// Beyond max_batch requests queue; beyond max_queue they are refused.
    #[tokio::test]
    async fn queue_then_busy() {
        let (e, _s) = v2(8, "0.05", 2, 2);
        let mut tasks = Vec::new();
        for i in 0..8u64 {
            let e = e.clone();
            tasks.push(tokio::spawn(async move { run(&e, i + 1, vec![400 + i as u32], 8).await }));
        }
        let mut busy = 0;
        let mut ok = 0;
        for t in tasks {
            match t.await.unwrap() {
                Ok(v) => { assert_eq!(v.len(), 8); ok += 1 }
                Err(e) if e == "busy" => busy += 1,
                Err(e) => panic!("unexpected error: {e}"),
            }
        }
        assert!(ok >= 4, "max_batch + max_queue = 4 must be served, got {ok}");
        assert!(busy > 0, "queue overflow must report Busy (503)");
    }

    /// (b) v1 engines keep working under concurrent load: the daemon holds
    /// exactly one slot for them, so requests queue and each is correct.
    #[tokio::test]
    async fn v1_engine_serialises_but_serves_all() {
        let (e, status) = v1();
        run(&e, 1, vec![1], 4).await.unwrap(); // force spawn
        assert_eq!(status.slots.load(Ordering::SeqCst), 1);
        let mut tasks = Vec::new();
        for i in 0..4u64 {
            let e = e.clone();
            tasks.push(tokio::spawn(async move { run(&e, i + 10, vec![500 + i as u32], 4).await }));
        }
        for t in tasks {
            assert_eq!(t.await.unwrap().unwrap(), vec![9906, 11, 220]);
        }
    }

    /// Warm-append must be per slot: a follow-up turn is routed back to the
    /// slot holding its history, and produces exactly what a cold request
    /// with the full ids would.
    #[tokio::test]
    async fn per_slot_warm_append_matches_cold() {
        let (e, _s) = v2(4, "0.001", 4, 32);
        let a0 = run(&e, 1, vec![11, 12], 8).await.unwrap();
        let b0 = run(&e, 2, vec![21, 22], 8).await.unwrap();
        // full contexts after turn 1
        let mut ca: Vec<u32> = vec![11, 12];
        ca.extend(&a0);
        ca.push(13);
        let mut cb: Vec<u32> = vec![21, 22];
        cb.extend(&b0);
        cb.push(23);
        // turn 2 on both, concurrently -- each must land on its own slot
        let (ta, tb) = {
            let (e1, e2) = (e.clone(), e.clone());
            let (ca2, cb2) = (ca.clone(), cb.clone());
            (
                tokio::spawn(async move { run(&e1, 3, ca2, 8).await }),
                tokio::spawn(async move { run(&e2, 4, cb2, 8).await }),
            )
        };
        let (ra, rb) = (ta.await.unwrap().unwrap(), tb.await.unwrap().unwrap());
        // cold reference on a fresh engine
        let (e3, _s) = v2(4, "0.001", 4, 32);
        assert_eq!(ra, run(&e3, 1, ca, 8).await.unwrap(), "warm append changed slot A's output");
        assert_eq!(rb, run(&e3, 2, cb, 8).await.unwrap(), "warm append changed slot B's output");
    }

    /// An engine that dies mid-flight must fail EVERY in-flight request (not
    /// hang them), and the next request must respawn it cleanly.
    #[tokio::test]
    async fn engine_death_fails_all_inflight_then_recovers() {
        let cmd = "env MOCK_SLOTS=8 MOCK_DELAY=0.02 MOCK_NTOK=20 MOCK_DIE_AFTER=6 \
                   python3 tests/mock_engine.py";
        let (e, status) = engine(cmd, 8, 32);
        let mut tasks = Vec::new();
        for i in 0..4u64 {
            let e = e.clone();
            tasks.push(tokio::spawn(async move { run(&e, i + 1, vec![700 + i as u32], 20).await }));
        }
        let mut failed = 0;
        for t in tasks {
            if t.await.unwrap().is_err() {
                failed += 1;
            }
        }
        assert_eq!(failed, 4, "every in-flight request must be failed, not dropped");
        assert!(!status.up.load(Ordering::SeqCst));
        assert_eq!(status.busy.load(Ordering::SeqCst), 0, "slots must be released");
        // the mock's crash counter resets with the process, so the retry works
        let out = run(&e, 99, vec![1, 2, 3], 4).await.unwrap();
        assert_eq!(out.len(), 4);
        assert!(status.up.load(Ordering::SeqCst));
    }

    /// A v1 engine must never see a `slot` key on the wire; a v2 one always
    /// does. This is the whole of v1 compatibility on the request side.
    #[test]
    fn slot_key_only_for_v2() {
        let ids = [1u32, 2];
        let v1 = serde_json::to_string(&RequestLine {
            id: 1, slot: None, ids: &ids, n: 4, reset: true }).unwrap();
        assert_eq!(v1, r#"{"id":1,"ids":[1,2],"n":4,"reset":true}"#);
        let v2 = serde_json::to_string(&RequestLine {
            id: 1, slot: Some(3), ids: &ids, n: 4, reset: true }).unwrap();
        assert!(v2.contains(r#""slot":3"#), "{v2}");
        let stop1 = serde_json::to_string(&StopLine { id: 7, slot: None, stop: true }).unwrap();
        assert_eq!(stop1, r#"{"id":7,"stop":true}"#);
    }

    /// Slot choice: warm prefix wins; otherwise a virgin slot is taken before
    /// a slot holding someone else's conversation.
    #[tokio::test]
    async fn slot_choice_prefers_warm_then_virgin() {
        let (e, _s) = v2(3, "0.001", 3, 32);
        // fill slot A with a conversation
        let a = run(&e, 1, vec![11, 12], 8).await.unwrap();
        let h = e.probe().await.histories;
        let used: Vec<usize> = (0..3).filter(|&i| !h[i].is_empty()).collect();
        assert_eq!(used.len(), 1, "one slot used so far");
        // an unrelated prompt must land on a VIRGIN slot, not evict the warm one
        run(&e, 2, vec![99, 98], 8).await.unwrap();
        let h = e.probe().await.histories;
        let mut ctx: Vec<u32> = vec![11, 12];
        ctx.extend(&a);
        assert!(h.contains(&ctx), "the first conversation must survive: {h:?}");
        // its follow-up must go back to that same slot (warm append)
        let mut ids = ctx.clone();
        ids.push(13);
        run(&e, 3, ids.clone(), 8).await.unwrap();
        let h = e.probe().await.histories;
        assert!(
            h.iter().any(|x| x.len() > ids.len() && x[..ids.len()] == ids[..]),
            "follow-up did not extend the warm slot: {h:?}"
        );
    }

    /// Cancel frees the slot and terminates the stream.
    #[tokio::test]
    async fn cancel_stops_a_generation() {
        let (e, _s) = v2(4, "0.2", 4, 32);
        let mut rx = e.generate(1, vec![77, 78], 8);
        assert!(matches!(rx.recv().await, Some(Ev::Tok(_))));
        e.cancel(1);
        let mut sawterm = false;
        while let Some(ev) = rx.recv().await {
            if matches!(ev, Ev::Done(_) | Ev::Err(_)) {
                sawterm = true;
                break;
            }
        }
        assert!(sawterm, "cancel must produce a terminal event");
        assert_eq!(e.probe().await.busy, 0, "cancel must free the slot");
    }
}
