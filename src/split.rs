//! One model across two machines (docs/cluster.md): the first layers run here, the rest on a
//! worker (`oxinfer split-worker`), the hidden states of each pass crossing the link.
//!
//! The front (the engine option `split=HOST:PORT`) loads the embeddings and layers `0..k` of a
//! Qwen-path model ([`crate::qwen::QwenModel`]) or of a GLM-5.3 one
//! ([`crate::glm5::Glm5Model`]), the worker layers `k..L`, the final norm and the LM head. Each
//! side keeps the caches of its own layers. A pass on the front ends with the residual stream
//! after layer `k - 1`, sent to the worker as raw `f32` rows (little-endian, as the host holds
//! them: nothing is rounded on the way, so both halves compute what one machine would); the
//! worker answers with the logits, or the final hidden states, the caller asked for. A row is
//! what the model's layers pass each other for one token: the hidden state, or GLM-5.3-Flash's
//! four hyper-connection copies of it. What else layer `k` needs of the layers before it rides
//! behind the rows (GLM-5.3: the indexer's choice a "shared" layer reuses).
//! A prompt chunk nothing reads the hidden states of is not waited for: the front starts the
//! next chunk while the worker runs this one (the answers are read, in order, before the next
//! one that is needed).
//!
//! The link is plain TCP with a shared key (no TLS: see docs/cluster.md), one connection per
//! session, which lives on the worker for as long as its connection. Every pass names the
//! position it starts at, and the worker cuts its session back to there first: a session
//! rewound on the front needs no message of its own.
//!
//! Which kernels a quantized matmul takes is not decided by the model and the pass alone: the
//! thread that runs it says whether it is reading a prompt, which prefill GEMM is selected and
//! up to how many tokens the decode kernels run (`crate::kernels::PassKernels`). The front's
//! answer goes with every pass and every request for logits, and the worker runs its half under
//! it, whatever its own process has set.
//!
//! Wire format (integers little-endian). Hello: `OXSPLIT3`, the key (`u32` length, bytes),
//! seven `u64`: hidden size, vocabulary, layers, checkpoint bytes, floats per row, session id
//! (0: none), the session to copy (0: a new one). Answered with `u32` status, `u32` message
//! length, the message, and `u64` `k`. Then requests: `u32` op, `u32` flags (bits 0-1 the entry
//! point, 2 logits wanted, 3-4 the rows wanted, 8-16 the kernels of the pass), `u64` position,
//! `u32` tokens, `u32` spans, `u64` aux, the vision spans (three `u64` each), the rows (`tokens
//! x row` `f32`; `tokens x hidden` for the head alone) and, for a pass, `aux` bytes of what
//! else the model sends; each answered with `u32` status, `u32` message length, `u64` position,
//! `u32` rows, `u32` logits, the message, the rows and the logits.
//!
//! Another architecture joins by implementing `Tail` for its model (the worker's side of a
//! pass), sending its front's passes through `Sess`, and naming itself in [`plan`] and
//! [`Worker::start`].

use crate::glm5::{Glm5Config, Glm5Model};
use crate::qwen::{QwenModel, VisionSpan};
use anyhow::{Context, Result, anyhow, bail};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

/// (`OXSPLIT2` workers did not read the kernels of a pass: the two do not pair.)
const MAGIC: &[u8; 8] = b"OXSPLIT3";
/// Where a request's flags hold [`crate::kernels::PassKernels::bits`].
const KERNELS_SHIFT: u32 = 8;
const OP_RUN: u32 = 1;
const OP_LOGITS: u32 = 2;
const OP_CHECKPOINT: u32 = 3;
/// The longest a connection to the worker may take to open.
const CONNECT: Duration = Duration::from_secs(5);
/// The longest key and error message read.
const MAX_TEXT: usize = 4096;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the two halves talk over: a TCP connection, or a cluster member's authenticated link.
pub trait Stream: Read + Write + Send {}
impl<T: Read + Write + Send> Stream for T {}

/// How a front reaches its worker when that is not a `HOST:PORT` to connect to: the server's
/// cluster gives one per split model (`split=cluster:NAME`, [`set_dialer`]).
pub trait Dial: Send + Sync {
    /// A new connection to the worker, ready for the hello.
    fn open(&self) -> Result<Box<dyn Stream>>;
    /// The worker stopped answering (called at each failure): the model has to be set up again.
    fn failed(&self, _why: &str) {}
}

fn dialers() -> &'static Mutex<HashMap<String, Arc<dyn Dial>>> {
    static D: std::sync::OnceLock<Mutex<HashMap<String, Arc<dyn Dial>>>> = std::sync::OnceLock::new();
    D.get_or_init(Default::default)
}

/// Names a way to reach a worker: the engine option `split=cluster:NAME` then uses it. `None`
/// forgets the name.
pub fn set_dialer(name: &str, dial: Option<Arc<dyn Dial>>) {
    match dial {
        Some(d) => lock(dialers()).insert(name.to_string(), d),
        None => lock(dialers()).remove(name),
    };
}

/// The prefix of a [`set_dialer`] name in the `split` option.
pub const CLUSTER_PREFIX: &str = "cluster:";

/// The longest the worker may take to load its layers or answer a pass (`OXINFER_SPLIT_TIMEOUT`, seconds; default
/// 1800: a first pass pages its half of the weights in from disk).
pub(crate) fn answer_timeout() -> Duration {
    let secs = std::env::var("OXINFER_SPLIT_TIMEOUT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1800);
    Duration::from_secs(secs)
}

/// Which of the model's entry points a pass came through: the worker takes the same one (a
/// Qwen-path model's entry points differ in the plans they may take on a device). What the
/// front's thread adds to the choice of kernels crosses beside it
/// ([`crate::kernels::PassKernels`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Entry {
    /// [`QwenModel::forward`].
    Forward = 0,
    /// [`QwenModel::forward_hidden_mm`].
    Hidden = 1,
    /// [`QwenModel::prefill_hidden`].
    Prefill = 2,
}

/// The worker's half of a pass, as [`Tail::run`] takes it.
pub(crate) struct Pass<'p> {
    /// The position the pass starts at.
    pub pos: usize,
    pub t: usize,
    /// The residual stream the front's layers ended with (`t` rows).
    pub rows: Vec<f32>,
    pub spans: &'p [VisionSpan],
    /// What else the front's model sent (see the model's `Tail`).
    pub extra: &'p [u8],
    pub entry: Entry,
    /// The logits after the last row are wanted.
    pub logits: bool,
    pub want: Rows,
}

/// The last layers of a model, as a worker serves them.
pub(crate) trait Tail: Sync + 'static {
    /// A session of these layers; a copy goes its own way.
    type Sess: Clone + Send + 'static;
    fn new_session(&self) -> Self::Sess;
    /// The position of the session's next token.
    fn position(&self, sess: &Self::Sess) -> usize;
    /// Takes a checkpoint of the session's position, keeping at most `max`, as the front's
    /// session does of its own.
    fn checkpoint(&self, sess: &mut Self::Sess, max: usize);
    /// The LM head: `t` rows of final hidden states to `t` rows of logits.
    fn head(&self, hidden: &[f32], t: usize) -> Vec<f32>;
    /// Runs a pass (a session further than its position goes back to it first): the final
    /// hidden states and the logits it asks for.
    fn run(&self, sess: &mut Self::Sess, pass: Pass) -> Result<(Vec<f32>, Vec<f32>)>;
}

/// The final hidden states a pass's caller wants back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rows {
    None = 0,
    Last = 1,
    All = 2,
}

/// What tells two copies of a model apart, as far as a file's size and the configuration go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Meta {
    pub hidden: u64,
    pub vocab: u64,
    pub layers: u64,
    pub bytes: u64,
    /// Floats per token of the residual stream that crosses the link.
    pub row: u64,
}

/// What cutting a model between two layers weighs on each side.
#[derive(Clone, Debug, Default)]
pub(crate) struct Cuts {
    /// What the front holds beside its layers (the embeddings), in bytes.
    pub front: u64,
    /// What the worker holds beside its layers (the LM head).
    pub tail: u64,
    /// Each layer's bytes (what a side holds).
    pub held: Vec<u64>,
    /// Each layer's work per token: its bytes once per run of it (GLM-5.4's looped layers once
    /// per cycle; a decode step reads them that many times). `held` when empty.
    pub work: Vec<u64>,
    /// The cuts that cannot be made: a range of layers that must stay on one side (GLM-5.4's
    /// looped region: the cut may be before its first layer or after its last).
    pub whole: Option<std::ops::Range<usize>>,
}

impl Cuts {
    /// Cut by the bytes of each layer alone (`layers[l]` for layer `l`).
    pub fn bytes(front: u64, layers: &[u64], tail: u64) -> Self {
        Self {
            front,
            tail,
            held: layers.to_vec(),
            ..Default::default()
        }
    }

    /// The layers of a GLM-5.3 / GLM-5.4 checkpoint of these weights (GLM-5.4: its looped
    /// layers run once per cycle, and stay on one side).
    pub fn glm5(b: &crate::glm5::WeightBytes, cfg: &Glm5Config) -> Self {
        let mut c = Self::bytes(b.embed, &b.layers, b.head);
        if let Some(lp) = &cfg.looped {
            let r = lp.region();
            c.work = c
                .held
                .iter()
                .enumerate()
                .map(|(l, &x)| if r.contains(&l) { x * lp.cycles as u64 } else { x })
                .collect();
            c.whole = Some(r);
        }
        c
    }

    /// Whether the worker may start at layer `k` (a layer on each side, none of a range that
    /// stays whole on both).
    pub fn allows(&self, k: usize) -> bool {
        k >= 1 && k < self.held.len() && self.whole.as_ref().is_none_or(|r| k <= r.start || k >= r.end)
    }

    fn work(&self) -> &[u64] {
        if self.work.is_empty() { &self.held } else { &self.work }
    }

    /// The front's and the worker's bytes held and work per token when the worker starts at
    /// layer `k` (the embeddings and the head counted as held and as work, as their bytes).
    fn sides(&self, k: usize) -> ((u64, u64), (u64, u64)) {
        let (held, work) = (&self.held, self.work());
        let hb: u64 = held[..k].iter().sum();
        let wb: u64 = work[..k].iter().sum();
        let (ha, wa) = (held.iter().sum::<u64>(), work.iter().sum::<u64>());
        ((self.front + hb, self.tail + ha - hb), (self.front + wb, self.tail + wa - wb))
    }
}

/// The first layer of the second side when the model is cut by weight ([`Cuts`]): the allowed
/// cut whose larger side does the least work per token (by bytes, GLM-5.4's looped layers
/// counted once per cycle; the earliest of equals). None when no cut is allowed.
pub(crate) fn balanced_cut(c: &Cuts) -> Option<usize> {
    let mut best: Option<(u64, usize)> = None;
    for k in (1..c.held.len()).filter(|&k| c.allows(k)) {
        let (_, (f, t)) = c.sides(k);
        let larger = f.max(t);
        if best.is_none_or(|b| larger < b.0) {
            best = Some((larger, k));
        }
    }
    best.map(|b| b.1)
}

fn f32_bytes(v: &[f32]) -> std::borrow::Cow<'_, [u8]> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: f32 has no padding and any alignment suits u8; the length is in bytes.
        std::borrow::Cow::Borrowed(unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) })
    }
    #[cfg(not(target_endian = "little"))]
    {
        std::borrow::Cow::Owned(v.iter().flat_map(|f| f.to_le_bytes()).collect())
    }
}

fn read_f32s(r: &mut (impl Read + ?Sized), n: usize) -> std::io::Result<Vec<f32>> {
    let mut v = vec![0f32; n];
    #[cfg(target_endian = "little")]
    {
        // SAFETY: as in `f32_bytes`; every bit pattern is a valid f32.
        let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), n * 4) };
        r.read_exact(b)?;
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut b = vec![0u8; n * 4];
        r.read_exact(&mut b)?;
        for (f, c) in v.iter_mut().zip(b.chunks_exact(4)) {
            *f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
    }
    Ok(v)
}

fn read_u32(r: &mut (impl Read + ?Sized)) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut (impl Read + ?Sized)) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_text(r: &mut (impl Read + ?Sized), n: usize) -> std::io::Result<String> {
    if n > MAX_TEXT {
        return Err(std::io::Error::other("text too long"));
    }
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

/// A header and its payload: one write when small (a decode step's row), so that the pass
/// leaves in one segment train.
fn send(s: &mut dyn Stream, mut head: Vec<u8>, payload: &[&[u8]]) -> std::io::Result<()> {
    let n: usize = payload.iter().map(|p| p.len()).sum();
    if n <= 256 << 10 {
        for p in payload {
            head.extend_from_slice(p);
        }
        return s.write_all(&head);
    }
    s.write_all(&head)?;
    for p in payload {
        s.write_all(p)?;
    }
    Ok(())
}

// ---- the front ---------------------------------------------------------------------------------

/// What a pass was answered with.
pub(crate) struct Reply {
    pub rows: Vec<f32>,
    pub logits: Vec<f32>,
}

/// The worker as the front's model knows it.
pub struct Client {
    addr: String,
    key: String,
    /// Set for `split=cluster:NAME`.
    dial: Option<Arc<dyn Dial>>,
    meta: Meta,
    /// The first layer the worker runs: this side loads the layers before it.
    k: usize,
    next: AtomicU64,
    /// The connection the head-only requests take ([`Client::logits`]).
    control: Mutex<Option<Conn>>,
}

struct Conn {
    s: Box<dyn Stream>,
    /// Answers not read yet (passes nothing waited for).
    pending: usize,
}

impl Conn {
    fn reply(&mut self) -> Result<Reply> {
        let s = &mut *self.s;
        let status = read_u32(s)?;
        let msg_len = read_u32(s)? as usize;
        let _pos = read_u64(s)?;
        let n_rows = read_u32(s)? as usize;
        let n_logits = read_u32(s)? as usize;
        let msg = read_text(s, msg_len)?;
        if status != 0 {
            bail!("{msg}");
        }
        Ok(Reply {
            rows: read_f32s(s, n_rows)?,
            logits: read_f32s(s, n_logits)?,
        })
    }

    /// Reads the answers of the passes not waited for.
    fn drain(&mut self) -> Result<()> {
        while self.pending > 0 {
            self.pending -= 1;
            self.reply()?;
        }
        Ok(())
    }
}

impl Client {
    /// Connects to the worker at `addr` and checks that it holds the same model; the layers it
    /// runs are from [`Client::k`] on.
    pub(crate) fn connect(addr: &str, key: &str, meta: Meta) -> Result<Arc<Client>> {
        let dial =
            match addr.strip_prefix(CLUSTER_PREFIX) {
                Some(name) => Some(lock(dialers()).get(name).cloned().with_context(|| {
                    format!("split: no cluster link named {name:?} (split=cluster:... is set up by the server's cluster)")
                })?),
                None => None,
            };
        if key.is_empty() && dial.is_none() {
            bail!("split: the worker's key is needed (split_key=KEY, or OXINFER_SPLIT_KEY)");
        }
        // Session ids of this front: unlikely to meet another front's on the same worker.
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |d| d.as_nanos() as u64)
            ^ ((std::process::id() as u64) << 32);
        let mut c = Client {
            addr: addr.to_string(),
            key: if dial.is_some() { String::new() } else { key.to_string() },
            dial,
            meta,
            k: 0,
            next: AtomicU64::new(seed | 1),
            control: Mutex::new(None),
        };
        let (conn, k) = c.open(0, 0)?;
        if k == 0 || k as u64 >= meta.layers {
            bail!(
                "split: the worker at {addr} runs the layers from {k} on, of {}: nothing is left for one side",
                meta.layers
            );
        }
        c.k = k;
        c.control = Mutex::new(Some(conn));
        Ok(Arc::new(c))
    }

    /// The first layer the worker runs.
    pub fn k(&self) -> usize {
        self.k
    }

    pub fn addr(&self) -> &str {
        &self.addr
    }

    /// Tells the cluster that set this split up that its worker is gone.
    fn fail<T>(&self, r: Result<T>) -> Result<T> {
        if let (Err(e), Some(d)) = (&r, &self.dial) {
            d.failed(&format!("{e:#}"));
        }
        r
    }

    fn open(&self, session: u64, fork_of: u64) -> Result<(Conn, usize)> {
        let r = self.open_inner(session, fork_of);
        self.fail(r)
    }

    fn open_inner(&self, session: u64, fork_of: u64) -> Result<(Conn, usize)> {
        let addr = &self.addr;
        let mut s: Box<dyn Stream> = match &self.dial {
            Some(d) => d.open()?,
            None => {
                let sa = addr
                    .to_socket_addrs()
                    .with_context(|| format!("split: worker address {addr:?}"))?
                    .next()
                    .with_context(|| format!("split: worker address {addr:?} resolves to nothing"))?;
                let s = TcpStream::connect_timeout(&sa, CONNECT).with_context(|| format!("split: cannot reach the worker at {addr}"))?;
                s.set_nodelay(true)?;
                s.set_read_timeout(Some(answer_timeout()))?;
                s.set_write_timeout(Some(answer_timeout()))?;
                Box::new(s)
            }
        };
        let mut hello = MAGIC.to_vec();
        hello.extend_from_slice(&(self.key.len() as u32).to_le_bytes());
        hello.extend_from_slice(self.key.as_bytes());
        let m = self.meta;
        for v in [m.hidden, m.vocab, m.layers, m.bytes, m.row, session, fork_of] {
            hello.extend_from_slice(&v.to_le_bytes());
        }
        s.write_all(&hello)?;
        let io = |e: std::io::Error| {
            anyhow!("split: the worker at {addr} did not answer the hello ({e}): is it an oxinfer split-worker of this version?")
        };
        let status = read_u32(&mut *s).map_err(io)?;
        let n = read_u32(&mut *s).map_err(io)? as usize;
        let msg = read_text(&mut *s, n).map_err(io)?;
        let k = read_u64(&mut *s).map_err(io)? as usize;
        if status != 0 {
            bail!("split: the worker at {addr} refused: {msg}");
        }
        Ok((Conn { s, pending: 0 }, k))
    }

    /// The LM head on the worker: `t` rows of final hidden states to `t` rows of logits.
    pub(crate) fn logits(&self, hidden: &[f32], t: usize) -> Result<Vec<f32>> {
        let mut g = lock(&self.control);
        if g.is_none() {
            *g = Some(self.open(0, 0)?.0);
        }
        let conn = g.as_mut().expect("opened above");
        let flags = crate::kernels::PassKernels::current().bits() << KERNELS_SHIFT;
        let r = request(conn, OP_LOGITS, flags, 0, t, &[], 0, hidden, &[]).and_then(|()| conn.reply());
        if r.is_err() {
            *g = None;
        }
        Ok(self.fail(r)?.logits)
    }
}

#[allow(clippy::too_many_arguments)]
fn request(
    conn: &mut Conn,
    op: u32,
    flags: u32,
    pos: usize,
    t: usize,
    spans: &[VisionSpan],
    aux: u64,
    rows: &[f32],
    extra: &[u8],
) -> Result<()> {
    let mut head = Vec::with_capacity(32 + spans.len() * 24);
    head.extend_from_slice(&op.to_le_bytes());
    head.extend_from_slice(&flags.to_le_bytes());
    head.extend_from_slice(&(pos as u64).to_le_bytes());
    head.extend_from_slice(&(t as u32).to_le_bytes());
    head.extend_from_slice(&(spans.len() as u32).to_le_bytes());
    head.extend_from_slice(&aux.to_le_bytes());
    for sp in spans {
        for v in [sp.start, sp.gh, sp.gw] {
            head.extend_from_slice(&(v as u64).to_le_bytes());
        }
    }
    send(&mut *conn.s, head, &[&f32_bytes(rows), extra])?;
    Ok(())
}

/// A session's other half: the worker's session, for as long as this lives. A copy
/// ([`Clone`]) is a copy of the worker's session as well.
pub(crate) struct Sess {
    client: Arc<Client>,
    id: u64,
    conn: Mutex<Option<Conn>>,
    /// Some layer of the model, on either side, keeps a recurrent state (so going back needs a
    /// checkpoint: [`QwenSession::cut_to`]).
    pub recurrent: bool,
}

impl Sess {
    pub fn new(client: &Arc<Client>, recurrent: bool) -> Self {
        Self {
            client: client.clone(),
            id: client.next.fetch_add(1, Ordering::Relaxed),
            conn: Mutex::new(None),
            recurrent,
        }
    }

    fn with<R>(&self, f: impl FnOnce(&mut Conn) -> Result<R>) -> Result<R> {
        let mut g = lock(&self.conn);
        if g.is_none() {
            *g = Some(self.client.open(self.id, 0)?.0);
        }
        let r = f(g.as_mut().expect("opened above"));
        self.client.fail(r)
    }

    /// Sends a pass of `t` rows starting at `pos` (and `extra`, what else the worker's model
    /// needs of this side's layers) without waiting for its answer.
    #[allow(clippy::too_many_arguments)]
    pub fn send_run(
        &self,
        pos: usize,
        t: usize,
        rows: &[f32],
        spans: &[VisionSpan],
        extra: &[u8],
        entry: Entry,
        logits: bool,
        want: Rows,
    ) -> Result<()> {
        // (This thread ran the front's layers of the pass: its kernels are the pass's.)
        let kernels = crate::kernels::PassKernels::current().bits() << KERNELS_SHIFT;
        let flags = entry as u32 | (logits as u32) << 2 | (want as u32) << 3 | kernels;
        self.with(|c| {
            request(c, OP_RUN, flags, pos, t, spans, extra.len() as u64, rows, extra)?;
            c.pending += 1;
            Ok(())
        })
    }

    /// The answer of the last pass sent (after those not waited for, which are checked).
    pub fn recv(&self) -> Result<Reply> {
        self.with(|c| {
            if c.pending == 0 {
                bail!("no pass to wait for");
            }
            c.pending -= 1;
            while c.pending > 0 {
                c.pending -= 1;
                c.reply()?;
            }
            c.reply()
        })
    }

    /// Takes a checkpoint of position `pos` on the worker, as [`QwenSession::checkpoint`] does
    /// here (`max`: the most kept).
    pub fn checkpoint(&self, pos: usize, max: usize) -> Result<()> {
        self.with(|c| {
            c.drain()?;
            request(c, OP_CHECKPOINT, 0, pos, 0, &[], max as u64, &[], &[])?;
            c.reply().map(|_| ())
        })
    }
}

impl Clone for Sess {
    /// A copy of the worker's session too, as it is once the passes sent so far are done. (A
    /// failure shows at the copy's first pass, whose position the worker then does not have.)
    fn clone(&self) -> Self {
        let id = self.client.next.fetch_add(1, Ordering::Relaxed);
        let mut g = lock(&self.conn);
        let conn = match g.as_mut() {
            // Nothing ran yet: a fresh session.
            None => None,
            Some(c) => c.drain().and_then(|()| self.client.open(id, self.id)).map(|(c, _)| c).ok(),
        };
        Self {
            client: self.client.clone(),
            id,
            conn: Mutex::new(conn),
            recurrent: self.recurrent,
        }
    }
}

/// Loads the front of the model at `dir` (a path the engine resolved; `files` its weights,
/// mapped): the layers before those the worker at `addr` runs, which must hold the same model.
/// What the engine option `split` does.
pub fn load_front<'a>(
    dir: &std::path::Path,
    files: &'a crate::safetensors::ModelFiles,
    quant: crate::model::Quant,
    addr: &str,
    key: &str,
) -> Result<QwenModel<'a>> {
    let cfg = crate::config::QwenConfig::load(dir)?;
    let client = Client::connect(addr, key, qwen_meta(dir, &cfg))?;
    let k = client.k();
    QwenModel::load_part(cfg, files, quant, 0..k, Some(client))
}

/// [`load_front`] for a GLM-5.3 or GLM-5.3-Flash model.
pub fn load_front_glm5<'a>(
    dir: &std::path::Path,
    files: &'a crate::safetensors::ModelFiles,
    quant: crate::model::Quant,
    addr: &str,
    key: &str,
) -> Result<Glm5Model<'a>> {
    let cfg = Glm5Config::load(dir)?;
    let client = Client::connect(addr, key, glm5_meta(dir, &cfg))?;
    let k = client.k();
    Glm5Model::load_part(cfg, files, quant, 0..k, Some(client))
}

pub(crate) fn qwen_meta(dir: &std::path::Path, cfg: &crate::config::QwenConfig) -> Meta {
    Meta {
        hidden: cfg.hidden_size as u64,
        vocab: cfg.vocab_size as u64,
        layers: cfg.num_hidden_layers as u64,
        bytes: crate::safetensors::checkpoint_bytes(dir),
        row: cfg.hidden_size as u64,
    }
}

pub(crate) fn glm5_meta(dir: &std::path::Path, cfg: &Glm5Config) -> Meta {
    Meta {
        hidden: cfg.hidden_size as u64,
        vocab: cfg.vocab_size as u64,
        layers: cfg.num_hidden_layers as u64,
        bytes: crate::safetensors::checkpoint_bytes(dir),
        // The hyper-connection copies of a token (one for GLM-5.3).
        row: (cfg.hc_mult * cfg.hidden_size) as u64,
    }
}

/// Where a model is cut ([`plan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Plan {
    /// The first layer the worker runs.
    pub from: usize,
    /// The model's layers.
    pub layers: usize,
    /// The weights each side holds, in bytes (the front's, the worker's), where the tensor
    /// table gives them per layer (GLM-5.3).
    pub bytes: Option<(u64, u64)>,
}

/// Where the worker of `model` would cut it with these options: at [`WorkerOptions::from`], else
/// where both sides hold as many bytes as the layers allow (GLM-5.3, whose dense and
/// mixture-of-experts layers differ in size), else at half the layers. Reads the configuration
/// and the tensor table only.
pub fn plan(model: &str, opts: &WorkerOptions) -> Result<Plan> {
    let dir = crate::engine::resolve_model(model, opts.engine.cache_dir.as_deref())?;
    plan_of(&dir, opts.from).map(|p| p.0)
}

/// [`plan`] for a model's local directory or file, cut where a worker would by default.
pub fn plan_dir(dir: &std::path::Path) -> Result<Plan> {
    plan_of(dir, None).map(|p| p.0)
}

/// [`plan_dir`] with the first layer of the worker given.
pub fn plan_dir_from(dir: &std::path::Path, from: usize) -> Result<Plan> {
    plan_of(dir, Some(from)).map(|p| p.0)
}

/// Where to cut a model's local directory or file so that the front holds about `share` of
/// its weights and neither side more than it can (`front`, `worker`: bytes; None: no limit).
/// By the bytes of each layer's tensors where the tensor table gives them (GLM-5.3), else by
/// the number of layers, where the limits are not checked (the caller does, from the files'
/// size).
pub fn plan_dir_share(dir: &std::path::Path, share: f64, front: Option<u64>, worker: Option<u64>) -> Result<Plan> {
    let share = share.clamp(0.0, 1.0);
    if !crate::glm5::is_model_type(&crate::config::model_type(dir)?) {
        let layers = crate::config::QwenConfig::load(dir)?.num_hidden_layers;
        if layers < 2 {
            bail!("a model of {layers} layers cannot be cut");
        }
        let k = ((share * layers as f64).round() as usize).clamp(1, layers - 1);
        return plan_dir_from(dir, k);
    }
    let cfg = Glm5Config::load(dir)?;
    let files = crate::safetensors::ModelFiles::open(dir, false)?;
    let b = crate::glm5::weight_bytes(&files, &cfg)?;
    let k = share_cut(&Cuts::glm5(&b, &cfg), share, front, worker)
        .ok_or_else(|| anyhow::anyhow!("no layer to cut at leaves each member what it can hold"))?;
    plan_dir_from(dir, k)
}

/// The first layer of the second side when the first is to do about `share` of the work per
/// token ([`Cuts`]: the weights read, GLM-5.4's looped layers once per cycle; the weights
/// themselves for other models) and neither side to hold more bytes than its limit: the
/// allowed cut within the limits that is nearest to the share (the earliest of equals). None
/// when no cut is within them.
pub(crate) fn share_cut(c: &Cuts, share: f64, front_max: Option<u64>, tail_max: Option<u64>) -> Option<usize> {
    let mut best = None::<(f64, usize)>;
    for k in (1..c.held.len()).filter(|&k| c.allows(k)) {
        let ((f, t), (wf, wt)) = c.sides(k);
        if front_max.is_some_and(|m| f > m) || tail_max.is_some_and(|m| t > m) {
            continue;
        }
        let off = (wf as f64 / (wf + wt).max(1) as f64 - share).abs();
        if best.is_none_or(|b| off < b.0) {
            best = Some((off, k));
        }
    }
    best.map(|b| b.1)
}

/// Which model code runs a checkpoint's last layers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Qwen,
    Glm5,
}

fn plan_of(dir: &std::path::Path, from: Option<usize>) -> Result<(Plan, Kind)> {
    let glm = crate::glm5::is_model_type(&crate::config::model_type(dir)?);
    let (layers, k, bytes) = if glm {
        let cfg = Glm5Config::load(dir)?;
        let files = crate::safetensors::ModelFiles::open(dir, false)?;
        let b = crate::glm5::weight_bytes(&files, &cfg)?;
        let cuts = Cuts::glm5(&b, &cfg);
        let k = match from {
            Some(k) => k,
            None => balanced_cut(&cuts).context("split-worker: no layer to cut this model at")?,
        };
        if let Some(r) = cuts.whole.as_ref().filter(|r| k > r.start && k < r.end) {
            bail!(
                "split-worker: --from {k} is inside GLM-5.4's looped region (layers {}..{}): cut at {} or {}",
                r.start,
                r.end,
                r.start,
                r.end
            );
        }
        let before: u64 = b.layers[..k.min(b.layers.len())].iter().sum();
        let after: u64 = b.layers.iter().sum::<u64>() - before;
        (cfg.num_hidden_layers, k, Some((b.embed + before, b.head + after)))
    } else {
        let cfg = crate::config::QwenConfig::load(dir)?;
        (cfg.num_hidden_layers, from.unwrap_or(cfg.num_hidden_layers / 2), None)
    };
    if k == 0 || k >= layers {
        bail!("split-worker: --from {k} leaves nothing for one side (the model has {layers} layers)");
    }
    let plan = Plan { from: k, layers, bytes };
    Ok((plan, if glm { Kind::Glm5 } else { Kind::Qwen }))
}

// ---- the worker --------------------------------------------------------------------------------

/// Settings of a worker ([`Worker::start`]).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct WorkerOptions {
    /// The address to listen on (`HOST:PORT`; the direct link's address, see docs/cluster.md).
    pub listen: String,
    /// The key fronts must give (not empty).
    pub key: String,
    /// The first layer this side runs (default: half the layers).
    pub from: Option<usize>,
    /// How the model is loaded: `quant`, `device`, `cache_dir` are read.
    pub engine: crate::engine::EngineOptions,
    /// One line per connection on stderr.
    pub log: bool,
}

impl Default for WorkerOptions {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:8090".into(),
            key: String::new(),
            from: None,
            engine: Default::default(),
            log: true,
        }
    }
}

struct Shared<M: Tail> {
    model: &'static M,
    /// Connections being served.
    active: std::sync::atomic::AtomicUsize,
    sessions: Mutex<HashMap<u64, Arc<Mutex<M::Sess>>>>,
    key: String,
    meta: Meta,
    k: usize,
}

/// A running worker: the last layers of a model, served to a front.
pub struct Worker {
    addr: SocketAddr,
    plan: Plan,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Worker {
    /// Loads layers `from..` of `model` (a path or a repo id, as the engine takes them; a
    /// Qwen-path model of dense layers, GLM-5.3 or GLM-5.3-Flash) and serves them on
    /// [`WorkerOptions::listen`]. Dropping the worker stops its listener. Connections already
    /// open keep the model loaded until their fronts close them.
    pub fn start(model: &str, opts: &WorkerOptions) -> Result<Worker> {
        if opts.key.is_empty() {
            bail!("split-worker: a key is needed (--key KEY, or OXINFER_SPLIT_KEY): the front gives the same one");
        }
        let tail = Arc::new(TailModel::load(model, &opts.engine, opts.from, &opts.key)?);
        let listener = TcpListener::bind(&opts.listen).with_context(|| format!("split-worker: bind {}", opts.listen))?;
        listener.set_nonblocking(true)?;
        let stop = Arc::new(AtomicBool::new(false));
        let addr = listener.local_addr()?;
        let plan = tail.plan;
        let (stop2, log) = (stop.clone(), opts.log);
        let thread = std::thread::Builder::new().name("oxinfer-split".into()).spawn(move || {
            while !stop2.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((s, peer)) => {
                        let tail = tail.clone();
                        let _ = std::thread::Builder::new().name("oxinfer-split-conn".into()).spawn(move || {
                            let r = s
                                .set_nonblocking(false)
                                .and_then(|()| s.set_nodelay(true))
                                // The hello within a few seconds; a front may then stay silent
                                // for as long as it lives.
                                .and_then(|()| s.set_read_timeout(Some(Duration::from_secs(10))))
                                .and_then(|()| s.try_clone())
                                .map_err(anyhow::Error::from)
                                .and_then(|clear| {
                                    tail.serve(Box::new(s), &move || {
                                        let _ = clear.set_read_timeout(None);
                                    })
                                });
                            if let Err(e) = r
                                && log
                            {
                                eprintln!("[split-worker: {peer}: {e:#}]");
                            }
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(20)),
                    Err(_) => std::thread::sleep(Duration::from_millis(100)),
                }
            }
        })?;
        Ok(Worker {
            addr,
            plan,
            stop,
            thread: Some(thread),
        })
    }

    /// The address it listens on (with the port chosen when the configured one was 0).
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// The layers it runs: `from..total`.
    pub fn layers(&self) -> (usize, usize) {
        (self.plan.from, self.plan.layers)
    }

    /// Where the model is cut, and what each side holds.
    pub fn plan(&self) -> Plan {
        self.plan
    }

    /// Blocks until the worker stops.
    pub fn wait(mut self) {
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }

    /// Stops accepting connections (those open end with their fronts).
    pub fn stop(self) {
        drop(self);
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if let Some(t) = self.thread.take() {
            self.stop.store(true, Ordering::Relaxed);
            let _ = t.join();
        }
    }
}

enum Served {
    Qwen(Arc<Shared<QwenModel<'static>>>),
    Glm5(Arc<Shared<Glm5Model<'static>>>),
}

/// The last layers of a model in memory, served to fronts over whatever connections it is
/// given: a [`Worker`]'s TCP listener, or a cluster member's links.
pub struct TailModel {
    served: Served,
    plan: Plan,
    /// Frees the model and its mapped files (which were leaked for the serving threads).
    free: Option<Box<dyn FnOnce() + Send + Sync>>,
}

impl TailModel {
    /// Loads layers `from..` of `model` (see [`Worker::start`]; `engine`'s `quant`, `device`
    /// and `cache_dir` are read). `key`: what fronts must give in their hello (empty: none,
    /// for connections that are authenticated already).
    pub fn load(model: &str, engine: &crate::engine::EngineOptions, from: Option<usize>, key: &str) -> Result<TailModel> {
        let eo = engine;
        let dir = crate::engine::resolve_model(model, eo.cache_dir.as_deref())?;
        crate::gpu::ensure(eo.device)?;
        let (plan, kind) = plan_of(&dir, from)?;
        let range = plan.from..plan.layers;
        // Mapped: the first layers' weights are never read here.
        let files: &'static crate::safetensors::ModelFiles = Box::leak(Box::new(crate::safetensors::ModelFiles::open(&dir, false)?));
        let files_ptr = files as *const crate::safetensors::ModelFiles as usize;
        fn shared<M: Tail>(model: &'static M, key: &str, meta: Meta, k: usize) -> Arc<Shared<M>> {
            Arc::new(Shared {
                model,
                active: std::sync::atomic::AtomicUsize::new(0),
                sessions: Mutex::new(HashMap::new()),
                key: key.to_string(),
                meta,
                k,
            })
        }
        let (served, free_model): (Served, Box<dyn FnOnce() + Send + Sync>) = match kind {
            Kind::Qwen => {
                let cfg = crate::config::QwenConfig::load(&dir)?;
                let meta = qwen_meta(&dir, &cfg);
                let model: &'static QwenModel<'static> = Box::leak(Box::new(QwenModel::load_part(cfg, files, eo.quant, range, None)?));
                let p = model as *const QwenModel<'static> as usize;
                (
                    Served::Qwen(shared(model, key, meta, plan.from)),
                    // SAFETY: called once, by `TailModel::drop`, after every user is gone.
                    Box::new(move || drop(unsafe { Box::from_raw(p as *mut QwenModel<'static>) })),
                )
            }
            Kind::Glm5 => {
                let cfg = Glm5Config::load(&dir)?;
                let meta = glm5_meta(&dir, &cfg);
                let model: &'static Glm5Model<'static> = Box::leak(Box::new(Glm5Model::load_part(cfg, files, eo.quant, range, None)?));
                let p = model as *const Glm5Model<'static> as usize;
                (
                    Served::Glm5(shared(model, key, meta, plan.from)),
                    // SAFETY: as above.
                    Box::new(move || drop(unsafe { Box::from_raw(p as *mut Glm5Model<'static>) })),
                )
            }
        };
        let free = Box::new(move || {
            free_model();
            // SAFETY: the model that borrowed the files was dropped just above.
            drop(unsafe { Box::from_raw(files_ptr as *mut crate::safetensors::ModelFiles) });
        });
        Ok(TailModel {
            served,
            plan,
            free: Some(free),
        })
    }

    /// Where the model is cut, and what each side holds.
    pub fn plan(&self) -> Plan {
        self.plan
    }

    /// Connections being served now.
    pub fn active(&self) -> usize {
        match &self.served {
            Served::Qwen(s) => s.active.load(Ordering::SeqCst),
            Served::Glm5(s) => s.active.load(Ordering::SeqCst),
        }
    }

    /// Serves one front's connection until it closes. `ready` runs once the hello was answered
    /// (a TCP worker lifts its read timeout there).
    pub fn serve(&self, s: Box<dyn Stream>, ready: &dyn Fn()) -> Result<()> {
        match &self.served {
            Served::Qwen(sh) => serve(sh, s, ready),
            Served::Glm5(sh) => serve(sh, s, ready),
        }
    }
}

impl Drop for TailModel {
    fn drop(&mut self) {
        // The serving threads borrow the model: it is freed once they are gone, and left in
        // memory (as a standalone worker's is) should one outlive the wait.
        let t0 = std::time::Instant::now();
        while self.active() > 0 && t0.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(20));
        }
        if self.active() == 0
            && let Some(free) = self.free.take()
        {
            free();
        }
    }
}

fn answer(s: &mut dyn Stream, r: Result<(usize, Vec<f32>, Vec<f32>)>) -> std::io::Result<()> {
    let (status, msg, pos, rows, logits) = match r {
        Ok((pos, rows, logits)) => (0u32, String::new(), pos, rows, logits),
        Err(e) => {
            let mut m = format!("{e:#}");
            m.truncate(MAX_TEXT);
            (1, m, 0, Vec::new(), Vec::new())
        }
    };
    let mut head = Vec::with_capacity(24 + msg.len());
    head.extend_from_slice(&status.to_le_bytes());
    head.extend_from_slice(&(msg.len() as u32).to_le_bytes());
    head.extend_from_slice(&(pos as u64).to_le_bytes());
    head.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    head.extend_from_slice(&(logits.len() as u32).to_le_bytes());
    head.extend_from_slice(msg.as_bytes());
    send(s, head, &[&f32_bytes(&rows), &f32_bytes(&logits)])
}

/// Counts a connection being served until dropped.
struct Active<'a>(&'a std::sync::atomic::AtomicUsize);

impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

fn serve<M: Tail>(sh: &Arc<Shared<M>>, mut s: Box<dyn Stream>, ready: &dyn Fn()) -> Result<()> {
    sh.active.fetch_add(1, Ordering::SeqCst);
    let _active = Active(&sh.active);
    let s = &mut *s;
    let mut magic = [0u8; 8];
    s.read_exact(&mut magic)?;
    if &magic != MAGIC {
        bail!("not a split front (bad magic)");
    }
    let n = read_u32(s)? as usize;
    let key = read_text(s, n)?;
    let mut v = [0u64; 7];
    for x in &mut v {
        *x = read_u64(s)?;
    }
    let [hidden, vocab, layers, bytes, row, session, fork_of] = v;
    let hello = |s: &mut dyn Stream, status: u32, msg: &str| -> std::io::Result<()> {
        let mut out = status.to_le_bytes().to_vec();
        out.extend_from_slice(&(msg.len() as u32).to_le_bytes());
        out.extend_from_slice(msg.as_bytes());
        out.extend_from_slice(&(sh.k as u64).to_le_bytes());
        s.write_all(&out)
    };
    // Compared in constant time.
    let same = key.len() == sh.key.len() && key.bytes().zip(sh.key.bytes()).fold(0u8, |a, (x, y)| a | (x ^ y)) == 0;
    if !same {
        hello(s, 1, "wrong key")?;
        bail!("wrong key");
    }
    let theirs = Meta {
        hidden,
        vocab,
        layers,
        bytes,
        row,
    };
    if theirs != sh.meta {
        let msg = format!(
            "not the same model: the front has hidden {hidden}, vocabulary {vocab}, {layers} layers, {bytes} bytes, rows of {row}; the worker hidden {}, vocabulary {}, {} layers, {} bytes, rows of {}",
            sh.meta.hidden, sh.meta.vocab, sh.meta.layers, sh.meta.bytes, sh.meta.row
        );
        hello(s, 1, &msg)?;
        bail!("{msg}");
    }
    let sess = if session == 0 {
        None
    } else {
        let copy = match fork_of {
            0 => None,
            f => match lock(&sh.sessions).get(&f).cloned() {
                Some(src) => Some(lock(&src).clone()),
                None => {
                    hello(s, 1, "the session to copy is gone")?;
                    bail!("session {f:x} to copy is gone");
                }
            },
        };
        let sess = Arc::new(Mutex::new(copy.unwrap_or_else(|| sh.model.new_session())));
        lock(&sh.sessions).insert(session, sess.clone());
        Some(sess)
    };
    hello(s, 0, "")?;
    ready();
    let (h, row) = (sh.meta.hidden as usize, sh.meta.row as usize);
    let r = (|| -> Result<()> {
        loop {
            let op = match read_u32(s) {
                Ok(op) => op,
                // The front closed the connection: its session ends.
                Err(_) => return Ok(()),
            };
            let flags = read_u32(s)?;
            let pos = read_u64(s)? as usize;
            let t = read_u32(s)? as usize;
            let n_spans = read_u32(s)? as usize;
            let aux = read_u64(s)?;
            if t > 1 << 20 || n_spans > 1 << 16 {
                bail!("bad request ({t} tokens, {n_spans} spans)");
            }
            let mut spans = Vec::with_capacity(n_spans);
            for _ in 0..n_spans {
                let (start, gh, gw) = (read_u64(s)? as usize, read_u64(s)? as usize, read_u64(s)? as usize);
                spans.push(VisionSpan { start, gh, gw });
            }
            let rows = read_f32s(s, t * if op == OP_LOGITS { h } else { row })?;
            // What else a pass carries (`aux` is its length; a checkpoint's is its count).
            let mut extra = Vec::new();
            if op == OP_RUN {
                if aux > 1 << 30 {
                    bail!("bad request ({aux} more bytes)");
                }
                extra.resize(aux as usize, 0u8);
                s.read_exact(&mut extra)?;
            }
            // The front's thread chose its kernels by these: so does this one.
            let kernels = crate::kernels::PassKernels::from_bits(flags >> KERNELS_SHIFT);
            let out = match (op, kernels) {
                (OP_RUN | OP_LOGITS, None) => Err(anyhow!("bad request (flags {flags:#x})")),
                (OP_LOGITS, Some(k)) => Ok((0, Vec::new(), k.run(|| sh.model.head(&rows, t)))),
                (OP_RUN | OP_CHECKPOINT, _) => match &sess {
                    None => Err(anyhow!("no session on this connection")),
                    Some(sess) => {
                        let mut g = lock(sess);
                        if op == OP_CHECKPOINT {
                            let at = sh.model.position(&g);
                            if at == pos {
                                sh.model.checkpoint(&mut g, aux as usize);
                                Ok((pos, Vec::new(), Vec::new()))
                            } else {
                                Err(anyhow!("checkpoint of position {pos}: the worker's session is at {at}"))
                            }
                        } else {
                            let entry = match flags & 3 {
                                0 => Entry::Forward,
                                1 => Entry::Hidden,
                                _ => Entry::Prefill,
                            };
                            let want = match (flags >> 3) & 3 {
                                0 => Rows::None,
                                1 => Rows::Last,
                                _ => Rows::All,
                            };
                            let pass = Pass {
                                pos,
                                t,
                                rows,
                                spans: &spans,
                                extra: &extra,
                                entry,
                                logits: flags & 4 != 0,
                                want,
                            };
                            let k = kernels.expect("checked above for a pass");
                            k.run(|| sh.model.run(&mut g, pass))
                                .map(|(rows, logits)| (sh.model.position(&g), rows, logits))
                        }
                    }
                },
                (other, _) => Err(anyhow!("unknown op {other}")),
            };
            answer(s, out)?;
        }
    })();
    if session != 0 {
        lock(&sh.sessions).remove(&session);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::QwenConfig;
    use crate::engine::{Engine, EngineOptions, Flow, Message};
    use crate::model::Quant;
    use crate::safetensors::ModelFiles;
    use crate::sampler::argmax;

    const KEY: &str = "link-key";

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn toks(n: usize, seed: u32) -> Vec<u32> {
        (0..n as u32)
            .map(|i| (i * 37 + seed * 11 + 5) % crate::qwen::tiny::SPECIAL_BASE)
            .collect()
    }

    fn worker(dir: &std::path::Path, from: usize) -> Worker {
        worker_quant(dir, from, Quant::Bf16)
    }

    fn worker_quant(dir: &std::path::Path, from: usize, quant: Quant) -> Worker {
        let mut o = WorkerOptions {
            listen: "127.0.0.1:0".into(),
            key: KEY.into(),
            from: Some(from),
            log: false,
            ..Default::default()
        };
        // (Lib tests share one process-wide backend: the CPU.)
        o.engine.set("device", "cpu").unwrap();
        o.engine.quant = quant;
        Worker::start(dir.to_str().unwrap(), &o).unwrap()
    }

    fn meta(dir: &std::path::Path, cfg: &QwenConfig) -> Meta {
        qwen_meta(dir, cfg)
    }

    /// Dropping a worker ends the listener, even when a front still has a connection to it.
    #[test]
    fn dropping_a_worker_ends_its_listener() {
        let dir = crate::testdir::path("split-drop");
        crate::qwen::tiny::write(&dir, false, false).unwrap();
        let cfg = QwenConfig::load(&dir).unwrap();
        let w = worker(&dir, 2);
        let client = Client::connect(&w.addr().to_string(), KEY, meta(&dir, &cfg)).unwrap();
        let listener = Arc::downgrade(&w.stop);
        drop(w);
        assert!(listener.upgrade().is_none(), "listener still running");
        // Connections already made outlive the listener.
        assert_eq!(client.logits(&vec![0.; cfg.hidden_size], 1).unwrap().len(), cfg.vocab_size);
        drop(client);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A prompt in chunks, decode steps, a checkpoint and a cut back to it, a copy of the
    /// session and a batched step: the same bits from the split model as from the whole one.
    fn same_as_whole(dir: &std::path::Path, from: usize) {
        same_as_whole_quant(dir, from, Quant::Bf16)
    }

    fn same_as_whole_quant(dir: &std::path::Path, from: usize, quant: Quant) {
        let files = ModelFiles::open(dir, true).unwrap();
        let cfg = QwenConfig::load(dir).unwrap();
        let whole = QwenModel::load(cfg.clone(), &files, quant).unwrap();
        let w = worker_quant(dir, from, quant);
        let client = Client::connect(&w.addr().to_string(), KEY, meta(dir, &cfg)).unwrap();
        assert_eq!(client.k(), from);
        let front = QwenModel::load_part(cfg, &files, quant, 0..from, Some(client)).unwrap();
        assert_eq!(front.cfg.num_hidden_layers, from);
        let run = |m: &QwenModel| -> Vec<Vec<u32>> {
            let mut out = Vec::new();
            let mut s = m.new_session();
            // A prompt of 45 tokens in chunks of 16 (the last chunk's hidden states are read).
            let hs = crate::generate::prefill(m, &mut s, &toks(45, 1), 16, &[]);
            let h = m.cfg.hidden_size;
            let l = m.logits(&hs[hs.len() - h..], 1);
            out.push(bits(&l));
            let mut t = argmax(&l);
            for _ in 0..6 {
                let l = m.forward(&mut s, &[t]);
                t = argmax(&l);
                out.push(bits(&l));
            }
            // A checkpoint, more tokens, back to it, other tokens.
            s.checkpoint(4);
            let at = s.pos;
            for &tk in &toks(5, 2) {
                out.push(bits(&m.forward(&mut s, &[tk])));
            }
            s.cut_to(at).unwrap();
            assert_eq!(s.pos, at);
            // Final hidden states of a few tokens at once.
            out.push(bits(&m.forward_hidden_mm(&mut s, &toks(3, 3), &[])));
            // A copy of the session, each going its own way.
            let mut s2 = s.clone();
            out.push(bits(&m.forward(&mut s2, &[7])));
            out.push(bits(&m.forward(&mut s, &[9])));
            out.push(bits(&m.forward(&mut s2, &[11])));
            // One step of both at once.
            for l in m.forward_batch(&mut [&mut s, &mut s2], &[21, 22]) {
                out.push(bits(&l));
            }
            out.push(bits(&m.forward(&mut s, &[1])));
            out.push(bits(&m.forward(&mut s2, &[2])));
            out
        };
        let (a, b) = (run(&whole), run(&front));
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!(x == y, "output {i} of the split model differs from the whole model's");
        }
        w.stop();
    }

    #[test]
    fn split_matches_whole_qwen35() {
        let dir = crate::testdir::path("split-q35");
        crate::qwen::tiny::write(&dir, false, false).unwrap();
        // Recurrent layers on both sides (three Gated DeltaNet layers, then attention).
        same_as_whole(&dir, 2);
        // The last layer alone on the worker: attention there, the recurrent ones here.
        same_as_whole(&dir, 3);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn split_matches_whole_dense() {
        for llama in [false, true] {
            let dir = crate::testdir::path(&format!("split-dense-{llama}"));
            crate::qwen::tiny::write_dense(&dir, llama).unwrap();
            same_as_whole(&dir, 1);
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    /// Quantized weights: a prompt chunk of more tokens than the decode kernels take (16) runs
    /// on the prefill GEMM, which rounds the activations to int8 inside a prompt where the CPU
    /// has the kernel (aarch64, AVX-512 VNNI) and not outside one: the worker's half of a chunk
    /// has to be a prompt's too. (Llama-3.2-1B Q4_K_M split on the CPU was not the whole model
    /// after a prompt of 16 tokens or more. On a CPU without the int8 GEMM both sides take the
    /// exact one either way, and this passes without showing it; the next test shows it
    /// anywhere.)
    #[test]
    fn split_matches_whole_quantized() {
        for quant in [Quant::Q8, Quant::Q4] {
            let dir = crate::testdir::path(&format!("split-quant-{quant:?}"));
            crate::qwen::tiny::write_dense(&dir, true).unwrap();
            same_as_whole_quant(&dir, 1, quant);
            same_as_whole_quant(&dir, 2, quant);
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    /// A tail that only notes the kernels each of its calls would choose by.
    struct Notes(Mutex<Vec<crate::kernels::PassKernels>>);

    impl Tail for Notes {
        type Sess = usize;
        fn new_session(&self) -> usize {
            0
        }
        fn position(&self, sess: &usize) -> usize {
            *sess
        }
        fn checkpoint(&self, _: &mut usize, _: usize) {}
        fn head(&self, _: &[f32], t: usize) -> Vec<f32> {
            lock(&self.0).push(crate::kernels::PassKernels::current());
            vec![0.0; t]
        }
        fn run(&self, sess: &mut usize, pass: Pass) -> Result<(Vec<f32>, Vec<f32>)> {
            // (As a model's matmuls see them: from a pool job too.)
            let seen = Mutex::new(Vec::new());
            crate::pool::run(4, &|_| lock(&seen).push(crate::kernels::PassKernels::current()));
            let here = crate::kernels::PassKernels::current();
            assert!(lock(&seen).iter().all(|k| *k == here));
            lock(&self.0).push(here);
            *sess = pass.pos + pass.t;
            Ok((Vec::new(), vec![0.0]))
        }
    }

    /// What the front's thread chooses its kernels by (a prompt or not, the prefill GEMM, the
    /// decode kernels' limit) is what the worker's thread has for that pass, and for the head:
    /// on any machine, whichever kernels it has. (The worker's thread used to have its own
    /// process's: outside a prompt, always.)
    #[test]
    fn the_kernels_of_a_pass_cross_the_link() {
        use crate::kernels::PassKernels;
        let meta = Meta {
            hidden: 2,
            vocab: 1,
            layers: 2,
            bytes: 0,
            row: 2,
        };
        let notes: &'static Notes = Box::leak(Box::new(Notes(Mutex::new(Vec::new()))));
        let sh = Arc::new(Shared {
            model: notes,
            active: std::sync::atomic::AtomicUsize::new(0),
            sessions: Mutex::new(HashMap::new()),
            key: KEY.to_string(),
            meta,
            k: 1,
        });
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        // This front opens two connections: the head and a single session.
        let worker = std::thread::spawn(move || {
            std::thread::scope(|scope| {
                for _ in 0..2 {
                    let (s, _) = listener.accept().unwrap();
                    scope.spawn(|| serve(&sh, Box::new(s), &|| {}).unwrap());
                }
            });
        });
        let client = Client::connect(&addr, KEY, meta).unwrap();
        let sess = Sess::new(&client, false);
        let rows = [0f32; 2];
        let pass = |pos: usize| -> PassKernels {
            let here = PassKernels::current();
            sess.send_run(pos, 1, &rows, &[], &[], Entry::Forward, true, Rows::None).unwrap();
            sess.recv().unwrap();
            client.logits(&rows, 1).unwrap();
            here
        };
        // A decode step, a prompt's pass, one under a raised limit of the decode kernels, and a
        // plain one again: the worker's thread keeps nothing of the pass before.
        let mut sent = vec![pass(0)];
        sent.push(crate::kernels::lm_prefill(|| pass(1)));
        sent.push({
            let _limit = crate::kernels::decode_max_scope(12);
            pass(2)
        });
        sent.push(pass(3));
        assert_ne!(sent[0], sent[1]);
        assert_ne!(sent[0], sent[2]);
        assert_eq!(sent[0], sent[3]);
        // Each pass, then its head.
        let seen = lock(&notes.0).clone();
        let twice: Vec<PassKernels> = sent.iter().flat_map(|k| [*k, *k]).collect();
        assert_eq!(seen, twice);
        drop((sess, client));
        worker.join().unwrap();
        // Flags no front sends are refused, not run with some default.
        assert!(PassKernels::from_bits(0).is_none());
        for k in sent {
            assert_eq!(PassKernels::from_bits(k.bits()), Some(k));
        }
    }

    /// The cut by weight: where the larger side is the smallest.
    #[test]
    fn balanced() {
        let cut = |front: u64, layers: &[u64], tail: u64| balanced_cut(&Cuts::bytes(front, layers, tail)).unwrap();
        // Three heavy layers first: half the layers would leave 31 against 4.
        assert_eq!(cut(1, &[10, 10, 10, 1, 1, 1], 1), 2);
        assert_eq!(cut(0, &[1, 1, 1, 1], 0), 2);
        // What a side holds beside its layers counts.
        assert_eq!(cut(5, &[2, 2, 2, 2], 0), 1);
        assert_eq!(cut(0, &[2, 2, 2, 2], 5), 3);
        // A layer on each side, whatever they weigh.
        assert_eq!(cut(0, &[1, 100], 0), 1);
        assert_eq!(cut(0, &[100, 1, 1], 0), 1);
        assert_eq!(balanced_cut(&Cuts::bytes(0, &[1], 0)), None);
    }

    /// GLM-5.4's looped region stays on one side, and its layers weigh once per cycle: the
    /// planner cuts before or after it, where the work per token is the most even.
    #[test]
    fn loop_cuts() {
        let lp = |prelude: usize, layers: usize, cycles: usize, coda: usize| {
            let mut c = Cuts::bytes(0, &vec![1; prelude + layers + coda], 0);
            let r = prelude..prelude + layers;
            c.work = (0..c.held.len()).map(|l| if r.contains(&l) { cycles as u64 } else { 1 }).collect();
            c.whole = Some(r);
            c
        };
        // GLM-5.4: 26 + 28 x 2 + 24. By bytes alone the cut would be at 39, inside the loop;
        // after it (54) the front runs 82 of the 106 slots, before it (26) 26: 80 on the worker.
        let g = lp(26, 28, 2, 24);
        assert_eq!(balanced_cut(&Cuts::bytes(0, &g.held, 0)), Some(39));
        assert_eq!(balanced_cut(&g), Some(26));
        assert!((1..78).all(|k| g.allows(k) == (k <= 26 || k >= 54)));
        // A long coda: after the loop (2 + 3 x 2 = 8 slots against 9), not before (2 against 15).
        assert_eq!(balanced_cut(&lp(2, 3, 2, 9)), Some(5));
        // A long prelude: before it (8 slots against 8).
        assert_eq!(balanced_cut(&lp(8, 3, 2, 2)), Some(8));
        // Three cycles weigh more: a loop of 3 x 3 after 6 layers, 6 after: 15 against 6 if
        // cut after, 6 against 15 before: the earliest of equals.
        assert_eq!(balanced_cut(&lp(6, 3, 3, 6)), Some(6));
        // Nothing but the loop: no cut (a layer on each side, none inside it).
        assert_eq!(balanced_cut(&lp(0, 4, 2, 0)), None);
        // A share of the work, and the bytes each side can hold.
        assert_eq!(share_cut(&g, 0.5, None, None), Some(26));
        // (By bytes alone 70% of the work would be cut at 50, inside the loop.)
        assert_eq!(share_cut(&g, 0.7, None, None), Some(54));
        // (Cut at 26 the worker holds 52 layers: over its 50 the cut goes after the loop.)
        assert_eq!(share_cut(&g, 0.5, None, Some(50)), Some(54));
        assert_eq!(share_cut(&g, 0.5, Some(40), Some(40)), None);
        // Other models: as by bytes.
        assert_eq!(share_cut(&Cuts::bytes(0, &[1, 1, 1, 1], 0), 0.5, None, None), Some(2));
    }

    /// The worker refuses another key and another model; a front says what it cannot do.
    #[test]
    fn refusals() {
        let dir = crate::testdir::path("split-refuse");
        crate::qwen::tiny::write(&dir, false, false).unwrap();
        let cfg = QwenConfig::load(&dir).unwrap();
        let w = worker(&dir, 2);
        let addr = w.addr().to_string();
        let m = meta(&dir, &cfg);
        let e = Client::connect(&addr, "other", m).err().unwrap().to_string();
        assert!(e.contains("wrong key"), "{e}");
        let e = Client::connect(&addr, "", m).err().unwrap().to_string();
        assert!(e.contains("key is needed"), "{e}");
        let e = Client::connect(&addr, KEY, Meta { bytes: m.bytes + 1, ..m })
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("not the same model"), "{e}");
        // No worker there: an error within the connect timeout, not a wait.
        let free = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let t0 = std::time::Instant::now();
        assert!(Client::connect(&free.to_string(), KEY, m).is_err());
        assert!(t0.elapsed() < CONNECT + Duration::from_secs(2));
        // A worker needs a key and a layer that leaves something on both sides.
        let mut o = WorkerOptions::default();
        o.engine.set("device", "cpu").unwrap();
        o.listen = "127.0.0.1:0".into();
        o.log = false;
        let err = |o: &WorkerOptions, dir: &std::path::Path| Worker::start(dir.to_str().unwrap(), o).err().unwrap().to_string();
        assert!(err(&o, &dir).contains("key is needed"));
        o.key = KEY.into();
        o.from = Some(4);
        assert!(err(&o, &dir).contains("leaves nothing"));
        // Options a split model does not take.
        let mut eo = EngineOptions::default();
        eo.set("device", "cpu").unwrap();
        eo.set("split", &addr).unwrap();
        eo.set("split_key", KEY).unwrap();
        eo.set("mtp", "1").unwrap();
        let e = Engine::load(dir.to_str().unwrap(), &eo).err().unwrap().to_string();
        assert!(e.contains("MTP") && e.contains("not supported"), "{e}");
        // Mixture-of-experts layers are not split.
        let moe = crate::testdir::path("split-refuse-moe");
        crate::qwen::tiny::write(&moe, true, false).unwrap();
        o.from = Some(2);
        let e = err(&o, &moe);
        assert!(e.contains("mixture-of-experts"), "{e}");
        w.stop();
        std::fs::remove_dir_all(&dir).ok();
        std::fs::remove_dir_all(&moe).ok();
    }

    /// Through the engine: a conversation of two turns gives the tokens of the whole model, the
    /// second turn reusing the first one's cache on both sides.
    #[test]
    fn engine_chat_matches_whole() {
        let dir = crate::testdir::path("split-engine");
        crate::qwen::tiny::write(&dir, false, false).unwrap();
        let w = worker(&dir, 2);
        let mut quiet = |_: &crate::engine::Delta| Flow::Continue;
        let mut run = |split: bool| {
            let mut o = EngineOptions::default();
            // Compare session reuse from the same cold start. Only the
            // unsplit engine could restore a previous run's disk snapshot.
            o.set("prompt_cache", "none").unwrap();
            o.set("device", "cpu").unwrap();
            // (The whole model decodes plainly too: the comparison is of the same decoding.)
            o.set("draft", "none").unwrap();
            o.set("lookup", "0").unwrap();
            if split {
                o.set("split", &w.addr().to_string()).unwrap();
                o.set("split_key", KEY).unwrap();
            }
            let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
            e.config_mut().max_tokens = 24;
            let mut convo = vec![
                Message::system("You answer briefly. ".repeat(4)),
                Message::user("Hello there, what is the weather like today?"),
            ];
            let r1 = e.chat(&convo, &mut quiet).unwrap();
            convo.push(Message::assistant(r1.text.clone()));
            convo.push(Message::user("And tomorrow?"));
            let r2 = e.chat(&convo, &mut quiet).unwrap();
            // The same conversation again: back to the checkpoint before its last prompt token.
            let r3 = e.chat(&convo, &mut quiet).unwrap();
            (
                r1.tokens.clone(),
                r2.tokens.clone(),
                r3.tokens.clone(),
                [r1.stats.prompt_tokens, r2.stats.cached_tokens, r3.stats.cached_tokens],
            )
        };
        let (whole, split) = (run(false), run(true));
        assert_eq!(whole, split);
        assert!(whole.3[1] > 0 && whole.3[2] > 0, "{:?}", whole.3);
        w.stop();
        std::fs::remove_dir_all(&dir).ok();
    }
}
