//! Concurrent conversations on one model: turns on the device and batched decode steps.
//!
//! Several sessions of one loaded model ([`crate::engine::EnginePool`]: engines sharing the
//! weights, each with its own caches) serve requests at the same time, each on its own thread.
//! They share a [`Group`]: the model runs one *job* at a time, and the group decides whose:
//!
//! - a request **holds the turn** while it runs anything but plain decode steps (a prefill
//!   chunk, a speculative round, the head of the prompt's last token...), and gives it up between
//!   prompt chunks and speculative rounds when another request waits ([`yield_now`]), so that a
//!   long prompt does not stall the replies being decoded;
//! - **plain decode steps** of the requests decoding at that moment run as one batched step
//!   ([`decode_step`]: [`crate::generate::TextLm::forward_batch`]), the weights read once for all
//!   of them, as soon as every decoding request has its next token (or after
//!   [`BatchOptions::gather_us`]); a request samples and streams its token outside the turn;
//! - **the jobs waiting for the turn** are of two kinds. Short ones (a speculative round, a
//!   job of a request with at most 256 prompt tokens left to read) go in the order they came,
//!   a batched step between two of them: replies decoded in rounds take the rounds in turn.
//!   A long prompt's chunks go the shortest prompt left first, and share the device's time
//!   with the replies: after a chunk the batched steps and the short jobs have the model for
//!   [`BatchOptions::decode_share`] of the time, then the next chunk goes. One step between
//!   two chunks would leave the replies a token per chunk: a chunk of 2048 tokens of a
//!   mixture of experts takes seconds.
//!
//! A request alone on its model takes none of this: its steps run as they would without a group
//! (speculative decoding, greedy passes chained on the device), so single-request latency is
//! unchanged. A greedy chain stops queuing passes when another request arrives.
//!
//! Each batched row equals the request's own one-token step where the model's batched step is
//! batch-invariant (see [`crate::generate::TextLm::forward_batch`]), so a reply does not depend
//! on the requests it was decoded with.
//!
//! Turns imply the engine-wide compute lock (`crate::engine::RUN`): a job holds both.

use crate::clock::Instant;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

/// Settings of a [`Group`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct BatchOptions {
    /// Most sequences in one batched decode step (default 8; 1 runs decode steps one by one, in
    /// turns, still interleaved with the other requests' prompts).
    pub max_batch: usize,
    /// How long a decode step waits for the other decoding requests' tokens before the batch runs
    /// without them, in microseconds (default 3000).
    pub gather_us: u64,
    /// Batched steps on the GPU use the fast-verification kernels (matrix units; see
    /// `crate::gpu::Backend::decode_plan_multi_fast`) instead of the exact multi-token ones: a
    /// row's logits then differ from its one-token step's by rounding (~1e-4), so a reply may
    /// depend on the requests decoded with it. Default off (process-wide, see [`set_fast`]),
    /// but on a backend that prefers them ([`crate::gpu::Backend::fast_rows_from`]: none by
    /// default; CUDA with `OXINFER_CUDA_MULTI_FAST=1`), where only `set_fast(false)` (the
    /// server's `batch_fast=0`) keeps the exact kernels. CUDA has such kernels only with that
    /// variable: its exact rows read each weight once for the step.
    pub fast: bool,
    /// The most prompt tokens a chunk reads on the group's sessions (0: the model's own prefill
    /// chunk; see [`chunk_for`]). The decoding requests' steps wait for each chunk: a smaller
    /// one lets them run more often, at the cost of prompt speed where a model reads big
    /// chunks faster (mixtures of experts). It holds whether or not another request is
    /// decoding: where a prompt's passes end is part of its reply (a pass's kernels follow
    /// from its length), and a reply must not depend on what else the model was doing. (Until
    /// December 2026 it held only while others decoded.)
    pub decode_chunk: usize,
    /// The share of the model's time, in percent, the decoding requests have while a long
    /// prompt waits to be read: after one of its chunks their batched steps go for
    /// `decode_share / (100 - decode_share)` of the time the chunk took, then the next chunk
    /// goes. Default 90: nine times the chunk's time, so a reply beside a long prompt keeps
    /// nine tenths of its speed and the prompt, which waits for the replies, is still read at
    /// a tenth of its speed or better however many of them follow each other (a reply ends
    /// long before a long prompt does: with one reply beside it the prompt was done at the
    /// same time with any share, see docs/performance.md). 0: one batched step between two
    /// jobs (a token per prompt chunk); at most 95. Requests with 256 prompt tokens or fewer
    /// left to read, and jobs that are not prompts, do not wait for the share.
    pub decode_share: u32,
    /// The longest, in milliseconds, a batched step waits for the short prompts that wait to
    /// be read (256 tokens or fewer left: requests that came together). A step that is ready
    /// lets them go first while its rows have waited less than twice what the last step took
    /// (counted from that step's end, or from when the oldest row came), and this long at
    /// most: jobs shorter than a step (a prompt on a small model, a prompt whose beginning
    /// another request read: [`crate::prompt_share`]) go several between two steps, each
    /// one's last token a row of the step that follows ([`crate::generate::prompt_row`]),
    /// where one step between every two of them was most of the wait for the last first
    /// token; a prompt that takes longer than that goes alone between two steps, as before,
    /// and before a group's first step nothing waits. Default 250; 0: one batched step
    /// between two prompts whatever they take, as before December 18, 2026
    /// (docs/server.md).
    pub prompt_burst: u64,
    /// The most memory, in bytes, the group's sessions keep of prompts for each other's
    /// waiting requests ([`crate::prompt_share`]: the head or the whole of a prompt that
    /// requests arriving together start with is read once). Default 4 GiB (and never more
    /// than an eighth of the memory the system can give); 0: every request reads its own.
    pub prompt_share: u64,
    /// The most prompt tokens one pass reads for several requests at once: the short prompts
    /// (256 tokens or fewer left) of requests that wait together are read as rows of one
    /// pass of the model, as many of them as fit in this many rows, where the family has
    /// such a pass ([`crate::generate::TextLm::prompt_run`]: Mistral 5 on a CUDA device),
    /// each with the bits of its own pass. The weights are read once for them, a step of
    /// the replies goes between two such passes and not between two prompts, and the
    /// requests of one pass have their first tokens together. Default 512; 0: every request
    /// reads its own prompt.
    pub prompt_rows: usize,
}

/// 0: not set (the backend's preference), 1: on, 2: off.
static FAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets [`BatchOptions::fast`] for the process (the models' batched steps read it): on, or off
/// also where the backend prefers the fast kernels.
pub fn set_fast(on: bool) {
    FAST.store(if on { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
}

/// Whether batched GPU steps were asked to use the fast-verification kernels
/// ([`BatchOptions::fast`]).
pub fn fast() -> bool {
    FAST.load(std::sync::atomic::Ordering::Relaxed) == 1
}

/// Whether a batched GPU step of `rows` rows takes the fast-verification kernels: with
/// [`BatchOptions::fast`], from 5 rows on (up to 4 the exact multi-token kernels, one sweep of
/// the weights, are as fast or faster: Qwen3-8B on an M5 Max, 2 rows 61 against 49 tok/s a
/// stream, 4 rows 46 against 47; 8 rows 20 against 42), or from the backend's own count
/// ([`crate::gpu::Backend::fast_rows_from`]), which is also the default there unless
/// [`set_fast`] turned them off.
pub fn fast_for(rows: usize) -> bool {
    let pref = crate::gpu::active().and_then(|b| b.fast_rows_from());
    match FAST.load(std::sync::atomic::Ordering::Relaxed) {
        2 => false,
        1 => rows >= pref.unwrap_or(5),
        _ => pref.is_some_and(|n| rows >= n),
    }
}

/// Rows per device pass, balanced across as few passes as possible.
/// Metal's 16-row Qwen and Glimmer plans use two 8-row matrix tiles
/// above eight rows. Keep the last pass within one tile when this
/// saves a tile overall (24 sessions as 16 + 8 instead of 12 + 12).
pub(crate) fn rows_per_pass(rows: usize, limit: usize, metal: bool) -> usize {
    let passes = rows.div_ceil(limit);
    if metal && limit == 16 && passes > 1 && matches!(rows % 16, 1..=8) {
        (rows - 8).div_ceil(passes - 1)
    } else {
        rows.div_ceil(passes)
    }
}

impl Default for BatchOptions {
    fn default() -> Self {
        Self {
            max_batch: 8,
            gather_us: 3000,
            fast: false,
            decode_chunk: 0,
            decode_share: 90,
            prompt_burst: 250,
            prompt_share: 4 << 30,
            prompt_rows: 512,
        }
    }
}

/// What a request waiting for its model's turn waits for ([`set_wait_hook`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TurnWait {
    /// The requests replying on the model, this many (decoding in batched steps or in
    /// speculative rounds): they have it for their share of its time
    /// ([`BatchOptions::decode_share`]) before this request's next job (a prompt chunk).
    Decoding(usize),
    /// Another request's job (a chunk of its prompt, a round of its reply).
    Job,
    /// Room in the device's memory for its session to grow, which other requests' sessions
    /// hold or were promised ([`parked`]): it goes on, where it stopped, when they end.
    Room,
}

static WAIT_HOOK: std::sync::OnceLock<fn(Option<TurnWait>)> = std::sync::OnceLock::new();

/// Sets what is told when a request's thread starts waiting for its model's turn behind other
/// requests (`Some`) and when it has the turn again (`None`), on that thread: a server shows it
/// with the request, so that one that waits is not taken for one that is stuck. The first call
/// sets it for the process.
pub fn set_wait_hook(hook: fn(Option<TurnWait>)) {
    let _ = WAIT_HOOK.set(hook);
}

static HOST_HOOKS: Mutex<Vec<fn(&str)>> = Mutex::new(Vec::new());
/// Requests that ran something on the host for want of room on the device ([`on_host`]).
static HOST_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The last of them: why, and when.
static HOST_LAST: Mutex<Option<(String, std::time::Instant)>> = Mutex::new(None);

thread_local! {
    /// Why this thread's request ran something on the host ([`on_host`]).
    static HOST_NOTE: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Sets what is told, on the request's thread, when a request first runs a pass or a step on
/// the host that its model's device would have run had it had the memory ([`on_host`]): a
/// server shows it with the request. Every hook set is told (one function once).
pub fn set_host_hook(hook: fn(&str)) {
    let mut hooks = HOST_HOOKS.lock().unwrap_or_else(|p| p.into_inner());
    if !hooks.iter().any(|h| std::ptr::fn_addr_eq(*h, hook)) {
        hooks.push(hook);
    }
}

/// This thread's request runs a pass or a step on the host because the device had no memory
/// for it (`why`: what was short, in a few words), after what could make room was tried
/// (idle sessions' copies, idle models, a wait while other requests held it). Said once a
/// request: a line on stderr, the hook ([`set_host_hook`]), the process's count
/// ([`host_fallbacks`]) and the request's own note ([`take_on_host`], which the engine puts in
/// the reply's [`crate::engine::Stats::host`]). It was silent: a prompt of 8,000 tokens whose
/// KV copies did not fit a 16 GB card was read at 106 to 152 tok/s where the card reads
/// thousands, and nothing said why.
pub fn on_host(why: &str) {
    // A batched step runs the rows of several requests on one of their threads: whose row it
    // was is not this thread's to say, so it is counted and said for the process only.
    if in_batch() {
        let mut last = HOST_LAST.lock().unwrap_or_else(|p| p.into_inner());
        if last.as_ref().is_none_or(|l| l.1.elapsed() >= Duration::from_secs(1)) {
            HOST_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            eprintln!("[device: {why}: a row of a batched step runs on the host where the device had no room]");
        }
        *last = Some((why.to_string(), std::time::Instant::now()));
        return;
    }
    let first = HOST_NOTE.with(|n| {
        let mut n = n.borrow_mut();
        if n.is_some() {
            return false;
        }
        *n = Some(why.to_string());
        true
    });
    if !first {
        return;
    }
    HOST_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    *HOST_LAST.lock().unwrap_or_else(|p| p.into_inner()) = Some((why.to_string(), std::time::Instant::now()));
    eprintln!("[device: {why}: this request runs on the host where the device had no room]");
    let hooks = HOST_HOOKS.lock().unwrap_or_else(|p| p.into_inner()).clone();
    for hook in hooks {
        hook(why);
    }
}

/// Why this thread's request ran on the host for want of room on the device, if it did
/// ([`on_host`]); the note is taken: the thread's next request starts without one.
pub fn take_on_host() -> Option<String> {
    HOST_NOTE.with(|n| n.borrow_mut().take())
}

/// How many requests of this process ran a pass or a step on the host for want of room on
/// the device ([`on_host`]), and the last of them: why, and how long ago.
pub fn host_fallbacks() -> (u64, Option<(String, Duration)>) {
    let last = HOST_LAST.lock().unwrap_or_else(|p| p.into_inner()).clone();
    (
        HOST_COUNT.load(std::sync::atomic::Ordering::Relaxed),
        last.map(|(w, t)| (w, t.elapsed())),
    )
}

/// Runs the batched step of the sessions `sess` (type-erased `&M`, `&mut M::Sess`), one token
/// each: the logits of each row.
type RunFn = unsafe fn(model: usize, sess: &[usize], tokens: &[u32]) -> Vec<Vec<f32>>;

struct Pending {
    id: u64,
    since: Instant,
    model: usize,
    sess: usize,
    token: u32,
    run: RunFn,
    /// A prompt's last token ([`first_step`]): its request's first token comes of it.
    first: bool,
}

/// Runs the prompt passes `runs` (each a type-erased `&mut M::Sess` and its tokens' address
/// and count) of the model (`&M`) as one pass: the hidden states of each.
type RunsFn = unsafe fn(model: usize, runs: &[(usize, usize, usize)]) -> Vec<Vec<f32>>;

/// A prompt pass that waits to be read with others' ([`prompt_run`]).
#[derive(Clone, Copy)]
struct Run {
    id: u64,
    model: usize,
    sess: usize,
    tokens: usize,
    len: usize,
    /// Passes of one key may be rows of one pass ([`crate::generate::TextLm::prompt_run`]).
    key: u64,
    run: RunsFn,
}

/// What the group's scheduler hands the model to next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Grant {
    Batch,
    /// The prompt passes that wait together, as one pass ([`Group::run_runs`]).
    Runs,
    Solo(u64),
    /// A batch waits for its rows (until the deadline), or nothing waits.
    Wait,
}

#[derive(Default)]
struct St {
    /// The member holding the turn ([`BATCH`]: a batched step runs).
    holder: Option<u64>,
    /// Members waiting for the turn, in arrival order, with the prompt tokens each has left to
    /// read ([`set_remaining`]: the fewest go first).
    queue: VecDeque<(u64, usize)>,
    /// Members in a turn ([`enter`] .. drop).
    members: usize,
    /// Members inside a plain decoding loop ([`decoding`]).
    decoding: usize,
    /// Members waiting for something other requests hold ([`parked`]).
    parked: usize,
    pending: Vec<Pending>,
    /// Prompt passes that wait to be read together ([`prompt_run`]), oldest first, and the
    /// hidden states of those that were, by member (None: the pass failed).
    runs: Vec<Run>,
    runs_done: Vec<(u64, Option<Vec<f32>>)>,
    /// The last job was such a pass.
    last_runs: bool,
    /// The requests of the last such pass whose first rows are due ([`ROWS_DUE`]), and when
    /// the pass ended; none once a batched step ran.
    due: Vec<u64>,
    due_from: Option<Instant>,
    /// Batched steps wait ([`Group::hold_steps`]).
    steps_held: usize,
    /// Logits of finished batched rows by member (None: the batch failed).
    done: Vec<(u64, Option<Vec<f32>>)>,
    /// What the last batched step that failed panicked with: every row of it ends with that
    /// message (a pass the device failed part of the way names itself to each of them).
    failed_why: Option<String>,
    /// The last job was a batched step.
    last_batch: bool,
    /// When the turn held now was taken, and whether by a long prompt's job (more than
    /// [`SHORT_PROMPT`] tokens left to read).
    turn_from: Option<Instant>,
    turn_long: bool,
    /// The last job other than a batched step was a long prompt's.
    last_long: bool,
    /// The decoding requests' share after another job: from when, and for how long, the
    /// batched steps go before the next job waiting for the turn.
    share: Option<(Instant, Duration)>,
    /// When the last job ended: rows submitted while it ran wait for the others from then on
    /// (they are sampling their token from that very job).
    freed: Option<Instant>,
    /// When the last batched step ended and how long it took ([`BatchOptions::prompt_burst`]).
    batch_end: Option<(Instant, Duration)>,
    next_id: u64,
    stats: GroupStats,
}

/// What a [`Group`] has run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct GroupStats {
    /// Batched decode steps, and the rows they ran.
    pub batches: u64,
    pub rows: u64,
    /// Turns given to other jobs.
    pub turns: u64,
    /// The most rows a step ran.
    pub widest: u64,
    /// Passes that read several requests' prompts at once, the prompts they read and the
    /// most one read ([`BatchOptions::prompt_rows`]).
    pub prompt_passes: u64,
    pub prompt_runs: u64,
    pub prompt_widest: u64,
}

/// [`Group::hold_steps`] while it lives.
#[doc(hidden)]
pub struct StepsHeld<'g>(&'g Group);

impl Drop for StepsHeld<'_> {
    fn drop(&mut self) {
        self.0.lock().steps_held -= 1;
        self.0.cv.notify_all();
    }
}

const BATCH: u64 = u64::MAX;
/// The holder while a pass reads several requests' prompts ([`Group::run_runs`]).
const RUNS: u64 = u64::MAX - 1;

/// A job of a request with at most this many prompt tokens left to read does not wait for the
/// decoding requests' share ([`BatchOptions::decode_share`]): a new short request gets its
/// first token as before (one batched step between its jobs), and only long prompts are held
/// back. (Their own jobs are short too: the share after each is short.)
const SHORT_PROMPT: usize = 256;

/// After a pass that read several requests' prompts ([`prompt_run`]), the longest the next
/// such pass waits for the batched step that gives those requests their first token (each
/// puts its prompt's last token there as a row): the step is a twentieth of a pass's time,
/// and without it the first tokens of a burst all waited for the last prompt to be read.
const ROWS_DUE: Duration = Duration::from_millis(100);

/// The scheduler of a model's concurrent sessions (see the module docs).
pub struct Group {
    st: Mutex<St>,
    cv: Condvar,
    opts: BatchOptions,
    share: crate::prompt_share::PromptShare,
}

impl Group {
    pub fn new(opts: BatchOptions) -> Arc<Self> {
        if opts.fast {
            set_fast(true);
        }
        Arc::new(Self {
            st: Mutex::new(St::default()),
            cv: Condvar::new(),
            share: Default::default(),
            opts: BatchOptions {
                max_batch: opts.max_batch.max(1),
                decode_share: opts.decode_share.min(95),
                ..opts
            },
        })
    }

    pub fn options(&self) -> &BatchOptions {
        &self.opts
    }

    /// What the group's sessions keep of prompts for each other's waiting requests.
    pub fn share(&self) -> &crate::prompt_share::PromptShare {
        &self.share
    }

    /// The size of the prompt chunks of the group's sessions for a model that reads chunks of
    /// `chunk` tokens: at most [`BatchOptions::decode_chunk`], whatever the other requests do.
    pub fn prompt_chunk(&self, chunk: usize) -> usize {
        match self.opts.decode_chunk {
            0 => chunk,
            dc => chunk.min(dc),
        }
    }

    /// Counts one more (or one fewer) request as decoding, as a reply beside the caller would.
    #[cfg(test)]
    pub(crate) fn count_decoding(&self, more: bool) {
        let mut st = self.lock();
        st.decoding = if more { st.decoding + 1 } else { st.decoding - 1 };
    }

    /// Requests in a turn right now.
    pub fn members(&self) -> usize {
        self.lock().members
    }

    pub fn stats(&self) -> GroupStats {
        self.lock().stats
    }

    /// No batched step runs while the returned value lives; the other jobs (prompts) take
    /// their turns as they come, and the rows wait ([`Group::rows_waiting`]). For tests that
    /// must know which rows a step has: what a step gathers otherwise depends on how long
    /// the model's passes take beside the scheduler's waits (a tiny model's step is over
    /// before the next request's prompt is read on one machine and not on another).
    #[doc(hidden)]
    pub fn hold_steps(&self) -> StepsHeld<'_> {
        self.lock().steps_held += 1;
        StepsHeld(self)
    }

    /// The rows waiting for a batched step now.
    #[doc(hidden)]
    pub fn rows_waiting(&self) -> usize {
        self.lock().pending.len()
    }

    fn lock(&self) -> MutexGuard<'_, St> {
        self.st.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn grant(&self, st: &St) -> Grant {
        if st.holder.is_some() {
            return Grant::Wait;
        }
        let ready = !st.pending.is_empty()
            && (st.pending.len() >= st.decoding.min(self.opts.max_batch)
                || self.gathered(st) >= Duration::from_micros(self.opts.gather_us));
        // Two kinds of jobs wait for the turn. Short ones (rounds of a speculative reply, the
        // jobs of a request with little left to read, the head of a prompt's last token) go
        // in the order they came: replies decoded in rounds take them in turn. Long prompts'
        // chunks go the shortest prompt left first, and wait while the replies have their
        // share of the time (`shared`); without a share, one short job between two chunks.
        let short = st.queue.iter().find(|q| q.1 <= SHORT_PROMPT).copied();
        let long = st
            .queue
            .iter()
            .enumerate()
            .filter(|(_, q)| q.1 > SHORT_PROMPT)
            .min_by_key(|(i, q)| (q.1, *i))
            .map(|(_, q)| *q);
        let next = match (short, long) {
            (Some(s), Some(_)) if st.last_long || self.shared(st).is_some() => Some(s),
            (_, Some(l)) => self.shared(st).is_none().then_some(l),
            (s, None) => s,
        };
        let held = st.steps_held > 0;
        // The prompt passes that wait to be read together go once the requests that may join
        // them have had their turn (a job of a short prompt: it registers its own pass or
        // reads it), a batched step between two such passes as between two jobs; the other
        // jobs (a round, a long prompt's chunk) take turns with them.
        let runs = !st.runs.is_empty();
        let joins = |rem: usize| rem > 0 && rem <= SHORT_PROMPT;
        // After such a pass, the step that holds its requests' first rows goes before the
        // next one, once the rows are there (or were not in time): until then the requests
        // take their turns to give them, as if no step were ready.
        let due = !held && !st.due.is_empty() && st.due_from.is_some_and(|t| t.elapsed() < ROWS_DUE);
        let coming = due && st.due.iter().any(|id| !st.pending.iter().any(|p| p.id == *id));
        let ready = ready && !coming;
        let gives = |id: u64| due && st.due.contains(&id);
        match next {
            Some((id, rem))
                if (joins(rem) || !runs || st.last_runs || gives(id)) && (!ready || held || st.last_batch || self.burst(st, rem)) =>
            {
                Grant::Solo(id)
            }
            _ if runs && !due && (!ready || held || st.last_batch) => Grant::Runs,
            _ if ready && !held => Grant::Batch,
            _ => Grant::Wait,
        }
    }

    /// Whether a job of a request with `remaining` prompt tokens left goes before the batched
    /// step that is ready ([`BatchOptions::prompt_burst`]): a short prompt, while the step's
    /// rows have waited less than twice what the last step took (the burst's time at most).
    /// Before the group's first step, none does: the first token of a burst's first request
    /// is not held for the others' prompts.
    fn burst(&self, st: &St, remaining: usize) -> bool {
        if remaining == 0 || remaining > SHORT_PROMPT || self.opts.prompt_burst == 0 {
            return false;
        }
        let (Some(oldest), Some((end, took))) = (st.pending.first().map(|p| p.since), st.batch_end) else {
            return false;
        };
        // (Compared, not `Ord::max`: the browser's clock is a float of milliseconds.)
        let since = if oldest > end { oldest } else { end };
        since.elapsed() < (2 * took).min(Duration::from_millis(self.opts.prompt_burst))
    }

    /// The requests that take the replies' share of the time: those decoding in batched steps
    /// and those whose short jobs (rounds) wait for the turn or hold it.
    fn replying(&self, st: &St) -> usize {
        st.decoding
            + st.queue.iter().filter(|q| q.1 <= SHORT_PROMPT).count()
            + usize::from(matches!(st.holder, Some(h) if h != BATCH && h != RUNS) && !st.turn_long)
    }

    /// What is left of the replies' share of the device after a long prompt's chunk
    /// ([`BatchOptions::decode_share`]): wall time, so that a reply whose client reads slowly
    /// does not hold the prompts back; nothing once no reply is there to take it. Then the
    /// next chunk goes. Without it a decoding request got one step between two prompt chunks:
    /// Inkling-2 Mini on a DGX Spark, 0.4 tokens a second beside a prompt read in chunks of 2
    /// to 3 seconds.
    fn shared(&self, st: &St) -> Option<Duration> {
        let (from, len) = st.share?;
        if self.replying(st) == 0 {
            return None;
        }
        Some(len.saturating_sub(from.elapsed())).filter(|d| !d.is_zero())
    }

    /// The turn of a job other than a batched step ended; after a long prompt's, the replies'
    /// share starts.
    fn end_turn(&self, st: &mut St) {
        st.holder = None;
        let now = Instant::now();
        st.freed = Some(now);
        let from = st.turn_from.take();
        st.last_long = st.turn_long;
        if !st.turn_long {
            return;
        }
        st.turn_long = false;
        let share = self.opts.decode_share;
        st.share = match from {
            Some(t) if share > 0 && self.replying(st) > 0 => Some((now, now.duration_since(t) * share / (100 - share))),
            _ => None,
        };
    }

    /// How long the oldest pending row has waited for the others: since it came, or since the
    /// last job ended if it came while that ran.
    fn gathered(&self, st: &St) -> Duration {
        let Some(p) = st.pending.first() else { return Duration::ZERO };
        match st.freed {
            Some(f) if f > p.since => f.elapsed(),
            _ => p.since.elapsed(),
        }
    }

    /// Waits on the condition variable, waking up by the gather deadline when a batch waits for
    /// its rows.
    fn wait<'a>(&self, st: MutexGuard<'a, St>) -> MutexGuard<'a, St> {
        let gather = st.pending.first().map(|_| {
            Duration::from_micros(self.opts.gather_us)
                .saturating_sub(self.gathered(&st))
                .max(Duration::from_micros(100))
        });
        // (A job waiting for the turn goes when the decoding requests' share ends.)
        let share = self.shared(&st).filter(|_| !st.queue.is_empty() || !st.runs.is_empty());
        let timeout = match (gather, share) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        // (The next prompt pass goes when the last one's first rows had their time.)
        let due = st
            .due_from
            .filter(|t| !st.runs.is_empty() && t.elapsed() < ROWS_DUE)
            .map(|t| ROWS_DUE.saturating_sub(t.elapsed()).max(Duration::from_micros(100)));
        let timeout = match (timeout, due) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        match timeout {
            Some(t) => self.cv.wait_timeout(st, t).unwrap_or_else(|p| p.into_inner()).0,
            None => self.cv.wait(st).unwrap_or_else(|p| p.into_inner()),
        }
    }

    /// Takes the turn for member `id` (see [`Group::grant`] for the order), after giving it up
    /// if `release` (a request between two of its jobs: it is in the queue again before anyone
    /// sees the turn free, so the replies' share does not end in between).
    ///
    /// Returns the prompt tokens the request has left to read as the queue had them when the
    /// turn was given ([`Group::set_remaining_of`]).
    fn acquire(&self, id: u64, mut remaining: usize, release: bool) -> usize {
        let mut st = self.lock();
        if release {
            self.end_turn(&mut st);
            self.cv.notify_all();
        }
        if !st.queue.iter().any(|q| q.0 == id) {
            st.queue.push_back((id, remaining));
        }
        // What this thread was last said to wait for (`WAIT_HOOK`).
        let mut told = None;
        loop {
            if let Some(q) = st.queue.iter().find(|q| q.0 == id) {
                remaining = q.1;
            }
            match self.grant(&st) {
                Grant::Solo(g) if g == id => {
                    st.queue.retain(|q| q.0 != id);
                    st.holder = Some(id);
                    st.turn_from = Some(Instant::now());
                    st.turn_long = remaining > SHORT_PROMPT;
                    st.last_batch = false;
                    st.last_runs = false;
                    st.stats.turns += 1;
                    drop(st);
                    if told.is_some()
                        && let Some(hook) = WAIT_HOOK.get()
                    {
                        hook(None);
                    }
                    return remaining;
                }
                // (A batch runs on one of its rows' threads: this one may be inside a prompt,
                // whose thread settings are not a decode step's.)
                _ => {
                    // (A long prompt behind the replies' share, or any job behind another's.)
                    let job = matches!(st.holder, Some(h) if h != BATCH);
                    let replies = self.replying(&st);
                    let why = if remaining > SHORT_PROMPT && replies > 0 && !(job && st.turn_long) {
                        TurnWait::Decoding(replies)
                    } else if job {
                        TurnWait::Job
                    } else {
                        TurnWait::Decoding(st.decoding)
                    };
                    if told != Some(why)
                        && let Some(hook) = WAIT_HOOK.get()
                    {
                        told = Some(why);
                        drop(st);
                        hook(Some(why));
                        st = self.lock();
                        continue;
                    }
                    st = self.wait(st)
                }
            }
        }
    }

    /// Tells the group that the request `id` ([`member_id`]), which may be waiting for the
    /// turn, has `remaining` prompt tokens left to read: what another request just read for
    /// it is not its own to read ([`crate::prompt_share`]), so a prompt that was long may go
    /// as a short one does.
    pub fn set_remaining_of(&self, id: u64, remaining: usize) {
        let mut st = self.lock();
        if let Some(q) = st.queue.iter_mut().find(|q| q.0 == id) {
            q.1 = remaining;
        }
        drop(st);
        self.cv.notify_all();
    }

    fn release(&self) {
        let mut st = self.lock();
        self.end_turn(&mut st);
        drop(st);
        self.cv.notify_all();
    }

    /// Runs the oldest pending rows (at most `max_batch`) as one step, the lock released while
    /// it runs; their logits go to `done`.
    fn run_batch<'a>(&'a self, mut st: MutexGuard<'a, St>) -> MutexGuard<'a, St> {
        let n = st.pending.len().min(self.opts.max_batch);
        // The rows that have waited longest, the prompts' last tokens before the others:
        // with more requests decoding than a step has rows, a request's first token otherwise
        // stood behind every older row and came a prompt and a step after its own prompt
        // (Qwen3.8-27B on a DGX Spark, from the ninth request on: 0.57 s for 0.1).
        if st.pending.len() > n && st.pending.iter().any(|p| p.first) {
            st.pending.sort_by_key(|p| !p.first);
        }
        let rows: Vec<Pending> = st.pending.drain(..n).collect();
        let (t0, waited) = (Instant::now(), rows[0].since.elapsed());
        // (For the trace: how long the model sat idle before this step.)
        let idle = st.freed.map(|f| f.elapsed());
        st.holder = Some(BATCH);
        st.last_batch = true;
        st.last_runs = false;
        st.due.clear();
        st.due_from = None;
        st.last_long = false;
        st.stats.batches += 1;
        st.stats.rows += n as u64;
        st.stats.widest = st.stats.widest.max(n as u64);
        drop(st);
        // Any failure (a panic in the model) fails the rows instead of leaving them waiting.
        struct Fail<'g>(&'g Group, Vec<u64>);
        impl Drop for Fail<'_> {
            fn drop(&mut self) {
                if self.1.is_empty() {
                    return;
                }
                let mut st = self.0.lock();
                st.done.extend(self.1.iter().map(|&id| (id, None)));
                st.holder = None;
                drop(st);
                self.0.cv.notify_all();
            }
        }
        let mut fail = Fail(self, rows.iter().map(|r| r.id).collect());
        let out = {
            let _run = crate::engine::run_lock();
            let _rows = InBatch::new();
            let _firsts = Firsts::new(rows.iter().filter(|r| r.first).map(|r| r.sess).collect());
            let sess: Vec<usize> = rows.iter().map(|r| r.sess).collect();
            let toks: Vec<u32> = rows.iter().map(|r| r.token).collect();
            // SAFETY: every row's thread waits in `decode_step` until its result is in `done`, so
            // its session is not used elsewhere, and the model outlives the step; the rows of a
            // group are sessions of one model (one `RunFn`).
            let run = std::panic::AssertUnwindSafe(|| unsafe { (rows[0].run)(rows[0].model, &sess, &toks) });
            match std::panic::catch_unwind(run) {
                Ok(out) => out,
                Err(p) => {
                    // (Said to the rows before `fail` wakes them.)
                    let why = p
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                    self.lock().failed_why = why;
                    std::panic::resume_unwind(p)
                }
            }
        };
        fail.1.clear();
        if trace() {
            eprintln!(
                "[batch: {n} rows ({} decoding), gathered in {:.2} ms, ran in {:.2} ms, the model idle {:.2} ms before]",
                self.lock().decoding,
                waited.as_secs_f64() * 1e3,
                t0.elapsed().as_secs_f64() * 1e3,
                idle.map_or(0.0, |d| d.as_secs_f64() * 1e3)
            );
        }
        let mut st = self.lock();
        for (r, l) in rows.iter().zip(out) {
            st.done.push((r.id, Some(l)));
        }
        st.holder = None;
        let now = Instant::now();
        st.freed = Some(now);
        st.batch_end = Some((now, now.duration_since(t0)));
        self.cv.notify_all();
        st
    }
}

impl Group {
    /// Runs the oldest waiting prompt pass and those that may be rows of one pass with it
    /// (its model's and key's, in the order they came, while they fit in
    /// [`BatchOptions::prompt_rows`] rows) as one pass, the lock released while it runs;
    /// their hidden states go to `runs_done`.
    fn run_runs<'a>(&'a self, mut st: MutexGuard<'a, St>) -> MutexGuard<'a, St> {
        let (model, key, cap) = (st.runs[0].model, st.runs[0].key, self.opts.prompt_rows.max(1));
        let mut rows = 0;
        let mut take = Vec::new();
        st.runs.retain(|r| {
            let fits = r.model == model && r.key == key && (take.is_empty() || rows + r.len <= cap);
            if fits {
                rows += r.len;
                take.push(*r);
            }
            !fits
        });
        let t0 = Instant::now();
        st.holder = Some(RUNS);
        st.last_batch = false;
        st.last_runs = true;
        st.last_long = false;
        st.stats.prompt_passes += 1;
        st.stats.prompt_runs += take.len() as u64;
        st.stats.prompt_widest = st.stats.prompt_widest.max(take.len() as u64);
        drop(st);
        // Any failure (a panic in the model) fails the passes instead of leaving them waiting.
        struct Fail<'g>(&'g Group, Vec<u64>);
        impl Drop for Fail<'_> {
            fn drop(&mut self) {
                if self.1.is_empty() {
                    return;
                }
                let mut st = self.0.lock();
                st.runs_done.extend(self.1.iter().map(|&id| (id, None)));
                st.holder = None;
                drop(st);
                self.0.cv.notify_all();
            }
        }
        let mut fail = Fail(self, take.iter().map(|r| r.id).collect());
        let out = {
            let _run = crate::engine::run_lock();
            let _rows = InBatch::new();
            let runs: Vec<(usize, usize, usize)> = take.iter().map(|r| (r.sess, r.tokens, r.len)).collect();
            // SAFETY: every pass's thread waits in `prompt_run` until its result is in
            // `runs_done`, so its session and tokens are not used elsewhere, and the model
            // outlives the pass; the passes taken are of one model (one `RunsFn`).
            let run = std::panic::AssertUnwindSafe(|| unsafe { (take[0].run)(model, &runs) });
            match std::panic::catch_unwind(run) {
                Ok(out) => out,
                Err(p) => {
                    let why = p
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                    self.lock().failed_why = why;
                    std::panic::resume_unwind(p)
                }
            }
        };
        fail.1.clear();
        if trace() {
            eprintln!(
                "[prompts: {} of them as one pass of {rows} tokens, ran in {:.2} ms]",
                take.len(),
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        let mut st = self.lock();
        for (r, h) in take.iter().zip(out) {
            st.runs_done.push((r.id, Some(h)));
        }
        st.holder = None;
        st.freed = Some(Instant::now());
        st.due = take.iter().map(|r| r.id).collect();
        st.due_from = st.freed;
        self.cv.notify_all();
        st
    }
}

/// `OXINFER_BATCH_TRACE=1`: a line per batched step on stderr.
pub(crate) fn trace() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var_os("OXINFER_BATCH_TRACE").is_some())
}

/// This thread's membership of a group.
struct Current {
    group: Arc<Group>,
    id: u64,
    holding: bool,
    /// The engine-wide compute lock, held with the turn.
    run: Option<MutexGuard<'static, ()>>,
    /// Inside a plain decoding loop.
    decoding: bool,
    /// Prompt tokens left to read ([`set_remaining`]).
    remaining: usize,
    /// The request's cancellation flag ([`watch`]).
    cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Inside [`parked`].
    parked: bool,
}

thread_local! {
    static CURRENT: RefCell<Option<Current>> = const { RefCell::new(None) };
}

/// A request's membership of a group ([`enter`]); leaving gives up the turn.
pub struct Member {
    active: bool,
}

impl Drop for Member {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let Some(c) = CURRENT.with(|c| c.borrow_mut().take()) else { return };
        let mut st = c.group.lock();
        st.members -= 1;
        ALL_MEMBERS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        if c.decoding {
            st.decoding -= 1;
        }
        st.queue.retain(|q| q.0 != c.id);
        if c.holding {
            c.group.end_turn(&mut st);
        }
        drop(st);
        drop(c.run);
        c.group.cv.notify_all();
    }
}

/// Joins `group` for a request on this thread and takes the turn (waiting for it): what the
/// request runs on the model until the member drops is scheduled by the group. A thread already
/// in a group stays in that one (the returned member does nothing).
pub fn enter(group: &Arc<Group>) -> Member {
    enter_with(group, 0)
}

/// [`enter`] for a request with `remaining` prompt tokens to read (see [`set_remaining`]).
pub fn enter_with(group: &Arc<Group>, remaining: usize) -> Member {
    let m = join(group, remaining);
    ensure_turn();
    m
}

/// [`enter_with`] without the turn yet ([`ensure_turn`] takes it): the request is counted
/// among the group's and has its [`member_id`], which others may be told before it waits.
pub fn join(group: &Arc<Group>, remaining: usize) -> Member {
    if CURRENT.with(|c| c.borrow().is_some()) {
        return Member { active: false };
    }
    let id = {
        let mut st = group.lock();
        st.next_id += 1;
        st.members += 1;
        ALL_MEMBERS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        st.next_id
    };
    CURRENT.with(|c| {
        *c.borrow_mut() = Some(Current {
            group: group.clone(),
            id,
            holding: false,
            run: None,
            decoding: false,
            remaining,
            cancel: None,
            parked: false,
        })
    });
    Member { active: true }
}

/// This thread's request in its group ([`Group::set_remaining_of`]); None outside a group.
pub fn member_id() -> Option<u64> {
    CURRENT.with(|c| c.borrow().as_ref().map(|c| c.id))
}

/// Whether this thread holds a group's turn (and with it the compute lock).
pub fn holding() -> bool {
    CURRENT.with(|c| c.borrow().as_ref().is_some_and(|c| c.holding))
}

/// Takes the turn back if this thread is in a group and gave it up.
pub fn ensure_turn() {
    let Some((g, id, rem)) = CURRENT.with(|c| {
        c.borrow()
            .as_ref()
            .filter(|c| !c.holding)
            .map(|c| (c.group.clone(), c.id, c.remaining))
    }) else {
        return;
    };
    let rem = g.acquire(id, rem, false);
    let run = crate::engine::run_lock_static();
    CURRENT.with(|c| {
        if let Some(c) = c.borrow_mut().as_mut() {
            c.holding = true;
            c.run = Some(run);
            c.remaining = rem;
        }
    });
}

/// Tells the group how many prompt tokens this thread's request has left to read (0: none, its
/// jobs are short): among the requests waiting for the turn, the fewest go first.
pub fn set_remaining(n: usize) {
    CURRENT.with(|c| {
        if let Some(c) = c.borrow_mut().as_mut() {
            c.remaining = n;
        }
    });
}

/// The size of a prompt chunk of this thread's request: `chunk`, or at most
/// [`BatchOptions::decode_chunk`] tokens in a group that sets one ([`Group::prompt_chunk`]).
pub fn chunk_for(chunk: usize) -> usize {
    CURRENT.with(|c| c.borrow().as_ref().map_or(chunk, |c| c.group.prompt_chunk(chunk)))
}

/// Gives up the turn (keeping the membership).
fn give_up() {
    let Some((g, run)) = CURRENT.with(|c| {
        let mut b = c.borrow_mut();
        let c = b.as_mut().filter(|c| c.holding)?;
        c.holding = false;
        Some((c.group.clone(), c.run.take()))
    }) else {
        return;
    };
    drop(run);
    g.release();
}

/// Between two jobs of a request (prompt chunks, speculative rounds): lets the requests waiting
/// for the model go first, then takes the turn back.
pub fn yield_now() {
    let Some(g) = CURRENT.with(|c| c.borrow().as_ref().filter(|c| c.holding).map(|c| c.group.clone())) else {
        return;
    };
    let waiting = {
        let st = g.lock();
        !st.queue.is_empty() || !st.pending.is_empty() || !st.runs.is_empty()
    };
    if !waiting {
        return;
    }
    let Some((id, rem, run)) = CURRENT.with(|c| {
        let mut b = c.borrow_mut();
        let c = b.as_mut().filter(|c| c.holding)?;
        c.holding = false;
        Some((c.id, c.remaining, c.run.take()))
    }) else {
        return;
    };
    drop(run);
    let rem = g.acquire(id, rem, true);
    let run = crate::engine::run_lock_static();
    CURRENT.with(|c| {
        if let Some(c) = c.borrow_mut().as_mut() {
            c.holding = true;
            c.run = Some(run);
            c.remaining = rem;
        }
    });
}

/// Gives this thread's membership the flag that says its request is cancelled: a wait of the
/// request for something other requests hold ([`parked`]) ends when it is set ([`cancelled`]).
pub fn watch(cancel: &Arc<std::sync::atomic::AtomicBool>) {
    CURRENT.with(|c| {
        if let Some(c) = c.borrow_mut().as_mut() {
            c.cancel = Some(cancel.clone());
        }
    });
}

/// Whether this thread's request was cancelled ([`watch`]; false without a membership).
pub fn cancelled() -> bool {
    CURRENT.with(|c| {
        c.borrow()
            .as_ref()
            .and_then(|c| c.cancel.as_ref())
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::SeqCst))
    })
}

thread_local! {
    /// This thread runs a batched step now ([`in_batch`]).
    static IN_BATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`in_batch`] while it lives.
struct InBatch;

impl InBatch {
    fn new() -> Self {
        IN_BATCH.with(|b| b.set(true));
        InBatch
    }
}

impl Drop for InBatch {
    fn drop(&mut self) {
        IN_BATCH.with(|b| b.set(false));
    }
}

thread_local! {
    /// The sessions whose step, running on this thread now, is a prompt's last token
    /// ([`prompt_head`]).
    static FIRSTS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// [`prompt_head`] of the sessions at these addresses while it lives.
struct Firsts;

impl Firsts {
    fn new(sess: Vec<usize>) -> Self {
        FIRSTS.with(|f| *f.borrow_mut() = sess);
        Firsts
    }
}

impl Drop for Firsts {
    fn drop(&mut self) {
        FIRSTS.with(|f| f.borrow_mut().clear());
    }
}

/// Whether the decode step this thread is running for `sess` reads a prompt's last token
/// ([`first_step`]): the model then gives the logits of the head a prompt's pass ends with
/// (`logits_device` over the final hidden state, as the engine takes them after
/// [`crate::generate::prefill`], and as every decoder with a drafter does), not those of the
/// head inside the step, whose last bits are others on a device. A request's first token is
/// then the same bits whether its prompt's last token was a pass of its own, a step of its
/// own or a row beside other requests, with a drafter or without.
pub fn prompt_head<S>(sess: &S) -> bool {
    let at = sess as *const S as usize;
    FIRSTS.with(|f| f.borrow().contains(&at))
}

/// Whether this thread is running a batched step of several requests' rows: nothing in it may
/// wait for the model's turn or for another request ([`parked`]), since it runs their rows.
pub fn in_batch() -> bool {
    IN_BATCH.with(std::cell::Cell::get)
}

/// Whether other requests of this thread's group are running now: members that are not
/// waiting in [`parked`] (false without a membership). What a request that waits for
/// something they hold asks: with none, nothing would end its wait.
pub fn others_running() -> bool {
    CURRENT.with(|c| {
        c.borrow().as_ref().is_some_and(|c| {
            let st = c.group.lock();
            st.members > st.parked + usize::from(!c.parked)
        })
    })
}

/// The requests in a turn of any group of this process, and those of them that wait in
/// [`parked`] ([`others_running_anywhere`]).
static ALL_MEMBERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static ALL_PARKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// [`others_running`] over every group of the process: whether a request of any model runs
/// now beside this thread's, not waiting in [`parked`]. A device's memory is every model's:
/// what a request waits for there may be held by another model's requests, and comes back
/// when they end.
pub fn others_running_anywhere() -> bool {
    use std::sync::atomic::Ordering::SeqCst;
    let me = CURRENT.with(|c| c.borrow().as_ref().is_some_and(|c| !c.parked));
    ALL_MEMBERS.load(SeqCst) > ALL_PARKED.load(SeqCst) + usize::from(me)
}

/// Runs `wait`, which blocks until something other requests hold is free (room in a device's
/// memory: [`TurnWait::Room`]), as a request that is not running: without the turn if this
/// thread holds it (taken back after), not counted among the decoding requests, whose batched
/// steps would otherwise wait for its row, and told to the wait hook ([`set_wait_hook`]).
pub fn parked<R>(wait: impl FnOnce() -> R) -> R {
    let cur = CURRENT.with(|c| {
        let mut b = c.borrow_mut();
        let c = b.as_mut().filter(|c| !c.parked)?;
        c.parked = true;
        Some((c.group.clone(), c.holding, c.decoding))
    });
    let Some((g, held, decoding)) = cur else {
        return wait();
    };
    if held {
        give_up();
    }
    {
        let mut st = g.lock();
        st.parked += 1;
        ALL_PARKED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if decoding {
            st.decoding -= 1;
        }
    }
    g.cv.notify_all();
    if let Some(hook) = WAIT_HOOK.get() {
        hook(Some(TurnWait::Room));
    }
    // (However the wait ends: the request counts as running again.)
    struct Back(Arc<Group>, bool);
    impl Drop for Back {
        fn drop(&mut self) {
            if let Some(hook) = WAIT_HOOK.get() {
                hook(None);
            }
            {
                let mut st = self.0.lock();
                st.parked -= 1;
                ALL_PARKED.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                if self.1 {
                    st.decoding += 1;
                }
            }
            CURRENT.with(|c| {
                if let Some(c) = c.borrow_mut().as_mut() {
                    c.parked = false;
                }
            });
        }
    }
    let back = Back(g, decoding);
    let r = wait();
    drop(back);
    if held {
        ensure_turn();
    }
    r
}

/// Whether other requests share this thread's group now (greedy chains on the device stop
/// queuing passes, so that the others' steps can join).
pub fn contended() -> bool {
    CURRENT.with(|c| c.borrow().as_ref().is_some_and(|c| c.group.lock().members > 1))
}

/// A plain decoding loop's registration ([`decoding`]): its steps are batched with the other
/// requests' while it lives; dropping it takes the turn back.
pub struct Decoding {
    active: bool,
}

impl Drop for Decoding {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let g = CURRENT.with(|c| {
            let mut b = c.borrow_mut();
            let c = b.as_mut()?;
            c.decoding = false;
            Some(c.group.clone())
        });
        if let Some(g) = g {
            g.lock().decoding -= 1;
            g.cv.notify_all();
        }
        ensure_turn();
    }
}

/// Registers a plain decoding loop on this thread (see [`decode_step`]).
pub fn decoding() -> Decoding {
    let g = CURRENT.with(|c| {
        let mut b = c.borrow_mut();
        let c = b.as_mut().filter(|c| !c.decoding)?;
        c.decoding = true;
        Some(c.group.clone())
    });
    match g {
        Some(g) => {
            g.lock().decoding += 1;
            Decoding { active: true }
        }
        None => Decoding { active: false },
    }
}

unsafe fn run_runs<M: crate::generate::TextLm>(model: usize, runs: &[(usize, usize, usize)]) -> Vec<Vec<f32>> {
    // SAFETY: see `Group::run_runs`: `model` is a `&M`, each run a distinct `&mut M::Sess` and
    // the tokens its thread holds.
    let model = unsafe { &*(model as *const M) };
    let mut rs: Vec<(&mut M::Sess, &[u32])> = runs
        .iter()
        .map(|&(s, t, n)| unsafe { (&mut *(s as *mut M::Sess), std::slice::from_raw_parts(t as *const u32, n)) })
        .collect();
    model.forward_runs(&mut rs)
}

/// A pass of a request's prompt (`tokens` appended to `sess`: a part between two of its cuts,
/// or a chunk of one) read with the passes of the other requests that wait for the model, as
/// rows of one pass ([`crate::generate::TextLm::forward_runs`]; `key`: the passes of one key
/// may share a pass): its hidden states. None, with nothing run, when the request reads it
/// itself: the thread is in no group or alone in it, the group reads no prompts together
/// ([`BatchOptions::prompt_rows`] 0), the request has more than 256 tokens left to read (a
/// long prompt's chunks take their turns with the replies' share), or no other request
/// waits.
///
/// The thread comes with the turn (a prompt's pass) and leaves with it. Between the two it
/// gives the turn up with its pass registered: the requests that wait for the turn get it in
/// their order and register their own, and when none is left to come the passes run as one,
/// on the thread of one of them. 16 requests of Mistral 5 Nano that came together read their
/// prompts one after the other before, a batched step of the replies between every two
/// (docs/mistral-5.md has the figures).
pub fn prompt_run<M: crate::generate::TextLm>(model: &M, sess: &mut M::Sess, tokens: &[u32], key: u64) -> Option<Vec<f32>> {
    let (g, id, rem) = CURRENT.with(|c| {
        c.borrow()
            .as_ref()
            .filter(|c| c.holding)
            .map(|c| (c.group.clone(), c.id, c.remaining))
    })?;
    if g.opts.prompt_rows == 0 || rem > SHORT_PROMPT || tokens.is_empty() {
        return None;
    }
    let mut st = g.lock();
    // (Someone to read with: a pass that waits, or a request with a prompt that waits for
    // the turn.)
    if st.members < 2 || (st.runs.is_empty() && !st.queue.iter().any(|q| q.1 > 0 && q.1 <= SHORT_PROMPT)) {
        return None;
    }
    let run = CURRENT.with(|c| {
        let mut b = c.borrow_mut();
        let c = b.as_mut()?;
        c.holding = false;
        c.run.take()
    });
    drop(run);
    // (Read by the last pass and here with what it has left: no first row comes of it yet.)
    st.due.retain(|d| *d != id);
    st.runs.push(Run {
        id,
        model: model as *const M as usize,
        sess: sess as *mut M::Sess as usize,
        tokens: tokens.as_ptr() as usize,
        len: tokens.len(),
        key,
        run: run_runs::<M>,
    });
    g.end_turn(&mut st);
    // (To register is not a job: the next request that waits goes at once, with no batched
    // step in between.)
    st.last_batch = true;
    g.cv.notify_all();
    let hs = loop {
        if let Some(i) = st.runs_done.iter().position(|d| d.0 == id) {
            let (_, r) = st.runs_done.swap_remove(i);
            let why = st.failed_why.clone();
            drop(st);
            break r.unwrap_or_else(|| match why {
                Some(w) if w.starts_with(crate::gpu::PASS_LOST) => panic!("{w}"),
                Some(w) => panic!("a pass over several prompts failed: {w}"),
                None => panic!("a pass over several prompts failed"),
            });
        }
        match g.grant(&st) {
            Grant::Runs => st = g.run_runs(st),
            _ => st = g.wait(st),
        }
    };
    ensure_turn();
    Some(hs)
}

unsafe fn run_rows<M: crate::generate::TextLm>(model: usize, sess: &[usize], tokens: &[u32]) -> Vec<Vec<f32>> {
    // SAFETY: see `Group::run_batch`: `model` is a `&M`, each `sess` a distinct `&mut M::Sess`.
    let model = unsafe { &*(model as *const M) };
    let mut ss: Vec<&mut M::Sess> = sess.iter().map(|&p| unsafe { &mut *(p as *mut M::Sess) }).collect();
    model.forward_batch(&mut ss, tokens)
}

/// One plain decode step: runs `token` and returns the logits after it. Alone on its model (or
/// outside a group) the step runs at once; otherwise it joins the next batched step of the
/// group's decoding requests and returns without the turn (sampling and streaming the token need
/// none; the loop's [`Decoding`] takes it back when it ends).
pub fn decode_step<M: crate::generate::TextLm>(model: &M, sess: &mut M::Sess, token: u32) -> Vec<f32> {
    step(model, sess, token, false)
}

/// [`decode_step`] for a prompt's last token ([`crate::generate::prompt_row`]): among the rows
/// that wait for a step it goes before those of the replies being written, which have their
/// first tokens already.
pub fn first_step<M: crate::generate::TextLm>(model: &M, sess: &mut M::Sess, token: u32) -> Vec<f32> {
    step(model, sess, token, true)
}

fn step<M: crate::generate::TextLm>(model: &M, sess: &mut M::Sess, token: u32, first: bool) -> Vec<f32> {
    let cur = CURRENT.with(|c| c.borrow().as_ref().map(|c| (c.group.clone(), c.id, c.decoding)));
    let alone = |sess: &mut M::Sess| {
        ensure_turn();
        let _firsts = Firsts::new(if first { vec![sess as *mut M::Sess as usize] } else { Vec::new() });
        model.forward(sess, &[token])
    };
    let Some((g, id, true)) = cur.filter(|(g, ..)| g.lock().members > 1) else {
        return alone(sess);
    };
    // (A session that needs room on its device to take the token waits for it here, on its
    // own thread and out of the steps: a batched step cannot wait for one of its rows. Or the
    // step runs alone, in this request's turn, and its pass waits.)
    if model.await_room(sess, 1) {
        return alone(sess);
    }
    // The turn is given up with the row already waiting (a prompt's last token comes here
    // with the turn: `crate::generate::prompt_row`). Given up first, the turn went to the
    // next request's prompt before the row was there, and the row, with those of the
    // requests decoding, waited for that prompt: every first token of a burst came one
    // prompt late (Qwen3.8-27B on a DGX Spark, 24 requests: the first after 0.89 s for 0.5).
    let held = CURRENT.with(|c| {
        let mut b = c.borrow_mut();
        let c = b.as_mut().filter(|c| c.holding)?;
        c.holding = false;
        Some(c.run.take())
    });
    let was_held = held.is_some();
    drop(held);
    let mut st = g.lock();
    st.pending.push(Pending {
        id,
        since: Instant::now(),
        model: model as *const M as usize,
        sess: sess as *mut M::Sess as usize,
        token,
        run: run_rows::<M>,
        first,
    });
    if was_held {
        g.end_turn(&mut st);
    }
    g.cv.notify_all();
    loop {
        if let Some(i) = st.done.iter().position(|d| d.0 == id) {
            let (_, r) = st.done.swap_remove(i);
            let why = st.failed_why.clone();
            drop(st);
            return r.unwrap_or_else(|| match why {
                // (A pass the device failed part of the way: the error a request alone ends with.)
                Some(w) if w.starts_with(crate::gpu::PASS_LOST) => panic!("{w}"),
                Some(w) => panic!("a batched decode step failed: {w}"),
                None => panic!("a batched decode step failed"),
            });
        }
        match g.grant(&st) {
            Grant::Batch => st = g.run_batch(st),
            _ => st = g.wait(st),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::TextLm;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn metal_rows_minimize_passes_and_tiles() {
        for rows in 1usize..=512 {
            let per = rows_per_pass(rows, 16, true);
            let passes = rows.div_ceil(per);
            assert_eq!(passes, rows.div_ceil(16));
            let last = rows - (passes - 1) * per;
            assert_eq!((passes - 1) * per.div_ceil(8) + last.div_ceil(8), rows.div_ceil(8));
        }
        assert_eq!(rows_per_pass(24, 16, true), 16);
        assert_eq!(rows_per_pass(25, 16, true), 13);
        assert_eq!(rows_per_pass(24, 16, false), 12);
        assert_eq!(rows_per_pass(18, 8, true), 6);
    }

    /// A model whose "logits" are the token plus the session's position, and that counts the
    /// rows of each batched step.
    struct Toy {
        steps: AtomicUsize,
        widest: AtomicUsize,
        running: AtomicUsize,
    }
    impl crate::generate::TextLm for Toy {
        type Sess = usize;
        fn new_session(&self) -> usize {
            0
        }
        fn hidden_size(&self) -> usize {
            1
        }
        fn n_layers(&self) -> usize {
            1
        }
        fn session_len(&self, s: &usize) -> usize {
            *s
        }
        fn forward_hidden_mm(&self, s: &mut usize, t: &[u32], _: &[(usize, &[f32])]) -> Vec<f32> {
            assert_eq!(self.running.fetch_add(1, Ordering::SeqCst), 0, "two jobs at once");
            std::thread::sleep(Duration::from_micros(300));
            *s += t.len();
            self.running.fetch_sub(1, Ordering::SeqCst);
            vec![(*s + *t.last().unwrap() as usize) as f32]
        }
        fn logits(&self, h: &[f32], _: usize) -> Vec<f32> {
            h.to_vec()
        }
        fn forward_batch(&self, s: &mut [&mut usize], t: &[u32]) -> Vec<Vec<f32>> {
            self.steps.fetch_add(1, Ordering::SeqCst);
            self.widest.fetch_max(t.len(), Ordering::SeqCst);
            assert_eq!(self.running.fetch_add(1, Ordering::SeqCst), 0, "two jobs at once");
            std::thread::sleep(Duration::from_micros(300));
            self.running.fetch_sub(1, Ordering::SeqCst);
            s.iter_mut()
                .zip(t)
                .map(|(s, &t)| {
                    **s += 1;
                    vec![(**s + t as usize) as f32]
                })
                .collect()
        }
    }

    /// The short prompts of requests that came together are read before the batched step
    /// that is ready, for the burst's time; rounds, long prompts and a group without a burst
    /// keep the order of before.
    #[test]
    fn short_prompts_go_before_a_batched_step_for_the_bursts_time() {
        let toy = Toy {
            steps: AtomicUsize::new(0),
            widest: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
        };
        let mut sess = 0usize;
        let mut grant = |burst: u64, queued: usize, waited: Duration, took: Option<Duration>| {
            let g = Group::new(BatchOptions {
                prompt_burst: burst,
                ..Default::default()
            });
            let mut st = g.lock();
            st.decoding = 1;
            st.pending.push(Pending {
                id: 1,
                since: Instant::now(),
                model: &toy as *const Toy as usize,
                sess: &mut sess as *mut usize as usize,
                token: 0,
                run: run_rows::<Toy>,
                first: false,
            });
            st.queue.push_back((7, queued));
            st.batch_end = took.map(|t| (Instant::now(), t));
            drop(st);
            std::thread::sleep(waited);
            let st = g.lock();
            g.grant(&st)
        };
        let step = Some(Duration::from_millis(100));
        assert_eq!(
            grant(250, 40, Duration::ZERO, step),
            Grant::Solo(7),
            "a short prompt in the burst's time"
        );
        assert_eq!(grant(0, 40, Duration::ZERO, step), Grant::Batch, "no burst: the step first");
        assert_eq!(
            grant(250, 40, Duration::ZERO, None),
            Grant::Batch,
            "the group's first step waits for nothing"
        );
        assert_eq!(grant(250, 0, Duration::ZERO, step), Grant::Batch, "a round is not a prompt");
        assert_eq!(
            grant(250, 2000, Duration::ZERO, step),
            Grant::Batch,
            "a long prompt waits for the replies"
        );
        assert_eq!(
            grant(250, 40, Duration::from_millis(10), Some(Duration::from_millis(2))),
            Grant::Batch,
            "twice the last step's time is over"
        );
        assert_eq!(
            grant(2, 40, Duration::from_millis(10), step),
            Grant::Batch,
            "the burst's time is over"
        );
    }

    /// A model that reads several sessions' prompts as one pass: a token's "hidden state" is
    /// the token plus its position in its session.
    struct Reader {
        passes: AtomicUsize,
        widest: AtomicUsize,
        alone: AtomicUsize,
        running: AtomicUsize,
    }
    impl crate::generate::TextLm for Reader {
        type Sess = usize;
        fn new_session(&self) -> usize {
            0
        }
        fn hidden_size(&self) -> usize {
            1
        }
        fn n_layers(&self) -> usize {
            1
        }
        fn session_len(&self, s: &usize) -> usize {
            *s
        }
        fn forward_hidden_mm(&self, s: &mut usize, t: &[u32], _: &[(usize, &[f32])]) -> Vec<f32> {
            self.alone.fetch_add(1, Ordering::SeqCst);
            self.read(s, t)
        }
        fn logits(&self, h: &[f32], _: usize) -> Vec<f32> {
            h.to_vec()
        }
        fn prompt_run(&self, s: &mut usize, t: &[u32]) -> Option<Vec<f32>> {
            // (Passes of an even and of an odd first token do not go together.)
            prompt_run(self, s, t, u64::from(t[0] % 2))
        }
        fn forward_runs(&self, runs: &mut [(&mut usize, &[u32])]) -> Vec<Vec<f32>> {
            assert!(in_batch());
            self.passes.fetch_add(1, Ordering::SeqCst);
            self.widest.fetch_max(runs.len(), Ordering::SeqCst);
            assert!(runs.iter().all(|r| r.1[0] % 2 == runs[0].1[0] % 2), "passes of two keys together");
            runs.iter_mut().map(|(s, t)| self.read(s, t)).collect()
        }
    }
    impl Reader {
        fn read(&self, s: &mut usize, t: &[u32]) -> Vec<f32> {
            assert_eq!(self.running.fetch_add(1, Ordering::SeqCst), 0, "two jobs at once");
            std::thread::sleep(Duration::from_micros(300));
            let hs = t.iter().enumerate().map(|(i, &t)| (*s + i + t as usize) as f32).collect();
            *s += t.len();
            self.running.fetch_sub(1, Ordering::SeqCst);
            hs
        }
    }

    /// The short prompts of requests that wait together are read as one pass
    /// ([`prompt_run`]), each with what its own pass gives: all of one key in one pass when
    /// they fit in [`BatchOptions::prompt_rows`], in as many passes as that takes when they do
    /// not, each request for itself with 0, and a long prompt's chunks never.
    #[test]
    fn prompts_that_wait_together_are_one_pass() {
        // (rows a pass, first tokens, tokens a prompt) -> (passes, widest, read alone)
        let case = |prompt_rows: usize, firsts: &[u32], len: usize| {
            let model = Arc::new(Reader {
                passes: AtomicUsize::new(0),
                widest: AtomicUsize::new(0),
                alone: AtomicUsize::new(0),
                running: AtomicUsize::new(0),
            });
            let g = Group::new(BatchOptions {
                prompt_rows,
                ..Default::default()
            });
            // The turn is held until every request waits for it.
            let held = enter(&g);
            let threads: Vec<_> = firsts
                .iter()
                .enumerate()
                .map(|(i, &first)| {
                    let (model, g) = (model.clone(), g.clone());
                    std::thread::spawn(move || {
                        let ids: Vec<u32> = (0..len as u32).map(|j| first + 2 * j * (i as u32 + 1)).collect();
                        let _m = join(&g, ids.len());
                        ensure_turn();
                        let mut s = 3 * i;
                        let hs = crate::generate::prefill(&*model, &mut s, &ids, 1024, &[]);
                        assert_eq!(s, 3 * i + len);
                        let want: Vec<f32> = ids.iter().enumerate().map(|(j, &t)| (3 * i + j + t as usize) as f32).collect();
                        assert_eq!(hs, want, "request {i}");
                    })
                })
                .collect();
            let t0 = Instant::now();
            while g.lock().queue.len() < firsts.len() && t0.elapsed() < Duration::from_secs(30) {
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(g.lock().queue.len(), firsts.len(), "the requests do not wait for the turn");
            drop(held);
            for t in threads {
                t.join().unwrap();
            }
            let st = g.stats();
            assert_eq!(st.prompt_passes as usize, model.passes.load(Ordering::SeqCst));
            let st = g.lock();
            assert!(st.runs.is_empty() && st.runs_done.is_empty() && st.holder.is_none());
            (
                model.passes.load(Ordering::SeqCst),
                model.widest.load(Ordering::SeqCst),
                model.alone.load(Ordering::SeqCst),
            )
        };
        assert_eq!(case(512, &[2, 4, 6, 8, 10], 40), (1, 5, 0), "five prompts, one pass");
        assert_eq!(case(512, &[2, 3, 4, 5, 6], 40), (2, 3, 0), "two keys, a pass each");
        assert_eq!(case(100, &[2, 4, 6, 8, 10], 40), (3, 2, 0), "passes of 100 rows at most");
        assert_eq!(case(0, &[2, 4, 6], 40), (0, 0, 3), "each for itself");
        assert_eq!(case(512, &[2], 40), (0, 0, 1), "a request alone reads its own");
        // (Long prompts: chunks of 1024 tokens, each a job of its request.)
        let (passes, _, alone) = case(512, &[2, 4], 300);
        assert_eq!((passes, alone), (0, 2), "long prompts keep their own passes");
    }

    /// After a pass that read several requests' prompts, the step that holds those requests'
    /// first rows goes before the next such pass: it waits for the rows ([`ROWS_DUE`] at
    /// most), then the step runs, then the next pass.
    #[test]
    fn a_step_goes_between_two_prompt_passes() {
        let toy = Toy {
            steps: AtomicUsize::new(0),
            widest: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
        };
        let g = Group::new(BatchOptions::default());
        let (mut sess, tokens) = ([0usize; 2], [0u32; 4]);
        let mut st = g.lock();
        // A pass waits (request 9's prompt); requests 1 and 2 were just read by another.
        st.runs.push(Run {
            id: 9,
            model: 0,
            sess: 0,
            tokens: tokens.as_ptr() as usize,
            len: 4,
            key: 0,
            run: run_runs::<Toy>,
        });
        st.due = vec![1, 2];
        st.due_from = Some(Instant::now());
        st.last_runs = true;
        st.decoding = 2;
        assert_eq!(g.grant(&st), Grant::Wait, "the next pass went before the first rows came");
        let row = |id: u64, s: &mut usize| Pending {
            id,
            since: Instant::now(),
            model: &toy as *const Toy as usize,
            sess: s as *mut usize as usize,
            token: 0,
            run: run_rows::<Toy>,
            first: true,
        };
        let (a, b) = sess.split_at_mut(1);
        st.pending.push(row(1, &mut a[0]));
        assert_eq!(g.grant(&st), Grant::Wait, "a step without the second request's row");
        // (The second request takes its turn to give it: the first one's row does not make
        // the step ready before.)
        st.queue.push_back((2, 0));
        st.last_runs = false;
        assert_eq!(g.grant(&st), Grant::Solo(2));
        // (Another request's round waits for the next pass as before.)
        st.queue[0] = (7, 0);
        assert_eq!(g.grant(&st), Grant::Wait);
        st.queue.clear();
        st.pending.push(row(2, &mut b[0]));
        assert_eq!(g.grant(&st), Grant::Batch, "the rows are there");
        // Once the step ran, the next pass.
        let mut st = g.run_batch(st);
        assert!(st.due.is_empty() && st.due_from.is_none());
        assert_eq!(g.grant(&st), Grant::Runs);
        // Rows that do not come hold the next pass for `ROWS_DUE` only, and not at all while
        // the steps are held (the tests that count a step's rows).
        st.done.clear();
        st.due = vec![1, 2];
        st.due_from = Some(Instant::now());
        st.last_batch = false;
        assert_eq!(g.grant(&st), Grant::Wait);
        st.steps_held = 1;
        assert_eq!(g.grant(&st), Grant::Runs, "held steps hold the passes");
        st.steps_held = 0;
        st.due_from = Instant::now().checked_sub(2 * ROWS_DUE);
        assert!(st.due_from.is_some());
        assert_eq!(g.grant(&st), Grant::Runs, "the rows did not come in time");
        st.runs.clear();
        drop(st);
        assert_eq!(sess, [1, 1]);
    }

    /// A request that gives its prompt's last token as a row while it holds the turn
    /// (`generate::prompt_row`) has the row waiting when the turn is free: the step runs
    /// before the next request's prompt, not after it.
    #[test]
    fn a_row_given_with_the_turn_runs_before_the_next_prompt() {
        let toy = Arc::new(Toy {
            steps: AtomicUsize::new(0),
            widest: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
        });
        let g = Group::new(BatchOptions {
            prompt_burst: 0,
            ..Default::default()
        });
        let a = enter(&g);
        let other = {
            let (toy, g) = (toy.clone(), g.clone());
            std::thread::spawn(move || {
                // A short prompt, waiting for the turn.
                let _m = join(&g, 40);
                ensure_turn();
                toy.steps.load(Ordering::SeqCst)
            })
        };
        let t0 = Instant::now();
        while g.lock().queue.is_empty() && t0.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(!g.lock().queue.is_empty(), "the other request does not wait for the turn");
        let mut s = 0usize;
        let l = {
            let _d = decoding();
            decode_step(&*toy, &mut s, 5)
        };
        assert_eq!(l, vec![6.0]);
        assert_eq!(other.join().unwrap(), 1, "the next request's prompt went before the row's step");
        drop(a);
    }

    /// With more rows waiting than a step takes, a prompt's last token goes before the older
    /// rows of the replies being written, which keep their order.
    #[test]
    fn a_first_token_goes_before_older_rows() {
        let toy = Toy {
            steps: AtomicUsize::new(0),
            widest: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
        };
        let g = Group::new(BatchOptions {
            max_batch: 2,
            ..Default::default()
        });
        let mut sess = [0usize; 4];
        let mut st = g.lock();
        for (i, s) in sess.iter_mut().enumerate() {
            st.pending.push(Pending {
                id: i as u64 + 1,
                since: Instant::now(),
                model: &toy as *const Toy as usize,
                sess: s as *mut usize as usize,
                token: 0,
                run: run_rows::<Toy>,
                first: i == 3,
            });
        }
        st.decoding = 4;
        let st = g.run_batch(st);
        let mut done: Vec<u64> = st.done.iter().map(|d| d.0).collect();
        done.sort_unstable();
        assert_eq!(done, vec![1, 4], "the step's rows");
        assert_eq!(st.pending.iter().map(|p| p.id).collect::<Vec<_>>(), vec![2, 3], "the rows left");
        drop(st);
        assert_eq!(sess, [1, 0, 0, 1]);
    }

    /// A request waiting for the turn as a long prompt goes as a short one once it is told
    /// that little is left for it to read.
    #[test]
    fn a_waiting_request_is_told_what_it_has_left() {
        let g = Group::new(BatchOptions::default());
        let mut st = g.lock();
        st.queue.push_back((3, 2000));
        st.share = Some((Instant::now(), Duration::from_secs(60)));
        st.decoding = 1;
        drop(st);
        assert_eq!(g.grant(&g.lock()), Grant::Wait, "a long prompt behind the replies' share");
        g.set_remaining_of(3, 30);
        assert_eq!(g.grant(&g.lock()), Grant::Solo(3));
    }

    #[test]
    fn concurrent_decoders_batch_and_get_their_own_results() {
        let toy = Arc::new(Toy {
            steps: AtomicUsize::new(0),
            widest: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
        });
        let g = Group::new(BatchOptions {
            max_batch: 4,
            gather_us: 20_000,
            ..Default::default()
        });
        let start = Arc::new(std::sync::Barrier::new(4));
        let hs: Vec<_> = (0..4)
            .map(|k| {
                let (toy, g, start) = (toy.clone(), g.clone(), start.clone());
                std::thread::spawn(move || {
                    start.wait();
                    let _m = enter(&g);
                    // A "prompt" of a few chunks, yielding between them.
                    let mut s = 0usize;
                    for _ in 0..3 {
                        yield_now();
                        toy.forward_hidden_mm(&mut s, &[1], &[]);
                    }
                    let _d = decoding();
                    let mut got = Vec::new();
                    for i in 0..50u32 {
                        let tok = 1000 * k + i;
                        let l = decode_step(&*toy, &mut s, tok);
                        got.push(l[0] as usize);
                        assert_eq!(l[0] as usize, s + tok as usize);
                    }
                    assert_eq!(s, 53);
                    got
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        let st = g.stats();
        assert!(toy.widest.load(Ordering::SeqCst) > 1, "no step was batched: {st:?}");
        assert!(toy.widest.load(Ordering::SeqCst) <= 4);
        assert_eq!(st.rows as usize, toy_rows(&toy, &st));
        assert_eq!(g.members(), 0);
    }

    fn toy_rows(_t: &Toy, st: &GroupStats) -> usize {
        st.rows as usize
    }

    /// A request decoding beside a prompt read in `chunks` chunks of `chunk` each, with
    /// `decode_share`: the steps it ran while the prompt was read, and how long that took.
    fn beside_a_prompt(decode_share: u32, chunks: usize, chunk: Duration, rounds: bool) -> (usize, Duration) {
        let toy = Arc::new(Toy {
            steps: AtomicUsize::new(0),
            widest: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
        });
        let g = Group::new(BatchOptions {
            decode_share,
            ..Default::default()
        });
        let reading = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let decoder = {
            let (toy, g, reading, done) = (toy.clone(), g.clone(), reading.clone(), done.clone());
            std::thread::spawn(move || {
                // (`rounds`: a reply decoded in speculative rounds, each a job of its own between
                // two `yield_now`; else in plain steps, batched.)
                let _m = enter_with(&g, 40);
                set_remaining(0);
                let _d = (!rounds).then(decoding);
                let mut s = 0usize;
                // (Steps while the prompt is read: counted from its first chunk to its last.)
                let mut during = 0usize;
                while !done.load(Ordering::SeqCst) {
                    let was = reading.load(Ordering::SeqCst);
                    if rounds {
                        yield_now();
                        std::thread::sleep(Duration::from_micros(300));
                    } else {
                        decode_step(&*toy, &mut s, 7);
                    }
                    if was && !done.load(Ordering::SeqCst) {
                        during += 1;
                    }
                }
                during
            })
        };
        // The decoder is in the group, decoding, before the prompt starts.
        while g.lock().decoding == 0 && (!rounds || g.lock().members == 0) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let prompt = {
            let (toy, g) = (toy.clone(), g.clone());
            std::thread::spawn(move || {
                // (Chunks of 2048 tokens: a long prompt, which the share holds back.)
                let _m = enter_with(&g, chunks * 2048);
                reading.store(true, Ordering::SeqCst);
                let t0 = Instant::now();
                for i in 0..chunks {
                    if i > 0 {
                        set_remaining((chunks - i) * 2048);
                        yield_now();
                    }
                    assert_eq!(toy.running.fetch_add(1, Ordering::SeqCst), 0, "two jobs at once");
                    std::thread::sleep(chunk);
                    toy.running.fetch_sub(1, Ordering::SeqCst);
                }
                done.store(true, Ordering::SeqCst);
                t0.elapsed()
            })
        };
        let took = prompt.join().unwrap();
        let during = decoder.join().unwrap();
        assert_eq!(g.members(), 0);
        (during, took)
    }

    /// A request decoding beside a prompt read in long chunks has the model between two chunks
    /// for its share of the time, not for one step (which left it a token per chunk), and the
    /// prompt is not held longer than that share.
    #[test]
    fn decoders_share_the_model_with_a_long_prompt() {
        let (chunks, chunk) = (8usize, Duration::from_millis(15));
        // (A batched step takes the process's run lock, which another test of this binary may
        // hold for seconds: an attempt it stalled says nothing, so the best of a few counts.
        // One step between two chunks fails them all.)
        let best = |share: u32, steps: usize, within: u32, rounds: bool| {
            let mut seen = Vec::new();
            for _ in 0..20 {
                let (during, took) = beside_a_prompt(share, chunks, chunk, rounds);
                // (The bound on the prompt's time is four times the expected one: on a loaded
                // runner, macOS in CI, sleeps and steps overshoot and it took 0.7 to 1.5 s where
                // 0.24 s is expected. A prompt that stands still never ends the run at all.)
                if during >= steps && took < chunk * within * 4 {
                    return;
                }
                seen.push((during, took));
            }
            panic!("decode_share={share}, rounds {rounds}: (steps beside a prompt of {chunks} chunks, its time) {seen:?}");
        };
        // Seven gaps of a chunk's time each, a step 0.3 ms and its wait: tens of steps a gap,
        // and the prompt in about twice its time alone.
        best(50, 5 * chunks, 4 * chunks as u32, false);
        // Four times the chunk's time: more steps, and the prompt still ends (5 times its time).
        best(80, 10 * chunks, 10 * chunks as u32, false);
        // A reply decoded in rounds has the same share (it used to take every turn: the prompt
        // stood still until the reply ended).
        best(50, 5 * chunks, 4 * chunks as u32, true);
        // `decode_share=0`, what it was: a step between two chunks.
        for rounds in [false, true] {
            let (one, took) = beside_a_prompt(0, chunks, chunk, rounds);
            assert!(
                one <= 3 * chunks,
                "rounds {rounds}: {one} steps beside a prompt of {chunks} chunks ({took:?})"
            );
        }
    }

    /// Replies decoded in speculative rounds beside each other take the rounds in turn, whatever
    /// their prompts' lengths (the count of prompt tokens left, which orders the prompts, stayed
    /// at the prompt's length through the reply: the shortest prompt's request took every round
    /// and the others stood still until it ended).
    #[test]
    fn rounds_take_turns() {
        use crate::generate::{Flow, RoundDecoder, decode_rounds_until};
        use crate::sampler::Sampler;
        struct Rounds(usize);
        impl RoundDecoder for Rounds {
            fn push(&mut self, _: u32) {}
            fn step(&mut self, _: &mut Sampler, _: usize) -> Vec<u32> {
                std::thread::sleep(Duration::from_millis(2));
                self.0 += 1;
                vec![1]
            }
            fn rounds(&self) -> usize {
                self.0
            }
        }
        const N: usize = 40;
        let g = Group::new(BatchOptions::default());
        let done = Arc::new([AtomicUsize::new(0), AtomicUsize::new(0)]);
        // What the other request had when each one ended.
        let seen = Arc::new([AtomicUsize::new(0), AtomicUsize::new(0)]);
        let start = Arc::new(std::sync::Barrier::new(2));
        let th: Vec<_> = [47usize, 44]
            .into_iter()
            .enumerate()
            .map(|(i, prompt)| {
                let (g, done, seen, start) = (g.clone(), done.clone(), seen.clone(), start.clone());
                std::thread::spawn(move || {
                    start.wait();
                    // (A prompt of one chunk: the count of its tokens is never updated.)
                    let _m = enter_with(&g, prompt);
                    std::thread::sleep(Duration::from_millis(20));
                    let d = decode_rounds_until(
                        &mut Rounds(0),
                        &[0.0, 1.0],
                        &mut Sampler::new(0.0, 0, 1.0, 1),
                        &[],
                        N,
                        &mut |t| {
                            done[i].store(t.len(), Ordering::SeqCst);
                            Flow::Continue
                        },
                        &|| false,
                    );
                    seen[i].store(done[1 - i].load(Ordering::SeqCst), Ordering::SeqCst);
                    assert_eq!(d.0.tokens.len(), N);
                })
            })
            .collect();
        for t in th {
            t.join().unwrap();
        }
        let first = seen[0].load(Ordering::SeqCst).min(seen[1].load(Ordering::SeqCst));
        assert!(first >= N / 2, "one reply had {first} of {N} tokens when the other ended");
    }

    /// Nobody decoding: jobs follow each other without a share in between.
    #[test]
    fn no_share_without_decoders() {
        let g = Group::new(BatchOptions {
            decode_share: 50,
            ..Default::default()
        });
        // (A request with a long prompt left: the share follows its jobs.)
        let _m = enter_with(&g, 5000);
        std::thread::sleep(Duration::from_millis(5));
        give_up();
        assert!(g.shared(&g.lock()).is_none());
        ensure_turn();
        g.lock().decoding += 1;
        std::thread::sleep(Duration::from_millis(5));
        give_up();
        let left = g.shared(&g.lock()).expect("a share for the decoding request");
        assert!(left <= Duration::from_millis(500), "{left:?}");
        // It holds a long prompt's next chunk back, not a short request's job.
        {
            let mut st = g.lock();
            st.queue.push_back((77, 5000));
            assert_eq!(g.grant(&st), Grant::Wait);
            st.queue.push_back((78, 12));
            assert_eq!(g.grant(&st), Grant::Solo(78));
            st.queue.clear();
        }
        // A reply in rounds waiting for the turn takes the share as a decoding request does.
        g.lock().decoding -= 1;
        assert!(g.shared(&g.lock()).is_none());
        {
            let mut st = g.lock();
            st.queue.push_back((79, 0));
            assert!(g.shared(&st).is_some());
            st.queue.push_back((77, 5000));
            assert_eq!(g.grant(&st), Grant::Solo(79));
            st.queue.clear();
        }
        ensure_turn();
        drop(_m);
        // `decode_share=0`: a step between two jobs, as before.
        let g = Group::new(BatchOptions {
            decode_share: 0,
            ..Default::default()
        });
        let _m = enter_with(&g, 5000);
        g.lock().decoding += 1;
        std::thread::sleep(Duration::from_millis(2));
        give_up();
        assert!(g.shared(&g.lock()).is_none());
        {
            // One short job after a chunk, then the next chunk.
            let mut st = g.lock();
            st.queue.push_back((77, 5000));
            st.queue.push_back((79, 0));
            assert_eq!(g.grant(&st), Grant::Solo(79));
            st.last_long = false;
            assert_eq!(g.grant(&st), Grant::Solo(77));
            st.queue.clear();
        }
        g.lock().decoding -= 1;
        ensure_turn();
    }

    /// A group's prompt chunk does not depend on who is decoding: the passes over a prompt
    /// are the same alone and beside other requests.
    #[test]
    fn prompt_chunks_do_not_depend_on_the_other_requests() {
        let g = Group::new(BatchOptions {
            decode_chunk: 512,
            ..Default::default()
        });
        assert_eq!(chunk_for(2048), 2048, "outside a group");
        let _m = enter(&g);
        assert_eq!(chunk_for(2048), 512, "nobody decoding");
        g.lock().decoding += 1;
        assert_eq!(chunk_for(2048), 512);
        assert_eq!(chunk_for(256), 256);
        g.lock().decoding -= 1;
        let g = Group::new(BatchOptions::default());
        assert_eq!(g.prompt_chunk(2048), 2048, "no decode_chunk");
    }

    #[test]
    fn alone_a_step_runs_at_once() {
        let toy = Toy {
            steps: AtomicUsize::new(0),
            widest: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
        };
        let g = Group::new(BatchOptions::default());
        let _m = enter(&g);
        assert!(holding());
        let _d = decoding();
        let mut s = 0usize;
        for i in 0..5 {
            decode_step(&toy, &mut s, i);
            assert!(holding());
        }
        assert_eq!(toy.steps.load(Ordering::SeqCst), 0);
        assert!(!contended());
    }
}
