//! [`EnginePool`]: several conversations of one loaded model at the same time, each in its own
//! session (its own caches) over the same weights, scheduled together by a [`crate::batch::Group`]
//! (prompt chunks interleaved with the others' decoding, plain decode steps batched).

use super::*;
use crate::batch::{BatchOptions, Group};
use std::sync::atomic::AtomicU64;
use std::sync::{Condvar, Mutex, MutexGuard};

impl Engine {
    /// Another session of the loaded model for a conversation of its own: the same weights,
    /// plans, draft and settings (sampling, chat config, prompt cache directory), and empty
    /// caches. Either session may outlive the other, including when streaming weights.
    /// It shares this engine's [`crate::batch::Group`] (if any), so their requests can
    /// run at the same time. Engines with interventions or a token hook, Core ML models and the
    /// families with a single conversation per load (Unlimited-OCR) cannot fork. A pool
    /// with named adapters must run all sessions through its adapter gate. Detach those
    /// adapters before forking an independent session.
    pub fn fork(&self) -> Result<Engine> {
        if self._arena.pooled_adapters.load(Ordering::Acquire) {
            bail!("cannot fork a session while the pool has named adapters");
        }
        if self.iv.spec.is_some() || self.token_hook.is_some() {
            bail!("an engine with interventions or a token hook cannot fork");
        }
        let lm = self.lm.fork().context("this model runs one conversation per load")?;
        // Share the immutable directory index, including its token lists.
        // A write or refresh detaches without locking other sessions' I/O.
        let pcache = self.pcache.clone();
        Ok(Engine {
            lm,
            tok: self.tok.clone(),
            fmt: self.fmt,
            stop: self.stop.clone(),
            sampler: sampler_for(&self.sampling),
            sampling: self.sampling,
            config: self.config.clone(),
            info: self.info.clone(),
            files: self.files,
            mmproj: self.mmproj.clone(),
            prefill_chunk: self.prefill_chunk,
            max_context: self.max_context,
            memory_limit: self.memory_limit,
            draft_tokens: self.draft_tokens,
            draft_fixed: self.draft_fixed,
            turns: 0,
            unfed: None,
            chat_ids: None,
            session: Default::default(),
            thought: false,
            reminded: false,
            dates: self.dates.clone(),
            clock: self.clock.clone(),
            conversation_time: None,
            cancel: Arc::new(AtomicBool::new(false)),
            stats: Stats::default(),
            // All sessions use the same calibrated head. Engine::decide
            // switches the optional decision adapter under the run lock.
            decision: self.decision.clone(),
            iv: IvState {
                cache_dir: self.iv.cache_dir.clone(),
                ..Default::default()
            },
            lookup: reset_lookup(self.lookup.clone()),
            history: Vec::new(),
            history_media: Vec::new(),
            constrain: self.constrain.fork(),
            token_hook: None,
            pcache,
            pcache_min: self.pcache_min,
            pcache_pending: false,
            device_on: !crate::gpu::distrusted(),
            checkpoints: self.checkpoints,
            exact_reuse: self.exact_reuse,
            cut_min: self.cut_min,
            media_texts: Default::default(),
            passes: Vec::new(),
            pass_keys: Vec::new(),
            #[cfg(test)]
            cut_renders: 0,
            omni_voice: None,
            fingerprint: self.fingerprint.clone(),
            fingerprint_source: self.fingerprint_source.clone(),
            loras: self.loras.clone(),
            adapter_tag: self.adapter_tag.clone(),
            group: self.group.clone(),
            _arena: self._arena.clone(),
        })
    }

    /// The scheduler this engine shares with its forks ([`EnginePool`]).
    pub fn group(&self) -> Option<&Arc<Group>> {
        self.group.as_ref()
    }

    /// Bytes of memory the conversation's caches hold (the KV caches on the host and their device
    /// copies, recurrent states, checkpoints); None for the families that do not tell.
    pub fn cache_bytes(&self) -> Option<u64> {
        self.lm.cache_bytes().map(|b| b as u64)
    }

    /// Puts the conversation's state on the model's device now, where sessions have buffers of
    /// their own in a device's memory (Inkling-2 on CUDA): `Some(true)` when it is there,
    /// `Some(false)` when the device has no room for it, None for the families and devices
    /// that keep nothing to reserve. In a turn of the model's group ([`crate::batch::enter`]).
    pub fn claim_device(&mut self) -> Option<bool> {
        self.claim_device_for(crate::inkling::CLAIM_ROOM, true)
    }

    /// [`Engine::claim_device`] for a request whose reply may take `room` tokens (its
    /// `max_tokens`), on a conversation this session holds the start of (`keeps`) or one it
    /// starts over for: the place is given where the device holds the session grown by them,
    /// beside what the other running requests' sessions were promised, so that a reply does
    /// not find the device full half-way and finish on the CPU. [`Engine::settle_device`]
    /// ends the promise when the request is done.
    pub fn claim_device_for(&mut self, room: usize, keeps: bool) -> Option<bool> {
        self.lm.claim_device(room, keeps)
    }

    /// The request [`Engine::claim_device_for`] took a place for is done: the room promised
    /// to it and not taken is the other requests' again (the session keeps what it holds).
    pub fn settle_device(&mut self) {
        self.lm.settle_device()
    }

    /// Whether the conversation's state is in a device's own memory now
    /// ([`Engine::claim_device`]).
    pub fn on_device(&self) -> bool {
        self.lm.on_device()
    }

    /// Whether [`Engine::claim_device`] may have anything to do: this conversation's state is
    /// not on a device and the model's sessions have buffers in a device's own memory (or its
    /// device is still to be set up, which the claim does).
    pub fn claims_device(&self) -> bool {
        self.lm.claims_device()
    }

    /// Whether the model's sessions have buffers of their own in a device's memory, where a
    /// request takes a place ([`Engine::claim_device_for`]): this conversation's state is
    /// there or may go there.
    pub fn places_device(&self) -> bool {
        self.lm.places_device()
    }

    /// Whether the plans this model decodes with on a device have room there, one state for
    /// each set of plans it keeps (the model's, its drafter's): shared by the model's
    /// sessions, and read without the engine ([`crate::gpu::decode::PlanRoom::note`]: what a
    /// server tells with the model). Empty for the families without such plans.
    pub fn plan_rooms(&self) -> Vec<Arc<crate::gpu::decode::PlanRoom>> {
        self.lm.plan_rooms()
    }

    /// Moves the conversation's state from such a device to the host, where it is kept: its
    /// next pass copies it to the device again. True when it held any.
    pub fn release_device(&mut self) -> bool {
        self.lm.release_device()
    }

    /// Frees the copy of the conversation's KV caches in a device's own memory, where a
    /// session has one beside the host's caches (Qwen and Gemma on a discrete CUDA card): the
    /// conversation is kept, and its next step copies the caches to the device again. True
    /// when it held one. What an idle session of an [`EnginePool`] gives when a step of
    /// another finds the device full.
    pub fn release_kv_copy(&mut self) -> bool {
        self.lm.release_kv_copy()
    }

    /// Lets go of the conversation's caches (as [`Engine::reset`]) to free their memory, after
    /// storing the conversation in the prompt cache ([`EngineOptions::prompt_cache`]) when one
    /// is set and it is not there yet, so that the next request continuing it restores it from
    /// there instead of reading it again. Returns the bytes the caches held (0 when they were
    /// empty, or not measured).
    pub fn evict_cache(&mut self) -> Result<u64> {
        if self.context_len() == 0 {
            return Ok(0);
        }
        let bytes = self.cache_bytes().unwrap_or(0);
        let stored = if self.pcache.is_some() && self.lm.snapshots() {
            self.pcache_pending = false;
            let _run = run_lock();
            self.store_snapshot()
        } else {
            Ok(false)
        };
        self.reset();
        stored.map(|_| bytes)
    }
}

/// The clock of the sessions' last uses, shared by every pool so that the least recently used
/// session of several models can be told ([`EnginePool::idle_caches`]).
static CLOCK: AtomicU64 = AtomicU64::new(0);

/// The default memory budget of the sessions' caches ([`EnginePool::set_cache_budget`], the
/// server's `session_cache_gb`): a quarter of the machine's memory, at least 2 GB (None when it
/// is not known).
pub fn default_cache_budget() -> Option<u64> {
    crate::platform::total_memory().map(|m| (m / 4).max(2_000_000_000))
}

/// One session of an [`EnginePool`].
struct Slot {
    engine: Mutex<Engine>,
    /// The messages of the last conversation it ran (what the next request is matched against).
    last: Mutex<Vec<Message>>,
    /// Clock ([`CLOCK`]) of the last use.
    used: AtomicU64,
    /// [`Engine::cache_bytes`] when it was last released (0: empty or not measured).
    bytes: AtomicU64,
    /// The adapter of the last conversation it ran ([`EnginePool::acquire_with`]; empty: none).
    adapter: Mutex<String>,
    /// A request holds `engine` (a [`PoolGuard`]): set and cleared under the lock. Whoever
    /// else holds it only looks at the session or tidies it (the idle caches measured, a
    /// pending snapshot written, an arrival comparing the sessions) and lets go by itself.
    running: AtomicBool,
    /// An arriving request holds `engine` and is finding it a place on the device
    /// ([`EnginePool::take`]): not yet a request that runs.
    claiming: AtomicBool,
}

impl Slot {
    /// The session unless a request runs on it. A holder that is not a request is waited for:
    /// were it taken for one, a snapshot due would stay unwritten and the next turn of the
    /// conversation would go to another session, whose cache has none of it, whenever the two
    /// meet (a response's upkeep starts as its client reads it, so they do).
    fn idle(&self) -> Option<MutexGuard<'_, Engine>> {
        loop {
            match self.engine.try_lock() {
                Ok(g) => return Some(g),
                Err(std::sync::TryLockError::Poisoned(p)) => return Some(p.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) if self.running.load(Ordering::Acquire) => return None,
                // (Not a request, or one that took the lock this instant and says so next.)
                Err(std::sync::TryLockError::WouldBlock) => std::thread::sleep(std::time::Duration::from_micros(200)),
            }
        }
    }
}

/// An adapter attached to a pool's model while it is loaded ([`EnginePool::attach_adapter`]).
#[derive(Clone, Debug)]
pub struct PoolAdapter {
    /// The name requests select it by ([`EnginePool::acquire_with`]).
    pub name: String,
    /// The caller's mark of the file's state when it was attached (its modification time, say).
    pub version: String,
    /// The adapter as loaded: path, format, rank, alpha, strength, updates, bytes.
    pub info: crate::lora::Attached,
    switch: crate::lora::Switched,
}

impl PoolAdapter {
    /// What sessions and the prompt cache tell this adapter's conversations apart by
    /// ([`Engine::set_adapter_tag`]).
    fn tag(&self) -> String {
        format!(
            "{:?}|{:?}|{}|{:016x}",
            self.info.path, self.version, self.info.strength, self.info.snapshot_id
        )
    }
}

/// Which adapter the requests running now use: all the same one (or none), since the switches
/// are the model's. A request for another waits for those to end; the requests arriving after
/// it wait behind it.
#[derive(Default)]
struct Gate {
    /// The adapter switched on (None: none). [`EXCLUSIVE`] while the adapters change.
    mode: Option<String>,
    running: usize,
    /// Tickets in arrival order, including requests for the same adapter.
    waiters: std::collections::VecDeque<u64>,
    next: u64,
    /// Changes whenever a session becomes available, even during a wait callback.
    released: u64,
}

/// [`Gate::mode`] while the set of adapters changes (no adapter has this name).
const EXCLUSIVE: &str = "\0exclusive";

/// Up to [`EnginePool::len`] conversations of one model at a time: engines sharing the weights
/// ([`Engine::fork`]) and a [`crate::batch::Group`]. A request takes the idle session whose last
/// conversation shares the longest beginning with its own ([`EnginePool::acquire`]), so that each
/// client's conversation keeps its cache; when all are busy it waits for one.
pub struct EnginePool {
    slots: Arc<Vec<Slot>>,
    tok: Arc<Tokenizer>,
    fmt: &'static (dyn crate::chat::ChatFormat + Sync),
    /// Shared with the sessions so a prompt can be counted while they are busy.
    dates: Arc<Mutex<conversation::ConversationDates>>,
    /// The model's folder and where its vision tower comes from
    /// ([`EnginePool::media_placeholders`]).
    media: (std::path::PathBuf, crate::pixtral::Mmproj),
    group: Arc<Group>,
    /// [`EnginePool::set_cache_budget`] (`u64::MAX`: none).
    budget: AtomicU64,
    /// The adapters attached since the load, by name.
    adapters: Mutex<Vec<PoolAdapter>>,
    gate: Arc<(Mutex<Gate>, Condvar)>,
    /// Held while an arrival claims its session's place on the device.
    claims: Mutex<()>,
}

/// An idle session's cache ([`EnginePool::idle_caches`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct IdleCache {
    /// The session ([`PoolGuard::index`]).
    pub index: usize,
    /// When it was last used (a clock shared by all pools: lower is older).
    pub used: u64,
    /// Bytes its caches hold ([`Engine::cache_bytes`]; 0 when not measured).
    pub bytes: u64,
    /// Tokens of its conversation.
    pub tokens: usize,
}

/// A request waiting at the adapter gate (ticket) or admitted (no ticket). Both must
/// leave even if a user callback unwinds.
struct Admission<'a> {
    pool: &'a EnginePool,
    ticket: Option<u64>,
    /// A failed acquisition leaves the gate without freeing any slot.
    released: bool,
}

impl Drop for Admission<'_> {
    fn drop(&mut self) {
        let mut g = lock(&self.pool.gate.0);
        if let Some(ticket) = self.ticket {
            g.waiters.retain(|&t| t != ticket);
        } else {
            g.running -= 1;
            if self.released {
                g.released = g.released.wrapping_add(1);
            }
        }
        if self.released || g.running == 0 || self.ticket.is_some() {
            self.pool.gate.1.notify_all();
        }
        drop(g);
        if self.released
            && let Some(budget) = self.pool.cache_budget()
        {
            self.pool.trim_caches(budget, true);
        }
    }
}

/// A session of an [`EnginePool`] in use (released on drop).
pub struct PoolGuard<'a> {
    index: usize,
    engine: MutexGuard<'a, Engine>,
    // Field order matters. Unlock the engine before waking the next request.
    admission: Admission<'a>,
    /// The adapter its request runs with.
    adapter: Option<PoolAdapter>,
}

impl std::ops::Deref for PoolGuard<'_> {
    type Target = Engine;
    fn deref(&self) -> &Engine {
        &self.engine
    }
}

impl std::ops::DerefMut for PoolGuard<'_> {
    fn deref_mut(&mut self) -> &mut Engine {
        &mut self.engine
    }
}

impl PoolGuard<'_> {
    /// Which session of the pool this is.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Records the conversation the session now holds (matched against the next requests).
    pub fn remember(&self, messages: &[Message]) {
        *self.admission.pool.slots[self.index].last.lock().unwrap_or_else(|p| p.into_inner()) = messages.to_vec();
    }

    /// The adapter switched on while this session is held ([`EnginePool::acquire_with`]; None:
    /// none, also when the one asked for was not attached).
    pub fn adapter(&self) -> Option<&PoolAdapter> {
        self.adapter.as_ref()
    }
}

impl Drop for PoolGuard<'_> {
    fn drop(&mut self) {
        // A request that ends in a panic (a pass the device failed part of the way with no
        // state to go back to, [`crate::gpu::pass_lost`]; any other) leaves a session nobody
        // can vouch for: the conversation starts over, and the next request reads its prompt
        // again rather than go on from it.
        if std::thread::panicking() {
            self.engine.reset();
        }
        let s = &self.admission.pool.slots[self.index];
        s.used.store(CLOCK.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        s.bytes.store(self.engine.cache_bytes().unwrap_or(0), Ordering::Relaxed);
        // (The room on the device this request was promised and did not take.)
        self.engine.settle_device();
        // (Still under the lock, which the guard's fields let go of after this.)
        s.running.store(false, Ordering::Release);
        // A client disconnecting late can still hold its cancellation handle. A later
        // request reusing this session must have a private stop flag.
        if Arc::get_mut(&mut self.engine.cancel).is_none() {
            self.engine.cancel = Arc::new(AtomicBool::new(false));
        }
        self.admission.released = true;
        *lock(&s.adapter) = self.engine.adapter_tag().to_string();
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// The common start of two differing messages that counts in [`shared`] (bytes): below it, the
/// conversations only share a few words ("Request 1" / "Request 2"), a session holding the
/// other one is worth more kept than reused (its own client may continue it), and a new
/// conversation takes an empty or the least recently used session instead.
const MIN_PARTIAL: usize = 256;

/// Whether two sets of attachments are the same: equal, or of the same content under other
/// paths ([`Attachments::identity`]: a server's temporary files).
fn same_media(a: &Attachments, b: &Attachments) -> bool {
    a == b
        || (a.identity.is_some()
            && a.identity == b.identity
            && a.video == b.video
            && a.max_soft_tokens == b.max_soft_tokens
            && a.pan_and_scan == b.pan_and_scan)
}

/// How much of `new`'s beginning `old` has: the length of the leading messages they share and of
/// the common start of the first that differs if at least [`MIN_PARTIAL`] (bytes of content).
fn shared(old: &[Message], new: &[Message]) -> usize {
    let mut n = 0;
    for (a, b) in old.iter().zip(new) {
        // Two paths can refer to the same attachment. Differences in
        // reasoning or tool-result order can change the rendered prefix.
        if a.role != b.role || a.task != b.task || a.call != b.call || a.reasoning != b.reasoning || !same_media(&a.media, &b.media) {
            break;
        }
        if a.content == b.content && a.parts == b.parts && a.tool_calls == b.tool_calls && a.name == b.name {
            n += a.content.len() + 1;
            continue;
        }
        if a.content.len().min(b.content.len()) >= MIN_PARTIAL {
            let c = crate::snapshot::common_prefix(a.content.as_bytes(), b.content.as_bytes());
            if c >= MIN_PARTIAL {
                n += c;
            }
        }
        break;
    }
    n
}

/// The least recently used session that nothing holds and whose state is in a device's own
/// memory moves it to the host ([`Engine::release_device`]; `keep`: not that one). False when
/// there is none. A session a request runs on is held, and so is the caller's.
fn release_idle(slots: &[Slot], keep: Option<usize>) -> bool {
    let mut order: Vec<(u64, usize)> = slots
        .iter()
        .enumerate()
        .filter(|&(i, _)| Some(i) != keep)
        .map(|(i, s)| (s.used.load(Ordering::Relaxed), i))
        .collect();
    order.sort_unstable();
    order.into_iter().any(|(_, i)| {
        let s = &slots[i];
        let Ok(mut e) = s.engine.try_lock() else { return false };
        let held = e.release_device();
        if held {
            s.bytes.store(e.cache_bytes().unwrap_or(0), Ordering::Relaxed);
        }
        held
    })
}

/// The sessions no request runs on, each with the clock of its last use ([`CLOCK`], every
/// pool's): what a step of any model short of device memory chooses from
/// ([`crate::gpu::decode::add_idle_hook`]).
fn idle_sessions(slots: &[Slot]) -> Vec<(u64, usize)> {
    slots
        .iter()
        .enumerate()
        .filter(|(_, s)| !s.running.load(Ordering::Acquire))
        .map(|(i, s)| (s.used.load(Ordering::Relaxed), i))
        .collect()
}

/// [`release_idle`] for one idle session, asked by a step of any model: the copy of its KV
/// caches in a device's own memory is freed ([`Engine::release_kv_copy`]; nothing of the
/// device is used for it but its memory), or, when the asking thread holds its model's turn
/// (the device's work is one request's at a time), its state there moves to the host
/// ([`Engine::release_device`]). True when it held any.
fn release_idle_session(slots: &[Slot], i: usize) -> bool {
    let s = &slots[i];
    // (Not a session a request runs on, nor the caller's own: both are held.)
    if s.running.load(Ordering::Acquire) {
        return false;
    }
    let Ok(mut e) = s.engine.try_lock() else { return false };
    if e.release_kv_copy() {
        return true;
    }
    let held = crate::batch::holding() && e.release_device();
    if held {
        s.bytes.store(e.cache_bytes().unwrap_or(0), Ordering::Relaxed);
    }
    held
}

impl EnginePool {
    /// A pool of `slots` sessions: `engine` and `slots - 1` forks of it ([`Engine::fork`]; fewer
    /// when the engine cannot fork, which [`EnginePool::len`] tells), their requests scheduled with
    /// `opts`.
    pub fn new(mut engine: Engine, slots: usize, opts: BatchOptions) -> Self {
        let group = Group::new(opts);
        engine.group = Some(group.clone());
        let mut engines = vec![engine];
        for _ in 1..slots.max(1) {
            match engines[0].fork() {
                Ok(e) => engines.push(e),
                Err(e) => {
                    eprintln!("[one conversation at a time: {e:#}]");
                    break;
                }
            }
        }
        let (tok, fmt) = (engines[0].tok.clone(), engines[0].chat_format());
        let dates = engines[0].dates.clone();
        let media = (engines[0].info.path.clone(), engines[0].mmproj.clone());
        let slots: Arc<Vec<Slot>> = Arc::new(
            engines
                .into_iter()
                .map(|e| Slot {
                    engine: Mutex::new(e),
                    last: Mutex::new(Vec::new()),
                    used: AtomicU64::new(0),
                    bytes: AtomicU64::new(0),
                    adapter: Mutex::new(String::new()),
                    running: AtomicBool::new(false),
                    claiming: AtomicBool::new(false),
                })
                .collect(),
        );
        // A pass short of device memory for its session (a long prompt growing its caches)
        // has an idle session's state moved to the host ([`release_idle`]).
        let idle = Arc::downgrade(&slots);
        lock(&slots[0].engine)
            .lm
            .set_room_hook(Box::new(move || idle.upgrade().is_some_and(|s| release_idle(&s, None))));
        // Where a reply gives its place on the device to a request that waits for a session
        // ([`crate::inkling::set_place_rotate`]), the requests waiting here ask again at once.
        let gate = Arc::new((Mutex::new(Gate::default()), Condvar::new()));
        let woken = Arc::downgrade(&gate);
        lock(&slots[0].engine).lm.set_place_waker(Box::new(move || {
            if let Some(g) = woken.upgrade() {
                let mut gate = lock(&g.0);
                gate.released = gate.released.wrapping_add(1);
                drop(gate);
                g.1.notify_all();
            }
        }));
        // And a step short of device memory for the copy of its session's KV caches (Qwen
        // and Gemma on CUDA), or for a decode plan, has an idle session's copy
        // freed: the least recently used of every pool's, since the card is every model's.
        let (idle, free) = (Arc::downgrade(&slots), Arc::downgrade(&slots));
        crate::gpu::decode::add_idle_hook(crate::gpu::decode::IdleHook {
            idle: Box::new(move || idle.upgrade().map(|s| idle_sessions(&s))),
            free: Box::new(move |i| free.upgrade().is_some_and(|s| release_idle_session(&s, i))),
        });
        Self {
            tok,
            fmt,
            dates,
            media,
            slots,
            group,
            budget: AtomicU64::new(u64::MAX),
            adapters: Mutex::new(Vec::new()),
            gate,
            claims: Mutex::new(()),
        }
    }

    /// Admit requests in order, allowing a run of requests for the same adapter to
    /// proceed together. No caller code may run under the gate lock.
    fn enter(&self, want: Option<&str>, mut wait: Option<(std::time::Duration, &mut dyn FnMut() -> bool)>) -> Option<Admission<'_>> {
        // Drop the gate lock first if an early return drops a queued admission.
        let mut queued: Option<Admission<'_>> = None;
        let mut last_poll = None;
        let mut g = lock(&self.gate.0);
        loop {
            let first = g.waiters.front().copied() == queued.as_ref().and_then(|a| a.ticket);
            if first && (g.running == 0 || (want != Some(EXCLUSIVE) && g.mode.as_deref() == want)) {
                break;
            }
            let (every, more) = wait.as_mut()?;
            if queued.is_none() {
                let ticket = g.next;
                g.next = g.next.wrapping_add(1);
                g.waiters.push_back(ticket);
                queued = Some(Admission {
                    pool: self,
                    ticket: Some(ticket),
                    released: false,
                });
            }
            // Unrelated releases also wake the gate. Never postpone a cancellation
            // check indefinitely when other workers keep notifying it.
            let since_poll = last_poll.get_or_insert_with(Instant::now);
            let remaining = every.saturating_sub(since_poll.elapsed());
            let (guard, result) = self.gate.1.wait_timeout(g, remaining).unwrap_or_else(|p| p.into_inner());
            g = guard;
            if result.timed_out() || since_poll.elapsed() >= *every {
                drop(g);
                if !more() {
                    return None;
                }
                last_poll = Some(Instant::now());
                g = lock(&self.gate.0);
            }
        }
        if g.running == 0 {
            for a in lock(&self.adapters).iter() {
                a.switch.set(Some(a.name.as_str()) == want);
            }
            g.mode = want.map(str::to_owned);
        }
        g.running += 1;
        if let Some(mut admission) = queued {
            g.waiters.pop_front();
            admission.ticket = None;
            // The next request can enter too if its mode matches.
            self.gate.1.notify_all();
            return Some(admission);
        }
        Some(Admission {
            pool: self,
            ticket: None,
            released: false,
        })
    }

    /// `f` on every session while no request runs (waiting for those in flight to end; the
    /// requests arriving meanwhile wait): where the model's adapters change.
    fn exclusive<R>(&self, f: impl FnOnce(&mut [MutexGuard<'_, Engine>]) -> R) -> Result<R> {
        let _admission = self
            .enter(Some(EXCLUSIVE), Some((std::time::Duration::from_secs(1), &mut || true)))
            .unwrap();
        let mut engines: Vec<MutexGuard<'_, Engine>> = self.slots.iter().map(|s| lock(&s.engine)).collect();
        // Engine::fork can precede construction of this pool, or a caller can fork an
        // idle session. Only mutate shared weights when every owner is locked here.
        let arena = &engines[0]._arena;
        if Arc::strong_count(arena) != engines.len() || engines.iter().any(|e| !Arc::ptr_eq(&e._arena, arena)) {
            bail!("cannot change named adapters while a session outside the pool shares the model");
        }
        let r = f(&mut engines);
        engines[0]
            ._arena
            .pooled_adapters
            .store(!lock(&self.adapters).is_empty(), Ordering::Release);
        for s in self.slots.iter() {
            lock(&s.last).clear();
            lock(&s.adapter).clear();
            s.bytes.store(0, Ordering::Relaxed);
        }
        Ok(r)
    }

    /// Attaches the LoRA adapter at `path` (a PEFT folder or a llama.cpp GGUF adapter, see
    /// [`crate::lora`]) to the loaded model as `name`, without reloading its weights: runtime
    /// updates of `strength`, switched off but for the requests that select it
    /// ([`EnginePool::acquire_with`]). `version` is the caller's mark of the file's state
    /// (`PoolAdapter::version`). An adapter of that name is replaced. Drop any forks
    /// outside the pool first, since every session must observe the adapter switches.
    ///
    /// Waits for the requests in flight to end (none sees the change); then every session
    /// starts again (their conversations are read again, or restored from the prompt cache) and
    /// the GPU plans are compiled again on their next use. For Inkling-2 models and for
    /// Qwen-path and Gemma models decoded without MTP or a DSpark draft, not streamed from disk
    /// (`Engine::change_adapters`); others return an error and stay as they were. When the
    /// adapter does not load or fit, the model computes what it did before, and an adapter it
    /// was to replace is gone.
    ///
    /// A replaced or detached adapter's updates leave the GPU plans and add nothing on the CPU,
    /// but stay in memory until the model is unloaded.
    pub fn attach_adapter(&self, name: &str, path: &std::path::Path, strength: f32, version: &str) -> Result<PoolAdapter> {
        if name.is_empty() || name == EXCLUSIVE {
            bail!("adapter name {name:?}");
        }
        self.exclusive(|engines| {
            self.retire(name);
            for e in engines.iter_mut() {
                if let Err(err) = e.flush_prompt_cache() {
                    eprintln!("[prompt cache: {err:#}]");
                }
            }
            // SAFETY: every session of the model is held here, and the others are rebound below.
            let r = unsafe { engines[0].change_adapters(Some((path, strength))) };
            for e in engines[1..].iter_mut() {
                e.rebind();
            }
            let switch = r?.context("no adapter attached")?;
            let a = PoolAdapter {
                name: name.to_string(),
                version: version.to_string(),
                info: switch.adapter.clone().managed(),
                switch,
            };
            lock(&self.adapters).push(a.clone());
            Ok(a)
        })?
    }

    /// Takes adapter `name` off the model ([`EnginePool::attach_adapter`] tells what that
    /// frees); false when there is none. Waits for the requests in flight, as attaching does.
    pub fn detach_adapter(&self, name: &str) -> bool {
        if !lock(&self.adapters).iter().any(|a| a.name == name) {
            return false;
        }
        self.exclusive(|engines| {
            if !self.retire(name) {
                return false;
            }
            for e in engines.iter_mut() {
                if let Err(err) = e.flush_prompt_cache() {
                    eprintln!("[prompt cache: {err:#}]");
                }
            }
            // SAFETY: as in `attach_adapter`.
            if let Err(err) = unsafe { engines[0].change_adapters(None) } {
                eprintln!("[detach adapter {name}: {err:#}]");
            }
            for e in engines[1..].iter_mut() {
                e.rebind();
            }
            true
        })
        .unwrap_or(false)
    }

    /// Removes adapter `name` from the list and retires its updates.
    fn retire(&self, name: &str) -> bool {
        let mut list = lock(&self.adapters);
        let Some(i) = list.iter().position(|a| a.name == name) else {
            return false;
        };
        list.remove(i).switch.retire();
        true
    }

    /// The adapters attached since the load ([`EnginePool::attach_adapter`]).
    pub fn adapters(&self) -> Vec<PoolAdapter> {
        lock(&self.adapters).clone()
    }

    /// Adapter `name`, when attached.
    pub fn adapter(&self, name: &str) -> Option<PoolAdapter> {
        lock(&self.adapters).iter().find(|a| a.name == name).cloned()
    }

    /// The memory the sessions' caches may hold together (None: no limit, the default for a
    /// pool): when a request ends and the sessions hold more, the least recently used idle ones
    /// let go of their caches ([`Engine::evict_cache`]: stored in the prompt cache first when one
    /// is set) until they fit, the session just released kept whatever its size. Sessions of
    /// families that do not measure their caches ([`Engine::cache_bytes`]) count for nothing.
    /// (The server sets none per pool: it bounds all its models' sessions together, see
    /// `ServerOptions::session_cache`.)
    pub fn set_cache_budget(&self, bytes: Option<u64>) {
        self.budget.store(bytes.unwrap_or(u64::MAX), Ordering::Relaxed);
        if let Some(b) = bytes {
            self.trim(b);
        }
    }

    /// [`EnginePool::set_cache_budget`].
    pub fn cache_budget(&self) -> Option<u64> {
        Some(self.budget.load(Ordering::Relaxed)).filter(|&b| b != u64::MAX)
    }

    /// Bytes the sessions' caches hold, as last measured (a busy session's: when it was last
    /// released).
    pub fn cache_bytes(&self) -> u64 {
        self.slots.iter().map(|s| s.bytes.load(Ordering::Relaxed)).sum()
    }

    /// The idle sessions holding a conversation, least recently used first (never waits).
    pub fn idle_caches(&self) -> Vec<IdleCache> {
        let mut v: Vec<IdleCache> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(index, s)| {
                let e = s.engine.try_lock().ok()?;
                let tokens = e.context_len();
                (tokens > 0).then(|| IdleCache {
                    index,
                    used: s.used.load(Ordering::Relaxed),
                    bytes: s.bytes.load(Ordering::Relaxed),
                    tokens,
                })
            })
            .collect();
        v.sort_by_key(|c| c.used);
        v
    }

    /// Lets idle session `index` go of its caches ([`Engine::evict_cache`]); None when it is
    /// busy (or does not exist). Returns the bytes freed.
    pub fn evict(&self, index: usize) -> Option<Result<u64>> {
        self.evict_if_unchanged(index, None)
    }

    fn evict_if_unchanged(&self, index: usize, used: Option<u64>) -> Option<Result<u64>> {
        let s = self.slots.get(index)?;
        let mut e = s.engine.try_lock().ok()?;
        if used.is_some_and(|t| t != s.used.load(Ordering::Relaxed)) {
            return None;
        }
        let r = e.evict_cache();
        s.bytes.store(e.cache_bytes().unwrap_or(0), Ordering::Relaxed);
        drop(e);
        self.notify_free();
        Some(r)
    }

    fn notify_free(&self) {
        let mut g = lock(&self.gate.0);
        g.released = g.released.wrapping_add(1);
        self.gate.1.notify_all();
    }

    /// Evicts the least recently used idle sessions' caches until the sessions hold at most
    /// `budget` bytes (or no idle one is left); returns the bytes freed.
    pub fn trim(&self, budget: u64) -> u64 {
        self.trim_caches(budget, false)
    }

    fn trim_caches(&self, budget: u64, keep_latest: bool) -> u64 {
        if self.cache_bytes() <= budget {
            return 0;
        }
        // Sort without borrowing engines. Two simultaneous releases used to hold
        // their own session while trimming, so neither could evict the other.
        let mut order: Vec<_> = self
            .slots
            .iter()
            .enumerate()
            .map(|(i, s)| (s.used.load(Ordering::Relaxed), i))
            .collect();
        order.sort_unstable();
        if keep_latest {
            order.pop();
        }
        let mut freed = 0;
        for (used, index) in order {
            if self.cache_bytes() <= budget {
                break;
            }
            if self.slots[index].bytes.load(Ordering::Relaxed) == 0 {
                continue;
            }
            match self.evict_if_unchanged(index, Some(used)) {
                Some(Ok(b)) => freed += b,
                Some(Err(e)) => eprintln!("[session cache: {e:#}]"),
                None => {}
            }
        }
        freed
    }

    /// The model's tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }

    /// The model's chat format ([`Engine::chat_format`]).
    pub fn chat_format(&self) -> &'static (dyn crate::chat::ChatFormat + Sync) {
        self.fmt
    }

    /// The start time kept for this continuation, in seconds since the Unix epoch.
    /// A first turn or an unknown conversation returns `None`. This lookup takes no
    /// session and records no new turn. Use it with [`crate::clock::prompt_dated`] when
    /// counting the tokens of a prompt with [`crate::engine::conversation_ids_with`].
    pub fn conversation_time(&self, system: &SystemPrompt, messages: &[Message]) -> Option<i64> {
        conversation::ConversationDates::lookup(&self.dates, system, messages)
    }

    pub(crate) fn counts_minicpmo_media(&self) -> bool {
        crate::minicpmo::is_model(&self.media.0)
    }

    /// The placeholders of a message's attachments as the engine writes them in the prompt,
    /// for the models whose soft tokens are counted without their encoder
    /// (DeepSeek V4.1 images and MiniCPM-o images, sampled frames and audio).
    /// Returns None for other models. No session is taken. For
    /// [`crate::engine::conversation_ids_with`].
    pub fn media_placeholders(&self, media: &Attachments) -> Result<Option<String>> {
        let mut req = crate::mm::MmRequest::new(&self.media.0, &media.images, &media.audios);
        req.videos = &media.videos;
        req.max_soft_tokens = media.max_soft_tokens;
        req.pan_and_scan = media.pan_and_scan;
        req.mmproj = self.media.1.clone();
        if self.counts_minicpmo_media() {
            req.video = media.video.clone();
            return crate::mm::minicpmo_placeholders(
                &req,
                #[cfg(feature = "oxideav")]
                media.frames(),
            )
            .map(Some);
        }
        crate::mm::deepseek41_placeholders(&req)
    }

    /// Sessions in the pool.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// The scheduler of the pool's sessions.
    pub fn group(&self) -> &Arc<Group> {
        &self.group
    }

    /// Sessions running a request now.
    pub fn busy(&self) -> usize {
        self.slots.iter().filter(|s| s.running.load(Ordering::Acquire)).count()
    }

    /// The idle session best for a conversation of `messages` (None: all are busy): the one whose
    /// last conversation shares the most of its beginning, else the least recently used.
    pub fn try_acquire(&self, messages: &[Message]) -> Option<PoolGuard<'_>> {
        let admission = self.enter(None, None)?;
        let (index, engine, adapter) = self.take(messages, None, None)?;
        Some(PoolGuard {
            index,
            engine,
            admission,
            adapter,
        })
    }

    /// The idle session best for `messages` run with `adapter`, the gate entered: the sessions
    /// whose last conversation ran with the same adapter first.
    ///
    /// `room`: the tokens the reply may take ([`EnginePool::acquire_for`]; None: the default
    /// of [`Engine::claim_device`]).
    fn take(
        &self,
        messages: &[Message],
        adapter: Option<&str>,
        room: Option<usize>,
    ) -> Option<(usize, MutexGuard<'_, Engine>, Option<PoolAdapter>)> {
        let adapter = adapter.and_then(|n| self.adapter(n));
        let tag = adapter.as_ref().map(PoolAdapter::tag).unwrap_or_default();
        // More shared first; among equals the least recently used.
        let mut order: Vec<(usize, u64, usize)> = self
            .slots
            .iter()
            .enumerate()
            .map(|(i, s)| {
                // (A session that ran another adapter starts over: it shares nothing.)
                let score = if *lock(&s.adapter) == tag {
                    1 + shared(&s.last.lock().unwrap_or_else(|p| p.into_inner()), messages)
                } else {
                    0
                };
                (score, s.used.load(Ordering::Relaxed), i)
            })
            .collect();
        order.sort_unstable_by_key(|&(score, used, i)| (std::cmp::Reverse(score), used, i));
        let (index, mut engine, keeps) = order.into_iter().find_map(|(score, _, i)| {
            let s = &self.slots[i];
            // A session holding part of this conversation is waited for while something
            // other than a request has it ([`Slot::idle`]); one that shares nothing is taken
            // if free now.
            let g = if score > 1 {
                s.idle()?
            } else {
                match s.engine.try_lock() {
                    Ok(g) => g,
                    Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
                    Err(std::sync::TryLockError::WouldBlock) => return None,
                }
            };
            s.running.store(true, Ordering::Release);
            // (A session that shares nothing with the conversation starts over.)
            Some((i, g, score > 1))
        })?;
        // A session whose state lives in a device's own memory takes its place there now
        // ([`Engine::claim_device`]). When the device has no room, the idle sessions' states
        // leave it for the host, the least recently used first; and when that is not enough
        // while other requests run, this one waits for one of them, as it does when every
        // session is busy. (Without that the session ran on the CPU, for good, and every step
        // batched with it went at its pace: 8 requests of Inkling-2 Mini on a 16 GB card, 2.5
        // tok/s each.) One arrival at a time, so that two of them do not wait for each other.
        // The device's work for it (buffers made, an idle session's copied down) is a job of
        // the model like a request's: in a turn of the group, which a reply decoding alone in
        // chained passes gives up when another request comes.
        // The place is one the session can grow in to the end of the reply (`room` tokens;
        // [`Engine::claim_device_for`]): sessions start small and grow, and eight replies of
        // 1500 tokens given places by what was free when they came outgrew a 16 GB card
        // together, the ones without memory finishing on the CPU at 9 tok/s with every step
        // batched with them. So a session already on the device asks too: its request's room
        // is promised or it waits like the others.
        let room = room.unwrap_or(crate::inkling::CLAIM_ROOM);
        if engine.places_device() {
            let slot = &self.slots[index];
            slot.claiming.store(true, Ordering::Release);
            let wait = {
                let _one = lock(&self.claims);
                let _turn = crate::batch::enter(&self.group);
                engine.claim_device_for(room, keeps) == Some(false)
                    && !self.make_room(index, &mut engine, room, keeps)
                    && self
                        .slots
                        .iter()
                        .any(|s| s.running.load(Ordering::Acquire) && !s.claiming.load(Ordering::Acquire))
            };
            if wait {
                // (Not its request's session after all.)
                engine.settle_device();
                slot.running.store(false, Ordering::Release);
            }
            slot.claiming.store(false, Ordering::Release);
            if wait {
                return None;
            }
            // (Places taken in turns: the other requests waiting for one ask again now, so
            // that the replies know whether to give theirs.)
            if crate::inkling::place_rotate() > 0 {
                let mut g = lock(&self.gate.0);
                g.released = g.released.wrapping_add(1);
                drop(g);
                self.gate.1.notify_all();
            }
        }
        if let Err(e) = engine.set_adapter_tag(&tag) {
            eprintln!("[prompt cache: {e:#}]");
        }
        Some((index, engine, adapter))
    }

    /// Idle sessions other than `keep` move their device state to the host
    /// ([`Engine::release_device`]), the least recently used first, until `engine`'s session
    /// has its place on the device ([`Engine::claim_device`]); false when it still has none.
    fn make_room(&self, keep: usize, engine: &mut Engine, room: usize, keeps: bool) -> bool {
        while release_idle(&self.slots, Some(keep)) {
            if engine.claim_device_for(room, keeps) != Some(false) {
                return true;
            }
        }
        false
    }

    /// [`EnginePool::try_acquire`], waiting for a session to be free; `wait` is called about
    /// every `every` while all are busy and stops the wait (None) when it returns false.
    pub fn acquire(&self, messages: &[Message], every: std::time::Duration, wait: &mut dyn FnMut() -> bool) -> Option<PoolGuard<'_>> {
        self.acquire_with(messages, None, every, wait)
    }

    /// [`EnginePool::acquire`] for a request run with adapter `adapter`
    /// ([`EnginePool::attach_adapter`]; None, or a name that is not attached: none, the base
    /// model): it is switched on for the request, and off for the requests without it. The
    /// switches are the model's, so the requests running at one time all use the same adapter (or
    /// none): a request for another one waits for them to end, and those arriving after it wait
    /// behind it. [`PoolGuard::adapter`] tells what the request got.
    pub fn acquire_with(
        &self,
        messages: &[Message],
        adapter: Option<&str>,
        every: std::time::Duration,
        wait: &mut dyn FnMut() -> bool,
    ) -> Option<PoolGuard<'_>> {
        self.acquire_for(messages, adapter, None, every, wait)
    }

    /// [`EnginePool::acquire_with`] for a request whose reply may take `room` tokens (its
    /// `max_tokens`; None: 4096): where the model's sessions have buffers of their own in a
    /// device's memory that grow with the conversation (Inkling-2 on CUDA), the request gets a
    /// session once the device holds it to the end of such a reply beside the running
    /// requests' ([`Engine::claim_device_for`]), and waits until then; a small `room` lets
    /// more requests run together. Elsewhere `room` changes nothing.
    pub fn acquire_for(
        &self,
        messages: &[Message],
        adapter: Option<&str>,
        room: Option<usize>,
        every: std::time::Duration,
        wait: &mut dyn FnMut() -> bool,
    ) -> Option<PoolGuard<'_>> {
        // (An adapter detached since counts as none from here on.)
        let adapter = adapter.filter(|n| self.adapter(n).is_some());
        let admission = self.enter(adapter, Some((every, &mut *wait)))?;
        loop {
            let released = lock(&self.gate.0).released;
            if let Some((index, engine, adapter)) = self.take(messages, adapter, room) {
                return Some(PoolGuard {
                    index,
                    engine,
                    admission,
                    adapter,
                });
            }
            if !wait() {
                return None;
            }
            let g = lock(&self.gate.0);
            if g.released == released {
                let _ = self.gate.1.wait_timeout(g, every).unwrap_or_else(|p| p.into_inner());
            }
        }
    }

    /// Session `i`, waiting for it.
    pub fn slot(&self, i: usize) -> PoolGuard<'_> {
        let admission = self.enter(None, Some((std::time::Duration::from_secs(1), &mut || true))).unwrap();
        let mut engine = self.slots[i].engine.lock().unwrap_or_else(|p| p.into_inner());
        self.slots[i].running.store(true, Ordering::Release);
        if let Err(e) = engine.set_adapter_tag("") {
            eprintln!("[prompt cache: {e:#}]");
        }
        PoolGuard {
            admission,
            index: i,
            engine,
            adapter: None,
        }
    }

    /// `f` on each idle session: never waits for a request, whose session is left out.
    pub fn each_idle<R>(&self, mut f: impl FnMut(&mut Engine) -> R) -> Vec<R> {
        self.slots
            .iter()
            .filter_map(|s| {
                let mut e = s.idle()?;
                let result = f(&mut e);
                drop(e);
                self.notify_free();
                Some(result)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quiet(_: &Delta) -> Flow {
        Flow::Continue
    }

    #[test]
    fn sessions_share_the_loaded_tokenizer() {
        let dir = crate::testdir::path("pool-tokenizer");
        crate::qwen::tiny::write_dense(&dir, false).unwrap();
        let mut opts = EngineOptions::default();
        opts.set("device", "cpu").unwrap();
        opts.prompt_cache = None;
        let engine = Engine::load(dir.to_str().unwrap(), &opts).unwrap();
        let mut fork = engine.fork().unwrap();
        let pool = EnginePool::new(engine, 3, BatchOptions::default());
        assert_eq!(pool.len(), 3);
        assert!(std::ptr::eq(fork.tokenizer(), pool.tokenizer()));
        let vocab = fork.token_vocab();
        for i in 0..pool.len() {
            let mut session = pool.slot(i);
            assert!(std::ptr::eq(session.tokenizer(), pool.tokenizer()));
            assert!(Arc::ptr_eq(&vocab, &session.token_vocab()));
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Over the budget, the least recently used idle session lets go of its cache, stored in the
    /// prompt cache: its conversation, when it comes back, is restored from there and gets the
    /// reply it would have got from the cache in memory.
    #[test]
    fn idle_sessions_over_the_budget_let_go_of_their_caches() {
        let dir = crate::testdir::path("pool-evict");
        let cache = dir.join("pc");
        crate::inkling::tiny::write_tiny(&dir, 3).unwrap();
        let mut plain = EngineOptions::default();
        plain.set("device", "cpu").unwrap();
        let mut o = plain.clone();
        o.set("prompt_cache", cache.to_str().unwrap()).unwrap();
        o.set("prompt_cache_min_tokens", "8").unwrap();
        let load = |o: &EngineOptions| {
            let mut e = Engine::load(dir.to_str().unwrap(), o).unwrap();
            e.config_mut().max_tokens = 6;
            e
        };
        let a = vec![
            Message::system("You answer briefly. ".repeat(6)),
            Message::user("Hello there, how are you?"),
        ];
        let b = vec![
            Message::system("Tell stories. ".repeat(8)),
            Message::user("A story about a lantern."),
        ];
        let pool = EnginePool::new(load(&o), 2, BatchOptions::default());
        assert_eq!(pool.len(), 2);
        pool.set_cache_budget(Some(0));
        let turn = |m: &[Message]| -> (usize, Reply) {
            let mut g = pool.try_acquire(m).unwrap();
            let r = g.chat(m, &mut quiet).unwrap();
            g.remember(m);
            (g.index(), r)
        };
        let (ia, ra) = turn(&a);
        assert!(pool.cache_bytes() > 0);
        // The other conversation on the other session: the first, now the least recently used
        // and idle, lets go of its cache (the one just released is kept).
        let (ib, _) = turn(&b);
        assert_ne!(ia, ib);
        let idle = pool.idle_caches();
        assert_eq!(idle.iter().map(|c| c.index).collect::<Vec<_>>(), vec![ib]);
        assert_eq!(pool.slot(ia).context_len(), 0);
        // The first conversation goes on: restored from the prompt cache, as it would have gone
        // on from memory.
        let mut a2 = a.clone();
        a2.push(Message::assistant(format!("{}.", ra.text)));
        a2.push(Message::user("And then?"));
        let (i2, r2) = turn(&a2);
        assert_eq!(i2, ia);
        assert!(r2.stats.restored_tokens > 0, "not restored");
        let mut e = load(&plain);
        e.chat(&a, &mut quiet).unwrap();
        let r = e.chat(&a2, &mut quiet).unwrap();
        assert_eq!(r.tokens, r2.tokens);
        // No budget: nothing is evicted.
        pool.set_cache_budget(None);
        turn(&b);
        assert_eq!(pool.idle_caches().len(), 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A session something other than a request holds for a moment (a pending snapshot being
    /// written, the upkeep measuring the idle caches) is not a busy one: the next turn of its
    /// conversation waits for it instead of starting over on a free session, and another pass
    /// over the idle sessions sees it. A session a request holds is left out without a wait.
    /// (A response's upkeep starts as the client reads the response, so the two meet: the
    /// server's tests lost their cache, or a snapshot, once in a few hundred requests.)
    #[test]
    fn a_session_held_without_a_request_is_waited_for() {
        let dir = crate::testdir::path("pool-tended");
        crate::qwen::tiny::write_dense(&dir, false).unwrap();
        let mut opts = EngineOptions::default();
        opts.set("device", "cpu").unwrap();
        opts.prompt_cache = None;
        let mut engine = Engine::load(dir.to_str().unwrap(), &opts).unwrap();
        engine.config_mut().max_tokens = 3;
        let pool = EnginePool::new(engine, 2, BatchOptions::default());
        assert_eq!(pool.len(), 2);
        let mut m = vec![Message::system("Be brief."), Message::user("Hello.")];
        let first = {
            let mut g = pool.try_acquire(&m).unwrap();
            let r = g.chat(&m, &mut quiet).unwrap();
            g.remember(&m);
            m.push(Message::assistant(r.text));
            m.push(Message::user("And then?"));
            g.index()
        };
        // Holds the conversation's session (the first one the pass comes to) for a while, as
        // the upkeep does, and tells when it has it.
        let tend = |pool: &EnginePool, held: &AtomicBool| {
            let mut n = 0;
            pool.each_idle(|_| {
                n += 1;
                if n == 1 {
                    held.store(true, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(200));
                }
            });
        };
        assert_eq!(first, 0);
        for request in [false, true] {
            let held = AtomicBool::new(false);
            std::thread::scope(|sc| {
                sc.spawn(|| tend(&pool, &held));
                while !held.load(Ordering::SeqCst) {
                    std::thread::yield_now();
                }
                if request {
                    // The conversation's next turn: on its session, with its cache.
                    let mut g = pool.try_acquire(&m).unwrap();
                    assert_eq!(g.index(), first);
                    assert_eq!(pool.busy(), 1);
                    // (Held by a request now: a pass leaves it out, and does not wait.)
                    assert_eq!(pool.each_idle(|_| ()).len(), 1);
                    let r = g.chat(&m, &mut quiet).unwrap();
                    assert!(r.stats.cached_tokens > 0, "{:?}", r.stats);
                } else {
                    // Another pass: both sessions.
                    assert_eq!(pool.each_idle(|_| ()).len(), 2);
                }
            });
        }
        assert_eq!(pool.busy(), 0);
        assert_eq!(pool.each_idle(|_| ()).len(), 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn cancelling_a_released_session_does_not_cancel_its_next_request() {
        let dir = crate::testdir::path("pool-stop");
        crate::qwen::tiny::write_dense(&dir, false).unwrap();
        let mut opts = EngineOptions::default();
        opts.set("device", "cpu").unwrap();
        let mut engine = Engine::load(dir.to_str().unwrap(), &opts).unwrap();
        engine.config_mut().max_tokens = 5;
        let pool = EnginePool::new(engine, 1, BatchOptions::default());
        let input = [Message::system("Be brief."), Message::user("Hello.")];
        let mut first = pool.slot(0);
        let old = first.cancel_handle();
        let turn = |e: &mut Engine, stop: &CancelHandle| {
            e.chat(&input, &mut |_| {
                stop.cancel();
                Flow::Continue
            })
            .unwrap()
        };
        assert_eq!(turn(&mut first, &old).finish, StopReason::Cancelled);
        drop(first);
        let mut next = pool.slot(0);
        let result = turn(&mut next, &old);
        assert_ne!(result.finish, StopReason::Cancelled);
        assert!(result.tokens.len() > 1);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A reply does not depend on what the model's other sessions do while its prompt is
    /// read: with a cap on the prompt chunks (`decode_chunk`) the passes over a prompt end
    /// where they end alone, and the reply's steps have the same bits, also while another
    /// request is decoding. (The cap held only then: beside a reply a prompt was read in
    /// chunks of 24 here, alone in chunks of 64, and a pass of fewer than 8 tokens runs on
    /// other kernels.)
    #[test]
    fn a_reply_does_not_depend_on_the_other_requests() {
        let dir = crate::testdir::path("pool-beside");
        crate::qwen::tiny::write_dense(&dir, false).unwrap();
        let mut opts = EngineOptions::default();
        opts.set("device", "cpu").unwrap();
        opts.set("prefill_chunk", "64").unwrap();
        opts.set("lookup", "0").unwrap();
        opts.prompt_cache = None;
        let pool = || {
            let mut engine = Engine::load(dir.to_str().unwrap(), &opts).unwrap();
            engine.config_mut().max_tokens = 10;
            engine.config_mut().logprobs = Some(64);
            let batch = BatchOptions {
                decode_chunk: 24,
                ..Default::default()
            };
            EnginePool::new(engine, 2, batch)
        };
        let steps = |r: &Reply| -> Vec<(u32, Vec<(u32, u32)>)> {
            r.tokens
                .iter()
                .zip(&r.logprobs)
                .map(|(&t, l)| (t, l.top.iter().map(|&(k, p)| (k, p.to_bits())).collect()))
                .collect()
        };
        for words in [9, 14, 20, 27, 33, 41] {
            let request = vec![
                Message::system("You answer briefly and in plain words. ".repeat(words)),
                Message::user("Name a famous library. ".repeat(words / 2)),
            ];
            let (alone, passes) = {
                let p = pool();
                let mut s = p.slot(0);
                let r = s.chat(&request, &mut quiet).unwrap();
                (steps(&r), s.passes.clone())
            };
            assert!(passes.len() > 2, "{passes:?}");
            let p = pool();
            p.group().count_decoding(true);
            let mut s = p.slot(1);
            let r = s.chat(&request, &mut quiet).unwrap();
            p.group().count_decoding(false);
            assert_eq!(s.passes, passes, "{words}: other passes beside a reply");
            assert!(steps(&r) == alone, "{words}: the reply beside another is not the reply alone");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Requests that come together read what their prompts start with once
    /// (`crate::prompt_share`), have their prompts' last tokens as rows of one step
    /// (`generate::prompt_row`), and each still gets the reply it gets alone, bit for bit.
    fn burst_matches_alone(dir: &std::path::Path, opts: &EngineOptions, share: u64) {
        let pool = |n: usize| {
            // Individual runs are the uncached reference. A burst can
            // publish to disk and to waiting sessions at the same cut.
            let mut opts = opts.clone();
            if n == 1 {
                opts.prompt_cache = None;
            }
            let mut engine = Engine::load(dir.to_str().unwrap(), &opts).unwrap();
            engine.config_mut().max_tokens = 8;
            engine.config_mut().logprobs = Some(64);
            let batch = BatchOptions {
                prompt_share: share,
                ..Default::default()
            };
            EnginePool::new(engine, n, batch)
        };
        let steps = |r: &Reply| -> Vec<(u32, Vec<(u32, u32)>)> {
            r.tokens
                .iter()
                .zip(&r.logprobs)
                .map(|(&t, l)| (t, l.top.iter().map(|&(k, p)| (k, p.to_bits())).collect()))
                .collect()
        };
        // A long prompt (over `batch::SHORT_PROMPT` tokens of these tokenizers, one a byte) whose
        // contexts stay under 512 positions. (Past that Inkling-2's attention on the CPU reads
        // the keys in slices, `attend_grouped`: as many as kept the cores busy until December
        // 2026, when the last bits of a step were those of the pool's thread count, which
        // other lib tests change while this one runs; as many as the keys ask for since,
        // `tests/thread_count_bits.rs`.)
        let system = "You answer briefly and in plain words. ".repeat(8);
        let users = [
            "Name a famous library.",
            "Name a famous library.",
            "Which river runs through Paris?",
            "What is a prime number? Say it in a few words.",
            "Name a tree.",
            "Count to three.",
        ];
        let requests: Vec<Vec<Message>> = users
            .iter()
            .map(|u| vec![Message::system(system.clone()), Message::user(*u)])
            .collect();
        let alone: Vec<_> = requests
            .iter()
            .map(|r| {
                let p = pool(1);
                let mut s = p.slot(0);
                steps(&s.chat(r, &mut quiet).unwrap())
            })
            .collect();
        let p = pool(requests.len());
        // (The model's turn is held until every request waits: the first one to read then
        // knows the others.)
        let held = crate::batch::enter(p.group());
        let got: Vec<_> = std::thread::scope(|sc| {
            let hs: Vec<_> = requests
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    let p = &p;
                    sc.spawn(move || {
                        let mut s = p.slot(i);
                        let r = s.chat(r, &mut quiet).unwrap();
                        (steps(&r), r.stats.restored_tokens)
                    })
                })
                .collect();
            let t0 = std::time::Instant::now();
            while p.group().members() < requests.len() + 1 && t0.elapsed().as_secs() < 60 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            if share > 0 {
                while p.group().share().waiting() < requests.len() && t0.elapsed().as_secs() < 60 {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
            }
            // The steps wait until every request's first row does: the first step then has
            // them all, whatever the machine's timing. (Left to run, a tiny model's reply of
            // 8 tokens can be over before the next prompt is read: on an M3 Ultra, 1 ms
            // inside the 23 ms the replies had after a prompt of 483 tokens, `decode_share`,
            // and no step had two rows.)
            let steps = p.group().hold_steps();
            drop(held);
            while p.group().rows_waiting() < requests.len() && t0.elapsed().as_secs() < 60 {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            assert_eq!(p.group().rows_waiting(), requests.len(), "the requests' first rows");
            drop(steps);
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (i, (g, a)) in got.iter().zip(&alone).enumerate() {
            assert!(g.0 == *a, "request {i}: the reply in a burst is not the reply alone");
        }
        let (kept, restored) = p.group().share().counts();
        let lent = got.iter().filter(|g| g.1 > 0).count();
        if share > 0 {
            // The head once, and the whole prompt of the two requests that are the same.
            assert_eq!((kept, restored, lent), (2, 5, 5), "what the requests read once");
        } else {
            assert_eq!((kept, restored, lent), (0, 0, 0));
        }
        assert_eq!(p.group().share().bytes(), 0, "a state outlived the requests that wait for it");
        let st = p.group().stats();
        assert_eq!(st.widest, requests.len() as u64, "the first step has every request's row: {st:?}");
    }

    #[test]
    fn a_burst_shares_its_prompts_and_matches_alone_qwen() {
        let dir = crate::testdir::path("pool-burst-qwen");
        crate::qwen::tiny::write_dense(&dir, false).unwrap();
        let mut opts = EngineOptions::default();
        opts.set("device", "cpu").unwrap();
        opts.set("lookup", "0").unwrap();
        opts.prompt_cache = None;
        burst_matches_alone(&dir, &opts, 1 << 30);
        burst_matches_alone(&dir, &opts, 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_burst_shares_its_prompts_and_matches_alone_inkling() {
        let dir = crate::testdir::path("pool-burst-inkling");
        crate::inkling::tiny::write_tiny(&dir, 3).unwrap();
        let mut opts = EngineOptions::default();
        opts.set("device", "cpu").unwrap();
        opts.set("lookup", "0").unwrap();
        opts.prompt_cache = None;
        burst_matches_alone(&dir, &opts, 1 << 30);
        // Inkling writes its recurrent state at prompt cuts immediately.
        // Every follower can see the new disk snapshots, but it should
        // take the shared state with equal or better coverage.
        opts.prompt_cache = Some(dir.join("snapshots"));
        opts.prompt_cache_min_tokens = Some(1);
        burst_matches_alone(&dir, &opts, 1 << 30);
        // The snapshots shared by the burst must remain usable from disk
        // once the last waiting session has released its reference.
        let mut e = Engine::load(dir.to_str().unwrap(), &opts).unwrap();
        e.config_mut().max_tokens = 2;
        let messages = [
            Message::system("You answer briefly and in plain words. ".repeat(8)),
            Message::user("Name a famous library."),
        ];
        let n = e.chat_prompt_ids(&messages).unwrap().len();
        let got = e.chat(&messages, &mut quiet).unwrap();
        assert_eq!(got.stats.restored_tokens, n - 1);
        drop(e);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn simultaneous_releases_trim_the_pool_and_preserve_the_newest_cache() {
        let dir = crate::testdir::path("pool-budget");
        crate::qwen::tiny::write_dense(&dir, false).unwrap();
        let mut opts = EngineOptions::default();
        opts.set("device", "cpu").unwrap();
        let mut engine = Engine::load(dir.to_str().unwrap(), &opts).unwrap();
        engine.config_mut().max_tokens = 3;
        let pool = EnginePool::new(engine, 2, BatchOptions::default());
        pool.set_cache_budget(Some(0));
        assert_eq!(pool.len(), 2);
        for _ in 0..4 {
            std::thread::scope(|scope| {
                // Both guards stay live until the other turn finishes. Bound the wait
                // even if a worker fails before sending its signal.
                let (tx0, rx0) = std::sync::mpsc::channel();
                let (tx1, rx1) = std::sync::mpsc::channel();
                for (index, (tx, rx)) in [(tx0, rx1), (tx1, rx0)].into_iter().enumerate() {
                    let pool = &pool;
                    scope.spawn(move || {
                        let mut session = pool.slot(index);
                        let input = [Message::system("Be brief."), Message::user(format!("Hello {index}"))];
                        let result = session.chat(&input, &mut quiet);
                        tx.send(()).unwrap();
                        rx.recv_timeout(std::time::Duration::from_secs(20)).unwrap();
                        drop(session);
                        result.unwrap();
                    });
                }
            });
            let idle = pool.idle_caches();
            assert_eq!(idle.len(), 1);
            assert_eq!(
                idle[0].used,
                pool.slots.iter().map(|s| s.used.load(Ordering::Relaxed)).max().unwrap()
            );
            assert!(pool.evict_if_unchanged(idle[0].index, Some(idle[0].used - 1)).is_none());
            assert_eq!(pool.cache_bytes(), idle[0].bytes);
        }
        assert!(pool.trim(0) > 0);
        assert!(pool.idle_caches().is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn runtime_lora_strength_requires_the_only_session() {
        let dir = crate::testdir::path("fork-gain");
        let model = dir.join("model");
        let ad = dir.join("adapter");
        crate::qwen::tiny::write(&model, false, false).unwrap();
        crate::qwen::tiny::write_adapter(&ad, 11, 0.45).unwrap();
        let mut opts = EngineOptions::default();
        opts.set("device", "cpu").unwrap();
        opts.set("lora", ad.to_str().unwrap()).unwrap();
        let mut original = Engine::load(model.to_str().unwrap(), &opts).unwrap();
        original.config_mut().system = SystemPrompt::None;
        original.config_mut().max_tokens = 5;
        let mut fork = original.fork().unwrap();
        let chat = |e: &mut Engine| e.chat(&[Message::user("Hello")], &mut quiet).unwrap();
        let before = chat(&mut fork);
        let key = fork.prompt_cache_fingerprint().to_string();
        let handle = original.loras()[0].clone();
        assert!(handle.set_strength(0.0).is_err());
        assert!(original.set_lora_strength(0, 0.0).is_err());
        assert!(fork.set_lora_strength(0, 0.0).is_err());
        assert_eq!(fork.loras()[0].strength_now(), 1.0);
        assert_eq!(fork.prompt_cache_fingerprint(), key);
        let cached = chat(&mut fork);
        assert!(cached.stats.cached_tokens > 0);
        assert_eq!(cached.tokens, before.tokens);
        drop(original);
        fork.set_lora_strength(0, 0.0).unwrap();
        assert_eq!(handle.strength_now(), 0.0);
        assert_ne!(fork.prompt_cache_fingerprint(), key);
        let fresh = chat(&mut fork);
        assert_eq!(fresh.stats.cached_tokens, 0);
        opts.loras.clear();
        let mut base = Engine::load(model.to_str().unwrap(), &opts).unwrap();
        *base.config_mut() = fork.config().clone();
        assert_eq!(fresh.tokens, chat(&mut base).tokens);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn named_adapters_require_all_model_sessions_to_be_in_the_pool() {
        let dir = crate::testdir::path("pool-owners");
        let ad = dir.join("adapter");
        crate::qwen::tiny::write(&dir, false, false).unwrap();
        crate::qwen::tiny::write_adapter(&ad, 11, 0.6).unwrap();
        let mut opts = EngineOptions::default();
        opts.set("device", "cpu").unwrap();
        let mut engine = Engine::load(dir.to_str().unwrap(), &opts).unwrap();
        engine.set_adapter_tag("external").unwrap();
        let outside = engine.fork().unwrap();
        assert_eq!(outside.adapter_tag(), engine.adapter_tag());
        assert_eq!(outside.prompt_cache_fingerprint(), engine.prompt_cache_fingerprint());
        let pool = EnginePool::new(engine, 2, BatchOptions::default());
        let attach = || pool.attach_adapter("a", &ad, 1.0, "v1");
        assert!(attach().unwrap_err().to_string().contains("outside the pool"));
        assert!(pool.adapters().is_empty());
        drop(outside);
        let fork = pool.slot(0).fork().unwrap();
        assert!(attach().is_err());
        drop(fork);
        attach().unwrap();
        assert!(pool.slot(1).fork().is_err());
        assert!(pool.detach_adapter("a"));
        assert!(pool.slot(0).fork().is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn snapshot_keys_track_replaced_lora_weights_even_with_the_same_version() {
        let dir = crate::testdir::path("snapshot-lora");
        let ad = dir.join("adapter");
        crate::qwen::tiny::write(&dir, false, false).unwrap();
        let mut plain = EngineOptions::default();
        plain.set("device", "cpu").unwrap();
        let mut with = plain.clone();
        with.set("lora", ad.to_str().unwrap()).unwrap();
        let load = |opts: &EngineOptions| Engine::load(dir.to_str().unwrap(), opts).unwrap();
        let pool = EnginePool::new(load(&plain), 1, BatchOptions::default());
        let pool_key = || {
            pool.attach_adapter("a", &ad, 1.0, "unchanged").unwrap();
            let e = pool.acquire_with(&[], Some("a"), std::time::Duration::ZERO, &mut || false).unwrap();
            e.prompt_cache_fingerprint().to_owned()
        };
        crate::qwen::tiny::write_adapter(&ad, 11, 0.6).unwrap();
        let size = || std::fs::metadata(ad.join("adapter_model.safetensors")).unwrap().len();
        let n = size();
        let pooled = pool_key();
        let mut first = load(&with);
        let key = first.prompt_cache_fingerprint().to_owned();
        assert_eq!(key, load(&with).prompt_cache_fingerprint());
        crate::qwen::tiny::write_adapter(&ad, 22, 0.6).unwrap();
        assert_eq!(n, size());
        assert_ne!(pooled, pool_key());
        assert_ne!(key, load(&with).prompt_cache_fingerprint());
        // Changing strength must continue to use the originally loaded factors.
        first.set_lora_strength(0, 0.5).unwrap();
        first.set_lora_strength(0, 1.0).unwrap();
        assert_eq!(key, first.prompt_cache_fingerprint());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// An adapter attached to a loaded model: off for the requests without it (the replies of
    /// before), on for those that select it (the replies of a model loaded with it), per request
    /// on the same weights; replaced and detached without a reload.
    #[test]
    fn adapters_attach_to_a_loaded_model_and_switch_per_request() {
        let dir = crate::testdir::path("pool-adapters");
        let _ = std::fs::remove_dir_all(&dir);
        let (model, ad1, ad2) = (dir.join("model"), dir.join("a1"), dir.join("a2"));
        crate::qwen::tiny::write(&model, false, false).unwrap();
        crate::qwen::tiny::write_adapter(&ad1, 11, 0.6).unwrap();
        crate::qwen::tiny::write_adapter(&ad2, 12, 0.6).unwrap();
        let mut o = EngineOptions::default();
        o.set("device", "cpu").unwrap();
        let load = |o: &EngineOptions| {
            let mut e = Engine::load(model.to_str().unwrap(), o).unwrap();
            e.config_mut().max_tokens = 12;
            e
        };
        // A system message of its own: the default system prompt depends on the clock (the date;
        // the time to the second when this was written, so the replies of two requests a second
        // apart were those of two different prompts).
        let m = vec![Message::system("You answer briefly."), Message::user("Hello there, how are you?")];
        let alone = |lora: Option<&std::path::Path>| {
            let mut o = o.clone();
            if let Some(l) = lora {
                o.set("lora", l.to_str().unwrap()).unwrap();
            }
            load(&o).chat(&m, &mut quiet).unwrap().tokens
        };
        let (base, with1, with2) = (alone(None), alone(Some(&ad1)), alone(Some(&ad2)));
        assert_ne!(base, with1, "the adapter changes nothing");
        assert_ne!(with1, with2);
        let pool = EnginePool::new(load(&o), 2, BatchOptions::default());
        let turn = |adapter: Option<&str>| -> (Vec<u32>, Option<String>) {
            let mut g = pool
                .acquire_with(&m, adapter, std::time::Duration::from_millis(50), &mut || true)
                .unwrap();
            let r = g.chat(&m, &mut quiet).unwrap();
            g.remember(&m);
            (r.tokens, g.adapter().map(|a| a.version.clone()))
        };
        assert_eq!(turn(None).0, base);
        // A name that is not attached is the base model.
        assert_eq!(turn(Some("p")), (base.clone(), None));
        let a = pool.attach_adapter("p", &ad1, 1.0, "v1").unwrap();
        assert!(a.info.set_strength(0.0).is_err());
        assert_eq!((a.info.rank, a.info.modules, a.info.merged), (4, 12, 0));
        assert_eq!(turn(None).0, base);
        assert_eq!(turn(Some("p")), (with1.clone(), Some("v1".into())));
        assert_eq!(turn(None).0, base);
        // A second adapter beside it, each on for its own requests only.
        pool.attach_adapter("q", &ad2, 1.0, "v1").unwrap();
        assert_eq!(turn(Some("q")).0, with2);
        assert_eq!(turn(Some("p")).0, with1);
        assert_eq!(turn(None).0, base);
        // Replaced: the old one is gone.
        pool.attach_adapter("p", &ad2, 1.0, "v2").unwrap();
        assert_eq!(turn(Some("p")), (with2.clone(), Some("v2".into())));
        assert_eq!(pool.adapters().len(), 2);
        // An adapter that does not load leaves the model as it was, without the one it replaced.
        assert!(pool.attach_adapter("p", &dir.join("missing"), 1.0, "v3").is_err());
        assert_eq!(turn(Some("p")), (base.clone(), None));
        assert_eq!(turn(Some("q")).0, with2);
        assert!(pool.detach_adapter("q"));
        assert!(!pool.detach_adapter("q"));
        assert_eq!(turn(Some("q")), (base.clone(), None));
        assert!(pool.adapters().is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The same on Inkling-2 (the tiny looped checkpoint): an adapter attached after the load is
    /// off for the requests without it and on for those that select it, with the replies of a
    /// model loaded with `lora=` and of the base model; replaced and detached without a reload.
    #[test]
    fn inkling_adapters_attach_to_a_loaded_model_and_switch_per_request() {
        let dir = crate::testdir::path("pool-ink-adapters");
        let _ = std::fs::remove_dir_all(&dir);
        let (model, ad1, ad2) = (dir.join("model"), dir.join("a1"), dir.join("a2"));
        crate::inkling::tiny::write_tiny(&model, 3).unwrap();
        crate::inkling::tiny::write_adapter(&ad1, 11, 0.4).unwrap();
        crate::inkling::tiny::write_adapter(&ad2, 12, 0.4).unwrap();
        let mut o = EngineOptions::default();
        o.set("device", "cpu").unwrap();
        let load = |o: &EngineOptions| {
            let mut e = Engine::load(model.to_str().unwrap(), o).unwrap();
            e.config_mut().max_tokens = 12;
            e
        };
        // (With a system message: the default one carries the date (once the time of day), and this random
        // model's reply follows every byte of its prompt.)
        let m = vec![Message::system("Be brief."), Message::user("Hello there, how are you?")];
        let alone = |lora: Option<&std::path::Path>| {
            let mut o = o.clone();
            if let Some(l) = lora {
                o.set("lora", l.to_str().unwrap()).unwrap();
            }
            load(&o).chat(&m, &mut quiet).unwrap().tokens
        };
        let (base, with1, with2) = (alone(None), alone(Some(&ad1)), alone(Some(&ad2)));
        assert_ne!(base, with1, "the adapter changes nothing");
        assert_ne!(with1, with2);
        let pool = EnginePool::new(load(&o), 2, BatchOptions::default());
        let turn = |adapter: Option<&str>| -> (Vec<u32>, Option<String>) {
            let mut g = pool
                .acquire_with(&m, adapter, std::time::Duration::from_millis(50), &mut || true)
                .unwrap();
            let r = g.chat(&m, &mut quiet).unwrap();
            g.remember(&m);
            (r.tokens, g.adapter().map(|a| a.version.clone()))
        };
        assert_eq!(turn(None).0, base);
        let a = pool.attach_adapter("p", &ad1, 1.0, "v1").unwrap();
        assert_eq!((a.info.rank, a.info.modules, a.info.merged), (4, 12, 0));
        assert_eq!(turn(None).0, base);
        assert_eq!(turn(Some("p")), (with1.clone(), Some("v1".into())));
        assert_eq!(turn(None).0, base);
        // A second adapter beside it, each on for its own requests only.
        pool.attach_adapter("q", &ad2, 1.0, "v1").unwrap();
        assert_eq!(turn(Some("q")).0, with2);
        assert_eq!(turn(Some("p")).0, with1);
        assert_eq!(turn(None).0, base);
        // Replaced, then detached.
        pool.attach_adapter("p", &ad2, 1.0, "v2").unwrap();
        assert_eq!(turn(Some("p")), (with2.clone(), Some("v2".into())));
        assert!(pool.detach_adapter("q"));
        assert_eq!(turn(Some("q")), (base.clone(), None));
        assert_eq!(turn(Some("p")).0, with2);
        assert_eq!(turn(None).0, base);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// With the model's MTP head drafting (the tiny looped checkpoint and its tiny drafter): an
    /// adapter attaches as without it, the drafts go on, and the replies are those of the model
    /// loaded with `lora=` or with none, decoded without drafts.
    #[test]
    fn inkling_adapters_attach_while_the_mtp_head_drafts() {
        let dir = crate::testdir::path("pool-ink-mtp-adapters");
        let _ = std::fs::remove_dir_all(&dir);
        let (model, ad1, ad2) = (dir.join("model"), dir.join("a1"), dir.join("a2"));
        crate::inkling::tiny::write_tiny(&model, 3).unwrap();
        crate::inkling::tiny::write_tiny_mtp(&model, 9, &[0, 2]).unwrap();
        crate::inkling::tiny::write_adapter(&ad1, 11, 0.4).unwrap();
        crate::inkling::tiny::write_adapter(&ad2, 12, 0.4).unwrap();
        let mut o = EngineOptions::default();
        o.set("device", "cpu").unwrap();
        o.set("draft", "none").unwrap();
        o.set("draft_device", "cpu").unwrap();
        let load = |o: &EngineOptions| {
            let mut e = Engine::load(model.to_str().unwrap(), o).unwrap();
            e.config_mut().max_tokens = 40;
            e
        };
        let m = vec![Message::system("Be brief."), Message::user("Hello there, how are you?")];
        let alone = |lora: Option<&std::path::Path>| {
            let mut o = o.clone();
            if let Some(l) = lora {
                o.set("lora", l.to_str().unwrap()).unwrap();
            }
            load(&o).chat(&m, &mut quiet).unwrap().tokens
        };
        let (base, with1, with2) = (alone(None), alone(Some(&ad1)), alone(Some(&ad2)));
        assert_ne!(base, with1, "the adapter changes nothing");
        assert_ne!(with1, with2);
        let mut mtp = o.clone();
        mtp.set("mtp", "on").unwrap();
        let pool = EnginePool::new(load(&mtp), 2, BatchOptions::default());
        // The reply's tokens and its drafted tokens.
        let turn = |adapter: Option<&str>| -> (Vec<u32>, usize) {
            let mut g = pool
                .acquire_with(&m, adapter, std::time::Duration::from_millis(50), &mut || true)
                .unwrap();
            let r = g.chat(&m, &mut quiet).unwrap();
            g.remember(&m);
            (r.tokens, r.stats.drafted)
        };
        let (t, drafted) = turn(None);
        assert_eq!(t, base);
        assert!(drafted > 0, "no drafts");
        pool.attach_adapter("p", &ad1, 1.0, "v1").unwrap();
        let (t, drafted) = turn(Some("p"));
        assert_eq!(t, with1);
        assert!(drafted > 0, "no drafts with the adapter on");
        let (t, drafted) = turn(None);
        assert_eq!(t, base);
        assert!(drafted > 0, "no drafts after the attach");
        pool.attach_adapter("q", &ad2, 1.0, "v1").unwrap();
        assert_eq!(turn(Some("q")).0, with2);
        assert_eq!(turn(Some("p")).0, with1);
        assert!(pool.detach_adapter("p"));
        assert_eq!(turn(Some("p")).0, base);
        assert_eq!(turn(Some("q")).0, with2);
        assert_eq!(turn(None).0, base);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Requests with different adapters do not overlap: one waits for the other to end.
    #[test]
    fn requests_with_different_adapters_take_turns() {
        let dir = crate::testdir::path("pool-gate");
        let _ = std::fs::remove_dir_all(&dir);
        crate::qwen::tiny::write(&dir.join("model"), false, false).unwrap();
        crate::qwen::tiny::write_adapter(&dir.join("a"), 11, 0.6).unwrap();
        let mut o = EngineOptions::default();
        o.set("device", "cpu").unwrap();
        let pool = EnginePool::new(
            Engine::load(dir.join("model").to_str().unwrap(), &o).unwrap(),
            2,
            BatchOptions::default(),
        );
        pool.attach_adapter("p", &dir.join("a"), 1.0, "v1").unwrap();
        let m = [Message::user("Hi")];
        let every = std::time::Duration::from_millis(10);
        let base = pool.acquire_with(&m, None, every, &mut || true).unwrap();
        // Another base request runs beside it; one with the adapter does not (a session is free).
        let base2 = pool.acquire_with(&m, None, every, &mut || true).unwrap();
        drop(base2);
        let mut tries = 0;
        let none = pool.acquire_with(&m, Some("p"), every, &mut || {
            // Reporting progress or cancelling may consult this pool.
            assert!(pool.gate.0.try_lock().is_ok());
            assert!(pool.try_acquire(&m).is_none(), "a new arrival bypassed the queue");
            tries += 1;
            tries < 3
        });
        assert!(none.is_none());
        assert!(pool.try_acquire(&m).is_some(), "the request that gave up still holds the gate");
        drop(base);
        let with = pool.acquire_with(&m, Some("p"), every, &mut || true).unwrap();
        assert!(with.adapter().is_some());
        assert!(pool.try_acquire(&m).is_none());
        drop(with);
        assert!(pool.try_acquire(&m).is_some());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn pool_rechecks_releases_during_callbacks_and_cleans_up_cancelled_waiters() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use std::time::{Duration, Instant};

        let dir = crate::testdir::path("pool-wait");
        crate::inkling::tiny::write_tiny(&dir, 3).unwrap();
        let mut o = EngineOptions::default();
        o.set("device", "cpu").unwrap();
        let pool = EnginePool::new(Engine::load(dir.to_str().unwrap(), &o).unwrap(), 1, BatchOptions::default());
        let mut held = pool.try_acquire(&[]);
        assert!(held.is_some());
        let every = Duration::from_secs(3);
        let released = lock(&pool.gate.0).released;
        assert!(
            pool.acquire(&[], every, &mut || {
                // A callback probing for an idle slot must not trigger an immediate retry.
                assert!(pool.try_acquire(&[]).is_none());
                assert_eq!(lock(&pool.gate.0).released, released);
                false
            })
            .is_none()
        );
        // A callback that unwinds must leave neither a ticket nor an active request behind.
        assert!(catch_unwind(AssertUnwindSafe(|| pool.acquire(&[], every, &mut || panic!("cancel")))).is_err());
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                pool.enter(Some("other"), Some((Duration::ZERO, &mut || panic!("cancel"))))
            }))
            .is_err()
        );
        assert_eq!(lock(&pool.gate.0).running, 1);
        assert!(lock(&pool.gate.0).waiters.is_empty());
        let before = Instant::now();
        let next = pool
            .acquire(&[], every, &mut || {
                drop(held.take());
                true
            })
            .unwrap();
        assert!(before.elapsed() < every, "slept through the release");
        drop(next);
        assert_eq!(lock(&pool.gate.0).running, 0);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn concurrent_pool_waiters_switch_in_queue_order() {
        use std::time::Duration;

        let dir = crate::testdir::path("pool-order");
        crate::inkling::tiny::write_tiny(&dir, 3).unwrap();
        let mut o = EngineOptions::default();
        o.set("device", "cpu").unwrap();
        let pool = EnginePool::new(Engine::load(dir.to_str().unwrap(), &o).unwrap(), 2, BatchOptions::default());
        let held = pool.try_acquire(&[]).unwrap();
        let (report, events) = std::sync::mpsc::channel();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        std::thread::scope(|scope| {
            for (index, mode) in [Some("a"), None, Some("a"), Some("b")].into_iter().enumerate() {
                let pool = &pool;
                let report = &report;
                scope.spawn(move || {
                    let _admission = pool
                        .enter(mode, Some((Duration::from_millis(5), &mut || std::time::Instant::now() < deadline)))
                        .unwrap();
                    report.send(index).unwrap();
                });
                while lock(&pool.gate.0).waiters.len() <= index {
                    assert!(std::time::Instant::now() < deadline);
                    std::thread::yield_now();
                }
            }
            drop(held);
            for i in 0..4 {
                assert_eq!(events.recv_timeout(Duration::from_secs(5)).unwrap(), i);
            }
        });
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn slot_affinity_stops_at_changed_reasoning_and_tool_result_order() {
        let a = [Message::assistant("answer"), Message::user("the next request")];
        let mut b = a.clone();
        b[0].reasoning = Some("extra reasoning".into());
        assert_eq!(shared(&a, &b), 0);
        let mut a = a;
        a[0].role = Role::Tool;
        let mut b = a.clone();
        b[0].call = Some(1);
        assert_eq!(shared(&a, &b), 0);
    }

    #[test]
    fn a_few_shared_words_do_not_count() {
        let (a, b) = ([Message::user("Request 1. notes")], [Message::user("Request 2. notes")]);
        assert_eq!(shared(&a, &b), 0);
        let long = "x".repeat(MIN_PARTIAL);
        let a = [Message::user(format!("{long} one"))];
        let b = [Message::user(format!("{long} two"))];
        assert_eq!(shared(&a, &b), MIN_PARTIAL + 1);
        // Whole messages count, however short.
        let sys = Message::system("Be brief.");
        let a = [sys.clone(), Message::user("a")];
        let b = [sys, Message::user("b")];
        assert_eq!(shared(&a, &b), "Be brief.".len() + 1);
        // A picture sent again is another temporary file: the same message by its identity.
        let pic = |path: &str, identity: Option<u64>| Attachments {
            images: vec![path.into()],
            identity,
            ..Default::default()
        };
        let turn = |path: &str, identity| {
            [
                Message::user("What is it?").with_media(pic(path, identity)),
                Message::assistant("A cat."),
            ]
        };
        let (a, b) = (turn("/tmp/1.png", Some(7)), turn("/tmp/2.png", Some(7)));
        assert_eq!(shared(&a, &b), "What is it?".len() + 1 + "A cat.".len() + 1);
        assert_eq!(shared(&a, &a), shared(&a, &b));
        assert_eq!(shared(&a, &turn("/tmp/2.png", Some(8))), 0);
        assert_eq!(shared(&a, &turn("/tmp/2.png", None)), 0);
        assert_eq!(shared(&turn("/tmp/1.png", None), &turn("/tmp/2.png", None)), 0);
    }
}
