//! What the server is doing: the model requests running or waiting for their model, with what
//! each has done so far, and their cancellation ([`Activity`]); the process's and the machine's
//! resources ([`process_json`], [`machine_json`]).
//!
//! A request is tracked from the moment it passes the API key check until its response is
//! written ([`Activity::start`], dropped with its [`Registration`]). The request's own thread
//! (the streamed body's producer thread, for streams) knows it as the current task
//! ([`enter`], [`current`]), so the code it runs reports its stage, tokens and steps, and checks
//! [`cancelled`] at its stopping points: a request waiting for its model gives up at once, a
//! generation stops at its next token (or denoising step), a streamed body at its next write.
//! A client that closes its connection cancels its request the same way ([`Task::watch_client`]),
//! whether or not anything is being written to it.

use super::ApiError;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

#[track_caller]
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // (In the tests: a lock that is never given back is a panic that says where.)
    super::watch::lock(m)
}

/// Finished requests kept for the status page.
const RECENT: usize = 20;

/// The current stage of a tracked request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Stage {
    /// Parsing its body, fetching its media.
    Starting,
    /// Waiting for its model, which another request is using.
    Queued,
    /// Its model's files are being fetched.
    Downloading,
    /// Its model is being read into memory.
    Loading,
    /// The prompt is being read.
    Prompt,
    /// Generating (tokens, denoising steps, audio).
    Generating,
}

impl Stage {
    pub fn as_str(self) -> &'static str {
        match self {
            Stage::Starting => "starting",
            Stage::Queued => "queued",
            Stage::Downloading => "downloading",
            Stage::Loading => "loading",
            Stage::Prompt => "prompt",
            Stage::Generating => "generating",
        }
    }
}

#[derive(Debug)]
struct TaskState {
    model: Option<String>,
    stage: Stage,
    /// Prompt tokens read, of the prompt's.
    prompt: Option<(usize, usize)>,
    tokens: u64,
    first_token: Option<Instant>,
    last_token: Option<Instant>,
    /// Denoising step done, of the steps.
    step: Option<(usize, usize)>,
    /// Bytes fetched of the file being downloaded.
    download: Option<(u64, Option<u64>)>,
    /// The peer the request was forwarded to.
    peer: Option<String>,
    /// The name the server that forwarded the request here gave it.
    origin: Option<String>,
    /// When it last made progress: a stage begun, prompt tokens read, a token, a step, bytes
    /// fetched ([`super::watch`] takes a request without any for too long as stuck).
    progress: Instant,
    /// Counts those signs of progress.
    seq: u64,
    /// What it waits on, in a few words (the warning of a stuck request, the thread dump).
    note: &'static str,
    /// Waiting for its model's turn behind other requests ([`turn_wait`]).
    turn: Option<crate::batch::TurnWait>,
    /// Why part of it ran on the host for want of room on its model's device ([`on_host`]).
    host: Option<String>,
    /// Since when it is taken as stuck (None: it is not).
    stalled: Option<Instant>,
    /// The tests' clock ([`hook_clock`]): only the time the request waits in a hook of theirs
    /// counts as time without progress.
    #[cfg(test)]
    hook_clock: bool,
    /// Since when it waits in a hook of the tests ([`hooked`]).
    #[cfg(test)]
    hooked: Option<Instant>,
}

impl TaskState {
    fn moved(&mut self) {
        self.progress = Instant::now();
        self.seq += 1;
    }

    /// Seconds without progress.
    fn idle(&self) -> f64 {
        // (The tests' clock: what a machine takes to compute is no wait, however busy it is.)
        #[cfg(test)]
        if self.hook_clock {
            return self.hooked.map_or(0.0, |t| t.max(self.progress).elapsed().as_secs_f64());
        }
        self.progress.elapsed().as_secs_f64()
    }
}

/// A tracked request.
pub(crate) struct Task {
    pub id: String,
    /// The endpoint (`/v1/chat/completions`).
    pub endpoint: String,
    /// `chat`, `completion`, `embedding`, `image`, `transcription`, `speech`.
    pub kind: &'static str,
    /// The client's address, and its `User-Agent`.
    pub client: Option<String>,
    pub user_agent: Option<String>,
    started: Instant,
    started_unix: u64,
    stream: AtomicBool,
    cancel: AtomicBool,
    st: Mutex<TaskState>,
    /// Stop flags of what runs the request (the engine's cancel handle), set by a cancel.
    hooks: Mutex<Vec<Box<dyn Fn() + Send + Sync>>>,
    /// The server's count of generated tokens ([`Activity::tokens_total`]).
    total: Arc<AtomicU64>,
    /// Counts the times the request was taken from the thread that ran it ([`Task::abandon`]):
    /// a thread that entered it before is no longer its thread.
    attempt: AtomicU64,
    /// When a chat request's conversation started, where the server that planned or forwarded
    /// it knows (`peer::Plan::started`; seconds since the Unix epoch).
    conversation_time: Mutex<Option<i64>>,
    /// Whether its client is still there, where its connection can tell ([`Task::watch_client`]),
    /// with the number of the watch that set it.
    probe: Mutex<Option<(u64, ClientProbe)>>,
    /// Whether `probe` is set (read at every token without its lock).
    watched: AtomicBool,
    /// When `probe` was last asked, in milliseconds since `started` ([`cancelled`]).
    client_looked: AtomicU64,
}

/// Whether a request's client is still there (false once it closed its connection): a look
/// at its connection that waits for nothing.
pub(crate) type ClientProbe = Box<dyn Fn() -> bool + Send + Sync>;

/// How often [`cancelled`] asks whether the client is still there, at most: a client that
/// left is found out within this (and the next stopping point) even while nothing is written
/// to it (a tool call, text held for a stop sequence, a reply that is not streamed).
const CLIENT_LOOK_MS: u64 = 100;

/// Numbers the watches of clients ([`Task::watch_client`]).
static WATCHES: AtomicU64 = AtomicU64::new(1);

/// A request's client is watched until dropped ([`Task::watch_client`]).
pub(crate) struct ClientWatch {
    task: Arc<Task>,
    id: u64,
}

impl Drop for ClientWatch {
    fn drop(&mut self) {
        let mut c = lock(&self.task.probe);
        if c.as_ref().is_some_and(|(id, _)| *id == self.id) {
            *c = None;
            self.task.watched.store(false, Ordering::Relaxed);
        }
    }
}

impl Task {
    pub fn set_conversation_time(&self, secs: Option<i64>) {
        *lock(&self.conversation_time) = secs;
    }

    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    /// Has `probe` tell whether the client is still there, until the watch drops (a later
    /// watch takes its place): a client that left cancels the request at a stopping point
    /// ([`cancelled`]). Otherwise a client that left was found out at the next write to it
    /// only, and a generation that wrote nothing (a tool call, text held for a stop sequence,
    /// an answer that is not streamed) ran to its end for no one, holding its model's turn.
    pub(crate) fn watch_client(self: &Arc<Self>, probe: ClientProbe) -> ClientWatch {
        let id = WATCHES.fetch_add(1, Ordering::Relaxed);
        *lock(&self.probe) = Some((id, probe));
        self.watched.store(true, Ordering::Relaxed);
        ClientWatch { task: self.clone(), id }
    }

    /// Whether it is time to ask whether the client is still there: once per
    /// [`CLIENT_LOOK_MS`] at most, never without a watch.
    fn client_due(&self) -> bool {
        if !self.watched.load(Ordering::Relaxed) {
            return false;
        }
        let now = self.started.elapsed().as_millis() as u64;
        let last = self.client_looked.load(Ordering::Relaxed);
        now >= last + CLIENT_LOOK_MS
            && self
                .client_looked
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
    }

    /// Whether the client is gone (the request is cancelled then), by its watch.
    fn client_gone(&self) -> bool {
        let gone = lock(&self.probe).as_ref().is_some_and(|(_, there)| !there());
        if gone {
            self.cancel();
        }
        gone
    }

    fn state(&self) -> MutexGuard<'_, TaskState> {
        lock(&self.st)
    }

    /// Asks the request to stop (it does at its next stopping point).
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
        let hooks = std::mem::take(&mut *lock(&self.hooks));
        for h in hooks {
            h();
        }
    }

    /// Runs `hook` when the request is cancelled (at once when it is already).
    pub fn on_cancel(&self, hook: Box<dyn Fn() + Send + Sync>) {
        // A concurrent cancel must either see this hook or have already set the flag.
        let mut hooks = lock(&self.hooks);
        if self.cancelled() {
            drop(hooks);
            hook();
        } else {
            hooks.push(hook);
        }
    }

    /// Takes the request from the thread that runs it, which makes no progress: that thread is
    /// told to stop (the engine's cancel handle, the connection it waits on) and what it does
    /// from now on is not the request's any more. The request itself is not cancelled: another
    /// thread, which enters it anew ([`enter`]), runs it elsewhere. Only before anything of
    /// its answer was sent.
    pub fn abandon(&self) {
        self.attempt.fetch_add(1, Ordering::SeqCst);
        let hooks = std::mem::take(&mut *lock(&self.hooks));
        for h in &hooks {
            h();
        }
        let mut s = self.state();
        s.stage = Stage::Starting;
        (s.prompt, s.step, s.download, s.peer) = (None, None, None, None);
        (s.tokens, s.first_token, s.last_token) = (0, None, None);
        (s.stalled, s.note, s.turn) = (None, "", None);
        #[cfg(test)]
        {
            s.hooked = None;
        }
        s.moved();
    }

    /// Marks the request as stuck, or as moving again; true when that changed.
    pub fn set_stalled(&self, stalled: bool) -> bool {
        let mut s = self.state();
        if s.stalled.is_some() == stalled {
            return false;
        }
        s.stalled = stalled.then(Instant::now);
        true
    }

    /// The request as listed.
    pub fn snapshot(&self) -> RequestInfo {
        self.info()
    }

    fn info(&self) -> RequestInfo {
        let s = self.state();
        let rate = match (s.first_token, s.last_token) {
            (Some(a), Some(b)) if s.tokens > 1 && b > a => Some((s.tokens - 1) as f64 / (b - a).as_secs_f64()),
            _ => None,
        };
        RequestInfo {
            id: self.id.clone(),
            endpoint: self.endpoint.clone(),
            kind: self.kind,
            model: s.model.clone(),
            stage: s.stage,
            stream: self.stream.load(Ordering::Relaxed),
            elapsed: self.started.elapsed().as_secs_f64(),
            started: self.started_unix,
            prompt: s.prompt,
            tokens: s.tokens,
            tokens_per_sec: rate,
            step: s.step,
            download: s.download,
            peer: s.peer.clone(),
            origin: s.origin.clone(),
            idle: s.idle(),
            seq: s.seq,
            note: s.note,
            turn: s.turn,
            host: s.host.clone(),
            stalled: s.stalled.map(|t| t.elapsed().as_secs_f64()),
            room_holders: 0,
            client: self.client.clone(),
            user_agent: self.user_agent.clone(),
            cancelling: self.cancelled(),
        }
    }
}

/// A request as [`super::Api::requests`] reports it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct RequestInfo {
    /// `req-N`: what [`super::Api::cancel`] takes.
    pub id: String,
    pub endpoint: String,
    /// `chat`, `completion`, `embedding`, `image`, `transcription`, `speech`.
    pub kind: &'static str,
    /// The model it names (once known).
    pub model: Option<String>,
    pub stage: Stage,
    /// The response is streamed.
    pub stream: bool,
    /// Seconds since it arrived, and its arrival (Unix time).
    pub elapsed: f64,
    pub started: u64,
    /// Prompt tokens read of the prompt's, while reading it.
    pub prompt: Option<(usize, usize)>,
    /// Tokens generated so far, and the rate since the first one.
    pub tokens: u64,
    pub tokens_per_sec: Option<f64>,
    /// Denoising step done of the steps (image models).
    pub step: Option<(usize, usize)>,
    /// Bytes fetched of the model file being downloaded, of its size.
    pub download: Option<(u64, Option<u64>)>,
    /// The client's address and `User-Agent`, when known.
    pub client: Option<String>,
    pub user_agent: Option<String>,
    /// Cancelled, not stopped yet.
    pub cancelling: bool,
    /// The peer it was forwarded to ([`super::ServerOptions::peers`]; None: it runs here).
    pub peer: Option<String>,
    /// The name the server that forwarded the request here gave it (None: a client's own).
    pub origin: Option<String>,
    /// Seconds since it last made progress, and a count of its signs of progress.
    pub idle: f64,
    pub seq: u64,
    /// What it waits on, in a few words (empty: nothing said).
    pub note: &'static str,
    /// Waiting for its model's turn behind other requests of the model (None: it has the
    /// model, or its steps run with theirs).
    pub turn: Option<crate::batch::TurnWait>,
    /// While it waits for room in the device's memory ([`crate::batch::TurnWait::Room`]): how
    /// many other requests of its model run here now, whose sessions hold that room (0 when
    /// what holds it is another model's, or nothing a request names).
    pub room_holders: usize,
    /// Why a pass or a step of it ran on the host where its model's device would have run it
    /// had it had the memory (None: none did): [`crate::batch::on_host`].
    pub host: Option<String>,
    /// Taken as stuck (it made no progress for longer than the server's limits), for how many
    /// seconds.
    pub stalled: Option<f64>,
}

impl RequestInfo {
    /// A short burst (e.g. the first speculative block) can look much faster
    /// than the rest of the reply. Only count sustained, local text decoding.
    pub(crate) fn decode_rate(&self) -> Option<f64> {
        let rate = self.tokens_per_sec?;
        (self.peer.is_none()
            && !self.cancelling
            && matches!(self.kind, "chat" | "completion")
            && self.tokens >= 16
            && rate.is_finite()
            && rate > 0.0
            && (self.tokens - 1) as f64 / rate >= 0.25)
            .then_some(rate)
    }

    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "endpoint": self.endpoint,
            "kind": self.kind,
            "model": self.model,
            "stage": self.stage.as_str(),
            "stream": self.stream,
            "elapsed": (self.elapsed * 10.0).round() / 10.0,
            "started": self.started,
            "prompt": self.prompt.map(|(d, t)| json!({"done": d, "total": t})),
            "tokens": self.tokens,
            "tokens_per_sec": self.tokens_per_sec.map(|r| (r * 10.0).round() / 10.0),
            "step": self.step.map(|(d, t)| json!({"done": d, "total": t})),
            "download": self.download.map(|(d, t)| json!({"done": d, "total": t})),
            "client": self.client,
            "user_agent": self.user_agent,
            "cancelling": self.cancelling,
            "peer": self.peer,
            "idle": (self.idle * 10.0).round() / 10.0,
            "waiting_on": (!self.note.is_empty()).then_some(self.note),
            "turn": self.turn.map(|t| match t {
                crate::batch::TurnWait::Decoding(n) => json!({"waiting_for": "decoding", "requests": n}),
                crate::batch::TurnWait::Room => json!({"waiting_for": "room", "requests": self.room_holders}),
                _ => json!({"waiting_for": "job"}),
            }),
            "host": self.host,
            "stalled": self.stalled.map(|s| s.round()),
        })
    }
}

/// Sets [`RequestInfo::room_holders`] of the requests that wait for room in a device's memory:
/// the other requests of the same model that run here and do not wait for room themselves.
fn room_holders(infos: &mut [RequestInfo]) {
    use crate::batch::TurnWait::Room;
    for i in 0..infos.len() {
        if infos[i].turn != Some(Room) {
            continue;
        }
        let n = infos
            .iter()
            .enumerate()
            .filter(|&(j, o)| j != i && o.peer.is_none() && o.stage != Stage::Queued && o.turn != Some(Room) && o.model == infos[i].model)
            .count();
        infos[i].room_holders = n;
    }
}

/// The requests in flight, and the last ones finished.
pub(crate) struct Activity {
    tasks: Mutex<Vec<Arc<Task>>>,
    recent: Mutex<VecDeque<Value>>,
    /// Only the model, time and decode rate of a completed local answer.
    /// Independent of the status page, where unrelated requests turn over quickly.
    decode: Mutex<VecDeque<(String, Instant, f64)>>,
    next: AtomicU64,
    /// Requests served, and cancelled, since the start.
    served: AtomicU64,
    cancelled: AtomicU64,
    pub started: Instant,
    pub started_unix: u64,
    /// The last CPU time sample, for the CPU use between two status reads.
    cpu: Mutex<Option<(Instant, f64)>>,
    cpu_pct: Mutex<Option<f64>>,
    /// Tokens generated since the start.
    tokens: Arc<AtomicU64>,
    /// Called when a request begins or ends (the cluster tells its members of a server that
    /// becomes busy or idle).
    changed: std::sync::OnceLock<Box<dyn Fn() + Send + Sync>>,
}

/// Keeps a request listed until dropped (then it moves to the recent ones).
pub(crate) struct Registration {
    activity: Arc<Activity>,
    pub task: Arc<Task>,
    /// How it ended (`ok`, `error`, `cancelled`), when set.
    outcome: Option<(&'static str, Option<u16>)>,
}

impl Registration {
    pub fn finish(&mut self, outcome: &'static str, status: Option<u16>) {
        self.outcome = Some((outcome, status));
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        let a = &self.activity;
        lock(&a.tasks).retain(|t| !Arc::ptr_eq(t, &self.task));
        let (outcome, status) = match self.outcome {
            _ if self.task.cancelled() => ("cancelled", Some(499)),
            Some(o) => o,
            None => ("ok", None),
        };
        a.served.fetch_add(1, Ordering::Relaxed);
        if outcome == "cancelled" {
            a.cancelled.fetch_add(1, Ordering::Relaxed);
        }
        let info = self.task.info();
        if outcome == "ok"
            && let Some(model) = info.model.as_deref()
            && let Some(rate) = info.decode_rate()
        {
            let mut decode = lock(&a.decode);
            decode.push_front((super::learn::base_model(model).to_owned(), Instant::now(), rate));
            decode.truncate(128);
        }
        a.notify();
        let mut v = info.to_json();
        v["outcome"] = json!(outcome);
        v["status"] = json!(status);
        let mut r = lock(&a.recent);
        r.push_front(v);
        r.truncate(RECENT);
    }
}

impl Activity {
    pub fn new() -> Self {
        Self {
            tasks: Mutex::new(Vec::new()),
            recent: Mutex::new(VecDeque::new()),
            decode: Mutex::new(VecDeque::new()),
            next: AtomicU64::new(1),
            served: AtomicU64::new(0),
            cancelled: AtomicU64::new(0),
            started: Instant::now(),
            started_unix: super::now(),
            cpu: Mutex::new(None),
            cpu_pct: Mutex::new(None),
            tokens: Arc::new(AtomicU64::new(0)),
            changed: std::sync::OnceLock::new(),
        }
    }

    /// Sets what is called when a request begins or ends (once).
    pub fn on_change(&self, f: Box<dyn Fn() + Send + Sync>) {
        let _ = self.changed.set(f);
    }

    fn notify(&self) {
        if let Some(f) = self.changed.get() {
            f();
        }
    }

    pub(super) fn active_count(&self) -> usize {
        lock(&self.tasks).len()
    }

    /// Whether a request is in flight.
    pub fn any(&self) -> bool {
        !lock(&self.tasks).is_empty()
    }

    /// Tokens generated by this server's requests since it started.
    pub fn tokens_total(&self) -> u64 {
        self.tokens.load(Ordering::Relaxed)
    }

    /// Lists a request until the returned registration is dropped. `origin`: the name the
    /// server that forwarded it here gave it (listed with it from the start: without one it
    /// is a client's own to whoever asks this server what it runs).
    pub fn start(
        self: &Arc<Self>,
        kind: &'static str,
        endpoint: &str,
        model: Option<String>,
        client: Option<String>,
        user_agent: Option<String>,
        origin: Option<String>,
    ) -> Registration {
        let task = Arc::new(Task {
            id: format!("req-{}", self.next.fetch_add(1, Ordering::Relaxed)),
            endpoint: endpoint.to_string(),
            kind,
            client,
            user_agent,
            started: Instant::now(),
            started_unix: super::now(),
            stream: AtomicBool::new(false),
            cancel: AtomicBool::new(false),
            st: Mutex::new(TaskState {
                model,
                stage: Stage::Starting,
                prompt: None,
                tokens: 0,
                first_token: None,
                last_token: None,
                step: None,
                download: None,
                peer: None,
                origin,
                progress: Instant::now(),
                seq: 0,
                note: "",
                turn: None,
                host: None,
                stalled: None,
                #[cfg(test)]
                hook_clock: false,
                #[cfg(test)]
                hooked: None,
            }),
            hooks: Mutex::new(Vec::new()),
            total: self.tokens.clone(),
            attempt: AtomicU64::new(0),
            conversation_time: Mutex::new(None),
            probe: Mutex::new(None),
            watched: AtomicBool::new(false),
            client_looked: AtomicU64::new(0),
        });
        lock(&self.tasks).push(task.clone());
        self.notify();
        Registration {
            activity: self.clone(),
            task,
            outcome: None,
        }
    }

    /// The requests in flight, oldest first.
    pub fn requests(&self) -> Vec<RequestInfo> {
        let mut infos: Vec<RequestInfo> = lock(&self.tasks).iter().map(|t| t.info()).collect();
        room_holders(&mut infos);
        infos
    }

    /// The requests in flight with their tasks, and for each the seconds without progress that
    /// count: its own, or for a request that waits for its model, those of the requests of that
    /// model that run here (it waits for them; alone, its own).
    pub fn watched(&self) -> Vec<(Arc<Task>, RequestInfo, f64)> {
        let tasks: Vec<Arc<Task>> = lock(&self.tasks).clone();
        let mut infos: Vec<RequestInfo> = tasks.iter().map(|t| t.info()).collect();
        room_holders(&mut infos);
        let base = |r: &RequestInfo| r.model.as_deref().map(|m| super::learn::base_model(m).to_string());
        let idle: Vec<f64> = infos
            .iter()
            .map(|r| {
                if r.stage != Stage::Queued {
                    return r.idle;
                }
                let model = base(r);
                infos
                    .iter()
                    .filter(|o| o.peer.is_none() && o.stage != Stage::Queued && base(o) == model)
                    .map(|o| o.idle)
                    .fold(None, |a: Option<f64>, b| Some(a.map_or(b, |a| a.min(b))))
                    .unwrap_or(r.idle)
            })
            .collect();
        tasks.into_iter().zip(infos).zip(idle).map(|((t, i), d)| (t, i, d)).collect()
    }

    /// Cancels request `id`: false when no such request is in flight.
    pub fn cancel(&self, id: &str) -> bool {
        let t = lock(&self.tasks).iter().find(|t| t.id == id).cloned();
        match t {
            Some(t) => {
                t.cancel();
                true
            }
            None => false,
        }
    }

    /// Cancels the requests another server forwarded here under `name`; returns how many.
    pub fn cancel_origin(&self, name: &str) -> usize {
        let ts: Vec<Arc<Task>> = lock(&self.tasks)
            .iter()
            .filter(|t| t.state().origin.as_deref() == Some(name))
            .cloned()
            .collect();
        for t in &ts {
            t.cancel();
        }
        ts.len()
    }

    /// Cancels every request in flight for `model`; returns how many.
    pub fn cancel_model(&self, model: &str) -> usize {
        let ts: Vec<Arc<Task>> = lock(&self.tasks)
            .iter()
            .filter(|t| t.state().model.as_deref() == Some(model))
            .cloned()
            .collect();
        for t in &ts {
            t.cancel();
        }
        ts.len()
    }

    pub fn recent(&self) -> Vec<Value> {
        lock(&self.recent).iter().cloned().collect()
    }

    /// Per-model median of up to nine recent replies. Each reply contributes
    /// once, regardless of length, polling frequency or how many ran together.
    pub(crate) fn session_rates(&self) -> BTreeMap<String, (f64, usize)> {
        let history = lock(&self.decode);
        let mut samples = BTreeMap::<&str, Vec<f64>>::new();
        for (model, at, rate) in history.iter() {
            if at.elapsed().as_secs() >= 1800 {
                break;
            }
            let rates = samples.entry(model).or_default();
            if rates.len() < 9 {
                rates.push(*rate);
            }
        }
        samples
            .into_iter()
            .map(|(model, mut rates)| {
                rates.sort_unstable_by(f64::total_cmp);
                let n = rates.len();
                let median = (rates[(n - 1) / 2] + rates[n / 2]) * 0.5;
                (model.to_owned(), (median, n))
            })
            .collect()
    }

    pub fn counters(&self) -> (u64, u64) {
        (self.served.load(Ordering::Relaxed), self.cancelled.load(Ordering::Relaxed))
    }

    /// The process's CPU use (100 = one core) since the previous call at least a second ago.
    pub fn cpu_percent(&self, cpu_secs: Option<f64>) -> Option<f64> {
        let now = Instant::now();
        let secs = cpu_secs?;
        let mut last = lock(&self.cpu);
        let mut pct = lock(&self.cpu_pct);
        match *last {
            Some((t, c)) if now.duration_since(t).as_secs_f64() >= 1.0 => {
                *pct = Some(((secs - c) / now.duration_since(t).as_secs_f64() * 100.0).max(0.0));
                *last = Some((now, secs));
            }
            Some(_) => {}
            None => {
                // The first sample: the average since the start.
                let up = self.started.elapsed().as_secs_f64();
                *pct = (up > 0.0).then_some(secs / up * 100.0);
                *last = Some((now, secs));
            }
        }
        pct.map(|p| (p * 10.0).round() / 10.0)
    }
}

/// The error of a cancelled request.
pub(crate) fn cancelled_error() -> ApiError {
    ApiError::new(499, "the request was cancelled (from the server's status page or API)").code("cancelled")
}

thread_local! {
    /// This thread's request, and which of its attempts the thread runs ([`Task::abandon`]).
    static CURRENT: RefCell<Option<(Arc<Task>, u64)>> = const { RefCell::new(None) };
}

/// Makes `task` this thread's current request until the guard drops.
pub(crate) fn enter(task: &Arc<Task>) -> Scope {
    let attempt = task.attempt.load(Ordering::SeqCst);
    Scope(CURRENT.with(|c| c.replace(Some((task.clone(), attempt)))))
}

pub(crate) struct Scope(Option<(Arc<Task>, u64)>);

impl Drop for Scope {
    fn drop(&mut self) {
        let prev = self.0.take();
        CURRENT.with(|c| *c.borrow_mut() = prev);
    }
}

/// This thread's request, if it runs one.
pub(crate) fn current() -> Option<Arc<Task>> {
    CURRENT.with(|c| c.borrow().as_ref().map(|t| t.0.clone()))
}

/// This thread goes on with its request after taking it from the thread that ran it
/// ([`Task::abandon`]).
pub(crate) fn reenter() {
    CURRENT.with(|c| {
        if let Some((t, attempt)) = c.borrow_mut().as_mut() {
            *attempt = t.attempt.load(Ordering::SeqCst);
        }
    })
}

/// `f` on this thread's request, while the request is still this thread's.
fn with_current(f: impl FnOnce(&Task)) {
    CURRENT.with(|c| {
        if let Some((t, attempt)) = c.borrow().as_ref()
            && t.attempt.load(Ordering::SeqCst) == *attempt
        {
            f(t)
        }
    })
}

/// When the conversation of this thread's request started, where the server that planned or
/// forwarded it knows ([`Task::set_conversation_time`]).
pub(crate) fn conversation_time() -> Option<i64> {
    current().and_then(|t| *lock(&t.conversation_time))
}

/// Whether this thread's request was cancelled, or taken from this thread ([`Task::abandon`]),
/// or its client left ([`Task::watch_client`]: then it is cancelled).
pub(crate) fn cancelled() -> bool {
    let due = CURRENT.with(|c| match c.borrow().as_ref() {
        None => Err(false),
        Some((t, attempt)) if t.cancelled() || t.attempt.load(Ordering::SeqCst) != *attempt => Err(true),
        Some((t, _)) => Ok(t.client_due().then(|| t.clone())),
    });
    match due {
        Err(cancelled) => cancelled,
        // (Asked outside the borrow: a cancel runs the request's hooks.)
        Ok(due) => due.is_some_and(|t| t.client_gone()),
    }
}

pub(crate) fn set_stage(stage: Stage) {
    with_current(|t| {
        let mut s = t.state();
        if s.stage != stage {
            s.stage = stage;
            s.moved();
        }
    });
}

/// This thread's request counts its time without progress on the tests' clock from now on:
/// the time it waits in a hook of theirs ([`hooked`]), and none of what it computes
/// ([`super::watch::WatchOptions::hook_clock`]).
#[cfg(test)]
pub(crate) fn hook_clock() {
    with_current(|t| t.state().hook_clock = true);
}

/// This thread's request made progress just now (a hook of the tests whose wait is work).
#[cfg(test)]
pub(crate) fn moved() {
    with_current(|t| t.state().moved());
}

/// This thread's request waits in a hook of the tests from now on (`on`), or no longer.
#[cfg(test)]
pub(crate) fn hooked(on: bool) {
    with_current(|t| t.state().hooked = on.then(Instant::now));
}

/// What this thread's request waits on now, in a few words (shown with a request that makes no
/// progress, and in `GET /v1/debug/threads`).
pub(crate) fn note(what: &'static str) {
    with_current(|t| t.state().note = what);
}

/// This thread's request waits for its model's turn behind other requests (`Some`: the
/// requests generating on it, or another one's prompt), or has it again (`None`):
/// [`crate::batch::set_wait_hook`]. A wait that begins or ends is a sign of progress: the
/// request is not stuck, it is behind requests that run.
pub(crate) fn turn_wait(w: Option<crate::batch::TurnWait>) {
    with_current(|t| {
        let mut s = t.state();
        if s.turn.is_some() != w.is_some() {
            s.moved();
        }
        s.turn = w;
    });
}

/// This thread's request runs a pass or a step on the host for want of room on its model's
/// device, `why`: [`crate::batch::set_host_hook`].
pub(crate) fn on_host(why: &str) {
    with_current(|t| t.state().host = Some(why.to_string()));
}

/// What `GET /health` and `GET /api/web/activity` tell of the requests that ran on the host
/// for want of room on the device since the server started ([`crate::batch::host_fallbacks`]):
/// how many, and the last one's reason and age in seconds (null: none).
pub(crate) fn host_fallbacks_json() -> Value {
    let (count, last) = crate::batch::host_fallbacks();
    json!({
        "count": count,
        "last": last.as_ref().map(|l| l.0.as_str()),
        "seconds_ago": last.as_ref().map(|l| l.1.as_secs()),
    })
}

pub(crate) fn set_model(model: &str) {
    with_current(|t| t.state().model = Some(model.to_string()));
}

/// The request runs on a peer.
pub(crate) fn set_peer(task: &Task, addr: &str) {
    let mut s = task.state();
    s.peer = Some(addr.to_string());
    s.stage = Stage::Generating;
    s.moved();
}

/// The peer did not take the request after all (it cannot be reached): the request is not
/// shown as running there while it waits for another machine, or for this one.
pub(crate) fn unset_peer(task: &Task) {
    let mut s = task.state();
    s.peer = None;
    s.moved();
}

pub(crate) fn set_stream(task: &Task) {
    task.stream.store(true, Ordering::Relaxed);
}

/// A download report of this thread's request's model.
#[cfg_attr(not(feature = "hf"), allow(dead_code))]
pub(crate) fn download(done: u64, total: Option<u64>) {
    with_current(|t| {
        let mut s = t.state();
        if s.stage != Stage::Downloading || s.download.is_none_or(|d| d.0 != done) {
            s.moved();
        }
        s.stage = Stage::Downloading;
        s.download = Some((done, total));
    });
}

/// Prompt progress of this thread's request.
pub(crate) fn prompt(done: usize, total: usize) {
    with_current(|t| {
        let mut s = t.state();
        if s.stage != Stage::Prompt || s.prompt != Some((done, total)) {
            s.moved();
        }
        s.stage = Stage::Prompt;
        s.prompt = Some((done, total));
    });
}

/// One token generated by this thread's request.
pub(crate) fn token() {
    with_current(|t| {
        let now = Instant::now();
        let mut s = t.state();
        s.stage = Stage::Generating;
        s.tokens += 1;
        t.total.fetch_add(1, Ordering::Relaxed);
        s.first_token.get_or_insert(now);
        s.last_token = Some(now);
        s.moved();
    });
}

/// A denoising step done by this thread's request (`total` 0 when unknown).
pub(crate) fn step(done: usize, total: usize) {
    with_current(|t| {
        let mut s = t.state();
        s.stage = Stage::Generating;
        s.step = Some((done, total));
        s.moved();
    });
}

/// The kind of request a model endpoint serves (None: not tracked).
pub(crate) fn kind_of(path: &str) -> Option<&'static str> {
    Some(match path {
        "/v1/chat/completions" | "/v1/messages" | "/v1/responses" => "chat",
        "/v1/messages/count_tokens" | "/v1/responses/input_tokens" => "count_tokens",
        "/v1/tokenize" => "tokenize",
        "/v1/detokenize" => "detokenize",
        "/v1/completions" => "completion",
        "/v1/embeddings" => "embedding",
        "/v1/rerank" => "rerank",
        "/v1/perturbations" => "perturbation",
        "/v1/systemone" | "/v1/decide" => "decision",
        "/v1/images/generations" | "/v1/images/edits" => "image",
        "/v1/audio/transcriptions" | "/v1/audio/translations" | "/v1/audio/languages" | "/v1/audio/answers" => "transcription",
        "/v1/audio/speech" => "speech",
        "/v1/audio/isolations" => "isolation",
        "/v1/audio/segments" => "vad",
        "/v1/audio/separations" => "separation",
        "/v1/images/world" | "/v1/images/depth" | "/v1/videos/depth" => "depth",
        "/v1/images/segment" => "segmentation",
        "/v1/ocr" => "ocr",
        "/v1/cua/act" => "computer-use",
        _ => return None,
    })
}

// ---- the process and the machine --------------------------------------------------------------

/// `(user + system CPU seconds, peak resident bytes)` of this process.
fn rusage() -> Option<(f64, u64)> {
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "ios"))]
    {
        unsafe extern "C" {
            fn getrusage(who: std::ffi::c_int, usage: *mut i64) -> std::ffi::c_int;
        }
        // `struct rusage` is 144 bytes on these 64-bit targets: two `timeval`s, then 14 longs.
        let mut buf = [0i64; 32];
        // SAFETY: the buffer is larger than `struct rusage` and 8-byte aligned.
        if unsafe { getrusage(0, buf.as_mut_ptr()) } != 0 {
            return None;
        }
        // `tv_usec` is 32-bit on Apple systems (then 4 bytes of padding).
        let usec = |v: i64| {
            if cfg!(any(target_os = "macos", target_os = "ios")) {
                v & 0xffff_ffff
            } else {
                v
            }
        };
        let secs = buf[0] as f64 + usec(buf[1]) as f64 * 1e-6 + buf[2] as f64 + usec(buf[3]) as f64 * 1e-6;
        // `ru_maxrss`: bytes on Apple systems, kilobytes on Linux.
        let peak = if cfg!(any(target_os = "macos", target_os = "ios")) {
            buf[4] as u64
        } else {
            buf[4] as u64 * 1024
        };
        Some((secs, peak))
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "ios")))]
    {
        None
    }
}

/// `(resident bytes, physical footprint)` of this process (the footprint on Apple systems only:
/// what Activity Monitor shows, mapped weights in the page cache excluded).
fn resident() -> (Option<u64>, Option<u64>) {
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "fullrust"))]
    {
        let kb = std::fs::read_to_string("/proc/self/status").ok().and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
        });
        (kb.map(|k| k * 1024), None)
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        unsafe extern "C" {
            fn proc_pid_rusage(pid: std::ffi::c_int, flavor: std::ffi::c_int, buffer: *mut u64) -> std::ffi::c_int;
        }
        // `struct rusage_info_v0`: a 16-byte UUID, then 10 u64s (resident size 7th, physical
        // footprint 8th).
        let mut buf = [0u64; 32];
        // SAFETY: the buffer is larger than `rusage_info_v0` (96 bytes) and 8-byte aligned.
        if unsafe { proc_pid_rusage(std::process::id() as std::ffi::c_int, 0, buf.as_mut_ptr()) } != 0 {
            return (None, None);
        }
        (Some(buf[8]), Some(buf[9]))
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "fullrust"
    )))]
    {
        (None, None)
    }
}

/// An integer `sysctl` by name (Apple systems).
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn sysctl_int(name: &std::ffi::CStr) -> Option<i64> {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            old: *mut std::ffi::c_void,
            oldlen: *mut usize,
            new: *const std::ffi::c_void,
            newlen: usize,
        ) -> std::ffi::c_int;
    }
    let mut v = [0u8; 8];
    let mut len = v.len();
    // SAFETY: `v` holds `len` bytes; nothing is written to the kernel.
    let rc = unsafe { sysctlbyname(name.as_ptr(), v.as_mut_ptr().cast(), &mut len, std::ptr::null(), 0) };
    match (rc, len) {
        (0, 4) => Some(i32::from_ne_bytes(v[..4].try_into().ok()?) as i64),
        (0, 8) => Some(i64::from_ne_bytes(v)),
        _ => None,
    }
}

/// The process: pid, CPU time and use, memory.
pub(crate) fn process_json(a: &Activity) -> Value {
    let ru = rusage();
    let (rss, footprint) = resident();
    // The descriptors open now (Linux) and how many there may be (the soft limit, where there
    // is one): a count that keeps growing is a leak.
    json!({
        "open_files": super::fdlimit::open_files(),
        "open_files_limit": super::fdlimit::limits().map(|l| l.0),
        "pid": std::process::id(),
        "cpu_seconds": ru.map(|r| (r.0 * 10.0).round() / 10.0),
        "cpu_percent": a.cpu_percent(ru.map(|r| r.0)),
        "resident": rss,
        "footprint": footprint,
        "peak_resident": ru.map(|r| r.1),
    })
}

/// How short of memory the system is, where cheap to tell (null elsewhere).
fn pressure_json() -> Value {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        // 1 normal, 2 warning, 4 critical; and the percentage of memory free.
        let level = sysctl_int(c"kern.memorystatus_vm_pressure_level");
        let free = sysctl_int(c"kern.memorystatus_level");
        json!({
            "level": match level {
                Some(1) => Some("normal"),
                Some(2) => Some("warning"),
                Some(4) => Some("critical"),
                _ => None,
            },
            "free_percent": free,
        })
    }
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "fullrust"))]
    {
        // Pressure stall information: the share of time some task waited for memory.
        match std::fs::read_to_string("/proc/pressure/memory") {
            Ok(s) => {
                let avg10 = s
                    .lines()
                    .find(|l| l.starts_with("some"))
                    .and_then(|l| l.split_whitespace().find_map(|f| f.strip_prefix("avg10=")))
                    .and_then(|v| v.parse::<f64>().ok());
                json!({ "some_avg10": avg10 })
            }
            Err(_) => Value::Null,
        }
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "linux",
        target_os = "android",
        target_os = "fullrust"
    )))]
    {
        Value::Null
    }
}

/// The machine's memory, and how short of it the system is (where cheap to tell).
pub(crate) fn machine_json() -> Value {
    let pressure = pressure_json();
    let total = crate::platform::total_memory();
    // Elsewhere than Linux the platform reports no free memory (it answers the total).
    let available = crate::platform::available_memory().filter(|a| Some(*a) != total);
    json!({
        "memory": total,
        "memory_available": available,
        "memory_headroom": crate::platform::memory_headroom().filter(|_| available.is_some()),
        "pressure": pressure,
    })
}

/// The GPU backend in use, with the memory it reports.
pub(crate) fn gpu_json() -> Value {
    match crate::gpu::active() {
        None => Value::Null,
        Some(b) => {
            let dm = b.device_memory();
            json!({
                "backend": b.name(),
                "allocated": b.allocated_memory(),
                "working_set": b.working_set(),
                "device_free": dm.map(|d| d.0),
                "device_total": dm.map(|d| d.1),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_speed_counts_each_completed_local_reply_once() {
        let a = Arc::new(Activity::new());
        let answer = |tokens, ms, peer: Option<&str>, outcome| {
            let mut r = a.start("chat", "/v1/messages", Some("org/m@a".into()), None, None, None);
            {
                let mut s = r.task.state();
                s.tokens = tokens;
                s.peer = peer.map(str::to_owned);
                let first = Instant::now();
                s.first_token = Some(first);
                s.last_token = Some(first + std::time::Duration::from_millis(ms));
            }
            r.finish(outcome, None);
        };
        answer(8, 500, None, "ok");
        answer(50, 10, None, "ok");
        answer(50, 1000, Some("other"), "ok");
        answer(50, 1000, None, "cancelled");
        answer(50, 1000, None, "error");
        assert!(a.session_rates().is_empty());
        answer(48, 1000, None, "ok");
        answer(50, 1000, None, "ok");
        assert_eq!(a.session_rates()["org/m"], (48.0, 2));
        answer(151, 1000, None, "ok");
        assert_eq!(a.session_rates()["org/m"], (49.0, 3));
        for _ in 0..130 {
            answer(27, 1000, None, "ok");
        }
        assert_eq!(a.session_rates()["org/m"], (26.0, 9));
        assert_eq!(lock(&a.decode).len(), 128);
    }

    /// A client watched ([`Task::watch_client`]) is asked once per [`CLIENT_LOOK_MS`] at most
    /// (not at every check, which comes at every token), and its leaving cancels the request;
    /// a watch that is dropped asks no more.
    #[test]
    fn a_client_that_leaves_cancels_its_request() {
        let a = Arc::new(Activity::new());
        let r = a.start("chat", "/v1/chat/completions", Some("m".into()), None, None, None);
        let _s = enter(&r.task);
        let (asked, there) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicBool::new(true)));
        let probe = |asked: &Arc<AtomicU64>, there: &Arc<AtomicBool>| -> ClientProbe {
            let (asked, there) = (asked.clone(), there.clone());
            Box::new(move || {
                asked.fetch_add(1, Ordering::Relaxed);
                there.load(Ordering::Relaxed)
            })
        };
        let watch = r.task.watch_client(probe(&asked, &there));
        let t0 = Instant::now();
        let mut checks = 0u64;
        while t0.elapsed().as_millis() < 350 {
            assert!(!cancelled());
            checks += 1;
        }
        let n = asked.load(Ordering::Relaxed);
        assert!((1..=4).contains(&n), "asked {n} times in {checks} checks");
        // Gone: the next look cancels the request.
        there.store(false, Ordering::Relaxed);
        while !cancelled() {
            assert!(t0.elapsed().as_secs() < 10, "not cancelled");
        }
        assert!(r.task.cancelled());
        // A dropped watch is asked no more.
        let r = a.start("chat", "/v1/chat/completions", Some("m".into()), None, None, None);
        let _s = enter(&r.task);
        drop(watch);
        let (asked, there) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicBool::new(false)));
        drop(r.task.watch_client(probe(&asked, &there)));
        let t0 = Instant::now();
        while t0.elapsed().as_millis() < 250 {
            assert!(!cancelled());
        }
        assert_eq!(asked.load(Ordering::Relaxed), 0);
    }

    /// A request waiting for its model's turn says so, and what for.
    #[test]
    fn a_turn_wait_is_reported() {
        use crate::batch::TurnWait;
        let a = Arc::new(Activity::new());
        let r = a.start("chat", "/v1/chat/completions", Some("m".into()), None, None, None);
        let _s = enter(&r.task);
        prompt(1024, 4096);
        assert_eq!(a.requests()[0].to_json()["turn"], Value::Null);
        let seq = a.requests()[0].seq;
        turn_wait(Some(TurnWait::Decoding(3)));
        let j = a.requests()[0].to_json();
        assert_eq!(j["turn"], json!({"waiting_for": "decoding", "requests": 3}));
        assert_eq!(j["stage"], "prompt");
        assert!(a.requests()[0].seq > seq, "a wait that begins is a sign of progress");
        turn_wait(Some(TurnWait::Job));
        assert_eq!(a.requests()[0].to_json()["turn"], json!({"waiting_for": "job"}));
        turn_wait(None);
        assert_eq!(a.requests()[0].turn, None);
    }

    /// A request waiting for room in the device's memory says how many requests of its model
    /// run and hold it: not the ones that wait as it does, nor another model's.
    #[test]
    fn a_wait_for_room_counts_the_requests_that_hold_it() {
        use crate::batch::TurnWait;
        let a = Arc::new(Activity::new());
        let start = |m: &str| a.start("chat", "/v1/chat/completions", Some(m.into()), None, None, None);
        let (r0, r1, r2, r3) = (start("m"), start("m"), start("m"), start("other"));
        for (r, w) in [(&r0, None), (&r1, Some(TurnWait::Room)), (&r2, Some(TurnWait::Room)), (&r3, None)] {
            let _s = enter(&r.task);
            prompt(8, 16);
            turn_wait(w);
        }
        let turns: Vec<Value> = a.requests().iter().map(|r| r.to_json()["turn"].clone()).collect();
        let room = json!({"waiting_for": "room", "requests": 1});
        assert_eq!(turns, [Value::Null, room.clone(), room, Value::Null]);
        // (The watchdog's view carries it too.)
        assert_eq!(a.watched()[2].1.room_holders, 1);
        drop(r0);
        assert_eq!(a.requests()[0].to_json()["turn"], json!({"waiting_for": "room", "requests": 0}));
    }

    #[test]
    fn tasks_report_and_cancel() {
        let a = Arc::new(Activity::new());
        let mut r = a.start(
            "chat",
            "/v1/chat/completions",
            Some("m".into()),
            Some("127.0.0.1:5".into()),
            None,
            None,
        );
        {
            let _s = enter(&r.task);
            prompt(5, 10);
            assert_eq!(a.requests()[0].stage, Stage::Prompt);
            token();
            token();
            assert!(!cancelled());
            let hit = Arc::new(AtomicBool::new(false));
            let h = hit.clone();
            current().unwrap().on_cancel(Box::new(move || h.store(true, Ordering::Relaxed)));
            assert!(a.cancel(&r.task.id));
            assert!(cancelled() && hit.load(Ordering::Relaxed));
        }
        assert!(!cancelled(), "the scope restores the thread's request");
        let i = &a.requests()[0];
        assert_eq!(
            (i.tokens, i.stage, i.model.as_deref(), i.cancelling),
            (2, Stage::Generating, Some("m"), true)
        );
        assert!(!a.cancel("req-999"));
        r.finish("ok", Some(200));
        drop(r);
        assert!(a.requests().is_empty());
        assert_eq!(a.recent()[0]["outcome"], "cancelled");
        assert_eq!(a.counters(), (1, 1));
        let r = a.start("image", "/v1/images/generations", Some("sd".into()), None, None, None);
        assert_eq!(a.cancel_model("sd"), 1);
        assert!(r.task.cancelled());
        assert!(process_json(&a)["pid"].is_u64());
        assert!(machine_json().is_object());
    }
}
