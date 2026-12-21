//! Requests that make no progress ([`WatchOptions`]; docs/cluster.md, "A member that accepts a
//! request and produces nothing").
//!
//! Every tracked request counts its signs of progress (`super::activity`: a stage begun, prompt
//! tokens read, a token, bytes fetched). One thread of the server (`start`) looks every second
//! at those of the kinds that report each token (`reports`):
//!
//! - a request that **runs here** and shows none for longer than its stage's limit is marked as
//!   stuck: logged once with what it waits on, shown so in the status (`stalled`), and, when
//!   nothing of its answer was sent and another machine can take it, handed over
//!   ([`super::Api`]'s `run`);
//! - a request **sent on to another machine** is watched through what that machine says of it
//!   in its state (`work` of its `GET /v1/cluster`, read at each poll) and through the bytes of
//!   its answer: without progress for longer than the limit, its connection is ended, and the
//!   request runs on the next machine when nothing of the answer went out, or ends with an
//!   error event when part of it did (`super::peer::Peers::forward`).
//!
//! No limit is on a request's whole time: a generation that goes on producing tokens is never
//! cut, however long it takes.

use super::{Api, activity};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

/// Locks `m` (a poisoned lock is taken all the same): what the server's own state is locked
/// with ([`super::peer`], [`super::cluster`], [`super::registry`], [`super::activity`]).
///
/// In the tests, a lock that is not had after a minute is a panic that says where it was
/// asked for and what the threads are doing: a lock taken twice by one thread
/// (`std::sync::Mutex` is never given back then: the fault that stopped a server at `GET
/// /health`), or two threads each waiting for the other's, ends the test with its place instead
/// of hanging it.
#[track_caller]
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    #[cfg(test)]
    {
        lock_within(m, Duration::from_secs(60))
    }
    #[cfg(not(test))]
    {
        m.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(test)]
#[track_caller]
fn lock_within<T>(m: &Mutex<T>, wait: Duration) -> MutexGuard<'_, T> {
    let t0 = Instant::now();
    let mut tries = 0u32;
    loop {
        match m.try_lock() {
            Ok(g) => return g,
            Err(std::sync::TryLockError::Poisoned(p)) => return p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
        if t0.elapsed() > wait {
            let threads = spots().try_lock().map(|s| s.len()).unwrap_or(0);
            panic!(
                "a lock asked for at {} was not had after {:.1} s: locked twice by this thread, or held by a thread that waits for this one ({threads} threads say what they do: GET /v1/debug/threads)",
                std::panic::Location::caller(),
                wait.as_secs_f64()
            );
        }
        tries += 1;
        if tries < 64 {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_micros(100));
        }
    }
}

/// The limits of [`super::ServerOptions::watch`]: how long a request may go without a sign of
/// progress, by what it is doing. None: no limit.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct WatchOptions {
    /// A request sent on to another machine that this machine never says it has (key
    /// `stall_accept`, seconds; default 30): the connection was taken, the request was not.
    pub accept: Option<Duration>,
    /// Before the first token, once the model is loaded: reading the prompt, and the first
    /// token (key `stall_first`; default 180). Prompt tokens read are progress.
    pub first: Option<Duration>,
    /// Between two tokens (key `stall_token`; default 120).
    pub token: Option<Duration>,
    /// A download or a load that reports nothing new (key `stall_load`; default 1800: a load
    /// says nothing while it reads the weights).
    pub load: Option<Duration>,
    /// How many more machines a request that made no progress is tried on, when nothing of its
    /// answer was sent (key `failover`; default 2, 0: none, the request ends with an error).
    pub failover: usize,
    /// How long a machine that made no progress is avoided while another can take the request
    /// (key `suspect`, seconds; default 60, doubled each time in a row up to sixteen times).
    pub suspect: Duration,
    /// For the tests whose limits are a few seconds: a request's time without progress is the
    /// time it waits in a hook of theirs ([`hook`]), not the time on the clock. A tiny model's
    /// token takes milliseconds, and seconds on a machine that is busy enough: with this, a
    /// limit is passed where a test makes a request wait and nowhere else, at any speed.
    #[cfg(test)]
    pub(crate) hook_clock: bool,
    /// For the tests of a waiting request that moves ([`super::peer::Peers::offload`]): the
    /// tokens per second this server takes every answer of every machine to run at, instead
    /// of what was measured. A tiny model measures thousands on an idle machine and three on
    /// a busy one, and "it would start here soon" is then true or false by the machine.
    #[cfg(test)]
    pub(crate) offload_speed: Option<f64>,
}

impl Default for WatchOptions {
    fn default() -> Self {
        let s = |n| Some(Duration::from_secs(n));
        WatchOptions {
            accept: s(30),
            first: s(180),
            token: s(120),
            load: s(1800),
            failover: 2,
            suspect: Duration::from_secs(60),
            #[cfg(test)]
            hook_clock: false,
            #[cfg(test)]
            offload_speed: None,
        }
    }
}

impl WatchOptions {
    /// Sets one of the keys; false when `key` is not one of them.
    pub(crate) fn set(&mut self, key: &str, value: &str) -> anyhow::Result<bool> {
        let secs = || -> anyhow::Result<Option<Duration>> {
            match value {
                "" | "0" | "off" | "none" | "never" => Ok(None),
                v => match v.parse::<f64>() {
                    Ok(s) if s > 0.0 && s.is_finite() => Ok(Some(Duration::from_secs_f64(s))),
                    _ => anyhow::bail!("{key}: expected seconds > 0 (0 or off: no limit), got {v:?}"),
                },
            }
        };
        match key {
            "stall_accept" => self.accept = secs()?,
            "stall_first" => self.first = secs()?,
            "stall_token" => self.token = secs()?,
            "stall_load" => self.load = secs()?,
            "failover" => {
                self.failover = match value {
                    "off" | "none" => 0,
                    v => v
                        .parse()
                        .map_err(|_| anyhow::anyhow!("failover: expected a number of machines (0: none), got {v:?}"))?,
                }
            }
            "suspect" => {
                self.suspect = secs()?.ok_or_else(|| anyhow::anyhow!("suspect: expected seconds > 0, got {value:?}"))?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The limit for a request at `stage` ([`activity::Stage::as_str`]) that has produced
    /// `tokens` tokens (or steps).
    pub(crate) fn limit(&self, stage: &str, tokens: u64) -> Option<Duration> {
        match stage {
            "downloading" | "loading" => self.load,
            // (It waits for requests that run: what counts is whether those move.)
            "queued" => match (self.first, self.token) {
                (Some(a), Some(b)) => Some(a.max(b)),
                _ => None,
            },
            _ if tokens > 0 => self.token,
            _ => self.first,
        }
    }

    /// How often the requests are looked at: a second, less when a limit is shorter.
    fn tick(&self) -> Duration {
        [self.accept, self.first, self.token, self.load]
            .into_iter()
            .flatten()
            .map(|d| d / 4)
            .fold(Duration::from_secs(1), Duration::min)
            .max(Duration::from_millis(20))
    }
}

/// The kinds of request whose progress is timed: those that report every token. The others say
/// nothing while they compute, or (an image's steps) at intervals that can be minutes on a
/// slow machine, and are not taken as stuck for it.
pub(crate) fn reports(kind: &str) -> bool {
    matches!(kind, "chat" | "completion")
}

// ---- what each thread is doing ---------------------------------------------------------------

struct Spot {
    thread: String,
    what: String,
    since: Instant,
}

fn spots() -> &'static Mutex<HashMap<std::thread::ThreadId, Vec<Spot>>> {
    static SPOTS: OnceLock<Mutex<HashMap<std::thread::ThreadId, Vec<Spot>>>> = OnceLock::new();
    SPOTS.get_or_init(Default::default)
}

/// Says what this thread does until the guard drops (`GET /v1/debug/threads`, and the log of a
/// request that makes no progress). Never a prompt, a key or a secret: a method and a path, a
/// member's name, a stage.
pub(crate) fn at(what: impl Into<String>) -> At {
    let t = std::thread::current();
    lock(spots()).entry(t.id()).or_default().push(Spot {
        thread: t.name().unwrap_or("-").to_string(),
        what: what.into(),
        since: Instant::now(),
    });
    At(())
}

pub(crate) struct At(());

impl Drop for At {
    fn drop(&mut self) {
        let id = std::thread::current().id();
        let mut s = lock(spots());
        if let Some(v) = s.get_mut(&id) {
            v.pop();
            if v.is_empty() {
                s.remove(&id);
            }
        }
    }
}

/// What the threads of this process that said so are doing, the longest at it first: `thread`
/// (its name), `doing` (outermost first), `secs`.
fn spots_json() -> Vec<Value> {
    let s = lock(spots());
    let mut rows: Vec<(f64, Value)> = s
        .values()
        .filter_map(|v| {
            let last = v.last()?;
            let secs = last.since.elapsed().as_secs_f64();
            Some((
                secs,
                json!({
                    "thread": last.thread,
                    "doing": v.iter().map(|x| x.what.as_str()).collect::<Vec<_>>(),
                    "secs": (secs * 10.0).round() / 10.0,
                }),
            ))
        })
        .collect();
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    rows.into_iter().map(|r| r.1).collect()
}

/// `GET /v1/debug/threads` (an admin's): the requests in flight with their stage, what each
/// waits on and how long it has made no progress, and what the server's threads are doing. It
/// reads nothing but the request list and the threads' own notes, so it answers while another
/// part of the server is stuck.
pub(crate) fn threads_json(api: &Api) -> Value {
    json!({
        "object": "debug.threads",
        "requests": api.activity.requests().iter().map(|r| {
            let mut v = r.to_json();
            // (Who asked is not this page's to say again.)
            if let Some(o) = v.as_object_mut() {
                o.remove("client");
                o.remove("user_agent");
            }
            v
        }).collect::<Vec<_>>(),
        "threads": spots_json(),
        "limits": limits_json(&api.opts.watch),
    })
}

pub(crate) fn limits_json(o: &WatchOptions) -> Value {
    let s = |d: Option<Duration>| d.map(|d| d.as_secs_f64());
    json!({
        "stall_accept": s(o.accept),
        "stall_first": s(o.first),
        "stall_token": s(o.token),
        "stall_load": s(o.load),
        "failover": o.failover,
        "suspect": o.suspect.as_secs_f64(),
    })
}

// ---- the watch ---------------------------------------------------------------------------------

/// Starts the thread that looks at the requests ([`tick`]); it ends with the server.
pub(crate) fn start(api: &Arc<Api>) {
    let (weak, every) = (Arc::downgrade(api), api.opts.watch.tick());
    let _ = std::thread::Builder::new().name("oxinfer-watch".into()).spawn(move || {
        loop {
            std::thread::sleep(every);
            let Some(api) = weak.upgrade() else { return };
            tick(&api);
        }
    });
}

/// One look: the requests that run here ([`local`]), and those sent on to other machines
/// ([`super::peer::Peers::watch`]).
pub(crate) fn tick(api: &Arc<Api>) {
    local(api);
    api.peers.watch(&api.opts.watch);
}

/// The requests that run here: one that made no progress for longer than its stage's limit is
/// marked as stuck and logged once, with what it waits on; one that moves again is said to.
fn local(api: &Api) {
    let o = &api.opts.watch;
    for (task, r, idle) in api.activity.watched() {
        if r.peer.is_some() || !reports(r.kind) {
            continue;
        }
        // (One waiting for its model's turn is behind requests that run: those are the ones
        // looked at.)
        let stuck = r.turn.is_none() && o.limit(r.stage.as_str(), r.tokens).is_some_and(|l| idle > l.as_secs_f64());
        if !task.set_stalled(stuck) {
            continue;
        }
        let model = r.model.as_deref().unwrap_or("?");
        // A split model whose other half says nothing: the split is ended (its requests end
        // with an error, and the next one sets a split up again with whoever can take it),
        // instead of waiting out the link's own half hour.
        if stuck
            && r.stage != activity::Stage::Queued
            && api
                .cluster
                .auto
                .fail_front(super::learn::base_model(model), "the request it runs made no progress")
        {
            eprintln!("[WARNING: {model}: its split is ended: {} made no progress for {idle:.0} s]", r.id);
        }
        if stuck {
            let on = if r.note.is_empty() {
                String::new()
            } else {
                format!(", {}", r.note)
            };
            eprintln!(
                "[WARNING: {} ({}, {model}) has made no progress for {idle:.0} s: {}{on}; its thread: {}. \
                 GET /v1/debug/threads lists what every thread waits on]",
                r.id,
                r.kind,
                r.stage.as_str(),
                thread_of(&r.id)
            );
        } else if api.opts.log {
            eprintln!("[{} ({}, {model}) makes progress again]", r.id, r.kind);
        }
    }
}

/// What the thread that runs request `id` last said it does (the threads name their request).
fn thread_of(id: &str) -> String {
    let s = lock(spots());
    s.values()
        .filter(|v| v.iter().any(|x| x.what.contains(id)))
        .filter_map(|v| v.last().map(|x| format!("{} ({:.0} s)", x.what, x.since.elapsed().as_secs_f64())))
        .next()
        .unwrap_or_else(|| "unknown".into())
}

// ---- a streamed answer, before and after its first part ---------------------------------------

/// What separates the bytes of a streamed answer that may go out before it is known whether
/// the machine that writes it makes progress, from those that are the answer.
///
/// Of a server-sent event stream: comment lines (`: loading qwen`), `event: ping` and `event:
/// progress` go out as they come (they keep the client's connection alive, and commit to
/// nothing). The opening that carries no text (a chat completion's first chunk with the role
/// alone, Anthropic's `message_start`) is held back. The first event that is neither is the
/// answer's first part: from then on everything goes out as it comes, and the answer cannot be
/// started again on another machine. Any other stream is the answer from its first byte. So is
/// one that has sent [`GATE_HOLD`] bytes without an answer's part (not an opening any server
/// writes: the bytes are not held without bound).
pub(crate) struct Gate {
    events: bool,
    buf: Vec<u8>,
    /// The bytes of `buf` already searched for an event's end (less the last one, which may be
    /// the first half of one).
    scanned: usize,
    held: Vec<u8>,
    /// Part of the answer went out.
    pub committed: bool,
}

/// The most bytes a [`Gate`] holds back before it takes the stream for the answer.
pub(crate) const GATE_HOLD: usize = 1 << 20;

/// One event of a server-sent event stream.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Event {
    /// A comment, a ping, a progress report: commits to nothing.
    Alive,
    /// The stream's opening, without any of the answer.
    Opening,
    Answer,
}

fn classify(event: &[u8]) -> Event {
    let text = String::from_utf8_lossy(event);
    let mut data = None;
    let mut name = None;
    let mut any = false;
    for line in text.lines().filter(|l| !l.is_empty()) {
        if line.starts_with(':') {
            continue;
        }
        any = true;
        if let Some(n) = line.strip_prefix("event:") {
            name = Some(n.trim().to_string());
        } else if let Some(d) = line.strip_prefix("data:") {
            data = Some(d.trim().to_string());
        }
    }
    if !any {
        return Event::Alive;
    }
    match name.as_deref() {
        Some("ping" | "progress") => return Event::Alive,
        Some("message_start") => return Event::Opening,
        Some(_) => return Event::Answer,
        None => {}
    }
    let Some(v) = data.and_then(|d| serde_json::from_str::<Value>(&d).ok()) else {
        return Event::Answer;
    };
    // A chat completion's first chunk: the role, and no text.
    let opening = v.get("object").and_then(Value::as_str) == Some("chat.completion.chunk")
        && v.get("usage").is_none_or(Value::is_null)
        && v.get("choices").and_then(Value::as_array).is_some_and(|c| {
            !c.is_empty()
                && c.iter().all(|c| {
                    c.get("finish_reason").is_none_or(Value::is_null)
                        && c.get("delta").and_then(Value::as_object).is_some_and(|d| {
                            d.iter().all(|(k, v)| match k.as_str() {
                                "role" => true,
                                "content" => v.is_null() || v.as_str() == Some(""),
                                _ => v.is_null(),
                            })
                        })
                })
        });
    if opening { Event::Opening } else { Event::Answer }
}

impl Gate {
    /// `events`: the stream is server-sent events. `hold`: nothing is to be committed before
    /// the answer's first part (false: everything goes out as it comes, as without a gate).
    pub fn new(events: bool, hold: bool) -> Gate {
        Gate {
            events,
            buf: Vec::new(),
            scanned: 0,
            held: Vec::new(),
            committed: !hold,
        }
    }

    /// Takes bytes of the stream and writes to `sink` those that may go out now. Returns
    /// whether the sink still takes bytes, and whether part of the answer was among them.
    pub fn push(&mut self, bytes: &[u8], sink: &mut dyn FnMut(&[u8]) -> bool) -> (bool, bool) {
        if self.committed {
            // (Still told apart: a comment is not the answer moving.)
            let alive = self.events_alive(bytes);
            return (sink(bytes), !alive && !bytes.is_empty());
        }
        if !self.events {
            self.committed = true;
            return (sink(bytes), !bytes.is_empty());
        }
        self.buf.extend_from_slice(bytes);
        let mut ok = true;
        // (From where the last search ended: a long event is searched once, not per piece.)
        while let Some(end) = find(&self.buf[self.scanned..], b"\n\n").map(|i| i + self.scanned) {
            self.scanned = 0;
            let event: Vec<u8> = self.buf.drain(..end + 2).collect();
            match classify(&event) {
                Event::Alive => ok &= sink(&event),
                Event::Opening => self.held.extend_from_slice(&event),
                Event::Answer => return self.commit(event, ok, sink),
            }
        }
        self.scanned = self.buf.len().saturating_sub(1);
        if self.held.len() + self.buf.len() > GATE_HOLD {
            return self.commit(Vec::new(), ok, sink);
        }
        (ok, false)
    }

    /// The answer starts with `event`: what was held goes out before it, and what follows it.
    fn commit(&mut self, event: Vec<u8>, ok: bool, sink: &mut dyn FnMut(&[u8]) -> bool) -> (bool, bool) {
        self.committed = true;
        let mut out = std::mem::take(&mut self.held);
        out.extend_from_slice(&event);
        out.append(&mut self.buf);
        self.scanned = 0;
        (ok && sink(&out), true)
    }

    /// Whether `bytes`, of a committed stream, are only comments and pings.
    fn events_alive(&self, bytes: &[u8]) -> bool {
        self.events && (bytes.split(|b| *b == b'\n').all(|l| l.is_empty() || l.starts_with(b":")) || bytes.starts_with(b"event: ping"))
    }

    /// The stream ended: what was held back goes out (it ended without an answer's part, and
    /// is whole as it is).
    pub fn finish(&mut self, sink: &mut dyn FnMut(&[u8]) -> bool) -> bool {
        let mut out = std::mem::take(&mut self.held);
        out.append(&mut self.buf);
        self.committed = true;
        out.is_empty() || sink(&out)
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

// ---- for the tests: a generation that stops ---------------------------------------------------

/// Where a test makes this server's requests stop ([`Hang`]).
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Point {
    /// A request another server sent on, before it is listed here.
    Accept,
    /// The model's load (the request says it loads, for as long).
    Load,
    /// With the model loaded and a session taken, before the first token.
    Generate,
    /// At each token.
    Token,
}

/// What a test has this server's chat requests do: wait at a point for some time or until
/// released, hearing a cancel or not (a thread that waits on a lock hears nothing).
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hang {
    pub at: Point,
    /// At [`Point::Token`]: from this token on (0: every token).
    pub after: u64,
    /// None: until released.
    pub wait: Option<Duration>,
    /// It does not end when the request is cancelled.
    pub deaf: bool,
    /// The wait is work: the request moves all along (one that holds a session and is not
    /// stuck, for as long as a test needs it to). It says so every few milliseconds, and on
    /// the tests' clock ([`WatchOptions::hook_clock`]) the wait counts for no time at all.
    pub busy: bool,
}

#[cfg(test)]
pub(crate) fn hook(api: &Api, at: Point, tokens: u64) {
    if api.opts.watch.hook_clock {
        activity::hook_clock();
    }
    let Some(h) = *lock(&api.hang) else { return };
    if h.at != at || (at == Point::Token && tokens < h.after) {
        return;
    }
    let _at = self::at(format!("test: waiting at {at:?}"));
    activity::note("a test's hook");
    if at == Point::Load {
        activity::set_stage(activity::Stage::Loading);
    }
    activity::hooked(!h.busy);
    api.hung.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let t0 = Instant::now();
    loop {
        if h.wait.is_some_and(|w| t0.elapsed() >= w) || lock(&api.hang).is_none() || (!h.deaf && activity::cancelled()) {
            api.hung.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            activity::hooked(false);
            return;
        }
        if h.busy {
            activity::moved();
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(gate: &mut Gate, parts: &[&str]) -> (String, Vec<bool>) {
        let mut out = Vec::new();
        let mut moved = Vec::new();
        for p in parts {
            let (ok, m) = gate.push(p.as_bytes(), &mut |b| {
                out.extend_from_slice(b);
                true
            });
            assert!(ok);
            moved.push(m);
        }
        (String::from_utf8(out).unwrap(), moved)
    }

    /// What goes out before the answer's first part: comments and pings, never the opening.
    #[test]
    fn the_opening_is_held_until_the_answer_begins() {
        let role = "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"logprobs\":null,\"finish_reason\":null}]}\n\n";
        let text = "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"},\"finish_reason\":null}]}\n\n";
        let mut g = Gate::new(true, true);
        // (Events cut anywhere, as a connection delivers them.)
        let (out, moved) = run(&mut g, &[&role[..20], &role[20..], ": loading m\n\n", ": waiting"]);
        assert_eq!(out, ": loading m\n\n");
        assert_eq!(moved, [false, false, false, false]);
        assert!(!g.committed);
        let (out, moved) = run(&mut g, &[": m is busy\n\n", text, ": late\n\n", text]);
        assert_eq!(out, format!(": waiting: m is busy\n\n{role}{text}: late\n\n{text}"));
        assert_eq!(moved, [false, true, false, true]);
        assert!(g.committed);
        // Anthropic's: the message's start is held, pings pass, a content block is the answer.
        let start = "event: message_start\ndata: {\"type\":\"message_start\"}\n\n";
        let ping = "event: ping\ndata: {\"type\": \"ping\"}\n\n";
        let block = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0}\n\n";
        let mut g = Gate::new(true, true);
        assert_eq!(run(&mut g, &[start, ping]), (ping.to_string(), vec![false, false]));
        assert_eq!(run(&mut g, &[block, ping]), (format!("{start}{block}{ping}"), vec![true, false]));
        // An error, a tool call, the end and a completion's text are the answer; a progress
        // event is not.
        for e in [
            "data: {\"error\":{\"message\":\"x\"}}\n\n",
            "data: [DONE]\n\n",
            "data: {\"object\":\"text_completion\",\"choices\":[{\"text\":\"a\"}]}\n\n",
            "data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"delta\":{\"tool_calls\":[{}]}}]}\n\n",
            "data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"delta\":{\"reasoning_content\":\"t\"}}]}\n\n",
            "event: error\ndata: {}\n\n",
        ] {
            assert_eq!(classify(e.as_bytes()), Event::Answer, "{e}");
        }
        assert_eq!(classify(b"event: progress\ndata: {\"stage\":\"prompt\"}\n\n"), Event::Alive);
        // A stream that ends without an answer goes out whole; one that is not events, or is
        // not held, goes out as it comes.
        let mut g = Gate::new(true, true);
        assert_eq!(run(&mut g, &[role]).0, "");
        let mut out = Vec::new();
        assert!(g.finish(&mut |b| {
            out.extend_from_slice(b);
            true
        }));
        assert_eq!(out, role.as_bytes());
        let mut g = Gate::new(false, true);
        assert_eq!(run(&mut g, &["RIFF"]), ("RIFF".to_string(), vec![true]));
        let mut g = Gate::new(true, false);
        assert_eq!(run(&mut g, &[role, ": c\n\n"]), (format!("{role}: c\n\n"), vec![true, false]));
    }

    /// The tests' lock: one that is never given back is a panic that names its place.
    #[test]
    fn a_lock_taken_twice_is_found() {
        let m = Mutex::new(1);
        // Had at once when free, and after a holder lets go.
        assert_eq!(*lock_within(&m, Duration::from_millis(200)), 1);
        let twice = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _held = lock_within(&m, Duration::from_millis(200));
            // (What a helper that locks the same state does to its caller.)
            let _again = lock_within(&m, Duration::from_millis(200));
        }));
        let msg = twice.unwrap_err().downcast::<String>().unwrap();
        assert!(msg.contains("watch.rs") && msg.contains("locked twice"), "{msg}");
        // (The panic poisoned nothing that matters: the lock is taken as before.)
        assert_eq!(*lock(&m), 1);
    }

    #[test]
    fn limits_and_their_keys() {
        let mut o = WatchOptions::default();
        assert_eq!(o.limit("generating", 0), Some(Duration::from_secs(180)));
        assert_eq!(o.limit("prompt", 0), Some(Duration::from_secs(180)));
        assert_eq!(o.limit("generating", 3), Some(Duration::from_secs(120)));
        assert_eq!(o.limit("loading", 0), Some(Duration::from_secs(1800)));
        assert_eq!(o.limit("queued", 0), Some(Duration::from_secs(180)));
        assert!(o.set("stall_token", "0.5").unwrap() && o.set("stall_first", "off").unwrap());
        assert_eq!((o.token, o.first), (Some(Duration::from_millis(500)), None));
        assert_eq!(o.limit("queued", 0), None);
        assert_eq!(o.tick(), Duration::from_millis(125));
        assert!(o.set("failover", "0").unwrap() && o.set("suspect", "5").unwrap());
        assert_eq!((o.failover, o.suspect), (0, Duration::from_secs(5)));
        assert!(o.set("stall_load", "-1").is_err() && o.set("suspect", "0").is_err());
        assert!(!o.set("listen", "x").unwrap());
        assert!(reports("chat") && reports("completion") && !reports("image") && !reports("embedding"));
    }

    #[test]
    fn threads_say_what_they_do() {
        // (A label of this test's own: another test's thread may be at a real route.)
        let outer = at("GET /v1/threads-test");
        {
            let _inner = at("waiting for member spark");
            let mine = spots_json()
                .into_iter()
                .find(|v| v["doing"][0] == "GET /v1/threads-test")
                .expect("this thread is listed");
            assert_eq!(mine["doing"], json!(["GET /v1/threads-test", "waiting for member spark"]));
        }
        assert!(spots_json().iter().any(|v| v["doing"] == json!(["GET /v1/threads-test"])));
        drop(outer);
        assert!(!spots_json().iter().any(|v| v["doing"][0] == "GET /v1/threads-test"));
    }
}
