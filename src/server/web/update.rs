//! The web GUI's release check and one-click update (`GET` / `POST /api/web/update`).
//!
//! The check reads the latest release (`update::latest_from`: GitHub's release API, an anonymous
//! GET that carries nothing about this machine or its user; or [`super::super::ServerOptions::update_feed`]
//! / `$OXINFER_UPDATE_FEED`) at most once every [`CHECK_EVERY`] (every [`RETRY_AFTER`] after a
//! failure), in the background: the first GET answers `"state": "checking"` and starts it, the
//! next ones answer from memory. With the default source the answer is also kept in the cache
//! directory (`update-release.json`, like `--auto-update`'s stamp), so restarts do not ask again.
//! `update_check=0` (`--no-update-check`) makes no request at all.
//!
//! A server that is the oxinfer program also asks by itself ([`poll`], from a thread that
//! [`allow_self_update`] starts): the same check, the same stamp, the same budget of one request
//! per [`CHECK_EVERY`]. When the release is newer and can be installed here, the server installs
//! it once it is idle and restarts into it: outside a cluster from that thread, after
//! [`Pace::quiet`] without a request; in a cluster through the members' one-at-a-time update
//! (`cluster::auto`, which reads [`published_release`]). `auto_update=0` (`--no-auto-update`)
//! leaves the check and the GUI's button and installs nothing unasked.
//!
//! The update downloads the release's archive for this platform, replaces the running executable
//! (`update::install`) and restarts into it through the [`Restart`] given to
//! [`allow_self_update`] (`oxinfer web` gives one: the same arguments on the same address).
//! Without that call (an application embedding the library or the C API, whose executable is not
//! oxinfer's) nothing is replaced and the GUI shows the command `oxinfer --update`. Refused while
//! a download, a model load or a request runs.

use super::{Api, ApiError, ApiResult, Output, WebState, json_ok, lock};
use serde_json::{Value, json};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

/// The least time between two release checks (`update::AUTO_INTERVAL`: GitHub allows 60
/// unauthenticated requests an hour per address). Each check is put off by a random part of
/// [`Pace::jitter`] more, so that the members of a cluster do not all ask at once.
#[cfg_attr(not(feature = "update"), allow(dead_code))]
pub const CHECK_EVERY: Duration = Duration::from_secs(3600);
/// The least time before another check after a failed one.
#[cfg_attr(not(feature = "update"), allow(dead_code))]
pub const RETRY_AFTER: Duration = Duration::from_secs(30 * 60);

/// The environment variable that tells a restarted `oxinfer web` the address it listened on
/// (it then listens there again, and opens no browser).
pub const RESTART_ENV: &str = "OXINFER_WEB_RESTART";

/// Starts the new executable (its path) in place of this process after `POST /api/web/update`
/// installed it: on Unix by `exec`, so it returns only on failure; elsewhere by starting it and
/// exiting. An error is reported in the update's status ("restart oxinfer to use it").
pub type Restart = Box<dyn Fn(&Path) -> anyhow::Result<()> + Send + Sync>;

/// What installs an update in place of [`update_now`] (tests): the job's last state.
#[cfg_attr(not(feature = "update"), allow(dead_code))]
pub(crate) type Updater = Arc<dyn Fn(&Arc<Api>) -> Value + Send + Sync>;

/// The intervals of the update a server makes by itself ([`poll`]).
#[cfg_attr(not(feature = "update"), allow(dead_code))]
struct Pace {
    /// How often [`poll`] runs.
    tick: Duration,
    /// The first check is not made before this (and up to twice this) after the start.
    first: Duration,
    /// Each check is put off by a random time below this.
    jitter: Duration,
    /// Outside a cluster: how long no request must have run or ended before the restart, which
    /// drops the loaded models (not between two turns of a conversation).
    quiet: Duration,
    /// Not again before this after an update that did not end in a restart.
    retry: Duration,
}

#[cfg_attr(not(feature = "update"), allow(dead_code))]
impl Pace {
    /// `fast`: the short intervals of the tests (`ClusterOptions::fast`).
    fn of(fast: bool) -> Pace {
        let (ms, s) = (Duration::from_millis, Duration::from_secs);
        if fast {
            Pace {
                tick: ms(50),
                first: ms(0),
                jitter: ms(0),
                quiet: ms(400),
                retry: CHECK_EVERY,
            }
        } else {
            Pace {
                tick: s(5),
                first: s(30),
                jitter: s(600),
                quiet: s(300),
                retry: CHECK_EVERY,
            }
        }
    }
}

/// A random time below `d`.
#[cfg_attr(not(feature = "update"), allow(dead_code))]
fn random_below(d: Duration) -> Duration {
    use std::hash::{BuildHasher, Hasher};
    // (A fresh `RandomState` is keyed at random; no generator is needed for one number.)
    let r = std::collections::hash_map::RandomState::new().build_hasher().finish();
    d.mul_f64((r >> 11) as f64 / (1u64 << 53) as f64)
}

/// Where the update a server makes by itself is ([`poll`]).
#[derive(Default)]
#[cfg_attr(not(feature = "update"), allow(dead_code))]
struct Poll {
    /// When the first check may start.
    first: Option<Instant>,
    /// When the server was last seen with work, and the requests it had served by then.
    last_busy: Option<Instant>,
    served: (u64, u64),
    /// The release whose finding was logged.
    told: Option<String>,
    next_try: Option<Instant>,
    /// `off`, `current`, `waiting`, `blocked`, `cluster`, `updating`, `failed`.
    state: &'static str,
    note: Option<String>,
}

/// What the last check found.
#[derive(Default)]
#[cfg_attr(not(feature = "update"), allow(dead_code))]
struct Check {
    checking: bool,
    /// When the answer was obtained, and when the next check may start.
    checked: Option<SystemTime>,
    next: Option<Instant>,
    latest: Option<String>,
    url: Option<String>,
    newer: bool,
    /// Why the latest release cannot be installed here (no binary for this platform, a
    /// directory the executable cannot be replaced in).
    cannot: Option<String>,
    error: Option<String>,
}

/// The update state of a [`WebState`].
#[cfg_attr(not(feature = "update"), allow(dead_code))]
pub(super) struct Updates {
    enabled: bool,
    /// [`super::super::ServerOptions::auto_update`].
    auto: bool,
    fast: bool,
    feed: Option<String>,
    check: Arc<Mutex<Check>>,
    poll: Mutex<Poll>,
    updater: Mutex<Option<Updater>>,
    /// The update started from the GUI: `state` (`checking`, `downloading`, `restarting`,
    /// `updated`, `up_to_date`, `error`), `version`, `message`, `error`, `started`.
    job: Mutex<Option<Arc<Mutex<Value>>>>,
    /// Set by [`allow_self_update`]: this process is the oxinfer program.
    restart: OnceLock<Option<Restart>>,
}

impl Updates {
    pub(super) fn new(opts: &super::super::ServerOptions) -> Self {
        Updates {
            enabled: opts.update_check,
            auto: opts.auto_update,
            fast: opts.cluster.fast,
            feed: opts.update_feed.clone(),
            check: Arc::new(Mutex::new(Check::default())),
            poll: Mutex::new(Poll::default()),
            updater: Mutex::new(None),
            job: Mutex::new(None),
            restart: OnceLock::new(),
        }
    }
}

/// Marks the server's process as the `oxinfer` program, whose executable `POST /api/web/update`
/// may replace. `restart` then starts the new executable in its place; without one the update's
/// status says to restart oxinfer by hand. Never called (an application embedding the library
/// or the C API), the GUI is told to run `oxinfer --update` instead. False when the server has no
/// web GUI or this was called already.
///
/// With a `restart`, the server also looks for a newer release by itself from then on, and
/// installs it once idle (`poll`; [`super::super::ServerOptions::auto_update`]).
pub fn allow_self_update(api: &Arc<Api>, restart: Option<Restart>) -> bool {
    let Some(w) = api.web.as_ref() else { return false };
    let polls = restart.is_some() && w.updates.enabled && w.updates.auto;
    if w.updates.restart.set(restart).is_err() {
        return false;
    }
    #[cfg(feature = "update")]
    if polls {
        let (weak, tick) = (Arc::downgrade(api), Pace::of(w.updates.fast).tick);
        let _ = std::thread::Builder::new().name("oxinfer-update-poll".into()).spawn(move || {
            loop {
                std::thread::sleep(tick);
                let Some(api) = weak.upgrade() else { break };
                poll(&api);
            }
        });
    }
    let _ = polls;
    true
}

/// Replaces what installs an update when the server updates by itself (tests).
#[cfg(all(test, feature = "update"))]
pub(crate) fn set_updater(api: &Api, updater: Updater) {
    if let Some(w) = api.web.as_ref() {
        *lock(&w.updates.updater) = Some(updater);
    }
}

fn unix(t: SystemTime) -> u64 {
    t.duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

const RUNNING: [&str; 3] = ["checking", "downloading", "restarting"];

/// What keeps the server from restarting now: a download, a model load, a request.
fn busy(api: &Api, _w: &WebState) -> Option<String> {
    if lock(&api.work.jobs).iter().any(|j| j.running()) {
        return Some("a download is running".into());
    }
    let loading = lock(&api.work.loads).iter().find_map(|l| {
        matches!(
            lock(&l.st)["state"].as_str(),
            Some("queued" | "waiting" | "downloading" | "loading")
        )
        .then(|| l.id.clone())
    });
    if let Some(id) = loading {
        return Some(format!("{id} is loading"));
    }
    api.models
        .status()
        .into_iter()
        .find(|s| s.busy)
        .map(|s| format!("a request is using {}", s.spec.id))
}

/// `GET /api/web/update`.
pub(super) fn update_status(api: &Arc<Api>, w: &WebState) -> Value {
    let u = &w.updates;
    let job = lock(&u.job).as_ref().map(|j| lock(j).clone());
    let mut v = json!({
        "enabled": u.enabled,
        "state": "disabled",
        "current": env!("CARGO_PKG_VERSION"),
        "latest": null,
        "newer": null,
        "url": null,
        "checked": null,
        "checking": false,
        "error": null,
        "can_update": false,
        "why_not": null,
        "command": "oxinfer --update",
        "job": job,
        "auto": auto_json(api, u),
    });
    if u.enabled {
        fill(api, w, &mut v);
    }
    v
}

#[cfg(not(feature = "update"))]
fn fill(_api: &Arc<Api>, _w: &WebState, v: &mut Value) {
    v["state"] = json!("unsupported");
    v["error"] = json!("this build has no release check (the `update` feature)");
}

/// `auto` of `GET /api/web/update`: whether the server installs a newer release by itself, and
/// where it is in that.
fn auto_json(api: &Api, u: &Updates) -> Value {
    let on = u.auto && can_self_update(api).is_ok();
    let p = lock(&u.poll);
    json!({
        "enabled": on,
        "state": if !on || p.state.is_empty() { "off" } else { p.state },
        "note": if on { p.note.clone() } else { None },
    })
}

/// Starts a release check in the background when the last one is old enough and none runs.
#[cfg(feature = "update")]
fn start_check(api: &Api, u: &Updates, c: &mut Check) {
    if c.checking || c.next.is_some_and(|n| Instant::now() < n) {
        return;
    }
    c.checking = true;
    let (check, feed) = (u.check.clone(), u.feed.clone());
    let stamp = (u.feed.is_none() && std::env::var_os(crate::update::FEED_ENV).is_none())
        .then(|| crate::model_cache::root(api.models.cache_dir()).join("update-release.json"));
    let jitter = Pace::of(u.fast).jitter;
    let spawned = std::thread::Builder::new()
        .name("oxinfer-update-check".into())
        .spawn(move || run_check(&check, feed.as_deref(), stamp.as_deref(), jitter));
    if spawned.is_err() {
        c.checking = false;
    }
}

#[cfg(feature = "update")]
fn fill(api: &Arc<Api>, w: &WebState, v: &mut Value) {
    let u = &w.updates;
    let mut c = lock(&u.check);
    start_check(api, u, &mut c);
    let state = match (&c.latest, &c.error) {
        (None, _) if c.checking => "checking",
        (None, Some(_)) => "error",
        (None, None) => "unknown",
        (Some(_), _) if c.newer => "available",
        (Some(_), _) => "up_to_date",
    };
    let restart = u.restart.get();
    let why_not = if !c.newer {
        None
    } else if !api.admin() {
        Some("the management API is read-only: a non-loopback address without an API key".to_string())
    } else if restart.is_none() {
        Some("this server runs inside another program, through the oxinfer library or C API".to_string())
    } else {
        c.cannot.clone()
    };
    v["state"] = json!(state);
    v["latest"] = json!(c.latest);
    v["newer"] = json!(c.latest.as_ref().map(|_| c.newer));
    v["url"] = json!(c.url);
    v["checked"] = json!(c.checked.map(unix));
    v["checking"] = json!(c.checking);
    v["error"] = json!(c.error);
    v["can_update"] = json!(c.newer && why_not.is_none());
    v["why_not"] = json!(why_not);
}

/// One release check, from the stamp file when it is recent enough. The next one is due
/// [`CHECK_EVERY`] after the answer was obtained (the stamp's age counts, so a restart does not
/// ask early), plus a random time below `jitter`.
#[cfg(feature = "update")]
fn run_check(check: &Mutex<Check>, feed: Option<&str>, stamp: Option<&Path>, jitter: Duration) {
    let cached = stamp.and_then(|s| {
        let age = std::fs::metadata(s).and_then(|m| m.modified()).ok()?;
        let since = age.elapsed().ok().filter(|d| *d < CHECK_EVERY)?;
        let rel: crate::update::Release = serde_json::from_slice(&std::fs::read(s).ok()?).ok()?;
        Some((rel, age, CHECK_EVERY - since))
    });
    let r = match cached {
        Some(c) => Ok(c),
        None => crate::update::latest_from(feed).map(|rel| {
            if let Some(s) = stamp
                && let Ok(bytes) = serde_json::to_vec(&rel)
            {
                let _ = s.parent().map(std::fs::create_dir_all);
                let _ = std::fs::write(s, bytes);
            }
            (rel, SystemTime::now(), CHECK_EVERY)
        }),
    };
    // Before taking the lock: probing the executable's directory touches the disk.
    let cannot = r
        .as_ref()
        .ok()
        .and_then(|(rel, ..)| rel.is_newer().then(|| crate::update::cannot_install(rel)).flatten());
    let mut c = lock(check);
    c.checking = false;
    match r {
        Ok((rel, when, wait)) => {
            c.latest = Some(rel.version().to_string());
            c.url = Some(rel.html_url.clone()).filter(|u| !u.is_empty());
            c.newer = rel.is_newer();
            c.cannot = cannot;
            c.error = None;
            c.checked = Some(when);
            c.next = Some(Instant::now() + wait + random_below(jitter));
        }
        Err(e) => {
            c.error = Some(format!("{e:#}"));
            c.checked = Some(SystemTime::now());
            c.next = Some(Instant::now() + RETRY_AFTER + random_below(jitter));
        }
    }
}

/// `POST /api/web/update` (the management API's admin rule already applied).
pub(super) fn start_update(api: &Arc<Api>, w: &WebState) -> ApiResult<Output> {
    let u = &w.updates;
    if !u.enabled {
        return Err(ApiError::new(403, "updates are turned off (update_check=0, --no-update-check)").code("update_check_off"));
    }
    if u.restart.get().is_none() || !cfg!(feature = "update") {
        let why = if cfg!(feature = "update") {
            "this server runs inside another program (the oxinfer library or C API), which cannot replace itself: run `oxinfer --update`"
        } else {
            "this build has no self-update (the `update` feature)"
        };
        return Err(ApiError::new(409, why).code("cannot_update"));
    }
    {
        let job = lock(&u.job);
        if let Some(j) = job.as_ref() {
            let v = lock(j).clone();
            // One at a time; once installed, a restart (by hand) is what is left to do.
            if v["state"].as_str().is_some_and(|s| RUNNING.contains(&s) || s == "updated") {
                return json_ok(v);
            }
        }
    }
    if let Some(why) = busy(api, w) {
        return Err(ApiError::new(409, format!("{why}: update once it is done")).code("busy"));
    }
    let job = Arc::new(Mutex::new(json!({"state": "checking", "started": unix(SystemTime::now())})));
    *lock(&u.job) = Some(job.clone());
    #[cfg(feature = "update")]
    {
        let api2 = api.clone();
        let j = job.clone();
        std::thread::Builder::new()
            .name("oxinfer-update".into())
            .spawn(move || run_update(&api2, &j))
            .map_err(|e| ApiError::internal(e.into()))?;
    }
    let v = lock(&job).clone();
    json_ok(v)
}

/// Sets the job's fields (the others stay).
#[cfg(feature = "update")]
fn set(job: &Mutex<Value>, fields: Value) {
    let mut v = lock(job);
    if let (Some(o), Some(f)) = (v.as_object_mut(), fields.as_object()) {
        for (k, x) in f {
            o.insert(k.clone(), x.clone());
        }
    }
}

#[cfg(feature = "update")]
fn run_update(api: &Arc<Api>, job: &Mutex<Value>) {
    use crate::update::{Outcome, cannot_install, install, latest_from};
    let Some(w) = api.web.as_ref() else { return };
    let log = api.opts.log;
    let fail = |e: String| {
        if log {
            eprintln!("[update: {e}]");
        }
        set(job, json!({"state": "error", "error": e}));
    };
    let rel = match latest_from(w.updates.feed.as_deref()) {
        Ok(r) => r,
        Err(e) => return fail(format!("{e:#}")),
    };
    let version = rel.version().to_string();
    if !rel.is_newer() {
        set(job, json!({"state": "up_to_date", "version": version}));
        return;
    }
    if let Some(why) = cannot_install(&rel) {
        return fail(why);
    }
    let asset = rel.asset().map(|a| (a.name.clone(), a.size));
    set(
        job,
        json!({"state": "downloading", "version": version, "file": asset.as_ref().map(|a| &a.0), "size": asset.as_ref().map(|a| a.1)}),
    );
    if log {
        eprintln!("[update: installing oxinfer {version} from {}]", rel.html_url);
    }
    let exe = match install(&rel, &mut |line| set(job, json!({"message": line}))) {
        Ok(Outcome::Updated(exe, _)) => exe,
        Ok(Outcome::UpToDate(_)) => return set(job, json!({"state": "up_to_date"})),
        Err(e) => return fail(format!("{e:#}")),
    };
    let manual = |why: Option<String>| {
        let mut msg = format!("oxinfer {version} is installed: restart oxinfer to use it");
        if let Some(w) = why {
            msg = format!("{msg} ({w})");
        }
        if log {
            eprintln!("[update: {msg}]");
        }
        set(job, json!({"state": "updated", "message": msg}));
    };
    let Some(Some(restart)) = w.updates.restart.get() else {
        return manual(None);
    };
    set(
        job,
        json!({"state": "restarting", "message": format!("restarting into oxinfer {version}")}),
    );
    if log {
        eprintln!("[update: {} is now oxinfer {version}; restarting]", exe.display());
    }
    // The page sees the state before the server goes; a request that started since waits for
    // its end (two minutes at most).
    std::thread::sleep(Duration::from_millis(1500));
    let t0 = Instant::now();
    while busy(api, w).is_some() && t0.elapsed() < Duration::from_secs(120) {
        std::thread::sleep(Duration::from_millis(250));
    }
    if let Err(e) = restart(&exe) {
        manual(Some(format!("the restart failed: {e:#}")));
    }
}

/// Whether this server may install a release and restart into it without being asked from the
/// GUI (a cluster member behind the others' version: docs/cluster.md): Err says why not. The
/// same switches as the GUI's update: `update_check`, the `update` feature, a process that is
/// the oxinfer program with a way to restart, and not offline.
pub(crate) fn can_self_update(api: &Api) -> Result<(), String> {
    let Some(w) = api.web.as_ref() else {
        return Err("the server has no management API (web)".into());
    };
    if !w.updates.enabled {
        return Err("updates are turned off (update_check=0, --no-update-check)".into());
    }
    if !cfg!(feature = "update") {
        return Err("this build has no self-update (the `update` feature)".into());
    }
    #[cfg(feature = "hf")]
    if crate::hf::offline() {
        return Err("offline (--offline, HF_HUB_OFFLINE)".into());
    }
    match w.updates.restart.get() {
        Some(Some(_)) => Ok(()),
        _ => Err("this process cannot restart itself (not started as oxinfer serve / web)".into()),
    }
}

/// What keeps the server from restarting now (a download, a model load, a request), if anything.
pub(crate) fn busy_reason(api: &Api) -> Option<String> {
    api.web.as_ref().and_then(|w| busy(api, w))
}

/// How long a restart asked for by a signal ([`restart_asked`]) waits for the requests that run
/// and the model loads under way, before it restarts anyway.
pub const ASKED_RESTART_WAIT: Duration = Duration::from_secs(60);

/// What a restart asked for waits for: the requests running, the models in use, the model
/// loads under way. Not the downloads: a file's download resumes where it stopped when the
/// model is downloaded again.
fn running_work(api: &Api) -> Option<String> {
    let n = api.activity.requests().len();
    if n > 0 {
        return Some(format!("{n} request{} running", if n == 1 { "" } else { "s" }));
    }
    let loading = lock(&api.work.loads)
        .iter()
        .find_map(|l| matches!(lock(&l.st)["state"].as_str(), Some("queued" | "waiting" | "loading")).then(|| l.id.clone()));
    if let Some(id) = loading {
        return Some(format!("{id} loading"));
    }
    api.models
        .status()
        .into_iter()
        .find(|s| s.busy)
        .map(|s| format!("{} in use", s.spec.id))
}

/// Restarts the server into the executable at `exe` because it was asked to (`oxinfer serve` /
/// `web` on SIGHUP), through the [`Restart`] given to [`allow_self_update`], without the idle
/// time an update waits for. From the call on, no model is loaded (503) and, in a cluster, this
/// member says it is draining, as for an update; then the requests running and the model loads
/// under way have up to `wait` to end, or until `now` says to go at once (a second signal).
/// Returns only when the server did not restart (Err: why), and then serves on as before.
pub fn restart_asked(api: &Arc<Api>, exe: &Path, wait: Duration, now: &mut dyn FnMut() -> bool) -> anyhow::Result<()> {
    let Some(restart) = api.web.as_ref().and_then(|w| w.updates.restart.get()).and_then(Option::as_ref) else {
        anyhow::bail!("this server cannot restart itself (not started as oxinfer serve / web)");
    };
    api.models.refuse_loads(true);
    api.cluster.auto.set_restarting(true);
    let t0 = Instant::now();
    let mut told = false;
    while let Some(why) = running_work(api) {
        if t0.elapsed() >= wait {
            eprintln!("[restart: {why} after {} s: restarting anyway]", wait.as_secs());
            break;
        }
        if now() {
            eprintln!("[restart: asked again: restarting now ({why})]");
            break;
        }
        if !told {
            eprintln!(
                "[restart: no new model loads; waiting for the work running to end ({why}; {} s at most, SIGHUP again: at once)]",
                wait.as_secs()
            );
            told = true;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    eprintln!("[restart: restarting into {}]", exe.display());
    let e = restart(exe).err().unwrap_or_else(|| anyhow::anyhow!("the restart returned"));
    api.models.refuse_loads(false);
    api.cluster.auto.set_restarting(false);
    Err(e)
}

/// The release the server is to install by itself: its version when the last check found one
/// newer than this binary, and why it cannot be installed here if it cannot (no binary for this
/// platform, an executable that cannot be replaced). None when there is none, when the server
/// does not update itself ([`can_self_update`], `auto_update=0`), or when a release is
/// installed already and waits for a restart by hand. Makes no request: [`poll`] keeps the
/// check current.
pub(crate) fn published_release(api: &Api) -> Option<(String, Option<String>)> {
    let u = &api.web.as_ref()?.updates;
    if !u.auto || can_self_update(api).is_err() {
        return None;
    }
    let installed = lock(&u.job).as_ref().is_some_and(|j| lock(j)["state"] == "updated");
    if installed {
        return None;
    }
    let c = lock(&u.check);
    c.newer.then(|| c.latest.clone()).flatten().map(|v| (v, c.cannot.clone()))
}

/// The periodic part of the update a server makes by itself (every [`Pace::tick`], from the
/// thread [`allow_self_update`] starts): keeps the release check current and, outside a cluster,
/// installs a newer release and restarts into it once the server has been without work for
/// [`Pace::quiet`]. In a cluster the members' update does that, one member at a time
/// (`cluster::auto`). An update that did not end in a restart is tried again [`Pace::retry`]
/// later.
#[cfg(feature = "update")]
pub(crate) fn poll(api: &Arc<Api>) {
    let Some(w) = api.web.as_ref() else { return };
    let u = &w.updates;
    let (pace, now, log) = (Pace::of(u.fast), Instant::now(), api.opts.log);
    let set = |state: &'static str, note: Option<String>| {
        let mut p = lock(&u.poll);
        (p.state, p.note) = (state, note);
    };
    if !u.auto || can_self_update(api).is_err() {
        return set("off", None);
    }
    // The check: not at the very start, then whenever the last answer is old enough.
    let first = *lock(&u.poll)
        .first
        .get_or_insert_with(|| now + pace.first + random_below(pace.first));
    if now >= first {
        start_check(api, u, &mut lock(&u.check));
    }
    // What the server is doing, and whether a request ran since the last look.
    let busy = if api.activity.requests().is_empty() {
        busy(api, w)
    } else {
        Some("requests are running".to_string())
    };
    let served = api.activity.counters();
    let quiet_for = {
        let mut p = lock(&u.poll);
        if busy.is_some() || p.served != served || p.last_busy.is_none() {
            (p.last_busy, p.served) = (Some(now), served);
        }
        p.last_busy.map_or(Duration::ZERO, |t| now.saturating_duration_since(t))
    };
    let Some((version, cannot)) = published_release(api) else {
        return set("current", None);
    };
    let told = lock(&u.poll).told.replace(version.clone());
    if told.as_deref() != Some(version.as_str()) && log {
        eprintln!(
            "[update: oxinfer {version} is published (this is {}){}]",
            crate::update::CURRENT,
            match &cannot {
                Some(why) => format!("; not installed: {why}"),
                None => "; this server installs it once idle (--no-auto-update: not)".to_string(),
            }
        );
    }
    if let Some(why) = cannot {
        return set("blocked", Some(format!("oxinfer {version} is published; not installed: {why}")));
    }
    if api.cluster.enabled() {
        return set(
            "cluster",
            Some(format!(
                "oxinfer {version} is published: the cluster's members update one at a time"
            )),
        );
    }
    if lock(&u.poll).next_try.is_some_and(|t| now < t) {
        // (The state and its note say what happened.)
        return;
    }
    // An update started from the GUI is the one that runs.
    let running = lock(&u.job)
        .as_ref()
        .is_some_and(|j| lock(j)["state"].as_str().is_some_and(|s| RUNNING.contains(&s)));
    if running {
        return;
    }
    if let Some(why) = busy {
        return set("waiting", Some(format!("updates to oxinfer {version} once idle ({why})")));
    }
    if quiet_for < pace.quiet {
        return set(
            "waiting",
            Some(format!(
                "updates to oxinfer {version} once no request has run for {} s",
                pace.quiet.as_secs()
            )),
        );
    }
    set("updating", Some(format!("updating to oxinfer {version}")));
    if log {
        eprintln!("[update: oxinfer {version} is published and this server is idle: updating]");
    }
    let updater = lock(&u.updater).clone();
    let job = match updater {
        Some(f) => f(api),
        None => update_now(api),
    };
    // Still here: nothing was installed, or the restart failed.
    let note = match job["state"].as_str().unwrap_or("error") {
        "up_to_date" => format!(
            "the latest published release ({}) is not newer than this server's {}",
            job["version"].as_str().unwrap_or("?"),
            crate::update::CURRENT
        ),
        "updated" => job["message"].as_str().unwrap_or("installed: restart oxinfer").to_string(),
        _ => format!("the update failed: {}", job["error"].as_str().unwrap_or("unknown error")),
    };
    if log {
        eprintln!("[update: {note}; not tried again for {} min]", pace.retry.as_secs() / 60);
    }
    let mut p = lock(&u.poll);
    (p.state, p.note) = ("failed", Some(note));
    p.next_try = Some(Instant::now() + pace.retry);
}

/// The update of `POST /api/web/update`, run to its end on this thread: the job's last state
/// (`up_to_date` when the feed has nothing newer, `error`, `updated` when the restart failed).
/// On success the process is replaced and this does not return.
pub(crate) fn update_now(api: &Arc<Api>) -> Value {
    let job = Arc::new(Mutex::new(json!({"state": "checking", "started": unix(SystemTime::now())})));
    if let Some(w) = api.web.as_ref() {
        *lock(&w.updates.job) = Some(job.clone());
    }
    #[cfg(feature = "update")]
    run_update(api, &job);
    lock(&job).clone()
}

/// Makes the server look busy to an update (a model load that does not end), or ends that.
#[cfg(test)]
pub(crate) fn test_busy(api: &Api, on: bool) {
    let mut loads = lock(&api.work.loads);
    loads.retain(|l| l.id != "test-busy");
    if on {
        loads.push(Arc::new(super::LoadJob {
            id: "test-busy".into(),
            cancel: Default::default(),
            started: Instant::now(),
            st: Mutex::new(json!({"state": "loading"})),
        }));
    }
}

/// A release feed for tests: one release `tag` with a (never fetched) archive for this
/// platform. None where no binary is published, or when the tests run offline.
#[cfg(all(test, feature = "update"))]
pub(crate) fn test_feed(dir: &Path, tag: &str) -> Option<String> {
    let suffix = crate::update::platform_suffix()?;
    #[cfg(feature = "hf")]
    if crate::hf::offline() {
        return None;
    }
    std::fs::create_dir_all(dir).unwrap();
    let feed = dir.join(format!("release-{tag}.json"));
    let rel = json!({
        "tag_name": tag,
        "html_url": "https://example.invalid/r",
        "assets": [{
            "name": format!("oxinfer-{tag}-{suffix}.tar.gz"),
            "browser_download_url": "https://example.invalid/a",
            "size": 3,
        }],
    });
    std::fs::write(&feed, rel.to_string()).unwrap();
    Some(feed.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{ApiRequest, ServerOptions};

    #[cfg(feature = "update")]
    mod by_itself {
        use super::*;
        use std::sync::atomic::{AtomicUsize, Ordering};

        /// A server outside any cluster, as `oxinfer serve` makes it, with the short intervals.
        fn server(dir: &Path, more: &str, feed: &str) -> Arc<Api> {
            let mut o = ServerOptions::from_pairs(&format!(
                "web=1; log=0; learn_dir=none; cache_dir={}; update_feed={feed}{more}",
                dir.display()
            ))
            .unwrap();
            o.cluster.fast = true;
            Api::new(o).unwrap()
        }

        /// Counts the updates that would have been installed; none is.
        fn count(api: &Arc<Api>) -> Arc<AtomicUsize> {
            let n = Arc::new(AtomicUsize::new(0));
            let n2 = n.clone();
            set_updater(
                api,
                Arc::new(move |_| {
                    n2.fetch_add(1, Ordering::SeqCst);
                    json!({"state": "error", "error": "no release is installed in a test"})
                }),
            );
            n
        }

        fn auto(api: &Arc<Api>) -> Value {
            update_status(api, api.web.as_ref().unwrap())["auto"].clone()
        }

        fn wait_for(what: &str, mut ok: impl FnMut() -> bool) {
            let t0 = Instant::now();
            while !ok() {
                assert!(t0.elapsed() < Duration::from_secs(60), "{what}: not after 60 s");
                std::thread::sleep(Duration::from_millis(10));
            }
        }

        fn restart() -> Option<Restart> {
            Some(Box::new(|_| Ok(())))
        }

        #[test]
        fn a_published_release_is_installed_once_idle() {
            let dir = crate::testdir::path("web-auto-update");
            let Some(feed) = test_feed(&dir, "v9999.0.0") else { return };
            let api = server(&dir, "", &feed);
            // (Counted, with the moment of the first.)
            let (calls, ran) = (Arc::new(AtomicUsize::new(0)), Arc::new(Mutex::new(None::<Instant>)));
            let (calls2, ran2) = (calls.clone(), ran.clone());
            set_updater(
                &api,
                Arc::new(move |_| {
                    lock(&ran2).get_or_insert_with(Instant::now);
                    calls2.fetch_add(1, Ordering::SeqCst);
                    json!({"state": "error", "error": "no release is installed in a test"})
                }),
            );
            // Busy from the start: the release is found, and waits.
            test_busy(&api, true);
            assert!(allow_self_update(&api, restart()));
            wait_for("the release is found and waits", || auto(&api)["state"] == "waiting");
            let a = auto(&api);
            assert_eq!(a["enabled"], true, "{a}");
            assert!(a["note"].as_str().unwrap().contains("9999.0.0"), "{a}");
            assert!(a["note"].as_str().unwrap().contains("test-busy is loading"), "{a}");
            assert_eq!(published_release(&api), Some(("9999.0.0".into(), None)));
            // (Longer than the quiet time.)
            std::thread::sleep(Duration::from_millis(900));
            assert_eq!(calls.load(Ordering::SeqCst), 0, "not while busy");
            // Idle: not at once (the quiet time counts from the last work), then once.
            test_busy(&api, false);
            let idle = Instant::now();
            wait_for("the updater runs", || calls.load(Ordering::SeqCst) == 1);
            // (The work was last seen at a poll before it ended, whenever the machine let that
            // poll run: the quiet time is counted from there, by the polls' own clock.)
            let pace = Pace::of(true);
            let seen = lock(&api.web.as_ref().unwrap().updates.poll).last_busy.expect("the work was seen");
            let ran = lock(&ran).take().expect("the updater ran");
            assert!(seen <= idle, "work seen {:?} after it ended", seen - idle);
            let quiet = ran.saturating_duration_since(seen);
            assert!(quiet >= pace.quiet, "after {quiet:?} only");
            // It failed: said, and not tried again before the next interval.
            wait_for("the failure is shown", || auto(&api)["state"] == "failed");
            assert!(auto(&api)["note"].as_str().unwrap().contains("the update failed"));
            std::thread::sleep(Duration::from_millis(900));
            assert_eq!(calls.load(Ordering::SeqCst), 1, "once per interval");
            drop(api);
            std::fs::remove_dir_all(&dir).ok();
        }

        #[test]
        fn nothing_is_installed_when_it_should_not_be() {
            let dir = crate::testdir::path("web-auto-update-not");
            let Some(newer) = test_feed(&dir, "v9999.0.0") else { return };
            let checked = |api: &Arc<Api>| lock(&api.web.as_ref().unwrap().updates.check).latest.clone();
            // Driven by hand as well: where the switches are off no thread polls.
            let idle = |api: &Arc<Api>| {
                for _ in 0..30 {
                    poll(api);
                    std::thread::sleep(Duration::from_millis(30));
                }
            };

            // `--no-update-check`: no check is made, nothing is installed.
            let api = server(&dir, "; update_check=0", &newer);
            let calls = count(&api);
            assert!(allow_self_update(&api, restart()));
            idle(&api);
            assert_eq!((calls.load(Ordering::SeqCst), checked(&api)), (0, None));
            assert_eq!(auto(&api), json!({"enabled": false, "state": "off", "note": null}));
            assert_eq!(published_release(&api), None);

            // `--no-auto-update`: the GUI's check still finds the release; nothing is installed.
            let api = server(&dir, "; auto_update=0", &newer);
            let calls = count(&api);
            assert!(allow_self_update(&api, restart()));
            idle(&api);
            assert_eq!((calls.load(Ordering::SeqCst), checked(&api)), (0, None), "no check by itself");
            wait_for("the GUI's check", || {
                update_status(&api, api.web.as_ref().unwrap())["state"] == "available"
            });
            idle(&api);
            assert_eq!(calls.load(Ordering::SeqCst), 0);
            assert_eq!(auto(&api)["enabled"], false);
            assert_eq!(published_release(&api), None);

            // A process that cannot restart itself (an application embedding the library).
            let api = server(&dir, "", &newer);
            let calls = count(&api);
            assert!(allow_self_update(&api, None));
            idle(&api);
            assert_eq!((calls.load(Ordering::SeqCst), checked(&api)), (0, None));

            // The feed's release is the running version, or older (a build ahead of the
            // releases): checked, and nothing to do.
            for tag in [format!("v{}", crate::update::CURRENT), "v0.0.1".to_string()] {
                let feed = test_feed(&dir, &tag).unwrap();
                let api = server(&dir, "", &feed);
                let calls = count(&api);
                assert!(allow_self_update(&api, restart()));
                wait_for("the check is made", || checked(&api).is_some());
                idle(&api);
                assert_eq!(calls.load(Ordering::SeqCst), 0, "{tag}");
                assert_eq!(auto(&api), json!({"enabled": true, "state": "current", "note": null}), "{tag}");
                assert_eq!(published_release(&api), None, "{tag}");
            }
            std::fs::remove_dir_all(&dir).ok();
        }

        #[test]
        fn the_next_check_is_an_interval_after_the_last_answer() {
            let dir = crate::testdir::path("web-auto-update-stamp");
            let Some(feed) = test_feed(&dir, "v9999.0.0") else { return };
            // A stamp ten minutes old holds the answer: no feed is read (this one does not
            // exist), and the next check is due fifty minutes from now, plus the jitter.
            let stamp = dir.join("update-release.json");
            std::fs::copy(&feed, &stamp).unwrap();
            let old = SystemTime::now() - Duration::from_secs(600);
            std::fs::File::options()
                .write(true)
                .open(&stamp)
                .unwrap()
                .set_modified(old)
                .unwrap();
            let check = Mutex::new(Check::default());
            let jitter = Duration::from_secs(600);
            run_check(&check, Some("/nonexistent/feed.json"), Some(&stamp), jitter);
            let c = lock(&check);
            assert_eq!((c.latest.as_deref(), c.newer, c.error.as_deref()), (Some("9999.0.0"), true, None));
            let wait = c.next.unwrap().saturating_duration_since(Instant::now());
            let rest = CHECK_EVERY - Duration::from_secs(600);
            // (Two minutes for a machine too busy to get from the stamp to here in less.)
            let slack = Duration::from_secs(120);
            assert!(wait > rest - slack && wait <= rest + jitter, "{wait:?}");
            drop(c);
            // A failed check: asked again after the retry time, not at once.
            let check = Mutex::new(Check::default());
            run_check(&check, Some("/nonexistent/feed.json"), None, jitter);
            let c = lock(&check);
            assert!(c.error.is_some() && c.latest.is_none());
            let wait = c.next.unwrap().saturating_duration_since(Instant::now());
            assert!(wait > RETRY_AFTER - slack && wait <= RETRY_AFTER + jitter, "{wait:?}");
            // The jitter is below what it is given.
            for _ in 0..200 {
                assert!(random_below(jitter) < jitter);
            }
            assert_eq!(random_below(Duration::ZERO), Duration::ZERO);
            drop(c);
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    #[test]
    fn refused_while_a_model_loads() {
        let dir = crate::testdir::path("web-update");
        std::fs::create_dir_all(&dir).unwrap();
        let feed = dir.join("release.json");
        std::fs::write(
            &feed,
            r#"{"tag_name": "v999.0.0", "html_url": "https://example.invalid/r", "assets": []}"#,
        )
        .unwrap();
        let o = ServerOptions::from_pairs(&format!(
            "web=1; log=0; cache_dir={}; update_feed={}",
            dir.display(),
            feed.display()
        ))
        .unwrap();
        let api = Api::new(o).unwrap();
        let post = ApiRequest::post_json("/api/web/update", "{}");
        // Not the oxinfer program: nothing to replace.
        let r = api.handle(&post).collect();
        assert_eq!(r.status, 409);
        assert!(String::from_utf8_lossy(&r.body).contains("cannot_update"));
        assert!(allow_self_update(&api, None));
        assert!(!allow_self_update(&api, None), "once");
        api.work.loads.lock().unwrap().push(Arc::new(super::super::LoadJob {
            id: "m".into(),
            cancel: Default::default(),
            started: Instant::now(),
            st: Mutex::new(json!({"state": "loading"})),
        }));
        let r = api.handle(&post).collect();
        assert_eq!(r.status, 409);
        let v: Value = serde_json::from_slice(&r.body).unwrap();
        assert_eq!(v["error"]["code"], "busy", "{v}");
        assert!(v["error"]["message"].as_str().unwrap().contains("m is loading"), "{v}");
        assert!(lock(&api.web.as_ref().unwrap().updates.job).is_none(), "no job started");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A restart asked for (SIGHUP to `oxinfer serve`): while it waits, no model is loaded and
    /// the member says it is draining; it waits for a model load under way at most its time,
    /// not at all when nothing runs, and stops waiting when asked again. One that fails leaves
    /// the server as it was.
    #[test]
    fn a_restart_asked_for() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let dir = crate::testdir::path("web-restart-asked");
        std::fs::create_dir_all(&dir).unwrap();
        let o = ServerOptions::from_pairs(&format!("web=1; log=0; learn_dir=none; cache_dir={}", dir.display())).unwrap();
        let api = Api::new(o).unwrap();
        let mut spec = crate::server::ModelSpec::new(&dir.join("none").display().to_string()).unwrap();
        spec.id = "m".into();
        api.models.add(spec).unwrap();
        let refused = |api: &Api| matches!(api.models.acquire("m", crate::server::Kind::Chat), Err(e) if e.status == 503);
        let exe = Path::new("/nonexistent/oxinfer");
        // Not the oxinfer program: nothing to restart with.
        assert!(restart_asked(&api, exe, Duration::ZERO, &mut || false).is_err());
        let (calls, seen) = (Arc::new(AtomicUsize::new(0)), Arc::new(Mutex::new(Vec::new())));
        let (c2, s2, weak) = (calls.clone(), seen.clone(), Arc::downgrade(&api));
        let restart: Restart = Box::new(move |p| {
            c2.fetch_add(1, Ordering::SeqCst);
            let api = weak.upgrade().unwrap();
            lock(&s2).push((p.to_path_buf(), refused(&api), api.cluster.auto.draining()));
            anyhow::bail!("not in a test")
        });
        assert!(allow_self_update(&api, Some(restart)));
        // Nothing runs: at once.
        let t0 = Instant::now();
        let e = restart_asked(&api, exe, Duration::from_secs(60), &mut || false).unwrap_err();
        assert!(format!("{e}").contains("not in a test"), "{e}");
        assert!(t0.elapsed() < Duration::from_secs(5), "{:?}", t0.elapsed());
        assert_eq!(lock(&seen).as_slice(), &[(exe.to_path_buf(), true, true)]);
        assert!(!refused(&api) && !api.cluster.auto.draining(), "as before");
        // A load that does not end: the wait's time, then the restart.
        test_busy(&api, true);
        let t0 = Instant::now();
        let _ = restart_asked(&api, exe, Duration::from_millis(400), &mut || false);
        assert!(t0.elapsed() >= Duration::from_millis(400), "{:?}", t0.elapsed());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        // Asked again: no more waiting.
        let (t0, mut asked) = (Instant::now(), 0);
        let _ = restart_asked(&api, exe, Duration::from_secs(60), &mut || {
            asked += 1;
            asked == 3
        });
        assert!(t0.elapsed() < Duration::from_secs(5), "{:?}", t0.elapsed());
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        test_busy(&api, false);
        std::fs::remove_dir_all(&dir).ok();
    }
}
