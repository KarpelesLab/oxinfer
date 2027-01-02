//! What the cluster does by itself: a model that fits no member is split between two
//! ([`split_for`] on the member that takes the request, [`serve_split`] on the one that runs the
//! last layers), a member behind the others' version or behind the latest published release
//! drains and updates ([`tick`]), and each
//! member keeps the few figures of its load that the others and the GUI are shown.

use super::super::peer::{Cut, Ended, LOOK, Watched};
use super::super::{Api, ApiRequest, ApiResult, ModelSpec, activity, learn, peer, registry};
use super::link::Link;
use super::{Cluster, lock, place};
use crate::split::TailModel;
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

/// What runs an update: the job's last state (see `web::update::update_now`).
pub(crate) type Updater = Arc<dyn Fn(&Arc<Api>) -> Value + Send + Sync>;

/// The last layers of a model, held here for a front member.
struct TailSlot {
    front: String,
    model: String,
    /// (Held for the whole of the layers' load: what only reads the state takes it with
    /// [`TailSlot::peek`], which never waits.)
    tail: Mutex<Option<Arc<TailModel>>>,
    bytes: AtomicU64,
    from: AtomicUsize,
    idle_since: Mutex<Option<Instant>>,
    /// The front's connections, to end them when it is gone.
    conns: Mutex<Vec<Cut>>,
}

/// A model whose first layers are here and whose last layers a member runs.
struct Front {
    model: String,
    worker: String,
    /// The name of the link in [`crate::split::set_dialer`].
    name: String,
    hello: Value,
    dead: AtomicBool,
    /// How many times its model was to be unloaded since its end was said ([`tick`]).
    ending: AtomicU32,
    why: Mutex<Option<String>>,
    created: Instant,
    conns: Mutex<Vec<Cut>>,
    cluster: Weak<Cluster>,
    /// Set up for an engine outside the server's model list ([`external_split`]): it lives
    /// until the process ends.
    external: bool,
}

impl Front {
    /// Ends the connections to the member: the requests that wait for its answers end with an
    /// error, within [`LOOK`] wherever shutting a connection down wakes nobody.
    fn cut(&self) {
        for t in lock(&self.conns).drain(..) {
            t.cut();
        }
    }
}

impl TailSlot {
    /// Ends the front's connections: the threads that serve them stop waiting for its next
    /// pass, within [`LOOK`] wherever shutting a connection down wakes nobody.
    fn cut(&self) {
        for t in lock(&self.conns).drain(..) {
            t.cut();
        }
    }

    /// The layers when they are loaded, without waiting for a load under way (None then).
    fn peek(&self) -> Option<Arc<TailModel>> {
        match self.tail.try_lock() {
            Ok(g) => g.clone(),
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner().clone(),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }

    /// The front's connections that are served now.
    fn active(&self) -> usize {
        self.peek().map_or(0, |m| m.active())
    }
}

impl crate::split::Dial for Front {
    fn open(&self) -> anyhow::Result<Box<dyn crate::split::Stream>> {
        let c = self.cluster.upgrade().ok_or_else(|| anyhow::anyhow!("the cluster is gone"))?;
        let link = c
            .dial(&self.worker, "split", &self.hello)
            .map_err(|e| anyhow::anyhow!("split: member {}: {e}", &self.worker[..8]))?;
        let secs = crate::split::answer_timeout();
        link.tcp().set_write_timeout(Some(secs))?;
        // The member's answers are waited for `secs` at most, with a look every `LOOK` at
        // whether the split was ended here ([`Front::cut`]): where the system does not wake a
        // read on a connection that is shut down, a request went on waiting for a member that
        // is gone for what was left of `secs`, half an hour as it comes.
        let Ok(cut) = Cut::of(link.tcp()) else {
            // (No descriptor for the copy: the connection has its time limit only.)
            link.tcp().set_read_timeout(Some(secs))?;
            return Ok(Box::new(link));
        };
        link.tcp().set_read_timeout(Some(LOOK))?;
        let ended = Some(cut.ended());
        let mut conns = lock(&self.conns);
        // (Those of sessions that ended are let go: each was a descriptor kept until the
        // split's end.)
        conns.retain(Cut::read);
        conns.push(cut);
        Ok(Box::new(Watched {
            wire: link,
            ended,
            limit: Some(secs),
        }))
    }

    fn failed(&self, why: &str) {
        self.dead.store(true, Ordering::Relaxed);
        lock(&self.why).get_or_insert_with(|| why.to_string());
    }
}

#[derive(Default)]
struct State {
    draining: bool,
    /// The server restarts once its requests end (`web::restart_asked`): draining too.
    restarting: bool,
    drain_since: Option<Instant>,
    upgrading: bool,
    /// Why the node is not updating though it is behind.
    note: Option<String>,
    upgrade_state: &'static str,
    newest: Option<String>,
    /// The published release newer than this member, when its own check found one
    /// (`web::published_release`), and whether that is why it updates (no member runs newer).
    published: Option<String>,
    for_release: bool,
    next_try: Option<Instant>,
    samples: VecDeque<(Instant, u64)>,
    rate: f64,
    peak: f64,
    model_peaks: BTreeMap<String, f64>,
    tails: Vec<Arc<TailSlot>>,
    fronts: Vec<Arc<Front>>,
    updater: Option<Updater>,
    can_update: Option<Result<(), String>>,
    /// Models whose requests wait here, and since when without a break ([`replicas`]).
    pressure: BTreeMap<String, Instant>,
    /// Models this member last had another member load a copy of, and when.
    decided: BTreeMap<String, Instant>,
    /// Models loaded here as a copy another member asked for: unloaded when idle.
    copies: BTreeMap<String, Instant>,
    /// Models loaded here because another member moved them here ([`migrate`]), and when.
    arrived: BTreeMap<String, Instant>,
    /// Models loaded here that a member much faster for them could take, that member and
    /// since when it could without a break ([`migrate`]).
    could_move: BTreeMap<String, (String, Instant)>,
    /// Models being moved from here: to which member, since when.
    moving: BTreeMap<String, (String, String, Instant)>,
    /// Models this member last moved, and when.
    moved: BTreeMap<String, Instant>,
}

/// The automatic side of a [`Cluster`].
#[derive(Default)]
pub(crate) struct Auto {
    st: Mutex<State>,
}

impl Auto {
    /// The node asked the others to stop sending it work (it is about to update).
    pub fn draining(&self) -> bool {
        let st = lock(&self.st);
        st.draining || st.restarting
    }

    /// The server is about to restart (asked to: SIGHUP): the others stop sending it work, as
    /// for an update, until `on` is false again (the restart failed).
    pub(crate) fn set_restarting(&self, on: bool) {
        lock(&self.st).restarting = on;
    }

    pub fn upgrading(&self) -> bool {
        lock(&self.st).upgrading
    }

    /// Replaces what installs an update and whether the node may (tests).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn set_updater(&self, can: Result<(), String>, updater: Updater) {
        let mut st = lock(&self.st);
        st.can_update = Some(can);
        st.updater = Some(updater);
    }

    fn can_update(&self, api: &Api) -> Result<(), String> {
        if let Some(c) = &lock(&self.st).can_update {
            return c.clone();
        }
        super::super::web::can_self_update(api)
    }

    /// `node.upgrade` of the advertisement: whether the node updates itself when behind, and
    /// where it is in that. `newest` is the newest version a member runs, `published` the
    /// newer release this node's own check found, `reason` which of the two it updates for
    /// (`member`, `release`).
    pub fn upgrade_json(&self, _c: &Cluster, api: &Api) -> Value {
        let can = self.can_update(api);
        let st = lock(&self.st);
        json!({
            "can": can.is_ok(),
            "blocked": can.err(),
            "state": if st.upgrade_state.is_empty() { "current" } else { st.upgrade_state },
            "newest": st.newest,
            "published": st.published,
            "reason": match (st.for_release, st.newest.is_some() || st.published.is_some()) {
                (_, false) => None,
                (true, _) => Some("release"),
                (false, _) => Some("member"),
            },
            "note": st.note,
        })
    }

    /// Where the node is in updating itself (`current` when it is not).
    pub fn upgrade_state(&self) -> &'static str {
        match lock(&self.st).upgrade_state {
            "" => "current",
            s => s,
        }
    }

    /// Whether something of the cluster's own is under way here: the node drains or updates,
    /// or is about to (its turn among the members is being settled), or is half of a split
    /// that is set up (the other half is watched for: [`Cluster::gone`]).
    pub fn moving(&self) -> bool {
        let st = lock(&self.st);
        st.draining
            || st.upgrading
            || matches!(st.upgrade_state, "ready" | "draining" | "upgrading")
            || !st.fronts.is_empty()
            || !st.tails.is_empty()
    }

    /// The last layers held here for other members.
    pub fn tail_count(&self) -> usize {
        lock(&self.st).tails.iter().filter(|t| t.bytes.load(Ordering::Relaxed) > 0).count()
    }

    pub fn tail_bytes(&self) -> u64 {
        lock(&self.st).tails.iter().map(|t| t.bytes.load(Ordering::Relaxed)).sum()
    }

    pub fn tails_json(&self) -> Value {
        Value::Array(
            lock(&self.st)
                .tails
                .iter()
                .filter(|t| t.bytes.load(Ordering::Relaxed) > 0)
                .map(|t| {
                    json!({
                        "front": t.front,
                        "model": t.model,
                        "from": t.from.load(Ordering::Relaxed),
                        "bytes": t.bytes.load(Ordering::Relaxed),
                        "connections": t.active(),
                        // (Counted from the moment their load begins.)
                        "loading": matches!(t.tail.try_lock(), Err(std::sync::TryLockError::WouldBlock)),
                    })
                })
                .collect(),
        )
    }

    /// Model `id` was loaded here as a copy another member asked for ([`replicas`]): it is
    /// unloaded once idle while another member has it.
    pub fn mark_copy(&self, id: &str) {
        lock(&self.st).copies.insert(id.to_string(), Instant::now());
    }

    /// Model `id` was loaded here because another member moved it here ([`migrate`]): it is
    /// not moved again for a while.
    pub fn mark_arrived(&self, id: &str) {
        lock(&self.st).arrived.insert(id.to_string(), Instant::now());
    }

    /// The models being moved from here, for the advertisement: `{id: member}`.
    pub fn moving_json(&self) -> Value {
        json!(
            lock(&self.st)
                .moving
                .iter()
                .map(|(id, (to, ..))| (id.clone(), json!(to)))
                .collect::<serde_json::Map<_, _>>()
        )
    }

    /// The models loaded here as copies, for the advertisement.
    pub fn copies_json(&self) -> Value {
        json!(lock(&self.st).copies.keys().collect::<Vec<_>>())
    }

    /// For the tests: how many times the model of the split of `id`, which ended, was to be
    /// unloaded (0: the split has not ended, or there is none).
    #[cfg(test)]
    pub(crate) fn front_ending(&self, id: &str) -> u32 {
        let st = lock(&self.st);
        st.fronts
            .iter()
            .find(|f| f.model == id)
            .map_or(0, |f| f.ending.load(Ordering::Relaxed))
    }

    /// A split's hello waits while the member loads the last layers. At this point there
    /// is no connection for [`Front::cut`] to end and, on the first load, no model yet for
    /// [`tick`] to unload. Watch the member itself as well as a split ended by the stall watch.
    pub(super) fn opening(&self, worker: &str, hello: &Value) -> Ended {
        let front = lock(&self.st)
            .fronts
            .iter()
            .find(|f| f.worker == worker && f.hello == *hello)
            .cloned();
        Arc::new(move || {
            front.as_ref().is_none_or(|f| {
                (!f.external && f.dead.load(Ordering::Relaxed)) || f.cluster.upgrade().is_none_or(|c| !c.enabled() || c.gone(&f.worker))
            })
        })
    }

    /// For the tests: a connection to the member of the first split set up here, as the
    /// split's engine opens one.
    #[cfg(test)]
    pub(crate) fn open_front(&self) -> anyhow::Result<Box<dyn crate::split::Stream>> {
        let f = lock(&self.st).fronts.first().cloned().expect("a split set up here");
        crate::split::Dial::open(&*f)
    }

    /// For the tests: ends the connections of the splits whose first layers are here, as
    /// [`tick`] does when their member is gone.
    #[cfg(test)]
    pub(crate) fn cut_fronts(&self) {
        let fronts = lock(&self.st).fronts.clone();
        fronts.iter().for_each(|f| f.cut());
    }

    /// For the tests: ends the connections of the fronts whose last layers are here, as
    /// [`tick`] does when a front is gone.
    #[cfg(test)]
    pub(crate) fn cut_tails(&self) {
        let tails = lock(&self.st).tails.clone();
        tails.iter().for_each(|t| t.cut());
    }

    /// For the tests: the fronts' connections that are served here now.
    #[cfg(test)]
    pub(crate) fn tails_active(&self) -> usize {
        lock(&self.st).tails.iter().map(|t| t.active()).sum()
    }

    /// The split of model `id` whose first layers are here: the member that runs the rest.
    pub fn front_of(&self, id: &str) -> Option<String> {
        lock(&self.st).fronts.iter().find(|f| f.model == id).map(|f| f.worker.clone())
    }

    /// A request of model `id`, whose first layers are here, made no progress: the member that
    /// runs its last layers is taken for gone, and the split is ended at the next tick as for
    /// a member that died. False when `id` is not a model split from here.
    pub fn fail_front(&self, id: &str, why: &str) -> bool {
        let front = lock(&self.st).fronts.iter().find(|f| f.model == id && !f.external).cloned();
        match front {
            Some(f) => {
                lock(&f.why).get_or_insert_with(|| why.to_string());
                !f.dead.swap(true, Ordering::Relaxed)
            }
            None => false,
        }
    }

    /// Whether this node is half of a split in use.
    fn in_split(&self, api: &Api) -> bool {
        // (The models' state is read before this state is locked, and the layers' own lock is
        // never waited for: it is held for as long as they load.)
        let loaded: Vec<String> = api.models.status().into_iter().filter(|m| m.loaded).map(|m| m.spec.id).collect();
        let st = lock(&self.st);
        st.fronts.iter().any(|f| loaded.contains(&f.model))
            || st
                .tails
                .iter()
                .any(|t| t.active() > 0 || matches!(t.tail.try_lock(), Err(std::sync::TryLockError::WouldBlock)))
    }

    /// `load` of the advertisement: requests in flight here, tokens per second over the last
    /// seconds, and the best such rate seen since the start (per model too).
    pub fn load_json(&self, api: &Api) -> Value {
        let reqs = api.activity.requests();
        let local: Vec<_> = reqs.iter().filter(|r| r.peer.is_none()).collect();
        let sessions = api.activity.session_rates();
        let st = lock(&self.st);
        let mut models: BTreeMap<String, (f64, f64)> = st.model_peaks.iter().map(|(k, p)| (k.clone(), (0.0, *p))).collect();
        for model in sessions.keys() {
            models.entry(model.clone()).or_default();
        }
        for r in &local {
            if let (Some(m), Some(rate)) = (&r.model, r.tokens_per_sec) {
                models.entry(learn::base_model(m).to_string()).or_insert((0.0, 0.0)).0 += rate;
            }
        }
        let round = |x: f64| (x * 10.0).round() / 10.0;
        json!({
            "requests": local.len(),
            "forwarding": reqs.len() - local.len(),
            "tokens_per_sec": round(st.rate),
            "peak_tokens_per_sec": round(st.peak),
            "tokens_total": api.activity.tokens_total(),
            "models": models.iter().map(|(k, (now, peak))| {
                let session = sessions.get(k);
                (k.clone(), json!({
                    "tokens_per_sec": round(*now),
                    "peak_tokens_per_sec": round(peak.max(*now)),
                    "session_tokens_per_sec": session.map(|s| round(s.0)),
                    "session_samples": session.map_or(0, |s| s.1),
                }))
            }).collect::<serde_json::Map<_, _>>(),
        })
    }

    fn sample(&self, c: &Cluster, api: &Api) {
        let now = Instant::now();
        let window = if c.opts.fast {
            Duration::from_secs(2)
        } else {
            Duration::from_secs(10)
        };
        let total = api.activity.tokens_total();
        let reqs = api.activity.requests();
        let mut st = lock(&self.st);
        if st
            .samples
            .back()
            .is_some_and(|(t, _)| now - *t < c.timing.tick.max(Duration::from_millis(500)))
            && !c.opts.fast
        {
            return;
        }
        st.samples.push_back((now, total));
        while st.samples.front().is_some_and(|(t, _)| now - *t > window) {
            st.samples.pop_front();
        }
        st.rate = match (st.samples.front(), st.samples.back()) {
            (Some((t0, n0)), Some((t1, n1))) if *t1 - *t0 >= Duration::from_millis(400) => (n1 - n0) as f64 / (*t1 - *t0).as_secs_f64(),
            _ => 0.0,
        };
        st.peak = st.peak.max(st.rate);
        let mut per: BTreeMap<String, f64> = BTreeMap::new();
        for r in reqs.iter().filter(|r| r.peer.is_none()) {
            if let (Some(m), Some(rate)) = (&r.model, r.tokens_per_sec) {
                *per.entry(learn::base_model(m).to_string()).or_insert(0.0) += rate;
            }
        }
        for (m, rate) in per {
            let p = st.model_peaks.entry(m).or_insert(0.0);
            *p = p.max(rate);
        }
    }
}

/// The members that answer now, with what each last said of itself.
fn members_up(c: &Cluster) -> Vec<(String, Arc<Value>)> {
    lock(&c.st)
        .members
        .iter()
        .filter(|(_, m)| m.peer.is_up() && m.incompatible.is_none())
        .filter_map(|(id, m)| m.peer.snapshot().map(|r| (id.clone(), r)))
        .collect()
}

fn draining(raw: &Value) -> bool {
    raw.pointer("/node/draining").and_then(Value::as_bool) == Some(true)
}

fn model_entry<'a>(raw: &'a Value, id: &str) -> Option<&'a Value> {
    raw.get("models")?
        .as_array()?
        .iter()
        .find(|m| m.get("id").and_then(Value::as_str) == Some(id))
}

/// The model a member asks about, as this machine has it: a listed model of that id, else the
/// same source (a repo id in the cache, a path that exists here too). With its files' size.
fn resolve_local(api: &Api, id: &str, source: &str) -> Option<(ModelSpec, u64)> {
    let listed = api.models.status().into_iter().find(|m| m.spec.id == id).map(|m| m.spec);
    let spec = match listed {
        Some(s) => s,
        None => ModelSpec::new(source).ok()?,
    };
    let size = api.models.size_on_disk(&spec)?;
    Some((spec, size))
}

/// `POST /v1/cluster/probe`: whether this member has a model's files (`bytes`).
pub(crate) fn probe_answer(api: &Api, body: &Value) -> Value {
    let s = |k: &str| body.get(k).and_then(Value::as_str).unwrap_or_default();
    let found = resolve_local(api, s("id"), s("source"));
    json!({
        "bytes": found.map(|f| f.1),
        "version": api.cluster.version(),
        "budget": api.models.budget(),
    })
}

/// Before a request for a model is planned: when the model's files are here, it does not fit
/// this member whole, its architecture can be cut, and the placement ([`place::rank`]) puts it
/// on this member and another, sets up the split with this member as the front and that one
/// as the worker, cut where their memory and their speeds say. The load that follows then
/// takes the first layers only ([`registry::Registry::set_split`]). `here`: the model is to
/// run on this member whatever else could (a load asked of it by name, or by another member
/// that chose it; a request another member forwarded, which goes no further).
pub(crate) fn split_for(api: &Arc<Api>, req: &ApiRequest, path: &str, here: bool) -> ApiResult<()> {
    let c = &api.cluster;
    if !c.enabled() || !req.method.eq_ignore_ascii_case("POST") || !matches!(activity::kind_of(path), Some("chat" | "completion")) {
        return Ok(());
    }
    let Some(name) = super::super::requested_model(req) else {
        return Ok(());
    };
    let model = if api.models.lookup(&name).is_some() {
        name
    } else {
        learn::base_model(&name).to_string()
    };
    let status = api.models.status().into_iter().find(|m| m.spec.id == model);
    let spec = match &status {
        Some(s) if s.loaded || s.split.is_some() => return Ok(()),
        Some(s) => s.spec.clone(),
        None => {
            if !api.may_admit(req) || !registry::auto_name(&model) {
                return Ok(());
            }
            match ModelSpec::new(&model) {
                Ok(s) => s,
                Err(_) => return Ok(()),
            }
        }
    };
    if spec.option("split").is_some() || spec.option("kind").is_some_and(|k| k != "chat") {
        return Ok(());
    }
    let (Some(size), Some(budget)) = (api.models.size_on_disk(&spec), api.models.budget()) else {
        return Ok(());
    };
    let whole = spec
        .option("memory_gb")
        .and_then(|g| g.parse::<f64>().ok())
        .map_or(size, |g| (g * 1e9) as u64);
    if whole <= budget {
        return Ok(());
    }
    // (What the members said a while ago is asked again first: who has it loaded, who has room.)
    api.peers.freshen(api);
    let members = members_up(c);
    // A member that has it loaded (a split's front, say) takes the request: the plan routes
    // there.
    for (_, raw) in &members {
        let theirs = |m: &Value| m.get("loaded").and_then(Value::as_bool) == Some(true) || m.get("split").is_some_and(|s| !s.is_null());
        if model_entry(raw, &model).is_some_and(theirs) {
            return Ok(());
        }
    }
    let Some(dir) = api.models.path_of(&spec) else { return Ok(()) };
    // (Not an architecture that can be cut: the request goes on as without a cluster.)
    let Ok(balanced) = crate::split::plan_dir(&dir) else {
        return Ok(());
    };
    // Every placement of it, by the cluster's one cost model ([`place::rank`]): whole on a
    // member that can hold it (one that would have to download it first included, at the cost
    // of the download), or split between two members of one version that have its files, over
    // the link between those two. This member becomes the front when the best of them is a
    // split with it in front; any other is the plan's to route to.
    let mine = peer::placement_json(api, &model, &spec.source);
    let mut me = place::Node::of(&c.node_id(), &mine, true).with_entry(model_entry(&mine, &model), &mine, &model);
    me.hosts = true;
    me.files = Some(size);
    me.need = Some(whole);
    // (A load of it that is queued here is the one being decided.)
    me.loading = false;
    let mut nodes = vec![me];
    let fetched = registry::auto_name(super::super::web::base_of(&spec.source));
    for (id, raw) in &members {
        let entry = model_entry(raw, &model);
        let takes = raw.get("auto_models").and_then(Value::as_bool) == Some(true);
        let cached = raw
            .get("disk")
            .and_then(Value::as_array)
            .and_then(|d| {
                d.iter()
                    .find(|e| e.get("model").and_then(Value::as_str) == Some(spec.source.as_str()))
            })
            .and_then(|e| e.get("bytes").and_then(Value::as_u64));
        let mut n = place::Node::of(id, raw, true).with_entry(entry, raw, &model);
        n.files = match entry {
            Some(m) if m.get("on_disk").and_then(Value::as_bool) != Some(false) => m.get("size").and_then(Value::as_u64).or(cached),
            Some(_) => None,
            None => cached.filter(|_| takes),
        };
        n.hosts = entry.is_some() || (takes && registry::auto_name(&model));
        n.need = entry.and_then(|m| m.get("need").and_then(Value::as_u64));
        // The last layers only need the same files: a member that does not say it has them
        // (a path it does not list) is asked. Both halves must compute the same: only members
        // of this oxinfer.
        if n.files != Some(size) && !draining(raw) && raw.get("version").and_then(Value::as_str) == Some(c.version()) {
            n.tail_files = c
                .rpc(id, "POST", "/v1/cluster/probe", &json!({"id": model, "source": spec.source}))
                .and_then(|v| v.get("bytes").and_then(Value::as_u64));
        }
        nodes.push(n);
    }
    let mut about = place::Model::new(&spec.source, Some("chat"), &spec.options, size, whole, fetched);
    about.arch = crate::config::model_type(&dir).ok();
    about.link_bytes = split_token_bytes(&dir);
    // (GLM-5.4: its looped layers run once per cycle.)
    let about = about.with_layer_work(place::layer_work_cached(&dir));
    let opts = place::rank(&about, &nodes, 0, place::Purpose::Request, &place::POLICY);
    // (`here`: the model was asked of this member and nobody else can be given it: the best
    // placement that has this member in front.)
    let Some(pick) = opts.iter().find(|o| o.feasible && !o.manual && (!here || o.at == 0)) else {
        return Ok(());
    };
    // No split with this member in front (no pair has the files: the other half of the split
    // of before is gone, say): the request goes on as on a server without a cluster. A model
    // this member lists is then loaded here whole, though it is larger than the budget: the
    // budget says what is unloaded for a model, not whether a listed one is tried, and with
    // nothing else held that is the operator's to judge, here as on a single server
    // (`Registry::can_hold`). Intended, and not undone when the other member is back: the
    // split is set up again by the first request after this copy is unloaded
    // (docs/cluster.md, "A model too large for one member"; `tests::automatic_split`).
    let (0, Some(with)) = (pick.at, pick.with) else { return Ok(()) };
    let worker = nodes[with].id.clone();
    // Where it is cut: where a worker would cut it by itself (by weight, else half the layers)
    // when that fits both members and the placement asks for about half; else at the layer
    // that leaves this member the share the placement gives it, within what each can hold.
    let halves = |p: &crate::split::Plan| {
        p.bytes.unwrap_or_else(|| {
            let front = (size as u128 * p.from as u128 / p.layers.max(1) as u128) as u64;
            (front, size - front)
        })
    };
    let fits = |p: &crate::split::Plan| {
        let (f, w) = halves(p);
        f <= budget && nodes[with].budget.is_none_or(|b| w <= b)
    };
    let plan = if fits(&balanced) && (pick.share - 0.5).abs() < 0.1 {
        balanced
    } else {
        match crate::split::plan_dir_share(&dir, pick.share, Some(budget), nodes[with].budget) {
            Ok(p) if fits(&p) => p,
            _ => return Ok(()),
        }
    };
    let (front_bytes, worker_bytes) = halves(&plan);
    if status.is_none() {
        api.models.add(spec.clone())?;
    }
    let name = format!("{}/{}/{}", c.node_id(), worker, model);
    let options: serde_json::Map<String, Value> = spec
        .options
        .iter()
        .filter(|(k, _)| matches!(k.as_str(), "device" | "quant"))
        .map(|(k, v)| (k.clone(), json!(v)))
        .collect();
    let front = Arc::new(Front {
        model: model.clone(),
        worker: worker.clone(),
        name: name.clone(),
        hello: json!({"model": spec.source, "id": model, "options": options, "from": plan.from}),
        dead: AtomicBool::new(false),
        ending: AtomicU32::new(0),
        why: Mutex::new(None),
        created: Instant::now(),
        conns: Mutex::new(Vec::new()),
        cluster: Arc::downgrade(c),
        external: false,
    });
    {
        let mut st = lock(&c.auto.st);
        st.fronts.retain(|f| f.model != model);
        st.fronts.push(front.clone());
    }
    crate::split::set_dialer(&name, Some(front));
    api.models.set_split(&model, Some((name, front_bytes)));
    if api.opts.log {
        eprintln!(
            "[cluster: {model} fits no member whole ({:.1} GB): layers 0..{} here ({:.1} GB), {}..{} on member {} ({:.1} GB); {}]",
            whole as f64 / 1e9,
            plan.from,
            front_bytes as f64 / 1e9,
            plan.from,
            plan.layers,
            &worker[..8],
            worker_bytes as f64 / 1e9,
            place::line(&about, &opts, &nodes, &place::POLICY)
        );
    }
    Ok(())
}

/// What a decoded token of the model in `dir` sends across a split's link, in bytes: the row
/// the front sends (the hidden state, or GLM-5.3's hyper-connection copies of it) and the
/// logits that come back, as `f32` ([`crate::split`]'s wire format; its headers, some 40 bytes,
/// are left out). None: a configuration that is not read (not an architecture that is cut).
pub(crate) fn split_token_bytes(dir: &std::path::Path) -> Option<f64> {
    let (row, vocab) = if crate::glm5::is_model_type(&crate::config::model_type(dir).ok()?) {
        let c = crate::glm5::Glm5Config::load(dir).ok()?;
        (c.hc_mult * c.hidden_size, c.vocab_size)
    } else {
        let c = crate::config::QwenConfig::load(dir).ok()?;
        (c.hidden_size, c.vocab_size)
    };
    Some(((row + vocab) * 4) as f64)
}

/// A link for an engine of this process, outside the server's model list, to run `source` split
/// with a member: the best-connected member (or `member`: a node id's beginning, or a host
/// name) of the same oxinfer version that has the same files. The value for the engine's `split`
/// option. The engine's options that both halves must share (`device`, `quant`) go in `options`.
pub(crate) fn external_split(
    c: &Arc<Cluster>,
    api: &Api,
    source: &str,
    options: &[(&str, &str)],
    member: Option<&str>,
) -> anyhow::Result<String> {
    use anyhow::Context;
    let spec = ModelSpec::new(source)?;
    let size = api
        .models
        .size_on_disk(&spec)
        .with_context(|| format!("{source}: its files are not on this machine"))?;
    let mut best: Option<(u64, String)> = None;
    let mut why = Vec::new();
    for (id, raw) in members_up(c) {
        let name = raw.pointer("/node/name").and_then(Value::as_str).unwrap_or_default();
        if member.is_some_and(|m| !(id.starts_with(m) || name == m)) {
            continue;
        }
        if raw.get("version").and_then(Value::as_str) != Some(c.version()) {
            why.push(format!("{name}: another oxinfer version"));
            continue;
        }
        let has = c
            .rpc(&id, "POST", "/v1/cluster/probe", &json!({"id": "", "source": spec.source}))
            .and_then(|v| v.get("bytes").and_then(Value::as_u64));
        if has != Some(size) {
            why.push(format!("{name}: does not have the same files"));
            continue;
        }
        let cost = c.cost(&id).unwrap_or(u64::MAX);
        if best.as_ref().is_none_or(|b| cost < b.0) {
            best = Some((cost, id));
        }
    }
    let Some((_, worker)) = best else {
        anyhow::bail!(
            "no member of the cluster can run the last layers of {source} ({})",
            if why.is_empty() { "none is up".to_string() } else { why.join("; ") }
        );
    };
    let hello_id = format!("external:{}", spec.source);
    if let Some(f) = lock(&c.auto.st)
        .fronts
        .iter()
        .find(|f| f.external && f.worker == worker && f.hello.get("id").and_then(Value::as_str) == Some(hello_id.as_str()))
    {
        return Ok(format!("{}{}", crate::split::CLUSTER_PREFIX, f.name));
    }
    let n = lock(&c.auto.st).fronts.len();
    let name = format!("{}/{}/external-{n}", c.node_id(), worker);
    let opts: serde_json::Map<String, Value> = options
        .iter()
        .filter(|(k, _)| matches!(*k, "device" | "quant"))
        .map(|(k, v)| (k.to_string(), json!(v)))
        .collect();
    let front = Arc::new(Front {
        model: format!("external-{n}"),
        worker,
        name: name.clone(),
        hello: json!({"model": spec.source, "id": hello_id, "options": opts}),
        dead: AtomicBool::new(false),
        ending: AtomicU32::new(0),
        why: Mutex::new(None),
        created: Instant::now(),
        conns: Mutex::new(Vec::new()),
        cluster: Arc::downgrade(c),
        external: true,
    });
    lock(&c.auto.st).fronts.push(front.clone());
    crate::split::set_dialer(&name, Some(front));
    Ok(format!("{}{name}", crate::split::CLUSTER_PREFIX))
}

/// A front member's connection: loads the model's last layers if they are not in memory, then
/// serves the connection as a split worker does.
///
/// The front's next pass is waited for without a time limit (a front may stay silent for as
/// long as it lives), with a look every [`LOOK`] at whether the connection was ended here: the
/// server stops or leaves the cluster (`ended`), or the front is gone ([`TailSlot::cut`]).
/// Where the system does not wake a read on a connection that is shut down, this thread waited
/// for ever for a front whose machine went away without a word, and its layers stayed loaded.
pub(crate) fn serve_split(c: &Arc<Cluster>, mut link: Link, hello: &Value, answer: &mut Value, ended: &Ended) {
    let refuse = |link: &mut Link, msg: String| {
        let _ = super::write_json_line(link, &json!({"ok": false, "error": msg}));
    };
    let Some(api) = c.api() else { return };
    let s = |k: &str| hello.get(k).and_then(Value::as_str).unwrap_or_default();
    if s("version") != c.version() {
        return refuse(
            &mut link,
            format!(
                "a model is only split between members of the same oxinfer version (this one is {}, the front {})",
                c.version(),
                s("version")
            ),
        );
    }
    let (id, source) = (s("id").to_string(), s("model").to_string());
    // Two members that each decided, at the same moment, to be the front of the same model: the
    // one with the lower node id stays it, and refuses to be the other's worker.
    if c.auto.front_of(&id).is_some() && c.node_id() < link.peer {
        return refuse(&mut link, format!("this member is setting up a split of {id} itself: ask again"));
    }
    let slot = {
        let mut st = lock(&c.auto.st);
        match st.tails.iter().find(|t| t.front == link.peer && t.model == id) {
            Some(t) => t.clone(),
            None => {
                let t = Arc::new(TailSlot {
                    front: link.peer.clone(),
                    model: id.clone(),
                    tail: Mutex::new(None),
                    bytes: AtomicU64::new(0),
                    from: AtomicUsize::new(0),
                    idle_since: Mutex::new(None),
                    conns: Mutex::new(Vec::new()),
                });
                st.tails.push(t.clone());
                t
            }
        }
    };
    let tail = {
        let mut g = lock(&slot.tail);
        if g.is_none() {
            let Some((spec, size)) = resolve_local(&api, &id, &source) else {
                drop(g);
                return refuse(&mut link, format!("this member does not have the files of {source}"));
            };
            let mut eo = crate::engine::EngineOptions {
                cache_dir: api.models.cache_dir().map(std::path::Path::to_path_buf),
                ..Default::default()
            };
            for (k, v) in hello.get("options").and_then(Value::as_object).into_iter().flatten() {
                if let (true, Some(v)) = (matches!(k.as_str(), "device" | "quant"), v.as_str())
                    && let Err(e) = eo.set(k, v)
                {
                    drop(g);
                    return refuse(&mut link, format!("{e:#}"));
                }
            }
            // (Cut where the front says, when it does: the placement chose the layer.)
            let from = hello.get("from").and_then(Value::as_u64).map(|k| k as usize);
            let planned = api.models.path_of(&spec).and_then(|d| match from {
                Some(k) => crate::split::plan_dir_from(&d, k).ok(),
                None => crate::split::plan_dir(&d).ok(),
            });
            let bytes = match planned {
                Some(p) => p
                    .bytes
                    .map_or(size - (size as u128 * p.from as u128 / p.layers.max(1) as u128) as u64, |b| b.1),
                None => size - size / 2,
            };
            // Room for it: idle models go, as for any load, one load at a time; and it is
            // refused when what this member holds and cannot unload leaves no room for it
            // (a model in use, another front's layers).
            let _loading = match api.models.admit_outside(
                bytes,
                &format!("the last layers of {id} for member {}", &link.peer[..link.peer.len().min(8)]),
            ) {
                Ok(l) => l,
                Err(e) => {
                    drop(g);
                    if api.opts.log {
                        eprintln!("[cluster: {}]", e.message);
                    }
                    return refuse(&mut link, e.message);
                }
            };
            // (Counted from now: what this member tells the others of its memory, and what a
            // load that begins meanwhile sees.)
            slot.bytes.store(bytes.max(1), Ordering::Relaxed);
            if api.opts.log {
                eprintln!(
                    "[cluster: loading the last layers of {id} for member {} (~{:.1} GB)]",
                    &link.peer[..8],
                    bytes as f64 / 1e9
                );
            }
            match TailModel::load(&spec.source, &eo, from, "") {
                Ok(t) => {
                    slot.bytes.store(bytes.max(1), Ordering::Relaxed);
                    slot.from.store(t.plan().from, Ordering::Relaxed);
                    *g = Some(Arc::new(t));
                }
                Err(e) => {
                    slot.bytes.store(0, Ordering::Relaxed);
                    drop(g);
                    return refuse(&mut link, format!("{e:#}"));
                }
            }
        }
        g.clone().expect("loaded above")
    };
    *lock(&slot.idle_since) = None;
    answer["from"] = json!(tail.plan().from);
    if super::write_json_line(&mut link, answer).is_err() {
        return;
    }
    let mut ended = ended.clone();
    if let Ok(t) = Cut::of(link.tcp()) {
        let (server, front) = (ended, t.ended());
        ended = Arc::new(move || server() || front());
        let mut conns = lock(&slot.conns);
        conns.retain(Cut::read);
        conns.push(t);
    }
    let _ = link.tcp().set_read_timeout(Some(LOOK));
    let link = Watched {
        wire: link,
        ended: Some(ended),
        limit: None,
    };
    if let Err(e) = tail.serve(Box::new(link), &|| {})
        && api.opts.log
    {
        eprintln!("[cluster: split of {id}: {e:#}]");
    }
}

/// The periodic work: the load's figures, the splits whose other half is gone, the last layers
/// nobody uses any more, and the update of a node behind the others.
pub(crate) fn tick(c: &Arc<Cluster>, api: &Arc<Api>) {
    let a = &c.auto;
    a.sample(c, api);
    // The fronts: a worker that is gone ends the model here, so that the next request sets
    // the split up again (with whoever can take it then).
    let fronts: Vec<Arc<Front>> = lock(&a.st).fronts.clone();
    let status = api.models.status();
    for f in fronts.into_iter().filter(|f| !f.external) {
        let st = status.iter().find(|m| m.spec.id == f.model);
        let loaded = st.is_some_and(|m| m.loaded);
        let dead = f.dead.load(Ordering::Relaxed) || (loaded && c.gone(&f.worker));
        let unused = !loaded && !st.is_some_and(|m| m.busy) && f.created.elapsed() > c.timing.front_grace;
        if !dead && !unused {
            continue;
        }
        if dead {
            let again = f.ending.fetch_add(1, Ordering::Relaxed) > 0;
            if !again {
                let why = lock(&f.why).clone().unwrap_or_else(|| "the member does not answer".into());
                eprintln!(
                    "[WARNING: cluster: the split of {} with member {} ended: {why}]",
                    f.model,
                    &f.worker[..8]
                );
            }
            // Requests blocked on the member's answers end with an error now.
            f.cut();
            api.activity.cancel_model(&f.model);
            // The split is this one's until its model is unloaded: a request that takes longer
            // to end than is waited for here (ten seconds, once) keeps the model, and the next
            // tick tries again. (The split was forgotten at once before, whatever the unload
            // said: the model then stayed loaded with first layers whose last ones were gone,
            // nothing unloaded it any more, and each of its requests failed.)
            let wait = Duration::from_secs(if again { 0 } else { 10 });
            if api.models.unload_waiting(&f.model, wait).is_err_and(|e| e.status == 409) {
                continue;
            }
        }
        lock(&a.st).fronts.retain(|x| !Arc::ptr_eq(x, &f));
        // (Unless a later request set a new split up meanwhile.)
        if !lock(&a.st).fronts.iter().any(|x| x.model == f.model) {
            api.models.set_split(&f.model, None);
            crate::split::set_dialer(&f.name, None);
        }
    }
    // The last layers held for fronts.
    let tails: Vec<Arc<TailSlot>> = lock(&a.st).tails.clone();
    for t in tails {
        // (Layers that are loading are not idle, and their lock is not waited for.)
        if matches!(t.tail.try_lock(), Err(std::sync::TryLockError::WouldBlock)) {
            continue;
        }
        let active = t.active();
        if active > 0 {
            *lock(&t.idle_since) = None;
            // (Not for one missed poll, and not for a front that connects but cannot be reached.)
            if c.gone(&t.front) && lock(&c.st).members.contains_key(&t.front) {
                t.cut();
            }
            continue;
        }
        let since = *lock(&t.idle_since).get_or_insert_with(Instant::now);
        if since.elapsed() >= c.timing.tail_grace {
            lock(&a.st).tails.retain(|x| !Arc::ptr_eq(x, &t));
            if t.bytes.load(Ordering::Relaxed) > 0 && api.opts.log {
                eprintln!(
                    "[cluster: the last layers of {} are unloaded (member {} no longer uses them)]",
                    t.model,
                    &t.front[..8]
                );
            }
        }
    }
    replicas(c, api);
    migrate(c, api);
    upgrade(c, api);
}

/// The tunables of the copies of a model that has more requests than its copies serve
/// ([`replicas`]).
pub(crate) struct Replicas {
    /// Requests wait here this long without a break before another copy is loaded.
    pub after: Duration,
    /// Shorter wait for an idle GPU with the files and room to spare.
    pub cached_after: Duration,
    /// A copy is unloaded once idle this long, while another member has the model.
    pub idle_secs: f64,
    /// After a copy was asked for, none other of that model for this long.
    pub cooldown: Duration,
    /// At most this many members have a model loaded at once.
    pub max_copies: usize,
    /// A copy goes only where it would run at least this fraction of the speed here.
    pub min_speed: f64,
    /// And where it would be ready within this many seconds (no long download).
    pub max_ready_s: f64,
}

pub(crate) const REPLICAS: Replicas = Replicas {
    after: Duration::from_secs(20),
    cached_after: Duration::from_secs(2),
    idle_secs: 600.0,
    cooldown: Duration::from_secs(300),
    max_copies: 3,
    min_speed: 0.25,
    max_ready_s: 300.0,
};

/// The same in the tests' fast mode.
const REPLICAS_FAST: Replicas = Replicas {
    after: Duration::from_millis(1500),
    cached_after: Duration::from_millis(250),
    idle_secs: 3.0,
    cooldown: Duration::from_secs(5),
    ..REPLICAS
};

/// Whether model `id` is loaded on a member, as its state says: its requests, how many it runs
/// at once, and how many of them wait.
fn holding(raw: &Value, id: &str) -> Option<(usize, usize, usize)> {
    let m = model_entry(raw, id).filter(|m| m.get("loaded").and_then(Value::as_bool) == Some(true))?;
    // (Another machine's counts: bounded, as they are added to.)
    let n = |k: &str| m.get(k).and_then(Value::as_u64).unwrap_or(0).min(u32::MAX as u64) as usize;
    Some((n("requests"), n("parallel").max(1), n("queued")))
}

/// More copies of a model whose requests wait, fewer of one nobody uses.
///
/// - A model loaded here whose requests have waited here for a session for
///   [`Replicas::after`] (sooner for an idle GPU with a cached copy) without a break,
///   while no member that has it loaded has a session
///   free, gets another copy: on the member the placement ranks first for it among those that
///   have room for it without unloading what is in use or was used lately, run it at a fair
///   speed and are ready soon ([`place::rank`]). One member decides for a model: the one with
///   the lowest node id among those that have it loaded and requests of it waiting; none
///   decides while a member loads the model, and the one that did waits
///   [`Replicas::cooldown`] before the next.
/// - A copy loaded here at another member's request is unloaded once nobody used it for
///   [`Replicas::idle_secs`], while another member still has the model.
///
/// What waits moves to the new copy by itself once it is loaded ([`peer::Peers::offload`]).
fn replicas(c: &Arc<Cluster>, api: &Arc<Api>) {
    let a = &c.auto;
    let r = if c.opts.fast { &REPLICAS_FAST } else { &REPLICAS };
    let status = api.models.status();
    let members = members_up(c);
    // Copies nobody uses.
    let copies: Vec<String> = lock(&a.st).copies.keys().cloned().collect();
    for id in copies {
        let Some(m) = status.iter().find(|m| m.spec.id == id && m.loaded) else {
            // (Not loaded yet: its load is under way. Not listed any more: forgotten.)
            if !status.iter().any(|m| m.spec.id == id) {
                lock(&a.st).copies.remove(&id);
            }
            continue;
        };
        if m.busy || m.idle_secs < r.idle_secs || !members.iter().any(|(_, raw)| holding(raw, &id).is_some()) {
            continue;
        }
        if api.models.unload_waiting(&id, Duration::ZERO).unwrap_or(false) && api.opts.log {
            eprintln!(
                "[cluster: the copy of {id} loaded here is unloaded: unused for {:.0} s]",
                m.idle_secs
            );
        }
        lock(&a.st).copies.remove(&id);
    }
    // Models whose requests wait here.
    let reqs = api.activity.requests();
    let me = c.node_id();
    for m in status
        .iter()
        .filter(|m| m.loaded && m.split.is_none() && m.kind == Some(registry::Kind::Chat))
    {
        let id = &m.spec.id;
        let queued = reqs
            .iter()
            .filter(|q| {
                q.peer.is_none() && q.stage == activity::Stage::Queued && q.model.as_deref().is_some_and(|x| learn::base_model(x) == id)
            })
            .count();
        let since = {
            let mut st = lock(&a.st);
            if queued == 0 {
                st.pressure.remove(id);
                continue;
            }
            *st.pressure.entry(id.clone()).or_insert_with(Instant::now)
        };
        let waited = since.elapsed();
        if waited < r.cached_after || lock(&a.st).decided.get(id).is_some_and(|t| t.elapsed() < r.cooldown) {
            continue;
        }
        let held: Vec<(&String, (usize, usize, usize))> = members.iter().filter_map(|(mid, raw)| Some((mid, holding(raw, id)?))).collect();
        let loading = members.iter().any(|(_, raw)| {
            model_entry(raw, id).is_some_and(|e| {
                e.get("loaded").and_then(Value::as_bool) != Some(true)
                    && matches!(
                        e.get("state").and_then(Value::as_str),
                        Some("queued" | "waiting" | "downloading" | "loading")
                    )
            })
        });
        // (A session free on a copy there: requests go there, or move there, without another.)
        if loading || held.len() + 1 >= r.max_copies || held.iter().any(|(_, (n, p, _))| n < p) {
            continue;
        }
        // One member decides: the lowest node id of those whose requests of it wait.
        if held.iter().any(|(mid, (_, _, q))| *q > 0 && mid.as_str() < me.as_str()) {
            continue;
        }
        let Some((target, name, why)) = copy_target(c, api, m, &members, r, waited) else {
            continue;
        };
        lock(&a.st).decided.insert(id.clone(), Instant::now());
        if api.opts.log {
            eprintln!(
                "[cluster: requests of {id} wait here ({queued} now, for {:.0} s): another copy on {name} ({why})]",
                since.elapsed().as_secs_f64()
            );
        }
        let body = json!({
            "model": m.spec.source,
            "id": id,
            "options": m.spec.options.iter().filter(|(k, _)| k != "split_key").map(|(k, v)| (k.clone(), json!(v))).collect::<serde_json::Map<_, _>>(),
            "replica": true,
        });
        let api2 = api.clone();
        let _ = std::thread::Builder::new().name("oxinfer-cluster-copy".into()).spawn(move || {
            if let Err(e) = super::models::ask(&api2, &target, "/v1/cluster/node/load", &body) {
                eprintln!(
                    "[cluster: the copy of {} on {name}: {}]",
                    body["id"].as_str().unwrap_or("?"),
                    e.message
                );
            }
            api2.peers.nudge();
        });
    }
}

/// The loaded model `m` and the members that are up and not draining, as the placement sees
/// them ([`place::rank`]): this member first.
fn placement_of(
    c: &Cluster,
    api: &Api,
    m: &registry::EntryStatus,
    members: &[(String, Arc<Value>)],
    probe_paths: bool,
) -> (place::Model, Vec<place::Node>) {
    let id = &m.spec.id;
    let mine = peer::placement_json(api, id, &m.spec.source);
    let mut me = place::Node::of(&c.node_id(), &mine, true).with_entry(model_entry(&mine, id), &mine, id);
    me.hosts = true;
    me.files = api.models.size_on_disk(&m.spec);
    let need = api.models.need_of(&m.spec);
    me.need = Some(need).filter(|n| *n > 0);
    let mut nodes = vec![me];
    for (mid, raw) in members {
        if draining(raw) {
            continue;
        }
        let entry = model_entry(raw, id);
        let takes = raw.get("auto_models").and_then(Value::as_bool) == Some(true);
        let cached = raw
            .get("disk")
            .and_then(Value::as_array)
            .and_then(|d| {
                d.iter()
                    .find(|e| e.get("model").and_then(Value::as_str) == Some(m.spec.source.as_str()))
            })
            .and_then(|e| e.get("bytes").and_then(Value::as_u64));
        let mut n = place::Node::of(mid, raw, true).with_entry(entry, raw, id);
        n.files = match entry {
            Some(e) if e.get("on_disk").and_then(Value::as_bool) != Some(false) => e.get("size").and_then(Value::as_u64).or(cached),
            Some(_) => None,
            None => cached,
        };
        // (A path: the member is asked whether it has the same files, as for a split's last
        // layers.)
        if probe_paths && n.files.is_none() && entry.is_none() && takes && !registry::auto_name(super::super::web::base_of(&m.spec.source))
        {
            n.files = c
                .rpc(mid, "POST", "/v1/cluster/probe", &json!({"id": id, "source": m.spec.source}))
                .and_then(|v| v.get("bytes").and_then(Value::as_u64));
        }
        // (A member that does not list it is asked to list it: one that takes models on
        // request, as a request for it would.)
        n.hosts = entry.is_some() || takes;
        n.need = entry.and_then(|e| e.get("need").and_then(Value::as_u64));
        nodes.push(n);
    }
    let files = nodes.iter().filter_map(|n| n.files).max().unwrap_or(0);
    let fetched = registry::auto_name(super::super::web::base_of(&m.spec.source));
    let mut about = place::Model::new(&m.spec.source, Some("chat"), &m.spec.options, files, need, fetched);
    about.arch = m.details.as_ref().and_then(|d| d.model_type.clone());
    // (GLM-5.4's looped layers once per cycle: from its files here, else as a member that has
    // them says it.)
    let work = api
        .models
        .local_path(id)
        .and_then(|p| place::layer_work_cached(&p))
        .or_else(|| members.iter().find_map(|(_, raw)| place::layer_work_in(raw, id, &m.spec.source)));
    (about.with_layer_work(work), nodes)
}

/// Where another copy of the loaded model `m` goes ([`replicas`]): the member, its name, and
/// the placement's words for it.
fn copy_target(
    c: &Cluster,
    api: &Api,
    m: &registry::EntryStatus,
    members: &[(String, Arc<Value>)],
    r: &Replicas,
    waited: Duration,
) -> Option<(String, String, String)> {
    let (about, mut nodes) = placement_of(c, api, m, members, waited >= r.after);
    let pick = replica_pick(&about, &mut nodes, r, waited)?;
    let n = &nodes[pick.at];
    Some((n.id.clone(), n.name.clone(), pick.why))
}

/// Compare the same workload on both devices. A new copy has no history,
/// and even a single speculative reply on the original can outrun a plain decode.
pub(crate) fn replica_pick(about: &place::Model, nodes: &mut [place::Node], r: &Replicas, waited: Duration) -> Option<place::Opt> {
    if waited < r.cached_after {
        return None;
    }
    for n in nodes.iter_mut() {
        n.observed = None;
    }
    let opts = place::rank(about, nodes, 0, place::Purpose::Load, &place::POLICY);
    let here = opts.iter().find(|o| o.at == 0 && o.with.is_none())?.speed;
    opts.into_iter().find(|o| {
        let n = &nodes[o.at];
        o.at != 0
            && o.feasible
            && !o.manual
            && !o.draining
            && o.with.is_none()
            && !n.loaded
            && !n.loading
            && o.evict <= n.evictable.saturating_sub(n.recent)
            && o.ready_s <= r.max_ready_s
            && o.speed >= here * r.min_speed
            && (waited >= r.after
                || (o.how == place::How::Load
                    && o.device != "cpu"
                    && n.requests == 0
                    && n.reserved == 0
                    && o.evict == 0
                    && (n.unified
                        || n.vram_free
                            .is_none_or(|free| free >= n.need.unwrap_or(about.need).saturating_add(place::POLICY.vram_spare)))))
    })
}

/// The tunables of moving a loaded model to a member much faster for it ([`migrate`]).
pub(crate) struct Migrate {
    /// That member runs it at least this many times as fast as this one (the placement's
    /// estimates on both, not what was seen here: one cost model for both sides).
    pub factor: f64,
    /// And the time it saves on the work expected of the model here within
    /// [`Migrate::cooldown`] (what it produced here in as long before, at least one answer:
    /// [`place::POLICY`]'s `horizon_request`) is at least this many times what loading it
    /// there takes (its `ready_secs`).
    pub payback: f64,
    /// It could take it, the model being lightly used here, for this long without a break.
    pub settle: Duration,
    /// After a model was moved (from here, or here from elsewhere), it is not moved for this
    /// long.
    pub cooldown: Duration,
    /// It is ready there within this many seconds (no long download).
    pub max_ready_s: f64,
    /// The copy there is loaded within this long, or the move is given up (it stays here).
    pub patience: Duration,
    /// Once it is, the copy here is unloaded as soon as no request of it runs or waits here;
    /// after this long without such a moment, the move is given up (both copies stay).
    pub unload_within: Duration,
}

/// Why each figure (docs/cluster.md, "A loaded model moves"):
///
/// - `factor`: each side's speed is an estimate. Against 23 GPU runs on four machines (CUDA
///   and Metal, plain and with the MTP draft) they are within 12%, against 19 CPU runs on two
///   within 20% (`the_estimates_against_runs`); a mixture of experts, a compute-bound model and
///   the L40S were not run. Off by a third in opposite directions, an estimated ratio of
///   `(1 + 1/3) / (1 - 1/3)` = 2 is still at least 1: the member taken is not slower than
///   this one. Within the 20% seen, 1.5 would do; 2 keeps the third for what was not run.
/// - `payback`: the copy here serves until the copy there is loaded, so a move costs no
///   request a wait; it costs that member the load (`ready_secs`, which also stands for the
///   conversations' caches read again there) and the risk of a wrong estimate. Saving at
///   least that much time within the period a move holds (`cooldown`) is the least a move
///   must bring.
/// - `settle`: a member free for one answer is between two requests, not free; 2 minutes is
///   an answer of 2,000 tokens at 17 tokens/s, and eight of an idle cluster's heartbeats
///   (15 s), so a member that is busy now and then is seen busy within it.
/// - `cooldown`: a move may take up to `max_ready_s` (5 min) of a member's time: 30 minutes
///   between two moves of a model keeps that to a sixth of the time even for such a move,
///   and at 3% for a load of a minute.
/// - `max_ready_s`: as for another copy ([`REPLICAS`]): a load, not a long download.
/// - `patience`: twice `max_ready_s`: the load and the polls that tell of it.
/// - `unload_within`: one `cooldown`: a model that is in use here all that time stays.
pub(crate) const MIGRATE: Migrate = Migrate {
    factor: 2.0,
    payback: 1.0,
    settle: Duration::from_secs(120),
    cooldown: Duration::from_secs(1800),
    max_ready_s: 300.0,
    patience: Duration::from_secs(600),
    unload_within: Duration::from_secs(1800),
};

/// The same in the tests' fast mode.
const MIGRATE_FAST: Migrate = Migrate {
    settle: Duration::from_millis(1500),
    cooldown: Duration::from_secs(30),
    patience: Duration::from_secs(60),
    unload_within: Duration::from_secs(60),
    ..MIGRATE
};

/// A loaded model moves to a member that runs it much faster, once that member is free for it.
///
/// - A chat model loaded here (not split, not a copy another member asked for, not moved
///   within [`Migrate::cooldown`]) whose requests do not wait here (at most one runs) may go
///   to the member the placement ranks first among those that are idle, have room for it
///   without unloading what is in use or was used lately, have it ready within
///   [`Migrate::max_ready_s`] and run it [`Migrate::factor`] times as fast as here. That
///   holds for [`Migrate::settle`] without a break, with the same member, before anything is
///   done. One member decides for a model: the one with the lowest node id of those that have
///   it loaded, while none loads it.
/// - The member is asked to load it ([`super::models`]'s `node/load`, `migrated`). Requests go
///   there by themselves once it is loaded (the routing takes the member that ends them first,
///   and requests that wait here move to it: [`peer::Peers::offload`]).
/// - Then the copy here is unloaded as soon as no request of it runs or waits here: a request
///   that started here ends here. A copy that is not loaded there within
///   [`Migrate::patience`] leaves the model here.
///
/// Off with `cluster_migrate=0`.
fn migrate(c: &Arc<Cluster>, api: &Arc<Api>) {
    if c.opts.no_migrate {
        return;
    }
    let a = &c.auto;
    let r = if c.opts.fast { &MIGRATE_FAST } else { &MIGRATE };
    let status = api.models.status();
    let members = members_up(c);
    let reqs = api.activity.requests();
    let of = |id: &str| {
        reqs.iter()
            .filter(|q| q.peer.is_none() && q.model.as_deref().is_some_and(|x| learn::base_model(x) == id))
            .map(|q| q.stage)
            .collect::<Vec<activity::Stage>>()
    };
    // The moves under way.
    let moving: Vec<(String, (String, String, Instant))> = lock(&a.st).moving.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    for (id, (to, name, since)) in moving {
        let done = |why: &str| {
            if api.opts.log && !why.is_empty() {
                eprintln!("[cluster: {id} to {name}: {why}]");
            }
            lock(&a.st).moving.remove(&id);
        };
        let Some(here) = status.iter().find(|m| m.spec.id == id && m.loaded) else {
            done("");
            continue;
        };
        let there = members
            .iter()
            .find(|(mid, _)| *mid == to)
            .is_some_and(|(_, raw)| holding(raw, &id).is_some());
        if !there {
            if since.elapsed() > r.patience {
                done("not loaded there in time; it stays here");
            }
            continue;
        }
        if here.busy || !of(&id).is_empty() {
            if since.elapsed() > r.patience + r.unload_within {
                done("still in use here; both copies stay");
            }
            continue;
        }
        // (A request that comes meanwhile keeps it: in use, it is not unloaded.)
        if api.models.unload_waiting(&id, Duration::ZERO).unwrap_or(false) {
            done("loaded there, unloaded here");
        }
    }
    let me = c.node_id();
    for m in status
        .iter()
        .filter(|m| m.loaded && m.split.is_none() && m.kind == Some(registry::Kind::Chat))
    {
        let id = &m.spec.id;
        let calm = {
            let st = lock(&a.st);
            let recent = |t: Option<&Instant>| t.is_some_and(|t| t.elapsed() < r.cooldown);
            !st.moving.contains_key(id) && !st.copies.contains_key(id) && !recent(st.arrived.get(id)) && !recent(st.moved.get(id))
        };
        let stages = of(id);
        let light = !stages.contains(&activity::Stage::Queued) && stages.len() <= 1;
        // One member decides: the lowest node id of those that have it loaded; none while a
        // member loads it.
        let first = !members
            .iter()
            .any(|(mid, raw)| mid.as_str() < me.as_str() && holding(raw, id).is_some());
        let loading = members.iter().any(|(_, raw)| {
            model_entry(raw, id).is_some_and(|e| {
                e.get("loaded").and_then(Value::as_bool) != Some(true)
                    && matches!(
                        e.get("state").and_then(Value::as_str),
                        Some("queued" | "waiting" | "downloading" | "loading")
                    )
            })
        });
        let target = (calm && light && first && !loading)
            .then(|| migrate_target(c, api, m, &members, r, expected_work(api, id, r.cooldown)))
            .flatten();
        let Some((to, name, why)) = target else {
            lock(&a.st).could_move.remove(id);
            continue;
        };
        let since = {
            let mut st = lock(&a.st);
            let e = st.could_move.entry(id.clone()).or_insert_with(|| (to.clone(), Instant::now()));
            if e.0 != to {
                *e = (to.clone(), Instant::now());
            }
            e.1
        };
        if since.elapsed() < r.settle {
            continue;
        }
        {
            let mut st = lock(&a.st);
            st.could_move.remove(id);
            st.moved.insert(id.clone(), Instant::now());
            st.moving.insert(id.clone(), (to.clone(), name.clone(), Instant::now()));
        }
        if api.opts.log {
            eprintln!("[cluster: {id} moves to {name}, which runs it much faster ({why}); unloaded here once loaded there]");
        }
        let body = json!({
            "model": m.spec.source,
            "id": id,
            "options": m.spec.options.iter().filter(|(k, _)| k != "split_key").map(|(k, v)| (k.clone(), json!(v))).collect::<serde_json::Map<_, _>>(),
            "migrated": true,
        });
        let api2 = api.clone();
        let _ = std::thread::Builder::new().name("oxinfer-cluster-move".into()).spawn(move || {
            if let Err(e) = super::models::ask(&api2, &to, "/v1/cluster/node/load", &body) {
                eprintln!("[cluster: moving {} to {name}: {}]", body["id"].as_str().unwrap_or("?"), e.message);
            }
            api2.peers.nudge();
        });
    }
}

/// The tokens model `id` is expected to produce here within `within`: what its requests run
/// here produced in as long before (of the last ones finished), and at least one answer
/// ([`place::POLICY`]'s `horizon_request`).
fn expected_work(api: &Api, id: &str, within: Duration) -> f64 {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let seen: u64 = api
        .activity
        .recent()
        .iter()
        .filter(|v| v.get("peer").is_none_or(Value::is_null))
        .filter(|v| v.get("model").and_then(Value::as_str).is_some_and(|x| learn::base_model(x) == id))
        .filter(|v| {
            v.get("started")
                .and_then(Value::as_u64)
                .is_some_and(|t| now.saturating_sub(t) <= within.as_secs())
        })
        .filter_map(|v| v.get("tokens").and_then(Value::as_u64))
        .sum();
    (seen as f64).max(place::POLICY.horizon_request)
}

/// Whether moving a model to a member that runs it at `there` tokens per second, ready in
/// `ready_s`, from here where it runs at `here`, saves on `work` tokens what [`Migrate`]
/// asks: [`Migrate::factor`] times the speed, and [`Migrate::payback`] times the load's time.
pub(crate) fn move_pays(here: f64, there: f64, ready_s: f64, work: f64, r: &Migrate) -> bool {
    let saved = work / here.max(1e-9) - work / there.max(1e-9);
    there >= here * r.factor && saved >= ready_s * r.payback
}

/// The rule of [`migrate_target`] over the members as they describe themselves (`nodes[0]`:
/// this one, where the model is loaded): the speed here, and the placement it would move to.
pub(crate) fn migrate_pick(about: &place::Model, mut nodes: Vec<place::Node>, r: &Migrate, work: f64) -> Option<(f64, place::Opt)> {
    // (Estimates on both sides: what was seen here is not compared with a guess there.)
    for n in &mut nodes {
        n.observed = None;
    }
    let opts = place::rank(about, &nodes, 0, place::Purpose::Load, &place::POLICY);
    let here = opts.iter().find(|o| o.at == 0 && o.with.is_none())?.speed;
    let pick = opts.into_iter().find(|o| {
        let n = &nodes[o.at];
        o.at != 0
            && o.feasible
            && !o.manual
            && o.with.is_none()
            && !n.loaded
            && !n.loading
            && n.requests == 0
            && o.evict <= n.evictable.saturating_sub(n.recent)
            && o.ready_s <= r.max_ready_s
            && move_pays(here, o.speed, o.ready_s, work, r)
    })?;
    Some((here, pick))
}

/// Where the loaded model `m` would run [`Migrate::factor`] times as fast as here and save
/// more than its load on the expected `work` ([`move_pays`], [`migrate`]): the member, its
/// name, and the placement's words for it.
fn migrate_target(
    c: &Cluster,
    api: &Api,
    m: &registry::EntryStatus,
    members: &[(String, Arc<Value>)],
    r: &Migrate,
    work: f64,
) -> Option<(String, String, String)> {
    let (about, nodes) = placement_of(c, api, m, members, true);
    let (here, pick) = migrate_pick(&about, nodes.clone(), r, work)?;
    let n = &nodes[pick.at];
    Some((
        n.id.clone(),
        n.name.clone(),
        format!(
            "{:.0} tok/s there, {here:.0} here: {:.0} s saved on {work:.0} tokens for a load of {:.0} s; {}",
            pick.speed,
            work / here.max(1e-9) - work / pick.speed.max(1e-9),
            pick.ready_s,
            pick.why
        ),
    ))
}

/// A member that sees a newer oxinfer in the cluster, or whose own release check found a newer
/// published release (`web::published_release`: no member needs to run it yet), updates itself
/// once it has no work: it
/// first tells the others it is draining, so that they stop sending it requests, and one member
/// does so at a time (the one with the lowest node id among those ready).
fn upgrade(c: &Arc<Cluster>, api: &Arc<Api>) {
    let a = &c.auto;
    let mine = super::peer::version_fields(c.version());
    let members = members_up(c);
    let newest = members
        .iter()
        .filter_map(|(_, r)| r.get("version").and_then(Value::as_str))
        .max_by_key(|v| super::peer::version_fields(v))
        .filter(|v| super::peer::version_fields(v) > mine)
        .map(str::to_string);
    let set = |state: &'static str, note: Option<String>, draining: bool| {
        let mut st = lock(&a.st);
        st.upgrade_state = state;
        st.note = note;
        if !draining {
            st.drain_since = None;
        }
        st.draining = draining;
    };
    // What this member's own check found (compared with the version it says it runs).
    let published = super::super::web::published_release(api).filter(|(v, _)| super::peer::version_fields(v) > mine);
    let for_release = newest.is_none() && published.is_some();
    {
        let mut st = lock(&a.st);
        st.newest = newest.clone();
        st.published = published.as_ref().map(|p| p.0.clone());
        st.for_release = for_release;
    }
    // A newer member first: what it runs is what the cluster is moving to.
    let (newest, cannot) = match (newest, published) {
        (Some(n), _) => (n, None),
        (None, Some(p)) => p,
        (None, None) => return set("current", None, false),
    };
    let what = if for_release {
        format!("oxinfer {newest} is published")
    } else {
        format!("oxinfer {newest} is in the cluster")
    };
    if let Err(why) = a.can_update(api) {
        return set("blocked", Some(format!("{what}; this member does not update itself: {why}")), false);
    }
    if let Some(why) = cannot {
        return set("blocked", Some(format!("{what}; this member cannot install it: {why}")), false);
    }
    if lock(&a.st).next_try.is_some_and(|t| Instant::now() < t) {
        let note = lock(&a.st).note.clone();
        return set("no_release", note, false);
    }
    let busy = if !api.activity.requests().is_empty() {
        Some("requests are running".to_string())
    } else if a.in_split(api) {
        Some("it is half of a split model in use".to_string())
    } else {
        super::super::web::busy_reason(api)
    };
    if let Some(why) = busy {
        return set("waiting", Some(format!("updates to oxinfer {newest} once idle ({why})")), false);
    }
    // One at a time.
    let me = c.node_id();
    let state_of = |r: &Value| {
        r.pointer("/node/upgrade/state")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    };
    let others: Vec<(String, String, bool)> = members.iter().map(|(id, r)| (id.clone(), state_of(r), draining(r))).collect();
    let turn = !others
        .iter()
        .any(|(id, s, d)| (*d || s == "upgrading") || ((s == "ready" || s == "draining") && *id < me));
    if !turn {
        return set("ready", Some(format!("updates to oxinfer {newest} after another member")), false);
    }
    let since = {
        let mut st = lock(&a.st);
        *st.drain_since.get_or_insert_with(Instant::now)
    };
    if since.elapsed() < c.timing.drain {
        return set("draining", Some(format!("draining to update to oxinfer {newest}")), true);
    }
    {
        let mut st = lock(&a.st);
        st.upgrading = true;
        st.upgrade_state = "upgrading";
    }
    if api.opts.log {
        eprintln!("[cluster: {what} and this member is idle: updating]");
    }
    let updater = lock(&a.st).updater.clone();
    let job = match updater {
        Some(u) => u(api),
        None => super::super::web::update_now(api),
    };
    // Still here: nothing was installed, or the restart failed.
    let state = job.get("state").and_then(Value::as_str).unwrap_or("error");
    let note = match state {
        "up_to_date" => format!(
            "{}the latest published release ({}) is not newer than this member's {}",
            if for_release { String::new() } else { format!("{what}, but ") },
            job.get("version").and_then(Value::as_str).unwrap_or("?"),
            c.version()
        ),
        "updated" => job
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("installed: restart oxinfer")
            .to_string(),
        _ => format!(
            "the update failed: {}",
            job.get("error").and_then(Value::as_str).unwrap_or("unknown error")
        ),
    };
    if api.opts.log {
        eprintln!("[cluster: {note}]");
    }
    let mut st = lock(&a.st);
    st.upgrading = false;
    st.draining = false;
    st.drain_since = None;
    st.upgrade_state = "no_release";
    st.note = Some(note);
    st.next_try = Some(Instant::now() + c.timing.upgrade_retry);
}
