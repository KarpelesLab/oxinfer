//! The models of a cluster as one list, and their management from any member (docs/cluster.md,
//! "The models of a cluster").
//!
//! Every member tells the others what it lists, what it has loaded, what is in its cache and
//! what it downloads ([`super::Cluster::advert`]); from that, any member answers `GET
//! /v1/cluster/models` with every model the cluster has and where. A load, an unload or a
//! download asked of one member (`POST /v1/cluster/models/load`, `/unload`, `/v1/cluster/downloads`)
//! is done on the member it belongs on: the one the resolver's rules rank first
//! ([`super::place::rank`]: one cost model for every placement), or the one the operator names.
//!
//! Who may ask: the operator is authorized on the member they talk to, by the management API's
//! rules ([`Api::manage`]: a loopback listener or the API key). That member then asks the
//! target over a cluster link, on endpoints served to members only (`/v1/cluster/node/...`): the
//! link's mutual TLS, which only holders of the cluster secret can set up, is the authority
//! between members. Nothing here is served to a network client without the operator's rights,
//! and the secret is never sent.

use super::super::capabilities::Transcription;
use super::super::peer::{self, Standing, Wire};
use super::super::{Api, ApiError, ApiRequest, ApiResponse, ApiResult, Kind, Output, registry, web};
use super::{lock, place};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

/// A member as the model list sees it (this one first).
struct Seat {
    id: String,
    name: String,
    me: bool,
    /// `up`, `down`, `draining`, `upgrading`, `incompatible`.
    state: &'static str,
    /// What it last said of itself.
    raw: Option<Arc<Value>>,
    /// As a place to run things now (None: it does not answer, or speaks another protocol).
    standing: Option<Standing>,
}

impl Seat {
    fn json(&self) -> Value {
        json!({"id": self.id, "name": self.name, "self": self.me})
    }

    fn raw(&self) -> Option<&Value> {
        self.raw.as_deref().filter(|_| self.standing.is_some())
    }

    fn backend(&self) -> Option<&str> {
        self.raw.as_ref()?.pointer("/device/backend")?.as_str()
    }
}

fn name_of(raw: Option<&Value>, id: &str) -> String {
    raw.and_then(|r| r.pointer("/node/name"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| id[..id.len().min(8)].to_string())
}

/// A picker only needs to know where each model is. A member list or download
/// monitor needs no models at all. Only placement needs full node adverts.
#[derive(Clone, Copy, PartialEq)]
enum View {
    Full,
    /// Management controls without speculative placements for every checkpoint.
    Picker,
    Inventory,
    Members,
    Downloads,
}

impl View {
    fn requested(req: &ApiRequest) -> Self {
        match req.query_param("view").as_deref() {
            Some("picker") => Self::Picker,
            Some("inventory") => Self::Inventory,
            Some("members") => Self::Members,
            _ => Self::Full,
        }
    }

    fn local(self, api: &Api) -> Value {
        let c = &api.cluster;
        if matches!(self, Self::Full | Self::Picker) {
            return peer::node_json(api);
        }
        let mut me = json!({"node": {"name": c.name}});
        if self == Self::Downloads {
            me["downloads"] = json!(web::downloads_brief(api));
            return me;
        }
        let (backend, gpu) = c.backend();
        let space = crate::model_cache::disk_space(api.models.cache_dir());
        me["version"] = json!(c.version());
        me["auto_models"] = json!(api.opts.auto_models && api.admin());
        me["device"] = json!({"backend": backend, "name": gpu.map(|g| &g.name)});
        me["memory"] = json!({"budget": api.models.budget(), "free": api.memory_free()});
        me["cache"] = json!({"free": space.map(|d| d.0), "total": space.map(|d| d.1)});
        if self == Self::Inventory {
            me["disk"] = (*c.disk(api)).clone();
            me["models"] = api
                .models
                .status()
                .iter()
                .map(|s| {
                    let path = api.models.path_of(&s.spec);
                    let mut model = json!({
                        "id": s.spec.id, "kind": s.kind.map(Kind::as_str),
                        "source": s.spec.source, "loaded": s.loaded, "on_disk": path.is_some(),
                    });
                    api.describe_model(&mut model, &s.spec.id, s.kind, s.caps);
                    peer::describe_availability(api, &mut model, s);
                    model
                })
                .collect();
        }
        me
    }
}

fn seats(api: &Api) -> Vec<Seat> {
    seats_for(api, View::Full)
}

/// This member, then the others it knows (not those that left).
fn seats_for(api: &Api, view: View) -> Vec<Seat> {
    let c = &api.cluster;
    let me = view.local(api);
    let id = c.node_id();
    let state = if c.auto.upgrading() {
        "upgrading"
    } else if c.auto.draining() {
        "draining"
    } else {
        "up"
    };
    let mut out = vec![Seat {
        name: name_of(Some(&me), &id),
        id,
        me: true,
        state,
        raw: Some(Arc::new(me)),
        standing: Some(Standing {
            draining: c.auto.draining(),
            version: peer::version_fields(c.version()),
            device: c.device_rank(),
            far: 0,
            free: api.memory_free(),
            budget: api.models.budget(),
            suspect: false,
            held: Some(api.models.held()),
            limit: api.models.limit,
        }),
    }];
    if !c.enabled() {
        return out;
    }
    // (The peers' states are read once the cluster's own is let go of.)
    let members: Vec<_> = lock(&c.st)
        .members
        .iter()
        .filter(|(_, m)| !m.peer.is_gone())
        .map(|(id, m)| (id.clone(), m.peer.clone(), m.incompatible.is_some()))
        .collect();
    for (id, p, incompatible) in members {
        let raw = p.snapshot();
        let up = p.is_up() && !incompatible;
        let said = |at: &str| raw.as_ref().and_then(|r| r.pointer(at));
        let state = match (incompatible, up) {
            (true, _) => "incompatible",
            (false, false) => "down",
            _ if said("/node/upgrade/state").and_then(Value::as_str) == Some("upgrading") => "upgrading",
            _ if said("/node/draining").and_then(Value::as_bool) == Some(true) => "draining",
            _ => "up",
        };
        out.push(Seat {
            name: name_of(raw.as_deref(), &id),
            standing: if up { p.standing(api) } else { None },
            id,
            me: false,
            state,
            raw,
        });
    }
    out
}

fn array<'a>(raw: &'a Value, key: &str) -> &'a [Value] {
    raw.get(key).and_then(Value::as_array).map_or(&[], Vec::as_slice)
}

fn text<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

fn flag(v: &Value, key: &str) -> bool {
    v.get(key).and_then(Value::as_bool) == Some(true)
}

/// The cache entry of a member that loads as `spec`.
fn on_disk<'a>(raw: &'a Value, spec: &str) -> Option<&'a Value> {
    array(raw, "disk").iter().find(|d| text(d, "model") == Some(spec))
}

fn gb(b: u64) -> String {
    let g = b as f64 / 1e9;
    if g >= 10.0 {
        format!("{g:.0} GB")
    } else if g >= 1.0 {
        format!("{g:.1} GB")
    } else {
        format!("{:.0} MB", b as f64 / 1e6)
    }
}

/// A load in progress, as [`web::load_state`] names it.
fn moving(state: Option<&str>) -> bool {
    matches!(state, Some("queued" | "waiting" | "downloading" | "loading"))
}

// ---- where a load goes ------------------------------------------------------------------------

/// The model a load is about.
struct Query<'a> {
    id: &'a str,
    source: &'a str,
    options: &'a [(String, String)],
    /// The size of its files on this member, when it was looked for (a load by hand: a path,
    /// or what was downloaded since the cache was last listed).
    local: Option<u64>,
    /// What the ranking is for: a load by hand (what the list shows), or a request.
    purpose: place::Purpose,
}

impl Query<'_> {
    fn option(&self, key: &str) -> Option<&str> {
        self.options.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }
}

/// A member as a place for a load by hand.
struct Place {
    seat: usize,
    /// `loaded` (it is, there), `load` (the files are there), `split` (there and on another
    /// member, too large for either), `download` (they would be fetched first), `missing` (they
    /// are not there and cannot be fetched: a path).
    how: &'static str,
    why: String,
    files: Option<u64>,
    need: Option<u64>,
    /// The model takes more than the member's memory, and no split makes it fit.
    never: bool,
    no_room: bool,
    draining: bool,
    /// The other member of a split.
    with: Option<usize>,
    /// The placement's estimates ([`place::opt_json`]).
    est: Value,
}

impl Place {
    fn json(&self, seats: &[Seat]) -> Value {
        let s = &seats[self.seat];
        let st = s.standing.as_ref();
        let mut v = s.json();
        v["how"] = json!(self.how);
        v["why"] = json!(self.why);
        v["files"] = json!(self.files);
        v["need"] = json!(self.need);
        v["fits"] = json!(!self.never);
        v["room"] = json!(!self.no_room);
        v["backend"] = json!(s.backend());
        v["free"] = json!(st.and_then(|x| x.free));
        v["budget"] = json!(st.and_then(|x| x.budget));
        v["draining"] = json!(self.draining);
        v["with"] = json!(self.with.map(|w| seats[w].json()));
        v["est"] = self.est.clone();
        v
    }
}

/// Where a load of a model may go: a row per member that answers, best first, and the ranking
/// they come from.
struct Ranked {
    places: Vec<Place>,
    /// [`place::report`]: the class, the one line, the placements with their figures.
    report: Value,
}

/// Immutable facts for ranking a whole catalogue against one member. In
/// particular Node::of sums that member's active, evictable and reserved
/// memory across *all* its models. Compute those totals once per response.
/// A single explicit placement skips the index entirely.
struct PlacementIndex<'a> {
    node: place::Node,
    models: HashMap<&'a str, Vec<&'a Value>>,
    disk: HashMap<&'a str, Vec<(usize, &'a Value)>>,
    partial: HashMap<&'a str, &'a Value>,
}

impl<'a> PlacementIndex<'a> {
    fn new(s: &'a Seat) -> Option<Self> {
        let raw = s.raw()?;
        let mut index = Self {
            node: place::Node::of(&s.id, raw, true),
            models: HashMap::new(),
            disk: HashMap::new(),
            partial: HashMap::new(),
        };
        for m in array(raw, "models") {
            if let Some(id) = text(m, "id") {
                index.models.entry(id).or_default().push(m);
            }
        }
        for (i, d) in array(raw, "disk").iter().enumerate() {
            if let Some(name) = text(d, "model") {
                index.disk.entry(name).or_default().push((i, d));
            }
        }
        for p in array(raw, "partial") {
            if let Some(name) = text(p, "name") {
                index.partial.entry(name).or_insert(p);
            }
        }
        Some(index)
    }

    /// Match arch_in and layer_work_in: the first usable listed value,
    /// then the first disk value matching either the alias or the source,
    /// in the order the member reported them. A preset tries its base first.
    fn fact<T>(&self, id: &str, base: &str, source: &str, read: impl Fn(&Value) -> Option<T>) -> Option<T> {
        let disk = |key: &str| self.disk.get(key).into_iter().flatten().find_map(|(i, d)| Some((*i, read(d)?)));
        self.models.get(id).into_iter().flatten().find_map(|m| read(m)).or_else(|| {
            disk(id)
                .into_iter()
                .chain(disk(base))
                .min_by_key(|(i, _)| *i)
                .or_else(|| (source != base).then(|| disk(source)).flatten())
                .map(|(_, x)| x)
        })
    }
}

/// The members a load of the model may go to, best first, by the placement's cost model
/// ([`place::rank`]) over what each member last said. A row per member that answers: its best
/// placement (the model whole there, or split with it in front).
fn places(seats: &[Seat], index: Option<&[Option<PlacementIndex<'_>>]>, q: &Query) -> Ranked {
    // A preset is its base model's files.
    let files_of = web::base_of(q.source);
    let mut kind = q.option("kind").map(str::to_string);
    // A repo id or a preset is fetched where it is missing; a path is where it is.
    let fetched = registry::auto_name(files_of);
    let folder = crate::model_cache::folder_name(files_of).ok();
    // (The seat of each node: the members that answer.)
    let mut at: Vec<usize> = Vec::new();
    let mut nodes: Vec<place::Node> = Vec::new();
    for (n, s) in seats.iter().enumerate() {
        let (Some(raw), Some(_)) = (s.raw(), s.standing.as_ref()) else {
            continue;
        };
        // The same model: listed under this name from this source.
        let facts = index.and_then(|v| v[n].as_ref());
        let matches = |m: &&Value| text(m, "id") == Some(q.id) && text(m, "source").is_none_or(|x| x == q.source);
        let entry = match facts {
            Some(f) => f.models.get(q.id).into_iter().flatten().copied().find(matches),
            None => array(raw, "models").iter().find(matches),
        };
        let cached = match facts {
            Some(f) => f
                .disk
                .get(files_of)
                .or_else(|| f.disk.get(q.source))
                .and_then(|v| v.first())
                .map(|(_, d)| *d),
            None => on_disk(raw, files_of).or_else(|| on_disk(raw, q.source)),
        };
        if kind.is_none() {
            kind = entry
                .and_then(|m| text(m, "kind"))
                .or_else(|| cached.and_then(|d| text(d, "kind")))
                .map(str::to_string);
        }
        let listed_files = entry.filter(|m| m.get("on_disk").and_then(Value::as_bool) != Some(false));
        let files = listed_files
            .and_then(|m| m.get("size").and_then(Value::as_u64))
            .or_else(|| cached.and_then(|d| d.get("bytes").and_then(Value::as_u64)))
            .or(q.local.filter(|_| s.me));
        // What it takes there: as the registry counts it (`memory_gb`, else the files, less
        // when they are quantized at load).
        let factor = match q.option("quant") {
            _ if q.source.contains(':') || q.source.to_ascii_lowercase().ends_with(".gguf") => 1.0,
            Some("q4" | "q4_0") => 0.3,
            Some("q8" | "int8") => 0.55,
            _ => 1.0,
        };
        let need = q
            .option("memory_gb")
            .and_then(|g| g.parse::<f64>().ok())
            .map(|g| (g * 1e9) as u64)
            .or_else(|| listed_files.and_then(|m| m.get("need").and_then(Value::as_u64)))
            .or(files.map(|f| (f as f64 * factor) as u64));
        let base = facts.map_or_else(|| place::Node::of(&s.id, raw, true), |f| f.node.clone());
        let mut node = base.with_entry(entry, raw, q.id);
        node.name = s.name.clone();
        // (A load by hand may be asked of any member.)
        node.hosts = true;
        node.files = files;
        node.need = need;
        node.partial = folder
            .as_deref()
            .and_then(|name| match facts {
                Some(f) => f.partial.get(name).copied(),
                None => array(raw, "partial").iter().find(|p| text(p, "name") == Some(name)),
            })
            .and_then(|p| p.get("bytes").and_then(Value::as_u64))
            .unwrap_or(0);
        at.push(n);
        nodes.push(node);
    }
    // A member without the files takes what it takes where they are.
    let known = nodes.iter().filter_map(|x| x.need).max().unwrap_or(0);
    let size = nodes.iter().filter_map(|x| x.files).max().unwrap_or(0);
    let mut model = place::Model::new(q.source, kind.as_deref(), q.options, size, known, fetched);
    model.arch = match index {
        Some(members) => members.iter().flatten().find_map(|f| {
            f.fact(q.id, files_of, q.source, |v| {
                text(v, "arch").filter(|a| !a.is_empty()).map(str::to_owned)
            })
        }),
        None => seats
            .iter()
            .filter_map(Seat::raw)
            .find_map(|raw| place::arch_in(raw, q.id, files_of).or_else(|| place::arch_in(raw, q.id, q.source))),
    };
    // (What a split's token sends: from its configuration, when it is a path here.)
    let path = std::path::Path::new(q.source);
    model.link_bytes = path.is_absolute().then(|| super::auto::split_token_bytes(path)).flatten();
    // (GLM-5.4's looped layers once per cycle: from its configuration and headers, when it is
    // a path here, else as a member that has its files says it.)
    let work = path
        .is_absolute()
        .then(|| place::layer_work_cached(path))
        .flatten()
        .or_else(|| match index {
            Some(members) => members
                .iter()
                .flatten()
                .find_map(|f| f.fact(q.id, files_of, q.source, |v| v.get("layer_work").and_then(place::layer_work_from))),
            None => seats
                .iter()
                .filter_map(Seat::raw)
                .find_map(|raw| place::layer_work_in(raw, q.id, files_of).or_else(|| place::layer_work_in(raw, q.id, q.source))),
        });
    let model = model.with_layer_work(work);
    // (This member is the first seat, and always answers.)
    let opts = place::rank(&model, &nodes, 0, q.purpose, &place::POLICY);
    let mut out: Vec<Place> = Vec::new();
    for o in opts.iter().filter(|o| !o.manual) {
        if out.iter().any(|p| p.seat == at[o.at]) {
            continue;
        }
        let n = &nodes[o.at];
        out.push(Place {
            seat: at[o.at],
            how: o.how.as_str(),
            why: o.why.clone(),
            files: n.files,
            need: n.need.or(Some(known).filter(|k| *k > 0)),
            never: o.never,
            no_room: o.no_room,
            draining: o.draining,
            with: o.with.map(|w| at[w]),
            est: place::opt_json(&model, o, &nodes, 0),
        });
    }
    Ranked {
        places: out,
        report: place::report(&model, &opts, &nodes, 0, &place::POLICY),
    }
}

/// The member a request names: `self` (`local`, `here`), a node id or its beginning, a host
/// name.
fn find_seat(seats: &[Seat], name: &str) -> ApiResult<usize> {
    let name = name.trim();
    let found = if matches!(name, "self" | "local" | "here") {
        Some(0)
    } else {
        seats
            .iter()
            .position(|s| s.id == name)
            .or_else(|| seats.iter().position(|s| s.name.eq_ignore_ascii_case(name)))
            .or_else(|| seats.iter().position(|s| name.len() >= 4 && s.id.starts_with(name)))
    };
    let at = found.ok_or_else(|| {
        let known: Vec<&str> = seats.iter().map(|s| s.name.as_str()).collect();
        ApiError::new(404, format!("no member {name:?} in this cluster (members: {})", known.join(", ")))
            .param("member")
            .code("member_not_found")
    })?;
    if seats[at].standing.is_none() {
        return Err(
            ApiError::new(409, format!("member {} does not answer ({})", seats[at].name, seats[at].state))
                .param("member")
                .code("peer_unavailable"),
        );
    }
    Ok(at)
}

// ---- where a download goes --------------------------------------------------------------------

/// The members that have `spec`'s files (`have`), and those a download of it may go to, best
/// first. `total`: the bytes of the download, when the caller knows them.
fn download_places(seats: &[Seat], spec: &str, total: Option<u64>) -> (Vec<Value>, Vec<Value>, Option<u64>) {
    let folder = crate::model_cache::folder_name(spec).ok();
    let mut have = Vec::new();
    // (draining, does not fit the budget, too little disk, the placement's order, nothing of
    // it there, the CPU, no room now, version, free memory, far, member), and what is shown.
    type Key = (
        bool,
        bool,
        bool,
        usize,
        bool,
        u8,
        bool,
        std::cmp::Reverse<[u64; 4]>,
        std::cmp::Reverse<u64>,
        u8,
        usize,
    );
    let mut rows: Vec<(Key, Value)> = Vec::new();
    let whole: Vec<Option<u64>> = seats
        .iter()
        .map(|s| {
            s.raw()
                .and_then(|r| on_disk(r, spec))
                .and_then(|d| d.get("bytes").and_then(Value::as_u64))
        })
        .collect();
    let total = total.or_else(|| whole.iter().flatten().copied().max());
    // Where it would then run best, when its size is known: the placement's order of the
    // members ([`place::rank`], each taken to fetch it), with what it expects of each.
    let mut order: Vec<(usize, String)> = Vec::new();
    if let Some(t) = total {
        let kind = crate::advisor::lookup(spec).map(|m| m.kind.as_str());
        let model = place::Model::new(spec, kind, &[], t, t, true);
        let (mut at, mut nodes) = (Vec::new(), Vec::new());
        for (n, s) in seats.iter().enumerate() {
            if let (Some(raw), Some(_), None) = (s.raw(), s.standing.as_ref(), whole[n]) {
                let mut node = place::Node::of(&s.id, raw, true);
                node.hosts = true;
                node.partial = array(raw, "partial")
                    .iter()
                    .find(|p| folder.as_deref().is_some_and(|f| text(p, "name") == Some(f)))
                    .and_then(|p| p.get("bytes").and_then(Value::as_u64))
                    .unwrap_or(0);
                at.push(n);
                nodes.push(node);
            }
        }
        let me = at.iter().position(|n| seats[*n].me).unwrap_or(0);
        if !nodes.is_empty() {
            for o in place::rank(&model, &nodes, me, place::Purpose::Load, &place::POLICY) {
                if o.with.is_none() {
                    let est = format!(
                        "{} on {}",
                        place::speed_text(model.compute, o.speed, &place::POLICY),
                        place::device_text(o.device)
                    );
                    order.push((at[o.at], est));
                }
            }
        }
    }
    for (n, s) in seats.iter().enumerate() {
        let (Some(raw), Some(st)) = (s.raw(), s.standing.as_ref()) else {
            continue;
        };
        if let Some(bytes) = whole[n] {
            let mut v = s.json();
            v["bytes"] = json!(bytes);
            have.push(v);
            continue;
        }
        // What an interrupted download left there: one to this member goes on from it.
        let present = array(raw, "partial")
            .iter()
            .find(|p| folder.as_deref().is_some_and(|f| text(p, "name") == Some(f)))
            .and_then(|p| p.get("bytes").and_then(Value::as_u64))
            .unwrap_or(0);
        let disk = raw.pointer("/cache/free").and_then(Value::as_u64);
        let missing = total.map(|t| t.saturating_sub(present));
        let margin = raw
            .pointer("/cache/total")
            .and_then(Value::as_u64)
            .map_or(1 << 30, |t| (t / 100).max(1 << 30));
        let short = matches!((missing, disk), (Some(m), Some(d)) if m.saturating_add(margin) > d);
        let never = matches!((total, st.budget), (Some(t), Some(b)) if t > b);
        let no_room = matches!((total, st.free), (Some(t), Some(f)) if t > f);
        let device = if st.device == 0 { s.backend().unwrap_or("gpu") } else { "cpu" };
        let mut why: Vec<String> = Vec::new();
        if never {
            why.push("it takes more than its memory".into());
        } else if short {
            why.push("too little room on its disk".into());
        } else {
            if present > 0 {
                why.push(format!("{} of it are there already", gb(present)));
            }
            why.push(match st.free {
                Some(f) => format!("{device}, {} free for models", gb(f)),
                None => device.to_string(),
            });
            if let Some(d) = disk {
                why.push(format!("{} free on its disk", gb(d)));
            }
            if let Some((_, est)) = order.iter().find(|(seat, _)| *seat == n) {
                why.push(est.clone());
            }
        }
        if st.draining {
            why.push("restarting into a newer version".into());
        }
        let mut v = s.json();
        v["why"] = json!(why.join("; "));
        v["fits"] = json!(!never);
        v["room"] = json!(!no_room);
        v["disk_free"] = json!(disk);
        v["disk_ok"] = json!(!short);
        v["present"] = json!(present);
        v["backend"] = json!(s.backend());
        v["free"] = json!(st.free);
        v["budget"] = json!(st.budget);
        v["draining"] = json!(st.draining);
        let key = (
            st.draining,
            never,
            short,
            order.iter().position(|(seat, _)| *seat == n).unwrap_or(0),
            present == 0,
            st.device,
            no_room,
            std::cmp::Reverse(st.version),
            std::cmp::Reverse(st.free.unwrap_or(0)),
            st.far,
            n,
        );
        rows.push((key, v));
    }
    rows.sort_by_key(|r| r.0);
    (have, rows.into_iter().map(|r| r.1).collect(), total)
}

// ---- the list ---------------------------------------------------------------------------------

// Keep the input contract with the capabilities of the same advert. An
// alias may narrow the operations available on the underlying checkpoint.
struct Operations {
    names: Vec<&'static str>,
    preview: bool,
    control: Option<&'static str>,
    reference_text: Option<bool>,
    transcription: Option<Transcription>,
    sd: Option<Value>,
    context: Option<u64>,
    runtime: Option<&'static str>,
}

// Peers may be on an older build. Keep only samplers the serving node
// explicitly advertises, without forwarding arbitrary metadata.
fn public_sd(v: &Value) -> Option<Value> {
    let family = ["sd1", "sd2", "sdxl"].into_iter().find(|&s| v["family"] == s)?;
    let side = v["default_size"].as_u64().filter(|n| (64..=4096).contains(n))?;
    let multiple = v["size_multiple"]
        .as_u64()
        .filter(|n| n.is_power_of_two() && (8..=4096).contains(n))?;
    let samplers: Vec<_> = crate::sd::sched::Sampler::ALL
        .iter()
        .map(|s| s.name())
        .filter(|&name| v["samplers"].as_array().is_some_and(|a| a.iter().any(|s| s == name)))
        .collect();
    let mut sd = json!({"family":family, "default_size":side, "size_multiple":multiple,
        "hires_fix":family=="sd1" && v["hires_fix"]==true, "samplers":samplers});
    if family == "sd1"
        && let Some(n) = v["clip_skip_max"].as_u64().filter(|n| (1..=256).contains(n))
    {
        sd["clip_skip_max"] = json!(n);
    }
    Some(sd)
}

#[test]
fn sd_inventory_only_keeps_known_fields_and_samplers() {
    let advert = json!({"family":"sd1","default_size":512,"size_multiple":64,"samplers":["ddim","private","ddim"],
        "clip_skip_max":12,"hires_fix":true,"extra":"private"});
    let info = public_sd(&advert).unwrap();
    assert_eq!(info["samplers"], json!(["ddim"]));
    assert_eq!(info["clip_skip_max"], 12);
    assert_eq!(info["hires_fix"], true);
    assert!(info.get("extra").is_none());
    assert!(public_sd(&json!({"family":"private"})).is_none());
}

/// Only public capability labels may cross into the user inventory.
/// An empty list is meaningful for a pipeline with no API operations.
fn capabilities(model: &Value) -> Option<Operations> {
    let mut names = Vec::new();
    for cap in model["capabilities"].as_array()? {
        if let Some(c) = cap.as_str().and_then(crate::advisor::Cap::parse)
            && !names.contains(&c.as_str())
        {
            names.push(c.as_str());
        }
    }
    Some(Operations {
        names,
        preview: model["capabilities_source"] == "catalog",
        control: ["flux", "controlnet"].into_iter().find(|&v| model["control_type"] == v),
        reference_text: model["voice_reference_text"].as_bool(),
        transcription: Transcription::advertised(&model["transcription"]),
        sd: public_sd(&model["sd"]),
        context: model["context_length"].as_u64().filter(|v| (1..=u32::MAX as u64).contains(v)),
        runtime: ["skycua", "fermion", "joi"].into_iter().find(|&v| model["runtime"] == v),
    })
}

fn choice_limit(model: &Value) -> Option<u64> {
    model["max_options"].as_u64().filter(|n| (1..=255).contains(n))
}

/// `GET /v1/cluster/models`: every model the cluster has (listed, loaded, or in a member's
/// cache) with where it is and where it would load, the members, and the downloads that run.
fn model_rows(api: &Api, seats: &[Seat], view: View, user: Option<&ApiRequest>) -> Vec<Value> {
    struct Row {
        id: String,
        kind: Option<String>,
        audio_out: Option<String>,
        world_mode: Option<String>,
        capabilities: Option<Operations>,
        max_options: Option<u64>,
        video_pipeline: Option<String>,
        source: Option<String>,
        options: Vec<(String, String)>,
        listed: bool,
        /// Per member that has anything of it: its seat and what it says.
        at: Vec<(usize, Value)>,
    }
    // One downloaded repository can back multiple aliases and presets. Store each
    // additional match once, distinct from the row's own ID.
    fn index_source<'a>(sources: &mut HashMap<&'a str, Vec<usize>>, at: usize, id: &str, source: &'a str) {
        if source != id {
            sources.entry(source).or_default().push(at);
        }
        let base = web::base_of(source);
        if base != id && base != source {
            sources.entry(base).or_default().push(at);
        }
    }
    let mut rows: Vec<Row> = Vec::new();
    let mut by_id = HashMap::new();
    let mut by_source = HashMap::new();
    let own = |v: &Value, key: &str| text(v, key).map(str::to_string);
    for (n, s) in seats.iter().enumerate() {
        let Some(raw) = s.raw() else { continue };
        for m in array(raw, "models") {
            let Some(id) = text(m, "id") else { continue };
            let at = match by_id.get(id).copied() {
                Some(at) => at,
                None => {
                    by_id.insert(id, rows.len());
                    rows.push(Row {
                        id: id.to_string(),
                        kind: None,
                        audio_out: None,
                        world_mode: None,
                        capabilities: None,
                        max_options: None,
                        video_pipeline: None,
                        source: None,
                        options: Vec::new(),
                        listed: true,
                        at: Vec::new(),
                    });
                    rows.len() - 1
                }
            };
            let row = &mut rows[at];
            row.kind = row.kind.take().or_else(|| own(m, "kind"));
            row.audio_out = row.audio_out.take().or_else(|| own(m, "audio_out"));
            row.world_mode = row.world_mode.take().or_else(|| own(m, "world_mode"));
            // A gateway may have only a catalog estimate while the worker is
            // already serving this alias. Replace the whole input contract,
            // including an explicit empty capability list. Disk metadata below
            // must never broaden a listed alias.
            let observed = flag(m, "loaded") && m["capabilities_source"] != "catalog" && text(m, "kind") == row.kind.as_deref();
            if row.capabilities.as_ref().is_none_or(|ops| observed && ops.preview)
                && let Some(ops) = capabilities(m)
            {
                row.capabilities = Some(ops);
            }
            row.max_options = row.max_options.or_else(|| choice_limit(m));
            row.video_pipeline = row.video_pipeline.take().or_else(|| own(m, "video_pipeline"));
            if row.source.is_none() {
                if let Some(source) = text(m, "source") {
                    index_source(&mut by_source, at, id, source);
                    row.source = Some(source.to_owned());
                }
                if matches!(view, View::Full | View::Picker) {
                    row.options = m
                        .get("options")
                        .and_then(Value::as_object)
                        .map(|o| o.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect())
                        .unwrap_or_default();
                }
            }
            let loaded = flag(m, "loaded");
            let mut v = s.json();
            v["listed"] = json!(true);
            v["loaded"] = json!(loaded);
            if user.is_none() || loaded || flag(m, "on_disk") {
                peer::merge_lora_ids(&mut v, m);
            }
            v["state"] = json!(text(m, "state").unwrap_or(if loaded { "ready" } else { "unloaded" }));
            if matches!(view, View::Full | View::Picker) {
                v["load"] = m.get("load").cloned().unwrap_or(Value::Null);
                v["memory"] = m.get("memory").cloned().unwrap_or(Value::Null);
                v["device"] = m.get("device").cloned().unwrap_or(Value::Null);
                v["requests"] = m.get("requests").cloned().unwrap_or(Value::Null);
            }
            v["disk"] = if view == View::Inventory && flag(m, "on_disk") {
                Value::Bool(true)
            } else if flag(m, "on_disk") {
                m.get("size").cloned().unwrap_or(Value::Null)
            } else {
                Value::Null
            };
            v["split"] = m.get("split").cloned().unwrap_or(Value::Null);
            row.at.push((n, v));
        }
    }
    for (n, s) in seats.iter().enumerate() {
        let Some(raw) = s.raw() else { continue };
        for d in array(raw, "disk") {
            let Some(spec) = text(d, "model") else { continue };
            // Older peers advertised supporting checkpoints as chat models.
            if crate::model_cache::component(spec).is_some() {
                continue;
            }
            let bytes = d.get("bytes").cloned().unwrap_or(Value::Null);
            let mut any = false;
            for &idx in by_id.get(spec).into_iter().chain(by_source.get(spec).into_iter().flatten()) {
                let row = &mut rows[idx];
                any = true;
                row.kind = row.kind.take().or_else(|| own(d, "kind"));
                row.audio_out = row.audio_out.take().or_else(|| own(d, "audio_out"));
                row.world_mode = row.world_mode.take().or_else(|| own(d, "world_mode"));
                row.capabilities = row.capabilities.take().or_else(|| capabilities(d));
                row.max_options = row.max_options.or_else(|| choice_limit(d));
                row.video_pipeline = row.video_pipeline.take().or_else(|| own(d, "video_pipeline"));
                match row.at.iter_mut().find(|(seat, _)| *seat == n) {
                    Some((_, v)) => {
                        if v["disk"].is_null() {
                            v["disk"] = bytes.clone();
                        }
                    }
                    None => {
                        let mut v = s.json();
                        v["listed"] = json!(false);
                        v["loaded"] = json!(false);
                        v["state"] = json!("disk");
                        v["disk"] = bytes.clone();
                        row.at.push((n, v));
                    }
                }
            }
            if !any {
                let mut v = s.json();
                v["listed"] = json!(false);
                v["loaded"] = json!(false);
                v["state"] = json!("disk");
                v["disk"] = bytes;
                by_id.insert(spec, rows.len());
                index_source(&mut by_source, rows.len(), spec, spec);
                rows.push(Row {
                    id: spec.to_string(),
                    kind: own(d, "kind"),
                    audio_out: own(d, "audio_out"),
                    world_mode: own(d, "world_mode"),
                    capabilities: capabilities(d),
                    max_options: choice_limit(d),
                    video_pipeline: own(d, "video_pipeline"),
                    source: Some(spec.to_string()),
                    options: Vec::new(),
                    listed: false,
                    at: vec![(n, v)],
                });
            }
        }
    }
    // A request for a model nobody lists runs when this member and one that has the files take
    // models on request ([`peer::Peers::plan`]).
    let index = (view == View::Full && rows.len() > 1).then(|| seats.iter().map(PlacementIndex::new).collect::<Vec<_>>());
    let takes = |s: &Seat| s.raw().is_some_and(|r| flag(r, "auto_models"));
    rows.into_iter()
        .filter(|r| user.is_none_or(|req| api.user_can_use(req, &r.id)))
        .map(|r| {
            let names = |keep: &dyn Fn(&Value) -> bool| -> Vec<Value> {
                r.at.iter().filter(|(_, v)| keep(v)).map(|(n, _)| seats[*n].json()).collect()
            };
            let loaded = names(&|v| flag(v, "loaded"));
            let loading = names(&|v| moving(text(v, "state")));
            let disk = names(&|v| !v["disk"].is_null());
            let split = r.at.iter().find(|(_, v)| !v["split"].is_null()).map(
                |(n, v)| json!({"front": seats[*n].json(), "worker": {"id": v["split"]["worker"], "name": v["split"]["worker_name"]}}),
            );
            let here = |list: &[Value]| list.iter().any(|m| flag(m, "self"));
            // In one word, for a picker: where the model is, seen from this member.
            let state = if split.is_some() {
                "split"
            } else if here(&loaded) {
                "loaded_here"
            } else if !loaded.is_empty() {
                "loaded"
            } else if !loading.is_empty() {
                "loading"
            } else if here(&disk) {
                "disk_here"
            } else if !disk.is_empty() {
                "disk"
            } else {
                "listed"
            };
            let usable = r.listed
                || (registry::auto_name(&r.id) && takes(&seats[0]) && r.at.iter().any(|(n, v)| !v["disk"].is_null() && takes(&seats[*n])));
            // This allowlist is also the entire model record for a user key.
            let mut model = json!({
                "id": r.id, "kind": r.kind, "audio_out": r.audio_out, "world_mode": r.world_mode,
                "video_pipeline": r.video_pipeline,
                "listed": r.listed, "usable": usable, "state": state, "loaded": loaded,
                "loading": loading, "disk": disk, "split": split,
            });
            for (_, advert) in &r.at {
                peer::merge_lora_ids(&mut model, advert);
            }
            if let Some(operations) = r.capabilities {
                let caps = operations.names;
                if operations.preview {
                    model["capabilities_source"] = json!("catalog");
                }
                if model["kind"] == "image"
                    && let Some(sd) = operations.sd
                {
                    model["sd"] = sd;
                }
                if caps.contains(&"speech-to-text")
                    && let Some(asr) = operations.transcription
                {
                    model["transcription"] = asr.describe();
                }
                if caps.contains(&"voice-cloning")
                    && let Some(required) = operations.reference_text
                {
                    model["voice_reference_text"] = json!(required);
                }
                if caps.contains(&"control")
                    && let Some(control) = operations.control
                {
                    model["control_type"] = json!(control);
                }
                if let Some(length) = operations.context {
                    model["context_length"] = json!(length);
                }
                if let Some(runtime) = operations.runtime {
                    model["runtime"] = json!(runtime);
                }
                if r.kind.as_deref() == Some("chat") && caps == ["decisions"] {
                    model["systemone"] = json!(true);
                }
                if caps.contains(&"choice")
                    && let Some(max) = r.max_options
                {
                    model["max_options"] = json!(max);
                }
                model["capabilities"] = json!(caps);
            }
            if view == View::Inventory {
                // Retain the empty fields in the original user response.
                if user.is_some() {
                    model["members"] = json!([]);
                    model["place"] = Value::Null;
                }
                return model;
            }
            let source = r.source.as_deref().unwrap_or(&r.id);
            model["source"] = json!(source);
            model["options"] = json!(r.options.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>());
            model["size"] = json!(r.at.iter().filter_map(|(_, v)| v["disk"].as_u64()).max());
            model["members"] = r.at.into_iter().map(|(_, v)| v).collect();
            if view == View::Picker {
                return model;
            }
            let ranked = places(
                seats,
                index.as_deref(),
                &Query {
                    id: &r.id,
                    source,
                    options: &r.options,
                    local: None,
                    purpose: place::Purpose::Load,
                },
            );
            model["need"] = json!(ranked.places.iter().filter_map(|p| p.need).max());
            model["place"] = ranked.places.first().map(|p| p.json(seats)).unwrap_or(Value::Null);
            model["placement"] = ranked.report;
            model
        })
        .collect()
}

fn downloads(seats: &[Seat]) -> Vec<Value> {
    let mut downloads = Vec::new();
    for s in seats {
        for d in s.raw().map_or(&[][..], |r| array(r, "downloads")) {
            let mut d = d.clone();
            d["member"] = s.json();
            downloads.push(d);
        }
    }
    downloads
}

fn catalogue(api: &Api, view: View, user: Option<&ApiRequest>) -> Value {
    let view = match (view, user) {
        (View::Full | View::Picker, Some(_)) => View::Inventory,
        _ => view,
    };
    let seats = seats_for(api, view);
    let models = if view == View::Members {
        Vec::new()
    } else {
        model_rows(api, &seats, view, user)
    };
    let downloads = if matches!(view, View::Full | View::Picker) {
        downloads(&seats)
    } else {
        Vec::new()
    };
    let members: Vec<Value> = seats
        .iter()
        .map(|s| {
            let raw = s.raw.as_ref();
            let at = |p: &str| raw.and_then(|r| r.pointer(p)).cloned().unwrap_or(Value::Null);
            let mut v = s.json();
            v["state"] = json!(s.state);
            if user.is_some() {
                return v;
            }
            v["version"] = at("/version");
            v["backend"] = at("/device/backend");
            v["device"] = at("/device/name");
            v["budget"] = at("/memory/budget");
            v["free"] = at("/memory/free");
            v["disk_free"] = at("/cache/free");
            v["disk_total"] = at("/cache/total");
            v["auto_models"] = at("/auto_models");
            v
        })
        .collect();
    json!({
        "object": "cluster.models",
        "enabled": api.cluster.enabled(),
        "self": seats[0].id,
        "members": members,
        "models": models,
        "downloads": downloads,
    })
}

/// `GET /v1/cluster/models` for a user key: the models it can use
/// ([`Api::user_can_use`]) with where they are, and the members by name. Not where a model
/// comes from, its options, what each member says of it, where it would load, the members'
/// memory and disks, or the downloads.
pub(crate) fn catalogue_user(api: &Api, req: &ApiRequest) -> Value {
    catalogue(api, View::requested(req), Some(req))
}

// ---- asking a member --------------------------------------------------------------------------

/// A request to member `id` over a cluster link, with its answer or the error it gave.
pub(crate) fn ask(api: &Api, id: &str, path: &str, body: &Value) -> ApiResult<Value> {
    let c = &api.cluster;
    let name = c.name_of(id);
    let gone = |e: std::io::Error| ApiError::new(502, format!("member {name} cannot be reached ({e})")).code("peer_unavailable");
    let link = c.dial(id, "http", &Value::Null).map_err(gone)?;
    let (status, out, _) = peer::call(
        Wire::Tls(Box::new(link)),
        "POST",
        path,
        body.to_string().as_bytes(),
        Duration::from_secs(30),
        1 << 20,
    )
    .map_err(gone)?;
    let v: Value = serde_json::from_slice(&out).unwrap_or(Value::Null);
    if status == 200 {
        return Ok(v);
    }
    let msg = v.pointer("/error/message").and_then(Value::as_str).unwrap_or("no answer");
    // (A member from before these endpoints.)
    if matches!(status, 404 | 405) && msg.contains("endpoint") {
        return Err(ApiError::new(
            502,
            format!("member {name} runs an oxinfer that cannot be asked this by another member: update it"),
        )
        .code("peer_too_old"));
    }
    let mut e = ApiError::new(status, format!("member {name}: {msg}"));
    e.code = match v.pointer("/error/code").and_then(Value::as_str) {
        Some("in_use") => Some("in_use"),
        Some("model_not_found") => Some("model_not_found"),
        _ => None,
    };
    Err(e)
}

/// The members' state again now, not at the next poll: what was just asked of one shows.
fn refresh_later(api: &Arc<Api>) {
    api.peers.nudge();
}

fn json_ok(v: Value) -> ApiResult<Output> {
    Ok(Output::Full(ApiResponse::json(200, &v)))
}

/// A load's body for the member that does it.
fn without_member(b: &Value) -> Value {
    let mut b = b.clone();
    if let Some(o) = b.as_object_mut() {
        o.remove("member");
        o.remove("total");
        o.remove("purpose");
    }
    b
}

fn query_places(api: &Api, seats: &[Seat], b: &Value) -> ApiResult<Ranked> {
    let spec = web::load_spec(b)?;
    let base = web::base_of(&spec.source);
    let local = if base == spec.source || Path::new(&spec.source).exists() {
        api.models.size_on_disk(&spec)
    } else {
        super::super::ModelSpec::new(base).ok().and_then(|s| api.models.size_on_disk(&s))
    };
    Ok(places(
        seats,
        None,
        &Query {
            id: &spec.id,
            source: &spec.source,
            options: &spec.options,
            local,
            // (`"purpose": "request"`: where a request for it would go now.)
            purpose: match text(b, "purpose") {
                Some("request") => place::Purpose::Request,
                _ => place::Purpose::Load,
            },
        },
    ))
}

fn load(api: &Arc<Api>, b: &Value) -> ApiResult<Value> {
    // (Where it goes is decided on what the members say now: their memory, their files.)
    api.peers.freshen(api);
    let seats = seats(api);
    let b = &web::listed_body(api, b);
    let ranked = query_places(api, &seats, b)?;
    let named = text(b, "member").filter(|m| !m.is_empty());
    let at = match named {
        Some(m) => find_seat(&seats, m)?,
        None => ranked.places.first().map_or(0, |p| p.seat),
    };
    let body = without_member(b);
    let mut out = if seats[at].me {
        web::load_here(api, &body)?
    } else {
        let v = ask(api, &seats[at].id, "/v1/cluster/node/load", &body)?;
        refresh_later(api);
        v
    };
    let place = ranked.places.iter().find(|p| p.seat == at);
    out["member"] = seats[at].json();
    out["chosen"] = json!(named.is_some());
    out["how"] = json!(place.map(|p| p.how));
    out["why"] = json!(match (named.is_some(), place) {
        (true, Some(p)) => format!("asked for; {}", p.why),
        (true, None) => "asked for".to_string(),
        (false, Some(p)) => p.why.clone(),
        (false, None) => String::new(),
    });
    out["places"] = json!(ranked.places.iter().map(|p| p.json(&seats)).collect::<Vec<_>>());
    out["placement"] = ranked.report;
    Ok(out)
}

fn unload(api: &Arc<Api>, b: &Value) -> ApiResult<Value> {
    let id = text(b, "id")
        .or_else(|| text(b, "model"))
        .ok_or_else(|| ApiError::bad("models/unload: no \"id\"").param("id"))?;
    // What the members say now, not a moment ago: a model a request just had loaded on
    // another member is found there.
    if api.cluster.others() > 0 && text(b, "member").is_none_or(str::is_empty) {
        api.peers.refresh();
    }
    let seats = seats(api);
    // Where it is: loaded, or being loaded.
    let targets: Vec<usize> = match text(b, "member").filter(|m| !m.is_empty()) {
        Some(m) => vec![find_seat(&seats, m)?],
        None => seats
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.raw().is_some_and(|r| {
                    array(r, "models")
                        .iter()
                        .any(|m| text(m, "id") == Some(id) && (flag(m, "loaded") || moving(text(m, "state"))))
                })
            })
            .map(|(n, _)| n)
            .collect(),
    };
    let listed = seats.iter().any(|s| {
        s.raw()
            .is_some_and(|r| array(r, "models").iter().any(|m| text(m, "id") == Some(id)))
    });
    if targets.is_empty() && !listed {
        return Err(
            ApiError::new(404, format!("the model {id:?} is listed on no member of the cluster"))
                .param("id")
                .code("model_not_found"),
        );
    }
    let body = without_member(b);
    let mut results = Vec::new();
    let mut failed: Option<ApiError> = None;
    let (mut unloaded, mut cancelling) = (false, false);
    for &at in &targets {
        let r = if seats[at].me {
            web::unload_here(api, &body)
        } else {
            ask(api, &seats[at].id, "/v1/cluster/node/unload", &body)
        };
        let mut v = seats[at].json();
        match r {
            Ok(r) => {
                unloaded |= flag(&r, "unloaded");
                cancelling |= flag(&r, "cancelling");
                v["unloaded"] = json!(flag(&r, "unloaded"));
                v["cancelling"] = json!(flag(&r, "cancelling"));
                v["cancelled"] = r.get("cancelled").cloned().unwrap_or(Value::Null);
            }
            Err(e) => {
                v["error"] = json!(e.message);
                failed.get_or_insert(e);
            }
        }
        results.push(v);
    }
    if targets.iter().any(|&at| !seats[at].me) {
        refresh_later(api);
    }
    // One member, and it refused: its refusal.
    if let (1, Some(e)) = (targets.len(), failed) {
        return Err(e);
    }
    Ok(json!({"id": id, "unloaded": unloaded, "cancelling": cancelling, "members": results}))
}

fn download(api: &Arc<Api>, b: &Value) -> ApiResult<Value> {
    api.peers.freshen(api);
    let model = text(b, "model")
        .or_else(|| text(b, "spec"))
        .ok_or_else(|| ApiError::bad("downloads: no \"model\"").param("model"))?;
    let spec = web::base_of(model);
    let seats = seats(api);
    let (have, ranked, _) = download_places(&seats, spec, b.get("total").and_then(Value::as_u64));
    let named = text(b, "member").filter(|m| !m.is_empty());
    let at = match named {
        Some(m) => find_seat(&seats, m)?,
        // The files are in the cluster: not fetched again unless a member is named.
        None if !have.is_empty() => {
            let on: Vec<String> = have
                .iter()
                .map(|h| format!("{} ({})", h["name"].as_str().unwrap_or("?"), gb(h["bytes"].as_u64().unwrap_or(0))))
                .collect();
            return Err(ApiError::new(
                409,
                format!(
                    "{spec} is already on {}: it loads there (name a \"member\" to download it to another)",
                    on.join(", ")
                ),
            )
            .param("model")
            .code("already_in_cluster"));
        }
        None => ranked
            .first()
            .and_then(|p| seats.iter().position(|s| p["id"] == s.id.as_str()))
            .unwrap_or(0),
    };
    let body = without_member(b);
    let job = if seats[at].me {
        web::download_here(api, &body)?
    } else {
        let v = ask(api, &seats[at].id, "/v1/cluster/node/download", &body)?;
        refresh_later(api);
        v
    };
    let why = ranked
        .iter()
        .find(|p| p["id"] == seats[at].id.as_str())
        .and_then(|p| p["why"].as_str())
        .unwrap_or_default();
    Ok(json!({
        "member": seats[at].json(),
        "chosen": named.is_some(),
        "why": if named.is_some() { format!("asked for; {why}") } else { why.to_string() },
        "job": job,
        "have": have,
        "places": ranked,
    }))
}

fn cancel_download(api: &Arc<Api>, b: &Value) -> ApiResult<Value> {
    let id = text(b, "id").ok_or_else(|| ApiError::bad("downloads/cancel: no \"id\"").param("id"))?;
    let seats = seats(api);
    let at = find_seat(&seats, text(b, "member").unwrap_or("self"))?;
    let mut job = if seats[at].me {
        web::cancel_download_here(api, id)?
    } else {
        let v = ask(api, &seats[at].id, "/v1/cluster/node/download/cancel", &json!({"id": id}))?;
        refresh_later(api);
        v
    };
    job["member"] = seats[at].json();
    Ok(job)
}

/// The cluster's models and their management: `GET /v1/cluster/models`, the operator's `POST
/// /v1/cluster/models/place`, `/route`, `/load`, `/unload`, `/v1/cluster/downloads`, `/downloads/cancel`,
/// and what a member asks of another over a cluster link, `POST /v1/cluster/node/...`. None for
/// any other path.
pub(crate) fn route(api: &Arc<Api>, req: &ApiRequest, path: &str) -> Option<ApiResult<Output>> {
    let rest = path.strip_prefix("/v1/cluster/")?;
    if !matches!(
        rest,
        "models"
            | "models/place"
            | "models/route"
            | "models/load"
            | "models/unload"
            | "downloads"
            | "downloads/cancel"
            | "node/load"
            | "node/unload"
            | "node/download"
            | "node/download/cancel"
    ) {
        return None;
    }
    let get = req.method.eq_ignore_ascii_case("GET");
    let post = req.method.eq_ignore_ascii_case("POST");
    let body = || -> ApiResult<Value> {
        if req.body.is_empty() {
            return Ok(json!({}));
        }
        serde_json::from_slice(&req.body).map_err(|e| ApiError::bad(format!("invalid JSON body: {e}")))
    };
    // The operator of this member, by the management API's rules: never another member, which
    // asks the member that does the thing itself.
    let operator = |write: bool| -> ApiResult<()> {
        if req.cluster.is_some() {
            return Err(ApiError::new(403, "not over a cluster link"));
        }
        api.manage(req, write)
    };
    // A member of the cluster: the link's certificate says so, and only that.
    let member = |what: &str| -> ApiResult<Value> {
        let from = req
            .cluster
            .as_deref()
            .ok_or_else(|| ApiError::new(403, "this endpoint is the cluster members' own (over a cluster link)"))?;
        let b = body()?;
        if api.opts.log {
            let of = text(&b, "model").or_else(|| text(&b, "id")).unwrap_or("?");
            eprintln!("[cluster: member {} asks to {what} {of}]", api.cluster.name_of(from));
        }
        Ok(b)
    };
    Some((|| match rest {
        // (A client that reads the list, the GUI's pages above all, keeps the members polled
        // at the fast interval: what it shows is as current as it was.)
        "models" if get => {
            api.manage(req, false)?;
            api.cluster.watch(api);
            json_ok(catalogue(api, View::requested(req), None))
        }
        "downloads" if get => {
            api.manage(req, false)?;
            api.cluster.watch(api);
            json_ok(json!({"data": downloads(&seats_for(api, View::Downloads))}))
        }
        "models/route" if post => {
            operator(true)?;
            let b = body()?;
            let id = text(&b, "model")
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| ApiError::bad("a listed model ID is required").param("model"))?;
            json_ok(api.peers.preview(api, id))
        }
        "models/place" if post => {
            operator(true)?;
            let b = web::listed_body(api, &body()?);
            let spec = web::load_spec(&b)?;
            api.peers.freshen(api);
            let seats = seats(api);
            let ranked = query_places(api, &seats, &b)?;
            let (have, to, total) = download_places(&seats, web::base_of(&spec.source), b.get("total").and_then(Value::as_u64));
            json_ok(json!({
                "id": spec.id,
                "model": spec.source,
                "load": ranked.places.iter().map(|p| p.json(&seats)).collect::<Vec<_>>(),
                "placement": ranked.report,
                "download": {"total": total, "have": have, "places": to},
            }))
        }
        "models/load" if post => {
            operator(true)?;
            json_ok(load(api, &body()?)?)
        }
        "models/unload" if post => {
            operator(true)?;
            json_ok(unload(api, &body()?)?)
        }
        "downloads" if post => {
            operator(true)?;
            json_ok(download(api, &body()?)?)
        }
        "downloads/cancel" if post => {
            operator(true)?;
            json_ok(cancel_download(api, &body()?)?)
        }
        "node/load" if post => {
            let b = member("load")?;
            let out = web::load_here(api, &b)?;
            // (A copy for a model whose requests wait elsewhere: unloaded here once idle.)
            if b.get("replica").and_then(Value::as_bool) == Some(true)
                && let Some(id) = out.get("id").and_then(Value::as_str).or_else(|| text(&b, "id"))
            {
                api.cluster.auto.mark_copy(id);
            }
            // (A model another member moved here: not moved again for a while.)
            if b.get("migrated").and_then(Value::as_bool) == Some(true)
                && let Some(id) = out.get("id").and_then(Value::as_str).or_else(|| text(&b, "id"))
            {
                api.cluster.auto.mark_arrived(id);
            }
            json_ok(out)
        }
        "node/unload" if post => json_ok(web::unload_here(api, &member("unload")?)?),
        "node/download" if post => json_ok(web::download_here(api, &member("download")?)?),
        "node/download/cancel" if post => {
            let b = member("cancel the download")?;
            let id = text(&b, "id").ok_or_else(|| ApiError::bad("no \"id\"").param("id"))?;
            json_ok(web::cancel_download_here(api, id)?)
        }
        _ => Err(ApiError::new(405, format!("{} is not allowed on {path}", req.method))),
    })())
}

#[test]
fn inventory_matches_all_aliases_and_presets_in_listed_order() {
    let opts = crate::server::ServerOptions::from_pairs("web=0;update_check=0;keys_dir=none;learn_dir=none;log=0").unwrap();
    let api = Api::new(opts).unwrap();
    let mut here = seats_for(&api, View::Members).remove(0);
    here.raw = Some(Arc::new(json!({
        "models": [
            {"id":"ink","source":"lodestones/Kromoss"},
            {"id":"lodestones/Kromoss","source":"lodestones/Kromoss"},
            {"id":"later"},
            {"id":"quick","source":"kromoss-dmd2"}
        ],
        "disk": [{"model":"lodestones/Kromoss","bytes":100}, {"model":"test/cache","bytes":200}]
    })));
    let mut other = seats_for(&api, View::Members).remove(0);
    other.me = false;
    other.id = "other".into();
    other.raw = Some(Arc::new(json!({
        "models": [{"id":"later","source":"lodestones/Kromoss"}],
        "disk": [{"model":"test/cache","bytes":200}, {"model":"kromoss-dmd2","bytes":100}]
    })));
    let rows = model_rows(&api, &[here, other], View::Inventory, None);
    let ids: Vec<_> = rows.iter().map(|r| r["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["ink", "lodestones/Kromoss", "later", "quick", "test/cache"]);
    for row in &rows[..3] {
        assert_eq!(row["disk"].as_array().unwrap().len(), 1);
        assert_eq!(row["state"], "disk_here");
    }
    for row in &rows[3..] {
        assert_eq!(row["disk"].as_array().unwrap().len(), 2);
    }
    assert_eq!(rows[4]["listed"], false);
}

#[test]
fn inventory_preserves_public_input_requirements_without_copying_private_options() {
    let opts = crate::server::ServerOptions::from_pairs("web=0;update_check=0;keys_dir=none;learn_dir=none;log=0").unwrap();
    let api = Api::new(opts).unwrap();
    let mut here = seats_for(&api, View::Members).remove(0);
    here.raw = Some(Arc::new(json!({
        "models": [
            {"id":"sound","source":"repo/sound","kind":"speech","capabilities":["text","voice-cloning"],
             "voice_reference_text":false,"context_length":16384},
            {"id":"canny","kind":"image","capabilities":["text-to-image","control"],
             "control_type":"controlnet","capabilities_source":"catalog"},
            {"id":"other","kind":"image","capabilities":["control","unknown"],"control_type":"/private/model",
             "capabilities_source":"secret","runtime":"private","context_length":-1,"voice_reference_text":true,
             "transcription":{"family":"whisper"}},
            {"id":"caption","kind":"transcription","capabilities":["speech-to-text"],
             "transcription":{"family":"cohere-transcribe","modes":["clean","/private/model"],"path":"/private","word_timestamps":false}},
            {"id":"unknown","kind":"transcription","capabilities":["speech-to-text"],
             "transcription":{"family":"/private/model"}}
        ],
        "disk": [{"model":"repo/sound","kind":"speech","capabilities":["voice-cloning"],"voice_reference_text":true}]
    })));
    let rows = model_rows(&api, &[here], View::Inventory, None);
    assert_eq!(rows[0]["voice_reference_text"], false);
    assert_eq!(rows[0]["context_length"], 16384);
    assert_eq!(rows[1]["control_type"], "controlnet");
    assert_eq!(rows[1]["capabilities_source"], "catalog");
    assert_eq!(rows[2]["capabilities"], json!(["control"]));
    assert_eq!(
        rows[3]["transcription"],
        json!({"family":"cohere-transcribe","modes":["clean"],"word_timestamps":false})
    );
    assert!(rows[4].get("transcription").is_none());
    for key in [
        "control_type",
        "capabilities_source",
        "runtime",
        "context_length",
        "voice_reference_text",
        "transcription",
    ] {
        assert!(rows[2].get(key).is_none(), "{key}");
    }
}

#[test]
fn loaded_worker_refines_a_catalog_preview_for_the_same_alias() {
    let opts = crate::server::ServerOptions::from_pairs("web=0;update_check=0;keys_dir=none;learn_dir=none;log=0").unwrap();
    let api = Api::new(opts).unwrap();
    let make = |id: &str, models: Value| {
        let mut seat = seats_for(&api, View::Members).remove(0);
        seat.id = id.into();
        seat.raw = Some(Arc::new(json!({"models":models})));
        seat
    };
    let gateway = make(
        "gateway",
        json!([
            {"id":"alias","kind":"image","capabilities":["text-to-image","control"],"capabilities_source":"catalog","control_type":"flux"},
            {"id":"fixed","kind":"chat","capabilities":["text"]},
            {"id":"legacy","kind":"chat","capabilities":["text"],"capabilities_source":"catalog"}
        ]),
    );
    let worker = make(
        "worker",
        json!([
            {"id":"alias","kind":"image","loaded":true,"capabilities":[]},
            {"id":"fixed","kind":"chat","loaded":true,"capabilities":["text","image-input"]},
            {"id":"legacy","kind":"chat","loaded":true}
        ]),
    );
    let rows = model_rows(&api, &[gateway, worker], View::Inventory, None);
    assert_eq!(rows[0]["capabilities"], json!([]));
    assert!(rows[0]["capabilities_source"].is_null());
    assert!(rows[0]["control_type"].is_null());
    assert_eq!(rows[1]["capabilities"], json!(["text"]));
    assert_eq!(rows[2]["capabilities_source"], "catalog");
}

#[test]
fn indexed_placements_match_individual_load_queries() {
    let opts = crate::server::ServerOptions::from_pairs("web=0;update_check=0;keys_dir=none;learn_dir=none;log=0").unwrap();
    let api = Api::new(opts).unwrap();
    let mut local = seats_for(&api, View::Members).remove(0);
    local.raw = Some(Arc::new(json!({
        "memory":{"budget":9000,"free":4100},
        "cache":{"free":5000},
        "models":[
            {"id":"chat","source":"other/model","loaded":false},
            {"id":"chat","source":"org/model","loaded":true,"size":3200,"memory":3500,"idle_secs":2},
            {"id":"active","source":"org/next","state":"loading","need":900}
        ],
        "disk":[
            {"model":"org/model","bytes":3200,"arch":"qwen3"},
            {"model":"chat","bytes":2200,"arch":"mistral"},
            {"model":"org/model","bytes":3200,"layer_work":{"front":5,"tail":7,"held":[20,40],"work":[10,50]}},
            {"model":"lodestones/Kromoss","bytes":3700,"arch":"sdxl"},
            {"model":"kromoss-dmd2","bytes":3900}
        ]
    })));
    let mut offline = seats_for(&api, View::Members).remove(0);
    offline.id = "offline".into();
    offline.me = false;
    offline.standing = None;
    let mut other = seats_for(&api, View::Members).remove(0);
    other.id = "other".into();
    other.me = false;
    other.raw = Some(Arc::new(json!({
        "memory":{"budget":10000,"free":9000}, "cache":{"free":7000},
        "device":{"backend":"cuda","vram_total":9000,"vram_free":8000},
        "disk":[{"model":"org/next","bytes":1500}],
        "partial":[{"name":crate::model_cache::folder_name("org/model").unwrap(),"bytes":123}]
    })));
    let seats = [local, offline, other];
    let index = seats.iter().map(PlacementIndex::new).collect::<Vec<_>>();
    for (id, source) in [
        ("chat", "org/model"),
        ("chat", "other/model"),
        ("active", "org/next"),
        ("alias", "kromoss-dmd2"),
        ("unknown", "other/absent"),
        ("org/model", "org/model"),
    ] {
        let q = Query {
            id,
            source,
            options: &[],
            local: None,
            purpose: place::Purpose::Load,
        };
        let serial = places(&seats, None, &q);
        let batch = places(&seats, Some(&index), &q);
        let rows = |r: &Ranked| r.places.iter().map(|p| p.json(&seats)).collect::<Vec<_>>();
        assert_eq!(batch.report, serial.report, "{id} from {source}");
        assert_eq!(rows(&batch), rows(&serial), "{id} from {source}");
    }
}
