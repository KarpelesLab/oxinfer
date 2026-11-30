//! The models of a cluster as one list, and their management from any member (docs/cluster.md,
//! "The models of a cluster").
//!
//! Every member tells the others what it lists, what it has loaded, what is in its cache and
//! what it downloads ([`super::Cluster::advert`]); from that, any member answers `GET
//! /v1/cluster/models` with every model the cluster has and where. A load, an unload or a
//! download asked of one member (`POST /v1/cluster/models/load`, `/unload`, `/v1/cluster/downloads`)
//! is done on the member it belongs on: the one the resolver's rules rank first
//! ([`super::super::peer::rank_load`]), or the one the operator names.
//!
//! Who may ask: the operator is authorized on the member they talk to, by the management API's
//! rules ([`Api::manage`]: a loopback listener or the API key). That member then asks the
//! target over a cluster link, on endpoints served to members only (`/v1/cluster/node/...`): the
//! link's mutual TLS, which only holders of the cluster secret can set up, is the authority
//! between members. Nothing here is served to a network client without the operator's rights,
//! and the secret is never sent.

use super::super::peer::{self, Cand, Standing, Wire};
use super::super::{Api, ApiError, ApiRequest, ApiResponse, ApiResult, Output, registry, web};
use super::lock;
use serde_json::{Value, json};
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
    raw: Option<Value>,
    /// As a place to run things now (None: it does not answer, or speaks another protocol).
    standing: Option<Standing>,
}

impl Seat {
    fn json(&self) -> Value {
        json!({"id": self.id, "name": self.name, "self": self.me})
    }

    fn raw(&self) -> Option<&Value> {
        self.raw.as_ref().filter(|_| self.standing.is_some())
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

/// This member, then the others it knows (not those that left).
fn seats(api: &Api) -> Vec<Seat> {
    let c = &api.cluster;
    let me = peer::node_json(api);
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
        raw: Some(me),
        standing: Some(Standing {
            draining: c.auto.draining(),
            version: peer::version_fields(c.version()),
            device: c.device_rank(),
            far: 0,
            free: api.memory_free(),
            budget: api.models.budget(),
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
        let raw = p.raw();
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
            name: name_of(raw.as_ref(), &id),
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
    cand: Cand,
    /// The other member of a split.
    with: Option<usize>,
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
        v["fits"] = json!(!self.cand.never);
        v["room"] = json!(!self.cand.no_room);
        v["backend"] = json!(s.backend());
        v["free"] = json!(st.and_then(|x| x.free));
        v["budget"] = json!(st.and_then(|x| x.budget));
        v["draining"] = json!(self.cand.draining);
        v["with"] = json!(self.with.map(|w| seats[w].json()));
        v
    }
}

/// The members a load of the model may go to, best first: the resolver's candidates and its
/// order ([`peer::rank_load`]), from what each member last said.
fn places(seats: &[Seat], q: &Query) -> Vec<Place> {
    // A preset is its base model's files.
    let files_of = web::base_of(q.source);
    struct Seen {
        seat: usize,
        loaded: bool,
        files: Option<u64>,
        need: Option<u64>,
        requests: usize,
    }
    let mut kind = q.option("kind").map(str::to_string);
    let mut seen: Vec<Seen> = Vec::new();
    for (n, s) in seats.iter().enumerate() {
        let Some(raw) = s.raw() else { continue };
        // The same model: listed under this name from this source.
        let entry = array(raw, "models")
            .iter()
            .find(|m| text(m, "id") == Some(q.id) && text(m, "source").is_none_or(|x| x == q.source));
        let cached = on_disk(raw, files_of).or_else(|| on_disk(raw, q.source));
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
        seen.push(Seen {
            seat: n,
            loaded: entry.is_some_and(|m| flag(m, "loaded")),
            files,
            need,
            requests: raw.pointer("/load/requests").and_then(Value::as_u64).unwrap_or(0) as usize,
        });
    }
    // A member without the files takes what it takes where they are.
    let known = seen.iter().filter_map(|x| x.need).max();
    // A repo id or a preset is fetched where it is missing; a path is where it is.
    let fetched = registry::auto_name(files_of);
    // A split is for a chat model that no member which has its files holds whole.
    let whole = seen.iter().any(|x| {
        let budget = seats[x.seat].standing.as_ref().and_then(|st| st.budget);
        x.files.is_some() && !x.need.is_some_and(|n| budget.is_some_and(|b| n > b))
    });
    let chat = !whole && kind.as_deref().is_none_or(|k| k == "chat") && q.option("split").is_none();
    let mut out: Vec<Place> = Vec::new();
    for x in &seen {
        let s = &seats[x.seat];
        let Some(st) = s.standing.as_ref() else { continue };
        let need = x.need.or(known);
        let class = if x.loaded { 0 } else { 1 };
        let over = |limit: Option<u64>| class == 1 && need.is_some_and(|n| limit.is_some_and(|l| n > l));
        let mut never = over(st.budget);
        // Too large for this member, which has the files: split with another that has them too
        // and runs the same oxinfer, as a request for it would be ([`super::auto::split_for`]).
        let with = (never && chat && x.files.is_some())
            .then(|| {
                seen.iter().find(|o| {
                    o.seat != x.seat
                        && o.files == x.files
                        && seats[o.seat]
                            .standing
                            .as_ref()
                            .is_some_and(|os| os.version == st.version && !os.draining)
                })
            })
            .flatten()
            .map(|o| o.seat);
        if with.is_some() {
            never = false;
        }
        let missing = class == 1 && x.files.is_none() && !fetched;
        never |= missing;
        let cand = Cand {
            draining: st.draining,
            never,
            class,
            no_room: with.is_some() || over(st.free),
            no_files: class == 1 && x.files.is_none(),
            version: st.version,
            device: st.device,
            requests: x.requests,
            far: st.far,
            at: x.seat,
        };
        let device = if st.device == 0 { s.backend().unwrap_or("gpu") } else { "cpu" };
        let (how, why) = if x.loaded {
            ("loaded", "it is loaded there".to_string())
        } else if let Some(w) = with {
            (
                "split",
                format!("the files are there; too large for one member, split with {}", seats[w].name),
            )
        } else if x.files.is_some() && never {
            ("load", format!("the files are there, but it takes more than its memory ({device})"))
        } else if x.files.is_some() && cand.no_room {
            (
                "load",
                format!("the files are there; idle models are unloaded to make room ({device})"),
            )
        } else if x.files.is_some() {
            ("load", format!("the files are there and it fits ({device})"))
        } else if missing {
            ("missing", "its files are not there".to_string())
        } else if never {
            (
                "download",
                "it would be downloaded there, and takes more than its memory".to_string(),
            )
        } else {
            ("download", format!("it would be downloaded there first ({device})"))
        };
        let why = if st.draining {
            format!("{why}; restarting into a newer version")
        } else {
            why
        };
        out.push(Place {
            seat: x.seat,
            how,
            why,
            files: x.files,
            need,
            cand,
            with,
        });
    }
    let mut cands: Vec<Cand> = out.iter().map(|p| p.cand).collect();
    peer::rank_load(&mut cands);
    out.sort_by_key(|p| cands.iter().position(|c| c.at == p.seat));
    out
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
    // (does not fit the budget, too little disk, nothing of it there, the CPU, no room now,
    // version, free memory, far, member), and what is shown.
    type Key = (
        bool,
        bool,
        bool,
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

/// `GET /v1/cluster/models`: every model the cluster has (listed, loaded, or in a member's
/// cache) with where it is and where it would load, the members, and the downloads that run.
fn catalogue(api: &Api) -> Value {
    let seats = seats(api);
    struct Row {
        id: String,
        kind: Option<String>,
        audio_out: Option<String>,
        source: Option<String>,
        options: Vec<(String, String)>,
        listed: bool,
        /// Per member that has anything of it: its seat and what it says.
        at: Vec<(usize, Value)>,
    }
    let mut rows: Vec<Row> = Vec::new();
    let own = |v: &Value, key: &str| text(v, key).map(str::to_string);
    for (n, s) in seats.iter().enumerate() {
        let Some(raw) = s.raw() else { continue };
        for m in array(raw, "models") {
            let Some(id) = text(m, "id") else { continue };
            let at = match rows.iter().position(|r| r.id == id) {
                Some(at) => at,
                None => {
                    rows.push(Row {
                        id: id.to_string(),
                        kind: None,
                        audio_out: None,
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
            if row.source.is_none() {
                row.source = own(m, "source");
                row.options = m
                    .get("options")
                    .and_then(Value::as_object)
                    .map(|o| o.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect())
                    .unwrap_or_default();
            }
            let loaded = flag(m, "loaded");
            let mut v = s.json();
            v["listed"] = json!(true);
            v["loaded"] = json!(loaded);
            v["state"] = json!(text(m, "state").unwrap_or(if loaded { "ready" } else { "unloaded" }));
            v["load"] = m.get("load").cloned().unwrap_or(Value::Null);
            v["memory"] = m.get("memory").cloned().unwrap_or(Value::Null);
            v["device"] = m.get("device").cloned().unwrap_or(Value::Null);
            v["requests"] = m.get("requests").cloned().unwrap_or(Value::Null);
            v["disk"] = if flag(m, "on_disk") {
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
            let bytes = d.get("bytes").cloned().unwrap_or(Value::Null);
            let mut any = false;
            for row in rows
                .iter_mut()
                .filter(|r| r.id == spec || r.source.as_deref().is_some_and(|x| x == spec || web::base_of(x) == spec))
            {
                any = true;
                row.kind = row.kind.take().or_else(|| own(d, "kind"));
                row.audio_out = row.audio_out.take().or_else(|| own(d, "audio_out"));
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
                rows.push(Row {
                    id: spec.to_string(),
                    kind: own(d, "kind"),
                    audio_out: own(d, "audio_out"),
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
    let takes = |s: &Seat| s.raw().is_some_and(|r| flag(r, "auto_models"));
    let models: Vec<Value> = rows
        .iter()
        .map(|r| {
            let source = r.source.as_deref().unwrap_or(&r.id);
            let ranked = places(
                &seats,
                &Query {
                    id: &r.id,
                    source,
                    options: &r.options,
                    local: None,
                },
            );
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
            json!({
                "id": r.id,
                "kind": r.kind,
                "audio_out": r.audio_out,
                "source": source,
                "options": r.options.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>(),
                "listed": r.listed,
                "usable": usable,
                "size": r.at.iter().filter_map(|(_, v)| v["disk"].as_u64()).max(),
                "need": ranked.iter().filter_map(|p| p.need).max(),
                "state": state,
                "loaded": loaded,
                "loading": loading,
                "disk": disk,
                "split": split,
                "members": r.at.iter().map(|(_, v)| v.clone()).collect::<Vec<_>>(),
                "place": ranked.first().map(|p| p.json(&seats)),
            })
        })
        .collect();
    let mut downloads = Vec::new();
    for s in &seats {
        for d in s.raw().map_or(&[][..], |r| array(r, "downloads")) {
            let mut d = d.clone();
            d["member"] = s.json();
            downloads.push(d);
        }
    }
    let members: Vec<Value> = seats
        .iter()
        .map(|s| {
            let raw = s.raw.as_ref();
            let at = |p: &str| raw.and_then(|r| r.pointer(p)).cloned().unwrap_or(Value::Null);
            let mut v = s.json();
            v["state"] = json!(s.state);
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
    let mut v = catalogue(api);
    if let Some(models) = v["models"].as_array_mut() {
        models.retain(|m| m["id"].as_str().is_some_and(|id| api.user_can_use(req, id)));
        for m in models {
            m["members"] = json!([]);
            m["place"] = Value::Null;
            if let Some(o) = m.as_object_mut() {
                for k in ["source", "options", "size", "need"] {
                    o.remove(k);
                }
            }
        }
    }
    if let Some(members) = v["members"].as_array_mut() {
        for m in members {
            *m = json!({"id": m["id"], "name": m["name"], "self": m["self"], "state": m["state"]});
        }
    }
    v["downloads"] = json!([]);
    v
}

// ---- asking a member --------------------------------------------------------------------------

/// A request to member `id` over a cluster link, with its answer or the error it gave.
fn ask(api: &Api, id: &str, path: &str, body: &Value) -> ApiResult<Value> {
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
    let api = api.clone();
    let _ = std::thread::Builder::new()
        .name("oxinfer-cluster-refresh".into())
        .spawn(move || api.peers.refresh());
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
    }
    b
}

fn query_places(api: &Api, seats: &[Seat], b: &Value) -> ApiResult<Vec<Place>> {
    let spec = web::load_spec(b)?;
    let base = web::base_of(&spec.source);
    let local = if base == spec.source || Path::new(&spec.source).exists() {
        api.models.size_on_disk(&spec)
    } else {
        super::super::ModelSpec::new(base).ok().and_then(|s| api.models.size_on_disk(&s))
    };
    Ok(places(
        seats,
        &Query {
            id: &spec.id,
            source: &spec.source,
            options: &spec.options,
            local,
        },
    ))
}

fn load(api: &Arc<Api>, b: &Value) -> ApiResult<Value> {
    let seats = seats(api);
    let ranked = query_places(api, &seats, b)?;
    let named = text(b, "member").filter(|m| !m.is_empty());
    let at = match named {
        Some(m) => find_seat(&seats, m)?,
        None => ranked.first().map_or(0, |p| p.seat),
    };
    let body = without_member(b);
    let mut out = if seats[at].me {
        web::load_here(api, &body)?
    } else {
        let v = ask(api, &seats[at].id, "/v1/cluster/node/load", &body)?;
        refresh_later(api);
        v
    };
    let place = ranked.iter().find(|p| p.seat == at);
    out["member"] = seats[at].json();
    out["chosen"] = json!(named.is_some());
    out["how"] = json!(place.map(|p| p.how));
    out["why"] = json!(match (named.is_some(), place) {
        (true, Some(p)) => format!("asked for; {}", p.why),
        (true, None) => "asked for".to_string(),
        (false, Some(p)) => p.why.clone(),
        (false, None) => String::new(),
    });
    out["places"] = json!(ranked.iter().map(|p| p.json(&seats)).collect::<Vec<_>>());
    Ok(out)
}

fn unload(api: &Arc<Api>, b: &Value) -> ApiResult<Value> {
    let id = text(b, "id")
        .or_else(|| text(b, "model"))
        .ok_or_else(|| ApiError::bad("models/unload: no \"id\"").param("id"))?;
    // What the members say now, not two seconds ago: a model a request just had loaded on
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
/// /v1/cluster/models/place`, `/load`, `/unload`, `/v1/cluster/downloads`, `/downloads/cancel`,
/// and what a member asks of another over a cluster link, `POST /v1/cluster/node/...`. None for
/// any other path.
pub(crate) fn route(api: &Arc<Api>, req: &ApiRequest, path: &str) -> Option<ApiResult<Output>> {
    let rest = path.strip_prefix("/v1/cluster/")?;
    if !matches!(
        rest,
        "models"
            | "models/place"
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
        "models" if get => {
            api.manage(req, false)?;
            json_ok(catalogue(api))
        }
        "downloads" if get => {
            api.manage(req, false)?;
            json_ok(json!({"data": catalogue(api)["downloads"]}))
        }
        "models/place" if post => {
            operator(true)?;
            let b = body()?;
            let spec = web::load_spec(&b)?;
            let seats = seats(api);
            let ranked = query_places(api, &seats, &b)?;
            let (have, to, total) = download_places(&seats, web::base_of(&spec.source), b.get("total").and_then(Value::as_u64));
            json_ok(json!({
                "id": spec.id,
                "model": spec.source,
                "load": ranked.iter().map(|p| p.json(&seats)).collect::<Vec<_>>(),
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
        "node/load" if post => json_ok(web::load_here(api, &member("load")?)?),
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
