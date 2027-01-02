//! Where a model should run: one cost model for every placement decision of a cluster
//! (docs/cluster.md, "Where a model goes").
//!
//! [`rank`] is a pure function: a model ([`Model`]), the members as they last described
//! themselves ([`Node`]), the member that was asked, and what the answer is for ([`Purpose`]).
//! It lists every placement (the whole model on one member, or split across a pair), estimates
//! for each how long until it can answer and how fast it then runs, and orders them by one
//! figure:
//!
//! ```text
//! cost = seconds until it is ready + the purpose's work / steady speed
//! ```
//!
//! the time until a reference amount of work is done ([`Policy::horizon_request`] tokens for a
//! request, [`Policy::horizon_load`] for a load by hand). Costs within [`Policy::tie`] of the
//! best are equal, and equals are told apart by rules that do not depend on who computes them
//! (the node id last), so that every member gives the same answer from the same figures and a
//! figure that moves a little between two polls does not move the model.
//!
//! The speeds come, in this order of preference, from what was observed (the median per-session
//! decode rate on that member), from what the member measured of itself (its CPU kernels'
//! rates, [`crate::advisor::calibrate`], published as `speed` in its state), and from its
//! hardware alone (cores; a GPU's backend, its reference device scaled by the device's memory
//! bandwidth, [`crate::advisor::gpu_scale`]; whether the backend decodes the model's family at
//! all, [`crate::advisor::family_decodes`]; whether the card's free memory takes it now,
//! [`Node::gpu_held`]). A member that publishes no figure (oxinfer 0.0.27 and before) is
//! estimated from its hardware.
//!
//! Every constant is in [`POLICY`]. The speed estimates are checked against runs on four
//! machines (docs/cluster.md, "The estimates against runs"; `the_estimates_against_runs` in the
//! tests): `oxinfer cluster place MODEL` prints them on a running cluster.

use crate::advisor::{self, Decode};
use crate::platform::GpuKind;
use serde_json::{Value, json};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

// ---- the policy ---------------------------------------------------------------------------------

/// Every tunable of the placement.
pub(crate) struct Policy {
    /// The work a request stands for, in tokens: an answer or two. A placement that needs a
    /// long download only wins over a slow one that is ready when it is this much faster.
    pub horizon_request: f64,
    /// The work a load by hand stands for: a session's worth. The steady speed counts more.
    pub horizon_load: f64,
    /// Costs within this fraction of the best are equal.
    pub tie: f64,
    /// The same for a small model, whose place is decided by where the request is.
    pub small_tie: f64,
    /// A small model is fast enough at this many tokens per second: what a member does beyond
    /// it does not count, so that the member asked keeps the request when it is quick enough.
    pub small_enough: f64,
    /// A model that takes less memory than this is small: bound by latency, not throughput.
    pub small_bytes: u64,
    /// What a download from the hub is taken to reach, bytes per second, where no member has
    /// measured one ([`hub_rate`]).
    pub hub_bps: f64,
    /// What reading weights from the cache's disk is taken to reach (not measured).
    pub disk_bps: f64,
    /// A member whose memory is held by models in use: what waiting for them is taken to cost.
    pub busy_wait_s: f64,
    /// A split model's cost is multiplied by this: it decodes plainly (no prompt cache, no
    /// draft, no constrained output), so it has to be this much better than one member alone.
    pub split_handicap: f64,
    /// What crosses a split's link per decoded token when the model does not say: the residual
    /// row out and the logits back (248,320 floats, a megabyte, for a 27B model's vocabulary).
    pub split_token_bytes: f64,
    /// A link nobody measured (a static peer, two older members seen from a third).
    pub unknown_rtt_s: f64,
    pub unknown_bps: f64,
    /// How much faster than a reference CPU a GPU backend computes a model that is bound by
    /// compute (image, video, audio), by backend. Not measured: the order of magnitude.
    pub compute_gain: [(GpuKind, f64); 3],
    /// What a compute-bound model does on the reference CPU, in the units of the horizons
    /// (tokens per second): so that its load and download times weigh as for a chat model.
    pub compute_ref: f64,
    /// An idle model used within this many seconds is one someone relies on.
    pub recent_s: f64,
    /// What unloading such a model is taken to cost beyond reading it again: its next request
    /// waits for that (not measured: a weight, so that an idle member is taken first).
    pub recent_evict_s: f64,
    /// What a discrete GPU keeps free beside a model's weights (the KV cache, activations):
    /// the registry's own spare ([`super::super::registry`]'s `VRAM_SPARE`) and a little more.
    pub vram_spare: u64,
}

pub(crate) const POLICY: Policy = Policy {
    horizon_request: 2_000.0,
    horizon_load: 50_000.0,
    tie: 0.10,
    small_tie: 0.25,
    small_enough: 30.0,
    small_bytes: 4 << 30,
    hub_bps: 20e6,
    disk_bps: 1.5e9,
    busy_wait_s: 120.0,
    split_handicap: 1.25,
    split_token_bytes: (1 << 20) as f64,
    unknown_rtt_s: 0.001,
    unknown_bps: 100e6,
    compute_gain: [(GpuKind::Cuda, 25.0), (GpuKind::Metal, 12.0), (GpuKind::Vulkan, 2.0)],
    compute_ref: 15.0,
    recent_s: 600.0,
    recent_evict_s: 60.0,
    vram_spare: 2 << 30,
};

/// What "fast" means for a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// A large language model: a decoded token reads its weights once, so the CPU or a unified
    /// memory is bound by memory bandwidth, and a GPU by its throughput while the weights fit it.
    Llm,
    /// Diffusion, video, audio: bound by compute. A GPU where the weights fit it.
    Compute,
    /// Small enough to be quick anywhere: bound by latency. The member asked, else the nearest.
    Small,
}

/// Whether a model of `kind` computes rather than decodes tokens (image, video, audio: its
/// speed is then a GPU's gain over a CPU, not tokens per second), whatever its size.
pub(crate) fn compute_bound(kind: Option<&str>) -> bool {
    matches!(
        kind,
        Some(
            "image"
                | "video"
                | "speech"
                | "tts"
                | "text-to-speech"
                | "transcription"
                | "speech-to-text"
                | "audio"
                | "isolation"
                | "separation"
                | "vad"
                | "depth"
                | "ocr"
        )
    )
}

/// One row per class: what bounds it, how close two costs are equal, the speed beyond which
/// more does not count, whether the distance from the member asked decides between equals.
pub(crate) struct ClassRule {
    pub class: Class,
    pub bound: &'static str,
    pub tie: f64,
    pub enough: f64,
    pub near: bool,
}

pub(crate) const CLASSES: [ClassRule; 3] = [
    ClassRule {
        class: Class::Llm,
        bound: "memory bandwidth on a CPU or unified memory, the GPU's throughput when the weights fit it",
        tie: POLICY.tie,
        enough: f64::INFINITY,
        near: false,
    },
    ClassRule {
        class: Class::Compute,
        bound: "compute: a GPU that holds the weights",
        tie: POLICY.tie,
        enough: f64::INFINITY,
        near: false,
    },
    ClassRule {
        class: Class::Small,
        bound: "latency: the member that was asked, else the nearest that is fast enough",
        tie: POLICY.small_tie,
        enough: POLICY.small_enough,
        near: true,
    },
];

impl Class {
    /// The class of a model of `kind` (the server's or the catalog's name for it; None: not
    /// known, taken for a chat model) that takes `need` bytes.
    pub fn of(kind: Option<&str>, need: u64) -> Class {
        match kind {
            _ if need > 0 && need < POLICY.small_bytes => Class::Small,
            k if compute_bound(k) => Class::Compute,
            _ => Class::Llm,
        }
    }

    pub fn rule(self) -> &'static ClassRule {
        CLASSES.iter().find(|r| r.class == self).expect("every class has a rule")
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Class::Llm => "llm",
            Class::Compute => "compute",
            Class::Small => "small",
        }
    }
}

/// What a placement is ranked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Purpose {
    /// A request that names the model: the answer matters now.
    Request,
    /// A load by hand, and what the model list shows: the model will be used for a while.
    Load,
}

// ---- the inputs ---------------------------------------------------------------------------------

/// The model to place.
#[derive(Clone, Debug)]
pub(crate) struct Model {
    pub source: String,
    pub class: Class,
    /// It computes rather than decodes tokens ([`compute_bound`]).
    pub compute: bool,
    /// The bytes of its files (what a member without them fetches); 0: not known.
    pub files: u64,
    /// The memory a whole load takes; 0: not known (it is then taken to fit).
    pub need: u64,
    pub decode: Decode,
    /// A chat model that nothing forbids to split (whether its architecture can be cut is
    /// found out by the member that has its files).
    pub splittable: bool,
    /// A repo id or a preset: a member without the files downloads them. A path is where it is.
    pub fetchable: bool,
    /// Its `device=cpu` option: no GPU is counted on.
    pub cpu_only: bool,
    /// Its checkpoint's `model_type`, when a member that has its files says it (`arch`): which
    /// backends decode it on the GPU ([`advisor::family_decodes`]). None: read from its name.
    pub arch: Option<String>,
    /// What a decoded token sends across a split's link, bytes (the row out, the logits back:
    /// [`super::auto::split_token_bytes`]), when the member that ranks has its configuration;
    /// None: [`Policy::split_token_bytes`].
    pub link_bytes: Option<f64>,
    /// What a decoded token reads, layer by layer, of a model whose layers do not each run
    /// once (GLM-5.4: its looped layers once per cycle), and the cuts a split of it may make
    /// ([`crate::split::Cuts`]; [`Model::with_layer_work`], [`layer_work`]). None: every layer
    /// runs once, a token's time follows the bytes held.
    pub layer_work: Option<crate::split::Cuts>,
    /// The bytes per token guessed from its size, before [`Model::with_layer_work`] scaled them.
    guess_gb: f64,
}

impl Model {
    /// The model `source` with its load `options`, `files` bytes to fetch and `need` bytes to
    /// load (0: not known). A model of the catalog ([`advisor::lookup`]: a repo id) that no member has the files of
    /// (`files` or `need` 0) is taken as the catalog has it: its kind, its download, the memory
    /// of its variant for the load's `quant` ([`advisor::memory_of`]), and the layer work of a
    /// model whose layers do not each run once ([`advisor::layer_cuts`]: GLM-5.4's loop, as the
    /// loader computes it from the files), which a member that has them replaces
    /// ([`Model::with_layer_work`]).
    pub fn new(source: &str, kind: Option<&str>, options: &[(String, String)], files: u64, need: u64, fetchable: bool) -> Model {
        let opt = |k: &str| options.iter().find(|(o, _)| o == k).map(|(_, v)| v.as_str());
        let entry = advisor::lookup(source);
        let kind = kind.or(opt("kind")).or(entry.map(|m| m.kind.as_str()));
        let files = match entry {
            Some(m) if files == 0 && fetchable => (m.download_gb * 1e9) as u64,
            _ => files,
        };
        let need = match entry {
            Some(m) if need == 0 => (advisor::memory_of(m, opt("quant")) * 1e9) as u64,
            _ => need,
        };
        let decode = advisor::decode_of(source, opt("quant"), need as f64 / 1e9);
        Model {
            source: source.to_string(),
            class: Class::of(kind, need),
            compute: compute_bound(kind),
            files,
            need,
            decode,
            splittable: kind.is_none_or(|k| k == "chat") && opt("split").is_none(),
            fetchable,
            cpu_only: opt("device") == Some("cpu"),
            arch: None,
            link_bytes: None,
            layer_work: None,
            guess_gb: decode.token_gb,
        }
        .with_layer_work(entry.and_then(advisor::layer_cuts))
    }

    /// The model, its layers reading per token what `cuts` says ([`Model::layer_work`]): the
    /// estimates count a token's work per layer slot. Its bytes read per token, where they are
    /// guessed from its size (not measured: the loader's figure already counts the slots), are
    /// the guess times the work over the bytes held, and its layers' fixed cost is per slot
    /// (GLM-5.4: 106 of its 78 layers). A split's share is then a share of that work, at a cut
    /// the model allows. `cuts` whose layers each run once change nothing (and None keeps what
    /// the catalog said, [`Model::new`]); a second call replaces the first's work.
    pub fn with_layer_work(mut self, cuts: Option<crate::split::Cuts>) -> Model {
        let Some(c) = cuts.filter(|c| !c.work.is_empty() && c.work != c.held && c.work.len() == c.held.len()) else {
            return self;
        };
        let (held, work) = totals(&c);
        if !self.decode.known && held > 0 {
            self.decode.token_gb = self.guess_gb * work as f64 / held as f64;
        }
        self.decode.layers = slots(&c).min(u16::MAX as usize) as u16;
        self.layer_work = Some(c);
        self
    }
}

/// What a model's layers hold and what a token reads of them (the embeddings and the head
/// counted once in both).
fn totals(c: &crate::split::Cuts) -> (u64, u64) {
    let side = c.front + c.tail;
    (side + c.held.iter().sum::<u64>(), side + c.work.iter().sum::<u64>())
}

/// The layer slots a token runs: each layer once per run of it (its work over its bytes).
fn slots(c: &crate::split::Cuts) -> usize {
    c.held
        .iter()
        .zip(&c.work)
        .map(|(&h, &w)| w.checked_div(h).map_or(1, |r| r.max(1) as usize))
        .sum()
}

/// [`Model::layer_work`] of the checkpoint in `dir`: GLM-5.4's (a looped region), from its
/// headers and config ([`crate::split::Cuts::glm5`]); None for any other model.
pub(crate) fn layer_work(dir: &std::path::Path) -> Option<crate::split::Cuts> {
    if !crate::glm5::is_model_type(&crate::config::model_type(dir).ok()?) {
        return None;
    }
    let cfg = crate::glm5::Glm5Config::load(dir).ok()?;
    cfg.looped.as_ref()?;
    let files = crate::safetensors::ModelFiles::open(dir, false).ok()?;
    let b = crate::glm5::weight_bytes(&files, &cfg).ok()?;
    Some(crate::split::Cuts::glm5(&b, &cfg))
}

/// [`layer_work`], kept per checkpoint (by its `config.json`'s time): what a member says of
/// the models it lists, at each state it sends ([`layer_work_json`]), without reading their
/// headers again. A loop model whose files cannot be read yet (a download under way) is
/// asked again.
pub(crate) fn layer_work_cached(dir: &std::path::Path) -> Option<crate::split::Cuts> {
    type Seen = Vec<(std::path::PathBuf, std::time::SystemTime, Option<crate::split::Cuts>)>;
    static SEEN: Mutex<Seen> = Mutex::new(Vec::new());
    let stamp = std::fs::metadata(dir.join("config.json")).and_then(|m| m.modified()).ok()?;
    if let Some((_, _, c)) = SEEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|(p, t, _)| p == dir && *t == stamp)
    {
        return c.clone();
    }
    let looped = crate::config::model_type(dir).is_ok_and(|t| crate::glm5::is_model_type(&t))
        && crate::glm5::Glm5Config::load(dir).is_ok_and(|c| c.looped.is_some());
    let c = if looped { layer_work(dir) } else { None };
    if looped && c.is_none() {
        return None;
    }
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    seen.retain(|(p, _, _)| p != dir);
    if seen.len() >= 256 {
        seen.remove(0);
    }
    seen.push((dir.to_path_buf(), stamp, c.clone()));
    c
}

/// The most layers a member's `layer_work` is read with ([`layer_work_from`]).
const MAX_LAYER_WORK: usize = 4096;

/// [`Model::layer_work`] as a member says it of a model it lists (`models[].layer_work`,
/// `disk[].layer_work`): `front`, `tail` (bytes), `held[]` and `work[]` (per layer) and `whole`
/// (`[start, end]`: the layers that stay on one side; null when none). Members that do not
/// know the field ignore it, and a model it is not said of is estimated from its bytes held.
pub(crate) fn layer_work_json(c: &crate::split::Cuts) -> Value {
    json!({
        "front": c.front,
        "tail": c.tail,
        "held": c.held,
        "work": c.work,
        "whole": c.whole.as_ref().map(|r| [r.start, r.end]),
    })
}

/// [`layer_work_json`] read back; None when it is not one (missing, of another shape, its
/// layers not matching, its `whole` out of them).
pub(crate) fn layer_work_from(v: &Value) -> Option<crate::split::Cuts> {
    let list = |k: &str| -> Option<Vec<u64>> { v.get(k)?.as_array()?.iter().map(Value::as_u64).collect() };
    let (held, work) = (list("held")?, list("work")?);
    if held.is_empty() || held.len() != work.len() || held.len() > MAX_LAYER_WORK {
        return None;
    }
    let whole = match v.get("whole") {
        None | Some(Value::Null) => None,
        Some(w) => {
            let (a, b) = (w.get(0)?.as_u64()? as usize, w.get(1)?.as_u64()? as usize);
            if a >= b || b > held.len() {
                return None;
            }
            Some(a..b)
        }
    };
    Some(crate::split::Cuts {
        front: v.get("front")?.as_u64()?,
        tail: v.get("tail")?.as_u64()?,
        held,
        work,
        whole,
    })
}

/// [`Model::layer_work`] of model `id` (files `source`) as the member whose state is `raw`
/// says it: from its listed models, else from its cache's entries (as [`arch_in`]).
pub(crate) fn layer_work_in(raw: &Value, id: &str, source: &str) -> Option<crate::split::Cuts> {
    let rows = |k: &str| raw.get(k).and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
    let of = |v: &Value| v.get("layer_work").and_then(layer_work_from);
    rows("models")
        .iter()
        .filter(|m| m.get("id").and_then(Value::as_str) == Some(id))
        .find_map(of)
        .or_else(|| {
            rows("disk")
                .iter()
                .filter(|d| matches!(d.get("model").and_then(Value::as_str), Some(x) if x == source || x == id))
                .find_map(of)
        })
}

/// The split of a model whose layers do not each run once ([`Model::layer_work`]): the cut a
/// split makes ([`crate::split::share_cut`]: the allowed one nearest to the share at which
/// both halves take the same time, `tf` and `tw` being a token's seconds on each were the
/// whole model there, within what each member can hold), as the front's share of a token's
/// work and of the bytes held. None: no allowed cut fits both.
pub(crate) fn work_share(
    c: &crate::split::Cuts,
    need: u64,
    front: Option<u64>,
    worker: Option<u64>,
    tf: f64,
    tw: f64,
) -> Option<(f64, f64)> {
    let (held, work) = totals(c);
    if held == 0 || work == 0 {
        return None;
    }
    // (The members' memory in the checkpoint's bytes: what a load takes may differ from them.)
    let scale = if need > 0 { held as f64 / need as f64 } else { 1.0 };
    let limit = |b: Option<u64>| b.map(|b| (b as f64 * scale) as u64);
    let even = if tf + tw > 0.0 { tw / (tf + tw) } else { 0.5 };
    let k = crate::split::share_cut(c, even, limit(front), limit(worker))?;
    let w: u64 = c.front + c.work[..k].iter().sum::<u64>();
    let h: u64 = c.front + c.held[..k].iter().sum::<u64>();
    Some((w as f64 / work as f64, h as f64 / held as f64))
}

/// A link between two members, as one of them measured it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Link {
    pub rtt_us: u64,
    /// Bytes per second (the burst through the link, else the interface's speed).
    pub bps: Option<u64>,
    /// The member cannot be dialed: the path is connections it opened itself.
    pub reverse: bool,
}

/// A member, as it last described itself, and what it has of the model.
#[derive(Clone, Debug, Default)]
pub(crate) struct Node {
    pub id: String,
    pub name: String,
    /// It answers, speaks this member's protocol, and a link to it works.
    pub usable: bool,
    /// About to restart into a newer version.
    pub draining: bool,
    pub version: String,
    /// The GPU backend models run on there (None: the CPU).
    pub gpu: Option<GpuKind>,
    pub gpu_name: String,
    /// The GPU shares the machine's memory.
    pub unified: bool,
    /// The GPU's memory: its own, or the machine's when unified.
    pub gpu_mem: Option<u64>,
    /// A discrete GPU's memory free now (`device.vram_free`; None: not said, or unified).
    pub vram_free: Option<u64>,
    /// The device memory its idle loaded models took: what a load may have unloaded there; and
    /// of that, what models used in the last [`Policy::recent_s`] took.
    pub vram_idle: u64,
    pub vram_recent: u64,
    /// The GPU's memory bandwidth as the member's table has it (`device.bandwidth_gbps`); None:
    /// [`advisor::GPU_BANDWIDTH`] by its name.
    pub gpu_gbps: Option<f64>,
    /// The GPU's memory bandwidth as the member measured it (`device.measured_gbps`,
    /// [`crate::gpu::Backend::measure_bandwidth`]): preferred to the table's. None: not
    /// measured (yet), or an older member.
    pub gpu_measured: Option<f64>,
    /// What loaded models may take, and what a load can take now.
    pub budget: Option<u64>,
    pub free: Option<u64>,
    /// The memory of its loaded models that no request uses: what a load may have unloaded.
    pub evictable: u64,
    /// Of that, the models used in the last [`Policy::recent_s`] seconds (`idle_secs`): what
    /// someone relies on, and would wait to have loaded again.
    pub recent: u64,
    /// The memory its loads in progress will take (they are not in `free` yet).
    pub reserved: u64,
    /// The memory it holds and cannot unload now (models in use, a load under way, the last
    /// layers of other members' split models), and the most its models may hold with that
    /// (`memory.held`, `memory.limit`; None: it does not say, an older member).
    pub held: Option<u64>,
    pub limit: Option<u64>,
    pub cores: usize,
    /// Its CPU kernels' rates as it measured them (GB/s per format); None: it says nothing
    /// (an older member, or not measured yet) and they are guessed from its cores.
    pub cpu_rates: Option<[f64; 7]>,
    /// What its downloads from the hub reached, bytes per second (`speed.hub_bps`: the median
    /// of its last few, `note_download`); None: it has measured none (or is an older member).
    pub hub_bps: Option<f64>,
    /// Requests it runs now.
    pub requests: usize,
    pub disk_free: Option<u64>,
    /// Its links to other members (by node id), as it measured them.
    pub links: Vec<(String, Link)>,
    // ---- of the model ----
    /// It can be asked to run the model whole: it lists it, or takes models on request.
    pub hosts: bool,
    /// The bytes of the model's files there (None: not there).
    pub files: Option<u64>,
    /// The memory the model takes there, when the member says (its own `memory_gb` for it);
    /// None: [`Model::need`].
    pub need: Option<u64>,
    /// It has the same files, as far as running the last layers of a split goes (a path it
    /// does not list, found by asking it).
    pub tail_files: Option<u64>,
    /// What an interrupted download left there.
    pub partial: u64,
    pub loaded: bool,
    /// A load or a download of it runs there.
    pub loading: bool,
    /// It is the front of a split of the model, with this member (a node id).
    pub split_with: Option<String>,
    /// Tokens per second for one session of this model on this member.
    pub observed: Option<f64>,
}

/// Earlier members send only the aggregate peak across concurrent requests.
/// Fall back to an estimate for them, as for a model with no recent samples.
pub(crate) fn session_rate(load: &Value, id: &str) -> Option<f64> {
    load.get("models")?
        .get(id)?
        .get("session_tokens_per_sec")?
        .as_f64()
        .filter(|x| x.is_finite() && *x > 0.0)
}

impl Node {
    /// What a member's state (`GET /v1/cluster`, the gossip's `node`) says of the machine. The
    /// fields of the model are left for the caller. A field an older member does not send is
    /// left unknown.
    pub fn of(id: &str, raw: &Value, usable: bool) -> Node {
        let u = |p: &str| raw.pointer(p).and_then(Value::as_u64);
        let s = |p: &str| raw.pointer(p).and_then(Value::as_str);
        // (A member that runs on its GPU names the backend as it started, `cuda (sm_120)`; one
        // that has not started it yet, by its kind alone.)
        let gpu = match s("/device/backend").and_then(|b| b.split([' ', '(']).next()) {
            Some("cuda") => Some(GpuKind::Cuda),
            Some("metal") => Some(GpuKind::Metal),
            Some("vulkan") => Some(GpuKind::Vulkan),
            _ => None,
        };
        let unified = raw.pointer("/device/unified").and_then(Value::as_bool) == Some(true);
        let models = raw.get("models").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
        let bytes = |m: &Value, k: &str| m.get(k).and_then(Value::as_u64).unwrap_or(0);
        let loaded = |m: &Value| m.get("loaded").and_then(Value::as_bool) == Some(true);
        let moving = |m: &Value| {
            matches!(
                m.get("state").and_then(Value::as_str),
                Some("queued" | "waiting" | "downloading" | "loading")
            )
        };
        let idle = |m: &Value| loaded(m) && bytes(m, "requests") == 0;
        let recent = |m: &Value| m.get("idle_secs").and_then(Value::as_f64).is_some_and(|s| s < POLICY.recent_s);
        let cpu_rates = raw.pointer("/speed/cpu_gbps").and_then(Value::as_array).and_then(|a| {
            let v: Vec<f64> = a.iter().filter_map(Value::as_f64).collect();
            <[f64; 7]>::try_from(v).ok().filter(|r| r.iter().all(|x| x.is_finite() && *x > 0.0))
        });
        let links = raw
            .get("links")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|l| {
                Some((
                    l.get("id")?.as_str()?.to_string(),
                    Link {
                        rtt_us: l.get("rtt_us")?.as_u64()?,
                        bps: l.get("bytes_per_sec").and_then(Value::as_u64),
                        reverse: l.get("reverse").and_then(Value::as_bool) == Some(true),
                    },
                ))
            })
            .collect();
        Node {
            id: id.to_string(),
            name: s("/node/name").map_or_else(|| id[..id.len().min(8)].to_string(), str::to_string),
            usable,
            draining: raw.pointer("/node/draining").and_then(Value::as_bool) == Some(true),
            version: s("/version").unwrap_or_default().to_string(),
            gpu,
            gpu_name: s("/device/name").unwrap_or_default().to_string(),
            unified,
            gpu_mem: if unified { u("/memory/total") } else { u("/device/vram_total") },
            vram_free: if unified { None } else { u("/device/vram_free") },
            vram_idle: models.iter().filter(|m| idle(m)).map(|m| bytes(m, "vram")).sum(),
            vram_recent: models.iter().filter(|m| idle(m) && recent(m)).map(|m| bytes(m, "vram")).sum(),
            gpu_gbps: raw
                .pointer("/device/bandwidth_gbps")
                .and_then(Value::as_f64)
                .filter(|g| g.is_finite() && *g > 0.0),
            gpu_measured: raw
                .pointer("/device/measured_gbps")
                .and_then(Value::as_f64)
                .filter(|g| g.is_finite() && *g > 0.0),
            budget: u("/memory/budget"),
            free: u("/memory/free"),
            evictable: models.iter().filter(|m| idle(m)).map(|m| bytes(m, "memory")).sum(),
            recent: models.iter().filter(|m| idle(m) && recent(m)).map(|m| bytes(m, "memory")).sum(),
            reserved: models.iter().filter(|m| !loaded(m) && moving(m)).map(|m| bytes(m, "need")).sum(),
            held: u("/memory/held"),
            limit: u("/memory/limit"),
            cores: u("/device/cores").unwrap_or(0) as usize,
            cpu_rates,
            hub_bps: raw
                .pointer("/speed/hub_bps")
                .and_then(Value::as_f64)
                .filter(|b| b.is_finite() && *b > 0.0),
            // (Counts another machine gives are added to: bounded where they are read.)
            requests: u("/load/requests").unwrap_or(0).min(u32::MAX as u64) as usize,
            disk_free: u("/cache/free"),
            links,
            ..Node::default()
        }
    }

    /// What the member says of model `id` (`entry`: its row of the member's list, if it lists
    /// it): loaded, a load in progress, the member it is split with, and the speed seen. (What this model's own load counts in `evictable`
    /// and `reserved` is taken back out.)
    pub fn with_entry(mut self, entry: Option<&Value>, raw: &Value, id: &str) -> Node {
        if let Some(m) = entry {
            let n = |k: &str| m.get(k).and_then(Value::as_u64).unwrap_or(0);
            self.loaded = m.get("loaded").and_then(Value::as_bool) == Some(true);
            self.loading = !self.loaded
                && matches!(
                    m.get("state").and_then(Value::as_str),
                    Some("queued" | "waiting" | "downloading" | "loading")
                );
            self.split_with = m.pointer("/split/worker").and_then(Value::as_str).map(str::to_string);
            if self.loaded && n("requests") == 0 {
                self.evictable = self.evictable.saturating_sub(n("memory"));
                self.vram_idle = self.vram_idle.saturating_sub(n("vram"));
                if m.get("idle_secs").and_then(Value::as_f64).is_some_and(|s| s < POLICY.recent_s) {
                    self.recent = self.recent.saturating_sub(n("memory"));
                    self.vram_recent = self.vram_recent.saturating_sub(n("vram"));
                }
            }
            if self.loading {
                self.reserved = self.reserved.saturating_sub(n("need"));
            }
        }
        self.observed = raw.get("load").and_then(|load| session_rate(load, id));
        self
    }

    fn link_to(&self, other: &str) -> Option<Link> {
        self.links.iter().find(|(id, _)| id == other).map(|(_, l)| *l)
    }

    /// Whether `mem` bytes of weights find no room on its discrete GPU now, whatever idle model
    /// is unloaded for them: the memory free there and what its idle models took fall short
    /// (models in use, or another program, hold the rest). A GPU whose free memory is not said,
    /// or unified memory (counted in [`Node::free`]), is never held.
    pub(crate) fn gpu_held(&self, mem: u64, p: &Policy) -> bool {
        match self.vram_free {
            Some(f) if !self.unified && self.gpu.is_some() && mem > 0 => {
                let want = mem.saturating_add(p.vram_spare);
                f.saturating_add(self.vram_idle) < want && !self.loaded && self.gpu_mem.is_none_or(|t| want <= t)
            }
            _ => false,
        }
    }

    /// The memory a load can take there without unloading anything.
    fn room(&self) -> Option<u64> {
        self.free.map(|f| f.saturating_sub(self.reserved))
    }

    /// Whether a load of `need` bytes would be refused there now: what it holds and cannot
    /// unload leaves no room for it, whatever idle model is unloaded (the member's own rule:
    /// `Registry::can_hold`).
    fn full_for(&self, need: u64) -> bool {
        matches!((self.held, self.limit), (Some(h), Some(l)) if h > 0 && h.saturating_add(need) > l)
    }

    /// The most a part of a model may take there: its budget, less what it cannot unload.
    fn most(&self) -> Option<u64> {
        match (self.budget, self.held, self.limit) {
            (b, Some(h), Some(l)) if h > 0 => Some(l.saturating_sub(h).min(b.unwrap_or(u64::MAX))),
            (b, ..) => b,
        }
    }
}

/// The `model_type` a member's state gives for model `id` (from `source`): its row of the list
/// (`arch` of a loaded model), else its cache's entry of those files. None: it does not say (an
/// older member, files it does not have).
pub(crate) fn arch_in(raw: &Value, id: &str, source: &str) -> Option<String> {
    let arch = |v: &Value| v.get("arch").and_then(Value::as_str).filter(|a| !a.is_empty()).map(str::to_string);
    let rows = |k: &str| raw.get(k).and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
    rows("models")
        .iter()
        .filter(|m| m.get("id").and_then(Value::as_str) == Some(id))
        .find_map(arch)
        .or_else(|| {
            rows("disk")
                .iter()
                .filter(|d| matches!(d.get("model").and_then(Value::as_str), Some(x) if x == source || x == id))
                .find_map(arch)
        })
}

// ---- the result ---------------------------------------------------------------------------------

/// What a speed estimate rests on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Basis {
    /// Tokens per second this model reached on that member.
    Observed,
    /// The member's own measurement: of its CPU kernels, or of its GPU's memory bandwidth (the
    /// reference device's rates scaled by it).
    Measured,
    /// The GPU backend's reference device ([`advisor::GPU_REFS`]), which is this very device.
    Reference,
    /// The reference device's rates scaled by this device's memory bandwidth
    /// ([`advisor::gpu_scale`]).
    Bandwidth,
    /// Hardware alone: the cores, or a reference device that is another one.
    Estimated,
}

impl Basis {
    pub fn as_str(self) -> &'static str {
        match self {
            Basis::Observed => "observed",
            Basis::Measured => "measured",
            Basis::Reference => "reference",
            Basis::Bandwidth => "bandwidth",
            Basis::Estimated => "estimated",
        }
    }
}

/// How a placement comes about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum How {
    Loaded,
    Loading,
    Load,
    Split,
    Download,
    Missing,
}

impl How {
    pub fn as_str(self) -> &'static str {
        match self {
            How::Loaded => "loaded",
            // (To the model list a load in progress is a load: `state` says where it stands.)
            How::Loading | How::Load => "load",
            How::Split => "split",
            How::Download => "download",
            How::Missing => "missing",
        }
    }
}

/// One placement of the model, with its estimates.
#[derive(Clone, Debug)]
pub(crate) struct Opt {
    /// The member that runs it (a split's front): an index into the nodes.
    pub at: usize,
    /// The member that runs a split's last layers.
    pub with: Option<usize>,
    /// The fraction of a token's work on `at`: of the bytes held, for a model whose layers each
    /// run once (GLM-5.4: of its layer slots' bytes, [`Model::layer_work`]); 1 when not split.
    pub share: f64,
    pub how: How,
    /// It can be done: the members answer, the model fits, its files are there or can be
    /// fetched.
    pub feasible: bool,
    /// Feasible only after something done by hand (a download on a split's other member).
    pub manual: bool,
    /// The model takes more than the member's memory budget.
    pub never: bool,
    /// It does not fit in the memory free now.
    pub no_room: bool,
    pub draining: bool,
    /// Seconds until it can answer (a download, the load, what is unloaded for it).
    pub ready_s: f64,
    /// Tokens per second once it runs (a compute-bound model: in the same units, from
    /// [`Policy::compute_ref`]).
    pub speed: f64,
    pub device: &'static str,
    pub basis: Basis,
    /// The figure placements are ordered by, in seconds (infinite when not feasible).
    pub cost: f64,
    pub fetch: u64,
    pub evict: u64,
    /// A split's link: what a token spends on it (seconds), its round trip and rate, whether
    /// the pair measured it.
    pub link: Option<(f64, Link, bool)>,
    /// In a few words, as the model list shows it.
    pub why: String,
}

/// The speed of the whole model on a member, were it all there: tokens per second, the device
/// and what the figure rests on. `mem`: the bytes of it that member would hold (a split's
/// share), which is what has to fit a GPU.
fn speed_on(m: &Model, n: &Node, mem: u64, p: &Policy) -> (f64, &'static str, Basis) {
    #[cfg(test)]
    if let Some(x) = test_speed(&n.id) {
        // (From its hardware alone: what the node measured of itself while the tests ran says
        // how busy the machine was then, and two nodes of one machine would differ by it.)
        let plain = Node {
            cpu_rates: None,
            gpu_measured: None,
            ..n.clone()
        };
        let s = estimate_on(m, &plain, mem, p);
        return (s.0 * x, s.1, s.2);
    }
    estimate_on(m, n, mem, p)
}

fn estimate_on(m: &Model, n: &Node, mem: u64, p: &Policy) -> (f64, &'static str, Basis) {
    let rates = n.cpu_rates.unwrap_or_else(|| advisor::guess_cpu_rates(n.cores));
    let cpu_basis = if n.cpu_rates.is_some() { Basis::Measured } else { Basis::Estimated };
    // (A discrete GPU whose memory models in use hold: the load would decline the device.)
    let gpu = n.gpu.filter(|_| !m.cpu_only && !n.gpu_held(mem, p));
    let gpu_mem_gb = n.gpu_mem.or(n.budget).map(|b| b as f64 / 1e9);
    if m.compute {
        let cpu = p.compute_ref * rates[0] / advisor::REF_CPU_RATES[0];
        let on_gpu = gpu.filter(|k| gpu_mem_gb.is_none_or(|g| advisor::fits_gpu(*k, n.unified, g, mem as f64 / 1e9)));
        return match on_gpu {
            Some(k) => {
                let gain = p.compute_gain.iter().find(|(g, _)| *g == k).map_or(1.0, |(_, x)| *x);
                (p.compute_ref * gain, k.as_str(), Basis::Estimated)
            }
            None => (cpu, "cpu", cpu_basis),
        };
    }
    let d = Decode {
        memory_gb: mem as f64 / 1e9,
        ..m.decode
    };
    let cpu = advisor::cpu_tok_s(&m.decode, &rates);
    let on_gpu = gpu.and_then(|k| {
        let dev = advisor::GpuDevice::new(k, &n.gpu_name, n.gpu_measured.or(n.gpu_gbps), n.unified, gpu_mem_gb?)
            .measured(n.gpu_measured.is_some());
        let (s, basis) = advisor::gpu_tok_s_on(&d, &m.source, m.arch.as_deref(), &dev)?;
        let basis = match basis {
            advisor::Basis::Reference => Basis::Reference,
            advisor::Basis::Bandwidth => Basis::Bandwidth,
            advisor::Basis::Measured => Basis::Measured,
            _ => Basis::Estimated,
        };
        Some((s, k.as_str(), basis))
    });
    match (on_gpu, cpu) {
        (Some(g), c) if c.is_none_or(|c| g.0 > c) => g,
        (_, Some(c)) => (c, "cpu", cpu_basis),
        // (Nothing to go by: a model of unknown size. One token a second, everywhere alike.)
        (_, None) => (1.0, if gpu.is_some() { "gpu" } else { "cpu" }, Basis::Estimated),
    }
}

/// The link between two members: what `a` measured to `b`, else what `b` measured to `a`, else
/// (neither says: older members) the way through the member that computes this, else a guess.
/// The flag: the pair measured it.
fn link_of(nodes: &[Node], a: usize, b: usize, me: usize, p: &Policy) -> (Link, bool) {
    if let Some(l) = nodes[a].link_to(&nodes[b].id).or_else(|| nodes[b].link_to(&nodes[a].id)) {
        return (l, true);
    }
    let via = |x: usize| nodes[me].link_to(&nodes[x].id);
    if let (Some(x), Some(y)) = (via(a), via(b)) {
        let bps = match (x.bps, y.bps) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (x, y) => x.or(y),
        };
        return (
            Link {
                rtt_us: x.rtt_us + y.rtt_us,
                bps,
                reverse: x.reverse || y.reverse,
            },
            false,
        );
    }
    (
        Link {
            rtt_us: (p.unknown_rtt_s * 1e6) as u64,
            bps: Some(p.unknown_bps as u64),
            reverse: false,
        },
        false,
    )
}

/// The median of `v` (None: empty).
fn median(v: &[f64]) -> Option<f64> {
    let mut v: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    Some(if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 })
}

/// The rate member `i` is taken to download from the hub at, bytes per second: what it
/// measured of its own downloads (`hub_bps`), else the median of what the other members
/// measured of theirs (members of one cluster tend to share a network, and a figure measured
/// anywhere is nearer than a guess), else [`Policy::hub_bps`].
pub(crate) fn hub_rate(nodes: &[Node], i: usize, p: &Policy) -> f64 {
    if let Some(b) = nodes[i].hub_bps {
        return b;
    }
    let others: Vec<f64> = nodes.iter().filter_map(|n| n.hub_bps).collect();
    median(&others).unwrap_or(p.hub_bps)
}

/// What a decoded token of a split model spends on the link: one round trip, and the bytes
/// that cross it at the link's rate.
fn link_token_s(l: &Link, bytes: Option<f64>, p: &Policy) -> f64 {
    l.rtt_us as f64 / 1e6 + bytes.unwrap_or(p.split_token_bytes) / l.bps.map_or(p.unknown_bps, |b| b as f64).max(1.0)
}

/// How far `n` is from the member that was asked: 0 that member, then by the link's round
/// trip (under 1 ms, 10 ms, 100 ms, beyond or unknown).
fn near(nodes: &[Node], me: usize, n: usize) -> u8 {
    if n == me {
        return 0;
    }
    match nodes[me].link_to(&nodes[n].id).or_else(|| nodes[n].link_to(&nodes[me].id)) {
        Some(l) if l.rtt_us < 1_000 => 1,
        Some(l) if l.rtt_us < 10_000 => 2,
        Some(l) if l.rtt_us < 100_000 => 3,
        _ => 4,
    }
}

/// A version as numbers to compare (the first four runs of digits).
fn version_key(v: &str) -> [u64; 4] {
    super::super::peer::version_fields(v)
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

fn secs(s: f64) -> String {
    if s < 1.0 {
        "under a second".into()
    } else if s < 90.0 {
        format!("about {s:.0} s")
    } else if s < 5400.0 {
        format!("about {:.0} min", s / 60.0)
    } else {
        format!("about {:.1} h", s / 3600.0)
    }
}

/// A speed for a reader: tokens per second for a model that decodes tokens, a comparison with
/// a CPU for one that is bound by compute.
pub(crate) fn speed_text(compute: bool, speed: f64, p: &Policy) -> String {
    match compute {
        true => format!("est. {:.1}x a reference CPU", speed / p.compute_ref),
        _ if speed >= 10.0 => format!("est. {speed:.0} tok/s"),
        _ => format!("est. {speed:.1} tok/s"),
    }
}

/// [`speed_text`], or for a speed that was observed there, the speed as seen.
fn seen_text(compute: bool, speed: f64, basis: Basis, p: &Policy) -> String {
    let s = speed_text(compute, speed, p);
    match basis {
        Basis::Observed => format!("{} (seen there)", s.trim_start_matches("est. ")),
        _ => s,
    }
}

/// For a speed on a GPU that rests on the bandwidth the member measured of it: ` (bandwidth
/// measured there: N GB/s)`; else nothing.
fn measured_text(n: &Node, device: &str, basis: Basis) -> String {
    match (basis, n.gpu_measured) {
        (Basis::Measured, Some(g)) if device != "cpu" => format!(" (bandwidth measured there: {g:.0} GB/s)"),
        _ => String::new(),
    }
}

/// Where a model computes on a member, for a reader: `its CPU`, `its GPU (cuda)`.
pub(crate) fn device_text(device: &str) -> String {
    match device {
        "cpu" => "its CPU".to_string(),
        "mixed" => "a CPU and a GPU".to_string(),
        g => format!("its GPU ({g})"),
    }
}

fn link_text(l: &Link) -> String {
    let rate = match l.bps {
        Some(b) if b >= 125_000_000 => format!("{:.1} Gb/s", b as f64 * 8.0 / 1e9),
        Some(b) => format!("{:.0} Mb/s", b as f64 * 8.0 / 1e6),
        None => "unmeasured".into(),
    };
    let rtt = if l.rtt_us < 1000 {
        format!("{:.1} ms", l.rtt_us as f64 / 1e3)
    } else {
        format!("{:.0} ms", l.rtt_us as f64 / 1e3)
    };
    format!("a {rate} link ({rtt}{})", if l.reverse { ", reverse" } else { "" })
}

/// The whole model on member `i`.
fn single(m: &Model, nodes: &[Node], i: usize, horizon: f64, p: &Policy) -> Opt {
    let n = &nodes[i];
    // (What it takes there: the member's own figure for it when it has one.)
    let need = n.need.unwrap_or(m.need);
    let (est, device, est_basis) = speed_on(m, n, need, p);
    // What was seen of this very model there is better than any estimate.
    let observed = n.observed;
    // (Not for a node of the tests that is given its speed: [`TEST_SPEEDS`].)
    #[cfg(test)]
    let observed = observed.filter(|_| test_speed(&n.id).is_none());
    let (speed, basis) = match observed.filter(|_| !m.compute && n.split_with.is_none()) {
        Some(o) => (o, Basis::Observed),
        None => (est, est_basis),
    };
    // (`dev`: where this model computes there, which on a machine with a GPU may be the CPU;
    // `label`: the machine's backend, as the list always named it.)
    let dev = device;
    let label = match (n.gpu, m.cpu_only) {
        (Some(k), false) => k.as_str(),
        _ => "cpu",
    };
    let has = n.files.is_some();
    // (What it cannot unload now leaves no room: it would refuse the load.)
    let full = !n.loaded && !n.loading && need > 0 && n.full_for(need);
    let never = !n.loaded && need > 0 && (n.budget.is_some_and(|b| need > b) || full);
    let fetch = if has || n.loaded { 0 } else { m.files.saturating_sub(n.partial) };
    let short_disk = fetch > 0 && n.disk_free.is_some_and(|d| fetch > d);
    let missing = !has && !n.loaded && !m.fetchable;
    let evict = match n.room() {
        Some(r) if !n.loaded && need > r => need - r,
        _ => 0,
    };
    let blocked = evict > n.evictable && n.budget.is_some();
    let no_room = evict > 0;
    let (how, mut why) = if n.loaded {
        (How::Loaded, "it is loaded there".to_string())
    } else if n.loading {
        (How::Loading, "it is being loaded there".to_string())
    } else if has && full {
        (
            How::Load,
            format!("the files are there, but its memory is held by what it cannot unload now ({label})"),
        )
    } else if has && never {
        (
            How::Load,
            format!("the files are there, but it takes more than its memory ({label})"),
        )
    } else if has && no_room {
        (
            How::Load,
            format!("the files are there; idle models are unloaded to make room ({label})"),
        )
    } else if has {
        (How::Load, format!("the files are there and it fits ({label})"))
    } else if missing {
        (How::Missing, "its files are not there".to_string())
    } else if never {
        (
            How::Download,
            "it would be downloaded there, and takes more than its memory".to_string(),
        )
    } else if short_disk {
        (
            How::Download,
            "it would be downloaded there, and its disk has too little room".to_string(),
        )
    } else {
        (How::Download, format!("it would be downloaded there first ({label})"))
    };
    let feasible = n.usable && (n.hosts || n.loaded) && !never && !missing && !short_disk;
    // (Idle models are unloaded least recently used first: those used lately go last, and
    // cost what their users then wait to have them back.)
    let hot = evict.saturating_sub(n.evictable.saturating_sub(n.recent)).min(n.recent);
    // (On a discrete GPU, the same for its memory: what its idle models give back there.)
    let hot = match n.vram_free {
        Some(f) if device != "cpu" && !n.unified && !n.loaded && !n.loading => {
            let short = need.saturating_add(p.vram_spare).saturating_sub(f);
            hot.max(short.saturating_sub(n.vram_idle.saturating_sub(n.vram_recent)).min(n.vram_recent))
        }
        _ => hot,
    };
    let ready_s = if n.loaded || n.loading {
        0.0
    } else {
        fetch as f64 / hub_rate(nodes, i, p)
            + need as f64 / p.disk_bps
            + evict as f64 / p.disk_bps
            + if blocked { p.busy_wait_s } else { 0.0 }
            + if hot > 0 { hot as f64 / p.disk_bps + p.recent_evict_s } else { 0.0 }
    };
    if hot > 0 && feasible && !blocked {
        why.push_str(&format!(", {} of it used in the last {}", gb(hot), secs(p.recent_s)));
    }
    // (A machine with a GPU on which the model would decode on the CPU: why, said.)
    if let (Some(k), false, "cpu", false) = (n.gpu, m.cpu_only, device, m.compute) {
        let gpu_mem = n.gpu_mem.or(n.budget).map_or(f64::INFINITY, |b| b as f64 / 1e9);
        let reason = if !advisor::gpu_decodes(k, &m.decode, &m.source, m.arch.as_deref()) {
            Some(format!("{} has no GPU decode plan for this model", k.as_str()))
        } else if !n.loaded && n.gpu_held(need, p) {
            Some("its GPU's memory is held by models in use".to_string())
        } else if !advisor::fits_gpu(k, n.unified, gpu_mem, need as f64 / 1e9) {
            Some("it is larger than its GPU's memory".to_string())
        } else {
            None
        };
        if let Some(r) = reason {
            why.push_str(&format!("; {r}"));
        }
    }
    // (What the member already runs shares its memory bandwidth, or its GPU.)
    let speed = if n.loaded { speed } else { speed / (1 + n.requests) as f64 };
    let cost = if feasible {
        ready_s + horizon / speed.min(m.class.rule().enough).max(1e-9)
    } else {
        f64::INFINITY
    };
    if feasible && how != How::Loaded {
        why.push_str(&format!(
            "; {} on {}{}",
            seen_text(m.compute, speed, basis, p),
            device_text(dev),
            measured_text(n, dev, basis)
        ));
        if how != How::Loading {
            why.push_str(&format!(", ready in {}", secs(ready_s)));
        }
    }
    if !n.usable {
        why = "it does not answer".to_string();
    } else if !n.hosts && !n.loaded && !missing {
        why.push_str("; it does not list the model and takes none on request");
    }
    if n.draining {
        why.push_str("; restarting into a newer version");
    }
    Opt {
        at: i,
        with: None,
        share: 1.0,
        how,
        feasible,
        manual: false,
        never,
        no_room,
        draining: n.draining,
        ready_s,
        speed,
        device: dev,
        basis,
        cost,
        fetch,
        evict,
        link: None,
        why,
    }
}

/// The share of the model a split's front holds: what its memory and the other member's allow,
/// and within that the share at which both halves take the same time per token (`tf`, `tw`:
/// the seconds a token takes on each, were the whole model there). None: the two together
/// cannot hold it.
pub(crate) fn share_of(need: u64, front: Option<u64>, worker: Option<u64>, tf: f64, tw: f64) -> Option<f64> {
    if need == 0 {
        return Some(0.5);
    }
    let need = need as f64;
    let most = front.map_or(1.0, |b| b as f64 / need);
    let least = worker.map_or(0.0, |b| 1.0 - b as f64 / need);
    if least > most {
        return None;
    }
    // A layer at least on each side.
    let (least, most) = (least.max(0.02), most.min(0.98));
    if least > most {
        return None;
    }
    let even = if tf + tw > 0.0 { tw / (tf + tw) } else { 0.5 };
    Some(even.clamp(least, most))
}

/// The model split between `f` (the first layers) and `w` (the last). None when the pair is
/// no placement at all: not the same version, one of them down or draining, files that
/// neither has, or a member of the pair that holds the model whole by itself (which is then
/// the better placement).
fn split(m: &Model, nodes: &[Node], f: usize, w: usize, me: usize, horizon: f64, p: &Policy) -> Option<Opt> {
    let (a, b) = (&nodes[f], &nodes[w]);
    let need = a.need.unwrap_or(m.need);
    if !m.splittable || need == 0 || !a.usable || !b.usable || a.draining || b.draining || a.version != b.version || !a.hosts {
        return None;
    }
    let whole = |n: &Node| n.hosts && n.budget.is_none_or(|x| n.need.unwrap_or(m.need) <= x);
    if whole(a) || whole(b) || a.loaded || b.loaded || a.loading {
        return None;
    }
    // Both halves read the same files: the front's, and the same bytes on the other member.
    let fa = a.files;
    let fb = b.files.or(b.tail_files);
    let manual = match (fa, fb) {
        (Some(x), Some(y)) if x == y => false,
        (Some(_), Some(_)) => return None,
        (None, None) => return None,
        _ if m.fetchable => true,
        _ => return None,
    };
    // (A split decodes plainly: no MTP draft.)
    let plain = Model {
        decode: Decode { mtp: false, ..m.decode },
        ..m.clone()
    };
    let (sf, _, _) = speed_on(&plain, a, need / 2, p);
    let (sw, _, _) = speed_on(&plain, b, need / 2, p);
    let (tf, tw) = (1.0 / sf.max(1e-9), 1.0 / sw.max(1e-9));
    // The front's share of a token's work, and of the bytes held: the same for a model whose
    // layers each run once; GLM-5.4's looped layers weigh once per cycle, at a cut outside
    // its loop.
    let (share, held) = match &m.layer_work {
        Some(c) => work_share(c, need, a.most(), b.most(), tf, tw)?,
        None => {
            let s = share_of(need, a.most(), b.most(), tf, tw)?;
            (s, s)
        }
    };
    let part = |s: f64| (need as f64 * s) as u64;
    // (Each half on what it holds of the model: a GPU that takes its part decodes it there.)
    let (sf, df, bf) = speed_on(&plain, a, part(held), p);
    let (sw, dw, bw) = speed_on(&plain, b, part(1.0 - held), p);
    let (tf, tw) = (1.0 / sf.max(1e-9), 1.0 / sw.max(1e-9));
    let (link, measured) = link_of(nodes, f, w, me, p);
    let hop = link_token_s(&link, m.link_bytes, p);
    let busy = |n: &Node| (1 + n.requests) as f64;
    let speed = 1.0 / (share * tf * busy(a) + (1.0 - share) * tw * busy(b) + hop);
    let evict = |n: &Node, need: u64| match n.room() {
        Some(r) if need > r => need - r,
        _ => 0,
    };
    let (ef, ew) = (evict(a, part(held)), evict(b, part(1.0 - held)));
    let blocked = (ef > a.evictable && a.budget.is_some()) || (ew > b.evictable && b.budget.is_some());
    let fetch = if manual { m.files } else { 0 };
    // (The member that lacks the files fetches them.)
    let fetcher = if fa.is_none() { f } else { w };
    let ready_s = fetch as f64 / hub_rate(nodes, fetcher, p)
        + (part(held).max(part(1.0 - held)) + ef.max(ew)) as f64 / p.disk_bps
        + if blocked { p.busy_wait_s } else { 0.0 };
    let cost = (ready_s + horizon / speed) * p.split_handicap;
    let mut why = format!(
        "the files are there; too large for one member, split with {}: {} here, {} there, over {}; {} ({} + {}), ready in {}",
        b.name,
        gb(part(held)),
        gb(part(1.0 - held)),
        link_text(&link),
        speed_text(m.compute, speed, p),
        df,
        dw,
        secs(ready_s)
    );
    if manual {
        why = format!(
            "after a download on {}: {why}",
            if fa.is_none() { a.name.as_str() } else { b.name.as_str() }
        );
    }
    Some(Opt {
        at: f,
        with: Some(w),
        share,
        how: How::Split,
        feasible: true,
        manual,
        never: false,
        no_room: true,
        draining: false,
        ready_s,
        speed,
        device: if df == dw { df } else { "mixed" },
        basis: bf.max(bw).max(if measured { Basis::Observed } else { Basis::Estimated }),
        cost,
        fetch,
        evict: ef + ew,
        link: Some((hop, link, measured)),
        why,
    })
}

/// Every placement of `m` on `nodes`, best first. `me`: the member that was asked (an index).
///
/// The order, which is the whole rule:
///
/// 1. where it is **loaded** (a split's front included), then where a load of it **runs**: a
///    loaded model is not moved for a request (the member that has it moves it, by itself, to
///    a much faster member that is free: `auto::migrate`), and a load in progress is joined,
///    not started again;
/// 2. the placements that can be done now on members that are not draining, by **cost**
///    (see the module): those within the class's tie of the best are equal, and among equals:
///    a member that has the **files**; one that need **unload** nothing; the **newest
///    oxinfer** (so that an older member is left idle, and updates); for a small model the
///    member asked, then the nearest; **fewer requests**; one member before a split; the
///    **node id** (a split's front: the member asked when it is one of the two, else the
///    lower id);
/// 3. those on a member that is draining;
/// 4. those that need something done by hand first;
/// 5. what cannot be done, for the list to say why.
pub(crate) fn rank(m: &Model, nodes: &[Node], me: usize, purpose: Purpose, p: &Policy) -> Vec<Opt> {
    let horizon = match purpose {
        Purpose::Request => p.horizon_request,
        Purpose::Load => p.horizon_load,
    };
    let mut opts: Vec<Opt> = (0..nodes.len()).map(|i| single(m, nodes, i, horizon, p)).collect();
    // A split's front that has it loaded stands for the pair.
    for o in &mut opts {
        let n = &nodes[o.at];
        if let (true, Some(w)) = (n.loaded || n.loading, n.split_with.as_ref()) {
            o.with = nodes.iter().position(|x| &x.id == w);
            o.why = format!("it is split there, with {}", o.with.map_or(w.as_str(), |w| nodes[w].name.as_str()));
        }
    }
    for f in 0..nodes.len() {
        for w in 0..nodes.len() {
            if f != w
                && let Some(o) = split(m, nodes, f, w, me, horizon, p)
            {
                opts.push(o);
            }
        }
    }
    let rule = m.class.rule();
    let tier = |o: &Opt| -> u8 {
        let n = &nodes[o.at];
        match () {
            _ if !o.feasible => 5,
            _ if n.loaded => 0,
            _ if n.loading => 1,
            _ if o.manual => 4,
            _ if o.draining => 3,
            _ => 2,
        }
    };
    // What tells equals apart: the same on every member, but for a small model's distance
    // from the member asked.
    let key = |o: &Opt| {
        let n = &nodes[o.at];
        (
            o.how == How::Download,
            o.evict > 0,
            std::cmp::Reverse(version_key(&n.version)),
            if rule.near { near(nodes, me, o.at) } else { 0 },
            n.requests + o.with.map_or(0, |w| nodes[w].requests),
            o.with.is_some(),
            // (Of the two ways round a pair: the member asked in front.)
            o.with.is_some() && o.at != me && o.with == Some(me),
            n.id.clone(),
            o.with.map(|w| nodes[w].id.clone()),
        )
    };
    let mut out: Vec<Opt> = Vec::with_capacity(opts.len());
    for t in 0..=5u8 {
        let mut group: Vec<Opt> = Vec::new();
        let mut rest = Vec::new();
        for o in opts {
            if tier(&o) == t {
                group.push(o);
            } else {
                rest.push(o);
            }
        }
        opts = rest;
        // The best cost, those within the tie of it by the key, then the same among the rest.
        while !group.is_empty() {
            let best = group.iter().map(|o| o.cost).fold(f64::INFINITY, f64::min);
            let equal = |o: &Opt| !best.is_finite() || o.cost <= best * (1.0 + rule.tie);
            let pick = group
                .iter()
                .enumerate()
                .filter(|(_, o)| equal(o))
                .min_by(|a, b| key(a.1).cmp(&key(b.1)))
                .map(|(i, _)| i)
                .expect("the best is within its own tie");
            out.push(group.remove(pick));
        }
    }
    out
}

/// The first placement a member would act on by itself: not one that needs a hand.
pub(crate) fn chosen(opts: &[Opt]) -> Option<&Opt> {
    opts.iter().find(|o| o.feasible && !o.manual)
}

fn names(o: &Opt, nodes: &[Node]) -> String {
    match o.with {
        Some(w) => format!("{} + {}", nodes[o.at].name, nodes[w].name),
        None => nodes[o.at].name.clone(),
    }
}

/// The same pair the other way round, or the same member.
fn same_place(a: &Opt, b: &Opt) -> bool {
    (a.at == b.at && a.with == b.with) || (a.with.is_some() && a.with == Some(b.at) && b.with == Some(a.at))
}

/// Where the model would go and why, in one line: the placement chosen with its estimates, and
/// the next one that is another place.
pub(crate) fn line(m: &Model, opts: &[Opt], nodes: &[Node], p: &Policy) -> String {
    let Some(best) = chosen(opts) else {
        return "no member can run it now".to_string();
    };
    let describe = |o: &Opt| -> String {
        let speed = seen_text(m.compute, o.speed, o.basis, p);
        match (o.how, o.link) {
            (How::Loaded, _) if o.with.is_some() => format!("{}: split, loaded", names(o, nodes)),
            (How::Loaded, _) => format!("{}: loaded", names(o, nodes)),
            (How::Loading, _) => format!("{}: being loaded", names(o, nodes)),
            (_, Some((_, l, _))) => format!("{}: {} over {}, {speed}", names(o, nodes), gb(m.need), link_text(&l)),
            _ => {
                let measured = match (o.basis, nodes[o.at].gpu_measured) {
                    (Basis::Measured, Some(g)) if o.device != "cpu" => format!(", measured {g:.0} GB/s"),
                    _ => String::new(),
                };
                let mut s = format!("{} ({}{measured}): {speed}", names(o, nodes), o.device);
                if o.fetch > 0 {
                    s.push_str(&format!(" after a {} download ({})", gb(o.fetch), secs(o.ready_s)));
                } else if o.evict > 0 {
                    s.push_str(", idle models unloaded");
                }
                s
            }
        }
    };
    let mut s = describe(best);
    if let Some(next) = opts.iter().find(|o| o.feasible && !same_place(o, best)) {
        s.push_str(&format!(
            "; alternative {}{}",
            describe(next),
            if next.manual { " (by hand)" } else { "" }
        ));
    }
    s
}

/// A placement as JSON: the members, how, and every estimate.
pub(crate) fn opt_json(m: &Model, o: &Opt, nodes: &[Node], me: usize) -> Value {
    let member = |i: usize| json!({"id": nodes[i].id, "name": nodes[i].name, "self": i == me});
    json!({
        "members": std::iter::once(o.at).chain(o.with).map(member).collect::<Vec<_>>(),
        "how": o.how.as_str(),
        "split": o.with.is_some(),
        "share": (o.share * 1000.0).round() / 1000.0,
        "feasible": o.feasible,
        "by_hand": o.manual,
        "tokens_per_sec": (!m.compute).then_some((o.speed * 10.0).round() / 10.0),
        "relative_speed": m.compute.then_some((o.speed / POLICY.compute_ref * 10.0).round() / 10.0),
        "ready_secs": o.ready_s.round(),
        "cost_secs": o.cost.is_finite().then_some(o.cost.round()),
        "device": o.device,
        "basis": o.basis.as_str(),
        "fetch_bytes": o.fetch,
        "evict_bytes": o.evict,
        "link": o.link.map(|(hop, l, measured)| json!({
            "rtt_us": l.rtt_us,
            "bytes_per_sec": l.bps,
            "reverse": l.reverse,
            "per_token_ms": (hop * 1e6).round() / 1e3,
            "measured": measured,
        })),
        "why": o.why,
    })
}

/// What the model list and `oxinfer cluster place` show of a ranking: the class and what it is
/// bound by, the line, and the placements with their figures.
pub(crate) fn report(m: &Model, opts: &[Opt], nodes: &[Node], me: usize, p: &Policy) -> Value {
    json!({
        "class": m.class.as_str(),
        "compute": m.compute,
        "bound": m.class.rule().bound,
        "line": line(m, opts, nodes, p),
        "need": m.need,
        "token_bytes": (m.decode.token_gb * 1e9) as u64,
        "token_bytes_known": m.decode.known,
        "options": opts.iter().filter(|o| o.feasible).take(8).map(|o| opt_json(m, o, nodes, me)).collect::<Vec<_>>(),
    })
}

// ---- what a member measures of itself -----------------------------------------------------------

/// This machine's CPU kernel rates (GB/s per [`advisor::Format::ALL`] entry), once measured or
/// read from the state directory.
static RATES: Mutex<Option<[f64; 7]>> = Mutex::new(None);
/// Its GPU's memory bandwidth, GB/s, the same way ([`crate::gpu::Backend::measure_bandwidth`]).
static GPU_GBPS: Mutex<Option<f64>> = Mutex::new(None);
static STARTED: AtomicBool = AtomicBool::new(false);

/// What tells one machine's figures from another's: the CPU, its cores and features, the
/// memory (in GB), the threads the kernels use.
fn hardware_key() -> String {
    format!(
        "{}|{}|{}|{}|{}",
        std::env::consts::ARCH,
        std::thread::available_parallelism().map_or(1, |n| n.get()),
        crate::platform::cpu_features().join(","),
        crate::platform::total_memory().unwrap_or(0) >> 30,
        crate::pool::threads()
    )
}

/// What `speed.json` holds of the GPU when its figure is for the device `key`: GB/s, and
/// whether it was measured while requests ran ([`watch_gpu`]).
fn saved_gpu(v: &Value, key: &str) -> Option<(f64, bool)> {
    let g = v.get("gpu")?;
    if g.get("device")?.as_str()? != key {
        return None;
    }
    let gbps = g.get("gbps")?.as_f64().filter(|x| x.is_finite() && *x > 0.0)?;
    Some((gbps, g.get("busy").and_then(Value::as_bool).unwrap_or(false)))
}

/// When and how often the GPU's bandwidth is measured ([`watch_gpu`]).
pub(crate) struct GpuWatch {
    /// How often it is looked whether the process runs on the GPU and runs no request.
    pub look: Duration,
    /// Busy on the GPU all that time, it is measured while requests run ...
    pub busy_after: Duration,
    /// ... at most once in this long (a measurement holds the device's memory for a fraction
    /// of a second: a request that runs then is that much slower) ...
    pub busy_every: Duration,
    /// ... and published once this many were taken: their best, raised by the later ones.
    pub busy_samples: u32,
    /// Measurements that fail (no memory to spare for the buffers) before it gives up.
    pub fails: u32,
}

/// A look every 2 s finds a moment between two requests on a member whose requests do not
/// overlap all the time (a look every 30 s could miss such moments for good); a member that
/// never has one is measured busy after 10 minutes, once a minute, and published after 5
/// measurements spread over 5 minutes (decoding leaves the device's memory idle between its
/// kernels and its tokens: the best of several catches more of such moments than one).
pub(crate) const GPU_WATCH: GpuWatch = GpuWatch {
    look: Duration::from_secs(2),
    busy_after: Duration::from_secs(600),
    busy_every: Duration::from_secs(60),
    busy_samples: 5,
    fails: 10,
};

/// For a run on real machines that cannot wait 10 minutes: `AFTER[,EVERY]` in seconds, in
/// place of [`GpuWatch::busy_after`] and [`GpuWatch::busy_every`] (docs/cluster.md).
pub(crate) const GPU_BUSY_ENV: &str = "OXINFER_CLUSTER_GPU_BUSY";

/// [`GPU_WATCH`], with the times of `env` ([`GPU_BUSY_ENV`]'s value) when it parses.
pub(crate) fn gpu_watch(env: Option<&str>) -> GpuWatch {
    let mut w = GPU_WATCH;
    let secs = |s: &str| s.trim().parse::<u64>().ok().map(Duration::from_secs);
    if let Some(v) = env {
        let (after, every) = v.split_once(',').unwrap_or((v, ""));
        if let Some(a) = secs(after) {
            w.busy_after = a;
        }
        if let Some(e) = secs(every).filter(|e| !e.is_zero()) {
            w.busy_every = e;
        }
    }
    w
}

/// Whether the process runs its models on the GPU it would measure ([`watch_gpu`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OnGpu {
    /// Not started yet (a server starts it with the first model it loads there).
    NotYet,
    Yes,
    /// It runs its models on the CPU, or on another backend: nothing to measure.
    No,
}

/// Measures the GPU's bandwidth once the process runs on it ([`OnGpu`], looked at every
/// [`GpuWatch::look`]), at a moment no request runs (`idle`): that figure is published
/// (`publish(gbps, false)`) and the watch ends. A member busy for [`GpuWatch::busy_after`]
/// without such a moment is measured while its requests run, every [`GpuWatch::busy_every`],
/// and the best is published (`publish(gbps, true)`) from the [`GpuWatch::busy_samples`]th
/// on; it still looks for an idle moment, whose figure replaces it. `busy`: a figure measured
/// so before (kept from an earlier start), which those measured busy now only raise. `sleep`
/// waits.
pub(crate) fn watch_gpu(
    w: &GpuWatch,
    busy: Option<f64>,
    on_gpu: &mut dyn FnMut() -> OnGpu,
    idle: &mut dyn FnMut() -> bool,
    measure: &mut dyn FnMut() -> Option<f64>,
    publish: &mut dyn FnMut(f64, bool),
    sleep: &mut dyn FnMut(Duration),
) {
    let (mut best, mut taken) = (busy, if busy.is_some() { w.busy_samples } else { 0 });
    let (mut fails, mut busy_for, mut since_sample) = (0, Duration::ZERO, w.busy_every);
    loop {
        match on_gpu() {
            OnGpu::No => return,
            OnGpu::NotYet => busy_for = Duration::ZERO,
            OnGpu::Yes if idle() => match measure() {
                Some(g) => return publish(g, false),
                None => fails += 1,
            },
            OnGpu::Yes => {
                // (`busy_for`: since the first look that found it busy.)
                if busy_for >= w.busy_after && since_sample >= w.busy_every {
                    since_sample = Duration::ZERO;
                    match measure() {
                        Some(g) => {
                            taken += 1;
                            let b = best.map_or(g, |b: f64| b.max(g));
                            best = Some(b);
                            if taken >= w.busy_samples {
                                publish(b, true);
                            }
                        }
                        None => fails += 1,
                    }
                }
                busy_for += w.look;
                since_sample += w.look;
            }
        }
        if fails >= w.fails {
            return;
        }
        sleep(w.look);
    }
}

/// Has this machine's CPU rates measured once, off any request's path: read from `dir` when
/// the hardware is the one they were measured on, else timed on a thread of its own a few
/// seconds after the start ([`advisor::calibrate`]: 2 to 3 s, up to 0.9 GB) and written there.
/// The same for the memory bandwidth of the GPU models run on here (`gpu`: its backend and
/// what tells that device from another, None: no GPU), timed on it in a fraction of a second
/// once the process runs on it, while no request runs (`idle`), or while they do when there
/// is no such moment ([`watch_gpu`]). In the tests' fast mode nothing is measured: the
/// figures a test wrote to `speed.json` are taken whatever hardware they name, or a test sets
/// them ([`set_rates`], [`set_gpu_gbps`]).
pub(crate) fn measure_in_background(dir: &std::path::Path, fast: bool, gpu: Option<(GpuKind, String)>, idle: Box<dyn Fn() -> bool + Send>) {
    let file = dir.join("speed.json");
    let saved = std::fs::read(&file).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok());
    let rates = |v: &Value| -> Option<[f64; 7]> {
        let r: Vec<f64> = v.get("cpu_gbps")?.as_array()?.iter().filter_map(Value::as_f64).collect();
        <[f64; 7]>::try_from(r).ok()
    };
    // (Download rates are the network's, not the hardware's: kept whatever the key, in the
    // tests' fast mode too.)
    *lock_of(&SPEED_FILE) = Some(file.clone());
    if let Some(h) = saved.as_ref().and_then(|v| v.get("hub_bps")?.as_array().cloned()) {
        set_hub_rates(h.iter().filter_map(Value::as_f64).collect());
    }
    if fast {
        // (A test's figures, for this process's servers: none written, none taken.)
        if let Some(r) = saved.as_ref().and_then(rates) {
            set_rates(Some(r));
        }
        return;
    }
    if STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    let key = hardware_key();
    let cpu = saved
        .as_ref()
        .filter(|v| v.get("key").and_then(Value::as_str) == Some(key.as_str()))
        .and_then(rates);
    let gpu_saved = gpu.as_ref().and_then(|(_, k)| saved_gpu(saved.as_ref()?, k));
    if let Some(r) = cpu {
        set_rates(Some(r));
    }
    if let Some((g, _)) = gpu_saved {
        set_gpu_gbps(Some(g));
    }
    // (A figure measured busy is published, and an idle moment still looked for.)
    if cpu.is_some() && (gpu.is_none() || gpu_saved.is_some_and(|g| !g.1)) {
        return;
    }
    let _ = std::thread::Builder::new().name("oxinfer-cluster-measure".into()).spawn(move || {
        std::thread::sleep(Duration::from_secs(5));
        let cpu = cpu.or_else(|| {
            // (Not on a machine that has no memory to spare for it.)
            if crate::platform::memory_headroom().is_some_and(|h| h < 2 << 30) {
                return None;
            }
            let r = advisor::calibrate();
            set_rates(Some(r));
            Some(r)
        });
        let write = |g: Option<(f64, bool)>| {
            save_speed(|v| {
                v["key"] = json!(key);
                v["cpu_gbps"] = json!(cpu);
                match (&gpu, g) {
                    (Some((_, device)), Some((g, busy))) => v["gpu"] = json!({"device": device, "gbps": g, "busy": busy}),
                    _ => {
                        v.as_object_mut().map(|o| o.remove("gpu"));
                    }
                }
            });
        };
        write(gpu_saved);
        let Some((kind, _)) = gpu.as_ref().filter(|_| gpu_saved.is_none_or(|g| g.1)) else {
            return;
        };
        let mut on_gpu = || match crate::gpu::active() {
            Some(b) if b.name().starts_with(kind.as_str()) => OnGpu::Yes,
            // (The process runs its models on the CPU, or on another backend.)
            _ if crate::gpu::initialized() => OnGpu::No,
            _ => OnGpu::NotYet,
        };
        let mut measure = || crate::gpu::active().and_then(|b| b.measure_bandwidth());
        let mut publish = |g: f64, busy: bool| {
            set_gpu_gbps(Some(g));
            write(Some((g, busy)));
        };
        watch_gpu(
            &gpu_watch(std::env::var(GPU_BUSY_ENV).ok().as_deref()),
            gpu_saved.map(|g| g.0),
            &mut on_gpu,
            &mut || idle(),
            &mut measure,
            &mut publish,
            &mut std::thread::sleep,
        );
    });
}

/// Sets this process's measured rates (a test's figures; None: not measured).
pub(crate) fn set_rates(r: Option<[f64; 7]>) {
    *RATES.lock().unwrap_or_else(|e| e.into_inner()) = r;
}

/// Sets this process's measured GPU bandwidth (None: not measured).
pub(crate) fn set_gpu_gbps(g: Option<f64>) {
    *GPU_GBPS.lock().unwrap_or_else(|e| e.into_inner()) = g;
}

/// `device.measured_gbps` of a member's state: its GPU's memory bandwidth as it measured it,
/// GB/s (None until it has, and where models run on the CPU).
pub(crate) fn gpu_gbps() -> Option<f64> {
    GPU_GBPS.lock().unwrap_or_else(|e| e.into_inner()).map(f64::round)
}

/// `speed` of a member's state: what it measured of itself (null until it has): its CPU
/// kernels' rates, and the median of its last downloads' rates (`hub_bps`, bytes per second).
pub(crate) fn speed_json() -> Value {
    let rates = *RATES.lock().unwrap_or_else(|e| e.into_inner());
    let hub = hub_bps();
    let mut v = match rates {
        Some(r) => json!({
            "cpu_gbps": r.map(|x| (x * 10.0).round() / 10.0),
            "formats": advisor::Format::ALL.map(|f| f.as_str()),
            "basis": "measured",
        }),
        None if hub.is_some() => json!({}),
        None => return Value::Null,
    };
    if let Some(h) = hub {
        v["hub_bps"] = json!(h.round() as u64);
    }
    v
}

// ---- what its downloads reach -------------------------------------------------------------------

/// Which downloads count as a measure of the hub's rate, and how many are kept.
pub(crate) struct HubRates {
    /// Smaller downloads are not counted: the requests that start a fetch (the file list, a
    /// redirect, a TLS handshake each) would weigh more than the bytes.
    #[cfg(any(feature = "hf", test))]
    pub min_bytes: u64,
    /// The last this many rates are kept (in `speed.json`), and their median published.
    pub keep: usize,
}

/// 64 MiB: at 10 MB/s, 6.7 s of transfer against well under a second of requests; five
/// downloads: the median is that of three in the middle, one odd download does not move it.
pub(crate) const HUB_RATES: HubRates = HubRates {
    #[cfg(any(feature = "hf", test))]
    min_bytes: 64 << 20,
    keep: 5,
};

/// This member's measured download rates, bytes per second, oldest first.
static HUB: Mutex<Vec<f64>> = Mutex::new(Vec::new());
/// Its `speed.json`, once the cluster has started ([`measure_in_background`]).
static SPEED_FILE: Mutex<Option<std::path::PathBuf>> = Mutex::new(None);

fn lock_of<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Changes `speed.json` of the state directory by `f` (what else it holds stays), if the
/// cluster has started.
fn save_speed(f: impl FnOnce(&mut Value)) {
    let Some(file) = lock_of(&SPEED_FILE).clone() else { return };
    let mut v = std::fs::read(&file)
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}));
    f(&mut v);
    let _ = std::fs::write(&file, v.to_string());
}

/// Sets this process's download rates (read from `speed.json`, or a test's), the last
/// [`HubRates::keep`] of them.
pub(crate) fn set_hub_rates(mut r: Vec<f64>) {
    r.retain(|x| x.is_finite() && *x > 0.0);
    let n = r.len().saturating_sub(HUB_RATES.keep);
    r.drain(..n);
    *lock_of(&HUB) = r;
}

/// A download from the hub that fetched `bytes` in `secs` (from its start to its last file
/// whole): counted when it is large enough ([`HubRates::min_bytes`]), kept with the last ones
/// and written to `speed.json`.
#[cfg(any(feature = "hf", test))]
pub(crate) fn note_download(bytes: u64, secs: f64) {
    if bytes < HUB_RATES.min_bytes || !secs.is_finite() || secs <= 0.0 {
        return;
    }
    let kept = {
        let mut h = lock_of(&HUB);
        h.push(bytes as f64 / secs);
        let n = h.len().saturating_sub(HUB_RATES.keep);
        h.drain(..n);
        h.clone()
    };
    save_speed(|v| v["hub_bps"] = json!(kept.iter().map(|x| x.round() as u64).collect::<Vec<_>>()));
}

/// The median of this member's measured download rates, bytes per second (None: none yet).
pub(crate) fn hub_bps() -> Option<f64> {
    median(&lock_of(&HUB))
}

/// Measures one download as it reports its progress, file by file ([`note_download`] at its
/// end): the bytes each file grew by (a resumed part, a file already whole, count nothing),
/// over the time since the meter was made.
#[cfg(any(feature = "hf", test))]
pub(crate) struct DownloadMeter {
    start: std::time::Instant,
    /// Per file: the bytes it had when first seen, and now.
    files: Vec<(String, u64, u64)>,
    done: bool,
}

#[cfg(any(feature = "hf", test))]
impl Default for DownloadMeter {
    fn default() -> Self {
        DownloadMeter {
            start: std::time::Instant::now(),
            files: Vec::new(),
            done: false,
        }
    }
}

#[cfg(any(feature = "hf", test))]
impl DownloadMeter {
    /// `file` has `done` bytes on disk now.
    pub(crate) fn report(&mut self, file: &str, done: u64) {
        match self.files.iter_mut().find(|f| f.0 == file) {
            Some(f) => f.2 = f.2.max(done),
            None => self.files.push((file.to_string(), done, done)),
        }
    }

    /// The bytes fetched so far.
    pub(crate) fn bytes(&self) -> u64 {
        self.files.iter().map(|f| f.2.saturating_sub(f.1)).sum()
    }

    /// The download ended well: its rate is noted (once).
    pub(crate) fn finish(&mut self) {
        if !std::mem::replace(&mut self.done, true) {
            note_download(self.bytes(), self.start.elapsed().as_secs_f64());
        }
    }
}

/// For the cluster's tests, whose members are all on one machine: what a link between two
/// nodes is taken to measure, whichever of the two reports it.
#[cfg(test)]
pub(crate) static TEST_LINKS: Mutex<Vec<(String, String, Link)>> = Mutex::new(Vec::new());

/// For the cluster's tests, whose members are all the same machine: how many times as fast
/// as its hardware says a node is taken to run any model (the last figure given for a node),
/// whatever it measured of itself and whatever speed the model was seen to reach there. The
/// nodes of `tests.rs` all have one (1.0 unless a test says otherwise): a tiny model that
/// reaches thousands of tokens a second on an idle machine was seen at 3 on a busy one, and
/// a member that had it loaded then lost the next request to one that would load it and was
/// "expected" to be faster.
#[cfg(test)]
pub(crate) static TEST_SPEEDS: Mutex<Vec<(String, f64)>> = Mutex::new(Vec::new());

#[cfg(test)]
fn test_speed(id: &str) -> Option<f64> {
    TEST_SPEEDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .rev()
        .find(|(x, _)| x == id)
        .map(|s| s.1)
}

#[cfg(test)]
pub(crate) fn test_link(a: &str, b: &str) -> Option<Link> {
    TEST_LINKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|(x, y, _)| (x == a && y == b) || (x == b && y == a))
        .map(|l| l.2)
}

#[cfg(test)]
#[path = "place_tests.rs"]
mod tests;
