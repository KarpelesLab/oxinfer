//! The `/v1/fhe` endpoints: inference over fully homomorphic encryption (docs/fhe.md).
//! Experimental, off unless the server is started with `--fhe`.
//!
//! The server holds evaluation keys (which cannot decrypt) and computes on ciphertexts; it never
//! holds a secret key. What is here: the discovery document, the store of evaluation keys
//! (content-addressed objects uploaded in chunks, under the server's state directory, files
//! private to the server's user), and inference jobs on the prototype models of
//! [`crate::fhe::model`]. Admin keys only. Nothing of a request's body is logged.

use super::{Api, ApiError, ApiRequest, ApiResponse, ApiResult, Output};
use crate::fhe::circuit::{Encrypted, Engine};
use crate::fhe::model::{IDS, Model, hex};
use crate::fhe::{Context, EvalKeys, Evaluator, KeyPlan, PROTOCOL, Params, Security, wire};
use anyhow::{Context as _, Result, bail, ensure};
use purecrypto::hash::{Digest, Sha256};
use purecrypto::rng::{OsRng, RngCore};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// The largest chunk of a key object in one request (the request body limit, if lower).
const CHUNK: usize = 8 << 20;
/// The objects of one key set.
const MAX_OBJECTS: usize = 512;
/// The bytes of one key set, and of the whole store.
const SET_QUOTA: u64 = 4 << 30;
const STORE_QUOTA: u64 = 16 << 30;
/// The key sets kept.
const MAX_SETS: usize = 16;
/// The jobs kept (finished ones included) and those waiting or running.
const MAX_JOBS: usize = 32;
const MAX_PENDING: usize = 4;
/// The longest a request waits for a job to end (`GET /v1/fhe/jobs/ID?wait=SECONDS`).
const MAX_WAIT: f64 = 25.0;

/// The default directory of the FHE state: `fhe` beside the prompt cache's default directory
/// (`~/.cache/oxinfer/fhe`).
pub fn default_dir() -> PathBuf {
    let pc = crate::snapshot::default_dir();
    pc.parent().map_or_else(|| pc.join("fhe"), |p| p.join("fhe"))
}

/// A model offered with a parameter set.
struct Offer {
    model: Arc<Model>,
    ctx: Arc<Context>,
    plan: KeyPlan,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Status {
    Queued,
    Running,
    Done,
    Failed,
}

impl Status {
    fn as_str(self) -> &'static str {
        match self {
            Status::Queued => "queued",
            Status::Running => "running",
            Status::Done => "done",
            Status::Failed => "failed",
        }
    }
}

struct Job {
    model: String,
    parameter_set: String,
    key: String,
    created: u64,
    status: Status,
    seconds: f64,
    stages: Vec<(String, f64)>,
    error: Option<String>,
    output: Option<Arc<Vec<u8>>>,
}

#[derive(Default)]
struct Inner {
    offers: Option<Arc<Vec<Offer>>>,
    jobs: HashMap<String, Job>,
    order: VecDeque<String>,
    /// The key set loaded last (they are large to read and to keep).
    loaded: Option<(String, Arc<EvalKeys>)>,
}

/// The FHE endpoints' state.
pub(crate) struct State {
    dir: PathBuf,
    insecure: bool,
    inner: Mutex<Inner>,
    /// One job computes at a time.
    runner: Mutex<()>,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn json_ok(v: Value) -> ApiResult<Output> {
    Ok(Output::Full(ApiResponse::json(200, &v)))
}

fn not_found(what: &str) -> ApiError {
    ApiError::new(404, format!("{what} does not exist")).code("fhe_not_found")
}

/// A name the store uses as a file or directory name: lowercase hexadecimal after a fixed prefix.
fn is_id(s: &str, prefix: &str) -> bool {
    s.strip_prefix(prefix).is_some_and(is_hex)
}

fn is_hex(s: &str) -> bool {
    !s.is_empty() && s.len() <= 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn new_id(prefix: &str) -> String {
    let mut b = [0u8; 8];
    OsRng.fill_bytes(&mut b);
    format!("{prefix}{}", hex(&b))
}

/// A file private to the server's user, replacing what was there.
fn write_private(path: &Path, bytes: &[u8], append: bool) -> Result<()> {
    let mut o = std::fs::OpenOptions::new();
    o.create(true);
    if append {
        o.append(true);
    } else {
        o.write(true).truncate(true);
    }
    #[cfg(any(unix, target_os = "fullrust"))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    let mut f = o.open(path).with_context(|| format!("write {}", path.display()))?;
    f.write_all(bytes).with_context(|| format!("write {}", path.display()))?;
    Ok(())
}

fn sha256_file(path: &Path) -> Result<[u8; 32]> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize())
}

fn file_len(path: &Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

impl State {
    pub(crate) fn new(dir: PathBuf, insecure: bool) -> Self {
        Self {
            dir,
            insecure,
            inner: Default::default(),
            runner: Mutex::new(()),
        }
    }

    /// The models offered, each with the parameter set it claims 128 bits with, and with the
    /// insecure test set when the server was started with it (built on first use).
    fn offers(&self) -> ApiResult<Arc<Vec<Offer>>> {
        if let Some(o) = &lock(&self.inner).offers {
            return Ok(o.clone());
        }
        let mut offers = Vec::new();
        let mut ctxs: HashMap<String, Arc<Context>> = HashMap::new();
        for id in IDS {
            let model = Arc::new(Model::build(id).expect("a built-in model"));
            let mut sets = vec![model.default_params()];
            if self.insecure {
                sets.push(crate::fhe::params::SETS[0].name);
            }
            for set in sets {
                let ctx = ctxs
                    .entry(set.to_string())
                    .or_insert_with(|| Context::new(Params::named(set).expect("a built-in parameter set")))
                    .clone();
                let plan = model.key_plan(ctx.slots()).map_err(ApiError::internal)?;
                offers.push(Offer {
                    model: model.clone(),
                    ctx,
                    plan,
                });
            }
        }
        let offers = Arc::new(offers);
        lock(&self.inner).offers = Some(offers.clone());
        Ok(offers)
    }

    fn keys_dir(&self) -> PathBuf {
        self.dir.join("keys")
    }

    fn set_dir(&self, id: &str) -> PathBuf {
        self.keys_dir().join(id)
    }

    fn read_meta(&self, id: &str) -> ApiResult<Value> {
        if !is_id(id, "fk_") {
            return Err(not_found("the key set"));
        }
        let text = std::fs::read_to_string(self.set_dir(id).join("meta.json")).map_err(|_| not_found("the key set"))?;
        serde_json::from_str(&text).map_err(|e| ApiError::new(500, format!("the key set's record is unreadable: {e}")))
    }

    /// A key set's record with what has arrived of each object.
    fn set_json(&self, id: &str) -> ApiResult<Value> {
        let mut meta = self.read_meta(id)?;
        let dir = self.set_dir(id);
        let mut complete = true;
        for o in meta["objects"].as_array_mut().into_iter().flatten() {
            let sha = o["sha256"].as_str().unwrap_or_default().to_string();
            let done = dir.join(format!("{sha}.bin")).exists();
            o["received"] = json!(if done {
                o["size"].as_u64().unwrap_or(0)
            } else {
                file_len(&dir.join(format!("{sha}.part")))
            });
            o["complete"] = json!(done);
            complete &= done;
        }
        meta["complete"] = json!(complete);
        Ok(meta)
    }

    fn set_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = std::fs::read_dir(self.keys_dir())
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| is_id(n, "fk_"))
            .collect();
        ids.sort();
        ids
    }

    /// The bytes the store has promised to hold: the declared sizes of every set.
    fn promised(&self) -> u64 {
        self.set_ids()
            .iter()
            .filter_map(|id| self.read_meta(id).ok())
            .map(|m| m["bytes"].as_u64().unwrap_or(0))
            .sum()
    }
}

/// The parameter set's description for the discovery document.
fn params_json(ctx: &Context) -> Value {
    let p = &ctx.params;
    let strings = |v: &[u64]| v.iter().map(u64::to_string).collect::<Vec<_>>();
    json!({
        "id": p.name,
        "sha256": hex(ctx.id()),
        "scheme": "ckks-rns",
        "n": p.n(),
        "slots": ctx.slots(),
        "q": strings(&p.q),
        "p": strings(&p.p),
        "digit_size": p.alpha,
        "max_level": p.max_level(),
        "scale_bits": p.scale_bits,
        "log2_qp": (p.log_qp() * 10.0).round() / 10.0,
        "secret": "uniform ternary",
        "error": format!("centered binomial, eta = {}", crate::fhe::rng::ERROR_ETA),
        "security": p.security.as_str(),
        "insecure": p.security == Security::Insecure,
    })
}

fn discovery(api: &Api, st: &State) -> ApiResult<Value> {
    let offers = st.offers()?;
    let mut sets: BTreeMap<String, Value> = BTreeMap::new();
    let mut models = Vec::new();
    for o in offers.iter() {
        let ctx = &o.ctx;
        sets.entry(ctx.params.name.clone()).or_insert_with(|| params_json(ctx));
        let level = o.model.depth();
        let rotations: Vec<Value> = o
            .plan
            .rotations
            .iter()
            .map(|(&r, &l)| json!({ "rotation": r, "galois_element": ctx.galois_element(r), "max_level": l, "bytes": wire::switch_key_bytes(ctx, l) }))
            .collect();
        let key_bytes: usize = o
            .plan
            .relin
            .iter()
            .chain(o.plan.rotations.values())
            .map(|&l| wire::switch_key_bytes(ctx, l))
            .sum();
        let mut circuit = o.model.describe();
        circuit["input"]["scale"] = json!(ctx.scale_at(level));
        circuit["input"]["bytes_each"] = json!(wire::ciphertext_bytes(ctx, level, true));
        circuit["output"]["bytes"] = json!(wire::ciphertext_bytes(ctx, 0, false));
        models.push(json!({
            "id": o.model.id,
            "parameter_set": ctx.params.name,
            "mode": "non-interactive",
            "circuit": circuit,
            "evaluation_keys": {
                "relinearisation": o.plan.relin.map(|l| json!({ "max_level": l, "bytes": wire::switch_key_bytes(ctx, l) })),
                "rotations": rotations,
                "bytes": key_bytes,
            },
        }));
    }
    Ok(json!({
        "protocol": PROTOCOL,
        "experimental": "research code, unaudited: not for data that needs protection",
        "wire_format": wire::VERSION,
        "modes": ["non-interactive"],
        "parameter_sets": sets.into_values().collect::<Vec<_>>(),
        "models": models,
        "limits": {
            "chunk_bytes": CHUNK.min(api.opts.max_body),
            "request_bytes": api.opts.max_body,
            "key_set_bytes": SET_QUOTA,
            "key_store_bytes": STORE_QUOTA,
            "key_sets": MAX_SETS,
            "objects_per_key_set": MAX_OBJECTS,
            "jobs_pending": MAX_PENDING,
            "wait_seconds": MAX_WAIT,
        },
    }))
}

/// `POST /v1/fhe/keys`: a new key set, from the list of its objects.
fn create_set(api: &Api, st: &State, req: &ApiRequest, owner: &str) -> ApiResult<Value> {
    let body = super::json_body(req)?;
    let set = body["parameter_set"]
        .as_str()
        .ok_or_else(|| ApiError::bad("parameter_set is required").param("parameter_set"))?;
    let offers = st.offers()?;
    let ctx = offers
        .iter()
        .find(|o| o.ctx.params.name == set)
        .map(|o| o.ctx.clone())
        .ok_or_else(|| ApiError::new(404, format!("the parameter set {set:?} is not offered")).code("fhe_not_found"))?;
    let objects = body["objects"]
        .as_array()
        .ok_or_else(|| ApiError::bad("objects is required").param("objects"))?;
    if objects.is_empty() || objects.len() > MAX_OBJECTS {
        return Err(ApiError::bad(format!("a key set has 1 to {MAX_OBJECTS} objects")).param("objects"));
    }
    let largest = wire::switch_key_bytes(&ctx, ctx.max_level()) as u64;
    let mut seen = std::collections::BTreeSet::new();
    let mut list = Vec::new();
    let mut bytes = 0u64;
    for o in objects {
        let sha = o["sha256"].as_str().unwrap_or_default();
        let size = o["size"].as_u64().unwrap_or(0);
        if sha.len() != 64 || !is_hex(sha) {
            return Err(ApiError::bad("an object's sha256 is 64 lowercase hexadecimal digits").param("objects"));
        }
        if size == 0 || size > largest {
            return Err(ApiError::new(
                413,
                format!("an object of {size} bytes: a switching key of this parameter set has at most {largest}"),
            )
            .code("fhe_too_large"));
        }
        if !seen.insert(sha.to_string()) {
            return Err(ApiError::bad("an object is listed twice").param("objects"));
        }
        bytes += size;
        list.push(json!({ "sha256": sha, "size": size }));
    }
    if bytes > SET_QUOTA {
        return Err(ApiError::new(413, format!("a key set of {bytes} bytes is over the limit of {SET_QUOTA}")).code("fhe_quota"));
    }
    // (One at a time: the quota is read and the directory made under the lock.)
    let guard = lock(&st.inner);
    if st.set_ids().len() >= MAX_SETS || st.promised() + bytes > STORE_QUOTA {
        return Err(ApiError::new(507, "the key store is full: delete a key set (DELETE /v1/fhe/keys/ID)").code("fhe_quota"));
    }
    let id = new_id("fk_");
    let dir = st.set_dir(&id);
    crate::snapshot::private_dir(&st.dir).map_err(ApiError::internal)?;
    crate::snapshot::private_dir(&st.keys_dir()).map_err(ApiError::internal)?;
    crate::snapshot::private_dir(&dir).map_err(ApiError::internal)?;
    let meta = json!({
        "id": id, "parameter_set": set, "owner": owner, "created": super::now(), "bytes": bytes, "objects": list,
    });
    write_private(&dir.join("meta.json"), meta.to_string().as_bytes(), false).map_err(ApiError::internal)?;
    drop(guard);
    if api.opts.log {
        eprintln!("[fhe: key set {id} for {set}: {} objects, {bytes} bytes]", list.len());
    }
    let mut v = st.set_json(&id)?;
    v["chunk_bytes"] = json!(CHUNK.min(api.opts.max_body));
    Ok(v)
}

/// `POST /v1/fhe/keys/ID/objects/SHA256?offset=N`: the next bytes of an object.
fn put_chunk(st: &State, req: &ApiRequest, id: &str, sha: &str) -> ApiResult<Value> {
    let meta = st.read_meta(id)?;
    let size = meta["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|o| o["sha256"] == sha)
        .and_then(|o| o["size"].as_u64())
        .ok_or_else(|| not_found("the object"))?;
    let dir = st.set_dir(id);
    let (part, done) = (dir.join(format!("{sha}.part")), dir.join(format!("{sha}.bin")));
    // (Chunks of one server are written one at a time.)
    let guard = lock(&st.inner);
    if done.exists() {
        return Ok(json!({ "sha256": sha, "size": size, "received": size, "complete": true }));
    }
    let have = file_len(&part);
    let offset: u64 = req
        .query_param("offset")
        .ok_or_else(|| ApiError::bad("offset is required").param("offset"))?
        .parse()
        .map_err(|_| ApiError::bad("offset is a number of bytes").param("offset"))?;
    if offset != have {
        return Err(
            ApiError::new(409, format!("the object has {have} bytes: send the chunk at offset {have}"))
                .code("fhe_offset")
                .param("offset"),
        );
    }
    if req.body.is_empty() || req.body.len() > CHUNK || have + req.body.len() as u64 > size {
        return Err(
            ApiError::new(413, format!("a chunk has 1 to {CHUNK} bytes and does not pass the object's {size}")).code("fhe_too_large"),
        );
    }
    write_private(&part, &req.body, true).map_err(ApiError::internal)?;
    let have = have + req.body.len() as u64;
    if have < size {
        return Ok(json!({ "sha256": sha, "size": size, "received": have, "complete": false }));
    }
    // Complete: it must be what its name says, and a switching key of this parameter set.
    let refuse = |why: String| {
        let _ = std::fs::remove_file(&part);
        ApiError::new(422, format!("the object was refused and must be sent again: {why}")).code("fhe_bad_object")
    };
    let hash = sha256_file(&part).map_err(ApiError::internal)?;
    if hex(&hash) != sha {
        return Err(refuse("its SHA-256 is not its name".into()));
    }
    let offers = st.offers_locked(&guard)?;
    let set = meta["parameter_set"].as_str().unwrap_or_default();
    let ctx = offers
        .iter()
        .find(|o| o.ctx.params.name == set)
        .map(|o| o.ctx.clone())
        .ok_or_else(|| not_found("the parameter set"))?;
    let mut head = [0u8; 24];
    std::fs::File::open(&part)
        .and_then(|mut f| f.read_exact(&mut head))
        .map_err(|e| refuse(e.to_string()))?;
    let (level, _) = wire::peek_switch_key(&head).map_err(|e| refuse(e.to_string()))?;
    if head[8..16] != ctx.id()[..8] || level > ctx.max_level() || wire::switch_key_bytes(&ctx, level) as u64 != size {
        return Err(refuse(
            "not a switching key of this parameter set, or not of the length its level gives".into(),
        ));
    }
    std::fs::rename(&part, &done).map_err(|e| ApiError::internal(e.into()))?;
    Ok(json!({ "sha256": sha, "size": size, "received": size, "complete": true }))
}

impl State {
    /// [`State::offers`] for a caller that holds the lock (the offers were built by an earlier
    /// request: a key set cannot exist without them).
    fn offers_locked(&self, guard: &std::sync::MutexGuard<'_, Inner>) -> ApiResult<Arc<Vec<Offer>>> {
        guard
            .offers
            .clone()
            .ok_or_else(|| ApiError::new(409, "ask GET /v1/fhe first").code("fhe_not_ready"))
    }

    /// The evaluation keys of a set, read from its files (or the set read last).
    fn load_keys(&self, id: &str, ctx: &Context) -> Result<Arc<EvalKeys>> {
        if let Some((have, keys)) = &lock(&self.inner).loaded
            && have == id
        {
            return Ok(keys.clone());
        }
        let meta = self.read_meta(id).map_err(|e| anyhow::anyhow!(e.message))?;
        let mut keys = EvalKeys::default();
        for o in meta["objects"].as_array().into_iter().flatten() {
            let sha = o["sha256"].as_str().unwrap_or_default();
            let bytes =
                std::fs::read(self.set_dir(id).join(format!("{sha}.bin"))).with_context(|| format!("the object {sha} is not complete"))?;
            keys.insert(wire::read_switch_key(ctx, &bytes).with_context(|| format!("the object {sha}"))?);
        }
        let keys = Arc::new(keys);
        lock(&self.inner).loaded = Some((id.to_string(), keys.clone()));
        Ok(keys)
    }
}

/// What a plan needs that the keys do not have.
fn missing_keys(ctx: &Context, plan: &KeyPlan, keys: &EvalKeys) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(l) = plan.relin
        && keys.relin.as_ref().is_none_or(|k| k.max_level < l)
    {
        out.push(format!("relinearisation at level {l}"));
    }
    for (&r, &l) in &plan.rotations {
        if keys.galois.get(&(ctx.galois_element(r) as u32)).is_none_or(|k| k.max_level < l) {
            out.push(format!("rotation {r} at level {l}"));
        }
    }
    out
}

/// A job's output (the container of its ciphertext) and the seconds of each stage.
type JobResult = (Vec<u8>, Vec<(String, f64)>);

/// One job, on its own thread.
fn run_job(st: &State, offer: &Offer, key: &str, body: &[u8]) -> Result<JobResult> {
    let ctx = &offer.ctx;
    let parts = wire::read_container(body)?;
    ensure!(
        parts.len() == offer.model.inputs(),
        "{} takes {} ciphertexts, the request has {}",
        offer.model.id,
        offer.model.inputs(),
        parts.len()
    );
    let inputs = parts.iter().map(|p| wire::read_ciphertext(ctx, p)).collect::<Result<Vec<_>>>()?;
    let keys = st.load_keys(key, ctx)?;
    let missing = missing_keys(ctx, &offer.plan, &keys);
    if !missing.is_empty() {
        bail!("the key set lacks: {}", missing.join(", "));
    }
    let mut engine = Encrypted::new(Evaluator::new(ctx.clone(), keys));
    for i in &inputs {
        engine.check_input(i)?;
    }
    let out = offer.model.run(&mut engine, &inputs)?;
    engine.finish();
    ensure!(engine.level(&out) == 0, "the circuit ended at level {}", out.level);
    Ok((wire::write_container(&[wire::write_ciphertext(ctx, &out)]), engine.timings))
}

/// `POST /v1/fhe/jobs?model=M&key=ID[&parameter_set=S]`: the body is the container of the input
/// ciphertexts. The job is checked, queued, and computed in the background.
fn create_job(api: &Arc<Api>, st: &State, req: &ApiRequest) -> ApiResult<Value> {
    let param = |k: &'static str| req.query_param(k).filter(|v| !v.is_empty());
    let model = param("model").ok_or_else(|| ApiError::bad("model is required").param("model"))?;
    let key = param("key").ok_or_else(|| ApiError::bad("key is required").param("key"))?;
    let offers = st.offers()?;
    let meta = st.set_json(&key)?;
    let set = param("parameter_set").unwrap_or_else(|| meta["parameter_set"].as_str().unwrap_or_default().to_string());
    let index = offers
        .iter()
        .position(|o| o.model.id == model && o.ctx.params.name == set)
        .ok_or_else(|| {
            ApiError::new(404, format!("the model {model:?} is not offered with the parameter set {set:?}")).code("fhe_not_found")
        })?;
    if meta["parameter_set"] != set.as_str() {
        return Err(ApiError::new(409, "the key set is of another parameter set").code("fhe_key_mismatch"));
    }
    if meta["complete"] != true {
        return Err(ApiError::new(409, "the key set is not complete: upload its objects first").code("fhe_key_incomplete"));
    }
    // The cheap checks now, so that a malformed request is answered at once: the container, the
    // count and the size of each ciphertext.
    let offer = &offers[index];
    let parts = wire::read_container(&req.body).map_err(|e| ApiError::bad(format!("{e:#}")).code("fhe_bad_object"))?;
    let want = wire::ciphertext_bytes(&offer.ctx, offer.model.depth(), true);
    let full = wire::ciphertext_bytes(&offer.ctx, offer.model.depth(), false);
    if parts.len() != offer.model.inputs() || parts.iter().any(|p| p.len() != want && p.len() != full) {
        return Err(ApiError::bad(format!(
            "{model} takes {} ciphertexts at level {} ({want} bytes each in the seeded form)",
            offer.model.inputs(),
            offer.model.depth()
        ))
        .code("fhe_bad_object"));
    }
    let id = new_id("fj_");
    {
        let mut inner = lock(&st.inner);
        let pending = inner
            .jobs
            .values()
            .filter(|j| matches!(j.status, Status::Queued | Status::Running))
            .count();
        if pending >= MAX_PENDING {
            return Err(ApiError::new(503, format!("{pending} jobs are waiting or running: try again later")).code("fhe_busy"));
        }
        // Room for it: the oldest finished job goes.
        while inner.order.len() >= MAX_JOBS {
            let Some(pos) = inner
                .order
                .iter()
                .position(|j| inner.jobs.get(j).is_none_or(|j| matches!(j.status, Status::Done | Status::Failed)))
            else {
                break;
            };
            let old = inner.order.remove(pos).unwrap();
            inner.jobs.remove(&old);
        }
        inner.order.push_back(id.clone());
        inner.jobs.insert(
            id.clone(),
            Job {
                model: model.clone(),
                parameter_set: set.clone(),
                key: key.clone(),
                created: super::now(),
                status: Status::Queued,
                seconds: 0.0,
                stages: Vec::new(),
                error: None,
                output: None,
            },
        );
    }
    let (api2, id2, body) = (api.clone(), id.clone(), req.body.clone());
    let log = api.opts.log;
    let spawned = std::thread::Builder::new().name("oxinfer-fhe".into()).spawn(move || {
        let Some(st) = &api2.fhe else { return };
        let _one = lock(&st.runner);
        let set_status = |f: &dyn Fn(&mut Job)| {
            if let Some(j) = lock(&st.inner).jobs.get_mut(&id2) {
                f(j);
            }
        };
        // (Deleted while it waited.)
        if !lock(&st.inner).jobs.contains_key(&id2) {
            return;
        }
        set_status(&|j| j.status = Status::Running);
        let t = std::time::Instant::now();
        let offer = &offers[index];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_job(st, offer, &key, &body)))
            .unwrap_or_else(|_| Err(anyhow::anyhow!("the computation panicked")));
        let seconds = t.elapsed().as_secs_f64();
        if log {
            let what = if result.is_ok() { "done" } else { "failed" };
            eprintln!("[fhe: job {id2} ({}) {what} in {seconds:.2}s]", offer.model.id);
        }
        match result {
            Ok((out, stages)) => set_status(&|j| {
                j.status = Status::Done;
                j.seconds = seconds;
                j.stages = stages.clone();
                j.output = Some(Arc::new(out.clone()));
            }),
            Err(e) => set_status(&|j| {
                j.status = Status::Failed;
                j.seconds = seconds;
                j.error = Some(format!("{e:#}"));
            }),
        }
    });
    if spawned.is_err() {
        lock(&st.inner).jobs.remove(&id);
        return Err(ApiError::new(503, "no thread for the job").code("fhe_busy"));
    }
    job_json(st, &id)
}

fn job_json(st: &State, id: &str) -> ApiResult<Value> {
    let inner = lock(&st.inner);
    let j = inner.jobs.get(id).ok_or_else(|| not_found("the job"))?;
    Ok(json!({
        "id": id,
        "object": "fhe.job",
        "status": j.status.as_str(),
        "model": j.model,
        "parameter_set": j.parameter_set,
        "key": j.key,
        "created": j.created,
        "seconds": j.seconds,
        "stages": j.stages.iter().map(|(n, s)| json!({ "name": n, "seconds": s })).collect::<Vec<_>>(),
        "output_bytes": j.output.as_ref().map(|o| o.len()),
        "error": j.error,
    }))
}

/// The FHE endpoints. None: not one of them, or the server was not started with `--fhe`.
pub(crate) fn route(api: &Arc<Api>, req: &ApiRequest, path: &str) -> Option<ApiResult<Output>> {
    let rest = match path {
        "/v1/fhe" => "",
        p => p.strip_prefix("/v1/fhe/")?,
    };
    let st = api.fhe.as_ref()?;
    Some(handle(api, st, req, rest))
}

fn handle(api: &Arc<Api>, st: &State, req: &ApiRequest, rest: &str) -> ApiResult<Output> {
    let get = req.method.eq_ignore_ascii_case("GET");
    let post = req.method.eq_ignore_ascii_case("POST");
    let delete = req.method.eq_ignore_ascii_case("DELETE");
    // An admin of this server, directly: not another member of its cluster, not a request
    // another server passed on, not a page of another origin in a browser.
    if req.cluster.is_some() || req.forwarded.is_some() {
        return Err(ApiError::new(403, "the FHE endpoints are not served over a cluster link"));
    }
    api.manage(req, false)?;
    if let Some(origin) = &req.origin {
        let authority = origin.split_once("://").map_or(origin.as_str(), |(_, a)| a);
        if !req.host.as_deref().is_some_and(|h| h.eq_ignore_ascii_case(authority)) {
            return Err(ApiError::new(403, format!("cross-origin request from {origin} refused")));
        }
    }
    if !api.admin_for(req) {
        return Err(ApiError::new(403, format!("the FHE endpoints are an admin's: {}", api.read_only_why(req))).code("read_only"));
    }
    let owner = match &req.authorization {
        Some(a) => {
            let mut h = Sha256::new();
            h.update(a.as_bytes());
            let d: [u8; 32] = h.finalize();
            hex(&d[..8])
        }
        None => "local".to_string(),
    };
    let parts: Vec<&str> = rest.split('/').collect();
    match parts.as_slice() {
        [""] if get => json_ok(discovery(api, st)?),
        ["keys"] if get => {
            let data: Vec<Value> = st.set_ids().iter().filter_map(|id| st.set_json(id).ok()).collect();
            json_ok(json!({ "object": "list", "data": data }))
        }
        ["keys"] if post => json_ok(create_set(api, st, req, &owner)?),
        ["keys", id] if get => json_ok(st.set_json(id)?),
        ["keys", id] if delete => {
            st.read_meta(id)?;
            let dir = st.set_dir(id);
            let mut inner = lock(&st.inner);
            if inner.loaded.as_ref().is_some_and(|(have, _)| have == id) {
                inner.loaded = None;
            }
            // (Its files by name: the objects of its record, their partial uploads, the record.)
            for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
                let _ = std::fs::remove_file(e.path());
            }
            std::fs::remove_dir(&dir).map_err(|e| ApiError::internal(e.into()))?;
            drop(inner);
            if api.opts.log {
                eprintln!("[fhe: key set {id} deleted]");
            }
            json_ok(json!({ "id": id, "deleted": true }))
        }
        ["keys", id, "objects", sha] if post => json_ok(put_chunk(st, req, id, sha)?),
        ["jobs"] if post => {
            let v = create_job(api, st, req)?;
            Ok(Output::Full(ApiResponse::json(202, &v)))
        }
        ["jobs"] if get => {
            let ids: Vec<String> = lock(&st.inner).order.iter().cloned().collect();
            let data: Vec<Value> = ids.iter().filter_map(|id| job_json(st, id).ok()).collect();
            json_ok(json!({ "object": "list", "data": data }))
        }
        ["jobs", id] if get => {
            // `?wait=SECONDS`: answer when the job has ended, or after that long (at most 25).
            let wait = req
                .query_param("wait")
                .and_then(|w| w.parse::<f64>().ok())
                .unwrap_or(0.0)
                .clamp(0.0, MAX_WAIT);
            let t = std::time::Instant::now();
            loop {
                let j = job_json(st, id)?;
                if matches!(j["status"].as_str(), Some("done" | "failed")) || t.elapsed().as_secs_f64() >= wait {
                    return json_ok(j);
                }
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
        }
        ["jobs", id] if delete => {
            let mut inner = lock(&st.inner);
            inner.jobs.remove(*id).ok_or_else(|| not_found("the job"))?;
            inner.order.retain(|j| j != id);
            json_ok(json!({ "id": id, "deleted": true }))
        }
        ["jobs", id, "output"] if get => {
            let inner = lock(&st.inner);
            let j = inner.jobs.get(*id).ok_or_else(|| not_found("the job"))?;
            match (&j.output, j.status) {
                (Some(out), _) => Ok(Output::Full(ApiResponse {
                    status: 200,
                    content_type: "application/octet-stream".into(),
                    body: out.to_vec(),
                })),
                (None, Status::Failed) => {
                    Err(ApiError::new(409, format!("the job failed: {}", j.error.as_deref().unwrap_or("?"))).code("fhe_job_failed"))
                }
                (None, _) => Err(ApiError::new(409, "the job is not finished").code("fhe_job_pending")),
            }
        }
        [""] | ["keys"] | ["keys", _] | ["keys", _, "objects", _] | ["jobs"] | ["jobs", _] | ["jobs", _, "output"] => {
            Err(ApiError::new(405, format!("{} is not allowed on {}", req.method, req.path)))
        }
        _ => Err(not_found("the endpoint")),
    }
}

/// One request to a server's `/v1/fhe` endpoints, for the `oxinfer fhe` client: the status and
/// the body. `server` as for `oxinfer keys` (`[http://|https://]HOST:PORT[,fingerprint=SHA256]`).
pub fn call(server: &str, api_key: Option<&str>, method: &str, path: &str, body: &[u8]) -> Result<(u16, Vec<u8>)> {
    let target = super::tls_client::Target::parse_spec(server)?;
    let addr = target.addr.as_str();
    let w = super::peer::connect_target(&target, &super::tls_client::Known::default_store())
        .with_context(|| format!("cannot reach the server at {addr}"))?;
    Ok(super::peer::call_with_key(w, method, path, api_key, body, addr)?)
}

#[cfg(test)]
#[path = "fhe_tests.rs"]
mod tests;
