//! API keys ([`super::ServerOptions::keys_dir`], `oxinfer keys`, docs/server.md "API keys"): keys
//! made while the server runs, each an *admin* key (everything the server's own
//! [`super::ServerOptions::api_key`] allows) or a *user* key (inference on the models that are
//! already downloaded, and nothing else).
//!
//! A key is `oxk-` and 43 characters (256 random bits, base64url). It is shown once, when it is
//! made: the store keeps its SHA-256 only, with a name, the role, when it was made, when it was
//! last used (to the minute, written to disk every few minutes) and when it was revoked. The
//! store is `keys.json` in a directory private to the user (mode 0700, the file 0600), written
//! through a temporary file renamed into place.
//!
//! | Endpoint | |
//! |---|---|
//! | `GET /v1/keys` | the keys (never a key itself, nor its hash: `id` is the hash's first 12 digits) |
//! | `POST /v1/keys` | `{"name", "role"}` (`user`, the default, or `admin`): makes a key and returns it, once |
//! | `POST /v1/keys/revoke` | `{"key"}`: a name or an id (or the beginning of one); also `DELETE /v1/keys/{id}` |
//!
//! All three are an admin's (a loopback listener, the server's own key or an admin key), by the
//! management API's rules ([`super::Api::manage`]), and never served over a cluster link.
//!
//! In a cluster the members tell one another their records ([`Keys::gossip_for`],
//! [`Keys::merge`]), so that a key works on every member. The records form a set that only
//! grows, each with a revocation that is only ever set: merging two copies is their union, a
//! record revoked in either being revoked in the result. Nothing is decided by a clock or a
//! counter, so two members that make keys at once both keep theirs, and a member that was away
//! when a key was revoked cannot bring it back: its copy says "not revoked", the others' say
//! "revoked", and revoked wins.

use super::{Api, ApiError, ApiRequest, ApiResponse, ApiResult, Output, now};
use anyhow::{Context, Result, bail};
use purecrypto::hash::{Digest, Sha256};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// What every stored key starts with.
pub const PREFIX: &str = "oxk-";

/// A use within this many seconds of the last one noted does not move `last_used`.
const USED_STEP: u64 = 60;
/// How long a `last_used` that changed may wait for its write to disk.
const USED_FLUSH: Duration = Duration::from_secs(300);
/// The longest name.
const MAX_NAME: usize = 64;
/// The code of a 403 that says a user key may not do this.
pub(crate) const FORBIDDEN: &str = "forbidden_for_user_key";
/// The code of a 404 that says the model is not one a user key can use.
pub(crate) const NOT_AVAILABLE: &str = "model_not_available";

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// What a key may do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Role {
    /// Everything: inference, the models, the cluster, the keys.
    Admin,
    /// Inference on the models that are already downloaded.
    User,
}

impl Role {
    pub fn parse(s: &str) -> Option<Role> {
        match s {
            "admin" => Some(Role::Admin),
            "user" => Some(Role::User),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Role::Admin => "admin",
            Role::User => "user",
        }
    }
}

/// Who a request comes from, as far as its rights go ([`Api::access`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Access {
    /// A loopback listener, the server's own key, an admin key, or a member of the cluster.
    Admin,
    /// A user key (or a request another server forwarded for one).
    User,
    /// No key, on a non-loopback listener of a server that has none: inference and reads.
    Anonymous,
}

#[derive(Clone, Debug, PartialEq)]
struct Record {
    hash: [u8; 32],
    name: String,
    role: Role,
    /// Seconds since the epoch.
    created: u64,
    /// 0: never.
    last_used: u64,
    revoked: Option<u64>,
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 || !s.is_ascii() {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

impl Record {
    fn id(&self) -> String {
        hex(&self.hash[..6])
    }

    /// As the endpoints show it: no hash.
    fn public(&self) -> Value {
        json!({
            "id": self.id(),
            "name": self.name,
            "role": self.role.as_str(),
            "created": self.created,
            "last_used": (self.last_used > 0).then_some(self.last_used),
            "revoked": self.revoked,
        })
    }

    /// As the file and the other members have it.
    fn stored(&self) -> Value {
        json!({
            "id": self.id(),
            "hash": hex(&self.hash),
            "name": self.name,
            "role": self.role.as_str(),
            "created": self.created,
            "last_used": self.last_used,
            "revoked": self.revoked,
        })
    }

    fn parse(v: &Value) -> Option<Record> {
        Some(Record {
            hash: unhex32(v.get("hash")?.as_str()?)?,
            name: clean_name(v.get("name").and_then(Value::as_str).unwrap_or_default()),
            role: Role::parse(v.get("role")?.as_str()?)?,
            created: v.get("created").and_then(Value::as_u64).unwrap_or(0),
            last_used: v.get("last_used").and_then(Value::as_u64).unwrap_or(0),
            revoked: v.get("revoked").and_then(Value::as_u64),
        })
    }

    /// Takes in another copy of the same key; true when this one changed in what the members
    /// must agree on (`.0`) or in its last use alone (`.1`). Every rule gives the same result
    /// whichever copy is merged into which: revoked once revoked (the earlier time), the last
    /// use the later one, and for the fields no operation changes (a copy that differs there
    /// was edited by hand) the narrower role, the earlier creation, the lesser name.
    fn merge(&mut self, o: &Record) -> (bool, bool) {
        let before = self.clone();
        self.revoked = match (self.revoked, o.revoked) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        self.role = self.role.max(o.role);
        self.created = self.created.min(o.created);
        if o.name < self.name {
            self.name = o.name.clone();
        }
        let used = o.last_used > self.last_used;
        if used {
            self.last_used = o.last_used;
        }
        let mut same_but_used = before.clone();
        same_but_used.last_used = self.last_used;
        (*self != same_but_used, used)
    }
}

/// A name as it is kept: trimmed, without control characters, at most [`MAX_NAME`] characters.
fn clean_name(s: &str) -> String {
    s.trim().chars().filter(|c| !c.is_control()).take(MAX_NAME).collect()
}

struct State {
    /// By hash.
    keys: BTreeMap<[u8; 32], Record>,
    /// A `last_used` changed since the last write.
    stale: Option<Instant>,
    /// What each member last said its records hash to ([`Keys::merge`]).
    theirs: HashMap<String, String>,
}

impl State {
    /// A digest of what the members must agree on and of the last uses.
    fn digest(&self) -> String {
        let mut h = Sha256::new();
        for r in self.keys.values() {
            h.update(r.stored().to_string().as_bytes());
            h.update(b"\n");
        }
        hex(&h.finalize()[..16])
    }
}

/// The server's stored keys.
pub(crate) struct Keys {
    /// The store's directory (None: kept in memory only).
    dir: Option<PathBuf>,
    st: Mutex<State>,
}

/// [`super::ServerOptions::keys_dir`]'s default: `keys` beside the prompt cache's default
/// directory (`~/.cache/oxinfer/keys`).
pub fn default_dir() -> PathBuf {
    let pc = crate::snapshot::default_dir();
    pc.parent().map_or_else(|| pc.join("keys"), |p| p.join("keys"))
}

fn store_file(dir: &Path) -> PathBuf {
    dir.join("keys.json")
}

/// A new key: [`PREFIX`] and 32 random bytes of the operating system's generator, base64url.
fn generate() -> String {
    use purecrypto::rng::{OsRng, RngCore};
    let mut b = [0u8; 32];
    OsRng.fill_bytes(&mut b);
    let text: String = crate::b64::encode(&b)
        .chars()
        .filter(|c| *c != '=')
        .map(|c| match c {
            '+' => '-',
            '/' => '_',
            c => c,
        })
        .collect();
    format!("{PREFIX}{text}")
}

fn hash_of(key: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(&Sha256::digest(key.as_bytes())[..32]);
    out
}

/// Whether two byte strings are equal, in a time that does not depend on where they differ.
pub(crate) fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

impl Keys {
    /// The store of `dir`, read when it is there. A store that cannot be read is an error: a
    /// server that started without its keys would open what they close.
    pub fn open(dir: Option<PathBuf>) -> Result<Keys> {
        let mut keys = BTreeMap::new();
        if let Some(d) = &dir {
            let path = store_file(d);
            match std::fs::read_to_string(&path) {
                Ok(text) => {
                    let ctx = || format!("API keys {}", path.display());
                    let v: Value = serde_json::from_str(&text).with_context(ctx)?;
                    let list = v
                        .get("keys")
                        .and_then(Value::as_array)
                        .with_context(|| format!("{}: no \"keys\"", ctx()))?;
                    for (n, k) in list.iter().enumerate() {
                        let Some(r) = Record::parse(k) else {
                            bail!("{}: entry {n} is not a key record (hash, role)", ctx());
                        };
                        keys.insert(r.hash, r);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e).with_context(|| format!("API keys {}", path.display())),
            }
        }
        Ok(Keys {
            dir,
            st: Mutex::new(State {
                keys,
                stale: None,
                theirs: HashMap::new(),
            }),
        })
    }

    /// Whether the store holds a record, revoked ones included: from the first key on, a
    /// non-loopback listener takes no request without one (and revoking the last key does not
    /// open it again).
    pub fn any(&self) -> bool {
        !lock(&self.st).keys.is_empty()
    }

    /// The role of `given` when it is a key of the store that is not revoked. Every record is
    /// compared, each in constant time; the use is noted (to the minute).
    pub fn check(&self, given: &str) -> Option<Role> {
        if !given.starts_with(PREFIX) {
            return None;
        }
        let h = hash_of(given);
        let mut st = lock(&self.st);
        let mut found = None;
        for r in st.keys.values() {
            if same(&r.hash, &h) {
                found = Some(r.hash);
            }
        }
        let r = st.keys.get_mut(&found?)?;
        if r.revoked.is_some() {
            return None;
        }
        let role = r.role;
        let t = now();
        if t >= r.last_used + USED_STEP {
            r.last_used = t;
            st.stale.get_or_insert_with(Instant::now);
        }
        Some(role)
    }

    fn save(&self, st: &mut State) -> Result<()> {
        st.stale = None;
        let Some(dir) = &self.dir else { return Ok(()) };
        let v = json!({
            "version": 1,
            "keys": st.keys.values().map(Record::stored).collect::<Vec<_>>(),
        });
        crate::snapshot::private_dir(dir)?;
        let path = store_file(dir);
        let tmp = dir.join(format!("keys.json.{}.tmp", std::process::id()));
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create(true).truncate(true);
        #[cfg(any(unix, target_os = "fullrust"))]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        let mut f = o.open(&tmp).with_context(|| format!("write {}", tmp.display()))?;
        // (A temporary file left by a process that died has the mode it was made with, which
        // `mode` above does not change.)
        #[cfg(any(unix, target_os = "fullrust"))]
        {
            use std::os::unix::fs::PermissionsExt;
            f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        std::io::Write::write_all(&mut f, serde_json::to_string_pretty(&v)?.as_bytes())?;
        f.sync_all().ok();
        drop(f);
        std::fs::rename(&tmp, &path).with_context(|| format!("write {}", path.display()))?;
        Ok(())
    }

    /// Writes the last uses noted since the last write, once they have waited long enough (or
    /// `now`: at once).
    pub fn flush(&self, now: bool) {
        let mut st = lock(&self.st);
        if st.stale.is_some_and(|t| now || t.elapsed() >= USED_FLUSH)
            && let Err(e) = self.save(&mut st)
        {
            eprintln!("[WARNING: API keys: {e:#}]");
        }
    }

    /// Makes a key: the key itself (never kept) and its record.
    pub fn add(&self, name: Option<&str>, role: Role) -> ApiResult<(String, Value)> {
        let key = generate();
        let hash = hash_of(&key);
        let mut st = lock(&self.st);
        let first = st.keys.is_empty();
        let name = match name.map(clean_name) {
            Some(n) if !n.is_empty() => n,
            Some(_) => return Err(ApiError::bad("name: empty").param("name")),
            None => format!("key-{}", hex(&hash[..6])),
        };
        if name.starts_with(PREFIX) {
            return Err(ApiError::bad(format!("name: must not look like a key ({PREFIX}...)")).param("name"));
        }
        if st.keys.values().any(|r| r.revoked.is_none() && r.name == name) {
            return Err(
                ApiError::new(409, format!("a key named {name:?} exists (revoke it, or pick another name)"))
                    .param("name")
                    .code("key_exists"),
            );
        }
        let r = Record {
            hash,
            name,
            role,
            created: now(),
            last_used: 0,
            revoked: None,
        };
        let mut shown = r.public();
        st.keys.insert(hash, r);
        if let Err(e) = self.save(&mut st) {
            st.keys.remove(&hash);
            return Err(ApiError::new(500, format!("the key was not made: {e:#}")));
        }
        shown["first"] = json!(first);
        Ok((key, shown))
    }

    /// Revokes the key `which` names: an id, a name, or the beginning of an id (at least 4
    /// digits). Revoking a revoked key changes nothing and says so.
    pub fn revoke(&self, which: &str) -> ApiResult<Value> {
        let which = which.trim();
        // (Someone pasted the key itself.)
        let by_key = which.starts_with(PREFIX).then(|| hash_of(which));
        let mut st = lock(&self.st);
        let pick = |keep: &dyn Fn(&Record) -> bool| -> Vec<[u8; 32]> { st.keys.values().filter(|r| keep(r)).map(|r| r.hash).collect() };
        let mut found = pick(&|r| by_key.is_some_and(|h| same(&h, &r.hash)) || r.id() == which);
        if found.is_empty() {
            found = pick(&|r| r.revoked.is_none() && r.name == which);
        }
        if found.is_empty() {
            found = pick(&|r| r.name == which);
        }
        if found.is_empty() && which.len() >= 4 {
            found = pick(&|r| r.id().starts_with(which));
        }
        let hash = match found.as_slice() {
            [] => return Err(ApiError::new(404, format!("no key {which:?} (a name or an id of GET /v1/keys)")).code("key_not_found")),
            [h] => *h,
            many => {
                let ids: Vec<String> = many.iter().map(|h| hex(&h[..6])).collect();
                return Err(ApiError::new(
                    409,
                    format!("{which:?} names {} keys: give the id ({})", many.len(), ids.join(", ")),
                )
                .code("key_ambiguous"));
            }
        };
        let r = st.keys.get_mut(&hash).expect("found above");
        let was = r.revoked;
        if was.is_none() {
            r.revoked = Some(now());
        }
        let mut shown = r.public();
        shown["already"] = json!(was.is_some());
        if was.is_none()
            && let Err(e) = self.save(&mut st)
        {
            // Revoked for this run all the same: only the file lacks it.
            return Err(ApiError::new(
                500,
                format!("the key is revoked until this server restarts, but the store could not be written: {e:#}"),
            ));
        }
        Ok(shown)
    }

    /// The keys, oldest first.
    pub fn list(&self) -> Value {
        let st = lock(&self.st);
        let mut all: Vec<&Record> = st.keys.values().collect();
        all.sort_by_key(|r| (r.created, r.hash));
        json!({
            "object": "list",
            "data": all.iter().map(|r| r.public()).collect::<Vec<_>>(),
            "stored": self.dir.as_ref().map(|d| store_file(d).display().to_string()),
        })
    }

    /// What this server tells member `to` of its keys: a digest of its records, and the records
    /// themselves unless the member last said it has the same.
    pub fn gossip_for(&self, to: &str) -> Value {
        let st = lock(&self.st);
        let digest = st.digest();
        let mut v = json!({ "digest": digest });
        if st.theirs.get(to) != Some(&digest) {
            v["records"] = json!(st.keys.values().map(Record::stored).collect::<Vec<_>>());
        }
        v
    }

    /// Takes in what member `from` said of its keys ([`Keys::gossip_for`]).
    pub fn merge(&self, from: &str, v: &Value) {
        let mut st = lock(&self.st);
        if let Some(d) = v.get("digest").and_then(Value::as_str) {
            st.theirs.insert(from.to_string(), d.to_string());
        }
        let (mut changed, mut used) = (false, false);
        for r in v.get("records").and_then(Value::as_array).into_iter().flatten() {
            let Some(r) = Record::parse(r) else { continue };
            match st.keys.get_mut(&r.hash) {
                Some(mine) => {
                    let (c, u) = mine.merge(&r);
                    changed |= c;
                    used |= u;
                }
                None => {
                    st.keys.insert(r.hash, r);
                    changed = true;
                }
            }
        }
        if changed {
            if let Err(e) = self.save(&mut st) {
                eprintln!("[WARNING: API keys: {e:#}]");
            }
        } else if used {
            st.stale.get_or_insert_with(Instant::now);
        }
    }
}

impl Drop for Keys {
    fn drop(&mut self) {
        self.flush(true);
    }
}

fn json_ok(v: Value) -> ApiResult<Output> {
    Ok(Output::Full(ApiResponse::json(200, &v)))
}

/// The error of a user key on an endpoint that is not its own.
pub(crate) fn forbidden(what: &str) -> ApiError {
    ApiError::new(
        403,
        format!("{what}: not allowed with a user key (it runs inference on the models that are downloaded; an admin key does the rest)"),
    )
    .code(FORBIDDEN)
}

/// The error of a user key on a model it cannot use.
pub(crate) fn not_available(model: &str, why: &str) -> ApiError {
    ApiError::new(
        404,
        format!("the model {model:?} is not available to this key: {why} (a user key uses the models that are already downloaded; an admin key downloads them)"),
    )
    .param("model")
    .code(NOT_AVAILABLE)
}

/// Runs `f` with this thread's model loads served from the disk alone
/// ([`crate::hf::cache_only`]); without the `hf` feature nothing is ever fetched.
pub(crate) fn no_fetch<T>(f: impl FnOnce() -> T) -> T {
    #[cfg(feature = "hf")]
    {
        crate::hf::cache_only(f)
    }
    #[cfg(not(feature = "hf"))]
    f()
}

/// Whether this thread is inside [`no_fetch`] (for a thread it starts to enter it too).
pub(crate) fn no_fetch_now() -> bool {
    #[cfg(feature = "hf")]
    {
        crate::hf::is_cache_only()
    }
    #[cfg(not(feature = "hf"))]
    false
}

/// [`no_fetch`] when `on`.
pub(crate) fn no_fetch_if<T>(on: bool, f: impl FnOnce() -> T) -> T {
    if on { no_fetch(f) } else { f() }
}

/// Whether an error is a load that [`no_fetch`] stopped from reaching the hub.
pub(crate) fn stopped_fetch(e: &ApiError) -> bool {
    #[cfg(feature = "hf")]
    {
        e.message.contains(crate::hf::CACHE_ONLY_WHY)
    }
    #[cfg(not(feature = "hf"))]
    {
        let _ = e;
        false
    }
}

/// The `/v1/keys` endpoints (None: another endpoint's path).
pub(crate) fn route(api: &Api, req: &ApiRequest, path: &str) -> Option<ApiResult<Output>> {
    let rest = match path {
        "/v1/keys" => "",
        p => p.strip_prefix("/v1/keys/")?,
    };
    let get = req.method.eq_ignore_ascii_case("GET");
    let post = req.method.eq_ignore_ascii_case("POST");
    let delete = req.method.eq_ignore_ascii_case("DELETE");
    // An admin on this server: its operator, not another member of its cluster (whose keys
    // come with the gossip), and not a reader of an open listener.
    let admin = |write: bool| -> ApiResult<()> {
        if req.cluster.is_some() {
            return Err(ApiError::new(403, "not over a cluster link"));
        }
        api.manage(req, write)?;
        if !api.admin() {
            return Err(ApiError::new(
                403,
                "the keys are an admin's: a loopback listener, the server's --api-key or an admin key",
            )
            .code("read_only"));
        }
        Ok(())
    };
    let body = || -> ApiResult<Value> {
        if req.body.is_empty() {
            return Ok(json!({}));
        }
        super::json_body(req)
    };
    // A change is told to the members of the cluster at once, not at their next poll (a
    // revoked key is good on a member until that member hears of it).
    let tell = || {
        if api.peers.any() {
            let peers = api.peers.clone();
            let _ = std::thread::Builder::new()
                .name("oxinfer-keys".into())
                .spawn(move || peers.refresh());
        }
    };
    let revoke = |which: &str| -> ApiResult<Output> {
        let r = api.keys.revoke(which)?;
        tell();
        if api.opts.log && r["already"] != true {
            eprintln!(
                "[keys: revoked {} ({})]",
                r["name"].as_str().unwrap_or("?"),
                r["id"].as_str().unwrap_or("?")
            );
        }
        json_ok(r)
    };
    Some((|| match rest {
        "" if get => {
            admin(false)?;
            let mut v = api.keys.list();
            v["network_needs_key"] = json!(api.keys.any() || api.opts.api_key.is_some());
            json_ok(v)
        }
        "" if post => {
            admin(true)?;
            let b = body()?;
            let role = match b.get("role") {
                None | Some(Value::Null) => Role::User,
                Some(v) => v
                    .as_str()
                    .and_then(Role::parse)
                    .ok_or_else(|| ApiError::bad("role: \"user\" or \"admin\"").param("role"))?,
            };
            let name = match b.get("name") {
                None | Some(Value::Null) => None,
                Some(v) => Some(v.as_str().ok_or_else(|| ApiError::bad("name: a string").param("name"))?),
            };
            let (key, mut r) = api.keys.add(name, role)?;
            tell();
            if api.opts.log {
                eprintln!(
                    "[keys: made the {} key {} ({})]",
                    role.as_str(),
                    r["name"].as_str().unwrap_or("?"),
                    r["id"].as_str().unwrap_or("?")
                );
            }
            // The first key closes a non-loopback listener to requests without one.
            let first = r["first"] == true && api.opts.api_key.is_none();
            r["first"] = json!(first);
            r["loopback"] = json!(api.loopback);
            r["key"] = json!(key);
            json_ok(r)
        }
        "revoke" if post => {
            admin(true)?;
            let b = body()?;
            let which = ["key", "id", "name"]
                .iter()
                .find_map(|k| b.get(*k).and_then(Value::as_str))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| ApiError::bad("key: the name or the id of the key to revoke").param("key"))?;
            revoke(which)
        }
        id if delete && !id.is_empty() && !id.contains('/') => {
            admin(true)?;
            revoke(id)
        }
        "" | "revoke" => Err(ApiError::new(405, format!("{} is not allowed on {path}", req.method))),
        _ => Err(ApiError::new(404, format!("unknown endpoint {}", req.path))),
    })())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A directory of one test, removed when the test ends.
    pub(crate) struct TempDir(pub PathBuf);

    impl TempDir {
        pub fn new(tag: &str) -> TempDir {
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("oxinfer-keys-test-{}-{tag}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            TempDir(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn id_of(v: &Value) -> String {
        v["id"].as_str().unwrap().to_string()
    }

    #[test]
    fn keys_are_made_checked_and_revoked() {
        let k = Keys::open(None).unwrap();
        assert!(!k.any());
        let (a, ra) = k.add(Some("alice"), Role::User).unwrap();
        let (b, rb) = k.add(None, Role::Admin).unwrap();
        assert!(a.starts_with(PREFIX) && a.len() == PREFIX.len() + 43, "{a}");
        assert!(
            a[PREFIX.len()..].chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'),
            "{a}"
        );
        assert_ne!(a, b);
        assert_eq!((ra["first"].clone(), rb["first"].clone()), (json!(true), json!(false)));
        assert_eq!(rb["name"], json!(format!("key-{}", id_of(&rb))));
        assert_eq!(k.check(&a), Some(Role::User));
        assert_eq!(k.check(&b), Some(Role::Admin));
        // Not a key, a key nobody made, a key one character off.
        assert_eq!(k.check("secret"), None);
        assert_eq!(k.check(&generate()), None);
        let mut off = a.clone().into_bytes();
        let last = off.len() - 1;
        off[last] = if off[last] == b'A' { b'B' } else { b'A' };
        assert_eq!(k.check(std::str::from_utf8(&off).unwrap()), None);
        // The list shows neither a key nor its hash.
        let list = k.list();
        let text = list.to_string();
        assert!(!text.contains(&a) && !text.contains(&hex(&hash_of(&a))), "{text}");
        assert_eq!(list["data"].as_array().unwrap().len(), 2);
        assert!(list["data"][0]["last_used"].as_u64().is_some(), "{list}");
        // A name taken, a name that looks like a key, an empty name.
        assert_eq!(k.add(Some("alice"), Role::User).unwrap_err().status, 409);
        assert_eq!(k.add(Some("oxk-me"), Role::User).unwrap_err().status, 400);
        assert_eq!(k.add(Some("  "), Role::User).unwrap_err().status, 400);
        // Revoked by name, by id, by the beginning of the id; twice is once.
        let r = k.revoke("alice").unwrap();
        assert!(r["revoked"].as_u64().is_some() && r["already"] == false, "{r}");
        assert_eq!(k.check(&a), None);
        assert_eq!(k.revoke(&id_of(&ra)).unwrap()["already"], json!(true));
        assert_eq!(k.revoke(&id_of(&rb)[..6]).unwrap()["already"], json!(false));
        assert_eq!(k.check(&b), None);
        assert_eq!(k.revoke("nobody").unwrap_err().status, 404);
        // The name of a revoked key is free again; the store still counts as having keys.
        let (a2, _) = k.add(Some("alice"), Role::User).unwrap();
        assert_eq!(k.check(&a2), Some(Role::User));
        assert_eq!(k.revoke(&a2).unwrap()["already"], json!(false));
        assert!(k.any());
    }

    #[test]
    fn the_store_is_private_and_holds_no_key() {
        let tmp = TempDir::new("store");
        let dir = tmp.0.join("keys");
        let k = Keys::open(Some(dir.clone())).unwrap();
        // Nothing is written before the first key.
        assert!(!dir.exists());
        let (a, ra) = k.add(Some("alice"), Role::User).unwrap();
        let (b, _) = k.add(Some("bob"), Role::Admin).unwrap();
        k.revoke("bob").unwrap();
        let file = store_file(&dir);
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(
            !text.contains(&a) && !text.contains(&b) && !text.contains(&a[PREFIX.len()..]),
            "{text}"
        );
        assert!(text.contains(&hex(&hash_of(&a))), "{text}");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&file), 0o600);
            assert_eq!(mode(&dir), 0o700);
            // A file that was made readable by others is private again at the next write, and
            // no temporary file is left.
            std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).unwrap();
            k.add(Some("carol"), Role::User).unwrap();
            assert_eq!(mode(&file), 0o600);
            let left: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name()).collect();
            assert_eq!(left.len(), 1, "{left:?}");
        }
        // The last use waits for its write; a flush, or the server's end, writes it.
        assert_eq!(k.check(&a), Some(Role::User));
        let used = |text: &str| {
            let v: Value = serde_json::from_str(text).unwrap();
            let r = v["keys"].as_array().unwrap().iter().find(|r| r["id"] == ra["id"]).unwrap().clone();
            r["last_used"].as_u64().unwrap()
        };
        assert_eq!(used(&std::fs::read_to_string(&file).unwrap()), 0);
        k.flush(false);
        assert_eq!(used(&std::fs::read_to_string(&file).unwrap()), 0);
        drop(k);
        assert!(used(&std::fs::read_to_string(&file).unwrap()) > 0);
        // Read again: the keys work as before, the revoked one does not.
        let k = Keys::open(Some(dir.clone())).unwrap();
        assert_eq!(k.check(&a), Some(Role::User));
        assert_eq!(k.check(&b), None);
        assert_eq!(k.list()["data"].as_array().unwrap().len(), 3);
        drop(k);
        // A store that cannot be read stops the server instead of opening it.
        std::fs::write(&file, "{").unwrap();
        assert!(Keys::open(Some(dir.clone())).is_err());
        std::fs::write(&file, r#"{"version": 1, "keys": [{"name": "x"}]}"#).unwrap();
        assert!(Keys::open(Some(dir)).is_err());
    }

    /// One round of gossip from member `a` to member `b` and back (each with its name).
    fn round(a: (&Keys, &str), b: (&Keys, &str)) {
        b.0.merge(a.1, &a.0.gossip_for(b.1));
        a.0.merge(b.1, &b.0.gossip_for(a.1));
    }

    #[test]
    fn copies_merge_to_their_union_and_revoked_wins() {
        let (a, b, c) = (Keys::open(None).unwrap(), Keys::open(None).unwrap(), Keys::open(None).unwrap());
        let (na, nb, nc) = ((&a, "a"), (&b, "b"), (&c, "c"));
        // Two members make keys at once: both survive, on both.
        let (ka, _) = a.add(Some("from-a"), Role::User).unwrap();
        let (kb, _) = b.add(Some("from-b"), Role::Admin).unwrap();
        round(na, nb);
        for k in [&a, &b] {
            assert_eq!(k.check(&ka), Some(Role::User));
            assert_eq!(k.check(&kb), Some(Role::Admin));
        }
        // (The uses just noted travel too: the later one is kept.)
        round(na, nb);
        round(na, nb);
        assert_eq!(a.list()["data"], b.list()["data"]);
        // In step: the records are not sent again, only the digest.
        assert!(a.gossip_for("b").get("records").is_none());
        assert!(b.gossip_for("a").get("records").is_none());
        // A member that was away keeps the copy it had: c has both keys, then misses the
        // revocation of one.
        round(na, nc);
        assert_eq!(c.check(&ka), Some(Role::User));
        a.revoke("from-a").unwrap();
        round(na, nb);
        assert_eq!(b.check(&ka), None);
        // It comes back and talks to b first, with its old copy: the key stays revoked on b,
        // and is revoked on c.
        round(nc, nb);
        assert_eq!((a.check(&ka), b.check(&ka), c.check(&ka)), (None, None, None));
        round(nc, na);
        assert_eq!(a.check(&ka), None);
        assert_eq!(a.list()["data"], c.list()["data"]);
        assert_eq!(b.list()["data"], c.list()["data"]);
        // The same in the other order: merging is the same whichever copy goes into which.
        let (x, y) = (Keys::open(None).unwrap(), Keys::open(None).unwrap());
        let (kx, _) = x.add(Some("k"), Role::User).unwrap();
        y.merge("x", &x.gossip_for("y"));
        x.revoke("k").unwrap();
        x.merge("y", &y.gossip_for("x"));
        assert_eq!(x.check(&kx), None);
        y.merge("x", &x.gossip_for("y"));
        assert_eq!(y.check(&kx), None);
        // The hash never leaves a member in what clients are shown, and no key ever leaves it.
        let g = a.gossip_for("nobody").to_string();
        assert!(!g.contains(&ka) && !g.contains(&kb), "{g}");
        // What is not a record is passed over.
        a.merge(
            "b",
            &json!({"digest": "x", "records": [{"hash": "zz", "role": "admin"}, 7, {"hash": hex(&[1u8; 32]), "role": "root"}]}),
        );
        assert_eq!(a.list()["data"].as_array().unwrap().len(), 2);
    }
}
