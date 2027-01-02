//! The Hugging Face token an admin gives the server (docs/server.md, "The Hugging Face token"):
//! what its downloads of gated and private repositories are made with, on every member of its
//! cluster.
//!
//! | Endpoint | |
//! |---|---|
//! | `GET /v1/settings/hf-token` | whether a token is set, the last 4 characters, where it comes from, when it was set, the account: never the token |
//! | `PUT /v1/settings/hf-token` | `{"token", "validate"}`: asks the hub whose it is (unless `validate` is false), stores it, tells the cluster |
//! | `DELETE /v1/settings/hf-token` | clears it, on every member |
//!
//! All three are an admin's, by the rules of `/v1/keys` ([`super::keys`]), and never served over
//! a cluster link.
//!
//! The setting is one record: the token (or none: cleared), when it was written (milliseconds,
//! never less than one more than the record it replaces) and a random word of that write. It is
//! `hf-token.json` in the key store's directory ([`super::ServerOptions::keys_dir`]: private to
//! the user, the file 0600, replaced through a temporary file), or in memory only when the keys
//! are.
//!
//! In a cluster the members tell one another which write they have ([`HfToken::gossip_for`]: the
//! time and the word, nothing of the token), and a member that hears of an older one than its
//! own sends its record, over the cluster's authenticated link and nowhere else. The newest
//! write wins everywhere ([`HfToken::merge`]). Clearing is a write like another, so a member
//! that was away when the token was cleared comes back with an older record and takes the
//! cleared one; it does not bring the token back. A member of a release without the setting
//! says nothing of it and is sent nothing.
//!
//! The process's environment goes first (`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`): a member started
//! with one uses its own, whatever is stored ([`crate::hf::env_token`]).
//!
//! The token is in no answer, no log line and no error: the answers have [`hint`], the log has
//! "set" or "cleared" with it.
//!
//! The CivitAI API key ([`CIVITAI`]: docs/server.md, "The CivitAI API key") is a second setting
//! of the same kind, with the same rules: `/v1/settings/civitai-key`, `civitai-key.json`, the
//! environment's `CIVITAI_TOKEN` first. It is what LoRA files named `civitai:MODEL[@VERSION]`
//! are downloaded with when CivitAI gives them to a logged-in account only.

use super::keys::{replace, retrying, stamp};
use super::{Api, ApiError, ApiRequest, ApiResponse, ApiResult, Output};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

/// The longest token taken.
const MAX_TOKEN: usize = 512;
/// A token shorter than this has no [`hint`]: four characters would be too much of it.
const HINT_MIN: usize = 16;

/// What a service said of a credential it was asked about.
// A server without the optional download client can only report NoClient.
#[cfg_attr(not(feature = "hf"), allow(dead_code))]
enum Asked {
    /// It is this account's.
    Account(String),
    /// The service refuses it (the HTTP status).
    Refused(u16),
    /// It could not be asked: why.
    Unknown(String),
    /// This build has no client to ask with.
    #[cfg(not(feature = "hf"))]
    NoClient,
}

#[cfg(feature = "hf")]
fn asked(c: crate::hf::TokenCheck) -> Asked {
    match c {
        crate::hf::TokenCheck::Account(name) => Asked::Account(name),
        crate::hf::TokenCheck::Refused(status) => Asked::Refused(status),
        crate::hf::TokenCheck::Unknown(why) => Asked::Unknown(why),
    }
}

/// One credential the server stores for its downloads and shares with its cluster.
pub(crate) struct Service {
    /// As messages name it: "Hugging Face token".
    name: &'static str,
    /// As the log names it.
    log: &'static str,
    /// Its store file, in the key store's directory.
    file: &'static str,
    /// Its endpoint.
    path: &'static str,
    /// The error code of a credential the service refuses.
    refused: &'static str,
    /// Who is asked whose it is, and the endpoint asked.
    who: &'static str,
    asks: &'static str,
    /// "token" or "key", and where a new one is copied from.
    word: &'static str,
    from: &'static str,
    /// What the `token` of a request's body is, and an example of the body.
    what: &'static str,
    example: &'static str,
    /// Gives it to this process's client, reads the environment's, asks the service.
    install: fn(Option<String>),
    env: fn() -> Option<String>,
    check: fn(&str) -> Asked,
}

/// The Hugging Face token.
pub(crate) static HF: Service = Service {
    name: "Hugging Face token",
    log: "hf token",
    file: "hf-token.json",
    path: "/v1/settings/hf-token",
    refused: "hf_token_refused",
    who: "the hub",
    asks: "whoami",
    word: "token",
    from: "huggingface.co/settings/tokens",
    what: "a Hugging Face access token (hf_..., from huggingface.co/settings/tokens)",
    example: "{\"token\": \"hf_...\"}",
    install: |_t| {
        #[cfg(feature = "hf")]
        crate::hf::set_stored_token(_t);
    },
    env: || {
        #[cfg(feature = "hf")]
        return crate::hf::env_token();
        #[cfg(not(feature = "hf"))]
        None
    },
    check: |_t| {
        #[cfg(feature = "hf")]
        return asked(crate::hf::check_token(_t));
        #[cfg(not(feature = "hf"))]
        Asked::NoClient
    },
};

/// The CivitAI API key.
pub(crate) static CIVITAI: Service = Service {
    name: "CivitAI API key",
    log: "civitai key",
    file: "civitai-key.json",
    path: "/v1/settings/civitai-key",
    refused: "civitai_key_refused",
    who: "CivitAI",
    asks: "/api/v1/me",
    word: "key",
    from: "civitai.com/user/account",
    what: "a CivitAI API key (from civitai.com/user/account)",
    example: "{\"token\": \"...\"}",
    install: |_t| {
        #[cfg(feature = "hf")]
        crate::hf::set_stored_civitai_key(_t);
    },
    env: || {
        #[cfg(feature = "hf")]
        return crate::hf::civitai_env_key();
        #[cfg(not(feature = "hf"))]
        None
    },
    check: |_t| {
        #[cfg(feature = "hf")]
        return asked(crate::hf::check_civitai_key(_t));
        #[cfg(not(feature = "hf"))]
        Asked::NoClient
    },
};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// The last four characters of a token, for an admin to tell which one is set; empty for a
/// short one.
pub(crate) fn hint(token: &str) -> String {
    let n = token.chars().count();
    if n < HINT_MIN {
        return String::new();
    }
    token.chars().skip(n - 4).collect()
}

/// A token as it is kept: trimmed. None when it is empty, too long, or has a character a
/// header cannot carry.
fn clean(token: &str) -> Option<String> {
    let t = token.trim();
    (!t.is_empty() && t.len() <= MAX_TOKEN && t.bytes().all(|b| b.is_ascii_graphic())).then(|| t.to_string())
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or_default()
}

/// Which write a record is: when, and the writer's word. The greater is the newer.
type Stamp = (u64, String);

/// The setting: one write of it.
#[derive(Clone, PartialEq)]
struct Record {
    /// None: cleared.
    token: Option<String>,
    /// Milliseconds since the epoch, and never less than one more than the record it replaced.
    updated_ms: u64,
    /// A random word of the write: two writes of the same millisecond are still ordered, the
    /// same way on every member.
    word: String,
    /// The account the hub named for the token, when it was asked.
    account: Option<String>,
    /// The write was made on this server (else: heard from a member of the cluster). Not told
    /// to the members.
    local: bool,
}

// (Not derived: a record is never printed.)
impl std::fmt::Debug for Record {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Record")
            .field("set", &self.token.is_some())
            .field("updated_ms", &self.updated_ms)
            .finish_non_exhaustive()
    }
}

impl Record {
    fn stamp(&self) -> Stamp {
        (self.updated_ms, self.word.clone())
    }

    /// As the file and the other members have it.
    fn stored(&self) -> Value {
        json!({
            "token": self.token,
            "updated_ms": self.updated_ms,
            "word": self.word,
            "account": self.account,
        })
    }

    fn parse(v: &Value) -> Option<Record> {
        let token = match v.get("token") {
            None | Some(Value::Null) => None,
            Some(t) => Some(clean(t.as_str()?)?),
        };
        Some(Record {
            token,
            updated_ms: v.get("updated_ms")?.as_u64().filter(|t| *t > 0)?,
            word: v
                .get("word")?
                .as_str()?
                .chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .take(32)
                .collect(),
            account: v
                .get("account")
                .and_then(Value::as_str)
                .map(|a| a.chars().filter(|c| !c.is_control()).take(96).collect()),
            local: v.get("origin").and_then(Value::as_str) != Some("cluster"),
        })
    }
}

fn stamp_json(s: &Stamp) -> Value {
    json!([s.0, s.1])
}

fn parse_stamp(v: &Value) -> Option<Stamp> {
    Some((v.get(0)?.as_u64()?, v.get(1)?.as_str()?.to_string()))
}

struct State {
    rec: Option<Record>,
    /// Which write each member last said it has ([`HfToken::merge`]).
    theirs: HashMap<String, Stamp>,
    /// The store file as this process last read or wrote it (its time and size).
    seen: Option<(std::time::SystemTime, u64)>,
}

impl State {
    fn stamp(&self) -> Stamp {
        self.rec.as_ref().map(Record::stamp).unwrap_or_default()
    }
}

/// One credential of the server ([`Service`]): its Hugging Face token, its CivitAI API key.
pub(crate) struct HfToken {
    svc: &'static Service,
    /// The store's directory (None: kept in memory only).
    dir: Option<PathBuf>,
    st: Mutex<State>,
    log: bool,
    /// The token is given to this process's hub client ([`crate::hf::set_stored_token`]). Not
    /// in the library's tests, whose servers share one process, but for the one that asks.
    install: AtomicBool,
}

fn store_file(svc: &Service, dir: &Path) -> PathBuf {
    dir.join(svc.file)
}

/// The record of a store file (None: no file). A file that is not a store is an error, which
/// names the file and nothing of what is in it.
fn read_store(svc: &Service, path: &Path) -> Result<Option<Record>> {
    let text = match retrying(|| std::fs::read_to_string(path)) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("the {}'s store {}", svc.name, path.display())),
    };
    // (Not serde's error: it quotes the text it could not read.)
    let rec = serde_json::from_str::<Value>(&text).ok().as_ref().and_then(Record::parse);
    Ok(Some(rec.with_context(|| {
        format!(
            "the {}'s store {}: not a store (set the {} again to replace it)",
            svc.name,
            path.display(),
            svc.word
        )
    })?))
}

fn write_store(svc: &Service, dir: &Path, rec: &Record) -> Result<()> {
    crate::snapshot::private_dir(dir)?;
    let path = store_file(svc, dir);
    let mut v = rec.stored();
    v["version"] = json!(1);
    v["origin"] = json!(if rec.local { "local" } else { "cluster" });
    static WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = WRITES.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!("{}.{}.{n}.tmp", svc.file, std::process::id()));
    let write = || -> Result<()> {
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create(true).truncate(true);
        #[cfg(any(unix, target_os = "fullrust"))]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        let mut f = o.open(&tmp).with_context(|| format!("write {}", tmp.display()))?;
        // (A temporary file a process that died left has the mode it was made with.)
        #[cfg(any(unix, target_os = "fullrust"))]
        {
            use std::os::unix::fs::PermissionsExt;
            f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        std::io::Write::write_all(&mut f, serde_json::to_string_pretty(&v)?.as_bytes())?;
        f.sync_all().ok();
        Ok(())
    };
    if let Err(e) = write() {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = replace(&tmp, &path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("write {}", path.display()));
    }
    Ok(())
}

impl HfToken {
    /// The setting of the store in `dir`, read when it is there. A store that cannot be read
    /// is said on standard error and the server starts without a stored token (its downloads
    /// of gated repositories fail, and say where the token is set).
    pub fn open(dir: Option<PathBuf>, log: bool) -> HfToken {
        Self::open_for(&HF, dir, log)
    }

    /// [`HfToken::open`] for the credential of `svc`.
    pub fn open_for(svc: &'static Service, dir: Option<PathBuf>, log: bool) -> HfToken {
        let (mut rec, mut seen) = (None, None);
        if let Some(d) = &dir {
            let path = store_file(svc, d);
            seen = stamp(&path);
            match read_store(svc, &path) {
                Ok(r) => rec = r,
                Err(e) => eprintln!("[WARNING: {e:#}]"),
            }
        }
        let t = HfToken {
            svc,
            dir,
            st: Mutex::new(State {
                rec,
                theirs: HashMap::new(),
                seen,
            }),
            log,
            install: AtomicBool::new(!cfg!(test)),
        };
        t.apply(&lock(&t.st));
        t
    }

    /// For a test: this server's token is the process's from now on.
    #[cfg(all(test, feature = "hf"))]
    pub fn installs(&self) {
        self.install.store(true, Ordering::Relaxed);
        self.apply(&lock(&self.st));
    }

    /// Gives the hub client of this process the token as it is now.
    fn apply(&self, st: &State) {
        if !self.install.load(Ordering::Relaxed) {
            return;
        }
        (self.svc.install)(st.rec.as_ref().and_then(|r| r.token.clone()));
    }

    /// Writes the record in memory to the store. When the file holds a newer write (another
    /// server on the same directory), that one is taken instead and nothing is written.
    fn save(&self, st: &mut State) -> Result<()> {
        let Some(dir) = &self.dir else { return Ok(()) };
        let path = store_file(self.svc, dir);
        if let Ok(Some(theirs)) = read_store(self.svc, &path)
            && theirs.stamp() > st.stamp()
        {
            st.rec = Some(theirs);
            st.seen = stamp(&path);
            return Ok(());
        }
        if let Some(rec) = &st.rec {
            write_store(self.svc, dir, rec)?;
        }
        st.seen = stamp(&path);
        Ok(())
    }

    /// Looks whether another process changed the store file since this one last read or wrote
    /// it, and takes its record when it is the newer. True when it was. The server asks every
    /// five seconds.
    pub fn reload(&self) -> bool {
        let Some(dir) = &self.dir else { return false };
        let path = store_file(self.svc, dir);
        let mut st = lock(&self.st);
        let at = stamp(&path);
        if at == st.seen {
            return false;
        }
        st.seen = at;
        match read_store(self.svc, &path) {
            Ok(Some(r)) if r.stamp() > st.stamp() => {
                self.said(&r, "read from the store");
                st.rec = Some(r);
                self.apply(&st);
                true
            }
            Ok(_) => false,
            Err(e) => {
                eprintln!("[WARNING: {e:#}: the {} in memory stays as it is]", self.svc.word);
                false
            }
        }
    }

    fn said(&self, r: &Record, how: &str) {
        if !self.log {
            return;
        }
        match &r.token {
            Some(t) => {
                let h = hint(t);
                let h = if h.is_empty() { String::new() } else { format!(" (ends in {h})") };
                eprintln!("[{}: set{h}, {how}]", self.svc.log);
            }
            None => eprintln!("[{}: cleared, {how}]", self.svc.log),
        }
    }

    /// A write made on this server: `token` (None: cleared), newer than what it knows.
    fn write(&self, token: Option<String>, account: Option<String>, by: &str) -> Result<()> {
        use purecrypto::rng::{OsRng, RngCore};
        let mut b = [0u8; 8];
        OsRng.fill_bytes(&mut b);
        let mut st = lock(&self.st);
        let rec = Record {
            token,
            // (A clock behind the one that made the record known here still writes a newer one.)
            updated_ms: now_ms().max(st.stamp().0 + 1),
            word: b.iter().map(|x| format!("{x:02x}")).collect(),
            account,
            local: true,
        };
        let before = st.rec.replace(rec.clone());
        if let Err(e) = self.save(&mut st) {
            st.rec = before;
            return Err(e);
        }
        self.apply(&st);
        // (Not when the store held a newer write, which was taken in its place.)
        if st.rec.as_ref() == Some(&rec) {
            self.said(&rec, &format!("by {by}"));
        }
        Ok(())
    }

    /// The token the server stores (not the environment's).
    #[cfg(test)]
    pub fn stored(&self) -> Option<String> {
        lock(&self.st).rec.as_ref().and_then(|r| r.token.clone())
    }

    /// What `GET /v1/settings/hf-token` answers: the token this member's downloads are made
    /// with (`set`, `hint`, `source`, `updated`, `account`), and the stored one beside it when
    /// the environment's goes first. Never a token.
    pub fn status(&self) -> Value {
        let st = lock(&self.st);
        let stored = match &st.rec {
            Some(r) => json!({
                "set": r.token.is_some(),
                "hint": r.token.as_deref().map(hint).unwrap_or_default(),
                "source": if r.local { "local" } else { "cluster" },
                "updated": r.updated_ms / 1000,
                "account": r.token.as_ref().and(r.account.clone()),
            }),
            None => json!({"set": false, "hint": "", "source": Value::Null, "updated": Value::Null, "account": Value::Null}),
        };
        let env = (self.svc.env)();
        let mut v = match &env {
            Some(e) => json!({"set": true, "hint": hint(e), "source": "env", "updated": Value::Null, "account": Value::Null}),
            None => stored.clone(),
        };
        v["env"] = json!(env.is_some());
        v["stored"] = stored;
        v["file"] = json!(self.dir.as_ref().map(|d| store_file(self.svc, d).display().to_string()));
        v["downloads"] = json!(cfg!(feature = "hf"));
        v
    }

    /// What this server tells member `to`: which write it has, and the record itself when the
    /// member said it has an older one. A member that said nothing of the setting (a release
    /// without it) is sent no record.
    pub fn gossip_for(&self, to: &str) -> Value {
        let mut st = lock(&self.st);
        let mine = st.stamp();
        let mut v = json!({ "stamp": stamp_json(&mine) });
        if let (Some(rec), Some(theirs)) = (&st.rec, st.theirs.get(to))
            && *theirs < mine
        {
            v["record"] = rec.stored();
            // Taken for received, so that the token is not sent again with every exchange
            // until the member's next word: should this one be lost, that word says the older
            // write once more, and the record goes out again.
            st.theirs.insert(to.to_string(), mine);
        }
        v
    }

    /// Takes in what member `from` said ([`HfToken::gossip_for`]): its record when it is newer
    /// than this server's. True when it was.
    pub fn merge(&self, from: &str, v: &Value) -> bool {
        let mut st = lock(&self.st);
        if let Some(s) = v.get("stamp").and_then(parse_stamp) {
            st.theirs.insert(from.to_string(), s);
        }
        let Some(mut rec) = v.get("record").and_then(Record::parse) else {
            return false;
        };
        if rec.stamp() <= st.stamp() {
            return false;
        }
        rec.local = false;
        st.theirs.insert(from.to_string(), rec.stamp());
        self.said(&rec, &format!("told by member {from}"));
        st.rec = Some(rec);
        if let Err(e) = self.save(&mut st) {
            // (Held in memory all the same: only the file lacks it.)
            eprintln!("[WARNING: the {}'s store: {e:#}]", self.svc.name);
        }
        self.apply(&st);
        true
    }
}

fn json_ok(v: Value) -> ApiResult<Output> {
    Ok(Output::Full(ApiResponse::json(200, &v)))
}

/// Who a write is logged as made by: the client's address.
fn who(req: &ApiRequest) -> String {
    req.peer.clone().unwrap_or_else(|| "a request of this process".into())
}

/// Asks the service whose `token` is: whether it said so, the account, and what to tell when it
/// did not. A token the service refuses is an error (it is not stored); a service that cannot be
/// asked does not keep the token from being stored.
fn ask_hub(svc: &Service, token: &str) -> ApiResult<(bool, Option<String>, Option<String>)> {
    match (svc.check)(token) {
        Asked::Account(name) => Ok((true, Some(name), None)),
        Asked::Refused(status) => Err(ApiError::bad(format!(
            "{} refuses this {} (HTTP {status} from its {}): it was not stored. Copy it again from \
             {}, or send \"validate\": false to store it without asking",
            svc.who, svc.word, svc.asks, svc.from
        ))
        .param("token")
        .code(svc.refused)),
        Asked::Unknown(why) => Ok((
            false,
            None,
            Some(format!(
                "stored without a check: {} could not be asked whose it is ({why})",
                svc.who
            )),
        )),
        #[cfg(not(feature = "hf"))]
        Asked::NoClient => Ok((
            false,
            None,
            Some("stored without a check: this build has no hub client".to_string()),
        )),
    }
}

/// The `/v1/settings/hf-token` and `/v1/settings/civitai-key` endpoints (None: another
/// endpoint's path).
pub(crate) fn route(api: &Api, req: &ApiRequest, path: &str) -> Option<ApiResult<Output>> {
    let setting = [&api.hf_token, &api.civitai_key].into_iter().find(|t| t.svc.path == path)?;
    let svc = setting.svc;
    let is = |m: &str| req.method.eq_ignore_ascii_case(m);
    // An admin on this server, as for the keys: its operator, not another member of its
    // cluster (whose record comes with the gossip), and not a reader of an open listener.
    let admin = |write: bool| -> ApiResult<()> {
        if req.cluster.is_some() {
            return Err(ApiError::new(403, "not over a cluster link"));
        }
        api.manage(req, write)?;
        if !api.admin_for(req) {
            return Err(ApiError::new(403, format!("the {} is an admin's: {}", svc.name, api.read_only_why(req))).code("read_only"));
        }
        Ok(())
    };
    let store_err = |e: anyhow::Error| ApiError::new(500, format!("the {} was not stored: {e:#}", svc.word));
    Some((|| {
        if is("GET") {
            admin(false)?;
            return json_ok(setting.status());
        }
        if is("PUT") || is("POST") {
            admin(true)?;
            // (No message below quotes what was sent, serde's included.)
            let b = serde_json::from_slice::<Value>(&req.body)
                .ok()
                .filter(Value::is_object)
                .ok_or_else(|| ApiError::bad(format!("the body must be a JSON object: {}", svc.example)))?;
            let token = b.get("token").and_then(Value::as_str).and_then(clean).ok_or_else(|| {
                ApiError::bad(format!(
                    "token: {}: a string of at most {MAX_TOKEN} characters without spaces",
                    svc.what
                ))
                .param("token")
            })?;
            let validate = match b.get("validate") {
                None | Some(Value::Null) => true,
                Some(v) => v
                    .as_bool()
                    .ok_or_else(|| ApiError::bad("validate: true or false").param("validate"))?,
            };
            let (validated, account, note) = if validate {
                ask_hub(svc, &token)?
            } else {
                (false, None, Some("stored without a check, as asked".to_string()))
            };
            setting.write(Some(token), account, &who(req)).map_err(store_err)?;
            // Told to the members at once, not at their next poll.
            api.peers.nudge();
            let mut v = setting.status();
            v["validated"] = json!(validated);
            v["note"] = json!(note);
            return json_ok(v);
        }
        if is("DELETE") {
            admin(true)?;
            setting.write(None, None, &who(req)).map_err(store_err)?;
            api.peers.nudge();
            return json_ok(setting.status());
        }
        Err(ApiError::new(405, format!("{} is not allowed on {path}", req.method)))
    })())
}

#[cfg(test)]
#[path = "hf_token_tests.rs"]
mod tests;
