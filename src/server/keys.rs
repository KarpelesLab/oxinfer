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
//! The store can also be acted on without a server, by whoever may write its file
//! ([`local_add`], [`local_list`], [`local_revoke`]; `oxinfer keys --local`): the way a server
//! that refuses every change over HTTP (a non-loopback listener without a key) gets its first
//! key. Writers take turns (a lock file) and each merges the file into what it writes, and a
//! running server takes in what the file gained ([`Keys::reload`], every five seconds, and
//! when a request presents a key it does not know).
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
///
/// A new role goes at the end: the order of the variants is the order they compare in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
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
    /// The store file as this process last read or wrote it (its time and size): another
    /// process changed it when it no longer is ([`Keys::reload`]).
    seen: Option<(std::time::SystemTime, u64)>,
    /// When the file was last looked at for a key that is not known ([`Keys::check`]).
    looked: Option<Instant>,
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
    /// A key or a revocation was taken from the store file while a request's key was checked
    /// ([`Keys::check`]): the cluster is to be told ([`Keys::news`]).
    news: std::sync::atomic::AtomicBool,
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

/// The file's modification time and size (None: no file).
pub(super) fn stamp(path: &Path) -> Option<(std::time::SystemTime, u64)> {
    let md = std::fs::metadata(path).ok()?;
    Some((md.modified().ok()?, md.len()))
}

/// The records of a store file (None: no file). A file that is not a store is an error.
fn read_store(path: &Path) -> Result<Option<Vec<Record>>> {
    let text = match retrying(|| std::fs::read_to_string(path)) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("API keys {}", path.display())),
    };
    let ctx = || format!("API keys {}", path.display());
    let v: Value = serde_json::from_str(&text).with_context(ctx)?;
    let list = v
        .get("keys")
        .and_then(Value::as_array)
        .with_context(|| format!("{}: no \"keys\"", ctx()))?;
    let mut out = Vec::with_capacity(list.len());
    for (n, k) in list.iter().enumerate() {
        let Some(r) = Record::parse(k) else {
            bail!("{}: entry {n} is not a key record (hash, role)", ctx());
        };
        out.push(r);
    }
    Ok(Some(out))
}

/// How long an operation on the store's files that the system refused for a reason that passes
/// ([`transient`]) is tried again before the refusal is the answer.
const RETRY: Duration = Duration::from_secs(2);

/// Whether the system refused an operation on a file for a reason that passes by itself. On
/// Windows a file cannot be created while one of its name is being deleted (the deletion ends
/// when the last handle on it is closed: another writer's look at the lock file, a scanner),
/// nor replaced, read or removed while a process holds it open without sharing it: access
/// denied (5), a sharing violation (32), a lock violation (33). Anywhere: interrupted, busy.
fn transient(e: &std::io::Error) -> bool {
    use std::io::ErrorKind as K;
    matches!(e.kind(), K::Interrupted | K::ResourceBusy) || (cfg!(windows) && matches!(e.raw_os_error(), Some(5 | 32 | 33)))
}

/// `f`, again while it fails for a reason that passes ([`transient`]), for [`RETRY`] at most.
pub(super) fn retrying<T>(mut f: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    let t0 = Instant::now();
    let mut wait = Duration::from_millis(1);
    loop {
        match f() {
            Err(e) if transient(&e) && t0.elapsed() < RETRY => {
                std::thread::sleep(wait);
                wait = (wait * 2).min(Duration::from_millis(50));
            }
            r => return r,
        }
    }
}

/// Failures put where a test asks for them (on its own thread): what a file system does at
/// the wrong moment, and what another writer does between this one's read and its write.
#[cfg(test)]
mod fault {
    use std::cell::RefCell;
    use std::io::ErrorKind;

    type Errors = RefCell<Vec<ErrorKind>>;

    thread_local! {
        /// What the next creations of the lock file fail with, the first first.
        pub static LOCK: Errors = const { RefCell::new(Vec::new()) };
        /// What the next replacements of the store file fail with, the first first.
        pub static REPLACE: Errors = const { RefCell::new(Vec::new()) };
        /// Run once by the next writer, when it holds the lock, has read the store and is
        /// about to replace it.
        pub static HELD: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    }

    pub fn next(of: &'static std::thread::LocalKey<Errors>) -> std::io::Result<()> {
        let mut k = None;
        of.with(|v| {
            let mut v = v.borrow_mut();
            if !v.is_empty() {
                k = Some(v.remove(0));
            }
        });
        k.map_or(Ok(()), |k| Err(k.into()))
    }

    pub fn held() {
        let f = HELD.with(|h| h.borrow_mut().take());
        if let Some(f) = f {
            f();
        }
    }
}

/// How old a lock file must be to be taken for one a writer that died left behind (a writer
/// holds it for the time of one read and one write of the store).
const LOCK_STALE: Duration = Duration::from_secs(10);

/// How many times a writer whose lock was taken away ([`StoreLock::mine`]) starts again.
const LOCK_LOST: usize = 5;

/// The lock the writers of a store take, one at a time across processes (the server, and
/// `oxinfer keys --local`): the file `keys.lock` in the store's directory, which the writer
/// creates (it must not exist: the creation is the test) before it reads the store and
/// removes after it has replaced it. Without it a writer that read the store before another
/// one's write would replace that write with its own, and lose a key or a revocation. Only
/// file creation is needed of the system, so it is the same on every target.
///
/// Nobody writes the store without it: a lock that cannot be taken (the file cannot be made,
/// or another writer holds it for three times [`LOCK_STALE`]) is an error, and the store is
/// left as it is.
///
/// A lock file older than [`LOCK_STALE`] is one a writer that was killed left: it is removed
/// and taken. Two writers may find it at once, and the second then removes the lock the first
/// has just made; or the writer taken for dead was only stopped for that long. So the file
/// holds a word of its writer's, and the writer looks for it again before it replaces the
/// store ([`StoreLock::mine`]): when it is no longer there, the lock was taken away, nothing
/// is replaced, and the writer starts again (the lock, the read, the write).
struct StoreLock {
    path: PathBuf,
    /// What this writer wrote in the file.
    word: String,
}

impl StoreLock {
    fn take(dir: &Path) -> Result<StoreLock> {
        use purecrypto::rng::{OsRng, RngCore};
        let path = dir.join("keys.lock");
        let mut b = [0u8; 8];
        OsRng.fill_bytes(&mut b);
        let word = format!("{} {}", std::process::id(), hex(&b));
        let t0 = Instant::now();
        // (Since when the file's creation is refused for a reason that passes.)
        let mut refused: Option<Instant> = None;
        loop {
            match Self::create(&path, &word) {
                Ok(()) => return Ok(StoreLock { path, word }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    refused = None;
                    let age = std::fs::metadata(&path)
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|t| t.elapsed().ok());
                    if age.is_some_and(|a| a > LOCK_STALE) {
                        let _ = std::fs::remove_file(&path);
                    }
                }
                Err(e) if transient(&e) && refused.get_or_insert_with(Instant::now).elapsed() < RETRY => {}
                // (A directory that takes no file, for one: nothing is written without the lock.)
                Err(e) => return Err(e).with_context(|| format!("the writers' lock {}", path.display())),
            }
            if t0.elapsed() > LOCK_STALE * 3 {
                // (A clock far off, a file that cannot be removed.)
                bail!(
                    "the writers' lock {} is held, and was for {} s: nothing was written (remove the file if no server and no `oxinfer keys` runs)",
                    path.display(),
                    t0.elapsed().as_secs()
                );
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// Makes the lock file, which must not exist, with this writer's word in it.
    fn create(path: &Path, word: &str) -> std::io::Result<()> {
        #[cfg(test)]
        fault::next(&fault::LOCK)?;
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(any(unix, target_os = "fullrust"))]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        let mut f = o.open(path)?;
        if let Err(e) = std::io::Write::write_all(&mut f, word.as_bytes()) {
            drop(f);
            let _ = std::fs::remove_file(path);
            return Err(e);
        }
        Ok(())
    }

    /// Whether the lock file is still the one this writer made.
    fn mine(&self) -> bool {
        retrying(|| std::fs::read_to_string(&self.path)).is_ok_and(|w| w == self.word)
    }
}

impl Drop for StoreLock {
    fn drop(&mut self) {
        // (Not another writer's, when this one's was taken away. A file that cannot be
        // removed is taken for a dead writer's by the next one, after `LOCK_STALE`.)
        if self.mine() {
            let _ = retrying(|| std::fs::remove_file(&self.path));
        }
    }
}

/// Puts the store file written at `tmp` in the place of `path`, in one step. A refusal that
/// passes (Windows: another process has the store open) is tried again.
pub(super) fn replace(tmp: &Path, path: &Path) -> std::io::Result<()> {
    retrying(|| {
        #[cfg(test)]
        fault::next(&fault::REPLACE)?;
        std::fs::rename(tmp, path)
    })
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
        let mut seen = None;
        if let Some(d) = &dir {
            let path = store_file(d);
            seen = stamp(&path);
            for r in read_store(&path)?.unwrap_or_default() {
                keys.insert(r.hash, r);
            }
        }
        Ok(Keys {
            dir,
            st: Mutex::new(State {
                keys,
                stale: None,
                theirs: HashMap::new(),
                seen,
                looked: None,
            }),
            news: Default::default(),
        })
    }

    /// Takes the store file's records into the set in memory, by the rule the members of a
    /// cluster merge by ([`Record::merge`]): a union in which a revocation is only ever set.
    /// Nothing in memory is replaced or dropped. True when a key or a revocation came of it.
    fn pull(&self, st: &mut State) -> Result<bool> {
        let Some(dir) = &self.dir else { return Ok(false) };
        let path = store_file(dir);
        let at = stamp(&path);
        let (mut changed, mut used) = (false, false);
        for r in read_store(&path)?.unwrap_or_default() {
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
        st.seen = at;
        let _ = used;
        Ok(changed)
    }

    /// Whether [`Keys::check`] took something from the store file since this was last asked.
    pub fn news(&self) -> bool {
        self.news.swap(false, std::sync::atomic::Ordering::Relaxed)
    }

    /// Looks whether another process changed the store file (`oxinfer keys --local`, another
    /// server on the same directory) since this one last read or wrote it, by its time and
    /// size, and if so takes its records in ([`Keys::pull`]). True when a key or a revocation
    /// came of it. The server asks every five seconds.
    pub fn reload(&self) -> bool {
        let Some(dir) = &self.dir else { return false };
        let mut st = lock(&self.st);
        if stamp(&store_file(dir)) == st.seen {
            return false;
        }
        match self.pull(&mut st) {
            Ok(changed) => changed,
            Err(e) => {
                eprintln!("[WARNING: {e:#}: the keys in memory stay as they are]");
                // (Not read again until it changes again.)
                st.seen = stamp(&store_file(dir));
                false
            }
        }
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
        let find = |st: &State| {
            let mut found = None;
            for r in st.keys.values() {
                if same(&r.hash, &h) {
                    found = Some(r.hash);
                }
            }
            found
        };
        let mut found = find(&st);
        // A key this server does not know may have been written to its store a moment ago
        // (`oxinfer keys add --local`): the file is looked at, at most once a second.
        if found.is_none()
            && let Some(dir) = &self.dir
            && st.looked.is_none_or(|t| t.elapsed() >= Duration::from_secs(1))
        {
            st.looked = Some(Instant::now());
            if stamp(&store_file(dir)) != st.seen && self.pull(&mut st).is_ok_and(|changed| changed) {
                self.news.store(true, std::sync::atomic::Ordering::Relaxed);
                found = find(&st);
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

    /// Writes the store: under the writers' lock ([`StoreLock`]), the file as it is now is
    /// first merged into the set in memory ([`Keys::pull`]), so that what another process
    /// wrote since this one last read it (a key, a revocation) is in what replaces it. A file
    /// that cannot be read as a store is left as it is, and that is the error; so is a lock
    /// that cannot be taken, and a file that cannot be replaced: the store is then as it was,
    /// what was to be written stays in memory, and the next write has it.
    fn save(&self, st: &mut State) -> Result<()> {
        let Some(dir) = &self.dir else {
            st.stale = None;
            return Ok(());
        };
        for _ in 0..LOCK_LOST {
            if self.save_once(dir, st)? {
                return Ok(());
            }
        }
        bail!(
            "write {}: the writers' lock was taken away {LOCK_LOST} times; nothing was written",
            store_file(dir).display()
        )
    }

    /// One turn of [`Keys::save`]; false when the lock was taken away before the store was
    /// replaced (nothing was written: what another writer wrote meanwhile is not read yet).
    fn save_once(&self, dir: &Path, st: &mut State) -> Result<bool> {
        crate::snapshot::private_dir(dir)?;
        let writers = StoreLock::take(dir)?;
        self.pull(st)?;
        let v = json!({
            "version": 1,
            "keys": st.keys.values().map(Record::stored).collect::<Vec<_>>(),
        });
        crate::snapshot::private_dir(dir)?;
        let path = store_file(dir);
        // (A name no other writer has: another process, or another store of this one.)
        static WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = dir.join(format!("keys.json.{}.{n}.tmp", std::process::id()));
        let write = || -> Result<()> {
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
            Ok(())
        };
        if let Err(e) = write() {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        #[cfg(test)]
        fault::held();
        // The lock is looked at again at the last moment: taken away (see `StoreLock`),
        // another writer may have replaced the store since it was read above.
        if !writers.mine() {
            let _ = std::fs::remove_file(&tmp);
            return Ok(false);
        }
        if let Err(e) = replace(&tmp, &path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e).with_context(|| format!("write {}", path.display()));
        }
        st.stale = None;
        st.seen = stamp(&path);
        Ok(true)
    }

    /// Writes the last uses noted since the last write, once they have waited long enough (or
    /// `now`: at once).
    pub fn flush(&self, now: bool) {
        let mut st = lock(&self.st);
        if st.stale.is_some_and(|t| now || t.elapsed() >= USED_FLUSH)
            && let Err(e) = self.save(&mut st)
        {
            eprintln!("[WARNING: API keys: {e:#}]");
            // (Not written: they wait again, and are not dropped.)
            st.stale = Some(Instant::now());
        }
    }

    /// Makes a key: the key itself (never kept) and its record.
    pub fn add(&self, name: Option<&str>, role: Role) -> ApiResult<(String, Value)> {
        let key = generate();
        let hash = hash_of(&key);
        let mut st = lock(&self.st);
        // (What another process wrote meanwhile counts: a name taken, a store no longer empty.)
        self.pull(&mut st)
            .map_err(|e| ApiError::new(500, format!("the key was not made: {e:#}")))?;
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
        self.pull(&mut st).map_err(|e| ApiError::new(500, format!("{e:#}")))?;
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

/// The store of `dir` opened by a command on the machine itself (`oxinfer keys --local`), not
/// through a server: whoever may write the directory may make and revoke its keys, as whoever
/// may read the cluster's state directory may read its secret.
fn local(dir: &Path) -> Result<Keys> {
    Keys::open(Some(dir.to_path_buf()))
}

fn plain(e: ApiError) -> anyhow::Error {
    anyhow::anyhow!(e.message)
}

/// Makes a key in the store of `dir` directly, without a server: the record as `POST /v1/keys`
/// answers it, with `key` (the one time it is known), `first` (the store was empty) and
/// `stored` (the file). The directory and the file are made private (0700, 0600), the file
/// is replaced through a temporary one, under the lock the server's own writes take. A server
/// that runs on the store takes the key in when a request first presents it (it looks at the
/// file at most once a second), and at the latest five seconds after it was written.
pub fn local_add(dir: &Path, name: Option<&str>, role: Role) -> Result<Value> {
    let (key, mut r) = local(dir)?.add(name, role).map_err(plain)?;
    r["key"] = json!(key);
    r["stored"] = json!(store_file(dir).display().to_string());
    Ok(r)
}

/// Revokes a key in the store of `dir` directly ([`local_add`]): the record, with `already`.
/// A server that runs on the store refuses the key at the latest five seconds later.
pub fn local_revoke(dir: &Path, which: &str) -> Result<Value> {
    let mut r = local(dir)?.revoke(which).map_err(plain)?;
    r["stored"] = json!(store_file(dir).display().to_string());
    Ok(r)
}

/// The keys of the store of `dir` as `GET /v1/keys` lists them, read from the file; nothing is
/// written or created. The last uses are those the server had written (it writes them every
/// five minutes).
pub fn local_list(dir: &Path) -> Result<Value> {
    Ok(local(dir)?.list())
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
        if !api.admin_for(req) {
            return Err(ApiError::new(403, format!("the keys are an admin's: {}", api.read_only_why(req))).code("read_only"));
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
    let tell = || api.peers.nudge();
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
            r["loopback"] = json!(api.open());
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
            // (No temporary file, and no lock file once the write is done.)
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
        // (The third key is made by the check of the file's mode above.)
        assert_eq!(k.list()["data"].as_array().unwrap().len(), if cfg!(unix) { 3 } else { 2 });
        drop(k);
        // A store that cannot be read stops the server instead of opening it.
        std::fs::write(&file, "{").unwrap();
        assert!(Keys::open(Some(dir.clone())).is_err());
        std::fs::write(&file, r#"{"version": 1, "keys": [{"name": "x"}]}"#).unwrap();
        assert!(Keys::open(Some(dir)).is_err());
    }

    /// `oxinfer keys --local`: the store acted on without a server, and a server that runs on
    /// it taking what was written in.
    #[test]
    fn the_store_is_acted_on_directly() {
        let tmp = TempDir::new("direct");
        let dir = tmp.0.join("keys");
        // Listing a store that does not exist: no keys, and nothing made.
        assert!(local_list(&dir).unwrap()["data"].as_array().unwrap().is_empty());
        assert!(!dir.exists());
        // A server on that (empty) store.
        let server = Keys::open(Some(dir.clone())).unwrap();
        assert!(!server.any() && !server.reload());
        let a = local_add(&dir, Some("alice"), Role::User).unwrap();
        let ka = a["key"].as_str().unwrap().to_string();
        assert!(ka.starts_with(PREFIX) && ka.len() == PREFIX.len() + 43, "{a}");
        assert_eq!(
            (a["first"].as_bool(), a["role"].as_str(), a["name"].as_str()),
            (Some(true), Some("user"), Some("alice")),
            "{a}"
        );
        assert_eq!(a["stored"], json!(store_file(&dir).display().to_string()));
        let text = std::fs::read_to_string(store_file(&dir)).unwrap();
        assert!(!text.contains(&ka) && text.contains(&hex(&hash_of(&ka))), "{text}");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!((mode(&dir), mode(&store_file(&dir))), (0o700, 0o600));
            let mut left: Vec<_> = std::fs::read_dir(&dir)
                .unwrap()
                .flatten()
                .map(|e| e.file_name().into_string().unwrap())
                .collect();
            left.sort();
            assert_eq!(left, ["keys.json"]);
        }
        // The server does not know the key yet, and has it the first time it is presented.
        assert!(!server.any());
        assert_eq!(server.check(&ka), Some(Role::User));
        assert!(server.any());
        // A second key, by name taken: refused. Another: not the first.
        assert!(
            local_add(&dir, Some("alice"), Role::User)
                .unwrap_err()
                .to_string()
                .contains("exists")
        );
        let b = local_add(&dir, None, Role::Admin).unwrap();
        let kb = b["key"].as_str().unwrap().to_string();
        assert_eq!((b["first"].as_bool(), b["role"].as_str()), (Some(false), Some("admin")), "{b}");
        // Presented within the second of the last look at the file: not looked up again. The
        // server's own tick takes it in.
        assert_eq!(server.check(&kb), None);
        assert!(server.reload());
        assert!(!server.reload());
        assert_eq!(server.check(&kb), Some(Role::Admin));
        // The list, read from the file.
        let list = local_list(&dir).unwrap();
        assert_eq!(list["data"].as_array().unwrap().len(), 2, "{list}");
        assert!(!list.to_string().contains(&ka) && !list.to_string().contains("hash"), "{list}");
        // Revoked directly, by name; again; an unknown one. The server goes on taking the key
        // until it looks at the file, which its tick does.
        let r = local_revoke(&dir, "alice").unwrap();
        assert!(r["revoked"].as_u64().is_some() && r["already"] == false, "{r}");
        assert_eq!(local_revoke(&dir, a["id"].as_str().unwrap()).unwrap()["already"], json!(true));
        assert!(local_revoke(&dir, "nobody").is_err());
        assert_eq!(server.check(&ka), Some(Role::User));
        assert!(server.reload());
        assert_eq!(server.check(&ka), None);
        // A key the server makes afterwards goes into the same file, beside the others.
        let (kc, _) = server.add(Some("carol"), Role::User).unwrap();
        let list = local_list(&dir).unwrap();
        let names: Vec<&str> = list["data"].as_array().unwrap().iter().filter_map(|k| k["name"].as_str()).collect();
        assert_eq!(names.len(), 3, "{list}");
        assert!(names.contains(&"carol") && names.contains(&"alice"), "{list}");
        // A direct revocation of it, while the server holds a last use it has not written:
        // the server's next write keeps the revocation, and its last use.
        assert_eq!(server.check(&kc), Some(Role::User));
        local_revoke(&dir, "carol").unwrap();
        server.flush(true);
        let list = local_list(&dir).unwrap();
        let carol = list["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|k| k["name"] == "carol")
            .unwrap()
            .clone();
        assert!(
            carol["revoked"].as_u64().is_some() && carol["last_used"].as_u64().is_some(),
            "{carol}"
        );
        assert_eq!(server.check(&kc), None);
        // The writers' lock. Held by another writer: this one waits for it. Left by a writer
        // that died (older than a write can take): removed, and taken.
        let held = dir.join("keys.lock");
        std::fs::write(&held, b"").unwrap();
        let t0 = Instant::now();
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(300));
                std::fs::remove_file(&held).unwrap();
            });
            local_add(&dir, Some("waited"), Role::User).unwrap();
        });
        assert!(t0.elapsed() >= Duration::from_millis(250), "{:?}", t0.elapsed());
        assert!(!held.exists());
        let old = std::fs::File::create(&held).unwrap();
        old.set_modified(std::time::SystemTime::now() - LOCK_STALE * 6).unwrap();
        drop(old);
        let t0 = Instant::now();
        local_add(&dir, Some("after a dead writer"), Role::User).unwrap();
        assert!(t0.elapsed() < LOCK_STALE, "{:?}", t0.elapsed());
        assert!(!held.exists());
        assert_eq!(local_list(&dir).unwrap()["data"].as_array().unwrap().len(), 5);
        // A file that is not a store: the server keeps what it has, and a direct command says
        // what is wrong instead of writing over it.
        std::fs::write(store_file(&dir), "not json").unwrap();
        assert!(!server.reload());
        assert_eq!(server.check(&kb), Some(Role::Admin));
        assert!(local_add(&dir, None, Role::User).is_err() && local_list(&dir).is_err() && local_revoke(&dir, "alice").is_err());
        assert_eq!(std::fs::read_to_string(store_file(&dir)).unwrap(), "not json");
    }

    /// A command that writes the store while the server writes it too (its last uses): no key,
    /// no revocation and no last use is lost, whichever write comes last.
    #[test]
    fn direct_writes_race_the_servers_own() {
        const KEYS: usize = 40;
        const WRITES: u64 = 400;
        let tmp = TempDir::new("race");
        let dir = tmp.0.join("keys");
        let server = Keys::open(Some(dir.clone())).unwrap();
        let (k0, r0) = server.add(Some("used"), Role::User).unwrap();
        let h0 = hash_of(&k0);
        let done = std::sync::atomic::AtomicBool::new(false);
        // (Set also when an assertion below fails: the writer then ends, and the test with it.)
        struct Done<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for Done<'_> {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }
        let mut made = Vec::new();
        std::thread::scope(|s| {
            let ended = Done(&done);
            // The server: a later last use of its key, written at once, again and again.
            let writer = s.spawn(|| {
                let mut n = 0u64;
                while n < WRITES || !done.load(std::sync::atomic::Ordering::SeqCst) {
                    n += 1;
                    {
                        let mut st = lock(&server.st);
                        st.keys.get_mut(&h0).unwrap().last_used = 1_000_000 + n;
                        st.stale = Some(Instant::now());
                    }
                    server.flush(true);
                }
                n
            });
            // The command: keys made one after the other, every other one revoked.
            for i in 0..KEYS {
                let v = local_add(&dir, Some(&format!("k{i}")), Role::User).unwrap();
                if i % 2 == 0 {
                    local_revoke(&dir, &format!("k{i}")).unwrap();
                }
                made.push(v["key"].as_str().unwrap().to_string());
            }
            drop(ended);
            let n = writer.join().unwrap();
            // The file: every key, every revocation, the server's last write of the last use.
            let list = local_list(&dir).unwrap();
            let rows = list["data"].as_array().unwrap();
            assert_eq!(rows.len(), KEYS + 1, "{list}");
            for i in 0..KEYS {
                let row = rows
                    .iter()
                    .find(|k| k["name"] == format!("k{i}").as_str())
                    .unwrap_or_else(|| panic!("k{i} is lost: {list}"));
                assert_eq!(row["revoked"].is_null(), i % 2 == 1, "k{i}: {row}");
            }
            let used = rows.iter().find(|k| k["id"] == r0["id"]).unwrap();
            assert_eq!(used["last_used"].as_u64(), Some(1_000_000 + n), "{used}");
        });
        // The server: the same, without having been told anything but through the file.
        server.reload();
        for (i, k) in made.iter().enumerate() {
            assert_eq!(server.check(k), (i % 2 == 1).then_some(Role::User), "k{i}");
        }
        assert_eq!(server.list()["data"].as_array().unwrap().len(), KEYS + 1);
        let left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().into_string().unwrap())
            .collect();
        assert_eq!(left, ["keys.json"]);
    }

    /// The record named `name`, as the store file has it.
    fn stored(dir: &Path, name: &str) -> Value {
        let list = local_list(dir).unwrap();
        let row = list["data"].as_array().unwrap().iter().find(|k| k["name"] == name).cloned();
        row.unwrap_or_else(|| panic!("{name} is not in the store: {list}"))
    }

    fn files(dir: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().into_string().unwrap())
            .collect();
        v.sort();
        v
    }

    /// A server on a new store with the key `k`, and a use of it that waits to be written.
    fn server_with_a_use(dir: &Path) -> (Keys, String) {
        let server = Keys::open(Some(dir.to_path_buf())).unwrap();
        let (k, _) = server.add(Some("k"), Role::User).unwrap();
        assert_eq!(server.check(&k), Some(Role::User));
        assert!(lock(&server.st).stale.is_some());
        assert!(stored(dir, "k")["last_used"].is_null());
        (server, k)
    }

    /// A writer that cannot make the lock file writes nothing. It used to go on without the
    /// lock: another writer's revocation, written between its read of the store and its
    /// write, was then replaced by the copy it had read. (Windows refuses the creation of a
    /// file whose name is being deleted, which is what the lock file is between two writers.)
    #[test]
    fn a_writer_without_the_lock_writes_nothing() {
        use std::io::ErrorKind;
        let tmp = TempDir::new("nolock");
        let dir = tmp.0.join("keys");
        let (server, k) = server_with_a_use(&dir);
        // The lock file cannot be made, and another writer revokes the key at the moment the
        // server has read the store and not yet replaced it.
        fault::LOCK.with(|v| v.borrow_mut().push(ErrorKind::PermissionDenied));
        let other = dir.clone();
        fault::HELD.with(|h| {
            *h.borrow_mut() = Some(Box::new(move || {
                local_revoke(&other, "k").unwrap();
            }))
        });
        let before = std::fs::read_to_string(store_file(&dir)).unwrap();
        let e = server.save(&mut lock(&server.st)).unwrap_err();
        assert!(format!("{e:#}").contains("keys.lock"), "{e:#}");
        // Nothing was read or written: the other writer's moment did not come.
        assert!(fault::HELD.with(|h| h.borrow_mut().take()).is_some());
        assert_eq!(std::fs::read_to_string(store_file(&dir)).unwrap(), before);
        assert_eq!(files(&dir), ["keys.json"]);
        // The use still waits. The other writer revokes; the server's next write keeps both.
        assert!(lock(&server.st).stale.is_some());
        local_revoke(&dir, "k").unwrap();
        server.flush(true);
        let row = stored(&dir, "k");
        assert!(row["revoked"].as_u64().is_some() && row["last_used"].as_u64().is_some(), "{row}");
        assert_eq!(server.check(&k), None);
        // A refusal that passes is waited out, and the write is made.
        let (kb, _) = server.add(Some("b"), Role::User).unwrap();
        assert_eq!(server.check(&kb), Some(Role::User));
        fault::LOCK.with(|v| v.borrow_mut().extend([ErrorKind::ResourceBusy; 3]));
        server.save(&mut lock(&server.st)).unwrap();
        assert!(fault::LOCK.with(|v| v.borrow().is_empty()));
        assert!(stored(&dir, "b")["last_used"].as_u64().is_some());
        assert_eq!(files(&dir), ["keys.json"]);
    }

    /// A writer whose lock is taken away while it holds it (it was taken for a dead writer's)
    /// does not replace the store with what it read before: it starts again, and what the
    /// other writer wrote meanwhile, a revocation, is in what it writes.
    #[test]
    fn a_lock_taken_away_is_seen_before_the_store_is_replaced() {
        let tmp = TempDir::new("stolen");
        let dir = tmp.0.join("keys");
        let (server, k) = server_with_a_use(&dir);
        // The server holds the lock and has read the store: another writer removes the lock,
        // takes it, revokes the key and is done.
        let other = dir.clone();
        fault::HELD.with(|h| {
            *h.borrow_mut() = Some(Box::new(move || {
                std::fs::remove_file(other.join("keys.lock")).unwrap();
                local_revoke(&other, "k").unwrap();
            }))
        });
        server.flush(true);
        assert!(fault::HELD.with(|h| h.borrow().is_none()));
        let row = stored(&dir, "k");
        assert!(row["revoked"].as_u64().is_some(), "the revocation is lost: {row}");
        assert!(row["last_used"].as_u64().is_some(), "{row}");
        assert_eq!(server.check(&k), None);
        assert!(lock(&server.st).stale.is_none());
        assert_eq!(files(&dir), ["keys.json"]);
        // A lock that is another writer's when this one is done is left to it.
        let (kb, _) = server.add(Some("b"), Role::User).unwrap();
        assert_eq!(server.check(&kb), Some(Role::User));
        let held = dir.join("keys.lock");
        let theirs = held.clone();
        fault::HELD.with(|h| *h.borrow_mut() = Some(Box::new(move || std::fs::write(&theirs, "another writer").unwrap())));
        // (Each turn finds the lock held by "another writer", which this test then removes
        // from another thread, as that writer would.)
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(200));
                std::fs::remove_file(&held).unwrap();
            });
            server.flush(true);
        });
        assert!(stored(&dir, "b")["last_used"].as_u64().is_some());
        assert_eq!(files(&dir), ["keys.json"]);
    }

    /// A store file that cannot be replaced: a refusal that passes is tried again; one that
    /// does not is the error, no temporary file is left, and what was to be written (a
    /// revocation, a last use) is written by the next write.
    #[test]
    fn a_store_that_cannot_be_replaced() {
        use std::io::ErrorKind;
        let tmp = TempDir::new("replace");
        let dir = tmp.0.join("keys");
        let (server, k) = server_with_a_use(&dir);
        fault::REPLACE.with(|v| v.borrow_mut().extend([ErrorKind::ResourceBusy; 3]));
        server.flush(true);
        assert!(fault::REPLACE.with(|v| v.borrow().is_empty()));
        assert!(stored(&dir, "k")["last_used"].as_u64().is_some());
        // Refused for good: the revocation holds on the server, and is said not to be stored.
        fault::REPLACE.with(|v| v.borrow_mut().push(ErrorKind::PermissionDenied));
        let e = server.revoke("k").unwrap_err();
        assert!(e.status == 500 && e.message.contains("could not be written"), "{}", e.message);
        assert_eq!(server.check(&k), None);
        assert!(stored(&dir, "k")["revoked"].is_null());
        assert_eq!(files(&dir), ["keys.json"]);
        // The next write of the store, whatever it is for, has it.
        let (kb, _) = server.add(Some("b"), Role::User).unwrap();
        assert!(stored(&dir, "k")["revoked"].as_u64().is_some());
        // A last use that could not be written waits for the next flush.
        assert_eq!(server.check(&kb), Some(Role::User));
        fault::REPLACE.with(|v| v.borrow_mut().push(ErrorKind::PermissionDenied));
        server.flush(true);
        assert!(stored(&dir, "b")["last_used"].is_null());
        assert!(lock(&server.st).stale.is_some());
        server.flush(true);
        assert!(stored(&dir, "b")["last_used"].as_u64().is_some());
        assert_eq!(files(&dir), ["keys.json"]);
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
