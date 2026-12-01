//! A certificate of a public authority for the server's name, obtained and renewed by itself
//! (docs/server.md, "A trusted certificate").
//!
//! When a listener serves the machine's public port 443 or 80 ([`super::tls::ListenSpec`]), the
//! server asks an ACME certificate authority (RFC 8555; Let's Encrypt by default) for a
//! certificate for one name: `tls_name` when the user has a name of their own, else the
//! g-dns.net name of the machine's public address ([`super::gdns`]). The authority checks that
//! the server holds the name by connecting to it: on port 443 with TLS-ALPN-01 (RFC 8737: a
//! handshake for the protocol `acme-tls/1`, answered with a certificate that carries the
//! challenge), on port 80 with HTTP-01 (a file under `/.well-known/acme-challenge/`). Both are
//! answered by the listeners themselves ([`super::http`]).
//!
//! The certificate, its key, the account key and what was asked when are kept in the state
//! directory (`acme/` in [`super::ServerOptions::tls_dir`], files readable by the user only),
//! one directory per authority. The certificate is reused across restarts and renewed at two
//! thirds of its life. The authority's budget is small and, for g-dns.net names, shared by
//! everyone who uses them, so the client holds back ([`next_attempt`]): a certificate is asked
//! for a name (the signing request sent, which is what the authority counts) at most once a day,
//! a failure doubles the wait before the next try (five minutes at first, a day at most), and
//! the authority's `Retry-After` is kept. Before anything is asked, the name is resolved and must
//! point at an address this machine believes is its own. While no certificate is held, the
//! self-signed one is served, and why is said once.
//!
//! Asking is agreeing to the authority's terms of service on the user's behalf: it is done
//! only for a server whose listener was declared public (or bound to port 443 or 80), the terms'
//! address is printed before the first request, and `--no-acme` turns it off.

use super::tls::{self, Bound, Identity, Tls, hex, now, write_private};
use super::{Api, gdns};
use anyhow::{Context, Result, anyhow, bail};
use purecrypto::ec::{BoxedEcdsaPrivateKey, CurveId};
use purecrypto::hash::{Sha256, sha256};
use purecrypto::rng::OsRng;
use purecrypto::tls::{Config, SigningKey};
use purecrypto::x509::extension::subject_alt_name;
use purecrypto::x509::{CertSigner, Certificate, CertificationRequest, DistinguishedName, Extension, GeneralName, Time, Validity};
use serde_json::{Value, json};
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

/// Let's Encrypt's directory: certificates browsers accept.
pub const LETS_ENCRYPT: &str = "https://acme-v02.api.letsencrypt.org/directory";
/// Let's Encrypt's staging directory: the same protocol and checks, certificates no browser
/// accepts, and limits high enough to try a setup.
pub const LETS_ENCRYPT_STAGING: &str = "https://acme-staging-v02.api.letsencrypt.org/directory";

/// A certificate is asked for one name at most once in this long.
pub(crate) const ONE_PER: u64 = 86_400;
/// The wait after a first failure; doubled by each one after, up to [`BACKOFF_MAX`].
pub(crate) const BACKOFF_FIRST: u64 = 300;
pub(crate) const BACKOFF_MAX: u64 = 86_400;
/// The longest an authorization or an order is waited for.
const PATIENCE: Duration = Duration::from_secs(90);

// ---- when to ask -----------------------------------------------------------------------------

/// When a certificate valid from `not_before` to `not_after` is renewed: at two thirds of its
/// life.
pub(crate) fn renew_at(not_before: u64, not_after: u64) -> u64 {
    not_before + not_after.saturating_sub(not_before) / 3 * 2
}

/// The wait after `failures` failures in a row: [`BACKOFF_FIRST`], doubled by each failure
/// after the first, at most [`BACKOFF_MAX`].
pub(crate) fn backoff(failures: u32) -> u64 {
    match failures {
        0 => 0,
        n => BACKOFF_FIRST.saturating_mul(1u64 << (n - 1).min(20)).min(BACKOFF_MAX),
    }
}

/// What is remembered of the requests for one name.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Record {
    /// When a certificate was last asked for (the signing request was sent: what the authority
    /// counts), whatever came of it.
    pub requested: u64,
    /// The failures since the last certificate, and when the last one was.
    pub failures: u32,
    pub failed: u64,
    /// The authority said not to come back before this time.
    pub retry_after: u64,
    pub error: Option<String>,
}

impl Record {
    fn from_json(v: &Value) -> Self {
        Self {
            requested: v["requested"].as_u64().unwrap_or(0),
            failures: v["failures"].as_u64().unwrap_or(0) as u32,
            failed: v["failed"].as_u64().unwrap_or(0),
            retry_after: v["retry_after"].as_u64().unwrap_or(0),
            error: v["error"].as_str().map(str::to_string),
        }
    }

    fn to_json(&self) -> Value {
        json!({
            "requested": self.requested,
            "failures": self.failures,
            "failed": self.failed,
            "retry_after": self.retry_after,
            "error": self.error,
        })
    }
}

/// When the authority may next be asked for a certificate for a name with this record:
/// `held` is the validity of the certificate held for it (None: none). Never before the
/// renewal time of a certificate held, the end of a failure's wait, the time the authority
/// gave, or a day after the last certificate was asked for.
pub(crate) fn next_attempt(record: &Record, held: Option<(u64, u64)>) -> u64 {
    let mut at = held.map_or(0, |(from, to)| renew_at(from, to));
    if record.failures > 0 {
        at = at.max(record.failed.saturating_add(backoff(record.failures)));
    }
    if record.requested > 0 {
        at = at.max(record.requested.saturating_add(ONE_PER));
    }
    at.max(record.retry_after)
}

/// The challenges the authority can check on these listeners, the preferred one first:
/// TLS-ALPN-01 needs the machine's public port 443, HTTP-01 its port 80.
pub(crate) fn challenge_kinds(listeners: &[Bound]) -> Vec<&'static str> {
    let mut out = Vec::new();
    if listeners.iter().any(|l| l.public == 443) {
        out.push("tls-alpn-01");
    }
    if listeners.iter().any(|l| l.public == 80) {
        out.push("http-01");
    }
    out
}

/// Whether a name that resolves to `resolved` points at this machine, whose addresses are
/// `own`: an error says why not, in words for the log.
pub(crate) fn points_here(name: &str, resolved: &[IpAddr], own: &std::collections::BTreeSet<IpAddr>) -> Result<()> {
    if resolved.is_empty() {
        bail!("{name} does not resolve");
    }
    if resolved.iter().any(|a| own.contains(&tls::canonical(*a))) {
        return Ok(());
    }
    let list = resolved.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", ");
    bail!("{name} resolves to {list}, which this server does not know as an address of its own (--public-ip ADDR says that it is)")
}

/// Whether an ACME directory is on this machine (a test authority): plain HTTP is accepted
/// for it, and names the Internet does not know.
fn local_directory(url: &str) -> bool {
    let rest = url.strip_prefix("http://").or_else(|| url.strip_prefix("https://")).unwrap_or(url);
    let authority = rest.split('/').next().unwrap_or_default();
    let host = tls::split_host(authority).0;
    host.eq_ignore_ascii_case("localhost") || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

// ---- JOSE ------------------------------------------------------------------------------------

/// Base64 with the URL-safe alphabet and no padding (RFC 4648 §5).
pub(crate) fn b64url(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let n = (chunk[0] as u32) << 16 | (*chunk.get(1).unwrap_or(&0) as u32) << 8 | *chunk.get(2).unwrap_or(&0) as u32;
        for i in 0..chunk.len() + 1 {
            out.push(A[(n >> (18 - 6 * i) & 63) as usize] as char);
        }
    }
    out
}

/// The public half of an account key as a JWK, its members in the order of RFC 7638 (so that
/// its SHA-256 is the key's thumbprint).
fn jwk(key: &BoxedEcdsaPrivateKey) -> Result<String> {
    let point = key.public_key().to_sec1();
    if point.len() != 65 || point[0] != 4 {
        bail!("the account key is not a P-256 key");
    }
    Ok(format!(
        r#"{{"crv":"P-256","kty":"EC","x":"{}","y":"{}"}}"#,
        b64url(&point[1..33]),
        b64url(&point[33..])
    ))
}

/// A challenge's key authorization (RFC 8555 §8.1): the token and the account key's thumbprint.
fn key_authorization(key: &BoxedEcdsaPrivateKey, token: &str) -> Result<String> {
    Ok(format!("{token}.{}", b64url(&sha256(jwk(key)?.as_bytes()))))
}

/// A request body: `payload` signed with the account key (ES256, flattened JWS), for `url` and
/// with `nonce`; the key is named by the account's URL `kid`, or shown itself before there is one.
fn jws(key: &BoxedEcdsaPrivateKey, kid: Option<&str>, nonce: &str, url: &str, payload: &str) -> Result<String> {
    let mut protected = json!({"alg": "ES256", "nonce": nonce, "url": url});
    match kid {
        Some(k) => protected["kid"] = json!(k),
        None => protected["jwk"] = serde_json::from_str(&jwk(key)?)?,
    }
    let protected = b64url(protected.to_string().as_bytes());
    let payload = b64url(payload.as_bytes());
    let signature = key
        .sign::<Sha256>(format!("{protected}.{payload}").as_bytes())
        .map_err(|_| anyhow!("cannot sign with the account key"))?
        .to_bytes(CurveId::P256);
    Ok(json!({"protected": protected, "payload": payload, "signature": b64url(&signature)}).to_string())
}

// ---- the protocol ----------------------------------------------------------------------------

/// Why a request for a certificate failed.
#[derive(Debug)]
pub(crate) struct Failure {
    pub message: String,
    /// The authority said to wait this many seconds.
    pub retry_after: Option<u64>,
    /// A certificate had been asked for (the signing request was sent) when it failed.
    pub requested: bool,
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl From<anyhow::Error> for Failure {
    fn from(e: anyhow::Error) -> Self {
        Failure {
            message: format!("{e:#}"),
            retry_after: None,
            requested: false,
        }
    }
}

struct Reply {
    status: u16,
    body: Vec<u8>,
    location: Option<String>,
    retry_after: Option<u64>,
}

impl Reply {
    fn json(&self) -> Result<Value> {
        serde_json::from_slice(&self.body).context("the authority's answer is not JSON")
    }

    /// The answer as an error (an RFC 7807 problem document's detail when it is one).
    fn failure(&self, doing: &str) -> Failure {
        let v = self.json().unwrap_or(Value::Null);
        let detail = v["detail"]
            .as_str()
            .map(str::to_string)
            .unwrap_or_else(|| String::from_utf8_lossy(&self.body).chars().take(300).collect());
        let kind = v["type"].as_str().and_then(|t| t.rsplit(':').next()).unwrap_or_default();
        Failure {
            message: format!("{doing}: the authority answered {} {kind}: {detail}", self.status),
            retry_after: self.retry_after,
            requested: false,
        }
    }
}

/// A certificate as the authority issued it.
pub(crate) struct Issued {
    pub chain_pem: String,
    pub key_pem: String,
}

/// An ACME client for one account at one authority.
struct Client {
    key: BoxedEcdsaPrivateKey,
    new_nonce: String,
    new_account: String,
    new_order: String,
    terms: Option<String>,
    /// The account's URL, once it is registered.
    kid: Option<String>,
    nonce: Option<String>,
}

fn http(method: &str, url: &str, body: Option<String>) -> Result<(Reply, Option<String>)> {
    let mut r = rsurl::Request::new(method, url)
        .map_err(|e| anyhow!("{url}: {e}"))?
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(Some(Duration::from_secs(30)))
        .max_time(Duration::from_secs(60))
        .header("User-Agent", concat!("oxinfer/", env!("CARGO_PKG_VERSION")));
    if let Some(b) = body {
        r = r.header("Content-Type", "application/jose+json").body(b.into_bytes());
    }
    let resp = r.send().map_err(|e| anyhow!("{url}: {e}"))?;
    let retry_after = resp.header("retry-after").and_then(|v| v.trim().parse::<u64>().ok());
    Ok((
        Reply {
            status: resp.status,
            location: resp.header("location").map(str::to_string),
            retry_after,
            body: resp.body.clone(),
        },
        resp.header("replay-nonce").map(str::to_string),
    ))
}

impl Client {
    /// Reads the authority's directory. Its address must be `https://` (what is signed and
    /// posted goes where the directory says), except on this machine.
    fn new(directory: &str, key: BoxedEcdsaPrivateKey, kid: Option<String>) -> Result<Client> {
        if !(directory.starts_with("https://") || (directory.starts_with("http://") && local_directory(directory))) {
            bail!("the ACME directory must be an https:// address (got {directory})");
        }
        let (reply, _) = http("GET", directory, None)?;
        if reply.status != 200 {
            bail!("{directory}: the authority answered {}", reply.status);
        }
        let v = reply.json()?;
        let field = |k: &str| v[k].as_str().map(str::to_string).with_context(|| format!("{directory}: no {k}"));
        Ok(Client {
            key,
            new_nonce: field("newNonce")?,
            new_account: field("newAccount")?,
            new_order: field("newOrder")?,
            terms: v["meta"]["termsOfService"].as_str().map(str::to_string),
            kid,
            nonce: None,
        })
    }

    /// A signed POST (`payload`: the JSON to send, empty for a POST-as-GET); a refused nonce
    /// is replaced once.
    fn post(&mut self, url: &str, payload: &str) -> Result<Reply> {
        for attempt in 0..2 {
            let nonce = match self.nonce.take() {
                Some(n) => n,
                None => http("HEAD", &self.new_nonce, None)?.1.context("the authority gave no nonce")?,
            };
            let body = jws(&self.key, self.kid.as_deref(), &nonce, url, payload)?;
            let (reply, next) = http("POST", url, Some(body))?;
            self.nonce = next;
            let bad_nonce = reply.status == 400
                && reply
                    .json()
                    .is_ok_and(|v| v["type"].as_str().is_some_and(|t| t.ends_with(":badNonce")));
            if !(bad_nonce && attempt == 0) {
                return Ok(reply);
            }
        }
        unreachable!("the second attempt returns")
    }

    /// Registers the account (or finds the one this key has), agreeing to the terms of service.
    fn account(&mut self) -> std::result::Result<(), Failure> {
        if self.kid.is_some() {
            return Ok(());
        }
        let url = self.new_account.clone();
        let reply = self.post(&url, r#"{"termsOfServiceAgreed":true}"#)?;
        if reply.status >= 300 {
            return Err(reply.failure("the account"));
        }
        self.kid = Some(reply.location.clone().context("the authority gave the account no address")?);
        Ok(())
    }

    /// Polls `url` until its `status` is `wanted`; an `invalid` one, or [`PATIENCE`] spent, fails.
    fn wait_for(&mut self, url: &str, wanted: &[&str], what: &str) -> std::result::Result<Value, Failure> {
        let t0 = std::time::Instant::now();
        let mut pause = Duration::from_millis(250);
        loop {
            let reply = self.post(url, "")?;
            if reply.status >= 300 {
                return Err(reply.failure(what));
            }
            let v = reply.json()?;
            let status = v["status"].as_str().unwrap_or_default().to_string();
            if wanted.contains(&status.as_str()) {
                return Ok(v);
            }
            if status == "invalid" {
                // The reason is in the challenges (an authorization) or the order itself.
                let why = v["challenges"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .chain(std::iter::once(&v))
                    .find_map(|c| c["error"]["detail"].as_str())
                    .unwrap_or("no reason given");
                return Err(Failure {
                    message: format!("{what}: the authority's check failed: {why}"),
                    retry_after: reply.retry_after,
                    requested: false,
                });
            }
            if t0.elapsed() > PATIENCE {
                return Err(anyhow!("{what}: still {status:?} after {} s", PATIENCE.as_secs()).into());
            }
            std::thread::sleep(reply.retry_after.map_or(pause, |s| Duration::from_secs(s.clamp(1, 15))));
            pause = (pause * 2).min(Duration::from_secs(3));
        }
    }

    /// Obtains a certificate for `name`, answering one of the challenges `kinds` through `tls`.
    fn issue(&mut self, name: &str, kinds: &[&'static str], tls: &Tls) -> std::result::Result<Issued, Failure> {
        self.account()?;
        let requested = |mut f: Failure| {
            f.requested = true;
            f
        };
        let url = self.new_order.clone();
        let reply = self.post(&url, &json!({"identifiers": [{"type": "dns", "value": name}]}).to_string())?;
        if reply.status >= 300 {
            return Err(reply.failure("the order"));
        }
        let order_url = reply.location.clone().context("the authority gave the order no address")?;
        let order = reply.json()?;
        for authz in order["authorizations"].as_array().into_iter().flatten().filter_map(Value::as_str) {
            self.authorize(authz, name, kinds, tls)?;
        }
        let ready = self.wait_for(&order_url, &["ready", "valid"], "the order")?;
        let key = BoxedEcdsaPrivateKey::generate(CurveId::P256, &mut OsRng);
        let csr = CertificationRequest::create(&CertSigner::Ecdsa(&key), &DistinguishedName::common_name(name), &[name])
            .map_err(|e| anyhow!("the certificate request: {e:?}"))?;
        if ready["status"] != "valid" {
            let finalize = ready["finalize"]
                .as_str()
                .or(order["finalize"].as_str())
                .context("the order has no finalize address")?
                .to_string();
            // From here a certificate was asked for (the authority counts it): once a day for
            // a name, whatever comes of it.
            let reply = self
                .post(&finalize, &json!({"csr": b64url(csr.to_der())}).to_string())
                .map_err(|e| requested(e.into()))?;
            if reply.status >= 300 {
                return Err(requested(reply.failure("the certificate request")));
            }
        }
        let done = self.wait_for(&order_url, &["valid"], "the certificate").map_err(requested)?;
        let cert_url = done["certificate"]
            .as_str()
            .context("the order is valid and names no certificate")
            .map_err(|e| requested(e.into()))?
            .to_string();
        let reply = self.post(&cert_url, "").map_err(|e| requested(e.into()))?;
        if reply.status >= 300 {
            return Err(requested(reply.failure("the certificate")));
        }
        let chain_pem = String::from_utf8(reply.body).map_err(|_| requested(anyhow!("the certificate is not PEM text").into()))?;
        Ok(Issued {
            chain_pem,
            key_pem: key.to_sec1_pem(),
        })
    }

    /// Answers one authorization: the first of `kinds` the authority offers.
    fn authorize(&mut self, url: &str, name: &str, kinds: &[&'static str], tls: &Tls) -> std::result::Result<(), Failure> {
        let reply = self.post(url, "")?;
        if reply.status >= 300 {
            return Err(reply.failure("the authorization"));
        }
        let authz = reply.json()?;
        if authz["status"] == "valid" {
            return Ok(());
        }
        let offered: Vec<&Value> = authz["challenges"].as_array().into_iter().flatten().collect();
        let (kind, challenge) = kinds
            .iter()
            .find_map(|k| offered.iter().find(|c| c["type"] == *k).map(|c| (*k, *c)))
            .with_context(|| {
                format!(
                    "the authority offers none of the checks this server can answer ({}; offered: {})",
                    kinds.join(", "),
                    offered.iter().filter_map(|c| c["type"].as_str()).collect::<Vec<_>>().join(", ")
                )
            })?;
        let token = challenge["token"].as_str().context("a challenge without a token")?.to_string();
        // (The token goes into a path: RFC 8555 §8.3 gives it the base64url alphabet.)
        if token.is_empty() || !token.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
            return Err(anyhow!("a challenge with a malformed token").into());
        }
        let challenge_url = challenge["url"].as_str().context("a challenge without an address")?.to_string();
        let key_auth = key_authorization(&self.key, &token)?;
        match kind {
            "tls-alpn-01" => tls.set_alpn01(name, Some(Arc::new(alpn_config(name, &sha256(key_auth.as_bytes()))?))),
            _ => tls.set_http01(&token, Some(&key_auth)),
        }
        let result = (|| {
            let reply = self.post(&challenge_url, "{}")?;
            if reply.status >= 300 {
                return Err(reply.failure("the challenge"));
            }
            self.wait_for(url, &["valid"], &format!("the {kind} check of {name}")).map(|_| ())
        })();
        match kind {
            "tls-alpn-01" => tls.set_alpn01(name, None),
            _ => tls.set_http01(&token, None),
        }
        result
    }
}

/// The TLS configuration that answers a TLS-ALPN-01 challenge for `name` (RFC 8737 §3): the
/// protocol `acme-tls/1`, and a self-signed certificate for the name with the critical
/// `id-pe-acmeIdentifier` extension holding `digest`, the SHA-256 of the key authorization.
pub(crate) fn alpn_config(name: &str, digest: &[u8; 32]) -> Result<Config> {
    let key = BoxedEcdsaPrivateKey::generate(CurveId::P256, &mut OsRng);
    let at = now();
    let validity = Validity::new(Time::from_unix(at.saturating_sub(3600)), Time::from_unix(at + 7 * 86_400));
    // (The extension's value is an OCTET STRING of the digest.)
    let mut value = vec![0x04, 0x20];
    value.extend_from_slice(digest);
    let extensions = [
        subject_alt_name(&[GeneralName::Dns(name.to_string())]),
        Extension {
            oid: vec![1, 3, 6, 1, 5, 5, 7, 1, 31],
            critical: true,
            value,
        },
    ];
    let cert = Certificate::self_signed_with_extensions(
        &CertSigner::Ecdsa(&key),
        &DistinguishedName::common_name(name),
        &validity,
        1,
        &extensions,
    )
    .map_err(|e| anyhow!("the challenge certificate: {e:?}"))?;
    Ok(Config::builder()
        .rng(Arc::new(OsRng))
        .tls_only()
        .identity(vec![cert.to_der().to_vec()], SigningKey::Ecdsa(key))
        .alpn(vec![b"acme-tls/1".to_vec()])
        .build())
}

// ---- the state directory ---------------------------------------------------------------------

/// What is kept for one authority: `acme/<8 hex digits of its directory's SHA-256>/` in the
/// TLS state directory.
struct Store {
    dir: PathBuf,
}

impl Store {
    fn open(tls_dir: &Path, directory: &str) -> Result<Store> {
        let dir = tls_dir.join("acme").join(&hex(&sha256(directory.as_bytes()))[..8]);
        crate::snapshot::private_dir(tls_dir)?;
        crate::snapshot::private_dir(&tls_dir.join("acme"))?;
        crate::snapshot::private_dir(&dir)?;
        Ok(Store { dir })
    }

    fn read(&self, file: &str) -> Option<String> {
        std::fs::read_to_string(self.dir.join(file)).ok()
    }

    fn state(&self) -> Value {
        self.read("state.json")
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({}))
    }

    /// The account key (made and kept on first use) and the account's URL when it is registered.
    fn account(&self) -> Result<(BoxedEcdsaPrivateKey, Option<String>)> {
        if let Some(pem) = self.read("account.key")
            && let Ok(key) = BoxedEcdsaPrivateKey::from_sec1_pem(&pem)
        {
            return Ok((key, self.state()["account"].as_str().map(str::to_string)));
        }
        let key = BoxedEcdsaPrivateKey::generate(CurveId::P256, &mut OsRng);
        write_private(&self.dir.join("account.key"), key.to_sec1_pem().as_bytes())?;
        Ok((key, None))
    }

    fn record(&self, name: &str) -> Record {
        Record::from_json(&self.state()["names"][name])
    }

    fn save(&self, directory: &str, account: Option<&str>, name: &str, record: &Record) -> Result<()> {
        let mut v = self.state();
        v["directory"] = json!(directory);
        if let Some(a) = account {
            v["account"] = json!(a);
        }
        if !v["names"].is_object() {
            v["names"] = json!({});
        }
        v["names"][name] = record.to_json();
        write_private(&self.dir.join("state.json"), serde_json::to_string_pretty(&v)?.as_bytes())
    }

    /// The certificate kept for `name`, when it is for that name.
    fn certificate(&self, name: &str) -> Option<Identity> {
        let id = Identity::from_pem(&self.read(&format!("{name}.crt"))?, &self.read(&format!("{name}.key"))?).ok()?;
        id.covers(name).then_some(id)
    }

    fn keep(&self, name: &str, issued: &Issued) -> Result<()> {
        write_private(&self.dir.join(format!("{name}.key")), issued.key_pem.as_bytes())?;
        write_private(&self.dir.join(format!("{name}.crt")), issued.chain_pem.as_bytes())
    }
}

// ---- the manager -----------------------------------------------------------------------------

/// A name the files of the state directory may be called by, and a certificate asked for.
fn file_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 253
        && !name.starts_with('.')
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
}

struct Manager {
    tls: Weak<Tls>,
    api: Weak<Api>,
    directory: String,
    kinds: Vec<&'static str>,
    log: bool,
    /// What was last said, not to say it again.
    said: Option<String>,
    /// The name whose certificate is served.
    serving: Option<String>,
}

impl Manager {
    fn say(&mut self, msg: String) {
        if self.said.as_deref() != Some(&msg) {
            if self.log {
                eprintln!("[ACME: {msg}]");
            }
            self.said = Some(msg);
        }
    }

    /// The name to certify: `tls_name`, else the g-dns.net name of the public address.
    fn name(&self, tls: &Tls, observed: &[IpAddr]) -> Result<String> {
        if let Some(n) = &tls.name {
            if !file_name(n) || (!n.contains('.') && !local_directory(&self.directory)) || n.parse::<IpAddr>().is_ok() {
                bail!("--tls-name {n}: not a DNS name a certificate can be asked for");
            }
            return Ok(n.clone());
        }
        let ip = tls::public_address(tls.public_ip, &tls.listeners, observed).context(
            "this machine's public address is not known (no listener is bound to one, and no member of a cluster saw one): \
             give it with --public-ip ADDR, or a name of your own with --tls-name NAME. No certificate is asked for; the self-signed one is served",
        )?;
        Ok(gdns::name(ip))
    }

    /// One look: serves the certificate kept, asks for one when it is time. The time of the next
    /// look.
    fn step(&mut self) -> Option<u64> {
        let (tls, api) = (self.tls.upgrade()?, self.api.upgrade()?);
        let at = now();
        let observed = api.cluster.observed_addrs();
        tls.set_observed(observed.clone());
        let (directory, kinds) = (self.directory.clone(), self.kinds.clone());
        let status = |state: &str, name: Option<&str>, record: Option<&Record>, next: Option<u64>| {
            *tls.acme.lock().unwrap_or_else(|e| e.into_inner()) = json!({
                "directory": directory,
                "name": name,
                "state": state,
                "challenges": kinds,
                "error": record.and_then(|r| r.error.clone()),
                "next_attempt": next,
            });
        };
        let name = match self.name(&tls, &observed) {
            Ok(n) => n,
            Err(e) => {
                status("no_name", None, None, None);
                self.say(format!("{e:#}"));
                return Some(at + 60);
            }
        };
        let store = match Store::open(tls.dir()?, &self.directory) {
            Ok(s) => s,
            Err(e) => {
                self.say(format!("the state directory cannot be used ({e:#}): no certificate is asked for"));
                return Some(at + 3600);
            }
        };
        // The certificate kept from before, while it is valid.
        let held = store.certificate(&name).filter(|c| at < c.not_after);
        let validity = held.as_ref().map(|c| (c.not_before, c.not_after));
        match held {
            Some(c) if self.serving.as_deref() != Some(&name) => {
                if self.log {
                    eprintln!(
                        "[ACME: serving the certificate kept for {name} (valid until {}, SHA-256 {})]",
                        Time::from_unix(c.not_after).as_str(),
                        tls::colons(&c.cert_sha256)
                    );
                }
                tls.set_trusted(Some((name.clone(), c)));
                self.serving = Some(name.clone());
            }
            Some(_) => {}
            None => {
                if self.serving.take().is_some() {
                    tls.set_trusted(None);
                }
            }
        }
        let mut record = store.record(&name);
        let due = next_attempt(&record, validity);
        if at < due {
            status(
                if validity.is_some() { "valid" } else { "waiting" },
                Some(&name),
                Some(&record),
                Some(due),
            );
            return Some(due.min(at + 3600));
        }
        // Before the authority is asked: the name must lead here.
        let resolved: Vec<IpAddr> = std::net::ToSocketAddrs::to_socket_addrs(&(name.as_str(), 443))
            .map(|a| a.map(|a| a.ip()).collect())
            .unwrap_or_default();
        let mut own = tls.own_addrs();
        own.extend(tls::public_address(tls.public_ip, &tls.listeners, &observed));
        let leads_here = points_here(&name, &resolved, &own).and_then(|_| {
            if !local_directory(&self.directory) && !resolved.iter().any(|a| tls::is_public(*a)) {
                bail!("{name} resolves to an address the Internet cannot reach");
            }
            Ok(())
        });
        if let Err(e) = leads_here {
            // (Nothing was asked: nothing to hold back for, beyond not looking it up at once.)
            status("no_route", Some(&name), Some(&record), Some(at + BACKOFF_FIRST));
            self.say(format!(
                "no certificate is asked for {name}: {e:#}. The {} certificate is served; looked at again in {} min",
                if validity.is_some() { "one held" } else { "self-signed" },
                BACKOFF_FIRST / 60
            ));
            return Some(at + BACKOFF_FIRST);
        }
        match self.request(&store, &name, &tls) {
            Ok(id) => {
                record = Record {
                    requested: at,
                    ..Default::default()
                };
                if self.log {
                    eprintln!(
                        "[ACME: a certificate for {name} was issued (valid until {}, SHA-256 {}): https://{name} is served with it]",
                        Time::from_unix(id.not_after).as_str(),
                        tls::colons(&id.cert_sha256)
                    );
                }
                self.said = None;
                tls.set_trusted(Some((name.clone(), id)));
                self.serving = Some(name.clone());
            }
            Err(f) => {
                record.failures += 1;
                record.failed = at;
                if f.requested {
                    record.requested = at;
                }
                if let Some(s) = f.retry_after {
                    record.retry_after = at.saturating_add(s);
                }
                record.error = Some(f.message.clone());
                let next = next_attempt(&record, validity);
                self.say(format!(
                    "no certificate for {name}: {}. The {} certificate is served; next try in {} min",
                    f.message,
                    if validity.is_some() { "one held" } else { "self-signed" },
                    next.saturating_sub(at).div_ceil(60)
                ));
            }
        }
        let account = store.state()["account"].as_str().map(str::to_string);
        if let Err(e) = store.save(&self.directory, account.as_deref(), &name, &record) {
            // (What was asked cannot be remembered: nothing more is asked by this process.)
            self.say(format!("the state cannot be written ({e:#}): no more certificate is asked for"));
            return None;
        }
        let validity = tls.trusted().filter(|(n, _)| *n == name).map(|(_, c)| (c.not_before, c.not_after));
        let next = next_attempt(&record, validity);
        status(
            if record.failures > 0 { "failed" } else { "valid" },
            Some(&name),
            Some(&record),
            Some(next),
        );
        Some(next.min(at + 3600).max(at + 60))
    }

    /// Asks the authority for a certificate for `name`, and keeps it.
    fn request(&mut self, store: &Store, name: &str, tls: &Tls) -> std::result::Result<Identity, Failure> {
        let (key, kid) = store.account()?;
        let mut client = Client::new(&self.directory, key, kid)?;
        if self.log {
            eprintln!(
                "[ACME: asking {} for a certificate for {name} (checked by the authority with {} on this server's public port {}). \
                 Asking is agreeing to its terms of service: {}. --no-acme turns this off]",
                self.directory,
                self.kinds.join(" or "),
                if self.kinds[0] == "tls-alpn-01" { 443 } else { 80 },
                client.terms.as_deref().unwrap_or("(the authority names none)"),
            );
        }
        let had = client.kid.clone();
        let issued = client.issue(name, &self.kinds, tls);
        // The account's address, as soon as there is one.
        if client.kid != had {
            store.save(&self.directory, client.kid.as_deref(), name, &store.record(name))?;
        }
        let issued = issued?;
        let requested = |e: anyhow::Error| Failure {
            requested: true,
            ..Failure::from(e)
        };
        let id = Identity::from_pem(&issued.chain_pem, &issued.key_pem)
            .context("the certificate the authority issued")
            .map_err(requested)?;
        if !id.covers(name) {
            return Err(requested(anyhow!("the certificate the authority issued is not for {name}")));
        }
        store.keep(name, &issued).map_err(requested)?;
        Ok(id)
    }
}

/// Starts the certificate authority's client for a server whose listeners are up, when there is
/// something for it to do: TLS on, no certificate of the user's, `acme` on, and a listener that
/// serves public port 443 or 80.
pub(crate) fn spawn(api: &Arc<Api>, tls: &Arc<Tls>, shutdown: &Arc<AtomicBool>) {
    let o = api.options();
    let kinds = challenge_kinds(&tls.listeners);
    if !o.acme || !tls.enabled() || tls.user_certificate() || kinds.is_empty() {
        return;
    }
    if tls.dir().is_none() {
        if o.log {
            eprintln!("[ACME: no state directory (tls_dir none) to keep a certificate in: none is asked for]");
        }
        return;
    }
    let mut m = Manager {
        tls: Arc::downgrade(tls),
        api: Arc::downgrade(api),
        directory: o.acme_directory.clone().unwrap_or_else(|| LETS_ENCRYPT.to_string()),
        kinds,
        log: o.log,
        said: None,
        serving: None,
    };
    let stop = shutdown.clone();
    let _ = std::thread::Builder::new().name("oxinfer-acme".into()).spawn(move || {
        // (The listeners are up; a moment for the cluster to say where it sees this machine.)
        let mut next = now() + 1;
        loop {
            std::thread::sleep(Duration::from_millis(250));
            if stop.load(Ordering::Relaxed) || m.tls.strong_count() == 0 {
                break;
            }
            if now() < next {
                continue;
            }
            match m.step() {
                Some(at) => next = at.max(now() + 1),
                None => break,
            }
        }
    });
}

#[cfg(test)]
#[path = "acme_tests.rs"]
mod tests;
