//! HTTPS on the HTTP port (docs/server.md, "HTTPS").
//!
//! Every listener of the server takes TLS and plain HTTP on the same port: a connection whose
//! first byte is a TLS handshake record is served over TLS, any other as before
//! ([`super::http`]). What this module holds is everything about that TLS but the sockets:
//!
//! - the certificate: the user's own (`tls_cert` / `tls_key`), or a self-signed one made on
//!   first use and kept in the state directory ([`super::ServerOptions::tls_dir`]), for the
//!   names and addresses clients may know this machine by (`Tls::wanted_names`), made again
//!   when that set grows or the certificate nears its end; and beside it the certificate of a
//!   public authority for one name, when one is held;
//! - which clients are local ([`is_local`]) and what a plain-HTTP request from another gets
//!   (`Tls::plain_http`): a redirect to `https://` for a page, a refusal for anything else.
//! - the challenges of the certificate authority that are answered on the listeners.

use anyhow::{Context, Result, anyhow, bail};
use purecrypto::ec::{BoxedEcdsaPrivateKey, CurveId};
use purecrypto::hash::sha256;
use purecrypto::rng::{OsRng, RngCore};
use purecrypto::x509::extension::{basic_constraints, extended_key_usage, key_usage, subject_alt_name};
use purecrypto::x509::{CertSigner, Certificate, DistinguishedName, GeneralName, KeyUsageBits, Time, Validity};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

/// How long a self-signed certificate is valid: under the 398 days browsers accept.
const VALID_DAYS: u64 = 397;
/// A self-signed certificate is made again this long before its end.
const RENEW_BEFORE: u64 = 30 * 86_400;
/// The most names a self-signed certificate carries.
const MAX_NAMES: usize = 100;
/// `Strict-Transport-Security` for the name a public authority certified (a day: the name is
/// an address's, which may change hands).
pub(crate) const HSTS: &str = "max-age=86400";
/// Where a certificate authority fetches the answer to an HTTP-01 challenge.
pub(crate) const CHALLENGE_PATH: &str = "/.well-known/acme-challenge/";

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// [`super::ServerOptions::tls_dir`]'s default: `tls` beside the prompt cache's default
/// directory (`~/.cache/oxinfer/tls`).
pub fn default_dir() -> PathBuf {
    let pc = crate::snapshot::default_dir();
    pc.parent().map_or_else(|| pc.join("tls"), |p| p.join("tls"))
}

// ---- addresses -------------------------------------------------------------------------------

/// `ip`, an IPv4-mapped IPv6 address as the IPv4 address it is.
pub fn canonical(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(a) => a.to_ipv4_mapped().map_or(ip, IpAddr::V4),
        v4 => v4,
    }
}

/// Whether an address is a local one by its range: loopback, the private networks of RFC 1918,
/// link-local (169.254/16, fe80::/10), carrier-grade NAT (100.64/10) and IPv6 unique local
/// addresses (fc00::/7). Clients at such addresses are served plain HTTP; so are the machine's
/// own addresses (`Tls::is_local`).
pub fn is_local(ip: IpAddr) -> bool {
    match canonical(ip) {
        IpAddr::V4(a) => {
            let o = a.octets();
            a.is_loopback() || a.is_private() || a.is_link_local() || (o[0] == 100 && o[1] & 0xc0 == 64)
        }
        IpAddr::V6(a) => {
            let s = a.segments()[0];
            a.is_loopback() || s & 0xfe00 == 0xfc00 || s & 0xffc0 == 0xfe80
        }
    }
}

/// Whether an address can be one the Internet reaches this machine at: not local, not
/// unspecified, not multicast or broadcast.
pub fn is_public(ip: IpAddr) -> bool {
    let ip = canonical(ip);
    !(is_local(ip) || ip.is_unspecified() || ip.is_multicast() || matches!(ip, IpAddr::V4(a) if a.is_broadcast() || a.octets()[0] == 0))
}

/// The host of a `Host` header or a `HOST:PORT` (brackets of an IPv6 literal dropped), and its
/// port when it has one.
pub(crate) fn split_host(authority: &str) -> (&str, Option<u16>) {
    if let Some(rest) = authority.strip_prefix('[') {
        let (host, after) = rest.split_once(']').unwrap_or((rest, ""));
        return (host, after.strip_prefix(':').and_then(|p| p.parse().ok()));
    }
    match authority.rsplit_once(':') {
        Some((h, p)) if !h.contains(':') && !p.is_empty() && p.bytes().all(|c| c.is_ascii_digit()) => (h, p.parse().ok()),
        _ => (authority, None),
    }
}

/// `HOST:PORT` for a URL (an IPv6 literal in brackets; no port when it is 443).
fn authority(host: &str, port: u16) -> String {
    let host = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_string()
    };
    if port == 443 { host } else { format!("{host}:{port}") }
}

/// Whether `s` may be put in a `Location` header as a host: the characters of a name or an
/// address literal and nothing else.
fn clean_host(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 255
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b':' | b'[' | b']' | b'_'))
}

/// Whether `s` is a DNS name a certificate may carry.
fn dns_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 253
        && s.split('.')
            .all(|l| !l.is_empty() && l.len() <= 63 && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
}

// ---- fingerprints ----------------------------------------------------------------------------

pub(crate) fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// A SHA-256 fingerprint as browsers show it: `AB:CD:...`.
pub fn colons(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02X}")).collect::<Vec<_>>().join(":")
}

/// Parses a SHA-256 fingerprint: 64 hexadecimal digits, with or without colons or spaces, in
/// either case, `sha256:` in front accepted.
pub fn parse_fingerprint(s: &str) -> Result<[u8; 32]> {
    let t = s.trim();
    let t = t
        .strip_prefix("sha256:")
        .or_else(|| t.strip_prefix("SHA256:"))
        .or_else(|| t.strip_prefix("sha256="))
        .unwrap_or(t);
    let digits: String = t.chars().filter(|c| !matches!(c, ':' | ' ' | '-')).collect();
    let mut out = [0u8; 32];
    if digits.len() != 64 || !digits.is_ascii() {
        bail!("fingerprint {s:?}: expected the certificate's SHA-256, 64 hexadecimal digits (colons allowed)");
    }
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&digits[i * 2..i * 2 + 2], 16)
            .map_err(|_| anyhow!("fingerprint {s:?}: expected the certificate's SHA-256, 64 hexadecimal digits (colons allowed)"))?;
    }
    Ok(out)
}

/// The SHA-256 of a certificate (DER) and of its public key (the `SubjectPublicKeyInfo`): the
/// second stays the same when a certificate is made again for the same key.
pub(crate) fn fingerprints(der: &[u8]) -> Result<([u8; 32], [u8; 32])> {
    let cert = Certificate::from_der(der.to_vec()).map_err(|e| anyhow!("certificate: {e:?}"))?;
    let spki = cert.spki_der().map_err(|e| anyhow!("certificate: {e:?}"))?;
    Ok((sha256(der), sha256(spki)))
}

// ---- files -----------------------------------------------------------------------------------

/// Writes `data` to `path` readable by the user only, through a temporary file renamed into
/// place.
pub(crate) fn write_private(path: &Path, data: &[u8]) -> Result<()> {
    static WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let tmp = path.with_file_name(format!(".{name}.{}.{n}.tmp", std::process::id()));
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create(true).truncate(true);
    #[cfg(any(unix, target_os = "fullrust"))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    let mut f = o.open(&tmp).with_context(|| format!("write {}", tmp.display()))?;
    #[cfg(any(unix, target_os = "fullrust"))]
    {
        use std::os::unix::fs::PermissionsExt;
        f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    let r = std::io::Write::write_all(&mut f, data).and_then(|_| f.sync_all());
    drop(f);
    if let Err(e) = r.and_then(|_| std::fs::rename(&tmp, path)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("write {}", path.display()));
    }
    Ok(())
}

fn read_opt(path: &Path) -> Result<Option<String>> {
    match std::fs::read_to_string(path) {
        Ok(t) => Ok(Some(t)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("read {}", path.display())),
    }
}

/// The certificates of a PEM text, each as its own PEM block.
pub(crate) fn pem_certs(pem: &str) -> Vec<&str> {
    const BEGIN: &str = "-----BEGIN CERTIFICATE-----";
    const END: &str = "-----END CERTIFICATE-----";
    let (mut out, mut rest) = (Vec::new(), pem);
    while let Some(b) = rest.find(BEGIN) {
        let Some(e) = rest[b..].find(END) else { break };
        out.push(&rest[b..b + e + END.len()]);
        rest = &rest[b + e + END.len()..];
    }
    out
}

// ---- a certificate and its key ---------------------------------------------------------------

/// A certificate chain with its key, ready to serve.
pub(crate) struct Identity {
    pub acceptor: httpsd::tls::TlsAcceptor,
    /// The leaf's SHA-256, and its public key's.
    pub cert_sha256: [u8; 32],
    pub key_sha256: [u8; 32],
    pub not_before: u64,
    pub not_after: u64,
    /// The names and addresses the leaf is for.
    pub names: BTreeSet<String>,
    /// Signed by itself (not by an authority clients know).
    pub self_signed: bool,
}

impl Identity {
    /// From a PEM chain (leaf first) and a PEM key (PKCS#8, SEC1 or PKCS#1).
    pub fn from_pem(chain_pem: &str, key_pem: &str) -> Result<Identity> {
        let leaf_pem = pem_certs(chain_pem).into_iter().next().context("no certificate in the PEM text")?;
        let leaf = Certificate::from_pem(leaf_pem).map_err(|e| anyhow!("certificate: {e:?}"))?;
        let v = leaf.validity().map_err(|e| anyhow!("certificate: {e:?}"))?;
        let mut names: BTreeSet<String> = leaf
            .subject_alt_names()
            .map_err(|e| anyhow!("certificate: {e:?}"))?
            .into_iter()
            .map(|n| n.to_ascii_lowercase())
            .collect();
        for ip in leaf.subject_alt_ips().map_err(|e| anyhow!("certificate: {e:?}"))? {
            names.insert(match ip {
                purecrypto::x509::SanIp::V4(b) => IpAddr::from(b).to_string(),
                purecrypto::x509::SanIp::V6(b) => IpAddr::from(b).to_string(),
            });
        }
        let (cert_sha256, key_sha256) = fingerprints(leaf.to_der())?;
        let self_signed = match (leaf.issuer(), leaf.subject()) {
            (Ok(i), Ok(s)) => i == s,
            _ => false,
        };
        let acceptor = httpsd::tls::TlsAcceptor::from_pem(chain_pem, key_pem).map_err(|e| anyhow!("{e}"))?;
        Ok(Identity {
            acceptor,
            cert_sha256,
            key_sha256,
            not_before: v.not_before.to_unix(),
            not_after: v.not_after.to_unix(),
            names,
            self_signed,
        })
    }

    /// Whether the leaf is for `name` (a DNS name, with a `*.` wildcard matched, or an address).
    #[cfg(any(feature = "hf", test))]
    pub fn covers(&self, name: &str) -> bool {
        let name = name.to_ascii_lowercase();
        self.names.contains(&name)
            || name
                .split_once('.')
                .is_some_and(|(_, rest)| self.names.contains(&format!("*.{rest}")))
    }

    pub fn to_json(&self) -> Value {
        json!({
            "fingerprint": hex(&self.cert_sha256),
            "key_fingerprint": hex(&self.key_sha256),
            "self_signed": self.self_signed,
            "not_before": self.not_before,
            "not_after": self.not_after,
            "names": self.names,
        })
    }
}

/// A self-signed certificate for `names` (DNS names and addresses) and `key`, valid from an hour
/// before `at` for [`VALID_DAYS`].
pub(crate) fn self_signed(key: &BoxedEcdsaPrivateKey, names: &BTreeSet<String>, at: u64) -> Result<Certificate> {
    let general: Vec<GeneralName> = names
        .iter()
        .map(|n| match n.parse::<IpAddr>() {
            Ok(IpAddr::V4(a)) => GeneralName::IpV4(a.octets()),
            Ok(IpAddr::V6(a)) => GeneralName::IpV6(a.octets()),
            Err(_) => GeneralName::Dns(n.clone()),
        })
        .collect();
    if general.is_empty() {
        bail!("a certificate needs a name");
    }
    let subject = DistinguishedName::common_name(&format!("oxinfer {}", super::web::hostname().unwrap_or_else(|| "server".into())));
    let from = at.saturating_sub(3600);
    let validity = Validity::new(Time::from_unix(from), Time::from_unix(from + VALID_DAYS * 86_400));
    // (Positive, and not the same twice: browsers refuse two certificates of one issuer with
    // the same serial number.)
    let serial = OsRng.next_u64() >> 1 | 1;
    let extensions = [
        subject_alt_name(&general),
        basic_constraints(false, None),
        key_usage(KeyUsageBits::DIGITAL_SIGNATURE),
        // id-kp-serverAuth.
        extended_key_usage(&[&[1, 3, 6, 1, 5, 5, 7, 3, 1]]),
    ];
    Certificate::self_signed_with_extensions(&CertSigner::Ecdsa(key), &subject, &validity, serial, &extensions)
        .map_err(|e| anyhow!("self-signed certificate: {e:?}"))
}

/// The self-signed certificate of the state directory `dir` (None: of this process only) for
/// `wanted`: the one kept there when it is for the key kept there, covers `wanted` and is not
/// near its end at `at`; else a new one, for `wanted` and what the old one was for (so that a
/// name that comes and goes does not change the certificate each time). The key is made once
/// and kept: a new certificate has the same public key, and the same key fingerprint.
pub(crate) fn load_or_make(dir: Option<&Path>, wanted: &BTreeSet<String>, at: u64) -> Result<(Identity, bool)> {
    let Some(dir) = dir else {
        let key = BoxedEcdsaPrivateKey::generate(CurveId::P256, &mut OsRng);
        let cert = self_signed(&key, wanted, at)?;
        return Ok((Identity::from_pem(&cert.to_pem(), &key.to_sec1_pem())?, true));
    };
    crate::snapshot::private_dir(dir)?;
    let (key_file, cert_file) = (dir.join("self.key"), dir.join("self.crt"));
    let key_pem = match read_opt(&key_file)? {
        Some(p) if BoxedEcdsaPrivateKey::from_sec1_pem(&p).is_ok() => p,
        _ => {
            let pem = BoxedEcdsaPrivateKey::generate(CurveId::P256, &mut OsRng).to_sec1_pem();
            write_private(&key_file, pem.as_bytes())?;
            pem
        }
    };
    // (The parse error is not shown: it may echo the key's bytes.)
    let key = BoxedEcdsaPrivateKey::from_sec1_pem(&key_pem).map_err(|_| anyhow!("{}: not an EC private key", key_file.display()))?;
    let public = CertSigner::Ecdsa(&key).public_key();
    let mut names = wanted.clone();
    if let Some(pem) = read_opt(&cert_file)?
        && let Some(leaf) = pem_certs(&pem).into_iter().next()
        && let Ok(cert) = Certificate::from_pem(leaf)
        && cert.subject_public_key_matches(&public).unwrap_or(false)
        && let Ok(old) = Identity::from_pem(&pem, &key_pem)
    {
        if wanted.is_subset(&old.names) && old.not_before <= at + 3600 && at + RENEW_BEFORE < old.not_after {
            return Ok((old, false));
        }
        if names.len() + old.names.len() <= MAX_NAMES {
            names.extend(old.names);
        }
    }
    let cert = self_signed(&key, &names, at)?;
    write_private(&cert_file, cert.to_pem().as_bytes())?;
    Ok((Identity::from_pem(&cert.to_pem(), &key_pem)?, true))
}

// ---- the listeners' TLS ----------------------------------------------------------------------

/// One listener: `ADDR:PORT[,public=N]` (key `listen`, and `listen_more` for those after the
/// first).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ListenSpec {
    /// `ADDR:PORT`.
    pub addr: String,
    /// The port the Internet reaches this listener at, when it is not the port it binds (a
    /// forwarded port): `public=443` says that it is what answers on port 443 of the machine's
    /// public address.
    pub public: Option<u16>,
}

impl ListenSpec {
    /// Parses `ADDR:PORT[,public=N]`.
    pub fn parse(s: &str) -> Result<Self> {
        let mut items = s.split(',').map(str::trim);
        let addr = items.next().unwrap_or_default();
        if addr.is_empty() {
            bail!("listen {s:?}: expected ADDR:PORT[,public=N]");
        }
        let mut public = None;
        for item in items.filter(|i| !i.is_empty()) {
            match item.split_once('=') {
                Some(("public", v)) => {
                    public = Some(
                        v.parse::<u16>()
                            .ok()
                            .filter(|p| *p != 0)
                            .with_context(|| format!("listen {s:?}: public=N takes a port number"))?,
                    )
                }
                _ => bail!("listen {s:?}: unknown option {item:?} (public=N)"),
            }
        }
        Ok(Self {
            addr: addr.to_string(),
            public,
        })
    }
}

/// A listener as it is bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bound {
    pub addr: SocketAddr,
    /// The port the Internet reaches it at ([`ListenSpec::public`], else the port it binds).
    pub public: u16,
}

/// What a plain-HTTP request gets ([`Tls::plain_http`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Served as it is.
    Serve,
    /// A redirect to this `https://` URL.
    Redirect(String),
    /// Refused; the `https://` URL to use instead.
    Refuse(String),
    /// The answer to a certificate authority's HTTP-01 challenge.
    Challenge(String),
}

/// A plain-HTTP request as far as [`Tls::plain_http`] looks at it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlainRequest<'a> {
    pub method: &'a str,
    /// The path and the query.
    pub target: &'a str,
    pub host: Option<&'a str>,
    /// The client's address, and the address of this machine it connected to.
    pub peer: Option<SocketAddr>,
    pub local: Option<SocketAddr>,
}

#[derive(Default)]
struct State {
    /// The user's certificate, or the self-signed one (None until first used).
    own: Option<Arc<Identity>>,
    /// The certificate of a public authority, with the name it is for.
    trusted: Option<(String, Arc<Identity>)>,
}

/// The TLS side of a server's listeners.
pub struct Tls {
    enabled: bool,
    allow_plain: bool,
    dir: Option<PathBuf>,
    /// The certificate is the user's own.
    user: bool,
    pub(crate) name: Option<String>,
    pub(crate) public_ip: Option<IpAddr>,
    pub(crate) listeners: Vec<Bound>,
    st: RwLock<State>,
    making: Mutex<()>,
    /// Addresses other members of the cluster see this machine at.
    observed: Mutex<Vec<IpAddr>>,
    /// The interfaces' addresses, and when they were read.
    interfaces: Mutex<Option<(std::time::Instant, Vec<IpAddr>)>>,
    /// HTTP-01: a challenge's token to its key authorization.
    http01: Mutex<HashMap<String, String>>,
    /// TLS-ALPN-01: a name to the TLS configuration that answers `acme-tls/1` for it.
    alpn01: Mutex<HashMap<String, Arc<purecrypto::tls::Config>>>,
    /// What the certificate authority's client last did (the status page).
    pub(crate) acme: Mutex<Value>,
    log: bool,
}

impl Tls {
    /// The TLS of a server with these options, listening on `listeners`. The user's own
    /// certificate is read now (an error when it cannot be); the self-signed one is made when
    /// first needed ([`Tls::own`]).
    pub(crate) fn new(o: &super::ServerOptions, listeners: Vec<Bound>) -> Result<Arc<Tls>> {
        let own = match (&o.tls_cert, &o.tls_key) {
            (Some(c), Some(k)) if o.tls => {
                let cert = std::fs::read_to_string(c).with_context(|| format!("tls_cert {}", c.display()))?;
                let key = std::fs::read_to_string(k).with_context(|| format!("tls_key {}", k.display()))?;
                Some(Arc::new(
                    Identity::from_pem(&cert, &key).with_context(|| format!("TLS certificate {}", c.display()))?,
                ))
            }
            (None, None) | (Some(_), Some(_)) => None,
            _ => bail!("HTTPS with a certificate of your own needs both tls_cert and tls_key"),
        };
        Ok(Arc::new(Tls {
            enabled: o.tls,
            allow_plain: o.allow_plain_http,
            dir: o.tls_dir.clone(),
            user: own.is_some(),
            name: o.tls_name.as_ref().map(|n| n.trim_end_matches('.').to_ascii_lowercase()),
            public_ip: o.public_ip.map(canonical),
            listeners,
            st: RwLock::new(State { own, trusted: None }),
            making: Mutex::new(()),
            observed: Mutex::new(Vec::new()),
            interfaces: Mutex::new(None),
            http01: Mutex::new(HashMap::new()),
            alpn01: Mutex::new(HashMap::new()),
            acme: Mutex::new(Value::Null),
            log: o.log,
        }))
    }

    /// TLS is served (`tls`, on unless `--no-tls`).
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// The state directory (None: nothing is kept).
    #[cfg(feature = "hf")]
    pub(crate) fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// The certificate is the user's own (`tls_cert` / `tls_key`).
    #[cfg(feature = "hf")]
    pub(crate) fn user_certificate(&self) -> bool {
        self.user
    }

    /// Notes the addresses other members of the cluster see this machine at.
    pub(crate) fn set_observed(&self, addrs: Vec<IpAddr>) {
        *lock(&self.observed) = addrs.into_iter().map(canonical).filter(|a| !a.is_loopback()).collect();
    }

    /// The addresses of this machine's interfaces (where the system tells them:
    /// [`super::cluster::net::local_addrs`]), read at most every half minute (a request from
    /// an address that is not local asks).
    fn interfaces(&self) -> Vec<IpAddr> {
        let mut cached = lock(&self.interfaces);
        match &*cached {
            Some((at, addrs)) if at.elapsed() < std::time::Duration::from_secs(30) => addrs.clone(),
            _ => {
                let addrs = super::cluster::net::local_addrs();
                *cached = Some((std::time::Instant::now(), addrs.clone()));
                addrs
            }
        }
    }

    /// The addresses this server believes are this machine's: loopback, those of its
    /// interfaces, those its listeners are bound to, `public_ip`, and those other members of
    /// the cluster see it at.
    pub(crate) fn own_addrs(&self) -> BTreeSet<IpAddr> {
        let mut out: BTreeSet<IpAddr> = [IpAddr::V4(Ipv4Addr::LOCALHOST), IpAddr::V6(std::net::Ipv6Addr::LOCALHOST)].into();
        out.extend(self.interfaces());
        out.extend(
            self.listeners
                .iter()
                .map(|l| canonical(l.addr.ip()))
                .filter(|a| !a.is_unspecified()),
        );
        out.extend(self.public_ip);
        out.extend(lock(&self.observed).iter().copied());
        out
    }

    /// Whether a client at `ip` is local: an address of a local range ([`is_local`]) or one of
    /// this machine's own.
    pub(crate) fn is_local(&self, ip: IpAddr) -> bool {
        let ip = canonical(ip);
        is_local(ip) || self.own_addrs().contains(&ip)
    }

    /// The names and addresses the self-signed certificate is for: `localhost`, the machine's
    /// name, its addresses ([`Tls::own_addrs`]), `tls_name`, and the g-dns.net name of each
    /// address that is not loopback.
    pub(crate) fn wanted_names(&self) -> BTreeSet<String> {
        let mut out: BTreeSet<String> = ["localhost".to_string()].into();
        if let Some(h) = super::web::hostname().map(|h| h.to_ascii_lowercase()).filter(|h| dns_name(h)) {
            out.insert(h);
        }
        out.extend(self.name.iter().filter(|n| dns_name(n)).cloned());
        for ip in self.own_addrs() {
            if out.len() + 2 > MAX_NAMES {
                break;
            }
            out.insert(ip.to_string());
            if !ip.is_loopback() {
                out.insert(super::gdns::name(ip));
            }
        }
        out
    }

    /// The server's own certificate: the user's, or the self-signed one, read from the state
    /// directory or made now when this is its first use.
    pub(crate) fn own(&self) -> Result<Arc<Identity>> {
        if let Some(i) = &self.st.read().unwrap_or_else(|e| e.into_inner()).own {
            return Ok(i.clone());
        }
        let _making = lock(&self.making);
        if let Some(i) = &self.st.read().unwrap_or_else(|e| e.into_inner()).own {
            return Ok(i.clone());
        }
        let wanted = self.wanted_names();
        let id = match load_or_make(self.dir.as_deref(), &wanted, now()) {
            Ok((id, _)) => id,
            // A state directory that cannot be used: HTTPS all the same, with a certificate of
            // this process's own.
            Err(e) if self.dir.is_some() => {
                eprintln!(
                    "[TLS: the self-signed certificate cannot be kept ({e:#}): one is made for this run only, \
                     and another at the next start (--tls-dir DIR names a directory of your own)]"
                );
                load_or_make(None, &wanted, now())?.0
            }
            Err(e) => return Err(e),
        };
        let id = Arc::new(id);
        self.st.write().unwrap_or_else(|e| e.into_inner()).own = Some(id.clone());
        Ok(id)
    }

    /// Makes the self-signed certificate again when it no longer covers the machine's names and
    /// addresses or nears its end (called now and then; nothing before the certificate's first
    /// use, nor for a certificate of the user's). True when a new one was made.
    pub(crate) fn refresh(&self) -> Result<bool> {
        if self.user || !self.enabled {
            return Ok(false);
        }
        let Some(cur) = self.st.read().unwrap_or_else(|e| e.into_inner()).own.clone() else {
            return Ok(false);
        };
        let wanted = self.wanted_names();
        let at = now();
        if wanted.is_subset(&cur.names) && at + RENEW_BEFORE < cur.not_after {
            return Ok(false);
        }
        let _making = lock(&self.making);
        let (id, made) = load_or_make(self.dir.as_deref(), &wanted, at)?;
        if id.cert_sha256 == cur.cert_sha256 {
            return Ok(false);
        }
        if self.log {
            eprintln!(
                "[TLS: {} self-signed certificate (this machine's addresses changed, or the old one neared its end): SHA-256 {}]",
                if made { "a new" } else { "another" },
                colons(&id.cert_sha256)
            );
        }
        self.st.write().unwrap_or_else(|e| e.into_inner()).own = Some(Arc::new(id));
        Ok(true)
    }

    /// The certificate of a public authority for `name`, served from now on to clients that ask
    /// for that name (None: no longer).
    #[cfg(feature = "hf")]
    pub(crate) fn set_trusted(&self, trusted: Option<(String, Identity)>) {
        self.st.write().unwrap_or_else(|e| e.into_inner()).trusted = trusted.map(|(n, i)| (n.to_ascii_lowercase(), Arc::new(i)));
    }

    /// The name a public authority certified, and its certificate.
    pub(crate) fn trusted(&self) -> Option<(String, Arc<Identity>)> {
        self.st.read().unwrap_or_else(|e| e.into_inner()).trusted.clone()
    }

    /// The certificate for a client that asks for `sni`: the public authority's when it asks
    /// for the name that one is for (true: it is), the server's own otherwise.
    pub(crate) fn choose(&self, sni: Option<&str>) -> Result<(Arc<Identity>, bool)> {
        if let Some((name, id)) = self.trusted()
            && sni.is_some_and(|s| s.trim_end_matches('.').eq_ignore_ascii_case(&name))
        {
            return Ok((id, true));
        }
        Ok((self.own()?, false))
    }

    // ---- the certificate authority's challenges ----

    /// Answers the HTTP-01 challenge `token` with `key_auth` from now on (None: no longer).
    #[cfg(feature = "hf")]
    pub(crate) fn set_http01(&self, token: &str, key_auth: Option<&str>) {
        let mut m = lock(&self.http01);
        match key_auth {
            Some(k) => m.insert(token.to_string(), k.to_string()),
            None => m.remove(token),
        };
    }

    /// Answers the TLS-ALPN-01 challenge for `name` with `config` from now on (None: no longer).
    #[cfg(feature = "hf")]
    pub(crate) fn set_alpn01(&self, name: &str, config: Option<Arc<purecrypto::tls::Config>>) {
        let mut m = lock(&self.alpn01);
        match config {
            Some(c) => m.insert(name.to_ascii_lowercase(), c),
            None => m.remove(&name.to_ascii_lowercase()),
        };
    }

    /// The TLS configuration that answers a TLS-ALPN-01 challenge for `sni`, when one is set.
    pub(crate) fn alpn01(&self, sni: Option<&str>) -> Option<Arc<purecrypto::tls::Config>> {
        lock(&self.alpn01).get(&sni?.trim_end_matches('.').to_ascii_lowercase()).cloned()
    }

    // ---- plain HTTP ----

    /// The listener a connection to `local` came in by.
    fn listener(&self, local: Option<SocketAddr>) -> Option<&Bound> {
        let local = local?;
        self.listeners
            .iter()
            .find(|l| l.addr.port() == local.port() && (l.addr.ip().is_unspecified() || canonical(l.addr.ip()) == canonical(local.ip())))
            .or_else(|| self.listeners.iter().find(|l| l.addr.port() == local.port()))
    }

    /// The `https://` URL of what a plain-HTTP request asked for: the same host and port (every
    /// port serves both), except that a request to the listener of public port 80 goes to the
    /// listener of public port 443 when there is one, and that the host is the name a public
    /// authority certified when a certificate for it is held.
    pub(crate) fn https_url(&self, r: &PlainRequest) -> String {
        let (host, port) = r.host.filter(|h| clean_host(h)).map(split_host).unwrap_or(("", None));
        let listener = self.listener(r.local);
        let port = match (listener, port) {
            (Some(l), _) if l.public == 80 && self.listeners.iter().any(|o| o.public == 443) => 443,
            (_, Some(p)) => p,
            // (No port in `Host`: the client used port 80.)
            (Some(l), None) if !host.is_empty() => l.public,
            (l, None) => r.local.map(|a| a.port()).or(l.map(|l| l.public)).unwrap_or(443),
        };
        let host = match (self.trusted(), host, r.local) {
            (Some((name, _)), _, _) => name,
            (None, h, _) if !h.is_empty() => h.to_string(),
            (None, _, Some(a)) => canonical(a.ip()).to_string(),
            _ => "localhost".to_string(),
        };
        let target = if r.target.starts_with('/') && !r.target.bytes().any(|b| b < 0x21 || b == 0x7f) {
            r.target
        } else {
            "/"
        };
        format!("https://{}{target}", authority(&host, port))
    }

    /// What a request that came over plain HTTP gets. Local clients ([`Tls::is_local`]) are
    /// served; so is everyone when TLS is off or `allow_plain_http` is set, the answer to a
    /// certificate authority's HTTP-01 challenge, and what a node that joins a cluster asks
    /// before it has a link (`GET /v1/cluster/hello`: the cluster port, nothing else). Any
    /// other client is sent to `https://`: a redirect for `GET` and `HEAD` (a browser follows
    /// it), a refusal for the rest (a client that would send a body, and its key, again).
    pub(crate) fn plain_http(&self, r: &PlainRequest) -> Verdict {
        let path = r.target.split('?').next().unwrap_or_default();
        if let Some(token) = path.strip_prefix(CHALLENGE_PATH) {
            return match lock(&self.http01).get(token) {
                Some(k) => Verdict::Challenge(k.clone()),
                None => Verdict::Serve,
            };
        }
        if !self.enabled || self.allow_plain {
            return Verdict::Serve;
        }
        let Some(peer) = r.peer else { return Verdict::Serve };
        if self.is_local(peer.ip()) || r.local.is_some_and(|l| canonical(l.ip()) == canonical(peer.ip())) {
            return Verdict::Serve;
        }
        let get = r.method.eq_ignore_ascii_case("GET");
        if get && matches!(path.trim_end_matches('/'), "/v1/cluster/hello" | "/cluster/hello") {
            return Verdict::Serve;
        }
        let url = self.https_url(r);
        if get || r.method.eq_ignore_ascii_case("HEAD") {
            Verdict::Redirect(url)
        } else {
            Verdict::Refuse(url)
        }
    }

    // ---- what is shown ----

    /// The TLS state for the status page and the other members of a cluster: the certificate's
    /// fingerprints (once it was used), the name a public authority certified, the policy.
    pub fn status(&self) -> Value {
        if !self.enabled {
            return json!({"enabled": false});
        }
        let st = self.st.read().unwrap_or_else(|e| e.into_inner());
        let mut v = st.own.as_ref().map_or_else(|| json!({}), |i| i.to_json());
        v["enabled"] = json!(true);
        v["plain_http"] = json!(if self.allow_plain { "all" } else { "local" });
        v["trusted"] = match &st.trusted {
            Some((name, id)) => {
                let mut t = id.to_json();
                t["name"] = json!(name);
                t
            }
            None => Value::Null,
        };
        let acme = lock(&self.acme).clone();
        if !acme.is_null() {
            v["acme"] = acme;
        }
        v
    }

    /// The listeners: the address each is bound to, and the port the Internet reaches it at.
    pub(crate) fn listeners_json(&self) -> Value {
        self.listeners
            .iter()
            .map(|l| json!({"addr": l.addr.to_string(), "public": l.public}))
            .collect()
    }

    /// What the other members of a cluster are told of this server's TLS (and show): the
    /// fingerprints of its certificate, and the name a public authority certified.
    pub(crate) fn brief(&self) -> Value {
        if !self.enabled {
            return json!({"enabled": false});
        }
        let st = self.st.read().unwrap_or_else(|e| e.into_inner());
        json!({
            "enabled": true,
            "fingerprint": st.own.as_ref().map(|i| hex(&i.cert_sha256)),
            "key_fingerprint": st.own.as_ref().map(|i| hex(&i.key_sha256)),
            "self_signed": st.own.as_ref().map(|i| i.self_signed),
            "trusted": st.trusted.as_ref().map(|(name, id)| json!({"name": name, "fingerprint": hex(&id.cert_sha256), "not_after": id.not_after})),
        })
    }

    /// The SHA-256 of the server's own certificate, made now when it was not yet.
    pub fn fingerprint(&self) -> Result<[u8; 32]> {
        Ok(self.own()?.cert_sha256)
    }

    /// The server's own certificate in a few words, made now when it was not yet: whose it is,
    /// and its SHA-256 fingerprint as browsers show it.
    pub fn summary(&self) -> Result<String> {
        let id = self.own()?;
        let whose = if self.user {
            "the certificate of --tls-cert"
        } else {
            "a self-signed certificate"
        };
        Ok(format!("{whose}, SHA-256 {}", colons(&id.cert_sha256)))
    }
}

/// The public address a server with these listeners and options believes it has, in the order
/// of trust: `public_ip`; the address a listener is bound to, when that is a public one; the
/// one public address other members of the cluster see it at. None: it cannot tell (no
/// third party is asked).
#[cfg(feature = "hf")]
pub(crate) fn public_address(explicit: Option<IpAddr>, listeners: &[Bound], observed: &[IpAddr]) -> Option<IpAddr> {
    if let Some(ip) = explicit {
        return Some(canonical(ip));
    }
    let mut bound = listeners.iter().map(|l| canonical(l.addr.ip())).filter(|a| is_public(*a));
    if let Some(a) = bound.next() {
        return Some(a);
    }
    let mut seen: Vec<IpAddr> = observed.iter().map(|a| canonical(*a)).filter(|a| is_public(*a)).collect();
    seen.sort();
    seen.dedup();
    // (Two different ones: members on both sides of a NAT, or an address that changed. No guess.)
    match seen.as_slice() {
        [one] => Some(*one),
        _ => None,
    }
}
