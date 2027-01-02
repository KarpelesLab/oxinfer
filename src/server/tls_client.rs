//! The client side of HTTPS between oxinfer servers and commands: static peers (`--peer`),
//! `oxinfer keys` and `oxinfer cluster` (`--server`).
//!
//! A server's certificate is accepted when a public authority vouches for it (the embedded
//! roots, the name checked), or when it is the one pinned: with `fingerprint=SHA256` in the
//! address's options, or the one recorded the first time that address was reached
//! (`known_peers.json` in the state directory: trust on first use, said once on standard
//! error). A certificate that is neither is refused, before anything is sent. A fingerprint
//! is the SHA-256 of the certificate or of its public key; the second is what is recorded, since
//! a server that makes its self-signed certificate again keeps its key ([`super::tls`]).

use super::tls::{self, colons, hex, parse_fingerprint};
use anyhow::{Result, bail};
use purecrypto::rng::OsRng;
use purecrypto::tls::{Config, Connection, RootCertStore, Step};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

/// The longest a handshake may take.
const HANDSHAKE: Duration = Duration::from_secs(8);
/// Plaintext handed to the TLS engine at once.
const CHUNK: usize = 256 << 10;

fn other(msg: impl Into<String>) -> std::io::Error {
    std::io::Error::other(msg.into())
}

/// The server answered the TLS handshake in plain HTTP: it does not serve TLS on that port.
#[derive(Debug)]
struct PlainHttp;

impl std::fmt::Display for PlainHttp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the server answered in plain HTTP: it does not serve HTTPS on this port")
    }
}

impl std::error::Error for PlainHttp {}

/// Whether a connection failed because the server speaks plain HTTP only.
pub(crate) fn is_plain_http(e: &std::io::Error) -> bool {
    e.get_ref().is_some_and(|i| i.is::<PlainHttp>())
}

/// How a server's HTTP port is spoken to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Scheme {
    /// Plain HTTP to a loopback or local-network address, HTTPS to any other (plain HTTP
    /// again when the server there turns out to speak nothing else and no certificate of it is
    /// known).
    #[default]
    Auto,
    /// `http://`: plain HTTP.
    Http,
    /// `https://`: TLS, the certificate verified or pinned.
    Https,
}

/// A server's HTTP port as a command or a peer names it: `[http://|https://]HOST:PORT`, with
/// `fingerprint=SHA256` among its options to pin the certificate.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Target {
    /// `HOST:PORT`.
    pub addr: String,
    pub scheme: Scheme,
    /// The SHA-256 the server's certificate (or its public key) must have.
    pub pin: Option<[u8; 32]>,
}

impl Target {
    /// Parses `[http://|https://]HOST:PORT[/]` (no options).
    pub fn parse(s: &str) -> Result<Self> {
        let s = s.trim();
        let (scheme, rest) = match (s.strip_prefix("https://"), s.strip_prefix("http://")) {
            (Some(r), _) => (Scheme::Https, r),
            (_, Some(r)) => (Scheme::Http, r),
            _ => (Scheme::Auto, s),
        };
        let addr = rest.trim_end_matches('/');
        if addr.is_empty() || addr.contains('/') || tls::split_host(addr).1.is_none() {
            bail!("{s:?}: expected HOST:PORT (http:// or https:// in front allowed)");
        }
        Ok(Self {
            addr: addr.to_string(),
            scheme,
            pin: None,
        })
    }

    /// Parses `[http://|https://]HOST:PORT[,fingerprint=SHA256]`: what `--server` takes.
    pub fn parse_spec(s: &str) -> Result<Self> {
        let mut items = s.split(',').map(str::trim);
        let mut t = Self::parse(items.next().unwrap_or_default())?;
        for item in items.filter(|i| !i.is_empty()) {
            match item.split_once('=') {
                Some(("fingerprint", v)) => t.set_pin(v)?,
                _ => bail!("{s:?}: unknown option {item:?} (fingerprint=SHA256)"),
            }
        }
        Ok(t)
    }

    /// Pins the certificate: `fingerprint=SHA256`. A pinned address is spoken to over TLS.
    pub fn set_pin(&mut self, fingerprint: &str) -> Result<()> {
        if self.scheme == Scheme::Http {
            bail!("{}: a fingerprint is of an https:// address", self.addr);
        }
        self.pin = Some(parse_fingerprint(fingerprint)?);
        self.scheme = Scheme::Https;
        Ok(())
    }

    /// The host, without the port.
    pub fn host(&self) -> &str {
        tls::split_host(&self.addr).0
    }

    /// Whether the host is a loopback name or address.
    pub fn loopback(&self) -> bool {
        let h = self.host();
        h.eq_ignore_ascii_case("localhost") || h.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
    }
}

// ---- the certificates met before ---------------------------------------------------------------

/// The certificates trusted on first use: an address to the SHA-256 of its public key.
#[derive(Clone, Debug, Default)]
pub(crate) struct Known {
    /// `known_peers.json` (None: kept in this process only).
    file: Option<PathBuf>,
}

fn memory() -> &'static Mutex<HashMap<String, [u8; 32]>> {
    static MEM: OnceLock<Mutex<HashMap<String, [u8; 32]>>> = OnceLock::new();
    MEM.get_or_init(Default::default)
}

impl Known {
    /// The record of the state directory `dir` (None: of this process only).
    pub fn in_dir(dir: Option<&std::path::Path>) -> Self {
        Self {
            file: dir.map(|d| d.join("known_peers.json")),
        }
    }

    /// The record a command uses: the default state directory's.
    pub fn default_store() -> Self {
        Self::in_dir((!cfg!(test)).then(tls::default_dir).as_deref())
    }

    fn read(&self) -> Value {
        self.file
            .as_ref()
            .and_then(|f| std::fs::read_to_string(f).ok())
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .filter(|v| v["peers"].is_object())
            .unwrap_or_else(|| json!({"version": 1, "peers": {}}))
    }

    pub fn get(&self, addr: &str) -> Option<[u8; 32]> {
        let addr = addr.to_ascii_lowercase();
        if self.file.is_none() {
            return memory().lock().unwrap_or_else(|e| e.into_inner()).get(&addr).copied();
        }
        self.read()["peers"][&addr]["key_sha256"]
            .as_str()
            .and_then(|s| parse_fingerprint(s).ok())
    }

    pub fn put(&self, addr: &str, key_sha256: &[u8; 32]) -> Result<()> {
        let addr = addr.to_ascii_lowercase();
        let Some(file) = &self.file else {
            memory().lock().unwrap_or_else(|e| e.into_inner()).insert(addr, *key_sha256);
            return Ok(());
        };
        if let Some(dir) = file.parent() {
            crate::snapshot::private_dir(dir)?;
        }
        let mut v = self.read();
        v["peers"][&addr] = json!({"key_sha256": hex(key_sha256), "first_seen": tls::now()});
        tls::write_private(file, serde_json::to_string_pretty(&v)?.as_bytes())
    }

    fn place(&self) -> String {
        self.file
            .as_ref()
            .map_or_else(|| "this process's memory".into(), |f| f.display().to_string())
    }
}

// ---- a connection ------------------------------------------------------------------------------

/// A TLS connection to a server: reads and writes are the plaintext.
pub(crate) struct Https {
    tcp: TcpStream,
    conn: Connection,
    plain: Vec<u8>,
    pos: usize,
    wire_in: Vec<u8>,
    wire_out: Vec<u8>,
}

fn roots() -> RootCertStore {
    static CACHE: OnceLock<RootCertStore> = OnceLock::new();
    CACHE.get_or_init(RootCertStore::with_embedded_roots).clone()
}

impl Https {
    /// Strict Web PKI verification for a receiver outside the peer trust store.
    pub(super) fn verified(tcp: TcpStream, host: &str) -> std::io::Result<Self> {
        Self::handshake(tcp, host, true).map(|(stream, _, _)| stream)
    }

    /// The handshake on `tcp` with the server named `host`; `verify`: its certificate must be
    /// one a public authority vouches for, for that name (false: any certificate, which the
    /// caller then compares with the one it expects before it sends anything). The SHA-256 of
    /// the certificate and of its public key come back with the connection.
    fn handshake(tcp: TcpStream, host: &str, verify: bool) -> std::io::Result<(Https, [u8; 32], [u8; 32])> {
        let mut b = Config::builder()
            .rng(Arc::new(OsRng))
            .tls_only()
            .alpn(vec![b"http/1.1".to_vec()])
            .verify_certificates(verify);
        if verify {
            b = b.roots(roots());
        }
        // (An address is not a server name: RFC 6066.)
        if verify || host.parse::<std::net::IpAddr>().is_err() {
            b = b.server_name(host);
        }
        Self::with_config(tcp, &b.build())
    }

    /// The handshake on `tcp` as `config` says (a client's).
    pub(crate) fn with_config(tcp: TcpStream, config: &Config) -> std::io::Result<(Https, [u8; 32], [u8; 32])> {
        let mut conn = Connection::client(config).map_err(|e| other(format!("TLS: {e}")))?;
        let (read_to, write_to) = (tcp.read_timeout()?, tcp.write_timeout()?);
        tcp.set_read_timeout(Some(HANDSHAKE))?;
        tcp.set_write_timeout(Some(HANDSHAKE))?;
        let mut s = &tcp;
        let mut buf = vec![0u8; 16 << 10];
        let mut first = true;
        loop {
            match conn.drive() {
                Ok(Step::Complete) => break,
                Ok(Step::WantWrite) => {
                    let out = conn.pop().map_err(|e| other(format!("TLS: {e}")))?;
                    s.write_all(&out)?;
                }
                Ok(Step::WantRead) => {
                    let n = s.read(&mut buf)?;
                    if n == 0 {
                        return Err(other("the server closed the connection during the TLS handshake"));
                    }
                    if std::mem::take(&mut first) && buf[..n].starts_with(b"HTTP/") {
                        return Err(std::io::Error::other(PlainHttp));
                    }
                    let mut off = 0;
                    while off < n {
                        match conn.feed(&buf[off..n]) {
                            Ok(0) => break,
                            Ok(k) => off += k,
                            Err(e) => {
                                if let Ok(out) = conn.pop() {
                                    let _ = s.write_all(&out);
                                }
                                return Err(other(format!("TLS: {e}")));
                            }
                        }
                    }
                }
                Ok(_) => {}
                Err(e) => {
                    if let Ok(out) = conn.pop() {
                        let _ = s.write_all(&out);
                    }
                    return Err(other(format!("TLS: {e}")));
                }
            }
        }
        let leaf = conn
            .peer_certificates()
            .first()
            .ok_or_else(|| other("the server showed no certificate"))?;
        let (cert, key) = tls::fingerprints(leaf).map_err(|e| other(format!("{e:#}")))?;
        tcp.set_read_timeout(read_to)?;
        tcp.set_write_timeout(write_to)?;
        Ok((
            Https {
                tcp,
                conn,
                plain: Vec::new(),
                pos: 0,
                wire_in: vec![0u8; 64 << 10],
                wire_out: Vec::new(),
            },
            cert,
            key,
        ))
    }

    /// The socket underneath (its timeouts, and ending the connection from another thread).
    pub fn tcp(&self) -> &TcpStream {
        &self.tcp
    }

    /// The TLS engine (what was negotiated, the certificates shown).
    #[cfg(test)]
    pub(crate) fn conn(&self) -> &Connection {
        &self.conn
    }

    fn flush_out(&mut self) -> std::io::Result<()> {
        loop {
            self.wire_out.clear();
            let n = self.conn.pop_into(&mut self.wire_out).map_err(|e| other(format!("TLS: {e}")))?;
            if n == 0 {
                return Ok(());
            }
            (&self.tcp).write_all(&self.wire_out)?;
        }
    }
}

impl Read for Https {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        loop {
            if self.pos < self.plain.len() {
                let n = (self.plain.len() - self.pos).min(out.len());
                out[..n].copy_from_slice(&self.plain[self.pos..self.pos + n]);
                self.pos += n;
                return Ok(n);
            }
            self.plain.clear();
            self.pos = 0;
            if self.conn.recv_into(&mut self.plain).map_err(|e| other(format!("TLS: {e}")))? > 0 {
                continue;
            }
            if self.conn.received_close_notify() {
                return Ok(0);
            }
            let n = super::socket::read(&self.tcp, &mut self.wire_in)?;
            if n == 0 {
                return Ok(0);
            }
            let mut off = 0;
            while off < n {
                match self.conn.feed(&self.wire_in[off..n]).map_err(|e| other(format!("TLS: {e}")))? {
                    0 => break,
                    k => off += k,
                }
            }
            self.flush_out()?;
        }
    }
}

impl Write for Https {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = buf.len().min(CHUNK);
        self.conn.send(&buf[..n]).map_err(|e| other(format!("TLS: {e}")))?;
        self.flush_out()?;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.flush_out()
    }
}

impl Drop for Https {
    fn drop(&mut self) {
        if self.conn.close().is_ok() {
            let _ = self.tcp.set_write_timeout(Some(Duration::from_millis(200)));
            let _ = self.flush_out();
        }
    }
}

/// Connects to `target` over TLS (`dial` opens the TCP connection, once or twice), and accepts
/// its certificate by the module's rules: the pin when there is one; else the certificate
/// recorded for that address in `known`; else a public authority's word; else, for an address
/// met for the first time, the certificate it shows, recorded from then on.
pub(crate) fn connect(target: &Target, known: &Known, dial: &dyn Fn() -> std::io::Result<TcpStream>) -> std::io::Result<Https> {
    let host = target.host();
    let addr = &target.addr;
    if let Some(pin) = &target.pin {
        let (s, cert, key) = Https::handshake(dial()?, host, false)?;
        if cert != *pin && key != *pin {
            return Err(other(format!(
                "the certificate of {addr} is not the one pinned with fingerprint= (it shows SHA-256 {}): nothing was sent",
                colons(&cert)
            )));
        }
        return Ok(s);
    }
    if let Some(recorded) = known.get(addr) {
        let (s, cert, key) = Https::handshake(dial()?, host, false)?;
        if key == recorded || cert == recorded {
            return Ok(s);
        }
        drop(s);
        // Another key: fine when a public authority now vouches for the server (it obtained
        // a certificate since), refused otherwise.
        return match Https::handshake(dial()?, host, true) {
            Ok((s, _, _)) => Ok(s),
            Err(e) if is_plain_http(&e) => Err(e),
            Err(_) => Err(other(format!(
                "the certificate of {addr} changed: its key's SHA-256 was {} when first met, and is {} now. Nothing was sent. \
                 If the server's key was replaced on purpose, remove {addr} from {} (or give fingerprint={})",
                hex(&recorded),
                hex(&key),
                known.place(),
                hex(&cert),
            ))),
        };
    }
    match Https::handshake(dial()?, host, true) {
        Ok((s, _, _)) => Ok(s),
        Err(e) if is_plain_http(&e) => Err(e),
        Err(verify) => {
            let (s, cert, key) =
                Https::handshake(dial()?, host, false).map_err(|e| if is_plain_http(&e) { e } else { other(format!("{e} ({verify})")) })?;
            known
                .put(addr, &key)
                .map_err(|e| other(format!("cannot record the certificate of {addr}: {e:#}")))?;
            eprintln!(
                "[TLS: {addr} shows a certificate no public authority vouches for (self-signed?), SHA-256 {}. It is trusted from now on \
                 (first use; recorded in {}): compare it with the fingerprint that server printed at start, or pin it with fingerprint=...]",
                colons(&cert),
                known.place()
            );
            Ok(s)
        }
    }
}
