//! Tests of HTTPS on the HTTP port: the listeners ([`super`]), the certificates and the
//! plain-HTTP policy ([`crate::server::tls`]), the client side ([`crate::server::tls_client`]).
//! Everything runs on loopback addresses, and nothing leaves the machine.

use super::*;
use crate::server::peer::{self, Wire};
use crate::server::tls_client::{self, Https, Known, Scheme, Target};
use crate::server::{PeerSpec, ServerOptions, cluster};
use purecrypto::tls::{Config, RootCertStore};
use serde_json::Value;
use std::collections::BTreeSet;
use std::net::IpAddr;
use std::path::PathBuf;

/// A directory of the test's own, removed when the test ends.
pub(crate) struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> Self {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let dir = crate::testdir::path(&format!("tls-test-{tag}-{n}"));
        let _ = std::fs::remove_dir_all(&dir);
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(crate) fn options(pairs: &str) -> ServerOptions {
    let mut o = ServerOptions::from_pairs(pairs).unwrap();
    if o.listen == ServerOptions::default().listen {
        o.set("listen", "127.0.0.1:0").unwrap();
    }
    o.set("log", "0").unwrap();
    o
}

pub(crate) fn server(pairs: &str) -> (Arc<Api>, Running) {
    let api = Api::new(options(pairs)).unwrap();
    let running = start(api.clone()).unwrap();
    (api, running)
}

fn dial(addr: SocketAddr) -> std::io::Result<TcpStream> {
    let s = TcpStream::connect_timeout(&addr, Duration::from_secs(5))?;
    s.set_read_timeout(Some(Duration::from_secs(20)))?;
    s.set_write_timeout(Some(Duration::from_secs(20)))?;
    Ok(s)
}

/// A TLS connection to `addr` that asks for `sni` and offers `alpn`, taking any certificate.
pub(crate) fn tls_to(addr: SocketAddr, sni: Option<&str>, alpn: &[u8]) -> std::io::Result<(Https, [u8; 32])> {
    let mut b = Config::builder()
        .rng(Arc::new(purecrypto::rng::OsRng))
        .tls_only()
        .alpn(vec![alpn.to_vec()])
        .verify_certificates(false);
    if let Some(n) = sni {
        b = b.server_name(n);
    }
    let (s, cert, _) = Https::with_config(dial(addr)?, &b.build())?;
    Ok((s, cert))
}

/// One request on `s`, which the server closes after it: the status, the head, the body.
pub(crate) fn exchange(s: &mut (impl Read + Write), method: &str, target: &str, host: &str, body: &[u8]) -> (u16, String, Vec<u8>) {
    let head = format!(
        "{method} {target} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes()).unwrap();
    s.write_all(body).unwrap();
    let mut raw = Vec::new();
    // (A TLS connection that ends without a close_notify reads as an error: what came is kept.)
    let _ = s.read_to_end(&mut raw);
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n").expect("a response head");
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    let mut rest = &raw[split + 4..];
    if !head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        return (status, head, rest.to_vec());
    }
    let mut out = Vec::new();
    while let Some(i) = rest.windows(2).position(|w| w == b"\r\n") {
        let n = usize::from_str_radix(String::from_utf8_lossy(&rest[..i]).trim(), 16).unwrap();
        if n == 0 {
            break;
        }
        out.extend_from_slice(&rest[i + 2..i + 2 + n]);
        rest = &rest[i + 2 + n + 2..];
    }
    (status, head, out)
}

fn header<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines()
        .filter_map(|l| l.split_once(':'))
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.trim())
}

fn pinned(addr: SocketAddr, pin: [u8; 32]) -> Target {
    let mut t = Target::parse(&format!("https://{addr}")).unwrap();
    t.pin = Some(pin);
    t
}

#[test]
fn one_port_serves_http_and_https() {
    let (_api, s) = server("model=m=/nonexistent/model");
    let addr = s.addr();
    assert_eq!(s.url(), format!("http://{addr}"));
    assert_eq!(s.https_url(), Some(format!("https://{addr}")));
    // Plain HTTP, as before.
    let (st, _, body) = exchange(&mut dial(addr).unwrap(), "GET", "/v1/models", "localhost", b"");
    assert_eq!(st, 200);
    let plain: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(plain["data"][0]["id"], "m");
    // TLS on the same port: the same answer, under the certificate whose fingerprint the
    // server tells.
    let fp = s.tls().fingerprint().unwrap();
    let (mut t, cert) = tls_to(addr, Some("localhost"), b"http/1.1").unwrap();
    assert_eq!(cert, fp);
    assert_eq!(t.conn().alpn_selected(), Some(&b"http/1.1"[..]));
    let (st, head, body) = exchange(&mut t, "GET", "/v1/models", "localhost", b"");
    assert_eq!(st, 200);
    assert_eq!(serde_json::from_slice::<Value>(&body).unwrap(), plain);
    // A self-signed certificate never comes with Strict-Transport-Security.
    assert_eq!(header(&head, "strict-transport-security"), None, "{head}");
    // Keep-alive on both: a second request on the connection of the first.
    for https in [false, true] {
        let mut w = if https {
            Wire::Https(Box::new(
                tls_client::connect(&pinned(addr, fp), &Known::in_dir(None), &|| dial(addr)).unwrap(),
            ))
        } else {
            Wire::Plain(dial(addr).unwrap())
        };
        for _ in 0..3 {
            let (st, body, idle) = peer::call(w, "GET", "/v1/models", b"", Duration::from_secs(10), 1 << 20).unwrap();
            assert_eq!(st, 200);
            assert_eq!(serde_json::from_slice::<Value>(&body).unwrap(), plain);
            w = idle.expect("the connection is kept open");
        }
    }
    // The status tells the fingerprint (the status page, and the cluster's members).
    let tls = s.tls().status();
    assert_eq!(tls["fingerprint"], tls::hex(&fp));
    assert_eq!(
        (&tls["self_signed"], &tls["plain_http"], &tls["trusted"]),
        (&json(true), &json("local"), &Value::Null)
    );
    assert_eq!(s.tls().brief()["fingerprint"], tls::hex(&fp));
    s.stop().unwrap();
}

fn json(v: impl Into<Value>) -> Value {
    v.into()
}

#[test]
fn several_listeners_serve_the_same() {
    let (api, s) = server("model=m=/nonexistent/model; listen_more=127.0.0.1:0; listen_more=127.0.0.1:0,public=443");
    let addrs = s.addrs();
    assert_eq!(addrs.len(), 3);
    assert_eq!(addrs[0], s.addr());
    for a in &addrs {
        let (st, _, _) = exchange(&mut dial(*a).unwrap(), "GET", "/v1/models", "localhost", b"");
        assert_eq!(st, 200, "{a}");
        let (mut t, cert) = tls_to(*a, None, b"http/1.1").unwrap();
        assert_eq!(cert, s.tls().fingerprint().unwrap());
        assert_eq!(exchange(&mut t, "GET", "/v1/models", "localhost", b"").0, 200, "{a}");
    }
    assert_eq!(api.tls().unwrap().listeners[2].public, 443);
    assert_eq!(api.tls().unwrap().listeners[1].public, addrs[1].port());
    s.stop().unwrap();
    // Stopped: nothing listens any more.
    assert!(TcpStream::connect_timeout(&addrs[1], Duration::from_millis(500)).is_err());
}

/// A listener of the test's own handler, served by the connection code of the real ones.
fn mini(o: &ServerOptions, idle: Duration, handler: impl Fn(&Request) -> Response + Send + Sync + 'static) -> (SocketAddr, Arc<Tls>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let tls = Tls::new(o, vec![Bound { addr, public: addr.port() }]).unwrap();
    let shared = Arc::new(Shared::new(tls.clone(), SessionConfig::new(Arc::new(handler))));
    std::thread::spawn(move || {
        for stream in l.incoming().flatten() {
            let shared = shared.clone();
            std::thread::spawn(move || {
                let _ = connection(stream, &shared, idle);
            });
        }
    });
    (addr, tls)
}

#[test]
fn streams_and_large_bodies_over_tls() {
    let (addr, _tls) = mini(&options(""), IO_TIMEOUT, |req: &Request| {
        if req.path() == "/stream" {
            return streamed(
                "text/event-stream".into(),
                Box::new(|sink| {
                    for i in 0..40 {
                        if !sink(format!("data: {i}\n\n").as_bytes()) {
                            return;
                        }
                        std::thread::sleep(Duration::from_millis(10));
                    }
                }),
            );
        }
        let sum: u64 = req.body().iter().map(|b| *b as u64).sum();
        Response::new(status(200))
            .header("Content-Type", "text/plain")
            .body(format!("{} {sum}", req.body().len()).into_bytes())
    });
    for https in [false, true] {
        let stream = || -> Box<dyn ReadWrite> {
            if https {
                Box::new(tls_to(addr, Some("localhost"), b"http/1.1").unwrap().0)
            } else {
                Box::new(dial(addr).unwrap())
            }
        };
        // A streamed response arrives as it is produced: its first event long before its last.
        let mut s = stream();
        s.write_all(b"GET /stream HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .unwrap();
        let t0 = Instant::now();
        let (mut got, mut first_at) = (Vec::new(), None);
        let mut buf = [0u8; 4096];
        loop {
            match s.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    got.extend_from_slice(&buf[..n]);
                    if first_at.is_none() && got.windows(7).any(|w| w == b"data: 0") {
                        first_at = Some(t0.elapsed());
                    }
                }
            }
        }
        let text = String::from_utf8_lossy(&got);
        assert!(text.contains("text/event-stream"), "https={https}: {text}");
        for i in 0..40 {
            assert!(text.contains(&format!("data: {i}\n\n")), "https={https}: event {i} is missing");
        }
        let (first, all) = (first_at.unwrap(), t0.elapsed());
        assert!(all >= Duration::from_millis(350), "{all:?}");
        assert!(
            first + Duration::from_millis(200) < all,
            "https={https}: the first event came at {first:?} of {all:?}"
        );
        // A large upload: every byte arrives.
        let body: Vec<u8> = (0..3usize << 20).map(|i| (i % 251) as u8).collect();
        let sum: u64 = body.iter().map(|b| *b as u64).sum();
        let (st, _, answer) = exchange(&mut stream(), "POST", "/upload", "localhost", &body);
        assert_eq!(
            (st, String::from_utf8_lossy(&answer).into_owned()),
            (200, format!("{} {sum}", body.len())),
            "https={https}"
        );
    }
}

/// A server that stops does not wait for a client that keeps its connection open between
/// two requests: the connection is closed, as when others wait for its worker. (It was read
/// for what was left of its 30 s without a request, and the server stopped after them.)
#[test]
fn a_kept_connection_does_not_hold_a_server_that_stops() {
    let (_api, running) = server("");
    let mut s = dial(running.addr()).unwrap();
    // A request answered in full, on a connection the client keeps.
    s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();
    let (mut raw, mut buf) = (Vec::new(), [0u8; 4096]);
    loop {
        let text = String::from_utf8_lossy(&raw).into_owned();
        if let Some((head, body)) = text.split_once("\r\n\r\n") {
            assert!(head.starts_with("HTTP/1.1 200"), "{head}");
            let len: usize = header(head, "content-length").unwrap().parse().unwrap();
            if body.len() >= len {
                break;
            }
        }
        let n = s.read(&mut buf).unwrap();
        assert!(n > 0, "the connection closed before the answer was whole");
        raw.extend_from_slice(&buf[..n]);
    }
    let t0 = Instant::now();
    running.stop().unwrap();
    assert!(t0.elapsed() < Duration::from_secs(10), "stopped after {:?}", t0.elapsed());
    // (Closed by the server: nothing more comes.)
    assert_eq!(s.read(&mut [0u8; 1]).unwrap_or(0), 0);
}

/// A handler that waits learns that its client went away ([`client_left`]): a client that
/// closed its connection, over plain HTTP and over TLS, and not one that waits for its answer.
#[test]
fn a_handler_sees_its_client_leave() {
    // What the handler found: its client gone (true), or still there after two seconds.
    let (tx, found) = std::sync::mpsc::channel::<bool>();
    let tx = Mutex::new(tx);
    let (addr, _tls) = mini(&options(""), Duration::from_secs(30), move |req: &Request| {
        let limit = if req.path() == "/long" { 30 } else { 2 };
        let t0 = Instant::now();
        let mut left = false;
        while !left && t0.elapsed() < Duration::from_secs(limit) {
            left = client_left();
            std::thread::sleep(Duration::from_millis(5));
        }
        let _ = tx.lock().unwrap().send(left);
        Response::new(status(204))
    });
    let get = |path: &str| format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
    let wait = Duration::from_secs(60);
    // It stays: not gone, and answered.
    let mut s = dial(addr).unwrap();
    s.write_all(get("/short").as_bytes()).unwrap();
    assert!(!found.recv_timeout(wait).unwrap());
    let mut head = [0u8; 12];
    s.read_exact(&mut head).unwrap();
    assert_eq!(&head, b"HTTP/1.1 204");
    // It leaves.
    let mut s = dial(addr).unwrap();
    s.write_all(get("/long").as_bytes()).unwrap();
    drop(s);
    assert!(found.recv_timeout(wait).unwrap());
    // Over TLS: the same two.
    let (mut s, _) = tls_to(addr, None, b"http/1.1").unwrap();
    s.write_all(get("/short").as_bytes()).unwrap();
    assert!(!found.recv_timeout(wait).unwrap());
    let (mut s, _) = tls_to(addr, None, b"http/1.1").unwrap();
    s.write_all(get("/long").as_bytes()).unwrap();
    // (As a client that is killed: the connection ends without the alert of a TLS close.)
    s.tcp().shutdown(std::net::Shutdown::Both).unwrap();
    assert!(found.recv_timeout(wait).unwrap());
}

trait ReadWrite: Read + Write {}
impl<T: Read + Write> ReadWrite for T {}

#[test]
fn an_idle_connection_does_not_hold_a_worker() {
    let (addr, _tls) = mini(&options(""), Duration::from_millis(300), |_req: &Request| {
        Response::new(status(204))
    });
    // No byte at all; the first byte of a TLS handshake and nothing after; half a request.
    for first in [&b""[..], &b"\x16"[..], &b"\x16\x03\x01\x02\x00\x01\x00"[..], &b"GET / HT"[..]] {
        let mut s = dial(addr).unwrap();
        s.write_all(first).unwrap();
        let t0 = Instant::now();
        let mut buf = [0u8; 64];
        // The server closes the connection by itself, within its idle time.
        let n = s.read(&mut buf).unwrap_or(0);
        assert_eq!(n, 0, "{first:?}");
        assert!(t0.elapsed() < Duration::from_secs(5), "{first:?}: closed after {:?}", t0.elapsed());
    }
    // And a connection that speaks is served as ever.
    assert_eq!(exchange(&mut dial(addr).unwrap(), "GET", "/", "localhost", b"").0, 204);
}

#[test]
fn tls_can_be_turned_off() {
    let (_api, s) = server("tls=0");
    assert_eq!(s.https_url(), None);
    assert_eq!(s.tls().status(), serde_json::json!({"enabled": false}));
    assert_eq!(exchange(&mut dial(s.addr()).unwrap(), "GET", "/v1/models", "localhost", b"").0, 200);
    // A TLS client gets no TLS answer.
    let mut c = dial(s.addr()).unwrap();
    c.write_all(b"\x16\x03\x01\x00\x05\x01\x00\x00\x01\x00").unwrap();
    c.set_read_timeout(Some(Duration::from_millis(500))).unwrap();
    let mut buf = [0u8; 16];
    let n = c.read(&mut buf).unwrap_or(0);
    assert!(n == 0 || buf[0] != 0x16, "{:?}", &buf[..n]);
    // It says so to who asks before choosing (a client that was given no scheme), and such a
    // client then speaks plain HTTP to it, wherever it is.
    let hello = exchange(&mut dial(s.addr()).unwrap(), "GET", "/v1/cluster/hello", "localhost", b"").2;
    assert_eq!(serde_json::from_slice::<Value>(&hello).unwrap()["tls"], false);
    let t = Target::parse(&s.addr().to_string()).unwrap();
    for local in [true, false] {
        let w = peer::connect_as(&t, &Known::in_dir(None), local).unwrap();
        assert!(matches!(w, Wire::Plain(_)));
        assert_eq!(
            peer::call(w, "GET", "/v1/models", b"", Duration::from_secs(5), 1 << 20).unwrap().0,
            200
        );
    }
    s.stop().unwrap();
}

/// A server named without a scheme: plain HTTP when it is local, TLS when it is not (it says
/// that it serves TLS), with its certificate trusted on first use.
#[test]
fn a_server_without_a_scheme() {
    let (_api, s) = server("");
    let hello = exchange(&mut dial(s.addr()).unwrap(), "GET", "/v1/cluster/hello", "localhost", b"").2;
    assert_eq!(serde_json::from_slice::<Value>(&hello).unwrap()["tls"], true);
    let tmp = TempDir::new("auto");
    let known = Known::in_dir(Some(&tmp.0));
    let t = Target::parse(&s.addr().to_string()).unwrap();
    assert!(matches!(peer::connect_as(&t, &known, true).unwrap(), Wire::Plain(_)));
    assert_eq!(known.get(&t.addr), None);
    for _ in 0..2 {
        let w = peer::connect_as(&t, &known, false).unwrap();
        assert!(matches!(w, Wire::Https(_)));
        assert_eq!(
            peer::call(w, "GET", "/v1/models", b"", Duration::from_secs(5), 1 << 20).unwrap().0,
            200
        );
    }
    let key_fp = tls::parse_fingerprint(s.tls().status()["key_fingerprint"].as_str().unwrap()).unwrap();
    assert_eq!(known.get(&t.addr), Some(key_fp));
    // Once its certificate is known, it is never spoken to in plain HTTP again, and another
    // key there is refused.
    known.put(&t.addr, &[5; 32]).unwrap();
    assert!(peer::connect_as(&t, &known, false).is_err());
    s.stop().unwrap();
}

#[test]
fn local_and_public_addresses() {
    let local = [
        "127.0.0.1",
        "127.8.9.10",
        "::1",
        "10.0.0.1",
        "10.255.255.255",
        "172.16.0.1",
        "172.31.255.254",
        "192.168.0.50",
        "169.254.1.1",
        "100.64.0.1",
        "100.127.255.255",
        "fc00::1",
        "fd12:3456:789a::1",
        "fe80::1",
        "febf::1",
        "::ffff:192.168.1.1",
        "::ffff:127.0.0.1",
    ];
    let other = [
        "8.8.8.8",
        "1.1.1.1",
        "168.100.244.251",
        "172.15.255.255",
        "172.32.0.1",
        "192.167.1.1",
        "192.169.1.1",
        "100.63.255.255",
        "100.128.0.1",
        "169.253.1.1",
        "11.0.0.1",
        "2001:4860:4860::8888",
        "fec0::1",
        "fbff::1",
        "::ffff:8.8.8.8",
    ];
    for a in local {
        let ip: IpAddr = a.parse().unwrap();
        assert!(tls::is_local(ip), "{a} is local");
        assert!(!tls::is_public(ip), "{a} is not public");
    }
    for a in other {
        let ip: IpAddr = a.parse().unwrap();
        assert!(!tls::is_local(ip), "{a} is not local");
        assert!(tls::is_public(ip), "{a} is public");
    }
    // Neither local nor an address to be reached at.
    for a in ["0.0.0.0", "::", "224.0.0.1", "255.255.255.255", "ff02::1", "0.1.2.3"] {
        let ip: IpAddr = a.parse().unwrap();
        assert!(!tls::is_local(ip) && !tls::is_public(ip), "{a}");
    }
    assert_eq!(
        tls::canonical("::ffff:10.1.2.3".parse().unwrap()),
        "10.1.2.3".parse::<IpAddr>().unwrap()
    );
}

fn bound(addr: &str, public: u16) -> Bound {
    Bound {
        addr: addr.parse().unwrap(),
        public,
    }
}

fn plain<'a>(method: &'a str, target: &'a str, host: Option<&'a str>, peer: &str, local: &str) -> PlainRequest<'a> {
    PlainRequest {
        method,
        target,
        host,
        peer: Some(peer.parse().unwrap()),
        local: Some(local.parse().unwrap()),
    }
}

#[test]
fn plain_http_is_for_local_clients() {
    let t = Tls::new(&options("public_ip=203.0.113.9"), vec![bound("0.0.0.0:8080", 8080)]).unwrap();
    let here = "192.0.2.10:8080";
    // Local clients are served, whatever they ask.
    for peer in [
        "127.0.0.1:5000",
        "[::1]:5000",
        "10.1.2.3:5000",
        "192.168.0.51:1",
        "169.254.7.7:1",
        "100.64.3.3:1",
        "[fd00::2]:1",
        "[fe80::2]:1",
    ] {
        for method in ["GET", "POST", "DELETE"] {
            let r = plain(method, "/v1/chat/completions", Some("box:8080"), peer, here);
            assert_eq!(t.plain_http(&r), Verdict::Serve, "{method} from {peer}");
            assert_eq!(gate(&t, &r), None);
        }
    }
    // So is this machine itself, by any of its addresses: the one given as its public one,
    // and the one the client connected to.
    assert_eq!(
        t.plain_http(&plain("POST", "/v1/models", None, "203.0.113.9:4000", here)),
        Verdict::Serve
    );
    assert_eq!(
        t.plain_http(&plain("POST", "/v1/models", None, "192.0.2.10:4000", here)),
        Verdict::Serve
    );
    // A request without a client address is not a socket's (the library's own callers).
    let mut r = plain("POST", "/v1/models", None, "8.8.8.8:1", here);
    r.peer = None;
    assert_eq!(t.plain_http(&r), Verdict::Serve);

    // Any other client: a page load is redirected to https on the same host and port, with
    // its path and query.
    let remote = "198.51.100.7:40000";
    let r = plain("GET", "/chat?x=1&y=%20", Some("ai.example.com:8080"), remote, here);
    assert_eq!(
        t.plain_http(&r),
        Verdict::Redirect("https://ai.example.com:8080/chat?x=1&y=%20".into())
    );
    let (code, location, _, body) = gate(&t, &r).unwrap();
    assert_eq!(
        (code, location.as_deref()),
        (308, Some("https://ai.example.com:8080/chat?x=1&y=%20"))
    );
    assert!(String::from_utf8_lossy(&body).contains("https://ai.example.com:8080/chat"));
    assert_eq!(
        t.plain_http(&plain("HEAD", "/", Some("192.0.2.10:8080"), remote, here)),
        Verdict::Redirect("https://192.0.2.10:8080/".into())
    );
    assert_eq!(
        t.plain_http(&plain(
            "GET",
            "/",
            Some("[2001:db8::5]:8080"),
            "[2001:db8::99]:1",
            "[2001:db8::5]:8080"
        )),
        Verdict::Redirect("https://[2001:db8::5]:8080/".into())
    );
    // No Host, or one that is not a host: the address the client connected to.
    for host in [None, Some("evil.example/\r\nSet-Cookie: x"), Some("a b"), Some("")] {
        assert_eq!(
            t.plain_http(&plain("GET", "/x", host, remote, here)),
            Verdict::Redirect("https://192.0.2.10:8080/x".into()),
            "{host:?}"
        );
    }
    // A target that is not a path goes to the root.
    assert_eq!(
        t.plain_http(&plain("GET", "http://other.example/", Some("h:8080"), remote, here)),
        Verdict::Redirect("https://h:8080/".into())
    );

    // Anything else is refused, in the API's error shape, and told where to go.
    for method in ["POST", "PUT", "DELETE", "PATCH", "OPTIONS"] {
        let r = plain(method, "/v1/chat/completions", Some("ai.example.com:8080"), remote, here);
        assert_eq!(
            t.plain_http(&r),
            Verdict::Refuse("https://ai.example.com:8080/v1/chat/completions".into()),
            "{method}"
        );
        let (code, location, content_type, body) = gate(&t, &r).unwrap();
        assert_eq!((code, location, content_type), (403, None, "application/json"));
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            (&v["error"]["code"], &v["error"]["type"]),
            (&json("https_required"), &json("permission_error"))
        );
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("https://ai.example.com:8080/v1/chat/completions"),
            "{v}"
        );
    }
    // The Hugging Face token's endpoint as any other: a token is not taken in the clear.
    for method in ["PUT", "POST", "DELETE"] {
        let r = plain(method, "/v1/settings/hf-token", Some("ai.example.com:8080"), remote, here);
        assert_eq!(
            t.plain_http(&r),
            Verdict::Refuse("https://ai.example.com:8080/v1/settings/hf-token".into()),
            "{method}"
        );
        assert_eq!(gate(&t, &r).unwrap().0, 403, "{method}");
    }
    // Anthropic's clients read Anthropic's shape.
    let (code, _, _, body) = gate(&t, &plain("POST", "/v1/messages", Some("h:8080"), remote, here)).unwrap();
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!((code, &v["type"]), (403, &json("error")), "{v}");

    // What a node that joins a cluster asks before it has a link stays open, and only that.
    for target in ["/v1/cluster/hello", "/v1/cluster/hello/", "/cluster/hello", "/v1/cluster/hello?x=1"] {
        assert_eq!(
            t.plain_http(&plain("GET", target, Some("h:8080"), remote, here)),
            Verdict::Serve,
            "{target}"
        );
    }
    assert!(matches!(
        t.plain_http(&plain("POST", "/v1/cluster/hello", Some("h:8080"), remote, here)),
        Verdict::Refuse(_)
    ));
    assert!(matches!(
        t.plain_http(&plain("GET", "/v1/cluster", Some("h:8080"), remote, here)),
        Verdict::Redirect(_)
    ));
    assert!(matches!(
        t.plain_http(&plain("POST", "/v1/cluster/join", Some("h:8080"), remote, here)),
        Verdict::Refuse(_)
    ));
    assert!(matches!(
        t.plain_http(&plain("GET", "/health", Some("h:8080"), remote, here)),
        Verdict::Redirect(_)
    ));

    // The opt-outs: plain HTTP for everyone, and no TLS at all.
    for o in ["allow_plain_http=1", "tls=0"] {
        let t = Tls::new(&options(o), vec![bound("0.0.0.0:8080", 8080)]).unwrap();
        for method in ["GET", "POST"] {
            assert_eq!(
                t.plain_http(&plain(method, "/v1/models", Some("h:8080"), remote, here)),
                Verdict::Serve,
                "{o}"
            );
        }
    }
}

#[test]
fn redirects_know_the_public_ports() {
    // The listener of public port 80 sends to the listener of public port 443.
    let t = Tls::new(
        &options(""),
        vec![bound("0.0.0.0:8080", 80), bound("0.0.0.0:8443", 443), bound("0.0.0.0:9000", 9000)],
    )
    .unwrap();
    let remote = "198.51.100.7:40000";
    assert_eq!(
        t.plain_http(&plain("GET", "/a", Some("ai.example.com"), remote, "192.0.2.10:8080")),
        Verdict::Redirect("https://ai.example.com/a".into())
    );
    // A request to the public port 443 in plain HTTP stays there.
    assert_eq!(
        t.plain_http(&plain("GET", "/a", Some("ai.example.com:443"), remote, "192.0.2.10:8443")),
        Verdict::Redirect("https://ai.example.com/a".into())
    );
    // Another listener: its own port.
    assert_eq!(
        t.plain_http(&plain("GET", "/a", Some("ai.example.com:9000"), remote, "192.0.2.10:9000")),
        Verdict::Redirect("https://ai.example.com:9000/a".into())
    );
    // Port 80 alone: the same port serves HTTPS.
    let t = Tls::new(&options(""), vec![bound("0.0.0.0:8080", 80)]).unwrap();
    assert_eq!(
        t.plain_http(&plain("GET", "/a", Some("ai.example.com"), remote, "192.0.2.10:8080")),
        Verdict::Redirect("https://ai.example.com:80/a".into())
    );
}

#[cfg(any(unix, target_os = "fullrust"))]
fn mode(p: &std::path::Path) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(p).unwrap().permissions().mode() & 0o777
}

fn names(list: &[&str]) -> BTreeSet<String> {
    list.iter().map(|s| s.to_string()).collect()
}

#[test]
fn the_self_signed_certificate_is_made_once_and_kept() {
    let tmp = TempDir::new("self");
    let dir = tmp.0.join("tls");
    let at = tls::now();
    let wanted = names(&["localhost", "box", "127.0.0.1", "::1", "192.168.0.50", "ya4abmq.g-dns.net"]);
    let (a, made) = tls::load_or_make(Some(&dir), &wanted, at).unwrap();
    assert!(made);
    assert!(a.self_signed);
    assert_eq!(a.names, wanted);
    // Valid now, and for no longer than browsers accept (398 days).
    assert!(a.not_before <= at && at < a.not_after);
    assert!(
        a.not_after - a.not_before <= 398 * 86_400,
        "{} days",
        (a.not_after - a.not_before) / 86_400
    );
    assert!(a.not_after - a.not_before >= 360 * 86_400);
    for n in ["localhost", "BOX", "127.0.0.1", "::1", "192.168.0.50"] {
        assert!(a.covers(n), "{n}");
    }
    assert!(!a.covers("other") && !a.covers("192.168.0.51"));
    // The files: private to the user, the key an EC (P-256) one.
    let (key_file, cert_file) = (dir.join("self.key"), dir.join("self.crt"));
    let key_pem = std::fs::read_to_string(&key_file).unwrap();
    assert!(key_pem.contains("BEGIN EC PRIVATE KEY"));
    assert!(std::fs::read_to_string(&cert_file).unwrap().contains("BEGIN CERTIFICATE"));
    #[cfg(any(unix, target_os = "fullrust"))]
    assert_eq!((mode(&dir), mode(&key_file), mode(&cert_file)), (0o700, 0o600, 0o600));
    // Nothing else was left there.
    let mut files: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    files.sort();
    assert_eq!(files, ["self.crt", "self.key"]);

    // Asked again, for the same names or fewer: the same certificate.
    let (b, made) = tls::load_or_make(Some(&dir), &wanted, at + 60).unwrap();
    assert!(!made);
    assert_eq!((b.cert_sha256, b.key_sha256), (a.cert_sha256, a.key_sha256));
    let (b, made) = tls::load_or_make(Some(&dir), &names(&["localhost", "127.0.0.1"]), at + 60).unwrap();
    assert!(!made);
    assert_eq!(b.cert_sha256, a.cert_sha256);

    // A new name: another certificate, for the same key, that still covers the old names.
    let mut more = wanted.clone();
    more.insert("203.0.113.9".into());
    more.insert("zmaheci.g-dns.net".into());
    let (c, made) = tls::load_or_make(Some(&dir), &more, at + 120).unwrap();
    assert!(made);
    assert_ne!(c.cert_sha256, a.cert_sha256);
    assert_eq!(c.key_sha256, a.key_sha256);
    assert_eq!(c.names, more);
    assert_eq!(std::fs::read_to_string(&key_file).unwrap(), key_pem);
    #[cfg(any(unix, target_os = "fullrust"))]
    assert_eq!((mode(&key_file), mode(&cert_file)), (0o600, 0o600));
    // The old names are kept when fewer are wanted later (no new certificate for a name that
    // comes and goes).
    let (d, made) = tls::load_or_make(Some(&dir), &names(&["localhost", "198.51.100.1"]), at + 180).unwrap();
    assert!(made);
    assert!(d.names.is_superset(&more) && d.covers("198.51.100.1"));

    // Near its end: made again, the key kept.
    let late = d.not_after - 29 * 86_400;
    let (e, made) = tls::load_or_make(Some(&dir), &names(&["localhost"]), late).unwrap();
    assert!(made);
    assert_eq!(e.key_sha256, a.key_sha256);
    assert!(e.not_after > d.not_after && late < e.not_after);
    // Not yet near it: kept.
    let (f, made) = tls::load_or_make(Some(&dir), &names(&["localhost"]), e.not_after - 31 * 86_400).unwrap();
    assert!(!made);
    assert_eq!(f.cert_sha256, e.cert_sha256);

    // A certificate file that is not one, or not this key's: made again.
    std::fs::write(&cert_file, "not a certificate").unwrap();
    let (g, made) = tls::load_or_make(Some(&dir), &names(&["localhost"]), late).unwrap();
    assert!(made);
    assert_eq!(g.key_sha256, a.key_sha256);
    let other = TempDir::new("self-other");
    let (h, _) = tls::load_or_make(Some(&other.0), &names(&["localhost"]), late).unwrap();
    std::fs::copy(other.0.join("self.crt"), &cert_file).unwrap();
    let (i, made) = tls::load_or_make(Some(&dir), &names(&["localhost"]), late).unwrap();
    assert!(made);
    assert_eq!(i.key_sha256, a.key_sha256);
    assert_ne!(i.key_sha256, h.key_sha256);

    // Without a directory: a certificate of the process's own, another one each time.
    let (m1, _) = tls::load_or_make(None, &wanted, at).unwrap();
    let (m2, _) = tls::load_or_make(None, &wanted, at).unwrap();
    assert_ne!(m1.key_sha256, m2.key_sha256);
}

/// A client that trusts exactly the server's certificate accepts it for the names it carries
/// (the name, the validity and the usage are checked as for any certificate).
#[test]
fn the_certificate_verifies_for_the_names_it_carries() {
    let tmp = TempDir::new("verify");
    let (_api, s) = server(&format!("tls_dir={}", tmp.0.display()));
    let addr = s.addr();
    s.tls().fingerprint().unwrap();
    let cert_pem = std::fs::read_to_string(tmp.0.join("self.crt")).unwrap();
    let connect = |name: &str| {
        let mut roots = RootCertStore::new();
        roots.add_pem(&cert_pem).unwrap();
        let config = Config::builder()
            .rng(Arc::new(purecrypto::rng::OsRng))
            .tls_only()
            .roots(roots)
            .server_name(name)
            .build();
        Https::with_config(dial(addr).unwrap(), &config).map(|_| ())
    };
    connect("localhost").unwrap();
    connect("127.0.0.1").unwrap();
    assert!(connect("elsewhere.example").is_err());
    assert!(connect("10.9.8.7").is_err());
    // The server's own view of what it is for: this machine's names, its listener's address.
    let st = s.tls().status();
    let listed: Vec<&str> = st["names"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
    for n in ["localhost", "127.0.0.1", "::1"] {
        assert!(listed.contains(&n), "{n} in {listed:?}");
    }
    s.stop().unwrap();
}

#[test]
fn the_certificate_follows_the_machines_addresses() {
    let tmp = TempDir::new("follow");
    let o = options(&format!(
        "tls_dir={}; public_ip=168.100.244.251; tls_name=AI.Example.com.",
        tmp.0.display()
    ));
    let t = Tls::new(&o, vec![bound("192.0.2.10:8080", 8080), bound("0.0.0.0:8443", 443)]).unwrap();
    let wanted = t.wanted_names();
    // The names of the machine, the listener's address, the public address and the g-dns.net
    // name of each address that is not loopback.
    for n in [
        "localhost",
        "127.0.0.1",
        "::1",
        "192.0.2.10",
        "168.100.244.251",
        "vbspj6y.g-dns.net",
        "ai.example.com",
    ] {
        assert!(wanted.contains(n), "{n} in {wanted:?}");
    }
    assert!(wanted.contains(&crate::server::gdns::name("192.0.2.10".parse().unwrap())));
    assert!(!wanted.contains("0.0.0.0") && !wanted.contains(&crate::server::gdns::name("127.0.0.1".parse().unwrap())));
    // Nothing is made before the certificate is first used.
    assert!(!t.refresh().unwrap());
    assert!(!tmp.0.join("self.crt").exists());
    assert_eq!(t.status()["fingerprint"], Value::Null);
    let a = t.own().unwrap();
    assert_eq!(a.names, wanted);
    assert!(!t.refresh().unwrap());
    // An address a member of the cluster sees this machine at: in the next certificate, with
    // its g-dns.net name; the key stays.
    t.set_observed(vec!["203.0.113.77".parse().unwrap(), "127.0.0.1".parse().unwrap()]);
    assert!(t.is_local("203.0.113.77".parse().unwrap()));
    assert!(t.refresh().unwrap());
    let b = t.own().unwrap();
    assert_ne!(b.cert_sha256, a.cert_sha256);
    assert_eq!(b.key_sha256, a.key_sha256);
    assert!(b.covers("203.0.113.77") && b.covers(&crate::server::gdns::name("203.0.113.77".parse().unwrap())));
    assert!(b.names.is_superset(&a.names));
    assert!(!t.refresh().unwrap());
    // A server started later on the same directory serves the same certificate.
    let t2 = Tls::new(&o, vec![bound("192.0.2.10:8080", 8080)]).unwrap();
    assert_eq!(t2.own().unwrap().cert_sha256, b.cert_sha256);
}

#[test]
fn a_certificate_of_ones_own() {
    let tmp = TempDir::new("own");
    // (Any certificate and key: here one made for another name.)
    let (made, _) = tls::load_or_make(Some(&tmp.0), &names(&["ai.example.com"]), tls::now()).unwrap();
    let (cert, key) = (tmp.0.join("self.crt"), tmp.0.join("self.key"));
    let (_api, s) = server(&format!("tls_cert={}; tls_key={}", cert.display(), key.display()));
    assert_eq!(s.tls().fingerprint().unwrap(), made.cert_sha256);
    assert!(s.tls().summary().unwrap().contains("--tls-cert"));
    // Served to every client, whatever name it asks for.
    for sni in [None, Some("localhost"), Some("ai.example.com")] {
        assert_eq!(tls_to(s.addr(), sni, b"http/1.1").unwrap().1, made.cert_sha256);
    }
    assert!(!s.tls().refresh().unwrap());
    s.stop().unwrap();
    // One without the other, or files that are not there: an error at start.
    assert!(Tls::new(&options(&format!("tls_cert={}", cert.display())), vec![]).is_err());
    assert!(Tls::new(&options("tls_cert=/nonexistent/c.pem; tls_key=/nonexistent/k.pem"), vec![]).is_err());
    assert!(Tls::new(&options(&format!("tls_cert={}; tls_key={}", key.display(), key.display())), vec![]).is_err());
}

#[test]
fn outgoing_connections_pin_the_certificate() {
    let (_api, s) = server("model=m=/nonexistent/model; api_key=k; local_admin=0");
    let addr = s.addr();
    let fp = s.tls().fingerprint().unwrap();
    let key_fp = tls::parse_fingerprint(s.tls().status()["key_fingerprint"].as_str().unwrap()).unwrap();
    let models = |w: Wire| peer::call_with_key(w, "GET", "/v1/models", Some("k"), b"", "localhost").unwrap().0;
    let none = Known::in_dir(None);
    // The certificate's fingerprint, or its key's: accepted.
    for pin in [fp, key_fp] {
        let s = tls_client::connect(&pinned(addr, pin), &none, &|| dial(addr)).unwrap();
        assert_eq!(models(Wire::Https(Box::new(s))), 200);
    }
    // Another fingerprint: refused before anything is sent.
    let e = tls_client::connect(&pinned(addr, [7; 32]), &none, &|| dial(addr))
        .map(|_| ())
        .unwrap_err();
    assert!(
        e.to_string().contains("not the one pinned") && e.to_string().contains(&tls::colons(&fp)),
        "{e}"
    );

    // Without a pin, a certificate no public authority vouches for is trusted on first use,
    // and recorded.
    let tmp = TempDir::new("known");
    let known = Known::in_dir(Some(&tmp.0));
    let target = Target::parse(&format!("https://{addr}")).unwrap();
    assert_eq!(known.get(&target.addr), None);
    let c = tls_client::connect(&target, &known, &|| dial(addr)).unwrap();
    assert_eq!(models(Wire::Https(Box::new(c))), 200);
    assert_eq!(known.get(&target.addr), Some(key_fp));
    let file = tmp.0.join("known_peers.json");
    let recorded: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    assert_eq!(recorded["peers"][&target.addr]["key_sha256"], tls::hex(&key_fp));
    #[cfg(any(unix, target_os = "fullrust"))]
    assert_eq!((mode(&tmp.0), mode(&file)), (0o700, 0o600));
    // The same server again: accepted.
    tls_client::connect(&target, &known, &|| dial(addr)).unwrap();
    // Another key at that address later: refused, and the record stays.
    known.put(&target.addr, &[9; 32]).unwrap();
    let e = tls_client::connect(&target, &known, &|| dial(addr)).map(|_| ()).unwrap_err();
    assert!(
        e.to_string().contains("changed") && e.to_string().contains("Nothing was sent"),
        "{e}"
    );
    assert_eq!(known.get(&target.addr), Some([9; 32]));
    // A pin given by hand wins over the record.
    tls_client::connect(&pinned(addr, fp), &known, &|| dial(addr)).unwrap();

    // The commands' way in (`--server https://...,fingerprint=...`): the status and the JSON.
    let (st, v) = cluster::control(
        &format!("https://{addr},fingerprint={}", tls::colons(&fp)),
        Some("k"),
        "GET",
        "/v1/models",
        None,
    )
    .unwrap();
    assert_eq!((st, &v["data"][0]["id"]), (200, &json("m")));
    let (st, _) = cluster::control(
        &format!("https://{addr},fingerprint={}", tls::hex(&fp)),
        None,
        "GET",
        "/v1/models",
        None,
    )
    .unwrap();
    assert_eq!(st, 401);
    let e = cluster::control(
        &format!("https://{addr},fingerprint={}", tls::hex(&[1; 32])),
        Some("k"),
        "GET",
        "/v1/models",
        None,
    )
    .unwrap_err();
    assert!(format!("{e:#}").contains("not the one pinned"), "{e:#}");
    // Without a scheme, an address of this machine is spoken to in plain HTTP, as before.
    let (st, _) = cluster::control(&addr.to_string(), Some("k"), "GET", "/v1/models", None).unwrap();
    assert_eq!(st, 200);
    let (st, _) = cluster::control(&format!("http://{addr}/"), Some("k"), "GET", "/v1/models", None).unwrap();
    assert_eq!(st, 200);

    // A static peer over HTTPS, pinned: its models are listed here.
    let (front, f) = server(&format!("peer=https://{addr},key=k,fingerprint={}", tls::hex(&fp)));
    let listed = |api: &Arc<Api>| {
        let r = api.handle(&ApiRequest::new("GET", "/v1/models", None, Vec::new())).collect();
        let v: Value = serde_json::from_slice(&r.body).unwrap();
        v["data"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["id"].as_str().map(str::to_string))
            .collect::<Vec<_>>()
    };
    assert_eq!(listed(&front), ["m"]);
    f.stop().unwrap();
    // With the wrong fingerprint the peer is not used.
    let (front, f) = server(&format!("peer=https://{addr},key=k,fingerprint={}", tls::hex(&[3; 32])));
    assert!(listed(&front).is_empty());
    f.stop().unwrap();
    s.stop().unwrap();
}

#[test]
fn addresses_and_fingerprints_parse() {
    let fp = [0xabu8; 32];
    for text in [
        tls::hex(&fp),
        tls::colons(&fp),
        tls::colons(&fp).to_lowercase(),
        format!("sha256:{}", tls::hex(&fp)),
        format!("  {} ", tls::hex(&fp)),
    ] {
        assert_eq!(tls::parse_fingerprint(&text).unwrap(), fp, "{text}");
    }
    for bad in ["", "abcd", &"zz".repeat(32), &"ab".repeat(31), &"ab".repeat(33)] {
        assert!(tls::parse_fingerprint(bad).is_err(), "{bad}");
    }
    assert_eq!(tls::colons(&[0x0a, 0xff]), "0A:FF");

    let t = Target::parse("box:8080").unwrap();
    assert_eq!(
        (t.addr.as_str(), t.scheme, t.pin, t.host()),
        ("box:8080", Scheme::Auto, None, "box")
    );
    let t = Target::parse(" https://[2001:db8::1]:8443/ ").unwrap();
    assert_eq!(
        (t.addr.as_str(), t.scheme, t.host()),
        ("[2001:db8::1]:8443", Scheme::Https, "2001:db8::1")
    );
    assert_eq!(Target::parse("http://10.0.0.1:1").unwrap().scheme, Scheme::Http);
    for bad in ["", "box", "https://box", "https://box:8080/v1", "box:port", "ftp://box:1"] {
        assert!(Target::parse(bad).is_err(), "{bad}");
    }
    let t = Target::parse_spec(&format!("box:1,fingerprint={}", tls::colons(&fp))).unwrap();
    assert_eq!((t.scheme, t.pin), (Scheme::Https, Some(fp)));
    assert!(Target::parse_spec(&format!("http://box:1,fingerprint={}", tls::hex(&fp))).is_err());
    assert!(Target::parse_spec("box:1,key=x").is_err());
    assert!(Target::parse("LocalHost:1").unwrap().loopback() && Target::parse("[::1]:1").unwrap().loopback());
    assert!(!Target::parse("10.0.0.1:1").unwrap().loopback());

    assert_eq!(tls::split_host("h:1"), ("h", Some(1)));
    assert_eq!(tls::split_host("h"), ("h", None));
    assert_eq!(tls::split_host("[::1]:9"), ("::1", Some(9)));
    assert_eq!(tls::split_host("[::1]"), ("::1", None));
    assert_eq!(tls::split_host("::1"), ("::1", None));

    let l = tls::ListenSpec::parse("0.0.0.0:8443, public=443").unwrap();
    assert_eq!((l.addr.as_str(), l.public), ("0.0.0.0:8443", Some(443)));
    assert_eq!(tls::ListenSpec::parse("[::]:80").unwrap().public, None);
    for bad in ["", ",public=443", "a:1,public=0", "a:1,public=x", "a:1,tls=1"] {
        assert!(tls::ListenSpec::parse(bad).is_err(), "{bad}");
    }
    let p = PeerSpec::parse("https://h:1,key=k").unwrap();
    assert_eq!(p.target(), Target::parse("https://h:1").unwrap());
}

#[test]
fn the_options_of_the_listeners() {
    let o =
        ServerOptions::from_pairs("listen=0.0.0.0:8443,public=443; listen_more=127.0.0.1:8080; listen_more=[::]:8081,public=80").unwrap();
    assert_eq!((o.listen.as_str(), o.listen_public), ("0.0.0.0:8443", Some(443)));
    assert_eq!(o.listen_more.len(), 2);
    assert_eq!((o.listen_more[1].addr.as_str(), o.listen_more[1].public), ("[::]:8081", Some(80)));
    // A configuration file's list: the first is the listener, the others come after it.
    let o = ServerOptions::from_json(
        &serde_json::json!({"listen": ["127.0.0.1:8080", "0.0.0.0:8443,public=443"], "tls": false, "allow_plain_http": true}),
    )
    .unwrap();
    assert_eq!(
        (o.listen.as_str(), o.listen_public, o.listen_more.len()),
        ("127.0.0.1:8080", None, 1)
    );
    assert_eq!(o.listen_more[0].public, Some(443));
    assert!(!o.tls && o.allow_plain_http);
    // Loopback only when every listener is: one that is not opens the server to the network,
    // and the rules of a server on the network apply (keys, the read-only management API).
    assert!(
        ServerOptions::from_pairs("listen=127.0.0.1:1; listen_more=[::1]:2")
            .unwrap()
            .loopback_only()
    );
    assert!(
        !ServerOptions::from_pairs("listen=127.0.0.1:1; listen_more=0.0.0.0:2")
            .unwrap()
            .loopback_only()
    );
    assert!(!ServerOptions::from_pairs("listen=0.0.0.0:1").unwrap().loopback_only());
    let (api, s) = server("listen_more=0.0.0.0:0");
    assert!(!api.admin());
    s.stop().unwrap();
    // The defaults: TLS on, plain HTTP for local clients, the state in memory for the
    // library's own tests.
    let d = ServerOptions::default();
    assert!(d.tls && !d.allow_plain_http && d.tls_dir.is_none());
    let o = ServerOptions::from_pairs("tls_dir=/x/y; public_ip=::ffff:1.2.3.4; tls_name=a.example").unwrap();
    assert_eq!(o.tls_dir, Some(PathBuf::from("/x/y")));
    assert_eq!(o.public_ip, Some("::ffff:1.2.3.4".parse().unwrap()));
    assert_eq!(ServerOptions::from_pairs("tls_dir=none").unwrap().tls_dir, None);
    assert!(ServerOptions::from_pairs("public_ip=box").is_err());
    assert!(ServerOptions::from_pairs("listen=a:1,public=").is_err());
}

/// A state directory that cannot be used does not take HTTPS away: the certificate is then of
/// the process's own.
#[test]
fn a_state_directory_that_cannot_be_used() {
    let tmp = TempDir::new("nodir");
    std::fs::create_dir_all(&tmp.0).unwrap();
    let file = tmp.0.join("a-file");
    std::fs::write(&file, "x").unwrap();
    let t = Tls::new(
        &options(&format!("tls_dir={}", file.join("tls").display())),
        vec![bound("127.0.0.1:1", 1)],
    )
    .unwrap();
    let id = t.own().unwrap();
    assert!(id.self_signed && id.covers("localhost"));
    // The same one for as long as the process serves.
    assert_eq!(t.own().unwrap().cert_sha256, id.cert_sha256);
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "x");
}

/// One request with `Host: host` and the header lines of `extra`: the status and the JSON.
fn ask(s: &mut (impl Read + Write), method: &str, target: &str, host: &str, extra: &str) -> (u16, Value) {
    let head = format!(
        "{method} {target} HTTP/1.1\r\nHost: {host}\r\n{extra}Connection: close\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}"
    );
    s.write_all(head.as_bytes()).unwrap();
    let mut raw = Vec::new();
    let _ = s.read_to_end(&mut raw);
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n").expect("a response head");
    let status = String::from_utf8_lossy(&raw[..split]).split(' ').nth(1).unwrap().parse().unwrap();
    (status, serde_json::from_slice(&raw[split + 4..]).unwrap_or(Value::Null))
}

/// A server that listens on every address without a key is managed over a connection from
/// this machine, in plain HTTP and under TLS (the address is the socket's on both), and not
/// over one that a proxy's header, a forwarded request's mark or another `Host` says is not
/// the operator's own; nor from another address of the machine.
#[test]
fn a_connection_from_this_machine_manages() {
    let (api, s) = server("listen=0.0.0.0:0; model=m=/nonexistent/model");
    assert!(!api.admin());
    let port = s.addr().port();
    let lo = SocketAddr::from(([127, 0, 0, 1], port));
    let host = format!("127.0.0.1:{port}");
    // (`{}` lacks the address to connect to: 400 once the request is let in.)
    let connect = |https: bool, to: SocketAddr, host: &str, extra: &str| {
        if https {
            ask(
                &mut tls_to(to, Some("localhost"), b"http/1.1").unwrap().0,
                "POST",
                "/v1/cluster/connect",
                host,
                extra,
            )
        } else {
            ask(&mut dial(to).unwrap(), "POST", "/v1/cluster/connect", host, extra)
        }
    };
    let code = |v: &Value| v.pointer("/error/code").and_then(Value::as_str).unwrap_or("").to_string();
    for https in [false, true] {
        for h in [host.as_str(), "localhost", &format!("localhost:{port}")] {
            let (status, v) = connect(https, lo, h, "");
            assert_eq!(status, 400, "https {https}, Host {h}: {v}");
            assert!(v.to_string().contains("addr"), "{v}");
        }
        for extra in [
            "X-Forwarded-For: 203.0.113.9\r\n",
            "x-forwarded-for: 127.0.0.1\r\n",
            "Forwarded: for=203.0.113.9\r\n",
            "X-Real-IP: 203.0.113.9\r\n",
            "Via: 1.1 proxy\r\n",
            "X-Forwarded-Proto: https\r\n",
            "X-Forwarded-Host: box.example\r\n",
            "CF-Connecting-IP: 203.0.113.9\r\n",
            "X-Oxinfer-Forwarded: req-1\r\n",
        ] {
            let (status, v) = connect(https, lo, &host, extra);
            assert_eq!((status, code(&v).as_str()), (403, "read_only"), "https {https}, {extra:?}: {v}");
        }
        for h in ["box.example", "192.0.2.10:8080", "127.0.0.1.evil.example"] {
            let (status, v) = connect(https, lo, h, "");
            assert_eq!((status, code(&v).as_str()), (403, "read_only"), "https {https}, Host {h}: {v}");
        }
        let (status, v) = connect(https, lo, &host, "Origin: http://evil.example\r\n");
        assert_eq!(status, 403, "https {https}: {v}");
    }
    // From an address of the machine that is not a loopback one (where the system lists them):
    // a client of the network, as far as the server can tell.
    for ip in cluster::net::local_addrs() {
        let to = SocketAddr::new(ip, port);
        let Ok((mut t, _)) = tls_to(to, Some("localhost"), b"http/1.1") else {
            continue;
        };
        let (status, v) = ask(&mut t, "POST", "/v1/cluster/connect", &host, "");
        assert_eq!((status, code(&v).as_str()), (403, "read_only"), "from {ip}: {v}");
    }
    s.stop().unwrap();
    // With the server's own key the machine needs none either; with `local_admin=0` it is a
    // client like any other, with or without a key on the server.
    for (opts, want) in [
        ("listen=0.0.0.0:0; api_key=k", 400),
        ("api_key=k", 400),
        ("listen=0.0.0.0:0; local_admin=0", 403),
        ("listen=0.0.0.0:0; local_admin=0; api_key=k", 401),
        ("local_admin=0; api_key=k", 401),
    ] {
        let (_api, s) = server(opts);
        let lo = SocketAddr::from(([127, 0, 0, 1], s.addr().port()));
        let host = lo.to_string();
        for https in [false, true] {
            let (status, v) = connect(https, lo, &host, "");
            assert_eq!(status, want, "{opts}, https {https}: {v}");
            if want == 401 {
                assert!(v.to_string().contains("--no-local-admin"), "{v}");
            }
        }
        s.stop().unwrap();
    }
}

/// A single connection with a test root. Exercise the callback POST on a
/// real socket while keeping production trust and name checks intact.
#[test]
fn signed_callback_reaches_an_https_receiver() {
    let dir = TempDir::new("callback");
    let opts = options(&format!("tls_dir={}", dir.0.display()));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let tls = Tls::new(&opts, vec![Bound { addr, public: addr.port() }]).unwrap();
    tls.fingerprint().unwrap();
    let mut roots = RootCertStore::new();
    roots.add_pem(&std::fs::read_to_string(dir.0.join("self.crt")).unwrap()).unwrap();
    let config = Config::builder()
        .rng(Arc::new(purecrypto::rng::OsRng))
        .tls_only()
        .roots(roots)
        .server_name("127.0.0.1")
        .build();
    let shared = Shared::new(
        tls,
        SessionConfig::new(Arc::new(|r: &Request| {
            assert_eq!(r.method().as_str(), "POST");
            assert_eq!(r.path(), "/ready");
            let body: Value = serde_json::from_slice(r.body()).unwrap();
            assert_eq!(body["event"], "response.completed");
            assert_eq!(body["id"], "resp_one");
            Response::new(status(200)).body(Vec::new())
        })),
    );
    let origin = format!("https://{addr}");
    let service = crate::server::callback::Service::for_test(origin.clone());
    let rx = service.capture();
    let mut fields = serde_json::json!({"callback_url":format!("{origin}/ready"), "callback_secret":"test-secret-example"});
    let ticket = service.take(&mut fields).unwrap().unwrap();
    let receipt = ticket.receipt.clone();
    ticket.finish("response", "resp_one", "completed");
    assert_eq!(receipt.status(), "pending");
    let tcp = dial(addr).unwrap();
    let server = std::thread::spawn(move || {
        let _ = connection(listener.accept().unwrap().0, &shared, IO_TIMEOUT);
    });
    let (stream, _, _) = Https::with_config(tcp, &config).unwrap();
    rx.deliver(stream);
    assert_eq!(receipt.status(), "delivered");
    server.join().unwrap();
}
