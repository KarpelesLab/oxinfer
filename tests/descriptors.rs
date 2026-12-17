//! The server's open descriptors: clients that keep their connections do not hold the workers
//! while others wait, connections given up are closed, both ports serve again after the process
//! ran out of descriptors, and a one-off HTTP request of the server's own leaves no socket.
//!
//! One test, so that the process's count of descriptors (Linux: `/proc/self/fd`) is this
//! test's alone, and so that its limit can be lowered for a moment.

#![cfg(feature = "server")]

mod isolate;

use oxinfer::server::{Api, ServerOptions, fdlimit, http};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const ANSWER: Duration = Duration::from_secs(5);

/// One request on `s`, which stays open: the status of the answer, read to its end.
fn ask(s: &mut TcpStream, close: bool) -> std::io::Result<u16> {
    let bad = |m: &str| std::io::Error::other(m.to_string());
    s.set_read_timeout(Some(ANSWER))?;
    let connection = if close { "Connection: close\r\n" } else { "" };
    write!(s, "GET /health HTTP/1.1\r\nHost: localhost\r\n{connection}\r\n")?;
    let (mut raw, mut buf) = (Vec::new(), [0u8; 4096]);
    loop {
        let text = String::from_utf8_lossy(&raw).to_ascii_lowercase();
        if let Some((head, body)) = text.split_once("\r\n\r\n") {
            let length: usize = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .and_then(|v| v.trim().parse().ok())
                .ok_or_else(|| bad("no Content-Length"))?;
            if body.len() >= length {
                return head.split(' ').nth(1).and_then(|c| c.parse().ok()).ok_or_else(|| bad("no status"));
            }
        }
        match s.read(&mut buf)? {
            0 => return Err(bad("closed before its answer")),
            n => raw.extend_from_slice(&buf[..n]),
        }
    }
}

/// A new connection, one request, the answer.
fn visit(addr: SocketAddr) -> std::io::Result<u16> {
    ask(&mut TcpStream::connect_timeout(&addr, ANSWER)?, true)
}

fn serve(tune: impl FnOnce(&mut ServerOptions)) -> http::Running {
    let mut o = ServerOptions::from_pairs("").unwrap();
    o.set("listen", "127.0.0.1:0").unwrap();
    o.set("log", "0").unwrap();
    o.set("learn_dir", "none").unwrap();
    o.set("prompt_cache", "none").unwrap();
    o.set("update_check", "0").unwrap();
    tune(&mut o);
    http::start(Api::new(o).unwrap()).unwrap()
}

/// The descriptors open now (0 where they cannot be counted: the counts are then not compared).
fn open() -> u64 {
    fdlimit::open_files().unwrap_or(0)
}

/// Waits for the count of descriptors to come back to `base` (and a few).
fn settles(what: &str, base: u64) {
    let t0 = Instant::now();
    while open() > base + 4 {
        assert!(
            t0.elapsed() < Duration::from_secs(20),
            "{what}: {} descriptors are open, {base} were before",
            open()
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// As many clients as there are workers keep their connections and ask again and again, as a
/// GUI that polls does. Clients that come after them are answered all the same, and those that
/// give up before their turn leave nothing open.
fn clients_that_stay_do_not_hold_the_server() {
    let srv = serve(|o| o.set("workers", "2").unwrap());
    let addr = srv.addr();
    assert_eq!(visit(addr).unwrap(), 200);
    let base = open();
    let stop = Arc::new(AtomicBool::new(false));
    let stayers: Vec<_> = (0..2)
        .map(|_| {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let (mut conn, mut answers) = (None::<TcpStream>, 0u32);
                while !stop.load(Ordering::Relaxed) {
                    // (A connection the server closed is opened again, as a browser does.)
                    if conn.is_none() {
                        conn = TcpStream::connect_timeout(&addr, ANSWER).ok();
                    }
                    match conn.as_mut().map(|s| ask(s, false)) {
                        Some(Ok(200)) => answers += 1,
                        _ => conn = None,
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                answers
            })
        })
        .collect();
    // (Both are being served.)
    std::thread::sleep(Duration::from_millis(400));
    for n in 0..12 {
        match visit(addr) {
            Ok(status) => assert_eq!(status, 200),
            Err(e) => panic!("client {n} got no answer while two clients keep their connections: {e}"),
        }
    }
    // Clients that ask and go without waiting: their connections are closed, served or not.
    for _ in 0..200 {
        let mut s = TcpStream::connect_timeout(&addr, ANSWER).unwrap();
        let _ = s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    }
    assert_eq!(visit(addr).unwrap(), 200);
    stop.store(true, Ordering::Relaxed);
    for s in stayers {
        assert!(s.join().unwrap() > 0, "a client that stays was never answered");
    }
    settles("after the clients left", base);
    srv.stop().unwrap();
}

/// The process runs out of descriptors while connections come to the HTTP port and to the
/// cluster port. Once some are free again, both ports take connections as before.
fn both_ports_serve_again_after_running_out() {
    let Some((soft, _)) = fdlimit::limits() else { return };
    let dir = std::env::temp_dir().join(format!("oxinfer-descriptors-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let srv = serve(|o| {
        o.cluster.enabled = true;
        o.cluster.dir = Some(dir.clone());
        o.cluster.listen = Some("127.0.0.1:0".into());
    });
    let addr = srv.addr();
    assert_eq!(visit(addr).unwrap(), 200);
    let state: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("state.json")).unwrap()).unwrap();
    let cluster = SocketAddr::from(([127, 0, 0, 1], state["port"].as_u64().unwrap() as u16));
    drop(TcpStream::connect_timeout(&cluster, ANSWER).expect("the cluster port takes connections"));
    let base = open();
    // Room for a few more, then connections until none can be made (a connection of this
    // process to itself takes a descriptor at each end).
    assert!(fdlimit::set_soft(base + 24));
    let (mut held, mut ran_out) = (Vec::new(), false);
    for to in [cluster, addr] {
        for _ in 0..64 {
            match TcpStream::connect_timeout(&to, Duration::from_secs(1)) {
                Ok(s) => held.push(s),
                Err(_) => {
                    ran_out = true;
                    break;
                }
            }
            ran_out |= open() >= base + 23;
        }
        // (The listener meets the limit.)
        std::thread::sleep(Duration::from_millis(300));
    }
    drop(held);
    assert!(fdlimit::set_soft(soft));
    assert!(ran_out, "the limit was not reached");
    let t0 = Instant::now();
    while !visit(addr).is_ok_and(|s| s == 200) {
        assert!(t0.elapsed() < Duration::from_secs(20), "the HTTP port does not answer any more");
        std::thread::sleep(Duration::from_millis(100));
    }
    for _ in 0..3 {
        std::thread::sleep(Duration::from_millis(200));
        if let Err(e) = TcpStream::connect_timeout(&cluster, ANSWER) {
            panic!("the cluster port takes no connection any more: {e}");
        }
    }
    settles("after running out", base);
    srv.stop().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// A plain GET of the server's own (the release check, an image a request names) closes its
/// connection: the client library would keep it open for a next request that may never come.
#[cfg(feature = "hf")]
fn a_fetch_leaves_no_connection() {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let (mut s, _) = l.accept().unwrap();
        s.set_read_timeout(Some(ANSWER)).unwrap();
        let (mut raw, mut buf) = (Vec::new(), [0u8; 4096]);
        while !raw.windows(4).any(|w| w == b"\r\n\r\n") {
            match s.read(&mut buf) {
                Ok(n) if n > 0 => raw.extend_from_slice(&buf[..n]),
                _ => break,
            }
        }
        // As a server does: the connection is kept unless the request says otherwise. (The
        // client library keeps whatever the answer does not close.)
        let request = String::from_utf8_lossy(&raw).to_ascii_lowercase();
        let connection = if request.contains("connection: close") {
            "Connection: close\r\n"
        } else {
            ""
        };
        let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n{connection}\r\nok");
        let closed = matches!(s.read(&mut buf), Ok(0));
        let _ = tx.send((request, closed));
    });
    let base = open();
    let body = oxinfer::hf::http_get(&format!("http://{addr}/releases/latest")).unwrap();
    assert_eq!(body, b"ok");
    let (request, closed) = rx.recv_timeout(Duration::from_secs(20)).unwrap();
    assert!(request.contains("connection: close"), "{request}");
    assert!(closed, "the connection was kept open after the answer");
    settles("after a fetch", base);
}

#[test]
fn descriptors() {
    // (What a server does when it starts.)
    let (before, after) = fdlimit::raise().unwrap_or((0, 0));
    assert!(after >= before);
    #[cfg(feature = "hf")]
    a_fetch_leaves_no_connection();
    clients_that_stay_do_not_hold_the_server();
    // (Checked on Linux only: what an accept that fails for want of descriptors leaves behind
    // differs between systems.)
    if cfg!(target_os = "linux") {
        both_ports_serve_again_after_running_out();
    }
}
