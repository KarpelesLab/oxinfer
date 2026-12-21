//! A bounded fuzz run of what this server decodes from its peers and members: the framing of
//! their HTTP responses (status line, headers, a length, chunks or a close), the server-sent
//! events of a forwarded answer, their `GET /v1/cluster` state, a member's hello line and the
//! peer specs of the options. Ignored: `cargo test --lib peer_fuzz -- --ignored`
//! (`PEER_FUZZ_SECS` seconds, 60 by default; `PEER_FUZZ_SEED`).
//!
//! Each case must end in an answer or an error, within its time and without a panic: a peer
//! is another machine, its bytes are not this server's to trust.

use super::*;
use std::net::TcpListener;
use std::sync::atomic::AtomicUsize;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// Byte strings framing parsers trip on.
const TOKENS: &[&[u8]] = &[
    b"\r\n",
    b"\r\n\r\n",
    b"\n",
    b"\n\n",
    b"0\r\n\r\n",
    b"ffffffffffffffff\r\n",
    b"fffffffffffffffff\r\n",
    b"-1\r\n",
    b"1;x=y\r\n",
    b"Content-Length: 18446744073709551615\r\n",
    b"Content-Length: 99999999999999999999\r\n",
    b"Content-Length: -1\r\n",
    b"Content-Length: 0\r\n",
    b"Transfer-Encoding: chunked\r\n",
    b"Transfer-Encoding: gzip, chunked\r\n",
    b"Connection: close\r\n",
    b"Content-Type: text/event-stream\r\n",
    b"HTTP/1.1 200 OK\r\n",
    b"HTTP/1.1 999999 X\r\n",
    b"HTTP/1.1\r\n",
    b"data: {}\n\n",
    b"event: ping\n\n",
    b"event: message_start\ndata: {}\n\n",
    b": comment\n",
    b"data: [DONE]\n\n",
    b"\xff\xfe\x00",
];

fn mutate(r: &mut Rng, b: &mut Vec<u8>) {
    for _ in 0..1 + r.below(4) {
        let at = r.below(b.len() + 1);
        match r.below(8) {
            0 if !b.is_empty() => {
                let i = r.below(b.len());
                b[i] ^= 1 << r.below(8);
            }
            1 if !b.is_empty() => {
                let i = r.below(b.len());
                b[i] = r.next() as u8;
            }
            2 => {
                let t = TOKENS[r.below(TOKENS.len())];
                b.splice(at..at, t.iter().copied());
            }
            3 => b.truncate(at),
            4 if at < b.len() => {
                let end = (at + 1 + r.below(64)).min(b.len());
                b.drain(at..end);
            }
            5 if at < b.len() => {
                // A slice repeated.
                let end = (at + 1 + r.below(256)).min(b.len());
                let s = b[at..end].to_vec();
                for _ in 0..1 + r.below(8) {
                    b.splice(at..at, s.iter().copied());
                }
            }
            6 => {
                // Long runs: a header or a chunk line past the reader's bounds.
                let n = [100, 16 << 10, 70 << 10][r.below(3)];
                let c = b"a\r0\n"[r.below(4)];
                b.splice(at..at, std::iter::repeat_n(c, n));
            }
            _ => {
                let t = TOKENS[r.below(TOKENS.len())];
                b.extend_from_slice(t);
            }
        }
    }
}

fn interesting_json(r: &mut Rng) -> Value {
    match r.below(12) {
        0 => json!(0),
        1 => json!(-1),
        2 => json!(u64::MAX),
        3 => json!(i64::MIN),
        4 => json!(1e308),
        5 => json!(""),
        6 => json!("x".repeat(1 << 16)),
        7 => Value::Null,
        8 => json!([]),
        9 => json!({}),
        10 => json!(true),
        _ => json!([u64::MAX, -1, null, "far"]),
    }
}

/// `v` with one of its values (or a key) changed.
fn mutate_json(r: &mut Rng, v: &mut Value) {
    fn nodes(v: &Value, at: String, out: &mut Vec<String>) {
        out.push(at.clone());
        match v {
            Value::Object(m) => m.iter().for_each(|(k, x)| nodes(x, format!("{at}/{k}"), out)),
            Value::Array(a) => a.iter().enumerate().for_each(|(i, x)| nodes(x, format!("{at}/{i}"), out)),
            _ => {}
        }
    }
    for _ in 0..1 + r.below(3) {
        let mut all = Vec::new();
        nodes(v, String::new(), &mut all);
        let p = all[r.below(all.len())].clone();
        let new = interesting_json(r);
        let Some(x) = v.pointer_mut(&p) else { continue };
        match (r.below(4), x) {
            (0, Value::Object(m)) if !m.is_empty() => {
                let k = m.keys().nth(r.below(m.len())).unwrap().clone();
                m.remove(&k);
            }
            (1, Value::Array(a)) => {
                let n = a.first().cloned().unwrap_or(Value::Null);
                for _ in 0..1 + r.below(64) {
                    a.push(n.clone());
                }
            }
            (_, x) => *x = new,
        }
    }
}

/// A peer of the test: it answers `GET /v1/cluster` with [`Fake::node`] (whole, framed) and any
/// other request with the bytes of [`Fake::reply`] as they are, then closes.
struct Fake {
    addr: std::net::SocketAddr,
    node: Arc<Mutex<Vec<u8>>>,
    reply: Arc<Mutex<Vec<u8>>>,
    over: Arc<AtomicBool>,
    served: Arc<AtomicUsize>,
}

impl Fake {
    fn start() -> Fake {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let node = Arc::new(Mutex::new(Vec::new()));
        let reply = Arc::new(Mutex::new(Vec::new()));
        let over = Arc::new(AtomicBool::new(false));
        let served = Arc::new(AtomicUsize::new(0));
        let f = Fake {
            addr,
            node: node.clone(),
            reply: reply.clone(),
            over: over.clone(),
            served: served.clone(),
        };
        std::thread::spawn(move || {
            for s in l.incoming() {
                let Ok(mut s) = s else { break };
                if over.load(Ordering::Relaxed) {
                    break;
                }
                let (node, reply, served) = (node.clone(), reply.clone(), served.clone());
                std::thread::spawn(move || {
                    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
                    let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
                    // The request's head and its body (by its length).
                    let (mut raw, mut buf) = (Vec::new(), [0u8; 4096]);
                    let head = loop {
                        if let Some(i) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            let head = String::from_utf8_lossy(&raw[..i]).into_owned();
                            let len: usize = head
                                .lines()
                                .find_map(|l| l.strip_prefix("Content-Length: "))
                                .and_then(|n| n.trim().parse().ok())
                                .unwrap_or(0);
                            while raw.len() < i + 4 + len {
                                match s.read(&mut buf) {
                                    Ok(0) | Err(_) => return,
                                    Ok(n) => raw.extend_from_slice(&buf[..n]),
                                }
                            }
                            break head;
                        }
                        match s.read(&mut buf) {
                            Ok(0) | Err(_) => return,
                            Ok(n) => raw.extend_from_slice(&buf[..n]),
                        }
                    };
                    let out = if !head.contains("Authorization: Bearer k") {
                        // (A peer is asked without its key too: one that answers is not used.)
                        b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}".to_vec()
                    } else if head.starts_with("GET /v1/cluster ") {
                        let body = lock(&node).clone();
                        let mut out = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                            body.len()
                        )
                        .into_bytes();
                        out.extend_from_slice(&body);
                        out
                    } else if head.starts_with("POST /v1/cluster/cancel ") {
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}".to_vec()
                    } else {
                        served.fetch_add(1, Ordering::Relaxed);
                        lock(&reply).clone()
                    };
                    let _ = s.write_all(&out);
                    let _ = s.shutdown(Shutdown::Write);
                    // (Until the reader is done: a close with unread bytes would reset.)
                    let _ = s.read(&mut buf);
                });
            }
        });
        f
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        self.over.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(self.addr);
    }
}

fn node_seed() -> Value {
    json!({
        "object": "cluster.node", "version": env!("CARGO_PKG_VERSION"), "auto_models": false,
        "memory": {"free": 1u64 << 34, "budget": 1u64 << 35},
        "node": {"push": false, "moving": true, "seq": [1, 2]},
        "models": [{"id": "far", "kind": "chat", "loaded": true, "requests": 1, "parallel": 2,
            "profiles": ["a"], "forwarded": {"x": 1}}],
        "disk": [{"model": "far", "bytes": 100}],
    })
}

/// Valid answers to a forwarded request: whole, by length; streamed events in chunks; to the
/// close.
fn reply_seeds() -> Vec<Vec<u8>> {
    let body = json!({"object": "chat.completion", "choices": [{"message": {"role": "assistant", "content": "hi"}}]}).to_string();
    let events = [
        "data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
        ": keep-alive\n\n",
        "event: ping\ndata: {}\n\n",
        "data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
        "data: [DONE]\n\n",
    ];
    let mut chunked = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
    for e in events {
        chunked.extend(format!("{:x}\r\n{e}\r\n", e.len()).into_bytes());
    }
    chunked.extend(b"0\r\nX-Trailer: 1\r\n\r\n");
    let mut close = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n".to_vec();
    close.extend(events.concat().into_bytes());
    vec![
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .into_bytes(),
        format!(
            "HTTP/1.1 503 Busy\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .into_bytes(),
        chunked,
        close,
    ]
}

/// Runs `f` with the time it may take; Err: it panicked or took longer.
fn case<T>(what: &str, limit: Duration, f: impl FnOnce() -> T) -> Result<T, String> {
    let t0 = Instant::now();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|p| {
        let msg = p
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        format!("{what}: panicked: {msg}")
    })?;
    if t0.elapsed() > limit {
        return Err(format!("{what}: took {:?}", t0.elapsed()));
    }
    Ok(r)
}

/// The events of a forwarded answer, in random pieces, through the gate that holds back its
/// opening (all of them: what reaches the client is bounded by what came).
fn gate_case(r: &mut Rng, bytes: &[u8]) -> Result<(), String> {
    case("events", Duration::from_secs(5), || {
        let mut g = watch::Gate::new(true, true);
        let mut out = 0usize;
        let mut at = 0;
        while at < bytes.len() {
            let n = (1 + r.below(4096)).min(bytes.len() - at);
            let (ok, _) = g.push(&bytes[at..at + n], &mut |b: &[u8]| {
                out += b.len();
                true
            });
            assert!(ok);
            at += n;
        }
        g.finish(&mut |b: &[u8]| {
            out += b.len();
            true
        });
        assert_eq!(out, bytes.len(), "the gate lost or made bytes");
    })
}

/// A whole answer from a peer is held up to what the endpoint may answer ([`answer_cap`]), not
/// 1 GB whatever the endpoint: a chat answer that says it has 300 MiB is refused at its head
/// (before: read to the peer's close, "its response ended early"), one of 2 MiB passes.
#[test]
fn a_whole_answer_is_held_up_to_what_its_endpoint_may_answer() {
    const MIB: usize = 1 << 20;
    assert_eq!(answer_cap("/v1/chat/completions", b"{}"), 256 * MIB);
    assert_eq!(answer_cap("/v1/embeddings", b"{}"), 512 * MIB);
    assert_eq!(answer_cap("/v1/audio/transcriptions", b"--x"), 64 * MIB);
    assert_eq!(answer_cap("/v1/images/generations", br#"{"n": 2}"#), 2 * 72 * MIB + MIB);
    assert_eq!(answer_cap("/v1/images/generations", br#"{"n": 1000}"#), 10 * 72 * MIB + MIB);
    assert_eq!(answer_cap("/v1/images/edits", b"--multipart"), 10 * 72 * MIB + MIB);
    assert_eq!(answer_cap("/v1/audio/isolations", b"--x"), 1024 * MIB);

    let fake = Fake::start();
    *lock(&fake.node) = node_seed().to_string().into_bytes();
    let opts = format!(
        "listen=127.0.0.1:0; keys_dir=none; learn_dir=none; prompt_cache=none; log=0; peer={},key=k",
        fake.addr
    );
    let api = Api::new(super::super::ServerOptions::from_pairs(&opts).unwrap()).unwrap();
    for p in api.peers.peers() {
        let goal = p.kick();
        p.wait(goal, Instant::now() + Duration::from_secs(5));
    }
    let ask = || {
        let body = json!({"model": "far", "messages": [{"role": "user", "content": "hi"}]}).to_string();
        api.handle(&ApiRequest::post_json("/v1/chat/completions", &body)).collect()
    };
    *lock(&fake.reply) = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{{}}",
        300 * MIB
    )
    .into_bytes();
    let out = ask();
    let msg = String::from_utf8_lossy(&out.body).into_owned();
    assert!(
        out.status == 502 && msg.contains("larger than 268435456 bytes"),
        "{} {msg}",
        out.status
    );
    let text = "x".repeat(2 * MIB);
    let answer = json!({"object": "chat.completion", "choices": [{"message": {"role": "assistant", "content": text}}]}).to_string();
    *lock(&fake.reply) = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{answer}",
        answer.len()
    )
    .into_bytes();
    let out = ask();
    assert_eq!((out.status, out.body.len()), (200, answer.len()));
}

/// A long stream of events without an end of event: each piece is looked at once, not the whole
/// of what is held each time.
#[test]
fn an_unended_event_is_not_rescanned_for_each_piece() {
    let mut g = watch::Gate::new(true, true);
    let piece = vec![b'x'; 16 << 10];
    let t0 = Instant::now();
    let mut out = 0usize;
    for _ in 0..4096 {
        g.push(&piece, &mut |b: &[u8]| {
            out += b.len();
            true
        });
    }
    g.finish(&mut |b: &[u8]| {
        out += b.len();
        true
    });
    assert_eq!(out, 4096 * piece.len());
    assert!(t0.elapsed() < Duration::from_secs(10), "{:?} for 64 MB", t0.elapsed());
}

#[test]
#[ignore = "a bounded fuzz run of what peers send: cargo test --lib peer_fuzz -- --ignored"]
fn peer_fuzz_messages() {
    let secs: u64 = std::env::var("PEER_FUZZ_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(60);
    let seed: u64 = std::env::var("PEER_FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0x5eed_9ee2);
    let mut r = Rng(seed | 1);
    // A panic on any thread (the front's request threads too) is a failure.
    static PANICS: AtomicUsize = AtomicUsize::new(0);
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| {
        PANICS.fetch_add(1, Ordering::Relaxed);
        eprintln!("PANIC {info}");
    }));
    let fake = Fake::start();
    let opts = format!(
        "listen=127.0.0.1:0; keys_dir=none; learn_dir=none; prompt_cache=none; log=0; peer={},key=k",
        fake.addr
    );
    let api = Api::new(super::super::ServerOptions::from_pairs(&opts).unwrap()).unwrap();
    let node = node_seed();
    let replies = reply_seeds();
    let hello = json!({"protocol_min": 1, "protocol": 3, "node": "n", "addr": "10.0.0.1:1", "port": 1});
    let mut failures = Vec::new();
    let (t0, mut runs) = (Instant::now(), [0usize; 5]);
    let mut kinds = 0usize;
    while t0.elapsed() < Duration::from_secs(secs) && failures.len() < 20 {
        kinds += 1;
        let res = match kinds % 5 {
            // A response's framing, read whole.
            0 => {
                let mut b = replies[r.below(replies.len())].clone();
                mutate(&mut r, &mut b);
                *lock(&fake.reply) = b;
                runs[0] += 1;
                case("framing", Duration::from_secs(8), || {
                    let w = connect_plain(&fake.addr.to_string()).unwrap();
                    if let Ok((_, body, _)) = call(w, "POST", "/v1/chat/completions", b"{}", Duration::from_secs(2), 1 << 20) {
                        assert!(body.len() <= (1 << 20) + (64 << 10), "{} bytes past the cap", body.len());
                    }
                })
            }
            // The state a peer gives, decoded, and a request planned and forwarded with it.
            1 | 2 => {
                let mut v = node.clone();
                mutate_json(&mut r, &mut v);
                let _ = case("node", Duration::from_secs(1), || parse_info(&v)).map(|_| ());
                let mut nb = v.to_string().into_bytes();
                if r.below(4) == 0 {
                    mutate(&mut r, &mut nb);
                }
                *lock(&fake.node) = nb;
                let mut b = replies[r.below(replies.len())].clone();
                if r.below(2) == 0 {
                    mutate(&mut r, &mut b);
                }
                *lock(&fake.reply) = b;
                runs[1] += 1;
                // (The state polled before the request: the request is planned with it.)
                for p in api.peers.peers() {
                    let goal = p.kick();
                    p.wait(goal, Instant::now() + Duration::from_secs(5));
                }
                let stream = r.below(2) == 0;
                case("forwarded", Duration::from_secs(20), || {
                    let body = json!({"model": "far", "stream": stream, "messages": [{"role": "user", "content": "hi"}]}).to_string();
                    let out = api.handle(&ApiRequest::post_json("/v1/chat/completions", &body)).collect();
                    if std::env::var("PEER_FUZZ_DEBUG").is_ok() {
                        eprintln!(
                            "forwarded: {} {}",
                            out.status,
                            String::from_utf8_lossy(&out.body[..out.body.len().min(300)])
                        );
                    }
                    let _ = api.handle(&ApiRequest::new("GET", "/v1/models", None, Vec::new())).collect();
                })
            }
            // Events through the gate.
            3 => {
                let mut b: Vec<u8> = replies[2..].concat();
                mutate(&mut r, &mut b);
                runs[2] += 1;
                gate_case(&mut r, &b)
            }
            // A member's hello line, and the peer specs of the options.
            _ => {
                let mut v = hello.clone();
                mutate_json(&mut r, &mut v);
                let mut b = v.to_string().into_bytes();
                b.push(b'\n');
                if r.below(2) == 0 {
                    mutate(&mut r, &mut b);
                }
                runs[3] += 1;
                case("hello", Duration::from_secs(2), || {
                    if let Ok(v) = super::super::cluster::read_json_line(&mut b.as_slice()) {
                        let _ = super::super::cluster::range_of(&v);
                    }
                    let mut s = format!("http://{},key=k,fingerprint={}", fake.addr, "ab".repeat(32)).into_bytes();
                    mutate(&mut r, &mut s);
                    let s = String::from_utf8_lossy(&s);
                    let _ = PeerSpec::parse(&s);
                    let mut j = json!({"addr": s, "key": "k"});
                    mutate_json(&mut r, &mut j);
                    let _ = PeerSpec::from_json(&j);
                })
            }
        };
        if let Err(e) = res {
            eprintln!("FOUND {e}");
            failures.push(e);
        }
    }
    std::panic::set_hook(prev);
    let panics = PANICS.load(Ordering::Relaxed);
    eprintln!(
        "{} framing, {} forwarded, {} event, {} hello cases in {:?} (seed {seed}); {} served; {panics} panics",
        runs[0],
        runs[1],
        runs[2],
        runs[3],
        t0.elapsed(),
        fake.served.load(Ordering::Relaxed)
    );
    assert!(failures.is_empty() && panics == 0, "{}", failures.join("\n"));
}
