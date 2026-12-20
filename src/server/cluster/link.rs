//! A connection between two members: TLS 1.3 over TCP, both sides showing a certificate of the
//! cluster's CA ([`super::ident`]), through `purecrypto`'s TLS engine. Whoever does not hold
//! the secret cannot complete the handshake, in either direction.

use super::ident::{Identity, peer_node_id};
use purecrypto::tls::{Connection, Error as TlsError, Step};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

/// The longest a handshake may take.
const HANDSHAKE: Duration = Duration::from_secs(8);
/// Plaintext handed to the TLS engine at once.
const CHUNK: usize = 256 << 10;

fn other(msg: impl Into<String>) -> std::io::Error {
    std::io::Error::other(msg.into())
}

/// An established link: reads and writes are the peer's plaintext.
pub(crate) struct Link {
    tcp: TcpStream,
    conn: Connection,
    /// Decrypted bytes not read yet.
    plain: Vec<u8>,
    pos: usize,
    wire_in: Vec<u8>,
    wire_out: Vec<u8>,
    /// The peer's node id, from its certificate.
    pub peer: String,
}

/// Why a handshake failed, for the log and the member map: a peer of another cluster is told
/// apart from a network failure.
fn explain(e: &TlsError, client: bool) -> String {
    let s = format!("{e}");
    let cert = matches!(e, TlsError::BadCertificate | TlsError::PeerMisbehaved)
        || s.contains("issuer")
        || s.contains("certificate")
        || matches!(e, TlsError::AlertReceived(_));
    if cert {
        let who = if client { "the member" } else { "the node that connected" };
        format!("{who} has a different cluster secret (TLS: {s})")
    } else {
        format!("the cluster handshake failed ({s})")
    }
}

impl Link {
    /// `limit`: how long the other side is given for each of its answers.
    fn handshake(tcp: TcpStream, mut conn: Connection, client: bool, limit: Duration) -> std::io::Result<Link> {
        tcp.set_nodelay(true)?;
        tcp.set_read_timeout(Some(limit))?;
        tcp.set_write_timeout(Some(limit))?;
        let mut s = &tcp;
        let mut buf = vec![0u8; 16 << 10];
        let fail = |conn: &mut Connection, s: &mut &TcpStream, e: TlsError| {
            // The alert the engine queued tells the other side why.
            if let Ok(out) = conn.pop() {
                let _ = s.write_all(&out);
            }
            other(explain(&e, client))
        };
        loop {
            match conn.drive() {
                Ok(Step::Complete) => break,
                Ok(Step::WantWrite) => {
                    let out = conn.pop().map_err(|e| other(explain(&e, client)))?;
                    s.write_all(&out)?;
                }
                Ok(Step::WantRead) => {
                    // (Said in words: the system's own for a read that timed out is "Resource
                    // temporarily unavailable", which names nothing an operator can act on.)
                    let n = s.read(&mut buf).map_err(|e| match e.kind() {
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut => std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            format!(
                                "no answer to the cluster handshake within {} s{}",
                                limit.as_secs(),
                                if client {
                                    " (something else listens there, or a server that is ending)"
                                } else {
                                    ""
                                }
                            ),
                        ),
                        _ => e,
                    })?;
                    if n == 0 {
                        return Err(other(if client {
                            "the member closed the connection during the cluster handshake (not an oxinfer cluster port, or a different cluster secret)"
                        } else {
                            "the connection closed during the cluster handshake"
                        }));
                    }
                    let mut off = 0;
                    while off < n {
                        match conn.feed(&buf[off..n]) {
                            Ok(0) => break,
                            Ok(k) => off += k,
                            Err(e) => return Err(fail(&mut conn, &mut s, e)),
                        }
                    }
                }
                Ok(_) => {}
                Err(e) => return Err(fail(&mut conn, &mut s, e)),
            }
        }
        let peer = conn
            .peer_certificates()
            .first()
            .ok_or_else(|| other("the peer showed no certificate"))
            .and_then(|c| peer_node_id(c).map_err(|e| other(format!("{e:#}"))))?;
        tcp.set_read_timeout(None)?;
        tcp.set_write_timeout(Some(Duration::from_secs(30)))?;
        Ok(Link {
            tcp,
            conn,
            plain: Vec::new(),
            pos: 0,
            wire_in: vec![0u8; 64 << 10],
            wire_out: Vec::new(),
            peer,
        })
    }

    /// Connects to a member's cluster port within `timeout` and authenticates both ways.
    pub fn connect(id: &Identity, addr: &SocketAddr, timeout: Duration) -> std::io::Result<Link> {
        Self::connect_within(id, addr, timeout, HANDSHAKE)
    }

    /// [`Link::connect`] with `limit` for each answer of the handshake, not the usual 8 s: for
    /// a port of this machine, whose server answers at once if it is one.
    pub fn connect_within(id: &Identity, addr: &SocketAddr, timeout: Duration, limit: Duration) -> std::io::Result<Link> {
        let tcp = TcpStream::connect_timeout(addr, timeout)?;
        let conn = Connection::client(&id.client).map_err(|e| other(format!("TLS: {e}")))?;
        Self::handshake(tcp, conn, true, limit)
    }

    /// The server's side of a connection just accepted.
    pub fn accept(id: &Identity, tcp: TcpStream) -> std::io::Result<Link> {
        // What does not open with a TLS handshake record (a plain HTTP request: this port given
        // as a member's HTTP address, whose hello asks for the cluster port) is closed at once,
        // not read as the start of a record of a few kilobytes that never come.
        tcp.set_read_timeout(Some(HANDSHAKE))?;
        let mut first = [0u8; 1];
        if tcp.peek(&mut first)? == 1 && first[0] != 0x16 {
            return Err(other("not a TLS handshake (a plain request to the cluster port)"));
        }
        let conn = Connection::server(&id.server).map_err(|e| other(format!("TLS: {e}")))?;
        Self::handshake(tcp, conn, false, HANDSHAKE)
    }

    /// The socket underneath: for its addresses, its timeouts, and to end the link from another
    /// thread (`try_clone` and `shutdown`).
    pub fn tcp(&self) -> &TcpStream {
        &self.tcp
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

impl Read for Link {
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
            let n = super::super::socket::read(&self.tcp, &mut self.wire_in)?;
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
            // (What the engine answers on its own: key updates.)
            self.flush_out()?;
        }
    }
}

impl Write for Link {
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

impl Drop for Link {
    fn drop(&mut self) {
        if self.conn.close().is_ok() {
            let _ = self.tcp.set_write_timeout(Some(Duration::from_millis(200)));
            let _ = self.flush_out();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::ident::Secret;
    use super::*;
    use purecrypto::hash::{Digest, Sha256, Sha512};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    /// A TCP relay that keeps every byte it carries, in both directions.
    fn tap(to: SocketAddr) -> (SocketAddr, Arc<Mutex<Vec<u8>>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen2 = seen.clone();
        std::thread::spawn(move || {
            let (a, _) = l.accept().unwrap();
            let b = TcpStream::connect(to).unwrap();
            let pump = |mut from: TcpStream, mut to: TcpStream, seen: Arc<Mutex<Vec<u8>>>| {
                let mut buf = [0u8; 8192];
                while let Ok(n) = from.read(&mut buf) {
                    if n == 0 || to.write_all(&buf[..n]).is_err() {
                        break;
                    }
                    seen.lock().unwrap().extend_from_slice(&buf[..n]);
                }
                let _ = to.shutdown(std::net::Shutdown::Both);
            };
            let (a2, b2, s2) = (a.try_clone().unwrap(), b.try_clone().unwrap(), seen2.clone());
            std::thread::spawn(move || pump(a2, b2, s2));
            pump(b, a, seen2);
        });
        (addr, seen)
    }

    fn contains(hay: &[u8], needle: &[u8]) -> bool {
        hay.windows(needle.len()).any(|w| w == needle)
    }

    #[test]
    fn members_authenticate_and_the_secret_stays_home() {
        let secret = Secret::generate();
        let a = Identity::derive(&secret, &[7; 32]).unwrap();
        let b = Arc::new(Identity::derive(&secret, &[9; 32]).unwrap());
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let (addr, seen) = tap(l.local_addr().unwrap());
        let b2 = b.clone();
        let server = std::thread::spawn(move || {
            let mut link = Link::accept(&b2, l.accept().unwrap().0).unwrap();
            let mut got = [0u8; 5];
            link.read_exact(&mut got).unwrap();
            link.write_all(b"world").unwrap();
            // A megabyte back, to cross several records.
            link.write_all(&vec![0x5a; 1 << 20]).unwrap();
            (link.peer.clone(), got)
        });
        let mut link = Link::connect(&a, &addr, Duration::from_secs(5)).unwrap();
        assert_eq!(link.peer, b.node_id);
        link.write_all(b"hello").unwrap();
        let mut got = vec![0u8; 5 + (1 << 20)];
        link.read_exact(&mut got).unwrap();
        assert_eq!(&got[..5], b"world");
        assert!(got[5..].iter().all(|&x| x == 0x5a));
        let (peer, hello) = server.join().unwrap();
        assert_eq!((peer, &hello), (a.node_id.clone(), b"hello"));
        drop(link);
        // Nothing of the secret crossed: not its bytes, not its text, not a plain hash of
        // either (whole or cut to 16 bytes), not the CA key's seed; and the application's
        // bytes were not in the clear.
        let wire = seen.lock().unwrap().clone();
        assert!(wire.len() > 1 << 20);
        let text = secret.to_text();
        let mut seed = [0u8; 32];
        purecrypto::kdf::hkdf::<Sha256>(b"oxinfer cluster v1", secret.bytes(), b"ca ed25519 seed", &mut seed);
        let needles: Vec<Vec<u8>> = vec![
            secret.bytes().to_vec(),
            text.as_bytes()[5..].to_vec(),
            Sha256::digest(secret.bytes()).to_vec(),
            Sha256::digest(text.as_bytes()).to_vec(),
            Sha256::digest(&text.as_bytes()[5..]).to_vec(),
            Sha512::digest(secret.bytes()).to_vec(),
            Sha512::digest(text.as_bytes()).to_vec(),
            Sha256::digest(&Sha256::digest(secret.bytes())[..]).to_vec(),
            seed.to_vec(),
            vec![0x5a; 64],
        ];
        for n in &needles {
            assert!(
                !contains(&wire, &n[..16]),
                "bytes derived from the secret (or plaintext) were on the wire"
            );
        }
        assert!(!contains(&wire, b"hello") && !contains(&wire, b"world"));
    }

    #[test]
    fn another_secret_cannot_connect() {
        let a = Identity::derive(&Secret::generate(), &[7; 32]).unwrap();
        let b = Identity::derive(&Secret::generate(), &[9; 32]).unwrap();
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let server = std::thread::spawn(move || Link::accept(&b, l.accept().unwrap().0).map(|_| ()));
        let c = Link::connect(&a, &addr, Duration::from_secs(5)).map(|_| ()).unwrap_err();
        let s = server.join().unwrap().unwrap_err();
        assert!(c.to_string().contains("different cluster secret"), "client: {c}");
        assert!(s.to_string().contains("different cluster secret"), "server: {s}");
    }

    #[test]
    fn a_plain_client_gets_nothing() {
        let b = Identity::derive(&Secret::generate(), &[9; 32]).unwrap();
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let server = std::thread::spawn(move || Link::accept(&b, l.accept().unwrap().0).map(|_| ()));
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(b"GET /v1/cluster HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        // (It waits for an answer that does not come, then goes.)
        let _ = s.set_read_timeout(Some(Duration::from_millis(300)));
        let mut answer = [0u8; 64];
        let n = s.read(&mut answer).unwrap_or(0);
        assert!(!answer[..n].starts_with(b"HTTP/"));
        drop(s);
        assert!(server.join().unwrap().is_err());
    }
}
