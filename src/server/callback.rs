//! HTTPS notifications for asynchronous jobs. Reserve capacity at submission,
//! publish the result before queuing a notification, and keep DNS and sockets
//! off the inference threads. Neither requests nor credentials enter the event.
use super::{ApiError, ApiResult, Value, json, tls, tls_client::Https};
use purecrypto::hash::HmacSha256;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::Duration;

const LIMIT: usize = 128;
const TIMEOUT: Duration = Duration::from_secs(5);

struct Destination {
    authority: String,
    host: String,
    port: u16,
    path: String,
    allow_local: bool,
}

fn bad_url() -> ApiError {
    ApiError::bad("callback_url must be an absolute HTTPS URL without credentials or a fragment").param("callback_url")
}

// Check the actual address handed to connect(), including IPv4-mapped IPv6.
// No second lookup, redirects, proxy settings, or trust on first use.
fn allowed(ip: IpAddr, local: bool) -> bool {
    let ip = ip.to_canonical();
    if ip.is_unspecified() || ip.is_multicast() {
        return false;
    }
    if local && tls::is_local(ip) {
        return true;
    }
    if !tls::is_public(ip) {
        return false;
    }
    match ip {
        IpAddr::V4(a) => {
            let [a, b, c, _] = a.octets();
            a < 224
                && !matches!(
                    (a, b, c),
                    (192, 0, 0 | 2) | (192, 88, 99) | (198, 18 | 19, _) | (198, 51, 100) | (203, 0, 113)
                )
        }
        IpAddr::V6(a) => {
            let [a, b, ..] = a.segments();
            // Global unicast, excluding special-use ranges and transition tunnels.
            (0x2000..0x4000).contains(&a) && a != 0x2002 && !(a == 0x2001 && (b < 0x200 || b == 0xdb8))
        }
    }
}

impl Destination {
    fn parse(url: &str, origins: Option<&str>) -> ApiResult<Self> {
        if url.len() > 2048 || !url.bytes().all(|b| b.is_ascii_graphic()) || url.contains(['#', '\\']) {
            return Err(bad_url());
        }
        let rest = url.strip_prefix("https://").ok_or_else(bad_url)?;
        let (authority, path) = rest.split_at(rest.find(['/', '?']).unwrap_or(rest.len()));
        let authority = authority.to_ascii_lowercase();
        let (host, explicit) = tls::split_host(&authority);
        let port = explicit.unwrap_or(443);
        let ip = host.parse::<IpAddr>().ok();
        let bare = if matches!(ip, Some(IpAddr::V6(_))) {
            format!("[{host}]")
        } else {
            host.to_owned()
        };
        if port == 0 || authority != explicit.map_or_else(|| bare.clone(), |p| format!("{bare}:{p}")) {
            return Err(bad_url());
        }
        if ip.is_none()
            && (host.len() > 253
                || host.split('.').any(|label| {
                    label.is_empty()
                        || label.len() > 63
                        || label.starts_with('-')
                        || label.ends_with('-')
                        || !label.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
                }))
        {
            return Err(bad_url());
        }
        // An explicit operator list replaces public access, and can name a
        // private receiver. It never changes certificate or hostname checks.
        let allow_local = if let Some(origins) = origins {
            let origin = format!("https://{authority}");
            if !origins
                .split(',')
                .any(|v| v.trim().trim_end_matches('/').eq_ignore_ascii_case(&origin))
            {
                return Err(ApiError::bad("callback_url origin is not enabled on this server").param("callback_url"));
            }
            true
        } else {
            false
        };
        if ip.is_some_and(|a| !allowed(a, allow_local))
            || (!allow_local && ip.is_none() && (!host.contains('.') || host.ends_with(".localhost") || host.ends_with(".local")))
        {
            return Err(ApiError::bad("callback_url must point to a public HTTPS receiver").param("callback_url"));
        }
        let path = if path.starts_with('/') {
            path.to_owned()
        } else {
            format!("/{path}")
        };
        Ok(Self {
            host: host.to_owned(),
            authority,
            port,
            path,
            allow_local,
        })
    }

    fn address(&self, mut addrs: impl Iterator<Item = SocketAddr>) -> io::Result<SocketAddr> {
        addrs
            .find(|a| allowed(a.ip(), self.allow_local))
            .ok_or_else(|| io::Error::other("no permitted callback address"))
    }

    fn connect(&self) -> io::Result<Https> {
        let addr = self.address((self.host.as_str(), self.port).to_socket_addrs()?)?;
        let tcp = TcpStream::connect_timeout(&addr, TIMEOUT)?;
        tcp.set_read_timeout(Some(TIMEOUT))?;
        tcp.set_write_timeout(Some(TIMEOUT))?;
        Https::verified(tcp, &self.host)
    }
}

struct Slot(Arc<AtomicUsize>);
impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

pub(super) struct Service {
    origins: Option<String>,
    pending: Arc<AtomicUsize>,
    sender: OnceLock<Option<mpsc::SyncSender<Delivery>>>,
}

impl Default for Service {
    fn default() -> Self {
        Self {
            origins: std::env::var_os("OXINFER_CALLBACK_ORIGINS").map(|s| s.to_string_lossy().into_owned()),
            pending: Default::default(),
            sender: OnceLock::new(),
        }
    }
}

/// Job history can observe the outcome without retaining the URL, HMAC
/// key, headers or reply. This state is independent of inference success.
#[derive(Default, Clone)]
pub(super) struct Receipt(Arc<AtomicU8>);

impl Receipt {
    pub(super) fn status(&self) -> &'static str {
        match self.0.load(Ordering::Relaxed) {
            1 => "delivered",
            2 => "failed",
            _ => "pending",
        }
    }
}

pub(super) struct Ticket {
    pub(super) receipt: Receipt,
    dest: Destination,
    key: Option<String>,
    sender: mpsc::SyncSender<Delivery>,
    slot: Slot,
}

struct Delivery {
    receipt: Receipt,
    dest: Destination,
    signature: Option<String>,
    body: Vec<u8>,
    _slot: Slot,
}

impl Service {
    /// State the local receiver policy without exposing private origins.
    pub(super) fn policy(&self) -> Value {
        let policy = match self.origins.as_deref() {
            None => "public_https",
            Some(list) if list.split(',').all(|s| s.trim().is_empty()) => "disabled",
            Some(_) => "restricted",
        };
        json!({"enabled":policy!="disabled","policy":policy,"attempts":1,"signing":"hmac-sha256"})
    }

    pub(super) fn take(&self, fields: &mut Value) -> ApiResult<Option<Ticket>> {
        let Some(fields) = fields.as_object_mut() else { return Ok(None) };
        let key = fields.remove("callback_secret").filter(|v| !v.is_null());
        let Some(url) = fields.remove("callback_url").filter(|v| !v.is_null()) else {
            if key.is_some() {
                return Err(ApiError::bad("callback_secret requires callback_url").param("callback_secret"));
            }
            return Ok(None);
        };
        let dest = Destination::parse(url.as_str().ok_or_else(bad_url)?, self.origins.as_deref())?;
        let key = match key {
            None => None,
            Some(Value::String(s)) if (16..=256).contains(&s.len()) => Some(s),
            _ => return Err(ApiError::bad("callback_secret must be a string of 16 to 256 bytes").param("callback_secret")),
        };
        let slot = Slot(self.pending.clone());
        if self.pending.fetch_add(1, Ordering::Relaxed) >= LIMIT {
            return Err(ApiError::new(429, "too many pending callbacks").code("callbacks_busy"));
        }
        let sender = self
            .sender
            .get_or_init(Self::start)
            .clone()
            .ok_or_else(|| ApiError::new(503, "callback delivery unavailable"))?;
        Ok(Some(Ticket {
            dest,
            key,
            sender,
            slot,
            receipt: Receipt::default(),
        }))
    }

    fn start() -> Option<mpsc::SyncSender<Delivery>> {
        let (tx, rx) = mpsc::sync_channel::<Delivery>(LIMIT);
        let rx = Arc::new(Mutex::new(rx));
        for i in 0..2 {
            let rx = rx.clone();
            let spawned = std::thread::Builder::new().name("oxinfer-callback".into()).spawn(move || {
                loop {
                    let next = rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
                    let Ok(job) = next else { break };
                    if job.dest.connect().and_then(|s| job.send(s)).is_err() {
                        // Never include the URL, request or receiver's reply.
                        eprintln!("[callback: HTTPS delivery failed]");
                    }
                }
            });
            if spawned.is_err() && i == 0 {
                return None;
            }
        }
        Some(tx)
    }
}

impl Ticket {
    pub(super) fn finish(self, object: &str, id: &str, status: &str) {
        let status_url = format!("/v1/{object}s/{id}");
        let mut event = json!({
            "event": format!("{object}.{status}"), "id": id, "object": object,
            "created_at": super::now(), "status": status, "status_url": status_url,
        });
        if object == "video" && status == "completed" {
            event["content_url"] = format!("{status_url}/content").into();
        }
        let body = event.to_string().into_bytes();
        let signature = self
            .key
            .map(|key| tls::hex(&HmacSha256::new(key.as_bytes()).chain(&body).finalize()));
        // A slot lives from admission to the end of the HTTP request. Hence
        // even a burst of simultaneous finishes always fits in this queue.
        if self
            .sender
            .try_send(Delivery {
                receipt: self.receipt,
                dest: self.dest,
                signature,
                body,
                _slot: self.slot,
            })
            .is_err()
        {
            eprintln!("[callback: delivery unavailable]");
        }
    }
}

impl Drop for Delivery {
    fn drop(&mut self) {
        // Only an acknowledged POST succeeds. This covers queue, DNS,
        // connection, TLS and response errors without storing their details.
        if self.receipt.status() == "pending" {
            self.receipt.0.store(2, Ordering::Relaxed);
        }
    }
}

impl Delivery {
    fn acknowledge(&self) {
        self.receipt.0.store(1, Ordering::Relaxed);
    }

    fn send(&self, mut stream: impl Read + Write) -> io::Result<()> {
        write!(
            stream,
            "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            self.dest.path,
            self.dest.authority,
            self.body.len()
        )?;
        if let Some(mac) = &self.signature {
            write!(stream, "X-Oxinfer-Signature: sha256={mac}\r\n")?;
        }
        stream.write_all(b"\r\n")?;
        stream.write_all(&self.body)?;
        stream.flush()?;
        // Only the status line is relevant. Do not follow redirects or
        // allocate for a potentially unbounded reply.
        let mut line = String::new();
        BufReader::new(stream.take(1024)).read_line(&mut line)?;
        let mut words = line.split_ascii_whitespace();
        if line.ends_with('\n')
            && matches!(words.next(), Some("HTTP/1.0" | "HTTP/1.1"))
            && words
                .next()
                .and_then(|s| s.parse::<u16>().ok())
                .is_some_and(|s| (200..300).contains(&s))
        {
            self.acknowledge();
            Ok(())
        } else {
            Err(io::Error::other("callback was not acknowledged"))
        }
    }
}

#[cfg(test)]
pub(super) struct Capture(mpsc::Receiver<Delivery>);

#[cfg(test)]
impl Capture {
    pub(super) fn deliver(&self, stream: Https) {
        self.0.recv_timeout(Duration::from_secs(4)).unwrap().send(stream).unwrap();
    }
    pub(super) fn next(&self) -> Value {
        // This also waits for any queued model load, remote inference and
        // encoding. A debug test under load can spend seconds on each.
        let delivery = self.0.recv_timeout(Duration::from_secs(30)).expect("no terminal callback");
        delivery.acknowledge();
        serde_json::from_slice(&delivery.body).unwrap()
    }
    pub(super) fn empty(&self) -> bool {
        self.0.try_recv().is_err()
    }
}

#[cfg(test)]
impl Service {
    pub(super) fn for_test(origins: String) -> Self {
        Self {
            origins: Some(origins),
            ..Default::default()
        }
    }
    pub(super) fn capture(&self) -> Capture {
        let (tx, rx) = mpsc::sync_channel(LIMIT);
        assert!(self.sender.set(Some(tx)).is_ok());
        Capture(rx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn describe_receiver_policy_without_advertising_addresses() {
        let server = Service::for_test("https://private.example:9443".to_string());
        let value = server.policy();
        assert_eq!(value["policy"], "restricted");
        assert!(!value.to_string().contains("private.example"));
        assert_eq!(Service::for_test("".into()).policy()["enabled"], false);
        assert_eq!(
            Service {
                origins: None,
                ..Default::default()
            }
            .policy()["policy"],
            "public_https"
        );
    }

    #[test]
    fn only_authorized_https_destinations_and_addresses() {
        for url in [
            "http://hooks.example/test",
            "https://",
            "https://bad host.test",
            "https://a.b:0",
            "https://a.b:65536",
            "https://a.b:42:443",
            "https://a.b#fragment",
            "https://user:pass@a.b",
            "https://a.b\\@x.y/",
            "https://a.b/\r\nHost:x.y",
            "https://a.b/ü",
            "https://127.0.0.1",
            "https://localhost",
            "https://print.local",
            "https://[::1]",
            "https://[::ffff:127.0.0.1]",
            "https://10.0.0.8",
            "https://169.254.169.254",
            "https://192.168.0.20",
            "https://[fc00::1]",
            "https://[2001:db8::1]",
            "https://[::1]invalid",
        ] {
            assert!(Destination::parse(url, None).is_err(), "{url}");
        }
        let dest = Destination::parse("https://Receiver.Example?state=abc", None).unwrap();
        assert_eq!(
            (dest.host.as_str(), dest.port, dest.path.as_str()),
            ("receiver.example", 443, "/?state=abc")
        );
        let bad = [
            "192.168.1.1:443",
            "127.0.0.1:443",
            "169.254.169.254:443",
            "[::ffff:10.0.0.1]:443",
            "[fe80::1]:443",
        ];
        assert!(dest.address(bad.iter().map(|s| s.parse().unwrap())).is_err());
        let good = "1.1.1.1:443".parse().unwrap();
        assert_eq!(dest.address(bad.iter().map(|s| s.parse().unwrap()).chain([good])).unwrap(), good);
        let origins = Some("https://hooks.example, https://office:4443/");
        assert!(Destination::parse("https://office:4443/team", origins).is_ok());
        assert!(Destination::parse("https://office/team", origins).is_err());
        assert!(Destination::parse("https://hooks.example.bad.org", origins).is_err());
        assert!(Destination::parse("https://hooks.example", Some("")).is_err());
    }

    #[test]
    fn reserve_capacity_before_starting_and_release_on_every_exit() {
        let service = Service {
            origins: None,
            ..Default::default()
        };
        let rx = service.capture();
        for mut invalid in [
            json!({"callback_url":false}),
            json!({"callback_secret":"test"}),
            json!({"callback_url":"https://a.b","callback_secret":"short"}),
        ] {
            assert!(service.take(&mut invalid).is_err());
        }
        let take = || service.take(&mut json!({"callback_url":"https://a.b/c"}));
        let mut jobs = (0..LIMIT).map(|_| take().unwrap().unwrap()).collect::<Vec<_>>();
        assert_eq!(take().err().unwrap().status, 429);
        assert!(service.take(&mut json!({})).unwrap().is_none());
        drop(jobs.pop());
        take().unwrap().unwrap().finish("response", "resp_123", "incomplete");
        assert_eq!(take().err().unwrap().status, 429);
        assert_eq!(rx.next()["event"], "response.incomplete");
        drop(jobs);
        assert_eq!(service.pending.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn signed_notification_excludes_job_inputs_and_refuses_redirects() {
        let service = Service {
            origins: None,
            ..Default::default()
        };
        let rx = service.capture();
        let secret = "test-0123456789abcdef";
        let mut fields = json!({"callback_url":"https://hooks.example:8443/v?a=1","callback_secret":secret,"prompt":"private"});
        let ticket = service.take(&mut fields).unwrap().unwrap();
        let receipt = ticket.receipt.clone();
        ticket.finish("video", "video_42", "completed");
        assert_eq!(receipt.status(), "pending");
        assert_eq!(fields, json!({"prompt":"private"}));
        let delivery = rx.0.recv().unwrap();
        let event: Value = serde_json::from_slice(&delivery.body).unwrap();
        assert_eq!(event["content_url"], "/v1/videos/video_42/content");
        assert_eq!(event["event"], "video.completed");
        let mac = tls::hex(&HmacSha256::new(secret.as_bytes()).chain(&delivery.body).finalize());
        struct Wire<'a>(&'a [u8], Vec<u8>);
        impl Read for Wire<'_> {
            fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
                self.0.read(b)
            }
        }
        impl Write for Wire<'_> {
            fn write(&mut self, b: &[u8]) -> io::Result<usize> {
                self.1.write(b)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut ok = Wire(b"HTTP/1.1 204 No Content\r\n\r\n", Vec::new());
        delivery.send(&mut ok).unwrap();
        assert_eq!(receipt.status(), "delivered");
        let request = String::from_utf8(ok.1).unwrap();
        assert!(request.starts_with("POST /v?a=1 HTTP/1.1\r\nHost: hooks.example:8443\r\n"));
        assert!(request.contains(&format!("X-Oxinfer-Signature: sha256={mac}\r\n")));
        assert!(!request.contains(secret) && !request.contains("private") && !request.contains("Authorization"));
        assert_eq!(request.split_once("\r\n\r\n").unwrap().1.as_bytes(), &delivery.body);
        assert!(
            delivery
                .send(Wire(b"HTTP/1.1 307 Redirect\r\nLocation: https://localhost/\r\n", Vec::new()))
                .is_err()
        );
        let ticket = service
            .take(&mut json!({"callback_url":"https://hooks.example/failed"}))
            .unwrap()
            .unwrap();
        let receipt = ticket.receipt.clone();
        ticket.finish("job", "job_42", "completed");
        let failed = rx.0.recv().unwrap();
        assert!(failed.send(Wire(b"HTTP/1.1 500 Error\r\n", Vec::new())).is_err());
        drop(failed);
        assert_eq!(receipt.status(), "failed");
    }

    #[test]
    fn trusted_origin_never_implies_trust_in_a_self_signed_certificate() {
        let dir = crate::server::http::tls_tests::TempDir::new("callback-untrusted");
        let (_api, server) = crate::server::http::tls_tests::server(&format!("tls_dir={}", dir.0.display()));
        let url = format!("https://{}", server.addr());
        let receiver = Destination::parse(&url, Some(&url)).unwrap();
        assert!(receiver.connect().is_err());
        server.stop().unwrap();
    }
}
