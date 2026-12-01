//! Tests of the certificate authority's client against an authority that runs in the test: an
//! ACME server on a loopback port with the endpoints the client uses (directory, nonce,
//! account, order, authorization, challenge, finalize, certificate). It checks every request's
//! signature, nonce and address, checks the challenges by connecting to the server under test
//! as a real authority would (the HTTP-01 fetch, the TLS-ALPN-01 handshake), checks the
//! signing request, and issues a certificate from a CA of its own. No test contacts Let's
//! Encrypt, or any host but this one.

use super::*;
use crate::server::http::Running;
use crate::server::http::tls_tests::{TempDir, exchange, server, tls_to};
use crate::server::tls::{PlainRequest, Verdict};
use httpsd::{Request, Response, StatusCode};
use purecrypto::ec::{BoxedEcdsaPublicKey, BoxedEcdsaSignature};
use purecrypto::tls::RootCertStore;
use purecrypto::x509::AnyPublicKey;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::net::{SocketAddr, TcpStream};
use std::sync::Mutex;
use std::time::Instant;

const TERMS: &str = "https://ca.test/terms-of-service.pdf";

#[derive(Default)]
struct Order {
    name: String,
    account: String,
    token: String,
    /// `pending`, `valid` or `invalid`, and why.
    authz: String,
    error: Option<String>,
    /// The challenge's state by kind.
    asked: Option<String>,
    cert_pem: Option<String>,
}

#[derive(Default)]
struct CaState {
    nonces: HashSet<String>,
    counter: u64,
    /// An account's address to its public key (the JWK as the client sent it).
    accounts: HashMap<String, Value>,
    orders: Vec<Order>,
    /// Where the server under test answers on its public port 443 and 80.
    validate_at: HashMap<&'static str, SocketAddr>,
    /// What a request did that the protocol does not allow.
    problems: Vec<String>,
    directory_gets: usize,
    new_orders: usize,
    finalized: usize,
    /// The kinds of the challenges that passed.
    validated: Vec<String>,
    /// Refuse the next request's nonce, once.
    bad_nonce_once: bool,
    /// Refuse new orders with this status and `Retry-After`.
    refuse_orders: Option<(u16, u64)>,
}

/// An ACME certificate authority for the tests.
struct Ca {
    base: String,
    key: BoxedEcdsaPrivateKey,
    cert: Certificate,
    st: Mutex<CaState>,
    stop: httpsd::Shutdown,
}

fn unb64(s: &str) -> Vec<u8> {
    assert!(!s.contains(['=', '+', '/']), "not base64url without padding: {s}");
    crate::b64::decode(s).expect("base64url")
}

fn der_int(b: &[u8]) -> Vec<u8> {
    let mut v: Vec<u8> = b.iter().copied().skip_while(|x| *x == 0).collect();
    if v.first().is_none_or(|x| x & 0x80 != 0) {
        v.insert(0, 0);
    }
    let mut out = vec![0x02, v.len() as u8];
    out.extend(v);
    out
}

fn public_key(jwk: &Value) -> BoxedEcdsaPublicKey {
    assert_eq!((&jwk["kty"], &jwk["crv"]), (&json!("EC"), &json!("P-256")), "{jwk}");
    let mut point = vec![4u8];
    point.extend(unb64(jwk["x"].as_str().unwrap()));
    point.extend(unb64(jwk["y"].as_str().unwrap()));
    assert_eq!(point.len(), 65);
    BoxedEcdsaPublicKey::from_sec1(CurveId::P256, &point).unwrap()
}

/// The thumbprint of a JWK (RFC 7638), worked out here from the members.
fn thumbprint(jwk: &Value) -> String {
    let canonical = format!(
        r#"{{"crv":"{}","kty":"{}","x":"{}","y":"{}"}}"#,
        jwk["crv"].as_str().unwrap(),
        jwk["kty"].as_str().unwrap(),
        jwk["x"].as_str().unwrap(),
        jwk["y"].as_str().unwrap()
    );
    b64url(&sha256(canonical.as_bytes()))
}

impl Ca {
    fn start() -> Arc<Ca> {
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let key = BoxedEcdsaPrivateKey::generate(CurveId::P256, &mut OsRng);
        let name = DistinguishedName::common_name("oxinfer test CA");
        let at = now();
        let cert = Certificate::issue_general(
            &CertSigner::Ecdsa(&key),
            &name,
            &name,
            &CertSigner::Ecdsa(&key).public_key(),
            &Validity::new(Time::from_unix(at - 3600), Time::from_unix(at + 365 * 86_400)),
            1,
            true,
            &[],
        )
        .unwrap();
        let ca = Arc::new(Ca {
            base: format!("http://127.0.0.1:{port}"),
            key,
            cert,
            st: Mutex::new(CaState::default()),
            stop: httpsd::Shutdown::new(),
        });
        let (tx, rx) = std::sync::mpsc::channel();
        let handler = ca.clone();
        let server = httpsd::Server::bind(("127.0.0.1", port))
            .unwrap()
            .workers(4)
            .graceful(ca.stop.clone())
            .notify_bound(tx)
            .handler(move |req: &Request| handler.handle(req));
        std::thread::spawn(move || server.run());
        rx.recv_timeout(Duration::from_secs(10)).expect("the test authority listens");
        ca
    }

    fn directory(&self) -> String {
        format!("{}/directory", self.base)
    }

    fn st(&self) -> std::sync::MutexGuard<'_, CaState> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn answer(&self, code: u16, body: Value) -> Response {
        self.raw(code, "application/json", body.to_string().into_bytes())
    }

    fn raw(&self, code: u16, content_type: &str, body: Vec<u8>) -> Response {
        let mut st = self.st();
        st.counter += 1;
        let nonce = b64url(&sha256(format!("nonce {} {}", st.counter, self.base).as_bytes()));
        st.nonces.insert(nonce.clone());
        Response::new(StatusCode::new(code, "X"))
            .header("Content-Type", content_type)
            .header("Replay-Nonce", nonce)
            .header("Cache-Control", "no-store")
            .body(body)
    }

    fn problem(&self, code: u16, kind: &str, detail: &str) -> Response {
        if kind != "badNonce" && kind != "rateLimited" {
            self.st().problems.push(format!("{kind}: {detail}"));
        }
        self.raw(
            code,
            "application/problem+json",
            json!({"type": format!("urn:ietf:params:acme:error:{kind}"), "detail": detail, "status": code})
                .to_string()
                .into_bytes(),
        )
    }

    /// Checks a request's JWS: the account it is from and its payload, or the answer to give.
    fn verify(&self, req: &Request, new_account: bool) -> std::result::Result<(String, String), Box<Response>> {
        let bad = |detail: String| Box::new(self.problem(400, "malformed", &detail));
        if req.headers().get("content-type") != Some("application/jose+json") {
            return Err(bad(format!("content type {:?}", req.headers().get("content-type"))));
        }
        let Ok(body) = serde_json::from_slice::<Value>(req.body()) else {
            return Err(bad("the body is not JSON".into()));
        };
        let (Some(protected64), Some(payload64), Some(signature)) =
            (body["protected"].as_str(), body["payload"].as_str(), body["signature"].as_str())
        else {
            return Err(bad("not a flattened JWS".into()));
        };
        let Ok(protected) = serde_json::from_slice::<Value>(&unb64(protected64)) else {
            return Err(bad("the protected header is not JSON".into()));
        };
        if protected["alg"] != "ES256" {
            return Err(bad(format!("alg {}", protected["alg"])));
        }
        let url = format!("{}{}", self.base, req.path());
        if protected["url"] != url.as_str() {
            return Err(bad(format!("url {} for a request to {url}", protected["url"])));
        }
        {
            let mut st = self.st();
            let fresh = protected["nonce"].as_str().is_some_and(|n| st.nonces.remove(n));
            if !fresh || std::mem::take(&mut st.bad_nonce_once) {
                drop(st);
                return Err(Box::new(self.problem(
                    400,
                    "badNonce",
                    "the nonce was not one of mine, or was used",
                )));
            }
        }
        let (account, jwk) = if new_account {
            if !protected["kid"].is_null() || !protected["jwk"].is_object() {
                return Err(bad("newAccount is signed with the key itself (jwk, no kid)".into()));
            }
            (String::new(), protected["jwk"].clone())
        } else {
            if !protected["jwk"].is_null() {
                return Err(bad("a request of an account names it by kid, not jwk".into()));
            }
            let kid = protected["kid"].as_str().unwrap_or_default().to_string();
            let known = self.st().accounts.get(&kid).cloned();
            match known {
                Some(j) => (kid, j),
                None => return Err(Box::new(self.problem(400, "accountDoesNotExist", &format!("no account {kid}")))),
            }
        };
        let sig = unb64(signature);
        if sig.len() != 64 {
            return Err(bad(format!("an ES256 signature is 64 bytes, not {}", sig.len())));
        }
        let body = [der_int(&sig[..32]), der_int(&sig[32..])].concat();
        let mut der = vec![0x30, body.len() as u8];
        der.extend(body);
        let ok = BoxedEcdsaSignature::from_der(&der).is_ok_and(|s| {
            public_key(&jwk)
                .verify::<Sha256>(format!("{protected64}.{payload64}").as_bytes(), &s)
                .is_ok()
        });
        if !ok {
            return Err(bad("the signature does not verify".into()));
        }
        let payload = String::from_utf8(unb64(payload64)).unwrap();
        if new_account {
            return Ok((jwk.to_string(), payload));
        }
        Ok((account, payload))
    }

    fn order_json(&self, i: usize, o: &Order) -> Value {
        let status = match (o.authz.as_str(), &o.cert_pem) {
            (_, Some(_)) => "valid",
            ("valid", None) => "ready",
            ("invalid", _) => "invalid",
            _ => "pending",
        };
        json!({
            "status": status,
            "identifiers": [{"type": "dns", "value": o.name}],
            "authorizations": [format!("{}/authz/{i}", self.base)],
            "finalize": format!("{}/finalize/{i}", self.base),
            "certificate": o.cert_pem.as_ref().map(|_| format!("{}/cert/{i}", self.base)),
        })
    }

    fn handle(self: &Arc<Self>, req: &Request) -> Response {
        let (method, path) = (req.method().as_str().to_string(), req.path().to_string());
        let parts: Vec<&str> = path.trim_start_matches('/').split('/').collect();
        match (method.as_str(), parts.as_slice()) {
            ("GET", ["directory"]) => {
                self.st().directory_gets += 1;
                self.answer(
                    200,
                    json!({
                        "newNonce": format!("{}/new-nonce", self.base),
                        "newAccount": format!("{}/new-account", self.base),
                        "newOrder": format!("{}/new-order", self.base),
                        "meta": {"termsOfService": TERMS},
                    }),
                )
            }
            ("HEAD" | "GET", ["new-nonce"]) => self.raw(if method == "HEAD" { 200 } else { 204 }, "text/plain", Vec::new()),
            ("POST", ["new-account"]) => {
                let (jwk, payload) = match self.verify(req, true) {
                    Ok(x) => x,
                    Err(r) => return *r,
                };
                let payload: Value = serde_json::from_str(&payload).unwrap_or(Value::Null);
                if payload["termsOfServiceAgreed"] != true {
                    return self.problem(400, "userActionRequired", "the terms of service were not agreed to");
                }
                let jwk: Value = serde_json::from_str(&jwk).unwrap();
                let kid = {
                    let mut st = self.st();
                    let kid = format!("{}/acct/{}", self.base, st.accounts.len() + 1);
                    st.accounts.insert(kid.clone(), jwk);
                    kid
                };
                self.answer(201, json!({"status": "valid"})).header("Location", kid)
            }
            ("POST", ["new-order"]) => {
                let (account, payload) = match self.verify(req, false) {
                    Ok(x) => x,
                    Err(r) => return *r,
                };
                let refuse = self.st().refuse_orders;
                if let Some((code, retry)) = refuse {
                    return self
                        .problem(code, "rateLimited", "too many certificates already issued")
                        .header("Retry-After", retry.to_string());
                }
                let payload: Value = serde_json::from_str(&payload).unwrap_or(Value::Null);
                let ids = payload["identifiers"].as_array().cloned().unwrap_or_default();
                let [id] = ids.as_slice() else {
                    return self.problem(400, "malformed", "one identifier expected");
                };
                if id["type"] != "dns" {
                    return self.problem(400, "unsupportedIdentifier", "a dns identifier expected");
                }
                let (i, body) = {
                    let mut st = self.st();
                    st.new_orders += 1;
                    let i = st.orders.len();
                    let o = Order {
                        name: id["value"].as_str().unwrap_or_default().to_string(),
                        account,
                        token: b64url(&sha256(format!("token {i} {}", self.base).as_bytes())),
                        authz: "pending".into(),
                        ..Default::default()
                    };
                    let body = self.order_json(i, &o);
                    st.orders.push(o);
                    (i, body)
                };
                self.answer(201, body).header("Location", format!("{}/order/{i}", self.base))
            }
            ("POST", [kind @ ("order" | "authz" | "cert" | "finalize" | "chall"), i, rest @ ..]) => {
                let (account, payload) = match self.verify(req, false) {
                    Ok(x) => x,
                    Err(r) => return *r,
                };
                let Some(i) = i.parse::<usize>().ok().filter(|i| *i < self.st().orders.len()) else {
                    return self.problem(404, "malformed", "no such order");
                };
                if self.st().orders[i].account != account {
                    return self.problem(403, "unauthorized", "another account's order");
                }
                match (*kind, rest) {
                    ("order", []) | ("authz", []) | ("cert", []) if !payload.is_empty() => {
                        self.problem(400, "malformed", "a POST-as-GET has an empty payload")
                    }
                    ("order", []) => {
                        let body = self.order_json(i, &self.st().orders[i]);
                        self.answer(200, body)
                    }
                    ("authz", []) => {
                        let st = self.st();
                        let o = &st.orders[i];
                        let offered = if st.validate_at.is_empty() {
                            vec!["dns-01"]
                        } else {
                            vec!["http-01", "dns-01", "tls-alpn-01"]
                        };
                        let challenges: Vec<Value> = offered
                            .iter()
                            .map(|k| {
                                let asked = o.asked.as_deref() == Some(k);
                                json!({
                                    "type": k,
                                    "url": format!("{}/chall/{i}/{k}", self.base),
                                    "token": o.token,
                                    "status": if asked { o.authz.as_str() } else { "pending" },
                                    "error": if asked { o.error.as_ref().map(|e| json!({"type": "urn:ietf:params:acme:error:unauthorized", "detail": e})) } else { None },
                                })
                            })
                            .collect();
                        let body = json!({"status": o.authz, "identifier": {"type": "dns", "value": o.name}, "challenges": challenges});
                        drop(st);
                        self.answer(200, body)
                    }
                    ("chall", [which]) => {
                        if payload != "{}" {
                            return self.problem(400, "malformed", "a challenge is answered with {}");
                        }
                        let which = which.to_string();
                        self.st().orders[i].asked = Some(which.clone());
                        let ca = self.clone();
                        let kind = which.clone();
                        std::thread::spawn(move || ca.validate(i, &kind));
                        self.answer(200, json!({"type": which, "status": "processing"}))
                    }
                    ("finalize", []) => {
                        if self.st().orders[i].authz != "valid" {
                            return self.problem(403, "orderNotReady", "the order's authorization is not valid");
                        }
                        let payload: Value = serde_json::from_str(&payload).unwrap_or(Value::Null);
                        let name = self.st().orders[i].name.clone();
                        let account_key = public_key(&self.st().accounts[&account]).to_sec1();
                        let issued = (|| -> Result<String> {
                            let csr = CertificationRequest::from_der(unb64(payload["csr"].as_str().context("no csr")?))
                                .map_err(|e| anyhow!("{e:?}"))?;
                            csr.verify_self_signed().map_err(|e| anyhow!("the request's signature: {e:?}"))?;
                            let sans = csr.subject_alt_names().map_err(|e| anyhow!("{e:?}"))?;
                            if sans != [name.clone()] {
                                bail!("the request is for {sans:?}, the order for {name}");
                            }
                            match csr.public_key().map_err(|e| anyhow!("{e:?}"))? {
                                AnyPublicKey::Ecdsa(k) if k.to_sec1() == account_key => bail!("the certificate's key is the account's"),
                                AnyPublicKey::Ecdsa(k) if k.to_sec1().len() == 65 => {}
                                _ => bail!("not a P-256 key"),
                            }
                            let at = now();
                            let leaf = Certificate::issue_from_csr(
                                &CertSigner::Ecdsa(&self.key),
                                &DistinguishedName::common_name("oxinfer test CA"),
                                &csr,
                                &Validity::new(Time::from_unix(at - 60), Time::from_unix(at + 90 * 86_400)),
                                1000 + i as u64,
                                false,
                            )
                            .map_err(|e| anyhow!("{e:?}"))?;
                            Ok(format!("{}\n{}\n", leaf.to_pem().trim_end(), self.cert.to_pem().trim_end()))
                        })();
                        match issued {
                            Ok(pem) => {
                                let mut st = self.st();
                                st.finalized += 1;
                                st.orders[i].cert_pem = Some(pem);
                                let body = self.order_json(i, &st.orders[i]);
                                drop(st);
                                self.answer(200, body)
                            }
                            Err(e) => self.problem(400, "badCSR", &format!("{e:#}")),
                        }
                    }
                    ("cert", []) => {
                        let pem = self.st().orders[i].cert_pem.clone();
                        match pem {
                            Some(pem) => self.raw(200, "application/pem-certificate-chain", pem.into_bytes()),
                            None => self.problem(404, "malformed", "no certificate yet"),
                        }
                    }
                    _ => self.problem(404, "malformed", "no such resource"),
                }
            }
            _ => self.problem(404, "malformed", &format!("{method} {path}")),
        }
    }

    /// Checks a challenge the way an authority does: by connecting to the server.
    fn validate(&self, i: usize, kind: &str) {
        let (name, token, account) = {
            let st = self.st();
            (st.orders[i].name.clone(), st.orders[i].token.clone(), st.orders[i].account.clone())
        };
        let key_auth = format!("{token}.{}", thumbprint(&self.st().accounts[&account]));
        let result = (|| -> Result<()> {
            let at = *self
                .st()
                .validate_at
                .get(kind)
                .with_context(|| format!("this authority cannot check {kind} here"))?;
            match kind {
                "http-01" => {
                    let mut s = TcpStream::connect_timeout(&at, Duration::from_secs(5))?;
                    s.set_read_timeout(Some(Duration::from_secs(5)))?;
                    let (status, head, body) = exchange(&mut s, "GET", &format!("/.well-known/acme-challenge/{token}"), &name, b"");
                    if status != 200 {
                        bail!("the challenge file answered {status}: {head}");
                    }
                    if body != key_auth.as_bytes() {
                        bail!("the challenge file is {:?}", String::from_utf8_lossy(&body));
                    }
                }
                "tls-alpn-01" => {
                    let (s, _) = tls_to(at, Some(&name), b"acme-tls/1")?;
                    if s.conn().alpn_selected() != Some(&b"acme-tls/1"[..]) {
                        bail!("the server did not choose acme-tls/1");
                    }
                    let der = s.conn().peer_certificates().first().context("no certificate")?.clone();
                    let cert = Certificate::from_der(der).map_err(|e| anyhow!("{e:?}"))?;
                    if cert.subject_alt_names().map_err(|e| anyhow!("{e:?}"))? != [name.clone()] {
                        bail!("the challenge certificate is not for {name} alone");
                    }
                    if !cert.subject_alt_ips().map_err(|e| anyhow!("{e:?}"))?.is_empty() {
                        bail!("the challenge certificate names addresses");
                    }
                    let mut expected = vec![0x04, 0x20];
                    expected.extend_from_slice(&sha256(key_auth.as_bytes()));
                    let ext = cert
                        .extensions()
                        .map_err(|e| anyhow!("{e:?}"))?
                        .into_iter()
                        .find(|e| e.oid == [1, 3, 6, 1, 5, 5, 7, 1, 31])
                        .context("no acmeIdentifier extension")?;
                    if !ext.critical || ext.value != expected {
                        bail!("the acmeIdentifier extension is not critical, or not the key authorization's digest");
                    }
                }
                other => bail!("{other} is not checked here"),
            }
            Ok(())
        })();
        let mut st = self.st();
        match result {
            Ok(()) => {
                st.orders[i].authz = "valid".into();
                st.validated.push(kind.to_string());
            }
            Err(e) => {
                st.orders[i].authz = "invalid".into();
                st.orders[i].error = Some(format!("{e:#}"));
            }
        }
    }
}

impl Drop for Ca {
    fn drop(&mut self) {
        self.stop.trigger();
    }
}

/// A server whose first listener stands for the machine's public port `public`, with `ca` as
/// its authority, `localhost` as its name and `dir` as its state directory.
fn served(ca: &Ca, dir: &TempDir, public: u16, more: &str) -> (Arc<Api>, Running) {
    let (api, s) = server(&format!(
        "listen=127.0.0.1:0,public={public}; tls_dir={}; tls_name=localhost; acme_directory={}; {more}",
        dir.0.display(),
        ca.directory()
    ));
    let kind = if public == 443 { "tls-alpn-01" } else { "http-01" };
    ca.st().validate_at.insert(kind, s.addr());
    (api, s)
}

fn wait_for(what: &str, secs: u64, mut done: impl FnMut() -> bool) {
    let t0 = Instant::now();
    while !done() {
        assert!(t0.elapsed() < Duration::from_secs(secs), "{what}: not within {secs} s");
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[cfg(any(unix, target_os = "fullrust"))]
fn mode(p: &Path) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(p).unwrap().permissions().mode() & 0o777
}

fn store_dir(dir: &TempDir, ca: &Ca) -> PathBuf {
    dir.0.join("acme").join(&hex(&sha256(ca.directory().as_bytes()))[..8])
}

#[test]
fn a_certificate_over_tls_alpn_01() {
    let ca = Ca::start();
    ca.st().bad_nonce_once = true;
    let dir = TempDir::new("acme-alpn");
    let (api, s) = served(&ca, &dir, 443, "");
    let tls = api.tls().unwrap().clone();
    wait_for("a certificate", 30, || tls.trusted().is_some());
    {
        let st = ca.st();
        assert_eq!(st.problems, Vec::<String>::new());
        assert_eq!(st.validated, ["tls-alpn-01"]);
        assert_eq!((st.accounts.len(), st.new_orders, st.finalized, st.directory_gets), (1, 1, 1, 1));
        assert!(!st.bad_nonce_once, "a refused nonce was replaced");
        assert_eq!(st.orders[0].name, "localhost");
    }
    let (name, issued) = tls.trusted().unwrap();
    assert_eq!(name, "localhost");
    assert!(!issued.self_signed && issued.covers("localhost"));
    let own = tls.fingerprint().unwrap();
    assert_ne!(issued.cert_sha256, own);

    // A client that asks for the name gets the authority's certificate, which verifies against
    // the authority's root; with it, Strict-Transport-Security.
    let addr = s.addr();
    let mut roots = RootCertStore::new();
    roots.add_der(ca.cert.to_der().to_vec()).unwrap();
    let config = Config::builder()
        .rng(Arc::new(OsRng))
        .tls_only()
        .roots(roots)
        .server_name("localhost")
        .build();
    let dial = || {
        let t = TcpStream::connect(addr).unwrap();
        t.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        t
    };
    let (mut c, cert, _) = crate::server::tls_client::Https::with_config(dial(), &config).unwrap();
    assert_eq!(cert, issued.cert_sha256);
    assert_eq!(c.conn().peer_certificates().len(), 2, "the chain: the leaf and the authority's");
    let (status, head, _) = exchange(&mut c, "GET", "/v1/models", "localhost", b"");
    assert_eq!(status, 200);
    assert!(head.to_ascii_lowercase().contains("strict-transport-security: max-age="), "{head}");
    // Any other name, or none: the self-signed certificate, and no Strict-Transport-Security.
    for sni in [Some("other.example"), Some("127.0.0.1.example"), None] {
        let (mut c, cert) = tls_to(addr, sni, b"http/1.1").unwrap();
        assert_eq!(cert, own, "{sni:?}");
        let (status, head, _) = exchange(&mut c, "GET", "/v1/models", "localhost", b"");
        assert_eq!(status, 200);
        assert!(!head.to_ascii_lowercase().contains("strict-transport-security"), "{sni:?}: {head}");
    }
    // The challenge is gone with the check: `acme-tls/1` is answered by nothing now.
    assert!(tls_to(addr, Some("localhost"), b"acme-tls/1").is_err());
    // Clients that are not local are sent to the certified name.
    let r = PlainRequest {
        method: "GET",
        target: "/chat?a=1",
        host: Some("203.0.113.5:8443"),
        peer: Some("198.51.100.7:1".parse().unwrap()),
        local: Some(addr),
    };
    assert_eq!(tls.plain_http(&r), Verdict::Redirect("https://localhost:8443/chat?a=1".into()));

    // What is kept, and how: the account key, the certificate and its key, readable by the
    // user only; when it was asked.
    let store = store_dir(&dir, &ca);
    for f in ["account.key", "state.json", "localhost.key", "localhost.crt"] {
        assert!(store.join(f).is_file(), "{f}");
        #[cfg(any(unix, target_os = "fullrust"))]
        assert_eq!(mode(&store.join(f)), 0o600, "{f}");
    }
    #[cfg(any(unix, target_os = "fullrust"))]
    assert_eq!((mode(&dir.0), mode(&dir.0.join("acme")), mode(&store)), (0o700, 0o700, 0o700));
    let state: Value = serde_json::from_str(&std::fs::read_to_string(store.join("state.json")).unwrap()).unwrap();
    assert_eq!(state["directory"], ca.directory());
    assert_eq!(state["account"], format!("{}/acct/1", ca.base));
    let rec = &state["names"]["localhost"];
    assert!(
        rec["requested"].as_u64().unwrap() + 60 > now() && rec["failures"] == 0 && rec["error"].is_null(),
        "{rec}"
    );
    // (No key in the state file.)
    assert!(!std::fs::read_to_string(store.join("state.json")).unwrap().contains("PRIVATE"));
    let chain = std::fs::read_to_string(store.join("localhost.crt")).unwrap();
    assert_eq!(tls::pem_certs(&chain).len(), 2);
    // The status page tells it, and when it is renewed: at two thirds of its life, and not
    // within a day.
    let st = tls.status();
    assert_eq!(
        (&st["trusted"]["name"], &st["acme"]["state"], &st["acme"]["name"]),
        (&json!("localhost"), &json!("valid"), &json!("localhost"))
    );
    assert_eq!(st["trusted"]["fingerprint"], hex(&issued.cert_sha256));
    assert_eq!(st["acme"]["next_attempt"], renew_at(issued.not_before, issued.not_after));
    assert!(renew_at(issued.not_before, issued.not_after) > now() + 59 * 86_400);
    assert_eq!(tls.brief()["trusted"]["name"], "localhost");
    s.stop().unwrap();
    drop(api);

    // A restart: the certificate kept is served again, and the authority is not asked anything.
    let (api, s) = served(&ca, &dir, 443, "");
    let tls = api.tls().unwrap().clone();
    wait_for("the certificate kept", 15, || tls.trusted().is_some());
    assert_eq!(tls.trusted().unwrap().1.cert_sha256, issued.cert_sha256);
    assert_eq!(tls_to(s.addr(), Some("localhost"), b"http/1.1").unwrap().1, issued.cert_sha256);
    std::thread::sleep(Duration::from_millis(1500));
    {
        let st = ca.st();
        assert_eq!((st.accounts.len(), st.new_orders, st.finalized, st.directory_gets), (1, 1, 1, 1));
        assert_eq!(st.problems, Vec::<String>::new());
    }
    s.stop().unwrap();
}

#[test]
fn a_certificate_over_http_01() {
    let ca = Ca::start();
    let dir = TempDir::new("acme-http");
    let (api, s) = served(&ca, &dir, 80, "");
    let tls = api.tls().unwrap().clone();
    wait_for("a certificate", 30, || tls.trusted().is_some());
    {
        let st = ca.st();
        assert_eq!(st.problems, Vec::<String>::new());
        assert_eq!(st.validated, ["http-01"]);
        assert_eq!((st.accounts.len(), st.new_orders, st.finalized), (1, 1, 1));
    }
    let issued = tls.trusted().unwrap().1;
    assert_eq!(tls_to(s.addr(), Some("LOCALHOST"), b"http/1.1").unwrap().1, issued.cert_sha256);
    // The challenge's file is gone with the check.
    let token = ca.st().orders[0].token.clone();
    let (status, _, _) = exchange(
        &mut TcpStream::connect(s.addr()).unwrap(),
        "GET",
        &format!("/.well-known/acme-challenge/{token}"),
        "localhost",
        b"",
    );
    assert_eq!(status, 404);
    // Port 80 alone: clients that are not local are sent to https on that same port.
    let r = PlainRequest {
        method: "GET",
        target: "/",
        host: Some("203.0.113.5"),
        peer: Some("198.51.100.7:1".parse().unwrap()),
        local: Some(s.addr()),
    };
    assert_eq!(tls.plain_http(&r), Verdict::Redirect("https://localhost:80/".into()));
    s.stop().unwrap();
}

/// The challenge's file is served over plain HTTP to the authority, which is not a local
/// client: no redirect, no refusal. Nothing else under that path is.
#[test]
fn the_challenge_file_is_served_to_everyone() {
    let (api, s) = server("");
    let tls = api.tls().unwrap();
    let from = |target: &'static str, method: &'static str| PlainRequest {
        method,
        target,
        host: Some("vbspj6y.g-dns.net"),
        peer: Some("198.51.100.7:1".parse().unwrap()),
        local: Some(s.addr()),
    };
    tls.set_http01("tok_en-1", Some("tok_en-1.thumb"));
    assert_eq!(
        tls.plain_http(&from("/.well-known/acme-challenge/tok_en-1", "GET")),
        Verdict::Challenge("tok_en-1.thumb".into())
    );
    let (code, location, content_type, body) =
        crate::server::http::gate(tls, &from("/.well-known/acme-challenge/tok_en-1", "GET")).unwrap();
    assert_eq!(
        (code, location, content_type, body.as_slice()),
        (200, None, "application/octet-stream", &b"tok_en-1.thumb"[..])
    );
    // Over the wire, from this machine.
    let (status, _, body) = exchange(
        &mut TcpStream::connect(s.addr()).unwrap(),
        "GET",
        "/.well-known/acme-challenge/tok_en-1",
        "x",
        b"",
    );
    assert_eq!((status, body.as_slice()), (200, &b"tok_en-1.thumb"[..]));
    // Another token: not redirected (the authority would follow it nowhere), answered by the
    // API as any unknown path.
    assert_eq!(tls.plain_http(&from("/.well-known/acme-challenge/other", "GET")), Verdict::Serve);
    assert!(matches!(tls.plain_http(&from("/.well-known/other", "GET")), Verdict::Redirect(_)));
    tls.set_http01("tok_en-1", None);
    assert_eq!(tls.plain_http(&from("/.well-known/acme-challenge/tok_en-1", "GET")), Verdict::Serve);
    s.stop().unwrap();
}

#[test]
fn a_failed_check_waits_before_the_next_try() {
    let ca = Ca::start();
    let dir = TempDir::new("acme-fail");
    let (api, s) = served(&ca, &dir, 443, "");
    // The authority reaches something else on port 443: a port nothing listens on.
    let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
    ca.st().validate_at.insert("tls-alpn-01", closed);
    let tls = api.tls().unwrap().clone();
    let state_file = store_dir(&dir, &ca).join("state.json");
    let record = || {
        std::fs::read_to_string(&state_file)
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .map(|v| v["names"]["localhost"].clone())
            .filter(|r| r["failures"].as_u64().is_some_and(|f| f > 0))
    };
    wait_for("the failure to be noted", 30, || record().is_some());
    let rec = record().unwrap();
    assert_eq!(rec["failures"], 1);
    assert!(rec["error"].as_str().unwrap().contains("check failed"), "{rec}");
    // No certificate was asked for (the check failed before): the day's one is not spent.
    assert_eq!(rec["requested"], 0);
    assert!(tls.trusted().is_none());
    // The self-signed certificate is served, whatever name is asked for.
    assert_eq!(
        tls_to(s.addr(), Some("localhost"), b"http/1.1").unwrap().1,
        tls.fingerprint().unwrap()
    );
    // And the authority is left alone: one order, none after it.
    std::thread::sleep(Duration::from_secs(3));
    {
        let st = ca.st();
        assert_eq!((st.new_orders, st.finalized, st.accounts.len()), (1, 0, 1));
        assert_eq!(st.problems, Vec::<String>::new());
    }
    let st = tls.status();
    assert_eq!(st["acme"]["state"], "failed");
    let next = st["acme"]["next_attempt"].as_u64().unwrap();
    let failed = rec["failed"].as_u64().unwrap();
    assert_eq!(next, failed + BACKOFF_FIRST);
    s.stop().unwrap();
    drop(api);
    // Nor by a restart: what was asked is remembered, and the wait goes on.
    let (api, s) = served(&ca, &dir, 443, "");
    std::thread::sleep(Duration::from_millis(2500));
    let orders = ca.st().new_orders;
    let asked = ca.st().directory_gets;
    assert_eq!((orders, asked), (1, 1));
    assert!(api.tls().unwrap().trusted().is_none());
    s.stop().unwrap();
}

#[test]
fn the_authoritys_retry_after_is_kept() {
    let ca = Ca::start();
    ca.st().refuse_orders = Some((429, 7200));
    let dir = TempDir::new("acme-limit");
    let (api, s) = served(&ca, &dir, 80, "");
    let tls = api.tls().unwrap().clone();
    wait_for("the refusal to be noted", 30, || tls.status()["acme"]["state"] == "failed");
    let st = tls.status();
    let next = st["acme"]["next_attempt"].as_u64().unwrap();
    assert!(next > now() + 7100 && next <= now() + 7200, "{st}");
    assert!(st["acme"]["error"].as_str().unwrap().contains("too many certificates"), "{st}");
    assert_eq!(ca.st().new_orders, 0);
    s.stop().unwrap();
}

#[test]
fn nothing_is_asked_without_a_public_port() {
    let ca = Ca::start();
    let dir = TempDir::new("acme-none");
    let asks = |pairs: &str| {
        let (api, s) = server(&format!(
            "tls_dir={}; tls_name=localhost; acme_directory={}; {pairs}",
            dir.0.display(),
            ca.directory()
        ));
        std::thread::sleep(Duration::from_millis(2500));
        let trusted = api.tls().unwrap().trusted().is_some();
        s.stop().unwrap();
        (ca.st().directory_gets, trusted)
    };
    // No listener on public port 443 or 80.
    assert_eq!(asks("listen=127.0.0.1:0"), (0, false));
    assert_eq!(asks("listen=127.0.0.1:0,public=8443"), (0, false));
    // One, and `acme` off; TLS off; no state directory to keep a certificate in.
    assert_eq!(asks("listen=127.0.0.1:0,public=443; acme=0"), (0, false));
    assert_eq!(asks("listen=127.0.0.1:0,public=443; tls=0"), (0, false));
    assert_eq!(asks("listen=127.0.0.1:0,public=443; tls_dir=none"), (0, false));
    // An authority that offers no check this server can answer (it has no way to this server).
    let (api, s) = server(&format!(
        "listen=127.0.0.1:0,public=443; tls_dir={}; tls_name=localhost; acme_directory={}",
        dir.0.display(),
        ca.directory()
    ));
    wait_for("the failure", 30, || api.tls().unwrap().status()["acme"]["state"] == "failed");
    let st = api.tls().unwrap().status();
    assert!(st["acme"]["error"].as_str().unwrap().contains("none of the checks"), "{st}");
    assert_eq!(ca.st().finalized, 0);
    s.stop().unwrap();
}

#[test]
fn when_a_certificate_is_asked_for() {
    // Renewal at two thirds of the life.
    assert_eq!(renew_at(0, 90 * 86_400), 60 * 86_400);
    assert_eq!(renew_at(1_000_000, 1_000_000 + 9), 1_000_006);
    assert_eq!(renew_at(500, 400), 500);
    // The wait after failures: five minutes, doubled, a day at most.
    let waits: Vec<u64> = (0..12).map(backoff).collect();
    assert_eq!(waits, [0, 300, 600, 1200, 2400, 4800, 9600, 19200, 38400, 76800, 86400, 86400]);
    assert_eq!(backoff(u32::MAX), BACKOFF_MAX);

    let day = 86_400;
    let r = |requested: u64, failures: u32, failed: u64, retry_after: u64| Record {
        requested,
        failures,
        failed,
        retry_after,
        error: None,
    };
    let fresh = Record::default();
    // Nothing held, nothing asked yet: now.
    assert_eq!(next_attempt(&fresh, None), 0);
    // A certificate held: at two thirds of its life.
    assert_eq!(next_attempt(&fresh, Some((1000, 1000 + 90 * day))), 1000 + 60 * day);
    // Just issued: the renewal time, far beyond the day.
    assert_eq!(next_attempt(&r(1000, 0, 0, 0), Some((940, 940 + 90 * day))), 940 + 60 * day);
    // A certificate that is past its renewal time but was asked for today: not before a day.
    assert_eq!(next_attempt(&r(5000, 0, 0, 0), Some((0, 6000))), 5000 + day);
    // Failures: the wait from the last one; a request that reached the authority's count holds
    // for a day however few the failures.
    assert_eq!(next_attempt(&r(0, 1, 7000, 0), None), 7300);
    assert_eq!(next_attempt(&r(0, 3, 7000, 0), None), 7000 + 1200);
    assert_eq!(next_attempt(&r(0, 30, 7000, 0), None), 7000 + day);
    assert_eq!(next_attempt(&r(7000, 1, 7000, 0), None), 7000 + day);
    // What the authority asked for is kept, when it is later than the rest.
    assert_eq!(next_attempt(&r(0, 1, 7000, 7000 + 7200), None), 7000 + 7200);
    assert_eq!(next_attempt(&r(0, 1, 7000, 7100), None), 7300);
    // A failed renewal waits too, and never moves the renewal earlier.
    assert_eq!(next_attempt(&r(0, 2, 100 * day, 0), Some((0, 90 * day))), 100 * day + 600);
    assert_eq!(next_attempt(&r(0, 2, 10 * day, 0), Some((0, 90 * day))), 60 * day);
    // A record survives the state file.
    let rec = Record {
        requested: 5,
        failures: 2,
        failed: 7,
        retry_after: 9,
        error: Some("x".into()),
    };
    assert_eq!(Record::from_json(&rec.to_json()), rec);
    assert_eq!(Record::from_json(&Value::Null), Record::default());
}

fn bound(addr: &str, public: u16) -> Bound {
    Bound {
        addr: addr.parse().unwrap(),
        public,
    }
}

#[test]
fn which_name_and_which_check() {
    // The challenges by the public ports served.
    assert_eq!(challenge_kinds(&[bound("0.0.0.0:8080", 8080)]), Vec::<&str>::new());
    assert_eq!(challenge_kinds(&[bound("0.0.0.0:443", 443)]), ["tls-alpn-01"]);
    assert_eq!(challenge_kinds(&[bound("0.0.0.0:8080", 80)]), ["http-01"]);
    assert_eq!(
        challenge_kinds(&[bound("0.0.0.0:80", 80), bound("0.0.0.0:8443", 443)]),
        ["tls-alpn-01", "http-01"]
    );

    // The public address: the one given; a public one a listener is bound to; the one the
    // cluster's members see.
    let ip = |s: &str| s.parse::<IpAddr>().unwrap();
    let wild = [bound("0.0.0.0:443", 443)];
    assert_eq!(
        tls::public_address(Some(ip("::ffff:168.100.244.251")), &wild, &[]),
        Some(ip("168.100.244.251"))
    );
    assert_eq!(
        tls::public_address(None, &[bound("168.100.244.251:443", 443)], &[ip("8.8.8.8")]),
        Some(ip("168.100.244.251"))
    );
    assert_eq!(tls::public_address(None, &wild, &[]), None);
    assert_eq!(
        tls::public_address(None, &[bound("192.168.0.50:443", 443), bound("127.0.0.1:80", 80)], &[]),
        None
    );
    assert_eq!(
        tls::public_address(None, &wild, &[ip("192.168.0.50"), ip("203.0.113.7"), ip("203.0.113.7")]),
        Some(ip("203.0.113.7"))
    );
    // Members that see two different public addresses: no guess.
    assert_eq!(tls::public_address(None, &wild, &[ip("203.0.113.7"), ip("203.0.113.8")]), None);
    assert_eq!(tls::public_address(None, &wild, &[ip("10.0.0.1"), ip("100.64.0.9")]), None);

    // The name: the user's own, else the g-dns.net name of the public address.
    let manager = |directory: &str| Manager {
        tls: Weak::new(),
        api: Weak::new(),
        directory: directory.into(),
        kinds: vec!["tls-alpn-01"],
        log: false,
        said: None,
        serving: None,
    };
    let opts = |pairs: &str| {
        let mut o = crate::server::ServerOptions::from_pairs(pairs).unwrap();
        o.set("log", "0").unwrap();
        o
    };
    let m = manager(LETS_ENCRYPT);
    let t = Tls::new(&opts("public_ip=168.100.244.251"), wild.to_vec()).unwrap();
    assert_eq!(m.name(&t, &[]).unwrap(), "vbspj6y.g-dns.net");
    let t = Tls::new(&opts("tls_name=AI.Example.COM."), wild.to_vec()).unwrap();
    assert_eq!(m.name(&t, &[]).unwrap(), "ai.example.com");
    let t = Tls::new(&opts(""), wild.to_vec()).unwrap();
    assert_eq!(m.name(&t, &[ip("203.0.113.7")]).unwrap(), gdns::name(ip("203.0.113.7")));
    // No way to tell: no name, and how to give one.
    let e = m.name(&t, &[]).unwrap_err().to_string();
    assert!(e.contains("--public-ip") && e.contains("--tls-name"), "{e}");
    // Names no public authority certifies.
    for bad in ["localhost", "10.0.0.1", "a b.example", "../x.example", ".example.com"] {
        let t = Tls::new(&opts(&format!("tls_name={bad}")), wild.to_vec()).unwrap();
        assert!(m.name(&t, &[]).is_err(), "{bad}");
    }
    // (A test authority on this machine certifies a name without a dot.)
    let t = Tls::new(&opts("tls_name=localhost"), wild.to_vec()).unwrap();
    assert_eq!(manager("http://127.0.0.1:1/directory").name(&t, &[]).unwrap(), "localhost");

    // Before the authority is asked: the name must lead to this machine.
    let own: BTreeSet<IpAddr> = [ip("168.100.244.251"), ip("127.0.0.1")].into();
    assert!(points_here("n.example", &[ip("168.100.244.251")], &own).is_ok());
    assert!(points_here("n.example", &[ip("2001:db8::1"), ip("::ffff:168.100.244.251")], &own).is_ok());
    let e = points_here("n.example", &[ip("203.0.113.7")], &own).unwrap_err().to_string();
    assert!(e.contains("203.0.113.7") && e.contains("--public-ip"), "{e}");
    assert!(
        points_here("n.example", &[], &own)
            .unwrap_err()
            .to_string()
            .contains("does not resolve")
    );

    // Only an authority on this machine may be spoken to in plain HTTP.
    assert!(
        local_directory("http://127.0.0.1:14000/dir") && local_directory("http://localhost/dir") && local_directory("https://[::1]:1/d")
    );
    assert!(!local_directory(LETS_ENCRYPT) && !local_directory(LETS_ENCRYPT_STAGING) && !local_directory("http://127.0.0.1.example/dir"));
    let key = BoxedEcdsaPrivateKey::generate(CurveId::P256, &mut OsRng);
    let e = Client::new("http://acme.example/directory", key, None).err().unwrap().to_string();
    assert!(e.contains("https://"), "{e}");
}

#[test]
fn base64url_and_the_signed_requests() {
    // RFC 4648 §10, in the URL-safe alphabet without padding.
    for (plain, coded) in [
        ("", ""),
        ("f", "Zg"),
        ("fo", "Zm8"),
        ("foo", "Zm9v"),
        ("foob", "Zm9vYg"),
        ("fooba", "Zm9vYmE"),
        ("foobar", "Zm9vYmFy"),
    ] {
        assert_eq!(b64url(plain.as_bytes()), coded);
    }
    assert_eq!(b64url(&[0xfb, 0xff, 0xfe]), "-__-");
    // A signed request: its header names the key, the nonce and the address, and its
    // signature verifies with the key's public half.
    let key = BoxedEcdsaPrivateKey::generate(CurveId::P256, &mut OsRng);
    let jwk_text = jwk(&key).unwrap();
    let jwk_value: Value = serde_json::from_str(&jwk_text).unwrap();
    assert!(jwk_text.starts_with(r#"{"crv":"P-256","kty":"EC","x":""#), "{jwk_text}");
    for (kid, payload) in [(None, r#"{"termsOfServiceAgreed":true}"#), (Some("https://ca.test/acct/7"), "")] {
        let body: Value = serde_json::from_str(&jws(&key, kid, "nonce-1", "https://ca.test/x", payload).unwrap()).unwrap();
        let protected: Value = serde_json::from_slice(&unb64(body["protected"].as_str().unwrap())).unwrap();
        assert_eq!(
            (&protected["alg"], &protected["nonce"], &protected["url"]),
            (&json!("ES256"), &json!("nonce-1"), &json!("https://ca.test/x"))
        );
        match kid {
            Some(k) => assert_eq!((&protected["kid"], &protected["jwk"]), (&json!(k), &Value::Null)),
            None => assert_eq!((&protected["jwk"], &protected["kid"]), (&jwk_value, &Value::Null)),
        }
        assert_eq!(unb64(body["payload"].as_str().unwrap()), payload.as_bytes());
        let sig = unb64(body["signature"].as_str().unwrap());
        assert_eq!(sig.len(), 64);
        let der_body = [der_int(&sig[..32]), der_int(&sig[32..])].concat();
        let mut der = vec![0x30, der_body.len() as u8];
        der.extend(der_body);
        let signed = format!("{}.{}", body["protected"].as_str().unwrap(), body["payload"].as_str().unwrap());
        let sig = BoxedEcdsaSignature::from_der(&der).unwrap();
        public_key(&jwk_value).verify::<Sha256>(signed.as_bytes(), &sig).unwrap();
        assert!(
            public_key(&jwk_value)
                .verify::<Sha256>(format!("{signed}x").as_bytes(), &sig)
                .is_err()
        );
    }
    // The key authorization: the token and the key's thumbprint (RFC 7638), worked out twice.
    assert_eq!(key_authorization(&key, "tok").unwrap(), format!("tok.{}", thumbprint(&jwk_value)));
}
