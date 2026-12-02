//! The HuggingFace token of this process: where the hub client takes it from, and what it says
//! when the hub refuses a repository.
//!
//! The environment's (`HF_TOKEN`, else `HUGGING_FACE_HUB_TOKEN`) when it is set, else the one a
//! server was given by an admin ([`set_stored_token`]: docs/server.md, "The Hugging Face
//! token"). A command line without a server has the environment's only. The token is sent to
//! the HuggingFace endpoint and nowhere else ([`super::net::Cfg::is_hf`]), and is in no message.

use super::net;
use std::sync::RwLock;
use std::time::Duration;

/// The token a server holds for this process ([`set_stored_token`]).
static STORED: RwLock<Option<String>> = RwLock::new(None);

/// Gives the hub client the token a server stores (None: it has none), used by every request
/// from then on unless the environment has one. Called by the server at its start and when the
/// setting changes; the environment is not written.
pub fn set_stored_token(token: Option<String>) {
    *STORED.write().unwrap_or_else(|p| p.into_inner()) = token.filter(|t| !t.is_empty());
}

/// The environment's token: `HF_TOKEN`, else `HUGGING_FACE_HUB_TOKEN`.
pub fn env_token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .ok()
        .filter(|t| !t.is_empty())
        .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
        .filter(|t| !t.is_empty())
}

/// The environment's token when there is one, else the stored one.
fn pick(env: Option<String>, stored: Option<String>) -> Option<String> {
    env.or(stored)
}

/// The token the hub client sends.
pub(super) fn current() -> Option<String> {
    pick(env_token(), STORED.read().unwrap_or_else(|p| p.into_inner()).clone())
}

/// The value of the `Authorization` header for `token`.
pub(super) fn bearer(token: &str) -> String {
    format!("Bearer {token}")
}

/// What the hub's refusal of `what` (a repository, or one of its files) is told as: HTTP 401
/// or 403. It says whether a token was sent, and where one is given.
pub(super) fn denied(what: &str, status: u16) -> String {
    let sent = if env_token().is_some() {
        "the token of this process's environment was sent, which goes before one set on the server: its account has not \
         accepted the repository's license, or may not read it"
    } else if current().is_some() {
        "a token was sent: its account has not accepted the repository's license, or may not read it"
    } else {
        "no token was sent"
    };
    format!(
        "{what}: access denied (HTTP {status}): the repository is gated or private, or there is none of that name ({sent}). \
         For a gated one, accept its license on huggingface.co with the account of the token, and give the token: on a \
         server, an admin sets it for every member of the cluster in the web GUI under Server > API keys (Hugging Face \
         token; PUT /v1/settings/hf-token); else set HF_TOKEN in the environment."
    )
}

/// What the hub said of a token ([`check_token`]).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TokenCheck {
    /// It is this account's.
    Account(String),
    /// The hub refuses it (the HTTP status: 401).
    Refused(u16),
    /// The hub could not be asked, or did not answer as the hub does: why.
    Unknown(String),
}

/// Asks the hub whose `token` is (`GET /api/whoami-v2` on the HuggingFace endpoint, with the
/// token and nothing else of this machine), within ten seconds.
pub fn check_token(token: &str) -> TokenCheck {
    let cfg = net::cfg();
    if cfg.offline {
        return TokenCheck::Unknown("the hub client is offline".into());
    }
    // (A test that forgot to name its own hub asks none.)
    #[cfg(test)]
    if !cfg.hf.starts_with("http://127.0.0.1:") {
        return TokenCheck::Unknown("a test asks no hub but its own".into());
    }
    let url = format!("{}/api/whoami-v2", cfg.hf);
    // (No error below carries the request's headers; the token is taken out all the same.)
    let clean = |e: String| e.replace(token, "[token]");
    let req = match net::request(&cfg, &url, false) {
        Ok(r) => r.header("Authorization", &bearer(token)),
        Err(e) => return TokenCheck::Unknown(clean(format!("{e:#}"))),
    };
    match net::send(req, cfg.meta.min(Duration::from_secs(10))) {
        Ok(r) if r.status == 200 => {
            let name = serde_json::from_slice::<serde_json::Value>(&r.body)
                .ok()
                .and_then(|v| v.get("name").and_then(|n| n.as_str()).map(str::to_string))
                .filter(|n| !n.is_empty());
            match name {
                Some(n) => TokenCheck::Account(n.chars().filter(|c| !c.is_control()).take(96).collect()),
                None => TokenCheck::Unknown(format!("{url}: not the hub's answer")),
            }
        }
        Ok(r) if r.status == 401 || r.status == 403 => TokenCheck::Refused(r.status),
        Ok(r) => TokenCheck::Unknown(format!("{url}: HTTP {}", r.status)),
        Err(e) => TokenCheck::Unknown(clean(format!("{e:#}"))),
    }
}

/// Runs `f` with this thread's hub client asking `endpoint` (`http://127.0.0.1:PORT`, a local
/// server of the test) in place of huggingface.co, with short timeouts.
#[cfg(test)]
pub(crate) fn with_endpoint<T>(endpoint: &str, f: impl FnOnce() -> T) -> T {
    let cfg = net::Cfg {
        hf: endpoint.trim_end_matches('/').to_string(),
        hub: Some(super::Hub::HuggingFace),
        offline: false,
        check: Duration::from_secs(5),
        meta: Duration::from_secs(5),
        stall: Duration::from_secs(5),
        retries: 1,
        backoff: Duration::from_millis(10),
        ..net::cfg()
    };
    net::with_cfg(cfg, f)
}

/// Serializes the tests that write the process's stored token.
#[cfg(test)]
pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// What the tests of the token share: a local hub that keeps what it was asked.
#[cfg(test)]
pub(crate) mod testing {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    /// A local hub: answers every request with `status` and `body`, and keeps the request heads.
    pub(crate) fn hub(status: &'static str, body: &'static str) -> (String, Arc<Mutex<Vec<String>>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        let heads = Arc::new(Mutex::new(Vec::new()));
        let seen = heads.clone();
        std::thread::spawn(move || {
            for mut s in l.incoming().flatten() {
                let (mut head, mut b) = (Vec::new(), [0u8; 1]);
                while !head.ends_with(b"\r\n\r\n") {
                    match s.read(&mut b) {
                        Ok(1) => head.push(b[0]),
                        _ => break,
                    }
                }
                seen.lock().unwrap().push(String::from_utf8_lossy(&head).into_owned());
                let _ = write!(
                    s,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        (url, heads)
    }

    /// The `Authorization` header of a request head.
    pub(crate) fn authorization(head: &str) -> Option<String> {
        head.lines()
            .find_map(|l| l.split_once(':').filter(|(k, _)| k.eq_ignore_ascii_case("authorization")))
            .map(|(_, v)| v.trim().to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{authorization, hub};
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn the_environment_wins_over_the_stored_token() {
        let (e, s) = (Some("hf_env".to_string()), Some("hf_stored".to_string()));
        assert_eq!(pick(e.clone(), s.clone()), e);
        assert_eq!(pick(None, s.clone()), s);
        assert_eq!(pick(e.clone(), None), e);
        assert_eq!(pick(None, None), None);
        assert_eq!(bearer("hf_x"), "Bearer hf_x");
    }

    /// The stored token is what a request to the endpoint carries (when the environment of the
    /// test run has none), a request elsewhere carries none, and a cleared one is sent no more.
    #[test]
    fn requests_carry_the_stored_token() {
        let _one = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let (url, heads) = hub("200 OK", "{}");
        let fake = "hf_testStoredTokenNotARealOne0001";
        let ask = |auth: bool| {
            let cfg = net::cfg();
            let r = net::send(net::request(&cfg, &format!("{}/api/models/org/x", cfg.hf), auth).unwrap(), cfg.meta).unwrap();
            assert_eq!(r.status, 200);
            authorization(&heads.lock().unwrap().pop().unwrap())
        };
        with_endpoint(&url, || {
            set_stored_token(Some(fake.to_string()));
            let with = ask(true);
            let without = ask(false);
            set_stored_token(None);
            let cleared = ask(true);
            assert!(without.is_none());
            // (The environment's token is not printed, should the run have one.)
            match env_token() {
                None => {
                    assert_eq!(with.as_deref(), Some(format!("Bearer {fake}").as_str()));
                    assert!(cleared.is_none());
                }
                Some(e) => {
                    let e = bearer(&e);
                    assert!(with.as_deref() == Some(e.as_str()), "the environment's token goes first");
                    assert!(cleared.as_deref() == Some(e.as_str()), "the environment's token stays");
                }
            }
        });
    }

    #[test]
    fn the_hub_names_the_account_of_a_token() {
        let fake = "hf_testCheckedTokenNotARealOne002";
        let (url, heads) = hub("200 OK", r#"{"type":"user","name":"somebody","orgs":[]}"#);
        with_endpoint(&url, || assert_eq!(check_token(fake), TokenCheck::Account("somebody".into())));
        let head = heads.lock().unwrap().pop().unwrap();
        assert!(head.starts_with("GET /api/whoami-v2 HTTP/1.1\r\n"), "{head}");
        assert_eq!(authorization(&head), Some(format!("Bearer {fake}")));
        // Nothing of this machine goes with it: the request line, the host, and the client's
        // fixed headers.
        let names: Vec<String> = head
            .lines()
            .skip(1)
            .filter_map(|l| l.split_once(':').map(|(k, _)| k.to_ascii_lowercase()))
            .collect();
        for n in &names {
            assert!(
                ["host", "user-agent", "accept", "accept-encoding", "authorization", "connection"].contains(&n.as_str()),
                "{head}"
            );
        }

        let (url, _) = hub("401 Unauthorized", r#"{"error":"Invalid user token."}"#);
        with_endpoint(&url, || assert_eq!(check_token(fake), TokenCheck::Refused(401)));
        let (url, _) = hub("404 Not Found", "{}");
        with_endpoint(&url, || assert!(matches!(check_token(fake), TokenCheck::Unknown(_))));
        // Nothing listens there: stored without a check, and the token is not in the reason.
        let gone = {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            format!("http://{}", l.local_addr().unwrap())
        };
        with_endpoint(&gone, || match check_token(fake) {
            TokenCheck::Unknown(why) => assert!(!why.contains(fake), "{why}"),
            other => panic!("{other:?}"),
        });
    }

    #[test]
    fn a_refusal_says_where_the_token_is_set() {
        let m = denied("org/gated", 403);
        assert!(m.contains("org/gated: access denied (HTTP 403)"), "{m}");
        assert!(m.contains("Server > API keys") && m.contains("/v1/settings/hf-token"), "{m}");
        assert!(m.contains("accept its license on huggingface.co") && m.contains("HF_TOKEN"), "{m}");
    }
}
