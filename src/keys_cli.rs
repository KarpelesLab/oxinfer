//! `oxinfer keys`: the API keys of a server (docs/server.md, "API keys"), through its `/v1/keys`
//! endpoints, or in the store file of this machine when the server cannot be asked.

use anyhow::{Context, Result, bail};
use oxinfer::server::{cluster, keys};
use serde_json::{Value, json};

pub const USAGE: &str = "usage: oxinfer keys COMMAND [options]\n\
\n\
The API keys of the oxinfer server running on this machine (oxinfer serve / web). An admin key\n\
does everything the server's own --api-key does. A user key runs inference (chat, completions,\n\
embeddings, images, audio, video, ...) on the models that are already downloaded, on this server\n\
or on a member of its cluster, and may have such a model loaded; it never downloads, deletes or\n\
configures anything and sees neither the keys nor the cluster. In a cluster a key works on every\n\
member, and so does its revocation. See docs/server.md.\n\
\n\
commands:\n\
\x20 add [--name NAME] [--role user|admin]\n\
\x20                      make a key (default: a user key) and print it. It is shown this once:\n\
\x20                      the server keeps its SHA-256 only\n\
\x20 list                 the keys: id, role, name, made, last used, revoked\n\
\x20 revoke NAME|ID       revoke a key, by its name, its id or the beginning of its id\n\
\n\
options:\n\
\x20 --server [https://]HOST:PORT[,fingerprint=SHA256]  the server's address (default\n\
\x20                      127.0.0.1:8080). Plain HTTP to this machine and its local networks,\n\
\x20                      HTTPS to any other: a certificate no public authority vouches for\n\
\x20                      must be the one pinned with fingerprint= (what the server printed at\n\
\x20                      start), else it is trusted on first use and remembered\n\
\x20 --api-key KEY        an admin key of it: its --api-key or a stored admin key (default\n\
\x20                      $OXINFER_API_KEY). Not needed on a loopback listener without --api-key\n\
\x20 --local              act on this machine's key store file, without asking a server\n\
\x20 --keys-dir DIR       that store's directory (default ~/.cache/oxinfer/keys); implies --local\n\
\x20 --json               print the answer as JSON\n\
\n\
The server is asked first. When nothing answers at the default address, when the server refuses\n\
changes over HTTP (a non-loopback address and no key yet) or wants an admin key that was not\n\
given, the store file is read and written directly instead: whoever may write it has that right,\n\
as for the cluster's secret. A line on standard error says which way it went. A running server\n\
takes a key written this way in when it is first used, a revocation within 5 seconds, and tells\n\
its cluster. Not for a --server on another machine (whose store is not this one's) nor with\n\
--api-key on the command line (which was meant to work): those are then errors.\n\
\n\
From the first stored key on, a server that listens on a non-loopback address takes no request\n\
without a key (before, it took inference requests from anyone who could reach it). A loopback\n\
listener stays open to this machine as before.";

fn ago(t: &Value) -> String {
    let Some(t) = t.as_u64() else { return "never".into() };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(t);
    match now.saturating_sub(t) {
        d if d < 120 => "just now".into(),
        d if d < 7200 => format!("{} min ago", d / 60),
        d if d < 172_800 => format!("{} h ago", d / 3600),
        d => format!("{} days ago", d / 86_400),
    }
}

fn print_list(v: &Value) {
    let rows: Vec<&Value> = v["data"].as_array().into_iter().flatten().collect();
    if rows.is_empty() {
        println!("no keys (oxinfer keys add [--name NAME] [--role user|admin])");
        return;
    }
    let wide = rows
        .iter()
        .map(|r| r["name"].as_str().unwrap_or("").chars().count())
        .max()
        .unwrap_or(4)
        .max(4);
    println!(
        "{:<12}  {:<5}  {:<wide$}  {:<12}  {:<12}  STATE",
        "ID", "ROLE", "NAME", "MADE", "LAST USED"
    );
    for r in rows {
        let s = |k: &str| r[k].as_str().unwrap_or("-");
        println!(
            "{:<12}  {:<5}  {:<wide$}  {:<12}  {:<12}  {}",
            s("id"),
            s("role"),
            s("name"),
            ago(&r["created"]),
            ago(&r["last_used"]),
            if r["revoked"].is_null() {
                "active".to_string()
            } else {
                format!("revoked {}", ago(&r["revoked"]))
            }
        );
    }
}

/// Why a command acted on the store file itself.
enum Direct {
    /// `--local` or `--keys-dir`.
    Asked,
    /// Nothing answers at the server's address.
    NoServer,
    /// The server refuses every change over HTTP: a non-loopback listener without a key.
    ReadOnly,
    /// The server wants an admin key the caller did not give.
    NeedsKey,
}

/// Whether the server at `server` has taken in the key just written to its store: it answers
/// the key as what it is. None: no server answers there.
fn taken_in(server: &str, v: &Value) -> Option<bool> {
    let key = v["key"].as_str()?;
    let t0 = std::time::Instant::now();
    loop {
        let (status, got) = cluster::control(server, Some(key), "GET", "/v1/keys", None).ok()?;
        let known = match v["role"].as_str() {
            Some("admin") => status == 200 && got["data"].as_array().is_some_and(|d| d.iter().any(|k| k["id"] == v["id"])),
            _ => status == 403 && got.pointer("/error/code").and_then(Value::as_str) == Some("forbidden_for_user_key"),
        };
        if known {
            return Some(true);
        }
        if t0.elapsed() > std::time::Duration::from_secs(8) {
            return Some(false);
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
}

/// Whether a server address is this machine's own (a loopback name or address): its store is
/// then the one a command here can reach.
fn on_this_machine(server: &str) -> bool {
    // (An address given as https://, or with a fingerprint, names a server that was meant to
    // answer: a certificate that is not the one expected is an error, not a reason to look
    // at the store instead.)
    oxinfer::server::tls_client::Target::parse_spec(server)
        .is_ok_and(|t| t.loopback() && t.scheme != oxinfer::server::tls_client::Scheme::Https)
}

pub fn run(args: &[String]) -> Result<()> {
    let mut server = "127.0.0.1:8080".to_string();
    let (mut key, mut key_given) = (std::env::var("OXINFER_API_KEY").ok().filter(|k| !k.is_empty()), false);
    let (mut name, mut role, mut as_json) = (None, "user".to_string(), false);
    let (mut local, mut dir) = (false, None);
    let mut words: Vec<&str> = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "-h" | "--help" => {
                eprintln!("{USAGE}");
                std::process::exit(2);
            }
            "--server" => server = val()?,
            "--api-key" => (key, key_given) = (Some(val()?), true),
            "--name" => name = Some(val()?),
            "--role" => role = val()?,
            "--local" => local = true,
            "--keys-dir" => (dir, local) = (Some(std::path::PathBuf::from(val()?)), true),
            "--json" => as_json = true,
            w if !w.starts_with('-') => words.push(w),
            _ => bail!("unknown option {a} (oxinfer keys --help)"),
        }
    }
    let role = keys::Role::parse(&role).with_context(|| format!("--role {role}: expected user or admin"))?;
    let dir = dir.unwrap_or_else(keys::default_dir);
    // The server is asked first, unless the store itself was asked for. When it cannot do the
    // thing (it is not running, it refuses changes, it wants a key that was not given), the
    // store on this machine is acted on instead: but not for a server named with --server
    // (which may be another machine's, with another store) or a key given with --api-key
    // (which was meant to work).
    let ask = |method: &str, path: &str, body: Option<Value>| -> Result<std::result::Result<Value, Direct>> {
        if local {
            return Ok(Err(Direct::Asked));
        }
        let fall = on_this_machine(&server) && !key_given;
        let (status, v) = match cluster::control(&server, key.as_deref(), method, path, body.as_ref()) {
            Ok(r) => r,
            Err(_) if fall => return Ok(Err(Direct::NoServer)),
            Err(e) => return Err(e.context("(oxinfer keys --local acts on this machine's store without a server)")),
        };
        let code = v.pointer("/error/code").and_then(Value::as_str);
        match (status, code) {
            (200, _) => Ok(Ok(v)),
            (403, Some("read_only")) if fall => Ok(Err(Direct::ReadOnly)),
            (401, _) if fall => Ok(Err(Direct::NeedsKey)),
            _ => {
                let msg = v.pointer("/error/message").and_then(Value::as_str).unwrap_or("no message");
                let hint = match (status, code) {
                    (401, _) => {
                        " (an admin key is needed: --api-key KEY or $OXINFER_API_KEY; on the server's own machine, oxinfer keys --local acts on its store without one)"
                    }
                    (403, Some("read_only")) => {
                        " (this server listens on a non-loopback address and has no key yet: on its own machine, oxinfer keys add --local makes the first one)"
                    }
                    _ => "",
                };
                bail!("the server at {server} answered {status}: {msg}{hint}")
            }
        }
    };
    // Which way it went, on standard error.
    let say = |why: &Direct| {
        let store = dir.join("keys.json");
        let why = match why {
            Direct::Asked => "as asked".to_string(),
            Direct::NoServer => format!("no server answers at {server}"),
            Direct::ReadOnly => {
                format!("the server at {server} refuses changes over HTTP: it listens on a non-loopback address and has no key yet")
            }
            Direct::NeedsKey => format!("the server at {server} wants an admin key, and none was given"),
        };
        eprintln!("[the store {} on this machine, directly ({why})]", store.display());
    };
    match words.as_slice() {
        ["list"] | [] => {
            let v = match ask("GET", "/v1/keys", None)? {
                Ok(v) => v,
                Err(why) => {
                    say(&why);
                    keys::local_list(&dir)?
                }
            };
            if as_json {
                println!("{v}");
            } else {
                print_list(&v);
            }
        }
        ["add"] => {
            let (v, direct) = match ask("POST", "/v1/keys", Some(json!({"name": name, "role": role.as_str()})))? {
                Ok(v) => (v, None),
                Err(why) => {
                    say(&why);
                    (keys::local_add(&dir, name.as_deref(), role)?, Some(why))
                }
            };
            let key = v["key"].as_str().context("no key was made")?;
            eprintln!(
                "{} key {} ({}). It is shown this once: only its SHA-256 is stored.",
                v["role"].as_str().unwrap_or("-"),
                v["name"].as_str().unwrap_or("-"),
                v["id"].as_str().unwrap_or("-")
            );
            // The key alone on standard output, so that it can be piped; the rest beside it.
            if as_json {
                println!("{v}");
            } else {
                println!("{key}");
            }
            match &direct {
                None if v["first"] == true && v["loopback"] == true => eprintln!(
                    "\nThis is the server's first key. It listens on a loopback address, which stays open to this\n\
                     machine without a key, as before. Started on a non-loopback address with this store, or on a\n\
                     member of its cluster that listens on one, requests from the network now need a key."
                ),
                None if v["first"] == true => eprintln!(
                    "\nThis is the server's first key: from now on it takes no request from the network without a\n\
                     key. Before, anyone who could reach it could run inference on its models."
                ),
                None => {}
                Some(why) => {
                    // A server on this store takes the key in by itself: say whether it has.
                    let server_has = match why {
                        Direct::NoServer => None,
                        _ => taken_in(&server, &v),
                    };
                    match server_has {
                        Some(true) => eprintln!("The server at {server} has taken the key in, and tells its cluster."),
                        Some(false) => eprintln!(
                            "WARNING: the server at {server} has not taken the key in after 8 seconds. It reads the store it\n\
                             was started with (--keys-dir, default ~/.cache/oxinfer/keys) as the user it runs as: is it this one?"
                        ),
                        None => eprintln!("No server answers at {server}: one started on this store has the key from its start."),
                    }
                    if v["first"] == true {
                        match why {
                            Direct::ReadOnly | Direct::NeedsKey => eprintln!(
                                "\nThis is the store's first key: the server takes no request from the network without a key\n\
                                 from the moment it has taken this one in (5 seconds at most). Before, anyone who could\n\
                                 reach it could run inference on its models. So does every member of its cluster once\n\
                                 it has heard of the key."
                            ),
                            _ => eprintln!(
                                "\nThis is the store's first key: a server on this store that listens on a non-loopback address\n\
                                 takes no request from the network without a key, from the moment it has taken this one in\n\
                                 (5 seconds at most when it is running). A loopback listener stays open to this machine."
                            ),
                        }
                    }
                }
            }
        }
        ["revoke", which] => {
            let (v, direct) = match ask("POST", "/v1/keys/revoke", Some(json!({"key": which})))? {
                Ok(v) => (v, false),
                Err(why) => {
                    say(&why);
                    (keys::local_revoke(&dir, which)?, !matches!(why, Direct::NoServer))
                }
            };
            let (name, id) = (v["name"].as_str().unwrap_or("-"), v["id"].as_str().unwrap_or("-"));
            if as_json {
                println!("{v}");
            } else if v["already"] == true {
                println!("{name} ({id}) was revoked already");
            } else {
                println!("revoked {name} ({id})");
            }
            if direct && v["already"] != true {
                // A server looks at its store when it is shown a key it does not know (at most
                // once a second), and every five seconds besides: it is shown one, so that the
                // revocation does not wait for the five seconds.
                let asked = cluster::control(&server, Some("oxk-look-at-the-store"), "GET", "/v1/models", None).is_ok();
                if asked {
                    eprintln!(
                        "The server at {server} was asked to look at its store: it refuses the key from now on (within 5 seconds\n\
                         at the latest, if it had just looked), and tells its cluster."
                    );
                } else {
                    eprintln!("A server running on this store refuses the key within 5 seconds, and then tells its cluster.");
                }
            }
        }
        _ => bail!("{USAGE}"),
    }
    Ok(())
}
