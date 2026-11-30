//! `oxinfer keys`: the API keys of a running server (docs/server.md, "API keys"), through its
//! `/v1/keys` endpoints.

use anyhow::{Context, Result, bail};
use oxinfer::server::cluster;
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
\x20 --server HOST:PORT   the server's HTTP address (default 127.0.0.1:8080; plain HTTP)\n\
\x20 --api-key KEY        an admin key of it: its --api-key or a stored admin key (default\n\
\x20                      $OXINFER_API_KEY). Not needed on a loopback listener without --api-key\n\
\x20 --json               print the server's answer as JSON\n\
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

pub fn run(args: &[String]) -> Result<()> {
    let (mut server, mut key) = (
        "127.0.0.1:8080".to_string(),
        std::env::var("OXINFER_API_KEY").ok().filter(|k| !k.is_empty()),
    );
    let (mut name, mut role, mut as_json) = (None, "user".to_string(), false);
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
            "--api-key" => key = Some(val()?),
            "--name" => name = Some(val()?),
            "--role" => role = val()?,
            "--json" => as_json = true,
            w if !w.starts_with('-') => words.push(w),
            _ => bail!("unknown option {a} (oxinfer keys --help)"),
        }
    }
    if !matches!(role.as_str(), "user" | "admin") {
        bail!("--role {role}: expected user or admin");
    }
    let call = |method: &str, path: &str, body: Option<Value>| -> Result<Value> {
        let (status, v) = cluster::control(&server, key.as_deref(), method, path, body.as_ref())?;
        if status != 200 {
            let msg = v.pointer("/error/message").and_then(Value::as_str).unwrap_or("no message");
            let hint = match status {
                401 => " (an admin key is needed: --api-key KEY or $OXINFER_API_KEY)",
                403 if v.pointer("/error/code").and_then(Value::as_str) == Some("read_only") => {
                    " (this server listens on a non-loopback address and has no key yet: restart it with --api-key KEY, which is an admin key, then make the keys)"
                }
                _ => "",
            };
            bail!("the server at {server} answered {status}: {msg}{hint}");
        }
        Ok(v)
    };
    match words.as_slice() {
        ["list"] | [] => {
            let v = call("GET", "/v1/keys", None)?;
            if as_json {
                println!("{v}");
            } else {
                print_list(&v);
            }
        }
        ["add"] => {
            let v = call("POST", "/v1/keys", Some(json!({"name": name, "role": role})))?;
            if as_json {
                println!("{v}");
                return Ok(());
            }
            let key = v["key"].as_str().context("the server gave no key")?;
            // The key alone on standard output, so that it can be piped; the rest beside it.
            eprintln!(
                "{} key {} ({}). It is shown this once: only its SHA-256 is stored.",
                v["role"].as_str().unwrap_or(&role),
                v["name"].as_str().unwrap_or("-"),
                v["id"].as_str().unwrap_or("-")
            );
            println!("{key}");
            if v["first"] == true {
                if v["loopback"] == true {
                    eprintln!(
                        "\nThis is the server's first key. It listens on a loopback address, which stays open to this\n\
                         machine without a key, as before. Started on a non-loopback address with this store, or on a\n\
                         member of its cluster that listens on one, requests from the network now need a key."
                    );
                } else {
                    eprintln!(
                        "\nThis is the server's first key: from now on it takes no request from the network without a\n\
                         key. Before, anyone who could reach it could run inference on its models."
                    );
                }
            }
        }
        ["revoke", which] => {
            let v = call("POST", "/v1/keys/revoke", Some(json!({"key": which})))?;
            if as_json {
                println!("{v}");
            } else if v["already"] == true {
                println!(
                    "{} ({}) was revoked already",
                    v["name"].as_str().unwrap_or("-"),
                    v["id"].as_str().unwrap_or("-")
                );
            } else {
                println!(
                    "revoked {} ({})",
                    v["name"].as_str().unwrap_or("-"),
                    v["id"].as_str().unwrap_or("-")
                );
            }
        }
        _ => bail!("{USAGE}"),
    }
    Ok(())
}
