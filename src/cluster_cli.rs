//! `oxinfer cluster`: the cluster of a running server (docs/cluster.md), through its
//! `/v1/cluster` endpoints; `secret` reads this machine's state directory.

use anyhow::{Context, Result, bail};
use oxinfer::server::cluster;
use serde_json::{Value, json};

pub const USAGE: &str = "usage: oxinfer cluster COMMAND [options]\n\
\n\
The cluster of the oxinfer server running on this machine (oxinfer serve / web): servers told of\n\
one another once, which then share their models, route requests to the member that should run\n\
them and split a model too large for one machine. See docs/cluster.md.\n\
\n\
commands:\n\
\x20 status               the members, their state, versions, memory, models and links\n\
\x20 secret               print this machine's cluster secret, to give to a machine that joins\n\
\x20                      (read from the state directory; asks the server when there is none yet)\n\
\x20 join HOST:PORT       join the cluster of the member at HOST:PORT (its HTTP or cluster port);\n\
\x20                      the cluster's secret comes from --secret, --secret-file,\n\
\x20                      $OXINFER_CLUSTER_SECRET, or a line on standard input\n\
\x20 connect HOST:PORT    have the server dial one more member of the cluster it is in, at\n\
\x20                      HOST:PORT (its HTTP or cluster port), with the secret the server holds:\n\
\x20                      for a member the others do not lead to (another network)\n\
\x20 leave                leave the cluster (this machine takes a new secret of its own)\n\
\x20 enable               open the cluster port of a server started without --cluster\n\
\x20                      (an error while another running server is the member of its state\n\
\x20                      directory, as for join and secret: one member per directory)\n\
\x20 forget ID            drop a member that is gone for good from the map (its node id)\n\
\x20 route MODEL          preview the order for a fresh request for a listed ID, including\n\
\x20                      available sessions, queues and estimated finish times\n\
\x20 place MODEL          where MODEL (an id of the cluster's list, a repo id or a path) would be\n\
\x20                      loaded now, and why: every placement with the speed and the time to be\n\
\x20                      ready that are expected of it, best first (--request: where a request\n\
\x20                      for it would go, which weighs a download more)\n\
\n\
options:\n\
\x20 --server [https://]HOST:PORT[,fingerprint=SHA256]  the server's address (default\n\
\x20                      127.0.0.1:8080). Plain HTTP to this machine and its local networks,\n\
\x20                      HTTPS to any other: a certificate no public authority vouches for\n\
\x20                      must be the one pinned with fingerprint= (what the server printed at\n\
\x20                      start), else it is trusted on first use and remembered\n\
\x20 --api-key KEY        its API key (default $OXINFER_API_KEY)\n\
\x20 --secret SECRET      the secret of the cluster to join (visible to other users in the\n\
\x20                      process list: prefer --secret-file or standard input)\n\
\x20 --secret-file FILE   read it from a file\n\
\x20 --cluster-dir DIR    the state directory (default ~/.cache/oxinfer/cluster)\n\
\x20 --request            place: rank for a request instead of a load by hand\n\
\x20 --json               print the server's answer as JSON";

fn gb(v: &Value) -> String {
    v.as_u64().map_or("-".into(), |b| format!("{:.1}", b as f64 / 1e9))
}

/// A number of seconds as a duration to read: `12 s`, `5 min`, `1 h 5 min`, `3 d 2 h`.
fn ago(secs: u64) -> String {
    match secs {
        s if s < 120 => format!("{s} s"),
        s if s < 7200 => format!("{} min", s / 60),
        s if s < 172_800 => format!("{} h {} min", s / 3600, s % 3600 / 60),
        s => format!("{} d {} h", s / 86_400, s % 86_400 / 3600),
    }
}

fn print_status(v: &Value) {
    let c = &v["cluster"];
    if c["enabled"] != true {
        match c["in_use"].as_str() {
            // (Its state directory names a cluster, whose member is another server.)
            Some(why) => println!("this server takes no part in a cluster: {why}"),
            None => println!("this server takes no part in a cluster (start it with --cluster, or: oxinfer cluster enable)"),
        }
        return;
    }
    println!(
        "cluster port {}, node {}",
        c["listen"].as_str().unwrap_or("-"),
        c["id"].as_str().unwrap_or("-")
    );
    for m in c["members"].as_array().into_iter().flatten() {
        let s = |k: &str| m[k].as_str().unwrap_or("-").to_string();
        println!(
            "\n{}{}  {}  oxinfer {}  {}{}",
            s("name"),
            if m["self"] == true { " (this machine)" } else { "" },
            s("state"),
            s("version"),
            m["device"]["backend"].as_str().unwrap_or("-"),
            m["device"]["name"].as_str().map(|n| format!(" ({n})")).unwrap_or_default(),
        );
        println!(
            "  memory {} GB of {} GB available, {} GB free for models; {} requests, {} tok/s (observed peak {})",
            gb(&m["memory"]["available"]),
            gb(&m["memory"]["total"]),
            gb(&m["memory"]["free"]),
            m["load"]["requests"].as_u64().unwrap_or(0),
            m["load"]["tokens_per_sec"].as_f64().unwrap_or(0.0),
            m["load"]["peak_tokens_per_sec"].as_f64().unwrap_or(0.0),
        );
        if let Some(e) = m["error"].as_str() {
            println!("  {e}");
        }
        // A member that does not answer: when its state was last heard.
        if m["self"] != true && !matches!(m["state"].as_str(), Some("up" | "draining" | "upgrading")) {
            match m["seen_secs"].as_u64() {
                Some(s) => println!("  last heard {} ago", ago(s)),
                None => println!("  never heard since this server started"),
            }
        }
        if let Some(n) = m["upgrade"]["note"].as_str() {
            println!("  {n}");
        }
        if let Some(n) = m["reverse"]["kept"].as_u64().filter(|n| *n > 0) {
            println!("  it cannot dial this machine: {n} reverse links are kept open to it");
        }
        for x in m["models"].as_array().into_iter().flatten() {
            let split = x["split"]["worker_name"]
                .as_str()
                .map(|w| format!(", split with {w}"))
                .unwrap_or_default();
            println!("  model {} ({} GB{split})", x["id"].as_str().unwrap_or("-"), gb(&x["memory"]));
        }
        for x in m["tails"].as_array().into_iter().flatten() {
            println!("  last layers of {} ({} GB)", x["model"].as_str().unwrap_or("-"), gb(&x["bytes"]));
        }
        for l in m["links"].as_array().into_iter().flatten() {
            let n = |k: &str, unit: &str, div: f64| l[k].as_f64().map(|x| format!("{:.1} {unit}", x / div));
            let mut parts: Vec<String> = Vec::new();
            // (What was measured while it answered says nothing of an address that does not.)
            if l["ok"] != false {
                parts.extend(l["rtt_us"].as_u64().map(|us| {
                    if us < 1000 {
                        format!("{us} us")
                    } else {
                        format!("{:.1} ms", us as f64 / 1e3)
                    }
                }));
                parts.extend(n("bytes_per_sec", "MB/s", 1e6));
                parts.extend(l["mtu"].as_u64().map(|x| format!("MTU {x}")));
                parts.extend(l["link_mbps"].as_u64().map(|x| format!("{x} Mb/s link")));
                parts.extend(l["iface"].as_str().map(str::to_string));
            }
            parts.extend(l["error"].as_str().map(str::to_string));
            // An address that does not answer: since when (a server of an older release does
            // not say).
            if l["ok"] == false && l.get("tried_secs").is_some() {
                parts.push(match l["ok_secs"].as_u64() {
                    Some(s) => format!("last answered {} ago", ago(s)),
                    None => "never answered since this server started".into(),
                });
            }
            println!(
                "  {} {}  {}",
                if l["preferred"] == true { "*" } else { " " },
                if l["reverse"] == true {
                    "reverse link (it connects to this machine)"
                } else {
                    l["addr"].as_str().unwrap_or("-")
                },
                if l["ok"] == false && parts.is_empty() {
                    "unreachable".into()
                } else if l["ok"] == false {
                    format!("unreachable: {}", parts.join(", "))
                } else {
                    parts.join(", ")
                }
            );
        }
    }
    for x in c["seeds"].as_array().into_iter().flatten() {
        println!(
            "\nlooking for {} at {}{}",
            match x["id"].as_str() {
                // (One known before this server's last start: `oxinfer cluster forget ID` stops it.)
                Some(id) => format!("member {id} of before the last start"),
                None => "a member".to_string(),
            },
            x["addr"].as_str().unwrap_or("-"),
            x["error"].as_str().map(|e| format!(": {e}")).unwrap_or_default()
        );
    }
    let t = &c["totals"];
    println!(
        "\n{} members ({} up{}), {} GB of {} GB memory available, {} requests, {} tok/s (observed peak {})",
        t["members"]["total"],
        t["members"]["up"],
        match t["members"]["unreachable"].as_u64() {
            Some(n) if n > 0 => format!(", {n} unreachable"),
            _ => String::new(),
        },
        gb(&t["memory"]["available"]),
        gb(&t["memory"]["total"]),
        t["requests"],
        t["tokens_per_sec"],
        t["peak_tokens_per_sec"]
    );
}

/// A snapshot for a fresh request. Session counts are distinct from decode speed.
fn print_route(model: &str, r: &Value) {
    let rows = r["candidates"].as_array().map_or(&[][..], Vec::as_slice);
    if rows.is_empty() {
        println!("{model} has no available listing. Use oxinfer cluster place to check placement.");
        return;
    }
    println!(
        "{model} · fresh request · {} output tokens · no session reserved",
        r["horizon_tokens"]
    );
    for (i, row) in rows.iter().enumerate() {
        let name = row["name"].as_str().unwrap_or("?");
        let state = row["state"].as_str().unwrap_or("?");
        let mut info = vec![format!(
            "{state}, {}/{} sessions free, {} requests",
            row["available"], row["parallel"], row["requests"]
        )];
        if let Some(t) = row["finish_seconds"].as_f64() {
            info.push(format!("estimated finish in {t:.1}s"));
        }
        if let Some(v) = row["tokens_per_sec"].as_f64() {
            let basis = row["basis"].as_str().unwrap_or("estimated");
            let device = row["device"].as_str().unwrap_or("?");
            info.push(format!("{v:.1} tok/s ({basis}, {device})"));
        }
        for (key, label) in [
            ("local", "local"),
            ("draining", "draining"),
            ("suspect", "recent stall"),
            ("never", "over memory budget"),
        ] {
            if row[key] == true {
                info.push(label.to_string());
            }
        }
        println!("  {}. {name} · {}", i + 1, info.join(" · "));
    }
}

/// `oxinfer cluster place`: the placements of a model, best first, with what is expected of
/// each (`placement` of `POST /v1/cluster/models/place`).
fn print_place(model: &str, p: &Value) {
    let gbs = |v: &Value| v.as_u64().map_or("?".to_string(), |b| format!("{:.1} GB", b as f64 / 1e9));
    // (The bytes a token reads are what a language model's speed is estimated from.)
    let per_token = match p["compute"].as_bool() {
        Some(true) => String::new(),
        _ => format!(
            ", {} read per token ({})",
            gbs(&p["token_bytes"]),
            if p["token_bytes_known"] == true {
                "measured on this checkpoint"
            } else {
                "guessed from its size"
            }
        ),
    };
    println!(
        "{model}: {} in memory{per_token}; class {}, bound by {}",
        gbs(&p["need"]),
        p["class"].as_str().unwrap_or("-"),
        p["bound"].as_str().unwrap_or("-")
    );
    println!("-> {}", p["line"].as_str().unwrap_or("-"));
    for (i, o) in p["options"].as_array().into_iter().flatten().enumerate() {
        let names: Vec<&str> = o["members"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|m| m["name"].as_str())
            .collect();
        let speed = match (o["tokens_per_sec"].as_f64(), o["relative_speed"].as_f64()) {
            (Some(t), _) => format!("{t:.1} tok/s"),
            (_, Some(r)) => format!("{r:.1}x a reference CPU"),
            _ => "-".into(),
        };
        let mut parts = vec![
            format!(
                "{speed} on {} ({})",
                match o["device"].as_str() {
                    Some("cpu") => "its CPU".to_string(),
                    Some("mixed") => "a CPU and a GPU".to_string(),
                    Some(g) => format!("its GPU, {g}"),
                    None => "-".to_string(),
                },
                o["basis"].as_str().unwrap_or("-")
            ),
            format!("ready in {:.0} s", o["ready_secs"].as_f64().unwrap_or(0.0)),
        ];
        if o["split"] == true {
            parts.push(format!(
                "{:.0}% on {}",
                o["share"].as_f64().unwrap_or(0.0) * 100.0,
                names.first().unwrap_or(&"-")
            ));
        }
        if let Some(l) = o["link"].as_object() {
            parts.push(format!(
                "link {} us, {:.0} MB/s, {} ms a token{}{}",
                l["rtt_us"],
                l["bytes_per_sec"].as_f64().unwrap_or(0.0) / 1e6,
                l["per_token_ms"],
                if l["reverse"] == true { ", reverse" } else { "" },
                if l["measured"] == true { "" } else { ", not measured by the pair" }
            ));
        }
        if let Some(b) = o["fetch_bytes"].as_u64().filter(|b| *b > 0) {
            parts.push(format!("{:.1} GB to download", b as f64 / 1e9));
        }
        if let Some(b) = o["evict_bytes"].as_u64().filter(|b| *b > 0) {
            parts.push(format!("{:.1} GB of idle models to unload", b as f64 / 1e9));
        }
        if let Some(c) = o["cost_secs"].as_f64() {
            parts.push(format!("cost {c:.0} s"));
        }
        println!(
            "{:>2}. {}{}: {}",
            i + 1,
            names.join(" + "),
            if o["by_hand"] == true { " (by hand)" } else { "" },
            parts.join("; ")
        );
        println!("    {}", o["why"].as_str().unwrap_or("-"));
    }
}

pub fn run(args: &[String]) -> Result<()> {
    let (mut server, mut key) = (
        "127.0.0.1:8080".to_string(),
        std::env::var("OXINFER_API_KEY").ok().filter(|k| !k.is_empty()),
    );
    let (mut secret, mut dir, mut as_json) = (std::env::var("OXINFER_CLUSTER_SECRET").ok().filter(|k| !k.is_empty()), None, false);
    let mut for_request = false;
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
            "--secret" => secret = Some(val()?),
            "--secret-file" => {
                let f = val()?;
                secret = Some(std::fs::read_to_string(&f).with_context(|| format!("--secret-file {f}"))?);
            }
            "--cluster-dir" => dir = Some(std::path::PathBuf::from(val()?)),
            "--json" => as_json = true,
            "--request" => for_request = true,
            w if !w.starts_with('-') => words.push(w),
            _ => bail!("unknown option {a} (oxinfer cluster --help)"),
        }
    }
    let call = |method: &str, path: &str, body: Option<Value>| -> Result<Value> {
        let (status, v) = cluster::control(&server, key.as_deref(), method, path, body.as_ref())?;
        if status != 200 {
            // (From its own machine a server needs no key, unless started with --no-local-admin,
            // which its message then says; from elsewhere, an admin key.)
            let hint = match (status, v.pointer("/error/code").and_then(Value::as_str)) {
                (401, _) | (403, Some("read_only" | "forbidden_for_user_key")) => {
                    " (an admin key is needed: --api-key KEY or $OXINFER_API_KEY)"
                }
                _ => "",
            };
            bail!(
                "the server at {server} answered {status}: {}{hint}",
                v.pointer("/error/message").and_then(Value::as_str).unwrap_or("no message")
            );
        }
        Ok(v)
    };
    let done = |v: &Value, text: &str| {
        if as_json {
            println!("{v}");
        } else {
            println!("{text}");
        }
    };
    match words.as_slice() {
        ["status"] | [] => {
            let v = call("GET", "/v1/cluster", None)?;
            if as_json {
                println!("{v}");
            } else {
                print_status(&v);
            }
        }
        ["secret"] => match cluster::stored_secret(dir.as_deref())? {
            Some(s) => println!("{}", s.to_text()),
            None => {
                let v = call("POST", "/v1/cluster/secret", Some(json!({})))?;
                println!("{}", v["secret"].as_str().context("the server gave no secret")?);
            }
        },
        ["join", addr] => {
            let secret = match secret {
                Some(s) => s,
                None => {
                    let mut line = String::new();
                    std::io::stdin().read_line(&mut line)?;
                    line
                }
            };
            let secret = secret.trim();
            if secret.is_empty() {
                bail!("join: the cluster's secret is needed (--secret-file FILE, $OXINFER_CLUSTER_SECRET, or on standard input)");
            }
            let v = call("POST", "/v1/cluster/join", Some(json!({"addr": addr, "secret": secret})))?;
            done(&v, &format!("joined the cluster of {}", v["joined"].as_str().unwrap_or(addr)));
        }
        ["connect", addr] => {
            let v = call("POST", "/v1/cluster/connect", Some(json!({"addr": addr})))?;
            let m = &v["member"];
            let id = m["id"].as_str().unwrap_or("-");
            let short = &id[..id.len().min(8)];
            done(
                &v,
                &format!(
                    "connected to {} (node {short}) at {}",
                    m["name"].as_str().unwrap_or(short),
                    v["connected"].as_str().unwrap_or(addr)
                ),
            );
        }
        ["leave"] => {
            let v = call("POST", "/v1/cluster/leave", Some(json!({})))?;
            done(&v, "left the cluster; this machine has a new secret of its own");
        }
        ["enable"] => {
            let v = call("POST", "/v1/cluster/enable", Some(json!({})))?;
            done(&v, "the cluster port is open");
        }
        ["route", model] => {
            let v = call("POST", "/v1/cluster/models/route", Some(json!({"model":model})))?;
            if as_json {
                println!("{v}");
            } else {
                print_route(model, &v);
            }
        }
        ["place", model] => {
            // A model of the cluster's list is asked about as it is listed there (its source
            // and options); anything else as a load of that spec.
            let list = call("GET", "/v1/cluster/models", None)?;
            let row = list["models"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|m| m["id"].as_str() == Some(*model) || m["source"].as_str() == Some(*model));
            let mut body = match row {
                Some(m) => {
                    let options: serde_json::Map<String, Value> = m["options"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|o| o.as_str()?.split_once('='))
                        .map(|(k, v)| (k.to_string(), json!(v)))
                        .collect();
                    json!({"model": m["source"], "id": m["id"], "options": options})
                }
                None => json!({"model": model}),
            };
            if for_request {
                body["purpose"] = json!("request");
            }
            let v = call("POST", "/v1/cluster/models/place", Some(body))?;
            if as_json {
                println!("{}", v["placement"]);
            } else {
                print_place(model, &v["placement"]);
            }
        }
        ["forget", id] => {
            let v = call("POST", "/v1/cluster/forget", Some(json!({"id": id})))?;
            done(&v, if v["forgotten"] == true { "forgotten" } else { "no such member" });
        }
        _ => bail!("{USAGE}"),
    }
    Ok(())
}
