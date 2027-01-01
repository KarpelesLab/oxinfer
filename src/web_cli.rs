//! `oxinfer serve` and `oxinfer web`: one server. The browser GUI with this machine as its
//! backend ([`oxinfer::server::web`]), its management API, and the OpenAI- and
//! Anthropic-compatible APIs on the same port. `web` also opens the GUI in the browser.

use anyhow::{Result, bail};
use oxinfer::server::{Api, ServerOptions, http};

pub const USAGE: &str = "usage: oxinfer serve|web [--host ADDR] [--port N] [--model [ID=]SOURCE[,KEY=VALUE...]]... [options]\n\
\n\
One server for both: the web GUI (chat, images, speech to text, text to speech, voice chat,\n\
video, embeddings; the model catalog, downloads with progress, the model cache) at\n\
http://HOST:PORT/, the OpenAI-compatible API at /v1 (/v1/models, /v1/chat/completions,\n\
/v1/completions, /v1/embeddings, /v1/images/*, /v1/audio/*, /v1/videos) and Anthropic's\n\
/v1/messages. `oxinfer web` also opens the GUI in the browser; `oxinfer serve` does not\n\
(--open / --no-open change that). Models picked in the GUI join the API's model list.\n\
\n\
Requests may also name models not listed: a repo id (org/name, org/name:QUANT) or a preset of the\n\
catalog is fetched when it is not in the cache (if it fits on the disk and in --memory-gb), loaded\n\
and run, within the request (--no-auto-models: listed models only). Loaded models are unloaded\n\
after --idle-unload minutes unused, when another load needs their memory (RAM or GPU), and while\n\
the system runs short of memory.\n\
\n\
--model SOURCE lists a model from the start: SOURCE is a local directory or file, a repo id\n\
(org/name, fetched on first use) or org/name:QUANT (a GGUF file of the repo); ID is the name\n\
clients use (default: SOURCE). Model options: the engine's (quant, device, mmap, stream,\n\
mmproj, draft, mtp, lookup, lora, prompt_cache, max_context, ...) or the loader's for other\n\
kinds, and kind=chat|embedding|image|transcription|speech, system=TEXT, think=1, max_tokens=N,\n\
temperature=F, top_p=F, top_k=N, repetition_penalty=F, prompt_name=NAME, memory_gb=F.\n\
\n\
options:\n\
\x20 --host ADDR           address to listen on (default 127.0.0.1)\n\
\x20 --port N              port (default 8080, or the next free one; 0 picks one)\n\
\x20 --listen ADDR:PORT[,public=N]  both at once; repeatable, each listener serving the\n\
\x20                       same (public=N: this listener is what answers on port N of the\n\
\x20                       machine's public address, as behind a port forward)\n\
\x20 --open, --no-open     open the GUI in the browser or not (default: web opens it, serve not)\n\
\x20 --model [ID=]SOURCE   a model listed (and loadable) from the start; repeatable\n\
\x20 --config FILE         JSON options: {\"listen\": ..., \"models\": [\"ID=SOURCE,...\" or\n\
\x20                       {\"id\": ..., \"model\": ..., \"options\": {...}}], \"api_key\": ..., ...}\n\
\x20 --api-key KEY         require Authorization: Bearer KEY for the APIs and the GUI (default:\n\
\x20                       $OXINFER_API_KEY if set). Without one on a non-loopback address the\n\
\x20                       GUI's management API is read-only (no downloads, deletions or loads)\n\
\x20 --keys-dir DIR        where the keys made with `oxinfer keys add` are stored (admin keys, and\n\
\x20                       user keys for inference on downloaded models only; default\n\
\x20                       ~/.cache/oxinfer/keys, none: in memory only). From the first stored\n\
\x20                       key on, a non-loopback address takes no request without a key\n\
\x20 --cors ORIGIN         send CORS headers allowing ORIGIN (* for any)\n\
\x20 --max-body-mb N       largest request body (default 64; a larger one is answered 413, and\n\
\x20                       the connection is closed unread beyond 32 MB more)\n\
\x20 --preload             load every listed model at start (default: on first use)\n\
\x20 --download            fetch every listed model at start\n\
\x20 --memory-gb N         memory for loaded models together; least recently used ones are\n\
\x20                       unloaded to make room (default 80% of RAM)\n\
\x20 --idle-unload MIN     unload models unused for MIN minutes (default 30; 0: never)\n\
\x20 --idle-shutdown MIN   exit after MIN minutes with no model loaded and nothing running or\n\
\x20                       downloading, since the start or the last model's unload (default: never)\n\
\x20 --no-auto-models      only the listed models (and those loaded in the GUI) can be requested\n\
\x20 --cache-dir DIR       where repo ids are fetched to\n\
\x20 --prompt-cache DIR    keep chat models' session snapshots in DIR (auto:\n\
\x20                       ~/.cache/oxinfer/prompt-cache) across requests and restarts\n\
\x20                       (default auto for serve and web, none turns it off)\n\
\x20 --skycua-port PORT    propose actions via the SkyCUA service on 127.0.0.1 (off by default)\n\
\x20 --joi-port PORT       serve Joi C1-Avatar Turbo via Tencent's existing service on 127.0.0.1 (off by default)\n\
\x20 --fermion-port PORT   serve Neutrino-2 via an already running Fermion server on 127.0.0.1 (off by default)\n\
\x20 --response-store-mb N keep up to N MiB of explicitly stored Responses API history in RAM (default 0)\n\
\x20 --prompt-cache-gb F   size cap of the prompt cache (default 20; least recently used go)\n\
\x20 --learn-dir DIR       where the profiles of chat models live (MODEL@PROFILE: logged\n\
\x20                       episodes, outcomes, the profile's adapter; docs/learning.md);\n\
\x20                       default ~/.cache/oxinfer/learn, none: off\n\
\x20 --opencode-context N  the most context written to opencode's configuration for a model\n\
\x20                       without max_context (default none: its trained context)\n\
\x20 --threads N           CPU threads (default: all cores)\n\
\x20 --parallel N          conversations each chat model runs at once, each with its own caches\n\
\x20                       (default 4; prompts interleaved with the others' decoding, decode\n\
\x20                       steps batched; 1: one request at a time). Per model: parallel=N\n\
\x20 --session-cache-gb F  memory the sessions' caches may hold together (default auto: a quarter\n\
\x20                       of RAM; none: no limit); beyond it the least recently used idle\n\
\x20                       sessions let go of theirs (stored in the prompt cache first, if set)\n\
\x20 --plan-room-wait S    seconds a request waits for room on a GPU for its model's decode plan\n\
\x20                       before decoding on the host (default 120; 15 at most while no other\n\
\x20                       request runs, the room being another process's; 0: no wait)\n\
\x20 --place-rotate N      Inkling-2 on a discrete card: a reply gives its place there to the\n\
\x20                       request that has waited longest for one after N tokens, and waits for\n\
\x20                       its next turn (default 0: a place is held to the end of the reply)\n\
\x20 --no-remote-media     do not fetch http(s) image / audio / video URLs (data: URLs only)\n\
\x20 --local-media         also accept local paths and file:// URLs as media (trusted clients only)\n\
\x20 --tls-cert FILE --tls-key FILE  HTTPS with this certificate chain and key (PEM).\n\
\x20                       Every listener takes HTTPS and plain HTTP on the same port; without\n\
\x20                       these the certificate is a self-signed one, made on first use and\n\
\x20                       kept (its SHA-256 fingerprint is printed at start)\n\
\x20 --tls-dir DIR         where that certificate and its key are kept (default\n\
\x20                       ~/.cache/oxinfer/tls; none: in memory, a new one at each start)\n\
\x20 --no-tls              plain HTTP only\n\
\x20 --fhe                 experimental, in builds with the fhe cargo feature only: serve the\n\
\x20                       /v1/fhe endpoints, inference over homomorphic encryption for the\n\
\x20                       `oxinfer fhe` client (docs/fhe.md; --fhe-dir DIR: where uploaded\n\
\x20                       evaluation keys are kept, default ~/.cache/oxinfer/fhe;\n\
\x20                       --fhe-insecure: also offer the insecure test parameter set)\n\
\x20 --no-local-admin      requests from this machine itself (a connection from 127.0.0.1)\n\
\x20                       need a key like any other. By default they are an admin's without\n\
\x20                       one, on any listener, with or without --api-key. For a server\n\
\x20                       behind a reverse proxy on the same machine, whose every client\n\
\x20                       comes from 127.0.0.1\n\
\x20 --allow-plain-http    serve plain HTTP to everyone (behind a reverse proxy that does the\n\
\x20                       TLS). By default a client that is not local (loopback, a private or\n\
\x20                       link-local network, this machine's own addresses) is redirected to\n\
\x20                       https:// on the same port, or refused when it is not a page load\n\
\x20 --tls-name NAME       the DNS name clients reach this server by (in the certificate)\n\
\x20 --public-ip ADDR      this machine's public address, when it cannot tell (behind a NAT)\n\
\x20 --no-acme             do not ask a certificate authority for a certificate. By default,\n\
\x20                       when a listener serves the machine's public port 443 or 80, one is\n\
\x20                       asked of Let's Encrypt for --tls-name, else for the g-dns.net name\n\
\x20                       of the public address (which agrees to its terms of service; the\n\
\x20                       server prints their address first), kept and renewed\n\
\x20 --acme-directory URL  another ACME authority (Let's Encrypt's staging one, to try:\n\
\x20                       https://acme-staging-v02.api.letsencrypt.org/directory)\n\
\x20 --workers N           connections served at once (default 32)\n\
\x20 --peer [https://]HOST:PORT[,key=KEY][,fingerprint=SHA256]  another oxinfer server\n\
\x20                       (HTTPS beyond the local network; fingerprint pins its certificate)\n\
\x20                       whose models are listed with this\n\
\x20                       one's and take requests through it (repeatable; KEY is that server's\n\
\x20                       --api-key, default this server's own); see docs/cluster.md\n\
\x20 --cluster             take part in a cluster: open the cluster port (the HTTP port plus\n\
\x20                       one, or --cluster-listen ADDR:PORT) for the members' encrypted,\n\
\x20                       mutually authenticated links; see docs/cluster.md and oxinfer cluster\n\
\x20 --no-cluster          take no part, and do not look at the state directory. Without\n\
\x20                       either flag a server is a member again when the state directory\n\
\x20                       says it was, unless another running server is that directory's\n\
\x20                       member: then it serves by itself, writes nothing there and says\n\
\x20                       so (with --cluster or --join it does not start). One member per\n\
\x20                       directory: a second one on a machine takes its own --cluster-dir\n\
\x20 --join HOST:PORT      join the cluster of the member at HOST:PORT (its HTTP or cluster\n\
\x20                       port), with --cluster-secret SECRET, --cluster-secret @FILE or\n\
\x20                       $OXINFER_CLUSTER_SECRET; given once: the membership is kept in\n\
\x20                       --cluster-dir DIR (default ~/.cache/oxinfer/cluster)\n\
\x20 --cluster-advertise HOST[:PORT]  another address the members can reach this one at\n\
\x20 --thinking-key KEY    key of the signatures of /v1/messages thinking blocks (default: random\n\
\x20                       per start; set it to keep them valid across restarts)\n\
\x20 --allow-sleep         macOS: let the machine sleep while the server runs (by default the\n\
\x20                       server holds a wake assertion with caffeinate(8) for as long as it\n\
\x20                       runs, so that an idle Mac stays reachable; no effect elsewhere)\n\
\x20 --no-update-check     do not ask GitHub for the latest release (asked at most once an\n\
\x20                       hour: the GUI tells when a newer oxinfer is out, and the server\n\
\x20                       installs it and restarts into it once idle); nothing is installed\n\
\x20 --no-auto-update      keep the check and the GUI's Update button, but install nothing\n\
\x20                       unasked\n\
\x20 --quiet               no request log";

const DEFAULT_PORT: u16 = 8080;

/// Opens `url` in the default browser (best effort).
fn open_browser(url: &str) {
    #[cfg(target_os = "macos")]
    let r = crate::hup::unblocked(std::process::Command::new("open").arg(url)).spawn();
    #[cfg(target_os = "windows")]
    let r = std::process::Command::new("cmd").args(["/C", "start", "", url]).spawn();
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let r = {
        let mut cmd = std::process::Command::new("xdg-open");
        // (Not with the server's SIGHUP blocked.)
        #[cfg(any(unix, target_os = "fullrust"))]
        crate::hup::unblocked(&mut cmd);
        cmd.arg(url).spawn()
    };
    if let Err(e) = r {
        eprintln!("[could not open a browser ({e}); open {url}]");
    }
}

/// The environment variable that holds the id of the process `caffeinate` was started for: a
/// process that replaced itself in place after an update (`exec`: the same id) inherits it, and
/// starts no second one.
#[cfg(any(target_os = "macos", test))]
const AWAKE_ENV: &str = "OXINFER_AWAKE_PID";

/// macOS: keeps the machine from sleeping while this process lives, by starting `program`
/// (`/usr/bin/caffeinate`) with `-i -s -w PID`: no idle sleep, no system sleep on AC power, until
/// the process PID is gone (so it ends by itself, also after a crash). False when it could not
/// be started: the server runs all the same. Call it before any thread is started (it sets a
/// variable of the environment).
#[cfg(any(target_os = "macos", test))]
fn keep_awake(program: &str) -> bool {
    let pid = std::process::id().to_string();
    if std::env::var(AWAKE_ENV).is_ok_and(|p| p == pid) {
        return true;
    }
    use std::process::{Command, Stdio};
    let mut cmd = Command::new(program);
    // (Not with the server's SIGHUP blocked.)
    #[cfg(any(unix, target_os = "fullrust"))]
    crate::hup::unblocked(&mut cmd);
    let child = cmd
        .args(["-i", "-s", "-w", &pid])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    match child {
        Ok(_) => {
            // SAFETY: nothing else runs yet (no thread reads the environment).
            unsafe { std::env::set_var(AWAKE_ENV, &pid) };
            eprintln!("[this machine is kept awake while the server runs ({program}; --allow-sleep: not)]");
            true
        }
        Err(e) => {
            eprintln!("[could not keep this machine awake ({program}: {e}): it may sleep when idle]");
            false
        }
    }
}

/// Runs the server with the arguments after `serve` or `web` (`command`); `open`: whether the
/// GUI opens in the browser unless `--open` / `--no-open` says otherwise.
pub fn run(args: &[String], command: &str, open: bool) -> Result<()> {
    // (Read first: once the file is replaced, its link says "(deleted)".)
    #[cfg(any(unix, target_os = "fullrust"))]
    let exe = crate::hup::exe_path();
    let mut o = ServerOptions::default();
    let (mut host, mut port, mut listens, mut open) = (None::<String>, None::<u16>, Vec::<String>::new(), open);
    let mut allow_sleep = false;
    super::server_cli::parse_options(&mut o, args, USAGE, command, &mut |flag, val| {
        match flag {
            "host" => host = Some(val()?),
            "port" | "p" => port = Some(val()?.parse().map_err(|_| anyhow::anyhow!("--port: expected a port number"))?),
            "listen" | "l" => listens.push(val()?),
            "no-open" | "no-browser" => open = false,
            "open" => open = true,
            "allow-sleep" => allow_sleep = true,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    if !listens.is_empty() && (host.is_some() || port.is_some()) {
        bail!("--listen and --host / --port: give one or the other");
    }
    // The first listener is the one the GUI is opened at; the others serve the same.
    let mut listen = listens.first().map(|l| oxinfer::server::ListenSpec::parse(l)).transpose()?;
    for more in listens.iter().skip(1) {
        o.set("listen_more", more)?;
    }
    // A Mac that sleeps when idle answers nobody (and leaves its cluster until it wakes).
    #[cfg(target_os = "macos")]
    if !allow_sleep {
        keep_awake("/usr/bin/caffeinate");
    }
    #[cfg(not(target_os = "macos"))]
    let _ = allow_sleep;
    // Restarted after an update from the GUI: the address it had, no new browser tab.
    let restarted = std::env::var(oxinfer::server::web::RESTART_ENV).ok().filter(|a| !a.is_empty());
    if let Some(a) = &restarted {
        // SAFETY: nothing else runs yet (no thread reads the environment).
        unsafe { std::env::remove_var(oxinfer::server::web::RESTART_ENV) };
        // (The address it had; what the first listener is to the Internet stays as given.)
        let public = listen.as_ref().and_then(|l| l.public);
        let mut spec = oxinfer::server::ListenSpec::parse(a)?;
        spec.public = public;
        (listen, host, port, open) = (Some(spec), None, None, false);
        // The previous process may not have let the port go yet (Windows: it exits after
        // starting this one).
        for _ in 0..100 {
            if std::net::TcpListener::bind(a.as_str()).is_ok() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        eprintln!("[restarted as oxinfer {}]", env!("CARGO_PKG_VERSION"));
    }
    o.set("web", "1")?;
    if !oxinfer::server::web::has_gui() {
        eprintln!("[this build has no web GUI files (src/server/webui); only the APIs are served]");
    }
    let plat = oxinfer::platform::detect();
    eprintln!("[platform: {}]", plat.summary());
    // The default port, or the next free one when it is taken (not when a port was asked for).
    let host = host.unwrap_or_else(|| "127.0.0.1".into());
    let candidates: Vec<String> = match (&listen, port) {
        (Some(l), _) => vec![l.addr.clone()],
        (None, Some(p)) => vec![join(&host, p)],
        (None, None) => (0..20).map(|i| join(&host, DEFAULT_PORT + i)).collect(),
    };
    let addr = candidates
        .iter()
        .find(|a| std::net::TcpListener::bind(a.as_str()).is_ok())
        .unwrap_or(&candidates[0]);
    o.set("listen", addr)?;
    o.listen_public = listen.as_ref().and_then(|l| l.public);
    let api = Api::new(o.clone())?;
    let running = http::start(api.clone())?;
    // The GUI may update this executable, then start the new one on the same address; so does
    // the server by itself, once idle, when a newer release is out (`--no-auto-update`: not).
    let addr = running.addr();
    oxinfer::server::web::allow_self_update(&api, Some(Box::new(move |exe| restart(exe, addr))));
    // SIGHUP: the same restart, into the executable on disk now (docs/web.md#updates).
    #[cfg(any(unix, target_os = "fullrust"))]
    match exe {
        Some(exe) => crate::hup::watch(&api, exe),
        None => eprintln!("[SIGHUP: this program's path is not known: it does not restart this server]"),
    }
    let url = running.url();
    let shown = match running.addr().ip() {
        ip if ip.is_unspecified() => url.replacen(&ip.to_string(), "localhost", 1).replace("[::]", "localhost"),
        _ => url.clone(),
    };
    if api.web_read_only() {
        eprintln!(
            "\n[WARNING: listening on {} without an API key: anyone who can reach this address can use the\n\
             loaded models through the GUI and /v1. Downloads, deletions and model loads are disabled for\n\
             {}; start with --api-key KEY (or OXINFER_API_KEY) to manage models remotely, and to\n\
             make keys for others (oxinfer keys add).]\n",
            running.addr(),
            if !api.options().local_admin {
                "everyone"
            } else {
                "everyone but this machine itself (requests from 127.0.0.1)"
            }
        );
    }
    // Each with its kind when its files tell it already: a speech model takes no chat requests.
    let models: Vec<String> = api
        .models()
        .into_iter()
        .map(|(id, kind, _)| match kind {
            Some(k) => format!("{id} ({})", k.as_str()),
            None => id,
        })
        .collect();
    if !models.is_empty() {
        eprintln!("[models: {}]", models.join(", "));
    }
    eprintln!("[GUI: {shown}/]");
    eprintln!(
        "[API: {shown}/v1 (OpenAI-compatible){}]",
        if api.key_needed() { ", Authorization: Bearer KEY" } else { "" }
    );
    if let Some(https) = running.https_url() {
        let https = https.replacen(&url["http://".len()..], &shown["http://".len()..], 1);
        // (Made now, so that its fingerprint can be compared from the start.)
        match running.tls().summary() {
            Ok(cert) => eprintln!(
                "[HTTPS: {https}/ on the same port ({cert}){}]",
                if o.allow_plain_http {
                    ""
                } else {
                    "; plain HTTP is for this machine and its local networks, other clients are sent to https://"
                }
            ),
            Err(e) => eprintln!("[HTTPS: no certificate ({e:#}): TLS connections are refused]"),
        }
        for a in running.addrs().iter().skip(1) {
            eprintln!("[also listening on {a} (HTTP and HTTPS)]");
        }
    }
    let stored = api.keys();
    let stored: Vec<&serde_json::Value> = stored["data"].as_array().into_iter().flatten().collect();
    if !stored.is_empty() {
        let active = stored.iter().filter(|k| k["revoked"].is_null()).count();
        eprintln!(
            "[API keys: {active} in use, {} revoked (oxinfer keys list){}]",
            stored.len() - active,
            match (api.key_needed(), o.api_key.is_some()) {
                (true, false) => ": requests from the network need one",
                (true, true) => ", besides --api-key",
                (false, _) => "; this loopback listener is open to this machine without one",
            }
        );
    }
    if open {
        // The key in the fragment (never sent to the server): the page keeps it and drops it
        // from the address.
        let target = match &o.api_key {
            Some(k) => format!("{shown}/#key={}", encode(k)),
            None => format!("{shown}/"),
        };
        open_browser(&target);
    }
    running.wait()
}

/// Runs `exe` (this program's path, where an update put the new binary) in place of this process,
/// with the same arguments, on `addr` ([`oxinfer::server::web::RESTART_ENV`]). Unix: `exec`, the
/// same process (its id, its terminal); the listening socket closes with the exec (sockets are
/// close-on-exec) and the new one binds again (`SO_REUSEADDR`). Elsewhere: starts the new
/// process and exits (it waits for the port). Returns only on failure.
fn restart(exe: &std::path::Path, addr: std::net::SocketAddr) -> Result<()> {
    let mut cmd = std::process::Command::new(exe);
    cmd.args(std::env::args_os().skip(1))
        .env(oxinfer::server::web::RESTART_ENV, addr.to_string());
    #[cfg(any(unix, target_os = "fullrust"))]
    {
        use std::os::unix::process::CommandExt;
        let e = cmd.exec();
        Err(anyhow::anyhow!("exec {}: {e}", exe.display()))
    }
    #[cfg(not(any(unix, target_os = "fullrust")))]
    {
        cmd.spawn().map_err(|e| anyhow::anyhow!("start {}: {e}", exe.display()))?;
        std::process::exit(0)
    }
}

fn join(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// Percent-encodes a URL fragment value.
fn encode(s: &str) -> String {
    s.bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    /// A wake assertion that cannot be started is reported, and nothing is noted as started.
    #[test]
    fn keep_awake_without_the_program() {
        assert!(!super::keep_awake("/nonexistent/caffeinate"));
        assert!(std::env::var(super::AWAKE_ENV).is_err());
    }
}
