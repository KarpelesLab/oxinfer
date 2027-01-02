//! An OpenAI-compatible API over the models oxinfer runs (feature `server`): chat completions
//! (text, images, video and audio input, tools, thinking, streaming), legacy completions,
//! embeddings, image generation and editing, speech to text (Whisper), text to speech
//! (Orpheus), voice isolation, depth estimation and OCR.
//!
//! [`Api`] is the request handling without any transport: an HTTP-like request in
//! ([`ApiRequest`]: method, path, content type, body), a response out ([`Output`]: a complete body,
//! or a stream written through a callback, for server-sent events). [`http`] serves it over
//! HTTP(S) with [httpsd](https://crates.io/crates/httpsd); the C API (`oxi_server_*`) exposes both.
//!
//! Only the models of the whitelist ([`ServerOptions::models`], [`ModelSpec`]) can be requested,
//! by their id. Each is a local path, a repo id (`org/name`, `org/name:QUANT` for a GGUF repo;
//! fetched into the cache on first use, or at start with [`ServerOptions::download`]) with an
//! optional alias and per-model options (the [`crate::engine::EngineOptions`] keys for chat
//! models, the loader options of the other kinds, plus sampling and conversation defaults).
//! Models load on first use (or at start with [`ServerOptions::preload`]); each runs one request
//! at a time (others wait their turn), and when a model to load would not fit in
//! [`ServerOptions::memory_budget`] next to the loaded ones, the least recently used idle models
//! are unloaded first. Chat requests that extend the previous conversation of a model reuse its
//! cache ([`crate::engine::Engine::chat`]).
//!
//! ```no_run
//! # fn main() -> anyhow::Result<()> {
//! use oxinfer::server::{Api, ApiRequest, Output, ServerOptions};
//! let mut opts = ServerOptions::default();
//! opts.set("model", "qwen=Qwen/Qwen3-0.6B,quant=q8")?;
//! let api = Api::new(opts)?;
//! let req = ApiRequest::post_json(
//!     "/v1/chat/completions",
//!     r#"{"model": "qwen", "messages": [{"role": "user", "content": "Hi!"}]}"#,
//! );
//! if let Output::Full(r) = api.handle(&req) {
//!     println!("{} {}", r.status, String::from_utf8_lossy(&r.body));
//! }
//! # Ok(())
//! # }
//! ```

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "hf")]
pub mod acme;
mod activity;
mod callback;
mod capabilities;
pub mod cluster;
pub mod fdlimit;
#[cfg(feature = "fhe")]
pub mod fhe;
mod files;
pub mod gdns;
mod hf_token;
pub mod http;
pub mod keys;
#[cfg(test)]
mod keys_tests;
mod learn;
mod mcp;
mod media;
mod metrics;
mod openai;
mod peer;
pub use peer::joi::generate_joi;
mod registry;
mod sign;
mod socket;
mod speech;
mod status;
mod systemone;
pub mod tls;
pub mod tls_client;
mod tools;
pub use tools::propose_skycua;
mod video;
pub mod watch;
pub mod web;
mod world;

// Long-running local inference loops poll the current HTTP client's cancellation
// state, including disconnects that only become visible when explicitly checked.
pub(crate) use activity::cancelled as request_cancelled;
pub use activity::{RequestInfo, Stage as RequestStage};
pub use keys::Role as KeyRole;
pub use peer::PeerSpec;
pub use registry::Kind;
pub use status::PromptCacheCleared;
pub use tls::ListenSpec;

/// One model of the whitelist: `[ID=]SOURCE[,KEY=VALUE...]`, e.g. `qwen=Qwen/Qwen3-0.6B,quant=q8`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ModelSpec {
    /// The name clients use (`model` in requests). Default: the source.
    pub id: String,
    /// A local directory or file, a repo id (`org/name`), or `org/name:QUANT` (GGUF).
    pub source: String,
    /// The model's options in order (see [`ModelSpec::KEYS`] and the loaders' own keys).
    pub options: Vec<(String, String)>,
}

impl ModelSpec {
    /// Server-side keys of a model, besides those of its loader (for chat models,
    /// [`crate::engine::EngineOptions::KEYS`]):
    /// - `kind`: `chat`, `rerank`, `embedding`, `image`, `transcription`, `speech`, `video`, `isolation`,
    ///   `depth`, `segmentation` or `ocr` (default: detected);
    /// - `system`: the system prompt when a request has none (default none; `default` for the
    ///   CLI's prompt with the local date, weekday and time zone);
    /// - `think`: thinking by default (`1` / `0`; requests override it);
    /// - `reasoning_effort`: how thoroughly a model whose chat format says it reasons (DeepSeek
    ///   V4.1: a number from 1 to 100, `low`, `high` or `max`; DeepSeek V4: `max`), when a
    ///   request sets none;
    /// - `max_tokens`: reply length when a request sets none (default 4096);
    /// - `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`: sampling defaults
    ///   (OpenAI's: temperature 1, top-p 1, no top-k, no min-p);
    /// - `no_repeat_ngram`: the n-gram ban when a request sets no `no_repeat_ngram_size`
    ///   (default 0: off);
    /// - `prompt_name`: embedding models, the named prompt used when a request names none;
    /// - `memory_gb`: the memory the model is counted for (default: estimated from its files);
    /// - `parallel`: chat models, the conversations run at once (default
    ///   [`ServerOptions::parallel`]);
    /// - `max_batch`: chat models, the most decode steps of those run as one batched step
    ///   (default 8; see [`crate::batch`]);
    /// - `batch_fast`: chat models, batched steps on the fast-verification kernels (`1`; see
    ///   [`crate::batch::BatchOptions::fast`]);
    /// - `decode_chunk`: chat models, the most prompt tokens a chunk reads while other requests
    ///   decode ([`crate::batch::BatchOptions::decode_chunk`]);
    /// - `decode_share`: chat models, the percentage of the model's time the decoding requests
    ///   have while a long prompt is read ([`crate::batch::BatchOptions::decode_share`], default 90);
    /// - `prompt_burst`: chat models, the milliseconds a batched step waits for the short prompts
    ///   of requests that came together ([`crate::batch::BatchOptions::prompt_burst`], default
    ///   250; 0: one step between two prompts);
    /// - `prompt_rows`: chat models, the most prompt tokens one pass reads for several
    ///   requests that wait together ([`crate::batch::BatchOptions::prompt_rows`], default 512;
    ///   0: every request reads its own prompt);
    /// - `prompt_share`: chat models, the GiB of prompt states the sessions keep in memory for
    ///   each other's waiting requests ([`crate::batch::BatchOptions::prompt_share`], default 4;
    ///   0: every request reads its whole prompt).
    pub const KEYS: &'static [&'static str] = &[
        "kind",
        "system",
        "think",
        "reasoning_effort",
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
        "no_repeat_ngram",
        "prompt_name",
        "memory_gb",
        "parallel",
        "max_batch",
        "batch_fast",
        "decode_chunk",
        "decode_share",
        "prompt_burst",
        "prompt_rows",
        "prompt_share",
    ];

    /// Parses `[ID=]SOURCE[,KEY=VALUE...]`.
    pub fn parse(s: &str) -> Result<Self> {
        let mut items = s.split(',').map(str::trim);
        let head = items.next().unwrap_or_default();
        let (id, source) = match head.split_once('=') {
            Some((id, src)) => (id.trim().to_string(), src.trim().to_string()),
            None => (String::new(), head.to_string()),
        };
        if source.is_empty() {
            bail!("model {s:?}: no source (expected [ID=]SOURCE[,KEY=VALUE...])");
        }
        let mut options = Vec::new();
        for item in items.filter(|i| !i.is_empty()) {
            let (k, v) = item
                .split_once('=')
                .with_context(|| format!("model {s:?}: option {item:?} is not KEY=VALUE"))?;
            options.push((k.trim().to_string(), v.trim().to_string()));
        }
        let mut spec = Self::new(&source)?;
        if !id.is_empty() {
            spec.id = id;
        }
        spec.options.extend(options);
        spec.check()?;
        Ok(spec)
    }

    fn check_source(source: &str) -> Result<()> {
        if !source.eq_ignore_ascii_case(crate::skycua::REPO)
            && (crate::skycua::is_repo(source) || crate::skycua::is_checkpoint(std::path::Path::new(source)))
        {
            bail!("{}", crate::skycua::STATUS);
        }
        if crate::groova::is_repo(source) || crate::groova::is_checkpoint(std::path::Path::new(source)) {
            bail!("{}", crate::groova::STATUS);
        }
        if let Some(c) = crate::model_cache::component(source) {
            bail!("{source} provides the {} for {}. {}", c.role, c.parent, c.usage);
        }
        Ok(())
    }

    /// A model with its source as id and no options.
    pub fn new(source: &str) -> Result<Self> {
        if source.is_empty() {
            bail!("empty model source");
        }
        Self::check_source(source)?;
        #[cfg(not(feature = "media"))]
        if !std::path::Path::new(source).exists()
            && (source == crate::longcat_avatar::AVATAR_REPO
                || crate::advisor::preset(source).is_some_and(|p| p.pipeline == crate::longcat_avatar::PIPELINE))
        {
            bail!("{source}: LongCat-Video-Avatar requires the media feature (docs/longcat-avatar.md)");
        }
        #[cfg(not(feature = "media"))]
        if source.trim_end_matches('/').eq_ignore_ascii_case(crate::magi2::PREVIEW_REPO)
            || crate::magi2::is_preview_dir(std::path::Path::new(source))
        {
            bail!("{source}: MAGI-2-preview video jobs require the media feature (docs/magi2.md)");
        }
        // A preset of the catalog (`kromoss-famegrid`): its base model with `preset=ID`, which the
        // pipeline expands into its LoRAs and generation defaults.
        if let Some(p) = crate::advisor::preset(source)
            && !std::path::Path::new(source).exists()
        {
            return Ok(Self {
                id: source.to_string(),
                source: p.base.to_string(),
                options: vec![("preset".to_string(), p.id.to_string())],
            });
        }
        // A loop adapter's repository (`crate::qwen4_loop::base_of`): its base model with
        // `loop=REPO`.
        if let Some(base) = crate::qwen4_loop::base_of(source)
            && !std::path::Path::new(source).exists()
        {
            return Ok(Self {
                id: source.to_string(),
                source: base,
                options: vec![("loop".to_string(), crate::qwen4_loop::REPO.to_string())],
            });
        }
        Ok(Self {
            id: source.to_string(),
            source: source.to_string(),
            options: Vec::new(),
        })
    }

    /// From a configuration file entry: a spec string, or `{"id": ..., "model": ..., "options":
    /// {KEY: VALUE, ...}}` (values as strings, numbers or booleans).
    pub fn from_json(v: &Value) -> Result<Self> {
        if let Some(s) = v.as_str() {
            return Self::parse(s);
        }
        let o = v.as_object().context("model: expected a string or an object")?;
        let source = o
            .get("model")
            .or_else(|| o.get("source"))
            .and_then(Value::as_str)
            .context("model: no \"model\" (the source)")?;
        let mut spec = Self::new(source)?;
        if let Some(id) = o.get("id").and_then(Value::as_str) {
            spec.id = id.to_string();
        }
        if let Some(opts) = o.get("options") {
            for (k, v) in opts.as_object().context("model options: expected an object")? {
                let v = match v {
                    Value::String(s) => s.clone(),
                    Value::Bool(b) => (if *b { "1" } else { "0" }).to_string(),
                    other => other.to_string(),
                };
                spec.options.push((k.clone(), v));
            }
        }
        for k in o.keys() {
            if !["id", "model", "source", "options"].contains(&k.as_str()) {
                bail!("model: unknown key {k:?} (id, model, options)");
            }
        }
        spec.check()?;
        Ok(spec)
    }

    /// The last value of option `key`.
    pub fn option(&self, key: &str) -> Option<&str> {
        self.options.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    fn check(&self) -> Result<()> {
        media::check_registrations(self)?;
        if let Some(k) = self.option("kind") {
            Kind::parse(k).with_context(|| {
                format!(
                    "{}: unknown kind {k:?} (chat, rerank, embedding, image, transcription, speech, video, isolation, depth, segmentation, ocr, computer-use)",
                    self.id
                )
            })?;
        }
        if let Some(value) = self.option("world_mode") {
            registry::world_mode(value)?;
        }
        for (k, _) in &self.options {
            if ["threads", "qos", "efficiency_threads"].contains(&k.as_str()) {
                bail!("{}: {k} is a server-wide setting, not a model option", self.id);
            }
        }
        Ok(())
    }
}

/// Server settings: the whitelist and how requests are handled ([`Api`]), and the HTTP listener
/// ([`http`]). Set fields, or [`ServerOptions::set`] key-value pairs (the CLI flags and the C API's
/// format).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ServerOptions {
    /// The models clients may use (key `model`, repeatable).
    pub models: Vec<ModelSpec>,
    /// Requests must carry `Authorization: Bearer KEY` (key `api_key`): this key, which may do
    /// everything, or a stored one ([`ServerOptions::keys_dir`]).
    pub api_key: Option<String>,
    /// Where the API keys made while the server runs are stored (key `keys_dir`: a directory,
    /// created private; `auto`, the default, for `~/.cache/oxinfer/keys`; `none` keeps them in
    /// memory only): admin keys, and user keys that run inference on the models that are
    /// already downloaded and nothing else (`POST /v1/keys`, `oxinfer keys`; see [`keys`]).
    /// Once the store holds a key, a non-loopback listener takes no request without one.
    pub keys_dir: Option<PathBuf>,
    /// `Access-Control-Allow-Origin` value (`*` or an origin) for browser clients; None: no CORS
    /// headers (key `cors`).
    pub cors: Option<String>,
    /// Largest request body in bytes (key `max_body_mb`, default 64: a conversation's images
    /// are sent again with each request). A larger one is answered 413; the listener reads up
    /// to [`ServerOptions::listener_body`] to say so, and closes the connection beyond that.
    pub max_body: usize,
    /// Bytes of serialized Responses API history retained in memory
    /// (key `response_store_mb`). Zero disables storage, the default.
    /// Even when enabled, only explicit `store: true` requests are kept.
    pub response_store: usize,
    /// Opt in to a separately started Neutrino-2 chat runtime on 127.0.0.1.
    /// Disabled by default. Only configured model IDs can reach it.
    pub fermion_port: Option<std::num::NonZeroU16>,
    /// Opt in to Tencent's separately started Joi service on 127.0.0.1.
    pub joi_port: Option<std::num::NonZeroU16>,
    /// Opt in to the SkyCUA action prediction service on 127.0.0.1.
    pub skycua_port: Option<std::num::NonZeroU16>,
    /// Load every model at start instead of on first use (key `preload`).
    pub preload: bool,
    /// Fetch every model at start (key `download`); with neither, on first use.
    pub download: bool,
    /// Memory the loaded models may take together, in bytes (key `memory_gb`; default 80% of
    /// the physical memory, unlimited when unknown).
    pub memory_budget: Option<u64>,
    /// Where repo ids are fetched to (key `cache_dir`; default [`crate::hf::cache_root`]).
    pub cache_dir: Option<PathBuf>,
    /// CPU threads (process-wide; key `threads`, default: all cores).
    pub threads: Option<usize>,
    /// Image, audio and video URLs in requests may be `http(s)://` and are then fetched by the
    /// server (key `remote_media`, default on; `data:` URLs always work).
    pub remote_media: bool,
    /// Media references may also be local paths or `file://` URLs (key `local_media`, default
    /// off: anyone who can reach the server could read files with it).
    pub local_media: bool,
    /// The listener's address (key `listen`: `ADDR:PORT[,public=N]`, default `127.0.0.1:8080`;
    /// see [`ListenSpec`]). It takes HTTP and HTTPS on the same port ([`http`], [`tls`]).
    pub listen: String,
    /// The port the Internet reaches that listener at, when it is not the one it binds (the
    /// `public=N` of key `listen`).
    pub listen_public: Option<u16>,
    /// More listeners, serving the same as the first (key `listen_more`, repeatable:
    /// `ADDR:PORT[,public=N]`; a JSON configuration's `listen` may be an array).
    pub listen_more: Vec<ListenSpec>,
    /// Serve TLS on the listeners, beside plain HTTP (key `tls`, default on; `--no-tls`).
    pub tls: bool,
    /// HTTPS with a certificate of one's own: PEM certificate chain and key files (keys
    /// `tls_cert`, `tls_key`). Without them the certificate is a self-signed one, made on first
    /// use and kept in [`ServerOptions::tls_dir`].
    pub tls_cert: Option<PathBuf>,
    pub tls_key: Option<PathBuf>,
    /// Accepted and without effect (key `self_signed`): a self-signed certificate is what a
    /// server without `tls_cert` has, since TLS is served on every listener.
    pub self_signed: bool,
    /// Where the self-signed certificate and its key, the certificates met on first use and
    /// what the certificate authority's client keeps are stored (key `tls_dir`: a directory,
    /// created private; `auto`, the default, for `~/.cache/oxinfer/tls`; `none` keeps the
    /// certificate in memory, a new one at each start).
    pub tls_dir: Option<PathBuf>,
    /// Serve plain HTTP to everyone (key `allow_plain_http`, default off): by default a client
    /// that is not local (loopback, a private or link-local network, this machine's own
    /// addresses) is sent to `https://`. For a server behind a reverse proxy that does the TLS.
    pub allow_plain_http: bool,
    /// This machine's own requests need no key (key `local_admin`, default on): a request
    /// whose connection comes from a loopback address is an admin's, whatever address the
    /// server listens on and whether or not it has [`ServerOptions::api_key`] or stored keys.
    /// Off (`--no-local-admin`) for a server behind a reverse proxy on the same machine, whose
    /// every client comes from a loopback address: a loopback connection is then a client like
    /// any other, and a loopback listener is treated as one that listens beyond the machine.
    pub local_admin: bool,
    /// The DNS name clients reach this server by, for the certificate asked of a public
    /// authority (key `tls_name`; default: the g-dns.net name of the public address).
    pub tls_name: Option<String>,
    /// This machine's public address (key `public_ip`), when it cannot tell by itself (behind
    /// a NAT): the address whose g-dns.net name is certified.
    pub public_ip: Option<std::net::IpAddr>,
    /// Ask a public certificate authority for a certificate when a listener serves public port
    /// 443 or 80 (key `acme`, default on; `--no-acme`): see [`acme`].
    pub acme: bool,
    /// That authority's ACME directory (key `acme_directory`; default Let's Encrypt).
    pub acme_directory: Option<String>,
    /// Conversations each chat model runs at once (key `parallel`, default 4; a model's own
    /// `parallel` option overrides it): its sessions, each with its own caches over the same
    /// weights ([`crate::engine::EnginePool`]). A request takes the idle session whose last
    /// conversation shares the most with its own (so that concurrent clients keep their caches);
    /// prompts of concurrent requests are read in chunks between the others' decode steps, and
    /// plain decode steps of the requests decoding at once run as one batched step
    /// ([`crate::batch`]). Each session's caches take memory as its conversation grows. `1`:
    /// one request at a time per model, as before.
    pub parallel: usize,
    /// The memory the chat models' sessions' caches may hold together, in bytes (key
    /// `session_cache_gb`: GB, `auto` the default, `none` no limit): after a request, while they
    /// hold more, the least recently used idle session lets go of its caches (stored in the
    /// prompt cache first when [`ServerOptions::prompt_cache`] is set, so that the conversation
    /// is restored from there when it comes back; otherwise it is read again), the most recently
    /// used one kept. While the system is short of memory, idle sessions let go of their caches
    /// whatever the budget, before idle models are unloaded. Default
    /// ([`crate::engine::default_cache_budget`]): a quarter of the machine's memory, at least 2
    /// GB. Families whose caches are not measured (see [`crate::engine::Engine::cache_bytes`])
    /// are only evicted under memory pressure.
    pub session_cache: Option<u64>,
    /// How long a request waits for room on a GPU for its model's decode plan (or the weights
    /// it reads) before its steps run on the host (key `plan_room_wait`: seconds, default 120;
    /// 0: no wait). The room is other requests' sessions' as a rule and comes back when they
    /// end; with no other request running (another process holds the card) the wait is 15 s
    /// at most. See [`crate::gpu::decode::set_plan_room_wait`].
    pub plan_room_wait: std::time::Duration,
    /// After how many tokens of its reply a request gives its place on a GPU whose sessions
    /// take room of their own (Inkling-2 on a discrete CUDA card) to the request that has
    /// waited longest for one (key `place_rotate`; 0, the default: never, a place is held to
    /// the end of the reply). See [`crate::inkling::set_place_rotate`].
    pub place_rotate: usize,
    /// HTTP worker threads, the most connections served at once (key `workers`, default 32).
    pub workers: usize,
    /// Log one line per request to stderr (key `log`, default on).
    pub log: bool,
    /// Session snapshots of the chat models kept in this directory across requests, many
    /// conversations and restarts ([`crate::engine::EngineOptions::prompt_cache`]): a request
    /// whose conversation starts with a stored one (or, for models without recurrent state, shares
    /// a prefix with it) restores it instead of recomputing it; conversations are stored after
    /// each reply (once the response is sent), and for recurrent models (Qwen3.5) also the prefix
    /// shared by all conversations with the same system prompt and tools. Key `prompt_cache` (a
    /// directory, created private; default `auto` for `~/.cache/oxinfer/prompt-cache`; a model's own
    /// `prompt_cache` option overrides it, `none` turns it off for that model).
    pub prompt_cache: Option<PathBuf>,
    /// The prompt cache's size cap in GB (key `prompt_cache_gb`, default 20; see
    /// [`crate::engine::EngineOptions::prompt_cache_gb`]).
    pub prompt_cache_gb: Option<f64>,
    /// The clock the models date their new conversations with
    /// ([`crate::engine::EngineOptions::prompt_clock`]): today by default. No key.
    pub prompt_clock: crate::clock::PromptClock,
    /// Also serve the web GUI at `/` and its management API under `/api/web/` (key `web`;
    /// `oxinfer web`): browsing the model catalog, downloads with progress, loading and
    /// unloading models (which then join the whitelist), the cache and its disk. See [`web`].
    pub web: bool,
    /// The key of the signatures of the thinking blocks `/v1/messages` returns (key
    /// `thinking_key`, any string): an HMAC-SHA256 of the thinking text, checked when a client
    /// sends the block back. Default: a random key per start, so signatures from before a restart
    /// no longer verify (such blocks are dropped without an error); set one to keep them valid
    /// across restarts and between servers that share it.
    pub thinking_key: Option<String>,
    /// The web GUI tells when a newer oxinfer release is out (key `update_check`, default on;
    /// `--no-update-check`): at most one anonymous request to GitHub's release API an hour,
    /// made in the background (see [`web`], `GET /api/web/update`). Off: no request, and
    /// no update from the GUI or by itself.
    pub update_check: bool,
    /// A server that is the oxinfer program (`oxinfer serve` / `web`: see
    /// [`web::allow_self_update`]) looks for a newer release by itself and, once idle, installs
    /// it and restarts into it (key `auto_update`, default on; `--no-auto-update`). Off: the
    /// check and the GUI's button stay, nothing is installed unasked. Needs
    /// [`ServerOptions::update_check`].
    pub auto_update: bool,
    /// Where that check reads the latest release (key `update_feed`): a JSON file or an
    /// `http(s)://` URL in the shape of GitHub's release API; default `$OXINFER_UPDATE_FEED`,
    /// else GitHub (see `update::latest_from`). For tests and mirrors.
    pub update_feed: Option<String>,
    /// Requests may name models that are not listed (key `auto_models`; default off, on for
    /// `oxinfer serve` / `web`): a repo id (`org/name`, `org/name:QUANT`) or a preset of the
    /// catalog joins the list, is fetched when its files are not in the cache (if they fit on
    /// the disk and the model in [`ServerOptions::memory_budget`]; a 507 otherwise) and loaded,
    /// all within the request. Only where models may be managed: a loopback listener or one with
    /// an [`ServerOptions::api_key`], and not for cross-site browser requests.
    pub auto_models: bool,
    /// Loaded models unused this long are unloaded (key `idle_unload_min`, minutes; default 30,
    /// `0` never). Idle models are also unloaded, least recently used first, when another load
    /// needs their memory (the budget, the system's or the GPU's) and while the system runs short
    /// of memory (other programs' demand included).
    pub idle_unload: Option<std::time::Duration>,
    /// The server stops once it has been idle this long (key `idle_shutdown_min`, minutes;
    /// default `0`, never; `--idle-shutdown`): no model loaded or loading, no model request in
    /// flight, no download, load or video job, since its start or since the last of these
    /// ended (the last model unloaded, say). Requests that use no model (listings, the status
    /// page) do not count. [`http::Running::wait`] then returns.
    pub idle_shutdown: Option<std::time::Duration>,
    /// Where the profiles of the chat models live (key `learn_dir`: a directory, created
    /// private; `auto`, the default, for `~/.cache/oxinfer/learn`; `none` turns profiles off): a
    /// chat request for `MODEL@PROFILE` runs `MODEL` with the LoRA adapter of
    /// `DIR/<model>/<profile>/adapter` when there is one and is logged there as an episode, whose
    /// outcome is reported later (`POST /v1/episodes/{id}/outcome`); requests for `MODEL` itself
    /// are not logged. Only on a loopback listener or with an [`ServerOptions::api_key`]. See
    /// docs/learning.md.
    pub learn_dir: Option<PathBuf>,
    /// The most tokens of context written to opencode's configuration for a model that has no
    /// `max_context` option (key `opencode_context`: tokens; `none`, the default, writes the
    /// model's trained context whatever its size). A model's own `max_context` always wins.
    pub opencode_context: Option<u64>,
    /// Other oxinfer servers this one sends requests to (key `peer`, repeatable:
    /// `HOST:PORT[,key=KEY]`, see [`PeerSpec`]): their models are listed with this server's, a
    /// request for a model only a peer has is forwarded to it, and one for a model several
    /// machines have goes to the machine that holds its conversation, else to the least loaded
    /// one. Each peer is an `oxinfer serve` started with an API key (KEY; default this
    /// server's own [`ServerOptions::api_key`]); a peer that answers without a key is not used.
    /// See docs/cluster.md.
    pub peers: Vec<PeerSpec>,
    /// How long a request may go without a sign of progress, and what is done then (keys
    /// `stall_accept`, `stall_first`, `stall_token`, `stall_load`, `failover`, `suspect`): see
    /// [`watch::WatchOptions`] and docs/cluster.md.
    pub watch: watch::WatchOptions,
    /// The cluster this server is a member of (keys `cluster`, `cluster_listen`, `cluster_dir`,
    /// `join`, `cluster_secret`, `cluster_advertise`, `cluster_migrate`): see
    /// [`cluster::ClusterOptions`] and docs/cluster.md.
    pub cluster: cluster::ClusterOptions,
    /// Serve the experimental `/v1/fhe` endpoints: inference over fully homomorphic encryption
    /// (key `fhe`, default off; docs/fhe.md). Only in a build with the `fhe` cargo feature: a
    /// server without it refuses to start with this set.
    pub fhe: bool,
    /// Also offer the FHE models with the insecure test parameter set (key `fhe_insecure`,
    /// default off): small and fast, for tests and demonstrations, and it protects nothing.
    pub fhe_insecure: bool,
    /// Where the evaluation keys clients upload are kept (key `fhe_dir`: a directory, created
    /// private; default `~/.cache/oxinfer/fhe`).
    pub fhe_dir: Option<PathBuf>,
}

/// [`ServerOptions::parallel`]'s default.
pub const DEFAULT_PARALLEL: usize = 4;

impl Default for ServerOptions {
    fn default() -> Self {
        Self {
            models: Vec::new(),
            api_key: None,
            // (The library's own tests keep to themselves: no store but the one a test names.)
            keys_dir: (!cfg!(test)).then(keys::default_dir),
            cors: None,
            max_body: 64 << 20,
            response_store: 0,
            fermion_port: None,
            joi_port: None,
            skycua_port: None,
            preload: false,
            download: false,
            memory_budget: None,
            cache_dir: None,
            threads: None,
            remote_media: true,
            local_media: false,
            listen: "127.0.0.1:8080".into(),
            listen_public: None,
            listen_more: Vec::new(),
            tls: true,
            tls_cert: None,
            tls_key: None,
            self_signed: false,
            // (The library's own tests keep to themselves, as for the keys.)
            tls_dir: (!cfg!(test)).then(tls::default_dir),
            allow_plain_http: false,
            local_admin: true,
            tls_name: None,
            public_ip: None,
            acme: true,
            acme_directory: None,
            workers: 32,
            parallel: DEFAULT_PARALLEL,
            session_cache: crate::engine::default_cache_budget(),
            plan_room_wait: std::time::Duration::from_secs(120),
            place_rotate: 0,
            log: true,
            prompt_cache: crate::snapshot::automatic_dir(),
            prompt_cache_gb: None,
            prompt_clock: Default::default(),
            web: false,
            thinking_key: None,
            update_check: true,
            auto_update: true,
            update_feed: None,
            auto_models: false,
            idle_unload: Some(std::time::Duration::from_secs(30 * 60)),
            idle_shutdown: None,
            learn_dir: Some(default_learn_dir()),
            opencode_context: None,
            peers: Vec::new(),
            watch: Default::default(),
            cluster: Default::default(),
            fhe: false,
            fhe_insecure: false,
            fhe_dir: None,
        }
    }
}

/// [`ServerOptions::learn_dir`]'s default: `learn` beside the prompt cache's default directory
/// (`~/.cache/oxinfer/learn`).
pub fn default_learn_dir() -> PathBuf {
    let pc = crate::snapshot::default_dir();
    pc.parent().map_or_else(|| pc.join("learn"), |p| p.join("learn"))
}

fn parse_bool(key: &str, v: &str) -> Result<bool> {
    match v.to_ascii_lowercase().as_str() {
        "" | "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => bail!("{key}: expected a boolean (1/0, true/false), got {v:?}"),
    }
}

impl ServerOptions {
    /// The most the listener reads of a request body: [`ServerOptions::max_body`] and up to
    /// 32 MB more, so that a body somewhat over the limit is answered (413, with the limit)
    /// instead of the connection being closed while the client still sends.
    pub fn listener_body(&self) -> usize {
        self.max_body.saturating_add(self.max_body.min(32 << 20))
    }

    /// The keys [`ServerOptions::set`] accepts.
    pub const KEYS: &'static [&'static str] = &[
        "model",
        "api_key",
        "keys_dir",
        "cors",
        "max_body_mb",
        "response_store_mb",
        "fermion_port",
        "joi_port",
        "skycua_port",
        "preload",
        "download",
        "memory_gb",
        "cache_dir",
        "threads",
        "remote_media",
        "local_media",
        "listen",
        "listen_more",
        "tls",
        "tls_cert",
        "tls_key",
        "self_signed",
        "tls_dir",
        "allow_plain_http",
        "local_admin",
        "tls_name",
        "public_ip",
        "acme",
        "acme_directory",
        "workers",
        "parallel",
        "session_cache_gb",
        "plan_room_wait",
        "place_rotate",
        "log",
        "prompt_cache",
        "prompt_cache_gb",
        "web",
        "thinking_key",
        "update_check",
        "auto_update",
        "update_feed",
        "auto_models",
        "idle_unload_min",
        "idle_shutdown_min",
        "learn_dir",
        "opencode_context",
        "stall_accept",
        "stall_first",
        "stall_token",
        "stall_load",
        "failover",
        "suspect",
        "peer",
        "cluster",
        "cluster_resume",
        "cluster_listen",
        "cluster_dir",
        "join",
        "cluster_secret",
        "cluster_advertise",
        "cluster_migrate",
        "fhe",
        "fhe_insecure",
        "fhe_dir",
        "config",
    ];

    /// Sets an option by name; `model` adds a [`ModelSpec`], `config` reads a JSON file of
    /// options (`{"listen": "...", "models": [...], ...}`, see [`ServerOptions::from_json`]).
    pub fn set(&mut self, key: &str, value: &str) -> Result<()> {
        let opt_str = |v: &str| (!v.is_empty()).then(|| v.to_string());
        let num = |v: &str| -> Result<f64> { v.parse().with_context(|| format!("{key}: not a number: {v:?}")) };
        match key {
            "model" | "models" => self.models.push(ModelSpec::parse(value)?),
            "api_key" => self.api_key = opt_str(value),
            "keys_dir" => {
                self.keys_dir = match value {
                    "none" | "off" | "0" => None,
                    "" | "auto" | "on" | "1" => Some(keys::default_dir()),
                    v => Some(PathBuf::from(v)),
                }
            }
            "cors" => self.cors = opt_str(value),
            "joi_port" => self.joi_port = Some(value.parse().context("joi_port needs a port from 1 to 65535")?),
            "skycua_port" => self.skycua_port = Some(value.parse().context("skycua_port needs a port from 1 to 65535")?),
            "fermion_port" => self.fermion_port = Some(value.parse().context("fermion_port needs a port from 1 to 65535")?),
            "response_store_mb" => {
                self.response_store = value
                    .parse::<usize>()
                    .context("response_store_mb needs a nonnegative integer")?
                    .checked_mul(1 << 20)
                    .context("response_store_mb is too large")?;
            }
            "max_body_mb" => self.max_body = (num(value)? * (1u64 << 20) as f64) as usize,
            "preload" => self.preload = parse_bool(key, value)?,
            "download" => self.download = parse_bool(key, value)?,
            "memory_gb" => self.memory_budget = opt_str(value).map(|v| num(&v)).transpose()?.map(|g| (g * 1e9) as u64),
            "cache_dir" => self.cache_dir = opt_str(value).map(PathBuf::from),
            "threads" => self.threads = opt_str(value).map(|v| v.parse()).transpose().context("threads")?,
            "remote_media" => self.remote_media = parse_bool(key, value)?,
            "local_media" => self.local_media = parse_bool(key, value)?,
            "listen" => {
                let spec = ListenSpec::parse(value)?;
                (self.listen, self.listen_public) = (spec.addr, spec.public);
            }
            "listen_more" => self.listen_more.push(ListenSpec::parse(value)?),
            "tls" => self.tls = parse_bool(key, value)?,
            "tls_cert" => self.tls_cert = opt_str(value).map(PathBuf::from),
            "tls_key" => self.tls_key = opt_str(value).map(PathBuf::from),
            "self_signed" => self.self_signed = parse_bool(key, value)?,
            "tls_dir" => {
                self.tls_dir = match value {
                    "none" | "off" | "0" => None,
                    "" | "auto" | "on" | "1" => Some(tls::default_dir()),
                    v => Some(PathBuf::from(v)),
                }
            }
            "allow_plain_http" => self.allow_plain_http = parse_bool(key, value)?,
            "local_admin" => self.local_admin = parse_bool(key, value)?,
            "tls_name" => self.tls_name = opt_str(value),
            "public_ip" => {
                self.public_ip = opt_str(value)
                    .map(|v| v.parse().with_context(|| format!("public_ip: not an IP address: {v:?}")))
                    .transpose()?
            }
            "acme" => self.acme = parse_bool(key, value)?,
            "acme_directory" => self.acme_directory = opt_str(value),
            "workers" => self.workers = value.parse().context("workers")?,
            "parallel" => self.parallel = value.parse::<usize>().context("parallel")?.max(1),
            "session_cache_gb" => {
                self.session_cache = match value {
                    "" | "auto" => crate::engine::default_cache_budget(),
                    "none" | "off" | "unlimited" => None,
                    v => {
                        let g = num(v)?;
                        if !(g >= 0.0 && g.is_finite()) {
                            bail!("session_cache_gb: expected GB >= 0 (auto, none), got {v:?}");
                        }
                        Some((g * 1e9) as u64)
                    }
                }
            }
            "plan_room_wait" => {
                let s = num(value)?;
                if !(s >= 0.0 && s.is_finite()) {
                    bail!("plan_room_wait: expected seconds >= 0, got {value:?}");
                }
                self.plan_room_wait = std::time::Duration::from_secs_f64(s);
            }
            "place_rotate" => self.place_rotate = value.parse().context("place_rotate")?,
            "log" => self.log = parse_bool(key, value)?,
            "prompt_cache" => self.prompt_cache = crate::snapshot::cache_option(value),
            "prompt_cache_gb" => self.prompt_cache_gb = opt_str(value).map(|v| num(&v)).transpose()?,
            "web" => self.web = parse_bool(key, value)?,
            "thinking_key" => self.thinking_key = opt_str(value),
            "update_check" => self.update_check = parse_bool(key, value)?,
            "auto_update" => self.auto_update = parse_bool(key, value)?,
            "update_feed" => self.update_feed = opt_str(value),
            "auto_models" => self.auto_models = parse_bool(key, value)?,
            "fhe" => self.fhe = parse_bool(key, value)?,
            "fhe_insecure" => self.fhe_insecure = parse_bool(key, value)?,
            "fhe_dir" => self.fhe_dir = opt_str(value).map(PathBuf::from),
            "idle_unload_min" | "idle_shutdown_min" => {
                let d = match value {
                    "" | "0" | "off" | "never" | "none" => None,
                    v => {
                        let m = num(v)?;
                        if !(m > 0.0 && m.is_finite()) {
                            bail!("{key}: expected minutes > 0 (0 or off: never), got {v:?}");
                        }
                        Some(std::time::Duration::from_secs_f64(m * 60.0))
                    }
                };
                if key == "idle_unload_min" {
                    self.idle_unload = d;
                } else {
                    self.idle_shutdown = d;
                }
            }
            "learn_dir" => {
                self.learn_dir = match value {
                    "none" | "off" | "0" => None,
                    "" | "auto" | "on" | "1" => Some(default_learn_dir()),
                    v => Some(PathBuf::from(v)),
                }
            }
            "opencode_context" => {
                self.opencode_context = match value {
                    "" | "auto" | "none" | "off" | "0" => None,
                    v => Some(
                        v.parse::<u64>()
                            .ok()
                            .filter(|&n| n > 0)
                            .with_context(|| format!("opencode_context: expected a number of tokens (none: no cap), got {v:?}"))?,
                    ),
                }
            }
            "peer" | "peers" => self.peers.push(PeerSpec::parse(value)?),
            "stall_accept" | "stall_first" | "stall_token" | "stall_load" | "failover" | "suspect" => {
                self.watch.set(key, value)?;
            }
            "cluster" => {
                self.cluster.enabled = parse_bool(key, value)?;
                self.cluster.resume &= self.cluster.enabled;
            }
            "cluster_resume" => self.cluster.resume = parse_bool(key, value)?,
            "cluster_listen" => self.cluster.listen = opt_str(value),
            "cluster_dir" => self.cluster.dir = opt_str(value).map(PathBuf::from),
            "join" => self.cluster.join = opt_str(value),
            "cluster_secret" => self.cluster.secret = opt_str(value),
            "cluster_advertise" => self.cluster.advertise.extend(opt_str(value)),
            "cluster_migrate" => self.cluster.no_migrate = !parse_bool(key, value)?,
            "config" => {
                let text = std::fs::read_to_string(value).with_context(|| format!("config: {value}"))?;
                let v: Value = serde_json::from_str(&text).with_context(|| format!("config: {value}"))?;
                self.apply_json(&v)?;
            }
            _ => bail!("unknown server option {key:?} (known: {})", Self::KEYS.join(", ")),
        }
        Ok(())
    }

    /// Whether every listener is bound to a loopback address ([`ServerOptions::listen`] and
    /// [`ServerOptions::listen_more`]): the server is then this machine's alone, and open
    /// without a key.
    pub fn loopback_only(&self) -> bool {
        std::iter::once(self.listen.as_str())
            .chain(self.listen_more.iter().map(|l| l.addr.as_str()))
            .all(|a| {
                std::net::ToSocketAddrs::to_socket_addrs(a)
                    .ok()
                    .and_then(|mut a| a.next())
                    .is_some_and(|a| a.ip().is_loopback())
            })
    }

    /// Options from a JSON object: the keys of [`ServerOptions::set`], with `models` an array
    /// of [`ModelSpec::from_json`] entries.
    pub fn from_json(v: &Value) -> Result<Self> {
        let mut o = Self::default();
        o.apply_json(v)?;
        Ok(o)
    }

    fn apply_json(&mut self, v: &Value) -> Result<()> {
        for (k, val) in v.as_object().context("server options: expected a JSON object")? {
            match (k.as_str(), val) {
                ("models" | "model", Value::Array(a)) => {
                    for m in a {
                        self.models.push(ModelSpec::from_json(m)?);
                    }
                }
                ("models" | "model", m @ Value::Object(_)) => self.models.push(ModelSpec::from_json(m)?),
                ("peers" | "peer", Value::Array(a)) => {
                    for p in a {
                        self.peers.push(PeerSpec::from_json(p)?);
                    }
                }
                ("peers" | "peer", p @ Value::Object(_)) => self.peers.push(PeerSpec::from_json(p)?),
                // Several listeners: the first is `listen`, the others `listen_more`.
                ("listen" | "listen_more", Value::Array(a)) => {
                    for (i, l) in a.iter().enumerate() {
                        let l = l.as_str().context("listen: expected ADDR:PORT strings")?;
                        self.set(if i == 0 && k == "listen" { "listen" } else { "listen_more" }, l)?;
                    }
                }
                (_, Value::String(s)) => self.set(k, s)?,
                (_, Value::Bool(b)) => self.set(k, if *b { "1" } else { "0" })?,
                (_, Value::Null) => self.set(k, "")?,
                (_, other) => self.set(k, &other.to_string())?,
            }
        }
        Ok(())
    }

    /// Options from `key=value` lines (or `;`-separated pairs; `#` starts a comment line).
    pub fn from_pairs(text: &str) -> Result<Self> {
        let mut o = Self::default();
        for item in text.split(['\n', ';']) {
            let item = item.trim();
            if item.is_empty() || item.starts_with('#') {
                continue;
            }
            let (k, v) = item.split_once('=').with_context(|| format!("option {item:?} is not key=value"))?;
            o.set(k.trim(), v.trim())?;
        }
        Ok(o)
    }
}

/// A request to [`Api::handle`].
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct ApiRequest {
    /// `GET`, `POST`, ...
    pub method: String,
    /// The path, without the query string (`/v1/chat/completions`).
    pub path: String,
    /// The query string, without the `?` (empty when none).
    pub query: String,
    /// The `Content-Type` header (JSON or `multipart/form-data`).
    pub content_type: Option<String>,
    /// The `Authorization` header (`Bearer KEY`): [`ServerOptions::api_key`], or a stored key
    /// ([`ServerOptions::keys_dir`]).
    pub authorization: Option<String>,
    /// The `Origin` and `Host` headers, checked by the web GUI's management API.
    pub origin: Option<String>,
    pub host: Option<String>,
    /// The client's address (`IP:PORT`) and `User-Agent`, when known: shown on the status page.
    pub peer: Option<String>,
    pub user_agent: Option<String>,
    /// The `X-Session-Id` header (else `X-Opencode-Session-Id`): the conversation a chat request
    /// belongs to, as the client names it. Kept with the episode of a `MODEL@PROFILE` request, so
    /// that an outcome can name the conversation instead of response ids.
    pub session: Option<String>,
    /// Another oxinfer server forwarded the request (the `X-Oxinfer-Forwarded` header, that
    /// server's name for the request): it runs here, whatever [`ServerOptions::peers`] says, and
    /// that server can cancel it by this name (`POST /v1/cluster/cancel`). A name that ends in
    /// `/user` is a request that server took with a user key: it has a user key's rights here
    /// too, whatever key or link it arrives with.
    pub forwarded: Option<String>,
    /// The request came over a cluster link from this member (its node id), which the link
    /// authenticated: it stands in for the API key.
    pub cluster: Option<String>,
    /// How many times the request was sent on by a server before it came here (the
    /// `X-Oxinfer-Hops` header of a request over a cluster link; 0: not said). A member that
    /// forwarded a request it was itself forwarded counts one more: the hops bound how often a
    /// request moves from member to member (`peer::MAX_HOPS`).
    pub hops: u8,
    /// When the conversation of a forwarded chat request started, in seconds since the Unix
    /// epoch, as the server that forwarded it knows it (the `X-Oxinfer-Conversation-Time`
    /// header, `peer::STARTED`): the date of its prompt here when this server does not know
    /// the conversation itself. Only read on a forwarded request.
    pub conversation_time: Option<i64>,
    /// The request names a client behind the one that connected (`X-Forwarded-For`,
    /// `Forwarded`, `X-Real-IP`, `Via` and the like): a reverse proxy passed it on, so the
    /// connection's address is the proxy's, not the client's. It only ever narrows what the
    /// request may do (`Api::local`); no address is read from those headers.
    pub proxied: bool,
    /// Streamable HTTP metadata (MCP-Protocol-Version, Mcp-Method and Mcp-Name).
    pub mcp_version: Option<String>,
    pub mcp_method: Option<String>,
    pub mcp_name: Option<String>,
    pub body: Vec<u8>,
}

impl ApiRequest {
    /// Preserve the complete request context when rewriting a body. Cloning
    /// the original first would also copy every uploaded image or recording.
    fn copy_with_body(&self, body: Vec<u8>) -> Self {
        Self {
            method: self.method.clone(),
            path: self.path.clone(),
            query: self.query.clone(),
            content_type: self.content_type.clone(),
            authorization: self.authorization.clone(),
            origin: self.origin.clone(),
            host: self.host.clone(),
            peer: self.peer.clone(),
            user_agent: self.user_agent.clone(),
            session: self.session.clone(),
            forwarded: self.forwarded.clone(),
            cluster: self.cluster.clone(),
            hops: self.hops,
            conversation_time: self.conversation_time,
            proxied: self.proxied,
            mcp_version: self.mcp_version.clone(),
            mcp_method: self.mcp_method.clone(),
            mcp_name: self.mcp_name.clone(),
            body,
        }
    }

    fn bearer(&self) -> &str {
        self.authorization
            .as_deref()
            .and_then(|a| a.strip_prefix("Bearer ").or_else(|| a.strip_prefix("bearer ")))
            .map(str::trim)
            .unwrap_or_default()
    }

    /// A request; `path` may end with a query string (`/v1/videos/ID/content?variant=audio`).
    pub fn new(method: &str, path: &str, content_type: Option<&str>, body: Vec<u8>) -> Self {
        let (path, query) = path.split_once('?').unwrap_or((path, ""));
        Self {
            method: method.to_string(),
            path: path.to_string(),
            query: query.to_string(),
            content_type: content_type.map(str::to_string),
            authorization: None,
            origin: None,
            host: None,
            peer: None,
            user_agent: None,
            session: None,
            cluster: None,
            forwarded: None,
            hops: 0,
            conversation_time: None,
            proxied: false,
            mcp_version: None,
            mcp_method: None,
            mcp_name: None,
            body,
        }
    }

    /// A `POST` of a JSON body.
    pub fn post_json(path: &str, body: &str) -> Self {
        Self::new("POST", path, Some("application/json"), body.as_bytes().to_vec())
    }

    /// The value of `key` in the query string (percent-decoded; `+` is a space).
    pub fn query_param(&self, key: &str) -> Option<String> {
        self.query.split('&').find_map(|kv| {
            let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
            (percent_decode(k) == key).then(|| percent_decode(v))
        })
    }

    pub fn with_authorization(mut self, value: &str) -> Self {
        self.authorization = Some(value.to_string());
        self
    }
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() => match std::str::from_utf8(&b[i + 1..i + 3])
                .ok()
                .and_then(|h| u8::from_str_radix(h, 16).ok())
            {
                Some(v) => {
                    out.push(v);
                    i += 2;
                }
                None => out.push(b'%'),
            },
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A complete response.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ApiResponse {
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
}

impl ApiResponse {
    pub fn new(status: u16, content_type: impl Into<String>, body: Vec<u8>) -> Self {
        Self {
            status,
            content_type: content_type.into(),
            body,
        }
    }
}

impl ApiResponse {
    fn json(status: u16, v: &Value) -> Self {
        Self {
            status,
            content_type: "application/json".into(),
            body: v.to_string().into_bytes(),
        }
    }
}

/// Writes a streamed body: returns false once the client is gone (the producer then stops).
pub type Sink<'a> = &'a mut dyn FnMut(&[u8]) -> bool;

/// A streamed body's producer: runs the request, writing the body through the sink.
pub type Producer = Box<dyn FnOnce(Sink) + Send>;

/// What [`Api::handle`] answers.
#[non_exhaustive]
pub enum Output {
    Full(ApiResponse),
    /// Status 200 with this content type (`text/event-stream` for server-sent events, raw audio
    /// for streamed speech); the producer writes the body (errors past this point are reported
    /// in the stream).
    Stream {
        content_type: String,
        producer: Producer,
    },
}

impl std::fmt::Debug for Output {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Output::Full(r) => f.debug_tuple("Full").field(r).finish(),
            Output::Stream { content_type, .. } => f.debug_struct("Stream").field("content_type", content_type).finish_non_exhaustive(),
        }
    }
}

impl Output {
    /// Runs a streamed output into a buffer (status 200); a full one as it is.
    pub fn collect(self) -> ApiResponse {
        match self {
            Output::Full(r) => r,
            Output::Stream { content_type, producer } => {
                let mut body = Vec::new();
                producer(&mut |b: &[u8]| {
                    body.extend_from_slice(b);
                    true
                });
                ApiResponse {
                    status: 200,
                    content_type,
                    body,
                }
            }
        }
    }
}

/// An error in OpenAI's shape (`{"error": {"message", "type", "param", "code"}}`).
#[derive(Clone, Debug)]
pub(crate) struct ApiError {
    pub status: u16,
    pub message: String,
    pub param: Option<&'static str>,
    pub code: Option<&'static str>,
}

impl ApiError {
    pub fn new(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            param: None,
            code: None,
        }
    }
    pub fn bad(message: impl Into<String>) -> Self {
        Self::new(400, message)
    }
    pub fn param(mut self, p: &'static str) -> Self {
        self.param = Some(p);
        self
    }
    pub fn code(mut self, c: &'static str) -> Self {
        self.code = Some(c);
        self
    }
    /// A failure while running a request (the model's own error).
    pub fn internal(e: anyhow::Error) -> Self {
        Self::new(500, format!("{e:#}"))
    }
    fn kind(&self) -> &'static str {
        match self.status {
            401 => "authentication_error",
            403 => "permission_error",
            404 => "not_found_error",
            409 => "conflict_error",
            502 => "peer_error",
            413 | 400 | 405 | 415 | 422 => "invalid_request_error",
            503 => "service_unavailable",
            507 => "insufficient_storage",
            _ => "server_error",
        }
    }
    pub fn to_json(&self) -> Value {
        json!({ "error": { "message": self.message, "type": self.kind(), "param": self.param, "code": self.code } })
    }
    fn response(&self) -> ApiResponse {
        ApiResponse::json(self.status, &self.to_json())
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        Self::internal(e)
    }
}

pub(crate) type ApiResult<T> = std::result::Result<T, ApiError>;

/// The writes an [`Api`] does on threads of its own after a response (a conversation's
/// prompt-cache snapshot, [`Api::flush_prompt_cache_later`]) and has not finished: a server
/// that stops waits for them ([`http::Running::stop`]), so that a server started after it on
/// the same prompt cache finds what its last requests left there.
#[derive(Default)]
pub(crate) struct Writes {
    running: std::sync::Mutex<usize>,
    done: std::sync::Condvar,
}

/// One of the [`Writes`], until dropped.
pub(crate) struct Writing(Arc<Writes>);

impl Writes {
    fn begin(self: &Arc<Self>) -> Writing {
        *self.running.lock().unwrap_or_else(|p| p.into_inner()) += 1;
        Writing(self.clone())
    }

    /// Blocks until none is running.
    pub(crate) fn wait(&self) {
        let n = self.running.lock().unwrap_or_else(|p| p.into_inner());
        drop(self.done.wait_while(n, |n| *n > 0).unwrap_or_else(|p| p.into_inner()));
    }
}

impl Drop for Writing {
    fn drop(&mut self) {
        let mut n = self.0.running.lock().unwrap_or_else(|p| p.into_inner());
        *n -= 1;
        if *n == 0 {
            self.0.done.notify_all();
        }
    }
}

/// The request handler: the whitelist, the loaded models and the endpoints.
pub struct Api {
    opts: ServerOptions,
    models: registry::Registry,
    ids: AtomicU64,
    /// The web GUI's state, when [`ServerOptions::web`].
    web: Option<web::WebState>,
    /// The downloads and the loads started by hand (the GUI's, and those other members of the
    /// cluster ask for).
    work: web::Work,
    /// Signs and checks the thinking blocks of `/v1/messages`.
    signer: sign::ThinkingSigner,
    responses: openai::responses::store::Store,
    mcp_images: mcp::images::Images,
    files: files::Store,
    /// The video jobs (`/v1/videos`).
    videos: video::Videos,
    callbacks: callback::Service,
    /// The listener is a loopback address.
    loopback: bool,
    /// The requests in flight ([`Api::requests`]).
    activity: Arc<activity::Activity>,
    /// The prompt-cache snapshots' metadata, by file (the status page reads it often).
    snap_index: std::sync::Mutex<status::SnapIndex>,
    /// Background writes share this lock. A clear takes it exclusively so it cannot
    /// miss a session that is busy publishing a snapshot after its response.
    cache_maintenance: std::sync::RwLock<()>,
    /// The background writes not finished yet, which [`http::Running::stop`] waits for.
    writes: Arc<Writes>,
    /// The profiles' logs and adapters ([`ServerOptions::learn_dir`]).
    learn: learn::Learn,
    /// The FHE endpoints' state, when [`ServerOptions::fhe`].
    #[cfg(feature = "fhe")]
    fhe: Option<fhe::State>,
    /// The other servers requests may go to ([`ServerOptions::peers`], and the cluster's members).
    peers: Arc<peer::Peers>,
    /// This server's part in a cluster ([`ServerOptions::cluster`]).
    cluster: Arc<cluster::Cluster>,
    /// The stored API keys ([`ServerOptions::keys_dir`]).
    keys: keys::Keys,
    /// The Hugging Face token an admin set ([`hf_token`]), stored beside the keys.
    hf_token: hf_token::HfToken,
    /// The CivitAI API key an admin set, stored and shared as the Hugging Face token is.
    civitai_key: hf_token::HfToken,
    /// The TLS of the listeners serving this API, once there are some ([`http::start`]).
    tls: std::sync::OnceLock<Arc<tls::Tls>>,
    /// For the tests: where this server's requests stop ([`watch::Hang`]).
    #[cfg(test)]
    pub(crate) hang: std::sync::Mutex<Option<watch::Hang>>,
    /// For the tests: how many requests wait there now.
    #[cfg(test)]
    pub(crate) hung: std::sync::atomic::AtomicUsize,
}

impl Api {
    /// Checks the options, then fetches or loads the models when asked to
    /// ([`ServerOptions::download`], [`ServerOptions::preload`]).
    pub fn new(mut opts: ServerOptions) -> Result<Arc<Api>> {
        let mut runtime_ports = std::collections::HashSet::new();
        for (name, repo, port, status) in [
            ("Fermion", crate::neutrino::REPO, opts.fermion_port, crate::neutrino::STATUS),
            ("Joi", crate::joi::REPO, opts.joi_port, crate::joi::STATUS),
            ("SkyCUA", crate::skycua::REPO, opts.skycua_port, crate::skycua::STATUS),
        ] {
            let mut installed = false;
            for spec in opts.models.iter().filter(|m| m.source.eq_ignore_ascii_case(repo)) {
                if port.is_none() {
                    bail!("{status}");
                }
                if !spec.options.is_empty() {
                    bail!("Set {name} runtime options on its local service");
                }
                installed = true;
            }
            if let Some(port) = port {
                if !runtime_ports.insert(port) {
                    bail!("Use different ports for each local runtime (duplicate port {port} for {name})");
                }
                if std::iter::once(opts.listen.as_str())
                    .chain(opts.listen_more.iter().map(|l| l.addr.as_str()))
                    .any(|addr| addr.rsplit_once(':').and_then(|(_, p)| p.parse::<u16>().ok()) == Some(port.get()))
                {
                    bail!("Use a different port for {name} and oxinfer");
                }
                if !installed {
                    opts.models.push(ModelSpec::new(repo)?);
                }
            }
        }
        let mut seen = std::collections::HashSet::new();
        for m in &opts.models {
            ModelSpec::check_source(&m.source)?;
            media::check_registrations(m)?;
            if !seen.insert(m.id.as_str()) {
                bail!("model id {:?} is listed twice (give one an alias: ID=SOURCE)", m.id);
            }
        }
        if let Some(t) = opts.threads {
            crate::pool::init_with(crate::pool::PoolOptions::threads(t));
        }
        // 80% of the memory, and never more than it can give now while keeping its reserve.
        let budget = opts
            .memory_budget
            .or_else(|| crate::platform::total_memory().map(|m| (m / 10 * 8).min(crate::platform::memory_headroom().unwrap_or(u64::MAX))));
        let loopback = opts.loopback_only();
        let mut models = registry::Registry::new(&opts.models, budget, opts.cache_dir.clone(), opts.log);
        // What cannot be unloaded is never loaded beside beyond this: the budget when it was
        // given, else the machine's memory less its reserve ([`registry::Registry::can_hold`]).
        models.limit = opts
            .memory_budget
            .or_else(|| crate::platform::total_memory().map(|t| t.saturating_sub(crate::platform::memory_reserve())));
        models.prompt_cache = opts.prompt_cache.clone();
        models.prompt_cache_gb = opts.prompt_cache_gb;
        models.prompt_clock = opts.prompt_clock.clone();
        models.parallel = opts.parallel;
        models.session_cache = opts.session_cache;
        crate::gpu::decode::set_plan_room_wait(opts.plan_room_wait);
        crate::inkling::set_place_rotate(opts.place_rotate);
        let peers = peer::Peers::new(&opts)?;
        let cluster = cluster::Cluster::new(&opts)?;
        let keys = keys::Keys::open(opts.keys_dir.clone())?;
        #[cfg(not(feature = "fhe"))]
        if opts.fhe {
            bail!("this build has no FHE support (it is experimental: build with the `fhe` cargo feature)");
        }
        let hf_token = hf_token::HfToken::open(opts.keys_dir.clone(), opts.log);
        let civitai_key = hf_token::HfToken::open_for(&hf_token::CIVITAI, opts.keys_dir.clone(), opts.log);
        let api = Arc::new(Api {
            keys,
            hf_token,
            civitai_key,
            #[cfg(feature = "fhe")]
            fhe: opts
                .fhe
                .then(|| fhe::State::new(opts.fhe_dir.clone().unwrap_or_else(fhe::default_dir), opts.fhe_insecure)),
            tls: Default::default(),
            #[cfg(test)]
            hang: Default::default(),
            #[cfg(test)]
            hung: Default::default(),
            peers,
            cluster,
            models,
            web: opts.web.then(|| web::WebState::new(&opts)),
            work: Default::default(),
            responses: Default::default(),
            mcp_images: Default::default(),
            files: Default::default(),
            signer: sign::ThinkingSigner::new(opts.thinking_key.as_deref()),
            learn: learn::Learn::new(opts.learn_dir.clone()),
            opts,
            ids: AtomicU64::new(0),
            videos: video::Videos::default(),
            callbacks: callback::Service::default(),
            activity: Arc::new(activity::Activity::new()),
            snap_index: Default::default(),
            cache_maintenance: Default::default(),
            writes: Default::default(),
            loopback,
        });
        // A request that finds no memory on the device for its plan, the weights it reads or
        // its session's KV copies has an idle model of this server unloaded, once no idle
        // session has a copy left to give (`gpu::decode::make_room`).
        let weak = Arc::downgrade(&api);
        crate::gpu::decode::add_model_hook(Box::new(move || weak.upgrade().map(|api| api.models.free_device_model())));
        // The upkeep: idle models out, and models out while the system is short of memory.
        let weak = Arc::downgrade(&api);
        let _ = std::thread::Builder::new().name("oxinfer-upkeep".into()).spawn(move || {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(5));
                let Some(api) = weak.upgrade() else { break };
                {
                    // Evicting idle sessions can also write pending snapshots.
                    let _maintenance = api.cache_maintenance.read().unwrap_or_else(|p| p.into_inner());
                    api.models.sweep(api.opts.idle_unload);
                }
                api.files.sweep();
                api.keys.flush(false);
                // Keys written to the store by a command on this machine (`oxinfer keys
                // --local`): taken in, and told to the cluster's members at once.
                if api.keys.reload() {
                    api.tell_keys();
                }
                // (Both are looked at: `|`, not `||`.)
                if api.hf_token.reload() | api.civitai_key.reload() {
                    api.peers.nudge();
                }
            }
        });
        // A request that begins or ends may be a change the members are told of at once.
        let cluster = Arc::downgrade(&api.cluster);
        api.activity.on_change(Box::new(move || {
            if let Some(c) = cluster.upgrade() {
                c.stir();
            }
        }));
        api.cluster.attach(&api)?;
        // The last layers this member holds for other members' split models count with its
        // own models' memory.
        let cluster = Arc::downgrade(&api.cluster);
        api.models
            .set_outside(Box::new(move || cluster.upgrade().map_or(0, |c| c.auto.tail_bytes())));
        // The requests that make no progress ([`watch`]).
        watch::start(&api);
        // The peers' state before the first request, then kept current: each peer by a thread
        // of its own.
        api.peers.start();
        api.peers.refresh();
        if api.opts.preload {
            api.models.preload()?;
        } else if api.opts.download {
            api.models.download()?;
        }
        Ok(api)
    }

    pub fn options(&self) -> &ServerOptions {
        &self.opts
    }

    /// Notes the TLS of the listeners that serve this API (the first ones started).
    pub(crate) fn set_tls(&self, tls: &Arc<tls::Tls>) {
        let _ = self.tls.set(tls.clone());
    }

    /// The TLS of the listeners serving this API (None: it is not served over HTTP).
    pub fn tls(&self) -> Option<&Arc<tls::Tls>> {
        self.tls.get()
    }

    /// The whitelist's ids with their kind (None until detected) and whether they are loaded.
    pub fn models(&self) -> Vec<(String, Option<Kind>, bool)> {
        self.models.list()
    }

    /// Adds a model to the whitelist while the server runs (as the web GUI's loads do): false
    /// when one with the same id, source and options is listed already. A listed model with the
    /// same id but another source or options is replaced (unloaded first), unless a request is
    /// using it.
    pub fn add_model(&self, spec: ModelSpec) -> Result<bool> {
        spec.check()?;
        self.models.add(spec).map_err(|e| anyhow::anyhow!(e.message))
    }

    /// Unloads model `id` now (it stays listed and loads again on its next request): false when
    /// it was not loaded; an error when it is not listed or a request is using it.
    pub fn unload(&self, id: &str) -> Result<bool> {
        self.models.unload(id).map_err(|e| anyhow::anyhow!(e.message))
    }

    /// Whether the web GUI's management API is read-only: [`ServerOptions::web`] on a
    /// non-loopback address without an API key, neither the server's own nor a stored one (see
    /// [`web`]).
    pub fn web_read_only(&self) -> bool {
        self.web.is_some() && !self.admin()
    }

    /// Makes an API key ([`ServerOptions::keys_dir`]): the key, which is not kept (only its
    /// SHA-256 is), so this is the one time it is known. `name`: what the list shows (default:
    /// `key-` and the key's id).
    pub fn add_key(&self, name: Option<&str>, role: KeyRole) -> Result<String> {
        self.keys
            .add(name, role)
            .map(|(key, _)| key)
            .map_err(|e| anyhow::anyhow!(e.message))
    }

    /// Revokes the stored key `which` names (its name, its id or the beginning of its id).
    pub fn revoke_key(&self, which: &str) -> Result<()> {
        self.keys.revoke(which).map(|_| ()).map_err(|e| anyhow::anyhow!(e.message))
    }

    /// The stored keys as `GET /v1/keys` lists them: id, name, role, created, last used,
    /// revoked. Never a key or its hash.
    pub fn keys(&self) -> Value {
        self.keys.list()
    }

    /// Writes a chat model's waiting prompt-cache snapshot on another thread, after the response
    /// (which this does not delay; the next request to the model waits for it).
    pub(crate) fn flush_prompt_cache_later(self: &Arc<Self>, id: &str) {
        let api = self.clone();
        let id = id.to_string();
        // (Counted before the response goes out: a server stopped after it waits for the file.)
        let writing = self.writes.begin();
        let _ = std::thread::Builder::new().name("oxinfer-prompt-cache".into()).spawn(move || {
            let _writing = writing;
            let _maintenance = api.cache_maintenance.read().unwrap_or_else(|p| p.into_inner());
            api.models.flush_prompt_cache(&id);
            api.models.trim_sessions();
        });
    }

    /// The background writes of this API ([`Api::flush_prompt_cache_later`]).
    pub(crate) fn writes(&self) -> &Arc<Writes> {
        &self.writes
    }

    /// Unloads every idle model.
    pub fn unload_all(&self) {
        self.models.unload_idle(u64::MAX);
    }

    /// Whether the server is doing anything [`ServerOptions::idle_shutdown`] waits for: a model
    /// loaded, loading or in use, a model request in flight, a download, load or video job.
    pub fn active(&self) -> bool {
        self.models.status().iter().any(|m| m.loaded || m.busy)
            || !self.activity.requests().is_empty()
            || !self.videos.running().is_empty()
            || self.work.active()
    }

    /// The model requests in flight (running, or waiting for their model), oldest first.
    pub fn requests(&self) -> Vec<RequestInfo> {
        self.activity.requests()
    }

    /// Cancels a request in flight ([`RequestInfo::id`]) or a video job (`video_...`): one
    /// waiting for its model gives up at once, a generation stops at its next token or step and
    /// frees its model, and the client gets an error (status 499, code `cancelled`; a streamed
    /// response ends with an error event). False when there is no such request.
    pub fn cancel(&self, id: &str) -> bool {
        self.activity.cancel(id) || self.videos.cancel(id)
    }

    /// Removes prompt-cache snapshots ([`ServerOptions::prompt_cache`] and the models' own
    /// directories): of model `model` (an id; it must have been loaded since the start, which
    /// tells its snapshots apart), or all of them. Waits for background writes, then
    /// drops pending snapshots on idle sessions. Active requests may still store new ones.
    pub fn clear_prompt_cache(&self, model: Option<&str>) -> Result<PromptCacheCleared> {
        status::clear_prompt_cache(self, model, None, None).map_err(|e| anyhow::anyhow!(e.message))
    }

    /// Release cached experts of streamed models and LookAtMyQuant host caches (model `id`
    /// or all). Returns the bytes removed, including spare host buffers. In-flight requests
    /// can retain their own references. Device caches stay in place.
    pub fn free_caches(&self, id: Option<&str>) -> Result<u64> {
        status::free_caches(self, id).map_err(|e| anyhow::anyhow!(e.message))
    }

    /// What the server is doing, as the web GUI's status page shows it (`GET
    /// /api/web/activity`): uptime and version, the requests in flight and the last ones
    /// finished, the models with their memory and device, the process's and the machine's
    /// resources, the prompt caches and the streamed models' caches.
    pub fn status(&self) -> Value {
        status::status_json(self)
    }

    /// For an [`Engine`](crate::engine::Engine) of this process outside the server's model list:
    /// sets up a link over which the model `source` (a path or a repo id whose files are here)
    /// runs split with a member of the cluster, the first layers here and the rest on the
    /// best-connected member of the same oxinfer version that has the same files (or `member`:
    /// the beginning of a node id, or a host name). Returns the value for the engine's `split`
    /// option; `options`: the engine options both halves must share (`device`, `quant`). The
    /// server's own models need none of this: a model too large for a member is split by itself
    /// (docs/cluster.md).
    pub fn cluster_split(&self, source: &str, options: &[(&str, &str)], member: Option<&str>) -> Result<String> {
        cluster::auto::external_split(&self.cluster, self, source, options, member)
    }

    /// Leaves the cluster ([`ServerOptions::cluster`]): the members are told and forget this
    /// node, which takes a new secret of its own.
    pub fn leave_cluster(&self) -> Result<()> {
        self.cluster.leave()
    }

    /// Ends this server's part in its cluster ([`ServerOptions::cluster`]): the cluster port
    /// closes and the members' connections end (the membership stays on disk, and a server
    /// started on the same state directory rejoins). For a server stopped inside a process
    /// that goes on.
    pub fn stop_cluster(&self) {
        self.cluster.shutdown();
    }

    /// Asks the peers ([`ServerOptions::peers`]) and the cluster's members for their state
    /// now, instead of at the next poll, and waits for the answers: their models, load and
    /// free memory.
    pub fn refresh_peers(&self) {
        self.peers.refresh();
    }

    /// A fresh id after a prefix (`chatcmpl-` gives `chatcmpl-...`).
    pub(crate) fn new_id(&self, prefix: &str) -> String {
        let n = self.ids.fetch_add(1, Ordering::Relaxed);
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        format!("{prefix}{:x}{:04x}", t.as_millis(), n & 0xffff)
    }

    /// Handles one request.
    pub fn handle(self: &Arc<Self>, req: &ApiRequest) -> Output {
        let t0 = std::time::Instant::now();
        let _at = watch::at(format!("{} {}", req.method, req.path));
        let out = match self.route(req) {
            Ok(o) => o,
            // Anthropic's clients read errors in Anthropic's shape (a missing key, a body too large).
            Err(e) if openai::is_anthropic_path(&req.path) => Output::Full(openai::anthropic_error_response(&e)),
            Err(e) => Output::Full(e.response()),
        };
        // The GUI's files and its polling would drown the log; so would a front's polls of this
        // peer (every two seconds).
        // So would the cluster members' own traffic (their state at each poll, pings).
        let quiet = ((req.method.eq_ignore_ascii_case("GET")
            && ((self.web.is_some() && !req.path.starts_with("/v1/")) || req.path.trim_end_matches('/') == "/v1/cluster"))
            || (req.cluster.is_some() && req.path.starts_with("/v1/cluster/")))
            && !matches!(&out, Output::Full(r) if r.status >= 400);
        if self.opts.log && !quiet {
            let status = match &out {
                Output::Full(r) => r.status.to_string(),
                Output::Stream { .. } => "stream".into(),
            };
            eprintln!("[{} {} -> {status} in {:.2}s]", req.method, req.path, t0.elapsed().as_secs_f64());
        }
        out
    }

    fn route(self: &Arc<Self>, req: &ApiRequest) -> ApiResult<Output> {
        if let Some(w) = &self.web
            && let Some(out) = web::route(self, w, req)
        {
            return out;
        }
        let path = req.path.trim_end_matches('/');
        let path = if path == "/v2/rerank" {
            "/v1/rerank".to_owned()
        } else if path.starts_with("/v1/") || path == "/health" {
            path.to_string()
        } else {
            // Clients configured without the /v1 prefix.
            format!("/v1{path}")
        };
        if path == "/health" || path == "/v1/health" {
            // Still "ok" (the server answers), with the degraded-mode warnings beside it: kernels
            // that failed to compile and the like (`gpu::warnings`).
            let mut warnings = crate::gpu::warnings();
            warnings.extend(self.peers.warnings());
            return Ok(Output::Full(ApiResponse::json(
                200,
                &json!({
                    "status": "ok",
                    "degraded": !warnings.is_empty(),
                    "warnings": warnings,
                    // (Requests that ran on the host for want of room on the device.)
                    "host_fallbacks": activity::host_fallbacks_json(),
                }),
            )));
        }
        // What a node that joins asks the address it was given: the cluster port, without a key.
        if path == "/v1/cluster/hello" && req.method.eq_ignore_ascii_case("GET") {
            return Ok(Output::Full(ApiResponse::json(200, &cluster::hello(self))));
        }
        if path == "/v1/files" || path.starts_with("/v1/files/") {
            return files::route(self, req, &path);
        }
        let access = self.access(req)?;
        if req.body.len() > self.opts.max_body {
            return Err(ApiError::new(
                413,
                format!(
                    "request body of {:.1} MB is over this server's limit of {:.0} MB (--max-body-mb; a conversation's images are sent again with each request)",
                    req.body.len() as f64 / (1u64 << 20) as f64,
                    self.opts.max_body as f64 / (1u64 << 20) as f64,
                ),
            )
            .code("request_too_large"));
        }
        if path == "/v1/catalog" {
            return mcp::catalog_http(self, req, access);
        }
        if path == "/v1/mcp" {
            return mcp::route(self, req, access);
        }
        if matches!(path.as_str(), "/v1/caches" | "/v1/caches/prompts/clear" | "/v1/caches/experts/free") {
            if access != keys::Access::Admin || !self.admin_for(req) || req.cluster.is_some() {
                return Err(ApiError::new(403, "local cache management requires administrator access").code("forbidden"));
            }
            return status::cache_route(self, req, &path);
        }
        if path == "/v1/metrics" {
            if access != keys::Access::Admin || !self.admin_for(req) {
                return Err(ApiError::new(403, "metrics require administrator access").code("forbidden"));
            }
            if !req.method.eq_ignore_ascii_case("GET") {
                return Err(ApiError::new(405, "use GET for metrics"));
            }
            return Ok(Output::Full(metrics::response(self)));
        }
        if path == "/v1/jobs" {
            return files::jobs::list(self, req);
        }
        if let Some(rest) = path.strip_prefix("/v1/jobs/") {
            return files::jobs::route(self, req, rest);
        }
        if let Some(id) = path.strip_prefix("/v1/responses/").filter(|id| id.starts_with("resp_")) {
            return openai::responses::store::route(self, req, id);
        }
        if access == keys::Access::User {
            return self.route_user(req, &path);
        }
        // What the requests and the threads are doing, for an admin: answered before anything
        // that reads the models' or the members' state, which may be what is stuck.
        if path == "/v1/debug/threads" && req.method.eq_ignore_ascii_case("GET") {
            if access != keys::Access::Admin || !self.admin_for(req) {
                return Err(ApiError::new(403, "GET /v1/debug/threads is an admin's").code("forbidden"));
            }
            return Ok(Output::Full(ApiResponse::json(200, &watch::threads_json(self))));
        }
        if let Some(out) = keys::route(self, req, &path) {
            return out;
        }
        if let Some(out) = hf_token::route(self, req, &path) {
            return out;
        }
        // (Experimental, and only on a server started with `--fhe`: docs/fhe.md.)
        #[cfg(feature = "fhe")]
        if let Some(out) = fhe::route(self, req, &path) {
            return out;
        }
        // The cluster's models and their management: they name a model without being a request
        // for it (nothing below is to list it here or to send the request elsewhere).
        if let Some(out) = cluster::models::route(self, req, &path) {
            return out;
        }
        self.route_model(req, &path, false)
    }

    // A client cannot create a route by naming a model. Both the startup
    // configuration and the current registry must still contain that alias.
    fn configured_runtime(&self, id: &str, repo: &str, port: Option<std::num::NonZeroU16>) -> Option<u16> {
        let port = port?;
        if !self.models.lookup(id)?.spec.source.eq_ignore_ascii_case(repo) {
            return None;
        }
        self.opts
            .models
            .iter()
            .any(|m| m.id == id && m.source.eq_ignore_ascii_case(repo))
            .then_some(port.get())
    }

    fn fermion(&self, id: &str) -> Option<u16> {
        self.configured_runtime(id, crate::neutrino::REPO, self.opts.fermion_port)
    }

    fn joi(&self, id: &str) -> Option<u16> {
        self.configured_runtime(id, crate::joi::REPO, self.opts.joi_port)
    }

    fn skycua(&self, id: &str) -> Option<u16> {
        self.configured_runtime(id, crate::skycua::REPO, self.opts.skycua_port)
    }

    /// A public pipeline name for choosing inputs, including for a server alias.
    /// A user key must not need the model's source path or load options.
    fn video_pipeline(&self, id: &str) -> Option<&'static str> {
        let entry = self.models.lookup(id)?;
        let source = &entry.spec.source;
        if self.joi(id).is_some() {
            return Some("joi");
        }
        #[cfg(feature = "media")]
        if video::avatar::is_source(source) {
            return Some(crate::longcat_avatar::PIPELINE);
        }
        #[cfg(feature = "media")]
        if video::magi::is_source(source) {
            return Some(video::magi::PIPELINE);
        }
        if crate::ltx::is_repo(source) || self.models.path_of(&entry.spec).is_some_and(|p| crate::ltx::is_ltx(&p)) {
            return Some("ltx");
        }
        Some("h3")
    }

    /// A user key's request ([`keys::Role::User`]): inference, on a model that is downloaded.
    /// Everything else is refused before it is looked at, and nothing the request does on this
    /// thread reaches the hub ([`keys::no_fetch`]).
    fn route_user(self: &Arc<Self>, req: &ApiRequest, path: &str) -> ApiResult<Output> {
        let get = req.method.eq_ignore_ascii_case("GET");
        let post = req.method.eq_ignore_ascii_case("POST");
        let delete = req.method.eq_ignore_ascii_case("DELETE");
        let inference = matches!(
            path,
            "/v1/chat/completions"
                | "/v1/responses"
                | "/v1/responses/input_tokens"
                | "/v1/messages"
                | "/v1/messages/count_tokens"
                | "/v1/tokenize"
                | "/v1/detokenize"
                | "/v1/completions"
                | "/v1/embeddings"
                | "/v1/rerank"
                | "/v1/perturbations"
                | "/v1/systemone"
                | "/v1/decide"
                | "/v1/images/generations"
                | "/v1/images/edits"
                | "/v1/audio/transcriptions"
                | "/v1/audio/translations"
                | "/v1/audio/languages"
                | "/v1/audio/answers"
                | "/v1/audio/speech"
                | "/v1/audio/isolations"
                | "/v1/audio/separations"
                | "/v1/audio/segments"
                | "/v1/images/depth"
                | "/v1/images/world"
                | "/v1/images/segment"
                | "/v1/ocr"
                | "/v1/cua/act"
                | "/v1/videos"
                | "/v1/videos/depth"
                | "/v1/videos/generations"
        );
        // The model lists: what this key can use, without the profiles.
        if get && path == "/v1/models" {
            return Ok(Output::Full(ApiResponse::json(200, &self.models_json_user(req))));
        }
        if get && let Some(id) = path.strip_prefix("/v1/models/") {
            let list = self.models_json_user(req);
            let mut m = list["data"]
                .as_array()
                .and_then(|d| d.iter().find(|m| m["id"] == id).cloned())
                .ok_or_else(|| ApiError::new(404, format!("the model {id:?} does not exist")).code("model_not_found"))?;
            if let Some(v) = speech::loaded_voices(self, id) {
                m["voices"] = v;
            }
            return Ok(Output::Full(ApiResponse::json(200, &m)));
        }
        if get && path == "/v1/cluster/models" {
            return Ok(Output::Full(ApiResponse::json(200, &cluster::models::catalogue_user(self, req))));
        }
        let allowed = (inference && post)
            || (get && matches!(path, "/v1/audio/voices" | "/v1/videos"))
            // A video job: its state, its files, its end.
            || ((get || post || delete) && path.starts_with("/v1/videos/"));
        if !allowed {
            // (The method of an inference endpoint is the endpoint's own error.)
            if inference {
                return Err(ApiError::new(405, format!("{} is not allowed on {path}", req.method)));
            }
            return Err(keys::forbidden(&format!("{} {}", req.method, req.path)));
        }
        if let Some(name) = requested_model(req) {
            // A profile is logged and trained from: not a user key's.
            let id = if self.opts.learn_dir.is_some() {
                learn::base_model(&name)
            } else {
                &name
            };
            if id != name && !self.user_can_use(req, &name) {
                return Err(keys::forbidden(&format!("the profile of {name:?}")));
            }
            if !self.user_can_use(req, id) {
                return Err(keys::not_available(id, "it is not downloaded on a machine this server can use"));
            }
        }
        // A load that would have needed the hub is the same answer, whatever it lacked (a part
        // of the model, its projector, a draft model, a LoRA).
        let fix = |e: ApiError| {
            if keys::stopped_fetch(&e) {
                keys::not_available(&requested_model(req).unwrap_or_default(), &e.message)
            } else {
                e
            }
        };
        match keys::no_fetch(|| self.route_model(req, path, true)).map_err(fix)? {
            Output::Stream { content_type, producer } => Ok(Output::Stream {
                content_type,
                producer: Box::new(move |sink| keys::no_fetch(|| producer(sink))),
            }),
            full => Ok(full),
        }
    }

    /// Whether a user key may name model `id`: it is downloaded where the request can run. A
    /// listed model that is loaded or whose files are on this disk; one a peer or a member
    /// lists and has loaded or on its disk; and where requests may list models
    /// ([`ServerOptions::auto_models`]), one that is in this machine's cache or in the cache of
    /// a member that takes such requests.
    pub(crate) fn user_can_use(&self, req: &ApiRequest, id: &str) -> bool {
        let local = self.models.locally_available(id);
        if local == Some(true)
            || self.fermion(id).is_some()
            || self.joi(id).is_some()
            || self.skycua(id).is_some()
            || self.peers.user_can_use(id)
        {
            return true;
        }
        local.is_none()
            && self.may_admit(req)
            && registry::auto_name(id)
            && (ModelSpec::new(id).is_ok_and(|s| self.models.downloaded(&s)) || self.peers.has_cached(id))
    }

    /// `/v1/models` for a user key: the models it can use ([`Api::user_can_use`]).
    fn models_json_user(&self, req: &ApiRequest) -> Value {
        let mut v = self.models_json_for(true);
        if let Some(data) = v["data"].as_array_mut() {
            data.retain(|m| m["id"].as_str().is_some_and(|id| self.user_can_use(req, id)));
            for m in data {
                if let Some(o) = m.as_object_mut() {
                    o.remove("profiles");
                }
            }
        }
        v
    }

    /// A request for a model, or for anything else the endpoints below serve, once its rights
    /// are settled (`user`: a user key's, which lists and loads only what is downloaded).
    fn route_model(self: &Arc<Self>, req: &ApiRequest, path: &str, user: bool) -> ApiResult<Output> {
        files::infer(self, req, path, user, |r| self.plan_and_run(r, path, user, None))
    }

    fn plan_and_run(
        self: &Arc<Self>,
        inference: &mut files::Inference<'_>,
        path: &str,
        user: bool,
        job: Option<&files::jobs::Job>,
    ) -> ApiResult<Output> {
        let req = inference.req;
        let path = path.to_string();
        // Explicitly bound local runtimes own their placement and caches.
        let local = if self.opts.fermion_port.is_some() || self.opts.joi_port.is_some() || self.opts.skycua_port.is_some() {
            requested_model(req).and_then(|id| {
                self.fermion(&id)
                    .map(|_| ("Fermion", "/v1/chat/completions"))
                    .or_else(|| self.joi(&id).map(|_| ("Joi", "/v1/videos")))
                    .or_else(|| self.skycua(&id).map(|_| ("SkyCUA", "/v1/cua/act")))
            })
        } else {
            None
        };
        if let Some((name, endpoint)) = local {
            if path != endpoint {
                return Err(ApiError::bad(format!("The local {name} runtime supports {endpoint} only")).param("model"));
            }
        } else {
            cluster::auto::split_for(self, req, &path, req.forwarded.is_some())?;
        }
        // Where it runs: here, or on a peer.
        #[cfg(test)]
        if req.forwarded.is_some() && activity::kind_of(&path).is_some() {
            watch::hook(self, watch::Point::Accept, 0);
        }
        let plan = if local.is_some() {
            None
        } else {
            self.peers.plan(self, req, &path, user)?.map(Arc::new)
        };
        if plan.as_ref().is_none_or(|p| p.order.first() == Some(&0) && !p.auto) {
            self.admit(req, &path, user)?;
        }
        let post = req.method.eq_ignore_ascii_case("POST");
        let kind = activity::kind_of(&path).filter(|_| post);
        let Some(kind) = kind else {
            return self.run(plan.as_ref(), inference, &path).map(|(out, _)| out);
        };
        // A model request: listed (and cancellable) until its response is written.
        let mut reg = self.activity.start(
            kind,
            &path,
            requested_model(req),
            req.peer.clone(),
            req.user_agent.clone(),
            req.forwarded.clone(),
        );
        if let Some(job) = job {
            job.attach(&reg.task)?;
        }
        // (The date of its conversation, for the engine that renders it here.)
        let started = plan.as_ref().and_then(|p| p.started);
        reg.task
            .set_conversation_time(started.or(req.conversation_time.filter(|_| req.forwarded.is_some())));
        let scope = activity::enter(&reg.task);
        // (Its client, looked at while the request runs on the connection's thread or one it
        // waits for: a streamed answer's producer watches it in its own way.)
        let client = http::client_probe().map(|p| reg.task.watch_client(p));
        let _at = watch::at(format!("running {}", reg.task.id));
        // A panic of the model's code (the other half of a split model gone, say) is the
        // request's error, not a connection that closes without a word.
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run(plan.as_ref(), inference, &path)))
            .unwrap_or_else(|p| Err(panic_error(p)));
        drop((client, scope));
        let (out, guard) = match out {
            Ok((o, g)) => (Ok(o), g),
            Err(e) => (Err(e), None),
        };
        match out {
            Ok(Output::Stream { content_type, producer }) => {
                activity::set_stream(&reg.task);
                let anthropic = openai::is_anthropic_path(&path);
                let events = content_type.starts_with("text/event-stream");
                Ok(Output::Stream {
                    content_type,
                    producer: Box::new(move |sink| {
                        let _guard = guard;
                        let task = reg.task.clone();
                        let _scope = activity::enter(&task);
                        // A client that leaves while nothing is written to it (a tool call, text
                        // held for a stop sequence) cancels the request all the same.
                        let _client = http::client_probe().map(|p| task.watch_client(p));
                        let _at = watch::at(format!("the stream of {}", task.id));
                        // Once the client has left, suppress even the producer's final events.
                        let mut disconnected = false;
                        let failed = {
                            let mut write = |b: &[u8]| {
                                if disconnected || task.cancelled() {
                                    return false;
                                }
                                if sink(b) {
                                    return true;
                                }
                                disconnected = true;
                                task.cancel();
                                false
                            };
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| producer(&mut write))).err()
                        };
                        // An engine may stop without another write (e.g. midway through a
                        // tool call). The client still needs the cancellation event.
                        if task.cancelled() {
                            if events && !disconnected {
                                sink(cancel_event(kind, anthropic).as_bytes());
                            }
                            return;
                        }
                        match failed {
                            None => reg.finish("ok", Some(200)),
                            Some(p) => {
                                let e = panic_error(p);
                                if events {
                                    sink(error_event(&e, kind, anthropic).as_bytes());
                                }
                                reg.finish("error", Some(e.status));
                            }
                        }
                    }),
                })
            }
            _ if reg.task.cancelled() => Err(activity::cancelled_error()),
            Ok(Output::Full(r)) => {
                reg.finish(if r.status < 400 { "ok" } else { "error" }, Some(r.status));
                Ok(Output::Full(r))
            }
            Err(e) => {
                reg.finish("error", Some(e.status));
                Err(e)
            }
        }
    }

    /// Runs a request where its plan says ([`peer::Peers::plan`]; None: here): on the first
    /// machine of the plan that can be reached, and for a model listed on request, that takes
    /// it. The guard counts the conversation's request until the response is done.
    ///
    /// A machine that takes the request and makes no progress with it ([`watch`]) is given
    /// up while nothing of the answer went out: the request is cancelled there and runs on the
    /// next machine of the plan, on at most [`watch::WatchOptions::failover`] more machines.
    fn run(
        self: &Arc<Self>,
        plan: Option<&Arc<peer::Plan>>,
        inference: &mut files::Inference<'_>,
        path: &str,
    ) -> ApiResult<(Output, Option<peer::KeyGuard>)> {
        let Some(plan) = plan else {
            return self.dispatch(inference, path).map(|o| (o, None));
        };
        // A user key's request with nowhere to go: the machines that have the model downloaded
        // do not answer (or stopped saying they have it since the request was let in).
        if plan.user && plan.order.is_empty() {
            return Err(keys::not_available(
                &plan.model,
                "no machine that answers now has it loaded or on its disk",
            ));
        }
        // (A streamed answer that stops before its first part goes on from its own thread,
        // which needs the request for as long: only where that can happen.)
        let streams = activity::kind_of(path).is_some_and(watch::reports);
        // (And where another member may take it from this machine's queue: [`Api::run_here`].)
        let owned = (streams && ((plan.order.len() > 1 && self.opts.watch.failover > 0) || self.cluster.others() > 0))
            .then(|| Arc::new(inference.req.clone()));
        self.run_from(plan, 0, 0, inference, owned.as_ref(), path)
    }

    /// [`Api::run`] from machine `from` of the plan's order, `gave_up` machines having made no
    /// progress with the request so far.
    fn run_from(
        self: &Arc<Self>,
        plan: &Arc<peer::Plan>,
        from: usize,
        gave_up: usize,
        inference: &mut files::Inference<'_>,
        owned: Option<&Arc<ApiRequest>>,
        path: &str,
    ) -> ApiResult<(Output, Option<peer::KeyGuard>)> {
        let req = inference.req;
        // A machine without the memory or the disk for a model listed on request, or that
        // cannot fetch it, passes the request on; so does any machine whose memory is held by
        // what it cannot unload now.
        let pass = |status: u16| status == 507 || (plan.auto && status == 404);
        let mut last: Option<ApiError> = None;
        let mut expanded = None;
        let mut gave_up = gave_up;
        for n in from..plan.order.len() {
            let at = plan.order[n];
            let more = n + 1 < plan.order.len();
            // Whether another machine takes the request when this one makes no progress.
            let onward = more && gave_up < self.opts.watch.failover;
            if gave_up > 0 && self.opts.log {
                eprintln!(
                    "[{}: attempt {} of the request, on {}]",
                    plan.model,
                    gave_up + 1,
                    self.peers.label_of(at)
                );
            }
            // What a streamed answer that stops before its first part goes on with.
            let rest = |api: &Arc<Api>| -> Option<peer::Rest> {
                let (api, plan, req, path) = (api.clone(), plan.clone(), owned.filter(|_| onward)?.clone(), path.to_string());
                let rest: peer::Rest = Box::new(move |sink| api.run_rest(&plan, n + 1, gave_up + 1, &req, &path, sink));
                Some(rest)
            };
            if at == 0 {
                if plan.auto || n > 0 {
                    match self.admit(req, path, plan.user) {
                        Err(e) if more && pass(e.status) => {
                            last = Some(e);
                            continue;
                        }
                        r => r?,
                    }
                }
                let guard = self.peers.begin(plan, 0);
                match self.run_here(plan, inference, owned, onward, path, rest(self)) {
                    Ok(o) => return Ok((o, Some(guard))),
                    Err((true, e)) => {
                        gave_up += 1;
                        last = Some(e);
                        if !onward {
                            break;
                        }
                    }
                    // (Refused for want of memory before anything was sent.)
                    // The gateway's file store would still be full on a retry elsewhere.
                    Err((false, e)) if more && pass(e.status) && e.code != Some("file_store_full") => last = Some(e),
                    Err((false, e)) => return Err(e),
                }
                continue;
            }
            // Expand file IDs at most once, and only for a worker that
            // needs an ordinary inline request on the wire.
            if expanded.is_none() {
                expanded = inference.inputs.for_peer(req, self.opts.max_body)?;
            }
            let guard = self.peers.begin(plan, at);
            match self.peers.forward(plan, at, expanded.as_ref().unwrap_or(req), path, rest(self)) {
                Ok(Output::Full(r)) if more && pass(r.status) => {
                    let msg = serde_json::from_slice::<Value>(&r.body)
                        .ok()
                        .and_then(|v| v.pointer("/error/message").and_then(Value::as_str).map(str::to_string))
                        .unwrap_or_default();
                    last = Some(ApiError::new(r.status, msg));
                }
                Ok(o) => return Ok((o, Some(guard))),
                Err(peer::Lost::Failed(e)) => return Err(e),
                Err(peer::Lost::Unreachable) => {}
                // It took the request and nothing came of it: the next machine, while one is
                // left and may be tried.
                Err(peer::Lost::Silent(stalled, e)) => {
                    eprintln!(
                        "[WARNING: {}: {}{}]",
                        plan.model,
                        e.message,
                        if onward { ": the request goes to another machine" } else { "" }
                    );
                    gave_up += stalled as usize;
                    last = Some(e);
                    if !onward {
                        break;
                    }
                }
            }
        }
        Err(last.unwrap_or_else(|| {
            ApiError::new(502, "the machines that list this model cannot be reached (see GET /health)")
                .param("model")
                .code("peer_unavailable")
        }))
    }

    /// The rest of a streamed request whose machine made no progress before the answer's first
    /// part: the machines left of its plan, written to the same stream (an error as the
    /// stream's error event).
    fn run_rest(self: &Arc<Self>, plan: &Arc<peer::Plan>, from: usize, gave_up: usize, req: &Arc<ApiRequest>, path: &str, sink: Sink) {
        let kind = activity::kind_of(path).unwrap_or("chat");
        let anthropic = openai::is_anthropic_path(path);
        let fail = |sink: Sink, e: &ApiError| {
            sink(error_event(e, kind, anthropic).as_bytes());
        };
        match self.run_from(plan, from, gave_up, &mut files::Inference::plain(req), Some(req), path) {
            Ok((Output::Stream { producer, .. }, _guard)) => producer(sink),
            // (An answer that is not a stream, to a request that asked for one: an error.)
            Ok((Output::Full(r), _)) => {
                let msg = serde_json::from_slice::<Value>(&r.body)
                    .ok()
                    .and_then(|v| v.pointer("/error/message").and_then(Value::as_str).map(str::to_string))
                    .unwrap_or_else(|| format!("status {}", r.status));
                fail(sink, &ApiError::new(r.status.max(400), msg));
            }
            Err(e) => fail(sink, &e),
        }
    }

    /// Runs a request on this machine. With `owned` (another machine can take the request,
    /// [`Api::run_from`]), it runs on a thread of its own, which this one watches: a request
    /// that the watch marks as stuck ([`watch`]) before anything of its answer went out is
    /// taken from that thread ([`activity::Task::abandon`]), and the error says so (`true`:
    /// the next machine takes it, when `onward`); a streamed answer goes on with `rest`
    /// instead. The thread that is stuck stays so: nothing can end it from outside.
    ///
    /// A request that waits for a session of its model ([`activity::Stage::Queued`]) is taken
    /// from that thread the same way and sent to another machine that has the model loaded
    /// when that machine would answer it clearly sooner and it would not start here soon
    /// ([`peer::Peers::offload`]): only before anything of its answer went out, as the request
    /// it was (its id, its cancel, the watch of the machine it goes to).
    fn run_here(
        self: &Arc<Self>,
        plan: &peer::Plan,
        inference: &mut files::Inference<'_>,
        owned: Option<&Arc<ApiRequest>>,
        onward: bool,
        path: &str,
        rest: Option<peer::Rest>,
    ) -> Result<Output, (bool, ApiError)> {
        let (Some(owned), Some(task)) = (owned, activity::current()) else {
            return self.dispatch(inference, path).map_err(|e| (false, e));
        };
        let every = std::time::Duration::from_millis(50);
        let model = plan.model.clone();
        // Whether the request is better off on another machine now (looked at twice a second):
        // the plan that sends it there.
        let offload = {
            let (api, task, model) = (self.clone(), task.clone(), model.clone());
            let mut next = std::time::Instant::now();
            move |plan: &peer::Plan| -> Option<Arc<peer::Plan>> {
                if std::time::Instant::now() < next {
                    return None;
                }
                next = std::time::Instant::now() + OFFLOAD_EVERY;
                let (at, why) = api.peers.offload(&api, &model, &task)?;
                if api.opts.log {
                    eprintln!("[{model}: a request waiting here goes to {why}]");
                }
                task.abandon();
                activity::reenter();
                Some(Arc::new(plan.moved_to(at)))
            }
        };
        let mut offload = offload;
        // The request made no progress here: its thread is told to stop and left behind.
        let give_up = {
            let (api, task, model) = (self.clone(), task.clone(), model.clone());
            move || {
                let r = task.snapshot();
                let why = format!(
                    "{}{} for {:.0} s",
                    r.stage.as_str(),
                    if r.note.is_empty() {
                        String::new()
                    } else {
                        format!(", {}", r.note)
                    },
                    r.idle
                );
                task.abandon();
                activity::reenter();
                api.peers.mark_here(&model, api.opts.watch.suspect, &why);
                why
            }
        };
        let stuck = |task: &activity::Task| task.snapshot().stalled.is_some();
        let (tx, rx) = std::sync::mpsc::channel();
        let fetch = keys::no_fetch_now();
        {
            let (api, req, path, task, tx) = (self.clone(), owned.clone(), path.to_string(), task.clone(), tx.clone());
            let spawned = std::thread::Builder::new().name("oxinfer-run".into()).spawn(move || {
                let _scope = activity::enter(&task);
                let _at = watch::at(format!("running {} here", task.id));
                let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    // A watched attempt can be abandoned. Only the gateway
                    // converts its final, accepted output to files.
                    keys::no_fetch_if(fetch, || api.dispatch(&mut files::Inference::plain(&req), &path))
                }));
                let _ = tx.send(out);
            });
            if spawned.is_err() {
                return Err((false, ApiError::new(503, "no thread could be started for the request")));
            }
        }
        let out = loop {
            match rx.recv_timeout(every) {
                Ok(Ok(out)) => break out,
                Ok(Err(panic)) => std::panic::resume_unwind(panic),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) if onward && stuck(&task) => {
                    let why = give_up();
                    return Err((
                        true,
                        ApiError::new(504, format!("this machine made no progress with the request ({why})")).code("stalled"),
                    ));
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if let Some(p) = offload(plan) {
                        drop(rx);
                        return match self.run_from(&p, 0, 0, &mut files::Inference::plain(owned), Some(owned), path) {
                            Ok((out, guard)) => Ok(holding(out, guard)),
                            Err(e) => Err((false, e)),
                        };
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err((false, ApiError::new(500, "the request's thread ended without an answer")));
                }
            }
        };
        let (content_type, producer) = match out {
            Ok(Output::Stream { content_type, producer }) => (content_type, producer),
            Ok(full) => {
                self.peers.proved_here(&plan.model);
                return Ok(full);
            }
            Err(e) => return Err((false, e)),
        };
        // A streamed answer: its producer on a thread of its own, its bytes passed on from
        // here, the opening held until the answer's first part ([`watch::Gate`]).
        let events = content_type.starts_with("text/event-stream");
        let api = self.clone();
        let (owned, plan_model, path_owned) = (owned.clone(), plan.moved_to(0), path.to_string());
        Ok(Output::Stream {
            content_type,
            producer: Box::new(move |sink| {
                let Some(task) = activity::current() else { return producer(sink) };
                let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Vec<u8>, Box<dyn std::any::Any + Send>>>(64);
                let inner = {
                    let task = task.clone();
                    std::thread::Builder::new().name("oxinfer-run".into()).spawn(move || {
                        let _scope = activity::enter(&task);
                        let _at = watch::at(format!("the stream of {} here", task.id));
                        let tx2 = tx.clone();
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            keys::no_fetch_if(fetch, || producer(&mut |b: &[u8]| tx2.send(Ok(b.to_vec())).is_ok()))
                        }));
                        if let Err(panic) = r {
                            let _ = tx.send(Err(panic));
                        }
                    })
                };
                if inner.is_err() {
                    return;
                }
                let mut gate = watch::Gate::new(events, true);
                loop {
                    match rx.recv_timeout(every) {
                        Ok(Ok(bytes)) => {
                            let (ok, moved) = gate.push(&bytes, sink);
                            if moved {
                                api.peers.proved_here(&model);
                            }
                            if !ok {
                                return;
                            }
                        }
                        Ok(Err(panic)) => std::panic::resume_unwind(panic),
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                            gate.finish(sink);
                            return;
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) if !gate.committed && rest.is_some() && stuck(&task) => {
                            let why = give_up();
                            eprintln!(
                                "[WARNING: {model}: this machine made no progress ({why}) before any of the answer: the request goes to another machine]"
                            );
                            drop(rx);
                            let Some(rest) = rest else { return };
                            return rest(sink);
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) if !gate.committed => {
                            if let Some(p) = offload(&plan_model) {
                                drop(rx);
                                return api.run_rest(&p, 0, 0, &owned, &path_owned, sink);
                            }
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    }
                }
            }),
        })
    }

    /// Runs a request on its endpoint.
    fn dispatch(self: &Arc<Self>, inference: &mut files::Inference<'_>, path: &str) -> ApiResult<Output> {
        let req = inference.req;
        let get = req.method.eq_ignore_ascii_case("GET");
        let post = req.method.eq_ignore_ascii_case("POST");
        let wrong_method = || ApiError::new(405, format!("{} is not allowed on {path}", req.method));
        if let Some(out) = learn::route(self, req, path) {
            return out;
        }
        if let Some(out) = cluster::route(self, req, path) {
            return out;
        }
        match path {
            "/v1/models" if get => Ok(Output::Full(ApiResponse::json(200, &self.models_json()))),
            // What this machine tells the servers that name it as a peer (docs/cluster.md).
            "/v1/cluster" if get => {
                // A client that reads the view (not a member, nor a front's poll of this peer)
                // keeps the members polled at the fast interval.
                if req.cluster.is_none() && req.forwarded.is_none() {
                    self.cluster.watch(self);
                }
                let mut node = peer::node_json(self);
                node["cluster"] = self.cluster.view(self, &node);
                Ok(Output::Full(ApiResponse::json(200, &node)))
            }
            // A front cancels a request it forwarded here, by the name it gave it.
            "/v1/cluster/cancel" if post => {
                let v = json_body(req)?;
                let name = v
                    .get("request")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ApiError::bad("request: the forwarded request's name").param("request"))?;
                let n = self.activity.cancel_origin(name);
                Ok(Output::Full(ApiResponse::json(200, &json!({ "cancelled": n }))))
            }
            p if p.starts_with("/v1/models/") && get => {
                let id = &p["/v1/models/".len()..];
                let m = self
                    .models_json()
                    .get("data")
                    .and_then(|d| d.as_array())
                    .and_then(|d| d.iter().find(|m| m["id"] == id).cloned())
                    .ok_or_else(|| ApiError::new(404, format!("the model {id:?} does not exist")).code("model_not_found"))?;
                let mut m = m;
                // The voices of a loaded speech model (`/v1/audio/voices` loads it to tell).
                if let Some(v) = speech::loaded_voices(self, id) {
                    m["voices"] = v;
                }
                Ok(Output::Full(ApiResponse::json(200, &m)))
            }
            "/v1/chat/completions" if post => openai::chat(self, &json_body(req)?, req.session.as_deref()),
            "/v1/responses/input_tokens" if post => openai::responses::input_tokens(self, req, json_body(req)?),
            "/v1/responses" if post => openai::responses::create(self, req, json_body(req)?),
            "/v1/messages" if post => openai::messages(self, &json_body(req)?, req.session.as_deref()),
            "/v1/messages/count_tokens" if post => openai::count_tokens(self, &json_body(req)?),
            "/v1/tokenize" if post => openai::tokenize::encode(self, &json_body(req)?),
            "/v1/detokenize" if post => openai::tokenize::decode(self, &json_body(req)?),
            "/v1/completions" if post => openai::completions(self, &json_body(req)?),
            "/v1/rerank" if post => openai::rerank::run(self, &json_body(req)?),
            "/v1/embeddings" if post => openai::embeddings::run(self, &json_body(req)?),
            "/v1/perturbations" if post => openai::perturbations(self, &json_body(req)?),
            "/v1/decide" if post => systemone::decide(self, &json_body(req)?),
            "/v1/systemone" if post => systemone::systemone(self, &json_body(req)?),
            "/v1/images/generations" if post => media::image_generations(self, &json_body(req)?, inference),
            "/v1/images/edits" if post => media::image_edits(self, inference),
            "/v1/audio/transcriptions" if post => media::transcriptions(self, req, false),
            "/v1/audio/languages" if post => media::recognition::run(self, req, false),
            "/v1/audio/answers" if post => media::recognition::run(self, req, true),
            "/v1/audio/translations" if post => media::transcriptions(self, req, true),
            "/v1/audio/speech" if post => media::speech(self, &json_body(req)?),
            "/v1/audio/voices" if get => speech::voices(self, req),
            "/v1/audio/isolations" if post => tools::isolations(self, inference),
            "/v1/audio/segments" if post => tools::segments(self, inference),
            "/v1/audio/separations" if post => tools::separations(self, inference),
            "/v1/images/world" if post => world::export(self, &json_body(req)?),
            "/v1/images/depth" if post => tools::depth(self, inference),
            "/v1/images/segment" if post => tools::segment(self, inference),
            "/v1/ocr" if post => tools::ocr(self, inference),
            "/v1/cua/act" if post => tools::cua_act(self, json_body(req)?),
            "/v1/videos/depth" if post => tools::depth_video(self, inference),
            "/v1/videos" | "/v1/videos/generations" if post => video::create(self, req),
            "/v1/videos" if get => video::list(self, req),
            p if p.starts_with("/v1/videos/") && p != "/v1/videos/generations" => video::route(self, req, &p["/v1/videos/".len()..]),
            "/v1/models"
            | "/v1/chat/completions"
            | "/v1/responses"
            | "/v1/responses/input_tokens"
            | "/v1/messages"
            | "/v1/messages/count_tokens"
            | "/v1/tokenize"
            | "/v1/detokenize"
            | "/v1/completions"
            | "/v1/embeddings"
            | "/v1/rerank"
            | "/v1/perturbations"
            | "/v1/systemone"
            | "/v1/decide"
            | "/v1/images/generations"
            | "/v1/images/edits"
            | "/v1/audio/transcriptions"
            | "/v1/audio/translations"
            | "/v1/audio/languages"
            | "/v1/audio/answers"
            | "/v1/audio/speech"
            | "/v1/audio/voices"
            | "/v1/audio/isolations"
            | "/v1/audio/separations"
            | "/v1/audio/segments"
            | "/v1/images/depth"
            | "/v1/images/world"
            | "/v1/images/segment"
            | "/v1/ocr"
            | "/v1/cua/act"
            | "/v1/videos"
            | "/v1/videos/depth"
            | "/v1/videos/generations" => Err(wrong_method()),
            _ => Err(ApiError::new(404, format!("unknown endpoint {}", req.path))),
        }
    }

    /// Lists the model the request names when it is not listed and may be
    /// ([`ServerOptions::auto_models`], [`registry::Registry::admit`]). For a user key
    /// (`user`), only a model whose files are on this disk: nothing is planned or fetched.
    fn admit(&self, req: &ApiRequest, path: &str, user: bool) -> ApiResult<()> {
        if !self.may_admit(req) {
            return Ok(());
        }
        let Some(id) = requested_model(req) else { return Ok(()) };
        // (`MODEL@PROFILE` names model `MODEL`.)
        let id = if self.opts.learn_dir.is_some() {
            learn::base_model(&id)
        } else {
            &id
        };
        if self.models.lookup(id).is_some() {
            return Ok(());
        }
        // A bare repository cannot supply an operator's adapter registration. Reject the
        // request before contacting a hub, including on a server with no peers.
        if req.method.eq_ignore_ascii_case("POST") && !media::requested_loras(req, path)?.is_empty() {
            return Err(ApiError::bad("LoRAs require a listed model with registered lora_ids.").param("loras"));
        }
        if user && !ModelSpec::new(id).is_ok_and(|s| self.models.downloaded(&s)) {
            return Ok(());
        }
        self.models.admit(id)
    }

    /// Whether this request may list a model ([`ServerOptions::auto_models`]).
    fn may_admit(&self, req: &ApiRequest) -> bool {
        // This endpoint can only use an operator-registered runtime. Never
        // consult a hub or admit a new repository for a screenshot request.
        if matches!(req.path.trim_end_matches('/'), "/v1/cua/act" | "/cua/act") {
            return false;
        }
        if !self.opts.auto_models || !(self.admin() || req.cluster.is_some()) {
            return false;
        }
        // A page of another site (its own Origin), or one whose name resolves to this loopback
        // address (DNS rebinding: its own Host), does not fetch models.
        if let Some(origin) = &req.origin {
            let authority = origin.split_once("://").map_or(origin.as_str(), |(_, a)| a);
            if !req.host.as_deref().is_some_and(|h| h.eq_ignore_ascii_case(authority)) {
                return false;
            }
        }
        if self.open()
            && let Some(h) = &req.host
            && !web::loopback_name(web::host_name(h))
        {
            return false;
        }
        true
    }

    /// The memory this machine can still give to models: what is left of the budget, and no
    /// more than the system can give now.
    pub(crate) fn memory_free(&self) -> Option<u64> {
        // (With the last layers this machine holds for other members' split models.)
        let used: u64 = self.models.status().iter().map(|m| m.bytes).sum::<u64>() + self.cluster.auto.tail_bytes();
        let left = self.models.budget().map(|b| b.saturating_sub(used));
        match (left, crate::platform::memory_headroom()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// Whether this server's models may be managed by a request that is not a user key's
    /// ([`Api::access`]): a loopback listener, or an API key (the server's own, or stored
    /// ones: from the first, a non-loopback listener takes no request without a key, so one
    /// that is not a user key's is an admin's).
    pub(crate) fn admin(&self) -> bool {
        self.open() || self.opts.api_key.is_some() || self.keys.any()
    }

    /// Whether the server is its machine's alone and open to it without a key: every listener
    /// is on a loopback address, and [`ServerOptions::local_admin`] was not turned off (then
    /// the clients of a loopback listener are a proxy's, and it is treated as a listener
    /// beyond the machine).
    pub(crate) fn open(&self) -> bool {
        self.loopback && self.opts.local_admin
    }

    /// Whether the request is this machine's own, made to the server directly: its connection
    /// comes from a loopback address (the socket's peer, as the listener saw it: never a
    /// header), and nothing says another machine is behind it. Such a request is an admin's
    /// without a key ([`Api::access`]), whatever address the server listens on and whether or
    /// not it has an API key or stored keys: the operator's shell manages the server it runs
    /// (`oxinfer cluster`, `oxinfer keys`, the GUI at `http://localhost`). Never with
    /// [`ServerOptions::local_admin`] off.
    ///
    /// Not local, whatever the connection's address:
    /// - a request over a cluster link ([`ApiRequest::cluster`]: its address is a member's,
    ///   and two members of one machine are still two servers), and one another server
    ///   forwarded ([`ApiRequest::forwarded`]: a `--peer` front on this machine sends on the
    ///   requests of its own clients);
    /// - one a reverse proxy passed on ([`ApiRequest::proxied`]);
    /// - one whose `Host` is not a loopback name: a page of another site whose name resolves
    ///   to 127.0.0.1 (DNS rebinding) sends its own, and so does a proxy that keeps the
    ///   client's;
    /// - one a browser sends for a page of another site (an `Origin` that is not the server's
    ///   own).
    ///
    /// A proxy on this machine that rewrites `Host` to a loopback name and adds none of those
    /// headers cannot be told from a local client: a server behind one is started with
    /// `--no-local-admin`.
    pub(crate) fn local(&self, req: &ApiRequest) -> bool {
        req.cluster.is_none()
            && req.forwarded.is_none()
            && !req.proxied
            && self.opts.local_admin
            && Self::from_loopback(req)
            && req.host.as_deref().is_none_or(|h| web::loopback_name(web::host_name(h)))
            && req.origin.as_deref().is_none_or(|o| {
                let authority = o.split_once("://").map_or(o, |(_, a)| a);
                req.host.as_deref().is_some_and(|h| h.eq_ignore_ascii_case(authority))
            })
    }

    /// Whether the request's connection comes from a loopback address (IPv4, IPv6, or IPv4
    /// mapped into IPv6).
    fn from_loopback(req: &ApiRequest) -> bool {
        req.peer
            .as_deref()
            .and_then(|p| p.parse::<std::net::SocketAddr>().ok())
            .is_some_and(|a| a.ip().to_canonical().is_loopback())
    }

    /// [`Api::admin`] for this request: the server's models may be managed, or the request is
    /// this machine's own ([`Api::local`]).
    pub(crate) fn admin_for(&self, req: &ApiRequest) -> bool {
        self.admin() || self.local(req)
    }

    /// [`Api::key_needed`] for this request: not by this machine's own requests.
    pub(crate) fn key_needed_by(&self, req: &ApiRequest) -> bool {
        self.key_needed() && !self.local(req)
    }

    /// The management API's rules ([`web`]) for a `/v1` endpoint that reads (`write` false) or
    /// changes the server's state, after the API key was checked: on a loopback listener the
    /// `Host` must be a loopback name (DNS rebinding); changes take a JSON content type, come
    /// from the server's own origin when a browser sends one, and are refused on a non-loopback
    /// listener without an API key, unless the request is this machine's own ([`Api::local`]).
    pub(crate) fn manage(&self, req: &ApiRequest, write: bool) -> ApiResult<()> {
        if self.open()
            && let Some(h) = &req.host
            && !web::loopback_name(web::host_name(h))
        {
            return Err(ApiError::new(403, format!("Host {h:?} is not a loopback name")));
        }
        if !write {
            return Ok(());
        }
        let json_ct = req.content_type.as_deref().is_some_and(|c| c.starts_with("application/json"));
        if !json_ct && (!req.body.is_empty() || req.origin.is_some()) {
            return Err(ApiError::new(
                415,
                "this endpoint takes a JSON body (Content-Type: application/json)",
            ));
        }
        if let Some(origin) = &req.origin {
            let authority = origin.split_once("://").map_or(origin.as_str(), |(_, a)| a);
            if !req.host.as_deref().is_some_and(|h| h.eq_ignore_ascii_case(authority)) {
                return Err(ApiError::new(403, format!("cross-origin request from {origin} refused")));
            }
        }
        if !self.admin_for(req) {
            return Err(ApiError::new(403, format!("read-only: {}", self.read_only_why(req))).code("read_only"));
        }
        // (A user key's requests do not come this far: [`Api::route_user`]. Should one, it is
        // refused here.)
        if self.access(req)? == keys::Access::User {
            return Err(keys::forbidden(&format!("{} {}", req.method, req.path)));
        }
        Ok(())
    }

    /// Why this request may change nothing on a server that listens beyond its machine without
    /// an API key (403 `read_only`), with what to do about it.
    pub(crate) fn read_only_why(&self, req: &ApiRequest) -> String {
        if !self.opts.local_admin {
            return "the server has no API key, and was started with --no-local-admin, so a request from its own machine is \
                    a client's like any other: start it with --api-key KEY, or make a key on its machine with `oxinfer keys add \
                    --local`"
                .to_string();
        }
        let why = if !Self::from_loopback(req) || req.cluster.is_some() {
            "manage it from the machine itself (a request from 127.0.0.1), or start it with --api-key KEY"
        } else if req.proxied || req.forwarded.is_some() {
            "this request was passed on by a proxy or another server, and is not taken for the operator's: start it with --api-key KEY"
        } else if req.host.as_deref().is_none_or(|h| web::loopback_name(web::host_name(h))) {
            "this request comes from a page of another site"
        } else {
            "this request's Host is not a loopback name (use 127.0.0.1 or localhost), or start it with --api-key KEY"
        };
        format!("the server listens on a non-loopback address without an API key ({why})")
    }

    /// [`keys::Keys::check`], and the cluster told at once of what the check took from the
    /// store file (a key or a revocation a command of this machine wrote there).
    fn checked_key(&self, given: &str) -> Option<keys::Role> {
        let role = self.keys.check(given);
        if self.keys.news() {
            self.tell_keys();
        }
        role
    }

    /// Polls the members of the cluster now, which carries this server's keys to them.
    fn tell_keys(&self) {
        self.peers.nudge();
    }

    /// Whether a request without a key is refused: the server has its own key
    /// ([`ServerOptions::api_key`]), or it listens on a non-loopback address and has stored ones
    /// ([`ServerOptions::keys_dir`]).
    pub fn key_needed(&self) -> bool {
        self.opts.api_key.is_some() || (!self.open() && self.keys.any())
    }

    /// Whose request this is, or the 401 of one that needs a key and has none that is valid.
    ///
    /// - A cluster member's (its link's certificate, which only holders of the secret have): an
    ///   admin's.
    /// - This machine's own request ([`Api::local`]: a connection from a loopback address,
    ///   unless [`ServerOptions::local_admin`] is off) needs no key and is an admin's, whatever
    ///   the server listens on and whatever keys it has. A key it does give is what it is: a
    ///   stored user key a user's, an `oxk-...` key that is unknown or revoked refused.
    /// - With [`ServerOptions::api_key`] set, every other request needs a key: that one (an
    ///   admin's) or a stored one (its role).
    /// - Without it, a loopback listener is open and its requests are an admin's, as before; a
    ///   non-loopback one is open for inference and reads while the store is empty, and takes
    ///   no request without a stored key from the first key on. A request of this machine's
    ///   own to such a listener ([`Api::local`]) is an admin's, as on a loopback listener.
    /// - A stored key is taken for what it is wherever it is sent, a loopback listener
    ///   included, and one that is revoked or unknown is refused there too (once the store
    ///   holds a key; a client's placeholder that is not `oxk-...` is passed over as before).
    /// - A request another server forwarded for a user key ([`ApiRequest::forwarded`]) is a
    ///   user key's, whatever it arrives with.
    pub(crate) fn access(&self, req: &ApiRequest) -> ApiResult<keys::Access> {
        use keys::Access;
        // (Said to a request from this machine that is refused because of the option: without
        // it, it would have needed no key.)
        let off = if !self.opts.local_admin && Self::from_loopback(req) && req.cluster.is_none() {
            "; this server was started with --no-local-admin, so requests from its own machine need a key too"
        } else {
            ""
        };
        let refused = |why: &str| Err(ApiError::new(401, format!("{why} (Authorization: Bearer KEY){off}")).code("invalid_api_key"));
        let base = if req.cluster.is_some() {
            Access::Admin
        } else {
            let given = req.bearer();
            let own = self.opts.api_key.as_deref();
            let stored = self.keys.any();
            if own.is_some_and(|k| keys::same(given.as_bytes(), k.as_bytes())) {
                Access::Admin
            } else if let Some(role) = self.checked_key(given) {
                match role {
                    keys::Role::Admin => Access::Admin,
                    keys::Role::User => Access::User,
                }
            } else if stored && given.starts_with(keys::PREFIX) {
                return refused("invalid or missing API key");
            } else if self.local(req) {
                Access::Admin
            } else if own.is_some() {
                return refused("invalid or missing API key");
            } else if self.open() {
                Access::Admin
            } else if stored {
                return refused("this server has API keys: a request from the network needs one");
            } else {
                Access::Anonymous
            }
        };
        Ok(if req.forwarded.as_deref().is_some_and(peer::for_user) {
            Access::User
        } else {
            base
        })
    }

    /// This machine's models, as `/v1/models` entries.
    pub(crate) fn models_local_json(&self) -> Vec<Value> {
        self.models
            .list_capabilities()
            .map(|(id, kind, loaded, capabilities)| {
                let mut m = json!({
                    "id": id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "oxinfer",
                    "kind": kind.map(Kind::as_str),
                    "loaded": loaded,
                });
                self.describe_model(&mut m, &id, kind, capabilities);
                // The profiles a chat request can name as `ID@PROFILE` (docs/learning.md).
                if self.admin() && kind.is_none_or(|k| k == Kind::Chat) && m["systemone"] != true && m["runtime"] != "fermion" {
                    let profiles = self.learn.profile_names(&id);
                    if !profiles.is_empty() {
                        m["profiles"] = json!(profiles);
                    }
                }
                m
            })
            .collect()
    }

    /// `/v1/models`: this machine's models and, with peers, theirs (`nodes`: where each is
    /// listed, `local` for this machine).
    fn models_json(&self) -> Value {
        self.models_json_for(false)
    }

    fn models_json_for(&self, user: bool) -> Value {
        let mut data = self.models_local_json();
        if self.peers.any() {
            // Peers::models already coalesces remote copies, so only local IDs can overlap.
            let mut local = std::collections::HashMap::with_capacity(data.len());
            for (idx, m) in data.iter_mut().enumerate() {
                if let Some(id) = m["id"].as_str() {
                    local.insert(id.to_owned(), idx);
                }
                m["nodes"] = json!(["local"]);
                if user && m.get("lora_ids").is_some() && m["id"].as_str().and_then(|id| self.models.locally_available(id)) != Some(true) {
                    m.as_object_mut().unwrap().remove("lora_ids");
                }
            }
            for (id, entry, at) in self.peers.models(user) {
                match local.get(&id) {
                    Some(&idx) => {
                        let m = &mut data[idx];
                        peer::merge_lora_ids(m, &entry);
                        if let Some(n) = m["nodes"].as_array_mut() {
                            n.extend(at.into_iter().map(Value::String));
                        }
                    }
                    None => {
                        let mut m = entry;
                        // Older peers used different names for the same chat capabilities.
                        if let Some(caps) = m.get_mut("capabilities").and_then(Value::as_array_mut) {
                            for cap in caps {
                                match cap.as_str() {
                                    Some("completion") => *cap = json!("text"),
                                    Some("vision") => *cap = json!("image-input"),
                                    _ => {}
                                }
                            }
                        }
                        // (The peer's own figures of the model stay in `GET /v1/cluster`.)
                        if let Some(o) = m.as_object_mut() {
                            for k in [
                                "requests",
                                "forwarded",
                                "parallel",
                                "memory",
                                "source",
                                "on_disk",
                                "size",
                                "need",
                                "options",
                                "load",
                                "device",
                                "split",
                            ] {
                                o.remove(k);
                            }
                        }
                        m["nodes"] = json!(at);
                        data.push(m);
                    }
                }
            }
        }
        json!({ "object": "list", "data": data })
    }
}

/// The error of a request whose model code panicked: a split model whose other half is gone
/// (a 502, `split_unavailable`), a pass the GPU failed part of the way with no state to go
/// back to (a 500, `gpu_pass_failed`: [`crate::gpu::pass_lost`]), else a 500 with the panic's
/// message.
fn panic_error(p: Box<dyn std::any::Any + Send>) -> ApiError {
    let msg = p
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "the request's thread panicked".into());
    if msg.starts_with(crate::gpu::PASS_LOST) {
        return ApiError::new(500, format!("{msg}; send the request again")).code("gpu_pass_failed");
    }
    if msg.starts_with("split:") {
        ApiError::new(502, format!("{msg}; the model is unloaded and set up again by the next request")).code("split_unavailable")
    } else {
        ApiError::new(500, msg).code("internal_error")
    }
}

/// The event that ends a streamed response cancelled from the status page, in the endpoint's
/// format.
fn cancel_event(kind: &str, anthropic: bool) -> String {
    error_event(&activity::cancelled_error(), kind, anthropic)
}

/// The event that ends a streamed response with an error, in the endpoint's format.
pub(crate) fn error_event(e: &ApiError, kind: &str, anthropic: bool) -> String {
    if anthropic {
        format!(
            "event: error\ndata: {}\n\n",
            String::from_utf8_lossy(&openai::anthropic_error_response(e).body)
        )
    } else if kind == "image" {
        format!(
            "event: error\ndata: {}\n\n",
            json!({ "type": "error", "error": e.to_json()["error"] })
        )
    } else {
        format!("data: {}\n\ndata: [DONE]\n\n", e.to_json())
    }
}

/// The `model` a request names: its JSON body's, its form's, or its query's.
fn requested_model(req: &ApiRequest) -> Option<String> {
    #[derive(serde::Deserialize)]
    struct Named {
        model: Option<String>,
    }
    let ct = req.content_type.as_deref().unwrap_or_default();
    let m = if ct.starts_with("multipart/") {
        media::multipart(Some(ct), &req.body)
            .ok()?
            .into_iter()
            .find(|p| p.name == "model")
            .map(|p| p.text())
    } else if !req.body.is_empty() {
        serde_json::from_slice::<Named>(&req.body).ok()?.model
    } else {
        req.query_param("model")
    };
    m.filter(|m| !m.is_empty())
}

fn json_body(req: &ApiRequest) -> ApiResult<Value> {
    if let Some(ct) = &req.content_type
        && ct.starts_with("multipart/")
    {
        return Err(ApiError::new(415, "this endpoint takes a JSON body"));
    }
    let v: Value = serde_json::from_slice(&req.body).map_err(|e| ApiError::bad(format!("invalid JSON body: {e}")))?;
    if !v.is_object() {
        return Err(ApiError::bad("the body must be a JSON object"));
    }
    Ok(v)
}

/// Seconds since the epoch (the `created` fields).
pub(crate) fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default()
}

/// How often a request that waits here for its model looks for a machine that would answer it
/// sooner ([`Api::run_here`]).
const OFFLOAD_EVERY: std::time::Duration = std::time::Duration::from_millis(500);

/// `out`, keeping `guard` (the request's count on the machine that runs it) until a streamed
/// answer ends.
fn holding(out: Output, guard: Option<peer::KeyGuard>) -> Output {
    match out {
        Output::Stream { content_type, producer } => Output::Stream {
            content_type,
            producer: Box::new(move |sink| {
                let _guard = guard;
                producer(sink)
            }),
        },
        full => full,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avatar_presets_need_media() {
        for id in ["longcat-avatar", "longcat-avatar-int8", crate::longcat_avatar::AVATAR_REPO] {
            assert_eq!(ModelSpec::new(id).is_ok(), cfg!(feature = "media"), "{id}");
        }
        assert!(ModelSpec::new("kromoss-dmd2").is_ok());
    }

    #[test]
    fn model_spec_syntax() {
        let m = ModelSpec::parse("qwen=Qwen/Qwen3-0.6B,quant=q8, think=1").unwrap();
        assert_eq!((m.id.as_str(), m.source.as_str()), ("qwen", "Qwen/Qwen3-0.6B"));
        assert_eq!(m.option("quant"), Some("q8"));
        assert_eq!(m.option("think"), Some("1"));
        let m = ModelSpec::parse("org/repo:Q4_K_M").unwrap();
        assert_eq!((m.id.as_str(), m.source.as_str()), ("org/repo:Q4_K_M", "org/repo:Q4_K_M"));
        assert!(ModelSpec::parse("x=y,novalue").is_err());
        assert!(ModelSpec::parse("x=y,kind=audio").is_err());
        assert_eq!(ModelSpec::parse("x=y,kind=video").unwrap().option("kind"), Some("video"));
        assert!(ModelSpec::parse("x=y,threads=4").is_err());
        let m =
            ModelSpec::from_json(&json!({"id": "e", "model": "BAAI/bge-small-en-v1.5", "options": {"kind": "embedding", "memory_gb": 1}}))
                .unwrap();
        assert_eq!(m.option("kind"), Some("embedding"));
        assert_eq!(m.option("memory_gb"), Some("1"));
    }

    #[test]
    fn server_options() {
        let o = ServerOptions::from_pairs("model=a=x/y\nmodel=x/z,quant=q4; api_key=k; cors=*; max_body_mb=2").unwrap();
        assert_eq!(o.models.len(), 2);
        assert_eq!(o.models[1].id, "x/z");
        assert_eq!(o.api_key.as_deref(), Some("k"));
        assert_eq!(o.max_body, 2 << 20);
        let o = ServerOptions::from_json(&json!({"listen": "0.0.0.0:1", "models": ["a=b/c"], "preload": true, "workers": 4})).unwrap();
        assert_eq!((o.listen.as_str(), o.preload, o.workers), ("0.0.0.0:1", true, 4));
        assert!(ServerOptions::from_pairs("nope=1").is_err());
    }

    fn api(opts: &str) -> Arc<Api> {
        Api::new(ServerOptions::from_pairs(opts).unwrap()).unwrap()
    }

    #[test]
    fn clearing_waits_for_an_in_progress_prompt_cache_flush() {
        let dir = crate::testdir::path("clear-flush");
        let cache = dir.join("cache");
        crate::qwen::tiny::write_dense(&dir, false).unwrap();
        let api = api(&format!(
            "keys_dir=none; model=m={},device=cpu,parallel=1; prompt_cache={}",
            dir.display(),
            cache.display()
        ));
        // Finish a reply without automatically scheduling its background write yet.
        let reply = || {
            let lease = api.models.acquire_chat("m", None).unwrap();
            let mut engine = lease.engine(&[], None, None).unwrap();
            engine.config_mut().max_tokens = 1;
            engine
                .complete_cached(&"abc".repeat(40), &mut |_| crate::engine::Flow::Continue)
                .unwrap();
        };
        reply();
        // A clear that gets there first drops the pending write.
        assert_eq!(api.clear_prompt_cache(Some("m")).unwrap().entries, 0);
        api.models.flush_prompt_cache("m");
        assert_eq!(std::fs::read_dir(&cache).unwrap().count(), 0);

        reply();
        // Hold the engine run lock so the worker cannot finish before we observe it.
        let run = crate::engine::run_lock_static();
        api.flush_prompt_cache_later("m");
        let start = std::time::Instant::now();
        while api.cache_maintenance.try_write().is_ok() {
            assert!(start.elapsed().as_secs() < 10, "background flush never started");
            std::thread::yield_now();
        }
        drop(run);
        // Once the flush has started the clear must see and remove its file.
        assert_eq!(api.clear_prompt_cache(Some("m")).unwrap().entries, 1);
        assert_eq!(std::fs::read_dir(&cache).unwrap().count(), 0);
        drop(api);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A server stopped right after a response waits for the prompt-cache snapshot the
    /// response left to write: a server started on the same cache after it finds it.
    #[test]
    fn stopping_waits_for_the_prompt_cache_writes() {
        let dir = crate::testdir::path("stop-flush");
        let cache = dir.join("cache");
        crate::qwen::tiny::write_dense(&dir, false).unwrap();
        let api = api(&format!(
            "listen=127.0.0.1:0; log=0; keys_dir=none; model=m={},device=cpu,parallel=1; prompt_cache={}",
            dir.display(),
            cache.display()
        ));
        let running = http::start(api.clone()).unwrap();
        {
            let lease = api.models.acquire_chat("m", None).unwrap();
            let mut engine = lease.engine(&[], None, None).unwrap();
            engine.config_mut().max_tokens = 1;
            engine
                .complete_cached(&"abc".repeat(40), &mut |_| crate::engine::Flow::Continue)
                .unwrap();
        }
        // The write starts, and waits here until the server is stopping.
        let held = api.cache_maintenance.write().unwrap();
        api.flush_prompt_cache_later("m");
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || tx.send(running.stop().is_ok()).unwrap());
        assert!(
            rx.recv_timeout(std::time::Duration::from_millis(500)).is_err(),
            "the server stopped before its prompt-cache write"
        );
        drop(held);
        assert!(rx.recv_timeout(std::time::Duration::from_secs(60)).unwrap());
        let files = std::fs::read_dir(&cache).map_or(0, |d| d.count());
        assert!(files > 0, "no snapshot in the prompt cache");
        drop(api);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A client that closes its connection while nothing is written to it stops its
    /// generation within a moment, and frees its model's turn: a streamed reply that is a
    /// tool call (nothing of it goes out before it is whole), a reply that is not streamed,
    /// and a request that waits for its model behind another. Before, the client was found
    /// out at the next write only: the generation ran to its end (1500 tokens here) for no one.
    #[test]
    fn a_client_that_leaves_stops_its_generation() {
        use std::io::{Read, Write};
        use std::time::{Duration, Instant};
        let dir = crate::testdir::path("client-leaves");
        crate::qwen::tiny::write_dense(&dir, false).unwrap();
        let api = api(&format!(
            "keys_dir=none; update_check=0; log=0; listen=127.0.0.1:0; model=m={},device=cpu,lookup=0,parallel=1",
            dir.display()
        ));
        let running = http::start(api.clone()).unwrap();
        // Every token takes 20 ms or more (a wait that does not hear a cancel: the generation
        // is stopped by its own check, at its next token).
        *watch::lock(&api.hang) = Some(watch::Hang {
            at: watch::Point::Token,
            after: 0,
            wait: Some(Duration::from_millis(20)),
            deaf: true,
            busy: true,
        });
        let schema = json!({"type": "object", "properties": {"s": {"const": "x".repeat(1500)}}, "required": ["s"]});
        let body = |stream: bool| {
            json!({
                "model": "m", "messages": [{"role": "user", "content": "hi"}], "temperature": 0,
                "max_tokens": 2000, "stream": stream, "tool_choice": "required",
                "tools": [{"type": "function", "function": {"name": "f", "parameters": schema}}],
            })
            .to_string()
        };
        let send = |stream: bool| {
            let mut s = std::net::TcpStream::connect(running.addr()).unwrap();
            let b = body(stream);
            write!(
                s,
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}",
                b.len()
            )
            .unwrap();
            s
        };
        let wait = |what: &str, until: &dyn Fn() -> bool, limit: Duration| {
            let t0 = Instant::now();
            while !until() {
                assert!(t0.elapsed() < limit, "{what}: not within {limit:?} ({:?})", api.requests());
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        let tokens = || api.activity.tokens_total();
        // (Windows watches only a streamed body: `http::client_probe`.)
        for stream in [true, false].into_iter().filter(|&s| s || !cfg!(windows)) {
            let base = tokens();
            let mut s = send(stream);
            if stream {
                // The stream started (its head went out): the client then reads nothing more.
                s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
                let mut head = [0u8; 12];
                s.read_exact(&mut head).unwrap();
                assert_eq!(&head, b"HTTP/1.1 200");
            }
            wait("tokens", &|| tokens() >= base + 10, Duration::from_secs(60));
            drop(s);
            let left = tokens();
            wait("the request ends", &|| api.requests().is_empty(), Duration::from_secs(15));
            let after = tokens() - left;
            assert!(after < 100, "stream {stream}: {after} tokens after the client left");
        }
        // One request runs, the next waits for the model and leaves: it is gone at once.
        if !cfg!(windows) {
            let first = send(false);
            wait("tokens", &|| api.requests().len() == 1 && tokens() > 0, Duration::from_secs(60));
            let second = send(false);
            wait("the second request", &|| api.requests().len() == 2, Duration::from_secs(60));
            drop(second);
            wait("the second request ends", &|| api.requests().len() == 1, Duration::from_secs(5));
            drop(first);
            wait("the first request ends", &|| api.requests().is_empty(), Duration::from_secs(15));
        }
        *watch::lock(&api.hang) = None;
        running.stop().unwrap();
        drop(api);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn routing_and_errors() {
        let a = api("model=m=/nonexistent/model; api_key=secret; log=0");
        let r = a.handle(&ApiRequest::new("GET", "/v1/models", None, vec![])).collect();
        assert_eq!(r.status, 401);
        let v: Value = serde_json::from_slice(&r.body).unwrap();
        assert_eq!(v["error"]["type"], "authentication_error");
        let auth = |r: ApiRequest| r.with_authorization("Bearer secret");
        let r = a.handle(&auth(ApiRequest::new("GET", "/v1/models", None, vec![]))).collect();
        assert_eq!(r.status, 200);
        let v: Value = serde_json::from_slice(&r.body).unwrap();
        assert_eq!(v["data"][0]["id"], "m");
        // Without the /v1 prefix too.
        let r = a.handle(&auth(ApiRequest::new("GET", "/models/m", None, vec![]))).collect();
        assert_eq!(r.status, 200);
        let r = a.handle(&auth(ApiRequest::new("GET", "/v1/models/x", None, vec![]))).collect();
        assert_eq!(r.status, 404);
        let r = a
            .handle(&auth(ApiRequest::new("GET", "/v1/chat/completions", None, vec![])))
            .collect();
        assert_eq!(r.status, 405);
        let r = a.handle(&auth(ApiRequest::post_json("/v1/chat/completions", "{"))).collect();
        assert_eq!(r.status, 400);
        let unknown = r#"{"model": "other", "messages": [{"role": "user", "content": "hi"}]}"#;
        let r = a.handle(&auth(ApiRequest::post_json("/v1/chat/completions", unknown))).collect();
        assert_eq!(r.status, 404);
        let v: Value = serde_json::from_slice(&r.body).unwrap();
        assert_eq!(v["error"]["code"], "model_not_found");
        let r = a.handle(&ApiRequest::new("GET", "/health", None, vec![])).collect();
        assert_eq!(r.status, 200);
        // The degraded-mode flag and its reasons (`gpu::warnings`).
        let v: Value = serde_json::from_slice(&r.body).unwrap();
        assert_eq!(v["status"], "ok");
        assert_eq!(v["degraded"], Value::Bool(crate::gpu::degraded()));
        assert!(v["warnings"].is_array());
    }
}
