//! oxinfer in the browser (and Deno), behind the `web` feature: the library built as a plain
//! C-ABI WebAssembly module (`cargo build-web`), no bindgen. The host
//! registers the model files in the module's virtual filesystem, then drives a chat session token
//! by token. GPU work goes the other way: the module imports `gpu_*` functions that the host
//! implements with WebGPU, and the host wraps them with JSPI (`WebAssembly.Suspending`) so the
//! synchronous `Backend::matmul` call can wait for the asynchronous buffer readback.
//!
//! # Safety
//! The exports taking pointers are `unsafe`: the host must pass pointers into this module's memory
//! that are valid for the lengths given (strings and buffers from `web_alloc`), and `*mut usize`
//! out-parameters must point at writable module memory. `web/src/lib/oxinfer.js` upholds this.
//!
//! ABI: strings are (ptr, len) UTF-8 in module memory; buffers for the host are allocated with
//! `web_alloc` and must be freed with `web_free`. Functions returning `i32` use `< 0` for errors
//! (the message is available through `web_last_error`).
#![allow(clippy::missing_safety_doc)] // the contract is documented once above

mod webgpu;

use crate::chat::{ChatFormat, GemmaChat, QwenChat};
use crate::generate::TextStream;
use crate::model::{Model, Quant, Session};
use crate::qwen::{QwenModel, QwenSession};
use crate::sampler::Sampler;
use crate::sd::named::{self, SdModel};
use crate::tokenizer::Tokenizer;
use crate::{config, fsx, quant::PageVec, safetensors};
use anyhow::{Result, anyhow, bail};
use std::cell::RefCell;
use std::path::Path;

#[link(wasm_import_module = "env")]
unsafe extern "C" {
    fn host_log(ptr: *const u8, len: usize);
    fn host_random(ptr: *mut u8, len: usize);
}

/// `getrandom` custom backend (selected with `--cfg getrandom_backend="custom"` in
/// `.cargo/config.toml`): the tokenizer's hash maps seed from it.
#[unsafe(no_mangle)]
unsafe extern "Rust" fn __getrandom_v03_custom(dest: *mut u8, len: usize) -> Result<(), getrandom::Error> {
    unsafe { host_random(dest, len) };
    Ok(())
}

pub(crate) fn log(s: &str) {
    unsafe { host_log(s.as_ptr(), s.len()) }
}

enum Lm {
    Gemma(Box<Model<'static>>, Session),
    Qwen(Box<QwenModel<'static>>, QwenSession, &'static QwenChat),
}

impl Lm {
    fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
        match self {
            Lm::Gemma(m, s) => m.forward(s, tokens),
            Lm::Qwen(m, s, _) => m.forward(s, tokens),
        }
    }
    fn reset(&mut self) {
        match self {
            Lm::Gemma(m, s) => *s = m.new_session(),
            Lm::Qwen(m, s, _) => *s = m.new_session(),
        }
    }
    fn fmt(&self) -> &'static dyn ChatFormat {
        match self {
            Lm::Gemma(m, _) if m.cfg.glimmer => &crate::chat::GlimmerChat,
            Lm::Gemma(m, _) if m.cfg.gemma3 => &crate::chat::Gemma3Chat,
            Lm::Gemma(..) => &GemmaChat,
            Lm::Qwen(.., f) => *f,
        }
    }
}

struct Engine {
    lm: Lm,
    tok: Tokenizer,
    eos: Vec<u32>,
    sampler: Sampler,
    prefill_chunk: usize,
    /// Logits for the next token (after a prefill or a step), empty when the turn has ended.
    logits: Vec<f32>,
    /// Tokens generated in the current turn.
    out: Vec<u32>,
    turns: usize,
    max_tokens: usize,
    think: bool,
    /// Scratch for strings handed to the host (kept alive until the next call).
    text: String,
    /// Tools declared to the model at the start of each conversation (`web_set_tools`).
    tools: Vec<crate::tools::ToolSpec>,
    /// The reply's text so far ([`Engine::decoded`]): its stream (None until the reply's first
    /// look), the text it gave, and the tokens it has read.
    stream: Option<TextStream>,
    shown: String,
    streamed: usize,
    /// `web_set_no_repeat_ngram`: no n-gram of this many tokens twice (0: off).
    no_repeat_ngram: usize,
    /// Every token of the conversation (fed and generated), for the n-gram ban.
    history: Vec<u32>,
}

thread_local! {
    static ENGINE: RefCell<Option<Engine>> = const { RefCell::new(None) };
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn set_error(e: &anyhow::Error) -> i32 {
    let msg = format!("{e:#}");
    log(&format!("[error] {msg}"));
    LAST_ERROR.with(|l| *l.borrow_mut() = msg);
    -1
}

unsafe fn str_arg<'a>(ptr: *const u8, len: usize) -> &'a str {
    std::str::from_utf8(unsafe { std::slice::from_raw_parts(ptr, len) }).unwrap_or("")
}

/// Panics are reported to the host console (the module itself aborts).
fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| log(&format!("[panic] {info}"))));
}

// ---- memory -------------------------------------------------------------------------------------

/// Allocates `len` bytes (page-aligned, so the buffer can later be registered as a file).
#[unsafe(no_mangle)]
pub extern "C" fn web_alloc(len: usize) -> *mut u8 {
    let v = PageVec::<u64>::zeroed(len.div_ceil(8).max(1));
    let p = v.as_ptr() as *mut u8;
    std::mem::forget(v);
    p
}

/// Frees a buffer from `web_alloc` that was not handed to `web_put_file`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        drop(unsafe { PageVec::<u64>::from_raw(ptr as *mut u64, len.div_ceil(8).max(1)) });
    }
}

/// Registers the buffer (from `web_alloc`, `len` valid bytes) as file `path` in the virtual
/// filesystem; the module takes ownership.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_put_file(path: *const u8, path_len: usize, ptr: *mut u8, len: usize) {
    let path = unsafe { str_arg(path, path_len) }.to_string();
    let v = unsafe { PageVec::<u64>::from_raw(ptr as *mut u64, len.div_ceil(8).max(1)) };
    fsx::put(&path, v, len);
}

/// Registers file `path` as kept by the host (`len` bytes, read through `host_read(id, ...)`):
/// used for lookup-table shards (`*-tables.safetensors`) so they do not count against the 4 GiB
/// of module memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_put_host_file(path: *const u8, path_len: usize, id: u32, len: f64) -> i32 {
    let path = unsafe { str_arg(path, path_len) }.to_string();
    if len > usize::MAX as f64 {
        return set_error(&anyhow!("{path}: {len} bytes is too large for a host file in wasm32"));
    }
    fsx::put_host(&path, fsx::HostFile { id, len: len as usize });
    0
}

// ---- model --------------------------------------------------------------------------------------

/// Loads the model in directory `dir` of the virtual filesystem. `quant`: 0 bf16, 1 q8, 2 q4.
/// `gpu`: non-zero to use the host's WebGPU implementation for prefill matmuls.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_load(dir: *const u8, dir_len: usize, quant: u32, gpu: u32, prefill_chunk: u32) -> i32 {
    install_panic_hook();
    let dir = unsafe { str_arg(dir, dir_len) }.to_string();
    match load(Path::new(&dir), quant, gpu != 0, prefill_chunk as usize) {
        Ok(e) => {
            ENGINE.with(|g| *g.borrow_mut() = Some(e));
            0
        }
        Err(e) => set_error(&e),
    }
}

fn load(dir: &Path, quant: u32, gpu: bool, prefill_chunk: usize) -> Result<Engine> {
    let quant = match quant {
        0 => Quant::Bf16,
        1 => Quant::Q8,
        2 => Quant::Q4,
        q => bail!("unknown quant {q}"),
    };
    if gpu {
        webgpu::install();
    }
    let t0 = crate::clock::Instant::now();
    let model_type = config::model_type(dir)?;
    let eos = config::load_eos_ids(dir);
    let mut tok = Tokenizer::from_bytes(fsx::read(&dir.join("tokenizer.json"))?).map_err(|e| anyhow!("tokenizer: {e}"))?;
    // As `engine::load_tokenizer`: the added tokens only `tokenizer_config.json` lists.
    if let Some(cfg) = fsx::read(&dir.join("tokenizer_config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
    {
        tok.add_config_tokens(&cfg);
    }
    let files: &'static safetensors::ModelFiles = Box::leak(Box::new(safetensors::ModelFiles::open(dir, true)?));
    let lm = if model_type.starts_with("qwen3") {
        let cfg = config::QwenConfig::load(dir)?;
        let m = QwenModel::load(cfg, files, quant)?;
        let s = m.new_session();
        Lm::Qwen(Box::new(m), s, QwenChat::for_model(dir))
    } else {
        let cfg = config::TextConfig::load(dir)?;
        let m = Model::load(cfg, files, quant)?;
        let s = m.new_session();
        Lm::Gemma(Box::new(m), s)
    };
    let (layers, hidden, streamed, stored) = match &lm {
        Lm::Gemma(m, _) => (m.cfg.num_hidden_layers, m.cfg.hidden_size, m.streamed_bytes(), m.quant),
        Lm::Qwen(m, ..) => (m.cfg.num_hidden_layers, m.cfg.hidden_size, m.streamed_bytes(), m.quant),
    };
    let _ = quant;
    files.release_unused_host_files();
    let eos = crate::chat::with_turn_end(lm.fmt(), &tok, eos);
    log(&format!(
        "[loaded {model_type}: {layers} layers, hidden {hidden}, {:.2} GB checkpoint, {stored:?} weights{} streaming {:.2} GB/token, device {}, {:.2}s]",
        files.total_bytes() as f64 / 1e9,
        if files.is_mlx() {
            " (MLX)"
        } else if Quant::stored(files).is_some() {
            " (pre-quantized)"
        } else {
            ""
        },
        streamed as f64 / 1e9,
        crate::gpu::active().map(|b| b.name().to_string()).unwrap_or_else(|| "cpu".into()),
        t0.elapsed().as_secs_f64()
    ));
    Ok(Engine {
        lm,
        tok,
        eos,
        sampler: Sampler::new(0.0, 0, 1.0, 0),
        // Each GPU batch costs a host round trip, so larger chunks amortize better there.
        prefill_chunk: if prefill_chunk != 0 {
            prefill_chunk
        } else if crate::gpu::active().is_some() {
            512
        } else {
            256
        },
        logits: Vec::new(),
        out: Vec::new(),
        turns: 0,
        max_tokens: 0,
        think: false,
        text: String::new(),
        tools: Vec::new(),
        stream: None,
        shown: String::new(),
        streamed: 0,
        no_repeat_ngram: 0,
        history: Vec::new(),
    })
}

/// Sampling settings for the following turns.
#[unsafe(no_mangle)]
pub extern "C" fn web_set_sampling(temperature: f32, top_k: u32, top_p: f32, seed: u64) {
    ENGINE.with(|g| {
        if let Some(e) = g.borrow_mut().as_mut() {
            e.sampler = Sampler::new(temperature, top_k as usize, top_p, seed);
        }
    });
}

/// Bans repeated n-grams of `n` tokens in the following replies, the conversation's tokens
/// included (transformers' `no_repeat_ngram_size`; 0: off).
#[unsafe(no_mangle)]
pub extern "C" fn web_set_no_repeat_ngram(n: u32) {
    ENGINE.with(|g| {
        if let Some(e) = g.borrow_mut().as_mut() {
            e.no_repeat_ngram = n as usize;
        }
    });
}

/// Starts a new conversation (drops the KV cache).
#[unsafe(no_mangle)]
pub extern "C" fn web_reset() {
    ENGINE.with(|g| {
        if let Some(e) = g.borrow_mut().as_mut() {
            e.lm.reset();
            e.history.clear();
            e.turns = 0;
            e.logits.clear();
            e.out.clear();
            e.new_reply();
        }
    });
}

/// Adds a user turn (and, on the first turn, the optional system prompt), runs the prefill and
/// returns the number of prompt tokens processed. Then call `web_next` until it returns -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_chat_turn(
    user: *const u8,
    user_len: usize,
    system: *const u8,
    system_len: usize,
    think: u32,
    max_tokens: u32,
) -> i32 {
    let user = unsafe { str_arg(user, user_len) }.to_string();
    let system = if system.is_null() || system_len == 0 {
        None
    } else {
        Some(unsafe { str_arg(system, system_len) }.to_string())
    };
    ENGINE.with(|g| {
        let mut g = g.borrow_mut();
        let Some(e) = g.as_mut() else {
            return set_error(&anyhow!("no model loaded"));
        };
        match e.chat_turn(&user, system.as_deref(), think != 0, max_tokens as usize) {
            Ok(n) => n as i32,
            Err(err) => set_error(&err),
        }
    })
}

impl Engine {
    fn chat_turn(&mut self, user: &str, system: Option<&str>, think: bool, max_tokens: usize) -> Result<usize> {
        let fmt = self.lm.fmt();
        let user = crate::chat::Prompt::literal(user);
        let prompt = if self.turns == 0 {
            fmt.first_turn_prompt(system, think, &self.tools, &user)
        } else if !self.out.is_empty() {
            // The previous reply ended (with or without its stop token); close the model turn.
            fmt.end_of_model_turn_prompt().with(&fmt.user_turn_prompt(&user, think))
        } else {
            fmt.user_turn_prompt(&user, think)
        };
        let ids = prompt.encode(&self.tok)?;
        self.out.clear();
        self.new_reply();
        self.logits.clear();
        self.feed(&ids);
        self.turns += 1;
        self.max_tokens = max_tokens;
        self.think = think;
        Ok(ids.len())
    }

    /// Samples the next token and runs it through the model; None when the turn is over.
    fn next(&mut self) -> Option<u32> {
        if self.logits.is_empty() || self.out.len() >= self.max_tokens {
            self.logits.clear();
            return None;
        }
        let id = self.sampler.sample(&self.logits);
        self.history.push(id);
        if self.eos.contains(&id) {
            // Keep it in `out` so the next turn knows the model turn is closed, but do not emit it.
            self.out.push(id);
            self.logits.clear();
            return None;
        }
        self.out.push(id);
        self.logits = self.lm.forward(&[id]);
        Some(id)
    }

    /// The visible reply, its reasoning and its text (as the CLI prints it, without special
    /// tokens): up to its tool calls, which open outside the reasoning only (a call the model
    /// writes in its reasoning is reasoning, as the engine reads it).
    fn decoded(&mut self) -> String {
        let end = self.out.len() - usize::from(self.out.last().is_some_and(|t| self.eos.contains(t)));
        let (fmt, think, tok, tools) = (self.lm.fmt(), self.think, &self.tok, &self.tools);
        // (With the declared tools: Llama 3's calls, bare JSON, are not shown, as the engine.)
        let stream = self
            .stream
            .get_or_insert_with(|| TextStream::new(fmt, think, tok).with_tools(tools));
        while self.streamed < end {
            self.streamed += 1;
            stream.on_token(self.out[self.streamed - 1]);
            self.shown.push_str(&stream.delta(tok, &self.out[..self.streamed], false));
        }
        if self.logits.is_empty() {
            // (The reply ended: what is held for the next token goes out.)
            self.shown.push_str(&stream.delta(tok, &self.out[..end], true));
        }
        self.shown.clone()
    }

    /// A reply (segment) begins: [`Engine::decoded`] reads it from its start.
    fn new_reply(&mut self) {
        (self.stream, self.streamed) = (None, 0);
        self.shown.clear();
    }

    /// Tool calls in the reply that just ended (not in its reasoning).
    fn tool_calls(&self) -> Vec<crate::tools::ToolCall> {
        let fmt = self.lm.fmt();
        TextStream::new(fmt, self.think, &self.tok)
            .tool_calls(fmt, &self.tok, &self.out, &self.tools)
            .unwrap_or_default()
    }

    /// Feeds tool results after a reply that ended on its calls; generation then continues
    /// (`web_next`) with a new reply segment. Returns the number of tokens fed.
    fn tool_results(&mut self, results: &[crate::tools::ToolResult]) -> Result<usize> {
        let ids = self.lm.fmt().tool_results_prompt(results, self.think).encode(&self.tok)?;
        self.out.clear();
        self.new_reply();
        self.logits.clear();
        self.feed(&ids);
        Ok(ids.len())
    }

    /// Runs `ids` through the model; with the n-gram ban, the sampler then bans the n-grams of
    /// the conversation so far.
    fn feed(&mut self, ids: &[u32]) {
        for c in ids.chunks(self.prefill_chunk) {
            self.logits = self.lm.forward(c);
        }
        self.history.extend_from_slice(ids);
        let guide = (self.no_repeat_ngram > 0).then(|| {
            Box::new(crate::sampler::NoRepeatNgram::new(self.no_repeat_ngram, &self.history, None)) as Box<dyn crate::sampler::TokenFilter>
        });
        self.sampler.set_guide(guide, None);
    }
}

/// Declares tools for the next conversation: a JSON array of `{name, description, parameters}`
/// (parameters as a JSON schema object). An empty array removes them.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_set_tools(json: *const u8, len: usize) -> i32 {
    let json = unsafe { str_arg(json, len) };
    let tools: Vec<crate::tools::ToolSpec> = match serde_json::from_str(json) {
        Ok(t) => t,
        Err(e) => return set_error(&anyhow!("tools: {e}")),
    };
    ENGINE.with(|g| match g.borrow_mut().as_mut() {
        Some(e) => {
            e.tools = tools;
            0
        }
        None => set_error(&anyhow!("no model loaded")),
    })
}

/// The tool calls of the reply that just ended, as a JSON array of `{name, arguments}` (pointer;
/// length to `*len`; `[]` when there are none).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_tool_calls(len: *mut usize) -> *const u8 {
    ENGINE.with(|g| {
        let mut g = g.borrow_mut();
        match g.as_mut() {
            Some(e) => {
                e.text = serde_json::to_string(&e.tool_calls()).unwrap_or_else(|_| "[]".into());
                unsafe { *len = e.text.len() };
                e.text.as_ptr()
            }
            None => {
                unsafe { *len = 0 };
                std::ptr::null()
            }
        }
    })
}

/// Feeds the results of those calls (a JSON array of `{name, content}`) and prepares the next
/// reply segment; then call `web_next` again. Returns the number of tokens fed, or < 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_tool_results(json: *const u8, len: usize) -> i32 {
    let json = unsafe { str_arg(json, len) };
    let results: Vec<crate::tools::ToolResult> = match serde_json::from_str(json) {
        Ok(r) => r,
        Err(e) => return set_error(&anyhow!("tool results: {e}")),
    };
    ENGINE.with(|g| match g.borrow_mut().as_mut() {
        Some(e) => match e.tool_results(&results) {
            Ok(n) => n as i32,
            Err(err) => set_error(&err),
        },
        None => set_error(&anyhow!("no model loaded")),
    })
}

/// Generates one token: returns its id, or -1 when the reply is complete (stop token or limit).
#[unsafe(no_mangle)]
pub extern "C" fn web_next() -> i32 {
    ENGINE.with(|g| g.borrow_mut().as_mut().and_then(|e| e.next()).map(|t| t as i32).unwrap_or(-1))
}

/// The reply so far, decoded (valid until the next call into the module); returns the pointer,
/// the length goes to `*len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_text(len: *mut usize) -> *const u8 {
    ENGINE.with(|g| {
        let mut g = g.borrow_mut();
        match g.as_mut() {
            Some(e) => {
                e.text = e.decoded();
                unsafe { *len = e.text.len() };
                e.text.as_ptr()
            }
            None => {
                unsafe { *len = 0 };
                std::ptr::null()
            }
        }
    })
}

/// Last error message (pointer; length to `*len`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_last_error(len: *mut usize) -> *const u8 {
    LAST_ERROR.with(|l| {
        let l = l.borrow();
        unsafe { *len = l.len() };
        l.as_ptr()
    })
}

/// Number of tokens generated in the current turn.
#[unsafe(no_mangle)]
pub extern "C" fn web_generated() -> u32 {
    ENGINE.with(|g| {
        g.borrow()
            .as_ref()
            .map(|e| e.out.iter().filter(|t| !e.eos.contains(t)).count() as u32)
            .unwrap_or(0)
    })
}

/// GPU statistics line (pointer; length to `*len`), empty without a GPU backend.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_gpu_stats(len: *mut usize) -> *const u8 {
    ENGINE.with(|g| {
        let mut g = g.borrow_mut();
        match g.as_mut() {
            Some(e) => {
                e.text = crate::gpu::active().and_then(|b| b.stats()).unwrap_or_default();
                unsafe { *len = e.text.len() };
                e.text.as_ptr()
            }
            None => {
                unsafe { *len = 0 };
                std::ptr::null()
            }
        }
    })
}

// ---- image generation (Stable Diffusion) -------------------------------------------------------

#[link(wasm_import_module = "env")]
unsafe extern "C" {
    /// Called after each denoising step.
    fn host_progress(step: u32, total: u32);
}

struct SdState {
    pipe: SdModel,
    /// The image (and mask) the next generation edits (`web_sd_set_input`).
    edit: Option<crate::sd::EditInput>,
    image: Vec<u8>,
    width: u32,
    height: u32,
    check: String,
}

thread_local! {
    static SD: RefCell<Option<SdState>> = const { RefCell::new(None) };
}

/// Loads the diffusers pipeline in directory `dir` of the virtual filesystem (its `.safetensors`
/// files are best registered with `web_put_host_file`: weights are converted on load, so the
/// files never need to be in module memory). `gpu` non-zero uses the host's WebGPU. `loras`:
/// LoRA files to merge, one `PATH[:SCALE]` per line (empty for none).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_sd_load(dir: *const u8, dir_len: usize, gpu: u32, loras: *const u8, loras_len: usize) -> i32 {
    unsafe { web_sd_load_with_loras(dir, dir_len, gpu, loras, loras_len, std::ptr::null(), 0, 0) }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Registration {
    id: String,
    path: String,
}

/// As `web_sd_load`, also registering selectable adapters. `adapters` is a JSON array of
/// {id, path} pairs. Unlike the fixed merge, a cache miss reopens each adapter, so the host
/// must register it with `web_put_host_file`. `cache` counts warm blends (0 releases each).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_sd_load_with_loras(
    dir: *const u8,
    dir_len: usize,
    gpu: u32,
    loras: *const u8,
    loras_len: usize,
    adapters: *const u8,
    adapters_len: usize,
    cache: usize,
) -> i32 {
    install_panic_hook();
    let dir = unsafe { str_arg(dir, dir_len) }.to_string();
    let loras = if loras_len == 0 { "" } else { unsafe { str_arg(loras, loras_len) } };
    let adapters = if adapters_len == 0 {
        "[]"
    } else {
        unsafe { str_arg(adapters, adapters_len) }
    };
    let t0 = crate::clock::Instant::now();
    let load = || -> Result<SdModel> {
        let fixed = loras
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| crate::sd::lora::LoraSpec::parse(l.trim()))
            .collect::<Result<Vec<_>>>()?;
        let files: Vec<Registration> = serde_json::from_str(adapters)?;
        let keys: Vec<_> = files.iter().map(|f| format!("lora.{}", f.id)).collect();
        let options = keys.iter().zip(&files).map(|(k, f)| (k.as_str(), f.path.as_str()));
        named::check_registrations(options.chain([("lora_cache", cache.to_string().as_str())]))?;
        for f in &files {
            if fsx::host_file(Path::new(&f.path)).is_none() {
                bail!("register LoRA {} with putHostFile so it can be read again", f.id)
            }
        }
        if gpu != 0 {
            webgpu::install();
        }
        let files = files.into_iter().map(|f| (f.id, f.path.into())).collect();
        SdModel::from_files(Path::new(&dir), &fixed, files, cache, &mut |line| log(&format!("[lora: {line}]")))
    };
    match load() {
        Ok(pipe) => {
            log(&format!(
                "[loaded diffusion pipeline in {:.1}s{}; device {}]",
                t0.elapsed().as_secs_f64(),
                if pipe.base().turbo { ", turbo" } else { "" },
                crate::gpu::active().map(|b| b.name().to_string()).unwrap_or_else(|| "cpu".into())
            ));
            SD.with(|s| {
                *s.borrow_mut() = Some(SdState {
                    pipe,
                    edit: None,
                    image: Vec::new(),
                    width: 0,
                    height: 0,
                    check: String::new(),
                })
            });
            0
        }
        Err(e) => set_error(&e),
    }
}

/// Whether the loaded pipeline accepts SDXL size conditioning. Keep the
/// original five-float defaults buffer compatible with older clients.
#[unsafe(no_mangle)]
pub extern "C" fn web_sd_is_xl() -> u32 {
    SD.with(|s| u32::from(s.borrow().as_ref().is_some_and(|st| st.pipe.base().is_xl())))
}

#[unsafe(no_mangle)]
pub extern "C" fn web_sd_size_multiple() -> u32 {
    SD.with(|s| s.borrow().as_ref().map_or(0, |st| st.pipe.base().size_multiple() as u32))
}

#[unsafe(no_mangle)]
pub extern "C" fn web_sd_hires_supported() -> u32 {
    SD.with(|s| u32::from(s.borrow().as_ref().is_some_and(|st| st.pipe.base().hires_supported())))
}

#[unsafe(no_mangle)]
pub extern "C" fn web_sd_clip_skip_max() -> u32 {
    SD.with(|s| s.borrow().as_ref().and_then(|st| st.pipe.base().clip_skip_max()).unwrap_or(0) as u32)
}

/// Defaults for the loaded pipeline into `out[0..5]`: image side, steps, guidance, turbo (0/1),
/// and what an input image does: 0 image-to-image (a mask: inpainting by blending), 1 inpainting
/// (an inpainting UNet: needs an image and a mask), 2 instruction edits (InstructPix2Pix).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_sd_defaults(out: *mut f32) -> i32 {
    SD.with(|s| match s.borrow().as_ref() {
        Some(st) => {
            let pipe = st.pipe.base();
            let kind = match pipe.edit_kind(true).or_else(|_| pipe.edit_kind(false)) {
                Ok(crate::sd::EditKind::Inpaint) => 1.0,
                Ok(crate::sd::EditKind::Instruct) => 2.0,
                _ => 0.0,
            };
            let v = [
                pipe.default_size() as f32,
                if pipe.turbo { 1.0 } else { 25.0 },
                if pipe.turbo { 0.0 } else { 7.5 },
                pipe.turbo as u8 as f32,
                kind,
            ];
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), out, 5) };
            0
        }
        None => set_error(&anyhow!("no image model loaded")),
    })
}

/// Sets the image the following generations edit: RGB8 `w` x `h` (`rgb` null clears it), an
/// optional mask (`mask` null for none: RGB8 `mw` x `mh`, white = repaint), the strength
/// (image-to-image / inpainting; 0 or less for the default) and the image guidance
/// (InstructPix2Pix; 0 or less for the default).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn web_sd_set_input(
    rgb: *const u8,
    w: u32,
    h: u32,
    mask: *const u8,
    mw: u32,
    mh: u32,
    strength: f32,
    image_guidance: f32,
) -> i32 {
    let img = |p: *const u8, w: u32, h: u32| crate::video::RgbImage {
        width: w as usize,
        height: h as usize,
        data: unsafe { std::slice::from_raw_parts(p, w as usize * h as usize * 3) }.to_vec(),
    };
    let edit = (!rgb.is_null() && w > 0 && h > 0).then(|| {
        let mut e = crate::sd::EditInput::new(img(rgb, w, h));
        if !mask.is_null() && mw > 0 && mh > 0 {
            e = e.with_mask(img(mask, mw, mh));
        }
        e.strength = (strength > 0.0).then_some(strength);
        e.image_guidance = (image_guidance > 0.0).then_some(image_guidance);
        e
    });
    SD.with(|s| match s.borrow_mut().as_mut() {
        Some(st) => {
            st.edit = edit;
            0
        }
        None => set_error(&anyhow!("no image model loaded")),
    })
}

/// Generates an image (an edit of the `web_sd_set_input` image when one is set; `width` /
/// `height` 0 then pick the size from it); read it with `web_sd_image`. `sampler`: 0 Euler,
/// 1 Euler ancestral.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn web_sd_generate(
    prompt: *const u8,
    prompt_len: usize,
    negative: *const u8,
    negative_len: usize,
    steps: u32,
    guidance: f32,
    seed: f64,
    width: u32,
    height: u32,
    sampler: u32,
) -> i32 {
    unsafe {
        web_sd_generate_with_loras(
            prompt,
            prompt_len,
            negative,
            negative_len,
            steps,
            guidance,
            seed,
            width,
            height,
            sampler,
            std::ptr::null(),
            0,
        )
    }
}

/// As `web_sd_generate` with an ordered JSON array of {id, scale} for this call only.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn web_sd_generate_with_loras(
    prompt: *const u8,
    prompt_len: usize,
    negative: *const u8,
    negative_len: usize,
    steps: u32,
    guidance: f32,
    seed: f64,
    width: u32,
    height: u32,
    sampler: u32,
    loras: *const u8,
    loras_len: usize,
) -> i32 {
    let selected: Vec<named::Selection> = if loras_len == 0 {
        Vec::new()
    } else {
        match serde_json::from_str(unsafe { str_arg(loras, loras_len) }) {
            Ok(list) => list,
            Err(e) => return set_error(&e.into()),
        }
    };
    let prompt = unsafe { str_arg(prompt, prompt_len) }.to_string();
    let negative = if negative.is_null() {
        String::new()
    } else {
        unsafe { str_arg(negative, negative_len) }.to_string()
    };
    sd_generate(SdRequest {
        prompt,
        negative,
        steps,
        guidance,
        seed,
        width,
        height,
        sampler: if sampler == 0 { "euler" } else { "euler_a" }.into(),
        clip_skip: None,
        hires_fix: None,
        hires_scale: None,
        hires_steps: None,
        hires_strength: None,
        prompt_syntax: String::new(),
        original_size: None,
        crops_coords_top_left: None,
        target_size: None,
        negative_original_size: None,
        negative_crops_coords_top_left: None,
        negative_target_size: None,
        image_guidance: None,
        loras: selected,
    })
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SdRequest {
    clip_skip: Option<usize>,
    hires_fix: Option<bool>,
    hires_scale: Option<f64>,
    hires_steps: Option<usize>,
    hires_strength: Option<f32>,
    prompt: String,
    #[serde(default)]
    negative: String,
    steps: u32,
    guidance: f32,
    seed: f64,
    width: u32,
    height: u32,
    sampler: String,
    #[serde(default)]
    prompt_syntax: String,
    original_size: Option<(usize, usize)>,
    crops_coords_top_left: Option<(usize, usize)>,
    target_size: Option<(usize, usize)>,
    negative_original_size: Option<(usize, usize)>,
    negative_crops_coords_top_left: Option<(usize, usize)>,
    negative_target_size: Option<(usize, usize)>,
    image_guidance: Option<f32>,
    #[serde(default)]
    loras: Vec<named::Selection>,
}

/// As `web_sd_generate`, with one JSON object for the parameters. `sampler` and
/// `prompt_syntax` use the CLI names. An explicit `image_guidance` (including 0)
/// overrides the InstructPix2Pix input's default for just this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_sd_generate_request(json: *const u8, len: usize) -> i32 {
    match serde_json::from_str(unsafe { str_arg(json, len) }) {
        Ok(request) => sd_generate(request),
        Err(e) => set_error(&e.into()),
    }
}

fn sd_generate(r: SdRequest) -> i32 {
    use crate::sd::{EditKind, compel::PromptSyntax, sched::Sampler};
    if let Err(e) = named::validate(&r.loras) {
        return set_error(&e);
    }
    let Some(sampler) = Sampler::parse(&r.sampler) else {
        return set_error(&anyhow!("unknown sampler {:?} ({})", r.sampler, Sampler::NAMES));
    };
    let Some(prompt_syntax) = PromptSyntax::parse(&r.prompt_syntax) else {
        return set_error(&anyhow!("unknown prompt_syntax {:?} ({})", r.prompt_syntax, PromptSyntax::NAMES));
    };
    if r.image_guidance.is_some_and(|v| !v.is_finite() || v < 0.) {
        return set_error(&anyhow!("image_guidance must be finite and nonnegative"));
    }
    SD.with(|s| {
        let mut s = s.borrow_mut();
        let Some(st) = s.as_mut() else {
            return set_error(&anyhow!("no image model loaded"));
        };
        let hires_fix = match crate::sd::HiresFix::resolve(r.hires_fix, r.hires_scale, r.hires_steps, r.hires_strength) {
            Ok(h) => h,
            Err(e) => return set_error(&e),
        };
        let params = crate::sd::Params {
            clip_skip: r.clip_skip.unwrap_or(1),
            hires_fix,
            prompt: r.prompt,
            negative: r.negative,
            steps: r.steps.max(1) as usize,
            guidance: r.guidance,
            seed: r.seed as u64,
            width: r.width as usize,
            height: r.height as usize,
            original_size: r.original_size,
            crops_coords_top_left: r.crops_coords_top_left,
            target_size: r.target_size,
            negative_original_size: r.negative_original_size,
            negative_crops_coords_top_left: r.negative_crops_coords_top_left,
            negative_target_size: r.negative_target_size,
            sampler,
            prompt_syntax,
        };
        if r.image_guidance.is_some()
            && !st
                .edit
                .as_ref()
                .is_some_and(|e| matches!(st.pipe.base().edit_kind(e.mask.is_some()), Ok(EditKind::Instruct)))
        {
            return set_error(&anyhow!(
                "image_guidance requires an InstructPix2Pix edit with an image and no mask"
            ));
        }
        let mut progress = |i: usize, n: usize| unsafe { host_progress(i as u32, n as u32) };
        let out = st.pipe.with_selection(&r.loras, |pipe| match &mut st.edit {
            Some(e) => {
                let previous = e.image_guidance;
                e.image_guidance = r.image_guidance.or(previous);
                let image = pipe.generate_from(&params, e, &mut progress);
                e.image_guidance = previous;
                image
            }
            None => pipe.generate(&params, &mut progress),
        });
        match out.and_then(std::convert::identity) {
            Ok((img, tm)) => {
                log(&format!(
                    "[text {:.2}s | encode {:.2}s | denoise {:.2}s ({} UNet passes) | decode {:.2}s]",
                    tm.text, tm.encode, tm.denoise, tm.unet_calls, tm.decode
                ));
                st.width = img.width as u32;
                st.height = img.height as u32;
                st.image = img.rgb;
                0
            }
            Err(e) => set_error(&e),
        }
    })
}

/// Recompute every device op of the image pipeline on the CPU and keep the worst error per kind.
#[unsafe(no_mangle)]
pub extern "C" fn web_gpu_check_enable() {
    crate::sd::ops::gpu_check::enable();
}

/// The device-vs-CPU summary (pointer; length to `*len`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_gpu_check_summary(len: *mut usize) -> *const u8 {
    SD.with(|s| {
        let mut s = s.borrow_mut();
        match s.as_mut() {
            Some(st) => {
                st.check = crate::sd::ops::gpu_check::summary();
                unsafe { *len = st.check.len() };
                st.check.as_ptr()
            }
            None => {
                unsafe { *len = 0 };
                std::ptr::null()
            }
        }
    })
}

/// The last generated image as RGB bytes (`width * height * 3`); dimensions to `*w`, `*h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn web_sd_image(w: *mut u32, h: *mut u32) -> *const u8 {
    SD.with(|s| match s.borrow().as_ref() {
        Some(st) => {
            unsafe {
                *w = st.width;
                *h = st.height;
            }
            st.image.as_ptr()
        }
        None => std::ptr::null(),
    })
}
