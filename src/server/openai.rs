//! Chat completions, Responses, Anthropic Messages, legacy completions and embeddings.

mod audio_chat;
pub(super) mod embeddings;
pub(super) mod rerank;
pub(super) mod responses;
pub(super) mod tokenize;
mod vision_chat;

use super::media::{TempFiles, random_seed, to_file};
use super::registry::{Kind, Loaded, OnStage, Stage};
use super::{Api, ApiError, ApiResponse, ApiResult, Output, Sink, now};
use crate::chat::{ChatFormat, ReasoningEffort, Task};
use crate::constrain::Vocab;
use crate::engine::{
    Attachments, ChatConfig, Engine, Flow, Message, Part, Reply, ResponseFormat, Role, SamplingParams, StopReason, SystemPrompt,
    TokenLogprob, ToolChoice,
};
use crate::tools::{ToolCall, ToolSpec};
use serde_json::{Map, Value, json};
use std::sync::Arc;

// ---- requests ---------------------------------------------------------------------------------

/// A media part of a user message, kept as sent until the request runs.
#[derive(Clone, Debug, PartialEq)]
enum MediaPart {
    Image(String),
    Video(String),
    /// Base64 audio and its format (`wav`, `mp3`, ...), or a URL.
    Audio(String, Option<String>),
}

#[derive(Clone, Debug, PartialEq)]
struct InMessage {
    role: Role,
    text: String,
    media: Vec<MediaPart>,
    pan_and_scan: bool,
    max_soft_tokens: usize,
    /// The text and image parts in the order sent ([`Message::parts`]), for a content of
    /// several parts that are text and images only; else empty.
    parts: Vec<Part>,
    tool_calls: Vec<(String, ToolCall)>,
    /// Tool messages: the name of the tool, from the call they answer.
    name: Option<String>,
    /// Assistant messages: the reasoning sent back with the reply (`reasoning_content`).
    reasoning: Option<String>,
    /// Tool messages: the index of the call they answer in the assistant message before them
    /// (by `tool_call_id`).
    call: Option<usize>,
    /// User and assistant messages: `task` (DeepSeek V4 / V4.1's task tokens).
    task: Option<Task>,
}

/// Sampling and length settings a request may set (unset: the model's defaults).
#[derive(Clone, Debug, Default, PartialEq)]
struct Gen {
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
    max_tokens: Option<usize>,
    stop: Vec<String>,
    n: usize,
    stream: bool,
    include_usage: bool,
    /// `stream_options.progress`: what the request waits for as `progress` events (an
    /// extension) instead of comment lines.
    progress: bool,
    /// Log probabilities with this many alternatives per token.
    logprobs: Option<usize>,
    /// `no_repeat_ngram_size` (an extension, as transformers' `generate`): no n-gram of this
    /// many tokens twice in the context, the prompt included (0: off).
    no_repeat_ngram: Option<usize>,
}

#[derive(Clone, Debug)]
struct ChatRequest {
    /// The listed model's id.
    model: String,
    /// The `model` of the request, echoed in the response: `MODEL`, or `MODEL@PROFILE`.
    name: String,
    /// The profile the request runs and is logged under (`super::learn`).
    profile: Option<String>,
    /// The conversation the client named (`super::learn::session_name`), logged with the episode.
    session: Option<String>,
    /// When the conversation started, where the server that planned or forwarded the request
    /// knows (`super::peer::Plan::started`): [`Engine::set_conversation_time`].
    started: Option<i64>,
    messages: Vec<InMessage>,
    /// Describe the recording with the dedicated audio captioning mode.
    caption: bool,
    tools: Vec<ToolSpec>,
    tool_choice: ToolChoice,
    response_format: ResponseFormat,
    think: Option<bool>,
    /// `reasoning_effort`, for the chat formats that write one (DeepSeek V4 / V4.1).
    effort: Option<ReasoningEffort>,
    /// `drop_thinking: false` (DeepSeek's encoders' and chat template's argument, also under
    /// `chat_template_kwargs`; `truncate_history_thinking: false` is the same): the reasoning sent back with every past reply stays in the
    /// prompt ([`ChatConfig::keep_reasoning`]).
    keep_reasoning: bool,
    /// `drop_thinking: true`, or the Nemotron-H templates' `truncate_history_thinking: true`
    /// (also under `chat_template_kwargs`): the reasoning of the replies before the last user
    /// message is dropped by a format that keeps it otherwise
    /// ([`ChatConfig::drop_reasoning`]: Nemotron-Labs Cascade 3).
    drop_reasoning: bool,
    /// `return_token_ids` (an extension, vLLM's name): a response that is not streamed also
    /// carries the tokens of the prompt the model was fed (`prompt_token_ids`: the rendered
    /// conversation, an attachment's positions as its placeholder token) and of the reply
    /// (`token_ids`).
    return_token_ids: bool,
    /// `think` is only the `"minimal"` of `reasoning_effort`: little reasoning for a format
    /// that writes an effort, none for the others.
    minimal: bool,
    /// The declared tools whose namespace came apart from their name (`"namespace"`): calls of
    /// them are returned the same way.
    namespaced: Vec<String>,
    params: Gen,
}

/// A tool's name with its namespace, `NAMESPACE::NAME`, as DeepSeek V4.1's encoder qualifies it
/// (`_split_tool_name`): the namespace is `namespace` (a string, or an object with a `name`)
/// or already in the name.
fn qualified_name(name: &str, namespace: Option<&Value>) -> Result<String, String> {
    let ns = match namespace {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.as_str()),
        Some(o) => Some(o.get("name").and_then(Value::as_str).ok_or("a tool namespace has no name")?),
    };
    let (ns, bare) = match name.split_once("::") {
        Some((prefix, _)) if ns.is_some_and(|n| n != prefix) => {
            return Err(format!("conflicting tool namespaces: {} and {prefix}", ns.unwrap_or_default()));
        }
        Some((prefix, bare)) => (Some(prefix), bare),
        None => (ns, name),
    };
    if bare.contains("::") {
        return Err(format!("a tool name must not contain \"::\": {bare}"));
    }
    match ns {
        Some(n) if n.contains("::") => Err(format!("a tool namespace must not contain \"::\": {n}")),
        Some(n) => Ok(format!("{n}::{bare}")),
        None => Ok(bare.to_string()),
    }
}

fn num(v: &Value, k: &'static str) -> ApiResult<Option<f64>> {
    match v.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => Ok(n.as_f64()),
        Some(_) => Err(ApiError::bad(format!("{k} must be a number")).param(k)),
    }
}

/// Count parameters are integers. Going through f64 would round large values and truncate fractions.
fn count(v: &Value, k: &'static str) -> ApiResult<Option<usize>> {
    match v.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(n) => n
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| ApiError::bad(format!("{k} must be a non-negative integer")).param(k)),
    }
}

/// The sampler maps seed 0 to 1. Advance from its actual first state, skipping 0 even at wraparound.
fn choice_seed(seed: u64, choice: usize) -> u64 {
    let (state, wrapped) = seed.max(1).overflowing_add(choice as u64);
    state + u64::from(wrapped)
}

fn string<'a>(v: &'a Value, k: &'static str) -> ApiResult<Option<&'a str>> {
    match v.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(_) => Err(ApiError::bad(format!("{k} must be a string")).param(k)),
    }
}

fn boolean(v: &Value, k: &'static str) -> ApiResult<Option<bool>> {
    match v.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(ApiError::bad(format!("{k} must be a boolean")).param(k)),
    }
}

impl Gen {
    fn parse(v: &Value, max_n: usize) -> ApiResult<Self> {
        Self::parse_with(v, max_n, OPENAI_MAX_STOP)
    }

    /// [`Gen::parse`] taking up to `max_stop` stop sequences (more for the Messages API).
    fn parse_with(v: &Value, max_n: usize, max_stop: usize) -> ApiResult<Self> {
        let stop = match v.get("stop") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(a)) => a
                .iter()
                .map(|s| s.as_str().map(str::to_string))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| ApiError::bad("stop must be a string or an array of strings").param("stop"))?,
            Some(_) => return Err(ApiError::bad("stop must be a string or an array of strings").param("stop")),
        };
        if stop.len() > max_stop || stop.iter().any(String::is_empty) {
            return Err(ApiError::bad(format!("stop: at most {max_stop} non-empty sequences")).param("stop"));
        }
        let n = count(v, "n")?.unwrap_or(1);
        if !(1..=max_n).contains(&n) {
            return Err(ApiError::bad(format!("n must be between 1 and {max_n}")).param("n"));
        }
        let stream = boolean(v, "stream")?.unwrap_or(false);
        if stream && n > 1 {
            return Err(ApiError::bad("n > 1 cannot be streamed").param("n"));
        }
        // Chat: `logprobs: true` and `top_logprobs: N`; completions: `logprobs: N`.
        let logprobs = match v.get("logprobs") {
            None | Some(Value::Null | Value::Bool(false)) => None,
            Some(Value::Bool(true)) => Some(0),
            Some(Value::Number(n)) => match n.as_u64() {
                Some(n) if n <= 20 => Some(n as usize),
                _ => return Err(ApiError::bad("logprobs must be between 0 and 20").param("logprobs")),
            },
            Some(_) => return Err(ApiError::bad("logprobs must be a boolean (chat) or a count (completions)").param("logprobs")),
        };
        let logprobs = match count(v, "top_logprobs")? {
            None => logprobs,
            Some(t) if t > 20 => {
                return Err(ApiError::bad("top_logprobs must be between 0 and 20").param("top_logprobs"));
            }
            Some(_) if logprobs.is_none() => return Err(ApiError::bad("top_logprobs requires logprobs to be true").param("top_logprobs")),
            Some(t) => Some(t),
        };
        let limit = |key| match count(v, key)? {
            Some(0) => Err(ApiError::bad(format!("{key} must be at least 1")).param(key)),
            n => Ok(n),
        };
        let max_tokens = limit("max_completion_tokens")?.or(limit("max_tokens")?);
        let temperature = num(v, "temperature")?;
        if temperature.is_some_and(|t| !(0.0..=2.0).contains(&t)) {
            return Err(ApiError::bad("temperature must be between 0 and 2").param("temperature"));
        }
        let top_p = num(v, "top_p")?;
        if top_p.is_some_and(|p| !(0.0..=1.0).contains(&p)) {
            return Err(ApiError::bad("top_p must be between 0 and 1").param("top_p"));
        }
        let min_p = num(v, "min_p")?;
        if min_p.is_some_and(|p| !(0.0..=1.0).contains(&p)) {
            return Err(ApiError::bad("min_p must be between 0 and 1").param("min_p"));
        }
        // (Logits are divided by it: 0 sent them to infinity and the draw to NaN, a negative
        // value favored the tokens seen.)
        let repetition_penalty = num(v, "repetition_penalty")?;
        if repetition_penalty.is_some_and(|p| p <= 0.0) {
            return Err(ApiError::bad("repetition_penalty must be greater than 0").param("repetition_penalty"));
        }
        let no_repeat_ngram = count(v, "no_repeat_ngram_size")?;
        if no_repeat_ngram.is_some_and(|n| n > 1_000_000) {
            return Err(ApiError::bad("no_repeat_ngram_size must be at most 1000000").param("no_repeat_ngram_size"));
        }
        Ok(Self {
            temperature: temperature.map(|t| t as f32),
            top_p: top_p.map(|p| p as f32),
            top_k: count(v, "top_k")?,
            min_p: min_p.map(|p| p as f32),
            repetition_penalty: repetition_penalty.map(|p| p as f32),
            seed: match v.get("seed") {
                None | Some(Value::Null) => None,
                Some(n) => Some(
                    n.as_u64()
                        .or_else(|| n.as_i64().map(|i| i as u64))
                        .ok_or_else(|| ApiError::bad("seed must be an integer").param("seed"))?,
                ),
            },
            max_tokens,
            stop,
            n,
            stream,
            include_usage: v.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false),
            progress: v.pointer("/stream_options/progress").and_then(Value::as_bool).unwrap_or(false),
            logprobs,
            no_repeat_ngram,
        })
    }

    /// The n-gram ban: the request's `no_repeat_ngram_size` over the model's `no_repeat_ngram`
    /// option (default off).
    fn no_repeat_ngram(&self, spec: &super::ModelSpec) -> usize {
        self.no_repeat_ngram
            .or_else(|| spec.option("no_repeat_ngram").and_then(|v| v.parse().ok()))
            .unwrap_or(0)
    }

    /// The sampler for choice `i`, the request's values over the model's defaults (the `temperature`,
    /// `top_p`, `top_k`, `min_p` and `repetition_penalty` options) over OpenAI's (temperature 1,
    /// top-p 1).
    fn sampling(&self, spec: &super::ModelSpec, seed: u64) -> SamplingParams {
        let opt = |k: &str| spec.option(k).and_then(|v| v.parse::<f64>().ok());
        SamplingParams {
            temperature: self.temperature.or(opt("temperature").map(|v| v as f32)).unwrap_or(1.0),
            top_k: self.top_k.or(opt("top_k").map(|v| v as usize)).unwrap_or(0),
            top_p: self.top_p.or(opt("top_p").map(|v| v as f32)).unwrap_or(1.0),
            seed,
            repetition_penalty: self
                .repetition_penalty
                .or(opt("repetition_penalty").map(|v| v as f32))
                .unwrap_or(1.0),
            min_p: self.min_p.or(opt("min_p").map(|v| v as f32)).unwrap_or(0.0),
        }
    }
}

/// What a `file` content part holds.
enum FilePart {
    Media(MediaPart),
    Text(String),
}

/// A `file` / `input_file` content part: OpenAI's `{"file": {"file_data": "data:...", "filename"}}`
/// (Chat Completions), `{"file_data" | "file_url": ..., "filename"}` (Responses), or the AI SDK's
/// `{"mediaType", "data" | "url"}`. The media type is the data URL's, else `mediaType`, else
/// the file name's extension. Errors with a message for the client.
fn file_part(p: &Value) -> Result<FilePart, String> {
    let f = p.get("file").filter(|f| f.is_object()).unwrap_or(p);
    let s = |k: &str| f.get(k).and_then(Value::as_str);
    let name = s("filename").or_else(|| s("name")).unwrap_or_default();
    let Some(data) = s("file_data").or_else(|| s("file_url")).or_else(|| s("url")).or_else(|| s("data")) else {
        return Err(match s("file_id") {
            Some(_) => "invalid or unresolved file_id in a file part".to_string(),
            None => "file part without file_data".to_string(),
        });
    };
    let declared = s("mediaType").or_else(|| s("media_type")).or_else(|| s("mime_type"));
    let in_url = data
        .strip_prefix("data:")
        .and_then(|d| d.split([';', ',']).next())
        .filter(|m| m.contains('/'));
    let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default();
    let by_ext = match ext.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "webp" => Some("image/webp"),
        "gif" => Some("image/gif"),
        "bmp" => Some("image/bmp"),
        "pdf" => Some("application/pdf"),
        "txt" | "md" => Some("text/plain"),
        _ => None,
    };
    let mime = in_url
        .or(declared)
        .or(by_ext)
        .unwrap_or("application/octet-stream")
        .to_ascii_lowercase();
    // (Bare base64 with a declared type: the data URL it means.)
    let as_url = || {
        if data.starts_with("data:") || data.contains("://") {
            data.to_string()
        } else {
            format!("data:{mime};base64,{data}")
        }
    };
    let shown = if name.is_empty() { String::new() } else { format!(" {name:?}") };
    match mime.split('/').next().unwrap_or_default() {
        "image" => Ok(FilePart::Media(MediaPart::Image(as_url()))),
        "video" => Ok(FilePart::Media(MediaPart::Video(as_url()))),
        "audio" => Ok(FilePart::Media(MediaPart::Audio(as_url(), None))),
        "text" => {
            let b64 = data.split_once(";base64,").map(|(_, d)| d).unwrap_or(data);
            let bytes = crate::b64::decode(b64).ok_or_else(|| format!("file part{shown}: bad base64"))?;
            String::from_utf8(bytes)
                .map(FilePart::Text)
                .map_err(|_| format!("file part{shown}: its text is not UTF-8"))
        }
        _ => Err(format!(
            "file part{shown} of type {mime}: only image, audio, video and plain text files are read (no PDF or other documents); send the document's text"
        )),
    }
}

/// The text of a message's `content` (a string or text parts), its media parts, and the order
/// of the text and image parts ([`InMessage::parts`]).
fn content(v: &Value, role: Role) -> ApiResult<(String, Vec<MediaPart>, Vec<Part>)> {
    let bad = |m: &str| ApiError::bad(m.to_string()).param("messages");
    match v {
        Value::Null => Ok((String::new(), Vec::new(), Vec::new())),
        Value::String(s) => Ok((s.clone(), Vec::new(), Vec::new())),
        Value::Array(parts) => {
            let (mut text, mut media, mut order) = (String::new(), Vec::new(), Vec::new());
            for p in parts {
                let ty = p.get("type").and_then(Value::as_str).unwrap_or("text");
                // A URL given as {"url": ...} or as the string itself.
                let url = |k: &str| -> ApiResult<String> {
                    let u = &p[k];
                    u.get("url")
                        .and_then(Value::as_str)
                        .or_else(|| u.as_str())
                        .map(str::to_string)
                        .ok_or_else(|| bad(&format!("{ty} part without a url")))
                };
                match ty {
                    "text" | "input_text" => {
                        if !text.is_empty() {
                            text.push('\n');
                        }
                        let t = p.get("text").and_then(Value::as_str).ok_or_else(|| bad("text part without text"))?;
                        text.push_str(t);
                        order.push(Part::Text(t.to_string()));
                    }
                    "image_url" | "input_image" => {
                        media.push(MediaPart::Image(url("image_url").or_else(|_| url("image"))?));
                        order.push(Part::Image);
                    }
                    // Other clients' image parts: Anthropic's ({"source": {...}}), the AI SDK's
                    // ({"image": "data:..."}).
                    "image" => {
                        let u = if p.get("source").is_some() {
                            anthropic_image(p)?
                        } else {
                            url("image").or_else(|_| url("image_url")).or_else(|_| url("url"))?
                        };
                        media.push(MediaPart::Image(u));
                        order.push(Part::Image);
                    }
                    // A file part: an image, audio or video file is that attachment; plain
                    // text is its text; other documents (PDF) are refused by name.
                    "file" | "input_file" => match file_part(p).map_err(|m| bad(&m))? {
                        FilePart::Media(MediaPart::Image(u)) => {
                            media.push(MediaPart::Image(u));
                            order.push(Part::Image);
                        }
                        FilePart::Media(m) => media.push(m),
                        FilePart::Text(t) => {
                            if !text.is_empty() {
                                text.push('\n');
                            }
                            text.push_str(&t);
                            order.push(Part::Text(t));
                        }
                    },
                    "video_url" | "input_video" => media.push(MediaPart::Video(url("video_url").or_else(|_| url("video"))?)),
                    "input_audio" => {
                        let a = &p["input_audio"];
                        let data = a
                            .get("data")
                            .and_then(Value::as_str)
                            .ok_or_else(|| bad("input_audio part without data"))?;
                        let format = a.get("format").and_then(Value::as_str).map(str::to_string);
                        media.push(MediaPart::Audio(data.to_string(), format));
                    }
                    "audio_url" => media.push(MediaPart::Audio(url("audio_url")?, None)),
                    other => return Err(bad(&format!("unsupported content part type {other:?}"))),
                }
            }
            // (A tool result may hold images: DeepSeek V4.1 renders them, the other formats
            // refuse the request when it runs.)
            let images = order.iter().filter(|p| matches!(p, Part::Image)).count();
            if !media.is_empty() && role != Role::User && !(role == Role::Tool && images == media.len()) {
                return Err(bad("images, audio and video go in user messages (images also in tool results)"));
            }
            // One text part is its text; video and audio have no place in the order.
            if !matches!(role, Role::User | Role::Tool) || order.len() < 2 && images == 0 || images != media.len() {
                order.clear();
            }
            Ok((text, media, order))
        }
        _ => Err(bad("content must be a string, an array of parts or null")),
    }
}

/// Tool definitions (`[{"type": "function", "function": {...}}]`), as `tool_choice` allows, and
/// whether a call is forced (the parameter schemas of the tools it may be are then checked).
///
/// A tool may be in a namespace (`"namespace"` beside `"function"` or in it: a string, or
/// `{"name": ..., "description": ...}`): it is declared as `NAMESPACE::NAME`, the namespace's
/// description in front of its own, as DeepSeek V4.1's encoder writes it; such names are also
/// returned (`.2`).
fn tools(v: &Value) -> ApiResult<(Vec<ToolSpec>, ToolChoice, Vec<String>)> {
    let bad = |m: String| ApiError::bad(m).param("tools");
    let mut out = Vec::new();
    let mut namespaced = Vec::new();
    if let Some(list) = v.get("tools").filter(|t| !t.is_null()) {
        for t in list.as_array().ok_or_else(|| bad("tools must be an array".into()))? {
            if t.get("type").and_then(Value::as_str).unwrap_or("function") != "function" {
                return Err(bad("only function tools are supported".into()));
            }
            let f = t.get("function").unwrap_or(t);
            let name = f
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| bad("a tool has no name".into()))?;
            let ns = t.get("namespace").filter(|n| !n.is_null()).or_else(|| f.get("namespace"));
            let name = qualified_name(name, ns).map_err(bad)?;
            let mut description = f.get("description").and_then(Value::as_str).unwrap_or_default().to_string();
            if let Some(d) = ns
                .and_then(|n| n.get("description"))
                .and_then(Value::as_str)
                .filter(|d| !d.is_empty())
            {
                description = format!("{d}\n{description}");
            }
            if ns.is_some_and(|n| !n.is_null()) {
                namespaced.push(name.clone());
            }
            out.push(ToolSpec {
                name,
                description,
                parameters: f
                    .get("parameters")
                    .cloned()
                    .filter(|p| !p.is_null())
                    .unwrap_or_else(|| json!({ "type": "object", "properties": {} })),
            });
        }
    }
    let mut choice = ToolChoice::Auto;
    match v.get("tool_choice") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => match s.as_str() {
            "none" => out.clear(),
            "auto" => {}
            "required" if out.is_empty() => {
                return Err(ApiError::bad("tool_choice is required, but no tools are given").param("tool_choice"));
            }
            "required" => choice = ToolChoice::Required,
            other => {
                return Err(
                    ApiError::bad(format!("tool_choice {other:?}: expected none, auto, required or a function")).param("tool_choice"),
                );
            }
        },
        Some(o) => {
            let name = o.pointer("/function/name").and_then(Value::as_str).ok_or_else(|| {
                ApiError::bad("tool_choice: expected {\"type\": \"function\", \"function\": {\"name\": ...}}").param("tool_choice")
            })?;
            let ns = o
                .get("namespace")
                .filter(|n| !n.is_null())
                .or_else(|| o.pointer("/function/namespace"));
            let name = &qualified_name(name, ns).map_err(|e| ApiError::bad(e).param("tool_choice"))?;
            out.retain(|t| &t.name == name);
            if out.is_empty() {
                return Err(ApiError::bad(format!("tool_choice names {name:?}, which is not in tools")).param("tool_choice"));
            }
            choice = ToolChoice::Function(name.to_string());
        }
    }
    if choice != ToolChoice::Auto {
        for t in &out {
            crate::constrain::check_tool(t).map_err(|e| ApiError::bad(format!("{e:#}")).param("tools"))?;
        }
    }
    namespaced.retain(|n| out.iter().any(|t| &t.name == n));
    Ok((out, choice, namespaced))
}

/// A token budget can also set the target image area. Bound it before
/// multiplying by a model's pixel count per token in the image processors.
fn image_budget(v: &Value) -> ApiResult<Option<usize>> {
    let n = count(v, "max_soft_tokens")?;
    if n.is_some_and(|n| n > 65536) {
        return Err(ApiError::bad("max_soft_tokens cannot exceed 65536").param("max_soft_tokens"));
    }
    Ok(n)
}

impl ChatRequest {
    fn parse(v: &Value) -> ApiResult<Self> {
        Self::parse_with(v, OPENAI_MAX_STOP)
    }

    /// [`ChatRequest::parse`] taking up to `max_stop` stop sequences.
    fn parse_with(v: &Value, max_stop: usize) -> ApiResult<Self> {
        let model = string(v, "model")?.ok_or_else(|| ApiError::bad("model is required").param("model"))?;
        let msgs = v
            .get("messages")
            .and_then(Value::as_array)
            .filter(|m| !m.is_empty())
            .ok_or_else(|| ApiError::bad("messages must be a non-empty array").param("messages"))?;
        let pan_and_scan = boolean(v, "pan_and_scan")?.unwrap_or(false);
        let max_soft_tokens = image_budget(v)?.unwrap_or(0);
        let mut messages: Vec<InMessage> = Vec::new();
        for m in msgs {
            let role = match m.get("role").and_then(Value::as_str) {
                Some("system" | "developer") => Role::System,
                Some("user") => Role::User,
                Some("assistant") => Role::Assistant,
                Some("tool" | "function") => Role::Tool,
                // (DeepSeek's encoders' role: the date, the place, the language.)
                Some("latest_reminder") => Role::LatestReminder,
                r => return Err(ApiError::bad(format!("unknown message role {r:?}")).param("messages")),
            };
            // A message's task (DeepSeek's encoders' field).
            let task = match string(m, "task").map_err(|e| e.param("messages"))? {
                None => None,
                Some(_) if !matches!(role, Role::User | Role::Assistant) => {
                    return Err(ApiError::bad("a task goes on a user or assistant message").param("messages"));
                }
                Some(t) => Some(t.parse::<Task>().map_err(|e| ApiError::bad(e).param("messages"))?),
            };
            let (text, media, parts) = content(m.get("content").unwrap_or(&Value::Null), role)?;
            let mut calls = Vec::new();
            if let Some(tc) = m.get("tool_calls").filter(|t| !t.is_null()) {
                for c in tc
                    .as_array()
                    .ok_or_else(|| ApiError::bad("tool_calls must be an array").param("messages"))?
                {
                    let f = c.get("function").unwrap_or(c);
                    let name = f.get("name").and_then(Value::as_str).unwrap_or_default();
                    let ns = c.get("namespace").filter(|n| !n.is_null()).or_else(|| f.get("namespace"));
                    let name = qualified_name(name, ns).map_err(|e| ApiError::bad(e).param("messages"))?;
                    let arguments = match f.get("arguments") {
                        Some(Value::String(s)) if s.trim().is_empty() => Map::new(),
                        Some(Value::String(s)) => match serde_json::from_str(s) {
                            Ok(Value::Object(o)) => o,
                            _ => return Err(ApiError::bad(format!("tool call {name}: arguments are not a JSON object")).param("messages")),
                        },
                        Some(Value::Object(o)) => o.clone(),
                        _ => Map::new(),
                    };
                    let id = c.get("id").and_then(Value::as_str).unwrap_or_default().to_string();
                    calls.push((id, ToolCall { name, arguments }));
                }
            }
            // The reasoning a client sends back with a reply (`reasoning` is OpenRouter's name).
            let reasoning = (role == Role::Assistant)
                .then(|| m.get("reasoning_content").or_else(|| m.get("reasoning")).and_then(Value::as_str))
                .flatten()
                .filter(|r| !r.is_empty())
                .map(str::to_string);
            // Which call of the round's reply a tool message answers.
            let call = (role == Role::Tool)
                .then(|| m.get("tool_call_id").and_then(Value::as_str))
                .flatten()
                .filter(|id| !id.is_empty())
                .and_then(|id| {
                    let reply = messages.iter().rev().find(|p| p.role == Role::Assistant)?;
                    reply.tool_calls.iter().position(|(cid, _)| cid == id)
                });
            let name = if role == Role::Tool {
                let id = m.get("tool_call_id").and_then(Value::as_str);
                // The call this answers, by id (else by order in the message's handler).
                let by_id = id.and_then(|id| {
                    messages
                        .iter()
                        .rev()
                        .flat_map(|p| p.tool_calls.iter())
                        .find(|(cid, _)| cid == id)
                        .map(|(_, c)| c.name.clone())
                });
                by_id.or_else(|| m.get("name").and_then(Value::as_str).map(str::to_string))
            } else {
                None
            };
            messages.push(InMessage {
                role,
                text,
                media,
                pan_and_scan: boolean(m, "pan_and_scan")?.unwrap_or(pan_and_scan),
                max_soft_tokens: image_budget(m)?.unwrap_or(max_soft_tokens),
                parts,
                tool_calls: calls,
                name,
                reasoning,
                call,
                task,
            });
        }
        // `reasoning_effort`: OpenAI's names, DeepSeek's (`max`) or a budget from 1 to 100.
        let budget = match v.get("reasoning_effort") {
            Some(Value::Number(n)) => Some(
                n.as_u64()
                    .filter(|b| (1..=100).contains(b))
                    .ok_or_else(|| ApiError::bad("reasoning_effort must be a name or a number from 1 to 100").param("reasoning_effort"))?,
            ),
            _ => None,
        };
        let effort = if budget.is_some() { None } else { string(v, "reasoning_effort")? };
        let explicit = boolean(v, "think")?
            .or(boolean(v, "enable_thinking")?)
            .or(v.pointer("/chat_template_kwargs/enable_thinking").and_then(Value::as_bool));
        let think = explicit
            .or(effort.map(|e| !matches!(e, "none" | "minimal")))
            .or(budget.map(|_| true));
        let minimal = explicit.is_none() && effort == Some("minimal");
        // (A name no format knows is not an error: it only says to reason.)
        let effort = match budget {
            Some(b) => Some(ReasoningEffort::Budget(b as u8)),
            None => effort.and_then(|e| e.parse().ok()),
        };
        // (`truncate_history_thinking`: the Nemotron-H templates' name for the same switch.)
        let mut drop = None;
        for key in ["drop_thinking", "truncate_history_thinking"] {
            drop = drop
                .or(boolean(v, key)?)
                .or(v.pointer(&format!("/chat_template_kwargs/{key}")).and_then(Value::as_bool));
        }
        let (keep_reasoning, drop_reasoning) = (drop == Some(false), drop == Some(true));
        let (tools, tool_choice, namespaced) = tools(v)?;
        let response_format = match v.get("response_format") {
            None | Some(Value::Null) => ResponseFormat::Text,
            Some(f) => ResponseFormat::from_json(f).map_err(|e| ApiError::bad(format!("{e:#}")).param("response_format"))?,
        };
        Ok(Self {
            model: model.to_string(),
            name: model.to_string(),
            profile: None,
            session: None,
            started: None,
            caption: boolean(v, "caption")?.unwrap_or(false),
            messages,
            tools,
            tool_choice,
            response_format,
            think,
            effort,
            keep_reasoning,
            drop_reasoning,
            return_token_ids: boolean(v, "return_token_ids")?.unwrap_or(false),
            minimal,
            namespaced,
            params: Gen::parse_with(v, 8, max_stop)?,
        })
    }

    /// The engine's messages, with the media written to temporary files.
    /// Splits a `MODEL@PROFILE` name into the model and its profile (`super::learn::resolve`).
    fn resolved(mut self, api: &Api, session: Option<&str>) -> ApiResult<Self> {
        (self.model, self.profile) = super::learn::resolve(api, &self.name)?;
        self.session = super::learn::session_name(session);
        self.started = super::activity::conversation_time();
        Ok(self)
    }

    /// What of the request shapes the prompt beyond [`configure_chat`]: the response format
    /// (DeepSeek V4 / V4.1 also write it in the system message), `drop_thinking`, and the
    /// reasoning effort for a chat format that writes one: the request's, else the model's
    /// `reasoning_effort` option. For such a format `"minimal"` is little reasoning (a budget of
    /// 50, as DeepSeek V4.1's template maps it) where it is none for the others.
    fn configure_effort(&self, fmt: &dyn ChatFormat, c: &mut ChatConfig, spec: &super::ModelSpec) {
        c.response_format = self.response_format.clone();
        c.keep_reasoning = self.keep_reasoning;
        c.drop_reasoning = self.drop_reasoning;
        if !fmt.takes_reasoning_effort() {
            return;
        }
        c.reasoning_effort = self.effort.or_else(|| spec.option("reasoning_effort").and_then(|e| e.parse().ok()));
        if self.minimal {
            c.think = true;
        }
    }

    /// Whether a message holds an image.
    fn has_images(&self) -> bool {
        self.messages
            .iter()
            .any(|m| m.media.iter().any(|p| matches!(p, MediaPart::Image(_))))
    }

    /// Refuses a request with images for a model known to take none (it has been loaded
    /// without a vision tower): before anything is streamed, so that the client gets a 400.
    fn check_images(&self, api: &Api) -> ApiResult<()> {
        match api.models.no_images(&self.model).filter(|_| self.has_images()) {
            Some(why) => Err(no_image_input(&self.name, &why)),
            None => Ok(()),
        }
    }

    fn messages(&self, api: &Api, temp: &mut TempFiles) -> ApiResult<Vec<Message>> {
        self.messages
            .iter()
            .map(|m| {
                let mut a = Attachments::default();
                for p in &m.media {
                    match p {
                        MediaPart::Image(u) => a.images.push(to_file(api, u, temp)?),
                        MediaPart::Video(u) => a.videos.push(to_file(api, u, temp)?),
                        MediaPart::Audio(d, _) if d.contains("://") || d.starts_with("data:") => a.audios.push(to_file(api, d, temp)?),
                        MediaPart::Audio(d, fmt) => {
                            let bytes = crate::b64::decode(d).ok_or_else(|| ApiError::bad("input_audio: bad base64").param("messages"))?;
                            let ext = super::media::extension(&bytes, None, fmt.as_deref().map(|f| format!("x.{f}")).as_deref());
                            a.audios.push(temp.write(&bytes, &ext)?);
                        }
                    }
                }
                // The files are new ones for each request: what tells a picture sent again.
                if !m.media.is_empty() {
                    let mut key = Vec::new();
                    for p in &m.media {
                        let (kind, data, format) = match p {
                            MediaPart::Image(u) => (b'i', u, None),
                            MediaPart::Video(u) => (b'v', u, None),
                            MediaPart::Audio(d, f) => (b'a', d, f.as_deref()),
                        };
                        key.push(kind);
                        key.extend_from_slice(&(data.len() as u64).to_le_bytes());
                        key.extend_from_slice(data.as_bytes());
                        key.extend_from_slice(format.unwrap_or_default().as_bytes());
                    }
                    a.identity = Some(crate::snapshot::hash_fast(&key));
                }
                Ok(m.to_message(a))
            })
            .collect()
    }
}

/// The error of a request with images for a model that takes none: it names the model and says why.
fn no_image_input(model: &str, why: &str) -> ApiError {
    ApiError::bad(format!(
        "model {model:?} takes no image input: {why}. Send the request without images, or to a vision model"
    ))
    .param("messages")
    .code("image_input_unsupported")
}

impl InMessage {
    /// The engine's message, `media` being this one's attachments as files.
    fn to_message(&self, mut media: Attachments) -> Message {
        if !media.images.is_empty() {
            media.pan_and_scan = self.pan_and_scan;
            media.max_soft_tokens = self.max_soft_tokens;
        }
        let mut msg = Message::new(self.role, self.text.clone()).with_media(media);
        msg.parts = self.parts.clone();
        msg.tool_calls = self.tool_calls.iter().map(|(_, c)| c.clone()).collect();
        msg.name = self.name.clone();
        msg.reasoning = self.reasoning.clone();
        msg.call = self.call;
        msg.task = self.task;
        msg
    }
}

// ---- stop sequences ---------------------------------------------------------------------------

/// Cuts generated text at the first stop sequence, holding back what could be the start of one.
struct StopFilter<'a> {
    stops: &'a [String],
    held: String,
    hit: bool,
    /// The stop sequence that was hit.
    which: Option<String>,
}

impl<'a> StopFilter<'a> {
    fn new(stops: &'a [String]) -> Self {
        Self {
            stops,
            held: String::new(),
            hit: false,
            which: None,
        }
    }

    /// The text that can be released after `s`; sets `hit` at a stop sequence.
    fn push(&mut self, s: &str) -> String {
        if self.hit {
            return String::new();
        }
        if self.stops.is_empty() {
            return s.to_string();
        }
        self.held.push_str(s);
        if let Some((i, st)) = self
            .stops
            .iter()
            .filter_map(|st| self.held.find(st.as_str()).map(|i| (i, st)))
            .min_by_key(|&(i, _)| i)
        {
            self.hit = true;
            self.which = Some(st.clone());
            // Retain the hidden bytes until the log probabilities have been split too.
            return self.held.drain(..i).collect();
        }
        // Keep the longest tail that is the start of a stop sequence.
        let keep = self
            .stops
            .iter()
            .map(|st| {
                (1..st.len().min(self.held.len() + 1))
                    .rev()
                    .find(|&k| st.is_char_boundary(k) && self.held.ends_with(&st[..k]))
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0);
        let cut = self.held.len() - keep;
        let out = self.held[..cut].to_string();
        self.held.drain(..cut);
        out
    }

    fn finish(&mut self) -> String {
        if self.hit { String::new() } else { std::mem::take(&mut self.held) }
    }
}

// ---- chat completions -------------------------------------------------------------------------

/// A token's log probability as the API shows it: the token's text and bytes, and the most
/// likely tokens at its position.
#[derive(Clone, Debug)]
struct LogEntry {
    token: String,
    bytes: Vec<u8>,
    logprob: f32,
    top: Vec<(String, Vec<u8>, f32)>,
}

impl LogEntry {
    fn new(vocab: &Vocab, l: &TokenLogprob) -> Self {
        let text = |id: u32| (String::from_utf8_lossy(vocab.bytes(id)).into_owned(), vocab.bytes(id).to_vec());
        // JSON has no infinity: a token the model gave no probability (one a constraint
        // forced, at most) shows OpenAI's floor.
        let finite = |p: f32| if p.is_finite() { p.max(-9999.0) } else { -9999.0 };
        let (token, bytes) = text(l.token);
        Self {
            token,
            bytes,
            logprob: finite(l.logprob),
            top: l
                .top
                .iter()
                .map(|&(id, p)| {
                    let (t, b) = text(id);
                    (t, b, finite(p))
                })
                .collect(),
        }
    }

    /// Chat completions: `{"content": [{token, logprob, bytes, top_logprobs}]}`.
    fn chat(entries: &[LogEntry]) -> Value {
        let list: Vec<Value> = entries
            .iter()
            .map(|e| {
                let top: Vec<Value> = e
                    .top
                    .iter()
                    .map(|(t, b, p)| json!({ "token": t, "logprob": p, "bytes": b }))
                    .collect();
                json!({ "token": e.token, "logprob": e.logprob, "bytes": e.bytes, "top_logprobs": top })
            })
            .collect();
        json!({ "content": list, "refusal": null })
    }

    /// Completions: parallel `tokens`, `token_logprobs`, `top_logprobs` and `text_offset`
    /// (characters, from `offset`).
    fn legacy(entries: &[LogEntry], mut offset: usize) -> Value {
        let mut offsets = Vec::new();
        for e in entries {
            offsets.push(offset);
            offset += e.token.chars().count();
        }
        json!({
            "tokens": entries.iter().map(|e| e.token.as_str()).collect::<Vec<_>>(),
            "token_logprobs": entries.iter().map(|e| e.logprob).collect::<Vec<_>>(),
            "top_logprobs": entries.iter().map(|e| e.top.iter().map(|(t, _, p)| (t.clone(), json!(p))).collect::<Map<String, Value>>()).collect::<Vec<_>>(),
            "text_offset": offsets,
        })
    }
}

/// One generated choice.
struct Choice {
    /// With `logprobs`: the entries of the answer's tokens.
    logprobs: Option<Vec<LogEntry>>,
    text: String,
    thinking: String,
    tool_calls: Vec<ToolCall>,
    finish: &'static str,
    /// The stop sequence that ended the reply.
    stop_sequence: Option<String>,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: usize,
    /// Why part of the request ran on the host for want of room on the model's device
    /// ([`crate::batch::on_host`]): `usage.host_fallback`.
    host: Option<String>,
    /// Characters of `text` that were generated (completions: the rest is the echoed prompt).
    generated_chars: usize,
    /// With `return_token_ids`: the tokens of the prompt that was fed (what the cache held of
    /// it included) and of the reply.
    token_ids: Option<(Vec<u32>, Vec<u32>)>,
}

fn finish_reason(r: &Reply, stopped: bool) -> &'static str {
    match r.finish {
        _ if stopped => "stop",
        StopReason::Stop if !r.tool_calls.is_empty() => "tool_calls",
        StopReason::Length => "length",
        _ => "stop",
    }
}

/// A streamed piece: (choice, text, thinking, the log probabilities of the tokens it adds).
type Emit<'a> = &'a mut dyn FnMut(usize, &str, bool, &[LogEntry]) -> bool;

/// Collects the log probabilities of a reply's answer tokens: all of them, and those not yet
/// sent with a streamed piece.
struct LogCollector {
    vocab: Option<Arc<Vocab>>,
    all: Vec<LogEntry>,
    pending: Vec<LogEntry>,
}

impl LogCollector {
    fn new(engine: &mut Engine, on: bool) -> Self {
        Self {
            vocab: on.then(|| engine.token_vocab()),
            all: Vec::new(),
            pending: Vec::new(),
        }
    }

    fn push(&mut self, l: Option<&TokenLogprob>) {
        if let (Some(v), Some(l)) = (&self.vocab, l.filter(|l| l.content)) {
            self.pending.push(LogEntry::new(v, l));
        }
    }

    /// The entries of the tokens whose text has started to go out: those not wholly inside
    /// the last `held_bytes` of the text, which a stop sequence may still cut. A token a stop
    /// sequence starts inside of, after its first characters went out, is part of the answer
    /// (OpenAI gives an entry for each token of the returned text).
    fn take(&mut self, mut held_bytes: usize) -> Vec<LogEntry> {
        let mut ready = std::mem::take(&mut self.pending);
        let mut end = ready.len();
        while end > 0 && held_bytes >= ready[end - 1].bytes.len() && held_bytes > 0 {
            end -= 1;
            held_bytes -= ready[end].bytes.len();
        }
        self.pending = ready.split_off(end);
        self.all.extend(ready.iter().cloned());
        ready
    }

    /// The entries of the reply; with `cut` (a stop sequence), without the tokens whose text
    /// was never released.
    fn finish(mut self, cut: bool) -> (Option<Vec<LogEntry>>, Vec<LogEntry>) {
        let rest = if cut { Vec::new() } else { self.take(0) };
        (self.vocab.is_some().then_some(self.all), rest)
    }
}

/// A byte count for a progress line: `412 kB`, `35.2 MB`, `1.74 GB`.
fn size(n: u64) -> String {
    match n {
        0..1_000_000 => format!("{} kB", n.div_ceil(1000)),
        1_000_000..1_000_000_000 => format!("{:.1} MB", n as f64 / 1e6),
        _ => format!("{:.2} GB", n as f64 / 1e9),
    }
}

/// What a streamed response says before its first token, so that a client is not left without a
/// byte while a model downloads, loads, is busy with another request or reads a long prompt on a
/// slow device. By default SSE comment lines (`: loading qwen`), which every SSE client skips
/// and which keep the connection alive; with `stream_options.progress` an `event: progress`
/// with a JSON body instead (an extension: OpenAI's clients do not expect named events here).
/// At most one a second per stage, plus the one that completes a download or a prompt.
struct Stages<'a> {
    model: &'a str,
    events: bool,
    last: Option<(std::mem::Discriminant<Stage<'static>>, std::time::Instant)>,
}

impl<'a> Stages<'a> {
    fn new(model: &'a str, events: bool) -> Self {
        Stages { model, events, last: None }
    }

    /// The bytes to send for `st`, or None when one of its kind went out less than a second ago.
    fn render(&mut self, st: &Stage) -> Option<String> {
        let kind = std::mem::discriminant(&match *st {
            Stage::Waiting => Stage::Waiting,
            Stage::Loading => Stage::Loading,
            Stage::Downloading { .. } => Stage::Downloading {
                file: "",
                index: 0,
                count: 0,
                done: 0,
                total: None,
            },
            Stage::Prompt { .. } => Stage::Prompt { done: 0, total: 0 },
        });
        // The small files of a repository (configuration, tokenizer) come in a moment.
        if matches!(*st, Stage::Downloading { index, total, .. } if index == 0 || total.is_some_and(|t| t < 1_000_000)) {
            return None;
        }
        let complete = match *st {
            Stage::Downloading { done, total, .. } => total == Some(done),
            Stage::Prompt { done, total } => done == total,
            _ => false,
        };
        let now = std::time::Instant::now();
        if !complete
            && self
                .last
                .is_some_and(|(k, t)| k == kind && now.duration_since(t) < std::time::Duration::from_secs(1))
        {
            return None;
        }
        self.last = Some((kind, now));
        let m = self.model;
        let (v, text) = match *st {
            Stage::Waiting => (json!({ "stage": "waiting" }), format!("waiting: {m} is busy with another request")),
            Stage::Loading => (json!({ "stage": "loading" }), format!("loading {m}")),
            Stage::Downloading {
                file,
                index,
                count,
                done,
                total,
            } => (
                json!({ "stage": "downloading", "file": file, "index": index, "count": count, "done": done, "total": total }),
                match total {
                    Some(t) if t > 0 => format!(
                        "downloading {m}: {file} {:.0}% ({} of {})",
                        100.0 * done as f64 / t as f64,
                        size(done),
                        size(t)
                    ),
                    _ => format!("downloading {m}: {file} ({})", size(done)),
                },
            ),
            Stage::Prompt { done, total } => (
                json!({ "stage": "prompt", "done": done, "total": total }),
                format!("reading the prompt: {done} of {total} tokens"),
            ),
        };
        Some(if self.events {
            let mut v = v;
            v["object"] = "progress".into();
            v["model"] = m.into();
            format!("event: progress\ndata: {v}\n\n")
        } else {
            format!(": {text}\n\n")
        })
    }
}

/// Runs the request's `n` choices on its model, streaming the text to `emit` and what it waits
/// for before that to `on`.
///
/// A request with a profile ([`ChatRequest::profile`]) runs with the profile's adapter when it
/// has one, and each choice is logged as an episode: `id` for the first, `id.1`, `id.2`... for
/// the others of `n`.
fn run_chat(api: &Api, req: &ChatRequest, id: &str, emit: Emit, on: Option<OnStage<'_, '_>>) -> ApiResult<Vec<Choice>> {
    if api.models.zonos_small(&req.model) {
        return audio_chat::run(api, req, emit, on);
    }
    if let Some(kind) = api.models.vision_chat(&req.model) {
        return vision_chat::run(api, req, kind, emit, on);
    }
    let mut temp = TempFiles::default();
    req.check_images(api)?;
    let mut messages = req.messages(api, &mut temp)?;
    let mut on = on;
    #[cfg(test)]
    super::watch::hook(api, super::watch::Point::Load, 0);
    let lease = api.models.acquire_chat(&req.model, on.as_deref_mut())?;
    // (Known now, if the request loaded the model.)
    if let Some(why) = lease.no_images().filter(|_| req.has_images()) {
        return Err(no_image_input(&req.name, &why));
    }
    // A tool result's images, for a chat format that takes them in user messages only: in a
    // user message after the results.
    if lease.pool.chat_format().content_blocks().is_none() {
        crate::engine::hoist_tool_media(&mut messages);
    }
    let adapter = req
        .profile
        .as_deref()
        .and_then(|p| api.learn.sync_adapter(&lease, &req.model, p, api.opts.log));
    // (The tokens the reply may take, as `configure` sets them: a session whose device
    // buffers grow with the conversation takes a place it can finish the reply in.)
    let room = req
        .params
        .max_tokens
        .or_else(|| lease.spec().option("max_tokens").and_then(|v| v.parse().ok()));
    let mut session = lease.engine_for(&messages, adapter.as_deref(), room, on.as_deref_mut())?;
    #[cfg(test)]
    super::watch::hook(api, super::watch::Point::Generate, 0);
    // A request cancelled while it waited for its model or its turn generates nothing: its
    // first tokens would read, to the server that passed it over for making no progress, as
    // this one generating again ([`super::peer::Suspect`]).
    if super::activity::cancelled() {
        return Err(super::activity::cancelled_error());
    }
    #[cfg(test)]
    let mut seen = 0u64;
    let adapters: Vec<super::learn::EpisodeAdapter> = session
        .adapter()
        .map(|a| super::learn::EpisodeAdapter {
            path: a.info.path.display().to_string(),
            strength: a.info.strength,
            version: a.version.clone(),
        })
        .into_iter()
        .collect();
    let mut prompt = |done: usize, total: usize| {
        super::activity::prompt(done, total);
        if let Some(on) = on.as_deref_mut() {
            on(&Stage::Prompt { done, total });
        }
    };
    let spec = lease.spec().clone();
    let engine = &mut *session;
    configure(engine, &spec, req.think, &req.tools, req.params.max_tokens);
    req.configure_effort(engine.chat_format(), engine.config_mut(), &spec);
    engine.set_conversation_time(req.started);
    let c = engine.config_mut();
    c.tool_choice = req.tool_choice.clone();
    c.logprobs = req.params.logprobs;
    c.no_repeat_ngram = req.params.no_repeat_ngram(&spec);
    let seed = req.params.seed.unwrap_or_else(random_seed);
    let mut out = Vec::new();
    for i in 0..req.params.n {
        engine.set_sampling(req.params.sampling(&spec, choice_seed(seed, i)));
        let mut filter = StopFilter::new(&req.params.stop);
        let (mut text, mut thinking) = (String::new(), String::new());
        let mut reasoning_tokens = 0;
        let mut gone = false;
        let mut logs = LogCollector::new(engine, req.params.logprobs.is_some());
        let reply = crate::generate::with_prefill_progress(&mut prompt, || {
            engine.chat(&messages, &mut |d| {
                #[cfg(test)]
                {
                    super::watch::hook(api, super::watch::Point::Token, seen);
                    seen += 1;
                }
                logs.push(d.logprob);
                super::activity::token();
                let ok = if d.thinking {
                    reasoning_tokens += usize::from(d.token.is_some());
                    thinking.push_str(d.text);
                    d.text.is_empty() || emit(i, d.text, true, &[])
                } else {
                    let t = filter.push(d.text);
                    text.push_str(&t);
                    t.is_empty() || emit(i, &t, false, &logs.take(filter.held.len()))
                };
                // A cancel from the status page stops it as a client gone away would.
                gone |= !ok || super::activity::cancelled();
                if gone || filter.hit { Flow::Stop } else { Flow::Continue }
            })
        })
        .map_err(|e| ApiError::bad(format!("{e:#}")))?;
        if i == 0 {
            lease.record_prompt(&reply.stats);
        }
        let rest = filter.finish();
        let (logprobs, last) = logs.finish(filter.hit);
        if !rest.is_empty() || !last.is_empty() {
            text.push_str(&rest);
            emit(i, &rest, false, &last);
        }
        if let Some(profile) = &req.profile {
            // What the model read: the conversation's tokens up to the reply (the rendered chat
            // template). A reply cut short by the client is logged too.
            let n = reply.stats.prompt_tokens + reply.stats.cached_tokens;
            match engine.session_tokens().get(..n).filter(|p| !p.is_empty()) {
                Some(prompt) => {
                    let episode = super::learn::Episode {
                        id: &if i == 0 { id.to_string() } else { format!("{id}.{i}") },
                        time: super::now(),
                        model: &req.model,
                        profile,
                        session: req.session.as_deref(),
                        adapters: adapters.clone(),
                        prompt_tokens: prompt,
                        completion_tokens: &reply.tokens,
                        logprobs: (reply.logprobs.len() == reply.tokens.len() && !reply.tokens.is_empty())
                            .then(|| reply.logprobs.iter().map(|l| l.logprob).collect()),
                        finish_reason: if gone { "cancelled" } else { finish_reason(&reply, filter.hit) },
                    };
                    if let Err(e) = api.learn.log(&episode) {
                        eprintln!("[{}: episode {id} not logged: {e:#}]", req.name);
                    }
                }
                None => eprintln!("[{}: episode {id} not logged: the prompt's tokens are not known]", req.name),
            }
        }
        if gone {
            break;
        }
        out.push(Choice {
            logprobs,
            finish: finish_reason(&reply, filter.hit),
            stop_sequence: filter.which.take(),
            text,
            thinking,
            tool_calls: if filter.hit { Vec::new() } else { reply.tool_calls.clone() },
            prompt_tokens: reply.stats.prompt_tokens + reply.stats.cached_tokens,
            cached_tokens: reply.stats.cached_tokens,
            host: reply.stats.host.clone(),
            completion_tokens: reply.stats.generated_tokens,
            reasoning_tokens,
            generated_chars: 0,
            token_ids: req.return_token_ids.then(|| {
                let n = reply.stats.prompt_tokens + reply.stats.cached_tokens;
                (engine.session_tokens().get(..n).unwrap_or_default().to_vec(), reply.tokens.clone())
            }),
        });
    }
    session.remember(&messages);
    Ok(out)
}

/// The request's conversation settings over the model's (`system`, `think`, `max_tokens`).
fn configure(engine: &mut Engine, spec: &super::ModelSpec, think: Option<bool>, tools: &[ToolSpec], max_tokens: Option<usize>) {
    configure_chat(engine.config_mut(), spec, think, tools, max_tokens)
}

/// [`configure`] on the settings alone.
fn configure_chat(c: &mut ChatConfig, spec: &super::ModelSpec, think: Option<bool>, tools: &[ToolSpec], max_tokens: Option<usize>) {
    c.system = match spec.option("system") {
        None | Some("") => SystemPrompt::None,
        Some("default") => SystemPrompt::Default,
        Some(t) => SystemPrompt::Text(t.to_string()),
    };
    c.think = think.unwrap_or_else(|| spec.option("think").is_some_and(|v| matches!(v, "1" | "true" | "yes" | "on")));
    c.tools = tools.to_vec();
    c.max_tokens = max_tokens
        .or_else(|| spec.option("max_tokens").and_then(|v| v.parse().ok()))
        .unwrap_or(4096);
}

/// `namespaced`: the names declared with a namespace apart (`NAMESPACE::NAME`), whose calls are
/// returned as their bare name and a `"namespace"`, as DeepSeek's `tool_calls_to_openai_format`.
fn tool_calls_json(api: &Api, calls: &[ToolCall], indexed: bool, namespaced: &[String]) -> Value {
    Value::Array(
        calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let split = c.name.split_once("::").filter(|_| namespaced.contains(&c.name));
                let mut v = json!({
                    "id": api.new_id("call_"),
                    "type": "function",
                    "function": { "name": split.map_or(c.name.as_str(), |s| s.1), "arguments": Value::Object(c.arguments.clone()).to_string() },
                });
                if let Some((ns, _)) = split {
                    v["namespace"] = ns.into();
                }
                if indexed {
                    v["index"] = i.into();
                }
                v
            })
            .collect(),
    )
}

fn usage(choices: &[Choice]) -> Value {
    let prompt = choices.first().map_or(0, |c| c.prompt_tokens);
    let cached = choices.first().map_or(0, |c| c.cached_tokens);
    let completion: usize = choices.iter().map(|c| c.completion_tokens).sum();
    let mut u = json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": { "cached_tokens": cached },
    });
    // (Only when it happened: part of the request ran on the host for want of room on the
    // model's device, several times slower than the device would have.)
    if let Some(why) = choices.iter().find_map(|c| c.host.as_deref()) {
        u["host_fallback"] = json!(why);
    }
    u
}

/// What a spoken reply reads of a chat request ([`super::speech`]): the model, the system
/// prompt (the last system message, if any), and the last user message's text and attachments
/// (written to `temp`). Earlier turns are not replayed.
pub(super) struct SpokenInput {
    pub model: String,
    pub system: Option<String>,
    pub text: String,
    pub media: Attachments,
    pub seed: Option<u64>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub max_tokens: Option<usize>,
    pub stream: bool,
    pub include_usage: bool,
}

pub(super) fn spoken_input(api: &Api, body: &Value, temp: &mut TempFiles) -> ApiResult<SpokenInput> {
    let req = ChatRequest::parse(body)?;
    let msgs = req.messages(api, temp)?;
    let system = msgs.iter().rev().find(|m| m.role == Role::System).map(|m| m.content.clone());
    let user = msgs
        .iter()
        .rev()
        .find(|m| m.role == Role::User)
        .ok_or_else(|| ApiError::bad("a spoken reply answers a user message: none was given").param("messages"))?;
    Ok(SpokenInput {
        model: req.model.clone(),
        system,
        text: user.content.clone(),
        media: user.media.clone(),
        seed: req.params.seed,
        temperature: req.params.temperature,
        top_p: req.params.top_p,
        top_k: req.params.top_k,
        max_tokens: req.params.max_tokens,
        stream: req.params.stream,
        include_usage: req.params.include_usage,
    })
}

// Forward only the chat inputs supported by Fermion. In particular, the
// request cannot provide a target, a cache location or any HTTP headers.
fn fermion_chat(port: u16, req: ChatRequest, body: &Value) -> ApiResult<Output> {
    let unsupported = |feature: &str| ApiError::bad(format!("Neutrino-2 via Fermion does not support {feature}"));
    if req.profile.is_some() || req.params.n != 1 || req.params.logprobs.is_some() || req.return_token_ids {
        return Err(unsupported("profiles, multiple choices, log probabilities or token IDs"));
    }
    if req
        .messages
        .iter()
        .any(|m| !m.media.is_empty() || m.task.is_some() || m.role == Role::LatestReminder)
    {
        return Err(unsupported("media, tasks or reminders").param("messages"));
    }
    if !matches!(req.response_format, ResponseFormat::Text) {
        return Err(unsupported("structured output").param("response_format"));
    }
    if !body["reasoning_effort"].is_null() && !matches!(body["reasoning_effort"].as_str(), Some("none" | "low" | "medium" | "high")) {
        return Err(ApiError::bad("Neutrino-2 reasoning effort must be none, low, medium or high").param("reasoning_effort"));
    }
    let mut input = json!({"model":"neutrino-2", "stream":req.params.stream, "messages":body["messages"]});
    // Text-only clients sometimes send an array of typed text blocks.
    for (m, parsed) in input["messages"].as_array_mut().unwrap().iter_mut().zip(&req.messages) {
        if m["content"].is_array() {
            m["content"] = json!(parsed.text);
        }
        if m["role"] == "developer" {
            m["role"] = json!("system");
        }
    }
    for key in [
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "stop",
        "tools",
        "tool_choice",
        "reasoning_effort",
    ] {
        if !body[key].is_null() {
            input[key] = body[key].clone();
        }
    }
    if let Some(tokens) = req.params.max_tokens {
        input["max_tokens"] = json!(tokens);
    }
    if let Some(budget) = count(body, "thinking_budget")? {
        input["thinking_budget"] = json!(budget);
    }
    if let Some(enabled) = req.think {
        input["enable_thinking"] = json!(enabled);
    }
    if req.params.stream && req.params.include_usage {
        input["stream_options"] = json!({"include_usage":true});
    }
    super::peer::fermion::chat(port, req.name, &input)
}

/// `POST /v1/chat/completions`.
pub(super) fn chat(api: &Arc<Api>, body: &Value, session: Option<&str>) -> ApiResult<Output> {
    // Audio out (OpenAI's `modalities: ["text", "audio"]`): LFM3-Omni, Haru.
    if body
        .get("modalities")
        .and_then(Value::as_array)
        .is_some_and(|m| m.iter().any(|x| x == "audio"))
    {
        if body["model"].as_str().is_some_and(|id| api.models.zonos_small(id)) {
            return Err(
                ApiError::bad("ZONOS3-Small chat returns text. Send that text to /v1/audio/speech for spoken output").param("modalities"),
            );
        }
        return super::speech::spoken_chat(api, body);
    }
    let req = ChatRequest::parse(body)?.resolved(api, session)?;
    if api.models.zonos_small(&req.model) {
        audio_chat::check(&req)?;
    } else if req.caption {
        return Err(ApiError::bad("caption requires a ZONOS3-Small audio chat model").param("caption"));
    } else if let Some(kind) = api.models.vision_chat(&req.model) {
        vision_chat::check(&req, kind)?;
    } else {
        api.models.check_chat(&req.model)?;
    }
    if let Some(port) = api.fermion(&req.model) {
        return fermion_chat(port, req, body);
    }
    req.check_images(api)?;
    let id = api.new_id("chatcmpl-");
    let created = now();
    if req.params.stream {
        let api = api.clone();
        return Ok(Output::Stream {
            content_type: "text/event-stream".into(),
            producer: Box::new(move |sink| {
                stream_chat(&api, &req, &id, created, sink);
                api.flush_prompt_cache_later(&req.model);
            }),
        });
    }
    let choices = run_chat(api, &req, &id, &mut |_, _, _, _| true, None)?;
    api.flush_prompt_cache_later(&req.model);
    let list: Vec<Value> = choices
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut msg = json!({
                "role": "assistant",
                "content": if c.text.is_empty() && !c.tool_calls.is_empty() { Value::Null } else { c.text.clone().into() },
            });
            if !c.thinking.is_empty() {
                msg["reasoning_content"] = c.thinking.clone().into();
            }
            if !c.tool_calls.is_empty() {
                msg["tool_calls"] = tool_calls_json(api, &c.tool_calls, false, &req.namespaced);
            }
            let mut choice =
                json!({ "index": i, "message": msg, "logprobs": c.logprobs.as_deref().map(LogEntry::chat), "finish_reason": c.finish });
            if let Some((_, reply)) = &c.token_ids {
                choice["token_ids"] = json!(reply);
            }
            choice
        })
        .collect();
    let mut body = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": req.name,
        "choices": list,
        "usage": usage(&choices),
        "system_fingerprint": null,
    });
    if let Some((prompt, _)) = choices.first().and_then(|c| c.token_ids.as_ref()) {
        body["prompt_token_ids"] = json!(prompt);
    }
    Ok(Output::Full(ApiResponse::json(200, &body)))
}

fn sse(sink: Sink, v: &Value) -> bool {
    sink(format!("data: {v}\n\n").as_bytes())
}

fn stream_chat(api: &Api, req: &ChatRequest, id: &str, created: u64, sink: Sink) {
    let chunk_with = |delta: Value, finish: Value, logprobs: Value| {
        json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": req.name,
            "choices": [{ "index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": finish }],
        })
    };
    let chunk = |delta: Value, finish: Value| chunk_with(delta, finish, Value::Null);
    if !sse(sink, &chunk(json!({ "role": "assistant", "content": "" }), Value::Null)) {
        return;
    }
    // The text and the stages before it go out through the same sink.
    let out = std::cell::RefCell::new(&mut *sink);
    let mut stages = Stages::new(&req.name, req.params.progress);
    let r = run_chat(
        api,
        req,
        id,
        &mut |_, text, thinking, logprobs| {
            let delta = if thinking {
                json!({ "reasoning_content": text })
            } else {
                json!({ "content": text })
            };
            // The entries of the tokens whose text this piece (or an earlier, empty one) holds.
            let logprobs = if req.params.logprobs.is_some() && !thinking {
                LogEntry::chat(logprobs)
            } else {
                Value::Null
            };
            sse(&mut **out.borrow_mut(), &chunk_with(delta, Value::Null, logprobs))
        },
        Some(&mut |st| stages.render(st).is_none_or(|s| (out.borrow_mut())(s.as_bytes()))),
    );
    match r {
        Ok(choices) => {
            let Some(c) = choices.first() else { return };
            if !c.tool_calls.is_empty() {
                sse(
                    sink,
                    &chunk(
                        json!({ "tool_calls": tool_calls_json(api, &c.tool_calls, true, &req.namespaced) }),
                        Value::Null,
                    ),
                );
            }
            sse(sink, &chunk(json!({}), c.finish.into()));
            if req.params.include_usage {
                let u = json!({
                    "id": id, "object": "chat.completion.chunk", "created": created, "model": req.name,
                    "choices": [], "usage": usage(&choices),
                });
                sse(sink, &u);
            }
        }
        Err(e) => {
            sse(sink, &e.to_json());
        }
    }
    sink(b"data: [DONE]\n\n");
}

// ---- Anthropic Messages API -------------------------------------------------------------------

/// The text of an Anthropic content value: a string, or the text of its `text` blocks.
fn anthropic_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter(|b| b.get("type").and_then(Value::as_str).unwrap_or("text") == "text")
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// An Anthropic image block's source as a URL (`data:` for base64 images).
fn anthropic_image(b: &Value) -> ApiResult<String> {
    let s = b
        .get("source")
        .ok_or_else(|| ApiError::bad("image block without a source").param("messages"))?;
    match s.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let mt = s.get("media_type").and_then(Value::as_str).unwrap_or("image/png");
            let data = s.get("data").and_then(Value::as_str).unwrap_or_default();
            Ok(format!("data:{mt};base64,{data}"))
        }
        Some("url") => Ok(s.get("url").and_then(Value::as_str).unwrap_or_default().to_string()),
        t => Err(ApiError::bad(format!("image source type {t:?} is not supported (base64, url)")).param("messages")),
    }
}

/// An Anthropic Messages request (`/v1/messages`) as the OpenAI chat request it means: the
/// system prompt as a system message, `tool_use` blocks as tool calls, `tool_result` blocks as tool
/// messages, images as image parts, `thinking` as the thinking switch, the tools and tool choice
/// in OpenAI's shape. Consecutive messages of one role are one turn, as Anthropic merges them.
///
/// Thinking blocks of earlier replies whose signature `signer` verifies become the assistant
/// message's `reasoning_content` ([`Message::reasoning`]: the chat formats that keep a past
/// reply's reasoning write it, DeepSeek V4 / V4.1 for the replies after the last user message
/// and for all of them with tools; the others leave it out, and `count_tokens` counts it within
/// the current tool loop).
/// Blocks that fail (edited, signed by another server or before a restart with a random key, or
/// no signer) are dropped without an error, as are `redacted_thinking` blocks, Anthropic's server
/// tool blocks, and the fields that do not change the reply (`cache_control`, `metadata`, ...).
fn anthropic_to_openai(v: &Value, signer: Option<&super::sign::ThinkingSigner>) -> ApiResult<Value> {
    let bad = |m: &str, p: &'static str| ApiError::bad(m.to_string()).param(p);
    let mut msgs: Vec<Value> = Vec::new();
    match v.get("system") {
        None | Some(Value::Null) => {}
        Some(s) => {
            let t = anthropic_text(s);
            if !t.is_empty() {
                msgs.push(json!({ "role": "system", "content": t }));
            }
        }
    }
    for m in v
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| bad("messages must be an array", "messages"))?
    {
        let role = m.get("role").and_then(Value::as_str).unwrap_or_default();
        let content = m.get("content").unwrap_or(&Value::Null);
        let blocks: Vec<Value> = match content {
            Value::String(s) => vec![json!({ "type": "text", "text": s })],
            Value::Array(a) => a.clone(),
            _ => return Err(bad("content must be a string or an array of blocks", "messages")),
        };
        match role {
            "assistant" => {
                let mut text = String::new();
                let mut thinking = String::new();
                let mut calls = Vec::new();
                for b in &blocks {
                    match b.get("type").and_then(Value::as_str) {
                        Some("text") => text.push_str(b.get("text").and_then(Value::as_str).unwrap_or_default()),
                        Some("tool_use") => calls.push(json!({
                            "id": b.get("id").cloned().unwrap_or(Value::Null),
                            "type": "function",
                            "function": { "name": b.get("name").cloned().unwrap_or(Value::Null), "arguments": b.get("input").cloned().unwrap_or(json!({})) },
                        })),
                        Some("thinking") => {
                            let t = b.get("thinking").and_then(Value::as_str).unwrap_or_default();
                            let sig = b.get("signature").and_then(Value::as_str).unwrap_or_default();
                            if !t.is_empty() && signer.is_some_and(|s| s.verify(t, sig)) {
                                thinking.push_str(t);
                            }
                        }
                        _ => {} // redacted_thinking, server tool blocks
                    }
                }
                // Consecutive assistant messages are one turn.
                if let Some(prev) = msgs
                    .last_mut()
                    .filter(|m| m["role"] == "assistant" && m.get("tool_calls").is_none())
                {
                    let mut t = prev["content"].as_str().unwrap_or_default().to_string();
                    t.push_str(&text);
                    prev["content"] = t.into();
                    if !thinking.is_empty() {
                        let mut r = prev
                            .get("reasoning_content")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        r.push_str(&thinking);
                        prev["reasoning_content"] = r.into();
                    }
                    if !calls.is_empty() {
                        prev["tool_calls"] = Value::Array(calls);
                    }
                    continue;
                }
                let mut msg = json!({ "role": "assistant", "content": text });
                // (An extension: a message's task, as the chat endpoint takes it.)
                if let Some(task) = m.get("task").filter(|t| !t.is_null()) {
                    msg["task"] = task.clone();
                }
                if !thinking.is_empty() {
                    msg["reasoning_content"] = thinking.into();
                }
                if !calls.is_empty() {
                    msg["tool_calls"] = Value::Array(calls);
                }
                msgs.push(msg);
            }
            "user" => {
                let mut parts: Vec<Value> = Vec::new();
                for b in &blocks {
                    match b.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            parts.push(json!({ "type": "text", "text": b.get("text").and_then(Value::as_str).unwrap_or_default() }))
                        }
                        Some("image") => parts.push(json!({ "type": "image_url", "image_url": { "url": anthropic_image(b)? } })),
                        Some("tool_result") => {
                            let c = b.get("content").unwrap_or(&Value::Null);
                            let failed = b.get("is_error").and_then(Value::as_bool) == Some(true);
                            let inner = c.as_array().map(Vec::as_slice).unwrap_or_default();
                            let id = b.get("tool_use_id").cloned().unwrap_or(Value::Null);
                            // A result with images: its blocks in order (the chat formats that
                            // take images in a tool result render them, DeepSeek V4.1).
                            if inner.iter().any(|r| r["type"] == "image") {
                                let mut content = Vec::new();
                                if failed {
                                    content.push(json!({ "type": "text", "text": "Error:" }));
                                }
                                for r in inner {
                                    match r.get("type").and_then(Value::as_str) {
                                        Some("text") => {
                                            let text = r.get("text").and_then(Value::as_str).unwrap_or_default();
                                            content.push(json!({ "type": "text", "text": text }))
                                        }
                                        Some("image") => {
                                            content.push(json!({ "type": "image_url", "image_url": { "url": anthropic_image(r)? } }))
                                        }
                                        _ => {}
                                    }
                                }
                                msgs.push(json!({ "role": "tool", "tool_call_id": id, "content": content }));
                                continue;
                            }
                            let mut t = anthropic_text(c);
                            if failed {
                                t = format!("Error: {t}");
                            }
                            msgs.push(json!({ "role": "tool", "tool_call_id": id, "content": t }));
                        }
                        Some("document") => {
                            // A plain-text document: its text.
                            if let Some(d) = b.pointer("/source/data").and_then(Value::as_str)
                                && b.pointer("/source/type").and_then(Value::as_str) == Some("text")
                            {
                                parts.push(json!({ "type": "text", "text": d }));
                            }
                        }
                        _ => {}
                    }
                }
                if !parts.is_empty() {
                    // Consecutive user messages are one turn.
                    if let Some(prev) = msgs.last_mut().filter(|m| m["role"] == "user")
                        && let Some(a) = prev["content"].as_array_mut()
                    {
                        a.extend(parts);
                    } else {
                        msgs.push(json!({ "role": "user", "content": parts }));
                    }
                    if let (Some(task), Some(last)) = (m.get("task").filter(|t| !t.is_null()), msgs.last_mut()) {
                        last["task"] = task.clone();
                    }
                }
            }
            // (Some clients put system turns among the messages.)
            "system" => {
                let t = anthropic_text(content);
                if !t.is_empty() {
                    msgs.push(json!({ "role": "system", "content": t }));
                }
            }
            // (An extension: DeepSeek's encoders' role, as the chat endpoint takes it.)
            "latest_reminder" => msgs.push(json!({ "role": "latest_reminder", "content": anthropic_text(content) })),
            r => return Err(bad(&format!("unknown message role {r:?} (user, assistant)"), "messages")),
        }
    }
    let mut out = json!({ "model": v.get("model").cloned().unwrap_or(Value::Null), "messages": msgs });
    for (from, to) in [
        ("max_tokens", "max_tokens"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("no_repeat_ngram_size", "no_repeat_ngram_size"),
        ("stop_sequences", "stop"),
        ("stream", "stream"),
        // (Extensions, as the chat endpoint takes them.)
        ("drop_thinking", "drop_thinking"),
        ("truncate_history_thinking", "truncate_history_thinking"),
        ("response_format", "response_format"),
        ("return_token_ids", "return_token_ids"),
        ("pan_and_scan", "pan_and_scan"),
        ("max_soft_tokens", "max_soft_tokens"),
    ] {
        if let Some(x) = v.get(from).filter(|x| !x.is_null()) {
            out[to] = x.clone();
        }
    }
    // Messages and count_tokens must pass exactly the same schema and
    // effort to the chat template. The beta API called this output_format.
    let config = &v["output_config"];
    if !config.is_null() && !config.is_object() {
        return Err(bad("output_config must be an object", "output_config"));
    }
    let effort = &config["effort"];
    if !effort.is_null() {
        if !matches!(effort.as_str(), Some("low" | "medium" | "high" | "xhigh" | "max")) {
            return Err(bad(
                "output_config.effort must be low, medium, high, xhigh or max",
                "output_config.effort",
            ));
        }
        out["reasoning_effort"] = effort.clone();
    }
    for (path, format) in [("output_config.format", &config["format"]), ("output_format", &v["output_format"])] {
        if format.is_null() {
            continue;
        }
        if !out["response_format"].is_null() {
            return Err(bad(
                "specify only one of output_config.format, output_format and response_format",
                path,
            ));
        }
        if format["type"] != "json_schema" || !format["schema"].is_object() {
            return Err(bad(&format!("{path} requires type json_schema and a schema object"), path));
        }
        out["response_format"] = json!({"type": "json_schema", "schema": format["schema"]});
    }
    match v.pointer("/thinking/type").and_then(Value::as_str) {
        Some("enabled" | "adaptive") => out["think"] = true.into(),
        Some("disabled") => out["think"] = false.into(),
        _ => {}
    }
    if let Some(tools) = v.get("tools").and_then(Value::as_array) {
        // Client tools only: Anthropic's server tools (web search, code execution) have a type.
        let list: Vec<Value> = tools
            .iter()
            .filter(|t| t.get("type").and_then(Value::as_str).is_none_or(|ty| ty == "custom"))
            .map(|t| {
                json!({ "type": "function", "function": {
                    "name": t.get("name").cloned().unwrap_or(Value::Null),
                    "description": t.get("description").cloned().unwrap_or(Value::Null),
                    "parameters": t.get("input_schema").cloned().unwrap_or(json!({ "type": "object", "properties": {} })),
                }})
            })
            .collect();
        if !list.is_empty() {
            out["tools"] = Value::Array(list);
        }
    }
    if let Some(tc) = v.get("tool_choice").filter(|t| !t.is_null())
        && out.get("tools").is_some()
    {
        out["tool_choice"] = match tc.get("type").and_then(Value::as_str) {
            Some("any") => "required".into(),
            Some("none") => "none".into(),
            Some("tool") => json!({ "type": "function", "function": { "name": tc.get("name").cloned().unwrap_or(Value::Null) } }),
            _ => "auto".into(),
        };
    }
    Ok(out)
}

fn anthropic_stop(c: &Choice) -> &'static str {
    match c.finish {
        _ if c.stop_sequence.is_some() => "stop_sequence",
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        _ => "end_turn",
    }
}

/// An error in Anthropic's shape (`{"type": "error", "error": {"type", "message"}}`).
fn anthropic_error(e: &ApiError) -> Value {
    let kind = match e.status {
        400 | 405 | 413 | 415 | 422 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        503 => "overloaded_error",
        _ => "api_error",
    };
    json!({ "type": "error", "error": { "type": kind, "message": e.message } })
}

/// Whether `path` is an endpoint of Anthropic's API (errors in its shape).
pub(super) fn is_anthropic_path(path: &str) -> bool {
    let p = path.trim_end_matches('/');
    let p = p.strip_prefix("/v1").unwrap_or(p);
    p == "/messages" || p == "/messages/count_tokens"
}

/// An error of an Anthropic endpoint as its response.
pub(super) fn anthropic_error_response(e: &ApiError) -> ApiResponse {
    ApiResponse::json(e.status, &anthropic_error(e))
}

fn anthropic_tool_id(api: &Api) -> String {
    api.new_id("toolu_")
}

/// `POST /v1/messages`: Anthropic's Messages API (what Claude Code and the `anthropic` SDKs
/// speak) over the chat models: system prompt, text and image blocks, tools with `tool_use` /
/// `tool_result` blocks, thinking (`thinking` blocks), `max_tokens`, `stop_sequences`, sampling,
/// and streaming in Anthropic's event format. Errors have Anthropic's shape.
pub(super) fn messages(api: &Arc<Api>, body: &Value, session: Option<&str>) -> ApiResult<Output> {
    match messages_inner(api, body, session) {
        Ok(o) => Ok(o),
        Err(e) => Ok(Output::Full(ApiResponse::json(e.status, &anthropic_error(&e)))),
    }
}

/// The thinking blocks (and redacted ones) of a request's assistant turns: (verified, dropped).
fn thinking_blocks(api: &Api, body: &Value) -> (usize, usize) {
    let (mut ok, mut dropped) = (0, 0);
    let msgs = body.get("messages").and_then(Value::as_array).into_iter().flatten();
    for b in msgs.filter_map(|m| m.get("content").and_then(Value::as_array)).flatten() {
        match b.get("type").and_then(Value::as_str) {
            Some("thinking") => {
                let t = b.get("thinking").and_then(Value::as_str).unwrap_or_default();
                let s = b.get("signature").and_then(Value::as_str).unwrap_or_default();
                if api.signer.verify(t, s) { ok += 1 } else { dropped += 1 }
            }
            Some("redacted_thinking") => dropped += 1,
            _ => {}
        }
    }
    (ok, dropped)
}

/// The most `stop` sequences OpenAI's endpoints take.
const OPENAI_MAX_STOP: usize = 16;

/// The most `stop_sequences` a Messages request takes: Anthropic documents no limit, and a
/// client written for it may pass more than OpenAI's 16; a bound still keeps a request from
/// making every streamed token scan an unbounded list.
const ANTHROPIC_MAX_STOP: usize = 1024;

/// A Messages request as the chat request it is run as.
fn anthropic_request(body: &Value, signer: Option<&super::sign::ThinkingSigner>) -> ApiResult<ChatRequest> {
    ChatRequest::parse_with(&anthropic_to_openai(body, signer)?, ANTHROPIC_MAX_STOP)
}

fn messages_inner(api: &Arc<Api>, body: &Value, session: Option<&str>) -> ApiResult<Output> {
    if body["max_tokens"].is_null() {
        return Err(ApiError::bad("max_tokens is required").param("max_tokens"));
    }
    let req = anthropic_request(body, Some(&api.signer))?.resolved(api, session)?;
    api.models.check_chat(&req.model)?;
    req.check_images(api)?;
    if api.opts.log {
        let (ok, dropped) = thinking_blocks(api, body);
        if ok + dropped > 0 {
            eprintln!("[messages: thinking blocks sent back: {ok} verified, {dropped} dropped]");
        }
    }
    let id = api.new_id("msg_");
    if req.params.stream {
        let api = api.clone();
        return Ok(Output::Stream {
            content_type: "text/event-stream".into(),
            producer: Box::new(move |sink| {
                stream_messages(&api, &req, &id, sink);
                api.flush_prompt_cache_later(&req.model);
            }),
        });
    }
    let choices = run_chat(api, &req, &id, &mut |_, _, _, _| true, None)?;
    api.flush_prompt_cache_later(&req.model);
    let c = choices.first().ok_or_else(|| ApiError::new(499, "the client closed the request"))?;
    let mut content = Vec::new();
    if !c.thinking.is_empty() {
        content.push(json!({ "type": "thinking", "thinking": c.thinking, "signature": api.signer.sign(&c.thinking) }));
    }
    if text_block(&c.text, &c.thinking, c.tool_calls.len()) {
        content.push(json!({ "type": "text", "text": c.text }));
    }
    for t in &c.tool_calls {
        content
            .push(json!({ "type": "tool_use", "id": anthropic_tool_id(api), "name": t.name, "input": Value::Object(t.arguments.clone()) }));
    }
    let mut body = json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": req.name,
        "content": content,
        "stop_reason": anthropic_stop(c),
        "stop_sequence": c.stop_sequence,
        "usage": {
            "input_tokens": c.prompt_tokens - c.cached_tokens,
            "cache_read_input_tokens": c.cached_tokens,
            "cache_creation_input_tokens": 0,
            "output_tokens": c.completion_tokens,
        },
    });
    if let Some((prompt, reply)) = &c.token_ids {
        (body["prompt_token_ids"], body["token_ids"]) = (json!(prompt), json!(reply));
    }
    Ok(Output::Full(ApiResponse::json(200, &body)))
}

/// Whether an unstreamed `/v1/messages` reply has a `text` block: its text when there is some,
/// and an empty one only for a reply with nothing else (as before). Until December 2026 a
/// reply cut inside its reasoning (`max_tokens`) had an empty `text` block after its
/// `thinking` block, which the streamed form of the same reply does not have and which a
/// client cannot send back (an empty text block is refused by Anthropic's API).
fn text_block(text: &str, thinking: &str, tool_calls: usize) -> bool {
    !text.is_empty() || (tool_calls == 0 && thinking.is_empty())
}

fn event(sink: Sink, name: &str, v: &Value) -> bool {
    sink(format!("event: {name}\ndata: {v}\n\n").as_bytes())
}

/// The streamed form: `message_start`, a `thinking` and / or `text` content block with its
/// deltas (a thinking block ends with its `signature_delta`), a `tool_use` block per call (its
/// input in one `input_json_delta`), `message_delta` with the stop reason and `message_stop`;
/// `ping` while the model loads or reads the prompt.
///
/// `message_start` carries the prompt's usage, as Anthropic's API does (clients such as Claude
/// Code and the SDKs' message accumulators take `input_tokens` and `cache_read_input_tokens`
/// from it; the final counts come again in `message_delta`): it goes out once the prompt is
/// rendered and matched against the cache, before it is read ([`crate::generate::with_prompt_known`]),
/// after the pings of a model that loads or a request that waits. A request that fails
/// before then gets it with zeros, then its error.
fn stream_messages(api: &Api, req: &ChatRequest, id: &str, sink: Sink) {
    let started = std::cell::Cell::new(false);
    // `message_start` with the prompt's usage, once.
    let open = |s: &mut dyn FnMut(&[u8]) -> bool, input: usize, cached: usize| -> bool {
        if started.replace(true) {
            return true;
        }
        let start = json!({
            "type": "message_start",
            "message": {
                "id": id, "type": "message", "role": "assistant", "model": req.name, "content": [],
                "stop_reason": null, "stop_sequence": null,
                "usage": { "input_tokens": input, "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0, "output_tokens": 0 },
            },
        });
        event(s, "message_start", &start)
    };
    let out = std::cell::RefCell::new(&mut *sink);
    // The open block: its index and whether it is thinking.
    let mut block: Option<(usize, bool)> = None;
    // The open thinking block's text, signed when it closes.
    let thought = std::cell::RefCell::new(String::new());
    let close = |s: &mut dyn FnMut(&[u8]) -> bool, (i, thinking): (usize, bool)| {
        if thinking {
            let sig = api.signer.sign(&std::mem::take(&mut *thought.borrow_mut()));
            let d = json!({ "type": "content_block_delta", "index": i, "delta": { "type": "signature_delta", "signature": sig } });
            if !event(s, "content_block_delta", &d) {
                return false;
            }
        }
        event(s, "content_block_stop", &json!({ "type": "content_block_stop", "index": i }))
    };
    let mut next = 0usize;
    let mut last_ping: Option<std::time::Instant> = None;
    let mut known = |total: usize, cached: usize| {
        let mut s = out.borrow_mut();
        open(&mut **s, total.saturating_sub(cached), cached);
    };
    let r = crate::generate::with_prompt_known(&mut known, || {
        run_chat(
            api,
            req,
            id,
            &mut |_, text, thinking, _| {
                let mut s = out.borrow_mut();
                if !open(&mut **s, 0, 0) {
                    return false;
                }
                if block.is_some_and(|(_, t)| t != thinking) && !close(&mut **s, block.take().unwrap()) {
                    return false;
                }
                if block.is_none() {
                    let cb = if thinking {
                        json!({ "type": "thinking", "thinking": "", "signature": "" })
                    } else {
                        json!({ "type": "text", "text": "" })
                    };
                    if !event(
                        &mut **s,
                        "content_block_start",
                        &json!({ "type": "content_block_start", "index": next, "content_block": cb }),
                    ) {
                        return false;
                    }
                    block = Some((next, thinking));
                    next += 1;
                }
                let delta = if thinking {
                    thought.borrow_mut().push_str(text);
                    json!({ "type": "thinking_delta", "thinking": text })
                } else {
                    json!({ "type": "text_delta", "text": text })
                };
                let i = block.unwrap().0;
                event(
                    &mut **s,
                    "content_block_delta",
                    &json!({ "type": "content_block_delta", "index": i, "delta": delta }),
                )
            },
            // At most one ping a second.
            Some(&mut |_| {
                if last_ping.is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(1)) {
                    return true;
                }
                last_ping = Some(std::time::Instant::now());
                (out.borrow_mut())(b"event: ping\ndata: {\"type\": \"ping\"}\n\n")
            }),
        )
    });
    let sink = out.into_inner();
    match r {
        Ok(choices) => {
            let Some(c) = choices.first() else { return };
            if !open(sink, c.prompt_tokens - c.cached_tokens, c.cached_tokens) {
                return;
            }
            if let Some(b) = block.take() {
                close(sink, b);
            }
            for t in &c.tool_calls {
                let cb = json!({ "type": "tool_use", "id": anthropic_tool_id(api), "name": t.name, "input": {} });
                event(
                    sink,
                    "content_block_start",
                    &json!({ "type": "content_block_start", "index": next, "content_block": cb }),
                );
                let args = Value::Object(t.arguments.clone()).to_string();
                let d =
                    json!({ "type": "content_block_delta", "index": next, "delta": { "type": "input_json_delta", "partial_json": args } });
                event(sink, "content_block_delta", &d);
                event(sink, "content_block_stop", &json!({ "type": "content_block_stop", "index": next }));
                next += 1;
            }
            let d = json!({
                "type": "message_delta",
                "delta": { "stop_reason": anthropic_stop(c), "stop_sequence": c.stop_sequence },
                "usage": { "input_tokens": c.prompt_tokens - c.cached_tokens, "cache_read_input_tokens": c.cached_tokens, "output_tokens": c.completion_tokens },
            });
            event(sink, "message_delta", &d);
            event(sink, "message_stop", &json!({ "type": "message_stop" }));
        }
        Err(e) => {
            if open(sink, 0, 0) {
                event(sink, "error", &anthropic_error(&e));
            }
        }
    }
}

/// `POST /v1/messages/count_tokens` uses the formatted prompt, including
/// DeepSeek V4.1 image positions. Fall back to a tokenizer estimate when
/// the attachments need an encoder or the chat endpoint would refuse the input.
pub(super) fn count_tokens(api: &Arc<Api>, body: &Value) -> ApiResult<Output> {
    let r = (|| -> ApiResult<Value> {
        let oa = anthropic_to_openai(body, Some(&api.signer))?;
        if let Some(n) = exact_count(api, &oa)? {
            return Ok(json!({ "input_tokens": n }));
        }
        let model = oa
            .get("model")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::bad("model is required").param("model"))?;
        // (`MODEL@PROFILE` counts as `MODEL`: the profile's adapter does not change the prompt.)
        let model = &super::learn::resolve(api, model)?.0;
        api.models.check_chat(model)?;
        let mut text = String::new();
        let mut n_msgs = 0;
        let msgs = oa["messages"].as_array().cloned().unwrap_or_default();
        // The current tool loop (after the last user turn): its replies' reasoning is in the context.
        let loop_start = msgs.iter().rposition(|m| m["role"] == "user").unwrap_or(0);
        for (k, m) in msgs.iter().enumerate() {
            n_msgs += 1;
            if k > loop_start
                && let Some(r) = m["reasoning_content"].as_str()
            {
                text.push_str(r);
            }
            match &m["content"] {
                Value::String(s) => text.push_str(s),
                Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).for_each(|t| text.push_str(t)),
                _ => {}
            }
            for c in m["tool_calls"].as_array().into_iter().flatten() {
                text.push_str(&c["function"].to_string());
            }
            text.push('\n');
        }
        if let Some(t) = oa.get("tools") {
            text.push_str(&t.to_string());
        }
        let lease = api.models.acquire_chat(model, None)?;
        let n = lease
            .pool
            .tokenizer()
            .encode(text.as_str(), false)
            .map_err(ApiError::internal)?
            .len();
        Ok(json!({ "input_tokens": n + 4 * n_msgs }))
    })();
    Ok(Output::Full(match r {
        Ok(v) => ApiResponse::json(200, &v),
        Err(e) => ApiResponse::json(e.status, &anthropic_error(&e)),
    }))
}

/// Tokenize exactly what generation would read, including role markers,
/// tools and history. Counting does not take a session or start a new turn.
///
/// DeepSeek V4.1 and MiniCPM-o can size image spans without running
/// the vision tower. MiniCPM-o can also count sampled frames and audio.
/// Other media can require an encoder, in which case Messages estimates.
fn exact_count(api: &Api, oa: &Value) -> ApiResult<Option<usize>> {
    let Ok(mut req) = ChatRequest::parse_with(oa, ANTHROPIC_MAX_STOP) else {
        return Ok(None);
    };
    req.model = super::learn::resolve(api, &req.name)?.0;
    api.models.check_chat(&req.model)?;
    let lease = api.models.acquire_chat(&req.model, None)?;
    if req.has_images()
        && !lease.pool.counts_minicpmo_media()
        && lease
            .pool
            .chat_format()
            .conversation_prompt(&crate::chat::Conversation::default())
            .is_none()
    {
        return Ok(None);
    }
    Ok(prompt_tokens(api, &lease, &req).ok().map(|ids| ids.len()))
}

/// Follow the chat engine's settings and date without starting a turn.
/// Both count endpoints and /tokenize use the same rendering.
fn prompt_tokens(api: &Api, lease: &super::registry::ChatLease<'_>, req: &ChatRequest) -> ApiResult<Vec<u32>> {
    let (fmt, spec) = (lease.pool.chat_format(), lease.spec().clone());
    let mut temp = TempFiles::default();
    let messages = req.messages(api, &mut temp)?;
    let mut c = ChatConfig::default();
    configure_chat(&mut c, &spec, req.think, &req.tools, req.params.max_tokens);
    req.configure_effort(fmt, &mut c, &spec);
    // Follow Engine::chat's date precedence without opening a session or dating a new turn.
    let started = lease
        .pool
        .conversation_time(&c.system, &messages)
        .or_else(super::activity::conversation_time)
        .unwrap_or_else(|| api.opts.prompt_clock.now());
    let _date = crate::clock::prompt_dated(started);
    crate::engine::encode_prompt(fmt, lease.pool.tokenizer(), &c, &messages, &mut |media| {
        lease
            .pool
            .media_placeholders(media)?
            .ok_or_else(|| anyhow::anyhow!("this model's attachments are counted by its encoder"))
    })
    .map_err(|e| ApiError::bad(format!("could not encode prompt: {e}")).param("messages"))
}

// ---- completions ------------------------------------------------------------------------------

#[derive(Hash, PartialEq, Eq)]
enum Prompt {
    Text(String),
    Tokens(Vec<u32>),
}

/// Both text endpoints take a single input or a batch. Keep token arrays intact, including
/// partial UTF-8 bytes, special tokens and segmentations the tokenizer would normalize.
fn prompts(body: &Value, key: &'static str, limit: usize) -> ApiResult<Vec<Prompt>> {
    let invalid = || ApiError::bad(format!("{key} must be text, token ids or an array of these")).param(key);
    let inputs = match body.get(key) {
        Some(Value::Array(a)) if !a.is_empty() && !a[0].is_number() => a.as_slice(),
        Some(input) => std::slice::from_ref(input),
        None => return Err(invalid()),
    };
    if inputs.len() > limit {
        return Err(ApiError::bad(format!("at most {limit} {key}s")).param(key));
    }
    inputs
        .iter()
        .map(|input| match input {
            Value::String(s) => Ok(Prompt::Text(s.clone())),
            Value::Array(a) if !a.is_empty() => {
                let ids = a
                    .iter()
                    .map(|t| t.as_u64().and_then(|id| u32::try_from(id).ok()))
                    .collect::<Option<Vec<_>>>();
                Ok(Prompt::Tokens(ids.ok_or_else(|| {
                    ApiError::bad("token ids must be unsigned 32-bit integers").param(key)
                })?))
            }
            _ => Err(invalid()),
        })
        .collect()
}

/// `POST /v1/completions`: raw continuations, no chat template.
pub(super) fn completions(api: &Arc<Api>, body: &Value) -> ApiResult<Output> {
    let model = string(body, "model")?
        .ok_or_else(|| ApiError::bad("model is required").param("model"))?
        .to_string();
    let prompts = prompts(body, "prompt", 32)?;
    let suffix = string(body, "suffix")?.filter(|s| !s.is_empty()).map(str::to_owned);
    if count(body, "best_of")?.is_some_and(|b| b != 1) {
        return Err(ApiError::bad("best_of is not supported").param("best_of"));
    }
    let mut params = Gen::parse(body, 8)?;
    // OpenAI's default for this endpoint.
    params.max_tokens.get_or_insert(16);
    let echo = boolean(body, "echo")?.unwrap_or(false);
    if params.stream && prompts.len() > 1 {
        return Err(ApiError::bad("several prompts cannot be streamed").param("prompt"));
    }
    api.models.check_chat(&model)?;
    let id = api.new_id("cmpl-");
    let created = now();
    let job = Completion {
        model,
        prompts,
        suffix,
        params,
        echo,
    };
    if job.params.stream {
        let api = api.clone();
        return Ok(Output::Stream {
            content_type: "text/event-stream".into(),
            producer: Box::new(move |sink| {
                let chunk = |text: &str, finish: Value, logprobs: Value| {
                    json!({
                        "id": id, "object": "text_completion", "created": created, "model": job.model,
                        "choices": [{ "index": 0, "text": text, "logprobs": logprobs, "finish_reason": finish }],
                    })
                };
                let mut offset = 0;
                let mut echo = job.echo;
                let mut piece = |sink: Sink, _: usize, t: &str, l: &[LogEntry]| {
                    let logprobs = if job.params.logprobs.is_some() {
                        LogEntry::legacy(l, offset)
                    } else {
                        Value::Null
                    };
                    // A stop prefix may delay a token's logprob past some of its text.
                    if std::mem::take(&mut echo) {
                        offset = t.chars().count();
                    } else {
                        offset += l.iter().map(|e| e.token.chars().count()).sum::<usize>();
                    }
                    sse(sink, &chunk(t, Value::Null, logprobs))
                };
                let out = std::cell::RefCell::new(&mut *sink);
                let mut stages = Stages::new(&job.model, job.params.progress);
                let r = job.run(
                    &api,
                    &mut |i, t, l| piece(&mut **out.borrow_mut(), i, t, l),
                    Some(&mut |st| stages.render(st).is_none_or(|s| (out.borrow_mut())(s.as_bytes()))),
                );
                match r {
                    Ok(choices) => {
                        if let Some(c) = choices.first() {
                            sse(sink, &chunk("", c.finish.into(), Value::Null));
                        }
                        if job.params.include_usage {
                            let u = json!({
                                "id": id, "object": "text_completion", "created": created, "model": job.model,
                                "choices": [], "usage": usage(&choices),
                            });
                            sse(sink, &u);
                        }
                    }
                    Err(e) => {
                        sse(sink, &e.to_json());
                    }
                }
                sink(b"data: [DONE]\n\n");
                api.flush_prompt_cache_later(&job.model);
            }),
        });
    }
    let choices = job.run(api, &mut |_, _, _| true, None)?;
    api.flush_prompt_cache_later(&job.model);
    let list: Vec<Value> = choices
        .iter()
        .enumerate()
        .map(|(i, c)| {
            // Offsets count from the start of `text`, after an echoed prompt.
            let echoed = if job.echo {
                c.text.chars().count().saturating_sub(c.generated_chars)
            } else {
                0
            };
            let logprobs = c.logprobs.as_deref().map(|l| LogEntry::legacy(l, echoed));
            json!({ "index": i, "text": c.text, "logprobs": logprobs, "finish_reason": c.finish })
        })
        .collect();
    let completion: usize = choices.iter().map(|c| c.completion_tokens).sum();
    let prompt: usize = choices.iter().step_by(job.params.n).map(|c| c.prompt_tokens).sum();
    let cached: usize = choices.iter().step_by(job.params.n).map(|c| c.cached_tokens).sum();
    Ok(Output::Full(ApiResponse::json(
        200,
        &json!({
            "id": id, "object": "text_completion", "created": created, "model": job.model, "choices": list,
            "usage": { "prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
                "prompt_tokens_details": { "cached_tokens": cached } },
        }),
    )))
}

struct Completion {
    model: String,
    prompts: Vec<Prompt>,
    suffix: Option<String>,
    params: Gen,
    echo: bool,
}

impl Completion {
    /// Every prompt `n` times; `emit(choice, text, log probabilities)` streams.
    fn run(
        &self,
        api: &Api,
        emit: &mut dyn FnMut(usize, &str, &[LogEntry]) -> bool,
        on: Option<OnStage<'_, '_>>,
    ) -> ApiResult<Vec<Choice>> {
        let mut on = on;
        let lease = api.models.acquire_chat(&self.model, on.as_deref_mut())?;
        // (Matched as a one-message conversation.)
        let first = match self.prompts.first() {
            Some(Prompt::Text(s)) => s.as_str(),
            _ => "",
        };
        let mut engine = lease.engine(&[crate::engine::Message::user(first)], None, on.as_deref_mut())?;
        let mut reading = |done: usize, total: usize| {
            super::activity::prompt(done, total);
            if let Some(on) = on.as_deref_mut() {
                on(&Stage::Prompt { done, total });
            }
        };
        let spec = lease.spec().clone();
        let engine = &mut *engine;
        let c = engine.config_mut();
        c.max_tokens = self.params.max_tokens.unwrap_or(16);
        // A raw continuation: nothing of the last chat request constrains it.
        c.response_format = ResponseFormat::Text;
        c.tool_choice = ToolChoice::Auto;
        c.logprobs = self.params.logprobs;
        c.no_repeat_ngram = self.params.no_repeat_ngram(&spec);
        let seed = self.params.seed.unwrap_or_else(random_seed);
        let mut out = Vec::new();
        for p in &self.prompts {
            // Echo the original prefix only. The suffix and control
            // tokens are model input and contribute to prompt usage.
            let infill;
            let input = if let Some(suffix) = self.suffix.as_deref() {
                let tok = engine.tokenizer();
                let ids = match p {
                    Prompt::Text(text) => tok.encode_infill(text, suffix),
                    Prompt::Tokens(ids) => {
                        tok.validate_ids(ids, engine.info().vocab_size)
                            .map_err(|e| ApiError::bad(e.to_string()).param("prompt"))?;
                        tok.encode_infill_ids(ids, suffix)
                    }
                }
                .map_err(|e| ApiError::bad(e.to_string()).param("suffix"))?;
                infill = Prompt::Tokens(ids);
                &infill
            } else {
                p
            };
            let echo = match p {
                _ if !self.echo => String::new(),
                Prompt::Text(s) => s.clone(),
                Prompt::Tokens(ids) => {
                    // Validate before streaming the echo. complete_ids_cached checks again before inference.
                    engine
                        .tokenizer()
                        .validate_ids(ids, engine.info().vocab_size)
                        .map_err(|e| ApiError::bad(format!("{e:#}")).param("prompt"))?;
                    engine
                        .tokenizer()
                        .decode(ids, false)
                        .map_err(|e| ApiError::bad(format!("decode the prompt tokens: {e}")).param("prompt"))?
                }
            };
            for choice in 0..self.params.n {
                let k = out.len();
                engine.set_sampling(self.params.sampling(&spec, choice_seed(seed, k)));
                let mut filter = StopFilter::new(&self.params.stop);
                let mut text = echo.clone();
                if self.echo && !emit(k, &echo, &[]) {
                    break;
                }
                let mut gone = false;
                let echoed = text.chars().count();
                let mut logs = LogCollector::new(engine, self.params.logprobs.is_some());
                let reply = crate::generate::with_prefill_progress(&mut reading, || {
                    let mut delta = |d: &crate::engine::Delta| {
                        logs.push(d.logprob);
                        super::activity::token();
                        let t = filter.push(d.text);
                        text.push_str(&t);
                        gone |= (!t.is_empty() && !emit(k, &t, &logs.take(filter.held.len()))) || super::activity::cancelled();
                        if gone || filter.hit { Flow::Stop } else { Flow::Continue }
                    };
                    match input {
                        Prompt::Text(s) => engine.complete_cached(s, &mut delta),
                        Prompt::Tokens(ids) => engine.complete_ids_cached(ids, &mut delta),
                    }
                })
                .map_err(|e| ApiError::bad(format!("{e:#}")).param("prompt"))?;
                if choice == 0 {
                    lease.record_prompt(&reply.stats);
                }
                let rest = filter.finish();
                let (logprobs, last) = logs.finish(filter.hit);
                if !rest.is_empty() || !last.is_empty() {
                    text.push_str(&rest);
                    emit(k, &rest, &last);
                }
                if gone {
                    return Ok(out);
                }
                out.push(Choice {
                    logprobs,
                    generated_chars: text.chars().count() - echoed,
                    finish: finish_reason(&reply, filter.hit),
                    stop_sequence: filter.which.take(),
                    text,
                    thinking: String::new(),
                    tool_calls: Vec::new(),
                    prompt_tokens: reply.stats.prompt_tokens + reply.stats.cached_tokens,
                    cached_tokens: reply.stats.cached_tokens,
                    host: reply.stats.host.clone(),
                    completion_tokens: reply.stats.generated_tokens,
                    reasoning_tokens: 0,
                    token_ids: None,
                });
            }
        }
        Ok(out)
    }
}

// ---- perturbations (CellGemma) ---------------------------------------------------------------

/// `POST /v1/perturbations`: CellGemma's predicted expression response of a control cell to a
/// perturbation ([`crate::cellgemma::PerturbationRequest::from_json`] for the fields, besides
/// `model`; [`crate::cellgemma::Prediction::to_json`] for the response).
pub(super) fn perturbations(api: &Arc<Api>, body: &Value) -> ApiResult<Output> {
    let model = string(body, "model")?.ok_or_else(|| ApiError::bad("model is required").param("model"))?;
    // (Checked before the model is acquired: a malformed request loads nothing.)
    crate::cellgemma::PerturbationRequest::from_json(body).map_err(|e| ApiError::bad(format!("{e:#}")))?;
    api.models.check_chat(model)?;
    let lease = api.models.acquire_chat(model, None)?;
    let mut engine = lease.engine(&[], None, None)?;
    let mut body = body.clone();
    // Sampled unless the request gives a seed: a fresh one per request, reported back.
    if body.get("seed").is_none_or(Value::is_null) {
        body["seed"] = random_seed().into();
    }
    let out = crate::generate::with_prefill_progress(&mut |done, total| super::activity::prompt(done, total), || {
        engine.perturb_json(&body)
    })
    .map_err(|e| ApiError::bad(format!("{e:#}")))?;
    Ok(Output::Full(ApiResponse::json(200, &out)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{ApiRequest, ServerOptions, keys::tests::TempDir};

    fn request(api: &Arc<Api>, path: &str, body: Value, status: u16) -> Value {
        let res = api.handle(&ApiRequest::post_json(path, &body.to_string())).collect();
        let v: Value = serde_json::from_slice(&res.body).unwrap();
        assert_eq!(res.status, status, "{body} -> {v}");
        v
    }

    #[test]
    fn infill_uses_literal_text_and_exact_ids() {
        let dir = TempDir::new("infill");
        crate::qwen::tiny::write_dense(&dir.0, false).unwrap();
        let opts = format!(
            "keys_dir=none; update_check=0; log=0; threads=2; model=m={},device=cpu,lookup=0",
            dir.0.display()
        );
        let open = || Api::new(ServerOptions::from_pairs(&opts).unwrap()).unwrap();
        let base = json!({"model":"m","prompt":"a","suffix":"b","max_tokens":2,"temperature":0});
        let comp = "/v1/completions";
        let tokenize = "/v1/tokenize";
        {
            let api = open();
            for path in [comp, tokenize] {
                assert_eq!(request(&api, path, base.clone(), 400)["error"]["param"], "suffix");
            }
        }
        let mut special = crate::qwen::tiny::SPECIAL;
        special[4..].copy_from_slice(&["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"]);
        let tok = crate::inkling::tiny::byte_tokenizer(&special, 256);
        std::fs::write(dir.0.join("tokenizer.json"), serde_json::to_vec(&tok).unwrap()).unwrap();
        let api = open();
        let ids = json!([260, 97, 261, 98, 262]);
        assert_eq!(request(&api, tokenize, base.clone(), 200)["tokens"], ids);
        let expected = request(&api, comp, json!({"model":"m","prompt":ids,"temperature":0,"max_tokens":2}), 200);
        for prefix in [json!("a"), json!([97])] {
            let mut body = base.clone();
            body["prompt"] = prefix;
            let reply = request(&api, comp, body, 200);
            assert_eq!(reply["choices"], expected["choices"]);
            assert_eq!(reply["usage"]["prompt_tokens"], 5);
        }
        let req = json!({"model":"m","prompt":["a","a"],"suffix":"b","temperature":0,"max_tokens":2,"echo":true});
        let batched = request(&api, comp, req, 200);
        assert_eq!(batched["usage"]["prompt_tokens"], 10);
        assert_eq!(batched["choices"].as_array().unwrap().len(), 2);
        for choice in batched["choices"].as_array().unwrap() {
            assert_eq!(choice["text"], format!("a{}", expected["choices"][0]["text"].as_str().unwrap()));
        }
        let req = json!({"model":"m","prompt":"<|fim_middle|>","suffix":"<|im_end|>"});
        let ids = request(&api, tokenize, req, 200);
        assert_eq!(
            ids["tokens"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|id| id.as_u64().unwrap() >= 256)
                .count(),
            3
        );
        for body in [
            json!({"model":"m","messages":[{"role":"user","content":"a"}],"suffix":"b"}),
            json!({"model":"m","prompt":"a","add_special":true,"suffix":"b"}),
        ] {
            assert_eq!(request(&api, tokenize, body, 400)["error"]["param"], "suffix");
        }
        let bad = json!({"model":"m","prompt":[12345],"suffix":"b"});
        assert_eq!(request(&api, comp, bad, 400)["error"]["param"], "prompt");
    }

    #[test]
    fn completions_preserve_supplied_tokens() {
        let dir = TempDir::new("completion-ids");
        crate::qwen::tiny::write_dense(&dir.0, false).unwrap();
        let opts = format!(
            "keys_dir=none; update_check=0; log=0; threads=2; model=m={},device=cpu,lookup=0",
            dir.0.display()
        );
        let api = Api::new(ServerOptions::from_pairs(&opts).unwrap()).unwrap();
        let complete = |prompt: Value, echo: bool, status| {
            let req = json!({"model":"m","prompt":prompt,"max_tokens":1,"temperature":0,"echo":echo});
            request(&api, "/v1/completions", req, status)
        };
        // A single leading byte of a UTF-8 character, then an accent that text encoding
        // would compose with its preceding letter, then a special token.
        let batch = complete(json!([[195], [101, 204, 129], [256]]), true, 200);
        assert_eq!(batch["usage"]["prompt_tokens"], 5);
        assert_eq!(batch["choices"].as_array().unwrap().len(), 3);
        assert!(batch["choices"][2]["text"].as_str().unwrap().starts_with("<|endoftext|>"));
        assert_eq!(complete(json!([195]), false, 200)["usage"]["prompt_tokens"], 1);
        for bad in [
            json!([]),
            json!([[]]),
            json!([-1]),
            json!([1.5]),
            json!([97, 99999]),
            json!([4294967393u64]),
        ] {
            assert_eq!(complete(bad, true, 400)["error"]["param"], "prompt");
        }
        assert_eq!(complete(json!([99999]), false, 400)["error"]["param"], "prompt");

        let req = json!({"model":"m","prompt":"hello","max_tokens":8,"temperature":1,"n":2,"seed":0,"logprobs":1});
        let a = request(&api, "/v1/completions", req.clone(), 200);
        let b = request(&api, "/v1/completions", req, 200);
        assert_ne!(a["choices"][0]["logprobs"], a["choices"][1]["logprobs"]);
        assert_eq!(a["choices"], b["choices"]);
    }

    #[test]
    fn rerank_sorts_by_relevance_keeps_ties_and_counts_all_pairs() {
        let dir = TempDir::new("rerank");
        crate::qwen::tiny::write_dense(&dir.0, false).unwrap();
        let opts = format!(
            "keys_dir=none; update_check=0; log=0; threads=2; model=m={},device=cpu,lookup=0",
            dir.0.display()
        );
        let server = || Api::new(ServerOptions::from_pairs(&opts).unwrap()).unwrap();
        let path = "/v1/rerank";
        let base = json!({"model":"m","query":"A","documents":["A","A"]});
        assert_eq!(request(&server(), path, base.clone(), 400)["error"]["param"], "model");
        let modules = dir.0.join("modules.json");
        std::fs::write(&modules, r#"[{"type":"sentence_transformers.models.Pooling"}]"#).unwrap();
        assert!(crate::embed::is_embedding_model(&dir.0));
        std::fs::write(
            &modules,
            r#"[{"type":"sentence_transformers.cross_encoder.modules.logit_score.LogitScore"}]"#,
        )
        .unwrap();
        assert!(crate::rerank::is_reranker(&dir.0));
        assert!(!crate::embed::is_embedding_model(&dir.0));
        let mut special = crate::qwen::tiny::SPECIAL;
        special[5..].copy_from_slice(&["yes", "no"]);
        let tok = crate::inkling::tiny::byte_tokenizer(&special, 256);
        std::fs::write(dir.0.join("tokenizer.json"), serde_json::to_vec(&tok).unwrap()).unwrap();
        let api = server();
        let check_kind = || {
            let models = api.models_local_json();
            assert_eq!(models[0]["kind"], "rerank");
            assert_eq!(models[0]["capabilities"], json!(["rerank"]));
            assert!(models[0].get("modalities").is_none());
        };
        check_kind();
        assert_eq!(api.models.check("m", Kind::Chat).unwrap_err().status, 400);
        let all = request(&api, path, base.clone(), 200);
        check_kind();
        assert_eq!(all["results"][0]["index"], 0);
        assert_eq!(all["results"][1]["index"], 1);
        assert_eq!(all["results"][0]["relevance_score"], all["results"][1]["relevance_score"]);
        assert!((0.0..=1.0).contains(&all["results"][0]["relevance_score"].as_f64().unwrap()));
        assert!(all["results"][0].get("document").is_none());
        let n = all["usage"]["total_tokens"].as_u64().unwrap();
        assert!(n > 100);
        let mut body = base.clone();
        body["top_n"] = json!(1);
        body["return_documents"] = json!(true);
        body["rank_fields"] = json!(["text"]);
        body["documents"][0] = json!({"text":"A","source":"local"});
        let top = request(&api, "/v2/rerank", body, 200);
        assert_eq!(top["results"].as_array().unwrap().len(), 1);
        assert_eq!(top["results"][0]["document"], json!({"text":"A","source":"local"}));
        assert_eq!(top["usage"], all["usage"]);
        let mut body = base.clone();
        body["documents"] = json!(["B", "A", "A"]);
        let sorted = request(&api, "/rerank", body, 200);
        let hits = sorted["results"].as_array().unwrap();
        assert!(
            hits.windows(2)
                .all(|w| w[0]["relevance_score"].as_f64() >= w[1]["relevance_score"].as_f64())
        );
        for (key, bad) in [
            ("weights", json!({"dense":1})),
            ("query_prompt_name", json!("query")),
            ("documents", json!([])),
            ("documents", json!([{"title":"no text"}])),
            ("rank_fields", json!(["title", "text"])),
            ("query", json!(null)),
            ("max_length", json!(4)),
            ("top_n", json!(0)),
            ("instruction", json!(" ")),
            ("return_documents", json!("yes")),
        ] {
            let mut body = base.clone();
            body[key] = bad;
            request(&api, path, body, 400);
        }
    }

    #[test]
    fn embedding_usage_counts_actual_input_ids() {
        let dir = TempDir::new("embedding-ids");
        crate::qwen::tiny::write_dense(&dir.0, false).unwrap();
        for (name, value) in [
            ("modules", json!([])),
            ("config_sentence_transformers", json!({"prompts":{"query":"query: "}})),
            ("sentence_bert_config", json!({"max_seq_length":16})),
            ("tokenizer_config", json!({"add_eos_token":true,"eos_token":"<|im_end|>"})),
        ] {
            std::fs::write(dir.0.join(format!("{name}.json")), value.to_string()).unwrap();
        }
        let opts = format!(
            "keys_dir=none; update_check=0; log=0; threads=2; model=m={},kind=embedding",
            dir.0.display()
        );
        let api = Api::new(ServerOptions::from_pairs(&opts).unwrap()).unwrap();
        let embed = |input: Value, prompt: Option<&str>, status| {
            let req = json!({"model":"m","input":input,"prompt_name":prompt});
            request(&api, "/v1/embeddings", req, status)
        };
        let named = embed(json!("hello"), Some("query"), 200);
        let full = embed(json!("query: hello"), None, 200);
        let ids = embed(json!(b"hello"), Some("query"), 200);
        assert_eq!(named["data"], full["data"]);
        assert_eq!(ids["data"], full["data"]);
        for r in [named, full, ids] {
            assert_eq!(r["usage"], json!({"prompt_tokens":13,"total_tokens":13}));
        }
        let truncated = embed(json!("a long input which does not fit"), Some("query"), 200);
        assert_eq!(truncated["usage"]["prompt_tokens"], 16);
        let batch = embed(json!([[195], [101, 204, 129], [256]]), None, 200);
        assert_eq!(batch["usage"]["total_tokens"], 8); // Five supplied IDs and three end tokens.
        for bad in [json!([[]]), json!([4294967393u64]), json!([97, 99999]), json!([1.5])] {
            assert_eq!(embed(bad, None, 400)["error"]["param"], "input");
        }
        for include in [json!("sparse"), json!(["unknown"]), json!(["sparse"]), json!(["colbert"])] {
            let req = json!({"model":"m","input":"hello","include":include});
            assert_eq!(request(&api, "/v1/embeddings", req, 400)["error"]["param"], "include");
        }
    }

    #[test]
    fn embedding_optional_outputs_and_batch_reuse() {
        let dir = TempDir::new("embedding-heads");
        crate::qwen::tiny::write_dense(&dir.0, false).unwrap();
        std::fs::write(dir.0.join("modules.json"), "[]").unwrap();
        // A fixed lexical weight of 2 and a normalized [3,4] token vector.
        let head = |name: &str, bias: &[f32]| {
            let n = bias.len();
            let bytes = n * 64 * 4;
            let meta = json!({
                "weight":{"dtype":"F32","shape":[n,64],"data_offsets":[0,bytes]},
                "bias":{"dtype":"F32","shape":[n],"data_offsets":[bytes,bytes+4*n]}
            })
            .to_string();
            let mut data = (meta.len() as u64).to_le_bytes().to_vec();
            data.extend_from_slice(meta.as_bytes());
            data.resize(data.len() + bytes, 0);
            data.extend(bias.iter().flat_map(|v| v.to_le_bytes()));
            std::fs::write(dir.0.join(name), data).unwrap();
        };
        head("sparse_linear.pt", &[2.]);
        head("colbert_linear.pt", &[3., 4.]);
        let opts = format!(
            "keys_dir=none; update_check=0; log=0; threads=2; model=m={},kind=embedding",
            dir.0.display()
        );
        let api = Api::new(ServerOptions::from_pairs(&opts).unwrap()).unwrap();
        let embed = |include: Value, fmt| {
            let req = json!({"model":"m","input":["aba",[97],"aba",[97]],"dimensions":8,"encoding_format":fmt,"include":include});
            request(&api, "/v1/embeddings", req, 200)
        };
        assert_eq!(api.models_local_json()[0]["capabilities"], json!(["embeddings", "rerank"]));
        let dense = embed(Value::Null, "float");
        assert_eq!(dense["usage"], json!({"prompt_tokens":8,"total_tokens":8}));
        assert_eq!(dense["data"][0].as_object().unwrap().len(), 3);
        let all = embed(json!(["colbert", "sparse"]), "float");
        assert_eq!(dense["usage"], all["usage"]);
        for (i, row) in all["data"].as_array().unwrap().iter().enumerate() {
            assert_eq!(row["index"], i);
            assert_eq!(row["embedding"], dense["data"][i % 2]["embedding"]);
            assert_eq!(row["embedding"].as_array().unwrap().len(), 8);
            if i % 2 == 0 {
                assert_eq!(row["sparse"], json!([[97, 2.0], [98, 2.0]]));
                assert_eq!(row["colbert"], json!([[0.6, 0.8], [0.6, 0.8]]));
            } else {
                assert_eq!(row["sparse"], json!([[97, 2.0]]));
                assert_eq!(row["colbert"], json!([]));
            }
        }
        let lexical = embed(json!(["sparse"]), "float");
        assert_eq!(lexical["data"][0]["sparse"], all["data"][0]["sparse"]);
        assert!(lexical["data"][0].get("colbert").is_none());
        let token = embed(json!(["colbert"]), "base64");
        let row = &token["data"][0];
        assert!(row.get("sparse").is_none());
        assert_eq!(crate::b64::decode(row["embedding"].as_str().unwrap()).unwrap().len(), 32);
        assert_eq!(
            crate::b64::decode(row["colbert"][0].as_str().unwrap()).unwrap(),
            [0.6f32, 0.8].into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>()
        );

        // A constant ColBERT row contributes 1, and each shared ID
        // contributes 2 x 2 to the lexical score, independent of repeats.
        let mut rank = json!({"model":"m","query":"aba","documents":["xy",{"text":"ba","id":"original"},"ba","ax"],
            "weights":{"sparse":1,"colbert":1},"return_documents":true,"top_n":3});
        let result = request(&api, "/v2/rerank", rank.clone(), 200);
        let hits = result["results"].as_array().unwrap();
        assert_eq!(hits.len(), 3);
        assert_eq!(result["usage"]["prompt_tokens"], 11);
        assert_eq!(hits[0]["document"]["id"], "original");
        for (row, (index, score)) in hits.iter().zip([(1, 4.5), (2, 4.5), (3, 2.5)]) {
            assert_eq!(row["index"], index);
            assert!((row["relevance_score"].as_f64().unwrap() - score).abs() < 1e-5);
        }
        rank["weights"] = Value::Null;
        rank["documents"] = json!(["aba", "ab"]);
        let dense_rank = request(&api, "/v1/rerank", rank.clone(), 200);
        assert_eq!(dense_rank["results"][0]["index"], 0);
        assert!((dense_rank["results"][0]["relevance_score"].as_f64().unwrap() - 1.).abs() < 1e-5);
        for (key, v) in [
            ("weights", json!({})),
            ("weights", json!([1, 0, 0])),
            ("weights", json!({"dense":-1})),
            ("weights", json!({"unknown":1})),
            ("weights", json!({"colbert":"1"})),
            ("instruction", json!("Compare")),
            ("max_length", json!(10)),
        ] {
            let mut bad = rank.clone();
            bad[key] = v;
            assert_eq!(request(&api, "/v1/rerank", bad, 400)["error"]["param"], key);
        }
    }

    #[test]
    fn image_detail_settings_follow_their_turn() {
        let mut v = json!({"model":"m","pan_and_scan":true,"max_soft_tokens":512,"messages":[
            {"role":"user","content":[{"type":"image_url","image_url":{"url":"a.png"}}]},
            {"role":"user","pan_and_scan":false,"max_soft_tokens":70,"content":[{"type":"image_url","image_url":{"url":"b.png"}}]}
        ]});
        let r = ChatRequest::parse(&v).unwrap();
        for (i, settings) in [(true, 512), (false, 70)].into_iter().enumerate() {
            let msg = r.messages[i].to_message(Attachments {
                images: vec!["a.png".into()],
                ..Default::default()
            });
            assert_eq!((msg.media.pan_and_scan, msg.media.max_soft_tokens), settings);
        }
        v["max_soft_tokens"] = json!(65537);
        assert!(ChatRequest::parse(&v).is_err());
        v["max_soft_tokens"] = json!(0);
        v["messages"][1]["pan_and_scan"] = json!(1);
        assert!(ChatRequest::parse(&v).is_err());
    }

    #[test]
    fn stages_are_comments_or_events_and_throttled() {
        let dl = |done| Stage::Downloading {
            file: "model.safetensors",
            index: 1,
            count: 1,
            done,
            total: Some(2_000_000_000),
        };
        let mut s = Stages::new("qwen", false);
        assert_eq!(s.render(&Stage::Loading).unwrap(), ": loading qwen\n\n");
        assert_eq!(
            s.render(&dl(500_000_000)).unwrap(),
            ": downloading qwen: model.safetensors 25% (500.0 MB of 2.00 GB)\n\n"
        );
        // The same stage again within the second is dropped, unless it completes it.
        assert!(s.render(&dl(600_000_000)).is_none());
        assert!(s.render(&dl(2_000_000_000)).unwrap().contains("100%"));
        assert_eq!(
            s.render(&Stage::Waiting).unwrap(),
            ": waiting: qwen is busy with another request\n\n"
        );
        assert_eq!(
            s.render(&Stage::Prompt { done: 256, total: 900 }).unwrap(),
            ": reading the prompt: 256 of 900 tokens\n\n"
        );
        assert!(s.render(&Stage::Prompt { done: 512, total: 900 }).is_none());
        assert!(s.render(&Stage::Prompt { done: 900, total: 900 }).is_some());
        // As events (stream_options.progress): one JSON object per event.
        let mut s = Stages::new("qwen", true);
        let e = s.render(&Stage::Prompt { done: 256, total: 900 }).unwrap();
        let data = e.strip_prefix("event: progress\ndata: ").unwrap().strip_suffix("\n\n").unwrap();
        let v: Value = serde_json::from_str(data).unwrap();
        assert_eq!(
            v,
            json!({"object": "progress", "model": "qwen", "stage": "prompt", "done": 256, "total": 900})
        );
        let p = ChatRequest::parse(&json!({
            "model": "m", "messages": [{"role": "user", "content": "x"}],
            "stream": true, "stream_options": {"progress": true},
        }))
        .unwrap();
        assert!(p.params.progress);
    }

    #[test]
    fn stop_filter_holds_partial_matches() {
        let stops = vec!["END".to_string(), "\n\n".to_string()];
        let mut f = StopFilter::new(&stops);
        assert_eq!(f.push("Hello E"), "Hello ");
        assert_eq!(f.push("N"), "");
        assert_eq!(f.push("X"), "ENX");
        assert_eq!(f.push(" and\nmore"), " and\nmore");
        assert_eq!(f.push("\n\nlater"), "");
        assert!(f.hit);
        assert_eq!(f.push("ignored"), "");
        let mut f = StopFilter::new(&stops);
        assert_eq!(f.push("abcE"), "abc");
        assert_eq!(f.finish(), "E");
        let none: Vec<String> = Vec::new();
        assert_eq!(StopFilter::new(&none).push("x"), "x");
    }

    /// Anthropic's Messages API documents no limit on `stop_sequences`: the endpoint takes more
    /// than OpenAI's 16 `stop` sequences, up to [`ANTHROPIC_MAX_STOP`]; chat completions keeps
    /// OpenAI's limit.
    #[test]
    fn anthropic_takes_more_stop_sequences() {
        let stops = |n: usize| (0..n).map(|i| format!("S{i}")).collect::<Vec<_>>();
        let body =
            |n: usize| json!({"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}], "stop_sequences": stops(n)});
        let anthropic = |n: usize| anthropic_request(&body(n), None);
        assert_eq!(anthropic(17).unwrap().params.stop, stops(17));
        assert_eq!(anthropic(ANTHROPIC_MAX_STOP).unwrap().params.stop.len(), ANTHROPIC_MAX_STOP);
        assert!(anthropic(ANTHROPIC_MAX_STOP + 1).is_err());
        let chat = |n: usize| ChatRequest::parse(&json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "stop": stops(n)}));
        assert!(chat(16).is_ok());
        assert!(chat(17).is_err());
    }

    /// A token whose first characters went out before a stop sequence that starts inside it
    /// is part of the answer: its log probability is reported (OpenAI reports one entry per
    /// token of the returned text). Tokens wholly inside the stop sequence are not.
    #[test]
    fn logprobs_keep_a_token_cut_by_a_stop_sequence() {
        let entry = |t: &str| LogEntry {
            token: t.to_string(),
            bytes: t.as_bytes().to_vec(),
            logprob: -1.0,
            top: Vec::new(),
        };
        let stops = vec!["XYZ".to_string()];
        // (tokens, the text released, the tokens reported)
        let cases: [(&[&str], &str, &[&str]); 4] = [
            (&["a", "bX", "Y", "Z", "c"], "ab", &["a", "bX"]),
            (&["a", "bXYZc"], "ab", &["a", "bXYZc"]),
            (&["a", "X", "YZ"], "a", &["a"]),
            (&["ab", "XY", "c"], "abXYc", &["ab", "XY", "c"]),
        ];
        for (tokens, want_text, want_logs) in cases {
            let mut f = StopFilter::new(&stops);
            let mut logs = LogCollector {
                vocab: None,
                all: Vec::new(),
                pending: Vec::new(),
            };
            let (mut text, mut streamed) = (String::new(), Vec::new());
            for t in tokens {
                logs.pending.push(entry(t));
                let out = f.push(t);
                text.push_str(&out);
                if !out.is_empty() {
                    streamed.extend(logs.take(f.held.len()));
                }
                if f.hit {
                    break;
                }
            }
            text.push_str(&f.finish());
            let (_, last) = logs.finish(f.hit);
            streamed.extend(last);
            let got: Vec<&str> = logs_all(&streamed);
            assert_eq!((text.as_str(), got.as_slice()), (want_text, want_logs), "{tokens:?}");
        }
        fn logs_all(e: &[LogEntry]) -> Vec<&str> {
            e.iter().map(|e| e.token.as_str()).collect()
        }
    }

    #[test]
    fn chat_request_parsing() {
        let v = json!({
            "model": "m",
            "messages": [
                {"role": "developer", "content": "Be brief."},
                {"role": "user", "content": [{"type": "text", "text": "What is this?"},
                                              {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "look", "arguments": "{\"x\": 1}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "a cat"},
            ],
            "tools": [{"type": "function", "function": {"name": "look", "parameters": {"type": "object"}}},
                      {"type": "function", "function": {"name": "other"}}],
            "tool_choice": {"type": "function", "function": {"name": "look"}},
            "max_completion_tokens": 20, "stop": "\n", "seed": 3, "temperature": 0,
            "stream": true, "stream_options": {"include_usage": true},
            "reasoning_effort": "high",
        });
        let r = ChatRequest::parse(&v).unwrap();
        assert_eq!(r.messages.len(), 4);
        assert_eq!(r.messages[0].role, Role::System);
        assert_eq!(r.messages[1].media, vec![MediaPart::Image("data:image/png;base64,AAAA".into())]);
        assert_eq!(r.messages[2].tool_calls[0].1.arguments["x"], 1);
        assert_eq!(r.messages[3].name.as_deref(), Some("look"));
        assert_eq!(r.tools.len(), 1);
        assert_eq!(r.tool_choice, ToolChoice::Function("look".into()));
        assert_eq!(r.response_format, ResponseFormat::Text);
        assert_eq!(r.think, Some(true));
        let g = &r.params;
        assert_eq!(
            (g.max_tokens, g.seed, g.temperature, g.stream, g.include_usage),
            (Some(20), Some(3), Some(0.0), true, true)
        );
        assert_eq!(g.stop, vec!["\n".to_string()]);

        let bad = |v: Value| ChatRequest::parse(&v).err().unwrap();
        assert_eq!(bad(json!({"model": "m", "messages": []})).param, Some("messages"));
        assert_eq!(
            bad(json!({"model": "m", "messages": [{"role": "robot", "content": "x"}]})).status,
            400
        );
        assert_eq!(
            bad(json!({"model": "m", "messages": [{"role": "user", "content": "x"}], "n": 2, "stream": true})).param,
            Some("n")
        );
        assert_eq!(
            bad(json!({"model": "m", "messages": [{"role": "user", "content": "x"}], "temperature": 3})).param,
            Some("temperature")
        );
        for p in [0.0, -1.2] {
            assert_eq!(
                bad(json!({"model": "m", "messages": [{"role": "user", "content": "x"}], "repetition_penalty": p})).param,
                Some("repetition_penalty")
            );
        }
        assert_eq!(
            bad(json!({"model": "m", "messages": [{"role": "assistant", "content": [{"type": "image_url", "image_url": "x"}]}]})).param,
            Some("messages")
        );
        let none = json!({"model": "m", "messages": [{"role": "user", "content": "x"}], "tools": v["tools"], "tool_choice": "none"});
        assert!(ChatRequest::parse(&none).unwrap().tools.is_empty());
    }

    /// What DeepSeek's encoders read beyond OpenAI's fields: a reply's reasoning sent back,
    /// the call each tool message answers, the reasoning effort, tool namespaces.
    #[test]
    fn reasoning_effort_and_namespaces_parsing() {
        let v = json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "Look both up"},
                {"role": "assistant", "content": "", "reasoning_content": "Two calls.", "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "lookup", "arguments": {"q": "x"}}, "namespace": "search"},
                    {"id": "b", "type": "function", "function": {"name": "search::lookup", "arguments": "{\"q\": [1, 2]}"}}]},
                {"role": "tool", "tool_call_id": "b", "content": "second"},
                {"role": "tool", "tool_call_id": "a", "content": "first"},
                {"role": "tool", "tool_call_id": "zz", "content": "?"},
                {"role": "assistant", "content": "Done.", "reasoning": "From OpenRouter."},
            ],
            "tools": [
                {"type": "function", "namespace": {"name": "search", "description": "Search tools."},
                 "function": {"name": "lookup", "description": "Look a value up."}},
                {"type": "function", "function": {"name": "plain"}},
                {"type": "function", "function": {"name": "docs::read", "description": "Read."}},
            ],
            "reasoning_effort": 40,
        });
        let r = ChatRequest::parse(&v).unwrap();
        let m = &r.messages;
        assert_eq!(m[1].reasoning.as_deref(), Some("Two calls."));
        assert_eq!(
            m[1].tool_calls.iter().map(|c| c.1.name.as_str()).collect::<Vec<_>>(),
            ["search::lookup", "search::lookup"]
        );
        assert_eq!([m[2].call, m[3].call, m[4].call], [Some(1), Some(0), None]);
        assert_eq!(m[2].name.as_deref(), Some("search::lookup"));
        assert_eq!(m[5].reasoning.as_deref(), Some("From OpenRouter."));
        assert_eq!(m[0].reasoning, None);
        let names: Vec<(&str, &str)> = r.tools.iter().map(|t| (t.name.as_str(), t.description.as_str())).collect();
        assert_eq!(
            names,
            [
                ("search::lookup", "Search tools.\nLook a value up."),
                ("plain", ""),
                ("docs::read", "Read.")
            ]
        );
        // Only the tool whose namespace came apart is given back that way.
        assert_eq!(r.namespaced, ["search::lookup"]);
        assert_eq!(
            (r.think, r.effort, r.minimal),
            (Some(true), Some(ReasoningEffort::Budget(40)), false)
        );
        let api = Api::new(ServerOptions::from_pairs("keys_dir=none; update_check=0; log=0").unwrap()).unwrap();
        let call = |name: &str| ToolCall::new(name, Map::new());
        let out = tool_calls_json(
            &api,
            &[call("search::lookup"), call("docs::read"), call("plain")],
            false,
            &r.namespaced,
        );
        assert_eq!(
            (&out[0]["function"]["name"], &out[0]["namespace"]),
            (&json!("lookup"), &json!("search"))
        );
        assert_eq!((&out[1]["function"]["name"], out[1].get("namespace")), (&json!("docs::read"), None));
        assert_eq!((&out[2]["function"]["name"], out[2].get("namespace")), (&json!("plain"), None));

        let with = |k: &str, x: Value| {
            let mut v = json!({"model": "m", "messages": [{"role": "user", "content": "x"}], "tools": v["tools"]});
            v[k] = x;
            ChatRequest::parse(&v)
        };
        let effort = |x: Value| with("reasoning_effort", x).map(|r| (r.think, r.effort, r.minimal));
        assert_eq!(effort(json!("max")).unwrap(), (Some(true), Some(ReasoningEffort::Max), false));
        assert_eq!(effort(json!("low")).unwrap(), (Some(true), Some(ReasoningEffort::Low), false));
        assert_eq!(effort(json!("medium")).unwrap(), (Some(true), Some(ReasoningEffort::Medium), false));
        assert_eq!(effort(json!("xhigh")).unwrap(), (Some(true), Some(ReasoningEffort::XHigh), false));
        assert_eq!(effort(json!("none")).unwrap(), (Some(false), Some(ReasoningEffort::High), false));
        assert_eq!(effort(json!("minimal")).unwrap(), (Some(false), Some(ReasoningEffort::Low), true));
        assert_eq!(effort(json!("72")).unwrap(), (Some(true), Some(ReasoningEffort::Budget(72)), false));
        assert_eq!(effort(json!("verbose")).unwrap(), (Some(true), None, false));
        assert_eq!(effort(json!(1)).unwrap().1, Some(ReasoningEffort::Budget(1)));
        for bad in [json!(0), json!(101), json!(1.5), json!(true)] {
            assert_eq!(effort(bad).err().unwrap().param, Some("reasoning_effort"));
        }
        // An explicit switch wins over what the effort says.
        let mut both = json!({"model": "m", "messages": [{"role": "user", "content": "x"}], "reasoning_effort": "minimal", "think": true});
        let r = ChatRequest::parse(&both).unwrap();
        assert_eq!((r.think, r.minimal), (Some(true), false));
        both["think"] = false.into();
        both["reasoning_effort"] = 90.into();
        let r = ChatRequest::parse(&both).unwrap();
        assert_eq!((r.think, r.effort), (Some(false), Some(ReasoningEffort::Budget(90))));

        // A forced call of a tool in a namespace, by either spelling.
        let forced = |c: Value| with("tool_choice", c).map(|r| (r.tool_choice, r.tools.len()));
        let want = (ToolChoice::Function("search::lookup".into()), 1);
        assert_eq!(
            forced(json!({"type": "function", "function": {"name": "search::lookup"}})).unwrap(),
            want
        );
        assert_eq!(
            forced(json!({"type": "function", "namespace": "search", "function": {"name": "lookup"}})).unwrap(),
            want
        );
        assert_eq!(
            forced(json!({"type": "function", "function": {"name": "lookup"}}))
                .err()
                .unwrap()
                .param,
            Some("tool_choice")
        );
        // The encoder's checks of a name.
        let tools = |t: Value| with("tools", json!([t])).err().map(|e| (e.param, e.message));
        let conflict = tools(json!({"type": "function", "namespace": "a", "function": {"name": "b::c"}})).unwrap();
        assert_eq!(conflict.0, Some("tools"));
        assert!(conflict.1.contains("conflicting tool namespaces"), "{}", conflict.1);
        assert!(tools(json!({"type": "function", "function": {"name": "a::b::c"}})).is_some());
        assert!(tools(json!({"type": "function", "namespace": "a::b", "function": {"name": "c"}})).is_some());
        assert!(tools(json!({"type": "function", "namespace": {"description": "x"}, "function": {"name": "c"}})).is_some());
        assert!(tools(json!({"type": "function", "namespace": "a", "function": {"name": "a::c"}})).is_none());
    }

    #[test]
    fn constraints_and_logprobs_parsing() {
        let with = |extra: Value| {
            let mut v = json!({"model": "m", "messages": [{"role": "user", "content": "x"}]});
            for (k, x) in extra.as_object().unwrap() {
                v[k] = x.clone();
            }
            ChatRequest::parse(&v)
        };
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}},
                           {"type": "function", "function": {"name": "g"}}]);
        let r = with(json!({"tools": tools, "tool_choice": "required", "logprobs": true, "top_logprobs": 5})).unwrap();
        assert_eq!(
            (r.tool_choice, r.tools.len(), r.params.logprobs),
            (ToolChoice::Required, 2, Some(5))
        );
        assert_eq!(with(json!({"logprobs": true})).unwrap().params.logprobs, Some(0));
        assert_eq!(with(json!({"logprobs": false})).unwrap().params.logprobs, None);
        assert_eq!(with(json!({"top_logprobs": 3})).unwrap_err().param, Some("top_logprobs"));
        assert_eq!(
            with(json!({"logprobs": true, "top_logprobs": 21})).unwrap_err().param,
            Some("top_logprobs")
        );
        assert_eq!(with(json!({"tool_choice": "required"})).unwrap_err().param, Some("tool_choice"));
        // A forced call needs a parameter schema the grammar can follow.
        let bounded = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "integer", "minimum": 1}}}}}]);
        assert!(with(json!({"tools": bounded, "tool_choice": "required"})).is_ok());
        let odd = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "integer", "multipleOf": 2}}}}}]);
        let e = with(json!({"tools": odd, "tool_choice": "required"})).unwrap_err();
        assert!(
            e.param == Some("tools") && e.status == 400 && e.message.contains("\"multipleOf\" is not supported"),
            "{}",
            e.message
        );
        assert!(with(json!({"tools": odd})).is_ok());

        let schema = json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "additionalProperties": false});
        let r = with(json!({"response_format": {"type": "json_schema", "json_schema": {"name": "n", "strict": true, "schema": schema}}}))
            .unwrap();
        assert_eq!(r.response_format, ResponseFormat::JsonSchema(schema));
        let impossible = json!({"type":"integer", "const":"abc"});
        let err = with(json!({"response_format":{"type":"json_schema","json_schema":{"name":"n","strict":true,"schema":impossible}}}))
            .unwrap_err();
        assert_eq!((err.status, err.param), (400, Some("response_format")));
        assert_eq!(
            with(json!({"response_format": {"type": "json_object"}})).unwrap().response_format,
            ResponseFormat::JsonObject
        );
        assert_eq!(
            with(json!({"response_format": {"type": "text"}})).unwrap().response_format,
            ResponseFormat::Text
        );
        let e = with(json!({"response_format": {"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "string", "pattern": "^a"}}}})).unwrap_err();
        assert!(
            e.status == 400 && e.param == Some("response_format") && e.message.contains("\"pattern\" is not supported"),
            "{}",
            e.message
        );
        assert!(with(json!({"response_format": {"type": "json_schema"}})).is_err());
        assert!(with(json!({"response_format": {"type": "yaml"}})).is_err());
        // Completions take the number of alternatives.
        assert_eq!(Gen::parse(&json!({"logprobs": 3}), 1).unwrap().logprobs, Some(3));
        assert!(Gen::parse(&json!({"logprobs": 99}), 1).is_err());
        assert_eq!(Gen::parse(&json!({"no_repeat_ngram_size": 5}), 1).unwrap().no_repeat_ngram, Some(5));
        assert!(Gen::parse(&json!({"no_repeat_ngram_size": -1}), 1).is_err());
        assert!(Gen::parse(&json!({"no_repeat_ngram_size": 2.5}), 1).is_err());
        let spec = super::super::ModelSpec::parse("m=x/y,no_repeat_ngram=4").unwrap();
        assert_eq!(Gen::parse(&json!({}), 1).unwrap().no_repeat_ngram(&spec), 4);
        assert_eq!(
            Gen::parse(&json!({"no_repeat_ngram_size": 0}), 1).unwrap().no_repeat_ngram(&spec),
            0
        );
    }

    #[test]
    fn logprob_shapes() {
        let tokens = vec![(b"Hel".to_vec(), true), (b"lo".to_vec(), true), (vec![0xe6, 0x97], true)];
        let vocab = Vocab::from_tokens(tokens, Vec::new());
        let entry = |token, logprob: f32, top: &[(u32, f32)]| {
            let l = TokenLogprob {
                token,
                logprob,
                top: top.to_vec(),
                content: true,
            };
            LogEntry::new(&vocab, &l)
        };
        let list = [entry(0, -0.5, &[(0, -0.5), (1, -2.0)]), entry(2, f32::NEG_INFINITY, &[])];
        let chat = LogEntry::chat(&list);
        assert_eq!(
            chat["content"][0],
            json!({"token": "Hel", "logprob": -0.5, "bytes": [72, 101, 108],
            "top_logprobs": [{"token": "Hel", "logprob": -0.5, "bytes": [72, 101, 108]}, {"token": "lo", "logprob": -2.0, "bytes": [108, 111]}]})
        );
        // Part of a character: its bytes, and the floor for a probability of zero.
        assert_eq!(chat["content"][1]["bytes"], json!([0xe6, 0x97]));
        assert_eq!(chat["content"][1]["logprob"], json!(-9999.0));
        let legacy = LogEntry::legacy(&list[..1], 4);
        assert_eq!(
            legacy,
            json!({"tokens": ["Hel"], "token_logprobs": [-0.5], "top_logprobs": [{"Hel": -0.5, "lo": -2.0}], "text_offset": [4]})
        );
    }

    #[test]
    fn count_and_seed_parameters_are_integers() {
        for key in [
            "n",
            "max_tokens",
            "max_completion_tokens",
            "top_k",
            "top_logprobs",
            "no_repeat_ngram_size",
            "seed",
        ] {
            let err = Gen::parse(&json!({key: 1.5, "logprobs": true}), 8).unwrap_err();
            assert_eq!((err.status, err.param), (400, Some(key)));
        }
        for key in ["top_k", "best_of", "dimensions"] {
            for n in [json!(1.5), json!(-1), json!(1e30)] {
                assert_eq!(count(&json!({key: n}), key).unwrap_err().param, Some(key));
            }
        }
        assert_eq!(Gen::parse(&json!({"seed": -1}), 8).unwrap().seed, Some(u64::MAX));
        assert_eq!(Gen::parse(&json!({"seed": 0}), 8).unwrap().seed, Some(0));
        assert_eq!(Gen::parse(&json!({"seed": u64::MAX}), 8).unwrap().seed, Some(u64::MAX));
        assert_eq!(
            Gen::parse(&json!({"max_completion_tokens": 0}), 8).unwrap_err().param,
            Some("max_completion_tokens")
        );
    }

    #[test]
    fn choices_have_distinct_reproducible_seeds() {
        for seed in [0, 1, 1234, u64::MAX - 1, u64::MAX] {
            let states = (0..256).map(|i| choice_seed(seed, i)).collect::<std::collections::HashSet<_>>();
            assert!(!states.contains(&0));
            assert_eq!(states.len(), 256);
            assert_eq!(choice_seed(seed, 0), seed.max(1));
        }
        assert_eq!(choice_seed(0, 1), 2);
        assert_eq!(choice_seed(u64::MAX, 1), 1);
    }

    #[test]
    fn sampling_defaults() {
        let spec = super::super::ModelSpec::parse("m=x/y,temperature=0.6,top_k=20").unwrap();
        let g = Gen::parse(&json!({"top_p": 0.9}), 1).unwrap();
        let s = g.sampling(&spec, 5);
        assert_eq!((s.temperature, s.top_k, s.top_p, s.seed), (0.6, 20, 0.9, 5));
        let s = Gen::parse(&json!({}), 1)
            .unwrap()
            .sampling(&super::super::ModelSpec::new("x").unwrap(), 1);
        assert_eq!((s.temperature, s.top_k, s.top_p), (1.0, 0, 1.0));
    }

    /// A request rendered for DeepSeek V4.1 as the engine renders it (`n` placeholders an
    /// image), against the encoder of DeepSeek-V4.1-Flash-1214
    /// (`tests/data/deepseek41_image_tokens.json`, of `tools/deepseek41_image_tokens.py`):
    /// images among the content parts of user messages and of tool results, `latest_reminder`
    /// messages, a message's `task`, `response_format` and `drop_thinking`, through both APIs.
    /// The prompt, and the ids for `tok` (`key`: the fixture's). Returns the tokens compared.
    #[cfg(has_test_data)]
    fn deepseek41_blocks_against_encoder(tok: &crate::tokenizer::Tokenizer, key: &str) -> usize {
        use crate::chat::{DeepSeek41Chat, Prompt};
        const IMAGE: &str = crate::deepseek41_vision::IMAGE_PLACEHOLDER;
        let f = DeepSeek41Chat;
        let image = tok.added_token_to_id(IMAGE).unwrap();
        // The conversation of the request as `Engine::chat` renders it
        // (`engine::render_conversation`), an image `n` placeholders.
        let render = |(messages, c): &(Vec<Message>, ChatConfig), n: usize| -> Prompt {
            let media = &mut |a: &Attachments| Ok(format!("{}\n\n", IMAGE.repeat(n)).repeat(a.images.len()));
            crate::engine::render_conversation(&f, c, messages, &String::new, media).unwrap()
        };
        // The request's messages, an image a file name (nothing is read), and its settings.
        let messages = |body: &Value| -> (Vec<Message>, ChatConfig) {
            let r = ChatRequest::parse(body).unwrap();
            let ms = r.messages.iter().map(|m| {
                m.to_message(Attachments {
                    images: m.media.iter().map(|_| "x.png".into()).collect(),
                    ..Default::default()
                })
            });
            let mut c = ChatConfig {
                system: SystemPrompt::None,
                think: r.think == Some(true),
                tools: r.tools.clone(),
                ..Default::default()
            };
            r.configure_effort(&f, &mut c, &super::super::ModelSpec::new("x").unwrap());
            (ms.collect(), c)
        };
        let fixture: Value = serde_json::from_str(include_str!("../../tests/data/deepseek41_image_tokens.json")).unwrap();
        let mut tokens = 0;
        for c in fixture["cases"].as_array().unwrap() {
            let name = &c["name"];
            let body = match c["api"].as_str().unwrap() {
                "anthropic" => anthropic_to_openai(&c["body"], None).unwrap(),
                _ => c["body"].clone(),
            };
            let request = messages(&body);
            let p = render(&request, 1);
            assert_eq!(p.to_string(), c["text"].as_str().unwrap(), "{name}");
            let spans: Vec<[usize; 2]> = serde_json::from_value(c["spans"].clone()).unwrap();
            assert_eq!(p.control_spans(), spans.iter().map(|s| s[0]..s[1]).collect::<Vec<_>>(), "{name}");
            let want: Vec<u32> = serde_json::from_value(c[key].clone()).unwrap();
            assert_eq!(p.encode(tok).unwrap(), want, "{name}");
            // An image of 3 positions: the encoder's ids with its placeholder three times.
            let wide: Vec<u32> = want.iter().flat_map(|&t| vec![t; if t == image { 3 } else { 1 }]).collect();
            assert_eq!(render(&request, 3).encode(tok).unwrap(), wide, "{name}");
            tokens += want.len();
        }
        // The placeholder spelled in a message's text is text here (the encoder refuses such
        // a message): only the images' own placeholders have its id.
        let rejected = fixture["rejected"].as_array().unwrap();
        assert_eq!(rejected.len(), 2);
        for c in rejected {
            let request = messages(&json!({ "model": "m", "messages": c["messages"] }));
            let images: usize = request.0.iter().map(|m| m.media.images.len()).sum();
            let p = render(&request, 5);
            assert_eq!(p.to_string().matches(IMAGE).count(), 5 * images + 1, "{}", c["name"]);
            let ids = p.encode(tok).unwrap();
            assert_eq!(ids.iter().filter(|&&t| t == image).count(), 5 * images, "{}", c["name"]);
            // As one string, the spelled one would be an image position too.
            let whole = tok.encode(p.to_string().as_str(), false).unwrap();
            assert_eq!(whole.get_ids().iter().filter(|&&t| t == image).count(), 5 * images + 1);
        }
        tokens
    }

    /// With the checkpoint's tokenizer cut down to 600 merges and its added tokens.
    #[cfg(has_test_data)]
    #[test]
    fn deepseek41_content_blocks_match_encoder() {
        let tok = crate::tokenizer::Tokenizer::from_bytes(include_str!("../../tests/data/deepseek41_tokenizer_small.json")).unwrap();
        assert_eq!(deepseek41_blocks_against_encoder(&tok, "small"), 10475);
    }

    /// With the checkpoint's own tokenizer: `$OXINFER_DS41_TOKENIZER` is its `tokenizer.json`,
    /// or a GGUF file of the model, whose tokenizer is rebuilt from the header as the loader
    /// does ([`crate::engine::load_tokenizer`]).
    #[cfg(has_test_data)]
    #[test]
    #[ignore = "needs DeepSeek-V4.1-Flash's tokenizer.json or a GGUF file of it"]
    fn deepseek41_content_blocks_match_encoder_real_tokenizer() {
        let path = std::env::var("OXINFER_DS41_TOKENIZER").expect("OXINFER_DS41_TOKENIZER=tokenizer.json or MODEL.gguf");
        let path = std::path::Path::new(&path);
        let tok = match crate::gguf::is_gguf(path) {
            true => crate::engine::load_tokenizer(path).unwrap(),
            false => crate::tokenizer::Tokenizer::from_file(path).unwrap(),
        };
        eprintln!("{} tokens the same", deepseek41_blocks_against_encoder(&tok, "ids"));
    }

    /// The order of text and image parts is kept for the formats that render it; a single text
    /// part, and content with video or audio, have none.
    #[test]
    fn content_parts_keep_their_order() {
        let img = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        let parts = |c: Value| {
            ChatRequest::parse(&json!({"model": "m", "messages": [{"role": "user", "content": c}]}))
                .unwrap()
                .messages[0]
                .clone()
        };
        let m = parts(json!([{"type": "text", "text": "a"}, img, {"type": "text", "text": "b"}]));
        assert_eq!(m.parts, [Part::Text("a".into()), Part::Image, Part::Text("b".into())]);
        assert_eq!((m.text.as_str(), m.media.len()), ("a\nb", 1));
        assert_eq!(parts(json!([img])).parts, [Part::Image]);
        assert!(parts(json!([{"type": "text", "text": "a"}])).parts.is_empty());
        assert!(parts(json!("a")).parts.is_empty());
        let audio = json!({"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}});
        assert!(parts(json!([{"type": "text", "text": "a"}, img, audio])).parts.is_empty());
        // The engine's JSON form.
        let m = Message::from_json(
            &json!({"role": "user", "parts": ["a", {"type": "image"}, {"type": "text", "text": "b"}],
            "media": {"images": ["x.png"]}}),
        )
        .unwrap();
        assert_eq!(m.parts, [Part::Text("a".into()), Part::Image, Part::Text("b".into())]);
        assert_eq!(m.content, "a\nb");
        assert!(Message::from_json(&json!({"role": "assistant", "parts": ["a"]})).is_err());
    }

    #[test]
    fn anthropic_structured_outputs_and_effort() {
        let parse = |mut v: Value| {
            v["model"] = json!("m");
            v["messages"] = json!([{"role":"user","content":"hi"}]);
            anthropic_request(&v, None)
        };
        let schema = json!({"type":"object","properties":{"label":{"enum":["yes","no"]}},"required":["label"]});
        let format = json!({"type":"json_schema","schema":schema});
        for v in [
            json!({"output_config":{"format":format,"effort":"xhigh"}}),
            json!({"output_format":format,"output_config":{"format":null,"effort":"xhigh"}}),
        ] {
            let r = parse(v).unwrap();
            assert_eq!(r.response_format, ResponseFormat::JsonSchema(schema.clone()));
            assert_eq!(r.effort, Some(ReasoningEffort::XHigh));
        }
        let r = parse(json!({"output_config":{"effort":"low"},"thinking":{"type":"disabled"}})).unwrap();
        assert_eq!((r.think, r.effort), (Some(false), Some(ReasoningEffort::Low)));
        let r = parse(json!({"output_config":{"format":null,"effort":null},"output_format":null})).unwrap();
        assert_eq!((r.think, r.effort, r.response_format), (None, None, ResponseFormat::Text));
        for bad in [
            json!({"output_config":true}),
            json!({"output_config":{"effort":"extreme"}}),
            json!({"output_config":{"format":{}}}),
            json!({"output_format":{"type":"text","schema":schema}}),
            json!({"output_format":{"type":"json_schema","schema":{"type":"string","pattern":"^a"}}}),
            json!({"output_config":{"format":format},"output_format":format}),
            json!({"output_format":format,"response_format":{"type":"text"}}),
        ] {
            assert_eq!(parse(bad).unwrap_err().status, 400);
        }
    }

    #[test]
    fn anthropic_messages_as_chat() {
        let v = json!({
            "model": "m", "max_tokens": 100, "stream": true, "stop_sequences": ["END"],
            "system": [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}],
            "thinking": {"type": "enabled", "budget_tokens": 1000},
            "tools": [
                {"name": "read", "description": "Reads a file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}},
                {"type": "web_search_20250305", "name": "web_search"}
            ],
            "tool_choice": {"type": "tool", "name": "read"},
            "messages": [
                {"role": "user", "content": "Read a.txt"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "...", "signature": "x"},
                    {"type": "text", "text": "Reading."},
                    {"type": "tool_use", "id": "toolu_1", "name": "read", "input": {"path": "a.txt"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "hello"}]},
                    {"type": "text", "text": "And now?"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
                ]}
            ]
        });
        let o = anthropic_to_openai(&v, None).unwrap();
        assert!(o["messages"][2].get("reasoning_content").is_none(), "unsigned thinking is dropped");
        let r = ChatRequest::parse(&o).unwrap();
        assert_eq!(r.messages.len(), 5);
        assert_eq!((r.messages[0].role, r.messages[0].text.as_str()), (Role::System, "Be brief."));
        assert_eq!(r.messages[2].text, "Reading.");
        assert_eq!(r.messages[2].tool_calls[0].1.name, "read");
        assert_eq!(r.messages[2].tool_calls[0].1.arguments["path"], "a.txt");
        assert_eq!(
            (r.messages[3].role, r.messages[3].text.as_str(), r.messages[3].name.as_deref()),
            (Role::Tool, "hello", Some("read"))
        );
        assert_eq!(r.messages[4].text, "And now?");
        assert_eq!(r.messages[4].media, vec![MediaPart::Image("data:image/png;base64,AAAA".into())]);
        assert_eq!(r.tools.len(), 1, "server tools are left out");
        assert_eq!(r.tool_choice, ToolChoice::Function("read".into()));
        assert_eq!((r.think, r.params.stream, r.params.max_tokens), (Some(true), true, Some(100)));
        assert_eq!(r.params.stop, vec!["END".to_string()]);
        let choice = |finish, stop: Option<&str>| Choice {
            logprobs: None,
            text: String::new(),
            thinking: String::new(),
            tool_calls: Vec::new(),
            finish,
            stop_sequence: stop.map(str::to_string),
            prompt_tokens: 0,
            cached_tokens: 0,
            host: None,
            completion_tokens: 0,
            reasoning_tokens: 0,
            generated_chars: 0,
            token_ids: None,
        };
        assert_eq!(anthropic_stop(&choice("tool_calls", None)), "tool_use");
        assert_eq!(anthropic_stop(&choice("length", None)), "max_tokens");
        assert_eq!(anthropic_stop(&choice("stop", None)), "end_turn");
        assert_eq!(anthropic_stop(&choice("stop", Some("END"))), "stop_sequence");
        let any = anthropic_to_openai(
            &json!({"model": "m", "messages": [], "tools": v["tools"], "tool_choice": {"type": "any"}}),
            None,
        )
        .unwrap();
        assert_eq!(any["tool_choice"], "required");
        assert!(anthropic_to_openai(&json!({"model": "m", "messages": [{"role": "tool", "content": "x"}]}), None).is_err());
        let sys = anthropic_to_openai(
            &json!({"model": "m", "messages": [{"role": "system", "content": "x"}, {"role": "user", "content": "y"}]}),
            None,
        )
        .unwrap();
        assert_eq!(sys["messages"][0], json!({"role": "system", "content": "x"}));
    }

    /// [`text_block`].
    #[test]
    fn a_reply_cut_in_its_reasoning_has_no_empty_text_block() {
        assert!(text_block("Paris.", "", 0));
        assert!(text_block("Paris.", "The capital.", 0));
        assert!(text_block("Let me look.", "", 1));
        assert!(!text_block("", "The user asks", 0), "an empty text block after the thinking block");
        assert!(!text_block("", "", 1));
        assert!(!text_block("", "I call the tool.", 1));
        assert!(text_block("", "", 0), "a reply with nothing keeps its empty text block");
    }

    /// Requests for Nemotron-Labs Cascade 3 through both APIs render as its chat template does:
    /// every conversation of `tests/data/nemotron_chat.json` (`tools/ref_nemotron_chat.py`) as
    /// an OpenAI request (calls with their arguments as JSON text, results by call id,
    /// `reasoning_content`, `enable_thinking` and `truncate_history_thinking` under
    /// `chat_template_kwargs`) and as an Anthropic one (signed thinking blocks, `tool_use` and
    /// `tool_result` blocks), which merges consecutive user messages into one turn.
    #[cfg(has_test_data)]
    #[test]
    fn nemotron_cascade3_requests_render_as_the_template() {
        let f = &crate::chat::NEMOTRON_CASCADE3;
        let signer = super::super::sign::ThinkingSigner::new(Some("k"));
        let fixture: Value = serde_json::from_str(include_str!("../../tests/data/nemotron_chat.json")).unwrap();
        let render = |body: &Value| -> String {
            let r = ChatRequest::parse(body).unwrap();
            let messages: Vec<Message> = r.messages.iter().map(|m| m.to_message(Attachments::default())).collect();
            let mut c = ChatConfig {
                system: SystemPrompt::None,
                think: r.think == Some(true),
                tools: r.tools.clone(),
                ..Default::default()
            };
            r.configure_effort(f, &mut c, &super::super::ModelSpec::new("x").unwrap());
            crate::engine::render_conversation(f, &c, &messages, &String::new, &mut |_| Ok(String::new()))
                .unwrap()
                .to_string()
        };
        let tools = |case: &Value, anthropic: bool| -> Vec<Value> {
            let all = case["tools"].as_array().unwrap().iter();
            all.map(|t| match anthropic {
                true => json!({"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}),
                false => json!({"type": "function", "function": t}),
            })
            .collect()
        };
        let (mut openai, mut anthropic) = (0, 0);
        for case in fixture["cascade3"]["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let want = case["text"].as_str().unwrap();
            let messages = case["messages"].as_array().unwrap();
            let kwargs = |mut k: Value| {
                if let Some(keep) = case["keep"].as_bool() {
                    k["truncate_history_thinking"] = (!keep).into();
                }
                k
            };

            // OpenAI's.
            let mut out = Vec::new();
            let mut ids: Vec<String> = Vec::new();
            for m in messages {
                let mut o = json!({"role": m["role"], "content": m["content"]});
                if let Some(r) = m.get("reasoning_content") {
                    o["reasoning_content"] = r.clone();
                }
                if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
                    ids = (0..calls.len()).map(|i| format!("call_{}_{i}", out.len())).collect();
                    let calls = calls.iter().zip(&ids).map(|(c, id)| {
                        json!({"id": id, "type": "function", "function": {"name": c["name"], "arguments": c["arguments"].to_string()}})
                    });
                    o["tool_calls"] = calls.collect();
                    ids.reverse();
                }
                if m["role"] == "tool" {
                    o["tool_call_id"] = ids.pop().unwrap().into();
                }
                out.push(o);
            }
            let mut body =
                json!({"model": "m", "messages": out, "chat_template_kwargs": kwargs(json!({"enable_thinking": case["think"]}))});
            if !case["tools"].as_array().unwrap().is_empty() {
                body["tools"] = tools(case, false).into();
            }
            assert_eq!(render(&body), want, "OpenAI: {name}");
            openai += 1;

            // Anthropic's (one user turn for consecutive user messages: not the template's).
            if name.contains("consecutive user messages") {
                continue;
            }
            let mut out: Vec<Value> = Vec::new();
            let mut ids: Vec<String> = Vec::new();
            let system = messages.first().filter(|m| m["role"] == "system");
            for m in messages.iter().skip(system.is_some() as usize) {
                match m["role"].as_str().unwrap() {
                    "assistant" => {
                        let mut blocks = Vec::new();
                        if let Some(r) = m.get("reasoning_content").and_then(Value::as_str) {
                            blocks.push(json!({"type": "thinking", "thinking": r, "signature": signer.sign(r)}));
                        }
                        blocks.push(json!({"type": "text", "text": m["content"]}));
                        let calls = m.get("tool_calls").and_then(Value::as_array).map(|c| &c[..]).unwrap_or_default();
                        ids = (0..calls.len()).map(|i| format!("toolu_{}_{i}", out.len())).collect();
                        for (c, id) in calls.iter().zip(&ids) {
                            blocks.push(json!({"type": "tool_use", "id": id, "name": c["name"], "input": c["arguments"]}));
                        }
                        ids.reverse();
                        out.push(json!({"role": "assistant", "content": blocks}));
                    }
                    "tool" => {
                        let block = json!({"type": "tool_result", "tool_use_id": ids.pop().unwrap(), "content": m["content"]});
                        match out
                            .last_mut()
                            .filter(|p| p["role"] == "user" && p["content"][0]["type"] == "tool_result")
                        {
                            Some(prev) => prev["content"].as_array_mut().unwrap().push(block),
                            None => out.push(json!({"role": "user", "content": [block]})),
                        }
                    }
                    _ => out.push(json!({"role": m["role"], "content": m["content"]})),
                }
            }
            let mut body = json!({"model": "m", "max_tokens": 8, "messages": out});
            body["thinking"] = match case["think"] == true {
                true => json!({"type": "enabled", "budget_tokens": 1024}),
                false => json!({"type": "disabled"}),
            };
            if let Some(s) = system {
                body["system"] = s["content"].clone();
            }
            if let Some(keep) = case["keep"].as_bool() {
                body["truncate_history_thinking"] = (!keep).into();
            }
            if !case["tools"].as_array().unwrap().is_empty() {
                body["tools"] = tools(case, true).into();
            }
            let body = anthropic_to_openai(&body, Some(&signer)).unwrap();
            assert_eq!(render(&body), want, "Anthropic: {name}");
            anthropic += 1;
        }
        assert_eq!((openai, anthropic), (42, 40));
    }

    #[test]
    fn anthropic_thinking_blocks() {
        let signer = super::super::sign::ThinkingSigner::new(Some("k"));
        let good = signer.sign("First I list the files.");
        let v = json!({
            "model": "m", "max_tokens": 10, "metadata": {"user_id": "u"},
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "List", "cache_control": {"type": "ephemeral"}}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "First I list the files.", "signature": good},
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "thinking", "thinking": "Edited.", "signature": good},
                    {"type": "tool_use", "id": "toolu_1", "name": "ls", "input": {}}
                ]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "a.txt"}]},
                // Interleaved: a second reply of the same tool loop, split in two messages.
                {"role": "assistant", "content": [{"type": "text", "text": "Found "}]},
                {"role": "assistant", "content": [{"type": "text", "text": "a.txt."}]},
                {"role": "user", "content": "Thanks"},
                {"role": "user", "content": [{"type": "text", "text": "Bye"}]}
            ]
        });
        let o = anthropic_to_openai(&v, Some(&signer)).unwrap();
        let m = o["messages"].as_array().unwrap();
        assert_eq!(m.len(), 5, "{m:?}");
        assert_eq!(m[1]["reasoning_content"], "First I list the files.", "only the verified block");
        assert_eq!(m[1]["tool_calls"][0]["function"]["name"], "ls");
        assert_eq!(m[2]["role"], "tool");
        assert_eq!(m[3], json!({"role": "assistant", "content": "Found a.txt."}));
        assert_eq!(m[4]["content"].as_array().unwrap().len(), 2);
        // Another server's key: dropped, no error.
        let o = anthropic_to_openai(&v, Some(&super::super::sign::ThinkingSigner::new(Some("other")))).unwrap();
        assert!(o["messages"][1].get("reasoning_content").is_none());
        let r = ChatRequest::parse(&o).unwrap();
        assert_eq!(r.messages.len(), 5);
        assert!(is_anthropic_path("/v1/messages") && is_anthropic_path("/messages/count_tokens/") && !is_anthropic_path("/v1/models"));
    }
}
