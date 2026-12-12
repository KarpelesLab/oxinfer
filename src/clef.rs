//! Clef-2 (`Cloudflare/clef-2`): a multimodal decision model. A Qwen4-35B-A3B backbone (bf16,
//! with its vision tower) reads a record (a state: text, JSON, images or video, and a schema of
//! typed questions) and a joint schema head scores the allowed options of every question in one
//! forward pass, one logit per option; a softmax per question gives the probabilities.
//!
//! Question types: `noul` (a proposition: options `true` / `false`, with optional descriptions),
//! `choice` (option ID -> description, scored in sorted ID order) and `score` (an ordered list of
//! level descriptions, levels `0`, `1`, ...).
//!
//! Everything follows the release's `joint_schema_model.py`:
//! - [`encode`] is its `encode_record`: the system turn, `STATE:` and the state (a string as is,
//!   any other JSON value as `json.dumps(sort_keys=True, separators=(",", ":"),
//!   ensure_ascii=False)`, see [`render`]), the schema (`FIELD n`, `ID`, `TYPE`, `INSTRUCTION`,
//!   `ALLOWED OPTIONS`, one `OPTION n: {"description":...,"option_id":...}` line each) and the
//!   assistant's empty think block then `JOINT SCHEMA DECISIONS:`. Every piece is tokenized on its
//!   own (special tokens recognized), and the spans of each instruction and option are kept.
//!   Media go right after `STATE:\n`: the placeholders of the images, then of the videos, then a
//!   newline.
//! - [`JointHead`] is its `JointSchemaHead`: it reads the backbone's last hidden states (Qwen4's
//!   hyper-connection mixer output, the LM head's input) and the LM head's rows of each option's
//!   tokens.
//! - [`Request::from_json`] / [`Response::to_json`] are its `systemone`: the Jev / SystemOne
//!   `POST /v1/systemone` request and response bodies.
//!
//! The engine runs it ([`crate::engine::Engine::systemone`]); the server serves
//! `POST /v1/systemone`.

use crate::decide::ImageSource;
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// The joint schema head's weights, beside the backbone.
pub const HEAD_FILE: &str = "joint_head.safetensors";
/// The joint schema head's shape (`layers`, `routing_layers`, `width`, `heads`, `feedforward`,
/// `hidden_size`).
pub const HEAD_CONFIG_FILE: &str = "joint_head_config.json";
/// The release's tokenizer vocabulary (Qwen4's tiktoken ranks).
pub const TIKTOKEN_FILE: &str = "tiktoken.model";

/// The system turn of every record.
pub const SYSTEM_PROMPT: &str =
    "Read the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.";

/// The reference's default `max_length` (tokens of a record, the state truncated to fit).
pub const DEFAULT_MAX_LENGTH: usize = 16384;

/// Qwen4's pre-tokenizer split (`tokenization_qwen4.py`, `pat_str`).
const QWEN4_SPLIT: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Special and reserved token slots after the tiktoken ranks (`num_reserved_special_tokens`).
const QWEN4_RESERVED: usize = 276;

/// Whether `dir` holds a joint schema head.
pub fn has_head(dir: &Path) -> bool {
    dir.is_dir() && crate::fsx::exists(&dir.join(HEAD_FILE)) && crate::fsx::exists(&dir.join(HEAD_CONFIG_FILE))
}

/// The files of a Clef repository fetched beside the transformers checkpoint (its listing's sorted
/// `names`): the head, and Qwen4's tiktoken vocabulary when there is no conventional tokenizer.
pub fn repo_files(names: &[&str]) -> Vec<String> {
    if !names.contains(&HEAD_CONFIG_FILE) {
        return Vec::new();
    }
    let mut out = vec![HEAD_CONFIG_FILE.to_string()];
    if names.contains(&HEAD_FILE) {
        out.push(HEAD_FILE.to_string());
    }
    let compat = format!("{}/tokenizer.json", crate::engine::COMPAT_TOKENIZER_DIR);
    if names.contains(&TIKTOKEN_FILE) && !names.contains(&"tokenizer.json") && !names.contains(&compat.as_str()) {
        out.push(TIKTOKEN_FILE.to_string());
    }
    out
}

// ---- the tokenizer -----------------------------------------------------------------------------

/// Whether the checkpoint in `dir` is a Qwen4 one whose only tokenizer is `tiktoken.model` (no
/// `tokenizer.json`, at the top or in `tokenizer-compat/`): Cloudflare/clef-2.
pub fn uses_tiktoken(dir: &Path) -> bool {
    crate::fsx::exists(&dir.join(TIKTOKEN_FILE))
        && !crate::fsx::exists(&dir.join("tokenizer.json"))
        && !crate::fsx::exists(&dir.join(crate::engine::COMPAT_TOKENIZER_DIR).join("tokenizer.json"))
        && crate::config::model_type(dir).is_ok_and(|m| crate::qwen4exp::is_model_type(&m))
}

/// Qwen4's own tokenizer (`tokenization_qwen4.py`) from `tiktoken.model`: tiktoken's byte-pair
/// encoding (a piece found whole in the vocabulary is one token, otherwise the pair forming the
/// lowest-ranked token merges first) over Qwen4's split, and the 276 special slots after the
/// ranks, named by `tokenizer_config.json` (`added_tokens_decoder`) or `<|reserved_token_N|>`.
/// All of them are recognized in text, as `encode(..., allowed_special="all")` does.
pub fn tiktoken_tokenizer(dir: &Path) -> Result<Tokenizer> {
    let path = dir.join(TIKTOKEN_FILE);
    let text = String::from_utf8(crate::fsx::read(&path)?).with_context(|| format!("{}: not text", path.display()))?;
    let chars = crate::kimi::byte_chars();
    let mut normal = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (tok, rank) = line
            .split_once(' ')
            .with_context(|| format!("{TIKTOKEN_FILE}: bad line {line:?}"))?;
        let bytes = crate::b64::decode(tok).with_context(|| format!("{TIKTOKEN_FILE}: bad base64 {tok:?}"))?;
        let rank: u32 = rank
            .trim()
            .parse()
            .with_context(|| format!("{TIKTOKEN_FILE}: bad rank in {line:?}"))?;
        normal.push((bytes.iter().map(|&b| chars[b as usize]).collect::<String>(), rank));
    }
    let n = normal.len();
    let names: Value = crate::fsx::read(&dir.join("tokenizer_config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    let added: Vec<(String, u32, bool)> = (n..n + QWEN4_RESERVED)
        .map(|id| {
            let e = &names["added_tokens_decoder"][id.to_string()];
            match e["content"].as_str() {
                Some(c) => (c.to_string(), id as u32, e["special"].as_bool().unwrap_or(true)),
                None => (format!("<|reserved_token_{id}|>"), id as u32, true),
            }
        })
        .collect();
    let mut v = crate::kimi::bpe_json(&normal, &added);
    v["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(QWEN4_SPLIT);
    // tiktoken looks a piece up whole before merging.
    v["model"]["ignore_merges"] = json!(true);
    crate::tokenizer::from_value(&v).map_err(|e| anyhow!("{TIKTOKEN_FILE}: {e}"))
}

// ---- Python's JSON text ------------------------------------------------------------------------

/// A value as the reference renders it into the prompt: a string as is, anything else as Python's
/// `json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)`.
pub fn render(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        _ => {
            let mut out = String::new();
            py_json(v, &mut out);
            out
        }
    }
}

fn py_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
            (Some(i), _, _) => out.push_str(&i.to_string()),
            (_, Some(u), _) => out.push_str(&u.to_string()),
            (_, _, Some(f)) => out.push_str(&py_float(f)),
            _ => out.push_str(&n.to_string()),
        },
        Value::String(s) => py_str(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                py_json(x, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            // Python sorts str keys by code point, which is UTF-8's byte order.
            let mut keys: Vec<&String> = o.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                py_str(k, out);
                out.push(':');
                py_json(&o[k], out);
            }
            out.push('}');
        }
    }
}

/// A string as `json.dumps(..., ensure_ascii=False)` writes it.
fn py_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A float as Python's `repr`: the shortest digits that read back, positional for decimal
/// exponents -4 to 15 (always with a fraction, `1.0`), otherwise `1.5e+16` / `1e-05`.
pub(crate) fn py_float(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    let e = format!("{x:e}");
    let (mant, exp) = e.split_once('e').expect("{:e} has an exponent");
    let exp: i32 = exp.parse().expect("an integer exponent");
    let (neg, mant) = match mant.strip_prefix('-') {
        Some(m) => (true, m),
        None => (false, mant),
    };
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let mut s = String::new();
    if neg {
        s.push('-');
    }
    if (-4..16).contains(&exp) {
        if exp >= 0 {
            let point = exp as usize + 1;
            if digits.len() <= point {
                s.push_str(&digits);
                s.push_str(&"0".repeat(point - digits.len()));
                s.push_str(".0");
            } else {
                s.push_str(&digits[..point]);
                s.push('.');
                s.push_str(&digits[point..]);
            }
        } else {
            s.push_str("0.");
            s.push_str(&"0".repeat((-exp - 1) as usize));
            s.push_str(&digits);
        }
    } else {
        s.push_str(&digits[..1]);
        if digits.len() > 1 {
            s.push('.');
            s.push_str(&digits[1..]);
        }
        s.push_str(&format!("e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs()));
    }
    s
}

/// `round(x, 4)` as Python computes it (correctly rounded from the binary value, ties to even).
fn round4(x: f64) -> f64 {
    format!("{x:.4}").parse().unwrap_or(x)
}

// ---- requests -----------------------------------------------------------------------------------

/// A question's type.
///
/// A new type goes at the end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum QuestionType {
    /// A proposition: options `true` and `false`.
    Noul,
    /// One of the options named in `criteria`.
    Choice,
    /// A level of the ordered list in `criteria`.
    Score,
}

impl QuestionType {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "noul" => Some(Self::Noul),
            "choice" => Some(Self::Choice),
            "score" => Some(Self::Score),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Noul => "noul",
            Self::Choice => "choice",
            Self::Score => "score",
        }
    }

    /// The head's type embedding row (`QUESTION_TYPES`).
    fn index(self) -> usize {
        match self {
            Self::Noul => 0,
            Self::Choice => 1,
            Self::Score => 2,
        }
    }
}

/// A question of a record's schema.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Question {
    /// The question's ID (its key in the request's `questions`).
    pub id: String,
    pub kind: QuestionType,
    /// What to decide: any JSON value (a string as is, anything else as JSON); missing or empty,
    /// the question's ID.
    pub instructions: Option<Value>,
    /// `choice`: an object of option ID -> description; `score`: the list of level descriptions;
    /// `noul`: optional `true` / `false` descriptions (an object).
    pub criteria: Option<Value>,
}

impl Question {
    pub fn new(id: impl Into<String>, kind: QuestionType, instructions: impl Into<String>) -> Self {
        let instructions: String = instructions.into();
        Self {
            id: id.into(),
            kind,
            instructions: (!instructions.is_empty()).then(|| Value::String(instructions)),
            criteria: None,
        }
    }

    /// A proposition.
    pub fn noul(id: impl Into<String>, instructions: impl Into<String>) -> Self {
        Self::new(id, QuestionType::Noul, instructions)
    }

    /// A choice among `options` (option ID, description).
    pub fn choice<K: Into<String>, D: Into<Value>>(
        id: impl Into<String>,
        instructions: impl Into<String>,
        options: impl IntoIterator<Item = (K, D)>,
    ) -> Self {
        let mut q = Self::new(id, QuestionType::Choice, instructions);
        q.criteria = Some(Value::Object(options.into_iter().map(|(k, d)| (k.into(), d.into())).collect()));
        q
    }

    /// A score over the ordered `levels` (descriptions).
    pub fn score<D: Into<Value>>(id: impl Into<String>, instructions: impl Into<String>, levels: impl IntoIterator<Item = D>) -> Self {
        let mut q = Self::new(id, QuestionType::Score, instructions);
        q.criteria = Some(Value::Array(levels.into_iter().map(Into::into).collect()));
        q
    }

    /// The allowed options in the order the head scores them (`question_options`): option ID and
    /// description (`None` when it is null).
    pub fn options(&self) -> Result<Vec<(String, Option<Value>)>> {
        let some = |v: &Value| (!v.is_null()).then(|| v.clone());
        Ok(match self.kind {
            QuestionType::Noul => {
                let mut t = Some(Value::String("The proposition is true or the answer is yes.".into()));
                let mut f = Some(Value::String("The proposition is false or the answer is no.".into()));
                match &self.criteria {
                    None | Some(Value::Null) => {}
                    Some(Value::Object(o)) => {
                        if let Some(v) = o.get("true") {
                            t = some(v);
                        }
                        if let Some(v) = o.get("false") {
                            f = some(v);
                        }
                    }
                    Some(v) if !truthy(v) => {}
                    Some(_) => bail!(
                        "{}: noul criteria must be an object with optional true and false descriptions",
                        self.id
                    ),
                }
                vec![("true".into(), t), ("false".into(), f)]
            }
            QuestionType::Choice => {
                let o = match &self.criteria {
                    Some(Value::Object(o)) if !o.is_empty() => o,
                    Some(c) if truthy(c) => bail!("{}: choice criteria must be an object of option ID -> description", self.id),
                    _ => bail!("{}: criteria must not be empty", self.id),
                };
                let mut v: Vec<(String, Option<Value>)> = o.iter().map(|(k, d)| (k.clone(), some(d))).collect();
                v.sort_by(|a, b| a.0.cmp(&b.0));
                v
            }
            QuestionType::Score => self
                .levels()?
                .into_iter()
                .enumerate()
                .map(|(i, d)| (i.to_string(), some(&d)))
                .collect(),
        })
    }

    /// A score's level descriptions, in order (Python iterates `criteria`: a list's items, an
    /// object's keys, a string's characters).
    fn levels(&self) -> Result<Vec<Value>> {
        let v: Vec<Value> = match &self.criteria {
            Some(Value::Array(a)) => a.clone(),
            Some(Value::Object(o)) => o.keys().map(|k| Value::String(k.clone())).collect(),
            Some(Value::String(s)) => s.chars().map(|c| Value::String(c.to_string())).collect(),
            Some(c) if truthy(c) => bail!("{}: score criteria must be a list of level descriptions", self.id),
            _ => Vec::new(),
        };
        if v.is_empty() {
            bail!("{}: criteria must not be empty", self.id);
        }
        Ok(v)
    }

    /// The text of the question's `INSTRUCTION:` line.
    fn instruction_text(&self) -> String {
        match &self.instructions {
            None | Some(Value::Null) => self.id.clone(),
            Some(Value::String(s)) if s.is_empty() => self.id.clone(),
            Some(v) => render(v),
        }
    }
}

/// Python's truth value of a JSON value.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// A record to decide on: the body of a SystemOne `POST /v1/systemone` request.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Request {
    /// Echoed in the response.
    pub model: String,
    /// A string, or any JSON value (rendered as JSON with sorted keys).
    pub state: Value,
    /// In request order (answers come back in this order).
    pub questions: Vec<Question>,
    /// Images, placed after `STATE:` (before the videos).
    pub images: Vec<ImageSource>,
    /// Video files or directories of frames, after the images.
    pub videos: Vec<PathBuf>,
    /// Video frame sampling (defaults: the model's video processor).
    pub video: crate::video::VideoOptions,
    /// Image token budget, 0 for the processor's.
    pub max_soft_tokens: usize,
    /// Most tokens of the record; the state is truncated to fit (16384, as the reference).
    pub max_length: usize,
    /// Most tokens of the state, before `max_length` applies.
    pub max_state_tokens: Option<usize>,
}

impl Request {
    pub fn new(model: impl Into<String>, state: impl Into<Value>) -> Self {
        Self {
            model: model.into(),
            state: state.into(),
            questions: Vec::new(),
            images: Vec::new(),
            videos: Vec::new(),
            video: Default::default(),
            max_soft_tokens: 0,
            max_length: DEFAULT_MAX_LENGTH,
            max_state_tokens: None,
        }
    }

    pub fn with_question(mut self, q: Question) -> Self {
        self.questions.push(q);
        self
    }

    pub fn with_images<P: Into<PathBuf>>(mut self, images: impl IntoIterator<Item = P>) -> Self {
        self.images.extend(images.into_iter().map(|p| ImageSource::Path(p.into())));
        self
    }

    pub fn with_videos<P: Into<PathBuf>>(mut self, videos: impl IntoIterator<Item = P>) -> Self {
        self.videos.extend(videos.into_iter().map(Into::into));
        self
    }

    /// A SystemOne request body: `model` (a string) and `state` are required; `questions`
    /// (question ID -> `{"type", "instructions", "criteria"}`, at least one); optional `images`
    /// (`data:` URLs, `http(s)://` URLs or, from the command line and the library, file paths)
    /// and `videos` (files or directories of frames). oxinfer also takes `max_length`,
    /// `max_state_tokens` and `max_soft_tokens`.
    pub fn from_json(v: &Value) -> Result<Self> {
        let o = v.as_object().context("systemone request: expected a JSON object")?;
        let (Some(model), Some(state)) = (o.get("model").and_then(Value::as_str), o.get("state")) else {
            bail!("model and state are required");
        };
        let qs = match o.get("questions") {
            Some(Value::Object(q)) if !q.is_empty() => q,
            _ => bail!("at least one question is required"),
        };
        let mut r = Self::new(model, state.clone());
        for (id, q) in qs {
            let kind = q
                .get("type")
                .and_then(Value::as_str)
                .and_then(QuestionType::parse)
                .with_context(|| format!("{id}: type must be noul, choice, or score"))?;
            let q = Question {
                id: id.clone(),
                kind,
                instructions: q.get("instructions").cloned(),
                criteria: q.get("criteria").cloned(),
            };
            if kind != QuestionType::Noul && !q.criteria.as_ref().is_some_and(truthy) {
                bail!("{id}: criteria must not be empty");
            }
            q.options()?;
            r.questions.push(q);
        }
        let strings = |k: &str| -> Result<Vec<String>> {
            match o.get(k) {
                None | Some(Value::Null) => Ok(Vec::new()),
                Some(Value::Array(a)) => a
                    .iter()
                    .map(|x| {
                        x.as_str()
                            .map(str::to_string)
                            .with_context(|| format!("{k} must be a list of strings"))
                    })
                    .collect(),
                Some(_) => bail!("{k} must be a list of strings"),
            }
        };
        r.images = strings("images")?.iter().map(|s| ImageSource::parse(s)).collect::<Result<_>>()?;
        r.videos = strings("videos")?.into_iter().map(PathBuf::from).collect();
        let count = |k: &str| -> Result<Option<usize>> {
            match o.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(x) => x
                    .as_u64()
                    .map(|n| Some(n as usize))
                    .with_context(|| format!("{k} must be a nonnegative integer")),
            }
        };
        if let Some(n) = count("max_length")? {
            r.max_length = n;
        }
        r.max_state_tokens = count("max_state_tokens")?;
        r.max_soft_tokens = count("max_soft_tokens")?.unwrap_or(0);
        if o.get("media_kwargs").is_some_and(truthy) {
            bail!("media_kwargs (processor arguments) are not supported; max_soft_tokens bounds an image's tokens");
        }
        Ok(r)
    }

    pub fn has_media(&self) -> bool {
        !self.images.is_empty() || !self.videos.is_empty()
    }
}

// ---- encoding -----------------------------------------------------------------------------------

/// Where a question sits in an encoded record.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct EncodedQuestion {
    pub id: String,
    pub kind: QuestionType,
    /// The tokens of the instruction (start, end).
    pub question_span: (usize, usize),
    /// The tokens of each option's `{"description":...,"option_id":...}`.
    pub option_spans: Vec<(usize, usize)>,
    /// The option IDs, in the head's order.
    pub option_ids: Vec<String>,
}

/// A record as the backbone reads it.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Encoded {
    pub input_ids: Vec<u32>,
    pub questions: Vec<EncodedQuestion>,
    /// Where the media tokens start, when there are any.
    pub media_offset: Option<usize>,
}

/// `encode_record`: the record's tokens and the spans of its questions and options. `media` is
/// the media placeholder text (each image's and video's
/// `<|vision_start|>...<|vision_end|>`, expanded to one pad per vision token), a newline is put
/// after it.
pub fn encode(tok: &Tokenizer, req: &Request, media: Option<&str>) -> Result<Encoded> {
    if req.max_length == 0 {
        bail!("max_length must be positive and max_state_tokens must be nonnegative");
    }
    if req.questions.is_empty() {
        bail!("record produced no model input or questions");
    }
    let tokens = |text: &str| -> Result<Vec<u32>> { Ok(tok.encode(text, false).map_err(|e| anyhow!("encode: {e}"))?.get_ids().to_vec()) };
    let mut schema = tokens("\n\nSCHEMA FIELDS:\n")?;
    let mut questions = Vec::with_capacity(req.questions.len());
    for (i, q) in req.questions.iter().enumerate() {
        schema.extend(tokens(&format!(
            "\nFIELD {}\nID: {}\nTYPE: {}\nINSTRUCTION: ",
            i + 1,
            q.id,
            q.kind.as_str()
        ))?);
        let start = schema.len();
        schema.extend(tokens(&q.instruction_text())?);
        let question_span = (start, schema.len());
        schema.extend(tokens("\nALLOWED OPTIONS:\n")?);
        let mut option_spans = Vec::new();
        let mut option_ids = Vec::new();
        for (j, (id, description)) in q.options()?.into_iter().enumerate() {
            schema.extend(tokens(&format!("OPTION {}: ", j + 1))?);
            let start = schema.len();
            let mut semantics = Map::new();
            semantics.insert("option_id".into(), Value::String(id.clone()));
            if let Some(d) = description {
                semantics.insert("description".into(), d);
            }
            schema.extend(tokens(&render(&Value::Object(semantics)))?);
            option_spans.push((start, schema.len()));
            option_ids.push(id);
            schema.extend(tokens("\n")?);
        }
        schema.extend(tokens("END FIELD\n")?);
        questions.push(EncodedQuestion {
            id: q.id.clone(),
            kind: q.kind,
            question_span,
            option_spans,
            option_ids,
        });
    }
    let mut prefix = tokens(&format!(
        "<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n"
    ))?;
    let suffix = tokens("\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:")?;
    let mut media_offset = None;
    if let Some(m) = media {
        media_offset = Some(prefix.len());
        prefix.extend(tokens(&format!("{m}\n"))?);
    }
    let mut state = tokens(&render(&req.state))?;
    if let Some(n) = req.max_state_tokens {
        state.truncate(n);
    }
    let fixed = prefix.len() + schema.len() + suffix.len();
    if fixed > req.max_length {
        bail!("schema requires {fixed} tokens before state; maximum is {}", req.max_length);
    }
    state.truncate(req.max_length - fixed);
    let offset = prefix.len() + state.len();
    for q in &mut questions {
        q.question_span = (q.question_span.0 + offset, q.question_span.1 + offset);
        for s in &mut q.option_spans {
            *s = (s.0 + offset, s.1 + offset);
        }
    }
    let mut input_ids = prefix;
    input_ids.extend(state);
    input_ids.extend(schema);
    input_ids.extend(suffix);
    Ok(Encoded {
        input_ids,
        questions,
        media_offset,
    })
}

// ---- the joint schema head ----------------------------------------------------------------------

/// `joint_head_config.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct HeadConfig {
    /// The backbone's hidden size.
    pub hidden_size: usize,
    pub width: usize,
    /// Cross-attention layers that route evidence to the options.
    pub routing_layers: usize,
    /// Transformer decoder layers over the fields.
    pub layers: usize,
    pub heads: usize,
    pub feedforward: usize,
}

impl HeadConfig {
    pub fn from_json(v: &Value) -> Result<Self> {
        let n = |k: &str| -> Result<usize> {
            v.get(k)
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .with_context(|| format!("{HEAD_CONFIG_FILE}: missing {k}"))
        };
        let c = Self {
            hidden_size: n("hidden_size")?,
            width: n("width")?,
            routing_layers: n("routing_layers")?,
            layers: n("layers")?,
            heads: n("heads")?,
            feedforward: n("feedforward")?,
        };
        if c.heads == 0 || !c.width.is_multiple_of(c.heads) {
            bail!("{HEAD_CONFIG_FILE}: width {} is not a multiple of heads {}", c.width, c.heads);
        }
        Ok(c)
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let p = dir.join(HEAD_CONFIG_FILE);
        let v: Value = serde_json::from_slice(&crate::fsx::read(&p)?).with_context(|| p.display().to_string())?;
        Self::from_json(&v)
    }
}

/// A linear layer: bf16 weights `[n_out, n_in]`, an f32 bias.
struct Linear {
    w: Vec<u16>,
    b: Option<Vec<f32>>,
    n_out: usize,
    n_in: usize,
}

impl Linear {
    fn apply(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut y = vec![0f32; t * self.n_out];
        if t > 0 {
            crate::kernels::matmul(&self.w, self.n_out, self.n_in, x, t, &mut y);
        }
        if let Some(b) = &self.b {
            for row in y.chunks_exact_mut(self.n_out) {
                for (v, bb) in row.iter_mut().zip(b) {
                    *v += bb;
                }
            }
        }
        y
    }
}

/// `torch.nn.LayerNorm` (eps 1e-5).
struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNorm {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let d = self.w.len();
        let mut out = vec![0f32; x.len()];
        for (row, o) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
            let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / d as f64;
            let inv = 1.0 / (var + 1e-5).sqrt();
            for i in 0..d {
                o[i] = (((row[i] as f64 - mean) * inv) as f32) * self.w[i] + self.b[i];
            }
        }
        out
    }
}

/// `torch.nn.MultiheadAttention` (batch first, no mask): the query rows attend to the key / value
/// rows of `kv`.
struct Attention {
    /// `in_proj_weight`: the query, key and value projections stacked.
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
}

impl Attention {
    fn apply(&self, x: &[f32], tq: usize, kv: &[f32], tk: usize) -> Vec<f32> {
        let e = self.out.n_in;
        let hd = e / self.heads;
        let q = self.q.apply(x, tq);
        let k = self.k.apply(kv, tk);
        let v = self.v.apply(kv, tk);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut o = vec![0f32; tq * e];
        let rows: Vec<(usize, usize)> = (0..tq).flat_map(|i| (0..self.heads).map(move |h| (i, h))).collect();
        let parts: Vec<std::sync::OnceLock<Vec<f32>>> = rows.iter().map(|_| std::sync::OnceLock::new()).collect();
        crate::pool::run(rows.len(), &|r| {
            let (i, h) = rows[r];
            let qi = &q[i * e + h * hd..i * e + (h + 1) * hd];
            let mut s: Vec<f32> = (0..tk)
                .map(|j| crate::kernels::dot(qi, &k[j * e + h * hd..j * e + (h + 1) * hd]) * scale)
                .collect();
            softmax(&mut s);
            let mut acc = vec![0f32; hd];
            for (j, &p) in s.iter().enumerate() {
                for (a, &vv) in acc.iter_mut().zip(&v[j * e + h * hd..j * e + (h + 1) * hd]) {
                    *a += p * vv;
                }
            }
            let _ = parts[r].set(acc);
        });
        for ((i, h), acc) in rows.into_iter().zip(parts) {
            o[i * e + h * hd..i * e + (h + 1) * hd].copy_from_slice(&acc.into_inner().expect("every row computed"));
        }
        self.out.apply(&o, tq)
    }
}

/// `EvidenceRoutingLayer`: the options attend to the memory, then a feed-forward block.
struct Routing {
    query_norm: LayerNorm,
    memory_norm: LayerNorm,
    attention: Attention,
    feedforward_norm: LayerNorm,
    ff1: Linear,
    ff2: Linear,
}

/// `torch.nn.TransformerDecoderLayer(norm_first=True, activation="gelu")` over the fields: self
/// attention, attention to the (unnormed) memory, feed-forward.
struct Decoder {
    norm1: LayerNorm,
    norm2: LayerNorm,
    norm3: LayerNorm,
    self_attn: Attention,
    cross_attn: Attention,
    linear1: Linear,
    linear2: Linear,
}

fn feedforward(x: &[f32], t: usize, l1: &Linear, l2: &Linear) -> Vec<f32> {
    let mut h = l1.apply(x, t);
    for v in &mut h {
        *v = gelu(*v);
    }
    l2.apply(&h, t)
}

fn add(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

/// Exact GELU, `x Φ(x)`.
fn gelu(x: f32) -> f32 {
    let x = x as f64;
    (0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))) as f32
}

/// erf to about 1e-16 relative (the series below 2.5, the continued fraction of erfc above).
fn erf(x: f64) -> f64 {
    let a = x.abs();
    let r = if a < 2.5 {
        // erf(a) = 2/sqrt(pi) * sum (-1)^n a^(2n+1) / (n! (2n+1))
        let (mut term, mut sum, mut n) = (a, a, 0.0f64);
        while term.abs() > 1e-17 * sum.abs() {
            n += 1.0;
            term *= -a * a / n;
            sum += term / (2.0 * n + 1.0);
        }
        sum * std::f64::consts::FRAC_2_SQRT_PI
    } else {
        // erfc(a) = exp(-a^2)/sqrt(pi) * 1/(a + 1/2/(a + 1/(a + 3/2/(a + ...))))
        let mut f = a;
        for k in (1..60).rev() {
            f = a + (k as f64 / 2.0) / f;
        }
        1.0 - (-a * a).exp() / (std::f64::consts::PI.sqrt() * f)
    };
    if x < 0.0 { -r } else { r }
}

fn softmax(x: &mut [f32]) {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0f64;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        s += *v as f64;
    }
    for v in x.iter_mut() {
        *v = (*v as f64 / s) as f32;
    }
}

fn norm(x: &[f32]) -> f32 {
    x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32
}

/// `JointSchemaHead`, its weights in bf16 as stored (biases, norms and scalars in f32).
pub struct JointHead {
    cfg: HeadConfig,
    hidden_norm: LayerNorm,
    memory_projection: Linear,
    question_projection: Linear,
    option_question_projection: Linear,
    global_projection: Linear,
    option_context_projection: Linear,
    option_lexical_projection: Linear,
    /// `[3, width]`.
    type_embedding: Vec<f32>,
    routing: Vec<Routing>,
    option_summary_norm: LayerNorm,
    layers: Vec<Decoder>,
    field_norm: LayerNorm,
    option_norm: LayerNorm,
    scorer1: Linear,
    scorer2: Linear,
    prior_logit_scale: f32,
    joint_logit_scale: f32,
    residual_gate: f32,
}

/// The tensors of a safetensors file as bf16 (an f32 tensor is rounded to bf16) or f32.
struct Tensors<'a>(&'a crate::safetensors::SafeTensors);

impl Tensors<'_> {
    fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self
            .0
            .info(name)
            .with_context(|| format!("{HEAD_FILE}: missing {name}"))?
            .shape
            .clone())
    }

    fn f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let got = self.shape(name)?;
        if got != shape {
            bail!("{HEAD_FILE}: {name} has shape {got:?}, expected {shape:?}");
        }
        let info = self.0.info(name).unwrap();
        let b = self.0.bytes(name)?;
        Ok(match info.dtype.as_str() {
            "BF16" => b
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| crate::kernels::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            "F32" => b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            "F16" => b
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| crate::quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            d => bail!("{HEAD_FILE}: {name} has dtype {d}"),
        })
    }

    fn bf16(&self, name: &str, shape: &[usize]) -> Result<Vec<u16>> {
        let info = self.0.info(name).with_context(|| format!("{HEAD_FILE}: missing {name}"))?;
        if info.dtype == "BF16" && info.shape == shape {
            return Ok(self
                .0
                .bytes(name)?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect());
        }
        Ok(self.f32(name, shape)?.into_iter().map(f32_to_bf16).collect())
    }

    fn linear(&self, p: &str, n_out: usize, n_in: usize, bias: bool) -> Result<Linear> {
        Ok(Linear {
            w: self.bf16(&format!("{p}.weight"), &[n_out, n_in])?,
            b: bias.then(|| self.f32(&format!("{p}.bias"), &[n_out])).transpose()?,
            n_out,
            n_in,
        })
    }

    fn norm(&self, p: &str, d: usize) -> Result<LayerNorm> {
        Ok(LayerNorm {
            w: self.f32(&format!("{p}.weight"), &[d])?,
            b: self.f32(&format!("{p}.bias"), &[d])?,
        })
    }

    fn attention(&self, p: &str, e: usize, heads: usize) -> Result<Attention> {
        let w = self.bf16(&format!("{p}.in_proj_weight"), &[3 * e, e])?;
        let b = self.f32(&format!("{p}.in_proj_bias"), &[3 * e])?;
        let part = |i: usize| Linear {
            w: w[i * e * e..(i + 1) * e * e].to_vec(),
            b: Some(b[i * e..(i + 1) * e].to_vec()),
            n_out: e,
            n_in: e,
        };
        Ok(Attention {
            q: part(0),
            k: part(1),
            v: part(2),
            out: self.linear(&format!("{p}.out_proj"), e, e, true)?,
            heads,
        })
    }

    fn scalar(&self, name: &str) -> Result<f32> {
        let v = self.f32(name, &[])?;
        v.first().copied().with_context(|| format!("{HEAD_FILE}: {name} is empty"))
    }
}

/// f32 to bf16, rounded to nearest even.
fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

impl JointHead {
    /// The head in `dir` (`joint_head_config.json`, `joint_head.safetensors`).
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = HeadConfig::load(dir)?;
        let st = crate::safetensors::SafeTensors::open(&dir.join(HEAD_FILE), true)?;
        Self::from_safetensors(cfg, &st)
    }

    fn from_safetensors(cfg: HeadConfig, st: &crate::safetensors::SafeTensors) -> Result<Self> {
        let t = Tensors(st);
        let (h, w, f, heads) = (cfg.hidden_size, cfg.width, cfg.feedforward, cfg.heads);
        let routing = (0..cfg.routing_layers)
            .map(|i| {
                let p = format!("evidence_layers.{i}");
                Ok(Routing {
                    query_norm: t.norm(&format!("{p}.query_norm"), w)?,
                    memory_norm: t.norm(&format!("{p}.memory_norm"), w)?,
                    attention: t.attention(&format!("{p}.attention"), w, heads)?,
                    feedforward_norm: t.norm(&format!("{p}.feedforward_norm"), w)?,
                    ff1: t.linear(&format!("{p}.feedforward.0"), f, w, true)?,
                    ff2: t.linear(&format!("{p}.feedforward.3"), w, f, true)?,
                })
            })
            .collect::<Result<_>>()?;
        let layers = (0..cfg.layers)
            .map(|i| {
                let p = format!("layers.{i}");
                Ok(Decoder {
                    norm1: t.norm(&format!("{p}.norm1"), w)?,
                    norm2: t.norm(&format!("{p}.norm2"), w)?,
                    norm3: t.norm(&format!("{p}.norm3"), w)?,
                    self_attn: t.attention(&format!("{p}.self_attn"), w, heads)?,
                    cross_attn: t.attention(&format!("{p}.multihead_attn"), w, heads)?,
                    linear1: t.linear(&format!("{p}.linear1"), f, w, true)?,
                    linear2: t.linear(&format!("{p}.linear2"), w, f, true)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            hidden_norm: t.norm("hidden_norm", h)?,
            memory_projection: t.linear("memory_projection", w, h, false)?,
            question_projection: t.linear("question_projection", w, h, false)?,
            option_question_projection: t.linear("option_question_projection", w, h, false)?,
            global_projection: t.linear("global_projection", w, h, false)?,
            option_context_projection: t.linear("option_context_projection", w, h, false)?,
            option_lexical_projection: t.linear("option_lexical_projection", w, h, false)?,
            type_embedding: t.f32("type_embedding.weight", &[3, w])?,
            routing,
            option_summary_norm: t.norm("option_summary_norm", w)?,
            layers,
            field_norm: t.norm("field_norm", w)?,
            option_norm: t.norm("option_norm", w)?,
            scorer1: t.linear("residual_scorer.0", w, 4 * w, true)?,
            scorer2: t.linear("residual_scorer.3", 1, w, true)?,
            prior_logit_scale: t.scalar("prior_logit_scale")?,
            joint_logit_scale: t.scalar("joint_logit_scale")?,
            residual_gate: t.scalar("residual_gate")?,
            cfg,
        })
    }

    pub fn config(&self) -> &HeadConfig {
        &self.cfg
    }

    /// One logit per option of each question (in `questions`' order): `hidden` is the backbone's
    /// last hidden states `[n, hidden_size]` of the record `ids`, `lexical(id, row)` writes the LM
    /// head's row of token `id`.
    pub fn forward(
        &self,
        hidden: &[f32],
        ids: &[u32],
        questions: &[EncodedQuestion],
        lexical: &dyn Fn(u32, &mut [f32]) -> Result<()>,
    ) -> Result<Vec<Vec<f32>>> {
        let (h, w) = (self.cfg.hidden_size, self.cfg.width);
        let n = ids.len();
        if n == 0 || hidden.len() != n * h {
            bail!("joint head: {} hidden values for {n} tokens of {h}", hidden.len());
        }
        let nq = questions.len();
        let sh = self.hidden_norm.apply(hidden);
        let memory = self.memory_projection.apply(&sh, n);
        let global = &sh[(n - 1) * h..];
        let mean_rows = |(s, e): (usize, usize)| -> Result<Vec<f32>> {
            if s >= e || e > n {
                bail!("joint head: span {s}..{e} of {n} tokens");
            }
            let mut m = vec![0f32; h];
            for r in s..e {
                add(&mut m, &sh[r * h..(r + 1) * h]);
            }
            m.iter_mut().for_each(|v| *v /= (e - s) as f32);
            Ok(m)
        };
        let mut qv = Vec::with_capacity(nq * h);
        for q in questions {
            qv.extend(mean_rows(q.question_span)?);
        }
        let (mut ctx, mut lex, mut owner) = (Vec::new(), Vec::new(), Vec::new());
        let mut row = vec![0f32; h];
        for (qi, q) in questions.iter().enumerate() {
            for &(s, e) in &q.option_spans {
                ctx.extend(mean_rows((s, e))?);
                let mut m = vec![0f32; h];
                for &id in &ids[s..e] {
                    lexical(id, &mut row)?;
                    add(&mut m, &row);
                }
                m.iter_mut().for_each(|v| *v /= (e - s) as f32);
                lex.extend(m);
                owner.push(qi);
            }
        }
        let no = owner.len();
        let mut routed = self.option_context_projection.apply(&ctx, no);
        add(&mut routed, &self.option_lexical_projection.apply(&lex, no));
        let oq = self.option_question_projection.apply(&qv, nq);
        for (i, &qi) in owner.iter().enumerate() {
            add(&mut routed[i * w..(i + 1) * w], &oq[qi * w..(qi + 1) * w]);
        }
        for l in &self.routing {
            let nm = l.memory_norm.apply(&memory);
            let r = l.attention.apply(&l.query_norm.apply(&routed), no, &nm, n);
            add(&mut routed, &r);
            let ff = feedforward(&l.feedforward_norm.apply(&routed), no, &l.ff1, &l.ff2);
            add(&mut routed, &ff);
        }
        let base = self.question_projection.apply(&qv, nq);
        let mut summaries = vec![0f32; nq * w];
        let mut first = 0;
        for (qi, q) in questions.iter().enumerate() {
            let k = q.option_spans.len();
            let field = &base[qi * w..(qi + 1) * w];
            let opts = &routed[first * w..(first + k) * w];
            let mut s: Vec<f32> = opts
                .chunks_exact(w)
                .map(|o| crate::kernels::dot(o, field) / (w as f32).sqrt())
                .collect();
            softmax(&mut s);
            for (o, p) in opts.chunks_exact(w).zip(&s) {
                for (a, v) in summaries[qi * w..(qi + 1) * w].iter_mut().zip(o) {
                    *a += p * v;
                }
            }
            first += k;
        }
        let mut fields = base;
        add(&mut fields, &self.option_summary_norm.apply(&summaries));
        let gp = self.global_projection.apply(global, 1);
        for (qi, q) in questions.iter().enumerate() {
            let f = &mut fields[qi * w..(qi + 1) * w];
            add(f, &gp);
            add(f, &self.type_embedding[q.kind.index() * w..(q.kind.index() + 1) * w]);
        }
        for l in &self.layers {
            let x = l.norm1.apply(&fields);
            add(&mut fields, &l.self_attn.apply(&x, nq, &x, nq));
            let c = l.cross_attn.apply(&l.norm2.apply(&fields), nq, &memory, n);
            add(&mut fields, &c);
            let ff = feedforward(&l.norm3.apply(&fields), nq, &l.linear1, &l.linear2);
            add(&mut fields, &ff);
        }
        let fields = self.field_norm.apply(&fields);
        let options = self.option_norm.apply(&routed);
        let max_scale = 100f32.ln();
        let prior_scale = self.prior_logit_scale.min(max_scale).exp();
        let joint_scale = self.joint_logit_scale.min(max_scale).exp();
        let gate = 1.0 / (1.0 + (-self.residual_gate).exp());
        let mut out = Vec::with_capacity(nq);
        let mut first = 0;
        for (qi, q) in questions.iter().enumerate() {
            let k = q.option_spans.len();
            let field = &fields[qi * w..(qi + 1) * w];
            let mut anchor: Vec<f32> = qv[qi * h..(qi + 1) * h].iter().zip(global).map(|(a, b)| a + b).collect();
            let an = norm(&anchor).max(1e-12);
            anchor.iter_mut().for_each(|v| *v /= an);
            let mut features = vec![0f32; k * 4 * w];
            let mut cosine = vec![0f32; k];
            let mut prior = vec![0f32; k];
            for j in 0..k {
                let o = &options[(first + j) * w..(first + j + 1) * w];
                let ft = &mut features[j * 4 * w..(j + 1) * 4 * w];
                for i in 0..w {
                    ft[i] = field[i];
                    ft[w + i] = o[i];
                    ft[2 * w + i] = field[i] * o[i];
                    ft[3 * w + i] = (field[i] - o[i]).abs();
                }
                let (nf, no) = (norm(field) as f64, norm(o) as f64);
                cosine[j] = (crate::kernels::dot(field, o) as f64 / (nf * nf * no * no).max(1e-16).sqrt()) as f32;
                let l = &lex[(first + j) * h..(first + j + 1) * h];
                prior[j] = prior_scale * crate::kernels::dot(l, &anchor) / norm(l).max(1e-12);
            }
            let mut hdn = self.scorer1.apply(&features, k);
            for v in &mut hdn {
                *v = gelu(*v);
            }
            let residual = self.scorer2.apply(&hdn, k);
            out.push((0..k).map(|j| prior[j] + gate * (joint_scale * cosine[j] + residual[j])).collect());
            first += k;
        }
        Ok(out)
    }
}

// ---- assets -------------------------------------------------------------------------------------

/// The LM head's rows (the option tokens' lexical vectors), read from the checkpoint's own file.
struct LmHead {
    st: crate::safetensors::SafeTensors,
    name: String,
    hidden: usize,
}

impl LmHead {
    fn open(dir: &Path, hidden: usize) -> Result<Self> {
        let index = dir.join("model.safetensors.index.json");
        let shard_of = |name: &str| -> Option<PathBuf> {
            let v: Value = serde_json::from_slice(&crate::fsx::read(&index).ok()?).ok()?;
            v["weight_map"][name].as_str().map(|f| dir.join(f))
        };
        for name in ["lm_head.weight", "model.language_model.embed_tokens.weight"] {
            let file = shard_of(name).unwrap_or_else(|| dir.join("model.safetensors"));
            if !crate::fsx::exists(&file) {
                continue;
            }
            let st = crate::safetensors::SafeTensors::open(&file, false)?;
            if let Some(info) = st.info(name) {
                if info.shape.len() != 2 || info.shape[1] != hidden {
                    bail!("{name}: shape {:?}, expected [vocab, {hidden}]", info.shape);
                }
                if !matches!(info.dtype.as_str(), "BF16" | "F32" | "F16") {
                    bail!("{name}: dtype {} (the LM head's rows are read as bf16, f16 or f32)", info.dtype);
                }
                return Ok(Self {
                    st,
                    name: name.to_string(),
                    hidden,
                });
            }
        }
        bail!("{}: no lm_head.weight in the checkpoint (the head reads its rows)", dir.display())
    }

    fn row(&self, id: u32, out: &mut [f32]) -> Result<()> {
        let info = self.st.info(&self.name).unwrap();
        let rows = info.shape[0];
        if id as usize >= rows {
            bail!("token {id} is past the LM head's {rows} rows");
        }
        let width = if info.dtype == "F32" { 4 } else { 2 };
        let start = id as usize * self.hidden * width;
        let b = &self.st.bytes(&self.name)?[start..start + self.hidden * width];
        match info.dtype.as_str() {
            "BF16" => {
                for (o, c) in out.iter_mut().zip(b.as_chunks::<2>().0) {
                    *o = crate::kernels::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            "F16" => {
                for (o, c) in out.iter_mut().zip(b.as_chunks::<2>().0) {
                    *o = crate::quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            _ => {
                for (o, c) in out.iter_mut().zip(b.as_chunks::<4>().0) {
                    *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
        }
        Ok(())
    }
}

/// A checkpoint's joint schema head and the LM head rows it reads.
pub struct Clef {
    pub head: JointHead,
    lm_head: LmHead,
}

impl Clef {
    pub fn load(dir: &Path) -> Result<Self> {
        let head = JointHead::load(dir).with_context(|| format!("{}: the joint schema head", dir.display()))?;
        let lm_head = LmHead::open(dir, head.cfg.hidden_size)?;
        Ok(Self { head, lm_head })
    }

    /// The logits of an encoded record from the backbone's last hidden states.
    pub fn logits(&self, enc: &Encoded, hidden: &[f32]) -> Result<Vec<Vec<f32>>> {
        self.head
            .forward(hidden, &enc.input_ids, &enc.questions, &|id, row| self.lm_head.row(id, row))
    }
}

/// The checkpoint's head, loaded once per process.
pub fn assets(dir: &Path) -> Result<Arc<Clef>> {
    static CACHE: Mutex<Vec<(PathBuf, Arc<Clef>)>> = Mutex::new(Vec::new());
    let mut c = CACHE.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((_, a)) = c.iter().find(|(p, _)| p == dir) {
        return Ok(a.clone());
    }
    if !has_head(dir) {
        bail!(
            "{}: no joint schema head ({HEAD_FILE} and {HEAD_CONFIG_FILE}): load Cloudflare/clef-2",
            dir.display()
        );
    }
    let a = Arc::new(Clef::load(dir)?);
    c.push((dir.to_path_buf(), a.clone()));
    Ok(a)
}

// ---- answers ------------------------------------------------------------------------------------

/// A question's answer, as SystemOne gives it.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Answer {
    /// The probability of `true`.
    Noul { p_true: f64 },
    /// The most probable option, its probability and every option's, in the request's order.
    Choice {
        choice: String,
        confidence: f64,
        probabilities: Vec<(String, f64)>,
    },
    /// The expected level, the largest level probability, the levels' descriptions and
    /// probabilities.
    Score {
        score: f64,
        confidence: f64,
        legend: Vec<(String, Value)>,
        probabilities: Vec<(String, f64)>,
    },
}

impl Answer {
    /// The SystemOne answer (values rounded to 4 decimals, as the reference).
    pub fn to_json(&self) -> Value {
        let probs = |p: &[(String, f64)]| Value::Object(p.iter().map(|(k, v)| (k.clone(), json!(round4(*v)))).collect());
        match self {
            Self::Noul { p_true } => json!({"type": "noul", "noul": round4(*p_true)}),
            Self::Choice {
                choice,
                confidence,
                probabilities,
            } => json!({
                "type": "choice", "choice": choice, "confidence": round4(*confidence),
                "probabilities": probs(probabilities),
            }),
            Self::Score {
                score,
                confidence,
                legend,
                probabilities,
            } => json!({
                "type": "score", "score": round4(*score), "confidence": round4(*confidence),
                "legend": Value::Object(legend.iter().cloned().collect()),
                "probabilities": probs(probabilities),
            }),
        }
    }
}

/// `systemone_answer`: a question's answer from its option probabilities (option ID ->
/// probability, all of the question's options).
pub fn answer(q: &Question, probabilities: &[(String, f64)]) -> Result<Answer> {
    let p = |k: &str| -> Result<f64> {
        probabilities
            .iter()
            .find(|(o, _)| o == k)
            .map(|(_, v)| *v)
            .with_context(|| format!("{}: no probability for option {k:?}", q.id))
    };
    Ok(match q.kind {
        QuestionType::Noul => Answer::Noul { p_true: p("true")? },
        QuestionType::Choice => {
            let Some(Value::Object(o)) = &q.criteria else {
                bail!("{}: choice criteria must be an object", q.id);
            };
            let options: Vec<(String, f64)> = o.keys().map(|k| Ok((k.clone(), p(k)?))).collect::<Result<_>>()?;
            // (`max` keeps the first of equal values.)
            let best = options.iter().fold(&options[0], |b, x| if x.1 > b.1 { x } else { b }).clone();
            Answer::Choice {
                choice: best.0,
                confidence: best.1,
                probabilities: options,
            }
        }
        QuestionType::Score => {
            let levels = q.levels()?;
            let probs: Vec<(String, f64)> = (0..levels.len())
                .map(|i| Ok((i.to_string(), p(&i.to_string())?)))
                .collect::<Result<_>>()?;
            Answer::Score {
                score: probs.iter().enumerate().map(|(i, (_, v))| i as f64 * v).sum(),
                confidence: probs.iter().map(|(_, v)| *v).fold(f64::NEG_INFINITY, f64::max),
                legend: levels.into_iter().enumerate().map(|(i, d)| (i.to_string(), d)).collect(),
                probabilities: probs,
            }
        }
    })
}

/// Timings and sizes of a scored record.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Stats {
    pub input_tokens: usize,
    pub images: usize,
    /// Vision tokens of the images and videos.
    pub media_tokens: usize,
    pub vision_secs: f64,
    /// The backbone's pass over the record.
    pub prefill_secs: f64,
    pub head_secs: f64,
    pub total_secs: f64,
}

/// A scored record.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Response {
    pub model: String,
    /// Question ID and answer, in the request's order.
    pub answers: Vec<(String, Answer)>,
    /// Per question (request order): its option IDs in the head's order and their logits.
    pub logits: Vec<(String, Vec<String>, Vec<f32>)>,
    pub stats: Stats,
}

impl Response {
    /// Builds the answers from the head's logits (softmax per question in f32, as the reference).
    pub fn new(req: &Request, enc: &Encoded, logits: Vec<Vec<f32>>, stats: Stats) -> Result<Self> {
        let mut answers = Vec::new();
        let mut out = Vec::new();
        for ((eq, l), q) in enc.questions.iter().zip(logits).zip(&req.questions) {
            let mut p = l.clone();
            softmax_f32(&mut p);
            let probs: Vec<(String, f64)> = eq.option_ids.iter().cloned().zip(p.iter().map(|&x| x as f64)).collect();
            answers.push((eq.id.clone(), answer(q, &probs)?));
            out.push((eq.id.clone(), eq.option_ids.clone(), l));
        }
        Ok(Self {
            model: req.model.clone(),
            answers,
            logits: out,
            stats,
        })
    }

    /// The SystemOne response body: `model`, `answers` (question ID -> answer) and `usage`.
    pub fn to_json(&self) -> Value {
        json!({
            "model": self.model,
            "answers": Value::Object(self.answers.iter().map(|(k, a)| (k.clone(), a.to_json())).collect()),
            "usage": {"input_tokens": self.stats.input_tokens, "output_tokens": 0},
        })
    }
}

/// torch's float32 softmax: exp(x - max) / sum.
fn softmax_f32(x: &mut [f32]) {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0f32;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        s += *v;
    }
    for v in x.iter_mut() {
        *v /= s;
    }
}

// ---- the backbone pass --------------------------------------------------------------------------

/// The backbone's last hidden states `[ids, hidden]` of one record in a fresh session, the media
/// features in place of their placeholders (each image's run in one chunk).
pub(crate) fn hidden_states<M: crate::generate::TextLm + ?Sized>(
    m: &M,
    ids: &[u32],
    feats: &[crate::mm::MmFeature],
    chunk: usize,
) -> Result<Vec<f32>> {
    crate::kernels::lm_prefill(|| {
        let mut sess = m.new_session();
        let overrides = crate::mm::bind(m, &mut sess, ids, feats)?;
        let chunk = m.prefill_chunk(chunk).max(1);
        let mut mm_pos: Vec<usize> = overrides.iter().map(|o| o.0).collect();
        mm_pos.sort_unstable();
        let is_mm = |p: usize| mm_pos.binary_search(&p).is_ok();
        let whole = m.mm_runs_whole() && !mm_pos.is_empty();
        let mut hs = Vec::with_capacity(ids.len() * m.hidden_size());
        let mut start = 0;
        while start < ids.len() {
            let mut end = (start + chunk).min(ids.len());
            if whole {
                while end < ids.len() && is_mm(end - 1) && is_mm(end) {
                    end += 1;
                }
            }
            let local: Vec<(usize, &[f32])> = overrides
                .iter()
                .filter(|(p, _)| *p >= start && *p < end)
                .map(|(p, e)| (p - start, e.as_slice()))
                .collect();
            let out = m.forward_hidden_mm(&mut sess, &ids[start..end], &local);
            if out.len() != (end - start) * m.hidden_size() {
                bail!("the backbone gave {} hidden values for {} tokens", out.len(), end - start);
            }
            hs.extend(out);
            start = end;
        }
        Ok(hs)
    })
}

#[cfg(test)]
#[path = "clef_tests.rs"]
mod tests;
