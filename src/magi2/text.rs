//! MAGI-2's text conditioning (`inference/model/qwen35.py`, `Qwen35TextEncoder` with
//! `skip_layer=2`): the prompt (a JSON prompt first rewritten as the compact markdown of
//! `json_to_compact_markdown`) tokenized by Qwen3.5's tokenizer with CJK characters split into
//! tokens of their own, without a chat template or special tokens, through Qwen3.5-27B; the
//! condition is `hidden_states[-3]` (the residual after all but the last two layers: 5120 wide).

use crate::model::Quant;
use crate::safetensors::ModelFiles;
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// The reference's tokenizer length limit.
pub const MAX_TOKENS: usize = 7000;
/// Layers left out at the end (`skip_layer`).
pub const SKIP_LAYERS: usize = 2;

/// The CJK ranges `Qwen35TextEncoder` isolates before the tokenizer's own pre-tokenizer.
const CJK: [(u32, u32); 9] = [
    (0x1100, 0x11ff),
    (0x2e80, 0xa4cf),
    (0xa840, 0xd7af),
    (0xf900, 0xfaff),
    (0xfe30, 0xfe4f),
    (0xff65, 0xffdc),
    (0x20000, 0x2ffff),
    (0, 0),
    (0, 0),
];

/// The tokenizer (`tokenizer.json` of the text encoder's folder) with the CJK split.
pub fn load_tokenizer(dir: &Path) -> Result<Tokenizer> {
    let raw = crate::fsx::read(&dir.join("tokenizer.json")).with_context(|| format!("read {}/tokenizer.json", dir.display()))?;
    let mut v: Value = serde_json::from_slice(&raw).context("tokenizer.json")?;
    let class: String = CJK
        .iter()
        .filter(|r| r.1 > 0)
        .map(|&(a, b)| format!("{}-{}", char::from_u32(a).unwrap(), char::from_u32(b).unwrap()))
        .collect();
    let split = json!({"type": "Split", "pattern": {"Regex": format!("([{class}])")}, "behavior": "Isolated", "invert": false});
    let orig = v.get("pre_tokenizer").cloned().unwrap_or(Value::Null);
    v["pre_tokenizer"] = if orig.is_null() {
        split
    } else {
        json!({"type": "Sequence", "pretokenizers": [split, orig]})
    };
    crate::tokenizer::from_value(&v).context("MAGI-2 text tokenizer")
}

fn one_line(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.split_whitespace().collect::<Vec<_>>().join(" "),
        Some(o) => py_str(o).split_whitespace().collect::<Vec<_>>().join(" "),
    }
}

/// Python's `str()` of a JSON value (`repr` inside containers).
fn py_str(v: &Value) -> String {
    fn repr(v: &Value) -> String {
        match v {
            Value::String(s) => {
                if s.contains('\'') && !s.contains('"') {
                    format!("\"{s}\"")
                } else {
                    format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'"))
                }
            }
            o => py_str(o),
        }
    }
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        Value::Array(a) => format!("[{}]", a.iter().map(repr).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => format!(
            "{{{}}}",
            m.iter().map(|(k, v)| format!("'{k}': {}", repr(v))).collect::<Vec<_>>().join(", ")
        ),
    }
}

fn strip_empty(v: Value) -> Value {
    match v {
        Value::Object(m) => Value::Object(
            m.into_iter()
                .map(|(k, v)| (k, strip_empty(v)))
                .filter(|(_, v)| {
                    !(v.is_null() || v.as_array().is_some_and(|a| a.is_empty()) || v.as_object().is_some_and(|o| o.is_empty()))
                })
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.into_iter().filter(|v| !v.is_null()).map(strip_empty).collect()),
        o => o,
    }
}

fn obj(v: Option<&Value>) -> serde_json::Map<String, Value> {
    v.and_then(|v| v.as_object()).cloned().unwrap_or_default()
}

fn list(v: Option<&Value>) -> Vec<Value> {
    match v {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => a.clone(),
        Some(o) => vec![o.clone()],
    }
}

/// `json_to_compact_markdown`: a structured prompt (an object with `global_layer`) as the
/// compact lines the model was trained on; anything else as given.
pub fn compact_markdown(prompt: &str) -> String {
    let Ok(v) = serde_json::from_str::<Value>(prompt.trim()) else {
        return prompt.to_string();
    };
    let v = strip_empty(v);
    let Some(o) = v.as_object().filter(|o| o.contains_key("global_layer")) else {
        return prompt.to_string();
    };
    let g = obj(o.get("global_layer"));
    let dynl = obj(o.get("dynamic_layer"));
    let mut lines: Vec<String> = Vec::new();
    let context = one_line(g.get("context"));
    let description = one_line(g.get("description"));
    if !context.is_empty() || !description.is_empty() {
        lines.push(if context.is_empty() {
            "context".into()
        } else {
            format!("context: {context}")
        });
        if !description.is_empty() {
            lines.push(description);
        }
    }
    let ae = obj(g.get("aesthetics"));
    let parts: Vec<String> = [("style", "style"), ("mood", "mood_atmosphere"), ("color", "color_scheme")]
        .iter()
        .filter_map(|(l, k)| {
            let v = one_line(ae.get(*k));
            (!v.is_empty()).then(|| format!("{l}={v}"))
        })
        .collect();
    if !parts.is_empty() {
        lines.push(format!("aesthetics: {}", parts.join("; ")));
    }
    let audio = obj(g.get("audio_baseline"));
    let dialogue = obj(audio.get("dialogue"));
    let mut ap = Vec::new();
    let language = one_line(dialogue.get("language"));
    let speakers = list(dialogue.get("speaker_tags"));
    let ambience = one_line(audio.get("ambience"));
    if !language.is_empty() {
        ap.push(format!("language={language}"));
    }
    if !speakers.is_empty() {
        ap.push(format!(
            "speakers={}",
            speakers.iter().map(|s| one_line(Some(s))).collect::<Vec<_>>().join(",")
        ));
    }
    if !ambience.is_empty() {
        ap.push(format!("ambience={ambience}"));
    }
    if !ap.is_empty() {
        lines.push(format!("audio: {}", ap.join("; ")));
    }
    if let Some(Value::Array(subjects)) = g.get("alive_subjects_static")
        && !subjects.is_empty()
    {
        lines.push("subjects:".into());
        for s in subjects.iter().filter_map(|s| s.as_object()) {
            let head: Vec<String> = [one_line(s.get("subject_id")), one_line(s.get("description"))]
                .into_iter()
                .filter(|p| !p.is_empty())
                .collect();
            let extra: Vec<String> = [one_line(s.get("position")), one_line(s.get("orientation"))]
                .into_iter()
                .filter(|p| !p.is_empty())
                .collect();
            let va = obj(s.get("visual_attributes"));
            let attrs: Vec<String> = ["gender", "age_group", "ethnicity", "clothing", "appearance_details"]
                .iter()
                .filter_map(|k| {
                    let v = va.get(*k).filter(|v| !(v.is_null() || v.as_array().is_some_and(|a| a.is_empty())));
                    let v = one_line(v);
                    (!v.is_empty()).then(|| format!("{k}={v}"))
                })
                .collect();
            let mut row = format!(" - {}", head.join(" | "));
            if !extra.is_empty() {
                row += &format!(" ({})", extra.join("; "));
            }
            if !attrs.is_empty() {
                row += &format!(" :: {}", attrs.join("; "));
            }
            lines.push(row);
        }
    }
    if let Some(Value::Array(objects)) = g.get("objects_static")
        && !objects.is_empty()
    {
        lines.push("objects:".into());
        for s in objects.iter().filter_map(|s| s.as_object()) {
            let head: Vec<String> = [one_line(s.get("object_id")), one_line(s.get("description"))]
                .into_iter()
                .filter(|p| !p.is_empty())
                .collect();
            let det: Vec<String> = [one_line(s.get("shape_and_color")), one_line(s.get("position"))]
                .into_iter()
                .filter(|p| !p.is_empty())
                .collect();
            let mut row = format!(" - {}", head.join(" | "));
            if !det.is_empty() {
                row += &format!(" :: {}", det.join("; "));
            }
            lines.push(row);
        }
    }
    if let Some(Value::Array(segments)) = dynl.get("timeline_segments")
        && !segments.is_empty()
    {
        lines.push("timeline:".into());
        for seg in segments.iter().filter_map(|s| s.as_object()) {
            let basic = obj(seg.get("segment_basic_info"));
            let ts = one_line(basic.get("timestamp_range"));
            let desc = one_line(basic.get("segment_description"));
            let mut head = if ts.is_empty() { " -".to_string() } else { format!(" - {ts}") };
            if !desc.is_empty() {
                head += &format!(" {desc}");
            }
            lines.push(head.trim_end().to_string());
            let sa = obj(seg.get("audio"));
            for d in list(sa.get("dialogue_lines")).iter().filter_map(|d| d.as_object()) {
                let speaker = one_line(d.get("speaker"));
                let text = one_line(d.get("text"));
                let ts = one_line(d.get("timestamp"));
                if !text.is_empty() {
                    let mut line = if speaker.is_empty() {
                        format!("   - dialogue: {text}")
                    } else {
                        format!("   - dialogue {speaker}: {text}")
                    };
                    if !ts.is_empty() {
                        line += &format!(" ({ts})");
                    }
                    lines.push(line);
                }
            }
            for a in list(seg.get("alive_subjects")).iter().filter_map(|d| d.as_object()) {
                let sid = one_line(a.get("subject_id"));
                let act = obj(a.get("action"));
                let parts: Vec<String> = ["primary_action", "interaction", "facial_expression"]
                    .iter()
                    .map(|k| one_line(act.get(*k)))
                    .filter(|p| !p.is_empty())
                    .collect();
                if !parts.is_empty() {
                    lines.push(format!("   - action {sid}: {}", parts.join("; ")));
                }
            }
            for ob in list(seg.get("objects")).iter().filter_map(|d| d.as_object()) {
                let oid = one_line(ob.get("object_id"));
                let st = obj(ob.get("dynamic_state"));
                let parts: Vec<String> = ["state_change", "motion_detail"]
                    .iter()
                    .map(|k| one_line(st.get(*k)))
                    .filter(|p| !p.is_empty())
                    .collect();
                if !parts.is_empty() {
                    lines.push(format!("   - objects {oid}: {}", parts.join("; ")));
                }
            }
        }
    }
    if let Some(Value::Array(r)) = o.get("reference_layer") {
        for l in r {
            let s = match l {
                Value::String(s) => s.clone(),
                o => o.to_string(),
            };
            if !s.trim().is_empty() {
                lines.push(s);
            }
        }
    }
    lines.into_iter().filter(|l| !l.trim().is_empty()).collect::<Vec<_>>().join("\n")
}

/// `_normalize_prompt`: JSON objects and arrays through [`compact_markdown`].
pub fn normalize(prompt: &str) -> String {
    match serde_json::from_str::<Value>(prompt) {
        Ok(Value::Object(_)) | Ok(Value::Array(_)) => compact_markdown(prompt),
        _ => prompt.to_string(),
    }
}

/// Qwen3.5 as MAGI-2's text encoder: tokenizer kept, model loaded per [`Self::encode`] call and
/// freed after it (the reference keeps it off the card while the transformer runs).
pub struct TextEncoder {
    pub dir: PathBuf,
    tok: Tokenizer,
}

impl TextEncoder {
    pub fn new(dir: &Path) -> Result<Self> {
        Ok(Self {
            dir: dir.to_path_buf(),
            tok: load_tokenizer(dir)?,
        })
    }

    /// The prompt's token ids (normalized, truncated to [`MAX_TOKENS`]).
    pub fn tokenize(&self, prompt: &str) -> Result<Vec<u32>> {
        let p = normalize(prompt);
        let mut ids = self
            .tok
            .encode(p.as_str(), false)
            .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?
            .get_ids()
            .to_vec();
        ids.truncate(MAX_TOKENS);
        Ok(ids)
    }

    /// The token rows covering `target` in the normalized prompt (`get_target_token_indices`:
    /// the tokens whose text overlaps the first occurrence), from the decoded prefixes.
    pub fn target_rows(&self, prompt: &str, target: &str) -> Result<Option<Vec<usize>>> {
        let p = normalize(prompt);
        let Some(start) = p.find(target) else { return Ok(None) };
        let end = start + target.len();
        let ids = self.tokenize(prompt)?;
        let mut rows = Vec::new();
        let mut prev = 0usize;
        for i in 0..ids.len() {
            let s = self.tok.decode(&ids[..=i], false).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
            let cur = s.len();
            if prev.max(start) < cur.min(end) {
                rows.push(i);
            }
            prev = cur;
            if prev >= end {
                break;
            }
        }
        Ok((!rows.is_empty()).then_some(rows))
    }

    /// Each prompt's condition (`[n, hidden]`), one model load for all of them. Empty prompts
    /// give no rows.
    pub fn encode(&self, prompts: &[&str], q: Quant) -> Result<Vec<Vec<f32>>> {
        let files = ModelFiles::open(&self.dir, false)?;
        let cfg = crate::config::QwenConfig::load(&self.dir)?;
        if cfg.num_hidden_layers <= SKIP_LAYERS {
            bail!("the text encoder has {} layers", cfg.num_hidden_layers);
        }
        let layer = cfg.num_hidden_layers - SKIP_LAYERS - 1;
        let hidden = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let model = crate::qwen::QwenModel::load(cfg, &files, q)?;
        let mut out = Vec::with_capacity(prompts.len());
        for p in prompts {
            let ids = self.tokenize(p)?;
            if ids.is_empty() {
                out.push(Vec::new());
                continue;
            }
            crate::tokenizer::check_ids(&ids, vocab, "the MAGI-2 text encoder")?;
            let mut sess = model.new_session();
            sess.capture = vec![layer];
            model.forward_hidden_mm(&mut sess, &ids, &[]);
            let (_, x) = sess.captured.pop().context("text encoder layer not captured")?;
            if x.len() != ids.len() * hidden {
                bail!("text encoder: {} values for {} tokens", x.len(), ids.len());
            }
            out.push(x);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference's `json_to_compact_markdown` on its own sample structured prompt
    /// (`assets/sample_enhanced_t2v.json` of MAGI-2-preview, Apache-2.0).
    #[test]
    fn structured_prompts_read_as_the_reference_writes_them() {
        let d = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/");
        let raw = std::fs::read_to_string(format!("{d}magi2_prompt.json")).unwrap();
        let want = std::fs::read_to_string(format!("{d}magi2_prompt.md")).unwrap();
        assert_eq!(normalize(&raw), want);
        assert_eq!(normalize("A red fox in snow"), "A red fox in snow");
    }

    /// The CJK split goes in front of the tokenizer's own pre-tokenizer and loads; each CJK
    /// character becomes a piece of its own.
    #[test]
    fn the_cjk_split_isolates_each_character() {
        let dir = crate::snapshot::test_dir().join("magi2-tokenizer");
        crate::qwen::tiny::write(&dir, false, false).unwrap();
        let te = TextEncoder::new(&dir).unwrap();
        let a = te.tokenize("ab").unwrap();
        let b = te.tokenize("a漢字b").unwrap();
        assert!(b.len() > a.len());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
