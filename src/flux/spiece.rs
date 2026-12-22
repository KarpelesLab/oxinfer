//! A T5 tokenizer from a SentencePiece model file (`spiece.model`), for pipelines that ship no
//! `tokenizer.json` (`lodestones/Chroma1-HD`'s `tokenizer/` has the SentencePiece file only).
//!
//! The file is a `sentencepiece.ModelProto` protobuf: the pieces with their unigram scores and
//! types, and the normalizer's precompiled character map. [`t5_tokenizer_json`] writes the
//! `tokenizer.json` that transformers' converter (`T5Converter` in `convert_slow_tokenizer.py`)
//! makes from it: a Unigram model over the pieces plus T5's `<extra_id_N>` sentinels (highest
//! id first), the normalizer `Precompiled -> Strip(right) -> " {2,}" to "▁"`, a Metaspace
//! pre-tokenizer and `$A </s>` post-processing. For T5-XXL's file the result has the vocabulary
//! and normalizer of the `tokenizer.json` FLUX.1 repositories carry.

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

/// One piece of the model.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub text: String,
    pub score: f32,
    /// SentencePiece's type: 1 normal, 2 unknown, 3 control, 4 user defined, 5 unused, 6 byte.
    pub kind: u32,
}

/// What a tokenizer needs from a `ModelProto`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpModel {
    pub pieces: Vec<Piece>,
    /// `normalizer_spec.precompiled_charsmap`.
    pub charsmap: Vec<u8>,
    /// `trainer_spec.model_type`: 1 unigram (the default), 2 BPE, 3 word, 4 char.
    pub model_type: u32,
    /// `trainer_spec.unk_id` (default 0).
    pub unk_id: u32,
}

/// A protobuf reader over one message's bytes.
struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

/// A field's payload.
enum Field<'a> {
    Varint(u64),
    Fixed32(u32),
    Fixed64,
    Bytes(&'a [u8]),
}

impl<'a> Reader<'a> {
    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = *self.b.get(self.pos).context("truncated protobuf varint")?;
            self.pos += 1;
            v |= ((byte & 0x7f) as u64) << shift;
            if byte & 0x80 == 0 {
                return Ok(v);
            }
        }
        bail!("protobuf varint too long")
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.b.len())
            .context("truncated protobuf field")?;
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    /// The next `(field number, payload)`; None at the end.
    fn next(&mut self) -> Result<Option<(u64, Field<'a>)>> {
        if self.pos >= self.b.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let f = match key & 7 {
            0 => Field::Varint(self.varint()?),
            1 => {
                self.take(8)?;
                Field::Fixed64
            }
            2 => {
                let n = self.varint()? as usize;
                Field::Bytes(self.take(n)?)
            }
            5 => {
                let b = self.take(4)?;
                Field::Fixed32(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            w => bail!("protobuf wire type {w} is not supported"),
        };
        Ok(Some((key >> 3, f)))
    }
}

/// Parses a SentencePiece model file.
pub fn parse(bytes: &[u8]) -> Result<SpModel> {
    let mut m = SpModel {
        model_type: 1,
        ..Default::default()
    };
    let mut r = Reader { b: bytes, pos: 0 };
    while let Some((field, f)) = r.next()? {
        match (field, f) {
            // repeated SentencePiece pieces = 1 { piece = 1, score = 2, type = 3 }
            (1, Field::Bytes(b)) => {
                let mut p = Piece {
                    text: String::new(),
                    score: 0.0,
                    kind: 1,
                };
                let mut r = Reader { b, pos: 0 };
                while let Some((field, f)) = r.next()? {
                    match (field, f) {
                        (1, Field::Bytes(s)) => p.text = std::str::from_utf8(s).context("SentencePiece piece is not UTF-8")?.to_string(),
                        (2, Field::Fixed32(v)) => p.score = f32::from_bits(v),
                        (3, Field::Varint(v)) => p.kind = v as u32,
                        _ => {}
                    }
                }
                m.pieces.push(p);
            }
            // TrainerSpec trainer_spec = 2 { model_type = 3, unk_id = 40 }
            (2, Field::Bytes(b)) => {
                let mut r = Reader { b, pos: 0 };
                while let Some((field, f)) = r.next()? {
                    match (field, f) {
                        (3, Field::Varint(v)) => m.model_type = v as u32,
                        (40, Field::Varint(v)) => m.unk_id = v as u32,
                        _ => {}
                    }
                }
            }
            // NormalizerSpec normalizer_spec = 3 { precompiled_charsmap = 2 }
            (3, Field::Bytes(b)) => {
                let mut r = Reader { b, pos: 0 };
                while let Some((field, f)) = r.next()? {
                    if let (2, Field::Bytes(c)) = (field, f) {
                        m.charsmap = c.to_vec();
                    }
                }
            }
            _ => {}
        }
    }
    if m.pieces.is_empty() {
        bail!("not a SentencePiece model (no pieces)");
    }
    Ok(m)
}

/// The `tokenizer.json` of a T5 tokenizer over `m` with `extra_ids` sentinel tokens
/// (`<extra_id_0>` gets the highest id), as transformers converts it.
pub fn t5_tokenizer_json(m: &SpModel, extra_ids: usize) -> Result<Value> {
    if m.model_type != 1 {
        bail!("SentencePiece model type {} is not supported (unigram is)", m.model_type);
    }
    // (T5's: 100; each is a token of the vocabulary built here.)
    if extra_ids > 1 << 16 {
        bail!("{extra_ids} sentinel tokens (extra_ids)");
    }
    let special = |id: usize, content: &str| {
        json!({"id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
               "normalized": false, "special": true})
    };
    let mut vocab: Vec<Value> = Vec::with_capacity(m.pieces.len() + extra_ids);
    let mut added: Vec<Value> = Vec::new();
    for (i, p) in m.pieces.iter().enumerate() {
        vocab.push(json!([p.text, p.score as f64]));
        // Control pieces and the unknown piece (`<pad>`, `</s>`, `<unk>`) are special tokens.
        if matches!(p.kind, 2 | 3) {
            added.push(special(i, &p.text));
        }
    }
    for i in (0..extra_ids).rev() {
        let t = format!("<extra_id_{i}>");
        added.push(special(vocab.len(), &t));
        vocab.push(json!([t, 0.0]));
    }
    let eos = m
        .pieces
        .iter()
        .position(|p| p.text == "</s>")
        .context("SentencePiece model without </s>")?;
    let mut normalizers: Vec<Value> = Vec::new();
    if !m.charsmap.is_empty() {
        normalizers.push(json!({"type": "Precompiled", "precompiled_charsmap": crate::b64::encode(&m.charsmap)}));
    }
    normalizers.push(json!({"type": "Strip", "strip_left": false, "strip_right": true}));
    normalizers.push(json!({"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": "\u{2581}"}));
    let metaspace = json!({"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true});
    Ok(json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": {"type": "Sequence", "normalizers": normalizers},
        "pre_tokenizer": metaspace,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
            "pair": [
                {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}
            ],
            "special_tokens": {"</s>": {"id": "</s>", "ids": [eos], "tokens": ["</s>"]}}
        },
        "decoder": metaspace,
        "model": {"type": "Unigram", "unk_id": m.unk_id, "vocab": vocab, "byte_fallback": false}
    }))
}

/// The T5 tokenizer of a tokenizer folder: its `tokenizer.json`, else one built from its
/// `spiece.model` (`extra_ids` from `tokenizer_config.json`, 100 by default as T5's).
pub fn load_t5_tokenizer(dir: &std::path::Path) -> Result<crate::tokenizer::Tokenizer> {
    let tj = dir.join("tokenizer.json");
    if crate::fsx::exists(&tj) {
        return crate::tokenizer::Tokenizer::from_file(tj);
    }
    let sp = dir.join("spiece.model");
    let bytes = crate::fsx::read(&sp).with_context(|| format!("no tokenizer.json or spiece.model in {}", dir.display()))?;
    let extra = crate::fsx::read(&dir.join("tokenizer_config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .and_then(|c| c["extra_ids"].as_u64())
        .unwrap_or(100) as usize;
    let m = parse(&bytes).with_context(|| sp.display().to_string())?;
    crate::tokenizer::from_value(&t5_tokenizer_json(&m, extra)?).with_context(|| sp.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varint(mut v: u64, out: &mut Vec<u8>) {
        while v >= 0x80 {
            out.push(v as u8 | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }

    fn bytes_field(n: u64, b: &[u8], out: &mut Vec<u8>) {
        varint(n << 3 | 2, out);
        varint(b.len() as u64, out);
        out.extend_from_slice(b);
    }

    /// A `ModelProto` with the given pieces `(text, score, type)`.
    fn proto(pieces: &[(&str, f32, u64)]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(t, s, k) in pieces {
            let mut p = Vec::new();
            bytes_field(1, t.as_bytes(), &mut p);
            varint(2 << 3 | 5, &mut p);
            p.extend_from_slice(&s.to_le_bytes());
            varint(3 << 3, &mut p);
            varint(k, &mut p);
            bytes_field(1, &p, &mut out);
        }
        // trainer_spec: model_type = 1 (unigram), unk_id = 2, plus a field this reader skips.
        let mut t = Vec::new();
        varint(3 << 3, &mut t);
        varint(1, &mut t);
        varint(40 << 3, &mut t);
        varint(2, &mut t);
        bytes_field(1, b"corpus.txt", &mut t);
        bytes_field(2, &t, &mut out);
        // normalizer_spec: name, no character map.
        let mut n = Vec::new();
        bytes_field(1, b"identity", &mut n);
        bytes_field(3, &n, &mut out);
        out
    }

    #[test]
    fn t5_tokenizer_from_a_sentencepiece_model() {
        let pieces = [
            ("<pad>", 0.0, 3),
            ("</s>", 0.0, 3),
            ("<unk>", 0.0, 2),
            ("\u{2581}", -2.0, 1),
            ("\u{2581}a", -3.0, 1),
            ("\u{2581}cat", -4.0, 1),
            ("\u{2581}dog", -4.5, 1),
            ("s", -3.5, 1),
            ("a", -5.0, 1),
            ("c", -6.0, 1),
            ("t", -6.0, 1),
        ];
        let m = parse(&proto(&pieces)).unwrap();
        assert_eq!(m.pieces.len(), 11);
        assert_eq!((m.unk_id, m.model_type), (2, 1));
        assert_eq!(
            m.pieces[5],
            Piece {
                text: "\u{2581}cat".into(),
                score: -4.0,
                kind: 1
            }
        );
        let j = t5_tokenizer_json(&m, 3).unwrap();
        // Sentinels after the pieces, <extra_id_0> last.
        assert_eq!(j["model"]["vocab"].as_array().unwrap().len(), 14);
        assert_eq!(j["model"]["vocab"][11][0], "<extra_id_2>");
        assert_eq!(j["model"]["vocab"][13][0], "<extra_id_0>");
        assert_eq!(j["added_tokens"].as_array().unwrap().len(), 6);
        let tok = crate::tokenizer::from_value(&j).unwrap();
        // "a cats  dog" -> ▁a ▁cat s ▁dog </s> (runs of spaces collapse, </s> appended).
        let ids = tok.encode("a cats  dog ", true).unwrap().get_ids().to_vec();
        assert_eq!(ids, vec![4, 5, 7, 6, 1]);
        assert_eq!(tok.token_to_id("<extra_id_0>"), Some(13));
    }

    #[test]
    fn rejects_other_files() {
        assert!(parse(b"").is_err());
        assert!(parse(&[0x0a, 0x7f, 1, 2]).is_err());
        let mut m = parse(&proto(&[("</s>", 0.0, 3)])).unwrap();
        m.model_type = 2;
        assert!(t5_tokenizer_json(&m, 0).is_err());
    }
}
