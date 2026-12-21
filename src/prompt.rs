//! A rendered prompt that remembers which of its parts are the chat template's control tokens
//! and which are text to take literally ([`Prompt`]).
//!
//! A chat template writes its markup as special tokens (`<｜User｜>`, `<think>`) around text it
//! does not control: the system prompt, the user's message, tool schemas, tool results. Tokenized
//! as one string, a special token spelled out inside that text becomes the same id as the
//! template's own, and a tool result can open a turn. DeepSeek V4.1's encoder
//! (`encoding/encoding.py`, `tokenize_prompt`, since `-1214`) therefore gives only the template's
//! own tokens their ids and encodes everything between them with a tokenizer that has no added
//! tokens. A [`Prompt`] carries what that needs: [`crate::chat::ChatFormat`]'s `*_prompt` methods
//! build one, and [`Prompt::encode`] tokenizes it. Formats that do not mark their parts
//! (every format but [`crate::chat::DeepSeek41Chat`] so far) give a prompt of one
//! [`Prompt::template`] part, tokenized whole as before.

use crate::tokenizer::Tokenizer;
use anyhow::{Result, anyhow};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Text tokenized as a whole with the tokenizer as it is: special tokens are found wherever
    /// they are spelled.
    Template,
    /// One control token of the template.
    Control,
    /// Text in which nothing is a special token.
    Literal,
}

/// The text of a prompt in parts: template text tokenized as a whole (special tokens found
/// anywhere, what every prompt was before), single control tokens, and literal text in which
/// the spelling of a special token is ordinary text. [`Prompt::encode`] gives the ids;
/// `to_string()` the text, the same whatever the parts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Prompt {
    /// Never empty strings; neighbours of kind `Template` or `Literal` are merged.
    parts: Vec<(Kind, String)>,
}

impl Prompt {
    /// An empty prompt.
    pub fn new() -> Self {
        Self::default()
    }

    /// Text tokenized as a whole, special tokens found wherever they are spelled (a prompt
    /// rendered by a format that does not mark its parts, a raw prompt, media placeholders).
    pub fn template(text: impl AsRef<str>) -> Self {
        let mut p = Self::new();
        p.push_template(text.as_ref());
        p
    }

    /// Text taken literally (what a user, a tool or a system prompt says).
    pub fn literal(text: impl AsRef<str>) -> Self {
        let mut p = Self::new();
        p.push_literal(text.as_ref());
        p
    }

    /// The content of a user message: the placeholders of its attachments (`media`, as
    /// [`crate::mm`] writes them: template text), then what the user wrote (literal).
    pub fn user(media: &str, text: &str) -> Self {
        let mut p = Self::template(media);
        p.push_literal(text);
        p
    }

    /// The content of a user message for a format that keeps a message's blocks in the order
    /// given (DeepSeek V4.1): `blocks` joined by `sep`, a text block (`Some`) literal, an image
    /// block (`None`) a run of the control token `image`, as many as the next of `runs`. The
    /// separator is literal text, tokenized with the text around it as the format's own encoder
    /// does (`".\n\n"` is one token of V4.1's tokenizer where `"."` and `"\n\n"` are two).
    /// `None` when `blocks` has not one image block per run.
    pub fn blocks(sep: &str, image: &str, runs: &[usize], blocks: &[Option<&str>]) -> Option<Self> {
        if blocks.iter().filter(|b| b.is_none()).count() != runs.len() {
            return None;
        }
        let (mut p, mut runs) = (Self::new(), runs.iter());
        for (i, block) in blocks.iter().enumerate() {
            if i > 0 {
                p.push_literal(sep);
            }
            match block {
                Some(text) => p.push_literal(text),
                None => (0..*runs.next()?).for_each(|_| p.push_control(image)),
            }
        }
        Some(p)
    }

    /// The images of `media`, the placeholders [`crate::mm`] writes for such a format (a run of
    /// `image` per image, each followed by `sep`): the length of each run. `None` for other
    /// text.
    pub fn image_runs(media: &str, sep: &str, image: &str) -> Option<Vec<usize>> {
        let mut runs = Vec::new();
        for run in media.split(sep).filter(|r| !r.is_empty()) {
            let n = run.matches(image).count();
            if n * image.len() != run.len() {
                return None;
            }
            runs.push(n);
        }
        Some(runs)
    }

    fn push(&mut self, kind: Kind, text: &str) {
        if text.is_empty() {
            return;
        }
        match self.parts.last_mut() {
            Some((k, s)) if *k == kind && kind != Kind::Control => s.push_str(text),
            _ => self.parts.push((kind, text.to_string())),
        }
    }

    /// Appends text tokenized as a whole (see [`Prompt::template`]).
    pub fn push_template(&mut self, text: &str) {
        self.push(Kind::Template, text);
    }

    /// Appends one control token of the template (`<｜User｜>`). It must be an added token of
    /// the tokenizer the prompt is encoded with ([`Prompt::encode`]).
    pub fn push_control(&mut self, token: &str) {
        self.push(Kind::Control, token);
    }

    /// Appends text taken literally.
    pub fn push_literal(&mut self, text: &str) {
        self.push(Kind::Literal, text);
    }

    /// Appends literal text in which each occurrence of one of `tokens` is a control token (the
    /// leftmost, and the longest of those that start there): a template's own fixed text, or
    /// text in which a few markers keep their meaning (the grounding markers of a DeepSeek V4.1
    /// reply).
    pub fn push_marked(&mut self, text: &str, tokens: &[&str]) {
        let mut rest = text;
        loop {
            let next = tokens
                .iter()
                .filter(|t| !t.is_empty())
                .filter_map(|t| rest.find(t).map(|at| (at, *t)))
                .min_by_key(|&(at, t)| (at, std::cmp::Reverse(t.len())));
            let Some((at, token)) = next else { break };
            self.push_literal(&rest[..at]);
            self.push_control(token);
            rest = &rest[at + token.len()..];
        }
        self.push_literal(rest);
    }

    /// The text with each literal part (what a user wrote) replaced by `f` of it: for a format
    /// whose template rewrites the text it is given (Muse Glimmer breaks the spelling of a
    /// special token there) and then tokenizes the whole as one string.
    pub fn text_with(&self, f: impl Fn(&str) -> String) -> String {
        self.parts
            .iter()
            .map(|(kind, text)| if *kind == Kind::Literal { f(text) } else { text.clone() })
            .collect()
    }

    /// Whether the prompt opens with literal text (what a user wrote, not an attachment).
    pub fn opens_with_text(&self) -> bool {
        matches!(self.parts.first(), Some((Kind::Literal, _)))
    }

    /// Whether the prompt ends with literal text.
    pub fn ends_with_text(&self) -> bool {
        matches!(self.parts.last(), Some((Kind::Literal, _)))
    }

    /// Appends the parts of `other`.
    pub fn append(&mut self, other: &Prompt) {
        for (kind, text) in &other.parts {
            self.push(*kind, text);
        }
    }

    /// `self` followed by `other`.
    pub fn with(mut self, other: &Prompt) -> Self {
        self.append(other);
        self
    }

    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// Removes `text` from the end of the prompt when the prompt ends with it, and not in the
    /// middle of a control token; whether it did.
    pub fn strip_suffix(&mut self, text: &str) -> bool {
        let mut left = text.len();
        let mut keep = self.parts.len();
        // (Checked before anything is removed.)
        while left > 0 {
            let Some(k) = keep.checked_sub(1) else { return false };
            let (kind, part) = &self.parts[k];
            let n = part.len().min(left);
            let (ends, whole) = (text[..left].ends_with(&part[part.len() - n..]), n == part.len());
            if !ends || (!whole && *kind == Kind::Control) || !text.is_char_boundary(left - n) {
                return false;
            }
            left -= n;
            if whole {
                keep = k;
            } else {
                break;
            }
        }
        let cut = self.parts.iter().map(|p| p.1.len()).sum::<usize>() - text.len();
        let mut at = 0;
        self.parts.retain_mut(|(_, part)| {
            let start = at;
            at += part.len();
            if start >= cut {
                return false;
            }
            part.truncate((cut - start).min(part.len()));
            true
        });
        true
    }

    /// The control tokens as byte ranges of the text (`to_string()`), in order.
    pub fn control_spans(&self) -> Vec<std::ops::Range<usize>> {
        let mut at = 0;
        let mut spans = Vec::new();
        for (kind, text) in &self.parts {
            if *kind == Kind::Control {
                spans.push(at..at + text.len());
            }
            at += text.len();
        }
        spans
    }

    /// What follows `text` in a prompt whose text starts with it, when `text` ends where a
    /// control token starts or where the prompt ends (the tokens of the rest are then those
    /// the prompt has there). None otherwise.
    pub fn after(&self, text: &str) -> Option<Prompt> {
        let mut at = 0;
        for (i, (kind, part)) in self.parts.iter().enumerate() {
            if at == text.len() {
                if *kind != Kind::Control {
                    return None;
                }
                return Some(Prompt {
                    parts: self.parts[i..].to_vec(),
                });
            }
            if !text[at..].starts_with(part.as_str()) {
                return None;
            }
            at += part.len();
        }
        (at == text.len()).then(Prompt::new)
    }

    /// Whether some part is marked (a control token or literal text): false for a prompt that
    /// is tokenized as one string.
    pub fn is_marked(&self) -> bool {
        self.parts.iter().any(|(k, _)| *k != Kind::Template)
    }

    /// The token ids: a control token is its added token's id, the literal text between two
    /// control tokens is encoded on its own with no added token matched
    /// ([`Tokenizer::encode_literal`]), and template text as [`Tokenizer::encode`] does it
    /// (without the post-processor's tokens). A control token the tokenizer does not have as an
    /// added token is an error, as in DeepSeek's `tokenize_prompt` (encoded as text it would be
    /// a prompt the model was not trained on, with nothing to show for it).
    pub fn encode(&self, tok: &Tokenizer) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut literal = String::new();
        let flush = |literal: &mut String, ids: &mut Vec<u32>| -> Result<()> {
            if !literal.is_empty() {
                ids.extend(tok.encode_literal(literal).map_err(|e| anyhow!("encode: {e}"))?);
                literal.clear();
            }
            Ok(())
        };
        for (kind, text) in &self.parts {
            match kind {
                Kind::Literal => literal.push_str(text),
                Kind::Control => {
                    let id = tok
                        .added_token_to_id(text)
                        .ok_or_else(|| anyhow!("the tokenizer does not define the control token {text:?} of this model's chat format"))?;
                    flush(&mut literal, &mut ids)?;
                    ids.push(id);
                }
                Kind::Template => {
                    flush(&mut literal, &mut ids)?;
                    let enc = tok.encode(text.as_str(), false).map_err(|e| anyhow!("encode: {e}"))?;
                    ids.extend_from_slice(enc.get_ids());
                }
            }
        }
        flush(&mut literal, &mut ids)?;
        Ok(ids)
    }
}

impl std::fmt::Display for Prompt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.parts.iter().try_for_each(|(_, text)| f.write_str(text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`Prompt::strip_suffix`]: across parts and inside a text part, not inside a control
    /// token, nor a text the prompt does not end with.
    #[test]
    fn a_suffix_is_stripped() {
        let mut p = Prompt::new();
        p.push_literal("Hi");
        p.push_control("<e>");
        p.push_template("more text");
        let mut q = p.clone();
        assert!(q.strip_suffix("text"));
        assert_eq!(q.to_string(), "Hi<e>more ");
        let mut q = p.clone();
        assert!(q.strip_suffix("<e>more text"));
        assert_eq!((q.to_string(), q.control_spans().len()), ("Hi".to_string(), 0));
        assert!(q.strip_suffix(""));
        assert_eq!(q.to_string(), "Hi");
        for no in ["e>more text", "texts", "Hx<e>more text", "aHi<e>more text"] {
            let mut q = p.clone();
            assert!(!q.strip_suffix(no), "{no}");
            assert_eq!(q, p, "{no}");
        }
        assert!(p.strip_suffix("Hi<e>more text") && p.is_empty());
    }

    /// [`Prompt::after`]: the rest of a prompt after a text that ends where a control token
    /// starts (or where the prompt ends), and nothing after one that ends elsewhere or is not
    /// the prompt's.
    #[test]
    fn the_rest_after_a_text() {
        let mut p = Prompt::new();
        p.push_control("<s>");
        p.push_literal("Hi <e> there");
        p.push_control("<e>");
        p.push_template("more");
        let rest = p.after("<s>Hi <e> there").unwrap();
        assert_eq!(rest.to_string(), "<e>more");
        assert_eq!(rest.control_spans().first(), Some(&(0..3)));
        assert_eq!(rest.control_spans().len(), 1);
        assert_eq!(p.after("").unwrap(), p);
        assert!(p.after("<s>Hi <e> there<e>more").unwrap().is_empty());
        // Inside a part, before text that is no control token, or another text.
        assert!(p.after("<s>Hi").is_none());
        assert!(p.after("<s>Hi <e> there<e>").is_none());
        assert!(p.after("<s>Ho <e> there").is_none());
        assert!(p.after("<s>Hi <e> there<e>more and more").is_none());
    }

    fn tok() -> Tokenizer {
        Tokenizer::from_bytes(
            r#"{
            "added_tokens": [{"id": 10, "content": "<|end|>", "special": true, "normalized": false},
                             {"id": 11, "content": "<b>", "special": false, "normalized": false}],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "Ġ": 2, "ab": 3, "<": 4, ">": 5, "|": 6, "e": 7, "n": 8, "d": 9},
                      "merges": ["a b"]}
        }"#,
        )
        .unwrap()
    }

    #[test]
    fn parts_and_text() {
        let mut p = Prompt::new();
        p.push_control("<|end|>");
        p.push_literal("a");
        p.push_literal("");
        p.push_literal("b");
        p.push_marked("a<b>b<|end|>", &["<b>", "<|end|>", "<"]);
        assert_eq!(p.to_string(), "<|end|>aba<b>b<|end|>");
        assert_eq!(p.control_spans(), vec![0..7, 10..13, 14..21]);
        assert!(p.is_marked());
        assert!(!Prompt::template("a<|end|>").is_marked());
        assert!(Prompt::new().is_empty() && Prompt::user("", "").is_empty());
        let q = Prompt::template("ab").with(&Prompt::template("ab"));
        assert_eq!(q, Prompt::template("abab"));
    }

    /// Added tokens (special or not) keep their ids only where the prompt says so; a template
    /// part is what `encode` gives; literal text between two control tokens is one piece.
    #[test]
    fn encode_honours_the_parts() {
        let t = tok();
        let whole = |s: &str| t.encode(s, false).unwrap().get_ids().to_vec();
        assert_eq!(whole("ab<|end|><b>ab"), [3, 10, 11, 3]);
        assert_eq!(Prompt::template("ab<|end|><b>ab").encode(&t).unwrap(), [3, 10, 11, 3]);
        assert_eq!(t.encode_literal("ab<|end|><b>ab").unwrap(), [3, 4, 6, 7, 8, 9, 6, 5, 4, 1, 5, 3]);
        assert_eq!(Prompt::literal("a<b>b").encode(&t).unwrap(), [0, 4, 1, 5, 1]);
        // "a" + "b" are one piece ("ab" merges); a control token that is no added token is an
        // error.
        assert_eq!(t.added_token_to_id("ab"), None);
        let mut p = Prompt::new();
        p.push_control("<|end|>");
        p.push_literal("a");
        p.push_literal("b<b>");
        p.push_control("<b>");
        p.push_template("<b>a");
        assert_eq!(p.encode(&t).unwrap(), [10, 3, 4, 1, 5, 11, 11, 0]);
        p.push_control("ab");
        let e = p.encode(&t).unwrap_err().to_string();
        assert!(e.contains("does not define the control token \"ab\""), "{e}");
    }
}
