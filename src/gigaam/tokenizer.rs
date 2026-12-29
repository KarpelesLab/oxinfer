//! The tokenizers of the decodings (`gigaam/decoding.py`, `Tokenizer`): a character vocabulary
//! (the configuration's `vocabulary`: v1 / v2 / v3 CTC and RNN-T, the multilingual models) or
//! a SentencePiece model (`tokenizer.model`, `<name>_tokenizer.model`: v1 RNN-T, the e2e models,
//! v4's raw and e2e heads). Only decoding is needed: ids to text, and an id's piece for the word
//! timestamps.

use anyhow::{Context, Result, bail};
use std::path::Path;

/// A decoding's tokenizer. The blank id is [`Tokenizer::len`].
#[derive(Clone, Debug)]
pub enum Tokenizer {
    /// One string (usually a character) per id.
    Chars(Vec<String>),
    SentencePiece(SpDecoder),
}

impl Tokenizer {
    /// The character vocabulary of a configuration.
    pub fn chars(vocab: Vec<String>) -> Self {
        Self::Chars(vocab)
    }

    /// A SentencePiece model file.
    pub fn sentencepiece(path: &Path) -> Result<Self> {
        let b = std::fs::read(path).with_context(|| format!("tokenizer {}", path.display()))?;
        Ok(Self::SentencePiece(
            SpDecoder::parse(&b).with_context(|| path.display().to_string())?,
        ))
    }

    /// Number of tokens (the blank is the next id).
    pub fn len(&self) -> usize {
        match self {
            Self::Chars(v) => v.len(),
            Self::SentencePiece(s) => s.pieces.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether this is a character vocabulary.
    pub fn is_charwise(&self) -> bool {
        matches!(self, Self::Chars(_))
    }

    /// The text of `ids` (`Tokenizer.decode`).
    pub fn decode(&self, ids: &[u32]) -> String {
        match self {
            Self::Chars(v) => ids.iter().filter_map(|&i| v.get(i as usize)).map(String::as_str).collect(),
            Self::SentencePiece(s) => s.decode(ids),
        }
    }

    /// The piece of one id (`Tokenizer.id_to_str`: SentencePiece's `IdToPiece`, `▁` kept).
    pub fn piece(&self, id: u32) -> &str {
        match self {
            Self::Chars(v) => v.get(id as usize).map_or("", String::as_str),
            Self::SentencePiece(s) => s.pieces.get(id as usize).map_or("", |p| p.text.as_str()),
        }
    }
}

/// The pieces of a SentencePiece model, for decoding.
#[derive(Clone, Debug)]
pub struct SpDecoder {
    pub pieces: Vec<crate::flux::spiece::Piece>,
}

impl SpDecoder {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let m = crate::flux::spiece::parse(bytes)?;
        if m.pieces.is_empty() {
            bail!("empty SentencePiece model");
        }
        Ok(Self { pieces: m.pieces })
    }

    /// SentencePiece's `DecodeIds`: control pieces dropped, the unknown piece as ` ⁇ `, byte
    /// pieces (`<0xNN>`) as their bytes, `▁` as a space, the leading space dropped.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for (n, &id) in ids.iter().enumerate() {
            let Some(p) = self.pieces.get(id as usize) else { continue };
            match p.kind {
                // Control and unused pieces have no surface.
                3 | 5 => continue,
                2 => bytes.extend_from_slice(" \u{2047} ".as_bytes()),
                6 => {
                    if let Some(h) = p.text.strip_prefix("<0x").and_then(|s| s.strip_suffix('>'))
                        && let Ok(b) = u8::from_str_radix(h, 16)
                    {
                        bytes.push(b);
                    }
                }
                _ => {
                    let t = p.text.replace('\u{2581}', " ");
                    // The first piece's dummy-prefix space is not part of the text.
                    let t = if n == 0 || bytes.is_empty() {
                        t.strip_prefix(' ').unwrap_or(&t).to_string()
                    } else {
                        t
                    };
                    bytes.extend_from_slice(t.as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flux::spiece::Piece;

    fn sp(texts: &[(&str, u32)]) -> SpDecoder {
        SpDecoder {
            pieces: texts
                .iter()
                .map(|&(t, k)| Piece {
                    text: t.to_string(),
                    score: 0.0,
                    kind: k,
                })
                .collect(),
        }
    }

    #[test]
    fn sentencepiece_decoding() {
        let d = sp(&[
            ("<unk>", 2),
            ("<s>", 3),
            ("▁при", 1),
            ("вет", 1),
            ("▁мир", 1),
            ("!", 1),
            ("<0x41>", 6),
        ]);
        assert_eq!(d.decode(&[2, 3, 4, 5]), "привет мир!");
        assert_eq!(d.decode(&[1, 2, 3]), "привет");
        assert_eq!(d.decode(&[6, 4]), "A мир");
        assert_eq!(d.decode(&[]), "");
    }

    #[test]
    fn chars() {
        let t = Tokenizer::chars([" ", "а", "б"].iter().map(|s| s.to_string()).collect());
        assert_eq!(t.decode(&[1, 0, 2]), "а б");
        assert_eq!(t.len(), 3);
        assert_eq!(t.piece(2), "б");
    }
}
