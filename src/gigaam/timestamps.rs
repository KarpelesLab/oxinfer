//! Word timestamps from token frames (`gigaam/timestamps_utils.py`).

use super::{SAMPLE_RATE, Tokenizer, Word};

/// Seconds per encoder frame for a recording of `samples` samples encoded to `frames` frames.
pub fn compute_frame_shift(samples: usize, frames: usize) -> f64 {
    samples as f64 / SAMPLE_RATE as f64 / frames as f64
}

/// Groups tokens into words at word boundaries (a SentencePiece `▁` prefix, or a space token
/// of a character vocabulary): each word spans its first token's frame to one past its last's.
pub fn frames_to_words(tok: &Tokenizer, tokens: &[u32], frames: &[usize], frame_shift: f64) -> Vec<Word> {
    let mut words = Vec::new();
    let mut chars = String::new();
    let mut fr: Vec<usize> = Vec::new();
    let mut commit = |chars: &mut String, fr: &mut Vec<usize>| {
        // (Python's list of pieces: an empty piece, a lone `▁`, still counts.)
        if fr.is_empty() {
            return;
        }
        let text = chars.trim();
        if !text.is_empty() {
            words.push(Word {
                text: text.to_string(),
                start: fr[0] as f64 * frame_shift,
                end: (fr[fr.len() - 1] + 1) as f64 * frame_shift,
            });
        }
        chars.clear();
        fr.clear();
    };
    for (&id, &f) in tokens.iter().zip(frames) {
        let mut piece = tok.piece(id);
        if let Some(rest) = piece.strip_prefix('\u{2581}') {
            commit(&mut chars, &mut fr);
            piece = rest;
        } else if piece == " " {
            commit(&mut chars, &mut fr);
            continue;
        }
        chars.push_str(piece);
        fr.push(f);
    }
    commit(&mut chars, &mut fr);
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn char_words() {
        let t = Tokenizer::chars([" ", "а", "б"].iter().map(|s| s.to_string()).collect());
        let w = frames_to_words(&t, &[1, 2, 0, 2], &[0, 2, 3, 5], 0.04);
        assert_eq!(w.len(), 2);
        assert_eq!(w[0].text, "аб");
        assert!((w[0].start - 0.0).abs() < 1e-12 && (w[0].end - 0.12).abs() < 1e-12);
        assert!((w[1].start - 0.2).abs() < 1e-12 && (w[1].end - 0.24).abs() < 1e-12);
        // A lone `▁` piece opens an empty word that the next word start drops, frames and all.
        let sp = Tokenizer::SentencePiece(crate::gigaam::tokenizer::SpDecoder {
            pieces: ["▁a", "▁", "▁b"]
                .iter()
                .map(|t| crate::flux::spiece::Piece {
                    text: t.to_string(),
                    score: 0.0,
                    kind: 1,
                })
                .collect(),
        });
        let w = frames_to_words(&sp, &[0, 1, 2], &[0, 3, 7], 0.04);
        assert_eq!(w.len(), 2);
        assert!((w[1].start - 0.28).abs() < 1e-12);
    }
}
