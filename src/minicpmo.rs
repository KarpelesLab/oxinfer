//! MiniCPM-o 5.5 uses a Qwen3.5 MoE text GGUF with its own multimodal
//! delimiters. Its Whisper and vision towers are separate GGUF files.
use crate::gguf::{self, Header, Value};
use crate::pixtral::Mmproj;
use crate::qwen::VisionSpan;
use std::path::{Path, PathBuf};

pub(crate) const REPO: &str = "AtomicChat/MiniCPM-o-5_5-Uncensored-GGUF";
pub(crate) const VISION: &str = "vision/MiniCPM-o-5_5-vision-F16.gguf";
pub(crate) const AUDIO: &str = "audio/MiniCPM-o-5_5-audio-F16.gguf";
pub(crate) const PLACEHOLDER: u32 = 248077;

/// The model vocabulary identifies it even when a GGUF has been renamed.
pub(crate) fn is_header(h: &Header) -> bool {
    if h.arch() != "qwen35moe" {
        return false;
    }
    let Some(tokens) = h.get("tokenizer.ggml.tokens").and_then(Value::as_array) else {
        return false;
    };
    [
        (248070, "<|audio_start|>"),
        (248071, "<|audio_end|>"),
        (PLACEHOLDER as usize, "<unk>"),
        (248078, "<image>"),
        (248079, "</image>"),
        (248090, "<image_id>"),
        (248091, "</image_id>"),
        (248102, "<|listen|>"),
    ]
    .into_iter()
    .all(|(id, token)| tokens.get(id).and_then(Value::as_str) == Some(token))
}

pub(crate) fn is_model(p: &Path) -> bool {
    gguf::is_gguf(p) && gguf::header(p).is_ok_and(|h| is_header(&h))
}

pub(crate) fn auxiliary(name: &str) -> bool {
    matches!(
        name,
        VISION
            | AUDIO
            | "tts/MiniCPM-o-5_5-projector-F16.gguf"
            | "tts/MiniCPM-o-5_5-tts-F16.gguf"
            | "token2wav-gguf/causal_hift.gguf"
            | "token2wav-gguf/encoder.gguf"
            | "token2wav-gguf/flow_extra.gguf"
            | "token2wav-gguf/flow_matching.gguf"
            | "token2wav-gguf/prompt_cache.gguf"
    )
}

pub(crate) fn vision_path(p: &Path, choice: &Mmproj) -> Option<PathBuf> {
    let candidate = match choice {
        Mmproj::None => return None,
        Mmproj::File(file) => file.clone(),
        Mmproj::Auto => p.parent()?.join(VISION),
    };
    candidate.is_file().then_some(candidate)
}

pub(crate) fn audio_path(p: &Path) -> Option<PathBuf> {
    let audio = p.parent()?.join(AUDIO);
    audio.is_file().then_some(audio)
}

/// MiniCPM-o's unsliced canvas. The opening and closing delimiters share the
/// image's time coordinate and lie just outside the spatial grid. After the
/// closing delimiter text resumes one past the longer edge. Account for
/// spans before the requested chunk, including when it starts inside a grid.
pub(crate) fn positions(spans: &[VisionSpan], start: usize, len: usize) -> Vec<[usize; 3]> {
    let mut spans = spans.iter().peekable();
    let mut skipped = 0;
    let mut out = Vec::with_capacity(len);
    for pos in start..start + len {
        while let Some(s) = spans.peek() {
            let n = s.gh * s.gw;
            if pos <= s.start + n {
                break;
            }
            skipped += n + 1 - s.gh.max(s.gw);
            spans.next();
        }
        let mut axes = [pos.saturating_sub(skipped); 3];
        if let Some(s) = spans.peek() {
            let open = s.start.saturating_sub(1);
            let base = open.saturating_sub(skipped);
            if pos == open {
                let lo = base.saturating_sub(1);
                axes = [base, lo, lo];
            } else if pos == s.start + s.gh * s.gw {
                axes = [base, base + s.gh, base + s.gw];
            } else if pos >= s.start {
                let k = pos - s.start;
                axes = [base, base + k / s.gw, base + k % s.gw];
            }
        }
        out.push(axes);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn audio_placeholders_do_not_start_the_next_image() {
        use crate::mm::{MmFeature, overrides, vision_spans};
        let feats = [
            MmFeature {
                token_id: PLACEHOLDER,
                emb: vec![1., 2.],
                n: 2,
                grids: vec![],
            },
            MmFeature {
                token_id: PLACEHOLDER,
                emb: vec![3., 4.],
                n: 2,
                grids: vec![(1, 2)],
            },
        ];
        let ids = [248070, PLACEHOLDER, PLACEHOLDER, 248071, 248078, PLACEHOLDER, PLACEHOLDER, 248079];
        assert_eq!(vision_spans(&ids, &feats).unwrap(), [(5, 1, 2)]);
        assert_eq!(
            overrides(&ids, &feats, 1).unwrap(),
            [(1, vec![1.]), (2, vec![2.]), (5, vec![3.]), (6, vec![4.])]
        );
        assert!(vision_spans(&ids[..6], &feats).is_err());
    }

    #[test]
    fn canvas_keeps_delimiters_and_chunk_boundaries() {
        let spans = [VisionSpan { start: 4, gh: 2, gw: 3 }, VisionSpan { start: 14, gh: 2, gw: 1 }];
        let expected = [
            [0; 3],
            [1; 3],
            [2; 3],
            [3, 2, 2],
            [3, 3, 3],
            [3, 3, 4],
            [3, 3, 5],
            [3, 4, 3],
            [3, 4, 4],
            [3, 4, 5],
            [3, 5, 6],
            [7; 3],
            [8; 3],
            [9, 8, 8],
            [9, 9, 9],
            [9, 10, 9],
            [9, 11, 10],
            [12; 3],
        ];
        for i in 0..expected.len() {
            assert_eq!(positions(&spans, i, expected.len() - i), expected[i..]);
        }
    }
}
