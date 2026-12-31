//! MiniCPM-o 5.5 uses a Qwen3.5 MoE text GGUF with its own multimodal
//! delimiters. Its Whisper and vision towers are separate GGUF files.
use crate::gguf::{self, Header, Value};
use crate::pixtral::Mmproj;
use crate::qwen::VisionSpan;
use std::path::{Path, PathBuf};

#[cfg(feature = "hf")]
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
        (248088, "<slice>"),
        (248089, "</slice>"),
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

/// Group the overview and its optional detail grid. The shared vision span
/// format also travels over split links and through session snapshots.
/// In our prompt, </image><slice> and </slice><slice> take two tokens,
/// and a row break adds one newline. Every new image has its own image id.
fn group(spans: &[VisionSpan]) -> (usize, usize) {
    let end = |s: VisionSpan| s.start + s.gh * s.gw;
    if spans.len() < 2 || spans[1].start != end(spans[0]) + 2 {
        return (1, 0);
    }
    let mut cols = None;
    let mut count = 1;
    for pair in spans[1..].windows(2) {
        let s = pair[1];
        if (s.gh, s.gw) != (spans[1].gh, spans[1].gw) {
            break;
        }
        match s.start.checked_sub(end(pair[0])) {
            Some(2) => {}
            Some(3) => {
                cols.get_or_insert(count);
            }
            _ => break,
        }
        count += 1;
    }
    let cols = cols.unwrap_or(count);
    (count + 1, if count.is_multiple_of(cols) { cols } else { count })
}

/// MiniCPM-o canvas positions. The overview is stretched across the full
/// canvas. Detail rows use the same time coordinate, with one spatial
/// coordinate per token. After the group, text resumes past the longer edge.
/// Only materialize the requested chunk, even inside a row of tiles.
pub(crate) fn positions(mut spans: &[VisionSpan], start: usize, len: usize) -> Vec<[usize; 3]> {
    let end = start + len;
    let mut pos = start;
    let mut skipped = 0;
    let mut out = Vec::with_capacity(len);
    while pos < end && !spans.is_empty() {
        let (count, cols) = group(spans);
        let (image, rest) = spans.split_at(count);
        spans = rest;
        let overview = image[0];
        let open = overview.start.saturating_sub(1);
        let last = image[count - 1];
        let close = last.start + last.gh * last.gw;
        let cells = &image[1..];
        let (height, width) = match cells.first() {
            None => (overview.gh, overview.gw),
            Some(cell) => (cell.gh * (cells.len() / cols), cell.gw * cols),
        };
        let base = open.saturating_sub(skipped);
        while pos < end && pos < open {
            out.push([pos.saturating_sub(skipped); 3]);
            pos += 1;
        }
        while pos < end && pos <= close {
            let axes = if pos == open {
                [base, base.saturating_sub(1), base.saturating_sub(1)]
            } else if pos == overview.start + overview.gh * overview.gw {
                [base, base + height, base + width]
            } else if pos < overview.start + overview.gh * overview.gw {
                let k = pos - overview.start;
                // torch.linspace(0, canvas-1, n).round()
                let map = |i: usize, n: usize, canvas: usize| {
                    base + ((i * (canvas - 1)) as f64 / n.saturating_sub(1).max(1) as f64).round_ties_even() as usize
                };
                [
                    base,
                    map(k / overview.gw, overview.gh, height),
                    map(k % overview.gw, overview.gw, width),
                ]
            } else {
                let i = cells.partition_point(|s| s.start <= pos + 1) - 1;
                let cell = cells[i];
                let row = base + (i / cols) * cell.gh;
                let col = base + (i % cols) * cell.gw;
                let n = cell.gh * cell.gw;
                if pos > cell.start + n {
                    // The newline is just beyond the right edge of this row.
                    [base, row + cell.gh - 1, base + width]
                } else {
                    // Slice delimiters sit on the first and last cells.
                    let k = pos.saturating_sub(cell.start).min(n - 1);
                    [base, row + k / cell.gw, col + k % cell.gw]
                }
            };
            out.push(axes);
            pos += 1;
        }
        skipped += close - open - height.max(width);
    }
    out.extend((pos..end).map(|p| [p.saturating_sub(skipped); 3]));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overview_and_detail_use_one_canvas_across_chunks() {
        // Two-by-two overview, then four two-by-two slices. Newline at
        // 20. A separate image follows after its own id.
        let spans = [3, 9, 15, 22, 28, 38].map(|start| VisionSpan { start, gh: 2, gw: 2 });
        let all = positions(&spans, 0, 44);
        assert_eq!(&all[2..8], &[[2, 1, 1], [2, 2, 2], [2, 2, 5], [2, 5, 2], [2, 5, 5], [2, 6, 6]]);
        assert_eq!(&all[8..14], &[[2, 2, 2], [2, 2, 2], [2, 2, 3], [2, 3, 2], [2, 3, 3], [2, 3, 3]]);
        assert_eq!(all[19], [2, 3, 5]);
        assert_eq!(all[20], [2, 3, 6]);
        assert_eq!(all[21], [2, 4, 2]);
        assert_eq!(all[32], [2, 5, 5]);
        assert_eq!(all[33], [7; 3]);
        assert_eq!(all[37], [11, 10, 10]);
        assert_eq!(all[43], [14; 3]);
        for i in 0..all.len() {
            for j in i..=all.len() {
                assert_eq!(positions(&spans, i, j - i), &all[i..j]);
            }
        }
    }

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
