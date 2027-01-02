//! Word timestamps of Cohere Transcribe 2 ([`crate::cohere_asr`]), as
//! `CohereAsrV2Processor.align_word_timestamps` computes them for a generated transcript:
//!
//! - The words: the transcript through the tokenizer's normalizer, split at the word-start
//!   marker `▁` (for Chinese and Japanese, the tokenizer's pieces); each word's labels from the
//!   alignment tokenizer (`alignment_tokenizer/`, the word timestamp head's classes) after NFKC
//!   and case folding, its normalizer dropping what the head does not label (punctuation,
//!   symbols, control characters, a point that is not between digits).
//! - The word timestamp head (a CTC classifier on an early encoder block, one frame per encoder
//!   position, 80 ms) is force-aligned on the labels by Viterbi (torchaudio's `forced_align`:
//!   ties keep the state, then take the previous one), each frame split in two when the speech
//!   is too fast for one label per frame. A word spans its first label's start to its last
//!   label's end.
//! - The word boundary head (dilated convolutions with masked group norms over a later encoder
//!   block, projected to the 10 ms spectrogram frames with per-subframe embeddings, plus the
//!   features) scores each frame as a word start and a word end; a dynamic program places every
//!   start and end within 48 frames of the CTC times, in order, each word at least 6 frames long,
//!   maximizing the log-sigmoid scores minus 0.05 per frame moved. Without a placement, the CTC
//!   times stay and the reason is reported.

use crate::cohere_asr::{CohereConfig, Encoded, Features};
use crate::kernels::*;
use crate::model::{Lin, Quant, linear};
use crate::safetensors::ModelFiles;
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, bail};
use intl::unicode::{GeneralCategory as G, general_category};
use std::path::Path;

/// The word-start marker, also the CTC blank of the alignment vocabulary.
const WORD_START: char = '\u{2581}';
const GROUP_NORM_EPS: f32 = 1e-5;

struct Block<'a> {
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    /// `[h, h * k]` (input channel-major, then the tap).
    conv: Lin<'a>,
    conv_b: Vec<f32>,
    dilation: usize,
    pw: Lin<'a>,
    pw_b: Vec<f32>,
}

/// The two alignment heads and the alignment vocabulary.
pub struct Aligner<'a> {
    tok: Tokenizer,
    blank: u32,
    classes: usize,
    ctc_layer: usize,
    boundary_layer: usize,
    enc_d: usize,
    mels: usize,
    sub_factor: usize,
    h: usize,
    k: usize,
    ctc: Lin<'a>,
    ctc_b: Vec<f32>,
    enc_proj: Lin<'a>,
    enc_proj_b: Vec<f32>,
    /// `[subsampling, h]`.
    sub: Vec<f32>,
    /// `[h, mels * 5]`.
    mel_proj: Lin<'a>,
    mel_proj_b: Vec<f32>,
    blocks: Vec<Block<'a>>,
    out: Lin<'a>,
    out_b: Vec<f32>,
    hop_secs: f64,
    window: f64,
    penalty: f64,
    min_duration: usize,
}

fn vector(files: &ModelFiles, name: &str, n: usize) -> Result<Vec<f32>> {
    let info = files.info(name).with_context(|| format!("missing tensor {name}"))?;
    if info.shape.iter().product::<usize>() != n {
        bail!("tensor {name} has shape {:?}, expected {n} values", info.shape);
    }
    files.f32(name)
}

fn mat<'a>(files: &'a ModelFiles, name: &str, n_out: usize, n_in: usize) -> Result<Lin<'a>> {
    let info = files.info(name).with_context(|| format!("missing tensor {name}"))?;
    if info.shape.iter().product::<usize>() != n_out * n_in {
        bail!("tensor {name} has shape {:?}, expected [{n_out}, {n_in}]", info.shape);
    }
    if info.shape.len() == 2 {
        return crate::model::load_lin(files, name, n_out, n_in, Quant::Bf16);
    }
    files.note_use(name, true, false);
    Ok(Lin::bf16(files.bf16(name)?))
}

/// The alignment tokenizer's regular-expression normalizers (whitespace runs to a space, an
/// Arabic decimal separator between digits to a point, punctuation, symbols and control
/// characters but a point between digits dropped, then stripped), which the tokenizer
/// library here does not run (look-behind, class intersection).
pub fn alignment_normalize(text: &str) -> String {
    let digit = |c: char| matches!(general_category(c), G::DecimalNumber | G::OtherNumber);
    // `[\s\x{1C}-\x{1F}]+` to one space.
    let mut a: Vec<char> = Vec::with_capacity(text.len());
    let mut in_space = false;
    for c in text.chars() {
        if c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c) {
            if !in_space {
                a.push(' ');
            }
            in_space = true;
        } else {
            a.push(c);
            in_space = false;
        }
    }
    // An Arabic decimal separator between digits becomes a point.
    let b: Vec<char> = (0..a.len())
        .map(|i| {
            if a[i] == '\u{066b}' && i > 0 && i + 1 < a.len() && digit(a[i - 1]) && digit(a[i + 1]) {
                '.'
            } else {
                a[i]
            }
        })
        .collect();
    // Other, punctuation and symbols but the point; a point unless between digits.
    let mut c = String::with_capacity(text.len());
    for i in 0..b.len() {
        let ch = b[i];
        let drop = if ch == '.' {
            !(i + 1 < b.len() && digit(b[i + 1])) || !(i > 0 && digit(b[i - 1]))
        } else {
            matches!(
                general_category(ch),
                G::Control
                    | G::Format
                    | G::Surrogate
                    | G::PrivateUse
                    | G::Unassigned
                    | G::ConnectorPunctuation
                    | G::DashPunctuation
                    | G::OpenPunctuation
                    | G::ClosePunctuation
                    | G::InitialPunctuation
                    | G::FinalPunctuation
                    | G::OtherPunctuation
                    | G::MathSymbol
                    | G::CurrencySymbol
                    | G::ModifierSymbol
                    | G::OtherSymbol
            )
        };
        if !drop {
            c.push(ch);
        }
    }
    c.trim().to_string()
}

/// Python's `str.casefold` for the characters it differs on from lowercasing here.
fn casefold(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            'ß' | 'ẞ' => out.push_str("ss"),
            'ς' => out.push('σ'),
            _ => out.extend(c.to_lowercase()),
        }
    }
    // `to_lowercase` of a whole string would give a final sigma: per character it does not.
    out
}

/// CTC needs only the blank and the labels present in the generated transcript.
/// All candidate paths visit each frame once, so a different log-softmax
/// normalizer for that frame shifts all scores by the same amount. Keep the
/// full classifier in exact mode for identical rounding on near ties.
fn ctc_scores(weight: &Lin, bias: &[f32], hidden: &[f32], d: usize, labels: &mut [u32], blank: &mut u32, exact: bool) -> (Vec<f32>, usize) {
    let n = hidden.len() / d;
    let mut selected_bias = Vec::new();
    let (mut y, bias) = if let crate::model::Weight::Bf16(w, _) = &weight.w
        && !exact
        && weight.fold.is_none()
        && weight.lora_delta().is_none()
        && labels.len() < bias.len() / 4
    {
        let mut ids = labels.to_vec();
        ids.push(*blank);
        ids.sort_unstable();
        ids.dedup();
        let mut rows = Vec::with_capacity(ids.len() * d);
        selected_bias.reserve(ids.len());
        for &id in &ids {
            let i = id as usize;
            rows.extend_from_slice(&w[i * d..(i + 1) * d]);
            selected_bias.push(bias[i]);
        }
        for label in labels.iter_mut().chain(std::iter::once(blank)) {
            *label = ids.binary_search(label).unwrap() as u32;
        }
        // A small, per-chunk selection. Avoid making a temporary device weight.
        let mut y = vec![0f32; n * ids.len()];
        matmul(&rows, ids.len(), d, hidden, n, &mut y);
        (y, selected_bias.as_slice())
    } else {
        let mut y = vec![0f32; n * bias.len()];
        linear(weight, bias.len(), d, hidden, n, &mut y);
        (y, bias)
    };
    let c = bias.len();
    for_chunks(&mut y, c, n > 1, |_, r| {
        for (v, &b) in r.iter_mut().zip(bias) {
            *v += b;
        }
        let m = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = m + r.iter().map(|&v| (v - m).exp()).sum::<f32>().ln();
        for v in r.iter_mut() {
            *v -= lse;
        }
    });
    (y, c)
}

/// torchaudio's `forced_align` (CPU): the Viterbi path of the CTC labels `targets` over the
/// frames of `log_probs` (`[t, classes]`), as the class of each frame. None when the frames are
/// too few.
pub fn forced_align(log_probs: &[f32], classes: usize, targets: &[u32], blank: u32) -> Option<Vec<u32>> {
    forced_align_repeated(log_probs, classes, targets, blank, 1)
}

fn forced_align_repeated(log_probs: &[f32], classes: usize, targets: &[u32], blank: u32, repeat: usize) -> Option<Vec<u32>> {
    if blank as usize >= classes || !log_probs.len().is_multiple_of(classes) || targets.iter().any(|&t| t as usize >= classes) {
        return None;
    }
    let t_len = (log_probs.len() / classes).checked_mul(repeat)?;
    let l = targets.len();
    let s = 2 * l + 1;
    let r = (1..l).filter(|&i| targets[i] == targets[i - 1]).count();
    if t_len < l + r || t_len == 0 {
        return None;
    }
    let lp = |t: usize, c: u32| log_probs[(t / repeat) * classes + c as usize];
    let label = |i: usize| if i.is_multiple_of(2) { blank } else { targets[i / 2] };
    let mut alphas = vec![f32::NEG_INFINITY; 2 * s];
    let mut back = vec![0u8; t_len * s];
    let mut start = if t_len > l + r { 0 } else { 1 };
    let mut end = if s == 1 { 1 } else { 2 };
    for i in start..end {
        alphas[i] = lp(0, label(i));
    }
    for t in 1..t_len {
        if t_len - t <= l + r {
            if start % 2 == 1 && start / 2 + 1 < l && targets[start / 2] != targets[start / 2 + 1] {
                start += 1;
            }
            start += 1;
        }
        if t <= l + r {
            if end % 2 == 0 && end < 2 * l && targets[end / 2 - 1] != targets[end / 2] {
                end += 1;
            }
            end += 1;
        }
        let (cur, prev) = ((t % 2) * s, ((t - 1) % 2) * s);
        for j in 0..s {
            alphas[cur + j] = f32::NEG_INFINITY;
        }
        let mut startloop = start;
        if start == 0 {
            alphas[cur] = alphas[prev] + lp(t, blank);
            back[t * s] = 0;
            startloop += 1;
        }
        for i in startloop..end.min(s) {
            let x0 = alphas[prev + i];
            let x1 = alphas[prev + i - 1];
            let mut x2 = f32::NEG_INFINITY;
            if i % 2 != 0 && i != 1 && targets[i / 2] != targets[i / 2 - 1] {
                x2 = alphas[prev + i - 2];
            }
            let (res, ptr) = if x2 > x1 && x2 > x0 {
                (x2, 2)
            } else if x1 > x0 && x1 > x2 {
                (x1, 1)
            } else {
                (x0, 0)
            };
            back[t * s + i] = ptr;
            alphas[cur + i] = res + lp(t, label(i));
        }
    }
    let last = ((t_len - 1) % 2) * s;
    let mut idx = if s == 1 || alphas[last + s - 1] > alphas[last + s - 2] {
        s - 1
    } else {
        s - 2
    };
    let mut path = vec![0u32; t_len];
    for t in (0..t_len).rev() {
        path[t] = label(idx);
        idx -= back[t * s + idx] as usize;
    }
    Some(path)
}

/// torchaudio's `merge_tokens`: the runs of one non-blank class, `(start, end)` frames (end
/// excluded).
pub fn merge_tokens(path: &[u32], blank: u32) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < path.len() {
        let mut j = i + 1;
        while j < path.len() && path[j] == path[i] {
            j += 1;
        }
        if path[i] != blank {
            out.push((i, j));
        }
        i = j;
    }
    out
}

/// The processor's `_place_word_boundaries`: frames for the start and end of every word, in
/// order (`start_1 < end_1 <= start_2 < ...`), each word at least `min_duration` frames, each
/// boundary within `window` frames of its anchor, maximizing the scores minus `penalty` per
/// frame away from the anchors. None when no placement fits.
pub fn place_word_boundaries(
    start_scores: &[f64],
    end_scores: &[f64],
    anchors: &[(f64, f64)],
    window: f64,
    penalty: f64,
    min_duration: usize,
) -> Option<Vec<(usize, usize)>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    const UNREACHABLE: f64 = -1e18;
    let np = start_scores.len() as i64;
    let mut prev_start = 0i64;
    let mut prev_values: Vec<f64> = Vec::new();
    let mut prev_best: Vec<f64> = Vec::new();
    let mut prev_best_index: Vec<i64> = Vec::new();
    let mut backpointers: Vec<Option<(i64, Vec<i64>)>> = Vec::new();
    for boundary in 0..2 * anchors.len() {
        let anchor = if boundary % 2 == 0 {
            anchors[boundary / 2].0
        } else {
            anchors[boundary / 2].1
        };
        let low = ((anchor - window).floor() as i64).max(0);
        let high = ((anchor + window).ceil() as i64).min(np - 1);
        if low > high {
            return None;
        }
        let src = if boundary % 2 == 0 { start_scores } else { end_scores };
        let scores: Vec<f64> = (low..=high)
            .map(|p| src[p as usize] - penalty * (p as f64 - anchor).abs())
            .collect();
        let values: Vec<f64> = if boundary == 0 {
            backpointers.push(None);
            scores
        } else {
            let gap = if boundary % 2 == 1 { min_duration as i64 } else { 0 };
            let prev_end = prev_start + prev_values.len() as i64 - 1;
            let mut idx = Vec::with_capacity(scores.len());
            let v = (low..=high)
                .zip(&scores)
                .map(|(p, &sc)| {
                    let latest = (p - gap).min(prev_end) - prev_start;
                    let reachable = latest >= 0;
                    let li = latest.max(0) as usize;
                    let best = if reachable { prev_best[li] } else { UNREACHABLE };
                    idx.push(if reachable { prev_best_index[li] } else { 0 });
                    if best > UNREACHABLE / 2.0 { sc + best } else { UNREACHABLE }
                })
                .collect();
            backpointers.push(Some((prev_start, idx)));
            v
        };
        if values.iter().copied().fold(f64::NEG_INFINITY, f64::max) < UNREACHABLE / 2.0 {
            return None;
        }
        prev_start = low;
        prev_best = Vec::with_capacity(values.len());
        prev_best_index = Vec::with_capacity(values.len());
        let (mut run, mut run_i) = (f64::NEG_INFINITY, 0i64);
        for (i, &v) in values.iter().enumerate() {
            run = run.max(v);
            prev_best.push(run);
            // Among equal running maxima, the latest position.
            if v >= run {
                run_i = run_i.max(i as i64);
            }
            prev_best_index.push(run_i);
        }
        prev_values = values;
    }
    let argmax = prev_values
        .iter()
        .enumerate()
        .fold(
            (0usize, f64::NEG_INFINITY),
            |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) },
        )
        .0;
    let mut position = prev_start + argmax as i64;
    let mut path = vec![position];
    let mut window_start = prev_start;
    for boundary in (1..2 * anchors.len()).rev() {
        let (start, index) = backpointers[boundary].as_ref()?;
        position = start + index[(position - window_start) as usize];
        window_start = *start;
        path.push(position);
    }
    path.reverse();
    Some(
        (0..anchors.len())
            .map(|w| (path[2 * w] as usize, path[2 * w + 1] as usize))
            .collect(),
    )
}

/// A word with its alignment labels.
type Word = (String, Vec<u32>);

/// Timed words (word, start, end in seconds) and what went wrong, if anything.
pub type Alignment = (Vec<(String, f64, f64)>, Option<String>);

impl<'a> Aligner<'a> {
    /// The heads of `files` and the alignment vocabulary in `tokenizer_dir`.
    pub fn load(files: &'a ModelFiles, tokenizer_dir: &Path, cfg: &CohereConfig) -> Result<Self> {
        let a = cfg.alignment.as_ref().context("the config has no alignment_head_config")?;
        let mut raw: serde_json::Value = serde_json::from_slice(&crate::fsx::read(&tokenizer_dir.join("tokenizer.json"))?)?;
        // The regular-expression steps run here (`alignment_normalize`); the rest stays.
        // (`get_mut`: indexing a value that is not an object panics.)
        if let Some(list) = raw
            .get_mut("normalizer")
            .and_then(|n| n.get_mut("normalizers"))
            .and_then(|l| l.as_array_mut())
        {
            list.retain(|n| {
                let ty = n["type"].as_str().unwrap_or_default();
                !(ty == "Strip" || (ty == "Replace" && n["pattern"].get("Regex").is_some()))
            });
        }
        let tok = crate::tokenizer::from_value(&raw).map_err(|e| anyhow::anyhow!("alignment tokenizer: {e}"))?;
        let blank = tok
            .token_to_id(&WORD_START.to_string())
            .context("the alignment tokenizer has no word-start marker")?;
        if blank as usize >= a.vocab_size {
            bail!("the alignment blank {blank} is past the head's {} classes", a.vocab_size);
        }
        let (d, h, k, mels) = (cfg.encoder.hidden_size, a.hidden_size, a.kernel_size, cfg.encoder.num_mel_bins);
        let sf = cfg.encoder.subsampling_factor;
        let hp = format!("aux_ctc.heads.{}.net.1.", a.word_timestamp_layer);
        let bp = "aux_ctc.boundary_head.";
        let mut blocks = Vec::new();
        for (i, &dil) in a.word_boundary_dilations.iter().enumerate() {
            let p = format!("{bp}blocks.{i}.");
            blocks.push(Block {
                norm_w: vector(files, &format!("{p}norm.weight"), h)?,
                norm_b: vector(files, &format!("{p}norm.bias"), h)?,
                conv: mat(files, &format!("{p}conv.weight"), h, h * k)?,
                conv_b: vector(files, &format!("{p}conv.bias"), h)?,
                dilation: dil,
                pw: mat(files, &format!("{p}pw.weight"), h, h)?,
                pw_b: vector(files, &format!("{p}pw.bias"), h)?,
            });
        }
        let f = &cfg.features;
        Ok(Self {
            tok,
            blank,
            classes: a.vocab_size,
            ctc_layer: a.word_timestamp_layer,
            boundary_layer: a.word_boundary_layer,
            enc_d: d,
            mels,
            sub_factor: sf,
            h,
            k,
            ctc: mat(files, &format!("{hp}weight"), a.vocab_size, d)?,
            ctc_b: vector(files, &format!("{hp}bias"), a.vocab_size)?,
            enc_proj: mat(files, &format!("{bp}enc_proj.weight"), h, d)?,
            enc_proj_b: vector(files, &format!("{bp}enc_proj.bias"), h)?,
            sub: vector(files, &format!("{bp}sub"), sf * h)?,
            mel_proj: mat(files, &format!("{bp}mel_proj.weight"), h, mels * 5)?,
            mel_proj_b: vector(files, &format!("{bp}mel_proj.bias"), h)?,
            blocks,
            out: mat(files, &format!("{bp}out.weight"), 2, h)?,
            out_b: vector(files, &format!("{bp}out.bias"), 2)?,
            hop_secs: f.hop_length as f64 / f.sampling_rate as f64,
            window: f.word_boundary_window_frames as f64,
            penalty: f.word_boundary_penalty,
            min_duration: f.word_boundary_min_duration_frames,
        })
    }

    /// The words of `text` to time with their labels (none for punctuation alone).
    fn words(&self, main: &Tokenizer, text: &str, no_space: bool) -> Result<Vec<Word>> {
        let words: Vec<String> = if no_space {
            let ids = main.encode(text, false).map_err(|e| anyhow::anyhow!("encode: {e}"))?;
            ids.get_ids()
                .iter()
                .map(|&id| main.decode(&[id], false).unwrap_or_default())
                .collect()
        } else {
            // Split at the word-start marker of the normalized text, each piece decoded alone.
            let normalized = main.normalize_str(text);
            let mut pieces: Vec<String> = Vec::new();
            for c in normalized.chars() {
                if c == WORD_START || pieces.is_empty() {
                    pieces.push(String::new());
                }
                pieces.last_mut().unwrap().push(c);
            }
            pieces
                .into_iter()
                .map(|p| {
                    let s = p.replace(WORD_START, " ");
                    s.strip_prefix(' ').map(str::to_string).unwrap_or(s)
                })
                .collect()
        };
        let mut out = Vec::with_capacity(words.len());
        for w in words {
            let norm = alignment_normalize(&casefold(&intl::unicode::nfkc(w.chars()).collect::<String>()));
            let labels: Vec<u32> = if norm.is_empty() {
                Vec::new()
            } else {
                self.tok
                    .encode(norm.as_str(), false)
                    .map_err(|e| anyhow::anyhow!("alignment tokenizer: {e}"))?
                    .get_ids()
                    .iter()
                    .copied()
                    .filter(|&l| l != self.blank)
                    .collect()
            };
            out.push((w, labels));
        }
        Ok(out)
    }

    /// `[frames, h]` columns of a convolution of width `k` (dilation `dil`, "same" padding) over
    /// `x` (`[frames, ch]`), input channel-major then tap, as the weights are laid out.
    fn unfold(x: &[f32], ch: usize, k: usize, dil: usize, cols: &mut [f32]) {
        let frames = x.len() / ch;
        debug_assert_eq!(cols.len(), frames * ch * k);
        for_chunks(cols, ch * k, frames > 1, |t, r| {
            // Both projections in the released head have five taps. Write
            // consecutive outputs while walking the five input rows.
            if k == 5 && dil <= t / 2 && dil <= (frames - 1 - t) / 2 {
                let row = |j| &x[j * ch..(j + 1) * ch];
                let (a, b, c, d, e) = (row(t - 2 * dil), row(t - dil), row(t), row(t + dil), row(t + 2 * dil));
                for (i, tap) in r.as_chunks_mut::<5>().0.iter_mut().enumerate() {
                    *tap = [a[i], b[i], c[i], d[i], e[i]];
                }
                return;
            }
            for j in 0..k {
                let src = if j < k / 2 {
                    t.checked_sub((k / 2 - j).saturating_mul(dil))
                } else {
                    t.checked_add((j - k / 2).saturating_mul(dil))
                };
                if let Some(f) = src.filter(|&i| i < frames) {
                    for (i, &v) in x[f * ch..(f + 1) * ch].iter().enumerate() {
                        r[i * k + j] = v;
                    }
                } else {
                    // Reusing the columns can leave an earlier layer's values here.
                    r[j..].iter_mut().step_by(k).for_each(|v| *v = 0.);
                }
            }
        });
    }

    /// The word boundary head's `(start, end)` logits per valid spectrogram frame.
    fn boundary_logits(&self, hidden: &[f32], n: usize, feats: &Features) -> Vec<f32> {
        let (h, sf, frames) = (self.h, self.sub_factor, feats.valid);
        let mut p = vec![0f32; n * h];
        linear(&self.enc_proj, h, self.enc_d, &hidden[..n * self.enc_d], n, &mut p);
        // Per spectrogram frame: its encoder position's projection plus the subframe's embedding.
        let mut x = vec![0f32; frames * h];
        for_chunks(&mut x, h, frames > 1, |f, r| {
            let (pos, j) = (f / sf, f % sf);
            if pos < n {
                for ((v, &a), (&b, &s)) in r.iter_mut().zip(&p[pos * h..]).zip(self.enc_proj_b.iter().zip(&self.sub[j * h..])) {
                    *v = a + b + s;
                }
            }
        });
        let mel_width = self.mels * 5;
        let width = h * self.k;
        let mut cols = vec![0f32; frames * width.max(mel_width)];
        let mel = &mut cols[..frames * mel_width];
        Self::unfold(&feats.data[..frames * self.mels], self.mels, 5, 1, mel);
        let mut z = vec![0f32; frames * h];
        linear(&self.mel_proj, h, mel_width, mel, frames, &mut z);
        for_chunks(&mut x, h, frames > 1, |f, r| {
            for ((v, &a), &b) in r.iter_mut().zip(&z[f * h..(f + 1) * h]).zip(&self.mel_proj_b) {
                *v += a + b;
            }
        });
        let mut y = vec![0f32; frames * h];
        let cols = &mut cols[..frames * width];
        for b in &self.blocks {
            // Group norm (one group) over every channel and frame.
            let cnt = (frames * h) as f64;
            let mean = x.iter().map(|&v| v as f64).sum::<f64>() / cnt;
            let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / cnt;
            let (mean, inv) = (mean as f32, 1.0 / (var as f32 + GROUP_NORM_EPS).sqrt());
            for_chunks(&mut z, h, frames > 1, |f, r| {
                for (((v, &a), &w), &bb) in r.iter_mut().zip(&x[f * h..]).zip(&b.norm_w).zip(&b.norm_b) {
                    *v = (a - mean) * inv * w + bb;
                }
            });
            Self::unfold(&z, h, self.k, b.dilation, cols);
            linear(&b.conv, h, width, cols, frames, &mut y);
            for_chunks(&mut y, h, frames > 1, |_, r| {
                for (v, &bb) in r.iter_mut().zip(&b.conv_b) {
                    *v = crate::bert::gelu_erf(*v + bb);
                }
            });
            linear(&b.pw, h, h, &y, frames, &mut z);
            for_chunks(&mut x, h, frames > 1, |f, r| {
                for ((v, &a), &bb) in r.iter_mut().zip(&z[f * h..(f + 1) * h]).zip(&b.pw_b) {
                    *v += a + bb;
                }
            });
        }
        let mut out = vec![0f32; frames * 2];
        linear(&self.out, 2, h, &x, frames, &mut out);
        for r in out.chunks_mut(2) {
            r[0] += self.out_b[0];
            r[1] += self.out_b[1];
        }
        out
    }

    /// Times the words of `text` (the transcript of the encoded chunk): (word, start, end) in
    /// seconds from the chunk's start, and what went wrong (None when nothing did).
    pub fn align(&self, main: &Tokenizer, text: &str, no_space: bool, enc: &Encoded, feats: &Features) -> Result<Alignment> {
        let tap = |l: usize| {
            enc.taps
                .iter()
                .find(|(i, _)| *i == l)
                .map(|(_, v)| v.as_slice())
                .with_context(|| format!("encoder block {l} was not kept"))
        };
        let words = self.words(main, text, no_space)?;
        let mut labels: Vec<u32> = words.iter().flat_map(|w| w.1.iter().copied()).collect();
        if labels.is_empty() {
            return Ok((Vec::new(), None));
        }
        let repeats = labels.windows(2).filter(|p| p[0] == p[1]).count();
        let n = feats.valid.div_ceil(self.sub_factor).min(enc.n);
        let Some(split) = [1usize, 2].into_iter().find(|&p| n * p >= labels.len() + repeats) else {
            return Ok((
                Vec::new(),
                Some(format!(
                    "{n} frames are too few for {} CTC labels with {repeats} adjacent repeats, even with each frame split in two.",
                    labels.len()
                )),
            ));
        };
        if labels.iter().any(|&label| label as usize >= self.classes) {
            bail!(
                "alignment tokenizer returned a label beyond the CTC head's {} classes",
                self.classes
            );
        }
        let mut blank = self.blank;
        let (lp, classes) = ctc_scores(
            &self.ctc,
            &self.ctc_b,
            &tap(self.ctc_layer)?[..n * self.enc_d],
            self.enc_d,
            &mut labels,
            &mut blank,
            crate::gpu::exact(),
        );
        let path = forced_align_repeated(&lp, classes, &labels, blank, split).context("forced alignment failed")?;
        let step = self.sub_factor / split;
        let spans: Vec<(usize, usize)> = merge_tokens(&path, blank).into_iter().map(|(a, b)| (a * step, b * step)).collect();
        let mut it = spans.into_iter();
        let mut word_spans: Vec<(String, usize, usize)> = Vec::new();
        for (w, l) in &words {
            let s: Vec<(usize, usize)> = it.by_ref().take(l.len()).collect();
            if let (Some(a), Some(b)) = (s.first(), s.last()) {
                word_spans.push((w.clone(), a.0, b.1));
            }
        }
        let length = feats.valid;
        let ctc_timed: Vec<(String, f64, f64)> = word_spans
            .iter()
            .map(|(w, a, b)| (w.clone(), *a as f64 * self.hop_secs, (*b).min(length) as f64 * self.hop_secs))
            .collect();
        let logits = self.boundary_logits(tap(self.boundary_layer)?, n, feats);
        let logsig = |x: f32| -> f64 {
            let x = x as f64;
            if x >= 0.0 { -(-x).exp().ln_1p() } else { x - x.exp().ln_1p() }
        };
        let mut starts: Vec<f64> = (0..length).map(|f| logsig(logits[2 * f])).collect();
        let mut ends: Vec<f64> = (0..length).map(|f| logsig(logits[2 * f + 1])).collect();
        if let (Some(&s), Some(&e)) = (starts.last(), ends.last()) {
            starts.push(s);
            ends.push(e);
        }
        let anchors: Vec<(f64, f64)> = word_spans.iter().map(|(_, a, b)| (*a as f64, *b as f64)).collect();
        match place_word_boundaries(&starts, &ends, &anchors, self.window, self.penalty, self.min_duration) {
            Some(b) => Ok((
                word_spans
                    .into_iter()
                    .zip(b)
                    .map(|((w, _, _), (s, e))| (w, s as f64 * self.hop_secs, e as f64 * self.hop_secs))
                    .collect(),
                None,
            )),
            None => Ok((
                ctc_timed,
                Some(format!(
                    "Infeasible word boundary placement: {} words in {length} spectrogram frames with \
                     `word_boundary_min_duration_frames={}` and `word_boundary_window_frames={}`; the words keep the \
                     word timestamp head's times.",
                    anchors.len(),
                    self.min_duration,
                    self.window
                )),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reused_columns_have_zero_padding_at_each_dilation() {
        let ch = 7;
        for frames in [1, 3, 9, 127] {
            let x: Vec<f32> = (1..=frames * ch).map(|v| v as f32).collect();
            for k in [1, 3, 5] {
                let mut cols = vec![f32::NAN; frames * ch * k];
                for dil in [1, 2, 4, 8] {
                    Aligner::unfold(&x, ch, k, dil, &mut cols);
                    for (i, &v) in cols.iter().enumerate() {
                        let f = (i / (k * ch)) as isize + ((i % k) as isize - (k / 2) as isize) * dil as isize;
                        let expected = if (0..frames as isize).contains(&f) {
                            x[f as usize * ch + (i / k) % ch]
                        } else {
                            0.
                        };
                        assert_eq!(v, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn ctc_compact_repeated_labels_and_split_frames() {
        // Nonzero blank, unordered targets and an unused class with large logits.
        let mut w = [0u16; 64 * 32];
        let mut b = [0.0f32; 64];
        b[41] = 8.;
        b[52] = 1.;
        for (i, id) in [52, 9, 31].into_iter().enumerate() {
            w[id * 32 + i] = (3.0f32.to_bits() >> 16) as u16;
        }
        let weight = Lin::bf16(&w);
        let mut hidden = vec![0.0; 32 * 5];
        for (t, i) in [0, 2, 0, 2, 1].into_iter().enumerate() {
            hidden[t * 32 + i] = 1.;
        }
        let run = |exact| {
            let mut labels = [31, 31, 9];
            let mut blank = 52;
            let (lp, classes) = ctc_scores(&weight, &b, &hidden, 32, &mut labels, &mut blank, exact);
            let align = |scores: &[f32], repeat| {
                let path = forced_align_repeated(scores, classes, &labels, blank, repeat).unwrap();
                merge_tokens(&path, blank)
            };
            let ordinary = align(&lp, 1);
            let split = align(&lp, 2);
            let twice: Vec<_> = lp.chunks_exact(classes).flat_map(|r| r.iter().chain(r).copied()).collect();
            assert_eq!(split, align(&twice, 1));
            (classes, (ordinary, split))
        };
        let (classes, expected) = run(true);
        assert_eq!(classes, 64);
        assert_eq!(expected.0, [(1, 2), (3, 4), (4, 5)]);
        let (classes, actual) = run(false);
        assert_eq!(classes, 3);
        assert_eq!(actual, expected);
    }

    #[test]
    fn ctc_rejects_malformed_classes() {
        assert_eq!(forced_align(&[], 0, &[], 0), None);
        assert_eq!(forced_align(&[0.0; 7], 2, &[1], 0), None);
        assert_eq!(forced_align(&[0.0; 8], 2, &[2], 0), None);
        assert_eq!(forced_align(&[0.0; 8], 2, &[1], 2), None);
    }
}
