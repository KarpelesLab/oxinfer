//! The ASR heads (`gigaam/decoder.py`) and their greedy decodings (`gigaam/decoding.py`).
//!
//! - CTC: a pointwise convolution to `vocabulary + 1` classes (the blank last), `log_softmax`;
//!   greedy decoding keeps each frame's best class that is not the blank and not the previous
//!   frame's.
//! - RNN-T: the prediction network (an embedding, the blank's row zero, and an LSTM) and the joint
//!   (`relu(enc(f) + pred(g))` then a linear layer); greedy decoding emits the best class of the
//!   current frame while it is not the blank, at most `max_symbols_per_step` per frame, the
//!   prediction network fed each emitted label (zeros and a zero state before the first).
//!
//! Both decodings can carry a state across calls ([`DecodeState`], for streaming): the last
//! label, and for RNN-T the LSTM state and its output.

use super::Encoded;
use super::weights::{Dense, Weights, argmax, log_softmax_inplace, sigmoid};
use anyhow::{Context, Result, bail};
use serde_json::Value;

/// Tokens emitted by a decoding, each with the encoder frame it was emitted at.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Decoded {
    pub tokens: Vec<u32>,
    /// Encoder frames (0-based, offset by the frames of earlier calls on the same state).
    pub frames: Vec<usize>,
}

/// A CTC head.
pub struct CtcHead {
    pub proj: Dense,
}

impl CtcHead {
    /// `{p}decoder_layers.0` of a `CTCHead(feat_in, num_classes)` section.
    pub fn load(w: &Weights, p: &str, section: &Value) -> Result<Self> {
        let feat_in = uint(section, "feat_in")?;
        let classes = uint(section, "num_classes")?;
        Ok(Self {
            proj: w.dense(&format!("{p}decoder_layers.0"), classes, feat_in)?,
        })
    }

    pub fn classes(&self) -> usize {
        self.proj.n_out
    }

    /// The logits `[frames, classes]` of encoder output `enc` (before `log_softmax`).
    pub fn logits(&self, enc: &Encoded) -> Vec<f32> {
        self.proj.forward(&enc.data[..enc.frames * enc.dim], enc.frames)
    }

    /// `log_softmax` of the logits, `[frames, classes]`.
    pub fn log_probs(&self, enc: &Encoded) -> Vec<f32> {
        let mut l = self.logits(enc);
        for r in l.chunks_mut(self.classes()) {
            log_softmax_inplace(r);
        }
        l
    }

    /// Greedy decoding (`CTCGreedyDecoding.decode`).
    pub fn decode(&self, enc: &Encoded, state: Option<&mut CtcState>) -> Decoded {
        let c = self.classes();
        let labels: Vec<u32> = self.logits(enc).chunks(c).map(|r| argmax(r) as u32).collect();
        ctc_collapse(&labels, (c - 1) as u32, state)
    }
}

/// The CTC decoding's state across calls.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct CtcState {
    /// The last frame's label (None before the first frame).
    pub previous: Option<u32>,
    /// Frames decoded so far.
    pub frame_offset: usize,
}

/// CTC's greedy collapse of per-frame `labels` (`decode_labels`).
pub fn ctc_collapse(labels: &[u32], blank: u32, state: Option<&mut CtcState>) -> Decoded {
    let mut out = Decoded::default();
    let (mut prev, offset) = match &state {
        Some(s) => (s.previous.unwrap_or(blank), s.frame_offset),
        None => (blank, 0),
    };
    for (t, &l) in labels.iter().enumerate() {
        if l != blank && l != prev {
            out.tokens.push(l);
            out.frames.push(t + offset);
        }
        prev = l;
    }
    if let Some(s) = state {
        if let Some(&last) = labels.last() {
            s.previous = Some(last);
        }
        s.frame_offset += labels.len();
    }
    out
}

/// The prediction network's LSTM, one or more layers (PyTorch's gate order: i, f, g, o).
struct Lstm {
    /// Per layer: `[4 h, in]`, `[4 h, h]` and the summed biases.
    layers: Vec<(Dense, Dense)>,
    hidden: usize,
}

/// An LSTM state: `h` and `c` of each layer, concatenated.
#[derive(Clone, Debug, PartialEq)]
pub struct LstmState {
    pub h: Vec<f32>,
    pub c: Vec<f32>,
}

impl Lstm {
    fn zero_state(&self) -> LstmState {
        let n = self.layers.len() * self.hidden;
        LstmState {
            h: vec![0.0; n],
            c: vec![0.0; n],
        }
    }

    /// One step from `x`: the last layer's output and the new state.
    fn step(&self, x: &[f32], s: &LstmState) -> (Vec<f32>, LstmState) {
        let h = self.hidden;
        let mut next = s.clone();
        let mut input = x.to_vec();
        for (l, (ih, hh)) in self.layers.iter().enumerate() {
            let mut g = ih.forward(&input, 1);
            let r = hh.forward(&s.h[l * h..(l + 1) * h], 1);
            for (a, b) in g.iter_mut().zip(&r) {
                *a += b;
            }
            for j in 0..h {
                let (i, f, gg, o) = (sigmoid(g[j]), sigmoid(g[h + j]), g[2 * h + j].tanh(), sigmoid(g[3 * h + j]));
                let c = f * s.c[l * h + j] + i * gg;
                next.c[l * h + j] = c;
                next.h[l * h + j] = o * c.tanh();
            }
            input = next.h[l * h..(l + 1) * h].to_vec();
        }
        (input, next)
    }
}

/// An RNN-T head (`RNNTHead`: `decoder` and `joint`).
pub struct RnntHead {
    /// `[classes, pred_hidden]`, the blank's row zero.
    embed: Vec<f32>,
    lstm: Lstm,
    pub pred_hidden: usize,
    /// `joint.enc`, `joint.pred`, `joint.joint_net.1`.
    enc: Dense,
    pred: Dense,
    out: Dense,
    classes: usize,
}

impl RnntHead {
    /// The head under `p` (`head.`) of a `RNNTHead(decoder, joint)` section.
    pub fn load(w: &Weights, p: &str, section: &Value) -> Result<Self> {
        let dec = section.get("decoder").context("RNNTHead: no decoder section")?;
        let joint = section.get("joint").context("RNNTHead: no joint section")?;
        let (ph, layers, classes) = (uint(dec, "pred_hidden")?, uint(dec, "pred_rnn_layers")?, uint(dec, "num_classes")?);
        let (eh, jh) = (uint(joint, "enc_hidden")?, uint(joint, "joint_hidden")?);
        if uint(joint, "num_classes")? != classes || uint(joint, "pred_hidden")? != ph {
            bail!("RNNTHead: the decoder and joint sizes differ");
        }
        let mut lstm = Vec::with_capacity(layers);
        for l in 0..layers {
            let n_in = ph;
            let lp = format!("{p}decoder.lstm.");
            let wih = w.f32_shaped(&format!("{lp}weight_ih_l{l}"), &[4 * ph, n_in])?;
            let whh = w.f32_shaped(&format!("{lp}weight_hh_l{l}"), &[4 * ph, ph])?;
            let bih = w.f32_n(&format!("{lp}bias_ih_l{l}"), 4 * ph)?;
            let bhh = w.f32_n(&format!("{lp}bias_hh_l{l}"), 4 * ph)?;
            lstm.push((Dense::new(&wih, Some(bih), 4 * ph, n_in)?, Dense::new(&whh, Some(bhh), 4 * ph, ph)?));
        }
        let mut embed = w.f32_shaped(&format!("{p}decoder.embed.weight"), &[classes, ph])?;
        // padding_idx = blank: its row is zero (as nn.Embedding keeps it).
        embed[(classes - 1) * ph..].fill(0.0);
        Ok(Self {
            embed,
            lstm: Lstm { layers: lstm, hidden: ph },
            pred_hidden: ph,
            enc: w.dense(&format!("{p}joint.enc"), jh, eh)?,
            pred: w.dense(&format!("{p}joint.pred"), jh, ph)?,
            out: w.dense(&format!("{p}joint.joint_net.1"), classes, jh)?,
            classes,
        })
    }

    pub fn classes(&self) -> usize {
        self.classes
    }

    pub fn blank(&self) -> u32 {
        (self.classes - 1) as u32
    }

    /// The prediction network's output and state after `label` (None: the start, zeros in).
    pub fn predict(&self, label: Option<u32>, state: Option<&LstmState>) -> (Vec<f32>, LstmState) {
        let ph = self.pred_hidden;
        let zero = self.lstm.zero_state();
        let s = state.unwrap_or(&zero);
        match label {
            Some(l) => self.lstm.step(&self.embed[l as usize * ph..(l as usize + 1) * ph], s),
            None => self.lstm.step(&vec![0.0; ph], s),
        }
    }

    /// The encoder side of the joint, `[frames, joint_hidden]` (computed once per call).
    pub fn project_encoder(&self, enc: &Encoded) -> Vec<f32> {
        self.enc.forward(&enc.data[..enc.frames * enc.dim], enc.frames)
    }

    /// The joint's log-probabilities for one projected encoder frame and prediction output.
    pub fn joint(&self, enc_proj: &[f32], g: &[f32]) -> Vec<f32> {
        let mut l = self.joint_logits(enc_proj, &self.pred.forward(g, 1));
        log_softmax_inplace(&mut l);
        l
    }

    /// The joint's logits from a projected frame and a projected prediction output.
    fn joint_logits(&self, enc_proj: &[f32], pred_proj: &[f32]) -> Vec<f32> {
        let h: Vec<f32> = enc_proj.iter().zip(pred_proj).map(|(a, b)| (a + b).max(0.0)).collect();
        self.out.forward(&h, 1)
    }

    /// Greedy decoding (`RNNTGreedyDecoding.decode`) of `enc` with at most `max_symbols`
    /// labels per frame.
    pub fn decode(&self, enc: &Encoded, max_symbols: usize, state: Option<&mut RnntState>) -> Decoded {
        let mut own = RnntState::default();
        let st = match state {
            Some(s) => s,
            None => &mut own,
        };
        let mut out = Decoded::default();
        let blank = self.blank();
        let jh = self.enc.n_out;
        let proj = self.project_encoder(enc);
        let (mut t, mut repeats) = (0usize, 0usize);
        while t < enc.frames && max_symbols > 0 {
            if st.prediction.is_none() {
                let (g, hid) = self.predict(st.last, st.hidden.as_ref());
                st.prediction = Some((self.pred.forward(&g, 1), hid));
            }
            let (pp, _) = st.prediction.as_ref().unwrap();
            let k = argmax(&self.joint_logits(&proj[t * jh..(t + 1) * jh], pp)) as u32;
            if k == blank {
                t += 1;
                repeats = 0;
                continue;
            }
            out.tokens.push(k);
            out.frames.push(t + st.frame_offset);
            let (_, hid) = st.prediction.take().unwrap();
            st.last = Some(k);
            st.hidden = Some(hid);
            repeats += 1;
            if repeats >= max_symbols {
                t += 1;
                repeats = 0;
            }
        }
        st.frame_offset += enc.frames;
        out
    }
}

/// The RNN-T decoding's state across calls.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct RnntState {
    /// The last emitted label (None before the first).
    pub last: Option<u32>,
    /// The LSTM state after the last emitted label.
    pub hidden: Option<LstmState>,
    /// The prediction for `last` (`joint.pred` of the LSTM's output) and the LSTM state it
    /// leads to, once computed.
    pub prediction: Option<(Vec<f32>, LstmState)>,
    /// Frames decoded so far.
    pub frame_offset: usize,
}

/// A head of either kind.
pub enum Head {
    Ctc(Box<CtcHead>),
    Rnnt(Box<RnntHead>),
}

/// The state of a decoding across calls ([`Head::new_state`]).
#[derive(Clone, Debug)]
pub enum DecodeState {
    Ctc(CtcState),
    Rnnt(RnntState),
}

impl Head {
    /// The head under `p` from its configuration section (`_target_` ending in `CTCHead` or
    /// `RNNTHead`).
    pub fn load(w: &Weights, p: &str, section: &Value) -> Result<Self> {
        let target = section.get("_target_").and_then(Value::as_str).unwrap_or("");
        if target.ends_with("CTCHead") {
            Ok(Self::Ctc(Box::new(CtcHead::load(w, p, section)?)))
        } else if target.ends_with("RNNTHead") {
            Ok(Self::Rnnt(Box::new(RnntHead::load(w, p, section)?)))
        } else {
            bail!("head {target}: not a CTC or RNN-T head")
        }
    }

    /// Number of classes (the vocabulary and the blank).
    pub fn classes(&self) -> usize {
        match self {
            Self::Ctc(h) => h.classes(),
            Self::Rnnt(h) => h.classes(),
        }
    }

    pub fn is_ctc(&self) -> bool {
        matches!(self, Self::Ctc(_))
    }

    pub fn new_state(&self) -> DecodeState {
        match self {
            Self::Ctc(_) => DecodeState::Ctc(CtcState::default()),
            Self::Rnnt(_) => DecodeState::Rnnt(RnntState::default()),
        }
    }

    /// Greedy decoding; `max_symbols` applies to RNN-T. A state of the other kind is ignored.
    pub fn decode(&self, enc: &Encoded, max_symbols: usize, state: Option<&mut DecodeState>) -> Decoded {
        match (self, state) {
            (Self::Ctc(h), Some(DecodeState::Ctc(s))) => h.decode(enc, Some(s)),
            (Self::Ctc(h), _) => h.decode(enc, None),
            (Self::Rnnt(h), Some(DecodeState::Rnnt(s))) => h.decode(enc, max_symbols, Some(s)),
            (Self::Rnnt(h), _) => h.decode(enc, max_symbols, None),
        }
    }
}

/// The emotion classifier's head (`GigaAMEmo`: the encoder output averaged over time, then
/// the configuration's `head`).
pub struct EmoHead {
    layers: Vec<Dense>,
    pub labels: Vec<String>,
}

impl EmoHead {
    /// `head.` of a `ClassificationHead`-like section: linear layers `head.<i>` (or
    /// `head.linear*`) in order, ReLU between them.
    pub fn load(w: &Weights, labels: Vec<String>) -> Result<Self> {
        // The head's linear layers, in the order of their module names.
        let mut names: Vec<String> = w
            .names()
            .filter_map(|n| n.strip_prefix("head.").and_then(|r| r.strip_suffix(".weight")).map(str::to_string))
            .collect();
        names.sort_by_key(|n| n.split('.').filter_map(|p| p.parse::<usize>().ok()).collect::<Vec<_>>());
        // A single `torch.nn.Linear` (the released `emo`): `head.weight`.
        let names: Vec<String> = if w.has("head.weight") {
            vec!["head".to_string()]
        } else {
            names.into_iter().map(|n| format!("head.{n}")).collect()
        };
        if names.is_empty() {
            bail!("emotion head: no head.* weights");
        }
        let mut layers = Vec::new();
        for n in names {
            let s = w.shape(&format!("{n}.weight"))?;
            if s.len() != 2 {
                bail!("emotion head: {n}.weight has shape {s:?}");
            }
            layers.push(w.dense(&n, s[0], s[1])?);
        }
        let classes = layers.last().unwrap().n_out;
        if classes != labels.len() {
            bail!("emotion head: {classes} classes for {} labels", labels.len());
        }
        Ok(Self { layers, labels })
    }

    /// The probabilities of the labels for one encoded recording.
    pub fn probs(&self, enc: &Encoded) -> Vec<f32> {
        let d = enc.dim;
        let mut x = vec![0f32; d];
        for r in enc.data[..enc.frames * d].chunks(d) {
            for (a, b) in x.iter_mut().zip(r) {
                *a += b;
            }
        }
        for v in &mut x {
            *v /= enc.frames.max(1) as f32;
        }
        let n = self.layers.len();
        for (i, l) in self.layers.iter().enumerate() {
            x = l.forward(&x, 1);
            if i + 1 < n {
                for v in &mut x {
                    *v = v.max(0.0);
                }
            }
        }
        log_softmax_inplace(&mut x);
        x.iter().map(|v| v.exp()).collect()
    }
}

/// An unsigned integer of a configuration section.
pub(crate) fn uint(v: &Value, key: &str) -> Result<usize> {
    v.get(key)
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .with_context(|| format!("configuration: no integer {key}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_collapses_repeats_and_blanks() {
        let d = ctc_collapse(&[3, 3, 0, 3, 1, 3, 3, 2], 3, None);
        assert_eq!(d.tokens, vec![0, 1, 2]);
        assert_eq!(d.frames, vec![2, 4, 7]);
        // Across calls the previous label carries over.
        let mut s = CtcState::default();
        let a = ctc_collapse(&[3, 1, 1], 3, Some(&mut s));
        let b = ctc_collapse(&[1, 2], 3, Some(&mut s));
        assert_eq!((a.tokens, b.tokens, b.frames), (vec![1], vec![2], vec![4]));
    }
}
