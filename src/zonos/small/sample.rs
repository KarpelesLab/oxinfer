//! Sample soft-capped head outputs. One draw for each audio column and
//! one for text per row, even if a column is masked or forced.
use super::prompt::{END, Row, TEXT_PAD};
use crate::torch_rng::TorchGenerator;
use anyhow::{Result, ensure};

const EOA: u32 = 4096;
pub(super) struct Sampler {
    temperature: f32,
    k: usize,
    p: f32,
    rng: TorchGenerator,
    candidates: Vec<(u32, f32)>,
}
impl Sampler {
    pub fn new(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> Result<Self> {
        ensure!(temperature.is_finite() && temperature >= 0., "temperature must be nonnegative");
        ensure!((0.0..=1.).contains(&top_p), "top_p must be between 0 and 1");
        Ok(Self {
            temperature,
            k: if top_k == 0 { 128 } else { top_k.min(128) },
            p: top_p,
            rng: TorchGenerator::new(seed),
            candidates: Vec::new(),
        })
    }

    fn sample(&mut self, logits: &[f32], valid: impl Fn(u32) -> bool) -> Result<u32> {
        let draw = self.rng.uniform();
        let v = &mut self.candidates;
        v.clear();
        for (i, &x) in logits.iter().enumerate() {
            if valid(i as u32) {
                v.push((i as u32, x));
            }
        }
        ensure!(!v.is_empty() && v.iter().all(|(_, x)| x.is_finite()), "invalid ZONOS3 logits");
        let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if self.temperature == 0. || self.k == 1 || self.p == 0. {
            return Ok(v.iter().min_by(|a, b| cmp(a, b)).unwrap().0);
        }
        if v.len() > self.k {
            v.select_nth_unstable_by(self.k, cmp);
            v.truncate(self.k);
        }
        v.sort_unstable_by(cmp);
        let top = v[0].1;
        let mut total = 0.;
        for (_, p) in v.iter_mut() {
            *p = ((*p - top) / self.temperature.max(1e-8)).exp();
            total += *p;
        }
        let mut sum = 0.;
        for (i, &(_, p)) in v.iter().enumerate() {
            sum += p;
            if sum > self.p * total {
                v.truncate(i + 1);
                break;
            }
        }
        let mut x = draw * sum;
        for &(id, p) in v.iter() {
            if x < p {
                return Ok(id);
            }
            x -= p;
        }
        Ok(v.last().unwrap().0)
    }

    pub fn text(&mut self, logits: &[f32], transcript: bool) -> Result<u32> {
        for _ in 0..10 {
            self.rng.uniform();
        }
        self.sample(logits, |i| {
            matches!(i, 6..=40963 | END) || (transcript && matches!(i, 40975..=40990 | 40996..=41021))
        })
    }

    pub fn audio(&mut self, logits: &mut [f32], history: &[Row], index: usize, limit: usize, penalty: f32) -> Result<Row> {
        ensure!(logits.len() == 10 * 4098, "expected ten codebooks of 4098 logits");
        let mut row = [TEXT_PAD; 11];
        for (c, l) in logits.as_chunks_mut::<4098>().0.iter_mut().enumerate() {
            if c < 6 && penalty != 1. {
                let mut seen = [false; 4096];
                for r in history.iter().rev().take(96) {
                    let i = r[c] as usize;
                    if i < seen.len() && !seen[i] {
                        seen[i] = true;
                        l[i] = if l[i] > 0. { l[i] / penalty } else { l[i] * penalty };
                    }
                }
            }
            row[c] = self.sample(l, |i| i < EOA || (i == EOA && index > c))?;
        }
        if index == limit {
            row[0] = EOA;
        }
        self.rng.uniform();
        Ok(row)
    }
}

/// Codebook c lags codebook zero by c rows. The first row containing
/// any end marker fixes the duration, then nine more columns must drain.
pub(super) fn end_frame(row: &Row, index: usize) -> Option<usize> {
    row[..10].iter().rposition(|&v| v == EOA).map(|i| index.saturating_sub(i))
}

pub(super) fn frames(rows: &[Row], n: usize, out: &mut Vec<u32>) {
    for i in 0..n {
        for c in 0..10 {
            out.push(rows[i + c][c].min(EOA - 1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stop_uses_highest_ended_column_and_flushes_delays() {
        let mut rows: Vec<Row> = (0..14).map(|i| std::array::from_fn(|c| (i * 100 + c) as u32)).collect();
        rows[7][1] = EOA;
        rows[7][3] = EOA;
        assert_eq!(end_frame(&rows[7], 7), Some(4));
        let mut codes = Vec::new();
        frames(&rows, 4, &mut codes);
        assert_eq!(codes.len(), 40);
        assert_eq!(&codes[30..], &[300, 401, 502, 603, 704, 805, 906, 1007, 1108, 1209]);
    }
    #[test]
    fn greedy_suppresses_early_end_padding_and_penalizes_once() -> Result<()> {
        let mut s = Sampler::new(0., 0, 1., 1)?;
        let mut l = vec![0.; 4098 * 10];
        for c in l.as_chunks_mut::<4098>().0 {
            c[4097] = 30.;
            c[4096] = 20.;
            c[7] = 10.;
            c[2] = 4.;
        }
        let first = s.audio(&mut l, &[], 0, 10, 2.)?;
        assert_eq!(first[..10], [7; 10]);
        let second = s.audio(&mut l, &[first, first], 2, 10, 2.)?;
        assert_eq!(second[..10], [EOA, EOA, 7, 7, 7, 7, 7, 7, 7, 7]);
        assert_eq!(l[7], 5.);
        assert_eq!(l[4098 * 6 + 7], 10.);
        Ok(())
    }
    #[test]
    fn only_transcriptions_may_sample_speaker_tags() -> Result<()> {
        let mut s = Sampler::new(0., 0, 1., 0)?;
        let mut l = vec![0.; 41088];
        l[0] = 100.;
        l[40975] = 90.;
        l[40965] = 80.;
        l[9] = 1.;
        l[16] = 1.;
        assert_eq!(s.text(&l, false)?, 9);
        assert_eq!(s.text(&l, true)?, 40975);
        Ok(())
    }
}
