//! Two rate changes precede the encoder. The caller's audio first goes to 44.1 kHz
//! with the standard six-crossing Hann-windowed sinc. The checkpoint supplies the
//! longer filter for 44.1 kHz to 44.16 kHz. In both cases store just the nonzero
//! support of each phase, even for source rates coprime with 44,100.

use crate::kernels::{dot, for_chunks};
use anyhow::{Result, ensure};

use super::{FRAME, RATE};

const ORIG: usize = 735;
const NEW: usize = 736;
const RADIUS: usize = 17;
pub(super) const KERNEL_SHAPE: [usize; 2] = [NEW, ORIG + 2 * RADIUS];

pub(super) struct Filter {
    stride: usize,
    phase: Vec<(usize, Vec<f32>)>,
}

impl Filter {
    pub(super) fn internal(weights: &[f32]) -> Result<Self> {
        let mut phase = Vec::with_capacity(NEW);
        for (p, row) in weights.as_chunks::<{ KERNEL_SHAPE[1] }>().0.iter().enumerate() {
            let start = p * ORIG / NEW;
            let stop = start + 2 * RADIUS + 1;
            ensure!(
                row[..start].iter().chain(&row[stop..]).all(|&x| x == 0.),
                "unsupported wave encoder resampler support"
            );
            phase.push((start, row[start..stop].to_vec()));
        }
        Ok(Self { stride: ORIG, phase })
    }

    fn input(rate: usize) -> Self {
        let (mut a, mut b) = (rate, RATE);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let (orig, new) = (rate / a, RATE / a);
        let base = orig.min(new) as f32 * 0.99;
        let radius = (6.0 * orig as f64 / (orig.min(new) as f64 * 0.99)).ceil() as usize;
        let phase = (0..new)
            .map(|p| {
                let offset = (p as u64 * orig as u64 / new as u64) as usize;
                let taps = (offset..=offset + 2 * radius)
                    .map(|i| {
                        let pos = (i as f32 - radius as f32) / orig as f32 - p as f32 / new as f32;
                        let w = (pos * base).clamp(-6., 6.) * std::f32::consts::PI;
                        let sinc = if w == 0. { 1. } else { w.sin() / w };
                        sinc * ((w / 12.).cos().powi(2) * (base / orig as f32))
                    })
                    .collect();
                (offset, taps)
            })
            .collect();
        Self { stride: orig, phase }
    }

    fn apply(&self, samples: &[f32], len: usize) -> Vec<f32> {
        let width = self.phase[0].1.len() / 2;
        let new = self.phase.len();
        let mut padded = vec![0.; len.div_ceil(new) * self.stride + 2 * width];
        padded[width..width + samples.len()].copy_from_slice(samples);
        let mut output = vec![0.; len];
        // Group several periods when the ratio is simple, such as 1:2.
        let chunk = 4096usize.next_multiple_of(new);
        for_chunks(&mut output, chunk, true, |i, block| {
            for (j, values) in block.chunks_mut(new).enumerate() {
                let input = &padded[(i * (chunk / new) + j) * self.stride..];
                for (v, (offset, taps)) in values.iter_mut().zip(&self.phase) {
                    *v = dot(taps, &input[*offset..*offset + taps.len()]);
                }
            }
        });
        output
    }

    /// The leading and trailing silence used in training only affects the end
    /// taps. Skip the fully silent frames and keep zero padding for those taps.
    pub(super) fn patches(&self, samples: &[f32], rate: usize) -> Result<Vec<f32>> {
        ensure!(
            !samples.is_empty() && samples.iter().all(|v| v.is_finite()),
            "expected nonempty finite mono audio"
        );
        ensure!((1..=768_000).contains(&rate), "invalid audio sample rate {rate}");
        let len = (samples.len() as u64 * RATE as u64).div_ceil(rate as u64);
        ensure!(
            len <= (16384 * FRAME) as u64,
            "audio exceeds ZONOS3-Small's 16384-frame encoder context"
        );
        let resampled;
        let x = if rate == RATE {
            samples
        } else {
            resampled = Self::input(rate).apply(samples, len as usize);
            &resampled
        };
        Ok(self.apply(x, x.len().div_ceil(FRAME) * 2944))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_filter_agrees_with_full_sinc_and_handles_coprime_rates() {
        let samples: Vec<f32> = (0..1303).map(|x| (x as f32 / 23.).sin()).collect();
        for rate in [16000, 24000, 48000, 96000] {
            let reference = crate::zonos::speaker::resample_sinc(&samples, rate, RATE);
            let result = Filter::input(rate).apply(&samples, reference.len());
            let max = result.iter().zip(reference).map(|(x, y)| (x - y).abs()).fold(0., f32::max);
            // Mini builds its taps in f64. Small computes them in f32.
            // Require agreement to less than one 16-bit PCM step.
            assert!(max < 2e-5, "source rate {rate}, max difference {max}");
        }
        let odd = Filter::input(44101);
        assert_eq!(odd.phase.len(), RATE);
        assert_eq!(odd.phase[0].1.len(), 15);
        assert_eq!(odd.apply(&samples, samples.len()).len(), samples.len());
    }

    #[test]
    fn partial_frame_padding_and_invalid_input() -> Result<()> {
        let mut weights = vec![0.; KERNEL_SHAPE.iter().product()];
        for (p, r) in weights.as_chunks_mut::<{ KERNEL_SHAPE[1] }>().0.iter_mut().enumerate() {
            r[RADIUS + p * ORIG / NEW] = 1.;
        }
        let filter = Filter::internal(&weights)?;
        let mut samples = vec![0.; FRAME + 1];
        samples[FRAME] = 0.5;
        let x = filter.patches(&samples, RATE)?;
        assert_eq!(x.len(), 2 * 2944);
        assert_eq!(&x[2943..2947], &[0., 0.5, 0.5, 0.]);
        assert!(filter.patches(&[], RATE).is_err());
        assert!(filter.patches(&[f32::NAN], RATE).is_err());
        assert!(filter.patches(&samples, 0).is_err());
        assert!(filter.patches(&samples, 1).is_err());
        Ok(())
    }
}
