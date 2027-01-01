//! Wave attention uses 256-query blocks with relative rotary positions,
//! limited history and four future keys. Reference attention uses all frames,
//! absolute positions, per-head RMS-normalized Q/K and learned query scales.
//! In both cases keep only a single row of attention scores per worker.
use super::{BLOCK, LOOKAHEAD, check};
use crate::kernels::{self, for_chunks};
use anyhow::Result;
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) struct Attention {
    pub(super) back: usize,
    pub(super) ahead: usize,
    block: usize,
    hd: usize,
    rotations: Vec<(f32, f32)>,
}

impl Attention {
    pub(super) fn local(context: usize) -> Self {
        let hd = 64;
        let back = context - 1;
        let mut rotations = Vec::new();
        let freq: Vec<_> = (0..hd / 2).map(|i| (i as f64 * (-10000f64.ln() * 2. / hd as f64)).exp()).collect();
        for t in 0..back + BLOCK + LOOKAHEAD {
            for &f in &freq {
                let (sin, cos) = (f * t as f64).sin_cos();
                rotations.push((sin as f32, cos as f32));
            }
        }
        Self {
            back,
            ahead: LOOKAHEAD,
            block: BLOCK,
            hd,
            rotations,
        }
    }

    pub(super) fn dense(n: usize) -> Self {
        let hd = 128;
        let mut rotations = Vec::with_capacity(n * hd / 2);
        let freq: Vec<_> = (0..hd / 2).map(|i| 10000f32.powf((2 * i) as f32 / hd as f32).recip()).collect();
        for t in 0..n {
            for &f in &freq {
                rotations.push((f * t as f32).sin_cos());
            }
        }
        Self {
            back: n,
            ahead: n,
            block: n,
            hd,
            rotations,
        }
    }

    fn rotate(&self, row: &mut [f32], pos: usize, gain: Option<f32>) {
        if let Some(gain) = gain {
            kernels::rmsnorm_inplace(row, None, 1e-6);
            for v in &mut *row {
                *v *= gain;
            }
        }
        let table = &self.rotations[pos * self.hd / 2..];
        for (pair, &(s, c)) in row.as_chunks_mut::<2>().0.iter_mut().zip(table) {
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * c - b * s;
            pair[1] = a * s + b * c;
        }
    }

    pub(super) fn forward(
        &self,
        qkv: &[f32],
        d: usize,
        offset: usize,
        n: usize,
        temperatures: Option<&[f32]>,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>> {
        let hd = self.hd;
        let scale = (hd as f32).sqrt().recip();
        let heads = d / hd;
        let tokens = qkv.len() / (3 * d);
        let block = self.block.min(n);
        let mut packed = vec![0.; n.next_multiple_of(block) * d];
        for_chunks(&mut packed, block * hd, true, |job, out| {
            if cancel.load(Ordering::Relaxed) {
                return;
            }
            let head = job % heads;
            let first = offset + job / heads * block;
            let last = (first + block).min(offset + n);
            let lo = first.saturating_sub(self.back);
            let hi = (last + self.ahead).min(tokens);
            // Local positions count even the masked keys before the clip.
            let base = if temperatures.is_some() { 0 } else { self.back };
            let at = |i, part| {
                let i = i * 3 * d + part * d + head * hd;
                &qkv[i..i + hd]
            };
            let mut keys = vec![0.; (hi - lo) * hd];
            let mut values = vec![0.; keys.len()];
            for (i, (k, v)) in (lo..hi).zip(keys.chunks_mut(hd).zip(values.chunks_mut(hd))) {
                k.copy_from_slice(at(i, 1));
                self.rotate(k, i + base - first, temperatures.map(|_| 1.));
                v.copy_from_slice(at(i, 2));
            }
            let mut q = vec![0.; hd];
            let mut weights = vec![0.; hi - lo];
            for (i, row) in (first..last).zip(out.chunks_mut(hd)) {
                if i.is_multiple_of(32) && cancel.load(Ordering::Relaxed) {
                    return;
                }
                q.copy_from_slice(at(i, 0));
                self.rotate(&mut q, i + base - first, temperatures.map(|t| t[head]));
                let start = i.saturating_sub(self.back);
                let end = (i + 1 + self.ahead).min(hi);
                let w = &mut weights[..end - start];
                let index = (start - lo) * hd;
                kernels::dots(&q, &keys[index..], hd, w);
                for v in &mut *w {
                    *v *= scale;
                }
                kernels::softmax_inplace(w);
                kernels::weighted_values(w, &values[index..], hd, hd, row);
            }
        });
        check(cancel)?;
        let mut out = vec![0.; n * d];
        for_chunks(&mut out, d, n * d > 32768, |i, row| {
            let start = i / block * block * d + i % block * hd;
            for (head, values) in row.chunks_mut(hd).enumerate() {
                let idx = start + head * block * hd;
                values.copy_from_slice(&packed[idx..idx + hd]);
            }
        });
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_rope_mask_and_tile_boundaries() -> Result<()> {
        let d = 128;
        let n = 2 * BLOCK + 5;
        let mut qkv = vec![0.; n * 3 * d];
        // For head 0, q=(8,0,..) and k=(1,0,..) give logits cos(i-j).
        // Head 1 has uniform attention and a different value channel.
        for (i, row) in qkv.chunks_mut(3 * d).enumerate() {
            row[0] = 8.;
            row[d] = 1.;
            row[2 * d] = (i as f32).sin();
            row[2 * d + 64] = 2. * (i as f32).cos();
        }
        let attn = Attention::local(11);
        let cancel = AtomicBool::new(false);
        let y = attn.forward(&qkv, d, 0, n, None, &cancel)?;
        let tile = attn.forward(&qkv[(BLOCK - 10) * 3 * d..], d, 10, n - BLOCK, None, &cancel)?;
        assert_eq!(tile, y[BLOCK * d..]);
        for (i, row) in y.chunks(d).enumerate() {
            let keys = i.saturating_sub(10)..n.min(i + 5);
            let mut sum = 0.;
            let mut value = 0.;
            let mut other = 0.;
            for j in keys.clone() {
                let w = (i as f32 - j as f32).cos().exp();
                value += w * (j as f32).sin();
                sum += w;
                other += 2. * (j as f32).cos();
            }
            assert!((row[0] - value / sum).abs() < 1e-5);
            assert!((row[64] - other / keys.len() as f32).abs() < 1e-5);
        }
        cancel.store(true, Ordering::Relaxed);
        assert!(attn.forward(&qkv, d, 0, n, None, &cancel).is_err());
        Ok(())
    }

    #[test]
    fn dense_queries_use_normalized_heads_and_temperature() -> Result<()> {
        let d = 256;
        let mut qkv = vec![0.; 2 * 3 * d];
        for row in qkv.chunks_mut(3 * d) {
            for h in [0, 128] {
                row[h] = 1.;
                row[d + h] = 1.;
            }
        }
        qkv[5 * d] = 1.;
        qkv[5 * d + 128] = 1.;
        let y = Attention::dense(2).forward(&qkv, d, 0, 2, Some(&[0., 0.25]), &AtomicBool::new(false))?;
        let delta = 128f32.sqrt() * 0.25 * (1. - 1f32.cos()) / (1. + 128. * 1e-6);
        let p = 1. / (1. + delta.exp());
        assert_eq!(y[0], 0.5);
        assert!((y[128] - p).abs() < 1e-5);
        assert!((y[d + 128] - (1. - p)).abs() < 1e-5);
        Ok(())
    }
}
