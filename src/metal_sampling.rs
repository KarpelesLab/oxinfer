//! Logit reduction and sampling shared by Metal plans and Inkling-2.
use crate::sampler::DeviceSampling;

pub(super) const SRC: &str = include_str!("metal_sampling.metal");

/// `ink_softcap`. The ordinary decoder's logits are already final, so it uses a zero cap.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct CapP {
    pub(super) v: u32,
    pub(super) u: u32,
    pub(super) x: u32,
    pub(super) out: u32,
    pub(super) cap: f32,
    pub(super) am: u32,
    pub(super) inv_t: f32,
    pub(super) seen: u32,
    pub(super) pen: f32,
    pub(super) _p: [u32; 3],
}

/// A device sampling's pick ([`crate::sampler::DeviceSampling`]): `inv_t` 0 for the argmax (of
/// penalized logits), else a draw from the uniform in slot `uni`, with the cuts `cut` (top-k,
/// top-p, min-p: `ink_fsamp`, which sets slot `fl` when the host must choose) or over the
/// whole vocabulary (`ink_samp`); `pen` the repetition penalty (1: none) over the bit set
/// `seen`, where the chosen token is marked.
#[derive(Clone, Copy, Default)]
pub(super) struct SampPick {
    pub(super) inv_t: f32,
    pub(super) uni: usize,
    pub(super) fl: usize,
    pub(super) cut: Option<(u32, f32, f32)>,
    pub(super) pen: f32,
}

impl SampPick {
    pub(super) fn new(ds: &DeviceSampling, vocab: usize) -> Self {
        Self {
            inv_t: if ds.temperature > 0.0 { 1.0 / ds.temperature } else { 0.0 },
            cut: (ds.temperature > 0.0 && !ds.whole(vocab)).then_some((
                ds.top_k.min(u32::MAX as usize) as u32,
                ds.top_p,
                ds.min_p.max(0.0),
            )),
            pen: ds.repetition_penalty,
            ..Default::default()
        }
    }

    /// `IAmP` (first four words), `ISampP` (first eight) or `IFsP` (all sixteen).
    pub(super) fn params(self, vocab: usize, part: usize, tok: usize, logits: usize, seen: u32, limit: usize) -> [u32; 16] {
        let mut p = [0u32; 16];
        p[..4].copy_from_slice(&[vocab.div_ceil(256) as u32, part as u32, tok as u32, seen]);
        if self.inv_t > 0.0 {
            p[3..8].copy_from_slice(&[self.uni as u32, logits as u32, vocab as u32, self.inv_t.to_bits(), seen]);
            if let Some((k, top_p, min_p)) = self.cut {
                p[8] = k;
                p[9] = top_p.to_bits();
                p[10] = min_p.to_bits();
                p[11] = if min_p > 0.0 { -min_p.ln() } else { 0.0f32 }.to_bits();
                p[12] = self.fl as u32;
                p[13] = limit as u32;
            }
        }
        p
    }
}

/// The host tracks repetitions in 64-bit words and Metal in 32-bit words.
pub(super) fn fill_seen(words: &mut [u32], ds: &DeviceSampling) {
    for (i, w) in words.iter_mut().enumerate() {
        let d = ds.seen.get(i / 2).copied().unwrap_or(0);
        *w = (d >> (32 * (i % 2))) as u32;
    }
}
