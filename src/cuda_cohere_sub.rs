//! FastConformer subsampling on CUDA. The first two stages share a kernel.
//! Both pointwise convolutions and the output projection use the encoder's
//! ordinary scaled half-input GEMMs. The projected rows stay in B::X.

use super::{B, CudaCohere, L, Lin};
use crate::gpu::cohere::Subsampler;
use std::ffi::c_void;

impl CudaCohere {
    pub(super) fn subsample(&mut self, sub: &Subsampler, d: usize, n: usize) -> Option<()> {
        let be = self.be;
        let [a, b] = sub.stages.as_slice() else { return None };
        let ch = sub.conv_bias.len();
        let valid = sub.features.len() / 128;
        if crate::gpu::exact()
            || sub.mels != 128
            || sub.kernel != 3
            || !(32..=256).contains(&ch)
            || !ch.is_multiple_of(32)
            || !(32..=2048).contains(&d)
            || !d.is_multiple_of(32)
            || !(1..=32768).contains(&valid)
            || sub.features.len() != 128 * valid
            || n != valid.div_ceil(8)
            || !be.bind()
        {
            return None;
        }
        let lin = |l: &Lin, input, output| {
            if l.n_in != input || l.n_out != output || l.bias?.len() != output {
                return None;
            }
            L::new(be, l)
        };
        let first = lin(&a.pointwise, ch, ch)?;
        let second = lin(&b.pointwise, ch, ch)?;
        let proj = lin(&sub.out, 16 * ch, d)?;

        // The small convolution filters are stored [ch, 3, 3]. Transpose
        // them so adjacent lanes can load adjacent channels.
        let mut weights = Vec::<f32>::with_capacity(32 * ch + d);
        for (w, bias) in [(sub.conv, sub.conv_bias), (a.dw, a.dw_bias), (b.dw, b.dw_bias)] {
            if w.len() != 9 * ch || bias.len() != ch {
                return None;
            }
            for j in 0..9 {
                weights.extend((0..ch).map(|i| w[i * 9 + j]));
            }
            weights.extend_from_slice(bias);
        }
        weights.extend_from_slice(a.pointwise.bias?);
        weights.extend_from_slice(b.pointwise.bias?);
        weights.extend_from_slice(sub.out.bias?);
        let len = valid.div_ceil(4);
        let (r1, r2) = (len * 32, n * 16);
        for (buf, bytes) in [
            (B::Sub, weights.len() * 4),
            (B::A, (r1 * ch).max(sub.features.len()) * 4),
            (B::Xh, r1 * ch * 2),
            (B::Rs, r1 * 4),
            (B::Rs2, r2 * 4),
            (B::Fix, crate::cuda::gemmh_fix_floats() * 4),
            (B::X, n * d * 4),
        ] {
            if !self.ensure(buf, bytes) {
                return None;
            }
        }
        let x = self.at(B::A);
        let out = self.at(B::X);
        let (xh, rs, rs2) = (self.at(B::Xh), self.at(B::Rs), self.at(B::Rs2));
        let w = |off: usize| self.at(B::Sub) + (4 * off * ch) as u64;
        let (ch, r1, r2, n) = (ch as u32, r1 as u32, r2 as u32, n as u32);
        let f = &self.f;
        if be.htod(w(0), &weights)
            && be.htod(x, sub.features)
            && be.launch(
                f.sub_first,
                (r1, 1),
                ch,
                &mut args![x, w(0), w(9), w(10), w(19), xh, rs, valid as u32],
            )
            && self.gemm(&first, xh, r1, x)
            && be.launch(f.sub_next, (r2, 1), ch, &mut args![x, rs, w(30), w(20), w(29), xh, rs2, len as u32])
            && self.gemm(&second, xh, r2, x)
            && be.launch(f.sub_flat, (n, 1), ch, &mut args![x, rs2, w(31), xh, rs])
            && self.gemm(&proj, xh, n, out)
            && be.launch(f.sub_bias, (n, 1), 256, &mut args![out, rs, w(32), d as u32])
        {
            Some(())
        } else {
            None
        }
    }
}
