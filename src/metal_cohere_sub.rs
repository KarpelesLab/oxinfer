//! FastConformer subsampling on Metal. The two pointwise convolutions and the
//! final projection use the encoder's scaled half GEMMs. Reuse the encoder
//! scratch buffers and leave the projected rows in `B::X`.

use super::{B, Lin, MMA_TM, MetalCohere, gemm_nb, run_concurrent, runnable};
use crate::gpu::cohere::Subsampler;

impl MetalCohere {
    pub(super) fn subsample(&mut self, sub: &Subsampler, d: usize) -> Option<usize> {
        let be = self.be;
        let [a, b] = sub.stages.as_slice() else { return None };
        let ch = sub.conv_bias.len();
        let valid = sub.features.len() / 128;
        // At most 256 channels. Even with the lowest supported limit
        // (128 threads), a thread takes at most two.
        let limit = [self.p.sub_first, self.p.sub_next, self.p.sub_flat]
            .map(|k| be.max_threads(k))
            .into_iter()
            .min()?;
        let threads = super::guard::fit(ch, 32, limit);
        if limit < 128
            || be.mma().is_none()
            || sub.mels != 128
            || sub.kernel != 3
            || !(64..=256).contains(&ch)
            || !ch.is_multiple_of(64)
            || !(64..=2048).contains(&d)
            || !d.is_multiple_of(64)
            || !(1..=32768).contains(&valid)
            || sub.features.len() != 128 * valid
        {
            return None;
        }
        let lin =
            |l: &Lin, input, output| l.n_in == input && l.n_out == output && l.bias.is_some_and(|b| b.len() == output) && runnable(be, l);
        if !lin(&a.pointwise, ch, ch) || !lin(&b.pointwise, ch, ch) || !lin(&sub.out, 16 * ch, d) {
            return None;
        }
        // Tap-major [9, ch] for adjacent lanes to read consecutive channels.
        let mut weights = Vec::with_capacity(32 * ch + d);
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
        let n = len.div_ceil(2);
        let r1 = (len * 32).next_multiple_of(MMA_TM);
        let r2 = (n * 16).next_multiple_of(MMA_TM);
        let r = n.next_multiple_of(MMA_TM);
        let ok = self.ensure(B::A, (r1 * ch).max(sub.features.len()) * 4)
            && self.ensure(B::Xh, r1.max(r * 16) * ch * 2)
            && self.ensure(B::Rs, r1 * 4)
            && self.ensure(B::X, r * d * 4)
            && self.ensure(B::Y, weights.len() * 4);
        if !ok {
            return None;
        }
        // SAFETY: every buffer is sized for the padded rows above. The last
        // command buffer of the previous pass has already completed.
        unsafe {
            std::ptr::copy_nonoverlapping(weights.as_ptr(), self.host(B::Y), weights.len());
            std::ptr::copy_nonoverlapping(sub.features.as_ptr(), self.host(B::A), sub.features.len());
        }
        let id = |b: B| self.bufs[b as usize].id;
        let (x, w, xh, rs, out) = (id(B::A), id(B::Y), id(B::Xh), id(B::Rs), id(B::X));
        let p = &self.p;
        let (ok, _) = run_concurrent(be, &self.f, std::slice::from_ref(&(0..1)), |e, _| {
            for (pipe, rows, size, l, dst) in [
                (p.sub_first, r1, valid, &a.pointwise, x),
                (p.sub_next, r2, len, &b.pointwise, x),
                (p.sub_flat, r, n, &sub.out, out),
            ] {
                e.pipe(pipe);
                e.buf(x, 0, 0);
                e.buf(w, 0, 1);
                e.buf(xh, 0, 2);
                e.buf(rs, 0, 3);
                e.bytes(&[size as u32, ch as u32], 4);
                e.dispatch((rows, 1), threads);
                e.barrier();
                gemm_nb(e, be, l, xh, rs, rows, (dst, 0));
                e.barrier();
            }
            e.pipe(p.sub_bias);
            e.buf(out, 0, 0);
            e.buf(w, 32 * ch * 4, 1);
            e.bytes(&((d / 4) as u32), 2);
            e.dispatch((n, 1), 256);
        });
        ok.then_some(n)
    }
}
