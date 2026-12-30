//! Qwen4's Gated DeltaNet prompt pass for the host-driven path (including
//! split LookAtMyQuant packs). Whole device plans have their own rule.

use super::{CudaBackend, decode};
use crate::gpu::GdnJob;
use crate::kernels::Scratch;
use std::ffi::c_void;
use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};

#[derive(Default)]
pub(super) struct Gdn {
    kernels: OnceLock<Option<[usize; 2]>>,
    off: AtomicBool,
}

impl CudaBackend {
    pub(super) fn scan_gdn(&self, j: &mut GdnJob) -> bool {
        let (t, nk, nv) = (j.t, j.nk, j.nv);
        // Bound both the i32 device offsets and use of shared staging memory.
        // Short spans don't always cover the cost of transferring the state.
        if self.gdn.off.load(Ordering::Relaxed)
            || j.hdk != 128
            || j.hdv != 128
            || !(128..=2048).contains(&t)
            || !(1..=128).contains(&nv)
            || nk == 0
            || !nv.is_multiple_of(nk)
            || j.c.len() != t * (2 * nk + nv) * 128
            || j.c.len() > (1 << 24)
            || j.ba.len() != 2 * t * nv
            || j.state.len() != nv * 128 * 128
            || j.out.len() != t * nv * 128
            || j.dt_bias.len() != nv
            || j.decay_coef.len() != nv
            || !self.bind()
        {
            return false;
        }
        let Some([norm, scan]) = *self.gdn.kernels.get_or_init(|| {
            // Keep subnormals and exact sqrt/divide, including in normalization.
            let m = self
                .cached_module_as(include_str!("cuda_gdn.cu"), "gdn-{sm}", "gdn.cu", false)
                .ok()?;
            let get = |n: &std::ffi::CStr| {
                let mut f = std::ptr::null_mut();
                // SAFETY: module of the current context and a symbol of its source.
                (unsafe { self.cu.cuModuleGetFunction(&mut f, m, n.as_ptr()) } == 0).then_some(f as usize)
            };
            Some([get(c"gdn_norm")?, get(c"gdn_exact")?])
        }) else {
            return false;
        };
        // Compute the nonlinear factors with the host's exp and ln. The
        // recurrence then uses only the host's ordered f32 arithmetic.

        let mut gates = Scratch::new(2 * t * nv);
        crate::kernels::for_chunks(&mut gates, 2 * nv, true, |i, row| {
            let ba = &j.ba[i * 2 * nv..][..2 * nv];
            for h in 0..nv {
                let ga = ba[nv + h] + j.dt_bias[h];
                let softplus = if ga > 20. { ga } else { (1.0 + ga.exp()).ln() };
                row[2 * h] = 1.0 / (1.0 + crate::kernels::fast_exp(-ba[h]));
                row[2 * h + 1] = (j.decay_coef[h] * softplus).exp();
            }
        });
        let mut st = self.staging.lock().unwrap_or_else(|p| p.into_inner());
        let needed = 4 * (j.c.len() + gates.len() + j.state.len() + j.out.len());
        if !self.grow(&mut st.aq, needed) {
            return false;
        }
        let c = st.aq.0;
        let g = c + j.c.len() as u64 * 4;
        let s = g + gates.len() as u64 * 4;
        let o = s + j.state.len() as u64 * 4;
        // SAFETY: the four contiguous regions of st.aq are disjoint, in
        // bounds and locked through the last synchronous read. The first
        // kernel only normalizes c. The scan owns one state column per
        // thread, reading from that column and writing all t outputs.
        let up = |d, src: &[f32]| unsafe { self.cu.cuMemcpyHtoD_v2(d, src.as_ptr().cast(), std::mem::size_of_val(src)) == 0 };
        if !up(c, j.c) || !up(g, &gates) || !up(s, j.state) {
            return false;
        }

        let mut na = [c, nk as u64, nv as u64, t as u64, 128f32.powf(-0.5).to_bits() as u64];
        let mut sa = [c, g, s, o, t as u64, nk as u64, nv as u64, u64::from(j.tiled)];
        if !self.launch(
            norm as *mut c_void,
            ((t * nk * 2).div_ceil(64) as u32, 1),
            64,
            &mut na.each_mut().map(|a| a as *mut u64 as *mut c_void),
        ) || !self.launch(
            scan as *mut c_void,
            ((nv * 4) as u32, 1),
            32,
            &mut sa.each_mut().map(|a| a as *mut u64 as *mut c_void),
        ) {
            return false;
        }
        // While the scan is running, compute opposite corners of the
        // output and state independently. Keep the old state for a retry.
        let samples = [(0, 0), (nv - 1, 127)].map(|(h, d)| sample(j, &gates, h, d));
        let mut next = Scratch::new(j.state.len());
        // SAFETY: synchronous reads into slices of the exact sizes above.
        let down =
            |dest: &mut [f32], src| unsafe { self.cu.cuMemcpyDtoH_v2(dest.as_mut_ptr().cast(), src, std::mem::size_of_val(dest)) == 0 };
        if !down(&mut next, s) || !down(j.out, o) {
            return false;
        }
        drop(st);
        if decode::products_ran() {
            decode::product_wrong(j.out);
        }
        for (h, d, state, out) in samples {
            if state
                .iter()
                .enumerate()
                .any(|(i, x)| x.to_bits() != next[(h * 128 + i) * 128 + d].to_bits())
                || out
                    .iter()
                    .enumerate()
                    .any(|(i, x)| x.to_bits() != j.out[(i * nv + h) * 128 + d].to_bits())
            {
                self.gdn.off.store(true, Ordering::Relaxed);
                crate::batch::on_host("the device's Gated DeltaNet recurrence differs from the host's");
                return false;
            }
        }
        j.state.copy_from_slice(&next);
        true
    }
}

/// One column of the host rule in qwen::DeltaRule.
fn sample(j: &GdnJob, gates: &[f32], h: usize, d: usize) -> (usize, usize, [f32; 128], Vec<f32>) {
    let mut state = std::array::from_fn(|i| j.state[(h * 128 + i) * 128 + d]);
    let hk = if j.tiled { h % j.nk } else { h / (j.nv / j.nk) };
    let inv = |x: &[f32]| (x.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt().recip();
    let mut out = Vec::with_capacity(j.t);
    let scale = 128f32.powf(-0.5);
    for (ti, row) in j.c.chunks_exact((2 * j.nk + j.nv) * 128).enumerate() {
        let q = &row[hk * 128..][..128];
        let k = &row[(j.nk + hk) * 128..][..128];
        let (qi, ki) = (inv(q), inv(k));
        let i = (ti * j.nv + h) * 2;
        let mut dot = 0.;
        for (x, &v) in state.iter_mut().zip(k) {
            *x *= gates[i + 1];
            dot += v * ki * *x;
        }
        let delta = (row[(2 * j.nk + h) * 128 + d] - dot) * gates[i];
        let mut y = 0.;
        for ((x, &v), &u) in state.iter_mut().zip(k).zip(q) {
            *x += v * ki * delta;
            y += u * qi * scale * *x;
        }
        out.push(y);
    }
    (h, d, state, out)
}
