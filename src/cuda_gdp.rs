//! Mistral 5's recurrent prompt scan on a CUDA device with unified memory.

use super::{CudaBackend, GRID_Y_MAX, decode, touch_pages_mut};
use crate::kernels::{axpy, dot, scale_inplace};
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Default)]
pub(super) struct Gdp {
    kernel: OnceLock<usize>,
    off: AtomicBool,
}

impl CudaBackend {
    pub(super) fn gdp_enabled(&self) -> bool {
        self.host_rows && !self.gdp.off.load(Ordering::Relaxed)
    }

    pub(super) fn scan_gdp(
        &self,
        mixed: &[f32],
        factors: &[f32],
        t: usize,
        update_major: bool,
        state: &mut [f32],
        out: &mut [f32],
    ) -> bool {
        let nh = state.len() / (128 * 64);
        if !(1..=GRID_Y_MAX).contains(&nh)
            || !(1..=u32::MAX as usize).contains(&t)
            || state.len() != nh * 128 * 64
            || factors.len() != t * nh * 8
            || mixed.len() != t * nh * 704
            || out.len() != nh * t * 64
            || !self.gdp_enabled()
            || !self.bind()
        {
            return false;
        }
        let f = *self.gdp.kernel.get_or_init(|| {
            let src = include_str!("cuda_gdp.cu");
            let Ok(module) = self.cached_module_as(src, "gdp-{sm}", "gdp.cu", false) else {
                return 0;
            };
            let mut f = std::ptr::null_mut();
            // SAFETY: a module of this context, a name of its source.
            match unsafe { self.cu.cuModuleGetFunction(&mut f, module, c"gdp_scan".as_ptr()) } {
                0 => f as usize,
                _ => 0,
            }
        });
        if f == 0 {
            self.gdp.off.store(true, Ordering::Relaxed);
            return false;
        }
        // Commit the new state only after all checks. A fallback needs
        // the previous state to recompute the pass on the host.
        let mut next = state.to_vec();
        touch_pages_mut(out);
        let (xp, fp) = (mixed.as_ptr() as u64, factors.as_ptr() as u64);
        let (sp, yp) = (next.as_mut_ptr() as u64, out.as_mut_ptr() as u64);
        let (t32, nh32, order) = (t as u32, nh as u32, update_major as u32);
        let mut samples = [(0, 0), (nh - 1, 63)].map(|(h, p)| {
            let start = (h * 64 + p) * 128;
            let channel: [f32; 128] = state[start..start + 128].try_into().unwrap();
            (h, p, channel, vec![0f32; t])
        });
        // Run both host reference channels while the GPU works on its
        // private state. Do not inspect either device output until the
        // kernel finishes, including on failure or an unwind.
        let mut complete = false;
        {
            struct Wait<'a>(&'a CudaBackend, &'a mut bool);
            impl Drop for Wait<'_> {
                fn drop(&mut self) {
                    // SAFETY: this thread remains bound to the context and all
                    // slices are kept alive outside the guard's scope.
                    *self.1 = unsafe { self.0.cu.cuCtxSynchronize() == 0 };
                }
            }
            let _wait = Wait(self, &mut complete);
            let ok = self.launch(
                f as *mut c_void,
                (8, nh32),
                64,
                &mut [
                    &xp as *const _ as *mut c_void,
                    &fp as *const _ as *mut c_void,
                    &sp as *const _ as *mut c_void,
                    &yp as *const _ as *mut c_void,
                    &t32 as *const _ as *mut c_void,
                    &nh32 as *const _ as *mut c_void,
                    &order as *const _ as *mut c_void,
                ],
            );
            if !ok {
                return false;
            }
            for (h, p, channel, values) in &mut samples {
                reference_channel(mixed, factors, update_major, nh, *h, *p, channel, values);
            }
        }
        if !complete {
            return false;
        }
        if decode::products_ran() {
            decode::product_wrong(out);
        }
        // Check the first and last value channels for every token,
        // including all 128 elements of their final states.
        for (h, p, channel, values) in samples {
            let start = (h * 64 + p) * 128;
            if channel
                .iter()
                .zip(&next[start..start + 128])
                .any(|(a, b)| a.to_bits() != b.to_bits())
                || values
                    .iter()
                    .enumerate()
                    .any(|(ti, v)| v.to_bits() != out[(h * t + ti) * 64 + p].to_bits())
            {
                self.gdp.off.store(true, Ordering::Relaxed);
                crate::batch::on_host("the device's GDP recurrence differs from the host's");
                return false;
            }
        }
        state.copy_from_slice(&next);
        true
    }
}

#[allow(clippy::too_many_arguments)]
fn reference_channel(
    mixed: &[f32],
    factors: &[f32],
    update_major: bool,
    nh: usize,
    h: usize,
    p: usize,
    s: &mut [f32; 128],
    out: &mut [f32],
) {
    let mut k = [0f32; 128];
    for (ti, row) in mixed.chunks_exact(nh * 704).enumerate() {
        let f = &factors[(ti * nh + h) * 8..];
        scale_inplace(s, f[0]);
        for j in 0..4 {
            let u = if update_major { j * nh + h } else { h * 3 + j };
            let start = if j == 3 { h * 128 } else { (nh + u) * 128 };
            for (o, &v) in k.iter_mut().zip(&row[start..]) {
                *o = v * f[4 + j];
            }
            let value = dot(s, &k);
            if j < 3 {
                let d = (row[nh * 512 + u * 64 + p] - value) * f[1 + j];
                axpy(s, d, &k);
            } else {
                out[ti] = value;
            }
        }
    }
}
