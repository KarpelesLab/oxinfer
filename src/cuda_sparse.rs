//! Mistral 5's prompt attention over a host KV cache on a unified CUDA device.
//! The selection and KV rows stay in place. Only the scores use device scratch.

use super::{CudaBackend, decode, touch_pages_mut};
use crate::gpu::AttnJob;
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

const HD: usize = 256;
const TOP: usize = 2048;
const SOURCE: &str = include_str!("cuda_sparse.cu");

#[derive(Default)]
pub(super) struct Sparse {
    kernels: OnceLock<Option<[usize; 3]>>,
    off: AtomicBool,
}

impl CudaBackend {
    fn sparse_kernels(&self) -> Option<[usize; 3]> {
        *self.sparse.kernels.get_or_init(|| {
            let module = self.cached_module_as(SOURCE, "mqa-{sm}", "mqa.cu", false).ok()?;
            let mut kernels = [0usize; 3];
            for (slot, name) in kernels.iter_mut().zip([c"sparse_scores", c"sparse_softmax", c"sparse_values"]) {
                let mut f = std::ptr::null_mut();
                // SAFETY: a module of this context and one of its kernel names.
                if unsafe { self.cu.cuModuleGetFunction(&mut f, module, name.as_ptr()) } != 0 {
                    return None;
                }
                *slot = f as usize;
            }
            Some(kernels)
        })
    }

    /// The 2048 selected positions of a 256-wide multi-query head, or the
    /// causal prefix before selection begins. Validate every position
    /// before passing the list pointers to the GPU.
    pub(super) fn sparse_mqa(&self, j: &mut AttnJob) -> bool {
        let (n, heads) = (j.t, j.nh);
        if n == 0
            || n > u32::MAX as usize
            || j.hd != HD
            || j.nkv != 1
            || !matches!(heads, 16 | 32)
            || !self.host_rows
            || self.sparse.off.load(Ordering::Relaxed)
            || !self.bind()
        {
            return false;
        }
        let Some(end) = j.start.checked_add(n) else { return false };
        if end > j.k.len().min(j.v.len()) / HD || n > j.q.len().min(j.out.len()) / (heads * HD) {
            return false;
        }
        let mut positions = Vec::new();
        if let Some(lists) = j.sel {
            let Some(sel) = lists.get(..n) else { return false };
            positions.reserve(n);
            for (r, list) in sel.iter().enumerate() {
                let Some(list) = list.as_deref() else { return false };
                if list.len() != TOP || list.iter().any(|&p| p as usize > j.start + r) {
                    return false;
                }
                positions.push(list.as_ptr() as u64);
            }
        } else if !cfg!(target_arch = "aarch64") || j.start == 0 || end > TOP || n < 32 {
            // The first chunk has a different GEMM, the small passes use
            // the step kernels and the dense kernels here match NEON.
            return false;
        }
        let Some([score, softmax, values]) = self.sparse_kernels() else {
            return false;
        };
        touch_pages_mut(&mut j.out[..n * heads * HD]);
        let mut st = self.staging.lock().unwrap_or_else(|p| p.into_inner());
        // At most 32 MiB of scores, shared with the other attention kernels.
        let chunk = (4096 / heads).min(n);
        if !self.grow(&mut st.asc, chunk * heads * TOP * 4) {
            return false;
        }
        let sc = st.asc.0;
        macro_rules! args {
            ($($v:expr),* $(,)?) => { [$( &$v as *const _ as *mut c_void ),*] };
        }
        let out = j.out.as_mut_ptr();
        let Some(reference) = self.with_device_work(|| {
            for r in (0..n).step_by(chunk) {
                let rows = chunk.min(n - r) as u32;
                let base = r * heads * HD;
                let (pos, prefix) = if positions.is_empty() {
                    (0u64, (j.start + r) as u32)
                } else {
                    (positions[r..].as_ptr() as u64, 0u32)
                };
                let nh = heads as u32;
                let ok = self.launch3(
                    score as *mut c_void,
                    (rows, if prefix == 0 { 64 } else { (prefix + rows).div_ceil(32) }, nh / 16),
                    256,
                    &mut args![j.q[base..].as_ptr() as u64, j.k.as_ptr() as u64, pos, sc, nh, prefix],
                ) && self.launch(softmax as *mut c_void, (rows * nh, 1), 256, &mut args![sc, nh, prefix])
                    && self.launch(
                        values as *mut c_void,
                        (rows, nh / 16),
                        256,
                        &mut args![sc, j.v.as_ptr() as u64, pos, out.wrapping_add(base) as u64, nh, prefix],
                    );
                if !ok {
                    return None;
                }
            }
            // Compute the first and last heads on the host while the device
            // is busy. The two computations only share read-only inputs.
            Some([(0, 0), (n - 1, heads - 1)].map(|(row, h)| {
                let start = (row * heads + h) * HD;
                let q = &j.q[start..start + HD];
                let mut scores = [0f32; TOP];
                let mut want = [0f32; HD];
                if let Some(sel) = j.sel {
                    let pos = sel[row].as_deref().unwrap();
                    for (&p, x) in pos.iter().zip(&mut scores) {
                        let i = p as usize * HD;
                        *x = crate::kernels::dot(q, &j.k[i..i + HD]);
                    }
                    crate::kernels::softmax_inplace(&mut scores);
                    for (&p, &x) in pos.iter().zip(&scores) {
                        let i = p as usize * HD;
                        crate::kernels::axpy(&mut want, x, &j.v[i..i + HD]);
                    }
                } else {
                    // attn_prefill's NEON tiles use one FMA chain per result.
                    let scores = &mut scores[..j.start + row + 1];
                    for (k, x) in j.k.as_chunks::<HD>().0.iter().zip(scores.iter_mut()) {
                        *x = q.iter().zip(k).fold(0., |sum, (&a, &b)| a.mul_add(b, sum));
                    }
                    crate::kernels::softmax_inplace(scores);
                    for (v, &x) in j.v.as_chunks::<HD>().0.iter().zip(scores.iter()) {
                        for (a, &b) in want.iter_mut().zip(v) {
                            *a = x.mul_add(b, *a);
                        }
                    }
                }
                (start, want)
            }))
        }) else {
            return false;
        };
        drop(st);
        if decode::products_ran() {
            decode::product_wrong(&mut j.out[..n * heads * HD]);
        }
        // Compare after completion. A mismatch also moves later calls to the CPU.
        for (start, want) in reference {
            if want.iter().zip(&j.out[start..start + HD]).any(|(a, b)| a.to_bits() != b.to_bits()) {
                self.sparse.off.store(true, Ordering::Relaxed);
                crate::batch::on_host("the device's Mistral 5 attention differs from the CPU");
                return false;
            }
        }
        true
    }
}
