//! Prefill ops beyond the matmuls on Metal: attention over a host KV cache (QSA-aware) and the
//! Gated DeltaNet rule over a chunk of tokens ([`crate::gpu::AttnJob`], [`crate::gpu::GdnJob`]),
//! on the decode library's kernels (`pf_attn_*` in metal_qsa.metal, `dec_gdn_rule_t`).

use super::decode::{Fns, run_concurrent};
use super::*;

/// A device buffer released when dropped.
pub(super) struct Owned {
    id: Id,
    release: (MsgVoid, Sel),
}

impl Drop for Owned {
    fn drop(&mut self) {
        unsafe { (self.release.0)(self.id, self.release.1) };
    }
}

impl MetalBackend {
    /// A new shared buffer holding `parts` one after the other (each 256-byte aligned): the
    /// buffer and each part's offset.
    fn upload_parts(&self, f: &Fns, parts: &[&[u8]], extra: usize) -> Option<(Owned, Vec<usize>)> {
        let mut offs = Vec::with_capacity(parts.len() + 1);
        let mut total = 0;
        for p in parts {
            offs.push(total);
            total += p.len().next_multiple_of(256);
        }
        offs.push(total);
        total += extra;
        let new_len: MsgNewBufLen = self.o.msg_send();
        let id = unsafe { new_len(self.device, self.sels.new_buffer_len, total.max(256), 0) };
        if id.is_null() {
            return None;
        }
        let b = Owned {
            id,
            release: (self.o.msg_send(), self.sels.release),
        };
        let base = f.contents(id);
        for (p, &o) in parts.iter().zip(&offs) {
            // SAFETY: the buffer was sized for every part at its offset.
            unsafe { super::par_copy(base.add(o) as *mut f32, p.as_ptr() as *const f32, p.len() / 4) };
        }
        Some((b, offs))
    }

    pub(crate) fn attention_cached_impl(&self, j: &mut crate::gpu::AttnJob) -> bool {
        let (nh, nkv, hd, t) = (j.nh, j.nkv, j.hd, j.t);
        let d = hd / 32;
        if t == 0 || !hd.is_multiple_of(32) || !matches!(d, 2 | 4 | 8 | 16) || nkv == 0 || !nh.is_multiple_of(nkv) {
            return false;
        }
        let len = j.start + t;
        if j.k.len() < len * nkv * hd || j.v.len() < len * nkv * hd || j.q.len() < t * nh * hd || j.out.len() < t * nh * hd {
            return false;
        }
        let rep = nh / nkv;
        let grp = [8, 4, 2, 1]
            .into_iter()
            .find(|&g| rep.is_multiple_of(g) && g * d <= 16)
            .unwrap_or(1);
        let Some(pipe) = self.named_pipeline(&format!("pf_attn_{d}_{grp}")) else {
            return false;
        };
        // Per token: (offset of its positions, count) or (!0, 0) for all up to its own.
        let mut meta = Vec::with_capacity(2 * t);
        let mut idx: Vec<u32> = Vec::new();
        for i in 0..t {
            match j.sel.and_then(|s| s[i].as_deref()) {
                Some(l) => {
                    meta.push(idx.len() as u32);
                    meta.push(l.len() as u32);
                    idx.extend_from_slice(l);
                }
                None => {
                    meta.push(u32::MAX);
                    meta.push(0);
                }
            }
        }
        idx.push(0);
        let f = Fns::new(self);
        let bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        let ubytes = |v: &[u32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        let kv = len * nkv * hd;
        let Some((buf, offs)) = self.upload_parts(
            &f,
            &[
                bytes(&j.q[..t * nh * hd]),
                bytes(&j.k[..kv]),
                bytes(&j.v[..kv]),
                ubytes(&idx),
                ubytes(&meta),
            ],
            t * nh * hd * 4,
        ) else {
            return false;
        };
        #[repr(C)]
        struct Ap {
            nh: u32,
            nkv: u32,
            len: u32,
            lo: u32,
            scale: f32,
            has_gate: u32,
            g_stride: u32,
            g_off: u32,
            nsplit: u32,
            chunk: u32,
            _p: [u32; 2],
        }
        let p = Ap {
            nh: nh as u32,
            nkv: nkv as u32,
            len: 0,
            lo: 0,
            scale: 1.0,
            has_gate: 0,
            g_stride: 0,
            g_off: 0,
            nsplit: 1,
            chunk: 0,
            _p: [0; 2],
        };
        let start = j.start as u32;
        let (ok, _) = run_concurrent(self, &f, std::slice::from_ref(&(0..1)), |e, _| {
            e.pipe(pipe);
            e.buf(buf.id, offs[0], 0);
            e.buf(buf.id, offs[1], 1);
            e.buf(buf.id, offs[2], 2);
            e.buf(buf.id, offs[5], 3);
            e.bytes(&p, 4);
            e.buf(buf.id, offs[3], 5);
            e.buf(buf.id, offs[4], 6);
            e.bytes(&start, 7);
            e.dispatch((nh / grp, t), 256);
        });
        if ok {
            // SAFETY: the output region holds t * nh * hd floats.
            unsafe { super::par_copy(j.out.as_mut_ptr(), f.contents(buf.id).add(offs[5]) as *const f32, t * nh * hd) };
            super::decode::pass_ran(&mut j.out[..t * nh * hd]);
        }
        self.stats.calls.fetch_add(1, Ordering::Relaxed);
        ok
    }

    pub(crate) fn gdn_rule_impl(&self, j: &mut crate::gpu::GdnJob) -> bool {
        let (t, nk, nv, hdk, hdv) = (j.t, j.nk, j.nv, j.hdk, j.hdv);
        // pf_gdn_rule: one threadgroup per (value head, 32 state columns) of hdk threads.
        if t == 0 || nk == 0 || !nv.is_multiple_of(nk) || !hdk.is_multiple_of(32) || !hdv.is_multiple_of(32) || hdk > 256 {
            return false;
        }
        let (key_dim, vd) = (nk * hdk, nv * hdv);
        let (cw, zw) = (2 * key_dim + vd, 2 * nv);
        if j.c.len() < t * cw || j.ba.len() < t * zw || j.state.len() != nv * hdk * hdv || j.out.len() < t * vd {
            return false;
        }
        if j.decay_coef.len() != nv || j.dt_bias.len() != nv {
            return false;
        }
        let Some(pipe) = self.named_pipeline("pf_gdn_rule") else {
            return false;
        };
        let mut cst = j.decay_coef.to_vec();
        cst.extend_from_slice(j.dt_bias);
        let f = Fns::new(self);
        let bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        let Some((buf, offs)) = self.upload_parts(
            &f,
            &[bytes(&j.c[..t * cw]), bytes(&j.ba[..t * zw]), bytes(j.state), bytes(&cst)],
            t * vd * 4,
        ) else {
            return false;
        };
        #[repr(C)]
        struct Gr {
            nk: u32,
            nv: u32,
            key_dim: u32,
            tiled: u32,
            eps: f32,
            qscale: f32,
            hdk: u32,
            hdv: u32,
        }
        let p = Gr {
            nk: nk as u32,
            nv: nv as u32,
            key_dim: key_dim as u32,
            tiled: j.tiled as u32,
            eps: 0.0,
            qscale: (hdk as f32).powf(-0.5),
            hdk: hdk as u32,
            hdv: hdv as u32,
        };
        let ts = [t as u32, cw as u32, zw as u32, vd as u32];
        let (ok, _) = run_concurrent(self, &f, std::slice::from_ref(&(0..1)), |e, _| {
            e.pipe(pipe);
            e.buf(buf.id, offs[0], 0);
            e.buf(buf.id, offs[1], 1);
            e.buf(buf.id, offs[4], 2);
            e.buf(buf.id, offs[2], 3);
            e.buf(buf.id, offs[3], 4);
            e.bytes(&p, 5);
            e.bytes(&ts, 6);
            e.dispatch((nv, hdv / 32), hdk);
        });
        if ok {
            let base = f.contents(buf.id);
            // SAFETY: the regions hold the state and t * vd outputs.
            unsafe {
                std::ptr::copy_nonoverlapping(base.add(offs[2]) as *const f32, j.state.as_mut_ptr(), j.state.len());
                super::par_copy(j.out.as_mut_ptr(), base.add(offs[4]) as *const f32, t * vd);
            }
            super::decode::pass_ran(&mut j.out[..t * vd]);
        }
        self.stats.calls.fetch_add(1, Ordering::Relaxed);
        ok
    }
}

impl MetalBackend {
    /// A separate library so that disabling fast math affects only the
    /// indexer. Retain the pipeline for as long as the backend lives.
    fn index_pipeline(&self) -> Option<Id> {
        let pipe = self.index_pipe.get_or_init(|| {
            let release = (self.o.msg_send(), self.sels.release);
            let lib = match super::libcache::precise(&self.o, self.device, include_str!("metal_index.metal")) {
                Ok(id) => Owned { id, release },
                Err(text) => {
                    if std::env::var_os("OXINFER_DEBUG").is_some() {
                        eprintln!("[Mistral 5 Metal indexer: {text}]");
                    }
                    return None;
                }
            };
            let id = super::guard::kernel_pipeline(&self.o, self.device, &self.guard, lib.id, "m5_index", &|_| None).ok()?;
            Some(Owned { id, release })
        });
        pipe.as_ref().map(|p| p.id)
    }

    /// Require access in place. A copied output would hide the results,
    /// and copying the key cache would defeat the speedup.
    fn index_buffer(&self, f: &Fns, ptr: *const u8, bytes: usize) -> Option<(Owned, usize)> {
        let buf = self.wrap(ptr, bytes)?;
        let owner = Owned {
            id: buf.id,
            release: (self.o.msg_send(), self.sels.release),
        };
        if !std::ptr::eq(f.contents(buf.id).wrapping_add(buf.offset_bytes), ptr) {
            return None;
        }
        Some((owner, buf.offset_bytes))
    }

    /// Retain the registration of the entire key cache for this pass.
    /// Both the registration and access to it end with the borrow of keys.
    pub(super) fn bind_index_keys<'a>(&'a self, keys: &'a [f32], d: usize, ni: usize) -> Option<Box<crate::gpu::IndexScorer<'a>>> {
        if d != 128 || !matches!(ni, 4 | 8) || keys.is_empty() || !self.takes_index_scores() {
            return None;
        }
        let pipe = self.index_pipeline()?;
        let f = Fns::new(self);
        let key_buf = self.index_buffer(&f, keys.as_ptr().cast(), std::mem::size_of_val(keys))?;
        Some(Box::new(move |q, w, counts, stride, out, mut previous| {
            let n = counts.len();
            let top = counts.iter().copied().max().unwrap_or(0);
            if top == 0
                || top > stride
                || n > u32::MAX as usize / (32 * ni)
                || top > u32::MAX as usize / 32
                || stride > u32::MAX as usize / n
                || q.len() < n * ni * d
                || w.len() < n * ni
                || keys.len() < top * d
                || out.len() < n * stride
                || !self.takes_index_scores()
            {
                return false;
            }
            let sizes: Vec<u32> = counts.iter().map(|&c| c as u32).collect();
            let [Some(qbuf), Some(wbuf), Some(obuf), Some(cbuf)] = [
                self.index_buffer(&f, q.as_ptr().cast(), n * ni * d * 4),
                self.index_buffer(&f, w.as_ptr().cast(), n * ni * 4),
                self.index_buffer(&f, out.as_mut_ptr().cast(), n * stride * 4),
                self.index_buffer(&f, sizes.as_ptr().cast(), n * 4),
            ] else {
                return false;
            };
            let mut selected = Ok(());
            let (ok, _) = super::decode::run_concurrent_then(
                self,
                &f,
                std::slice::from_ref(&(0..1)),
                |e, _| {
                    e.pipe(pipe);
                    for (i, (buf, offset)) in [&qbuf, &wbuf, &key_buf, &obuf, &cbuf].into_iter().enumerate() {
                        e.buf(buf.id, *offset, i);
                    }
                    e.bytes(&[n as u32, stride as u32, ni as u32, top as u32], 5);
                    let threads = e.fit(256, 32);
                    e.dispatch((n.div_ceil(threads / 32), top.div_ceil(32)), threads);
                },
                |done| {
                    if done.is_none()
                        && let Some(p) = previous.take()
                    {
                        // Even if selection panics, wait before dropping the
                        // wrappers and releasing the borrowed slices.
                        selected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.finish()));
                    }
                },
            );
            if let Err(panic) = selected {
                std::panic::resume_unwind(panic);
            }
            if !ok {
                return false;
            }
            super::decode::pass_ran(&mut []);
            for (row, &count) in out.chunks_exact_mut(stride).zip(counts) {
                super::decode::make_wrong(&mut row[..count]);
            }
            if !crate::mistral5::index_scores_match(q, w, keys, d, ni, counts, stride, out) {
                self.index_off.store(true, Ordering::Relaxed);
                crate::batch::on_host("the device's indexer scores are not the host's");
                return false;
            }
            true
        }))
    }
}

#[cfg(test)]
mod index_tests {
    use super::*;

    #[test]
    fn metal_index_scores_match_host_and_preserve_padding() {
        let Ok(be) = MetalBackend::new() else { return };
        if cfg!(target_abi = "sim") {
            return;
        }
        let mut seed = 5u64;
        let mut floats = |n: usize| -> Vec<_> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 40) as f32 / (1u64 << 23) as f32) - 1.0
                })
                .collect()
        };
        for heads in [4, 8] {
            let counts = [0usize, 1, 513, 512, 67, 9, 0, 256, 498, 0];
            let (n, d, stride) = (counts.len(), 128, 523);
            // Include a non-vector-aligned slice, partial position and row
            // tiles, and an incomplete final key tile next to stride padding.
            let q = &floats(n * heads * d + 1)[1..];
            let w = floats(n * heads);
            let keys = &floats(513 * d + 1)[1..];
            let mut out = vec![17.0; n * stride];
            assert!(be.index_scores(q, &w, keys, d, heads, &counts, stride, &mut out));
            for (r, &count) in counts.iter().enumerate() {
                for p in 0..stride {
                    let mut want = 17.0f32;
                    if p < count {
                        want = 0.0;
                        for h in r * heads..(r + 1) * heads {
                            want += w[h] * crate::kernels::dot(&q[h * d..][..d], &keys[p * d..][..d]).max(0.0);
                        }
                    }
                    assert_eq!(out[r * stride + p].to_bits(), want.to_bits(), "{heads} heads, row {r}, key {p}");
                }
            }
            assert!(!be.index_scores(q, &w, keys, d, heads, &counts, 512, &mut out));
            assert!(!be.index_scores(q, &w, &keys[1..], d, heads, &counts, stride, &mut out));
        }
    }
    #[test]
    fn metal_index_selection_overlaps_groups_without_reordering() {
        let Ok(be) = MetalBackend::new() else { return };
        if cfg!(target_abi = "sim") {
            return;
        }
        // A 16 MiB group fits 128 queries at this stride. The next
        // group has three rows with different counts and a narrower stride.
        let (d, heads, n, positions, topk) = (128, 4, 131, 32768, 64);
        let mut keys = vec![0.0; positions * d];
        for (p, row) in keys.chunks_exact_mut(d).enumerate() {
            row[0] = p as f32;
        }
        let mut q = vec![0.0; n * heads * d];
        for (r, row) in q.chunks_exact_mut(heads * d).enumerate() {
            row[0] = if r % 2 == 0 { 1.0 } else { -1.0 };
        }
        let counts: Vec<_> = (0..n).map(|r| positions - r).collect();
        let w = vec![1.0; n * heads];
        let picked = crate::mistral5::index_select_groups(&be, &q, &w, &keys, d, heads, &counts, topk).unwrap();
        for (r, (row, &count)) in picked.iter().zip(&counts).enumerate() {
            // Increasing scores pick the last positions. Ties pick the first.
            let start = if r % 2 == 0 { count - topk } else { 0 };
            assert_eq!(row.len(), topk);
            assert!(row.iter().copied().eq(start as u32..(start + topk) as u32));
        }
    }
}
