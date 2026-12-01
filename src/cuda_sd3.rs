//! Stable Diffusion 3 / 3.5 whole transformer passes on CUDA ([`crate::gpu::dit::Sd3Session`]):
//! the FLUX.1 plan of [`super`] (its session and buffers, its kernels, its two operand forms)
//! over SD 3's joint blocks. The differences: heads of 64 (the flash attention's 64-wide
//! kernels), queries and keys without rotation and, before SD 3.5, without a norm; both streams
//! come in at the model's width (the patch embedding with its positions and the text
//! projection are the host's, once per pass and once per prompt); SD 3.5 medium's second,
//! image-only attention reads the image rows before the joint attention's residual; the last
//! block's text stream gives its queries, keys and values only.
//!
//! Declined as the FLUX.1 plan declines: a layer without a device copy, LoRA side paths,
//! activations of 32768 or more, no device memory for the activations, `gpu::exact` and
//! `OXINFER_GPU_CHECK`.

use super::{AttP, Attn, B, Consts, CudaFlux, L, flash_smem, note};
use crate::gpu::dit::{InputPrecision, Lin, Sd3Input, Sd3Model, Sd3Session};
use std::ffi::c_void;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

macro_rules! args {
    ($($v:expr),* $(,)?) => { [$( &$v as *const _ as *mut c_void ),*] };
}

impl CudaFlux {
    pub(super) fn run_sd3(&mut self, m: &Sd3Model, inp: &Sd3Input, out: &mut Vec<f32>) -> Result<(), String> {
        let be = self.be;
        let (d, heads, hd) = (m.dim, m.heads, m.head_dim);
        let (ni, nx) = (inp.n_img, inp.n_txt);
        let nt = ni + nx;
        let nb = m.blocks.len();
        if crate::gpu::exact() || crate::sd::ops::gpu_check::on() {
            return Err(String::new());
        }
        if hd != 64 || heads * hd != d || ni == 0 || nx == 0 || nb == 0 {
            return Err(format!("{heads} heads of {hd} over {ni} + {nx} tokens"));
        }
        let co = m.proj_out.n_out;
        if inp.img.len() != ni * d || inp.txt.len() != nx * d || inp.mods.len() != (15 * nb + 2) * d {
            return Err("unexpected input sizes".into());
        }
        let split = match m.inputs {
            Some(InputPrecision::Half) => false,
            Some(InputPrecision::Split) => true,
            None => !std::env::var("OXINFER_FLUX_INPUTS").is_ok_and(|v| v == "half"),
        };
        let attn = if split { Attn::Split } else { Attn::Half };
        let f_attn = self.f.attn64[attn as usize];
        if f_attn.is_null() || !be.bind() {
            return Err("the device gives the attention kernel no shared memory".into());
        }
        let (_, fq, planes) = attn.kernel();
        let esz = if split { 4 } else { 2 };

        // The constants: modulations, norm weights and biases.
        let mut c = Consts::default();
        let mods = c.push(inp.mods);
        let no = "a layer has no device kernels (its format, a LoRA or a rotation)".to_string();
        let lin = |l: &Lin, c: &mut Consts| self.lin(l, c).ok_or_else(|| no.clone());
        let proj = lin(&m.proj_out, &mut c)?;
        struct Blk {
            // image, text
            qkv: [[L; 3]; 2],
            norms: Option<[usize; 4]>,
            out: L,
            tail: Option<(L, [L; 2])>,
            attn2: Option<([L; 3], Option<[usize; 2]>, L)>,
            mlp: [L; 2],
        }
        let three = |l: &[Lin; 3], c: &mut Consts| -> Result<[L; 3], String> { Ok([lin(&l[0], c)?, lin(&l[1], c)?, lin(&l[2], c)?]) };
        let mut blocks = Vec::with_capacity(nb);
        for b in &m.blocks {
            let head_wide = |w: &[f32]| w.len() == hd;
            if b.norms.is_some_and(|n| !n.iter().all(|w| head_wide(w)))
                || b.attn2
                    .as_ref()
                    .is_some_and(|a| a.1.is_some_and(|n| !n.iter().all(|w| head_wide(w))))
            {
                return Err("QK norm weights that are not one head wide".into());
            }
            blocks.push(Blk {
                qkv: [three(&b.img_qkv, &mut c)?, three(&b.txt_qkv, &mut c)?],
                norms: b.norms.map(|n| n.map(|w| c.push(w))),
                out: lin(&b.img_out, &mut c)?,
                tail: match &b.txt_tail {
                    Some((o, ff)) => Some((lin(o, &mut c)?, [lin(&ff[0], &mut c)?, lin(&ff[1], &mut c)?])),
                    None => None,
                },
                attn2: match &b.attn2 {
                    Some((qkv, n, o)) => Some((three(qkv, &mut c)?, n.map(|n| n.map(|w| c.push(w))), lin(o, &mut c)?)),
                    None => None,
                },
                mlp: [lin(&b.img_mlp[0], &mut c)?, lin(&b.img_mlp[1], &mut c)?],
            });
        }
        let zeros = c.v.len();
        c.v.resize(zeros + c.zeros.next_multiple_of(2), 0.0);
        // The layers' shapes as the blocks use them.
        let du = d as u32;
        let wide = |l: &L, n_in: usize, n_out: usize| l.n_in as usize == n_in && l.n_out as usize == n_out;
        let mut dm = 0usize;
        let mut ok = proj.n_in == du;
        let mut mlp_ok = |ff: &[L; 2]| {
            dm = dm.max(ff[0].n_out as usize);
            ff[0].n_in == du && ff[1].n_out == du && ff[0].n_out == ff[1].n_in
        };
        let mut any2 = false;
        for b in &blocks {
            ok &= b.qkv.iter().flatten().all(|l| wide(l, d, d)) && wide(&b.out, d, d) && mlp_ok(&b.mlp);
            if let Some((o, ff)) = &b.tail {
                ok &= wide(o, d, d) && mlp_ok(ff);
            }
            if let Some((qkv, _, o)) = &b.attn2 {
                ok &= qkv.iter().all(|l| wide(l, d, d)) && wide(o, d, d);
                any2 = true;
            }
        }
        if !ok || !dm.is_multiple_of(2) {
            return Err("unexpected layer shapes".into());
        }

        // Buffers.
        let nk = nt.next_multiple_of(64);
        let xw = d.max(dm);
        let plane = heads * nt * (hd / 2) * 4;
        let vplane = heads * hd * (nk / 2) * 4;
        let need = [
            (B::Const, c.v.len() * 4),
            (B::H, nt * d * 4),
            (B::Q, nt * d * 4),
            (B::K, nt * d * 4),
            (B::V, nt * d * 4),
            (B::M, nt * dm * 4),
            (B::Xh, nt * xw * esz),
            (B::A, nt * d * 4),
            (B::A2, if any2 { ni * d * 4 } else { 0 }),
            (B::Y, nt * d * 4),
            (B::Qp, plane),
            (B::Kp, plane),
            (B::Vp, vplane),
            (B::QpL, if planes == 2 { plane } else { 0 }),
            (B::KpL, if planes == 2 { plane } else { 0 }),
            (B::VpL, if planes == 2 { vplane } else { 0 }),
            (B::Vs, heads * 4),
            (B::Fix, crate::cuda::gemmh_fix_floats() * 4),
            (B::Flag, 4),
            (B::Out, ni * co * 4),
        ];
        for (b, bytes) in need {
            if bytes != 0 && !self.ensure(b, bytes) {
                return Err(format!(
                    "no device memory for the activations of {nt} tokens ({} MB)",
                    need.iter().map(|n| n.1).sum::<usize>() >> 20
                ));
            }
        }
        let f = &self.f;
        let at = |b: B| self.at(b);
        let cst = at(B::Const);
        let cf = |off: usize| cst + 4 * off as u64;
        let bias = |l: &L| cf(if l.bias == usize::MAX { zeros } else { l.bias });
        let fail = || "a kernel launch or a copy failed".to_string();
        let row = |r: usize, w: usize| (r * w * 4) as u64;
        let hrow = |r: usize, w: usize| (r * w * esz) as u64;

        let t0 = Instant::now();
        let (h, xh, y) = (at(B::H), at(B::Xh), at(B::Y));
        // The text rows, then the image rows.
        if !(be.htod(cst, &c.v) && be.htod(h, inp.txt) && be.htod(h + row(nx, d), inp.img) && be.htod(at(B::Flag), &[0u32])) {
            return Err(fail());
        }
        let flag = at(B::Flag);
        let gemm = |l: &L, x: u64, xs: usize, rows: usize, y: u64, ys: usize| self.gemm(l, split, x, xs, rows, y, ys);
        let ew = |n: usize| (n.div_ceil(256)) as u32;
        // rows of floats -> a GEMM's input rows
        let half = |x: u64, n: usize, rows: usize, to: u64| {
            be.launch(
                f.half[split as usize],
                (ew(n / 2), rows as u32),
                256,
                &mut args![x, n as u64, n as u32, to, n as u64, flag],
            )
        };
        let add_bias = |yy: u64, ys: usize, b: u64, n: usize, rows: usize| {
            be.launch(f.add_bias, (ew(n), rows as u32), 256, &mut args![yy, ys as u64, b, n as u32])
        };
        // layer norm of `rows` rows of H from `r0`, modulated, into the input rows from `to`
        let ln_mod = |r0: usize, rows: usize, scale: u64, shift: u64, to: u64| {
            be.launch(
                f.ln_mod[split as usize],
                (rows as u32, 1),
                256,
                &mut args![h + row(r0, d), du, scale, shift, 1e-6f32, to, d as u64, flag],
            )
        };
        let resid = |r0: usize, rows: usize, yy: u64, b: u64, gate: u64| {
            be.launch(f.resid, (ew(d), rows as u32), 256, &mut args![h + row(r0, d), yy, b, gate, du])
        };
        let gelu = |x: u64, n: usize, b: u64, rows: usize, to: u64| {
            be.launch(
                f.gelu[split as usize],
                (ew(n / 2), rows as u32),
                256,
                &mut args![x, n as u64, b, n as u32, to, n as u64, flag],
            )
        };
        let lo = |b: B| if planes == 2 { at(b) } else { 0u64 };
        // queries or keys of `rows` rows of `src` into rows `r0..` of planes of `n` rows a head
        // (`w` 0: no norm)
        let qk = |src: u64, r0: usize, rows: usize, n: usize, b: u64, w: u64, hi: u64, lo: u64| {
            be.launch(
                f.qk,
                (rows as u32, heads as u32),
                32,
                &mut args![src, d as u64, b, w, 0u64, 0u64, hd as u32, n as u32, r0 as u32, 1e-6f32, hi, lo],
            )
        };
        // the attention of the `n` rows whose values start at `v`, over the planes, into `to`
        let attend = |v: u64, n: usize, to: u64| {
            let nk = n.next_multiple_of(64);
            let p = AttP {
                qh: at(B::Qp),
                ql: lo(B::QpL),
                kh: at(B::Kp),
                kl: lo(B::KpL),
                vh: at(B::Vp),
                vl: lo(B::VpL),
                vs: at(B::Vs),
                out: to,
                os: d as u64,
                n: n as u32,
                nk: nk as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                pad: 0,
                qb: 0,
                kb: 0,
            };
            be.launch(
                f.v_scale,
                (heads as u32, 1),
                256,
                &mut args![v, d as u64, 0u32, hd as u32, hd as u32, n as u32, p.vs],
            ) && be.launch(
                f.v_planes,
                (ew(nk / 2), (heads * hd) as u32),
                256,
                &mut args![v, d as u64, 0u32, hd as u32, hd as u32, n as u32, nk as u32, p.vs, p.vh, p.vl],
            ) && be.launch_shm(
                f_attn,
                (n.div_ceil(fq) as u32, heads as u32, 1),
                4 * fq as u32,
                flash_smem(hd, fq, planes),
                &mut args![p],
            )
        };

        // (first row, rows) of the image and of the text stream
        let streams = [(nx, ni), (0, nx)];
        let (qb, kb, vb, mb, ab, a2) = (at(B::Q), at(B::K), at(B::V), at(B::M), at(B::A), at(B::A2));
        let (qp, kp) = (at(B::Qp), at(B::Kp));
        let mut ok = true;
        for (i, b) in blocks.iter().enumerate() {
            if !ok {
                break;
            }
            // Image: shift, scale, gate of the attention, of the MLP, of the second attention;
            // text: of the attention, of the MLP.
            let mo = |s: usize, j: usize| cf(mods + (i * 15 + s * 9 + j) * d);
            let nw = |j: usize| b.norms.map_or(0, |n| cf(n[j]));
            for (s, &(r0, rows)) in streams.iter().enumerate() {
                ok &= ln_mod(r0, rows, mo(s, 1), mo(s, 0), xh + hrow(r0, d));
                for (j, to) in [qb, kb, vb].into_iter().enumerate() {
                    ok &= gemm(&b.qkv[s][j], xh + hrow(r0, d), d, rows, to + row(r0, d), d);
                }
                ok &= qk(qb + row(r0, d), r0, rows, nt, bias(&b.qkv[s][0]), nw(2 * s), qp, lo(B::QpL))
                    && qk(kb + row(r0, d), r0, rows, nt, bias(&b.qkv[s][1]), nw(2 * s + 1), kp, lo(B::KpL))
                    && add_bias(vb + row(r0, d), d, bias(&b.qkv[s][2]), d, rows);
            }
            ok &= attend(vb, nt, ab);
            // The second attention reads the image rows as they still are.
            if let Some((qkv, norms, _)) = &b.attn2 {
                let w2 = |j: usize| norms.map_or(0, |n| cf(n[j]));
                ok &= ln_mod(nx, ni, mo(0, 7), mo(0, 6), xh);
                for (j, to) in [qb, kb, vb].into_iter().enumerate() {
                    ok &= gemm(&qkv[j], xh, d, ni, to, d);
                }
                ok &= qk(qb, 0, ni, ni, bias(&qkv[0]), w2(0), qp, lo(B::QpL))
                    && qk(kb, 0, ni, ni, bias(&qkv[1]), w2(1), kp, lo(B::KpL))
                    && add_bias(vb, d, bias(&qkv[2]), d, ni)
                    && attend(vb, ni, a2);
            }
            // The joint attention's outputs through each stream's projection.
            ok &= half(ab, d, nt, xh)
                && gemm(&b.out, xh + hrow(nx, d), d, ni, y + row(nx, d), d)
                && resid(nx, ni, y + row(nx, d), bias(&b.out), mo(0, 2));
            if let Some((o, _)) = &b.tail {
                ok &= gemm(o, xh, d, nx, y, d) && resid(0, nx, y, bias(o), mo(1, 2));
            }
            if let Some((_, _, o)) = &b.attn2 {
                ok &= half(a2, d, ni, xh) && gemm(o, xh, d, ni, y, d) && resid(nx, ni, y, bias(o), mo(0, 8));
            }
            // The MLPs: each stream's rows from the buffers' start.
            let mlps = [Some(&b.mlp), b.tail.as_ref().map(|t| &t.1)];
            for (s, &(r0, rows)) in streams.iter().enumerate() {
                let Some([up, down]) = mlps[s] else { continue };
                let w = up.n_out as usize;
                ok &= ln_mod(r0, rows, mo(s, 4), mo(s, 3), xh)
                    && gemm(up, xh, d, rows, mb, w)
                    && gelu(mb, w, bias(up), rows, xh)
                    && gemm(down, xh, w, rows, y, d)
                    && resid(r0, rows, y, bias(down), mo(s, 5));
            }
        }
        // The head over the image tokens: (scale, shift).
        let mh = mods + 15 * nb * d;
        let ob = at(B::Out);
        ok = ok && ln_mod(nx, ni, cf(mh), cf(mh + d), xh) && gemm(&proj, xh, d, ni, ob, co) && add_bias(ob, co, bias(&proj), co, ni);
        if !ok {
            unsafe { be.cu.cuCtxSynchronize() };
            return Err(fail());
        }
        out.clear();
        out.resize(ni * co, 0.0);
        let mut over = [0u32];
        if !be.dtoh(out, ob) || unsafe { be.cu.cuMemcpyDtoH_v2(over.as_mut_ptr() as *mut c_void, flag, 4) } != 0 {
            return Err(fail());
        }
        if over[0] != 0 {
            return Err("an activation is outside float16's range".into());
        }
        super::PASSES.fetch_add(1, Relaxed);
        super::PASS_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }
}

impl Sd3Session for CudaFlux {
    fn forward(&mut self, m: &Sd3Model, inp: &Sd3Input, out: &mut Vec<f32>) -> bool {
        match self.run_sd3(m, inp, out) {
            Ok(()) => true,
            Err(why) => {
                if !why.is_empty() {
                    note(&why);
                }
                false
            }
        }
    }
}
