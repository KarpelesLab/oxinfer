//! The `AutoencoderKL` decoder and encoder on CUDA with the activations kept on the device
//! ([`crate::cuda_vae`]): the layers of [`super`] walked over device frames, the convolutions on
//! the tensor cores (bf16-rounded kernels as float16, the activations as pairs of halves), the
//! group norms with float64 statistics and the mid block's attention on the device for aligned
//! frames. Stable Diffusion's, SDXL's, SD 3's and FLUX.1's VAEs
//! and the models that share them all come through here.
//!
//! `OXINFER_SD_VAE_GPU=0` keeps the per-layer path; a pass that cannot run on the device (out of
//! memory, a layer whose rows cannot be read) returns `None` and the host path runs.

use super::{AttnParts, EncParts, PlanSlot, VaeDecoder};
use crate::cuda_vae::{DFrame, Engine, Out, Pass};
use crate::sd::ops::timing;
use crate::sd::unet::Resnet;
use anyhow::Result;

/// The model's engine on the active backend when that is CUDA (made once).
fn engine(slot: &PlanSlot) -> Option<&Engine> {
    // Not while another backend, the per-operation check or exact products are asked for.
    crate::gpu::active()?.as_any()?.downcast_ref::<crate::cuda::CudaBackend>()?;
    if crate::sd::ops::gpu_check::on() || crate::gpu::exact() {
        return None;
    }
    slot.cuda.get_or_init(|| Engine::new("OXINFER_SD_VAE_GPU").map(Box::new)).as_deref()
}

fn resnet<'p>(p: &mut Pass<'p, '_>, r: &Resnet, x: &DFrame<'p>, h: usize, w: usize) -> Result<DFrame<'p>> {
    let (n1, c1, n2, c2, short) = r.vae_parts();
    let a = p.group_norm(&n1.plan_norm(), x, h * w, true)?;
    let b = p.conv(c1, &[Some(&a)], h, w, 1, false, None, Out::Frame)?.0;
    drop(a);
    let a = p.group_norm(&n2.plan_norm(), &b, h * w, true)?;
    drop(b);
    let sc = match short {
        Some(l) => Some(p.linear(l, x, h, w, None, Out::Frame)?),
        None => None,
    };
    Ok(p.conv(c2, &[Some(&a)], h, w, 1, false, Some(sc.as_ref().unwrap_or(x)), Out::Frame)?
        .0)
}

/// `x + o(attention(q, k, v of group_norm(x)))`, one head over the pixels.
fn attention<'p>(p: &mut Pass<'p, '_>, a: AttnParts, x: &DFrame<'p>, h: usize, w: usize) -> Result<DFrame<'p>> {
    let (norm, [q, k, v, o]) = a;
    let (n, c) = (h * w, q.n_out);
    let xn = p.group_norm(&norm.plan_norm(), x, n, false)?;
    let qf = p.linear(q, &xn, h, w, None, Out::Frame)?;
    let kf = p.linear(k, &xn, h, w, None, Out::Frame)?;
    let vf = p.linear(v, &xn, h, w, None, Out::Frame)?;
    drop(xn);
    if n.is_multiple_of(64) && c.is_multiple_of(64) && 4.0 * n as f64 * n as f64 * c as f64 >= 1e8 {
        let af = p.image_attention(&qf, &kf, &vf, n, c)?;
        drop((qf, kf, vf));
        return p.linear(o, &af, h, w, Some(x), Out::Frame);
    }
    let (qh, kh, vh) = (p.download(&qf, n, c)?, p.download(&kf, n, c)?, p.download(&vf, n, c)?);
    drop((qf, kf, vf));
    let att = crate::qwen_vision::attention_chunked(&qh, &kh, &vh, n, 1, c);
    let af = p.upload(&att, c)?;
    p.linear(o, &af, h, w, Some(x), Out::Frame)
}

/// [`VaeDecoder::decode`] after `post_quant_conv`: `z` (`[h w, latent_channels]`) to RGB.
pub(super) fn decode(d: &VaeDecoder, z: &[f32], h: usize, w: usize) -> Option<(Vec<f32>, usize, usize)> {
    decode_on(engine(&d.gpu)?, d, z, h, w)
}

fn decode_on(e: &Engine, d: &VaeDecoder, z: &[f32], h: usize, w: usize) -> Option<(Vec<f32>, usize, usize)> {
    let _t = timing::start(timing::PASS);
    e.pass(|p| {
        let x = p.upload(z, d.conv_in.cin)?;
        let (mut x, mut h, mut w) = p.conv(&d.conv_in, &[Some(&x)], h, w, 1, false, None, Out::Frame)?;
        x = resnet(p, &d.mid1, &x, h, w)?;
        x = attention(p, d.attn.parts(), &x, h, w)?;
        x = resnet(p, &d.mid2, &x, h, w)?;
        for b in &d.ups {
            for r in &b.resnets {
                x = resnet(p, r, &x, h, w)?;
            }
            if let Some(u) = &b.up {
                x = p.conv(u, &[Some(&x)], h, w, 1, true, None, Out::Frame)?.0;
                (h, w) = (2 * h, 2 * w);
            }
        }
        let a = p.group_norm(&d.norm_out.plan_norm(), &x, h * w, true)?;
        drop(x);
        let y = p.conv(&d.conv_out, &[Some(&a)], h, w, 1, false, None, Out::Dense)?.0;
        Ok((p.download(&y, h * w, d.conv_out.cout)?, h, w))
    })
}

/// The encoder's output before any `quant_conv` (`[h w, conv_out channels]`) with its size.
pub(super) fn encode(e: &EncParts, slot: &PlanSlot, rgb: &[f32], h: usize, w: usize) -> Option<(Vec<f32>, usize, usize)> {
    encode_on(engine(slot)?, e, rgb, h, w)
}

fn encode_on(eng: &Engine, e: &EncParts, rgb: &[f32], h: usize, w: usize) -> Option<(Vec<f32>, usize, usize)> {
    let _t = timing::start(timing::PASS);
    eng.pass(|p| {
        let x = p.upload(rgb, e.conv_in.cin)?;
        let (mut x, mut h, mut w) = p.conv(e.conv_in, &[Some(&x)], h, w, 1, false, None, Out::Frame)?;
        for (resnets, down) in &e.downs {
            for r in resnets.iter() {
                x = resnet(p, r, &x, h, w)?;
            }
            if let Some((d, before)) = down {
                // Padding `before` above and left, k - 1 - before below and right, stride 2.
                (x, h, w) = p.conv_padded(d, (*before, d.k - 1 - before), &[Some(&x)], h, w, 2, false, None, Out::Frame)?;
            }
        }
        x = resnet(p, e.mid1, &x, h, w)?;
        if let Some(a) = e.attn {
            x = attention(p, a, &x, h, w)?;
        }
        x = resnet(p, e.mid2, &x, h, w)?;
        let a = p.group_norm(&e.norm_out.plan_norm(), &x, h * w, true)?;
        drop(x);
        let y = p.conv(e.conv_out, &[Some(&a)], h, w, 1, false, None, Out::Dense)?.0;
        Ok((p.download(&y, h * w, e.conv_out.cout)?, h, w))
    })
}

#[cfg(test)]
mod tests {
    use super::super::VaeEncoder;
    use super::*;
    use crate::cuda::CudaBackend;

    fn backend() -> Option<&'static CudaBackend> {
        static B: std::sync::OnceLock<Option<CudaBackend>> = std::sync::OnceLock::new();
        B.get_or_init(|| CudaBackend::new(0).ok()).as_ref()
    }

    /// Two full groups of eight spatial tiles and a tail, two output tiles, and
    /// an odd last group of pixels in the normalization kernel.
    #[test]
    fn norm_then_convolution_handles_tile_tails() {
        let Some(be) = backend() else { return };
        let e = Engine::build(be).unwrap();
        let (h, w, cin, cout) = (17, 67, 32, 128);
        let x: Vec<f32> = (0..h * w * cin).map(|i| (i % 397) as f32 - 173.0).collect();
        let norm = crate::gpu::unet::Norm {
            gamma: &[1.0; 32],
            beta: &[0.0; 32],
            eps: 1e-5,
            groups: 8,
        };
        // Repeat the frame's channels using only the center tap.
        let mut ker = vec![0.0; 9 * cin * cout];
        for c in 0..cout {
            ker[(c * cin + c % cin) * 9 + 4] = 1.0;
        }
        let conv = crate::sd::ops::Conv::from_kernel(&ker, cout, cin, 3, None).unwrap();
        let (a, y) = e
            .pass(|p| {
                let x = p.upload(&x, cin)?;
                let a = p.group_norm(&norm, &x, h * w, true)?;
                let y = p.conv(&conv, &[Some(&a)], h, w, 1, false, None, Out::Frame)?.0;
                Ok((p.download(&a, h * w, cin)?, p.download(&y, h * w, cout)?))
            })
            .unwrap();
        for (x, y) in a.chunks_exact(cin).zip(y.chunks_exact(cout)) {
            for (v, want) in y.iter().zip(x.iter().cycle()) {
                assert!((v - want).abs() < 1e-3, "{v} vs {want}");
            }
        }
    }

    /// The device pass must preserve the per-operation CUDA result bit for bit,
    /// including the final short chunk after the score scratch buffer fills.
    #[test]
    fn image_attention_matches_backend() {
        use crate::gpu::Backend;
        let Some(be) = backend() else { return };
        let e = Engine::build(be).unwrap();
        for (n, c) in [(256, 512), (2112, 64)] {
            let frame = |salt: usize| -> Vec<f32> { (0..n * c).map(|i| ((i * salt) % 1013) as f32 * 0.002 - 1.0).collect() };
            let (q, k, v) = (frame(31), frame(17), frame(83));
            let mut expected = vec![0.0; q.len()];
            assert!(be.attention(&q, &k, &v, n, n, 1, c, false, &mut expected));
            let got = e
                .pass(|p| {
                    let (q, k, v) = (p.upload(&q, c)?, p.upload(&k, c)?, p.upload(&v, c)?);
                    let y = p.image_attention(&q, &k, &v, n, c)?;
                    p.download(&y, n, c)
                })
                .unwrap();
            assert!(got == expected, "attention differs for {n} pixels and {c} channels");
        }
    }

    /// A model can move in memory between requests. Reusing the former address
    /// of a different layer must not reuse that layer's uploaded bias or kernel.
    #[test]
    fn moving_layers_preserves_cuda_filters() {
        let Some(be) = backend() else { return };
        let e = Engine::build(be).unwrap();
        let mut layers = [1.0, 2.0].map(|v| crate::sd::ops::Conv::from_kernel(&[v], 1, 1, 1, Some(vec![v])).unwrap());
        let run = |layer: &crate::sd::ops::Conv| {
            e.run(true, |p| {
                let x = p.upload(&[3.0], 1)?;
                let y = p.conv(layer, &[Some(&x)], 1, 1, 1, false, None, Out::Dense)?.0;
                p.download(&y, 1, 1)
            })
            .unwrap()
        };
        assert_eq!(run(&layers[0]), [4.0]);
        layers.swap(0, 1);
        assert_eq!(run(&layers[0]), [8.0]);
        assert_eq!(run(&layers[1]), [4.0]);
    }

    /// The device's decoder and encoder against the host's on the tiny Stable Diffusion 3.5
    /// release's VAE (group norms, a mid-block attention, ResNets with and without a shortcut
    /// projection, the (0, 1)-padded downsamplers; skipped without an NVIDIA GPU).
    #[test]
    fn stacks_match_host() {
        let Some(be) = backend() else { return };
        let dir = crate::testdir::path("sd-vae-cuda");
        let _ = std::fs::remove_dir_all(&dir);
        crate::sd3::tiny::write_tiny_release(&dir).unwrap();
        let vdir = dir.join("vae");
        let weights = vdir.join("diffusion_pytorch_model.safetensors");
        let dec = VaeDecoder::load(&vdir, &weights).unwrap();
        let enc = VaeEncoder::load(&weights).unwrap().expect("the tiny VAE has an encoder");
        let e = Engine::build(be).unwrap();
        let mut seed = 11u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        let close = |what: &str, dev: &[f32], host: &[f32]| {
            assert_eq!(dev.len(), host.len(), "{what}: size");
            let scale = host.iter().map(|v| v.abs()).sum::<f32>() / host.len() as f32;
            let max = dev.iter().zip(host).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            eprintln!("{what}: max abs {max:.3e} (mean |v| {scale:.3e})");
            assert!(max < 2e-4 * scale.max(1.0), "{what}: {max:.3e} (mean |v| {scale:.3e})");
        };
        // No accelerator is active in the tests: `decode` and `encode_cpu` are the host's.
        let (lh, lw) = (5, 7);
        let z: Vec<f32> = (0..lh * lw * dec.latent_channels).map(|_| rnd()).collect();
        let lat: Vec<f32> = z.iter().map(|&v| (v - dec.shift_factor) * dec.scaling_factor).collect();
        let (host, hh, hw) = dec.decode(&lat, lh, lw);
        let zz: Vec<f32> = lat.iter().map(|&v| v / dec.scaling_factor + dec.shift_factor).collect();
        let (dev, dh, dw) = decode_on(&e, &dec, &zz, lh, lw).expect("the engine declined the decoder");
        assert_eq!((dh, dw), (hh, hw));
        close("decode", &dev, &host);
        let (h, w) = (40, 56);
        let px: Vec<f32> = (0..h * w * 3).map(|_| rnd()).collect();
        let (host, hh, hw) = enc.encode_cpu(&px, h, w);
        let (dev, dh, dw) = encode_on(&e, &enc.parts(), &px, h, w).expect("the engine declined the encoder");
        assert_eq!((dh, dw), (hh, hw));
        close("encode", &dev, &host);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
