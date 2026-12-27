//! The LTX latent upsamplers (`ltx_core.model.upsampler.LatentUpsampler`; LTX-2.5's
//! `latent_upscale_models/`, LTX-2.3's `ltx-2.3-*-upscaler-*` files): the spatial x2 one of the
//! two-stage pipelines (latents doubled in height and width between the two denoising stages),
//! LTX-2.3's spatial x1.5 one (`rational_resampler`, below) and the temporal x2 one (`8 (t - 1) + 1` frames to twice that, minus one latent frame).
//!
//! Over un-normalized latents (the video VAE's per-channel statistics): a 3 x 3 x 3 convolution
//! (zero padding, in time too) to the middle width, group norm (32 groups over all frames), SiLU,
//! residual blocks (convolution, group norm, SiLU, convolution, group norm, SiLU of the sum), the
//! upsampler (spatial: a 3 x 3 convolution per frame to 4x the channels and a 2 x 2 pixel
//! shuffle; temporal: a 3 x 3 x 3 convolution to 2x and a time shuffle, its first frame dropped),
//! as many residual blocks again, a convolution back to the latent channels; normalized again.
//!
//! # The rational resampler
//!
//! `SpatialRationalResampler` (x1.5: `num / den = 3 / 2`) replaces the x2 upsampler per frame by
//! a 3 x 3 convolution to `num^2` times the channels, a `num x num` pixel shuffle (channel
//! `c num^2 + i num + j` to row `i`, column `j` of its pixel), then `BlurDownsample`: the file's
//! fixed 5 x 5 binomial kernel (`[1 4 6 4 1]` squared over 256) per channel, zero padding 2,
//! stride `den`: `h` latent rows become `floor((num h - 1) / den) + 1` (`3 h / 2` for even `h`).
//!
//! With an accelerator's VAE session ([`crate::gpu::dit::LtxVaeSession::upsample`]) the whole
//! upsampler runs there (the rational resampler's too), the group norms' statistics reduced on
//! the device (`OXINFER_LTX_UP_GPU=0`: the CPU path).

use super::vae::{Conv3, TPad, Vid, depth_to_space, drop_first_frame};
use crate::safetensors::ModelFiles;
use crate::sd::ops::Conv;
use anyhow::{Context, Result, bail};

struct GroupNorm {
    w: Vec<f32>,
    b: Vec<f32>,
    groups: usize,
}

impl GroupNorm {
    fn load(f: &ModelFiles, p: &str) -> Result<Self> {
        Ok(Self {
            w: f.f32(&format!("{p}.weight"))?,
            b: f.f32(&format!("{p}.bias"))?,
            groups: 32,
        })
    }

    /// Normalizes `x` in place over each group's channels of every frame and position, then the
    /// affine transform and (with `silu`) SiLU.
    fn apply(&self, x: &mut Vid, silu: bool) {
        let c = x.c;
        let g = c / self.groups;
        let rows = x.data.len() / c;
        let mut sums = vec![(0f64, 0f64); self.groups];
        for r in 0..rows {
            let row = &x.data[r * c..(r + 1) * c];
            for (gi, s) in sums.iter_mut().enumerate() {
                for &v in &row[gi * g..(gi + 1) * g] {
                    s.0 += v as f64;
                    s.1 += (v as f64) * (v as f64);
                }
            }
        }
        let n = (rows * g) as f64;
        let stats: Vec<(f32, f32)> = sums
            .iter()
            .map(|&(s, ss)| {
                let mean = s / n;
                let var = (ss / n - mean * mean).max(0.0);
                (mean as f32, (1.0 / (var + 1e-5).sqrt()) as f32)
            })
            .collect();
        crate::kernels::for_chunks(&mut x.data, c * 64, rows > 64, |_, chunk| {
            for row in chunk.chunks_mut(c) {
                for (ch, v) in row.iter_mut().enumerate() {
                    let (m, inv) = stats[ch / g];
                    let y = (*v - m) * inv * self.w[ch] + self.b[ch];
                    *v = if silu { y / (1.0 + (-y).exp()) } else { y };
                }
            }
        });
    }
}

struct Res {
    c1: Conv3,
    n1: GroupNorm,
    c2: Conv3,
    n2: GroupNorm,
}

impl Res {
    fn forward(&self, x: &Vid) -> Vid {
        let mut h = self.c1.forward_pad(x, TPad::Zero);
        self.n1.apply(&mut h, true);
        let mut h = self.c2.forward_pad(&h, TPad::Zero);
        self.n2.apply(&mut h, false);
        for (a, &b) in h.data.iter_mut().zip(&x.data) {
            let y = *a + b;
            *a = y / (1.0 + (-y).exp());
        }
        h
    }
}

enum Upsampler {
    /// A 3 x 3 convolution per frame to 4x the channels, 2 x 2 pixel shuffle; its kernel also as
    /// bfloat16 `[n_out][ky][kx][cin]` rows and the bias (`n_out` the outputs rounded up to 64)
    /// for the device.
    Spatial(Conv, Vec<u16>, Vec<f32>),
    /// A 3 x 3 x 3 convolution to 2x the channels, time shuffle, first frame dropped.
    Temporal(Conv3),
    /// `SpatialRationalResampler`: a 3 x 3 convolution per frame to `num^2` x the channels, a
    /// `num x num` pixel shuffle, the fixed `k x k` blur (`[k * k]`) at stride `den`; the kernel
    /// and bias for the device as `Spatial`'s.
    Rational {
        conv: Conv,
        wd: Vec<u16>,
        bd: Vec<f32>,
        num: usize,
        den: usize,
        blur: Vec<f32>,
        k: usize,
    },
}

pub struct LatentUpsampler {
    conv_in: Conv3,
    norm_in: GroupNorm,
    pre: Vec<Res>,
    up: Upsampler,
    post: Vec<Res>,
    conv_out: Conv3,
    /// The scale of each axis `(time, height, width)` (the rational resampler's: `[1, 1, 1]`, its
    /// ratio in [`Self::spatial_ratio`]).
    pub scale: [usize; 3],
    /// The spatial ratio `(num, den)`: `(2, 1)` for x2, `(3, 2)` for x1.5, `(1, 1)` temporal.
    pub spatial_ratio: (usize, usize),
}

/// `_rational_for_scale`: the `(num, den)` of a rational resampler's `spatial_scale`.
pub fn rational_for_scale(scale: f64) -> Option<(usize, usize)> {
    [(0.75, (3, 4)), (1.5, (3, 2)), (2.0, (2, 1)), (4.0, (4, 1))]
        .into_iter()
        .find(|(s, _)| *s == scale)
        .map(|(_, r)| r)
}

/// The spatial ratio `(num, den)` of an upsampler file from its `config` metadata alone (no
/// weights read): `(2, 1)` for the x2 upsamplers, the rational one's (`(3, 2)` for x1.5),
/// `(1, 1)` for a temporal one.
pub fn spatial_ratio_of(f: &ModelFiles) -> Result<(usize, usize)> {
    let c: serde_json::Value = crate::config::parse_config(
        f.metadata("config")
            .context("LTX latent upsampler: no `config` metadata")?
            .as_bytes(),
    )?;
    let flag = |k: &str| c.get(k).and_then(|v| v.as_bool()).unwrap_or(false);
    if !flag("spatial_upsample") {
        return Ok((1, 1));
    }
    if !flag("rational_resampler") {
        return Ok((2, 1));
    }
    let s = c.get("spatial_scale").and_then(|v| v.as_f64()).unwrap_or(2.0);
    rational_for_scale(s).with_context(|| format!("LTX latent upsampler: unsupported spatial_scale {s}"))
}

/// Rows of a frame after the rational resampler (`num` up, the blur's stride `den`, padding
/// `k / 2`): `floor((num n + 2 (k / 2) - k) / den) + 1`.
pub fn rational_size(n: usize, num: usize, den: usize, k: usize) -> usize {
    (num * n + 2 * (k / 2) - k) / den + 1
}

fn res_blocks(f: &ModelFiles, p: &str, n: usize) -> Result<Vec<Res>> {
    (0..n)
        .map(|i| {
            Ok(Res {
                c1: Conv3::load(f, &format!("{p}.{i}.conv1"))?,
                n1: GroupNorm::load(f, &format!("{p}.{i}.norm1"))?,
                c2: Conv3::load(f, &format!("{p}.{i}.conv2"))?,
                n2: GroupNorm::load(f, &format!("{p}.{i}.norm2"))?,
            })
        })
        .collect()
}

impl LatentUpsampler {
    pub fn load(f: &ModelFiles) -> Result<Self> {
        let c: serde_json::Value = crate::config::parse_config(
            f.metadata("config")
                .context("LTX latent upsampler: no `config` metadata")?
                .as_bytes(),
        )?;
        let flag = |k: &str| c.get(k).and_then(|v| v.as_bool()).unwrap_or(false);
        let n = c.get("num_blocks_per_stage").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
        if c.get("dims").and_then(|v| v.as_u64()).unwrap_or(3) != 3 {
            bail!("LTX latent upsampler: only 3-D upsamplers are supported");
        }
        let (spatial, temporal) = (flag("spatial_upsample"), flag("temporal_upsample"));
        let (up, scale) = match (spatial, temporal) {
            (true, false) if flag("rational_resampler") => {
                let s = c.get("spatial_scale").and_then(|v| v.as_f64()).unwrap_or(2.0);
                let (num, den) = rational_for_scale(s).with_context(|| format!("LTX latent upsampler: unsupported spatial_scale {s}"))?;
                let wn = "upsampler.conv.weight";
                let i = f.info(wn).with_context(|| format!("missing tensor {wn}"))?;
                let [cout, cin, 3, 3] = i.shape[..] else {
                    bail!("{wn}: {:?}", i.shape);
                };
                if cout != num * num * cin {
                    bail!(
                        "{wn}: {:?}, expected {} outputs for a x{num} pixel shuffle",
                        i.shape,
                        num * num * cin
                    );
                }
                let (kw, kb) = (f.f32(wn)?, f.f32("upsampler.conv.bias")?);
                let (wd, bd) = device_rows(&kw, &kb, cout, cin);
                let conv = Conv::from_kernel(&kw, cout, cin, 3, Some(kb))?;
                // The fixed blur: the file's buffer when it has one (`BlurDownsample.kernel`), else
                // the binomial kernel it holds.
                let (blur, k) = if f.has("upsampler.blur_down.kernel") {
                    let b = f.f32("upsampler.blur_down.kernel")?;
                    let k = (b.len() as f64).sqrt() as usize;
                    if k * k != b.len() || k.is_multiple_of(2) {
                        bail!("upsampler.blur_down.kernel: {} values, not an odd square", b.len());
                    }
                    (b, k)
                } else {
                    let row = [1f32, 4.0, 6.0, 4.0, 1.0];
                    ((0..25).map(|i| row[i / 5] * row[i % 5] / 256.0).collect(), 5)
                };
                (
                    Upsampler::Rational {
                        conv,
                        wd,
                        bd,
                        num,
                        den,
                        blur,
                        k,
                    },
                    [1, 1, 1],
                )
            }
            (true, false) => {
                let wn = "upsampler.0.weight";
                let i = f.info(wn).with_context(|| format!("missing tensor {wn}"))?;
                let [cout, cin, 3, 3] = i.shape[..] else {
                    bail!("{wn}: {:?}", i.shape);
                };
                let (k, b) = (f.f32(wn)?, f.f32("upsampler.0.bias")?);
                let (wd, bd) = device_rows(&k, &b, cout, cin);
                let conv = Conv::from_kernel(&k, cout, cin, 3, Some(b))?;
                (Upsampler::Spatial(conv, wd, bd), [1, 2, 2])
            }
            (false, true) => (Upsampler::Temporal(Conv3::load(f, "upsampler.0")?), [2, 1, 1]),
            _ => bail!("LTX latent upsampler: spatial and temporal at once is not supported"),
        };
        Ok(Self {
            conv_in: Conv3::load(f, "initial_conv")?,
            norm_in: GroupNorm::load(f, "initial_norm")?,
            pre: res_blocks(f, "res_blocks", n)?,
            post: res_blocks(f, "post_upsample_res_blocks", n)?,
            spatial_ratio: match &up {
                Upsampler::Spatial(..) => (2, 1),
                Upsampler::Temporal(_) => (1, 1),
                Upsampler::Rational { num, den, .. } => (*num, *den),
            },
            conv_out: Conv3::load(f, "final_conv")?,
            up,
            scale,
        })
    }

    /// Upsamples un-normalized latents (frames of `[h * w, c]` rows): on the accelerator when
    /// there is one, else on the CPU.
    pub fn forward(&self, x: &Vid) -> Vid {
        let dev = std::env::var("OXINFER_LTX_UP_GPU")
            .map_or(true, |v| v != "0")
            .then(|| self.forward_device(x))
            .flatten();
        super::prof::ran(dev.is_some());
        dev.unwrap_or_else(|| self.forward_cpu(x))
    }

    /// The whole upsampler on the accelerator's VAE session; None when there is none or it
    /// declined.
    pub fn forward_device(&self, x: &Vid) -> Option<Vid> {
        use crate::gpu::dit::{LtxGroupNorm, LtxRational, LtxUpRes, LtxUpsampler, LtxVaeConv};
        let mut s = crate::gpu::active()?.ltx_vae_session()?;
        fn conv(c: &Conv3) -> LtxVaeConv<'_> {
            LtxVaeConv {
                w: &c.w,
                bias: &c.bias,
                cin: c.cin,
                cout: c.cout,
            }
        }
        fn norm(n: &GroupNorm) -> LtxGroupNorm<'_> {
            LtxGroupNorm {
                w: &n.w,
                b: &n.b,
                groups: n.groups,
            }
        }
        fn res(rs: &[Res]) -> Vec<LtxUpRes<'_>> {
            rs.iter()
                .map(|r| LtxUpRes {
                    c1: conv(&r.c1),
                    n1: norm(&r.n1),
                    c2: conv(&r.c2),
                    n2: norm(&r.n2),
                })
                .collect()
        }
        let (up, spatial, rational) = match &self.up {
            Upsampler::Rational {
                conv: c,
                wd,
                bd,
                num,
                den,
                blur,
                k,
            } => (
                LtxVaeConv {
                    w: wd,
                    bias: bd,
                    cin: c.cin,
                    cout: c.cout,
                },
                true,
                Some(LtxRational {
                    num: *num,
                    den: *den,
                    k: *k,
                    blur,
                }),
            ),
            Upsampler::Spatial(c, w, b) => (
                LtxVaeConv {
                    w,
                    bias: b,
                    cin: c.cin,
                    cout: c.cout,
                },
                true,
                None,
            ),
            Upsampler::Temporal(c) => (conv(c), false, None),
        };
        let (t, h, w) = match (&rational, spatial) {
            (Some(r), _) => (x.t, rational_size(x.h, r.num, r.den, r.k), rational_size(x.w, r.num, r.den, r.k)),
            (None, true) => (x.t, 2 * x.h, 2 * x.w),
            (None, false) => (2 * x.t - 1, x.h, x.w),
        };
        let m = LtxUpsampler {
            conv_in: conv(&self.conv_in),
            norm_in: norm(&self.norm_in),
            pre: res(&self.pre),
            up,
            spatial,
            rational,
            post: res(&self.post),
            conv_out: conv(&self.conv_out),
        };
        let mut out = Vec::new();
        if !s.upsample(&m, &x.data, x.t, x.h, x.w, &mut out, &mut |_, _| {}) {
            return None;
        }
        let c = self.conv_out.cout;
        (out.len() == t * h * w * c).then_some(Vid { t, h, w, c, data: out })
    }

    /// The upsampler on the CPU kernels.
    pub fn forward_cpu(&self, x: &Vid) -> Vid {
        let mut h = self.conv_in.forward_pad(x, TPad::Zero);
        self.norm_in.apply(&mut h, true);
        for r in &self.pre {
            h = r.forward(&h);
        }
        h = match &self.up {
            Upsampler::Spatial(conv, ..) => {
                let mut out = Vid::new(h.t, 2 * h.h, 2 * h.w, h.c);
                let n = out.h * out.w * out.c;
                for f in 0..h.t {
                    let fr = &h.data[f * h.h * h.w * h.c..(f + 1) * h.h * h.w * h.c];
                    let (y, _, _) = conv.forward(fr, h.h, h.w, 1);
                    let y = Vid {
                        t: 1,
                        h: h.h,
                        w: h.w,
                        c: conv.cout,
                        data: y,
                    };
                    let s = depth_to_space(&y, [1, 2, 2]);
                    out.data[f * n..(f + 1) * n].copy_from_slice(&s.data);
                }
                out
            }
            Upsampler::Temporal(conv) => {
                let y = conv.forward_pad(&h, TPad::Zero);
                let mut y = depth_to_space(&y, [2, 1, 1]);
                drop_first_frame(&mut y);
                y
            }
            Upsampler::Rational {
                conv, num, den, blur, k, ..
            } => {
                let (n, d, k) = (*num, *den, *k);
                let (oh, ow) = (rational_size(h.h, n, d, k), rational_size(h.w, n, d, k));
                let mut out = Vid::new(h.t, oh, ow, h.c);
                let fs = h.h * h.w * h.c;
                for f in 0..h.t {
                    let (y, _, _) = conv.forward(&h.data[f * fs..(f + 1) * fs], h.h, h.w, 1);
                    let y = Vid {
                        t: 1,
                        h: h.h,
                        w: h.w,
                        c: conv.cout,
                        data: y,
                    };
                    let s = depth_to_space(&y, [1, n, n]);
                    let o = oh * ow * h.c;
                    blur_down(&s.data, s.h, s.w, s.c, blur, k, d, &mut out.data[f * o..(f + 1) * o]);
                }
                out
            }
        };
        for r in &self.post {
            h = r.forward(&h);
        }
        self.conv_out.forward_pad(&h, TPad::Zero)
    }
}

/// A 3 x 3 kernel (`[cout][cin][3][3]`) and its bias as the device's bfloat16
/// `[n_out][ky][kx][cin]` rows and biases (`n_out` the outputs rounded up to 64, zero past them).
fn device_rows(k: &[f32], b: &[f32], cout: usize, cin: usize) -> (Vec<u16>, Vec<f32>) {
    let rows = cout.next_multiple_of(64);
    let mut wd = vec![0u16; rows * 9 * cin];
    for (o, row) in wd.chunks_mut(9 * cin).take(cout).enumerate() {
        for c in 0..cin {
            for t in 0..9 {
                row[t * cin + c] = half::bf16::from_f32(k[(o * cin + c) * 9 + t]).to_bits();
            }
        }
    }
    let mut bd = b.to_vec();
    bd.resize(rows, 0.0);
    (wd, bd)
}

/// `BlurDownsample._apply_2d` on one frame (`[h, w, c]` rows): every channel convolved with the
/// `k x k` kernel `blur` at stride `s`, zero padding `k / 2`, into `out` (`[oh, ow, c]`).
#[allow(clippy::too_many_arguments)]
fn blur_down(x: &[f32], h: usize, w: usize, c: usize, blur: &[f32], k: usize, s: usize, out: &mut [f32]) {
    let p = k / 2;
    let ow = rational_size_raw(w, k, s);
    crate::kernels::for_chunks(out, ow * c, true, |oy, row| {
        for (ox, o) in row.chunks_mut(c).enumerate() {
            o.fill(0.0);
            for ky in 0..k {
                let Some(iy) = (oy * s + ky).checked_sub(p).filter(|&v| v < h) else {
                    continue;
                };
                for kx in 0..k {
                    let Some(ix) = (ox * s + kx).checked_sub(p).filter(|&v| v < w) else {
                        continue;
                    };
                    let wv = blur[ky * k + kx];
                    let src = &x[(iy * w + ix) * c..(iy * w + ix + 1) * c];
                    o.iter_mut().zip(src).for_each(|(a, &b)| *a += wv * b);
                }
            }
        }
    });
}

/// Outputs of a `k`-tap convolution at stride `s` with padding `k / 2` over `n` inputs.
fn rational_size_raw(n: usize, k: usize, s: usize) -> usize {
    (n + 2 * (k / 2) - k) / s + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rational resampler's geometry and blur against a direct evaluation of the
    /// reference's ops (pixel shuffle, then `F.conv2d(stride=2, padding=2, groups=c)`).
    #[test]
    fn rational_blur() {
        assert_eq!(rational_for_scale(1.5), Some((3, 2)));
        assert_eq!(rational_for_scale(1.25), None);
        // x1.5 of even sides: 3 n / 2; odd sides round up.
        assert_eq!(rational_size(8, 3, 2, 5), 12);
        assert_eq!(rational_size(12, 3, 2, 5), 18);
        assert_eq!(rational_size(5, 3, 2, 5), 8);
        assert_eq!(rational_size(4, 2, 1, 5), 8);
        let (h, w, c) = (6, 9, 3);
        let x: Vec<f32> = (0..h * w * c).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
        let row = [1f32, 4.0, 6.0, 4.0, 1.0];
        let blur: Vec<f32> = (0..25).map(|i| row[i / 5] * row[i % 5] / 256.0).collect();
        let (oh, ow) = (rational_size_raw(h, 5, 2), rational_size_raw(w, 5, 2));
        assert_eq!((oh, ow), (3, 5));
        let mut out = vec![0f32; oh * ow * c];
        blur_down(&x, h, w, c, &blur, 5, 2, &mut out);
        for oy in 0..oh {
            for ox in 0..ow {
                for ch in 0..c {
                    let mut want = 0f64;
                    for ky in 0..5i64 {
                        for kx in 0..5i64 {
                            let (iy, ix) = (oy as i64 * 2 + ky - 2, ox as i64 * 2 + kx - 2);
                            if (0..h as i64).contains(&iy) && (0..w as i64).contains(&ix) {
                                want += blur[(ky * 5 + kx) as usize] as f64 * x[((iy as usize * w + ix as usize) * c) + ch] as f64;
                            }
                        }
                    }
                    let got = out[(oy * ow + ox) * c + ch] as f64;
                    assert!((got - want).abs() < 1e-5, "({oy}, {ox}, {ch}): {got} vs {want}");
                }
            }
        }
    }
}
