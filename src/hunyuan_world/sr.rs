//! Panoramic 2x super-resolution with RealESRGAN_x2plus.
//!
//! Wrap one quarter of the panorama on either side before the RRDBNet,
//! then crop away the extension after reconstruction. The model packs 2x2
//! RGB pixels, processes the feature map at half resolution, and performs
//! two rounds of nearest-neighbour upsampling followed by convolution.

use crate::kernels::{axpy, for_chunks};
use crate::sd::ops::{Conv, Tensors, upsample2x};
use crate::video::RgbImage;
use anyhow::{Context, Result, bail, ensure};
use std::path::{Path, PathBuf};

/// Resolve a local checkpoint or fetch xinntao's original release into
/// the oxinfer cache with `"auto"`. Offline mode uses the cache only.
pub fn resolve(spec: &str, cache: Option<&Path>) -> Result<PathBuf> {
    if spec != "auto" {
        let file = Path::new(spec);
        ensure!(file.is_file(), "{spec}: expected a local RealESRGAN_x2plus.pth or auto");
        return Ok(file.to_path_buf());
    }
    #[cfg(feature = "hf")]
    {
        use purecrypto::hash::{Digest, Sha256};
        const NAME: &str = "RealESRGAN_x2plus.pth";
        const URL: &str = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth";
        const SHA256: &str = "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb";
        let dir = cache
            .map_or_else(crate::hf::cache_root, Path::to_path_buf)
            .join("xinntao--Real-ESRGAN");
        let path = crate::hf::fetch_url("xinntao/Real-ESRGAN", &dir, NAME, URL)?;
        let sum: String = Sha256::digest(&crate::fsx::read(&path)?)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        ensure!(sum == SHA256, "{}: unexpected SHA-256 {sum}, expected {SHA256}", path.display());
        Ok(path)
    }
    #[cfg(not(feature = "hf"))]
    {
        let _ = cache;
        bail!("downloading RealESRGAN_x2plus needs the hf feature, or supply the local .pth path");
    }
}

const FEATURES: usize = 64;
const GROWTH: usize = 32;
const BLOCKS: usize = 23;

struct Dense([Conv; 5]);

/// RealESRGAN_x2plus, with 23 residual-in-residual dense blocks.
pub struct Upsampler {
    first: Conv,
    blocks: Vec<[Dense; 3]>,
    body: Conv,
    up: [Conv; 2],
    hr: Conv,
    last: Conv,
}

impl Upsampler {
    /// Read an original PyTorch checkpoint (data only) or a safetensors
    /// file with the same keys. Prefer the moving-average parameters.
    pub fn load(path: &Path) -> Result<Self> {
        let mut t = Tensors::open(path).with_context(|| format!("RealESRGAN_x2plus {}", path.display()))?;
        t.set_split_f32(true);
        let prefix = ["params_ema.", "params.", ""]
            .into_iter()
            .find(|p| t.has(&format!("{p}conv_first.weight")))
            .context("not a RealESRGAN_x2plus checkpoint (missing conv_first.weight)")?;
        let layer = |name: &str, cin, cout| -> Result<Conv> {
            let name = format!("{prefix}{name}");
            let shape = t.shape(&format!("{name}.weight"))?;
            ensure!(
                shape == [cout, cin, 3, 3] && t.shape(&format!("{name}.bias"))? == [cout],
                "RealESRGAN_x2plus: expected {name} to have [{cout}, {cin}, 3, 3] weights and [{cout}] bias, got weights {shape:?}"
            );
            Conv::load(&t, &name)
        };
        let first = layer("conv_first", 12, FEATURES)?;
        ensure!(
            !t.has(&format!("{prefix}body.{BLOCKS}.rdb1.conv1.weight")),
            "expected {BLOCKS} RealESRGAN blocks"
        );
        let dense = |i, j| -> Result<Dense> {
            let conv = |k: usize| {
                layer(
                    &format!("body.{i}.rdb{j}.conv{k}"),
                    FEATURES + (k - 1) * GROWTH,
                    if k == 5 { FEATURES } else { GROWTH },
                )
            };
            Ok(Dense([conv(1)?, conv(2)?, conv(3)?, conv(4)?, conv(5)?]))
        };
        let blocks = (0..BLOCKS)
            .map(|i| Ok([dense(i, 1)?, dense(i, 2)?, dense(i, 3)?]))
            .collect::<Result<_>>()?;
        Ok(Self {
            first,
            blocks,
            body: layer("conv_body", FEATURES, FEATURES)?,
            up: [layer("conv_up1", FEATURES, FEATURES)?, layer("conv_up2", FEATURES, FEATURES)?],
            hr: layer("conv_hr", FEATURES, FEATURES)?,
            last: layer("conv_last", FEATURES, 3)?,
        })
    }

    /// Return an RGB8 panorama with both dimensions doubled.
    pub fn upscale(&self, image: &RgbImage) -> Result<RgbImage> {
        let (w, h) = (image.width, image.height);
        let (packed, ph, pw) = pack(image)?;
        let mut features = self.first.forward(&packed, ph, pw, 1).0;
        drop(packed);
        // The default 1920x960 panorama fits a single strip. Bound the
        // wide dense-block intermediates for larger maps.
        let rows = (768 * 1024 / pw).max(64).min(ph);
        let x = self.trunk(&features, pw, rows);
        crate::kernels::add_inplace(&mut features, &self.body.forward(&x, ph, pw, 1).0);
        drop(x);
        Ok(self.reconstruct(&features, pw, 2 * h, 2 * w, 512))
    }

    fn trunk(&self, features: &[f32], w: usize, rows: usize) -> Vec<f32> {
        // A group has 3 x 5 convolutions, each expanding the receptive
        // field by one pixel per side. Reassemble after each group so
        // even a 23-group model needs only 15 extra rows on either side.
        const BORDER: usize = 15;
        let stride = w * FEATURES;
        let h = features.len() / stride;
        let max_strip = h.min(rows + 2 * BORDER);
        let mut scratch = Scratch::new(w * max_strip);
        let mut strip = if rows >= h { Vec::new() } else { vec![0.; max_strip * stride] };
        let mut x = features.to_vec();
        let mut next = vec![0.; x.len()];
        for group in &self.blocks {
            for y in (0..h).step_by(rows) {
                let end = (y + rows).min(h);
                let a = y.saturating_sub(BORDER);
                let b = (end + BORDER).min(h);
                let out = &mut next[y * stride..end * stride];
                out.copy_from_slice(&x[y * stride..end * stride]);
                let input = if rows >= h {
                    &mut x[..]
                } else {
                    let tmp = &mut strip[..(b - a) * stride];
                    tmp.copy_from_slice(&x[a * stride..b * stride]);
                    tmp
                };
                for dense in group {
                    dense.apply(input, b - a, w, &mut scratch);
                }
                residual(out, &input[(y - a) * stride..(end - a) * stride]);
            }
            std::mem::swap(&mut x, &mut next);
        }
        x
    }

    // Work on output tiles, skipping the wrapped margins. Each tile needs
    // three neighbouring pixels at 4x feature resolution and one more at
    // 2x. Two extra feature pixels on each side cover the entire dependency.
    fn reconstruct(&self, features: &[f32], pw: usize, height: usize, width: usize, tile: usize) -> RgbImage {
        let ph = features.len() / (pw * FEATURES);
        let pad = 2 * ((width / 2) / 4);
        let mut data = vec![0; width * height * 3];
        for y in (0..height).step_by(tile) {
            let th = tile.min(height - y);
            let a = (y / 4).saturating_sub(2);
            let b = ((y + th).div_ceil(4) + 2).min(ph);
            for x in (0..width).step_by(tile) {
                let tw = tile.min(width - x);
                let start = x + pad;
                let l = (start / 4).saturating_sub(2);
                let r = ((start + tw).div_ceil(4) + 2).min(pw);
                let (mut h, mut w) = (b - a, r - l);
                let mut input = Vec::with_capacity(h * w * FEATURES);
                for row in features[a * pw * FEATURES..b * pw * FEATURES].chunks_exact(pw * FEATURES) {
                    input.extend_from_slice(&row[l * FEATURES..r * FEATURES]);
                }
                for conv in &self.up {
                    let bigger = upsample2x(&input, h, w, FEATURES);
                    (h, w) = (2 * h, 2 * w);
                    input = conv.forward(&bigger, h, w, 1).0;
                    leaky(&mut input);
                }
                let mut high = self.hr.forward(&input, h, w, 1).0;
                drop(input);
                leaky(&mut high);
                let out = self.last.forward(&high, h, w, 1).0;
                for dy in 0..th {
                    let offset = ((dy + y - 4 * a) * w + start - 4 * l) * 3;
                    let dest = ((dy + y) * width + x) * 3;
                    for (byte, &v) in data[dest..dest + tw * 3].iter_mut().zip(&out[offset..]) {
                        *byte = (v * 255.).round_ties_even() as u8;
                    }
                }
            }
        }
        RgbImage { width, height, data }
    }
}

// Reflection-pad the bottom/right to even dimensions after wrapping.
// Pixel-unshuffle layout per site is [RGB channel, dy, dx].
fn pack(image: &RgbImage) -> Result<(Vec<f32>, usize, usize)> {
    let (w, h) = (image.width, image.height);
    if w < 2 || h < 2 || w.checked_mul(h).and_then(|n| n.checked_mul(3)) != Some(image.data.len()) {
        bail!("RealESRGAN_x2plus expects packed RGB8 of at least 2x2");
    }
    let pad = w / 4;
    let wrapped = w + 2 * pad;
    let (ph, pw) = (h.div_ceil(2), wrapped.div_ceil(2));
    // Even the largest individual feature map must fit in a slice.
    pw.checked_mul(ph)
        .and_then(|sites| sites.checked_mul((FEATURES + 4 * GROWTH) * size_of::<f32>()))
        .filter(|&n| n <= isize::MAX as usize)
        .context("RealESRGAN image too large")?;
    let mut packed = vec![0.; ph * pw * 12];
    let reflect = |i, n| if i == n { n - 2 } else { i };
    for_chunks(&mut packed, pw * 12, true, |y, row| {
        for (x, p) in row.as_chunks_mut::<12>().0.iter_mut().enumerate() {
            for dy in 0..2 {
                let iy = reflect(2 * y + dy, h);
                for dx in 0..2 {
                    let ix = (reflect(2 * x + dx, wrapped) + w - pad) % w;
                    let pixel = (iy * w + ix) * 3;
                    for c in 0..3 {
                        p[c * 4 + dy * 2 + dx] = image.data[pixel + c] as f32 / 255.;
                    }
                }
            }
        }
    });
    Ok((packed, ph, pw))
}

fn residual(x: &mut [f32], branch: &[f32]) {
    const N: usize = 16384;
    for_chunks(x, N, true, |i, r| axpy(r, 0.2, &branch[i * N..][..r.len()]));
}

fn leaky(x: &mut [f32]) {
    for_chunks(x, 16384, true, |_, r| {
        for v in r {
            *v = v.max(0.2 * *v);
        }
    });
}

struct Scratch {
    a: Vec<f32>,
    b: Vec<f32>,
}

impl Scratch {
    // Four appends to alternating buffers end at 192 and 160 channels.
    fn new(n: usize) -> Self {
        Self {
            a: vec![0.; n * (FEATURES + 4 * GROWTH)],
            b: vec![0.; n * (FEATURES + 3 * GROWTH)],
        }
    }
}

impl Dense {
    fn apply(&self, x: &mut [f32], h: usize, w: usize, s: &mut Scratch) {
        let n = h * w;
        for (i, layer) in self.0[..4].iter().enumerate() {
            let input: &[f32] = if i == 0 { x } else { &s.a[..n * layer.cin] };
            let extra = layer.forward(input, h, w, 1).0;
            let c = layer.cin + GROWTH;
            // Concatenate the new channels and apply their activation in the same pass.
            for_chunks(&mut s.b[..n * c], 128 * c, true, |j, r| {
                for (k, px) in r.chunks_exact_mut(c).enumerate() {
                    let p = j * 128 + k;
                    let (left, right) = px.split_at_mut(layer.cin);
                    left.copy_from_slice(&input[p * layer.cin..][..layer.cin]);
                    for (v, &z) in right.iter_mut().zip(&extra[p * GROWTH..]) {
                        *v = z.max(0.2 * z);
                    }
                }
            });
            std::mem::swap(&mut s.a, &mut s.b);
        }
        let last = &self.0[4];
        let branch = last.forward(&s.a[..n * last.cin], h, w, 1).0;
        residual(x, &branch);
    }
}

#[cfg(test)]
mod tests;
