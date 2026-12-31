//! TAEH3, Ollin Boer Bohan's compact H3 video autoencoder (madebyollin/taehv).
//! Takes the same normalized, 24-channel video latents as MiniMax-H3. A
//! different network from the release VAE, intended for fast previews.
//!
//! No input-sized sequence of hidden states. Each residual block remembers
//! one frame, and the decoder discards the three prefix frames *after* the
//! recurrent layers, without resetting those layers between chunks.

use crate::safetensors::ModelFiles;
use crate::sd::ops::{Conv, upsample2x};
use anyhow::{Context, Result, ensure};
use std::path::Path;

const C: usize = 24;
const PATCH: usize = 16;
const CHUNK: usize = 17;
const TOKENS: usize = 5;

struct Block {
    first: Conv,
    middle: Conv,
    last: Conv,
}

struct Stage {
    blocks: Vec<Block>,
    temporal: Conv,
    spatial: Conv,
}

struct Network {
    input: Conv,
    stages: Vec<Stage>,
    output: Conv,
}

fn layer(files: &ModelFiles, prefix: &str, cin: usize, cout: usize, k: usize, bias: bool) -> Result<Conv> {
    let name = format!("{prefix}.weight");
    let shape = &files.info(&name).with_context(|| format!("TAEH3: missing {name}"))?.shape;
    ensure!(
        *shape == [cout, cin, k, k],
        "TAEH3: {name} has shape {shape:?}, expected [{cout}, {cin}, {k}, {k}]"
    );
    let bias = if bias {
        let key = format!("{prefix}.bias");
        ensure!(
            files.info(&key).is_some_and(|i| i.shape == [cout]),
            "TAEH3: expected [{cout}] in {key}"
        );
        Some(files.f32(&key)?)
    } else {
        None
    };
    // The stored fp16 kernels fit exactly. A second rounding to bfloat16
    // here would propagate through every successive memory block.
    Conv::from_f32(&files.f32(&name)?, cout, cin, k, bias)
}

impl Network {
    fn load(files: &ModelFiles, decode: bool) -> Result<Self> {
        let prefix = if decode { "decoder" } else { "encoder" };
        let conv = |i, cin, cout, bias| layer(files, &format!("{prefix}.{i}"), cin, cout, 3, bias);
        let mut stages = Vec::with_capacity(3);
        for i in 0..3 {
            let (base, width, next, pool, split) = if decode {
                (3 + 6 * i, 256 >> i, (128 >> i).max(64), 7 + 6 * i, i > 0)
            } else {
                (4 + 5 * i, 64, 64, 2 + 5 * i, i < 2)
            };
            let mut blocks = Vec::with_capacity(3);
            for j in base..base + 3 {
                let part = |at, cin| layer(files, &format!("{prefix}.{j}.conv.{at}"), cin, width, 3, true);
                blocks.push(Block {
                    first: part(0, 2 * width)?,
                    middle: part(2, width)?,
                    last: part(4, width)?,
                });
            }
            let n = if split { width * 2 } else { width };
            let (cin, cout) = if decode { (width, n) } else { (n, width) };
            stages.push(Stage {
                blocks,
                temporal: layer(files, &format!("{prefix}.{pool}.conv"), cin, cout, 1, false)?,
                spatial: conv(pool + 1, width, next, false)?,
            });
        }
        Ok(Self {
            input: if decode { conv(1, C, 256, true)? } else { conv(0, 12, 64, true)? },
            output: if decode { conv(22, 64, 12, true)? } else { conv(17, 64, C, true)? },
            stages,
        })
    }
}

type Size = (usize, usize);

#[derive(Clone, Copy, PartialEq)]
enum Scale {
    Same,
    Up,
    Down,
    Split,
}

/// CPU frames are interleaved pixels. The device path retains the same
/// layout, padding channels for the accelerator's matrix tiles.
trait Backend {
    type Frame;
    fn put(&self, data: Vec<f32>, channels: usize) -> Result<Self::Frame>;
    fn get(&self, x: Self::Frame, pixels: usize, channels: usize) -> Result<Vec<f32>>;
    fn split(&self, x: Self::Frame, channels: usize) -> [Self::Frame; 2];
    fn conv(
        &mut self,
        layer: &Conv,
        inputs: &[Option<&Self::Frame>],
        size: Size,
        scale: Scale,
        add: Option<&Self::Frame>,
        relu: bool,
    ) -> Result<Self::Frame>;
}

struct Host;
impl Backend for Host {
    type Frame = Vec<f32>;
    fn put(&self, data: Vec<f32>, _: usize) -> Result<Self::Frame> {
        Ok(data)
    }
    fn get(&self, x: Self::Frame, _: usize, _: usize) -> Result<Self::Frame> {
        Ok(x)
    }

    fn split(&self, x: Self::Frame, channels: usize) -> [Self::Frame; 2] {
        let (mut a, mut b) = (Vec::with_capacity(x.len() / 2), Vec::with_capacity(x.len() / 2));
        for px in x.chunks_exact(2 * channels) {
            a.extend_from_slice(&px[..channels]);
            b.extend_from_slice(&px[channels..]);
        }
        [a, b]
    }

    fn conv(
        &mut self,
        layer: &Conv,
        inputs: &[Option<&Self::Frame>],
        (h, w): Size,
        scale: Scale,
        add: Option<&Self::Frame>,
        relu: bool,
    ) -> Result<Self::Frame> {
        let first = inputs[0].unwrap();
        let joined;
        let (x, h, w) = if inputs.len() == 2 {
            let c = layer.cin / 2;
            let mut both = vec![0.; first.len() * 2];
            for (dst, src) in both.chunks_exact_mut(2 * c).zip(first.chunks_exact(c)) {
                dst[..c].copy_from_slice(src);
            }
            if let Some(other) = inputs[1] {
                for (dst, src) in both.chunks_exact_mut(2 * c).zip(other.chunks_exact(c)) {
                    dst[c..].copy_from_slice(src);
                }
            }
            joined = both;
            (&joined, h, w)
        } else if scale == Scale::Up {
            joined = upsample2x(first, h, w, layer.cin);
            (&joined, h * 2, w * 2)
        } else {
            (first, h, w)
        };
        let (mut y, _, _) = layer.forward(x, h, w, if scale == Scale::Down { 2 } else { 1 });
        if let Some(skip) = add {
            crate::kernels::add_inplace(&mut y, skip);
        }
        if relu {
            y.iter_mut().for_each(|v| *v = v.max(0.));
        }
        Ok(y)
    }
}

impl Stage {
    fn residuals<B: Backend>(&self, be: &mut B, mut x: B::Frame, memory: &mut [Option<B::Frame>], size: Size) -> Result<B::Frame> {
        for (block, past) in self.blocks.iter().zip(memory) {
            let a = be.conv(&block.first, &[Some(&x), past.as_ref()], size, Scale::Same, None, true)?;
            let b = be.conv(&block.middle, &[Some(&a)], size, Scale::Same, None, true)?;
            let y = be.conv(&block.last, &[Some(&b)], size, Scale::Same, Some(&x), true)?;
            *past = Some(x);
            x = y;
        }
        Ok(x)
    }
}

/// H3's final two tokens produce five frames. A complete five-token group
/// produces seventeen, with the same three-frame prefix to be skipped.
pub fn frame_count(tokens: usize) -> Result<usize> {
    if tokens == 1 {
        return Ok(1);
    }
    ensure!(tokens % TOKENS == 2, "TAEH3 expects 5n+2 latent frames, got {tokens}");
    (tokens / TOKENS)
        .checked_mul(CHUNK)
        .and_then(|x| x.checked_add(5))
        .context("TAEH3: too many frames")
}

fn encoded_tokens(n: usize) -> Result<usize> {
    ensure!(n > 0, "TAEH3: no input frames");
    Ok(if n == 1 { 1 } else { n.div_ceil(CHUNK) * TOKENS - 3 })
}

fn check_plane(h: usize, w: usize) -> Result<usize> {
    ensure!(
        h != 0 && w != 0 && h <= 4096 / PATCH && w <= 4096 / PATCH,
        "TAEH3: invalid latent canvas {w}x{h}"
    );
    Ok(h * w)
}

// PixelShuffle(2) of twelve channels into interleaved RGB8.
fn pixels(x: &[f32], width: usize) -> Vec<u8> {
    let mut rgb = vec![0; x.len()];
    for (i, v) in x.as_chunks::<12>().0.iter().enumerate() {
        let at = 2 * (i / width) * (2 * width) + 2 * (i % width);
        for j in 0..4 {
            let dest = 3 * (at + (j / 2) * (2 * width) + j % 2);
            for k in 0..3 {
                rgb[dest + k] = (v[k * 4 + j].clamp(0., 1.) * 255.).round_ties_even() as u8;
            }
        }
    }
    rgb
}

impl Network {
    fn decode<B: Backend>(&self, be: &mut B, latents: &[f32], t: usize, h: usize, w: usize) -> Result<Vec<Vec<u8>>> {
        let mut memory: [Option<B::Frame>; 9] = std::array::from_fn(|_| None);
        let mut frames = Vec::with_capacity(frame_count(t)?);
        let plane = h * w;
        for f in 0..t {
            let mut data = vec![0.; plane * C];
            for (c, channel) in latents.chunks_exact(t * plane).enumerate() {
                for (dst, &z) in data.as_chunks_mut::<C>().0.iter_mut().zip(&channel[f * plane..]) {
                    dst[c] = (z / 3.).tanh() * 3.;
                }
            }
            let z = be.put(data, C)?;
            let x = be.conv(&self.input, &[Some(&z)], (h, w), Scale::Same, None, true)?;
            let mut work = vec![x];
            let (mut a, mut b) = (h, w);
            for (i, stage) in self.stages.iter().enumerate() {
                let mut next = Vec::with_capacity(work.len() * 2);
                let size = (a, b);
                for x in work {
                    let x = stage.residuals(be, x, &mut memory[i * 3..i * 3 + 3], size)?;
                    // Nearest-neighbour expansion commutes with the 1x1
                    // projection. Do it after, at a quarter of the products.
                    let split = stage.temporal.cout == stage.temporal.cin * 2;
                    let y = be.conv(
                        &stage.temporal,
                        &[Some(&x)],
                        size,
                        if split { Scale::Split } else { Scale::Same },
                        None,
                        false,
                    )?;
                    if split {
                        next.extend(be.split(y, stage.temporal.cin));
                    } else {
                        next.push(y);
                    }
                }
                let last = i == 2;
                let skip = if last && f % TOKENS == 0 { 3 } else { 0 };
                work = Vec::with_capacity(next.len() - skip);
                for x in next.into_iter().skip(skip) {
                    let y = be.conv(&stage.spatial, &[Some(&x)], size, Scale::Up, None, last)?;
                    work.push(y);
                }
                a *= 2;
                b *= 2;
            }
            for x in work {
                let y = be.conv(&self.output, &[Some(&x)], (a, b), Scale::Same, None, false)?;
                let packed = be.get(y, a * b, 12)?;
                frames.push(pixels(&packed, b));
            }
        }
        Ok(frames)
    }
}

// Inverse of pixels(). The three black prefix frames also pass through
// the first convolution and its bias.
fn pack(rgb: Option<&[u8]>, h: usize, w: usize) -> Vec<f32> {
    let mut data = vec![0.; h * w * 12];
    if let Some(rgb) = rgb {
        for (i, px) in data.as_chunks_mut::<12>().0.iter_mut().enumerate() {
            let at = 2 * (i / w) * (2 * w) + 2 * (i % w);
            for j in 0..4 {
                let src = 3 * (at + (j / 2) * (2 * w) + j % 2);
                for k in 0..3 {
                    px[k * 4 + j] = rgb[src + k] as f32 / 255.;
                }
            }
        }
    }
    data
}

impl Network {
    fn encode<B: Backend>(&self, be: &mut B, frames: &[&[u8]], h: usize, w: usize, tokens: usize) -> Result<Vec<f32>> {
        let plane = h * w;
        let mut latents = vec![0.; tokens * plane * C];
        for start in (0..tokens).step_by(TOKENS) {
            let mut memory: [Option<B::Frame>; 9] = std::array::from_fn(|_| None);
            let mut pending: [Option<B::Frame>; 2] = [None, None];
            let count = (tokens - start).min(TOKENS);
            // Causal layers: the final three outputs would be dropped, so
            // skip the twelve input frames that contribute only to them.
            'frame: for f in 0..count * 4 {
                let (mut a, mut b) = (h * 8, w * 8);
                let rgb = f.checked_sub(3).map(|i| frames[(start / TOKENS * CHUNK + i).min(frames.len() - 1)]);
                let z = be.put(pack(rgb, a, b), 12)?;
                let mut x = be.conv(&self.input, &[Some(&z)], (a, b), Scale::Same, None, true)?;
                for (i, stage) in self.stages.iter().enumerate() {
                    let size = (a, b);
                    let pooled = if let Some(prev) = pending.get_mut(i) {
                        let Some(first) = prev.take() else {
                            *prev = Some(x);
                            continue 'frame;
                        };
                        be.conv(&stage.temporal, &[Some(&first), Some(&x)], size, Scale::Same, None, false)?
                    } else {
                        be.conv(&stage.temporal, &[Some(&x)], size, Scale::Same, None, false)?
                    };
                    let y = be.conv(&stage.spatial, &[Some(&pooled)], size, Scale::Down, None, false)?;
                    a /= 2;
                    b /= 2;
                    x = stage.residuals(be, y, &mut memory[3 * i..3 * i + 3], (a, b))?;
                }
                let z = be.conv(&self.output, &[Some(&x)], (h, w), Scale::Same, None, false)?;
                let z = be.get(z, plane, C)?;
                for (c, channel) in latents.chunks_exact_mut(tokens * plane).enumerate() {
                    for (dst, px) in channel[(start + f / 4) * plane..].iter_mut().zip(z.as_chunks::<C>().0) {
                        *dst = px[c];
                    }
                }
            }
        }
        Ok(latents)
    }
}

#[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
mod cuda;

/// TAEH3 weights. History belongs to a single call, never to the loaded model.
pub struct Taeh3 {
    decoder: Box<Network>,
    encoder: Option<Box<Network>>,
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    engine: std::sync::OnceLock<Option<crate::cuda_vae::Engine>>,
}

impl Taeh3 {
    pub(super) fn recognizes(files: &ModelFiles) -> bool {
        files.has("decoder.1.weight") && files.has("decoder.22.weight")
    }

    pub(super) fn config() -> super::vae::VaeConfig {
        // The compact model reads and writes normalized latents directly.
        // Transformer dimensions and tiling do not apply to this network.
        super::vae::VaeConfig {
            latent_channels: C,
            patch: PATCH,
            patch_t: 4,
            clip_length: CHUNK,
            token_drop: 3,
            axes: 3,
            latents_mean: vec![0.; C],
            latents_std: vec![1.; C],
            dim: 0,
            heads: 0,
            layers: 0,
            registers: 0,
            tile: 0,
            overlap: 0,
            rope_theta: 0.,
            rope_ratio: 0.,
            eps: 0.,
        }
    }

    pub fn has_encoder(&self) -> bool {
        self.encoder.is_some()
    }

    /// Read a local taeh3.safetensors file. Decoder-only exports are accepted.
    pub fn load(path: &Path) -> Result<Self> {
        Self::from_files(&ModelFiles::open_file(path, false)?)
    }

    pub(crate) fn from_files(files: &ModelFiles) -> Result<Self> {
        Ok(Self {
            decoder: Box::new(Network::load(files, true)?),
            encoder: files
                .has("encoder.0.weight")
                .then(|| Network::load(files, false).map(Box::new))
                .transpose()?,
            #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
            engine: Default::default(),
        })
    }

    /// Decode normalized video latents in `[24, t, h, w]` order. Returns RGB8
    /// frames, each 16w by 16h. A final two-token chunk yields five frames.
    pub fn decode(&self, latents: &[f32], t: usize, h: usize, w: usize) -> Result<Vec<Vec<u8>>> {
        let plane = check_plane(h, w)?;
        frame_count(t)?;
        ensure!(
            t.checked_mul(plane * C) == Some(latents.len()),
            "TAEH3: wrong latent count for [24, {t}, {h}, {w}]"
        );
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        if let Some(engine) = self.accelerator()
            && let Some(result) = engine.run(true, |be| self.decoder.decode(be, latents, t, h, w))
        {
            return Ok(result);
        }
        self.decoder.decode(&mut Host, latents, t, h, w)
    }

    /// Encode an RGB8 keyframe or video, repeating the final frame to
    /// fill an incomplete clip as the released H3 encoder does. The result is already in H3's normalized latent space,
    /// `[24, t, height/16, width/16]`. A keyframe gives one latent frame.
    pub fn encode(&self, frames: &[&[u8]], height: usize, width: usize) -> Result<Vec<f32>> {
        let enc = self.encoder.as_ref().context("TAEH3: no encoder in this checkpoint")?;
        let (h, w) = (height / PATCH, width / PATCH);
        let plane = check_plane(h, w)?;
        ensure!(
            height.is_multiple_of(PATCH) && width.is_multiple_of(PATCH) && frames.iter().all(|f| f.len() == plane * PATCH * PATCH * 3),
            "TAEH3: expected RGB8 frames with sides divisible by 16"
        );
        let tokens = encoded_tokens(frames.len())?;
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        if let Some(engine) = self.accelerator()
            && let Some(result) = engine.run(true, |be| enc.encode(be, frames, h, w, tokens))
        {
            return Ok(result);
        }
        enc.encode(&mut Host, frames, h, w, tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_and_pixel_order() {
        for (t, n) in [(1, 1), (2, 5), (7, 22), (12, 39), (37, 124)] {
            assert_eq!(frame_count(t).unwrap(), n);
            assert_eq!(encoded_tokens(n).unwrap(), t);
        }
        assert!(encoded_tokens(0).is_err());
        assert_eq!(encoded_tokens(3).unwrap(), 2);
        assert_eq!(encoded_tokens(19).unwrap(), 7);
        for t in [0, 3, 5, 6, usize::MAX] {
            assert!(frame_count(t).is_err());
        }
        let bytes = (0..24).collect::<Vec<u8>>();
        let packed = pack(Some(&bytes), 1, 2);
        assert_eq!(packed[..4], [0., 3. / 255., 12. / 255., 15. / 255.]);
        assert_eq!(pixels(&packed, 2), bytes);
        assert_eq!(pack(None, 2, 3), vec![0.; 72]);
    }

    // A one-channel network that passes through the current frame and
    // adds the previous frame exactly once. Grow each frame into four
    // identical copies. The first output of the second chunk must still
    // see the last latent from the first, but the next call starts empty.
    #[test]
    fn previous_frame_crosses_chunks_but_not_requests() {
        fn conv(inputs: usize, outputs: usize, weights: &[f32]) -> Conv {
            Conv::from_f32(weights, outputs, inputs, 1, None).unwrap()
        }
        let _scope = crate::gpu::cpu_scope(true);
        let mut stages = Vec::new();
        for i in 0..3 {
            let blocks = (0..3)
                .map(|j| Block {
                    first: conv(2, 1, &[0., if i + j == 0 { 1. } else { 0. }]),
                    middle: conv(1, 1, &[1.]),
                    last: conv(1, 1, &[1.]),
                })
                .collect();
            stages.push(Stage {
                blocks,
                temporal: if i == 0 { conv(1, 1, &[1.]) } else { conv(1, 2, &[1., 1.]) },
                spatial: conv(1, 1, &[1.]),
            });
        }
        let mut weights = vec![0.; C];
        weights[0] = 1.;
        let net = Network {
            input: conv(C, 1, &weights),
            stages,
            output: conv(1, 12, &[1.; 12]),
        };
        let mut z = vec![0.; 7 * C];
        z[4] = 0.5;
        let encoded = net.decode(&mut Host, &z, 7, 1, 1).unwrap();
        let v = (3. * (0.5_f32 / 3.).tanh() * 255.).round_ties_even() as u8;
        assert_eq!(encoded.len(), 22);
        for (i, frame) in encoded.iter().enumerate() {
            let expected = if (13..18).contains(&i) { v } else { 0 };
            assert_eq!(frame, &vec![expected; 16 * 16 * 3], "frame {i}");
        }
        z[4] = 0.;
        z[6] = 1.;
        net.decode(&mut Host, &z, 7, 1, 1).unwrap();
        assert_eq!(net.decode(&mut Host, &z, 7, 1, 1).unwrap()[0][0], 0);
    }
}
