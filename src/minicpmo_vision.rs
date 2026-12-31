//! MiniCPM-o 5.5's `minicpmo5` vision GGUF. The 16x downsampling path
//! runs a SigLIP encoder on a variable grid of 14-pixel patches. After
//! block 6 it merges each 2x2 window with local attention and an MLP.
//! A second 2x2 merge projects the post-normalized rows into text space.
//! A pass encodes the overview or one cell of an optional high-resolution grid.

use crate::ggml::{GgmlType, GgufMatrix};
use crate::gguf::Value;
use crate::kernels::{add_inplace, axpy, dot, for_chunks, gelu_tanh, softmax_inplace};
use crate::model::{Lin, linear, linear_multi};
use crate::safetensors::ModelFiles;
use crate::sd::ops::{LayerNorm, attention, gelu_erf};
use anyhow::{Context, Result, ensure};
use std::path::Path;

/// The GGUF `clip.projector_type` of the separate vision file.
pub const PROJECTOR: &str = "minicpmo5";

const PATCH: usize = 14;
const SCALE: usize = 448;
const POS_SIDE: usize = 70;
const HIDDEN: usize = 1152;
const HEADS: usize = 16;
const FF: usize = 4304;
const BLOCKS: usize = 27;
const MERGE_AFTER: usize = 6;
const EPS: f32 = 1e-6;
const TEXT: usize = 2048;
const FLAT: usize = 4 * HIDDEN;
const PATCH_INPUT: usize = 3 * PATCH * PATCH;

/// Vision tower and projector with the GGUF matrices in their original precision.
pub struct Vision {
    patch: Vec<f32>,
    patch_bias: Vec<f32>,
    position: Vec<f32>,
    blocks: Vec<(Attention, Mlp)>,
    window: Attention,
    downsample: Mlp,
    post: LayerNorm,
    projector: Mlp,
}

fn check_shape<'a>(files: &'a ModelFiles, name: &str, shape: &[usize]) -> Result<&'a str> {
    let info = files.info(name).with_context(|| format!("missing vision tensor {name}"))?;
    ensure!(info.shape == shape, "{name}: expected {shape:?}, got {:?}", info.shape);
    Ok(&info.dtype)
}

fn values(files: &ModelFiles, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    check_shape(files, name, shape)?;
    files.f32(name)
}

fn norm(files: &ModelFiles, name: &str, dim: usize) -> Result<LayerNorm> {
    let weight = values(files, &format!("{name}.weight"), &[dim])?;
    let bias = values(files, &format!("{name}.bias"), &[dim])?;
    LayerNorm::from_parts(name, weight, bias, EPS)
}

struct Affine {
    weight: Lin<'static>,
    bias: Vec<f32>,
    input: usize,
}

impl Affine {
    fn load(files: &ModelFiles, name: &str, input: usize, output: usize) -> Result<Self> {
        let key = format!("{name}.weight");
        let kind = match check_shape(files, &key, &[output, input])? {
            "F16" => GgmlType::F16,
            "F32" => GgmlType::F32,
            "BF16" => GgmlType::BF16,
            other => anyhow::bail!("{key}: unsupported vision matrix type {other}"),
        };
        let weight = Lin::gguf(GgufMatrix::from_bytes(kind, files.bytes(&key)?, output, input)?);
        let bias = values(files, &format!("{name}.bias"), &[output])?;
        Ok(Self { weight, bias, input })
    }

    fn add_bias(&self, x: &mut [f32]) {
        for_chunks(x, self.bias.len(), true, |_, row| add_inplace(row, &self.bias));
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let rows = x.len() / self.input;
        let mut y = vec![0.0; rows * self.bias.len()];
        linear(&self.weight, self.bias.len(), self.input, x, rows, &mut y);
        self.add_bias(&mut y);
        y
    }
}

struct Attention {
    norm: LayerNorm,
    q: Affine,
    k: Affine,
    v: Affine,
    out: Affine,
}

impl Attention {
    fn load(files: &ModelFiles, prefix: &str) -> Result<Self> {
        let proj = |part| Affine::load(files, &format!("{prefix}.attn_{part}"), HIDDEN, HIDDEN);
        Ok(Self {
            norm: norm(files, &format!("{prefix}.ln1"), HIDDEN)?,
            q: proj("q")?,
            k: proj("k")?,
            v: proj("v")?,
            out: proj("out")?,
        })
    }

    fn residual(&self, x: &mut [f32], windows: bool) {
        let rows = x.len() / HIDDEN;
        let input = self.norm.forward(x, rows);
        let [mut q, mut k, mut v] = std::array::from_fn(|_| vec![0.0; x.len()]);
        linear_multi(
            &mut [
                (&self.q.weight, HIDDEN, &mut q),
                (&self.k.weight, HIDDEN, &mut k),
                (&self.v.weight, HIDDEN, &mut v),
            ],
            HIDDEN,
            &input,
            rows,
        );
        self.q.add_bias(&mut q);
        self.k.add_bias(&mut k);
        self.v.add_bias(&mut v);
        let out = if windows {
            window_attention(&q, &k, &v)
        } else {
            attention(&q, &k, &v, rows, rows, HEADS, HIDDEN / HEADS, false)
        };
        add_inplace(x, &self.out.forward(&out));
    }
}

/// The four rows of each window attend only to each other. Schedule
/// all windows together to avoid hundreds of tiny matrix multiplies.
fn window_attention(q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    const D: usize = HIDDEN / HEADS;
    let scale = 1.0 / (D as f32).sqrt();
    let mut out = vec![0.0; q.len()];
    for_chunks(&mut out, HIDDEN, true, |i, row| {
        for (head, dst) in row.chunks_mut(D).enumerate() {
            let query = &q[i * HIDDEN + head * D..][..D];
            let start = (i / 4) * FLAT + head * D;
            let mut probs: [f32; 4] = std::array::from_fn(|j| dot(query, &k[start + j * HIDDEN..][..D]) * scale);
            softmax_inplace(&mut probs);
            for (j, p) in probs.into_iter().enumerate() {
                axpy(dst, p, &v[start + j * HIDDEN..][..D]);
            }
        }
    });
    out
}

struct Mlp {
    norm: LayerNorm,
    first: Affine,
    second: Affine,
}

impl Mlp {
    fn load(files: &ModelFiles, names: [&str; 3], input: usize, inner: usize, output: usize) -> Result<Self> {
        Ok(Self {
            norm: norm(files, names[0], input)?,
            first: Affine::load(files, names[1], input, inner)?,
            second: Affine::load(files, names[2], inner, output)?,
        })
    }

    fn forward(&self, x: &[f32], activation: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
        let xn = self.norm.forward(x, x.len() / self.norm.width());
        let mut mid = self.first.forward(&xn);
        for_chunks(&mut mid, self.second.input, true, |_, row| {
            row.iter_mut().for_each(|v| *v = activation(*v));
        });
        self.second.forward(&mid)
    }
}

/// Read the MiniCPM-o 5.5 vision sidecar, checking its geometry before
/// allocating the tower. Its `projection_dim` field is zero. The width
/// of the projected tokens is the output dimension of `mm.down`.
pub fn load(path: &Path) -> Result<Vision> {
    let h = crate::gguf::header(path)?;
    ensure!(
        h.arch() == "clip" && h.get("clip.projector_type").and_then(Value::as_str) == Some(PROJECTOR),
        "{}: expected a {PROJECTOR} vision GGUF",
        path.display()
    );
    for (key, expected) in [
        ("image_size", SCALE),
        ("patch_size", PATCH),
        ("embedding_length", HIDDEN),
        ("attention.head_count", HEADS),
        ("feed_forward_length", FF),
        ("block_count", BLOCKS),
        ("projector.scale_factor", 4),
    ] {
        let name = format!("clip.vision.{key}");
        ensure!(
            h.get(&name).and_then(Value::as_u64) == Some(expected as u64),
            "expected {name} = {expected}"
        );
    }
    let indexes = h.get("clip.vision.wa_layer_indexes").and_then(Value::as_array);
    ensure!(
        matches!(indexes, Some([i]) if i.as_u64() == Some(MERGE_AFTER as u64)),
        "expected a window merger after block {MERGE_AFTER}"
    );
    let files = ModelFiles::open_file(path, false)?;
    let mut blocks = Vec::with_capacity(BLOCKS);
    for i in 0..BLOCKS {
        let p = format!("v.blk.{i}");
        // The converter names the expanding projection "down" in the
        // encoder blocks. In both mergers the expanding one is "up".
        let mlp = Mlp::load(
            &files,
            [&format!("{p}.ln2"), &format!("{p}.ffn_down"), &format!("{p}.ffn_up")],
            HIDDEN,
            FF,
            HIDDEN,
        )?;
        blocks.push((Attention::load(&files, &p)?, mlp));
    }
    Ok(Vision {
        patch: values(&files, "v.patch_embd.weight", &[HIDDEN, 3, PATCH, PATCH])?,
        patch_bias: values(&files, "v.patch_embd.bias", &[HIDDEN])?,
        position: values(&files, "v.position_embd.weight", &[POS_SIDE * POS_SIDE, HIDDEN])?,
        blocks,
        window: Attention::load(&files, "v.vit_merger")?,
        downsample: Mlp::load(
            &files,
            ["v.vit_merger.ds_ln", "v.vit_merger.ds_ffn_up", "v.vit_merger.ds_ffn_down"],
            FLAT,
            4 * FF,
            HIDDEN,
        )?,
        post: norm(&files, "v.post_ln", HIDDEN)?,
        projector: Mlp::load(&files, ["mm.input_norm", "mm.up", "mm.down"], FLAT, FLAT, TEXT)?,
    })
}

/// Match MiniCPMVImageProcessor.find_best_resize with upscaling allowed.
/// It truncates the scaled height *before* computing the new width.
fn patch_grid(width: usize, height: usize) -> Result<(usize, usize)> {
    ensure!(width > 0 && height > 0, "empty image");
    let ratio = width as f64 / height as f64;
    let h = (SCALE as f64 / ratio.sqrt()).floor();
    let w = (h * ratio).floor();
    let patches = |n: f64| ((n / (PATCH * 4) as f64).round_ties_even() as usize).max(1) * 4;
    let grid = (patches(w), patches(h));
    ensure!(
        h > 0.0 && grid.0 * grid.1 <= POS_SIDE * POS_SIDE,
        "unsupported image aspect ratio {width}x{height}"
    );
    Ok(grid)
}

/// Flatten 2x2 windows in raster order, both within and between windows.
fn windows(x: &[f32], width: usize, height: usize) -> Vec<f32> {
    let dim = x.len() / (width * height);
    let mut out = Vec::with_capacity(x.len());
    for y in (0..height).step_by(2) {
        for col in (0..width).step_by(2) {
            let start = (y * width + col) * dim;
            for offset in [start, start + width * dim] {
                out.extend_from_slice(&x[offset..offset + 2 * dim]);
            }
        }
    }
    out
}

/// The position table is a 70x70 grid, even for the 32x32 square input.
/// Bucket each coordinate by its fractional position along its own axis.
fn position(index: usize, width: usize, height: usize) -> usize {
    let row = (index / width) * POS_SIDE / height;
    let col = (index % width) * POS_SIDE / width;
    row * POS_SIDE + col
}

impl Vision {
    /// Width of a projected token in the language model.
    pub fn output_dim(&self) -> usize {
        TEXT
    }

    fn embed(&self, rgb: &[u8], width: usize, height: usize) -> Vec<f32> {
        let mut x = vec![0.0; width * height * HIDDEN];
        for_chunks(&mut x, HIDDEN, true, |i, row| {
            let mut patch = [0.0; PATCH_INPUT];
            let corner = (i / width * PATCH * width + i % width) * PATCH;
            for (c, plane) in patch.chunks_mut(PATCH * PATCH).enumerate() {
                for (dy, line) in plane.chunks_mut(PATCH).enumerate() {
                    let start = 3 * (corner + dy * width * PATCH);
                    for (dx, value) in line.iter_mut().enumerate() {
                        *value = (rgb[start + 3 * dx + c] as f32 / 255.0 - 0.5) * 2.0;
                    }
                }
            }
            let pos = position(i, width, height) * HIDDEN;
            for (j, (o, kernel)) in row.iter_mut().zip(self.patch.as_chunks::<PATCH_INPUT>().0).enumerate() {
                *o = dot(kernel, &patch) + self.patch_bias[j] + self.position[pos + j];
            }
        });
        x
    }

    /// Encode one interleaved RGB8 source image. Returns the token-major
    /// embedding rows, then the **final** grid width and height for MRoPE.
    pub fn encode(&self, rgb: &[u8], width: usize, height: usize) -> Result<(Vec<f32>, usize, usize)> {
        ensure!(
            width.checked_mul(height).and_then(|n| n.checked_mul(3)) == Some(rgb.len()),
            "expected RGB8 data for {width}x{height}"
        );
        let (w, h) = patch_grid(width, height)?;
        let image = crate::resample::resize_bicubic_rgb8(rgb, width, height, w * PATCH, h * PATCH);
        Ok((self.encode_patches(&image, w, h), w / 4, h / 4))
    }

    fn encode_patches(&self, image: &[u8], mut w: usize, mut h: usize) -> Vec<f32> {
        let mut x = self.embed(image, w, h);
        for (i, (attn, mlp)) in self.blocks.iter().enumerate() {
            attn.residual(&mut x, false);
            let delta = mlp.forward(&x, gelu_tanh);
            add_inplace(&mut x, &delta);
            if i == MERGE_AFTER {
                let mut grouped = windows(&x, w, h);
                self.window.residual(&mut grouped, true);
                x = self.downsample.forward(&grouped, gelu_tanh);
                // The skip connection averages the four post-attention rows.
                for (dst, window) in x.chunks_mut(HIDDEN).zip(grouped.chunks(FLAT)) {
                    for j in 0..HIDDEN {
                        dst[j] += (window[j] + window[HIDDEN + j] + window[2 * HIDDEN + j] + window[3 * HIDDEN + j]) * 0.25;
                    }
                }
                w /= 2;
                h /= 2;
            }
        }
        let normalized = self.post.forward(&x, w * h);
        self.projector.forward(&windows(&normalized, w, h), gelu_erf)
    }
}

/// A still image is encoded as one overview followed by an optional grid
/// of detail crops. All cells have the same resolution. Keep one embedding
/// array per source so dumping and indexing work just as for whole images.
pub(crate) struct Picture {
    pub emb: Vec<f32>,
    pub grids: Vec<(usize, usize)>,
    cols: usize,
}
impl Picture {
    pub fn placeholder(&self, index: usize) -> String {
        let (h, w) = self.grids[0];
        let mut text = format!("<image_id>{index}</image_id><image>{}</image>", "<unk>".repeat(h * w));
        for (i, &(h, w)) in self.grids[1..].iter().enumerate() {
            if i > 0 && i.is_multiple_of(self.cols) {
                text.push('\n');
            }
            text.push_str("<slice>");
            text.push_str(&"<unk>".repeat(h * w));
            text.push_str("</slice>");
        }
        text.push('\n');
        text
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Details {
    cols: usize,
    rows: usize,
    /// Width and height of a cell, measured in ViT patches.
    w: usize,
    h: usize,
}

/// MiniCPM's processor considers divisors of the estimated number of
/// cells and its two neighbors. Prefer the closest log aspect ratio.
fn details(width: usize, height: usize, budget: usize) -> Option<Details> {
    let estimate = width.checked_mul(height)?.div_ceil(SCALE * SCALE).min(9);
    if estimate <= 1 {
        return None;
    }
    let ratio = (width as f64 / height as f64).ln();
    let mut best = None;
    let mut error = f64::INFINITY;
    for count in (estimate - 1).max(2)..=(estimate + 1).min(9) {
        for cols in 1..=count {
            if !count.is_multiple_of(cols) {
                continue;
            }
            let rows = count / cols;
            let diff = (ratio - (cols as f64 / rows as f64).ln()).abs();
            if diff >= error {
                continue;
            }
            // Round the original dimensions to multiples of the grid
            // first. The encoder receives the exact resized cell.
            let cell = |n: usize, m: usize| ((n as f64 / m as f64).round_ties_even() as usize).max(1);
            let Ok((w, h)) = patch_grid(cell(width, cols), cell(height, rows)) else {
                continue;
            };
            if count * (w / 4) * (h / 4) <= budget {
                error = diff;
                best = Some(Details { cols, rows, w, h });
            }
        }
    }
    best
}

impl Picture {
    /// Determine the prompt layout before allocating embeddings. Token
    /// counting and inference must choose exactly the same crops.
    pub(crate) fn plan(width: usize, height: usize, slice: bool, limit: usize) -> Result<Self> {
        let (w, h) = patch_grid(width, height)?;
        let n = w * h / 16;
        ensure!(
            limit == 0 || n <= limit,
            "MiniCPM-o image needs {n} tokens, above --max-soft-tokens {limit}"
        );
        let mut picture = Picture {
            emb: Vec::new(),
            grids: vec![(h / 4, w / 4)],
            cols: 0,
        };
        let budget = if limit == 0 { usize::MAX } else { limit - n };
        if slice && let Some(Details { cols, rows, w, h }) = details(width, height, budget) {
            picture.cols = cols;
            picture.grids.resize(1 + cols * rows, (h / 4, w / 4));
        }
        Ok(picture)
    }
}

impl Vision {
    pub(crate) fn picture(&self, rgb: &[u8], width: usize, height: usize, slice: bool, limit: usize) -> Result<Picture> {
        let mut picture = Picture::plan(width, height, slice, limit)?;
        picture.emb = self.encode(rgb, width, height)?.0;
        if let Some(&(gh, gw)) = picture.grids.get(1) {
            let (w, h) = (gw * 4, gh * 4);
            let cols = picture.cols;
            let rows = (picture.grids.len() - 1) / cols;
            let (cw, ch) = (w * PATCH, h * PATCH);
            // A single bicubic resize before cropping keeps filters continuous
            // at cell boundaries. Reuse one cell buffer in raster order.
            let refined = crate::resample::resize_bicubic_rgb8(rgb, width, height, cw * cols, ch * rows);
            let mut cell = vec![0u8; cw * ch * 3];
            for row in 0..rows {
                for col in 0..cols {
                    for (j, dst) in cell.chunks_exact_mut(cw * 3).enumerate() {
                        let at = ((row * ch + j) * cols + col) * cw * 3;
                        dst.copy_from_slice(&refined[at..at + cw * 3]);
                    }
                    picture.emb.extend(self.encode_patches(&cell, w, h));
                }
            }
        }
        Ok(picture)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_detail_tokens_without_the_encoder() {
        for (slice, limit, tokens) in [(false, 0, 64), (true, 0, 320), (true, 80, 64), (true, 320, 320)] {
            let picture = Picture::plan(896, 896, slice, limit).unwrap();
            assert!(picture.emb.is_empty());
            assert_eq!(picture.placeholder(0).matches("<unk>").count(), tokens);
        }
        assert!(Picture::plan(896, 896, true, 63).is_err());
    }

    #[test]
    fn detail_grid_and_placeholders() {
        let four = Details {
            cols: 2,
            rows: 2,
            w: 32,
            h: 32,
        };
        assert_eq!(details(896, 896, 256), Some(four));
        assert_eq!(details(448, 448, 1000), None);
        assert_eq!(details(896, 448, 128), Some(Details { cols: 2, rows: 1, ..four }));
        assert_eq!(details(448, 896, 128), Some(Details { cols: 1, rows: 2, ..four }));
        assert_eq!(details(896, 448, 127), None);
        assert_eq!(details(4096, 4096, usize::MAX), Some(Details { cols: 3, rows: 3, ..four }));
        let p = Picture {
            emb: vec![],
            grids: vec![(1, 2), (1, 1), (1, 1), (1, 1), (1, 1)],
            cols: 2,
        };
        let row = "<slice><unk></slice><slice><unk></slice>";
        assert_eq!(
            p.placeholder(4),
            format!("<image_id>4</image_id><image><unk><unk></image>{row}\n{row}\n")
        );
    }

    #[test]
    fn processor_grid() {
        assert_eq!(patch_grid(1, 1).unwrap(), (32, 32));
        assert_eq!(patch_grid(640, 480).unwrap(), (36, 28));
        assert_eq!(patch_grid(256, 144).unwrap(), (44, 24));
        assert_eq!(patch_grid(144, 256).unwrap(), (24, 44));
        // 700 / 56 = 12.5, rounded to even as in Python.
        assert_eq!(patch_grid(59, 24).unwrap(), (48, 20));
        assert!(patch_grid(0, 64).is_err());
        assert!(patch_grid(1, 1_000_000).is_err());
    }

    #[test]
    fn position_buckets_and_window_order() {
        let ids: Vec<_> = (0..8).map(|i| position(i, 4, 2)).collect();
        assert_eq!(ids, [0, 17, 35, 52, 2450, 2467, 2485, 2502]);
        let x: Vec<_> = (0..16).map(|i| i as f32).collect();
        let grouped = windows(&x, 4, 4);
        assert_eq!(grouped, [0., 1., 4., 5., 2., 3., 6., 7., 8., 9., 12., 13., 10., 11., 14., 15.]);
        assert_eq!(windows(&grouped, 2, 2), grouped);
    }

    #[test]
    fn attention_is_local_to_one_window_and_head() {
        const D: usize = HIDDEN / HEADS;
        let mut q = vec![0.; 2 * FLAT];
        let mut k = vec![0.; 2 * FLAT];
        let v: Vec<_> = (0..2 * FLAT).map(|i| (1 + i / HIDDEN) as f32).collect();
        q[0] = 1.0;
        k[0] = 3.0f32.ln() * (D as f32).sqrt();
        let out = window_attention(&q, &k, &v);
        // First query, first head has probabilities [1/2, 1/6, 1/6, 1/6].
        assert!(out[..D].iter().all(|&v| (v - 2.).abs() < 1e-5));
        assert!(out[D..FLAT].iter().all(|&v| v == 2.5));
        assert!(out[FLAT..].iter().all(|&v| v == 6.5));
    }

    #[test]
    #[ignore = "needs OXINFER_TEST_MINICPMO_VISION pointing to MiniCPM-o-5_5-vision-F16.gguf"]
    fn released_vision_sidecar() -> Result<()> {
        let path = std::env::var_os("OXINFER_TEST_MINICPMO_VISION").context("vision GGUF path")?;
        let model = load(Path::new(&path))?;
        assert_eq!(model.output_dim(), 2048);
        assert!(model.encode(&[], 0, 0).is_err());
        assert!(model.encode(&[0; 3], 2, 2).is_err());
        assert!(model.encode(&[], usize::MAX, 1).is_err());

        let (w, h) = (256, 144);
        let rgb: Vec<_> = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                [
                    (255 * x / (w - 1)) as u8,
                    (255 * y / (h - 1)) as u8,
                    (255 * (((x / 16) ^ (y / 16)) & 1)) as u8,
                ]
            })
            .collect();
        let (rows, gw, gh) = crate::gpu::on_cpu(|| model.encode(&rgb, w, h))?;
        assert_eq!((gw, gh), (11, 6));
        assert_eq!(rows.len(), gw * gh * model.output_dim());

        // Independent Pillow resize and NumPy f32 evaluation of the
        // released sidecar. Sample across the entire row-major output.
        let reference = [
            -0.19596481,
            0.050616607,
            0.024799645,
            -0.21392368,
            0.020392831,
            -0.086951114,
            -0.024286538,
            0.021464303,
            -0.053822085,
            0.0089035789,
            -0.14113319,
            -0.0039140508,
            0.032753814,
            0.038133666,
            0.031622037,
            -0.2058681,
        ];
        for (i, &expected) in reference.iter().enumerate() {
            let actual = rows[i * (rows.len() - 1) / (reference.len() - 1)] as f64;
            assert!((actual - expected).abs() < 1e-4, "sample {i}: {actual} vs {expected}");
        }
        let length = rows.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        assert!((length - 31.33299165).abs() < 0.002);
        Ok(())
    }
}
