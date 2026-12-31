//! Patch embedding, local/global rotary vision transformer and feature pyramid.

use super::ops::{Activation, Attention, Block, Stack, Weights, dim, positive, square};
use crate::depth_pro::Deconv;
use crate::kernels::for_chunks;
use crate::sd::ops::{Conv, LayerNorm, attention_fast_cpu};
use anyhow::{Context, Result, ensure};
use serde_json::Value;

/// One (sin, cos) pair per two adjacent head channels, x axis first, y second.
/// The global grid spans the same coordinate range as a local window.
struct Rope {
    table: Vec<(f32, f32)>,
    side: usize,
    dh: usize,
}

impl Rope {
    fn new(side: usize, window: usize, dh: usize, theta: f32) -> Self {
        let scale = window as f32 / side as f32;
        let freq: Vec<_> = (0..dh / 4).map(|i| 1.0 / theta.powf((4 * i) as f32 / dh as f32)).collect();
        let mut table = Vec::with_capacity(side * side * dh / 2);
        for p in 0..side * side {
            for axis in [p % side, p / side] {
                table.extend(freq.iter().map(|f| (axis as f32 * scale * f).sin_cos()));
            }
        }
        Self { table, side, dh }
    }

    fn rotate(&self, x: &mut [f32], width: usize) {
        let dh = self.dh;
        for_chunks(x, width, x.len() > 32768, |i, row| {
            let offset = i % (self.side * self.side) * (dh / 2);
            let angles = &self.table[offset..offset + dh / 2];
            for head in row.chunks_exact_mut(dh) {
                for (pair, &(sin, cos)) in head.as_chunks_mut::<2>().0.iter_mut().zip(angles) {
                    let [a, b] = *pair;
                    *pair = [a * cos - b * sin, b * cos + a * sin];
                }
            }
        });
    }

    fn attention(&self, a: &Attention, x: &[f32]) -> Vec<f32> {
        let (n, d) = (self.side * self.side, a.width);
        let [mut q, mut k, v] = a.project(x, x, x);
        self.rotate(&mut q, d);
        self.rotate(&mut k, d);
        let mut out = vec![0.0; x.len()];
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if self.dh.is_multiple_of(8) && crate::vision_attn::available() {
            use crate::vision_attn::{Rows, attention};
            let rows = |data| Rows { data, stride: d, off: 0 };
            attention(rows(&q), rows(&k), rows(&v), x.len() / (n * d), n, a.heads, self.dh, None, &mut out);
            return a.finish(&out);
        }
        for (i, window) in out.chunks_exact_mut(n * d).enumerate() {
            let r = i * n * d..(i + 1) * n * d;
            window.copy_from_slice(&attention_fast_cpu(&q[r.clone()], &k[r.clone()], &v[r], n, n, a.heads, self.dh));
        }
        a.finish(&out)
    }
}

/// Index of each real patch in the sequence of square windows. Border
/// windows include zero padding after normalization, before Q/K/V.
struct Windows {
    index: Vec<usize>,
    padded: usize,
}

impl Windows {
    fn new(grid: usize, side: usize) -> Self {
        let across = grid.div_ceil(side);
        let index = (0..grid * grid)
            .map(|p| {
                let (y, x) = (p / grid, p % grid);
                let window = (y / side) * across + x / side;
                window * side * side + (y % side) * side + x % side
            })
            .collect();
        Self {
            index,
            padded: (across * side).pow(2),
        }
    }

    fn pack(&self, x: &[f32], d: usize) -> Vec<f32> {
        let mut packed = vec![0.0; self.padded * d];
        for (row, &i) in x.chunks_exact(d).zip(&self.index) {
            packed[i * d..][..d].copy_from_slice(row);
        }
        packed
    }

    fn unpack(&self, packed: &[f32], d: usize) -> Vec<f32> {
        let mut x = vec![0.0; self.index.len() * d];
        for (row, &i) in x.chunks_exact_mut(d).zip(&self.index) {
            row.copy_from_slice(&packed[i * d..][..d]);
        }
        x
    }
}

/// One level of the pyramid. Stride-2 transposed convolutions have no
/// overlap, so each is a projection to four pixels and a rearrangement.
struct Level {
    up: Vec<Deconv>,
    proj1: Conv,
    proj2: Conv,
}

impl Level {
    fn load(t: &Weights, input: usize, output: usize, stages: usize) -> Result<Self> {
        let p = format!("vision_encoder.neck.fpn_layers.{}", 2 - stages);
        let mut up = Vec::new();
        let mut d = input;
        for step in 0..stages {
            let key = format!("{p}.scale_layers.{}", step * 2);
            let w = t.tensor(&format!("{key}.weight"), &[d, d / 2, 2, 2])?;
            up.push(Deconv::from_kernel(&w, d, d / 2, 2, Some(t.bias(&key, d / 2)?))?);
            d /= 2;
        }
        Ok(Self {
            up,
            proj1: t.conv(&format!("{p}.proj1"), d, output, 1, true)?,
            proj2: t.conv(&format!("{p}.proj2"), output, output, 3, true)?,
        })
    }

    fn forward(&self, backbone: &[f32], mut size: usize) -> Vec<f32> {
        let mut x = None;
        for (i, layer) in self.up.iter().enumerate() {
            let (mut y, next, _) = layer.fwd(x.as_deref().unwrap_or(backbone), size, size);
            if i + 1 < self.up.len() {
                Activation::Gelu.apply(&mut y);
            }
            x = Some(y);
            size = next;
        }
        let y = self.proj1.forward(x.as_deref().unwrap_or(backbone), size, size, 1).0;
        self.proj2.forward(&y, size, size, 1).0
    }
}

pub(super) struct Vision {
    patch: Conv,
    position: Vec<f32>,
    pretrain_grid: usize,
    norm: LayerNorm,
    pub grid: usize,
    pub size: usize,
    pub blocks: Vec<Block>,
    is_global: Vec<bool>,
    windows: Windows,
    local: Rope,
    global: Rope,
    levels: [Level; 3],
}

impl Vision {
    pub fn load(t: &Weights, cfg: &Value, output: usize) -> Result<Self> {
        if !cfg["scale_factors"].is_null() {
            let scales: Vec<f32> = serde_json::from_value(cfg["scale_factors"].clone())?;
            ensure!(scales == [4.0, 2.0, 1.0, 0.5], "unsupported SAM3 feature pyramid scales");
        }
        let cfg = &cfg["backbone_config"];
        let s = Stack::load(cfg, [1024, 16, 4736, 32], false)?;
        let d = s.width;
        let dh = d / s.heads;
        ensure!(dh.is_multiple_of(4), "SAM3 axial RoPE requires a head width divisible by four");
        ensure!(dim(cfg, "num_channels", 3, 3)? == 3, "SAM3 requires RGB input");
        let eps = positive(cfg, "layer_norm_eps", 1e-6)?;
        let theta = positive(cfg, "rope_theta", 10000.0)?;
        let size = square(cfg, "image_size", 1008, 4096)?;
        let patch = square(cfg, "patch_size", 14, 64)?;
        let pretrain = square(cfg, "pretrain_image_size", 336, 4096)?;
        ensure!(
            size.is_multiple_of(patch) && pretrain.is_multiple_of(patch),
            "SAM3 image sizes must be multiples of the patch size"
        );
        let (grid, pretrain_grid) = (size / patch, pretrain / patch);
        ensure!(grid <= 128 && pretrain_grid <= 128, "SAM3 image grid exceeds 128 patches per side");
        let window = dim(cfg, "window_size", 24, 128)?;
        let global: Vec<usize> = if cfg["global_attn_indexes"].is_null() {
            vec![7, 15, 23, 31]
        } else {
            serde_json::from_value(cfg["global_attn_indexes"].clone()).context("SAM3 global attention indexes")?
        };
        let p = "vision_encoder.backbone";
        let blocks = (0..s.layers)
            .map(|i| Block::load(t, &format!("{p}.layers.{i}"), s, eps, false))
            .collect::<Result<_>>()?;
        let level = |stages| Level::load(t, d, output, stages);
        Ok(Self {
            patch: t
                .conv(&format!("{p}.embeddings.patch_embeddings.projection"), 3, d, patch, false)?
                .with_padding(0, 0),
            position: t.tensor(&format!("{p}.embeddings.position_embeddings"), &[1, pretrain_grid.pow(2), d])?,
            pretrain_grid,
            norm: t.norm(&format!("{p}.layer_norm"), d, eps)?,
            grid,
            size,
            blocks,
            is_global: (0..s.layers).map(|i| global.contains(&i)).collect(),
            windows: Windows::new(grid, window),
            local: Rope::new(window, window, dh, theta),
            global: Rope::new(grid, window, dh, theta),
            // The detector drops the last, pooled level. The mask head uses
            // the two larger maps only after confidence filtering.
            levels: [level(0)?, level(1)?, level(2)?],
        })
    }

    pub fn pixels(&self, rgb: &[u8], width: usize, height: usize) -> Vec<f32> {
        crate::resample::resize_bilinear_rgb8_torchvision(rgb, width, height, self.size, self.size)
            .into_iter()
            .map(|v| v as f32 / 127.5 - 1.0)
            .collect()
    }

    pub fn backbone(&self, pixels: &[f32], tick: &mut dyn FnMut() -> Result<()>) -> Result<Vec<f32>> {
        let mut x = self.patch.forward(pixels, self.size, self.size, self.patch.k).0;
        let (d, side) = (self.norm.width(), self.pretrain_grid);
        for_chunks(&mut x, d, true, |p, row| {
            let index = (p / self.grid % side) * side + (p % self.grid % side);
            for (value, position) in row.iter_mut().zip(&self.position[index * d..]) {
                *value += position;
            }
        });
        let mut x = self.norm.forward(&x, self.grid * self.grid);
        // With complete windows all the residual and feed-forward operations
        // are row-wise. Keep that ordering between consecutive local blocks.
        // Padded windows must reintroduce zeros after each pre-norm.
        let mut packed = false;
        for (block, &global) in self.blocks.iter().zip(&self.is_global) {
            let local = !global && self.windows.padded == self.grid * self.grid;
            if local != packed {
                x = if local {
                    self.windows.pack(&x, d)
                } else {
                    self.windows.unpack(&x, d)
                };
                packed = local;
            }
            block.forward(&mut x, |attn, z| {
                if global {
                    self.global.attention(attn, z)
                } else if packed {
                    self.local.attention(attn, z)
                } else {
                    let windows = self.windows.pack(z, d);
                    self.windows.unpack(&self.local.attention(attn, &windows), d)
                }
            });
            tick()?;
        }
        Ok(if packed { self.windows.unpack(&x, d) } else { x })
    }

    pub fn level(&self, backbone: &[f32], index: usize) -> Vec<f32> {
        self.levels[index].forward(backbone, self.grid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_keep_padded_borders() {
        let windows = Windows::new(3, 2);
        let x = (1..=9).map(|v| v as f32).collect::<Vec<_>>();
        let y = windows.pack(&x, 1);
        assert_eq!(y, [1., 2., 4., 5., 3., 0., 6., 0., 7., 8., 0., 0., 9., 0., 0., 0.]);
        assert_eq!(windows.unpack(&y, 1), x);
    }
}
