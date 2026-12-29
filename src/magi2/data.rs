//! Packing latents and text into the transformers' sequences (`inference/pipeline/
//! preview_data_proxy.py`, `refiner_data_proxy.py`): token rows, modalities, rotary coordinates
//! and the per-token diffusion time, and unpacking the velocities.
//!
//! Per item of a batch (the guidance branches of a step), in order: the video latent's `T x H x
//! W` tokens (raster order), the audio latent's rows, the text rows, then for each reference
//! image its pooled text row (routed as text) and its latent's tokens (routed as video).
//! Coordinates: video `(t, h, w)` on its own grid; audio `(i, 0, 0)` rescaled to a grid of
//! `(L - 1) / 8 + 1` steps; text at `(-n .. -1, 0, 0)` with a reference size of 1 (so every text
//! row has the same, null, rotation); a reference image `k` at time `T + 2 + k`.

use super::dit::Packed;
use super::nn::{AUDIO, Coord, TEXT, VIDEO, grid_coords};

/// A reference image: its latent (`[c, h, w]`) and its text row (the prompt's hidden states
/// pooled over its `<Figure N>` tokens).
#[derive(Clone, Debug)]
pub struct RefImage {
    pub latent: Vec<f32>,
    pub h: usize,
    pub w: usize,
    pub token: Vec<f32>,
}

/// One item of a preview batch.
#[derive(Clone, Debug)]
pub struct Item<'a> {
    /// `[c, t, h, w]`.
    pub video: &'a [f32],
    /// `[l, c_audio]`.
    pub audio: &'a [f32],
    /// `[n, text_dim]`.
    pub text: &'a [f32],
    pub images: &'a [RefImage],
    /// The diffusion time of the video and audio tokens (`t / 1000`).
    pub t: f32,
}

/// Sizes shared by a batch's items.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub c: usize,
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub audio_c: usize,
    pub text_dim: usize,
    /// Sinusoid width of the per-token time (0: none).
    pub time_channels: usize,
}

/// `sinusoidal_embedding_1d(dim, t)`: `cos` then `sin` of `1000 t * 10000^(-i / (dim / 2))`.
pub fn time_embedding(dim: usize, t: f32) -> Vec<f32> {
    let half = dim / 2;
    let p = t * 1000.0;
    let mut out = vec![0f32; dim];
    for i in 0..half {
        let f = (-(10000f32.ln()) * i as f32 / half as f32).exp();
        let a = p * f;
        out[i] = a.cos();
        out[half + i] = a.sin();
    }
    out
}

/// `[c, t, h, w]` to `[t h w, c]`.
pub fn tokens_of(lat: &[f32], c: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n * c];
    for ch in 0..c {
        for i in 0..n {
            out[i * c + ch] = lat[ch * n + i];
        }
    }
    out
}

/// `[n, c]` (the first `c` of rows `cin` wide) to `[c, n]`.
pub fn latent_of(rows: &[f32], cin: usize, c: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; c * n];
    for i in 0..n {
        for ch in 0..c {
            out[ch * n + i] = rows[i * cin + ch];
        }
    }
    out
}

/// Rows of `c` values (tight: `Packed::off`, the rest of `cin` implied zeros).
fn push_rows(p: &mut Packed, rows: &[f32], c: usize, m: u8) {
    let n = rows.len().checked_div(c).unwrap_or(0);
    if p.off.is_empty() {
        p.off.push(p.x.len());
    }
    p.x.extend_from_slice(&rows[..n * c]);
    for _ in 0..n {
        p.off.push(p.off[p.off.len() - 1] + c);
        p.modality.push(m);
    }
    debug_assert_eq!(*p.off.last().unwrap(), p.x.len());
}

/// The preview's packed batch (`Magi2DataProxy.process_input`).
pub fn pack_preview(items: &[Item], d: &Dims) -> Packed {
    let cin = d.c.max(d.audio_c).max(d.text_dim);
    let mut p = Packed {
        cin,
        cu: vec![0],
        ..Default::default()
    };
    let nv = d.t * d.h * d.w;
    for it in items {
        let start = p.len();
        push_rows(&mut p, &tokens_of(it.video, d.c, nv), d.c, VIDEO);
        push_rows(&mut p, it.audio, d.audio_c, AUDIO);
        push_rows(&mut p, it.text, d.text_dim, TEXT);
        let na = it.audio.len() / d.audio_c.max(1);
        let nt = it.text.len() / d.text_dim.max(1);
        p.coords.extend(grid_coords([d.t, d.h, d.w], [d.t, d.h, d.w], [0.0; 3]));
        p.coords
            .extend(grid_coords([na, 1, 1], [na.saturating_sub(1) / 8 + 1, 1, 1], [0.0; 3]));
        p.coords.extend(grid_coords([nt, 1, 1], [1, 1, 1], [-(nt as f32), 0.0, 0.0]));
        let mut times = vec![(it.t, nv + na), (0.0, nt)];
        for (k, im) in it.images.iter().enumerate() {
            push_rows(&mut p, &im.token, d.text_dim, TEXT);
            push_rows(&mut p, &tokens_of(&im.latent, d.c, im.h * im.w), d.c, VIDEO);
            let off = (d.t + 2 + k) as f32;
            let (h, w) = (im.h as f32, im.w as f32);
            p.coords.push([off, -1.0, -1.0, 1.0, h, w, 1.0, h, w]);
            p.coords.extend(grid_coords([1, im.h, im.w], [1, im.h, im.w], [off, 0.0, 0.0]));
            times.push((0.0, 1 + im.h * im.w));
        }
        if d.time_channels > 0 {
            for (t, n) in times {
                let e = time_embedding(d.time_channels, t);
                for _ in 0..n {
                    p.time.extend_from_slice(&e);
                }
            }
        }
        debug_assert_eq!(p.coords.len(), p.len());
        let _ = start;
        p.cu.push(p.len());
    }
    p
}

/// The video (`[c, t, h, w]`) and audio (`[l, c_audio]`) velocities of each item of a packed
/// preview batch's output (`out`: `[tokens, cout]`).
pub fn unpack_preview(out: &[f32], cout: usize, p: &Packed, d: &Dims) -> Vec<(Vec<f32>, Vec<f32>)> {
    let nv = d.t * d.h * d.w;
    p.cu.windows(2)
        .map(|w| {
            let s = w[0];
            let video = latent_of(&out[s * cout..(s + nv) * cout], cout, d.c, nv);
            let na = (s + nv..w[1]).take_while(|&i| p.modality[i] == AUDIO).count();
            let mut audio = vec![0f32; na * d.audio_c];
            for i in 0..na {
                audio[i * d.audio_c..(i + 1) * d.audio_c].copy_from_slice(&out[(s + nv + i) * cout..(s + nv + i) * cout + d.audio_c]);
            }
            (video, audio)
        })
        .collect()
}

/// The refiner's sequence (`Magi2RefinerDataProxy.process_input`, one item): video tokens,
/// audio rows, text rows (no reference audio or video).
pub fn pack_refiner(video: &[f32], audio: &[f32], text: &[f32], d: &Dims) -> Packed {
    let cin = d.c.max(d.audio_c).max(d.text_dim);
    let mut p = Packed { cin, ..Default::default() };
    let nv = d.t * d.h * d.w;
    push_rows(&mut p, &tokens_of(video, d.c, nv), d.c, VIDEO);
    push_rows(&mut p, audio, d.audio_c, AUDIO);
    push_rows(&mut p, text, d.text_dim, TEXT);
    let na = audio.len() / d.audio_c.max(1);
    let nt = text.len() / d.text_dim.max(1);
    p.coords.extend(grid_coords([d.t, d.h, d.w], [d.t, d.h, d.w], [0.0; 3]));
    p.coords
        .extend(grid_coords([na, 1, 1], [na.saturating_sub(1) / 8 + 1, 1, 1], [0.0; 3]));
    p.coords.extend(grid_coords([nt, 1, 1], [1, 1, 1], [-(nt as f32), 0.0, 0.0]));
    p.cu = vec![0, p.len()];
    p
}

/// Coordinates of every row (tests).
pub fn coords_of(p: &Packed) -> &[Coord] {
    &p.coords
}
