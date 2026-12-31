//! MiniCPM-o 5.5 audio input. The audio GGUF contains a Whisper-medium
//! encoder and a two-layer projector. The text model consumes the pooled
//! rows as embeddings between its audio delimiters.

use crate::bert::{LayerNorm, gelu_erf};
use crate::ggml::{GgmlType, GgufMatrix};
use crate::kernels::{add_inplace, for_chunks};
use crate::model::{Lin, linear_multi};
use crate::safetensors::ModelFiles;
use crate::whisper::mel;
use anyhow::{Context, Result, ensure};
use std::path::Path;

const MELS: usize = 80;
const WIDTH: usize = 1024;
const HEADS: usize = 16;
const FF: usize = 4096;
const LAYERS: usize = 24;
const EMBED: usize = 2048;
const POOL: usize = 5;
const CHUNK: usize = 50; // one second after the stride-two convolution
const EPS: f32 = 1e-5;

/// Number of embeddings for `samples` mono PCM samples at 16 kHz.
/// The last partial group of five encoder frames is discarded.
pub fn token_count(samples: usize) -> usize {
    samples.div_ceil(mel::HOP).div_ceil(2) / POOL
}

struct Projection {
    w: Lin<'static>,
    b: Option<Vec<f32>>,
    ni: usize,
    no: usize,
}

fn check_shape(files: &ModelFiles, name: &str, shape: &[usize]) -> Result<()> {
    let info = files.info(name).with_context(|| format!("missing MiniCPM-o audio tensor {name}"))?;
    ensure!(info.shape == shape, "{name} has shape {:?}, expected {shape:?}", info.shape);
    Ok(())
}

impl Projection {
    fn load(files: &ModelFiles, name: &str, shape: &[usize], bias: bool) -> Result<Self> {
        let no = shape[0];
        let ni = shape[1..].iter().product();
        let key = format!("{name}.weight");
        check_shape(files, &key, shape)?;
        ensure!(files.info(&key).unwrap().dtype == "F16", "{key} must have F16 weights");
        let w = Lin::gguf(GgufMatrix::from_bytes(GgmlType::F16, files.bytes(&key)?, no, ni)?);
        let b = if bias {
            let key = format!("{name}.bias");
            if shape.len() == 3 {
                check_shape(files, &key, &[no, 1])?;
            } else {
                check_shape(files, &key, &[no])?;
            }
            Some(files.f32(&key)?)
        } else {
            None
        };
        Ok(Self { w, b, ni, no })
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let [out] = project([self], x);
        out
    }

    /// Padding one on both sides. Keep the checkpoint's [output, channel,
    /// tap] order, so the input columns have three adjacent taps per channel.
    fn conv_gelu(&self, x: &[f32], stride: usize) -> Vec<f32> {
        let channels = self.ni / 3;
        let frames = x.len() / channels;
        let mut cols = vec![0.0; frames.div_ceil(stride) * self.ni];
        for_chunks(&mut cols, self.ni, true, |i, row| {
            for tap in 0..3 {
                let t = (i * stride + tap).wrapping_sub(1);
                if t < frames {
                    for (c, &v) in x[t * channels..][..channels].iter().enumerate() {
                        row[c * 3 + tap] = v;
                    }
                }
            }
        });
        let mut y = self.forward(&cols);
        gelu(&mut y);
        y
    }
}

fn gelu(x: &mut [f32]) {
    for_chunks(x, 4096, x.len() > 65536, |_, row| row.iter_mut().for_each(|v| *v = gelu_erf(*v)));
}

/// Submit Q, K and V together to the shared CPU or accelerator matmul.
fn project<const N: usize>(ps: [&Projection; N], x: &[f32]) -> [Vec<f32>; N] {
    let ni = ps[0].ni;
    let t = x.len() / ni;
    let mut out = ps.map(|p| vec![0.0; t * p.no]);
    let mut jobs: Vec<_> = ps.iter().zip(&mut out).map(|(p, y)| (&p.w, p.no, y.as_mut_slice())).collect();
    linear_multi(&mut jobs, ni, x, t);
    for (p, y) in ps.into_iter().zip(&mut out) {
        if let Some(b) = &p.b {
            for_chunks(y, p.no, t > 4, |_, row| add_inplace(row, b));
        }
    }
    out
}

struct Layer {
    attn_ln: LayerNorm,
    q: Projection,
    k: Projection,
    v: Projection,
    out: Projection,
    mlp_ln: LayerNorm,
    up: Projection,
    down: Projection,
}

impl Layer {
    fn load(files: &ModelFiles, i: usize) -> Result<Self> {
        let base = format!("encoder.blocks.{i}");
        let attn = |name, bias| Projection::load(files, &format!("{base}.attn.{name}"), &[WIDTH, WIDTH], bias);
        Ok(Self {
            attn_ln: LayerNorm::load(files, &format!("{base}.attn_ln"), WIDTH)?,
            q: attn("query", true)?,
            k: attn("key", false)?,
            v: attn("value", true)?,
            out: attn("out", true)?,
            mlp_ln: LayerNorm::load(files, &format!("{base}.mlp_ln"), WIDTH)?,
            up: Projection::load(files, &format!("{base}.mlp.0"), &[FF, WIDTH], true)?,
            down: Projection::load(files, &format!("{base}.mlp.2"), &[WIDTH, FF], true)?,
        })
    }

    fn forward(&self, x: &mut [f32]) {
        let mut norm = x.to_vec();
        self.attn_ln.apply_rows(&mut norm, EPS);
        let [q, k, v] = project([&self.q, &self.k, &self.v], &norm);
        let att = chunk_attention(&q, &k, &v);
        add_inplace(x, &self.out.forward(&att));
        norm.copy_from_slice(x);
        self.mlp_ln.apply_rows(&mut norm, EPS);
        let mut ff = self.up.forward(&norm);
        gelu(&mut ff);
        add_inplace(x, &self.down.forward(&ff));
    }
}

/// MiniCPM-o gives each query the entire current second and all earlier
/// seconds, so each query block can use ordinary attention over a prefix.
fn chunk_attention(q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(q.len());
    for rows in q.chunks(CHUNK * WIDTH) {
        let end = out.len() + rows.len();
        out.extend(crate::sd::ops::attention_fast(
            rows,
            &k[..end],
            &v[..end],
            rows.len() / WIDTH,
            end / WIDTH,
            HEADS,
            WIDTH / HEADS,
        ));
    }
    out
}

/// Owned F16 weights of the MiniCPM-o audio sidecar.
pub struct Audio {
    conv1: Projection,
    conv2: Projection,
    pos: Vec<f32>,
    layers: Vec<Layer>,
    ln: LayerNorm,
    first: Projection,
    second: Projection,
}

/// Load a MiniCPM-o 5.5 audio encoder GGUF, including its text projector.
pub fn load(path: &Path) -> Result<Audio> {
    let h = crate::gguf::header(path)?;
    ensure!(
        h.arch() == "whisper" && crate::gguf::own_names(&h),
        "expected a MiniCPM-o Whisper audio GGUF"
    );
    for (key, expected) in [
        ("n_mel", MELS),
        ("n_fft", mel::N_FFT / 2 + 1),
        ("encoder_layers", LAYERS),
        ("encoder_attention_heads", HEADS),
        ("encoder_ffn_dim", FF),
        ("d_model", WIDTH),
        ("audio_pool_step", POOL),
    ] {
        ensure!(
            h.get(key).and_then(|v| v.as_u64()) == Some(expected as u64),
            "MiniCPM-o audio requires {key} = {expected}"
        );
    }
    let files = ModelFiles::open_file(path, false)?;
    check_shape(&files, "encoder.positional_embedding", &[mel::CHUNK_FRAMES / 2, WIDTH])?;
    Ok(Audio {
        conv1: Projection::load(&files, "encoder.conv1", &[WIDTH, MELS, 3], true)?,
        conv2: Projection::load(&files, "encoder.conv2", &[WIDTH, WIDTH, 3], true)?,
        pos: files.f32("encoder.positional_embedding")?,
        layers: (0..LAYERS).map(|i| Layer::load(&files, i)).collect::<Result<_>>()?,
        ln: LayerNorm::load(&files, "encoder.ln_post", WIDTH)?,
        first: Projection::load(&files, "audio_projector.linear1", &[EMBED, WIDTH], true)?,
        second: Projection::load(&files, "audio_projector.linear2", &[EMBED, EMBED], true)?,
    })
}

impl Audio {
    /// Width of each embedding expected by the text model.
    pub fn output_dim(&self) -> usize {
        EMBED
    }

    /// Project 16 kHz mono samples to consecutive rows of text embeddings.
    pub fn encode(&self, pcm16k: &[f32]) -> Result<Vec<f32>> {
        let tokens = token_count(pcm16k.len());
        ensure!(tokens > 0, "audio is too short for one MiniCPM-o embedding");
        ensure!(pcm16k.iter().all(|s| s.is_finite()), "non-finite audio sample");
        let mut out = Vec::with_capacity(tokens * EMBED);
        for clip in pcm16k.chunks(mel::CHUNK_SAMPLES) {
            let count = token_count(clip.len());
            if count == 0 {
                continue;
            }
            let mut features = mel::log_mel(clip, MELS).data;
            let frames = clip.len().div_ceil(mel::HOP);
            let mut used = frames;
            if pcm16k.len() > mel::CHUNK_SAMPLES {
                // The processor stacks 30-second chunks with zero mel padding.
                // For a partial last chunk only keys visible from its last
                // requested output are needed. The padding mask uses mel frames.
                features[frames * MELS..].fill(0.0);
                used = 2 * (count * POOL).next_multiple_of(CHUNK).min(frames);
            }
            let conv = self.conv1.conv_gelu(&features[..used * MELS], 1);
            let mut x = self.conv2.conv_gelu(&conv, 2);
            for (v, p) in x.iter_mut().zip(&self.pos) {
                *v += p;
            }
            for layer in &self.layers {
                layer.forward(&mut x);
            }
            self.ln.apply_rows(&mut x, EPS);
            let mut h = self.first.forward(&x[..count * POOL * WIDTH]);
            h.iter_mut().for_each(|v| *v = v.max(0.0));
            let y = self.second.forward(&h);
            for group in y.chunks_exact(POOL * EMBED) {
                let start = out.len();
                out.extend_from_slice(&group[..EMBED]);
                for row in group[EMBED..].chunks_exact(EMBED) {
                    add_inplace(&mut out[start..], row);
                }
                for v in &mut out[start..] {
                    *v /= POOL as f32;
                }
            }
        }
        ensure!(out.iter().all(|v| v.is_finite()), "non-finite MiniCPM-o audio embedding");
        Ok(out)
    }
}
