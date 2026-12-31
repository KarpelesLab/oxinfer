//! MiniCPM-o 5.5 audio input. The audio GGUF contains a Whisper-medium
//! encoder and a two-layer projector. The text model consumes the pooled
//! rows as embeddings between its audio delimiters.

use crate::bert::{LayerNorm, gelu_erf};
use crate::ggml::{GgmlType, GgufMatrix};
use crate::kernels::{add_inplace, for_chunks};
use crate::model::{Lin, linear_multi};
use crate::safetensors::{ModelFiles, TensorInfo};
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

fn check_shape<'a>(files: &'a ModelFiles, name: &str, shape: &[usize]) -> Result<&'a TensorInfo> {
    let info = files.info(name).with_context(|| format!("missing MiniCPM-o audio tensor {name}"))?;
    ensure!(info.shape == shape, "{name} has shape {:?}, expected {shape:?}", info.shape);
    Ok(info)
}

impl Projection {
    fn load(files: &ModelFiles, name: &str, shape: &[usize], bias: bool) -> Result<Self> {
        let no = shape[0];
        let ni = shape[1..].iter().product();
        let key = format!("{name}.weight");
        let info = check_shape(files, &key, shape)?;
        ensure!(info.dtype == "F16", "{key} must have F16 weights");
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

/// MiniCPM-o gives each query the entire current second and all earlier seconds.
fn chunk_attention(q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    crate::sd::ops::attention_fast_chunks::<CHUNK>(q, k, v, HEADS, WIDTH / HEADS)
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
                // The padding mask limits attention keys by the number of
                // mel frames. Keep enough zero padding for the last visible
                // key, and all real frames for the convolution's right tap.
                features[frames * MELS..].fill(0.0);
                let keys = (count * POOL).next_multiple_of(CHUNK).min(frames);
                used = frames.max(2 * keys);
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
            for group in y.as_chunks::<{ POOL * EMBED }>().0 {
                let start = out.len();
                out.extend_from_slice(&group[..EMBED]);
                for row in group[EMBED..].as_chunks::<EMBED>().0 {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hops_convolutions_and_pooling_round_at_different_boundaries() {
        for (samples, want) in [
            (0, 0),
            (1280, 0),
            (1281, 1),
            (1600, 1),
            (2880, 1),
            (2881, 2),
            (16_000, 10),
            (480_000, 300),
            (481_280, 300),
            (481_281, 301),
        ] {
            assert_eq!(token_count(samples), want, "{samples} samples");
        }
    }

    #[test]
    fn each_query_sees_the_whole_second_and_all_earlier_seconds() {
        // Zero scores make the result the mean index of visible keys.
        let n = 103;
        let q = vec![0.0; n * WIDTH];
        let v: Vec<_> = (0..n * WIDTH).map(|i| (i / WIDTH) as f32).collect();
        let out = crate::gpu::on_cpu(|| chunk_attention(&q, &q, &v));
        for (i, row) in out.as_chunks::<WIDTH>().0.iter().enumerate() {
            let mean = match i {
                0..50 => 24.5,
                50..100 => 49.5,
                _ => 51.0,
            };
            assert!(row.iter().all(|v| (v - mean).abs() < 1e-4), "query {i}");
        }
    }

    #[test]
    fn shared_key_and_value_packing_preserves_prefix_bits() {
        let mut rng = crate::sd::ops::Rng::new(17);
        let [q, k, v] = std::array::from_fn(|_| rng.normals(7 * CHUNK * WIDTH));
        // Two full seconds still use separate calls. From the third,
        // compare shared packing both with and without a partial tail.
        // A tail of one row uses two-pass attention, 49 rows blocked.
        for n in [100, 150, 151, 199, 350] {
            let len = n * WIDTH;
            let got = crate::gpu::on_cpu(|| chunk_attention(&q[..len], &k[..len], &v[..len]));
            assert_eq!(got.len(), len);
            for (i, rows) in q[..len].chunks(CHUNK * WIDTH).enumerate() {
                let start = i * CHUNK * WIDTH;
                let end = start + rows.len();
                let want =
                    crate::sd::ops::attention_fast_cpu(rows, &k[..end], &v[..end], rows.len() / WIDTH, end / WIDTH, HEADS, WIDTH / HEADS);
                assert!(
                    got[start..end].iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{n} rows, chunk {i}"
                );
            }
        }
    }

    #[test]
    fn plain_whisper_files_do_not_claim_the_audio_projector() {
        use crate::gguf::{Header, Tensor, Value, own_names};
        let mut h = Header::default();
        h.meta.insert("general.architecture".into(), Value::Str("whisper".into()));
        h.meta.insert("d_model".into(), Value::U(1024));
        h.meta.insert("audio_pool_step".into(), Value::U(5));
        assert!(!own_names(&h));
        h.tensors.push(Tensor {
            name: "audio_projector.linear1.weight".into(),
            ..Tensor::default()
        });
        assert!(own_names(&h));
    }

    #[test]
    fn audio_sidecar_matches_reference() {
        let Some(path) = std::env::var_os("OXINFER_TEST_MINICPMO_AUDIO") else {
            return;
        };
        let a = load(Path::new(&path)).unwrap();
        assert_eq!(a.output_dim(), 2048);
        assert!(a.encode(&[]).is_err());
        assert!(a.encode(&[0.0; 1280]).is_err());
        assert!(a.encode(&[f32::NAN; 2000]).is_err());
        // Deterministic noise bursts extend across the first attention
        // boundary and end inside a mel hop. Reference from the F16
        // sidecar using NumPy, the supplied mel bank and an explicit mask.
        let mut state = 7u32;
        let pcm: Vec<_> = (0..496_321)
            .map(|i| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                if i % 4000 < 2400 {
                    ((state >> 16) as f32 - 32768.0) / 131072.0
                } else {
                    0.0
                }
            })
            .collect();
        let y = crate::gpu::on_cpu(|| a.encode(&pcm[..19_337])).unwrap();
        assert_eq!(y.len(), 12 * 2048);
        let n = y.len();
        for (i, want) in [
            (0, -0.03870436),
            (1, -0.05977814),
            (23, -0.03889127),
            (567, 0.04966496),
            (2047, 0.01585754),
            (n - 2020, -0.00749456),
            (n - 114, 0.00453604),
            (n - 1, -0.0361174),
        ] {
            assert!((y[i] - want).abs() < 5e-4, "value {i} was {}, expected {want}", y[i]);
        }
        let norm = y.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 7.0072556).abs() < 0.01, "output norm was {norm}");

        // The last chunk has 103 real mel frames. The 101st is read by
        // conv1 even though pooling only returns ten more embeddings.
        let y = crate::gpu::on_cpu(|| a.encode(&pcm)).unwrap();
        assert_eq!(y.len(), 310 * 2048);
        for (i, want) in [(0, -0.07864394), (23, -0.00575794), (2047, 0.02074985)] {
            let v = y[309 * 2048 + i];
            assert!((v - want).abs() < 5e-4, "last row value {i} was {v}, expected {want}");
        }
    }
}
