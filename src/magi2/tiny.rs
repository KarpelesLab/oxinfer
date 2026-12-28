//! Tiny random MAGI-2 checkpoints (noise from a fixed-seed generator, every value exact in
//! bf16) and the inputs of the parity tests against the preview's Python reference: the Rust
//! side writes the files ([`write_fixture`]), `tools/magi2_tiny_ref.py` runs the reference's own
//! modules on them (pure-torch stand-ins for its Triton / FlashAttention kernels) and stores the
//! outputs in `tests/data/magi2_tiny_ref.json`, which the tests compare with.
//!
//! The preview: 4 layers of 64 (4 query heads of 16 over 2 key / value heads), 4 hyper-connection
//! streams, multi-modality layers 0 and 3, MoE layers 1 and 2 (2 heads of 32, 4 experts each, 2
//! per token, experts 16 wide). The refiner: 3 layers of 64, multi-modality layers 0 and 2,
//! window attention over blocks of 2 x 2 x 2 with a radius of one block.

use super::config::{DitConfig, MhcLayout, MoeConfig, RefinerConfig};
use anyhow::Result;
use serde_json::{Value, json};
use std::path::Path;

pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    /// Uniform in `[-1, 1)`, rounded to bf16.
    pub(crate) fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
        half::bf16::from_f32(v).to_f32()
    }
}

/// Float32 tensors of one safetensors file (also how the CLI saves latents).
#[derive(Default)]
pub struct Tensors {
    pub(crate) list: Vec<(String, Vec<usize>, Vec<f32>)>,
}

impl Tensors {
    pub(crate) fn add(&mut self, rng: &mut Rng, name: &str, shape: &[usize], scale: f32, bias: f32) {
        let n: usize = shape.iter().product();
        let v = (0..n).map(|_| half::bf16::from_f32(bias + scale * rng.next()).to_f32()).collect();
        self.list.push((name.to_string(), shape.to_vec(), v));
    }

    pub fn put(&mut self, name: &str, shape: &[usize], v: Vec<f32>) {
        self.list.push((name.to_string(), shape.to_vec(), v));
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        let mut head = serde_json::Map::new();
        let mut off = 0usize;
        for (n, s, v) in &self.list {
            head.insert(
                n.clone(),
                json!({"dtype": "F32", "shape": s, "data_offsets": [off, off + 4 * v.len()]}),
            );
            off += 4 * v.len();
        }
        head.insert("__metadata__".into(), json!({"format": "pt"}));
        let mut h = serde_json::to_vec(&Value::Object(head))?;
        while h.len() % 8 != 0 {
            h.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + h.len() + off);
        out.extend_from_slice(&(h.len() as u64).to_le_bytes());
        out.extend_from_slice(&h);
        for (_, _, v) in &self.list {
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(path, out)?;
        Ok(())
    }
}

/// The tiny preview's config (mirrored in `tools/magi2_tiny_ref.py`).
pub fn preview_config() -> DitConfig {
    let mut c = DitConfig::preview();
    c.layers = 4;
    c.hidden = 64;
    c.head_dim = 16;
    c.kv_heads = 2;
    c.video_in = 8;
    c.audio_in = 6;
    c.text_in = 12;
    c.ffn = 128;
    c.mm_layers = vec![0, 3];
    c.streams = 4;
    c.sink_tokens = 1;
    c.moe = MoeConfig {
        experts: 4,
        top_k: 2,
        heads: 2,
        expert_inter: 16,
        shared_inter: 16,
        modality_inter: 16,
        route_scale: 2.5,
        route_norm: true,
        sigmoid: true,
        layers: vec![1, 2],
    };
    c.mhc = MhcLayout::Preview;
    c.time_channels = 16;
    c
}

/// The tiny refiner's config.
pub fn refiner_config() -> RefinerConfig {
    let mut c = RefinerConfig::release();
    c.layers = 3;
    c.hidden = 64;
    c.head_dim = 16;
    c.kv_heads = 2;
    c.video_in = 8;
    c.audio_in = 6;
    c.text_in = 12;
    c.ffn = 168;
    c.mm_layers = vec![0, 2];
    c.block = [2, 2, 2];
    c.radius = [1, 1, 1];
    c
}

fn adapters(t: &mut Tensors, r: &mut Rng, width: usize, vin: usize, ain: usize, tin: usize, hd: usize) {
    t.add(r, "pre_adapter.video_embedder.weight", &[width, vin], 0.6, 0.0);
    t.add(r, "pre_adapter.video_embedder.bias", &[width], 0.2, 0.0);
    t.add(r, "pre_adapter.audio_embedder.weight", &[width, ain], 0.6, 0.0);
    t.add(r, "pre_adapter.audio_embedder.bias", &[width], 0.2, 0.0);
    t.add(r, "pre_adapter.text_embedder.weight", &[width, tin], 0.5, 0.0);
    t.add(r, "pre_adapter.text_embedder.bias", &[width], 0.2, 0.0);
    t.put("pre_adapter.rope.bands", &[hd / 8], super::nn::freq_bands(hd / 8));
    t.add(r, "post_adapter.final_norm_video.weight", &[width], 0.3, 0.0);
    t.add(r, "post_adapter.final_norm_audio.weight", &[width], 0.3, 0.0);
    t.add(
        r,
        "post_adapter.final_linear_video.weight",
        &[vin, width],
        1.0 / (width as f32).sqrt(),
        0.0,
    );
    t.add(
        r,
        "post_adapter.final_linear_audio.weight",
        &[ain, width],
        1.0 / (width as f32).sqrt(),
        0.0,
    );
}

#[allow(clippy::too_many_arguments)]
fn attention(t: &mut Tensors, r: &mut Rng, p: &str, h: usize, hq: usize, hkv: usize, hd: usize, nm: usize, sinks: usize, gate: bool) {
    let s = 1.5 / (h as f32).sqrt();
    t.add(r, &format!("{p}.pre_norm.weight"), &[nm * h], 0.3, 0.0);
    t.add(r, &format!("{p}.linear_qkv.weight"), &[nm * (hq + 2 * hkv) * hd, h], s, 0.0);
    if gate {
        t.add(r, &format!("{p}.linear_g.weight"), &[nm * hq, h], s, 0.0);
    }
    t.add(
        r,
        &format!("{p}.linear_proj.weight"),
        &[nm * h, hq * hd],
        1.0 / ((hq * hd) as f32).sqrt(),
        0.0,
    );
    t.add(r, &format!("{p}.q_norm.weight"), &[nm * hd], 0.3, 0.0);
    t.add(r, &format!("{p}.k_norm.weight"), &[nm * hd], 0.3, 0.0);
    if sinks > 0 {
        t.add(r, &format!("{p}.sinks"), &[sinks, hq], 1.0, 0.0);
    }
}

/// The tiny preview checkpoint's tensors.
pub(crate) fn preview_tensors(c: &DitConfig, seed: u64) -> Tensors {
    let mut t = Tensors::default();
    let r = &mut Rng(seed);
    let (h, n) = (c.hidden, c.streams);
    adapters(&mut t, r, c.width(), c.video_in, c.audio_in, c.text_in, c.head_dim);
    for l in 0..c.layers {
        let p = format!("block.layers.{l}");
        let nm = c.modalities(l);
        attention(
            &mut t,
            r,
            &format!("{p}.attention"),
            h,
            c.heads(),
            c.kv_heads,
            c.head_dim,
            nm,
            c.sink_tokens,
            true,
        );
        for s in ["attn", "mlp"] {
            for w in ["pre", "post", "res"] {
                t.add(r, &format!("{p}.mhc_alpha_{w}_{s}"), &[1], 0.5, 1.0);
            }
            t.add(r, &format!("{p}.mhc_bias_pre_{s}"), &[n], 1.0, 0.0);
            t.add(r, &format!("{p}.mhc_bias_post_{s}"), &[n], 1.0, 0.0);
            t.add(r, &format!("{p}.mhc_bias_res_{s}"), &[n, n], 2.0, 0.0);
            t.add(r, &format!("{p}.mhc_phi_fused_{s}"), &[n * h, 2 * n + n * n], 2.0, 0.0);
        }
        t.add(r, &format!("{p}.mhc_norm.weight"), &[nm * n * h], 0.3, 0.0);
        let mp = format!("{p}.mlp");
        let si = 1.0 / (h as f32).sqrt();
        if c.is_moe(l) {
            let m = &c.moe;
            let ne = m.heads * m.experts;
            let dh = h / m.heads;
            t.add(r, &format!("{mp}.pre_norm.weight"), &[3 * h], 0.3, 0.0);
            t.add(r, &format!("{mp}.split_linear.weight"), &[h, h], 1.5 * si, 0.0);
            t.add(r, &format!("{mp}.merge_linear.weight"), &[h, h], si, 0.0);
            t.add(
                r,
                &format!("{mp}.shared_expert_fc1.weight"),
                &[2 * m.shared_inter, h],
                1.5 * si,
                0.0,
            );
            t.add(
                r,
                &format!("{mp}.shared_expert_fc2.weight"),
                &[h, m.shared_inter],
                1.0 / (m.shared_inter as f32).sqrt(),
                0.0,
            );
            t.add(
                r,
                &format!("{mp}.modality_specific_shared_expert_fc1.weight"),
                &[3 * 2 * m.modality_inter, h],
                1.5 * si,
                0.0,
            );
            t.add(
                r,
                &format!("{mp}.modality_specific_shared_expert_fc2.weight"),
                &[3 * h, m.modality_inter],
                1.0 / (m.modality_inter as f32).sqrt(),
                0.0,
            );
            t.add(r, &format!("{mp}.moe_mlp.gate"), &[ne, dh], 0.5, 0.0);
            t.add(
                r,
                &format!("{mp}.moe_mlp.W_gate"),
                &[ne, dh, m.expert_inter],
                1.5 / (dh as f32).sqrt(),
                0.0,
            );
            t.add(
                r,
                &format!("{mp}.moe_mlp.W_up"),
                &[ne, dh, m.expert_inter],
                1.5 / (dh as f32).sqrt(),
                0.0,
            );
            t.add(
                r,
                &format!("{mp}.moe_mlp.W_down"),
                &[ne, m.expert_inter, dh],
                1.0 / (m.expert_inter as f32).sqrt(),
                0.0,
            );
            t.add(r, &format!("{mp}.moe_mlp.router.expert_bias"), &[ne], 0.1, 0.0);
            t.put(&format!("{mp}.moe_mlp.router.expert_bias_ema"), &[ne], vec![0.0; ne]);
        } else {
            t.add(r, &format!("{mp}.pre_norm.weight"), &[nm * h], 0.3, 0.0);
            t.add(r, &format!("{mp}.{}.weight", c.dense_up), &[nm * 2 * c.ffn, h], 1.5 * si, 0.0);
            t.add(
                r,
                &format!("{mp}.down_proj.weight"),
                &[nm * h, c.ffn],
                1.0 / (c.ffn as f32).sqrt(),
                0.0,
            );
        }
    }
    t
}

/// The tiny refiner checkpoint's tensors.
pub(crate) fn refiner_tensors(c: &RefinerConfig, seed: u64) -> Tensors {
    let mut t = Tensors::default();
    let r = &mut Rng(seed);
    let h = c.hidden;
    adapters(&mut t, r, h, c.video_in, c.audio_in, c.text_in, c.head_dim);
    for l in 0..c.layers {
        let p = format!("block.layers.{l}");
        let nm = c.modalities(l);
        attention(
            &mut t,
            r,
            &format!("{p}.attention"),
            h,
            c.heads(),
            c.kv_heads,
            c.head_dim,
            nm,
            0,
            c.gating,
        );
        let si = 1.0 / (h as f32).sqrt();
        t.add(r, &format!("{p}.mlp.pre_norm.weight"), &[nm * h], 0.3, 0.0);
        t.add(r, &format!("{p}.mlp.up_gate_proj.weight"), &[nm * 2 * c.ffn, h], 1.5 * si, 0.0);
        t.add(
            r,
            &format!("{p}.mlp.down_proj.weight"),
            &[nm * h, c.ffn],
            0.5 / (c.ffn as f32).sqrt(),
            0.0,
        );
    }
    t
}

/// The parity runs' sizes (mirrored in `tools/magi2_tiny_ref.py`).
pub mod sizes {
    /// The preview's latent grid, audio rows, prompt rows and negative prompt rows.
    pub const T: usize = 2;
    pub const H: usize = 2;
    pub const W: usize = 3;
    pub const AUDIO: usize = 5;
    pub const TEXT: usize = 3;
    pub const NULL: usize = 2;
    pub const STEPS: usize = 3;
    pub const SHIFT: f32 = 7.0;
    pub const VIDEO_CFG: f32 = 5.0;
    pub const AUDIO_CFG: f32 = 7.0;
    /// The refiner's grid (after the upscale) and steps.
    pub const RT: usize = 3;
    pub const RH: usize = 4;
    pub const RW: usize = 6;
    pub const R_STEPS: usize = 2;
    pub const R_SHIFT: f32 = 5.0;
    pub const R_CFG: f32 = 2.0;
}

/// The inputs: noise latents of the preview (`video` `[8, T, H, W]`, `audio` `[AUDIO, 6]`), the
/// prompt rows (`text`, `null`), a reference image (`image` `[8, 2, 2]`, its `token` row) and
/// the refiner's starting noise (`rnoise` `[8, RT, RH, RW]`).
pub(crate) fn inputs(seed: u64) -> Tensors {
    use sizes::*;
    let mut t = Tensors::default();
    let r = &mut Rng(seed);
    t.add(r, "video", &[8, T, H, W], 1.5, 0.0);
    t.add(r, "audio", &[AUDIO, 6], 1.5, 0.0);
    t.add(r, "text", &[TEXT, 12], 1.0, 0.0);
    t.add(r, "null", &[NULL, 12], 1.0, 0.0);
    t.add(r, "image", &[8, 2, 2], 1.0, 0.0);
    t.add(r, "token", &[12], 1.0, 0.0);
    t.add(r, "rnoise", &[8, RT, RH, RW], 1.5, 0.0);
    t
}

pub const PREVIEW_SEED: u64 = 11;
pub const REFINER_SEED: u64 = 12;
pub const INPUT_SEED: u64 = 13;

/// Writes `preview/model.safetensors`, `refiner/model.safetensors` and
/// `inputs/model.safetensors`.
pub fn write_fixture(dir: &Path) -> Result<()> {
    preview_tensors(&preview_config(), PREVIEW_SEED).write(&dir.join("preview").join("model.safetensors"))?;
    refiner_tensors(&refiner_config(), REFINER_SEED).write(&dir.join("refiner").join("model.safetensors"))?;
    inputs(INPUT_SEED).write(&dir.join("inputs").join("model.safetensors"))
}

#[cfg(test)]
mod tests {
    use super::sizes::*;
    use super::*;
    use crate::magi2::data::{Dims, RefImage};
    use crate::magi2::dit::Dit;
    use crate::magi2::pipeline::{self, Cond};
    use crate::magi2::refiner::Refiner;
    use crate::magi2::sampler::{UniPc, zero_snr_sigmas};
    use crate::model::Quant;
    use crate::safetensors::ModelFiles;

    fn reference() -> Value {
        let s = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/magi2_tiny_ref.json")).unwrap();
        serde_json::from_str(&s).unwrap()
    }

    fn arr(v: &Value) -> Vec<f32> {
        v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
    }

    /// Max abs difference over the reference's max magnitude.
    fn rel(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let m = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        a.iter().zip(b).fold(0f32, |d, (x, y)| d.max((x - y).abs())) / m
    }

    #[test]
    #[ignore = "writes the fixture for tools/magi2_tiny_ref.py into $MAGI2_TINY_DIR"]
    fn write_tiny_fixture() {
        let dir = std::env::var("MAGI2_TINY_DIR").expect("MAGI2_TINY_DIR");
        write_fixture(Path::new(&dir)).unwrap();
    }

    struct Fx {
        dir: std::path::PathBuf,
        preview: ModelFiles,
        refiner: ModelFiles,
        inputs: ModelFiles,
    }

    impl Drop for Fx {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn fixture(name: &str) -> Fx {
        let dir = crate::snapshot::test_dir().join(format!("magi2-{name}"));
        write_fixture(&dir).unwrap();
        Fx {
            preview: ModelFiles::open(&dir.join("preview"), false).unwrap(),
            refiner: ModelFiles::open(&dir.join("refiner"), false).unwrap(),
            inputs: ModelFiles::open(&dir.join("inputs"), false).unwrap(),
            dir,
        }
    }

    fn dims() -> Dims {
        Dims {
            c: 8,
            t: T,
            h: H,
            w: W,
            audio_c: 6,
            text_dim: 12,
            time_channels: 16,
        }
    }

    #[test]
    fn schedules_match_the_reference() {
        let r = reference();
        let s = UniPc::new(100, 7.0);
        let ts: Vec<i64> = r["unipc_100_7"]["timesteps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        assert_eq!(s.timesteps, ts);
        assert!(rel(&s.sigmas, &arr(&r["unipc_100_7"]["sigmas"])) < 1e-6);
        let s = UniPc::new(5, 5.0);
        let ts: Vec<i64> = r["unipc_5_5"]["timesteps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        assert_eq!(s.timesteps, ts);
        let z = zero_snr_sigmas();
        let want = r["zero_snr_220"].as_f64().unwrap() as f32;
        assert!((z[220] - want).abs() < 1e-6, "{} vs {want}", z[220]);
    }

    #[test]
    fn preview_forward_matches_the_reference() {
        let r = reference();
        let fx = fixture("forward");
        let dit = Dit::load(preview_config(), &fx.preview, Quant::Bf16).unwrap();
        let get = |n: &str| fx.inputs.f32(n).unwrap();
        let (video, audio, text, null) = (get("video"), get("audio"), get("text"), get("null"));
        let img = RefImage {
            latent: get("image"),
            h: 2,
            w: 2,
            token: get("token"),
        };
        let d = dims();
        let t0 = UniPc::new(STEPS, SHIFT).timesteps[0] as f32 / 1000.0;
        let imgs = [img];
        let items = [
            crate::magi2::data::Item {
                video: &video,
                audio: &audio,
                text: &text,
                images: &imgs,
                t: t0,
            },
            crate::magi2::data::Item {
                video: &video,
                audio: &audio,
                text: &null,
                images: &imgs,
                t: t0,
            },
        ];
        let p = crate::magi2::data::pack_preview(&items, &d);
        let want_coords = arr(&r["preview"]["coords"]);
        let got_coords: Vec<f32> = p.coords.iter().flatten().copied().collect();
        assert!(rel(&got_coords, &want_coords) < 1e-6, "coordinates");
        let out = dit.forward(&p).unwrap();
        let e = rel(&out, &arr(&r["preview"]["first_out"]));
        eprintln!("magi2 parity: preview forward {e:.2e}");
        assert!(e < 1e-5, "first forward: {e}");
    }

    #[test]
    fn preview_sampling_matches_the_reference() {
        let r = reference();
        let fx = fixture("sampling");
        let dit = Dit::load(preview_config(), &fx.preview, Quant::Bf16).unwrap();
        let get = |n: &str| fx.inputs.f32(n).unwrap();
        let cond = Cond {
            text: get("text"),
            null: get("null"),
            images: vec![RefImage {
                latent: get("image"),
                h: 2,
                w: 2,
                token: get("token"),
            }],
        };
        let mut s = crate::magi2::config::SampleConfig::preview();
        s.steps = STEPS;
        s.shift = SHIFT;
        s.video_cfg = VIDEO_CFG;
        s.audio_cfg = AUDIO_CFG;
        let f = |p: &crate::magi2::dit::Packed| dit.forward(p);
        let (v, a) = pipeline::sample_preview(&f, 8, &cond, &dims(), get("video"), get("audio"), &s, &mut |_, _| {}).unwrap();
        let ev = rel(&v, &arr(&r["preview"]["latent"]));
        let ea = rel(&a, &arr(&r["preview"]["audio"]));
        eprintln!("magi2 parity: preview 3 guided steps: video {ev:.2e}, audio {ea:.2e}");
        assert!(ev < 5e-5 && ea < 5e-5, "video {ev}, audio {ea}");
    }

    #[test]
    fn refiner_matches_the_reference() {
        let r = reference();
        let fx = fixture("refiner");
        let rf = Refiner::load(refiner_config(), &fx.refiner, Quant::Bf16).unwrap();
        let get = |n: &str| fx.inputs.f32(n).unwrap();
        // The upscale of the preview's input latent.
        let up = pipeline::trilinear(&get("video"), 8, [T, H, W], [RT, RH, RW]);
        assert!(rel(&up, &arr(&r["refiner"]["upscaled"])) < 1e-5, "trilinear");
        let d = Dims {
            t: RT,
            h: RH,
            w: RW,
            time_channels: 0,
            ..dims()
        };
        let x = get("rnoise");
        let p = crate::magi2::data::pack_refiner(&x, &[], &get("text"), &d);
        let out = rf.forward(&p, [RT, RH, RW]).unwrap();
        let e = rel(&out, &arr(&r["refiner"]["first_out"]));
        eprintln!("magi2 parity: refiner forward {e:.2e}");
        assert!(e < 1e-5, "refiner forward: {e}");
        // Two guided steps from the noise.
        let mut s = crate::magi2::config::SampleConfig::preview();
        s.refiner_steps = R_STEPS;
        s.refiner_shift = R_SHIFT;
        s.refiner_video_cfg = R_CFG;
        s.refiner_noise_value = 0;
        let f = |p: &crate::magi2::dit::Packed| rf.forward(p, [RT, RH, RW]);
        // `refine` upscales from (t + 1) / 2 frames: start from the noise as an already-upscaled
        // latent of the same size by giving it the target grid.
        let mut sch = UniPc::new(R_STEPS, R_SHIFT);
        let mut lat = x.clone();
        for _ in 0..R_STEPS {
            let c = f(&crate::magi2::data::pack_refiner(&lat, &[], &get("text"), &d)).unwrap();
            let u = f(&crate::magi2::data::pack_refiner(&lat, &[], &get("null"), &d)).unwrap();
            let nv = RT * RH * RW;
            let c = crate::magi2::data::latent_of(&c[..nv * 8], 8, 8, nv);
            let u = crate::magi2::data::latent_of(&u[..nv * 8], 8, 8, nv);
            lat = sch.step(&crate::magi2::sampler::cfg(&c, &u, R_CFG), &lat);
        }
        let e = rel(&lat, &arr(&r["refiner"]["latent"]));
        eprintln!("magi2 parity: refiner 2 guided steps {e:.2e}");
        assert!(e < 5e-5, "refiner steps: {e}");
        let _ = s;
    }
}
