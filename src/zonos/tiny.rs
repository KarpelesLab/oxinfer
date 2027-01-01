//! A tiny random ZONOS3 backbone as its GGUF file (uniform noise from a fixed-seed generator:
//! deterministic, meaningless) for the tests of the loaders without a released one:
//! [`write_lm`] writes the file, [`run_lm`] loads it on the CPU and runs two rows;
//! [`write_codec`] and [`run_codec`] do the same for the codec decoder, [`write_speaker`] and
//! [`run_speaker`] for the speaker encoder, and [`write_release`] / [`run_release`] for a
//! whole model folder (backbone, codec, speaker encoder, a voice).

use super::file::Gg;
use super::lm::Lm;
use crate::deepseek4::tiny::{Meta, gguf_bytes};
use anyhow::Result;
use std::path::Path;

/// Writes the backbone to the GGUF file `path`: width 32, a Gated DeltaNet layer (2 heads of
/// 8) then an attention layer (4 heads of 8 over 2), a dense MLP then a mixture of 2 latent
/// experts, 2 codebooks of 16 codes, one condition of 10 buckets.
pub fn write_lm(path: &Path) -> Result<()> {
    write_lm_sized(path, 40)
}

/// [`write_lm`] with a text vocabulary of `text` (the byte tokenizer's ids shifted by 4 need
/// 260).
fn write_lm_sized(path: &Path, text: usize) -> Result<()> {
    let (d, nh, nkv, hd, gh, ghd, k) = (32usize, 4usize, 2usize, 8usize, 2usize, 8usize, 4usize);
    let (ncb, cs, spk, ffn, n_exp, latent, hidden, buckets) = (2usize, 16usize, 12usize, 48usize, 2usize, 16usize, 24usize, 10usize);
    let (av, inner, layers) = (cs + 2, gh * ghd, 2usize);
    let mut t = crate::flux::tiny::Tensors::new(0x20);
    let mut w = |n: &str, shape: &[usize]| {
        let fan = *shape.last().unwrap() as f32;
        t.add(n, shape, 2.0 / fan.sqrt(), 0.0)
    };
    for i in 0..ncb {
        w(&format!("audio_embd.{i}.weight"), &[av, d]);
    }
    w("text_embd.weight", &[text + 1, d]);
    w("blk.0.gdn_A_log", &[gh]);
    w("blk.0.gdn_in.weight", &[4 * inner + 2 * gh, d]);
    w("blk.0.gdn_conv.weight", &[3 * inner, k]);
    w("blk.0.gdn_norm.weight", &[ghd]);
    w("blk.0.gdn_dt_bias", &[gh]);
    w("blk.0.attn_output.weight", &[d, inner]);
    w("blk.0.ffn_up.weight", &[ffn, d]);
    w("blk.0.ffn_gate.weight", &[ffn, d]);
    w("blk.0.ffn_down.weight", &[d, ffn]);
    w("blk.1.attn_q.weight", &[nh * hd, d]);
    w("blk.1.attn_k.weight", &[nkv * hd, d]);
    w("blk.1.attn_v.weight", &[nkv * hd, d]);
    w("blk.1.attn_temp", &[nh]);
    w("blk.1.attn_gate.weight", &[nh, d]);
    w("blk.1.attn_output.weight", &[d, nh * hd]);
    w("blk.1.router.weight", &[n_exp, d]);
    w("blk.1.router_norm.weight", &[d]);
    w("blk.1.router_bias", &[n_exp]);
    w("blk.1.ffn_latent_down.weight", &[latent, d]);
    w("blk.1.ffn_latent_up.weight", &[d, latent]);
    w("blk.1.ffn_gate_exps.weight", &[n_exp, hidden, latent]);
    w("blk.1.ffn_up_exps.weight", &[n_exp, hidden, latent]);
    w("blk.1.ffn_down_exps.weight", &[n_exp, latent, hidden]);
    for l in 0..layers {
        w(&format!("blk.{l}.attn_norm.weight"), &[d]);
        w(&format!("blk.{l}.ffn_norm.weight"), &[d]);
    }
    w("output.weight", &[ncb * av, d]);
    w("output_norm.weight", &[d]);
    w("speaker_proj.weight", &[d, spk]);
    w("speaker_proj.bias", &[d]);
    w("cond_embd.0.weight", &[buckets + 1, d]);
    w("attnres_q.weight", &[2 * layers + 1, d]);
    let tok = crate::inkling::tiny::byte_tokenizer(&["<|endoftext|>"], 256).to_string();
    let u = |x: usize| Meta::U32(x as u32);
    let meta: Vec<(String, Meta)> = vec![
        ("general.architecture".into(), Meta::Str("zonos3")),
        ("attention.pattern".into(), Meta::Str("gdn1_global1")),
        ("residual.type".into(), Meta::Str("full_attnres")),
        ("condition.names".into(), Meta::Strs(vec!["pitch".into()])),
        // (The bucket count of each condition left to its default of 10, as `condition.count`
        // says.)
        ("condition.count".into(), u(1)),
        ("condition.edges.pitch".into(), Meta::F32s(vec![0.25, 0.5, 0.75])),
        ("block_count".into(), u(layers)),
        ("embedding_length".into(), u(d)),
        ("attention.head_count".into(), u(nh)),
        ("attention.head_count_kv".into(), u(nkv)),
        ("head_dim".into(), u(hd)),
        ("gdn.head_count".into(), u(gh)),
        ("gdn.head_dim".into(), u(ghd)),
        ("gdn.conv_kernel".into(), u(k)),
        ("n_codebooks".into(), u(ncb)),
        ("codebook_size".into(), u(cs)),
        ("audio_vocab".into(), u(av)),
        ("eoa_id".into(), u(cs)),
        ("audio_pad_id".into(), u(cs + 1)),
        ("text_vocab".into(), u(text)),
        ("speaker.embedding_length".into(), u(spk)),
        ("attention.layer_norm_rms_epsilon".into(), Meta::F32(1e-5)),
        ("attention.qk_norm_epsilon".into(), Meta::F32(1e-6)),
        ("rope.freq_base".into(), Meta::F32(10000.0)),
        ("logit_softcap".into(), Meta::F32(30.0)),
        ("context_length".into(), u(64)),
        ("silence_frame".into(), Meta::U32s(vec![1, 2])),
        ("feed_forward_length".into(), u(ffn)),
        ("expert_count".into(), u(n_exp)),
        ("expert_used_count_per_layer".into(), Meta::U32s(vec![1, 1])),
        ("tokenizer.json".into(), Meta::Str(Box::leak(tok.into_boxed_str()))),
    ];
    // (The architecture's keys under its name.)
    let meta: Vec<(String, Meta)> = meta
        .into_iter()
        .map(|(k, v)| (if k.starts_with("general.") { k } else { format!("zonos3.{k}") }, v))
        .collect();
    let refs: Vec<(&str, Meta)> = meta.into_iter().map(|(k, v)| (&*Box::leak(k.into_boxed_str()), v)).collect();
    std::fs::write(path, gguf_bytes(&refs, &t.list))?;
    Ok(())
}

/// Loads [`write_lm`]'s file `path` on the CPU and runs two rows: the speaker embedding's and a
/// conditioned one.
pub fn run_lm(path: &Path) -> Result<()> {
    let lm = Lm::load(&Gg::open(path, "zonos3")?, false)?;
    let c = &lm.cfg;
    let w = c.n_codebooks + 1;
    let mut ids = vec![0u32; 2 * w];
    ids[w - 1] = 1;
    ids[2 * w - 1] = 2;
    let spk = vec![0.1f32; c.speaker_dim];
    crate::gpu::on_cpu(|| -> Result<()> {
        let mut st = lm.new_state();
        lm.forward(&mut st, &ids, 2, Some((0, &spk)), &[(1, 0)])?;
        Ok(())
    })
}

/// Keys under the architecture's name, then the file's bytes.
fn gguf_with(arch: &'static str, meta: Vec<(String, Meta)>, t: &crate::flux::tiny::Tensors) -> Vec<u8> {
    let meta: Vec<(String, Meta)> = std::iter::once(("general.architecture".to_string(), Meta::Str(arch)))
        .chain(meta.into_iter().map(|(k, v)| (format!("{arch}.{k}"), v)))
        .collect();
    let refs: Vec<(&str, Meta)> = meta.into_iter().map(|(k, v)| (&*Box::leak(k.into_boxed_str()), v)).collect();
    gguf_bytes(&refs, &t.list)
}

/// A tensor writer: name, shape, scale and offset of its noise.
type Add<'a> = dyn FnMut(&str, &[usize], f32, f32) + 'a;

/// Writes a tiny ZAC codec decoder (`mossdual_istft`) to the GGUF file `path`, for
/// [`write_lm`]'s 2 codebooks of 16 codes: a latent of 16, a semantic width of 12 through one
/// ConvNeXt block, two transformer stages (16 then 8 wide, the first patched 2 x), one head
/// block, inverse STFTs of 16 and 32 points every 4 samples mixed by 5 taps, and a resampler
/// of 4 to 3 samples (6 samples a frame).
pub fn write_codec(path: &Path) -> Result<()> {
    write_codec_sized(path, 2, 16, 24000)
}

pub(super) fn write_codec_sized(path: &Path, ncb: usize, cs: usize, rate: usize) -> Result<()> {
    let (latent, sem, hidden) = (16usize, 12usize, 24usize);
    let (d_model, in_dim, out_dim, n_ff, patch) = ([16usize, 8], [16usize, 8], [16usize, 0], [32usize, 16], [2usize, 1]);
    let (n_fft, head_hop, taps, rs) = ([16usize, 32], 4usize, 5usize, (4usize, 3usize, 2usize));
    let hop = patch.iter().product::<usize>() * head_hop * rs.1 / rs.0;
    let mut t = crate::flux::tiny::Tensors::new(0x2c);
    let mut w = |n: &str, shape: &[usize], scale: f32, offset: f32| t.add(n, shape, scale, offset);
    let convnext = |w: &mut Add, p: &str, c: usize| {
        w(&format!("{p}.dw.weight"), &[c, 7], 0.3, 0.0);
        w(&format!("{p}.dw.bias"), &[c], 0.1, 0.0);
        w(&format!("{p}.norm.weight"), &[c], 0.2, 1.0);
        w(&format!("{p}.norm.bias"), &[c], 0.1, 0.0);
        w(&format!("{p}.pw1.weight"), &[hidden, c], 0.5, 0.0);
        w(&format!("{p}.pw1.bias"), &[hidden], 0.1, 0.0);
        w(&format!("{p}.pw2.weight"), &[c, hidden], 0.3, 0.0);
        w(&format!("{p}.pw2.bias"), &[c], 0.1, 0.0);
    };
    w("sem.table", &[cs, sem], 1.0, 0.0);
    w("sem.bias", &[sem], 0.1, 0.0);
    convnext(&mut w, "sem_head.0", sem);
    w("sem_head.out.weight", &[latent, sem], 0.5, 0.0);
    w("sem_head.out.bias", &[latent], 0.1, 0.0);
    for i in 0..ncb - 1 {
        w(&format!("res.{i}.table"), &[cs, latent], 0.5, 0.0);
        w(&format!("res.{i}.bias"), &[latent], 0.1, 0.0);
    }
    for s in 0..d_model.len() {
        let (d, p) = (d_model[s], format!("stage.{s}"));
        w(&format!("{p}.in.weight"), &[d, in_dim[s]], 0.5, 0.0);
        if out_dim[s] > 0 {
            w(&format!("{p}.out.weight"), &[out_dim[s], d], 0.5, 0.0);
        }
        let l = format!("{p}.l0");
        for n in ["norm1", "norm2"] {
            w(&format!("{l}.{n}.weight"), &[d], 0.2, 1.0);
            w(&format!("{l}.{n}.bias"), &[d], 0.1, 0.0);
        }
        w(&format!("{l}.qkv.weight"), &[3 * d, d], 0.5, 0.0);
        w(&format!("{l}.wo.weight"), &[d, d], 0.5, 0.0);
        w(&format!("{l}.attn_scale"), &[d], 0.2, 0.0);
        w(&format!("{l}.ffn1.weight"), &[n_ff[s], d], 0.5, 0.0);
        w(&format!("{l}.ffn2.weight"), &[d, n_ff[s]], 0.3, 0.0);
        w(&format!("{l}.ffn_scale"), &[d], 0.2, 0.0);
    }
    let hd = d_model[1];
    convnext(&mut w, "head.0", hd);
    w("head.norm.weight", &[hd], 0.2, 1.0);
    w("head.norm.bias", &[hd], 0.1, 0.0);
    for (i, &n) in n_fft.iter().enumerate() {
        w(&format!("head.out.{i}.weight"), &[n + 2, hd], 0.3, 0.0);
        w(&format!("head.out.{i}.bias"), &[n + 2], 0.1, 0.0);
    }
    w("head.mixer.weight", &[n_fft.len(), taps], 0.3, 0.0);
    w("resample.kernel", &[rs.1, 2 * rs.2 + rs.0], 0.3, 0.0);
    // Periodic Hann windows.
    for (i, &n) in n_fft.iter().enumerate() {
        let win: Vec<f32> = (0..n).map(|k| (std::f32::consts::PI * k as f32 / n as f32).sin().powi(2)).collect();
        t.list.push((format!("head.window.{i}"), vec![n], win));
    }
    let u = |x: usize| Meta::U32(x as u32);
    let us = |x: &[usize]| Meta::U32s(x.iter().map(|&v| v as u32).collect());
    let meta: Vec<(String, Meta)> = vec![
        ("n_codebooks".into(), u(ncb)),
        ("codebook_size".into(), u(cs)),
        ("latent_dim".into(), u(latent)),
        ("semantic_dim".into(), u(sem)),
        ("head.hidden".into(), u(hidden)),
        ("sem_head.depth".into(), u(1)),
        ("stage.in_dim".into(), us(&in_dim)),
        ("stage.out_dim".into(), us(&out_dim)),
        ("stage.d_model".into(), us(&d_model)),
        ("stage.n_head".into(), us(&[2, 2])),
        ("stage.n_ff".into(), us(&n_ff)),
        ("stage.context".into(), us(&[4, 4])),
        ("stage.n_layer".into(), us(&[1, 1])),
        ("stage.patch".into(), us(&patch)),
        ("head.depth".into(), u(1)),
        ("head.n_fft".into(), us(&n_fft)),
        ("head.fir_kernel".into(), u(taps)),
        ("head.hop".into(), u(head_hop)),
        ("head.max_log_magnitude".into(), Meta::F32(10.0)),
        ("head.variant".into(), Meta::Str("tiny")),
        ("resample.orig".into(), u(rs.0)),
        ("resample.new".into(), u(rs.1)),
        ("resample.width".into(), u(rs.2)),
        ("hop".into(), u(hop)),
        ("sample_rate".into(), u(rate)),
        ("headroom_db".into(), Meta::F32(1.0)),
        ("ln_eps".into(), Meta::F32(1e-5)),
        ("convnext_eps".into(), Meta::F32(1e-6)),
    ];
    std::fs::write(path, gguf_with("mossdual_istft", meta, &t))?;
    Ok(())
}

/// Loads [`write_codec`]'s file `path` and decodes three frames.
pub fn run_codec(path: &Path) -> Result<()> {
    let d = super::codec::Decoder::load(&Gg::open(path, "mossdual_istft")?)?;
    let codes: Vec<u32> = (0..3 * d.n_codebooks).map(|i| (i * 5 % d.codebook_size) as u32).collect();
    d.decode(&codes, 3)?;
    Ok(())
}

/// Writes a tiny speaker encoder (`mect_spk`) to the GGUF file `path`: MECT_B2's layout, which
/// fixes the widths (80 mel bins, 32 to 256 channels, 2560 values a frame, a transformer of 64),
/// with one residual unit a block, 2 experts, 4 heads, a position kernel of 3, and embeddings of
/// [`write_lm`]'s 12 values. About 26 MB.
pub fn write_speaker(path: &Path) -> Result<()> {
    let (nm, n_fft, fl, c0, feat, hd, ne, pos_k, dim) = (80usize, 512usize, 400usize, 32usize, 2560usize, 64usize, 2usize, 3usize, 12usize);
    let mut t = crate::flux::tiny::Tensors::new(0x5b);
    let lin = |t: &mut crate::flux::tiny::Tensors, p: &str, n_out: usize, n_in: usize| {
        t.add(&format!("{p}.weight"), &[n_out, n_in], 1.0 / (n_in as f32).sqrt(), 0.0);
        t.add(&format!("{p}.bias"), &[n_out], 0.05, 0.0);
    };
    let pair = |t: &mut crate::flux::tiny::Tensors, p: &str, a: &str, b: &str, n: usize| {
        t.add(&format!("{p}.{a}"), &[n], 0.2, 1.0);
        t.add(&format!("{p}.{b}"), &[n], 0.1, 0.0);
    };
    let win: Vec<f32> = (0..fl)
        .map(|k| 0.54 - 0.46 * (std::f32::consts::TAU * k as f32 / (fl - 1) as f32).cos())
        .collect();
    t.list.push(("frontend.window".into(), vec![fl], win));
    t.add("frontend.mel_banks", &[nm, n_fft / 2 + 1], 0.02, 0.02);
    t.add("fe.head.conv.weight", &[c0, 1, 3, 3], 0.5, 0.0);
    t.add("fe.head.conv.bias", &[c0], 0.1, 0.0);
    pair(&mut t, "fe.head.bn", "scale", "shift", c0);
    let spec = [(2usize, 32usize, 4usize), (4, 64, 2), (5, 128, 2), (3, 256, 1)];
    let mut c_in = c0;
    for (s, &(blocks, out_c, expansion)) in spec.iter().enumerate() {
        for kb in 0..blocks {
            let p = format!("fe.b{}.{kb}", s + 1);
            let stride0 = if s > 0 && kb == 0 { 2 } else { 1 };
            let oc = out_c * expansion;
            let q = format!("{p}.cnn.0");
            t.add(&format!("{q}.conv1.w0"), &[oc, 1, 3, 3], 0.3, 0.0);
            t.add(&format!("{q}.conv2.w0"), &[oc, 1, 3, 3], 0.3, 0.0);
            lin(&mut t, &format!("{q}.pw1"), oc, oc);
            lin(&mut t, &format!("{q}.pw2"), oc, oc);
            pair(&mut t, &format!("{q}.bn1"), "scale", "shift", oc);
            pair(&mut t, &format!("{q}.bn2"), "scale", "shift", oc);
            t.add(&format!("{q}.sc.weight"), &[oc, c_in, 1, 1], 1.0 / (c_in as f32).sqrt(), 0.0);
            pair(&mut t, &format!("{q}.sc.bn"), "scale", "shift", oc);
            let c_out = c_in * stride0;
            if c_out != oc {
                lin(&mut t, &format!("{p}.reduce"), c_out, oc);
                pair(&mut t, &format!("{p}.reduce.bn"), "scale", "shift", c_out);
            }
            lin(&mut t, &format!("{p}.rproj"), hd, feat);
            pair(&mut t, &format!("{p}.rproj.ln"), "weight", "bias", hd);
            t.add(&format!("{p}.pos.dw.weight"), &[hd, pos_k], 0.3, 0.0);
            t.add(&format!("{p}.pos.dw.bias"), &[hd], 0.1, 0.0);
            pair(&mut t, &format!("{p}.pos.bn"), "scale", "shift", hd);
            lin(&mut t, &format!("{p}.pos.pw"), hd, hd);
            for n in ["q", "k", "v", "o"] {
                lin(&mut t, &format!("{p}.attn.{n}"), hd, hd);
            }
            pair(&mut t, &format!("{p}.ln1"), "weight", "bias", hd);
            t.add(&format!("{p}.moe.gate.weight"), &[ne, hd], 0.3, 0.0);
            t.add(&format!("{p}.moe.experts.weight"), &[ne * hd, hd], 0.2, 0.0);
            lin(&mut t, &format!("{p}.ffn_out"), hd, hd);
            pair(&mut t, &format!("{p}.ln2"), "weight", "bias", hd);
            lin(&mut t, &format!("{p}.eproj"), feat, hd);
            c_in = c_out;
        }
    }
    t.add("fe.dense_w", &[4, feat], 0.2, 0.25);
    lin(&mut t, "pool.l1", 128, feat);
    lin(&mut t, "pool.l2", feat, 128);
    pair(&mut t, "bn", "scale", "shift", 2 * feat);
    t.add("linear.weight", &[dim, 2 * feat], 0.02, 0.0);
    let u = |x: usize| Meta::U32(x as u32);
    let meta: Vec<(String, Meta)> = vec![
        ("backbone".into(), Meta::Str("MECT_B2")),
        ("n_mels".into(), u(nm)),
        ("n_fft".into(), u(n_fft)),
        ("frame_length".into(), u(fl)),
        ("frame_shift".into(), u(160)),
        ("sample_rate".into(), u(16000)),
        ("max_seconds".into(), u(60)),
        ("n_experts".into(), u(ne)),
        ("pos_kernel".into(), u(pos_k)),
        ("n_heads".into(), u(4)),
        ("embedding_length".into(), u(dim)),
        ("preemphasis".into(), Meta::F32(0.97)),
        ("waveform_scale".into(), Meta::F32(32768.0)),
        ("log_floor".into(), Meta::F32(1.1920929e-7)),
        ("ln_eps".into(), Meta::F32(1e-5)),
        ("pool_var_floor".into(), Meta::F32(1e-4)),
    ];
    std::fs::write(path, gguf_with("mect_spk", meta, &t))?;
    Ok(())
}

/// Loads [`write_speaker`]'s file `path` and embeds half a second of a tone at 22.05 kHz.
pub fn run_speaker(path: &Path) -> Result<()> {
    let e = super::speaker::SpeakerEncoder::load(&Gg::open(path, "mect_spk")?)?;
    let pcm: Vec<f32> = (0..11025).map(|i| 0.3 * (i as f32 * 0.05).sin()).collect();
    e.embed(&pcm, 22050)?;
    Ok(())
}

/// Writes a whole tiny ZONOS3 folder `dir`: the backbone ([`write_lm`]) as
/// `backbone-ptq.gguf`, the codec ([`write_codec`]) as `zac-keep2.gguf`, the speaker encoder
/// ([`write_speaker`]) as `spk-encoder.gguf` and a voice (`voices/tiny.embedding.npy`).
pub fn write_release(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir.join("voices"))?;
    write_lm_sized(&dir.join("backbone-ptq.gguf"), 264)?;
    write_codec(&dir.join("zac-keep2.gguf"))?;
    write_speaker(&dir.join("spk-encoder.gguf"))?;
    let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (12,), }";
    let mut npy = b"\x93NUMPY\x01\x00".to_vec();
    let pad = (64 - (10 + header.len() + 1) % 64) % 64;
    let h = format!("{header}{}\n", " ".repeat(pad));
    npy.extend((h.len() as u16).to_le_bytes());
    npy.extend(h.as_bytes());
    npy.extend((0..12).flat_map(|i| (0.1 * i as f32 - 0.5).to_le_bytes()));
    std::fs::write(dir.join("voices/tiny.embedding.npy"), npy)?;
    Ok(())
}

/// Loads [`write_release`]'s folder `dir` on the CPU, speaks a few frames with its voice and
/// embeds half a second of a tone with its speaker encoder.
pub fn run_release(dir: &Path) -> Result<()> {
    let o = super::ZonosOptions::default();
    crate::gpu::on_cpu(|| {
        let z = super::Zonos::load(&dir.to_string_lossy(), &o)?;
        let mut s = super::ZonosSpeak::default();
        (s.voice, s.max_tokens, s.silence_prefill_frames) = (Some("tiny".into()), 6, 1);
        z.speak("hi", &s)?;
        let pcm: Vec<f32> = (0..8000).map(|i| 0.3 * (i as f32 * 0.07).sin()).collect();
        z.speaker_embedding(&pcm, 16000)?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    /// A `.npy` voice whose shape's product overflows is an error, not an overflow.
    #[test]
    fn npy_shapes_that_overflow_are_errors() {
        let dir = crate::testdir::path("zonos-npy-shape");
        std::fs::create_dir_all(&dir).unwrap();
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (4294967296, 4294967296, 16), }\n";
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend((header.len() as u16).to_le_bytes());
        b.extend(header.as_bytes());
        b.extend([0u8; 64]);
        let f = dir.join("v.embedding.npy");
        std::fs::write(&f, b).unwrap();
        assert!(super::super::read_npy(&f).is_err());
    }
}
