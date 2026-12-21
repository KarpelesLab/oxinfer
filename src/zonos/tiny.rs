//! A tiny random ZONOS3 backbone as its GGUF file (uniform noise from a fixed-seed generator:
//! deterministic, meaningless) for the tests of the loaders without a released one:
//! [`write_lm`] writes the file, [`run_lm`] loads it on the CPU and runs two rows.

use super::file::Gg;
use super::lm::Lm;
use crate::deepseek4::tiny::{Meta, gguf_bytes};
use anyhow::Result;
use std::path::Path;

/// Writes the backbone to the GGUF file `path`: width 32, a Gated DeltaNet layer (2 heads of
/// 8) then an attention layer (4 heads of 8 over 2), a dense MLP then a mixture of 2 latent
/// experts, 2 codebooks of 16 codes, one condition of 10 buckets.
pub fn write_lm(path: &Path) -> Result<()> {
    let (d, nh, nkv, hd, gh, ghd, k) = (32usize, 4usize, 2usize, 8usize, 2usize, 8usize, 4usize);
    let (ncb, cs, text, spk, ffn, n_exp, latent, hidden, buckets) =
        (2usize, 16usize, 40usize, 12usize, 48usize, 2usize, 16usize, 24usize, 10usize);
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
