//! A tiny random Cohere Transcribe 2 checkpoint (float32 noise from a fixed-seed generator:
//! deterministic, meaningless) for tests of the model, the transcription API and the server
//! without the real one ([`write`]): a three-block encoder of width 32 (two heads), a two-layer
//! decoder of width 32 (four heads over two key-value heads), both alignment heads, a character
//! vocabulary with the prompt's special tokens ([`SPECIAL`]) and an alignment vocabulary of the
//! 26 letters.

use anyhow::Result;
use serde_json::json;
use std::path::Path;

/// The special tokens, ids 0.. (then `▁`, then the letters and the point).
pub const SPECIAL: [&str; 12] = [
    "<unk>",
    "<|nospeech|>",
    "<pad>",
    "<|endoftext|>",
    "<|startoftranscript|>",
    "<|pnc|>",
    "<|startofcontext|>",
    "<|verbatim|>",
    "<|clean|>",
    "<|unklang|>",
    "<|en|>",
    "<|ja|>",
];
/// `<|endoftext|>`.
pub const EOS: u32 = 3;
/// `▁`, the decoder start token.
pub const WORD_START: u32 = 12;
/// The decoder's vocabulary: the special tokens, `▁`, `a`..`z`, `.`.
pub const VOCAB: usize = 12 + 1 + 26 + 1;
/// The alignment vocabulary: `<unk>`, the letters, `▁` (the blank).
pub const ALIGN_VOCAB: usize = 1 + 26 + 1;

struct Rng(u64);

impl Rng {
    /// Uniform in [-1, 1).
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// Tensors being written: name, shape, values.
struct Tensors {
    list: Vec<(String, Vec<usize>, Vec<f32>)>,
    rng: Rng,
}

impl Tensors {
    fn add(&mut self, name: &str, shape: &[usize], scale: f32, offset: f32) {
        let n: usize = shape.iter().product();
        let v = (0..n).map(|_| offset + scale * self.rng.next()).collect();
        self.list.push((name.to_string(), shape.to_vec(), v));
    }
    /// A weight of fan-in `fan_in` and its bias.
    fn linear(&mut self, p: &str, shape: &[usize], fan_in: usize, bias: bool) {
        self.add(&format!("{p}.weight"), shape, 1.5 / (fan_in as f32).sqrt(), 0.0);
        if bias {
            self.add(&format!("{p}.bias"), &shape[..1], 0.05, 0.0);
        }
    }
    fn norm(&mut self, name: &str, n: usize) {
        self.add(name, &[n], 0.1, 1.0);
    }
    fn write(&self, path: &Path) -> Result<()> {
        let mut header = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        for (name, shape, v) in &self.list {
            let start = data.len();
            data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            header.insert(
                name.clone(),
                json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
            );
        }
        let mut head = serde_json::Value::Object(header).to_string().into_bytes();
        while !head.len().is_multiple_of(8) {
            head.push(b' ');
        }
        let mut file = (head.len() as u64).to_le_bytes().to_vec();
        file.extend(head);
        file.extend(data);
        std::fs::write(path, file)?;
        Ok(())
    }
}

/// Writes the checkpoint folder `dir` (created if needed).
pub fn write(dir: &Path) -> Result<()> {
    write_encoder(dir, 32, 2, 48, 3, 5)
}

/// [`write`] with an encoder of width `d`, `heads` heads, feed-forwards of `inter`, `layers`
/// layers and a depthwise kernel of `kc` (shapes the device passes take: heads of 160, widths
/// in multiples of 64).
pub fn write_encoder(dir: &Path, d: usize, heads: usize, inter: usize, layers: usize, kc: usize) -> Result<()> {
    write_sized(dir, (d, heads, inter, layers, kc), (32, 4, 2, 8, 48, 2))
}

/// [`write_encoder`] with a decoder of width `dd`, `dh` heads of `dhd` over `dkv` key-value
/// heads, feed-forwards of `dinter` and `dlayers` layers (shapes the device steps take: heads of
/// 32 or more).
pub fn write_sized(dir: &Path, enc: (usize, usize, usize, usize, usize), dec: (usize, usize, usize, usize, usize, usize)) -> Result<()> {
    write_with_channels(dir, enc, dec, 8)
}

pub(super) fn write_with_channels(
    dir: &Path,
    (d, heads, inter, layers, kc): (usize, usize, usize, usize, usize),
    (dd, dh, dkv, dhd, dinter, dlayers): (usize, usize, usize, usize, usize, usize),
    ch: usize,
) -> Result<()> {
    let (mels, ah) = (128usize, 16usize);
    std::fs::create_dir_all(dir.join(crate::cohere_asr::ALIGNMENT_TOKENIZER_DIR))?;
    let config = json!({
        "architectures": ["CohereAsrV2ForConditionalGeneration"],
        "model_type": "cohere_asr_v2",
        "encoder_config": {
            "model_type": "cohere_asr_v2_encoder", "hidden_size": d, "num_hidden_layers": layers,
            "num_attention_heads": heads, "intermediate_size": inter, "hidden_act": "silu",
            "attention_bias": false, "mlp_bias": true, "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "convolution_bias": true, "conv_kernel_size": kc, "subsampling_factor": 8,
            "subsampling_conv_channels": ch, "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2, "num_mel_bins": mels, "subsampling_act": "silu"
        },
        "decoder_config": {
            "model_type": "cohere_asr_v2_decoder", "vocab_size": VOCAB, "hidden_size": dd,
            "num_hidden_layers": dlayers, "num_attention_heads": dh, "num_key_value_heads": dkv,
            "head_dim": dhd, "intermediate_size": dinter, "hidden_act": "silu", "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "attention_bias": false, "mlp_bias": false, "max_position_embeddings": 256
        },
        "vocab_size": VOCAB,
        "tie_word_embeddings": true,
        "is_encoder_decoder": true,
        "pad_token_id": 2, "bos_token_id": 4, "eos_token_id": EOS,
        "decoder_start_token_id": WORD_START,
        "alignment_head_config": {
            "model_type": "cohere_asr_v2_alignment_head", "word_timestamp_layer": 0,
            "vocab_size": ALIGN_VOCAB, "word_boundary_layer": 1, "hidden_size": ah, "kernel_size": 5,
            "word_boundary_dilations": [1, 2]
        }
    });
    std::fs::write(dir.join("config.json"), config.to_string())?;
    let generation = json!({"decoder_start_token_id": WORD_START, "eos_token_id": EOS, "pad_token_id": 2, "max_length": 40});
    std::fs::write(dir.join("generation_config.json"), generation.to_string())?;
    let processor = json!({
        "feature_extractor": {
            "feature_extractor_type": "CohereAsrFeatureExtractor", "feature_size": mels,
            "sampling_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160,
            "preemphasis": 0.97, "dither": 1e-5, "max_audio_clip_s": 35, "overlap_chunk_second": 5
        },
        "processor_class": "CohereAsrV2Processor",
        "subsampling_factor": 8,
        "word_boundary_window_frames": 48,
        "word_boundary_penalty": 0.05,
        "word_boundary_min_duration_frames": 6,
        "prompt_slots": {
            "language": {"values": ["en", "ja"], "default": null, "auto": "unklang"},
            "transcript_mode": {"values": ["verbatim", "clean"], "default": "verbatim"}
        }
    });
    std::fs::write(dir.join("processor_config.json"), processor.to_string())?;

    // A character-level BPE (no merges) over the special tokens, `▁`, the letters and the point.
    let letters: Vec<String> = ('a'..='z').map(|c| c.to_string()).collect();
    let mut vocab = serde_json::Map::new();
    for (i, s) in SPECIAL.iter().enumerate() {
        vocab.insert(s.to_string(), i.into());
    }
    vocab.insert("\u{2581}".into(), WORD_START.into());
    for (i, l) in letters.iter().enumerate() {
        vocab.insert(l.clone(), (WORD_START as usize + 1 + i).into());
    }
    vocab.insert(".".into(), (VOCAB - 1).into());
    let added: Vec<serde_json::Value> = SPECIAL
        .iter()
        .enumerate()
        .map(|(i, s)| json!({"id": i, "content": s, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}))
        .collect();
    let tokenizer = json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Prepend", "prepend": "\u{2581}"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"}
        ]},
        "pre_tokenizer": null,
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0}
        ]},
        "model": {"type": "BPE", "unk_token": "<unk>", "fuse_unk": true, "byte_fallback": false, "vocab": vocab, "merges": []}
    });
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string())?;
    let mut avocab = serde_json::Map::new();
    avocab.insert("<unk>".into(), 0.into());
    for (i, l) in letters.iter().enumerate() {
        avocab.insert(l.clone(), (1 + i).into());
    }
    avocab.insert("\u{2581}".into(), (ALIGN_VOCAB - 1).into());
    let alignment = json!({
        "version": "1.0",
        "added_tokens": [{"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Replace", "pattern": {"Regex": "[\\s\\x{1C}-\\x{1F}]+"}, "content": " "},
            {"type": "Strip", "strip_left": true, "strip_right": true},
            {"type": "Prepend", "prepend": "\u{2581}"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"}
        ]},
        "pre_tokenizer": null,
        "model": {"type": "BPE", "unk_token": "<unk>", "fuse_unk": true, "byte_fallback": false, "vocab": avocab, "merges": []}
    });
    std::fs::write(
        dir.join(crate::cohere_asr::ALIGNMENT_TOKENIZER_DIR).join("tokenizer.json"),
        alignment.to_string(),
    )?;

    let mut t = Tensors {
        list: Vec::new(),
        rng: Rng(0x9E37_79B9_7F4A_7C15),
    };
    let p = "encoder.pre_encode.conv";
    t.linear(&format!("{p}.0"), &[ch, 1, 3, 3], 9, true);
    for (dw, pw) in [(2, 3), (5, 6)] {
        t.linear(&format!("{p}.{dw}"), &[ch, 1, 3, 3], 9, true);
        t.linear(&format!("{p}.{pw}"), &[ch, ch, 1, 1], ch, true);
    }
    t.linear("encoder.pre_encode.out", &[d, ch * mels / 8], ch * mels / 8, true);
    for l in 0..layers {
        let lp = format!("encoder.layers.{l}");
        for f in ["feed_forward1", "feed_forward2"] {
            t.norm(&format!("{lp}.norm_{f}.weight"), d);
            t.linear(&format!("{lp}.{f}.gate_proj"), &[inter, d], d, true);
            t.linear(&format!("{lp}.{f}.up_proj"), &[inter, d], d, true);
            t.linear(&format!("{lp}.{f}.down_proj"), &[d, inter], inter, true);
        }
        t.norm(&format!("{lp}.norm_self_att.weight"), d);
        for m in ["linear_q", "linear_k", "linear_v"] {
            t.linear(&format!("{lp}.self_attn.{m}"), &[d, d], d, false);
        }
        t.linear(&format!("{lp}.self_attn.linear_out"), &[d, d], d, true);
        t.norm(&format!("{lp}.self_attn.q_norm.weight"), d / heads);
        t.norm(&format!("{lp}.self_attn.k_norm.weight"), d / heads);
        t.norm(&format!("{lp}.norm_conv.weight"), d);
        t.linear(&format!("{lp}.conv.pointwise_conv1"), &[2 * d, d, 1], d, true);
        t.linear(&format!("{lp}.conv.depthwise_conv"), &[d, 1, kc], kc, true);
        t.norm(&format!("{lp}.conv.batch_norm.weight"), d);
        t.add(&format!("{lp}.conv.batch_norm.bias"), &[d], 0.1, 0.0);
        t.add(&format!("{lp}.conv.batch_norm.running_mean"), &[d], 0.1, 0.0);
        t.add(&format!("{lp}.conv.batch_norm.running_var"), &[d], 0.3, 1.0);
        t.linear(&format!("{lp}.conv.pointwise_conv2"), &[d, d, 1], d, true);
    }
    t.norm("encoder.final_norm.weight", d);
    let p = "transf_decoder._decoder";
    t.add(&format!("{p}.embedding.token_embedding.weight"), &[VOCAB, dd], 1.0, 0.0);
    t.linear(&format!("{p}.encoder_bridge"), &[dd, d], d, false);
    t.norm(&format!("{p}.final_norm.weight"), dd);
    for l in 0..dlayers {
        let lp = format!("{p}.layers.{l}");
        t.norm(&format!("{lp}.self_norm.weight"), dd);
        t.linear(&format!("{lp}.self_attention.q_proj"), &[dh * dhd, dd], dd, false);
        t.linear(&format!("{lp}.self_attention.k_proj"), &[dkv * dhd, dd], dd, false);
        t.linear(&format!("{lp}.self_attention.v_proj"), &[dkv * dhd, dd], dd, false);
        t.linear(&format!("{lp}.self_attention.o_proj"), &[dd, dh * dhd], dh * dhd, false);
        t.norm(&format!("{lp}.self_attention.q_norm.weight"), dhd);
        t.norm(&format!("{lp}.self_attention.k_norm.weight"), dhd);
        t.norm(&format!("{lp}.cross_norm.weight"), dd);
        for m in ["q_proj", "k_proj", "v_proj"] {
            t.linear(&format!("{lp}.cross_attention.{m}"), &[dh * dhd, dd], dd, false);
        }
        t.linear(&format!("{lp}.cross_attention.o_proj"), &[dd, dh * dhd], dh * dhd, false);
        t.norm(&format!("{lp}.cross_attention.q_norm.weight"), dhd);
        t.norm(&format!("{lp}.cross_attention.k_norm.weight"), dhd);
        t.norm(&format!("{lp}.ffn_norm.weight"), dd);
        t.linear(&format!("{lp}.ffn.gate_proj"), &[dinter, dd], dd, false);
        t.linear(&format!("{lp}.ffn.up_proj"), &[dinter, dd], dd, false);
        t.linear(&format!("{lp}.ffn.down_proj"), &[dd, dinter], dinter, false);
    }
    // Sequences end: a louder `<|endoftext|>` row.
    if let Some((_, _, v)) = t.list.iter_mut().find(|e| e.0.ends_with("token_embedding.weight")) {
        v[EOS as usize * dd..(EOS as usize + 1) * dd].iter_mut().for_each(|x| *x *= 1.5);
    }
    t.linear("aux_ctc.heads.0.net.1", &[ALIGN_VOCAB, d, 1], d, true);
    let b = "aux_ctc.boundary_head";
    t.linear(&format!("{b}.enc_proj"), &[ah, d], d, true);
    t.add(&format!("{b}.sub"), &[8, ah], 0.2, 0.0);
    t.linear(&format!("{b}.mel_proj"), &[ah, mels, 5], mels * 5, true);
    for i in 0..2 {
        t.norm(&format!("{b}.blocks.{i}.norm.weight"), ah);
        t.add(&format!("{b}.blocks.{i}.norm.bias"), &[ah], 0.1, 0.0);
        t.linear(&format!("{b}.blocks.{i}.conv"), &[ah, ah, 5], ah * 5, true);
        t.linear(&format!("{b}.blocks.{i}.pw"), &[ah, ah, 1], ah, true);
    }
    t.linear(&format!("{b}.out"), &[2, ah, 1], ah, true);
    t.write(&dir.join("model.safetensors"))
}
