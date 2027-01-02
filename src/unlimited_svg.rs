//! Baidu's Unlimited-SVG (`UnlimitedSVGForCausalLM`): an image in, SVG markup out. Written from
//! the checkpoint's own code (`modeling_unlimitedsvg.py`, `modeling_deepseekv2.py`,
//! `deepencoder.py`, `conversation.py`) and the recipe of its model card (`infer_hf.py`).
//!
//! It is DeepSeek-OCR's architecture, the one [`crate::unlimited_ocr`] already runs for
//! Unlimited-OCR-2, and that module's encoder ([`OcrTower`](crate::unlimited_ocr::OcrTower)) and
//! decoder ([`OcrModel`](crate::unlimited_ocr::OcrModel)) are used as they are. What differs:
//!
//! - the view: the image resized to fit 2048x2048 (bicubic) and centered on gray (127), no
//!   tiles (`infer(base_size=2048, image_size=2048, crop_mode=False)`): 32 x 32 features, a
//!   newline after each row and the separator, 1057 tokens. The encoder's position tables are
//!   resampled from 1024 pixels to 2048;
//! - the decoder has no DASH router (`config.json` has no `sparse_attention_config`): its
//!   attention is transformers' `LlamaAttention`, every query over all the tokens before it,
//!   plain rotary positions (base 10000);
//! - the prompt: BOS, the image's placeholders, ` SVG:` (the `plain` template: no roles); the
//!   reply is the SVG document, then the end of sequence. No page markers, no logit rules.
//!
//! The config's `model_type` is `deepseek_vl_v2`, DeepSeek-VL2's and DeepSeek-OCR's too: the
//! checkpoint is recognised by its architecture, under the name its own configuration class
//! declares (`UnlimitedSVGConfig.model_type`).

use crate::unlimited_ocr::{IMAGE, PagePixels, preprocess_view};
use anyhow::{Result, bail};
use serde_json::Value;

/// The `model_type` oxinfer gives this checkpoint (see [`arch_model_type`]).
pub const MODEL_TYPE: &str = "unlimited_svg";
/// The model card's prompt.
pub const DEFAULT_PROMPT: &str = "<image> SVG:";
/// What follows the image in it.
const INSTRUCTION: &str = " SVG:";
/// Side of the view (the model card's `base_size` and `image_size`).
pub const VIEW: usize = 2048;
/// The `<image>` tokens of the view: 32 rows of 32 features and a newline, then the separator.
pub const IMAGE_TOKENS: usize = (VIEW / 64) * (VIEW / 64 + 1) + 1;
/// The model card's `max_new_tokens`.
pub const MAX_TOKENS: usize = 30000;
const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";

pub fn is_model_type(mt: &str) -> bool {
    mt == MODEL_TYPE
}

/// [`MODEL_TYPE`] for a config.json whose `architectures` name `UnlimitedSVGForCausalLM`.
pub fn arch_model_type(raw: &Value) -> Option<&'static str> {
    let arch = raw.get("architectures")?.as_array()?;
    arch.iter()
        .any(|a| a.as_str() == Some("UnlimitedSVGForCausalLM"))
        .then_some(MODEL_TYPE)
}

/// The image's view from interleaved RGB8.
pub fn preprocess(rgb: &[u8], w: usize, h: usize) -> Result<PagePixels> {
    preprocess_view(rgb, w, h, VIEW)
}

/// The prompt text (after BOS) for an image of `n` tokens (None: text only): the placeholder of
/// `prompt` expanded, or the image first when it has none.
pub fn prompt_text(prompt: &str, n: Option<usize>) -> Result<String> {
    let prompt = if prompt.is_empty() && n.is_some() { DEFAULT_PROMPT } else { prompt };
    if prompt.is_empty() {
        bail!("prompt is empty");
    }
    let n_ph = prompt.matches(IMAGE).count();
    Ok(match (n, n_ph) {
        (None, 0) => prompt.to_string(),
        (Some(n), 0) => format!("{}{prompt}", IMAGE.repeat(n)),
        (Some(n), 1) => prompt.replacen(IMAGE, &IMAGE.repeat(n), 1),
        (n, _) => bail!("the prompt has {n_ph} {IMAGE} placeholders for {} image", usize::from(n.is_some())),
    })
}

/// The first complete `<svg ...>...</svg>` of a reply (the model card's
/// `re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)`).
pub fn extract_svg(reply: &str) -> Option<&str> {
    let mut from = 0;
    while let Some(i) = reply[from..].find("<svg") {
        let start = from + i;
        let after = &reply[start + 4..];
        // `\b`: the tag name ends here.
        if !after.chars().next().is_some_and(|c| c.is_alphanumeric() || c == '_') {
            return after.find("</svg>").map(|e| &reply[start..start + 4 + e + 6]);
        }
        from = start + 4;
    }
    None
}

/// The model's "chat" format: BOS and the prompt as it is, no roles; a reply ends with EOS.
pub struct SvgChat;

impl crate::chat::ChatFormat for SvgChat {
    fn conversation_start(&self, _system: Option<&str>, _think: bool) -> String {
        BOS.to_string()
    }
    /// A message whose attachment comes first (the image's placeholders as [`crate::mm`] writes
    /// them, [`IMAGE_TOKENS`] times `<image>`): a placeholder the client wrote itself (the model
    /// card's request text is `<image> SVG:`) is dropped, and an image without text, or with
    /// `SVG:` alone, gets the model card's instruction. Other messages are fed as they are.
    fn user_turn(&self, content: &str, _think: bool) -> String {
        let run = content.len() - content.trim_start_matches(IMAGE).len();
        if run < IMAGE_TOKENS * IMAGE.len() {
            return content.to_string();
        }
        let (image, rest) = content.split_at(IMAGE_TOKENS * IMAGE.len());
        let rest = rest.replace(IMAGE, "");
        let text = match rest.trim() {
            "" | "SVG:" => INSTRUCTION,
            _ => &rest,
        };
        format!("{image}{text}")
    }
    fn end_of_model_turn(&self) -> String {
        EOS.to_string()
    }
    fn keeps_special_tokens(&self) -> bool {
        true
    }
    fn end_of_turn_token(&self) -> &'static str {
        EOS
    }
    fn think_tokens(&self) -> (&'static str, &'static str) {
        ("", "")
    }
    fn starts_in_thinking(&self, _think: bool) -> bool {
        false
    }
    fn conversation_start_tools(&self, system: Option<&str>, think: bool, _tools: &[crate::tools::ToolSpec]) -> String {
        self.conversation_start(system, think)
    }
    fn tool_call_marker(&self) -> &'static str {
        ""
    }
    fn parse_tool_calls(&self, _raw: &str) -> Vec<crate::tools::ToolCall> {
        Vec::new()
    }
    fn tool_results(&self, _results: &[crate::tools::ToolResult], _think: bool) -> String {
        String::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Quant;
    use crate::safetensors::ModelFiles;
    use crate::unlimited_ocr::{OcrConfig, OcrModel};
    use serde_json::json;

    /// The released `config.json` (the fields read).
    fn released() -> Value {
        json!({
            "architectures": ["UnlimitedSVGForCausalLM", "DeepseekOCRForCausalLM"],
            "model_type": "deepseek_vl_v2",
            "bos_token_id": 0, "eos_token_id": 1, "first_k_dense_replace": 1, "hidden_size": 1280,
            "intermediate_size": 6848, "moe_intermediate_size": 896, "n_routed_experts": 64,
            "n_shared_experts": 2, "num_attention_heads": 10, "num_experts_per_tok": 6,
            "num_hidden_layers": 12, "num_key_value_heads": 10, "topk_method": "greedy",
            "use_mla": false, "vocab_size": 129280, "max_position_embeddings": 32768
        })
    }

    #[test]
    fn model_type_by_architecture() {
        assert_eq!(arch_model_type(&released()), Some(MODEL_TYPE));
        // DeepSeek-OCR itself, and DeepSeek-VL2, share the config's `model_type`.
        assert_eq!(
            arch_model_type(&json!({"architectures": ["DeepseekOCRForCausalLM"], "model_type": "deepseek_vl_v2"})),
            None
        );
        assert_eq!(arch_model_type(&json!({"model_type": "deepseek_vl_v2"})), None);
        assert!(is_model_type(MODEL_TYPE) && !is_model_type("deepseek_vl_v2"));
    }

    #[test]
    fn config_without_router() {
        let c = OcrConfig::from_json(&released()).unwrap();
        assert!(!c.dash);
        assert_eq!((c.image_token_id, c.page_token_id, c.eos_token_id), (128815, u32::MAX, 1));
        assert_eq!((c.head_dim(), c.rms_norm_eps, c.routed_scaling_factor), (128, 1e-6, 1.0));
        assert!(!c.is_moe(0) && c.is_moe(1) && !c.norm_topk_prob);
        // Plain rotary positions: base 10000, no scaling.
        let (inv, mag) = c.yarn.inv_freq(c.head_dim());
        assert_eq!((inv.len(), inv[0], mag), (64, 1.0, 1.0));
        assert!((inv[32] - 0.01).abs() < 1e-8);
        // What transformers' attention would do differently is refused.
        let mut w = released();
        w["rope_scaling"] = json!({"type": "yarn", "factor": 4.0});
        assert!(OcrConfig::from_json(&w).is_err());
        let mut w = released();
        w["use_mla"] = json!(true);
        assert!(OcrConfig::from_json(&w).is_err());
    }

    #[test]
    fn view() {
        // A 4x2 image: resized to 2048x1024, centered on gray.
        let rgb = [255u8; 4 * 2 * 3];
        let p = preprocess(&rgb, 4, 2).unwrap();
        assert_eq!((p.side, p.global.len(), p.tiles.len()), (VIEW, 3 * VIEW * VIEW, 0));
        assert_eq!((p.tokens(), IMAGE_TOKENS), (1057, 1057));
        let at = |y: usize, x: usize| p.global[y * VIEW + x];
        let gray = (127.0f32 / 255.0 - 0.5) / 0.5;
        assert!((at(0, 0) - gray).abs() < 4e-3 && (at(511, 2047) - gray).abs() < 4e-3);
        assert_eq!((at(512, 0), at(1535, 2047)), (1.0, 1.0));
        assert!((at(1536, 100) - gray).abs() < 4e-3);
    }

    #[test]
    fn prompts() {
        assert_eq!(prompt_text("", Some(3)).unwrap(), "<image><image><image> SVG:");
        assert_eq!(prompt_text("<image> SVG:", Some(2)).unwrap(), "<image><image> SVG:");
        assert_eq!(prompt_text("Draw.", Some(2)).unwrap(), "<image><image>Draw.");
        assert_eq!(prompt_text("Hello", None).unwrap(), "Hello");
        assert!(prompt_text("", None).is_err());
        assert!(prompt_text("<image><image>", Some(2)).is_err());
        assert!(prompt_text("<image> SVG:", None).is_err());
    }

    #[test]
    fn chat_messages() {
        use crate::chat::ChatFormat;
        let img = &IMAGE.repeat(IMAGE_TOKENS);
        let want = format!("{img} SVG:");
        assert_eq!(SvgChat.user_turn(img, false), want);
        assert_eq!(SvgChat.user_turn(&format!("{img}<image> SVG:"), false), want);
        assert_eq!(SvgChat.user_turn(&format!("{img}SVG:"), false), want);
        assert_eq!(SvgChat.user_turn(&format!("{img}Trace it."), false), format!("{img}Trace it."));
        assert_eq!(SvgChat.user_turn("Hello", false), "Hello");
        assert_eq!(SvgChat.user_turn("<image> SVG:", false), "<image> SVG:");
        assert_eq!(SvgChat.first_turn(None, false, &[], "Hello"), format!("{BOS}Hello"));
    }

    #[test]
    fn svg_of_a_reply() {
        let svg = "<svg viewBox=\"0 0 8 8\">\n<path d=\"M0 0\"/></svg>";
        assert_eq!(extract_svg(&format!("Here: {svg}\n<svg></svg>")), Some(svg));
        assert_eq!(extract_svg("<svg></svg>"), Some("<svg></svg>"));
        // Not the tag, then the tag.
        assert_eq!(extract_svg("<svgx></svg> <svg/> </svg>"), Some("<svg/> </svg>"));
        assert_eq!(extract_svg("<svg viewBox=\"0 0 8 8\"><path"), None);
        assert_eq!(extract_svg("no markup"), None);
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 40) as u32
        }
        fn unit(&mut self) -> f32 {
            self.next() as f32 / (1u32 << 23) as f32 - 1.0
        }
    }

    /// The configuration of `tools/unlimited_svg_tiny.py`: 3 layers (a dense one, two MoE ones
    /// with 3 of 8 experts and a shared expert).
    fn tiny_json() -> Value {
        json!({
            "architectures": ["UnlimitedSVGForCausalLM", "DeepseekOCRForCausalLM"], "model_type": "deepseek_vl_v2",
            "bos_token_id": 0, "eos_token_id": 1, "first_k_dense_replace": 1, "hidden_size": 64, "intermediate_size": 96,
            "moe_intermediate_size": 32, "n_routed_experts": 8, "n_shared_experts": 2, "num_attention_heads": 4,
            "num_experts_per_tok": 3, "num_hidden_layers": 3, "num_key_value_heads": 4, "topk_method": "greedy",
            "use_mla": false, "vocab_size": 96, "max_position_embeddings": 32768
        })
    }

    /// The checkpoint `tools/unlimited_svg_tiny.py` writes (the same generator, the same tensors
    /// in the same order), in the release's layout: bf16 matrices, float32 norms and routers.
    fn tiny_checkpoint(dir: &std::path::Path, c: &OcrConfig) {
        let mut g = Lcg(0x737667);
        let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        let (v, h) = (c.vocab_size, c.hidden_size);
        let (inter, mi, ne, ns) = (c.intermediate_size, c.moe_intermediate_size, c.n_routed_experts, c.n_shared_experts);
        macro_rules! bf16t {
            ($name:expr, $shape:expr, $scale:expr) => {{
                let shape: &[usize] = $shape;
                let n: usize = shape.iter().product();
                let bytes = (0..n)
                    .flat_map(|_| ((($scale * g.unit()).to_bits() >> 16) as u16).to_le_bytes())
                    .collect();
                tensors.push(($name, "BF16", shape.to_vec(), bytes));
            }};
        }
        macro_rules! f32t {
            ($name:expr, $shape:expr, $scale:expr, $bias:expr) => {{
                let shape: &[usize] = $shape;
                let n: usize = shape.iter().product();
                let bytes = (0..n).flat_map(|_| ($bias + $scale * g.unit()).to_le_bytes()).collect();
                tensors.push(($name, "F32", shape.to_vec(), bytes));
            }};
        }
        bf16t!("model.embed_tokens.weight".into(), &[v, h], 1.0f32);
        bf16t!("lm_head.weight".into(), &[v, h], 0.25f32);
        f32t!("model.norm.weight".into(), &[h], 0.25f32, 1.0f32);
        for l in 0..c.num_hidden_layers {
            let p = format!("model.layers.{l}.");
            f32t!(format!("{p}input_layernorm.weight"), &[h], 0.25f32, 1.0f32);
            f32t!(format!("{p}post_attention_layernorm.weight"), &[h], 0.25f32, 1.0f32);
            for n in ["q", "k", "v", "o"] {
                bf16t!(format!("{p}self_attn.{n}_proj.weight"), &[h, h], 0.25f32);
            }
            if c.is_moe(l) {
                f32t!(format!("{p}mlp.gate.weight"), &[ne, h], 0.5f32, 0.0f32);
                for e in 0..ne {
                    bf16t!(format!("{p}mlp.experts.{e}.gate_proj.weight"), &[mi, h], 0.25f32);
                    bf16t!(format!("{p}mlp.experts.{e}.up_proj.weight"), &[mi, h], 0.25f32);
                    bf16t!(format!("{p}mlp.experts.{e}.down_proj.weight"), &[h, mi], 0.25f32);
                }
                bf16t!(format!("{p}mlp.shared_experts.gate_proj.weight"), &[mi * ns, h], 0.25f32);
                bf16t!(format!("{p}mlp.shared_experts.up_proj.weight"), &[mi * ns, h], 0.25f32);
                bf16t!(format!("{p}mlp.shared_experts.down_proj.weight"), &[h, mi * ns], 0.25f32);
            } else {
                bf16t!(format!("{p}mlp.gate_proj.weight"), &[inter, h], 0.25f32);
                bf16t!(format!("{p}mlp.up_proj.weight"), &[inter, h], 0.25f32);
                bf16t!(format!("{p}mlp.down_proj.weight"), &[h, inter], 0.25f32);
            }
        }
        let mut head = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let entry = json!({"dtype": dtype, "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]});
            head.insert(name, entry);
            data.extend(bytes);
        }
        let mut head = Value::Object(head).to_string();
        while !head.len().is_multiple_of(8) {
            head.push(' ');
        }
        let mut file = (head.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(head.as_bytes());
        file.extend(data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
    }

    fn tiny_files(tag: &str, c: &OcrConfig) -> ModelFiles {
        let dir = crate::testdir::TestDir::new(&format!("usvg-{tag}"));
        tiny_checkpoint(&dir, c);
        ModelFiles::open(&dir, true).unwrap()
    }

    #[test]
    fn engine_logits_match_decoder() {
        let dir = crate::testdir::TestDir::new("usvg-logits");
        let raw = tiny_json();
        let c = OcrConfig::from_json(&raw).unwrap();
        tiny_checkpoint(&dir, &c);
        let files = ModelFiles::open(&dir, true).unwrap();
        let model = OcrModel::load(c, &files, Quant::Bf16).unwrap();
        crate::engine::tests::check_decoder_logits(&dir, &raw, &model);
    }

    fn argmax(v: &[f32]) -> u32 {
        v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
    }

    /// The logits after `ids` (fed in passes of `chunk`) and the tokens of a greedy continuation.
    fn run(m: &OcrModel, ids: &[u32], chunk: usize, greedy: usize) -> (Vec<f32>, Vec<u32>) {
        let mut sess = m.new_session();
        let mut logits = Vec::new();
        for c in ids.chunks(chunk) {
            logits = m.forward(&mut sess, c);
        }
        let (mut next, mut out) = (argmax(&logits), Vec::new());
        for _ in 0..greedy {
            out.push(next);
            next = argmax(&m.forward(&mut sess, &[next]));
        }
        (logits, out)
    }

    /// A device may queue the next step before the callback stops the chain.
    /// Neither its token nor its K/V may affect a subsequent ordinary step.
    fn check_chains(m: &OcrModel, image: &[f32]) {
        use crate::generate::{Chain, TextLm};
        let draws = crate::gpu::active().is_some_and(|b| b.name().starts_with("cuda"));
        #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
        let draws = draws || crate::metal::chain_draws_supported();
        for sample in [false, true] {
            if sample && !draws {
                continue;
            }
            let mut trial = m.new_session();
            let mut reference = m.new_session();
            for sess in [&mut reference, &mut trial] {
                m.forward_hidden_mm(sess, &[42, 3, 7, 21], &[(1, image)]);
            }
            let mut draw = |i: usize| ((i * 7 + 3) % 19) as f32 / 19.;
            let sampler = crate::sampler::Sampler::new(0.5, 12, 0.9, 3).device_sampling();
            let mut got = Vec::new();
            let mut on = |v| {
                got.push(v);
                if got.len() == 3 { Chain::Stop } else { Chain::Go }
            };
            let n = if sample {
                let Some(ds) = sampler.as_ref() else { continue };
                m.decode_sampled(&mut trial, 74, 7, ds, &mut draw, &mut on)
            } else {
                m.decode_greedy(&mut trial, 74, 7, &mut on)
            };
            assert_eq!(n, Some(3), "{:?} sample={sample}", m.quant);
            assert_eq!(trial.pos, 7);
            let mut id = 74;
            for (i, v) in got.into_iter().enumerate() {
                let logits = m.forward(&mut reference, &[id]);
                id = if sample {
                    sampler.as_ref().unwrap().pick(&logits, draw(i))
                } else {
                    argmax(&logits)
                };
                assert_eq!(v, id);
            }
            // Continue with a different token to catch a queued step being kept.
            let next = [(id + 1) % 256];
            let want = m.forward(&mut reference, &next);
            assert_eq!(m.forward(&mut trial, &next), want);
        }
    }

    /// Alternate ordinary steps and hidden-state calls, which share their host KV.
    /// Run alone with OXINFER_SVG_DEVICE=1 to require a whole-step device plan.
    #[test]
    fn decoder_switch_and_clear() {
        let device = std::env::var_os("OXINFER_SVG_DEVICE").is_some_and(|v| v == "1");
        if device {
            crate::gpu::ensure(crate::platform::DevicePref::Auto)
                .unwrap()
                .expect("OXINFER_SVG_DEVICE requires a GPU");
        }
        // Match the graph's float activation dots in host quantized matvecs.
        let _planes = crate::quant::act_planes_scope(crate::quant::ActPlanes::all(3));
        // A half-width device KV mirror rounds keys and values on every step.
        let tolerance = if device && crate::gpu::kv_half_enabled() { 2e-2 } else { 2e-4 };
        let mut raw = tiny_json();
        raw["hidden_size"] = json!(256);
        raw["intermediate_size"] = json!(512);
        raw["moe_intermediate_size"] = json!(128);
        raw["vocab_size"] = json!(256);
        let c = OcrConfig::from_json(&raw).unwrap();
        let h = c.hidden_size;
        let files = tiny_files("switch", &c);
        let image = (0..h).map(|i| (i as f32).cos()).collect::<Vec<_>>();
        for quant in [Quant::Bf16, Quant::Q8, Quant::Q4] {
            let m = OcrModel::load(c.clone(), &files, quant).unwrap();
            let mut trial = m.new_session();
            if device {
                check_chains(&m, &image);
                // A partial last chunk with OXINFER_PREFILL_TOKENS=32.
                let ids = (0..67).map(|i| (i * 7 + 3) % 256).collect::<Vec<_>>();
                let out = m.forward_hidden_mm(&mut trial, &ids, &[(1, &image), (63, &image)]);
                assert!(trial.on_device(), "{quant:?} no prompt plan");
                assert_eq!(out.len(), ids.len() * h);
                assert_eq!(trial.pos, ids.len());
                assert!(out.iter().all(|v| v.is_finite()));
            }
            for first in [42, 12] {
                let mut reference = m.new_session();
                trial.clear();
                assert_eq!(trial.pos, 0);
                assert!(!trial.on_device());
                for sess in [&mut reference, &mut trial] {
                    m.forward_hidden_mm(sess, &[first, 3, 7, 21], &[(1, &image)]);
                }
                for (i, token) in [74, 53, 239, 9, 11].iter().enumerate() {
                    let ids = std::slice::from_ref(token);
                    let want = m.logits(&m.forward_hidden_mm(&mut reference, ids, &[]), 1);
                    let got = if i == 2 {
                        m.logits(&m.forward_hidden_mm(&mut trial, ids, &[]), 1)
                    } else {
                        m.forward(&mut trial, ids)
                    };
                    if device {
                        assert!(trial.on_device(), "{quant:?} no device plan");
                    }
                    assert_eq!(trial.pos, 5 + i);
                    assert!(got.iter().all(|v| v.is_finite()));
                    let diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    assert!(diff < tolerance, "{quant:?} step {i} logits differ by {diff}");
                    assert_eq!(argmax(&got), argmax(&want));
                }
            }
        }
    }

    /// The numbers of `tools/unlimited_svg_tiny.py` (the decoder of `tools/ref_unlimited_svg.py`
    /// in float32, PyTorch) on the tiny checkpoint: the logits after 12 tokens and 8 greedy
    /// tokens. The prompt in one pass, or in passes of any size, gives the same.
    #[test]
    fn tiny_matches_reference() {
        #[rustfmt::skip]
        const WANT: [f32; 96] = [
            -0.12818, -0.07880, -0.06767, -0.24488, 3.16924, 0.42682, -0.51148, 0.64075,
            1.01527, 0.20096, 0.54528, 1.28453, -0.39060, 1.33453, 0.44624, -0.20964,
            0.81018, -0.68935, -0.26161, -0.16717, 0.46172, 0.47302, 1.69054, -0.06299,
            1.96576, 1.05646, -0.95939, 0.00439, -0.58692, 1.39161, 0.18736, -1.52455,
            0.75778, 0.56829, 1.43283, 0.84235, -0.58497, 1.76302, 0.64406, 0.12865,
            -0.54434, -0.66142, 0.02811, 0.81061, -0.29370, -0.10519, -0.30929, 0.13658,
            -1.17286, 0.03428, -0.23938, 0.55208, 1.04584, -1.50084, 2.24646, -0.72173,
            0.33339, -0.28582, 1.44822, -2.05143, 0.33315, 0.30494, -1.96583, 0.50043,
            -2.28109, 2.10890, 1.04299, -0.12517, -1.47702, 1.46085, -0.99599, 0.73615,
            -0.14467, -0.37201, -0.29447, -0.19234, 2.82528, -0.90567, -0.30475, -1.89850,
            0.91847, 0.48298, -0.82306, 0.16032, 1.90976, 1.52726, 0.32446, -1.44915,
            1.61676, -0.35567, 1.20408, 0.66633, -1.55368, -1.18705, 1.83051, 0.34032,
        ];
        const GREEDY: [u32; 8] = [4, 84, 51, 75, 5, 66, 95, 61];
        let c = OcrConfig::from_json(&tiny_json()).unwrap();
        let files = tiny_files("ref", &c);
        let m = OcrModel::load(c, &files, Quant::Bf16).unwrap();
        let ids: Vec<u32> = (0..12).map(|i| ((i * 7 + 3) % 96) as u32).collect();
        let (logits, greedy) = run(&m, &ids, 12, 8);
        let d = logits.iter().zip(&WANT).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(d < 2e-4, "logits differ from the reference by {d}");
        assert_eq!(greedy, GREEDY);
        for chunk in [1, 5] {
            let (l, g) = run(&m, &ids, chunk, 8);
            let d = l.iter().zip(&logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(d < 2e-5, "passes of {chunk}: logits differ by {d}");
            assert_eq!(g, GREEDY);
        }
    }
}
