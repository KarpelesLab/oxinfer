//! The Pottokao repository provides a Qwen3-VL text encoder and projector.
//! Compose the bare model ID with the original Qwen-Image-2.1 transformer.

use std::path::Path;

pub const REPO: &str = "pottokao/Qwen-Image-2.1-Text-Encoder-Heretic-GGUF";
pub const ENCODER: &str = "qwen3vl_8b_heretic-Q4_K_M.gguf";
pub const PROJECTOR: &str = "mmproj-qwen3vl_8b_heretic-f16.gguf";

// Download the pipeline marker last. The original text_encoder/ is unused.
pub(crate) const BASE_FILES: &[&str] = &[
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
    "scheduler/scheduler_config.json",
    "processor/added_tokens.json",
    "processor/merges.txt",
    "processor/preprocessor_config.json",
    "processor/special_tokens_map.json",
    "processor/tokenizer.json",
    "processor/tokenizer_config.json",
    "processor/video_preprocessor_config.json",
    "processor/vocab.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
    "model_index.json",
];

pub(crate) fn ready(dir: &Path) -> bool {
    [ENCODER, PROJECTOR].iter().chain(BASE_FILES).all(|name| dir.join(name).is_file())
}
