//! LTX-2.3 (`Lightricks/LTX-2.3`, public): the release before LTX-2.5, whose checkpoints are
//! single files ("monoliths") holding every part but the text encoder (`model.diffusion_model.*`:
//! the transformer and its connectors; `vae.*`: the video VAE; `audio_vae.*`, `vocoder.*`: the
//! audio VAE, vocoder and bandwidth extension; `text_embedding_projection.*`: the feature
//! extractor's aggregate projections), with the release's `model_version` 2.3.0 and `config`
//! metadata. The text encoder is Gemma 3 12B (`gemma-3-12b-it-qat-q4_0-unquantized`, which the
//! release names; its public copy [`GEMMA_REPO`], transformers' layout).
//!
//! What differs from LTX-2.5 in the transformer: feed-forward biases (`ff.net.0.proj.bias`,
//! `ff.net.2.bias`; LTX-2.5 has `ff_bias: false`) and no learned keyframe embedding (no
//! generated keyframe slots, so no DFR temporal rounds). The VAEs, the vocoder and the x2 spatial
//! upsampler have LTX-2.5's shapes and configs; the pipelines differ by the checkpoint's
//! `model_version` as the reference's do: plain Euler steps in the distilled pipeline (the
//! ancestral sampler is LTX-2.5's), conditioning images re-compressed at CRF 33, no duration
//! head (121 frames unless told), the prompt enhancer the text encoder itself (Gemma 3 is an
//! instruct model). The release adds an x1.5 spatial upsampler (a rational resampler,
//! [`super::upsample`]).

use super::{Paths, Variant, VideoVae};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

/// The release.
pub const REPO: &str = "Lightricks/LTX-2.3";
/// Its FP8 checkpoints (`ltx-2.3-22b-{dev,distilled}-fp8`: ComfyUI's scaled float8_e4m3fn).
pub const FP8_REPO: &str = "Lightricks/LTX-2.3-fp8";
/// Its NVFP4 checkpoint (the dev transformer).
pub const NVFP4_REPO: &str = "Lightricks/LTX-2.3-nvfp4";
/// The text encoder the release names (`google/gemma-3-12b-it-qat-q4_0-unquantized`, gated),
/// in Lightricks' public copy (the same files: names, sizes).
pub const GEMMA_REPO: &str = "Lightricks/gemma-3-12b-it-qat-q4_0-unquantized";
/// The text encoder's folder name in a local LTX-2.3 folder.
pub const GEMMA_DIR: &str = "gemma-3-12b-it-qat-q4_0-unquantized";

/// The release's file names (at the top of their repositories).
pub mod files {
    /// Distilled 1.1 (bf16, 46.1 GB): the default.
    pub const DISTILLED_11: &str = "ltx-2.3-22b-distilled-1.1.safetensors";
    /// Distilled 1.0 (bf16).
    pub const DISTILLED_10: &str = "ltx-2.3-22b-distilled.safetensors";
    pub const DEV: &str = "ltx-2.3-22b-dev.safetensors";
    /// [`super::FP8_REPO`]'s: distilled 1.0 (29.5 GB) and dev (29.1 GB).
    pub const DISTILLED_FP8: &str = "ltx-2.3-22b-distilled-fp8.safetensors";
    pub const DEV_FP8: &str = "ltx-2.3-22b-dev-fp8.safetensors";
    /// [`super::NVFP4_REPO`]'s dev transformer (21.7 GB).
    pub const DEV_NVFP4: &str = "ltx-2.3-22b-dev-nvfp4.safetensors";
    /// The distilled LoRAs (rank 384, 7.6 GB): 1.1 (the default) and 1.0.
    pub const DISTILLED_LORA_11: &str = "ltx-2.3-22b-distilled-lora-384-1.1.safetensors";
    pub const DISTILLED_LORA_10: &str = "ltx-2.3-22b-distilled-lora-384.safetensors";
    pub const SPATIAL_X2: &str = "ltx-2.3-spatial-upscaler-x2-1.1.safetensors";
    pub const SPATIAL_X1_5: &str = "ltx-2.3-spatial-upscaler-x1.5-1.0.safetensors";
    pub const TEMPORAL_X2: &str = "ltx-2.3-temporal-upscaler-x2-1.0.safetensors";
}

/// The files of [`GEMMA_REPO`] the text encoder (and the prompt enhancer, a chat model) reads.
pub const GEMMA_FILES: [&str; 15] = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.json",
    "preprocessor_config.json",
    "processor_config.json",
    "model.safetensors.index.json",
    "model-00001-of-00005.safetensors",
    "model-00002-of-00005.safetensors",
    "model-00003-of-00005.safetensors",
    "model-00004-of-00005.safetensors",
    "model-00005-of-00005.safetensors",
];

/// The spatial upsampler of the two-stage pipelines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Spatial {
    /// x2 (both releases): the first stage at half the size.
    #[default]
    X2,
    /// LTX-2.3's x1.5 (`ltx-2.3-spatial-upscaler-x1.5-1.0`): the first stage at two thirds.
    X1_5,
}

impl Spatial {
    /// `x2` / `2`, `x1.5` / `1.5`.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.to_ascii_lowercase().as_str() {
            "x2" | "2" | "2x" => Self::X2,
            "x1.5" | "1.5" | "1.5x" => Self::X1_5,
            _ => return None,
        })
    }

    pub fn file(self) -> &'static str {
        match self {
            Self::X2 => files::SPATIAL_X2,
            Self::X1_5 => files::SPATIAL_X1_5,
        }
    }
}

/// Whether `spec` names one of the release's repositories.
pub fn is_repo(spec: &str) -> bool {
    matches!(spec, REPO | FP8_REPO | NVFP4_REPO)
}

/// The transformer a repository id means without `--transformer`: the FP8 repository's
/// distilled file, the NVFP4 one's dev file, else distilled 1.1 (bf16).
pub fn default_variant(spec: &str) -> Variant {
    match spec {
        FP8_REPO => Variant::DistilledFp8,
        NVFP4_REPO => Variant::DevNvfp4,
        _ => Variant::DistilledBf16,
    }
}

/// The repository and file of transformer `v`.
pub fn transformer_file(v: Variant) -> Result<(&'static str, &'static str)> {
    Ok(match v {
        Variant::DistilledBf16 | Variant::Distilled => (REPO, files::DISTILLED_11),
        Variant::Distilled10 => (REPO, files::DISTILLED_10),
        Variant::DevBf16 | Variant::DevInt8 => (REPO, files::DEV),
        Variant::DistilledFp8 => (FP8_REPO, files::DISTILLED_FP8),
        Variant::DevFp8 => (FP8_REPO, files::DEV_FP8),
        Variant::DevNvfp4 => (NVFP4_REPO, files::DEV_NVFP4),
        Variant::DistilledInt8 => {
            bail!("LTX-2.3 has no int8 transformer: distilled (bf16, the default), distilled-1.0, fp8, dev, dev-fp8, dev-nvfp4")
        }
        Variant::DistilledNvfp4 => bail!("LTX-2.3's NVFP4 file is the dev transformer: --transformer dev-nvfp4"),
    })
}

/// The distilled LoRA's file (`v10`: the one of distilled 1.0).
pub fn distilled_lora(v10: bool) -> &'static str {
    if v10 { files::DISTILLED_LORA_10 } else { files::DISTILLED_LORA_11 }
}

/// Whether `files` is an LTX monolith checkpoint (the transformer with the VAEs and the text
/// projections in one file: LTX-2.3's).
pub fn is_monolith(files: &crate::safetensors::ModelFiles) -> bool {
    files.has("vae.decoder.conv_in.conv.weight") && files.has("text_embedding_projection.video_aggregate_embed.weight")
}

/// Whether `path` is a monolith checkpoint file ([`is_monolith`]).
pub fn is_monolith_file(path: &Path) -> bool {
    path.is_file()
        && crate::safetensors::ModelFiles::open_file(path, false)
            .is_ok_and(|f| f.metadata("config").is_some_and(|c| c.contains("\"AVTransformer3DModel\"")) && is_monolith(&f))
}

/// Whether `dir` is a folder of the release (its checkpoints at the top).
pub fn is_release_dir(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|rd| {
        rd.flatten().any(|e| {
            let n = e.file_name().to_string_lossy().to_string();
            n.starts_with("ltx-2.3-22b-") && n.ends_with(".safetensors") && !n.contains("-lora-")
        })
    })
}

/// A Gemma 3 folder for the text encoder near `dir`: `dir/gemma-3-12b-it-qat-q4_0-unquantized`,
/// `dir/gemma`, `dir/text_encoder`, or the download cache's copy of [`GEMMA_REPO`].
pub fn find_gemma(dir: &Path, cache_dir: Option<&Path>) -> Option<PathBuf> {
    let has = |d: &Path| d.join("config.json").is_file() && d.join("tokenizer.json").is_file();
    [GEMMA_DIR, "gemma", "text_encoder"]
        .iter()
        .map(|n| dir.join(n))
        .chain([crate::model_cache::root(cache_dir).join(GEMMA_REPO.replace('/', "--"))])
        .find(|d| {
            has(d) && std::fs::read_dir(d).is_ok_and(|rd| rd.flatten().any(|e| e.file_name().to_string_lossy().ends_with(".safetensors")))
        })
}

/// The parts of a run from a monolith checkpoint `ckpt`: the transformer, the video and audio
/// VAEs and the text projections from it; the upsamplers and the distilled LoRA from `dir` when
/// there; the text encoder from [`find_gemma`].
pub fn paths_of(ckpt: &Path, dir: &Path, o: &super::FetchOptions, cache_dir: Option<&Path>) -> Result<Paths> {
    if o.vae == VideoVae::Diff {
        bail!("LTX-2.3 has no diffusion video decoder (--vae diff is LTX-2.5's)");
    }
    let have = |n: &str| Some(dir.join(n)).filter(|p| p.is_file());
    Ok(Paths {
        transformer: ckpt.to_path_buf(),
        text_encoder: find_gemma(dir, cache_dir),
        text_projection: Some(ckpt.to_path_buf()),
        video_vae: Some(ckpt.to_path_buf()),
        audio_vae: Some(ckpt.to_path_buf()),
        spatial_upsampler: have(o.spatial.file()),
        temporal_upsampler: have(files::TEMPORAL_X2),
        duration_head: None,
        loras: Vec::new(),
        distilled_lora: o.distilled_lora.then(|| dir.join(distilled_lora(o.distilled_lora_10))),
    })
}

/// The parts of a run of a local folder of the release (`variant`: the transformer; none: the
/// first present of distilled 1.1, 1.0, FP8, dev, dev FP8, dev NVFP4) or one of its checkpoint
/// files (the other parts from its folder).
pub fn resolve(path: &Path, variant: Option<Variant>, o: &super::FetchOptions, cache_dir: Option<&Path>) -> Result<Paths> {
    let (dir, ckpt) = if path.is_dir() {
        let order = [
            files::DISTILLED_11,
            files::DISTILLED_10,
            files::DISTILLED_FP8,
            files::DEV,
            files::DEV_FP8,
            files::DEV_NVFP4,
        ];
        let pick = match variant {
            Some(v) => Some(path.join(transformer_file(v)?.1)).filter(|p| p.is_file()),
            None => order.iter().map(|f| path.join(f)).find(|p| p.is_file()),
        }
        .with_context(|| format!("{}: no LTX-2.3 checkpoint (ltx-2.3-22b-*.safetensors)", path.display()))?;
        (path.to_path_buf(), pick)
    } else {
        (path.parent().map(Path::to_path_buf).unwrap_or_default(), path.to_path_buf())
    };
    paths_of(&ckpt, &dir, o, cache_dir)
}

/// The files of a run fetched into the download cache: the transformer from its repository
/// ([`transformer_file`]), the upsamplers and the distilled LoRA a run reads from [`REPO`], the
/// text encoder from [`GEMMA_REPO`].
pub fn fetch(o: &super::FetchOptions, cache_dir: Option<&Path>) -> Result<Paths> {
    let (repo, file) = transformer_file(o.variant)?;
    let mut main = vec![o.spatial.file()];
    if o.temporal_upsampler {
        main.push(files::TEMPORAL_X2);
    }
    if o.distilled_lora {
        main.push(distilled_lora(o.distilled_lora_10));
    }
    #[cfg(feature = "hf")]
    {
        let tdir = crate::hf::resolve_files(repo, &[file], cache_dir)?;
        let dir = crate::hf::resolve_files(REPO, &main, cache_dir)?;
        let mut p = paths_of(&tdir.join(file), &dir, o, cache_dir)?;
        if !o.own_text_encoder {
            p.text_encoder = Some(crate::hf::resolve_files(GEMMA_REPO, &GEMMA_FILES, cache_dir)?);
        }
        Ok(p)
    }
    #[cfg(not(feature = "hf"))]
    {
        let _ = (cache_dir, main, repo, file);
        bail!("{REPO}: built without the `hf` feature, so the release's files cannot be fetched (name a local folder)")
    }
}

/// The text encoder of `p` when it has none: [`GEMMA_REPO`] fetched into the download cache.
pub fn fetch_gemma(p: &mut Paths, cache_dir: Option<&Path>) -> Result<()> {
    if p.text_encoder.is_some() {
        return Ok(());
    }
    #[cfg(feature = "hf")]
    {
        p.text_encoder = Some(crate::hf::resolve_files(GEMMA_REPO, &GEMMA_FILES, cache_dir)?);
        Ok(())
    }
    #[cfg(not(feature = "hf"))]
    {
        let _ = cache_dir;
        bail!("LTX-2.3 needs its Gemma 3 text encoder ({GEMMA_REPO}; --text-encoder DIR): built without the `hf` feature")
    }
}

/// The files a download of an LTX-2.3 repository takes, told from its listing: the default
/// checkpoint (distilled 1.1; the FP8 repository's distilled file, the NVFP4 one's dev file)
/// and the x2 spatial upsampler, those the repository has. None for another repository.
pub fn repo_files(names: &[&str]) -> Option<Vec<String>> {
    let pick: &[&str] = if names.contains(&files::DISTILLED_11) {
        &[files::DISTILLED_11, files::SPATIAL_X2]
    } else if names.contains(&files::DISTILLED_FP8) {
        &[files::DISTILLED_FP8]
    } else if names.contains(&files::DEV_NVFP4) {
        &[files::DEV_NVFP4]
    } else {
        return None;
    };
    Some(pick.iter().filter(|f| names.contains(f)).map(|f| f.to_string()).collect())
}
