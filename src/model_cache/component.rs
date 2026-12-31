//! Repositories that oxinfer uses only as parts of larger pipelines. The
//! presence of a config file or weights does not make them chat models.

/// A supporting checkpoint and an example of the model that uses it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct Component {
    /// What these files provide.
    pub role: &'static str,
    /// Catalog ID of a model that uses these files.
    pub parent: &'static str,
    /// How the parent uses this component.
    pub usage: &'static str,
}

const COMPONENTS: &[(&str, Component)] = &[
    (
        crate::tts::DEFAULT_SNAC,
        Component {
            role: "SNAC 24 kHz audio codec",
            parent: "unsloth/orpheus-3b-0.1-ft",
            usage: "Orpheus uses this decoder by default to turn speech tokens into audio. Set snac to select a local copy.",
        },
    ),
    (
        crate::depth_pro::FOCAL_REPO,
        Component {
            role: "Depth Pro 2 focal length estimator",
            parent: "apple/DepthPro2-S",
            usage: "Depth Pro 2 uses this estimator by default for metric depth. Set focal to select a local copy.",
        },
    ),
    (
        crate::longcat_avatar::BASE_REPO,
        Component {
            role: "LongCat video text encoder, tokenizer and VAE",
            parent: crate::longcat_avatar::AVATAR_REPO,
            usage: "LongCat-Video-Avatar uses these files by default. Set avatar_base to select a local copy.",
        },
    ),
    (
        crate::janus::flow::DEFAULT_VAE,
        Component {
            role: "SDXL image VAE",
            parent: "deepseek-ai/JanusFlow-1.3B",
            usage: "JanusFlow uses this image decoder when it has no bundled VAE. Set vae to select a local copy.",
        },
    ),
    (
        crate::magi2::FULL_DECODER_REPO,
        Component {
            role: "MAGI-2 video decoder",
            parent: crate::magi2::FULL_REPO,
            usage: "TurboVAED decodes video latents for the full MAGI-2 pipeline. The server cannot run that pipeline.",
        },
    ),
    (
        crate::magi2::FULL_AUDIO_REPO,
        Component {
            role: "MAGI-2 audio decoder",
            parent: crate::magi2::FULL_REPO,
            usage: "EAR VAE decodes audio latents for the full MAGI-2 pipeline. The server cannot run that pipeline.",
        },
    ),
];

/// Match a published ID or its exact local folder name. Keep other publishers'
/// repositories distinct even if they happen to share the same basename.
pub(crate) fn component(source: &str) -> Option<&'static Component> {
    let source = source.trim_end_matches(['/', '\\']);
    let leaf = source.rsplit(['/', '\\']).next()?;
    if source == "gigaam:vad" || leaf == "gigaam--vad" {
        return Some(&Component {
            role: "GigaAM voice activity detector",
            parent: "ai-sage/GigaAM-v4",
            usage: "Splits long recordings into speech segments. GigaAM ASR loads its own copy from ai-sage/GigaAM-v4.",
        });
    }
    let local = leaf == source || std::path::Path::new(source).is_absolute() || source.starts_with("./") || source.starts_with("../");
    COMPONENTS.iter().find_map(|&(repo, ref c)| {
        let (owner, name) = repo.split_once('/')?;
        let matches = source.eq_ignore_ascii_case(repo)
            || (local && leaf.eq_ignore_ascii_case(name))
            || leaf
                .split_once("--")
                .is_some_and(|(org, folder)| org.eq_ignore_ascii_case(owner) && folder.eq_ignore_ascii_case(name));
        matches.then_some(c)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn component_files_are_visible_without_advertising_a_standalone_model() {
        let root = crate::testdir::TestDir::new("cache-components");
        for &(repo, ref c) in COMPONENTS {
            assert!(crate::advisor::lookup(c.parent).is_some(), "{}", c.parent);
            assert_eq!(component(&repo.to_lowercase()), Some(c));
            let (_, name) = repo.split_once('/').unwrap();
            assert_eq!(component(&format!("other/{name}")), None);
            assert_eq!(component(&format!("{repo}-different")), None);
            for folder in [repo.replace('/', "--"), name.to_owned()] {
                let dir = root.join(folder);
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(dir.join("config.json"), b"{}").unwrap();
                std::fs::write(dir.join("model.safetensors"), b"data").unwrap();
                let e = crate::model_cache::entry_at(&dir).unwrap();
                assert_eq!(e.component, Some(c));
                assert!(!e.usable);
                assert!(e.specs().is_empty());
                let json = e.to_json();
                assert_eq!(json["bytes"], 6);
                assert_eq!(json["component"]["parent"], c.parent);
                assert_eq!(json["checkpoints"], serde_json::json!([]));
                assert_eq!(component(dir.to_str().unwrap()), Some(c));
            }
        }
        assert!(component(crate::longcat_avatar::AVATAR_REPO).is_none());
        assert!(component("apple/DepthPro2-L").is_none());
        assert!(component("other--snac_24khz").is_none());
    }
}
