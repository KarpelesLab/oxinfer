//! Tencent's Joi C1-Avatar Turbo uses a separate local GPU runtime.

#[cfg(feature = "hf")]
pub mod cache;

/// The public release, with a 44-layer H3 LipSync backbone and TAEH3 decoder.
pub const REPO: &str = "tencent/Joi-C1-Avatar";

/// Diagnostic before the regular H3 loaders or the generic hub downloader run.
pub const STATUS: &str = "Joi C1-Avatar Turbo needs Tencent's separate local service. Review the MiniMax H3 Community License, prepare the upload assets and run `python run.py serve` in the Tencent checkout. Set --joi-port 8834 in oxinfer (server feature). See docs/joi.md.";

/// Recognize pinned revisions too, so planning a download cannot inadvertently
/// fetch an incomplete model (or the optional 720p upscaler).
pub fn is_repo(id: &str) -> bool {
    id.split('@').next().is_some_and(|name| name.eq_ignore_ascii_case(REPO))
}

/// Recognize the release layout without opening a PyTorch pickle.
pub fn is_checkpoint(path: &std::path::Path) -> bool {
    path.ends_with("weights/turbo/avatar.pt") || path.join("weights/turbo/avatar.pt").is_file()
}

#[cfg(all(test, feature = "hf"))]
#[test]
fn identify_before_contacting_the_hub() {
    for id in [REPO, "Tencent/Joi-C1-Avatar@main"] {
        assert_eq!(crate::hf::plan(id, None).err().unwrap().to_string(), STATUS);
        assert_eq!(crate::hf::resolve(id, None).unwrap_err().to_string(), STATUS);
    }
    assert!(is_checkpoint(std::path::Path::new("models/weights/turbo/avatar.pt")));
    assert!(!is_repo("MiniMaxAI/MiniMax-H3"));
    assert!(!is_repo("tencent/Joi-C1-Avatar-Pro"));
}
