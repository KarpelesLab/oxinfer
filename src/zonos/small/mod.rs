//! ZONOS3-Small GGUF bundles.
pub(crate) mod bundle;
use super::ZonosOptions;
pub use bundle::{cached, is_small, resolve};
/// Official repository. A bare ID selects Q4_0.
pub const REPO: &str = "Zyphra/ZONOS3-Small";
