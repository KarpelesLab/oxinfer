//! Media kernels used on demand by the SIMD-group backend. Keep these
//! sources independent of text kernels so a change to one family only
//! invalidates that family's library.

use super::{cohere, dit, onnx, unet, vi};

pub(super) struct Group {
    pub(super) name: &'static str,
    prefixes: &'static [&'static str],
    parts: &'static [&'static str],
}

/// Diffusion transformers share row helpers. UNet has a separate
/// SIMD-group implementation. No other group needs them.
pub(super) const GROUPS: [Group; 5] = [
    Group {
        name: "diffusion",
        prefixes: &["dit", "clip", "flux", "ltx", "dv", "lv", "lb", "lu", "h3", "cor"],
        parts: &[dit::SRC, dit::LTX_SRC, dit::H3_SRC],
    },
    Group {
        name: "voice isolation",
        prefixes: &["vi"],
        parts: &[vi::SRC],
    },
    Group {
        name: "ONNX",
        prefixes: &["ox"],
        parts: &[onnx::SRC],
    },
    Group {
        name: "Cohere",
        prefixes: &["ca", "cd"],
        parts: &[cohere::SRC],
    },
    Group {
        name: "UNet",
        prefixes: &["un"],
        parts: &[unet::SRC, unet::SIMD_SRC],
    },
];

pub(super) fn of_kernel(kernel: &str) -> Option<&'static str> {
    let (prefix, _) = kernel.split_once('_')?;
    GROUPS.into_iter().find(|g| g.prefixes.contains(&prefix)).map(|g| g.name)
}

pub(super) fn source(name: &str) -> Option<String> {
    let group = GROUPS.into_iter().find(|g| g.name == name)?;
    let mut src = String::from("#include <metal_stdlib>\nusing namespace metal;\n#define MMA_UNITS 0\n#pragma clang fp reassociate(on)\n");
    for part in group.parts {
        src.push_str(part);
    }
    Some(src)
}
