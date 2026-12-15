//! Inkling-2's passes of several tokens on Metal against its one-token passes, bit for bit:
//! speculative decoding (a block drafter, prompt lookup) verifies its drafts in one pass and
//! promises the plain greedy text, which holds only if the pass gives every token the logits a
//! one-token pass gives it. A tiny random checkpoint in the Metal engine's shapes, in bf16 and
//! with int8 matrices (`Quant::Q8`): a dot product over a block of those ends in a product by the
//! block's scale, which the compiler may fuse with the running sum in one kernel and not in
//! another (on an M3 Ultra the one-token output projection of `ink_mvc_*` did, and
//! `AtomicChat/Inkling-2-Mini-GGUF:AD-Q4_K`, whose attention matrices are Q8_0, decoded other
//! text with drafts than without). The checkpoint has 8 heads a layer
//! (`tiny::write_tiny_metal_wide`): with rows of 1024 values a lane of the output projection's
//! kernel sums two blocks, and a fused sum differs from a rounded product added (with the 4
//! heads of `write_tiny_metal` a lane has one block, which hides it).
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use oxinfer::dspark::Target;
use oxinfer::inkling::{Inkling2Config, Inkling2Model, tiny};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;

fn toks(n: usize, seed: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 31 + seed * 13 + i / 3) % 250) as u32).collect()
}

#[test]
fn inkling_verification_passes_are_one_token_passes_bit_for_bit() {
    let Ok(Some(_)) = oxinfer::gpu::init(oxinfer::platform::detected(), oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxinfer-ink-exact-metal-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    tiny::write_tiny_metal_wide(&dir, 6).unwrap();
    let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
    for quant in [Quant::Bf16, Quant::Q8] {
        let m = Inkling2Model::load(Inkling2Config::load(&dir).unwrap(), files, quant).unwrap();
        let mut s = m.new_session();
        // (In passes of 16: a longer pass runs on the host where the GPU has no matrix units.)
        for c in toks(48, 1).chunks(16) {
            m.forward(&mut s, c);
        }
        if !s.on_device() {
            // (The paravirtual GPU of CI's macOS virtual machines: as `metal_split_attention`.)
            eprintln!("[no Inkling-2 device engine here: skipped]");
            std::fs::remove_dir_all(&dir).ok();
            return;
        }
        let mut checked = 0;
        for (round, n) in [2usize, 3, 4, 7, 8, 16, 5].into_iter().enumerate() {
            let base = s.pos;
            let t = toks(n, 2 + round);
            let one: Vec<f32> = t.iter().flat_map(|&x| m.forward(&mut s, &[x])).collect();
            s.truncate(base).unwrap();
            let all = Target::forward_verify(&m, &mut s, &t, &[], &mut Vec::new(), false);
            assert!(s.on_device(), "{quant:?}: the pass of {n} tokens left the device");
            assert_eq!(all.len(), one.len());
            let differ = all.iter().zip(&one).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let worst = all.iter().zip(&one).fold(0f32, |w, (a, b)| w.max((a - b).abs()));
            assert_eq!(
                differ,
                0,
                "{quant:?}: a pass of {n} tokens after {base}: {differ} of {} logits are not the one-token passes' (up to {worst:.1e} apart)",
                one.len()
            );
            checked += one.len();
        }
        eprintln!("[Inkling-2 {quant:?} on Metal: {checked} logits of passes of 2 to 16 tokens are the one-token passes']");
    }
    std::fs::remove_dir_all(&dir).ok();
}
