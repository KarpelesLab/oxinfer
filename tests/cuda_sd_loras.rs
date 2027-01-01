//! Force a low-memory switch by shrinking the reported card only between
//! passes. The test owns the process-wide CUDA memory accounting.
#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::cuda::{card_held, set_card};
use oxinfer::platform::{DevicePref, GpuKind};
use oxinfer::sd::{Pipeline, adapters::AdapterPipeline, lora::LoraSpec, tiny};

fn image(pipe: &Pipeline) -> anyhow::Result<Vec<u8>> {
    let mut p = pipe.params("pine forest");
    (p.steps, p.width, p.height, p.seed, p.guidance) = (1, 320, 320, 42, 1.);
    Ok(pipe.generate(&p, &mut |_, _| {})?.0.rgb)
}

#[test]
fn only_inactive_cuda_weights_are_evicted() -> anyhow::Result<()> {
    if !matches!(oxinfer::gpu::ensure(DevicePref::Gpu(GpuKind::Cuda)), Ok(Some(_))) {
        assert!(!std::env::var("OXINFER_REQUIRE_CUDA").is_ok_and(|v| v == "1"), "CUDA unavailable");
        return Ok(());
    }
    const ROOM: u64 = 4 << 30;
    let dir = oxinfer::testdir::TestDir::new("cuda-sd-lora-pressure");
    tiny::write_pipeline(&dir)?;
    let file = dir.join("style.safetensors");
    tiny::write_lora(&file)?;
    let stack = [LoraSpec::new(file, 0.75)];

    set_card(Some(ROOM), 0);
    let mut pipe = AdapterPipeline::load(&dir, &[], 1, &mut |_| {})?;
    let base = image(pipe.base())?;
    let base_bytes = card_held();
    assert!(base_bytes > 0);

    set_card(Some(1), 0);
    let selected = pipe.with_loras(&stack, &mut |_| {}, |active| {
        let kept = card_held();
        set_card(Some(ROOM), 0);
        assert!(kept > 0 && kept < base_bytes, "base {base_bytes}, kept {kept}");
        image(active)
    })?;
    assert_ne!(base, selected);
    let used = card_held();
    // Repeating the selection should leave the same matrices in place.
    set_card(Some(1), 0);
    pipe.with_loras(&stack, &mut |_| panic!("cached blend was rebuilt"), |_| {
        assert_eq!(card_held(), used);
        Ok(())
    })?;
    let original = pipe.base();
    assert!(card_held() < used);
    set_card(Some(ROOM), 0);
    assert_eq!(image(original)?, base);
    assert_eq!(pipe.cached_blends(), 1);
    assert_eq!(
        pipe.with_loras(&stack, &mut |_| panic!("host blend was discarded"), image)?,
        selected
    );
    set_card(None, 0);
    Ok(())
}
