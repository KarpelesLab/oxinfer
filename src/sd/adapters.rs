//! Selectable LoRA blends for Stable Diffusion. A blend owns the layers it changes and
//! borrows the rest through shared handles, including the accelerator's device weights.
//! The normal fixed-merge loader needs no index or retained checkpoint mappings.

use super::Pipeline;
use super::clip::{ClipText, Table};
use super::lora::{LoraSpec, Loras, Part};
use super::ops::{Conv, Linear, Tensors};
use super::unet::Unet;
use anyhow::{Result, ensure};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex};

type Index<T> = Mutex<HashMap<String, Arc<T>>>;

/// Filled once by the ordinary component loaders. These handles include padding and
/// device-side state, so a switch never uploads another copy of an unchanged matrix.
#[derive(Default)]
pub(super) struct Layers {
    linear: Index<Linear>,
    conv: Index<Conv>,
    table: Index<Table>,
}

impl Layers {
    // Sum only the active matrices still to be uploaded. This estimate
    // excludes padding and may count small layers that execute on the host.
    fn upload_bytes(&self, overrides: Option<&Self>) -> u64 {
        fn missing<T>(original: &Index<T>, changed: Option<&Index<T>>, bytes: impl Fn(&T) -> u64) -> u64 {
            let changed = changed.map(|x| x.lock().unwrap_or_else(|e| e.into_inner()));
            original
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .map(|(name, base)| bytes(changed.as_ref().and_then(|m| m.get(name)).unwrap_or(base)))
                .sum()
        }
        missing(&self.linear, overrides.map(|o| &o.linear), Linear::upload_bytes)
            + missing(&self.conv, overrides.map(|o| &o.conv), Conv::upload_bytes)
    }

    /// # Safety
    /// All selected weights must be idle on the CUDA backend. When
    /// `replaced` is present, keep all the non-overridden weights.
    unsafe fn release_cuda(&self, replaced: Option<&Self>) {
        fn release<T>(layers: &Index<T>, replaced: Option<&Index<T>>, drop_idle: impl Fn(&T)) {
            let layers = layers.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(overrides) = replaced {
                let overrides = overrides.lock().unwrap_or_else(|e| e.into_inner());
                for name in overrides.keys() {
                    if let Some(layer) = layers.get(name) {
                        drop_idle(layer);
                    }
                }
            } else {
                for layer in layers.values() {
                    drop_idle(layer);
                }
            }
        }
        // SAFETY: only the inactive weights identified by the caller.
        release(&self.linear, replaced.map(|o| &o.linear), |w| unsafe { w.release_cuda() });
        release(&self.conv, replaced.map(|o| &o.conv), |w| unsafe { w.release_cuda() });
    }
}

impl Tensors {
    fn shared_layer<T>(&self, name: &str, index: impl FnOnce(&Layers) -> &Index<T>, load: impl FnOnce() -> Result<T>) -> Result<Arc<T>> {
        let Some(base) = &self.shared else { return load().map(Arc::new) };
        if let Some(patches) = &self.request {
            if patches.targets(name) {
                let layer = Arc::new(load()?);
                if let Some(changed) = &self.changed {
                    index(changed)
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(name.into(), layer.clone());
                }
                return Ok(layer);
            }
            return index(base)
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(name)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("missing base layer {name}"));
        }
        let layer = Arc::new(load()?);
        index(base)
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(name.into(), layer.clone());
        Ok(layer)
    }

    pub(super) fn shared_linear(&self, p: &str) -> Result<Arc<Linear>> {
        self.shared_layer(&format!("{p}.weight"), |l| &l.linear, || Linear::load(self, p))
    }

    pub(super) fn shared_conv(&self, p: &str) -> Result<Arc<Conv>> {
        self.shared_layer(&format!("{p}.weight"), |l| &l.conv, || Conv::load(self, p))
    }

    pub(super) fn shared_table(&self, name: &str, load: impl FnOnce() -> Result<Table>) -> Result<Arc<Table>> {
        self.shared_layer(name, |l| &l.table, load)
    }
}

/// Keep the original precision for layers we might need to re-merge. A second rounding
/// (adding the requested delta to the already rounded fixed merge) changes the image.
pub(super) struct Source {
    part: Part,
    config: serde_json::Value,
    weights: Tensors,
}

impl Source {
    pub(super) fn prepare(sources: Option<&mut Vec<Self>>, part: Part, dir: &Path, mut weights: Tensors) -> Result<Tensors> {
        if let Some(sources) = sources {
            weights.shared = Some(Arc::default());
            sources.push(Self {
                part,
                config: crate::config::read_config(&dir.join("config.json"))?,
                weights: weights.for_request(None),
            });
        }
        Ok(weights)
    }
}

#[derive(Default)]
struct Blend {
    specs: Vec<LoraSpec>,
    weight_bytes: u64,
    /// Base index and its overrides for each modified component.
    layers: Vec<(Arc<Layers>, Arc<Layers>)>,
    unet: Option<Unet>,
    text: Option<ClipText>,
    text2: Option<ClipText>,
}

impl Blend {
    fn matches(&self, specs: &[LoraSpec]) -> bool {
        self.specs == specs
    }

    fn build(
        sources: &[Source],
        specs: Vec<LoraSpec>,
        report: &mut dyn FnMut(&str),
        reserve: impl FnOnce(u64) -> Result<()>,
    ) -> Result<Self> {
        let set = Arc::new(Loras::open(&specs)?);
        let mut blend = Self {
            specs,
            ..Default::default()
        };
        let mut changes = Vec::new();
        for source in sources {
            let Some(patches) = set.resolve(source.part, &source.weights)? else {
                continue;
            };
            blend.weight_bytes = blend.weight_bytes.saturating_add(patches.weight_bytes);
            changes.push((source, patches));
        }
        // Resolve shapes first. A missing file or incompatible layer should
        // not push a usable blend out of the cache. Evict before allocating.
        if !changes.is_empty() {
            reserve(blend.weight_bytes)?;
        }
        for (source, patches) in changes {
            let t = source.weights.for_request(Some(patches));
            blend.layers.push((t.shared.clone().unwrap(), t.changed.clone().unwrap()));
            match source.part {
                Part::Unet => blend.unet = Some(Unet::from_config(&source.config, t)?),
                Part::Text => blend.text = Some(ClipText::from_config(&source.config, t)?),
                Part::Text2 => blend.text2 = Some(ClipText::from_config(&source.config, t)?),
            }
        }
        for line in set.report()? {
            report(&line);
        }
        Ok(blend)
    }

    // Move model-specific state together, including each UNet's contexts and
    // cross-attention cache. CUDA's sessions only hold kernels and scratch:
    // leave them on the active pipeline so each blend need not retain another
    // copy. Metal sessions cache model-specific data such as padded weights.
    fn swap(&mut self, pipe: &mut Pipeline, keep_scratch: bool) {
        if let Some(u) = &mut self.unet {
            std::mem::swap(&mut pipe.unet, u);
            if keep_scratch {
                std::mem::swap(&mut pipe.unet.gpu, &mut u.gpu);
            }
        }
        if let Some(te) = &mut self.text {
            std::mem::swap(&mut pipe.text, te);
            if keep_scratch {
                std::mem::swap(&mut pipe.text.gpu, &mut te.gpu);
            }
        }
        if let (Some(te), Some(xl)) = (&mut self.text2, &mut pipe.xl) {
            std::mem::swap(&mut xl.text, te);
            if keep_scratch {
                std::mem::swap(&mut xl.text.gpu, &mut te.gpu);
            }
        }
    }
}

struct Active<'a> {
    pipe: &'a mut Pipeline,
    blend: &'a mut Blend,
    keep_scratch: bool,
}

impl<'a> Active<'a> {
    fn new(pipe: &'a mut Pipeline, blend: &'a mut Blend, keep_scratch: bool) -> Self {
        blend.swap(pipe, keep_scratch);
        Self { pipe, blend, keep_scratch }
    }
}

impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.blend.swap(self.pipe, self.keep_scratch);
    }
}

/// One SD 1.x, 2.x or XL pipeline plus a least-recently-used cache of request blends.
/// Each call borrows the pipeline exclusively. Wrap it in a mutex to queue multiple
/// callers. Weights and LoRA files should remain unchanged while it is loaded.
pub struct AdapterPipeline {
    pipe: Pipeline,
    sources: Vec<Source>,
    recent: VecDeque<Blend>,
    capacity: usize,
    weight_limit: u64,
}

fn cuda_active() -> bool {
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    {
        crate::gpu::active()
            .and_then(|be| be.as_any())
            .is_some_and(|be| be.is::<crate::cuda::CudaBackend>())
    }
    #[cfg(not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))))]
    {
        false
    }
}

impl AdapterPipeline {
    /// Loads one base (including any permanently applied `fixed` adapters). Keep up to
    /// `capacity` additional blends warm. Zero discards each at the end of the call.
    pub fn load(dir: &Path, fixed: &[LoraSpec], capacity: usize, report: &mut dyn FnMut(&str)) -> Result<Self> {
        let mut sources = Vec::new();
        let pipe = Pipeline::load_inner(dir, fixed, report, Some(&mut sources))?;
        Ok(Self {
            pipe,
            sources,
            recent: VecDeque::new(),
            capacity,
            weight_limit: u64::MAX,
        })
    }

    /// The base with its fixed merge. Like selecting an empty stack, this
    /// may return inactive CUDA weights to host memory when VRAM is scarce.
    pub fn base(&self) -> &Pipeline {
        if !self.recent.is_empty() && cuda_active() {
            self.make_room(None);
        }
        &self.pipe
    }

    /// Inspect defaults without changing residency ahead of an adapter request.
    #[cfg(any(
        feature = "capi",
        all(feature = "server", not(target_arch = "wasm32")),
        all(feature = "web", target_arch = "wasm32", target_os = "unknown")
    ))]
    pub(crate) fn configured(&self) -> &Pipeline {
        &self.pipe
    }

    fn make_room(&self, active: Option<&Blend>) {
        let Some(be) = crate::gpu::active() else { return };
        let Some((mut free, total)) = be.device_memory() else { return };
        // A measured 1024² SDXL decoder transient is just under 5 GiB.
        // Leave this much where possible, scaling down on smaller cards.
        let reserve = (5u64 << 30).min(total / 3);
        let needed = self.upload_bytes(active).saturating_add(reserve);
        // Reclaim the least recent GPU copies first. Keep the already merged
        // host matrices and all unchanged base weights, including the VAE.
        for blend in &self.recent {
            if free >= needed {
                return;
            }
            for (_, layers) in &blend.layers {
                // SAFETY: overrides in the private LRU are unreachable from
                // base(). with_loras takes &mut self and removed the active
                // entry before this call. CUDA sessions retain no weight
                // references between passes. The index locks serialize drops.
                unsafe {
                    layers.release_cuda(None);
                }
            }
            free = be.device_memory().map_or(0, |m| m.0);
        }
        if free < needed
            && let Some(blend) = active
        {
            for (base, overrides) in &blend.layers {
                // SAFETY: the caller has the exclusive pipeline borrow. Only
                // the old copies of matrices replaced in this pass are idle.
                unsafe {
                    base.release_cuda(Some(overrides));
                }
            }
        }
    }

    fn upload_bytes(&self, active: Option<&Blend>) -> u64 {
        self.sources
            .iter()
            .filter_map(|s| s.weights.shared.as_ref())
            .map(|base| {
                let changed = active
                    .and_then(|b| b.layers.iter().find(|(src, _)| Arc::ptr_eq(base, src)))
                    .map(|(_, c)| c.as_ref());
                base.upload_bytes(changed)
            })
            .sum()
    }

    /// Set [`Pipeline::set_clip_cache`] for the base and all current and
    /// future text adapters. UNet-only adapters reuse the base encodings.
    pub fn set_clip_cache(&mut self, entries: usize) {
        self.pipe.set_clip_cache(entries);
        for b in &mut self.recent {
            for t in [&mut b.text, &mut b.text2].into_iter().flatten() {
                t.set_cache(Some(entries));
            }
        }
    }

    /// Additional blends kept warm, excluding the base.
    pub fn cached_blends(&self) -> usize {
        self.recent.len()
    }

    /// Bytes of changed bf16 matrices across cached blends. This counts a
    /// matrix once per blend even when several adapters change it. It excludes
    /// shared weights, accelerator copies, padding and session workspaces.
    pub fn cached_weight_bytes(&self) -> u64 {
        self.recent.iter().map(|b| b.weight_bytes).sum()
    }

    /// Limit the cache by changed matrix bytes as well as blend count.
    /// Lowering the limit releases older blends immediately. A blend larger
    /// than this limit can still run, but is discarded after the call.
    pub fn set_cache_weight_limit(&mut self, bytes: u64) {
        self.weight_limit = bytes;
        while self.cached_weight_bytes() > bytes {
            self.recent.pop_front();
        }
    }

    /// Release cached weights and device sessions. Use before replacing an adapter file.
    pub fn clear(&mut self) {
        self.recent.clear();
    }

    /// Merge one stack on the host without running inference. Existing blends
    /// stay cached. Fails if there is no room under either cache limit. Device
    /// uploads still happen on first use, and normal requests can evict a blend.
    pub fn warm_loras(&mut self, specs: &[LoraSpec], report: &mut dyn FnMut(&str)) -> Result<()> {
        self.warm(specs, report, |_| Ok(()))
    }

    pub(super) fn warm(&mut self, specs: &[LoraSpec], report: &mut dyn FnMut(&str), reserve: impl FnOnce(u64) -> Result<()>) -> Result<()> {
        ensure!(
            !specs.is_empty() && specs.iter().all(|s| s.scale.is_finite() && s.scale != 0.),
            "warming requires a nonempty stack with finite, nonzero strengths"
        );
        if self.recent.iter().any(|b| b.matches(specs)) {
            return Ok(());
        }
        ensure!(self.recent.len() < self.capacity, "increase lora_cache to fit the requested blends");
        let remaining = self.weight_limit.saturating_sub(self.cached_weight_bytes());
        let blend = Blend::build(&self.sources, specs.to_vec(), report, |bytes| {
            ensure!(bytes <= remaining, "increase lora_cache_mb to fit the requested blends");
            reserve(bytes)
        })?;
        self.recent.push_back(blend);
        Ok(())
    }

    /// Run a request with extra adapters in the given order. `report` receives merge
    /// summaries on a cache miss. An empty or all-zero selection runs on the base.
    /// After the call the base is restored, including on errors and unwinding.
    pub fn with_loras<T>(
        &mut self,
        specs: &[LoraSpec],
        report: &mut dyn FnMut(&str),
        run: impl FnOnce(&Pipeline) -> Result<T>,
    ) -> Result<T> {
        ensure!(specs.iter().all(|s| s.scale.is_finite()), "LoRA strengths must be finite");
        let specs: Vec<_> = specs.iter().filter(|s| s.scale != 0.).cloned().collect();
        if specs.is_empty() {
            return run(self.base());
        }
        let mut blend = if let Some(i) = self.recent.iter().position(|b| b.matches(&specs)) {
            self.recent.remove(i).unwrap()
        } else {
            let mut used = self.cached_weight_bytes();
            Blend::build(&self.sources, specs, report, |bytes| {
                while !self.recent.is_empty() && (self.recent.len() >= self.capacity || used > self.weight_limit.saturating_sub(bytes)) {
                    used -= self.recent.pop_front().unwrap().weight_bytes;
                }
                Ok(())
            })?
        };
        let result = {
            if let Some(u) = &blend.unet {
                u.set_gpu_pass(self.pipe.unet.gpu_pass());
            }
            if let Some(text) = &mut blend.text {
                text.set_cache(self.pipe.text.cache_capacity());
                text.set_device_passes(self.pipe.text.device_passes());
            }
            if let (Some(text), Some(xl)) = (&mut blend.text2, &self.pipe.xl) {
                text.set_cache(xl.text.cache_capacity());
                text.set_device_passes(xl.text.device_passes());
            }
            let keep_scratch = cuda_active();
            if keep_scratch {
                self.make_room(Some(&blend));
            }
            let active = Active::new(&mut self.pipe, &mut blend, keep_scratch);
            run(active.pipe)
        };
        if self.capacity > 0 && blend.weight_bytes <= self.weight_limit {
            self.recent.push_back(blend);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sd::tiny;
    use crate::video::RgbImage;

    fn image(pipe: &Pipeline, edit: bool) -> Result<Vec<u8>> {
        let mut p = pipe.params("pine tree");
        (p.steps, p.guidance, p.seed) = (1, 1., 71);
        let (image, _) = if edit {
            let im = RgbImage {
                width: 64,
                height: 64,
                data: vec![123; 64 * 64 * 3],
            };
            pipe.img2img(&p, &im, 1., &mut |_, _| {})?
        } else {
            pipe.generate(&p, &mut |_, _| {})?
        };
        Ok(image.rgb)
    }

    #[test]
    #[ignore = "needs Node and web/public/oxinfer.wasm (cd web && npm run wasm)"]
    fn wasm_switchable_loras() -> Result<()> {
        let dir = crate::testdir::TestDir::new("sd-wasm-loras");
        tiny::write_pipeline(&dir.join("model"))?;
        tiny::write_xl_pipeline(&dir.join("xl"))?;
        tiny::write_unet_with(&dir.join("instruct"), tiny::CROSS, None, 8)?;
        tiny::write_lora(&dir.join("ink.safetensors"))?;
        // Big enough to take the WebGPU path on the tiny UNet at 320 x 320.
        let mut t = crate::flux::tiny::Tensors::new(67);
        let layer = "unet.up_blocks.0.upsamplers.0.conv";
        t.add(&format!("{layer}.lora_A.weight"), &[2, 64, 3, 3], 0.1, 0.);
        t.add(&format!("{layer}.lora_B.weight"), &[64, 2, 1, 1], 0.1, 0.);
        t.write(&dir.join("wide.safetensors"))?;
        let status = std::process::Command::new("node")
            .arg("web/scripts/sd-loras.mjs")
            .arg(dir.path())
            .status()?;
        ensure!(status.success(), "wasm SD adapter test failed: {status}");
        Ok(())
    }

    #[test]
    fn fixed_plus_selected_matches_a_single_merge() -> Result<()> {
        crate::gpu::on_cpu(|| {
            let dir = crate::testdir::path("sd-request-loRA-xl");
            tiny::write_xl_pipeline(&dir)?;
            let first = dir.join("first.safetensors");
            tiny::write_lora(&first)?;
            let second = dir.join("second.safetensors");
            let mut t = crate::flux::tiny::Tensors::new(6);
            t.add("lora_te2_text_projection.lora_down.weight", &[3, 16], 0.6, 0.);
            t.add("lora_te2_text_projection.lora_up.weight", &[12, 3], 0.6, 0.);
            t.add("unet.add_embedding.linear_1.lora_A.weight", &[3, 60], 0.1, 0.);
            t.add("unet.add_embedding.linear_1.lora_B.weight", &[128, 3], 0.1, 0.);
            t.write(&second)?;
            let specs = [LoraSpec::new(&first, 0.3), LoraSpec::new(&first, -1.), LoraSpec::new(&second, 0.5)];
            let mut pipeline = AdapterPipeline::load(&dir, &specs[..1], 2, &mut |_| {})?;
            pipeline.set_clip_cache(2);
            pipeline.base().set_gpu_pass(false);
            let fixed = image(pipeline.base(), false)?;
            let merged = Pipeline::load_with_loras(&dir, &specs, &mut |_| {})?;
            let expected = image(&merged, false)?;
            assert_ne!(expected, fixed);
            let mut merges = 0;
            let actual = pipeline.with_loras(&specs[1..], &mut |_| merges += 1, |p| {
                assert!(!p.unet.gpu_pass() && !p.text.device_passes() && !p.xl.as_ref().unwrap().text.device_passes());
                assert_eq!(p.text.cache_capacity(), Some(2));
                assert_eq!(p.xl.as_ref().unwrap().text.cache_capacity(), Some(2));
                image(p, false)
            })?;
            assert_eq!(merges, 2);
            assert_eq!(expected, actual);
            assert_eq!(image(pipeline.base(), false)?, fixed);
            let edited = pipeline.with_loras(&specs[1..], &mut |_| panic!("cache miss"), |p| image(p, true))?;
            assert_eq!(edited, image(&merged, true)?);
            let mixed = pipeline.with_loras(&specs[2..], &mut |_| {}, |p| image(p, false))?;
            assert_ne!(mixed, actual);
            assert_eq!(
                pipeline.with_loras(&specs[1..], &mut |_| panic!("cache miss"), |p| image(p, false))?,
                actual
            );
            // Touching the first blend just made the second the LRU.
            pipeline.with_loras(&specs[..1], &mut |_| {}, |_| Ok(()))?;
            assert_eq!(pipeline.recent.len(), 2);
            assert!(pipeline.recent[0].matches(&specs[1..]));
            pipeline.clear();
            assert!(pipeline.recent.is_empty());
            Ok(())
        })
    }

    #[test]
    fn warming_does_not_evict_or_upload() -> Result<()> {
        crate::gpu::on_cpu(|| {
            let dir = crate::testdir::TestDir::new("sd-warm-loras");
            tiny::write_pipeline(dir.path())?;
            let file = dir.join("ink.safetensors");
            tiny::write_lora(&file)?;
            let mut pipe = AdapterPipeline::load(dir.path(), &[], 2, &mut |_| {})?;
            let a = [LoraSpec::new(&file, 0.5)];
            let b = [LoraSpec::new(&file, -1.)];
            let plain = image(pipe.base(), false)?;
            let mut reserved = 0;
            pipe.warm(&a, &mut |_| {}, |bytes| {
                reserved = bytes;
                Ok(())
            })?;
            assert!(reserved > 0);
            assert_eq!(pipe.cached_weight_bytes(), reserved);
            pipe.warm_loras(&a, &mut |_| panic!("duplicate merge"))?;
            pipe.set_cache_weight_limit(2 * reserved - 1);
            assert!(pipe.warm_loras(&b, &mut |_| panic!("over budget")).is_err());
            pipe.set_cache_weight_limit(2 * reserved);
            assert!(pipe.warm(&b, &mut |_| panic!("no room"), |_| anyhow::bail!("no room")).is_err());
            pipe.warm_loras(&b, &mut |_| {})?;
            assert!(pipe.warm_loras(&[LoraSpec::new(&file, 1.)], &mut |_| panic!("full")).is_err());
            assert_eq!(pipe.cached_blends(), 2);
            assert_eq!(pipe.cached_weight_bytes(), 2 * reserved);
            assert_eq!(plain, image(pipe.base(), false)?);
            for specs in [a, b] {
                let actual = pipe.with_loras(&specs, &mut |_| panic!("cache miss"), |p| image(p, false))?;
                let fixed = Pipeline::load_with_loras(dir.path(), &specs, &mut |_| {})?;
                assert_eq!(actual, image(&fixed, false)?);
            }
            Ok(())
        })
    }

    #[test]
    fn prompt_cache_follows_the_text_weights() -> Result<()> {
        crate::gpu::on_cpu(|| {
            let dir = crate::testdir::TestDir::new("sd-cache-text-loras");
            tiny::write_pipeline(dir.path())?;
            let file = dir.join("ink.safetensors");
            tiny::write_lora(&file)?;
            let mut pipe = AdapterPipeline::load(dir.path(), &[], 1, &mut |_| {})?;
            let encode = |p: &Pipeline| -> Result<Vec<f32>> { Ok(p.encode_prompt("a cat")) };
            let a = [LoraSpec::new(&file, 0.5)];
            let b = [LoraSpec::new(&file, -1.)];
            let base = encode(pipe.base())?;
            let first = pipe.with_loras(&a, &mut |_| {}, encode)?;
            let second = pipe.with_loras(&b, &mut |_| {}, encode)?;
            assert!(first != second && first != base && second != base);
            pipe.set_clip_cache(2);
            for (specs, want) in [(&b, &second), (&a, &first), (&b, &second)] {
                for _ in 0..2 {
                    let got = pipe.with_loras(specs, &mut |_| {}, |p| {
                        assert_eq!(p.text.cache_capacity(), Some(2));
                        encode(p)
                    })?;
                    assert_eq!(got, *want);
                    assert_eq!(encode(pipe.base())?, base);
                }
            }
            pipe.set_clip_cache(0);
            assert_eq!(pipe.base().text.cache_capacity(), Some(0));
            assert_eq!(pipe.recent[0].text.as_ref().unwrap().cache_capacity(), Some(0));
            Ok(())
        })
    }

    #[test]
    fn cache_budgets_count_distinct_changed_matrices() -> Result<()> {
        crate::gpu::on_cpu(|| {
            let dir = crate::testdir::TestDir::new("sd-blend-weight-limit");
            tiny::write_pipeline(dir.path())?;
            let file = dir.join("ink.safetensors");
            tiny::write_lora(&file)?;
            let mut p = AdapterPipeline::load(dir.path(), &[], 3, &mut |_| {})?;
            let a = LoraSpec::new(&file, 0.25);
            let b = LoraSpec::new(&file, 0.75);
            let both = [a.clone(), b.clone()];
            let bytes = 2 * (32 * 4 * 9 + tiny::CROSS * tiny::CROSS) as u64;
            p.set_cache_weight_limit(bytes * 2);
            for sel in [&both[..], std::slice::from_ref(&a), std::slice::from_ref(&b)] {
                p.with_loras(sel, &mut |_| {}, |_| Ok(()))?;
            }
            assert_eq!(p.cached_blends(), 2);
            assert_eq!(p.cached_weight_bytes(), bytes * 2);
            assert!(p.recent[0].matches(std::slice::from_ref(&a)));
            p.set_cache_weight_limit(bytes);
            assert_eq!(p.cached_blends(), 1);
            assert!(
                p.with_loras(&[LoraSpec::new(dir.join("absent"), 1.)], &mut |_| {}, |_| Ok(()))
                    .is_err()
            );
            p.with_loras(&[b], &mut |_| panic!("unexpected eviction"), |_| Ok(()))?;
            p.set_cache_weight_limit(bytes - 1);
            p.with_loras(&both, &mut |_| {}, |_| Ok(()))?;
            assert_eq!(p.cached_weight_bytes(), 0);
            assert_eq!(p.cached_blends(), 0);
            Ok(())
        })
    }

    /// A session created during a request stays with the base when scratch
    /// is reusable, or with the selected weights when it includes model data.
    #[test]
    fn session_ownership_survives_adapter_switches() -> Result<()> {
        use crate::gpu::{dit, unet};

        struct Scratch;
        impl unet::Session for Scratch {
            fn forward(&mut self, _: &unet::Graph, _: &[unet::Item], _: &mut [Vec<f32>]) -> bool {
                unreachable!()
            }
        }
        impl dit::ClipSession for Scratch {
            fn forward(&mut self, _: &dit::ClipModel, _: &[f32], _: usize, _: Option<&mut Vec<f32>>, _: &mut Vec<f32>) -> bool {
                unreachable!()
            }
        }

        crate::gpu::on_cpu(|| {
            let dir = crate::testdir::TestDir::new("sd-adapter-sessions");
            tiny::write_pipeline(dir.path())?;
            let file = dir.join("ink.safetensors");
            tiny::write_lora(&file)?;
            let mut p = AdapterPipeline::load(dir.path(), &[], 1, &mut |_| {})?;
            let mut blend = Blend::build(&p.sources, vec![LoraSpec::new(&file, 1.)], &mut |_| {}, |_| Ok(()))?;
            for keep in [false, true] {
                {
                    let active = Active::new(&mut p.pipe, &mut blend, keep);
                    *active.pipe.unet.gpu.get_mut().unwrap() = Some(Box::new(Scratch));
                    *active.pipe.text.gpu.get_mut().unwrap() = Some(Box::new(Scratch));
                }
                assert_eq!(p.pipe.unet.gpu.get_mut().unwrap().is_some(), keep);
                assert_eq!(p.pipe.text.gpu.get_mut().unwrap().is_some(), keep);
                let active = Active::new(&mut p.pipe, &mut blend, keep);
                assert!(active.pipe.unet.gpu.get_mut().unwrap().take().is_some());
                assert!(active.pipe.text.gpu.get_mut().unwrap().take().is_some());
            }
            Ok(())
        })
    }

    #[test]
    fn switches_share_layers_and_restore_the_base_on_failures() -> Result<()> {
        crate::gpu::on_cpu(|| {
            let dir = crate::testdir::path("sd-request-lora");
            tiny::write_pipeline(&dir)?;
            let file = dir.join("conv.safetensors");
            tiny::write_lora(&file)?;
            let mut p = AdapterPipeline::load(&dir, &[], 0, &mut |_| {})?;
            let unet = p
                .sources
                .iter()
                .find(|s| s.part == Part::Unet)
                .unwrap()
                .weights
                .shared
                .clone()
                .unwrap();
            let count = |key: &str| Arc::strong_count(&unet.conv.lock().unwrap()[key]);
            let base = p.base().encode_prompt("a cat");
            assert_eq!(count("conv_out.weight"), 2);
            for _ in 0..2 {
                let mut merged = 0;
                let error = p.with_loras(&[LoraSpec::new(&file, 1.)], &mut |_| merged += 1, |p| -> Result<()> {
                    assert_ne!(p.encode_prompt("a cat"), base);
                    assert_eq!(count("conv_out.weight"), 3);
                    assert_eq!(count("conv_in.weight"), 2);
                    anyhow::bail!("test cancellation")
                });
                assert_eq!(error.unwrap_err().to_string(), "test cancellation");
                assert_eq!(merged, 1);
                assert_eq!(count("conv_out.weight"), 2);
                assert_eq!(p.base().encode_prompt("a cat"), base);
            }
            for spec in [
                LoraSpec::new(&file, f32::NAN),
                LoraSpec::new(dir.join("absent"), 1.),
                LoraSpec::new(dir.join("text_encoder/model.safetensors"), 1.),
            ] {
                p.with_loras(&[spec], &mut |_| {}, |_| -> Result<()> { panic!("unexpected run") })
                    .unwrap_err();
            }
            let zero = p.with_loras(&[LoraSpec::new(file, -0.)], &mut |_| panic!("zero scale"), |p| {
                Ok(p.encode_prompt("a cat"))
            })?;
            assert_eq!(zero, base);
            Ok(())
        })
    }
}
