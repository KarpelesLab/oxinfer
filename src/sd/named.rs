//! Shared Stable Diffusion load options and per-call adapter selections. Model
//! owners choose paths. Generation and edit calls can only refer to registered IDs.
use super::Pipeline;
use super::adapters::AdapterPipeline;
use super::lora::LoraSpec;
use anyhow::{Context, Result, bail, ensure};
use std::path::{Path, PathBuf};

pub(crate) fn valid_lora_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id.as_bytes()[0].is_ascii_alphanumeric()
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

fn capacity(s: &str) -> Result<usize> {
    s.parse::<usize>()
        .ok()
        .filter(|&v| v <= 16)
        .context("lora_cache must be a number of blends from 0 to 16")
}

fn clip_cache_capacity(s: &str) -> Result<usize> {
    s.parse::<usize>()
        .ok()
        .filter(|&v| v <= 16)
        .context("clip_cache must be a number of entries from 0 to 16")
}

fn cache_bytes(s: &str) -> Result<u64> {
    s.parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(1 << 20))
        .context("lora_cache_mb must be a nonnegative whole number of MiB")
}

/// Collect registrations before resolving warm stacks so options can occur in
/// any order (including in a JSON object). Compare the actual f32 cache keys.
pub(crate) fn check_registrations<'a>(opts: impl IntoIterator<Item = (&'a str, &'a str)>) -> Result<Vec<Vec<LoraSpec>>> {
    let mut files = std::collections::HashMap::new();
    let mut warm = Vec::new();
    let mut cache = 1;
    let mut limit = u64::MAX;
    for (key, file) in opts {
        if let Some(id) = key.strip_prefix("lora.") {
            ensure!(
                valid_lora_id(id),
                "lora.ID needs 1 to 64 letters, digits, dots, underscores or dashes, starting with a letter or digit"
            );
            ensure!(!file.trim().is_empty(), "lora.{id} needs a local file");
            ensure!(files.insert(id, file).is_none(), "duplicate LoRA ID {id}");
        } else if key == "lora_warm" {
            for stack in file.split('|') {
                ensure!(warm.len() < 16, "lora_warm accepts at most 16 blends");
                warm.push(stack);
            }
        } else if key == "lora_cache" {
            cache = capacity(file)?;
        } else if key == "clip_cache" {
            clip_cache_capacity(file)?;
        } else if key == "lora_cache_mb" {
            limit = cache_bytes(file)?;
        }
    }
    ensure!(
        warm.len() <= cache && (warm.is_empty() || limit > 0),
        "lora_warm blends must fit lora_cache and lora_cache_mb"
    );
    let mut result: Vec<Vec<LoraSpec>> = Vec::new();
    for stack in warm {
        let mut list = Vec::new();
        for item in stack.split('+') {
            ensure!(list.len() < 8, "lora_warm accepts at most eight adapters per blend");
            let (id, scale) = item.split_once(':').unwrap_or((item, "1"));
            let scale = scale.parse::<f64>().context("lora_warm expects ID[:SCALE]+ID[:SCALE]")?;
            ensure!(scale as f32 != 0., "lora_warm requires nonzero strengths");
            list.push(Selection { id: id.to_string(), scale });
        }
        validate(&list)?;
        let mut specs = Vec::new();
        for s in list {
            let path = files
                .get(s.id.as_str())
                .with_context(|| format!("lora_warm needs a registration for {}", s.id))?;
            specs.push(LoraSpec::new(*path, s.scale as f32));
        }
        ensure!(!result.contains(&specs), "duplicate lora_warm blend");
        result.push(specs);
    }
    Ok(result)
}

#[derive(serde::Deserialize, serde::Serialize, Debug)]
#[serde(deny_unknown_fields)]
pub(crate) struct Selection {
    pub(crate) id: String,
    #[serde(default = "unit")]
    scale: f64,
}

fn unit() -> f64 {
    1.
}

pub(crate) fn validate(list: &[Selection]) -> Result<()> {
    ensure!(list.len() <= 8, "loras must be an array of up to eight adapters");
    for (i, s) in list.iter().enumerate() {
        ensure!(valid_lora_id(&s.id), "use a registered LoRA id from the model's lora_ids");
        ensure!((-4.0..=4.0).contains(&s.scale), "LoRA scale must be between -4 and 4");
        ensure!(!list[..i].iter().any(|other| s.id == other.id), "duplicate LoRA id {}", s.id);
    }
    Ok(())
}

/// Identify warm failures independently of the nested adapter file paths.
#[cfg(any(feature = "capi", all(feature = "server", not(target_arch = "wasm32"))))]
#[derive(Debug)]
pub(crate) struct WarmError(usize);

#[cfg(any(feature = "capi", all(feature = "server", not(target_arch = "wasm32"))))]
impl std::fmt::Display for WarmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "could not prepare lora_warm blend {}. Check the registered adapters and lora_cache_mb",
            self.0
        )
    }
}

pub(crate) enum SdModel {
    Fixed(Box<Pipeline>),
    Selectable {
        pipe: Box<AdapterPipeline>,
        files: Vec<(String, PathBuf)>,
    },
}

impl SdModel {
    #[cfg(any(feature = "capi", all(feature = "server", not(target_arch = "wasm32"))))]
    pub(crate) fn load(
        src: &str,
        opts: &[(&str, &str)],
        cache_dir: Option<&Path>,
        resolve_fixed: impl Fn(&Path) -> Result<PathBuf>,
        mut reserve: impl FnMut(u64) -> Result<()>,
    ) -> Result<Self> {
        let warm = check_registrations(opts.iter().copied())?;
        let (mut device, mut fixed, mut gpu_pass) = (crate::platform::DevicePref::Auto, Vec::new(), None);
        let mut files = Vec::new();
        let mut cache = 1;
        let mut limit = u64::MAX;
        let mut clip_cache = None;
        for &(key, value) in opts {
            match key {
                "device" => {
                    device = crate::platform::DevicePref::parse(value).with_context(|| format!("device: unknown device {value:?}"))?
                }
                "lora" => fixed.push(LoraSpec::parse(value)?),
                "lora_cache" => cache = capacity(value)?,
                "lora_warm" => {}
                "clip_cache" => clip_cache = Some(clip_cache_capacity(value)?),
                "lora_cache_mb" => limit = cache_bytes(value)?,
                "gpu_pass" => gpu_pass = Some(crate::sd::parse_flag("gpu_pass", value)?),
                k => {
                    if let Some(id) = k.strip_prefix("lora.") {
                        files.push((id.to_owned(), PathBuf::from(value)));
                    } else {
                        bail!(
                            "unknown Stable Diffusion option {k:?} (device, lora, lora.ID, lora_warm, lora_cache, lora_cache_mb, clip_cache, gpu_pass)"
                        );
                    }
                }
            }
        }
        for l in &mut fixed {
            l.path = resolve_fixed(&l.path)?;
        }
        let dir = crate::engine::resolve_model(src, cache_dir)?;
        crate::gpu::ensure(device)?;
        let mut m = Self::from_files(&dir, &fixed, files, cache, &mut |_| {})?;
        if let Self::Selectable { pipe, .. } = &mut m {
            pipe.set_cache_weight_limit(limit);
            for (i, specs) in warm.iter().enumerate() {
                pipe.warm(specs, &mut |_| {}, &mut reserve).context(WarmError(i + 1))?;
            }
        }
        if let Some(entries) = clip_cache {
            match &mut m {
                Self::Fixed(p) => p.set_clip_cache(entries),
                Self::Selectable { pipe, .. } => pipe.set_clip_cache(entries),
            }
        }
        if let Some(on) = gpu_pass {
            m.base().set_gpu_pass(on);
        }
        Ok(m)
    }

    /// Load from resolved paths after checking the registrations and selecting a device.
    pub(crate) fn from_files(
        dir: &Path,
        fixed: &[LoraSpec],
        files: Vec<(String, PathBuf)>,
        cache: usize,
        report: &mut dyn FnMut(&str),
    ) -> Result<Self> {
        Ok(if files.is_empty() {
            Self::Fixed(Box::new(Pipeline::load_with_loras(dir, fixed, report)?))
        } else {
            Self::Selectable {
                pipe: Box::new(AdapterPipeline::load(dir, fixed, cache, report)?),
                files,
            }
        })
    }

    pub(crate) fn base(&self) -> &Pipeline {
        match self {
            Self::Fixed(p) => p,
            Self::Selectable { pipe, .. } => pipe.configured(),
        }
    }

    /// Keep merge failures separate from inference failures so the server can
    /// redact local path information without losing image-parameter diagnostics.
    pub(crate) fn with_selection<T>(&mut self, selected: &[Selection], f: impl FnOnce(&Pipeline) -> T) -> Result<T> {
        let Self::Selectable { pipe, files } = self else {
            if selected.is_empty() {
                return Ok(f(self.base()));
            }
            bail!("this model has no registered LoRAs")
        };
        let mut specs = Vec::with_capacity(selected.len());
        for s in selected {
            let (_, path) = files
                .iter()
                .find(|(id, _)| *id == s.id)
                .with_context(|| format!("unregistered LoRA id {}", s.id))?;
            specs.push(LoraSpec::new(path, s.scale as f32));
        }
        pipe.with_loras(&specs, &mut |_| {}, |p| Ok(f(p)))
    }
}

#[cfg(all(test, feature = "capi"))]
mod tests {
    use crate::capi::*;
    use std::ffi::{CString, c_int, c_void};
    use std::ptr::{null, null_mut};

    #[derive(Default)]
    struct Output(Vec<(c_int, c_int, c_int, Vec<u8>)>);

    unsafe extern "C" fn collect(user: *mut c_void, index: c_int, w: c_int, h: c_int, rgb: *const u8, len: usize) {
        let out = unsafe { &mut *user.cast::<Output>() };
        out.0.push((index, w, h, unsafe { std::slice::from_raw_parts(rgb, len) }.to_vec()));
    }

    unsafe extern "C" fn stop(_: *mut c_void, _: c_int, _: c_int) -> c_int {
        1
    }

    #[test]
    fn c_api_sdxl_size_hints() -> anyhow::Result<()> {
        let dir = crate::testdir::TestDir::new("c-sdxl-size");
        crate::sd::tiny::write_xl_pipeline(&dir)?;
        let model = CString::new(dir.to_str().unwrap())?;
        let s = unsafe { oxi_sd_load(model.as_ptr(), c"device=cpu".as_ptr(), None, null_mut()) };
        assert!(!s.is_null());
        let run = |extra: &str| {
            let options = CString::new(format!(r#"{{"steps":2,"width":64,"height":64,"guidance":5{extra}}}"#)).unwrap();
            let mut out = Output::default();
            let n = unsafe {
                oxi_sd_generate(
                    s,
                    c"forest".as_ptr(),
                    options.as_ptr(),
                    Some(collect),
                    None,
                    std::ptr::from_mut(&mut out).cast(),
                )
            };
            (n, out.0)
        };
        let (n, base) = run("");
        assert_eq!(n, 1);
        let (n, custom) = run(r#","original_size":[1080,1440],"negative_target_size":[320,640],"crops_coords_top_left":[4,7]"#);
        assert_eq!(n, 1);
        assert!(base != custom);
        assert!(run("").1 == base);
        for bad in [
            r#","original_size":[3,0]"#,
            r#","negative_target_size":[1,2,3]"#,
            r#","crops_coords_top_left":[-1,0]"#,
        ] {
            assert_eq!(run(bad).0, -1);
        }
        unsafe {
            oxi_sd_free(s);
        }
        Ok(())
    }

    #[test]
    fn c_api_adapters_batch_edit_and_cancel() -> anyhow::Result<()> {
        let dir = crate::testdir::TestDir::new("c-sd-loras");
        let base = dir.join("model");
        crate::sd::tiny::write_pipeline(&base)?;
        let lora = dir.join("ink.safetensors");
        crate::sd::tiny::write_lora(&lora)?;
        let model = CString::new(base.to_str().unwrap())?;
        let load = |opts: String| unsafe { oxi_sd_load(model.as_ptr(), CString::new(opts).unwrap().as_ptr(), None, null_mut()) };
        assert!(load("device=cpu;lora.a=x;lora.a=y".into()).is_null());
        let fixed = load(format!("device=cpu;lora={}:0.75", lora.display()));
        let selectable = load(format!("device=cpu;lora_warm=ink:0.75;lora.ink={};lora_cache=1", lora.display()));
        assert!(!fixed.is_null() && !selectable.is_null());

        let run = |s, edit: bool, params: &str, step: OxiStepFn| {
            let options = CString::new(format!(r#"{{"steps":1,"strength":1,"width":64,"height":64,{params}}}"#)).unwrap();
            let prompt = c"green pines".as_ptr();
            let mut out = Output::default();
            let user = std::ptr::from_mut(&mut out).cast();
            let n = if edit {
                let pixels = vec![123; 64 * 64 * 3];
                unsafe {
                    oxi_sd_edit_rgb(
                        s,
                        prompt,
                        pixels.as_ptr(),
                        64,
                        64,
                        null(),
                        options.as_ptr(),
                        Some(collect),
                        step,
                        user,
                    )
                }
            } else {
                unsafe { oxi_sd_generate(s, prompt, options.as_ptr(), Some(collect), step, user) }
            };
            assert_eq!(out.0.len(), n.max(0) as usize);
            let mut images = Vec::new();
            for (idx, (i, w, h, pixels)) in out.0.into_iter().enumerate() {
                assert_eq!((i, w, h, pixels.len()), (idx as c_int, 64, 64, 64 * 64 * 3));
                images.push(pixels);
            }
            (n, images)
        };
        let selected = r#""n":2,"loras":[{"id":"ink","scale":0.75}]"#;
        for edit in [false, true] {
            let plain = run(selectable, edit, r#""seed":42"#, None);
            let mut reference = run(fixed, edit, r#""seed":42"#, None).1;
            assert_ne!(plain.1, reference);
            reference.extend(run(fixed, edit, r#""seed":43"#, None).1);
            assert_eq!(run(selectable, edit, selected, None), (2, reference));
            assert_eq!(run(selectable, edit, selected, Some(stop)).0, -1);
            assert_eq!(run(selectable, edit, r#""seed":42"#, None), plain);
        }
        for bad in [
            r#""n":11"#,
            r#""n":0"#,
            r#""loras":[{"id":"bad"}]"#,
            r#""loras":[{"id":"ink","scale":5}]"#,
            r#""loras":[{"id":"/tmp/file"}]"#,
        ] {
            assert_eq!(run(selectable, false, bad, None).0, -1);
        }
        unsafe {
            oxi_sd_free(fixed);
            oxi_sd_free(selectable);
        }
        Ok(())
    }
}
