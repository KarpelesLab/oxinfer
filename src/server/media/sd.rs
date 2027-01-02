//! Resolve SD's model-dependent request settings once for both generation and
//! replay metadata. Only the loaded pipeline knows the UNet's edit mode.
use super::{ApiError, ApiResult, ImageJob, ImageModel, Value, json};
use crate::sd::{self, EditKind, compel::PromptSyntax, sched::Sampler};

pub(in crate::server) const SIZE_KEYS: &[&str] = &[
    "original_size",
    "crops_coords_top_left",
    "target_size",
    "negative_original_size",
    "negative_crops_coords_top_left",
    "negative_target_size",
];

/// HTTP JSON arrays, or their serialized / comma-separated form in
/// multipart fields. Treat pixel counts as integers, including offsets.
fn pair(key: &'static str, v: &Value) -> ApiResult<(usize, usize)> {
    let offset = key.ends_with("top_left");
    let invalid = || {
        ApiError::bad(if offset {
            "expected [top,left] with two nonnegative integers"
        } else {
            "expected [height,width] with two positive integers"
        })
        .param(key)
    };
    let parsed = match v.as_str().map(str::trim) {
        Some(s) if s.starts_with('[') => serde_json::from_str(s).map_err(|_| invalid())?,
        Some(s) => {
            let (a, b) = s.split_once(',').ok_or_else(invalid)?;
            (a.trim().parse().map_err(|_| invalid())?, b.trim().parse().map_err(|_| invalid())?)
        }
        None => serde::Deserialize::deserialize(v).map_err(|_| invalid())?,
    };
    if !offset && (parsed.0 == 0 || parsed.1 == 0) {
        return Err(invalid());
    }
    Ok(parsed)
}

pub(super) fn hires_error(e: anyhow::Error) -> ApiError {
    let message = e.to_string();
    let key = ["hires_scale", "hires_steps", "hires_strength"]
        .into_iter()
        .find(|k| message.starts_with(k))
        .unwrap_or("hires_fix");
    ApiError::bad(message).param(key)
}

pub(super) struct Settings {
    pub params: sd::Params,
    pub strength: Option<f32>,
    pub image_guidance: Option<f32>,
    clip_skip_supported: bool,
    final_size: Option<(usize, usize)>,
    sizes: Option<(sd::xl::SizeCond, sd::xl::SizeCond)>,
}

impl Settings {
    pub fn resolve(job: &ImageJob, model: &ImageModel, seed: u64) -> ApiResult<Option<Self>> {
        let field = |key: &str| job.extra.iter().find(|(k, _)| k == key).map(|(_, v)| v);
        if let Some(&key) = SIZE_KEYS.iter().find(|key| field(key).is_some())
            && !matches!(model, ImageModel::Sd(sd) if sd.base().is_xl())
        {
            return Err(ApiError::bad("size conditioning requires Stable Diffusion XL").param(key));
        }
        let prompt_syntax = match field("prompt_syntax") {
            None => PromptSyntax::Plain,
            Some(v) => v
                .as_str()
                .and_then(PromptSyntax::parse)
                .ok_or_else(|| ApiError::bad(format!("prompt_syntax must be {}", PromptSyntax::NAMES)).param("prompt_syntax"))?,
        };
        let ImageModel::Sd(sd) = model else {
            if job.hires_fix.is_some() {
                return Err(ApiError::bad("hires_fix requires SD 1.x text-to-image").param("hires_fix"));
            }
            if job.clip_skip.is_some() {
                return Err(ApiError::bad("clip_skip requires SD 1.x").param("clip_skip"));
            }
            if prompt_syntax.is_compel() {
                return Err(ApiError::bad("compel prompts require Stable Diffusion 1.x, 2.x or XL").param("prompt_syntax"));
            }
            return Ok(None);
        };
        let pipe = sd.base();
        let clip_skip = job.clip_skip.unwrap_or(1);
        if job.clip_skip.is_some() && !(1..=pipe.clip_skip_max().unwrap_or(0)).contains(&clip_skip) {
            return Err(ApiError::bad(match pipe.clip_skip_max() {
                Some(max) => format!("clip_skip must be within 1..={max}"),
                None => "clip_skip requires SD 1.x".to_owned(),
            })
            .param("clip_skip"));
        }
        if job.hires_fix.is_some() && (!job.images.is_empty() || !pipe.hires_supported()) {
            return Err(ApiError::bad("hires_fix requires SD 1.x text-to-image without a starting image").param("hires_fix"));
        }
        let sampler = match field("sampler") {
            None => pipe.default_sampler(),
            Some(v) => v
                .as_str()
                .and_then(Sampler::parse)
                .ok_or_else(|| ApiError::bad(format!("sampler must be {}", Sampler::NAMES)).param("sampler"))?,
        };
        let kind = match job.images.len() {
            0 if pipe.needs_image() || job.mask.is_some() => return Err(ApiError::bad("this edit requires an input image").param("image")),
            0 => None,
            1 => Some(
                pipe.edit_kind(job.mask.is_some())
                    .map_err(|e| ApiError::bad(e.to_string()).param("mask"))?,
            ),
            _ => return Err(ApiError::bad("Stable Diffusion takes a single starting image").param("image")),
        };
        let strength = match kind {
            Some(EditKind::Img2Img) => Some(job.strength.unwrap_or(sd::DEFAULT_STRENGTH)),
            Some(EditKind::Inpaint | EditKind::InpaintBlend) => Some(job.strength.unwrap_or(1.0)),
            _ => None,
        };
        let image_guidance = match (kind, field("image_guidance")) {
            (Some(EditKind::Instruct), None) => Some(sd::DEFAULT_IMAGE_GUIDANCE),
            (Some(EditKind::Instruct), Some(v)) => {
                let g = v.as_f64().map(|g| g as f32).or_else(|| v.as_str()?.trim().parse().ok());
                Some(
                    g.filter(|g| g.is_finite() && *g >= 0.)
                        .ok_or_else(|| ApiError::bad("image_guidance must be a finite nonnegative number").param("image_guidance"))?,
                )
            }
            (_, Some(_)) => return Err(ApiError::bad("image_guidance requires an InstructPix2Pix edit").param("image_guidance")),
            _ => None,
        };
        let (steps, guidance) = pipe.sampling_defaults(sampler, kind, strength.unwrap_or(1.));
        let guidance = job.guidance.unwrap_or(guidance);
        if !guidance.is_finite() {
            return Err(ApiError::bad("guidance must be finite").param("guidance"));
        }
        let steps = job.steps.unwrap_or(steps);
        if sampler == Sampler::Lcm && steps > pipe.schedule.lcm_steps() {
            return Err(ApiError::bad(format!("LCM accepts at most {} steps", pipe.schedule.lcm_steps())).param("steps"));
        }
        if steps == 0 {
            return Err(ApiError::bad("Stable Diffusion needs at least one step").param("steps"));
        }
        if let Some(s) = strength
            && (!(s > 0. && s <= 1.) || steps as f64 * s as f64 + 1e-4 < 1.)
        {
            return Err(ApiError::bad("strength must be in (0, 1] and leave at least one denoising step").param("strength"));
        }
        let (width, height) = job.size.unwrap_or_else(|| match job.images.first() {
            Some(image) => pipe.edit_size(image.width, image.height),
            None => (pipe.default_size(), pipe.default_size()),
        });
        let multiple = pipe.size_multiple();
        if [width, height]
            .into_iter()
            .any(|v| !(64..=4096).contains(&v) || !v.is_multiple_of(multiple))
        {
            return Err(ApiError::bad(format!("size must be 64..4096 and a multiple of {multiple} for this model")).param("size"));
        }
        let size = |key: &'static str| field(key).map(|value| pair(key, value)).transpose();
        let params = sd::Params {
            clip_skip,
            hires_fix: job.hires_fix,
            prompt: job.prompt.clone(),
            negative: job.negative.clone().unwrap_or_default(),
            steps,
            guidance,
            seed,
            width,
            height,
            sampler,
            prompt_syntax,
            original_size: size("original_size")?,
            crops_coords_top_left: size("crops_coords_top_left")?,
            target_size: size("target_size")?,
            negative_original_size: size("negative_original_size")?,
            negative_crops_coords_top_left: size("negative_crops_coords_top_left")?,
            negative_target_size: size("negative_target_size")?,
        };
        let sizes = pipe
            .size_conditions(&params, width, height)
            .map_err(|e| ApiError::bad(e.to_string()))?;
        Ok(Some(Self {
            clip_skip_supported: pipe.clip_skip_max().is_some(),
            final_size: pipe.hires_size(&params).map_err(hires_error)?,
            params,
            sizes,
            strength,
            image_guidance,
        }))
    }

    pub fn annotate(&self, item: &mut Value) {
        item["sampler"] = json!(self.params.sampler.name());
        item["prompt_syntax"] = json!(self.params.prompt_syntax.name());
        item["guidance"] = json!(self.params.guidance);
        item["requested_steps"] = json!(self.params.steps);
        if self.clip_skip_supported {
            item["clip_skip"] = json!(self.params.clip_skip);
        }
        if let (Some(h), Some((w, height))) = (self.params.hires_fix, self.final_size) {
            item["hires_fix"] = json!(true);
            item["hires_scale"] = json!(h.scale);
            item["hires_strength"] = json!(h.strength);
            item["hires_steps"] = json!(h.steps);
            item["hires_denoise_steps"] = json!(h.denoise_steps());
            item["base_width"] = json!(self.params.width);
            item["base_height"] = json!(self.params.height);
            item["width"] = json!(w);
            item["height"] = json!(height);
        }
        if let Some((positive, negative)) = self.sizes {
            item["original_size"] = json!(positive.original);
            item["crops_coords_top_left"] = json!(positive.crop);
            item["target_size"] = json!(positive.target);
            if self.params.guidance > 1. {
                item["negative_original_size"] = json!(negative.original);
                item["negative_crops_coords_top_left"] = json!(negative.crop);
                item["negative_target_size"] = json!(negative.target);
            }
        }
        if let Some(v) = self.strength {
            item["strength"] = json!(v);
        }
        if let Some(v) = self.image_guidance {
            item["image_guidance"] = json!(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{Api, ApiRequest, ServerOptions};

    #[test]
    fn sdxl_reports_effective_hints_for_generation_and_streams() -> anyhow::Result<()> {
        let dir = crate::testdir::TestDir::new("server-sdxl-size");
        sd::tiny::write_xl_pipeline(&dir)?;
        let api = Api::new(ServerOptions::from_pairs(&format!(
            "keys_dir=none;log=0;update_check=0;threads=2;model=paint={},device=cpu",
            dir.display()
        ))?)?;
        let call = |v: &Value| {
            api.handle(&ApiRequest::post_json("/v1/images/generations", &v.to_string()))
                .collect()
        };
        let base = json!({"model":"paint","size":"128x64","seed":9,"steps":2,"prompt":"forest","guidance":5});
        let normal: Value = serde_json::from_slice(&call(&base).body)?;
        let image = &normal["data"][0];
        assert_eq!(image["original_size"], json!([64, 128]));
        assert_eq!(image["crops_coords_top_left"], json!([0, 0]));
        for (key, value) in [
            ("hires_fix", json!(true)),
            ("clip_skip", json!(2)),
            ("original_size", json!([0, 320])),
            ("target_size", json!([1, 2, 3])),
            ("negative_original_size", json!([4.5, 7])),
            ("negative_target_size", json!("512x512")),
            ("crops_coords_top_left", json!([-1, 0])),
            ("negative_crops_coords_top_left", json!(false)),
        ] {
            let mut args = base.clone();
            args[key] = value;
            let res = call(&args);
            assert_eq!(res.status, 400);
            assert_eq!(serde_json::from_slice::<Value>(&res.body)?["error"]["param"], key);
        }
        let mut args = base.clone();
        args["original_size"] = json!([768, 1152]);
        args["crops_coords_top_left"] = json!([4, 27]);
        args["negative_target_size"] = json!([512, 640]);
        args["stream"] = json!(true);
        let res = call(&args);
        let completed = std::str::from_utf8(&res.body)?
            .lines()
            .filter_map(|s| s.strip_prefix("data: "))
            .map(|s| serde_json::from_str::<Value>(s).unwrap())
            .find(|v| v["type"] == "image_generation.completed")
            .unwrap();
        assert_eq!(completed["size"], "128x64");
        assert_eq!(completed["target_size"], json!([64, 128]));
        assert_eq!(completed["negative_crops_coords_top_left"], args["crops_coords_top_left"]);
        assert_eq!(completed["negative_original_size"], args["original_size"]);
        assert_eq!(completed["negative_target_size"], args["negative_target_size"]);
        assert!(completed["b64_json"] != image["b64_json"]);
        let mut replay = base.clone();
        for &key in SIZE_KEYS {
            replay[key] = completed[key].clone();
        }
        let repeated: Value = serde_json::from_slice(&call(&replay).body)?;
        assert!(repeated["data"][0]["b64_json"] == completed["b64_json"]);
        replay["guidance"] = json!(1);
        let unguided: Value = serde_json::from_slice(&call(&replay).body)?;
        assert!(unguided["data"][0].get("negative_target_size").is_none());
        Ok(())
    }

    #[test]
    fn sampler_changes_the_image_and_canonical_settings_survive_streaming() -> anyhow::Result<()> {
        let dir = crate::testdir::TestDir::new("server-sd-samplers");
        let base = dir.join("sd");
        let instruct = dir.join("instruct");
        sd::tiny::write_pipeline(&base)?;
        sd::tiny::write_pipeline(&instruct)?;
        sd::tiny::write_unet_with(&instruct.join("unet"), sd::tiny::CROSS, None, 8)?;
        let api = Api::new(ServerOptions::from_pairs(&format!(
            "keys_dir=none;log=0;update_check=0;model=paint={},device=cpu;model=edit={},device=cpu",
            base.display(),
            instruct.display()
        ))?)?;
        let call = |v: &Value| {
            let path = if v["image"].is_null() {
                "/v1/images/generations"
            } else {
                "/v1/images/edits"
            };
            let r = api.handle(&ApiRequest::post_json(path, &v.to_string())).collect();
            let item = if v["stream"] == true {
                String::from_utf8_lossy(&r.body)
                    .lines()
                    .filter_map(|s| s.strip_prefix("data: "))
                    .filter_map(|s| serde_json::from_str::<Value>(s).ok())
                    .find(|e| e.get("b64_json").is_some() || e.get("error").is_some())
                    .unwrap()
            } else {
                let body: Value = serde_json::from_slice(&r.body).unwrap();
                if r.status == 200 { body["data"][0].clone() } else { body }
            };
            (r.status, item)
        };
        let mut v = json!({"model":"paint","size":"64x64","prompt":"a lake","steps":3,"seed":13});
        let default = call(&v).1;
        assert_eq!(default["sampler"], "euler_a", "{default}");
        assert_eq!(default["prompt_syntax"], "plain");
        assert_eq!(default["guidance"], 7.5);
        for (key, value) in [
            ("image_guidance", json!(1.5)),
            ("hires_fix", json!(1)),
            ("hires_scale", json!("nan")),
            ("hires_scale", json!(1.0001)),
            ("hires_scale", json!(5)),
            ("hires_strength", json!(0)),
            ("hires_strength", json!(0.001)),
            ("hires_strength", json!(1.1)),
            ("hires_steps", json!(0)),
            ("hires_steps", json!(201)),
            ("clip_skip", json!(0)),
            ("clip_skip", json!(2)),
            ("sampler", json!("unknown")),
            ("sampler", json!(["euler"])),
            ("prompt_syntax", json!("invalid")),
            ("target_size", json!([512, 512])),
            ("guidance", json!("NaN")),
            ("steps", json!(0)),
        ] {
            let mut bad = v.clone();
            bad[key] = value;
            let (status, item) = call(&bad);
            assert_eq!(status, 400, "{item}");
            assert_eq!(item["error"]["param"], key, "{item}");
        }
        let mut refine = v.clone();
        refine["hires_fix"] = json!(false);
        refine["hires_strength"] = json!(0.75);
        assert_eq!(call(&refine).1["error"]["param"], "hires_fix");
        refine["hires_fix"] = json!(true);
        refine["hires_steps"] = json!(4);
        refine["stream"] = json!(true);
        refine["sampler"] = json!("DPMS");
        let final_item = call(&refine).1;
        assert_eq!(final_item["size"], "96x96");
        assert_eq!(final_item["sampler"], "dpmpp_2m");
        assert_eq!(final_item["requested_steps"], 3);
        assert_eq!(final_item["steps"], 6);
        assert_eq!(final_item["hires_scale"], 1.5);
        assert_eq!(final_item["hires_denoise_steps"], 3);
        assert_eq!(final_item["hires_fix"], true);
        assert_eq!(final_item["clip_skip"], 1);
        refine["stream"] = json!(false);
        refine["image"] = default["b64_json"].clone();
        assert_eq!(call(&refine).1["error"]["param"], "hires_fix");
        let mut lcm = v.clone();
        lcm["sampler"] = json!("lcm");
        lcm["steps"] = Value::Null;
        let lcm_item = call(&lcm).1;
        assert_eq!(lcm_item["steps"], 4);
        assert_eq!(lcm_item["guidance"], 1.0);
        assert_eq!(lcm_item["sampler"], "lcm");
        lcm["steps"] = json!(51);
        assert_eq!(call(&lcm).1["error"]["param"], "steps");
        v["stream"] = json!(true);
        v["sampler"] = json!("euler_ancestral");
        let alias = call(&v).1;
        assert_eq!(alias["sampler"], "euler_a");
        assert_eq!(alias["b64_json"], default["b64_json"]);
        v["sampler"] = json!("euler");
        let euler = call(&v).1;
        assert_eq!(euler["sampler"], "euler");
        assert_ne!(euler["b64_json"], default["b64_json"]);
        v["image"] = default["b64_json"].clone();
        v["model"] = json!("edit");
        let original = call(&v).1;
        assert_eq!(original["image_guidance"], 1.5, "{original}");
        assert!(original.get("strength").is_none());
        v["image_guidance"] = json!("2.5");
        let changed = call(&v).1;
        assert_eq!(changed["image_guidance"], 2.5);
        assert_ne!(changed["b64_json"], original["b64_json"]);
        v["image_guidance"] = json!("NaN");
        let bad = call(&v).1;
        assert_eq!(bad["error"]["param"], "image_guidance");
        assert_eq!(bad["error"]["type"], "invalid_request_error");
        Ok(())
    }
}
