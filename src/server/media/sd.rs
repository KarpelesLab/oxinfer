//! Resolve SD's model-dependent request settings once for both generation and
//! replay metadata. Only the loaded pipeline knows the UNet's edit mode.
use super::{ApiError, ApiResult, ImageJob, ImageModel, Value, json};
use crate::sd::{self, EditKind, compel::PromptSyntax, sched::Sampler};

pub(super) struct Settings {
    pub params: sd::Params,
    pub strength: Option<f32>,
    pub image_guidance: Option<f32>,
}

impl Settings {
    pub fn resolve(job: &ImageJob, model: &ImageModel, seed: u64) -> ApiResult<Option<Self>> {
        let field = |key: &str| job.extra.iter().find(|(k, _)| k == key).map(|(_, v)| v);
        let prompt_syntax = match field("prompt_syntax") {
            None => PromptSyntax::Plain,
            Some(v) => v
                .as_str()
                .and_then(PromptSyntax::parse)
                .ok_or_else(|| ApiError::bad(format!("prompt_syntax must be {}", PromptSyntax::NAMES)).param("prompt_syntax"))?,
        };
        let ImageModel::Sd(sd) = model else {
            if prompt_syntax.is_compel() {
                return Err(ApiError::bad("compel prompts require Stable Diffusion 1.x, 2.x or XL").param("prompt_syntax"));
            }
            return Ok(None);
        };
        let pipe = sd.base();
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
        // A zero edit size delegates rounding to the pipeline's input-size rules.
        let side = if kind.is_some() { 0 } else { pipe.default_size() };
        let (width, height) = job.size.unwrap_or((side, side));
        Ok(Some(Self {
            params: sd::Params {
                prompt: job.prompt.clone(),
                negative: job.negative.clone().unwrap_or_default(),
                steps,
                guidance,
                seed,
                width,
                height,
                sampler,
                prompt_syntax,
            },
            strength,
            image_guidance,
        }))
    }

    pub fn annotate(&self, item: &mut Value) {
        item["sampler"] = json!(self.params.sampler.name());
        item["prompt_syntax"] = json!(self.params.prompt_syntax.name());
        item["guidance"] = json!(self.params.guidance);
        item["requested_steps"] = json!(self.params.steps);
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
            ("sampler", json!("unknown")),
            ("sampler", json!(["euler"])),
            ("prompt_syntax", json!("invalid")),
            ("guidance", json!("NaN")),
            ("steps", json!(0)),
        ] {
            let mut bad = v.clone();
            bad[key] = value;
            let (status, item) = call(&bad);
            assert_eq!(status, 400, "{item}");
            assert_eq!(item["error"]["param"], key, "{item}");
        }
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
