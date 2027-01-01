//! Only the server's model configuration can select ControlNet or LoRA weights.
//! A request carries condition pixels and, for Qwen, a scale and schedule.
use super::{ApiError, ApiResult, ImageInputs, ImageJob, RgbImage, input_image};
use serde_json::Value;

#[derive(Default)]
pub(super) struct Controls {
    pub images: Vec<crate::qwen_image::Control>,
    pub start: Option<f32>,
    pub end: Option<f32>,
    scaled: bool,
}

impl Controls {
    pub fn parse(images: Vec<RgbImage>, get: &dyn Fn(&str) -> Option<Value>) -> ApiResult<Self> {
        let field = |k| get(k).filter(|v| !v.is_null());
        if field("controlnet").is_some() {
            return Err(ApiError::bad("controlnet is a model setting. Select a configured model.").param("controlnet"));
        }
        let fraction = |key: &'static str| -> ApiResult<Option<f32>> {
            let Some(v) = field(key) else { return Ok(None) };
            v.as_f64()
                .or_else(|| v.as_str()?.parse().ok())
                .filter(|n| (0.0..=1.).contains(n))
                .map(|v| Some(v as f32))
                .ok_or_else(|| ApiError::bad(format!("{key} must be in [0,1]")).param(key))
        };
        let start = fraction("control_start")?;
        let end = fraction("control_end")?;
        if start.unwrap_or(0.) >= end.unwrap_or(1.) {
            return Err(ApiError::bad("control_start must precede control_end").param("control_start"));
        }
        let scale = field("control_scale");
        if images.is_empty() && (start.is_some() || end.is_some() || scale.is_some()) {
            return Err(ApiError::bad("control settings require control_image").param("control_image"));
        }
        let mut request = crate::qwen_image::Request::default();
        if let Some(v) = &scale {
            let bad = || ApiError::bad("control_scale takes one nonnegative number or one per control_image").param("control_scale");
            if !v.is_number() && !v.is_string() && !v.as_array().is_some_and(|a| a.iter().all(Value::is_number)) {
                return Err(bad());
            }
            request.control_scale = super::setting(v)
                .split(',')
                .map(|v| v.trim().parse::<f32>().ok().filter(|s| s.is_finite() && *s >= 0.).ok_or_else(bad))
                .collect::<ApiResult<_>>()?;
        }
        let images =
            crate::qwen_image::Pipeline::controls(&request, images).map_err(|e| ApiError::bad(e.to_string()).param("control_scale"))?;
        Ok(Self {
            images,
            start,
            end,
            scaled: scale.is_some(),
        })
    }

    pub fn json(body: &Value, inputs: &ImageInputs) -> ApiResult<Self> {
        let controls = match &body["control_image"] {
            Value::Null => &[][..],
            Value::Array(v) if v.is_empty() => return Err(ApiError::bad("control_image must not be empty").param("control_image")),
            Value::Array(v) => v.as_slice(),
            v => std::slice::from_ref(v),
        };
        let images = controls
            .iter()
            .map(|v| input_image(v, "control_image", inputs))
            .collect::<ApiResult<_>>()?;
        Self::parse(images, &|k| body.get(k).cloned())
    }
}

impl ImageJob {
    pub(super) fn validate_pipeline(&self, model: &super::ImageModel) -> ApiResult<()> {
        use super::ImageModel;
        if let ImageModel::Flux(pipe) = model {
            let control = pipe.transformer.cfg.in_channels == 8 * pipe.vae.latent_channels;
            if control {
                return self.check_controls(true);
            }
            if self.images.len() > 1 && (self.mask.is_some() || self.strength.is_some()) {
                return Err(ApiError::bad("FLUX image-to-image takes one starting image").param("image"));
            }
        }
        if self.control.images.is_empty() {
            return Ok(());
        }
        if matches!(model,ImageModel::QwenImage(p) if p.kind == crate::qwen_image::Kind::TextToImage) {
            return self.check_controls(false);
        }
        Err(ApiError::bad("this pipeline does not support control_image").param("control_image"))
    }
    pub(super) fn check_controls(&self, flux: bool) -> ApiResult<()> {
        let c = &self.control;
        if flux {
            if c.images.len() != 1 {
                return Err(ApiError::bad("FLUX Canny or Depth requires one control_image").param("control_image"));
            }
            if c.scaled || c.start.is_some() || c.end.is_some() {
                return Err(ApiError::bad(
                    "control_scale, control_start and control_end are Qwen ControlNet settings",
                ));
            }
            if self.images.len() > 1 || (self.mask.is_some() && self.images.is_empty()) {
                return Err(
                    ApiError::bad("FLUX control accepts one optional starting image. A mask requires a starting image.").param("image"),
                );
            }
        } else if !c.images.is_empty() && (!self.images.is_empty() || self.strength.is_some()) {
            return Err(ApiError::bad("Qwen ControlNet takes control_image and an optional mask. Omit image and strength.").param("image"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn settings_follow_each_control_and_reject_server_paths() {
        let image = RgbImage {
            width: 16,
            height: 16,
            data: vec![0; 16 * 16 * 3],
        };
        let parse = |v: Value| Controls::parse(vec![image.clone(), image.clone()], &|k| v.get(k).cloned());
        for scale in [json!([0.5, 0.7]), json!("0.5,0.7")] {
            let c = parse(json!({"control_scale":scale,"control_start":"0.2","control_end":0.8})).unwrap();
            assert_eq!(c.images[0].scale, 0.5);
            assert_eq!(c.images[1].scale, 0.7);
            assert_eq!(c.start, Some(0.2));
            assert_eq!(c.end, Some(0.8));
        }
        assert_eq!(parse(json!({"control_scale":0.25})).unwrap().images[1].scale, 0.25);
        for bad in [
            json!({"controlnet":"local"}),
            json!({"control_scale":[1,2,3]}),
            json!({"control_scale":"NaN"}),
            json!({"control_start":0.5,"control_end":0.4}),
            json!({"control_end":2}),
        ] {
            assert!(parse(bad).is_err());
        }
        assert!(Controls::json(&json!({"control_scale":1}), &ImageInputs::default()).is_err());
        assert!(Controls::json(&json!({"control_image":"file:///tmp/test"}), &ImageInputs::default()).is_err());
    }
}
