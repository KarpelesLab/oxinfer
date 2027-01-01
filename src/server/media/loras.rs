//! Stable Diffusion LoRAs. An operator registers files per model. Inference clients,
//! including other cluster members, can select only names from that registration.
use super::{Api, ApiError, ApiRequest, ApiResult, ImageJob, Part, Value, multipart};
use crate::sd::Pipeline;
use crate::sd::adapters::AdapterPipeline;
use crate::sd::lora::LoraSpec;
use crate::server::ModelSpec;
use anyhow::{Context, Result, bail, ensure};
use std::path::{Path, PathBuf};

pub(crate) fn valid_lora_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id.as_bytes()[0].is_ascii_alphanumeric()
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

pub(crate) fn lora_ids(spec: &ModelSpec) -> Vec<&str> {
    spec.options
        .iter()
        .filter_map(|(k, _)| k.strip_prefix("lora.").filter(|id| valid_lora_id(id)))
        .collect()
}

fn capacity(s: &str) -> Result<usize> {
    s.parse::<usize>()
        .ok()
        .filter(|&v| v <= 16)
        .context("lora_cache must be a number of blends from 0 to 16")
}

pub(crate) fn check_registrations(spec: &ModelSpec) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    for (key, file) in &spec.options {
        if let Some(id) = key.strip_prefix("lora.") {
            ensure!(
                valid_lora_id(id),
                "lora.ID needs 1 to 64 letters, digits, dots, underscores or dashes, starting with a letter or digit"
            );
            ensure!(!file.trim().is_empty(), "lora.{id} needs a local file");
            ensure!(seen.insert(id), "duplicate LoRA ID {id}");
        } else if key == "lora_cache" {
            capacity(file)?;
        }
    }
    Ok(())
}

#[derive(serde::Deserialize, serde::Serialize, Debug)]
#[serde(deny_unknown_fields)]
pub(super) struct Selection {
    id: String,
    #[serde(default = "unit")]
    scale: f64,
}

fn unit() -> f64 {
    1.
}

fn bad(s: impl Into<String>) -> ApiError {
    ApiError::bad(s.into()).param("loras")
}

pub(super) fn parse(field: Option<Value>) -> ApiResult<Vec<Selection>> {
    let Some(value) = field else { return Ok(vec![]) };
    if !value.as_array().is_some_and(|a| a.len() <= 8) {
        return Err(bad("loras must be an array of up to eight adapters"));
    }
    let list: Vec<Selection> = serde_json::from_value(value).map_err(|_| bad("each LoRA needs an id and an optional numeric scale"))?;
    for (i, s) in list.iter().enumerate() {
        if !valid_lora_id(&s.id) {
            return Err(bad("use a registered LoRA id from the model's lora_ids"));
        }
        if !(-4.0..=4.0).contains(&s.scale) {
            return Err(bad("LoRA scale must be between -4 and 4"));
        }
        if list[..i].iter().any(|other| s.id == other.id) {
            return Err(bad(format!("duplicate LoRA id {}", s.id)));
        }
    }
    Ok(list)
}

pub(super) fn form(parts: &[Part<'_>]) -> ApiResult<Option<Value>> {
    let mut values = parts.iter().filter(|p| p.name == "loras");
    let Some(part) = values.next() else { return Ok(None) };
    if values.next().is_some() || part.filename.is_some() {
        return Err(bad("use one loras text field with a JSON array of registered IDs and scales"));
    }
    serde_json::from_slice(&part.data)
        .map(Some)
        .map_err(|_| bad("loras must contain a JSON array"))
}

/// Route a request only to servers that advertise every requested adapter. Skip
/// base64 image fields while reading the JSON. Multipart file parts stay borrowed.
pub(crate) fn requested_loras(req: &ApiRequest, path: &str) -> ApiResult<Vec<String>> {
    if !matches!(path, "/v1/images/generations" | "/v1/images/edits") {
        return Ok(vec![]);
    }
    let field = if req.content_type.as_deref().is_some_and(|s| s.starts_with("multipart/")) {
        form(&multipart(req.content_type.as_deref(), &req.body)?)?
    } else {
        fn present<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Option<Value>, D::Error> {
            serde::Deserialize::deserialize(d).map(Some)
        }
        #[derive(serde::Deserialize)]
        struct Fields {
            #[serde(default, deserialize_with = "present")]
            loras: Option<Value>,
        }
        serde_json::from_slice::<Fields>(&req.body)
            .map_err(|_| bad("invalid image request"))?
            .loras
    };
    Ok(parse(field)?.into_iter().map(|s| s.id).collect())
}

impl ImageJob {
    pub(super) fn check_loras(&self, api: &Api) -> ApiResult<()> {
        if self.loras.is_empty() {
            return Ok(());
        }
        let ids = api.models.sd_lora_ids(&self.model);
        for selected in &self.loras {
            if !ids.contains(&selected.id.as_str()) {
                return Err(bad(format!(
                    "LoRA {} is not registered for this model. Choose from its lora_ids.",
                    selected.id
                )));
            }
        }
        Ok(())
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
    pub(crate) fn load(src: &str, opts: &[(&str, &str)], cache_dir: Option<&Path>) -> Result<Self> {
        let (mut device, mut fixed, mut gpu_pass) = (crate::platform::DevicePref::Auto, Vec::new(), None);
        let mut files = Vec::new();
        let mut cache = 1;
        for &(key, value) in opts {
            match key {
                "device" => {
                    device = crate::platform::DevicePref::parse(value).with_context(|| format!("device: unknown device {value:?}"))?
                }
                "lora" => fixed.push(LoraSpec::parse(value)?),
                "lora_cache" => cache = capacity(value)?,
                "gpu_pass" => gpu_pass = Some(crate::sd::parse_flag("gpu_pass", value)?),
                k => {
                    if let Some(id) = k.strip_prefix("lora.") {
                        files.push((id.to_owned(), PathBuf::from(value)));
                    } else {
                        bail!("unknown Stable Diffusion option {k:?} (device, lora, lora.ID, lora_cache, gpu_pass)");
                    }
                }
            }
        }
        for l in &mut fixed {
            l.path = crate::engine::resolve_file(&l.path.to_string_lossy(), cache_dir)?;
        }
        let dir = crate::engine::resolve_model(src, cache_dir)?;
        crate::gpu::ensure(device)?;
        let m = if files.is_empty() {
            Self::Fixed(Box::new(Pipeline::load_with_loras(&dir, &fixed, &mut |_| {})?))
        } else {
            Self::Selectable {
                pipe: Box::new(AdapterPipeline::load(&dir, &fixed, cache, &mut |_| {})?),
                files,
            }
        };
        if let Some(on) = gpu_pass {
            m.base().set_gpu_pass(on);
        }
        Ok(m)
    }

    pub(crate) fn base(&self) -> &Pipeline {
        match self {
            Self::Fixed(p) => p,
            Self::Selectable { pipe, .. } => pipe.base(),
        }
    }

    pub(super) fn run<T>(&mut self, job: &ImageJob, f: impl FnOnce(&Pipeline) -> Result<T>) -> Result<T> {
        if job.loras.is_empty() {
            return f(self.base());
        }
        let Self::Selectable { pipe, files } = self else {
            bail!("this model has no registered LoRAs")
        };
        let mut specs = Vec::new();
        for s in &job.loras {
            let (_, path) = files.iter().find(|(id, _)| *id == s.id).context("unregistered LoRA id")?;
            specs.push(LoraSpec::new(path, s.scale as f32));
        }
        // A bad file is an operator error. Keep checkpoint paths out of the response,
        // while preserving actionable image/edit errors from the callback.
        pipe.with_loras(&specs, &mut |_| {}, |p| Ok(f(p))).map_err(|e| {
            eprintln!("[SD LoRA merge failed: {e:#}]");
            anyhow::anyhow!("the server could not apply the selected LoRAs. Check the registered files and base model compatibility.")
        })?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::ServerOptions;
    use serde_json::json;

    const GENERATE: &str = "/v1/images/generations";

    #[test]
    fn registration_is_distinct_from_request_data() {
        for s in [
            "lora.=a",
            "lora.../test=bad",
            "lora.a=a,lora.a=b",
            "lora.a=",
            "lora_cache=17",
            "lora_cache=-1",
        ] {
            assert!(ModelSpec::parse(&format!("sd=org/repo,{s}")).is_err(), "{s}");
        }
        let spec = ModelSpec::parse("sd=org/repo,lora=a:0.4,lora=b,lora.line-1=f,lora.Color_2=g,lora_cache=0").unwrap();
        assert_eq!(lora_ids(&spec), ["line-1", "Color_2"]);
        for selection in [
            Value::Null,
            json!({}),
            json!("[]"),
            json!([1]),
            json!(["paint"]),
            json!([{"id":"/tmp/file"}]),
            json!([{"id":"ink","file":"bad"}]),
            json!([{"id":"ink","scale":null}]),
            json!([{"id":"ink","scale":4.0000001}]),
            json!([{"id":"ink","scale":"1.2"}]),
            json!([{"id":"ink"},{"id":"ink","scale":0.25}]),
            Value::Array((1..=9).map(|i| json!({"id":i.to_string()})).collect()),
        ] {
            let req = ApiRequest::post_json(GENERATE, &json!({"model":"sd","loras":selection}).to_string());
            assert_eq!(requested_loras(&req, GENERATE).unwrap_err().param, Some("loras"), "{selection}");
            assert!(parse(Some(selection)).is_err());
        }
        let form = "--r\r\nContent-Disposition: form-data; name=\"loras\"\r\n\r\n[{\"id\":\"line-1\",\"scale\":-4},{\"id\":\"color\"}]\r\n";
        for (s, valid) in [
            (form.to_owned(), true),
            (form.repeat(2), false),
            (form.replace("line-1", "a/b"), false),
        ] {
            let req = ApiRequest::new(
                "POST",
                "/v1/images/edits",
                Some("multipart/form-data; boundary=r"),
                format!("{s}--r--\r\n").into_bytes(),
            );
            let result = requested_loras(&req, &req.path);
            if valid {
                assert_eq!(result.unwrap(), ["line-1", "color"]);
            } else {
                assert!(result.is_err());
            }
        }
    }

    #[test]
    fn different_callers_share_one_sd_model_without_sharing_adapter_choices() -> Result<()> {
        let dir = crate::testdir::TestDir::new("server-sd-loras");
        let base = dir.join("tiny");
        crate::sd::tiny::write_pipeline(&base)?;
        let file = dir.join("private-file.safetensors");
        crate::sd::tiny::write_lora(&file)?;
        let opts = format!(
            "keys_dir=none;log=0;update_check=0;model=paint={},device=cpu,lora.ink={},lora.missing={}.missing,lora_cache=1;model=fixed={},device=cpu,lora={}:0.75",
            base.display(),
            file.display(),
            file.display(),
            base.display(),
            file.display()
        );
        let api = Api::new(ServerOptions::from_pairs(&opts)?)?;
        let request = |model: &str, sel: Value, n: usize, stream: bool| {
            let mut body = json!({"model":model, "prompt":"pine forest", "steps":1,"seed":13,"size":"64x64","n":n, "stream":stream});
            if !sel.is_null() {
                body["loras"] = sel;
            }
            let response = api.handle(&ApiRequest::post_json(GENERATE, &body.to_string())).collect();
            let raw = String::from_utf8(response.body).unwrap();
            assert!(!raw.contains("private-file"));
            let v = if stream && response.status == 200 {
                raw.lines()
                    .filter_map(|s| s.strip_prefix("data: "))
                    .filter_map(|s| serde_json::from_str::<Value>(s).ok())
                    .find(|v| v["type"] == "image_generation.completed")
                    .expect("no completed event")
            } else {
                serde_json::from_str(&raw).unwrap()
            };
            (response.status, v)
        };
        let bad = request("paint", json!([{"id":"unknown"}]), 1, true);
        assert_eq!(bad.0, 400);
        assert_eq!(bad.1["error"]["param"], "loras");
        let models = api.models_local_json();
        let m = models.iter().find(|v| v["id"] == "paint").unwrap();
        assert_eq!(m["loaded"], false);
        assert_eq!(m["lora_ids"], json!(["ink", "missing"]));
        let one = |model: &str, sel: Value| {
            let (status, value) = request(model, sel, 1, false);
            assert_eq!(status, 200, "{value}");
            value["data"][0]["b64_json"].as_str().unwrap().to_string()
        };
        let plain = one("paint", Value::Null);
        let ink = json!([{"id":"ink","scale":0.75}]);
        let reference = one("fixed", Value::Null);
        assert_ne!(plain, reference);
        std::thread::scope(|scope| {
            let a = scope.spawn(|| one("paint", ink.clone()));
            let b = scope.spawn(|| one("paint", Value::Null));
            let c = scope.spawn(|| one("paint", json!([{"id":"ink","scale":-1.0}])));
            assert_eq!(a.join().unwrap(), reference);
            assert_eq!(b.join().unwrap(), plain);
            let other = c.join().unwrap();
            assert!(other != reference && other != plain);
        });
        let (status, batch) = request("paint", ink.clone(), 2, false);
        assert_eq!(status, 200, "{batch}");
        for (i, item) in batch["data"].as_array().unwrap().iter().enumerate() {
            assert_eq!(item["loras"], ink);
            assert_eq!(item["seed"], 13 + i);
        }
        assert_eq!(batch["data"][0]["b64_json"], reference);
        assert_eq!(request("paint", ink, 1, true).1["b64_json"], reference);
        assert_eq!(request("paint", json!([{"id":"missing"}]), 1, false).0, 500);
        assert_eq!(one("paint", json!([{"id":"ink","scale":0}])), plain);
        assert_eq!(one("paint", Value::Null), plain);
        Ok(())
    }
}
