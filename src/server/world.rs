//! Convert an equirectangular panorama into HunyuanWorld mesh layers.
//! Only registered depth models or uploaded maps can supply the geometry.
use super::{
    Api, ApiError, ApiResponse, ApiResult, Output, activity,
    media::TempFiles,
    registry::{Kind, Loaded},
};
use crate::{
    hunyuan_world::{depth, mesh, scene},
    video::RgbImage,
};
use serde_json::Value;
use std::sync::Arc;

const GLB: &str = "model/gltf-binary";
const PLY: &str = "application/ply";
const VIEWER: &str = "application/vnd.oxinfer.viewer";
const MAP: &str = "application/vnd.oxinfer.radial-f32";

pub(super) fn extension(ct: &str) -> Option<&'static str> {
    Some(match ct {
        GLB => "glb",
        PLY => "ply",
        VIEWER => "html",
        MAP => "f32",
        _ => return None,
    })
}

fn bytes(v: &Value, field: &'static str) -> ApiResult<Vec<u8>> {
    let bad = || ApiError::bad(format!("{field} needs an upload, base64 or a base64 data URL")).param(field);
    let data = v.as_str().ok_or_else(bad)?;
    let data = if let Some(rest) = data.strip_prefix("data:") {
        rest.split_once(";base64,").ok_or_else(bad)?.1
    } else {
        data
    };
    crate::b64::decode(data).filter(|b| !b.is_empty()).ok_or_else(bad)
}

fn image(v: &Value, field: &'static str) -> ApiResult<RgbImage> {
    let img =
        crate::depth_pro::decode_image(&bytes(v, field)?).map_err(|e| ApiError::bad(format!("decode {field}: {e:#}")).param(field))?;
    Ok(RgbImage {
        width: img.width,
        height: img.height,
        data: img.rgb,
    })
}

fn distances(api: &Arc<Api>, body: &Value, pano: &RgbImage) -> ApiResult<Vec<f32>> {
    if !body["depth_map"].is_null() {
        let map = bytes(&body["depth_map"], "depth_map")?;
        let values: Vec<_> = map.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        if map.len() != pano.width * pano.height * 4 || values.iter().any(|n| !n.is_finite() || *n <= 0.) {
            return Err(
                ApiError::bad("depth_map needs one positive finite little-endian float32 radial distance per pixel").param("depth_map"),
            );
        }
        return Ok(values);
    }
    let model = body["model"]
        .as_str()
        .ok_or_else(|| ApiError::bad("supply a Depth Pro model or a radial depth_map").param("model"))?;
    api.models.check(model, Kind::Depth)?;
    let mut lease = api.models.acquire(model, Kind::Depth)?;
    let Loaded::Depth(net) = lease.model() else { unreachable!() };
    activity::note("estimating panorama depth from twelve views");
    let mut n = 0;
    let map = depth::estimate(pano, 512, |view| {
        anyhow::ensure!(!activity::cancelled(), "cancelled");
        n += 1;
        activity::step(n, 12);
        net.infer_rgb(&view.data, view.width, view.height, Some(view.width as f32 * 0.5))?
            .depth()
            .ok_or_else(|| anyhow::anyhow!("missing metric depth"))
    })
    .map_err(|e| {
        if activity::cancelled() {
            activity::cancelled_error()
        } else {
            ApiError::new(500, format!("panorama depth: {e:#}"))
        }
    })?;
    Ok(map.distance)
}

pub(super) fn export(api: &Arc<Api>, body: &Value) -> ApiResult<Output> {
    if !cfg!(feature = "media") {
        return Err(ApiError::new(
            501,
            "panorama export needs the media feature to decode the input image",
        ));
    }
    let format = match body.get("response_format").map_or("glb", |v| v.as_str().unwrap_or_default()) {
        "glb" => GLB,
        "viewer" => VIEWER,
        "ply" => PLY,
        "f32" => MAP,
        _ => return Err(ApiError::bad("expected glb, ply, viewer or f32").param("response_format")),
    };
    let mut opts = mesh::MeshOptions {
        stride: 2,
        ..Default::default()
    };
    if let Some(v) = body.get("mesh_stride") {
        opts.stride = v
            .as_u64()
            .filter(|n| (1..=64).contains(n))
            .ok_or_else(|| ApiError::bad("expected mesh_stride in 1..64").param("mesh_stride"))? as usize;
    }
    if let Some(v) = body.get("max_depth_jump") {
        opts.max_depth_jump = v
            .as_f64()
            .map(|f| f as f32)
            .filter(|v| v.is_finite() && *v >= 0.)
            .ok_or_else(|| ApiError::bad("expected a nonnegative depth jump").param("max_depth_jump"))?;
    }
    if let Some(v) = body.get("backdrop") {
        opts.backdrop = v.as_bool().ok_or_else(|| ApiError::bad("expected a boolean").param("backdrop"))?;
    }
    let pano = image(&body["image"], "image")?;
    let (w, h) = (pano.width, pano.height);
    if !(2..=2048).contains(&h) || w != h * 2 {
        return Err(ApiError::bad("expected a 2:1 panorama from 4x2 to 4096x2048").param("image"));
    }
    let mut masks = scene::Masks::default();
    let mask = |v: &Value, field: &'static str| -> ApiResult<Vec<u8>> {
        let img = image(v, field)?;
        if (img.width, img.height) != (w, h) {
            return Err(ApiError::bad("mask dimensions must match the panorama").param(field));
        }
        Ok(img
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| {
                if u16::from(p[0]) + u16::from(p[1]) + u16::from(p[2]) >= 384 {
                    255
                } else {
                    0
                }
            })
            .collect())
    };
    if let Some(list) = body.get("foreground_masks") {
        for v in list
            .as_array()
            .filter(|a| a.len() <= 8)
            .ok_or_else(|| ApiError::bad("expected up to 8 foreground masks").param("foreground_masks"))?
        {
            masks.foreground.push(mask(v, "foreground_masks")?);
        }
    }
    if !body["sky_mask"].is_null() {
        masks.sky = Some(mask(&body["sky_mask"], "sky_mask")?);
    }
    // Keep the mesh index buffers and uncompressed full-sized textures bounded.
    let layers = 1 + masks.foreground.len() + usize::from(masks.sky.is_some());
    if format != MAP && (w.div_ceil(opts.stride) * h.div_ceil(opts.stride) > 2_097_152 || layers * w * h > 32 << 20) {
        return Err(ApiError::new(
            413,
            "increase mesh_stride, reduce the number of layers or use a smaller panorama",
        ));
    }
    let map = distances(api, body, &pano)?;
    let output = |b| Ok(Output::Full(ApiResponse::new(200, format, b)));
    if format == MAP {
        return output(map.into_iter().flat_map(f32::to_le_bytes).collect());
    }
    let mut map = Some(map);
    let bad = |e: anyhow::Error| ApiError::bad(format!("panorama mesh: {e:#}"));
    let scene = scene::reconstruct(
        pano,
        masks,
        false,
        |_| Ok(map.take().expect("one distance map for unfilled layers")),
        |_, _, _| unreachable!(),
    )
    .map_err(bad)?;
    let mut tmp = TempFiles::default();
    let path = tmp.write(&[], if format == PLY { "ply" } else { "glb" })?;
    scene.write(&path, &opts).map_err(bad)?;
    let read = |e: std::io::Error| ApiError::new(500, format!("read temporary mesh: {e}"));
    let file = std::fs::File::open(&path).map_err(read)?;
    let size = file.metadata().map_err(read)?.len();
    if size > super::files::MAX_BYTES as u64 || (format == VIEWER && size > 180 << 20) {
        return Err(ApiError::new(413, "mesh too large, increase mesh_stride"));
    }
    let mut data = Vec::new();
    if format == VIEWER {
        mesh::write_viewer(file, &mut data).map_err(bad)?;
    } else {
        use std::io::Read;
        file.take(size).read_to_end(&mut data).map_err(read)?;
    }
    output(data)
}
