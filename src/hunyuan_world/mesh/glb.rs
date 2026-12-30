//! glTF 2.0 binary container with interleaved position/UV, triangle indices and
//! one embedded PNG per distinct panorama. The panorama is already lit.

use super::{Geometry, Layer};
use anyhow::{Result, ensure};
use serde_json::json;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

fn padding(bytes: u64) -> usize {
    ((4 - (bytes & 3)) & 3) as usize
}

pub(super) fn write(path: &Path, w: usize, h: usize, scene: &[(Layer<'_>, Geometry)]) -> Result<()> {
    let mut nodes = Vec::new();
    let mut meshes = Vec::new();
    let mut materials = Vec::new();
    let mut textures = Vec::new();
    let mut images = Vec::new();
    let mut panoramas = Vec::<&[u8]>::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let mut payloads = Vec::new();
    let mut cursor = 0u64;
    let mut near = f32::MAX;
    for (i, (layer, geometry)) in scene.iter().enumerate() {
        let count = geometry.vertices.len();
        let mut min = [f32::MAX; 3];
        let mut max = [f32::MIN; 3];
        for v in &geometry.vertices {
            let mut distance = 0.0f32;
            for c in 0..3 {
                min[c] = min[c].min(v.xyz[c]);
                max[c] = max[c].max(v.xyz[c]);
                distance = distance.max(v.xyz[c].abs());
            }
            near = near.min(distance);
        }
        let first_view = views.len();
        let vertex_bytes = count as u64 * 20;
        views.push(json!({
            "buffer": 0, "byteOffset": cursor, "byteLength": vertex_bytes, "byteStride": 20, "target": 34962
        }));
        cursor += vertex_bytes;
        let first = accessors.len();
        accessors.push(json!({
            "bufferView": first_view, "componentType": 5126, "count": count, "type": "VEC3", "min": min, "max": max
        }));
        accessors.push(json!({
            "bufferView": first_view, "byteOffset": 12, "componentType": 5126, "count": count, "type": "VEC2"
        }));

        // 0xffff is reserved, so the largest u16 index is 65534.
        let short = count <= u16::MAX as usize;
        let index_count = 3 * geometry.faces.len() as u64;
        let index_bytes = index_count * if short { 2 } else { 4 };
        views.push(json!({ "buffer": 0, "byteOffset": cursor, "byteLength": index_bytes, "target": 34963 }));
        cursor += index_bytes + padding(index_bytes) as u64;
        accessors.push(json!({
            "bufferView": first_view + 1, "componentType": if short { 5123 } else { 5125 }, "count": index_count, "type": "SCALAR"
        }));

        // Mask-only layers share a panorama. Retain their independent
        // materials and meshes while encoding and uploading the PNG once.
        let mut png = Vec::new();
        let texture = panoramas
            .iter()
            .position(|&rgb| std::ptr::eq(rgb, layer.rgb) || rgb == layer.rgb)
            .unwrap_or_else(|| {
                let index = panoramas.len();
                panoramas.push(layer.rgb);
                png = crate::png::encode_rgb(w, h, layer.rgb);
                let size = png.len() as u64;
                images.push(json!({ "bufferView": views.len(), "mimeType": "image/png" }));
                views.push(json!({ "buffer": 0, "byteOffset": cursor, "byteLength": size }));
                cursor += size + padding(size) as u64;
                textures.push(json!({ "source": index, "sampler": 0 }));
                index
            });
        payloads.push((short, padding(index_bytes), png));
        materials.push(json!({
            "name": layer.name, "extensions": { "KHR_materials_unlit": {} },
            "pbrMetallicRoughness": { "baseColorTexture": { "index": texture }, "metallicFactor": 0 }
        }));
        meshes.push(json!({
            "name": layer.name, "primitives": [{
                "attributes": { "POSITION": first, "TEXCOORD_0": first + 1 }, "indices": first + 2, "material": i
            }]
        }));
        nodes.push(json!({ "name": layer.name, "mesh": i }));
    }
    nodes.push(json!({ "name": "Panorama", "camera": 0 }));
    let roots = (0..nodes.len()).collect::<Vec<_>>();
    let doc = json!({
        "asset": { "version": "2.0", "generator": "oxinfer" },
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0, "scenes": [{ "nodes": roots }], "nodes": nodes,
        "cameras": [{ "type": "perspective", "perspective": {
            "yfov": std::f32::consts::FRAC_PI_2, "znear": (near * 0.001).max(f32::MIN_POSITIVE)
        } }],
        "meshes": meshes, "materials": materials, "textures": textures, "images": images,
        "samplers": [{ "magFilter": 9729, "minFilter": 9729, "wrapS": 10497, "wrapT": 33071 }],
        "accessors": accessors, "bufferViews": views, "buffers": [{ "byteLength": cursor }]
    });
    let mut json = serde_json::to_vec(&doc)?;
    json.resize(json.len() + padding(json.len() as u64), b' ');
    let total = 12 + 8 + json.len() as u64 + 8 + cursor;
    ensure!(total <= u32::MAX as u64, "GLB exceeds 4 GiB, increase mesh stride");

    let mut out = BufWriter::new(File::create(path)?);
    out.write_all(b"glTF")?;
    out.write_all(&2u32.to_le_bytes())?;
    out.write_all(&(total as u32).to_le_bytes())?;
    out.write_all(&(json.len() as u32).to_le_bytes())?;
    out.write_all(b"JSON")?;
    out.write_all(&json)?;
    out.write_all(&(cursor as u32).to_le_bytes())?;
    out.write_all(b"BIN\0")?;
    for ((_, geometry), (short, pad_indices, png)) in scene.iter().zip(payloads) {
        for v in &geometry.vertices {
            for f in v.xyz.into_iter().chain(v.uv) {
                out.write_all(&f.to_le_bytes())?;
            }
        }
        for face in &geometry.faces {
            for &index in face {
                if short {
                    out.write_all(&(index as u16).to_le_bytes())?;
                } else {
                    out.write_all(&index.to_le_bytes())?;
                }
            }
        }
        out.write_all(&[0; 3][..pad_indices])?;
        out.write_all(&png)?;
        out.write_all(&[0; 3][..padding(png.len() as u64)])?;
    }
    Ok(out.flush()?)
}
