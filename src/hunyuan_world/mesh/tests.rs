use super::*;

fn layer() -> Layer<'static> {
    Layer {
        name: "sky",
        rgb: &[42; 8 * 4 * 3],
        depth: &[2.0],
        mask: None,
    }
}

fn float(bytes: &[u8]) -> f32 {
    f32::from_le_bytes(bytes[..4].try_into().unwrap())
}

fn word(bytes: &[u8]) -> usize {
    u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize
}

#[test]
fn viewer_embeds_the_exact_scene_across_block_boundaries() -> Result<()> {
    let mut glb = vec![42; 100_001];
    glb[..4].copy_from_slice(b"glTF");
    let mut html = Vec::new();
    write_viewer(glb.as_slice(), &mut html)?;
    let text = std::str::from_utf8(&html)?;
    let asset = text
        .split_once("application/octet-stream\">")
        .unwrap()
        .1
        .split_once("</script>")
        .unwrap()
        .0;
    assert_eq!(crate::b64::decode(asset).unwrap(), glb);
    Ok(())
}

#[test]
fn ply_closed_inward_spheres_preserve_colors_and_layer_offsets() -> Result<()> {
    let path = crate::testdir::path("hunyuan-spheres.ply");
    let other = Layer {
        depth: &[1.0],
        rgb: &[7; 96],
        ..layer()
    };
    let stats = write_scene(&path, 8, 4, &[layer(), other], &MeshOptions::default())?;
    assert_eq!(
        stats,
        MeshStats {
            layers: 2,
            backdrop: false,
            vertices: 68,
            triangles: 128
        }
    );
    let data = std::fs::read(path)?;
    let marker = b"end_header\n";
    let start = data.windows(marker.len()).position(|w| w == marker).unwrap() + marker.len();
    let header = std::str::from_utf8(&data[..start])?;
    assert!(header.contains("element vertex 68\n"));
    assert!(header.contains("element face 128\n"));
    let (vertices, triangles) = data[start..].split_at(stats.vertices * 15);
    let points: Vec<_> = vertices
        .as_chunks::<15>()
        .0
        .iter()
        .enumerate()
        .map(|(index, v)| {
            let (radius, color) = if index < 34 { (2.0, 42) } else { (1.0, 7) };
            let xyz = [float(v), float(&v[4..]), float(&v[8..])];
            assert!((xyz.iter().map(|p| p * p).sum::<f32>().sqrt() - radius).abs() < 1e-6);
            assert_eq!(v[12..], [color; 3]);
            xyz
        })
        .collect();
    assert_eq!(points[0], [0.0, 0.0, 2.0]);
    assert_eq!(triangles.len(), stats.triangles * 13);
    let mut edges = std::collections::HashMap::new();
    for (i, f) in triangles.as_chunks::<13>().0.iter().enumerate() {
        assert_eq!(f[0], 3);
        let idx = [word(&f[1..]), word(&f[5..]), word(&f[9..])];
        for j in 0..3 {
            assert_eq!(idx[j] / 34, i / 64);
            let (a, b) = (idx[j], idx[(j + 1) % 3]);
            *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
        let [a, b, c] = idx.map(|v| points[v]);
        let normal_dot_pos: f32 = (0..3)
            .map(|k| a[k] * (b[(k + 1) % 3] * c[(k + 2) % 3] - b[(k + 2) % 3] * c[(k + 1) % 3]))
            .sum();
        assert!(normal_dot_pos < 0.0);
    }
    assert_eq!(edges.len(), 192);
    assert!(edges.values().all(|&n| n == 2));
    Ok(())
}

#[test]
fn glb_named_nodes_texture_uvs_and_wrapped_seam() -> Result<()> {
    let path = crate::testdir::path("hunyuan-nodes.glb");
    let mut mask = [0; 32];
    // One triangle. Six bytes of u16 indices requires padding before the PNG.
    for i in [8, 9, 16] {
        mask[i] = 1;
    }
    let front = Layer {
        name: "front",
        mask: Some(&mask),
        depth: &[1.0],
        ..layer()
    };
    let empty = Layer {
        mask: Some(&[0; 32]),
        ..layer()
    };
    let filled = Layer {
        name: "filled",
        rgb: &[7; 96],
        ..front
    };
    let stats = write_scene(&path, 8, 4, &[front, empty, layer(), filled], &MeshOptions::default())?;
    assert_eq!(
        stats,
        MeshStats {
            layers: 3,
            backdrop: false,
            vertices: 6 + 9 * 4 + 16,
            triangles: 66
        }
    );
    let data = std::fs::read(path)?;
    assert_eq!(&data[..8], b"glTF\x02\x00\x00\x00");
    assert_eq!(word(&data[8..]), data.len());
    assert_eq!(&data[16..20], b"JSON");
    let end = 20 + word(&data[12..]);
    let doc: serde_json::Value = serde_json::from_slice(&data[20..end])?;
    let bytes = &data[end + 8..];
    assert_eq!(&data[end + 4..end + 8], b"BIN\0");
    assert_eq!(word(&data[end..]), bytes.len());
    assert_eq!(doc["buffers"][0]["byteLength"], bytes.len());
    assert_eq!(doc["nodes"][0]["name"], "front");
    assert_eq!(doc["nodes"][1]["name"], "sky");
    assert_eq!(doc["nodes"][2]["name"], "filled");
    assert_eq!(doc["nodes"][3]["camera"], 0);
    assert_eq!(doc["samplers"][0]["wrapS"], 10497);
    let view = |i: usize| {
        let v = &doc["bufferViews"][i];
        let offset = v["byteOffset"].as_u64().unwrap() as usize;
        let len = v["byteLength"].as_u64().unwrap() as usize;
        assert_eq!(offset % 4, 0);
        &bytes[offset..offset + len]
    };
    assert_eq!(view(1).len(), 6);
    assert_eq!(view(2), crate::png::encode_rgb(8, 4, front.rgb));
    assert_eq!(doc["bufferViews"].as_array().unwrap().len(), 8);
    assert_eq!(doc["images"].as_array().unwrap().len(), 2);
    assert_eq!(doc["textures"].as_array().unwrap().len(), 2);
    assert_eq!(doc["images"][1]["bufferView"], 7);
    assert_eq!(view(7), crate::png::encode_rgb(8, 4, filled.rgb));
    for (i, expected) in [0, 0, 1].into_iter().enumerate() {
        assert_eq!(doc["materials"][i]["pbrMetallicRoughness"]["baseColorTexture"]["index"], expected);
    }
    let uv: Vec<_> = view(3).as_chunks::<20>().0.iter().map(|v| float(&v[12..])).collect();
    assert!(uv.iter().any(|&u| u > 1.0));
    for f in view(4).as_chunks::<6>().0 {
        let u = [0, 2, 4].map(|i| uv[u16::from_le_bytes([f[i], f[i + 1]]) as usize]);
        assert!(u.into_iter().reduce(f32::max).unwrap() - u.into_iter().reduce(f32::min).unwrap() <= 0.125);
    }
    Ok(())
}

#[test]
fn glb_backdrop_reuses_the_panorama_without_bridging_cuts() -> Result<()> {
    let path = crate::testdir::path("hunyuan-cut.glb");
    let mut mask = [1; 32];
    mask[12] = 0;
    let layers = [Layer {
        name: "background",
        mask: Some(&mask),
        ..layer()
    }];
    let mut options = MeshOptions::default();
    let stats = write_scene(&path, 8, 4, &layers, &options)?;
    assert!(stats.backdrop);
    assert_eq!(stats.layers, 1);
    let data = std::fs::read(&path)?;
    let doc: serde_json::Value = serde_json::from_slice(&data[20..20 + word(&data[12..])])?;
    assert_eq!(doc["nodes"][1]["name"], "backdrop");
    assert_eq!(doc["images"].as_array().unwrap().len(), 1);
    options.backdrop = false;
    let open = write_scene(&path, 8, 4, &layers, &options)?;
    assert!(!open.backdrop);
    assert_eq!(open.triangles + 64, stats.triangles);
    assert_eq!(doc["accessors"][2]["count"], open.triangles * 3);
    Ok(())
}

#[test]
fn coarse_stride_keeps_thin_holes_and_rejects_seam_depth_jumps() {
    let options = MeshOptions {
        stride: 2,
        ..Default::default()
    };
    let mut depth = [2.0; 32];
    for y in 0..4 {
        depth[y * 8 + 7] = 8.0;
    }
    let input = Layer { depth: &depth, ..layer() };
    let cut = Geometry::build(8, 4, input, &options, false);
    let open = MeshOptions {
        max_depth_jump: 0.0,
        ..options
    };
    let joined = Geometry::build(8, 4, input, &open, false);
    assert_eq!(joined.faces.len(), 24);
    assert_eq!(cut.faces.len(), 18);
    for invalid in [0.0, f32::INFINITY, f32::NAN, -1.0] {
        depth[7] = invalid;
        depth[15] = invalid;
        depth[23] = invalid;
        depth[31] = invalid;
        let holes = Layer { depth: &depth, ..layer() };
        assert_eq!(Geometry::build(8, 4, holes, &open, false).faces, cut.faces);
    }
}

#[test]
fn malformed_or_empty_layers_do_not_create_output() {
    let path = crate::testdir::path("hunyuan-empty.ply");
    let opts = MeshOptions::default();
    for bad in [
        Layer { rgb: &[], ..layer() },
        Layer {
            depth: &[1.0; 2],
            ..layer()
        },
        Layer {
            mask: Some(&[0; 8]),
            ..layer()
        },
        Layer {
            mask: Some(&[0; 32]),
            ..layer()
        },
    ] {
        assert!(write_scene(&path, 8, 4, &[bad], &opts).is_err());
    }
    assert!(write_scene(&path, usize::MAX, 2, &[layer()], &opts).is_err());
    assert!(write_scene(&path, 8, 4, &[layer()], &MeshOptions { stride: 0, ..opts }).is_err());
    assert!(!path.exists());
}
