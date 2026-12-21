//! A tiny random Depth Pro 2 and focal estimator (uniform noise from a fixed-seed generator:
//! deterministic, meaningless) for the tests of the model, the depth endpoints and the loaders
//! without the real ones ([`write`]).

use std::path::Path;

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

type T = Vec<(String, Vec<usize>, Vec<f32>)>;

pub(crate) fn write_st(path: &Path, t: &T) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, vals) in t {
        assert_eq!(vals.len(), shape.iter().product::<usize>(), "{name}");
        let start = data.len();
        for v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        header.insert(
            name.clone(),
            serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, data.len()] }),
        );
    }
    let mut json = serde_json::to_vec(&header).unwrap();
    while !json.len().is_multiple_of(8) {
        json.push(b' ');
    }
    let mut out = (json.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&json);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

struct Gen(u64);
impl Gen {
    fn put(&mut self, t: &mut T, name: &str, shape: &[usize], scale: f32) {
        let n: usize = shape.iter().product();
        let v = (0..n).map(|_| lcg(&mut self.0) * scale).collect();
        t.push((name.to_string(), shape.to_vec(), v));
    }
    fn ln(&mut self, t: &mut T, p: &str, n: usize) {
        t.push((format!("{p}.weight"), vec![n], vec![1.0; n]));
        t.push((format!("{p}.bias"), vec![n], vec![0.0; n]));
    }
    fn vit(&mut self, t: &mut T, p: &str, dim: usize, depth: usize) {
        self.put(t, &format!("{p}.patch_embed.proj.weight"), &[dim, 3, 16, 16], 0.05);
        self.put(t, &format!("{p}.patch_embed.proj.bias"), &[dim], 0.1);
        self.put(t, &format!("{p}.cls_token"), &[1, 1, dim], 0.5);
        self.put(t, &format!("{p}.reg_token"), &[1, 4, dim], 0.5);
        for i in 0..depth {
            let b = format!("{p}.blocks.{i}");
            self.ln(t, &format!("{b}.norm1"), dim);
            self.ln(t, &format!("{b}.norm2"), dim);
            self.put(t, &format!("{b}.attn.qkv.weight"), &[3 * dim, dim], 0.2);
            self.put(t, &format!("{b}.attn.proj.weight"), &[dim, dim], 0.2);
            self.put(t, &format!("{b}.attn.proj.bias"), &[dim], 0.1);
            self.put(t, &format!("{b}.mlp.fc1.weight"), &[4 * dim, dim], 0.2);
            self.put(t, &format!("{b}.mlp.fc1.bias"), &[4 * dim], 0.1);
            self.put(t, &format!("{b}.mlp.fc2.weight"), &[dim, 4 * dim], 0.1);
            self.put(t, &format!("{b}.mlp.fc2.bias"), &[dim], 0.1);
            self.put(t, &format!("{b}.gamma_1"), &[dim], 0.5);
            self.put(t, &format!("{b}.gamma_2"), &[dim], 0.5);
        }
    }
    fn conv(&mut self, t: &mut T, p: &str, o: usize, i: usize, k: usize, bias: bool) {
        self.put(t, &format!("{p}.weight"), &[o, i, k, k], 0.3);
        if bias {
            self.put(t, &format!("{p}.bias"), &[o], 0.1);
        }
    }
}

/// Writes a tiny random Depth Pro 2 (a 64-wide 4-block ViT) into the folder `dir` and its focal
/// estimator into `dir/focal`.
pub fn write(dir: &Path) {
    let (dim, dims, dd) = (64usize, [8usize, 8, 16, 16], 8usize);
    let cfg = serde_json::json!({
        "backbone_preset": "tiny_dinov3", "reassembled_blocks": [0, 1, 2, 3], "cross_frame_blocks": [2, 3],
        "dims_reassemble": dims, "dim_decoder": dd, "fov": false,
    });
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    let mut g = Gen(11);
    let mut t = T::new();
    g.vit(&mut t, "encoder", dim, 4);
    g.conv(&mut t, "encoder.reassemble.0.0", dims[0], dim, 1, true);
    g.put(&mut t, "encoder.reassemble.0.1.weight", &[dims[0], dims[0], 4, 4], 0.3);
    g.put(&mut t, "encoder.reassemble.0.1.bias", &[dims[0]], 0.1);
    g.conv(&mut t, "encoder.reassemble.1.0", dims[1], dim, 1, true);
    g.put(&mut t, "encoder.reassemble.1.1.weight", &[dims[1], dims[1], 2, 2], 0.3);
    g.put(&mut t, "encoder.reassemble.1.1.bias", &[dims[1]], 0.1);
    g.conv(&mut t, "encoder.reassemble.2.0", dims[2], dim, 1, true);
    g.conv(&mut t, "encoder.reassemble.3.0", dims[3], dim, 1, true);
    g.conv(&mut t, "encoder.reassemble.3.1", dims[3], dims[3], 3, true);
    for (i, &d) in dims.iter().enumerate() {
        g.conv(&mut t, &format!("decoder.convs.{i}"), dd, d, 3, false);
        let p = format!("decoder.fusions.{i}");
        let rbs: &[&str] = if i < 3 { &["resnet1", "resnet2"] } else { &["resnet2"] };
        for r in rbs {
            g.conv(&mut t, &format!("{p}.{r}.residual.1"), dd, dd, 3, true);
            g.conv(&mut t, &format!("{p}.{r}.residual.3"), dd, dd, 3, true);
        }
        g.put(&mut t, &format!("{p}.deconv.weight"), &[dd, dd, 2, 2], 0.3);
        g.conv(&mut t, &format!("{p}.out_conv"), dd, dd, 1, true);
    }
    g.conv(&mut t, "head.0", dd / 2, dd, 3, true);
    g.put(&mut t, "head.1.weight", &[dd / 2, dd / 2, 2, 2], 0.3);
    g.put(&mut t, "head.1.bias", &[dd / 2], 0.1);
    g.conv(&mut t, "head.2", 32, dd / 2, 3, true);
    g.conv(&mut t, "head.4", 1, 32, 1, true);
    // A positive output somewhere (ReLU heads).
    t.iter_mut().find(|e| e.0 == "head.4.bias").unwrap().2[0] = 0.5;
    write_st(&dir.join("model.safetensors"), &t);
    // The focal estimator: a 12-block trunk and its head (width 16, 4 heads).
    let fdir = dir.join("focal");
    std::fs::create_dir_all(&fdir).unwrap();
    let mut t = T::new();
    g.vit(&mut t, "trunk", dim, 12);
    let hd = 16usize;
    for i in 0..4 {
        g.ln(&mut t, &format!("head.tap_norms.{i}"), dim);
    }
    g.put(&mut t, "head.proj.weight", &[hd, 4 * dim], 0.1);
    g.put(&mut t, "head.proj.bias", &[hd], 0.1);
    g.put(&mut t, "head.query", &[1, 1, hd], 0.5);
    g.put(&mut t, "head.prefix_embed", &[1, 5, hd], 0.5);
    for i in 0..2 {
        let b = format!("head.blocks.{i}");
        g.ln(&mut t, &format!("{b}.norm1"), hd);
        g.ln(&mut t, &format!("{b}.norm2"), hd);
        g.put(&mut t, &format!("{b}.attn.qkv.weight"), &[3 * hd, hd], 0.3);
        g.put(&mut t, &format!("{b}.attn.qkv.bias"), &[3 * hd], 0.1);
        g.put(&mut t, &format!("{b}.attn.proj.weight"), &[hd, hd], 0.3);
        g.put(&mut t, &format!("{b}.attn.proj.bias"), &[hd], 0.1);
        g.put(&mut t, &format!("{b}.mlp.fc1.weight"), &[4 * hd, hd], 0.3);
        g.put(&mut t, &format!("{b}.mlp.fc1.bias"), &[4 * hd], 0.1);
        g.put(&mut t, &format!("{b}.mlp.fc2.weight"), &[hd, 4 * hd], 0.3);
        g.put(&mut t, &format!("{b}.mlp.fc2.bias"), &[hd], 0.1);
    }
    g.ln(&mut t, "head.norm", hd);
    g.put(&mut t, "head.out.weight", &[2, hd], 0.3);
    g.put(&mut t, "head.out.bias", &[2], 0.1);
    write_st(&fdir.join("model.safetensors"), &t);
    std::fs::write(fdir.join("config.json"), "{}").unwrap();
}
