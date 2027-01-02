use super::*;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 33
}

const KINDS: [GgmlType; 8] = [
    GgmlType::LM4,
    GgmlType::LM5,
    GgmlType::LM6,
    GgmlType::LM8,
    GgmlType::RTR1,
    GgmlType::RTR2,
    GgmlType::RTR3,
    GgmlType::RTR4,
];

/// The reference's trellis decode (`decode_trellis_np`), literally: the row as 32-bit words with
/// one zero word appended, column c's state at bit `(n - 1 - c) k`.
fn ref_trellis(words: &[u32], n: usize, k: usize) -> Vec<usize> {
    let mut u: Vec<u64> = words.iter().map(|&w| w as u64).collect();
    u.push(0);
    (0..n)
        .map(|c| {
            let bp = (n - 1 - c) * k;
            let (wi, off) = (bp >> 5, bp & 31);
            (((u[wi] | (u[wi + 1] << 32)) >> off) & 4095) as usize
        })
        .collect()
}

/// The reference's Lloyd-Max indices (`unpack_lm_codes_np`).
fn ref_lm(b: &[u8], n: usize, bits: usize) -> Vec<usize> {
    match bits {
        8 => b[..n].iter().map(|&v| v as usize).collect(),
        4 => b[..n / 2].iter().flat_map(|&v| [(v & 15) as usize, (v >> 4) as usize]).collect(),
        6 => b[..n / 4 * 3]
            .chunks(3)
            .flat_map(|t| {
                let v = t[0] as usize | (t[1] as usize) << 8 | (t[2] as usize) << 16;
                [v & 63, (v >> 6) & 63, (v >> 12) & 63, (v >> 18) & 63]
            })
            .collect(),
        5 => {
            let mut u: Vec<u64> = b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as u64).collect();
            u.push(0);
            (0..n)
                .map(|c| {
                    let bp = 5 * c;
                    (((u[bp >> 5] | (u[(bp >> 5) + 1] << 32)) >> (bp & 31)) & 31) as usize
                })
                .collect()
        }
        _ => unreachable!(),
    }
}

#[test]
fn decoders_match_the_reference() {
    let mut s = 7u64;
    for kind in KINDS {
        for n in [128, 256, 512, 2048] {
            let rb = kind.row_bytes(n);
            let row: Vec<u8> = (0..rb).map(|_| lcg(&mut s) as u8).collect();
            let want = if is_trellis(kind) {
                let w: Vec<u32> = row.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                ref_trellis(&w, n, bits(kind))
            } else {
                ref_lm(&row, n, bits(kind))
            };
            let mut got = vec![0usize; n];
            for_each_index(kind, &row, n, |c, i| got[c] = i);
            assert_eq!(got, want, "{kind} n={n}: for_each_index");
            let table: Vec<f32> = (0..table_len(kind)).map(|i| (i as f32 * 0.37).sin()).collect();
            let mut w = vec![0f32; n];
            decode_table(kind, &row, &table, &mut w);
            for c in 0..n {
                assert_eq!(w[c], table[want[c]], "{kind} n={n} c={c}: decode_table");
            }
            let mut codes = vec![0f32; n];
            codes_row(kind, &row, &mut codes);
            assert!(codes.iter().zip(&want).all(|(a, &b)| *a == b as f32));
            let x: Vec<f32> = (0..n).map(|_| (lcg(&mut s) % 2001) as f32 / 1000.0 - 1.0).collect();
            let d = dot_row(kind, &row, &table, &x);
            let r: f64 = (0..n).map(|c| table[want[c]] as f64 * x[c] as f64).sum();
            assert!((d as f64 - r).abs() < 1e-3, "{kind} n={n}: dot {d} vs {r}");
        }
    }
}

/// Decode tiles in their own right, including windows crossing from
/// an earlier trellis column and the 32-weight scalar RTR1 tail.
#[test]
fn column_tiles_match_whole_rows() {
    let mut seed = 153u64;
    let (m, n) = (5, 1056);
    for kind in KINDS {
        let mut codes = PageVec::<u8>::zeroed(m * kind.row_bytes(n));
        for b in codes.iter_mut() {
            *b = lcg(&mut seed) as u8;
        }
        let table: Vec<_> = (0..table_len(kind)).map(|i| i as f32 - 0.125).collect();
        let mat = matrix(kind, codes.into(), &[0.0, -1.5, 0.75, 1.25, 3.0], &table, m, n).unwrap();
        let mut rows = vec![0.0; 3 * n];
        mat.dequantize_rows(1, 4, &mut rows);
        for (k0, k1) in [(0, 256), (32, 64), (96, 608), (512, 1024), (1024, n)] {
            let w = k1 - k0;
            let mut tile = vec![0.0; 3 * w];
            assert!(mat.dequantize_block(1, 4, k0, k1, &mut tile));
            for (a, b) in tile.chunks_exact(w).zip(rows.chunks_exact(n)) {
                assert_eq!(a, &b[k0..k1], "{kind} {k0}..{k1}");
            }
        }
        let mut untouched = [42.0; 96];
        assert!(!mat.dequantize_block(1, 4, 1, 33, &mut untouched));
        assert_eq!(untouched, [42.0; 96]);
    }
}

/// A packed matrix through `run_jobs` (1 to 8 tokens) and the f32 path (`dequantize_rows`)
/// against the dense weight `table[index] * scale`.
#[test]
fn kernels_match_the_dense_weight() {
    let mut s = 11u64;
    for kind in KINDS {
        let (m, n) = (40, 256);
        let codes: Vec<u8> = (0..m * kind.row_bytes(n)).map(|_| lcg(&mut s) as u8).collect();
        let scales: Vec<f32> = (0..m).map(|r| 0.5 + r as f32 / 64.0).collect();
        let table: Vec<f32> = (0..table_len(kind)).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
        let mut pv = PageVec::<u8>::zeroed(codes.len());
        pv.copy_from_slice(&codes);
        let mat = matrix(kind, pv.into(), &scales, &table, m, n).unwrap();
        let mut dense = vec![0f32; m * n];
        mat.dequantize_rows(0, m, &mut dense);
        for r in 0..m {
            let mut want = vec![0f32; n];
            for_each_index(kind, mat.row(r), n, |c, i| want[c] = table[i] * scales[r]);
            assert_eq!(&dense[r * n..(r + 1) * n], &want[..], "{kind} row {r}");
        }
        for t in [1, 3, 8] {
            let x: Vec<f32> = (0..t * n).map(|_| (lcg(&mut s) % 2001) as f32 / 1000.0 - 1.0).collect();
            let mut y = vec![0f32; t * m];
            matmul_multi(&mut [(&mat, &mut y[..])], &x, t);
            for c in 0..t {
                for r in 0..m {
                    let want: f64 = (0..n).map(|i| dense[r * n + i] as f64 * x[c * n + i] as f64).sum();
                    assert!((y[c * m + r] as f64 - want).abs() < 2e-3, "{kind} t={t} token {c} row {r}");
                }
            }
        }
    }
}

#[test]
fn nvfp4r_decodes_as_the_reference() {
    // E4M3: 0x38 = 1.0, 0x40 = 2.0, 0x7F (NaN) reads as 0, a subnormal.
    assert_eq!(e4m3(0x38), 1.0);
    assert_eq!(e4m3(0x40), 2.0);
    assert_eq!(e4m3(0xB8), -1.0);
    assert_eq!(e4m3(0x7F), 0.0);
    assert_eq!(e4m3(0x01), 2f32.powi(-9));
    // One row of 16: codes 0x21 -> 0.5 (low nibble first) then 1.0.
    let codes = [0x21u8; 8];
    let w = nvfp4r_f32(&codes, &[0x40], 0.5, Some(&[3.0]), 1, 16).unwrap();
    let v: Vec<f32> = w.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    assert_eq!(v[0], 0.5 * 2.0 * 0.5 * 3.0);
    assert_eq!(v[1], 1.0 * 2.0 * 0.5 * 3.0);
}

#[test]
fn signs_unpack_little_endian() {
    assert_eq!(signs_bits(&[0b0000_0101], 4), vec![1.0, -1.0, 1.0, -1.0]);
    assert_eq!(signs_i8(&[1, 255, 1]), vec![1.0, -1.0, 1.0]);
}

// ----------------------------------------------------------------------------- a tiny pack

/// Little-endian bytes of f32 values.
fn f32b(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f16b(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()).collect()
}

/// f32 values rounded through f16 (the stored row scales).
fn f16r(v: &[f32]) -> Vec<f32> {
    v.iter().map(|x| half::f16::from_f32(*x).to_f32()).collect()
}

fn i8b(v: &[f32]) -> Vec<u8> {
    v.iter().map(|&s| if s < 0.0 { 0xFFu8 } else { 1 }).collect()
}

fn bitsb(v: &[f32]) -> Vec<u8> {
    let mut b = vec![0u8; v.len().div_ceil(8)];
    for (i, &s) in v.iter().enumerate() {
        if s > 0.0 {
            b[i / 8] |= 1 << (i % 8);
        }
    }
    b
}

/// A safetensors file of `(name, dtype, shape, bytes)`.
fn st_write(path: &Path, list: Vec<(String, &str, Vec<usize>, Vec<u8>)>) {
    let mut head = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in list {
        let s = data.len();
        data.extend(bytes);
        head.insert(
            name,
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [s, data.len()]}),
        );
    }
    let mut h = serde_json::Value::Object(head).to_string();
    while !h.len().is_multiple_of(8) {
        h.push(' ');
    }
    let mut f = (h.len() as u64).to_le_bytes().to_vec();
    f.extend_from_slice(h.as_bytes());
    f.extend(data);
    std::fs::write(path, f).unwrap();
}

struct Rng(u64);

impl Rng {
    fn u(&mut self) -> u64 {
        lcg(&mut self.0)
    }
    /// Uniform in [-1, 1).
    fn f(&mut self) -> f32 {
        (self.u() % 2_000_001) as f32 / 1e6 - 1.0
    }
    fn signs(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| if self.u() & 1 == 1 { 1.0 } else { -1.0 }).collect()
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.u() as u8).collect()
    }
}

/// The tables of the tiny pack: levels in [-1.5, 1.5].
fn tiny_table(kind: GgmlType) -> Vec<f32> {
    let n = table_len(kind);
    (0..n).map(|i| ((i * 2654435761) % 3001) as f32 / 1000.0 - 1.5).collect()
}

const PACK_KINDS: [(&str, GgmlType); 8] = [
    ("lm4", GgmlType::LM4),
    ("lm5", GgmlType::LM5),
    ("lm6", GgmlType::LM6),
    ("lm8", GgmlType::LM8),
    ("rtr1", GgmlType::RTR1),
    ("rtr2", GgmlType::RTR2),
    ("rtr3", GgmlType::RTR3),
    ("rtr4", GgmlType::RTR4),
];

/// Random codes of a `[m, n]` matrix of `kind` with row scales of about `s`: (codes, f16-rounded
/// scales, the decoded `Q` (`[m, n]`, still rotated)).
fn random_codes(r: &mut Rng, kind: GgmlType, m: usize, n: usize, s: f32) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let codes = r.bytes(m * kind.row_bytes(n));
    let sc = f16r(&(0..m).map(|_| s * (0.75 + 0.25 * r.f())).collect::<Vec<_>>());
    let table = tiny_table(kind);
    let mut q = vec![0f32; m * n];
    for i in 0..m {
        decode_row(
            kind,
            &codes[i * kind.row_bytes(n)..(i + 1) * kind.row_bytes(n)],
            sc[i],
            &table,
            &mut q[i * n..(i + 1) * n],
        );
    }
    (codes, sc, q)
}

/// The dense weight `W` (`[m, n]`, `y = W x`) of rows `q` behind the input rotation `fin` and,
/// for experts, the output rotation `fout`: `W = U_out Q A_in`.
fn effective(q: &[f32], m: usize, n: usize, fin: &Fold, fout: Option<&Fold>) -> Vec<f32> {
    let mut w = vec![0f32; m * n];
    let mut e = vec![0f32; n];
    let mut col = vec![0f32; n];
    for j in 0..n {
        e.fill(0.0);
        e[j] = 1.0;
        fin.apply(&e, n, &mut col);
        let mut y: Vec<f32> = (0..m).map(|i| crate::kernels::dot(&q[i * n..(i + 1) * n], &col)).collect();
        if let Some(f) = fout {
            f.unfold(&mut y);
        }
        for i in 0..m {
            w[i * n + j] = y[i];
        }
    }
    w
}

/// Writes a tiny LookAtMyQuant pack at `dir` from [`crate::qwen::tiny::write_qwen4`]'s model, and
/// at `twin` the same model as a transformers checkpoint holding the pack's effective weights
/// (in f32): every packed format among the linears, an nvfp4r one with a row scale, rank-4
/// adapters, bucketed embedding and head, a bucketed n-gram table over blocks of 512 rows, and
/// experts 0-1 of each layer in memory with 2-3 in `layer_XX_cold.bin` (`split`) or all four
/// in memory.
fn write_tiny_pack(dir: &Path, twin: &Path, split: bool) {
    write_tiny_pack_with_nv(dir, twin, split, (false, true));
}

fn write_tiny_pack_with_nv(dir: &Path, twin: &Path, split: bool, (nv_gu, nv_dn): (bool, bool)) {
    let dense = dir.with_extension("dense");
    crate::qwen::tiny::write_qwen4(&dense, false).unwrap();
    let files = ModelFiles::open(&dense, true).unwrap();
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dense.join("config.json")).unwrap()).unwrap();
    let tc = &cfg["text_config"];
    let u = |k: &str| tc[k].as_u64().unwrap() as usize;
    let (h, hc, lr, ne, mi) = (
        u("hidden_size"),
        u("hc_count"),
        u("hc_lowrank"),
        u("num_experts"),
        u("moe_intermediate_size"),
    );
    let types: Vec<String> = tc["layer_types"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let w = hc * h;
    for d in [dir, twin] {
        std::fs::create_dir_all(d).unwrap();
        std::fs::write(d.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        let comp = dense.join(crate::engine::COMPAT_TOKENIZER_DIR);
        std::fs::copy(comp.join("tokenizer.json"), d.join("tokenizer.json")).unwrap();
        std::fs::copy(dense.join("generation_config.json"), d.join("generation_config.json")).unwrap();
    }
    let mut r = Rng(0x5eed + split as u64);
    // The twin starts as the dense checkpoint (f32), its packed weights replaced below.
    let mut tw: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut raw: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    for name in files.names() {
        let info = files.info(name).unwrap();
        if info.dtype == "I64" {
            raw.push((name.clone(), "I64", info.shape.clone(), files.bytes(name).unwrap().to_vec()));
        } else {
            tw.push((name.clone(), info.shape.clone(), files.f32(name).unwrap()));
        }
    }
    let set = |tw: &mut Vec<(String, Vec<usize>, Vec<f32>)>, name: &str, v: Vec<f32>| {
        let e = tw.iter_mut().find(|e| e.0 == name).unwrap_or_else(|| panic!("no {name}"));
        assert_eq!(e.2.len(), v.len(), "{name}");
        e.2 = v;
    };
    let get = |name: &str| files.f32(name).unwrap();
    let lm = "model.language_model.";
    // Steering: the dense model's small tensors under their names (packed weights left out).
    let mut steer: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut packed_names: Vec<String> = Vec::new();
    let mut kind_i = 0usize;
    for (l, ty) in types.iter().enumerate() {
        let p = format!("{lm}layers.{l}.");
        let mut subs: Vec<(String, usize, usize)> = Vec::new();
        for m in ["attn_hyper_connection.", "mlp_hyper_connection."] {
            subs.push((format!("{m}input_mix_weight_down"), lr, w));
            subs.push((format!("{m}input_mix_weight_up"), w, lr));
        }
        if ty == "full_attention" {
            let (nh, kv, hd) = (u("num_attention_heads"), u("num_key_value_heads"), u("head_dim"));
            subs.push(("self_attn.q_proj".into(), 2 * nh * hd, h));
            subs.push(("self_attn.k_proj".into(), kv * hd, h));
            subs.push(("self_attn.v_proj".into(), kv * hd, h));
            subs.push(("self_attn.o_proj".into(), h, nh * hd));
        } else {
            let (nk, nv, dk, dv) = (
                u("linear_num_key_heads"),
                u("linear_num_value_heads"),
                u("linear_key_head_dim"),
                u("linear_value_head_dim"),
            );
            subs.push(("linear_attn.in_proj_qkv".into(), 2 * nk * dk + nv * dv, h));
            subs.push(("linear_attn.in_proj_z".into(), nv * dv, h));
            subs.push(("linear_attn.out_proj".into(), h, nv * dv));
        }
        for (n, o, i) in [("gate", mi, h), ("up", mi, h), ("down", h, mi)] {
            subs.push((format!("mlp.shared_expert.{n}_proj"), o, i));
        }
        if l == 1 {
            subs.push(("ple.key_proj".into(), w, u("ple_embed_dim")));
            subs.push(("ple.value_proj".into(), h, u("ple_embed_dim")));
        }
        let mut lt: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut linears = serde_json::Map::new();
        for (sub, m, n) in subs {
            let full = format!("{p}{sub}.weight");
            packed_names.push(full.clone());
            let pre = format!("lin.{sub}.");
            // One nvfp4r linear with a row scale (as the published split's layer 1 shared gate).
            let nv4 = l == 1 && sub == "mlp.shared_expert.gate_proj";
            let row_scale: Option<Vec<f32>> =
                (nv4 || (l == 0 && sub == "linear_attn.in_proj_z")).then(|| f16r(&(0..m).map(|_| 1.0 + 0.25 * r.f()).collect::<Vec<_>>()));
            let s = 1.0 / (n as f32).sqrt();
            let mut weff = if nv4 {
                let codes = r.bytes(m * n / 2);
                // Positive E4M3 block scales near 1/8 .. 1/2.
                let bs: Vec<u8> = (0..m * n / 16).map(|_| 0x28 + (r.u() % 16) as u8).collect();
                let outer = 0.5 * s;
                let sb = r.signs(16);
                let q = nvfp4r_f32(&codes, &bs, outer, row_scale.as_deref(), m, n).unwrap();
                let q: Vec<f32> = q.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                let f = Fold {
                    block: 16,
                    signs: sb.iter().cycle().take(n).copied().collect(),
                    perm: None,
                    regular: false,
                };
                lt.push((format!("{pre}codes"), "U8", vec![m, n / 2], codes));
                lt.push((format!("{pre}block_scales"), "U8", vec![m, n / 16], bs));
                lt.push((format!("{pre}outer"), "F32", vec![1], f32b(&[outer])));
                lt.push((format!("{pre}s_blk"), "I8", vec![16], i8b(&sb)));
                linears.insert(sub.clone(), serde_json::json!({"fmt": "nvfp4r", "shape": [m, n], "out_rot": false}));
                effective(&q, m, n, &f, None)
            } else {
                let (fmt, kind) = PACK_KINDS[kind_i % PACK_KINDS.len()];
                kind_i += 1;
                let (codes, sc, _) = random_codes(&mut r, kind, m, n, 0.8 * s);
                // The loader multiplies the stored scales by the row scale before decoding.
                let eff_sc: Vec<f32> = match &row_scale {
                    Some(rs) => sc.iter().zip(rs).map(|(a, b)| a * b).collect(),
                    None => sc.clone(),
                };
                let table = tiny_table(kind);
                let mut q = vec![0f32; m * n];
                for i in 0..m {
                    decode_row(
                        kind,
                        &codes[i * kind.row_bytes(n)..(i + 1) * kind.row_bytes(n)],
                        eff_sc[i],
                        &table,
                        &mut q[i * n..(i + 1) * n],
                    );
                }
                let si = r.signs(n);
                lt.push((format!("{pre}codes"), "U8", vec![m, kind.row_bytes(n)], codes));
                lt.push((format!("{pre}scales"), "F16", vec![m], f16b(&sc)));
                lt.push((format!("{pre}s_in"), "I8", vec![n], i8b(&si)));
                linears.insert(sub.clone(), serde_json::json!({"fmt": fmt, "shape": [m, n], "out_rot": false}));
                effective(&q, m, n, &fold(si), None)
            };
            if let Some(rs) = &row_scale {
                steer.push((format!("stage4_row_scale.{l}.{sub}"), "F16", vec![m], f16b(rs)));
            }
            // A rank-4 adapter on the attention and shared-expert linears.
            if sub.starts_with("self_attn.") || sub.starts_with("linear_attn.") || sub.starts_with("mlp.shared_expert.up") {
                let rk = 4;
                let a = f16r(&(0..rk * n).map(|_| 0.3 * s * r.f()).collect::<Vec<_>>());
                let b = f16r(&(0..m * rk).map(|_| 0.3 * r.f()).collect::<Vec<_>>());
                for i in 0..m {
                    for j in 0..n {
                        weff[i * n + j] += (0..rk).map(|k| b[i * rk + k] * a[k * n + j]).sum::<f32>();
                    }
                }
                steer.push((format!("lora.{l}.{sub}.A"), "F16", vec![rk, n], f16b(&a)));
                steer.push((format!("lora.{l}.{sub}.B"), "F16", vec![m, rk], f16b(&b)));
            }
            set(&mut tw, &full, weff);
        }
        // Experts: gate/up rtr2 or rtr3 (expert 1: nvfp4r), down rtr2 or rtr4 (expert 3: nvfp4r);
        // 0-1 hot, 2-3 cold when split.
        let gu_in = r.signs(h);
        lt.push(("exp.gu.s_in".into(), "I8", vec![h], i8b(&gu_in)));
        let gu_fold = fold(gu_in);
        let gfmt = |e: usize| {
            if e == 1 || (e == 3 && nv_gu) {
                ("nvfp4r", GgmlType::RTR2, 8u8)
            } else if e.is_multiple_of(2) {
                ("rtr2", GgmlType::RTR2, 1u8)
            } else {
                ("rtr3", GgmlType::RTR3, 2u8)
            }
        };
        let dfmt = |e: usize| {
            if e == 3 && nv_dn {
                ("nvfp4r", GgmlType::RTR2, 8u8)
            } else if e < 2 {
                ("rtr2", GgmlType::RTR2, 1u8)
            } else {
                ("rtr4", GgmlType::RTR4, 3u8)
            }
        };
        let hot = |e: usize| !split || e < 2;
        let mut tw_gu = vec![0f32; ne * 2 * mi * h];
        let mut tw_dn = vec![0f32; ne * h * mi];
        type SideParts = Vec<(&'static str, &'static str, Vec<u8>)>;
        // Per expert: gate/up and down parts as the cold file orders them.
        let mut parts: Vec<(SideParts, SideParts)> = Vec::new();
        // An nvfp4r side: its parts and effective weight (no Hadamard rotations around it, its
        // own of 16).
        let nv = |r: &mut Rng, m: usize, n: usize| -> (SideParts, Vec<f32>) {
            let codes = r.bytes(m * n / 2);
            let bs: Vec<u8> = (0..m * n / 16).map(|_| 0x28 + (r.u() % 16) as u8).collect();
            let outer = 0.5 / (n as f32).sqrt();
            let sb = r.signs(16);
            let q = nvfp4r_f32(&codes, &bs, outer, None, m, n).unwrap();
            let q: Vec<f32> = q.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            let f = Fold {
                block: 16,
                signs: sb.iter().cycle().take(n).copied().collect(),
                perm: None,
                regular: false,
            };
            let w = effective(&q, m, n, &f, None);
            (
                vec![
                    ("codes", "uint8", codes),
                    ("block_scales", "uint8", bs),
                    ("outer", "float32", f32b(&[outer])),
                    ("s_blk", "int8", i8b(&sb)),
                ],
                w,
            )
        };
        for e in 0..ne {
            let (gf, gk, _) = gfmt(e);
            let (df, dk, _) = dfmt(e);
            let (gp, gw) = if gf == "nvfp4r" {
                nv(&mut r, 2 * mi, h)
            } else {
                let (gc, gs, gq) = random_codes(&mut r, gk, 2 * mi, h, 0.8 / (h as f32).sqrt());
                let g_out = r.signs(2 * mi);
                let w = effective(&gq, 2 * mi, h, &gu_fold, Some(&fold(g_out.clone())));
                (
                    vec![
                        ("codes", "int32", gc),
                        ("scales", "float16", f16b(&gs)),
                        ("s_out_bits", "uint8", bitsb(&g_out)),
                    ],
                    w,
                )
            };
            let (dp, dw) = if df == "nvfp4r" {
                nv(&mut r, h, mi)
            } else {
                let (dc, ds, dq) = random_codes(&mut r, dk, h, mi, 0.8 / (mi as f32).sqrt());
                let (d_in, d_out) = (r.signs(mi), r.signs(h));
                let w = effective(&dq, h, mi, &fold(d_in.clone()), Some(&fold(d_out.clone())));
                (
                    vec![
                        ("codes", "int32", dc),
                        ("scales", "float16", f16b(&ds)),
                        ("s_in_bits", "uint8", bitsb(&d_in)),
                        ("s_out_bits", "uint8", bitsb(&d_out)),
                    ],
                    w,
                )
            };
            tw_gu[e * 2 * mi * h..(e + 1) * 2 * mi * h].copy_from_slice(&gw);
            tw_dn[e * h * mi..(e + 1) * h * mi].copy_from_slice(&dw);
            parts.push((gp, dp));
        }
        set(&mut tw, &format!("{p}mlp.experts.gate_up_proj"), tw_gu);
        set(&mut tw, &format!("{p}mlp.experts.down_proj"), tw_dn);
        let fmt_ids: (Vec<u8>, Vec<u8>) = ((0..ne).map(|e| gfmt(e).2).collect(), (0..ne).map(|e| dfmt(e).2).collect());
        let mut slots = (vec![-1i32; ne], vec![-1i32; ne]);
        for (si, side) in ["gu", "dn"].iter().enumerate() {
            let mut by_fmt: Vec<(&str, Vec<usize>)> = Vec::new();
            for e in (0..ne).filter(|&e| hot(e)) {
                let f = if si == 0 { gfmt(e).0 } else { dfmt(e).0 };
                match by_fmt.iter_mut().find(|x| x.0 == f) {
                    Some(x) => x.1.push(e),
                    None => by_fmt.push((f, vec![e])),
                }
            }
            for (f, es) in &by_fmt {
                let (m, n) = if si == 0 { (2 * mi, h) } else { (h, mi) };
                let mut cat: [Vec<u8>; 4] = Default::default();
                for (slot, &e) in es.iter().enumerate() {
                    if si == 0 {
                        slots.0[e] = slot as i32;
                    } else {
                        slots.1[e] = slot as i32;
                    }
                    let pv = if si == 0 { &parts[e].0 } else { &parts[e].1 };
                    for (k, (_, _, b)) in pv.iter().enumerate() {
                        cat[k].extend_from_slice(b);
                    }
                }
                let ns = es.len();
                let pre = format!("exp.{side}.{f}.");
                if *f == "nvfp4r" {
                    lt.push((format!("{pre}codes"), "U8", vec![ns, m, n / 2], std::mem::take(&mut cat[0])));
                    lt.push((format!("{pre}block_scales"), "U8", vec![ns, m, n / 16], std::mem::take(&mut cat[1])));
                    lt.push((format!("{pre}outer"), "F32", vec![ns], std::mem::take(&mut cat[2])));
                    lt.push((format!("{pre}s_blk"), "I8", vec![ns, 16], std::mem::take(&mut cat[3])));
                    continue;
                }
                let kind = kind_of(f).unwrap();
                lt.push((
                    format!("{pre}codes"),
                    "U8",
                    vec![ns, m, kind.row_bytes(n)],
                    std::mem::take(&mut cat[0]),
                ));
                lt.push((format!("{pre}scales"), "F16", vec![ns, m], std::mem::take(&mut cat[1])));
                if si == 0 {
                    lt.push((format!("{pre}s_out_bits"), "U8", vec![ns, m / 8], std::mem::take(&mut cat[2])));
                } else {
                    lt.push((format!("{pre}s_in_bits"), "U8", vec![ns, n / 8], std::mem::take(&mut cat[2])));
                    lt.push((format!("{pre}s_out_bits"), "U8", vec![ns, m / 8], std::mem::take(&mut cat[3])));
                }
                lt.push((
                    format!("{pre}eids"),
                    "I32",
                    vec![ns],
                    es.iter().flat_map(|&e| (e as i32).to_le_bytes()).collect(),
                ));
            }
        }
        lt.push(("exp.gu.fmt".into(), "U8", vec![ne], fmt_ids.0.clone()));
        lt.push(("exp.dn.fmt".into(), "U8", vec![ne], fmt_ids.1.clone()));
        let i32b = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let slot_key = if split { "hot_slot" } else { "slot" };
        lt.push((format!("exp.gu.{slot_key}"), "I32", vec![ne], i32b(&slots.0)));
        lt.push((format!("exp.dn.{slot_key}"), "I32", vec![ne], i32b(&slots.1)));
        // The cold file: 4096-aligned entries.
        let mut cold = Vec::new();
        let mut index = serde_json::Map::new();
        for e in (0..ne).filter(|&e| !hot(e)) {
            let off = cold.len();
            let mut plist = Vec::new();
            for (side, pv) in [("gu", &parts[e].0), ("dn", &parts[e].1)] {
                for (name, dt, b) in pv {
                    plist.push(serde_json::json!({"side": side, "name": name, "dtype": dt, "shape": [b.len()], "nbytes": b.len()}));
                    cold.extend_from_slice(b);
                }
            }
            let nb = cold.len() - off;
            cold.resize(cold.len().next_multiple_of(4096), 0);
            index.insert(
                e.to_string(),
                serde_json::json!({"offset": off, "nbytes": nb, "gu_fmt": gfmt(e).0, "dn_fmt": dfmt(e).0, "parts": plist}),
            );
        }
        let mut gu_formats = serde_json::Map::new();
        let mut dn_formats = serde_json::Map::new();
        for e in 0..ne {
            let rot = |f: &str| f != "nvfp4r";
            gu_formats.insert(gfmt(e).0.into(), serde_json::json!({"count": 1, "out_rot": rot(gfmt(e).0)}));
            dn_formats.insert(dfmt(e).0.into(), serde_json::json!({"count": 1, "out_rot": rot(dfmt(e).0)}));
        }
        let mut exp = serde_json::json!({
            "num_experts": ne, "hidden_size": h, "intermediate_size": mi,
            "gu_formats": gu_formats, "dn_formats": dn_formats,
        });
        if split {
            std::fs::write(dir.join(format!("layer_{l:02}_cold.bin")), &cold).unwrap();
            exp["cold_file"] = format!("layer_{l:02}_cold.bin").into();
            exp["cold_index"] = index.into();
        }
        let meta = serde_json::json!({"layer_idx": l, "is_split": split, "linears": linears, "experts": exp});
        std::fs::write(dir.join(format!("layer_{l:02}_meta.json")), serde_json::to_vec(&meta).unwrap()).unwrap();
        st_write(&dir.join(format!("layer_{l:02}_packed.safetensors")), lt);
        // The routers: the checkpoint's as `stock`, another for `fast`.
        let router = get(&format!("{p}mlp.gate.weight"));
        steer.push((format!("split.routers.stock.layer_{l:02}"), "F32", vec![ne, h], f32b(&router)));
        let other: Vec<f32> = router.iter().map(|_| r.f()).collect();
        steer.push((format!("split.routers.fast.layer_{l:02}"), "F32", vec![ne, h], f32b(&other)));
    }
    // Embedding and head: rows in three buckets (bf16, lm8, rtr3).
    let vocab = u("vocab_size");
    for (stem, name) in [
        ("embed", format!("{lm}embed_tokens.weight")),
        ("head", "lm_head.weight".to_string()),
    ] {
        let bucket = |row: usize| {
            if row < 8 {
                0
            } else if row.is_multiple_of(3) {
                1
            } else {
                2
            }
        };
        let mut list: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut twin_rows = vec![0f32; vocab * h];
        let dense_rows = get(&name);
        let mut metab = Vec::new();
        let mut local = vec![0i32; vocab];
        for (k, fmt) in ["fp16", "lm8", "rtr3"].iter().enumerate() {
            let rows: Vec<usize> = (0..vocab).filter(|&v| bucket(v) == k).collect();
            for (i, &v) in rows.iter().enumerate() {
                local[v] = i as i32;
            }
            list.push((
                format!("b{k}.rows"),
                "I32",
                vec![rows.len()],
                rows.iter().flat_map(|&v| (v as i32).to_le_bytes()).collect(),
            ));
            if *fmt == "fp16" {
                let mut b = Vec::new();
                for &v in &rows {
                    for &x in &dense_rows[v * h..(v + 1) * h] {
                        let bits = ((x.to_bits() + 0x8000) >> 16) as u16;
                        b.extend_from_slice(&bits.to_le_bytes());
                        twin_rows[v * h..(v + 1) * h].copy_from_slice(&dense_rows[v * h..(v + 1) * h]);
                    }
                }
                list.push((format!("b{k}.dense"), "BF16", vec![rows.len(), h], b));
            } else {
                let kind = kind_of(fmt).unwrap();
                let (codes, sc, q) = random_codes(
                    &mut r,
                    kind,
                    rows.len(),
                    h,
                    if stem == "embed" { 0.6 } else { 1.0 / (h as f32).sqrt() },
                );
                let si = r.signs(h);
                let f = fold(si.clone());
                for (i, &v) in rows.iter().enumerate() {
                    let mut row = q[i * h..(i + 1) * h].to_vec();
                    f.unfold(&mut row);
                    twin_rows[v * h..(v + 1) * h].copy_from_slice(&row);
                }
                list.push((format!("b{k}.codes"), "U8", vec![rows.len(), kind.row_bytes(h)], codes));
                list.push((format!("b{k}.scales"), "F16", vec![rows.len()], f16b(&sc)));
                list.push((format!("b{k}.s_in"), "I8", vec![h], i8b(&si)));
            }
            metab.push(serde_json::json!({"bucket": k, "fmt": fmt, "rows": rows.len()}));
        }
        list.push((
            "row_to_bucket".into(),
            "U8",
            vec![vocab],
            (0..vocab).map(|v| bucket(v) as u8).collect(),
        ));
        list.push((
            "row_to_local".into(),
            "I32",
            vec![vocab],
            local.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ));
        st_write(&dir.join(format!("{stem}_packed.safetensors")), list);
        std::fs::write(
            dir.join(format!("{stem}_meta.json")),
            serde_json::to_vec(&serde_json::json!({"shape": [vocab, h], "buckets": metab})).unwrap(),
        )
        .unwrap();
        set(&mut tw, &name, twin_rows);
    }
    // The n-gram table: buckets lm4 / rtr2 / lm6 over blocks of 512 rows.
    let ep = format!("{lm}layers.1.ple.ple_embedding.");
    let shards: Vec<String> = (0..2).map(|k| format!("{ep}ngram_embedding.shard_{k}.weight")).collect();
    let dim = files.info(&shards[0]).unwrap().shape[1];
    let rows: usize = shards.iter().map(|s| files.info(s).unwrap().shape[0]).sum();
    let block = 512;
    let bfmt = [("lm4", GgmlType::LM4), ("rtr2", GgmlType::RTR2), ("lm6", GgmlType::LM6)];
    let ids: Vec<u8> = (0..rows).map(|_| (r.u() % 3) as u8).collect();
    let mut table_rows = vec![0f32; rows * dim];
    let mut bin = Vec::new();
    let mut ple_meta = Vec::new();
    let mut st = Vec::new();
    for (kb, (fmt, kind)) in bfmt.iter().enumerate() {
        let members: Vec<usize> = (0..rows).filter(|&i| ids[i] as usize == kb).collect();
        let (codes, sc, q) = random_codes(&mut r, *kind, members.len(), dim, 0.5);
        let si = r.signs(dim);
        let f = fold(si.clone());
        let rb = kind.row_bytes(dim);
        let off = bin.len();
        for (i, &v) in members.iter().enumerate() {
            bin.extend_from_slice(&codes[i * rb..(i + 1) * rb]);
            bin.extend_from_slice(&half::f16::from_f32(sc[i]).to_le_bytes());
            let mut row = q[i * dim..(i + 1) * dim].to_vec();
            f.unfold(&mut row);
            table_rows[v * dim..(v + 1) * dim].copy_from_slice(&row);
        }
        st.push((format!("b{kb}.s_in"), "I8", vec![dim], i8b(&si)));
        ple_meta.push(serde_json::json!({"bucket": kb, "fmt": fmt, "rows": members.len(), "row_bytes": rb + 2, "byte_offset": off}));
    }
    let n_blk = rows.div_ceil(block);
    let mut idx = ids.clone();
    for bi in 0..n_blk {
        for kb in 0..bfmt.len() {
            let before = ids[..bi * block].iter().filter(|&&x| x as usize == kb).count() as u32;
            idx.extend_from_slice(&before.to_le_bytes());
        }
    }
    std::fs::write(dir.join("ple_ngram.bin"), &bin).unwrap();
    std::fs::write(dir.join("ple_ngram_index.bin"), &idx).unwrap();
    st_write(&dir.join("ple_ngram_meta.safetensors"), st);
    std::fs::write(
        dir.join("ple_ngram_meta.json"),
        serde_json::to_vec(&serde_json::json!({
            "num_rows": rows, "dim": dim, "block_rows": block, "n_buckets": bfmt.len(), "buckets": ple_meta,
        }))
        .unwrap(),
    )
    .unwrap();
    let half_rows = files.info(&shards[0]).unwrap().shape[0];
    set(&mut tw, &shards[0], table_rows[..half_rows * dim].to_vec());
    set(&mut tw, &shards[1], table_rows[half_rows * dim..].to_vec());
    // Tables, steering, manifest.
    st_write(
        &dir.join("luts.safetensors"),
        PACK_KINDS
            .iter()
            .map(|(f, k)| (f.to_string(), "F32", vec![table_len(*k)], f32b(&tiny_table(*k))))
            .collect(),
    );
    for (name, shape, v) in &tw {
        if !packed_names.contains(name)
            && !name.contains(".experts.")
            && !name.contains("ngram_embedding")
            && !name.starts_with("mtp.")
            && name != "lm_head.weight"
            && !name.ends_with("embed_tokens.weight")
        {
            steer.push((name.clone(), "F32", shape.clone(), f32b(v)));
        }
    }
    steer.extend(raw.iter().cloned());
    st_write(&dir.join("steering.safetensors"), steer);
    let manifest = serde_json::json!({
        "format": if split { "qwen4-packed-1-split" } else { "qwen4-packed-1" },
        "model": "tiny", "router_modes": if split { serde_json::json!(["stock", "fast"]) } else { serde_json::json!([]) },
        "default_router_mode": if split { serde_json::json!("stock") } else { serde_json::Value::Null },
    });
    std::fs::write(dir.join(MANIFEST), serde_json::to_vec(&manifest).unwrap()).unwrap();
    // The twin: f32 tensors (without the MTP layer: the pack has none).
    let mut list: Vec<(String, &str, Vec<usize>, Vec<u8>)> = tw
        .into_iter()
        .filter(|e| !e.0.starts_with("mtp."))
        .map(|(n, s, v)| (n, "F32", s, f32b(&v)))
        .collect();
    list.extend(raw);
    st_write(&twin.join("model.safetensors"), list);
    let _ = std::fs::remove_dir_all(&dense);
}

/// Logits of a prompt in one pass, then of four tokens one at a time.
fn tiny_logits(dir: &Path, mode: Option<&str>) -> Vec<Vec<f32>> {
    let mut files = ModelFiles::open(dir, true).unwrap();
    configure(&mut files, mode, None).unwrap();
    let cfg = crate::config::QwenConfig::load(dir).unwrap();
    let m = crate::qwen::QwenModel::load(cfg, &files, crate::model::Quant::Bf16).unwrap();
    let mut s = m.new_session();
    let prompt: Vec<u32> = b"The lighthouse keeper".iter().map(|&b| b as u32).collect();
    let mut out = vec![m.forward(&mut s, &prompt)];
    for t in *b"a b." {
        out.push(m.forward(&mut s, &[t as u32]));
    }
    out
}

/// The tiny split pack decoding on Metal (`crate::metal::lamq`) against the CPU path: the prompt,
/// then 24 tokens one at a time (the CPU's greedy ones fed to both; past the QSA budget of two
/// blocks of four positions, so the selection runs), with a cold-expert cache of one MB
/// (evictions). Runs with `OXINFER_LAMQ_METAL_TEST=1` only: it installs the Metal backend for the
/// whole test process.
#[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
#[test]
fn tiny_pack_decodes_on_metal() {
    if std::env::var_os("OXINFER_LAMQ_METAL_TEST").is_none() {
        return;
    }
    if !crate::gpu::initialized() {
        crate::gpu::install(
            crate::metal::MetalBackend::new()
                .ok()
                .map(|b| Box::new(b) as Box<dyn crate::gpu::Backend>),
        );
    }
    tiny_pack_gpu_check("metal");
    metal_prompt_with_adapter();
}

/// Larger than the tiny pack so the prompt exceeds Metal's submission
/// threshold. Compare the folded product and its unrotated update against
/// the CPU. A pass counter also catches silently dropping to the host.
#[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
fn metal_prompt_with_adapter() {
    let (t, ni, no, rank) = (83, 2048, 1024, 16);
    let mut r = Rng(92);
    let kind = GgmlType::RTR3;
    let mut codes = PageVec::zeroed(no * kind.row_bytes(ni));
    for c in codes.iter_mut() {
        *c = r.u() as u8;
    }
    let scales: Vec<_> = (0..no).map(|_| r.f() * 0.02).collect();
    let mut l = Lin::gguf(matrix(kind, codes.into(), &scales, &tiny_table(kind), no, ni).unwrap());
    l.fold = Some(fold(r.signs(ni)));
    let a = (0..rank * ni).map(|_| r.f() * 0.02).collect();
    let b: Vec<_> = (0..no * rank).map(|_| r.f() * 0.25).collect();
    l.set_lora(Some(Box::new(crate::lora::LoraDelta::fixed(a, &b, rank, ni, no))));
    let x: Vec<_> = (0..t * ni).map(|_| r.f()).collect();
    let project = || {
        let mut y = vec![0.; t * no];
        crate::model::linear(&l, no, ni, &x, t, &mut y);
        y
    };
    let expected = crate::gpu::on_cpu(project);
    let passes = crate::gpu::metal_passes();
    let got = project();
    assert!(crate::gpu::metal_passes() > passes);
    for (a, b) in got.iter().zip(expected) {
        assert!((a - b).abs() < 1e-4, "Metal {a}, CPU {b}");
    }
}

/// The tiny split pack on a Metal device that computes something else, and on one that fails
/// its command buffers ([`crate::devcheck::probe`], as `tests/metal_families.rs` has the
/// other families): the load's comparison runs the pack's passes on the device and catches
/// each kind of them wrong; a prompt and twelve steps with any one buffer failed give the
/// clean run's tokens, or the named error. Runs with `OXINFER_METAL_FAMILY_TEST=1` only
/// (`cargo test --lib metal_family`): it installs the Metal backend for the whole test
/// process.
#[cfg(all(feature = "gpu", target_os = "macos", target_arch = "aarch64"))]
#[test]
fn metal_family_lamq() {
    use crate::devcheck::probe;
    if std::env::var_os("OXINFER_METAL_FAMILY_TEST").is_none() {
        return;
    }
    let _one = probe::ONE.lock().unwrap_or_else(|e| e.into_inner());
    if !crate::gpu::initialized() {
        crate::gpu::install(
            crate::metal::MetalBackend::new()
                .ok()
                .map(|b| Box::new(b) as Box<dyn crate::gpu::Backend>),
        );
    }
    let base = crate::testdir::path("lamq-metal-family");
    let (split, twin) = (base.join("split"), base.join("twin"));
    write_tiny_pack(&split, &twin, true);
    let mut files = ModelFiles::open(&split, true).unwrap();
    configure(&mut files, None, Some(1)).unwrap();
    let cfg = crate::config::QwenConfig::load(&split).unwrap();
    let m = crate::qwen::QwenModel::load(cfg, &files, crate::model::Quant::Bf16).unwrap();
    let ids: Vec<u32> = b"The lighthouse keeper climbs the stairs at dusk, as every evening."
        .iter()
        .map(|&b| b as u32)
        .collect();
    let w = probe::wrong_model("LookAtMyQuant tiny pack", &m, &ids).expect("no Metal decode plan for the tiny pack");
    // (The prompt of a pack is the host's pass with the experts' sums from the device: wrong
    // sums alone move the tiny pack's flat distributions by 0.05 nats, under the tolerance,
    // where the real pack's move by 9.9 (Qwen4-35B-A3B LookAtMyQuant 3.5, `oxinfer doctor`
    // on an M3 Ultra). Held to here: the steps and the rows, and that the prompt differs.)
    for (k, has, caught, nats) in &w.kinds {
        match *k {
            "prompt" => assert!(*has && *nats > 0.01, "{w:?}"),
            _ => assert!(!has || *caught, "a fault in the {k} passes alone is not caught: {w:?}"),
        }
    }
    assert!(w.kinds[1].1, "{w:?}");
    let mut run = || -> anyhow::Result<probe::Steps> {
        let mut s = m.new_session();
        let mut l = m.forward(&mut s, &ids[..40]);
        let mut out = Vec::new();
        for _ in 0..12 {
            let t = crate::sampler::argmax(&l);
            out.push((t, vec![(t, l[t as usize])]));
            l = m.forward(&mut s, &[t]);
        }
        Ok(out)
    };
    let got = probe::failed_passes("LookAtMyQuant tiny pack", &mut run, 40, None);
    assert!(got.buffers > 0, "{got:?}");
    let _ = std::fs::remove_dir_all(&base);
}

/// [`tiny_pack_decodes_on_metal`] on CUDA: runs with `OXINFER_LAMQ_CUDA_TEST=1` only (it
/// installs the CUDA backend for the whole test process).
#[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
#[test]
fn tiny_pack_decodes_on_cuda() {
    if std::env::var_os("OXINFER_LAMQ_CUDA_TEST").is_none() {
        return;
    }
    // A larger test selection can include CPU-only loads and other
    // users of the routing counters. Install CUDA only in the child.
    const CHILD: &str = "OXINFER_LAMQ_CUDA_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "lamq::tests::tiny_pack_decodes_on_cuda", "--nocapture"])
            .env(CHILD, "1")
            // The fewest slots possible, to exercise evictions.
            .env("OXINFER_LAMQ_GPU_CACHE_MB", "0")
            .env("OXINFER_LAMQ_GPU_PROMPT", "1")
            .env("OXINFER_LAMQ_GPU_DENSE", "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        eprintln!("{stdout}{}", String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && stdout.contains("1 passed"), "isolated CUDA test failed");
        return;
    }
    if !crate::gpu::initialized() {
        let plat = crate::platform::detect();
        let g = plat.gpus.iter().find(|g| g.kind == crate::platform::GpuKind::Cuda);
        crate::gpu::install(
            g.and_then(|g| crate::cuda::CudaBackend::new(g.index).ok())
                .map(|b| Box::new(b) as Box<dyn crate::gpu::Backend>),
        );
    }
    tiny_pack_gpu_check("cuda");
}

/// The tiny pack decoded on the installed GPU backend against the CPU path, teacher-forced.
#[cfg(all(
    feature = "gpu",
    any(
        all(any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"),
        not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))
    )
))]
fn tiny_pack_gpu_check(dev: &str) {
    assert!(crate::gpu::active().is_some(), "no {dev} device");
    let base = crate::testdir::path(&format!("lamq-{dev}"));
    let (split, twin) = (base.join("split"), base.join("twin"));
    write_tiny_pack(&split, &twin, true);
    let prompt: Vec<u32> = b"The lighthouse keeper".iter().map(|&b| b as u32).collect();
    let run_with = |gpu: bool, toks: &[u32], cache: Option<GpuCache>, host_budget| -> (Vec<Vec<f32>>, Vec<u32>, bool) {
        let go = || {
            let mut files = ModelFiles::open(&split, true).unwrap();
            configure_caches(&mut files, None, host_budget, cache).unwrap();
            let cfg = crate::config::QwenConfig::load(&split).unwrap();
            let m = crate::qwen::QwenModel::load(cfg, &files, crate::model::Quant::Bf16).unwrap();
            let on = m.gpu_decode_available();
            let device = || files.lamq().unwrap().cold().unwrap().stats().device;
            if on {
                assert!(device().bytes > 0 && device().slots > 0);
                if cache == Some(GpuCache::All) {
                    assert_eq!(device().slots, device().preloaded);
                }
                #[cfg(target_os = "macos")]
                if cache.is_none() && files.lamq().unwrap().cold().unwrap().gpu_cache() == GpuCache::Auto {
                    assert_eq!(device().preloaded, 0, "explicit host cache limit");
                }
                #[cfg(target_os = "macos")]
                if let Some(GpuCache::MiB(mb)) = cache {
                    if host_budget.is_some() || mb == 0 {
                        assert_eq!(device().preloaded, 0);
                    }
                    if device().preloaded != 0 {
                        assert_eq!(device().slots, device().preloaded);
                        assert!(device().bytes <= (mb as u64) << 20);
                        assert_eq!(files.lamq().unwrap().cold().unwrap().stats().preload.bytes_read, 0);
                    }
                }
                #[cfg(not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))]
                if crate::cuda::lamq::FORCE_RESIDENT.load(std::sync::atomic::Ordering::Relaxed) {
                    assert_eq!(device().slots, device().preloaded);
                }
            }
            let mut s = m.new_session();
            let mut out = vec![m.forward(&mut s, &prompt)];
            let mut fed = Vec::new();
            for i in 0..24 {
                let t = toks.get(i).copied().unwrap_or_else(|| crate::sampler::argmax(out.last().unwrap()));
                fed.push(t);
                out.push(m.forward(&mut s, &[t]));
            }
            drop((s, m));
            assert_eq!(device(), DeviceCacheStats::default());
            (out, fed, on)
        };
        // (The CPU's sessions on the device's cache precision: `gpu::on_cpu_alike`.)
        if gpu { go() } else { crate::gpu::on_cpu_alike(go) }
    };
    let run = |gpu, toks: &[u32]| run_with(gpu, toks, None, Some(1));
    let (cpu, toks, _) = run(false, &[]);
    let (gpu, _, on) = run(true, &toks);
    // (How far the CPU path moves with its own other summation order: the same positions in
    // one pass.)
    let batch = crate::gpu::on_cpu_alike(|| {
        let mut files = ModelFiles::open(&split, true).unwrap();
        configure(&mut files, None, Some(1)).unwrap();
        let cfg = crate::config::QwenConfig::load(&split).unwrap();
        let m = crate::qwen::QwenModel::load(cfg, &files, crate::model::Quant::Bf16).unwrap();
        let mut s = m.new_session();
        let mut all = prompt.clone();
        all.extend_from_slice(&toks[..12]);
        m.forward(&mut s, &all)
    });
    let dc = cpu[12].iter().zip(&batch).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
    eprintln!("cpu one token at a time vs one pass at step 12: max difference {dc:.2e}");
    assert!(on, "no {dev} decode plan for the tiny pack");
    for (i, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
        assert!(g.iter().all(|v| v.is_finite()), "step {i}: not finite");
        let range = c.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = c.iter().zip(g).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
        eprintln!("step {i}: max |cpu - {dev}| {d:.2e} (range {range:.2})");
        assert!(d <= 2e-3 * range.max(1.0), "step {i}: logits {d} apart (range {range})");
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        // The tiny pack has a hot nvfp4r gate/up and a cold nvfp4r down.
        assert_eq!(crate::metal::lamq::NV_PROMPT_SIDES.load(std::sync::atomic::Ordering::Relaxed), 3);
        // Check the shared buffer, direct mapping when available and
        // automatic policy against demand loading, including nvfp4r and
        // table codes. A numeric host budget excludes direct mappings.
        for (policy, budget) in [
            (GpuCache::All, Some(1)),
            (GpuCache::All, None),
            (GpuCache::Auto, None),
            #[cfg(target_os = "macos")]
            (GpuCache::MiB(0), None),
            #[cfg(target_os = "macos")]
            (GpuCache::MiB(64), None),
            #[cfg(target_os = "macos")]
            (GpuCache::MiB(64), Some(1)),
        ] {
            let (resident, _, on) = run_with(true, &toks, Some(policy), budget);
            assert!(on);
            for (i, (a, b)) in gpu.iter().zip(&resident).enumerate() {
                assert_eq!(a.len(), b.len());
                assert!(
                    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "{policy:?} {budget:?} step {i}"
                );
            }
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))]
    {
        use std::sync::atomic::Ordering::Relaxed;
        // The tiny pack mixes table codes with a hot nvfp4r gate/up and a cold
        // nvfp4r down projection. Both should complete on the GPU in the prompt.
        assert_eq!(crate::cuda::lamq::NV_PROMPT_SIDES.load(Relaxed), 3);

        // The attention projections include rank-four adapters. Exercise
        // both the packed base and the update on the original input.
        assert!(crate::cuda::lamq::DENSE_OPS.load(Relaxed) > 0);
        assert!(crate::cuda::lamq::DENSE_ADAPTERS.load(Relaxed) > 0);

        // Poison the first state after it comes down. The session must be replayed
        // on the host and its next steps must start from the recovered position.
        crate::cuda::lamq::FAIL_STATE_DOWNLOAD.store(true, Relaxed);
        let (recovered, _, on) = run(true, &toks);
        assert!(on && !crate::cuda::lamq::FAIL_STATE_DOWNLOAD.load(Relaxed));
        for (i, (c, g)) in cpu.iter().zip(&recovered).enumerate() {
            let range = c.iter().fold(1f32, |m, v| m.max(v.abs()));
            assert!(
                c.iter().zip(g).all(|(p, q)| (p - q).abs() <= 2e-3 * range),
                "after a partial download at step {i}"
            );
        }

        // Load every cold expert up front. Selecting the descriptors entirely
        // on the GPU must preserve the host's expert reduction order.
        crate::cuda::lamq::FORCE_RESIDENT.store(true, Relaxed);
        let (resident, _, on) = run(true, &toks);
        crate::cuda::lamq::FORCE_RESIDENT.store(false, Relaxed);
        assert!(on);
        assert_eq!(crate::cuda::lamq::RESIDENT_STEPS.load(Relaxed), toks.len());
        for (i, (a, b)) in gpu.iter().zip(&resident).enumerate() {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "resident step {i}");
        }

        // Stop the build just after a weight upload, before the rest of the pack fits.
        // The fallback must release the allocation and restore the simulated card's room.
        let mut files = ModelFiles::open(&split, true).unwrap();
        configure(&mut files, None, Some(1)).unwrap();
        let cfg = crate::config::QwenConfig::load(&split).unwrap();
        crate::cuda::set_card(Some(4 << 30), 0);
        let held = crate::cuda::card_held();
        crate::cuda::card_spike(1);
        let m = crate::qwen::QwenModel::load(cfg, &files, crate::model::Quant::Bf16).unwrap();
        assert!(!m.gpu_decode_available());
        drop(m);
        assert!(crate::cuda::card_made() > 0);
        assert_eq!(crate::cuda::card_held(), held);
        crate::cuda::set_card(None, 0);
    }
    // A second prompt selecting the same experts should hit every slot.
    // The explicit host budget keeps demand loading even if all files fit on Metal.
    {
        let mut files = ModelFiles::open(&split, true).unwrap();
        configure_caches(&mut files, None, Some(1), Some(GpuCache::MiB(64))).unwrap();
        let cfg = crate::config::QwenConfig::load(&split).unwrap();
        let m = crate::qwen::QwenModel::load(cfg, &files, crate::model::Quant::Bf16).unwrap();
        let stats = || files.lamq().unwrap().cold().unwrap().stats();
        assert!(m.gpu_decode_available() && stats().device.slots > 0);
        let before = stats().prompt;
        let _ = m.forward(&mut m.new_session(), &prompt);
        let first = stats().prompt;
        let _ = m.forward(&mut m.new_session(), &prompt);
        let second = stats().prompt;
        let reads = first.misses - before.misses;
        assert!(reads > 0);
        assert_eq!(second.misses, first.misses);
        assert_eq!(second.bytes_read, first.bytes_read);
        assert_eq!(second.hits - first.hits, reads + first.hits - before.hits);
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn routed_inputs_borrow_contiguous_runs_and_pack_sparse_rows() {
    let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let one = expert_rows(&x, 2, &[(2, 0.5)]);
    assert!(matches!(one, Cow::Borrowed(_)));
    assert_eq!(&*one, &[5.0, 6.0]);
    let run = expert_rows(&x, 2, &[(1, 0.2), (2, 0.3), (3, 0.4)]);
    assert!(matches!(run, Cow::Borrowed(_)));
    assert_eq!(&*run, &x[2..]);
    let sparse = expert_rows(&x, 2, &[(0, 0.1), (2, 0.3), (3, 0.4)]);
    assert!(matches!(sparse, Cow::Owned(_)));
    assert_eq!(&*sparse, &[1.0, 2.0, 5.0, 6.0, 7.0, 8.0]);
}

#[test]
fn routed_merge_keeps_expert_order_across_token_chunks() {
    let (h, t) = (16, 11);
    let toks = [
        vec![(0, 0.3), (2, 0.2), (5, 0.7), (8, 0.4), (10, 0.2)],
        vec![(0, 0.6), (4, 0.1), (5, 0.2), (9, 0.5)],
        vec![(5, 0.1)],
        vec![(8, 0.3), (9, 0.2), (10, 0.3)],
    ];
    let rotation = fold((0..h).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect());
    let folds = [Some(&*rotation), None, Some(&*rotation), None];
    let outputs: Vec<Vec<f32>> = toks
        .iter()
        .enumerate()
        .map(|(e, tk)| (0..tk.len() * h).map(|i| (i + e) as f32 * 0.071 - 1.0).collect())
        .collect();
    let mut want = vec![0.127; t * h];
    for ((tk, di), f) in toks.iter().zip(&outputs).zip(folds) {
        for (&(ti, wt), row) in tk.iter().zip(di.chunks(h)) {
            let mut dr = row.to_vec();
            if let Some(f) = f {
                f.unfold(&mut dr);
            }
            for j in 0..h {
                want[ti * h + j] += wt * dr[j];
            }
        }
    }
    for rows in [1, 2, 3, 5, t] {
        let mut got = vec![0.127; t * h];
        merge_expert_rows(&mut got, h, rows, &toks, &outputs, &folds);
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn cold_hit_ratio_counts_only_lookups() {
    let mut stats = ColdStats::default();
    assert_eq!(stats.hit_ratio(), None);
    stats.misses = 3;
    assert_eq!(stats.hit_ratio(), Some(0.));
    stats.hits = 1;
    assert_eq!(stats.hit_ratio(), Some(0.25));
    stats.hits = u64::MAX;
    stats.misses = u64::MAX;
    assert_eq!(stats.hit_ratio(), Some(0.5));
}

#[test]
fn tiny_pack_runs_as_its_dense_twin() {
    let base = crate::testdir::path("lamq-tiny");
    let (whole, split, twin) = (base.join("whole"), base.join("split"), base.join("twin"));
    let twin2 = base.join("twin2");
    write_tiny_pack(&whole, &twin, false);
    write_tiny_pack(&split, &twin2, true);
    {
        let files = ModelFiles::open(&split, false).unwrap();
        let cold = files.lamq().unwrap().cold().unwrap();
        let entry = cold.index[0][&2].nbytes as u64;
        cold.get_many(0, &[(2, 1)], 1).unwrap();
        let first = cold.stats();
        assert_eq!(first.bytes_read, entry);
        assert!(first.cached_bytes >= entry);
        cold.get_many(0, &[(2, 1)], 1).unwrap();
        let repeated = cold.stats();
        assert_eq!((repeated.hits, repeated.misses, repeated.bytes_read), (1, 1, entry));
        assert_eq!(
            repeated.decode,
            ColdTraffic {
                hits: 1,
                misses: 1,
                bytes_read: entry
            }
        );
        assert_eq!(repeated.prompt, ColdTraffic::default());
        cold.get_many(0, &[(2, 2)], 4).unwrap();
        assert_eq!(
            cold.stats().prompt,
            ColdTraffic {
                hits: 1,
                misses: 0,
                bytes_read: 0
            }
        );
        {
            let _guard = independent_rows();
            cold.get_many(0, &[(2, 2)], 4).unwrap();
            assert_eq!(cold.stats().decode.hits, 2);
        }
        assert_eq!(cold.trim(), repeated.cached_bytes);
        assert_eq!(cold.stats().cached_bytes, 0);
    }
    let w = tiny_logits(&whole, None);
    let t = tiny_logits(&twin, None);
    let s = tiny_logits(&split, None);
    let t2 = tiny_logits(&twin2, None);
    let close = |a: &[Vec<f32>], b: &[Vec<f32>], what: &str| {
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(x.iter().all(|v| v.is_finite()), "{what}: step {i} not finite");
            let range = y.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = x.iter().zip(y).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
            let (ax, ay) = (crate::sampler::argmax(x) as usize, crate::sampler::argmax(y) as usize);
            // (The twin's weights load as bf16.)
            assert!(d <= 0.03 * range.max(1.0), "{what}: step {i}: logits {d} apart (range {range})");
            // The same top token unless the twin's two are closer than the logits' difference.
            assert!(ax == ay || (y[ay] - y[ax]).abs() <= 2.0 * d, "{what}: step {i}: argmax {ax} / {ay}");
        }
    };
    close(&w, &t, "whole pack vs twin");
    close(&s, &t2, "split pack vs twin");
    // A split pack's cold experts compute what resident ones do: the same pack with a cache too
    // small for any two experts gives the same bits.
    let small = {
        let mut files = ModelFiles::open(&split, true).unwrap();
        configure(&mut files, None, Some(1)).unwrap();
        files.lamq().unwrap().set_cold_cache(1);
        assert_eq!(files.lamq().unwrap().cold().unwrap().stats().hit_ratio(), None);
        let cfg = crate::config::QwenConfig::load(&split).unwrap();
        let m = crate::qwen::QwenModel::load(cfg, &files, crate::model::Quant::Bf16).unwrap();
        let mut sess = m.new_session();
        let prompt: Vec<u32> = b"The lighthouse keeper".iter().map(|&b| b as u32).collect();
        let l = m.forward(&mut sess, &prompt);
        let st = files.lamq().unwrap().cold().unwrap().stats();
        assert!(st.misses > 0, "no cold expert read");
        assert!(st.bytes_read > 0);
        assert!(st.hit_ratio().is_some_and(|h| (0.0..1.0).contains(&h)));
        assert_eq!(st.budget, 1 << 20);
        l
    };
    assert_eq!(small, s[0], "cold experts through a tiny cache");
    // Another router set routes differently.
    let f = tiny_logits(&split, Some("fast"));
    assert_ne!(f[0], s[0], "router mode fast");
    // A pack without router sets refuses a mode.
    let mut files = ModelFiles::open(&whole, true).unwrap();
    assert!(configure(&mut files, Some("fast"), None).is_err());
    drop(files);
    let _ = std::fs::remove_dir_all(&base);
}

/// The status page reads a live cold store without holding on to the model.
/// Clearing that cache changes only the next load from storage.
#[cfg(feature = "server")]
#[test]
fn cold_experts_on_the_status_page() {
    use crate::server::{Api, ApiRequest, ServerOptions};
    let base = crate::testdir::path("lamq-status");
    let split = base.join("split");
    write_tiny_pack(&split, &base.join("twin"), true);
    let opts = format!(
        "model=tiny={},device=cpu,lookup=0,mtp=0,prompt_cache=none,cold_cache_mb=1",
        split.display()
    );
    let api = Api::new(ServerOptions::from_pairs(&opts).unwrap()).unwrap();
    let cache = || api.status()["models"][0]["cold_experts"].clone();
    assert!(cache().is_null());
    let complete = |text: &str| {
        let body = serde_json::json!({"model":"tiny","prompt":text,"temperature":0,"max_tokens":4});
        let r = api.handle(&ApiRequest::post_json("/v1/completions", &body.to_string())).collect();
        assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    };
    complete("The lighthouse keeper");
    let first = cache();
    let n = |key: &str| first[key].as_u64().unwrap();
    assert!(n("misses") > 0 && n("bytes_read") > 0 && n("host_cached_bytes") > 0);
    assert_eq!(n("host_budget"), 1 << 20);
    for field in ["hits", "misses", "bytes_read"] {
        let phases = ["prompt", "decode", "preload", "prefetch"];
        let total: u64 = phases.iter().map(|phase| first[phase][field].as_u64().unwrap()).sum();
        assert_eq!(n(field), total);
    }
    assert!(first["prompt"]["misses"].as_u64().unwrap() > 0);
    assert!(first["decode"]["hits"].as_u64().unwrap() > 0);
    for key in ["device_bytes", "device_slots", "device_preloaded"] {
        assert_eq!(n(key), 0);
    }
    assert_eq!(
        first["hit_ratio"].as_f64().unwrap(),
        n("hits") as f64 / (n("hits") + n("misses")) as f64
    );
    assert!(api.free_caches(Some("other")).is_err());
    assert_eq!(
        api.free_caches(Some("tiny")).unwrap(),
        n("host_cached_bytes") + n("host_spare_bytes")
    );
    assert_eq!(api.free_caches(None).unwrap(), 0);
    assert_eq!(cache()["host_cached_bytes"], 0);
    assert_eq!(cache()["bytes_read"], n("bytes_read"));
    complete("Another question");
    assert!(cache()["bytes_read"].as_u64().unwrap() > n("bytes_read"));
    assert!(api.unload("tiny").unwrap());
    assert!(cache().is_null());
    drop(api);
    std::fs::remove_dir_all(base).ok();
}

#[test]
fn snapshot_identity_includes_pack_files_beyond_steering() {
    let base = crate::testdir::path("lamq-identity");
    let split = base.join("split");
    write_tiny_pack(&split, &base.join("twin"), true);
    let key = || ModelFiles::open(&split, false).unwrap().snapshot_shards().unwrap();
    let before = key();
    assert_eq!(key(), before);
    for name in [
        "layer_00_packed.safetensors",
        "embed_packed.safetensors",
        "layer_00_cold.bin",
        "ple_ngram.bin",
        "ple_ngram_index.bin",
        MANIFEST,
    ] {
        let file = split.join(name);
        let bytes = std::fs::read(&file).unwrap();
        let mut other = bytes.clone();
        if name == MANIFEST {
            other.push(b' ');
        } else {
            *other.last_mut().unwrap() ^= 1;
        }
        std::fs::write(&file, &other).unwrap();
        assert_ne!(key(), before, "{name}");
        std::fs::write(&file, &bytes).unwrap();
    }
    assert_eq!(key(), before);
    std::fs::remove_dir_all(base).ok();
}

#[test]
fn packed_ngram_gather_reuses_reads_and_checks_slot_collisions() {
    let base = crate::testdir::path("lamq-ple-gather");
    let split = base.join("split");
    write_tiny_pack(&split, &base.join("twin"), true);
    let files = ModelFiles::open(&split, false).unwrap();
    let ple = files.lamq().unwrap().ple().unwrap();
    // Rows 1 and 9 alternate in slot 1. A collision must cause another read.
    let rows = [1, 2, 1, 9, 2, 9, 1, 1];
    let mut out = vec![f32::NAN; rows.len() * ple.dim()];
    ple.gather(&rows, &mut out);
    assert_eq!(ple.reads(), 4);
    let mut expected = vec![0.0; ple.dim()];
    for (row, got) in rows.into_iter().zip(out.chunks_exact(ple.dim())) {
        ple.row(row, &mut expected).unwrap();
        assert_eq!(got, expected);
    }
    std::fs::remove_dir_all(base).ok();
}

/// With less room than one pass, ordinary LRU misses on every visit.
/// Repeated routes survive the cycle, and a changed prompt can replace them.
#[test]
fn cold_cache_preserves_repeated_routes_in_a_small_budget() {
    let base = crate::testdir::path("lamq-frequency");
    let split = base.join("split");
    write_tiny_pack(&split, &base.join("twin"), true);
    let files = ModelFiles::open(&split, false).unwrap();
    let cold = files.lamq().unwrap().cold().unwrap();
    let n = cold.files.len();
    assert!(n >= 3);
    // The pack has experts 2 and 3 of each layer in the cold store.
    // Leave room for one entry (an oversize entry can be used alone).
    cold.cache.lock().unwrap().budget = 1;
    for step in 0..8 {
        for l in 0..n {
            let expert = if l == 0 { 2 } else { 2 + step % 2 };
            cold.get_many(l, &[(expert, 1)], 1).unwrap();
        }
    }
    assert!(cold.stats().hits > 0);
    cold.trim();
    {
        let before = cold.stats().hits;
        let _batch = independent_rows();
        for step in 0..8 {
            for l in 0..n {
                let expert = if l == 0 { 2 } else { 2 + step % 2 };
                cold.get_many(l, &[(expert, 1)], 2).unwrap();
            }
        }
        assert!(cold.stats().hits > before);
    }
    for l in 0..n {
        cold.get_many(l, &[(2, 1), (3, 64)], 64).unwrap();
    }
    {
        let cache = cold.cache.lock().unwrap();
        assert_eq!(cache.map.len(), 1);
        assert_eq!(cache.by_priority.len(), 1);
        assert!(cache.map.keys().all(|&(_, e)| e == 3));
        assert_eq!(cache.recent.len(), 2 * n);
    }
    cold.trim();
    {
        let cache = cold.cache.lock().unwrap();
        assert!(cache.map.is_empty() && cache.by_priority.is_empty() && cache.recent.is_empty());
    }
    drop(files);
    std::fs::remove_dir_all(base).ok();
}

/// If every repeated expert reaches the same cap, a small cache
/// evicts even an expert visited on every pass in layer order.
#[test]
fn cold_cache_breaks_ties_between_frequent_routes() {
    let base = crate::testdir::path("lamq-cache-pressure");
    let split = base.join("split");
    write_tiny_pack(&split, &base.join("twin"), true);
    let files = ModelFiles::open(&split, false).unwrap();
    let cold = files.lamq().unwrap().cold().unwrap();
    cold.cache.lock().unwrap().budget = 1;
    for step in 0..24 {
        let before = cold.stats().hits;
        cold.get_many(0, &[(2, 1)], 1).unwrap();
        if step >= 16 {
            assert_eq!(cold.stats().hits, before + 1, "pass {step}");
        }
        // Other layers visit the same expert two passes out of three.
        let expert = if step % 3 == 0 { 3 } else { 2 };
        for layer in 1..cold.files.len() {
            cold.get_many(layer, &[(expert, 1)], 1).unwrap();
        }
    }
    // The retained entry still ages out when routing changes.
    for _ in 0..16 {
        for layer in 0..cold.files.len() {
            cold.get_many(layer, &[(3, 1)], 1).unwrap();
        }
    }
    {
        let cache = cold.cache.lock().unwrap();
        assert_eq!(cache.map.len(), 1);
        assert!(cache.map.keys().all(|&(_, expert)| expert == 3));
    }
    drop(files);
    std::fs::remove_dir_all(base).ok();
}

#[test]
fn cpu_grouped_experts_preserve_evicted_hits_and_sum_order() {
    let base = crate::testdir::path("lamq-groups");
    let split = base.join("split");
    write_tiny_pack(&split, &base.join("twin"), true);
    crate::gpu::on_cpu(|| {
        let files = ModelFiles::open(&split, false).unwrap();
        let pack = files.lamq().unwrap();
        let experts = pack.experts(0, 4).unwrap();
        let cold = pack.cold().unwrap();
        cold.cache.lock().unwrap().budget = 1;
        // Mix sparse and contiguous routes, repeated IDs, table codes
        // and nvfp4r. Start with a nonzero residual in every output.
        let t = 37;
        let routes: Vec<_> = (0..t)
            .map(|i| {
                let mut row = vec![(2, 0.5), (1, 0.25), (2, 0.75)];
                if i % 2 == 0 {
                    row.push((0, 0.125));
                }
                if i % 16 == 0 {
                    row.push((3, 0.125));
                }
                row
            })
            .collect();
        let x: Vec<f32> = (0..t * experts.h).map(|i| ((i % 89) as f32 - 44.0) * 0.007).collect();
        let mut got = vec![0.127; x.len()];
        let mut expected = got.clone();
        experts.forward_cpu(&x, t, &routes, &mut expected, FREE_BUFFERS);
        assert_ne!(got, expected);

        // The first cold read (expert 2) evicts the only cache entry (3)
        // before the last group uses it. That group must still get a hit.
        cold.trim();
        cold.get_many(0, &[(3, 1)], 1).unwrap();
        let clock = cold.cache.lock().unwrap().clock;
        let before = cold.stats().prompt;
        experts.forward_cpu(&x, t, &routes, &mut got, 1);
        assert!(got.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()));
        let after = cold.stats().prompt;
        assert_eq!((after.hits - before.hits, after.misses - before.misses), (1, 1));
        assert_eq!(after.bytes_read - before.bytes_read, cold.index[0][&2].nbytes as u64);
        let cache = cold.cache.lock().unwrap();
        assert_eq!(cache.clock, clock + 1);
        assert!(cache.map.contains_key(&(0, 2)));
        assert!(!cache.map.contains_key(&(0, 3)));
    });
    std::fs::remove_dir_all(base).unwrap();
}

#[test]
fn repacked_cold_experts_release_the_source_immediately() {
    let root = crate::testdir::path("lamq-nv-buffer");
    for (nv_gu, nv_dn) in [(false, true), (true, false), (true, true)] {
        let base = root.join(format!("{nv_gu}-{nv_dn}"));
        let split = base.join("split");
        write_tiny_pack_with_nv(&split, &base.join("twin"), true, (nv_gu, nv_dn));
        let files = ModelFiles::open(&split, false).unwrap();
        let cold = files.lamq().unwrap().cold().unwrap();
        let raw = cold.index[0][&3].nbytes;
        let first = cold.get_many(0, &[(3, 1)], 1).unwrap();
        let w = &first[0];
        assert_eq!(w.backing.is_none(), nv_gu && nv_dn);
        assert_eq!(cold.stats().cached_bytes, w.bytes as u64);
        assert_eq!(cold.stats().bytes_read, raw as u64);
        let mut scales = 0;
        let mut repacked = 0;
        let mut snapshots = Vec::new();
        for (lin, nv) in [(&w.gu, nv_gu), (&w.dn, nv_dn)] {
            let crate::model::Weight::Gguf(mat) = &lin.w else { unreachable!() };
            let sc = &mat.block_scales.as_ref().unwrap().s;
            if nv {
                repacked += lin.bytes();
            } else {
                scales += sc.len() * 4;
            }
            snapshots.push((mat.data.to_vec(), sc.to_vec()));
        }
        assert_eq!(w.bytes, w.gu.bytes() + w.dn.bytes() + scales);
        // The old cache kept the entire file entry plus the repacked data.
        let previous = raw.next_multiple_of(8) + scales + repacked;
        assert!(previous - w.bytes >= repacked);
        let mut spare = cold.free.lock().unwrap();
        assert_eq!(spare.len(), 1);
        // Poison the reusable allocation while the expert is still live.
        spare[0].fill(u64::MAX);
        drop(spare);
        for (lin, (data, sc)) in [&w.gu, &w.dn].into_iter().zip(snapshots) {
            let crate::model::Weight::Gguf(mat) = &lin.w else { unreachable!() };
            assert_eq!(&*mat.data, data);
            assert_eq!(&*mat.block_scales.as_ref().unwrap().s, sc);
        }
        let again = cold.get_many(0, &[(3, 1)], 1).unwrap();
        assert!(Arc::ptr_eq(w, &again[0]));
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn cold_reads_in_pieces_match_whole_entries_including_short_tails() {
    let base = crate::testdir::path("lamq-pieces");
    let split = base.join("split");
    write_tiny_pack(&split, &base.join("twin"), true);
    let files = ModelFiles::open(&split, false).unwrap();
    let cold = files.lamq().unwrap().cold().unwrap();
    // The two entries cover direct table weights and an NVFP4 side
    // whose read buffer returns to the free list after conversion.
    let counters = ColdCounters::default();
    let mut reads = [cold.prepare(0, 2).unwrap(), cold.prepare(0, 3).unwrap()];
    let bytes = reads.iter().map(|r| r.entry.nbytes as u64).sum::<u64>();
    cold.read_parts(0, &mut reads, &counters, 127).unwrap();
    assert_eq!(
        counters.snapshot(),
        ColdTraffic {
            hits: 0,
            misses: 0,
            bytes_read: bytes
        }
    );
    for mut read in reads {
        let mut one = cold.read_one(0, read.expert, &counters).unwrap();
        assert_eq!(read.raw(), one.raw());
        let a = cold.convert(0, read).unwrap();
        let b = cold.convert(0, one).unwrap();
        for (u, v) in [(&a.gu, &b.gu), (&a.dn, &b.dn)] {
            let (crate::model::Weight::Gguf(u), crate::model::Weight::Gguf(v)) = (&u.w, &v.w) else {
                unreachable!()
            };
            assert_eq!(&*u.data, &*v.data);
            assert_eq!(&*u.block_scales.as_ref().unwrap().s, &*v.block_scales.as_ref().unwrap().s);
        }
    }
    assert_eq!(counters.snapshot().bytes_read, 2 * bytes);
    let mut bad = cold.prepare(0, 2).unwrap();
    bad.expert = usize::MAX;
    assert!(cold.read_parts(0, &mut [bad], &counters, 4096).is_err());
    assert_eq!(counters.snapshot().bytes_read, 2 * bytes);
    assert_eq!(cold.stats().cached_bytes, 0);
    drop(files);
    std::fs::remove_dir_all(base).unwrap();
}

#[test]
fn cold_cache_recycles_after_the_last_reader_and_discards_failed_batches() {
    let base = crate::testdir::path("lamq-recycle");
    let split = base.join("split");
    write_tiny_pack(&split, &base.join("twin"), true);
    let files = ModelFiles::open(&split, false).unwrap();
    let cold = files.lamq().unwrap().cold().unwrap();
    cold.cache.lock().unwrap().budget = 1;
    let first = cold.get_many(0, &[(2, 1), (3, 64)], 64).unwrap();
    // Expert 3 owns its repacked matrices. Its read buffer may already
    // have been reused for expert 2, which borrows until the last drop.
    let spare = cold.free.lock().unwrap().len();
    let another = first.clone();
    cold.recycle(first);
    assert_eq!(cold.free.lock().unwrap().len(), spare);
    cold.recycle(another);
    assert_eq!(cold.free.lock().unwrap().len(), spare + 1);
    let before = cold.stats().cached_bytes;
    assert!(cold.get_many(1, &[(2, 1), (usize::MAX, 1)], 1).is_err());
    assert_eq!(cold.stats().cached_bytes, before);
    assert_eq!(cold.cache.lock().unwrap().map.len(), 1);
    drop(files);
    std::fs::remove_dir_all(base).ok();
}

#[test]
fn device_cache_options_are_per_pack_and_independent_of_host_budget() {
    let mut opts = crate::engine::EngineOptions::default();
    assert_eq!(opts.gpu_cache_mb, None);
    for (value, expected) in [
        ("all", GpuCache::All),
        ("0", GpuCache::MiB(0)),
        ("3072", GpuCache::MiB(3072)),
        ("auto", GpuCache::Auto),
    ] {
        opts.set("gpu_cache_mb", value).unwrap();
        assert_eq!(opts.gpu_cache_mb, Some(expected));
    }
    for bad in ["-1", "5.5", "1GB", "both", &usize::MAX.to_string()] {
        assert!(opts.set("gpu_cache_mb", bad).is_err());
    }
    opts.set("gpu_cache_mb", "").unwrap();
    assert_eq!(opts.gpu_cache_mb, None);
    assert!(configure_caches(&mut ModelFiles::empty(), None, None, Some(GpuCache::All)).is_err());
    let base = crate::testdir::path("lamq-gpu-options");
    let split = base.join("split");
    write_tiny_pack(&split, &base.join("twin"), true);
    let open = |device| {
        let mut files = ModelFiles::open(&split, false).unwrap();
        configure_caches(&mut files, None, Some(3), Some(device)).unwrap();
        files
    };
    let a = open(GpuCache::All);
    let handle = a.lamq().unwrap().cold.as_ref().unwrap();
    let first = slots::Allocation::new(handle, 4096, 1, false);
    let second = slots::Allocation::new(handle, 16384, 4, true);
    assert_eq!(
        handle.stats().device,
        DeviceCacheStats {
            slots: 5,
            preloaded: 4,
            bytes: 20480
        }
    );
    handle.trim();
    drop(first);
    assert_eq!(
        handle.stats().device,
        DeviceCacheStats {
            slots: 4,
            preloaded: 4,
            bytes: 16384
        }
    );
    drop(second);
    assert_eq!(handle.stats().device, DeviceCacheStats::default());
    let b = open(GpuCache::MiB(256));
    for (f, mode) in [(&a, GpuCache::All), (&b, GpuCache::MiB(256))] {
        let store = f.lamq().unwrap().cold().unwrap();
        assert_eq!(store.gpu_cache(), mode);
        assert_eq!(store.cached().1, 3 << 20);
    }
    drop((a, b));
    let _ = std::fs::remove_dir_all(base);
}

#[test]
fn split_hc_groups_stay_in_one_stream() {
    assert!(split_hc_read(2048, 8192, 8192));
    assert!(split_hc_read(1024, 3072, 512));
    assert!(split_hc_read(4096, 8192, 2048));
    // A multiple of 1,024 across the streams does not imply aligned streams.
    assert!(!split_hc_read(512, 2048, 2048));
    assert!(!split_hc_read(1536, 6144, 1024));
    assert!(!split_hc_read(1024, 1024, 1024));
    assert!(!split_hc_read(2048, 16384, 8192));
    assert!(!split_hc_read(2048, 6144, 4096));
    assert!(!split_hc_read(2048, 6144, 3072));
}

#[test]
fn packed_matvec_assigns_complete_rows_to_each_block() {
    assert_eq!(matvec_groups(128, 768), 2);
    assert_eq!(matvec_groups(128, 1536), 4);
    assert_eq!(matvec_groups(128, 2048), 8);
    assert_eq!(matvec_groups(8192, 2048), 1);
    for n in [128, 512, 640, 2048, 3072, 4096, 8192] {
        for k in (32..=4096).step_by(32) {
            let groups = matvec_groups(n, k);
            assert_eq!(8 % groups, 0, "{n} by {k}");
            assert!(groups <= (k / 256).max(1));
        }
    }
}

/// Each cold expert should be requested once for all rows sharing it.
/// Later steps use different positions and routes, including QSA selection.
#[test]
fn cpu_batches_share_cold_experts_and_preserve_every_logit() {
    let base = crate::testdir::path("lamq-cpu-rows");
    let split = base.join("split");
    write_tiny_pack(&split, &base.join("twin"), true);
    crate::gpu::on_cpu(|| {
        let mut files = ModelFiles::open(&split, true).unwrap();
        configure(&mut files, None, Some(1)).unwrap();
        let cfg = crate::config::QwenConfig::load(&split).unwrap();
        let m = crate::qwen::QwenModel::load(cfg, &files, crate::model::Quant::Bf16).unwrap();
        let store = files.lamq().unwrap().cold().unwrap();
        let count = || {
            let s = store.stats();
            s.hits + s.misses
        };
        let mut s = m.new_session();
        m.forward(&mut s, &[72, 101, 108, 108, 111, 32, 87, 111, 114, 108, 100]);
        let before = count();
        let mut solo = s.clone();
        let first = m.forward(&mut solo, &[33]);
        let lookups = count() - before;
        assert!(lookups > 0);
        let mut rows = vec![s; 16];
        for b in [2, 4, 8, 15, 16] {
            let before = count();
            let mut same = rows.clone();
            let mut refs: Vec<_> = same[..b].iter_mut().collect();
            let got = m.forward_batch(&mut refs, &vec![33; b]);
            let err = got
                .iter()
                .flatten()
                .zip(first.iter().cycle())
                .fold(0f32, |d, (u, v)| d.max((u - v).abs()));
            assert!(got.iter().all(|r| r == &first), "width {b}, largest difference {err}");
            assert_eq!(count() - before, lookups * b.div_ceil(DECODE_MAX_T) as u64, "width {b}");
        }
        for (i, s) in rows.iter_mut().enumerate() {
            if i > 0 {
                m.forward(s, &vec![64 + i as u32; i]);
            }
        }
        let mut solo = rows.clone();
        for (step, b) in [16, 15, 8, 4, 2, 8, 16].into_iter().enumerate() {
            let tokens: Vec<_> = (0..b).map(|i| ((step * 29 + i * 7) % 127) as u32).collect();
            let mut refs: Vec<_> = rows[..b].iter_mut().collect();
            let got = m.forward_batch(&mut refs, &tokens);
            for (i, &tk) in tokens.iter().enumerate() {
                let want = m.forward(&mut solo[i], &[tk]);
                let d = want.iter().zip(&got[i]).fold(0f32, |a, (u, v)| a.max((u - v).abs()));
                assert!(got[i] == want, "step {step} width {b} row {i}, max error {d}");
                assert_eq!(solo[i].pos, rows[i].pos);
            }
        }
    });
    let _ = std::fs::remove_dir_all(base);
}
