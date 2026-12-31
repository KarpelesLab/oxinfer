//! Convert a local Qwen3-VL Q4_K_M GGUF to the verified BF16 layer cache read
//! by Joi. No GPU or Python dependency. Only one tile of a tensor is in RAM.

use crate::ggml::{GgmlType, dequantize_row};
use crate::gguf::{Header, Tensor};
use crate::sd::ops::{f32_to_bf16, par_chunks};
use anyhow::{Context, Result, ensure};
use purecrypto::hash::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

const GGUF: &str = "Qwen3-VL-32B-Instruct-Q4_K_M.gguf";
const LAYERS: usize = 50;
// Hugging Face names in safetensors order. GGUF dimensions are reversed.
const LAYER: &[(&str, &str, &[usize])] = &[
    ("attn_norm", "input_layernorm.weight", &[5120]),
    ("ffn_down", "mlp.down_proj.weight", &[5120, 25600]),
    ("ffn_gate", "mlp.gate_proj.weight", &[25600, 5120]),
    ("ffn_up", "mlp.up_proj.weight", &[25600, 5120]),
    ("ffn_norm", "post_attention_layernorm.weight", &[5120]),
    ("attn_k_norm", "self_attn.k_norm.weight", &[128]),
    ("attn_k", "self_attn.k_proj.weight", &[1024, 5120]),
    ("attn_output", "self_attn.o_proj.weight", &[5120, 8192]),
    ("attn_q_norm", "self_attn.q_norm.weight", &[128]),
    ("attn_q", "self_attn.q_proj.weight", &[8192, 5120]),
    ("attn_v", "self_attn.v_proj.weight", &[1024, 5120]),
];

// SHA-256 of embed_tokens and layers 0..49 in Tencent/Joi-C1-Avatar's
// scripts/turbo_assets.json (cf860e4). Check even a previously cached file.
const HASHES: [&str; LAYERS + 1] = [
    "d2684f9f964c230651455940b5ff99516b19b184d045380842a9d9a49e501d8b",
    "c09db9c447c8ede9c7318018d480362dd7ac8e713701610d5cdd546e1adfff5d",
    "cccf17eb83eca9967472138a1185db7fb08dcb9254db14499216ce8a8d057e35",
    "24eb8486d62498394184875dc82e94a117a0d9ae147d52a37cd714c65931241f",
    "a1c158a910b4512e53f6f7deaad697f45ea8f25a2b20907d192564a301b913a6",
    "cfadbba2f7f9f6b5028723e9a815b957f8dbe26a8aea6748fa07b426bcd4201d",
    "a63286344c77d787da1c79b400a55cea648cfe5a176625829ad1ef31db40a41b",
    "fc28d576a216b715c9b90cf5cdde5156f3b8997299e4f21955e5c5e1d8f58e26",
    "0a669b17e013d6ccccba28ad72d4821b48ab67ce4406f41dbe2822ab82b8c5aa",
    "e530e6f09ee7958fd04a147104195fbaf0540f84714dd88e479de9df912b4f16",
    "3570dad666073ff20720c68b935f3fa3847c58a713ab6732becb3a9bf199a4a4",
    "85caa4050e07bfe07e472a0aa53572d0dca2bf4b8cc629e203edae4b71505c51",
    "0354bf1b8f122bd5b4d069cc3215f79a32f724fc5491b50f2564bac43aefb8c6",
    "e61b03473013e5e67c5ba8c4180f140e0116fccc4aa9c25825eaad38c6cb1cb5",
    "ad408b5f512a45b1b70c6ac675d9fde6c6eefc52f3b3631ac677ef9ef7bf4737",
    "880d961b6509ae794eb6287d4c7cd7e98b3860a24eb50c538e3daf95d0571236",
    "22c4df08a1ed54aec12cd932e31ea53dcff76e7772533a2db9513dcdf63f6314",
    "0beb67a8d9a732c3f1ed4832d28f68b39ebe43d519007bf09c8fd812ea16af8d",
    "4299d8d2736138aeb3ef066fc034bdb7cadf509eeef22df65b0eb7a7838211e7",
    "c5e26fa302aba1608726989522f3f2bd307a705353d73939188ac9c4fc19f2f9",
    "b08d2445235924c5b96df7b9a12c4815ff4c082b98d2d41933ca38a8c3c6e50c",
    "a81c1ecec1c6911bf0353abb3f0c858d7e06f5d5e10fdcadc932edaebf030ddd",
    "dce642d1d68f0ecfb5c6809382a733e7f202a7a3364e4945859ab91d7455f90b",
    "1c97ae434379e7fcecd9fb8c036434a68f347106f2595ea945f288f3b3d96601",
    "04ddb4ce9bbd377889ade864651136d0a14abd355f024906984b062354b2503b",
    "e45f1d3e5b88f6efbe0340a0929ff0e644e5dbd03b3fbfe8c84afcab3277b551",
    "b58122723e8db90cc22c35b01c0e26ff0f1d0c916ff8287b589a49b60304f0c2",
    "ce13e6ecbe16c6d6a40b35776fcf11c4d5b73ff96f2caf178ab667e3d14d3515",
    "5e4574ab6de6de8e25b55ffa2495dfcb03ffad96ddc0867124aa67605b536a57",
    "61309b658317cf9552e02d35778eb0a9256ffd87f25ebadeab101fb761878a1b",
    "f6e20f3281f4537284f5ca452a659a153759938f5b68cfbb9685bde1802d91ba",
    "380106482279fc56e27d86866de50718c950070fcc37b34bd15e4ca4cfbf809d",
    "38ff4de1993fa151c0d8116249e1425888a23c56cc2f7877c4df01fe1352826f",
    "5dc6085efca546e7497d98e3b361e6cd4ccf919f3d73967fc3e0491ccd0b2a49",
    "be422516febed93f56a6297db7d8c772c8fc12318918a24b1f2986a99d6a52b9",
    "b0071cdd59b6354ac112b4afd49f21ffbe37318bb5721550f5039504ef1548bf",
    "2217a55ce8370a04e3d5b991253ea1b526043f70c42cf764d0b3c12afe65670b",
    "2b8f347cff5f0bc1176aef8b9ee5dab348231c0fa35177c0f9712bc16804a08f",
    "b80cef580142ae05c99e7a840e70361cd6cabec45cabcbf445a9f47412921804",
    "6df852425785813df4afede73ffc1280ec03f8548120162bf85fd3b286e7170e",
    "c0375c4745548498d042445e3277050875f26a5414eb67c19738e86edb517a5a",
    "80f370cf97ec1ac473cfe5cd447b8a9af1ee22c679a2923ffe44c6ffdec3e4b1",
    "3149e58e75c27c40548234fe09a957e0070a5911e9e1959bfc6fae481731423f",
    "565f08c9fafedadb86043fd73b9896e1fd2c14a0c6210d374b33e03e7152b890",
    "525907bd7fadca7a6daa89187d95a80dc656025737d2e24e9050dcbe56c98108",
    "ca1675af9ecd6e70061fc393250884ccce12555502c33ed932bb1079d644a670",
    "caf3e919588fcd3158fe51cdf80c161532305c8515cd6e49da045f2ac11ae464",
    "4b08fdbd7f56cc38352c497650b87061e29e8bcc9d04db5046d984e79a91cefb",
    "40f2e41c2f9b6936933fa41383ec7486f731f23308b46755e126f55f0fab7046",
    "a6018ea73ca88dba0e2b7c68831f9f7389d67811621a84de923026a532757d72",
    "9f0a1ff67a344a887589967296187ba3b8cb15cb77e4e27aba27d9ac32a6a5d3",
];

#[derive(serde::Serialize)]
struct Info<'a> {
    dtype: &'static str,
    shape: &'a [usize],
    data_offsets: [usize; 2],
}

struct Input<'a> {
    tensor: &'a Tensor,
    kind: GgmlType,
    shape: &'static [usize],
}

fn plan(header: &Header, layer: Option<usize>) -> Result<BTreeMap<&'static str, Input<'_>>> {
    let mut plan = BTreeMap::new();
    let mut add = |name: &str, output, shape: &'static [usize]| -> Result<()> {
        let tensor = header
            .tensors
            .iter()
            .find(|t| t.name == name)
            .with_context(|| format!("missing {name}"))?;
        let kind = GgmlType::from_id(tensor.ggml_type).context("unknown GGUF tensor type")?;
        let n = shape.iter().product::<usize>();
        ensure!(
            matches!(kind, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::F32)
                && tensor.ne.iter().rev().eq(shape)
                && n.is_multiple_of(kind.block_size())
                && tensor.end.checked_sub(tensor.start) == Some(kind.row_bytes(n)),
            "expected Unsloth's Q4_K_M for Joi, incompatible tensor {name}"
        );
        plan.insert(output, Input { tensor, kind, shape });
        Ok(())
    };
    match layer {
        None => add("token_embd.weight", "weight", &[151936, 5120])?,
        Some(i) => {
            for &(src, dst, shape) in LAYER {
                add(&format!("blk.{i}.{src}.weight"), dst, shape)?;
            }
        }
    }
    Ok(plan)
}

fn prefix(plan: &BTreeMap<&str, Input<'_>>) -> Result<Vec<u8>> {
    let mut offsets = BTreeMap::new();
    let mut end = 0;
    for (key, input) in plan {
        let start = end;
        end += 2 * input.shape.iter().product::<usize>();
        offsets.insert(
            key,
            Info {
                dtype: "BF16",
                shape: input.shape,
                data_offsets: [start, end],
            },
        );
    }
    let mut bytes = vec![0; 8];
    serde_json::to_writer(&mut bytes, &offsets)?;
    bytes.resize(bytes.len().next_multiple_of(8), b' ');
    let n = (bytes.len() - 8) as u64;
    bytes[..8].copy_from_slice(&n.to_le_bytes());
    Ok(bytes)
}

const TILE: usize = 4 << 20;
const CHUNK: usize = 8192;

fn unpack(kind: GgmlType, src: &[u8], out: &mut [u8]) {
    par_chunks(out, 2 * CHUNK, &|i, bytes| {
        let mut floats = [0.; CHUNK];
        let n = bytes.len() / 2;
        let start = i * kind.row_bytes(CHUNK);
        dequantize_row(kind, &src[start..start + kind.row_bytes(n)], &mut floats[..n]);
        for (dst, x) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(&floats[..n]) {
            *dst = f32_to_bf16(*x).to_le_bytes();
        }
    });
}

fn check_digest(hash: Sha256, expected: &str, path: &Path) -> Result<()> {
    let hex: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    ensure!(
        hex == expected,
        "SHA-256 mismatch for {}. Check the pinned Unsloth GGUF and Joi cache (docs/joi.md).",
        path.display()
    );
    Ok(())
}

fn cached(path: &Path, expected: &str, scratch: &mut [u8]) -> Result<bool> {
    if !path.try_exists()? {
        return Ok(false);
    }
    let mut f = File::open(path)?;
    let mut hash = Sha256::new();
    loop {
        let n = f.read(scratch)?;
        if n == 0 {
            break;
        }
        hash.update(&scratch[..n]);
    }
    check_digest(hash, expected, path)?;
    Ok(true)
}

/// Build the 51 local files under `JOI_MODEL_ROOT/models/qwen_text_encoder/llm_layers`.
/// Reuse matching files and stop on an unexpected file. The progress callback
/// receives the file name and whether the file was reused.
pub fn prepare(root: &Path, mut progress: impl FnMut(&str, bool)) -> Result<()> {
    let models = root.join("models");
    let dir = models.join("qwen_text_encoder/llm_layers");
    let gguf = models.join(GGUF);
    let mut input = None;
    let mut src = Vec::new();
    let mut dst = vec![0; TILE * 2];
    for (index, &expected) in HASHES.iter().enumerate() {
        let layer = index.checked_sub(1);
        let name = layer.map_or_else(|| "embed_tokens.safetensors".to_string(), |i| format!("layer_{i:02}.safetensors"));
        let path = dir.join(&name);
        if cached(&path, expected, &mut dst)? {
            progress(&name, true);
            continue;
        }
        if input.is_none() {
            let f = File::open(&gguf).with_context(|| format!("Joi cache needs {} (docs/joi.md)", gguf.display()))?;
            ensure!(
                f.metadata()?.len() == 19_762_151_200,
                "expected Unsloth's {GGUF} (19,762,151,200 bytes)"
            );
            let header = crate::gguf::header(&gguf)?;
            ensure!(
                header.meta.get("general.architecture").and_then(|a| a.as_str()) == Some("qwen3vl"),
                "expected Qwen3-VL"
            );
            std::fs::create_dir_all(&dir)?;
            input = Some((f, header));
        }
        let (f, header) = input.as_mut().unwrap();
        let plan = plan(header, layer)?;
        crate::snapshot::write_atomic(&path, |out| {
            let mut hash = Sha256::new();
            let mut emit = |bytes: &[u8]| -> Result<()> {
                hash.update(bytes);
                out.write_all(bytes)?;
                Ok(())
            };
            emit(&prefix(&plan)?)?;
            for input in plan.values() {
                f.seek(SeekFrom::Start(input.tensor.start as u64))?;
                let mut remaining = input.shape.iter().product::<usize>();
                while remaining > 0 {
                    let n = TILE.min(remaining);
                    src.resize(input.kind.row_bytes(n), 0);
                    f.read_exact(&mut src)?;
                    unpack(input.kind, &src, &mut dst[..n * 2]);
                    emit(&dst[..n * 2])?;
                    remaining -= n;
                }
            }
            check_digest(hash, expected, &path)
        })
        .with_context(|| format!("building {}", path.display()))?;
        progress(&name, false);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_conversion_preserves_order_and_rounding() {
        for kind in [GgmlType::F32, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K] {
            let n = 3 * CHUNK + 256;
            let mut src = vec![0u8; kind.row_bytes(n)];
            for (i, b) in src.iter_mut().enumerate() {
                *b = (i.wrapping_mul(31).wrapping_add(i / 13) & 63) as u8;
            }
            let mut out = vec![0; n * 2];
            unpack(kind, &src, &mut out);
            let mut reference = vec![0.; n];
            dequantize_row(kind, &src, &mut reference);
            for (bytes, x) in out.as_chunks::<2>().0.iter().zip(reference) {
                assert_eq!(u16::from_le_bytes(*bytes), f32_to_bf16(x));
            }
        }
    }

    #[test]
    fn embedding_header_and_release_sizes() {
        let mut header = Header::default();
        header.tensors.push(Tensor {
            name: "token_embd.weight".into(),
            ne: vec![5120, 151936],
            ggml_type: 12,
            start: 0,
            end: GgmlType::Q4_K.row_bytes(5120 * 151936),
        });
        let planned = plan(&header, None).unwrap();
        let bytes = prefix(&planned).unwrap();
        assert_eq!(&bytes[..8], &80u64.to_le_bytes());
        assert_eq!(
            &bytes[8..],
            br#"{"weight":{"dtype":"BF16","shape":[151936,5120],"data_offsets":[0,1555824640]}} "#
        );
        assert!(plan(&header, Some(0)).is_err());
        header.tensors[0].end -= 1;
        assert!(plan(&header, None).is_err());
        let bytes = LAYER.iter().map(|(_, _, s)| 2 * s.iter().product::<usize>()).sum::<usize>();
        assert_eq!(bytes, 975_196_672);
        assert!(HASHES.iter().all(|h| h.len() == 64 && h.bytes().all(|c| c.is_ascii_hexdigit())));
    }

    #[test]
    fn preserve_conflicting_cache_files() {
        let path = std::env::temp_dir().join(format!("oxinfer-joi-{}-cache", std::process::id()));
        let mut scratch = [0; 3];
        let mut f = File::create_new(&path).unwrap();
        f.write_all(b"abc").unwrap();
        drop(f);
        let h = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert!(cached(&path, h, &mut scratch).unwrap());
        assert!(cached(&path, HASHES[0], &mut scratch).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"abc");
        std::fs::remove_file(&path).unwrap();
        assert!(!cached(&path, h, &mut scratch).unwrap());
    }
}
