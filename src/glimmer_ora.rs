//! Ora Computing's Muse Glimmer root checkpoint. The embedding stays in
//! IQ2_XXS. Reconstruct one EXL3 projection at a time in the model basis,
//! so the ordinary CPU, CUDA and Metal projections see the original axes.
//! Format reference: ora-vllm's kernels/formats/exl3.py and ExLlamaV3's
//! mul1 codebook. The separate exllamav3/ export has a different layout.

use crate::hadamard::{Fold, fwht};
use crate::model::{Lin, Quant, Table};
use crate::quant::{PageVec, quantize_bf16, quantize_q4};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, ensure};
use half::{bf16, f16};
use std::sync::{Mutex, OnceLock};

pub const REPO: &str = "oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR";
pub(crate) const SIGNS: &str = "model.language_model.embed_tokens.had128_su";
const BLOCK: usize = 128;

pub(crate) fn is_ora(raw: &serde_json::Value) -> bool {
    raw["model_type"] == "muse_glimmer" && raw["quantization_config"]["quant_method"] == "ora"
}

/// Whether a local folder declares Ora's Glimmer format.
pub fn is_checkpoint(dir: &std::path::Path) -> bool {
    crate::fsx::read(&dir.join("config.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .is_some_and(|raw| is_ora(&raw))
}

/// Reconstructed projections outlive the packed input, so the loader cannot
/// recover their memory by evicting pages of the original checkpoint.
pub fn check_load(mem: &crate::stream::DeviceMemory, quant: Quant, stream: bool) -> Result<()> {
    ensure!(
        !stream,
        "Ora Glimmer expands its projections in memory. Omit --stream and use --quant q4 to reduce memory use."
    );
    let m = crate::advisor::lookup(REPO).context("missing Ora catalog entry")?;
    let gb = crate::advisor::memory_of(m, Some(quant.as_str()));
    let limit = [
        mem.total,
        mem.headroom,
        mem.app_available
            .map(|n| n.saturating_sub(crate::stream::DeviceMemory::APP_RESERVE)),
    ]
    .into_iter()
    .flatten()
    .min();
    if let Some(bytes) = limit {
        ensure!(
            gb * 1e9 <= bytes as f64,
            "Ora Glimmer needs about {gb:.2} GB for {} weights plus runtime buffers. Only {:.2} GB is available.{}",
            quant.as_str(),
            bytes as f64 / 1e9,
            if quant == Quant::Q4 {
                ""
            } else {
                " Use --quant q4 to reduce memory use."
            }
        );
    }
    Ok(())
}

pub(crate) fn validate(raw: &serde_json::Value) -> Result<()> {
    let q = &raw["quantization_config"];
    let h = &q["lm_head_trellis"];
    ensure!(
        is_ora(raw)
            && q["ora_format_version"] == 1
            && q["gguf_embeddings"]["model.embed_tokens"]["ggml_type_name"] == "HAD128_IQ2_XXS"
            && h["codebook"] == "mul1"
            && h["rate"] == 2,
        "expected the Ora Glimmer v1 root checkpoint with HAD128_IQ2_XXS embeddings and a mul1 K2 head"
    );
    let layers = q["dynamic"].as_object().context("missing Ora projection formats")?;
    // Negative matchers exclude non-linear tensors and carry no format.
    for s in std::iter::once(q).chain(layers.iter().filter(|(k, _)| !k.starts_with("-:")).map(|(_, v)| v)) {
        ensure!(
            s["use_qtip_trellis"] == true
                && s["qtip_codebook"] == "mul1"
                && s["qtip_hadamard_block"] == BLOCK
                && s["qtip_output_hadamard"] != false
                && s["has_zero_point"] == false
                && s["weight_scale_group_size"] == 0,
            "unsupported Ora projection format, expected a mul1 trellis with 128-wide Hadamard transforms"
        );
    }
    Ok(())
}

fn vector(files: &ModelFiles, name: &str, size: usize) -> Result<Vec<f32>> {
    let info = files.info(name).with_context(|| format!("missing Ora tensor {name}"))?;
    ensure!(info.dtype == "F16" && info.shape == [size], "expected {name} to be F16 [{size}]");
    let values = files.f32(name)?;
    ensure!(values.iter().all(|x| x.is_finite()), "non-finite Ora scale in {name}");
    Ok(values)
}

pub(crate) fn embedding<'a>(files: &'a ModelFiles, name: &str, rows: usize, cols: usize) -> Result<Table<'a>> {
    let info = files.info(name).context("missing Ora token embedding")?;
    ensure!(
        cols > 0 && cols.is_multiple_of(256) && info.dtype == "U8" && info.shape == [rows, cols / 256 * 66],
        "invalid Ora IQ2_XXS embedding shape or dtype"
    );
    let signs = vector(files, SIGNS, cols)?;
    let table = Table::from_gguf(crate::ggml::GgmlType::IQ2_XXS, files.bytes(name)?, rows, cols)?;
    Ok(Table::Folded(
        Box::new(table),
        Fold {
            block: BLOCK,
            signs,
            perm: None,
            regular: false,
        }
        .into(),
    ))
}

// The codebook is indexed by a sliding 16-bit window. Its multiply is
// modulo 2^32. Round the affine transform to binary16 only at the end.
fn codebook() -> &'static [f32] {
    static LUT: OnceLock<Vec<f32>> = OnceLock::new();
    LUT.get_or_init(|| {
        let gain = f16::from_bits(0x1eee).to_f32();
        let bias = f16::from_bits(0xc931).to_f32();
        (0..65536u32)
            .map(|state| {
                let bytes = state.wrapping_mul(0x83dc_d12d).to_le_bytes();
                let s = bytes.into_iter().map(u16::from).sum::<u16>();
                let x = f16::from_bits(0x6400 + s).to_f32();
                f16::from_f32(x * gain + bias).to_f32()
            })
            .collect()
    })
}

// A 16x16 tile is a circular stream of little-endian u16 words, MSB
// first within each word. The checkpoint already rotates the first
// state to bit zero. Odd k2 alternates floor(rate) and ceil(rate).
fn tile(src: &[u8], k2: usize, lut: &[f32], out: &mut [f32]) {
    let mut words = [0u32; 65];
    for (w, pair) in words.iter_mut().zip(src.as_chunks::<2>().0) {
        *w = u16::from_le_bytes(*pair) as u32;
    }
    words[8 * k2] = words[0];
    for lane in 0..32 {
        for part in 0..4 {
            let r = lane / 4 + 8 * (part / 2);
            let c = 2 * (lane % 4) + 8 * (part % 2);
            let pos = (lane * 4 + part) * k2;
            for j in 0..2 {
                let bit = pos + j * k2.div_ceil(2);
                let i = bit / 16;
                let pair = (words[i] << 16) | words[i + 1];
                let state = (pair >> (16 - bit % 16)) & 65535;
                out[r * BLOCK + c + j] = lut[state as usize];
            }
        }
    }
}

struct Projection<'a> {
    data: &'a [u8],
    su: Vec<f32>,
    sv: Vec<f32>,
    k2: usize,
}

impl Projection<'_> {
    fn expand(&self, rows: usize) -> PageVec<u16> {
        let cols = self.su.len();
        let mut w = PageVec::<u16>::zeroed(rows * cols);
        let jobs: Vec<_> = w.chunks_mut(BLOCK * cols).map(Mutex::new).collect();
        let lut = codebook();
        crate::pool::run(jobs.len(), &|job| {
            let mut dst = jobs[job].lock().unwrap();
            let first = job * BLOCK;
            let mut block = vec![0f32; BLOCK * BLOCK];
            for col in (0..cols).step_by(BLOCK) {
                for k in (0..BLOCK).step_by(16) {
                    for r in (0..BLOCK).step_by(16) {
                        let start = ((col + k) / 16 * self.sv.len() + first + r) * self.k2;
                        tile(&self.data[start..start + 16 * self.k2], self.k2, lut, &mut block[r * BLOCK + k..]);
                    }
                }
                // W = diag(sv) H core H diag(su). Rotate the complete
                // 128-row block before cropping the padded vocabulary.
                for row in block.as_chunks_mut::<BLOCK>().0 {
                    fwht(row);
                }
                let mut step = BLOCK;
                while step < block.len() {
                    for pair in block.chunks_exact_mut(2 * step) {
                        let (a, b) = pair.split_at_mut(step);
                        for (x, y) in a.iter_mut().zip(b) {
                            (*x, *y) = (*x + *y, *x - *y);
                        }
                    }
                    step *= 2;
                }
                for (i, row) in dst.chunks_exact_mut(cols).enumerate() {
                    let gain = self.sv[first + i] / (BLOCK as f32).sqrt();
                    for j in 0..BLOCK {
                        row[col + j] = bf16::from_f32(block[i * BLOCK + j] * gain * self.su[col + j]).to_bits();
                    }
                }
            }
        });
        w
    }
}

pub(crate) fn linear(files: &ModelFiles, name: &str, rows: usize, cols: usize, quant: Quant) -> Result<Lin<'static>> {
    let base = name.strip_suffix(".weight").context("invalid Ora projection name")?;
    let padded = if base == "lm_head" {
        rows.checked_next_multiple_of(BLOCK).context("Ora head too large")?
    } else {
        rows
    };
    let info = files.info(name).with_context(|| format!("missing Ora projection {name}"))?;
    ensure!(
        padded > 0
            && padded.is_multiple_of(BLOCK)
            && cols > 0
            && cols.is_multiple_of(BLOCK)
            && info.dtype == "I32"
            && info.shape.len() == 2
            && info.shape[0] == cols / 16,
        "invalid Ora projection {name} shape or dtype"
    );
    let k2 = info.shape[1].checked_mul(4).context("Ora projection too large")? / padded;
    let count = padded.checked_mul(cols).context("Ora projection too large")?;
    let data = files.bytes(name)?;
    ensure!(
        (3..=8).contains(&k2) && (base != "lm_head" || k2 == 4) && count <= isize::MAX as usize / 2 && (count / 16) * k2 == data.len(),
        "invalid Ora trellis rate or size for {name}"
    );
    let scale = format!("{base}.weight_scale");
    let ws = files.info(&scale).with_context(|| format!("missing {scale}"))?;
    ensure!(
        ws.dtype == "F16"
            && ws.shape == [padded, 1]
            && files
                .bytes(&scale)?
                .as_chunks::<2>()
                .0
                .iter()
                .all(|b| u16::from_le_bytes(*b) == 0x3c00),
        "expected unit F16 scales in {scale}"
    );
    let p = Projection {
        data,
        k2,
        su: vector(files, &format!("{base}.qtip_su"), cols)?,
        sv: vector(files, &format!("{base}.qtip_sv"), padded)?,
    };
    let w = p.expand(rows);
    Ok(match quant {
        Quant::Bf16 => Lin::bf16_owned(w),
        Quant::Q8 => Lin::q8(quantize_bf16(&w, rows, cols)),
        Quant::Q4 => Lin::q4(quantize_q4(&w, rows, cols)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn projections_at_all_six_rates() {
        // Independent reference: unpack the bit stream, look up the windows at the
        // cumulative bit ends, arrange the 16x16 tiles and multiply by explicit
        // Sylvester matrices on both sides in f64. Compare the stored bf16 bits.
        let expected = [
            [0x3e83, 0x3fbf, 0xbfe5, 0x3fb8, 0xc021, 0x3ce3, 0x3e50, 0x3e51],
            [0xbfce, 0xbe26, 0x3fe6, 0x3f7f, 0xc063, 0xbd96, 0xbe1c, 0x3f26],
            [0xbfca, 0xbf0c, 0x407a, 0xbf39, 0x3f5a, 0x3ef2, 0xbec5, 0xbf82],
            [0xbf9f, 0x403f, 0x3f18, 0xbf5c, 0xbfa6, 0xbf4a, 0xbfae, 0x3f03],
            [0xbf15, 0x3f23, 0xbfe8, 0x3fc6, 0x3fb9, 0x3e40, 0x3e9e, 0xbd6d],
            [0x400a, 0xbfad, 0xc026, 0xbecb, 0x3ed7, 0xbeac, 0x3bcd, 0x3e06],
        ];
        let positions = [(0, 0), (1, 127), (15, 16), (31, 8), (127, 128), (128, 255), (143, 17), (191, 191)];
        for (k2, reference) in (3..=8).zip(expected) {
            let data: Vec<_> = (0..256 * 256 * k2 / 16)
                .map(|i| (i * 71 + i / 13 * 29 + i * i / 271 + 113) as u8)
                .collect();
            let p = Projection {
                data: &data,
                k2,
                su: (0..256).map(|i| if i % 5 == 0 { 0.5 } else { -1.0 }).collect(),
                sv: (0..256).map(|i| if i % 3 == 0 { -2.0 } else { 1.0 }).collect(),
            };
            let actual = p.expand(192);
            assert_eq!(actual.len(), 192 * 256);
            assert_eq!(positions.map(|(r, c)| actual[r * 256 + c]), reference, "k2={k2}");
        }
    }

    #[test]
    fn memory_limit_applies_to_expanded_weights() {
        let mem = crate::stream::DeviceMemory::default().limited(Some(20_000_000_000));
        assert!(check_load(&mem, Quant::Q4, false).is_ok());
        assert!(check_load(&mem, Quant::Q4, true).is_err());
        assert!(check_load(&mem, Quant::Q8, false).is_err());
        assert!(check_load(&mem, Quant::Bf16, false).unwrap_err().to_string().contains("--quant q4"));
        let small = mem.limited(Some(8_000_000_000));
        let message = check_load(&small, Quant::Q4, false).unwrap_err().to_string();
        assert!(message.contains("15.25 GB") && !message.contains("--quant q4"));
    }

    #[test]
    fn padded_head_and_invalid_scales() -> Result<()> {
        // A 192 x 128 head stored with 256 rows. An all-zero stream gives
        // a constant core, so only the DC coefficient survives in each block.
        let dir = crate::testdir::TestDir::new("ora-head");
        let path = dir.join("tiny.safetensors");
        let header = json!({
            "lm_head.weight":{"dtype":"I32","shape":[8,256],"data_offsets":[0,8192]},
            "lm_head.weight_scale":{"dtype":"F16","shape":[256,1],"data_offsets":[8192,8704]},
            "lm_head.qtip_su":{"dtype":"F16","shape":[128],"data_offsets":[8704,8960]},
            "lm_head.qtip_sv":{"dtype":"F16","shape":[256],"data_offsets":[8960,9472]}
        })
        .to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        let start = bytes.len();
        bytes.resize(start + 8192, 0);
        bytes.extend([0, 0x3c].repeat(640));
        let load = |bytes: &[u8], cols, quant| {
            std::fs::write(&path, bytes)?;
            linear(&ModelFiles::open_file(&path, true)?, "lm_head.weight", 192, cols, quant)
        };
        let crate::model::Weight::Bf16(w, _) = load(&bytes, 128, Quant::Bf16)?.w else {
            panic!()
        };
        assert_eq!(w.len(), 192 * 128);
        assert_eq!(w[0], bf16::from_f32(codebook()[0] * 128.0).to_bits());
        assert_eq!(w[128 * 128], w[0]);
        assert_eq!(w[128], 0);
        assert!(load(&bytes, 256, Quant::Bf16).is_err());
        load(&bytes, 128, Quant::Q8)?;
        load(&bytes, 128, Quant::Q4)?;
        bytes[start + 8193] = 0;
        assert!(load(&bytes, 128, Quant::Bf16).is_err());
        bytes[start + 8193] = 0x3c;
        bytes[start + 8705] = 0x7c;
        assert!(load(&bytes, 128, Quant::Bf16).is_err());
        Ok(())
    }

    #[test]
    fn validate_text_only_ora_config() {
        let mut q = json!({
            "quant_method":"ora", "ora_format_version":1, "use_qtip_trellis":true,
            "qtip_codebook":"mul1", "qtip_hadamard_block":128,
            "has_zero_point":false, "weight_scale_group_size":0,
            "gguf_embeddings":{"model.embed_tokens":{"ggml_type_name":"HAD128_IQ2_XXS"}},
            "lm_head_trellis":{"codebook":"mul1","rate":2}
        });
        q["dynamic"] = json!({"-:vision":{}, "+:layers":q.clone()});
        let mut config = json!({"model_type":"muse_glimmer", "vision_config":{}, "quantization_config":q});
        validate(&config).unwrap();
        let dir = crate::testdir::TestDir::new("ora-vision");
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        assert!(crate::glimmer_vision::GlimmerVisionConfig::load(&dir).unwrap().is_none());
        config["quantization_config"]["dynamic"]["+:layers"]["qtip_codebook"] = json!("mcg");
        assert!(validate(&config).is_err());
        config["model_type"] = json!("unrelated");
        assert!(!is_ora(&config));
    }
}
