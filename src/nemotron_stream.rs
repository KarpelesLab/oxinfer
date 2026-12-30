//! Managed reads for mapped Nemotron-H checkpoints. Keep the recurrent and
//! convolution state with the session. Only weight pages enter the streamer.

use super::{Mixer, NemotronConfig, NemotronModel};
use crate::model::{Lin, Quant};
use crate::safetensors::ModelFiles;
use crate::stream::{StreamHook, StreamOptions, Streamer, UnitSpec};
use anyhow::{Result, bail};
use std::sync::Arc;

impl<'a> NemotronModel<'a> {
    /// Load a mapped checkpoint for CPU weight streaming. The reader
    /// prefetches the dense projections in execution order and fetches
    /// routed experts only when selected. Use the stored precision (a
    /// GGUF, a saved oxinfer copy or the original BF16 release).
    ///
    /// Keep the model and returned streamer within the lifetime of the
    /// mapped files, as with [`crate::stream::attach_qwen`].
    pub fn load_streamed(cfg: NemotronConfig, files: &'a ModelFiles, quant: Quant, opts: StreamOptions) -> Result<(Self, Arc<Streamer>)> {
        // Avoid creating a full second checkpoint in memory before the
        // streamer discovers that the weights do not belong to the mapping.
        if files.mappings().is_none() {
            bail!("Nemotron-H weight streaming requires a memory-mapped checkpoint");
        }
        if files.metadata("format") != Some("gguf") && Quant::stored(files).is_none() {
            if quant != Quant::Bf16 || std::env::var("OXINFER_NEMOTRON_KEEP").is_ok_and(|v| !v.is_empty()) {
                bail!(
                    "Nemotron-H streaming needs weights as stored. Use the BF16 release without --quant and OXINFER_NEMOTRON_KEEP, a GGUF, or a copy made with --save-quantized"
                );
            }
            if files
                .names()
                .any(|name| name.ends_with(".gate_and_up_projs") || name.ends_with(".down_projs"))
            {
                bail!("Nemotron-H streaming cannot transpose NeMo expert stacks in place. Use a converted checkpoint");
            }
            if files.total_bytes() > super::EXACT_F32_BYTES
                && files.names().any(|name| {
                    files.info(name).is_some_and(|t| {
                        t.dtype == "F32"
                            && t.shape.len() >= 2
                            && name.contains(".experts.")
                            && (name.contains("up_proj") || name.contains("down_proj"))
                    })
                })
            {
                bail!("Nemotron-H streaming needs mapped experts. Convert the float32 checkpoint first");
            }
        }
        // A device plan copies or locks the entire set of expert weights.
        // Decide this before the model's first session and before a plan
        // can populate any device cache.
        let _host = crate::gpu::cpu_scope(true);
        let mut model = Self::load(cfg, files, quant)?;
        let s = Streamer::new(&[files], model.stream_units(), opts)?;
        if s.plan().unmapped_bytes > 0 {
            bail!(
                "Nemotron-H: {} bytes of converted weights cannot be streamed. Use the stored precision",
                s.plan().unmapped_bytes
            );
        }
        model.host_only = true;
        model.stream = Some(StreamHook::new(s.clone(), 0));
        Ok((model, s))
    }

    /// One unit per block, then the output head. A routed expert's two
    /// projections are one part so an admission keeps both of them.
    fn stream_units(&self) -> Vec<UnitSpec> {
        let mut units = Vec::with_capacity(self.layers.len() + 1);
        for (l, layer) in self.layers.iter().enumerate() {
            let mut parts = Vec::new();
            let dense: Vec<&Lin> = match &layer.mixer {
                Mixer::Mamba(m) => vec![&m.in_proj, &m.out_proj],
                Mixer::Attn(a) => vec![&a.q, &a.k, &a.v, &a.o],
                Mixer::Mlp(m) => vec![&m.up, &m.down],
                Mixer::Moe(m) => {
                    parts =
                        m.up.iter()
                            .zip(&m.down)
                            .map(|(u, d)| {
                                let mut ranges = u.mem_ranges();
                                ranges.extend(d.mem_ranges());
                                ranges
                            })
                            .collect();
                    vec![&m.shared.up, &m.shared.down]
                }
            };
            units.push(UnitSpec {
                name: format!("layer.{l}"),
                ranges: dense.into_iter().flat_map(Lin::mem_ranges).collect(),
                uses: 1.0,
                parts,
            });
        }
        units.push(UnitSpec {
            name: "lm_head".into(),
            ranges: self.lm_head.mem_ranges(),
            uses: 1.0,
            parts: Vec::new(),
        });
        units
    }

    pub(super) fn need_embeddings(&self, tokens: &[u32]) {
        if let Some(s) = &self.stream {
            let rows: Vec<_> = tokens
                .iter()
                .flat_map(|&token| {
                    let id = token as usize;
                    self.embed
                        .row_ranges(if id < self.cfg.vocab_size { id } else { 0 }, self.cfg.hidden_size)
                })
                .collect();
            s.need_ranges(&rows);
        }
    }

    pub(super) fn need_experts(&self, layer: usize, n: usize, routes: &[Vec<(usize, f32)>]) {
        let Some(s) = &self.stream else { return };
        if let [one] = routes {
            s.need_parts(layer, &one.iter().map(|r| r.0).collect::<Vec<_>>());
            return;
        }
        let mut counts = vec![0usize; n];
        for &(id, _) in routes.iter().flatten() {
            counts[id] += 1;
        }
        let mut ids: Vec<_> = (0..n).filter(|&id| counts[id] > 0).collect();
        s.need_parts(layer, &ids);
        // During a prompt scan, prefer the experts used by the most rows.
        ids.sort_unstable_by_key(|&id| (std::cmp::Reverse(counts[id]), id));
        s.keep_parts(layer, &ids);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemotron::tiny;
    use serde_json::json;

    #[test]
    fn streamed_blocks_and_experts_match_resident_prompts_steps_and_batches() {
        let _host = crate::gpu::cpu_scope(true);
        for layout in 0..=3 {
            let dir = crate::testdir::path(&format!("nemotron-stream-{layout}"));
            let (cfg, _) = tiny::write_tiny(&dir, layout % 3, tiny::tiny_json(256, json!({"torch_dtype": "bfloat16"})));
            let path = if layout == 3 {
                // Generate the fixture from float32, as the GGUF writer expects.
                tiny::write_tiny(&dir, 0, tiny::tiny_json(256, json!({})));
                let path = dir.join("model.gguf");
                tiny::write_gguf(&dir, &path, &cfg, false).unwrap();
                path
            } else {
                dir.clone()
            };
            {
                let files = ModelFiles::open(&path, false).unwrap();
                let opts = StreamOptions {
                    resident_bytes: Some(0),
                    part_cache_bytes: Some(1 << 20),
                    predict_experts: layout != 0,
                    ..Default::default()
                };
                let load = |q| NemotronModel::load_streamed(cfg.clone(), &files, q, opts.clone());
                if layout == 2 {
                    assert!(load(Quant::Bf16).err().unwrap().to_string().contains("transpose"));
                } else {
                    let (m, stream) = load(Quant::Bf16).unwrap();
                    assert!(m.host_only);
                    assert_eq!(stream.plan().units.len(), cfg.blocks.len() + 1);
                    assert_eq!(stream.plan().unmapped_bytes, 0);
                    assert!(stream.plan().part_bytes > 0);
                    let reference = NemotronModel::load(cfg.clone(), &files, Quant::Bf16).unwrap();
                    let (mut sa, mut sb) = (m.new_session(), m.new_session());
                    let (mut ra, mut rb) = (reference.new_session(), reference.new_session());
                    let ids = [2, 11, 31, 48, 22, 2, 4, 15, 91];
                    assert_eq!(m.forward(&mut sa, &ids), reference.forward(&mut ra, &ids));
                    let after = stream.stats();
                    assert!(after.parts > 0);
                    assert_eq!(m.forward(&mut sb, &ids[..5]), reference.forward(&mut rb, &ids[..5]));
                    assert_eq!(m.forward(&mut sa, &[16]), reference.forward(&mut ra, &[16]));
                    for pair in [[49, 18], [2, 7], [18, 19]] {
                        assert_eq!(
                            m.forward_batch(&mut [&mut sa, &mut sb], &pair),
                            reference.forward_batch(&mut [&mut ra, &mut rb], &pair)
                        );
                    }
                    let d = stream.stats() - after;
                    assert!(d.parts_cached > 0 && d.parts >= 4 * 5);
                    assert_eq!(d.units + d.resident_uses, 5 * (cfg.blocks.len() as u64 + 1));
                    if layout != 3 {
                        assert!(load(Quant::Q4).err().unwrap().to_string().contains("save-quantized"));
                    }
                }
            }
            std::fs::remove_dir_all(&dir).ok();
        }
    }
}
