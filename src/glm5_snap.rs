//! Snapshots of GLM-5.3, GLM-5.3-Flash and GLM-5.4 sessions ([`crate::snapshot`]): the
//! position, the vision spans (GLM-5.4's images), and per layer slot (GLM-5.4: one per run of
//! a layer, its looped layers once per cycle) its state: a KDA layer's recurrent state and
//! convolution history (GLM-5.3-Flash), an MLA layer's latent cache (the normed latents, the
//! rotated rotary keys), its indexer's keys (pooled, GLM-5.3-Flash: the complete pools' keys and
//! the incomplete pool's keys and gate logits); then the MTP layer's state when it is loaded
//! (its latent cache, its indexer's keys and the final-normed hidden states its next rows
//! read). The hyper-connection copies of GLM-5.3-Flash's residual stream live within a pass and
//! hold nothing between two. Checkpoints are not part of the state (a restored session has
//! none), nor the interventions (the engine refuses those). The latent caches count as f32 KV
//! caches in the footer's `kv` ([`crate::snapshot::SnapWriter::kv_f32s`]).

use super::*;
use crate::snapshot::{SessionState, SnapReader, SnapWriter};

/// What a session of the model holds, beside its lengths: what every section's length is
/// checked against when a snapshot is read.
#[derive(Debug)]
pub(super) struct Shape {
    /// Per slot the session holds: a KDA layer, or an MLA layer with an indexer of its own that
    /// runs in that slot (none in a layer that reuses the previous choice, nor in GLM-5.4's later
    /// cycles) or without one.
    slots: Vec<Slot>,
    /// The MTP layer's indexer pools its keys (it always has an indexer).
    mtp_pooled: bool,
    /// Widths of a hidden state, a latent, a rotary key, an indexer key; the indexer's pool size.
    h: usize,
    lat: usize,
    dr: usize,
    d: usize,
    pool: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Slot {
    Kda,
    Mla { keys: bool, pooled: bool },
}

/// The shape of the sessions of `m` (the layers it holds: all of them, or one side's).
pub(super) fn shape(m: &Glm5Model) -> Arc<Shape> {
    let c = &m.cfg;
    let pooled = |a: &Mla| a.indexer.as_ref().is_some_and(|i| i.pool.is_some());
    let mla = |a: &Mla, cycle: usize| Slot::Mla {
        keys: a.indexer.is_some() && cycle == 0,
        pooled: pooled(a),
    };
    let slots = m
        .slots
        .iter()
        .map(|&(i, cycle)| match &m.layers[i].attn {
            Attn::Kda(_) => Slot::Kda,
            Attn::Mla(a) => mla(a, cycle),
        })
        .collect();
    let mtp_pooled = m.mtp.as_ref().is_some_and(|l| matches!(&l.layer.attn, Attn::Mla(a) if pooled(a)));
    Arc::new(Shape {
        slots,
        mtp_pooled,
        h: c.hidden_size,
        lat: c.kv_lora_rank,
        dr: c.qk_rope_head_dim,
        d: c.index_head_dim,
        pool: c.index_kpool.max(1),
    })
}

impl Shape {
    /// The stored position count can exceed the rows we retained from
    /// a longer snapshot. Use the model's widths for truncation.
    pub(super) fn truncate_mla(&self, m: &mut MlaState, pos: usize) {
        m.lat.truncate(pos * self.lat);
        m.rot.truncate(pos * self.dr);
        m.keys.truncate(pos * self.d);
    }
}

/// Writes an MLA layer's state as `{p}.k` (the latents: the layer's KV cache), `{p}.kr` (the
/// rotary keys), and with an indexer `{p}.idx` (its keys) and, pooled, `{p}.pk` / `{p}.pg`.
fn write_mla<W: std::io::Write>(w: &mut SnapWriter<W>, p: &str, st: &MlaState, keys: bool, pooled: bool) -> Result<()> {
    w.kv_f32s(&format!("{p}.k"), &st.lat)?;
    w.f32s(&format!("{p}.kr"), &st.rot)?;
    if keys {
        w.f32s(&format!("{p}.idx"), &st.keys)?;
        if pooled {
            w.f32s(&format!("{p}.pk"), &st.pend_k)?;
            w.f32s(&format!("{p}.pg"), &st.pend_g)?;
        }
    }
    Ok(())
}

fn read_mla(r: &mut SnapReader, p: &str, sh: &Shape, rows: usize, keys: bool, pooled: bool) -> Result<MlaState> {
    let mut st = MlaState {
        lat: r.rows(&format!("{p}.k"), rows, sh.lat)?,
        rot: r.rows(&format!("{p}.kr"), rows, sh.dr)?,
        ..Default::default()
    };
    if keys {
        let count = if pooled { rows / sh.pool } else { rows };
        st.keys = r.rows(&format!("{p}.idx"), count, sh.d)?;
        if pooled {
            // Only the full session can be restored for pooled models.
            st.pend_k = r.rows(&format!("{p}.pk"), rows % sh.pool, sh.d)?;
            st.pend_g = r.rows(&format!("{p}.pg"), rows % sh.pool, sh.d)?;
        }
    }
    Ok(st)
}

impl SessionState for Glm5Session {
    fn write_state<W: std::io::Write>(&self, w: &mut SnapWriter<W>) -> Result<()> {
        if self.split.is_some() {
            bail!("session snapshots are not supported for a model split across two machines");
        }
        let sh = &self.shape;
        if sh.slots.len() != self.layers.len() {
            bail!("GLM: the session does not match its model");
        }
        w.u64s(
            "glm.pos",
            &[self.pos as u64, self.layers.len() as u64, u64::from(self.mtp.is_some())],
        )?;
        let spans: Vec<u64> = self.spans.iter().flat_map(|s| [s.start as u64, s.gh as u64, s.gw as u64]).collect();
        w.u64s("glm.spans", &spans)?;
        for (k, (l, s)) in self.layers.iter().zip(&sh.slots).enumerate() {
            match (l, *s) {
                (LayerState::Kda { conv, s }, Slot::Kda) => {
                    w.f32s(&format!("glm.{k}.conv"), conv)?;
                    w.f32s(&format!("glm.{k}.s"), s)?;
                }
                (LayerState::Mla(st), Slot::Mla { keys, pooled }) => write_mla(w, &format!("glm.{k}"), st, keys, pooled)?,
                _ => bail!("GLM: the session does not match its model"),
            }
        }
        if let Some(ms) = &self.mtp {
            w.u64s("glm.mtp", &[ms.rows as u64, (ms.hid.len() / sh.h.max(1)) as u64])?;
            write_mla(w, "glm.mtp", &ms.st, true, sh.mtp_pooled)?;
            w.f32s("glm.mtp.hid", &ms.hid)?;
        }
        Ok(())
    }

    fn read_state(&mut self, r: &mut SnapReader) -> Result<()> {
        if self.split.is_some() {
            bail!("session snapshots are not supported for a model split across two machines");
        }
        let sh = self.shape.clone();
        let head = r.u64s_exact("glm.pos", 3)?;
        let (pos, n, mtp) = (head[0] as usize, head[1] as usize, head[2]);
        if n != sh.slots.len() || n != self.layers.len() || mtp > 1 || (mtp == 1 && self.mtp.is_none()) {
            bail!("snapshot: the GLM state does not match the model");
        }
        let spans = r.u64s("glm.spans", 3 << 20)?;
        if spans.len() % 3 != 0 {
            bail!("snapshot: bad vision spans");
        }
        let spans: Vec<crate::qwen::VisionSpan> = spans
            .chunks(3)
            .map(|s| crate::qwen::VisionSpan {
                start: s[0] as usize,
                gh: s[1] as usize,
                gw: s[2] as usize,
            })
            .collect();
        if spans.iter().any(|s| s.start >= pos || s.gh == 0 || s.gw == 0) || spans.windows(2).any(|w| w[0].start > w[1].start) {
            bail!("snapshot: bad vision spans");
        }
        for (k, (l, s)) in self.layers.iter_mut().zip(&sh.slots).enumerate() {
            match (l, *s) {
                (LayerState::Kda { conv, s }, Slot::Kda) => {
                    r.f32s_into(&format!("glm.{k}.conv"), conv)?;
                    r.f32s_into(&format!("glm.{k}.s"), s)?;
                }
                (LayerState::Mla(st), Slot::Mla { keys, pooled }) => *st = read_mla(r, &format!("glm.{k}"), &sh, pos, keys, pooled)?,
                _ => bail!("snapshot: the GLM state does not match the model"),
            }
        }
        if mtp == 1 {
            let m = r.u64s_exact("glm.mtp", 2)?;
            let (rows, hid) = (m[0] as usize, m[1] as usize);
            if rows > pos || hid > pos {
                bail!("snapshot: the MTP layer's state does not match the session");
            }
            let st = read_mla(r, "glm.mtp", &sh, rows, true, sh.mtp_pooled)?;
            let hid = r.rows("glm.mtp.hid", hid, sh.h)?;
            let ms = self.mtp.as_mut().expect("checked above");
            ms.st = st;
            ms.rows = rows;
            ms.hid = hid;
        } else {
            // (The session had dropped the layer's state: no more drafts, as there.)
            self.mtp = None;
        }
        self.spans = spans;
        self.pos = pos;
        self.checkpoints.clear();
        Ok(())
    }

    fn truncatable(&self) -> bool {
        self.free
    }
}

#[cfg(test)]
mod tests {
    use super::tiny::*;
    use super::*;

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// A tiny model of each kind: GLM-5.3, GLM-5.3 with its MTP layer, GLM-5.3-Flash (KDA
    /// layers, hyper-connections, pooled indexers) and GLM-5.4 (a loop of two layers run twice,
    /// its MTP layer).
    fn models(tag: &str) -> Vec<(&'static str, &'static Glm5Model<'static>)> {
        let mk = |name: &'static str, flash: bool, over: serde_json::Value, mtp: bool| {
            let dir = crate::testdir::path(&format!("glm-snap-{tag}-{}", name.len()));
            let cfg = tiny_checkpoint_with(&dir, flash, 4, 48, over);
            let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
            std::fs::remove_dir_all(&dir).ok();
            let mut m = Glm5Model::load(cfg, files, Quant::Bf16).unwrap();
            if mtp {
                m.load_mtp(files).unwrap();
            }
            (name, &*Box::leak(Box::new(m)))
        };
        vec![
            mk("GLM-5.3", false, serde_json::json!({}), false),
            mk("GLM-5.3 MTP", false, serde_json::json!({"num_nextn_predict_layers": 1}), true),
            mk("GLM-5.3-Flash", true, serde_json::json!({}), false),
            mk("GLM-5.4 MTP", false, tiny_loop_config(), true),
        ]
    }

    fn snap(s: &Glm5Session, path: &std::path::Path) -> u64 {
        let mut w = SnapWriter::new(std::fs::File::create(path).unwrap()).unwrap();
        s.write_state(&mut w).unwrap();
        w.finish(serde_json::json!({})).unwrap().1
    }

    /// A session written to a snapshot and read into a fresh one continues as the original,
    /// bit for bit: the logits of passes of one and several tokens, and the MTP layer's drafts;
    /// a session that goes back (GLM-5.3, GLM-5.4) goes back from the restored state as from
    /// the original. A snapshot of another of the models is refused.
    #[test]
    fn snapshot_round_trip() {
        let ms = models("rt");
        for (i, &(name, m)) in ms.iter().enumerate() {
            let v = m.cfg.vocab_size as u32;
            let t: Vec<u32> = (0..61).map(|i| (i * 11 + 5) % v).collect();
            let mut a = m.new_session();
            // (Passes of 7: an incomplete pool at the end for GLM-5.3-Flash.)
            crate::generate::prefill(m, &mut a, &t[..41], 7, &[]);
            a.checkpoint(2);
            let path = crate::testdir::path(&format!("glm-snap-{i}.oxsnap"));
            let bytes = snap(&a, &path);
            let mut b = m.new_session();
            let mut rd = SnapReader::open(&path).unwrap();
            assert_eq!(rd.kv_precision(), Some("f32"), "{name}");
            b.read_state(&mut rd).unwrap();
            rd.finish().unwrap();
            eprintln!("[{name}: 41 positions, {bytes} bytes]");
            assert_eq!(b.pos, 41);
            assert!(!b.has_checkpoint(41), "{name}: a checkpoint was restored");
            assert_eq!(b.truncatable(), !a.checkpointable(), "{name}");
            if m.mtp_depth() > 0 {
                let (x, y) = (m.mtp_draft_logits(&mut a, t[41], 3), m.mtp_draft_logits(&mut b, t[41], 3));
                assert!(!x.is_empty() && bits(&x) == bits(&y), "{name}: the MTP drafts");
            }
            for step in [&t[41..42], &t[42..49], &t[49..50]] {
                let (x, y) = (m.forward(&mut a, step), m.forward(&mut b, step));
                assert_eq!(bits(&x), bits(&y), "{name}: after the restore");
            }
            if b.truncatable() {
                let mut full = m.new_session();
                let mut cut = m.new_session();
                for (sess, n) in [(&mut full, 41), (&mut cut, 17)] {
                    let mut rd = SnapReader::open(&path).unwrap();
                    rd.keep_prefix(n);
                    sess.read_state(&mut rd).unwrap();
                    rd.finish().unwrap();
                    assert!(sess.truncate(17));
                }
                assert_eq!(
                    bits(&m.forward(&mut full, &t[17..22])),
                    bits(&m.forward(&mut cut, &t[17..22])),
                    "{name}: prefix restore"
                );
                assert!(a.truncate(44) && b.truncate(44));
                let (x, y) = (m.forward(&mut a, &t[44..53]), m.forward(&mut b, &t[44..53]));
                assert_eq!(bits(&x), bits(&y), "{name}: going back after the restore");
            }
            if m.mtp_depth() > 0 {
                let (x, y) = (m.mtp_draft_logits(&mut a, 3, 3), m.mtp_draft_logits(&mut b, 3, 3));
                assert!(!x.is_empty() && bits(&x) == bits(&y), "{name}: the MTP drafts after more passes");
            }
            // A model of another shape does not take it (GLM-5.3 and GLM-5.3 with MTP differ
            // only by the MTP layer's state, which a snapshot may lack: the engine's
            // fingerprint tells them apart).
            let (other, o) = ms[(i + 2) % ms.len()];
            let mut c = o.new_session();
            let mut rd = SnapReader::open(&path).unwrap();
            assert!(c.read_state(&mut rd).is_err(), "{name}: read by {other}");
            std::fs::remove_file(&path).ok();
        }
    }

    /// GLM-5.3-Flash: a restored session takes checkpoints and goes back to them as the
    /// original does (its KDA states and incomplete pools from the snapshot).
    #[test]
    fn flash_restored_session_takes_checkpoints() {
        let ms = models("cp");
        let (name, m) = ms[2];
        assert!(m.new_session().checkpointable(), "{name}");
        let v = m.cfg.vocab_size as u32;
        let t: Vec<u32> = (0..50).map(|i| (i * 5 + 1) % v).collect();
        let mut a = m.new_session();
        crate::generate::prefill(m, &mut a, &t[..21], 8, &[]);
        let path = crate::testdir::path("glm-snap-flash-cp.oxsnap");
        snap(&a, &path);
        let mut b = m.new_session();
        let mut rd = SnapReader::open(&path).unwrap();
        b.read_state(&mut rd).unwrap();
        rd.finish().unwrap();
        std::fs::remove_file(&path).ok();
        for s in [&mut a, &mut b] {
            m.forward(s, &t[21..27]);
            s.checkpoint(2);
            m.forward(s, &t[27..40]);
            assert_eq!(s.reachable(30), 27);
            s.cut_to(27).unwrap();
        }
        let (x, y) = (m.forward(&mut a, &t[40..47]), m.forward(&mut b, &t[40..47]));
        assert_eq!(bits(&x), bits(&y), "{name}: after going back to a checkpoint");
    }
}
