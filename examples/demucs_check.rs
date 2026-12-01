//! Dumps what `tools/ref_demucs.py` compares with the reference package:
//!
//! ```sh
//! cargo run --release --example demucs_check -- stages MODEL IN.f32 OUT_DIR
//! cargo run --release --example demucs_check -- track MODEL IN.f32 OUT.f32 [key=value ...]
//! ```
//!
//! `IN.f32` is raw little-endian f32, stereo interleaved at 44.1 kHz. `stages` runs one forward
//! pass of the bag's first model over it (one segment at most) and writes every recorded tensor
//! as `OUT_DIR/NAME.f32` with a `shapes.json`; `track` separates the whole of it (the options
//! of `SeparateOptions`, plus `shift_offsets=a,b`, `device=`, `threads=` and `profile=1`) and writes the stems
//! as `[source][channel][sample]`.

use anyhow::{Context, Result, bail};
use oxinfer::demucs::{Demucs, DemucsOptions, SeparateOptions};

fn read_stereo(path: &str) -> Result<Vec<Vec<f32>>> {
    let b = std::fs::read(path).with_context(|| path.to_string())?;
    let v: Vec<f32> = b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    Ok((0..2).map(|c| v.iter().skip(c).step_by(2).copied().collect()).collect())
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [mode, model, input, out, rest @ ..] = args.as_slice() else {
        bail!("usage: demucs_check stages|track MODEL IN.f32 OUT [key=value ...]")
    };
    let mut lo = DemucsOptions::default();
    let mut o = SeparateOptions::default();
    let mut profile = false;
    for kv in rest {
        let (k, v) = kv.split_once('=').with_context(|| format!("{kv}: not key=value"))?;
        match k {
            "device" | "threads" | "cache_dir" => lo.set(k, v)?,
            "profile" => profile = v == "1",
            "shift_offsets" => o.shift_offsets = Some(v.split(',').map(|s| s.parse()).collect::<Result<_, _>>()?),
            _ => o.set(k, v)?,
        }
    }
    let dm = Demucs::load(model, &lo)?;
    let mix = read_stereo(input)?;
    let secs = mix[0].len() as f64 / 44100.0;
    let t0 = std::time::Instant::now();
    match mode.as_str() {
        "stages" => {
            let stages = dm.forward_stages(0, &mix)?;
            std::fs::create_dir_all(out)?;
            let mut shapes = serde_json::Map::new();
            for s in &stages {
                std::fs::write(format!("{out}/{}.f32", s.name), bytes(&s.data))?;
                shapes.insert(s.name.clone(), serde_json::json!(s.shape));
            }
            std::fs::write(format!("{out}/shapes.json"), serde_json::to_string(&shapes)?)?;
        }
        "track" => {
            let stems = dm.separate(&mix, 44100, &o)?;
            let flat: Vec<f32> = stems.stems.iter().flatten().flatten().copied().collect();
            std::fs::write(out, bytes(&flat))?;
        }
        _ => bail!("mode {mode:?}: stages or track"),
    }
    let el = t0.elapsed().as_secs_f64();
    if profile {
        oxinfer::prof::report(el, 1);
    }
    eprintln!(
        "[{mode}: {secs:.2}s of audio in {el:.2}s ({:.1}x real time), {} threads, {}]",
        secs / el,
        oxinfer::pool::threads(),
        dm.info().device
    );
    Ok(())
}
