use anyhow::{Result, bail};
use oxinfer::safetensors::{checkpoint_bytes, dfloat};
use std::path::Path;

const HELP: &str = "Lossless BF16 compression for local safetensors checkpoints

  oxinfer dfloat11 pack   MODEL_DIR NEW_DIR
  oxinfer dfloat11 verify PACKED_DIR
  oxinfer dfloat11 unpack PACKED_DIR NEW_DIR

pack writes an oxinfer DFloat11 checkpoint. verify checks the stream structure,
shapes and restart indexes. It cannot detect all changes to the weights.
unpack also reads upstream v0.2.0 dense Qwen3 and Llama groups.

Use --model PACKED_DIR --quant bf16 for direct inference. This expands weights
in host memory. On discrete CUDA GPUs, auto can compress selected projections
to keep a dense model on the GPU. Set OXINFER_CUDA_DFLOAT11=0 to disable it
or 1 to compress all eligible projections, even when BF16 already fits.
See docs/dfloat11.md for memory costs and compatibility.";

pub fn run(args: &[String]) -> Result<()> {
    let (op, input, output) = match args {
        [] => {
            println!("{HELP}");
            return Ok(());
        }
        [op] if matches!(op.as_str(), "--help" | "-h" | "help") => {
            println!("{HELP}");
            return Ok(());
        }
        [op, input] if op == "verify" => {
            let n = dfloat::verify(Path::new(input))?;
            println!("Validated {n} DFloat11 groups in {input}");
            return Ok(());
        }
        [op, input, output] if matches!(op.as_str(), "pack" | "unpack") => (op, Path::new(input), Path::new(output)),
        _ => bail!("{HELP}"),
    };
    let n = if op == "pack" {
        dfloat::pack(input, output)?
    } else {
        dfloat::unpack(input, output)?
    };
    let before = checkpoint_bytes(input);
    let after = checkpoint_bytes(output);
    println!(
        "{n} DFloat11 groups, {before} -> {after} weight file bytes ({:.2}%) in {}",
        100.0 * after as f64 / before.max(1) as f64,
        output.display()
    );
    Ok(())
}
