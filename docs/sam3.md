# SAM3 image segmentation

The `oxinfer::sam3` module finds instances of a concept in one RGB image.
Give it a short text prompt such as “red bicycle”. Each result contains a
confidence score, a bounding box and a binary mask at the original image
resolution. The current implementation covers text prompts and still images.
It does not implement point or box prompts, video tracking or training.

## Checkpoint

[facebook/sam3](https://huggingface.co/facebook/sam3) is gated. Obtain
access from the publisher and use an authorized local copy in Transformers
format. The Rust loader reads these files from one directory.

- `config.json` with model type `sam3`, or `sam3_video` with its detector
  configuration and `detector_model.` weights
- `model.safetensors` or its indexed shards, with F32, F16 or BF16 tensors
- `tokenizer.json`, or the CLIP `vocab.json` and `merges.txt` tables with
  `tokenizer_config.json`

The standalone Meta `.pt` layout and tracker-only checkpoints are unsupported.
Inference runs on the CPU in Rust. Python is only needed to regenerate
the test data.

## Rust API

Load once and reuse the detector. `rgb` contains three interleaved bytes
per pixel, in red, green, blue order, with no row padding.

```rust
use oxinfer::sam3::{Instance, Sam3, Sam3Options};
use std::path::Path;

fn bicycles(dir: &Path, rgb: &[u8], width: usize, height: usize)
    -> anyhow::Result<Vec<Instance>>
{
    let detector = Sam3::load(dir)?;
    let options = Sam3Options { max_masks: 8, ..Default::default() };
    detector.segment(rgb, width, height, "red bicycle", &options)
}
```

The standard checkpoint allows 32 CLIP tokens including start and end
markers. The loader rejects empty prompts and prompts exceeding the
position embedding table. `segment_with` also takes a callback receiving
the completed and total step counts. Return an error to cancel, including
after any transformer block.

| Option | Default | Effect |
|---|---:|---|
| `threshold` | 0.5 | Keep scores strictly above this probability. |
| `mask_threshold` | 0.5 | Mark pixels strictly above this probability as foreground. |
| `max_masks` | 100 | Return at most this many instances, in descending score order. Zero returns none. |

Scores multiply the query probability by the prompt presence probability.
Boxes contain `[left, top, right, bottom]` in original pixel coordinates.
The coordinates can extend past an image edge. A mask is a row-major
`width × height` array with 255 for foreground and 0 for background.
Each retained instance costs one byte per input pixel for its mask.

## Inference and checks

The standard detector resizes to 1008 × 1008 with antialiased bilinear
interpolation and normalizes each channel to [−1, 1]. Its vision transformer
uses tiled positional embeddings and axial rotary attention over local
windows and the full grid. The DETR encoder attends to the CLIP prompt.
The decoder refines boxes and predicts a separate presence score. Filtering
runs before the two high-resolution pyramid levels and the pixel decoder.
Mask probabilities are resized before thresholding.

The checked-in [tiny fixture](../tests/data/sam3_tiny) has deterministic
random weights, a 47 × 25 input and the prompt “Red cat”. Its 5 × 5 patch
grid exercises partially padded windows as well as global attention. Run
the Rust reference checks without network access or Python.

```sh
cargo test --offline --locked --no-default-features --lib -- sam3::
```

The tests compare token IDs, normalized pixels, both towers, DETR features,
box and presence predictions, unscaled mask logits and the returned
binary masks against Transformers. To regenerate the reference, use
[tools/sam3_reference.py](../tools/sam3_reference.py) with Transformers
5.5, CPU PyTorch, safetensors and Pillow.

```sh
python tools/sam3_reference.py /tmp/sam3-tiny
```

Add `--full` to create a random checkpoint with the standard 840 million
parameter architecture. Allow approximately 3.3 GiB of disk space.
These synthetic checks verify implementation parity. They do not measure
segmentation quality on the gated trained weights.
