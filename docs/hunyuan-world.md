# HunyuanWorld-1.0

`oxinfer world` generates a 360° panorama from text or a photo and builds a
textured 3D scene from it. It also accepts an existing 2:1 equirectangular
image. Computation runs locally. The first use of a model id downloads its
weights. Use local paths and `--offline` to run without network access.

```sh
# Text to a panorama. A PNG stops after the image stage.
oxinfer world -p 'A rocky coast at sunset with pine trees, breaking waves and a lighthouse.' \
    -o coast.png

# A perspective photo to a scene. Keep the panorama for later edits.
oxinfer world --init-image beach.jpg -p 'A sheltered cove in the evening' \
    --save-panorama cove.png -o cove.glb

# Reconstruct an existing panorama. No FLUX weights needed for this step.
oxinfer world --panorama coast.png --sky --foreground lighthouse \
    --save-depth coast.f32 --mesh-stride 2 -o coast.glb --viewer coast.html
```

`--model tencent/HunyuanWorld-1` selects the same pipeline. The name
`HunyuanWorld-1.0` also works. The default output is `world.glb`. Use
`oxinfer world --help` for the full command line.

## Checkpoints

[Tencent's release](https://huggingface.co/tencent/HunyuanWorld-1) contains
four adapters. Each has its own directory containing `lora.safetensors`.
oxinfer chooses the appropriate adapter and checks its tensors before loading
the base model. These are the defaults from the generation demos.

| Mode | Tencent directory | Base | Guidance | True CFG | Seed |
|---|---|---|---:|---:|---:|
| Text | HunyuanWorld-PanoDiT-Text | FLUX.1 dev | 30 | off | 42 |
| Photo | HunyuanWorld-PanoDiT-Image | FLUX.1 Fill dev | 30 | 2 | 42 |
| Scene completion | HunyuanWorld-PanoInpaint-Scene | FLUX.1 Fill dev | 30 | 5 | 25 |
| Sky completion | HunyuanWorld-PanoInpaint-Sky | FLUX.1 Fill dev | 20 | 5 | 25 |

The official [dev](https://huggingface.co/black-forest-labs/FLUX.1-dev)
and [Fill dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev)
repositories require access. Use an authorized Hugging Face token via
`HF_TOKEN` or point `--base` at a compatible local diffusers folder. See
[Tencent's license](https://huggingface.co/tencent/HunyuanWorld-1/blob/main/LICENSE)
for geographic and use restrictions. The base models and each auxiliary
checkpoint have their own terms.

`oxinfer world --download-only` fetches and validates the four adapters.
Add `--world-mode text`, `image`, `scene` or `sky` to fetch just one. A normal
run fetches only the adapters it needs. FLUX and the auxiliary models are
separate downloads. To verify the adapter cache against the hub, use
`oxinfer --model tencent/HunyuanWorld-1 --verify`.

To prepare the default depth and text mask models for offline reconstruction,
run these once while connected.

```sh
oxinfer --model Ruicheng/moge-vitl --download-only
oxinfer --model CIDAS/clipseg-rd64-refined --download-only
oxinfer world --offline --panorama coast.png --sky -o coast.glb
```

For a smaller transformer, [FLUX GGUF support](flux.md) also works here.
For example, these commands share the text encoders, scheduler, tokenizers
and VAE. The first uses a 64-channel dev transformer and the second a
384-channel Fill transformer.

```sh
oxinfer world --base unsloth/FLUX.1-Kontext-dev \
    --transformer city96/FLUX.1-dev-gguf:Q4_0 \
    --text-encoder city96/t5-v1_1-xxl-encoder-gguf:Q8_0 \
    -p 'A lakeside village in the morning' -o lake.png

oxinfer world --base unsloth/FLUX.1-Kontext-dev \
    --transformer YarvixPA/FLUX.1-Fill-dev-GGUF:Q4_0 \
    --text-encoder city96/t5-v1_1-xxl-encoder-gguf:Q8_0 \
    --init-image boat.jpg -p 'A boat at a wooden pier' -o pier.png
```

To run from disk, give `--model` the root of the Tencent directory tree.
`--transformer`, `--text-encoder` and `--vae` accept local paths. A base
supplied as float weights can be quantized at load with `--quant q8` or
`--quant q4`. A GGUF keeps its own quantization.

## Generation and inpainting

The default is 1920×960 and 50 steps. `--size` takes a 2:1 resolution with
height divisible by 16. Try `--size 512x256 --steps 4` to check a setup.
The smaller preview sacrifices detail. `--guidance` controls the distilled
guidance input. `--true-cfg` above one uses a second transformer pass when
a negative prompt is available. `--seed` controls oxinfer's random generator.
The same seed in PyTorch produces different noise.

The image pipeline projects a perspective photo into an 80° field of view
and outpaints the surrounding scene. To supply a custom projection, use
`--world-mode image --init-image projected.png --mask repaint.png`. A mask
without an explicit mode selects scene completion. In these calls white
means **repaint**. Use matching panorama and mask dimensions.

```sh
oxinfer world --world-mode scene --init-image coast.png --mask remove.png -o empty.png
oxinfer world --world-mode sky --init-image empty.png --mask non-sky.png -o sky.png
```

`--world-sr auto` doubles the panorama dimensions with the
[RealESRGAN x2plus](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.1)
checkpoint. A local `.pth` path also works. The network sees wrapped
longitude margins. Upscaling happens before saving the panorama or
reconstructing the scene, so any supplied scene masks and distances must
match the **doubled** dimensions. This step is optional and can be expensive.

## Image API

Give each adapter its own model id in the [local server](server.md).
`world_mode` is a model setting and defaults to `text`. Server model options
`base`, `transformer`, `text_encoder`, `vae`, `quant` and `device` work as for
FLUX. For example, to serve text panoramas and scene completion using the
official bases with access already granted, run

```sh
oxinfer serve --listen 127.0.0.1:8080 --no-auto-models \
    --model pano=tencent/HunyuanWorld-1,world_mode=text \
    --model repaint=tencent/HunyuanWorld-1,world_mode=scene
```

In the local web interface, open **Create → Image** and choose the registered
model. For text and perspective photos, choose a 2:1 output size. The default
is 1920 × 960. For scene and sky edits, supply a panorama and a matching
white-to-repaint mask. Masked edits keep the input dimensions. You can leave
the description blank for edits and use the adapter defaults for guidance,
true CFG scale and steps. The model lists expose the selected adapter as
`world_mode`, including when the server hides the model path from a user key.

Use JSON for text generation and multipart uploads for edits. The examples
save the returned PNGs using `jq` and `base64`.

```sh
curl -fsS http://127.0.0.1:8080/v1/images/generations \
    -H 'Content-Type: application/json' \
    -d '{"model":"pano","prompt":"A lighthouse on the coast","size":"1024x512","steps":20}' \
    | jq -r '.data[0].b64_json' | base64 -d > coast.png

# Paint the part to replace white in a matching 1024×512 mask.
curl -fsS http://127.0.0.1:8080/v1/images/edits \
    -F model=repaint -F image=@coast.png -F mask=@remove.png -F 'prompt=An empty beach' \
    | jq -r '.data[0].b64_json' | base64 -d > beach.png
```

Use `world_mode=image` for photo outpainting or `world_mode=sky` for sky
completion. Scene and sky require a 2:1 image and matching mask. Photo
outpainting takes one perspective photo, or a projected panorama with a
mask. Include `prompt` in every request. Edits accept an empty prompt.
Masked edits default to the input size. API sizes must be 2:1 with height
64 to 2048, divisible by 16. You can set `guidance`, `true_cfg_scale`,
`negative_prompt`, `seed` and `steps`, or request progress with `stream`.
For 3D export, pass the resulting PNG to `oxinfer world --panorama` or
reuse its [file ID](files.md) in the next request.

## Export a 3D scene over HTTP

HTTP export requires a server built with the `media` feature.
The native web UI offers **Tools → Depth → 3D panorama**. For an agent
use `oxinfer_world`. Over HTTP send this JSON to `POST /v1/images/world`
with your own model alias and file ID.

```json
{
  "model": "depth-pro",
  "image": "file-…",
  "response_format": "glb",
  "mesh_stride": 2,
  "max_depth_jump": 0.1,
  "file_mode": "reference"
}
```

Use a 2:1 panorama up to 4096×2048. The model is a registered Depth Pro
checkpoint. It estimates radial distances from twelve perspective views.
To reuse an earlier map, omit `model` and set `depth_map` to the file ID
of the float32 result from this endpoint. The ordinary image depth API
returns optical-axis depths and cannot supply this radial map directly.
Inputs also accept inline base64 or base64 data URLs.

Select `glb` (default), `ply`, `viewer` (standalone HTML) or `f32`
(radial distances). With reference mode, download the file using the
top-level `download_url`. Otherwise the response contains the bytes.
Save the viewer with an `.html` extension and open it locally. Set
`backdrop` to false to leave gaps in GLB. `mesh_stride` ranges from 1
to 64 and defaults to 2. The server limits the sampled grid to 2,097,152
points and the total layer texture area to 32 Mi pixels.

For separate layers supply `foreground_masks` with at most eight
same-size white-on-black masks in near-to-far order, and an optional
`sky_mask`. A mask can be the file ID of a SAM 3 result. The export
route splits visible surfaces. The CLI also offers automatic text masks,
MoGe, layer filling and saving intermediate files.

## Layers and depth

The default depth model is [MoGe v1 ViT-L](https://huggingface.co/Ruicheng/moge-vitl).
`--depth-model` also accepts its local `model.pt`, a folder containing that file,
or [Depth Pro 2](depth.md), for example `apple/DepthPro2-S`. Each model sees
twelve overlapping 90° perspective views. oxinfer converts their optical-axis
depths to radial distances, aligns their scales from the overlaps, and blends
them across the sphere. The far plane is the 99.9th percentile of valid
predictions. Missing and more distant predictions go to this plane to keep
outliers near the horizon from setting the scale of the sky. Distances
supplied through `--depth-map` bypass this step.
MoGe gives relative scene scale. Depth Pro uses the known focal length.

`--foreground LABEL` makes one layer per label, nearest first. `--sky` selects
a separate sky shell. Text selections use local
[CLIPSeg RD64 refined](https://huggingface.co/CIDAS/clipseg-rd64-refined)
on overlapping windows, with `--mask-threshold 0.5` by default.
`--segment-model DIR` selects a local copy. For exact selections use
`--fg-mask FILE` and `--sky-mask FILE`. White means **include in this layer**.
Earlier foreground selections take precedence where masks overlap.

```sh
# Use hand-edited masks and saved distances. This path needs no checkpoint.
oxinfer world --offline --panorama coast.png --depth-map coast.f32 \
    --fg-mask lighthouse.png --sky-mask sky-region.png --layers-dir layers -o coast.ply

# Fill behind objects and extend the sky using the two PanoInpaint modes.
oxinfer world --panorama pier.png --foreground boat --foreground pier --sky \
    --inpaint-layers --layers-dir completed -o pier.glb
```

Without `--inpaint-layers` each visible pixel belongs to just one layer.
With it, oxinfer removes each selected foreground in order, preserves
the surrounding RGB, reuses depth predictions for unchanged camera views,
and puts newly revealed surfaces behind the removed object. The sky is
completed last. For a combined text-to-scene run, `--fill-base` and
`--fill-transformer` can supply the separate Fill weights.

Both `--save-depth` and `--depth-map` use raw little-endian float32, one
positive finite distance per pixel in row-major order, starting at the top
left. A supplied map also sets the scale for hidden layers, whose depths are
constrained behind the foreground. For fresh predictions behind objects,
omit `--depth-map`.

## Viewing and limitations

With `--viewer coast.html`, open the HTML file directly in a WebGL 2
browser. It contains the GLB and works offline. Drag or use the arrow keys
to look around, scroll to zoom and use WASD to move a short distance.
**Reset** or Home returns to the camera and shows all layers. The layer
menu lets you hide individual meshes. **Save GLB** extracts the original
file. The embedded copy adds about a third to the size of the GLB because
the viewer stores it as base64.

Open the GLB with its embedded camera at the origin. It looks down −Z with
Y up. Each layer has its own mesh and unlit material. Layers that use the
same panorama share one embedded PNG. If every surface has gaps, a separate
`backdrop` sphere shows the last panorama behind the cuts. Hide it to
inspect the geometry or use `--no-backdrop` to omit it entirely. The
binary PLY uses vertex colors and Z up. `--layers-dir DIR` writes the RGB
and mask for each layer, plus a `mesh_layerN.ply` for every nonempty mesh.

For lighter geometry use `--mesh-stride 2` or higher. GLB textures retain
their resolution. Triangles crossing a depth jump greater than 10% of the
nearer distance are cut. Tune `--max-depth-jump` to trade holes against
stretched edges, or set it to zero to disable this cut.

These scenes are intended for viewing near the original camera. Large
translations can expose missing surfaces or inpainting artifacts. The native
Rust pipeline uses Tencent's generation adapters. Its text masks use CLIPSeg
in place of the [reference demo's](https://github.com/Tencent-Hunyuan/HunyuanWorld-1.0)
Grounding DINO and ZIM combination. The alignment, mesh construction and
optional super-resolution order also differ from that demo. Draco export
and the Python demo's acceleration extensions are outside this implementation.

## Local checks

These single runs used Tencent's adapters with Q4_0 transformers, a Q8_0 T5
encoder and eight CPU threads. The times cover panorama generation including
loading and writing the PNG. Depth, segmentation and mesh export are separate.
The photo runs use two transformer passes per step.

| Device | Mode | Size | Steps | Input precision | Denoising | Total |
|---|---|---|---:|---|---:|---:|
| RTX 5080 16 GB | Text | 1920×960 | 20 | `--inputs half` | 49 s | 58 s |
| RTX 5080 16 GB | Photo | 1920×960 | 50 | default | 502 s | 517 s |
| M3 Ultra | Photo | 1024×512 | 26 | `--inputs half` | 118 s | 123 s |

In a separate four-step 512×256 text check on the RTX 5080, denoising
took 99.65 s with per-operation execution and 2.87 s with the adapter in the
CUDA pass. Both runs used the same seed and half inputs. The mean absolute
pixel difference was 0.22 on the 0–255 scale. System load varied between runs.
