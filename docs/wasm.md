# WebAssembly and the browser

## WebAssembly

`.cargo/config.toml` turns on `simd128` for the wasm targets (every current engine supports it;
without it the scalar kernels are used, ~8x slower on Q8 decode) and raises the shared-memory
maximum for the threads target to 4 GiB. The model directory is passed in as a preopened directory:

```sh
# single-threaded, runs under Node's built-in WASI (node --experimental-wasi ... on older versions)
cargo build --release --target wasm32-wasip1 --no-default-features
# threads (wasi-threads): wasmtime up to v30 runs it; v31+ dropped the wasi-threads proposal
cargo build --release --target wasm32-wasip1-threads --no-default-features
wasmtime run -W threads=y -S threads=y --dir ~/.cache/oxinfer/hub/Qwen--Qwen3.5-0.8B::/model \
  target/wasm32-wasip1-threads/release/oxinfer.wasm --model /model --quant q8 -j 16 -p "Hello"
```

Qwen3.5-0.8B Q8, 18-core M5 Max, 17-token prompt:

| Build | Threads | Prefill | Decode |
|---|---|---|---|
| wasm32-wasip1, scalar | 1 | 9 tok/s | 4.6 tok/s |
| wasm32-wasip1, simd128 | 1 | 29 tok/s | 40 tok/s |
| wasm32-wasip1-threads, simd128 | 16 | 327 tok/s | 123 tok/s |
| native (NEON) | 18 | 373 tok/s | 184 tok/s |

Memory is 32-bit, so a model plus its quantized copy must fit in 4 GiB (`--quant q4` on a 2B
model is fine; the 27B models are not). No file mapping exists in WASI, so the checkpoint is
always read into memory.

## Browser (WebGPU)

(The same site runs on a native backend when `oxinfer web` serves it, with every model kind the
server has: see [The web GUI on this machine](web.md).)

The site has a Chat mode and an Image mode. Image mode loads SD 1.5 with the LCM-LoRA by default
(2.1 GB of fp16 weights plus 135 MB from Hugging Face). It uses four LCM steps without
classifier-free guidance. To reproduce the earlier preset, pass `?mode=image&sampler=euler_a`
(four Euler ancestral steps, about 8 s per 512x512 image on a busy M5 Max in Chrome).
SD-Turbo (2.6 GB) uses one step. A custom model can take LoRA files too
(`?lora=org/name/file.safetensors:0.8`, comma separated). A third preset, InstructPix2Pix (with the same LCM-LoRA, 4 steps), edits an
uploaded picture by instruction, and every model takes an input image and a mask (image-to-image,
inpainting; see [Editing images](stable-diffusion.md#editing-images)); headless Chrome produced the same edit as the
native build. Diffusion weights stay in JavaScript memory and the module converts
them tensor by tensor, so only the bf16 copy counts against the 4 GiB of wasm memory.

In **Settings**, choose the sampler and prompt syntax for each image or edit. Standalone links
accept `?mode=image&sampler=euler_a_trailing&prompt_syntax=compel`. Samplers include
`euler`, `euler_a` (default for custom models), `euler_trailing`, `euler_a_trailing`,
`dpmpp_2m` (also `dpms`), `dpmpp_2m_karras`, `dpmpp_2m_sde_karras`,
`unipc`, `ddim`, `kdpm2` and `lcm` (default on the two LCM-LoRA presets). Trailing spacing
starts at the final training timestep. Prompt syntax defaults to `plain`. Use `compel`
for weights like `fox++` or `(green pines)1.3` and multi-chunk prompts, or
`compel-truncate` for the same syntax with one chunk. This applies to both prompts.

For InstructPix2Pix edits, set `guidance` above 1 to use `image_guidance` (default 1.5).
Image guidance must be finite and nonnegative. Values below 1 disable both guidance
scales. These edits require an image and an instruction and do not accept a mask.
In JavaScript, pass `sampler`, `promptSyntax` and, for an instruction edit, `imageGuidance`
to `sdGenerate`. The sampler name overrides the older `ancestral` boolean. Passing
`imageGuidance: 0` to `sdGenerate` disables guidance for one image. The older
`sdSetInput` call still treats zero as a request for the default.

For SD 1.x images and edits, **CLIP skip** counts text encoder layers
backwards from 1, the final layer. **Hires fix** refines an enlarged
image in a second pass for text-to-image pipelines. See
[Stable Diffusion settings](web.md#stable-diffusion-settings) for controls
and limits. Larger images need more working memory in the browser.

A standalone link can set both options, for example
`?mode=image&clip_skip=2&hires_fix=1&hires_scale=1.5&hires_steps=8&hires_strength=0.5`.
In JavaScript, check `sdDefaults().clipSkipMax`, `hiresSupported` and
`sizeMultiple` after loading. Pass `clipSkip`, `hiresFix`, `hiresScale`,
`hiresSteps` and `hiresStrength` to `sdGenerate`. Setting a scale, step count
or strength enables the second pass. Explicitly disabling it while supplying
these options is an error. The progress callback counts the steps of both
passes together.

Small SDXL pipelines with both text encoders expose **SDXL framing**.
Standalone links accept comma-separated pixel pairs, for example
`?mode=image&original_size=1536,2048&crops_coords_top_left=0,64`.
When `sdDefaults().xl` is true, `sdGenerate` also accepts
`originalSize` and `targetSize` as `[height,width]`, `cropsCoordsTopLeft` as
`[top,left]`, and `negativeOriginalSize`, `negativeTargetSize` and
`negativeCropsCoordsTopLeft` for the negative prompt when guidance exceeds 1.
See [SDXL framing](stable-diffusion.md#stable-diffusion-xl) for defaults.
Use the native server for full-size SDXL checkpoints. A single weight file
must be smaller than 4 GiB in wasm32, and converted weights and working
memory must fit in the module together.

In Image mode, open **Additional LoRAs** to pick local `.safetensors` files or enter URLs or
Hugging Face paths. The default merges them once at load. To adjust strengths or change the
selection between images and edits, enable **Choose LoRAs per image** before loading. The
preset's LCM-LoRA stays fixed. Selecting adapters uses extra memory for the changed layers.
The browser releases each blend after use by default. Enable **Cache the last blend** to
reuse it when making several images with the same selection and strengths.

The JavaScript host supports both modes on one base. Register selectable files with
`putHostFile` so the module can reread them. Use unique IDs of 1–64 ASCII letters, digits,
dots, underscores or dashes, starting with a letter or digit. A request can select up to
eight in order, each with a scale from −4 to 4 (default 1). Set `loraCache` to 0–16 to
control how many blends stay warm. Leave it at 0 on memory-constrained devices.

```js
// With a diffusers folder already registered under /model.
engine.putHostFile('/ink.safetensors', new Uint8Array(await file.arrayBuffer()));
engine.sdLoad('/model', [], {
  adapters: [{ id: 'ink', path: '/ink.safetensors' }],
  loraCache: 0,
});
const params = { prompt: 'green pines', steps: 20, guidance: 7.5, seed: 42 };
const ink = await engine.sdGenerate({ ...params, loras: [{ id: 'ink', scale: 0.7 }] });
const base = await engine.sdGenerate(params);
```

The second argument of `sdLoad` still takes fixed `{ path, scale }` entries. Keep the files
unchanged until the next load. For a local test with generated weights, run
`cargo test --lib wasm_switchable_loras -- --ignored` from the repository root after
`npm run wasm` in `web/`.

The `web` feature (`src/web/`) turns the library into a plain C-ABI wasm module, no bindgen;
`cargo build-web` builds it as a `cdylib` for `wasm32-unknown-unknown` (the crate type is given on
the command line, so native builds never link a shared library). `web/` is the site deployed to
[GitHub Pages](https://karpeleslab.github.io/oxinfer/) by `.github/workflows/pages.yml`: a Vue 3 +
Vite app around the JavaScript host `web/src/lib/oxinfer.js`; it is not a crate. Downloads go to
the browser's Cache Storage, so a model is fetched once per browser. MLX checkpoints load too
(Gemma 4 E2B and E4B, Gemma 3 4B and Qwen3-4B from the mirror were checked in headless Chrome):
the host splits each one into shards of at most 1 GiB kept in JavaScript memory as it streams in,
since a 5 GB file fits neither one allocation nor a 32-bit module, and the module converts the
matrices into its own memory, then lets the host drop every shard but the embedding tables. The host registers the model files in the module's in-memory filesystem (streamed straight from
`fetch` or a local folder into module memory) and drives a chat session token by token.

GPU work goes the other way round: the module imports `gpu_upload` / `gpu_matmul`, which the
host implements with WebGPU (WGSL GEMM, 64x64 tile per workgroup, weights dequantized to f32 in
workgroup memory; ~3.9 TFLOP/s at 4096^3 on the M5 Max, ~0.7 ms per round trip). The module's
matmul call is synchronous while the buffer readback is asynchronous, so `gpu_matmul` is wrapped
in `WebAssembly.Suspending` and the generating exports in `WebAssembly.promising` (JavaScript
Promise Integration, Chrome 137+). Without JSPI or WebGPU the same page runs on the CPU.
WebGL is not used: it has no compute shaders.

```sh
cd web
npm install
npm run wasm                                       # cargo build-web, copied to public/oxinfer.wasm
npm run smoke                                      # the JS <-> wasm bridge, headless (Node)
OXINFER_MODELS=~/.cache/oxinfer/hub npm run dev    # local folders load as "./models/<folder>"
# or from Deno directly (Deno has WebGPU, but its readback polls every ~14 ms, so --cpu is as fast there):
deno run --allow-read --allow-env scripts/run.mjs --model ../models/gemma-4-E4B-it-q4 --cpu -p "Hello"
```

Point the page (or `run.mjs`) at a pre-quantized checkpoint (`--save-quantized`, see [Pre-quantized checkpoints](performance.md#pre-quantized-checkpoints)): it
downloads only the quantized bytes and uses them in place, and its `model-tables-*` shards stay in
JavaScript memory, read one row per token. That is what makes the larger models fit: E4B at Q4
puts 2.6 GB in wasm memory and 1.6 GB of per-layer embeddings in JavaScript. Plain bf16
checkpoints still work for small models (they are quantized in the module, which then holds both
copies).

Headless Chrome 155, Qwen3.5-0.8B Q8, 123-token prompt, single CPU thread (the browser build has
no threads):

| | Prefill | Decode |
|---|---|---|
| CPU (simd128) | 34 tok/s | 36 tok/s |
| WebGPU prefill, first turn (includes the weight upload) | 165 tok/s | 38 tok/s |
| WebGPU prefill, steady state | 231 tok/s | 38 tok/s |

Gemma 4 from pre-quantized Q4 files, same page, same 115-token prompt (second turn, weights
already on the GPU); the output text is identical with and without WebGPU, and 40 greedy tokens
from the wasm build match the native binary on the same file:

| Model | CPU prefill | WebGPU prefill | Decode |
|---|---|---|---|
| E2B-it Q4 | 10 tok/s | 124 tok/s | 7.7 tok/s |
| E4B-it Q4 | 5 tok/s | 125 tok/s | 4.0 tok/s |

Decode runs on one CPU thread and is bandwidth-bound (one core streams ~10 GB/s of Q4 weights).
The module has a 4 GiB address space. A single file streamed directly into module memory must
be smaller than 2 GiB.

MLX checkpoints with a `quantization` section in `config.json` can have larger safetensors files.
The browser reads them sequentially and keeps the weights in JavaScript memory. It splits at
tensor boundaries, rewrites the index and limits each resulting file to 1 GiB including the
aligned header. Each tensor must fit in one such file. The full set of shards still needs to fit
in host memory. Both URL and folder loads validate the data offsets and file length before
registering the shards.

The browser caches downloaded files in Cache Storage. For mirror files, the revision identifies
a cache entry even when the signed URL changes. The loader checks decoded sizes against the
mirror listing or a reliable Content-Length before committing an entry. It retries a failed
fetch or interrupted cache write once, starting the file from the beginning. If storage is full
or disabled it can stream directly into memory. A failed direct stream frees the unfinished
buffer. Retry the load to fetch that file again.

### Optional Chromium checks

Run these commands from `web/` after `npm run wasm`. The Playwright test serves a generated
one-layer Qwen3 model on localhost. It cuts off a compressed response during the first download,
checks that the next load hits Cache Storage and compares the greedy output from both loads.

```sh
npm install --no-save --package-lock=false playwright
npx playwright install chromium
npm run smoke:chromium
npm run smoke:chromium -- --gpu
OXINFER_MLX=/path/to/Qwen3-4B-4bit npm run smoke:chromium -- --gpu
```

`--gpu` requires WebGPU and JSPI. It checks that prefill uploads weights, compares four WGSL
matrix formats against a JavaScript reference and exercises GPU buffer reuse after a failed
readback. Extra arguments go to Chromium. For headless Linux with a Vulkan adapter, the flags
used for the NVIDIA run were `--enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan
--disable-vulkan-surface`. The optional `OXINFER_MLX` folder adds a real Q4 load and generation
and checks each host shard against the 1 GiB limit. This run needs enough memory for the model.

## Cargo features

The default features are `media` (oxideav image, audio and video decoding), `hf` (Hugging Face
fetching) and `gpu` (dynamically loaded backends). The `media` feature enables `oxideav` for
oxideav-core types in the API. See [Using oxinfer from oxideav](library.md#using-oxinfer-from-oxideav-and-other-crates).

Other optional features include `capi` and `web`. The browser module uses `web` on
`wasm32-unknown-unknown`. Use `--no-default-features` for a plain CPU build.
The tokenizer uses its pure-Rust regex backend when cross-compiling, so no C toolchain is needed.
