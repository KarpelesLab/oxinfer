# Verifying against the reference

```sh
python3 -m venv venv && ./venv/bin/pip install torch transformers safetensors numpy
printf '<bos><|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n' > prompt.txt
./target/release/oxinfer --model models/gemma-4-E2B-it --prompt "What is the capital of France?" --dump-logits ours.bin
./venv/bin/python tools/ref_logits.py models/gemma-4-E2B-it prompt.txt ours.bin --generate 12
```

For images and videos (Qwen3.5-family, and Gemma 4 videos; the reference needs `torchvision`),
dump oxinfer's side without a system prompt and let `tools/ref_vl.py` run the processor and model:

```sh
M=~/.cache/oxinfer/hub/Qwen--Qwen3.5-0.8B
./target/release/oxinfer --model $M --image fox.png -p "Describe this image." --no-system --print-prompt > prompt.txt
./target/release/oxinfer --model $M --image fox.png -p "Describe this image." --device cpu --dump-mm ours --dump-logits ours.bin
./venv/bin/python tools/ref_vl.py $M --image fox.png --prompt "Describe this image." \
    --ours ours --ours-logits ours.bin --ours-prompt prompt.txt --generate 40
```

Image features are compared with the reference in float32 (`--dtype f32`, the default): run in
bf16, transformers' 27-layer Qwen tower is 2-10% in norm from its own float32 output on the
images tried. The tower alone, without loading a language model (`--weights` / `--tower FILE`
when only the shard holding `model.visual.*` is on disk, the first of Qwen3.8-27B's 18), against
the reference in both dtypes:

```sh
cargo run --release --example qwen_tower_dump -- $M fox.png ours --cpu
./venv/bin/python tools/ref_vl.py $M --image fox.png --tower --ours ours
```

Gemma 3 with an image is compared with `Gemma3ForConditionalGeneration` (transformers' Pillow
image processor; pixels, soft tokens, the last prompt logits, greedy steps, and the logits of
the plain causal mask that the image blocks' bidirectional attention must not give; see
[Gemma 3 images](multimodal-input.md#gemma-3-images)):

```sh
M=~/.cache/oxinfer/hub/unsloth--gemma-3-4b-it
./venv/bin/python -I tools/ref_gemma3_vision.py $M fox.png ref.safetensors --last 8 --gen 24
cargo run --release --example gemma3_vision_check -- $M ref.safetensors fox.png --cpu
cargo run --release --example gemma3_vision_check -- gemma-3-4b-it-Q4_K_M.gguf ref.safetensors fox.png
cargo run --release --example gemma3_vision_check -- --write-tiny tiny --gguf tiny.gguf --mmproj mmproj-tiny.gguf
```

Unlimited-OCR-2 is compared with the code in its checkpoint (`tools/ref_unlimited_ocr.py`: token
ids, pixel values, encoder features, packed embeddings, logits and the greedy reply; see
[Unlimited-OCR-2](ocr.md#agreement-with-the-reference)):

```sh
M=~/.cache/oxinfer/hub/baidu--Unlimited-OCR-2
./target/release/oxinfer --model $M --image page.png --device cpu --dump-mm ours --dump-logits ours.bin
./target/release/oxinfer --model $M --image page.png --device cpu --show-tokens > ours.txt 2> ours.log
./venv/bin/python tools/ref_unlimited_ocr.py $M --image page.png --ours ours --ours-logits ours.bin \
    --ours-log ours.log --generate 600
```

Unlimited-SVG is compared with a PyTorch transcription of the code in its checkpoint, which is
not executed (`tools/ref_unlimited_svg.py`: the same checks; `tools/unlimited_svg_tiny.py` for
the numbers of its unit tests; see [Unlimited-SVG](unlimited-svg.md#agreement-with-the-reference)):

```sh
M=~/.cache/oxinfer/hub/baidu--Unlimited-SVG
./target/release/oxinfer --model $M --image logo.png --device cpu --dump-mm ours --dump-logits ours.bin
./target/release/oxinfer --model $M --image logo.png --device cpu --show-tokens > ours.txt 2> ours.log
./venv/bin/python -I tools/ref_unlimited_svg.py $M --image logo.png --ours ours --ours-logits ours.bin \
    --ours-log ours.log --generate 4000
```

LFM3-Omni is compared with the code in its checkpoint too (`tools/ref_lfm3_omni.py`: log-mel
features, audio and image tokens, prompt ids, logits, greedy text, and for spoken replies the
speech codes and the codec's waveform; see [LFM3-Omni](lfm3.md#agreement-with-the-reference)).

Demucs is compared with the `demucs` package on raw float32 audio (`tools/ref_demucs.py`: one
forward pass tensor by tensor, or the whole track with its segments, overlap and shifts; see
[Demucs](demucs.md#accuracy)):

```sh
./venv/bin/python tools/ref_demucs.py clip clip.f32 --seconds 25
W=~/.cache/oxinfer/hub/facebookresearch--demucs/955717e8-8726e21a.th
cargo run --release --example demucs_check -- stages $W seg.f32 ours device=cpu   # seg.f32: 7.8 s at most
./venv/bin/python tools/ref_demucs.py --demucs ~/src/demucs stages $W seg.f32 ours
cargo run --release --example demucs_check -- track $W clip.f32 ours.f32 device=cpu
./venv/bin/python tools/ref_demucs.py --demucs ~/src/demucs track $W clip.f32 ours.f32
```

## The catalog against the hub

Every id of the catalog (`oxinfer --models`, the GUI's Models page) has to be something the
server can download. An ignored test checks that against the repositories as they are today,
from their listings alone (a few KB each; no weights are fetched):

```sh
cargo test --profile ci --lib hf::audit -- --ignored --nocapture
# OXINFER_AUDIT_OUT=audit.md   also writes the table there, with the files each id resolves to
# OXINFER_AUDIT_DIR=DIR        where the listings are kept (default: oxinfer-catalog-audit in the
#                              system's temporary folder); delete it to ask the hub again
```

For each entry it asks the hub for the listing (the mirror first, then huggingface.co, as a
download does; one request at a time; `HF_TOKEN` is used when set) and runs it through the
resolution the server's downloads and `hf::plan` use. A row is `FAIL` when the resolution errs,
names a file the listing lacks or takes no weight file, and the test fails; `gated` when the hub
refuses without a token that accepted the license (not checkable); `size?` when the resolved
files weigh less than 0.9 or more than 1.2 times the catalog's figure, which is to be looked at
(a second repository the loader fetches from, a vision projector, a figure for another
precision) and does not fail the test. Run it when the catalog changes; it is not part of CI,
which does not reach the network. On 2026-12-01: 157 ids, none failing, one gated
(`google/embeddinggemma-300m`), 22 `size?`.

Videos are compared as directories of frames (`ffmpeg -i clip.mp4 frames/%05d.png`, then
`--video frames --frames-fps 24` on both sides), so both read the same pixels.

Runtime interventions take the same JSON spec on both sides (`tools/ref_intervene.py` applies it
with PyTorch forward hooks; `--generate N --ours-ids IDS.json` also compares greedy text):

```sh
M=~/.cache/oxinfer/hub/Qwen--Qwen3.5-4B
./target/release/oxinfer --model $M --no-system -p "Write a short poem about the sea." --print-prompt > prompt.txt
./target/release/oxinfer --model $M --no-system -p "Write a short poem about the sea." --device cpu \
    --interventions spec.json --dump-logits ours.bin
./venv/bin/python tools/ref_intervene.py $M prompt.txt spec.json ours.bin
```

GGUF files of the Qwen3.5 family are compared with llama.cpp on the same file, greedy token by
greedy token: `tools/llama_logits_dump.cpp` (built against libllama) and
`examples/qwen_greedy_dump.rs` write the output row of the prompt's last position and of every
generated token, and `--compare` gives the number of identical steps and the largest
log-probability difference over the top 10 until the first different token:

```sh
G=model.gguf
cargo run --release --example qwen_greedy_dump -- $G "The history of the Roman Empire" 32 ours.bin --cpu --ids-out ids.txt
./lgdump $G 0 ids.txt 32 llama.bin 16        # MODEL NGL IDS_FILE N_GEN OUT.bin THREADS
cargo run --release --example qwen_greedy_dump -- --compare ours.bin llama.bin 248320
```

Chroma is compared with diffusers' `ChromaPipeline` stage by stage in float32 on the CPU
(`tools/ref_chroma.py`: the T5 states and text masks, the approximator's output, the activations
after the first double block and after the last block, each pass's velocity at any step, the
final latents and the image; see [Chroma](chroma.md#agreement-with-diffusers)). The reference
reads the oxinfer hub cache's copy of the repository by path:

```sh
M=~/.cache/oxinfer/hub/lodestones--Chroma1-HD
./venv/bin/python tools/ref_chroma.py $M out --stage inputs --size 512x512
OXINFER_FLUX_DUMP=out ./target/release/oxinfer --model $M --device cpu -p "a red fox" --negative "blurry" \
    --size 512x512 --steps 4 -o out/ours.png
./venv/bin/python tools/ref_chroma.py $M out --stage text -p "a red fox" --negative "blurry"
./venv/bin/python tools/ref_chroma.py $M out --stage transformer --size 512x512 --steps 4
./venv/bin/python tools/ref_chroma.py $M out --stage pipeline -p "a red fox" --negative "blurry" --size 512x512 --steps 4
./venv/bin/python tools/ref_chroma.py --compare out
```

On CUDA a transformer whose weights fit the card runs as whole device passes, which write the
velocities, latents and image but not the activations after the first double block and after
the last block (`--no-device-passes` gives the per-operation path and those dumps). The
device path was compared with the GGUF transformer on both sides (`--transformer FILE.gguf` of
the reference's transformer stage, `--model silveroxides/Chroma1-HD-GGUF:Q4_0 --device cuda`
on oxinfer's): see [FLUX.1](flux.md#whole-passes-on-cuda).
