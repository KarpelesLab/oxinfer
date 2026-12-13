# Extra tests with local inputs

Run [`tools/test_extra.py`](../tools/test_extra.py) from the repository root with Python 3.
Start with `--fixtures` for a check that needs no downloaded models. Choose the other
groups according to the weights and hardware available. Linux CI runs `--fixtures`,
the [benchmark example tests](performance.md#release-comparison-and-greedy-agreement)
and the 2048-pixel MiniMax-H3 reference case in addition to the normal suite.

```sh
python3 tools/test_extra.py --fixtures
python3 tools/test_extra.py --media --server-chat
python3 tools/test_extra.py --orpheus
python3 tools/test_extra.py --inkling-cuda /models/Inkling-2-Mini-Q8_0.gguf
```

The runner uses `cargo test --locked --offline --profile ci --all-features` and sets
`HF_HUB_OFFLINE=1` for the child processes. Fetch missing Rust dependencies first with
`cargo fetch --locked`. Put model files in the [usual cache](weights.md)
(`OXINFER_CACHE`, default `~/.cache/oxinfer/hub`) or set the local paths below. The runner
starts one group at a time with one test thread. It prints the exact Cargo command and
fails if any requested test fails or if the number of passing tests differs from the
number requested. Generated files live in temporary directories removed after each group.

## Choosing a group

| Option | Tests | Inputs and checks |
| --- | ---: | --- |
| `--fixtures` | 6 | Exports tiny Clef, FLUX.2 Klein, Kandinsky SR, MiniMax-H3 video and image, and SD3 checkpoints. Runs Compel with tiny text encoders and a positive/negative prompt. Checks for nonempty weights, a Clef record and both conditioning tensors. |
| `--media` | 4 | Needs FFmpeg with `lavfi`, `libx264`, PNG and WAV support. Compares file and decoded-frame inputs for Qwen and Whisper, then checks an SD Turbo image round trip through PNG. |
| `--server-chat` | 4 | Tests Anthropic messages and thinking signatures, chat and embeddings, structured outputs, forced calls and logprobs. Requires a local loopback listener, `Qwen/Qwen3-0.6B` and `BAAI/bge-small-en-v1.5`. Override with `OXINFER_E2E_CHAT` and `OXINFER_E2E_EMBED`. |
| `--server-speech` | 2 | Tests speech and voice chat over loopback using `LiquidAI/LFM3-Omni-2B` and `higurashi-ai/Haru-4B` (about 15 GB of weights together). Override with `OXINFER_E2E_OMNI` and `OXINFER_E2E_HARU`. |
| `--orpheus [MODEL]` | 1 | Compares CPU speech synthesis in a batch and one utterance at a time. Accepts a local model path or cached model ID. Needs the cached `hubertsiuzdak/snac_24khz` codec as well. |
| `--inkling-cuda PATH` | 2 | Needs an NVIDIA GPU and a local Inkling-2-Mini checkpoint. The Q8_0 GGUF weighs about 28 GB. Tests rollback by up to 64 positions and greedy decoding with prompt lookup. Also checks a draft model if available. |
| `--demucs` | 1 | Checks bass and hi-hat separation on CPU. Requires `facebookresearch--demucs/955717e8-8726e21a.th` in the model cache. The runner refuses to report a pass if the test would skip for lack of weights. |

For `--media`, the runner generates a two-second H.264 test pattern at 128×128 and
six frames per second without B-frames, saves its first frame as PNG, and generates
a 1.5-second 440 Hz tone at 16 kHz. The default models are `Qwen/Qwen3.5-0.8B`,
`openai/whisper-tiny` and `stabilityai/sd-turbo`. To use local directories, run

```sh
OXINFER_E2E_QWEN=/models/qwen OXINFER_E2E_WHISPER=/models/whisper \
  OXINFER_E2E_SD=/models/sd-turbo python3 tools/test_extra.py --media
```

For `--orpheus`, the positional model takes precedence over `OXINFER_TTS_MODEL`.
The default is `isaiahbjork/orpheus-3b-0.1-ft-Q4_K_M-GGUF:Q4_K_M`. The test uses
nine utterances and eight CPU threads by default. Set `OXINFER_TTS_N` (1–12),
`OXINFER_TTS_THREADS` or `OXINFER_TTS_QUANT` (`q4` or `q8` for safetensors) as needed.

## Inventory and individual checks

The Linux all-feature build at 0.0.38 (`8fd2cc6`) had 53 ignored tests. The count
varies with target and features. List the current set without executing the tests with

```sh
cargo test --locked --offline --profile ci --all-features \
  --lib --test server --test oxideav_e2e --test inkling_cuda_rollback -- --ignored --list
```

| At 0.0.38 | Count | How to exercise them |
| --- | ---: | --- |
| HTTP server | 11 | The two server groups above cover six real-model checks. The other five now run by default with generated Qwen weights. They cover repeated logprobs, cache restart, idle unloading and reloading, cancellation and concurrent chat. Set `OXINFER_E2E_CHAT` to a repository ID to exercise automatic model admission as well. |
| Media and CUDA integration | 6 | `--media` and `--inkling-cuda PATH` |
| Fixture exporters | 6 | `--fixtures` checks Rust exports. Use the reference scripts under [`tools/`](../tools/) for numerical comparisons with external implementations. |
| Released audio models | 2 | `--orpheus` and `--demucs` |
| MiniMax-H3 default reference size | 1 | `minimax_h3::tiny::tests::tiny_ref2va_default_edge` uses generated weights and a 2048-pixel short edge. Linux CI runs this separately. |
| Ergo | 5 | Set `OXINFER_ERGO_REF` to the output of [`ergo_tiny.py`](../tools/ergo_tiny.py) for `reference_dir`. The four release checks take `OXINFER_ERGO_DIR` and [case-specific settings](../src/ergo.rs) for layout, tokenizer, expert statistics and speed. |
| Tokenizer comparisons | 2 | Clef takes `OXINFER_CLEF_TOKENIZER` and `OXINFER_CLEF_TOKEN_CASES` from [`clef_tokens.py`](../tools/clef_tokens.py). GGUF takes `OXINFER_GGUF_TOK=FILE.gguf:MODEL_DIR:TEXT`. |
| LoRA training | 2 | Set `OXINFER_LORA_TRAIN_REF` to the output of [`ref_lora_train.py`](../tools/ref_lora_train.py), or provide `OXINFER_LORA_TRAIN_MODEL` and `OXINFER_LORA_TRAIN_PROFILE` for `real_weights`. |
| ONNX and PyTorch references | 2 | The ONNX test takes `OXINFER_OCRIA_MODELS` and `OXINFER_OCRIA_DUMPS`. The RNG test takes `OXINFER_TORCH_RANDN=FILE:SEED` for a raw little-endian f32 dump of `torch.randn`. |
| Kernel and throughput measurements | 12 | Two attention, two vision attention, four CUDA and one each for audio resampling, LoRA, MiniMax-H3 encoding and Unlimited-OCR. Select one by name on the relevant hardware. |
| Encrypted inference measurements | 3 | See [FHE](fhe.md) and the `fhe::circuit_tests::measure_` cases. Some take minutes. |
| Hub catalog audit | 1 | `hf::audit::catalog_listing_audit` contacts every catalog repository. Run it separately with network access. |

For a single external comparison, supply its inputs explicitly. Some raw Rust tests
return early when a variable is missing. For example, after generating the LoRA reference,
run

```sh
OXINFER_LORA_TRAIN_REF=/path/to/reference \
  cargo test --locked --offline --profile ci --all-features --lib -- \
  --ignored --exact lora_train::tests::reference --nocapture
```
