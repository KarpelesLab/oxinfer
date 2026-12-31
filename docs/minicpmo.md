# MiniCPM-o 5.5 GGUF

[AtomicChat/MiniCPM-o-5_5-Uncensored-GGUF](https://huggingface.co/AtomicChat/MiniCPM-o-5_5-Uncensored-GGUF)
uses a Qwen3.5 MoE language model with 35 billion parameters, about 3 billion
active per token. oxinfer runs the language model, vision transformer and
Whisper encoder locally. It returns text. The speech decoder, acoustic
vocoder and continuous full-duplex conversation are outside this integration.

## CLI

```sh
model=AtomicChat/MiniCPM-o-5_5-Uncensored-GGUF:Q4_K_M
oxinfer --model "$model" --mmap --image photo.png --prompt 'Describe the picture.'
oxinfer --model "$model" --mmap --image page.png --pan-and-scan --max-soft-tokens 640 --prompt 'Read the labels.'
oxinfer --model "$model" --mmap --audio speech.wav --prompt 'Transcribe this clip.'
oxinfer --model "$model" --mmap --video clip.mp4 --video-frames 8 --prompt 'What changes?'
```

The default Q4_K_M download takes about 23.88 GB. For text only, add
`--mmproj none` to skip both encoders. To run local files, pass the main GGUF
to `--model` and keep the optional input files at the paths below relative to
its directory. You can also select the vision file with `--mmproj FILE`.

| File | Purpose | Size |
|---|---|---:|
| `MiniCPM-o-5_5-Uncensored-Q4_K_M.gguf` | Language model | 22.14 GB |
| `vision/MiniCPM-o-5_5-vision-F16.gguf` | Images and sampled frames | 1.11 GB |
| `audio/MiniCPM-o-5_5-audio-F16.gguf` | Audio input | 0.63 GB |

By default each image gets a single overview. A square image gives an 8 by 8
token grid. For small text and fine detail, `--pan-and-scan` adds up to nine
crops on photos larger than 448 × 448 pixels by area. The processor resizes
the image once for all the crops, then encodes them in row order on a shared
spatial grid. An 896 × 896 image uses 64 overview tokens and four crops of
64 tokens each. Encoding the extra crops and processing a longer prompt
both cost time. `--max-soft-tokens` limits the visual tokens per photo.
If the detail grid does not fit, the overview alone is used. The budget must
cover at least the overview. Delimiters and line breaks count separately.

Video uses the same encoder without detail crops on frames in order, by default one frame per second up to 16.
Supply sound separately with `--audio` if needed. The audio path uses mono
16 kHz samples, 30-second chunks and about ten embedding rows per second.
An audio clip must contain at least 1,281 samples after resampling.

## HTTP and MCP

```sh
oxinfer serve --model "omni=$model,mmap=1"
```

For `/v1/chat/completions` and `oxinfer_chat`, pass OpenAI messages with
`image_url`, `video_url` or `input_audio` user content parts. Multiple kinds
can appear in a turn. Audio takes base64 in `input_audio.data` and a format
such as `wav` in `input_audio.format`. The server lists the available inputs
according to the installed encoders. For detail crops, set `pan_and_scan` to
`true` and optionally set `max_soft_tokens` on the request or on individual
user messages. Message settings take precedence. The Responses API accepts
the same controls and keeps each image's settings in stored history. The
Messages API accepts the controls on the request. Web chat offers **Include
detail crops** when you attach an image. This setting travels with that
message when you continue the conversation.

Use `oxinfer_count_tokens` with the same Responses or Messages input to
budget a turn before sending it. The count includes delimiters, detail
grids and sampled frames. Audio length is measured after resampling.
Counting reads the media and can load the language model but skips the
vision and audio encoders. A generated [MCP image ID](mcp.md#reuse-a-generated-image)
can stand in for the image URL in both the count and the generation call.

## Verification

On the published Q4_K_M weights at revision
`b71cc2aa44bbd5d12baf3802a4aa334f46ac7c2b`, CPU chat transcribed a local
test sentence and identified the colors of circles in separate images.
A combined turn distinguished the color shown from the one in the spoken
sentence. The CLI recovered the order of three colors in a frame sequence.
The encoder tests compare with independent float32 calculations on the real
F16 sidecars. On the same 896 × 896 image, HTTP chat read four labels in
the correct order with either setting. The whole prompt used 102 tokens
with the overview and 367 with the crops. An 80-token visual budget
restored the 102-token prompt. The LCO variants have a separate expert
layout and have not been validated.

## Performance

On eight Threadripper 9970X cores, the CPU audio encoder now packs the
attention keys and values once per layer for complete blocks of audio.
Each second sees the same prefix as before. In two timing runs with the
published F16 encoder, median encoding time fell by 16–22% for 12 seconds
of audio and 31–38% for 30 seconds. One run processed the 30-second clip
in 1.92 seconds, down from 2.80. The measurements cover mel extraction
through pooling and exclude model loading and text generation. Embedding
bytes matched the previous implementation at 13 input lengths, including
a partial final second and a clip crossing the 30-second boundary.

For concurrent text generation, see [Metal batching on M3 Ultra](metal-batching.md)
and [CUDA plans on GB10](cuda-plans.md#minicpm-o-55-on-gb10).
