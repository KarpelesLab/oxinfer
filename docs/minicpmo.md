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

The model processes a whole image per attachment, without extra high-resolution
slices. An ordinary square image gives an 8 by 8 token grid. Video uses the
same encoder on frames in order, by default one frame per second up to 16.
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
according to the installed encoders. The web chat uses the same route.

## Verification

On the published Q4_K_M weights at revision
`b71cc2aa44bbd5d12baf3802a4aa334f46ac7c2b`, CPU chat transcribed a local
test sentence and identified the colors of circles in separate images.
A combined turn distinguished the color shown from the one in the spoken
sentence. The CLI recovered the order of three colors in a frame sequence.
The encoder tests compare with independent float32 calculations on the real
F16 sidecars. These checks cover Q4_K_M and whole images. The LCO variants
have a separate expert layout and have not been validated.
