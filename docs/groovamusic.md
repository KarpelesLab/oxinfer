# GroovaMusic Producer

`oxinfer music` connects a local checkpoint to the separately installed
[inclusionAI/GroovaMusic](https://github.com/inclusionAI/GroovaMusic) inference program.
The released Producer takes a style description and structured lyrics. Its MSVAE
decoder writes a 48 kHz stereo PCM16 WAV. The release omits the Composer agent
and its image input.

Read the [GroovaMusic Academic Research License](https://huggingface.co/inclusionAI/GroovaMusic/blob/main/LICENSE.txt)
before downloading. It limits use to noncommercial academic research and prohibits
production deployment and generation services for others. oxinfer includes neither
the upstream code nor the weights. The web catalog provides setup instructions and
a command to copy. MCP can discover the model with `oxinfer_catalog` and the
`text-to-music` capability. HTTP and MCP do not serve music generation.

## Prepare the runtime

Use a CUDA machine and a Python environment compatible with the upstream PyTorch
and FlashAttention requirements. Review the upstream code before running it.
The command line adapter targets [this interface](https://github.com/inclusionAI/GroovaMusic/blob/93e17df9332a83ea4ce8ccafe55381a8af42f783/infer.py).

```sh
git clone https://github.com/inclusionAI/GroovaMusic.git
cd GroovaMusic
git checkout 93e17df9332a83ea4ce8ccafe55381a8af42f783
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
export OXINFER_GROOVA_RUNTIME="$PWD"
cd ..
```

Use `--runtime DIR` to select a different checkout and `--python EXE` to select
its interpreter. The adapter starts only the explicitly configured checkout's
`infer.py`. The checkpoint directory supplies data.

## Run a local experiment

Prepare `request.json` with two UTF-8 strings, `style_prompt` and `lyrics`.
Use your own lyrics. Section tags such as `[verse]`, `[chorus]` and `[outro]`
preserve structure. Alternatively pass the description and a text file directly.

```sh
oxinfer music --input request.json -o song.wav
oxinfer music --prompt 'Sparse piano and brushed drums' --lyrics-file lyrics.txt -o song.wav
```

The first invocation with the default model downloads approximately 12.39 GB
from [Hugging Face](https://huggingface.co/inclusionAI/GroovaMusic).
`--download-only` fetches the license, tokenizer, configuration and both
safetensors files without starting Python. `--cache-dir DIR` overrides the cache.
For a prepared checkpoint use `--offline --model DIR` and point to the root
containing `config.json`, `groova/` and `msvae/`. The runtime receives the local
directory and a temporary JSON file. Hub access is disabled for the child process.
Only a complete WAV replaces the requested output file.

`--backend native` is the upstream default. A compatible local SGLang installation
can use `--backend sglang`. `--cot` enables optional ABC planning and `--streaming`
lets the runtime decode and append audio in chunks to its temporary file. The
finished track is available after the process exits. There is no live HTTP stream.
