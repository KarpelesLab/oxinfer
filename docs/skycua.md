# SkyCUA-27B

[Accio-Lab/SkyCUA-27B](https://huggingface.co/Accio-Lab/SkyCUA-27B) proposes
GUI actions for a task and a screenshot. Use **Tools → Computer use**, the CLI,
`POST /v1/cua/act` or the [MCP](mcp.md) tool `oxinfer_cua_act`. Oxinfer never
captures a screen, clicks, types, opens links or runs a returned plan. Remove
sensitive information from screenshots. Check the proposed actions and their
effects before doing anything in another application.

## Start the local policy

The full 56.99 GB bundle contains a Qwen3.8-27B backbone and a separate
policy with action heads. Keep the root manifest, `backbone/` and `policy/`
together. The [upstream runtime](https://github.com/Accio-org/SkyCUA)
owns its GPU, model files and cache. Allow additional disk space for its
dependencies and GPU memory for activations and the KV cache.

The upstream vLLM setup uses Python 3.12, Linux x86-64, CUDA and uv. With
the Hugging Face CLI installed, run the following on the inference host.

```sh
git clone https://github.com/Accio-org/SkyCUA.git
cd SkyCUA
uv venv --python 3.12
. .venv/bin/activate
uv pip install -r requirements-vllm.txt
export MODEL="$PWD/models/SkyCUA-27B"
hf download Accio-Lab/SkyCUA-27B --local-dir "$MODEL"
python tools/verify_model.py "$MODEL"
skycua-serve --model "$MODEL" --backend vllm
```

Upstream also provides a [Transformers setup](https://github.com/Accio-org/SkyCUA#transformers-backend)
with `--backend transformers`. Keep the service bound to loopback. In another
terminal on the same host, check readiness and request one desktop proposal.

```sh
curl -fsS http://127.0.0.1:8000/readyz
oxinfer --model Accio-Lab/SkyCUA-27B --skycua-port 8000 \
  --image screen.png -p "Open the formatting menu"
```

To use the backbone alone for ordinary vision chat, point oxinfer directly
at the local `"$MODEL/backbone"` directory. That loads Qwen without the GUI
policy. Native load and quantization settings only apply to that separate model.

## Serve and discover

With the default `server` feature, start one of these on the same host as
`skycua-serve`. Use a separate port for oxinfer.

```sh
oxinfer web --skycua-port 8000 --model sky=Accio-Lab/SkyCUA-27B
# Or serve the HTTP API and MCP without the web UI
oxinfer serve --listen 127.0.0.1:8080 --skycua-port 8000 --model sky=Accio-Lab/SkyCUA-27B
```

The port alone registers the full repository ID. With the alias above, use
`sky`. Only startup registrations reach the service on `127.0.0.1`. API keys
have the same inference access over HTTP and MCP. A gateway can route a
request to the oxinfer peer that advertises the service. Only the worker
needs access to the SkyCUA port.

- Search the static catalog with `oxinfer --models --can computer-use`.
  A catalog match describes the bundle. The external service must be running
  separately. Oxinfer cannot estimate its speed or track its GPU residency.
- Use `GET /v1/models` or call `oxinfer_models` with
  `{"action":"oxinfer_cua_act"}` to find the configured ID. It has kind
  `computer-use`, capabilities `image-input` and `computer-use`, and runtime
  `skycua`. Its files can be outside oxinfer's cache even when it is usable.
- In the web UI, choose the model, screenshot, task and domain. The preview
  shows numbered points on the screenshot. **Record completed step** adds a
  reviewed step to history after you perform it. Choose a new screenshot to
  continue. **Clear history** starts a new episode.

## Request and response

Pass the same arguments to the MCP tool or the HTTP endpoint. For example,
to locate a control using an inline PNG on Linux, run

```sh
base64 -w0 screen.png | jq -Rs '{
  model: "sky", task: "Locate the formatting menu", image: .,
  domain: "grounding", mode: "skycua_fast"
}' | curl -fsS http://127.0.0.1:8080/v1/cua/act \
  -H 'Content-Type: application/json' --data-binary @-
```

| Field | Meaning |
| --- | --- |
| `model`, `task`, `image` | Required. Use the served ID, a nonempty instruction and a PNG or JPEG up to 16,777,216 pixels. Supply base64, a base64 data URL or a ready [temporary file ID](files.md). MCP also accepts an earlier `image_id` from the same key. |
| `domain` | `desktop` (default), `browser`, `mobile` or `grounding` for locating a target. |
| `mode` | `skycua_dual` (default) can defer to reasoning. `skycua_fast` uses the fast policy. `native_think` and `native_no_think` use the upstream backbone modes. |
| `max_new_tokens` | Optional generation limit from 1 to 16,384. |
| `request_id`, `episode_id`, `step` | An optional unique request ID, an ID shared across one task and a zero-based step. The step defaults to the history length. |
| `history`, `history_frames` | Confirmed steps and up to nine corresponding **pre-action** screenshots, oldest first. Each image follows the same rules as `image`. |
| `context`, `routing`, `capabilities` | Optional [SkyCUA v1](https://github.com/Accio-org/SkyCUA/blob/main/src/skycua/serving/types.py) context, routing state and list of supported action names. Defaults enable slow plan handoff and finish verification. |

Only supply screenshots you intend to send to the inference host. Paths
and HTTP URLs are unsupported. After expanding file IDs the request still
needs to fit oxinfer's body limit (64 MiB by default). The upstream service
accepts up to 96 MiB of JSON.

The response adds `model` to the upstream v1 result. Check `status` first.
An `error` carries `failure_kind` or `error_message`. A successful fallback
can also include the failure of a discarded attempt. Inspect `route.accepted`,
`route.reason`, `usage` and `timing_ms`. A nonempty `plan.terminal` marks
a stop such as `finished`, `needs_user`, `infeasible` or `grounding_refusal`.

Otherwise review `plan.actions` in order. Points are normalized `[x,y]`
from the top left. For example, `[0.25,0.5]` is one quarter of the way across
and halfway down the supplied image. After actually completing a step, append
`{"step":0,"accepted_route":"fast","plan":...,"feedback":"Menu opened"}`
to `history`, using the returned route and full plan. For a native turn also
include `native_response` from `plan.raw_text`. Send a fresh `image` and keep
the most recent nine previous screenshots in `history_frames`. The caller
maintains this history.

## DGX Spark check

The Transformers backend ran the [verified 27B bundle](https://huggingface.co/Accio-Lab/SkyCUA-27B/tree/776b59b67a309a631ce18260904ab1b257b3dd58)
on a DGX Spark with 128 GB unified memory, Linux aarch64, Python 3.12,
PyTorch 2.15.0+cu132, Transformers 5.27.1 and
[SkyCUA revision 41490cd3](https://github.com/Accio-org/SkyCUA/tree/41490cd327296e3fdfae4b166487cea679f2cfa6).
Use `skycua-serve --model "$MODEL" --backend transformers` on this setup.
Initial startup took about six minutes. Wait for `/readyz` to return HTTP 200.

On a synthetic 960 × 640 dialog, the CLI, HTTP API, MCP and web UI all
proposed a click at (690, 438) on a button centered at (692, 438). A second
MCP request used a JPEG and the previous PNG file ID to locate a different
button. Neither action was executed.

| Mode | Accepted route | Service time on the first dialog |
| --- | --- | ---: |
| `skycua_fast` | fast | 2.20 s |
| `skycua_dual` | fast | 3.11 s |
| `native_no_think` | native | 13.39 s |
| `native_think` | native | 33.78 s |

These are individual `timing_ms.server_total` observations after startup.
They exclude transfer to the inference host. The service used PyTorch's
reference implementations for causal convolution and Gated DeltaNet.
