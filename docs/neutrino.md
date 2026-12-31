# Neutrino-2 with a local Fermion server

Powered by Neutrino, Fermion Research.

[`FermionResearch/Neutrino-2`](https://huggingface.co/FermionResearch/Neutrino-2)
is a 26.4B looped model based on Inkling-2 Mini. The Apple silicon
checkpoint is 4.84 GB and the NVIDIA checkpoint is 4.80 GB. The optional
draft adds about 0.13 GB. The two `.weights` formats require Fermion.
For direct loading in oxinfer, [Inkling-2 Mini](inkling.md) is a different
checkpoint that runs on the native backends.

## Start the runtime

Review the [Fermion Community License 1.1](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md)
and the runtime's terms before using it. Commercial use can require
registration or a separate license. Follow [Fermion's installation
instructions](https://www.fermionresearch.com/docs/quickstart/) for your
platform. Its server handles model downloads, verification, memory,
speculation and context length.

```sh
fermion serve neutrino-2
```

The default address is `127.0.0.1:8000`. Keep this port private. The
adapter ships with the oxinfer `server` feature and is disabled until you
pass `--fermion-port PORT`. Oxinfer never starts Fermion or downloads its
weights. If you plan to work offline, finish Fermion's own setup first.

## Use it from oxinfer

For one text prompt, use `-p` or standard input.

```sh
oxinfer --model FermionResearch/Neutrino-2 --fermion-port 8000 \
  --reasoning-effort low -n 512 -p 'Explain why the sky is blue.'
```

The CLI defaults to `none` for reasoning. Use `--think` for `medium`, or
choose `none`, `low`, `medium` or `high` explicitly. Answer text goes to
standard output and any separate reasoning goes to standard error.

For the web UI, OpenAI clients and MCP, run this in another terminal.

```sh
oxinfer serve --fermion-port 8000 --model n=FermionResearch/Neutrino-2
```

Omit `--model` to serve it under the full repository ID. The port is a
server option, also available as `fermion_port` in the configuration.
Set load options in Fermion. The usual oxinfer inference keys can use this
model. Clients can send text and tool messages through
`POST /v1/chat/completions` or the MCP tool `oxinfer_chat`.

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"n","messages":[{"role":"user","content":"What is a token?"}],
       "max_completion_tokens":512,"reasoning_effort":"none","stream":true}'
```

Include the usual bearer key on protected listeners. With MCP, try
`{"model":"n","prompt":"What is a token?","reasoning_effort":"none"}`.
Use `thinking_budget` and `enable_thinking` for explicit limits.
Without an effort setting the server leaves the choice to Fermion.

## Scope and availability

- Oxinfer calls the fixed chat endpoint on IPv4 loopback. It sends no
  oxinfer key or peer headers and follows no redirects. Only the operator
  can choose the port. The local connection uses plain HTTP.
- `oxinfer_catalog` reports this checkpoint as catalog-only for native
  loading. Look for `runtime: "fermion"` in `oxinfer_models` or
  `/v1/models`. This means a configured route. Fermion manages residency,
  so native `loaded`, `downloaded` and `cached` fields can all be false.
  An unavailable local server returns HTTP 503.
- Chat supports a single choice, optional SSE streaming and tool calls.
  Media, learning profiles, token IDs, structured output, log probabilities,
  the Responses API and cluster splitting are unavailable for this route.
- Automated tests use a loopback server that implements the published
  chat protocol. Real Neutrino-2 output and performance remain unverified.
