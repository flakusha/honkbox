# Media capabilities: ControlNet, vision chat, audio

For exact request fields, wire error codes, statuses, and ranges, use the checked-in
[OpenAPI document](../../packages/web-ui/src/gen/openapi.json), the live
`GET /v1/openapi.json`, or the generated
HTML reference served at `/api-docs/index.html` (`bun run docs:api`). This guide
covers capability meaning, defaults, and operational caveats.

## ControlNet

`comfy:controlnet/*` weight files are discovered by the model
scan (kind `controlnet`, listed in `GET /v1/models`).
`POST /v1/images/generations` accepts the extension fields `controlnet`
(catalog slug/alias), `control_image` (base64 PNG), and optional
`controlnet_strength` (default 0.9). Validation rejects incomplete pairs,
invalid image bytes, unknown slugs, and out-of-range strengths; it never
silently clamps a request. A valid pair is applied by the sd-cpp pipeline:
the weights load with the model context and the conditioning image (sent
preprocessed, e.g. a depth or edge map; the engine resizes it) steers the
render. A backend that cannot apply control returns an explicit unsupported
response rather than silently ignoring it.

## Placement headers

`POST /v1/images/generations` and `POST /v1/images/edits` accept an
optional `X-Honkbox-Placement` header with the per-module grammar
`te=<device>,vae=<device>,diffusion=<device>` or the `all=<device>`
shorthand. Devices are `cpu` and `vulkan0`; modules other than `te`,
`vae`, and `diffusion` are refused. The header is admitted before the
GPU lease: a refused placement is a `409` naming the offending key
(codes `placement_unknown_module`, `placement_duplicate_module`,
`placement_unknown_device`, `placement_malformed`,
`placement_device_unavailable`, `placement_unsupported`), with no lease
and no job. An accepted placement changes nothing about admission (one
lease, one device); it is recorded per job as the `placement` bundle
annotation carrying the requested/admitted/residency triple. Without
the header, or with a blank one, the routes run their exact
pre-existing path.

## Vision chat (mmproj, REQ-8)

An LLM weights file with a sibling mmproj
projector (`mmproj*.gguf` in the same directory, the HF multimodal-repo
convention) is discovered automatically at catalog time — such entries
report `capabilities.vision: true` and `modalities: ["text", "vision"]`
in `GET /v1/models`, and the chat pipeline loads the projector alongside
the model. All three chat routes (`POST /v1/chat`, `/v1/chat/stream`,
`/v1/chat/completions`) then accept OpenAI-style content-parts arrays:
`image_url` parts accept inline data URIs only; the server decodes the
bytes locally and never fetches remote URLs. Media markers retain their
position in the message and pass through llama.cpp's mtmd projector before
text generation. Image content on a text-only model (no sibling projector or
operator `capabilities.vision = true` override) is rejected rather than
silently flattened. A projector file itself (`mmproj*.gguf`) is listed by the
scan but is not chat-capable (`capabilities.chat: false`): it is a component,
not a model. Malformed image payloads are rejected rather than ignored.
Default-on: the mtmd path compiles via feature `llm-vision` →
`honkbox-llm-worker/vision`, and the `[patch.crates-io]` llama-cpp-sys-4
vendor patch (workspace `Cargo.toml`, applied by
`bun scripts/vendor-patches.ts sync`) adds the missing `vendor-hash`
link directive its `mtmd-helper.cpp` references — so the default build
serves image input on models with a sibling mmproj projector.
`--no-default-features` builds a text-only server where image parts get
the named `vision_unsupported` 400 — never a silently flattened image.

### Shortlist multimodal families

The catalog uses one rule for every family: a chat-capable LLM with a sibling
`mmproj*.gguf` advertises image input when this build compiles `llm-vision`.
No per-model allowlist is involved. The published headers carry these
identities and licenses:

| Family (`general.architecture`) | Header license | Advertised input | Evidence / caveat |
|---|---|---|---|
| gemma-4 E2B / E4B (`gemma4`) | `apache-2.0` (Gemma 4 license link) | text; image with a sibling `mmproj*.gguf` | The E4B projector header also declares an audio encoder, but no vendored llama.cpp audio-input path has been smoked; audio is **not** advertised. |
| Qwen3.8-27B (`qwen35`) | `apache-2.0` | text; image with a sibling `mmproj*.gguf` | Vision follows sibling discovery only. |
| Qwen4-35B-A3B (`qwen4exp`) | `apache-2.0` | text; image with a sibling `mmproj*.gguf` | Vision follows sibling discovery only. |
| LFM3-Omni-2B (`lfm3`) | `other` (`lfm1.0`) | text; image with a sibling `mmproj*.gguf` | The projector header declares an audio encoder, but engine support is UNVERIFIED; audio is **not** advertised. |

A build without `llm-vision` reports no image input for any row. Treat audio
input for these families as unavailable through honkbox until a real-model
smoke records it; the `/v1/audio/*` routes are separate STT/TTS surfaces.

## Context and KV-cache guidance

`honkbox models show` prints a `KV GUIDANCE (24G / 12G)` column. Each tier
reports a context bound and a KV cache element type that fit that VRAM
envelope, or `none` when the weights leave no room or the header lacks the
geometry needed for an estimate. The estimate uses layer count, KV heads and
KV dimensions from the model header, reserves room for runtime buffers, and
prefers higher fidelity only when the model's native context still fits.

This is advice, not enforcement: honkbox never silently truncates a
request's context or changes its KV type. The server applies exactly the
KV quant type it was configured with, and a request outside the advertised
capability is refused by name. For large-context models on a 24 GB card, a
quantized KV type with a smaller context often fits where `f16` at the
native context does not; the printed bound is the largest honest one for
the chosen type. The 12 GB tier is useful for the small models; for a large
model it normally reports `none`.
## Audio formats & translation

`/v1/audio/transcriptions`
`response_format` also accepts `srt` / `vtt`, and
`POST /v1/audio/translations` (multipart `file`, `model?`,
`response_format?`) transcribes with whisper's translate task — output
always English.

## Speaker diarization

`POST /v1/audio/diarize` (multipart `file`, same audio formats as the
transcriptions route) answers who speaks when: `speakers` and `turns`, each
turn a speaker label plus a `[start_ms, end_ms)` span, ordered by start
and never overlapping for one speaker. It takes no `model` field. The route
needs the `audio-cpp-diarization` cargo feature and
`HONKBOX_AUDIOCPP_DIAR_MODEL` pointing at a Sortformer v2.1 GGUF. A build
without the feature answers a named 501 (`diarization_not_compiled`) and a
build with the feature but no model answers a named 503
(`diarization_unavailable`) — never an empty turn list. The capability
document lists the family under `features.audio_cpp.diarization`.

## Slot contention

STT (`/v1/audio/transcriptions`, `/v1/audio/translations`, streaming
`/v1/audio/diarize`) and TTS (`/v1/audio/speech`) reserve capacity in the
same resource-ledger kind as chat LLM requests (`kind="llm"`, one GPU
slot). Whoever arrives first holds the lease for the whole request.

A request that arrives while the slot is busy waits up to
`[server] queue_wait_secs` for it to free (depth-1 queue: one waiter per
kind, ordering is best-effort — a fresh arrival can still win the slot on
its fast path). A waiting client therefore observes latency, not an
error. Any further concurrent request gets the immediate 429
`gpu_slot_busy` envelope with a `Retry-After` hint, and a waiter past its
bound gets 429 `queue_timeout`; a configured demand that can never fit
the `[ledger]` budgets answers 503 instead.

Contention is observable in `GET /metrics`:
`honkbox_audio_admission_wait_seconds{route}` histograms the time each
audio route spent from admission start to the lease grant (the four
`/v1/audio/*` routes above), and the ledger exporter renders the
kind-level view as `honkbox_ledger_queue_wait_seconds{kind="llm"}`.

## Release feature flags


`bun run install:local` builds the server with Cargo feature `release`
(`ocr-ocrs` + `audio-vad` + `audio-cpp` + `llm-vulkan`), while
`llm-vision`, `vulkan`, and `barcode` remain default-on. A successful release build reports these
compile-time `/v1/capabilities` flags as true:

- `features.vision.built` — vision chat support is compiled.
- `features.vad` — Silero VAD support is compiled.
- `features.audio_cpp.built` — the audio.cpp STT/TTS backend is compiled.
- `recognition.ocr` — true only when OCR is compiled, selected, and both
  detection and recognition weights are discovered in an OCR root; otherwise
  the route is unserved even in a release build.

Ordinary development builds omit `audio-cpp`, `audio-vad`, and `ocr-ocrs`, so
they stay lean; those corresponding flags remain false. The heavy audio.cpp
CMake build runs only for the release set. Capability values are derived from
the running server, not solely from its Cargo features: `recognition.ocr`
also requires a selected OCR backend, and model counts depend on discovery.

## Multi-GPU Vulkan

sd.cpp uses Vulkan device 0 by default. On a multi-GPU host this may select the
iGPU: generation can be slow, and larger generations can abort with a
context-lost error. Set `GGML_VK_VISIBLE_DEVICES` to the dGPU index before
starting honkbox, for example:

```sh
export GGML_VK_VISIBLE_DEVICES=1
```

Use the dGPU's actual Vulkan device index; `1` is only an example.
