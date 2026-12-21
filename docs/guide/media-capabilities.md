# Media capabilities: ControlNet, vision chat, audio

For exact request fields, wire error codes, statuses, and ranges, use the checked-in
[OpenAPI document](../../packages/web-ui/src/gen/openapi.json), the live
`GET /v1/openapi.json`, or the generated HTML reference served at
`/api-docs/index.html` when the `bun run docs:api` build is present (without it,
that advertised discovery link permanently redirects to `/v1/openapi.json`). This
guide covers capability meaning, defaults, and operational caveats.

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
`image_url` parts accept inline `data:` URIs and decode the bytes locally.
Remote `http(s)` image URLs stay rejected (400 `image_url_unsupported`)
unless `[vision] remote_image_urls = true`, which defaults off; when on,
each URL host must match a `[vision] remote_image_allowlist` entry (exact
hostname or IP/CIDR), and the server fetches it with a pinned address,
10 MiB body cap, 10 s per-hop timeout, up to 3 redirects re-authorized per
hop, and `image/png|jpeg|webp`-only MIME. A message may carry at most 8
remote images, and the request as a whole may fetch at most 40 MiB of
remote image data (over either limit the request is refused). The vision
gate still applies: a
vision-less model 400s (`vision_unsupported`) before any fetch; the named
codes are the OpenAI envelope on `/v1/chat/completions`, while `/v1/chat`
and `/v1/chat/stream` return the same message as a plain-text 400. Media
markers retain their position in the message and pass through llama.cpp's
mtmd projector before text generation. Image content on a text-only
model (no sibling projector or operator `capabilities.vision = true`
override) is rejected rather than silently flattened. A projector file
itself (`mmproj*.gguf`) is listed by the scan but is not chat-capable
(`capabilities.chat: false`): it is a component, not a model. Malformed
image payloads are rejected rather than ignored. The allowlist is
fail-closed and mandatory for fetching: entries are exact hostnames or
IP/CIDR only (no wildcard syntax), and an unparsable entry never matches.
The 10 MiB cap is per remote image; inline `data:` images are instead
bounded by the 1 MiB chat request body limit, and there is no per-message
or total cap across multiple remote images.
Default-on: the mtmd path compiles via feature `llm-vision` →
`honkbox-llm-worker/vision`, and the `[patch.crates-io]` llama-cpp-sys-4
vendor patch (workspace `Cargo.toml`, applied by
`bun scripts/vendor-patches.ts sync`) adds the missing `vendor-hash`
link directive its `mtmd-helper.cpp` references — so the default build
serves image input on models with a sibling mmproj projector.
`--no-default-features` builds a text-only server where image parts get
the named `vision_unsupported` 400 — never a silently flattened image.

The capability projection adds backend preconditions on top of the compile
probe: `features.vision.built` is true only when `llm-vision` is compiled and
neither Ash nor a managed backend serves chat, or when a managed `llama-server`
resolved an mmproj — `(compiled && !ash && !managed) || (managed && mmproj)`
(`crates/server/src/routes/capabilities.rs:252-254`, `383-391`). `ash` is the
direct-Vulkan `ash-llm` backend with no swap manager
(`crates/server/src/routes/capabilities.rs:258-260`); `managed` is the
`llama-server-managed` backend (`:241-246`), and `mmproj` requires the manager
to resolve a projector (`:383-385`). When Ash LLM serves chat, or a managed
`llama-server` has no resolved mmproj, `features.vision.built` is `false` and
`features.vision.models` is forced to `0`
(`crates/server/src/routes/capabilities.rs:412-419`). `remote_urls` mirrors
`[vision] remote_image_urls` (`:415-418`;
`crates/api-types/src/api/capabilities.rs:446-450`); a vision-less model still
400s before any fetch.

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


## Model discovery output and context guidance

`honkbox models show` lists discovered models in a width-adaptive table.
The output probes `--width`, then `COLUMNS`, then the terminal size, then
falls back to 100 columns, and picks a layout band from the result: stacked
cards below 60 columns, grouped compact rows at 60-99, and full rows at
100+ (the absolute path only appears at 160+). Every layout keeps the
support sign, name and size visible; wider layouts add, in order, the
classified kind, architecture, quant, fit and serving backend. Unknown
values render as a dash rather than a guess. Piped (non-terminal) output
is plain ASCII with no color escapes. A summary header (100+ columns) and
footer (every width) report totals by kind and support state, plus the
configured scan roots on wide terminals; an empty scan lists each root as
empty, missing, or not configured.

`honkbox models show <slug>` prints one model's detail view instead of
the list: classified kind, raw architecture and canonical family, quant,
size, `fit@8GiB` band, serving backend and support verdict (state, reason,
and whether it is measured; currently always unmeasured, so plausible is
never dressed up as proven), training context and tensor count when the
header carries them, split-GGUF parts, the absolute path, checksum state
from the sidecar (`verified` / `mismatch` / `unknown`), and same-arch
siblings. An unknown slug exits 1. With `--json`, a slug prints that one
catalog entry object; without a slug `--json` is unchanged (the
`GET /v1/models` catalog).

The list no longer prints the old `KV GUIDANCE (24G / 12G)` column. Fit is
now reported against a fixed 8 GiB budget (`fit@8GiB` in the list, the
detail view, and card lines), comparable across machines; the detail view
also surfaces the fit analysis' recommended context when one is derived
from the header geometry. This is advice, not enforcement: honkbox never
silently truncates a request's context or changes its KV type. The server
applies exactly the KV quant type it was configured with, and a request
outside the advertised capability is refused by name.

## Recognition, OCR, transcription, and rerank

| Surface (route) | Required feature / binary / model | Refusal when absent |
| --- | --- | --- |
| `POST /v1/recognize` (`crates/server/src/routes/recognition.rs:68`) | `config.recognition.serves(kind)` (`recognition.rs:113`); barcode needs the `barcode` feature (`crates/recognition-worker/src/lib.rs:50`; `crates/server/src/backends.rs:512-516`); local OCR needs `ocr-ocrs` compiled with discovered `text-detection*` and `text-rec*` weights under an OCR root (`crates/server/src/backends.rs:608-650`); `engine: "vlm-mtmd"` needs `llm-vision` compiled, a vision-capable catalog model, and a non-Ash chat backend (`crates/server/src/routes/vlm_ocr.rs:36-44`); face needs its serving predicate (`HONKBOX_FACE_ENABLED=1` plus a data dir), though the `ocr-ocrs` router reports `serves(Face) == false` (`crates/server/src/routes/recognition.rs:29-42`; `crates/server/src/backends.rs:557-567`) | unserved kind: 501 `recognition_kind_unsupported` (`recognition.rs:134-145`), except face which is 501 `face_unsupported` (`:134-145`); face predicate failure after the kind gate: 403 `face_disabled` (`:166-172`); unavailable `vlm-mtmd` or unknown engine: 501 `recognition_engine_unsupported` (`:107-111`, `147-157`); OCR with only a vision model available and no engine selected: 501 `recognition_engine_unsupported` (`:118-131`) |
| `POST /v1/ocr/ingest` (`crates/server/src/routes/ocr_ingest.rs:115`) | default in-process OCR via `config.recognition.serves(OCR)` = `ocr-ocrs` build with discovered OCR weights (`crates/server/src/routes/ocr_ingest.rs:183-196`; `crates/server/src/backends.rs:608-650`), or `engine: "tesseract"` with the external `tesseract` tool probed (`crates/server/src/routes/ocr_ingest.rs:144-170`); a data dir for job bundles (`:247-253`); PDF text layers only — raster modes are not implemented (`:7-9`, `214-221`) | 501 `ocr_engine_unavailable` (`:160-168`, `187-196`); 501 `ocr_engine_unsupported` (`:172-180`); 501 `ocr_tesseract_host_unsupported` on non-unix hosts (`:147-153`); 501 `ocr_pdf_raster_unavailable` (`:214-221`); 503 `ocr_storage_unavailable` without a data dir (`:247-253`) |
| `POST /v1/audio/transcriptions` (`crates/server/src/routes/audio_transcriptions.rs:69`) and `POST /v1/audio/translations` (`:209`) | an STT pipeline chosen by `--stt-backend` (`crates/server/src/backends.rs:156-166`, `406-456`): default `StubStt`; `whisper` requires `--stt-model`; `audio-cpp` requires the `audio-cpp` feature and `--stt-model` (`crates/server/Cargo.toml:177-186`) | none on the wire while the default stub answers; misconfigured real backends exit at startup naming the missing `--stt-model` or `audio-cpp` feature (`crates/server/src/backends.rs:415-441`, `445-452`). An unknown request `model` is 400 (`crates/server/src/routes/audio_transcriptions.rs:118-125`; `crates/server/src/routes/ui.rs:28-42`); `/v1/audio/translations` rejects a `language` field with 400 (`crates/server/src/routes/audio_transcriptions.rs:239-245`) |
| `POST /v1/rerank` (`crates/server/src/routes/rerank.rs:189`) and `POST /v1/rerank/` (`:205`) | Python sidecar enabled with a non-empty first `[python]` allowlist slug: `rerank_supported()` (`crates/server/src/runtime_config.rs:125-136`); request `model` or the first allowlist slug (`crates/server/src/routes/rerank.rs:152-158`); a reachable sidecar | no configured ranker: 501 plain text `rerank unavailable: no ranker model configured; see GET /v1/capabilities rerank` (`:103-110`, `149-151`, `156-158`); sidecar unavailable: 501 (`:168-172`) |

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

STT, TTS, and diarization share the single `llm` admission slot with chat
(`ResourceKind::Llm`; `crates/server/src/admission.rs:1-15`). When the slot
is idle the request is granted immediately. When a job holds it, exactly one
request may queue and wait up to `[server] queue_wait_secs` (default 10, `0`
disables queueing); every further concurrent request is refused at once with
429 `gpu_slot_busy` and `Retry-After: 1`
(`admission.rs:95-105,182-184,237-262`), and a waiter past its bound gets
the same 429 (`queue_timeout` wording, `admission.rs:208,241-242,255-258`).
The queue is depth-1 on purpose: grants within the ledger queue are strict
FIFO, but a fresh fast-path arrival can beat a queued waiter's wake-up, so
cross-kind ordering is best-effort, not a promised FIFO
(`admission.rs:9-15`). 503 is reserved for demand that can never fit the
configured capacity, never for transient contention (`admission.rs:17-25`).

Every wait is observable: the six contending audio routes
(`/v1/audio/{transcriptions,translations,diarize,speech}` plus the native
`POST /v1/transcribe` and `POST /v1/synthesize`) record the time from
admission start to lease grant in the
`honkbox_audio_admission_wait_seconds{route}` histogram, one series per
fixed route label with unknown labels ignored (the `AUDIO_WAIT_ROUTES`
label set and `note_audio_admission_wait` observer in
`crates/server/src/metrics.rs:776-806`, recorded at
`routes/audio_transcriptions.rs:159,301,609`, `routes/audio_speech.rs:144`,
`routes/audio_diarize.rs:89`,
and in `routes/audio_upload.rs` via the shared `acquire_llm_admission`
helper, which times the acquire for both native routes).
[CORRECTED 2026-12-20, base e518d39d: widened from four to six routes when
`/v1/transcribe` and `/v1/synthesize` joined the `llm` slot.]
The `workload`-labeled counters (`honkbox_audio_llm_queue_depth`,
`honkbox_audio_llm_queued_total`, `honkbox_audio_llm_wait_micros_total`)
exist in the residency policy module but are not mounted into `/metrics`
(`crates/residency/src/audio_contention.rs:163-207`). There is no
per-workload configuration knob; the policy is fixed, and no weights,
contexts, or caches are shared between the LLM and audio backends
(`audio_contention.rs:4-11`).

## Release feature flags


`bun run install:local` builds the server with the `release` Cargo profile and
Cargo feature `release` (`ocr-ocrs` + `audio-vad` + `audio-cpp` + `llm-vulkan`)
by default (`--profile release-lto` / `pgo` keep the same feature set with a
different build profile; see [local install](configuration.md#local-install)), while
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
