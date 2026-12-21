# API error envelopes

<!-- markdownlint-disable MD013 -->

Which error body each route family answers with. This is a truth map of
the code at the cited anchors, not a harmonization: the two families below
are deliberately distinct, and no route was changed to make the table tidy.
The pinned rows are asserted on the wire by
`crates/server/tests/compat_matrix/error_contract.rs`.

> Updated 2026-12-20 (wave34): this documents THIS branch (wave34 post-M1) —
> handler-level transcribe/synthesize, model-catalog-search and downloads
> errors are envelope; plain text remains only for the native-chat family
> and the rerank TEI-compat errors. The job cancel/delete 404 and
> generation/tools-mount bad-JSON envelope conversions (wave31) have since
> landed and are pinned by the fixture (eleven envelope rows plus the
> native plain-text contrast).

## The two families

**OpenAI-shaped envelope.** Handlers built on `OpenAiError::new`
(`crates/api-types/src/api/chat_openai.rs`) answer JSON:

```json
{"error":{"message":"…","type":"…","param":null,"code":null}}
```

`error.type` is derived from the status alone:

| Status | `error.type` |
| --- | --- |
| 400, 404 | `invalid_request_error` |
| 429 | `rate_limit_error` |
| anything else | `server_error` |

`param` and `code` are always present on the wire. A handler that returns
`None` serializes `"param": null` or `"code": null`; the key is never
absent. So "no code" means `null`, not a missing field, and no row below
invents a code for a handler that returns none.

**Native plain text.** Exactly two families still answer plain text, both
intentional: the native chat routes (`crates/server/src/routes/chat.rs`,
pinned by the fixture as upstream compat) and the rerank route's
TEI/Jina-flavored errors (`crates/server/src/routes/rerank.rs:91-101`).
They return `(StatusCode, String)` and Salvo renders the message as
`text/plain; charset=utf-8` with no envelope. A missing route under
an API root (`/v1`, `/api`, `/comfyui`, `/health`, `/metrics`,
`/running`) keeps the router's bare 404 with an empty body
(`crates/server/src/salvo_app.rs`, `is_ui_path`).

The two families are not normalized and no unified code is added.

One refusal is shared by both families: a request body over a route's byte
ceiling answers 413 in the envelope (`error.type` `server_error`, `error.code`
`payload_too_large`) through `crates/server/src/salvo_support.rs:29-35`. This
includes the plain-text native-chat routes and the JSON routes
`/v1/synthesize`, `/v1/transcribe` (native), `/v1/texture-postprocess`,
`/v1/shader-validate`, `/v1/recognize`, `/v1/jobs/{id}/replay` and
`/v1/models/import`; the ceiling is checked before the handler runs.

## Route families

"Envelope" means the OpenAI-shaped body; "type" follows the table above
unless a row says otherwise. Anchors are listed after the table.

| # | Route family | Status | Body | `error.code` | `param` |
| --- | --- | --- | --- | --- | --- |
| 1 | Chat completions, sync and stream | 400, 404, 429, 409, 5xx | envelope | `model_required`, `model_not_found`, `gpu_slot_busy` (429 only — a 503 hard-capacity refusal carries none), `deps_downloading` (503), `checksum_mismatch` (409), license codes (412); none for body and worker errors | `features.<field>` on the feature gate |
| 2 | Embeddings | 400, 404, 412, 429, 409, 500, 503 | envelope | `invalid_json_body`, `not_embeddings_capable`, `input_required` (400), `model_not_found`, license codes (412), `gpu_slot_busy` (429 only — a 503 hard-capacity refusal carries none), `checksum_mismatch` (409); none for the 503 | null |
| 3 | Images generations and edits | 400, 404, 409, 412, 429, 500, 501 | envelope | named per field (`invalid_size`, `invalid_batch`, `batch_conflicts_with_n`, `model_not_found`, license codes, `job_cancelled` on 409, `generation_failed` on 500); null on 429 | null |
| 4 | Audio transcriptions, translations, speech, and native `/v1/transcribe` + `/v1/synthesize` | 400, 415, 429, 500 (413 envelope) | envelope | `input_too_long`, `gpu_slot_busy`; none for a bad format, field or upload | null |
| 5 | Native chat | 400, 409, 412, 413, 429, 500, 503 | plain text; 413 envelope | none; the 412 license message carries the refusal text (native chat only, no code); `payload_too_large` on 413 | none |
| 6 | Image ops | 400, 409, 501 | envelope | named per field; `idempotency-conflict` | `request_id` on 409 only |
| 7 | Mesh reroute | 400, 409, 502 | envelope | `mesh_invalid_*`, `mesh_target_conflict`, `mesh_disabled`, `upstream_unavailable` | null |
| 8 | ComfyUI and managed apps | 400, 404, 501 | envelope | none | none |
| 9 | Recognition and OCR ingest | 400, 403, 413, 501, 500 | envelope | `recognition_kind_unsupported`, `ocr_*`, `payload_too_large` | null |
| 10 | Downloads | 400, 404, 409, 413, 500 | envelope | `payload_too_large` on 413; none for the rest | null |
| 11 | Content URLs | 400, 503 | envelope | `invalid_job_id`, `invalid_job_content_name`, `signed_urls_disabled`, `signed_url_unavailable` | null |
| 12 | Jobs and artifacts | 400 to 500 | envelope | one named code per refusal | null |
| 13 | Blender, OpenSCAD, commands, fizgig | 400, 404, 501 | envelope | named per refusal | null |
| 14 | Bearer auth | 401, 403 | envelope, hand-built | `invalid_api_key` | null |
| 15 | Remote model catalog search and detail | 400, 404, 429, 502, 504 | envelope | none | null |

The mount-layer 400s of rows 12 and 13 (job cancel/delete unknown-id 404,
generation-mount and tools-mount bad-JSON) answer the envelope like the rest
of their families; the tools-mount bad-JSON carries code
`fizgig_request_invalid` from the fizgig handler own JSON mapping.

Rows that are easy to misread:

- **Images 429 carries no code.** The images routes pass `None` for an
  admission rejection; chat and embeddings pass `gpu_slot_busy` on the 429s
  (a 503 hard-capacity admission refusal carries none:
  `openai_chat.rs:389-395`, `embeddings.rs:162-168`).
- **409 is `server_error`** wherever `OpenAiError::new` derives it (mesh
  target conflict, upload conflict). Image ops build their 409 by hand with
  `invalid_request_error`, `param: "request_id"` and two digest fields
  beside the envelope.
- **401 is `authentication_error`**, not `server_error`: the auth
  middleware builds that body inline because the deriving constructor has
  no arm for it.
- **ComfyUI and apps are all envelope**: the read routes that used to answer
  plain text (`invalid view parameters`, `unknown app`) go through
  `text_response` in `crates/server/src/routes/apps/support.rs:32-34`,
  which delegates to `openai_error_response` — same statuses, envelope body.
- **Native chat 412 is message-only**: the license gate maps the refusal to
  412 + the refusal message via `license_refusal`
  (`crates/server/src/routes/chat.rs:100-119`, gates at `:145` and `:415`);
  native routes render plain text, so the named code stays envelope-only.
  Embeddings keeps the code in the envelope
  (`crates/server/src/routes/embeddings.rs:82-96`).
- **A feature refusal is a named 501** in the envelope, never an empty
  result: `controlnet_unsupported`, `conditioning_unsupported`,
  `recognition_kind_unsupported`, `matting_unavailable`.

## Where a handler owns its envelope

Most handlers call `openai_error_response`
(`crates/server/src/routes/openai_constraints.rs:28-30`). These build the
same body themselves, and all of them call `OpenAiError::new` except the
last:

- audio: `openai_error` in `crates/server/src/routes/audio_multipart.rs`
  (reused by the native transcribe/synthesize handlers via `error_response`
  in `crates/server/src/routes/audio_upload.rs`)
- downloads: `text_response` in `crates/server/src/routes/downloads.rs:35-37`
- apps/comfyui: `text_response` in
  `crates/server/src/routes/apps/support.rs:32-34`
- content URLs: `error` in `crates/server/src/routes/content_urls.rs`
- mesh: `error_response` in `crates/server/src/routes/mesh.rs`
- artifacts: `ArtifactError::into_response` in
  `crates/server/src/artifacts/error.rs`
- auth 401 and image-ops 409: hand-built `json!` / `OpenAiErrorDetail`

A route added later must name the constructor it uses; do not assume the
deriving one.

## Pinned rows

| Row | Status | `error.type` | `error.code` |
| --- | --- | --- | --- |
| Speech, unsupported `response_format` | 400 | `invalid_request_error` | null |
| Mesh reroute, mesh disabled | 502 | `server_error` | `mesh_disabled` |
| Content URL, feature disabled | 503 | `server_error` | `signed_urls_disabled` |
| Chat, unknown model | 404 | `invalid_request_error` | `model_not_found` |
| Chat, GPU slot held | 429 | `rate_limit_error` | `gpu_slot_busy` |
| Jobs, unknown id cancel and delete | 404 | `invalid_request_error` | null |
| Generation mount, bad JSON | 400 | `invalid_request_error` | null |
| Tools mount (fizgig train), bad JSON | 400 | `invalid_request_error` | `fizgig_request_invalid` |
| Transcribe, unsupported content-type | 415 | `server_error` | null |
| Catalog search, empty query | 400 | `invalid_request_error` | null |
| Native chat, unknown model | 400 | plain text | none |
| Over-limit JSON body (synthesize, texture, shader, recognize, replay, model import) | 413 | `server_error` | `payload_too_large` |

The fixture is `crates/server/tests/fixtures/compat/error-envelope.json`; the
over-limit 413 row is asserted inline by
`oversized_json_bodies_answer_413_envelope` in
`crates/server/tests/compat_matrix/error_contract.rs`.

## Anchors

- A1 `crates/server/src/routes/openai_constraints.rs:28-45`
- A2 `crates/server/src/routes/openai_chat.rs:150-168`
- A3 `crates/server/src/routes/embeddings.rs:50-54`
- A4 `crates/server/src/routes/images_generate.rs:647-661`
- A5 `crates/server/src/routes/images_inputs.rs:118-141`
- A6 `crates/server/src/routes/audio_speech.rs:36-70`
- A7 `crates/server/src/routes/audio_transcriptions.rs:105-117`
- A8 `crates/server/src/routes/chat.rs:76-82`
- A9 `crates/server/src/routes/image_ops_route.rs:262-282`
- A10 `crates/server/src/routes/mesh.rs:120-135`
- A11 `crates/server/src/mesh.rs:253-259`
- A12 `crates/server/src/routes/apps.rs:332-353`
- A13 `crates/server/src/routes/recognition.rs:72-74`
- A14 `crates/server/src/routes/ocr_ingest.rs:117-120`
- A15 `crates/server/src/routes/downloads.rs:99-124`
- A16 `crates/server/src/routes/content_urls.rs:60-90`
- A17 `crates/server/src/artifacts/error.rs:97-141`
- A18 `crates/server/src/routes/blender.rs:245-250`
- A19 `crates/server/src/routes/middleware.rs:232-244`

SSE and WebSocket event frames are a separate contract, see
[realtime envelopes](realtime-envelopes.md).
