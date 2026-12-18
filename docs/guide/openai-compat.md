# OpenAI-compatible requests

The request-shape quirks of the OpenAI-compatible routes that are
intentional, with the rule behind each. They are pinned by
`crates/server/tests/compat_matrix/openai_compat_quirks.rs`; a change to
any row is a wire-contract change, not a cleanup.

## Chat completions: `model` is required

`POST /v1/chat/completions` rejects an omitted or empty `model` with a 400
`model_required`. The value must be an operator alias or a registry slug
from `GET /v1/models`; an unknown one is a 404 `model_not_found`.

Native `POST /v1/chat` keeps the opposite rule on purpose: an empty
`model` means the startup-configured model. The default-model path is
native-only so OpenAI clients always say which model they mean.

## Chat completions: undeclared keys are ignored

Keys the request type does not declare (`store`, `service_tier`, `stop`,
`logit_bias`, anything newer) are accepted and silently ignored. This is
compat leniency: clients that always send them are not rejected. It is a
wire break to turn it into a 400, so that needs its own ticket and an
`api_version` decision.

A key that is ignored never reaches the model. If a client depends on
`stop` or `logit_bias` changing the output, it will not.

## Images: `n` clamps, `batch` rejects

| Field | Rule | Out of range |
| --- | --- | --- |
| `n` | OpenAI count, 1 to 4 | clamped with a warning, never a 400 |
| `batch` | honkbox extension, 1 to 16, one lease | 400 `invalid_batch` |
| `n` with `batch` | one count field only | 400 `batch_conflicts_with_n` |

The split is kept. `n` is OpenAI compat leniency: a client asking for nine
images gets the maximum instead of an error. `batch` is a honkbox
extension that pays for every variant under one lease, so an out-of-range
value is rejected rather than clamped. `batch` never overrides the `n`
clamp path: the two fields cannot be combined at all. Normalizing to one
policy would break one of the two contracts and is not planned.

## Images edits: single image, `n` must be 1

`POST /v1/images/edits` accepts exactly one `image` part and at most one
`mask` part. Inputs it cannot honor are named 400s in the OpenAI error
envelope rather than silent ignores or overwrites:

- A second `image` or `mask` part: 400 `duplicate_image_field`, message
  ``second `image` part is not supported: single-image only`` (the field is
  named in the message).
- An array-style part name (`image[]`, `image[0]`, `mask[]`): 400
  `array_image_field`, message
  `` `image[0]` is not supported: use one `image` and optional one `mask` (single-image only)``
  (the part name is named in the message).
- `n` present and not exactly `1`: 400 `invalid_n`, message
  ``n must be 1 or absent: single-image only, got `2` ``.

`n=1` and an absent `n` behave exactly like the existing single-image path;
`n > 1` is not supported. Every other unknown multipart field is still
ignored, so client SDKs that add extras keep working.

## Speech: `response_format`

`POST /v1/audio/speech` accepts `wav` (default), `pcm`, `flac` and `opus`.
Anything else is a 400 in the OpenAI error envelope naming all four, with
no `error.code`.

`pcm` is raw little-endian signed 16-bit mono samples with no container
and no header, served as `Content-Type: audio/pcm-s16le`. It is exactly
the payload of the `wav` response without its 44-byte RIFF header. A
client that expects a WAV file, big-endian samples or stereo must ask for
`wav`.

## SystemOne: named 501 `decision_unsupported`

Only the stub deployment answers `POST /v1/systemone`; every other
deployment returns the named 501 `decision_unsupported`
(`crates/server/src/routes/systemone.rs:27`), and both 501 and 400 are
terminal for clients. The full wire mismatch (response keys, strict
request fields, string/bool answer shapes) is documented in
[Consumer contracts](consumer-contracts.md) (`/v1/systemone` section);
the wire truth is pinned by the serde fixtures in
`crates/api-types/src/api/systemone.rs` (`dto_tests`).

Error bodies are described in
[API error envelopes](api-error-envelopes.md). Which catalog fields a
generic consumer may select roles on (and which it may not) is pinned in
[Consumer contracts](consumer-contracts.md).
